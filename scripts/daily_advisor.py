"""daily_advisor — 每日收盘后自动产出「明日操作参考」, 微信推送 + 存档 (长期无人值守).

产出:
    1. 股票推荐    : Top800+自选池 因子打分排序, Top-N 候选 (alpha 分数 + 驱动因子)
    2. 买入价位    : 参考买入区间 / 止损价 / 止盈价 / 入场时机条件 (按股价档自适应)
    3. 明日大盘分析: 指数 regime + 涨跌家数 + (LLM 文字展望, 见 --llm)
    4. 闭环回看    : 昨日推荐今日表现 → 命中率累计 (证明策略值不值得信)

数据源: 100% klineshare (不依赖 akshare), 适合长期定时跑.
存档:   output/daily_report/YYYY-MM-DD.json  (可追溯 + 次日回看)
推送:   notifier.wechat (Server酱)

⚠️ 诚实说明: 单价量因子当前 IC 不显著 (见 factor_train 的 |t| 检验). 本报告是
   「纪律化候选 + 价位规则 + 强制止损 + 闭环跟踪」, 不是稳赚信号. 长期价值在可追溯.

用法:
    python scripts/daily_advisor.py                    # 全流程, 推微信
    python scripts/daily_advisor.py --dry-run          # 不推送, 打印
    python scripts/daily_advisor.py --top 10 --bars 120
    python scripts/daily_advisor.py --scope watch       # 仅自选池
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# 复用已有资产: 因子引擎 / klineshare 加载 / 股票池 / regime
from scripts.factor_train_klineshare import FACTORS, _z
from scripts import backtest_klineshare as bt
from scripts import dazi_monitor as dz
from notifier.wechat import send as wechat_send

REPORT_DIR = ROOT / "output" / "daily_report"
SESSION_LABELS = {"am": "早盘", "pm": "午盘"}
SESSION_ORDER = {"am": 0, "pm": 1, "legacy": 2}


def _infer_session(now: datetime | None = None) -> str:
    now = now or datetime.now()
    return "am" if (now.hour < 12 or (now.hour == 12 and now.minute < 30)) else "pm"


def _report_session(session: str | None) -> str:
    s = str(session or "").strip().lower()
    return s if s in SESSION_LABELS else "legacy"


def _report_id(date: str, session: str | None) -> str:
    s = _report_session(session)
    return f"{date}_{s}" if s != "legacy" else date


def _report_sort_key(path: Path) -> tuple[str, int, str]:
    m = re.match(r"^(\d{4}-\d{2}-\d{2})(?:_(am|pm))?$", path.stem)
    if m:
        dt = m.group(1)
        session = m.group(2) or "legacy"
        return dt, SESSION_ORDER.get(session, 99), path.stem
    return path.stem, 99, path.stem

# 因子权重 (方向已在 FACTORS 内构造为"越高越好"; amt_trend/illiq 方向弱, 权重小)
# 默认权重; 若 config/advisor_weights.json 存在 (daily_review 自适应优化写入), 则覆盖 → 闭环自进化
WEIGHTS = {
    "rev5": 0.15, "mom20_skip5": 0.25, "lowvol20": 0.20,   # rev5 下调(A股反转趋弱), mom 上调
    "maxret20": 0.20, "illiq20": 0.12, "amt_trend": 0.08,
}
WEIGHTS_FILE = ROOT / "config" / "advisor_weights.json"
if WEIGHTS_FILE.exists():
    try:
        _ow = json.loads(WEIGHTS_FILE.read_text(encoding="utf-8"))
        if isinstance(_ow, dict) and _ow:
            WEIGHTS = {k: float(_ow.get(k, v)) for k, v in WEIGHTS.items()}
            print(f"  [自适应] 已加载优化后权重: {WEIGHTS_FILE.name}")
    except Exception:
        pass

# Polymarket 宏观基调 → 因子权重微调的敏感度系数 (--macro-tilt 开关控制是否启用).
# ⚠️ 这组系数是有金融学常识支撑但未经本项目历史数据验证的假设 (risk-off 时偏向
# 低波动/流动性因子、压低动量类因子的标准 regime 调节思路), 默认关闭, 见 apply_macro_tilt.
_TILT_SENSITIVITY = {
    "lowvol20": 0.15, "illiq20": 0.10,
    "mom20_skip5": -0.15, "maxret20": -0.10,
    "rev5": 0.0, "amt_trend": 0.0,
}


def apply_macro_tilt(weights: dict, tilt: float, sensitivity: dict = _TILT_SENSITIVITY) -> dict:
    """按宏观基调 tilt∈[-1,1] 乘性调整因子权重, 归一化. 纯函数, 不改动入参.

    tilt=0 (中性/未启用) 时原样返回 weights (不含本函数调用路径也应等价于不调整).
    只影响当次打分用的临时权重向量, 调用方不应把结果写回 config/advisor_weights.json
    (那是 daily_review 自适应闭环的持久化状态, 和本函数是两条互不覆盖的链路).
    """
    if not tilt:
        return dict(weights)
    adjusted = {k: max(0.0, v * (1 + tilt * sensitivity.get(k, 0.0))) for k, v in weights.items()}
    total = sum(adjusted.values()) or 1.0
    return {k: v / total for k, v in adjusted.items()}


# ============ 股票池 + 名称 ============
def build_universe(ks, scope: str) -> tuple[list[str], set[str], dict]:
    watch = dz.load_watchlist()
    top = dz.load_top()
    watch_set = set(watch)
    if scope == "watch":
        codes = watch
    elif scope == "top":
        codes = top
    else:
        seen, codes = set(), []
        for c in watch + top:
            if c not in seen:
                seen.add(c); codes.append(c)
    # 名称映射 (klineshare 全表, 一次)
    name_map = {}
    try:
        for row in ks.list_stocks():
            name_map[str(row["code"]).zfill(6)] = row.get("name", "")
    except Exception:
        pass
    return codes, watch_set, name_map


# ============ 因子打分 ============
def score_universe(close, amount, weights: dict | None = None):
    """对面板最新一日算加权因子分数. 返回 (排序后 DataFrame, 原始因子 z 矩阵).

    zmat_raw (未加权的截面 z) 会存进报告, 供次日 daily_review 算每因子真实 IC —— 与
    weights 用了多大权重无关 (即使 --macro-tilt 临时调整了权重, IC 计算/自适应调权
    闭环也不受影响, 见 apply_macro_tilt 文档字符串).

    weights: 不传则回落模块级 WEIGHTS (向后兼容); --macro-tilt 开启时传入
             apply_macro_tilt() 算出的临时权重.
    """
    w = weights if weights is not None else WEIGHTS
    t = len(close) - 1
    zraw = {name: _z(FACTORS[name](close, amount, t).reindex(close.columns))
            for name in w}
    zmat_raw = pd.DataFrame(zraw)                    # 未加权原始 z (供 IC 计算)
    wmat = zmat_raw.mul(pd.Series(w), axis=1)        # 加权后
    out = pd.DataFrame({"score": wmat.sum(axis=1),
                        "top_driver": wmat.abs().idxmax(axis=1)})
    out["score_z"] = (out["score"] - out["score"].mean()) / (out["score"].std() + 1e-9)
    return out.sort_values("score_z", ascending=False), zmat_raw


# ============ 板块 + 量能资金 (漏斗: 只对 Top-K 候选取行业, 省请求/避限流) ============
def _fetch_meta_one(ks, code: str) -> dict:
    try:
        ci = ks.corp_info(code) or {}
        return {"industry": ci.get("industry", "") or "",
                "float_shares": float(ci.get("float_shares") or 0),
                "eps": float(ci.get("eps_last_year") or 0),
                "bps": float(ci.get("bps") or 0)}
    except Exception:
        return {"industry": "", "float_shares": 0.0, "eps": 0.0, "bps": 0.0}


def fetch_meta(ks, codes: list[str], workers: int = 8) -> dict:
    """对候选拉 行业 + 流通股本 + eps/bps (corp_info). 并发拉取 (corp scope 200次/分钟无日上限).
    用于: 行业中性 / 微盘过滤 / 基本面质量-价值分 (PE/PB/粗ROE) / 板块超额收益. 失败留空.
    """
    if not codes:
        return {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(lambda c: _fetch_meta_one(ks, c), codes))
    return dict(zip(codes, results))


def compute_quality_value(meta: dict, last_close) -> pd.Series:
    """基本面质量-价值分 (跨候选 z). 数据来自 corp_info 的 eps_last_year / bps.

    价值: 盈利收益率 eps/price (=1/PE), 账面收益率 bps/price (=1/PB) 越高越便宜;
    质量: 粗 ROE = eps/bps 越高越赚钱. 亏损(eps<0) 自然拿低分.
    ⚠️ 缺利润增速/PEG (无历史财报), 这是"静态"质量-价值, 非成长.
    """
    rows = {}
    for c, m in meta.items():
        px = float(last_close.get(c, 0) or 0)
        eps, bps = m.get("eps", 0.0), m.get("bps", 0.0)
        if px <= 0:
            continue
        rows[c] = {"ey": eps / px,                       # 盈利收益率 (1/PE)
                   "by": bps / px if bps else 0.0,       # 账面收益率 (1/PB)
                   "roe": eps / bps if bps > 0 else 0.0}  # 粗 ROE
    if not rows:
        return pd.Series(dtype=float)
    df = pd.DataFrame(rows).T

    def z(s):
        s = s.clip(s.quantile(0.02), s.quantile(0.98))   # 裁极值防 outlier
        return (s - s.mean()) / (s.std() + 1e-9)

    return z(df["ey"]) * 0.4 + z(df["roe"]) * 0.4 + z(df["by"]) * 0.2


def sector_returns(ret: pd.Series, ind_map: dict, min_n: int = 3) -> dict[str, tuple[float, int]]:
    """按行业分组算候选池样本内当日平均涨跌幅. 展示用, 不进打分.

    ⚠️ 这是候选池(约800+只)内的样本均值, 不是官方行业指数/全市场行业均值
    (klineshare catalog 接口当前套餐 locked, 拿不到完整成分股列表).
    样本数 < min_n 的行业视为不可靠, 不产出均值 (避免单只股票撑起一个"行业均值"的假象).
    """
    groups: dict[str, list[float]] = {}
    for code, ind in ind_map.items():
        if not ind or code not in ret.index:
            continue
        r = ret[code]
        if pd.isna(r):
            continue
        groups.setdefault(ind, []).append(float(r))
    return {ind: (float(np.mean(vals)), len(vals))
            for ind, vals in groups.items() if len(vals) >= min_n}


def enrich_and_rerank(close, amount, scored, ind_map, top_k, w_vol=0.30, w_sector=0.15):
    """在 Top-K 候选上叠加 量能资金代理 + 板块热度, 综合重排.

    量能资金 = log(当日成交额 / 20日均额) 的截面 z (放量 = 资金活跃代理).
    板块热度 = 该股所属行业在 Top-K 候选里的出现次数 (聚集 = 主线) 的归一.
    """
    from collections import Counter
    topk = list(scored.index[:top_k])
    amt_ratio = amount.iloc[-1] / (amount.iloc[-20:].mean() + 1.0)
    vol_z = _z(np.log(amt_ratio.clip(lower=0.1)))
    ind_count = Counter(ind_map.get(c, "") for c in topk if ind_map.get(c))
    max_ct = max(ind_count.values()) if ind_count else 1
    rows = []
    for c in topk:
        base = float(scored.loc[c, "score_z"])
        vz = float(vol_z.get(c, 0.0))
        ind = ind_map.get(c, "")
        ct = ind_count.get(ind, 0)
        sector_score = ct / max_ct                       # 0~1, 同行业聚集度
        combo = base + w_vol * vz + w_sector * (sector_score * 2 - 0)  # 板块加权
        rows.append({"code": c, "base_z": base, "vol_z": round(vz, 2),
                     "industry": ind, "sector_ct": ct, "amt_ratio": round(float(amt_ratio.get(c, 0)), 2),
                     "combo": combo})
    df = pd.DataFrame(rows).set_index("code").sort_values("combo", ascending=False)
    return df


# ============ 买入价位规则 (按股价档自适应) ============
def price_plan(last_close: float, ma5: float, ma20: float) -> dict:
    """参考买入区间 / 止损 / 止盈 / 入场时机. 低价股波动大, 止损略宽."""
    # 止损幅度按价格档: 低价股给宽一点 (波动大)
    if last_close < 5:
        stop_pct, tgt_pct = 0.07, 0.12
    elif last_close < 20:
        stop_pct, tgt_pct = 0.06, 0.10
    elif last_close < 50:
        stop_pct, tgt_pct = 0.05, 0.08
    else:
        stop_pct, tgt_pct = 0.04, 0.07
    buy_lo = round(last_close * 0.98, 2)          # 不追高: 昨收 -2%
    buy_hi = round(last_close * 1.01, 2)          # 至多 +1% 挂单
    stop = round(last_close * (1 - stop_pct), 2)
    # 5 日线止损仅在其位于现价下方(上升回踩)时用来收紧; 否则固定百分比, 保证 止损 < 现价
    if ma5 and ma5 < last_close:
        stop = max(stop, round(ma5 * 0.98, 2))
    target = round(last_close * (1 + tgt_pct), 2)
    above_ma5 = ma5 and last_close >= ma5
    entry = (f"次日开盘 ≤{last_close*1.02:.2f} 挂 {buy_lo}~{buy_hi}; "
             + (f"高开>2% 则等回踩 5日线 {ma5:.2f} 再看量"
                if above_ma5 else f"已破 5日线({ma5:.2f}), 需站回上方再确认, 否则观望"))
    return {"buy_lo": buy_lo, "buy_hi": buy_hi, "stop": stop,
            "target": target, "stop_pct": stop_pct, "tgt_pct": tgt_pct,
            "entry": entry}


# ============ 明日大盘 (量化, LLM 展望在 market_outlook_llm) ============
def market_quant(close) -> dict:
    """涨跌家数 (用面板最新一日) + 上证 regime."""
    ret = close.iloc[-1] / close.iloc[-2] - 1
    up = int((ret > 0).sum()); down = int((ret < 0).sum()); flat = int((ret == 0).sum())
    regime, _ = dz.market_regime()
    breadth = up / max(up + down, 1)
    return {"up": up, "down": down, "flat": flat, "breadth": breadth, "regime": regime}


def market_outlook_llm(mq: dict, top_names: list[str], use_llm: bool, us_overnight: str = "") -> str:
    """用 LLM 生成一段明日展望; 失败/关闭则返回量化摘要.

    us_overnight: data_adapter.us_market.format_summary() 产出的隔夜美股一行摘要
    (只作 LLM 叙述背景, 没有"哪只A股该跟随英伟达"的映射表, 不做任何个股/因子打分).
    """
    quant = (f"上证 {mq['regime']}; 全池涨跌家数 {mq['up']}↑/{mq['down']}↓ "
             f"(涨占比 {mq['breadth']:.0%})")
    if us_overnight:
        quant += f"\n{us_overnight}"
    if not use_llm:
        return quant
    try:
        import os
        from openai import OpenAI
        # 按 .env 里可用的 key 自动选后端 (都走 OpenAI 兼容协议); 优先千问
        if os.environ.get("DASHSCOPE_API_KEY"):
            client = OpenAI(api_key=os.environ["DASHSCOPE_API_KEY"],
                            base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
            model = "qwen-plus"
        elif os.environ.get("DEEPSEEK_API_KEY"):
            client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"],
                            base_url="https://api.deepseek.com")
            model = "deepseek-chat"
        elif os.environ.get("ZHIZENGZENG_API_KEY"):
            client = OpenAI(api_key=os.environ["ZHIZENGZENG_API_KEY"],
                            base_url="https://api.zhizengzeng.com/v1")
            model = "gpt-5.4-mini"
        elif os.environ.get("OPENAI_API_KEY"):
            client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
            model = "gpt-5.4-mini"
        else:
            return quant
        model = os.environ.get("ADVISOR_MODEL", model)
        prompt = (f"你是A股操盘手。用3句话给出明日大盘操作展望(不预测点位, 只给情绪与仓位建议)。\n"
                  f"客观数据: {quant}。今日强势候选: {', '.join(top_names[:5])}。\n"
                  f"要求: 客观、给仓位区间建议(如3-5成)、提示风险。")
        r = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}], max_tokens=260, timeout=30)
        return quant + "\n\n💡 " + r.choices[0].message.content.strip()
    except Exception as e:
        return quant + f"\n(LLM 展望不可用: {str(e)[:60]})"


# ============ 昨日回看 (闭环) ============
def review_yesterday(close, name_map, current_date: str) -> str | None:
    """读最近一份已完成交易日的历史报告, 用今日收盘算其推荐的表现."""
    if not REPORT_DIR.exists():
        return None
    past = sorted(REPORT_DIR.glob("20*.json"), key=_report_sort_key)
    if not past:
        return None
    prev = None
    for path in past:
        try:
            rep = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if str(rep.get("date", "")) < current_date:
            prev = rep
    if prev is None:
        return None
    recs = prev.get("recommendations", [])
    if not recs:
        return None
    today_close = close.iloc[-1]
    rows, hit = [], 0
    for r in recs:
        c = r["code"]
        if c not in today_close.index:
            continue
        entry_ref = r["last_close"]
        now = float(today_close[c])
        chg = now / entry_ref - 1
        hit += int(chg > 0)
        rows.append((c, name_map.get(c, c), chg))
    if not rows:
        return None
    avg = np.mean([x[2] for x in rows])
    lines = [f"📋 昨日推荐今日表现 ({prev['date']} → 今): 命中 {hit}/{len(rows)} "
             f"({hit/len(rows):.0%}), 均 {avg:+.2%}"]
    for c, n, chg in sorted(rows, key=lambda x: -x[2])[:5]:
        lines.append(f"  {n}({c}) {chg:+.2%}")
    return "\n".join(lines)


# ============ 报告 ============
def build_report(date, session, recs, mq, outlook, review, name_map, macro_info=None) -> str:
    session_label = SESSION_LABELS.get(session, session)
    lines = [f"# 📈 明日操作参考 {date} {session_label}", "",
             f"## 🌐 明日大盘", outlook, ""]
    if macro_info and macro_info.get("n_markets"):
        lean = "risk-off" if macro_info["tilt"] > 0 else "risk-on"
        lines += [f"🌍 宏观基调(Polymarket): {lean} {macro_info['tilt']:+.2f}"
                  f"(命中{macro_info['n_markets']}个市场)", ""]
    lines += [f"## 🎯 推荐候选 Top {len(recs)}", ""]
    for i, r in enumerate(recs, 1):
        tag = "⭐自选" if r["is_watch"] else ""
        p = r["plan"]
        ind = r.get("industry", "") or "—"
        hot = f" 🔥主线({r['sector_ct']})" if r.get("sector_ct", 0) >= 2 else ""
        vol = f" 放量{r['amt_ratio']:.1f}x" if r.get("amt_ratio", 0) >= 1.5 else ""
        fund = []
        if r.get("pe") is not None:
            fund.append(f"PE{r['pe']}")
        if r.get("roe") is not None:
            fund.append(f"ROE{r['roe']}%")
        fund_s = ("  💰 " + " ".join(fund)) if fund else ""
        gap = r.get("sector_gap")
        gap_s = (f"  📊超额{gap:+.1f}pct(行业均{r['sector_ret']:+.1f}%,样本{r['sector_n']}只)"
                 if gap is not None else "")
        lines += [
            f"**{i}. {r['name']}({r['code']})** 分{r['score_z']:+.2f} [{r['top_driver']}] {tag}",
            f"  🏷 {ind}{hot}{vol}{fund_s}{gap_s}",
            f"  现价 ¥{r['last_close']:.2f} | 买入 {p['buy_lo']}~{p['buy_hi']} | "
            f"止损 {p['stop']}(-{p['stop_pct']:.0%}) | 止盈 {p['target']}(+{p['tgt_pct']:.0%})",
            f"  ⏱ {p['entry']}", ""]
    if review:
        lines += ["## 🔁 闭环回看", review, ""]
    lines += ["---",
              "🧮 打分: 量价6因子80% + 基本面质量-价值(PE/PB/ROE)20%",
              "🛡 风控: 已过滤 ST/微盘 + 行业中性(同行业≤2只) + Top20 分散",
              "📊 超额收益 = 候选池内同行业样本均值之差, 非官方行业指数(样本<3只不显示)",
              "⚠️ 纪律化候选, 非投资建议; 单因子 IC 未达显著, 务必带止损、轻仓验证。"]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["watch", "top", "both"], default="top",
                    help="候选池: top=成交额Top800(默认, 每日自动刷新); watch=固定自选池"
                         "(config/user_watchlist.yaml, 已停用超3个月未更新); both=两者合并")
    ap.add_argument("--top", type=int, default=20, help="推荐数量 (Top10 太集中, 默认20)")
    ap.add_argument("--max-per-industry", type=int, default=2, help="行业中性: 同行业最多几只")
    ap.add_argument("--min-mcap-yi", type=float, default=40, help="微盘过滤: 流通市值<该值(亿)剔除")
    ap.add_argument("--qv-weight", type=float, default=0.2, help="基本面质量-价值分权重 (量价占 1-该值)")
    ap.add_argument("--bars", type=int, default=120)
    ap.add_argument("--no-llm", action="store_true", help="关闭 LLM 明日展望")
    ap.add_argument("--macro-tilt", action="store_true",
                    help="启用 Polymarket 宏观基调调节因子权重 (默认关, 未经本项目"
                         "历史数据验证的假设, 建议先观察 2-4 周再决定是否默认开启)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--session", choices=["am", "pm"], default=None,
                    help="报告时段: am=08:50, pm=14:30; 不传则按当前时间自动判断")
    # 多智能体辩论层 (因子候选 → 辩论 → 否决+重排); 默认关, 开启后双榜存档做 A/B
    ap.add_argument("--debate", action="store_true",
                    help="因子候选后加多智能体辩论层 (否决+重排). 默认关 (纯因子)")
    ap.add_argument("--debate-backend", default=os.getenv("ADVISOR_DEBATE_BACKEND", "qwen"),
                    help="辩论后端 (qwen/deepseek/dmxapi/mock/...), 默认 env ADVISOR_DEBATE_BACKEND 或 qwen")
    ap.add_argument("--debate-model", default=os.getenv("ADVISOR_DEBATE_MODEL", "qwen-plus"),
                    help="辩论模型, 默认 qwen-plus")
    ap.add_argument("--debate-weight", type=float, default=0.5,
                    help="重排时因子分权重 (辩论权重=1-该值), 默认 0.5")
    ap.add_argument("--debate-endorse-th", type=float, default=0.7,
                    help="赞同阈值: 看多+放行+信心≥该值 → 强赞同置顶, 默认 0.7")
    ap.add_argument("--debate-pool", type=int, default=40,
                    help="辩论候选池上限 (否决后从池里补票直到填满 --top), 默认 40")
    ap.add_argument("--debate-concurrency", type=int, default=3, help="辩论并发数")
    ap.add_argument("--debate-rounds", type=int, default=1, help="Bull/Bear 反驳轮数")
    args = ap.parse_args()

    date = datetime.now().strftime("%Y-%m-%d")
    session = _report_session(args.session or _infer_session())
    session_label = SESSION_LABELS.get(session, session)
    report_id = _report_id(date, session)
    print("=" * 60)
    print(f"  每日操作参考 daily_advisor {date} {session_label} | scope={args.scope}")
    print("=" * 60)
    ks = bt._load_klineshare()
    if not ks.health():
        print("✗ klineshare 不可用"); return 1

    codes, watch_set, name_map = build_universe(ks, args.scope)
    print(f"  股票池 {len(codes)} 只, 拉日K (bars={args.bars})...")
    close, open_, amount = bt.build_panels(ks, codes, args.bars)

    # 0) Polymarket 宏观基调 (默认关; 只影响本次打分用的临时权重, 不写回 advisor_weights.json)
    macro_info = None
    weights_today = WEIGHTS
    if args.macro_tilt:
        from data_adapter.polymarket import compute_macro_tilt
        macro_info = compute_macro_tilt()
        weights_today = apply_macro_tilt(WEIGHTS, macro_info["tilt"])
        print(f"  [宏观基调] Polymarket tilt={macro_info['tilt']:+.2f} "
              f"(命中{macro_info['n_markets']}个市场)")

    # 1) 量价 6 因子给全池打分
    scored, zmat_raw = score_universe(close, amount, weights=weights_today)
    last = close.iloc[-1]
    ret = close.iloc[-1] / close.iloc[-2] - 1  # 当日涨跌幅 (同 market_quant 口径)
    # 2) 漏斗: 取足够宽的候选(过滤会淘汰不少), 拉行业+流通市值
    top_k = min(len(scored), max(args.top * 5, 80))
    print(f"  量价打分完成, 对 Top-{top_k} 拉行业+流通市值 (行业中性/微盘过滤)...")
    meta = fetch_meta(ks, list(scored.index[:top_k]))
    ind_map = {c: m["industry"] for c, m in meta.items()}
    # 2b) 板块差距: 扩大行业标签覆盖到全池(而非仅 top_k), 算候选池内行业均值更靠谱
    extra_codes = [c for c in close.columns if c not in meta]
    meta_wide_ind = dict(ind_map)
    if extra_codes:
        print(f"  拉剩余 {len(extra_codes)} 只行业标签 (算板块差距)...")
        meta_wide_ind.update({c: m["industry"] for c, m in fetch_meta(ks, extra_codes).items()})
    sret = sector_returns(ret, meta_wide_ind)
    # 3) 叠加 板块热度 + 量能资金代理, 综合重排
    ranked = enrich_and_rerank(close, amount, scored, ind_map, top_k)

    # 4) 融合基本面质量-价值分 (量价 (1-w) + 基本面 w, 默认 80/20)
    qv = compute_quality_value(meta, last)
    if not qv.empty:
        cz = (ranked["combo"] - ranked["combo"].mean()) / (ranked["combo"].std() + 1e-9)
        ranked = ranked.assign(qv_z=qv.reindex(ranked.index).fillna(0.0))
        ranked["final"] = (1 - args.qv_weight) * cz + args.qv_weight * ranked["qv_z"]
        ranked = ranked.sort_values("final", ascending=False)
        print(f"  已融合基本面质量-价值分 (量价{1-args.qv_weight:.0%} + 基本面{args.qv_weight:.0%})")
    else:
        ranked = ranked.assign(qv_z=0.0)

    ma5 = close.iloc[-5:].mean()
    ma20 = close.iloc[-20:].mean()
    min_mcap = args.min_mcap_yi * 1e8
    # 开辩论时收集更大的候选池 (召回储备): 辩论否决后可从池里补票直到填满 --top
    collect_n = args.top
    if args.debate:
        collect_n = min(len(ranked), max(args.top * 4, args.debate_pool))
    recs, ind_cnt = [], {}
    for code in ranked.index:
        if len(recs) >= collect_n:
            break
        nm = name_map.get(code, "")
        if "ST" in nm.upper():                         # ① ST/*ST 过滤
            continue
        m = meta.get(code, {})
        mcap = m.get("float_shares", 0) * float(last.get(code, 0) or 0)
        if mcap and mcap < min_mcap:                    # ② 微盘过滤 (流通市值)
            continue
        ind = m.get("industry", "") or "其他"
        if ind_cnt.get(ind, 0) >= args.max_per_industry:  # ③ 行业中性 (同行业≤N只)
            continue
        rr = ranked.loc[code]
        px = float(last[code]); eps = m.get("eps", 0.0); bps = m.get("bps", 0.0)
        ind_ret, ind_n = sret.get(ind, (None, 0))
        stock_ret = float(ret.get(code)) if code in ret.index and pd.notna(ret.get(code)) else None
        sector_gap = (stock_ret - ind_ret) if (stock_ret is not None and ind_ret is not None) else None
        recs.append({
            "code": code, "name": nm or code,
            "is_watch": code in watch_set,
            "score_z": float(rr.get("final", rr["combo"])),
            "top_driver": scored.loc[code, "top_driver"],
            "industry": ind, "sector_ct": int(rr["sector_ct"]),
            "amt_ratio": float(rr["amt_ratio"]), "vol_z": float(rr["vol_z"]),
            "qv_z": round(float(rr.get("qv_z", 0.0)), 2),
            "pe": round(px / eps, 1) if eps > 0 else None,
            "pb": round(px / bps, 1) if bps > 0 else None,
            "roe": round(eps / bps * 100, 1) if bps > 0 else None,
            "float_mcap_yi": round(mcap / 1e8, 1) if mcap else None,
            "last_close": px,
            "sector_ret": round(ind_ret * 100, 2) if ind_ret is not None else None,
            "sector_gap": round(sector_gap * 100, 2) if sector_gap is not None else None,
            "sector_n": ind_n,
            "plan": price_plan(px, float(ma5[code]), float(ma20[code])),
        })
        ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

    # 纯因子基线榜 (A/B 对照; 取候选池前 --top, 深拷贝防止辩论层污染 plan 等嵌套字段)
    import copy
    recs_factor = copy.deepcopy(recs[:args.top])

    # ── 多智能体辩论层: 否决 + 重排 + 赞同, 空则从池里补票 (可选, --debate) ──
    if args.debate:
        import asyncio
        from llm_layer.advisor_debate import debate_fill, build_local_blobs
        print(f"\n  🧠 多智能体辩论层: 候选池 {len(recs)} 只 (目标 {args.top}) → "
              f"backend={args.debate_backend}/{args.debate_model}, 并发 {args.debate_concurrency}...")
        try:
            # 自建本地 blob: 用已在手的 klineshare 面板 + rec 字段, 不依赖 akshare
            blobs = build_local_blobs(recs, close=close, amount=amount, ma5=ma5, ma20=ma20)
            recs_debate, meta_d = asyncio.run(debate_fill(
                recs, blobs=blobs, top=args.top,
                backend=args.debate_backend, model=args.debate_model,
                concurrency=args.debate_concurrency, debate_rounds=args.debate_rounds,
                factor_w=args.debate_weight, debate_w=1.0 - args.debate_weight,
                endorse_th=args.debate_endorse_th,
            ))
            n_endorsed = sum(1 for r in recs_debate if r.get("debate_endorsed"))
            print(f"  辩论完成: 辩 {meta_d['debated']} 只 → 存活 {meta_d['survivors']} 只 "
                  f"(否决 {meta_d['vetoed']}, 强赞同 {n_endorsed} 置顶"
                  + (f", 兜底存疑 {meta_d['forced']}" if meta_d.get("forced") else "") + ")")
            recs = recs_debate
        except Exception as e:
            print(f"  ⚠️ 辩论层失败, 回落纯因子榜: {e}")
            recs = recs[:args.top]
    else:
        recs = recs[:args.top]

    mq = market_quant(close)
    us_overnight = ""
    if session == "am":  # pm 场次隔夜数据已过时, 跳过省一次外部调用
        try:
            from data_adapter.us_market import fetch_overnight_us, format_summary
            us_overnight = format_summary(fetch_overnight_us())
        except Exception:
            us_overnight = ""
    outlook = market_outlook_llm(mq, [r["name"] for r in recs], use_llm=not args.no_llm,
                                 us_overnight=us_overnight)
    review = review_yesterday(close, name_map, date)

    report = build_report(date, session, recs, mq, outlook, review, name_map, macro_info)
    print("\n" + report)

    # 因子截面面板 (全池未加权 z + 收盘价): 供次日 daily_review 算每因子真实 IC
    ic_panel = {}
    for code in scored.index:
        if code not in zmat_raw.index:
            continue
        zrow = zmat_raw.loc[code]
        zd = {f: round(float(zrow[f]), 4) for f in WEIGHTS if pd.notna(zrow.get(f))}
        if zd:
            ic_panel[code] = {"c": round(float(last[code]), 3), "z": zd}

    # 存档 (供次日回看 + IC 计算)
    # 双榜: recommendations=主榜(开辩论则为辩论榜, 否则纯因子); recommendations_factor=纯因子基线 (A/B)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / f"{report_id}.json").write_text(json.dumps({
        "date": date,
        "session": session,
        "session_label": session_label,
        "report_id": report_id,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "market": mq,
        "outlook": outlook,
        "debate_enabled": bool(args.debate),
        "macro_tilt": macro_info,
        "recommendations": recs, "recommendations_factor": recs_factor,
        "ic_panel": ic_panel}, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    print(f"\n  存档: output/daily_report/{report_id}.json"
          + (" (双榜 A/B: 辩论 + 纯因子)" if args.debate else ""))

    ok = wechat_send(report, title=f"明日操作参考 {date} {session_label}", dry_run=args.dry_run)
    if args.dry_run:
        print("  (dry-run, 未实际推送)")
    else:
        print(f"  {'✓ 微信已推送' if ok else '✗ 推送失败(检查 SERVERCHAN_SENDKEY)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
