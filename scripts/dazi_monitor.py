"""dazi_monitor — 盘中大单异动实时盯盘 + Server酱推送 (Windows 可用).

设计 (BOS 大单异动指数 V3, 详见对话方案):
    大单异动 = 流动性异动(35%) × 价格确认(30%) × 资金确认(25%) × 活跃度过滤(10%)
    前三项必选, 第四项过滤; 连续 ≥2 根 1 分钟确认; 输出 S/A/B/C 分级.

核心指标 (全部无量纲/相对, 跨价格可比 — 低价股不再靠绝对手数):
    量比      = 近5分钟成交量 / 过去30分钟的5分钟均量   (滚动基准, 避开时段规律差异)
    涨速+结构 = 近5分钟涨幅 且 站上VWAP 且 创分时新高    (过滤对倒/出货)
    资金确认  = 近5分钟主力净流入>0 且 当日外盘占比≥阈    (外盘=近似主动买, 当日累计)
    活跃度    = 换手率 + 近5分钟成交额≥金额闸            (金额闸挡掉"2元股1000手=20万"误报)
    regime    = 上证站上5日线则用基准阈值, 弱市抬高量比/涨幅要求

数据源: 100% 东财免费实时接口 (1分钟K / stock 快照 / fflow 分钟资金流), 无 akshare 依赖.
推送:   Server酱 (sctapi.ftqq.com), 纯 HTTP POST; SendKey 读 .env 的 SERVERCHAN_SENDKEY.

用法:
    python scripts/dazi_monitor.py                 # 常驻循环, 交易时段自动轮询
    python scripts/dazi_monitor.py --once           # 只扫一轮 (调试/任务计划)
    python scripts/dazi_monitor.py --once --scope watch   # 只扫自选池
    python scripts/dazi_monitor.py --once --dry-run # 不推送, 打印命中信号
    python scripts/dazi_monitor.py --force          # 忽略交易时段限制 (调试)

数据现实 (诚实说明):
    · 主动买占比 MVP 用"当日累计外盘/(外盘+内盘)"近似, 逐笔真·主动买需 level2 (v2)
    · 主力净流入分钟接口有秒级~分钟级滞后, 当辅助确认, 不当唯一触发
    · 涨跌家数 regime 成本高, MVP 用指数5日线轻量替代 (v2 升级)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time as _time
from dataclasses import dataclass, field
from datetime import datetime, time
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import yaml

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from data_adapter import klineshare as ks  # noqa: E402

STATE = ROOT / "output" / "real_positions" / "dazi_state.json"
WATCHLIST = ROOT / "config" / "user_watchlist.yaml"
TOP_CACHE = ROOT / "output" / "universe_top800.txt"

# ---- .env 加载 (SERVERCHAN_SENDKEY 等) ----
_env = ROOT / ".env"
if _env.exists():
    for _line in _env.read_text(encoding="utf-8").splitlines():
        if "=" in _line and not _line.strip().startswith("#"):
            _k, _v = _line.split("=", 1)
            os.environ.setdefault(_k.strip(), _v.strip())

_UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
       "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")
_UT = "fa5fd1943c7b386f172d6893dbfba10b"


# ============ 东财接口封装 (requests → curl fallback) ============
def _em_get(url: str, params: dict, retries: int = 2, timeout: int = 6) -> dict | None:
    """非大陆 IP (如新加坡服务器) 访问 push2.eastmoney.com 会被 302 到
    push2delay.eastmoney.com (东财自己的非大陆延迟行情策略, 实测延迟很小).
    curl 必须带 -L 跟随重定向, 否则拿到的是空的 302 响应体 (曾经悄悄失败过);
    -4 强制 IPv4, 该服务器 IPv6 出口不通, 默认 curl 走 IPv6 会直接连接失败.
    """
    full = f"{url}?{urlencode(params)}"
    for attempt in range(retries):
        try:
            import requests
            r = requests.get(url, params=params, timeout=0.8,   # 短超时: 连不通就让位 curl
                             headers={"User-Agent": _UA,
                                      "Referer": "https://quote.eastmoney.com/"})
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        try:
            out = subprocess.run(
                ["curl", "-s", "-4", "-L", "-A", _UA,
                 "-H", "Referer: https://quote.eastmoney.com/",
                 "--max-time", str(timeout), full],
                capture_output=True, timeout=timeout + 2)   # bytes: 东财是 utf-8, 不能让 Windows 用 gbk 解
            if out.returncode == 0 and out.stdout:
                return json.loads(out.stdout.decode("utf-8", "replace"))
        except Exception:
            if attempt == retries - 1:
                return None
        _time.sleep(0.6 * (attempt + 1))
    return None


def _secid(code: str) -> str:
    code = str(code).zfill(6)
    return f"1.{code}" if code.startswith("6") else f"0.{code}"


@dataclass
class Snapshot:
    """stock/get 实时快照 (换手率/流通盘/内外盘)."""
    code: str
    name: str
    price: float
    prev_close: float
    pct_chg: float          # %
    volume: float           # 手 (当日累计)
    amount: float           # 元 (当日累计)
    outer: float            # 外盘 手 (主动买近似)
    inner: float            # 内盘 手 (主动卖近似)
    float_shares: float     # 流通股本 股
    float_mcap: float       # 流通市值 元
    turnover: float         # 换手率 %

    @property
    def buy_ratio(self) -> float:
        tot = self.outer + self.inner
        return self.outer / tot if tot > 0 else 0.5


def fetch_snapshot(code: str) -> Snapshot | None:
    fields = ("f43,f45,f46,f47,f48,f49,f57,f58,f60,f85,f117,f161,f168,f170")
    d = _em_get("https://push2.eastmoney.com/api/qt/stock/get",
                {"secid": _secid(code), "ut": _UT, "fields": fields})
    dat = (d or {}).get("data") or {}
    if not dat or not dat.get("f43") or dat.get("f43") in (0, "-"):
        return None
    try:
        return Snapshot(
            code=str(code).zfill(6), name=dat.get("f58", ""),
            price=dat["f43"] / 100, prev_close=dat["f60"] / 100,
            pct_chg=dat.get("f170", 0) / 100,
            volume=float(dat.get("f47") or 0), amount=float(dat.get("f48") or 0),
            outer=float(dat.get("f49") or 0), inner=float(dat.get("f161") or 0),
            float_shares=float(dat.get("f85") or 0), float_mcap=float(dat.get("f117") or 0),
            turnover=float(dat.get("f168") or 0) / 10000)   # f168 单位 0.01%, 宁德 13→0.13%
    except (KeyError, TypeError):
        return None


def fetch_minutes(code: str) -> pd.DataFrame:
    """今日 1 分钟 K: dt/open/close/high/low/volume/amount(元).

    klineshare 为主 (period=60, /v1/kline 无每日配额 300次/分钟, 实测数据正常).
    push2his.eastmoney.com(东财分钟K)从本服务器网络路径不稳定 —— TLS 握手能
    完整走完但 HTTP 请求发出去没有响应, 也出现过连接直接被拒, 两种失败模式都
    实测复现过, 不是 -4/-L 这类客户端参数能修的 (与 push2/push2delay 的重定向
    问题不同), 保留作兜底(如本地 Windows 跑, 那边东财直连本来就通).

    注: klineshare volume 单位是股, 东财是手(100股), 相差100倍; 但下游只用
    volume 算比率(量比), 比率跟单位无关, 不影响信号计算; amount(元)两边口径一致.
    """
    try:
        kdf = ks.fetch_kline(code, period=60, count=50)
        if not kdf.empty:
            return kdf.rename(columns={"date": "dt"})[
                ["dt", "open", "close", "high", "low", "volume", "amount"]]
    except Exception as e:
        logger_msg = f"klineshare 分钟K失败 ({e.__class__.__name__}), 尝试东财兜底"
        print(f"  ⚠️ {logger_msg}")

    today = datetime.now().strftime("%Y%m%d")
    d = _em_get("https://push2his.eastmoney.com/api/qt/stock/kline/get",
                {"secid": _secid(code), "ut": _UT,
                 "fields1": "f1,f2,f3,f4,f5,f6",
                 "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
                 "klt": "1", "fqt": "1", "beg": today, "end": today, "lmt": "1000"})
    kl = ((d or {}).get("data") or {}).get("klines") or []
    rows = []
    for line in kl:
        p = line.split(",")
        rows.append({"dt": p[0], "open": float(p[1]), "close": float(p[2]),
                     "high": float(p[3]), "low": float(p[4]),
                     "volume": float(p[5]), "amount": float(p[6])})
    return pd.DataFrame(rows)


def fetch_main_net_recent(code: str, minutes: int = 5) -> float | None:
    """近 N 分钟主力净流入增量 (元). f52 是当日累计, 取末根 - 末N根之差."""
    d = _em_get("https://push2.eastmoney.com/api/qt/stock/fflow/kline/get",
                {"secid": _secid(code), "ut": _UT,
                 "fields1": "f1,f2,f3,f7", "fields2": "f51,f52", "klt": "1", "lmt": "0"})
    kl = ((d or {}).get("data") or {}).get("klines") or []
    if len(kl) < minutes + 1:
        return None
    cum = [float(x.split(",")[1]) for x in kl]
    return cum[-1] - cum[-1 - minutes]


# ============ 股票池 ============
def load_watchlist() -> list[str]:
    if not WATCHLIST.exists():
        return []
    data = yaml.safe_load(WATCHLIST.read_text(encoding="utf-8")) or {}
    return [str(x["code"]).zfill(6) for x in data.get("watchlist", []) if x.get("code")]


def load_top() -> list[str]:
    if not TOP_CACHE.exists():
        return []
    lines = TOP_CACHE.read_text(encoding="utf-8").splitlines()
    return [x.strip() for x in lines if x.strip() and not x.startswith("#")]


def load_universe(scope: str) -> tuple[list[str], set[str]]:
    """返回 (codes 去重, watch_set). scope: watch|top|both."""
    watch = load_watchlist()
    top = load_top()
    watch_set = set(watch)
    if scope == "watch":
        codes = watch
    elif scope == "top":
        codes = top
    else:
        seen, codes = set(), []
        for c in watch + top:            # 自选优先
            if c not in seen:
                seen.add(c); codes.append(c)
    return codes, watch_set


def fetch_movers(limit: int = 150) -> list[str]:
    """全市场实时涨幅榜 top N — 单次 HTTP, 免费无配额, 覆盖全市场(~5000只).

    watch/top 两个 scope 都来自静态文件(自选池手动维护 / Top800 是昨日成交额快照),
    今天临时放量的股票(昨天不活跃)结构性不在这两个池子里, 再怎么扩大静态池也抓不到。
    这里直接按今日实时涨跌幅对全市场排序取 top N, 不依赖任何预缓存名单, 作为第三条
    独立输入源, 专门补上"昨天不活跃/今天突然放量"这个缺口。
    """
    d = _em_get("https://push2.eastmoney.com/api/qt/clist/get",
                {"pn": 1, "pz": limit, "po": 1, "fid": "f3",     # f3 = 涨跌幅排序
                 "fs": "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23",       # A股
                 "fields": "f12,f14,f3", "ut": _UT})
    diff = ((d or {}).get("data") or {}).get("diff") or []
    if isinstance(diff, dict):          # 部分 clist/get 响应变体是 {"0": {...}, "1": {...}}
        diff = list(diff.values())
    return [str(x["f12"]).zfill(6) for x in diff if x.get("f12")]


# ============ 信号计算 ============
@dataclass
class Signal:
    code: str
    name: str
    price: float
    pct_chg: float
    level: str                    # S/A/B/C
    bos: float                    # 0-100
    vol_ratio: float
    ret5: float                   # 近5分钟涨幅
    amt5: float                   # 近5分钟成交额 元
    buy_ratio: float
    main_net5: float | None       # 近5分钟主力净流入 元
    above_vwap: bool
    new_high: bool
    turnover: float
    reasons: list[str] = field(default_factory=list)


# regime 调节后的阈值
@dataclass
class Thresh:
    vr_S: float = 4.0; vr_A: float = 3.0; vr_B: float = 2.0
    ret_S: float = 0.020; ret_A: float = 0.015; ret_B: float = 0.010
    buy_S: float = 0.70
    turn_S: float = 0.005          # 换手率 0.5%
    amt_floor: float = 5_000_000   # 近5分钟成交额金额闸 500万


def compute_signal(snap: Snapshot, mdf: pd.DataFrame, main_net5: float | None,
                   th: Thresh) -> Signal | None:
    """在快照 + 分钟K 上算 BOS 与分级. 不满足 B 级基础(量比/涨/金额/持续)返回 None."""
    if len(mdf) < 7:
        return None
    vol = mdf["volume"]
    amt = mdf["amount"]
    close = mdf["close"]

    # --- 量比: 近5分钟量 / 过去30分钟的5分钟均量 (逐根滚动, 取最近2根做持续性) ---
    vol5 = vol.rolling(5).sum()
    base = vol.rolling(30, min_periods=10).mean() * 5      # 过去30分钟均量 × 5
    ratio = (vol5 / base.replace(0, float("nan")))
    vr = float(ratio.iloc[-1]) if pd.notna(ratio.iloc[-1]) else 0.0
    vr_prev = float(ratio.iloc[-2]) if pd.notna(ratio.iloc[-2]) else 0.0

    # --- 涨速 (近5分钟) + 持续性 (最近2根5分钟涨幅) ---
    ret5 = float(close.iloc[-1] / close.iloc[-6] - 1)
    ret5_prev = float(close.iloc[-2] / close.iloc[-7] - 1)

    # --- 价格结构: VWAP / 分时新高 ---
    vwap = float((amt.cumsum().iloc[-1]) / max(vol.cumsum().iloc[-1] * 100, 1))  # 手→股
    above_vwap = snap.price >= vwap
    new_high = snap.price >= float(mdf["high"].iloc[:-1].max() or 0)

    # --- 活跃度: 近5分钟成交额金额闸 + 换手 ---
    amt5 = float(amt.iloc[-5:].sum())

    # --- B 级基础门槛 (必须全过, 否则不是信号) ---
    #   量比≥B 且 涨速≥B 且 金额闸 且 持续(最近2根都放量上涨)
    persist = (vr >= th.vr_B and vr_prev >= th.vr_B and ret5 > 0 and ret5_prev > 0)
    base_ok = (vr >= th.vr_B and ret5 >= th.ret_B and amt5 >= th.amt_floor
               and above_vwap and persist)
    if not base_ok:
        return None

    # --- 分级 (硬规则, 从高到低) ---
    main_pos = (main_net5 is None) or (main_net5 > 0)
    reasons = []
    if (vr >= th.vr_S and ret5 >= th.ret_S and main_pos and main_net5 not in (None,)
            and snap.buy_ratio >= th.buy_S and snap.turnover >= th.turn_S and new_high):
        level = "S"
        reasons.append("机构扫货: 量比/涨速/主力/外盘/换手全满足")
    elif vr >= th.vr_A and ret5 >= th.ret_A and (main_net5 is None or main_net5 > 0):
        level = "A"
        reasons.append("主力介入: 量比≥%.0f 涨≥%.1f%% 主力净流入>0" % (th.vr_A, th.ret_A * 100))
    else:
        level = "B"
        reasons.append("资金异动: 量比≥%.0f 涨≥%.1f%%" % (th.vr_B, th.ret_B * 100))
    if new_high:
        reasons.append("创分时新高")
    if snap.buy_ratio >= 0.6:
        reasons.append("外盘占比 %.0f%%" % (snap.buy_ratio * 100))

    # --- BOS 0-100: 四维加权 (各维度先压到 0-1) ---
    def cap(x, lo, hi):
        return max(0.0, min(1.0, (x - lo) / (hi - lo)))
    liq = cap(vr, th.vr_B, th.vr_S + 1)                      # 量比 2→5
    prc = 0.6 * cap(ret5, 0, th.ret_S + 0.005) + 0.2 * above_vwap + 0.2 * new_high
    fund = 0.5 * cap(snap.buy_ratio, 0.45, 0.75) + \
           0.5 * (1.0 if (main_net5 and main_net5 > 0) else 0.3 if main_net5 is None else 0.0)
    act = cap(snap.turnover, 0, th.turn_S * 2)
    bos = round(100 * (0.35 * liq + 0.30 * prc + 0.25 * fund + 0.10 * act), 1)

    return Signal(
        code=snap.code, name=snap.name, price=snap.price, pct_chg=snap.pct_chg,
        level=level, bos=bos, vol_ratio=round(vr, 2), ret5=ret5, amt5=amt5,
        buy_ratio=snap.buy_ratio, main_net5=main_net5,
        above_vwap=above_vwap, new_high=new_high, turnover=snap.turnover, reasons=reasons)


# ============ regime: 上证站上5日线? ============
def market_regime() -> tuple[str, Thresh]:
    """弱市抬高阈值, 减少熊市噪声. 失败则中性(基准阈值)."""
    d = _em_get("https://push2his.eastmoney.com/api/qt/stock/kline/get",
                {"secid": "1.000001", "ut": _UT, "fields1": "f1,f2,f3,f4,f5,f6",
                 "fields2": "f51,f53", "klt": "101", "fqt": "1", "lmt": "8"})
    kl = ((d or {}).get("data") or {}).get("klines") or []
    if len(kl) < 6:
        return "中性", Thresh()
    closes = [float(x.split(",")[1]) for x in kl]
    ma5 = sum(closes[-5:]) / 5
    if closes[-1] >= ma5:
        return "强(站上5日线)", Thresh()
    # 弱市: 抬高量比与涨幅门槛
    return "弱(跌破5日线)", Thresh(vr_A=3.5, vr_B=2.5, ret_A=0.018, ret_B=0.013)


# ============ 去重状态 ============
def load_state() -> dict:
    if STATE.exists():
        try:
            return json.loads(STATE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_state(s: dict):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")


def should_push(sig: Signal, state: dict, dedup_min: int = 30) -> bool:
    """同股同级 dedup_min 分钟内只推一次; 升级 (B→A→S) 立即再推."""
    rank = {"C": 0, "B": 1, "A": 2, "S": 3}
    last = state.get(sig.code, {})
    now = datetime.now()
    if last:
        if rank[sig.level] > rank.get(last.get("level", "C"), 0):
            return True                                   # 级别升高, 必推
        try:
            dt = datetime.fromisoformat(last.get("ts", ""))
            if (now - dt).total_seconds() < dedup_min * 60:
                return False
        except Exception:
            pass
    return True


# ============ Server酱推送 ============
def send_serverchan(title: str, md: str) -> bool:
    key = os.environ.get("SERVERCHAN_SENDKEY", "").strip()
    if not key:
        print("  ⚠️ 未配置 SERVERCHAN_SENDKEY (.env), 跳过推送")
        return False
    url = f"https://sctapi.ftqq.com/{key}.send"
    try:
        import requests
        r = requests.post(url, data={"title": title[:100], "desp": md}, timeout=15)
        ok = r.status_code == 200 and r.json().get("code", -1) == 0
        if not ok:
            print(f"  ⚠️ Server酱返回异常: {r.text[:150]}")
        return ok
    except Exception as e:
        # curl fallback
        try:
            out = subprocess.run(
                ["curl", "-s", "--max-time", "15", url,
                 "--data-urlencode", f"title={title[:100]}",
                 "--data-urlencode", f"desp={md}"],
                capture_output=True, timeout=18)
            return out.returncode == 0 and b'"code":0' in (out.stdout or b"")
        except Exception:
            print(f"  ⚠️ Server酱推送失败 ({e})")
            return False


_EMOJI = {"S": "🔴", "A": "🟠", "B": "🟡", "C": "⚪"}


def build_message(sig: Signal, is_watch: bool, regime: str, is_mover: bool = False) -> tuple[str, str]:
    tag = "自选" if is_watch else ("实时涨幅榜" if is_mover else "全市场")
    title = f"{_EMOJI[sig.level]}{sig.level}级大单 {sig.name} {sig.pct_chg:+.1f}% [{tag}]"
    main_txt = ("—" if sig.main_net5 is None else f"{sig.main_net5/1e4:+.0f}万")
    md = "\n".join([
        f"## {_EMOJI[sig.level]} {sig.level}级大单异动 — {sig.name}({sig.code})",
        "",
        f"**BOS 强度**: {sig.bos} / 100  |  **现价** ¥{sig.price:.2f} ({sig.pct_chg:+.2f}%)",
        "",
        f"- 量比(近5分钟): **{sig.vol_ratio}×**",
        f"- 近5分钟涨速: **{sig.ret5:+.2%}**  {'✅站上VWAP' if sig.above_vwap else ''}"
        f"  {'🆕创分时新高' if sig.new_high else ''}",
        f"- 近5分钟成交额: **¥{sig.amt5/1e4:.0f}万**",
        f"- 主力净流入(近5分钟): **{main_txt}**  |  外盘占比: **{sig.buy_ratio:.0%}**",
        f"- 换手率(当日): {sig.turnover:.2%}",
        "",
        f"**触发**: {' / '.join(sig.reasons)}",
        f"**池**: {tag}  |  **市场**: {regime}  |  {datetime.now():%H:%M:%S}",
    ])
    return title, md


# ============ 主流程 ============
def is_trading_hours() -> bool:
    now = datetime.now().time()
    return (time(9, 30) <= now <= time(11, 30)) or (time(13, 0) <= now <= time(15, 0))


def _process_one(code: str, th: Thresh) -> Signal | None:
    """单只完整链路: 快照 → 预筛 → 分钟K → 资金流 → 信号. 供线程池并发调用."""
    snap = fetch_snapshot(code)
    if snap is None:
        return None
    # 快速预筛: 未上涨/涨幅太小直接跳过, 省下分钟K + 资金流两次请求
    if snap.pct_chg < th.ret_B * 100:
        return None
    mdf = fetch_minutes(code)
    if mdf.empty:
        return None
    main_net5 = fetch_main_net_recent(code, minutes=5)
    return compute_signal(snap, mdf, main_net5, th)


def scan_once(codes: list[str], watch_set: set[str], th: Thresh, regime: str,
              state: dict, dry_run: bool, workers: int = 8,
              movers_set: frozenset[str] = frozenset()) -> int:
    """并发拉取全部候选 (本机 requests 每请求要等超时, 靠并发把等待重叠起来),
    推送/state 更新回主线程串行 (避免竞争)."""
    from concurrent.futures import ThreadPoolExecutor, as_completed
    hits = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_process_one, code, th): code for code in codes}
        for fut in as_completed(futs):
            code = futs[fut]
            try:
                sig = fut.result()
            except Exception:
                continue
            if sig is None:
                continue
            hits += 1
            is_watch = code in watch_set
            is_mover = (not is_watch) and code in movers_set
            tag_str = "[自选]" if is_watch else ("[实时涨幅]" if is_mover else "")
            print(f"  {_EMOJI[sig.level]}{sig.level} {sig.name}({code}) "
                  f"BOS{sig.bos} 量比{sig.vol_ratio}× 涨{sig.ret5:+.1%} "
                  f"额{sig.amt5/1e4:.0f}万 {tag_str}")
            if should_push(sig, state):
                title, md = build_message(sig, is_watch, regime, is_mover)
                if dry_run:
                    print("    [dry-run] " + title)
                else:
                    ok = send_serverchan(title, md)
                    print(f"    {'📤✓' if ok else '❌'} 推送")
                state[code] = {"level": sig.level, "bos": sig.bos,
                               "ts": datetime.now().isoformat()}
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scope", choices=["watch", "top", "both"], default="both")
    ap.add_argument("--once", action="store_true", help="只扫一轮 (任务计划/调试)")
    ap.add_argument("--dry-run", action="store_true", help="不推送, 只打印")
    ap.add_argument("--force", action="store_true", help="忽略交易时段限制")
    ap.add_argument("--watch-interval", type=int, default=90, help="自选池轮询秒")
    ap.add_argument("--full-interval", type=int, default=240, help="全市场轮询秒")
    ap.add_argument("--movers-limit", type=int, default=150, help="实时涨幅榜取前 N 只")
    ap.add_argument("--no-movers", action="store_true", help="关闭实时涨幅榜第三输入源")
    args = ap.parse_args()

    watch_codes, watch_set = load_universe("watch")
    all_codes, _ = load_universe(args.scope)

    def _pull_movers() -> list[str]:
        """实时涨幅榜: 补上"昨天不活跃/今天临时放量"这批静态池抓不到的票."""
        if args.no_movers or args.scope == "watch":
            return []
        try:
            return fetch_movers(args.movers_limit)
        except Exception as e:
            print(f"  ⚠️ 实时涨幅榜拉取失败 ({e.__class__.__name__}), 本轮跳过")
            return []

    movers = _pull_movers()
    movers_set = frozenset(movers)
    all_codes = list(dict.fromkeys(all_codes + movers))    # 去重, 保序

    print("=" * 60)
    print(f"  大单盯盘 dazi_monitor | scope={args.scope} | "
          f"自选 {len(watch_codes)} 只 / 全池 {len(all_codes)} 只 "
          f"(含实时涨幅榜 {len(movers)} 只)")
    regime_name, th = market_regime()
    print(f"  市场环境: {regime_name} | 量比门槛 B≥{th.vr_B} A≥{th.vr_A} S≥{th.vr_S}")
    print(f"  Server酱: {'已配置' if os.environ.get('SERVERCHAN_SENDKEY') else '未配置(将跳过推送)'}")
    print("=" * 60)

    state = load_state()

    if args.once:
        if not is_trading_hours() and not args.force:
            print(f"  非交易时段 {datetime.now():%H:%M}, --force 可强跑"); return 0
        n = scan_once(all_codes, watch_set, th, regime_name, state, args.dry_run,
                      movers_set=movers_set)
        save_state(state)
        print(f"  本轮命中 {n} 个信号")
        return 0

    # 常驻循环: 自选池高频, 全市场(含实时涨幅榜, 每轮重新拉取)低频
    print("  常驻循环启动 (Ctrl+C 退出)")
    last_full = 0.0
    try:
        while True:
            if not is_trading_hours() and not args.force:
                print(f"  ⏸ 非交易时段 {datetime.now():%H:%M}, 60s 后再检查")
                _time.sleep(60); continue
            regime_name, th = market_regime()
            # 每轮先扫自选池
            print(f"\n[{datetime.now():%H:%M:%S}] 扫自选池 {len(watch_codes)} 只 ({regime_name})")
            scan_once(watch_codes, watch_set, th, regime_name, state, args.dry_run)
            # 到点扫全市场 (每次重新拉实时涨幅榜, 涨幅榜是分钟级变化的, 不能只拉一次)
            if args.scope != "watch" and (_time.time() - last_full) >= args.full_interval:
                movers = _pull_movers()
                movers_set = frozenset(movers)
                top_codes, _ = load_universe(args.scope)
                scan_codes = list(dict.fromkeys(top_codes + movers))
                print(f"[{datetime.now():%H:%M:%S}] 扫全市场 {len(scan_codes)} 只 "
                      f"(含实时涨幅榜 {len(movers)} 只)")
                scan_once(scan_codes, watch_set, th, regime_name, state, args.dry_run,
                          movers_set=movers_set)
                last_full = _time.time()
            save_state(state)
            _time.sleep(args.watch_interval)
    except KeyboardInterrupt:
        print("\n  已停止")
        save_state(state)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
