"""真实数据适配器 — 把 data_providers 的各 mock 函数接到真实源.

真实源:
  - klineshare REST (data_adapter.klineshare): 实时/日K/公司资料 (纯 HTTP, 无 akshare)
  - 东财直连 (data_adapter.em_direct): 日K fallback
  - output/daily_report/{date}.json: daily_advisor 每日推荐 + ic_panel (真实且每日更新)
  - webapp.live_regime: 市场 regime (东财 HTTP)
  - scripts.backtest_klineshare: 现场重跑回测 (真实指标)

每个函数抛异常时由 data_providers 回退 mock, 所以这里失败不必兜底, 直接抛。
"""
from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = ROOT / "output" / "daily_report"

# 因子名 → 中文说明 (daily_report ic_panel 的 z 键)
_FACTOR_DESC = {
    "rev5": "5日反转", "mom20_skip5": "20日动量(跳5)", "lowvol20": "20日低波",
    "maxret20": "20日最大单日反转", "illiq20": "20日非流动性", "amt_trend": "成交额趋势",
}


# ==================== 底层 ====================
def _ks():
    """klineshare 模块 (data_adapter.__init__ 已懒加载解锁, 直接导即可)."""
    from data_adapter import klineshare
    return klineshare


def latest_report() -> dict:
    reps = sorted(REPORT_DIR.glob("20*.json"))
    if not reps:
        raise FileNotFoundError("无 daily_report, 先跑 daily_advisor")
    return json.loads(reps[-1].read_text(encoding="utf-8"))


def _scale01(z: float) -> float:
    """因子 z (约 ±3) → 0-1 显示分."""
    return round(min(1.0, max(0.0, 0.5 + float(z) / 6.0)), 3)


def _pos_pct(score01: float, action: str) -> float:
    """建议仓位(百分数). 按模型分分档, 遵守单票 15% 上限(config risk.max_position_per_stock).
    非 buy → 0."""
    if action != "buy":
        return 0.0
    if score01 >= 0.70:
        return 12.0
    if score01 >= 0.62:
        return 9.0
    if score01 >= 0.55:
        return 6.0
    return 4.0


def _daily_window(days: int) -> tuple[str, str]:
    end = date.today()
    start = end - timedelta(days=days)
    return start.strftime("%Y%m%d"), end.strftime("%Y%m%d")


# ==================== 市场状态 ====================
def _limit_up_count_cached() -> int | None:
    """真实涨停家数. klineshare limit_up 基础版 2 次/日 → 按日文件缓存, ≤1 次/日."""
    cache = REPORT_DIR / "_limit_up_count.json"
    today = date.today().isoformat()
    if cache.exists():
        try:
            d = json.loads(cache.read_text(encoding="utf-8"))
            if d.get("date") == today:
                return int(d["count"])
        except Exception:
            pass
    try:
        c = len(_ks().limit_up_pool())
    except Exception:
        return None
    try:
        cache.write_text(json.dumps({"date": today, "count": c}), encoding="utf-8")
    except Exception:
        pass
    return c


def market_regime() -> dict:
    from webapp.live_regime import fetch_live_regime
    r = fetch_live_regime()
    # 东财 hot_stocks 常超时 → 涨停家数降级为 0; 用 klineshare limit_up (按日缓存) 补真实值
    if not r.get("limit_up_count"):
        c = _limit_up_count_cached()
        if c is not None:
            r["limit_up_count"] = c
            if r.get("data_source", "").startswith("live"):
                r["data_source"] = "live (指数+涨停真实, breadth 降级)"
    return r


# ==================== 今日信号池 ====================
def today_signals(top_k: int = 20) -> pd.DataFrame:
    rep = latest_report()
    recs = rep.get("recommendations", [])[:top_k]
    if not recs:
        raise ValueError("recommendations 为空")
    track = {}
    tf = REPORT_DIR / "_track_state.json"
    if tf.exists():
        try:
            track = json.loads(tf.read_text(encoding="utf-8"))
        except Exception:
            track = {}
    rows = []
    for r in recs:
        code = r["code"]
        st = track.get(code)
        action = "hold" if st == "above" else "buy"      # in_buy/缺省 → buy
        score01 = _scale01(r.get("score_z", 0.0))
        # 辩论榜若有明确否决/存疑, 反映到动作
        if r.get("debate_view") == "bearish" or r.get("debate_forced"):
            action = "hold"
        rows.append({
            "代码": code, "名称": r.get("name", code),
            "模型分": score01,
            "动作": action,
            "仓位": _pos_pct(score01, action),   # 百分数 (页面 %.0f%% 显示)
            "主题": r.get("industry", "-") or "-",
            "参考价": round(float(r.get("last_close", 0) or 0), 2),
        })
    df = pd.DataFrame(rows)
    df.insert(0, "排名", range(1, len(df) + 1))
    return df


# ==================== 主题评分 (按行业聚合当日推荐, 真实派生) ====================
def theme_scores() -> pd.DataFrame:
    rep = latest_report()
    recs = rep.get("recommendations", [])
    if not recs:
        raise ValueError("recommendations 为空")
    by: dict[str, list] = {}
    for r in recs:
        ind = r.get("industry") or "其他"
        by.setdefault(ind, []).append(r)
    rows = []
    for ind, items in by.items():
        zs = [float(x.get("score_z", 0) or 0) for x in items]
        total = round(min(10.0, max(0.0, (np.mean(zs) + 3) / 6 * 10)), 2)
        top3 = [x["code"] for x in sorted(items, key=lambda x: -float(x.get("score_z", 0) or 0))[:3]]
        rows.append({"主题": ind, "总分": total, "个股数": len(items),
                     "龙头 top3": ", ".join(top3)})
    df = pd.DataFrame(rows).sort_values("总分", ascending=False).reset_index(drop=True)
    return df


# ==================== 资金分配 (按行业加权当日推荐, 真实派生) ====================
def portfolio_allocation(base_capital: float = 1_000_000, cash_ratio: float = 0.2) -> pd.DataFrame:
    rep = latest_report()
    recs = rep.get("recommendations", [])
    if not recs:
        raise ValueError("recommendations 为空")
    by: dict[str, float] = {}
    for r in recs:
        ind = r.get("industry") or "其他"
        by[ind] = by.get(ind, 0.0) + max(0.0, float(r.get("score_z", 0) or 0))
    total_w = sum(by.values()) or 1.0
    investable = base_capital * (1 - cash_ratio)
    rows = []
    for ind, w in sorted(by.items(), key=lambda kv: -kv[1]):
        share = w / total_w
        rows.append({"主题": ind, "分配(元)": int(share * investable), "占比": round(share * (1 - cash_ratio), 4)})
    rows.append({"主题": "现金保留", "分配(元)": int(base_capital * cash_ratio), "占比": round(cash_ratio, 4)})
    return pd.DataFrame(rows)


# ==================== 个股 ====================
def stock_kline(code: str, days: int = 120) -> pd.DataFrame:
    from data_adapter import em_direct
    start, end = _daily_window(max(540, days * 5))
    df = _ks().fetch_daily(code, start=start, end=end)
    if df is None or df.empty:
        df = em_direct.fetch_daily(code, start=start, end=end)
    if df is None or df.empty:
        raise ValueError(f"{code} 无日K")
    df = df.tail(days).copy()
    df["date"] = pd.to_datetime(df["date"])
    return df[["date", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def stock_factors(code: str) -> pd.DataFrame:
    rep = latest_report()
    z = ((rep.get("ic_panel") or {}).get(code) or {}).get("z") or {}
    if not z:
        raise ValueError(f"{code} 不在 ic_panel")
    rows = [{"因子": _FACTOR_DESC.get(f, f), "数值": round(float(v), 3),
             "说明": f} for f, v in z.items()]
    return pd.DataFrame(rows, columns=["因子", "数值", "说明"])


def stock_events(code: str, name: str = "") -> str:
    """该股近 72h 相关 radar 事件 (真实, 来自 memory.db). 替代页2 的 supply_chain_intel 占位桩."""
    from llm_layer.radar_events_helper import build_radar_summary_for_code
    return build_radar_summary_for_code(code, name, since_hours=72)


def stock_themes(code: str) -> list[str]:
    info = _ks().corp_info(code) or {}
    concepts = info.get("concepts") or []
    out = []
    for c in concepts:
        out.append(c.get("name") if isinstance(c, dict) else str(c))
    if not out and info.get("industry"):
        out = [info["industry"]]
    return out


def _fmt_mcap(v: float) -> str:
    if not v or v <= 0:
        return "N/A"
    if v >= 1e12:
        return f"{v/1e12:.2f}万亿"
    if v >= 1e8:
        return f"{v/1e8:.0f}亿"
    return f"{v/1e4:.0f}万"


def stock_info(code: str) -> dict:
    ks = _ks()
    info = ks.corp_info(code) or {}
    q = ks.realtime_quote(code) or {}
    price = q.get("price") or 0
    mcap = (info.get("total_shares") or 0) * float(price or 0)
    return {
        "code": code,
        "name": q.get("name") or code,
        "industry": info.get("industry") or "未知",
        "market_cap": _fmt_mcap(mcap),
    }


# ==================== 回测 (现场重跑 klineshare 回测, 真实指标) ====================
_BT_CACHE: dict = {}   # 按日内存缓存 (streamlit rerun 同进程复用, 避免每次重拉 ~26 只)


def backtest_report(topk: int = 10, freq: int = 5, aum: float = 1_000_000,
                    cost_k: float = 1.0, bars: int = 300) -> dict:
    ck = (date.today().isoformat(), topk, freq, bars)
    if ck in _BT_CACHE:
        return _BT_CACHE[ck]
    from scripts import backtest_klineshare as bt
    ks = bt._load_klineshare()
    codes = bt.DEFAULT_UNIVERSE
    close, open_, amount = bt.build_panels(ks, codes, bars)
    per_strat, per_bench, ics, turnovers, _q = bt.backtest(
        close, open_, amount, topk=topk, freq=freq, aum=aum, cost_k=cost_k)
    if len(per_strat) == 0:
        raise ValueError("回测无有效期")
    m = bt.metrics(per_strat, freq)
    mb = bt.metrics(per_bench, freq)
    ppy = 252 / freq
    n = len(per_strat)
    # 日期近似: 按 freq 交易日间隔倒推 (回测返回不含日期, x 轴为近似, 收益为真实)
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    strat_nav = np.cumprod(1 + per_strat)
    bench_nav = np.cumprod(1 + per_bench)
    curve = pd.DataFrame({"date": dates, "strategy": strat_nav,
                          "benchmark": bench_nav, "excess": strat_nav - bench_nav})
    ic_arr = np.asarray(ics, dtype=float)
    ic_dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=len(ic_arr))
    ic_df = pd.DataFrame({"date": ic_dates, "ic_daily": ic_arr,
                          "ic_20d": pd.Series(ic_arr).rolling(20).mean()})
    icir = float(ic_arr.mean() / (ic_arr.std() + 1e-12)) if len(ic_arr) else float("nan")
    stats = {
        "period": f"{dates[0]:%Y-%m-%d} → {dates[-1]:%Y-%m-%d}",
        "annual_return": m.get("annual_return", float("nan")),
        "annual_vol": float(per_strat.std() * np.sqrt(ppy)),
        "sharpe": m.get("sharpe", float("nan")),
        "max_drawdown": m.get("max_drawdown", float("nan")),
        "win_rate": m.get("win_rate", float("nan")),
        "avg_turnover": float(np.mean(turnovers)) if len(turnovers) else 0.0,
        "ic_mean": float(ic_arr.mean()) if len(ic_arr) else float("nan"),
        "icir": icir,
        "bench_annual": mb.get("annual_return", float("nan")),
        "excess_annual": m.get("annual_return", 0.0) - mb.get("annual_return", 0.0),
        "trade_count": n,
    }
    out = {"curve": curve, "ic": ic_df, "stats": stats}
    _BT_CACHE[ck] = out
    return out
