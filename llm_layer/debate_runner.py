"""多智能体辩论: 运行 + 持久化 (CLI 与网页共用的唯一入口).

run_debate  → 从 klineshare 组装真实输入, 跑 TradingAgentTeam.decide(), 落盘。
list/load   → 网页读回 output/debates/ 里的真实辩论记录 (页面 schema)。

    from llm_layer.debate_runner import run_debate, list_decisions, load_decision
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_layer import xml_parser as xp

_ROOT = Path(__file__).resolve().parent.parent
_DIR = _ROOT / "output" / "debates"


def _load(name: str, rel: str):
    """按文件路径直接加载模块, 绕过 data_adapter/__init__.py (它会 import akshare)."""
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def _load_env() -> None:
    """把 .env 灌进 os.environ (供 LLM backend 读 key)."""
    f = _ROOT / ".env"
    if not f.exists():
        return
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


# ==================== 运行 ====================
def build_inputs(code: str):
    """从 klineshare 组装 agent 所需的文本输入."""
    ks = _load("ks", "data_adapter/klineshare.py")
    rq = _load("rq", "webapp/realtime_quote.py")

    q = ks.realtime_quote(code) or {}
    name = q.get("name", code)
    k = ks.fetch_kline(code, count=120, adjust="forward")
    k["pct_chg"] = k["close"].pct_change() * 100        # fetch_kline 不带涨跌幅, 补算
    corp = ks.corp_info(code) or {}

    summ = rq.analyze_technicals(k)
    last = k.iloc[-1]
    r5 = (k["close"].iloc[-1] / k["close"].iloc[-6] - 1) * 100 if len(k) > 6 else float("nan")
    r20 = (k["close"].iloc[-1] / k["close"].iloc[-21] - 1) * 100 if len(k) > 21 else float("nan")
    mcap = (corp.get("total_shares", 0) or 0) * (q.get("price") or last["close"]) / 1e8

    tail = k.tail(20)
    kline_txt = "近20日(date close pct%): " + " ".join(
        f"{r.date}:{r.close:.2f}({r.pct_chg:+.1f})" for r in tail.itertuples())

    val = ks.valuation(code, price=q.get("price"))
    eps_ly = val.get("eps_last_year")
    pe_txt = "亏损(上年EPS<0)" if val.get("is_loss") else (
        f"{val['pe']:.1f}" if val.get("pe") else "NA")
    pb_txt = f"{val['pb']:.1f}" if val.get("pb") else "NA"
    fundamentals = (
        f"{name}({code}) 行业={corp.get('industry','?')}; 总市值≈{mcap:.0f}亿; "
        f"上年度EPS={eps_ly}; 每股净资产BPS={corp.get('bps')}; "
        f"PE(基于上年EPS)={pe_txt}; PB={pb_txt}; "
        f"概念={('/'.join(corp.get('concepts',[])[:8])) or '无'}. "
        f"[真实估值数据; 但 klineshare 无营收/毛利/ROE/负债/成长性, 请勿臆测这些指标]")
    indicators = (
        f"现价={q.get('price')}, 今涨={q.get('change_pct'):+.2f}%, "
        f"RSI14={summ.rsi14:.0f}, MACD={summ.macd_signal}, "
        f"布林位置={summ.boll_pos:+.2f}, ATR14={summ.atr14:.2f}, "
        f"均线={'多头' if summ.ma_info.get('all_above') else '空头' if summ.ma_info.get('all_below') else '站上MA20' if summ.ma_info.get('above_ma20') else 'MA20下'}, "
        f"近5日={r5:+.1f}%, 近20日={r20:+.1f}%, "
        f"技术共振: 多{summ.bullish_signals}/空{summ.bearish_signals} → {summ.directional_bias}")
    # 情绪面: 用 Radar 事件流(东财快讯, 实时)做真实新闻/舆情, 不再写死占位
    concepts = ('/'.join(corp.get('concepts', [])[:6])) or '无'
    try:
        from llm_layer.radar_events_helper import build_radar_summary_for_code
        radar_news = build_radar_summary_for_code(code, name, since_hours=72)
    except Exception as e:  # noqa: BLE001
        radar_news = (f"(Radar 新闻不可用: {e.__class__.__name__}; "
                      f"需先跑 scripts/radar_pull.py 拉东财快讯)")
    sentiment_data = (
        f"概念热度: {concepts}.\n"
        f"【近72h 该股相关新闻/舆情 — 东财快讯 Radar】\n{radar_news}")
    factor_score = (summ.bullish_signals - summ.bearish_signals) / 6.0
    return name, fundamentals, kline_txt, indicators, sentiment_data, factor_score, summ


def run_debate(code: str, backend: str = "qwen",
               model: str = "qwen-plus", rounds: int = 1):
    """跑一次完整多智能体辩论并落盘。Returns: (AgentDecision, record_dict)."""
    _load_env()
    ks = _load("ks", "data_adapter/klineshare.py")
    from llm_layer.agents import TradingAgentTeam

    if backend == "openai":                            # 走 DMXAPI
        os.environ.setdefault("OPENAI_API_KEY", os.environ.get("DMXAPI_API_KEY", ""))
        os.environ.setdefault("OPENAI_BASE_URL", os.environ.get("DMXAPI_BASE_URL", ""))

    if not ks.health():
        raise RuntimeError("klineshare 行情不可用, 无法组装真实输入")

    name, fund, kline, ind, sent, fscore, _summ = build_inputs(code)
    team = TradingAgentTeam(
        backend=backend, analyst_model=model, researcher_model=model,
        trader_model=model, risk_model=model, debate_rounds=rounds)
    macro = {"regime": "分化/震荡", "market_trend": "大盘弱分化,成长略强",
             "money_effect": "半导体/大硅片主线资金净流入", "events": "none"}
    port = {"total_value": 1_000_000, "current_position": 0, "available_cash": 1_000_000,
            "position_count": 0, "daily_pnl": 0, "current_drawdown": 0,
            "cash_ratio": 1.0, "industry_distribution": ""}

    dec = team.decide(
        code=code, name=name, fundamentals=fund, kline=kline,
        factor_score=fscore, indicators=ind, sentiment_data=sent,
        portfolio_state=port, macro_signals=macro)
    return dec, save_decision(dec, name)


# ==================== 持久化 (页面 schema) ====================
def _f(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _bull_bear_text(raw: str) -> str:
    """多/空 Hermes XML → 可读文本: 结论 + 论据."""
    sol = xp.extract_tag(raw, "SOLUTION").strip()
    rea = xp.extract_tag(raw, "REASONING").strip()
    if sol and rea:
        return f"{sol}\n\n论据: {rea}"
    return sol or rea or (raw or "").strip()


def _reason_of(raw: str) -> str:
    return (xp.extract_tag(raw, "REASONING").strip()
            or xp.extract_tag(raw, "EXPLANATION").strip()
            or (raw or "").strip()[:200])


def save_decision(dec: Any, name: str) -> dict:
    """AgentDecision → 页面 schema, 落盘 output/debates/<id>.json, 返回该记录."""
    when = datetime.now()
    code = dec.code
    dec_id = f"dec_{when:%Y%m%d_%H%M}_{code}"
    views = dec.analyst_views or {}
    traces = dec.raw_traces or {}

    def _analyst(key: str) -> dict:
        a = views.get(key) or {}
        return {
            "view": a.get("view", "neutral"),
            "score": _f(a.get("score")),
            "thinking": (a.get("thinking") or "").strip() or "（无输出）",
            "reasoning": (a.get("reasoning") or "").strip() or "（无输出）",
            "risk": (a.get("risk") or "").strip() or "（无输出）",
        }

    research = views.get("research") or {}
    rec = {
        "id": dec_id,
        "datetime": f"{when:%Y-%m-%d %H:%M}",
        "code": code,
        "name": name,
        "final_action": dec.action,
        "final_conviction": _f(dec.conviction, 0.5),
        "final_score": _f(dec.score),
        "risk_decision": dec.risk_decision or "approve",
        "analysts": {
            "fundamental": _analyst("fundamental"),
            "technical": _analyst("technical"),
            "sentiment": _analyst("sentiment"),
        },
        "debate_rounds": [
            {"round": rd.get("round", i),
             "bull": _bull_bear_text(rd.get("bull", "")),
             "bear": _bull_bear_text(rd.get("bear", ""))}
            for i, rd in enumerate(dec.debate_log or [])
        ],
        "judge": {
            "solution": research.get("view", "neutral"),
            "score": _f(research.get("score")),
            "conviction": _f(research.get("conviction"), 0.5),
            "reasoning": (research.get("reasoning") or "").strip() or "（无输出）",
            "explanation": (research.get("explanation") or "").strip() or "（无输出）",
        },
        "trader": {
            "action": dec.action,
            "size_pct": _f(dec.size_pct),
            "entry_price": _f(dec.price),
            "stop_loss_price": _f(dec.stop_loss_price),
            "take_profit_price": _f(dec.take_profit_price),
            "holding_days": int(_f(dec.holding_days, 5)),
            "reasoning": _reason_of(traces.get("trader", "")) or (dec.reasoning or "").strip(),
        },
        "risk_review": {
            "action": dec.risk_decision or "approve",
            "reasoning": _reason_of(traces.get("risk", "")) or "（无风控输出）",
        },
        "raw_xml": (traces.get("risk") or traces.get("researcher")
                    or traces.get("trader") or "").strip(),
    }
    _DIR.mkdir(parents=True, exist_ok=True)
    (_DIR / f"{dec_id}.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    return rec


_SUMMARY_KEYS = ("id", "datetime", "code", "name", "final_action",
                 "final_conviction", "final_score", "risk_decision")


def list_decisions() -> list[dict]:
    """所有已落盘决策的 summary, 按时间倒序."""
    if not _DIR.exists():
        return []
    out = []
    for f in _DIR.glob("dec_*.json"):
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        out.append({k: rec.get(k) for k in _SUMMARY_KEYS})
    out.sort(key=lambda r: r.get("datetime", ""), reverse=True)
    return out


def load_decision(decision_id: str) -> dict | None:
    """单条决策完整详情; 找不到返回 None."""
    f = _DIR / f"{decision_id}.json"
    if not f.exists():
        return None
    try:
        return json.loads(f.read_text(encoding="utf-8"))
    except Exception:
        return None
