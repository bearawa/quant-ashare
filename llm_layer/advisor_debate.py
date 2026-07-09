"""因子候选 → 多智能体辩论 → 否决+重排.

daily_advisor 的因子粗筛出候选后, 这里对候选跑 TradingAgentTeam 4 路辩论
(基本面/技术/情绪/事件 + Bull/Bear + Judge + 交易员 + 风控), 然后:
  - 否决: 风控 reject / Judge 看空 / action=sell|avoid 的候选剔除;
  - 重排: 存活者按 (因子分 z) 与 (带符号辩论信心 z) 混合分排序取 Top-N.

辩论的价值是"现实校验/否决明显错配", 不是造 alpha — 因子本身 OOS IC≈0,
所以务必配合 daily_advisor 的双榜 A/B + daily_review 命中率闭环实测有效性.

复用:
  - candidate_data_builder.build_data_blob  → 组装 decide_async 需要的字符串 blob
  - agents.TradingAgentTeam.decide_async    → 返回 AgentDecision
  - 并发模式照抄 predict_tomorrow.stage_agent_debate (Semaphore + gather)
"""
from __future__ import annotations

import asyncio
import logging

logger = logging.getLogger(__name__)


# decide_async 需要的账户/宏观占位 (推荐场景: 模拟全新空仓, 只看标的自身)
_DEFAULT_PORTFOLIO = {
    "current_position": 0.0, "available_cash": 1_000_000.0,
    "total_value": 1_000_000.0, "position_count": 0,
    "daily_pnl": 0.0, "current_drawdown": 0.0,
    "cash_ratio": 1.0, "industry_distribution": "空仓",
}
_DEFAULT_MACRO = {
    "regime": "neutral", "market_trend": "neutral",
    "money_effect": "neutral", "events": "",
}


def _tech_text(code, close, amount, ma5, ma20, kbars=15):
    """从 klineshare 收盘/成交额面板组装 K线 + 技术指标文本 (不依赖 akshare)."""
    import numpy as np
    if close is None or code not in close.columns:
        return f"{code}: 无 K 线面板", f"{code}: 无技术指标"
    s = close[code].dropna()
    if len(s) < 6:
        return f"{code}: K 线不足", f"{code}: 技术指标不足"
    px = float(s.iloc[-1])
    pct1 = (s.iloc[-1] / s.iloc[-2] - 1) * 100 if len(s) >= 2 else 0.0
    pct5 = (s.iloc[-1] / s.iloc[-6] - 1) * 100 if len(s) >= 6 else 0.0
    pct20 = (s.iloc[-1] / s.iloc[-21] - 1) * 100 if len(s) >= 21 else 0.0
    m5 = float(ma5.get(code, np.nan)) if ma5 is not None else float("nan")
    m20 = float(ma20.get(code, np.nan)) if ma20 is not None else float("nan")
    tail = s.tail(kbars)
    try:
        spark = " ".join(f"{d:%m-%d}:{v:.2f}" for d, v in tail.items())
    except Exception:
        spark = " ".join(f"{v:.2f}" for v in tail.values)
    kline_txt = (f"{code} 近{len(tail)}日收盘: {spark}. "
                 f"现价 {px:.2f}, 1日 {pct1:+.1f}%, 5日 {pct5:+.1f}%, 20日 {pct20:+.1f}%.")
    if px > m5 > m20:
        ma_state = "多头排列(价>MA5>MA20)"
    elif px < m5 < m20:
        ma_state = "空头排列(价<MA5<MA20)"
    else:
        ma_state = "均线纠缠"
    amt_txt = ""
    if amount is not None and code in amount.columns:
        a = amount[code].dropna()
        if len(a) >= 20:
            ratio = float(a.iloc[-1] / (a.iloc[-20:].mean() + 1e-9))
            amt_txt = f" 量能 今/20日均 {ratio:.2f}x."
    ind_txt = (f"{code} 技术: MA5 {m5:.2f} / MA20 {m20:.2f}, {ma_state}. "
               f"近5日 {pct5:+.1f}%, 近20日 {pct20:+.1f}%.{amt_txt}")
    return kline_txt, ind_txt


def _fund_text(r: dict) -> str:
    """从 rec 已有字段组装基本面文本 (PE/PB/ROE/行业/市值/因子, 均来自 klineshare)."""
    parts = [f"{r.get('code')} {r.get('name', '')}"]
    if r.get("industry"):
        parts.append(f"行业 {r['industry']}")
    if r.get("pe") is not None:
        parts.append(f"PE {r['pe']}")
    if r.get("pb") is not None:
        parts.append(f"PB {r['pb']}")
    if r.get("roe") is not None:
        parts.append(f"ROE {r['roe']}%")
    if r.get("float_mcap_yi") is not None:
        parts.append(f"流通市值 {r['float_mcap_yi']}亿")
    parts.append(f"因子分 {float(r.get('score_z', 0) or 0):+.2f}(驱动 {r.get('top_driver', '?')})")
    if r.get("qv_z") is not None:
        parts.append(f"质量-价值分 {r['qv_z']:+.2f}")
    if r.get("sector_ct"):
        parts.append(f"同主线聚集 {r['sector_ct']}只")
    if r.get("is_watch"):
        parts.append("自选池")
    return ", ".join(str(p) for p in parts) + "."


def _radar_text(code: str, name: str, store=None) -> str:
    """事件面: 复用 radar_events_helper (走 MemoryStore, 不依赖 akshare)."""
    try:
        from llm_layer.radar_events_helper import build_radar_summary_for_code
        return build_radar_summary_for_code(code, name, since_hours=72, store=store)
    except Exception as e:  # noqa: BLE001
        logger.debug("radar_summary %s 失败: %s", code, e)
        return ""


def build_local_blobs(
    recs: list[dict], close=None, amount=None, ma5=None, ma20=None, *,
    with_radar: bool = True, kbars: int = 15,
) -> dict[str, dict]:
    """用 daily_advisor 已在手的 klineshare 面板 + rec 字段组装 decide_async 所需 blob.

    完全不依赖 akshare / 本地 parquet 缓存:
      - 基本面: rec 里的 PE/PB/ROE/行业/市值/因子分 (klineshare corp_info + 因子引擎)
      - 技术面/K线: close/amount 面板 (klineshare 日线)
      - 事件面: radar_events_helper (MemoryStore)
      - 情绪面: 占位 (本地无实时新闻源; 事件面由 radar 承担)
    """
    store = None
    if with_radar:
        try:
            from memory.store import MemoryStore
            store = MemoryStore()
        except Exception:
            store = None
    blobs: dict[str, dict] = {}
    for r in recs:
        code = str(r["code"])
        name = r.get("name", "") or code
        kline_txt, ind_txt = _tech_text(code, close, amount, ma5, ma20, kbars)
        blobs[code] = {
            "code": code, "name": name,
            "factor_score": float(r.get("score_z", 0.0) or 0.0),
            "fundamentals": _fund_text(r),
            "kline": kline_txt,
            "indicators": ind_txt,
            "sentiment_data": f"{code} {name}: 本地 blob 模式无实时舆情源, 事件面由 radar 承担, 以基本面/技术面为准",
            "radar_summary": _radar_text(code, name, store) if with_radar else "",
        }
    return blobs


async def debate_candidates(
    recs: list[dict], *,
    backend: str = "qwen",
    model: str = "qwen-plus",
    concurrency: int = 3,
    debate_rounds: int = 1,
    portfolio_state: dict | None = None,
    macro_signals: dict | None = None,
    include_sentiment: bool = True,
    blobs: dict[str, dict] | None = None,
) -> dict[str, dict]:
    """对因子候选 recs 并发跑辩论, 返回 {code: 辩论精简 dict}.

    recs 每项需含 code / name / score_z (因子分, 透传给技术面分析师).
    blobs: 预构造的 {code: blob} (自建本地 blob 模式, 见 build_local_blobs);
           None 时回退 candidate_data_builder.build_data_blob (需 akshare).
    单只失败 → neutral 占位, 不影响其余 (不崩批).
    """
    from llm_layer.agents import TradingAgentTeam

    team = TradingAgentTeam(
        backend=backend, analyst_model=model,
        researcher_model=model, trader_model=model, risk_model=model,
        debate_rounds=debate_rounds,
    )
    portfolio_state = portfolio_state or dict(_DEFAULT_PORTFOLIO)
    macro_signals = macro_signals or dict(_DEFAULT_MACRO)
    sem = asyncio.Semaphore(concurrency)
    total = len(recs)
    done = [0]

    async def _one(rec: dict):
        code = str(rec["code"])
        name = rec.get("name", "") or code
        fscore = float(rec.get("score_z", 0.0) or 0.0)
        async with sem:
            done[0] += 1
            idx = done[0]
            try:
                if blobs is not None:            # 自建本地 blob 模式
                    blob = blobs.get(code) or {
                        "fundamentals": f"{code} {name}", "kline": "",
                        "indicators": "", "sentiment_data": "", "radar_summary": "",
                    }
                else:                            # 回退 akshare 数据层
                    from llm_layer.candidate_data_builder import build_data_blob
                    blob = build_data_blob(
                        code=code, name=name, factor_score=fscore,
                        include_sentiment=include_sentiment,
                        sentiment_backend="snownlp",
                    )
                dec = await team.decide_async(
                    code=code, name=name,
                    fundamentals=blob["fundamentals"], kline=blob["kline"],
                    factor_score=fscore, indicators=blob["indicators"],
                    sentiment_data=blob["sentiment_data"],
                    portfolio_state=portfolio_state, macro_signals=macro_signals,
                    radar_summary=blob["radar_summary"],
                )
                views = dec.analyst_views or {}
                research = views.get("research") or {}
                view = research.get("view") if isinstance(research, dict) else None
                logger.info(
                    "[advisor_debate] [%d/%d] %s %s → action=%s view=%s risk=%s conv=%.2f",
                    idx, total, code, name, dec.action, view,
                    dec.risk_decision, float(dec.conviction or 0.0),
                )
                return code, {
                    "action": dec.action,
                    "conviction": float(dec.conviction or 0.0),
                    "score": float(dec.score or 0.0),
                    "view": view or "neutral",
                    "risk_decision": dec.risk_decision,
                    "reason": (dec.reasoning or "")[:300],
                }
            except Exception as e:  # noqa: BLE001 单只失败不崩批
                logger.warning("[advisor_debate] %s 失败, neutral 占位: %s", code, e)
                return code, {
                    "action": "hold", "conviction": 0.0, "score": 0.0,
                    "view": "neutral", "risk_decision": "approve",
                    "reason": f"辩论失败: {str(e)[:120]}",
                }

    results = await asyncio.gather(*[_one(r) for r in recs])
    return dict(results)


def _signed_conv(d: dict) -> float:
    """带符号辩论信心: 看多 +conv, 看空 -conv, 中性 0. sell/avoid 强制 -conv."""
    v = d.get("view")
    c = float(d.get("conviction", 0.0) or 0.0)
    sign = 1.0 if v == "bullish" else (-1.0 if v == "bearish" else 0.0)
    if d.get("action") in ("sell", "avoid"):
        sign = -1.0
    return sign * c


def _zscore(vals: list[float]):
    import numpy as np
    a = np.asarray(vals, dtype=float)
    sd = a.std()
    if sd < 1e-9:
        return np.zeros_like(a)
    return (a - a.mean()) / sd


async def debate_fill(
    pool_recs: list[dict], *, blobs: dict[str, dict], top: int,
    backend: str = "qwen", model: str = "qwen-plus",
    concurrency: int = 3, debate_rounds: int = 1,
    factor_w: float = 0.5, debate_w: float = 0.5,
    endorse_th: float = 0.7, batch: int | None = None,
) -> tuple[list[dict], dict]:
    """按因子序分批辩论候选池, 否决后继续补票, 直到存活 ≥ top 或池耗尽.

    pool_recs: 因子分降序的候选池 (远多于 top, 作召回储备).
    返回 (最终 Top-top 列表, meta{debated,survivors,vetoed,forced}).
    最终对所有已辩论候选做一次统一 rerank (z 归一一致), 保证跨批次可比.
    若整池全被否决 → 兜底取混合分最高的 top 只 (标 debate_forced=True), 榜单不留空.
    """
    batch = batch or max(top, 8)
    combined: dict[str, dict] = {}
    debated: list[dict] = []
    i = 0
    while i < len(pool_recs):
        chunk = pool_recs[i:i + batch]
        i += batch
        dmap = await debate_candidates(
            chunk, backend=backend, model=model,
            concurrency=concurrency, debate_rounds=debate_rounds, blobs=blobs,
        )
        combined.update(dmap)
        debated.extend(chunk)
        survivors = rerank_with_debate(
            debated, combined, factor_w=factor_w, debate_w=debate_w,
            veto=True, top=len(debated), endorse=True, endorse_th=endorse_th)
        logger.info("[debate_fill] 已辩 %d, 存活 %d/%d", len(debated), len(survivors), top)
        if len(survivors) >= top:
            break

    final = rerank_with_debate(
        debated, combined, factor_w=factor_w, debate_w=debate_w,
        veto=True, top=top, endorse=True, endorse_th=endorse_th)
    n_survivors = len(final)
    forced = 0
    if not final and debated:                    # 整池全否决 → 兜底 (标存疑)
        final = rerank_with_debate(
            debated, combined, factor_w=factor_w, debate_w=debate_w,
            veto=False, top=top, endorse=True, endorse_th=endorse_th)
        for r in final:
            r["debate_forced"] = True
        forced = len(final)
    meta = {"debated": len(debated), "survivors": n_survivors,
            "vetoed": len(debated) - n_survivors, "forced": forced}
    return final, meta


def _is_endorsed(d: dict, endorse_th: float) -> bool:
    """强赞同: 辩论看多 + 风控放行 + 信心达阈值 + action 是买入类."""
    return (
        d.get("view") == "bullish"
        and d.get("risk_decision") == "approve"
        and float(d.get("conviction", 0.0) or 0.0) >= endorse_th
        and d.get("action") in ("buy", "add", "strong_buy", None, "")
    )


def rerank_with_debate(
    recs: list[dict], debate_map: dict[str, dict], *,
    factor_w: float = 0.5, debate_w: float = 0.5,
    veto: bool = True, top: int = 20,
    endorse: bool = True, endorse_th: float = 0.7, endorse_bonus: float = 0.6,
) -> list[dict]:
    """否决 + 重排 + 赞同. 返回带 debate_* 字段的新 rec 列表 (Top-N).

    三档机制:
      - 否决 (veto): 风控 reject / 看空 / sell|avoid → 剔除;
      - 赞同 (endorse): 看多+放行+高信心 → 打 debate_endorsed 标 + 混合分加 endorse_bonus 置顶;
      - 重排 (rerank): 其余按 factor_w*z(因子分) + debate_w*z(带符号信心) 排序.

    保留每条的 code / last_close (命中率闭环靠这俩), 只重排/剔除/加标, 不改这些字段.
    """
    survivors: list[tuple[dict, dict]] = []
    for r in recs:
        d = debate_map.get(str(r["code"]))
        if d is None:  # 无辩论结果 (例如未纳入辩论) → 中性透传, 不否决
            d = {"action": "hold", "conviction": 0.0, "score": 0.0,
                 "view": "neutral", "risk_decision": "approve", "reason": ""}
        if veto and (
            d.get("risk_decision") == "reject"
            or d.get("view") == "bearish"
            or d.get("action") in ("sell", "avoid")
        ):
            continue
        rr = dict(r)
        rr["debate_action"] = d.get("action")
        rr["debate_conviction"] = round(float(d.get("conviction", 0.0) or 0.0), 3)
        rr["debate_view"] = d.get("view")
        rr["debate_risk"] = d.get("risk_decision")
        rr["debate_reason"] = d.get("reason", "")
        rr["debate_endorsed"] = bool(endorse and _is_endorsed(d, endorse_th))
        survivors.append((rr, d))

    if not survivors:
        return []

    fz = _zscore([float(rr.get("score_z", 0.0) or 0.0) for rr, _ in survivors])
    sz = _zscore([_signed_conv(d) for _, d in survivors])
    ranked = []
    for i, (rr, _) in enumerate(survivors):
        blend = factor_w * fz[i] + debate_w * sz[i]
        if rr["debate_endorsed"]:                 # 赞同置顶: 混合分加 bonus
            blend += endorse_bonus
        rr["debate_blend"] = round(float(blend), 4)
        ranked.append(rr)
    ranked.sort(key=lambda x: x["debate_blend"], reverse=True)
    return ranked[:top]
