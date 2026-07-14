"""明日操作台 — 展示 daily_advisor 每日推荐 + daily_review 命中率闭环 (读存档 json).

数据来源: output/daily_report/*.json (每日推荐) + _review_history.json (复盘历史).
纯读文件, 不依赖 data_adapter/akshare, 离线可看.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
REPORT_DIR = ROOT / "output" / "daily_report"
HISTORY = REPORT_DIR / "_review_history.json"

st.set_page_config(page_title="明日操作台", page_icon="📅", layout="wide")
st.title("📅 明日操作台")
st.caption("daily_advisor 每日推荐 + daily_review 命中率闭环 · 每日 14:30 生成 / 15:20 复盘")


# ==================== 实时事件雷达 (radar_pull + radar_worker → memory.db) ====================
@st.cache_data(ttl=30, show_spinner=False)
def _load_radar(hours: int):
    """读 memory.db 的 radar 事件: 深挖候选(复用 radar_briefing.collect) + 原始快讯流."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location(
        "radar_briefing", ROOT / "scripts" / "radar_briefing.py")
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    from memory.storage import MemoryStore

    # 名称→代码解析器 (给历史无 code 的旧事件兜底补码)
    nf_spec = importlib.util.spec_from_file_location(
        "news_feed", ROOT / "data_adapter" / "news_feed.py")
    nf = importlib.util.module_from_spec(nf_spec)
    nf_spec.loader.exec_module(nf)

    since = int(time.time()) - hours * 3600
    agg = rb.collect(since)
    store = MemoryStore()
    feed = [
        {"ts": e.ts, "code": e.code or nf.resolve_code(e.content or ""),
         "title": e.content,
         "score": int(e.metadata.get("score", 0) or 0),
         "tags": e.metadata.get("tags", []) or [],
         "url": e.metadata.get("url", "")}
        for e in store.query_radar_events(since_ts=since, min_score=1, limit=80)
    ]
    return agg, feed


st.subheader("📡 实时事件雷达")
_rc1, _rc2 = st.columns([1, 4])
win_h = _rc1.selectbox("时间窗", [6, 12, 24, 48], index=2,
                       format_func=lambda h: f"近 {h}h", key="radar_win")
try:
    agg, feed = _load_radar(int(win_h))
except Exception as e:                                  # DB 不存在/未拉取时不崩
    agg, feed = None, []
    _rc2.warning(f"radar 数据不可用: {e}. 先跑 `python scripts/start_all.py` 拉取+分析。")

if agg is not None:
    newest_age = (int(time.time()) - feed[0]["ts"]) if feed else None
    fresh = f" · 最新快讯距今 {newest_age}s" if newest_age is not None else ""
    _rc2.caption(
        f"窗口内 {agg['total']} 条事件 · 已分诊 {agg['analyzed']} · 深挖 {agg['deep_analyzed']}"
        f" · 噪音过滤 {len(agg['noise_ids'])}{fresh}")

    # —— 可交易候选 (深挖 deep.targets → 股票推荐) ——
    MIN_CONF = 0.3            # 事件驱动候选多在 0.3~0.5, 门槛太高会把有效候选藏掉; conf 列自行判断
    # 只保留沪深主板: 排除科创板(688/689)与创业板(300/301)
    _EXCLUDE_PREFIX = ("688", "689", "300", "301")
    cands = {}
    for c in agg["candidates"]:
        if c["conf"] < MIN_CONF:
            continue
        if str(c.get("code") or "").startswith(_EXCLUDE_PREFIX):
            continue
        key = (c["code"], c["direction"])
        if key not in cands or c["conf"] > cands[key]["conf"]:
            cands[key] = c
    cands = sorted(cands.values(), key=lambda x: -x["conf"])[:15]
    _DIR = {"long": "🟢做多", "short": "🔴做空", "avoid": "⚠️规避"}
    st.markdown("### 🔥 主推股票池: 可交易候选 (事件深挖 -> 买什么)")
    if cands:
        st.success("优先看这组。它来自事件深挖后的可交易候选，应高于下方纯因子候选的参考优先级。")
        st.dataframe(pd.DataFrame([{
            "时间": time.strftime("%m-%d %H:%M", time.localtime(c["event_ts"])),
            "代码": c["code"], "名称": c["name"],
            "方向": _DIR.get(c["direction"], c["direction"]),
            "conf": round(c["conf"], 2), "半衰期h": c["half_life_hours"],
            "已price-in": (c.get("priced_in") or "")[:24],
            "事件": c["event_title"][:36],
            "逻辑(为什么)": (c.get("thesis") or "")[:70],
            "风险": (c.get("risk_flags") or "")[:50],
        } for c in cands]), use_container_width=True, hide_index=True)
        st.caption(f"⚠️ 仅沪深主板(已排除科创板/创业板);conf={MIN_CONF}~1 越高越可信;半衰期短、必带止损;手动下单先核对现价是否已冲高(已price-in=yes 就别追)。这是候选不是买入指令。")
    else:
        st.info(f"窗口内暂无 conf≥{MIN_CONF} 的主板深挖候选(科创板/创业板已排除)。radar_worker 深挖后出现;若一直为空,确认 worker 在跑且 LLM key 有效。")

    # —— 最新快讯流 (原始 radar_event → 新闻资讯) ——
    st.markdown("#### 📰 最新快讯流")
    if feed:
        st.dataframe(pd.DataFrame([{
            "时间": time.strftime("%m-%d %H:%M", time.localtime(f["ts"])),
            "分": f["score"], "代码": f["code"] or "—",
            "快讯": f["title"][:60],
            "标签": "/".join(f["tags"][:4]),
        } for f in feed]), use_container_width=True, hide_index=True, height=320)
    else:
        st.info("窗口内无快讯。跑 `python scripts/radar_pull.py` 拉取东财快讯到 memory.db。")

st.divider()

reports = sorted(REPORT_DIR.glob("20*.json"), reverse=True)
if not reports:
    st.info("暂无报告。等 `daily_advisor.py` 跑一次(或明天 14:30 自动任务)后这里就有数据。")
    st.stop()

sel = st.selectbox("选择日期", [r.stem for r in reports])
rep = json.loads((REPORT_DIR / f"{sel}.json").read_text(encoding="utf-8"))

# ── 明日大盘 ──
st.subheader("🌐 明日大盘展望")
mq = rep.get("market", {})
c1, c2, c3 = st.columns(3)
c1.metric("上证 regime", mq.get("regime", "—"))
c2.metric("涨/跌 家数", f"{mq.get('up','—')} / {mq.get('down','—')}")
c3.metric("涨占比", f"{mq.get('breadth', 0):.0%}")
st.markdown(rep.get("outlook", "—"))

# ── 推荐候选 ──
debate_on = rep.get("debate_enabled") or any(
    "debate_view" in r for r in rep.get("recommendations", []))
_VIEW_EMOJI = {"bullish": "🟢看多", "bearish": "🔴看空", "neutral": "⚪中性"}
_RISK_EMOJI = {"approve": "✅", "modify": "⚠️", "reject": "⛔"}

title = f"🎯 推荐候选 Top {len(rep.get('recommendations', []))}"
title += " · 🧠 辩论榜" if debate_on else " · 纯因子基线榜"
st.subheader(title)
if not debate_on:
    st.info("这组是纯因子粗筛基线，主要用于补充观察和 A/B 对照；若上方有事件深挖候选，优先看上方。")
rows = []
for r in rep.get("recommendations", []):
    p = r.get("plan", {})
    row = {
        "代码": r["code"], "名称": r.get("name", ""),
        "自选": "⭐" if r.get("is_watch") else "",
        "综合分": round(r.get("score_z", 0), 2),
        "驱动因子": r.get("top_driver", ""),
        "行业": r.get("industry", ""),
        "主线聚集": r.get("sector_ct", 0),
        "放量x": r.get("amt_ratio", 0),
        "现价": r.get("last_close", 0),
        "买入区间": f"{p.get('buy_lo','')}~{p.get('buy_hi','')}",
        "止损": p.get("stop", ""),
        "止盈": p.get("target", ""),
    }
    if debate_on:                                # 辩论列 (向后兼容旧报告: 缺失留空)
        view_cell = _VIEW_EMOJI.get(r.get("debate_view", ""), "")
        if r.get("debate_endorsed"):             # 强赞同置顶标记
            view_cell = "🚀强赞同"
        elif r.get("debate_forced"):             # 兜底存疑 (全否决时回收)
            view_cell = "⚠️存疑" + (view_cell or "")
        row["辩论"] = view_cell
        row["信心"] = f"{r.get('debate_conviction', 0):.0%}" if r.get("debate_conviction") is not None else ""
        row["风控"] = _RISK_EMOJI.get(r.get("debate_risk", ""), "")
        row["混合分"] = round(r.get("debate_blend", 0), 2) if r.get("debate_blend") is not None else ""
    rows.append(row)
df = pd.DataFrame(rows)
st.dataframe(df, use_container_width=True, hide_index=True)
cap = "⚠️ 纪律化候选,非投资建议;单因子 IC 未达显著,务必带止损、轻仓验证。"
if debate_on:
    cap += " 本榜经多智能体辩论否决+重排;辩论理由见下方展开。"
st.caption(cap)

if debate_on:
    n_endorsed = sum(1 for r in rep.get("recommendations", []) if r.get("debate_endorsed"))
    with st.expander(f"🧠 各股辩论理由 (🚀强赞同 {n_endorsed} 只)"):
        for r in rep.get("recommendations", []):
            if r.get("debate_reason"):
                badge = "🚀强赞同 " if r.get("debate_endorsed") else _VIEW_EMOJI.get(r.get("debate_view", ""), "")
                st.markdown(
                    f"**{r.get('name','')}({r['code']})** {badge} "
                    f"信心{r.get('debate_conviction',0):.0%} — {r['debate_reason']}")

# ── 入场时机明细 ──
with st.expander("⏱ 各股入场时机明细"):
    for r in rep.get("recommendations", []):
        st.markdown(f"**{r.get('name','')}({r['code']})** — {r.get('plan',{}).get('entry','')}")

# ── 命中率闭环 ──
st.subheader("📉 命中率闭环 (预测 vs 真实)")
if HISTORY.exists():
    hist = json.loads(HISTORY.read_text(encoding="utf-8"))
    if hist:
        hdf = pd.DataFrame(hist)
        hdf["命中率"] = (hdf["hit"] * 100).round(1)
        hdf["平均收益%"] = (hdf["avg"] * 100).round(2)
        has_ab = "hit_factor" in hdf.columns and hdf["hit_factor"].notna().any()
        if has_ab:
            hdf["因子命中率"] = (hdf["hit_factor"] * 100).round(1)
        roll = hdf["hit"].tail(10).mean()
        latest_hist_date = str(hdf["date"].iloc[-1])
        latest_report_date = str(rep.get("date", ""))
        if latest_report_date and latest_hist_date < latest_report_date:
            st.warning(f"闭环历史只更新到 {latest_hist_date}，最新日报是 {latest_report_date}。通常是复盘任务漏跑，或行情源失败。")
        cc1, cc2, cc3 = st.columns(3)
        cc1.metric("最近命中率", f"{hdf['hit'].iloc[-1]:.0%}")
        cc2.metric("滚动命中率(近10)", f"{roll:.0%}")
        if has_ab:                               # A/B: 辩论 vs 纯因子滚动对比
            roll_f = hdf["hit_factor"].tail(10).mean()
            cc3.metric("🧠 辩论 vs 因子(近10)", f"{roll:.0%} / {roll_f:.0%}",
                       delta=f"{(roll-roll_f)*100:+.0f}pt")
        else:
            cc3.metric("红线目标", "90%", delta=f"{(roll-0.9)*100:+.0f}pt", delta_color="normal")
        try:
            import plotly.graph_objects as go
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=hdf["date"], y=hdf["命中率"], mode="lines+markers",
                                     name="辩论榜%" if has_ab else "命中率%"))
            if has_ab:
                fig.add_trace(go.Scatter(x=hdf["date"], y=hdf["因子命中率"], mode="lines+markers",
                                         name="纯因子%", line=dict(dash="dot")))
            fig.add_hline(y=90, line_dash="dash", line_color="red", annotation_text="红线 90%")
            fig.add_hline(y=55, line_dash="dot", line_color="green", annotation_text="现实参考 55%")
            fig.update_layout(height=320, yaxis_title="命中率 %", margin=dict(t=20))
            st.plotly_chart(fig, use_container_width=True)
        except Exception:
            cols = ["命中率"] + (["因子命中率"] if has_ab else [])
            st.line_chart(hdf.set_index("date")[cols])
        st.dataframe(hdf[["date", "n", "命中率", "平均收益%"]].rename(
            columns={"date": "日期", "n": "推荐数"}), use_container_width=True, hide_index=True)
    else:
        st.info("复盘历史为空,等 daily_review 积累。")
else:
    st.info("暂无复盘历史。daily_review 每日 15:20 跑后会在这里画命中率趋势 + 90% 红线。")
