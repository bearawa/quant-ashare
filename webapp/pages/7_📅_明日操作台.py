"""明日操作台: 展示 daily_advisor 双时段推荐 + daily_review 闭环历史."""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from webapp.project_meta import REPORT_DIR, _report_sort_key, _report_label

ROOT = Path(__file__).resolve().parent.parent.parent
HISTORY = REPORT_DIR / "_review_history.json"
SESSION_LABELS = {"am": "早盘", "pm": "午盘"}

st.set_page_config(page_title="明日操作台", page_icon="📅", layout="wide")
st.title("📅 明日操作台")
st.caption("daily_advisor 每日推荐 + daily_review 命中率闭环 · 08:50 / 14:30 生成，次日收盘后分别复盘")


def _load_reports() -> list[dict]:
    reports = []
    for path in sorted(REPORT_DIR.glob("20*.json"), key=_report_sort_key):
        try:
            rep = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        rep["_report_key"] = path.stem
        rep["_report_label"] = _report_label(path.stem)
        reports.append(rep)
    return reports


def _latest_report_or_none() -> dict | None:
    reports = _load_reports()
    return reports[-1] if reports else None


@st.cache_data(ttl=600, show_spinner=False)
def _load_fundflow_snapshot(code: str) -> dict | None:
    try:
        spec = importlib.util.spec_from_file_location("fundflow", ROOT / "data_adapter" / "fundflow.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        df = mod.fetch_fund_flow_one(str(code).zfill(6), retries=1)
    except Exception:
        return None
    if df is None or df.empty:
        return None
    row = df.sort_values("date").iloc[-1]
    return {
        "date": pd.to_datetime(row["date"]).strftime("%m-%d"),
        "main_net_pct": float(row.get("main_net_pct") or 0),
        "sup_large_net_pct": float(row.get("sup_large_net_pct") or 0),
        "large_net_pct": float(row.get("large_net_pct") or 0),
        "medium_net_pct": float(row.get("medium_net_pct") or 0),
        "small_net_pct": float(row.get("small_net_pct") or 0),
    }


def _flow_note(snapshot: dict | None) -> str:
    if not snapshot:
        return "资金接口暂不可用，先看成交量、消息和行业逻辑。"
    sup = snapshot["sup_large_net_pct"]
    large = snapshot["large_net_pct"]
    small = snapshot["small_net_pct"]
    main = snapshot["main_net_pct"]
    if sup > 0 and small < 0:
        verdict = "特大单流入且小单流出，偏机构吸筹"
    elif sup < 0 and small > 0:
        verdict = "特大单流出但小单追进，偏散户接力"
    elif main > 0:
        verdict = "主力净流入为正，但还要看持续性"
    else:
        verdict = "主力未明显表态，先观望"
    return f"{snapshot['date']} 主力{main:+.1f}% / 特大单{sup:+.1f}% / 大单{large:+.1f}% / 小单{small:+.1f}% · {verdict}"


def _build_sector_watch_rows(rep: dict | None, agg: dict | None, feed: list[dict]) -> list[dict]:
    if not rep:
        return []
    recs = rep.get("recommendations", []) or []
    if not recs:
        return []

    radar_titles: dict[str, list[str]] = defaultdict(list)
    for c in (agg or {}).get("candidates", []):
        code = str(c.get("code") or "").zfill(6)
        title = (c.get("event_title") or c.get("thesis") or "").strip()
        if code and title and title not in radar_titles[code]:
            radar_titles[code].append(title)
    for item in feed:
        code = str(item.get("code") or "").zfill(6)
        title = (item.get("title") or "").strip()
        if code and title and title not in radar_titles[code]:
            radar_titles[code].append(title)

    by_industry: dict[str, list[dict]] = defaultdict(list)
    for r in recs:
        by_industry[r.get("industry") or "其他"].append(r)

    rows = []
    ranked_groups = sorted(
        by_industry.items(),
        key=lambda kv: (
            -max(float(x.get("sector_ct", 0) or 0) for x in kv[1]),
            -sum(float(x.get("score_z", 0) or 0) for x in kv[1]) / max(len(kv[1]), 1),
            -len(kv[1]),
        ),
    )[:4]

    for industry, items in ranked_groups:
        items = sorted(items, key=lambda x: -float(x.get("score_z", 0) or 0))
        lead = items[0]
        event_hits: list[str] = []
        for code in [str(x["code"]).zfill(6) for x in items]:
            for title in radar_titles.get(code, []):
                if title not in event_hits:
                    event_hits.append(title)

        basic = []
        if lead.get("roe") is not None:
            basic.append(f"ROE {float(lead['roe']):.1f}%")
        if lead.get("pe") is not None:
            basic.append(f"PE {float(lead['pe']):.1f}")
        if lead.get("pb") is not None:
            basic.append(f"PB {float(lead['pb']):.1f}")
        basic.append(f"候选 {len(items)} 只")
        if lead.get("sector_ct") is not None:
            basic.append(f"主线聚集 {int(lead.get('sector_ct', 0))}")

        rows.append({
            "片区(行业)": industry,
            "代表股": f"{lead.get('name', lead['code'])}({lead['code']})",
            "基本面锚点": " / ".join(basic),
            "消息线索": "，".join(event_hits[:2]) if event_hits else "继续盯业绩预告、政策催化、订单/涨价类消息",
            "资金风向": _flow_note(_load_fundflow_snapshot(lead["code"])),
        })
    return rows


def _today_open_ts() -> int:
    """今日 9:00 (开盘) 的时间戳, 用于"全天"窗口."""
    now = datetime.now()
    return int(now.replace(hour=9, minute=0, second=0, microsecond=0).timestamp())


@st.cache_data(ttl=30, show_spinner=False)
def _load_radar(hours: int):
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    spec = importlib.util.spec_from_file_location("radar_briefing", ROOT / "scripts" / "radar_briefing.py")
    rb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rb)
    from memory.storage import MemoryStore

    nf_spec = importlib.util.spec_from_file_location("news_feed", ROOT / "data_adapter" / "news_feed.py")
    nf = importlib.util.module_from_spec(nf_spec)
    nf_spec.loader.exec_module(nf)

    since = _today_open_ts() if hours == 0 else int(time.time()) - hours * 3600
    agg = rb.collect(since)
    store = MemoryStore()
    feed = [
        {
            "ts": e.ts,
            "code": e.code or nf.resolve_code(e.content or ""),
            "title": e.content,
            "score": int(e.metadata.get("score", 0) or 0),
            "tags": e.metadata.get("tags", []) or [],
            "url": e.metadata.get("url", ""),
        }
        for e in store.query_radar_events(since_ts=since, min_score=1, limit=80)
    ]
    return agg, feed


st.subheader("📡 实时事件雷达")
c1, c2 = st.columns([1, 4])
win_h = c1.selectbox(
    "时间窗", [0, 6, 12, 24, 48], index=0,
    format_func=lambda h: "全天 (今日9点起)" if h == 0 else f"近 {h}h",
    key="radar_win",
)
latest_rep = _latest_report_or_none()

try:
    agg, feed = _load_radar(int(win_h))
except Exception as e:
    agg, feed = None, []
    c2.warning(f"radar 数据不可用: {e}. 先跑 `python scripts/start_all.py` 拉取+分诊。")

if agg is not None:
    newest_age = (int(time.time()) - feed[0]["ts"]) if feed else None
    fresh = f" · 最新快讯距今 {newest_age}s" if newest_age is not None else ""
    c2.caption(f"窗口内 {agg['total']} 条事件 · 已分诊 {agg['analyzed']} · 深挖 {agg['deep_analyzed']} · 噪音 {len(agg['noise_ids'])}{fresh}")

    MIN_CONF = 0.3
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
    _DIR = {"long": "看多", "short": "看空", "avoid": "规避"}

    st.markdown("### 🔥 主推股票池 · 可交易候选")
    if cands:
        st.success("优先看这组，它来自事件深挖后的可交易候选。")
        st.dataframe(
            pd.DataFrame([
                {
                    "时间": time.strftime("%m-%d %H:%M", time.localtime(c["event_ts"])),
                    "代码": c["code"],
                    "名称": c["name"],
                    "方向": _DIR.get(c["direction"], c["direction"]),
                    "conf": round(c["conf"], 2),
                    "半衰期h": c["half_life_hours"],
                    "price-in": (c.get("priced_in") or "")[:24],
                    "事件": c["event_title"][:36],
                    "逻辑": (c.get("thesis") or "")[:70],
                    "风险": (c.get("risk_flags") or "")[:50],
                } for c in cands
            ]),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info(f"窗口内暂无 conf≥{MIN_CONF} 的主板深挖候选。")

    st.markdown("#### 🧭 先选片区，再盯资金")
    st.info("像买房先选片区：先看行业基本面和消息催化，再回到代表股盯资金结构。重点看特大单/大单是否持续净流入，小单是不是在反向接盘。")
    sector_watch = _build_sector_watch_rows(latest_rep, agg, feed)
    if sector_watch:
        st.dataframe(pd.DataFrame(sector_watch), use_container_width=True, hide_index=True, height=250)
    else:
        st.info("暂无行业观察板。等 `daily_advisor.py` 生成最新推荐后，这里会把行业、基本面和资金流一起串起来。")

    if agg.get("us_policy"):
        st.markdown("#### 🇺🇸 美国动向")
        st.caption("Google News RSS(关税/贸易战/美联储/特朗普言论等), 独立于东财快讯, 20分钟拉一次")
        us_rows = sorted(agg["us_policy"], key=lambda x: -x["event_ts"])[:10]
        st.dataframe(
            pd.DataFrame([
                {
                    "时间": time.strftime("%m-%d %H:%M", time.localtime(u["event_ts"])),
                    "分诊": u["event_type"],
                    "标题": u["title"],
                } for u in us_rows
            ]),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("#### 🗞️ 最新快讯流")
    if feed:
        st.dataframe(
            pd.DataFrame([
                {
                    "时间": time.strftime("%m-%d %H:%M", time.localtime(f["ts"])),
                    "分": f["score"],
                    "代码": f["code"] or "—",
                    "快讯": f["title"][:60],
                    "标签": "/".join(f["tags"][:4]),
                } for f in feed
            ]),
            use_container_width=True,
            hide_index=True,
            height=320,
        )
    else:
        st.info("窗口内无快讯。先跑 `python scripts/radar_pull.py` 拉取东财快讯到 memory.db。")

st.divider()

reports = _load_reports()
if not reports:
    st.info("暂无报告。等 `daily_advisor.py` 跑一次(08:50 / 14:30)后这里就有数据。")
    st.stop()

sel = st.selectbox("选择报告", [r["_report_label"] for r in reports], index=len(reports) - 1)
rep = next(r for r in reports if r["_report_label"] == sel)

st.subheader("🌐 明日大盘展望")
mq = rep.get("market", {})
c1, c2, c3 = st.columns(3)
c1.metric("上证 regime", mq.get("regime", "—"))
c2.metric("涨跌家数", f"{mq.get('up', '—')} / {mq.get('down', '—')}")
c3.metric("涨占比", f"{mq.get('breadth', 0):.0%}")
st.markdown(rep.get("outlook", "—"))

macro = rep.get("macro_tilt")
if macro and macro.get("n_markets"):
    lean = "risk-off" if macro["tilt"] > 0 else "risk-on"
    st.caption(
        f"🌍 宏观基调(Polymarket): {lean} {macro['tilt']:+.2f} "
        f"(命中{macro['n_markets']}个市场) — 只调节因子权重, 不是个股信号"
    )
    with st.expander("查看命中的 Polymarket 市场明细"):
        st.dataframe(pd.DataFrame(macro["markets"]), use_container_width=True, hide_index=True)

debate_on = rep.get("debate_enabled") or any("debate_view" in r for r in rep.get("recommendations", []))
_VIEW_EMOJI = {"bullish": "看多", "bearish": "看空", "neutral": "中性"}
_RISK_EMOJI = {"approve": "通过", "modify": "调整", "reject": "拒绝"}

title = f"🎯 推荐候选 Top {len(rep.get('recommendations', []))}"
title += " · 辩论榜" if debate_on else " · 纯因子榜"
st.subheader(title)
if not debate_on:
    st.info("这组是纯因子筛选基线，用来和辩论榜做对照。")

rows = []
for r in rep.get("recommendations", []):
    p = r.get("plan", {})
    gap = r.get("sector_gap")
    row = {
        "代码": r["code"],
        "名称": r.get("name", ""),
        "自选": "⭐" if r.get("is_watch") else "",
        "综合分": round(r.get("score_z", 0), 2),
        "驱动因子": r.get("top_driver", ""),
        "行业": r.get("industry", ""),
        "主线聚集": r.get("sector_ct", 0),
        "板块超额%": f"{gap:+.1f}" if gap is not None else "—",
        "放量x": r.get("amt_ratio", 0),
        "现价": r.get("last_close", 0),
        "买入区间": f"{p.get('buy_lo', '')}~{p.get('buy_hi', '')}",
        "止损": p.get("stop", ""),
        "止盈": p.get("target", ""),
    }
    if debate_on:
        view_cell = _VIEW_EMOJI.get(r.get("debate_view", ""), "")
        if r.get("debate_endorsed"):
            view_cell = "强赞同"
        elif r.get("debate_forced"):
            view_cell = "存疑" + (view_cell or "")
        row["辩论"] = view_cell
        row["信心"] = f"{r.get('debate_conviction', 0):.0%}" if r.get("debate_conviction") is not None else ""
        row["风控"] = _RISK_EMOJI.get(r.get("debate_risk", ""), "")
        row["混合分"] = round(r.get("debate_blend", 0), 2) if r.get("debate_blend") is not None else ""
    rows.append(row)

st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
cap = "⚠️ 纪律化候选，非投资建议；单因子 IC 未达显著，务必带止损、轻仓验证。"
if debate_on:
    cap += " 本榜经多智能体辩论否决+重排。"
cap += " 板块超额% = 候选池内同行业样本均值之差(非官方行业指数, 样本<3只显示—)。"
st.caption(cap)

if debate_on:
    n_endorsed = sum(1 for r in rep.get("recommendations", []) if r.get("debate_endorsed"))
    with st.expander(f"🧠 各股辩论理由（强赞同 {n_endorsed} 只）"):
        for r in rep.get("recommendations", []):
            if r.get("debate_reason"):
                badge = "强赞同" if r.get("debate_endorsed") else _VIEW_EMOJI.get(r.get("debate_view", ""), "")
                st.markdown(f"**{r.get('name','')}({r['code']})** {badge} · 信心 {r.get('debate_conviction',0):.0%} · {r['debate_reason']}")

with st.expander("🎯 各股入场时机明细"):
    for r in rep.get("recommendations", []):
        st.markdown(f"**{r.get('name','')}({r['code']})** — {r.get('plan',{}).get('entry','')}")

st.subheader("📉 命中率闭环 (预测 vs 真实)")
hist = []
if HISTORY.exists():
    try:
        hist = json.loads(HISTORY.read_text(encoding="utf-8"))
    except Exception:
        hist = []
if hist:
    hdf = pd.DataFrame(hist)
    if "report_key" not in hdf.columns:
        def _row_key(row):
            session = str(row.get("session") or "").strip().lower()
            return f"{row.get('date', '')}_{session}" if session in SESSION_LABELS else str(row.get("date", ""))
        hdf["report_key"] = hdf.apply(_row_key, axis=1)
    if "报告" not in hdf.columns:
        def _row_label(row):
            session = str(row.get("session") or "").strip().lower()
            if session in SESSION_LABELS:
                return f"{row.get('date', '')} {SESSION_LABELS[session]}"
            return str(row.get("date", ""))
        hdf["报告"] = hdf.apply(_row_label, axis=1)
    hdf["命中率"] = (hdf["hit"] * 100).round(1)
    hdf["平均收益%"] = (hdf["avg"] * 100).round(2)
    has_ab = "hit_factor" in hdf.columns and hdf["hit_factor"].notna().any()
    if has_ab:
        hdf["因子命中率"] = (hdf["hit_factor"] * 100).round(1)

    current_key = str(rep.get("report_id") or rep.get("_report_key") or sel)
    if current_key not in set(hdf["report_key"].astype(str)):
        st.warning(f"当前选中的 {rep.get('_report_label', sel)} 还没进入复盘历史，通常要等下一交易日收盘后 daily_review 才会补上。")

    roll = hdf["hit"].tail(10).mean()
    cc1, cc2, cc3 = st.columns(3)
    cc1.metric("最近命中率", f"{hdf['hit'].iloc[-1]:.0%}")
    cc2.metric("滚动命中率(近10)", f"{roll:.0%}")
    if has_ab:
        roll_f = hdf["hit_factor"].tail(10).mean()
        cc3.metric("🧠 辩论 vs 因子(近10)", f"{roll:.0%} / {roll_f:.0%}", delta=f"{(roll-roll_f)*100:+.0f}pt")
    else:
        cc3.metric("红线目标", "90%", delta=f"{(roll-0.9)*100:+.0f}pt", delta_color="normal")

    try:
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_trace(go.Scatter(x=hdf["报告"], y=hdf["命中率"], mode="lines+markers", name="辩论榜" if has_ab else "命中率"))
        if has_ab:
            fig.add_trace(go.Scatter(x=hdf["报告"], y=hdf["因子命中率"], mode="lines+markers", name="纯因子", line=dict(dash="dot")))
        fig.add_hline(y=90, line_dash="dash", line_color="red", annotation_text="红线 90%")
        fig.add_hline(y=55, line_dash="dot", line_color="green", annotation_text="现实参考 55%")
        fig.update_layout(height=320, yaxis_title="命中率 %", margin=dict(t=20))
        st.plotly_chart(fig, use_container_width=True)
    except Exception:
        cols = ["命中率"] + (["因子命中率"] if has_ab else [])
        st.line_chart(hdf.set_index("报告")[cols])

    st.dataframe(
        hdf[["报告", "eval_date", "n", "命中率", "平均收益%"]].rename(columns={"eval_date": "复盘日", "n": "推荐数"}),
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("复盘历史为空，等 daily_review 积累。")
