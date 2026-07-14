"""页面 2: 个股详情."""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st

from webapp import data_providers as dp
from webapp.components import charts


st.set_page_config(page_title="个股详情", page_icon="🔍", layout="wide")

st.title("🔍 个股详情")

# ==================== 股票选择 ====================
DEFAULT_STOCK_POOL = [
    "300750", "600519", "002156", "600584", "688256",
    "600760", "002155", "600549", "601100", "603728", "603011",
]


def _stock_pool() -> list[str]:
    try:
        signals = dp.get_today_signals(top_k=30)
        live_codes = signals["代码"].astype(str).str.zfill(6).tolist()
    except Exception:
        live_codes = []
    return list(dict.fromkeys(live_codes + DEFAULT_STOCK_POOL))


STOCK_POOL = _stock_pool()

col1, col2 = st.columns([1, 2])
with col1:
    code = st.selectbox(
        "选择股票代码", options=STOCK_POOL, index=0,
        help="优先展示最新信号池股票，也可手动输入 6 位代码",
    )
    custom = st.text_input("或输入 6 位代码", value="")
    if custom and len(custom) == 6 and custom.isdigit():
        code = custom

with col2:
    info = dp.get_stock_info(code)
    st.markdown(f"### {info['name']} ({info['code']})")
    m1, m2, m3 = st.columns(3)
    m1.metric("行业", info.get("industry", "-"))
    m2.metric("市值", info.get("market_cap", "-"))
    themes = dp.get_stock_themes(code)
    m3.metric("所属主题", ", ".join(themes) if themes else "-")

st.divider()


# ==================== K 线图 ====================
st.subheader("📈 K 线")
days = st.select_slider("时间范围", options=[30, 60, 120, 250], value=120)
st.caption(f"当前视图: 近 {days} 个交易日")
kline = dp.get_stock_kline(code, days=days)

st.plotly_chart(
    charts.kline_chart(kline, title=f"{info['name']} ({code})"),
    use_container_width=True,
)

# 简单统计
lastest_close = kline["close"].iloc[-1]
pct_30d = (lastest_close / kline["close"].iloc[-min(30, len(kline))] - 1) * 100
pct_5d = (lastest_close / kline["close"].iloc[-min(5, len(kline))] - 1) * 100
vol_20d = kline["close"].pct_change().tail(20).std() * (252 ** 0.5) * 100

c1, c2, c3, c4 = st.columns(4)
c1.metric("最新价", f"{lastest_close:.2f}")
c2.metric("5日涨跌", f"{pct_5d:+.2f}%")
c3.metric("30日涨跌", f"{pct_30d:+.2f}%")
c4.metric("年化波动率", f"{vol_20d:.1f}%")

st.divider()


# ==================== 因子得分 ====================
st.subheader("🧬 因子画像")

factors = dp.get_stock_factors(code)

fcol1, fcol2 = st.columns([1.5, 1])
with fcol1:
    st.dataframe(
        factors, hide_index=True, use_container_width=True,
        column_config={
            "数值": st.column_config.NumberColumn(format="%.3f"),
        },
        height=420,
    )
with fcol2:
    st.markdown("#### 因子说明")
    st.caption("""
    - **REV5 / 反转**: 短期超跌反弹信号
    - **TURN_RATIO20**: 换手激增 = 资金关注上升
    - **VOL20**: 历史波动率, 越高风险越大
    - **BOLL_POS**: 布林带位置, >0.8 超买, <-0.8 超卖
    - **MA_DIFF20**: 距 20 日均线, >0 强势
    - **GAP1**: 昨日收盘到今开的跳空
    - **LIMIT_UP20**: 近 20 日涨停次数
    - **TREND10**: 趋势一致性, 连续上涨天数
    """)

st.divider()


# ==================== 主题归属 + 历史交易 ====================
st.subheader("🎯 主题标签与关联事件")

if themes:
    for t in themes:
        st.markdown(f"- **{t}**")            # klineshare 真实概念标签
else:
    st.info("当前主题库未命中该股票，可能属于独立行业或概念映射尚未补全。")

with st.expander("📡 相关事件雷达 (近 72h, 真实)"):
    # 真实 per-股 radar 事件 (memory.db); 无则提示. 替代原 supply_chain_intel 占位桩
    st.markdown(dp.get_stock_events(code, info.get("name", "")))
    st.caption("来源: radar_pull 定时抓东财快讯 → radar_worker 分诊/深挖 → memory.db. 无事件多因 radar daemon 未启动 (start_all.py).")

with st.expander("🧠 历史交易记忆"):
    st.caption("交易反思由 Memory Curator 在 paper_trade / 实盘成交后写入 cache/memory.db。"
               "当前 memory.db 仅有 radar 事件、无交易反思记录 (paper_trade 尚未在本机产生成交)。")
