"""页面 3: Agent 辩论记录."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import streamlit as st

from webapp import data_providers as dp


st.set_page_config(page_title="Agent 辩论记录", page_icon="🧠", layout="wide")

st.title("🧠 多智能体辩论记录")
st.caption("Hermes XML 结构化 + Bull vs Bear 多轮辩论 + 交易员 + 风控")

# ==================== 运行新辩论 (现场调引擎, klineshare + DeepSeek) ====================
with st.container(border=True):
    st.markdown("#### ▶️ 运行新辩论")
    rc1, rc2 = st.columns([3, 1])
    new_code = rc1.text_input("股票代码 (6位)", value="688126", key="new_debate_code")
    rounds = rc2.number_input("辩论轮数", 1, 3, 1, key="new_debate_rounds")
    if st.button("🚀 运行辩论", type="primary"):
        code = (new_code or "").strip()
        if not code:
            st.warning("请先填股票代码")
        else:
            try:
                with st.spinner(f"多智能体正在辩论 {code} … "
                                "(三分析师 → 多空 → Judge → 交易员 → 风控, 需十几秒~1分钟)"):
                    rec = dp.run_new_debate(code, rounds=int(rounds))
                st.success(f"✅ 完成: {rec['name']}({rec['code']}) → "
                           f"{rec['final_action'].upper()} (信心 {rec['final_conviction']:.0%})")
                st.rerun()
            except Exception as e:
                st.error(f"运行失败: {e}")

# ==================== 决策列表 ====================
decisions = dp.get_recent_debates()

if not decisions:
    st.warning("暂无真实辩论记录。请在上方「运行新辩论」里输入代码, 点 🚀 生成第一条。")
    st.stop()

st.markdown("### 最近决策")
dec_options = [f"{d['datetime']}  {d['code']} {d['name']}  →  {d['final_action'].upper()} (信心 {d['final_conviction']:.0%})"
               for d in decisions]
sel_idx = st.selectbox("选择决策查看完整辩论", options=range(len(dec_options)),
                        format_func=lambda i: dec_options[i])
selected = decisions[sel_idx]

st.divider()


# ==================== 决策概览 ====================
detail = dp.get_debate_detail(selected["id"])

st.subheader(f"📊 决策概览: {detail['name']} ({detail['code']})")

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("最终动作", selected["final_action"].upper())
c2.metric("综合评分", f"{selected['final_score']:+.2f}")
c3.metric("信心", f"{selected['final_conviction']:.0%}")
c4.metric("风控裁决", selected["risk_decision"])
c5.metric("辩论轮数", len(detail.get("debate_rounds", [])))

st.divider()


# ==================== 三分析师并行输出 ====================
st.subheader("1️⃣ 三分析师并行分析")

a1, a2, a3 = st.columns(3)
analysts = detail["analysts"]

for col, (name, key, icon) in zip(
    [a1, a2, a3],
    [("基本面分析师", "fundamental", "💼"),
     ("技术面分析师", "technical",   "📈"),
     ("情绪面分析师", "sentiment",   "🌊")],
):
    with col:
        data = analysts[key]
        view_emoji = {"bullish": "🟢 看多", "bearish": "🔴 看空",
                      "neutral": "⚪ 中性"}.get(data["view"], data["view"])
        st.markdown(f"#### {icon} {name}")
        st.markdown(f"**{view_emoji}** · 分值 {data['score']:+.2f}")
        st.markdown(f"**💭 THINKING**\n{data['thinking']}")
        st.markdown(f"**🔗 REASONING**\n{data['reasoning']}")
        st.markdown(f"**⚠️ RISK**\n{data['risk']}")

st.divider()


# ==================== 多轮辩论 ====================
st.subheader("2️⃣ Bull vs Bear 多轮辩论")

for round_data in detail.get("debate_rounds", []):
    st.markdown(f"#### Round {round_data['round']}")
    bull_col, bear_col = st.columns(2)
    with bull_col:
        st.success(f"🐂 **多头 (Bull)**\n\n{round_data['bull']}")
    with bear_col:
        st.error(f"🐻 **空头 (Bear)**\n\n{round_data['bear']}")

st.divider()


# ==================== Judge 裁决 ====================
st.subheader("3️⃣ Researcher Judge 最终裁决")

judge = detail["judge"]
j_view = {"bullish": "🟢 看多", "bearish": "🔴 看空",
          "neutral": "⚪ 中性"}.get(judge["solution"], judge["solution"])

jc1, jc2, jc3 = st.columns([1, 1, 2])
with jc1:
    st.metric("结论", j_view)
with jc2:
    st.metric("综合分 / 信心", f"{judge['score']:+.2f} / {judge['conviction']:.0%}")
with jc3:
    st.info(f"**REASONING**: {judge['reasoning']}")
st.success(f"**EXPLANATION**: {judge['explanation']}")

st.divider()


# ==================== 交易员下单 ====================
st.subheader("4️⃣ 交易员执行方案")

trader = detail["trader"]
t1, t2, t3, t4 = st.columns(4)
t1.metric("动作", trader["action"].upper())
t2.metric("仓位", f"{trader['size_pct']:.1%}")
t3.metric("入场 / 止损 / 止盈",
           f"{trader['entry_price']:.2f} / {trader['stop_loss_price']:.2f} / {trader['take_profit_price']:.2f}")
t4.metric("持仓天数", f"{trader['holding_days']} 天")

st.info(f"📝 {trader['reasoning']}")

st.divider()


# ==================== 风控审核 ====================
st.subheader("5️⃣ 风控经理审核")

risk = detail["risk_review"]
r_color = {"approve": "success", "modify": "warning",
           "reject": "error"}.get(risk["action"], "info")

if r_color == "success":
    st.success(f"✅ **{risk['action'].upper()}** — {risk['reasoning']}")
elif r_color == "warning":
    st.warning(f"⚠️ **{risk['action'].upper()}** — {risk['reasoning']}")
else:
    st.error(f"⛔ **{risk['action'].upper()}** — {risk['reasoning']}")

with st.expander("🔬 看看完整的原始 XML 输出 (Hermes 格式)"):
    raw_xml = detail.get("raw_xml")
    if raw_xml:
        st.code(raw_xml, language="xml")
    else:
        st.caption("该记录未保存原始 XML trace (Mock 记录或旧格式)。"
                   "运行一条新辩论即可看到真实 Hermes XML 输出。")
