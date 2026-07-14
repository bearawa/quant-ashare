"""页面 4: 回测与策略曲线."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd
import streamlit as st

from webapp import data_providers as dp
from webapp.components import charts


st.set_page_config(page_title="回测与策略", page_icon="📈", layout="wide")

st.title("📈 回测与策略曲线")

# ==================== 加载回测数据 ====================
report = dp.get_backtest_report()
stats = report["stats"]
curve = report["curve"]
ic_df = report["ic"]

# ==================== 关键指标 ====================
st.subheader("核心指标")
st.caption(f"回测区间: {stats['period']}")

c1, c2, c3, c4 = st.columns(4)
c1.metric("年化收益", f"{stats['annual_return']:+.2%}")
c2.metric("超额收益 (vs 沪深300)", f"{stats['excess_annual']:+.2%}")
c3.metric("夏普比率", f"{stats['sharpe']:.2f}")
c4.metric("最大回撤", f"{stats['max_drawdown']:.2%}")

c5, c6, c7, c8 = st.columns(4)
c5.metric("胜率", f"{stats['win_rate']:.1%}")
c6.metric("年化波动", f"{stats['annual_vol']:.2%}")
c7.metric("日均换手", f"{stats['avg_turnover']:.2%}")
c8.metric("交易次数", f"{stats['trade_count']}")

st.divider()


# ==================== 净值曲线 ====================
st.subheader("📈 策略净值曲线")

show_bench = st.checkbox("叠加基准 (沪深 300)", value=True)
show_excess = st.checkbox("叠加超额收益", value=False)

cols = ["strategy"]
if show_bench:
    cols.append("benchmark")
if show_excess:
    cols.append("excess")

st.plotly_chart(charts.nav_curve(curve, cols=cols), use_container_width=True)

# 回撤曲线
st.subheader("📉 回撤 (Drawdown)")
nav_series = curve["strategy"].copy()
nav_series.index = curve["date"]
st.plotly_chart(charts.drawdown_curve(nav_series), use_container_width=True)

st.divider()


# ==================== IC 分析 ====================
st.subheader("🧪 IC 衰减监控")

ic_c1, ic_c2, ic_c3, ic_c4 = st.columns(4)
ic_c1.metric("IC mean",  f"{stats['ic_mean']:.4f}")
ic_c2.metric("ICIR",      f"{stats['icir']:.2f}")
ic_c3.metric("IC 20日",   f"{ic_df['ic_20d'].iloc[-1]:.4f}"
             if not pd.isna(ic_df['ic_20d'].iloc[-1]) else "N/A")
ic_c4.metric("样本天数",  f"{len(ic_df)}")

st.plotly_chart(charts.ic_curve(ic_df), use_container_width=True)

st.caption(
    "💡 **IC 解读**: 日度 IC > 0 = 预测与真实正相关, IC 20日均值稳定在 0.03-0.06 "
    "是主流因子的合理区间. IC 20日均值 < 0.01 持续 2 个月 = **因子衰减**, 建议下线."
)

st.divider()


# ==================== Barra 风格中性化检验 (真实, 读 rev5_barra_check.csv) ====================
st.subheader("🔍 Barra 风格中性化 — 因子真 alpha 检验")
st.caption("对每个因子用 Barra CNE5 六风格做横截面中性化, 看剥掉风格后残差 IC 是否还显著 —— 残差显著才是真 alpha (scripts/rev5_barra_check.py 产出)。")

from pathlib import Path as _Path
_barra_csv = _Path(__file__).resolve().parent.parent.parent / "output" / "rev5_barra_check.csv"
if _barra_csv.exists():
    bdf = pd.read_csv(_barra_csv).rename(columns={
        "factor": "因子", "ic_raw": "原始IC", "t_raw": "原始t",
        "ic_resid": "残差IC(剥风格后)", "t_resid": "残差t",
        "style_expl_pct": "风格解释%", "verdict": "结论",
    })
    st.dataframe(
        bdf, hide_index=True, use_container_width=True,
        column_config={
            "原始IC": st.column_config.NumberColumn(format="%.4f"),
            "原始t": st.column_config.NumberColumn(format="%.2f"),
            "残差IC(剥风格后)": st.column_config.NumberColumn(format="%.4f"),
            "残差t": st.column_config.NumberColumn(format="%.2f"),
            "风格解释%": st.column_config.NumberColumn(format="%.1f%%"),
        },
    )
    st.caption("残差 |t|>2 且与原始同号 = 该因子 alpha 不是风格 beta 假象; 风格解释% = 该因子 IC 被 CNE5 风格因子解释的比例。数据: output/rev5_barra_check.csv")
else:
    st.info("暂无 Barra 检验结果。运行 `python scripts/rev5_barra_check.py` 生成 output/rev5_barra_check.csv 后此处显示真实中性化结果。")

st.divider()


# ==================== 导出 ====================
st.subheader("📥 导出")
csv = curve.to_csv(index=False).encode("utf-8-sig")
st.download_button(
    "下载完整回测数据 (CSV)",
    data=csv, file_name="backtest_curve.csv", mime="text/csv",
)

with st.expander("📋 上线 checklist (12 项硬约束)"):
    st.markdown("""
    - [ ] 回测是否屏蔽 涨跌停 / 停牌 / 财报窗口 / 新股 / ST?
    - [ ] 冲击成本用 sqrt 律, 不是固定 bps?
    - [ ] 风格中性化用 Barra 6 风格, 不是 Size + Industry?
    - [ ] 样本外回测至少 6 个月?
    - [ ] rolling_IC / all_time_IC > 0.7 (最近 60 天)?
    - [ ] 组合日换手率 < 60% (避免手续费吞噬)?
    - [ ] 单票最大仓位 < 5%, 单行业 < 25%?
    - [ ] 波动率目标 + 回撤熔断 (15% limit)?
    - [ ] 因子与公开因子 (FF5) 相关性 < 0.4?
    - [ ] 盘后资金流因子**不能**在盘中用?
    - [ ] 解禁日 / 财报日 前后 2 天不新开仓?
    - [ ] Level2 订单流因子仅用于 T+1 以下频率?
    """)
