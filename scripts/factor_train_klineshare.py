"""因子筛选 + 训练 (仅 klineshare 数据源, 无 akshare 依赖).

流程 (对齐项目诚实原则):
    1. 候选因子库: 6 个纯截面因子 (动量/反转/低波/彩票/量能/非流动性), 仅用 <= t 数据.
    2. 显著性筛选: 逐因子算 IC 序列的 t 统计量, 只保留 |t| > 2 (95% 置信下有效).
    3. 训练: 在样本内窗口 (前 60% 期) 用 IC 加权拟合线性合成因子, 权重 = 存活因子的样本内平均 IC.
    4. 样本外验证: 固定权重应用到后 40% 期, 报告合成因子 OOS 的 IC t 值 / 分组单调性 / 多空 t 值.

关键: 因子筛选 + 权重拟合只用样本内数据, 样本外做真实验证, 杜绝前视/过拟合.

回测口径与 backtest_klineshare 一致: 决策 close[t], 前向收益 open[t+1]→open[t_next+1] (T+1, 次开).

用法:
    python scripts/factor_train_klineshare.py --universe top300 --bars 500
    python scripts/factor_train_klineshare.py --universe hot --quantiles 5 --train-frac 0.6
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

_ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# 复用 backtest_klineshare 的面板构建 / 股票池 / klineshare 加载 (同一诚实口径)
bt = _load("bt_ks", "scripts/backtest_klineshare.py")


# ============ 候选因子库 (截面, 仅用 <= t 数据) ============
# 每个函数: (close_df, amount_df, t 索引) -> 截面 raw Series (index=code)
def f_mom20(close, amt, t, w=20, skip=5):
    """中期动量, 跳过近 skip 天 (规避短期反转污染)."""
    px = close.iloc[: t + 1]
    return px.iloc[-skip - 1] / px.iloc[-w - skip - 1] - 1


def f_rev5(close, amt, t, w=5):
    """短期反转 (A股散户最稳的一类)."""
    px = close.iloc[: t + 1]
    return -(px.iloc[-1] / px.iloc[-w - 1] - 1)


def f_lowvol20(close, amt, t, w=20):
    """低波动溢价 (负号: 低波打高分)."""
    r = close.iloc[: t + 1].pct_change()
    return -r.iloc[-w:].std()


def f_maxret20(close, amt, t, w=20):
    """彩票/MAX 效应 (负号: 近月单日暴涨越大, 未来越差)."""
    r = close.iloc[: t + 1].pct_change()
    return -r.iloc[-w:].max()


def f_amt_trend(close, amt, t):
    """量能趋势: 近 5 日均额 / 近 20 日均额 (关注度变化, 方向由筛选决定)."""
    a = amt.iloc[: t + 1]
    return a.iloc[-5:].mean() / (a.iloc[-20:].mean() + 1.0)


def f_illiq20(close, amt, t, w=20):
    """Amihud 非流动性: mean(|ret| / amount), 放大到可读量级."""
    r = close.iloc[: t + 1].pct_change().abs()
    a = amt.iloc[: t + 1]
    return (r.iloc[-w:] / (a.iloc[-w:] + 1.0)).mean() * 1e10


FACTORS = {
    "mom20_skip5": f_mom20,
    "rev5": f_rev5,
    "lowvol20": f_lowvol20,
    "maxret20": f_maxret20,
    "amt_trend": f_amt_trend,
    "illiq20": f_illiq20,
}

MIN_HIST = 65   # 因子最长回看窗 (mom20 需 ~26, illiq 需 20, 留足预热)


def _z(s: pd.Series) -> pd.Series:
    """截面 z-score, 稳健到全 NaN / 零方差."""
    s = s.astype(float)
    mu, sd = s.mean(), s.std()
    if not np.isfinite(sd) or sd < 1e-12:
        return pd.Series(0.0, index=s.index)
    return (s - mu) / sd


def _t_stat(ic: np.ndarray) -> float:
    ic = ic[np.isfinite(ic)]
    if len(ic) < 3 or ic.std() < 1e-12:
        return float("nan")
    return ic.mean() / ic.std() * np.sqrt(len(ic))


def build_period_data(close, open_, amount, freq):
    """走一遍调仓期, 返回:
        z_panels: list[dict factor->z Series]   每期各因子截面 z 分
        fwds:     list[Series]                   每期前向收益 (次开→次开)
    """
    n = len(close)
    reb = list(range(MIN_HIST, n - 1, freq))
    z_panels, fwds = [], []
    for j in range(len(reb) - 1):
        t, t_next = reb[j], reb[j + 1]
        entry_d, exit_d = t + 1, t_next + 1
        if exit_d >= n:
            break
        fwd = open_.iloc[exit_d] / open_.iloc[entry_d] - 1   # 前向收益: 次开 → 次开
        row = {}
        for name, fn in FACTORS.items():
            raw = fn(close, amount, t)
            row[name] = _z(raw.reindex(close.columns))
        z_panels.append(row)
        fwds.append(fwd)
    return z_panels, fwds


def factor_ic_series(z_panels, fwds, name):
    """单因子逐期 IC (截面 Spearman)."""
    ics = []
    for zp, fwd in zip(z_panels, fwds):
        z = zp[name]
        valid = z.index.intersection(fwd.dropna().index)
        valid = [c for c in valid if np.isfinite(z[c])]
        if len(valid) >= 5:
            ics.append(pd.Series(z[valid]).rank().corr(fwd[valid].rank()))
    return np.array([x for x in ics if x == x])


def composite_ic_and_groups(z_panels, fwds, weights, n_q):
    """给定因子权重, 逐期算合成因子 IC + 分组前向收益."""
    ics, q_rets = [], []
    for zp, fwd in zip(z_panels, fwds):
        comp = sum(w * zp[f] for f, w in weights.items())
        valid = comp.index.intersection(fwd.dropna().index)
        valid = [c for c in valid if np.isfinite(comp[c])]
        if len(valid) < n_q * 2:
            continue
        cv, fv = comp[valid], fwd[valid]
        ics.append(pd.Series(cv).rank().corr(fv.rank()))
        grp = pd.qcut(pd.Series(cv).rank(method="first"), n_q, labels=False)
        q_rets.append(fv.groupby(grp).mean().reindex(range(n_q)).to_numpy(float))
    return np.array([x for x in ics if x == x]), (np.array(q_rets) if q_rets else np.empty((0, n_q)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", type=str, default="")
    ap.add_argument("--universe", type=str, default="top300",
                    help="hot=热门30 | top<N>=当日成交额TopN (如 top300)")
    ap.add_argument("--bars", type=int, default=500)
    ap.add_argument("--freq", type=int, default=5, help="调仓间隔(交易日)")
    ap.add_argument("--quantiles", type=int, default=5)
    ap.add_argument("--train-frac", type=float, default=0.6, help="样本内窗口占比")
    ap.add_argument("--t-thresh", type=float, default=2.0, help="因子入选的 |IC t| 阈值")
    ap.add_argument("--refresh-universe", action="store_true")
    args = ap.parse_args()

    print("=" * 64)
    print("  因子筛选 + 训练 (klineshare, |t| > %.1f 显著性筛选)" % args.t_thresh)
    print("=" * 64)
    ks = bt._load_klineshare()
    if not ks.health():
        print("✗ klineshare 不可用"); return 1

    codes = bt._build_universe(ks, args)
    print(f"股票池 {len(codes)} 只 | 调仓 {args.freq}日 | 分位 {args.quantiles} | "
          f"样本内占比 {args.train_frac:.0%}")
    close, open_, amount = bt.build_panels(ks, codes, args.bars)

    z_panels, fwds = build_period_data(close, open_, amount, args.freq)
    P = len(z_panels)
    if P < 20:
        print(f"✗ 有效期数太少 ({P}), 加大 --bars"); return 1
    n_tr = max(8, int(P * args.train_frac))
    print(f"  有效调仓期 {P} 期  →  样本内 {n_tr} 期 / 样本外 {P - n_tr} 期")
    print("-" * 64)

    # ---- 1) 样本内逐因子显著性筛选 ----
    print(f"  [1] 样本内因子显著性 (前 {n_tr} 期, |t|>{args.t_thresh:.0f} 入选):")
    tr_z, tr_f = z_panels[:n_tr], fwds[:n_tr]
    survivors, ic_train = {}, {}
    for name in FACTORS:
        ic = factor_ic_series(tr_z, tr_f, name)
        t = _t_stat(ic)
        ic_train[name] = ic.mean() if len(ic) else float("nan")
        keep = np.isfinite(t) and abs(t) > args.t_thresh
        mark = "✓入选" if keep else "  剔除"
        print(f"    {name:12s}  IC {ic.mean():+.4f}  t {t:+6.2f}  {mark}")
        if keep:
            survivors[name] = ic.mean()      # IC 加权 (含正负号)

    if not survivors:
        print("-" * 64)
        print(f"  ⚠ 无因子在样本内达到 |t|>{args.t_thresh:.0f}: 该股票池/区间无稳定 alpha,")
        print("    诚实结论优先于强行训练 — 不产出合成因子.")
        print("=" * 64)
        return 0

    # ---- 2) 训练: IC 加权合成 (权重归一) ----
    norm = sum(abs(w) for w in survivors.values())
    weights = {f: w / norm for f, w in survivors.items()}
    print("-" * 64)
    print("  [2] 训练合成因子 (IC 加权, 样本内拟合):")
    print("    " + "  ".join(f"{f} {w:+.2f}" for f, w in weights.items()))

    # ---- 3) 样本外验证 ----
    te_z, te_f = z_panels[n_tr:], fwds[n_tr:]
    ic_oos, q_mat = composite_ic_and_groups(te_z, te_f, weights, args.quantiles)
    print("-" * 64)
    print("  [3] 样本外验证 (后 %d 期, 权重固定):" % (P - n_tr))
    if len(ic_oos) < 3:
        print("    样本外期数不足, 无法评估"); print("=" * 64); return 0
    t_oos = _t_stat(ic_oos)
    verdict = "显著" if abs(t_oos) > args.t_thresh else "不显著"
    print(f"    合成因子 IC 均值 {ic_oos.mean():+.4f}  |  IC t 值 {t_oos:+.2f} ({verdict})"
          f"  |  IC>0 占比 {(ic_oos > 0).mean():.1%}")
    if len(q_mat):
        ppy = 252 / args.freq
        g_ann = (1 + q_mat.mean(0)) ** ppy - 1
        ls = q_mat[:, -1] - q_mat[:, 0]
        ls_t = _t_stat(ls)
        mono = pd.Series(q_mat.mean(0)).rank().corr(pd.Series(range(args.quantiles)).rank())
        print("    分组年化: " + "  ".join(f"Q{i+1} {a:+6.1%}" for i, a in enumerate(g_ann)))
        ls_sig = "显著" if abs(ls_t) > args.t_thresh else "不显著"
        print(f"    多空(Q{args.quantiles}-Q1) 年化 {(1 + ls.mean())**ppy - 1:+.2%}  "
              f"t 值 {ls_t:+.2f} ({ls_sig})  |  单调性 {mono:+.2f}")
    print("=" * 64)
    print("⚠ 诚实说明: 因子筛选与权重仅用样本内, 样本外为真实 OOS; 小样本下 t 值波动大,")
    print("  单次 OOS 显著不代表可交易, 需滚动多窗口复现.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
