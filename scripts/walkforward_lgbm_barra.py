"""严格 walk-forward LightGBM + Barra 中性化残差 IC + 衰减监控.

回答两个问题 (数据 100% klineshare):
  Q1 换模型: 用滚动训练的 LightGBM (36 个 pandas 因子) 取代固定因子公式,
     严格 walk-forward (训练 label 截止 t-horizon, 杜绝未来泄露), 看 OOS IC.
  Q2 加中性化: 把模型预测过项目的 Barra 分层中性化 (真实市值 Size + 申万行业),
     对比 "原始 IC" vs "剥离风格后残差 IC" —— 模型的边际到底是 alpha 还是风格 beta?

复用项目模块:
  factors.alpha_pandas.compute_pandas_alpha   —— 36 个 A股因子
  barra_neutralize.compute_all_styles / neutralize_hierarchical
  alpha_decay.monitor.rolling_ic_decay / ic_ir / half_life_estimate

数据:
  股票池 = output/universe_top300.txt (成交额 Top300, 由 backtest_klineshare 生成)
  日K/股本/行业均来自 klineshare, 带 pickle 缓存 (cache/).

用法:
  python scripts/walkforward_lgbm_barra.py
  python scripts/walkforward_lgbm_barra.py --horizon 5 --train-days 180 --refresh
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

# 项目模块 (这些 __init__ 干净, 不引 akshare/qlib)
from barra_neutralize import compute_all_styles, neutralize_hierarchical
from alpha_decay.monitor import rolling_ic_decay, ic_ir, half_life_estimate


def _load_file(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


ks = _load_file("klineshare", "data_adapter/klineshare.py")
# alpha_pandas 无内部依赖, 文件加载避开 factors/__init__ 的 qlib
alpha_pandas = _load_file("alpha_pandas", "factors/alpha_pandas.py")


# ==================== 数据 (带缓存) ====================
def load_universe() -> list[str]:
    f = _ROOT / "output" / "universe_top300.txt"
    if not f.exists():
        raise SystemExit("缺 output/universe_top300.txt, 先跑 "
                         "backtest_klineshare.py --universe top300")
    return [x for x in f.read_text(encoding="utf-8").splitlines()[1:] if x.strip()]


def load_daily(codes, bars, refresh) -> pd.DataFrame:
    cache = _ROOT / "cache" / f"ks_daily_top{len(codes)}_{bars}.pkl"
    if cache.exists() and not refresh:
        print(f"  日K命中缓存 {cache.name}")
        return pd.read_pickle(cache)
    import time
    print(f"  拉取 {len(codes)} 只日K (klineshare)...")
    frames, ok = [], 0
    for i, c in enumerate(codes):
        df = ks.fetch_kline(c, count=bars, adjust="forward")
        if not df.empty and len(df) >= 120:
            df["pct_chg"] = df["close"].pct_change() * 100
            frames.append(df[["date", "open", "close", "high", "low",
                              "volume", "amount", "pct_chg", "code"]])
            ok += 1
        if (i + 1) % 50 == 0:
            print(f"    {i + 1}/{len(codes)} 成功 {ok}")
        time.sleep(0.3)
    daily = pd.concat(frames, ignore_index=True)
    cache.parent.mkdir(exist_ok=True)
    daily.to_pickle(cache)
    print(f"  日K缓存 -> {cache.name} ({daily.shape})")
    return daily


def load_corp(codes, refresh) -> pd.DataFrame:
    cache = _ROOT / "cache" / f"ks_corp_top{len(codes)}.pkl"
    if cache.exists() and not refresh:
        print(f"  corp 命中缓存 {cache.name}")
        return pd.read_pickle(cache)
    print(f"  拉取 {len(codes)} 只公司资料 (股本+行业)...")
    info = ks.batch_corp_info(codes)
    df = pd.DataFrame(info.values()).set_index("code")
    cache.parent.mkdir(exist_ok=True)
    df.to_pickle(cache)
    print(f"  corp 缓存 -> {cache.name} ({df.shape})")
    return df


# ==================== 特征 / 标签 ====================
def build_label(daily: pd.DataFrame, horizon: int):
    """次开入场、h 日后收盘出场的前向收益 (raw) 与 波动率归一化 (train).

    Returns: fwd(raw, MultiIndex date,code), lab(vol-adj, 同 index)
    """
    daily = daily.copy()
    daily["date"] = pd.to_datetime(daily["date"])
    parts_fwd, parts_lab = [], []
    for code, g in daily.groupby("code"):
        g = g.sort_values("date").set_index("date")
        entry = g["open"].shift(-1)                      # t+1 开盘买入
        exit_ = g["close"].shift(-horizon)               # t+h 收盘卖出
        fwd = exit_ / entry - 1
        vol = g["close"].pct_change().rolling(20).std()
        lab = fwd / (vol + 1e-8)
        parts_fwd.append(fwd.rename("fwd").to_frame().assign(code=code).reset_index())
        parts_lab.append(lab.rename("lab").to_frame().assign(code=code).reset_index())
    fwd = pd.concat(parts_fwd).set_index(["date", "code"])["fwd"].sort_index()
    lab = pd.concat(parts_lab).set_index(["date", "code"])["lab"].sort_index()
    return fwd, lab


def cs_zscore(feat: pd.DataFrame) -> pd.DataFrame:
    """逐日截面 z-score + clip, 缺失填 0 (对齐 run_holdout_v6)."""
    def _z(s):
        sd = s.std()
        return (s - s.mean()) / sd if sd > 0 else s * 0
    return feat.groupby(level="date").transform(_z).clip(-3, 3).fillna(0)


# ==================== walk-forward LightGBM ====================
def fit_lgbm(X, y):
    import lightgbm as lgb
    m = lgb.LGBMRegressor(
        n_estimators=200, num_leaves=31, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
        reg_lambda=1.0, n_jobs=-1, verbose=-1,
    )
    m.fit(X, y)
    return m


def walk_forward(X, y, train_days, step, horizon):
    """滚动 OOS: 每块用前 train_days 训练 (label 截止块尾-horizon), 预测后 step 天."""
    dates = X.index.get_level_values("date").unique().sort_values()
    preds = []
    i = train_days
    while i < len(dates):
        j = min(i + step, len(dates))
        tr_s = dates[i - train_days]
        tr_e = dates[i - 1]
        # label cutoff: 训练样本 t 需满足 t+horizon <= tr_e (label 已实现)
        cut_pool = dates[dates <= tr_e]
        if len(cut_pool) <= horizon:
            i = j; continue
        label_cut = cut_pool[-(horizon + 1)]
        te_s, te_e = dates[i], dates[j - 1]
        Xtr = X.loc[tr_s:label_cut]; ytr = y.loc[tr_s:label_cut]
        mask = ytr.notna() & Xtr.notna().all(axis=1)
        Xtr, ytr = Xtr[mask], ytr[mask]
        if len(Xtr) < 800:
            i = j; continue
        m = fit_lgbm(Xtr.values, ytr.values)
        Xte = X.loc[te_s:te_e]
        preds.append(pd.Series(m.predict(Xte.values), index=Xte.index))
        i = j
    return pd.concat(preds).sort_index() if preds else pd.Series(dtype=float)


# ==================== Barra 中性化 (逐截面) ====================
def barra_residual(pred, close_w, daily, corp, min_names=30):
    """对每个预测日, 用 as-of 风格因子+行业中性化 pred, 返回残差 Series (同 index)."""
    ret_w = close_w.pct_change()
    mkt_ret = ret_w.mean(axis=1)                       # 等权市场收益 (Beta 基准)
    # 每股流通股本 (股), 用于换手率
    float_sh = corp["float_shares"].reindex(close_w.columns)
    total_sh = corp["total_shares"].reindex(close_w.columns)
    industry = corp["industry"].reindex(close_w.columns)
    # 日换手率面板 = volume / 流通股本
    vol_w = (daily.assign(date=pd.to_datetime(daily["date"]))
             .pivot(index="date", columns="code", values="volume")
             .reindex(index=close_w.index, columns=close_w.columns))
    turn_w = vol_w.div(float_sh.replace(0, np.nan), axis=1)

    dates = pred.index.get_level_values("date").unique().sort_values()
    resid_parts = []
    for t in dates:
        codes = pred.loc[t].index
        hist_ret = ret_w.loc[:t, codes]
        if len(hist_ret) < 60:
            continue
        mcap = (total_sh[codes] * close_w.loc[t, codes]).dropna()
        if len(mcap) < min_names:
            continue
        styles = compute_all_styles(
            market_cap=mcap,
            returns=hist_ret,
            market_return=mkt_ret.loc[:t],
            turnover_1m=turn_w.loc[:t, codes].tail(21).mean(),
            turnover_3m=turn_w.loc[:t, codes].tail(63).mean(),
            turnover_12m=turn_w.loc[:t, codes].tail(252).mean(),
        )
        alpha_t = pred.loc[t]
        resid = neutralize_hierarchical(
            alpha=alpha_t, style_factors=styles,
            industries=industry[codes], weights=np.sqrt(mcap),
        )
        resid_parts.append(pd.Series(resid.values, index=pd.MultiIndex.from_product(
            [[t], resid.index], names=["date", "code"])))
    return pd.concat(resid_parts).sort_index() if resid_parts else pd.Series(dtype=float)


# ==================== IC 评估 ====================
def per_date_ic(signal, fwd):
    common = signal.index.intersection(fwd.dropna().index)
    s = signal.loc[common]; f = fwd.loc[common]
    return (s.groupby(level="date")
            .apply(lambda x: x.corr(f.loc[x.index], method="spearman")).dropna())


def report_ic(ic, label):
    st = ic_ir(ic)
    hl = half_life_estimate(ic)
    hl_s = "∞(未衰减)" if hl == float("inf") else (f"{hl:.0f}d" if hl == hl else "NA")
    print(f"  {label:16s} IC {st['ic_mean']:+.4f}  ICIR {st['icir']:+.2f}  "
          f"t {st['ic_t_stat']:+.2f}  IC>0 {float((ic>0).mean()):.1%}  "
          f"半衰期 {hl_s}  n={len(ic)}")
    return st


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=5)
    ap.add_argument("--train-days", type=int, default=180)
    ap.add_argument("--step", type=int, default=21)
    ap.add_argument("--bars", type=int, default=600)
    ap.add_argument("--refresh", action="store_true", help="重拉数据缓存")
    args = ap.parse_args()

    print("=" * 66)
    print("  walk-forward LightGBM + Barra 中性化 (100% klineshare)")
    print("=" * 66)
    if not ks.health():
        print("✗ klineshare 不可用"); return 1

    codes = load_universe()
    daily = load_daily(codes, args.bars, args.refresh)
    corp = load_corp(sorted(daily["code"].unique()), args.refresh)
    n_days = daily["date"].nunique()
    print(f"  面板: {daily['code'].nunique()} 股 × {n_days} 交易日 | "
          f"行业 {corp['industry'].nunique()} 类")

    print("\n[1] 计算 36 个 pandas 因子 + 截面标准化...")
    feat = alpha_pandas.compute_pandas_alpha(daily)
    feat_z = cs_zscore(feat)

    print(f"[2] 标签: 次开入场 / {args.horizon}日出场 / 波动率归一化...")
    fwd, lab = build_label(daily, args.horizon)
    aligned = feat_z.join(lab.rename("lab"), how="inner")
    valid = aligned["lab"].notna() & aligned.drop(columns="lab").notna().all(axis=1)
    X = aligned.drop(columns="lab")[valid]
    y = aligned["lab"][valid]
    print(f"    有效训练样本 {len(X)}")

    print(f"[3] 严格 walk-forward LightGBM "
          f"(train={args.train_days}d, step={args.step}d, label_cut=t-{args.horizon})...")
    pred = walk_forward(X, y, args.train_days, args.step, args.horizon)
    if pred.empty:
        print("✗ 无 OOS 预测 (数据太短?)"); return 1
    oos_dates = pred.index.get_level_values("date").unique()
    print(f"    OOS 预测 {len(pred)} 条, {len(oos_dates)} 天 "
          f"({oos_dates.min().date()} ~ {oos_dates.max().date()})")

    print("[4] Barra 分层中性化 (真实市值 Size + 申万行业, 逐截面)...")
    close_w = (daily.assign(date=pd.to_datetime(daily["date"]))
               .pivot(index="date", columns="code", values="close"))
    resid = barra_residual(pred, close_w, daily, corp)
    print(f"    残差覆盖 {len(resid)} 条")

    print("\n" + "=" * 66)
    print("  IC 对比 (OOS): 模型原始 vs Barra 残差")
    print("=" * 66)
    ic_raw = per_date_ic(pred, fwd)
    ic_res = per_date_ic(resid, fwd)
    st_raw = report_ic(ic_raw, "模型原始预测")
    st_res = report_ic(ic_res, "Barra残差")
    print("-" * 66)
    # 保留率仅在原始信号本身显著 (|t|>=2) 时才有意义, 否则是"零除零"假象
    if abs(st_raw["ic_t_stat"]) >= 2:
        keep = st_res["icir"] / st_raw["icir"] * 100 if st_raw["icir"] else float("nan")
        verdict = "边际主要是真alpha" if keep > 60 else "边际大半来自风格beta"
        print(f"  风格剥离后 ICIR 保留率: {keep:.0f}%  ({verdict})")
    else:
        print("  原始预测 IC 不显著 (|t|<2), 中性化对比无意义 (零除零), 保留率 N/A")

    # 单因子对照: 最强单因子 REV5 的 IC (基准线)
    ic_rev = per_date_ic(feat_z["REV5"].loc[X.index], fwd)
    report_ic(ic_rev, "对照:REV5单因子")

    print("\n" + "=" * 66)
    print("  IC 衰减监控 (rolling)")
    print("=" * 66)
    pred_w = pred.unstack("code"); fwd_w = fwd.reindex(pred.index).unstack("code")
    decay = rolling_ic_decay(pred_w, fwd_w, windows=[20, 60])
    for w in ["ic_20d", "ic_60d"]:
        s = decay[w].dropna()
        if len(s):
            print(f"  {w}: 首 {s.iloc[0]:+.4f} -> 末 {s.iloc[-1]:+.4f}  "
                  f"(均 {s.mean():+.4f})")

    print("\n⚠ 结论口径:")
    print(f"  · OOS {len(oos_dates)} 天 × ~{daily['code'].nunique()} 股, 严格防泄露(label_cut=t-{args.horizon})")
    print("  · Barra 用真实市值(总股本×价)+申万行业, Size/行业中性为真中性化")
    print("  · 股本为当前快照×历史价(近似), 未做历史股本回溯; 未做停牌/退市精修")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
