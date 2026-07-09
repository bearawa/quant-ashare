"""REV5 (及其它反转/价量因子) 的 Barra 中性化检验.

上一轮发现: 严格 walk-forward 的 LightGBM OOS IC≈0 不显著, 唯一显著的是朴素
反转 REV5 (t=2.63). 本脚本回答: REV5 的边际是**真 alpha** 还是只是 Size/流动性
风格的镜像? 做法 = 把因子过项目的 Barra 分层中性化, 比中性化前后的 IC / t.

判据:
    残差 t 仍 >=2  -> 真 alpha (风格剥不掉)
    残差 t 塌到 <1 -> 赚的是风格 beta (小盘/低流动性等)

数据全部命中 cache/ (上一轮已拉), 秒级出结果.

用法: python scripts/rev5_barra_check.py
"""
from __future__ import annotations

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

# 复用 walkforward 模块的加载器/中性化/评估 (import 不会触发 main)
spec = importlib.util.spec_from_file_location(
    "wf", _ROOT / "scripts" / "walkforward_lgbm_barra.py")
wf = importlib.util.module_from_spec(spec); spec.loader.exec_module(wf)
from barra_neutralize import explained_variance_by_styles, compute_all_styles


def main() -> int:
    print("=" * 66)
    print("  REV5 / 反转因子 的 Barra 中性化检验 (100% klineshare, 用缓存)")
    print("=" * 66)

    codes = wf.load_universe()
    daily = wf.load_daily(codes, 600, refresh=False)
    corp = wf.load_corp(sorted(daily["code"].unique()), refresh=False)
    print(f"  面板: {daily['code'].nunique()} 股 × {daily['date'].nunique()} 日 | "
          f"行业 {corp['industry'].nunique()} 类")

    feat = wf.alpha_pandas.compute_pandas_alpha(daily)
    fwd, _ = wf.build_label(daily, horizon=5)
    close_w = (daily.assign(date=pd.to_datetime(daily["date"]))
               .pivot(index="date", columns="code", values="close"))

    # 预热后有效区间 (前 60 日因子 NaN)
    dates = feat.index.get_level_values("date").unique().sort_values()
    warm = dates[60:]

    test_factors = ["REV5", "REV10", "REV20", "MA_DIFF20", "TURN_R20", "MOM_REV_MIX"]
    print(f"\n{'因子':12s} {'原始IC':>9s} {'原始t':>7s} | {'残差IC':>9s} {'残差t':>7s} | "
          f"{'风格解释%':>8s}  判定")
    print("-" * 78)

    rows = []
    for fac_name in test_factors:
        if fac_name not in feat.columns:
            continue
        sig = feat[fac_name]
        sig = sig[sig.index.get_level_values("date").isin(warm)].dropna()

        # 原始 IC
        ic_raw = wf.per_date_ic(sig, fwd)
        st_raw = wf.ic_ir(ic_raw)

        # Barra 残差 (把因子当 pred 喂中性化)
        resid = wf.barra_residual(sig, close_w, daily, corp)
        ic_res = wf.per_date_ic(resid, fwd)
        st_res = wf.ic_ir(ic_res)

        # 风格对因子的解释度 (逐日 R² 均值): 用最后 120 个截面抽样估计
        expl = []
        sample_dates = sig.index.get_level_values("date").unique().sort_values()[-120:]
        ret_w = close_w.pct_change(); mkt = ret_w.mean(axis=1)
        vol_w = (daily.assign(date=pd.to_datetime(daily["date"]))
                 .pivot(index="date", columns="code", values="volume"))
        turn_w = vol_w.div(corp["float_shares"].reindex(vol_w.columns).replace(0, np.nan), axis=1)
        for t in sample_dates[::10]:                    # 每 10 天抽一次, 省时
            cds = sig.loc[t].index
            hist = ret_w.loc[:t, cds]
            if len(hist) < 60:
                continue
            mcap = (corp["total_shares"].reindex(cds) * close_w.loc[t, cds]).dropna()
            if len(mcap) < 30:
                continue
            try:
                styles = compute_all_styles(
                    market_cap=mcap, returns=hist, market_return=mkt.loc[:t],
                    turnover_1m=turn_w.loc[:t, cds].tail(21).mean(),
                    turnover_3m=turn_w.loc[:t, cds].tail(63).mean(),
                    turnover_12m=turn_w.loc[:t, cds].tail(252).mean())
                expl.append(explained_variance_by_styles(sig.loc[t], styles))
            except Exception:
                pass
        expl_pct = float(np.mean(expl)) * 100 if expl else float("nan")

        # 判定
        tr, te = st_raw["ic_t_stat"], st_res["ic_t_stat"]
        if abs(tr) < 2:
            verdict = "原始不显著"
        elif abs(te) >= 2:
            verdict = "✅真alpha(风格剥不掉)"
        elif abs(te) >= 1:
            verdict = "△部分风格"
        else:
            verdict = "❌主要是风格beta"

        print(f"{fac_name:12s} {st_raw['ic_mean']:+9.4f} {tr:+7.2f} | "
              f"{st_res['ic_mean']:+9.4f} {te:+7.2f} | {expl_pct:7.1f}%  {verdict}")
        rows.append({"factor": fac_name, "ic_raw": st_raw["ic_mean"], "t_raw": tr,
                     "ic_resid": st_res["ic_mean"], "t_resid": te, "style_expl_pct": expl_pct,
                     "verdict": verdict})

    print("=" * 78)
    print("解读:")
    print("  · 原始 t>=2 且 残差 t>=2  => 该反转是真 alpha, Barra 风格解释不掉")
    print("  · 原始 t>=2 但 残差 t<1   => 赚的是风格(小盘/低流动性), 不是特质 alpha")
    print("  · 风格解释% = Barra 六风格因子对该因子截面的平均 R² (越高越像风格)")

    out = _ROOT / "output" / "rev5_barra_check.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\n结果已存: output/rev5_barra_check.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
