"""每日观察清单 + 自我审计 (100% klineshare).

不是"荐股", 是一个会记账、会回看自己表现的观察工具:
  1. 反转超跌清单 (Top10): 近期跌得多、可能超跌反弹的
  2. 资金主线清单 (Top10): 今日领涨行业里的强势股
  3. 每天把清单落盘 output/watchlist_log.csv (记录当日参考价)
  4. 回看往期清单: 用今日实时价算每只票 flag 以来的收益 + 命中率,
     对照当日市场宽度 (牛市里命中率>宽度才算有用)

诚实前提: 本项目实测两类信号扣费后均无稳健 alpha。此清单价值在于
   "持续记账让你亲眼看它有没有用", 而不是承诺收益。

数据: 缓存历史(cache/ks_daily_top300_600.pkl) + 今日实时, 秒级。
用法: python scripts/daily_watchlist.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

spec = importlib.util.spec_from_file_location("ks", _ROOT / "data_adapter" / "klineshare.py")
ks = importlib.util.module_from_spec(spec); spec.loader.exec_module(ks)

LOG = _ROOT / "output" / "watchlist_log.csv"
TODAY = str(pd.Timestamp("today").date())


def reversal_score(close_w: pd.DataFrame) -> pd.Series:
    px = close_w.dropna(how="all")
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    rev5 = -(px.iloc[-1] / px.iloc[-6] - 1)
    rev10 = -(px.iloc[-1] / px.iloc[-11] - 1)
    rev20 = -(px.iloc[-1] / px.iloc[-21] - 1)
    ma_dev = -(px.iloc[-1] / px.iloc[-20:].mean() - 1)
    return ((z(rev5) + z(rev10) + z(rev20) + z(ma_dev)) / 4).dropna()


def main() -> int:
    print("=" * 62)
    print(f"  每日观察清单 + 自我审计  ({TODAY})  klineshare")
    print("=" * 62)
    if not ks.health():
        print("✗ klineshare 不可用"); return 1

    # ---- 数据: 缓存历史 + 今日实时 ----
    dcache = _ROOT / "cache" / "ks_daily_top300_600.pkl"
    ccache = _ROOT / "cache" / "ks_corp_top295.pkl"
    if not dcache.exists():
        print("缺日K缓存, 先跑 walkforward_lgbm_barra.py"); return 1
    daily = pd.read_pickle(dcache); daily["date"] = pd.to_datetime(daily["date"])
    corp = pd.read_pickle(ccache) if ccache.exists() else pd.DataFrame()
    codes = sorted(daily["code"].unique())
    close_w = daily.pivot(index="date", columns="code", values="close")

    rt = ks.batch_realtime(codes)
    px_today = pd.Series({c: v["price"] for c, v in rt.items() if v.get("price")})
    chg_today = pd.Series({c: v["change_pct"] for c, v in rt.items()})
    name_map = {c: v.get("name", c) for c, v in rt.items()}
    breadth = float((chg_today > 0).mean()) if len(chg_today) else float("nan")
    print(f"  市场宽度(池内): 涨占比 {breadth:.0%} | 中位涨幅 {chg_today.median():+.2f}%")

    # 把今日实时价接到收盘面板末尾, 作为"今日 close"近似 (盘中快照)
    if px_today.notna().any():
        close_w = pd.concat(
            [close_w, px_today.reindex(close_w.columns).to_frame(TODAY).T])

    # ---- 1. 反转超跌清单 ----
    rev = reversal_score(close_w).sort_values(ascending=False)
    rev_top = rev.head(10)

    # ---- 2. 资金主线清单: 今日领涨行业 → 行业内强势股 ----
    ind = corp["industry"] if len(corp) else pd.Series("?", index=codes)
    df = pd.DataFrame({"chg": chg_today, "ind": ind.reindex(chg_today.index)}).dropna()
    ind_rank = (df.groupby("ind")["chg"].agg(["mean", "count"])
                .query("count >= 3").sort_values("mean", ascending=False))
    hot_inds = ind_rank.head(4).index.tolist()
    main_pool = df[df["ind"].isin(hot_inds)].sort_values("chg", ascending=False)
    main_top = main_pool.head(10)

    def show_list(title, items, score_map=None):
        print(f"\n【{title}】")
        print(f"  {'代码':7s} {'名称':9s} {'现价':>8s} {'今涨':>6s} {'行业':10s} {'指标':>7s}")
        for c in items:
            v = rt.get(c, {})
            sc = f"{score_map[c]:+.2f}" if score_map is not None else ""
            indn = str(ind.get(c, "?"))[:10] if hasattr(ind, "get") else "?"
            print(f"  {c:7s} {name_map.get(c,'?'):9s} {v.get('price',float('nan')):>8.2f} "
                  f"{v.get('change_pct',float('nan')):>+5.2f}% {indn:10s} {sc:>7s}")

    show_list("① 反转超跌清单 Top10 (分越高=近期跌越多)", rev_top.index, rev_top)
    hot_txt = " / ".join(f"{i}({ind_rank.loc[i, 'mean']:+.1f}%)" for i in hot_inds)
    print(f"  今日领涨行业: {hot_txt}")
    show_list("② 资金主线清单 Top10 (领涨行业内今日强势)", main_top.index.tolist())

    # ---- 3. 自我审计: 回看往期清单 ----
    audit(px_today, breadth)

    # ---- 4. 落盘今日清单 ----
    rows = [{"date": TODAY, "list": "reversal", "code": c, "name": name_map.get(c, c),
             "ref_price": float(px_today.get(c, np.nan)), "score": float(rev_top[c]),
             "industry": str(ind.get(c, "?"))} for c in rev_top.index]
    rows += [{"date": TODAY, "list": "mainline", "code": c, "name": name_map.get(c, c),
              "ref_price": float(px_today.get(c, np.nan)), "score": float(chg_today.get(c, np.nan)),
              "industry": str(ind.get(c, "?"))} for c in main_top.index]
    new = pd.DataFrame(rows)
    if LOG.exists():
        old = pd.read_csv(LOG, dtype={"code": str})
        old = old[~((old["date"] == TODAY))]     # 同日重跑覆盖
        new = pd.concat([old, new], ignore_index=True)
    LOG.parent.mkdir(exist_ok=True)
    new.to_csv(LOG, index=False)
    print(f"\n今日清单已记账 → output/watchlist_log.csv (累计 {len(new)} 条)")

    print("\n⚠️ 诚实说明: 两类清单本项目回测均无稳健扣费 alpha。命中率需对照'涨占比'——"
          f"今日宽度 {breadth:.0%}, 清单命中率低于它=没用。持续记账才能看清真相, 别据此追高。")
    return 0


def audit(px_today: pd.Series, breadth: float):
    """回看往期清单: flag 以来收益 + 命中率, 对照市场宽度."""
    print("\n" + "-" * 62 + "\n  📒 往期清单表现审计 (flag 以来至今日实时价)\n" + "-" * 62)
    if not LOG.exists():
        print("  (首次运行, 暂无历史; 明日起累积)"); return
    log = pd.read_csv(LOG, dtype={"code": str})
    log = log[log["date"] < TODAY]
    if log.empty:
        print("  (暂无早于今日的记录)"); return
    log["cur"] = log["code"].map(px_today)
    log = log.dropna(subset=["cur", "ref_price"])
    log["ret"] = log["cur"] / log["ref_price"] - 1
    log["days"] = (pd.Timestamp(TODAY) - pd.to_datetime(log["date"])).dt.days
    for lst in ["reversal", "mainline"]:
        sub = log[log["list"] == lst]
        if sub.empty:
            continue
        hit = float((sub["ret"] > 0).mean())
        print(f"  {lst:9s} n={len(sub):3d}  命中率 {hit:.0%}  平均收益 {sub['ret'].mean():+.2%}  "
              f"中位 {sub['ret'].median():+.2%}  (跨 {sub['days'].min()}-{sub['days'].max()}天)")
    print(f"  对照: 今日市场宽度(涨占比) {breadth:.0%} —— 命中率需显著高于它才算清单有效")


if __name__ == "__main__":
    raise SystemExit(main())
