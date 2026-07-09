"""今日 A股简报 (100% klineshare 实时数据).

内容:
  1. 大盘 regime: 主要指数实时涨跌 + Top300 池宽度 (涨跌家数)
  2. 热点板块: 概念板块资金流排名 (limit_up scope, 基础版试用 2次/日, 失败则跳过)
  3. 量化候选名单: 反转组合因子排名 (⚠️ 观察名单, 非验证 alpha)

诚实前提: 本项目实测证明该因子扣费后跑输等权、无稳健 OOS alpha。
本简报只提供"市场事实 + 量化排序", 不构成投资建议。

用法: python scripts/today_brief.py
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


def reversal_score(close_w: pd.DataFrame) -> pd.Series:
    """最后一根 bar 的反转组合 z-score (higher=买超跌/低于均线). 无前视."""
    px = close_w.dropna(how="all")
    z = lambda s: (s - s.mean()) / (s.std() + 1e-9)
    rev5 = -(px.iloc[-1] / px.iloc[-6] - 1)
    rev10 = -(px.iloc[-1] / px.iloc[-11] - 1)
    rev20 = -(px.iloc[-1] / px.iloc[-21] - 1)
    ma_dev = -(px.iloc[-1] / px.iloc[-20:].mean() - 1)
    return ((z(rev5) + z(rev10) + z(rev20) + z(ma_dev)) / 4).dropna()


def main() -> int:
    print("=" * 60)
    print(f"  今日 A股简报  ({pd.Timestamp('today').date()})  数据源: klineshare")
    print("=" * 60)
    if not ks.health():
        print("✗ klineshare 不可用"); return 1

    # ---- 1. 大盘 regime ----
    idx = ks.batch_realtime(["000001.SS", "399001.SZ", "399006.SZ",
                             "000300.SS", "000905.SS", "000852.SS"])
    print("\n【1】大盘指数 (实时)")
    for c in ["000001", "399001", "399006", "000300", "000905", "000852"]:
        v = idx.get(c)
        if v:
            arrow = "▲" if v["change_pct"] >= 0 else "▼"
            print(f"    {v['name']:8s} {v['price']:>9.2f}  {arrow}{v['change_pct']:+.2f}%")

    # 宽度: top300 池涨跌家数
    codes = []
    uf = _ROOT / "output" / "universe_top300.txt"
    if uf.exists():
        codes = [x for x in uf.read_text(encoding="utf-8").splitlines()[1:] if x.strip()]
    rt = ks.batch_realtime(codes) if codes else {}
    if rt:
        chg = pd.Series({c: v["change_pct"] for c, v in rt.items()})
        up, dn = int((chg > 0).sum()), int((chg < 0).sum())
        med = chg.median()
        breadth = up / (up + dn) if (up + dn) else 0
        print(f"\n    Top300池宽度: 涨 {up} / 跌 {dn} (涨占比 {breadth:.0%}), 中位涨幅 {med:+.2f}%")
        regime = ("普涨/强势" if breadth > 0.6 else "普跌/弱势" if breadth < 0.4
                  else "分化/震荡")
        print(f"    → 盘面 regime: {regime}")

    # ---- 2. 热点板块 (limit_up scope, 试用受限) ----
    print("\n【2】热点概念板块 (资金流 Top, 基础版试用受限)")
    try:
        p = ks._get("/limit-up/plates/concept", {"limit": 8})
        for d in (p.get("data") or [])[:8]:
            ff = (d.get("fund_flow") or 0) / 1e8
            print(f"    {d['name']:14s} 均涨 {d.get('change_percent',0)*100:+5.2f}%  "
                  f"涨停 {d.get('limit_up_count',0):>2}  资金流 {ff:+.1f}亿")
    except Exception as e:
        print(f"    (跳过: {e})")

    # ---- 3. 量化候选 (反转筛选, 观察名单) ----
    print("\n【3】量化反转筛选候选  ⚠️ 观察名单, 非验证信号")
    cache = _ROOT / "cache" / "ks_daily_top300_600.pkl"
    if not cache.exists():
        print("    缺日K缓存, 先跑 walkforward_lgbm_barra.py 生成"); return 0
    daily = pd.read_pickle(cache)
    daily["date"] = pd.to_datetime(daily["date"])
    close_w = daily.pivot(index="date", columns="code", values="close")
    last_bar = close_w.index[-1].date()
    score = reversal_score(close_w).sort_values(ascending=False)

    # 行业
    corp_cache = _ROOT / "cache" / "ks_corp_top295.pkl"
    corp = pd.read_pickle(corp_cache) if corp_cache.exists() else pd.DataFrame()

    top = score.head(15).index.tolist()
    names = ks.batch_realtime(top)
    print(f"    (基于截至 {last_bar} 收盘, 次开可入场; 分越高=近期超跌越多)")
    print(f"    {'代码':8s} {'名称':10s} {'现价':>8s} {'今涨幅':>7s} {'5日':>7s} {'行业':10s} 反转分")
    for c in top:
        v = names.get(c, {})
        px = close_w[c].dropna()
        r5 = (px.iloc[-1] / px.iloc[-6] - 1) * 100 if len(px) > 6 else float("nan")
        ind = corp.loc[c, "industry"] if (len(corp) and c in corp.index) else "?"
        nm = v.get("name", "?")
        pr = v.get("price", float("nan"))
        tc = v.get("change_pct", float("nan"))
        print(f"    {c:8s} {nm:10s} {pr:>8.2f} {tc:>+6.2f}% {r5:>+6.1f}% {ind:10s} {score[c]:+.2f}")

    print("\n" + "=" * 60)
    print("⚠️ 风险与诚实声明:")
    print("  · 本项目回测已证明: 该反转因子非重叠周频 IC t≈1.0 不显著,")
    print("    扣冲击成本后 Top组跑输等权基准 ~55%/年。此名单仅为量化排序,")
    print("    不是预测、不是买入建议。真实 A股无免费公开 alpha。")
    print("  · 若参与: 严格止损、单票≤5%、避免追涨停、认清是高换手博弈。")
    print("  · 大盘弱分化时, 反转(抄超跌)胜率更低, 优先看板块与资金主线。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
