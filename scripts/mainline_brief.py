"""今日资金主线 + 个股 K 线形态简报 (100% klineshare).

流程:
  1. 概念板块资金流 Top (limit_up scope, 基础版试用) -> 取热门主线 + 代表个股
  2. 对代表个股拉日K, 用项目 analyze_technicals 出技术形态 + 方向性(非概率)
  3. 按主线分组展示: 现价/今涨/均线位置/RSI/MACD/量价 + 多空信号数

诚实前提: 技术形态是"事实描述", 不是涨跌预测。资金流是盘中快照, 会变。
不构成投资建议。

用法: python scripts/mainline_brief.py
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import pandas as pd

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, _ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m               # dataclass 需模块可在 sys.modules 找到
    spec.loader.exec_module(m)
    return m


ks = _load("ks", "data_adapter/klineshare.py")
rq = _load("rq", "webapp/realtime_quote.py")     # analyze_technicals (纯 requests/pandas/numpy)


def main() -> int:
    print("=" * 66)
    print(f"  今日资金主线 + 个股形态  ({pd.Timestamp('today').date()})  klineshare")
    print("=" * 66)
    if not ks.health():
        print("✗ klineshare 不可用"); return 1

    # ---- 1. 资金流主线 (limit_up 基础版每日仅试用 2 次, 默认跳过避免 429 长退避) ----
    if "--plates" in sys.argv:
        try:
            p = ks._get("/limit-up/plates/concept", {"limit": 10}, retries=1, timeout=6)
            print("\n【资金流 Top 概念主线】")
            for d in (p.get("data") or [])[:6]:
                ff = (d.get("fund_flow") or 0) / 1e8
                print(f"  {d['name']:14s} 均涨 {d.get('change_percent',0)*100:+5.2f}%  "
                      f"涨停 {d.get('limit_up_count',0):>2}  资金 {ff:+6.1f}亿")
        except Exception as e:
            print(f"\n涨停板块接口不可用 (基础版试用已用完): {e}")
    else:
        print("\n【资金流 Top 概念主线】(今日已从盘中快照获取, 见对话; "
              "加 --plates 可现拉, 但消耗基础版每日 2 次试用额度)")

    # ---- 主线个股: 从缓存 corp 概念标签精准筛半导体/AI算力, 按今日涨幅排领涨 ----
    corp_cache = _ROOT / "cache" / "ks_corp_top295.pkl"
    if not corp_cache.exists():
        print("缺 corp 缓存, 先跑 walkforward_lgbm_barra.py"); return 1
    corp = pd.read_pickle(corp_cache)
    KW = ("硅片", "芯片", "半导体", "集成电路", "算力", "光刻", "晶圆",
          "封测", "存储", "GPU", "CPU", "EDA", "光通信", "PCB")
    theme_codes = []
    for c, row in corp.iterrows():
        tags = " ".join(row.get("concepts") or [])
        if any(k in tags for k in KW):
            theme_codes.append(c)
    if not theme_codes:
        print("corp 概念未命中半导体主线"); return 1

    rt = ks.batch_realtime(theme_codes)
    # 按今日涨幅降序取真正的领涨 (顺主线), 取前 12
    ranked = sorted(rt.items(), key=lambda kv: kv[1].get("change_pct", -99), reverse=True)
    picks = [("半导体/算力", c, v.get("name", "")) for c, v in ranked[:12]]
    print(f"\n  半导体/AI算力主线命中 {len(theme_codes)} 只 (Top300池内), 取今日领涨 12 只")
    print(f"\n【主线代表个股 · 技术形态】(共 {len(picks)} 只; 形态=事实, 非预测)")
    print(f"  {'主线':12s} {'代码':7s} {'名称':8s} {'现价':>8s} {'今涨':>6s} "
          f"{'均线':10s} {'RSI':>4s} {'MACD':5s} {'方向(信号数)':12s}")

    for sector, code, _ in picks:
        v = rt.get(code, {})
        k = ks.fetch_kline(code, count=120, adjust="forward")
        if k.empty or len(k) < 60:
            continue
        summ = rq.analyze_technicals(k.rename(columns={}))
        ma = summ.ma_info
        ma_pos = ("多头" if ma.get("all_above") else "空头" if ma.get("all_below")
                  else "站上MA20" if ma.get("above_ma20") else "MA20下")
        nm = v.get("name") or "?"
        pr = v.get("price", float("nan"))
        tc = v.get("change_pct", float("nan"))
        bias = {"strong_bull": "强多", "lean_bull": "偏多", "neutral": "中性",
                "lean_bear": "偏空", "strong_bear": "强空"}.get(summ.directional_bias, "?")
        print(f"  {sector:12s} {code:7s} {nm:8s} {pr:>8.2f} {tc:>+5.2f}% "
              f"{ma_pos:10s} {summ.rsi14:>4.0f} {summ.macd_signal:5s} "
              f"{bias}(多{summ.bullish_signals}/空{summ.bearish_signals})")
        time.sleep(0.05)

    print("\n" + "=" * 66)
    print("读法:")
    print("  · 均线多头+MACD金叉+站上MA20 = 趋势健康; 但追高需看是否已过热(RSI>80)")
    print("  · 方向(信号数)是 6 维技术指标共振度, 不是上涨概率")
    print("  · 资金流 Top 说明'今天钱在哪', 但盘中会变; 尾盘再确认")
    print("⚠️ 技术形态≠预测。A股无公开 alpha, 顺主线也要止损、控仓、不追一字板。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
