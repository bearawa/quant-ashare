"""weekly_summary — 每周复盘汇总: 命中率趋势 + 各因子胜率显著性, 推微信.

周五 15:45 跑 (run_weekly.bat). 纯聚合 daily_review 已写好的
output/daily_report/_review_history.json, 不重新拉行情, 不改权重.

内容:
    1. 近一周 (默认 5 个复盘日) 每日命中率 / 平均收益 趋势
    2. 周度汇总: 平均命中率 / 平均收益 / 最好最差日
    3. 各因子本周累计胜率 (driver 命中/出场次数) + 二项 z 值显著性
    4. 微信推送

⚠️ 诚实: driver 里存的是"该因子推的票命中/总数", 不是截面 IC.
   这里的 z 值是"胜率 vs 0.5"的二项近似, 只用于粗筛哪个因子本周更靠谱,
   不能当作严格 IC t 值 (严格 IC 显著性在 daily_review.py 里按 |t|>2 单独算).

用法:
    python scripts/weekly_summary.py            # 汇总近一周 + 推微信
    python scripts/weekly_summary.py --days 5   # 指定复盘日数
    python scripts/weekly_summary.py --dry-run  # 不推送, 只打印
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from notifier.wechat import send as wechat_send

REPORT_DIR = ROOT / "output" / "daily_report"
HISTORY = REPORT_DIR / "_review_history.json"


def _load_history() -> list[dict]:
    try:
        with open(HISTORY, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except FileNotFoundError:
        return []
    except Exception as e:  # noqa: BLE001
        print(f"[weekly] 读 {HISTORY.name} 失败: {e}")
        return []


def _binom_z(hits: int, total: int) -> float:
    """胜率 vs 0.5 的二项 z 值近似 (总数为 0 时返回 0)."""
    if total <= 0:
        return 0.0
    p = hits / total
    se = math.sqrt(0.25 / total)          # 0.5*(1-0.5)/n
    return (p - 0.5) / se if se > 0 else 0.0


def build_summary(days: int) -> tuple[str, dict]:
    """聚合近 `days` 个复盘日, 返回 (markdown, 结构化统计)."""
    hist = _load_history()
    if not hist:
        return "本周无复盘记录 (_review_history.json 为空).", {}

    window = hist[-days:]
    n_days = len(window)
    hits = [d.get("hit", 0.0) for d in window]
    avgs = [d.get("avg", 0.0) for d in window]
    mean_hit = sum(hits) / n_days
    mean_avg = sum(avgs) / n_days
    best = max(window, key=lambda d: d.get("avg", 0.0))
    worst = min(window, key=lambda d: d.get("avg", 0.0))

    # 各因子本周累计 (hits, total)
    factor_agg: dict[str, list[int]] = {}
    for d in window:
        for fac, pair in (d.get("driver") or {}).items():
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                continue
            agg = factor_agg.setdefault(fac, [0, 0])
            agg[0] += int(pair[0])
            agg[1] += int(pair[1])

    factor_rows = []
    for fac, (h, t) in factor_agg.items():
        wr = h / t if t else 0.0
        factor_rows.append((fac, h, t, wr, _binom_z(h, t)))
    factor_rows.sort(key=lambda r: r[4], reverse=True)  # 按 z 降序

    span = f"{window[0].get('date', '?')} ~ {window[-1].get('date', '?')}"
    lines = [
        f"# 每周复盘 · {span}",
        "",
        f"- 复盘日数: **{n_days}**",
        f"- 平均命中率: **{mean_hit:.0%}**",
        f"- 平均当日收益: **{mean_avg:+.2%}**",
        f"- 最好: {best.get('date','?')} ({best.get('avg',0.0):+.2%}) · "
        f"最差: {worst.get('date','?')} ({worst.get('avg',0.0):+.2%})",
        "",
        "## 命中率趋势",
    ]
    for d in window:
        lines.append(
            f"- {d.get('date','?')}: 命中 {d.get('hit',0.0):.0%} · "
            f"收益 {d.get('avg',0.0):+.2%} · n={d.get('n','?')}"
        )

    if factor_rows:
        lines += ["", "## 各因子本周胜率 (z = 胜率 vs 0.5 二项近似)"]
        for fac, h, t, wr, z in factor_rows:
            mark = " ⭐" if abs(z) >= 2 else ""
            lines.append(f"- {fac}: {h}/{t} = {wr:.0%} · z={z:+.2f}{mark}")
        lines += [
            "",
            "> z 仅粗筛, 非严格 IC t 值; 权重调整以 daily_review 的 |IC t|>2 为准.",
        ]

    stats = {
        "span": span, "n_days": n_days,
        "mean_hit": mean_hit, "mean_avg": mean_avg,
        "factors": {r[0]: {"hits": r[1], "total": r[2], "wr": r[3], "z": r[4]}
                    for r in factor_rows},
    }
    return "\n".join(lines), stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=5,
                    help="汇总最近 N 个复盘日 (默认 5, 约一周)")
    ap.add_argument("--dry-run", action="store_true", help="不推送, 只打印")
    args = ap.parse_args()

    md, stats = build_summary(args.days)
    print(md)

    if args.dry_run:
        print("\n[dry-run] 未推送.")
        return 0

    title = (f"每周复盘 命中{stats['mean_hit']:.0%}"
             if stats else "每周复盘 无数据")
    ok = wechat_send(md, title=title)
    print(f"\n[weekly] 微信推送: {'成功' if ok else '失败'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
