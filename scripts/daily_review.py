"""daily_review - post-close review and hit-rate tracking.

This version is intentionally resilient:
1. It reviews the earliest report that is still missing from history.
2. It evaluates using the first trading day's close after report date.
3. It can be re-run later to backfill missed days instead of depending on a
   single 15:20 task succeeding.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from data_adapter import em_direct
from notifier.wechat import send as wechat_send

REPORT_DIR = ROOT / "output" / "daily_report"
HISTORY = REPORT_DIR / "_review_history.json"
WEIGHTS_FILE = ROOT / "config" / "advisor_weights.json"

TARGET_HIT = 0.90
ROLL_N = 10
MIN_IC_N = 15
IC_T_THRESH = 2.0
BASE_WEIGHTS = {
    "rev5": 0.15,
    "mom20_skip5": 0.25,
    "lowvol20": 0.20,
    "maxret20": 0.20,
    "illiq20": 0.12,
    "amt_trend": 0.08,
}


def all_reports() -> list[dict]:
    reports = []
    for path in sorted(REPORT_DIR.glob("20*.json")):
        try:
            reports.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
    return reports


def load_history() -> list[dict]:
    if not HISTORY.exists():
        return []
    try:
        data = json.loads(HISTORY.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def next_pending_report(history: list[dict]) -> dict | None:
    """Pick the earliest report that is not yet in review history."""
    done = {str(h.get("date")) for h in history}
    for rep in all_reports():
        if str(rep.get("date")) not in done:
            return rep
    return None


def _eval_window(report_date: str, lookahead_days: int = 7) -> tuple[str, str]:
    base = datetime.strptime(report_date, "%Y-%m-%d").date()
    end = base + timedelta(days=lookahead_days)
    return base.strftime("%Y%m%d"), end.strftime("%Y%m%d")


def fetch_next_close(codes: list[str], report_date: str) -> tuple[dict[str, float], str | None]:
    """Fetch the first trading-day close after report_date for each code."""
    start, end = _eval_window(report_date)
    df = em_direct.bulk_fetch_daily(
        codes,
        start=start,
        end=end,
        progress=False,
        use_sina_fallback=True,
    )
    if df is None or df.empty:
        return {}, None

    df = df.copy()
    df["code"] = df["code"].astype(str).str.zfill(6)
    df["date"] = pd.to_datetime(df["date"])
    base_dt = pd.Timestamp(report_date)
    df = df[df["date"] > base_dt].sort_values(["code", "date"])
    if df.empty:
        return {}, None

    first = df.groupby("code", as_index=False).first()
    eval_date = first["date"].min().strftime("%Y-%m-%d")
    close_map = {
        str(row["code"]).zfill(6): float(row["close"])
        for _, row in first.iterrows()
        if pd.notna(row.get("close"))
    }
    return close_map, eval_date


def evaluate(report: dict, close_map: dict[str, float]) -> dict:
    recs = report.get("recommendations", [])
    rows = []
    driver = {}
    for rec in recs:
        code = str(rec["code"]).zfill(6)
        if code not in close_map:
            continue
        base_close = float(rec["last_close"])
        next_close = float(close_map[code])
        chg = next_close / base_close - 1
        win = chg > 0
        rows.append(
            {
                "code": code,
                "name": rec.get("name", code),
                "driver": rec.get("top_driver", "?"),
                "chg": chg,
                "win": win,
            }
        )
        key = rec.get("top_driver", "?")
        driver.setdefault(key, [0, 0])
        driver[key][0] += int(win)
        driver[key][1] += 1

    if not rows:
        return {}

    hit = sum(row["win"] for row in rows) / len(rows)
    avg = float(np.mean([row["chg"] for row in rows]))
    return {
        "date": report["date"],
        "n": len(rows),
        "hit": hit,
        "avg": avg,
        "rows": rows,
        "driver": driver,
    }


def compute_factor_ic(report: dict, close_map: dict[str, float]) -> dict:
    panel = report.get("ic_panel", {})
    out = {}
    for factor in BASE_WEIGHTS:
        xs, ys = [], []
        for code, item in panel.items():
            code = str(code).zfill(6)
            z = (item.get("z") or {}).get(factor)
            base_close = item.get("c")
            if z is None or base_close in (None, 0) or code not in close_map:
                continue
            xs.append(z)
            ys.append(close_map[code] / base_close - 1)
        if len(xs) >= 8:
            ic = pd.Series(xs).rank().corr(pd.Series(ys).rank())
            if pd.notna(ic):
                out[factor] = round(float(ic), 4)
    return out


def adapt_weights(history: list[dict]) -> tuple[dict, str, bool]:
    series = {factor: [] for factor in BASE_WEIGHTS}
    for item in history:
        for factor, ic in (item.get("ic") or {}).items():
            if factor in series:
                series[factor].append(ic)

    new_weights = dict(BASE_WEIGHTS)
    notes = []
    changed = False
    for factor, base in BASE_WEIGHTS.items():
        arr = np.array([x for x in series[factor] if x == x], dtype=float)
        if len(arr) < MIN_IC_N or arr.std() < 1e-9:
            continue
        t_value = arr.mean() / arr.std() * np.sqrt(len(arr))
        if abs(t_value) <= IC_T_THRESH:
            continue
        changed = True
        if arr.mean() > 0:
            new_weights[factor] = round(base * 1.4, 4)
            notes.append(f"{factor} IC{arr.mean():+.3f} t{t_value:+.1f}(n{len(arr)}) -> up")
        else:
            new_weights[factor] = round(base * 0.3, 4)
            notes.append(f"{factor} IC{arr.mean():+.3f} t{t_value:+.1f}(n{len(arr)}) -> down")

    total = sum(new_weights.values()) or 1.0
    new_weights = {k: round(v / total, 4) for k, v in new_weights.items()}
    if notes:
        note = "; ".join(notes)
    else:
        note = f"no factor passed |t|>{IC_T_THRESH:.0f} with n>={MIN_IC_N}, keep default weights"
    return new_weights, note, changed


def build_md(
    ev: dict,
    roll_hit: float,
    adapted: bool,
    note: str,
    ic: dict,
    ev_factor: dict | None = None,
) -> str:
    flag = "达标" if roll_hit >= TARGET_HIT else "低于红线"
    lines = [
        f"# 每日复盘 {datetime.now():%Y-%m-%d}",
        "",
        f"评估报告日: **{ev['date']}**",
        f"闭环观察日: **{ev.get('eval_date', '未知')}**",
        f"- 命中率: **{ev['hit']:.0%}**",
        f"- 平均收益: **{ev['avg']:+.2%}**",
        f"- 滚动命中率(近{ROLL_N}): **{roll_hit:.0%}** vs 红线 {TARGET_HIT:.0%} -> {flag}",
    ]
    if ev_factor:
        lines.append(
            f"- A/B 辩论 vs 纯因子: **{ev['hit']:.0%}** vs **{ev_factor['hit']:.0%}**"
            f" | 收益 {ev['avg']:+.2%} vs {ev_factor['avg']:+.2%}"
        )
    lines += ["", "个股表现:"]
    for row in sorted(ev["rows"], key=lambda item: -item["chg"]):
        mark = "OK" if row["win"] else "NO"
        lines.append(
            f"- {mark} {row['name']}({row['code']}) {row['chg']:+.2%} [{row['driver']}]"
        )
    if ic:
        lines += ["", "当日因子 IC: " + "  ".join(f"{k} {v:+.2f}" for k, v in ic.items())]
    lines += [
        "",
        f"自适应调权: {'已调整 - ' + note if adapted else note}",
        "",
        "说明: 命中率是真实统计，权重只在 IC 显著时调整，不追噪声。",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    print("=" * 56)
    print(f"  daily_review {datetime.now():%Y-%m-%d %H:%M}")
    print("=" * 56)

    history = load_history()
    rep = next_pending_report(history)
    if not rep:
        print("  no pending report, skip")
        return 0

    panel_codes = list((rep.get("ic_panel") or {}).keys())
    codes = panel_codes or [r["code"] for r in rep.get("recommendations", [])]
    recs_factor = rep.get("recommendations_factor") or []
    if recs_factor:
        seen = set(codes)
        codes = list(codes) + [r["code"] for r in recs_factor if r["code"] not in seen]

    print(f"  evaluate report {rep['date']} with {len(codes)} codes...")
    close_map, eval_date = fetch_next_close(codes, rep["date"])
    if not close_map:
        print("  next trading-day close not available yet, or data source failed")
        return 0

    ev = evaluate(rep, close_map)
    if not ev:
        print("  report cannot be evaluated with current data")
        return 0
    ev["eval_date"] = eval_date
    ic = compute_factor_ic(rep, close_map)

    ev_factor = None
    if recs_factor and rep.get("debate_enabled"):
        ev_factor = evaluate({**rep, "recommendations": recs_factor}, close_map)

    history = [item for item in history if item.get("date") != ev["date"]]
    row = {
        "date": ev["date"],
        "eval_date": eval_date,
        "n": ev["n"],
        "hit": ev["hit"],
        "avg": ev["avg"],
        "driver": ev["driver"],
        "ic": ic,
    }
    if ev_factor:
        row["hit_factor"] = ev_factor["hit"]
        row["avg_factor"] = ev_factor["avg"]
        row["n_factor"] = ev_factor["n"]
    history.append(row)
    history = sorted(history, key=lambda item: str(item.get("date", "")))

    roll = history[-ROLL_N:]
    roll_hit = float(np.mean([item["hit"] for item in roll])) if roll else 0.0
    new_weights, note, adapted = adapt_weights(history)

    md = build_md(ev, roll_hit, adapted, note, ic, ev_factor)
    print("\n" + md)

    if args.dry_run:
        print("  dry-run, skip write/send")
        return 0

    HISTORY.write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if adapted:
        WEIGHTS_FILE.parent.mkdir(parents=True, exist_ok=True)
        WEIGHTS_FILE.write_text(
            json.dumps(new_weights, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"  wrote optimized weights -> {WEIGHTS_FILE.name}")
    elif WEIGHTS_FILE.exists():
        WEIGHTS_FILE.unlink()
        print(f"  removed {WEIGHTS_FILE.name}, fallback to default weights")

    ok = wechat_send(md, title=f"每日复盘 {ev['date']} 命中{ev['hit']:.0%}")
    print("  wechat pushed" if ok else "  wechat push failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
