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
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from data_adapter import em_direct
from data_adapter import klineshare as ks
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
SESSION_LABELS = {"am": "早盘", "pm": "午盘", "legacy": "单次版"}
SESSION_ORDER = {"am": 0, "pm": 1, "legacy": 2}


def _report_session(report: dict) -> str:
    s = str(report.get("session") or "").strip().lower()
    return s if s in {"am", "pm"} else "legacy"


def _report_key(report: dict) -> str:
    date = str(report.get("date", ""))
    session = _report_session(report)
    return f"{date}_{session}" if session != "legacy" else date


def _report_label(report: dict) -> str:
    date = str(report.get("date", ""))
    session = _report_session(report)
    if session == "legacy":
        return date
    return f"{date} {SESSION_LABELS[session]}"


def _history_key(item: dict) -> str:
    if item.get("report_key"):
        return str(item["report_key"])
    return _report_key(item)


def _history_sort_key(item: dict) -> tuple[str, int, str]:
    date = str(item.get("date", ""))
    session = str(item.get("session") or "").strip().lower()
    if session not in SESSION_ORDER:
        session = "legacy"
    return date, SESSION_ORDER.get(session, 99), _history_key(item)


def all_reports() -> list[dict]:
    reports = []
    for path in sorted(REPORT_DIR.glob("20*.json")):
        try:
            rep = json.loads(path.read_text(encoding="utf-8"))
            rep.setdefault("report_key", _report_key(rep))
            reports.append(rep)
        except Exception:
            continue
    return sorted(reports, key=_history_sort_key)


def load_history() -> list[dict]:
    if not HISTORY.exists():
        return []
    try:
        data = json.loads(HISTORY.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            return []
        for item in data:
            if isinstance(item, dict):
                item.setdefault("report_key", _history_key(item))
        return sorted(data, key=_history_sort_key)
    except Exception:
        return []


def next_pending_report(history: list[dict]) -> dict | None:
    """Pick the earliest report that is not yet in review history."""
    done = {_history_key(h) for h in history}
    for rep in all_reports():
        if _report_key(rep) not in done:
            return rep
    return None


def _eval_window(report_date: str, lookahead_days: int = 7) -> tuple[str, str]:
    base = datetime.strptime(report_date, "%Y-%m-%d").date()
    end = base + timedelta(days=lookahead_days)
    return base.strftime("%Y%m%d"), end.strftime("%Y%m%d")


def _next_close_one(code: str, start: str, end: str, base_dt: pd.Timestamp):
    """单只股 report_date 之后第一个交易日收盘. klineshare 为主, 东财兜底."""
    code = str(code).zfill(6)
    df = None
    try:
        df = ks.fetch_daily(code, start=start, end=end)
    except Exception:
        df = None
    if df is None or df.empty:
        df = em_direct.fetch_daily(code, start, end)
    if df is None or df.empty:
        return code, None
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["date"] > base_dt].sort_values("date")
    if df.empty:
        return code, None
    row = df.iloc[0]
    if pd.isna(row.get("close")):
        return code, None
    return code, (row["date"], float(row["close"]))


def fetch_next_close(codes: list[str], report_date: str) -> tuple[dict[str, float], str | None]:
    """Fetch the first trading-day close after report_date for each code."""
    start, end = _eval_window(report_date)
    base_dt = pd.Timestamp(report_date)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(
            lambda c: _next_close_one(c, start, end, base_dt), codes))

    close_map: dict[str, float] = {}
    eval_dates = []
    for code, val in results:
        if val is None:
            continue
        dt, close = val
        close_map[code] = close
        eval_dates.append(dt)

    if not close_map:
        return {}, None
    eval_date = min(eval_dates).strftime("%Y-%m-%d")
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
        "session": _report_session(report),
        "report_key": _report_key(report),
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
    session_label = SESSION_LABELS.get(ev.get("session", "legacy"), ev.get("session", ""))
    report_label = f"{ev['date']} {session_label}".strip()
    lines = [
        f"# 每日复盘 {datetime.now():%Y-%m-%d}",
        "",
        f"评估报告: **{report_label}**",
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
    processed = 0
    while True:
        rep = next_pending_report(history)
        if not rep:
            if processed == 0:
                print("  no pending report, skip")
            break

        panel_codes = list((rep.get("ic_panel") or {}).keys())
        codes = panel_codes or [r["code"] for r in rep.get("recommendations", [])]
        recs_factor = rep.get("recommendations_factor") or []
        if recs_factor:
            seen = set(codes)
            codes = list(codes) + [r["code"] for r in recs_factor if r["code"] not in seen]

        print(f"  evaluate report {_report_label(rep)} with {len(codes)} codes...")
        close_map, eval_date = fetch_next_close(codes, rep["date"])
        if not close_map:
            print("  next trading-day close not available yet, or data source failed")
            break

        ev = evaluate(rep, close_map)
        if not ev:
            print("  report cannot be evaluated with current data")
            break
        ev["eval_date"] = eval_date
        ic = compute_factor_ic(rep, close_map)

        ev_factor = None
        if recs_factor and rep.get("debate_enabled"):
            ev_factor = evaluate({**rep, "recommendations": recs_factor}, close_map)

        report_key = _report_key(rep)
        history = [item for item in history if _history_key(item) != report_key]
        row = {
            "date": ev["date"],
            "session": ev.get("session", _report_session(rep)),
            "report_key": report_key,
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
        history = sorted(history, key=_history_sort_key)

        roll = history[-ROLL_N:]
        roll_hit = float(np.mean([item["hit"] for item in roll])) if roll else 0.0
        new_weights, note, adapted = adapt_weights(history)

        md = build_md(ev, roll_hit, adapted, note, ic, ev_factor)
        print("\n" + md)

        if args.dry_run:
            processed += 1
            continue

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

        session_label = SESSION_LABELS.get(ev.get("session", "legacy"), ev.get("session", ""))
        ok = wechat_send(md, title=f"每日复盘 {ev['date']} {session_label} 命中{ev['hit']:.0%}")
        print("  wechat pushed" if ok else "  wechat push failed")
        processed += 1

    return 0 if processed or args.dry_run else 0


if __name__ == "__main__":
    raise SystemExit(main())
