"""track_picks — 盘中实时跟踪 daily_advisor 今日推荐清单的买卖点触发, 聚合推微信.

读最新 daily_advisor 报告的推荐股, 盘中每 interval 拉实时价, 判断状态:
    🟢 进入买入区间   buy_lo ≤ 价 ≤ buy_hi   → 可挂单
    📉 跌破买入下沿   价 < buy_lo             → 更低或转弱, 观望
    ⬆ 涨出买入区间   buy_hi < 价 < target    → 已错过挂单点/持有
    🎯 触及止盈       价 ≥ target
    🛑 触及止损       价 ≤ stop
仅在**状态变化**时推送 (聚合成一条, 防刷屏). 数据源 klineshare 实时 (基础版 150/分足够).

用法:
    python scripts/track_picks.py               # 盘中常驻, 每 2 分钟一轮
    python scripts/track_picks.py --once         # 扫一轮 (任务计划每 N 分钟)
    python scripts/track_picks.py --interval 60  # 自定义间隔秒
    python scripts/track_picks.py --dry-run --force
"""
from __future__ import annotations

import argparse
import json
import sys
import time as _time
from datetime import datetime, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from scripts import backtest_klineshare as bt
from notifier.wechat import send as wechat_send

REPORT_DIR = ROOT / "output" / "daily_report"
STATE = REPORT_DIR / "_track_state.json"


def load_picks() -> tuple[str, list[dict]]:
    reps = sorted(REPORT_DIR.glob("20*.json"))
    if not reps:
        return "", []
    rep = json.loads(reps[-1].read_text(encoding="utf-8"))
    return rep.get("date", ""), rep.get("recommendations", [])


def classify(price: float, p: dict) -> tuple[str, str]:
    if price <= p["stop"]:
        return "stop", "🛑 触及止损"
    if price >= p["target"]:
        return "target", "🎯 触及止盈"
    if p["buy_lo"] <= price <= p["buy_hi"]:
        return "in_buy", "🟢 进入买入区间"
    if price < p["buy_lo"]:
        return "below", "📉 跌破买入下沿"
    return "above", "⬆ 涨出买入区间"


def is_trading_hours() -> bool:
    now = datetime.now().time()
    return (time(9, 30) <= now <= time(11, 30)) or (time(13, 0) <= now <= time(15, 0))


def load_state() -> dict:
    if STATE.exists():
        try:
            return json.loads(STATE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def scan(ks, date: str, recs: list[dict], state: dict, dry_run: bool) -> int:
    codes = [r["code"] for r in recs]
    try:
        quotes = ks.batch_realtime(codes)
    except Exception as e:
        print(f"  ⚠️ 实时行情失败: {e}"); return 0
    changes = []
    for r in recs:
        q = quotes.get(r["code"])
        if not q or not q.get("price"):
            continue
        price = float(q["price"])
        status, label = classify(price, r["plan"])
        key = r["code"]
        if state.get(key) != status:                 # 状态变化才推
            changes.append((r, q, status, label))
            state[key] = status
    if not changes:
        print(f"  [{datetime.now():%H:%M:%S}] 无状态变化 ({len(recs)} 只)")
        return 0

    lines = [f"## 📊 推荐股盯盘 {datetime.now():%H:%M}", f"(基于 {date} 推荐)", ""]
    for r, q, status, label in changes:
        p = r["plan"]
        st_flag = "⚠️ST " if "ST" in (q.get("name", "")) else ""
        lines.append(f"{label} {st_flag}{q.get('name', r['code'])}({r['code']}) "
                     f"¥{q['price']:.2f} ({q.get('change_pct', 0):+.1f}%)")
        if status == "in_buy":
            lines.append(f"   → 可挂单 {p['buy_lo']}~{p['buy_hi']}, 止损{p['stop']} 止盈{p['target']}")
        elif status == "stop":
            lines.append(f"   → 已破止损 {p['stop']}, 按纪律离场")
        elif status == "target":
            lines.append(f"   → 到止盈 {p['target']}, 考虑减仓锁利")
    md = "\n".join(lines)
    print("\n" + md)
    if not dry_run:
        ok = wechat_send(md, title=f"推荐股盯盘 {len(changes)}只异动")
        print(f"  {'✓ 微信已推' if ok else '✗ 推送失败'}")
    return len(changes)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--interval", type=int, default=120, help="轮询间隔秒")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--force", action="store_true", help="忽略交易时段")
    args = ap.parse_args()

    date, recs = load_picks()
    if not recs:
        print("  无推荐报告, 先跑 daily_advisor"); return 0
    print("=" * 56)
    print(f"  推荐股盯盘 track_picks | {date} 的 {len(recs)} 只")
    print("=" * 56)
    ks = bt._load_klineshare()
    if not ks.health():
        print("✗ klineshare 不可用"); return 1
    state = load_state()

    if args.once:
        if not is_trading_hours() and not args.force:
            print(f"  非交易时段 {datetime.now():%H:%M}, --force 可强跑"); return 0
        scan(ks, date, recs, state, args.dry_run)
        STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0

    print(f"  常驻盯盘, 每 {args.interval}s 一轮 (Ctrl+C 退出)")
    try:
        while True:
            if datetime.now().time() > time(15, 5) and not args.force:
                print("  收盘, 盯盘退出"); break            # 配合任务计划: 每日开盘启动, 收盘自退
            if not is_trading_hours() and not args.force:
                print(f"  ⏸ 非交易时段 {datetime.now():%H:%M}"); _time.sleep(60); continue
            scan(ks, date, recs, state, args.dry_run)
            STATE.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
            _time.sleep(args.interval)
    except KeyboardInterrupt:
        print("\n  已停止")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
