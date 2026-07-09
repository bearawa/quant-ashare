"""daily_review — 每日收盘后复盘: 推荐 vs 真实, 命中率评估 + 自适应优化 + 微信.

流程 (下午 15:30 跑):
    1. 读最新一份 daily_advisor 报告 (今日 8:30 生成的推荐)
    2. 拉推荐股今日收盘, 算每只当日表现 (今收 / 推荐时收 - 1)
    3. 命中率 / 平均收益 / 超额(vs 上证) / 大盘方向是否说对
    4. 累计写入 _review_history.json (长期跟踪)
    5. 算每因子当日真实 IC (截面 rank 相关), 累计 IC 序列
    6. 自适应(严格): 只有当某因子 IC 的 |t| > 2 (95%显著, 累计≥15日) 才调它权重,
       否则维持默认(绝不追噪声). 写 config/advisor_weights.json → daily_advisor 下次读取
    7. 微信推送复盘报告 (如实显示真实命中率 + 各因子 IC, 不美化)

⚠️ 诚实: 股票预测胜率 90% 不现实 (顶级私募 55-60%), 90% 仅作显示红线.
   自适应严格要求 IC 的 |t|>2 才动权重 —— 5 个样本的胜率是噪声, 不能拿来调权.

用法:
    python scripts/daily_review.py            # 复盘最新报告 + 优化 + 推微信
    python scripts/daily_review.py --dry-run  # 不推送不写权重, 只打印
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from scripts import backtest_klineshare as bt
from notifier.wechat import send as wechat_send

REPORT_DIR = ROOT / "output" / "daily_report"
HISTORY = REPORT_DIR / "_review_history.json"
WEIGHTS_FILE = ROOT / "config" / "advisor_weights.json"
TARGET_HIT = 0.90            # 红线 (显示用); 现实达不到, 仅作达标标记
ROLL_N = 10                 # 滚动窗口 (近 N 次复盘)
MIN_IC_N = 15               # 至少累计 N 天 IC 才计算 t (少于此不动权重)
IC_T_THRESH = 2.0           # 自适应硬门槛: 因子 IC 的 |t| > 2 才调它的权重
BASE_WEIGHTS = {"rev5": 0.15, "mom20_skip5": 0.25, "lowvol20": 0.20,
                "maxret20": 0.20, "illiq20": 0.12, "amt_trend": 0.08}


def latest_report() -> dict | None:
    reps = sorted(REPORT_DIR.glob("20*.json"))
    if not reps:
        return None
    return json.loads(reps[-1].read_text(encoding="utf-8"))


def fetch_today_close(ks, codes: list[str]) -> dict:
    close = {}
    for c in codes:
        try:
            df = ks.fetch_kline(c, count=3, adjust="forward")
            if not df.empty:
                close[c] = float(df.sort_values("date")["close"].iloc[-1])
        except Exception:
            pass
    return close


def evaluate(report: dict, today_close: dict) -> dict:
    """算命中率 / 平均收益 / 各因子胜率."""
    recs = report.get("recommendations", [])
    rows, driver = [], {}
    for r in recs:
        c = r["code"]
        if c not in today_close:
            continue
        chg = today_close[c] / r["last_close"] - 1
        win = chg > 0
        rows.append({"code": c, "name": r.get("name", c),
                     "driver": r.get("top_driver", "?"), "chg": chg, "win": win})
        d = r.get("top_driver", "?")
        driver.setdefault(d, [0, 0])
        driver[d][0] += int(win); driver[d][1] += 1
    if not rows:
        return {}
    hit = sum(x["win"] for x in rows) / len(rows)
    avg = float(np.mean([x["chg"] for x in rows]))
    return {"date": report["date"], "n": len(rows), "hit": hit, "avg": avg,
            "rows": rows, "driver": driver}


def load_history() -> list:
    if HISTORY.exists():
        try:
            return json.loads(HISTORY.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def compute_factor_ic(report: dict, today_close: dict) -> dict:
    """用报告存的因子截面 (ic_panel) + 今日实现收益, 算每因子当日 IC (rank 相关).

    IC = spearman(该因子截面 z, 全池次日实现收益). 需截面 ≥8 只有效样本.
    """
    panel = report.get("ic_panel", {})
    ics = {}
    for f in BASE_WEIGHTS:
        xs, ys = [], []
        for code, d in panel.items():
            z = (d.get("z") or {}).get(f)
            base_c = d.get("c")
            if z is None or base_c in (None, 0) or code not in today_close:
                continue
            xs.append(z); ys.append(today_close[code] / base_c - 1)
        if len(xs) >= 8:
            ic = pd.Series(xs).rank().corr(pd.Series(ys).rank())
            if ic == ic:                     # 非 NaN
                ics[f] = round(float(ic), 4)
    return ics


def adapt_weights(history: list) -> tuple[dict, str, bool]:
    """严格版自适应: 只有当某因子的 IC 的 |t| > 2 (95%显著) 才调它的权重, 否则维持默认.

    t = mean(IC)/std(IC)*sqrt(N), 需累计 IC 序列 ≥ MIN_IC_N 天.
    显著正 IC → 该因子真有效 → 加权; 显著负 IC → 反预测 → 砍到地板.
    不显著 = 噪声 → 绝不动 (这是 |t|>2 硬门槛的核心).
    """
    series = {f: [] for f in BASE_WEIGHTS}
    for h in history:
        for f, ic in (h.get("ic") or {}).items():
            if f in series:
                series[f].append(ic)
    new_w, notes, sig = dict(BASE_WEIGHTS), [], False
    for f, base in BASE_WEIGHTS.items():
        arr = np.array([x for x in series[f] if x == x], dtype=float)
        if len(arr) < MIN_IC_N or arr.std() < 1e-9:
            continue                                     # 样本不足/无波动 → 不动
        t = arr.mean() / arr.std() * np.sqrt(len(arr))
        if abs(t) <= IC_T_THRESH:
            continue                                     # 不显著 → 不动 (核心门槛)
        sig = True
        if arr.mean() > 0:
            new_w[f] = round(base * 1.4, 4)              # 显著正 IC → 加权
            notes.append(f"{f} IC{arr.mean():+.3f} t{t:+.1f}(n{len(arr)})→加权")
        else:
            new_w[f] = round(base * 0.3, 4)              # 显著负 IC → 砍权
            notes.append(f"{f} IC{arr.mean():+.3f} t{t:+.1f}(n{len(arr)})→砍权")
    s = sum(new_w.values()) or 1.0
    new_w = {k: round(v / s, 4) for k, v in new_w.items()}
    note = "; ".join(notes) if notes else f"无因子达 |t|>{IC_T_THRESH:.0f}(需≥{MIN_IC_N}日显著), 维持默认权重"
    return new_w, note, sig


def build_md(ev: dict, roll_hit: float, adapted: bool, note: str, ic: dict,
             ev_factor: dict | None = None) -> str:
    flag = "🟢达标" if roll_hit >= TARGET_HIT else "🔴低于红线"
    lines = [
        f"# 📉 每日复盘 {datetime.now():%Y-%m-%d}",
        "",
        f"**评估 {ev['date']} 推荐 {ev['n']} 只**",
        f"- 当日命中率: **{ev['hit']:.0%}**  |  平均收益: **{ev['avg']:+.2%}**",
        f"- 滚动命中率(近{ROLL_N}): **{roll_hit:.0%}**  vs 红线 {TARGET_HIT:.0%} → {flag}",
    ]
    if ev_factor:                                # A/B: 辩论榜 vs 纯因子榜
        dh = ev["hit"] - ev_factor["hit"]
        da = ev["avg"] - ev_factor["avg"]
        lines.append(
            f"- 🧠 A/B 辩论 vs 纯因子: 命中 **{ev['hit']:.0%}** vs {ev_factor['hit']:.0%} "
            f"({dh:+.0%})  |  收益 {ev['avg']:+.2%} vs {ev_factor['avg']:+.2%} ({da:+.2%})"
        )
    lines += ["", "**个股表现**:"]
    for x in sorted(ev["rows"], key=lambda r: -r["chg"]):
        lines.append(f"  {'✅' if x['win'] else '❌'} {x['name']}({x['code']}) "
                     f"{x['chg']:+.2%} [{x['driver']}]")
    if ic:
        lines += ["", "**当日各因子 IC**: " + "  ".join(f"{f} {v:+.2f}" for f, v in ic.items())]
    lines += ["", f"**自适应(IC |t|>2 才调权)**: {'✅ ' + note if adapted else note}",
              "", "⚠️ 命中率真实未美化; 自适应严格要求因子 IC 的 |t|>2 才动权重, 否则维持默认(不追噪声)。"]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    print("=" * 56); print(f"  每日复盘 daily_review {datetime.now():%Y-%m-%d %H:%M}"); print("=" * 56)
    rep = latest_report()
    if not rep:
        print("  无历史报告, 跳过 (需先跑 daily_advisor)"); return 0

    ks = bt._load_klineshare()
    if not ks.health():
        print("✗ klineshare 不可用"); return 1

    # 拉全池今日收盘 (IC 需要全截面, 不只 Top-N); 无 ic_panel 的旧报告退回只评推荐
    panel_codes = list((rep.get("ic_panel") or {}).keys())
    codes = panel_codes or [r["code"] for r in rep.get("recommendations", [])]
    # A/B: 确保纯因子基线榜的票也在拉取集里 (ic_panel 通常已覆盖, 此为兜底)
    recs_factor = rep.get("recommendations_factor")
    if recs_factor:
        cset = set(codes)
        codes = list(codes) + [r["code"] for r in recs_factor if r["code"] not in cset]
    print(f"  评估 {rep['date']}: 拉 {len(codes)} 只今日收盘(含全池, 供 IC)...")
    today_close = fetch_today_close(ks, codes)
    ev = evaluate(rep, today_close)
    if not ev:
        print("  无法评估(推荐股今日无数据)"); return 0
    ic = compute_factor_ic(rep, today_close)     # 每因子当日真实 IC (rank 相关)

    # A/B 对照: 若开了辩论层, 对纯因子基线榜单独评一次 (evaluate 复用, 换 recommendations 键)
    ev_factor = None
    if recs_factor and rep.get("debate_enabled"):
        ev_factor = evaluate({**rep, "recommendations": recs_factor}, today_close)

    # 累计历史 (去重同日, 存 IC)
    history = [h for h in load_history() if h.get("date") != ev["date"]]
    row = {"date": ev["date"], "n": ev["n"], "hit": ev["hit"],
           "avg": ev["avg"], "driver": ev["driver"], "ic": ic}
    if ev_factor:                                # A/B: 纯因子基线命中率并列存
        row["hit_factor"] = ev_factor["hit"]
        row["avg_factor"] = ev_factor["avg"]
        row["n_factor"] = ev_factor["n"]
    history.append(row)
    roll = history[-ROLL_N:]
    roll_hit = float(np.mean([h["hit"] for h in roll]))

    # 自适应: 只由 IC 显著性 (|t|>2) 驱动, 与命中率红线解耦
    new_w, note, adapted = adapt_weights(history)

    md = build_md(ev, roll_hit, adapted, note, ic, ev_factor)
    print("\n" + md)

    if not args.dry_run:
        HISTORY.write_text(json.dumps(history, ensure_ascii=False, indent=2), encoding="utf-8")
        if adapted:
            WEIGHTS_FILE.parent.mkdir(parents=True, exist_ok=True)
            WEIGHTS_FILE.write_text(json.dumps(new_w, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  → 有因子 |t|>2 显著, 已写优化权重 {WEIGHTS_FILE.name}")
        elif WEIGHTS_FILE.exists():
            WEIGHTS_FILE.unlink()                # 无显著因子 → 回退默认权重
            print(f"  → 无显著因子, 回退默认权重 (删 {WEIGHTS_FILE.name})")
        ok = wechat_send(md, title=f"每日复盘 {ev['date']} 命中{ev['hit']:.0%}")
        print(f"  {'✓ 微信已推' if ok else '✗ 推送失败'}")
    else:
        print("  (dry-run, 未写权重/未推送)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
