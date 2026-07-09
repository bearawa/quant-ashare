"""radar_pull — 新闻快讯定时拉取器 (替代原浏览器插件上报).

定时直连东财快讯 → 归一化 → 写入 cache/memory.db 的 radar 事件流,
供 radar_worker.py 分诊/深挖. 无需插件、无需 FastAPI api_server.

用法:
    python scripts/radar_pull.py                 # 循环, 默认每 30s 拉一次
    python scripts/radar_pull.py --once          # 单次拉取 (给 cron 用)
    python scripts/radar_pull.py --interval 20   # 自定义间隔秒 (别太低防限频)
    python scripts/radar_pull.py --sources eastmoney
"""
from __future__ import annotations

import argparse
import importlib.util
import signal
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from memory.storage import MemoryStore


def _load_news_feed():
    """按文件加载, 绕开 data_adapter.__init__ 的 akshare 依赖 (同 backtest_klineshare)."""
    spec = importlib.util.spec_from_file_location(
        "news_feed", _ROOT / "data_adapter" / "news_feed.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_STOP = False


def _on_signal(signum, frame):  # noqa: ARG001
    global _STOP
    _STOP = True
    print("\n[radar_pull] 收到停止信号, 收尾退出...")


def pull_once(news_feed, store: MemoryStore, sources: list[str]) -> int:
    events = news_feed.fetch_news(sources=tuple(sources))
    inserted = store.add_radar_events(events)
    ts = time.strftime("%H:%M:%S")
    # KPI: 最新快讯距其"发生时刻"多久 — 这是事件驱动里唯一有意义的延迟指标
    newest = max((int(e.get("ts", 0)) for e in events), default=0)
    fresh = f", 最新快讯距今 {int(time.time()) - newest}s" if newest else ""
    print(f"[radar_pull {ts}] 拉到 {len(events)} 条, 新写入 inserted={inserted}{fresh}",
          flush=True)
    return inserted


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="只拉一次后退出")
    ap.add_argument("--interval", type=int, default=30,
                    help="循环间隔秒 (默认 30; 事件驱动提速, 别设太低防限频)")
    ap.add_argument("--sources", default="eastmoney",
                    help="逗号分隔新闻源 (当前仅 eastmoney)")
    args = ap.parse_args()

    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    news_feed = _load_news_feed()
    store = MemoryStore()

    if args.once:
        pull_once(news_feed, store, sources)
        return 0

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    print(f"[radar_pull] 启动, 每 {args.interval}s 拉一次, 源={sources} (Ctrl+C 停止)")
    fails = 0
    while not _STOP:
        try:
            pull_once(news_feed, store, sources)
            fails = 0
            wait = args.interval
        except Exception as e:  # noqa: BLE001
            # 指数退避: 连续失败(多半是限频/429)时拉长间隔, 封顶 10min, 避免封 IP
            fails += 1
            wait = min(args.interval * (2 ** fails), 600)
            print(f"[radar_pull] 本轮失败({fails}): {e} → 退避 {wait}s", flush=True)
        # 可中断的分段 sleep
        for _ in range(wait):
            if _STOP:
                break
            time.sleep(1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
