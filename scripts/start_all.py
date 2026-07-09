"""start_all — 一键启动 Radar 事件全链路 (新闻拉取 + 分诊/深挖 daemon).

拉起两个常驻进程, 输出带 [pull]/[worker] 前缀汇到同一个控制台:
    1. scripts/radar_pull.py    定时抓东财快讯 → memory.db
    2. scripts/radar_worker.py  消费 memory.db → Haiku 分诊 + Opus 深挖

无需浏览器插件、无需 FastAPI. Ctrl+C 一并优雅退出.

用法:
    python scripts/start_all.py
    python scripts/start_all.py --pull-interval 60 --worker-interval 30
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import threading
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _pump(proc: subprocess.Popen, tag: str) -> None:
    """把子进程输出逐行打前缀转发到主控制台."""
    assert proc.stdout is not None
    for line in proc.stdout:
        print(f"[{tag}] {line.rstrip()}", flush=True)


def _spawn(argv: list[str], tag: str) -> subprocess.Popen:
    proc = subprocess.Popen(
        [sys.executable, "-u", *argv],
        cwd=str(_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        encoding="utf-8",
        errors="replace",
    )
    threading.Thread(target=_pump, args=(proc, tag), daemon=True).start()
    return proc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull-interval", type=int, default=120,
                    help="新闻拉取间隔秒 (默认 120)")
    ap.add_argument("--worker-interval", type=int, default=30,
                    help="worker 轮询间隔秒 (默认 30)")
    args = ap.parse_args()

    print("=" * 56)
    print("  Radar 全链路一键启动  (Ctrl+C 停止)")
    print(f"  · 新闻拉取 radar_pull   每 {args.pull_interval}s")
    print(f"  · 分诊/深挖 radar_worker 每 {args.worker_interval}s")
    print("=" * 56, flush=True)

    procs: list[tuple[str, subprocess.Popen]] = []
    procs.append(("pull", _spawn(
        ["scripts/radar_pull.py", "--interval", str(args.pull_interval)], "pull")))
    procs.append(("worker", _spawn(
        ["scripts/radar_worker.py", "--interval", str(args.worker_interval)], "worker")))

    try:
        # 任一子进程退出即整体收尾
        while True:
            for tag, p in procs:
                rc = p.poll()
                if rc is not None:
                    print(f"[start_all] 子进程 {tag} 退出 (rc={rc}), 收尾其余进程")
                    raise KeyboardInterrupt
            for _, p in procs:
                try:
                    p.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    pass
    except KeyboardInterrupt:
        print("\n[start_all] 停止中...")
    finally:
        for tag, p in procs:
            if p.poll() is None:
                p.terminate()
        for tag, p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
        print("[start_all] 已全部退出.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
