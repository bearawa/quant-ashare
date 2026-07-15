"""刷新 output/universe_top300.txt (当日成交额 Top300 大盘池).

只做流动性扫描 + 写缓存, 不跑回测 (区别于 backtest_klineshare.py --refresh-universe
会顺带跑完整回测)。命中当日缓存则秒退, 供 run_advisor.bat am 分支每天调一次。
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def _load_backtest_module():
    spec = importlib.util.spec_from_file_location(
        "backtest_klineshare", ROOT / "scripts" / "backtest_klineshare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="忽略当日缓存, 强制重扫")
    args = ap.parse_args()

    bt = _load_backtest_module()
    ks = bt._load_klineshare()
    ns = argparse.Namespace(codes=None, universe="top300", refresh_universe=args.force)
    codes = bt._build_universe(ks, ns)
    print(f"universe_top300.txt 就绪, {len(codes)} 只")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
