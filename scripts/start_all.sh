#!/usr/bin/env bash
# 一键启动 Radar 全链路: 新闻拉取 + 分诊/深挖 daemon (Ctrl+C 停止)
set -euo pipefail
cd "$(dirname "$0")/.."
exec python3 scripts/start_all.py "$@"
