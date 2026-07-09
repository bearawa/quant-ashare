@echo off
chcp 65001 >nul
cd /d C:\Users\Administrator\Desktop\cla\quant-ashare
REM 一键启动 Radar 全链路: 新闻拉取 + 分诊/深挖 daemon (Ctrl+C 停止)
python scripts\start_all.py %*
