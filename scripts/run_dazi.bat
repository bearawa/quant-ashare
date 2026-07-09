@echo off
REM 大单盯盘常驻启动 — 双击运行, 开盘前开启, 收盘后自动进入等待
REM 首次使用: 先在 .env 填好 SERVERCHAN_SENDKEY=xxxx (sct.ftqq.com 获取)
chcp 65001 >nul
cd /d C:\Users\Administrator\Desktop\cla\quant-ashare
echo ============================================================
echo   大单盯盘 dazi_monitor 启动中... (Ctrl+C 退出)
echo   交易时段自动扫描, 命中大单推送到 Server酱/微信
echo ============================================================
python scripts\dazi_monitor.py --scope both
pause
