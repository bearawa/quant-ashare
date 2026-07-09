@echo off
chcp 65001 >nul
cd /d C:\Users\Administrator\Desktop\cla\quant-ashare
REM Intraday tracker: watch today's picks, push buy/stop/target triggers to WeChat.
REM Started 09:25 by scheduled task; auto-exits after 15:05.
python scripts\track_picks.py --interval 120 >> logs\track.log 2>&1