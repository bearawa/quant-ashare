@echo off
chcp 65001 >nul
cd /d C:\Users\Administrator\Desktop\cla\quant-ashare
REM Friday 15:45 weekly summary: hit-rate trend + factor IC t-values, push to WeChat.
python scripts\weekly_summary.py >> logs\weekly.log 2>&1
