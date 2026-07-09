@echo off
chcp 65001 >nul
cd /d C:\Users\Administrator\Desktop\cla\quant-ashare
REM Daily post-close: watchlist top20, industry-neutral + microcap filter, push to WeChat
python scripts\daily_advisor.py --scope watch --top 20 >> logs\advisor.log 2>&1
