@echo off
chcp 65001 >nul
cd /d C:\Users\Administrator\Desktop\cla\quant-ashare
if /I "%~1"=="am" (
  REM 08:50 早盘: 先刷新当日 Top300 大盘池缓存 (命中当日缓存则秒退), 再出报告
  python scripts\refresh_universe_top300.py >> logs\advisor_am.log 2>&1
  python scripts\daily_advisor.py --session am --scope both --top 20 >> logs\advisor_am.log 2>&1
) else if /I "%~1"=="pm" (
  REM 14:30 午盘
  python scripts\daily_advisor.py --session pm --scope both --top 20 >> logs\advisor_pm.log 2>&1
) else (
  REM 默认自动判断时段
  python scripts\daily_advisor.py --scope both --top 20 >> logs\advisor.log 2>&1
)
