@echo off
chcp 65001 >nul
cd /d C:\Users\Administrator\Desktop\cla\quant-ashare
if /I "%~1"=="am" (
  REM 08:50 早盘: 不在此处刷新候选池 —— 开盘前"当日成交额"几乎全为 0, 排出来的
  REM Top800 是噪音(实测复现过: 中芯国际/宁德时代等全市场成交额前列的票反而掉出去)。
  REM 候选池改由收盘后的 refresh_universe_top300 cron 刷新, 这里直接读那份缓存。
  python scripts\daily_advisor.py --session am --scope top --top 20 >> logs\advisor_am.log 2>&1
) else if /I "%~1"=="pm" (
  REM 14:30 午盘
  python scripts\daily_advisor.py --session pm --scope top --top 20 >> logs\advisor_pm.log 2>&1
) else (
  REM 默认自动判断时段
  python scripts\daily_advisor.py --scope top --top 20 >> logs\advisor.log 2>&1
)
