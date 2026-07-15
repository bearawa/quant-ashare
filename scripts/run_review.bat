@echo off
chcp 65001 >nul
cd /d C:\Users\Administrator\Desktop\cla\quant-ashare
REM 次日收盘后复盘: 上午/午盘两份分别算命中率 + 自适应调权
python scripts\daily_review.py >> logs\review.log 2>&1
