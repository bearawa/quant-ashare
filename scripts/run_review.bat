@echo off
chcp 65001 >nul
cd /d C:\Users\Administrator\Desktop\cla\quant-ashare
REM Daily 15:30 post-close: review hit-rate + adaptive reweight, push to WeChat
python scripts\daily_review.py >> logs\review.log 2>&1
