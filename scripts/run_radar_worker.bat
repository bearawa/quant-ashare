@echo off
chcp 65001 >nul
cd /d C:\Users\Administrator\Desktop\cla\quant-ashare
python scripts\radar_worker.py --once >> logs\radar_worker.log 2>&1
