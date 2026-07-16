@echo off
chcp 65001 >nul
cd /d C:\Users\Administrator\Desktop\cla\quant-ashare
python scripts\radar_pull.py --once >> logs\radar_pull.log 2>&1
