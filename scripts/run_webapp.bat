@echo off
chcp 65001 >nul
cd /d C:\Users\Administrator\Desktop\cla\quant-ashare
REM Launch quant webapp - open http://localhost:8501 in browser
streamlit run webapp\app.py --server.port 8501
