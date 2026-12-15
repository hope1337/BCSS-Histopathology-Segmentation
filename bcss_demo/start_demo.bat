@echo off
setlocal
cd /d "%~dp0backend"
echo Starting BCSS Segmentation Studio on http://127.0.0.1:8000 ...
echo Models take about 20 seconds to load on first start. Keep this window open during the demo.
start "" cmd /c "timeout /t 3 /nobreak >nul & start http://127.0.0.1:8000"
python -m uvicorn app:app --host 127.0.0.1 --port 8000
