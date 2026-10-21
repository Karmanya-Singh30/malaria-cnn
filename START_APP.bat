@echo off
rem Double-click to start the malaria demo app in your browser (local only).
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set "PY=.venv\Scripts\python.exe") else (set "PY=python")
if not exist "models\malaria_cnn.keras" (
  echo models\malaria_cnn.keras not found. Train first: powershell -ExecutionPolicy Bypass -File .\RUN_ME.ps1
  pause
  exit /b 1
)
"%PY%" -c "import streamlit, tensorflow" 2>nul || (
  echo Python packages missing. Run: powershell -ExecutionPolicy Bypass -File .\RUN_ME.ps1   or   pip install -r requirements.txt
  pause
  exit /b 1
)
echo Starting the app at http://localhost:8501  (close this window to stop it)
"%PY%" -m streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
pause
