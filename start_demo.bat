@echo off
rem One-click local demo: API (8000), dashboard (8501), MLflow UI (5000).
rem Close the three windows that open to stop everything.
cd /d "%~dp0"
set PYTHONPATH=.
set MLFLOW_DISABLE_AGENT_HINT=1

if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found. See README "Quick start" to set it up.
  pause
  exit /b 1
)
if not exist "data\warehouse\ipl.duckdb" (
  echo Building the warehouse from Cricsheet (first run only^)...
  .venv\Scripts\python -m ipl_engine.warehouse.ingest || (pause & exit /b 1)
)

start "IPL API  - http://localhost:8000/docs" cmd /k .venv\Scripts\python -m uvicorn ipl_engine.api.main:app --port 8000
start "IPL Dashboard - http://localhost:8501" cmd /k .venv\Scripts\python -m streamlit run dashboard/app.py --server.port 8501 --server.headless true --browser.gatherUsageStats false
start "MLflow UI - http://localhost:5000" cmd /k .venv\Scripts\python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

echo Starting servers...
timeout /t 12 /nobreak >nul
start "" http://localhost:8501
start "" http://localhost:8000/docs
start "" http://localhost:5000
echo.
echo Dashboard : http://localhost:8501
echo API docs  : http://localhost:8000/docs
echo MLflow    : http://localhost:5000
echo Close the three server windows to stop.
