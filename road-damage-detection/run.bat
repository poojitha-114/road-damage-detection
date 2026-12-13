@echo off
echo ============================================
echo  AI-Based Road Damage Detection System
echo ============================================

cd /d "%~dp0"

if not exist ".env" (
    copy ".env.example" ".env" >nul
)

echo Starting FastAPI backend on http://localhost:8000 ...
start "RoadDamage-Backend" cmd /k "python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000"

timeout /t 3 /nobreak >nul

echo Starting Streamlit dashboard on http://localhost:8501 ...
start "RoadDamage-Dashboard" cmd /k "python -m streamlit run dashboard/app.py --server.port 8501"

echo.
echo Both services are launching!
echo   API Docs:  http://localhost:8000/docs
echo   Dashboard: http://localhost:8501
