@echo off
setlocal
cd /d "%~dp0"

netstat -ano | findstr ":8000 " | findstr "LISTENING" >nul
if %errorlevel%==0 (
    echo UniGuide is already running at http://127.0.0.1:8000
    start "" http://127.0.0.1:8000
    pause
    exit /b 0
)

echo Starting UniGuide server at http://127.0.0.1:8000 ...
start "" cmd /c "timeout /t 2 /nobreak >nul && start http://127.0.0.1:8000"
".\.venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
