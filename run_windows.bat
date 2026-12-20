@echo off
setlocal
chcp 65001 >nul

if not exist ".venv\Scripts\python.exe" (
    echo Ambiente virtual .venv nao encontrado. Execute "setup_windows.bat" primeiro.
    pause
    exit /b 1
)

echo Iniciando WorkflowVideos em http://127.0.0.1:8000 ...
start "" http://127.0.0.1:8000
".venv\Scripts\python.exe" run.py
pause
