@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

echo ========================================================
echo   WorkflowVideos - Setup para Windows 10 (RTX 3060 Ti)
echo ========================================================
echo.

where python >nul 2>&1
if errorlevel 1 (
    echo [ERRO] Python nao encontrado no PATH.
    echo Instale Python 3.10+ em https://www.python.org/downloads/
    echo Marque a opcao "Add Python to PATH" na instalacao.
    pause
    exit /b 1
)

python --version

where ffmpeg >nul 2>&1
if errorlevel 1 (
    echo.
    echo [AVISO] FFmpeg nao encontrado no PATH!
    echo Para instalar rapidamente no Windows 10, rode no PowerShell:
    echo   winget install Gyan.FFmpeg
    echo Depois feche e abra novamente o terminal.
    echo.
) else (
    echo [OK] FFmpeg encontrado no PATH.
)

where ollama >nul 2>&1
if errorlevel 1 (
    echo [INFO] Ollama nao detectado ^(opcional^).
    echo        O Modo Rapido funciona sem Ollama.
    echo        Para ativar IA Local com Visao na sua RTX 3060 Ti:
    echo          1. Instale em https://ollama.com/download/windows
    echo          2. Rode: ollama pull qwen2.5vl:7b
) else (
    echo [OK] Ollama encontrado! Para baixar o modelo recomendado para 8GB VRAM:
    echo      ollama pull qwen2.5vl:7b
)

echo.
if not exist ".venv" (
    echo Criando ambiente virtual Python ^(.venv^)...
    python -m venv .venv
    if errorlevel 1 (
        echo [ERRO] Falha ao criar .venv.
        pause
        exit /b 1
    )
)

echo Instalando dependencias Python...
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
if errorlevel 1 (
    echo [ERRO] Falha ao instalar dependencias.
    pause
    exit /b 1
)

echo.
echo ========================================================
echo   Setup concluido! Execute "run_windows.bat" para abrir.
echo ========================================================
pause
