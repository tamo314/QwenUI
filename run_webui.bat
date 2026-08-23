@echo off
@chcp 65001 > nul
cd /d "%~dp0"
echo ==================================================
echo  Starting Qwen 3.8 27B Web UI...
echo ==================================================

echo [1/2] Starting llama-server backend...
start "Qwen llama-server" "%~dp0.venv\Scripts\python.exe" "%~dp0server.py"

echo [2/2] Waiting for server to initialize...
timeout /t 5 /nobreak > nul

echo Starting Web UI...
start http://127.0.0.1:7860
"%~dp0.venv\Scripts\python.exe" "%~dp0chat_web.py"

pause
