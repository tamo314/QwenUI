@echo off
@chcp 65001 > nul
cd /d "%~dp0"
echo ==================================================
echo  Starting Qwen 3.8 27B Server (llama-server)...
echo ==================================================
"%~dp0.venv\Scripts\python.exe" "%~dp0server.py"
pause
