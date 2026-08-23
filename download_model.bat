@echo off
@chcp 65001 > nul
cd /d "%~dp0"
echo ==================================================
echo  Downloading Qwen 3.8 27B Model...
echo ==================================================
"%~dp0.venv\Scripts\python.exe" "%~dp0download_model.py"
pause
