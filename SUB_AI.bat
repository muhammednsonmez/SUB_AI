@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PY=python
if exist subaivenv\Scripts\python.exe set PY=subaivenv\Scripts\python.exe
%PY% -c "import fastapi, uvicorn, multipart, faster_whisper" 2>nul || (
  echo Gerekli paketler kuruluyor, bir kez yapilir...
  %PY% -m pip install -r requirements.txt
)
%PY% app.py
if errorlevel 1 pause
