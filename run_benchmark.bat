@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
set PY=python
if exist subaivenv\Scripts\python.exe set PY=subaivenv\Scripts\python.exe
rem Kullanim / usage: bench\ klasorune video + resmi altyazi koy (klip.mkv, klip.en.srt, klip.tr.srt)
%PY% benchmark.py --llm qwen3:14b,gemma3:4b %*
if exist bench\results\results.md start "" bench\results\results.md
pause
