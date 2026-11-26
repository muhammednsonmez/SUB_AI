@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if not exist bench\results mkdir bench\results
echo BASLADI %date% %time% > bench\results\benchmark_log.txt
subaivenv\Scripts\python.exe -m pip install -q psutil >> bench\results\benchmark_log.txt 2>&1
subaivenv\Scripts\python.exe benchmark.py --llm qwen3:14b,qwen3.5:4b >> bench\results\benchmark_log.txt 2>&1
echo BITTI %date% %time% >> bench\results\benchmark_log.txt
