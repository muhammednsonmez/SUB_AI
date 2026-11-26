@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
echo BASLADI %date% %time% > bench\results\llm_log.txt
ollama pull gemma3:12b >> bench\results\llm_log.txt 2>&1
ollama pull gemma3:4b >> bench\results\llm_log.txt 2>&1
ollama list >> bench\results\llm_log.txt 2>&1
subaivenv\Scripts\python.exe benchmark.py --only "turbo int8 batched" --llm qwen3:14b,gemma3:12b,gemma3:4b,qwen3.5:4b >> bench\results\llm_log.txt 2>&1
echo BITTI %date% %time% >> bench\results\llm_log.txt
