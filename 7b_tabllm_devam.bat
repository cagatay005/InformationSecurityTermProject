@echo off
REM 9 Nov: continue TabLLM after the model download error (M1 supplementary analysis is already done).
cd /d "%~dp0"
call C:\acids_data\venv\Scripts\activate.bat
set HF_HUB_DISABLE_XET=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
echo [1/4] FLAN-T5 modeli indiriliyor (~1 GB)...
python scripts\download_tabllm_model.py || goto :err
echo [2/4] TabLLM 2000 satirlik deneme...
python -m src.embed_tabllm ton --limit 2000 || goto :err
python -m src.embed_tabllm veremi --limit 2000 || goto :err
echo [3/4] TabLLM ToN-IoT...
python -m src.embed_tabllm ton || goto :err
echo [4/4] TabLLM VeReMi (en uzun adim)...
python -m src.embed_tabllm veremi || goto :err
echo.
echo TabLLM adimi tamamlandi.
pause
exit /b 0
:err
echo HATA - yukaridaki ciktiyi inceleyin.
pause
exit /b 1
