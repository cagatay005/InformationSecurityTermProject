@echo off
REM 9 Nov: [1/4] supplementary analysis for M1 (probe + FEIF/IsolationForest check), ~30-40 min
REM        [2/4] TabLLM smoke test (2,000 rows)  [3/4] TabLLM ToN  [4/4] TabLLM VeReMi (longest)
cd /d "%~dp0"
call C:\acids_data\venv\Scripts\activate.bat
echo [1/4] M1 ek analiz...
python -m src.probe --exp M1 --dataset ton --seeds 0 1 2 3 4 || echo EK ANALIZ ToN HATA - devam ediliyor
python -m src.probe --exp M1 --dataset veremi --seeds 0 1 2 3 4 || echo EK ANALIZ VeReMi HATA - devam ediliyor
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
