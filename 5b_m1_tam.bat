@echo off
REM Step 5b: full M1 (original A-CIDS: RoBERTa + TCN) on both datasets, 5 seeds each.
REM Starts with re-running ToN RoBERTa at 256 tokens (decision 8 Nov). Run AFTER 4_roberta.bat finished.
cd /d "%~dp0"
call C:\acids_data\venv\Scripts\activate.bat
echo [0/2] ToN RoBERTa 256 token ile yeniden...
python -m src.embed_roberta ton || goto :err
echo [1/2] M1 ToN-IoT, 5 tohum...
python -m src.pipeline --exp M1 --dataset ton --seeds 0 1 2 3 4 || goto :err
echo [2/2] M1 VeReMi, 5 tohum...
python -m src.pipeline --exp M1 --dataset veremi --seeds 0 1 2 3 4 || goto :err
echo.
echo M1 tamamlandi. Sonuclar: results\runs\M1_*.json
pause
exit /b 0
:err
echo HATA - yukaridaki ciktiyi inceleyin.
pause
exit /b 1
