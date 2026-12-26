@echo off
REM Step 5c: re-run M1 with the macro-F1 threshold rule (8 Nov). TCN and UMAP come from cache,
REM so each run only redoes VAE + FEIF + threshold (~5 min).
cd /d "%~dp0"
call C:\acids_data\venv\Scripts\activate.bat
python -m src.pipeline --exp M1 --dataset ton --seeds 0 1 2 3 4 || goto :err
python -m src.pipeline --exp M1 --dataset veremi --seeds 0 1 2 3 4 || goto :err
echo M1 (macro-F1 esigi) tamamlandi.
pause
exit /b 0
:err
echo HATA - yukaridaki ciktiyi inceleyin.
pause
exit /b 1
