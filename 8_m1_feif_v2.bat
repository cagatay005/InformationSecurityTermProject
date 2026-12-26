@echo off
REM 9 Nov: FEIF v2 (split point inside the data). Old v1 results are kept in results\archive_feif_v1.
REM [1/3] M1 again for both datasets (TCN + UMAP from cache -> only VAE + FEIF, ~5 min per run)
REM [2/3] FEIF / IsolationForest check again (probe results are kept)  [3/3] diagnostics again
cd /d "%~dp0"
call C:\acids_data\venv\Scripts\activate.bat
echo [1/3] M1, FEIF v2...
python -m src.pipeline --exp M1 --dataset ton --seeds 0 1 2 3 4 || goto :err
python -m src.pipeline --exp M1 --dataset veremi --seeds 0 1 2 3 4 || goto :err
echo [2/3] Dedektor kontrolu...
python -m src.probe --exp M1 --dataset ton --seeds 0 1 2 3 4 --check-only || goto :err
python -m src.probe --exp M1 --dataset veremi --seeds 0 1 2 3 4 --check-only || goto :err
echo [3/3] Teshis...
python -m src.diagnose --datasets ton veremi --seed 0 || goto :err
echo Hepsi tamamlandi.
pause
exit /b 0
:err
echo HATA - yukaridaki ciktiyi inceleyin.
pause
exit /b 1
