@echo off
REM 9 Nov: [1/2] ToN M1 again with the macro-F1 threshold (VeReMi already used it; TCN+UMAP from cache)
REM        [2/2] diagnostics: at which stage is the attack signal lost? (seed 0, both datasets)
cd /d "%~dp0"
call C:\acids_data\venv\Scripts\activate.bat
echo [1/2] M1 ToN, macro-F1 esigi...
python -m src.pipeline --exp M1 --dataset ton --seeds 0 1 2 3 4 || goto :err
echo [2/2] Teshis...
python -m src.diagnose --datasets ton veremi --seed 0 || goto :err
echo Hepsi tamamlandi.
pause
exit /b 0
:err
echo HATA - yukaridaki ciktiyi inceleyin.
pause
exit /b 1
