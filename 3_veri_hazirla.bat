@echo off
REM Step 3: build dataset subsets and the fixed train/test splits (run once).
cd /d "%~dp0"
call C:\acids_data\venv\Scripts\activate.bat
echo [1/3] VeReMi alt kumesi hazirlaniyor (10-20 dk)...
python -m src.prepare_veremi || goto :err
echo [2/3] ToN-IoT alt kumesi hazirlaniyor (10-20 dk)...
python -m src.prepare_ton || goto :err
echo [3/3] 80/20 bolmeler x 5 tohum olusturuluyor...
python -m src.make_splits || goto :err
echo.
echo Veri hazirlama tamamlandi. Sonuclar: results\prepare_*.json, results\make_splits.json
pause
exit /b 0
:err
echo HATA: Adim yarida kaldi. Yukaridaki mesaji Claude ile paylas.
pause
exit /b 1
