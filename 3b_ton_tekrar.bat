@echo off
REM Re-runs only the ToN-IoT preparation (uid fix, 8 Nov) and the splits.
cd /d "%~dp0"
call C:\acids_data\venv\Scripts\activate.bat
python -m src.prepare_ton || goto :err
python -m src.make_splits || goto :err
echo Tamamlandi.
pause
exit /b 0
:err
echo HATA - yukaridaki ciktiyi inceleyin.
pause
exit /b 1
