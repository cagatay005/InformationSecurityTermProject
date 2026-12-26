@echo off
REM Step 5a: quick end-to-end smoke test of the M1 pipeline on ToN-IoT (small sample, 2 epochs).
cd /d "%~dp0"
call C:\acids_data\venv\Scripts\activate.bat
python -m src.pipeline --exp M1 --dataset ton --seeds 0 --smoke || goto :err
echo.
echo Deneme tamamlandi. Bu sonuclar sadece kodun calistigini gosterir, gercek sonuc DEGILDIR.
pause
exit /b 0
:err
echo HATA - yukaridaki ciktiyi inceleyin.
pause
exit /b 1
