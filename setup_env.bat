@echo off
REM Creates the venv OUTSIDE OneDrive (C:\acids_data\venv; torch is ~5 GB) and installs packages.
cd /d "%~dp0"
py -3.11 -m venv C:\acids_data\venv || goto :err
call C:\acids_data\venv\Scripts\activate.bat
python -m pip install --upgrade pip || goto :err
pip install torch --index-url https://download.pytorch.org/whl/cu126 || goto :err
pip install -r requirements.txt || goto :err
python scripts\check_env.py
echo.
echo Kurulum tamamlandi.
goto :eof
:err
echo HATA: Kurulum yarida kaldi. Yukaridaki mesaji Claude ile paylas.
exit /b 1
