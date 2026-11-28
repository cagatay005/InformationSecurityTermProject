@echo off
REM Resumable download of the 19 VeReMi Extension 07:00-09:00 ZIPs (~12.4 GB) from Zenodo 20090854.
REM Each file is written as .part, resumed after connection drops (-C -), renamed to .zip only when complete.
REM Safe to close and re-run at any time: it continues where it stopped.
setlocal EnableDelayedExpansion
set OUT=C:\acids_data\raw\veremi_ext_0709
if not exist "%OUT%" mkdir "%OUT%"
set FAILED=
call :get ConstPos_0709.zip
call :get ConstPosOffset_0709.zip
call :get ConstSpeed_0709.zip
call :get ConstSpeedOffset_0709.zip
call :get DataReplay_0709.zip
call :get DataReplaySybil_0709.zip
call :get DelayedMessages_0709.zip
call :get Disruptive_0709.zip
call :get DoS_0709.zip
call :get DoSDisruptive_0709.zip
call :get DoSDisruptiveSybil_0709.zip
call :get DoSRandom_0709.zip
call :get DoSRandomSybil_0709.zip
call :get EventualStop_0709.zip
call :get GridSybil_0709.zip
call :get RandomPos_0709.zip
call :get RandomPosOffset_0709.zip
call :get RandomSpeed_0709.zip
call :get RandomSpeedOffset_0709.zip
if not exist "%OUT%\README.md" curl.exe -s -f -L -o "%OUT%\README.md" "https://zenodo.org/records/20090854/files/README.md?download=1"
echo.
if defined FAILED (echo Bazi dosyalar inmedi: !FAILED! - Betigi tekrar calistir veya ciktiyi Claude ile paylas.) else (echo Tum dosyalar indi.)
dir "%OUT%"
pause
exit /b

:get
set F=%~1
if exist "%OUT%\%F%" (echo [tamam, atlandi] %F% & exit /b)
echo [indiriliyor] %F%
set /a TRY=0
:again
set /a TRY+=1
curl.exe -f -L -C - --retry 20 --retry-all-errors --retry-delay 10 --speed-limit 1000 --speed-time 120 -o "%OUT%\%F%.part" "https://zenodo.org/records/20090854/files/%F%?download=1"
set RC=!errorlevel!
if !RC!==0 (ren "%OUT%\%F%.part" "%F%" & echo [bitti] %F% & exit /b)
if !RC!==33 (echo Sunucu kaldigi yerden devam etmeyi desteklemiyor, bastan basliyor & del "%OUT%\%F%.part" 2>nul)
if !RC!==22 (echo [HATA] %F% sunucuda bulunamadi veya reddedildi & set FAILED=!FAILED! %F% & exit /b)
if !TRY! LSS 30 (echo Baglanti koptu, kaldigi yerden devam ediliyor - deneme !TRY! & timeout /t 15 /nobreak >nul & goto again)
echo [HATA] %F% 30 denemede inmedi
set FAILED=!FAILED! %F%
exit /b
