@echo off
REM 10 Nov: resume the overnight run after the computer went to sleep.
REM Finished results are SKIPPED (--skip-done); interrupted / missing seeds are run.
REM Also turns off sleep while plugged in (Windows power setting; undo: Settings > System > Power).
cd /d "%~dp0"
powercfg /change standby-timeout-ac 0
powercfg /change hibernate-timeout-ac 0
echo Uyku modu (prizde) kapatildi.
call C:\acids_data\venv\Scripts\activate.bat
for %%E in (M2 M3 M4) do (
  for %%D in (ton veremi) do (
    echo [%%E %%D]...
    python -m src.pipeline --exp %%E --dataset %%D --seeds 0 1 2 3 4 --skip-done || echo HATA: %%E %%D
    python -m src.probe --exp %%E --dataset %%D --seeds 0 1 2 3 4 --skip-done || echo HATA: probe %%E %%D
  )
)
echo Tum deneyler bitti. Sonuclar: results\runs ve results\probes
pause
