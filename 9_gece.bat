@echo off
REM 9 Nov overnight run (start AFTER 7b_tabllm_devam.bat has finished). Replaces 8_m1_feif_v2.bat.
REM  [1] M1 again with FEIF v2 (TCN + UMAP from cache)   [2] FEIF/IForest check + diagnostics again
REM  [3] M2, M3, M4 on both datasets, 5 seeds each, + supplementary analysis (probe) for each
REM A failed step is marked with HATA and the next step continues; send the screen in the morning.
cd /d "%~dp0"
call C:\acids_data\venv\Scripts\activate.bat
echo [1] M1, FEIF v2...
python -m src.pipeline --exp M1 --dataset ton --seeds 0 1 2 3 4 || echo HATA: M1 ton
python -m src.pipeline --exp M1 --dataset veremi --seeds 0 1 2 3 4 || echo HATA: M1 veremi
echo [2] Dedektor kontrolu ve teshis...
python -m src.probe --exp M1 --dataset ton --seeds 0 1 2 3 4 --check-only || echo HATA: probe M1 ton
python -m src.probe --exp M1 --dataset veremi --seeds 0 1 2 3 4 --check-only || echo HATA: probe M1 veremi
python -m src.diagnose --datasets ton veremi --seed 0 || echo HATA: teshis
for %%E in (M2 M3 M4) do (
  for %%D in (ton veremi) do (
    echo [3] %%E %%D...
    python -m src.pipeline --exp %%E --dataset %%D --seeds 0 1 2 3 4 || echo HATA: %%E %%D
    python -m src.probe --exp %%E --dataset %%D --seeds 0 1 2 3 4 || echo HATA: probe %%E %%D
  )
)
echo Gece calismasi bitti. Sonuclar: results\runs ve results\probes
pause
