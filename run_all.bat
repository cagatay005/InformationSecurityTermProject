@echo off
REM Full reproduction from scratch (Windows, after setup_env.bat and the data downloads, see README.md).
REM Every step is resumable: finished experiment seeds are skipped (--skip-done).
REM Total time on an RTX 4050 Laptop GPU: roughly 2-3 days of computation.
cd /d "%~dp0"
call C:\acids_data\venv\Scripts\activate.bat
powercfg /change standby-timeout-ac 0
echo [1/6] Data preparation and fixed 80/20 splits...
python -m src.prepare_veremi || goto :err
python -m src.prepare_ton || goto :err
python -m src.make_splits || goto :err
echo [2/6] Frozen text encoders (RoBERTa, TabLLM / FLAN-T5)...
python -m src.embed_roberta ton || goto :err
python -m src.embed_roberta veremi || goto :err
set HF_HUB_DISABLE_XET=1
python scripts\download_tabllm_model.py || goto :err
python -m src.embed_tabllm ton || goto :err
python -m src.embed_tabllm veremi || goto :err
echo [3/6] Experiments M1-M4 x 2 datasets x 5 seeds (A-CIDS pipeline)...
for %%E in (M1 M2 M3 M4) do (
  for %%D in (ton veremi) do (
    python -m src.pipeline --exp %%E --dataset %%D --seeds 0 1 2 3 4 --skip-done || goto :err
  )
)
echo [4/6] Supplementary analysis (supervised probe, FEIF vs IsolationForest)...
for %%E in (M1 M2 M3 M4) do (
  for %%D in (ton veremi) do (
    python -m src.probe --exp %%E --dataset %%D --seeds 0 1 2 3 4 --skip-done || goto :err
  )
)
python -m src.knn_check || goto :err
echo [5/6] Stage-wise diagnostics (validation rows only)...
python -m src.diagnose --datasets ton veremi --seed 0 || goto :err
echo [6/6] Paper threshold rule, tables and figures...
python -m src.paper_threshold || goto :err
python -m src.bundle || goto :err
python -m src.analyze || goto :err
python -m src.figure_architecture || goto :err
echo Done. Results: results\analysis
pause
exit /b 0
:err
echo ERROR - see the output above.
pause
exit /b 1
