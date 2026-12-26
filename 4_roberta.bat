@echo off
REM Step 4: RoBERTa embeddings (GPU). First a 2,000-row smoke test, then the full runs.
cd /d "%~dp0"
call C:\acids_data\venv\Scripts\activate.bat
echo [test] 2000 satirlik deneme...
python -m src.embed_roberta ton --limit 2000 || goto :err
echo [1/2] ToN-IoT RoBERTa embeddingleri...
python -m src.embed_roberta ton || goto :err
echo [2/2] VeReMi RoBERTa embeddingleri (en uzun adim)...
python -m src.embed_roberta veremi || goto :err
echo.
echo RoBERTa adimi tamamlandi.
pause
exit /b 0
:err
echo HATA - yukaridaki ciktiyi inceleyin.
pause
exit /b 1
