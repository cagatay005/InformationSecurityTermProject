@echo off
REM Opens a shell with the project environment active.
cd /d "%~dp0"
call C:\acids_data\venv\Scripts\activate.bat
cmd /k
