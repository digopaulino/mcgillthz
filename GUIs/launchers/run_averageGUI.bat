@echo off

:: Replace the path below with your exact python executable path. 
:: To find it, open a terminal, activate your conda environment: "conda activate ENV_NAME"
:: Then run: "where python" and copy the output here.
:: =======================================================================
set PYTHON_PATH="C:\Users\username\anaconda3\envs\PHYS\python.exe"

:: Navigate to the parent directory where the .py scripts are located
cd /d %~dp0
cd ../..

:: Run the PySide6 app
echo Starting average GUI...
%PYTHON_PATH% QtGUIs/AverageGUI.py

:: Check if the previous command failed
if %ERRORLEVEL% neq 0 (
    echo.
    echo =======================================================================
    echo ERROR: Python failed to launch or the path was not found.
    echo =======================================================================
    echo Please replace the path in this script with your python package path.
    echo.
    echo To find it:
    echo   1. Open a new Command Prompt.
    echo   2. Activate your conda environment:  conda activate ENV_NAME
    echo   3. Copy the output of this command:  where python
    echo.
    echo Right-click this .bat file, select 'Edit', and paste that path
    echo over the old one.
    echo =======================================================================
    echo.
    pause
)
