@echo off

:: =======================================================================
:: USER CONFIGURATION
:: Replace the path below with your exact streamlit executable path. 
:: To find it, open a terminal, activate your conda environment: "conda activate ENV_NAME"
:: Then run: "where streamlit" and copy the output here.
:: =======================================================================
set STREAMLIT_PATH="C:\Users\username\anaconda3\envs\PHYS\Scripts\streamlit.exe"

:: Navigate to the parent directory where the .py scripts are located
cd /d %~dp0
cd ..

:: Run the Streamlit app
echo Starting average GUI...
%STREAMLIT_PATH% run averageGUI.py

:: Check if the previous command failed
if %ERRORLEVEL% neq 0 (
    echo.
    echo =======================================================================
    echo ERROR: Streamlit failed to launch or the path was not found.
    echo =======================================================================
    echo Please replace the path in this script with your streamlit package path.
    echo.
    echo To find it:
    echo   1. Open a new Command Prompt.
    echo   2. Activate your conda environment:  conda activate ENV_NAME
    echo   3. Copy the output of this command:  where streamlit
    echo.
    echo Right-click this .bat file, select 'Edit', and paste that path
    echo over the old one.
    echo =======================================================================
    echo.
    pause
)
