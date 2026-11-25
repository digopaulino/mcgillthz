@echo off
:: Launches the TDS Analysis GUI inside the "thz" conda environment.
:: If that environment doesn't exist yet, double-click install_thz_env.bat
:: (in the main mcgillthz folder) once first.
setlocal
title TDS Analysis GUI

call "%~dp0_conda_env.bat" activate
if errorlevel 1 goto :end_pause

cd /d "%~dp0..\..\GUIs"
echo Starting TDS Analysis GUI...
streamlit run TDSAnalysisGUI.py

if errorlevel 1 (
    echo.
    echo =======================================================================
    echo ERROR: The TDS Analysis GUI crashed or failed to start.
    echo =======================================================================
    echo Scroll up to see the error message. If a package is missing, run
    echo install_thz_env.bat in the main mcgillthz folder to fix it.
    echo =======================================================================
    goto :end_pause
)

echo.
echo Streamlit server stopped.

:end_pause
echo.
pause
