@echo off
:: Launches the TRTS Analysis GUI inside the "thz" conda environment.
:: If that environment doesn't exist yet, double-click install_thz_env.bat
:: (in the main mcgillthz folder) once first.
setlocal
title TRTS Analysis GUI

call "%~dp0_conda_env.bat" activate
if errorlevel 1 goto :end_pause

cd /d "%~dp0..\..\GUIs"
echo Starting TRTS Analysis GUI...
streamlit run TRTSAnalysisGUI.py

if errorlevel 1 (
    echo.
    echo =======================================================================
    echo ERROR: The TRTS Analysis GUI crashed or failed to start.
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
