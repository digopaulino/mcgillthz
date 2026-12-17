@echo off
:: Launches the 2D THz Temperature Scan GUI for data from the new acquisition program inside the "thz" conda environment.
:: If that environment doesn't exist yet, double-click install_thz_env.bat
:: (in the main mcgillthz folder) once first.
setlocal
title 2D THz Temperature Scan GUI (legacy version, new acquisition program)

call "%~dp0_conda_env.bat" activate
if errorlevel 1 goto :end_pause

cd /d "%~dp0..\..\GUIs"
echo Starting 2D THz Temperature Scan GUI (legacy version, new acquisition program)...
streamlit run 2D_legacy\new_data\2DTempScanGUI.py

if errorlevel 1 (
    echo.
    echo =======================================================================
    echo ERROR: The 2D THz Temperature Scan GUI crashed or failed to start.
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
