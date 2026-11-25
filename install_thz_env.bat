@echo off
:: =======================================================================
:: mcgillthz installer (Windows)
::
:: Double-click this file to set up the "thz" conda environment with every
:: package mcgillthz, its GUIs and its tutorials need (see environment.yml).
::   - If the environment doesn't exist, it is created.
::   - If it exists but packages are missing, they are installed.
::   - If everything is already there, nothing is changed.
:: The launchers in GUI-launchers\Windows\ all run inside this environment.
::
:: Requires Anaconda or Miniconda: https://www.anaconda.com/download
:: =======================================================================
setlocal
title mcgillthz installer
cd /d "%~dp0"

echo =======================================================================
echo  mcgillthz installer: "thz" conda environment
echo =======================================================================

call "%~dp0GUI-launchers\Windows\_conda_env.bat"
if errorlevel 1 goto :end_pause
for /f "delims=" %%I in ('conda info --base') do echo Using conda from: %%I
echo.

:: Use the faster libmamba solver when this conda has it (the default since
:: conda 23.10); otherwise conda's "classic" solver is used.
set "SOLVER_FLAG="
conda env create --help 2>nul | findstr /C:"libmamba" >nul && set "SOLVER_FLAG=--solver=libmamba"

:: Try to activate the environment to see whether it exists
call conda activate %THZ_ENV_NAME% >nul 2>&1
if /i not "%CONDA_DEFAULT_ENV%"=="%THZ_ENV_NAME%" goto :create

echo Found the "%THZ_ENV_NAME%" environment. Checking its packages...
python GUI-launchers\_check_env.py
if not errorlevel 1 goto :already_done

call conda deactivate
echo.
echo Installing the missing packages (this can take a few minutes)...
call conda env update -n %THZ_ENV_NAME% -f environment.yml %SOLVER_FLAG%
if errorlevel 1 (
    set "FAIL_MSG=Could not update the %THZ_ENV_NAME% environment."
    goto :failed
)
goto :verify

:create
echo The "%THZ_ENV_NAME%" environment does not exist yet. Creating it
echo (this downloads ~500 MB and can take a few minutes)...
echo.
call conda env create -n %THZ_ENV_NAME% -f environment.yml %SOLVER_FLAG%
if errorlevel 1 (
    set "FAIL_MSG=Could not create the %THZ_ENV_NAME% environment."
    goto :failed
)

:verify
echo.
echo Verifying the installation...
call conda activate %THZ_ENV_NAME%
if /i not "%CONDA_DEFAULT_ENV%"=="%THZ_ENV_NAME%" (
    set "FAIL_MSG=Could not activate the %THZ_ENV_NAME% environment."
    goto :failed
)
python GUI-launchers\_check_env.py
if errorlevel 1 (
    set "FAIL_MSG=Some packages are still missing after the installation."
    goto :failed
)
echo.
echo =======================================================================
echo  Done! The "%THZ_ENV_NAME%" environment is ready.
echo  You can now use the launchers in the GUI-launchers\Windows folder.
echo =======================================================================
goto :end_pause

:already_done
echo.
echo Everything is already installed. Nothing to do.
echo You can now use the launchers in the GUI-launchers\Windows folder.
goto :end_pause

:failed
echo.
echo =======================================================================
echo ERROR: %FAIL_MSG%
echo =======================================================================
echo Scroll up to see conda's message. Check your internet connection and
echo try again; if it keeps failing, you can delete the environment with
echo     conda env remove -n %THZ_ENV_NAME%
echo and run this installer again for a clean install.
echo =======================================================================

:end_pause
echo.
pause
