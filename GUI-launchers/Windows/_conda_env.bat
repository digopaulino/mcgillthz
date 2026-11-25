@echo off
:: Shared helper for the Windows .bat launchers and install_thz_env.bat.
:: It is called by those scripts; don't run it on its own.
::
:: Usage:  call _conda_env.bat            -> finds and initializes conda
::         call _conda_env.bat activate   -> also activates the thz environment
:: Sets ERRORLEVEL to 1 on failure.
::
:: It finds your Anaconda/Miniconda installation automatically. If it can't,
:: remove the "::" in front of the line below and set the folder yourself.
:: You can find it by opening "Anaconda Prompt" and running:  conda info --base
:: set "CONDA_BASE=C:\Users\YourName\anaconda3"

set "THZ_ENV_NAME=thz"
set "_THZ_BASE="

if defined CONDA_BASE call :try_base "%CONDA_BASE%"
if defined CONDA_EXE call :try_exe "%CONDA_EXE%"
for /f "delims=" %%I in ('where conda 2^>nul') do call :try_exe "%%I"
call :try_base "%USERPROFILE%\anaconda3"
call :try_base "%USERPROFILE%\miniconda3"
call :try_base "%USERPROFILE%\miniforge3"
call :try_base "%USERPROFILE%\mambaforge"
call :try_base "%LOCALAPPDATA%\anaconda3"
call :try_base "%LOCALAPPDATA%\miniconda3"
call :try_base "%LOCALAPPDATA%\miniforge3"
call :try_base "%ProgramData%\anaconda3"
call :try_base "%ProgramData%\miniconda3"
call :try_base "%ProgramData%\miniforge3"
call :try_base "C:\anaconda3"
call :try_base "C:\miniconda3"

if not defined _THZ_BASE goto :no_conda

:: Hook conda into this window (this is also what makes the math DLLs load)
call "%_THZ_BASE%\Scripts\activate.bat" "%_THZ_BASE%"
if /i not "%~1"=="activate" exit /b 0

call conda activate %THZ_ENV_NAME% >nul 2>&1
if /i not "%CONDA_DEFAULT_ENV%"=="%THZ_ENV_NAME%" goto :no_env
exit /b 0

:: ---------------------------------------------------------------------
:try_base
if defined _THZ_BASE goto :eof
if exist "%~1\Scripts\activate.bat" set "_THZ_BASE=%~f1"
goto :eof

:try_exe
:: conda.exe / conda.bat live one folder below the base (Scripts\ or condabin\)
if defined _THZ_BASE goto :eof
call :try_base "%~dp1.."
goto :eof

:no_conda
echo =======================================================================
echo ERROR: Could not find an Anaconda/Miniconda installation.
echo =======================================================================
echo Install Anaconda (https://www.anaconda.com/download) or Miniconda, then
echo try again. If it is already installed in an unusual place, right-click
echo GUI-launchers\Windows\_conda_env.bat, click "Edit", and set CONDA_BASE to the
echo output of "conda info --base" (run it in the Anaconda Prompt).
echo =======================================================================
exit /b 1

:no_env
echo =======================================================================
echo ERROR: The "%THZ_ENV_NAME%" conda environment was not found.
echo =======================================================================
echo Run install_thz_env.bat (in the main mcgillthz folder) once to create
echo it, then try this launcher again.
echo =======================================================================
exit /b 1
