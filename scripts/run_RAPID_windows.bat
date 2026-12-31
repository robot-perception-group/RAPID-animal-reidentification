@echo off
setlocal

REM -------------------------------------------------
REM Move to repository root (location of this file)
REM -------------------------------------------------
cd /d "%~dp0\.."

REM -------------------------------------------------
REM Check the install
REM -------------------------------------------------
if not exist ".venv\pyvenv.cfg" (
    echo The RAPID environment .venv is missing.
    echo Run install_on_windows in the scripts folder first.
    pause
    exit /b 1
)

REM -------------------------------------------------
REM Find uv's Python of the environment
REM -------------------------------------------------
REM The start goes through uv's own Python, not through the small launchers uv
REM puts into .venv\Scripts (python.exe, RAPID.exe): Windows' Smart App
REM Control blocks those. The line "home = <folder>" of .venv\pyvenv.cfg names
REM the folder of that Python; .venv\Lib\site-packages has RAPID's packages.
REM The file is UTF-8: code page 65001 reads a path with non-ASCII letters.
chcp 65001 >nul
set PYTHON_HOME=
for /f "usebackq tokens=1,* delims==" %%a in (".venv\pyvenv.cfg") do (
    if /i "%%~a"=="home " set "PYTHON_HOME=%%~b"
)
if defined PYTHON_HOME set "PYTHON_HOME=%PYTHON_HOME:~1%"
set "PYTHON_EXE=%PYTHON_HOME%\python.exe"
if not exist "%PYTHON_EXE%" (
    echo The Python of the RAPID environment was not found: %PYTHON_EXE%
    echo Run install_on_windows in the scripts folder again.
    pause
    exit /b 1
)
set "PYTHONPATH=%cd%\.venv\Lib\site-packages;%cd%\src"
set PYTHONNOUSERSITE=1

REM -------------------------------------------------
REM Run RAPID
REM -------------------------------------------------
echo Starting RAPID...
"%PYTHON_EXE%" -m rapid.RAPID

echo.
echo RAPID finished.
echo See results under ...\saved_RAPID, located next to your database folder.
echo.

pause
