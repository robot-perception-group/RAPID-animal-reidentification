@echo off
setlocal

REM =================================================
REM RAPID Windows installer
REM
REM Downloads a standalone uv.exe into tools\uv and lets uv install Python
REM and RAPID into .venv, exactly as pinned in uv.lock. Needs no Python, git,
REM conda or compiler on the computer; curl.exe and tar.exe come with
REM Windows 10 (1803) and later.
REM
REM   install_on_windows           RAPID with its screens (the normal install)
REM   install_on_windows core      the core alone, e.g. for an edge device
REM =================================================

REM The uv release the installer downloads (the same as in the CI workflows),
REM and the Python version uv installs for RAPID.
set UV_VERSION=0.13.6
set PYTHON_VERSION=3.13

echo.
echo ===============================================
echo        RAPID Windows Installer
echo ===============================================
echo.

REM -------------------------------------------------
REM Step 0 - Move to repository root
REM -------------------------------------------------
cd /d "%~dp0\.."
echo Working directory (repo root): %cd%
echo.

REM Files extracted from a downloaded zip carry Windows' mark "from the
REM internet", and Smart App Control blocks a marked .bat file that is opened
REM by double-click. The mark is removed from the scripts, so that
REM run_GUI_windows and run_RAPID_windows open. The folder is passed to
REM PowerShell in a variable, so that any folder name works.
set "RAPID_DIR=%cd%"
powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-ChildItem -LiteralPath (Join-Path $env:RAPID_DIR 'scripts') -File | Unblock-File"

set EXTRAS=--extra gui
if /i "%~1"=="core" set EXTRAS=

REM -------------------------------------------------
REM Step 1 - Download uv
REM -------------------------------------------------
set UV_DIR=%cd%\tools\uv
set UV_EXE=%UV_DIR%\uv.exe
set UV_ZIP=%UV_DIR%\uv.zip

if exist "%UV_EXE%" (
    echo [Step 1] uv already present.
    goto :uv_ready
)

echo [Step 1] Downloading uv %UV_VERSION%...
mkdir "%UV_DIR%" 2>nul
curl.exe --fail --location --silent --show-error --output "%UV_ZIP%" "https://github.com/astral-sh/uv/releases/download/%UV_VERSION%/uv-x86_64-pc-windows-msvc.zip"
if errorlevel 1 (
    echo Failed to download uv. Check the internet connection.
    goto :failed
)
tar.exe -xf "%UV_ZIP%" -C "%UV_DIR%"
if errorlevel 1 (
    echo Failed to unpack uv.
    goto :failed
)
del "%UV_ZIP%"
if not exist "%UV_EXE%" (
    echo uv.exe not found after unpacking: %UV_EXE%
    goto :failed
)
echo uv ready.

:uv_ready
echo.

REM -------------------------------------------------
REM Step 2 - Install Python and RAPID into .venv
REM -------------------------------------------------
REM --locked: the versions of uv.lock, nothing else. --no-dev: without the
REM developer tools. --managed-python: a Python of uv's own, never one that is
REM already on the computer.
REM An existing .venv is made anew: to change it, uv first runs its
REM .venv\Scripts\python.exe, which Windows' Smart App Control blocks. uv keeps
REM the downloads, so this is quick.
if exist ".venv" (
    echo [Step 2] Removing the existing .venv...
    rmdir /s /q ".venv"
)
if exist ".venv" (
    echo The folder .venv could not be removed. Close RAPID and run the install again.
    goto :failed
)
echo [Step 2] Installing Python %PYTHON_VERSION% and RAPID into .venv...
"%UV_EXE%" sync --locked --no-dev %EXTRAS% --python %PYTHON_VERSION% --managed-python
if errorlevel 1 (
    echo Failed to install RAPID.
    goto :failed
)
echo.

REM -------------------------------------------------
REM Step 3 - Desktop shortcut to the start screen
REM -------------------------------------------------
if /i "%~1"=="core" goto :shortcut_done
echo [Step 3] Creating the desktop shortcut "RAPID"...
REM The shortcut starts the script through cmd.exe: a script that still carries
REM the mark "from the internet" then opens too.
powershell -NoProfile -ExecutionPolicy Bypass -Command "$s = (New-Object -ComObject WScript.Shell).CreateShortcut([IO.Path]::Combine([Environment]::GetFolderPath('Desktop'), 'RAPID.lnk')); $s.TargetPath = $env:ComSpec; $q = [char]34; $s.Arguments = '/c ' + $q + (Join-Path $env:RAPID_DIR 'scripts\run_GUI_windows.bat') + $q; $s.WorkingDirectory = $env:RAPID_DIR; $s.Description = 'RAPID start screen'; $s.Save()"
if errorlevel 1 (
    echo The desktop shortcut could not be created. Start RAPID with run_GUI_windows in the scripts folder.
)
:shortcut_done
echo.

REM An install made before uv (micromamba) left these behind; they are not used.
if exist ".env" echo Note: the folder .env of an older install is no longer used and can be deleted.
if exist "tools\micromamba" echo Note: the folder tools\micromamba of an older install is no longer used and can be deleted.

echo ===============================================
echo      Installation completed successfully!
echo ===============================================
echo.
if /i "%~1"=="core" (
    echo To start RAPID: update the paths in config\config_RAPID.yaml and double click
    echo run_RAPID_windows in the scripts folder.
) else (
    echo To start RAPID: double click the RAPID shortcut on the desktop, or
    echo run_GUI_windows in the scripts folder. The start screen runs RAPID, reviews its
    echo results, checks the database labels ^(FalseTagFinder^) and crops or renames images.
    echo Without the window: update the paths in config\config_RAPID.yaml and double
    echo click run_RAPID_windows.
)
echo.
REM No pause on a CI runner (GitHub sets CI): nobody is there to press a key.
if not defined CI pause
exit /b 0

:failed
echo.
if not defined CI pause
exit /b 1
