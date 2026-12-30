@echo off
setlocal
cd /d "%~dp0"

where py >nul 2>nul
if not errorlevel 1 (
  py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>nul
  if not errorlevel 1 goto run_app
)
where python >nul 2>nul
if not errorlevel 1 (
  where python | findstr /i "\Microsoft\WindowsApps\python.exe" >nul
  if errorlevel 1 (
    python -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>nul
    if not errorlevel 1 goto run_app
  )
)

:install_python
echo Python was not found. Installing Python 3.13 with winget...
where winget >nul 2>nul
if errorlevel 1 (
  echo winget is unavailable. Install Python 3.8 or newer from https://www.python.org/downloads/
  pause
  exit /b 1
)
winget install --id Python.Python.3.13 --exact --scope user --silent --disable-interactivity --accept-package-agreements --accept-source-agreements
if errorlevel 1 (
  echo Python installation failed. Install Python manually and run this file again.
  pause
  exit /b 1
)

set "PATH=%LOCALAPPDATA%\Programs\Python\Python313;%LOCALAPPDATA%\Programs\Python\Python313\Scripts;%PATH%"
where py >nul 2>nul
if not errorlevel 1 (
  py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>nul
  if not errorlevel 1 goto run_app
)
where python >nul 2>nul
if not errorlevel 1 (
  python -c "import sys; sys.exit(0 if sys.version_info >= (3, 8) else 1)" >nul 2>nul
  if not errorlevel 1 goto run_app
)
echo Python was installed, but this command window cannot locate it yet.
echo Close this window and double-click run.bat again.
pause
exit /b 1

:run_app
if exist "%SystemRoot%\py.exe" (
  py -3 run.py
) else (
  python run.py
)
if errorlevel 1 (
  echo The Warehouse MAS stopped with an error.
  pause
)
