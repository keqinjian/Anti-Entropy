@echo off
setlocal DisableDelayedExpansion
set "PYTHON_MANAGER_AUTOMATIC_INSTALL=false"
set "bundled="
set "selector="
for /d %%D in ("%~dp0.local\tools\python-*") do if exist "%%~fD\python.exe" set "bundled=%%~fD\python.exe"
for %%P in (python.exe) do set "systemPython=%%~$PATH:P"
for %%P in ("%bundled%" "%systemPython%") do if not "%%~P"=="" (
    "%%~P" -B -I -S -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
    if not errorlevel 1 (
        set "exe=%%~P"
        goto run
    )
)
for %%P in (py.exe) do set "exe=%%~$PATH:P"
if not defined exe goto missing
set "selector=-3"
"%exe%" -3 -B -I -S -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>&1
if errorlevel 1 goto missing

:run
if "%~1"=="" (
    "%exe%" %selector% -B -E -S -X utf8 "%~dp0tools\studio_update.py" --pause
) else (
    "%exe%" %selector% -B -E -S -X utf8 "%~dp0tools\studio_update.py" %*
)
exit /b %errorlevel%

:missing
echo Python 3.10+ is required. Run Install.cmd first. 1>&2
if "%~1"=="" pause
exit /b 1
