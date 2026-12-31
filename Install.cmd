@echo off
setlocal DisableDelayedExpansion
rem Keep Windows PowerShell 5.1 from importing incompatible modules inherited from pwsh.
set "PSModulePath=%SystemRoot%\System32\WindowsPowerShell\v1.0\Modules"
set "mode="
set "hold="
set "first=%~1"
if not defined first set "mode=-Interactive"
if defined first if not "%first:~0,1%"=="-" if exist "%~1" set "mode=-Interactive -Weights"
if /i "%~1"=="-Interactive" set "hold=1"
if defined mode set "hold=1"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0tools\install.ps1" %mode% %*
set "result=%errorlevel%"
if defined hold if not "%result%"=="0" pause
exit /b %result%
