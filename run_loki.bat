@echo off
setlocal

REM Jump to the folder this script lives in
cd /d "%~dp0"

set "EXE=loki-windows-amd64.exe"
set "CFG=%CD%\loki-config.yaml"

if not exist "%EXE%" (
  echo ERROR: "%EXE%" not found in "%CD%".
  pause
  exit /b 1
)

if not exist "%CFG%" (
  echo ERROR: "%CFG%" not found.
  pause
  exit /b 1
)

REM Launch Loki in a NEW window
start "Loki" "%CD%\%EXE%" --config.file="%CFG%"

exit /b