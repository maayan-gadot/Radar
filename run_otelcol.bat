@echo off
setlocal

REM Jump to the folder this script lives in
cd /d "%~dp0"

set "EXE=otelcol-contrib.exe"
set "CFG=%CD%\otelcol.yaml"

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

REM Launch OTel Collector in a NEW window
start "OTel Collector" "%CD%\%EXE%" --config "%CFG%"

exit /b
