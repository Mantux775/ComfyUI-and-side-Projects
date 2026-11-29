@echo off
title Jeveration-Test
if not exist "%~dp0venv\Scripts\python.exe" (
  echo Jeveration-Test is not set up completely. Run "Repair Jeveration-Test" from the Start menu.
  pause
  exit /b 1
)
"%~dp0venv\Scripts\python.exe" -I -X utf8 "%~dp0app\jeveration_test.py" %*
if errorlevel 1 pause
