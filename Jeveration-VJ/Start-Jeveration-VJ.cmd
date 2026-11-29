@echo off
chcp 65001 >nul
title Jeveration-VJ
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" goto setup
if not exist "code\jeveration\pipeline.py" goto setup
goto start

:setup
echo.
echo   Jeveration-VJ: first start. Python and the packages are set up in this folder,
echo   about 4 GB are downloaded once, 5 to 15 minutes.
echo   Erster Start: Python und die Pakete werden in diesem Ordner eingerichtet,
echo   einmalig etwa 4 GB Download, 5 bis 15 Minuten.
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup\install.ps1" -App "%~dp0."
if errorlevel 1 (
  echo.
  echo   The setup did not finish ^(log: setup\install.log^). Start this file again to retry.
  echo   Die Einrichtung ist nicht fertig geworden ^(Protokoll: setup\install.log^). Diese Datei erneut starten.
  pause
  exit /b 1
)

:start
echo.
echo   Jeveration-VJ starts; the page opens by itself once it is ready. Close this window to quit.
echo   Jeveration-VJ startet; die Seite öffnet sich von selbst, sobald alles bereit ist. Zum Beenden dieses Fenster schließen.
echo.
".venv\Scripts\python.exe" -I -X utf8 "app\vj_server.py" --open
if errorlevel 1 pause
