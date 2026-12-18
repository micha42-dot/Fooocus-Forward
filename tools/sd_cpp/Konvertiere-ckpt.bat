@echo off
setlocal DisableDelayedExpansion
rem Tragbarer .ckpt-Konverter: diese .bat zusammen mit convert_ckpt_standalone.py
rem in den checkpoints-Ordner legen (models\checkpoints). Dann entweder die .ckpt-
rem Datei auf diese .bat ziehen oder Doppelklick und den Dateinamen eingeben.
rem Es entsteht eine .safetensors-Datei daneben; das Original bleibt unangetastet.
rem Benoetigt ein Python mit torch (das python_embeded von Fooocus reicht).
set "SRC=%~1"
if not "%SRC%"=="" goto convert
set /p "NAME=ckpt-Dateiname in diesem Ordner: "
set "SRC=%~dp0%NAME%"
:convert
if not exist "%SRC%" (
    echo Datei nicht gefunden: "%SRC%"
    pause
    exit /b 1
)
set "PY="
if exist "%~dp0..\..\..\python_embeded\python.exe" set "PY=%~dp0..\..\..\python_embeded\python.exe"
if not defined PY if exist "%~dp0..\..\..\..\python_embeded\python.exe" set "PY=%~dp0..\..\..\..\python_embeded\python.exe"
if not defined PY if exist "%~dp0..\..\..\..\..\python_embeded\python.exe" set "PY=%~dp0..\..\..\..\..\python_embeded\python.exe"
if not defined PY where py >nul 2>&1 && set "PY=py"
if not defined PY where python >nul 2>&1 && set "PY=python"
if not defined PY (
    echo Kein Python mit torch gefunden. python_embeded neben dem Fooocus-Ordner erwartet.
    pause
    exit /b 1
)
"%PY%" -B "%~dp0convert_ckpt_standalone.py" "%SRC%"
set "RC=%ERRORLEVEL%"
pause
exit /b %RC%
