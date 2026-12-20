@echo off
setlocal DisableDelayedExpansion
rem Tragbarer fal-LoRA-Konverter: diese .bat zusammen mit convert_fal_lora_standalone.py
rem in den LoRA-Ordner legen (z. B. models\loras\Krea 2 Turbo). Dann entweder die
rem LoRA-Datei auf diese .bat ziehen oder Doppelklick und den Dateinamen eingeben.
rem Es entsteht eine "(sd-cpp)"-Kopie; das Original bleibt unangetastet.
set "SRC=%~1"
if not "%SRC%"=="" goto convert
set /p "NAME=fal-LoRA-Dateiname in diesem Ordner: "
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
if not defined PY where py >nul 2>&1 && set "PY=py"
if not defined PY where python >nul 2>&1 && set "PY=python"
if not defined PY (
    echo Kein Python gefunden. Das Paket neben dem Fooocus-Ordner entpacken oder python installieren.
    pause
    exit /b 1
)
"%PY%" -B "%~dp0convert_fal_lora_standalone.py" "%SRC%"
set "RC=%ERRORLEVEL%"
pause
exit /b %RC%
