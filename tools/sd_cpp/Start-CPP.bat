@echo off
setlocal DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
set "BACKEND=cuda"
if /i "%BACKEND%"=="cuda" if not defined FOOOCUS_CPP_SPEED set "FOOOCUS_CPP_SPEED=sage-spectrum"
set "OPTION="
set "CHECK_ONLY="
:next_option
if "%~1"=="" goto find_python
for %%A in (--check --no-mmap --conv-off --cpp-1265 --cpp-1307 --install-cpp-1265 --install-cpp-1307 --auto-fit) do (
    if /i "%~1"=="%%A" (
        if /i "%%A"=="--check" set "CHECK_ONLY=1"
        set "OPTION=%OPTION% %%A"
        shift
        goto next_option
    )
)
echo Unknown CPP option. Use --check, --cpp-1265, --cpp-1307 or --auto-fit.
popd
exit /b 2
:find_python
set "PY="
for %%P in (
    ".\python_embeded\python.exe"
    ".\python_embedded\python.exe"
    ".\.venv\Scripts\python.exe"
    ".\venv\Scripts\python.exe"
    ".\Fooocus\.venv\Scripts\python.exe"
    ".\Fooocus\venv\Scripts\python.exe"
    "..\python_embeded\python.exe"
    "..\python_embedded\python.exe"
    "..\.venv\Scripts\python.exe"
    "..\venv\Scripts\python.exe"
    "..\Fooocus\.venv\Scripts\python.exe"
    "..\Fooocus\venv\Scripts\python.exe"
) do if not defined PY if exist "%%~fP" set "PY=%%~fP"
if not defined PY (
    echo Fooocus-Python fehlt. Das Paket neben run.bat und python_embeded entpacken.
    popd
    if not defined CHECK_ONLY pause
    exit /b 1
)
echo Python: "%PY%"
if /i "%BACKEND%"=="cuda" if "%FOOOCUS_CPP_SPEED%"=="sage-spectrum" (
    echo [CPP speed] Default: SageAttention and Spectrum Light. Use DPM++ 2M SDE or Euler with at least 12 steps.
    echo [CPP speed] Image details may change. Start-CPP-Legacy.bat runs the unmodified standard path.
)
"%PY%" -B -s "test_%BACKEND%.py" %BACKEND% %OPTION%
set "RC=%ERRORLEVEL%"
popd
if not defined CHECK_ONLY pause
exit /b %RC%
