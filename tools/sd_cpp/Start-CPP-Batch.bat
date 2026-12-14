@echo off
setlocal DisableDelayedExpansion
set "FOOOCUS_CPP_BATCH_CFG=1"
set "OPTION="
if /i "%~1"=="--check" set "OPTION=--check"
if /i "%~1"=="--no-mmap" set "OPTION=--no-mmap"
call "%~dp0Start-CPP.bat" %OPTION%
exit /b %ERRORLEVEL%
