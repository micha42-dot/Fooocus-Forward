@echo off
setlocal DisableDelayedExpansion
set "FOOOCUS_CPP_SPEED=none"
echo [CPP] Legacy path: stable-diffusion.cpp without speed experiments.
echo [CPP] Restore and quality reference for the SageAttention default.
call "%~dp0Start-CPP.bat" %*
exit /b %ERRORLEVEL%
