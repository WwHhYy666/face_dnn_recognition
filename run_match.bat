@echo off
setlocal

rem ASCII wrapper. The PowerShell script passes Unicode image paths safely.
powershell -ExecutionPolicy Bypass -File scripts\run_match.ps1

endlocal
