@echo off
setlocal

:: ============================================================
:: faceDemo Run Script
:: Copies required DLLs and runs the face recognition demo
:: ============================================================

set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

:: Check if exe exists
if not exist "faceDemo.exe" (
    echo [ERROR] faceDemo.exe not found! Run build.bat first to compile.
    pause
    exit /b 1
)

:: Copy required OpenCV DLL to current directory
if not exist "opencv_world4110.dll" (
    echo Copying OpenCV DLL...
    copy /y "third-part\opencv\build\x64\vc16\bin\opencv_world4110.dll" "." > nul
)

echo.
echo ============================================================
echo  Running faceDemo...
echo  Press any key in the image window to exit.
echo ============================================================
echo.

faceDemo.exe

echo.
echo ============================================================
echo  Result saved to result.jpg
echo ============================================================
pause

endlocal
