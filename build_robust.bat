@echo off
setlocal

:: ============================================================
:: Robust Face Recognition System Build Script
:: Requires: Visual Studio 2026 Community with C++ workload
::           OpenCV 4.11.0 in third-part/opencv
:: ============================================================

set "SCRIPT_DIR=%~dp0"
cd /d "%SCRIPT_DIR%"

echo ============================================================
echo  Setting up MSVC x64 environment...
echo ============================================================
call "D:\Microsoft Visual Studio\2026\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Failed to set up MSVC environment!
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Compiling robust_face_system.cpp...
echo ============================================================

set "OPENCV_DIR=%SCRIPT_DIR%third-part\opencv\build"
set "INCLUDE=%OPENCV_DIR%\include;%INCLUDE%"
set "LIB=%OPENCV_DIR%\x64\vc16\lib;%LIB%"

cl.exe /nologo /EHsc /std:c++17 /MD /O2 ^
    /I "%OPENCV_DIR%\include" ^
    /Fe:robust_face_system.exe ^
    robust_face_system.cpp ^
    /link ^
    /LIBPATH:"%OPENCV_DIR%\x64\vc16\lib" ^
    opencv_world4110.lib

if %ERRORLEVEL% neq 0 (
    echo.
    echo [ERROR] Build failed!
    pause
    exit /b 1
)

echo.
echo ============================================================
echo  Build succeeded!
echo  Output: robust_face_system.exe
echo ============================================================

endlocal
