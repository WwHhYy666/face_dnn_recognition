@echo off
setlocal EnableExtensions EnableDelayedExpansion

rem Build the Haar + SFace face recognition tool with MSVC and OpenCV.
rem
rem Required:
rem   - Visual Studio Build Tools / Community with C++ workload
rem   - CMake in PATH
rem   - OpenCV C++ SDK
rem
rem Set OpenCV_DIR to the directory containing OpenCVConfig.cmake, for example:
rem   set OpenCV_DIR=C:\opencv\build\x64\vc16\lib

set "PROJECT_ROOT=%~dp0.."
pushd "%PROJECT_ROOT%" >nul
set "PROJECT_ROOT=%CD%"

if "%OpenCV_DIR%"=="" (
  if exist "%PROJECT_ROOT%\third-part\opencv\build\x64\vc16\lib\OpenCVConfig.cmake" (
    set "LOCAL_OPENCV_BUILD=%PROJECT_ROOT%\third-part\opencv\build"
    set "OPENCV_JUNCTION=%TEMP%\FaceRecognitionOpenCV-opencv-build"
    if not exist "!OPENCV_JUNCTION!\x64\vc16\lib\OpenCVConfig.cmake" (
      if exist "!OPENCV_JUNCTION!" rmdir "!OPENCV_JUNCTION!"
      mklink /J "!OPENCV_JUNCTION!" "!LOCAL_OPENCV_BUILD!" >nul
    )
    set "OpenCV_DIR=!OPENCV_JUNCTION!\x64\vc16\lib"
  )
)

if "%OpenCV_DIR%"=="" (
  echo ERROR: OpenCV_DIR is not set.
  echo Download/install OpenCV, then run:
  echo   set OpenCV_DIR=C:\path\to\opencv\build\x64\vc16\lib
  echo   scripts\build_msvc.bat
  popd >nul
  exit /b 1
)

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
  for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do (
    set "VSINSTALL=%%i"
  )
)

if defined VSINSTALL (
  call "!VSINSTALL!\VC\Auxiliary\Build\vcvars64.bat"
) else if defined VCToolsInstallDir (
  echo Using existing MSVC developer environment.
) else (
  echo ERROR: Visual Studio C++ build tools were not found.
  echo Install Visual Studio Build Tools with the C++ workload, or run this from a Developer Command Prompt.
  popd >nul
  exit /b 1
)
if errorlevel 1 (
  popd >nul
  exit /b 1
)

set "BUILD_ROOT=%TEMP%\FaceRecognitionOpenCV-build-msvc"

cmake -S "%PROJECT_ROOT%" -B "%BUILD_ROOT%" -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DOpenCV_DIR="%OpenCV_DIR%"
if errorlevel 1 (
  popd >nul
  exit /b 1
)

cmake --build "%BUILD_ROOT%"
if errorlevel 1 (
  popd >nul
  exit /b 1
)

if not exist build-msvc mkdir build-msvc
copy /Y "%BUILD_ROOT%\FaceRecognition.exe" "build-msvc\FaceRecognition.exe" >nul
if errorlevel 1 (
  popd >nul
  exit /b 1
)

echo.
echo Build complete: build-msvc\FaceRecognition.exe
popd >nul
endlocal
