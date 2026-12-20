@echo off
REM Build helper for Zed tasks: sets up the MSVC environment, configures
REM CMake with the NMake generator if needed, then runs nmake.
REM
REM Usage:
REM   .zed\build.cmd                 -> configure (if needed) + nmake
REM   .zed\build.cmd test_solver     -> configure (if needed) + nmake test_solver
REM   .zed\build.cmd configure       -> (re)configure only
REM   .zed\build.cmd clean           -> nmake clean
REM   .zed\build.cmd test            -> ctest
setlocal

set "ROOT=%~dp0.."
set "BUILD=%ROOT%\build"

REM Locate the newest Visual Studio / Build Tools install that has MSVC.
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" (
    echo [build.cmd] vswhere.exe not found; is Visual Studio installed? 1>&2
    exit /b 1
)
set "VSINSTALL="
for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VSINSTALL=%%i"
if not defined VSINSTALL (
    echo [build.cmd] Could not find an MSVC toolset. 1>&2
    exit /b 1
)

call "%VSINSTALL%\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1

if /i "%~1"=="configure" goto configure
if /i "%~1"=="clean" goto clean
if /i "%~1"=="test" goto test

:ensure_configured
if not exist "%BUILD%\Makefile" (
    cmake -S "%ROOT%" -B "%BUILD%" -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Debug
    if errorlevel 1 exit /b 1
)

cd /d "%BUILD%"
nmake /NOLOGO %*
exit /b %errorlevel%

:configure
cmake -S "%ROOT%" -B "%BUILD%" -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Debug
exit /b %errorlevel%

:clean
if exist "%BUILD%\Makefile" (
    cd /d "%BUILD%"
    nmake /NOLOGO clean
)
exit /b %errorlevel%

:test
if not exist "%BUILD%\Makefile" (
    cmake -S "%ROOT%" -B "%BUILD%" -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Debug
    if errorlevel 1 exit /b 1
)
cd /d "%BUILD%"
ctest --output-on-failure
exit /b %errorlevel%
