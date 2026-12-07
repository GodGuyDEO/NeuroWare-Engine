@echo off
REM Build and run the engine core test with MSVC.
REM
REM   build_win.bat [model.gguf]
REM
REM The engine needs no GL headers at compile time, but it does need the C++
REM toolchain and the Windows SDK. Set VCVARS to vcvars64.bat if it is not in
REM one of the standard install locations.
REM
REM NOTE: this file has CRLF line endings; keep them if you edit it.

setlocal
if "%VCVARS%"=="" goto :find_vcvars
goto :have_vcvars

:find_vcvars
if exist "C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set VCVARS=C:\BuildTools\VC\Auxiliary\Build\vcvars64.bat
if exist "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat
if exist "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" set VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat
if exist "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat" set VCVARS=C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat
if "%VCVARS%"=="" goto :no_vcvars

:have_vcvars
call "%VCVARS%" >nul 2>&1
if errorlevel 1 goto :vcvars_failed

set HERE=%~dp0
if "%OBJDIR%"=="" set OBJDIR=%TEMP%\nw-build
if not exist "%OBJDIR%" mkdir "%OBJDIR%"

cl /nologo /std:c++17 /O2 /EHsc /D_CRT_SECURE_NO_WARNINGS /I "%HERE%" "%HERE%engine.cpp" "%HERE%test_core.cpp" /Fe:"%OBJDIR%\nw-test-core.exe" /Fo:"%OBJDIR%\\" /link gdi32.lib user32.lib advapi32.lib
if errorlevel 1 exit /b %ERRORLEVEL%

"%OBJDIR%\nw-test-core.exe" %*
exit /b %ERRORLEVEL%

:no_vcvars
echo No vcvars64.bat found. Set the VCVARS environment variable to its path.
exit /b 1

:vcvars_failed
echo vcvars64 failed
exit /b 1
