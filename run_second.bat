@echo off
setlocal
cd /d "%~dp0"

rem Set up Visual C++ 2022 toolset (MSVC 14.33)
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" -vcvars_ver=14.33
if errorlevel 1 goto :error

rem CUDA Toolkit is installed in D:\Cube
set "PATH=D:\Cube\bin;%PATH%"

if not exist "main.cu" (
    echo ERROR: main.cu not found in %CD%
    exit /b 1
)

rem Compile the CUDA program for GeForce RTX 3050 Laptop GPU
"D:\Cube\bin\nvcc.exe" -ccbin "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Tools\MSVC\14.33.31629\bin\Hostx64\x64" -arch=sm_86 matrix.cu -o THU_04.exe
if errorlevel 1 goto :error

rem Run only if compilation succeeded
THU_04.exe
exit /b %ERRORLEVEL%

:error
echo ERROR: CUDA build failed.
exit /b 1
