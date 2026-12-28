
@echo off
chcp 65001 > nul

echo ===== CUDA Project Build =====

cmake -S . -B build -G "Visual Studio 17 2022" -A x64

if errorlevel 1 (
    echo CMake configure failed!
    exit /b 1
)

cmake --build build --config Release --parallel 4

if errorlevel 1 (
    echo Build failed!
    exit /b 1
)

echo ===== Build Success =====
echo.

