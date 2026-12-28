@echo off
chcp 65001 > nul

:: 保存原路径，并切换到 BAT 所在目录
pushd "%~dp0"

echo ===== CUDA Project Build =====
echo Project Path: %cd%

cmake -S . -B build -G "Visual Studio 17 2022" -A x64

if errorlevel 1 (
    echo CMake configure failed!
    popd
    exit /b 1
)

cmake --build build --config Release --parallel 4

if errorlevel 1 (
    echo Build failed!
    popd
    exit /b 1
)

echo ===== Build Success =====
echo.

:: 恢复原先的工作目录
popd

exit /b 0