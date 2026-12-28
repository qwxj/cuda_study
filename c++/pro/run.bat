
@echo off

if not exist build\Release\cuda_demo.exe (
    echo Executable not found! Please build first.
    pause
    exit /b 1
)

build\Release\cuda_demo.exe

