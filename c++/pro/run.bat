
@echo off

if not exist e:\cuda_study\c++\pro\build\Release\cuda_demo.exe (
    echo Executable not found! Please build first.
    pause
    exit /b 1
)

e:\cuda_study\c++\pro\build\Release\cuda_demo.exe

