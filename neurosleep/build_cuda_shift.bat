@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" > nul
nvcc -O3 -std=c++17 -shared --allow-unsupported-compiler -arch=sm_86 -Xcompiler "/MD /O2" "%~dp0cuda_shift.cu" -o "%~dp0_cuda_shift.dll"
