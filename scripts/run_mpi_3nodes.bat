@echo off
if "%1"=="" (
    echo Error: Please specify dataset size! Example: run_mpi_3nodes.bat 10000000
    exit /b
)
echo [EXP-5] Launching mpi_analytics.exe with %1 data points on 3 NODES...
mpiexec -host 10.194.12.54 -n 1 -wdir "C:\CSC580" "C:\CSC580\mpi_analytics.exe" %1 : -host 10.194.12.223 -n 1 -wdir "C:\CSC580" "C:\CSC580\mpi_analytics.exe" %1 : -host 10.194.12.37 -n 1 -wdir "C:\CSC580" "C:\CSC580\mpi_analytics.exe" %1