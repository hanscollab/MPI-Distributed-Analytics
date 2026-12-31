@echo off
if "%1"=="" (
    echo Error: Please specify the dataset size!
    echo Usage example: run_mpi.bat 10000000
    exit /b
)

echo Launching mpi_analytics.exe with %1 data points across 4 nodes...
mpiexec -host 10.194.12.54 -n 1 -wdir "C:\CSC580" "C:\CSC580\mpi_analytics.exe" %1 : -host 10.194.12.223 -n 1 -wdir "C:\CSC580" "C:\CSC580\mpi_analytics.exe" %1 : -host 10.194.12.37 -n 1 -wdir "C:\CSC580" "C:\CSC580\mpi_analytics.exe" %1 : -host 10.194.12.118 -n 1 -wdir "D:\CSC580" "D:\CSC580\mpi_analytics.exe" %1