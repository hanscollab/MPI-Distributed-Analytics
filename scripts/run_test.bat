@echo off
echo Running 4-node MS-MPI cluster connectivity test...
mpiexec -host 10.194.12.54 -n 1 -wdir "C:\CSC580" "C:\CSC580\test_mpi.exe" : -host 10.194.12.223 -n 1 -wdir "C:\CSC580" "C:\CSC580\test_mpi.exe" : -host 10.194.12.37 -n 1 -wdir "C:\CSC580" "C:\CSC580\test_mpi.exe" : -host 10.194.12.118 -n 1 -wdir "D:\CSC580" "D:\CSC580\test_mpi.exe"
pause