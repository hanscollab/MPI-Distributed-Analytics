# Distributed Data Analytics Using MS-MPI (CSC580)

A distributed statistical data analytics pipeline implemented in sequential C++ and parallel C++ using Microsoft MPI (MS-MPI) across 4 physical Windows laptops.

## Group Members (T5CDCS2305B1)
- Auni Nur Farhanis Binti Che Mohd Noor (2024201708) — Master / MPI Coordinator
- Nur Alia Binti Rosli (2024414598) — Data Engineer
- Nur Hidayah Binti Mohd Zulkuply@Mohd Zaki (2024644666) — Experimental Analysis & Report Compilation
- Siti Nur Adlina Binti Mohd Mansor (2024423336) — Algorithm Developer

## Analytical Tasks Implemented
1. Basic Statistics (Mean, Variance, Standard Deviation, Min, Max)
2. Histogram Generation (10 bins)
3. Distributed Sorting
4. Pearson Correlation
5. Moving Average (Window = 5, Halo Exchange)
6. Outlier Detection (Z-score, |z| > 3)

## Compilation & Execution (Windows / MS-MPI)
```cmd
cl /EHsc /O2 sequential_analytics.cpp
cl /EHsc /O2 mpi_analytics.cpp /I "%MSMPI_INC%" /link "%MSMPI_LIB64%\msmpi.lib"
mpiexec -hosts 4 <IP1> 1 <IP2> 1 <IP3> 1 <IP4> 1 -wdir C:\CSC580 mpi_analytics.exe 10000000

## Note on Benchmark Results
The CSV log files (`benchmark_sequential.csv` and `benchmark_mpi.csv`) use append mode (`ios::app`). Therefore, the files in this repository contain additional rows from subsequent live demonstration runs and may differ slightly in exact timing from the specific benchmark snapshot analyzed in the submitted PDF report. All analytical outputs (mean, variance, histogram, Pearson r, moving average, and outlier counts) remain consistent across runs.
