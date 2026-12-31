#include <mpi.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <cstdlib>
#include <string>

using namespace std;

bool file_exists(const string& name) {
    ifstream f(name.c_str());
    return f.good();
}

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    char processor_name[MPI_MAX_PROCESSOR_NAME];
    int name_len;
    MPI_Get_processor_name(processor_name, &name_len);

    long long N = 10000000;
    int num_bins = 10;
    int window_size = 5;
    double z_threshold = 3.0;

    if (argc >= 2) N = atoll(argv[1]);
    if (argc >= 3) num_bins = atoi(argv[2]);
    if (argc >= 4) window_size = atoi(argv[3]);

    vector<double> full_data, full_col2;
    vector<int> sendcounts(size), displs(size);

    int base_count = (int)(N / size);
    int remainder = (int)(N % size);
    int offset = 0;
    for (int i = 0; i < size; ++i) {
        sendcounts[i] = base_count + (i < remainder ? 1 : 0);
        displs[i] = offset;
        offset += sendcounts[i];
    }

    int local_n = sendcounts[rank];
    vector<double> local_data(local_n);
    vector<double> local_col2(local_n);

    if (rank == 0) {
        full_data.resize(N);
        full_col2.resize(N);
        srand(42);
        for (long long i = 0; i < N; ++i) {
            full_data[i] = ((double)rand() / RAND_MAX) * 10000.0;
            full_col2[i] = 2.5 * full_data[i] + ((double)rand() / RAND_MAX) * 500.0;
        }
        if (N >= 10) {
            full_data[0] = -40000.0;
            full_data[1] = -35000.0;
            full_data[2] = 45000.0;
            full_data[3] = 48000.0;
            full_data[4] = 50000.0;
        }
        cout << "Rank 0 generated " << N << " data points across " << size << " MPI nodes." << endl;
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double total_start = MPI_Wtime();
    double comm_time = 0.0;

    // ================= DATA SCATTER =================
    double t_scatter_start = MPI_Wtime();
    MPI_Scatterv(full_data.data(), sendcounts.data(), displs.data(), MPI_DOUBLE,
                 local_data.data(), local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    MPI_Scatterv(full_col2.data(), sendcounts.data(), displs.data(), MPI_DOUBLE,
                 local_col2.data(), local_n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    double t_scatter_end = MPI_Wtime();
    double scatter_ms = (t_scatter_end - t_scatter_start) * 1000.0;
    comm_time += (t_scatter_end - t_scatter_start);

    cout << "Process " << rank << " (" << processor_name << ") received " << local_n << " data points." << endl;

    // ================= TASK 1: BASIC STATISTICS =================
    double t1_start = MPI_Wtime();
    double local_sum = 0.0, local_min = local_data[0], local_max = local_data[0];
    for (int i = 0; i < local_n; ++i) {
        local_sum += local_data[i];
        if (local_data[i] < local_min) local_min = local_data[i];
        if (local_data[i] > local_max) local_max = local_data[i];
    }

    double tc_start = MPI_Wtime();
    double global_sum = 0.0, global_min = 0.0, global_max = 0.0;
    MPI_Allreduce(&local_sum, &global_sum, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(&local_min, &global_min, 1, MPI_DOUBLE, MPI_MIN, MPI_COMM_WORLD);
    MPI_Allreduce(&local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
    comm_time += (MPI_Wtime() - tc_start);

    double global_mean = global_sum / N;
    double local_sq_diff = 0.0;
    for (int i = 0; i < local_n; ++i) {
        double d = local_data[i] - global_mean;
        local_sq_diff += d * d;
    }

    tc_start = MPI_Wtime();
    double global_sq_diff = 0.0;
    MPI_Allreduce(&local_sq_diff, &global_sq_diff, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    comm_time += (MPI_Wtime() - tc_start);

    double global_var = global_sq_diff / N;
    double global_std = sqrt(global_var);
    double stats_ms = (MPI_Wtime() - t1_start) * 1000.0;

    // ================= TASK 2: HISTOGRAM =================
    double t2_start = MPI_Wtime();
    vector<long long> local_hist(num_bins, 0), global_hist(num_bins, 0);
    double range = global_max - global_min;
    if (range == 0.0) range = 1.0;
    for (int i = 0; i < local_n; ++i) {
        int bin = (int)(((local_data[i] - global_min) / range) * num_bins);
        if (bin >= num_bins) bin = num_bins - 1;
        if (bin < 0) bin = 0;
        local_hist[bin]++;
    }

    tc_start = MPI_Wtime();
    MPI_Reduce(local_hist.data(), global_hist.data(), num_bins, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    comm_time += (MPI_Wtime() - tc_start);
    double hist_ms = (MPI_Wtime() - t2_start) * 1000.0;

    // ================= TASK 3: DISTRIBUTED SORTING =================
    double t3_start = MPI_Wtime();
    vector<double> local_sorted = local_data;
    sort(local_sorted.begin(), local_sorted.end());

    vector<double> gathered_sorted;
    if (rank == 0) gathered_sorted.resize(N);

    tc_start = MPI_Wtime();
    MPI_Gatherv(local_sorted.data(), local_n, MPI_DOUBLE,
                gathered_sorted.data(), sendcounts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    comm_time += (MPI_Wtime() - tc_start);

    bool is_sorted = true;
    if (rank == 0 && size > 1) {
        // K-way merge 
        int current_end = sendcounts[0];
        for (int i = 1; i < size; ++i) {
            int next_end = current_end + sendcounts[i];
            inplace_merge(gathered_sorted.begin(), gathered_sorted.begin() + current_end,
                          gathered_sorted.begin() + next_end);
            current_end = next_end;
        }
        is_sorted = is_sorted_until(gathered_sorted.begin(), gathered_sorted.end()) == gathered_sorted.end();
    }
    double sort_ms = (MPI_Wtime() - t3_start) * 1000.0;

    // ================= TASK 4: PEARSON CORRELATION =================
    double t4_start = MPI_Wtime();
    double local_sum_x = local_sum, local_sum_y = 0.0;
    for (int i = 0; i < local_n; ++i) local_sum_y += local_col2[i];

    tc_start = MPI_Wtime();
    double global_sum_y = 0.0;
    MPI_Allreduce(&local_sum_y, &global_sum_y, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
    comm_time += (MPI_Wtime() - tc_start);

    double mean_x = global_mean;
    double mean_y = global_sum_y / N;
    double local_num = 0.0, local_den_x = 0.0, local_den_y = 0.0;
    for (int i = 0; i < local_n; ++i) {
        double dx = local_data[i] - mean_x;
        double dy = local_col2[i] - mean_y;
        local_num += dx * dy;
        local_den_x += dx * dx;
        local_den_y += dy * dy;
    }

    tc_start = MPI_Wtime();
    double global_num = 0.0, global_den_x = 0.0, global_den_y = 0.0;
    MPI_Reduce(&local_num, &global_num, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_den_x, &global_den_x, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    MPI_Reduce(&local_den_y, &global_den_y, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    comm_time += (MPI_Wtime() - tc_start);

    double pearson_r = 0.0;
    if (rank == 0) pearson_r = global_num / sqrt(global_den_x * global_den_y);
    double corr_ms = (MPI_Wtime() - t4_start) * 1000.0;

    // ================= TASK 5: MOVING AVERAGE (HALO EXCHANGE) =================
    double t5_start = MPI_Wtime();
    int halo = window_size - 1;
    vector<double> halo_buf(halo, 0.0);

    // Each rank sends the first `halo` element to the preceding rank for accurate boundary calculations.
    tc_start = MPI_Wtime();
    if (rank > 0 && local_n >= halo) {
        MPI_Send(local_data.data(), halo, MPI_DOUBLE, rank - 1, 0, MPI_COMM_WORLD);
    }
    if (rank < size - 1 && sendcounts[rank + 1] >= halo) {
        MPI_Recv(halo_buf.data(), halo, MPI_DOUBLE, rank + 1, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }
    comm_time += (MPI_Wtime() - tc_start);

    int ext_len = (rank < size - 1) ? (local_n + halo) : local_n;
    vector<double> ext_data(ext_len);
    copy(local_data.begin(), local_data.end(), ext_data.begin());
    if (rank < size - 1) copy(halo_buf.begin(), halo_buf.end(), ext_data.begin() + local_n);

    int local_ma_count = (ext_len >= window_size) ? (ext_len - window_size + 1) : 0;
    vector<double> local_ma(local_ma_count);
    if (local_ma_count > 0) {
        double w_sum = 0.0;
        for (int i = 0; i < window_size; ++i) w_sum += ext_data[i];
        local_ma[0] = w_sum / window_size;
        for (int i = 1; i < local_ma_count; ++i) {
            w_sum += ext_data[i + window_size - 1] - ext_data[i - 1];
            local_ma[i] = w_sum / window_size;
        }
    }

    tc_start = MPI_Wtime();
    long long local_ma_ll = local_ma_count, global_ma_count = 0;
    MPI_Reduce(&local_ma_ll, &global_ma_count, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    comm_time += (MPI_Wtime() - tc_start);
    double ma_ms = (MPI_Wtime() - t5_start) * 1000.0;

    // ================= TASK 6: OUTLIER DETECTION (Z-SCORE) =================
    double t6_start = MPI_Wtime();
    long long local_outliers = 0, global_outliers = 0;
    if (global_std > 0.0) {
        for (int i = 0; i < local_n; ++i) {
            double z = fabs((local_data[i] - global_mean) / global_std);
            if (z > z_threshold) local_outliers++;
        }
    }

    tc_start = MPI_Wtime();
    MPI_Reduce(&local_outliers, &global_outliers, 1, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);
    comm_time += (MPI_Wtime() - tc_start);
    double outlier_ms = (MPI_Wtime() - t6_start) * 1000.0;

    MPI_Barrier(MPI_COMM_WORLD);
    double total_ms = (MPI_Wtime() - total_start) * 1000.0;
    double comm_ms = comm_time * 1000.0;
    double compute_ms = total_ms - comm_ms;
    if (compute_ms < 0.0) compute_ms = 0.0;

    if (rank == 0) {
        cout << fixed << setprecision(4);
        cout << "\n===== MPI BASIC STATISTICS =====" << endl;
        cout << "Mean               : " << global_mean << endl;
        cout << "Variance           : " << global_var << endl;
        cout << "Standard Deviation : " << global_std << endl;
        cout << "Minimum            : " << global_min << endl;
        cout << "Maximum            : " << global_max << endl;

        cout << "\n===== MPI HISTOGRAM =====" << endl;
        long long total_freq = 0;
        for (int i = 0; i < num_bins; ++i) {
            cout << "Bin " << (i + 1) << ": " << global_hist[i] << endl;
            total_freq += global_hist[i];
        }
        cout << "Total Frequency: " << total_freq << endl;

        cout << "\n===== MPI DISTRIBUTED SORTING =====" << endl;
        cout << "Total sorted data        : " << N << endl;
        cout << "Is data sorted correctly : " << (is_sorted ? "YES" : "NO") << endl;

        cout << "\n===== MPI PEARSON CORRELATION =====" << endl;
        cout << "Pearson r : " << pearson_r << endl;

        cout << "\n===== MPI MOVING AVERAGE =====" << endl;
        cout << "Window Size : " << window_size << " | Total Outputs : " << global_ma_count << endl;

        cout << "\n===== MPI OUTLIER DETECTION (Z-SCORE) =====" << endl;
        cout << "Threshold (|Z| > " << z_threshold << ") | Outliers Found : " << global_outliers << endl;

        cout << fixed << setprecision(2);
        cout << "\n===== MPI EXECUTION TIME BREAKDOWN (ms) =====" << endl;
        cout << "Data Scatter Time    : " << scatter_ms << " ms" << endl;
        cout << "Task 1 (Basic Stats) : " << stats_ms << " ms" << endl;
        cout << "Task 2 (Histogram)   : " << hist_ms << " ms" << endl;
        cout << "Task 3 (Sorting)     : " << sort_ms << " ms" << endl;
        cout << "Task 4 (Correlation) : " << corr_ms << " ms" << endl;
        cout << "Task 5 (Moving Avg)  : " << ma_ms << " ms" << endl;
        cout << "Task 6 (Outliers)    : " << outlier_ms << " ms" << endl;
        cout << "Pure Computation     : " << compute_ms << " ms" << endl;
        cout << "MPI Comm Overhead    : " << comm_ms << " ms" << endl;
        cout << "Total Execution Time : " << total_ms << " ms" << endl;

        // ================= SIMPAN KE CSV =================
        string csv_file = "benchmark_mpi.csv";
        bool exists = file_exists(csv_file);
        ofstream csv(csv_file, ios::app);
        if (csv.is_open()) {
            if (!exists) {
                csv << "Mode,Nodes,Dataset_Size,Scatter_ms,Stats_ms,Histogram_ms,Sort_ms,Correlation_ms,MovingAvg_ms,Outlier_ms,Compute_ms,Comm_ms,Total_ms\n";
            }
            csv << "MPI," << size << "," << N << ","
                << fixed << setprecision(4)
                << scatter_ms << "," << stats_ms << "," << hist_ms << "," << sort_ms << ","
                << corr_ms << "," << ma_ms << "," << outlier_ms << ","
                << compute_ms << "," << comm_ms << "," << total_ms << "\n";
            csv.close();
            cout << "\n[Saved to " << csv_file << "]" << endl;
        }
    }

    MPI_Finalize();
    return 0;
}