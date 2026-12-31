#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <cstdlib>
#include <string>

using namespace std;
using namespace std::chrono;

bool file_exists(const string& name) {
    ifstream f(name.c_str());
    return f.good();
}

int main(int argc, char* argv[]) {
    long long N = 10000000; // Default: 10 juta data points
    int num_bins = 10;
    int window_size = 5;
    double z_threshold = 3.0;

    if (argc >= 2) N = atoll(argv[1]);
    if (argc >= 3) num_bins = atoi(argv[2]);
    if (argc >= 4) window_size = atoi(argv[3]);

    cout << "Generating " << N << " synthetic data points (2 columns)..." << endl;
    srand(42);
    vector<double> data(N);
    vector<double> col2(N);

    for (long long i = 0; i < N; ++i) {
        data[i] = ((double)rand() / RAND_MAX) * 10000.0;
        // Kolum kedua berkorelasi dengan sedikit noise untuk Task 4 (Pearson Correlation)
        col2[i] = 2.5 * data[i] + ((double)rand() / RAND_MAX) * 500.0;
    }

    // Suntik outliers ekstrem supaya Task 6 (Z-score) dapat mengesan nilai ekstrem
    if (N >= 10) {
        data[0] = -40000.0;
        data[1] = -35000.0;
        data[2] = 45000.0;
        data[3] = 48000.0;
        data[4] = 50000.0;
    }

    // ================= TASK 1: BASIC STATISTICS =================
    auto t1_start = high_resolution_clock::now();
    double sum = 0.0, min_val = data[0], max_val = data[0];
    for (long long i = 0; i < N; ++i) {
        sum += data[i];
        if (data[i] < min_val) min_val = data[i];
        if (data[i] > max_val) max_val = data[i];
    }
    double mean = sum / N;

    double sq_diff_sum = 0.0;
    for (long long i = 0; i < N; ++i) {
        double diff = data[i] - mean;
        sq_diff_sum += diff * diff;
    }
    double variance = sq_diff_sum / N;
    double std_dev = sqrt(variance);
    auto t1_end = high_resolution_clock::now();
    double stats_ms = duration<double, milli>(t1_end - t1_start).count();

    // ================= TASK 2: HISTOGRAM =================
    auto t2_start = high_resolution_clock::now();
    vector<long long> histogram(num_bins, 0);
    double range = max_val - min_val;
    if (range == 0.0) range = 1.0;
    for (long long i = 0; i < N; ++i) {
        int bin = (int)(((data[i] - min_val) / range) * num_bins);
        if (bin >= num_bins) bin = num_bins - 1;
        if (bin < 0) bin = 0;
        histogram[bin]++;
    }
    auto t2_end = high_resolution_clock::now();
    double hist_ms = duration<double, milli>(t2_end - t2_start).count();

    // ================= TASK 3: SORTING =================
    vector<double> sorted_data = data;
    auto t3_start = high_resolution_clock::now();
    sort(sorted_data.begin(), sorted_data.end());
    auto t3_end = high_resolution_clock::now();
    double sort_ms = duration<double, milli>(t3_end - t3_start).count();

    bool is_sorted = is_sorted_until(sorted_data.begin(), sorted_data.end()) == sorted_data.end();

    // ================= TASK 4: PEARSON CORRELATION =================
    auto t4_start = high_resolution_clock::now();
    double sum_x = 0.0, sum_y = 0.0;
    for (long long i = 0; i < N; ++i) {
        sum_x += data[i];
        sum_y += col2[i];
    }
    double mean_x = sum_x / N;
    double mean_y = sum_y / N;
    double num = 0.0, den_x = 0.0, den_y = 0.0;
    for (long long i = 0; i < N; ++i) {
        double dx = data[i] - mean_x;
        double dy = col2[i] - mean_y;
        num += dx * dy;
        den_x += dx * dx;
        den_y += dy * dy;
    }
    double pearson_r = num / sqrt(den_x * den_y);
    auto t4_end = high_resolution_clock::now();
    double corr_ms = duration<double, milli>(t4_end - t4_start).count();

    // ================= TASK 5: MOVING AVERAGE =================
    auto t5_start = high_resolution_clock::now();
    long long ma_size = (N >= window_size) ? (N - window_size + 1) : 0;
    vector<double> moving_avg(ma_size);
    if (ma_size > 0) {
        double w_sum = 0.0;
        for (int i = 0; i < window_size; ++i) w_sum += data[i];
        moving_avg[0] = w_sum / window_size;
        for (long long i = 1; i < ma_size; ++i) {
            w_sum += data[i + window_size - 1] - data[i - 1];
            moving_avg[i] = w_sum / window_size;
        }
    }
    auto t5_end = high_resolution_clock::now();
    double ma_ms = duration<double, milli>(t5_end - t5_start).count();

    // ================= TASK 6: OUTLIER DETECTION (Z-SCORE) =================
    auto t6_start = high_resolution_clock::now();
    long long outlier_count = 0;
    if (std_dev > 0.0) {
        for (long long i = 0; i < N; ++i) {
            double z = fabs((data[i] - mean) / std_dev);
            if (z > z_threshold) {
                outlier_count++;
            }
        }
    }
    auto t6_end = high_resolution_clock::now();
    double outlier_ms = duration<double, milli>(t6_end - t6_start).count();

    double total_ms = stats_ms + hist_ms + sort_ms + corr_ms + ma_ms + outlier_ms;

    // ================= DISPLAY OUTPUT =================
    cout << fixed << setprecision(4);
    cout << "\n===== SEQUENTIAL BASIC STATISTICS =====" << endl;
    cout << "Mean               : " << mean << endl;
    cout << "Variance           : " << variance << endl;
    cout << "Standard Deviation : " << std_dev << endl;
    cout << "Minimum            : " << min_val << endl;
    cout << "Maximum            : " << max_val << endl;

    cout << "\n===== SEQUENTIAL HISTOGRAM =====" << endl;
    long long total_freq = 0;
    for (int i = 0; i < num_bins; ++i) {
        cout << "Bin " << (i + 1) << ": " << histogram[i] << endl;
        total_freq += histogram[i];
    }
    cout << "Total Frequency: " << total_freq << endl;

    cout << "\n===== SEQUENTIAL SORTING =====" << endl;
    cout << "Total sorted data        : " << N << endl;
    cout << "Is data sorted correctly : " << (is_sorted ? "YES" : "NO") << endl;

    cout << "\n===== SEQUENTIAL PEARSON CORRELATION =====" << endl;
    cout << "Pearson r : " << pearson_r << endl;

    cout << "\n===== SEQUENTIAL MOVING AVERAGE =====" << endl;
    cout << "Window Size : " << window_size << " | Total Outputs : " << ma_size << endl;
    if (ma_size > 0) cout << "First MA    : " << moving_avg[0] << " | Last MA : " << moving_avg[ma_size - 1] << endl;

    cout << "\n===== SEQUENTIAL OUTLIER DETECTION (Z-SCORE) =====" << endl;
    cout << "Threshold (|Z| > " << z_threshold << ") | Outliers Found : " << outlier_count << endl;

    cout << fixed << setprecision(2);
    cout << "\n===== EXECUTION TIME BREAKDOWN (ms) =====" << endl;
    cout << "Task 1 (Basic Stats)   : " << stats_ms << " ms" << endl;
    cout << "Task 2 (Histogram)     : " << hist_ms << " ms" << endl;
    cout << "Task 3 (Sorting)       : " << sort_ms << " ms" << endl;
    cout << "Task 4 (Correlation)   : " << corr_ms << " ms" << endl;
    cout << "Task 5 (Moving Avg)    : " << ma_ms << " ms" << endl;
    cout << "Task 6 (Outliers)      : " << outlier_ms << " ms" << endl;
    cout << "Total Execution Time   : " << total_ms << " ms" << endl;

    // ================= SAVE TO CSV =================
    string csv_file = "benchmark_sequential.csv";
    bool exists = file_exists(csv_file);
    ofstream csv(csv_file, ios::app);
    if (csv.is_open()) {
        if (!exists) {
            csv << "Mode,Nodes,Dataset_Size,Stats_ms,Histogram_ms,Sort_ms,Correlation_ms,MovingAvg_ms,Outlier_ms,Total_ms\n";
        }
        csv << "Sequential,1," << N << ","
            << fixed << setprecision(4)
            << stats_ms << "," << hist_ms << "," << sort_ms << ","
            << corr_ms << "," << ma_ms << "," << outlier_ms << "," << total_ms << "\n";
        csv.close();
        cout << "\n[Saved to " << csv_file << "]" << endl;
    }

    return 0;
}