#ifndef DATA_ENGINE_HPP
#define DATA_ENGINE_HPP

#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <algorithm>
#include <iomanip>
#include <string>

namespace DataEngine {

    struct Dataset {
        std::vector<double> col_x;
        std::vector<double> col_y;
    };

    struct AnalyticsResult {
        double mean_x;
        double variance_x;
        double std_dev_x;
        double min_x;
        double max_x;
        double pearson_corr;
        size_t outlier_count;
    };

    // 1. SYNTHETIC DATA GENERATOR (Fixed seed = 42)
    inline Dataset generate_synthetic_data(size_t N, uint64_t seed = 42) {
        Dataset data;
        data.col_x.resize(N);
        data.col_y.resize(N);

        std::mt19937_64 rng(seed);
        std::uniform_real_distribution<double> dist(0.0, 10000.0);
        std::normal_distribution<double> noise(0.0, 500.0);

        for (size_t i = 0; i < N; ++i) {
            double x = dist(rng);
            data.col_x[i] = x;
            data.col_y[i] = 0.75 * x + 1000.0 + noise(rng);
        }

        // Inject 5 extreme outlier values at fixed indices for Task 6 validation
        if (N >= 1000) {
            data.col_x[10]  = 45000.0;
            data.col_x[100] = -35000.0;
            data.col_x[250] = 50000.0;
            data.col_x[500] = -40000.0;
            data.col_x[999] = 48000.0;
        }

        return data;
    }

    // 2. DATA PARTITIONING STRATEGY (Offsets for MPI_Scatterv)
    inline void compute_partition_offsets(size_t N, int num_procs, 
                                          std::vector<int>& sendcounts, 
                                          std::vector<int>& displs) {
        sendcounts.resize(num_procs);
        displs.resize(num_procs);

        int base_count = static_cast<int>(N / num_procs);
        int remainder  = static_cast<int>(N % num_procs);

        int current_displ = 0;
        for (int i = 0; i < num_procs; ++i) {
            sendcounts[i] = base_count + (i < remainder ? 1 : 0);
            displs[i] = current_displ;
            current_displ += sendcounts[i];
        }
    }

    // 3. DATA VALIDATION FRAMEWORK
    inline bool validate_results(const AnalyticsResult& seq, 
                                 const AnalyticsResult& mpi, 
                                 double tolerance = 1e-5) {
        auto check = [&](const std::string& metric, double v_seq, double v_mpi) {
            double diff = std::abs(v_seq - v_mpi);
            bool pass = diff <= tolerance;
            std::cout << std::left << std::setw(20) << metric
                      << " | Seq: " << std::setw(14) << std::fixed << std::setprecision(4) << v_seq
                      << " | MPI: " << std::setw(14) << v_mpi
                      << " | Diff: " << std::scientific << std::setprecision(2) << diff
                      << " | Status: " << (pass ? "[PASS]" : "[FAIL]") << "\n";
            return pass;
        };

        std::cout << "\n================ DATA VALIDATION REPORT ================\n";
        bool all_pass = true;
        all_pass &= check("Mean (col_x)", seq.mean_x, mpi.mean_x);
        all_pass &= check("Variance (col_x)", seq.variance_x, mpi.variance_x);
        all_pass &= check("Std Dev (col_x)", seq.std_dev_x, mpi.std_dev_x);
        all_pass &= check("Min (col_x)", seq.min_x, mpi.min_x);
        all_pass &= check("Max (col_x)", seq.max_x, mpi.max_x);
        all_pass &= check("Pearson Corr", seq.pearson_corr, mpi.pearson_corr);
        
        bool outlier_pass = (seq.outlier_count == mpi.outlier_count);
        std::cout << std::left << std::setw(20) << "Outlier Count"
                  << " | Seq: " << std::setw(14) << seq.outlier_count
                  << " | MPI: " << std::setw(14) << mpi.outlier_count
                  << " | Diff: " << std::abs((long long)seq.outlier_count - (long long)mpi.outlier_count)
                  << " | Status: " << (outlier_pass ? "[PASS]" : "[FAIL]") << "\n";
        all_pass &= outlier_pass;

        std::cout << "========================================================\n";
        return all_pass;
    }

    // 4. SORTING VALIDATION
    inline bool verify_sorted(const std::vector<double>& arr) {
        return std::is_sorted(arr.begin(), arr.end());
    }

} // namespace DataEngine

#endif // DATA_ENGINE_HPP