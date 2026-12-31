import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================================================================
# CSC580 PERFORMANCE ANALYST SCRIPT (FIXED & POLISHED)
# ============================================================================

SEQ_CSV = "benchmark_sequential.csv"
MPI_CSV = "benchmark_mpi.csv"

def fmt_size(n):
    n = int(n)
    if n >= 1_000_000:
        return f"{n // 1_000_000}M"
    elif n >= 1_000:
        return f"{n // 1_000}K"
    return str(n)

# Load latest run for each configuration
df_seq = pd.read_csv(SEQ_CSV).drop_duplicates(subset=["Dataset_Size"], keep="last")
df_mpi = pd.read_csv(MPI_CSV).drop_duplicates(subset=["Nodes", "Dataset_Size"], keep="last")

tasks = ["Stats_ms", "Histogram_ms", "Sort_ms", "Correlation_ms", "MovingAvg_ms", "Outlier_ms"]
task_labels = ["Basic Stats", "Histogram", "Sorting", "Correlation", "Moving Avg", "Outliers"]

mpi_4 = df_mpi[df_mpi["Nodes"] == 4].sort_values("Dataset_Size")
seq_sorted = df_seq.sort_values("Dataset_Size")

med_seq = seq_sorted[seq_sorted["Dataset_Size"] == 10000000].iloc[0]
med_mpi = mpi_4[mpi_4["Dataset_Size"] == 10000000].iloc[0]

# ============================================================================
# PRINT CALCULATED METRICS FOR REPORT TABLES (EXP-1 to EXP-5)
# ============================================================================
print("\n==================== EXP-1 & EXP-2: SCALABILITY & METRICS ====================")
summary_rows = []
for _, m_row in mpi_4.iterrows():
    n_size = int(m_row["Dataset_Size"])
    s_row = seq_sorted[seq_sorted["Dataset_Size"] == n_size].iloc[0]
    t_seq = s_row["Total_ms"]
    t_par = m_row["Total_ms"]
    t_comp = m_row["Compute_ms"]
    P = 4

    speedup_total = t_seq / t_par
    efficiency_total = (speedup_total / P) * 100.0
    speedup_comp = t_seq / t_comp
    efficiency_comp = (speedup_comp / P) * 100.0
    overhead = (P * t_par) - t_seq
    f_serial = m_row["Comm_ms"] / t_par
    amdahl_max = 1.0 / (f_serial + (1.0 - f_serial) / P)

    summary_rows.append({
        "Dataset_Size": n_size,
        "Size_Label": fmt_size(n_size),
        "T_seq (ms)": round(t_seq, 2),
        "T_comp (ms)": round(t_comp, 2),
        "T_par_Total (ms)": round(t_par, 2),
        "Speedup_Total": round(speedup_total, 4),
        "Speedup_Compute": round(speedup_comp, 2),
        "Eff_Total (%)": round(efficiency_total, 2),
        "Eff_Compute (%)": round(efficiency_comp, 2),
        "Overhead (ms)": round(overhead, 2),
        "Serial_Frac (f)": round(f_serial, 3),
        "Amdahl_Max_S": round(amdahl_max, 2)
    })

df_summary = pd.DataFrame(summary_rows)
print(df_summary.to_string(index=False))
df_summary.to_csv("calculated_metrics_summary.csv", index=False)

print("\n==================== EXP-3 & EXP-4: TASK-LEVEL METRICS (10M) ====================")
task_rows = []
for col, label in zip(tasks, task_labels):
    ts = med_seq[col]
    tp = med_mpi[col]
    sp = ts / tp
    ef = (sp / 4.0) * 100.0
    task_rows.append({
        "Task": label,
        "Seq (ms)": round(ts, 2),
        "MPI 4-Nodes (ms)": round(tp, 2),
        "Speedup": round(sp, 2),
        "Efficiency (%)": round(ef, 2)
    })
df_tasks = pd.DataFrame(task_rows)
print(df_tasks.to_string(index=False))
df_tasks.to_csv("task_level_metrics.csv", index=False)

# ============================================================================
# GENERATE ALL 5 REQUIRED CHARTS (300 DPI PNG)
# ============================================================================
plt.style.use("seaborn-v0_8-whitegrid")

# CHART 1: Execution Time Comparison (Sequential vs MPI) - Log Scale for clarity
x = np.arange(len(task_labels))
width = 0.36
fig, ax = plt.subplots(figsize=(10, 5.5))
b1 = ax.bar(x - width/2, df_tasks["Seq (ms)"], width, label="Sequential (1 Node)", color="#4C72B0")
b2 = ax.bar(x + width/2, df_tasks["MPI 4-Nodes (ms)"], width, label="MPI Parallel (4 Nodes)", color="#DD8452")
ax.set_yscale("log")
ax.set_ylabel("Execution Time (ms - Log Scale)")
ax.set_title("Chart 1: Execution Time Comparison per Analytical Task (N = 10,000,000)")
ax.set_xticks(x)
ax.set_xticklabels(task_labels)
ax.legend()
ax.bar_label(b1, fmt="%.1f", padding=3, fontsize=8)
ax.bar_label(b2, fmt="%.1f", padding=3, fontsize=8)
plt.tight_layout()
plt.savefig("chart1_execution_comparison.png", dpi=300)
plt.close()

# CHART 2: Scalability Test - Speedup vs Dataset Size (Compute vs End-to-End)
fig, ax = plt.subplots(figsize=(9, 5.2))
size_labels = df_summary["Size_Label"].tolist()
ax.plot(size_labels, df_summary["Speedup_Compute"], marker="o", linewidth=2.5, markersize=8,
        color="#2A9D8F", label="Pure Computation Speedup (4 Nodes)")
ax.plot(size_labels, df_summary["Speedup_Total"], marker="s", linewidth=2, markersize=6,
        color="#1D3557", linestyle="-.", label="End-to-End Speedup (Incl. Wi-Fi Comm)")
ax.axhline(y=4.0, color="#E76F51", linestyle="--", linewidth=1.5, label="Ideal Linear Speedup (4.0x)")

for i, txt in enumerate(df_summary["Speedup_Compute"]):
    ax.annotate(f"{txt:.2f}x", (size_labels[i], txt), textcoords="offset points", xytext=(0, 8), ha="center", fontweight="bold", color="#2A9D8F")
ax.set_xlabel("Dataset Size (Data Points)")
ax.set_ylabel("Speedup (S = T_seq / T_par)")
ax.set_title("Chart 2: Scalability Test - Speedup vs. Dataset Size (EXP-2)")
ax.set_ylim(0, 4.6)
ax.legend()
plt.tight_layout()
plt.savefig("chart2_speedup_vs_size.png", dpi=300)
plt.close()

# CHART 3: Grouped Bar Chart - Task-Level Time Breakdown Across Dataset Sizes (EXP-3)
fig, ax = plt.subplots(figsize=(11, 5.5))
n_groups = len(mpi_4)
w = 0.8 / n_groups
x = np.arange(len(task_labels))
for idx, (_, row) in enumerate(mpi_4.iterrows()):
    n_lbl = f"{fmt_size(row['Dataset_Size'])} Records"
    vals = [row[t] for t in tasks]
    offset = (idx - (n_groups - 1) / 2) * w
    ax.bar(x + offset, vals, w, label=n_lbl)
ax.set_yscale("log")
ax.set_ylabel("MPI Execution Time (ms - Log Scale)")
ax.set_title("Chart 3: MPI Task-Level Time Breakdown Across Dataset Scales (4 Nodes)")
ax.set_xticks(x)
ax.set_xticklabels(task_labels)
ax.legend()
plt.tight_layout()
plt.savefig("chart3_mpi_task_breakdown.png", dpi=300)
plt.close()

# CHART 4: Parallel Efficiency (%) per Task (Y-limit raised so 119.1% isn't clipped)
fig, ax = plt.subplots(figsize=(9.5, 5.2))
colors = ["#264653" if e >= 70 else "#E9C46A" if e >= 50 else "#E76F51" for e in df_tasks["Efficiency (%)"]]
bars = ax.bar(task_labels, df_tasks["Efficiency (%)"], color=colors, width=0.5)
ax.axhline(y=100, color="gray", linestyle="--", linewidth=1, label="Ideal Efficiency (100%)")
ax.set_ylabel("Parallel Efficiency (%)")
ax.set_title("Chart 4: Parallel Efficiency per Analytical Task (P = 4 Nodes, N = 10M)")
ax.set_ylim(0, max(140, df_tasks["Efficiency (%)"].max() + 18))
ax.bar_label(bars, fmt="%.1f%%", padding=3, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig("chart4_parallel_efficiency.png", dpi=300)
plt.close()

# CHART 5: Amdahl's Law Overlay - Using EXP-5 Data (N = 1,000,000 across 1, 2, 3, 4 Nodes)
exp5_seq = seq_sorted[seq_sorted["Dataset_Size"] == 1000000].iloc[0]

node_counts = np.array([1, 2, 3, 4])
# Calculate effective serial fraction (f) from the measured 4-node pure-compute speedup (S_4 = 2.55x)
# Amdahl: S(P) = 1 / (f + (1-f)/P)  =>  f = (1/S_4 - 1/4) / (1 - 1/4)
s4_comp = exp5_seq["Total_ms"] / mpi_4[mpi_4["Dataset_Size"] == 1000000].iloc[0]["Compute_ms"]
f_eff = max(0.0, min(1.0, (1.0 / s4_comp - 1.0 / 4.0) / (1.0 - 1.0 / 4.0)))
amdahl_curve = 1.0 / (f_eff + (1.0 - f_eff) / node_counts)

actual_nodes = [1]
actual_comp_speedups = [1.0]
actual_total_speedups = [1.0]
for p in [2, 3, 4]:
    sub = df_mpi[(df_mpi["Nodes"] == p) & (df_mpi["Dataset_Size"] == 1000000)]
    if not sub.empty:
        actual_nodes.append(p)
        actual_comp_speedups.append(exp5_seq["Total_ms"] / sub.iloc[0]["Compute_ms"])
        actual_total_speedups.append(exp5_seq["Total_ms"] / sub.iloc[0]["Total_ms"])

fig, ax = plt.subplots(figsize=(9, 5.2))
ax.plot(node_counts, node_counts, linestyle=":", color="gray", label="Ideal Linear Speedup")
ax.plot(node_counts, amdahl_curve, marker="s", linestyle="--", linewidth=2, color="#E76F51",
        label=f"Amdahl's Law Fit (f_serial = {f_eff:.2f})")
ax.plot(actual_nodes, actual_comp_speedups, marker="o", linewidth=2.5, markersize=8, color="#2A9D8F",
        label="Actual Pure-Compute Speedup (EXP-5)")
ax.plot(actual_nodes, actual_total_speedups, marker="^", linewidth=2, markersize=7, color="#1D3557",
        label="Actual End-to-End Speedup (Incl. Wi-Fi)")

for nx, sy in zip(actual_nodes, actual_comp_speedups):
    y_off = -15 if nx == 2 else 10
    ax.annotate(f"{sy:.2f}x", (nx, sy), textcoords="offset points", xytext=(0, y_off),
                ha="center", fontweight="bold", color="#2A9D8F")

ax.set_xlabel("Number of Active MPI Nodes (P)")
ax.set_ylabel("Speedup (S)")
ax.set_title("Chart 5: Amdahl's Law & Node Scaling - EXP-5 (N = 1,000,000)")
ax.set_xticks([1, 2, 3, 4])
ax.set_ylim(0, 4.5)
ax.legend()
plt.tight_layout()
plt.savefig("chart5_amdahls_law.png", dpi=300)
plt.close()

print("\n[Success] All 5 polished charts saved as PNG (300 DPI) in C:\\CSC580!")