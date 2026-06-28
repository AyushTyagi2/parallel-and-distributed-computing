import pandas as pd
import matplotlib.pyplot as plt
import glob
import os

files = glob.glob("data/*.txt")

dfs = []

for f in files:
    df = pd.read_csv(f, sep=" ", engine="python")

    # remove broken rows
    df = df.dropna()

    # convert numeric columns
    df["p"] = pd.to_numeric(df["p"], errors="coerce")
    df["size"] = pd.to_numeric(df["size"], errors="coerce")
    df["time"] = pd.to_numeric(df["time"], errors="coerce")

    df = df.dropna()

    # algorithm name from filename
    name = os.path.basename(f).replace("results_","").replace(".txt","")
    if name == "results":
        name = "MPI"

    df["alg"] = name.upper()
    dfs.append(df)

# merge all
data = pd.concat(dfs, ignore_index=True)

print("Loaded algorithms:", data.alg.unique())

# -------------------------
# SIZE SCALING
# -------------------------
for p in sorted(data.p.unique()):
    plt.figure()
    subset = data[data.p == p]

    for alg in subset.alg.unique():
        d = subset[subset.alg == alg].sort_values("size")
        if len(d) < 2:
            continue
        plt.plot(d["size"], d["time"], marker='o', label=alg)

    plt.xscale("log")
    plt.xlabel("Message Size")
    plt.ylabel("Time")
    plt.title(f"Scaling vs Size (P={p})")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"size_scaling_P{p}.png")

# -------------------------
# PROCESS SCALING
# -------------------------
for s in sorted(data.size.unique()):
    plt.figure()
    subset = data[data.size == s]

    for alg in subset.alg.unique():
        d = subset[subset.alg == alg].sort_values("p")
        if len(d) < 2:
            continue
        plt.plot(d["p"], d["time"], marker='o', label=alg)

    plt.xlabel("Processes")
    plt.ylabel("Time")
    plt.title(f"Scaling vs Processes (Size={s})")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"proc_scaling_{s}.png")

print("Plots generated successfully.")
