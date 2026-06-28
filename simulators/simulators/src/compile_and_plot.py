#!/usr/bin/env python3
"""
compile_and_plot.py
-------------------
For each cluster folder (e.g. results_for_cdac, results_for_litepie):
  - Reads actual/, logGOP/, simgrid/ subfolders
  - Matches CSVs by config (n<N>_ppn<P>)
  - Produces one compiled CSV per config with columns:
      message_size_bytes, nodes, tasks_per_node, total_ranks,
      time_actual, time_loggop, time_simgrid,
      err_loggop_abs, err_loggop_rel,
      err_simgrid_abs, err_simgrid_rel
  - Plots two graphs per config:
      1. Time vs message size  (actual, logGOP, simgrid)
      2. Relative error vs message size  (logGOP error, simgrid error)

Usage:
  python3 compile_and_plot.py --root results_for_cdac
  python3 compile_and_plot.py --root results_for_cdac results_for_litepie
  python3 compile_and_plot.py --root .  (scans current dir for cluster folders)
"""

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
SUBFOLDER_ACTUAL  = "actual"
SUBFOLDER_LOGGOP  = "logGOP"
SUBFOLDER_SIMGRID = "simgrid"
OUTPUT_SUBDIR     = "compiled"

CONFIG_RE  = re.compile(r"n(\d+)_ppn(\d+)", re.IGNORECASE)
CONFIG_RE2 = re.compile(r"(\d+)n_(\d+)t",  re.IGNORECASE)

SIZE_LABELS = {
    1024:      "1K",
    4096:      "4K",
    8192:      "8K",
    16384:     "16K",
    65536:     "64K",
    262144:    "256K",
    1048576:   "1M",
    4194304:   "4M",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def extract_config(fname):
    # pattern 1: ring_allreduce_n6_ppn1.csv
    m = CONFIG_RE.search(fname)
    if m:
        return int(m.group(1)), int(m.group(2))
    # pattern 2: results_6n_1t.csv  (litepie style)
    m = CONFIG_RE2.search(fname)
    if m:
        return int(m.group(1)), int(m.group(2))
    return None, None


def read_csv_times(path):
    """Return dict: message_size_bytes -> time_seconds"""
    times = {}
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames or []
        size_col = next((c for c in cols if "size" in c.lower()), None)
        time_col = next((c for c in cols if "time" in c.lower()), None)
        if not size_col or not time_col:
            return times
        for row in reader:
            try:
                times[int(row[size_col])] = float(row[time_col])
            except (ValueError, KeyError):
                pass
    return times


def fmt_size(b):
    return SIZE_LABELS.get(b, f"{b}B")


# ---------------------------------------------------------------------------
# Core: compile one config across three sources
# ---------------------------------------------------------------------------
def compile_config(nodes, ppn, actual_path, loggop_path, simgrid_path, out_dir, cluster_name):
    t_actual  = read_csv_times(actual_path)
    t_loggop  = read_csv_times(loggop_path)  if loggop_path  else {}
    t_simgrid = read_csv_times(simgrid_path) if simgrid_path else {}

    sizes = sorted(t_actual.keys())
    if not sizes:
        print(f"    [SKIP] No data in {actual_path.name}")
        return

    np_ = nodes * ppn
    config_tag = f"n{nodes}_ppn{ppn}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- compiled CSV -------------------------------------------------------
    csv_path = out_dir / f"compiled_{config_tag}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "message_size_bytes", "nodes", "tasks_per_node", "total_ranks",
            "time_actual", "time_loggop", "time_simgrid",
            "err_loggop_abs", "err_loggop_rel",
            "err_simgrid_abs", "err_simgrid_rel",
        ])
        for sz in sizes:
            ta = t_actual.get(sz)
            tl = t_loggop.get(sz)
            ts = t_simgrid.get(sz)

            el_abs = (tl - ta)       if (tl is not None and ta) else ""
            el_rel = (tl - ta) / ta  if (tl is not None and ta) else ""
            es_abs = (ts - ta)       if (ts is not None and ta) else ""
            es_rel = (ts - ta) / ta  if (ts is not None and ta) else ""

            w.writerow([
                sz, nodes, ppn, np_,
                f"{ta:.6f}" if ta is not None else "",
                f"{tl:.6f}" if tl is not None else "",
                f"{ts:.6f}" if ts is not None else "",
                f"{el_abs:.6f}" if el_abs != "" else "",
                f"{el_rel:.6f}" if el_rel != "" else "",
                f"{es_abs:.6f}" if es_abs != "" else "",
                f"{es_rel:.6f}" if es_rel != "" else "",
            ])

    print(f"    [CSV] {csv_path.name}")

    # ---- plot 1: timing -----------------------------------------------------
    xlabels = [fmt_size(s) for s in sizes]
    x = range(len(sizes))

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(x, [t_actual.get(s, None) for s in sizes],
            marker="o", label="Actual", color="#2196F3", linewidth=2)
    if t_loggop:
        ax.plot(x, [t_loggop.get(s, None) for s in sizes],
                marker="s", label="logGOP", color="#FF9800", linewidth=2, linestyle="--")
    if t_simgrid:
        ax.plot(x, [t_simgrid.get(s, None) for s in sizes],
                marker="^", label="SimGrid", color="#4CAF50", linewidth=2, linestyle="--")

    ax.set_xticks(list(x))
    ax.set_xticklabels(xlabels, rotation=30, ha="right")
    ax.set_xlabel("Message Size")
    ax.set_ylabel("Time (seconds)")
    ax.set_title(f"{cluster_name}  |  nodes={nodes}  ppn={ppn}  —  Timing Comparison")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    plot1_path = out_dir / f"timing_{config_tag}.png"
    fig.savefig(plot1_path, dpi=150)
    plt.close(fig)
    print(f"    [PNG] {plot1_path.name}")

    # ---- plot 2: relative error ---------------------------------------------
    loggop_err  = [((t_loggop.get(s,  None) - t_actual[s]) / t_actual[s] * 100)
                   if t_loggop.get(s)  and t_actual.get(s) else None for s in sizes]
    simgrid_err = [((t_simgrid.get(s, None) - t_actual[s]) / t_actual[s] * 100)
                   if t_simgrid.get(s) and t_actual.get(s) else None for s in sizes]

    fig, ax = plt.subplots(figsize=(10, 5))
    if any(v is not None for v in loggop_err):
        ax.plot(x, loggop_err,  marker="s", label="logGOP error",
                color="#FF9800", linewidth=2)
    if any(v is not None for v in simgrid_err):
        ax.plot(x, simgrid_err, marker="^", label="SimGrid error",
                color="#4CAF50", linewidth=2)

    ax.axhline(0, color="gray", linestyle="--", linewidth=1)
    ax.set_xticks(list(x))
    ax.set_xticklabels(xlabels, rotation=30, ha="right")
    ax.set_xlabel("Message Size")
    ax.set_ylabel("Relative Error  (Tsim − Tactual) / Tactual  × 100%")
    ax.set_title(f"{cluster_name}  |  nodes={nodes}  ppn={ppn}  —  Prediction Error")
    ax.legend()
    ax.grid(True, linestyle=":", alpha=0.6)
    fig.tight_layout()
    plot2_path = out_dir / f"error_{config_tag}.png"
    fig.savefig(plot2_path, dpi=150)
    plt.close(fig)
    print(f"    [PNG] {plot2_path.name}")


# ---------------------------------------------------------------------------
# Process one cluster folder
# ---------------------------------------------------------------------------
def process_cluster(root: Path):
    cluster_name = root.name
    print(f"\n{'='*60}")
    print(f"  Cluster: {cluster_name}")
    print(f"{'='*60}")

    actual_dir  = root / SUBFOLDER_ACTUAL
    loggop_dir  = root / SUBFOLDER_LOGGOP
    simgrid_dir = root / SUBFOLDER_SIMGRID
    out_dir     = root / OUTPUT_SUBDIR

    if not actual_dir.exists():
        print(f"  [SKIP] '{SUBFOLDER_ACTUAL}/' not found in {root}")
        return

    # index files by config key in each subfolder
    def index_folder(folder):
        idx = {}
        if not folder.exists():
            return idx
        for f in sorted(folder.glob("*.csv")):
            n, p = extract_config(f.name)
            if n is not None:
                idx[(n, p)] = f
        return idx

    actual_idx  = index_folder(actual_dir)
    loggop_idx  = index_folder(loggop_dir)
    simgrid_idx = index_folder(simgrid_dir)

    if not actual_idx:
        print(f"  [SKIP] No recognisable CSVs in {actual_dir}")
        print(f"         Files must contain n<N>_ppn<P> in their name.")
        return

    print(f"  actual configs  : {sorted(actual_idx.keys())}")
    print(f"  logGOP configs  : {sorted(loggop_idx.keys())}")
    print(f"  simgrid configs : {sorted(simgrid_idx.keys())}")

    for (n, p), a_path in sorted(actual_idx.items()):
        print(f"\n  Config  nodes={n}  ppn={p}")
        compile_config(
            nodes=n, ppn=p,
            actual_path=a_path,
            loggop_path=loggop_idx.get((n, p)),
            simgrid_path=simgrid_idx.get((n, p)),
            out_dir=out_dir,
            cluster_name=cluster_name,
        )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description="Compile and plot allreduce results.")
    p.add_argument("--root", "-r", nargs="+",
                   default=["results_for_cdac", "results_for_litepie"],
                   help="One or more cluster result folders to process.")
    return p.parse_args()


def main():
    args = parse_args()
    try:
        import matplotlib
    except ImportError:
        print("ERROR: matplotlib not found. Install with:  pip install matplotlib")
        sys.exit(1)

    for root_str in args.root:
        root = Path(root_str)
        if not root.exists():
            print(f"[WARN] Folder '{root}' not found — skipping.")
            continue
        process_cluster(root)

    print("\nAll done.")


if __name__ == "__main__":
    main()