import subprocess
import csv
import re
import os

# CONFIG
binary = "./build_out/LogGOPSim"
bin_dir = "./bin_litepie"

# LogGP parameters
params = [
    "--LogGOPS_L", str(int(81.999 * 1e3)),   # 1503 ns
    "--LogGOPS_o", str(int(6.678 * 1e3)),   # 203 ns
    "--LogGOPS_g", str(int(147.22 * 1e3)),# 24 ns
    "--LogGOPS_G", str(int(0.008 * 1e3)),  # 100 ns  ← IMPORTANT FIX
]
'''
81.999 μs L
6.678 μs o
0.0026 μs/byte C
147.22 μs g
0.008 μs/byte G
'''
configs = [
    (6,  1),
    (6,  2),
    (6,  4),
    (8,  1),
    (8,  2),
    (8,  4),
    (10, 1),
    (10, 2),
    (10, 4)
    ]

message_sizes = [1024, 4096, 8192, 16384, 65536, 262144, 1048576, 4194304]

# Map job ID -> (nodes, tasks_per_node)
jobid_to_config = {
    3648: (6,  1),
    3649: (6,  2),
    3650: (6, 4),
    3651: (8, 1),
    3652: (8, 2),
    3653: (8, 4),
    3654: (10, 1),
    3655: (10, 2),
    3656: (10, 4)
}

def parse_time(output):
    match = re.search(r"Maximum finishing time at host\s+\d+:\s+\d+\s+\(([0-9.]+)\s*s\)", output)
    if match:
        return float(match.group(1))

    matches = re.findall(r"Host\s+\d+:\s+(\d+)", output)
    if matches:
        return max(int(t) for t in matches) / 1e9

    return None

def run_simulation(bin_file, msg_size):
    cmd = [binary, "-f", bin_file, "--LogGOPS_S", str(msg_size)] + params
    result = subprocess.run(cmd, capture_output=True, text=True)
    output = result.stdout + result.stderr
    time_sec = parse_time(output)

    if time_sec is None:
        print(f"  [WARN] Could not parse output for size {msg_size}")
        print(f"  Raw: {output[:300]}")

    return time_sec

# ── Main ──────────────────────────────────────────────────────────────────────

all_bins = sorted(os.listdir(bin_dir))
print(f"Found {len(all_bins)} bin files in {bin_dir}/")
for b in all_bins:
    print(f"  {b}")

# Build lookup: (nodes, tasks, msg_size) -> bin_file
lookup = {}
for fname in all_bins:
    if not fname.endswith(".bin"):
        continue

    # Pattern: traces_<JOBID>_<MSGSIZE>b.bin
    m = re.search(r"traces_(\d+)_(\d+)b\.bin$", fname)
    if m:
        jobid    = int(m.group(1))
        msg_size = int(m.group(2))
        config   = jobid_to_config.get(jobid)
        if config:
            nodes, tasks = config
            lookup[(nodes, tasks, msg_size)] = os.path.join(bin_dir, fname)
        else:
            print(f"  [WARN] Unknown job ID {jobid} in file {fname}")

print(f"\nParsed {len(lookup)} entries from bin filenames\n")

# Run simulations per config
for nodes, tasks in configs:
    output_csv = f"{bin_dir}/results_{nodes}n_{tasks}t.csv"
    rows = []

    print(f"\n{'='*50}")
    print(f"Config: {nodes} nodes, {tasks} task(s)/node")
    print(f"{'='*50}")

    for msg_size in message_sizes:
        bin_file = lookup.get((nodes, tasks, msg_size))

        if bin_file is None:
            print(f"  [SKIP] No bin found for {nodes}n {tasks}t {msg_size}b")
            continue

        print(f"  msg size: {msg_size} bytes  ->  {os.path.basename(bin_file)}")
        time_sec = run_simulation(bin_file, msg_size)

        if time_sec is not None:
            rows.append([msg_size, nodes, tasks, nodes * tasks, time_sec])
            print(f"  -> {time_sec:.6f} s")

    if rows:
        with open(output_csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["message_size_bytes", "nodes", "tasks_per_node", "total_ranks", "time_seconds"])
            writer.writerows(rows)
        print(f"  CSV saved: {output_csv}")
    else:
        print(f"  [WARN] No data for {nodes}n {tasks}t — CSV not written")

print("\n✅ All CSVs generated!")