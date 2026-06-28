#!/bin/bash
#SBATCH --job-name=bcast_trace
#SBATCH --partition=long
#SBATCH --nodes=10
#SBATCH --ntasks=40
#SBATCH --ntasks-per-node=4
#SBATCH --time=00:30:00
#SBATCH --output=bcast_trace_%j.out
#SBATCH --error=bcast_trace_%j.err

echo "========== MPI_Bcast Trace (MPICH) =========="
echo "Job ID: $SLURM_JOB_ID"
echo "Nodes: $SLURM_NODELIST"
echo "Tasks: $SLURM_NTASKS"
echo "Tasks per node: $SLURM_NTASKS_PER_NODE"
echo "=============================================="

cd "$SLURM_SUBMIT_DIR" || exit 1

LIBALLPROF="/mnt/gv0/home/ayush/liballprof/libs/.libs/liballprof.so"
MESSAGE_SIZES=(1024 4096 8192 16384 65536 262144 1048576 4194304)
ITERATIONS=10

echo
echo "[1] Compiling program with MPICH"
mpicc.mpich -O0 -g -o allred Allreduce.c
if [ $? -ne 0 ]; then
    echo "Compilation failed"
    exit 1
fi

export LD_PRELOAD="$LIBALLPROF"

for MSG_SIZE in "${MESSAGE_SIZES[@]}"; do

    echo
    echo "========================================"
    echo "Message size: $MSG_SIZE bytes"
    echo "========================================"

    TRACE_DIR="$SLURM_SUBMIT_DIR/traces_${SLURM_JOB_ID}_${MSG_SIZE}b"
    rm -rf "$TRACE_DIR"
    mkdir -p "$TRACE_DIR"

    export HTOR_PMPI_FILE_PREFIX="$TRACE_DIR/"

    echo "[1] Running MPI with msg size $MSG_SIZE..."
    mpirun.mpich -np "$SLURM_NTASKS" ./allred $MSG_SIZE $ITERATIONS

    run_status=$?
    if [ $run_status -ne 0 ]; then
        echo "MPI run failed for size $MSG_SIZE — skipping"
        continue
    fi

    echo "[2] Renaming traces..."
    for ((r=0; r<SLURM_NTASKS; r++)); do
        if [ -f "$TRACE_DIR/$r.txt" ]; then
            mv "$TRACE_DIR/$r.txt" "$TRACE_DIR/trace-$r.txt"
        else
            echo "Warning: missing trace for rank $r"
        fi
    done

    echo "[3] Verifying traces..."
    missing=0
    for ((r=0; r<SLURM_NTASKS; r++)); do
        if [ ! -f "$TRACE_DIR/trace-$r.txt" ]; then
            echo "Missing: trace-$r.txt"
            missing=1
        fi
    done

    if [ $missing -eq 0 ]; then
        echo "All $SLURM_NTASKS traces present for size $MSG_SIZE ✅"
    else
        echo "Some traces missing for size $MSG_SIZE ⚠️"
    fi

    echo "TRACE_DIR=$TRACE_DIR"

done

echo
echo "========== All sizes done =========="