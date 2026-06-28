#!/bin/bash

BINARY=./allred_smpi
PLATFORM=./cluster.xml   # <- use the file above
ITERATIONS=1
SIZES=(1024 4096 8192 16384 65536 262144 1048576 4194304)

echo "=========================================="
echo " SimGrid Sweep (Fixed)"
echo "=========================================="

# ---------- generate hostfiles ----------
for nodes in 6 8 10; do
  for ppn in 1 2 4; do
    fname="hostfile_n${nodes}_ppn${ppn}.txt"
    > "$fname"
    for n in $(seq 0 $((nodes-1))); do
      for p in $(seq 1 $ppn); do
        echo "node-$n" >> "$fname"
      done
    done
  done
done

# ---------- compile ----------
if [ ! -f "${BINARY}" ]; then
  smpicc -O2 -o "${BINARY}" ring_allreduce.c || exit 1
fi

# ---------- sweep ----------
for NODES in 6 8 10; do
  for PPN in 1 2 4; do

    NP=$((NODES * PPN))
    HOSTFILE="hostfile_n${NODES}_ppn${PPN}.txt"
    CSV="results_${NODES}n_${PPN}t.csv"

    echo "Running: nodes=$NODES ppn=$PPN np=$NP"

    echo "message_size_bytes,nodes,tasks_per_node,total_ranks,time_seconds" > "$CSV"

    for SIZE in "${SIZES[@]}"; do

      RAW=$(smpirun \
        -np "$NP" \
        -hostfile "$HOSTFILE" \
        -platform "$PLATFORM" \
        --cfg=smpi/host-speed:10Gf \
        --cfg=smpi/lat-factor:1.0 \
        --cfg=smpi/bw-factor:1.0 \
        --cfg=smpi/simulate-computation:no \
        --log=root.thres:critical \
        "$BINARY" "$SIZE" "$ITERATIONS")

      CLEAN=$(echo "$RAW" | grep -E '^[0-9]+,[0-9]+,[0-9.]+$' | tail -1)

      if [ -n "$CLEAN" ]; then
        MSG=$(echo "$CLEAN" | cut -d',' -f1)
        TIME=$(echo "$CLEAN" | cut -d',' -f3)
        echo "$MSG,$NODES,$PPN,$NP,$TIME" >> "$CSV"
        echo "  size=$SIZE → $TIME s"
      else
        echo "$SIZE,$NODES,$PPN,$NP,ERROR" >> "$CSV"
        echo "  size=$SIZE → ERROR"
      fi

    done

    echo "Saved: $CSV"
    echo ""

  done
done

echo "Done."