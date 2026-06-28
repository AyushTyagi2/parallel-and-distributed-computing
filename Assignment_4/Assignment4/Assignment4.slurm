#!/bin/bash
#SBATCH --job-name=bcast
#SBATCH --partition=full
#SBATCH --nodes=10
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:10:00
#SBATCH --output=Assignment_%j.out
#SBATCH --error=Assignment_%j.err

echo "Nodes allocated: $SLURM_NODELIST"
echo "Total tasks: $SLURM_NTASKS"

EXEC=/mnt/gv0/home/ayush/Assignment4/mpi_bcast

echo "p size time" > results_mpibcast.txt

# ---------- vary processes ----------
for p in 2 4 8
do
    # ---------- vary message sizes ----------
    for size in 128 512 1024 4096 16384 65536 262144 1048576 4194304 16777216
    do
        echo "Running P=$p Size=$size"

        srun -N $p -n $p --mpi=pmix $EXEC $size >> results_mpibcast.txt
    done
done


