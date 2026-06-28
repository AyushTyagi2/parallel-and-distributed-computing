#!/bin/bash
#SBATCH --job-name=bcast_compare
#SBATCH --partition=full
#SBATCH --nodes=10
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:25:00
#SBATCH --output=compare_%j.out
#SBATCH --error=compare_%j.err

cd $SLURM_SUBMIT_DIR

echo "alg p size time" > results.txt

declare -A programs
programs[BT]=./bt
programs[PIPE]=./pipe
programs[TP]=./tp
programs[TT]=./tt
programs[MPI]=./mpi

for alg in MPI
do
    exec=${programs[$alg]}

    echo "Running $alg"

    for p in 2 4 8 
    do
        for size in 128 512 1024 4096 16384 65536 262144 1048576 4194304 16777216
        do
            srun -N $p -n $p --mpi=pmix $exec $size >> results_mpi.txt
        done
    done
done

echo "Finished experiments."
