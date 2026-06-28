#!/bin/bash
#SBATCH --job-name=pipe
#SBATCH --partition=full
#SBATCH --nodes=10
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:10:00
#SBATCH --output=pipe_%j.out
#SBATCH --error=pipe_%j.err

EXEC=/mnt/gv0/home/ayush/Assignment4/mpi

echo "p size time" > results_pipeline.txt

for p in 8
do
  for size in 128 512 1024 4096 16384 65536 262144 1048576 4194304 16777216
  do
    srun -N $p -n $p --mpi=pmix $EXEC $size >> results_mpi.txt
  done
done

