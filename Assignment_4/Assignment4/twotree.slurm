#!/bin/bash
#SBATCH --job-name=twotree
#SBATCH --partition=full
#SBATCH --nodes=10
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:10:00
#SBATCH --output=twotree_%j.out

EXEC=/mnt/gv0/home/ayush/Assignment4/twotree

echo "p size time" > results_twotree.txt

for p in 2 4 8
do
  for s in 128 512 1024 4096 16384 65536 262144 1048576 4194304 16777216
  do
     srun -N $p -n $p --mpi=pmix $EXEC $s >> results_twotree.txt
  done
done

