#!/bin/bash
#SBATCH --job-name=treepipe
#SBATCH --partition=full
#SBATCH --nodes=10
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:15:00
#SBATCH --output=treepipe_%j.out
#SBATCH --error=treepipe_%j.err

cd $SLURM_SUBMIT_DIR

EXEC=./treepipe

echo "Running on nodes:"
echo $SLURM_NODELIST
echo "======================"

echo "p size time" > results_treepipe.txt

for p in 2 4 8
do
  echo "---- Processes = $p ----"

  for size in 128 512 1024 4096 16384 65536 262144 1048576 4194304 16777216
  do
     echo "Running size $size"
     srun -N $p -n $p --mpi=pmix $EXEC $size >> results_treepipe.txt
  done
done

echo "Finished successfully."

