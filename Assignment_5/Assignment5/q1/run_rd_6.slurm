#!/bin/bash
#SBATCH --job-name=allreduce_rd_6
#SBATCH --partition=full
#SBATCH --nodes=6
#SBATCH --ntasks=6
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:10:00
#SBATCH --output=rd6_%j.out
#SBATCH --error=rd6_%j.err

echo "Nodes allocated: $SLURM_NODELIST"
echo "Total tasks: $SLURM_NTASKS"


EXEC=/mnt/gv0/home/ayush/Assignment5/q1/rd

echo "MessageSize(Bytes),AvgTime(sec)" > rd_6.csv

srun --mpi=pmix $EXEC >> rd_6.csv
