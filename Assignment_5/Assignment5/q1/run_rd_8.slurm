#!/bin/bash
#SBATCH --job-name=allreduce_rd_8
#SBATCH --partition=full
#SBATCH --nodes=8
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:10:00
#SBATCH --output=rd8_%j.out
#SBATCH --error=rd8_%j.err

echo "Nodes allocated: $SLURM_NODELIST"
echo "Total tasks: $SLURM_NTASKS"



EXEC=/mnt/gv0/home/ayush/Assignment5/q1/rd

echo "MessageSize(Bytes),AvgTime(sec)" > rd_8.csv

srun --mpi=pmix $EXEC >> rd_8.csv
