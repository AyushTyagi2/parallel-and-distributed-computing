#!/bin/bash
#SBATCH --job-name=reduce_scatter_8
#SBATCH --partition=full
#SBATCH --nodes=6
#SBATCH --ntasks=6
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:20:00
#SBATCH --output=rs8_%j.out
#SBATCH --error=rs8_%j.err




echo "MessageSize(Bytes),AvgTime(sec)" > red_pipe_6.csv
srun --mpi=pmix /mnt/gv0/home/ayush/Assignment5/q6/red_pipe >> red_pipe_6.csv