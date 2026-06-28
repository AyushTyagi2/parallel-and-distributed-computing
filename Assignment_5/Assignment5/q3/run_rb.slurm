#!/bin/bash
#SBATCH --job-name=reduce_8
#SBATCH --partition=full
#SBATCH --nodes=8
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:15:00
#SBATCH --output=reduce8_%j.out
#SBATCH --error=reduce8_%j.err




echo "MessageSize(Bytes),AvgTime(sec)" > red_pipe_8.csv
srun --mpi=pmix /mnt/gv0/home/ayush/Assignment5/q3/red_pipe >> red_pipe_8.csv
