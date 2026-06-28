#!/bin/bash
#SBATCH --job-name=gather_8
#SBATCH --partition=full
#SBATCH --nodes=8
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:20:00
#SBATCH --output=gather8_%j.out
#SBATCH --error=gather8_%j.err




echo "MessageSize(Bytes),AvgTime(sec)" > g_pipe_8.csv
srun --mpi=pmix /mnt/gv0/home/ayush/Assignment5/q4/g_pipe >> g_pipe_8.csv
