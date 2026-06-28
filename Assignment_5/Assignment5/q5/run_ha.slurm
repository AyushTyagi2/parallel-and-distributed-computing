#!/bin/bash
#SBATCH --job-name=reduce_scatter_8
#SBATCH --partition=full
#SBATCH --nodes=8
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:20:00
#SBATCH --output=rs8_%j.out
#SBATCH --error=rs8_%j.err




echo "MessageSize(Bytes),AvgTime(sec)" > rs_halving_8.csv
srun --mpi=pmix /mnt/gv0/home/ayush/Assignment5/q5/rs_halving >> rs_halving_8.csv