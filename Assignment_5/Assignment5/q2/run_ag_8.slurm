#!/bin/bash
#SBATCH --job-name=allgather_8
#SBATCH --partition=full
#SBATCH --nodes=8
#SBATCH --ntasks=8
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:10:00
#SBATCH --output=ag8_%j.out
#SBATCH --error=ag8_%j.err



echo "MessageSize(Bytes),AvgTime(sec)" > ag_ring_8.csv
srun --mpi=pmix /mnt/gv0/home/ayush/Assignment5/q2/ag_ring >> ag_ring_8.csv
