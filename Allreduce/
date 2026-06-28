// q5_reduce.c
#include <mpi.h>
#include <stdio.h>

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int local_sum = rank + 1;
    int global_sum;
    MPI_Barrier(
    MPI_Reduce(&local_sum, &global_sum,
               1, MPI_INT, MPI_SUM,
               0, MPI_COMM_WORLD);

    if (rank == 0)
        printf("Global sum = %d\n", global_sum);

    MPI_Finalize();
    return 0;
}

