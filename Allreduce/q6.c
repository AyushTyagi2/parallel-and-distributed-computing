// q6_allreduce.c
#include <mpi.h>
#include <stdio.h>

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    int local_sum = rank + 1;
    int global_sum;

    MPI_Allreduce(&local_sum, &global_sum,
                  1, MPI_INT, MPI_SUM,
                  MPI_COMM_WORLD);

    printf("Rank %d sees global sum = %d\n", rank, global_sum);

    MPI_Finalize();
    return 0;
}

