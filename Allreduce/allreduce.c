#include <mpi.h>
#include <stdio.h>

int main(int argc, char *argv[]) {
    int rank, size;
    int local_value, global_sum;

    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* Each process sets a local value (e.g., its rank + 1) */
    local_value = rank + 1;

    /* Allreduce to compute the sum across all processes */
    MPI_Allreduce(&local_value, &global_sum, 1, MPI_INT,
                  MPI_SUM, MPI_COMM_WORLD);

    /* Every process gets the final result */
    printf("Rank %d: local_value = %d, global_sum = %d\n",
           rank, local_value, global_sum);

    MPI_Finalize();
    return 0;
}
