// q8_nonblocking.c
#include <mpi.h>
#include <stdio.h>

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int value = rank;
    int result[100];
    MPI_Request req;

    MPI_Iallgather(&value, 1, MPI_INT,
                   result, 1, MPI_INT,
                   MPI_COMM_WORLD, &req);

    // Do some computation here...

    MPI_Wait(&req, MPI_STATUS_IGNORE);

    printf("Rank %d gathered: ", rank);
    for (int i = 0; i < size; i++)
        printf("%d ", result[i]);
    printf("\n");

    MPI_Finalize();
    return 0;
}

