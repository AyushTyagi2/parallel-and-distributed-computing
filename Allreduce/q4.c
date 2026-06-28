// q4_allgather.c
#include <mpi.h>
#include <stdio.h>

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int value = rank;
    int gathered[100];
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime()'
    MPI_Allgather(&value, 1, MPI_INT,
                  gathered, 1, MPI_INT,
                  MPI_COMM_WORLD);

    printf("Rank %d sees: ", rank);
    for (int i = 0; i < size; i++)
        printf("%d ", gathered[i]);
    printf("\n");
    double t1 = MPI_Wtime();
    printf("time for Allgather: %lf", t1-t0);

    MPI_Finalize();
    return 0;
}

