// q2_send_recv.c
#include <mpi.h>
#include <stdio.h>

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int arr[5];
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    if (rank == 0) {
        for (int i = 0; i < 5; i++)
            arr[i] = i + 1;

        for (int i = 1; i < size; i++)
            MPI_Send(arr, 5, MPI_INT, i, 0, MPI_COMM_WORLD);
    } else {
        MPI_Recv(arr, 5, MPI_INT, 0, 0, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
    }

    printf("Rank %d received: ", rank);
    for (int i = 0; i < 5; i++)
        printf("%d ", arr[i]);
    printf("\n");
    double t1 = MPI_Wtime();
    printf("time for send and recv: %lf:", t1-t0);
    MPI_Finalize();
    return 0;
}

