// q7_scatter.c
#include <mpi.h>
#include <stdio.h>

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int N = 8;
    int sendbuf[8];
    int recvbuf[2];

    if (rank == 0) {
        for (int i = 0; i < N; i++)
            sendbuf[i] = i + 1;
    }

    MPI_Scatter(sendbuf, 2, MPI_INT,
                recvbuf, 2, MPI_INT,
                0, MPI_COMM_WORLD);

    printf("Rank %d received: %d %d\n",
           rank, recvbuf[0], recvbuf[1]);

    MPI_Finalize();
    return 0;
}

