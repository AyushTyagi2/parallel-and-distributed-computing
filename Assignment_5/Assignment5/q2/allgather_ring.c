#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_MSG_SIZE (1<<22)
#define ITERS 100
#define WARMUP 10

void ring_allgather(double *sendbuf,
                    double *recvbuf,
                    int count,
                    MPI_Comm comm) {

    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    memcpy(recvbuf + rank * count, sendbuf, count * sizeof(double));

    int left  = (rank - 1 + size) % size;
    int right = (rank + 1) % size;

    for(int step = 0; step < size - 1; step++) {

        int send_index = (rank - step + size) % size;
        int recv_index = (rank - step - 1 + size) % size;

        MPI_Sendrecv(recvbuf + send_index * count,
                     count,
                     MPI_DOUBLE,
                     right, 0,
                     recvbuf + recv_index * count,
                     count,
                     MPI_DOUBLE,
                     left, 0,
                     comm,
                     MPI_STATUS_IGNORE);
    }
}

int main(int argc, char **argv) {

    MPI_Init(&argc, &argv);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if(rank == 0)
        printf("MessageSize(Bytes),AvgTime(sec)\n");

    for(int msg = 8; msg <= MAX_MSG_SIZE; msg *= 2) {

        int count = msg / sizeof(double);

        double *sendbuf = malloc(msg);
        double *recvbuf = malloc(msg * 64); // safe upper bound

        for(int i = 0; i < count; i++)
            sendbuf[i] = rank;

        for(int i = 0; i < WARMUP; i++)
            ring_allgather(sendbuf, recvbuf, count, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();

        for(int i = 0; i < ITERS; i++)
            ring_allgather(sendbuf, recvbuf, count, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double end = MPI_Wtime();

        if(rank == 0)
            printf("%d,%f\n", msg, (end - start) / ITERS);

        free(sendbuf);
        free(recvbuf);
    }

    MPI_Finalize();
    return 0;
}
