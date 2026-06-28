#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_MSG_SIZE (1<<22)   // 4MB
#define ITERS 100
#define WARMUP 10

void recursive_doubling_allgather(double *sendbuf,
                                  double *recvbuf,
                                  int count,
                                  MPI_Comm comm) {

    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    // Copy own data into correct position
    memcpy(recvbuf + rank * count, sendbuf, count * sizeof(double));

    int block_size = count;

    for(int step = 0; (1 << step) < size; step++) {

        int partner = rank ^ (1 << step);

        int send_offset = (rank >> step) << step;
        int recv_offset = (partner >> step) << step;

        MPI_Sendrecv(recvbuf + send_offset * count,
                     block_size,
                     MPI_DOUBLE,
                     partner, 0,
                     recvbuf + recv_offset * count,
                     block_size,
                     MPI_DOUBLE,
                     partner, 0,
                     comm,
                     MPI_STATUS_IGNORE);

        block_size *= 2;
    }
}

int main(int argc, char **argv) {

    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if(rank == 0)
        printf("MessageSize(Bytes),AvgTime(sec)\n");

    for(int msg = 8; msg <= MAX_MSG_SIZE; msg *= 2) {

        int count = msg / sizeof(double);

        double *sendbuf = malloc(msg);
        double *recvbuf = malloc(msg * size);

        for(int i = 0; i < count; i++)
            sendbuf[i] = rank;

        for(int i = 0; i < WARMUP; i++)
            recursive_doubling_allgather(sendbuf, recvbuf, count, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();

        for(int i = 0; i < ITERS; i++)
            recursive_doubling_allgather(sendbuf, recvbuf, count, MPI_COMM_WORLD);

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
