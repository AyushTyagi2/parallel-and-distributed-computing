#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_MSG_SIZE (1<<22)
#define ITERS 100
#define WARMUP 10

void binomial_gather(double *sendbuf, double *recvbuf,
                     int count, MPI_Comm comm) {

    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    double *buffer = malloc(count * size * sizeof(double));
    memcpy(buffer + rank * count,
           sendbuf,
           count * sizeof(double));

    for(int step = 0; (1 << step) < size; step++) {

        if(rank % (1 << (step + 1)) == 0) {

            int src = rank + (1 << step);
            if(src < size)
                MPI_Recv(buffer + src * count,
                         count * (1 << step),
                         MPI_DOUBLE,
                         src, 0, comm,
                         MPI_STATUS_IGNORE);

        } else {

            int dst = rank - (1 << step);
            MPI_Send(buffer + rank * count,
                     count * (1 << step),
                     MPI_DOUBLE,
                     dst, 0, comm);
            break;
        }
    }

    if(rank == 0)
        memcpy(recvbuf, buffer, count * size * sizeof(double));

    free(buffer);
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
        double *recvbuf = NULL;

        if(rank == 0)
            recvbuf = malloc(msg * size);

        for(int i = 0; i < count; i++)
            sendbuf[i] = rank;

        for(int i = 0; i < WARMUP; i++)
            binomial_gather(sendbuf, recvbuf, count,  MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();

        for(int i = 0; i < ITERS; i++)
            binomial_gather(sendbuf, recvbuf, count, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double end = MPI_Wtime();

        if(rank == 0)
            printf("%d,%f\n", msg, (end-start)/ITERS);

        free(sendbuf);
        if(rank == 0) free(recvbuf);
    }

    MPI_Finalize();
    return 0;
}