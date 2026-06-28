#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_MSG_SIZE (1<<22)
#define ITERS 100
#define WARMUP 10

void recursive_halving(double *buffer,
                       double *recvbuf,
                       int count,
                       MPI_Comm comm) {

    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int total_count = count * size;
    memcpy(recvbuf, buffer, total_count * sizeof(double));

    double *temp = malloc(total_count * sizeof(double));

    int block = total_count;

    for(int step = 0; (1 << step) < size; step++) {

        int partner = rank ^ (1 << step);
        block /= 2;

        int send_offset = (rank < partner) ? block : 0;
        int recv_offset = (rank < partner) ? 0 : block;

        MPI_Sendrecv(recvbuf + send_offset,
                     block,
                     MPI_DOUBLE,
                     partner, 0,
                     temp,
                     block,
                     MPI_DOUBLE,
                     partner, 0,
                     comm,
                     MPI_STATUS_IGNORE);

        for(int i = 0; i < block; i++)
            recvbuf[recv_offset + i] += temp[i];
    }

    memcpy(buffer,
           recvbuf + rank * count,
           count * sizeof(double));

    free(temp);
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

        double *sendbuf = malloc(msg * size);
        double *recvbuf = malloc(msg * size);

        for(int i = 0; i < count * size; i++)
            sendbuf[i] = rank;

        for(int i = 0; i < WARMUP; i++)
            recursive_halving(sendbuf, recvbuf,
                              count, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();

        for(int i = 0; i < ITERS; i++)
            recursive_halving(sendbuf, recvbuf,
                              count, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double end = MPI_Wtime();

        if(rank == 0)
            printf("%d,%f\n", msg, (end-start)/ITERS);

        free(sendbuf);
        free(recvbuf);
    }

    MPI_Finalize();
    return 0;
}
