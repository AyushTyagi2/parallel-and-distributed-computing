#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define MAX_MSG_SIZE (1<<22)   // 4MB
#define ITERS 100
#define WARMUP 10

void recursive_doubling(double *buffer, int count, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    double *temp = malloc(count * sizeof(double));

    for(int step = 0; (1 << step) < size; step++) {
        int partner = rank ^ (1 << step);

        MPI_Sendrecv(buffer, count, MPI_DOUBLE, partner, 0,
                     temp, count, MPI_DOUBLE, partner, 0,
                     comm, MPI_STATUS_IGNORE);

        for(int i = 0; i < count; i++)
            buffer[i] += temp[i];
    }

    free(temp);
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);

    if(rank == 0)
        printf("MessageSize(Bytes),AvgTime(sec)\n");

    for(int msg = 8; msg <= MAX_MSG_SIZE; msg *= 2) {

        int count = msg / sizeof(double);
        double *data = malloc(msg);

        for(int i = 0; i < count; i++)
            data[i] = rank;

        for(int i = 0; i < WARMUP; i++)
            recursive_doubling(data, count, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();

        for(int i = 0; i < ITERS; i++)
            recursive_doubling(data, count, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double end = MPI_Wtime();

        if(rank == 0)
            printf("%d,%f\n", msg, (end-start)/ITERS);

        free(data);
    }

    MPI_Finalize();
}
