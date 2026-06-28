#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define MAX_MSG_SIZE (1<<22)
#define ITERS 100
#define WARMUP 10
#define CHUNK_SIZE 8192

void pipelined_rs(double *buffer,
                  int count,
                  MPI_Comm comm) {

    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int chunks = (count + CHUNK_SIZE - 1) / CHUNK_SIZE;

    for(int c = 0; c < chunks; c++) {

        int offset = c * CHUNK_SIZE;
        int chunk = CHUNK_SIZE;
        if(offset + chunk > count)
            chunk = count - offset;

        for(int step = 0; (1 << step) < size; step++) {

            int partner = rank ^ (1 << step);

            double *temp = malloc(chunk * sizeof(double));

            MPI_Sendrecv(buffer + offset,
                         chunk,
                         MPI_DOUBLE,
                         partner, 0,
                         temp,
                         chunk,
                         MPI_DOUBLE,
                         partner, 0,
                         comm,
                         MPI_STATUS_IGNORE);

            for(int i = 0; i < chunk; i++)
                buffer[offset + i] += temp[i];

            free(temp);
        }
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

        double *buffer = malloc(msg);

        for(int i = 0; i < count; i++)
            buffer[i] = rank;

        for(int i = 0; i < WARMUP; i++)
            pipelined_rs(buffer, count, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();

        for(int i = 0; i < ITERS; i++)
            pipelined_rs(buffer, count, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double end = MPI_Wtime();

        if(rank == 0)
            printf("%d,%f\n", msg, (end-start)/ITERS);

        free(buffer);
    }

    MPI_Finalize();
    return 0;
}
