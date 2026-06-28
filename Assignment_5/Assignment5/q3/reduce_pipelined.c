#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define MAX_MSG_SIZE (1<<22)
#define ITERS 100
#define WARMUP 10
#define CHUNK_SIZE 8192   // tune this

void pipelined_reduce(double *buffer, int count, MPI_Comm comm) {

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

            if(rank % (1 << (step + 1)) == 0) {

                int src = rank + (1 << step);
                if(src < size) {
                    double *temp = malloc(chunk * sizeof(double));

                    MPI_Recv(temp, chunk, MPI_DOUBLE, src, 0,
                             comm, MPI_STATUS_IGNORE);

                    for(int i = 0; i < chunk; i++)
                        buffer[offset + i] += temp[i];

                    free(temp);
                }

            } else {

                int dst = rank - (1 << step);
                MPI_Send(buffer + offset, chunk,
                         MPI_DOUBLE, dst, 0, comm);
                break;
            }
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
        double *data = malloc(msg);

        for(int i = 0; i < count; i++)
            data[i] = rank;

        for(int i = 0; i < WARMUP; i++)
            pipelined_reduce(data, count, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();

        for(int i = 0; i < ITERS; i++)
            pipelined_reduce(data, count, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double end = MPI_Wtime();

        if(rank == 0)
            printf("%d,%f\n", msg, (end - start)/ITERS);

        free(data);
    }

    MPI_Finalize();
    return 0;
}
