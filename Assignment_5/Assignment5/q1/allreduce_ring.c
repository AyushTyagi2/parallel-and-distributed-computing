#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define MAX_MSG_SIZE (1<<22)
#define ITERS 100
#define WARMUP 10

void ring_allreduce(double *buffer, int count, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int chunk = count / size;
    if(chunk == 0) return;

    double *temp = malloc(chunk * sizeof(double));

    int left = (rank - 1 + size) % size;
    int right = (rank + 1) % size;

    for(int step = 0; step < size - 1; step++) {

        int send_index = ((rank - step + size) % size) * chunk;
        int recv_index = ((rank - step - 1 + size) % size) * chunk;

        MPI_Sendrecv(&buffer[send_index], chunk, MPI_DOUBLE, right, 0,
                     temp, chunk, MPI_DOUBLE, left, 0,
                     comm, MPI_STATUS_IGNORE);

        for(int i = 0; i < chunk; i++)
            buffer[recv_index + i] += temp[i];
    }

    for(int step = 0; step < size - 1; step++) {

        int send_index = ((rank - step + size) % size) * chunk;
        int recv_index = ((rank - step - 1 + size) % size) * chunk;

        MPI_Sendrecv(&buffer[send_index], chunk, MPI_DOUBLE, right, 0,
                     &buffer[recv_index], chunk, MPI_DOUBLE, left, 0,
                     comm, MPI_STATUS_IGNORE);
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
            ring_allreduce(data, count, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();

        for(int i = 0; i < ITERS; i++)
            ring_allreduce(data, count, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double end = MPI_Wtime();

        if(rank == 0)
            printf("%d,%f\n", msg, (end-start)/ITERS);

        free(data);
    }

    MPI_Finalize();
}
