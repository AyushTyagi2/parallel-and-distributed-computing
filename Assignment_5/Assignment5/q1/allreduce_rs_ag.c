#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define MAX_MSG_SIZE (1<<22)
#define ITERS 100
#define WARMUP 10

void rs_ag_allreduce(double *buffer, int count, MPI_Comm comm) {
    MPI_Allreduce(MPI_IN_PLACE, buffer, count,
                  MPI_DOUBLE, MPI_SUM, comm);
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
            rs_ag_allreduce(data, count, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();

        for(int i = 0; i < ITERS; i++)
            rs_ag_allreduce(data, count, MPI_COMM_WORLD);

        MPI_Barrier(MPI_COMM_WORLD);
        double end = MPI_Wtime();

        if(rank == 0)
            printf("%d,%f\n", msg, (end-start)/ITERS);

        free(data);
    }

    MPI_Finalize();
}
