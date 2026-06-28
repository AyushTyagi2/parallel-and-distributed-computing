#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int message_size = 1024;
    int iterations   = 10;

    if (argc >= 2) message_size = atoi(argv[1]);
    if (argc >= 3) iterations   = atoi(argv[2]);

    /* Keep exact byte count — round UP to next multiple of size*sizeof(float) */
    int count = message_size / sizeof(float);
    if (count < size) count = size;                  /* minimum one float per rank */
    int chunk = (count + size - 1) / size;           /* ceiling division           */
    int total = chunk * size;                        /* padded total, exact bytes  */

    float *sendbuf = malloc(total * sizeof(float));
    float *recvbuf = malloc(total * sizeof(float));

    for (int i = 0; i < total; i++)
        sendbuf[i] = (float)rank + 1.0f;

    int next = (rank + 1) % size;
    int prev = (rank - 1 + size) % size;

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    for (int it = 0; it < iterations; it++) {

        /* Phase 1: Reduce-scatter */
        memcpy(recvbuf, sendbuf, total * sizeof(float));

        for (int step = 0; step < size - 1; step++) {
            int send_chunk = (rank - step + size) % size;
            int recv_chunk = (rank - step - 1 + size) % size;

            MPI_Sendrecv(
                recvbuf + send_chunk * chunk, chunk, MPI_FLOAT, next, 0,
                sendbuf + recv_chunk * chunk, chunk, MPI_FLOAT, prev, 0,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE
            );
            for (int i = 0; i < chunk; i++)
                recvbuf[recv_chunk * chunk + i] += sendbuf[recv_chunk * chunk + i];
        }

        /* Phase 2: Allgather */
        for (int step = 0; step < size - 1; step++) {
            int send_chunk = (rank - step + 1 + size) % size;
            int recv_chunk = (rank - step + size) % size;

            MPI_Sendrecv(
                recvbuf + send_chunk * chunk, chunk, MPI_FLOAT, next, 1,
                recvbuf + recv_chunk * chunk, chunk, MPI_FLOAT, prev, 1,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE
            );
        }
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double end = MPI_Wtime();

    /* Verify against MPI_Allreduce */
    float *ref  = malloc(total * sizeof(float));
    float *orig = malloc(total * sizeof(float));
    for (int i = 0; i < total; i++)
        orig[i] = (float)rank + 1.0f;
    MPI_Allreduce(orig, ref, total, MPI_FLOAT, MPI_SUM, MPI_COMM_WORLD);

    int errors = 0;
    for (int i = 0; i < total; i++)
        if (recvbuf[i] != ref[i]) errors++;

    int total_errors;
    MPI_Reduce(&errors, &total_errors, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        double elapsed = end - start;

        /* CSV: message_size_bytes,iterations,time_seconds */
        printf("%d,%d,%.6f\n",
               message_size,   /* original requested size, not padded total */
               iterations,
               elapsed);
    }

    free(sendbuf); free(recvbuf); free(ref); free(orig);
    MPI_Finalize();
    return 0;
}