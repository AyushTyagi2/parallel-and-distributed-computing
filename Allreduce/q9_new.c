// mpi_pi_server_worker_limited.c

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define CHUNK_SIZE 100000
#define MAX_ITERS 20   // fixed number of iterations

int main(int argc, char *argv[]) {

    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int server = size - 1;
    double epsilon;

    /* Rank 0 sets epsilon */
    if (rank == 0) {
        epsilon = 1e-2;
    }

    /* Broadcast epsilon */
    MPI_Bcast(&epsilon, 1, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    long local_in = 0, local_total = 0;
    long global_in = 0, global_total = 0;
    double pi_est, error;

    /* ---------------- SERVER PROCESS ---------------- */
    if (rank == server) {

        srand(time(NULL) + rank);

        while (1) {
            MPI_Status status;
            int request;

            MPI_Recv(&request, 1, MPI_INT, MPI_ANY_SOURCE, 0,
                     MPI_COMM_WORLD, &status);

            if (request == -1) {
                break;
            }

            double *buffer = (double *)malloc(2 * CHUNK_SIZE * sizeof(double));

            for (int i = 0; i < 2 * CHUNK_SIZE; i++) {
                buffer[i] = (double)rand() / RAND_MAX;
            }

            MPI_Send(buffer, 2 * CHUNK_SIZE, MPI_DOUBLE,
                     status.MPI_SOURCE, 1, MPI_COMM_WORLD);

            free(buffer);
        }
    }

    /* ---------------- WORKER PROCESSES ---------------- */
    else {

        for (int iter = 0; iter < MAX_ITERS; iter++) {

            int request = 1;
            MPI_Send(&request, 1, MPI_INT, server, 0, MPI_COMM_WORLD);

            double buffer[2 * CHUNK_SIZE];

            MPI_Recv(buffer, 2 * CHUNK_SIZE, MPI_DOUBLE,
                     server, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            for (int i = 0; i < CHUNK_SIZE; i++) {
                double x = buffer[2 * i];
                double y = buffer[2 * i + 1];

                if (x * x + y * y <= 1.0) {
                    local_in++;
                }
                local_total++;
            }

            MPI_Allreduce(&local_in, &global_in,
                          1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);

            MPI_Allreduce(&local_total, &global_total,
                          1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);

            pi_est = 4.0 * global_in / global_total;
            error = fabs(M_PI - pi_est);

            if (rank == 0) {
                printf("Iter %d | Samples = %ld | Pi ≈ %.6f | Error = %.6f\n",
                       iter + 1, global_total, pi_est, error);
            }
        }

        /* Tell server to stop */
        int stop = -1;
        MPI_Send(&stop, 1, MPI_INT, server, 0, MPI_COMM_WORLD);
    }

    MPI_Finalize();
    return 0;
}

