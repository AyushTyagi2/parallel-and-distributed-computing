#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define POINTS_PER_ITER 10000
#define MAX_ITERS 10

int main(int argc, char *argv[]) {

    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int SERVER = size - 1;
    int NUM_WORKERS = size - 1;

    double t_start = MPI_Wtime();

    if (rank == 0) {
        printf("MPI Monte Carlo Pi (Server–Worker Model)\n");
        printf("Total processes = %d\n", size);
        printf("Random server   = rank %d\n\n", SERVER);
    }

    long local_inside = 0, local_total = 0;
    long global_inside = 0, global_total = 0;

    /* ---------------- RANDOM NUMBER SERVER ---------------- */
    if (rank == SERVER) {

        srand(time(NULL));

        /* Serve ALL worker requests */
        for (int iter = 0; iter < MAX_ITERS; iter++) {
            for (int w = 0; w < NUM_WORKERS; w++) {

                MPI_Status status;
                int request;

                MPI_Recv(&request, 1, MPI_INT, MPI_ANY_SOURCE, 0,
                         MPI_COMM_WORLD, &status);

                double buffer[2 * POINTS_PER_ITER];

                for (int i = 0; i < 2 * POINTS_PER_ITER; i++) {
                    buffer[i] = (double)rand() / RAND_MAX;
                }

                MPI_Send(buffer, 2 * POINTS_PER_ITER, MPI_DOUBLE,
                         status.MPI_SOURCE, 1, MPI_COMM_WORLD);
            }
        }
    }

    /* ---------------- WORKER PROCESSES ---------------- */
    else {

        for (int iter = 0; iter < MAX_ITERS; iter++) {

            int request = 1;
            MPI_Send(&request, 1, MPI_INT, SERVER, 0, MPI_COMM_WORLD);

            double buffer[2 * POINTS_PER_ITER];

            MPI_Recv(buffer, 2 * POINTS_PER_ITER, MPI_DOUBLE,
                     SERVER, 1, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

            for (int i = 0; i < POINTS_PER_ITER; i++) {
                double x = buffer[2 * i];
                double y = buffer[2 * i + 1];

                if (x * x + y * y <= 1.0)
                    local_inside++;

                local_total++;
            }
        }

        MPI_Allreduce(&local_inside, &global_inside,
                      1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);

        MPI_Allreduce(&local_total, &global_total,
                      1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);

        double pi_est = 4.0 * global_inside / global_total;
        double t_end = MPI_Wtime();

        if (rank == 0) {
            printf("[LOG] Finished Monte Carlo simulation\n");
            printf("Total samples = %ld\n", global_total);
            printf("Estimated Pi  = %.6f\n", pi_est);
            printf("Execution time = %.6f seconds\n",
                   t_end - t_start);
        }
    }

    MPI_Finalize();
    return 0;
}

