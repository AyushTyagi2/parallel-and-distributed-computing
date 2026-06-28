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

    double buffer[2 * POINTS_PER_ITER];

    long local_inside = 0;
    long local_total  = 0;
    long global_inside = 0;
    long global_total  = 0;

    double t_start = MPI_Wtime();

    if (rank == 0) {
        printf("MPI Monte Carlo Pi (Server = Rank %d)\n", SERVER);
        printf("Total processes = %d\n\n", size);
    }

    /* Server initializes RNG */
    if (rank == SERVER) {
        srand(time(NULL));
    }

    for (int iter = 0; iter < MAX_ITERS; iter++) {

        /* Server generates random points */
        if (rank == SERVER) {
            for (int i = 0; i < 2 * POINTS_PER_ITER; i++) {
                buffer[i] = (double)rand() / RAND_MAX;
            }
        }

        /* Broadcast random numbers from server */
        MPI_Bcast(buffer, 2 * POINTS_PER_ITER,
                  MPI_DOUBLE, SERVER, MPI_COMM_WORLD);

        /* Workers compute */
        if (rank != SERVER) {
            for (int i = 0; i < POINTS_PER_ITER; i++) {
                double x = buffer[2 * i];
                double y = buffer[2 * i + 1];

                if (x * x + y * y <= 1.0)
                    local_inside++;

                local_total++;
            }
        }
    }

    /* Global reduction */
    MPI_Allreduce(&local_inside, &global_inside,
                  1, MPI_LONG,MPI_SUM, MPI_COMM_WORLD);

    MPI_Allreduce(&local_total, &global_total,
                  1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);

    double pi_est = 4.0 * global_inside / global_total;
    double t_end = MPI_Wtime();

    if (rank == 0) {
        printf("Total samples = %ld\n", global_total);
        printf("Estimated Pi  = %.6f\n", pi_est);
        printf("Execution time = %.6f seconds\n",
               t_end - t_start);
    }

    MPI_Finalize();
    return 0;
}

