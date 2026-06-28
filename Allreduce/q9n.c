#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>

#define NUM_POINTS 1000000   // fixed, safe number

int main(int argc, char *argv[]) {

    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    // Seed random generator differently on each rank
    srand(time(NULL) + rank);

    long local_inside = 0;
    long local_total = NUM_POINTS / size;

    for (long i = 0; i < local_total; i++) {
        double x = (double)rand() / RAND_MAX;
        double y = (double)rand() / RAND_MAX;

        if (x * x + y * y <= 1.0) {
            local_inside++;
        }
    }

    long global_inside = 0;
    long global_total = 0;

    MPI_Allreduce(&local_inside, &global_inside,
                  1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);

    MPI_Allreduce(&local_total, &global_total,
                  1, MPI_LONG, MPI_SUM, MPI_COMM_WORLD);

    double pi_est = 4.0 * global_inside / global_total;

    if (rank == 0) {
        printf("Estimated Pi = %.6f using %ld points\n",
               pi_est, global_total);
    }

    MPI_Finalize();
    return 0;
}

