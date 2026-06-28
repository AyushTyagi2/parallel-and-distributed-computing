#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

// Binary tree broadcast function
void binary_tree_broadcast(int *data, int count, int root, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int step = 1;
    while (step < size) {
        if (rank < step && rank + step < size) {
            // Sender sends to rank + step
            MPI_Send(data, count, MPI_INT, rank + step, 0, comm);
        } else if (rank >= step && rank < step * 2) {
            // Receiver receives from rank - step
            MPI_Recv(data, count, MPI_INT, rank - step, 0, comm, MPI_STATUS_IGNORE);
        }
        step *= 2; // Move to next tree level
    }
}

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int data;
    if (rank == 0) {
        data = 42; // Root initializes data
        printf("Root process %d broadcasting value %d\n", rank, data);
    }

    // Perform binary tree broadcast
    binary_tree_broadcast(&data, 1, 0, MPI_COMM_WORLD);

    printf("Process %d received value %d\n", rank, data);

    MPI_Finalize();
    return 0;
}

