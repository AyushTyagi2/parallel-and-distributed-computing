#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define CHUNK 1024

void pipelined_tree_bcast(char *buffer, int total, int root, MPI_Comm comm)
{
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int rel = (rank - root + size) % size;

    int parent = (rel == 0) ? -1 : (rel - 1) / 2;
    int left = 2 * rel + 1;
    int right = 2 * rel + 2;

    int left_real  = (left  < size) ? (left  + root) % size : -1;
    int right_real = (right < size) ? (right + root) % size : -1;
    int parent_real = (parent >= 0) ? (parent + root) % size : -1;

    int chunks = (total + CHUNK - 1) / CHUNK;

    for (int i = 0; i < chunks; i++)
    {
        int offset = i * CHUNK;
        int size_chunk = CHUNK;
        if (offset + size_chunk > total)
            size_chunk = total - offset;

        // receive from parent
        if (rel != 0)
        {
            MPI_Recv(buffer + offset, size_chunk, MPI_CHAR,
                     parent_real, i, comm, MPI_STATUS_IGNORE);
        }

        // send to children
        if (left_real != -1)
            MPI_Send(buffer + offset, size_chunk, MPI_CHAR,
                     left_real, i, comm);

        if (right_real != -1)
            MPI_Send(buffer + offset, size_chunk, MPI_CHAR,
                     right_real, i, comm);
    }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank;int p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD,&p);

    if (argc < 2)
    {
        if (rank == 0)
            printf("Usage: mpirun -np P ./prog message_size\n");
        MPI_Finalize();
        return 0;
    }

    int size = atoi(argv[1]);
    char *buffer = malloc(size);

    if (rank == 0)
        for (int i = 0; i < size; i++)
            buffer[i] = 'A';

    MPI_Barrier(MPI_COMM_WORLD);
    double t1 = MPI_Wtime();

    pipelined_tree_bcast(buffer, size, 0, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t2 = MPI_Wtime();

    if (rank == 0)
        printf("%d %d %f\n", p, size, t2 - t1);

    free(buffer);
    MPI_Finalize();
}

