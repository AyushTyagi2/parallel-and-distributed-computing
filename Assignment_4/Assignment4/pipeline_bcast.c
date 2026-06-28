#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

#define CHUNK_SIZE 1024   // 1 KB chunks (can change)

void pipeline_broadcast(char *buffer, int total_size, int root, MPI_Comm comm)
{
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int prev = rank - 1;
    int next = rank + 1;

    int num_chunks = (total_size + CHUNK_SIZE - 1) / CHUNK_SIZE;

    for (int i = 0; i < num_chunks; i++)
    {
        int offset = i * CHUNK_SIZE;
        int chunk = CHUNK_SIZE;

        if (offset + chunk > total_size)
            chunk = total_size - offset;

        if (rank == root)
        {
            if (next < size)
                MPI_Send(buffer + offset, chunk, MPI_CHAR, next, 0, comm);
        }
        else
        {
            MPI_Recv(buffer + offset, chunk, MPI_CHAR, prev, 0, comm, MPI_STATUS_IGNORE);

            if (next < size)
                MPI_Send(buffer + offset, chunk, MPI_CHAR, next, 0, comm);
        }
    }
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc < 2)
    {
        if (rank == 0)
            printf("Usage: mpirun -np <p> ./pipeline <message_size>\n");
        MPI_Finalize();
        return 0;
    }

    int msg_size = atoi(argv[1]);
    char *buffer = malloc(msg_size);

    int root = 0;

    if (rank == root)
        for (int i = 0; i < msg_size; i++)
            buffer[i] = 'A';

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    pipeline_broadcast(buffer, msg_size, root, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double end = MPI_Wtime();

    if (rank == 0)
        printf("%d %d %f\n", size, msg_size, end - start);

    free(buffer);
    MPI_Finalize();
    return 0;
}

