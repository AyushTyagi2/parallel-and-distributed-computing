#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

void binomial_broadcast(void *buffer, int count, MPI_Datatype datatype,
                        int root, MPI_Comm comm)
{
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);

    int relative_rank = (rank - root + size) % size;

    int mask = 1;
    while (mask < size)
    {
        if (relative_rank < mask)
        {
            int dst = relative_rank + mask;
            if (dst < size)
            {
                int real_dst = (dst + root) % size;
                MPI_Send(buffer, count, datatype, real_dst, 0, comm);
            }
        }
        else if (relative_rank < 2 * mask)
        {
            int src = relative_rank - mask;
            int real_src = (src + root) % size;
            MPI_Recv(buffer, count, datatype, real_src, 0, comm, MPI_STATUS_IGNORE);
        }
        mask <<= 1;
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
            printf("Usage: mpirun -np <p> ./a.out <message_size_bytes>\n");
        MPI_Finalize();
        return 0;
    }

    int msg_size = atoi(argv[1]);

    char *buffer = (char *)malloc(msg_size);

    int root = 0;

    if (rank == root)
    {
        for (int i = 0; i < msg_size; i++)
            buffer[i] = 'A';
    }

    MPI_Barrier(MPI_COMM_WORLD);

    double start = MPI_Wtime();

    binomial_broadcast(buffer, msg_size, MPI_CHAR, root, MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);

    double end = MPI_Wtime();

    if (rank == 0)
    {
        printf("%d %d %f\n", size, msg_size, end - start);
    }

    free(buffer);
    MPI_Finalize();
    return 0;
}

