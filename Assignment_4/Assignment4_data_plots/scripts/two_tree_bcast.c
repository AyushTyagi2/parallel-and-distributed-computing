#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void two_tree_broadcast(char *buf, int n, int root, MPI_Comm comm)
{
    int rank, p;
    MPI_Comm_rank(comm,&rank);
    MPI_Comm_size(comm,&p);

    int half = n/2;
    char *bufA = buf;
    char *bufB = buf + half;

    int rel = (rank - root + p) % p;
    int max_steps = 0;
    while((1<<max_steps) < p) max_steps++;

    for(int step=0; step<max_steps; step++)
{
    int mask = 1<<step;
    int partner = rel ^ mask;

    if(partner >= p) continue;

    int real_partner = (partner + root)%p;

    /* ---- TREE A ---- */
    if((rel & mask)==0)
    {
        MPI_Send(bufA, half, MPI_CHAR,
                 real_partner, 10+step, comm);
    }
    else
    {
        MPI_Recv(bufA, half, MPI_CHAR,
                 real_partner, 10+step, comm,
                 MPI_STATUS_IGNORE);
    }

    /* ---- TREE B ---- */
    if((rel & mask)==0)
    {
        MPI_Send(bufB, n-half, MPI_CHAR,
                 real_partner, 50+step, comm);
    }
    else
    {
        MPI_Recv(bufB, n-half, MPI_CHAR,
                 real_partner, 50+step, comm,
                 MPI_STATUS_IGNORE);
    }
}

}

int main(int argc,char**argv)
{
    MPI_Init(&argc,&argv);

    int rank,p;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&p);

    if(argc<2){
        if(rank==0)
            printf("usage: mpirun -np P ./prog size\n");
        MPI_Finalize();
        return 0;
    }

    int n=atoi(argv[1]);
    char *buf = malloc(n);

    if(rank==0)
        memset(buf,'A',n);

    MPI_Barrier(MPI_COMM_WORLD);
    double t1=MPI_Wtime();

    two_tree_broadcast(buf,n,0,MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t2=MPI_Wtime();

    if(rank==0)
        printf("%d %d %f\n",p,n,t2-t1);

    free(buf);
    MPI_Finalize();
}

