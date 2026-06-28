#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ALG "MPI"

int main(int argc,char**argv)
{
    MPI_Init(&argc,&argv);

    int rank,p;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&p);

    int n=atoi(argv[1]);
    char *buf=malloc(n);

    if(rank==0) memset(buf,'A',n);

    MPI_Barrier(MPI_COMM_WORLD);
    double t1=MPI_Wtime();

    MPI_Bcast(buf,n,MPI_CHAR,0,MPI_COMM_WORLD);

    MPI_Barrier(MPI_COMM_WORLD);
    double t2=MPI_Wtime();

    if(rank==0)
        printf("%s %d %d %f\n",ALG,p,n,t2-t1);

    free(buf);
    MPI_Finalize();
}

