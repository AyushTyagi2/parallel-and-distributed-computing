#include <mpi.h>
#include <stdio.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
	
    const int manager = 0;

    printf("Hello from rank %d out of %d\n", rank, size);
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    int count = 4;
    int arr[4];
    if (rank == manager){
        //printf("All ranks reached the barrier\n");
	

	for(int i = 0;i<count;i++){
		arr[i] = i+1;
	}
    }
    MPI_Bcast(arr, count, MPI_INT, manager, MPI_COMM_WORLD);
    for(int i = 0;i<count;i++){
	    printf("Rank %d recieved arr[%d] = %d\n", rank, i, arr[i]);
    }
    double t1 = MPI_Wtime();
   // printf("total time taken %lf:",t1-t0);
    MPI_Finalize();
    printf("total time taken: %lf:" , t1-t0);
    return 0;
}

