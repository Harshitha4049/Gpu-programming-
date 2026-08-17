%%writefile barrier.cu

#include <stdio.h>
#include <cuda_runtime.h>

#define THREADS 256

__global__ void barrierKernel(int *counter)
{
    int tid = threadIdx.x;

    __syncthreads();

    atomicAdd(counter, 1);

    __syncthreads();

    if (tid == 0) {
        printf("All %d threads passed the barrier.\n", blockDim.x);
    }
}

int main()
{
    int *d_counter;
    int h_counter = 0;

    cudaMalloc((void **)&d_counter, sizeof(int));

    cudaMemcpy(d_counter, &h_counter,
               sizeof(int),
               cudaMemcpyHostToDevice);

    barrierKernel<<<1, THREADS>>>(d_counter);

    cudaDeviceSynchronize();

    cudaMemcpy(&h_counter, d_counter,
               sizeof(int),
               cudaMemcpyDeviceToHost);

    printf("Final atomic counter value: %d\n", h_counter);

    cudaFree(d_counter);

    return 0;
}