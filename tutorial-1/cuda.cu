%%writefile cuda.cu

#include <stdio.h>
#include <cuda_runtime.h>

int main() {

    int deviceCount = 0;

    cudaError_t error = cudaGetDeviceCount(&deviceCount);

    if (error != cudaSuccess) {
        printf("CUDA Error: %s\n", cudaGetErrorString(error));
        return 1;
    }

    printf("Number of CUDA Devices: %d\n\n", deviceCount);

    for (int i = 0; i < deviceCount; i++) {

        cudaDeviceProp prop;

        cudaGetDeviceProperties(&prop, i);

        printf("============================================\n");
        printf("       CUDA DEVICE %d PROPERTIES\n", i);
        printf("============================================\n");

        printf("Device Name: %s\n", prop.name);

        printf(" Compute Capability: %d.%d\n",
               prop.major, prop.minor);

        printf("Total Global Memory: %.2f GB\n",
               prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));

        printf(" Shared Memory Per Block: %zu bytes\n",
               prop.sharedMemPerBlock);

        printf(" Registers Per Block: %d\n",
               prop.regsPerBlock);

        printf(" Warp Size: %d\n",
               prop.warpSize);

        printf(" Maximum Threads Per Block: %d\n",
               prop.maxThreadsPerBlock);

        printf(" Maximum Thread Dimensions: %d x %d x %d\n",
               prop.maxThreadsDim[0],
               prop.maxThreadsDim[1],
               prop.maxThreadsDim[2]);

        printf(" Maximum Grid Size: %d x %d x %d\n",
               prop.maxGridSize[0],
               prop.maxGridSize[1],
               prop.maxGridSize[2]);

        printf(" Number of Multiprocessors: %d\n",
               prop.multiProcessorCount);

        printf(" GPU Clock Rate: %.2f GHz\n",
               prop.clockRate / 1000000.0);

        printf(" Memory Clock Rate: %.2f GHz\n",
               prop.memoryClockRate / 1000000.0);

        printf(" L2 Cache Size: %d bytes\n",
               prop.l2CacheSize);

        printf(" Concurrent Kernels Supported: %d\n",
               prop.concurrentKernels);

        printf(" Integrated GPU: %s\n",
               prop.integrated ? "Yes" : "No");



        printf("============================================\n\n");
    }

    return 0;
}