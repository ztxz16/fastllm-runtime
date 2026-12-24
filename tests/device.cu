#include <cuda_runtime.h>
#include <cstdio>
int main() {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop,0) != cudaSuccess) return 77;
    std::printf("%d\n",prop.major*10+prop.minor);
}
