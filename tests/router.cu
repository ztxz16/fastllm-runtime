#include <fastllm_runtime/router.cuh>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
#define CUDA_OK(call) do { auto err=(call); if (err!=cudaSuccess) { std::fprintf(stderr,"%d: %s\n",__LINE__,cudaGetErrorString(err)); return 1; } } while(false)

using Plan = flrt::cuda::Router256Top8;
// Check the production selector for each actual build target, even without a GPU.
constexpr bool validRouterShapes(int sm) {
    for (int rows = 1; rows <= 8; ++rows) {
        if (!Plan::supports(sm, rows, 2048) || !Plan::supports(sm, rows, 4096) ||
            Plan::supports(sm, rows, 288) || Plan::supports(sm, rows, 4160)) return false;
    }
    return !Plan::supports(sm, 0, 2048) && !Plan::supports(sm, 9, 2048);
}
static_assert(validRouterShapes(FLRT_TEST_SM));
static_assert(!Plan::supports(60, 1, 2048) && Plan::sharedBytes(8, 4096) == 32768);

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count)!=cudaSuccess || !count) return 77;
    cudaDeviceProp props;
    CUDA_OK(cudaGetDeviceProperties(&props,0));
    const int sm = props.major*10 + props.minor;
    if (sm != FLRT_TEST_SM) return 77;
    float *x, *partials, *scores;
    half *weights;
    int *ids, *counter;
    CUDA_OK(cudaMalloc(&x,8*4096*sizeof(float)));
    CUDA_OK(cudaMalloc(&weights,256*4096*sizeof(half)));
    CUDA_OK(cudaMalloc(&partials,Plan::partialFloats(8)*sizeof(float)));
    CUDA_OK(cudaMalloc(&scores,64*sizeof(float)));
    CUDA_OK(cudaMalloc(&ids,64*sizeof(int)));
    CUDA_OK(cudaMalloc(&counter,sizeof(int)));
    CUDA_OK(cudaMemset(counter,0,sizeof(int)));
    std::mt19937 gen(41);
    int trials = 0;
    for (int m : {256,320,2048,4096}) {
        std::vector<float> h(8*m);
        std::vector<half> w(256*m);
        // Powers-of-two fractions keep every dot product exactly representable.
        for (auto &v : h) v = (int(gen()%31)-15)/128.f;
        std::fill_n(h.begin(),m,0.f); // deterministic tie breaking
        for (auto &v : w) v = __float2half((int(gen()%31)-15)/128.f);
        CUDA_OK(cudaMemcpy(x,h.data(),h.size()*sizeof(float),cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(weights,w.data(),w.size()*sizeof(half),cudaMemcpyHostToDevice));
        for (int n = 1; n <= 8; ++n) {
            constexpr float scale=1.25f;
            for (int rep=0;rep<2;++rep) {
                if (!flrt::cuda::route256Top8(sm,x,weights,ids,scores,n,m,scale,
                                           partials,counter,cudaStreamPerThread)) return 2;
            }
            float p[64]; int top[64], remaining;
            CUDA_OK(cudaDeviceSynchronize());
            CUDA_OK(cudaMemcpy(p,scores,n*8*sizeof(float),cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(top,ids,n*8*sizeof(int),cudaMemcpyDeviceToHost));
            CUDA_OK(cudaMemcpy(&remaining,counter,sizeof(int),cudaMemcpyDeviceToHost));
            if (remaining) return 3;
            for (int b=0;b<n;++b) {
                double ref[256]{};
                int order[256];
                std::iota(order,order+256,0);
                for (int i=0;i<256;++i) for (int j=0;j<m;++j)
                    ref[i] += h[b*m+j]*__half2float(w[i*m+j]);
                std::stable_sort(order,order+256,[&](int a,int b){return ref[a]>ref[b];});
                double sum=0;
                for (int k=0;k<8;++k) sum+=std::exp(ref[order[k]]);
                for (int k=0;k<8;++k) {
                    const double value=scale*std::exp(ref[order[k]])/sum;
                    if (top[8*b+k]!=order[k] || !(std::abs(p[8*b+k]-value)<1.e-6)) {
                        std::fprintf(stderr,"width=%d rows=%d row=%d top=%d id=%d/%d score=%g/%g\n",
                                     m,n,b,k,top[8*b+k],order[k],p[8*b+k],value);
                        return 4;
                    }
                }
            }
            ++trials;
        }
    }
    CUDA_OK(cudaFree(x)); CUDA_OK(cudaFree(weights)); CUDA_OK(cudaFree(counter));
    CUDA_OK(cudaFree(partials)); CUDA_OK(cudaFree(ids)); CUDA_OK(cudaFree(scores));
    std::printf("sm=%d router256_top8 cases=%d PASS\n",sm,trials);
}
