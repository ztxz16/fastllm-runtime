#pragma once
#include "router.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

namespace flrt::cuda {
template <int MAX_B, int SK, bool PDL>
__global__ __launch_bounds__(128)
void Router256Top8Kernel(
        const float * __restrict__ input,
        const half * __restrict__ weight,
        float * __restrict__ partials,
        int * __restrict__ arriveCounter,
        int32_t * __restrict__ outIndex,
        float * __restrict__ outScore,
        int n, int m, float routeScale) {
    extern __shared__ float sx[];
    constexpr int EXPERTS = 256;
    constexpr int TOPK = 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int tile = blockIdx.x;   // 0..31 (8 experts/CTA -> 256 experts)
    const int sp = blockIdx.y;     // 0..SK-1
    const int kPerSplit = m / SK;
    const int kStart = sp * kPerSplit;
    const int e0 = tile * 8 + warp * 2;
    const int e1 = e0 + 1;
    const half *wPtr0 = weight + size_t(e0) * m + kStart;
    const half *wPtr1 = weight + size_t(e1) * m + kStart;

    // Preload constant router weights before PDL wait so weight DRAM latency
    // overlaps with the tail of the preceding kernel (e.g., HcTcUp256Kernel).
    uint4 w0a{}, w1a{}, w0b{}, w1b{};
    if (kPerSplit == 512) {
        const int c0 = lane * 8;
        w0a = __ldg(reinterpret_cast<const uint4 *>(wPtr0 + c0));
        w1a = __ldg(reinterpret_cast<const uint4 *>(wPtr1 + c0));
        w0b = __ldg(reinterpret_cast<const uint4 *>(wPtr0 + c0 + 256));
        w1b = __ldg(reinterpret_cast<const uint4 *>(wPtr1 + c0 + 256));
    }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) {
        cudaGridDependencySynchronize();
    }
#endif

    for (int b = 0; b < n; ++b) {
        const float *src = input + size_t(b) * m + kStart;
        float *dst = sx + size_t(b) * kPerSplit;
        for (int c = tid * 4; c < kPerSplit; c += 128 * 4) {
            *reinterpret_cast<float4 *>(dst + c) = *reinterpret_cast<const float4 *>(src + c);
        }
    }
    __syncthreads();

    float acc0[MAX_B];
    float acc1[MAX_B];
#pragma unroll
    for (int b = 0; b < MAX_B; ++b) { acc0[b] = 0.0f; acc1[b] = 0.0f; }

    auto accumChunk = [&](int col, const uint4 &wv0, const uint4 &wv1) {
        const half2 *h0 = reinterpret_cast<const half2 *>(&wv0);
        const half2 *h1 = reinterpret_cast<const half2 *>(&wv1);
        const float2 f00 = __half22float2(h0[0]);
        const float2 f01 = __half22float2(h0[1]);
        const float2 f02 = __half22float2(h0[2]);
        const float2 f03 = __half22float2(h0[3]);
        const float2 f10 = __half22float2(h1[0]);
        const float2 f11 = __half22float2(h1[1]);
        const float2 f12 = __half22float2(h1[2]);
        const float2 f13 = __half22float2(h1[3]);
#pragma unroll
        for (int b = 0; b < MAX_B; ++b) {
            if (b < n) {
                const float *xb = sx + size_t(b) * kPerSplit + col;
                const float4 a0 = *reinterpret_cast<const float4 *>(xb);
                const float4 a1 = *reinterpret_cast<const float4 *>(xb + 4);
                acc0[b] = fmaf(a0.x, f00.x, acc0[b]);
                acc0[b] = fmaf(a0.y, f00.y, acc0[b]);
                acc0[b] = fmaf(a0.z, f01.x, acc0[b]);
                acc0[b] = fmaf(a0.w, f01.y, acc0[b]);
                acc0[b] = fmaf(a1.x, f02.x, acc0[b]);
                acc0[b] = fmaf(a1.y, f02.y, acc0[b]);
                acc0[b] = fmaf(a1.z, f03.x, acc0[b]);
                acc0[b] = fmaf(a1.w, f03.y, acc0[b]);

                acc1[b] = fmaf(a0.x, f10.x, acc1[b]);
                acc1[b] = fmaf(a0.y, f10.y, acc1[b]);
                acc1[b] = fmaf(a0.z, f11.x, acc1[b]);
                acc1[b] = fmaf(a0.w, f11.y, acc1[b]);
                acc1[b] = fmaf(a1.x, f12.x, acc1[b]);
                acc1[b] = fmaf(a1.y, f12.y, acc1[b]);
                acc1[b] = fmaf(a1.z, f13.x, acc1[b]);
                acc1[b] = fmaf(a1.w, f13.y, acc1[b]);
            }
        }
    };
    if (kPerSplit == 512) {
        const int c0 = lane * 8;
        accumChunk(c0, w0a, w1a);
        accumChunk(c0 + 256, w0b, w1b);
    } else {
        for (int col = lane * 8; col < kPerSplit; col += 256) {
            const uint4 wv0 = __ldg(reinterpret_cast<const uint4 *>(wPtr0 + col));
            const uint4 wv1 = __ldg(reinterpret_cast<const uint4 *>(wPtr1 + col));
            accumChunk(col, wv0, wv1);
        }
    }

#pragma unroll
    for (int b = 0; b < MAX_B; ++b) {
        if (b < n) {
            float v0 = acc0[b], v1 = acc1[b];
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                v0 += __shfl_xor_sync(0xffffffffu, v0, d);
                v1 += __shfl_xor_sync(0xffffffffu, v1, d);
            }
            if (lane == 0) {
                float *dst = partials + (size_t(b) * SK + sp) * EXPERTS;
                __stcg(dst + e0, v0);
                __stcg(dst + e1, v1);
            }
        }
    }
    __syncthreads();
    __threadfence();

    __shared__ int sIsLast;
    if (tid == 0) {
        const int arr = atomicAdd(arriveCounter, 1) + 1;
        sIsLast = (arr == 32 * SK) ? 1 : 0;
        if (sIsLast) atomicExch(arriveCounter, 0);
    }
    __syncthreads();
    if (!sIsLast) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
        if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
        return;
    }

    __threadfence();
    for (int b = warp; b < n; b += 4) {
        const float *rowPartials = partials + size_t(b) * SK * EXPERTS;
        float vals[8];
        int eids[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            eids[i] = lane * 4 + i;
            eids[4 + i] = 128 + lane * 4 + i;
            vals[i] = 0.0f;
            vals[4 + i] = 0.0f;
        }
#pragma unroll
        for (int sIdx = 0; sIdx < SK; ++sIdx) {
            const float *p = rowPartials + size_t(sIdx) * EXPERTS;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                vals[i] += __ldcg(p + lane * 4 + i);
                vals[4 + i] += __ldcg(p + 128 + lane * 4 + i);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (!isfinite(vals[j])) vals[j] = -1.0e38f;
        }

        float myTopVal = -1.0e38f;
        int myTopId = 256;

#pragma unroll
        for (int step = 0; step < TOPK; ++step) {
            float bestV = vals[0];
            int bestI = eids[0];
            int bestSlot = 0;
#pragma unroll
            for (int j = 1; j < 8; ++j) {
                if (vals[j] > bestV || (vals[j] == bestV && eids[j] < bestI)) {
                    bestV = vals[j];
                    bestI = eids[j];
                    bestSlot = j;
                }
            }
            float wV = bestV;
            int wI = bestI;
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                const float oV = __shfl_xor_sync(0xffffffffu, wV, d);
                const int oI = __shfl_xor_sync(0xffffffffu, wI, d);
                if (oV > wV || (oV == wV && oI < wI)) {
                    wV = oV;
                    wI = oI;
                }
            }
            if (bestI == wI) {
                vals[bestSlot] = -1.0e38f;
                eids[bestSlot] = 1024;
            }
            if (lane == step) {
                myTopVal = wV;
                myTopId = wI;
            }
        }

        const float maxKey = __shfl_sync(0xffffffffu, myTopVal, 0);
        const float value = (lane < TOPK && isfinite(myTopVal)) ? expf(myTopVal - maxKey) : 0.0f;
        float sum = value;
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        if (!isfinite(sum) || fabsf(sum) < 1.e-20f) sum = 1.0f;
        if (lane < TOPK) {
            const int safeId = (myTopId >= 0 && myTopId < EXPERTS) ? myTopId : lane;
            __stcg(outIndex + size_t(b) * TOPK + lane, safeId);
            __stcg(outScore + size_t(b) * TOPK + lane, value / sum * routeScale);
        }
    }
    __syncthreads();
    __threadfence();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900 && CUDART_VERSION >= 12000
    if constexpr (PDL) cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Partials need Router256Top8::partialFloats(n) floats. Each concurrent stream
// needs a separate zeroed counter. The last CTA resets it for serial replay.
inline bool route256Top8(int sm, const float *input, const half *weight, int32_t *outIndex,
                        float *outScore, int n, int m, float routeScale,
                        float *partials, int *counter, cudaStream_t stream) {
    if (!Router256Top8::supports(sm, n, m) || !input || !weight || !outIndex ||
        !outScore || !partials || !counter ||
        ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(weight)) & 15))
        return false;
    constexpr int SK = Router256Top8::splits;
    const size_t smemBytes = Router256Top8::sharedBytes(n, m);
    auto launch = [&](auto maxBTag) -> bool {
        constexpr int MAX_B = decltype(maxBTag)::value;
        const dim3 grid(32, SK);
#if !defined(USE_ROCM) && CUDART_VERSION >= 12000
        if (sm >= 90) {
            cudaLaunchAttribute attr{};
            attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr.val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = grid;
            cfg.blockDim = dim3(128);
            cfg.dynamicSmemBytes = smemBytes;
            cfg.stream = stream;
            cfg.attrs = &attr;
            cfg.numAttrs = 1;
            if (cudaLaunchKernelEx(&cfg, Router256Top8Kernel<MAX_B, SK, true>,
                    input, weight,
                    partials, counter, outIndex,
                    outScore, n, m, routeScale) == cudaSuccess) {
                return true;
            }
        }
#endif
        Router256Top8Kernel<MAX_B, SK, false><<<grid, 128, smemBytes, stream>>>(
            input, weight,
            partials, counter, outIndex,
            outScore, n, m, routeScale);
        return cudaGetLastError() == cudaSuccess;
    };
    if (n == 1) return launch(std::integral_constant<int, 1>{});
    if (n <= 2) return launch(std::integral_constant<int, 2>{});
    if (n <= 4) return launch(std::integral_constant<int, 4>{});
    return launch(std::integral_constant<int, 8>{});
}
} // namespace flrt::cuda
