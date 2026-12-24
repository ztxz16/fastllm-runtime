#include <fastllm_runtime/sampling/topk.cuh>
#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cmath>
#include <climits>
#include <cstdint>

namespace flrt::topk {
namespace {
constexpr int Threads = 256;
struct Rows { Row row[RowTile]; };
// CUB's stable block sort retains token order at score ties. Every merge
// consumes consecutive original token ranges, so this remains true at every
// level. No full-vocabulary sort or serial per-token heap is needed.
// The ordinary selector signals unusable rows to its caller. The sharded
// sampler instead preserves the numeric candidates and the radix rank of NaNs.
__device__ void StoreCandidate(Candidate *output, Shard *sharded,
        int blocks, int rank, Candidate value, int nanCount) {
    if (blocks == 1 && sharded) {
        sharded[blockIdx.y].candidates[rank] = value;
        if (rank == 0) sharded[blockIdx.y].nanCount = min(nanCount, Capacity);
    } else {
        if (blocks == 1 && rank == 0 && (nanCount || !isfinite(value.score))) value.token = -1;
        output[(size_t(blockIdx.y) * blocks + blockIdx.x) * Capacity + rank] = value;
    }
}

__device__ __forceinline__ uint32_t FloatToDescOrder(float v) {
    const uint32_t bits = __float_as_uint(v);
    const uint32_t asc = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return ~asc;
}
__device__ __forceinline__ float DescOrderToFloat(uint32_t desc) {
    const uint32_t asc = ~desc;
    const uint32_t bits = (asc & 0x80000000u) ? (asc & 0x7fffffffu) : ~asc;
    return __uint_as_float(bits);
}

__device__ __forceinline__ void BitonicSort256U32(uint32_t *s, int tid) {
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const uint32_t a = s[tid], b = s[ixj];
                const bool asc = ((tid & k) == 0);
                if (asc ? (a > b) : (a < b)) { s[tid] = b; s[ixj] = a; }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void BitonicSort256U64(uint64_t *s, int tid) {
    for (int k = 2; k <= 256; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int ixj = tid ^ j;
            if (ixj > tid) {
                const uint64_t a = s[tid], b = s[ixj];
                const bool asc = ((tid & k) == 0);
                if (asc ? (a > b) : (a < b)) { s[tid] = b; s[ixj] = a; }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ uint32_t WarpSort32AscU32(uint32_t v, int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir = ((lane & k) == 0);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const uint32_t o = __shfl_xor_sync(0xffffffffu, v, j);
            const bool takeMax = (((lane & j) != 0) == dir);
            v = takeMax ? max(v, o) : min(v, o);
        }
    }
    return v;
}

__device__ __forceinline__ uint64_t WarpSort32AscU64(uint64_t v, int lane) {
#pragma unroll
    for (int k = 2; k <= 32; k <<= 1) {
        const bool dir = ((lane & k) == 0);
#pragma unroll
        for (int j = k >> 1; j > 0; j >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, v, j);
            const bool takeMax = (((lane & j) != 0) == dir);
            v = takeMax ? (v > o ? v : o) : (v < o ? v : o);
        }
    }
    return v;
}

__device__ __forceinline__ void BitonicMerge64InPlaceU64(uint64_t *a, int lane, int warp) {
    if (warp == 0) {
        const uint64_t x = a[lane], y = a[lane + 32];
        a[lane] = (x < y) ? x : y;
        a[lane + 32] = (x < y) ? y : x;
    }
    __syncthreads();
    if (warp < 2) {
        uint64_t v = a[warp * 32 + lane];
#pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, v, j);
            v = ((lane & j) != 0) ? (v > o ? v : o) : (v < o ? v : o);
        }
        a[warp * 32 + lane] = v;
    }
}

__device__ __forceinline__ void Top64Of256FastU64(uint64_t *s, int tid) {
    const int lane = tid & 31, warp = tid >> 5;
    uint64_t v = WarpSort32AscU64(s[tid], lane);
    const int base64 = (warp & ~1) * 32;
    s[base64 + ((warp & 1) ? (63 - lane) : lane)] = v;
    __syncthreads();
    if ((warp & 1) == 0) {
        const uint64_t x = s[base64 + lane], y = s[base64 + 32 + lane];
        s[base64 + lane] = (x < y) ? x : y;
        s[base64 + 32 + lane] = (x < y) ? y : x;
    }
    __syncthreads();
    v = s[tid];
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const uint64_t o = __shfl_xor_sync(0xffffffffu, v, j);
        v = ((lane & j) != 0) ? (v > o ? v : o) : (v < o ? v : o);
    }
    s[tid] = v;
    __syncthreads();
    if (warp < 2) {
        const int i = warp * 32 + lane;
        const uint64_t x = s[i], y = s[64 + 63 - i];
        s[i] = (x < y) ? x : y;
    } else if (warp < 4) {
        const int i = (warp - 2) * 32 + lane;
        const uint64_t x = s[128 + i], y = s[192 + 63 - i];
        s[128 + i] = (x < y) ? x : y;
    }
    __syncthreads();
    if (warp == 0) {
        const uint64_t x = s[lane], y = s[32 + lane];
        s[lane] = (x < y) ? x : y; s[32 + lane] = (x < y) ? y : x;
    } else if (warp == 2) {
        const uint64_t x = s[128 + lane], y = s[160 + lane];
        s[128 + lane] = (x < y) ? x : y; s[160 + lane] = (x < y) ? y : x;
    }
    __syncthreads();
    if (warp < 2 || (warp >= 4 && warp < 6)) {
        const int idx = (warp < 2) ? (warp * 32 + lane) : (128 + (warp - 4) * 32 + lane);
        uint64_t wv = s[idx];
#pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
            const uint64_t o = __shfl_xor_sync(0xffffffffu, wv, j);
            wv = ((lane & j) != 0) ? (wv > o ? wv : o) : (wv < o ? wv : o);
        }
        s[idx] = wv;
    }
    __syncthreads();
    if (warp < 2) {
        const int i = warp * 32 + lane;
        const uint64_t x = s[i], y = s[128 + 63 - i];
        s[i] = (x < y) ? x : y;
    }
    __syncthreads();
    BitonicMerge64InPlaceU64(s, lane, warp);
    __syncthreads();
}

__device__ __forceinline__ uint32_t Kth64Of256FastU32(uint32_t *s, uint32_t myVal, int tid) {
    const int lane = tid & 31, warp = tid >> 5;
    uint32_t v = WarpSort32AscU32(myVal, lane);
    const int base64 = (warp & ~1) * 32;
    s[base64 + ((warp & 1) ? (63 - lane) : lane)] = v;
    __syncthreads();
    if ((warp & 1) == 0) {
        const uint32_t x = s[base64 + lane], y = s[base64 + 32 + lane];
        s[base64 + lane] = min(x, y); s[base64 + 32 + lane] = max(x, y);
    }
    __syncthreads();
    v = s[tid];
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, v, j);
        v = ((lane & j) != 0) ? max(v, o) : min(v, o);
    }
    s[tid] = v;
    __syncthreads();
    if (warp < 2) {
        const int i = warp * 32 + lane;
        s[i] = min(s[i], s[64 + 63 - i]);
    } else if (warp < 4) {
        const int i = (warp - 2) * 32 + lane;
        s[128 + i] = min(s[128 + i], s[192 + 63 - i]);
    }
    __syncthreads();
    if (warp == 0) {
        const uint32_t x = s[lane], y = s[32 + lane];
        s[lane] = min(x, y); s[32 + lane] = max(x, y);
    } else if (warp == 2) {
        const uint32_t x = s[128 + lane], y = s[160 + lane];
        s[128 + lane] = min(x, y); s[160 + lane] = max(x, y);
    }
    __syncthreads();
    if (warp < 2 || (warp >= 4 && warp < 6)) {
        const int idx = (warp < 2) ? (warp * 32 + lane) : (128 + (warp - 4) * 32 + lane);
        uint32_t wv = s[idx];
#pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
            const uint32_t o = __shfl_xor_sync(0xffffffffu, wv, j);
            wv = ((lane & j) != 0) ? max(wv, o) : min(wv, o);
        }
        s[idx] = wv;
    }
    __syncthreads();
    uint32_t mx = 0u;
    if (warp < 2) {
        const int i = warp * 32 + lane;
        mx = min(s[i], s[128 + 63 - i]);
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, d));
        if (lane == 0) s[warp] = mx;
    }
    __syncthreads();
    return max(s[0], s[1]);
}

// Single-kernel SM70 warp-shuffle TopK-64 + tournament merge (replaces SelectInputFast16 + MergeCandidates!).
template<int Chunks>
__global__ __launch_bounds__(256, 4)
void Sm70VerifyTopK64Single(
        Rows rows, int vocab, uint64_t * __restrict__ wsKeys, int * __restrict__ nanCounts,
        int * __restrict__ rowCounters, Candidate * __restrict__ output) {
    static_assert(Chunks == 8 || Chunks == 16, "Chunks must be 8 or 16");
    using ScanInt = cub::BlockScan<int, Threads>;
    __shared__ union {
        typename ScanInt::TempStorage scan;
        uint32_t maxKeys[256];
    } storage;
    __shared__ uint64_t sSurv[1024];
    __shared__ uint64_t sWork[256];
    __shared__ int sWarpNan[8];
    __shared__ int sCount;
    __shared__ int sIsLast;

    const int chunk = blockIdx.x, row = blockIdx.y;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const auto request = rows.row[row];
    const int blockBase = chunk * (Threads * 16);
    const bool aligned = ((uintptr_t(request.logits + blockBase) & 15) == 0);

    float scores[16];
    float tMax = -INFINITY;
    int nanCount = 0;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int base = blockBase + it * (Threads * 4) + tid * 4;
        if (aligned && base + 4 <= vocab) {
            const float4 f = __ldg(reinterpret_cast<const float4 *>(request.logits + base));
            const float raw[4] = {f.x, f.y, f.z, f.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float val = __fmul_rn(raw[j], request.inverseTemperature);
                nanCount += isnan(val);
                const float sc = isnan(val) ? -INFINITY : (val == 0.f ? 0.f : val);
                scores[it * 4 + j] = sc;
                tMax = fmaxf(tMax, sc);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int tok = base + j;
                const float val = tok < vocab ? __fmul_rn(request.logits[tok], request.inverseTemperature) : -INFINITY;
                nanCount += isnan(val);
                const float sc = isnan(val) ? -INFINITY : (val == 0.f ? 0.f : val);
                scores[it * 4 + j] = sc;
                tMax = fmaxf(tMax, sc);
            }
        }
    }

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) nanCount += __shfl_xor_sync(0xffffffffu, nanCount, d);
    if (lane == 0) sWarpNan[warp] = nanCount;
    if (tid == 0) sCount = 0;
    __syncthreads();
    if (tid == 0) {
        nanCounts[row * Chunks + chunk] =
            (sWarpNan[0] + sWarpNan[1]) + (sWarpNan[2] + sWarpNan[3]) +
            (sWarpNan[4] + sWarpNan[5]) + (sWarpNan[6] + sWarpNan[7]);
    }

    const uint32_t tauOrd = Kth64Of256FastU32(storage.maxKeys, FloatToDescOrder(tMax), tid);
    const float tau = DescOrderToFloat(tauOrd);

    auto packKey = [vocab](float sc, int tok) -> uint64_t {
        const uint32_t id18 = (tok < vocab) ? uint32_t(tok) : ((1u << 18) - 1u);
        return (uint64_t(FloatToDescOrder(sc)) << 18) | id18;
    };

    if (tMax >= tau) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int base = blockBase + it * (Threads * 4) + tid * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = scores[it * 4 + j];
                if (sc >= tau) {
                    const int pos = atomicAdd(&sCount, 1);
                    if (pos < 1024) sSurv[pos] = packKey(sc, base + j);
                }
            }
        }
    }
    __syncthreads();

    int total = sCount;
    if (total > 1024) {
        if (tid == 0) sCount = 0;
        __syncthreads();
        if (tMax > tau) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int base = blockBase + it * (Threads * 4) + tid * 4;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float sc = scores[it * 4 + j];
                    if (sc > tau) {
                        const int pos = atomicAdd(&sCount, 1);
                        if (pos < 1024) sSurv[pos] = packKey(sc, base + j);
                    }
                }
            }
        }
        __syncthreads();
        const int cur = sCount;
        const int need = Capacity - cur;
        if (need > 0) {
            int filled = 0;
            for (int it = 0; it < 4 && filled < need; ++it) {
                const int base = blockBase + it * (Threads * 4) + tid * 4;
                int localEq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) localEq += (scores[it * 4 + j] == tau);
                int off = 0, totEq = 0;
                ScanInt(storage.scan).ExclusiveSum(localEq, off, totEq);
                __syncthreads();
                if (localEq > 0 && filled + off < need) {
                    int w = filled + off;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (scores[it * 4 + j] == tau && w < need) {
                            sSurv[cur + w] = packKey(tau, base + j);
                            ++w;
                        }
                    }
                }
                filled += totEq;
            }
            total = cur + min(filled, need);
        } else {
            total = cur;
        }
        __syncthreads();
    }

    if (total <= 256) {
        if (tid >= total) sSurv[tid] = ~0ULL;
        __syncthreads();
        Top64Of256FastU64(sSurv, tid);
    } else {
        const int nCh = (total + 255) >> 8;
        for (int ch = 0; ch < nCh; ++ch) {
            const int idx = ch * 256 + tid;
            sWork[tid] = idx < total ? sSurv[idx] : ~0ULL;
            __syncthreads();
            Top64Of256FastU64(sWork, tid);
            if (tid < Capacity) sSurv[ch * Capacity + tid] = sWork[tid];
            __syncthreads();
        }
        if (tid >= nCh * Capacity) sSurv[tid] = ~0ULL;
        __syncthreads();
        Top64Of256FastU64(sSurv, tid);
    }

    if (tid < Capacity) wsKeys[(size_t(row) * Chunks + chunk) * Capacity + tid] = sSurv[tid];

    __threadfence();
    __syncthreads();

    if (tid == 0) {
        const int arr = atomicAdd(&rowCounters[row], 1) + 1;
        sIsLast = (arr == Chunks) ? 1 : 0;
        if (sIsLast) atomicExch(&rowCounters[row], 0);
    }
    __syncthreads();
    if (!sIsLast) return;

    const uint64_t *rowWs = wsKeys + size_t(row) * Chunks * Capacity;
    constexpr int Total = Chunks * Capacity;
#pragma unroll
    for (int i = tid; i < Total; i += 256) {
        uint64_t kv;
        asm volatile("ld.global.cg.u64 %0, [%1];\n" : "=l"(kv) : "l"(rowWs + i));
        sSurv[i] = kv;
    }
    int totalNan = 0;
    if (tid == 0) {
        for (int ch = 0; ch < Chunks; ++ch) totalNan += nanCounts[row * Chunks + ch];
    }
    __syncthreads();

    for (int stride = Chunks >> 1; stride >= 1; stride >>= 1) {
        for (int pBase = 0; pBase < stride; pBase += 4) {
            const int p = pBase + (warp >> 1);
            if (p < stride) {
                uint64_t *a = sSurv + p * 64;
                uint64_t *b = sSurv + (p + stride) * 64;
                const int i = (warp & 1) * 32 + lane;
                const uint64_t x = a[i], y = b[63 - i];
                a[i] = (x < y) ? x : y;
            }
            __syncthreads();
            if (p < stride && (warp & 1) == 0) {
                uint64_t *a = sSurv + p * 64;
                const uint64_t x = a[lane], y = a[32 + lane];
                a[lane] = (x < y) ? x : y;
                a[32 + lane] = (x < y) ? y : x;
            }
            __syncthreads();
            if (p < stride) {
                uint64_t *a = sSurv + p * 64;
                const int i = (warp & 1) * 32 + lane;
                uint64_t wv = a[i];
#pragma unroll
                for (int j = 16; j > 0; j >>= 1) {
                    const uint64_t o = __shfl_xor_sync(0xffffffffu, wv, j);
                    wv = ((lane & j) != 0) ? (wv > o ? wv : o) : (wv < o ? wv : o);
                }
                a[i] = wv;
            }
            __syncthreads();
        }
    }

    if (tid < Capacity) {
        const uint64_t kv = sSurv[tid];
        Candidate outC;
        if (kv == ~0ULL) {
            outC.score = -INFINITY;
            outC.token = -1;
        } else {
            const uint32_t id18 = uint32_t(kv & ((1u << 18) - 1u));
            outC.score = DescOrderToFloat(uint32_t(kv >> 18));
            outC.token = (id18 == ((1u << 18) - 1u)) ? -1 : int(id18);
        }
        if (tid == 0 && (totalNan || !isfinite(outC.score))) outC.token = -1;
        output[size_t(row) * Capacity + tid] = outC;
    }
}

__global__ __launch_bounds__(256, 4)
void SelectInputFast16(Rows rows, int vocab, int blocks, Candidate *output, int *nanCounts, Shard *sharded) {
    using ReduceInt = cub::BlockReduce<int, Threads>;
    using ScanInt = cub::BlockScan<int, Threads>;
    __shared__ union {
        typename ReduceInt::TempStorage reduce;
        typename ScanInt::TempStorage scan;
        uint32_t maxKeys[256];
    } storage;
    __shared__ uint64_t sSurv[1024];
    __shared__ uint64_t sWork[256];
    __shared__ float sTau;
    __shared__ int sCount;
    __shared__ int sNanTotal;

    const auto request = rows.row[blockIdx.y];
    const int blockBase = blockIdx.x * (Threads * 16);
    float scores[16];
    int nanCount = 0;
    float threadMax = -INFINITY;
    const bool aligned = ((uintptr_t(request.logits + blockBase) & 15) == 0);
    const bool compactKey = (vocab < (1 << 18));

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int base = blockBase + it * (Threads * 4) + threadIdx.x * 4;
        if (aligned && base + 4 <= vocab) {
            const float4 v = *reinterpret_cast<const float4*>(request.logits + base);
            const float raw[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float val = __fmul_rn(raw[j], request.inverseTemperature);
                nanCount += isnan(val);
                const float sc = isnan(val) ? -INFINITY : (val == 0.f ? 0.f : val);
                scores[it * 4 + j] = sc;
                threadMax = fmaxf(threadMax, sc);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int tok = base + j;
                const float val = tok < vocab ? __fmul_rn(request.logits[tok], request.inverseTemperature) : -INFINITY;
                nanCount += isnan(val);
                const float sc = isnan(val) ? -INFINITY : (val == 0.f ? 0.f : val);
                scores[it * 4 + j] = sc;
                threadMax = fmaxf(threadMax, sc);
            }
        }
    }

    const int blockNan = ReduceInt(storage.reduce).Sum(nanCount);
    if (!threadIdx.x) {
        nanCounts[blockIdx.y * blocks + blockIdx.x] = blockNan;
        sNanTotal = blockNan;
        sCount = 0;
    }
    __syncthreads();

    // Theorem: the 64th largest of 256 per-thread maxima is <= the true 64th largest element,
    // and at most 63*16 = 1008 elements can be strictly > tau.
    storage.maxKeys[threadIdx.x] = FloatToDescOrder(threadMax);
    __syncthreads();
    BitonicSort256U32(storage.maxKeys, threadIdx.x);
    if (threadIdx.x == Capacity - 1) sTau = DescOrderToFloat(storage.maxKeys[Capacity - 1]);
    __syncthreads();
    const float tau = sTau;

    auto packKey = [&](float sc, int tok) -> uint64_t {
        const uint32_t d = FloatToDescOrder(sc);
        if (compactKey) {
            const uint32_t tid18 = (tok < vocab) ? uint32_t(tok) : ((1u << 18) - 1u);
            return (uint64_t(d) << 18) | tid18;
        }
        const uint32_t id32 = (tok < vocab) ? uint32_t(tok) : uint32_t(INT_MAX);
        return (uint64_t(d) << 32) | id32;
    };

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int base = blockBase + it * (Threads * 4) + threadIdx.x * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float sc = scores[it * 4 + j];
            if (sc >= tau) {
                const int pos = atomicAdd(&sCount, 1);
                if (pos < 1024) {
                    sSurv[pos] = packKey(sc, base + j);
                }
            }
        }
    }
    __syncthreads();

    int total = sCount;
    __syncthreads();
    if (total > 1024) {
        // Guaranteed: at most 63*16 = 1008 elements are strictly > tau.
        if (!threadIdx.x) sCount = 0;
        __syncthreads();
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int base = blockBase + it * (Threads * 4) + threadIdx.x * 4;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float sc = scores[it * 4 + j];
                if (sc > tau) {
                    const int pos = atomicAdd(&sCount, 1);
                    if (pos < 1024) {
                        sSurv[pos] = packKey(sc, base + j);
                    }
                }
            }
        }
        __syncthreads();
        int cur = sCount;
        const int need = Capacity - cur;
        if (need > 0) {
            int filled = 0;
            for (int it = 0; it < 4 && filled < need; ++it) {
                const int base = blockBase + it * (Threads * 4) + threadIdx.x * 4;
                int localEq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) localEq += (scores[it * 4 + j] == tau);
                int off = 0, totEq = 0;
                ScanInt(storage.scan).ExclusiveSum(localEq, off, totEq);
                __syncthreads();
                if (localEq > 0 && filled + off < need) {
                    int w = filled + off;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        if (scores[it * 4 + j] == tau && w < need) {
                            sSurv[cur + w] = packKey(tau, base + j);
                            ++w;
                        }
                    }
                }
                filled += totEq;
            }
            total = cur + min(filled, need);
        } else {
            total = cur;
        }
        __syncthreads();
    }

    const int finalNan = sNanTotal;
    if (total <= Threads) {
        if (threadIdx.x >= total) sSurv[threadIdx.x] = ~0ULL;
        __syncthreads();
        BitonicSort256U64(sSurv, threadIdx.x);
    } else {
        const int nChunks = (total + Threads - 1) >> 8;
        for (int ch = 0; ch < nChunks; ++ch) {
            const int idx = ch * Threads + threadIdx.x;
            sWork[threadIdx.x] = idx < total ? sSurv[idx] : ~0ULL;
            __syncthreads();
            BitonicSort256U64(sWork, threadIdx.x);
            if (threadIdx.x < Capacity) {
                sSurv[ch * Capacity + threadIdx.x] = sWork[threadIdx.x];
            }
            __syncthreads();
        }
        if (threadIdx.x >= nChunks * Capacity) sSurv[threadIdx.x] = ~0ULL;
        __syncthreads();
        BitonicSort256U64(sSurv, threadIdx.x);
    }
    if (threadIdx.x < Capacity) {
        const uint64_t kv = sSurv[threadIdx.x];
        float sc;
        int tok;
        if (kv == ~0ULL) {
            sc = -INFINITY;
            tok = -1;
        } else if (compactKey) {
            const uint32_t id18 = uint32_t(kv & ((1u << 18) - 1u));
            sc = DescOrderToFloat(uint32_t(kv >> 18));
            tok = (id18 == ((1u << 18) - 1u)) ? -1 : int(id18);
        } else {
            const int id = int(uint32_t(kv & 0xffffffffULL));
            sc = DescOrderToFloat(uint32_t(kv >> 32));
            tok = (id == INT_MAX) ? -1 : id;
        }
        StoreCandidate(output, sharded, blocks, threadIdx.x, {sc, tok}, finalNan);
    }
}

template<int Items>
__global__ void SelectInput(Rows rows, int vocab, int blocks, Candidate *output, int *nanCounts, Shard *sharded) {
    using Sort = cub::BlockRadixSort<float, Threads, Items, int>;
    using Reduce = cub::BlockReduce<int, Threads>;
    __shared__ union { typename Sort::TempStorage sort; typename Reduce::TempStorage reduce; } storage;
    float scores[Items]; int ids[Items], nanCount = 0;
    const auto request = rows.row[blockIdx.y];
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int token = blockIdx.x * Threads * Items + threadIdx.x * Items + i;
        float value = token < vocab ? __fmul_rn(request.logits[token], request.inverseTemperature) : -INFINITY;
        nanCount += isnan(value);
        scores[i] = isnan(value) ? -INFINITY : value == 0.f ? 0.f : value;
        ids[i] = token < vocab ? token : INT_MAX;
    }
    nanCount = Reduce(storage.reduce).Sum(nanCount);
    if (!threadIdx.x) nanCounts[blockIdx.y * blocks + blockIdx.x] = nanCount;
    __syncthreads();
    Sort(storage.sort).SortDescending(scores, ids);
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int rank = threadIdx.x * Items + i;
        if (rank < Capacity) {
            int token = ids[i] == INT_MAX ? -1 : ids[i];
            StoreCandidate(output, sharded, blocks, rank, {scores[i], token}, nanCount);
        }
    }
}

template<int Items>
__global__ void MergeCandidates(const Candidate *input, int inputCount, int blocks,
        int vocabBlocks, const int *nanCounts, Candidate *output, Shard *sharded) {
    using Sort = cub::BlockRadixSort<float, Threads, Items, int>;
    __shared__ typename Sort::TempStorage storage;
    float scores[Items]; int ids[Items];
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int offset = blockIdx.x * Threads * Items + threadIdx.x * Items + i;
        Candidate value = offset < inputCount ? input[size_t(blockIdx.y) * inputCount + offset]
            : Candidate{-INFINITY, -1};
        scores[i] = value.score; ids[i] = value.token;
    }
    Sort(storage).SortDescending(scores, ids);
    int nanCount = 0;
    if (blocks == 1 && !threadIdx.x)
        for (int i = 0; i < vocabBlocks; ++i) nanCount += nanCounts[blockIdx.y * vocabBlocks + i];
#pragma unroll
    for (int i = 0; i < Items; ++i) {
        const int rank = threadIdx.x * Items + i;
        if (rank < Capacity) {
            int token = ids[i];
            StoreCandidate(output, sharded, blocks, rank, {scores[i], token}, nanCount);
        }
    }
}

template<int Items>
bool Run(const Operation &c) {
    constexpr int Tile = Threads * Items;
    const int vocabBlocks = (int64_t(c.vocab) + Tile - 1) / Tile;
    for (int begin = 0; begin < c.batch;) {
        const int count = std::min(RowTile, c.batch - begin);
        Rows rows{};
        for (int i=0;i<count;++i) rows.row[i] = c.rows[begin+i];
        Candidate *a = c.workspace.first, *b = c.workspace.second;
        Candidate *out = c.output ? c.output + size_t(begin) * Capacity : nullptr;
        auto *sharded = c.sharded ? c.sharded + begin : nullptr;
        if constexpr (Items == 16) {
            // Fused selection never uses the merge buffer. Its first words
            // are private to this invocation and large enough for all rows.
            int *sm70Counters = (!sharded && (c.sm == 70 || c.sm == 120) &&
                                 (vocabBlocks == 8 || vocabBlocks == 16) &&
                                 c.vocab < (1 << 18) && out != nullptr)
                                    ? reinterpret_cast<int *>(b) : nullptr;
            if (sm70Counters) {
                if (!begin && cudaMemsetAsync(sm70Counters, 0, size_t(count) * sizeof(int), c.stream) != cudaSuccess)
                    return false;
                if (vocabBlocks == 16) {
                    Sm70VerifyTopK64Single<16><<<dim3(16, count), Threads, 0, c.stream>>>(
                        rows, c.vocab, reinterpret_cast<uint64_t *>(a), c.workspace.nanCounts, sm70Counters, out);
                } else {
                    Sm70VerifyTopK64Single<8><<<dim3(8, count), Threads, 0, c.stream>>>(
                        rows, c.vocab, reinterpret_cast<uint64_t *>(a), c.workspace.nanCounts, sm70Counters, out);
                }
                begin += count;
                continue;
            }
            {
                SelectInputFast16<<<dim3(vocabBlocks,count),Threads,0,c.stream>>>(
                    rows, c.vocab, vocabBlocks, vocabBlocks == 1 ? out : a, c.workspace.nanCounts, sharded);
            }
        } else {
            SelectInput<Items><<<dim3(vocabBlocks,count),Threads,0,c.stream>>>(
                rows, c.vocab, vocabBlocks, vocabBlocks == 1 ? out : a, c.workspace.nanCounts, sharded);
        }
        int blocks = vocabBlocks;
        while (blocks > 1) {
            const int inCount = blocks * Capacity;
            if (inCount <= Threads * 2) {
                MergeCandidates<2><<<dim3(1,count),Threads,0,c.stream>>>(
                    a, inCount, 1, vocabBlocks, c.workspace.nanCounts, out, sharded);
                blocks = 1;
            } else if (inCount <= Threads * 4) {
                MergeCandidates<4><<<dim3(1,count),Threads,0,c.stream>>>(
                    a, inCount, 1, vocabBlocks, c.workspace.nanCounts, out, sharded);
                blocks = 1;
            } else {
                const int next = (int64_t(inCount) + Tile - 1) / Tile;
                MergeCandidates<Items><<<dim3(next,count),Threads,0,c.stream>>>(
                    a, inCount, next, vocabBlocks, c.workspace.nanCounts, next == 1 ? out : b, sharded);
                blocks = next; std::swap(a,b);
            }
        }
        begin += count;
    }
    return cudaGetLastError() == cudaSuccess;
}
} // namespace
bool Run(void *opaque, int implementation) {
    const auto &c = *static_cast<Operation *>(opaque);
    if (implementation == 1) return Run<8>(c);
    if (implementation == 2) return Run<16>(c);
    return Run<4>(c);
}
} // namespace flrt::topk
