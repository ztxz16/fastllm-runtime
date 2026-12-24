#pragma once
#include <fastllm_runtime/kv/pages.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <type_traits>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

// This path uses normalized pre-RoPE keys for page retrieval and stores
// post-RoPE K/V rows. Page allocation and tensor views belong to the caller.
namespace flrt::kv::tiered {
    inline void Check(cudaError_t error) {
        if (error != cudaSuccess) throw std::runtime_error(std::string("KVMem CUDA: ") + cudaGetErrorString(error));
    }

    template<class T>
    __global__ void IndexKeys(const T *keys, float *sums, int oldTokens, int tokens,
                              int pageLen, int width, int firstPage) {
        int feature = blockIdx.x * blockDim.x + threadIdx.x;
        int page = firstPage + blockIdx.y;
        if (feature >= width) return;
        int start = max(oldTokens, page * pageLen);
        int end = min(oldTokens + tokens, (page + 1) * pageLen);
        float value = 0;
        for (int t = start; t < end; ++t) value += (float)keys[(t - oldTokens) * width + feature];
        sums[(size_t)page * width + feature] += value;
    }

    template<class T>
    __global__ void ScorePages(const T *query, const float *sums, float *scores,
                               int pages, int oldTokens, int pageLen, int heads,
                               int kvHeads, int dim) {
        int page = blockIdx.x, head = blockIdx.y;
        int kvHead = head / (heads / kvHeads);
        float value = 0;
        for (int d = threadIdx.x; d < dim; d += blockDim.x) {
            value += (float)query[head * dim + d] * sums[((size_t)page * kvHeads + kvHead) * dim + d];
        }
        __shared__ float partial[256];
        partial[threadIdx.x] = value;
        __syncthreads();
        for (int stride = blockDim.x / 2; stride > 0; stride /= 2) {
            if (threadIdx.x < stride) partial[threadIdx.x] += partial[threadIdx.x + stride];
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            int count = min(pageLen, oldTokens - page * pageLen);
            scores[(size_t)head * pages + page] = partial[0] / (count * sqrtf((float)dim));
        }
    }

    template<class T, class Stored>
    __global__ void AppendKV(const T *k, const T *v, Stored *cacheK, Stored *cacheV,
                             const int *slots, int oldTokens, int tokens,
                             int pageLen, int heads, int dim) {
        size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= (size_t)heads * tokens * dim) return;
        int d = i % dim, t = (i / dim) % tokens, h = i / ((size_t)tokens * dim);
        int logical = oldTokens + t;
        int slot = slots[logical / pageLen - oldTokens / pageLen];
        size_t dst = (((size_t)slot * pageLen + logical % pageLen) * heads + h) * dim + d;
        if constexpr (std::is_same_v<T, Stored>) {
            cacheK[dst] = k[i];
            cacheV[dst] = v[i];
        } else {
            cacheK[dst] = Stored(static_cast<float>(k[i]));
            cacheV[dst] = Stored(static_cast<float>(v[i]));
        }
    }

    template<bool restore, class Page>
    void TransferPages(const std::vector<Page> &batch, void *keys, void *values,
                       size_t onePageBytes, cudaStream_t stream) {
        if (batch.empty()) return;
        try {
            for (const auto &page : batch) {
                uint8_t *key = (uint8_t*)keys + (size_t)page.slot * onePageBytes;
                uint8_t *value = (uint8_t*)values + (size_t)page.slot * onePageBytes;
                if constexpr (restore) {
                    Check(cudaMemcpyAsync(key, page.data, onePageBytes, cudaMemcpyHostToDevice, stream));
                    Check(cudaMemcpyAsync(value, page.data + onePageBytes, onePageBytes, cudaMemcpyHostToDevice, stream));
                } else {
                    Check(cudaMemcpyAsync(page.data, key, onePageBytes, cudaMemcpyDeviceToHost, stream));
                    Check(cudaMemcpyAsync(page.data + onePageBytes, value, onePageBytes, cudaMemcpyDeviceToHost, stream));
                }
            }
            Check(cudaStreamSynchronize(stream));
        } catch (...) {
            // Callback buffers must outlive every submitted transfer,
            // including when a later submission in the batch fails.
            cudaStreamSynchronize(stream);
            throw;
        }
    }

    inline void AggregateScores(std::vector<float> &scores, std::vector<float> &logits,
                                int qHeads, int oldPages) {
        scores.assign(oldPages, 0.0f);
        for (int h = 0; h < qHeads; ++h) {
            float *row = logits.data() + (size_t)h * oldPages;
            float peak = *std::max_element(row, row + oldPages);
            double total = 0;
            for (int p = 0; p < oldPages; ++p) { row[p] = std::exp(row[p] - peak); total += row[p]; }
            if (!(total > 0) || !std::isfinite(total)) throw std::runtime_error("KVMem: non-finite retrieval scores");
            for (int p = 0; p < oldPages; ++p) scores[p] += row[p] / (total * qHeads);
        }
    }
} // namespace flrt::kv::tiered
