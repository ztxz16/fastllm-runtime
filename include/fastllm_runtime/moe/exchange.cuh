#pragma once
#include <fastllm_runtime/moe/split.h>
#include <fastllm_runtime/moe/homes.cuh>

namespace flrt::moe {
// The CPU decode backend owns the planar E4M3 matrices. Only the small
// per-matrix scale vectors need a snapshot; they can live on unrelated pages.
struct MappedNVFP4Expert {
    const uint4 *gate = nullptr, *down = nullptr;
    float scale[3]{};
};

// A prompt runs all its rows in one layer before advancing to the next.
// Save just the suffix covered by the decode reuse window. The cache step
// identifies which layers actually belong to the same pass.
template<int MaxTopK>
struct NVFP4PromptTable {
    static constexpr int window = sizeof(NVFP4Reuse::Mask) * 8;
    unsigned long long end;
    int rows;
    int32_t ids[window * MaxTopK];
};

template<int MaxTopK>
__global__ void RecordNVFP4Prompt(NVFP4PromptTable<MaxTopK> *table, unsigned long long *step,
                                  const int32_t *ids, int rows, int topk, bool borrowed) {
    if (!threadIdx.x) {
        // Borrowed grouped weights bypass the per-row LRU update. Advance
        // its token clock here so all layers agree on the prompt suffix.
        if (borrowed) *step += rows;
        table->end = *step;
        table->rows = rows;
    }
    const int n = min(rows, NVFP4PromptTable<MaxTopK>::window) * topk;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        table->ids[i] = ids[size_t(rows) * topk - n + i];
}

template<int MaxTopK>
__global__ void SeedNVFP4Reuse(const NVFP4PromptTable<MaxTopK> *prompt, NVFP4Reuse *history,
                               int layers, int experts, int topk) {
    const int layer = blockIdx.x, first = blockIdx.y * blockDim.x;
    const auto &table = prompt[layer], &last = prompt[layers - 1];
    const int rows = last.rows;
    if (table.rows != rows || last.end - table.end != size_t(layers - 1 - layer) * rows) return;
    __shared__ unsigned long long touches[256];
    const int lane = threadIdx.x;
    touches[lane] = 0;
    __syncthreads();
    const int n = min(rows, NVFP4PromptTable<MaxTopK>::window);
    for (int i = lane; i < n * topk; i += blockDim.x) {
        const unsigned expert = unsigned(table.ids[i]) - unsigned(first);
        if (expert < blockDim.x) atomicOr(touches + expert, 1ull << (n - 1 - i / topk));
    }
    __syncthreads();
    if (first + lane >= experts || !touches[lane]) return;
    auto &key = history[layer * experts + first + lane];
    const auto epoch = NVFP4Reuse::Sweep(last.end, layers);
    key = {epoch, key.Recent(epoch) | touches[lane]};
}
} // namespace flrt::moe
