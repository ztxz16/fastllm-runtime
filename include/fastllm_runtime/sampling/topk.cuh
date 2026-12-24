#pragma once
#include <fastllm_runtime/sampling/types.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstddef>

namespace flrt::topk {
inline constexpr int RowTile = 64;
struct Workspace {
    Candidate *first, *second;
    int *nanCounts;
    size_t bytes;
    Workspace(void *base, int batch, int vocab) {
        const size_t blocks = (size_t(vocab) + 1023) / 1024;
        const size_t rows = std::min(batch, RowTile);
        const size_t pairs = rows * blocks * Capacity * sizeof(Candidate);
        bytes = 2 * pairs + ((rows * blocks * sizeof(int) + 255) / 256) * 256;
        first = static_cast<Candidate *>(base);
        second = base ? reinterpret_cast<Candidate *>(static_cast<char *>(base) + pairs) : nullptr;
        nanCounts = base ? reinterpret_cast<int *>(static_cast<char *>(base) + 2 * pairs) : nullptr;
    }
};

struct Operation {
    const Row *rows;
    int batch, vocab;
    Candidate *output;
    Workspace workspace;
    cudaStream_t stream;
    Shard *sharded;
    int sm;
};
// The workspace and outputs must be private to an in-flight operation.
// 0, 1 and 2 select 1024, 2048 and 4096 input values per tile respectively.
bool Run(void *operation, int implementation);
} // namespace flrt::topk
