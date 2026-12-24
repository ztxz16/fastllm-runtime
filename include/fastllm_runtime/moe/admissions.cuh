#pragma once
#include <cuda_runtime_api.h>
#include <climits>
#include <cstddef>
#include <cstdint>

namespace flrt::moe {
// Changes are unique (key,slot) pairs plus an optional exchange count.
// Reserve for the maximum number of slots, including all KV loans. A
// subsequent upload may only reuse these addresses after the reader fence.
struct AdmissionBuffer {
    int32_t *host = nullptr;
    int32_t *device = nullptr;
    size_t capacity = 0;
    static constexpr size_t bytes(size_t slots) noexcept {
        return slots ? (2 * slots + 1) * sizeof(int32_t) : 0;
    }
    bool init(size_t slots) {
        if (capacity || slots > (INT_MAX - 1) / 2) return false;
        if (!slots) return true;
        const auto size = bytes(slots);
        if (cudaHostAlloc(reinterpret_cast<void **>(&host), size, cudaHostAllocDefault) != cudaSuccess)
            return false;
        if (cudaMalloc(reinterpret_cast<void **>(&device), size) != cudaSuccess) {
            cudaFreeHost(host);
            host = nullptr;
            return false;
        }
        capacity = slots;
        return true;
    }
    // Invoked by the cache owner on its device after draining admissions.
    void release() noexcept {
        if (device) cudaFree(device);
        if (host) cudaFreeHost(host);
        device = host = nullptr;
        capacity = 0;
    }
};
} // namespace flrt::moe
