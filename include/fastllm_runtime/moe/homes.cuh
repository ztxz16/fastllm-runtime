#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace flrt::moe {
// The cache has exactly one serial producer.
// LRU has already assigned distinct destinations and protected all hits.
// Keep the OLD owners separately until all CTAs finish moving the payload.
struct ExchangeView {
    int32_t *homes = nullptr, *owners = nullptr;
    int exclusive = 0;
    // Each miss has one unique key, destination and previous owner. Permanent
    // slots trade homes. A revocable slot keeps the record's CPU copy intact.
    __device__ __forceinline__ int exchange(int key, int slot) const {
        const int row = homes[key];
        if (slot < exclusive && row >= 0) {
            homes[owners[slot]] = row;
            homes[key] = ~slot;
            owners[slot] = key;
        }
        return row;
    }
    // One device counter follows the exclusive owners. A cache serializes
    // foreground refills and graph-tail promotions, even across streams.
    __host__ __device__ unsigned *Arrivals() const {
        return reinterpret_cast<unsigned *>(owners + exclusive);
    }
};

__device__ __forceinline__ void CommitExpertExchange(ExchangeView view, int base, const int32_t *experts,
                                                     const int32_t *slots, const int32_t *count) {
    for (int i = threadIdx.x; i < *count; i += blockDim.x) {
        const int slot = slots[i];
        if (slot >= view.exclusive) continue;
        view.exchange(base + experts[i], slot);
    }
}
} // namespace flrt::moe
