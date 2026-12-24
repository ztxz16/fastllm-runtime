#pragma once
#include <fastllm_runtime/moe/homes.cuh>
#include <fastllm_runtime/moe/lru.cuh>
#include <fastllm_runtime/moe/records.cuh>

namespace flrt::moe {
// A one-table cache uses the same [begin,end) descriptor as partitioned
// caches. The descriptor is stable across capture, shrink and re-expansion.
static __global__ void SetSpan(int *span, int n) {
    span[0] = 0;
    span[1] = n;
}

template<int Experts, int Threads, int Queries>
__device__ __forceinline__ void ResolveRoutes(ExpertCacheView view, int *ids, int n,
                                              int *missing, int *dest, int *count) {
    static_assert(Experts % Threads == 0 && Threads % 32 == 0);
    // Reads of the complete input tile finish before any route is rewritten.
    expert_cache_detail::LruEnsureBlock<Threads, Experts / Threads, Queries>(
        view, ids, 0, Experts, n, ids, missing, dest, count, expert_cache_detail::AlwaysAdmit{});
}

template<int Experts>
__global__ void SeedExperts(ExpertCacheView view, int *hostRow, int base, const int *order) {
    int i = threadIdx.x;
    int key = order ? order[i] : i;
    if (i < base) {
        view.slotKeys[i] = key;
        view.keyToSlot[key] = i;
        hostRow[key] = ~i;
        hostRow[Experts + i] = key;
    } else {
        hostRow[key] = i - base;
    }
}

template<int Experts>
__device__ __forceinline__ void MapMisses(int *hostRow, int base, int *missing, const int *dest, int count) {
    ExchangeView view{hostRow, hostRow + Experts, base};
    for (int i = threadIdx.x; i < count; i += blockDim.x)
        missing[i] = view.exchange(missing[i], dest[i]);
}

template<int Experts, int Threads, int Queries>
__global__ void PlanExperts(ExpertCacheView view, int *ids, int n, int *missing, int *dest, int *count,
                            int *hostRow, int base, int stage = -1) {
    // Temporary rows have no persistent owner. The LRU skips their
    // out-of-range keys and appends only permanent exchanges to the plan.
    int i = threadIdx.x;
    int temp = stage >= 0 && i < n ? ids[i] - Experts : -1;
    ResolveRoutes<Experts, Threads, Queries>(view, ids, n, missing, dest, count);
    if (hostRow) {
        __syncthreads();
        MapMisses<Experts>(hostRow, base, missing, dest, *count);
        if (stage >= 0) {
            __syncthreads();
            if (temp >= 0 && temp < Experts) {
                int j = atomicAdd(count, 1);
                missing[j] = hostRow[temp];
                ids[i] = dest[j] = Experts + stage + i;
                if (view.missCount) atomicAdd(view.missCount, 1ull);
            }
        }
    }
}

// With at least half of all experts resident, one swap pass is sufficient.
// Consume victims first, then overlap the unaffected working set with the swap.
// Per-key metadata aliases the route sort scratch, dead during these passes.
template<int Experts, class Placement>
__global__ void Partition(int *routes, int *order, int *sorted, int n, ExpertCacheView v, int *map, int *source, int *dest, int *length,
                          int base, Placement placement) {
    __shared__ int count[Experts], offset[Experts], score[Experts], victims[Experts], miss[Experts];
    __shared__ bool peer[Experts];
    __shared__ int total, missing;
    int k = threadIdx.x;
    count[k] = 0;
    if (!k) total = missing = 0;
    __syncthreads();
    for (int i = k; i < n; i += Experts) atomicAdd(count + routes[i], 1);
    __syncthreads();
    // CUDA graph replay can have a different number of KV-backed slots.
    // Empty borrowed slots precede occupied slots in victim order.
    v.RefreshSpan();
    const int active = v.liveSlots ? v.slotCount : v.slots;
    if (active < base || active > Experts || v.slotBegin != 0) {
        if (!k) *length = 0;
        sorted[Experts + k] = 0;
        return;
    }
    int old = v.keyToSlot[k];
    int occupant = k < active ? v.slotKeys[k] : -1;
    score[k] = occupant >= 0 ? count[occupant] : -1;
    peer[k] = k < active && placement.locate(k) < 0;
    int size = count[k];
    int id = old < 0 && size ? atomicAdd(&missing, 1) : -1;
    if (id >= 0) miss[id] = k;
    int start = size ? atomicAdd(&total, size) : 0;
    offset[k] = start;
    __syncthreads();
    if (k < active) {
        // Split large exchanges across the two PCIe links. Keep the original
        // global order for small plans and when KV lends temporary slots.
        bool split = active == base && placement.total == active && missing >= 64;
        int rank = 0;
        for (int i = 0; i < active; ++i)
            rank += (!split || peer[i] == peer[k]) && (score[i] < score[k] || (score[i] == score[k] && i < k));
        if (split) {
            // Order: selected local, selected peer, remaining local, remaining peer.
            int local = min(placement.local, max((missing + 1) / 2, missing - (active - placement.local)));
            if (peer[k]) rank += rank < missing - local ? local : placement.local;
            else if (rank >= local) rank += missing - local;
        }
        victims[rank] = k;
    }
    for (int i = k; i < n; i += Experts) order[atomicAdd(offset + routes[i], 1)] = i;
    __syncthreads();
    // slot -> victim rank. All old mappings above have been consumed.
    if (k < active) score[victims[k]] = k;
    if (!k) {
        *length = missing;
        *v.hitCount += n - missing;
        *v.missCount += missing;
        *v.step += n + 1;
    }
    __syncthreads();
    if (k < missing) {
        dest[k] = victims[k];
        source[k] = miss[k];
    }
    if (k < active) {
        int incoming = score[k] < missing ? miss[score[k]] : occupant;
        v.slotKeys[k] = incoming;
        v.lastUsed[k] = incoming < 0 ? 0 : *v.step - n + count[incoming];
    }
    int phase = id >= 0 ? 2 : old >= 0 && score[old] >= missing ? 1 : 0;
    int slot = id >= 0 ? victims[id] : old;
    v.keyToSlot[k] = phase == 0 ? -1 : slot;
    sorted[k] = start;
    sorted[Experts + k] = size;
    sorted[2 * Experts + k] = phase * Experts + slot;
    __syncthreads();
    MapMisses<Experts>(map, base, source, dest, missing);
}

// The layout returns the destination owned by this rank, or nullptr for
// another rank. Replicated sources and staged rows never require writeback.
template<int Experts, int Words, class Layout>
__global__ void FillExperts(Layout layout, const int *source, const int *dest, const int *count) {
    for (int i = blockIdx.y; i < *count; i += gridDim.y) {
        const int slot = dest[i];
        if (auto *dst = layout.destination(slot))
            TransferRecord(dst, layout.source(source[i]), Words, slot < layout.exclusive());
    }
}

// Retire the overlapping suffix before KV writes. At full residency restore
// identity slot IDs so the regular GPU graph needs no replay or indirection.
template<int Experts>
__global__ void ResizeCache(ExpertCacheView view, int active,
                            int *missing, int *dest, int *count) {
    int i = threadIdx.x;
    if (active == Experts) {
        __shared__ int total;
        if (!i) total = 0;
        __syncthreads();
        if (view.slotKeys[i] != i) {
            int j = atomicAdd(&total, 1);
            missing[j] = dest[j] = i;
        }
        __syncthreads();
        if (!i) *count = total;
        view.keyToSlot[i] = view.slotKeys[i] = i;
        view.lastUsed[i] = 0;
    } else if (i >= active && i < view.slots) {
        InvalidateSlot(i, view.slotKeys, view.keyToSlot, view.hostKeyToSlot, view.lastUsed);
    }
}
} // namespace flrt::moe
