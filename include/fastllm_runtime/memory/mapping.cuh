#pragma once
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(__linux__) && !defined(USE_ROCM) && CUDART_VERSION >= 10020
#include <cuda.h>
#include <dlfcn.h>
#endif

namespace flrt::memory {

// Initial mapping, optional startup growth, then virtual aliases of KV blocks.
// Neither growth nor changing ownership moves a pointer held by a graph.
template<class Guard>
class MoeCacheStorage {
public:
    static constexpr size_t kvBlockBytes = size_t(8) << 20;
    MoeCacheStorage() = default;
    MoeCacheStorage(const MoeCacheStorage &) = delete;
    MoeCacheStorage &operator=(const MoeCacheStorage &) = delete;

private:
#if defined(__linux__) && !defined(USE_ROCM) && CUDART_VERSION >= 10020
    struct Driver {
        void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
#define FLRT_VMM_DRIVER(fn) decltype(&fn) fn##Fn = lib ? reinterpret_cast<decltype(&fn)>(dlsym(lib, #fn)) : nullptr
        FLRT_VMM_DRIVER(cuMemGetAllocationGranularity);
        FLRT_VMM_DRIVER(cuMemAddressReserve);
        FLRT_VMM_DRIVER(cuMemAddressFree);
        FLRT_VMM_DRIVER(cuMemCreate);
        FLRT_VMM_DRIVER(cuMemRelease);
        FLRT_VMM_DRIVER(cuMemMap);
        FLRT_VMM_DRIVER(cuMemSetAccess);
        FLRT_VMM_DRIVER(cuMemUnmap);
#undef FLRT_VMM_DRIVER
        bool Available() const {
            return cuMemGetAllocationGranularityFn && cuMemAddressReserveFn && cuMemAddressFreeFn &&
                    cuMemCreateFn && cuMemReleaseFn && cuMemMapFn && cuMemSetAccessFn && cuMemUnmapFn;
        }
    };
    static const Driver &Api() { static Driver driver; return driver; }
    CUmemAllocationProp prop{};
    CUdeviceptr base = 0;
    size_t granule = 0, reserved = 0, initial = 0, extension = 0;

    struct Mapping { size_t offset, bytes; CUmemGenericAllocationHandle handle; };
    std::vector<Mapping> maps;
    bool Map(size_t offset, size_t bytes, CUmemGenericAllocationHandle shared = 0,
             const CUmemAllocationProp *location = nullptr) {
        CUmemGenericAllocationHandle handle = shared;
        const auto &api = Api();
        if (!bytes || offset > reserved || bytes > reserved - offset) return false;
        // KV aliases reuse physical pages. New backing is only legal during setup.
        Guard::check(shared ? "cuMemMap" : "cuMemCreate", bytes);
        // Grow descriptors before mapping. An allocation failure must not leak a mapping.
        if (maps.size() == maps.capacity()) maps.reserve(2 * maps.size() + 1);
        if (!shared && api.cuMemCreateFn(&handle, bytes, location ? location : &prop, 0) != CUDA_SUCCESS) return false;
        auto rc = api.cuMemMapFn(base + offset, bytes, 0, handle, 0);
        if (rc != CUDA_SUCCESS && !shared) api.cuMemReleaseFn(handle);
        if (rc != CUDA_SUCCESS) return false;
        CUmemAccessDesc access{};
        access.location = prop.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        if (api.cuMemSetAccessFn(base + offset, bytes, &access, 1) == CUDA_SUCCESS) {
            maps.push_back({offset, bytes, shared ? 0 : handle});
            return true;
        }
        api.cuMemUnmapFn(base + offset, bytes);
        if (!shared) api.cuMemReleaseFn(handle);
        return false;
    }
    size_t Round(size_t bytes) const { return ((bytes - 1) / granule + 1) * granule; }
public:
    ~MoeCacheStorage() {
        if (!base) return;
        for (auto &m : maps) {
            Api().cuMemUnmapFn(base + m.offset, m.bytes);
            if (m.handle) Api().cuMemReleaseFn(m.handle);
        }
        Api().cuMemAddressFreeFn(base, reserved);
    }
    uint8_t *Init(int device, size_t bytes, size_t maximum, size_t block = 0) {
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;
        const auto &api = Api();
        if (base || !bytes || bytes > maximum || !api.Available() ||
            api.cuMemGetAllocationGranularityFn(&granule, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
            !granule || maximum > SIZE_MAX - granule || block > SIZE_MAX - granule) return nullptr;
        reserved = Round(maximum);
        Guard::check("cuMemAddressReserve", reserved);
        if (api.cuMemAddressReserveFn(&base, reserved, 0, 0, 0) != CUDA_SUCCESS) return nullptr;
        initial = Round(bytes);
        block = block ? Round(block) : initial;
        maps.reserve((initial - 1) / block + 2);
        for (size_t offset = 0; offset < initial; offset += block)
            if (!Map(offset, std::min(block, initial - offset))) return nullptr;
        return reinterpret_cast<uint8_t *>(base);
    }
#if CUDART_VERSION >= 12080
    // HOST_NUMA mappings still need DEVICE access, not host access.
    uint8_t *InitTiered(int device, int node, size_t hot, size_t bytes,
                        size_t &gpuBytes, size_t &hostBytes, size_t block = 0) {
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;
        auto host = prop;
        host.location.type = CU_MEM_LOCATION_TYPE_HOST_NUMA;
        host.location.id = node;
        const auto &api = Api();
        size_t other = 0;
        if (base || !hot || hot > bytes || !api.Available() ||
            api.cuMemGetAllocationGranularityFn(&granule, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
            api.cuMemGetAllocationGranularityFn(&other, &host, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
            !granule || !other) return nullptr;
        granule = std::max(granule, other);
        if (bytes > SIZE_MAX - granule) return nullptr;
        reserved = Round(bytes);
        const size_t split = Round(hot);
        Guard::check("cuMemAddressReserve", reserved);
        if (block > SIZE_MAX - granule) return nullptr;
        block = block ? Round(block) : split;
        maps.reserve((split - 1) / block + 2);
        if (api.cuMemAddressReserveFn(&base, reserved, 0, 0, 0) != CUDA_SUCCESS) return nullptr;
        // Keep a short final block outside the loan. Alias() only receives
        // indices below floor(gpuBytes / BlockBytes()).
        for (size_t offset = 0; offset < split; offset += block)
            if (!Map(offset, std::min(block, split - offset))) return nullptr;
        initial = split;
        if (split < reserved && !Map(split, reserved - split, 0, &host)) return nullptr;
        extension = reserved - split;
        gpuBytes = initial;
        hostBytes = extension;
        return reinterpret_cast<uint8_t *>(base);
    }
#endif
    size_t Committed() const { return initial + extension; }
    size_t Mapped() const { return maps.empty() ? 0 : maps.back().offset + maps.back().bytes; }
    void RollbackAliases(size_t end) {
        while (!maps.empty() && !maps.back().handle && maps.back().offset >= end) {
            const auto &m = maps.back();
            Api().cuMemUnmapFn(base + m.offset, m.bytes);
            maps.pop_back();
        }
    }
    bool Alias(const MoeCacheStorage &pool, size_t block) {
        if (block >= pool.maps.size() || pool.prop.location.id != prop.location.id) return false;
        const auto &m = pool.maps[block];
        return m.handle && Map(Mapped(), m.bytes, m.handle);
    }
    size_t BlockBytes() const { return maps.empty() ? 0 : maps.front().bytes; }
    size_t Limit(size_t extra) const {
        if (!granule || !base) return 0;
        return initial + (std::min(extra, reserved - initial) / granule) * granule;
    }
    bool Grow(size_t bytes) {
        if (extension || bytes > reserved || Mapped() != initial) return false;
        if (bytes <= initial) return true;
        if (!Map(initial, Round(bytes) - initial)) return false;
        extension = Round(bytes) - initial;
        return true;
    }
#else
public:
    uint8_t *Init(int, size_t, size_t, size_t = 0) { return nullptr; }
    size_t Committed() const { return 0; }
    size_t Mapped() const { return 0; }
    void RollbackAliases(size_t) {}
    size_t BlockBytes() const { return 0; }
    bool Alias(const MoeCacheStorage &, size_t) { return false; }
    size_t Limit(size_t) const { return 0; }
    bool Grow(size_t) { return false; }
#endif
};

} // namespace flrt::memory
