#pragma once
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <new>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace flrt::memory {
// Metadata lives in the backing region. It never needs a process heap
// allocation and a block can be returned from any worker.
namespace bins {
struct alignas(16) Header {
    size_t extent;
    size_t extra;
};
static_assert(sizeof(Header) == 16);
constexpr size_t payloadBin = 1u << 14;
inline size_t binBytes(unsigned index) noexcept {
    const size_t bytes = size_t(1) << index;
    return bytes >= payloadBin ? bytes + sizeof(Header) : bytes;
}
inline unsigned ceilLog2(size_t need) noexcept {
    const size_t last = std::max<size_t>(31, need - 1);
#ifdef _MSC_VER
    unsigned long bit;
    _BitScanReverse64(&bit, last);
    return bit + 1;
#else
    return 64 - __builtin_clzll(last);
#endif
}
inline unsigned binIndex(size_t payload) noexcept {
    const size_t need = payload + sizeof(Header);
    return ceilLog2(need > payloadBin ? std::max(payload, payloadBin) : need);
}
inline size_t blockBytes(size_t payload) noexcept {
    return binBytes(binIndex(payload));
}
} // namespace bins

// Address-ordered, coalescing list. The caller supplies synchronization.
class FreeSpans {
    struct Span { size_t bytes; Span *next; };
    Span *head = nullptr;
public:
    void *take(size_t bytes) noexcept {
        auto **link = &head;
        while (*link && (*link)->bytes < bytes) link = &(*link)->next;
        if (!*link) return nullptr;
        auto *block = *link;
        auto *next = block->next;
        if (block->bytes != bytes) {
            const size_t rest = block->bytes - bytes;
            next = new (reinterpret_cast<std::byte *>(block) + bytes) Span{rest, next};
        }
        *link = next;
        return block;
    }
    void put(void *p, size_t bytes) noexcept {
        auto **link = &head;
        Span *left = nullptr;
        while (*link && uintptr_t(*link) < uintptr_t(p)) {
            left = *link;
            link = &left->next;
        }
        auto *right = *link;
        if (right && uintptr_t(p) + bytes == uintptr_t(right)) {
            bytes += right->bytes;
            right = right->next;
        }
        if (left && uintptr_t(left) + left->bytes == uintptr_t(p)) {
            left->bytes += bytes;
            left->next = right;
        } else {
            *link = new (p) Span{bytes, right};
        }
    }
};

// Small requests use shared size classes. Large requests are either sized
// by the model's bin estimator, or rounded to a multiple of 64 KiB for
// variable-size prompts. Both policies recycle adjacent large ranges.
enum class Sizing { PayloadBins, Slabs };
template<Sizing sizing>
class HostArena {
    using Header = bins::Header;
    struct Node { Node *next; };
    struct alignas(64) Bin {
        std::mutex lock;
        std::atomic<Node *> head{nullptr};
        void *pop() noexcept {
            if (!head.load(std::memory_order_relaxed)) return nullptr;
            std::lock_guard<std::mutex> g(lock);
            Node *n = head.load(std::memory_order_relaxed);
            if (n) head.store(n->next, std::memory_order_relaxed);
            return n;
        }
        void push(void *p) noexcept {
            std::lock_guard<std::mutex> g(lock);
            head.store(new (p) Node{head.load(std::memory_order_relaxed)}, std::memory_order_relaxed);
        }
    };
    static constexpr size_t slab = 65536;
    static constexpr unsigned shards = 32;
    static constexpr unsigned small = 11;
    Bin shared[17];
    Bin local[small + 1][shards];
    std::mutex extentLock;
    FreeSpans free;
    std::byte *base = nullptr;
    size_t capacity = 0;
    std::atomic<size_t> cursor{0}, used{0}, peak{0}, borrows{0};

    static unsigned lane() noexcept {
        static std::atomic<unsigned> seq{0};
        static thread_local const unsigned id = seq.fetch_add(1, std::memory_order_relaxed) % shards;
        return id;
    }
    void *recycle(unsigned index) noexcept {
        if (index > small) return shared[index].pop();
        unsigned home = lane();
        for (unsigned i = 0; i < shards; ++i)
            if (void *p = local[index][(home + i) % shards].pop()) return p;
        return nullptr;
    }
    void *extend(size_t bytes) noexcept {
        std::lock_guard<std::mutex> g(extentLock);
        if (bytes > slab) {
            if (void *p = free.take(bytes)) return p;
        }
        size_t pos = cursor.load(std::memory_order_relaxed);
        if (bytes > capacity - pos) return nullptr;
        cursor.store(pos + bytes, std::memory_order_relaxed);
        return base + pos;
    }
    static unsigned indexFor(size_t extent) noexcept {
        if constexpr (sizing == Sizing::PayloadBins)
            if (extent > bins::payloadBin) extent -= sizeof(Header);
        return bins::ceilLog2(extent);
    }
public:
    // Backing storage is owned by the engine. Publish only after binding.
    bool bind(void *p, size_t bytes) noexcept {
        if (base || !p || uintptr_t(p) % 16 || bytes < 32 || bytes > (1ull << 41)) return false;
        base = static_cast<std::byte *>(p);
        capacity = bytes;
        return true;
    }
    bool owns(const void *p) const noexcept {
        return uintptr_t(p) - uintptr_t(base) < capacity;
    }
    void *acquire(size_t bytes, size_t alignment) noexcept {
        if (!alignment || (alignment & (alignment - 1)) || bytes > capacity || alignment > capacity)
            return nullptr;
        bytes = std::max<size_t>(bytes, 1);
        alignment = std::max<size_t>(alignment, 16);
        // The base and header are 16-aligned, so at most alignment-16
        // additional bytes are needed to align the payload.
        const size_t padded = bytes + alignment - 16;
        size_t extent;
        if constexpr (sizing == Sizing::PayloadBins) {
            extent = bins::blockBytes(padded);
        } else {
            const size_t need = padded + sizeof(Header);
            extent = need > slab ? (need + slab - 1) & ~(slab - 1)
                                 : (size_t(1) << bins::ceilLog2(need));
        }
        if (extent > capacity) return nullptr;
        void *p = extent <= slab ? recycle(indexFor(extent)) : nullptr;
        if (!p) p = extend(extent);
        if (!p) return nullptr;
        auto address = (uintptr_t(p) + sizeof(Header) + alignment - 1) & ~(alignment - 1);
        new (reinterpret_cast<void *>(address - sizeof(Header))) Header{extent, address - uintptr_t(p)};
        const size_t live = used.fetch_add(extent, std::memory_order_relaxed) + extent;
        size_t high = peak.load(std::memory_order_relaxed);
        while (live > high && !peak.compare_exchange_weak(high, live, std::memory_order_relaxed)) {}
        borrows.fetch_add(1, std::memory_order_relaxed);
        return reinterpret_cast<void *>(address);
    }
    size_t usable(const void *p) const noexcept {
        if (!owns(p)) return 0;
        const auto *h = static_cast<const Header *>(p) - 1;
        return h->extent - h->extra;
    }
    void release(void *p) noexcept {
        const auto h = *(static_cast<Header *>(p) - 1);
        auto *raw = static_cast<std::byte *>(p) - h.extra;
        used.fetch_sub(h.extent, std::memory_order_relaxed);
        if (h.extent > slab) {
            std::lock_guard<std::mutex> g(extentLock);
            free.put(raw, h.extent);
        } else {
            const auto index = indexFor(h.extent);
            (index > small ? shared[index] : local[index][lane()]).push(raw);
        }
    }
    size_t size() const noexcept { return capacity; }
    size_t committed() const noexcept { return cursor.load(std::memory_order_relaxed); }
    size_t current() const noexcept { return used.load(std::memory_order_relaxed); }
    size_t high() const noexcept { return peak.load(std::memory_order_relaxed); }
    size_t count() const noexcept { return borrows.load(std::memory_order_relaxed); }
};

class PinnedArena {
    std::mutex mutex;
    FreeSpans free;
    uintptr_t base = 0;
    size_t capacity = 0;
public:
    bool bind(void *p, size_t bytes) noexcept {
        if (base || !p || uintptr_t(p) % 256 || bytes < 512 || bytes % 256) return false;
        base = uintptr_t(p);
        capacity = bytes;
        free.put(p, bytes);
        return true;
    }
    bool owns(const void *p) const noexcept { return uintptr_t(p) - base < capacity; }
    bool bound() const noexcept { return base != 0; }
    void *acquire(size_t bytes) noexcept {
        if (bytes > SIZE_MAX - 511) return nullptr;
        const size_t extent = (std::max<size_t>(1, bytes) + 511) & ~size_t(255);
        std::lock_guard<std::mutex> g(mutex);
        auto *block = static_cast<std::byte *>(free.take(extent));
        if (!block) return nullptr;
        new (block) size_t(extent);
        return block + 256;
    }
    bool release(void *p) noexcept {
        if (!owns(p)) return false;
        auto *block = static_cast<std::byte *>(p) - 256;
        std::lock_guard<std::mutex> g(mutex);
        free.put(block, *reinterpret_cast<size_t *>(block));
        return true;
    }
};
} // namespace flrt::memory
