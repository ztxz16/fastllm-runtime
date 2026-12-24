#pragma once
#include <fastllm_runtime/memory/budget.h>
#include <fastllm_runtime/moe/layout.h>
#include <algorithm>
#include <stdexcept>
#include <vector>

namespace flrt::moe {
// Each borrower has one fixed floor. A column (or a VMM round) must be
// available from every contributing lane/pool. Retire readers before
// publishing the new bound. A failed transition leaves the old bound valid.
class LoanWindow {
    std::vector<size_t> available;
public:
    void reset(size_t lenders) { available.assign(lenders, SIZE_MAX); }
    void add(size_t blocks) { available.push_back(blocks); }
    size_t size() const { return available.size(); }

    template<class Resize>
    void update(size_t lender, size_t units, size_t limit, Resize resize) {
        auto &old = available.at(lender);
        if (units == old) return;
        size_t next = std::min(limit, units);
        for (size_t i = 0; i < available.size(); ++i)
            if (i != lender) next = std::min(next, available[i]);
        resize(next);
        old = units;
    }
};

// A linear KV buffer grows downwards by rows. A complete expert column
// grows upwards across all layers. A lane may retain a saved prefix.
class ColumnLoans {
    LoanWindow window;
public:
    void reset(size_t lanes) { window.reset(lanes); }

    template<class Publish, class Retire>
    void reserve(size_t lane, int used, int rows, size_t rowBytes, size_t stride,
                 int floor, int limit, int records, int &active, Publish publish, Retire retire) {
        if (rows < 0 || used < 0 || floor < 0 || floor > limit || limit > records)
            throw std::invalid_argument("invalid expert loan bounds");
        const size_t freeRows = rows > used ? size_t(rows - used) : 0;
        window.update(lane, freeRows, size_t(rows), [&](size_t minimum) {
            const int next = memory::KvLoan::slots(floor, limit, int(minimum), 0, rowBytes, stride);
            if (next == active) return;
            publish(next);
            if (next < active || next == records) retire(next);
            active = next;
        });
    }
};

// A fixed format partition lends its tail to prefill. Physical offsets
// of elastic records in the next partition may be interleaved, so infer the
// fixed end from the final two records, never from the next partition.
struct WorkspaceLease {
    using Range = std::pair<int, int>;
    struct Region { size_t offset, bytes; };
    std::vector<Range> ranges;
    std::vector<Region> regions;
    size_t bytes = 0;
    int slots = 0;
};

inline WorkspaceLease PlanWorkspace(const std::vector<CacheSlotSpan> &layers,
        const std::vector<uint64_t> &offsets, size_t capacity, size_t request,
        int minimum, int exclusive = 0) {
    if (!request || request > SIZE_MAX - 255 || minimum < 1 || exclusive < 0) return {};
    request = (request + 255) & ~size_t(255);
    struct Extent { int begin, end; size_t limit, available; };
    std::vector<Extent> extents;
    for (auto span : layers) {
        if (span.begin < 0 || span.count < 0 || span.count > INT_MAX - span.begin ||
            size_t(span.begin + span.count) > offsets.size()) return {};
        const int keep = std::max(minimum, exclusive - span.begin);
        if (span.count <= keep) continue;
        const int end = span.begin + span.count;
        if (std::any_of(extents.begin(), extents.end(),
                        [end](auto e) { return e.end == end; })) continue;
        const size_t last = offsets[end - 1], prev = offsets[end - 2];
        if (last <= prev || last > capacity || last - prev > capacity - last) return {};
        const size_t limit = (last + (last - prev)) & ~size_t(255);
        const auto start = offsets[span.begin + keep];
        if (start >= limit) continue;
        const auto size = (limit - start) & ~uint64_t(255);
        if (size) extents.push_back({span.begin + keep, end, limit, size_t(size)});
    }
    std::sort(extents.begin(), extents.end(), [](auto a, auto b) {
        return a.available != b.available ? a.available > b.available : a.begin < b.begin;
    });
    WorkspaceLease result;
    for (const auto &e : extents) {
        const size_t wanted = std::min(request - result.bytes, e.available);
        int start = e.end;
        size_t size = 0;
        while (start > e.begin && size < wanted) {
            const auto first = offsets[--start];
            if (first < e.limit) size = (e.limit - first) & ~uint64_t(255);
        }
        if (!size) continue;
        result.regions.push_back({e.limit - size, size});
        result.ranges.emplace_back(start, e.end);
        result.bytes += size;
        result.slots += e.end - start;
        if (result.bytes >= request) return result;
    }
    return {};
}

// An incomplete round is rolled back unless it covers every requested
// record. Aliases never increase the number of physical allocations.
template<class Storage, class Pools, class Alias>
size_t MapRounds(Storage &target, const Pools &pools, size_t limit,
                 size_t roundBytes, size_t required, Alias alias) {
    for (size_t round = 0; round < limit; ++round) {
        const auto start = target.Mapped();
        for (const auto &pool : pools)
            if (!alias(target, pool, round) || target.Mapped() >= required) break;
        if (target.Mapped() >= required && target.Mapped() > start) return round + 1;
        if (target.Mapped() - start != roundBytes) {
            target.RollbackAliases(start);
            return round;
        }
    }
    return limit;
}

// A compressed writer grows from the front. Only complete device blocks
// at the opposite end can be lent. Never alias the CPU part of a tiered map.
template<class Storage>
struct TailPool {
    const Storage &storage;
    size_t blocks, blockBytes, stride, ratio;
    size_t available(size_t tokens) const {
        if (!ratio || !stride || !blockBytes) return 0;
        const size_t rows = tokens / ratio + (tokens % ratio != 0);
        if (rows > SIZE_MAX / stride) return 0;
        const size_t bytes = rows * stride;
        const size_t used = bytes / blockBytes + (bytes % blockBytes != 0);
        return blocks > used ? blocks - used : 0;
    }
    bool alias(Storage &target, size_t block) const {
        return block < blocks && target.Alias(storage, blocks - 1 - block);
    }
};

// One reservation per live request. Reduce all KV writers and lanes to the
// smallest safe tail. Reclaim before restoring a prefix or executing a graph.
template<class Storage>
struct TailLoans {
    std::vector<TailPool<Storage>> pools;
    std::vector<size_t> reserved;
    size_t live = 0, limit = 0, roundBytes = 0;
    bool bind(Storage &target, size_t fixed, size_t stride, size_t extra, size_t lanes) {
        if (!lanes || !stride || !extra || extra > (SIZE_MAX - fixed) / stride ||
            target.Mapped() != target.Committed() || fixed > target.Mapped() || pools.empty()) return false;
        reserved.assign(lanes, 0);
        const size_t needed = fixed + extra * stride;
        size_t rounds = SIZE_MAX;
        for (const auto &p : pools) {
            if (p.blocks < 2 || !p.blockBytes || p.blockBytes > SIZE_MAX - roundBytes) return false;
            roundBytes += p.blockBytes;
            rounds = std::min(rounds, p.blocks - 1);
        }
        limit = MapRounds(target, pools, rounds, roundBytes, needed,
            [](auto &dst, const auto &p, size_t block) { return p.alias(dst, block); });
        if (!limit || target.Mapped() - fixed < stride) {
            target.RollbackAliases(target.Committed());
            limit = 0;
            return false;
        }
        return true;
    }
    template<class Resize>
    void reserve(size_t lane, size_t tokens, Resize resize) {
        if (lane >= reserved.size()) throw std::out_of_range("invalid KV loan lane");
        size_t used = tokens;
        for (size_t i = 0; i < reserved.size(); ++i)
            if (i != lane) used = std::max(used, reserved[i]);
        size_t next = limit;
        for (const auto &p : pools) next = std::min(next, p.available(used));
        if (next != live) resize(next);
        reserved.at(lane) = tokens;
        live = next;
    }
};

// Allocation-time planner. One round aliases a whole VMM block from each
// pool. A short final round is valid only if it completes all partitions.
struct PageLoans {
    struct Partition { int begin, minimum, maximum; size_t stride; };
    std::vector<Partition> parts;
    LoanWindow lenders;
    size_t roundBytes = 0, rounds = 0, live = 0, fixedBytes;
    explicit PageLoans(size_t fixed) : fixedBytes(fixed) {}

    template<class Storage, class Loan>
    CacheSlotPlan bind(Storage &storage, const std::vector<Loan *> &pools,
                       const std::vector<CacheSlotSpan> &layers, const std::vector<uint64_t> &offsets,
                       int owned, int metadataSlots, bool indexed) {
        if (owned <= 0 || pools.empty() || offsets.empty() || metadataSlots <= 0 ||
            offsets.size() >= size_t(metadataSlots) || storage.Mapped() != storage.Committed() ||
            storage.Committed() < fixedBytes || rounds) return {};
        struct Group {
            int records = 0;
            CacheSlotSpan span;
            size_t stride = 0;
            std::vector<uint64_t> offsets;
        };
        std::map<int, Group> groups;
        for (auto span : layers) {
            if (!span.count) continue;
            if (span.begin < 0 || span.count < 0 || span.count > INT_MAX - span.begin ||
                size_t(span.begin + span.count) > offsets.size()) return {};
            auto &g = groups[span.begin];
            if (g.records > INT_MAX - owned || (g.records && span.count != g.span.count)) return {};
            g.records += owned;
            g.span = span;
        }
        if (groups.empty() || (!indexed && groups.size() > 1)) return {};
        size_t required = fixedBytes, next = 0;
        for (auto &[id, g] : groups) {
            if (next != size_t(id)) return {};
            next += g.span.count;
            g.offsets.assign(offsets.begin() + id, offsets.begin() + next);
            const size_t end = next == offsets.size() ? fixedBytes : offsets[next];
            if (end <= g.offsets.back()) return {};
            g.stride = end - g.offsets.back();
            const size_t extra = std::max(0, g.records - g.span.count);
            if (extra > (SIZE_MAX - required) / g.stride) return {};
            required += extra * g.stride;
        }
        if (next != offsets.size() || required == fixedBytes) return {};
        size_t limit = SIZE_MAX;
        roundBytes = 0;
        for (auto *pool : pools) {
            if (pool->free < 2 || !pool->blockBytes || pool->blockBytes > SIZE_MAX - roundBytes) return {};
            limit = std::min(limit, pool->free - 1);
            roundBytes += pool->blockBytes;
        }
        limit = std::min(limit, 1 + (required - fixedBytes - 1) / roundBytes);
        rounds = MapRounds(storage, pools, limit, roundBytes, required,
            [](auto &dst, const auto *pool, size_t block) { return dst.Alias(pool->storage, block); });
        if (!rounds) return {};
        CacheSlotPlan result;
        result.bytes = fixedBytes;
        int count = int(offsets.size());
        // Balance residency fractions, including mixed strides and ranks
        // with uneven expert ownership, without changing fixed addresses.
        while (count < metadataSlots) {
            Group *best = nullptr;
            for (auto &entry : groups) {
                auto &g = entry.second;
                if (g.offsets.size() >= size_t(g.records) ||
                    g.stride > storage.Mapped() - result.bytes) continue;
                if (!best || g.offsets.size() * best->records < best->offsets.size() * g.records)
                    best = &g;
            }
            if (!best) break;
            best->offsets.push_back(result.bytes);
            result.bytes += best->stride;
            ++count;
        }
        if (size_t(count) == offsets.size()) {
            storage.RollbackAliases(storage.Committed());
            rounds = 0;
            return {};
        }
        result.offsets.reserve(count);
        for (auto &entry : groups) {
            auto &g = entry.second;
            int begin = int(result.offsets.size()), size = int(g.offsets.size());
            parts.push_back({begin, g.span.count, size, g.stride});
            g.span = {begin, size};
            result.offsets.insert(result.offsets.end(), g.offsets.begin(), g.offsets.end());
        }
        for (auto span : layers)
            result.layers.push_back(span.count ? groups.at(span.begin).span : CacheSlotSpan{count, 0});
        for (auto *pool : pools) lenders.add(pool->free);
        return result;
    }

    // No allocation or map insertion after binding. The model adapter owns
    // the device fence and retires old views before returning to its KV writer.
    template<class Invalidate, class Availability>
    void resize(size_t next, size_t committed, size_t mapped, const std::vector<uint64_t> &offsets,
                std::map<int, int> &ends, int &slots, uint64_t &bytes,
                Invalidate invalidate, Availability availability) const {
        const auto limit = memory::KvLoan::mappedLimit(fixedBytes, committed, mapped, next, roundBytes);
        slots = 0;
        bytes = fixedBytes;
        for (const auto &p : parts) {
            const auto first = offsets.begin() + p.begin + p.minimum;
            const auto last = offsets.begin() + p.begin + p.maximum;
            const auto bound = limit < p.stride ? first : std::upper_bound(first, last, limit - p.stride);
            const int end = int(bound - offsets.begin());
            int &old = ends.at(p.begin);
            if (end < old) invalidate(end, old - end);
            availability(old, end);
            old = end;
            slots += end - p.begin;
            bytes += (end - p.begin - p.minimum) * p.stride;
        }
    }
};
} // namespace flrt::moe
