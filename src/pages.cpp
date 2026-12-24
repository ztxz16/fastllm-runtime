#include <fastllm_runtime/host.h>
#include <fastllm_runtime/kv/pages.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace flrt::kv {
    void KvMemConfig::Validate(int pageLen) const {
        if (!enabled) return;
        if (retrievalInterval <= 0) {
            throw std::invalid_argument("KVMem: retrieval interval must be positive");
        }
        if (pageLen <= 0 || maxTokens < 2 || residentTokens <= 0 ||
            sinkTokens < 0 || recentTokens < pageLen || retrievalTokens < 0 ||
            prefillTokens <= 0 || hostBytes == 0 || maxTokens > std::numeric_limits<int>::max() - pageLen) {
            throw std::invalid_argument("KVMem: invalid cache budgets");
        }
        for (int value : {residentTokens, sinkTokens, recentTokens, retrievalTokens, prefillTokens}) {
            if (value % pageLen != 0) {
                throw std::invalid_argument("KVMem: token budgets must be multiples of the KV page size");
            }
        }
        if ((int64_t)sinkTokens + recentTokens + retrievalTokens + prefillTokens + pageLen > residentTokens) {
            throw std::invalid_argument("KVMem: resident budget must cover sink + recent + retrieval + prefill + one boundary page");
        }
    }

    void KvMemPages::HostRelease::operator()(uint8_t *p) const noexcept {
        flrt::host::release(p, bytes);
    }

    uint8_t *KvMemPages::Storage(int logicalPage) const {
        const int index = logicalPage - config.sinkTokens / pageLen;
        if (index < 0 || size_t(index) >= backing.get_deleter().bytes / pageBytes)
            throw std::logic_error("KVMem: page outside backing range");
        return backing.get() + size_t(index) * pageBytes;
    }

    KvMemPages::KvMemPages(const KvMemConfig &config, int pageLen, size_t pageBytes)
        : config(config), pageLen(pageLen), capacity(0), pageBytes(pageBytes) {
        config.Validate(pageLen);
        if (!config.enabled || !pageBytes || pageLen <= 0) throw std::invalid_argument("KVMem: invalid page store");
        capacity = config.residentTokens / pageLen;
        const size_t count = ((int64_t)config.maxTokens + pageLen - 1) / pageLen;
        if (count > config.hostBytes / pageBytes) {
            throw std::invalid_argument("KVMem: host budget cannot back the configured logical context");
        }
        capacity = std::min(capacity, int(count));
        slots.assign(count, -1);
        owners.assign(capacity, -1);
        keep.reserve(capacity);
        visible.reserve(capacity);
        if (count > size_t(capacity)) {
            // A victim precedes floor((oldTokens - recentTokens)/pageLen).
            // Even on the final append, sink, recent and last pages are never
            // evicted. Reserve at setup, without touching cold payload bytes.
            const size_t coldPages = count - 1 - config.sinkTokens / pageLen - config.recentTokens / pageLen;
            if (coldPages > SIZE_MAX / pageBytes) throw std::length_error("KVMem: backing size overflow");
            const size_t bytes = coldPages * pageBytes;
            backing.get_deleter().bytes = bytes;
            backing.reset(static_cast<uint8_t *>(flrt::host::allocate(bytes)));
            if (!backing) throw std::bad_alloc();
            candidates.reserve(count);
            victims.reserve(capacity);
            reads.reserve(capacity);
            writes.reserve(capacity);
        }
        lastUsed.assign(count, 0);
        backed.assign(count, 0);
    }

    int KvMemPages::Slot(int logicalPage) const {
        if (logicalPage < 0 || logicalPage >= (int)slots.size() || slots[logicalPage] < 0) {
            throw std::out_of_range("KVMem: logical page is not resident");
        }
        return slots[logicalPage];
    }

    void KvMemPages::BeginTransaction(int tokens) {
        if (failed) throw std::runtime_error("KVMem: cache unusable after a failed transfer");
        if (InTransaction() || tokens <= 0 || tokens > config.prefillTokens ||
            tokens > config.maxTokens - stats.tokens) {
            throw std::invalid_argument("KVMem: invalid speculative transaction");
        }
        transactionBase = stats.tokens;
        transactionTokens = tokens;
    }

    void KvMemPages::FinishTransaction(int acceptedTokens) {
        if (failed) throw std::runtime_error("KVMem: cache unusable after a failed transfer");
        if (!InTransaction() || acceptedTokens < 0 || acceptedTokens > stats.tokens - transactionBase) {
            throw std::invalid_argument("KVMem: invalid accepted prefix");
        }
        const int end = transactionBase + acceptedTokens;
        const int count = (end + pageLen - 1) / pageLen;
        // Provisional pages are never cold: one bounded append keeps its
        // entire tail resident. No backup of rejected KV can survive here.
        const int reserved = (stats.tokens + pageLen - 1) / pageLen;
        for (int p = count; p < reserved; ++p) {
            if (slots[p] >= 0) {
                owners[slots[p]] = -1;
                --stats.residentPages;
            }
            slots[p] = -1;
            lastUsed[p] = 0;
            if (backed[p]) stats.hostBytes -= pageBytes;
            backed[p] = 0;
        }
        visible.erase(std::lower_bound(visible.begin(), visible.end(), count), visible.end());
        stats.tokens = end;
        transactionBase = -1;
        transactionTokens = 0;
    }

    const std::vector<int>& KvMemPages::Append(int tokens, const std::vector<float> &scores,
                                             const ReadPages &read, const WritePages &write) {
        if (failed) throw std::runtime_error("KVMem: cache unusable after a failed transfer");
        if (InTransaction() && (stats.tokens != transactionBase || tokens != transactionTokens)) {
            throw std::invalid_argument("KVMem: transaction requires exactly one append of the reserved length");
        }
        if (tokens <= 0 || tokens > config.prefillTokens ||
            tokens > config.maxTokens - stats.tokens) {
            throw std::invalid_argument("KVMem: append exceeds prefill or logical context budget");
        }
        int oldTokens = stats.tokens, end = oldTokens + tokens;
        int pages = (end + pageLen - 1) / pageLen;
        keep.clear();
        if (pages <= capacity) {
            for (int p = 0; p < pages; ++p) keep.push_back(p);
        } else {
            const KvMemPagePolicy policy{capacity, config.sinkTokens / pageLen, config.recentTokens,
                                         config.retrievalTokens / pageLen, pageLen};
            const auto range = policy.RangeFor(oldTokens, pages);
            for (int p = 0; p < range.sink; ++p) keep.push_back(p);
            // Rank complete middle pages, breaking ties in original page order.
            // Attention consumes the selected subset in chronological order.
            if (range.take) {
                candidates.resize(range.recent - range.sink);
                std::iota(candidates.begin(), candidates.end(), range.sink);
                auto score = [&](int p) {
                    return size_t(p) < scores.size() && std::isfinite(scores[p]) ? scores[p] : 0.0f;
                };
                auto cutoff = candidates.begin() + range.take;
                std::partial_sort(candidates.begin(), cutoff, candidates.end(), [&](int a, int b) {
                    const float x = score(a), y = score(b);
                    return x != y ? x > y : a < b;
                });
                std::sort(candidates.begin(), cutoff);
                keep.insert(keep.end(), candidates.begin(), cutoff);
            }
            for (int p = range.recent; p < pages; ++p) keep.push_back(p);
        }
        if (int(keep.size()) > capacity) throw std::logic_error("KVMem: mandatory pages exceed resident budget");

        // Enumerate occupied slots, not the maximum logical context. Keep
        // unselected pages hot when a spare slot can accommodate a miss.
        int missing = 0;
        for (int p : keep) if (slots[p] < 0) ++missing;
        victims.clear();
        const int evict = std::max(0, missing - (capacity - stats.residentPages));
        if (evict) {
            for (int p : owners)
                if (p >= 0 && !std::binary_search(keep.begin(), keep.end(), p)) victims.push_back(p);
            if (evict > int(victims.size())) throw std::logic_error("KVMem: no evictable slot");
            std::partial_sort(victims.begin(), victims.begin() + evict, victims.end(), [&](int a, int b) {
                return lastUsed[a] != lastUsed[b] ? lastUsed[a] < lastUsed[b] : a < b;
            });
            victims.resize(evict);
        }

        // All payload addresses and transfer descriptors are reserved at setup.
        // hostBytes measures populated backups, not virtual address capacity.
        reads.clear();
        writes.clear();
        for (int p : victims) {
            if (int64_t(p + 1) * pageLen > oldTokens) throw std::logic_error("KVMem: attempted partial-page eviction");
        }
        try {
            for (int p : victims) {
                if (!backed[p]) reads.push_back({slots[p], Storage(p)});
            }
            if (!reads.empty()) read(reads);
            stats.hostBytes += reads.size() * pageBytes;
            for (int p : victims) {
                backed[p] = 1;
                owners[slots[p]] = -1;
                slots[p] = -1;
            }
            stats.evictedPages += victims.size();
            int free = 0;
            for (int p : keep) {
                if (slots[p] >= 0) continue;
                while (free < capacity && owners[free] >= 0) ++free;
                if (free == capacity) throw std::logic_error("KVMem: no free slot");
                if (backed[p]) writes.push_back({free, Storage(p)});
                else if (int64_t(p) * pageLen < oldTokens) throw std::logic_error("KVMem: missing host backing");
                slots[p] = free;
                owners[free] = p;
            }
            if (!writes.empty()) write(writes);
            stats.restoredPages += writes.size();
            ++useSequence;
            for (int p : keep) lastUsed[p] = useSequence;
            visible.swap(keep);
            stats.tokens = end;
            stats.residentPages += missing - evict;
        } catch (...) {
            failed = true;
            throw;
        }
        return visible;
    }
}
