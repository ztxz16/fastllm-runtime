#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace flrt::host {
// One host backend. A single logical shard never applies a memory policy.
struct Topology {
    std::vector<int> nodes;
    std::vector<std::vector<int>> cpus;
    int shards(int workers) const;
    int nodeForCpu(int cpu) const;
};
int shardCount(int nodes, int workers);
const Topology &topology();
// Worker indices are mapped only when multiple allowed memory nodes exist.
// CPU IDs are group*64 + bit on Windows.
bool pinTeamWorker(int index, int workers);
bool distribute(void *base, std::size_t bytes);
std::size_t pageSize();
void *allocate(std::size_t bytes, int physicalNode = -1);
void release(void *base, std::size_t bytes);
bool pinWorker(int cpu, int physicalNode);

struct NodeSet {
    static constexpr unsigned bits = 8 * sizeof(unsigned long);
    std::array<unsigned long, 1024 / bits> words{};
    bool add(int node);
    bool has(int node) const;
    bool bind(void *data, std::size_t bytes, bool migrate = false, bool interleave = false) const;
};

// Only loader threads change their temporary first-touch policy. A failed
// bind can fall back to per-range placement without changing other workers.
class ScopedPolicy {
    NodeSet saved;
    int mode = -1;
    bool changed = false;
public:
    ScopedPolicy();
    ScopedPolicy(const ScopedPolicy &) = delete;
    ScopedPolicy &operator=(const ScopedPolicy &) = delete;
    bool bind(const NodeSet &nodes);
    bool restore();
    ~ScopedPolicy();
};

inline bool matrixSpan(std::size_t shard, int count, std::size_t &stride, std::size_t &bytes) {
    const auto page = pageSize();
    if (count <= 0 || !shard || !page || shard > SIZE_MAX - page) return false;
    stride = (shard + page - 1) / page * page;
    if (std::size_t(count-1) > (SIZE_MAX-shard)/stride) return false;
    bytes = std::size_t(count-1)*stride + shard;
    return true;
}

} // namespace flrt::host
