#include <fastllm_runtime/memory/arena.h>
#include <fastllm_runtime/memory/budget.h>
#include <fastllm_runtime/moe/loans.h>
#include <fastllm_runtime/kv/pages.h>
#include <atomic>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <new>
#include <vector>

#define CHECK(...) do { if (!(__VA_ARGS__)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #__VA_ARGS__); return 1; } } while (0)
using namespace flrt::memory;

// This test process has no CUDA dependency. Count allocations only in the
// prepared page-store interval, including the first actual eviction.
static std::atomic<unsigned> requests{};
void *operator new(size_t n) {
    requests.fetch_add(1, std::memory_order_relaxed);
    if (auto p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void *operator new[](size_t n) { return ::operator new(n); }
void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p, size_t) noexcept { std::free(p); }
void operator delete[](void *p, size_t) noexcept { std::free(p); }

int main() {
    constexpr uint64_t MiB = 1ull << 20;
    CHECK(DeviceBudget{160, 10, 140, 20}.after(50, 20) == 50);
    CHECK(DeviceBudget{135, 25, 140, 20}.available() == 110);
    CHECK(DeviceBudget{13, 2, 6, 7}.available() == 0);
    CHECK(DeviceBudget{10, 33}.after(UINT64_MAX, 2) == 0);
    CHECK(!DeviceBudget{UINT64_MAX}.fits(UINT64_MAX, 1));
    CHECK(DeviceBudget::expertReserve(11ull << 30, true) == 512 * MiB);
    CHECK(DeviceBudget::expertReserve(11ull << 30, false) == 704 * MiB);
    CHECK(CudaCacheRuntimeHeadroom(11ll << 30, 256ll << 20) == 64ll << 20);
    CHECK(recordCount(128, 8, 511) == 3 && recordCount(0, 1, 10) == 0);
    CHECK(KvLoan::mappedLimit(15,16,37,0,12) == 15);
    CHECK(KvLoan::mappedLimit(15,16,37,1,12) == 28);
    CHECK(KvLoan::mappedLimit(15,16,37,SIZE_MAX,12) == 37);
    CHECK(KvLoan::wholeBlocks(SIZE_MAX, 5, 4) == 0);
    for (int used = 0; used <= 257; ++used) {
        const int count = KvLoan::slots(8, 17, 256, used, 384, 8192);
        CHECK(count >= 8 && count <= 17);
        CHECK((count - 8) * 8192 <= std::max(0, 256 - used) * 384);
        CHECK(count == 17 || (count - 7) * 8192 > (256 - used) * 384);
    }
    const auto plan = flrt::moe::PlanDeviceCacheSlots({128, 256, 128, 64}, {0, 1, 0, -1}, 0, 8, 1024, 2);
    CHECK(plan.bytes <= 1024 && plan.layers.size() == 4 && plan.layers[1].count == 0);
    CHECK(plan.layers[0].begin == plan.layers[2].begin && plan.layers[3].count >= 2);

    alignas(256) static std::byte memory[1 << 20];
    PinnedArena pinned;
    CHECK(pinned.bind(memory, 4096) && !pinned.bind(memory, 4096));
    auto a = pinned.acquire(1024), b = pinned.acquire(1280), c = pinned.acquire(1024);
    CHECK(a && b && c && !pinned.acquire(1) && !pinned.acquire(SIZE_MAX));
    CHECK(pinned.release(a) && pinned.release(c) && pinned.release(b));
    CHECK(!pinned.release(nullptr) && pinned.acquire(3840) == a);

    HostArena<Sizing::Slabs> arena;
    CHECK(arena.bind(memory, sizeof(memory)));
    auto big = arena.acquire(200000, 4096);
    CHECK(big && uintptr_t(big)%4096 == 0 && arena.usable(big) >= 200000);
    CHECK(!arena.acquire(10, 3) && !arena.acquire(SIZE_MAX, 64));
    arena.release(big);
    auto water = arena.committed();
    for (int i = 0; i < 100; ++i) {
        auto p = arena.acquire(120000, 64);
        CHECK(p && arena.usable(p) >= 120000 && arena.committed() == water);
        arena.release(p);
    }

    using namespace flrt::moe;
    struct FakeMap {
        size_t end = 512;
        size_t Committed() const { return 512; }
        size_t Mapped() const { return end; }
        void RollbackAliases(size_t old) { end = old; }
        bool Alias(const FakeMap &, size_t) {
            if (end >= 1280) return false;
            end += 256;
            return true;
        }
    } cache, source;
    // The fourth map fails. Drop the entire incomplete second round.
    TailLoans<FakeMap> tail;
    tail.pools.push_back({source, 4, 256, 16, 2});
    tail.pools.push_back({source, 4, 256, 16, 1});
    CHECK(tail.bind(cache, 512, 128, 16, 2));
    CHECK(tail.limit == 1 && cache.Mapped() == 1024);
    size_t visible = 0, changes = 0;
    auto resize = [&](size_t n) { visible = n; ++changes; };
    const unsigned prepared = requests.load();
    tail.reserve(0, 48, resize);
    CHECK(visible == 1);
    tail.reserve(1, 49, resize);
    CHECK(visible == 0);
    tail.reserve(0, 0, resize);
    CHECK(visible == 0);
    tail.reserve(1, 0, resize);
    CHECK(visible == 1 && changes == 3 && requests.load() == prepared);
    CHECK((TailPool<FakeMap>{source, 4, 256, 16, 2}.available(33) == 2));
    const auto workspace = PlanWorkspace({{0,4}, {0,4}}, {0,256,512,768,2048}, 1024, 256, 1, 3);
    CHECK(workspace.slots == 1 && workspace.regions.size() == 1 && workspace.regions[0].offset == 768);
    CHECK(!PlanWorkspace({{0,4}}, {0,256,512,768}, 1024, 512, 1, 3).bytes);

    using namespace flrt::kv;
    KvMemConfig cfg;
    cfg.enabled = true;
    cfg.maxTokens = 255;
    cfg.residentTokens = 20;
    cfg.sinkTokens = cfg.recentTokens = cfg.retrievalTokens = cfg.prefillTokens = 4;
    cfg.hostBytes = 256;
    KvMemPages pages(cfg, 4, 4);
    unsigned char device[5][4]{};
    std::vector<float> scores(64);
    const KvMemPages::ReadPages save = [&](const auto &batch) {
        for (auto p : batch) std::memcpy(p.data, device[p.slot], 4);
    };
    const KvMemPages::WritePages restore = [&](const auto &batch) {
        for (auto p : batch) std::memcpy(device[p.slot], p.data, 4);
    };
    const unsigned before = requests.load();
    for (int i = 0; i < cfg.maxTokens; ++i) {
        scores[1] = float((i / 4) % 2);
        scores[2] = 1.f - scores[1];
        const int n = std::min(3, cfg.maxTokens - i);
        pages.BeginTransaction(n);
        pages.Append(n, scores, save, restore);
        for (int j = i; j < i + n; ++j) device[pages.Slot(j/4)][j%4] = (unsigned char)j;
        pages.FinishTransaction(1);
        for (auto p : pages.Visible())
            for (int j = 4*p; j < std::min(i+1,4*p+4); ++j)
                CHECK(device[pages.Slot(p)][j%4] == j);
    }
    CHECK(before == requests.load());
    CHECK(pages.Stats().restoredPages && pages.Stats().hostBytes <= cfg.hostBytes);
    std::puts("PASS memory budget, arenas, KV eviction and rollback without new");
}
