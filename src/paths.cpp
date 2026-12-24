#include "fastllm_runtime/paths.h"
#include <cstdio>

namespace flrt::paths {
bool enabled = false;
thread_local Recipe *recording = nullptr;
std::atomic<bool> measuring{false};
namespace {
using Counter = std::atomic<uint64_t>;
constexpr auto relaxed = std::memory_order_relaxed;
unsigned mask = 0;
Counter counts[Count]{}, borrowed{}, returned{};
struct Verify {
    Counter replayed{}, eager{}, captured{};
};
// Width 1..16, then a single bin for larger or packed batches.
constexpr unsigned large = 17;
Verify graphs[large + 1]{};

void add(Counter &value, uint64_t delta) noexcept {
    value.fetch_add(delta, relaxed);
}
unsigned long long get(Event e) noexcept { return counts[e].load(relaxed); }
}

void increment(Event event) noexcept { add(counts[event], 1); }
void commit(const Recipe &recipe) noexcept {
    for (unsigned i = 0; i < Count; ++i)
        if (recipe.count[i]) add(counts[i], recipe.count[i]);
}

void verification(int rows, bool replayed, bool captured) noexcept {
    if (!measuring.load(relaxed) || recording || rows <= 0) return;
    auto &g = graphs[unsigned(rows) < large ? unsigned(rows) : large];
    add(replayed ? g.replayed : g.eager, 1);
    if (captured) add(g.captured, 1);
}

void loan(uint64_t before, uint64_t after) noexcept {
    if (!measuring.load(relaxed) || before == after) return;
    if (after > before) add(borrowed, after - before);
    else add(returned, before - after);
}

static void printMoe(const char *key, Event base) noexcept {
    const auto grouped = get(base), batch = get(Event(base + 1)), indexed = get(Event(base + 2)),
               serial = get(Event(base + 3)), streamed = get(Event(base + 4));
    const auto other = indexed + serial + streamed;
    std::fprintf(stderr, ",\"%s\":{\"eligible\":%llu,\"grouped\":%llu,\"mmq\":%llu,"
        "\"batched\":%llu,\"indexed\":%llu,\"per_expert\":%llu,\"streamed\":%llu,\"ungrouped\":%llu}",
        key, grouped + batch + other, grouped + batch, grouped, batch, indexed, serial, streamed, other);
}
} // namespace flrt::paths

extern "C" void flrt_paths_configure(unsigned features) noexcept {
    flrt::paths::mask = features;
    flrt::paths::enabled = features != 0;
}

extern "C" void flrt_paths_begin() noexcept {
    using namespace flrt::paths;
    if (!enabled) return;
    for (auto &counter : counts) counter.store(0, relaxed);
    for (auto &g : graphs) {
        g.replayed.store(0, relaxed);
        g.eager.store(0, relaxed);
        g.captured.store(0, relaxed);
    }
    borrowed.store(0, relaxed);
    returned.store(0, relaxed);
    measuring.store(true, std::memory_order_release);
}

extern "C" void flrt_paths_end() noexcept {
    using namespace flrt::paths;
    if (!measuring.exchange(false)) return;
    std::fputs("\nFLRT_PATHS {\"schema\":1", stderr);
    if (mask & Verification) {
        unsigned long long replay = 0, eager = 0, captures = 0;
        std::fputs(",\"graph\":{\"rows\":{", stderr);
        for (unsigned i = 1; i <= large; ++i) {
            const unsigned long long a = graphs[i].replayed.load(), b = graphs[i].eager.load();
            if (!a && !b) continue;
            std::fprintf(stderr, "%s\"%u%s\":{\"replays\":%llu,\"unreplayed\":%llu}",
                replay || eager ? "," : "", i, i == large ? "+" : "", a, b);
            replay += a;
            eager += b;
            captures += graphs[i].captured.load();
        }
        std::fprintf(stderr, "},\"eligible\":%llu,\"replays\":%llu,\"unreplayed\":%llu,\"recapture\":%llu}",
                     replay + eager, replay, eager, captures);
    }
    if (mask & Gdn) {
        const auto fused = get(PrefillFused), partial = get(PrefillPartial), split = get(PrefillSplit);
        std::fprintf(stderr, ",\"gdn\":{\"eligible\":%llu,\"fused\":%llu,\"partial\":%llu,\"split\":%llu,"
            "\"decode_fused\":%llu,\"decode_split\":%llu,\"verify_fused\":%llu,\"verify_split\":%llu}",
            fused + partial + split, fused, partial, split, get(DecodeFused), get(DecodeSplit),
            get(VerifyFused), get(VerifySplit));
    }
    if (mask & Experts) {
        printMoe("moe", Grouped);
        printMoe("iq3", Iq3Grouped);
    }
    if (mask & Projection) {
        std::fprintf(stderr, ",\"projection\":{\"packed_dot\":%llu,\"dot\":%llu,\"tile\":%llu,\"gemm\":%llu}",
                     get(PackedDot), get(GenericDot), get(Tile), get(Gemm));
    }
    if (mask & Loan) {
        std::fprintf(stderr, ",\"kv\":{\"borrow_bytes\":%llu,\"return_bytes\":%llu}",
            (unsigned long long)borrowed.load(), (unsigned long long)returned.load());
    }
    std::fputs("}\n", stderr);
}
