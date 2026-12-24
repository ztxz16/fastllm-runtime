#pragma once
#include <atomic>
#include <cstdint>

// Process-local diagnostics for an isolated CLI workload. Configure before
// building graphs. Begin/end must bracket a quiescent group of requests.
namespace flrt::paths {
enum Feature : unsigned { Verification = 1, Gdn = 2, Experts = 4, Projection = 8, Loan = 16 };

enum Event : unsigned {
    PrefillFused, PrefillPartial, PrefillSplit, DecodeFused, DecodeSplit, VerifyFused, VerifySplit,
    Grouped, Batched, Indexed, PerExpert, Streamed,
    Iq3Grouped, Iq3Batched, Iq3Indexed, Iq3PerExpert, Iq3Streamed,
    PackedDot, GenericDot, Tile, Gemm,
    Count
};

// Each executable stores its own immutable operation counts, including
// captures made during warmup. Never attach counters to the CUDA stream.
struct Recipe {
    uint32_t count[Count]{};
    void append(const Recipe &other) noexcept {
        for (unsigned i = 0; i < Count; ++i) count[i] += other.count[i];
    }
};
extern bool enabled;
extern thread_local Recipe *recording;
extern std::atomic<bool> measuring;
void commit(const Recipe &recipe) noexcept;
void increment(Event event) noexcept;
void verification(int rows, bool replayed, bool captured = false) noexcept;
void loan(uint64_t before, uint64_t after) noexcept;

struct Capture {
    Recipe *parent = nullptr;
    explicit Capture(Recipe &recipe) noexcept {
        if (!enabled) return;
        recipe = {};
        parent = recording;
        recording = &recipe;
    }
    Capture(const Capture &) = delete;
    Capture &operator=(const Capture &) = delete;
    ~Capture() { if (enabled) recording = parent; }
};

inline void hit(Event event) noexcept {
    if (!enabled) return;
    if (recording) ++recording->count[event];
    else if (measuring.load(std::memory_order_relaxed)) increment(event);
}
inline void replay(const Recipe &recipe) noexcept {
    if (!enabled) return;
    if (recording) recording->append(recipe);
    else if (measuring.load(std::memory_order_relaxed)) commit(recipe);
}
inline bool moe(bool success, int rows, Event path, bool iq3) noexcept {
    if (enabled && success && rows > 1) {
        hit(path);
        if (iq3) hit(static_cast<Event>(Iq3Grouped + (path - Grouped)));
    }
    return success;
}
} // namespace flrt::paths

// The CLI and the engine may live in different ELF images. Only the
// controls cross that boundary, never the atomics or thread-local state.
extern "C" void flrt_paths_configure(unsigned features) noexcept;
extern "C" void flrt_paths_begin() noexcept;
extern "C" void flrt_paths_end() noexcept;
