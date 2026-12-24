#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace flrt::memory {
// One snapshot per device. A ceiling is a user allocation budget. Its
// margin overlaps the physical reserve, it must not be charged twice.
struct DeviceBudget {
    uint64_t free, reserve = 0, ceiling = 0, margin = 0;
    static constexpr uint64_t remaining(uint64_t bytes, uint64_t cost) noexcept {
        return bytes > cost ? bytes - cost : 0;
    }
    constexpr uint64_t available() const noexcept {
        const auto physical = remaining(free, reserve);
        return ceiling ? std::min(physical, remaining(ceiling, margin)) : physical;
    }
    constexpr uint64_t after(uint64_t fixed, uint64_t scratch = 0) const noexcept {
        return remaining(remaining(available(), fixed), scratch);
    }
    constexpr bool fits(uint64_t fixed, uint64_t scratch = 0) const noexcept {
        const auto room = available();
        return room >= fixed && room - fixed >= scratch;
    }
    static constexpr uint64_t expertReserve(uint64_t total, bool compact) noexcept {
        const uint64_t cap = compact ? (512ull << 20) : (2ull << 30);
        return std::clamp<uint64_t>(total / 16, 256ull << 20, cap);
    }
};

// Page planning runs after warmup. Count only the headroom still needed.
inline constexpr long long CudaCacheRuntimeHeadroom(long long total, long long available) noexcept {
    const auto desired = std::clamp(total / 100, 512ll << 20, 2ll << 30);
    return std::max(0ll, std::min(desired, available / 4));
}

constexpr size_t recordCount(size_t stride, size_t limit, uint64_t bytes) noexcept {
    return stride ? size_t(std::min<uint64_t>(limit, bytes / stride)) : 0;
}

// A loan is reversible. All partial rows are reserved for KV, and spare
// alignment in a fixed mapping becomes usable only while a loan is live.
struct KvLoan {
    static constexpr size_t wholeBlocks(size_t rows, size_t rowBytes, size_t blockBytes) noexcept {
        if (!rowBytes || !blockBytes || rows > SIZE_MAX / rowBytes) return 0;
        return rows * rowBytes / blockBytes;
    }
    static constexpr int slots(int fixed, int limit, int hotRows, int usedRows,
                               size_t rowBytes, size_t stride) noexcept {
        if (fixed < 0 || limit < fixed || usedRows < 0) return 0;
        if (hotRows <= usedRows) return fixed;
        const size_t extra = wholeBlocks(size_t(hotRows - usedRows), rowBytes, stride);
        return fixed + int(std::min(size_t(limit - fixed), extra));
    }
    static constexpr size_t mappedLimit(size_t fixed, size_t committed, size_t mapped,
                                        size_t rounds, size_t roundBytes) noexcept {
        if (!rounds || !roundBytes) return fixed;
        if (committed >= mapped || rounds > (mapped - committed) / roundBytes) return mapped;
        return committed + rounds * roundBytes;
    }
};
} // namespace flrt::memory
