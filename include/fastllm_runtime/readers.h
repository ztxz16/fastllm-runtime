#pragma once
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace flrt::io {
// A worker may own CUDA device state, CPU affinity and a pair of DMA windows.
// Only caller-safe jobs may borrow the submitting thread.
enum class Team { Dedicated, IncludeCaller };

class LoadQueue {
    std::atomic<size_t> cursor{0};
    const size_t limit;
public:
    explicit LoadQueue(size_t count) : limit(count) {}
    bool take(size_t &index) {
        index = cursor.fetch_add(1, std::memory_order_relaxed);
        return index < limit;
    }
    bool empty() const { return cursor.load(std::memory_order_relaxed) >= limit; }
};

// Workers hold their own scratch. On failure, join every started worker before
// allowing the caller to release any descriptors, mapped weights or buffers.
template<class Worker>
void runReaders(int count, Team team, const Worker &worker) {
    if (count < 1) throw std::invalid_argument("positive reader count required");
    std::atomic<bool> stop{false};
    const bool local = team == Team::IncludeCaller;
    if (local && count == 1) {
        worker(0, stop);
        return;
    }
    std::exception_ptr failure;
    std::mutex mutex;
    auto run = [&](int id) {
        try {
            if (!stop.load(std::memory_order_relaxed)) worker(id, stop);
        } catch (...) {
            stop.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(mutex);
            if (!failure) failure = std::current_exception();
        }
    };
    std::vector<std::thread> readers;
    readers.reserve(count - int(local));
    try {
        for (int i = int(local); i < count; ++i) readers.emplace_back(run, i);
    } catch (...) {
        stop.store(true, std::memory_order_relaxed);
        for (auto &r : readers) r.join();
        throw;
    }
    if (local) run(0);
    for (auto &r : readers) r.join();
    if (failure) std::rethrow_exception(failure);
}
} // namespace flrt::io
