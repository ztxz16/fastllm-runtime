#pragma once
#include <fastllm_runtime/host.h>
#include <fastllm_runtime/readers.h>
#include <fastllm_runtime/upload.h>
#include <algorithm>
#include <memory>

namespace flrt::io {
// Each destination has an independent cursor. Readers begin on different
// devices, drain the local queue and then steal whole queues. Buffers are
// destroyed before changing devices. Negative devices denote host memory.
template<class Job, class Device, class Transfer>
void loadByDevice(std::vector<Job> &jobs, int threads, Device device, Transfer transfer,
                  unsigned flags = cudaHostAllocDefault, size_t minimumWindow = 0) {
    if (jobs.empty()) return;
    if (threads < 1) throw std::invalid_argument("positive reader count required");
    std::sort(jobs.begin(), jobs.end(), [&](const Job &a, const Job &b) {
        if (device(a) != device(b)) return device(a) < device(b);
        return a.fd == b.fd ? a.offset < b.offset : a.fd < b.fd;
    });
    struct Group {
        size_t first, maxBytes;
        LoadQueue jobs;
        Group(size_t begin, size_t bytes, size_t count) : first(begin), maxBytes(bytes), jobs(count) {}
    };
    std::vector<std::unique_ptr<Group>> groups;
    for (size_t i = 0, end; i < jobs.size(); i = end) {
        auto bytes = jobs[i].bytes;
        for (end = i + 1; end < jobs.size() && device(jobs[end]) == device(jobs[i]); ++end)
            bytes = std::max(bytes, jobs[end].bytes);
        groups.emplace_back(std::make_unique<Group>(i, bytes, end - i));
    }
    if (jobs.size() < size_t(threads)) threads = int(jobs.size());
    runReaders(threads, Team::Dedicated, [&](int id, const std::atomic<bool> &stop) {
        if (device(jobs.front()) < 0) host::pinTeamWorker(id, threads);
        for (size_t i = 0; i < groups.size() && !stop; ++i) {
            auto &g = *groups[(id + i) % groups.size()];
            if (g.jobs.empty()) continue;
            const int rank = device(jobs[g.first]);
            if (rank >= 0) UploadWindows::check(cudaSetDevice(rank));
            UploadWindows windows(std::max(minimumWindow, g.maxBytes), flags);
            size_t index;
            while (!stop && g.jobs.take(index))
                transfer(jobs[g.first + index], rank < 0 ? nullptr : &windows);
            windows.finish();
        }
    });
}
} // namespace flrt::io
