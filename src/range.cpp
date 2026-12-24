#include <fastllm_runtime/range.h>
#include <fastllm_runtime/file.h>
#include <fastllm_runtime/readers.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <system_error>

namespace flrt::io {
namespace {
struct File {
    int fd;
    ~File() { if (fd >= 0) closeRead(fd); }
};

#if defined(__linux__) && defined(O_DIRECT)
// Avoid a second, file-backed copy of a cold checkpoint. Probe the table
// itself for Engram, or the shard once per worker for smaller tensor reads.
// Sampling every projection creates thousands of short-lived VMAs while
// the other workers are registering packed matrices with CUDA.
bool cold(int fd, uint64_t offset, uint64_t size) {
    for (int i : {1, 4, 7}) {
        const auto pos = (offset + size / 8 * i) & ~uint64_t(4095);
        constexpr size_t span = 64 << 10;
        void *view = mmap(nullptr, span, PROT_NONE, MAP_PRIVATE, fd, off_t(pos));
        if (view == MAP_FAILED) return false;
        unsigned char pages[span / 4096];
        int rc = mincore(view, span, pages);
        munmap(view, span);
        if (rc || std::any_of(std::begin(pages), std::end(pages),
                              [](unsigned char p) { return (p & 1) != 0; })) return false;
    }
    return true;
}
int openCold(const std::string &path, int fd, const struct stat &st,
             uint64_t offset, uint64_t size, bool table) {
    constexpr uint64_t minimum = 64u << 20;
    if (!S_ISREG(st.st_mode) || st.st_size < off_t(minimum) || sysconf(_SC_PAGESIZE) != 4096) return -1;
    if (table) {
        if (size < minimum || !cold(fd, offset, size)) return -1;
    } else {
        if (size < (256u << 10)) return -1;
        struct Sample { dev_t dev; ino_t ino; off_t bytes; bool bypass; };
        static thread_local Sample last{};
        if (last.dev != st.st_dev || last.ino != st.st_ino || last.bytes != st.st_size)
            last = {st.st_dev, st.st_ino, st.st_size, cold(fd, 0, st.st_size)};
        if (!last.bypass) return -1;
    }
    int direct = open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (direct < 0) return -1;
    struct stat other{};
    if (!fstat(direct, &other) && other.st_dev == st.st_dev && other.st_ino == st.st_ino &&
        other.st_size == st.st_size) return direct;
    close(direct);
    return -1;
}
#endif
}
// The caller owns an unpublished, writable final table. Each page has exactly
// one writer. No serial zero-fill or change in final table alignment.
void readWeightRange(const std::string &path, uint64_t offset, uint8_t *dest, uint64_t size, int concurrency) {
    if (!size) return;
    if (!dest || concurrency <= 0 || size > SIZE_MAX)
        throw std::invalid_argument("invalid weight transfer");
    File file{openRead(path)};
    const int64_t length = file.fd < 0 ? -1 : fileBytes(file.fd);
    if (length < 0) throw std::system_error(errno, std::generic_category(), path);
    if (offset > uint64_t(length) || size > uint64_t(length) - offset)
        throw std::runtime_error("truncated weight range: " + path);
    constexpr uint64_t tile = 8 << 20;
#if defined(__linux__) && defined(O_DIRECT)
    File direct{-1};
    struct stat st{};
    if (!fstat(file.fd, &st)) direct.fd = openCold(path, file.fd, st, offset, size, concurrency > 1);
#endif
    const size_t tiles = size_t(1 + (size - 1) / tile);
    LoadQueue queue(tiles);
    runReaders(int(std::min<size_t>(concurrency, tiles)), Team::IncludeCaller,
               [&](int, const std::atomic<bool> &stop) {
#if defined(__linux__) && defined(O_DIRECT)
        constexpr uint64_t align = 4096;
        static thread_local std::unique_ptr<void, decltype(&std::free)> scratch(nullptr, std::free);
        bool bypass = direct.fd >= 0;
#endif
        size_t index;
        while (!stop && queue.take(index)) {
            const auto pos = index * tile;
            const size_t bytes = std::min(tile, size - pos);
            auto *out = dest + pos;
#if defined(__linux__) && defined(O_DIRECT)
            if (bypass) {
                const auto at = offset + pos;
                const auto skip = at % align;
                const auto needed = bytes + skip;
                const auto request = (needed + align - 1) & ~(align - 1);
                // Only an exact aligned extent can be read directly into the
                // result. Never write an aligned prefix/suffix into another job.
                const bool exact = !skip && request == bytes && !(uintptr_t(out) % align);
                if (!exact && !scratch) scratch.reset(std::aligned_alloc(align, tile + align));
                void *target = exact ? out : scratch.get();
                if (target && pread(direct.fd, target, request, off_t(at - skip)) >= ssize_t(needed)) {
                    if (!exact) std::memcpy(out, static_cast<uint8_t *>(target) + skip, bytes);
                    continue;
                }
                bypass = false;
            }
#endif
            if (!readExact(file.fd, out, bytes, offset + pos))
                throw std::system_error(errno, std::generic_category(), path);
        }
    });
}
} // namespace flrt::io
