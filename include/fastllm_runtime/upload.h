#pragma once
#include <cuda_runtime_api.h>
#include <fastllm_runtime/file.h>
#include <stdexcept>

namespace flrt::io {
// For use during loading only. The owner selects the CUDA device before
// construction and keeps it current through finish() and destruction.
class UploadWindows {
    struct Slot {
        cudaStream_t stream = nullptr;
        char *bytes = nullptr;
        ~Slot() {
            if (stream) {
                cudaStreamSynchronize(stream);
                cudaStreamDestroy(stream);
            }
            if (bytes) cudaFreeHost(bytes);
        }
    };
    Slot slots[2];
    unsigned next = 0;
    const size_t capacity;
    const unsigned flags;
public:
    struct Window { char *data; cudaStream_t stream; };
    static void check(cudaError_t rc) {
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }
    explicit UploadWindows(size_t bytes, unsigned flags = cudaHostAllocDefault)
        : capacity(bytes), flags(flags) {}
    UploadWindows(const UploadWindows &) = delete;
    UploadWindows &operator=(const UploadWindows &) = delete;
    Window acquire(size_t bytes) {
        if (!bytes || bytes > capacity) throw std::length_error("weight transfer exceeds staging window");
        auto &slot = slots[next++ & 1];
        if (!slot.stream) {
            check(cudaStreamCreateWithFlags(&slot.stream, cudaStreamNonBlocking));
            check(cudaHostAlloc(reinterpret_cast<void **>(&slot.bytes), capacity, flags));
        } else {
            check(cudaStreamSynchronize(slot.stream));
        }
        return {slot.bytes, slot.stream};
    }
    void read(int fd, uint64_t offset, void *dst, size_t bytes) {
        const auto slot = acquire(bytes);
        if (!readExact(fd, slot.data, bytes, offset))
            throw std::runtime_error("truncated tensor or read failure");
        check(cudaMemcpyAsync(dst, slot.data, bytes, cudaMemcpyHostToDevice, slot.stream));
    }
    // Surface deferred DMA errors while exceptions can still propagate.
    void finish() {
        for (auto &slot : slots) if (slot.stream) check(cudaStreamSynchronize(slot.stream));
    }
};
} // namespace flrt::io
