#pragma once
#include <fastllm_runtime/moe/admissions.cuh>
#include <fastllm_runtime/moe/frequency.h>
#include <fastllm_runtime/moe/publication.cuh>

namespace flrt::moe {
// Expert-parallel CPU readers see either a completed upload or a miss.
// Never rebuild the snapshot while an asynchronous writer is still live.
struct Residency {
    using Change = MoeFrequencyPolicy::Admission;
    std::vector<int> keys, owners;
    std::vector<Change> pending;
    void reset() {
        keys.clear();
        owners.clear();
        pending.clear();
    }
    void attach(const int *snapshot, size_t records, size_t slots) {
        keys.assign(snapshot, snapshot + records);
        owners.assign(slots, -1);
        pending.reserve(slots);
        for (int key = 0; key < int(keys.size()); ++key)
            if (keys[key] >= 0) owners.at(keys[key]) = key;
    }
    void invalidate(const std::vector<Change> &batch) {
        if (keys.empty()) return;
        for (const auto &a : batch) {
            const int old = owners[a.slot];
            if (old >= 0) keys[old] = -1;
            owners[a.slot] = -1;
        }
        pending = batch;
    }
    void publish(size_t n) {
        if (pending.empty()) return;
        for (size_t i = 0; i < n; ++i) {
            const auto &a = pending[i];
            keys[a.key] = a.slot;
            owners[a.slot] = a.key;
        }
        pending.erase(pending.begin(), pending.begin() + n);
    }
    cudaError_t finish(cudaEvent_t done, bool wait) {
        if (pending.empty()) return cudaSuccess;
        const auto status = wait ? cudaEventSynchronize(done) : cudaEventQuery(done);
        if (!wait && status == cudaErrorNotReady) {
            (void)cudaGetLastError();
            return cudaSuccess;
        }
        if (status == cudaSuccess) publish(pending.size());
        return status;
    }
};

// One serial producer per cache. Engine-specific operations only enqueue
// record copies/conversions after begin() and before commit(). An exclusive
// prefix is written back to CPU before the mirrored tail may run ahead.
struct TransferBatch {
    AdmissionBuffer &buffer;
    int count;
    int exchanged;
    bool concurrent;
    cudaStream_t stream;
    cudaEvent_t readers, done;
    int *keys, *owners, *mirror;
    unsigned long long *ages, *step;
    Residency &ep;

    static int exclusiveFirst(std::vector<MoeFrequencyPolicy::Admission> &batch, int exclusive) {
        if (!exclusive) return 0;
        return int(std::partition(batch.begin(), batch.end(),
            [exclusive](const auto &a) { return a.slot < exclusive; }) - batch.begin());
    }
    // Wait before touching any staging allocation shared with the previous
    // batch, including the model's layout-conversion scratch.
    cudaError_t drain() {
        const auto status = cudaEventSynchronize(done);
        if (status == cudaSuccess) ep.publish(ep.pending.size());
        return status;
    }
    cudaError_t begin(const std::vector<MoeFrequencyPolicy::Admission> &batch) {
        if (batch.empty() || batch.size() > buffer.capacity || batch.size() != size_t(count) ||
            exchanged < 0 || exchanged > count) return cudaErrorInvalidValue;
        ep.invalidate(batch);
        for (int i = 0; i < count; ++i) {
            buffer.host[i] = batch[i].key;
            buffer.host[count + i] = batch[i].slot;
        }
        buffer.host[2 * count] = count;
        // Exactly one copy, including the count for mapped-source kernels.
        // Issue it on the foreground stream only when old keys must be
        // invalidated before a concurrent lookup can start.
        auto status = cudaMemcpyAsync(buffer.device, buffer.host, AdmissionBuffer::bytes(count),
            cudaMemcpyHostToDevice, concurrent ? cudaStreamPerThread : stream);
        if (status != cudaSuccess) return status;
        if (concurrent) {
            admission::InvalidateCacheAdmissions<<<(count + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                keys, owners, mirror, buffer.device, count);
            if ((status = cudaGetLastError()) != cudaSuccess) return status;
        }
        status = cudaEventRecord(readers, cudaStreamPerThread);
        return status == cudaSuccess ? cudaStreamWaitEvent(stream, readers, 0) : status;
    }
    cudaError_t publish(int first, int end) const {
        if (first == end) return cudaSuccess;
        admission::PublishCacheAdmissions<<<(end - first + 255) / 256, 256, 0, stream>>>(
            keys, owners, mirror, ages, step, buffer.device, count, concurrent, first, end);
        return cudaGetLastError();
    }
    cudaError_t finishExclusive() const {
        auto status = publish(0, exchanged);
        return status == cudaSuccess ? cudaEventRecord(readers, stream) : status;
    }
    cudaError_t commit() const {
        return publish(concurrent ? exchanged : 0, count);
    }
    cudaError_t fence() {
        auto status = cudaEventRecord(done, stream);
        if (status == cudaSuccess && exchanged) {
            // The next CPU lookup may dereference a reassigned home.
            status = cudaEventSynchronize(concurrent ? readers : done);
            if (status == cudaSuccess) ep.publish(exchanged);
        }
        return status;
    }
};
} // namespace flrt::moe
