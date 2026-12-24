#include <fastllm_runtime/moe/lru.cuh>
#include <fastllm_runtime/moe/transfer.cuh>
#include <fastllm_runtime/moe/loans.h>
#include <fastllm_runtime/memory/mapping.cuh>
#include <cstdio>
#include <initializer_list>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); return 1; } } while (0)
#define CUDA_OK(x) CHECK((x) == cudaSuccess)
struct State {
    int keys[16], owners[8], mirror[16], bounds[2], ids[4];
    int routes[4], missing[4], targets[4], count;
    unsigned long long ages[8], tick, hits, misses;
};

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop,0));
    const int sm = prop.major * 10 + prop.minor;
    if (sm != FLRT_TEST_SM) return 77;
    using namespace flrt::moe;
    State *s = nullptr;
    CUDA_OK(cudaMalloc(&s, sizeof(State)));
    cudaStream_t stream;
    CUDA_OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    AdmissionBuffer changes;
    CHECK(changes.init(8) && changes.capacity == 8 && !changes.init(9));
    ExpertCacheView view{s->keys, s->owners, s->ages, &s->tick, &s->hits, &s->misses,
                         8, s->mirror, 0, 8, 2};
    auto launch = [&](int queries) {
        return EnsureExpertCache<8>(view, s->ids, 0, 16, queries, s->routes, s->missing,
                                    s->targets, &s->count, 32, stream);
    };
    CHECK(!launch(7));
    // The same graph must read new bounds on each replay. Keep slots 0 and 1
    // exclusive even though their ages make them the preferred LRU victims.
    for (int graph = 0; graph <= 1; ++graph) {
        cudaGraph_t g{};
        cudaGraphExec_t exec{};
        if (graph) {
            view.liveSlots = s->bounds;
            view.slotCount = 6; // Capture while the elastic tail is unavailable.
            CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            CHECK(launch(4));
            CUDA_OK(cudaStreamEndCapture(stream, &g));
            CUDA_OK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        }
        for (int end : {8,6,0,5,9,8}) {
            State in{}, out{};
            for (int i=0; i<16; ++i) in.mirror[i] = in.keys[i] = i < 8 ? i : -1;
            for (int i=0; i<8; ++i) {
                in.owners[i] = i;
                in.ages[i] = i < 2 ? 0 : 12 - i;
            }
            in.count = -1;
            in.tick = 32;
            in.ids[0] = 1; in.ids[1] = 10; in.ids[2] = 10; in.ids[3] = 9;
            in.bounds[1] = end;
            CUDA_OK(cudaMemcpyAsync(s,&in,sizeof(in),cudaMemcpyHostToDevice,stream));
            if (graph) CUDA_OK(cudaGraphLaunch(exec,stream));
            else CHECK(launch(4));
            CUDA_OK(cudaMemcpyAsync(&out,s,sizeof(out),cudaMemcpyDeviceToHost,stream));
            CUDA_OK(cudaStreamSynchronize(stream));
            if (graph && (end < 6 || end > 8)) {
                CHECK(out.count == 0 && out.tick == in.tick);
                for (int r : out.routes) CHECK(r == -1);
                for (int i = 0; i < 8; ++i) CHECK(out.owners[i] == i && out.ages[i] == in.ages[i]);
                continue;
            }
            const int last = (graph ? end : 8) - 1;
            CHECK(out.hits == 2 && out.misses == 2 && out.count == 2);
            CHECK(out.owners[0] == 0 && out.owners[1] == 1 && out.routes[0] == 1);
            CHECK(out.missing[0] == 9 && out.missing[1] == 10);
            CHECK(out.routes[1] == last-1 && out.routes[2] == last-1 && out.routes[3] == last);
            CHECK(out.keys[last] == -1 && out.keys[last-1] == -1);
            CHECK(out.owners[last] == 9 && out.owners[last-1] == 10);
            for (int i=0; i<16; ++i) CHECK(out.keys[i] == out.mirror[i]);
        }
        if (graph) {
            CUDA_OK(cudaGraphExecDestroy(exec));
            CUDA_OK(cudaGraphDestroy(g));
        }
    }
    // The CPU can observe a reassigned exclusive home only after its
    // write-back. Mirrored uploads stay pending until the final fence.
    cudaEvent_t readers, done;
    CUDA_OK(cudaEventCreateWithFlags(&readers, cudaEventDisableTiming));
    CUDA_OK(cudaEventCreateWithFlags(&done, cudaEventDisableTiming));
    for (bool overlap : {false, true}) {
        State data{};
        for (int i = 0; i < 16; ++i) data.keys[i] = data.mirror[i] = i < 8 ? i : -1;
        for (int i = 0; i < 8; ++i) data.owners[i] = i;
        CUDA_OK(cudaMemcpy(s, &data, sizeof(data), cudaMemcpyHostToDevice));
        Residency ep;
        ep.attach(data.keys, 16, 8);
        std::vector<Residency::Change> plan{{11,5},{9,1}};
        CHECK(TransferBatch::exclusiveFirst(plan, 2) == 1 && plan.front().key == 9);
        TransferBatch t{changes, 2, 1, overlap, stream, readers, done, s->keys, s->owners,
                        s->mirror, s->ages, &s->tick, ep};
        CUDA_OK(t.drain());
        CUDA_OK(t.begin(plan));
        CHECK(ep.keys[1] == -1 && ep.keys[5] == -1);
        if (overlap) CUDA_OK(t.finishExclusive());
        CUDA_OK(t.commit());
        CUDA_OK(t.fence());
        CHECK(ep.keys[9] == 1 && ep.keys[11] == -1);
        CUDA_OK(ep.finish(done, true));
        CUDA_OK(cudaMemcpy(&data, s, sizeof(data), cudaMemcpyDeviceToHost));
        CHECK(ep.keys[11] == 5 && data.owners[5] == 11 && data.owners[1] == 9);
        for (int i = 0; i < 16; ++i) CHECK(data.keys[i] == ep.keys[i] && data.keys[i] == data.mirror[i]);
    }
    CUDA_OK(cudaEventDestroy(done));
    CUDA_OK(cudaEventDestroy(readers));

#if defined(__linux__) && CUDART_VERSION >= 10020 && !defined(USE_ROCM)
    struct Guard { static void check(const char *, size_t) {} };
    using Storage = flrt::memory::MoeCacheStorage<Guard>;
    constexpr size_t b = Storage::kvBlockBytes;
    Storage source;
    if (auto *kv = source.Init(0, 4*b, 4*b, b)) {
        Storage cache;
        auto *records = cache.Init(0, b, 4*b);
        CHECK(kv && records);
        TailLoans<Storage> loans;
        loans.pools.push_back({source, 4, b, b/16, 2});
        CHECK(loans.bind(cache, b, b, 3, 1));
        size_t live = 0;
        loans.reserve(0, 1, [&](size_t n) { live = n; });
        CHECK(live == 3 && cache.Committed() == b && cache.Mapped() == 4*b);
        CUDA_OK(cudaMemset(records + b, 41, 1));
        uint8_t x = 0;
        CUDA_OK(cudaMemcpy(&x, kv + 3*b, 1, cudaMemcpyDeviceToHost));
        CHECK(x == 41);
        loans.reserve(0, 33, [&](size_t n) { live = n; });
        CHECK(live == 2);
        loans.reserve(0, 97, [&](size_t n) { live = n; });
        CHECK(live == 0);
        loans.reserve(0, 0, [&](size_t n) { live = n; });
        CHECK(live == 3 && cache.Committed() == b);
        std::puts("KV tail VMM alias and return PASS");
    }
#endif
    changes.release();
    CUDA_OK(cudaStreamDestroy(stream));
    CUDA_OK(cudaFree(s));
    std::printf("sm=%d lru protected slots and graph resize PASS\n", sm);
}
