#include <fastllm_runtime/sampling/topk.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <numeric>
#include <vector>

using namespace flrt::topk;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed %d: %s\n", __LINE__, #expr); return 1; } } while (0)
#define CUDA_OK(expr) CHECK((expr) == cudaSuccess)

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    const int sm = prop.major * 10 + prop.minor;
    if (sm != FLRT_TEST_SM) return 77;

    // Two independent graphs, 8 and 16 chunks. Cross a row tile and reuse
    // workspace containing nonzero merge data. Scores intentionally tie.
    constexpr int batch = RowTile + 1;
    struct Lane {
        cudaStream_t stream;
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        float *input;
        Candidate *output;
        void *scratch;
        std::vector<Candidate> expected;
    } lanes[2]{};
    for (int i = 0; i < 2; ++i) {
        auto &l = lanes[i];
        const int vocab = (32768 << i) - 7;
        std::vector<float> scores(vocab);
        for (int j = 0; j < vocab; ++j) scores[j] = float((j * 79 + i) % 7919 - 3000);
        std::vector<int> ids(vocab);
        std::iota(ids.begin(), ids.end(), 0);
        std::stable_sort(ids.begin(), ids.end(), [&](int a, int b){ return scores[a] > scores[b]; });
        CUDA_OK(cudaStreamCreateWithFlags(&l.stream, cudaStreamNonBlocking));
        CUDA_OK(cudaMalloc(&l.input, sizeof(float) * vocab));
        CUDA_OK(cudaMalloc(&l.output, sizeof(Candidate) * batch * Capacity));
        const size_t bytes = Workspace(nullptr, batch, vocab).bytes;
        CUDA_OK(cudaMalloc(&l.scratch, bytes));
        CUDA_OK(cudaMemcpy(l.input, scores.data(), sizeof(float) * vocab, cudaMemcpyHostToDevice));
        std::vector<Row> rows(batch);
        for (int row = 0; row < batch; ++row) {
            rows[row] = {l.input, (row & 1) ? 0.5f : 1.f};
            for (int j = 0; j < Capacity; ++j)
                l.expected.push_back({scores[ids[j]] * rows[row].inverseTemperature, ids[j]});
        }
        Operation op{rows.data(), batch, vocab, l.output, Workspace(l.scratch, batch, vocab),
                     l.stream, nullptr, sm};
        CUDA_OK(cudaStreamBeginCapture(l.stream, cudaStreamCaptureModeThreadLocal));
        CUDA_OK(cudaMemsetAsync(op.workspace.second, 0xcd, RowTile * sizeof(int), l.stream));
        CHECK(Run(&op, 2));
        CUDA_OK(cudaStreamEndCapture(l.stream, &l.graph));
        CUDA_OK(cudaGraphInstantiate(&l.exec, l.graph, nullptr, nullptr, 0));
    }
    for (int round = 0; round < 3; ++round) {
        for (auto &l : lanes) {
            CUDA_OK(cudaMemsetAsync(l.output, 0, l.expected.size() * sizeof(Candidate), l.stream));
            CUDA_OK(cudaGraphLaunch(l.exec, l.stream));
        }
        for (auto &l : lanes) {
            CUDA_OK(cudaStreamSynchronize(l.stream));
            std::vector<Candidate> actual(l.expected.size());
            CUDA_OK(cudaMemcpy(actual.data(), l.output, actual.size()*sizeof(Candidate), cudaMemcpyDeviceToHost));
            for (size_t j = 0; j < actual.size(); ++j) {
                CHECK(l.expected[j].token == actual[j].token && l.expected[j].score == actual[j].score);
            }
        }
    }
    for (auto &l : lanes) {
        CUDA_OK(cudaGraphExecDestroy(l.exec));
        CUDA_OK(cudaGraphDestroy(l.graph));
        CUDA_OK(cudaStreamDestroy(l.stream));
        CUDA_OK(cudaFree(l.input));
        CUDA_OK(cudaFree(l.output));
        CUDA_OK(cudaFree(l.scratch));
    }
    std::printf("sm=%d topk two streams x three replays, 65 rows each PASS\n", sm);
}
