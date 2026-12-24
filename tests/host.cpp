#include <fastllm_runtime/host.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#if defined(__linux__)
#include <sched.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <linux/mempolicy.h>
#endif

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr, "failed %s:%d %s\n", __FILE__, __LINE__, #cond); return 1; } } while (false)

using namespace flrt::host;
int main(int argc, char **argv) {
    const auto &t = topology();
    const int count = int(t.nodes.size());
    std::printf("nodes=%d mode=%s\n", count, count == 1 ? "cpu" : "numa");
    if (argc == 2) CHECK(count == std::atoi(argv[1]));
    CHECK(count >= 1 && t.cpus.size() == t.nodes.size());
    CHECK(t.shards(1) == 1 && shardCount(3,8) == 2 && shardCount(2,3) == 2);
    CHECK(!pinTeamWorker(-1,2) && !pinTeamWorker(2,2) && !pinWorker(0,-1));
    NodeSet mask;
    CHECK(!mask.add(-1) && !mask.add(1024) && mask.add(63) && mask.has(63));
    std::size_t stride, bytes;
    CHECK(!matrixSpan(SIZE_MAX, 4, stride, bytes));
    CHECK(matrixSpan(pageSize()+1, count, stride, bytes));
    CHECK(stride == 2*pageSize());
    auto *p = static_cast<char *>(allocate(bytes));
    CHECK(p && !distribute(p+1, bytes-1));
    CHECK(distribute(p, bytes) == (count > 1));
    for (std::size_t i = 0; i < bytes; i += pageSize()) p[i] = 42;
    for (std::size_t i = 0; i < bytes; i += pageSize()) CHECK(p[i] == 42);
    release(p, bytes);
    std::atomic<int> passed{0};
    std::vector<std::thread> team;
    for (int i = 0; i < count; ++i) team.emplace_back([&, i] {
        if (count == 1) {
            if (t.nodes[0] == -1 && !pinTeamWorker(i, 2)) ++passed;
            return;
        }
        if (!pinTeamWorker(i,count)) return;
#if defined(__linux__)
        cpu_set_t cpus;
        if (sched_getaffinity(0,sizeof(cpus),&cpus) || CPU_COUNT(&cpus)!=1 ||
            !CPU_ISSET(t.cpus[i][0],&cpus)) return;
        int mode;
        NodeSet before, after;
        if (syscall(SYS_get_mempolicy,&mode,before.words.data(),1024,nullptr,0)) return;
        const int original = mode;
        ScopedPolicy scope;
        NodeSet other;
        if (!other.add(t.nodes[(i+1)%count]) || !scope.bind(other) || !scope.restore()) return;
        if (syscall(SYS_get_mempolicy,&mode,after.words.data(),1024,nullptr,0) ||
            original != mode || after.words != before.words) return;
#endif
        ++passed;
    });
    for (auto &worker : team) worker.join();
    CHECK(passed == count);
    return 0;
}
