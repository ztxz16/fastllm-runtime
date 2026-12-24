#include "fastllm_runtime/host.h"
#include <fstream>
#include <map>
#include <thread>
#include <atomic>
#include <system_error>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <string>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
#if defined(__linux__) && !defined(FLRT_PORTABLE_HOST)
#include <linux/mempolicy.h>
#include <sched.h>
#include <sys/syscall.h>
#include <dirent.h>
#define FLRT_LINUX_POLICY
#endif

namespace flrt::host {
int Topology::shards(int workers) const { return shardCount(int(nodes.size()),workers); }
int shardCount(int nodes, int workers) {
    // Equal worker teams, and a power-of-two divisor of the packed expert matrices.
    int n = 1;
    while (n < 16 && 2*n <= nodes && 2*n <= workers)
        n *= 2;
    return n;
}
int Topology::nodeForCpu(int cpu) const {
    for (std::size_t i=0; i<cpus.size(); ++i)
        if (std::find(cpus[i].begin(), cpus[i].end(), cpu)!=cpus[i].end()) return nodes[i];
    return -1;
}

std::size_t pageSize() {
    static const std::size_t page = [] {
#if defined(_WIN32)
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        return std::size_t(info.dwPageSize);
#else
        const long value = sysconf(_SC_PAGESIZE);
        return value > 0 ? std::size_t(value) : std::size_t(0);
#endif
    }();
    return page;
}

bool NodeSet::add(int node) {
    if (node < 0 || unsigned(node) >= words.size()*bits) return false;
    words[node/bits] |= 1UL << (node%bits);
    return true;
}
bool NodeSet::has(int node) const {
    return node >= 0 && unsigned(node) < words.size()*bits && (words[node/bits] & (1UL << (node%bits)));
}
bool NodeSet::bind(void *data, std::size_t bytes, bool migrate, bool interleave) const {
#ifdef FLRT_LINUX_POLICY
    return syscall(SYS_mbind, data, bytes, interleave ? MPOL_INTERLEAVE : MPOL_BIND,
                   words.data(), words.size()*bits + 1, migrate ? MPOL_MF_MOVE|MPOL_MF_STRICT : 0) == 0;
#else
    return false;
#endif
}
#ifdef FLRT_LINUX_POLICY
static bool policy(int mode, const NodeSet *nodes) {
    return syscall(SYS_set_mempolicy,mode,nodes ? nodes->words.data() : nullptr,
                   nodes ? nodes->words.size()*NodeSet::bits + 1 : 0) == 0;
}
static bool query(int *mode, NodeSet &nodes, int flags = 0) {
    return syscall(SYS_get_mempolicy,mode,nodes.words.data(),nodes.words.size()*NodeSet::bits,
                   nullptr,flags) == 0;
}
#endif
ScopedPolicy::ScopedPolicy() {
#ifdef FLRT_LINUX_POLICY
    if (!query(&mode,saved) || (mode!=MPOL_DEFAULT && mode!=MPOL_BIND &&
        mode!=MPOL_PREFERRED && mode!=MPOL_LOCAL)) mode=-1;
#endif
}
bool ScopedPolicy::bind(const NodeSet &nodes) {
#ifdef FLRT_LINUX_POLICY
    if (mode>=0 && policy(MPOL_BIND,&nodes)) {
        changed=true;
        return true;
    }
#endif
    return false;
}
bool ScopedPolicy::restore() {
#ifdef FLRT_LINUX_POLICY
    if (changed && !policy(mode,mode==MPOL_DEFAULT || mode==MPOL_LOCAL ? nullptr : &saved)) return false;
    changed=false;
#endif
    return true;
}
ScopedPolicy::~ScopedPolicy() {
    if (!restore()) std::perror("cannot restore host loader memory policy");
}

void *allocate(std::size_t bytes,int node) {
    if (!bytes) return nullptr;
#if defined(_WIN32)
    if (node >= 0) {
        if (auto *p = VirtualAllocExNuma(GetCurrentProcess(), nullptr, bytes,
            MEM_RESERVE|MEM_COMMIT, PAGE_READWRITE, DWORD(node))) return p;
    }
    return VirtualAlloc(nullptr,bytes,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);
#else
    void *base=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    if (base==MAP_FAILED) return nullptr;
    NodeSet one;
    if (node>=0 && one.add(node)) one.bind(base,bytes); // Placement is an optimization.
    return base;
#endif
}
void release(void *base,std::size_t bytes) {
    if (!base) return;
#if defined(_WIN32)
    VirtualFree(base,0,MEM_RELEASE);
#else
    munmap(base,bytes);
#endif
}

bool pinWorker(int cpu,int node) {
    if (node < 0 || cpu < 0 || topology().nodeForCpu(cpu) != node) return false;
#ifdef FLRT_LINUX_POLICY
    if (cpu>=CPU_SETSIZE) return false;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(cpu,&mask);
    if (sched_setaffinity(0,sizeof(mask),&mask)) return false;
    NodeSet one;
    if (one.add(node)) policy(MPOL_BIND,&one);
    return true; // The mapping itself can carry the policy.
#elif defined(_WIN32) && !defined(FLRT_PORTABLE_HOST)
    if (cpu%64>=int(sizeof(KAFFINITY)*8)) return false;
    GROUP_AFFINITY mask{};
    mask.Group=WORD(cpu/64);
    mask.Mask=KAFFINITY(1)<<(cpu%64);
    return SetThreadGroupAffinity(GetCurrentThread(), &mask, nullptr)!=0;
#else
    return false;
#endif
}

#ifdef FLRT_LINUX_POLICY
static bool ReadSysfsInt(const std::string &path, int &value) {
    std::ifstream input(path);
    input >> value;
    return !input.fail();
}

static std::vector<int> spread(
        const std::vector<int> &cpuIds) {
    struct CoreGroup {
        std::vector<int> cpuIds;
    };
    struct CacheGroup {
        std::vector<CoreGroup> cores;
        std::map<int, int> coreToIndex;
    };

    std::vector<CacheGroup> caches;
    std::map<int, int> cacheToIndex;
    for (int cpuId : cpuIds) {
        const std::string cpuPath =
            "/sys/devices/system/cpu/cpu" + std::to_string(cpuId);
        int cacheId = -1;
        int coreId = -1;
        if (!ReadSysfsInt(cpuPath + "/cache/index3/id", cacheId) ||
            !ReadSysfsInt(cpuPath + "/topology/core_id", coreId)) {
            return cpuIds;
        }

        auto cacheIt = cacheToIndex.find(cacheId);
        if (cacheIt == cacheToIndex.end()) {
            int cacheIndex = (int)caches.size();
            cacheToIndex[cacheId] = cacheIndex;
            caches.emplace_back();
            cacheIt = cacheToIndex.find(cacheId);
        }
        CacheGroup &cache = caches[cacheIt->second];
        auto coreIt = cache.coreToIndex.find(coreId);
        if (coreIt == cache.coreToIndex.end()) {
            int coreIndex = (int)cache.cores.size();
            cache.coreToIndex[coreId] = coreIndex;
            cache.cores.emplace_back();
            coreIt = cache.coreToIndex.find(coreId);
        }
        cache.cores[coreIt->second].cpuIds.push_back(cpuId);
    }

    if (caches.size() <= 1) {
        return cpuIds;
    }

    size_t maxCores = 0;
    size_t maxThreadsPerCore = 0;
    for (const CacheGroup &cache : caches) {
        maxCores = std::max(maxCores, cache.cores.size());
        for (const CoreGroup &core : cache.cores) {
            maxThreadsPerCore =
                std::max(maxThreadsPerCore, core.cpuIds.size());
        }
    }

    std::vector<int> spreadCpuIds;
    spreadCpuIds.reserve(cpuIds.size());
    // Select one physical core from every LLC before taking the next core
    // from an already-used LLC.  SMT siblings are considered only after
    // every physical core has been selected.
    for (size_t sibling = 0; sibling < maxThreadsPerCore; sibling++) {
        for (size_t core = 0; core < maxCores; core++) {
            for (const CacheGroup &cache : caches) {
                if (core < cache.cores.size() &&
                    sibling < cache.cores[core].cpuIds.size()) {
                    spreadCpuIds.push_back(
                        cache.cores[core].cpuIds[sibling]);
                }
            }
        }
    }
    return spreadCpuIds.size() == cpuIds.size() ? spreadCpuIds : cpuIds;
}

static int nodeOf(int cpu) {
    const auto path="/sys/devices/system/cpu/cpu"+std::to_string(cpu);
    DIR *dir=opendir(path.c_str());
    if (!dir) return -1;
    int node=-1;
    while (auto *e=readdir(dir)) {
        char extra;
        if (std::sscanf(e->d_name,"node%d%c",&node,&extra)==1) break;
        node=-1;
    }
    closedir(dir);
    return node;
}
static Topology detect() {
    // Respect both taskset and the allowed memory set. If a container
    // disallows memory policies, use ordinary first-touch allocation.
    cpu_set_t inherited;
    NodeSet allowed, current;
    int mode=-1;
    if (sched_getaffinity(0,sizeof(inherited),&inherited) ||
        !query(nullptr,allowed,MPOL_F_MEMS_ALLOWED) || !query(&mode,current) ||
        (mode!=MPOL_DEFAULT && mode!=MPOL_BIND && mode!=MPOL_LOCAL)) return {};
    std::vector<std::vector<int>> cpus(allowed.words.size()*NodeSet::bits);
    for (int cpu=0;cpu<CPU_SETSIZE;++cpu) if (CPU_ISSET(cpu,&inherited)) {
        const int node=nodeOf(cpu);
        if (node<0) return {};
        if (allowed.has(node) && (mode!=MPOL_BIND || current.has(node))) cpus[node].push_back(cpu);
    }
    Topology t;
    for (int i=0;i<int(cpus.size());++i) if (!cpus[i].empty()) {
        t.nodes.push_back(i);
        t.cpus.push_back(std::move(cpus[i]));
    }
    if (t.nodes.size()<2) return {};
    for (auto &team:t.cpus) team=spread(team);
    // Probe on a private, untouched page; never change the caller's policy.
    void *base=allocate(pageSize());
    if (!base) return {};
    bool ok=true;
    for (int node:t.nodes) {
        NodeSet one;
        if (!one.add(node) || !one.bind(base,pageSize())) { ok=false; break; }
    }
    release(base,pageSize());
    return ok ? t : Topology{};
}
#endif
#if defined(_WIN32) && !defined(FLRT_PORTABLE_HOST)
static Topology detect() {
    ULONG last=0;
    if (!GetNumaHighestNodeNumber(&last) || !last || last>=1024) return {};
    USHORT count=GetActiveProcessorGroupCount();
    std::vector<USHORT> groups(count);
    auto process=GetCurrentProcess();
    if (!GetProcessGroupAffinity(process,&count,groups.data()) || !count) return {};
    groups.resize(count);
    DWORD_PTR processMask=~DWORD_PTR(0), systemMask=0;
    if (count==1 && !GetProcessAffinityMask(process,&processMask,&systemMask)) return {};
    Topology t;
    for (ULONG id=0;id<=last;++id) {
        GROUP_AFFINITY a{};
        if (!GetNumaNodeProcessorMaskEx(USHORT(id),&a) ||
            std::find(groups.begin(),groups.end(),a.Group)==groups.end()) continue;
        auto mask=a.Mask & processMask;
        if (!mask) continue;
        t.nodes.push_back(int(id));
        auto &team=t.cpus.emplace_back();
        for (int bit=0;bit<int(sizeof(mask)*8);++bit)
            if ((mask>>bit)&1) team.push_back(int(a.Group)*64+bit);
    }
    return t;
}
#endif
const Topology &topology() {
    static const Topology t=[] {
#if defined(FLRT_LINUX_POLICY) || (defined(_WIN32) && !defined(FLRT_PORTABLE_HOST))
        auto t=detect();
        if (t.nodes.size()>=2) return t;
#endif
        return Topology{{-1},{{}}};
    }();
    return t;
}
bool pinTeamWorker(int index,int workers) {
    const auto &t=topology();
    if (workers<2 || index<0 || index>=workers || t.nodes.size()<2) return false;
    const auto lane=index%t.nodes.size();
    const auto &team=t.cpus[lane];
    return pinWorker(team[(index/t.nodes.size())%team.size()], t.nodes[lane]);
}

// Only for new, untouched, page-aligned mappings owned by the caller.
bool distribute(void *base,std::size_t bytes) {
    const auto &t=topology();
    const auto page=pageSize();
    const auto count=t.nodes.size();
    if (!base || !page || uintptr_t(base)%page || count<2 || bytes/page<count) return false;
#ifdef FLRT_LINUX_POLICY
    NodeSet nodes;
    for (int node:t.nodes) if (!nodes.add(node)) return false;
    return nodes.bind(base,bytes,false,true);
#elif defined(_WIN32) && !defined(FLRT_PORTABLE_HOST)
    // Windows has no mbind for existing mappings. Fault new pages on local workers.
    auto *ptr=static_cast<volatile unsigned char *>(base);
    const auto stripe=std::min(std::size_t(2)<<20,bytes/count/page*page);
    if (!stripe) return false;
    std::atomic<bool> ok{true};
    std::vector<std::thread> threads;
    threads.reserve(count);
    try {
        for (std::size_t i=0;i<count;++i)
            threads.emplace_back([&,i] {
                if (!pinTeamWorker(int(i),int(count))) { ok=false; return; }
                for (std::size_t off=i*stripe;off<bytes;off+=stripe*count)
                    for (std::size_t j=off;j<std::min(bytes,off+stripe);j+=page) ptr[j]=0;
            });
    } catch(const std::system_error &) { ok=false; }
    for (auto &worker:threads) worker.join();
    return ok;
#else
    return false;
#endif
}
} // namespace flrt::host
