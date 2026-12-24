#include <fastllm_runtime/file.h>
#include <fastllm_runtime/range.h>
#include <fastllm_runtime/readers.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <fstream>
#include <thread>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { std::fprintf(stderr,"failed line %d: %s\n", __LINE__, #cond); return 1; } } while(false)
int main(int argc, char **argv) {
    using namespace flrt::io;
    CHECK(argc == 2);
    const size_t block = mappingAlignment();
    std::vector<unsigned char> payload((17u << 20) + 23);
    for (size_t i=0;i<payload.size();++i) payload[i] = static_cast<unsigned char>((i*31+i/256)%251);
    {
        std::ofstream out(argv[1],std::ios::binary);
        out.write(reinterpret_cast<const char *>(payload.data()),payload.size());
        CHECK(out.good());
    }
    int fd = openRead(argv[1]);
    CHECK(fd>=0 && fileBytes(fd)==static_cast<int64_t>(payload.size()));
    std::vector<unsigned char> target(payload.size());
    std::atomic<int> errors{0};
    std::vector<std::thread> readers;
    for (unsigned worker=0;worker<8;++worker) readers.emplace_back([&,worker] {
        for (size_t pos=worker*block;pos<payload.size();pos+=8*block) {
            size_t bytes = payload.size()-pos;
            if (!readExact(fd,target.data()+pos,bytes<block?bytes:block,pos)) ++errors;
        }
    });
    for (auto &worker:readers) worker.join();
    CHECK(!errors && payload==target);
    CHECK(readExact(fd,nullptr,0,0));
    CHECK(!readExact(fd,target.data(),1,UINT64_MAX));
    CHECK(!readExact(fd,target.data(),3,payload.size()-2));
    auto *view = static_cast<unsigned char *>(mapReadOnly(fd,block,block));
    CHECK(view && view[0]==payload[block] && view[block-1]==payload[2*block-1]);
    unmap(view,block);
    closeRead(fd);
    std::fill(target.begin(), target.end(), 0);
    readWeightRange(argv[1], 11, target.data()+1, payload.size()-11, 4);
    CHECK(target.front() == 0 && target.back() == 0);
    CHECK(std::equal(payload.begin()+11, payload.end(), target.begin()+1));
    bool rejected = false;
    try { readWeightRange(argv[1], 12, target.data(), payload.size()-11, 2); }
    catch (const std::runtime_error &) { rejected = true; }
    CHECK(rejected);
    std::atomic<int> active{0};
    bool caught = false;
    try {
        runReaders(4, Team::Dedicated, [&](int id, const std::atomic<bool> &stop) {
            if (id == 1) throw std::runtime_error("fault injection");
            ++active;
            while (!stop) std::this_thread::yield();
            --active;
        });
    } catch (const std::runtime_error &) { caught = true; }
    CHECK(caught && active == 0);
    CHECK(std::remove(argv[1])==0);
}
