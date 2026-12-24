#include <fastllm_runtime/paths.h>
#include <thread>

int main() {
    namespace p = flrt::paths;
    flrt_paths_configure(p::Verification | p::Gdn | p::Experts | p::Loan);
    p::Recipe child, parent;
    {
        p::Capture build(child);
        p::hit(p::VerifyFused);
        p::moe(true, 4, p::Batched, true);
        p::moe(false, 4, p::PerExpert, true);
    }
    p::replay(child); // warmup is outside the measurement
    flrt_paths_begin();
    {
        p::Capture build(parent);
        p::replay(child);
        p::hit(p::PrefillPartial);
        p::verification(4, false);
    }
    std::thread worker([&] { p::replay(parent); });
    p::replay(parent);
    worker.join();
    p::verification(4, true);
    p::verification(2, false, true);
    p::loan(64, 96);
    p::loan(96, 64);
    flrt_paths_end();
    flrt_paths_begin();
    flrt_paths_end();
}
