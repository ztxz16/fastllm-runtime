#include <fastllm_runtime/kv/pages.h>
#include <fastllm_runtime/moe/exchange.h>
#include <fastllm_runtime/moe/split.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #x); return 1; } } while (0)
using namespace flrt::kv;

int main() {
    KvMemConfig cfg;
    cfg.enabled = true;
    cfg.maxTokens = 128;
    cfg.residentTokens = 20;
    cfg.sinkTokens = cfg.recentTokens = cfg.retrievalTokens = cfg.prefillTokens = 4;
    cfg.hostBytes = 128;
    KvMemPages pages(cfg, 4, 4);
    std::array<std::array<uint8_t, 4>, 5> data{};
    int backed = 0, restored = 0;
    const KvMemPages::ReadPages save = [&](const auto &batch) {
        for (auto &p : batch) {
            std::memcpy(p.data, data.at(p.slot).data(), 4);
            ++backed;
        }
    };
    const KvMemPages::WritePages restore = [&](const auto &batch) {
        for (auto &p : batch) {
            std::memcpy(data.at(p.slot).data(), p.data, 4);
            ++restored;
        }
    };
    auto append = [&](int n, const std::vector<float> &scores) {
        const int begin = pages.Tokens();
        pages.Append(n, scores, save, restore);
        for (int i = begin; i < begin + n; ++i)
            data.at(pages.Slot(i / 4))[i % 4] = uint8_t(i);
    };
    for (int i = 0; i < 5; ++i) append(4, {});
    const std::vector<float> scores{0.f, 0.f, std::numeric_limits<float>::quiet_NaN(), 0.f};
    append(4, scores);
    CHECK(pages.Visible() == std::vector<int>({0,1,4,5}));
    CHECK(backed == 1 && restored == 0);
    pages.BeginTransaction(4);
    append(4, {0,0,1});
    CHECK(pages.Visible() == std::vector<int>({0,2,5,6}));
    CHECK(restored == 1 && data.at(pages.Slot(2))[3] == 11);
    pages.FinishTransaction(0);
    CHECK(pages.Tokens() == 24 && pages.Stats().residentPages == 4);
    pages.BeginTransaction(4);
    append(4, {0,0,1});
    pages.FinishTransaction(3);
    CHECK(pages.Tokens() == 27 && pages.Stats().residentPages == 5);
    pages.BeginTransaction(4);
    append(4, scores);
    pages.FinishTransaction(1);
    CHECK(pages.Tokens() == 28 && data.at(pages.Slot(6))[3] == 27);
    pages.BeginTransaction(4);
    pages.FinishTransaction(0);
    for (int i = 7; i < 32; ++i) {
        append(4, i % 2 ? scores : std::vector<float>{0,0,1});
        const auto &view = pages.Visible();
        CHECK(view.size() == 4 && view[0] == 0 && view[1] == (i % 2 ? 1 : 2) &&
              view[2] == i - 1 && view[3] == i);
        std::array<bool, 5> used{};
        for (int page : view) {
            int slot = pages.Slot(page);
            CHECK(!used.at(slot));
            used[slot] = true;
            for (int j = 0; j < 4; ++j) CHECK(data.at(slot)[j] == 4 * page + j);
        }
    }
    CHECK(pages.Stats().hostBytes == 4u * backed && pages.Stats().restoredPages == unsigned(restored));
    CHECK(pages.Stats().evictedPages > unsigned(backed));

    flrt::moe::MoeExchangePlan plan;
    CHECK(plan.Init(3, 8, 7, 2, 5) && plan.Valid(plan.homes, plan.owners));
    auto homes = plan.homes, owners = plan.owners;
    const auto old = owners[0];
    const int incoming = 7;
    homes[old] = homes[incoming];
    homes[incoming] = ~0;
    owners[0] = incoming;
    CHECK(plan.Valid(homes, owners));
    homes[old] = ~0;
    CHECK(!plan.Valid(homes, owners));
    using Reuse = flrt::moe::NVFP4Reuse;
    CHECK(Reuse::Sweep(3, 3) == 0 && Reuse::Sweep(4, 3) == 1);
    const Reuse history{10, 1};
    CHECK(history.Recent(12) == 4 && history.Recent(74) == 0);
    return 0;
}
