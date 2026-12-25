#include <fastllm_runtime/adaptive_draft.h>
#include <limits>
#include <cmath>
#include <cstdio>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed: %s\n", #x); return 1; } } while(false)

int main() {
    using Stats = flrt::draft::Statistics;
    Stats::Cost cost;
    cost.Update(0);
    cost.Update(std::numeric_limits<double>::infinity());
    CHECK(!cost.samples);
    for (double t : {8., 5., 9.}) cost.Update(t);
    CHECK(cost.Known() && cost.value==5.);
    for (int i=0;i<3;++i) cost.Update(99.);
    CHECK(cost.value==5.);
    cost.Update(99.);
    CHECK(cost.value==5.75);
    CHECK(Stats::Position::Bin(0.9)==4 && Stats::Position::Bin(0.999)==5);
    Stats::ContinuationEstimate cont;
    cont.UpdateAt(true,1);
    CHECK(cont.PredictAt(.5,500) < cont.PredictAt(.5,1));
    Stats::VerificationCost v;
    v.residual=1.;
    CHECK(Stats::residual(v,30)==0.);
    v.samples=Stats::warmupSamples;
    CHECK(Stats::residual(v,30)>0. && Stats::residual(v,30)<1.);

    using namespace flrt::draft;
    AdaptiveDraftWindow<> block;
    WindowPolicy policy;
    const float peaks[] = {1, .15f, .01f, 1};
    auto peak = [&](int, int pos) { return peaks[pos]; };
    block.Reset(2, 2);
    CHECK(block.BlockWidth(2, 2, peak) == 2);
    policy.initialSlope = .10;
    policy.residualLimit = .05;
    policy.capColdStep = false;
    block.Reset(2, 2, policy);
    CHECK(block.BlockWidth(2, 2, peak) == 1);
    CHECK(block.BlockWidth(0, 2, peak) == 0);
    CHECK(block.BlockWidth(3, 2, peak) == 0);
    int inspected = 0;
    block.Reset(4);
    CHECK(block.BlockWidth(1, 4, [&](int, int i) {
        ++inspected;
        return i == 0 ? 1.f : .001f;
    }) == 1);
    CHECK(inspected == 2);

    // Unverified suffixes must not affect calibration. Exercise both storage
    // policies on the same history, including a repeated reset and a cold spike.
    AdaptiveDraftWindow<3, 4> fixed;
    AdaptiveDraftWindow<> dynamic;
    for (int i = 0; i < 100; ++i) {
        fixed.Reset(3);
        dynamic.Reset(3, 4);
        const double ms = i % 13 ? 6. : 40.;
        fixed.ObserveTime(2, ms);
        dynamic.ObserveTime(2, ms);
        fixed.ObservePrefix({1, .2f, .01f}, 3, 1);
        dynamic.ObservePrefix({1, .2f, 1}, 3, 1);
        int batch = i % 4 + 1;
        fixed.BeginSequence(batch, 0);
        dynamic.BeginSequence(batch, 0);
        for (int j=0; j<3; ++j) {
            auto a = fixed.Step(j, peaks, j+1, 3);
            auto b = dynamic.Step(j, peaks, j+1);
            CHECK(int(a) == int(b));
            if (a != decltype(fixed)::Action::Continue) break;
        }
    }
    fixed.Reset(4);
    CHECK(fixed.Limit() == 0);
    fixed.Reset(3);
    fixed.BeginSequence(5, 0);
    CHECK(fixed.Step(0, peaks, 1) == decltype(fixed)::Action::Discard);
    fixed.BeginSequence(1, 0);
    CHECK(fixed.Step(0, peaks, 1, 1) == decltype(fixed)::Action::Finish);
    fixed.BeginSequence(1, 0);
    CHECK(fixed.Step(0, nullptr, 1) == decltype(fixed)::Action::Finish);

    WindowPolicy sequential;
    sequential.probeColdWidth = true;
    block.Reset(2, 1, sequential);
    for (int i=0; i<3; ++i) {
        block.BeginSequence(1, 0);
        block.Step(0, peaks, 2);
        block.ObserveTime(1, 18);
        block.ObservePrefix({1}, 1, 1);
    }
    for (int i=0; i<3; ++i) block.ObserveTime(2, 100);
    block.BeginSequence(1, 0);
    CHECK(block.Step(0, peaks, 2) == decltype(block)::Action::Continue);
}
