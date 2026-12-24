#include <fastllm_runtime/draft_stats.h>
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
}
