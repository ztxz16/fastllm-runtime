#pragma once
#include <fastllm_runtime/draft_stats.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <type_traits>
#include <vector>

namespace flrt::draft {

// Set by the engine for each execution shape. The prior applies only until
// timing data are available. Residual limits protect the initial fit.
struct WindowPolicy {
    double initialSlope = 0.05;
    double residualLimit = 0;   // fraction of baseline, zero disables clipping
    bool capColdStep = true;    // sequential proposals may trigger graph capture
    bool probeColdWidth = false;

    bool operator==(const WindowPolicy &p) const {
        return initialSlope == p.initialSlope && residualLimit == p.residualLimit &&
               capColdStep == p.capColdStep && probeColdWidth == p.probeColdWidth;
    }
};

// One owner per execution shape (model, draft algorithm and live batch size).
// The caller supplies wall times in milliseconds. No device or sampler state
// is owned here. A window counts proposals, excluding the mandatory target row.
template<int MaxDepth = 0, int MaxBatch = 0>
class AdaptiveDraftWindow : private Statistics {
    static constexpr bool fixed = MaxDepth > 0;
    static_assert((MaxDepth == 0 && MaxBatch == 0) || (fixed && MaxBatch > 0));
    template<class T, int N>
    using Buffer = std::conditional_t<fixed, std::array<T, N>, std::vector<T>>;
    WindowPolicy policy;
    int depth = 0, live = 0;
    struct VerificationCost : flrt::draft::Statistics::VerificationCost {
        int probes = 0;
    };

    // Pooled acceptance calibrates unseen suffix positions and stale
    // continuation cells without overriding higher conditional acceptance
    // learned at deep positions reached on long runs.
    ConfidenceBins pooled;
    std::array<ContinuationEstimate, numBins> continuation;
    Buffer<VerificationCost, MaxDepth + 1> verify{};
    Buffer<Position, MaxDepth> positions{};
    Cost firstDraft, nextDraft;
    double costBaseline = 0;
    double costSlope = 0;
    int prevWidth = 0;
    double prevElapsed = 0;
    int round = 0;
    double lastTime = 0, expected = 0, spent = 0;
    Buffer<double, MaxBatch> survival{};

    void Start(int batch) {
        live = batch > 0 && batch <= int(survival.size()) ? batch : 0;
        std::fill_n(survival.begin(), live, 1.);
    }

    double EffectiveResidual(int width) const {
        return residual(verify[width], round);
    }

    double VerifyCost(int width) const {
        if (!(costBaseline > 0)) return 1 + policy.initialSlope * (width - 1);
        return std::max(1e-3, costBaseline + costSlope * (width - 1) + EffectiveResidual(width));
    }

    void UpdateSlope(int width, double elapsed) {
        if (prevWidth <= 0 || width == prevWidth) return;
        const double slope = std::clamp((elapsed - prevElapsed) / (width - prevWidth),
                                        0.0, 0.25 * costBaseline);
        costSlope += 0.05 * (slope - costSlope);
    }

    template<class Peak>
    bool Extend(int index, Peak peak, double &added, double &next) {
        added = 0;
        next = 0;
        for (int lane = 0; lane < live; ++lane) {
            const double p = peak(lane);
            if (!(p >= 0 && p <= 1)) return false;
            const int bin = Position::Bin(p);
            const double base = pooled[bin].Predict(p);
            survival[lane] *= positions[index].bins[bin].Predict(base);
            added += survival[lane];
            next += survival[lane] * continuation[bin].PredictAt(base, round);
        }
        return true;
    }

    bool ShouldContinue(int index, int limit, double tokens, double next, double added,
                        double bestStop, double baseSpent, double stepCost) const {
        if (index + 1 >= limit || added <= 0) return false;
        const double survivalRate = next / added;
        double projected = tokens;
        for (int w = index + 2; w <= limit; ++w) {
            projected += next;
            const double elapsed = VerifyCost(w) + baseSpent + (w - index - 1) * stepCost;
            if (projected > bestStop * elapsed) return true;
            next *= survivalRate;
        }
        return false;
    }

public:
    enum class Action { Discard, Finish, Continue };

    int Limit() const { return depth; }

    // Dynamic buffers grow only during setup. Fixed storage requires no heap,
    // including during Reset. Preserve calibration on repeated shape setup.
    void Reset(int limit, int batch = fixed ? MaxBatch : 1, WindowPolicy options = {}) {
        limit = std::max(0, limit);
        if constexpr (fixed) {
            if (limit > MaxDepth) limit = 0;
        }
        if (depth != limit || !(policy == options)) {
            *this = AdaptiveDraftWindow{};
            depth = limit;
            policy = options;
            if constexpr (!fixed) {
                positions.resize(depth);
                verify.resize(depth + 1);
            }
        }
        if constexpr (!fixed) {
            if (batch > int(survival.size())) survival.resize(batch);
        }
    }

    void ObserveTime(int width, double elapsed) {
        if (width < 1 || width > Limit() || !(elapsed > 0) || !std::isfinite(elapsed)) return;
        ++round;
        auto &entry = verify[width];
        if (!entry.Known()) {
            entry.Record(elapsed, entry.fastest);
            if (!entry.Known()) return;
            if (!(costBaseline > 0)) {
                costBaseline = std::max(1e-3, entry.fastest / (1 + policy.initialSlope * (width - 1)));
                costSlope = policy.initialSlope * costBaseline;
            } else if (std::abs(entry.fastest - VerifyCost(width)) < 0.25 * costBaseline) {
                UpdateSlope(width, entry.fastest);
            }
            entry.last = round;
            const double fit = costBaseline + costSlope * (width - 1);
            entry.residual = entry.fastest - fit;
            // Sequential MTP may still be capturing dense segments on all
            // three visits. Don't price a rare width permanently at its
            // capture cost. Subsequent warm samples learn actual cliffs.
            if (policy.probeColdWidth && firstDraft.samples)
                entry.residual = std::min(entry.residual, policy.initialSlope * fit);
            if (policy.residualLimit > 0) {
                const double bound = policy.residualLimit * costBaseline;
                entry.residual = std::clamp(entry.residual, -bound, bound);
            }
            prevWidth = width;
            prevElapsed = entry.fastest;
            return;
        }
        const double predicted = VerifyCost(width);
        // Reject secondary graph captures (e.g. short->indexed QSA transition)
        // and transient stalls; adapt if a large latency shift persists.
        if (entry.Transient(elapsed > 1.5 * predicted)) {
            prevWidth = 0;
            return;
        }
        const double bounded = std::clamp(elapsed, 0.5 * predicted, 1.5 * predicted);
        UpdateSlope(width, bounded);
        entry.residual = EffectiveResidual(width);
        entry.last = round;
        const double error = bounded - VerifyCost(width);
        costBaseline = std::max(1e-3, costBaseline + 0.15 * error);
        entry.residual += 0.10 * error;
        prevWidth = width;
        prevElapsed = bounded;
    }

    void ObservePrefix(const Buffer<float, MaxDepth> &peaks, int width, int accepted) {
        const int count = std::min({Limit(), width, accepted + 1, int(peaks.size())});
        for (int i = 0; i < count; ++i) {
            const double p = peaks[i];
            if (!(p >= 0 && p <= 1)) continue;
            const int bin = Position::Bin(p);
            const bool hit = i < accepted;
            pooled[bin].Update(hit);
            positions[i].bins[bin].Update(hit);
            if (i + 1 < count) continuation[bin].UpdateAt(i + 1 < accepted, round);
        }
    }

    // Strictly causal prefix selection for block proposals (e.g. DFlash2 whose
    // candidate selector conditions q_i on the previous draw X_{i-1}). Deciding
    // whether to keep position i only inspects distributions at <= i so an
    // earlier draw is never discarded based on a later conditioned distribution.
    // Once W >= i + 1 is committed, inspecting q_{i+1} for {W >= i + 2} is both
    // free (draft already computed) and strictly causal.
    template<class Peak>
    int BlockWidth(int batch, int limit, Peak peak) {
        limit = std::min(limit, Limit());
        if (batch <= 0 || limit <= 0) return 0;
        if (limit == 1) return 1;
        Start(batch);
        if (!live) return 0;
        double tokens = batch;
        for (int i = 0; i < limit; ++i) {
            double added = 0, next = 0;
            if (!Extend(i, [&](int lane) { return peak(lane, i); }, added, next))
                return limit;
            const double keep = (tokens + added) / VerifyCost(i + 1);
            const double drop = i ? tokens / VerifyCost(i) : 0;
            tokens += added;
            if (i == 0 || keep > drop) continue;
            if (!ShouldContinue(i, limit, tokens, next, added, drop, 0, 0))
                return i;
        }
        return limit;
    }

    void BeginSequence(int batch, double now) {
        Start(batch);
        expected = live;
        lastTime = now;
        spent = 0;
    }

    // Only q at this position and earlier is visible. Never undo an earlier
    // decision after seeing a later distribution conditioned on that draw.
    Action Step(int index, const float *peaks, double now, int limit) {
        limit = std::min(limit, Limit());
        if (index < 0 || index >= Limit() || !live) return Action::Discard;
        if (!peaks) return Action::Finish;
        auto &cost = index ? nextDraft : firstDraft;
        cost.Update(now - lastTime);
        lastTime = now;
        spent += cost.value;
        double added = 0, next = 0;
        if (!Extend(index, [&](int lane) { return peaks[lane]; }, added, next))
            return Action::Finish;
        const double current = VerifyCost(index + 1) + spent;
        // This proposal has already been computed. Only extra verification
        // time is still avoidable. Always keep a valid one-proposal prefix.
        const double keep = (expected + added) / current;
        const double drop = index ? expected / (VerifyCost(index) + spent) : 0;
        const Action stop = index && drop >= keep ? Action::Discard : Action::Finish;
        expected += added;
        // The first continuation may capture a graph. Pricing every future
        // step at that one cold sample can prevent a second observation forever.
        // Use the first step as a ceiling only until continuations warm up.
        double step = nextDraft.value ? nextDraft.value : firstDraft.value;
        if (policy.capColdStep && !nextDraft.Known()) step = std::min(firstDraft.value, step);
        if (ShouldContinue(index, limit, expected, next, added, std::max(keep, drop), spent, step))
            return Action::Continue;
        // Probe a cold continuation only when the current prefix is likely
        // to survive and the next proposal would pay at the fitted cost.
        // No future or sampled token is inspected. Never skip a proposal.
        const int width = index + 2;
        if (policy.probeColdWidth && width <= limit && costBaseline > 0 && !verify[width].Known() &&
            verify[width].probes < warmupSamples &&
            added >= 0.75 * live &&
            (expected + added) > std::max(keep, drop) * (VerifyCost(width) + spent + step)) {
            // A later peak may discard this proposal or extend past this
            // width. Bound exploration even if we never verify it directly.
            ++verify[width].probes;
            return Action::Continue;
        }
        return stop;
    }

    Action Step(int index, const float *peaks, double now) {
        return Step(index, peaks, now, Limit());
    }
};

} // namespace flrt::draft
