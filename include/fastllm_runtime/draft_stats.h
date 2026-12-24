#pragma once
#include <algorithm>
#include <array>
#include <cmath>

namespace flrt::draft {
// Shared arithmetic only. Engines own the cost prior, exploration policy,
// choice of storage, batch limits and commit/rollback of model state.
struct Statistics {
    static constexpr double residualAgeDecay = 0.996;
    static constexpr int maxResidualAge = 512;
    static constexpr double continuationAgeDecay = 0.975;
    static constexpr int maxContinuationAge = 256;
    static constexpr int warmupSamples = 3;
    static constexpr int numBins = 6;

    // Keep all cold observations in absolute milliseconds. Different widths
    // can finish warming up in a different order from their first appearance.
    struct Warmup {
        int samples = 0;
        int highStreak = 0;
        bool Known() const { return samples >= warmupSamples; }
        void Record(double elapsed, double &fastest) {
            fastest = samples ? std::min(fastest, elapsed) : elapsed;
            ++samples;
        }
        bool Transient(bool high) {
            highStreak = high ? std::min(highStreak + 1, 4) : 0;
            return high && highStreak < 4;
        }
    };

    struct Cost : Warmup {
        double value = 0;
        void Update(double elapsed) {
            if (!(elapsed > 0) || !std::isfinite(elapsed)) return;
            if (!Known()) return Record(elapsed, value);
            if (Transient(elapsed > 2 * value)) return;
            value += 0.15 * (std::min(elapsed, 2 * value) - value);
        }
    };

    // Model verification cost as baseline + slope * (w - 1) + residual[w].
    // The shared baseline tracks context/attention regime shifts across all
    // widths; consecutive width transitions learn the local slope free of
    // context confounding; per-width residuals capture genuine non-monotonic
    // shape cliffs while decaying gently toward zero when unobserved so noisy
    // initial samples or regime shifts never permanently lock out a width.
    struct VerificationCost : Warmup {
        double residual = 0;
        double fastest = 0;
        int last = 0;
    };

    // The peak is a feature of q, not the probability of the sampled token.
    // Estimate P(accept | position, peak) only where the verifier reached that
    // position. In particular, an untested suffix is not a set of rejections.
    struct Estimate {
        double successes = 0, trials = 0;
        void Update(bool accepted) {
            successes = 0.95 * successes + double(accepted);
            trials = 0.95 * trials + 1;
        }
        double Predict(double prior) const {
            return (successes + 4 * prior) / (trials + 4);
        }
    };

    // Continuation probabilities are only observed on width >= 2 rounds. Decay
    // unobserved continuation cells gently toward the live pooled acceptance
    // rate of the same confidence bin so prose rejections cannot permanently
    // deadlock sequential MTP at width 1 once high-acceptance code resumes.
    struct ContinuationEstimate : Estimate {
        int last = 0;
        void UpdateAt(bool accepted, int now) {
            const int age = now - last;
            if (age > 0 && trials > 0) {
                const double factor = std::pow(continuationAgeDecay, std::min(age, maxContinuationAge));
                successes *= factor;
                trials *= factor;
            }
            last = now;
            Update(accepted);
        }
        double PredictAt(double prior, int now) const {
            const int age = now - last;
            if (age <= 0 || trials <= 0) return Predict(prior);
            const double factor = std::pow(continuationAgeDecay, std::min(age, maxContinuationAge));
            return (successes * factor + 4 * prior) / (trials * factor + 4);
        }
    };

    using ConfidenceBins = std::array<Estimate, numBins>;
    struct Position {
        // A collapsed sampling distribution is much more reliable than just a
        // large top-1 mass. Keep it separate when the task changes mid-stream.
        ConfidenceBins bins;
        static int Bin(double peak) {
            if (peak >= 0.999) return 5;
            if (peak >= 0.9) return 4;
            return int(peak * 4);
        }
    };

    static double residual(const VerificationCost &v, int round) {
        if (!v.Known()) return 0;
        const int age = round - v.last;
        if (age <= 0) return v.residual;
        return v.residual * std::pow(residualAgeDecay, std::min(age, maxResidualAge));
    }
};
} // namespace flrt::draft
