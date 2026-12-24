#pragma once

namespace flrt::topk {
inline constexpr int Capacity = 64;
struct Row { const float *logits; float inverseTemperature; };
struct Candidate { float score; int token; };
struct alignas(8) Shard {
    Candidate candidates[Capacity];
    int nanCount;
};
} // namespace flrt::topk
