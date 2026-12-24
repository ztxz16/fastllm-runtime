#pragma once

namespace flrt::cuda {
// Width and alignment are part of the packed F32 x F16 contract. The
// caller owns workspace and may decline this path before allocating outputs.
struct Router256Top8 {
    static constexpr int splits = 4;
    static constexpr bool supports(int sm, int rows, int width) {
        return sm >= 70 && rows >= 1 && rows <= 8 &&
               width >= 256 && width <= 4096 && width % 64 == 0;
    }
    static constexpr int partialFloats(int rows) { return rows * 256 * splits; }
    static constexpr int sharedBytes(int rows, int width) {
        return rows * (width / splits) * sizeof(float);
    }
};
} // namespace flrt::cuda
