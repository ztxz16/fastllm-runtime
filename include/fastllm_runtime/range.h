#pragma once
#include <cstdint>
#include <string>

namespace flrt::io {
// Parallel read into unpublished final storage. Linux cold files may bypass
// the page cache. Unsupported alignment and partial reads use positioned I/O.
void readWeightRange(const std::string &path, uint64_t offset, uint8_t *dest,
                     uint64_t size, int concurrency);
}
