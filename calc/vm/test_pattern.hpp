// The test image's contents: byte at virtual address a is pattern(a).
// host/pagerd.py --create-test and host/vmverify.py compute the same thing.
#pragma once

#include <cstdint>

namespace testpat {

inline std::uint8_t pattern(std::uint32_t a) {
    const auto* b = reinterpret_cast<const std::uint8_t*>(&a);
    return std::uint8_t(b[0] ^ (b[1] * 3) ^ (b[2] * 5) ^ (b[3] * 7));
}
// What the write phase stores.
inline std::uint8_t written(std::uint32_t a) {
    return std::uint8_t(pattern(a) ^ 0xA5);
}

}  // namespace testpat
