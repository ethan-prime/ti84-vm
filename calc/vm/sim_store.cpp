#include "sim_store.hpp"

#include <sys/timers.h>

#include <cstring>

#include "test_pattern.hpp"

namespace sim {

namespace detail {
struct Slot {
    unsigned vpn;
    std::uint8_t data[vm::page_size];
};
Slot pool[SimStore::pool_pages];
unsigned used;

Slot* find(unsigned vpn) {
    for (unsigned i = 0; i < used; ++i)
        if (pool[i].vpn == vpn)
            return &pool[i];
    return nullptr;
}
}  // namespace detail

bool SimStore::read(unsigned vpn, std::uint8_t* frame) {
    if (detail::Slot* s = detail::find(vpn)) {
        std::memcpy(frame, s->data, vm::page_size);
        return true;
    }
    // pattern(a) = b0 ^ 3*b1 ^ 5*b2 ^ 7*b3: constant apart from b0 within
    // each 256-byte block
    const std::uint32_t a = std::uint32_t(vpn) << vm::page_bits;
    for (unsigned blk = 0; blk < vm::page_size / 256; ++blk) {
        const std::uint8_t k = testpat::pattern(a + blk * 256);  // b0 = 0
        std::uint8_t* d = frame + blk * 256;
        for (unsigned j = 0; j < 256; ++j) d[j] = std::uint8_t(j ^ k);
    }
    return true;
}

bool SimStore::write(unsigned vpn, std::uint8_t* frame) {
    detail::Slot* s = detail::find(vpn);
    if (!s) {
        if (detail::used == pool_pages)
            return false;
        s = &detail::pool[detail::used++];
        s->vpn = vpn;
    }
    std::memcpy(s->data, frame, vm::page_size);
    return true;
}

void start_clock() {
    timer_Disable(3);
    timer_Set(3, 0);
    timer_Enable(3, TIMER_CPU, TIMER_NOINT, TIMER_UP);
}

}  // namespace sim

std::uint32_t vm::cycles() {
    return timer_GetSafe(3, TIMER_UP);
}
