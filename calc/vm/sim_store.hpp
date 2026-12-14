// SimStore: an in-calculator backing store for CEmu, which cannot host the
// USB link (docs/m0.md). Unwritten pages hold the test pattern; written pages
// are kept in a small pool, so a run in CEmu may write at most pool_pages
// distinct pages.
#pragma once

#include <cstdint>

#include "vm.hpp"

namespace sim {

class SimStore final : public vm::Store {
public:
    static constexpr unsigned pool_pages = 8;
    explicit SimStore(unsigned pages) : pages_(pages) {}
    bool read(unsigned vpn, std::uint8_t* frame) override;
    bool write(unsigned vpn, std::uint8_t* frame) override;
    unsigned pages() override { return pages_; }

private:
    unsigned pages_;
};

void start_clock();  // GPT3 counting CPU cycles, for vm::cycles() (GPT1 is clock())

}  // namespace sim
