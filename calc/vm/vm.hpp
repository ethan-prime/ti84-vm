// vm: demand-paged virtual memory for the TI-84 Plus CE (eZ80, no MMU).
//
// Translation is software: code reaches virtual memory through vptr<T> (one
// access at a time; an inline 16-entry TLB check, the kernel only on a miss)
// or vm::pin() (a raw pointer to a resident page, for assembly kernels).
//
//  - Virtual addresses are 32-bit; pages are 4 KB; vpn = va >> 12 (24 bits).
//  - Frames come from caller-supplied RAM regions (free user RAM, VRAM).
//    Every frame has `slack` writable bytes before it so the store can put a
//    protocol header there and move the page in place, with no copy.
//  - Inverted page table: one entry per frame, found through a hash on vpn.
//  - Replacement is CLOCK over unpinned frames; dirty frames are written back
//    before reuse, and by flush().
#pragma once

#include <cstddef>
#include <cstdint>

namespace vm {

constexpr unsigned page_bits = 12;
constexpr unsigned page_size = 1u << page_bits;
constexpr unsigned page_mask = page_size - 1;
constexpr unsigned slack = 16;  // writable bytes before each frame
constexpr unsigned max_frames = 64;
constexpr unsigned tlb_size = 16;  // direct-mapped on vpn % tlb_size
constexpr unsigned invalid_vpn = 0xFFFFFF;
constexpr unsigned invalid_tag = 0xFFFFFF;  // never equal to vpn << 4 (low nibble set)

// Backing store. The frame pointer always has `slack` writable bytes before
// it. Both calls block until done; false means the store gave up (e.g. the
// user cancelled while the link was down).
struct Store {
    virtual bool read(unsigned vpn, std::uint8_t* frame) = 0;
    virtual bool write(unsigned vpn, std::uint8_t* frame) = 0;
    virtual unsigned pages() = 0;  // size of the virtual space in pages
    // Optional background read (one at a time), for prefetch. read_start
    // false = not started; read_poll / read_wait: 1 done, 0 in progress,
    // -1 failed (the VM then faults the page in the usual way).
    virtual bool read_start(unsigned, std::uint8_t*) { return false; }
    virtual int read_poll() { return -1; }
    virtual int read_wait() { return -1; }
};

struct Region {
    std::uint8_t* base;
    unsigned size;
};

struct Stats {
    std::uint32_t lookups;  // slow-path translations (TLB misses)
    std::uint32_t faults;   // page not resident
    std::uint32_t evictions;
    std::uint32_t writebacks;  // dirty pages written to the store
    std::uint32_t bytes_in, bytes_out;
    std::uint32_t stall_256;  // time spent in the store, in units of 256 cycles (no 89 s wrap)
    std::uint32_t prefetches;  // background reads started
    std::uint32_t pf_hits;     // faults served by a finished background read
    std::uint32_t pf_waits;    // faults that waited for one still in flight
};

// Returns the number of frames carved from the regions (each frame takes
// slack + page_size bytes).
unsigned init(Store& store, const Region* regions, unsigned n_regions);
// Write back every dirty page (pages stay resident).
bool flush();
// True once the store has failed; translations then return a scratch page.
bool failed();
const Stats& stats();
unsigned frames();

// Start reading the page holding va in the background, into a frame taken
// now (dirty victims are written back first). At most one at a time: false
// only if another page's read is in flight (ask again later); true once the
// page is resident, on its way, or cannot be prefetched. Call poll() often
// while computing: the transfer only advances inside it.
bool prefetch(std::uint32_t va);
void poll();

// Pin the page holding va (it stays resident until unpinned) and return a
// pointer to va's byte. Pins nest.
std::uint8_t* pin(std::uint32_t va, bool write);
void unpin(std::uint32_t va);

// CPU cycle counter (48 MHz) provided by the platform layer (link or sim).
std::uint32_t cycles();

namespace detail {
// TLB entry, shared with xlate.s (7 bytes, no padding on the eZ80).
// tag = vpn << 4: bytes 1..3 of the address with the low nibble cleared.
struct TlbEntry {
    unsigned tag;
    std::uint8_t* base;
    bool dirty;  // the frame is already marked dirty: writes may use the TLB
};
static_assert(sizeof(TlbEntry) == 7, "xlate.s assumes 7-byte TLB entries");
static_assert(page_bits == 12 && tlb_size == 16, "xlate.s assumes 4 KB pages and 16 TLB entries");
}  // namespace detail

}  // namespace vm

extern "C" {
extern vm::detail::TlbEntry vm_tlb[vm::tlb_size];
// Fast path in assembly (xlate.s): TLB hit -> pointer; miss -> slow path.
std::uint8_t* vm_translate(std::uint32_t va, bool write);
// Slow path: hash lookup, fault. Returns a pointer to va's byte.
std::uint8_t* vm_translate_slow(std::uint32_t va, bool write);
}

namespace vm {

inline unsigned vpn_of(std::uint32_t va) { return unsigned(va >> page_bits); }  // not for hot paths

[[gnu::always_inline]] inline std::uint8_t* translate(std::uint32_t va, bool write) { return vm_translate(va, write); }

// A pointer into virtual memory. T must not straddle a page: keep objects
// naturally aligned (sizeof(T) a power of two dividing page_size).
template <class T>
class vptr {
public:
    constexpr vptr() = default;
    constexpr explicit vptr(std::uint32_t va) : va_(va) {}

    [[gnu::always_inline]] T load() const {
        T v;
        __builtin_memcpy(&v, translate(va_, false), sizeof(T));
        return v;
    }
    [[gnu::always_inline]] void store(const T& v) const { __builtin_memcpy(translate(va_, true), &v, sizeof(T)); }

    class ref {
    public:
        explicit ref(std::uint32_t va) : va_(va) {}
        operator T() const { return vptr(va_).load(); }
        ref& operator=(const T& v) {
            vptr(va_).store(v);
            return *this;
        }

    private:
        std::uint32_t va_;
    };
    ref operator*() const { return ref(va_); }
    ref operator[](std::int32_t i) const { return ref(va_ + std::uint32_t(i) * sizeof(T)); }

    vptr operator+(std::int32_t i) const { return vptr(va_ + std::uint32_t(i) * sizeof(T)); }
    vptr& operator+=(std::int32_t i) {
        va_ += std::uint32_t(i) * sizeof(T);
        return *this;
    }
    vptr& operator++() {
        va_ += sizeof(T);
        return *this;
    }
    std::uint32_t addr() const { return va_; }

private:
    std::uint32_t va_ = 0;
};

}  // namespace vm
