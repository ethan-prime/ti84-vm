// vm kernel: frame pool, inverted page table, TLB, CLOCK replacement.
#include "vm.hpp"

namespace vm {


namespace kernel {

detail::TlbEntry* const tlb = vm_tlb;

enum : std::uint8_t { f_valid = 1, f_dirty = 2, f_ref = 4 };
constexpr unsigned n_buckets = 64;
constexpr std::uint8_t no_frame = 0xFF;

struct Frame {
    std::uint8_t* data;
    unsigned vpn;
    std::uint8_t flags;
    std::uint8_t pins;
    std::uint8_t next;  // hash chain
};

Store* store;
Frame frame[max_frames];
unsigned n_frames;
std::uint8_t bucket[n_buckets];
unsigned hand;  // CLOCK hand
Stats st;
bool dead;
alignas(4) std::uint8_t scratch[slack + page_size];  // returned after a store failure

unsigned hash(unsigned vpn) {
    return (vpn ^ (vpn >> 6) ^ (vpn >> 12)) % n_buckets;
}

std::uint8_t find(unsigned vpn) {
    for (std::uint8_t i = bucket[hash(vpn)]; i != no_frame; i = frame[i].next)
        if (frame[i].vpn == vpn)
            return i;
    return no_frame;
}

void link(std::uint8_t i) {
    std::uint8_t& head = bucket[hash(frame[i].vpn)];
    frame[i].next = head;
    head = i;
}

void unlink(std::uint8_t i) {
    std::uint8_t* p = &bucket[hash(frame[i].vpn)];
    while (*p != i) p = &frame[*p].next;
    *p = frame[i].next;
}

void tlb_drop(unsigned vpn) {
    detail::TlbEntry& e = tlb[vpn % tlb_size];
    if (e.tag == vpn << 4)
        e.tag = invalid_tag;
}

void tlb_fill(std::uint8_t i) {
    detail::TlbEntry& e = tlb[frame[i].vpn % tlb_size];
    e.tag = frame[i].vpn << 4;
    e.base = frame[i].data;
    e.dirty = frame[i].flags & f_dirty;
}

bool timed_write(Frame& f) {
    std::uint32_t t0 = cycles();
    bool ok = store->write(f.vpn, f.data);
    st.stall_256 += (cycles() - t0) >> 8;
    if (ok) {
        ++st.writebacks;
        st.bytes_out += page_size;
        f.flags &= std::uint8_t(~f_dirty);
        detail::TlbEntry& e = tlb[f.vpn % tlb_size];
        if (e.tag == f.vpn << 4)
            e.dirty = false;
    }
    return ok;
}

// CLOCK: the first unpinned frame whose reference bit is clear, clearing
// bits on the way. Invalid frames are taken at once.
std::uint8_t victim() {
    for (unsigned scanned = 0; scanned < 2 * n_frames + 1; ++scanned) {
        unsigned i = hand;
        hand = hand + 1 == n_frames ? 0 : hand + 1;
        Frame& f = frame[i];
        if (f.pins)
            continue;
        if (!(f.flags & f_valid))
            return std::uint8_t(i);
        if (f.flags & f_ref) {
            // Second chance. Drop the TLB entry too: TLB hits don't set the
            // reference bit, so the next use must take the slow path.
            f.flags &= std::uint8_t(~f_ref);
            tlb_drop(f.vpn);
            continue;
        }
        return std::uint8_t(i);
    }
    return no_frame;  // everything pinned
}

// A frame to load into: the CLOCK victim, written back and unmapped.
std::uint8_t take_frame() {
    std::uint8_t i = victim();
    if (i == no_frame) {
        dead = true;
        return no_frame;
    }
    Frame& f = frame[i];
    if (f.flags & f_valid) {
        ++st.evictions;
        if ((f.flags & f_dirty) && !timed_write(f)) {
            dead = true;
            return no_frame;
        }
        unlink(i);
        tlb_drop(f.vpn);
        f.flags = 0;
    }
    return i;
}

// The background read: its frame is pinned and unmapped until it lands.
std::uint8_t pf_frame = no_frame;
unsigned pf_vpn;

void pf_finish(int r) {
    Frame& f = frame[pf_frame];
    f.pins = 0;
    if (r == 1) {
        st.bytes_in += page_size;
        f.vpn = pf_vpn;
        f.flags = f_valid | f_ref;
        link(pf_frame);
    } else {
        f.flags = 0;
    }
    pf_frame = no_frame;
}

std::uint8_t fault(unsigned vpn) {
    if (pf_frame != no_frame && pf_vpn == vpn) {
        const std::uint8_t pf = pf_frame;
        int r = store->read_poll();
        if (r == 0) {
            ++st.pf_waits;
            std::uint32_t t0 = cycles();
            r = store->read_wait();
            st.stall_256 += (cycles() - t0) >> 8;
        } else {
            ++st.pf_hits;
        }
        pf_finish(r);
        if (r == 1)
            return pf;
    }
    ++st.faults;
    std::uint8_t i = take_frame();
    if (i == no_frame)
        return no_frame;
    Frame& f = frame[i];
    std::uint32_t t0 = cycles();
    bool ok = store->read(vpn, f.data);
    st.stall_256 += (cycles() - t0) >> 8;
    if (!ok) {
        dead = true;
        return no_frame;
    }
    st.bytes_in += page_size;
    f.vpn = vpn;
    f.flags = f_valid | f_ref;
    link(i);
    return i;
}

std::uint8_t resident(unsigned vpn, bool write) {
    ++st.lookups;
    std::uint8_t i = find(vpn);
    if (i == no_frame) {
        if (dead || vpn >= store->pages())
            return no_frame;
        i = fault(vpn);
        if (i == no_frame)
            return no_frame;
    }
    frame[i].flags |= f_ref | (write ? f_dirty : 0);
    tlb_fill(i);
    return i;
}

}  // namespace kernel

using namespace kernel;

unsigned init(Store& s, const Region* regions, unsigned n_regions) {
    store = &s;
    n_frames = 0;
    for (unsigned r = 0; r < n_regions; ++r) {
        std::uint8_t* p = regions[r].base;
        unsigned left = regions[r].size;
        while (left >= slack + page_size && n_frames < max_frames) {
            frame[n_frames] = {p + slack, invalid_vpn, 0, 0, no_frame};
            ++n_frames;
            p += slack + page_size;
            left -= slack + page_size;
        }
    }
    for (std::uint8_t& b : bucket) b = no_frame;
    for (detail::TlbEntry& e : vm_tlb) e = {invalid_tag, nullptr, false};
    hand = 0;
    pf_frame = no_frame;
    st = {};
    dead = n_frames == 0;
    return n_frames;
}

bool prefetch(std::uint32_t va) {
    const unsigned vpn = vpn_of(va);
    if (dead || vpn >= store->pages())
        return true;
    poll();
    if (find(vpn) != no_frame || (pf_frame != no_frame && pf_vpn == vpn))
        return true;  // resident or on its way
    if (pf_frame != no_frame)
        return false;  // busy with another page
    const std::uint8_t i = take_frame();
    if (i == no_frame)
        return false;
    if (!store->read_start(vpn, frame[i].data))
        return true;  // the store cannot: do not ask again for this page
    ++st.prefetches;
    frame[i].pins = 1;
    pf_frame = i;
    pf_vpn = vpn;
    return true;
}

void poll() {
    if (pf_frame == no_frame)
        return;
    const int r = store->read_poll();
    if (r)
        pf_finish(r);
}

std::uint8_t* pin(std::uint32_t va, bool write) {
    std::uint8_t i = resident(vpn_of(va), write);
    if (i == no_frame)
        return scratch + slack + (unsigned(va) & page_mask);
    ++frame[i].pins;
    return frame[i].data + (unsigned(va) & page_mask);
}

void unpin(std::uint32_t va) {
    std::uint8_t i = find(vpn_of(va));
    if (i != no_frame && frame[i].pins)
        --frame[i].pins;
}

bool flush() {
    for (unsigned i = 0; i < n_frames; ++i)
        if ((frame[i].flags & (f_valid | f_dirty)) == (f_valid | f_dirty) &&
            !timed_write(frame[i])) {
            dead = true;
            return false;
        }
    return true;
}

bool failed() {
    return dead;
}
const Stats& stats() {
    return st;
}
unsigned frames() {
    return n_frames;
}

}  // namespace vm

extern "C" {
vm::detail::TlbEntry vm_tlb[vm::tlb_size];

std::uint8_t* vm_translate_slow(std::uint32_t va, bool write) {
    using namespace vm::kernel;
    std::uint8_t i = resident(vm::vpn_of(va), write);
    if (i == no_frame)
        return scratch + vm::slack + (unsigned(va) & vm::page_mask);
    return frame[i].data + (unsigned(va) & vm::page_mask);
}
}
