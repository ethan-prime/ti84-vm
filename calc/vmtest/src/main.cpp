// VMTEST: milestone-2 test of the VM kernel against a known image.
//
// The image (host/pagerd.py --create-test) holds testpat::pattern(a) at every
// address a. Phases, all through vm::vptr<uint8_t>:
//   1 seq    read 1 MB sequentially (every 64th byte), check the pattern
//   2 rand   random reads over the whole image, check the pattern
//   3 write  random 64-byte cells in a window W get testpat::written(a);
//            a bitmap records which cells were written
//   4 check  random reads in W: written cells must hold written(), others
//            pattern(); this reads back pages that were evicted dirty
//   5 flush  write back every dirty page
// Results go to the screen, to the host as an 'S' message, and to the AppVar
// VMTEST. host/vmverify.py then checks the image pagerd saved.
//
// Build: make (USB link, real calculator) or make SIM=1 (VMTSIM: SimStore
// for CEmu, small window and few frames so evictions still happen).
#include <fileioc.h>
#include <graphx.h>
#include <keypadc.h>
#include <ti/vars.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>

#include "../../vm/proto.hpp"
#include "../../vm/test_pattern.hpp"
#include "../../vm/vm.hpp"
#ifdef VM_SIM
#include "../../vm/sim_store.hpp"
#else
#include "../../vm/link.hpp"
#endif

namespace vmtest {

#ifdef VM_SIM
constexpr std::uint32_t window_base = 8ul << 20;              // W starts at 8 MB
constexpr unsigned window_pages = sim::SimStore::pool_pages;  // SimStore keeps them
constexpr unsigned max_frames_used = 4;                       // force evictions
constexpr unsigned n_rand = 200, n_write = 150, n_check = 300;
#else
constexpr std::uint32_t window_base = 8ul << 20;
constexpr unsigned window_pages = 128;  // 512 KB: far more than the frames
constexpr unsigned n_rand = 1000, n_write = 1500, n_check = 1500;
#endif
constexpr unsigned cell = 64;
constexpr unsigned n_cells = window_pages * (vm::page_size / cell);
constexpr std::uint32_t seq_bytes = 1ul << 20;

std::uint8_t written_cell[n_cells / 8];
unsigned cells_written, errors;
volatile unsigned sink;
std::uint32_t first_bad_va = 0xFFFFFFFF;
char text[2048];
unsigned text_len;

void say(const char* fmt, auto... args) {
    int k = std::snprintf(text + text_len, sizeof text - text_len, fmt, args...);
    if (k > 0)
        text_len += unsigned(k);
    if (text_len >= sizeof text)
        text_len = sizeof text - 1;
}

int line_y = 2;
void draw(const char* s) {
    gfx_PrintStringXY(s, 2, line_y);
    line_y += 10;
    if (line_y > 220) {
        line_y = 2;
        gfx_FillScreen(255);
    }
}
void status(const char* s) {
    gfx_SetColor(255);
    gfx_FillRectangle(0, 228, 320, 12);
    gfx_PrintStringXY(s, 2, 230);
}

std::uint32_t rng = 0x12345678;
std::uint32_t rnd() {  // xorshift32
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

void check(std::uint32_t va, std::uint8_t got, std::uint8_t want) {
    if (got != want) {
        ++errors;
        if (va < first_bad_va)
            first_bad_va = va;
    }
}

bool is_written(unsigned c) {
    return written_cell[c >> 3] & (1 << (c & 7));
}

struct Phase {
    const char* name;
    std::uint32_t cycles;
    vm::Stats before;
};

void report(const Phase& p) {
    const vm::Stats& s = vm::stats();
    char line[64];
    unsigned ms = unsigned(p.cycles / 48000);
    unsigned stall = unsigned((s.stall_256 - p.before.stall_256) * 256 / 48000);
    std::snprintf(line, sizeof line, "%-5s %6u ms st %6u f %4lu w %4lu", p.name, ms, stall,
                  (unsigned long)(s.faults - p.before.faults), (unsigned long)(s.writebacks - p.before.writebacks));
    draw(line);
    say("%s\n", line);
}

template <class F>
void phase(const char* name, F body) {
    Phase p{name, 0, vm::stats()};
    status(name);
    std::uint32_t t0 = vm::cycles();
    body();
    p.cycles = vm::cycles() - t0;
    report(p);
}

void run(unsigned image_pages) {
    const std::uint32_t image_bytes = std::uint32_t(image_pages) << vm::page_bits;

    // link CRC cost: CRC-16 of one 4 KB page, 8 times
    phase("crc8", [] {
        static std::uint8_t buf[vm::page_size];
        unsigned sum = 0;
        for (unsigned i = 0; i < 8; ++i) sum += proto::crc16(buf, vm::page_size);
        sink = sum;
    });
    // CRC self-check: the standard check value for "123456789" is 0x29B1
    {
        static const char check[] = "123456789";
        if (proto::crc16(reinterpret_cast<const std::uint8_t*>(check), 9) != 0x29B1) ++errors;
    }
    // the same through a non-constant length and a VRAM frame (the real path)
    phase("crcv8", [] {
        static volatile unsigned len = vm::page_size;
        unsigned sum = 0;
        for (unsigned i = 0; i < 8; ++i) sum += proto::crc16(reinterpret_cast<std::uint8_t*>(0xD52C10), len);
        sink = sum;
    });
    // TLB-hit cost: 16K loads from one resident page (includes the loop)
    phase("hit", [] {
        unsigned sum = 0;
        for (unsigned i = 0; i < 16384; ++i) sum += vm::vptr<std::uint8_t>(std::uint32_t(i & 4095)).load();
        sink = sum;
    });
    phase("seq", [] {
        for (std::uint32_t va = 0; va < seq_bytes && !vm::failed(); va += cell)
            check(va, vm::vptr<std::uint8_t>(va).load(), testpat::pattern(va));
    });
    phase("rand", [&] {
        for (unsigned i = 0; i < n_rand && !vm::failed(); ++i) {
            std::uint32_t va = rnd() % image_bytes;
            check(va, vm::vptr<std::uint8_t>(va).load(), testpat::pattern(va));
        }
    });
    phase("write", [] {
        for (unsigned i = 0; i < n_write && !vm::failed(); ++i) {
            unsigned c = unsigned(rnd() % n_cells);
            std::uint32_t va = window_base + std::uint32_t(c) * cell;
            vm::vptr<std::uint8_t> p(va);
            for (unsigned k = 0; k < cell; ++k, ++p) p.store(testpat::written(va + k));
            if (!is_written(c)) {
                written_cell[c >> 3] |= std::uint8_t(1 << (c & 7));
                ++cells_written;
            }
        }
    });
    phase("check", [] {
        for (unsigned i = 0; i < n_check && !vm::failed(); ++i) {
            std::uint32_t off = rnd() % (std::uint32_t(window_pages) << vm::page_bits);
            std::uint32_t va = window_base + off;
            unsigned c = unsigned(off / cell);
            std::uint8_t want = is_written(c) ? testpat::written(va) : testpat::pattern(va);
            check(va, vm::vptr<std::uint8_t>(va).load(), want);
        }
    });
    phase("flush", [] { vm::flush(); });
}

void summary() {
    const vm::Stats& s = vm::stats();
    char line[64];
    std::snprintf(line, sizeof line, "frames %u  faults %lu  evict %lu  wb %lu", vm::frames(),
                  (unsigned long)s.faults, (unsigned long)s.evictions, (unsigned long)s.writebacks);
    draw(line);
    say("%s\n", line);
    std::snprintf(line, sizeof line, "in %lu KB out %lu KB stall %lu ms",
                  (unsigned long)(s.bytes_in >> 10), (unsigned long)(s.bytes_out >> 10),
                  (unsigned long)(s.stall_256 * 256 / 48000));
    draw(line);
    say("%s\n", line);
    std::snprintf(line, sizeof line, "cells written %u  errors %u %s", cells_written, errors,
                  vm::failed() ? "FAILED" : (errors ? "BAD" : "OK"));
    draw(line);
    say("%s\n", line);
    if (errors) {
        std::snprintf(line, sizeof line, "first bad va %08lX", (unsigned long)first_bad_va);
        draw(line);
        say("%s\n", line);
    }
#ifndef VM_SIM
    {
        const link::Stats& l = link::stats();
        unsigned long n = l.requests ? l.requests : 1;
        std::snprintf(line, sizeof line, "req %lu: send %lu rep %lu crc %lu us", (unsigned long)l.requests,
                      (unsigned long)(l.t_send * 16 / 3 / n), (unsigned long)(l.t_reply * 16 / 3 / n),
                      (unsigned long)(l.t_check * 16 / 3 / n));
        draw(line);
        say("%s\n", line);
        std::snprintf(line, sizeof line, "retx %lu crcerr %lu stale %lu reconn %lu", (unsigned long)l.retransmits,
                      (unsigned long)l.crc_errors, (unsigned long)l.stale_replies, (unsigned long)l.reconnects);
        draw(line);
        say("%s\n", line);
    }
#endif
    say("window_base=%lu window_pages=%u cell=%u cells_written=%u errors=%u\n",
        (unsigned long)window_base, window_pages, cell, cells_written, errors);
}

}  // namespace vmtest

int main() {
    using namespace vmtest;

    // Frames: free user RAM (asked before usb_Init: os_* calls are OS
    // routines) and the half of VRAM that graphx's 8bpp screen doesn't use.
    void* free_ptr = nullptr;
    std::size_t free_size = os_MemChk(&free_ptr);
    if (free_size > 1024)
        free_size -= 512;  // margin
    else
        free_size = 0;
#ifdef VM_SIM
    // few frames so the workload still evicts (SimStore keeps writes in RAM)
    vm::Region regions[2] = {
        {reinterpret_cast<std::uint8_t*>(0xD52C00), max_frames_used * (vm::slack + vm::page_size)},
        {nullptr, 0},
    };
#else
    vm::Region regions[2] = {
        {reinterpret_cast<std::uint8_t*>(0xD52C00), 76800},
        {static_cast<std::uint8_t*>(free_ptr), unsigned(free_size)},
    };
#endif

    gfx_Begin();

    gfx_FillScreen(255);
    gfx_SetMonospaceFont(8);
#ifdef VM_SIM
    draw("VMTSIM: vm kernel on SimStore");
    sim::start_clock();
    static sim::SimStore store(4096);
    unsigned pages = store.pages();
#else
    draw("VMTEST: vm kernel over USB");
    unsigned pages = 0;
    link::set_verify_reads(true);  // a link test: check every payload
    if (!link::start(status)) {
        draw("usb_Init failed");
    } else {
        status("waiting for host (host/pagerd.py)");
        pages = link::hello();
    }
    static link::UsbStore store(pages);
#endif
    if (pages) {
        vm::init(store, regions, 2);
        char line[48];
        std::snprintf(line, sizeof line, "image %u pages, %u frames", pages, vm::frames());
        draw(line);
        say("%s\n", line);
        run(pages);
        summary();
#ifndef VM_SIM
        link::send_text(proto::stats, text, text_len);
        link::send_text(proto::bye, "", 0);
#endif
    }
#ifndef VM_SIM
    link::stop();
#endif
    // results also to an AppVar (fileioc is an OS client: after usb_Cleanup)
    if (std::uint8_t h = ti_Open("VMTEST", "w")) {
        ti_Write(text, 1, text_len, h);
        ti_Close(h);
    }
    status("[clear] exits (auto-exit in 30 s)");
    const clock_t until = clock() + 30 * CLOCKS_PER_SEC;
    while (clock() < until) {
        kb_Scan();
        if (kb_IsDown(kb_KeyClear))
            break;
    }
    gfx_End();
    return 0;
}
