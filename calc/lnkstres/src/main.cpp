// LNKSTRES: milestone-1 stress test of the USB page link (no VM kernel).
//
// Runs until the host asks it to stop (reply to 'S' with vpn = 1) or the
// user holds [clear]. Against host/pagerd.py --create-test (>= 16 MB):
//   45%  read a random page of the image and check every byte
//   40%  write a page of the window (256 pages at 8 MB) with a new version
//   15%  read a window page back and check it against its version
// Page bytes: testpat::pattern(a) ^ version (version 0 = never written).
// Every 60 s and at the end it sends an 'S' report; the final one carries the
// version table ("versions=<hex>") so host/stress.py can check the saved image.
// The link retransmits through drops, corruption, host restarts and unplugs.
#include <graphx.h>
#include <keypadc.h>
#include <sys/rtc.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "../../vm/link.hpp"
#include "../../vm/proto.hpp"
#include "../../vm/test_pattern.hpp"

namespace lnkstres {

constexpr unsigned window_vpn = 2048, window_pages = 256;
constexpr std::uint32_t report_every = 60;  // seconds

alignas(4) std::uint8_t frame_buf[vm::slack + vm::page_size];
std::uint8_t* const frame = frame_buf + vm::slack;
std::uint8_t version[window_pages];

std::uint32_t ops, reads, writes, bad_pages, failed_ops, bytes_kb;
unsigned first_bad_vpn = 0xFFFFFF, first_bad_off;
std::uint32_t t_start;
char text[1200];

// Seconds from the RTC fields (registers read directly: no OS calls while
// usbdrvce runs). Read until two reads agree, in case a second ticks between.
std::uint32_t now_s() {
    for (;;) {
        const std::uint8_t s = rtc_Seconds, m = rtc_Minutes, h = rtc_Hours;
        const std::uint16_t d = rtc_Days;
        if (s == rtc_Seconds)
            return ((std::uint32_t(d) * 24 + h) * 60 + m) * 60 + s;
    }
}

std::uint32_t rng = 0x2545F491;
std::uint32_t rnd() {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
}

// Expected byte j of 256-byte block b of page vpn: pattern(a) ^ v, where only
// a's low byte varies inside a block, so pattern = j ^ K for the block.
std::uint8_t block_key(unsigned vpn, unsigned b, std::uint8_t v) {
    const std::uint32_t a = (std::uint32_t(vpn) << vm::page_bits) + (b << 8);
    return std::uint8_t(testpat::pattern(a) ^ v);
}

void fill(unsigned vpn, std::uint8_t v) {
    std::uint8_t* p = frame;
    for (unsigned b = 0; b < 16; ++b) {
        const std::uint8_t k = block_key(vpn, b, v);
        for (unsigned j = 0; j < 256; ++j) *p++ = std::uint8_t(j ^ k);
    }
}

bool check(unsigned vpn, std::uint8_t v) {
    const std::uint8_t* p = frame;
    for (unsigned b = 0; b < 16; ++b) {
        const std::uint8_t k = block_key(vpn, b, v);
        for (unsigned j = 0; j < 256; ++j, ++p) {
            if (*p != std::uint8_t(j ^ k)) {
                if (first_bad_vpn == 0xFFFFFF) {
                    first_bad_vpn = vpn;
                    first_bad_off = b * 256 + j;
                }
                return false;
            }
        }
    }
    return true;
}

std::uint8_t expected_version(unsigned vpn) {
    return vpn >= window_vpn && vpn < window_vpn + window_pages ? version[vpn - window_vpn] : 0;
}

link::UsbStore* store;

void do_read(unsigned vpn) {
    if (!store->read(vpn, frame)) {
        ++failed_ops;
        return;
    }
    ++reads;
    bytes_kb += 4;
    if (!check(vpn, expected_version(vpn)))
        ++bad_pages;
}

void do_write(unsigned i) {
    std::uint8_t v = std::uint8_t(version[i] == 255 ? 1 : version[i] + 1);
    fill(window_vpn + i, v);
    if (!store->write(window_vpn + i, frame)) {
        // Unknown whether the host stored it: a later read of this page
        // would be ambiguous, so stop treating either version as wrong.
        ++failed_ops;
        return;
    }
    version[i] = v;
    ++writes;
    bytes_kb += 4;
}

unsigned report_len(bool final) {
    const link::Stats& l = link::stats();
    const std::uint32_t secs = now_s() - t_start;
    int n = std::snprintf(text, sizeof text,
                          "t=%lu ops=%lu reads=%lu writes=%lu kb=%lu bad_pages=%lu failed_ops=%lu "
                          "first_bad=%u:%u requests=%lu retx=%lu crcerr=%lu hostcrc=%lu stale=%lu "
                          "reconn=%lu\n",
                          (unsigned long)secs, (unsigned long)ops, (unsigned long)reads,
                          (unsigned long)writes, (unsigned long)bytes_kb, (unsigned long)bad_pages,
                          (unsigned long)failed_ops, first_bad_vpn, first_bad_off,
                          (unsigned long)l.requests, (unsigned long)l.retransmits,
                          (unsigned long)l.crc_errors, (unsigned long)l.host_crc_errors,
                          (unsigned long)l.stale_replies, (unsigned long)l.reconnects);
    if (final && n > 0 && unsigned(n) + 2 * window_pages + 32 < sizeof text) {
        n += std::sprintf(text + n, "window_vpn=%u versions=", window_vpn);
        for (unsigned i = 0; i < window_pages; ++i) n += std::sprintf(text + n, "%02X", version[i]);
        text[n++] = '\n';
    }
    return n > 0 ? unsigned(n) : 0;
}

void draw_status(const char* s) {
    gfx_SetColor(255);
    gfx_FillRectangle(0, 228, 320, 12);
    gfx_PrintStringXY(s, 2, 230);
}

void draw_counts() {
    const link::Stats& l = link::stats();
    const std::uint32_t secs = now_s() - t_start;
    char line[48];
    gfx_SetColor(255);
    gfx_FillRectangle(0, 20, 320, 100);
    std::snprintf(line, sizeof line, "time %lu:%02lu:%02lu", (unsigned long)(secs / 3600),
                  (unsigned long)(secs / 60 % 60), (unsigned long)(secs % 60));
    gfx_PrintStringXY(line, 2, 20);
    std::snprintf(line, sizeof line, "ops %lu  r %lu  w %lu", (unsigned long)ops, (unsigned long)reads,
                  (unsigned long)writes);
    gfx_PrintStringXY(line, 2, 32);
    std::snprintf(line, sizeof line, "moved %lu MB  %lu KB/s", (unsigned long)(bytes_kb >> 10),
                  (unsigned long)(secs ? bytes_kb / secs : 0));
    gfx_PrintStringXY(line, 2, 44);
    std::snprintf(line, sizeof line, "BAD PAGES %lu  failed ops %lu", (unsigned long)bad_pages,
                  (unsigned long)failed_ops);
    gfx_PrintStringXY(line, 2, 56);
    std::snprintf(line, sizeof line, "retx %lu  crc %lu  hostcrc %lu", (unsigned long)l.retransmits,
                  (unsigned long)l.crc_errors, (unsigned long)l.host_crc_errors);
    gfx_PrintStringXY(line, 2, 68);
    std::snprintf(line, sizeof line, "stale %lu  reconnects %lu", (unsigned long)l.stale_replies,
                  (unsigned long)l.reconnects);
    gfx_PrintStringXY(line, 2, 80);
}

// Returns true when the host asked us to stop.
bool report(bool final) {
    const unsigned n = report_len(final);
    return link::send_text(proto::stats, text, n) && link::last_reply_vpn() == 1;
}

void run(unsigned pages) {
    static link::UsbStore s(pages);
    store = &s;
    t_start = now_s();
    std::uint32_t next_report = t_start + report_every, last_draw = 0;
    rng ^= t_start;
    for (;;) {
        const unsigned r = unsigned(rnd() % 100);
        if (r < 45)
            do_read(unsigned(rnd() % pages));
        else if (r < 85)
            do_write(unsigned(rnd() % window_pages));
        else
            do_read(window_vpn + unsigned(rnd() % window_pages));
        ++ops;
        if (link::cancelled())
            break;
        const std::uint32_t now = now_s();
        if (now != last_draw) {
            last_draw = now;
            draw_counts();
            kb_Scan();
            if (kb_IsDown(kb_KeyClear))
                break;
        }
        if (now >= next_report) {
            next_report = now + report_every;
            if (report(false))
                break;
        }
    }
}

}  // namespace lnkstres

int main() {
    using namespace lnkstres;
    gfx_Begin();
    gfx_FillScreen(255);
    gfx_SetMonospaceFont(8);
    gfx_PrintStringXY("LNKSTRES: USB link stress (M1)", 2, 2);
    link::set_verify_reads(true);  // a link test: check every payload
    if (!link::start(draw_status)) {
        draw_status("usb_Init failed");
    } else {
        draw_status("waiting for host (host/stress.py)");
        const unsigned pages = link::hello();
        if (pages >= window_vpn + window_pages) {
            draw_status("running  [clear] stops");
            run(pages);
            draw_counts();
            draw_status("sending final report");
            report(true);
            link::send_text(proto::bye, "", 0);
        } else if (pages) {
            draw_status("image too small (need >= 9 MB)");
        }
    }
    link::stop();
    draw_counts();
    draw_status(bad_pages ? "DONE: BAD PAGES  [clear] exits" : "DONE: no bad pages  [clear] exits");
    // auto-exit after 30 s so a remote run never leaves the calculator stuck
    const std::uint32_t until = now_s() + 30;
    do kb_Scan();
    while (!kb_IsDown(kb_KeyClear) && now_s() < until);
    gfx_End();
    return 0;
}
