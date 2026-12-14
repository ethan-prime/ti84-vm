// GPT2: integer GPT-2 (calc/infer) on the calculator, every tensor and the
// KV cache reached through the VM, paged from host/pagerd.py over USB.
//
// Milestone-4 parity mode: runs the image's test.prompt, then greedy tokens,
// and sends one 'S' line per step: "step P tok T next N hash H sec S".
#include <graphx.h>
#include <sys/power.h>
#include <keypadc.h>
#include <sys/rtc.h>
#include <ti/vars.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "../../infer/bpe.hpp"
#include "../../infer/gpt2.hpp"
#include "../../vm/link.hpp"
#include "../../vm/proto.hpp"
#include "../../vm/vm.hpp"

namespace gptapp {

struct VmMem final : infer::Mem {
    void read(std::uint32_t va, void* dst, std::uint32_t n) override {
        auto* d = static_cast<std::uint8_t*>(dst);
        while (n) {
            std::uint32_t k = vm::page_size - (va & vm::page_mask);
            if (k > n)
                k = n;
            std::memcpy(d, vm::translate(va, false), k);
            d += k, va += k, n -= k;
        }
    }
    void write(std::uint32_t va, const void* src, std::uint32_t n) override {
        auto* s = static_cast<const std::uint8_t*>(src);
        while (n) {
            std::uint32_t k = vm::page_size - (va & vm::page_mask);
            if (k > n)
                k = n;
            std::memcpy(vm::translate(va, true), s, k);
            s += k, va += k, n -= k;
        }
    }
    const std::uint8_t* chunk(std::uint32_t va, std::uint32_t) override { return vm::translate(va, false); }
    // Called once per row: ask the VM only until the page is resident or on
    // its way.
    void prefetch(std::uint32_t va) override {
        const unsigned vpn = unsigned(va >> vm::page_bits);
        if (prefetch_on && vpn != asked && vm::prefetch(va))
            asked = vpn;
    }
    void poll() override { vm::poll(); }
    bool prefetch_on = true;
    unsigned asked = vm::invalid_vpn;
};

std::uint32_t now_s() {  // RTC registers directly: no OS calls while usbdrvce runs
    for (;;) {
        const std::uint8_t s = rtc_Seconds, m = rtc_Minutes, h = rtc_Hours;
        const std::uint16_t d = rtc_Days;
        if (s == rtc_Seconds)
            return ((std::uint32_t(d) * 24 + h) * 60 + m) * 60 + s;
    }
}

// Monospace 8 px font: 39 characters fit in 320 px from x = 2.
constexpr unsigned cols = 39;

int line_y = 14;
// Persistent lines; long ones wrap onto the next row.
void line(const char* s) {
    do {
        if (line_y > 44) {  // info rows 14..44; the text panel is below
            gfx_SetColor(255);
            gfx_FillRectangle(0, 14, 320, 40);
            line_y = 14;
        }
        char row[cols + 1];
        std::strncpy(row, s, cols);
        row[cols] = 0;
        gfx_SetColor(255);
        gfx_FillRectangle(0, line_y, 320, 10);
        gfx_PrintStringXY(row, 2, line_y);
        line_y += 10;
        const std::size_t n = std::strlen(s);
        s += n < cols ? n : cols;
    } while (*s && *s != '\n');
}
// The status row at the bottom: cleared, then at most one row of text.
void status(const char* s) {
    char row[cols + 1];
    std::strncpy(row, s, cols);
    row[cols] = 0;
    gfx_SetColor(255);
    gfx_FillRectangle(0, 228, 320, 12);
    gfx_PrintStringXY(row, 2, 230);
}

// The generated text: a word-wrapped panel of rows, prompt in black and
// generated tokens in blue; it scrolls when full and stays on screen at the end.
namespace view {
constexpr int top = 56, nrows = 16;
constexpr std::uint8_t black = 0x00, blue = 0x10;
char txt[nrows][cols + 1];
std::uint8_t color[nrows][cols];
unsigned row = 0, cx = 0;

void draw_row(unsigned r) {
    gfx_SetColor(255);
    gfx_FillRectangle(0, top + 10 * int(r), 320, 10);
    gfx_SetTextXY(2, top + 10 * int(r));
    for (unsigned i = 0; txt[r][i]; ++i) {
        gfx_SetTextFGColor(color[r][i]);
        gfx_PrintChar(txt[r][i]);
    }
    gfx_SetTextFGColor(black);
}
void newline() {
    if (row + 1 < nrows) {
        ++row;
    } else {
        std::memmove(txt[0], txt[1], sizeof txt - sizeof txt[0]);
        std::memmove(color[0], color[1], sizeof color - sizeof color[0]);
        for (unsigned r = 0; r + 1 < nrows; ++r) draw_row(r);
    }
    cx = 0;
    txt[row][0] = 0;
    draw_row(row);
}
void put(char c, std::uint8_t fg) {
    if (c == '\n') {
        newline();
        return;
    }
    if (cx == cols) {
        if (c == ' ') {  // the wrap takes the place of the space
            newline();
            return;
        }
        // move the unfinished word to the next row
        unsigned sp = cols;
        while (sp > 0 && txt[row][sp - 1] != ' ') --sp;
        char word[cols + 1];
        std::uint8_t wc[cols];
        unsigned n = 0;
        if (sp > 0) {
            n = cols - sp;
            std::memcpy(word, txt[row] + sp, n);
            std::memcpy(wc, color[row] + sp, n);
            txt[row][sp] = 0;
            draw_row(row);
        }
        newline();
        std::memcpy(txt[row], word, n);
        std::memcpy(color[row], wc, n);
        txt[row][n] = 0;
        cx = n;
        draw_row(row);
    }
    txt[row][cx] = c;
    color[row][cx] = fg;
    gfx_SetTextFGColor(fg);
    gfx_SetTextXY(2 + 8 * int(cx), top + 10 * int(row));
    gfx_PrintChar(c);
    gfx_SetTextFGColor(black);
    ++cx;
    txt[row][cx] = 0;
}

// UTF-8 bytes in, characters the font has out. A character may be split
// across tokens, so the decoder keeps its state between calls.
unsigned cp = 0, need = 0;
void put_codepoint(unsigned c, std::uint8_t fg) {
    if (c == '\n' || (c >= 32 && c < 127))
        put(char(c), fg);
    else if (c == '\t' || c == 0xA0)
        put(' ', fg);
    else if (c == 0x2018 || c == 0x2019)
        put('\'', fg);
    else if (c == 0x201C || c == 0x201D)
        put('"', fg);
    else if (c == 0x2013 || c == 0x2014)
        put('-', fg);
    else if (c == 0x2026)
        for (int i = 0; i < 3; ++i) put('.', fg);
    else if (c >= 0x80)
        put('?', fg);
}
void put_bytes(const std::uint8_t* b, unsigned n, std::uint8_t fg) {
    for (unsigned i = 0; i < n; ++i) {
        const unsigned v = b[i];
        if (v < 0x80) {
            need = 0;
            put_codepoint(v, fg);
        } else if ((v & 0xC0) == 0x80) {
            if (need) {
                cp = (cp << 6) | (v & 0x3F);
                if (--need == 0)
                    put_codepoint(cp, fg);
            }
        } else if ((v & 0xE0) == 0xC0) {
            cp = v & 0x1F, need = 1;
        } else if ((v & 0xF0) == 0xE0) {
            cp = v & 0x0F, need = 2;
        } else {
            cp = v & 0x07, need = 3;
        }
    }
}
}  // namespace view

VmMem mem;
infer::Tensor tok_off, tok_bytes;
bool have_text = false;
bool test_exit = false;

// Detokenize one token through the VM and add it to the panel.
void show_token(std::uint32_t t, std::uint8_t fg) {
    if (!have_text)
        return;
    std::uint32_t o[2];
    mem.read(tok_off.va + 4 * t, o, 8);
    std::uint8_t b[64];
    std::uint32_t n = o[1] - o[0];
    if (n > sizeof b)
        n = sizeof b;
    mem.read(tok_bytes.va + o[0], b, n);
    view::put_bytes(b, unsigned(n), fg);
}
infer::Model model;
std::uint16_t prompt[2 + 128];
char text[160];
char layout[96];  // memory layout, sent with the first report

void report(const char* s) {
    link::send_text(proto::stats, s, unsigned(std::strlen(s)));
}

bool clear_held() {
    kb_Scan();
    return kb_IsDown(kb_KeyClear);
}

void run() {
    if (!infer::load(mem, model)) {
        line("ERROR: not a TI84GPT2 image");
        report("error: bad image\n");
        return;
    }
    std::snprintf(text, sizeof text, "model L%lu d%lu ff%lu vocab %lu kv %lu w%lu g%lu a%lu",
                  (unsigned long)model.n_layer, (unsigned long)model.d, (unsigned long)model.d_ff,
                  (unsigned long)model.vocab, (unsigned long)model.kv_ctx, (unsigned long)model.wbits,
                  (unsigned long)model.wgroup, (unsigned long)model.agroup);
    line(text);
    std::strcat(text, "\n");
    report(text);
    report(layout);
    const std::uint32_t run_t0 = now_s();
    std::uint32_t limit_s = 0;  // 0: no time limit
    unsigned n_prompt, n_gen;
    infer::Tensor tp;
    if (infer::find_tensor(mem, "prompt.text", tp)) {
        // A text prompt: tokenized here, with the BPE tables in the image.
        static std::uint8_t ptext[256];
        const unsigned tn = tp.bytes < sizeof ptext ? unsigned(tp.bytes) : unsigned(sizeof ptext);
        mem.read(tp.va, ptext, tn);
        infer::Bpe bpe;
        if (!infer::bpe_load(mem, bpe)) {
            line("ERROR: no BPE tables in the image");
            report("error: no bpe tables\n");
            return;
        }
        status("tokenizing the prompt");
        static std::uint32_t ids[128];
        const std::uint32_t tk0 = now_s();
        n_prompt = infer::bpe_encode(mem, bpe, ptext, tn, ids, 128);
        for (unsigned k = 0; k < n_prompt; ++k) prompt[2 + k] = std::uint16_t(ids[k]);
        std::uint32_t lim[2] = {0, 0};
        infer::Tensor tl;
        if (infer::find_tensor(mem, "run.limit", tl))
            mem.read(tl.va, lim, 8);
        n_gen = lim[0] ? unsigned(lim[0]) : 16;
        limit_s = lim[1];
        int len = std::snprintf(text, sizeof text, "prompt ids");
        for (unsigned k = 0; k < n_prompt && len < int(sizeof text) - 8; ++k)
            len += std::snprintf(text + len, sizeof text - len, " %u", unsigned(prompt[2 + k]));
        std::snprintf(text + len, sizeof text - len, " sec %lu\n", (unsigned long)(now_s() - tk0));
        report(text);
        std::snprintf(text, sizeof text, "prompt: %u tokens (BPE here), up to %u new, limit %lu s", n_prompt, n_gen,
                      (unsigned long)limit_s);
        line(text);
    } else if (infer::find_tensor(mem, "test.prompt", tp)) {
        mem.read(tp.va, prompt, tp.bytes < sizeof prompt ? tp.bytes : sizeof prompt);
        n_prompt = prompt[0], n_gen = prompt[1];
    } else {
        line("ERROR: no prompt in the image");
        report("error: no prompt\n");
        return;
    }
    if (n_prompt == 0) {
        line("ERROR: empty prompt");
        return;
    }
    have_text = infer::find_tensor(mem, "tok.off", tok_off) && infer::find_tensor(mem, "tok.bytes", tok_bytes);
    if (!have_text)
        line("(no token text in the image)");
    for (unsigned k = 0; k < n_prompt; ++k) show_token(prompt[2 + k], view::black);
    std::uint32_t last_dt = 0;
    // The prompt, max_tokens() at a time: one pass over the weights per batch,
    // and the head only after the last prompt token.
    infer::StepResult r{0, 0};
    unsigned pos = 0;
    const unsigned bt = infer::max_tokens();
    while (pos < n_prompt) {
        unsigned k = n_prompt - pos < bt ? n_prompt - pos : bt;
        if (pos + k > model.kv_ctx)
            k = model.kv_ctx - pos;
        if (k == 0)
            break;
        std::uint32_t toks[infer::max_batch];
        for (unsigned t = 0; t < k; ++t) toks[t] = prompt[2 + pos + t];
        std::snprintf(text, sizeof text, "prompt %u-%u/%u  %lus/tok  faults %lu", pos + 1, pos + k, n_prompt,
                      (unsigned long)last_dt, (unsigned long)vm::stats().faults);
        status(text);
        const bool last = pos + k == n_prompt;
        const std::uint32_t t0 = now_s();
        infer::forward(mem, model, toks, k, pos, last ? 1 : 0, &r);
        const std::uint32_t dt = now_s() - t0;
        if (vm::failed()) {
            line("ERROR: VM store failed");
            return;
        }
        std::snprintf(text, sizeof text, "batch pos %u-%u sec %lu\n", pos, pos + k - 1, (unsigned long)dt);
        report(text);
        last_dt = dt / k;
        pos += k;
        if (last) {
            std::snprintf(text, sizeof text, "step %u tok %lu next %lu hash %08lX sec %lu\n", pos - 1,
                          (unsigned long)toks[k - 1], (unsigned long)r.argmax, (unsigned long)r.hash,
                          (unsigned long)dt);
            report(text);
            show_token(r.argmax, view::blue);  // the first new token
        }
        if (clear_held() || link::cancelled())
            return;
    }
    // Generation. Each pass runs the newest token plus up to max_tokens()-1
    // drafted ones (infer::draft: what followed the last time the recent
    // tokens appeared); the head runs for all of them, and drafts are kept
    // while they equal the model's own choice. Greedy decoding: the text is
    // the same as one token per pass, only reached in fewer passes.
    static std::uint32_t hist[256 + infer::max_batch];
    unsigned nh = 0;
    for (unsigned k = 0; k < n_prompt; ++k) hist[nh++] = prompt[2 + k];
    std::uint32_t tok = r.argmax;
    hist[nh++] = tok;
    unsigned made = 1, passes = 0;  // tokens generated (the first came with the prompt)
    const std::uint32_t gen_t0 = now_s();
    std::uint32_t pass_dt = last_dt * bt;
    while (made < n_gen + 1 && pos < model.kv_ctx) {
        // With a time limit, start a pass only if it should end in time.
        if (limit_s && now_s() - run_t0 + pass_dt > limit_s) {
            report("time limit reached\n");
            break;
        }
        const std::uint32_t el = now_s() - run_t0;
        std::snprintf(text, sizeof text, "token %u  %lus/tok  %lu:%02lu:%02lu  faults %lu", made + 1,
                      (unsigned long)(passes ? (now_s() - gen_t0) / (made - 1) : 0), (unsigned long)(el / 3600),
                      (unsigned long)(el / 60 % 60), (unsigned long)(el % 60), (unsigned long)vm::stats().faults);
        status(text);
        std::uint32_t toks[infer::max_batch];
        toks[0] = tok;
        unsigned room = bt - 1;
        if (pos + 1 + room > model.kv_ctx)
            room = model.kv_ctx - pos - 1;
        if (room > n_gen - made)  // a pass makes 1 + kept tokens; n_gen + 1 in all
            room = n_gen - made;
        const unsigned nd = infer::draft(hist, nh, toks + 1, room);
        infer::StepResult res[infer::max_batch];
        const std::uint32_t t0 = now_s();
        infer::forward(mem, model, toks, 1 + nd, pos, 1 + nd, res);
        pass_dt = now_s() - t0;
        ++passes;
        if (vm::failed()) {
            line("ERROR: VM store failed");
            return;
        }
        unsigned acc = 0;
        while (acc < nd && toks[1 + acc] == res[acc].argmax) ++acc;
        std::snprintf(text, sizeof text, "pass %u pos %u drafted %u kept %u sec %lu\n", passes, pos, nd, acc,
                      (unsigned long)pass_dt);
        report(text);
        for (unsigned i = 0; i <= acc; ++i) {
            std::snprintf(text, sizeof text, "step %u tok %lu next %lu hash %08lX sec %lu\n", pos + i,
                          (unsigned long)toks[i], (unsigned long)res[i].argmax, (unsigned long)res[i].hash,
                          (unsigned long)pass_dt);
            report(text);
            show_token(res[i].argmax, view::blue);  // a new token: the text grows
            hist[nh++] = res[i].argmax;
            ++made;
        }
        pos += acc + 1;
        tok = res[acc].argmax;
        last_dt = (now_s() - gen_t0) / (made - 1);
        if (clear_held() || link::cancelled())
            break;
    }
    std::snprintf(text, sizeof text, "generated %u tokens in %u passes, %lu s\n", made, passes,
                  (unsigned long)(now_s() - run_t0));
    report(text);
    const vm::Stats& s = vm::stats();
    const link::Stats& ls = link::stats();
    std::snprintf(text, sizeof text, "link requests %lu retx %lu crcerr %lu stale %lu reconn %lu usb_restarts %lu\n",
                  (unsigned long)ls.requests, (unsigned long)ls.retransmits, (unsigned long)ls.crc_errors,
                  (unsigned long)ls.stale_replies, (unsigned long)ls.reconnects, (unsigned long)ls.usb_restarts);
    report(text);
    std::snprintf(text, sizeof text,
                  "link diag schedfail tx %lu rx %lu err %X badstat tx %lu/%u rx %lu/%u gaveup %lu "
                  "stuck op %c vpn %u rx %06X cap %u\n",
                  (unsigned long)ls.sched_fail_tx, (unsigned long)ls.sched_fail_rx, ls.last_sched_err,
                  (unsigned long)ls.tx_bad_status, ls.last_tx_status, (unsigned long)ls.rx_bad_status,
                  ls.last_rx_status, (unsigned long)ls.gave_up, ls.stuck_op ? char(ls.stuck_op) : '-',
                  ls.stuck_vpn, ls.stuck_rx, ls.stuck_cap);
    report(text);
    std::snprintf(text, sizeof text, "vm frames %u faults %lu wb %lu in %lu KB out %lu KB stall %lu s\n",
                  vm::frames(), (unsigned long)s.faults, (unsigned long)s.writebacks,
                  (unsigned long)(s.bytes_in >> 10), (unsigned long)(s.bytes_out >> 10),
                  (unsigned long)(s.stall_256 / 187500));
    report(text);
    std::snprintf(text, sizeof text,
                  "vm prefetch %lu hits %lu waits %lu; start: drain %lu s, send %lu s; "
                  "link send %lu s reply %lu s check %lu s\n",
                  (unsigned long)s.prefetches, (unsigned long)s.pf_hits, (unsigned long)s.pf_waits,
                  (unsigned long)(ls.t_start_drain / 187500), (unsigned long)(ls.t_start_send / 187500),
                  (unsigned long)(ls.t_send / 187500), (unsigned long)(ls.t_reply / 187500),
                  (unsigned long)(ls.t_check / 187500));
    report(text);
    std::snprintf(text, sizeof text, "done: %lus/tok  faults %lu", (unsigned long)last_dt,
                  (unsigned long)s.faults);
    status(text);
}

}  // namespace gptapp

int main() {
    using namespace gptapp;
    // Free user RAM: the inference workspace first, the rest becomes frames.
    void* free_ptr = nullptr;
    std::size_t free_size = os_MemChk(&free_ptr);
    free_size = free_size > 1024 ? free_size - 512 : 0;
    // The inference workspace goes in free RAM if that leaves room for
    // frames, else in the spare VRAM half (graphx's 8bpp screen uses the
    // first half). Whatever is left of both becomes VM frames.
    std::uint8_t* p = static_cast<std::uint8_t*>(free_ptr);
    std::uint8_t* vram = reinterpret_cast<std::uint8_t*>(0xD52C00);
    unsigned vram_size = 76800;
    // The inference workspace for the largest prompt batch that still leaves
    // min_frames VM frames; the buffers go wherever they fit (largest first),
    // and whatever is left of both regions becomes VM frames.
    constexpr unsigned min_frames = 5, frame_bytes = vm::slack + vm::page_size;
    const infer::Span all[2] = {{vram, vram_size}, {p, std::uint32_t(free_size)}};
    infer::Span left[2];
    unsigned bt = infer::max_batch;
    for (; bt > 0; --bt) {
        left[0] = all[0], left[1] = all[1];
        if (infer::layout_workspace(bt, left, 2) &&
            (bt == 1 || left[0].size / frame_bytes + left[1].size / frame_bytes >= min_frames))
            break;
    }
    if (bt == 0) {  // not even one token's buffers: report it below
        left[0] = all[0], left[1] = all[1];
    }
    std::snprintf(layout, sizeof layout, "layout batch %u frames %06X+%lu %06X+%lu (free RAM %u)\n", bt,
                  unsigned(reinterpret_cast<std::uintptr_t>(left[0].base)), (unsigned long)left[0].size,
                  unsigned(reinterpret_cast<std::uintptr_t>(left[1].base)), (unsigned long)left[1].size,
                  unsigned(free_size));
    vm::Region regions[2] = {
        {left[0].base, unsigned(left[0].size)},
        {left[1].base, unsigned(left[1].size)},
    };
    gfx_Begin();
    gfx_FillScreen(255);
    gfx_SetMonospaceFont(8);
    // No gfx_SetTextConfig(gfx_text_clip): with it, graphx paints the text
    // background black (seen on hardware and in CEmu). line() and status()
    // keep text inside the screen instead.
    gfx_PrintStringXY("GPT2: integer GPT-2 through the VM", 2, 2);
    char msg[64];
    std::snprintf(msg, sizeof msg, "free RAM %u B, prompt batch %u", unsigned(free_size), bt);
    line(msg);
    // No TI-OS auto power-down during runs that last hours. OS calls are not
    // allowed while usbdrvce runs, so turn it off before usb_Init and back on
    // after usb_Cleanup.
    os_DisableAPD();
#if defined(VIEW_DEMO)
    // CEmu check of the text panel (no USB host there): make demo
    {
        line("view demo");
        static const char* pieces[] = {"It is a truth universally", " news.\xE2\x80", "\x9D\n\n\xE2\x80\x9C",
                                       "If", " a long-enough sentence that has to wrap around the edge",
                                       " with supercalifragilisticexpialidocious words"};
        for (unsigned i = 0; i < sizeof pieces / sizeof *pieces; ++i)
            view::put_bytes(reinterpret_cast<const std::uint8_t*>(pieces[i]), unsigned(std::strlen(pieces[i])),
                            i == 0 ? view::black : view::blue);
        status("token 3/9  54s/tok  faults 1234");
        do kb_Scan();
        while (!kb_IsDown(kb_KeyClear));
        gfx_End();
        return 0;
    }
#endif
    if (!link::start(status)) {
        line("ERROR: usb_Init failed");
    } else {
        status("waiting for host (host/pagerd.py)");
        const unsigned pages = link::hello();
        if (pages) {
            static link::UsbStore store(pages);
            std::snprintf(msg, sizeof msg, "image %u pages, %u frames", pages, vm::init(store, regions, 2));
            line(msg);
            run();
            // pagerd --exit-on-bye answers with vpn 1: a test run, exit at
            // once. Otherwise the text stays on screen until [clear].
            test_exit = link::send_text(proto::bye, "", 0) && link::last_reply_vpn() == 1;
        }
    }
    link::stop();
    line(test_exit ? "test run: exiting" : "[clear] exits");
    const std::uint32_t until = now_s() + 3;
    // Auto power-off stays disabled until here, so the result stays on screen.
    do kb_Scan();
    while (!kb_IsDown(kb_KeyClear) && (!test_exit || now_s() < until));
    os_EnableAPD();
    gfx_End();
    return 0;
}
