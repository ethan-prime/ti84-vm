// INFBENCH: cost in cycles of the operations calc/infer runs per matrix row.
#include <graphx.h>
#include <keypadc.h>
#include <sys/timers.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

#include "../../infer/gpt2.cpp"

namespace ib {
volatile std::int64_t v64 = 123456789012, m64 = 54321;
volatile std::int32_t v32 = 12345678, m32 = 4321;
volatile int n = 7;
volatile std::uint32_t hsh = 0x811C9DC5u;
std::uint8_t a[256], b[256], dst[64];
volatile unsigned sink;

std::uint32_t now() { return timer_GetSafe(3, TIMER_UP); }

int y = 2;
void row(const char* name, std::uint32_t cyc_x1000) {
    char s[64];
    std::snprintf(s, sizeof s, "%-22s %8lu cyc", name, (unsigned long)(cyc_x1000 / 1000));
    gfx_PrintStringXY(s, 2, y);
    y += 10;
}

template <class F>
void bench(const char* name, F f) {
    // timer 3 counts CPU cycles (48 MHz); 1000 iterations, minus empty loop
    std::uint32_t t0 = now();
    for (int i = 0; i < 1000; ++i) f();
    std::uint32_t t1 = now();
    for (int i = 0; i < 1000; ++i) sink = i;
    std::uint32_t t2 = now();
    row(name, (t1 - t0) - (t2 - t1));
}
// A fake image in RAM: weights (va < 2^23) repeat an 8 KB buffer, row records
// (va >= 2^23) a 4 KB one, so timing and checks run without the VM.
std::uint8_t wbuf[8192], rbuf[4096];
struct RamMem final : infer::Mem {
    std::uint32_t rec = 7;  // record size: records wrap whole
    bool exact = true;      // false for timing: a cheap mask, values don't matter
    std::uint8_t* at(std::uint32_t va) {
        if (va < 0x800000)
            return wbuf + (va & 8191);
        if (!exact)
            return rbuf + (va & 2047);
        const std::uint32_t off = va - 0x800000;
        return rbuf + (off / rec % (sizeof rbuf / rec)) * rec + off % rec;
    }
    void read(std::uint32_t va, void* dst, std::uint32_t n) override { std::memcpy(dst, at(va), n); }
    void write(std::uint32_t va, const void* src, std::uint32_t n) override { std::memcpy(at(va), src, n); }
    const std::uint8_t* chunk(std::uint32_t va, std::uint32_t) override { return at(va); }
} ram;

std::uint32_t rng = 12345;
std::uint32_t rnd() {
    rng = rng * 1103515245u + 12345u;
    return rng >> 8;
}

// Fill the fake image: random weights; records with realistic ranges.
void fill(std::uint32_t cols, bool bias) {
    for (auto& v : wbuf) v = std::uint8_t(rnd());
    const std::uint32_t nb = cols / 64, rec = 1 + 2 * nb + 2 * nb + (bias ? 4 : 0);
    for (std::uint32_t o = 0; o + rec <= sizeof rbuf; o += rec) {
        rbuf[o] = std::uint8_t(std::int8_t(int(rnd() % 12) + 14));  // e
        for (std::uint32_t b = 0; b < nb; ++b) {
            rbuf[o + 1 + 2 * b] = std::uint8_t(rnd() % 255 + 1);  // m
            rbuf[o + 2 + 2 * b] = std::uint8_t(rnd() % 16);       // k
        }
        for (std::uint32_t b = 0; b < nb; ++b) {
            const std::int16_t sw = std::int16_t(int(rnd() % 16257) - 8128);
            std::memcpy(rbuf + o + 1 + 2 * nb + 2 * b, &sw, 2);
        }
        if (bias) {
            const std::int32_t bv = std::int32_t(rnd() % 200000) - 100000;
            std::memcpy(rbuf + o + 1 + 4 * nb, &bv, 4);
        }
    }
}

infer::QLinear make(std::uint32_t rows, std::uint32_t cols, bool head) {
    infer::QLinear L;
    L.w.va = 0;
    L.r.va = 0x800000;
    L.rows = rows, L.cols = cols, L.bits = 8, L.group = 64, L.blk = 64;
    L.bias = !head;
    L.rec = 1 + 2 * (cols / 64) + 2 * (cols / 64) + (head ? 0 : 4);
    ram.rec = L.rec;
    return L;
}

void input(std::uint32_t cols) {  // activations with mixed group magnitudes
    for (std::uint32_t j = 0; j < cols; ++j) {
        const int mag = int((j / 64) % 5) * 3;
        infer::detail::u[j] = (std::int32_t(rnd() % 20001) - 10000) << mag;
    }
}

// cycles per row of linear(), asm kernel on (the default)
void bench_linear(const char* name, std::uint32_t rows, std::uint32_t cols, bool head) {
    const infer::QLinear L = make(rows, cols, head);
    fill(cols, !head);
    input(cols);
    ram.exact = false;
    std::uint32_t t0 = now();
    infer::detail::linear(ram, L, infer::detail::u, 64, head ? nullptr : infer::detail::f);
    std::uint32_t t1 = now();
    ram.exact = true;
    row(name, (t1 - t0) / rows * 1000);
}

// asm kernel vs the C block loop on the same data: outputs must be identical
void check(const char* name, std::uint32_t rows, std::uint32_t cols, bool head) {
    using namespace infer::detail;
    const infer::QLinear L = make(rows, cols, head);
    fill(cols, !head);
    input(cols);
    static std::int32_t ya[512];
    row_asm_enabled = true;
    linear(ram, L, u, 64, head ? nullptr : ya);
    const std::uint32_t ha = head_hash, aa = head_argmax;
    row_asm_enabled = false;
    linear(ram, L, u, 64, head ? nullptr : f);
    row_asm_enabled = true;
    unsigned bad = 0;
    if (head)
        bad = (ha != head_hash) + (aa != head_argmax);
    else
        for (std::uint32_t r = 0; r < rows; ++r) bad += ya[r] != f[r];
    char s[64];
    std::snprintf(s, sizeof s, "check %-16s %s (%u bad)", name, bad ? "FAIL" : "ok", bad);
    gfx_PrintStringXY(s, 2, y);
    y += 10;
}
}  // namespace ib

int main() {
    using namespace ib;
    gfx_Begin();
    gfx_FillScreen(255);
    gfx_SetMonospaceFont(8);
    timer_Disable(3);
    timer_Set(3, 0);
    timer_Enable(3, TIMER_CPU, TIMER_NOINT, TIMER_UP);
    bench("i64 * i64", [] { v64 = v64 * m64; });
    bench("i32 * i32", [] { v32 = v32 * m32; });
    bench("i32 >> n", [] { v32 = v32 >> n; });
    bench("hash_step (u32 mul)", [] { hsh = (hsh ^ 77u) * 0x01000193u; });
    bench("vm_dot_u8 64", [] { sink = infer::detail::vm_dot_u8(a, b, 1); });
    bench("vm_dot_u8 256", [] { sink = infer::detail::vm_dot_u8(a, b, 4); });
    bench("i32 shr_round32", [] { v32 = infer::detail::shr_round32(v32, n); });
    bench("virtual read 7 B", [] { ram.read(sink & 255, dst, 7); });
    bench("virtual chunk", [] { sink = unsigned(std::uintptr_t(ram.chunk(sink & 255, 64))); });
    infer::set_workspace(reinterpret_cast<void*>(0xD52C00));
    check("128->512", 512, 128, false);
    check("512->128", 128, 512, false);
    check("768->128", 128, 768, false);
    check("head 128", 3000, 128, true);
    {
        static infer::detail::RowBlk bk[8];
        for (auto& k : bk) k = {1000000, 10};
        static std::int32_t acc;
        bench("vm_row_u8 n=1", [] { infer::detail::vm_row_u8(a, b, bk, a, b, 1, &acc); });
        bench("vm_row_u8 n=2", [] { infer::detail::vm_row_u8(a, b, bk, a, b, 2, &acc); });
    }
    infer::detail::row_asm_enabled = false;
    bench_linear("C head /row", 2000, 128, true);
    infer::detail::row_asm_enabled = true;
    bench_linear("linear head /row", 2000, 128, true);
    bench_linear("linear 128->512 /row", 512, 128, false);
    bench_linear("linear 512->128 /row", 128, 512, false);
    gfx_PrintStringXY("[clear] exits", 2, 228);
    do kb_Scan();
    while (!kb_IsDown(kb_KeyClear));
    gfx_End();
    return 0;
}
