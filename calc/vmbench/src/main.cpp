// VMBENCH: milestone-0 measurements that need no USB.
//
//  - system info (hardware/boot/OS versions) and the free RAM region
//  - MAC kernels (int8 two-pointer, int8 activation-in-code, int4
//    activation-in-code) and memcpy, with the weights in RAM and in VRAM,
//    under four LCD settings (16bpp, 8bpp, 1bpp, controller off), because the
//    LCD's DMA scan of VRAM competes with the CPU for the bus
//
// Every kernel is first checked against a C reference. Timing uses GPT1
// counting CPU cycles with interrupts disabled. Results go to the screen and
// to the AppVar VMBENCH (plain text) so real-hardware numbers can be pulled.
#include <fileioc.h>
#include <graphx.h>
#include <keypadc.h>
#include <sys/lcd.h>
#include <sys/timers.h>
#include <ti/info.h>
#include <ti/vars.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>

extern "C" {
unsigned vm_dot_u8(const std::uint8_t* a, const std::uint8_t* b, unsigned blocks);
unsigned vm_dotq_u8_256(const std::uint8_t* w);
unsigned vm_dotq_u4_256(const std::uint8_t* w, const std::uint8_t* hi_table);
extern std::uint8_t vm_dotq_u8_256_code[];
extern std::uint8_t vm_dotq_u4_256_code[];
}

namespace bench {

constexpr unsigned n = 256;    // elements per kernel call
constexpr unsigned reps = 32;  // calls per measurement
constexpr unsigned copy_len = 4096;

std::uint8_t* const vram_hi = reinterpret_cast<std::uint8_t*>(0xD52C00);  // 2nd half of VRAM

static std::uint8_t w_ram[copy_len];
static std::uint8_t x_ram[n];
static std::uint8_t dst_ram[copy_len];
alignas(256) static std::uint8_t hi_table[256];

static char log_buf[1600];
static unsigned log_len;

__attribute__((format(printf, 1, 2))) void logf(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int k = std::vsnprintf(log_buf + log_len, sizeof log_buf - log_len, fmt, ap);
    va_end(ap);
    if (k > 0)
        log_len += static_cast<unsigned>(k);
    if (log_len >= sizeof log_buf)
        log_len = sizeof log_buf - 1;
}

std::uint8_t rnd_state = 0x5A;
std::uint8_t rnd() {
    rnd_state = static_cast<std::uint8_t>(rnd_state * 109 + 89);
    return rnd_state;
}

void patch_x_u8(const std::uint8_t* x) {
    for (unsigned d = 0; d < n; ++d) vm_dotq_u8_256_code[8 * d + 4] = x[d];
}
void patch_x_u4(const std::uint8_t* x) {
    for (unsigned k = 0; k < n / 2; ++k) {
        vm_dotq_u4_256_code[19 * k + 8] = x[2 * k];
        vm_dotq_u4_256_code[19 * k + 15] = x[2 * k + 1];
    }
}

unsigned ref_u8(const std::uint8_t* w, const std::uint8_t* x) {
    unsigned s = 0;
    for (unsigned i = 0; i < n; ++i) s += unsigned(w[i]) * x[i];
    return s;
}
unsigned ref_u4(const std::uint8_t* w, const std::uint8_t* x) {
    unsigned s = 0;
    for (unsigned k = 0; k < n / 2; ++k)
        s += unsigned(w[k] & 15) * x[2 * k] + unsigned(w[k] >> 4) * x[2 * k + 1];
    return s;
}

// GPT1 counts CPU cycles up from 0; interrupts off so the OS ISR is not timed.
void timer_start() {
    timer_Disable(1);
    timer_Set(1, 0);
    timer_Enable(1, TIMER_CPU, TIMER_NOINT, TIMER_UP);
}
std::uint32_t timer_stop() {
    std::uint32_t t = timer_GetSafe(1, TIMER_UP);
    timer_Disable(1);
    return t;
}

volatile unsigned sink;

enum Kernel { k_dot2, k_dotq8, k_dotq4, k_copy, n_kernels };
const char* const kernel_name[n_kernels] = {"i8 2p", "i8 xc", "i4 xc", "cpy4K"};
enum Lcd { lcd_16, lcd_8, lcd_1, lcd_off, n_lcd };

// cycles per element (per byte for memcpy), x100
std::uint32_t result[n_kernels][2][n_lcd];
bool ok[n_kernels][2];

std::uint32_t run(Kernel k, const std::uint8_t* w) {
    timer_start();
    switch (k) {
        case k_dot2:
            for (unsigned r = 0; r < reps; ++r) sink = vm_dot_u8(w, x_ram, n / 64);
            break;
        case k_dotq8:
            for (unsigned r = 0; r < reps; ++r) sink = vm_dotq_u8_256(w);
            break;
        case k_dotq4:
            for (unsigned r = 0; r < reps; ++r) sink = vm_dotq_u4_256(w, hi_table);
            break;
        case k_copy:
            for (unsigned r = 0; r < reps / 8; ++r) std::memcpy(dst_ram, w, copy_len);
            break;
        default:
            break;
    }
    std::uint32_t t = timer_stop();
    std::uint32_t elems =
        k == k_copy ? std::uint32_t(reps / 8) * copy_len : std::uint32_t(reps) * n;
    return t * 100 / elems;
}

void set_lcd(Lcd mode, unsigned saved) {
    unsigned c = saved;
    switch (mode) {
        case lcd_16:
            c = (saved & ~0xEu) | (6u << 1);
            break;  // RGB565
        case lcd_8:
            c = (saved & ~0xEu) | (3u << 1);
            break;
        case lcd_1:
            c = (saved & ~0xEu) | (0u << 1);
            break;
        case lcd_off:
            c = saved & ~1u;
            break;  // LCDEN off: no DMA
        default:
            break;
    }
    lcd_Control = c;
}

void check_kernels() {
    for (int m = 0; m < 2; ++m) {
        const std::uint8_t* w = m ? vram_hi : w_ram;
        unsigned want8 = ref_u8(w, x_ram);
        ok[k_dot2][m] = vm_dot_u8(w, x_ram, n / 64) == want8;
        ok[k_dotq8][m] = vm_dotq_u8_256(w) == want8;
        ok[k_dotq4][m] = vm_dotq_u4_256(w, hi_table) == ref_u4(w, x_ram);
        std::memcpy(dst_ram, w, copy_len);
        ok[k_copy][m] = std::memcmp(dst_ram, w, copy_len) == 0;
    }
}

void measure() {
    const unsigned saved = lcd_Control;
    __asm__ volatile("di");
    for (int l = 0; l < n_lcd; ++l) {
        set_lcd(static_cast<Lcd>(l), saved);
        for (int k = 0; k < n_kernels; ++k)
            for (int m = 0; m < 2; ++m)
                result[k][m][l] = run(static_cast<Kernel>(k), m ? vram_hi : w_ram);
    }
    lcd_Control = saved;
    __asm__ volatile("ei");
}

void fmt_cyc(char* out, std::uint32_t c100) {
    std::sprintf(out, "%2u.%02u", unsigned(c100 / 100), unsigned(c100 % 100));
}

void report() {
    const system_info_t* si = os_GetSystemInfo();
    void* free_ptr = nullptr;
    std::size_t free_ram = os_MemChk(&free_ptr);

    logf("VMBENCH v1\n");
    logf("hw ver %u type %u type2 %u\n", si->hardwareVersion, si->hardwareType, si->hardwareType2);
    logf("OS %u.%u.%u.%04u boot %u.%u.%u.%04u\n", si->osMajorVersion, si->osMinorVersion,
         si->osRevisionVersion, si->osBuildVersion, si->bootMajorVersion, si->bootMinorVersion,
         si->bootRevisionVersion, si->bootBuildVersion);
    logf("free RAM %u at %06X\n", unsigned(free_ram),
         unsigned(reinterpret_cast<std::uintptr_t>(free_ptr)));
    logf("bss w_ram %06X code %06X\n", unsigned(reinterpret_cast<std::uintptr_t>(w_ram)),
         unsigned(reinterpret_cast<std::uintptr_t>(vm_dotq_u8_256_code)));
    logf("lcd ctrl %06X base %06X\n", unsigned(lcd_Control), unsigned(lcd_UpBase));
    logf("cyc/el      16bpp  8bpp  1bpp   off\n");
    char a[4][12];
    for (int k = 0; k < n_kernels; ++k)
        for (int m = 0; m < 2; ++m) {
            for (int l = 0; l < n_lcd; ++l) fmt_cyc(a[l], result[k][m][l]);
            logf("%-5s %s %s %s %s %s %s\n", kernel_name[k], m ? "VRAM" : "RAM ", a[0], a[1], a[2],
                 a[3], ok[k][m] ? "ok" : "FAIL");
        }
}

void show() {
    gfx_Begin();
    gfx_SetMonospaceFont(7);
    int y = 2;
    for (const char* p = log_buf; *p;) {
        const char* e = std::strchr(p, '\n');
        char line[48];
        unsigned len = e ? unsigned(e - p) : unsigned(std::strlen(p));
        if (len > sizeof line - 1)
            len = sizeof line - 1;
        std::memcpy(line, p, len);
        line[len] = 0;
        gfx_PrintStringXY(line, 2, y);
        y += 10;
        p = e ? e + 1 : p + len;
    }
    gfx_PrintStringXY("[clear] to exit (auto-exit in 30 s)", 2, 228);
    // auto-exit so a remote run never leaves the calculator stuck in a program
    const clock_t until = clock() + 30 * CLOCKS_PER_SEC;
    do kb_Scan();
    while (!kb_IsDown(kb_KeyClear) && clock() < until);
    gfx_End();
}

void save() {
    std::uint8_t h = ti_Open("VMBENCH", "w");
    if (!h)
        return;
    ti_Write(log_buf, 1, log_len, h);
    ti_Close(h);
}

}  // namespace bench

int main() {
    using namespace bench;
    for (unsigned i = 0; i < copy_len; ++i) w_ram[i] = rnd();
    for (unsigned i = 0; i < n; ++i) x_ram[i] = rnd();
    for (unsigned i = 0; i < 256; ++i) hi_table[i] = static_cast<std::uint8_t>(i >> 4);
    std::memcpy(vram_hi, w_ram, copy_len);
    patch_x_u8(x_ram);
    patch_x_u4(x_ram);

    check_kernels();
    measure();
    report();
    save();
    show();
    return 0;
}
