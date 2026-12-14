// USBBENCH: milestone-0 USB link measurements, vendor bulk endpoints.
//
// The calculator is a USB device (1209:0001, pid.codes test PID) with one
// vendor interface: bulk OUT 0x02 and bulk IN 0x81, 64-byte packets.
// usbdrvce puts endpoint N on controller FIFO N-1 whatever its direction, so
// the PC->calc endpoint is EP2 (FIFO1), which can absorb the unused FIFO2/3
// as extra blocks ('F'); that is the page-in direction. The host
// (host/usbbench.py) drives everything with 8-byte commands on 0x02:
//
//   byte 0 op, bytes 2..4 arg0 (u24 LE), bytes 5..7 arg1 (u24 LE)
//
//   'E'          echo: reply the 8 command bytes on 0x81 (round-trip latency)
//   'R' len      send len bytes of the buffer on 0x81 (read throughput)
//   'W' len      receive len bytes on 0x02, then reply 8 bytes: op, sum (u24)
//                and length (u24) so the host can check them (write throughput)
//   'C' len k    compute-overlap: send len bytes on 0x81 while running the
//                int8 MAC kernel, polling the USB driver every k kernel calls;
//                then run the same number of calls with USB idle
//   'S'          reply 16 bytes of stats from the last 'C' (see Stats)
//   'V'          reply the VMBENCH AppVar (saved results of calc/vmbench):
//                u24 length, then the text
//   'F' n flags  FIFO experiment: set the block count of FIFO1 (EP2 OUT) to
//                n+1 (n = 0..2; 0xFF = leave it), flags bit 0: point the
//                FIFOs it absorbs at EP2 too, bit 1: 1024-byte blocks;
//                reply the 16 bytes of 0xE201A0..AF (EP maps, FIFO maps,
//                FIFO configs) after the change
//   'Q'          quit
//
// Timing on the calculator side uses usb_GetCycleCounter (CPU cycles, 48 MHz).
#include <fileioc.h>
#include <graphx.h>
#include <keypadc.h>
#include <usbdrvce.h>

#include <cstdint>
#include <cstdio>
#include <cstring>

extern "C" {
unsigned vm_dotq_u8_256(const std::uint8_t* w);
}

namespace ub {

constexpr unsigned buf_size = 16384;
static std::uint8_t buf[buf_size];
static std::uint8_t cmd[64];
static std::uint8_t reply[32];
static std::uint8_t vmbench_text[2048];  // 3-byte length + text
unsigned vmbench_len;

// --- descriptors (raw bytes; all of the program is in RAM) ---
static std::uint8_t device_desc[18] = {
    0x12, 0x01, 0x00, 0x02,  // bLength, DEVICE, bcdUSB 2.00
    0x00, 0x00, 0x00, 0x40,  // class per interface, EP0 64 bytes
    0x09, 0x12, 0x01, 0x00,  // VID 0x1209, PID 0x0001
    0x00, 0x01, 0x00, 0x01,  // bcdDevice 1.00, iManufacturer 0, iProduct 1
    0x00, 0x01,              // iSerial 0, 1 configuration
};
static std::uint8_t config_desc[32] = {
    0x09, 0x02, 0x20, 0x00, 0x01, 0x01, 0x00, 0x80, 0x32,  // config 1, bus powered, 100 mA
    0x09, 0x04, 0x00, 0x00, 0x02, 0xFF, 0x00, 0x00, 0x00,  // interface 0, vendor, 2 EPs
    0x07, 0x05, 0x02, 0x02, 0x40, 0x00, 0x00,              // EP2 OUT bulk 64 (FIFO1)
    0x07, 0x05, 0x81, 0x02, 0x40, 0x00, 0x00,              // EP1 IN bulk 64 (FIFO0)
};
static std::uint8_t langids[4] = {0x04, 0x03, 0x09, 0x04};
static std::uint8_t product[16] = {0x10, 0x03, 't', 0, 'i', 0, '8', 0,
                                   '4',  0,    '-', 0, 'v', 0, 'm', 0};
static const usb_configuration_descriptor_t* const configs[1] = {
    reinterpret_cast<const usb_configuration_descriptor_t*>(config_desc)};
static const usb_string_descriptor_t* const strings[1] = {
    reinterpret_cast<const usb_string_descriptor_t*>(product)};
static const usb_standard_descriptors_t descriptors = {
    reinterpret_cast<const usb_device_descriptor_t*>(device_desc),
    configs,
    reinterpret_cast<const usb_string_descriptor_t*>(langids),
    1,
    strings,
};

// --- state ---
usb_endpoint_t ep_out, ep_in;
bool connected, quit;
unsigned n_cmds, n_errors;
unsigned compute_len, compute_k;  // pending 'C'
volatile bool tx_done;

struct Stats {
    std::uint32_t xfer_cycles;  // cycles from schedule to IN completion
    std::uint32_t calls;        // kernel calls run meanwhile
    std::uint32_t idle_cycles;  // cycles for the same calls with USB idle
    std::uint32_t poll_cycles;  // cycles of the same IN with a pure poll loop
    std::uint32_t r_cycles;     // last 'R': schedule -> completion callback
    std::uint32_t r_len;        // its length
};
Stats stats;

unsigned get24(const std::uint8_t* p) {
    return p[0] | p[1] << 8 | unsigned(p[2]) << 16;
}
void put24(std::uint8_t* p, unsigned v) {
    p[0] = std::uint8_t(v);
    p[1] = std::uint8_t(v >> 8);
    p[2] = std::uint8_t(v >> 16);
}

// Re-arming rule: a callback may schedule on the endpoint it completed on only
// when its status is 0. usbdrvce's _FlushEndpoint (usbdrvce.s:3634) retires
// transfers until the queue is empty, calling each callback with CANCELLED /
// NO_DEVICE / STALLED; a callback that re-schedules there makes the flush
// loop forever (that hung the calculator in the first hardware run, when the
// host re-sent SET_CONFIGURATION). Everything else is re-armed by the main loop.
constexpr unsigned n_event_kinds = 13;  // usb_event_t up to USB_HOST_CONFIGURE_EVENT
unsigned event_count[n_event_kinds];
unsigned n_flushed;     // callbacks with CANCELLED / NO_DEVICE / STALLED
bool cmd_armed, out_busy;
std::uint32_t last_activity;

constexpr unsigned dead_status = USB_TRANSFER_CANCELLED | USB_TRANSFER_NO_DEVICE | USB_TRANSFER_STALLED;

usb_error_t on_cmd(usb_endpoint_t, usb_transfer_status_t, size_t, usb_transfer_data_t*);

bool arm_cmd() {
    if (!connected || cmd_armed || out_busy)
        return false;
    cmd_armed = usb_ScheduleTransfer(ep_out, cmd, sizeof cmd, on_cmd, nullptr) == USB_SUCCESS;
    if (!cmd_armed)
        ++n_errors;
    return cmd_armed;
}

void note_status(unsigned status) {
    if (status & dead_status)
        ++n_flushed;
    else if (status)
        ++n_errors;
}

usb_error_t on_reply_sent(usb_endpoint_t, usb_transfer_status_t status, size_t, usb_transfer_data_t*) {
    note_status(status);
    return USB_SUCCESS;
}

std::uint32_t r_start;
usb_error_t on_read_sent(usb_endpoint_t, usb_transfer_status_t status, size_t, usb_transfer_data_t*) {
    stats.r_cycles = usb_GetCycleCounter() - r_start;
    note_status(status);
    return USB_SUCCESS;
}

void send_reply(unsigned len) {
    usb_ScheduleTransfer(ep_in, reply, len, on_reply_sent, nullptr);
}

usb_error_t on_write_data(usb_endpoint_t, usb_transfer_status_t status, size_t transferred,
                          usb_transfer_data_t*) {
    out_busy = false;
    if (status) {
        note_status(status);
        return USB_SUCCESS;
    }
    unsigned sum = 0;
    for (size_t i = 0; i < transferred; ++i) sum += buf[i];
    reply[0] = 'W';
    put24(reply + 2, sum);
    put24(reply + 5, unsigned(transferred));
    send_reply(8);
    arm_cmd();
    return USB_SUCCESS;
}

usb_error_t on_cmd(usb_endpoint_t, usb_transfer_status_t status, size_t transferred,
                   usb_transfer_data_t*) {
    cmd_armed = false;
    if (status) {
        note_status(status);
        return USB_SUCCESS;
    }
    if (transferred < 8) {
        ++n_errors;
        arm_cmd();
        return USB_SUCCESS;
    }
    ++n_cmds;
    last_activity = usb_GetCycleCounter();
    unsigned a0 = get24(cmd + 2), a1 = get24(cmd + 5);
    switch (cmd[0]) {
        case 'E':
            std::memcpy(reply, cmd, 8);
            send_reply(8);
            break;
        case 'R':
            if (a0 > buf_size)
                a0 = buf_size;
            r_start = usb_GetCycleCounter();
            stats.r_len = a0;
            usb_ScheduleTransfer(ep_in, buf, a0, on_read_sent, nullptr);
            break;
        case 'W':
            if (a0 > buf_size)
                a0 = buf_size;
            // the command read is re-armed when the data arrives
            out_busy = usb_ScheduleTransfer(ep_out, buf, a0, on_write_data, nullptr) == USB_SUCCESS;
            if (!out_busy)
                ++n_errors;
            return USB_SUCCESS;
        case 'C':
            compute_len = a0 > buf_size ? buf_size : a0;
            compute_k = a1 ? a1 : 1;
            break;  // the main loop runs it
        case 'S':
            std::memcpy(reply, &stats, sizeof stats);
            send_reply(sizeof stats);
            break;
        case 'V':
            usb_ScheduleTransfer(ep_in, vmbench_text, 3 + vmbench_len, on_reply_sent, nullptr);
            break;
        case 'F': {
            // usbdrvce maps endpoint N to FIFO N-1 and always configures one
            // block; more blocks let the next packet be staged while the
            // host reads the current one.
            volatile std::uint8_t* const regs = reinterpret_cast<volatile std::uint8_t*>(0xE201A0);
            constexpr unsigned fifo_map = 8, fifo_cfg = 12;
            if (a0 <= 2) {
                std::uint8_t cfg = regs[fifo_cfg + 1];
                cfg = std::uint8_t((cfg & ~0x1Cu) | (a0 << 2) | (a1 & 2 ? 0x10 : 0));
                if (a1 & 1)
                    for (unsigned f = 2; f <= 1 + a0 && f < 4; ++f) {
                        regs[fifo_map + f] = regs[fifo_map + 1];
                        regs[fifo_cfg + f] = cfg & ~0x20u;  // absorbed: not enabled itself
                    }
                regs[fifo_cfg + 1] = cfg;
            }
            for (unsigned i = 0; i < 16; ++i) reply[i] = regs[i];
            send_reply(16);
            break;
        }
        case 'Q':
            quit = true;
            break;
        default:
            ++n_errors;
            break;
    }
    arm_cmd();
    return USB_SUCCESS;
}

usb_error_t on_event(usb_event_t event, void*, usb_callback_data_t*) {
    if (unsigned(event) < n_event_kinds)
        ++event_count[event];
    switch (event) {
        case USB_HOST_CONFIGURE_EVENT: {
            // (Re)configured: old transfers were flushed. Only look up the
            // endpoints here; the main loop arms the command read.
            cmd_armed = out_busy = false;
            connected = false;
            usb_device_t host = usb_FindDevice(nullptr, nullptr, USB_SKIP_HUBS);
            if (!host)
                break;
            ep_out = usb_GetDeviceEndpoint(host, 0x02);
            ep_in = usb_GetDeviceEndpoint(host, 0x81);
            connected = ep_out && ep_in;
            break;
        }
        case USB_DEVICE_DISCONNECTED_EVENT:
        case USB_ROLE_CHANGED_EVENT:
            connected = cmd_armed = out_busy = false;
            ep_out = ep_in = nullptr;
            break;
        default:
            break;
    }
    return USB_SUCCESS;
}

usb_error_t on_tx_done(usb_endpoint_t, usb_transfer_status_t status, size_t, usb_transfer_data_t*) {
    note_status(status);
    tx_done = true;
    return USB_SUCCESS;
}

volatile unsigned sink;

// Wait for tx_done, giving up after ~2 s or on [clear] so a lost transfer
// can't wedge the calculator.
bool tx_wait_timed_out(std::uint32_t t0) {
    static unsigned n;
    if (++n & 255)  // kb_Scan is slow; it must not pace the packets
        return false;
    if (usb_GetCycleCounter() - t0 > 96'000'000u)
        return true;
    kb_Scan();
    return kb_IsDown(kb_KeyClear);
}

// In device mode usbdrvce moves one packet (<= 64 bytes) per DMA, started from
// the FIFO interrupt handlers that usb_HandleEvents runs, and busy-waits for it
// (usbdrvce.s _ExecuteDma). usb_PollTransfers only walks the host-mode
// schedule. So a transfer advances only while the program keeps calling
// usb_HandleEvents.
// 'C': can the CPU compute while an IN transfer runs? The host reads the data
// twice (pure poll loop, then with compute) and then the stats.
void run_compute() {
    const unsigned len = compute_len, k = compute_k;
    compute_len = 0;
    stats.xfer_cycles = stats.calls = stats.idle_cycles = stats.poll_cycles = 0;

    tx_done = false;
    std::uint32_t t0 = usb_GetCycleCounter();
    if (usb_ScheduleTransfer(ep_in, buf, len, on_tx_done, nullptr))
        return;
    while (!tx_done && connected && !tx_wait_timed_out(t0)) usb_HandleEvents();
    stats.poll_cycles = usb_GetCycleCounter() - t0;

    tx_done = false;
    std::uint32_t calls = 0;
    t0 = usb_GetCycleCounter();
    if (usb_ScheduleTransfer(ep_in, buf, len, on_tx_done, nullptr))
        return;
    while (!tx_done && connected && !tx_wait_timed_out(t0)) {
        for (unsigned i = 0; i < k; ++i) sink = vm_dotq_u8_256(buf);
        calls += k;
        usb_HandleEvents();
    }
    stats.xfer_cycles = usb_GetCycleCounter() - t0;
    stats.calls = calls;

    t0 = usb_GetCycleCounter();
    for (std::uint32_t i = 0; i < calls; ++i) sink = vm_dotq_u8_256(buf);
    stats.idle_cycles = usb_GetCycleCounter() - t0;
}

void status(const char* line, unsigned beat) {
    char s[48];
    gfx_FillScreen(255);
    gfx_PrintStringXY("USBBENCH  1209:0001 vendor bulk", 4, 4);
    gfx_PrintStringXY(line, 4, 24);
    std::snprintf(s, sizeof s, "cmds %u  errors %u  flushed %u", n_cmds, n_errors, n_flushed);
    gfx_PrintStringXY(s, 4, 44);
    std::snprintf(s, sizeof s, "armed %u  out busy %u  beat %u", cmd_armed, out_busy, beat);
    gfx_PrintStringXY(s, 4, 64);
    // event counts, usb_event_t order: role, disc, conn, dis, en, ..., setup, config
    std::snprintf(s, sizeof s, "ev role %u disc %u conn %u", event_count[0], event_count[1],
                  event_count[2]);
    gfx_PrintStringXY(s, 4, 84);
    std::snprintf(s, sizeof s, "ev en %u susp %u res %u", event_count[4], event_count[8],
                  event_count[7]);
    gfx_PrintStringXY(s, 4, 104);
    std::snprintf(s, sizeof s, "ev setup %u config %u", event_count[11], event_count[12]);
    gfx_PrintStringXY(s, 4, 124);
    gfx_PrintStringXY("[clear] quits", 4, 224);
}

}  // namespace ub

int main() {
    using namespace ub;
    for (unsigned i = 0; i < buf_size; ++i) buf[i] = std::uint8_t(i * 7 + (i >> 8));

    // fileioc uses OS routines: read the VMBENCH results before usb_Init
    if (std::uint8_t h = ti_Open("VMBENCH", "r")) {
        vmbench_len = ti_Read(vmbench_text + 3, 1, sizeof vmbench_text - 3, h);
        ti_Close(h);
    }
    put24(vmbench_text, vmbench_len);

    gfx_Begin();

    status("usb_Init...", 0);
    usb_error_t err = usb_Init(on_event, nullptr, &descriptors, USB_DEFAULT_INIT_FLAGS);
    if (err) {
        char s[32];
        std::snprintf(s, sizeof s, "usb_Init error %u", unsigned(err));
        status(s, 0);
    } else {
        unsigned beat = 0;
        std::uint32_t last_draw = usb_GetCycleCounter();
        status("waiting for host", beat);
        while (!quit) {
            usb_HandleEvents();
            arm_cmd();
            if (compute_len && connected)
                run_compute();
            // keypad and screen only every 256 iterations: each packet needs a
            // usb_HandleEvents call, so the loop must stay tight
            if (++beat & 255)
                continue;
            kb_Scan();
            if (kb_IsDown(kb_KeyClear))
                break;
            // redraw about twice a second, and only after 0.5 s without commands
            std::uint32_t now = usb_GetCycleCounter();
            if (now - last_draw > 24'000'000u && now - last_activity > 24'000'000u) {
                last_draw = now;
                status(connected ? "connected" : "waiting for host", beat);
            }
        }
    }
    usb_Cleanup();
    gfx_End();
    return 0;
}
