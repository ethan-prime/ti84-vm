#include "link.hpp"

#include <keypadc.h>
#include <usbdrvce.h>

#include <cstdio>
#include <cstring>

namespace link {

namespace detail {

// --- descriptors: vendor interface, EP1 OUT (FIFO0+1) and EP3 IN (FIFO2+3) ---
std::uint8_t device_desc[18] = {
    0x12, 0x01, 0x00, 0x02,  // bLength, DEVICE, USB 2.00
    0x00, 0x00, 0x00, 0x40,  // class per interface, EP0 64 bytes
    0x09, 0x12, 0x01, 0x00,  // VID 0x1209, PID 0x0001 (pid.codes test)
    0x00, 0x02, 0x00, 0x01,  // bcdDevice 2.00, iManufacturer 0, iProduct 1
    0x00, 0x01,              // iSerial 0, 1 configuration
};
std::uint8_t config_desc[32] = {
    0x09, 0x02, 0x20, 0x00, 0x01, 0x01, 0x00, 0x80, 0x32,  // config 1, bus powered, 100 mA
    0x09, 0x04, 0x00, 0x00, 0x02, 0xFF, 0x00, 0x00, 0x00,  // interface 0, vendor, 2 EPs
    0x07, 0x05, 0x01, 0x02, 0x40, 0x00, 0x00,              // EP1 OUT bulk 64 (FIFO0 + FIFO1)
    0x07, 0x05, 0x83, 0x02, 0x40, 0x00, 0x00,              // EP3 IN bulk 64 (FIFO2 + FIFO3)
};
std::uint8_t langids[4] = {0x04, 0x03, 0x09, 0x04};
std::uint8_t product[16] = {0x10, 0x03, 't', 0, 'i', 0, '8', 0, '4', 0, '-', 0, 'v', 0, 'm', 0};
const usb_configuration_descriptor_t* const configs[1] = {
    reinterpret_cast<const usb_configuration_descriptor_t*>(config_desc)};
const usb_string_descriptor_t* const strings[1] = {
    reinterpret_cast<const usb_string_descriptor_t*>(product)};
const usb_standard_descriptors_t descriptors = {
    reinterpret_cast<const usb_device_descriptor_t*>(device_desc),
    configs,
    reinterpret_cast<const usb_string_descriptor_t*>(langids),
    1,
    strings,
};

constexpr std::uint32_t reply_timeout = 48'000'000u;  // 1 s
constexpr unsigned max_attempts = 40;  // then give up the request (diagnostics in stats)
bool verify_reads = false;             // see link::set_verify_reads
constexpr unsigned small_rx = 64;

StatusFn status_fn;
usb_endpoint_t ep_out, ep_in;
volatile bool connected, rx_armed, rx_done, tx_pending;
volatile unsigned rx_len;
volatile std::uint32_t tx_done_at, rx_done_at;
bool user_cancel;
bool was_connected;
std::uint16_t next_seq;
unsigned last_vpn;
Stats st;

alignas(4) std::uint8_t tx_small[proto::hdr_size];
alignas(4) std::uint8_t rx_small[small_rx];
std::uint8_t text_buf[proto::hdr_size + 1024];

void show(const char* m) {
    if (status_fn)
        status_fn(m);
}

// Give each direction 2 FIFO blocks (docs/m0.md: 1 block = ~140 KB/s, 2 =
// ~500, 3 = ~590 calc->PC). The controller has four 512-byte FIFOs and
// usbdrvce maps endpoint N to FIFO N-1, so EP1 (OUT) absorbs FIFO1 and EP3
// (IN) absorbs FIFO3. FIFOCF (0xE201AC + n): bits 2-3 = blocks - 1, bit 5 =
// enable; FIFOMAP (0xE201A8 + n): endpoint and direction.
void fifo_two_plus_two() {
    volatile std::uint8_t* const regs = reinterpret_cast<volatile std::uint8_t*>(0xE201A0);
    constexpr unsigned fifo_map = 8, fifo_cfg = 12;
    for (unsigned f = 0; f < 4; f += 2) {
        const std::uint8_t cfg = std::uint8_t((regs[fifo_cfg + f] & ~0x0Cu) | (1u << 2));
        regs[fifo_map + f + 1] = regs[fifo_map + f];
        regs[fifo_cfg + f + 1] = std::uint8_t(cfg & ~0x20u);
        regs[fifo_cfg + f] = cfg;
    }
}

usb_error_t on_event(usb_event_t event, void*, usb_callback_data_t*) {
    switch (event) {
        case USB_HOST_CONFIGURE_EVENT: {
            connected = false;
            rx_armed = false;
            rx_done = false;
            tx_pending = false;
            usb_device_t host = usb_FindDevice(nullptr, nullptr, USB_SKIP_HUBS);
            if (!host)
                break;
            ep_in = usb_GetDeviceEndpoint(host, proto::ep_in);
            ep_out = usb_GetDeviceEndpoint(host, proto::ep_out);
            if (ep_in && ep_out) {
                fifo_two_plus_two();
                connected = true;
            }
            break;
        }
        case USB_DEVICE_DISCONNECTED_EVENT:
        case USB_ROLE_CHANGED_EVENT:
            connected = false;
            rx_armed = false;
            rx_done = false;
            tx_pending = false;
            ep_in = ep_out = nullptr;
            break;
        default:
            break;
    }
    return USB_SUCCESS;
}

// Never re-schedule from these (see link.hpp).
usb_error_t on_rx(usb_endpoint_t, usb_transfer_status_t status, size_t transferred,
                  usb_transfer_data_t*) {
    rx_armed = false;
    if (status) {
        ++st.rx_bad_status;
        st.last_rx_status = unsigned(status);
    } else {
        rx_len = transferred;
        rx_done = true;
        rx_done_at = usb_GetCycleCounter();
    }
    return USB_SUCCESS;
}

usb_error_t on_tx(usb_endpoint_t, usb_transfer_status_t status, size_t, usb_transfer_data_t*) {
    tx_pending = false;
    if (status) {
        ++st.tx_bad_status;
        st.last_tx_status = unsigned(status);
    }
    tx_done_at = usb_GetCycleCounter();
    return USB_SUCCESS;
}

// [clear] check, kept out of the packet loop (kb_Scan is slow).
bool clear_pressed() {
    kb_Scan();
    if (kb_IsDown(kb_KeyClear))
        user_cancel = true;
    return user_cancel;
}

bool start_usb();

void restart_usb() {
    show("link stuck: restarting USB");
    usb_Cleanup();
    connected = false;
    rx_armed = false;
    rx_done = false;
    tx_pending = false;
    ep_in = ep_out = nullptr;
    ++st.usb_restarts;
    start_usb();
}

bool wait_connected() {
    if (connected)
        return true;
    show("link down: waiting for host  [clear] gives up");
    unsigned n = 0;
    while (!connected) {
        usb_HandleEvents();
        if (!(++n & 255) && clear_pressed())
            return false;
    }
    ++st.reconnects;
    show("link up");
    return true;
}

// One request/reply exchange, as a small state machine so a page read can
// run in the background (prefetch) while the CPU computes:
//  - tx: header space (16 bytes) followed by tx_len payload bytes
//  - rx: header space followed by room for rx_cap payload bytes
// On success the reply header is in x.r and its payload at rx+16.
struct Xact {
    std::uint8_t op;
    unsigned vpn;
    std::uint16_t seq;
    std::uint8_t* tx;
    unsigned tx_len;
    std::uint8_t* rx;
    unsigned rx_cap;
    unsigned attempt;
    std::uint32_t t0;
    bool live;  // this attempt's transfers are scheduled
    proto::Header r;
};

void xact_begin(Xact& x, std::uint8_t op, unsigned vpn, std::uint8_t* tx, unsigned tx_len, std::uint8_t* rx,
                unsigned rx_cap) {
    x.op = op, x.vpn = vpn, x.tx = tx, x.tx_len = tx_len, x.rx = rx, x.rx_cap = rx_cap;
    x.seq = ++next_seq;
    x.attempt = 0;
    x.live = false;
    proto::make_header(tx, op, x.seq, vpn, tx + proto::hdr_size, tx_len);
    ++st.requests;
}

// Schedule this attempt's transfers (the link must be connected).
void xact_send(Xact& x) {
    if (x.attempt)
        ++st.retransmits;
    rx_done = false;
    if (!rx_armed) {
        const usb_error_t e = usb_ScheduleTransfer(ep_out, x.rx, proto::hdr_size + x.rx_cap, on_rx, nullptr);
        rx_armed = e == USB_SUCCESS;
        if (e) {
            ++st.sched_fail_rx;
            st.last_sched_err = unsigned(e);
        }
    }
    if (!tx_pending) {
        // A bulk transfer that is a multiple of the 64-byte packet size
        // only ends with a zero-length packet, which usbdrvce does not
        // send: the host's read waits for more, and the link deadlocks
        // (docs/m4.md). Send one pad byte instead; the header's length
        // tells the host where the payload ends.
        unsigned n = proto::hdr_size + x.tx_len;
        if (n % 64 == 0)
            ++n;
        const usb_error_t e = usb_ScheduleTransfer(ep_in, x.tx, n, on_tx, nullptr);
        tx_pending = e == USB_SUCCESS;
        if (e) {
            ++st.sched_fail_tx;
            st.last_sched_err = unsigned(e) | 0x100;
        }
    }
    x.t0 = usb_GetCycleCounter();
    x.live = true;
}

// End of a failed attempt: retransmit next time, restart USB every 10
// attempts, give up after max_attempts (returns false).
bool xact_retry(Xact& x) {
    x.live = false;
    ++x.attempt;
    if (x.attempt >= 3) {
        char msg[64];
        std::snprintf(msg, sizeof msg, "no reply: try %u tx%d rx%d c%d r%lu [clear]", x.attempt, int(tx_pending),
                      int(rx_armed), int(connected), (unsigned long)st.usb_restarts);
        show(msg);
    }
    // No reply for 10 attempts: seen after transfer errors that did not
    // disconnect the device (docs/m4.md). usbdrvce cannot cancel a
    // device-mode transfer, so restart the USB stack: the host sees an
    // unplug/replug, and the request is resent.
    if (x.attempt >= 10 && x.attempt % 10 == 0)
        restart_usb();
    if (x.attempt >= max_attempts) {
        ++st.gave_up;
        st.stuck_op = x.op, st.stuck_vpn = x.vpn, st.stuck_rx = unsigned(reinterpret_cast<std::uintptr_t>(x.rx));
        st.stuck_cap = x.rx_cap;
        return false;
    }
    return true;
}

// One step: 1 = done (x.r valid), 0 = in progress, -1 = gave up.
// Sends (or resends) when connected and nothing is scheduled; never blocks.
int xact_poll(Xact& x) {
    usb_HandleEvents();
    if (!connected) {
        x.live = false;  // a reconnect drops scheduled transfers
        return 0;
    }
    if (!x.live) {
        xact_send(x);
        return 0;
    }
    if (rx_done) {
        rx_done = false;
        const std::uint32_t t_check0 = usb_GetCycleCounter();
        proto::Header h;
        bool good = rx_len >= proto::hdr_size && proto::parse_header(x.rx, h) && h.op == (x.op | 0x20) &&
                    h.len <= x.rx_cap && rx_len == proto::hdr_size + h.len;
        if (good && h.seq != x.seq) {
            ++st.stale_replies;  // a late reply to an earlier retransmit
            good = false;
        } else if (good && h.len && (x.op != proto::read || verify_reads) &&
                   proto::crc16(x.rx + proto::hdr_size, h.len) != h.pcrc) {
            ++st.crc_errors;
            return xact_retry(x) ? 0 : -1;
        } else if (good && h.status == proto::bad_crc) {
            ++st.host_crc_errors;  // the host got our payload corrupted
            return xact_retry(x) ? 0 : -1;
        }
        if (good) {
            x.r = h;
            last_vpn = h.vpn;
            st.t_send += (tx_done_at - x.t0) >> 8;
            st.t_reply += (rx_done_at - tx_done_at) >> 8;
            st.t_check += (usb_GetCycleCounter() - t_check0) >> 8;
            return 1;
        }
        rx_armed = usb_ScheduleTransfer(ep_out, x.rx, proto::hdr_size + x.rx_cap, on_rx, nullptr) == USB_SUCCESS;
        return 0;
    }
    if (usb_GetCycleCounter() - x.t0 > reply_timeout)
        return xact_retry(x) ? 0 : -1;
    return 0;
}

// The background page read (prefetch), at most one.
Xact ax;
bool ax_busy;    // started, result not yet collected by the VM
int ax_result;   // 0 in progress, 1 done, -1 failed

// Run the background read to completion (before any other exchange: the
// protocol has one request outstanding at a time).
void drain() {
    if (!ax_busy || ax_result)
        return;
    unsigned n = 0;
    while (!ax_result) {
        if (!connected && !wait_connected()) {
            ax_result = -1;
            break;
        }
        ax_result = xact_poll(ax);
        if (!(++n & 255) && ax.attempt >= 3 && clear_pressed())
            ax_result = -1;
    }
    if (ax_result == 1 && !(ax.r.status == proto::ok && ax.r.len == vm::page_size))
        ax_result = -1;
}

// A blocking exchange (all but the background read).
bool transact(std::uint8_t op, unsigned vpn, std::uint8_t* tx, unsigned tx_len, std::uint8_t* rx,
              unsigned rx_cap, proto::Header& r) {
    drain();
    Xact x;
    xact_begin(x, op, vpn, tx, tx_len, rx, rx_cap);
    unsigned n = 0;
    for (;;) {
        if (!wait_connected())
            return false;
        const int res = xact_poll(x);
        if (res == 1) {
            r = x.r;
            return true;
        }
        if (res < 0)
            return false;
        if (!(++n & 255) && x.attempt >= 3 && clear_pressed())
            return false;
    }
}

}  // namespace detail

using namespace detail;

namespace detail {
bool start_usb() {
    return usb_Init(on_event, nullptr, &descriptors, USB_DEFAULT_INIT_FLAGS) == USB_SUCCESS;
}
}  // namespace detail

bool start(StatusFn status) {
    status_fn = status;
    user_cancel = false;
    st = {};
    return start_usb();
}

void stop() {
    usb_Cleanup();
}

unsigned hello() {
    proto::Header r;
    if (!transact(proto::hello, 0, tx_small, 0, rx_small, small_rx - proto::hdr_size, r) ||
        r.status != proto::ok)
        return 0;
    return r.vpn;
}

bool send_text(std::uint8_t op, const char* text, unsigned len) {
    if (len > sizeof text_buf - proto::hdr_size - 1)  // room for a pad byte
        len = sizeof text_buf - proto::hdr_size - 1;
    std::memcpy(text_buf + proto::hdr_size, text, len);
    proto::Header r;
    return transact(op, 0, text_buf, len, rx_small, small_rx - proto::hdr_size, r) &&
           r.status == proto::ok;
}

void set_verify_reads(bool on) {
    verify_reads = on;
}

bool cancelled() {
    return user_cancel;
}
const Stats& stats() {
    return st;
}
unsigned last_reply_vpn() {
    return last_vpn;
}

bool UsbStore::read_start(unsigned vpn, std::uint8_t* frame) {
    const std::uint32_t t0 = usb_GetCycleCounter();
    drain();
    st.t_start_drain += (usb_GetCycleCounter() - t0) >> 8;
    if (ax_busy)  // a finished read the VM has not collected: not ours to drop
        return false;
    alignas(4) static std::uint8_t tx_async[proto::hdr_size];
    xact_begin(ax, proto::read, vpn, tx_async, 0, frame - proto::hdr_size, vm::page_size);
    ax_busy = true;
    ax_result = 0;
    if (connected) {
        const std::uint32_t t1 = usb_GetCycleCounter();
        xact_send(ax);
        st.t_start_send += (usb_GetCycleCounter() - t1) >> 8;
    }
    return true;
}

int UsbStore::read_poll() {
    if (!ax_busy)
        return -1;
    // Called between compute kernels, so the idle case must be cheap: with no
    // USB interrupt pending (mpIntStat bit 13) only every 64th call goes on to
    // the timeout check. Up to 3 packets can wait in the FIFO (3 blocks); a
    // usb_HandleEvents call handles one.
    static unsigned idle;
    volatile std::uint8_t& int_stat_hi = *reinterpret_cast<volatile std::uint8_t*>(0xF00001);
    if (!ax_result && ax.live && connected && !(int_stat_hi & 0x20) && (++idle & 63))
        return 0;
    for (unsigned i = 0; i < 3 && !ax_result; ++i) {
        ax_result = xact_poll(ax);
        if (!(int_stat_hi & 0x20))
            break;
    }
    if (ax_result) {
        if (ax_result == 1 && !(ax.r.status == proto::ok && ax.r.len == vm::page_size))
            ax_result = -1;
    }
    if (ax_result)
        ax_busy = false;  // collected
    return ax_result;
}

int UsbStore::read_wait() {
    drain();
    return read_poll();
}

bool UsbStore::read(unsigned vpn, std::uint8_t* frame) {
    proto::Header r;
    return transact(proto::read, vpn, tx_small, 0, frame - proto::hdr_size, vm::page_size, r) &&
           r.status == proto::ok && r.len == vm::page_size;
}

bool UsbStore::write(unsigned vpn, std::uint8_t* frame) {
    proto::Header r;
    return transact(proto::write, vpn, frame - proto::hdr_size, vm::page_size, rx_small,
                    small_rx - proto::hdr_size, r) &&
           r.status == proto::ok;
}

}  // namespace link

std::uint32_t vm::cycles() {
    return usb_GetCycleCounter();
}
