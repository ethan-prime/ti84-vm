// link: the calculator side of the USB page link (usbdrvce device mode).
//
// One request is in flight at a time. Requests carry a sequence number and
// CRCs (proto.hpp); a request with no valid reply is retransmitted, and a
// lost connection is waited out (the user can press [clear] to give up).
//
// usbdrvce rules learned on hardware (docs/m0.md):
//  - A transfer callback re-schedules only when its status is 0. On a flush
//    (CANCELLED / NO_DEVICE / STALLED) usbdrvce retires transfers until the
//    endpoint queue is empty; re-scheduling there loops forever.
//  - Transfers move only inside usb_HandleEvents, one 64-byte packet per
//    FIFO interrupt, so waits spin on it and keep kb_Scan out of the loop.
//  - EP1 OUT (PC->calc, FIFO0+1) and EP3 IN (calc->PC, FIFO2+3) each get 2
//    FIFO blocks after the host configures us (docs/vm.md, hardware results).
#pragma once

#include <cstdint>

#include "proto.hpp"
#include "vm.hpp"

namespace link {

using StatusFn = void (*)(const char* msg);

struct Stats {
    std::uint32_t requests, retransmits, crc_errors, stale_replies, reconnects;
    std::uint32_t host_crc_errors;  // replies with status bad_crc (host saw a corrupt payload)
    std::uint32_t usb_restarts;     // usb_Cleanup + usb_Init after 10 failed attempts
    // stall diagnostics (docs/m4.md)
    std::uint32_t sched_fail_tx, sched_fail_rx;  // usb_ScheduleTransfer errors
    unsigned last_sched_err;                     // its last error code
    std::uint32_t rx_bad_status, tx_bad_status;  // callbacks with nonzero transfer status
    unsigned last_rx_status, last_tx_status;
    std::uint32_t gave_up;                       // requests abandoned after max attempts
    unsigned stuck_op, stuck_vpn, stuck_rx, stuck_cap;  // the last abandoned request
    // time per stage, in units of 256 CPU cycles, summed over requests:
    std::uint32_t t_send;   // request scheduled -> its IN transfer completed
    std::uint32_t t_reply;  // request sent -> reply transfer completed
    std::uint32_t t_check;  // header + payload CRC checks
    std::uint32_t t_start_drain, t_start_send;  // inside read_start
};

// usb_Init with our descriptors. status() is called (rarely) to show waits.
bool start(StatusFn status);
void stop();  // usb_Cleanup; must run before the program exits

// Wait for the host and say hello; returns the image size in pages, or 0 if
// the user gave up.
unsigned hello();

// Send a text payload (op 'S' stats) or 'B' (bye). Best effort.
bool send_text(std::uint8_t op, const char* text, unsigned len);

// Check page reads' payload CRC (3.8 ms per 4 KB page). Off by default: USB
// bulk packets carry a hardware CRC and are retried by the controllers, and
// ~240,000 page reads on hardware never failed this check (docs/m4.md). The
// header CRC is always checked.
void set_verify_reads(bool on);

// True once the user pressed [clear] during a wait.
bool cancelled();
const Stats& stats();
// vpn field of the last good reply (for 'S': 1 = the host asks us to stop).
unsigned last_reply_vpn();

class UsbStore final : public vm::Store {
public:
    explicit UsbStore(unsigned pages) : pages_(pages) {}
    bool read(unsigned vpn, std::uint8_t* frame) override;
    bool write(unsigned vpn, std::uint8_t* frame) override;
    bool read_start(unsigned vpn, std::uint8_t* frame) override;
    int read_poll() override;
    int read_wait() override;
    unsigned pages() override { return pages_; }

private:
    unsigned pages_;
};

}  // namespace link
