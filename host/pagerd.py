#!/usr/bin/env python3
"""pagerd: the PC side of the ti84-vm page link. A dumb page server.

Holds one memory image in RAM and serves the calculator's page reads and
writes over USB (protocol: calc/vm/proto.hpp). It knows nothing about what
the image contains.

    host/pagerd.py --image model.img                 serve an image file
    host/pagerd.py --create-test 16 --save out.img   16 MB test image
                                                     (calc/vm/test_pattern.hpp)

Logs one CSV line per request (--log) and prints counters every few seconds.
'S' (stats) payloads from the calculator are appended to --stats-log.
On 'B' (bye) it saves the image (--save) and, with --exit-on-bye, exits; its
reply then carries vpn 1, which tells the calculator program to exit too
(otherwise the program keeps its text on screen until [clear]).
On SIGTERM/SIGINT it saves the image (--save) and exits, so a restarted
pagerd (--image SAVED) keeps the calculator's writes.

Testing (milestone 1, host/stress.py):
  --inject drop=0.01,corrupt=0.01,delay=0.002,dup=0.01,nak=0.01
      drop     no reply                    (calculator times out, retransmits)
      corrupt  flip one bit of the reply   (CRC check, retransmit)
      delay    reply after 1.5 s           (retransmit + stale reply)
      dup      send the reply twice        (stale reply)
      nak      R/W answered "bad CRC" without serving (retransmit)
  --stop-file F   answer the next 'S' with vpn=1 ("please stop") once F exists
Timing uses time.perf_counter_ns (monotonic): the WSL wall clock steps.
"""
import argparse
import binascii
import os
import random
import signal
import queue
import struct
import sys
import threading
import time

import usb.core
import usb.util

VID, PID = 0x1209, 0x0001
EP_IN, EP_OUT = 0x83, 0x01  # calc -> PC requests, PC -> calc replies (2 FIFO blocks each)
HDR = 16
PAGE = 4096
OK, BAD_REQUEST, OUT_OF_RANGE, BAD_CRC = 0, 1, 2, 3


def crc16(data: bytes) -> int:
    return binascii.crc_hqx(data, 0xFFFF)  # CRC-16/CCITT-FALSE


def make_header(op: int, status: int, seq: int, vpn: int, payload: bytes = b"") -> bytes:
    h = bytearray(b"VM")
    h += bytes([op, status])
    h += struct.pack("<H", seq)
    h += vpn.to_bytes(3, "little") + b"\0"
    h += struct.pack("<HH", len(payload), crc16(payload) if payload else 0xFFFF)
    h += struct.pack("<H", crc16(bytes(h)))
    return bytes(h)


def parse_header(h: bytes):
    if len(h) < HDR or h[:2] != b"VM" or crc16(h[:14]) != struct.unpack_from("<H", h, 14)[0]:
        return None
    op, status, seq = h[2], h[3], struct.unpack_from("<H", h, 4)[0]
    vpn = int.from_bytes(h[6:9], "little")
    length, pcrc = struct.unpack_from("<HH", h, 10)
    return op, status, seq, vpn, length, pcrc


def test_image(mb: int) -> bytearray:
    import numpy as np
    a = np.arange(mb << 20, dtype=np.uint32)
    b = a.view(np.uint8).reshape(-1, 4)
    pat = b[:, 0] ^ (b[:, 1] * np.uint8(3)) ^ (b[:, 2] * np.uint8(5)) ^ (b[:, 3] * np.uint8(7))
    return bytearray(pat.astype(np.uint8).tobytes())


class Device:
    def __init__(self):
        self.dev = None

    def open(self):
        if self.dev is not None:
            usb.util.dispose_resources(self.dev)
            self.dev = None
        while True:
            # bcdDevice 2.00 = the VM firmware (USBBENCH is 1.00, same VID:PID)
            dev = usb.core.find(idVendor=VID, idProduct=PID, bcdDevice=0x0200)
            if dev is not None:
                try:
                    try:
                        if dev.is_kernel_driver_active(0):
                            dev.detach_kernel_driver(0)
                    except (NotImplementedError, usb.core.USBError):
                        pass
                    # Configure only if needed: SET_CONFIGURATION makes usbdrvce
                    # flush the endpoints (docs/m0.md).
                    try:
                        cfg = dev.get_active_configuration()
                    except usb.core.USBError:
                        cfg = None
                    if cfg is None or cfg.bConfigurationValue != 1:
                        dev.set_configuration(1)
                    usb.util.claim_interface(dev, 0)
                    self.dev = dev
                    print("calculator connected", flush=True)
                    return
                except usb.core.USBError as e:
                    print(f"open failed: {e}; retrying", flush=True)
            time.sleep(0.5)

    def read(self, timeout_ms: int):
        return bytes(self.dev.read(EP_IN, HDR + PAGE + 64, timeout_ms))

    def start_reader(self) -> "queue.Queue":
        """Read requests in a thread with no timeout. A timed-out bulk read is
        cancelled and libusb drops the packets it already had, which split a
        request in two (seen in the M1 stress test), so never time out."""
        q = queue.Queue()

        def loop():
            while True:
                try:
                    q.put(self.read(0))
                except usb.core.USBError as e:
                    print(f"link lost ({e}); waiting for the calculator", flush=True)
                    time.sleep(0.5)
                    self.open()

        threading.Thread(target=loop, daemon=True).start()
        return q

    def write(self, data: bytes):
        dev = self.dev
        if dev is None:  # the reader thread is reopening
            raise usb.core.USBError("not connected")
        dev.write(EP_OUT, data, 2000)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--image", help="image file to serve (loaded into RAM)")
    src.add_argument("--create-test", type=int, metavar="MB", help="serve a fresh test-pattern image")
    ap.add_argument("--save", help="write the image here on 'B' (bye)")
    ap.add_argument("--log", help="per-request CSV: t_ms,op,vpn,status,service_us")
    ap.add_argument("--stats-log", help="append the calculator's 'S' payloads here")
    ap.add_argument("--exit-on-bye", action="store_true")
    ap.add_argument("--keep-screen", action="store_true",
                    help="with --exit-on-bye: let the calculator keep its text on screen until [clear]")
    ap.add_argument("--inject", default="", help="fault injection, e.g. drop=0.01,corrupt=0.01 (see above)")
    ap.add_argument("--stop-file", help="ask the calculator to stop once this file exists")
    ap.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()
    inject = {k: float(v) for k, v in (kv.split("=") for kv in a.inject.split(",") if kv)}
    unknown = set(inject) - {"drop", "corrupt", "delay", "dup", "nak"}
    if unknown:
        sys.exit(f"unknown --inject kinds: {unknown}")
    rng = random.Random(a.seed)
    injected = {k: 0 for k in inject}

    def roll(kind: str) -> bool:
        if inject.get(kind, 0) and rng.random() < inject[kind]:
            injected[kind] += 1
            return True
        return False

    stop = []
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))

    if a.image:
        with open(a.image, "rb") as f:
            image = bytearray(f.read())
    else:
        image = test_image(a.create_test)
    if len(image) % PAGE:
        image += bytes(PAGE - len(image) % PAGE)
    pages = len(image) // PAGE
    print(f"image: {len(image)} bytes, {pages} pages", flush=True)

    log = open(a.log, "w") if a.log else None
    if log:
        log.write("t_ms,op,vpn,status,service_us\n")
    counts = {}
    errors = 0
    t_start = time.perf_counter_ns()
    t_print = t_start

    def save():
        if a.save:
            tmp = a.save + ".tmp"
            with open(tmp, "wb") as f:
                f.write(image)
            os.replace(tmp, a.save)
            print(f"saved image to {a.save}", flush=True)

    def status_line():
        return (" ".join(f"{chr(k)}={v}" for k, v in sorted(counts.items())) + f" errors={errors}"
                + "".join(f" inj_{k}={v}" for k, v in injected.items()))

    dev = Device()
    dev.open()
    requests = dev.start_reader()
    while True:
        if stop:
            print("stopping: " + status_line(), flush=True)
            save()
            if log:
                log.close()
            return 0
        try:
            req = requests.get(timeout=0.5)
        except queue.Empty:
            req = None
        now = time.perf_counter_ns()
        if now - t_print > 5e9:
            t_print = now
            print(f"[{(now - t_start) / 1e9:7.1f} s] " + status_line(), flush=True)
        if req is None:
            continue

        t0 = time.perf_counter_ns()
        h = parse_header(req)
        if h is None:
            errors += 1
            print(f"bad header ({len(req)} bytes)", flush=True)
            continue
        op, _, seq, vpn, length, pcrc = h
        payload = req[HDR:HDR + length]
        reply_op = op | 0x20
        status, body = OK, b""
        data_op = op in (ord("R"), ord("W"))
        if data_op and roll("drop"):
            continue
        if data_op and roll("nak"):
            status = BAD_CRC
        elif len(payload) != length or (length and crc16(payload) != pcrc):
            status = BAD_CRC
            errors += 1
        elif op == ord("H"):
            vpn = pages
        elif op == ord("R"):
            if vpn < pages:
                body = bytes(image[vpn * PAGE:(vpn + 1) * PAGE])
            else:
                status = OUT_OF_RANGE
        elif op == ord("W"):
            if vpn < pages and length == PAGE:
                image[vpn * PAGE:(vpn + 1) * PAGE] = payload
            else:
                status = OUT_OF_RANGE
        elif op == ord("S"):
            if a.stop_file and os.path.exists(a.stop_file):
                vpn = 1
            text = payload.decode("ascii", "replace")
            print("--- calculator stats ---\n" + text.rstrip() + "\n------------------------", flush=True)
            if a.stats_log:
                with open(a.stats_log, "a") as f:
                    f.write(text)
        elif op == ord("B"):
            vpn = 1 if a.exit_on_bye and not a.keep_screen else 0  # 1: the calculator exits at once
        else:
            status = BAD_REQUEST
        reply = bytearray(make_header(reply_op, status, seq, vpn, body) + body)
        if data_op and roll("corrupt"):
            bit = rng.randrange(len(reply) * 8)
            reply[bit >> 3] ^= 1 << (bit & 7)
        if data_op and roll("delay"):
            time.sleep(1.5)
        try:
            dev.write(bytes(reply))
            if data_op and roll("dup"):
                dev.write(bytes(reply))
        except usb.core.USBError as e:
            print(f"reply failed ({e})", flush=True)
            continue
        counts[op] = counts.get(op, 0) + 1
        if log:
            log.write(f"{(t0 - t_start) / 1e6:.3f},{chr(op)},{vpn},{status},{(time.perf_counter_ns() - t0) / 1e3:.0f}\n")
        if op == ord("B"):
            print("bye: " + status_line(), flush=True)
            save()
            if log:
                log.flush()
            if a.exit_on_bye:
                return


if __name__ == "__main__":
    sys.exit(main())
