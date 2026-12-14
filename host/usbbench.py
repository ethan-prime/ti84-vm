#!/usr/bin/env python3
"""Milestone-0 USB link benchmark: host side of calc/usbbench (USBBENCH).

Measures, against the calculator running USBBENCH:
  - round-trip latency of an 8-byte echo
  - read (calc -> PC) and write (PC -> calc) latency and throughput per
    request size, each request = command + data (+ ack for writes), i.e. what
    one demand-paged fault costs
  - whether the CPU can compute while an IN transfer is in flight

All timing uses time.perf_counter_ns (monotonic): the WSL wall clock steps.
Writes JSON next to the printed table (--out).
"""
import argparse
import json
import statistics
import struct
import sys
import time

import usb.core
import usb.util

VID, PID = 0x1209, 0x0001
EP_OUT, EP_IN = 0x02, 0x81  # EP2 OUT is on FIFO1, which can take 3 blocks
CPU_HZ = 48_000_000
TIMEOUT_MS = 5000


def cmd(op: str, a0: int = 0, a1: int = 0) -> bytes:
    return struct.pack("<cx", op.encode()) + a0.to_bytes(3, "little") + a1.to_bytes(3, "little")


def expected_buf(n: int) -> bytes:
    return bytes((i * 7 + (i >> 8)) & 0xFF for i in range(n))


class Calc:
    def __init__(self):
        dev = usb.core.find(idVendor=VID, idProduct=PID)
        if dev is None:
            sys.exit("USBBENCH device 1209:0001 not found (is USBBENCH running and attached to WSL?)")
        try:
            if dev.is_kernel_driver_active(0):
                dev.detach_kernel_driver(0)
        except (NotImplementedError, usb.core.USBError):
            pass
        # Configure only if needed: every SET_CONFIGURATION makes usbdrvce flush
        # the endpoints (cancelling the calculator's pending command read).
        try:
            cfg = dev.get_active_configuration()
        except usb.core.USBError:
            cfg = None
        if cfg is None or cfg.bConfigurationValue != 1:
            dev.set_configuration(1)
        usb.util.claim_interface(dev, 0)
        self.dev = dev
        # The calculator serves 'R' from the same 16 KB buffer that 'W' fills,
        # so track its contents (pattern from boot, then whatever was written).
        self.mirror = bytearray(expected_buf(16384))
        self.send(cmd("W", 16384))
        self.send(bytes(self.mirror))
        ack = self.recv(8)
        if ack[0:1] != b"W" or int.from_bytes(ack[5:8], "little") != 16384:
            raise RuntimeError(f"initial buffer write failed: {ack!r}")

    def send(self, data: bytes):
        self.dev.write(EP_OUT, data, TIMEOUT_MS)

    def recv(self, n: int) -> bytes:
        out = bytearray()
        while len(out) < n:
            out += self.dev.read(EP_IN, n - len(out), TIMEOUT_MS)
        return bytes(out)


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def bench_echo(c: Calc, n: int):
    rtts = []
    for i in range(n):
        m = cmd("E", i & 0xFFFFFF, 0x123456)
        t = time.perf_counter_ns()
        c.send(m)
        r = c.recv(8)
        rtts.append((time.perf_counter_ns() - t) / 1000)
        if r != m:
            raise RuntimeError(f"echo mismatch {r!r} != {m!r}")
    return {"n": n, "median_us": statistics.median(rtts), "p99_us": pct(rtts, 99), "min_us": min(rtts)}


def bench_read(c: Calc, size: int, total: int):
    want = bytes(c.mirror[:size])
    reps = max(8, total // size)
    lat = []
    t_all = time.perf_counter_ns()
    for _ in range(reps):
        t = time.perf_counter_ns()
        c.send(cmd("R", size))
        data = c.recv(size)
        lat.append((time.perf_counter_ns() - t) / 1000)
        if data != want:
            raise RuntimeError(f"read {size}: data mismatch")
    secs = (time.perf_counter_ns() - t_all) / 1e9
    c.send(cmd("S"))
    r_cycles, r_len = struct.unpack("<6I", c.recv(24))[4:]
    calc_us = r_cycles / CPU_HZ * 1e6
    return {"size": size, "reps": reps, "KBps": reps * size / secs / 1024,
            "median_us": statistics.median(lat), "p99_us": pct(lat, 99),
            "calc_us_last": calc_us, "calc_KBps_last": r_len / (calc_us / 1e6) / 1024 if calc_us else 0}


def bench_write(c: Calc, size: int, total: int):
    payload = bytes((i * 13 + 5) & 0xFF for i in range(size))
    want_sum = sum(payload) & 0xFFFFFF
    reps = max(8, total // size)
    lat = []
    t_all = time.perf_counter_ns()
    for _ in range(reps):
        t = time.perf_counter_ns()
        c.send(cmd("W", size))
        c.send(payload)
        ack = c.recv(8)
        lat.append((time.perf_counter_ns() - t) / 1000)
        s, n = int.from_bytes(ack[2:5], "little"), int.from_bytes(ack[5:8], "little")
        if ack[0:1] != b"W" or s != want_sum or n != size:
            raise RuntimeError(f"write {size}: bad ack sum={s:#x}/{want_sum:#x} n={n}")
        c.mirror[:size] = payload
    secs = (time.perf_counter_ns() - t_all) / 1e9
    return {"size": size, "reps": reps, "KBps": reps * size / secs / 1024,
            "median_us": statistics.median(lat), "p99_us": pct(lat, 99)}


def bench_overlap(c: Calc, size: int, k: int):
    c.send(cmd("C", size, k))
    c.recv(size)  # pure poll loop
    c.recv(size)  # with compute
    c.send(cmd("S"))
    xfer, calls, idle, poll, _, _ = struct.unpack("<6I", c.recv(24))
    # Fraction of the transfer's duration the CPU spent computing, and how much
    # the transfer slowed down because of it.
    return {"size": size, "k": k, "poll_ms": poll / CPU_HZ * 1e3, "xfer_ms": xfer / CPU_HZ * 1e3,
            "calls": calls, "idle_ms": idle / CPU_HZ * 1e3,
            "cpu_share": idle / xfer if xfer else 0.0, "xfer_slowdown": xfer / poll if poll else 0.0}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--total", type=int, default=1 << 20, help="bytes per size point")
    ap.add_argument("--echo", type=int, default=2000)
    ap.add_argument("--sizes", default="256,512,1024,2048,4096,8192,16384")
    ap.add_argument("--out", help="write results as JSON here")
    ap.add_argument("--label", default="", help="free-form note stored in the JSON (e.g. usbip)")
    ap.add_argument("--fifo", help="apply FIFO setting 'n,flags' first (calc 'F' command), e.g. 2,1 = 3 blocks mapped")
    ap.add_argument("--no-overlap", action="store_true", help="skip the compute-overlap test")
    ap.add_argument("--quit", action="store_true", help="tell USBBENCH to exit at the end")
    a = ap.parse_args()
    sizes = [int(s) for s in a.sizes.split(",")]

    c = Calc()
    fifo_regs = None
    if a.fifo:
        n, flags = (int(x) for x in a.fifo.split(","))
        c.send(cmd("F", n, flags))
        fifo_regs = c.recv(16).hex()
        print(f"FIFO setting {a.fifo}: regs {fifo_regs}")
    c.send(cmd("V"))
    raw = bytes(c.dev.read(EP_IN, 4096, TIMEOUT_MS))  # one transfer: u24 length + text
    n = int.from_bytes(raw[:3], "little")
    vmb = raw[3:3 + n].decode("ascii", "replace")
    print(vmb if vmb else "(no VMBENCH AppVar on the calculator: run VMBENCH first)")
    res = {"label": a.label, "fifo": a.fifo, "fifo_regs": fifo_regs, "vmbench": vmb, "echo": bench_echo(c, a.echo), "read": [], "write": [], "overlap": []}
    e = res["echo"]
    print(f"echo 8B RTT: median {e['median_us']:.0f} us  p99 {e['p99_us']:.0f} us  min {e['min_us']:.0f} us")
    print(f"{'size':>6} {'read KB/s':>10} {'rd med us':>10} {'calc us':>8} {'write KB/s':>11} {'wr med us':>10}")
    for s in sizes:
        r, w = bench_read(c, s, a.total), bench_write(c, s, a.total)
        res["read"].append(r)
        res["write"].append(w)
        print(f"{s:>6} {r['KBps']:>10.1f} {r['median_us']:>10.0f} {r['calc_us_last']:>8.0f} "
              f"{w['KBps']:>11.1f} {w['median_us']:>10.0f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    if a.no_overlap:
        return
    print(f"{'size':>6} {'k':>3} {'poll ms':>8} {'xfer ms':>8} {'calls':>6} {'cpu share':>9} {'slowdown':>8}")
    for s in (4096, 16384):
        for k in (1, 4, 16):
            try:
                o = bench_overlap(c, s, k)
            except usb.core.USBError as e:
                print(f"{s:>6} {k:>3} overlap test failed: {e}")
                res["overlap_error"] = f"size {s} k {k}: {e}"
                break
            res["overlap"].append(o)
            print(f"{s:>6} {k:>3} {o['poll_ms']:>8.2f} {o['xfer_ms']:>8.2f} {o['calls']:>6} "
                  f"{o['cpu_share']:>9.2f} {o['xfer_slowdown']:>8.2f}")
    if a.quit:
        c.send(cmd("Q"))
    if a.out and res["overlap"]:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
