#!/usr/bin/env python3
"""FIFO block-count experiment for the USB link (calc/usbbench 'F' command).

For each setting: start USBBENCH from the PC (host/calckeys.py), apply the
setting to FIFO1 (EP2 IN), dump the controller's EP/FIFO map and config
registers, measure read throughput and echo latency, then quit USBBENCH so the
next setting starts from usbdrvce's defaults. Stops at the first failure (a
hung calculator needs the reset button).
"""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import usb.core

sys.path.insert(0, str(Path(__file__).parent))
from usbbench import Calc, bench_echo, bench_read, cmd  # noqa: E402

HERE = Path(__file__).parent
# (label, blocks-1 or 0xFF for usbdrvce default, flags: 1 = map absorbed FIFOs, 2 = 1024-byte blocks)
SETTINGS = [
    ("default (1 block)", 0xFF, 0),
    ("2 blocks", 1, 0),
    ("2 blocks, mapped", 1, 1),
    ("3 blocks", 2, 0),
    ("3 blocks, mapped", 2, 1),
]


def wait_for(vid_pid: str, secs: float) -> bool:
    end = time.monotonic() + secs
    while time.monotonic() < end:
        if vid_pid in subprocess.run(["lsusb"], capture_output=True, text=True).stdout:
            return True
        time.sleep(1)
    return False


def start_usbbench():
    for attempt in range(3):
        if not wait_for("0451:e008", 30):
            sys.exit("calculator not attached in TI-OS mode (0451:e008)")
        time.sleep(6)  # let TI-OS and the usbip attach settle before pressing keys
        # After a program exits, TI-OS rejects remote keys (DUSB error 0x01)
        # until other link traffic arrives; a file send clears that, so resend.
        subprocess.run(["tilp", "-n", "-s", "--calc=TI84+CE", "--cable=DirectLink",
                        str(HERE.parent / "calc/usbbench/bin/USBBENCH.8xp")], capture_output=True, timeout=120)
        time.sleep(1)
        subprocess.run([sys.executable, str(HERE / "calckeys.py"), "run", "USBBENCH"], capture_output=True)
        if wait_for("1209:0001", 20):
            time.sleep(6)  # usbip re-attach
            return
        print(f"USBBENCH did not come up (attempt {attempt + 1}), retrying", flush=True)
    sys.exit("USBBENCH did not come up")


def fmt_regs(r: bytes) -> str:
    return f"epmap {r[0:4].hex()} fifomap {r[8:12].hex()} fifocfg {r[12:16].hex()}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--total", type=int, default=256 * 1024)
    ap.add_argument("--out", default=str(HERE.parent / "docs/m0/usb-fifo-exp.json"))
    ap.add_argument("--only", type=int, nargs="*", help="indices into the settings list")
    a = ap.parse_args()

    results = []
    for i, (label, n, flags) in enumerate(SETTINGS):
        if a.only and i not in a.only:
            continue
        start_usbbench()
        c = Calc()
        entry = {"setting": label, "n": n, "flags": flags}
        try:
            c.send(cmd("F", n, flags))
            regs = c.recv(16)
            entry["regs"] = regs.hex()
            print(f"{label:<20} {fmt_regs(regs)}", flush=True)
            entry["echo"] = bench_echo(c, 200)
            entry["read"] = [bench_read(c, s, a.total) for s in (4096, 16384)]
            r4, r16 = entry["read"]
            print(f"{'':<20} echo {entry['echo']['median_us']:.0f} us  read 4K {r4['KBps']:.1f} KB/s "
                  f"({r4['median_us']:.0f} us)  16K {r16['KBps']:.1f} KB/s", flush=True)
        except (usb.core.USBError, RuntimeError) as e:
            entry["error"] = str(e)
            print(f"{label:<20} FAILED: {e}", flush=True)
            results.append(entry)
            break
        results.append(entry)
        c.send(cmd("Q"))
        time.sleep(1)
    with open(a.out, "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
