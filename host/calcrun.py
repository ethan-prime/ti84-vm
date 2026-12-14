#!/usr/bin/env python3
"""Send programs to the real calculator and start one, hands-free.

    host/calcrun.py calc/vmtest/bin/VMTEST.8xp            send + run VMTEST
    host/calcrun.py --quit-usb calc/vmtest/bin/VMTEST.8xp  first ask a running
                                                           USBBENCH to quit

Needs the calculator in TI-OS mode (0451:e008), attached to WSL by usbipd.
After a program exits, TI-OS rejects remote keys (DUSB error 0x01) until other
link traffic arrives; sending the files first clears that.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent


def lsusb_has(vid_pid: str) -> bool:
    try:
        out = subprocess.run(["lsusb"], capture_output=True, text=True, timeout=10).stdout
    except subprocess.TimeoutExpired:
        sys.exit("lsusb hung: the USB/IP attachment is wedged (see docs/m0.md)")
    return vid_pid in out


def wait_for(vid_pid: str, secs: float) -> bool:
    end = time.monotonic() + secs
    while time.monotonic() < end:
        if lsusb_has(vid_pid):
            return True
        time.sleep(1)
    return False


def quit_usbbench():
    import usb.core
    import usb.util
    d = usb.core.find(idVendor=0x1209, idProduct=0x0001)
    if d is None:
        return
    usb.util.claim_interface(d, 0)
    for ep in (0x02, 0x01):  # current and old USBBENCH layouts
        try:
            d.write(ep, b"Q" + bytes(7), 1000)
            return
        except usb.core.USBError:
            pass


def send(files):
    r = subprocess.run(["tilp", "-n", "-s", "--calc=TI84+CE", "--cable=DirectLink", *map(str, files)],
                       capture_output=True, text=True, timeout=300)
    sent = [ln.split("name=")[1].split(",")[0] for ln in (r.stdout + r.stderr).splitlines() if "name=" in ln]
    return sent


# Programs we have put on the calculator, so `run` can find NAME in the PRGM
# menu: a typed letter jumps to the FIRST program with that letter (picking
# VMBENCH instead of VMTEST once started the wrong program, and a resend while
# it ran hung WSL's vhci driver). Programs not sent by us would shift this.
STATE = HERE / ".calc_programs"


def known_programs() -> set[str]:
    return set(STATE.read_text().split()) if STATE.exists() else set()


def downs_for(name: str, programs: set[str]) -> int:
    same_letter = sorted(p for p in programs | {name} if p[0] == name[0])
    return same_letter.index(name)


def run(name: str, files, wait_device: str | None = None) -> bool:
    """Send the files and start NAME, once. Never resends after a failed
    start: the calculator may be running something, and a link transfer then
    can wedge the USB/IP attachment."""
    if not wait_for("0451:e008", 60):
        print("calculator not attached in TI-OS mode (0451:e008)", file=sys.stderr)
        return False
    time.sleep(6)  # let TI-OS and the usbip attach settle
    sent = send(files)
    print(f"sent: {', '.join(sent) or '(nothing?)'}", flush=True)
    programs = known_programs() | {Path(f).stem.upper() for f in files if str(f).lower().endswith(".8xp")}
    STATE.write_text("\n".join(sorted(programs)) + "\n")
    time.sleep(1)
    down = downs_for(name, programs)
    subprocess.run([sys.executable, str(HERE / "calckeys.py"), "run", name, "--down", str(down)],
                   capture_output=True)
    if wait_device is None or wait_for(wait_device, 25):
        return True
    print(f"{name} did not come up; not retrying (check the calculator screen)", flush=True)
    return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", help="files to send; the first .8xp is the program to run")
    ap.add_argument("--quit-usb", action="store_true", help="ask a running USBBENCH to quit first")
    ap.add_argument("--wait-device", default="1209:0001", help="USB id the program brings up ('' = don't wait)")
    a = ap.parse_args()
    if a.quit_usb and lsusb_has("1209:0001"):
        quit_usbbench()
    prog = next(Path(f) for f in a.files if f.lower().endswith(".8xp"))
    ok = run(prog.stem.upper(), a.files, a.wait_device or None)
    print("running" if ok else "FAILED to start", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
