#!/usr/bin/env python3
"""Milestone-1 link stress test: LNKSTRES on the calculator against pagerd.

    host/stress.py --minutes 120 --out docs/m1/run1

1. Sends LNKSTRES to the calculator and starts it (host/calcrun.py).
2. Runs pagerd with fault injection (--inject) on a 16 MB test image.
3. Chaos on a schedule:
   - restart: SIGTERM pagerd (it saves the image), wait 2-10 s, start a new
     one on the saved image. The calculator retransmits meanwhile.
   - detach: usbipd detach of the calculator from WSL; usbipd's auto-attach
     loop attaches it again. To the calculator this is the host going away.
   Physical unplugs can be done by hand at any time during the run.
4. At the end touches the stop file; the calculator stops at its next
   report and sends its version table; pagerd saves the image and exits.
5. Checks every page of the saved image: window pages must hold
   pattern ^ version, all others the pattern.

Writes OUT/summary.json, OUT/pagerd.log, OUT/stats.txt, OUT/events.log.
"""
import argparse
import json
import random
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
USBIPD = "/mnt/c/Program Files/usbipd-win/usbipd.exe"
PAGE = 4096


def log_event(out: Path, msg: str):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(out / "events.log", "a") as f:
        f.write(line + "\n")


def start_pagerd(out: Path, a, first: bool):
    src = ["--create-test", "16"] if first else ["--image", str(out / "image.img")]
    cmd = [sys.executable, "-u", str(HERE / "pagerd.py"), *src, "--save", str(out / "image.img"),
           "--stats-log", str(out / "stats.txt"), "--stop-file", str(out / "STOP"), "--exit-on-bye"]
    if a.inject:
        cmd += ["--inject", a.inject]
    f = open(out / "pagerd.log", "a")
    f.write(f"=== start {' '.join(cmd[2:])}\n")
    f.flush()
    return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)


def stop_pagerd(p: subprocess.Popen, timeout=30) -> int:
    p.send_signal(signal.SIGTERM)
    try:
        return p.wait(timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        return p.wait()


def verify(out: Path) -> dict:
    text = (out / "stats.txt").read_text()
    m = re.findall(r"window_vpn=(\d+) versions=([0-9A-F]+)", text)
    if not m:
        return {"ok": False, "reason": "no version table in the final report"}
    window_vpn, hexv = int(m[-1][0]), m[-1][1]
    versions = bytes.fromhex(hexv)
    sys.path.insert(0, str(HERE))
    from pagerd import test_image
    img = np.frombuffer((out / "image.img").read_bytes(), dtype=np.uint8)
    pat = np.frombuffer(bytes(test_image(len(img) >> 20)), dtype=np.uint8)
    want = pat.copy()
    for i, v in enumerate(versions):
        s = (window_vpn + i) * PAGE
        want[s:s + PAGE] ^= v
    bad = np.nonzero((img != want).reshape(-1, PAGE).any(axis=1))[0]
    last = re.findall(r"^t=.*$", text, re.M)[-1]
    calc = dict(kv.split("=") for kv in last.split())
    return {"ok": len(bad) == 0 and calc.get("bad_pages") == "0" and calc.get("failed_ops") == "0",
            "bad_image_pages": [int(x) for x in bad[:20]], "n_bad_image_pages": int(len(bad)),
            "pages_written_at_least_once": int(sum(1 for v in versions if v)), "calc": calc}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=120)
    ap.add_argument("--out", required=True)
    ap.add_argument("--inject", default="drop=0.005,corrupt=0.005,delay=0.001,dup=0.005,nak=0.005")
    ap.add_argument("--restart-every", type=float, default=15, help="minutes between pagerd restarts (0 = off)")
    ap.add_argument("--detach-every", type=float, default=20, help="minutes between usbipd detaches (0 = off)")
    ap.add_argument("--no-deploy", action="store_true", help="LNKSTRES is already running")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in ("STOP", "stats.txt", "events.log", "pagerd.log", "image.img"):
        (out / f).unlink(missing_ok=True)

    if not a.no_deploy:
        r = subprocess.run([sys.executable, str(HERE / "calcrun.py"), str(HERE.parent / "calc/lnkstres/bin/LNKSTRES.8xp")],
                           capture_output=True, text=True)
        log_event(out, "deploy: " + " / ".join(ln for ln in r.stdout.splitlines() if "INFO" not in ln))
        if r.returncode:
            sys.exit("LNKSTRES did not start")

    t0 = time.monotonic()
    end = t0 + a.minutes * 60
    rnd = random.Random()
    nxt = lambda every: time.monotonic() + every * 60 * rnd.uniform(0.7, 1.3) if every else float("inf")
    next_restart, next_detach = nxt(a.restart_every), nxt(a.detach_every)
    events = {"restart": 0, "detach": 0}
    p = start_pagerd(out, a, first=True)
    log_event(out, f"pagerd started (pid {p.pid}), running {a.minutes} min")
    stop_sent = False
    deadline = end + 600
    while True:
        time.sleep(1)
        now = time.monotonic()
        rc = p.poll()
        if rc is not None:
            if stop_sent:
                log_event(out, f"pagerd exited after bye (rc {rc})")
                break
            log_event(out, f"pagerd died unexpectedly (rc {rc}); restarting")
            p = start_pagerd(out, a, first=not (out / "image.img").exists())
            continue
        if (out / "STOP").exists() and not stop_sent:  # stopped early by hand
            stop_sent = True
            log_event(out, "STOP file appeared; waiting for the calculator's next report")
        if now >= end and not stop_sent:
            (out / "STOP").touch()
            stop_sent = True
            log_event(out, "stop requested; waiting for the calculator's next report")
        if now > deadline:
            log_event(out, "no bye within 10 min of the stop request; stopping pagerd")
            stop_pagerd(p)
            break
        if stop_sent:
            continue
        if now >= next_restart:
            rc = stop_pagerd(p)
            down = rnd.uniform(2, 10)
            log_event(out, f"restart: pagerd stopped (rc {rc}); down for {down:.1f} s")
            time.sleep(down)
            p = start_pagerd(out, a, first=False)
            events["restart"] += 1
            next_restart = nxt(a.restart_every)
        elif now >= next_detach:
            r = subprocess.run([USBIPD, "detach", "--busid", "1-7"], capture_output=True, text=True, timeout=60)
            log_event(out, f"detach: rc {r.returncode} {(r.stdout + r.stderr).strip()[:100]}")
            events["detach"] += 1
            next_detach = nxt(a.detach_every)

    res = verify(out)
    res.update({"minutes": round((time.monotonic() - t0) / 60, 1), "inject": a.inject, "events": events})
    tail = [ln for ln in (out / "pagerd.log").read_text().splitlines() if ln.startswith(("bye:", "stopping:"))]
    res["pagerd_counters"] = tail
    (out / "summary.json").write_text(json.dumps(res, indent=2) + "\n")
    log_event(out, ("STRESS OK" if res["ok"] else "STRESS FAILED") + " " + json.dumps(res["calc"] if "calc" in res else res))
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
