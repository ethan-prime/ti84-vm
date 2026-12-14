#!/usr/bin/env python3
"""Check an image saved by pagerd after a VMTEST run (calc/vmtest).

Outside the write window every byte must still be the test pattern. Inside
it, every 64-byte cell must be entirely the pattern or entirely the written
value (pattern ^ 0xA5), and the number of written cells must match what the
calculator reported (window_base=... line of its stats, from --stats-log).
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from pagerd import test_image  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image")
    ap.add_argument("stats", help="stats log written by pagerd --stats-log")
    a = ap.parse_args()

    text = Path(a.stats).read_text()
    m = re.findall(r"window_base=(\d+) window_pages=(\d+) cell=(\d+) cells_written=(\d+) errors=(\d+)", text)
    if not m:
        sys.exit("no window_base=... line in the stats log")
    base, pages, cell, written, calc_errors = (int(x) for x in m[-1])

    img = np.frombuffer(Path(a.image).read_bytes(), dtype=np.uint8)
    pat = np.frombuffer(bytes(test_image(len(img) >> 20)), dtype=np.uint8)
    if len(pat) != len(img):
        sys.exit(f"image size {len(img)} is not a whole number of MB")
    end = base + pages * 4096
    outside_bad = int(np.count_nonzero(img[:base] != pat[:base]) + np.count_nonzero(img[end:] != pat[end:]))

    win, wpat = img[base:end].reshape(-1, cell), pat[base:end].reshape(-1, cell)
    is_pat = (win == wpat).all(axis=1)
    is_written = (win == (wpat ^ 0xA5)).all(axis=1)
    mixed = int(np.count_nonzero(~(is_pat | is_written)))
    n_written = int(np.count_nonzero(is_written))

    print(f"outside window: {outside_bad} bad bytes")
    print(f"window: {n_written} written cells (calculator says {written}), {mixed} mixed/corrupt cells")
    print(f"calculator-side check errors: {calc_errors}")
    ok = outside_bad == 0 and mixed == 0 and n_written == written and calc_errors == 0
    print("VERIFY OK" if ok else "VERIFY FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
