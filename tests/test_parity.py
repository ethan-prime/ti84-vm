#!/usr/bin/env python3
"""Bit-exact parity: calc/infer (C++, built natively) vs model/intref.py.

    .venv/bin/python tests/test_parity.py [--cfg w8g64|w4g32] [--gen N] [--batch B]

Feeds a prompt and N greedy tokens through both and requires every logit to be
identical. With --batch B the C++ side runs the prompt B tokens per
infer::forward call and has logits at the end of each batch; those positions
and every generated step are compared.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model.image import CFGS  # noqa: E402
from model.intref import IntGPT2  # noqa: E402
from model.quant import quantize_model  # noqa: E402
from model.weights import V, load  # noqa: E402

BIN = ROOT / "tests/native/run_gpt2"
PROMPT = [464, 7050, 9387, 790, 7679, 286, 262, 47385, 11, 530, 11241, 379, 257, 640, 11, 290]


def build():
    src = [ROOT / "tests/native/run_gpt2.cpp", ROOT / "calc/infer/gpt2.cpp"]
    if BIN.exists() and all(BIN.stat().st_mtime > s.stat().st_mtime for s in src + [ROOT / "calc/infer/gpt2.hpp"]):
        return
    subprocess.run(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-fsanitize=undefined",
                    "-fno-sanitize-recover", "-o", str(BIN), *map(str, src)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", choices=CFGS, default="w8g64")
    ap.add_argument("--gen", type=int, default=16)
    ap.add_argument("--batch", type=int, default=1)
    a = ap.parse_args()
    img = ROOT / f"models/gpt2-{a.cfg}.img"
    if not img.exists():
        sys.exit(f"build the image first: .venv/bin/python -m model.image --cfg {a.cfg} --out {img}")
    build()
    out = ROOT / f"models/parity-{a.cfg}.logits"
    t = time.time()
    r = subprocess.run([str(BIN), "-n", str(a.gen), "-b", str(a.batch), str(img), str(out), *map(str, PROMPT)],
                       capture_output=True, text=True, check=True)
    t_c = time.time() - t
    lines = r.stdout.splitlines()
    c_pos = [int(x) for x in lines[0].split()[1:]]
    c_tokens = [int(x) for x in lines[1].split()]
    c_logits = np.fromfile(out, dtype="<i4").reshape(-1, V)

    cfg = CFGS[a.cfg]
    model = IntGPT2(quantize_model(load(), cfg), cfg)
    py_logits, py_tokens = [], []
    for tok in PROMPT:
        lg = model.step(tok)
        py_logits.append(lg)
    nxt = int(np.argmax(py_logits[-1]))
    for _ in range(a.gen):
        py_tokens.append(nxt)
        lg = model.step(nxt)
        py_logits.append(lg)
        nxt = int(np.argmax(lg))
    py_tokens.append(nxt)
    py_logits = np.stack(py_logits)
    assert np.abs(py_logits).max() < 2 ** 31, "Python logits overflow int32"

    steps = len(py_logits)
    py_logits = py_logits[c_pos]
    same = [bool((c_logits[i] == py_logits[i]).all()) for i in range(len(c_pos))]
    print(f"{a.cfg}: {steps} steps (batch {a.batch}; compared at {len(c_pos)} positions), "
          f"C++ {t_c / steps * 1000:.0f} ms/token natively")
    print(f"tokens C++ {c_tokens}\ntokens py  {py_tokens}")
    if all(same) and c_tokens == py_tokens:
        print("PARITY OK: every compared logit is identical")
        return 0
    bad = same.index(False) if False in same else 0
    print(f"positions {c_pos}")
    diff = np.nonzero(c_logits[bad] != py_logits[bad])[0]
    print(f"PARITY FAILED at step {bad}: {len(diff)} logits differ, first {diff[:5]} "
          f"C++ {c_logits[bad][diff[:5]]} py {py_logits[bad][diff[:5]]}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
