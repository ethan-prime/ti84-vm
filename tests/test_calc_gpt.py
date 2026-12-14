#!/usr/bin/env python3
"""Milestone-4 parity on the real calculator: GPT2 (calc/gpt) runs an image's
test prompt through the VM; every step's (next token, logit hash) must equal
model/intref.py's.

    .venv/bin/python tests/test_calc_gpt.py --weights models/tiny/weights.npz \\
        --prompt "It is a truth universally" --gen 8 --out docs/m4/tiny-run1

Needs the calculator in TI-OS mode, attached to WSL (usbipd).
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model.image import CFGS, build_image  # noqa: E402
from model.intref import IntGPT2  # noqa: E402
from model.quant import quantize_model  # noqa: E402
from model.weights import load  # noqa: E402


def logit_hash(logits) -> int:
    h = 0x811C9DC5
    for v in (np.asarray(logits, dtype=np.int64) & 0xFFFFFFFF).tolist():
        h = ((h ^ v) * 0x01000193) & 0xFFFFFFFF
    return h


def expected(w, cfg, prompt, gen):
    model = IntGPT2(quantize_model(w, cfg), cfg)
    out, tok = [], prompt[0]
    for pos in range(len(prompt) + gen):
        lg = model.step(tok)
        nxt = int(np.argmax(lg))
        out.append((pos, tok, nxt, logit_hash(lg)))
        tok = prompt[pos + 1] if pos + 1 < len(prompt) else nxt
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default=None, help="default: GPT-2 small")
    ap.add_argument("--cfg", choices=CFGS, default="w8g64")
    ap.add_argument("--prompt", default="It is a truth universally")
    ap.add_argument("--gen", type=int, default=8)
    ap.add_argument("--out", required=True)
    ap.add_argument("--timeout-min", type=float, default=120)
    ap.add_argument("--no-deploy", action="store_true", help="GPT2 is already running")
    ap.add_argument("--text", action="store_true",
                    help="store the prompt as text: the calculator tokenizes it (checked against tiktoken) and "
                         "generates up to --gen tokens or until --limit-s; steps are checked against the native "
                         "C++ oracle (tests/native/run_gpt2, bit-exact with intref)")
    ap.add_argument("--limit-s", type=int, default=0, help="with --text: time limit for the whole run")
    ap.add_argument("--keep-screen", action="store_true",
                    help="leave the text on the calculator screen (it then needs [clear] before the next deploy)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    prompt = enc.encode(a.prompt)
    w = load(a.weights) if a.weights else load()
    cfg = CFGS[a.cfg]
    img = out / "image.img"
    if a.text:
        img.write_bytes(build_image(w, cfg, prompt_text=a.prompt, max_gen=a.gen, limit_s=a.limit_s))
    else:
        img.write_bytes(build_image(w, cfg, prompt, a.gen))
    print(f"image {img.stat().st_size / 2**20:.1f} MB, prompt {prompt}", flush=True)
    if not a.text:
        want = expected(w, cfg, prompt, a.gen)
        print("expected: " + " ".join(str(n) for _, _, n, _ in want), flush=True)

    if not a.no_deploy:
        r = subprocess.run([sys.executable, str(ROOT / "host/calcrun.py"), str(ROOT / "calc/gpt/bin/GPT2.8xp")],
                           capture_output=True, text=True)
        print(" / ".join(ln for ln in r.stdout.splitlines() if "INFO" not in ln), flush=True)
        if r.returncode:
            sys.exit("GPT2 did not start")
    stats = out / "stats.txt"
    stats.unlink(missing_ok=True)
    t0 = time.monotonic()
    p = subprocess.run([sys.executable, "-u", str(ROOT / "host/pagerd.py"), "--image", str(img), "--stats-log",
                        str(stats), "--log", str(out / "timeline.csv"), "--exit-on-bye"] + (["--keep-screen"] if a.keep_screen else []),
                       stdout=open(out / "pagerd.log", "w"), stderr=subprocess.STDOUT, timeout=a.timeout_min * 60)
    wall = time.monotonic() - t0
    text = stats.read_text() if stats.exists() else ""
    got = [tuple(int(x, 16) if k == "hash" else int(x) for k, x in zip(("pos", "tok", "next", "hash"), m))
           for m in re.findall(r"step (\d+) tok (\d+) next (\d+) hash ([0-9A-F]+)", text)]
    secs = [int(s) for s in re.findall(r"^step .* sec (\d+)", text, re.M)]
    ids_ok = True
    if a.text:
        m = re.search(r"^prompt ids ([\d ]+?) sec", text, re.M)
        calc_ids = [int(x) for x in m.group(1).split()] if m else None
        ids_ok = calc_ids == prompt
        print(f"calculator BPE: {calc_ids} {'== tiktoken' if ids_ok else f'!= tiktoken {prompt}'}")
        n_steps = len(got)
        r = subprocess.run([str(ROOT / "tests/native/run_gpt2"), "-n", str(max(n_steps - 1, 1)), "-b", "1", "-s", "0",
                            str(img), "/dev/null", *map(str, prompt)], capture_output=True, text=True, check=True)
        want = [tuple(int(x, 16) if i == 3 else int(x) for i, x in enumerate(m))
                for m in re.findall(r"step (\d+) tok (\d+) next (\d+) hash ([0-9A-F]+)", r.stdout)][:n_steps]
    # The calculator runs the prompt in batches and reports a step only where
    # it runs the head: the last prompt token, then every generated token.
    want = [x for x in want if x[0] >= len(prompt) - 1]
    ok = ids_ok and len(got) == len(want) and len(got) > 0 and all(g == tuple(x) for g, x in zip(got, want))
    for (pos, tok, nxt, hh), g in zip(want, got + [None] * (len(want) - len(got))):
        mark = "ok" if g == (pos, tok, nxt, hh) else f"MISMATCH calc={g}"
        print(f"pos {pos:3d} tok {tok:5d} -> {nxt:5d} hash {hh:08X}  {mark}")
    res = {"ok": ok, "steps": len(want), "steps_reported": len(got), "prompt": a.prompt, "gen": a.gen,
           "weights": a.weights or "gpt2", "cfg": a.cfg, "sec_per_step": secs, "wall_s": round(wall),
           "pagerd_rc": p.returncode, "vm": re.findall(r"^vm .*$", text, re.M),
           "passes": re.findall(r"pass (\d+) pos (\d+) drafted (\d+) kept (\d+) sec (\d+)", text),
           "generated": re.findall(r"^generated .*$", text, re.M),
           "batches": re.findall(r"batch pos (\d+)-(\d+) sec (\d+)", text),
           "layout": re.findall(r"^layout .*$", text, re.M),
           "text": enc.decode([n for _, _, n, _ in want])}
    (out / "result.json").write_text(json.dumps(res, indent=2) + "\n")
    img.unlink()  # large; rebuildable
    print("text:", repr(res["text"]))
    print("CALC PARITY OK" if ok else "CALC PARITY FAILED", json.dumps({k: res[k] for k in ("sec_per_step", "vm")}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
