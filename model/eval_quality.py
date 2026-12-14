"""Quality of integer configurations vs float GPT-2 on Pride and Prejudice
(data/pg1342.txt): perplexity, top-1 agreement with float, mean KL(float||int).

    .venv/bin/python -m model.eval_quality --out docs/m3/quality.json
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .float_ref import FloatGPT2
from .intref import IntGPT2
from .quant import QCfg, quantize_model
from .weights import ROOT, load

CONFIGS = {
    "w8row-a768": QCfg(wbits=8, wgroup=0, agroup=768),
    "w8row-a64": QCfg(wbits=8, wgroup=0, agroup=64),
    "w8g64-a64": QCfg(wbits=8, wgroup=64, agroup=64),
    "w4g64-a64-head8": QCfg(wbits=4, wgroup=64, agroup=64, head_bits=8, head_group=0),
    "w4g64-a64-head4": QCfg(wbits=4, wgroup=64, agroup=64),
    "w4g32-a32-head8": QCfg(wbits=4, wgroup=32, agroup=32, head_bits=8, head_group=0),
    "w4g128-a64-head8": QCfg(wbits=4, wgroup=128, agroup=64, head_bits=8, head_group=0),
    "w4g64-a64-head8-clip": QCfg(wbits=4, wgroup=64, agroup=64, head_bits=8, head_group=0, clip=True),
    "w4g32-a32-head8-clip": QCfg(wbits=4, wgroup=32, agroup=32, head_bits=8, head_group=0, clip=True),
    "w8row-a64-clip": QCfg(wbits=8, wgroup=0, agroup=64, clip=True),
    "w8g64-a64-headrow": QCfg(wbits=8, wgroup=64, agroup=64, head_group=0),
}


def passages(n_tok=512, n_pass=3):
    import tiktoken
    encode = tiktoken.get_encoding("gpt2").encode
    text = (ROOT / "data" / "pg1342.txt").read_text(encoding="utf-8")
    starts = ["It is a truth universally", "Elizabeth, having rather expected", "CHAPTER XX."]
    out = []
    for s in starts[:n_pass]:
        i = text.index(s)
        ids = encode(text[i:i + 6 * n_tok].replace("\r\n", "\n"))
        out.append(ids[:n_tok])
    return out


def log_softmax(x):
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


def run(name):
    w = load()
    ps = passages()
    if name == "float":
        model = FloatGPT2(w)
        to_logits = lambda t: model.step(t)
    else:
        cfg = CONFIGS[name]
        model = IntGPT2(quantize_model(w, cfg), cfg)
        to_logits = lambda t: model.step(t) / 65536.0
    lps = []
    t0 = time.time()
    for ids in ps:
        model.reset()
        lp = [log_softmax(to_logits(t)) for t in ids]
        lps.append(np.stack(lp))
    return name, lps, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs/m3/quality.json"))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    names = ["float"] + (a.only or list(CONFIGS))
    with ProcessPoolExecutor(len(names)) as ex:
        res = {n: (lps, t) for n, lps, t in ex.map(run, names)}
    ps = passages()
    fl = res["float"][0]
    report = {}
    for n, (lps, t) in res.items():
        nll = np.mean([-lp[np.arange(len(ids) - 1), ids[1:]].mean() for lp, ids in zip(lps, ps)])
        agree = np.mean([(lp.argmax(1) == f.argmax(1)).mean() for lp, f in zip(lps, fl)])
        kl = np.mean([(np.exp(f) * (f - lp)).sum(1).mean() for lp, f in zip(lps, fl)])
        report[n] = {"ppl": round(float(np.exp(nll)), 3), "top1_agree_float": round(float(agree), 4),
                     "kl_from_float": round(float(kl), 5), "sec_per_token_pc": round(t / sum(map(len, ps)), 3)}
        print(f"{n:20s} ppl {report[n]['ppl']:8.3f}  top1=float {agree:.3f}  KL {kl:.4f}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
