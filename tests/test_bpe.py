#!/usr/bin/env python3
"""The calculator's BPE encoder (calc/infer/bpe.cpp) against tiktoken, natively.

    .venv/bin/python tests/test_bpe.py
"""
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model.image import CFGS, build_image  # noqa: E402
from model.weights import load  # noqa: E402

BIN = ROOT / "tests/native/run_bpe"


def main():
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    src = [ROOT / "tests/native/run_bpe.cpp", ROOT / "calc/infer/bpe.cpp", ROOT / "calc/infer/gpt2.cpp"]
    subprocess.run(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-fsanitize=undefined,address",
                    "-o", str(BIN), *map(str, src)], check=True)
    img = ROOT / "tests/native/bpe-test.img"
    if not img.exists():
        img.write_bytes(build_image(load(str(ROOT / "models/tiny/weights.npz")), CFGS["w8g64"],
                                    prompt_text="x", max_gen=1, limit_s=1))
    texts = ["The meaning of life is to", "It is a truth universally acknowledged", "Hello, world!",
             "don't you'll we've I'm they're she'd it's", "  leading spaces", "trailing spaces   ",
             "tabs\tand\nnewlines\n\n  end", "numbers 12345 and 3.14159, 1,000,000", "x=y+z*(a-b)/c; // ok?!",
             "ALL CAPS WORDS AND MiXeD cAsE", "a  b   c    d", "'quoted' \"double\" (paren) [brack]",
             "e-mail: someone@example.com http://x.y/z?q=1", "", " ", "\n", "!!!???...", "''s", "x'S x'LL"]
    rnd = random.Random(1)
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;:'\"!?-()\n\t$%&*/"
    words = ("the of and to in is that for it as with was on be at by this had not are but from or have an they "
             "which one you were her all she there would their we him been has when who will more no if out "
             "so said what up its about into than them can only other new some could time these two may then "
             "do first any my now such like our over man me even most made after also did many before must "
             "through back years where much your way well down should because each just those people Mr how "
             "too little state good very make world still own see men work long get here between both life "
             "being under never day same another know while last might us great old year off come since against "
             "go came right used take three").split()
    for _ in range(300):
        if rnd.random() < 0.5:
            texts.append("".join(rnd.choice(alphabet) for _ in range(rnd.randint(1, 60))))
        else:
            texts.append(" ".join(rnd.choice(words) for _ in range(rnd.randint(1, 15))) + rnd.choice(["", ".", "!", "\n"]))
    inp = "".join(t.replace("\n", "\x01") + "\n" for t in texts)
    r = subprocess.run([str(BIN), str(img)], input=inp.encode(), capture_output=True, check=True)
    got = [[int(x) for x in ln.split()] for ln in r.stdout.decode().split("\n")[:len(texts)]]
    bad = 0
    for t, g in zip(texts, got):
        want = enc.encode(t)
        if g != want:
            bad += 1
            if bad <= 10:
                print(f"MISMATCH {t!r}\n  calc {g}\n  tiktoken {want}")
    print(f"{len(texts) - bad}/{len(texts)} identical")
    print("BPE OK" if bad == 0 else "BPE FAILED")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
