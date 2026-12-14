"""Train the milestone-4 tiny model: GPT-2 architecture (2 layers, d=128,
2 heads, ff 512, ctx 256, GPT-2 vocabulary) on Pride and Prejudice, CPU only.
Saves HF-layout weights (Conv1D: (in, out)) to models/tiny/weights.npz.

    .venv/bin/python -m model.train_tiny --minutes 10
"""
import argparse
import math
import time

import numpy as np
import tiktoken
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .weights import ROOT

L, D, H, FF, V, CTX = 2, 128, 2, 512, 50257, 256


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln_1, self.ln_2 = nn.LayerNorm(D), nn.LayerNorm(D)
        self.c_attn_w = nn.Parameter(torch.randn(D, 3 * D) * 0.02)
        self.c_attn_b = nn.Parameter(torch.zeros(3 * D))
        self.c_proj_w = nn.Parameter(torch.randn(D, D) * 0.02 / math.sqrt(2 * L))
        self.c_proj_b = nn.Parameter(torch.zeros(D))
        self.fc_w = nn.Parameter(torch.randn(D, FF) * 0.02)
        self.fc_b = nn.Parameter(torch.zeros(FF))
        self.mp_w = nn.Parameter(torch.randn(FF, D) * 0.02 / math.sqrt(2 * L))
        self.mp_b = nn.Parameter(torch.zeros(D))

    def forward(self, x):
        B, T, _ = x.shape
        qkv = self.ln_1(x) @ self.c_attn_w + self.c_attn_b
        q, k, v = qkv.split(D, dim=2)
        q, k, v = (t.view(B, T, H, 64).transpose(1, 2) for t in (q, k, v))
        a = Fn.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, D)
        x = x + a @ self.c_proj_w + self.c_proj_b
        f = Fn.gelu(self.ln_2(x) @ self.fc_w + self.fc_b, approximate="tanh")
        return x + f @ self.mp_w + self.mp_b


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.wte = nn.Parameter(torch.randn(V, D) * 0.02)
        self.wpe = nn.Parameter(torch.randn(CTX, D) * 0.01)
        self.blocks = nn.ModuleList(Block() for _ in range(L))
        self.ln_f = nn.LayerNorm(D)

    def forward(self, idx):
        x = self.wte[idx] + self.wpe[: idx.shape[1]]
        for b in self.blocks:
            x = b(x)
        return self.ln_f(x) @ self.wte.T

    def export(self):
        g = lambda t: t.detach().numpy().astype(np.float32)
        w = {"wte.weight": g(self.wte), "wpe.weight": g(self.wpe),
             "ln_f.weight": g(self.ln_f.weight), "ln_f.bias": g(self.ln_f.bias)}
        for l, b in enumerate(self.blocks):
            p = f"h.{l}."
            w.update({p + "ln_1.weight": g(b.ln_1.weight), p + "ln_1.bias": g(b.ln_1.bias),
                      p + "ln_2.weight": g(b.ln_2.weight), p + "ln_2.bias": g(b.ln_2.bias),
                      p + "attn.c_attn.weight": g(b.c_attn_w), p + "attn.c_attn.bias": g(b.c_attn_b),
                      p + "attn.c_proj.weight": g(b.c_proj_w), p + "attn.c_proj.bias": g(b.c_proj_b),
                      p + "mlp.c_fc.weight": g(b.fc_w), p + "mlp.c_fc.bias": g(b.fc_b),
                      p + "mlp.c_proj.weight": g(b.mp_w), p + "mlp.c_proj.bias": g(b.mp_b)})
        return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=10)
    a = ap.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(12)
    text = (ROOT / "data/pg1342.txt").read_text(encoding="utf-8").replace("\r\n", "\n")
    text = text[text.index("It is a truth universally"):]
    ids = torch.tensor(tiktoken.get_encoding("gpt2").encode(text))
    n_val = 8192
    train, val = ids[:-n_val], ids[-n_val:]
    m = Tiny()
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=0.01)
    B, T = 16, 128
    t0, step = time.time(), 0
    while time.time() - t0 < a.minutes * 60:
        ix = torch.randint(len(train) - T - 1, (B,))
        x = torch.stack([train[i:i + T] for i in ix])
        y = torch.stack([train[i + 1:i + T + 1] for i in ix])
        loss = Fn.cross_entropy(m(x).view(-1, V), y.view(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
        if step % 100 == 0:
            with torch.no_grad():
                vx = val[: (len(val) // T) * T].view(-1, T)
                vl = Fn.cross_entropy(m(vx[:, :-1]).reshape(-1, V), vx[:, 1:].reshape(-1)).item()
            print(f"step {step} {time.time() - t0:5.0f}s train {loss.item():.3f} val {vl:.3f} (ppl {math.exp(vl):.0f})",
                  flush=True)
    np.savez(ROOT / "models/tiny/weights.npz", **m.export())
    print("saved models/tiny/weights.npz")


if __name__ == "__main__":
    main()
