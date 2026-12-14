"""GPT-2 small in float64 numpy, one token at a time with a KV cache, the
same order of work the calculator does. The quality baseline for intref."""
import numpy as np

from .weights import dims


def gelu(x):  # GPT-2's tanh approximation ("gelu_new")
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


def layernorm(x, g, b, eps=1e-5):
    m = x.mean()
    v = ((x - m) ** 2).mean()
    return (x - m) / np.sqrt(v + eps) * g + b


class FloatGPT2:
    def __init__(self, w):
        self.w = {k: v.astype(np.float64) for k, v in w.items()}
        self.d = dims(w)
        self.reset()

    def reset(self):
        self.k = [[] for _ in range(self.d["L"])]
        self.v = [[] for _ in range(self.d["L"])]
        self.pos = 0
        self.trace = {}

    def step(self, tok: int, trace=False) -> np.ndarray:
        w = self.w
        D, H, DH, L = (self.d[k] for k in ("D", "H", "DH", "L"))
        h = w["wte.weight"][tok] + w["wpe.weight"][self.pos]
        tr = {"h0": h.copy()} if trace else None
        for l in range(L):
            p = f"h.{l}."
            u = layernorm(h, w[p + "ln_1.weight"], w[p + "ln_1.bias"])
            qkv = u @ w[p + "attn.c_attn.weight"] + w[p + "attn.c_attn.bias"]
            q, k, v = qkv[:D], qkv[D:2 * D], qkv[2 * D:]
            self.k[l].append(k)
            self.v[l].append(v)
            K = np.stack(self.k[l]).reshape(-1, H, DH)
            Vv = np.stack(self.v[l]).reshape(-1, H, DH)
            qh = q.reshape(H, DH)
            s = np.einsum("hd,thd->ht", qh, K) / np.sqrt(DH)
            s = np.exp(s - s.max(axis=1, keepdims=True))
            s /= s.sum(axis=1, keepdims=True)
            o = np.einsum("ht,thd->hd", s, Vv).reshape(D)
            a = o @ w[p + "attn.c_proj.weight"] + w[p + "attn.c_proj.bias"]
            h = h + a
            u2 = layernorm(h, w[p + "ln_2.weight"], w[p + "ln_2.bias"])
            f = u2 @ w[p + "mlp.c_fc.weight"] + w[p + "mlp.c_fc.bias"]
            g = gelu(f)
            m = g @ w[p + "mlp.c_proj.weight"] + w[p + "mlp.c_proj.bias"]
            h = h + m
            if trace:
                tr[f"l{l}"] = dict(u=u, q=q, k=k, v=v, o=o, a=a, u2=u2, f=f, g=g, m=m, h=h.copy())
        uf = layernorm(h, w["ln_f.weight"], w["ln_f.bias"])
        logits = uf @ w["wte.weight"].T
        if trace:
            tr["uf"] = uf
            self.trace = tr
        self.pos += 1
        return logits
