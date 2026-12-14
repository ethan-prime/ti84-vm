"""Integer-only GPT-2 forward pass: the bit-exact oracle for the calculator.

Every operation is defined on integers (numpy int64, Python ints). The
calculator must reproduce each one exactly; docs/m3.md states them in prose.
Shifts are arithmetic (floor). shr_round(v, n) = (v + 2^(n-1)) >> n for n > 0,
v << -n for n <= 0. Division is floor division of non-negative numbers
unless noted.
"""
import numpy as np

from . import luts
from .quant import QCfg, QMat
from .weights import DH

QMAX_A = 127
SA_SPAN = 12


def shr_round(v, n):
    """Rounding arithmetic right shift; n may be an array or <= 0."""
    v = np.asarray(v, dtype=np.int64)
    n = np.asarray(n, dtype=np.int64)
    pos = np.maximum(n, 0)
    neg = np.maximum(-n, 0)
    r = np.where(n > 0, (v + (np.int64(1) << np.maximum(pos - 1, 0))) >> pos, v << neg)
    return r


def bitlen(x):
    """Number of bits of non-negative ints (0 -> 0)."""
    x = np.asarray(x, dtype=np.int64)
    out = np.zeros(x.shape, dtype=np.int64)
    y = x.copy()
    for s in (32, 16, 8, 4, 2, 1):
        big = y >= (np.int64(1) << s)
        out += np.where(big, s, 0)
        y = np.where(big, y >> s, y)
    return out + (y > 0)


def quant_act(x: np.ndarray, group: int):
    """Q16 int vector -> (int8 values, per-group exponent sa): x ~ q * 2^sa.
    sa = max(bitlen(max|x| in group) - 7, sa_top - SA_SPAN), where sa_top is
    the largest of the vector's groups; the floor bounds the shifts in
    linear() (int64) and only coarsens groups 2^12 times smaller than the
    largest. q = clamp(shr_round(x, sa), +-127)."""
    xg = x.reshape(-1, group)
    amax = np.abs(xg).max(axis=1)
    sa = bitlen(amax) - 7
    sa = np.maximum(sa, sa.max() - SA_SPAN)
    q = np.clip(shr_round(xg, sa[:, None]), -QMAX_A, QMAX_A)
    return q.reshape(-1), sa


GUARD = 3  # headroom bits: a row's block terms sum within int32 (48 blocks)


def linear(x: np.ndarray, w: QMat, bias, agroup: int) -> np.ndarray:
    """y = W x + b in Q16, in int32 arithmetic. Blocks are min(agroup, wgroup)
    inputs long; each block's exact int dot d[r,b] (|d| < 2^20) is weighted by
    its 8-bit weight mantissa and aligned to the largest activation exponent:
        t[r,b] = shr_round(d[r,b] * m[r, wg(b)], sa_max - sa[ag(b)] + GUARD + k[r, wg(b)])
        y[r]   = shr_round(sum_b t[r,b], e[r] - sa_max - GUARD) + bias[r]
    """
    n = x.shape[0]
    qx, sa = quant_act(x, agroup)
    blk = min(agroup, w.group)
    nb = n // blk
    d = np.einsum("rbk,bk->rb", w.q.reshape(-1, nb, blk).astype(np.int64), qx.reshape(nb, blk))
    mw = np.repeat(w.m, w.group // blk, axis=1)                 # (out, nb)
    kw = np.repeat(w.k, w.group // blk, axis=1)
    sab = np.repeat(sa, agroup // blk)                          # (nb,)
    samax = sab.max()
    t = shr_round(d * mw, (samax - sab + GUARD)[None, :] + kw)
    acc = t.sum(axis=1)
    y = shr_round(acc, w.e - samax - GUARD)
    if bias is not None:
        y = y + bias
    return y


def layernorm(h: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = h.shape[0]
    mean = int(h.sum()) // n                                    # floor division
    d = h - mean
    sv = max(0, int(bitlen(np.abs(d).max())) - 15)
    dd = d >> sv
    var = int((dd * dd).sum()) // n
    var += luts.EPS_Q32 >> (2 * sv)
    sd = max(1, luts.isqrt(var))
    inv = (1 << 40) // sd
    z = shr_round(dd * inv, 40 - 16)
    return shr_round(z * g, 16) + b


def gelu(f: np.ndarray) -> np.ndarray:
    idx = np.clip((f >> 9) + 1024, 0, 2047)
    return shr_round(f * luts.PHI[idx], 15)


def exp_neg_q8(x: np.ndarray) -> np.ndarray:
    """exp(-x / 256) in Q15 for x >= 0 (Q8): EH[x>>8] * EL[x&255] >> 15, 0 past 16."""
    xi = np.minimum(x, 16 * 256 - 1)
    e = (luts.EH[xi >> 8] * luts.EL[xi & 255] + (1 << 14)) >> 15
    return np.where(x >= 16 * 256, 0, e)


class IntGPT2:
    def __init__(self, qw: dict, cfg: QCfg):
        self.qw, self.cfg = qw, cfg
        self.D = qw["wte"].q.shape[1]
        self.H = self.D // DH
        self.L = sum(1 for k in qw if k.endswith(".ln_1.g"))
        self.reset()

    def reset(self):
        # per layer: lists of (int8 values (H, DH), exponents (H,)) per position
        L = self.L
        self.kq = [[] for _ in range(L)]
        self.ks = [[] for _ in range(L)]
        self.vq = [[] for _ in range(L)]
        self.vs = [[] for _ in range(L)]
        self.pos = 0

    def embed(self, tok: int) -> np.ndarray:
        def row(qm: QMat, r: int):
            m = np.repeat(qm.m[r], qm.group)
            k = np.repeat(qm.k[r], qm.group)
            return shr_round(qm.q[r].astype(np.int64) * m, qm.e[r] + k - 16)
        return row(self.qw["wte"], tok) + row(self.qw["wpe"], self.pos)

    def attention(self, l: int, qkv: np.ndarray) -> np.ndarray:
        D, H = self.D, self.H
        q, k, v = qkv[:D], qkv[D:2 * D], qkv[2 * D:]
        g = self.cfg.kv_group
        kq, ks = quant_act(k, g)
        vq, vs = quant_act(v, g)
        self.kq[l].append(kq.reshape(H, DH)); self.ks[l].append(ks.reshape(H, -1))
        self.vq[l].append(vq.reshape(H, DH)); self.vs[l].append(vs.reshape(H, -1))
        K = np.stack(self.kq[l]).astype(np.int64)                # (T, H, DH)
        KS = np.stack(self.ks[l])                                # (T, H, DH/g)
        V = np.stack(self.vq[l]).astype(np.int64)
        VS = np.stack(self.vs[l])
        qq, sq = quant_act(q, DH)                                # per head
        qq = qq.reshape(H, DH)
        assert g == DH, "kv_group must be a head (64)"
        dots = np.einsum("hd,thd->th", qq, K)                    # (T, H)
        # score in Q8: real = dot * 2^(sq+sk) * 2^-32 / 8
        sc = shr_round(dots, 27 - sq[None, :] - KS[:, :, 0])
        x = sc.max(axis=0)[None, :] - sc
        e = exp_neg_q8(x)                                        # (T, H) Q15
        tot = e.sum(axis=0)                                      # (H,)
        svm = VS[:, :, 0].max(axis=0)                            # (H,)
        c = shr_round(e, svm[None, :] - VS[:, :, 0])
        acc = np.einsum("th,thd->hd", c, V)                      # (H, DH)
        rs = (np.int64(1) << 46) // tot                          # (H,)
        o = shr_round(acc * rs[:, None], 46 - svm[:, None])
        return o.reshape(D)

    def step(self, tok: int) -> np.ndarray:
        qw, ag = self.qw, self.cfg.agroup
        h = self.embed(tok)
        for l in range(self.L):
            p = f"h.{l}."
            u = layernorm(h, qw[p + "ln_1.g"], qw[p + "ln_1.b"])
            qkv = linear(u, qw[p + "attn.c_attn"], qw[p + "attn.c_attn.b"], ag)
            o = self.attention(l, qkv)
            h = h + linear(o, qw[p + "attn.c_proj"], qw[p + "attn.c_proj.b"], ag)
            u2 = layernorm(h, qw[p + "ln_2.g"], qw[p + "ln_2.b"])
            f = linear(u2, qw[p + "mlp.c_fc"], qw[p + "mlp.c_fc.b"], ag)
            h = h + linear(gelu(f), qw[p + "mlp.c_proj"], qw[p + "mlp.c_proj.b"], ag)
        uf = layernorm(h, qw["ln_f.g"], qw["ln_f.b"])
        self.pos += 1
        return linear(uf, qw["wte"], None, ag)                   # logits, Q16
