"""Offline quantization of GPT-2 small into the integer form the calculator
uses (docs/m3.md is the spec). The image builder writes exactly these arrays.

Conventions
- Activations are int32 fixed point with 16 fraction bits ("Q16").
- A weight matrix is stored as rows = outputs (out, in), quantized per
  (row, group of `wgroup` inputs): q = round(w / s), |q| <= qmax
  (127 for int8, 7 for int4). Each row r has an exponent e[r] and each
  group an 8-bit mantissa m[r, g], with s = m * 2^-e.
- Biases, LayerNorm gamma and beta are Q16 int32.
"""
from dataclasses import dataclass

import numpy as np

from .weights import dims


KMAX = 15  # largest group exponent offset: block shifts stay <= 30


@dataclass
class QMat:
    q: np.ndarray       # int8 (out, in), values in [-qmax, qmax]
    m: np.ndarray       # int64 (out, groups) mantissas, 1..255 (128..255 unless tiny)
    e: np.ndarray       # int64 (out,) row exponents
    k: np.ndarray       # int64 (out, groups) group exponent offsets, 0..KMAX
    group: int
    bits: int


@dataclass
class QCfg:
    wbits: int = 8           # 8 or 4
    wgroup: int = 0          # 0 = whole row
    agroup: int = 64         # activation quantization group
    head_bits: int = 0       # 0 = same as wbits (the tied embedding/head)
    head_group: int = -1     # -1 = same as wgroup
    clip: bool = False       # per-group scale chosen to minimize squared error
    kv_group: int = 64       # K/V cache quantization group (per head = 64)

    def name(self):
        return (f"w{self.wbits}g{self.wgroup or 'row'}-a{self.agroup}-head{self.head_bits or self.wbits}"
                f"g{(self.wgroup if self.head_group < 0 else self.head_group) or 'row'}")


def q16(x) -> np.ndarray:
    return np.round(np.asarray(x, dtype=np.float64) * 65536).astype(np.int64)


def quant_matrix(w_out_in: np.ndarray, bits: int, group: int, clip: bool = False) -> QMat:
    w = np.asarray(w_out_in, dtype=np.float64)
    out, n = w.shape
    g = group or n
    assert n % g == 0
    qmax = 127 if bits == 8 else 7
    wg = w.reshape(out, n // g, g)
    s = np.abs(wg).max(axis=2) / qmax                       # (out, groups)
    if clip:  # shrink each group's range if that lowers its squared error
        best, best_err = s.copy(), np.full(s.shape, np.inf)
        for r in np.arange(1.0, 0.49, -0.05):
            sr = np.where(s == 0, 1e-12, s * r)
            err = ((np.clip(np.round(wg / sr[:, :, None]), -qmax, qmax) * sr[:, :, None] - wg) ** 2).sum(axis=2)
            better = err < best_err
            best = np.where(better, sr, best)
            best_err = np.where(better, err, best_err)
        s = best
    s = np.where(s == 0, 1e-12, s)
    # scale = m * 2^-(e + k): an 8-bit mantissa (keeps dot * m within int32 on
    # the calculator: docs/m3.md), a row exponent e set by the largest group,
    # and a per-group offset k so that every group's m is in [128, 256)
    top = np.floor(np.log2(s.max(axis=1)))
    e = (7 - top).astype(np.int64)
    k = np.clip(top[:, None] - np.floor(np.log2(s)), 0, KMAX).astype(np.int64)
    m = np.round(s * np.exp2(e[:, None] + k)).astype(np.int64)
    m = np.clip(m, 1, 255)
    sr = m / np.exp2(e[:, None] + k)                         # the scale actually represented
    q = np.clip(np.round(wg / sr[:, :, None]), -qmax, qmax).astype(np.int8).reshape(out, n)
    return QMat(q=q, m=m, e=e, k=k, group=g, bits=bits)


def dequant(qm: QMat) -> np.ndarray:
    out, n = qm.q.shape
    s = qm.m / np.exp2(qm.e[:, None] + qm.k)
    return (qm.q.reshape(out, n // qm.group, qm.group) * s[:, :, None]).reshape(out, n)


def quantize_model(w: dict, cfg: QCfg) -> dict:
    """Float weights (HF layout) -> integer model dict."""
    qw = {}
    L = dims(w)["L"]
    hb = cfg.head_bits or cfg.wbits
    hg = cfg.wgroup if cfg.head_group < 0 else cfg.head_group
    qw["wte"] = quant_matrix(w["wte.weight"], hb, hg, cfg.clip)       # embedding rows and the tied head
    qw["wpe"] = quant_matrix(w["wpe.weight"], 8, 0)
    for l in range(L):
        p = f"h.{l}."
        for name in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj"):
            qw[p + name] = quant_matrix(w[p + name + ".weight"].T, cfg.wbits, cfg.wgroup, cfg.clip)
            qw[p + name + ".b"] = q16(w[p + name + ".bias"])
        for ln in ("ln_1", "ln_2"):
            qw[p + ln + ".g"] = q16(w[p + ln + ".weight"])
            qw[p + ln + ".b"] = q16(w[p + ln + ".bias"])
    qw["ln_f.g"] = q16(w["ln_f.weight"])
    qw["ln_f.b"] = q16(w["ln_f.bias"])
    return qw
