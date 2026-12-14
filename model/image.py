"""Build the virtual-memory image of an integer GPT-2 (docs/m3.md, "Image").

    .venv/bin/python -m model.image --cfg w8g64 --out models/gpt2-w8g64.img

The calculator reads the header at virtual address 0, then reaches every
tensor through the VM. All integers little-endian. Each tensor starts on a
4 KB page, so a weight matrix's rows (a multiple of 256 bytes for int8,
128 for int4) never put a kernel chunk across a page boundary.
"""
import argparse
import struct
from pathlib import Path

import numpy as np

from . import luts
from .quant import QCfg, QMat, quantize_model
from .weights import ROOT, dims, load

PAGE = 4096
MAGIC = b"TI84GPT2"
VERSION = 3
KV_CTX = 256          # positions the KV cache holds
NAME_LEN = 24
HDR_FIELDS = ("n_layer", "d_model", "n_head", "d_ff", "vocab", "ctx", "kv_ctx", "wbits", "wgroup",
              "head_bits", "head_group", "agroup", "n_tensors")

CFGS = {
    "w8g64": QCfg(wbits=8, wgroup=64, agroup=64),
    "w4g32": QCfg(wbits=4, wgroup=32, agroup=32, head_bits=8, head_group=0, clip=True),
}


def pack_weights(qm: QMat) -> bytes:
    """int8: q + 128 per byte. int4: q + 8 nibbles, element 2k low, 2k+1 high."""
    if qm.bits == 8:
        return (qm.q.astype(np.int16) + 128).astype(np.uint8).tobytes()
    u = (qm.q.astype(np.int16) + 8).astype(np.uint8)
    return (u[:, 0::2] | (u[:, 1::2] << 4)).astype(np.uint8).tobytes()


class Builder:
    def __init__(self):
        self.tensors = []   # (name, bytes)

    def add(self, name: str, data: bytes):
        assert len(name) < NAME_LEN, name
        self.tensors.append((name, data))

    def add_qmat(self, prefix: str, qm: QMat, agroup: int, bias=None):
        """.w: packed weights. .r: one record per row, so the calculator reads
        a row's metadata in one go: e (i8), (m u8, k u8) x groups, s (i16 x blocks:
        weight sums for the unsigned kernels), then the bias (i32 Q16) if any."""
        blk = min(agroup, qm.group)
        out, n = qm.q.shape
        sums = qm.q.astype(np.int16).reshape(out, n // blk, blk).sum(axis=2)
        mk = np.stack([qm.m, qm.k], axis=2).reshape(out, -1).astype(np.uint8)  # (m, k) per group
        parts = [qm.e.astype(np.int8)[:, None].view(np.uint8), mk,
                 np.ascontiguousarray(sums.astype("<i2")).view(np.uint8).reshape(out, -1)]
        if bias is not None:
            parts.append(np.ascontiguousarray(np.asarray(bias).astype("<i4")).view(np.uint8).reshape(out, -1))
        self.add(prefix + ".w", pack_weights(qm))
        self.add(prefix + ".r", np.concatenate(parts, axis=1).tobytes())

    def build(self, fields: dict) -> bytes:
        fields = dict(fields, n_tensors=len(self.tensors))
        hdr_size = 8 + 4 * (1 + len(HDR_FIELDS)) + len(self.tensors) * (NAME_LEN + 8)
        va = -(-hdr_size // PAGE) * PAGE
        table, body = [], []
        for name, data in self.tensors:
            table.append(name.encode().ljust(NAME_LEN, b"\0") + struct.pack("<II", va, len(data)))
            pad = -len(data) % PAGE
            body.append(data + bytes(pad))
            va += len(data) + pad
        hdr = MAGIC + struct.pack("<I", VERSION) + struct.pack(f"<{len(HDR_FIELDS)}I", *(fields[k] for k in HDR_FIELDS))
        hdr += b"".join(table)
        hdr += bytes(-len(hdr) % PAGE)
        return hdr + b"".join(body)


def token_bytes(vocab: int) -> tuple[bytes, bytes]:
    """GPT-2 BPE token -> raw bytes table, so the calculator can turn token ids
    into text itself (offline here, like the weights; the daemon never sees
    text)."""
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    pieces = [enc.decode_single_token_bytes(t) for t in range(vocab)]
    off = np.zeros(vocab + 1, dtype="<u4")
    off[1:] = np.cumsum([len(p) for p in pieces])
    return off.tobytes(), b"".join(pieces)


BPE_SLOTS = 1 << 18  # bpe.pairs hash table size (108,299 pairs: load 0.41)


def bpe_hash(a: int, b: int) -> int:
    """Slot of pair (a, b): same arithmetic as calc/infer/bpe.cpp."""
    return ((a * 0x9E3B) ^ (b * 0x7F4B) ^ (a >> 5)) & (BPE_SLOTS - 1)


def bpe_tables() -> tuple[bytes, bytes]:
    """Tables for GPT-2 BPE encoding on the calculator. In GPT-2's BPE a merged
    piece's rank is its token id, so a merge is a lookup (left id, right id) ->
    merged id, and the lowest merged id among adjacent pairs merges first.
      bpe.byte:  u16 x 256, the token of each single byte
      bpe.pairs: (u16 a, u16 b, u16 merged) x BPE_SLOTS, linear probing,
                 a = 0xFFFF marks an empty slot"""
    import tiktoken
    ranks = tiktoken.get_encoding("gpt2")._mergeable_ranks
    byte_ids = np.array([ranks[bytes([b])] for b in range(256)], dtype="<u2")
    table = np.full((BPE_SLOTS, 3), 0xFFFF, dtype="<u2")
    for tb, t in ranks.items():
        for i in range(1, len(tb)):
            a, b = ranks.get(tb[:i]), ranks.get(tb[i:])
            if a is None or b is None:
                continue
            h = bpe_hash(a, b)
            while table[h, 0] != 0xFFFF:
                h = (h + 1) & (BPE_SLOTS - 1)
            table[h] = (a, b, t)
    return byte_ids.tobytes(), table.tobytes()


def build_image(w: dict, cfg: QCfg, prompt: list[int] | None = None, gen: int = 0,
                prompt_text: str | None = None, max_gen: int = 0, limit_s: int = 0) -> bytes:
    """prompt (token ids) and gen: a parity test prompt (test.prompt).
    prompt_text: a prompt the calculator tokenizes itself (prompt.text), then
    generates up to max_gen tokens or until limit_s seconds have passed
    (run.limit: u32 max_gen, u32 limit_s)."""
    qw = quantize_model(w, cfg)
    dm = dims(w)
    L, D, H, F, V, CTX = (dm[k] for k in ("L", "D", "H", "F", "V", "CTX"))
    kv_ctx = min(KV_CTX, CTX)
    b = Builder()
    ag = cfg.agroup
    b.add_qmat("wte", qw["wte"], ag)
    b.add_qmat("wpe", qw["wpe"], ag)
    for l in range(L):
        p = f"h.{l}."
        for ln in ("ln_1", "ln_2"):
            b.add(f"{l}.{ln}.g", qw[p + ln + ".g"].astype("<i4").tobytes())
            b.add(f"{l}.{ln}.b", qw[p + ln + ".b"].astype("<i4").tobytes())
        for name, short in (("attn.c_attn", "qkv"), ("attn.c_proj", "ao"), ("mlp.c_fc", "fc"), ("mlp.c_proj", "mo")):
            b.add_qmat(f"{l}.{short}", qw[p + name], ag, qw[p + name + ".b"])
    b.add("ln_f.g", qw["ln_f.g"].astype("<i4").tobytes())
    b.add("ln_f.b", qw["ln_f.b"].astype("<i4").tobytes())
    b.add("lut.exp_hi", luts.EH.astype("<u2").tobytes())
    b.add("lut.exp_lo", luts.EL.astype("<u2").tobytes())
    b.add("lut.phi", luts.PHI.astype("<u2").tobytes())
    off, blob = token_bytes(dims(w)["V"])
    b.add("tok.off", off)    # u32 x (vocab + 1): token t is tok.bytes[off[t]:off[t+1]]
    b.add("tok.bytes", blob)  # raw bytes of each token (UTF-8 pieces), for detokenizing
    if prompt:  # test prompt for parity runs (milestone 4): u16 count, u16 gen, u16 ids
        b.add("test.prompt", np.array([len(prompt), gen, *prompt], dtype="<u2").tobytes())
    if prompt_text is not None:
        byte_ids, pairs = bpe_tables()
        b.add("bpe.byte", byte_ids)
        b.add("bpe.pairs", pairs)
        b.add("prompt.text", prompt_text.encode())
        b.add("run.limit", struct.pack("<II", max_gen, limit_s))
    for l in range(L):  # KV cache: zeroed; written by the calculator
        for kv in ("k", "v"):
            b.add(f"{l}.{kv}.q", bytes(kv_ctx * D))
            b.add(f"{l}.{kv}.s", bytes(kv_ctx * H))
    fields = dict(n_layer=L, d_model=D, n_head=H, d_ff=F, vocab=V, ctx=CTX, kv_ctx=kv_ctx, wbits=cfg.wbits,
                  wgroup=cfg.wgroup, head_bits=cfg.head_bits or cfg.wbits,
                  head_group=cfg.wgroup if cfg.head_group < 0 else cfg.head_group, agroup=ag)
    return b.build(fields)


def read_header(img: bytes):
    assert img[:8] == MAGIC
    vals = struct.unpack_from(f"<{1 + len(HDR_FIELDS)}I", img, 8)
    hdr = dict(zip(("version",) + HDR_FIELDS, vals))
    off = 8 + 4 * (1 + len(HDR_FIELDS))
    tensors = {}
    for i in range(hdr["n_tensors"]):
        name = img[off:off + NAME_LEN].rstrip(b"\0").decode()
        va, n = struct.unpack_from("<II", img, off + NAME_LEN)
        tensors[name] = (va, n)
        off += NAME_LEN + 8
    return hdr, tensors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", choices=CFGS, default="w8g64")
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=None, help="weights (.safetensors or .npz); default GPT-2 small")
    ap.add_argument("--prompt", help="store this test prompt (tokenized here) as test.prompt")
    ap.add_argument("--gen", type=int, default=0, help="tokens to generate after the test prompt")
    a = ap.parse_args()
    prompt = None
    if a.prompt:
        import tiktoken
        prompt = tiktoken.get_encoding("gpt2").encode(a.prompt)
    img = build_image(load(a.weights) if a.weights else load(), CFGS[a.cfg], prompt, a.gen)
    Path(a.out).write_bytes(img)
    hdr, t = read_header(img)
    weights = sum(n for k, (va, n) in t.items() if k.endswith(".w"))
    print(f"{a.out}: {len(img) / 2**20:.1f} MB, {len(t)} tensors, weight bytes {weights / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
