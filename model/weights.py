"""Load GPT-2 small from models/gpt2/model.safetensors with numpy only."""
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GPT2_DIR = ROOT / "models" / "gpt2"

D, H, DH, F, L, V, CTX = 768, 12, 64, 3072, 12, 50257, 1024


def dims(w: dict) -> dict:
    """Model shape from the weights (any GPT-2-shaped model; heads are 64 wide)."""
    n_layer = sum(1 for k in w if k.endswith(".ln_1.weight"))
    V_, D_ = w["wte.weight"].shape
    return dict(L=n_layer, D=D_, H=D_ // 64, DH=64, F=w["h.0.mlp.c_fc.weight"].shape[1], V=V_,
                CTX=w["wpe.weight"].shape[0])


def load(path=GPT2_DIR / "model.safetensors") -> dict[str, np.ndarray]:
    if str(path).endswith(".npz"):
        z = np.load(path)
        return {k: z[k].astype(np.float32) for k in z.files}
    raw = Path(path).read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    base = 8 + n
    out = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        assert info["dtype"] == "F32", info["dtype"]
        a, b = info["data_offsets"]
        out[name.removeprefix("transformer.")] = np.frombuffer(raw[base + a:base + b], dtype=np.float32).reshape(info["shape"])
    return out
