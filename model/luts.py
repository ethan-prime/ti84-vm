"""Fixed-point constants and lookup tables, shared by intref and the image
builder (the calculator reads the same tables from the image)."""
import math

import numpy as np

EPS_Q32 = round(1e-5 * 2 ** 32)  # LayerNorm eps in Q16^2 units, before >> 2*sv

# exp(-x) = EH[x >> 8] * EL[x & 255] >> 15 for x in Q8, 0 <= x < 16*256; Q15
EH = np.array([round(math.exp(-i) * 32768) for i in range(16)], dtype=np.int64)
EL = np.array([round(math.exp(-j / 256) * 32768) for j in range(256)], dtype=np.int64)


def _phi(x):  # GPT-2's tanh-approximate GELU: gelu(x) = x * phi(x)
    return 0.5 * (1 + math.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


# phi at the midpoints of 1/128 steps over [-8, 8), Q15
PHI = np.array([round(_phi((i - 1024 + 0.5) / 128) * 32768) for i in range(2048)], dtype=np.int64)


def isqrt(n: int) -> int:
    """floor(sqrt(n)) for n >= 0 (math.isqrt; the calculator uses bitwise
    restoring square root, which gives the same result)."""
    return math.isqrt(n)
