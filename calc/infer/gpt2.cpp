// Integer GPT-2: the operations of model/intref.py, in the same order, with
// the same integer semantics (docs/m3.md). Any change here or there must be
// made in both and re-checked with tests/test_parity.py.
#include "gpt2.hpp"

#include <cstring>

namespace infer {

namespace detail {

using i8 = std::int8_t;
using u8 = std::uint8_t;
using i16 = std::int16_t;
using u16 = std::uint16_t;
using i32 = std::int32_t;
using u32 = std::uint32_t;
using i64 = std::int64_t;
using u64 = std::uint64_t;

constexpr i32 qmax_a = 127, sa_span = 12;
constexpr u64 eps_q32 = 42950;  // round(1e-5 * 2^32)

// --- integer helpers (docs/m3.md "Arithmetic") ---
i64 shl(i64 v, i32 n) {  // v * 2^n without UB on negative v
    return v * (i64(1) << n);
}
i64 shr_round(i64 v, i32 n) {
    if (n > 0)
        return (v + (i64(1) << (n - 1))) >> n;  // arithmetic shift (floor)
    return shl(v, -n);
}
// 32-bit forms for the per-block path (64-bit math is a ~10k-cycle library
// call on the eZ80). Callers guarantee |v| < 2^30 and that results fit.
i32 shr_round32(i32 v, i32 n) {
    if (n > 30)
        return 0;
    if (n > 0)
        return (v + (i32(1) << (n - 1))) >> n;
    return v * (i32(1) << -n);
}
i64 floor_div(i64 a, i64 b) {  // b > 0
    i64 q = a / b;
    if ((a % b) != 0 && a < 0)
        --q;
    return q;
}
i32 bitlen(u64 x) {
    i32 n = 0;
    while (x) {
        ++n;
        x >>= 1;
    }
    return n;
}
u64 isqrt(u64 n) {  // floor(sqrt(n)), bitwise
    u64 r = 0, bit = u64(1) << 62;
    while (bit > n) bit >>= 2;
    while (bit) {
        if (n >= r + bit) {
            n -= r + bit;
            r = (r >> 1) + bit;
        } else {
            r >>= 1;
        }
        bit >>= 2;
    }
    return r;
}
i32 iabs(i32 v) {
    return v < 0 ? -v : v;
}

// --- working buffers, placed one by one in the caller's memory regions (the
// eZ80's BSS area is too small; the calculator spreads them over free RAM and
// the spare half of VRAM). Sized for the largest model (max_* constants) and
// for batches of up to `batch` tokens. ---
#if defined(__ez80__)
struct RowBlk {  // per block constants for calc/kernels/ez80/row_u8.s
    int c;       // 128 * sum(qx over the block) + 16384 * 64
    u8 sh;       // samax - sa + guard
};
static_assert(sizeof(RowBlk) == 4);
#endif

constexpr unsigned nbig = 3 * max_d > max_ff ? 3 * max_d : max_ff;  // qkv or MLP activations
constexpr unsigned nx = max_ff;                                     // widest linear input
constexpr unsigned ngrp = nx / 16;                                  // activation groups / blocks per input

unsigned batch = 0;  // tokens per forward() call, at most
// per token t (stride in elements): h + t*max_d, u + t*max_d, big + t*nbig,
// xq + t*nx, sa/bshift + t*ngrp, xsum/rowblk + t*(nx/64)
i32* h;      // residual stream
i32* u;      // LayerNorm output, attention output, MLP output
i32* big;    // qkv, then attention-projection output, then MLP hidden
u8* xq;      // quantized linear input: qx (int8), or qx + 128 for the unsigned kernels
i8* sa;      // its group exponents
u8* bshift;  // per block: samax - sa + guard
i32* xsum;   // per 64-block: sum of qx
#if defined(__ez80__)
RowBlk* rowblk;
#endif
u8* bgroup;  // per block: weight group (shared by all tokens)
i32* sc;
i64* ev;
u16* eh;
u16* el;
u16* phi;
u8* rowrec;  // one row's record from the image
i32* vec;    // LayerNorm gamma or beta
i8* qq;
i8* sq;
i8* ks;
i8* vs;
i64* acc64;
constexpr unsigned rowrec_size = 512;

// Quantize x[n] in groups of g: x ~ q * 2^sa.
void quant_act(const i32* x, u32 n, u32 g, i8* qx, i8* sa) {
    const u32 ng = n / g;
    i32 top = -1000;
    for (u32 k = 0; k < ng; ++k) {
        i32 amax = 0;
        for (u32 j = 0; j < g; ++j) {
            const i32 a = iabs(x[k * g + j]);
            if (a > amax)
                amax = a;
        }
        sa[k] = i8(bitlen(u64(amax)) - 7);
        if (sa[k] > top)
            top = sa[k];
    }
    for (u32 k = 0; k < ng; ++k) {
        if (sa[k] < top - sa_span)
            sa[k] = i8(top - sa_span);
        for (u32 j = 0; j < g; ++j) {
            i32 q = shr_round32(x[k * g + j], sa[k]);
            if (q > qmax_a)
                q = qmax_a;
            if (q < -qmax_a)
                q = -qmax_a;
            qx[k * g + j] = i8(q);
        }
    }
}

#if defined(__ez80__)
// calc/kernels/ez80/dot_u8.s: sum over 64*blocks of a[j]*b[j], unsigned bytes
extern "C" unsigned vm_dot_u8(const u8* a, const u8* b, unsigned blocks);
// calc/kernels/ez80/row_u8.s: the w8g64 block loop of linear() for n blocks
extern "C" void vm_row_u8(const u8* w, const u8* xu, const RowBlk* bk, const u8* m, const u8* s, unsigned n,
                          i32* acc);
#endif

// Exact signed dot of blk activations with blk packed weights at w.
i32 dot(const u8* w, const i8* x, u32 blk, u32 bits) {
    i32 s = 0;
    if (bits == 8) {
        for (u32 j = 0; j < blk; ++j) s += (i32(w[j]) - 128) * x[j];
    } else {
        for (u32 j = 0; j < blk; j += 2) {
            const u8 b = w[j >> 1];
            s += (i32(b & 15) - 8) * x[j] + (i32(b >> 4) - 8) * x[j + 1];
        }
    }
    return s;
}

u32 head_argmax[max_batch], head_hash[max_batch];
i32 head_best[max_batch];
bool row_asm_enabled = true;  // INFBENCH turns it off to check the kernel against C
constexpr i32 guard = 3;  // headroom bits: a row's block terms sum within int32

// y = W x + b (Q16), in int32 (docs/m3.md "linear"), for k inputs at once:
// input t is x + t*xs (L.cols entries), output t is y + t*ys. Rows are the
// outer loop, so each weight row is fetched once for all k inputs.
// y may be nullptr: then only each input's argmax and logit hash are kept
// (head_argmax[t], head_hash[t]).
void linear(Mem& mem, const QLinear& L, const i32* x, unsigned xs, unsigned k, u32 agroup, i32* y, unsigned ys) {
    for (unsigned t = 0; t < k; ++t) {
        head_argmax[t] = 0;
        head_hash[t] = 0x811C9DC5u;
        head_best[t] = 0;
    }
    const u32 wg = L.group ? L.group : L.cols;
    const u32 blk = L.blk;
    const u32 nb = L.cols / blk, ngw = L.cols / wg;
    const u32 row_bytes = L.bits == 8 ? L.cols : L.cols / 2;
    const u32 blk_bytes = L.bits == 8 ? blk : blk / 2;
    const unsigned nbu = unsigned(nb), bbytes = unsigned(blk_bytes);
    i32 samax[max_batch];
    for (unsigned t = 0; t < k; ++t) {
        i8* const qx = reinterpret_cast<i8*>(xq + t * nx);
        i8* const s_a = sa + t * ngrp;
        quant_act(x + t * xs, L.cols, agroup, qx, s_a);
        samax[t] = -1000;
        for (u32 g = 0; g < L.cols / agroup; ++g)
            if (s_a[g] > samax[t])
                samax[t] = s_a[g];
        // Per-block constants, hoisted out of the row loop: on the eZ80 a
        // 32-bit multiply or divide is a library call costing hundreds of cycles.
        for (u32 b = 0; b < nb; ++b)
            bshift[t * ngrp + b] = u8(samax[t] - s_a[b * blk / agroup] + guard);  // 3..15 (sa_span bounds it)
    }
    for (u32 b = 0; b < nb; ++b) bgroup[b] = u8(b * blk / wg);
    u8* const rec = rowrec;
    const u32 rec_n = L.rec;
    const u8* const s = rec + 1 + 2 * ngw;  // record: e, (m, k) per group, s per block, bias
    i32 acc[max_batch];
#if defined(__ez80__)
    const bool fast = L.bits == 8 && blk == 64;
    if (fast) {
        // unsigned kernels: xu = qx + 128 in place, and each block's sum of qx
        for (unsigned t = 0; t < k; ++t) {
            u8* const xu = xq + t * nx;
            for (u32 b = 0; b < nb; ++b) {
                i32 sx = 0;
                for (u32 j = 0; j < 64; ++j) {
                    sx += i8(xu[b * 64 + j]);
                    xu[b * 64 + j] = u8(i8(xu[b * 64 + j]) + 128);
                }
                xsum[t * (nx / 64) + b] = sx;
            }
        }
    }
    if (fast && wg == 64 && row_asm_enabled) {
        for (unsigned t = 0; t < k; ++t)
            for (u32 b = 0; b < nb; ++b) {
                RowBlk& rb = rowblk[t * (nx / 64) + b];
                rb.c = int(xsum[t * (nx / 64) + b]) * 128 + 16384 * 64;
                rb.sh = bshift[t * ngrp + b];
            }
        // Addresses as page base (32-bit, changes once per page) + offset
        // (24-bit): per-row 32-bit arithmetic is a library call on the eZ80.
        std::uint32_t wpage = L.w.va & ~std::uint32_t(4095), rpage = L.r.va & ~std::uint32_t(4095);
        unsigned woff = unsigned(L.w.va & 4095), roff = unsigned(L.r.va & 4095);
        const unsigned rows = unsigned(L.rows), rb = unsigned(row_bytes), rn = unsigned(rec_n);
        for (unsigned r = 0; r < rows; ++r) {
            mem.read(rpage + roff, rec, rn);
            roff += rn;
            if (roff >= 4096) {
                roff -= 4096;
                rpage += 4096;
            }
            for (unsigned t = 0; t < k; ++t) acc[t] = 0;
            unsigned off = woff;
            std::uint32_t page = wpage;
            for (unsigned b = 0; b < nbu;) {
                unsigned run = (4096 - off) >> 6;
                if (run > nbu - b)
                    run = nbu - b;
                // The next weight page loads in the background while this
                // one is used. Ask before translating this one, so the
                // background read never takes this page's frame.
                mem.prefetch(page + 4096);
                const u8* const w = mem.chunk(page + off, run * 64);
                for (unsigned sub = 0; sub < run; sub += 2) {
                    const unsigned nn = run - sub < 2 ? run - sub : 2;
                    for (unsigned t = 0; t < k; ++t)
                        vm_row_u8(w + sub * 64, xq + t * nx + (b + sub) * 64, rowblk + t * (nx / 64) + b + sub,
                                  rec + 1 + 2 * (b + sub), s + 2 * (b + sub), nn, &acc[t]);
                    mem.poll();  // USB advances only between kernel calls
                }
                b += run;
                off += run * 64;
                if (off >= 4096) {
                    off -= 4096;
                    page += 4096;
                }
            }
            woff += rb;
            while (woff >= 4096) {
                woff -= 4096;
                wpage += 4096;
            }
            i32 bias = 0;
            if (L.bias)
                std::memcpy(&bias, rec + 1 + 4 * nbu, 4);
            for (unsigned t = 0; t < k; ++t) {
                const i32 v = shr_round32(acc[t], int(i8(rec[0])) - samax[t] - guard) + bias;
                if (y) {
                    y[t * ys + r] = v;
                } else {
                    head_hash[t] = hash_step(head_hash[t], v);
                    if (r == 0 || v > head_best[t]) {
                        head_best[t] = v;
                        head_argmax[t] = r;
                    }
                }
            }
        }
        return;
    }
#endif
    std::uint32_t wva = L.w.va, rva = L.r.va;
    for (u32 r = 0; r < L.rows; ++r, wva += row_bytes, rva += rec_n) {
        mem.read(rva, rec, rec_n);
        const i32 e = i8(rec[0]);
        const u8* const m = rec + 1;
        for (unsigned t = 0; t < k; ++t) acc[t] = 0;
        std::uint32_t bva = wva;
        for (unsigned b = 0; b < nbu; ++b, bva += bbytes) {
            const u8* w = mem.chunk(bva, bbytes);
            const i32 mb = m[2 * bgroup[b]], kb = m[2 * bgroup[b] + 1];
            for (unsigned t = 0; t < k; ++t) {
#if defined(__ez80__)
                int d;  // |d| < 2^20 and every intermediate < 2^23: native 24-bit int
                if (fast) {
                    // unsigned kernel: sum (w+128)(x+128) = sum wx + 128(sum w + sum x) + 16384*64
                    const int sw = i16(u16(s[2 * b] | (u16(s[2 * b + 1]) << 8)));
                    d = int(vm_dot_u8(w, xq + t * nx + b * 64, 1)) - ((sw + int(xsum[t * (nx / 64) + b])) << 7) -
                        (1 << 20);
                } else {
                    d = int(dot(w, reinterpret_cast<const i8*>(xq + t * nx) + b * blk, blk, L.bits));
                }
#else
                (void)s;
                const i32 d = dot(w, reinterpret_cast<const i8*>(xq + t * nx) + b * blk, blk, L.bits);
#endif
                acc[t] += shr_round32(i32(d) * mb, bshift[t * ngrp + b] + kb);
            }
        }
        i32 bias = 0;
        if (L.bias)
            std::memcpy(&bias, rec + 1 + 2 * ngw + 2 * nb, 4);
        for (unsigned t = 0; t < k; ++t) {
            const i32 v = shr_round32(acc[t], e - samax[t] - guard) + bias;
            if (y) {
                y[t * ys + r] = v;
            } else {
                head_hash[t] = hash_step(head_hash[t], v);
                if (r == 0 || v > head_best[t]) {
                    head_best[t] = v;
                    head_argmax[t] = r;
                }
            }
        }
    }
}

void layernorm(Mem& mem, const i32* x, Tensor g, Tensor b, u32 n, i32* out) {
    i64 s = 0;
    for (u32 j = 0; j < n; ++j) s += x[j];
    const i64 mean = floor_div(s, n);
    i32 dmax = 0;
    for (u32 j = 0; j < n; ++j) {
        const i32 d = iabs(i32(x[j] - mean));
        if (d > dmax)
            dmax = d;
    }
    i32 sv = bitlen(u64(dmax)) - 15;
    if (sv < 0)
        sv = 0;
    u64 ss = 0;
    for (u32 j = 0; j < n; ++j) {
        const i64 dd = i64(x[j] - mean) >> sv;
        ss += u64(dd * dd);
    }
    u64 var = ss / n + (eps_q32 >> (2 * sv));
    u64 sd = isqrt(var);
    if (sd == 0)
        sd = 1;
    const i64 inv = i64((u64(1) << 40) / sd);
    mem.read(g.va, vec, n * 4);
    for (u32 j = 0; j < n; ++j) {
        const i64 dd = i64(x[j] - mean) >> sv;
        const i64 z = shr_round(dd * inv, 24);
        out[j] = i32(shr_round(z * vec[j], 16));
    }
    mem.read(b.va, vec, n * 4);
    for (u32 j = 0; j < n; ++j) out[j] += vec[j];
}

void embed_row(Mem& mem, const QLinear& L, u32 r, i32* out, bool add) {
    const u32 wg = L.group ? L.group : L.cols;
    u8* const rec = rowrec;
    mem.read(L.r.va + r * L.rec, rec, L.rec);
    const i32 e = i8(rec[0]);
    const u8* const mk = rec + 1;  // (m, k) per group
    const u32 row_bytes = L.bits == 8 ? L.cols : L.cols / 2;
    for (u32 c0 = 0; c0 < L.cols; c0 += 256) {
        const u32 n = L.cols - c0 < 256 ? L.cols - c0 : 256;
        const u8* w = mem.chunk(L.w.va + r * row_bytes + (L.bits == 8 ? c0 : c0 / 2),
                                L.bits == 8 ? n : n / 2);
        for (u32 j = 0; j < n; ++j) {
            const u32 c = c0 + j;
            i32 q;
            if (L.bits == 8)
                q = i32(w[j]) - 128;
            else
                q = i32((j & 1) ? w[j >> 1] >> 4 : w[j >> 1] & 15) - 8;
            const u32 g = c / wg;
            const i32 v = shr_round32(q * i32(mk[2 * g]), e + i32(mk[2 * g + 1]) - 16);
            out[c] = add ? out[c] + v : v;
        }
    }
}

i64 exp_neg_q8(i64 x) {
    if (x >= 16 * 256)
        return 0;
    return (i64(eh[x >> 8]) * el[x & 255] + (1 << 14)) >> 15;
}

// Attention for one token at position pos: qkv holds its q, k, v (3*d);
// its K and V are appended to the cache first; the output goes to out (d).
// Scratch quantization goes to xq/sa of token slot 0 (free at this point).
void attention(Mem& mem, const Model& m, const Model::Layer& Ly, u32 pos, const i32* qkv, i32* out) {
    const u32 d = m.d, nh = m.n_head;
    i8* const qx = reinterpret_cast<i8*>(xq);
    // K and V for this position: quantize per head, append to the cache
    for (u32 kv = 0; kv < 2; ++kv) {
        quant_act(qkv + d * (1 + kv), d, head_dim, qx, sa);
        const Tensor tq = kv ? Ly.vq : Ly.kq, ts = kv ? Ly.vs : Ly.ks;
        mem.write(tq.va + pos * d, qx, d);
        mem.write(ts.va + pos * nh, sa, nh);
    }
    quant_act(qkv, d, head_dim, qq, sq);  // q per head
    mem.read(Ly.ks.va, ks, (pos + 1) * nh);
    mem.read(Ly.vs.va, vs, (pos + 1) * nh);
    for (u32 hd = 0; hd < nh; ++hd) {
        i32 mx = INT32_MIN;
        for (u32 t = 0; t <= pos; ++t) {
            const i8* k =
                reinterpret_cast<const i8*>(mem.chunk(Ly.kq.va + t * d + hd * head_dim, head_dim));
            i32 dt = 0;
            for (u32 j = 0; j < head_dim; ++j) dt += i32(qq[hd * head_dim + j]) * k[j];
            sc[t] = i32(shr_round(dt, 27 - sq[hd] - ks[t * nh + hd]));
            if (sc[t] > mx)
                mx = sc[t];
        }
        i64 tot = 0;
        i32 svm = -1000;
        for (u32 t = 0; t <= pos; ++t) {
            ev[t] = exp_neg_q8(i64(mx) - sc[t]);
            tot += ev[t];
            if (vs[t * nh + hd] > svm)
                svm = vs[t * nh + hd];
        }
        i64* const acc = acc64;
        for (u32 j = 0; j < head_dim; ++j) acc[j] = 0;
        for (u32 t = 0; t <= pos; ++t) {
            const i64 c = shr_round(ev[t], svm - vs[t * nh + hd]);
            const i8* v =
                reinterpret_cast<const i8*>(mem.chunk(Ly.vq.va + t * d + hd * head_dim, head_dim));
            for (u32 j = 0; j < head_dim; ++j) acc[j] += c * v[j];
        }
        const i64 rs = i64((u64(1) << 46) / u64(tot));
        for (u32 j = 0; j < head_dim; ++j)
            out[hd * head_dim + j] = i32(shr_round(acc[j] * rs, 46 - svm));
    }
}

bool find(u32 count, const char* want, Tensor& t, Mem& mem, u32 table_va) {
    char name[24];
    for (u32 i = 0; i < count; ++i) {
        mem.read(table_va + i * 32, name, 24);
        if (std::strncmp(name, want, 24) == 0) {
            u32 v[2];
            mem.read(table_va + i * 32 + 24, v, 8);
            t.va = v[0];
            t.bytes = v[1];
            return true;
        }
    }
    return false;
}

}  // namespace detail

using namespace detail;

bool load(Mem& mem, Model& m) {
    char magic[8];
    mem.read(0, magic, 8);
    if (std::memcmp(magic, "TI84GPT2", 8) != 0)
        return false;
    u32 f[14];
    mem.read(8, f, sizeof f);
    if (f[0] != 3)
        return false;
    m.n_layer = f[1], m.d = f[2], m.n_head = f[3], m.d_ff = f[4], m.vocab = f[5], m.ctx = f[6],
    m.kv_ctx = f[7];
    m.wbits = f[8], m.wgroup = f[9], m.head_bits = f[10], m.head_group = f[11], m.agroup = f[12];
    const u32 n = f[13], table = 8 + 4 * 14;
    if (m.n_layer > max_layers || m.d > max_d || m.d_ff > max_ff || m.n_head > max_heads ||
        m.d != m.n_head * head_dim || m.kv_ctx > max_kv)
        return false;
    bool ok = true;
    char name[24];
    auto t = [&](const char* nm, Tensor& out) { ok = find(n, nm, out, mem, table) && ok; };
    auto ql = [&](const char* prefix, QLinear& q, u32 rows, u32 cols, u32 bits, u32 group,
                  bool bias) {
        std::strcpy(name, prefix);
        std::strcat(name, ".w");
        t(name, q.w);
        std::strcpy(name, prefix);
        std::strcat(name, ".r");
        t(name, q.r);
        const u32 wg = group ? group : cols;
        q.rows = rows, q.cols = cols, q.bits = bits, q.group = group, q.bias = bias;
        q.blk = m.agroup < wg ? m.agroup : wg;
        q.rec = 1 + 2 * (cols / wg) + 2 * (cols / q.blk) + (bias ? 4 : 0);
        if (q.rec > rowrec_size)
            ok = false;
    };
    ql("wte", m.wte, m.vocab, m.d, m.head_bits, m.head_group, false);
    ql("wpe", m.wpe, m.ctx, m.d, 8, 0, false);
    char p[24];
    for (u32 l = 0; l < m.n_layer; ++l) {
        Model::Layer& L = m.layer[l];
        auto nm = [&](const char* suffix) {
            // "<l>.<suffix>"
            u32 k = 0;
            if (l >= 10)
                p[k++] = char('0' + l / 10);
            p[k++] = char('0' + l % 10);
            p[k++] = '.';
            std::strcpy(p + k, suffix);
            return p;
        };
        t(nm("ln_1.g"), L.ln1_g), t(nm("ln_1.b"), L.ln1_b), t(nm("ln_2.g"), L.ln2_g),
            t(nm("ln_2.b"), L.ln2_b);
        ql(nm("qkv"), L.qkv, 3 * m.d, m.d, m.wbits, m.wgroup, true);
        ql(nm("ao"), L.ao, m.d, m.d, m.wbits, m.wgroup, true);
        ql(nm("fc"), L.fc, m.d_ff, m.d, m.wbits, m.wgroup, true);
        ql(nm("mo"), L.mo, m.d, m.d_ff, m.wbits, m.wgroup, true);
        t(nm("k.q"), L.kq), t(nm("k.s"), L.ks), t(nm("v.q"), L.vq), t(nm("v.s"), L.vs);
    }
    t("ln_f.g", m.lnf_g), t("ln_f.b", m.lnf_b);
    t("lut.exp_hi", m.exp_hi), t("lut.exp_lo", m.exp_lo), t("lut.phi", m.phi);
    if (!ok)
        return false;
    mem.read(m.exp_hi.va, eh, 16 * 2);
    mem.read(m.exp_lo.va, el, 256 * 2);
    mem.read(m.phi.va, phi, 2048 * 2);
    return true;
}

u32 hash_step(u32 hv, i32 logit) {
    return (hv ^ u32(logit)) * 0x01000193u;
}

namespace {
struct Buf {
    void** ptr;
    std::uint32_t bytes;
};
}  // namespace

bool layout_workspace(unsigned max_tokens, Span* regions, unsigned n) {
    if (max_tokens < 1 || max_tokens > max_batch)
        return false;
    const std::uint32_t B = max_tokens;
    Buf bufs[] = {
        {reinterpret_cast<void**>(&big), B * nbig * 4},
        {reinterpret_cast<void**>(&h), B * max_d * 4},
        {reinterpret_cast<void**>(&u), B * max_d * 4},
        {reinterpret_cast<void**>(&xq), B * nx},
        {reinterpret_cast<void**>(&phi), 2048 * 2},
        {reinterpret_cast<void**>(&vec), max_d * 4},
        {reinterpret_cast<void**>(&ks), max_kv * max_heads},
        {reinterpret_cast<void**>(&vs), max_kv * max_heads},
        {reinterpret_cast<void**>(&ev), max_kv * 8},
        {reinterpret_cast<void**>(&sc), max_kv * 4},
        {reinterpret_cast<void**>(&qq), max_d},
        {reinterpret_cast<void**>(&sa), B * ngrp},
        {reinterpret_cast<void**>(&bshift), B * ngrp},
        {reinterpret_cast<void**>(&xsum), B * (nx / 64) * 4},
#if defined(__ez80__)
        {reinterpret_cast<void**>(&rowblk), B * (nx / 64) * sizeof(RowBlk)},
#endif
        {reinterpret_cast<void**>(&el), 256 * 2},
        {reinterpret_cast<void**>(&rowrec), rowrec_size},
        {reinterpret_cast<void**>(&acc64), head_dim * 8},
        {reinterpret_cast<void**>(&bgroup), ngrp},
        {reinterpret_cast<void**>(&eh), 16 * 2},
        {reinterpret_cast<void**>(&sq), max_heads},
    };
    // largest first (the list is in that order), each in the first region with room
    for (const Buf& bf : bufs) {
        bool placed = false;
        for (unsigned i = 0; i < n && !placed; ++i) {
            const std::uint32_t pad = std::uint32_t(-reinterpret_cast<std::uintptr_t>(regions[i].base) & 7);
            if (regions[i].size >= pad + bf.bytes) {
                *bf.ptr = regions[i].base + pad;
                regions[i].base += pad + bf.bytes;
                regions[i].size -= pad + bf.bytes;
                placed = true;
            }
        }
        if (!placed)
            return false;
    }
    batch = max_tokens;
    return true;
}

bool find_tensor(Mem& mem, const char* name, Tensor& out) {
    u32 n;
    mem.read(8 + 4 * 13, &n, 4);
    return find(n, name, out, mem, 8 + 4 * 14);
}

void forward(Mem& mem, const Model& m, const u32* tokens, unsigned k, u32 pos0, unsigned heads, StepResult* out,
             i32* logits) {
    const u32 d = m.d;
    const unsigned sd = max_d;  // per-token stride of h and u
    for (unsigned t = 0; t < k; ++t) {
        embed_row(mem, m.wte, tokens[t], h + t * sd, false);
        embed_row(mem, m.wpe, pos0 + t, h + t * sd, true);
    }
    for (u32 l = 0; l < m.n_layer; ++l) {
        const Model::Layer& L = m.layer[l];
        for (unsigned t = 0; t < k; ++t) layernorm(mem, h + t * sd, L.ln1_g, L.ln1_b, d, u + t * sd);
        linear(mem, L.qkv, u, sd, k, m.agroup, big, nbig);
        // in order: token t's K and V join the cache before token t attends,
        // and t attends only to positions <= pos0 + t (as one at a time)
        for (unsigned t = 0; t < k; ++t) attention(mem, m, L, pos0 + t, big + t * nbig, u + t * sd);
        linear(mem, L.ao, u, sd, k, m.agroup, big, nbig);
        for (unsigned t = 0; t < k; ++t)
            for (u32 j = 0; j < d; ++j) h[t * sd + j] += big[t * nbig + j];
        for (unsigned t = 0; t < k; ++t) layernorm(mem, h + t * sd, L.ln2_g, L.ln2_b, d, u + t * sd);
        linear(mem, L.fc, u, sd, k, m.agroup, big, nbig);
        for (unsigned t = 0; t < k; ++t) {
            i32* const f = big + t * nbig;
            for (u32 j = 0; j < m.d_ff; ++j) {
                i32 idx = (f[j] >> 9) + 1024;
                if (idx < 0)
                    idx = 0;
                if (idx > 2047)
                    idx = 2047;
                f[j] = i32(shr_round(i64(f[j]) * phi[idx], 15));
            }
        }
        linear(mem, L.mo, big, nbig, k, m.agroup, u, sd);
        for (unsigned t = 0; t < k; ++t)
            for (u32 j = 0; j < d; ++j) h[t * sd + j] += u[t * sd + j];
    }
    if (heads == 0)
        return;
    // the head for the last `heads` tokens
    const unsigned first = k - heads;
    for (unsigned t = 0; t < heads; ++t) layernorm(mem, h + (first + t) * sd, m.lnf_g, m.lnf_b, d, u + t * sd);
    if (!logits) {
        linear(mem, m.wte, u, sd, heads, m.agroup, nullptr, 0);
        for (unsigned t = 0; t < heads; ++t) out[t] = {head_argmax[t], head_hash[t]};
        return;
    }
    // full logits (PC tests): one head token
    linear(mem, m.wte, u, sd, 1, m.agroup, logits, 0);
    StepResult r{0, 0x811C9DC5u};
    for (u32 j = 0; j < m.vocab; ++j) {
        r.hash = hash_step(r.hash, logits[j]);
        if (logits[j] > logits[r.argmax])
            r.argmax = j;
    }
    out[0] = r;
}

unsigned draft(const u32* hist, unsigned n, u32* out, unsigned max_d) {
    for (unsigned len = 3; len >= 2; --len) {
        if (n < len + 1)
            continue;
        for (unsigned i = n - len; i-- > 0;) {  // most recent first; i + len < n
            bool same = true;
            for (unsigned j = 0; j < len && same; ++j) same = hist[i + j] == hist[n - len + j];
            if (!same)
                continue;
            unsigned c = 0;
            while (c < max_d && i + len + c < n) {
                out[c] = hist[i + len + c];
                ++c;
            }
            return c;
        }
    }
    return 0;
}

StepResult step(Mem& mem, const Model& m, u32 token, u32 pos, i32* logits) {
    StepResult r{0, 0};
    forward(mem, m, &token, 1, pos, 1, &r, logits);
    return r;
}

unsigned max_tokens() {
    return batch;
}

}  // namespace infer
