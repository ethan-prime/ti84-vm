// Integer-only GPT-2 inference (docs/m3.md). Portable C++: the same source
// builds natively on the PC (tests/native, parity with model/intref.py) and
// for the eZ80 (milestone 4, memory through the VM).
//
// Only fixed-width types: int is 24 bits on the eZ80.
#pragma once

#include <cstdint>

namespace infer {

// Where the image lives. read/write copy; chunk returns a pointer to n bytes
// that do not cross a 4 KB page, valid until the next chunk() call.
class Mem {
public:
    virtual void read(std::uint32_t va, void* dst, std::uint32_t n) = 0;
    virtual void write(std::uint32_t va, const void* src, std::uint32_t n) = 0;
    virtual const std::uint8_t* chunk(std::uint32_t va, std::uint32_t n) = 0;
    // Optional: start fetching the page holding va in the background, and let
    // background fetches progress (called between compute kernels).
    virtual void prefetch(std::uint32_t) {}
    virtual void poll() {}
};

struct Tensor {
    std::uint32_t va = 0, bytes = 0;
};

struct QLinear {  // a quantized matrix: rows = outputs
    Tensor w, r;     // packed weights; per-row records (e, m[], s[], bias)
    std::uint32_t rows = 0, cols = 0, bits = 8, group = 0;
    std::uint32_t blk = 0, rec = 0;  // block length; record bytes
    bool bias = false;
};

constexpr unsigned max_layers = 12, max_d = 768, max_ff = 3072, max_heads = 12, head_dim = 64;
constexpr unsigned max_kv = 256;

struct Model {
    std::uint32_t n_layer, d, n_head, d_ff, vocab, ctx, kv_ctx, wbits, wgroup, head_bits,
        head_group, agroup;
    QLinear wte, wpe;
    struct Layer {
        Tensor ln1_g, ln1_b, ln2_g, ln2_b;
        QLinear qkv, ao, fc, mo;
        Tensor kq, ks, vq, vs;
    } layer[max_layers];
    Tensor lnf_g, lnf_b, exp_hi, exp_lo, phi;
};

constexpr unsigned max_batch = 8;  // tokens per forward() call, at most

// A memory region the working buffers may use.
struct Span {
    std::uint8_t* base;
    std::uint32_t size;
};

// Place the working buffers for batches of up to max_tokens tokens (1..max_batch)
// in the regions, largest buffers first, each in the first region with room.
// The regions shrink by what is used; what is left is the caller's (VM frames).
// About 19 KB plus 22 KB per token, sized for GPT-2 small. Call before load().
// False if they do not fit (the regions may then be partly consumed: pass copies).
bool layout_workspace(unsigned max_tokens, Span* regions, unsigned n);
unsigned max_tokens();  // as laid out

// Parse the header at va 0. Returns false if the image is not usable.
bool load(Mem& mem, Model& m);

// Look up a tensor by name in the image's table (false if absent).
bool find_tensor(Mem& mem, const char* name, Tensor& out);

// FNV-style hash of a logit vector, for parity checks without storing it:
// h = 0x811C9DC5; for each logit: h = (h ^ u32(logit)) * 0x01000193 (mod 2^32).
std::uint32_t hash_step(std::uint32_t h, std::int32_t logit);

struct StepResult {
    std::uint32_t argmax;  // lowest index on ties
    std::uint32_t hash;    // hash_step over all logits in order
};

// Run tokens[0..k) at positions pos0..pos0+k-1 in one pass over the weights
// (k <= max_tokens(); the KV cache holds positions < pos0). Bit-exact with k
// single steps. The head runs for the last `heads` tokens (0..k): out[i] is
// the prediction after token k-heads+i. With logits (PC tests), heads must
// be 1 and the logits are written too.
void forward(Mem& mem, const Model& m, const std::uint32_t* tokens, unsigned k, std::uint32_t pos0,
             unsigned heads, StepResult* out, std::int32_t* logits = nullptr);

// Speculative decoding draft (prompt lookup): the up to max_d tokens that
// followed the most recent earlier occurrence of the last 3 (else 2) tokens
// of hist[0..n). A pass over the weights costs about the same for 1 to 3
// tokens (the link dominates), so drafted tokens are checked in the same
// pass; with greedy decoding the output is identical.
unsigned draft(const std::uint32_t* hist, unsigned n, std::uint32_t* out, unsigned max_d);

// Run one token at position pos (the KV cache holds positions < pos).
// logits: vocab entries (Q16), or nullptr to keep only argmax and hash
// (the calculator has no room for 50257 of them).
StepResult step(Mem& mem, const Model& m, std::uint32_t token, std::uint32_t pos,
                std::int32_t* logits);

}  // namespace infer
