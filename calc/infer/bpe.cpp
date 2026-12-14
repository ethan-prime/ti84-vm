#include "bpe.hpp"

namespace infer {

namespace bpe_detail {

constexpr std::uint32_t slots = 1u << 18;  // model/image.py BPE_SLOTS
constexpr unsigned max_piece = 64;         // longer pre-tokens are split (rare)
std::uint16_t byte_id[256];

unsigned hash(unsigned a, unsigned b) {
    return unsigned(((std::uint32_t(a) * 0x9E3Bu) ^ (std::uint32_t(b) * 0x7F4Bu) ^ (a >> 5)) &
                    (slots - 1));
}

// The merged id of (a, b), or 0xFFFF if they do not merge.
unsigned merged(Mem& mem, const Bpe& bp, unsigned a, unsigned b) {
    for (unsigned h = hash(a, b);; h = (h + 1) & (slots - 1)) {
        std::uint16_t e[3];
        mem.read(bp.pairs.va + std::uint32_t(h) * 6, e, 6);
        if (e[0] == 0xFFFF)
            return 0xFFFF;
        if (e[0] == a && e[1] == b)
            return e[2];
    }
}

bool is_letter(std::uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c >= 0x80;
}
bool is_digit(std::uint8_t c) {
    return c >= '0' && c <= '9';
}
bool is_space(std::uint8_t c) {
    return c == ' ' || (c >= 9 && c <= 13);
}
bool is_other(std::uint8_t c) {
    return !is_letter(c) && !is_digit(c) && !is_space(c);
}

// Length of the pre-token at t[i] (n bytes in all).
unsigned pretoken(const std::uint8_t* t, unsigned i, unsigned n) {
    const unsigned left = n - i;
    if (t[i] == '\'' && left >= 2) {
        const std::uint8_t c = t[i + 1];
        if (c == 's' || c == 'd' || c == 'm' || c == 't')
            return 2;
        if (left >= 3 && ((c == 'l' && t[i + 2] == 'l') || (c == 'v' && t[i + 2] == 'e') ||
                          (c == 'r' && t[i + 2] == 'e')))
            return 3;
    }
    unsigned j = i + (t[i] == ' ' && left >= 2 ? 1 : 0);  // the optional leading space
    bool (*const classes[3])(std::uint8_t) = {is_letter, is_digit, is_other};
    for (bool (*cls)(std::uint8_t) : classes) {
        if (cls(t[j])) {
            unsigned k = j;
            while (k < n && cls(t[k])) ++k;
            return k - i;
        }
    }
    // whitespace: to the end of the text; else all but the last (which joins
    // the next pre-token) when 2 or more; else one character
    unsigned k = i;
    while (k < n && is_space(t[k])) ++k;
    if (k == n)
        return k - i;
    if (k - i >= 2)
        return k - i - 1;
    return 1;
}

}  // namespace bpe_detail

bool bpe_load(Mem& mem, Bpe& b) {
    using namespace bpe_detail;
    if (!find_tensor(mem, "bpe.byte", b.byte_ids) || !find_tensor(mem, "bpe.pairs", b.pairs) ||
        b.byte_ids.bytes != 512 || b.pairs.bytes != slots * 6)
        return false;
    mem.read(b.byte_ids.va, byte_id, 512);
    return true;
}

unsigned bpe_encode(Mem& mem, const Bpe& bp, const std::uint8_t* text, unsigned n,
                    std::uint32_t* out, unsigned max) {
    using namespace bpe_detail;
    unsigned count = 0;
    std::uint16_t part[max_piece];
    for (unsigned i = 0; i < n && count < max;) {
        unsigned len = pretoken(text, i, n);
        if (len > max_piece)
            len = max_piece;
        unsigned np = 0;
        for (unsigned j = 0; j < len; ++j) part[np++] = byte_id[text[i + j]];
        i += len;
        // merge the adjacent pair with the lowest merged id until none merges
        for (;;) {
            unsigned best = 0xFFFF, at = 0;
            for (unsigned j = 0; j + 1 < np; ++j) {
                const unsigned m = merged(mem, bp, part[j], part[j + 1]);
                if (m < best) {
                    best = m;
                    at = j;
                }
            }
            if (best == 0xFFFF)
                break;
            part[at] = std::uint16_t(best);
            for (unsigned j = at + 1; j + 1 < np; ++j) part[j] = part[j + 1];
            --np;
        }
        for (unsigned j = 0; j < np && count < max; ++j) out[count++] = part[j];
    }
    return count;
}

}  // namespace infer
