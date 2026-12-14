// GPT-2 byte-level BPE encoding on the calculator, through the VM.
// Tables (model/image.py bpe_tables): bpe.byte (u16 x 256) and bpe.pairs, a
// hash table (left id, right id) -> merged id. In GPT-2's BPE a merged piece's
// rank is its token id, so the lowest merged id among adjacent pairs merges
// first, as tiktoken does.
//
// Pre-tokenization follows GPT-2's pattern
//   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+$|\s+(?!\S)|\s
// for ASCII; bytes >= 0x80 count as letters (exact for ASCII text, which is
// all the keypad can enter).
#pragma once

#include <cstdint>

#include "gpt2.hpp"

namespace infer {

struct Bpe {
    Tensor byte_ids, pairs;
};

bool bpe_load(Mem& mem, Bpe& b);
// Encode n bytes of text; returns the number of tokens (at most max).
unsigned bpe_encode(Mem& mem, const Bpe& b, const std::uint8_t* text, unsigned n,
                    std::uint32_t* out, unsigned max);

}  // namespace infer
