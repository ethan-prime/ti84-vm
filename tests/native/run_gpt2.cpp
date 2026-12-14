// Native (PC) run of calc/infer on an image file, for parity with
// model/intref.py: tests/test_parity.py builds and drives this.
//   run_gpt2 [-n N] [-b B] IMAGE LOGITS_OUT tok0 tok1 ...
//   -n N   greedy tokens to generate after the prompt (default 0)
//   -b B   run the prompt in batches of B tokens (infer::forward); logits are
//          written for the last token of each batch and for every generated
//          token. stdout: "pos p0 p1 ..." (positions with logits), then tokens.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "../../calc/infer/gpt2.hpp"

struct FileMem : infer::Mem {
    std::vector<std::uint8_t> img;
    void read(std::uint32_t va, void* dst, std::uint32_t n) override { std::memcpy(dst, img.data() + va, n); }
    void write(std::uint32_t va, const void* src, std::uint32_t n) override { std::memcpy(img.data() + va, src, n); }
    const std::uint8_t* chunk(std::uint32_t va, std::uint32_t n) override {
        if ((va & 4095) + n > 4096) {
            std::fprintf(stderr, "chunk crosses a page: va %u n %u\n", va, n);
            std::exit(3);
        }
        return img.data() + va;
    }
};

int main(int argc, char** argv) {
    int gen = 0, a = 1;
    unsigned bsz = 1;
    int spec = -1;  // -s D: speculative generation with drafts of up to D tokens
    while (argc > a + 1 && argv[a][0] == '-') {
        if (!std::strcmp(argv[a], "-n"))
            gen = std::atoi(argv[a + 1]);
        else if (!std::strcmp(argv[a], "-b"))
            bsz = unsigned(std::atoi(argv[a + 1]));
        else if (!std::strcmp(argv[a], "-s"))
            spec = std::atoi(argv[a + 1]);
        else
            break;
        a += 2;
    }
    if (argc - a < 3) {
        std::fprintf(stderr, "usage: run_gpt2 [-n N] [-b B] IMAGE LOGITS_OUT tok...\n");
        return 2;
    }
    FileMem mem;
    FILE* f = std::fopen(argv[a], "rb");
    if (!f) return 2;
    std::fseek(f, 0, SEEK_END);
    mem.img.resize(std::ftell(f));
    std::fseek(f, 0, SEEK_SET);
    if (std::fread(mem.img.data(), 1, mem.img.size(), f) != mem.img.size()) return 2;
    std::fclose(f);
    static std::vector<std::uint64_t> work(1 << 18);  // 2 MB
    infer::Span region{reinterpret_cast<std::uint8_t*>(work.data()), std::uint32_t(work.size() * 8)};
    if (!infer::layout_workspace(bsz, &region, 1)) {
        std::fprintf(stderr, "workspace layout failed\n");
        return 2;
    }
    static infer::Model m;
    if (!infer::load(mem, m)) {
        std::fprintf(stderr, "bad image\n");
        return 2;
    }
    FILE* out = std::fopen(argv[a + 1], "wb");
    std::vector<std::int32_t> logits(m.vocab);
    std::vector<std::uint32_t> prompt;
    for (int i = a + 2; i < argc; ++i) prompt.push_back(std::uint32_t(std::atoi(argv[i])));
    std::vector<unsigned> positions;
    std::vector<std::uint32_t> gen_tokens;
    std::uint32_t pos = 0, next = 0;
    while (pos < prompt.size()) {
        const unsigned k = unsigned(std::min<std::size_t>(bsz, prompt.size() - pos));
        infer::StepResult r;
        infer::forward(mem, m, prompt.data() + pos, k, pos, 1, &r, logits.data());
        next = r.argmax;
        if (spec >= 0 && pos + k == prompt.size())
            std::printf("step %u tok %u next %u hash %08X\n", unsigned(pos + k - 1), prompt.back(), r.argmax, r.hash);
        pos += k;
        positions.push_back(pos - 1);
        std::fwrite(logits.data(), 4, m.vocab, out);
    }
    if (spec >= 0) {
        // speculative generation as on the calculator; prints "step" lines
        std::vector<std::uint32_t> hist(prompt);
        hist.push_back(next);
        unsigned passes = 0;
        while (int(hist.size() - prompt.size()) < gen + 1) {
            std::uint32_t toks[infer::max_batch];
            toks[0] = next;
            const unsigned nd = infer::draft(hist.data(), unsigned(hist.size()), toks + 1, unsigned(spec));
            infer::StepResult res[infer::max_batch];
            infer::forward(mem, m, toks, 1 + nd, pos, 1 + nd, res);
            ++passes;
            unsigned a = 0;
            while (a < nd && toks[1 + a] == res[a].argmax) ++a;
            for (unsigned i = 0; i <= a; ++i) {
                std::printf("step %u tok %u next %u hash %08X\n", pos + i, toks[i], res[i].argmax, res[i].hash);
                hist.push_back(res[i].argmax);
            }
            pos += a + 1;
            next = res[a].argmax;
        }
        std::printf("passes %u\n", passes);
        return 0;
    }
    for (int i = 0; i < gen; ++i, ++pos) {
        gen_tokens.push_back(next);
        next = infer::step(mem, m, next, pos, logits.data()).argmax;
        positions.push_back(pos);
        std::fwrite(logits.data(), 4, m.vocab, out);
    }
    gen_tokens.push_back(next);
    std::printf("pos");
    for (unsigned p : positions) std::printf(" %u", p);
    std::printf("\n");
    for (std::uint32_t t : gen_tokens) std::printf("%u ", t);
    std::printf("\n");
    std::fclose(out);
    return 0;
}
