// Native run of calc/infer/bpe.cpp: tests/test_bpe.py drives it.
//   run_bpe IMAGE < lines   (one text per line, \n written as \x01)
// prints the token ids of each line.
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "../../calc/infer/bpe.hpp"

struct FileMem : infer::Mem {
    std::vector<std::uint8_t> img;
    void read(std::uint32_t va, void* dst, std::uint32_t n) override { std::memcpy(dst, img.data() + va, n); }
    void write(std::uint32_t va, const void* src, std::uint32_t n) override { std::memcpy(img.data() + va, src, n); }
    const std::uint8_t* chunk(std::uint32_t va, std::uint32_t) override { return img.data() + va; }
};

int main(int argc, char** argv) {
    if (argc < 2)
        return 2;
    FileMem mem;
    FILE* f = std::fopen(argv[1], "rb");
    if (!f)
        return 2;
    std::fseek(f, 0, SEEK_END);
    mem.img.resize(std::ftell(f));
    std::fseek(f, 0, SEEK_SET);
    if (std::fread(mem.img.data(), 1, mem.img.size(), f) != mem.img.size())
        return 2;
    std::fclose(f);
    infer::Bpe b;
    if (!infer::bpe_load(mem, b)) {
        std::fprintf(stderr, "no BPE tables\n");
        return 2;
    }
    char line[4096];
    std::vector<std::uint32_t> out(4096);
    while (std::fgets(line, sizeof line, stdin)) {
        std::string s(line);
        if (!s.empty() && s.back() == '\n')
            s.pop_back();
        for (char& c : s)
            if (c == '\x01')
                c = '\n';
        const unsigned n = infer::bpe_encode(mem, b, reinterpret_cast<const std::uint8_t*>(s.data()),
                                             unsigned(s.size()), out.data(), unsigned(out.size()));
        for (unsigned i = 0; i < n; ++i) std::printf("%u ", out[i]);
        std::printf("\n");
    }
    return 0;
}
