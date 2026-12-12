// dump-taps MODEL.gguf TOKENS.i32 OUT.f16 [N_CTX]
//
// Drafter research aid: reads the whole token sequence once (prefill) with the target hidden-state taps on and
// writes them as float16, token-major [N][4][D]: the inputs of visits 5, 23 and 41 and the final output-norm
// state (visit 48), the features DSpark and DFlash2 drafters condition on.
#include "device.h"
#include "fast.h"
#include "gguf_file.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

int main(int argc, char ** argv) {
    try {
        if (argc < 4) {
            std::fprintf(stderr, "usage: %s MODEL.gguf TOKENS.i32 OUT.f16 [N_CTX]\n", argv[0]);
            return 2;
        }
        std::ifstream in(argv[2], std::ios::binary | std::ios::ate);
        const size_t n = (size_t) in.tellg() / sizeof(int32_t);
        in.seekg(0);
        std::vector<int> toks(n);
        in.read((char *) toks.data(), n * sizeof(int32_t));
        const int n_ctx = argc > 4 ? std::atoi(argv[4]) : (int) ((n + 1023) / 1024 * 1024 + 1024);

        ink::GgufFile f(argv[1]);
        sycl::queue q = ink::make_queue(false);
        ink::Model model(q, f, true);
        ink::FastEngine eng(q, model, n_ctx, false, 256, std::getenv("INK_KV") ? std::atoi(std::getenv("INK_KV")) : 4);
        const size_t D = eng.hp().n_embd;
        std::vector<sycl::half> out(n * 4 * D);
        std::vector<float> tmp;
        eng.enable_taps([&](const float * feats, int cap, int cnt, int pos0, int) {
            tmp.resize((size_t) 4 * cap * D);
            q.memcpy(tmp.data(), feats, tmp.size() * sizeof(float)).wait();
            for (int t = 0; t < cnt; ++t)
                for (int k = 0; k < 4; ++k)
                    for (size_t d = 0; d < D; ++d)
                        out[(((size_t) (pos0 + t)) * 4 + k) * D + d] = (sycl::half) tmp[((size_t) k * cap + t) * D + d];
        });
        eng.prefill(toks, 0);
        q.wait();
        std::ofstream o(argv[3], std::ios::binary);
        o.write((const char *) out.data(), out.size() * sizeof(sycl::half));
        std::printf("%zu tokens, D=%zu -> %s\n", n, D, argv[3]);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
