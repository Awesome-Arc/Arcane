// route-stats MODEL.gguf TRACE.i32 N_PROMPT OUT.i32 [N_CTX]
//
// Research aid: reads the prompt, then steps through the trace's generated tokens one at a time (no graph) and
// writes the experts each token used at each visit, int32 [tokens][visits][n_used]. A speculative check of k
// tokens routes each of them as a step would, so windows of k consecutive tokens show what a check touches:
// distinct experts and tokens per expert (bench/route_stats.py).
#include "device.h"
#include "fast.h"
#include "gguf_file.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    try {
        if (argc < 5) {
            std::fprintf(stderr, "usage: %s MODEL.gguf TRACE.i32 N_PROMPT OUT.i32 [N_CTX]\n", argv[0]);
            return 2;
        }
        std::ifstream in(argv[2], std::ios::binary | std::ios::ate);
        const size_t n = (size_t) in.tellg() / sizeof(int32_t);
        in.seekg(0);
        std::vector<int> toks(n);
        in.read((char *) toks.data(), n * sizeof(int32_t));
        const int n0 = std::atoi(argv[3]);
        const int n_ctx = argc > 5 ? std::atoi(argv[5]) : (int) ((n + 1023) / 1024 * 1024 + 1024);

        ink::GgufFile f(argv[1]);
        sycl::queue q = ink::make_queue(false);
        ink::Model model(q, f, true);
        ink::FastEngine eng(q, model, n_ctx, false, 1024, std::getenv("INK_KV") ? std::atoi(std::getenv("INK_KV")) : 4);
        const int nu = eng.hp().n_used;
        std::vector<int32_t> out, ids(nu);
        eng.hook = [&](const std::string & name, const float * dev, int64_t cnt) {
            if (name.rfind("ffn_ids-", 0) != 0 || cnt != nu) return;
            q.memcpy(ids.data(), dev, nu * sizeof(int32_t)).wait();
            out.insert(out.end(), ids.begin(), ids.end());
        };
        eng.prefill(std::vector<int>(toks.begin(), toks.begin() + n0), 0);
        out.clear();  // the prompt path does not call the hook; keep only decode steps
        for (int pos = n0; pos < (int) n - 1; ++pos) eng.step(toks[pos], pos);
        std::ofstream o(argv[4], std::ios::binary);
        o.write((const char *) out.data(), out.size() * sizeof(int32_t));
        const size_t steps = n - 1 - n0, per = steps ? out.size() / steps : 0;
        std::printf("%zu steps, %zu ids a step (%zu visits x %d) -> %s\n", steps, per, per / nu, nu, argv[4]);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
