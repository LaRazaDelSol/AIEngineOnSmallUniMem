#include "ps5lm/qwen4_embed.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    std::string dir = (argc > 1) ? argv[1] : "/home/steam/ps5lm/qwen4";
    std::string pref = (argc > 2) ? argv[2] : "qwen4_265";
    ps5lm::qwen4::EmbedNgramLoader ldr;
    ldr.open(dir, pref);

    const uint32_t ids[] = {760, 6511, 314, 9338, 369};
    float hyp[8192];
    float ng[2048];

    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t id : ids) {
        ldr.decode_embed_4stream(id, hyp);
        ldr.decode_ngram_step(id, ng);
    }
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 5.0;

    double e_l2 = 0.0, ng_l2 = 0.0;
    for (int i = 0; i < 8192; ++i) e_l2 += double(hyp[i]) * hyp[i];
    for (int i = 0; i < 2048; ++i) ng_l2 += double(ng[i]) * ng[i];
    std::printf("5-token embed+ngram avg: %.1f us/token | last_4stream_l2=%.4f (1stream=%.4f) | ngram_l2=%.4f\n",
                us, std::sqrt(e_l2), std::sqrt(e_l2) * 0.5, std::sqrt(ng_l2));
    return 0;
}
