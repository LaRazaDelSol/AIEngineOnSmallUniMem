// vis_test: vision_cpu.hpp against the numpy reference (_work/phase0/vis_ref.py).
//   vis_test SAFETENSORS... -- PATCHES.f32 GH GW REF.f32
// PATCHES.f32 = [gh*gw][1176] float32, REF.f32 = [gh*gw/4][4096] float32.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "ps5lm/vision_cpu.hpp"

static std::vector<float> rd(const char* p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    const size_t n = size_t(f.tellg());
    std::vector<float> v(n / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n));
    return v;
}

int main(int argc, char** argv) {
    ps5lm::vis::Store st;
    int i = 1;
    for (; i < argc && std::string(argv[i]) != "--"; ++i) st.add_file(argv[i]);
    ++i;
    const auto P = rd(argv[i]);
    const int gh = std::atoi(argv[i + 1]), gw = std::atoi(argv[i + 2]);
    const auto R = rd(argv[i + 3]);
    ps5lm::vis::Encoder enc(st);
    const size_t N = size_t(gh) * gw;
    const size_t sb = enc.scratch_bytes(N);
    std::vector<std::byte> mem(sb);
    ps5lm::vis::Arena ar{mem.data(), sb, 0};
    std::vector<float> out(N / 4 * 4096);
    const auto t0 = std::chrono::steady_clock::now();
    enc.encode(P.data(), gh, gw, out.data(), ar);
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double num = 0, den = 0, dot = 0, nr = 0, no = 0;
    for (size_t k = 0; k < out.size(); ++k) {
        const double a = out[k], b = R[k];
        num += (a - b) * (a - b); den += b * b; dot += a * b; nr += b * b; no += a * a;
    }
    std::printf("tensors %zu, N %zu, scratch %.0f MiB, %.2f s: rel err %.4e, cosine %.6f\n", st.size(), N, double(sb) / 1048576.0, s,
                std::sqrt(num / den), dot / std::sqrt(nr * no));
    return std::sqrt(num / den) < 1e-2 ? 0 : 1;
}
