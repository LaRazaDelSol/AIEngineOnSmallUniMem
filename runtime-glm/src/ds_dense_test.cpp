// ds_dense_test (S36) -- DS trunk EXL3 linears (K=6) on the PS5 GPU vs an f64 CPU reference, real tensors from
// <pack>_nonexpert.safetensors (turboderp 2.68bpw). Sequence: ds_lin_in -> exl3_xmv_k6 -> ds_lin_out.
//   ds_dense_test --model DIR --shaders DIR [--pack ds268] [--reps N] [tensor ...]
// default tensors: layers.0.attn.wq_a layers.0.attn.wq_b layers.0.attn.wo_b layers.0.ffn.shared_experts.w1
#include "ps5lm/vk.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace ps5lm;

static float h2f(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, f;
    if (e == 0) { if (!m) f = s << 31; else { e = 127 - 15 + 1; while (!(m & 1024)) { m <<= 1; --e; } m &= 1023; f = (s << 31) | (e << 23) | (m << 13); } }
    else if (e == 31) f = (s << 31) | 0x7F800000 | (m << 13);
    else f = (s << 31) | ((e - 15 + 127) << 23) | (m << 13);
    float r; std::memcpy(&r, &f, 4); return r;
}
static uint32_t window(const uint32_t* tile, int p, int K2) {
    const int bits = K2 * 128, words = bits / 32;
    int end;
    if (K2 % 2 == 0) end = (K2 / 2) * (p + 1);
    else { const int KA = K2 / 2; end = (p % 2) ? (2 * KA + 1) * (p + 1) / 2 : (2 * KA + 1) * p / 2 + KA; }
    end += bits;
    const int hi = (end - 1) / 32, lo = (end - 16) / 32, s = (hi + 1) * 32 - end;
    const uint64_t merged = (uint64_t(tile[lo % words]) << 32) | tile[hi % words];
    return uint32_t(merged >> s) & 0xFFFF;
}
static double mul1(uint32_t w) {
    const uint32_t p = w * 0x83DCD12Du;
    const double s = (p & 0xFF) + ((p >> 8) & 0xFF) + ((p >> 16) & 0xFF) + (p >> 24);
    return (1024.0 + s) * double(h2f(0x1EEE)) + double(h2f(0xC931));
}
static void had(std::vector<double>& v) {
    for (size_t b = 0; b < v.size(); b += 128)
        for (int h = 1; h < 128; h <<= 1)
            for (int i = 0; i < 128; ++i) if (!(i & h)) { double a = v[b + i], c = v[b + i + h]; v[b + i] = a + c; v[b + i + h] = a - c; }
    for (auto& q : v) q /= std::sqrt(128.0);
}

// minimal safetensors header lookup: byte range of one tensor (absolute file offsets) + its shape
struct TInfo { uint64_t a = 0, b = 0; std::vector<uint64_t> shape; };
static bool find_tensor(const std::string& hdr, uint64_t data0, const std::string& key, TInfo& t) {
    const std::string pat = "\"" + key + "\":{";
    const size_t i = hdr.find(pat);
    if (i == std::string::npos) return false;
    const size_t e = hdr.find('}', i);
    const std::string body = hdr.substr(i, e - i);
    const size_t so = body.find("\"shape\":["), oo = body.find("\"data_offsets\":[");
    if (so == std::string::npos || oo == std::string::npos) return false;
    t.shape.clear();
    for (const char* p = body.c_str() + so + 9; *p && *p != ']';) {
        char* q; t.shape.push_back(std::strtoull(p, &q, 10)); p = q; if (*p == ',') ++p;
    }
    char* q;
    t.a = data0 + std::strtoull(body.c_str() + oo + 16, &q, 10);
    t.b = data0 + std::strtoull(q + 1, &q, 10);
    return true;
}

int main(int argc, char** argv) {
    std::string model = ".", sd = "shaders", pack = "ds268";
    int reps = 50;
    uint32_t T = 0;
    std::vector<std::string> names;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model = argv[++i];
        else if (a == "--shaders" && i + 1 < argc) sd = argv[++i];
        else if (a == "--pack" && i + 1 < argc) pack = argv[++i];
        else if (a == "--reps" && i + 1 < argc) reps = std::stoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) T = uint32_t(std::stoul(argv[++i]));
        else names.push_back(a);
    }
    if (names.empty()) names = {"layers.0.attn.wq_a", "layers.0.attn.wq_b", "layers.0.attn.wo_b", "layers.0.ffn.shared_experts.w1"};
    const std::string path = model + "/" + pack + "_nonexpert.safetensors";
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) { std::perror(path.c_str()); return 1; }
    uint64_t hl = 0;
    if (::pread(fd, &hl, 8, 0) != 8) return 1;
    std::string hdr(hl, '\0');
    if (::pread(fd, hdr.data(), hl, 8) != ssize_t(hl)) return 1;

    vk::Ctx ctx;
    struct alignas(8) PcLin { uint64_t a, s, b; uint32_t rnd, ns, xs = 0, ts = 0; };
    struct alignas(8) PcMv { uint64_t slots, xin, out; uint32_t kt, nt, tr0, tr1, xs_e, xs_m, os_e, os_m; };
    auto pIn = ctx.pipeline(sd + "/ds_lin_in.spv", sizeof(PcLin), 0);
    auto pOut = ctx.pipeline(sd + "/ds_lin_out.spv", sizeof(PcLin), 0);
    auto pMv = ctx.pipeline(sd + "/exl3_xmv_k6.spv", sizeof(PcMv), 32);
    auto pMvS = ctx.pipeline(sd + "/exl3_xmv_k6_ks.spv", sizeof(PcMv), 32);
    struct alignas(8) PcXl { uint64_t ents, xin, out, plist; uint32_t kt, nt, tr0, tr1, xs_m, os_m, xstride, ostride; };
    auto pXl = ctx.pipeline(sd + "/exl3_xmvl_k6.spv", sizeof(PcXl), 32);
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);
    int bad = 0;
    for (const auto& nm : names) {
        TInfo su, sv, tr;
        if (!find_tensor(hdr, 8 + hl, nm + ".suh", su) || !find_tensor(hdr, 8 + hl, nm + ".svh", sv) ||
            !find_tensor(hdr, 8 + hl, nm + ".trellis", tr)) { std::fprintf(stderr, "%s: not found\n", nm.c_str()); ++bad; continue; }
        const uint32_t K = uint32_t(su.shape[0]), N = uint32_t(sv.shape[0]), K2 = uint32_t(tr.shape[2] / 8);
        if (K2 % 2) { std::fprintf(stderr, "%s: K2 %u (integer K only)\n", nm.c_str(), K2); ++bad; continue; }
        auto pMvK = ctx.pipeline(sd + "/exl3_xmv_k" + std::to_string(K2 / 2) + ".spv", sizeof(PcMv), 32);
        const uint64_t tb = tr.b - tr.a;
        auto wb = ctx.create(tb + 4096, true), sub = ctx.create(K * 2, true), svb = ctx.create(N * 2, true);
        if (::pread(fd, wb.map, tb, off_t(tr.a)) != ssize_t(tb) || ::pread(fd, sub.map, K * 2, off_t(su.a)) != ssize_t(K * 2) ||
            ::pread(fd, svb.map, N * 2, off_t(sv.a)) != ssize_t(N * 2)) { std::perror("pread"); return 1; }
        std::vector<float> x(K);
        for (auto& v : x) v = nd(rng);
        auto xb = ctx.create(K * 4, true), xt = ctx.create(K * 4, true), yt = ctx.create(N * 4 * 16, true), yb = ctx.create(N * 4, true),
             tab = ctx.create(64, true);
        std::memcpy(xb.map, x.data(), K * 4);
        static_cast<uint64_t*>(tab.map)[0] = wb.addr;
        uint32_t ks = 1;
        while (K2 == 12 && ks < 16 && (N / 32) * ks * 2 <= 640 && (K / 16) % (ks * 4) == 0) ks *= 2;
        PcLin pi{xb.addr, sub.addr, xt.addr, 0, 1}, po{yt.addr, svb.addr, yb.addr, 0, ks};
        PcMv pm{tab.addr, xt.addr, yt.addr, K / 16 / ks, N / 16, 0, 0, ks > 1 ? K / ks : 0, 0, ks > 1 ? N : 0, 0};
        auto record = [&](VkCommandBuffer cb) {
            vk::Ctx::dispatch(cb, pIn, &pi, K / 128); vk::Ctx::barrier(cb);
            if (ks > 1 && K2 == 12) vk::Ctx::dispatch(cb, pMvS, &pm, N / 32, 1, ks); else vk::Ctx::dispatch(cb, pMvK, &pm, N / 32, 1, 1);
            vk::Ctx::barrier(cb);
            vk::Ctx::dispatch(cb, pOut, &po, N / 128); vk::Ctx::barrier(cb);
        };
        { auto cb = ctx.cmd(); vk::Ctx::begin(cb); record(cb); vk::Ctx::end(cb); ctx.run(cb); vkFreeCommandBuffers(ctx.dev, ctx.pool, 1, &cb); }
        if (std::getenv("DS_ROWTEST")) {   // one-hot xt row r (k-tile 0): yt = decoded row r of W_inner; compare per column
            for (uint32_t r = 0; r < 16; r += 5) {
                std::vector<float> oh(K, 0.f);
                oh[r] = 1.f;
                std::memcpy(xt.map, oh.data(), K * 4);
                PcMv pm1{tab.addr, xt.addr, yt.addr, K / 16, N / 16, 0, 0, 0, 0, 0, 0};
                auto cb1 = ctx.cmd(); vk::Ctx::begin(cb1);
                vk::Ctx::dispatch(cb1, pMvK, &pm1, N / 32, 1, 1); vk::Ctx::barrier(cb1);
                vk::Ctx::end(cb1); ctx.run(cb1); vkFreeCommandBuffers(ctx.dev, ctx.pool, 1, &cb1);
                const float* g = static_cast<const float*>(yt.map);
                const uint32_t* T32 = static_cast<const uint32_t*>(wb.map);
                static const int drr[4] = {0, 1, 8, 9};
                int shown = 0, badc = 0;
                for (uint32_t nt = 0; nt < N / 16; ++nt)
                    for (int p2 = 0; p2 < 256; ++p2) {
                        const int t2 = p2 / 8, j2 = p2 % 8, rr = (t2 % 4) * 2 + drr[j2 % 4], cc = t2 / 4 + (j2 >= 4 ? 8 : 0);
                        if (uint32_t(rr) != r) continue;
                        const double ref = mul1(window(T32 + size_t(nt) * (N / 16 > 0 ? 1 : 1) * 4 * K2, p2, int(K2)));
                        const float gv = g[nt * 16 + cc];
                        if (std::fabs(gv - ref) > 1e-3) { ++badc; if (shown++ < 6) std::printf("  row %u nt %u col %d (t %d j %d): gpu %.5f cpu %.5f\n", r, nt, cc, t2, j2, gv, ref); }
                    }
                std::printf("row %u: %d / %u columns differ\n", r, badc, N);
            }
        }
        if (T) {   // batched: T vectors, weights read once per 64-vector entry
            std::vector<float> xb2(size_t(T) * K);
            for (auto& v : xb2) v = nd(rng);
            auto bx = ctx.create(size_t(T) * K * 4, true), bxt = ctx.create(size_t(T) * K * 4, true), byt = ctx.create(size_t(T) * N * 4, true),
                 by = ctx.create(size_t(T) * N * 4, true), ents = ctx.create(64 * 16, true), pl = ctx.create(size_t(T) * 4, true);
            std::memcpy(bx.map, xb2.data(), xb2.size() * 4);
            const uint32_t ne = (T + 63) / 64;
            struct LE { uint64_t slot; uint32_t n, p0; };
            for (uint32_t e = 0; e < ne; ++e) static_cast<LE*>(ents.map)[e] = {wb.addr, std::min(64u, T - e * 64), e * 64};
            for (uint32_t q = 0; q < T; ++q) static_cast<uint32_t*>(pl.map)[q] = q;
            PcLin bi{bx.addr, sub.addr, bxt.addr, 0, 1, K, K}, bo{byt.addr, svb.addr, by.addr, 0, 1, N, N};
            PcXl xl{ents.addr, bxt.addr, byt.addr, pl.addr, K / 16, N / 16, 0, 0, 0, 0, K * 4, N * 4};
            auto brec = [&](VkCommandBuffer cb) {
                vk::Ctx::dispatch(cb, pIn, &bi, K / 128, T); vk::Ctx::barrier(cb);
                vk::Ctx::dispatch(cb, pXl, &xl, N / 128, 1, ne); vk::Ctx::barrier(cb);
                vk::Ctx::dispatch(cb, pOut, &bo, N / 128, T); vk::Ctx::barrier(cb);
            };
            { auto cb = ctx.cmd(); vk::Ctx::begin(cb); brec(cb); vk::Ctx::end(cb); ctx.run(cb); vkFreeCommandBuffers(ctx.dev, ctx.pool, 1, &cb); }
            double worst = 0;
            const uint16_t* su16 = static_cast<const uint16_t*>(sub.map);
            const uint16_t* sv16 = static_cast<const uint16_t*>(svb.map);
            const uint32_t* T32 = static_cast<const uint32_t*>(wb.map);
            for (uint32_t q = 0; q < T; q += std::max(1u, T / 4)) {   // 4 vectors checked in f64
                std::vector<double> xd2(K), y2(N, 0.0);
                for (uint32_t i2 = 0; i2 < K; ++i2) xd2[i2] = double(xb2[size_t(q) * K + i2]) * h2f(su16[i2]);
                had(xd2);
                static const int dr2[4] = {0, 1, 8, 9};
                for (uint32_t kt = 0; kt < K / 16; ++kt)
                    for (uint32_t nt = 0; nt < N / 16; ++nt) {
                        const uint32_t* tile = T32 + (size_t(kt) * (N / 16) + nt) * 48;
                        for (int p2 = 0; p2 < 256; ++p2) {
                            const int t2 = p2 / 8, j2 = p2 % 8, r2 = (t2 % 4) * 2 + dr2[j2 % 4], c2 = t2 / 4 + (j2 >= 4 ? 8 : 0);
                            y2[nt * 16 + c2] += mul1(window(tile, p2, 12)) * xd2[kt * 16 + r2];
                        }
                    }
                had(y2);
                const float* o2 = static_cast<const float*>(by.map) + size_t(q) * N;
                double nu = 0, de = 0;
                for (uint32_t i2 = 0; i2 < N; ++i2) { const double r = y2[i2] * h2f(sv16[i2]); nu += (o2[i2] - r) * (o2[i2] - r); de += r * r; }
                worst = std::max(worst, std::sqrt(nu / de));
            }
            auto qp2 = ctx.timestamps(2);
            auto cb2 = ctx.cmd(); vk::Ctx::begin(cb2);
            vkCmdResetQueryPool(cb2, qp2, 0, 2);
            vkCmdWriteTimestamp(cb2, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp2, 0);
            for (int r = 0; r < reps; ++r) brec(cb2);
            vkCmdWriteTimestamp(cb2, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp2, 1);
            vk::Ctx::end(cb2); ctx.run(cb2);
            auto ts2 = ctx.read_ts(qp2, 2);
            const double us2 = double(ts2[1] - ts2[0]) * ctx.ts_period_ns * 1e-3 / reps;
            std::printf("batch %3u %-30s rel err %.2e %s  %8.1f us = %6.2f us/token  %6.2f TFMA/s\n", T, nm.c_str(), worst,
                        worst < 1e-4 ? "OK" : "MISMATCH", us2, us2 / T, double(K) * N * T / (us2 * 1e6));
            if (worst >= 1e-4) ++bad;
            continue;
        }
        // f64 reference on a sample of output columns (full K)
        const uint16_t* suh = static_cast<const uint16_t*>(sub.map);
        const uint16_t* svh = static_cast<const uint16_t*>(svb.map);
        std::vector<double> xd(K);
        for (uint32_t i = 0; i < K; ++i) xd[i] = double(x[i]) * h2f(suh[i]);
        had(xd);
        std::vector<double> y(N, 0.0);
        const uint32_t TW = 4 * K2, NT = N / 16;
        static const int dr[4] = {0, 1, 8, 9};
        const uint32_t* T = static_cast<const uint32_t*>(wb.map);
        for (uint32_t kt = 0; kt < K / 16; ++kt)
            for (uint32_t nt = 0; nt < NT; ++nt) {
                const uint32_t* tile = T + (size_t(kt) * NT + nt) * TW;
                for (int p = 0; p < 256; ++p) {
                    const int t = p / 8, j = p % 8, r = (t % 4) * 2 + dr[j % 4], c = t / 4 + (j >= 4 ? 8 : 0);
                    y[nt * 16 + c] += mul1(window(tile, p, int(K2))) * xd[kt * 16 + r];
                }
            }
        had(y);
        const float* o = static_cast<const float*>(yb.map);
        double num = 0, den = 0;
        for (uint32_t i = 0; i < N; ++i) { const double r = y[i] * h2f(svh[i]); num += (o[i] - r) * (o[i] - r); den += r * r; }
        const double rel = std::sqrt(num / den);
        auto qp = ctx.timestamps(2);
        auto cb = ctx.cmd(); vk::Ctx::begin(cb);
        vkCmdResetQueryPool(cb, qp, 0, 2);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp, 0);
        for (int r = 0; r < reps; ++r) record(cb);
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp, 1);
        vk::Ctx::end(cb); ctx.run(cb);
        auto ts = ctx.read_ts(qp, 2);
        const double us = double(ts[1] - ts[0]) * ctx.ts_period_ns * 1e-3 / reps;
        std::printf("ks %2u %-33s %5u -> %-6u rel err %.2e %s  %7.1f us  %6.1f GB/s\n", ks, nm.c_str(), K, N, rel, rel < 1e-4 ? "OK" : "MISMATCH",
                    us, double(tb) / (us * 1e3));
        if (rel >= 1e-4) ++bad;
    }
    ::close(fd);
    return bad ? 1 : 0;
}
