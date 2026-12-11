// vision_cpu.hpp (2026-11-18) -- GLM-5.3-Flash vision tower (transformers glm5_next Glm5NextVisionModel) on the PS5 CPU.
//
// Why the CPU: console RAM is full (the expert pool takes everything), so the encoder runs out of SCRATCH memory the
// engine borrows from the expert slab only while it encodes (glm_flash retires a run of slots, see vision_encode), with
// its weights streamed from the pack's own shards (EXL3 K=5 linears, BF16 qkv, F16 convs; ~0.5 GB, a few hundred ms of
// SSD). Eight Zen 2 cores with an AVX2 FMA blocked GEMM: ~0.8 TFLOP per 448x448 image.
//
// Numerics follow _work/phase0/vis_ref.py (numpy reference, EXL3 decoder verified against the pack's BF16 qkv):
//   EXL3 linear y = had128(had128(x * suh) @ Wi) * svh (+ bias), Wi = the trellis values (mul1 codebook, K = 5);
//   blocks: x += proj(attn(rope(rms_h(q)), rope(rms_h(k)), v)); x += down(silu(min(g, 10)) * clip(u, +-10));
//   post RMSNorm; downsample = Conv2d 2x2 over each merge block (rows 4i..4i+3 = (kh, kw)); merger: proj, LayerNorm,
//   GELU (erf), SwiGLU (clamped). Attention is bidirectional inside one (gh, gw) segment.
#pragma once
#include <immintrin.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace ps5lm::vis {

inline float h2f(uint16_t h) {
    const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 31u, m = h & 0x3FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else { float f = std::ldexp(float(m), -24); std::memcpy(&u, &f, 4); u |= s; }
    } else if (e == 31) u = s | 0x7F800000u | (m << 13);
    else u = s | ((e + 112u) << 23) | (m << 13);
    float f; std::memcpy(&f, &u, 4); return f;
}
inline float bf2f(uint16_t b) { const uint32_t u = uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }
inline uint16_t f2bf(float f) { uint32_t u; std::memcpy(&u, &f, 4); u += 0x7FFFu + ((u >> 16) & 1u); return uint16_t(u >> 16); }

// ------------------------------------------------------------------ threads
inline unsigned n_threads() {
    static unsigned n = [] { const unsigned h = std::thread::hardware_concurrency(); return h > 4 ? h - 2 : (h ? h : 1); }();
    return n;
}
inline void par(size_t n, const std::function<void(size_t, size_t)>& f) {   // f(begin, end) over [0, n) in chunks
    const unsigned T = std::min<size_t>(n_threads(), std::max<size_t>(n, 1));
    if (T <= 1) { f(0, n); return; }
    std::vector<std::thread> th;
    for (unsigned t = 0; t < T; ++t) {
        const size_t a = n * t / T, b = n * (t + 1) / T;
        if (a < b) th.emplace_back([&f, a, b] { f(a, b); });
    }
    for (auto& x : th) x.join();
}

// ------------------------------------------------------------------ GEMM: C[M][N] (+)= A[M][K] * B[K][N], row-major
// Each thread owns 64-column blocks; per KC = 256 slice it packs B into four kc x 16 panels (64 KB, L2) and runs a 6 x 16
// AVX2 FMA micro-kernel over all M rows (the 6 x kc A tile is reused by the four panels from L1). N % 16 == 0.
namespace detail {
constexpr int KC = 256;
inline void k6x16(int kc, const float* A, size_t lda, const float* B, float* C, size_t ldc, int mr, bool acc) {
    __m256 c[6][2];
    for (int i = 0; i < 6; ++i) { c[i][0] = _mm256_setzero_ps(); c[i][1] = _mm256_setzero_ps(); }
    if (mr == 6) {
        for (int k = 0; k < kc; ++k) {
            const __m256 b0 = _mm256_loadu_ps(B + k * 16), b1 = _mm256_loadu_ps(B + k * 16 + 8);
            for (int i = 0; i < 6; ++i) {
                const __m256 a = _mm256_broadcast_ss(A + i * lda + k);
                c[i][0] = _mm256_fmadd_ps(a, b0, c[i][0]);
                c[i][1] = _mm256_fmadd_ps(a, b1, c[i][1]);
            }
        }
    } else {
        for (int k = 0; k < kc; ++k) {
            const __m256 b0 = _mm256_loadu_ps(B + k * 16), b1 = _mm256_loadu_ps(B + k * 16 + 8);
            for (int i = 0; i < mr; ++i) {
                const __m256 a = _mm256_broadcast_ss(A + i * lda + k);
                c[i][0] = _mm256_fmadd_ps(a, b0, c[i][0]);
                c[i][1] = _mm256_fmadd_ps(a, b1, c[i][1]);
            }
        }
    }
    for (int i = 0; i < mr; ++i) {
        float* p = C + i * ldc;
        if (acc) { c[i][0] = _mm256_add_ps(c[i][0], _mm256_loadu_ps(p)); c[i][1] = _mm256_add_ps(c[i][1], _mm256_loadu_ps(p + 8)); }
        _mm256_storeu_ps(p, c[i][0]);
        _mm256_storeu_ps(p + 8, c[i][1]);
    }
}
}  // namespace detail

inline void gemm(size_t M, size_t N, size_t K, const float* A, size_t lda, const float* B, size_t ldb, float* C, size_t ldc, bool acc) {
    if (N % 16) throw std::runtime_error("vision gemm: N % 16");
    const size_t nb = (N + 63) / 64;
    // few column blocks (small N) -> also split rows
    const size_t mparts = nb >= n_threads() ? 1 : std::max<size_t>(1, std::min<size_t>(n_threads() / std::max<size_t>(nb, 1), (M + 5) / 6));
    par(nb * mparts, [&](size_t w0, size_t w1) {
        std::vector<float> pk(size_t(detail::KC) * 64);
        for (size_t w = w0; w < w1; ++w) {
            const size_t bn = w / mparts, mp = w % mparts;
            const size_t n0 = bn * 64, nw = std::min<size_t>(64, N - n0), np = nw / 16;
            const size_t m0 = (M * mp / mparts) / 6 * 6, m1 = mp + 1 == mparts ? M : (M * (mp + 1) / mparts) / 6 * 6;
            for (size_t k0 = 0; k0 < K; k0 += detail::KC) {
                const int kc = int(std::min<size_t>(detail::KC, K - k0));
                for (size_t p = 0; p < np; ++p)
                    for (int k = 0; k < kc; ++k) std::memcpy(&pk[(p * detail::KC + k) * 16], B + (k0 + k) * ldb + n0 + p * 16, 64);
                for (size_t m = m0; m < m1; m += 6) {
                    const int mr = int(std::min<size_t>(6, m1 - m));
                    for (size_t p = 0; p < np; ++p)
                        detail::k6x16(kc, A + m * lda + k0, lda, &pk[p * detail::KC * 16], C + m * ldc + n0 + p * 16, ldc, mr, acc || k0 > 0);
                }
            }
        }
    });
}

// ------------------------------------------------------------------ tensors (safetensors shards, pread on demand)
struct Tensor { int fd = -1; uint64_t off = 0, bytes = 0; std::string dtype; std::vector<int64_t> shape; };

class Store {
public:
    void add_file(const std::string& path) {
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("vision: open " + path);
        uint64_t n = 0;
        if (::pread(fd, &n, 8, 0) != 8 || n > (64u << 20)) throw std::runtime_error("vision: header " + path);
        std::string h(n, '\0');
        if (::pread(fd, h.data(), n, 8) != ssize_t(n)) throw std::runtime_error("vision: header " + path);
        // minimal JSON walk: "name":{"dtype":"X","shape":[..],"data_offsets":[a,b]}
        size_t i = 0;
        while ((i = h.find('"', i)) != std::string::npos) {
            const size_t j = h.find('"', i + 1);
            const std::string key = h.substr(i + 1, j - i - 1);
            i = j + 1;
            if (key.rfind("model.visual.", 0) != 0) { if (key == "__metadata__") { i = h.find('}', i); } continue; }
            const size_t e = h.find('}', i);
            const std::string v = h.substr(i, e - i);
            Tensor t; t.fd = fd;
            auto str = [&](const char* k) { size_t a = v.find(k); a = v.find('"', v.find(':', a) + 1); return v.substr(a + 1, v.find('"', a + 1) - a - 1); };
            auto nums = [&](const char* k) { std::vector<int64_t> r; size_t a = v.find(k); a = v.find('[', a); const size_t b = v.find(']', a);
                                             std::string s = v.substr(a + 1, b - a - 1); size_t p = 0;
                                             while (p < s.size()) { while (p < s.size() && (s[p] == ',' || s[p] == ' ')) ++p; if (p >= s.size()) break;
                                                                    size_t q = p; while (q < s.size() && s[q] != ',') ++q; r.push_back(std::stoll(s.substr(p, q - p))); p = q; }
                                             return r; };
            t.dtype = str("\"dtype\"");
            t.shape = nums("\"shape\"");
            const auto off = nums("\"data_offsets\"");
            t.off = 8 + n + uint64_t(off[0]);
            t.bytes = uint64_t(off[1] - off[0]);
            t_[key] = t;
            i = e;
        }
    }
    bool has(const std::string& k) const { return t_.count("model.visual." + k) != 0; }
    const Tensor& at(const std::string& k) const {
        auto it = t_.find("model.visual." + k);
        if (it == t_.end()) throw std::runtime_error("vision: missing tensor model.visual." + k);
        return it->second;
    }
    void read(const Tensor& t, void* dst) const {
        uint64_t done = 0;
        while (done < t.bytes) {
            const ssize_t r = ::pread(t.fd, static_cast<char*>(dst) + done, size_t(std::min<uint64_t>(t.bytes - done, 64u << 20)), off_t(t.off + done));
            if (r <= 0) throw std::runtime_error("vision: read");
            done += uint64_t(r);
        }
    }
    // a small tensor as float (F16 / BF16 / F32)
    std::vector<float> f32(const std::string& k) const {
        const Tensor& t = at(k);
        std::vector<uint8_t> raw(t.bytes);
        read(t, raw.data());
        const size_t n = t.dtype == "F32" ? t.bytes / 4 : t.bytes / 2;
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) {
            if (t.dtype == "F32") std::memcpy(&out[i], &raw[i * 4], 4);
            else { uint16_t u; std::memcpy(&u, &raw[i * 2], 2); out[i] = t.dtype == "BF16" ? bf2f(u) : h2f(u); }
        }
        return out;
    }
    size_t size() const { return t_.size(); }

private:
    std::map<std::string, Tensor> t_;
};

// ------------------------------------------------------------------ scratch arena (borrowed slab memory)
struct Arena {
    std::byte* base = nullptr; size_t cap = 0, used = 0;
    float* f(size_t n) {
        const size_t b = (n * 4 + 255) / 256 * 256;
        if (used + b > cap) throw std::runtime_error("vision: scratch exhausted (" + std::to_string((used + b) >> 20) + " MiB needed, " + std::to_string(cap >> 20) + " MiB borrowed)");
        float* p = reinterpret_cast<float*>(base + used);
        used += b;
        return p;
    }
};

// ------------------------------------------------------------------ the model
class Encoder {
public:
    static constexpr int D = 1024, NH = 16, HD = 64, DEPTH = 24, OUTD = 4096, PI = 10240, PDIM = 1176;
    static constexpr float SWL = 10.0f, EPS = 1e-5f, THETA = 10000.0f;

    explicit Encoder(Store& s) : s_(s) {}

    // patches [N][1176] (reference order) of ONE (gh, gw) segment -> out [N / 4][4096] float. `ar` = scratch.
    void encode(const float* patches, int gh, int gw, float* out, Arena& ar) {
        const size_t N = size_t(gh) * gw, N4 = N / 4;
        const size_t mark = ar.used;
        float* x = ar.f(N * D);
        float* h = ar.f(N * D);
        float* qkv = ar.f(N * 3 * D);
        float* wbuf = ar.f(wcap_);
        // patch embed: Conv3d(3, 1024, (2, 14, 14)) == x = P @ W^T + b
        {
            const auto w = s_.f32("patch_embed.proj.weight");   // [1024][1176]
            for (size_t k = 0; k < PDIM; ++k) for (int n = 0; n < D; ++n) wbuf[k * D + n] = w[size_t(n) * PDIM + k];
            gemm(N, D, PDIM, patches, PDIM, wbuf, D, x, D, false);
            add_bias(x, N, D, s_.f32("patch_embed.proj.bias").data());
        }
        std::vector<float> cosv(N * HD), sinv(N * HD);
        rope(gh, gw, cosv.data(), sinv.data());
        for (int b = 0; b < DEPTH; ++b) {
            const std::string p = "blocks." + std::to_string(b) + ".";
            rms(x, h, N, D, s_.f32(p + "norm1.weight").data());
            // qkv: the pack's BF16 [3072][1024] (unquantized) -> W^T
            {
                const Tensor& t = s_.at(p + "attn.qkv.weight");
                const size_t mk = ar.used;
                uint16_t* raw = reinterpret_cast<uint16_t*>(ar.f(t.bytes / 4 + 1));
                s_.read(t, raw);
                par(D, [&](size_t k0, size_t k1) { for (size_t k = k0; k < k1; ++k) for (int n = 0; n < 3 * D; ++n) wbuf[k * 3 * D + n] = bf2f(raw[size_t(n) * D + k]); });
                ar.used = mk;
                gemm(N, 3 * D, D, h, D, wbuf, 3 * D, qkv, 3 * D, false);
                add_bias(qkv, N, 3 * D, s_.f32(p + "attn.qkv.bias").data());
            }
            const auto qn = s_.f32(p + "attn.q_norm.weight"), kn = s_.f32(p + "attn.k_norm.weight");
            par(N, [&](size_t r0, size_t r1) {
                for (size_t r = r0; r < r1; ++r)
                    for (int hh = 0; hh < NH; ++hh) {
                        float* q = qkv + r * 3 * D + hh * HD;
                        float* k = q + D;
                        head_norm_rope(q, qn.data(), &cosv[r * HD], &sinv[r * HD]);
                        head_norm_rope(k, kn.data(), &cosv[r * HD], &sinv[r * HD]);
                    }
            });
            attention(qkv, h, N, ar);   // h = attention output [N][1024]
            linear(p + "attn.proj", h, N, D, D, x, true, wbuf, ar);   // x += proj(o)
            rms(x, h, N, D, s_.f32(p + "norm2.weight").data());
            mlp(p + "mlp", h, x, N, wbuf, ar, D, 4096, true);         // x += down(...)
        }
        rms(x, x, N, D, s_.f32("post_layernorm.weight").data());
        // downsample Conv2d(1024, 4096, 2, 2): row block 4i..4i+3 = (kh, kw) -> y[i] = [x_4i | x_4i+1 | x_4i+2 | x_4i+3] @ Wd
        float* y = qkv;   // [N4][4096] fits in qkv (N * 3072 >= N/4 * 4096)
        {
            const Tensor& t = s_.at("downsample.weight");   // F16 [4096][1024][2][2]
            const size_t mk = ar.used;
            uint16_t* raw = reinterpret_cast<uint16_t*>(ar.f(t.bytes / 4 + 1));
            s_.read(t, raw);
            const size_t KD = 4 * size_t(D), cw = std::max<size_t>(16, wcap_ / KD / 16 * 16);
            for (size_t n0 = 0; n0 < OUTD; n0 += cw) {
                const size_t nw = std::min<size_t>(cw, OUTD - n0);
                par(KD, [&](size_t k0, size_t k1) {
                    for (size_t k = k0; k < k1; ++k) {
                        const size_t kh = k / (2 * D), kw = (k / D) % 2, c = k % D;
                        for (size_t n = 0; n < nw; ++n) wbuf[k * nw + n] = h2f(raw[(((n0 + n) * D + c) * 2 + kh) * 2 + kw]);
                    }
                });
                gemm(N4, nw, KD, x, KD, wbuf, nw, tmp_cols(y, n0), OUTD, false);
            }
            ar.used = mk;
            add_bias(y, N4, OUTD, s_.f32("downsample.bias").data());
        }
        // merger: proj (EXL3, no bias) -> LayerNorm -> GELU -> SwiGLU (EXL3 gate/up/down, no bias)
        float* z = h;   // [N4][4096] fits in h (N * 1024 == N4 * 4096)
        linear("merger.proj", y, N4, OUTD, OUTD, z, false, wbuf, ar);
        {
            const auto lw = s_.f32("merger.post_projection_norm.weight"), lb = s_.f32("merger.post_projection_norm.bias");
            par(N4, [&](size_t r0, size_t r1) {
                for (size_t r = r0; r < r1; ++r) {
                    float* v = z + r * OUTD;
                    double mu = 0, var = 0;
                    for (int i = 0; i < OUTD; ++i) mu += v[i];
                    mu /= OUTD;
                    for (int i = 0; i < OUTD; ++i) var += (v[i] - mu) * (v[i] - mu);
                    var /= OUTD;
                    const float is = float(1.0 / std::sqrt(var + EPS));
                    for (int i = 0; i < OUTD; ++i) {
                        const float t = (v[i] - float(mu)) * is * lw[i] + lb[i];
                        v[i] = 0.5f * t * (1.0f + std::erf(t * 0.70710678118654752f));
                    }
                }
            });
        }
        std::memset(out, 0, N4 * OUTD * 4);
        mlp("merger", z, out, N4, wbuf, ar, OUTD, PI, false);
        ar.used = mark;
    }

    // scratch bytes an encode of N patches needs (the engine borrows this many slab bytes)
    size_t scratch_bytes(size_t N) const {
        auto al = [](size_t n) { return (n * 4 + 255) / 256 * 256; };
        const size_t R = std::min<size_t>(N, kRows), R4 = std::min<size_t>(N / 4, kRows), N4 = N / 4;
        const size_t base = al(N * D) * 2 + al(N * 3 * D) + al(wcap_);
        const size_t phase = std::max({
            al(kQ * (N + 16)) + al(size_t(HD) * (N + 16)) * 2 + al(kQ * HD) * 2,   // attention (keys padded to 16)
            al(N * D) * 2,                                                           // attn.proj (xs + ys)
            al(R * 4096) * 3 + al(R * D),                                            // block MLP: g, u + down's xs, ys
            al(N4 * OUTD),                                                           // merger.proj xs
            al(R4 * PI) * 3 + al(R4 * OUTD)});                                       // merger MLP
        return base + phase + al(size_t(OUTD) * D * 4 / 2) + (1u << 20);   // + the largest raw tensor (downsample F16)
    }

private:
    static constexpr size_t kRows = 1024;   // MLP row chunk
    static constexpr size_t kQ = 256;       // attention query chunk
    const size_t wcap_ = size_t(4) << 20;   // weight scratch floats (16 MiB)
    Store& s_;

    static float* tmp_cols(float* y, size_t n0) { return y + n0; }

    static void add_bias(float* x, size_t M, size_t N, const float* b) {
        par(M, [&](size_t r0, size_t r1) { for (size_t r = r0; r < r1; ++r) for (size_t n = 0; n < N; ++n) x[r * N + n] += b[n]; });
    }
    static void rms(const float* x, float* y, size_t M, size_t N, const float* w) {
        par(M, [&](size_t r0, size_t r1) {
            for (size_t r = r0; r < r1; ++r) {
                const float* a = x + r * N;
                double ss = 0;
                for (size_t i = 0; i < N; ++i) ss += double(a[i]) * a[i];
                const float is = float(1.0 / std::sqrt(ss / double(N) + EPS));
                float* o = y + r * N;
                for (size_t i = 0; i < N; ++i) o[i] = a[i] * is * w[i];
            }
        });
    }
    static void head_norm_rope(float* v, const float* w, const float* c, const float* s) {
        double ss = 0;
        for (int i = 0; i < HD; ++i) ss += double(v[i]) * v[i];
        const float is = float(1.0 / std::sqrt(ss / HD + EPS));
        float t[HD];
        for (int i = 0; i < HD; ++i) t[i] = v[i] * is * w[i];
        for (int i = 0; i < HD; ++i) {
            const float rh = i < HD / 2 ? -t[i + HD / 2] : t[i - HD / 2];
            v[i] = t[i] * c[i] + rh * s[i];
        }
    }
    static void rope(int gh, int gw, float* cs, float* sn) {
        // positions block-major over 2x2 merge blocks; inv_freq over head_dim/2 = 32 (16 freqs), [h | w] then repeated
        const int SD = HD / 2;
        float inv[16];
        for (int i = 0; i < 16; ++i) inv[i] = float(1.0 / std::pow(double(THETA), double(2 * i) / SD));
        size_t r = 0;
        for (int bh = 0; bh < gh / 2; ++bh)
            for (int bw = 0; bw < gw / 2; ++bw)
                for (int ih = 0; ih < 2; ++ih)
                    for (int iw = 0; iw < 2; ++iw, ++r) {
                        const double hp = bh * 2 + ih, wp = bw * 2 + iw;
                        for (int i = 0; i < 16; ++i) {
                            const double fh = hp * inv[i], fw = wp * inv[i];
                            for (int rep = 0; rep < 2; ++rep) {
                                cs[r * HD + rep * 32 + i] = float(std::cos(fh)); sn[r * HD + rep * 32 + i] = float(std::sin(fh));
                                cs[r * HD + rep * 32 + 16 + i] = float(std::cos(fw)); sn[r * HD + rep * 32 + 16 + i] = float(std::sin(fw));
                            }
                        }
                    }
    }
    // bidirectional attention of one segment: qkv [N][3][16][64] -> o [N][1024]. Keys padded to Np = N rounded up to 16
    // (zero K / V rows, scores -inf) so both products run on the blocked GEMM for any grid (a 3996-patch PDF page fell back
    // to a scalar loop: 306 s).
    void attention(const float* qkv, float* o, size_t N, Arena& ar) {
        const size_t mark = ar.used;
        const size_t Np = (N + 15) / 16 * 16;
        float* S = ar.f(kQ * Np);
        float* Kt = ar.f(size_t(HD) * Np);
        float* Vh = ar.f(size_t(HD) * Np);
        float* Qh = ar.f(kQ * HD);
        float* Oh = ar.f(kQ * HD);
        const float sc = 1.0f / std::sqrt(float(HD));
        std::memset(Kt, 0, size_t(HD) * Np * 4);
        std::memset(Vh, 0, size_t(HD) * Np * 4);
        for (int hh = 0; hh < NH; ++hh) {
            par(N, [&](size_t r0, size_t r1) {
                for (size_t r = r0; r < r1; ++r)
                    for (int d = 0; d < HD; ++d) {
                        Kt[size_t(d) * Np + r] = qkv[r * 3 * D + D + hh * HD + d];
                        Vh[r * HD + d] = qkv[r * 3 * D + 2 * D + hh * HD + d];
                    }
            });
            for (size_t q0 = 0; q0 < N; q0 += kQ) {
                const size_t qn = std::min(kQ, N - q0);
                for (size_t r = 0; r < qn; ++r) for (int d = 0; d < HD; ++d) Qh[r * HD + d] = qkv[(q0 + r) * 3 * D + hh * HD + d] * sc;
                gemm(qn, Np, HD, Qh, HD, Kt, Np, S, Np, false);
                par(qn, [&](size_t r0, size_t r1) {
                    for (size_t r = r0; r < r1; ++r) {
                        float* s = S + r * Np;
                        float mx = -1e30f;
                        for (size_t k = 0; k < N; ++k) mx = std::max(mx, s[k]);
                        double z = 0;
                        for (size_t k = 0; k < N; ++k) { s[k] = std::exp(s[k] - mx); z += s[k]; }
                        const float iz = float(1.0 / z);
                        for (size_t k = 0; k < N; ++k) s[k] *= iz;
                        for (size_t k = N; k < Np; ++k) s[k] = 0.0f;
                    }
                });
                gemm(qn, HD, Np, S, Np, Vh, HD, Oh, HD, false);
                for (size_t r = 0; r < qn; ++r) std::memcpy(o + (q0 + r) * D + hh * HD, Oh + r * HD, HD * 4);
            }
        }
        ar.used = mark;
    }

    // ---- EXL3 linear: out (+)= had(had(x * suh) @ Wi) * svh (+ bias), Wi decoded per column chunk into wbuf
    static void fwht128(float* v) {
        for (int len = 1; len < 128; len <<= 1)
            for (int i = 0; i < 128; i += len << 1)
                for (int j = i; j < i + len; ++j) { const float a = v[j], b = v[j + len]; v[j] = a + b; v[j + len] = a - b; }
        const float s = 0.08838834764831845f;   // 1 / sqrt(128)
        for (int i = 0; i < 128; ++i) v[i] *= s;
    }
    void decode_cols(const uint32_t* words, int KT, int NT, int TW, int K2, size_t n0, size_t nw, float* W) const {
        // W[k][n - n0] for n in [n0, n0 + nw), every k (vis_ref / bake.exl3_weight decoder; mul1 codebook)
        const float sc = h2f(0x1EEE), of = h2f(0xC931);
        const int bits = K2 * 128, nwords = bits / 32;
        static const int dr[4] = {0, 1, 8, 9};
        const size_t t0 = n0 / 16, t1 = (n0 + nw) / 16;
        par(size_t(KT), [&](size_t a, size_t b) {
            for (size_t kt = a; kt < b; ++kt)
                for (size_t nt = t0; nt < t1; ++nt) {
                    const uint32_t* w = &words[(kt * NT + nt) * TW];
                    for (int p = 0; p < 256; ++p) {
                        int end;
                        if (K2 % 2 == 0) end = (K2 / 2) * (p + 1);
                        else { const int KA = K2 / 2; end = (p % 2) ? (2 * KA + 1) * (p + 1) / 2 : (2 * KA + 1) * p / 2 + KA; }
                        end += bits;
                        const int hi = (end - 1) / 32, lo = (end - 16) / 32, s = ((end - 1) / 32 + 1) * 32 - end;
                        const uint64_t merged = (uint64_t(w[lo % nwords]) << 32) | w[hi % nwords];
                        const uint32_t st = uint32_t((merged >> s) & 0xFFFFu);
                        const uint32_t pr = st * 0x83DCD12Du;
                        const uint32_t ss = (pr & 0xFFu) + ((pr >> 8) & 0xFFu) + ((pr >> 16) & 0xFFu) + (pr >> 24);
                        const float val = (1024.0f + float(ss)) * sc + of;
                        const int tt = p / 8, j = p % 8;
                        const int r = (tt % 4) * 2 + dr[j % 4], c = tt / 4 + (j >= 4 ? 8 : 0);
                        W[(kt * 16 + r) * nw + (nt * 16 + c - n0)] = val;
                    }
                }
        });
    }
    void linear(const std::string& name, const float* x, size_t M, size_t K, size_t N, float* out, bool acc, float* wbuf, Arena& ar) {
        const Tensor& tt = s_.at(name + ".trellis");
        const int KT = int(tt.shape[0]), NT = int(tt.shape[1]), TW16 = int(tt.shape[2]);
        const int K2 = TW16 / 8, TW = TW16 / 2;
        if (size_t(KT) * 16 != K || size_t(NT) * 16 != N) throw std::runtime_error("vision: shape " + name);
        const auto suh = s_.f32(name + ".suh"), svh = s_.f32(name + ".svh");
        std::vector<float> bias;
        if (s_.has(name + ".bias")) bias = s_.f32(name + ".bias");
        const size_t mark = ar.used;
        const uint32_t* words = reinterpret_cast<const uint32_t*>(ar.f(tt.bytes / 4));
        s_.read(tt, const_cast<uint32_t*>(words));
        float* xs = ar.f(M * K);   // had(x * suh)
        par(M, [&](size_t r0, size_t r1) {
            for (size_t r = r0; r < r1; ++r) {
                float* v = xs + r * K;
                for (size_t k = 0; k < K; ++k) v[k] = x[r * K + k] * suh[k];
                for (size_t k = 0; k < K; k += 128) fwht128(v + k);
            }
        });
        float* ys = acc ? ar.f(M * N) : out;   // had(. @ Wi) before scaling
        const size_t cw = std::max<size_t>(128, wcap_ / K / 128 * 128);
        for (size_t n0 = 0; n0 < N; n0 += cw) {
            const size_t nw = std::min(cw, N - n0);
            decode_cols(words, KT, NT, TW, K2, n0, nw, wbuf);
            gemm(M, nw, K, xs, K, wbuf, nw, ys + n0, N, false);
        }
        par(M, [&](size_t r0, size_t r1) {
            for (size_t r = r0; r < r1; ++r) {
                float* v = ys + r * N;
                for (size_t n = 0; n < N; n += 128) fwht128(v + n);
                float* o = out + r * N;
                for (size_t n = 0; n < N; ++n) {
                    const float t = v[n] * svh[n] + (bias.empty() ? 0.0f : bias[n]);
                    o[n] = acc ? o[n] + t : t;
                }
            }
        });
        ar.used = mark;
    }
    // out (+)= down(silu(min(gate(x), 10)) * clip(up(x), +-10)), rows in chunks of kRows
    void mlp(const std::string& p, const float* x, float* out, size_t M, float* wbuf, Arena& ar, size_t Din, size_t Dh, bool /*acc*/) {
        const size_t mark = ar.used;
        const size_t R = std::min(M, kRows);
        float* g = ar.f(R * Dh);
        float* u = ar.f(R * Dh);
        for (size_t r0 = 0; r0 < M; r0 += R) {
            const size_t rn = std::min(R, M - r0);
            linear(p + ".gate_proj", x + r0 * Din, rn, Din, Dh, g, false, wbuf, ar);
            linear(p + ".up_proj", x + r0 * Din, rn, Din, Dh, u, false, wbuf, ar);
            par(rn, [&](size_t a, size_t b) {
                for (size_t r = a; r < b; ++r)
                    for (size_t i = 0; i < Dh; ++i) {
                        const float gg = std::min(g[r * Dh + i], SWL), uu = std::clamp(u[r * Dh + i], -SWL, SWL);
                        g[r * Dh + i] = gg / (1.0f + std::exp(-gg)) * uu;
                    }
            });
            linear(p + ".down_proj", g, rn, Dh, Din, out + r0 * Din, true, wbuf, ar);
        }
        ar.used = mark;
    }
};

}  // namespace ps5lm::vis
