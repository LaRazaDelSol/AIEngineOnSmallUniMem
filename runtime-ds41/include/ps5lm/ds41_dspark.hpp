// ds41_dspark.hpp -- DSpark 3-stage MTP pack reader, E4M3->F16 codebook expander, and adaptive confidence scheduler.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace ps5lm::ds41 {

// IEEE-style FP8 E4M3FN -> IEEE FP16 (uint16_t) conversion matching pack_ds41.py.
inline uint16_t e4m3_to_f16_bits(uint8_t b) {
    const uint32_t s = (b & 0x80u) ? 0x8000u : 0u;
    const uint32_t e = (b >> 3) & 0x0Fu;
    const uint32_t m = b & 0x07u;
    float val = 0.0f;
    if (e == 0u) {
        val = (m / 8.0f) * (1.0f / 64.0f);
    } else if (e == 15u && m == 7u) {
        return 0u;   // NaN -> 0.0
    } else {
        val = (1.0f + m / 8.0f) * std::ldexp(1.0f, int(e) - 7);
    }
    if (val == 0.0f) return uint16_t(s);
    uint32_t fbits;
    std::memcpy(&fbits, &val, 4);
    const int exp = int((fbits >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = (fbits & 0x7FFFFFu) >> 13;
    if (exp <= 0) return uint16_t(s);
    if (exp >= 31) return uint16_t(s | 0x7BFFu);
    return uint16_t(s | (uint32_t(exp) << 10) | mant);
}

// Reader for ds41_dspark.pack (DS41MTP1): 3 raw DQVL blobs (128 experts x 3 payloads, 12-bit hVQ).
class DSparkPack {
public:
    static constexpr uint32_t N_TOWERS  = 3u;
    static constexpr uint32_t N_EXPERTS = 128u;
    static constexpr uint32_t NC        = 4096u;
    static constexpr uint32_t DIM       = 8u;

    struct PayloadSpan { uint64_t off = 0; uint32_t len = 0; };
    struct TowerMeta {
        uint64_t blob_off = 0;
        uint64_t cb_off = 0;
        uint32_t nc = 0;
        std::array<PayloadSpan, N_EXPERTS * 3u> spans{};
    };

    DSparkPack() = default;
    ~DSparkPack() { close(); }
    DSparkPack(const DSparkPack&) = delete;
    DSparkPack& operator=(const DSparkPack&) = delete;

    bool open(const std::string& path, uint16_t* cb_f16_out) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) return false;
        struct { char magic[8]; uint32_t ver, n_towers; } hdr{};
        if (::pread(fd_, &hdr, sizeof hdr, 0) != ssize_t(sizeof hdr) ||
            std::memcmp(hdr.magic, "DS41MTP1", 8) != 0 || hdr.n_towers != N_TOWERS) {
            close();
            return false;
        }
        const off_t file_sz = ::lseek(fd_, 0, SEEK_END);
        if (file_sz <= 16) { close(); return false; }

        uint64_t cur = 16u;
        max_pay_bytes_ = 0u;
        std::array<uint16_t, 256> lut{};
        for (uint32_t i = 0; i < 256u; ++i) lut[i] = e4m3_to_f16_bits(uint8_t(i));

        for (uint32_t t = 0; t < N_TOWERS; ++t) {
            uint32_t dh[4] = {};
            if (::pread(fd_, dh, sizeof dh, off_t(cur)) != ssize_t(sizeof dh) ||
                dh[0] != 0x4C565144u || dh[1] != 3u || dh[3] != N_EXPERTS) {
                close();
                return false;
            }
            std::array<uint64_t, N_EXPERTS * 3u> offs{};
            if (::pread(fd_, offs.data(), offs.size() * 8u, off_t(cur + 16u)) != ssize_t(offs.size() * 8u)) {
                close();
                return false;
            }
            std::vector<uint64_t> uoffs;
            uoffs.reserve(offs.size());
            for (uint64_t o : offs) if (o > 0u) uoffs.push_back(o);
            std::sort(uoffs.begin(), uoffs.end());
            uoffs.erase(std::unique(uoffs.begin(), uoffs.end()), uoffs.end());
            if (uoffs.empty()) { close(); return false; }

            // Read first DQV3 header to locate the tower's shared E4M3 codebook.
            struct __attribute__((packed)) Dqv3Hdr {
                uint32_t magic; uint16_t dim, nc; uint32_t rows, cols, flags, mnb; uint64_t cb_rel;
            } ph{};
            if (::pread(fd_, &ph, sizeof ph, off_t(cur + uoffs[0])) != ssize_t(sizeof ph) ||
                ph.magic != 0x33565144u || ph.dim != DIM || ph.nc != NC || ph.mnb != 12u || (ph.flags & 2u) != 0u) {
                close();
                return false;
            }
            // Compute last payload end to determine blob_len.
            Dqv3Hdr lh{};
            if (::pread(fd_, &lh, sizeof lh, off_t(cur + uoffs.back())) != ssize_t(sizeof lh)) {
                close();
                return false;
            }
            const uint32_t nidx = lh.cols >> 3;
            const uint32_t mrow = (nidx * 12u + 7u) >> 3;
            uint64_t blob_len = uoffs.back() + 32u + uint64_t(lh.rows) * 2u + uint64_t(lh.rows) * mrow;
            if (t + 1u < N_TOWERS) {
                uint8_t tail[64];
                const ssize_t nr = ::pread(fd_, tail, sizeof tail, off_t(cur + blob_len));
                for (ssize_t k = 0; k + 4 <= nr; ++k) {
                    uint32_t m = 0;
                    std::memcpy(&m, tail + k, 4);
                    if (m == 0x4C565144u) { blob_len += uint64_t(k); break; }
                }
            } else {
                blob_len = uint64_t(file_sz) - cur;
            }

            TowerMeta& tm = towers_[t];
            tm.blob_off = cur;
            tm.cb_off = cur + ph.cb_rel;
            tm.nc = ph.nc;
            for (uint32_t i = 0; i < N_EXPERTS * 3u; ++i) {
                const uint64_t po = offs[i];
                if (!po) continue;
                auto it = std::lower_bound(uoffs.begin(), uoffs.end(), po);
                const uint64_t next_o = (it + 1 != uoffs.end()) ? *(it + 1) : blob_len;
                tm.spans[i].off = cur + po;
                tm.spans[i].len = uint32_t(next_o - po);
                max_pay_bytes_ = std::max(max_pay_bytes_, tm.spans[i].len);
            }

            // Expand tower E4M3 codebook -> F16 directly into GPU buffer.
            if (cb_f16_out) {
                std::vector<uint8_t> raw_cb(NC * DIM);
                if (::pread(fd_, raw_cb.data(), raw_cb.size(), off_t(tm.cb_off)) != ssize_t(raw_cb.size())) {
                    close();
                    return false;
                }
                uint16_t* dst = cb_f16_out + size_t(t) * NC * DIM;
                for (size_t i = 0; i < raw_cb.size(); ++i) dst[i] = lut[raw_cb[i]];
            }
            cur += blob_len;
        }
        pay_stride_ = (max_pay_bytes_ + 63u) & ~63u;
        slot_bytes_ = pay_stride_ * 3u;
        active_ = true;
        return true;
    }

    void close() {
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        active_ = false;
    }

    bool active() const { return active_; }
    uint32_t pay_stride() const { return pay_stride_; }
    uint32_t slot_bytes() const { return slot_bytes_; }

    bool read_expert(uint32_t tower, uint32_t exp, uint8_t* dst) const {
        if (!active_ || tower >= N_TOWERS || exp >= N_EXPERTS) return false;
        const auto& tm = towers_[tower];
        for (uint32_t w = 0; w < 3u; ++w) {
            const auto& sp = tm.spans[exp * 3u + w];
            if (!sp.len) continue;
            if (::pread(fd_, dst + size_t(w) * pay_stride_, sp.len, off_t(sp.off)) != ssize_t(sp.len)) return false;
        }
        return true;
    }

private:
    int fd_ = -1;
    bool active_ = false;
    uint32_t max_pay_bytes_ = 0u, pay_stride_ = 0u, slot_bytes_ = 0u;
    std::array<TowerMeta, N_TOWERS> towers_{};
};

// Adaptive confidence scheduler ported from reference core_draft_sched.c / ds4_ds41_draft.inc.
struct DSparkSched {
    static constexpr uint32_t MAX_BLOCK = 5u;
    double   pred1 = 0.0, real1 = 0.0;
    double   ms[MAX_BLOCK + 2u] = {};
    uint32_t cnt[MAX_BLOCK + 2u] = {};
    double   draft_ms = 0.0;
    uint32_t draft_n = 0u;

    static float sigmoid(float c) { return std::isfinite(c) ? 1.0f / (1.0f + std::exp(-c)) : 0.0f; }

    void observe(const float* conf, bool hit) {
        pred1 += double(sigmoid(conf[0]));
        real1 += hit ? 1.0 : 0.0;
    }
    void record_verify(uint32_t n_rows, double elapsed_ms) {
        if (n_rows == 0u || n_rows > MAX_BLOCK + 1u || !(elapsed_ms > 0.0)) return;
        ms[n_rows] += elapsed_ms;
        cnt[n_rows]++;
    }
    void record_draft(double elapsed_ms) {
        if (elapsed_ms > 0.0) { draft_ms += elapsed_ms; draft_n++; }
    }
    bool fit(double& v1, double& tok) const {
        double W = 0.0, Sx = 0.0, Sy = 0.0, Sxx = 0.0, Sxy = 0.0;
        uint32_t nx = 0u;
        double x0 = 0.0;
        for (uint32_t n = 1u; n <= MAX_BLOCK + 1u; ++n) {
            if (!cnt[n]) continue;
            const double w = double(cnt[n]), x = double(n - 1u), y = ms[n] / w;
            if (nx == 0u) x0 = x;
            if (nx == 0u || x != x0) nx++;
            W += w; Sx += w * x; Sy += w * y; Sxx += w * x * x; Sxy += w * x * y;
        }
        if (W <= 0.0) return false;
        const double den = W * Sxx - Sx * Sx;
        if (nx < 2u || den <= 0.0) { v1 = Sy / W; tok = 0.0; return true; }
        tok = (W * Sxy - Sx * Sy) / den;
        v1 = (Sy - tok * Sx) / W;
        return true;
    }
    uint32_t pick_k(const float* conf, uint32_t block, float* value_out = nullptr) const {
        if (value_out) *value_out = 1.0f;
        if (block == 0u) return 0u;
        uint32_t nmeas = 0u, first = 0u;
        for (uint32_t n = 2u; n <= block + 1u; ++n) {
            if (cnt[n]) { if (!nmeas) first = n; nmeas++; }
        }
        if (nmeas == 0u) return block;
        if (nmeas == 1u && !cnt[1]) return first == 2u ? block : 1u;
        double v1 = 0.0, tok = 0.0;
        if (!fit(v1, tok)) return block;
        const double step = cnt[1] ? ms[1] / double(cnt[1]) : v1;
        const double draft = draft_n ? draft_ms / double(draft_n) : 0.0;
        if (!(step > 0.0)) return block;
        const float rho = pred1 > 0.0 ? float(real1 / pred1) : 1.0f;
        float surv = 1.0f, sum = 0.0f;
        double best = 1.0 / (draft + v1);
        uint32_t bestk = 0u;
        for (uint32_t j = 0u; j < block; ++j) {
            const float pj = rho * sigmoid(conf[j]);
            surv *= (pj < 1.0f ? pj : 1.0f);
            sum += surv;
            const double cost = draft + v1 + tok * double(j + 1u);
            const double val = (1.0 + double(sum)) / (cost > 0.0 ? cost : step);
            if (val > best) { best = val; bestk = j + 1u; }
        }
        if (value_out) *value_out = float(best * step);
        return bestk;
    }
};

} // namespace ps5lm::ds41
