#pragma once
// qwen4_embed.hpp -- CPU-side EXL3 ring-trellis decoder for Qwen4-35B-A3B:
//   1) embed_tokens (367.5 MiB, K=6, 8x256 groups + signs) -- mapped into /dev/ps5lowmem (0 GPU VRAM!)
//   2) ngram_embedding (19.37 GiB, K=8, 16x128 heads)      -- NVMe pread (~2 KiB/token)
// Bit-exact with exllamav3 ngram_codec.py and modeling_qwen4_moe.py (SplitMix64 + prime head sizes).
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace ps5lm::qwen4 {

inline float f16_to_f32(uint16_t h) {
    uint32_t s = uint32_t(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; --e; }
            m &= 0x3FFu;
            u = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

struct Mul1Codebook {
    float val[65536];
    Mul1Codebook() {
        const float k_inv = f16_to_f32(0x1EEEu);
        const float k_bias = f16_to_f32(0xC931u);
        for (uint32_t s = 0; s < 65536u; ++s) {
            uint32_t p = uint32_t((uint64_t(s) * 0x83DCD12Dull) & 0xFFFFFFFFull);
            uint32_t bs = (p & 255u) + ((p >> 8) & 255u) + ((p >> 16) & 255u) + ((p >> 24) & 255u);
            val[s] = (1024.0f + float(bs)) * k_inv + k_bias;
        }
    }
};

inline void fwht_inplace(float* x, int n) {
    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += h * 2) {
            for (int j = 0; j < h; ++j) {
                float u = x[i + j];
                float v = x[i + j + h];
                x[i + j] = u + v;
                x[i + j + h] = u - v;
            }
        }
    }
    float inv = 1.0f / std::sqrt(float(n));
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

template <int DIM, int K>
inline void decode_ring(const uint16_t* packed, const Mul1Codebook& cb, float* out) {
    constexpr int WORDS = (DIM * K) / 16;
    constexpr uint32_t MASK = (1u << K) - 1u;
    constexpr int STEPS = (15 + K) / K;
    const float scale = f16_to_f32(packed[0]);
    const uint16_t* stream = packed + 1;
    uint32_t sym[DIM];
    for (int i = 0; i < DIM; ++i) {
        int bit = i * K;
        int w0 = bit >> 4;
        int w1 = (w0 + 1) % WORDS;
        int sh = bit & 15;
        uint32_t win = uint32_t(stream[w0]) | (uint32_t(stream[w1]) << 16);
        sym[i] = (win >> sh) & MASK;
    }
    for (int i = 0; i < DIM; ++i) {
        uint32_t st = 0;
        for (int j = 0; j < STEPS; ++j) {
            int src = (i - j + DIM) % DIM;
            st |= sym[src] << (j * K);
        }
        out[i] = cb.val[st & 0xFFFFu] * scale;
    }
}

struct EmbedNgramLoader {
    Mul1Codebook cb;
    int emb_fd = -1;
    int ng_fd = -1;
    int lowmem_fd = -1;
    uint8_t* lowmem_base = nullptr;
    uint64_t lowmem_bytes = 0;
    uint8_t* lowmem_extra = nullptr;
    uint64_t lowmem_extra_bytes = 0;
    const uint8_t* emb_mem = nullptr;   // 367.5 MiB embed_tokens in /dev/ps5lowmem
    // Direct-mapped N-gram row cache in remaining /dev/ps5lowmem (~384 MiB WB CPU RAM)
    struct NgCacheEnt { uint64_t key; uint16_t packed[65]; uint16_t pad[3]; }; // 144 B
    NgCacheEnt* ng_cache = nullptr;
    uint64_t ng_cache_cap = 0;
    uint64_t emb_tr_off = 0;
    float signs[8 * 256]{};
    uint64_t shard_off[128]{};

    // N-gram hashing state (modeling_qwen4_moe.py L750-908)
    static constexpr uint32_t EOS = 248044u;
    static constexpr uint64_t ROWS_PER_SHARD = 1250028ull;
    uint64_t mults[3]{};
    uint64_t head_sizes[16]{};
    uint64_t head_offs[16]{};
    float head_bias[16 * 128]{};
    uint32_t hist[2]{EOS, EOS};

    static uint64_t splitmix64(uint64_t v) {
        v += 0x9E3779B97F4A7C15ull;
        v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
        v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
        return v ^ (v >> 31);
    }
    static bool is_prime(uint64_t n) {
        if (n < 2) return false;
        if ((n & 1) == 0) return n == 2;
        for (uint64_t d = 3; d * d <= n; d += 2) if (n % d == 0) return false;
        return true;
    }

    void init_hash(uint64_t seed = 42ull) {
        const uint64_t max_long = (1ull << 63) - 1ull;
        const uint64_t half_bound = (max_long / 248320ull) / 2ull;
        for (int i = 0; i < 3; ++i) {
            uint64_t v = seed + 0x9E3779B97F4A7C15ull * uint64_t(i + 1);
            mults[i] = 2ull * (splitmix64(v) % half_bound) + 1ull;
        }
        uint64_t p = 10000000ull - 1ull;
        uint64_t tot = 0;
        for (int h = 0; h < 16; ++h) {
            do { ++p; } while (!is_prime(p));
            head_sizes[h] = p;
            head_offs[h] = tot;
            tot += p;
        }
    }

    void reset_context() { hist[0] = EOS; hist[1] = EOS; }

    static std::string read_st_header(int fd, uint64_t& base_out) {
        uint64_t hlen = 0;
        if (::pread(fd, &hlen, 8, 0) != 8) throw std::runtime_error("safetensors header read failed");
        std::string hdr(hlen, '\0');
        if (::pread(fd, hdr.data(), hlen, 8) != ssize_t(hlen)) throw std::runtime_error("safetensors json read failed");
        base_out = 8 + hlen;
        return hdr;
    }

    static uint64_t find_offset(const std::string& hdr, const std::string& key, uint64_t base) {
        auto pos = hdr.find("\"" + key + "\"");
        if (pos == std::string::npos) throw std::runtime_error("missing tensor: " + key);
        auto dp = hdr.find("\"data_offsets\":", pos);
        auto lb = hdr.find('[', dp);
        return base + std::stoull(hdr.substr(lb + 1));
    }

    void open(const std::string& dir, const std::string& prefix, uint64_t reserve_lowmem_bytes = 0) {
        init_hash();
        emb_fd = ::open((dir + "/" + prefix + "_embed.safetensors").c_str(), O_RDONLY);
        if (emb_fd < 0) throw std::runtime_error("cannot open embed safetensors");
        uint64_t eb = 0;
        std::string eh = read_st_header(emb_fd, eb);
        emb_tr_off = find_offset(eh, "model.language_model.embed_tokens.trellis", eb);
        uint64_t signs_off = find_offset(eh, "model.language_model.embed_tokens.signs", eb);
        uint16_t raw_s[8 * 256];
        if (::pread(emb_fd, raw_s, sizeof(raw_s), signs_off) != sizeof(raw_s))
            throw std::runtime_error("signs read failed");
        for (int i = 0; i < 8 * 256; ++i) signs[i] = f16_to_f32(raw_s[i]);

        ng_fd = ::open((dir + "/ngram_embedding.safetensors").c_str(), O_RDONLY);
        if (ng_fd < 0) throw std::runtime_error("cannot open ngram_embedding.safetensors");
        uint64_t nb = 0;
        std::string nh = read_st_header(ng_fd, nb);
        const std::string ng_p = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.";
        auto read_i64 = [&](const std::string& name, uint64_t* dst, size_t n) {
            uint64_t off = find_offset(nh, ng_p + name, nb);
            if (::pread(ng_fd, dst, n * 8, off) != ssize_t(n * 8))
                throw std::runtime_error("ngram meta read failed: " + name);
        };
        read_i64("layer_multipliers", mults, 3);
        read_i64("head_vocab_sizes", head_sizes, 16);
        read_i64("head_offsets", head_offs, 16);
        {
            uint64_t off = find_offset(nh, ng_p + "head_bias", nb);
            uint16_t raw_hb[16 * 128];
            if (::pread(ng_fd, raw_hb, sizeof(raw_hb), off) != sizeof(raw_hb))
                throw std::runtime_error("head_bias read failed");
            for (int i = 0; i < 16 * 128; ++i) head_bias[i] = f16_to_f32(raw_hb[i]);
        }
        for (int s = 0; s < 128; ++s) {
            std::string k = ng_p + "shard_" + std::to_string(s) + ".trellis";
            shard_off[s] = find_offset(nh, k, nb);
        }

        // S31 /dev/ps5lowmem (752 MiB CPU-only WB GDDR6): pin embed_tokens (367.5 MiB) + N-gram cache (~384 MiB)
        uint64_t tier_avail = 0;
        { std::ifstream tf("/sys/module/ps5lowmem/parameters/tier_bytes"); tf >> tier_avail; }
        const uint64_t emb_bytes = 248320ull * 776ull * 2ull;  // 385,392,640 B (~367.5 MiB)
        if (tier_avail >= emb_bytes) {
            lowmem_fd = ::open("/dev/ps5lowmem", O_RDWR | O_CLOEXEC);
            if (lowmem_fd >= 0) {
                tier_avail &= ~uint64_t(4095);
                void* p = ::mmap(nullptr, tier_avail, PROT_READ | PROT_WRITE, MAP_SHARED, lowmem_fd, 0);
                if (p != MAP_FAILED) {
                    lowmem_base = static_cast<uint8_t*>(p);
                    lowmem_bytes = tier_avail;
                    uint64_t done = 0;
                    while (done < emb_bytes) {
                        size_t chunk = std::min<size_t>(16u << 20, emb_bytes - done);
                        ssize_t r = ::pread(emb_fd, lowmem_base + done, chunk, emb_tr_off + done);
                        if (r <= 0) break;
                        done += size_t(r);
                    }
                    if (done == emb_bytes) {
                        emb_mem = lowmem_base;
                        ::posix_fadvise(emb_fd, 0, 0, POSIX_FADV_DONTNEED);
                        uint64_t rem_off = (emb_bytes + 4095ull) & ~4095ull;
                        uint64_t rem = (lowmem_bytes > rem_off) ? (lowmem_bytes - rem_off) : 0;
                        uint64_t res_b = reserve_lowmem_bytes & ~4095ull;
                        if (res_b > 0 && rem > res_b + (32ull << 20)) {
                            lowmem_extra = lowmem_base + lowmem_bytes - res_b;
                            lowmem_extra_bytes = res_b;
                            rem -= res_b;
                        }
                        uint64_t cap = rem / sizeof(NgCacheEnt);
                        if (cap >= 1024) {
                            ng_cache = reinterpret_cast<NgCacheEnt*>(lowmem_base + rem_off);
                            ng_cache_cap = cap;
                            for (uint64_t i = 0; i < cap; ++i) ng_cache[i].key = ~0ull;
                        }
                        std::fprintf(stderr, "[qwen4] /dev/ps5lowmem: %.1f MiB used (embed %.1f MiB + ngram %.1f MiB + L2 pool %.1f MiB)\n",
                                     double(emb_bytes + (ng_cache ? cap * sizeof(NgCacheEnt) : 0) + lowmem_extra_bytes) / (1 << 20),
                                     double(emb_bytes) / (1 << 20),
                                     double(ng_cache ? cap * sizeof(NgCacheEnt) : 0) / (1 << 20),
                                     double(lowmem_extra_bytes) / (1 << 20));
                    }
                }
            }
        }
    }

    void decode_embed_4stream(uint32_t token_id, float out_8192[8192]) const {
        uint16_t row_buf[776];
        const uint16_t* row = row_buf;
        if (emb_mem) {
            row = reinterpret_cast<const uint16_t*>(emb_mem + uint64_t(token_id) * sizeof(row_buf));
        } else {
            if (::pread(emb_fd, row_buf, sizeof(row_buf), emb_tr_off + uint64_t(token_id) * sizeof(row_buf)) != sizeof(row_buf))
                throw std::runtime_error("embed pread failed");
        }
        float e[2048];
        for (int g = 0; g < 8; ++g) {
            float* dst = e + g * 256;
            decode_ring<256, 6>(row + g * 97, cb, dst);
            fwht_inplace(dst, 256);
            for (int i = 0; i < 256; ++i) dst[i] *= signs[g * 256 + i];
        }
        for (int s = 0; s < 4; ++s) std::memcpy(out_8192 + s * 2048, e, 2048 * sizeof(float));
    }

    void decode_ngram_step(uint32_t token_id, float out_2048[2048]) {
        uint32_t t0 = token_id;
        uint32_t t1 = (hist[1] == EOS) ? EOS : hist[1];
        uint32_t t2 = (hist[1] == EOS || hist[0] == EOS) ? EOS : hist[0];
        hist[0] = hist[1];
        hist[1] = token_id;

        uint16_t packed[65];
        for (int ngram = 2; ngram <= 3; ++ngram) {
            uint64_t mixed = (uint64_t(t0) * mults[0]) ^ (uint64_t(t1) * mults[1]);
            if (ngram == 3) mixed ^= (uint64_t(t2) * mults[2]);
            int base_h = (ngram - 2) * 8;
            for (int h = 0; h < 8; ++h) {
                uint64_t gid = (mixed % head_sizes[base_h + h]) + head_offs[base_h + h];
                const uint16_t* row_p = packed;
                if (ng_cache) {
                    uint64_t idx = (((gid * 0x9E3779B97F4A7C15ull) >> 32) * ng_cache_cap) >> 32;
                    NgCacheEnt& ent = ng_cache[idx];
                    if (ent.key == gid) {
                        row_p = ent.packed;
                    } else {
                        uint64_t sid = gid / ROWS_PER_SHARD;
                        uint64_t loc = gid % ROWS_PER_SHARD;
                        if (::pread(ng_fd, ent.packed, sizeof(packed), shard_off[sid] + loc * sizeof(packed)) != sizeof(packed))
                            throw std::runtime_error("ngram pread failed");
                        ent.key = gid;
                        row_p = ent.packed;
                    }
                } else {
                    uint64_t sid = gid / ROWS_PER_SHARD;
                    uint64_t loc = gid % ROWS_PER_SHARD;
                    if (::pread(ng_fd, packed, sizeof(packed), shard_off[sid] + loc * sizeof(packed)) != sizeof(packed))
                        throw std::runtime_error("ngram pread failed");
                }
                float* dst = out_2048 + (base_h + h) * 128;
                decode_ring<128, 8>(row_p, cb, dst);
                const float* hb = head_bias + (base_h + h) * 128;
                for (int d = 0; d < 128; ++d) dst[d] += hb[d];
            }
        }
    }

    ~EmbedNgramLoader() {
        if (lowmem_base) ::munmap(lowmem_base, lowmem_bytes);
        if (lowmem_fd >= 0) ::close(lowmem_fd);
        if (emb_fd >= 0) ::close(emb_fd);
        if (ng_fd >= 0) ::close(ng_fd);
    }
};

}  // namespace ps5lm::qwen4
