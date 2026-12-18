// ds41_engram.hpp -- Exact DeepSeek-V4.1-Flash-1214 Engram n-gram hasher & MXFP4 NVMe streamer.
//
// Loads:
//   - ds41_engram_meta.bin  (~518 KiB): precomputed token_map[vocab], pad_id, multipliers[2][4],
//                                       primes[2][3][8], offsets[2][24]
//   - ds41_engram_mxfp4.bin (97.3 GiB): magic 'DS41ENG4', L1 (384,006,168 rows) + L14 (384,016,682 rows),
//                                       each row = 136 bytes (8 x 17B MXFP4 blocks = 256 dims).
//
// Per token, each Engram layer (L1, L14) hashes 24 rows (3 n-gram orders x 8 heads) = 3,264 bytes
// fetched lazily from NVMe via pread() into a host-visible staging buffer for ds41_engram.comp.
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>
#include <algorithm>
#include <atomic>
#include <thread>

namespace ps5lm::ds41 {

struct EngramMetaHeader {
    char     magic[8];        // "DS41EMET"
    uint32_t vocab_size;      // 129280
    uint32_t comp_vocab_size; // 99092
    uint32_t pad_id;          // token_map[2]
    uint32_t reserved;
    int64_t  multipliers[2][4];
    uint64_t primes[2][3][8];
    uint64_t offsets[2][24];
};

struct EngramTableHeader {
    char     magic[8];        // "DS41ENG4"
    uint32_t version;
    uint32_t row_bytes;       // 136
    uint64_t rows_l1;         // 384006168
    uint64_t rows_l14;        // 384016682
    uint64_t off_l1;          // byte offset of L1 table
    uint64_t off_l14;         // byte offset of L14 table
};

class EngramStreamer {
public:
    static constexpr uint32_t ROW_BYTES = 136u;
    static constexpr uint32_t N_HASH_COLS = 24u; // 3 n-gram orders (2,3,4) x 8 heads

    EngramStreamer() = default;
    ~EngramStreamer() { close(); }

    EngramStreamer(const EngramStreamer&) = delete;
    EngramStreamer& operator=(const EngramStreamer&) = delete;

    bool open(const std::string& meta_path, const std::string& bin_path) {
        close();
        FILE* mf = std::fopen(meta_path.c_str(), "rb");
        if (!mf) return false;
        if (std::fread(&meta_, sizeof(meta_), 1, mf) != 1 || std::memcmp(meta_.magic, "DS41EMET", 8) != 0) {
            std::fclose(mf);
            return false;
        }
        token_map_.resize(meta_.vocab_size);
        if (std::fread(token_map_.data(), sizeof(int32_t), meta_.vocab_size, mf) != meta_.vocab_size) {
            std::fclose(mf);
            return false;
        }
        std::fclose(mf);

        fd_ = ::open(bin_path.c_str(), O_RDONLY);
        if (fd_ < 0) return false;
        ::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);   // 136 B random rows: no readahead
        if (::pread(fd_, &tbl_, sizeof(tbl_), 0) != ssize_t(sizeof(tbl_)) ||
            std::memcmp(tbl_.magic, "DS41ENG4", 8) != 0) {
            ::close(fd_);
            fd_ = -1;
            return false;
        }
        active_ = true;
        return true;
    }

    void close() {
        if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
        active_ = false;
        hist_.clear();
    }

    bool active() const { return active_; }
    void reset() { hist_.clear(); }
    void truncate(size_t n) { if (n < hist_.size()) hist_.resize(n); }

    // Append new raw token ids to the compressed history and compute [nb, 2, 24] hash ids.
    void push_and_hash(const uint32_t* tok_ids, uint32_t nb, uint64_t out_hashes[/*nb * 2 * 24*/]) {
        size_t start_pos = hist_.size();
        hist_.resize(start_pos + nb);
        for (uint32_t b = 0; b < nb; ++b) {
            uint32_t t = tok_ids[b];
            hist_[start_pos + b] = (t < token_map_.size()) ? token_map_[t] : int32_t(meta_.pad_id);
        }
        for (uint32_t b = 0; b < nb; ++b) {
            size_t pos = start_pos + b;
            int64_t toks[4];
            bool blocked = false;
            for (uint32_t shift = 0; shift < 4u; ++shift) {
                int32_t src = (pos >= shift) ? hist_[pos - shift] : -1;
                if (pos < shift || src < 0) blocked = true;
                toks[shift] = blocked ? int64_t(meta_.pad_id) : int64_t(src);
            }
            // Reference v41_engram_hash (ds4-core engram.rs rows_masked): wrapping unsigned products, rolling XOR,
            // SIGNED modulo folded into [0, prime), plus the per-head offset.
            for (uint32_t l = 0; l < 2u; ++l) {
                int64_t prod[4];
                for (uint32_t k = 0; k < 4u; ++k)
                    prod[k] = int64_t(uint64_t(toks[k]) * uint64_t(meta_.multipliers[l][k]));
                int64_t rolling = prod[0];
                uint64_t* dst = out_hashes + (size_t(b) * 2u + l) * N_HASH_COLS;
                for (uint32_t i = 1u; i < 4u; ++i) {
                    rolling ^= prod[i];
                    for (uint32_t h = 0; h < 8u; ++h) {
                        const int64_t pr = int64_t(meta_.primes[l][i - 1u][h]);
                        int64_t r = rolling % pr;
                        if (r < 0) r += pr;
                        const uint32_t col = (i - 1u) * 8u + h;
                        dst[col] = uint64_t(r) + meta_.offsets[l][col];
                    }
                }
            }
        }
    }

    // Fetch 24 MXFP4 rows (24 * 136 = 3264 bytes) for each token b in [0..nb) for engram layer idx (0=L1, 1=L14).
    bool fetch_rows(uint32_t engram_idx, const uint64_t* hashes, uint32_t nb, uint8_t* dst_buf) {
        if (!active_ || engram_idx > 1u) return false;
        const uint64_t base_off = (engram_idx == 0u) ? tbl_.off_l1 : tbl_.off_l14;
        const uint64_t max_rows = (engram_idx == 0u) ? tbl_.rows_l1 : tbl_.rows_l14;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint64_t* row_ids = hashes + (size_t(b) * 2u + engram_idx) * N_HASH_COLS;
            uint8_t* out = dst_buf + size_t(b) * N_HASH_COLS * ROW_BYTES;
            for (uint32_t c = 0; c < N_HASH_COLS; ++c) {
                uint64_t r = row_ids[c];
                if (r >= max_rows) r %= max_rows;
                off_t off = off_t(base_off + r * ROW_BYTES);
                ssize_t n = ::pread(fd_, out + size_t(c) * ROW_BYTES, ROW_BYTES, off);
                if (n != ssize_t(ROW_BYTES)) {
                    std::memset(out + size_t(c) * ROW_BYTES, 0, ROW_BYTES);
                }
            }
        }
        reads_ += uint64_t(nb) * N_HASH_COLS;
        return true;
    }

    // Wide prefill: the same rows for nb tokens, split over `threads` workers (the NVMe serves them in parallel).
    void fetch_rows_par(uint32_t engram_idx, const uint64_t* hashes, uint32_t nb, uint8_t* dst_buf, unsigned threads) {
        if (!active_) return;
        threads = std::max(1u, std::min(threads, nb));
        std::vector<std::thread> th;
        const uint32_t per = (nb + threads - 1u) / threads;
        for (unsigned w = 0; w < threads; ++w) {
            const uint32_t b0 = w * per, b1 = std::min(nb, b0 + per);
            if (b0 >= b1) break;
            th.emplace_back([=, this] { fetch_rows(engram_idx, hashes + size_t(b0) * 2u * N_HASH_COLS, b1 - b0,
                                                   dst_buf + size_t(b0) * N_HASH_COLS * ROW_BYTES); });
        }
        for (auto& t : th) t.join();
    }

    uint64_t reads() const { return reads_; }

private:
    EngramMetaHeader  meta_{};
    EngramTableHeader tbl_{};
    std::vector<int32_t> token_map_;
    std::vector<int32_t> hist_;
    int fd_ = -1;
    bool active_ = false;
    std::atomic<uint64_t> reads_{0};
};

} // namespace ps5lm::ds41
