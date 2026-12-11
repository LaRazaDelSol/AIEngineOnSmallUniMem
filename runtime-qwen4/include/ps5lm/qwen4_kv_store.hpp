#pragma once
// qwen4_kv_store.hpp -- M2b NVMe KV spill pager (1M context) + crash-safe persistent SessionStore.
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace ps5lm::qwen4 {

// 4-token block-paged NVMe KV spill pager for contexts beyond RAM-resident capacity (up to 1,048,576).
// Each 4-token block is stored contiguously across all QSA+MTP layers in one 4KiB-aligned record (~24 KiB for Q4).
class KvSpillPager {
public:
    bool active = false;
    int fd = -1;
    std::string path;
    uint32_t max_blocks = 0;
    uint32_t res_blocks = 0;
    uint32_t n_layers = 0;        // 10 (no MTP) or 11 (with MTP)
    uint64_t kv_pos_bytes = 0;    // 528 (Q4), 1040 (Q8), 2048 (FP16)
    uint64_t blk_layer_bytes = 0; // 4 * kv_pos_bytes
    uint64_t disk_stride = 0;     // 4KiB-aligned (n_layers * blk_layer_bytes)
    uint32_t* kv_map = nullptr;   // GPU-visible [max_blocks] u32 map
    uint8_t* qsa_base = nullptr;
    uint8_t* mtp_base = nullptr;
    uint64_t qsa_layer_stride = 0; // res_ctx * kv_pos_bytes

    std::vector<int32_t> blk_to_slot;
    std::vector<int32_t> slot_to_blk;
    std::vector<uint8_t> blk_dirty;
    std::vector<uint8_t> blk_flushed;  // 1 = block has real data on NVMe (safe to pread)
    std::vector<uint32_t> slot_pin;
    std::vector<uint8_t> slot_ref;
    std::vector<uint32_t> free_slots;
    std::vector<uint8_t> io_buf;
    uint32_t pin_epoch = 1;
    uint32_t clock_hand = 0;
    uint32_t n_evicted_live = 0;
    uint64_t stat_evicts = 0, stat_loads = 0, stat_warn = 0;
    bool has_spilled() const { return active && n_evicted_live > 0; }

    ~KvSpillPager() { close(); }

    void close() {
        if (fd >= 0) { ::close(fd); fd = -1; }
        if (!path.empty()) { ::unlink(path.c_str()); path.clear(); }
        active = false;
    }

    void init(const std::string& spill_path, uint32_t max_ctx, uint32_t res_ctx,
              uint32_t n_qsa_layers, uint64_t pos_bytes,
              uint32_t* gpu_map_ptr, uint8_t* qsa_ptr, uint8_t* mtp_ptr) {
        close();
        max_blocks = (max_ctx + 3u) / 4u;
        res_blocks = res_ctx / 4u;
        n_layers = n_qsa_layers;
        kv_pos_bytes = pos_bytes;
        blk_layer_bytes = 4ull * pos_bytes;
        disk_stride = (uint64_t(n_layers) * blk_layer_bytes + 4095ull) & ~4095ull;
        kv_map = gpu_map_ptr;
        qsa_base = qsa_ptr;
        mtp_base = mtp_ptr;
        qsa_layer_stride = uint64_t(res_ctx) * pos_bytes;

        path = spill_path;
        fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) throw std::runtime_error("KvSpillPager: cannot open " + path);
        io_buf.resize(disk_stride, 0);
        reset();
        active = true;
        std::fprintf(stderr, "[qwen4] NVMe KV spill active: %s (max_ctx=%u, resident=%u, %.1f KiB/4-tok blk)\n",
                     path.c_str(), max_ctx, res_ctx, double(disk_stride) / 1024.0);
    }

    void reset() {
        blk_to_slot.assign(max_blocks, -1);
        slot_to_blk.assign(res_blocks, -1);
        blk_dirty.assign(res_blocks, 0);
        blk_flushed.assign(max_blocks, 0);
        slot_pin.assign(res_blocks, 0);
        slot_ref.assign(res_blocks, 0);
        free_slots.resize(res_blocks);
        for (uint32_t i = 0; i < res_blocks; ++i) free_slots[i] = res_blocks - 1u - i;
        pin_epoch = 1;
        clock_hand = 0;
        n_evicted_live = 0;
        if (kv_map) {
            for (uint32_t b = 0; b < max_blocks; ++b) kv_map[b] = 0xFFFFFFFFu;
        }
        if (fd >= 0) (void)::ftruncate(fd, 0);
    }

    // Release all RAM & NVMe blocks belonging to logical range [b0, b1) (e.g., when a batch slot resets).
    void free_block_range(uint32_t b0, uint32_t b1) {
        if (!active) return;
        if (b1 > max_blocks) b1 = max_blocks;
        for (uint32_t b = b0; b < b1; ++b) {
            int32_t ps = blk_to_slot[b];
            if (ps >= 0) {
                slot_to_blk[ps] = -1;
                blk_dirty[ps] = 0;
                slot_pin[ps] = 0;
                slot_ref[ps] = 0;
                free_slots.push_back(uint32_t(ps));
                blk_to_slot[b] = -1;
                if (kv_map) kv_map[b] = 0xFFFFFFFFu;
            } else if (blk_flushed[b]) {
                if (n_evicted_live > 0) --n_evicted_live;
            }
            blk_flushed[b] = 0;
        }
    }

    // Gather the 4-token record of the block in slot `s` from GPU -> io_buf (all layers).
    void gather_slot(uint32_t s) {
        const uint64_t off_in_layer = uint64_t(s) * blk_layer_bytes;
        for (uint32_t l = 0; l < 10u && l < n_layers; ++l)
            std::memcpy(io_buf.data() + uint64_t(l) * blk_layer_bytes,
                        qsa_base + uint64_t(l) * qsa_layer_stride + off_in_layer, blk_layer_bytes);
        if (n_layers > 10u && mtp_base)
            std::memcpy(io_buf.data() + 10ull * blk_layer_bytes, mtp_base + off_in_layer, blk_layer_bytes);
    }
    // Scatter io_buf -> GPU for the block now in slot `s` (all layers).
    void scatter_slot(uint32_t s) {
        const uint64_t off_in_layer = uint64_t(s) * blk_layer_bytes;
        for (uint32_t l = 0; l < 10u && l < n_layers; ++l)
            std::memcpy(qsa_base + uint64_t(l) * qsa_layer_stride + off_in_layer,
                        io_buf.data() + uint64_t(l) * blk_layer_bytes, blk_layer_bytes);
        if (n_layers > 10u && mtp_base)
            std::memcpy(mtp_base + off_in_layer, io_buf.data() + 10ull * blk_layer_bytes, blk_layer_bytes);
    }

    void flush_slot(uint32_t s) {
        int32_t b = slot_to_blk[s];
        if (b < 0 || !blk_dirty[s]) return;
        gather_slot(s);
        ssize_t w = ::pwrite(fd, io_buf.data(), disk_stride, off_t(uint64_t(b) * disk_stride));
        if (w != ssize_t(disk_stride)) throw std::runtime_error("KvSpillPager: pwrite failed");
        blk_dirty[s] = 0;
        blk_flushed[b] = 1;
        ++stat_evicts;
    }

    void load_block_into_slot(uint32_t b, uint32_t s) {
        ssize_t r = ::pread(fd, io_buf.data(), disk_stride, off_t(uint64_t(b) * disk_stride));
        if (r != ssize_t(disk_stride)) throw std::runtime_error("KvSpillPager: pread failed");
        scatter_slot(s);
        blk_dirty[s] = 0;
        if (n_evicted_live > 0) --n_evicted_live;
        ++stat_loads;
    }

    inline void touch_pin(int32_t s) { slot_pin[s] = pin_epoch; slot_ref[s] = 1; }

    uint32_t alloc_slot(uint32_t b) {
        if (!free_slots.empty()) {
            uint32_t s = free_slots.back();
            free_slots.pop_back();
            blk_to_slot[b] = int32_t(s);
            slot_to_blk[s] = int32_t(b);
            kv_map[b] = s;
            touch_pin(int32_t(s));
            return s;
        }
        for (uint32_t tries = 0; tries < res_blocks * 2u; ++tries) {
            uint32_t s = clock_hand;
            clock_hand = (clock_hand + 1u < res_blocks) ? (clock_hand + 1u) : 0u;
            if (slot_pin[s] == pin_epoch) continue;
            if (slot_ref[s]) { slot_ref[s] = 0; continue; }
            if (slot_to_blk[s] >= 0) {
                flush_slot(s);
                uint32_t old_b = uint32_t(slot_to_blk[s]);
                blk_to_slot[old_b] = -1;
                kv_map[old_b] = 0xFFFFFFFFu;
                if (blk_flushed[old_b]) ++n_evicted_live;
            }
            blk_to_slot[b] = int32_t(s);
            slot_to_blk[s] = int32_t(b);
            kv_map[b] = s;
            touch_pin(int32_t(s));
            return s;
        }
        throw std::runtime_error("KvSpillPager: no unpinned slot available");
    }

    void ensure_write_range(uint32_t pos0, uint32_t nb) {
        if (!active || nb == 0) return;
        ++pin_epoch;
        uint32_t b0 = pos0 >> 2u;
        uint32_t b1 = (pos0 + nb - 1u) >> 2u;
        for (uint32_t b = b0; b <= b1; ++b) {
            int32_t s = blk_to_slot[b];
            if (s >= 0) {
                touch_pin(s);
                blk_dirty[s] = 1;
            }
        }
        for (uint32_t b = b0; b <= b1; ++b) {
            if (blk_to_slot[b] < 0) {
                uint32_t ns = alloc_slot(b);
                if (blk_flushed[b]) load_block_into_slot(b, ns);  // restore already-written positions
                blk_dirty[ns] = 1;
            }
        }
    }

    // Batched decode: pin and allocate write blocks for multiple independent logical blocks in one epoch.
    void ensure_write_blocks(const uint32_t* blks, uint32_t n) {
        if (!active || n == 0) return;
        ++pin_epoch;
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t b = blks[i];
            int32_t s = blk_to_slot[b];
            if (s >= 0) {
                touch_pin(s);
                blk_dirty[s] = 1;
            }
        }
        for (uint32_t i = 0; i < n; ++i) {
            uint32_t b = blks[i];
            if (blk_to_slot[b] < 0) {
                uint32_t ns = alloc_slot(b);
                if (blk_flushed[b]) load_block_into_slot(b, ns);
                blk_dirty[ns] = 1;
            }
        }
    }

    void ensure_selected_tokens(const uint32_t* sel, uint32_t write_pos) {
        if (!active || !sel) return;
        uint32_t cnt = sel[0];
        if (cnt == 0) return;
        if (cnt > 2051u) {  // impossible by construction (top-512*4 + 3 tail): unread/garbage sel
            if (stat_warn++ < 64)
                std::fprintf(stderr, "[qwen4] kv_spill: WARN bad sel cnt=%u @pos=%u (skipping load)\n", cnt, write_pos);
            return;
        }
        ++pin_epoch;
        // Pin current write block too
        uint32_t wb = write_pos >> 2u;
        if (wb < max_blocks && blk_to_slot[wb] >= 0) touch_pin(blk_to_slot[wb]);
        // First pass: pin already-resident blocks
        uint32_t prev_b = 0xFFFFFFFFu;
        for (uint32_t i = 0; i < cnt; ++i) {
            uint32_t b = sel[1u + i] >> 2u;
            if (b == prev_b) continue;
            prev_b = b;
            int32_t s = blk_to_slot[b];
            if (s >= 0) touch_pin(s);
        }
        // Second pass: load any cold blocks from NVMe
        prev_b = 0xFFFFFFFFu;
        for (uint32_t i = 0; i < cnt; ++i) {
            uint32_t b = sel[1u + i] >> 2u;
            if (b == prev_b) continue;
            prev_b = b;
            // Never-flushed (unwritten) blocks keep kv_map invalid; the QSA shader guard skips them.
            if (blk_to_slot[b] < 0 && blk_flushed[b]) {
                uint32_t s = alloc_slot(b);
                load_block_into_slot(b, s);
            }
        }
    }

    // Chunk-union variant: pin/load the distinct blocks marked in the GPU bitmap (per prefill layer).
    void bitmap_union_load(const uint32_t* bmp, uint32_t bmp_words, uint32_t write_pos) {
        if (!active) return;
        ++pin_epoch;
        uint32_t wb = write_pos >> 2u;
        if (wb < max_blocks && blk_to_slot[wb] >= 0) touch_pin(blk_to_slot[wb]);
        for (uint32_t w = 0; w < bmp_words; ++w) {
            uint32_t v = bmp[w];
            while (v) {
                uint32_t b = w * 32u + uint32_t(__builtin_ctz(v));
                v &= v - 1u;
                if (b >= max_blocks) break;
                int32_t s = blk_to_slot[b];
                if (s >= 0) {
                    touch_pin(s);
                } else if (blk_flushed[b]) {
                    uint32_t ns = alloc_slot(b);
                    load_block_into_slot(b, ns);  // alloc pins the new slot for this epoch
                }
                // never-flushed (unwritten) blocks stay kv_map-invalid; the QSA guard skips them
            }
        }
    }

    // Batched decode: pin all write blocks + selected blocks (and dense prefix if pos <= 2051) across nb slots in one epoch.
    void ensure_selected_tokens_batch(const uint32_t* const* sels, const uint32_t* blk_bases,
                                      const uint32_t* write_poses, uint32_t nb) {
        if (!active || nb == 0) return;
        ++pin_epoch;
        for (uint32_t k = 0; k < nb; ++k) {
            uint32_t wb = blk_bases[k] + (write_poses[k] >> 2u);
            if (wb < max_blocks && blk_to_slot[wb] >= 0) touch_pin(blk_to_slot[wb]);
        }
        for (uint32_t k = 0; k < nb; ++k) {
            const uint32_t* sel = sels[k];
            if (!sel) continue;
            uint32_t cnt = sel[0];
            if (cnt > 2051u) {
                if (stat_warn++ < 64)
                    std::fprintf(stderr, "[qwen4] kv_spill: WARN bad batch sel cnt=%u @pos=%u\n", cnt, write_poses[k]);
                continue;
            }
            const uint32_t base = blk_bases[k];
            if (cnt == 0) {
                if (write_poses[k] <= 2051u) {
                    uint32_t end_b = write_poses[k] >> 2u;
                    for (uint32_t lb = 0; lb <= end_b && base + lb < max_blocks; ++lb) {
                        int32_t s = blk_to_slot[base + lb];
                        if (s >= 0) touch_pin(s);
                    }
                }
                continue;
            }
            uint32_t prev_b = 0xFFFFFFFFu;
            for (uint32_t i = 0; i < cnt; ++i) {
                uint32_t b = base + (sel[1u + i] >> 2u);
                if (b == prev_b || b >= max_blocks) continue;
                prev_b = b;
                int32_t s = blk_to_slot[b];
                if (s >= 0) touch_pin(s);
            }
        }
        for (uint32_t k = 0; k < nb; ++k) {
            const uint32_t* sel = sels[k];
            if (!sel) continue;
            uint32_t cnt = sel[0];
            if (cnt > 2051u) continue;
            const uint32_t base = blk_bases[k];
            if (cnt == 0) {
                if (write_poses[k] <= 2051u) {
                    uint32_t end_b = write_poses[k] >> 2u;
                    for (uint32_t lb = 0; lb <= end_b && base + lb < max_blocks; ++lb) {
                        uint32_t b = base + lb;
                        if (blk_to_slot[b] < 0 && blk_flushed[b]) {
                            uint32_t s = alloc_slot(b);
                            load_block_into_slot(b, s);
                        }
                    }
                }
                continue;
            }
            uint32_t prev_b = 0xFFFFFFFFu;
            for (uint32_t i = 0; i < cnt; ++i) {
                uint32_t b = base + (sel[1u + i] >> 2u);
                if (b == prev_b || b >= max_blocks) continue;
                prev_b = b;
                if (blk_to_slot[b] < 0 && blk_flushed[b]) {
                    uint32_t s = alloc_slot(b);
                    load_block_into_slot(b, s);
                }
            }
        }
    }

    // Slot-offset prefill chunk union load: pins chunk write blocks [pos0..pos0+csz-1],
    // dense prefix if pos0 <= 2051, and all blocks set in slot-local bmp[0..bmp_words).
    void bitmap_union_load_slot(uint32_t blk_base, const uint32_t* bmp, uint32_t bmp_words,
                                uint32_t pos0, uint32_t csz) {
        if (!active || csz == 0) return;
        ++pin_epoch;
        uint32_t pinned = 0;
        const uint32_t pin_cap = (res_blocks > 16u) ? (res_blocks - 16u) : res_blocks;
        auto pin_existing = [&](uint32_t b) {
            if (b >= max_blocks) return;
            int32_t s = blk_to_slot[b];
            if (s >= 0 && slot_pin[s] != pin_epoch) {
                touch_pin(s);
                ++pinned;
            }
        };
        auto ensure_loaded = [&](uint32_t b) {
            if (b >= max_blocks || pinned >= pin_cap) return;
            if (blk_to_slot[b] < 0 && blk_flushed[b]) {
                uint32_t ns = alloc_slot(b);
                load_block_into_slot(b, ns);
                ++pinned;
            }
        };
        uint32_t wb0 = pos0 >> 2u, wb1 = (pos0 + csz - 1u) >> 2u;
        for (uint32_t lb = wb0; lb <= wb1; ++lb) pin_existing(blk_base + lb);
        uint32_t dense_end = (pos0 <= 2051u) ? (std::min<uint32_t>(pos0 + csz - 1u, 2051u) >> 2u) : 0u;
        if (pos0 <= 2051u) {
            for (uint32_t lb = 0; lb <= dense_end; ++lb) pin_existing(blk_base + lb);
        }
        if (bmp) {
            for (uint32_t w = 0; w < bmp_words; ++w) {
                uint32_t v = bmp[w];
                while (v) {
                    uint32_t lb = w * 32u + uint32_t(__builtin_ctz(v));
                    v &= v - 1u;
                    pin_existing(blk_base + lb);
                }
            }
        }
        if (pos0 <= 2051u) {
            for (uint32_t lb = 0; lb <= dense_end; ++lb) ensure_loaded(blk_base + lb);
        }
        if (bmp) {
            for (uint32_t w = 0; w < bmp_words; ++w) {
                uint32_t v = bmp[w];
                while (v) {
                    uint32_t lb = w * 32u + uint32_t(__builtin_ctz(v));
                    v &= v - 1u;
                    ensure_loaded(blk_base + lb);
                }
            }
        }
    }
};

// Crash-safe NVMe persistent conversation cache (--kv-store <dir> --kv-store-gb <N>).
class Q4SessionStore {
public:
    struct Hit { int s = -1; uint32_t pos = 0; };
    struct Sess {
        std::string dir;
        std::vector<uint32_t> toks;
        std::vector<uint32_t> ck;
        uint64_t last_use = 0, bytes = 0;
        bool foreign = false;
    };

    bool on = false;
    std::string root, fp;
    double cap_gb = 16.0;
    uint32_t min_gain = 256;
    uint32_t ck_gap = 4096;
    size_t max_ck = 8;
    uint64_t next_id = 1, clock_v = 0;
    int bound = -1;
    std::vector<Sess> ss;

    static void remove_dir(const std::string& d) {
        DIR* dp = ::opendir(d.c_str());
        if (!dp) return;
        while (dirent* de = ::readdir(dp)) {
            if (!std::strcmp(de->d_name, ".") || !std::strcmp(de->d_name, "..")) continue;
            ::unlink((d + "/" + de->d_name).c_str());
        }
        ::closedir(dp);
        ::rmdir(d.c_str());
    }
    static uint64_t dir_bytes(const std::string& d) {
        uint64_t tot = 0;
        DIR* dp = ::opendir(d.c_str());
        if (!dp) return 0;
        while (dirent* de = ::readdir(dp)) {
            if (de->d_name[0] == '.') continue;
            struct stat st{};
            if (::stat((d + "/" + de->d_name).c_str(), &st) == 0) tot += uint64_t(st.st_size);
        }
        ::closedir(dp);
        return tot;
    }
    static size_t lcp(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
        size_t i = 0, n = std::min(a.size(), b.size());
        while (i < n && a[i] == b[i]) ++i;
        return i;
    }
    static void write_all(int fd, const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        while (n > 0) {
            size_t ch = std::min<size_t>(n, 16u << 20);
            ssize_t w = ::write(fd, b, ch);
            if (w <= 0) throw std::runtime_error("kv-store write failed");
            b += w; n -= size_t(w);
        }
    }
    static void read_all(int fd, void* p, size_t n) {
        auto* b = static_cast<uint8_t*>(p);
        while (n > 0) {
            size_t ch = std::min<size_t>(n, 16u << 20);
            ssize_t r = ::read(fd, b, ch);
            if (r <= 0) throw std::runtime_error("kv-store read failed");
            b += r; n -= size_t(r);
        }
    }

    bool read_meta(Sess& s) {
        int fd = ::open((s.dir + "/meta.bin").c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        try {
            uint32_t magic = 0, fp_len = 0, ntok = 0, nck = 0;
            read_all(fd, &magic, 4);
            if (magic != 0x51345354u) { ::close(fd); return false; }
            read_all(fd, &fp_len, 4);
            std::string f(fp_len, '\0');
            if (fp_len) read_all(fd, f.data(), fp_len);
            read_all(fd, &s.last_use, 8);
            read_all(fd, &ntok, 4);
            read_all(fd, &nck, 4);
            s.toks.resize(ntok);
            s.ck.resize(nck);
            if (ntok) read_all(fd, s.toks.data(), ntok * 4ull);
            if (nck)  read_all(fd, s.ck.data(), nck * 4ull);
            s.foreign = (f != fp);
            ::close(fd);
            return true;
        } catch (...) { ::close(fd); return false; }
    }
    void write_meta(const Sess& s) {
        std::string tmp = s.dir + "/meta.bin.tmp", dst = s.dir + "/meta.bin";
        int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
        if (fd < 0) throw std::runtime_error("open meta.tmp failed");
        uint32_t magic = 0x51345354u, fp_len = uint32_t(fp.size());
        uint32_t ntok = uint32_t(s.toks.size()), nck = uint32_t(s.ck.size());
        write_all(fd, &magic, 4); write_all(fd, &fp_len, 4);
        if (fp_len) write_all(fd, fp.data(), fp_len);
        write_all(fd, &s.last_use, 8); write_all(fd, &ntok, 4); write_all(fd, &nck, 4);
        if (ntok) write_all(fd, s.toks.data(), ntok * 4ull);
        if (nck)  write_all(fd, s.ck.data(), nck * 4ull);
        ::fsync(fd); ::close(fd);
        if (::rename(tmp.c_str(), dst.c_str()) != 0) throw std::runtime_error("rename meta failed");
    }

    bool open(const std::string& dir, const std::string& fingerprint, double cap_gib) {
        root = dir; fp = fingerprint; cap_gb = cap_gib;
        if (root.empty()) return false;
        ::mkdir(root.c_str(), 0755);
        DIR* dp = ::opendir(root.c_str());
        if (!dp) return false;
        while (dirent* de = ::readdir(dp)) {
            if (de->d_name[0] != 's') continue;
            Sess s; s.dir = root + "/" + de->d_name;
            next_id = std::max<uint64_t>(next_id, std::strtoull(de->d_name + 1, nullptr, 10) + 1);
            if (!read_meta(s)) { remove_dir(s.dir); continue; }
            s.bytes = dir_bytes(s.dir);
            clock_v = std::max(clock_v, s.last_use);
            ss.push_back(std::move(s));
        }
        ::closedir(dp);
        on = true;
        double gb = 0.0; for (const auto& s : ss) gb += double(s.bytes) / 1e9;
        std::fprintf(stderr, "[qwen4] kv-store: %s (%zu sessions, %.2f / %.0f GB)\n", root.c_str(), ss.size(), gb, cap_gb);
        return true;
    }

    Hit best(const std::vector<uint32_t>& ids, size_t limit) const {
        Hit h;
        if (!on) return h;
        for (size_t i = 0; i < ss.size(); ++i) {
            const auto& s = ss[i];
            if (s.foreign || s.ck.empty() || s.ck.front() > limit) continue;
            size_t l = std::min(lcp(s.toks, ids), limit);
            for (auto it = s.ck.rbegin(); it != s.ck.rend(); ++it) {
                if (*it <= l) { if (*it > h.pos) { h.s = int(i); h.pos = *it; } break; }
            }
        }
        return h;
    }

    void evict_if_needed() {
        auto tot_b = [&]() { uint64_t t = 0; for (const auto& s : ss) t += s.bytes; return t; };
        while (ss.size() > 1 && double(tot_b()) > cap_gb * 1e9) {
            int victim = -1;
            for (size_t i = 0; i < ss.size(); ++i) {
                if (int(i) == bound) continue;
                if (victim < 0 || ss[i].last_use < ss[victim].last_use) victim = int(i);
            }
            if (victim < 0) break;
            remove_dir(ss[victim].dir);
            ss.erase(ss.begin() + victim);
            if (bound > victim) --bound;
        }
    }

    // Engine-side handles for the data path (built by Qwen4FlashEngine::sess_eng)
    struct Eng {
        KvSpillPager* pg = nullptr;        // kv_map / qsa+mtp GPU bases / io_buf / spill.bin
        uint8_t* idx_pk = nullptr;         // [n_qsa_layers, max_blocks, 132] pooled indexer keys
        uint64_t idx_pk_layer_stride = 0;  // max_blocks * 132
        uint8_t* idx_rk = nullptr;         // [n_qsa_layers, 1024, 256] raw key ring
        uint32_t n_qsa_layers = 0;
        const uint8_t* gdn_S = nullptr;    // live-slot recurrent rings
        const uint8_t* gdn_conv = nullptr;
        const uint8_t* ple_conv = nullptr;
        const uint8_t* hyper = nullptr;    // 4-stream hyper-connection state (32 KB)
        uint64_t gdn_S_sz = 0, gdn_conv_sz = 0, ple_conv_sz = 0, hyper_sz = 0;
    };
    static uint64_t rk_tail_bytes(const Eng& e) { return e.idx_rk ? uint64_t(e.n_qsa_layers) * 4ull * 256ull : 0ull; }
    static uint64_t rs_bytes(const Eng& e) { return e.gdn_S_sz + e.gdn_conv_sz + e.ple_conv_sz + e.hyper_sz + rk_tail_bytes(e); }

    // Incrementally persist new KV + idx_pk blocks [start_blk, n_blk) and one rs.<pos> checkpoint.
    bool save(Eng e, int& bidx, const std::vector<uint32_t>& toks) {
        if (!on || !e.pg || toks.empty()) return false;
        try {
            bool fresh = false;
            if (bidx < 0 || bidx >= int(ss.size())) {
                evict_if_needed();
                Sess s;
                char nm[32];
                std::snprintf(nm, sizeof nm, "s%06llu", (unsigned long long)next_id++);
                s.dir = root + "/" + nm;
                if (::mkdir(s.dir.c_str(), 0755) != 0) return false;
                ss.push_back(std::move(s));
                bidx = int(ss.size()) - 1;
                bound = bidx;
                fresh = true;
            }
            auto& s = ss[bidx];
            const size_t l = lcp(s.toks, toks);
            if (l < s.toks.size()) {
                const uint32_t safe_l = uint32_t(l & ~size_t(3));
                std::vector<uint32_t> kept;
                for (uint32_t c : s.ck) {
                    if (c <= safe_l) kept.push_back(c);
                    else ::unlink((s.dir + "/rs." + std::to_string(c)).c_str());
                }
                s.ck = std::move(kept);
                s.toks.resize(l);
            }
            const uint32_t pos = uint32_t(toks.size());
            const uint32_t n_blk = (pos + 3u) / 4u;
            const uint32_t start_blk = fresh ? 0u : uint32_t(l / 4u);
            auto* pg = e.pg;
            {
                int fd = ::open((s.dir + "/kv.bin").c_str(), O_RDWR | O_CREAT | (fresh ? O_TRUNC : 0) | O_CLOEXEC, 0644);
                if (fd < 0) return false;
                for (uint32_t b = start_blk; b < n_blk; ++b) {
                    if (b < pg->max_blocks) {
                        int32_t sl = pg->blk_to_slot[b];
                        if (sl >= 0) pg->gather_slot(uint32_t(sl));
                        else if (pg->blk_flushed[b]) {
                            ssize_t r = ::pread(pg->fd, pg->io_buf.data(), pg->disk_stride, off_t(uint64_t(b) * pg->disk_stride));
                            if (r != ssize_t(pg->disk_stride)) { ::close(fd); return false; }
                        } else std::memset(pg->io_buf.data(), 0, pg->disk_stride);
                    } else std::memset(pg->io_buf.data(), 0, pg->disk_stride);
                    if (::pwrite(fd, pg->io_buf.data(), pg->disk_stride, off_t(uint64_t(b) * pg->disk_stride)) != ssize_t(pg->disk_stride)) { ::close(fd); return false; }
                }
                if (::ftruncate(fd, off_t(uint64_t(n_blk) * pg->disk_stride)) != 0) { ::close(fd); return false; }
                ::close(fd);
            }
            if (e.idx_pk && e.n_qsa_layers > 0) {
                const uint64_t pk_rec = uint64_t(e.n_qsa_layers) * 132ull;
                const uint32_t n_full = pos / 4u;
                std::vector<uint8_t> pk_tmp(pk_rec);
                int pfd = ::open((s.dir + "/pk.bin").c_str(), O_RDWR | O_CREAT | (fresh ? O_TRUNC : 0) | O_CLOEXEC, 0644);
                if (pfd < 0) return false;
                for (uint32_t b = start_blk; b < n_full; ++b) {
                    for (uint32_t ly = 0; ly < e.n_qsa_layers; ++ly)
                        std::memcpy(pk_tmp.data() + uint64_t(ly) * 132ull, e.idx_pk + uint64_t(ly) * e.idx_pk_layer_stride + uint64_t(b) * 132ull, 132ull);
                    if (::pwrite(pfd, pk_tmp.data(), pk_rec, off_t(uint64_t(b) * pk_rec)) != ssize_t(pk_rec)) { ::close(pfd); return false; }
                }
                if (::ftruncate(pfd, off_t(uint64_t(n_full) * pk_rec)) != 0) { ::close(pfd); return false; }
                ::close(pfd);
            }
            {
                const std::string f = s.dir + "/rs." + std::to_string(pos);
                int rfd = ::open((f + ".tmp").c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
                if (rfd < 0) return false;
                if (e.gdn_S) write_all(rfd, e.gdn_S, e.gdn_S_sz);
                if (e.gdn_conv) write_all(rfd, e.gdn_conv, e.gdn_conv_sz);
                if (e.ple_conv) write_all(rfd, e.ple_conv, e.ple_conv_sz);
                if (e.hyper) write_all(rfd, e.hyper, e.hyper_sz);
                if (e.idx_rk && e.n_qsa_layers > 0) {
                    const uint32_t b0 = (pos & ~3u);
                    std::vector<uint8_t> rk_tmp(uint64_t(e.n_qsa_layers) * 4ull * 256ull);
                    for (uint32_t ly = 0; ly < e.n_qsa_layers; ++ly) {
                        const uint8_t* rbase = e.idx_rk + uint64_t(ly) * 1024ull * 256ull;
                        for (uint32_t j = 0; j < 4u; ++j)
                            std::memcpy(rk_tmp.data() + (uint64_t(ly) * 4ull + j) * 256ull, rbase + uint64_t((b0 + j) & 1023u) * 256ull, 256ull);
                    }
                    write_all(rfd, rk_tmp.data(), rk_tmp.size());
                }
                ::close(rfd);
                if (::rename((f + ".tmp").c_str(), f.c_str()) != 0) return false;
                if (std::find(s.ck.begin(), s.ck.end(), pos) == s.ck.end()) s.ck.push_back(pos);
                std::sort(s.ck.begin(), s.ck.end());
                std::vector<uint32_t> keep;
                keep.push_back(s.ck.back());
                for (int i = int(s.ck.size()) - 2; i >= 0; --i) {
                    if (keep.size() < max_ck && keep.back() >= s.ck[i] + ck_gap) {
                        keep.push_back(s.ck[i]);
                    } else {
                        ::unlink((s.dir + "/rs." + std::to_string(s.ck[i])).c_str());
                    }
                }
                std::reverse(keep.begin(), keep.end());
                s.ck = std::move(keep);
            }
            s.toks = toks;
            s.last_use = ++clock_v;
            s.bytes = dir_bytes(s.dir);
            write_meta(s);
            evict_if_needed();
            return true;
        } catch (...) { return false; }
    }

    // Restore conversation `idx` at checkpoint `ck` into the (already reset) engine. Returns ck, or 0 on failure.
    uint32_t restore(Eng e, int idx, uint32_t ck) {
        if (!on || idx < 0 || idx >= int(ss.size()) || ck == 0 || ck > s_max_ctx()) return 0;
        auto& s = ss[idx];
        auto* pg = e.pg;
        if (!pg || ck > s.toks.size()) return 0;
        try {
            const uint32_t n_blk = (ck + 3u) / 4u;
            int fd = ::open((s.dir + "/kv.bin").c_str(), O_RDONLY | O_CLOEXEC);
            if (fd < 0) return 0;
            for (uint32_t b = 0; b < n_blk; ++b) {
                if (::pread(fd, pg->io_buf.data(), pg->disk_stride, off_t(uint64_t(b) * pg->disk_stride)) != ssize_t(pg->disk_stride)) { ::close(fd); return 0; }
                int32_t sl = int32_t(pg->alloc_slot(b));
                pg->scatter_slot(uint32_t(sl));
                pg->blk_dirty[uint32_t(sl)] = 1;   // flush on eviction: the spill.bin copy is another conversation's
                pg->blk_flushed[b] = 1;
            }
            ::close(fd);
            if (e.idx_pk && e.n_qsa_layers > 0) {
                const uint64_t pk_rec = uint64_t(e.n_qsa_layers) * 132ull;
                const uint32_t n_full = ck / 4u;
                int pfd = ::open((s.dir + "/pk.bin").c_str(), O_RDONLY | O_CLOEXEC);
                if (pfd < 0) return 0;
                std::vector<uint8_t> pk_tmp(pk_rec);
                for (uint32_t b = 0; b < n_full; ++b) {
                    if (::pread(pfd, pk_tmp.data(), pk_rec, off_t(uint64_t(b) * pk_rec)) != ssize_t(pk_rec)) { ::close(pfd); return 0; }
                    for (uint32_t ly = 0; ly < e.n_qsa_layers; ++ly)
                        std::memcpy(e.idx_pk + uint64_t(ly) * e.idx_pk_layer_stride + uint64_t(b) * 132ull, pk_tmp.data() + uint64_t(ly) * 132ull, 132ull);
                }
                ::close(pfd);
            }
            int rfd = ::open((s.dir + "/rs." + std::to_string(ck)).c_str(), O_RDONLY | O_CLOEXEC);
            if (rfd < 0) return 0;
            if (e.gdn_S) read_all(rfd, const_cast<uint8_t*>(e.gdn_S), e.gdn_S_sz);
            if (e.gdn_conv) read_all(rfd, const_cast<uint8_t*>(e.gdn_conv), e.gdn_conv_sz);
            if (e.ple_conv) read_all(rfd, const_cast<uint8_t*>(e.ple_conv), e.ple_conv_sz);
            if (e.hyper) read_all(rfd, const_cast<uint8_t*>(e.hyper), e.hyper_sz);
            if (e.idx_rk && e.n_qsa_layers > 0) {
                const uint32_t b0 = (ck & ~3u);
                std::vector<uint8_t> rk_tmp(uint64_t(e.n_qsa_layers) * 4ull * 256ull);
                read_all(rfd, rk_tmp.data(), rk_tmp.size());
                for (uint32_t ly = 0; ly < e.n_qsa_layers; ++ly) {
                    uint8_t* rbase = e.idx_rk + uint64_t(ly) * 1024ull * 256ull;
                    for (uint32_t j = 0; j < 4u; ++j)
                        std::memcpy(rbase + uint64_t((b0 + j) & 1023u) * 256ull, rk_tmp.data() + (uint64_t(ly) * 4ull + j) * 256ull, 256ull);
                }
            }
            ::close(rfd);
            s.last_use = ++clock_v;
            s.bytes = dir_bytes(s.dir);
            bound = idx;
            return ck;
        } catch (...) { return 0; }
    }
    uint32_t s_max_ctx() const { return (uint32_t)(1u << 20); }
};

}  // namespace ps5lm::qwen4
