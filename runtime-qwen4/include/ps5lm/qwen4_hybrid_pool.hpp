#pragma once
// qwen4_hybrid_pool.hpp -- Shared GDDR6 expert slot pool + io_uring NVMe streamer for Qwen4 Hybrid Mode (M4).
// Used only for layers that do not fit 100% resident in GDDR6 (typically 2-6 layers on 3.17bpw_h4_ng8).
#include "ps5lm/slot_cache.hpp"
#include "ps5lm/vk.hpp"

#include <liburing.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ps5lm::qwen4 {

struct HybridXmvbEnt {
    uint64_t slot;
    uint32_t n;
    uint32_t tk[4];
    uint32_t pad;
};

class Qwen4HybridPool {
public:
    bool active = false;
    int fd = -1;
    bool direct_io = false;
    struct io_uring ring{};
    bool ring_ok = false;
    vk::Buffer pool_buf;
    uint8_t* bounce_buf = nullptr;
    static constexpr size_t kBounceSlots = 32u;
    uint32_t slot_stride = 0;
    uint32_t n_slots = 0;
    std::array<uint64_t, 41> file_base{};
    std::array<uint32_t, 41> file_slot{};
    std::unique_ptr<ps5lm::SlotCache> cache;
    uint64_t dec_hits = 0, dec_misses = 0, pf_misses = 0, l2_hits = 0;
    uint8_t* l2_base = nullptr;
    uint32_t l2_slots = 0, l2_hand = 0;
    std::vector<uint32_t> l2_key;
    std::unordered_map<uint32_t, uint32_t> l2_map;

    void init(vk::Ctx& ctx, const std::string& pack_path, uint32_t n_layers,
              uint32_t max_slot_bytes, uint32_t slots,
              const std::array<uint64_t, 41>& lbase, const std::array<uint32_t, 41>& lslot,
              uint8_t* l2_mem = nullptr, uint64_t l2_bytes = 0) {
        slot_stride = (max_slot_bytes + 4095u) & ~4095u;
        n_slots = slots;
        file_base = lbase;
        file_slot = lslot;

        fd = ::open(pack_path.c_str(), O_RDONLY | O_DIRECT);
        if (fd >= 0) {
            direct_io = true;
        } else {
            fd = ::open(pack_path.c_str(), O_RDONLY);
            if (fd < 0) throw std::runtime_error("hybrid pool: cannot open " + pack_path);
            direct_io = false;
        }

        if (io_uring_queue_init(256, &ring, 0) != 0) {
            ::close(fd); fd = -1;
            throw std::runtime_error("hybrid pool: io_uring_queue_init failed");
        }
        ring_ok = true;

        const uint64_t pool_bytes = uint64_t(n_slots) * uint64_t(slot_stride);
        pool_buf = ctx.create(pool_bytes, true, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (::posix_memalign(reinterpret_cast<void**>(&bounce_buf), 4096u, kBounceSlots * size_t(slot_stride)) != 0) {
            throw std::runtime_error("hybrid pool: posix_memalign bounce failed");
        }
        cache = std::make_unique<ps5lm::SlotCache>(n_layers, 256u, n_slots, ps5lm::Policy::LFU);
        cache->lfu_set_half_life(32.0);
        cache->set_cycle(0.35);
        cache->decode_mode(true);
        if (l2_mem && l2_bytes >= slot_stride) {
            l2_base = l2_mem;
            l2_slots = uint32_t(l2_bytes / slot_stride);
            l2_key.assign(l2_slots, ~0u);
            l2_map.reserve(l2_slots * 2u);
            l2_hand = 0;
        }
        active = true;
        std::fprintf(stderr, "[qwen4] hybrid expert pool: %u L1 slots x %u KiB = %.1f MiB + %u L2 lowmem slots (%.1f MiB) (O_DIRECT=%d, io_uring QD=256)\n",
                     n_slots, slot_stride / 1024u, double(pool_bytes) / (1 << 20),
                     l2_slots, double(uint64_t(l2_slots) * slot_stride) / (1 << 20), direct_io ? 1 : 0);
    }

    void destroy(vk::Ctx& ctx) {
        if (ring_ok) { io_uring_queue_exit(&ring); ring_ok = false; }
        if (fd >= 0) { ::close(fd); fd = -1; }
        if (bounce_buf) { std::free(bounce_buf); bounce_buf = nullptr; }
        ctx.destroy(pool_buf);
        cache.reset();
        active = false;
    }

    void tick() { if (cache) cache->tick(); }

    uint64_t slot_gpu(ps5lm::SlotId s) const {
        return pool_buf.addr + uint64_t(s) * uint64_t(slot_stride);
    }
    uint8_t* slot_host(ps5lm::SlotId s) const {
        return static_cast<uint8_t*>(pool_buf.map) + uint64_t(s) * uint64_t(slot_stride);
    }

    void submit_reads(uint32_t layer, const std::vector<std::pair<uint32_t, ps5lm::SlotId>>& misses) {
        if (misses.empty()) return;
        const uint32_t lsz = file_slot[layer];
        const uint64_t lbg = file_base[layer];
        std::vector<std::pair<uint32_t, ps5lm::SlotId>> nvme_misses;
        if (l2_slots > 0u) {
            nvme_misses.reserve(misses.size());
            for (auto [e, s] : misses) {
                uint32_t key = (layer << 8) | (e & 255u);
                auto it = l2_map.find(key);
                if (it != l2_map.end()) {
                    std::memcpy(slot_host(s), l2_base + uint64_t(it->second) * uint64_t(slot_stride), lsz);
                    cache->mark_ready(s);
                    ++l2_hits;
                } else {
                    nvme_misses.push_back({e, s});
                }
            }
        }
        const auto& work = (l2_slots > 0u) ? nvme_misses : misses;
        if (work.empty()) return;
        size_t i = 0;
        while (i < work.size()) {
            const size_t batch = std::min<size_t>(kBounceSlots, work.size() - i);
            for (size_t k = 0; k < batch; ++k) {
                auto [e, s] = work[i + k];
                struct io_uring_sqe* sqe = io_uring_get_sqe(&ring);
                if (!sqe) throw std::runtime_error("hybrid pool: io_uring sqe exhausted");
                io_uring_prep_read(sqe, fd, bounce_buf + k * size_t(slot_stride), lsz, off_t(lbg + uint64_t(e) * uint64_t(lsz)));
                io_uring_sqe_set_data64(sqe, (uint64_t(k) << 40) | (uint64_t(e & 255u) << 32) | uint64_t(s));
            }
            int rc = io_uring_submit(&ring);
            if (rc < 0) throw std::runtime_error("hybrid pool: io_uring_submit failed");
            for (size_t k = 0; k < batch; ++k) {
                struct io_uring_cqe* cqe = nullptr;
                if (io_uring_wait_cqe(&ring, &cqe) != 0) throw std::runtime_error("hybrid pool: io_uring_wait_cqe failed");
                if (cqe->res < int(lsz)) {
                    int err = cqe->res;
                    io_uring_cqe_seen(&ring, cqe);
                    throw std::runtime_error("hybrid pool: short read rc=" + std::to_string(err));
                }
                uint64_t tag = io_uring_cqe_get_data64(cqe);
                size_t bk = size_t(tag >> 40);
                uint32_t e = uint32_t((tag >> 32) & 255u);
                auto s = ps5lm::SlotId(tag & 0xFFFFFFFFu);
                const uint8_t* src = bounce_buf + bk * size_t(slot_stride);
                std::memcpy(slot_host(s), src, lsz);
                if (l2_slots > 0u) {
                    uint32_t key = (layer << 8) | e;
                    if (l2_map.find(key) == l2_map.end()) {
                        uint32_t idx = l2_hand;
                        l2_hand = (l2_hand + 1u) % l2_slots;
                        if (l2_key[idx] != ~0u) l2_map.erase(l2_key[idx]);
                        std::memcpy(l2_base + uint64_t(idx) * uint64_t(slot_stride), src, lsz);
                        l2_key[idx] = key;
                        l2_map[key] = idx;
                    }
                }
                cache->mark_ready(s);
                io_uring_cqe_seen(&ring, cqe);
            }
            i += batch;
        }
    }

    // Resolve top-8 experts for nb <= 4 decode tokens at layer `layer`.
    void resolve_decode(uint32_t layer, const uint32_t* eids, uint32_t nb,
                        uint64_t* out_eid_slots, uint64_t* out_xmv_slots, HybridXmvbEnt* out_xmvb_ents) {
        const uint32_t tot = nb * 8u;
        cache->decode_mode(true);
        cache->set_layer(layer);

        uint32_t uniq_e[32];
        ps5lm::SlotId uniq_s[32];
        uint32_t uniq_cnt = 0;
        uint64_t eid_addr[32];
        std::vector<std::pair<uint32_t, ps5lm::SlotId>> misses;
        misses.reserve(tot);

        for (uint32_t i = 0; i < tot; ++i) {
            const uint32_t e = eids[i];
            int found = -1;
            for (uint32_t u = 0; u < uniq_cnt; ++u) {
                if (uniq_e[u] == e) { found = int(u); break; }
            }
            if (found >= 0) {
                eid_addr[i] = slot_gpu(uniq_s[found]);
                continue;
            }
            auto lk = cache->lookup_or_assign(layer, e);
            if (lk.slot == ps5lm::kNoSlot) throw std::runtime_error("hybrid pool saturated in decode");
            cache->pin(lk.slot);
            uniq_e[uniq_cnt] = e;
            uniq_s[uniq_cnt] = lk.slot;
            ++uniq_cnt;
            if (lk.hit) {
                ++dec_hits;
            } else {
                ++dec_misses;
                misses.push_back({e, lk.slot});
            }
            eid_addr[i] = slot_gpu(lk.slot);
        }

        submit_reads(layer, misses);
        for (uint32_t u = 0; u < uniq_cnt; ++u) cache->unpin(uniq_s[u]);

        std::memcpy(out_eid_slots, eid_addr, tot * sizeof(uint64_t));
        if (nb == 1u && out_xmv_slots) {
            std::memcpy(out_xmv_slots, eid_addr, 8u * sizeof(uint64_t));
        } else if (out_xmvb_ents) {
            HybridXmvbEnt ents[32]{};
            for (uint32_t u = 0; u < uniq_cnt; ++u) {
                ents[u].slot = slot_gpu(uniq_s[u]);
                uint32_t c = 0;
                for (uint32_t j = 0; j < tot && c < 4u; ++j) {
                    if (eids[j] == uniq_e[u]) ents[u].tk[c++] = j;
                }
                ents[u].n = c;
            }
            std::memcpy(out_xmvb_ents, ents, tot * sizeof(HybridXmvbEnt));
        }
    }

    // Resolve all active experts for a prefill batch (nb <= 256) at layer `layer` (pool_slots >= 256).
    void resolve_prefill(uint32_t layer, const uint32_t* eids, uint32_t nb,
                         uint64_t* out_lut256, uint64_t* out_eid_slots) {
        const uint32_t tot = nb * 8u;
        cache->decode_mode(false);
        cache->set_layer(layer);

        uint8_t seen[256]{};
        uint32_t active_e[256];
        uint32_t n_act = 0;
        for (uint32_t i = 0; i < tot; ++i) {
            uint32_t e = eids[i] & 255u;
            if (!seen[e]) { seen[e] = 1; active_e[n_act++] = e; }
        }

        uint64_t lut[256]{};
        ps5lm::SlotId pinned[256];
        std::vector<std::pair<uint32_t, ps5lm::SlotId>> misses;
        misses.reserve(n_act);

        for (uint32_t u = 0; u < n_act; ++u) {
            uint32_t e = active_e[u];
            auto lk = cache->lookup_or_assign(layer, e);
            if (lk.slot == ps5lm::kNoSlot) throw std::runtime_error("hybrid pool saturated in prefill");
            cache->pin(lk.slot);
            pinned[u] = lk.slot;
            lut[e] = slot_gpu(lk.slot);
            if (!lk.hit) {
                ++pf_misses;
                misses.push_back({e, lk.slot});
            }
        }

        submit_reads(layer, misses);
        for (uint32_t u = 0; u < n_act; ++u) cache->unpin(pinned[u]);

        std::memcpy(out_lut256, lut, 256u * sizeof(uint64_t));
        std::vector<uint64_t> eslots(tot);
        for (uint32_t i = 0; i < tot; ++i) eslots[i] = lut[eids[i] & 255u];
        std::memcpy(out_eid_slots, eslots.data(), tot * sizeof(uint64_t));
    }
};

} // namespace ps5lm::qwen4
