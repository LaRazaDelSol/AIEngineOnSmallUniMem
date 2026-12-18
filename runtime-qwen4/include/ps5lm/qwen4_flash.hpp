#pragma once
// qwen4_flash.hpp -- Resident-mode Vulkan compute engine for Qwen4-35B-A3B (M1).
// 100% GPU-resident experts + trunk, zero host-GPU mailbox sync, pure GPU router -> indirect EXL3 MoE.
// Embeddings (embed_tokens K=6, ngram K=8) decoded on CPU via qwen4_embed.hpp.
#include "ps5lm/qwen4_embed.hpp"
#include "ps5lm/qwen4_hybrid_pool.hpp"
#include "ps5lm/qwen4_kv_store.hpp"
#include "ps5lm/vision_gpu.hpp"
#include "ps5lm/vk.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ps5lm::qwen4 {

struct EngineOpts {
    std::string dir = "/home/steam/ps5lm/qwen4";
    std::string shaders = "/home/steam/ps5lm/build-qwen4/shaders";
    std::string prefix = "qwen4_265";
    std::string mode = "resident";
    uint32_t max_ctx = 8192;
    uint32_t prefill_chunk = 256;
    uint32_t kv_bits = 16;  // 16 (FP16), 8 (INT8), 4 (FWHT Q4)
    bool sparse_idx = true; // Qwen4 QSA sparse indexer (budget=2048, compress=4)
    std::string kv_store;   // optional NVMe session store + 1M cold KV spill dir
    double kv_store_gb = 16.0;
    std::string vision;     // optional vision safetensors path (or "auto")
    std::string ablit;      // optional OpenUncensored edit.safetensors path (or "auto")
    float ablit_scale = 0.0f; // initial abliteration scale (0.0 = stock/off, 1.0 = uncensored/on)
    bool prof = false;
    bool mtp = false;
    uint32_t pool_slots = 0;       // hybrid expert pool slots (0 = auto >= 384)
    double kv_reserve_mib = 768.0; // GDDR6 budget reserved for KV+idx in hybrid mode
};

// Push-constant structs matching the GLSL shaders byte-for-byte
struct PcHc {
    uint64_t a_ptr, b_ptr, c_ptr, d_ptr, e_ptr;
    uint32_t mode;
    float eps;
    uint32_t nb;
};
struct PcPle {
    uint64_t a_ptr, b_ptr, c_ptr, d_ptr, e_ptr, f_ptr, g_ptr, h_ptr;
    uint32_t mode;
    uint32_t nb;
};
struct PcGdn {
    uint64_t a_ptr, b_ptr, c_ptr, d_ptr, e_ptr, f_ptr, g_ptr, h_ptr, s_ptr, s_out, o_ptr;
    uint32_t mode;
    uint32_t nb;
};
struct PcQsa {
    uint64_t qg_ptr, k_ptr, v_ptr, qn_ptr, kn_ptr, kv_ptr, out_ptr, idx_ptr, pos_ptr;
    uint32_t n_sel, mode;
    float rope_theta;
    uint64_t sel_ptr = 0;
    uint32_t sel_stride = 0, pad0 = 0;
    uint64_t kv_map_ptr = 0;
    uint64_t rope_pos_ptr = 0;
};
struct PcIdxPrep {
    uint64_t iqk_ptr, qnw_ptr, qi_ptr, rk_ptr, pos_ptr;
    float rope_theta;
    uint32_t pad0;
    uint64_t rope_pos_ptr = 0;
    uint64_t rk_pos_ptr = 0;
};
struct PcIdxPool {
    uint64_t rk_ptr, pk_ptr, knw_ptr, pos_ptr;
    uint32_t nb;
    float rope_theta;
    uint64_t rk_pos_ptr = 0;
};
struct PcIdxSelect {
    uint64_t qi_ptr, pk_ptr, sel_ptr, scr_ptr, pos_ptr, bmp_ptr;
    uint32_t tok0, sel_stride, scr_stride;
};
struct PcRouter {
    uint64_t x_ptr, w_ptr, sg_ptr, eid_ptr, wt_ptr, slot_ptr, pack_base, log_ptr;
    uint32_t slot_bytes, mode, nb;
};
struct PcMoeOps {
    uint64_t pack_base, eid_ptr, wt_ptr, a_ptr, b_ptr, c_ptr;
    uint32_t slot_bytes, mode, kh_d, kh_gu;
};
struct PcLinIO {
    uint64_t a, b, c;
    uint32_t rnd, ns, s0, s1;
};
struct PcXmv {
    uint64_t slots, xin, out_addr;
    uint32_t kt, nt, tr_off0, tr_off1, xs_e, xs_m, os_e, os_m;
};
struct PcXmvb {
    uint64_t ents, xin, out_addr;
    uint32_t kt, nt, tr_off0, tr_off1, xs_e, xs_m, os_e, os_m, tstride, pad;
};
struct XmvbEnt {
    uint64_t slot;
    uint32_t n;
    uint32_t tk[4];
    uint32_t pad;
};
struct PcMoeGrp {
    uint64_t eid_ptr, ents_ptr, plist_ptr, pack_base;
    uint32_t slot_bytes, tot_pairs, max_ents, pt;
};
struct PcXl {
    uint64_t ents, xin, out_addr, plist;
    uint32_t kt, nt, tr_off0, tr_off1, xs_m, os_m, xstride, ostride;
};
struct XlEnt {
    uint64_t slot;
    uint32_t n;
    uint32_t p0;
};
struct PcArgmax {
    uint64_t logits, outp;
    uint32_t n, want_sum;
};

struct LinRef {
    uint64_t suh = 0, svh = 0, trellis = 0, slot_entry = 0;
    uint64_t ent_base = 0;  // 3 consecutive XmvbEnt (32B each) for nb=2,3,4
    uint32_t in_dim = 0, out_dim = 0, k2 = 0;
    uint64_t ent(uint32_t nb) const { return ent_base + uint64_t(nb - 2u) * 32ull; }
};

struct HcRef {
    uint64_t norm = 0, w_down = 0, w_up = 0, w_inj = 0;
};

struct LayerRef {
    bool is_qsa = false;
    int sub_idx = -1;  // 0..29 for GDN, 0..9 for QSA
    HcRef attn_hc, mlp_hc;
    // GDN
    LinRef in_qkv, in_z, gdn_out;
    uint64_t conv_w = 0, in_a = 0, in_b = 0, a_log = 0, dt_bias = 0, gdn_norm = 0;
    // QSA
    LinRef q_proj, k_proj, v_proj, o_proj, idx_qk_proj;
    uint64_t q_norm = 0, k_norm = 0, idx_q_norm = 0, idx_k_norm = 0;
    // MoE
    uint64_t router_w = 0, sh_gate_w = 0;
    LinRef sh_gate, sh_up, sh_down;
};

class Qwen4FlashEngine {
public:
    static constexpr uint32_t NUM_LAYERS = 40;
    static constexpr uint32_t HID = 2048;
    static constexpr uint32_t HC_HID = 8192;
    static constexpr uint32_t VOCAB = 248320;

    EngineOpts opt;
    vk::Ctx ctx;
    EmbedNgramLoader emb;
    VisionGpuEncoder vision;

    // Pipelines
    vk::Pipeline pHc, pHcGemm, pPle, pGdn, pQsa, pIdxPrep, pIdxPool, pIdxSel, pRouter, pMoeGrp, pMoeK25, pMoeK2, pMoeK3, pVit;
    vk::Pipeline pLinIn, pLinOut, pArgmax;
    vk::Pipeline pXmvK2, pXmvK25, pXmvK3, pXmvK4, pXmvK4Ks, pXmvK5, pXmvK6, pXmvK6Ks, pXmvK7, pXmvK7Ks;
    std::array<vk::Pipeline, 3> pXmvbK2, pXmvbK25, pXmvbK3, pXmvbK4, pXmvbK4Ks, pXmvbK5, pXmvbK6, pXmvbK6Ks, pXmvbK7, pXmvbK7Ks;
    vk::Pipeline pXlK2, pXlK25, pXlK3, pXlK4, pXlK5, pXlK6, pXlK7;
    vk::Pipeline pXl16K2, pXl16K25, pXl16K3, pXl16K4, pXl16K5, pXl16K6, pXl16K7;
    vk::Pipeline pXlW8K2, pXlW8K25, pXlW8K3, pXlW8K4, pXlW8K5, pXlW8K6, pXlW8K7;

    // GPU Weight Buffers
    vk::Buffer trunk_buf;
    vk::Buffer slot_tbl_buf;
    vk::Buffer ent_tbl_buf;
    vk::Buffer ablit_buf;
    std::array<uint64_t, NUM_LAYERS> ablit_ptr{};
    uint32_t ablit_layers = 0;
    float ablit_scale_val = 0.0f;
    std::vector<vk::Buffer> exp_bufs;
    std::array<uint64_t, NUM_LAYERS + 1> exp_base{};
    std::array<uint32_t, NUM_LAYERS + 1> exp_slot{};
    std::array<uint32_t, NUM_LAYERS + 1> exp_k2{}, exp_k2_dn{};
    std::array<bool, NUM_LAYERS + 1> exp_resident{};
    Qwen4HybridPool hybrid_pool;
    bool has_pooled_layers = false;
    uint32_t n_resident_layers = 0;
    uint32_t n_pooled_layers = 0;

    // State & Scratch Buffers (4-slot ring for O(1) rollback & 100% static pre-recorded CBs)
    std::array<vk::Buffer, 4> gdn_S_ring, gdn_conv_ring, ple_conv_ring;
    vk::Buffer qsa_kv_buf, mtp_kv_buf, idx_rk_buf, idx_rk_pos_buf, idx_pk_buf, idx_scr_buf, idx_bmp_buf, kv_map_buf, scratch_buf, pf_buf;
    uint32_t res_ctx = 0;
    KvSpillPager kv_spill;
    Q4SessionStore sess;
    uint32_t pf_max_nb = 64;
    std::array<VkCommandBuffer, 4> cb_pf_full{}, cb_pf_full_mtp{};
    uint64_t vram_left = 0;
    uint64_t vram_used_bytes = 0;
    uint32_t state_idx = 0;
    uint32_t last_hyper_slot = 0;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    std::array<VkCommandBuffer, 4> cb_full{}, cb_nolog{};
    std::array<std::array<VkCommandBuffer, 3>, 4> cb_ver_log{}, cb_ver_nolog{};
    std::array<VkCommandBuffer, 16> cb_batch_log{}, cb_batch_nolog{};
    std::array<VkCommandBuffer, 4> cb_mtp_trunk{};
    VkCommandBuffer cb_mtp_chain = VK_NULL_HANDLE;
    std::array<VkCommandBuffer, 4> cb_mtp_prefill{};
    std::array<std::array<uint32_t, 2>, 4> ver_hist_after{};
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool qpool = VK_NULL_HANDLE;
    static constexpr uint32_t MAX_TS = 4096;
    struct ProfRec { const char* name; uint32_t ts_idx; };
    std::vector<ProfRec> prof_recs;
    std::unordered_map<std::string, std::pair<uint64_t, double>> prof_acc;
    uint32_t prof_tokens = 0;
    double prof_cpu_emb_ms = 0.0, prof_cpu_rec_ms = 0.0, prof_gpu_wait_ms = 0.0;

    // Weight addresses
    std::array<LayerRef, NUM_LAYERS> layers;
    HcRef final_hc;
    LinRef lm_head;
    // MTP (layer 40)
    uint64_t mtp_norm_emb = 0, mtp_norm_hid = 0;
    LinRef mtp_fc_emb, mtp_fc_hid;
    LayerRef mtp_layer;
    HcRef mtp_final_hc;
    // Layer 1 PLE
    uint64_t ple_key_proj = 0, ple_val_proj = 0, ple_norm_k = 0, ple_norm_q = 0, ple_norm_c = 0, ple_conv_w = 0;

    // Scratch offsets (byte offsets inside scratch_buf)
    struct Scratch {
        uint64_t hyper, x_norm, hc_z, hc_inj, x_in, block_out;
        uint64_t ng_emb, ple_k, ple_v, ple_gv, ple_gvn;
        uint64_t qkv, gdn_z, gdn_o;
        uint64_t qsa_qg, qsa_k, qsa_v, qsa_o, qsa_part;
        uint64_t idx_iqk, idx_qi, idx_sel;
        uint64_t eid, wt, slot_addrs, eid_slots, router_logits;
        uint64_t xh_gu, gu_raw, xh_d, d_raw;
        uint64_t sh_g, sh_u, sh_act, sh_out;
        uint64_t lin_xt, lin_xt2, lin_xt3, lin_xt4, lin_yt, lin_yt2, lin_yt3, lin_yt4, lm_xt, logits, argmax_out, pos_u32, rope_pos;
        uint64_t mtp_hyper, mtp_emb, mtp_emb_n, mtp_fc_e, mtp_fc_h, mtp_pos_u32, mtp_rope_pos;
        size_t total_bytes = 0;
    } sc;

    struct PfScratch {
        uint64_t hyper, x_norm, hc_z, hc_inj, x_in, block_out, ng_emb;
        uint64_t qkv, gdn_z, gdn_o, qsa_k, qsa_v;
        uint64_t idx_iqk, idx_qi, idx_sel;
        uint64_t ple_v, ple_gv, ple_gvn;
        uint64_t eid, wt, router_logits, moe_ents, moe_plist, eid_slots, exp_lut;
        uint64_t xh_gu, gu_raw, xh_d;
        uint64_t sh_g, sh_u, sh_act, sh_out;
        uint64_t lin_xt, lin_xt2, lin_xt3, lin_xt4, lin_yt, lin_yt2, lin_yt3, lin_yt4;
        uint64_t pos_u32, rope_pos, dense_plist, dense_ents_full, dense_ents_dyn;
        uint64_t mtp_hyper, mtp_emb, mtp_emb_n, mtp_fc_e, mtp_fc_h;
        size_t total_bytes = 0;
    } pf;

    struct SlotState {
        uint32_t pos = 0;
        std::array<uint32_t, 2> hist{0, 0};
    };
    std::array<SlotState, 4> slots{};
    uint32_t slot_ctx = 0;

    uint32_t pos = 0;
    int32_t rope_delta = 0;
    double t_gpu = 0.0;
    uint32_t max_ctx() const { return opt.max_ctx; }
    uint32_t vocab() const { return VOCAB; }
    uint64_t kv_pos_bytes() const { return (opt.kv_bits == 4u) ? 528ull : ((opt.kv_bits == 8u) ? 1040ull : 2048ull); }
    uint32_t idx_max_blocks() const { return (opt.max_ctx + 3u) / 4u; }
    uint32_t idx_bmp_words() const { return (idx_max_blocks() + 31u) / 32u; }
    uint64_t idx_bmp_layer(uint32_t sub_idx) const { return idx_bmp_buf.addr + uint64_t(sub_idx) * uint64_t(idx_bmp_words()) * 4ull; }
    uint64_t idx_rk_layer(uint32_t sub_idx) const { return idx_rk_buf.addr + uint64_t(sub_idx) * 1024ull * 256ull; }
    uint64_t idx_rk_pos_layer(uint32_t sub_idx) const { return idx_rk_pos_buf.addr ? (idx_rk_pos_buf.addr + uint64_t(sub_idx) * 1024ull * 16ull) : 0ull; }
    uint64_t idx_pk_layer(uint32_t sub_idx) const { return idx_pk_buf.addr + uint64_t(sub_idx) * uint64_t(idx_max_blocks()) * 132ull; }
    uint64_t idx_rk_slot(uint32_t sub_idx, uint32_t s) const {
        const uint64_t n_qsa_l = opt.mtp ? 11ull : 10ull;
        return idx_rk_buf.addr + (uint64_t(s) * n_qsa_l + uint64_t(sub_idx)) * 1024ull * 256ull;
    }
    uint64_t idx_rk_pos_slot(uint32_t sub_idx, uint32_t s) const {
        const uint64_t n_qsa_l = opt.mtp ? 11ull : 10ull;
        return idx_rk_pos_buf.addr ? (idx_rk_pos_buf.addr + (uint64_t(s) * n_qsa_l + uint64_t(sub_idx)) * 1024ull * 16ull) : 0ull;
    }
    uint64_t idx_pk_slot(uint32_t sub_idx, uint32_t s) const {
        return idx_pk_buf.addr + uint64_t(sub_idx) * uint64_t(idx_max_blocks()) * 132ull + uint64_t(s) * uint64_t(slot_ctx / 4u) * 132ull;
    }
    uint64_t kv_layer_slot(uint32_t sub_idx, uint32_t s) const {
        uint64_t base = qsa_kv_buf.addr + uint64_t(sub_idx) * uint64_t(res_ctx) * kv_pos_bytes();
        return kv_spill.active ? base : (base + uint64_t(s) * uint64_t(slot_ctx) * kv_pos_bytes());
    }
    uint64_t kv_map_slot(uint32_t s) const {
        return kv_spill.active ? (kv_map_buf.addr + uint64_t(s) * uint64_t(slot_ctx / 4u) * 4ull) : 0ull;
    }

    static uint64_t read_sysfs_u64(const char* path) {
        std::ifstream f(path);
        uint64_t v = 0;
        return (f >> v) ? v : 0;
    }
    static uint64_t meminfo_kib(const char* key) {
        std::ifstream f("/proc/meminfo");
        std::string k;
        uint64_t v = 0;
        while (f >> k >> v) {
            if (k == key) return v;
            f.ignore(256, '\n');
        }
        return 0;
    }
    void init_vram_carve() {
        constexpr uint64_t kVramMargin = 48ull << 20;  // match flash_engine.hpp: 48 MiB for RADV internals
        uint64_t tot = read_sysfs_u64("/sys/class/drm/card0/device/mem_info_vram_total");
        uint64_t use = read_sysfs_u64("/sys/class/drm/card0/device/mem_info_vram_used");
        vram_left = (tot > use + kVramMargin) ? ((tot - use - kVramMargin) & ~((2ull << 20) - 1)) : 0;
    }
    vk::Buffer alloc_gpu(uint64_t bytes) {
        if (bytes <= vram_left) {
            try {
                vk::Buffer b = ctx.create(bytes, true, 0, 0);  // prefers DEVICE_LOCAL (512 MiB VRAM carve)
                vram_left -= bytes;
                vram_used_bytes += bytes;
                return b;
            } catch (...) {}
        }
        return ctx.create(bytes, true, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }

    explicit Qwen4FlashEngine(const EngineOpts& o) : opt(o) {
        vk::Ctx::g_barrier_host = false;
        init_vram_carve();
        emb.open(opt.dir, opt.prefix, (opt.mode == "hybrid") ? (320ull << 20) : 0ull);
        if (!opt.vision.empty()) {
            std::string vp = (opt.vision == "auto") ? (opt.dir + "/" + opt.prefix + "_vision.safetensors") : opt.vision;
            if (!vision.open(vp)) {
                std::fprintf(stderr, "[qwen4] warning: vision weights not found at %s (continuing text-only)\n", vp.c_str());
            }
        }
        load_pipelines();
        load_ablit();
        load_trunk();
        load_experts();
        alloc_state_and_scratch();
        cb = ctx.cmd();
        fence = ctx.fence();
        if (opt.prof) qpool = ctx.timestamps(MAX_TS);
        reset();
    }

    ~Qwen4FlashEngine() {
        if (ctx.dev) vkDeviceWaitIdle(ctx.dev);
        if (fence) vkDestroyFence(ctx.dev, fence, nullptr);
        if (qpool) vkDestroyQueryPool(ctx.dev, qpool, nullptr);
        hybrid_pool.destroy(ctx);
        for (auto& b : exp_bufs) ctx.destroy(b);
        ctx.destroy(trunk_buf);
        ctx.destroy(slot_tbl_buf);
        ctx.destroy(ent_tbl_buf);
        ctx.destroy(ablit_buf);
        for (int i = 0; i < 4; ++i) {
            ctx.destroy(gdn_S_ring[i]);
            ctx.destroy(gdn_conv_ring[i]);
            ctx.destroy(ple_conv_ring[i]);
        }
        ctx.destroy(qsa_kv_buf);
        ctx.destroy(mtp_kv_buf);
        ctx.destroy(idx_rk_buf);
        ctx.destroy(idx_rk_pos_buf);
        ctx.destroy(idx_pk_buf);
        ctx.destroy(idx_scr_buf);
        ctx.destroy(idx_bmp_buf);
        ctx.destroy(kv_map_buf);
        ctx.destroy(scratch_buf);
        ctx.destroy(pf_buf);
        for (auto* p : {&pHc, &pHcGemm, &pPle, &pGdn, &pQsa, &pIdxPrep, &pIdxPool, &pIdxSel, &pRouter, &pMoeGrp, &pMoeK25, &pMoeK2, &pMoeK3, &pVit,
                        &pLinIn, &pLinOut, &pArgmax, &pXmvK2, &pXmvK25, &pXmvK3, &pXmvK4, &pXmvK4Ks, &pXmvK5, &pXmvK6, &pXmvK6Ks, &pXmvK7, &pXmvK7Ks,
                        &pXlK2, &pXlK25, &pXlK3, &pXlK4, &pXlK5, &pXlK6, &pXlK7,
                        &pXl16K2, &pXl16K25, &pXl16K3, &pXl16K4, &pXl16K5, &pXl16K6, &pXl16K7,
                        &pXlW8K2, &pXlW8K25, &pXlW8K3, &pXlW8K4, &pXlW8K5, &pXlW8K6, &pXlW8K7})
            ctx.destroy(*p);
        for (auto* a : {&pXmvbK2, &pXmvbK25, &pXmvbK3, &pXmvbK4, &pXmvbK4Ks, &pXmvbK5, &pXmvbK6, &pXmvbK6Ks, &pXmvbK7, &pXmvbK7Ks})
            for (auto& p : *a) ctx.destroy(p);
    }

    void reset() {
        pos = 0;
        rope_delta = 0;
        state_idx = 0;
        last_hyper_slot = 0;
        emb.reset_context();
        for (auto& sl : slots) sl = SlotState{};
        if (kv_spill.active) kv_spill.reset();
        // Only slot 0 is read before being written (verify chains slot 0 -> 1 -> 2 -> 3)
        std::memset(gdn_S_ring[0].map, 0, gdn_S_ring[0].size);
        std::memset(gdn_conv_ring[0].map, 0, gdn_conv_ring[0].size);
        std::memset(ple_conv_ring[0].map, 0, ple_conv_ring[0].size);
    }

    void print_prof() const {
        if (!opt.prof || prof_tokens == 0) return;
        std::vector<std::pair<std::string, std::pair<uint64_t, double>>> rows(prof_acc.begin(), prof_acc.end());
        std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.second > b.second.second; });
        double gpu_sum = 0.0;
        for (const auto& r : rows) gpu_sum += r.second.second;
        std::fprintf(stderr, "\n[qwen4 prof] %u tokens | CPU emb=%.2f ms/tok | CPU rec=%.2f ms/tok | GPU wait=%.2f ms/tok | GPU sum=%.2f ms/tok\n",
                     prof_tokens, prof_cpu_emb_ms / prof_tokens, prof_cpu_rec_ms / prof_tokens,
                     prof_gpu_wait_ms / prof_tokens, gpu_sum / prof_tokens);
        for (const auto& r : rows) {
            double ms_tok = r.second.second / prof_tokens;
            double calls_tok = double(r.second.first) / prof_tokens;
            std::fprintf(stderr, "  %-24s %6.2f ms/tok (%5.1f%%)  %6.0f calls/tok  (%6.1f us/call)\n",
                         r.first.c_str(), ms_tok, 100.0 * r.second.second / std::max(gpu_sum, 1e-9),
                         calls_tok, ms_tok * 1000.0 / std::max(calls_tok, 1.0));
        }
    }

    // -- M2b NVMe spill pager hooks (no-ops when --kv-store is not active) --
    void spill_write_guard(uint32_t pos0, uint32_t nb) {
        if (kv_spill.active) kv_spill.ensure_write_range(pos0, nb);
    }
    // Burst-copy the GPU-mapped sel region to local RAM first: the CPU-mapped GDDR6
    // view is not cacheable, so per-element loads run ~100x slower than a memcpy.
    std::vector<uint32_t> spill_sel_local;
    void spill_sel_guard(const uint32_t* sel_gpu, uint32_t pos0, uint32_t nb) {
        if (!kv_spill.has_spilled() || !opt.sparse_idx) return;
        if (spill_sel_local.size() < nb * 2052u) spill_sel_local.resize(nb * 2052u);
        std::memcpy(spill_sel_local.data(), sel_gpu, nb * 2052u * 4ull);
        for (uint32_t b = 0; b < nb; ++b) kv_spill.ensure_selected_tokens(spill_sel_local.data() + b * 2052u, pos0 + b);
    }
    void spill_prefill_sel_guard(uint32_t pos0, uint32_t nb, uint32_t mtp_count) {
        if (!kv_spill.has_spilled() || !opt.sparse_idx) return;
        auto t0 = std::chrono::steady_clock::now();
        const uint32_t n_l = 10u + (opt.mtp ? 1u : 0u);
        const uint32_t bmp_words = idx_bmp_words();
        std::vector<uint32_t> bmp;
        for (uint32_t l = 0; l < n_l; ++l) {
            const uint32_t lnb = (l < 10u || mtp_count == 0) ? nb : mtp_count;
            if (lnb == 0) continue;
            if (bmp.size() < bmp_words) bmp.assign(bmp_words, 0);
            // Burst-read the GPU-mapped per-layer distinct-block bitmap (not the 2 MiB sel region:
            // per-element loads on the non-cacheable GDDR6 view run ~100x slower than memcpy).
            std::memcpy(bmp.data(), static_cast<uint8_t*>(idx_bmp_buf.map) + uint64_t(l) * bmp_words * 4ull, bmp_words * 4ull);
            kv_spill.bitmap_union_load(bmp.data(), bmp_words, pos0);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (ms > 25.0) std::fprintf(stderr, "[qwen4] prefill sel guard slow: %.1f ms (pos=%u nb=%u)\n", ms, pos0, nb);
    }
    void spill_write_guard_batch(const uint32_t* slot_ids, uint32_t nb) {
        if (!kv_spill.active || nb == 0) return;
        const uint32_t sblks = slot_ctx / 4u;
        uint32_t blks[4];
        for (uint32_t b = 0; b < nb; ++b) blks[b] = slot_ids[b] * sblks + (slots[slot_ids[b]].pos >> 2u);
        kv_spill.ensure_write_blocks(blks, nb);
    }
    void spill_write_guard_slot(uint32_t s, uint32_t pos0, uint32_t nb) {
        if (kv_spill.active && nb > 0) kv_spill.ensure_write_range(s * slot_ctx + pos0, nb);
    }
    void spill_sel_guard_batch(const uint32_t* sel_gpu, const uint32_t* slot_ids, uint32_t nb) {
        if (!kv_spill.has_spilled() || !opt.sparse_idx || nb == 0) return;
        if (spill_sel_local.size() < nb * 2052u) spill_sel_local.resize(nb * 2052u);
        std::memcpy(spill_sel_local.data(), sel_gpu, nb * 2052u * 4ull);
        const uint32_t sblks = slot_ctx / 4u;
        const uint32_t* sels[4];
        uint32_t bases[4], poses[4];
        for (uint32_t b = 0; b < nb; ++b) {
            sels[b]  = spill_sel_local.data() + b * 2052u;
            bases[b] = slot_ids[b] * sblks;
            poses[b] = slots[slot_ids[b]].pos;
        }
        kv_spill.ensure_selected_tokens_batch(sels, bases, poses, nb);
    }
    std::vector<uint32_t> spill_bmp_local;
    void spill_prefill_layer_guard_slot(uint32_t s, uint32_t sub_idx, uint32_t pos0, uint32_t csz) {
        if (!kv_spill.has_spilled() || !opt.sparse_idx || csz == 0) return;
        const uint32_t sblks = slot_ctx / 4u;
        const uint32_t slot_bmp_words = (sblks + 31u) / 32u;
        if (spill_bmp_local.size() < slot_bmp_words) spill_bmp_local.resize(slot_bmp_words);
        std::memcpy(spill_bmp_local.data(),
                    static_cast<const uint8_t*>(idx_bmp_buf.map) + uint64_t(sub_idx) * uint64_t(idx_bmp_words()) * 4ull,
                    uint64_t(slot_bmp_words) * 4ull);
        kv_spill.bitmap_union_load_slot(s * sblks, spill_bmp_local.data(), slot_bmp_words, pos0, csz);
    }

    // -- M2b persistent session store data path (no-ops when --kv-store is off) --
    Q4SessionStore::Eng sess_eng() {
        Q4SessionStore::Eng e;
        if (!kv_spill.active) return e;
        e.pg = &kv_spill;
        if (opt.sparse_idx) {
            e.idx_pk = (uint8_t*)idx_pk_buf.map;
            e.idx_pk_layer_stride = uint64_t(idx_max_blocks()) * 132ull;
            e.idx_rk = (uint8_t*)idx_rk_buf.map;
            e.n_qsa_layers = opt.mtp ? 11u : 10u;
        }
        e.gdn_S = (const uint8_t*)gdn_S_ring[state_idx].map; e.gdn_S_sz = gdn_S_ring[state_idx].size;
        e.gdn_conv = (const uint8_t*)gdn_conv_ring[state_idx].map; e.gdn_conv_sz = gdn_conv_ring[state_idx].size;
        e.ple_conv = (const uint8_t*)ple_conv_ring[state_idx].map; e.ple_conv_sz = ple_conv_ring[state_idx].size;
        e.hyper = (const uint8_t*)scratch_buf.map + sc.hyper; e.hyper_sz = 8192ull * 4ull;
        return e;
    }
    bool ablit_available() const { return ablit_layers > 0u; }
    bool ablit_enabled() const { return ablit_layers > 0u && ablit_scale_val != 0.0f; }
    float ablit_scale() const { return ablit_scale_val; }
    void set_ablit(float s) {
        if (ablit_layers == 0u || !ablit_buf.map) { ablit_scale_val = 0.0f; return; }
        if (ctx.dev) vkDeviceWaitIdle(ctx.dev);
        ablit_scale_val = s;
        std::memcpy(ablit_buf.map, &ablit_scale_val, sizeof(float));
    }
    void load_ablit() {
        if (opt.ablit.empty()) return;
        std::string ap = (opt.ablit == "auto") ? (opt.dir + "/ablit_openuncensored.safetensors") : opt.ablit;
        std::ifstream f(ap, std::ios::binary);
        if (!f) {
            std::fprintf(stderr, "[qwen4] ablit: not found at %s (continuing stock-only)\n", ap.c_str());
            return;
        }
        uint64_t hlen = 0;
        f.read(reinterpret_cast<char*>(&hlen), 8);
        if (!f || hlen == 0 || hlen > (64ull << 20)) {
            std::fprintf(stderr, "[qwen4] ablit: invalid safetensors header in %s\n", ap.c_str());
            return;
        }
        std::string hdr(size_t(hlen), '\0');
        f.read(hdr.data(), std::streamsize(hlen));
        if (!f) return;
        const uint64_t data_base = 8ull + hlen;
        struct LayerEdit { bool has_b = false; uint64_t b0 = 0, b1 = 0; bool has_s = false; uint64_t s0 = 0, s1 = 0; };
        std::array<LayerEdit, NUM_LAYERS> edits{};
        auto parse_offsets = [&](size_t pos, uint64_t& o0, uint64_t& o1) -> bool {
            size_t ob = hdr.find("\"data_offsets\"", pos);
            if (ob == std::string::npos) return false;
            size_t lb = hdr.find('[', ob);
            size_t rb = (lb != std::string::npos) ? hdr.find(']', lb) : std::string::npos;
            if (lb == std::string::npos || rb == std::string::npos) return false;
            size_t cm = hdr.find(',', lb);
            if (cm == std::string::npos || cm > rb) return false;
            o0 = std::stoull(hdr.substr(lb + 1, cm - lb - 1));
            o1 = std::stoull(hdr.substr(cm + 1, rb - cm - 1));
            return o1 > o0;
        };
        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            const std::string ls = "layers." + std::to_string(l) + ".";
            const char* suffixes[3] = {"linear_attn.out_proj.weight", "self_attn.o_proj.weight", "mlp.shared_expert.down_proj.weight"};
            for (const char* suf : suffixes) {
                std::string kb = ls + suf + ".B\"";
                size_t pb = hdr.find(kb);
                if (pb == std::string::npos) continue;
                uint64_t o0 = 0, o1 = 0;
                if (!parse_offsets(pb + kb.size(), o0, o1) || (o1 - o0) != 2048ull * 2ull * 4ull) continue;
                edits[l].has_b = true; edits[l].b0 = o0; edits[l].b1 = o1;
                std::string ks = ls + suf + ".s\"";
                size_t ps = hdr.find(ks);
                if (ps != std::string::npos) {
                    uint64_t so0 = 0, so1 = 0;
                    if (parse_offsets(ps + ks.size(), so0, so1) && (so1 - so0) == 4ull) {
                        edits[l].has_s = true; edits[l].s0 = so0; edits[l].s1 = so1;
                    }
                }
                break;
            }
        }
        uint32_t cnt = 0;
        for (uint32_t l = 0; l < NUM_LAYERS; ++l) if (edits[l].has_b) ++cnt;
        if (cnt == 0u) {
            std::fprintf(stderr, "[qwen4] ablit: no compatible [2048,2] FP32 layers found in %s\n", ap.c_str());
            return;
        }
        const uint64_t layer_bytes = 2ull * 2048ull * 4ull;
        const uint64_t tot_bytes = 256ull + uint64_t(cnt) * layer_bytes;
        ablit_buf = alloc_gpu(tot_bytes);
        std::memset(ablit_buf.map, 0, size_t(tot_bytes));
        ablit_scale_val = opt.ablit_scale;
        std::memcpy(ablit_buf.map, &ablit_scale_val, sizeof(float));
        std::vector<float> tmp(2048u * 2u);
        uint64_t off = 256ull;
        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            if (!edits[l].has_b) continue;
            float sv = 1.0f;
            if (edits[l].has_s) {
                f.seekg(std::streamoff(data_base + edits[l].s0), std::ios::beg);
                f.read(reinterpret_cast<char*>(&sv), 4);
            }
            f.seekg(std::streamoff(data_base + edits[l].b0), std::ios::beg);
            f.read(reinterpret_cast<char*>(tmp.data()), std::streamsize(tmp.size() * 4ull));
            if (!f) {
                std::fprintf(stderr, "[qwen4] ablit: read error on layer %u\n", l);
                ctx.destroy(ablit_buf); ablit_ptr.fill(0); ablit_layers = 0; ablit_scale_val = 0.0f;
                return;
            }
            const float k = std::sqrt(std::max(0.0f, sv));
            auto* dst = reinterpret_cast<float*>(static_cast<uint8_t*>(ablit_buf.map) + off);
            for (uint32_t c = 0; c < 2048u; ++c) {
                dst[c]        = k * tmp[c * 2u + 0u];
                dst[2048u + c] = k * tmp[c * 2u + 1u];
            }
            ablit_ptr[l] = ablit_buf.addr + off;
            off += layer_bytes;
        }
        ablit_layers = cnt;
        std::fprintf(stderr, "[qwen4] ablit: loaded %u layers (%.1f KiB) from %s (scale=%.2f)\n",
                     ablit_layers, double(tot_bytes) / 1024.0, ap.c_str(), ablit_scale_val);
    }
    bool sess_on() const { return sess.on && !ablit_enabled(); }
    Q4SessionStore::Hit sess_best(const std::vector<uint32_t>& ids, size_t limit) const { return sess.best(ids, limit); }
    void session_save(int& bidx, const std::vector<uint32_t>& toks) {
        if (!sess.on) return;
        const Q4SessionStore::Eng eh = sess_eng();
        if (sess.save(eh, bidx, toks))
            std::fprintf(stderr, "[qwen4] kv-store: saved session %d at %zu tokens (%zu blocks + %.1f MiB rs, ck=%zu)\n",
                         bidx, toks.size(), (toks.size() + 3) / 4, double(Q4SessionStore::rs_bytes(eh)) / (1 << 20),
                         (bidx >= 0 && bidx < int(sess.ss.size())) ? sess.ss[bidx].ck.size() : 0u);
    }
    uint32_t session_restore(int idx, uint32_t ck) {
        if (!sess.on) return 0;
        const Q4SessionStore::Eng eh = sess_eng();
        const uint32_t r = sess.restore(eh, idx, ck);
        if (r > 0) {
            pos = r; state_idx = 0; last_hyper_slot = 0;
            const auto& t = sess.ss[idx].toks;
            emb.hist[0] = (r >= 2) ? t[r - 2] : 0u;
            emb.hist[1] = (r >= 1) ? t[r - 1] : 0u;
        }
        return r;
    }

    bool has_vision() const { return vision.ready; }

    // Encode visual patches [grid_t * grid_h * grid_w, 1536] on GPU using the idle prefill arena.
    void encode_vision(const float* patches, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w, std::vector<float>& out_embeds) {
        if (!vision.ready) throw std::runtime_error("vision not enabled");
        std::vector<uint8_t> ents_bak(2048 * sizeof(XlEnt));
        std::memcpy(ents_bak.data(), static_cast<const uint8_t*>(pf_buf.map) + pf.dense_ents_full, ents_bak.size());
        vision.encode(patches, grid_t, grid_h, grid_w, out_embeds,
                      ctx, pf_buf, cb, fence, pVit, pLinIn, pLinOut, pXl16K6, pXlK6, pXlW8K6);
        auto* dp = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(pf_buf.map) + pf.dense_plist);
        for (uint32_t i = 0; i < 4u * pf_max_nb; ++i) dp[i] = i;
        std::memcpy(static_cast<uint8_t*>(pf_buf.map) + pf.dense_ents_full, ents_bak.data(), ents_bak.size());
    }

    static void fill_embed_4stream(const float* vis_2048, float* dst_8192) {
        for (int s = 0; s < 4; ++s) std::memcpy(dst_8192 + s * 2048, vis_2048, 2048 * sizeof(float));
    }

    uint32_t step(uint32_t token_id, bool need_logits = true, const float* emb_override = nullptr, const uint32_t* pos3_override = nullptr) {
        if (pos >= opt.max_ctx) throw std::runtime_error("context exceeded max_ctx");
        auto te0 = std::chrono::steady_clock::now();
        auto* base = static_cast<uint8_t*>(scratch_buf.map);
        if (emb_override) fill_embed_4stream(emb_override, reinterpret_cast<float*>(base + sc.hyper));
        else emb.decode_embed_4stream(token_id, reinterpret_cast<float*>(base + sc.hyper));
        emb.decode_ngram_step(token_id, reinterpret_cast<float*>(base + sc.ng_emb));
        std::memcpy(base + sc.pos_u32, &pos, 4);
        uint32_t rp = uint32_t(int32_t(pos) + rope_delta);
        uint32_t rp4[4] = {pos3_override ? pos3_override[0] : rp, pos3_override ? pos3_override[1] : rp, pos3_override ? pos3_override[2] : rp, 0u};
        std::memcpy(base + sc.rope_pos, rp4, 16);
        spill_write_guard(pos, 1);
        auto tr0 = std::chrono::steady_clock::now();

        const bool do_prof = opt.prof && qpool != VK_NULL_HANDLE;
        if (has_pooled_layers) {
            auto tw0 = std::chrono::steady_clock::now();
            run_step_hybrid(state_idx, need_logits);
            auto tw1 = std::chrono::steady_clock::now();
            t_gpu += std::chrono::duration<double>(tw1 - tw0).count();
            hybrid_pool.tick();
            spill_sel_guard(reinterpret_cast<const uint32_t*>(base + sc.idx_sel), pos, 1);
            ++pos;
            last_hyper_slot = 0;
            if (!need_logits) return 0;
            uint32_t next_id = 0;
            std::memcpy(&next_id, base + sc.argmax_out, 4);
            return next_id;
        }
        VkCommandBuffer run_cb = VK_NULL_HANDLE;
        if (!do_prof) {
            auto& slot = need_logits ? cb_full[state_idx] : cb_nolog[state_idx];
            if (slot == VK_NULL_HANDLE) {
                slot = ctx.cmd();
                vk::Ctx::begin(slot, false);
                record_step_cb(slot, state_idx, need_logits);
                vk::Ctx::end(slot);
            }
            run_cb = slot;
        }
        if (do_prof) {
            run_cb = cb;
            vkResetCommandBuffer(cb, 0);
            vk::Ctx::begin(cb, true);
            prof_recs.clear();
            vkCmdResetQueryPool(cb, qpool, 0, MAX_TS);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
            vk::Ctx::on_dispatch_ctx = this;
            vk::Ctx::on_dispatch = [](void* self_p, VkCommandBuffer c, const vk::Pipeline& p) {
                auto* self = static_cast<Qwen4FlashEngine*>(self_p);
                uint32_t idx = uint32_t(self->prof_recs.size()) + 1u;
                if (idx < MAX_TS) {
                    vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, self->qpool, idx);
                    const char* nm = p.name.c_str();
                    const char* sl = std::strrchr(nm, '/');
                    self->prof_recs.push_back({sl ? sl + 1 : nm, idx});
                }
            };
            record_step_cb(cb, state_idx, need_logits);
            vk::Ctx::on_dispatch = nullptr;
            vk::Ctx::on_dispatch_ctx = nullptr;
            vk::Ctx::end(cb);
        }
        auto tw0 = std::chrono::steady_clock::now();
        ctx.submit(run_cb, fence);
        ctx.wait_spin(fence);
        auto tw1 = std::chrono::steady_clock::now();
        t_gpu += std::chrono::duration<double>(tw1 - tw0).count();
        spill_sel_guard(reinterpret_cast<const uint32_t*>(base + sc.idx_sel), pos, 1);
        if (do_prof && !prof_recs.empty()) {
            uint32_t n = uint32_t(prof_recs.size()) + 1u;
            auto ts = ctx.read_ts(qpool, n);
            for (size_t i = 0; i < prof_recs.size(); ++i) {
                double ms = double(ts[i + 1] - ts[i]) * ctx.ts_period_ns * 1e-6;
                auto& e = prof_acc[prof_recs[i].name];
                e.first += 1;
                e.second += ms;
            }
            prof_cpu_emb_ms  += std::chrono::duration<double, std::milli>(tr0 - te0).count();
            prof_cpu_rec_ms  += std::chrono::duration<double, std::milli>(tw0 - tr0).count();
            prof_gpu_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
            ++prof_tokens;
        }
        ++pos;
        last_hyper_slot = 0;

        if (!need_logits) return 0;
        uint32_t next_id = 0;
        std::memcpy(&next_id, base + sc.argmax_out, 4);
        return next_id;
    }

    void emit_qsa_proj_sc(VkCommandBuffer c, const LayerRef& L, uint32_t nb) {
        const uint64_t S0 = scratch_buf.addr;
        if (opt.sparse_idx) {
            const LinRef* Ls[4] = {&L.q_proj, &L.k_proj, &L.v_proj, &L.idx_qk_proj};
            const uint64_t ys[4] = {S0 + sc.qsa_qg, S0 + sc.qsa_k, S0 + sc.qsa_v, S0 + sc.idx_iqk};
            if (nb == 1u) emit_exl3_lin_batch4(c, Ls, S0 + sc.x_in, ys);
            else emit_exl3_lin_batch4_nb(c, nb, Ls, S0 + sc.x_in, ys);
        } else if (nb == 1u) {
            emit_exl3_lin_batch3(c, L.q_proj, S0 + sc.x_in, S0 + sc.qsa_qg, L.k_proj, S0 + sc.x_in, S0 + sc.qsa_k, L.v_proj, S0 + sc.x_in, S0 + sc.qsa_v);
        } else {
            emit_exl3_lin_batch3_nb(c, nb, L.q_proj, S0 + sc.x_in, S0 + sc.qsa_qg, L.k_proj, S0 + sc.x_in, S0 + sc.qsa_k, L.v_proj, S0 + sc.x_in, S0 + sc.qsa_v);
        }
    }
    void emit_qsa_proj_pf(VkCommandBuffer c, const LayerRef& L, uint32_t nb, uint64_t ents_off, uint32_t& ent_cur) {
        const uint64_t P0 = pf_buf.addr;
        if (opt.sparse_idx) {
            const LinRef* Ls[4] = {&L.q_proj, &L.k_proj, &L.v_proj, &L.idx_qk_proj};
            const uint64_t ys[4] = {P0 + pf.qkv, P0 + pf.qsa_k, P0 + pf.qsa_v, P0 + pf.idx_iqk};
            emit_exl3_lin_batch4_pf(c, nb, Ls, P0 + pf.x_in, ys, ents_off, ent_cur);
        } else {
            emit_exl3_lin_batch3_pf(c, nb, L.q_proj, P0 + pf.x_in, P0 + pf.qkv, L.k_proj, P0 + pf.x_in, P0 + pf.qsa_k, L.v_proj, P0 + pf.x_in, P0 + pf.qsa_v, ents_off, ent_cur);
        }
    }

    void emit_idx_run(VkCommandBuffer c, const LayerRef& L, uint64_t iqk, uint64_t qi, uint64_t sel, uint64_t pos_addr, uint64_t rope_pos_addr, uint32_t nb, uint64_t bmp = 0) {
        PcIdxPrep ip{iqk, L.idx_q_norm, qi, idx_rk_layer(L.sub_idx), pos_addr, 1e7f, 0u, rope_pos_addr, idx_rk_pos_layer(L.sub_idx)};
        vk::Ctx::dispatch(c, pIdxPrep, &ip, 5, nb, 1);
        vk::Ctx::barrier(c);
        PcIdxPool il{idx_rk_layer(L.sub_idx), idx_pk_layer(L.sub_idx), L.idx_k_norm, pos_addr, nb, 1e7f, idx_rk_pos_layer(L.sub_idx)};
        vk::Ctx::dispatch(c, pIdxPool, &il, (nb + 3u) / 4u + 1u, 1, 1);
        vk::Ctx::barrier(c);
        for (uint32_t t0 = 0; t0 < nb; t0 += 16u) {
            uint32_t cnt = std::min<uint32_t>(16u, nb - t0);
            PcIdxSelect is{qi, idx_pk_layer(L.sub_idx), sel, idx_scr_buf.addr, pos_addr, bmp, t0, 2052u, idx_max_blocks()};
            vk::Ctx::dispatch(c, pIdxSel, &is, 1, cnt, 1);
            vk::Ctx::barrier(c);
        }
    }

    static void emit_host_read_barrier(VkCommandBuffer c) {
        VkMemoryBarrier hb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &hb, 0, nullptr, 0, nullptr);
    }

    void emit_step_layer_pre_moe(VkCommandBuffer c, uint32_t sidx, uint32_t l) {
        const uint64_t S0 = scratch_buf.addr;
        const auto& L = layers[l];
        if (l == 1) {
            PcPle p0{S0 + sc.ng_emb, ple_key_proj, ple_val_proj, S0 + sc.ple_k, S0 + sc.ple_v, 0, 0, 0, 0};
            vk::Ctx::dispatch(c, pPle, &p0, 2560, 1, 1);
            vk::Ctx::barrier(c);
            PcPle p1{S0 + sc.ple_k, S0 + sc.hyper, S0 + sc.ple_v, ple_norm_k, ple_norm_q, ple_norm_c, S0 + sc.ple_gv, S0 + sc.ple_gvn, 1};
            vk::Ctx::dispatch(c, pPle, &p1, 4, 1, 1);
            vk::Ctx::barrier(c);
            PcPle p2{S0 + sc.hyper, S0 + sc.ple_gv, S0 + sc.ple_gvn, ple_conv_w, ple_conv_ring[sidx].addr, 0, 0, 0, 2};
            vk::Ctx::dispatch(c, pPle, &p2, 32, 1, 1);
            vk::Ctx::barrier(c);
        }
        emit_hc_pre(c, L.attn_hc, true);
        if (!L.is_qsa) {
            emit_exl3_lin_batch2(c, L.in_qkv, S0 + sc.x_in, S0 + sc.qkv,
                                    L.in_z,   S0 + sc.x_in, S0 + sc.gdn_z);
            uint64_t conv_st = gdn_conv_ring[sidx].addr + uint64_t(L.sub_idx) * (3ull * 8192ull * 4ull);
            uint64_t s_st    = gdn_S_ring[sidx].addr    + uint64_t(L.sub_idx) * (32ull * 128ull * 128ull * 4ull);
            PcGdn g0{S0 + sc.qkv, L.conv_w, conv_st, conv_st, 0, 0, 0, 0, 0, 0, 0, 0};
            vk::Ctx::dispatch(c, pGdn, &g0, 16, 1, 1);
            vk::Ctx::barrier(c);
            PcGdn g1{S0 + sc.qkv, S0 + sc.gdn_z, S0 + sc.x_in, L.in_a, L.in_b, L.a_log, L.dt_bias, L.gdn_norm, s_st, s_st, S0 + sc.gdn_o, 1};
            vk::Ctx::dispatch(c, pGdn, &g1, 32, 1, 1);
            vk::Ctx::barrier(c);
            emit_exl3_lin(c, L.gdn_out, S0 + sc.gdn_o, S0 + sc.block_out);
        } else {
            emit_qsa_proj_sc(c, L, 1u);
            uint64_t kv_layer = qsa_kv_buf.addr + uint64_t(L.sub_idx) * uint64_t(res_ctx) * kv_pos_bytes();
            constexpr uint32_t QSA_SPLITS = 16u;
            const uint64_t sel_p = opt.sparse_idx ? (S0 + sc.idx_sel) : 0ull;
            PcQsa q0{S0 + sc.qsa_qg, S0 + sc.qsa_k, S0 + sc.qsa_v, L.q_norm, L.k_norm, kv_layer, S0 + sc.qsa_o, S0 + sc.qsa_part, S0 + sc.pos_u32, QSA_SPLITS, 0, 1e7f, sel_p, 2052u, 0u, kv_spill.active ? kv_map_buf.addr : 0ull, S0 + sc.rope_pos};
            vk::Ctx::dispatch(c, pQsa, &q0, 18, 1, 1);
            if (opt.sparse_idx) emit_idx_run(c, L, S0 + sc.idx_iqk, S0 + sc.idx_qi, sel_p, S0 + sc.pos_u32, S0 + sc.rope_pos, 1u);
            else vk::Ctx::barrier(c);
            PcQsa q1 = q0; q1.mode = 1;
            vk::Ctx::dispatch(c, pQsa, &q1, 2, QSA_SPLITS, 1);
            vk::Ctx::barrier(c);
            PcQsa q2 = q0; q2.mode = 2;
            vk::Ctx::dispatch(c, pQsa, &q2, 16, 1, 1);
            vk::Ctx::barrier(c);
            emit_exl3_lin(c, L.o_proj, S0 + sc.qsa_o, S0 + sc.block_out);
        }
        emit_hc_inject(c, l);
        emit_hc_pre(c, L.mlp_hc, true);
    }

    void emit_step_moe_post(VkCommandBuffer c, uint32_t l, uint32_t ns_sg, uint32_t ns_su, uint64_t m_base, uint32_t m_slot) {
        const uint64_t S0 = scratch_buf.addr;
        const auto& L = layers[l];
        const auto& pMoe = moe_pipe(exp_k2[l]);
        uint64_t xh_g = S0 + sc.xh_gu;
        uint64_t xh_u = S0 + sc.xh_gu + 8ull * 2048ull * 4ull;
        uint64_t g_raw = S0 + sc.gu_raw;
        uint64_t u_raw = S0 + sc.gu_raw + 8ull * 512ull * 4ull;
        const uint32_t kh = exp_k2[l], kh_dn = exp_k2_dn[l];
        const uint32_t tb_dn = 65536u * kh_dn, tb_gu = 65536u * kh;
        const uint32_t off_d_tr = 5124u;
        const uint32_t off_g_tr = 5124u + tb_dn + 5124u;
        const uint32_t off_u_tr = off_g_tr + tb_gu + 5124u;

        emit_lin_out(c, L.sh_gate, S0 + sc.lin_yt,  S0 + sc.sh_g, ns_sg);
        emit_lin_out(c, L.sh_up,   S0 + sc.lin_yt2, S0 + sc.sh_u, ns_su);
        PcMoeOps m0{m_base, S0 + sc.eid, S0 + sc.wt, S0 + sc.x_in, xh_g, xh_u, m_slot, 0, kh_dn, kh};
        vk::Ctx::dispatch(c, pMoe, &m0, 128, 1, 1);
        vk::Ctx::barrier(c);

        PcMoeOps sh_act{0, 0, 0, S0 + sc.sh_g, S0 + sc.sh_u, S0 + sc.sh_act, 0, 3, 0, 0};
        vk::Ctx::dispatch(c, pMoe, &sh_act, 4, 1, 1);
        PcXmv xgu{S0 + sc.slot_addrs, xh_g, g_raw, 128, 32, off_g_tr, off_u_tr, 2048, 8 * 2048, 512, 8 * 512};
        vk::Ctx::dispatch(c, xmv_pipe(kh), &xgu, 16, 2, 8);
        vk::Ctx::barrier(c);

        emit_lin_in(c, L.sh_down, S0 + sc.sh_act, S0 + sc.lin_xt);
        PcMoeOps m1{m_base, S0 + sc.eid, S0 + sc.wt, g_raw, u_raw, S0 + sc.xh_d, m_slot, 1, kh_dn, kh};
        vk::Ctx::dispatch(c, pMoe, &m1, 32, 1, 1);
        vk::Ctx::barrier(c);

        uint32_t ns_sd = emit_lin_xmv(c, L.sh_down, S0 + sc.lin_xt, S0 + sc.lin_yt);
        PcXmv xd{S0 + sc.slot_addrs, S0 + sc.xh_d, S0 + sc.d_raw, 32, 128, off_d_tr, 0, 512, 0, 2048, 0};
        vk::Ctx::dispatch(c, xmv_pipe(kh_dn), &xd, 64, 1, 8);
        vk::Ctx::barrier(c);

        emit_lin_out(c, L.sh_down, S0 + sc.lin_yt, S0 + sc.sh_out, ns_sd);
        vk::Ctx::barrier(c);
        PcMoeOps m2{m_base, S0 + sc.eid, S0 + sc.wt, S0 + sc.d_raw, S0 + sc.sh_out, S0 + sc.block_out, m_slot, 2, kh_dn, kh};
        vk::Ctx::dispatch(c, pMoe, &m2, 16, 1, 1);
        vk::Ctx::barrier(c);
        emit_hc_inject(c, l);
    }

    void run_step_hybrid(uint32_t sidx, bool need_logits) {
        const uint64_t S0 = scratch_buf.addr;
        auto* base = static_cast<uint8_t*>(scratch_buf.map);
        vkResetCommandBuffer(cb, 0);
        vk::Ctx::begin(cb, true);
        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            const auto& L = layers[l];
            emit_step_layer_pre_moe(cb, sidx, l);
            const bool res = exp_resident[l];
            PcRouter pr0{S0 + sc.x_in, L.router_w, L.sh_gate_w, S0 + sc.eid, S0 + sc.wt, res ? (S0 + sc.slot_addrs) : 0ull, res ? exp_base[l] : 0ull, S0 + sc.router_logits, res ? exp_slot[l] : 0u, 0, 1};
            vk::Ctx::dispatch(cb, pRouter, &pr0, 257, 1, 1);
            emit_lin_in(cb, L.sh_gate, S0 + sc.x_in, S0 + sc.lin_xt);
            emit_lin_in(cb, L.sh_up,   S0 + sc.x_in, S0 + sc.lin_xt2);
            vk::Ctx::barrier(cb);
            PcRouter pr1 = pr0; pr1.mode = 1;
            vk::Ctx::dispatch(cb, pRouter, &pr1, 1, 1, 1);
            uint32_t ns_sg = emit_lin_xmv(cb, L.sh_gate, S0 + sc.lin_xt,  S0 + sc.lin_yt);
            uint32_t ns_su = emit_lin_xmv(cb, L.sh_up,   S0 + sc.lin_xt2, S0 + sc.lin_yt2);
            if (!res) {
                emit_host_read_barrier(cb);
                vk::Ctx::end(cb);
                ctx.submit(cb, fence);
                ctx.wait_spin(fence);
                uint32_t eids[8];
                std::memcpy(eids, base + sc.eid, 32);
                hybrid_pool.resolve_decode(l, eids, 1u, reinterpret_cast<uint64_t*>(base + sc.eid_slots),
                                           reinterpret_cast<uint64_t*>(base + sc.slot_addrs), nullptr);
                vkResetCommandBuffer(cb, 0);
                vk::Ctx::begin(cb, true);
            } else {
                vk::Ctx::barrier(cb);
            }
            emit_step_moe_post(cb, l, ns_sg, ns_su, res ? exp_base[l] : (S0 + sc.eid_slots), res ? exp_slot[l] : 0u);
        }
        if (need_logits) {
            emit_hc_pre(cb, final_hc, false);
            emit_exl3_lin(cb, lm_head, S0 + sc.x_in, S0 + sc.logits);
            PcArgmax pa{S0 + sc.logits, S0 + sc.argmax_out, VOCAB, 2};
            vk::Ctx::dispatch(cb, pArgmax, &pa, 1, 1, 1);
        }
        vk::Ctx::end(cb);
        ctx.submit(cb, fence);
        ctx.wait_spin(fence);
    }

    void record_step_cb(VkCommandBuffer c, uint32_t sidx, bool need_logits) {
        const uint64_t S0 = scratch_buf.addr;

        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            const auto& L = layers[l];
            // Layer 1 PLE
            if (l == 1) {
                PcPle p0{S0 + sc.ng_emb, ple_key_proj, ple_val_proj, S0 + sc.ple_k, S0 + sc.ple_v, 0, 0, 0, 0};
                vk::Ctx::dispatch(c, pPle, &p0, 2560, 1, 1);
                vk::Ctx::barrier(c);
                PcPle p1{S0 + sc.ple_k, S0 + sc.hyper, S0 + sc.ple_v, ple_norm_k, ple_norm_q, ple_norm_c, S0 + sc.ple_gv, S0 + sc.ple_gvn, 1};
                vk::Ctx::dispatch(c, pPle, &p1, 4, 1, 1);
                vk::Ctx::barrier(c);
                PcPle p2{S0 + sc.hyper, S0 + sc.ple_gv, S0 + sc.ple_gvn, ple_conv_w, ple_conv_ring[sidx].addr, 0, 0, 0, 2};
                vk::Ctx::dispatch(c, pPle, &p2, 32, 1, 1);
                vk::Ctx::barrier(c);
            }

            // 1. Attention Hyper-Connection (pre-mix)
            emit_hc_pre(c, L.attn_hc, true);

            // 2. GDN or QSA (batched independent projections)
            if (!L.is_qsa) {
                emit_exl3_lin_batch2(c, L.in_qkv, S0 + sc.x_in, S0 + sc.qkv,
                                        L.in_z,   S0 + sc.x_in, S0 + sc.gdn_z);
                uint64_t conv_st = gdn_conv_ring[sidx].addr + uint64_t(L.sub_idx) * (3ull * 8192ull * 4ull);
                uint64_t s_st    = gdn_S_ring[sidx].addr    + uint64_t(L.sub_idx) * (32ull * 128ull * 128ull * 4ull);
                PcGdn g0{S0 + sc.qkv, L.conv_w, conv_st, conv_st, 0, 0, 0, 0, 0, 0, 0, 0};
                vk::Ctx::dispatch(c, pGdn, &g0, 16, 1, 1);
                vk::Ctx::barrier(c);
                PcGdn g1{S0 + sc.qkv, S0 + sc.gdn_z, S0 + sc.x_in, L.in_a, L.in_b, L.a_log, L.dt_bias, L.gdn_norm, s_st, s_st, S0 + sc.gdn_o, 1};
                vk::Ctx::dispatch(c, pGdn, &g1, 32, 1, 1);
                vk::Ctx::barrier(c);
                emit_exl3_lin(c, L.gdn_out, S0 + sc.gdn_o, S0 + sc.block_out);
            } else {
                emit_qsa_proj_sc(c, L, 1u);
                uint64_t kv_layer = qsa_kv_buf.addr + uint64_t(L.sub_idx) * uint64_t(res_ctx) * kv_pos_bytes();
                constexpr uint32_t QSA_SPLITS = 16u;
                const uint64_t sel_p = opt.sparse_idx ? (S0 + sc.idx_sel) : 0ull;
                PcQsa q0{S0 + sc.qsa_qg, S0 + sc.qsa_k, S0 + sc.qsa_v, L.q_norm, L.k_norm, kv_layer, S0 + sc.qsa_o, S0 + sc.qsa_part, S0 + sc.pos_u32, QSA_SPLITS, 0, 1e7f, sel_p, 2052u, 0u, kv_spill.active ? kv_map_buf.addr : 0ull, S0 + sc.rope_pos};
                vk::Ctx::dispatch(c, pQsa, &q0, 18, 1, 1);
                if (opt.sparse_idx) emit_idx_run(c, L, S0 + sc.idx_iqk, S0 + sc.idx_qi, sel_p, S0 + sc.pos_u32, S0 + sc.rope_pos, 1u);
                else vk::Ctx::barrier(c);
                PcQsa q1 = q0; q1.mode = 1;
                vk::Ctx::dispatch(c, pQsa, &q1, 2, QSA_SPLITS, 1);
                vk::Ctx::barrier(c);
                PcQsa q2 = q0; q2.mode = 2;
                vk::Ctx::dispatch(c, pQsa, &q2, 16, 1, 1);
                vk::Ctx::barrier(c);
                emit_exl3_lin(c, L.o_proj, S0 + sc.qsa_o, S0 + sc.block_out);
            }

            // Attention residual inject
            emit_hc_inject(c, l);

            // 3. MLP Hyper-Connection (pre-mix)
            emit_hc_pre(c, L.mlp_hc, true);

            // 4. Overlapped Router + Shared Expert + Resident EXL3 MoE (top-8)
            const auto& pMoe = moe_pipe(exp_k2[l]);
            uint64_t xh_g = S0 + sc.xh_gu;
            uint64_t xh_u = S0 + sc.xh_gu + 8ull * 2048ull * 4ull;
            uint64_t g_raw = S0 + sc.gu_raw;
            uint64_t u_raw = S0 + sc.gu_raw + 8ull * 512ull * 4ull;
            const uint32_t kh = exp_k2[l], kh_dn = exp_k2_dn[l];
            const uint32_t tb_dn = 65536u * kh_dn, tb_gu = 65536u * kh;
            const uint32_t off_d_tr = 5124u;
            const uint32_t off_g_tr = 5124u + tb_dn + 5124u;
            const uint32_t off_u_tr = off_g_tr + tb_gu + 5124u;

            // Stage A: Router Mode 0 + Shared gate/up LinIn
            PcRouter pr0{S0 + sc.x_in, L.router_w, L.sh_gate_w, S0 + sc.eid, S0 + sc.wt, S0 + sc.slot_addrs, exp_base[l], S0 + sc.router_logits, exp_slot[l], 0, 1};
            vk::Ctx::dispatch(c, pRouter, &pr0, 257, 1, 1);
            emit_lin_in(c, L.sh_gate, S0 + sc.x_in, S0 + sc.lin_xt);
            emit_lin_in(c, L.sh_up,   S0 + sc.x_in, S0 + sc.lin_xt2);
            vk::Ctx::barrier(c);

            // Stage B: Router Mode 1 (top-8) + Shared gate/up XMV
            PcRouter pr1 = pr0; pr1.mode = 1;
            vk::Ctx::dispatch(c, pRouter, &pr1, 1, 1, 1);
            uint32_t ns_sg = emit_lin_xmv(c, L.sh_gate, S0 + sc.lin_xt,  S0 + sc.lin_yt);
            uint32_t ns_su = emit_lin_xmv(c, L.sh_up,   S0 + sc.lin_xt2, S0 + sc.lin_yt2);
            vk::Ctx::barrier(c);

            // Stage C: Shared gate/up LinOut + Routed had_in_gu
            emit_lin_out(c, L.sh_gate, S0 + sc.lin_yt,  S0 + sc.sh_g, ns_sg);
            emit_lin_out(c, L.sh_up,   S0 + sc.lin_yt2, S0 + sc.sh_u, ns_su);
            PcMoeOps m0{exp_base[l], S0 + sc.eid, S0 + sc.wt, S0 + sc.x_in, xh_g, xh_u, exp_slot[l], 0, kh_dn, kh};
            vk::Ctx::dispatch(c, pMoe, &m0, 128, 1, 1);
            vk::Ctx::barrier(c);

            // Stage D: Shared SwiGLU + Routed gate/up XMV
            PcMoeOps sh_act{0, 0, 0, S0 + sc.sh_g, S0 + sc.sh_u, S0 + sc.sh_act, 0, 3, 0, 0};
            vk::Ctx::dispatch(c, pMoe, &sh_act, 4, 1, 1);
            PcXmv xgu{S0 + sc.slot_addrs, xh_g, g_raw, 128, 32, off_g_tr, off_u_tr, 2048, 8 * 2048, 512, 8 * 512};
            vk::Ctx::dispatch(c, xmv_pipe(kh), &xgu, 16, 2, 8);
            vk::Ctx::barrier(c);

            // Stage E: Shared down LinIn + Routed act_had_d
            emit_lin_in(c, L.sh_down, S0 + sc.sh_act, S0 + sc.lin_xt);
            PcMoeOps m1{exp_base[l], S0 + sc.eid, S0 + sc.wt, g_raw, u_raw, S0 + sc.xh_d, exp_slot[l], 1, kh_dn, kh};
            vk::Ctx::dispatch(c, pMoe, &m1, 32, 1, 1);
            vk::Ctx::barrier(c);

            // Stage F: Shared down XMV + Routed down XMV
            uint32_t ns_sd = emit_lin_xmv(c, L.sh_down, S0 + sc.lin_xt, S0 + sc.lin_yt);
            PcXmv xd{S0 + sc.slot_addrs, S0 + sc.xh_d, S0 + sc.d_raw, 32, 128, off_d_tr, 0, 512, 0, 2048, 0};
            vk::Ctx::dispatch(c, xmv_pipe(kh_dn), &xd, 64, 1, 8);
            vk::Ctx::barrier(c);

            // Stage G: Shared down LinOut -> barrier -> Combine
            emit_lin_out(c, L.sh_down, S0 + sc.lin_yt, S0 + sc.sh_out, ns_sd);
            vk::Ctx::barrier(c);
            PcMoeOps m2{exp_base[l], S0 + sc.eid, S0 + sc.wt, S0 + sc.d_raw, S0 + sc.sh_out, S0 + sc.block_out, exp_slot[l], 2, kh_dn, kh};
            vk::Ctx::dispatch(c, pMoe, &m2, 16, 1, 1);
            vk::Ctx::barrier(c);

            // MLP residual inject
            emit_hc_inject(c, l);
        }

        if (need_logits) {
            emit_hc_pre(c, final_hc, false);
            emit_exl3_lin(c, lm_head, S0 + sc.x_in, S0 + sc.logits);
            PcArgmax pa{S0 + sc.logits, S0 + sc.argmax_out, VOCAB, 2};
            vk::Ctx::dispatch(c, pArgmax, &pa, 1, 1, 1);
        }
    }

    // Run 1 MTP draft step (layer 40) using static pre-recorded command buffers (zero CPU rec, zero WC memcpy).
    uint32_t mtp_step(uint32_t token_id, uint32_t mtp_pos, bool from_trunk, bool need_logits = true, float* conf_out = nullptr, uint32_t hyper_slot_override = 0xFFFFFFFFu, const float* emb_override = nullptr, const uint32_t* pos3_override = nullptr) {
        if (!opt.mtp) throw std::runtime_error("MTP not enabled");
        auto* base = static_cast<uint8_t*>(scratch_buf.map);
        if (emb_override) {
            std::memcpy(base + sc.mtp_emb, emb_override, 2048 * sizeof(float));
        } else {
            float emb4[8192];
            emb.decode_embed_4stream(token_id, emb4);
            std::memcpy(base + sc.mtp_emb, emb4, 2048 * sizeof(float));
        }
        std::memcpy(base + sc.mtp_pos_u32, &mtp_pos, 4);
        uint32_t rp = uint32_t(int32_t(mtp_pos) + rope_delta);
        uint32_t rp4[4] = {pos3_override ? pos3_override[0] : rp, pos3_override ? pos3_override[1] : rp, pos3_override ? pos3_override[2] : rp, 0u};
        std::memcpy(base + sc.mtp_rope_pos, rp4, 16);
        spill_write_guard(mtp_pos, 1);

        VkCommandBuffer* cbp = nullptr;
        uint64_t src_hyper = scratch_buf.addr + sc.mtp_hyper;
        uint32_t hs = (hyper_slot_override < 4u) ? hyper_slot_override : last_hyper_slot;
        if (!need_logits) {
            cbp = &cb_mtp_prefill[hs];
            src_hyper = scratch_buf.addr + sc.hyper + uint64_t(hs) * 8192ull * 4ull;
        } else if (from_trunk) {
            cbp = &cb_mtp_trunk[hs];
            src_hyper = scratch_buf.addr + sc.hyper + uint64_t(hs) * 8192ull * 4ull;
        } else {
            cbp = &cb_mtp_chain;
        }
        if (!exp_resident[NUM_LAYERS]) {
            run_mtp_hybrid(src_hyper, need_logits);
        } else {
            if (*cbp == VK_NULL_HANDLE) {
                *cbp = ctx.cmd();
                vk::Ctx::begin(*cbp, false);
                record_mtp_cb(*cbp, src_hyper, need_logits);
                vk::Ctx::end(*cbp);
            }
            ctx.submit(*cbp, fence);
            ctx.wait_spin(fence);
        }
        spill_sel_guard(reinterpret_cast<const uint32_t*>(base + sc.idx_sel), mtp_pos, 1);
        if (!need_logits) return 0;
        uint32_t draft_id = 0;
        float sum_exp = 1.0f;
        std::memcpy(&draft_id, base + sc.argmax_out, 4);
        std::memcpy(&sum_exp,  base + sc.argmax_out + 8, 4);
        if (conf_out) *conf_out = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
        return draft_id;
    }

    void run_mtp_hybrid(uint64_t src_hyper, bool need_logits) {
        const uint64_t S0 = scratch_buf.addr;
        auto* base = static_cast<uint8_t*>(scratch_buf.map);
        vkResetCommandBuffer(cb, 0);
        vk::Ctx::begin(cb, true);
        PcHc n_h{src_hyper, mtp_norm_hid, S0 + sc.x_norm, 0, 0, 0, 1e-6f, 1};
        vk::Ctx::dispatch(cb, pHc, &n_h, 4, 1, 1);
        PcHc n_e{S0 + sc.mtp_emb, mtp_norm_emb, S0 + sc.mtp_emb_n, 0, 0, 4, 1e-6f, 1};
        vk::Ctx::dispatch(cb, pHc, &n_e, 1, 1, 1);
        vk::Ctx::barrier(cb);
        emit_exl3_lin(cb, mtp_fc_emb, S0 + sc.mtp_emb_n, S0 + sc.mtp_fc_e);
        emit_exl3_lin_nb(cb, 4, mtp_fc_hid, S0 + sc.x_norm, S0 + sc.mtp_fc_h);
        PcHc comb{S0 + sc.mtp_fc_h, S0 + sc.mtp_fc_e, S0 + sc.mtp_hyper, 0, 0, 5, 1e-6f};
        vk::Ctx::dispatch(cb, pHc, &comb, 8, 1, 1);
        vk::Ctx::barrier(cb);
        const auto& L = mtp_layer;
        { PcHc h0{S0 + sc.mtp_hyper, L.attn_hc.norm, S0 + sc.x_norm, 0, 0, 0, 1e-6f}; vk::Ctx::dispatch(cb, pHc, &h0, 4, 1, 1); vk::Ctx::barrier(cb);
          PcHc h1{S0 + sc.x_norm, L.attn_hc.w_down, L.attn_hc.w_inj, S0 + sc.hc_z, S0 + sc.hc_inj, 1, 1e-6f}; vk::Ctx::dispatch(cb, pHc, &h1, 260, 1, 1); vk::Ctx::barrier(cb);
          PcHc h2{S0 + sc.x_norm, L.attn_hc.w_up, S0 + sc.hc_z, S0 + sc.x_in, 0, 2, 1e-6f}; vk::Ctx::dispatch(cb, pHc, &h2, 512, 1, 1); vk::Ctx::barrier(cb); }
        emit_qsa_proj_sc(cb, L, 1u);
        constexpr uint32_t QSA_SPLITS = 16u;
        const uint64_t sel_p = opt.sparse_idx ? (S0 + sc.idx_sel) : 0ull;
        PcQsa q0{S0 + sc.qsa_qg, S0 + sc.qsa_k, S0 + sc.qsa_v, L.q_norm, L.k_norm, mtp_kv_buf.addr, S0 + sc.qsa_o, S0 + sc.qsa_part, S0 + sc.mtp_pos_u32, QSA_SPLITS, 0, 1e7f, sel_p, 2052u, 0u, kv_spill.active ? kv_map_buf.addr : 0ull, S0 + sc.mtp_rope_pos};
        vk::Ctx::dispatch(cb, pQsa, &q0, 18, 1, 1);
        if (opt.sparse_idx) emit_idx_run(cb, L, S0 + sc.idx_iqk, S0 + sc.idx_qi, sel_p, S0 + sc.mtp_pos_u32, S0 + sc.mtp_rope_pos, 1u);
        else vk::Ctx::barrier(cb);
        PcQsa q1 = q0; q1.mode = 1;
        vk::Ctx::dispatch(cb, pQsa, &q1, 2, QSA_SPLITS, 1);
        vk::Ctx::barrier(cb);
        PcQsa q2 = q0; q2.mode = 2;
        vk::Ctx::dispatch(cb, pQsa, &q2, 16, 1, 1);
        vk::Ctx::barrier(cb);
        emit_exl3_lin(cb, L.o_proj, S0 + sc.qsa_o, S0 + sc.block_out);
        { PcHc h3{S0 + sc.mtp_hyper, S0 + sc.block_out, S0 + sc.hc_inj, 0, 0, 3, 1e-6f}; vk::Ctx::dispatch(cb, pHc, &h3, 8, 1, 1); vk::Ctx::barrier(cb); }
        { PcHc h0{S0 + sc.mtp_hyper, L.mlp_hc.norm, S0 + sc.x_norm, 0, 0, 0, 1e-6f}; vk::Ctx::dispatch(cb, pHc, &h0, 4, 1, 1); vk::Ctx::barrier(cb);
          PcHc h1{S0 + sc.x_norm, L.mlp_hc.w_down, L.mlp_hc.w_inj, S0 + sc.hc_z, S0 + sc.hc_inj, 1, 1e-6f}; vk::Ctx::dispatch(cb, pHc, &h1, 260, 1, 1); vk::Ctx::barrier(cb);
          PcHc h2{S0 + sc.x_norm, L.mlp_hc.w_up, S0 + sc.hc_z, S0 + sc.x_in, 0, 2, 1e-6f}; vk::Ctx::dispatch(cb, pHc, &h2, 512, 1, 1); vk::Ctx::barrier(cb); }
        PcRouter pr0{S0 + sc.x_in, L.router_w, L.sh_gate_w, S0 + sc.eid, S0 + sc.wt, 0, 0, S0 + sc.router_logits, 0, 0, 1};
        vk::Ctx::dispatch(cb, pRouter, &pr0, 257, 1, 1);
        emit_lin_in(cb, L.sh_gate, S0 + sc.x_in, S0 + sc.lin_xt);
        emit_lin_in(cb, L.sh_up,   S0 + sc.x_in, S0 + sc.lin_xt2);
        vk::Ctx::barrier(cb);
        PcRouter pr1 = pr0; pr1.mode = 1;
        vk::Ctx::dispatch(cb, pRouter, &pr1, 1, 1, 1);
        uint32_t ns_sg = emit_lin_xmv(cb, L.sh_gate, S0 + sc.lin_xt,  S0 + sc.lin_yt);
        uint32_t ns_su = emit_lin_xmv(cb, L.sh_up,   S0 + sc.lin_xt2, S0 + sc.lin_yt2);
        emit_host_read_barrier(cb);
        vk::Ctx::end(cb);
        ctx.submit(cb, fence);
        ctx.wait_spin(fence);
        uint32_t eids[8];
        std::memcpy(eids, base + sc.eid, 32);
        hybrid_pool.resolve_decode(NUM_LAYERS, eids, 1u, reinterpret_cast<uint64_t*>(base + sc.eid_slots),
                                   reinterpret_cast<uint64_t*>(base + sc.slot_addrs), nullptr);
        vkResetCommandBuffer(cb, 0);
        vk::Ctx::begin(cb, true);
        const uint32_t kh = exp_k2[NUM_LAYERS], kh_dn = exp_k2_dn[NUM_LAYERS];
        const auto& pMoe = moe_pipe(kh);
        const uint32_t tb_dn = 65536u * kh_dn, tb_gu = 65536u * kh;
        const uint32_t off_d_tr = 5124u, off_g_tr = 5124u + tb_dn + 5124u, off_u_tr = off_g_tr + tb_gu + 5124u;
        uint64_t xh_g = S0 + sc.xh_gu, xh_u = S0 + sc.xh_gu + 8ull * 2048ull * 4ull;
        uint64_t g_raw = S0 + sc.gu_raw, u_raw = S0 + sc.gu_raw + 8ull * 512ull * 4ull;
        emit_lin_out(cb, L.sh_gate, S0 + sc.lin_yt,  S0 + sc.sh_g, ns_sg);
        emit_lin_out(cb, L.sh_up,   S0 + sc.lin_yt2, S0 + sc.sh_u, ns_su);
        PcMoeOps m0{S0 + sc.eid_slots, S0 + sc.eid, S0 + sc.wt, S0 + sc.x_in, xh_g, xh_u, 0, 0, kh_dn, kh};
        vk::Ctx::dispatch(cb, pMoe, &m0, 128, 1, 1);
        vk::Ctx::barrier(cb);
        PcMoeOps sh_act{0, 0, 0, S0 + sc.sh_g, S0 + sc.sh_u, S0 + sc.sh_act, 0, 3, 0, 0};
        vk::Ctx::dispatch(cb, pMoe, &sh_act, 4, 1, 1);
        PcXmv xgu{S0 + sc.slot_addrs, xh_g, g_raw, 128, 32, off_g_tr, off_u_tr, 2048, 8 * 2048, 512, 8 * 512};
        vk::Ctx::dispatch(cb, xmv_pipe(kh), &xgu, 16, 2, 8);
        vk::Ctx::barrier(cb);
        emit_lin_in(cb, L.sh_down, S0 + sc.sh_act, S0 + sc.lin_xt);
        PcMoeOps m1{S0 + sc.eid_slots, S0 + sc.eid, S0 + sc.wt, g_raw, u_raw, S0 + sc.xh_d, 0, 1, kh_dn, kh};
        vk::Ctx::dispatch(cb, pMoe, &m1, 32, 1, 1);
        vk::Ctx::barrier(cb);
        uint32_t ns_sd = emit_lin_xmv(cb, L.sh_down, S0 + sc.lin_xt, S0 + sc.lin_yt);
        PcXmv xd{S0 + sc.slot_addrs, S0 + sc.xh_d, S0 + sc.d_raw, 32, 128, off_d_tr, 0, 512, 0, 2048, 0};
        vk::Ctx::dispatch(cb, xmv_pipe(kh_dn), &xd, 64, 1, 8);
        vk::Ctx::barrier(cb);
        emit_lin_out(cb, L.sh_down, S0 + sc.lin_yt, S0 + sc.sh_out, ns_sd);
        vk::Ctx::barrier(cb);
        PcMoeOps m2{S0 + sc.eid_slots, S0 + sc.eid, S0 + sc.wt, S0 + sc.d_raw, S0 + sc.sh_out, S0 + sc.block_out, 0, 2, kh_dn, kh};
        vk::Ctx::dispatch(cb, pMoe, &m2, 16, 1, 1);
        vk::Ctx::barrier(cb);
        { PcHc h3{S0 + sc.mtp_hyper, S0 + sc.block_out, S0 + sc.hc_inj, 0, 0, 3, 1e-6f}; vk::Ctx::dispatch(cb, pHc, &h3, 8, 1, 1); vk::Ctx::barrier(cb); }
        if (need_logits) {
            PcHc h0{S0 + sc.mtp_hyper, mtp_final_hc.norm, S0 + sc.x_norm, 0, 0, 0, 1e-6f}; vk::Ctx::dispatch(cb, pHc, &h0, 4, 1, 1); vk::Ctx::barrier(cb);
            PcHc h1{S0 + sc.x_norm, mtp_final_hc.w_down, 0, S0 + sc.hc_z, 0, 1, 1e-6f}; vk::Ctx::dispatch(cb, pHc, &h1, 256, 1, 1); vk::Ctx::barrier(cb);
            PcHc h2{S0 + sc.x_norm, mtp_final_hc.w_up, S0 + sc.hc_z, S0 + sc.x_in, 0, 2, 1e-6f}; vk::Ctx::dispatch(cb, pHc, &h2, 512, 1, 1); vk::Ctx::barrier(cb);
            emit_exl3_lin(cb, lm_head, S0 + sc.x_in, S0 + sc.logits);
            PcArgmax pa{S0 + sc.logits, S0 + sc.argmax_out, VOCAB, 1};
            vk::Ctx::dispatch(cb, pArgmax, &pa, 1, 1, 1);
        }
        vk::Ctx::end(cb);
        ctx.submit(cb, fence);
        ctx.wait_spin(fence);
    }

    void record_mtp_cb(VkCommandBuffer cb_mtp, uint64_t src_hyper, bool need_logits) {
        const uint64_t S0 = scratch_buf.addr;

        // 1. MTP input combine: grouped_norm(src_hyper) -> batched 4-stream fc_hidden + fc_embedding(norm(emb))
        PcHc n_h{src_hyper, mtp_norm_hid, S0 + sc.x_norm, 0, 0, 0, 1e-6f, 1};
        vk::Ctx::dispatch(cb_mtp, pHc, &n_h, 4, 1, 1);
        PcHc n_e{S0 + sc.mtp_emb, mtp_norm_emb, S0 + sc.mtp_emb_n, 0, 0, 4, 1e-6f, 1};
        vk::Ctx::dispatch(cb_mtp, pHc, &n_e, 1, 1, 1);
        vk::Ctx::barrier(cb_mtp);

        emit_exl3_lin(cb_mtp, mtp_fc_emb, S0 + sc.mtp_emb_n, S0 + sc.mtp_fc_e);
        emit_exl3_lin_nb(cb_mtp, 4, mtp_fc_hid, S0 + sc.x_norm, S0 + sc.mtp_fc_h);
        PcHc comb{S0 + sc.mtp_fc_h, S0 + sc.mtp_fc_e, S0 + sc.mtp_hyper, 0, 0, 5, 1e-6f};
        vk::Ctx::dispatch(cb_mtp, pHc, &comb, 8, 1, 1);
        vk::Ctx::barrier(cb_mtp);

        // 2. MTP layer 0: QSA + MoE (operates on sc.mtp_hyper)
        const auto& L = mtp_layer;
        // Attention HC pre
        { PcHc h0{S0 + sc.mtp_hyper, L.attn_hc.norm, S0 + sc.x_norm, 0, 0, 0, 1e-6f}; vk::Ctx::dispatch(cb_mtp, pHc, &h0, 4, 1, 1); vk::Ctx::barrier(cb_mtp);
          PcHc h1{S0 + sc.x_norm, L.attn_hc.w_down, L.attn_hc.w_inj, S0 + sc.hc_z, S0 + sc.hc_inj, 1, 1e-6f}; vk::Ctx::dispatch(cb_mtp, pHc, &h1, 260, 1, 1); vk::Ctx::barrier(cb_mtp);
          PcHc h2{S0 + sc.x_norm, L.attn_hc.w_up, S0 + sc.hc_z, S0 + sc.x_in, 0, 2, 1e-6f}; vk::Ctx::dispatch(cb_mtp, pHc, &h2, 512, 1, 1); vk::Ctx::barrier(cb_mtp); }
        // QSA
        emit_qsa_proj_sc(cb_mtp, L, 1u);
        constexpr uint32_t QSA_SPLITS = 16u;
        const uint64_t sel_p = opt.sparse_idx ? (S0 + sc.idx_sel) : 0ull;
        PcQsa q0{S0 + sc.qsa_qg, S0 + sc.qsa_k, S0 + sc.qsa_v, L.q_norm, L.k_norm, mtp_kv_buf.addr, S0 + sc.qsa_o, S0 + sc.qsa_part, S0 + sc.mtp_pos_u32, QSA_SPLITS, 0, 1e7f, sel_p, 2052u, 0u, kv_spill.active ? kv_map_buf.addr : 0ull, S0 + sc.mtp_rope_pos};
        vk::Ctx::dispatch(cb_mtp, pQsa, &q0, 18, 1, 1);
        if (opt.sparse_idx) emit_idx_run(cb_mtp, L, S0 + sc.idx_iqk, S0 + sc.idx_qi, sel_p, S0 + sc.mtp_pos_u32, S0 + sc.mtp_rope_pos, 1u);
        else vk::Ctx::barrier(cb_mtp);
        PcQsa q1 = q0; q1.mode = 1;
        vk::Ctx::dispatch(cb_mtp, pQsa, &q1, 2, QSA_SPLITS, 1);
        vk::Ctx::barrier(cb_mtp);
        PcQsa q2 = q0; q2.mode = 2;
        vk::Ctx::dispatch(cb_mtp, pQsa, &q2, 16, 1, 1);
        vk::Ctx::barrier(cb_mtp);
        emit_exl3_lin(cb_mtp, L.o_proj, S0 + sc.qsa_o, S0 + sc.block_out);
        { PcHc h3{S0 + sc.mtp_hyper, S0 + sc.block_out, S0 + sc.hc_inj, 0, 0, 3, 1e-6f}; vk::Ctx::dispatch(cb_mtp, pHc, &h3, 8, 1, 1); vk::Ctx::barrier(cb_mtp); }

        // MLP HC pre
        { PcHc h0{S0 + sc.mtp_hyper, L.mlp_hc.norm, S0 + sc.x_norm, 0, 0, 0, 1e-6f}; vk::Ctx::dispatch(cb_mtp, pHc, &h0, 4, 1, 1); vk::Ctx::barrier(cb_mtp);
          PcHc h1{S0 + sc.x_norm, L.mlp_hc.w_down, L.mlp_hc.w_inj, S0 + sc.hc_z, S0 + sc.hc_inj, 1, 1e-6f}; vk::Ctx::dispatch(cb_mtp, pHc, &h1, 260, 1, 1); vk::Ctx::barrier(cb_mtp);
          PcHc h2{S0 + sc.x_norm, L.mlp_hc.w_up, S0 + sc.hc_z, S0 + sc.x_in, 0, 2, 1e-6f}; vk::Ctx::dispatch(cb_mtp, pHc, &h2, 512, 1, 1); vk::Ctx::barrier(cb_mtp); }

        // MoE (layer 40, K=2)
        const uint32_t kh = exp_k2[NUM_LAYERS], kh_dn = exp_k2_dn[NUM_LAYERS];
        const auto& pMoe = moe_pipe(kh);
        const uint32_t tb_dn = 65536u * kh_dn, tb_gu = 65536u * kh;
        const uint32_t off_d_tr = 5124u, off_g_tr = 5124u + tb_dn + 5124u, off_u_tr = off_g_tr + tb_gu + 5124u;
        uint64_t xh_g = S0 + sc.xh_gu, xh_u = S0 + sc.xh_gu + 8ull * 2048ull * 4ull;
        uint64_t g_raw = S0 + sc.gu_raw, u_raw = S0 + sc.gu_raw + 8ull * 512ull * 4ull;

        PcRouter pr0{S0 + sc.x_in, L.router_w, L.sh_gate_w, S0 + sc.eid, S0 + sc.wt, S0 + sc.slot_addrs, exp_base[NUM_LAYERS], S0 + sc.router_logits, exp_slot[NUM_LAYERS], 0, 1};
        vk::Ctx::dispatch(cb_mtp, pRouter, &pr0, 257, 1, 1);
        emit_lin_in(cb_mtp, L.sh_gate, S0 + sc.x_in, S0 + sc.lin_xt);
        emit_lin_in(cb_mtp, L.sh_up,   S0 + sc.x_in, S0 + sc.lin_xt2);
        vk::Ctx::barrier(cb_mtp);
        PcRouter pr1 = pr0; pr1.mode = 1;
        vk::Ctx::dispatch(cb_mtp, pRouter, &pr1, 1, 1, 1);
        uint32_t ns_sg = emit_lin_xmv(cb_mtp, L.sh_gate, S0 + sc.lin_xt,  S0 + sc.lin_yt);
        uint32_t ns_su = emit_lin_xmv(cb_mtp, L.sh_up,   S0 + sc.lin_xt2, S0 + sc.lin_yt2);
        vk::Ctx::barrier(cb_mtp);
        emit_lin_out(cb_mtp, L.sh_gate, S0 + sc.lin_yt,  S0 + sc.sh_g, ns_sg);
        emit_lin_out(cb_mtp, L.sh_up,   S0 + sc.lin_yt2, S0 + sc.sh_u, ns_su);
        PcMoeOps m0{exp_base[NUM_LAYERS], S0 + sc.eid, S0 + sc.wt, S0 + sc.x_in, xh_g, xh_u, exp_slot[NUM_LAYERS], 0, kh_dn, kh};
        vk::Ctx::dispatch(cb_mtp, pMoe, &m0, 128, 1, 1);
        vk::Ctx::barrier(cb_mtp);
        PcMoeOps sh_act{0, 0, 0, S0 + sc.sh_g, S0 + sc.sh_u, S0 + sc.sh_act, 0, 3, 0, 0};
        vk::Ctx::dispatch(cb_mtp, pMoe, &sh_act, 4, 1, 1);
        PcXmv xgu{S0 + sc.slot_addrs, xh_g, g_raw, 128, 32, off_g_tr, off_u_tr, 2048, 8 * 2048, 512, 8 * 512};
        vk::Ctx::dispatch(cb_mtp, xmv_pipe(kh), &xgu, 16, 2, 8);
        vk::Ctx::barrier(cb_mtp);
        emit_lin_in(cb_mtp, L.sh_down, S0 + sc.sh_act, S0 + sc.lin_xt);
        PcMoeOps m1{exp_base[NUM_LAYERS], S0 + sc.eid, S0 + sc.wt, g_raw, u_raw, S0 + sc.xh_d, exp_slot[NUM_LAYERS], 1, kh_dn, kh};
        vk::Ctx::dispatch(cb_mtp, pMoe, &m1, 32, 1, 1);
        vk::Ctx::barrier(cb_mtp);
        uint32_t ns_sd = emit_lin_xmv(cb_mtp, L.sh_down, S0 + sc.lin_xt, S0 + sc.lin_yt);
        PcXmv xd{S0 + sc.slot_addrs, S0 + sc.xh_d, S0 + sc.d_raw, 32, 128, off_d_tr, 0, 512, 0, 2048, 0};
        vk::Ctx::dispatch(cb_mtp, xmv_pipe(kh_dn), &xd, 64, 1, 8);
        vk::Ctx::barrier(cb_mtp);
        emit_lin_out(cb_mtp, L.sh_down, S0 + sc.lin_yt, S0 + sc.sh_out, ns_sd);
        vk::Ctx::barrier(cb_mtp);
        PcMoeOps m2{exp_base[NUM_LAYERS], S0 + sc.eid, S0 + sc.wt, S0 + sc.d_raw, S0 + sc.sh_out, S0 + sc.block_out, exp_slot[NUM_LAYERS], 2, kh_dn, kh};
        vk::Ctx::dispatch(cb_mtp, pMoe, &m2, 16, 1, 1);
        vk::Ctx::barrier(cb_mtp);
        { PcHc h3{S0 + sc.mtp_hyper, S0 + sc.block_out, S0 + sc.hc_inj, 0, 0, 3, 1e-6f}; vk::Ctx::dispatch(cb_mtp, pHc, &h3, 8, 1, 1); vk::Ctx::barrier(cb_mtp); }

        if (need_logits) {
            PcHc h0{S0 + sc.mtp_hyper, mtp_final_hc.norm, S0 + sc.x_norm, 0, 0, 0, 1e-6f}; vk::Ctx::dispatch(cb_mtp, pHc, &h0, 4, 1, 1); vk::Ctx::barrier(cb_mtp);
            PcHc h1{S0 + sc.x_norm, mtp_final_hc.w_down, 0, S0 + sc.hc_z, 0, 1, 1e-6f}; vk::Ctx::dispatch(cb_mtp, pHc, &h1, 256, 1, 1); vk::Ctx::barrier(cb_mtp);
            PcHc h2{S0 + sc.x_norm, mtp_final_hc.w_up, S0 + sc.hc_z, S0 + sc.x_in, 0, 2, 1e-6f}; vk::Ctx::dispatch(cb_mtp, pHc, &h2, 512, 1, 1); vk::Ctx::barrier(cb_mtp);
            emit_exl3_lin(cb_mtp, lm_head, S0 + sc.x_in, S0 + sc.logits);
            PcArgmax pa{S0 + sc.logits, S0 + sc.argmax_out, VOCAB, 1};
            vk::Ctx::dispatch(cb_mtp, pArgmax, &pa, 1, 1, 1);
        }
    }

    // Batched multi-token forward (2 <= nb <= 4) for MTP speculative verification and fast prefill.
    // Dense trunk weights (GDN, QSA, shared expert, HC, router, lm_head) are read ONCE across all nb tokens.
    // Recurrent states (GDN S/conv, PLE conv) chain buf -> tmp[0] -> tmp[1] -> tmp[2] -> buf for O(1) rollback.
    void verify_batch(const uint32_t* tokens, uint32_t nb, bool need_logits = true, const float* const* emb_ptrs = nullptr, const uint32_t* pos3_override = nullptr) {
        if (nb < 2 || nb > 4) throw std::runtime_error("verify_batch requires 2 <= nb <= 4");
        if (pos + nb > opt.max_ctx) throw std::runtime_error("context exceeded max_ctx");
        auto* base = static_cast<uint8_t*>(scratch_buf.map);
        for (uint32_t b = 0; b < nb; ++b) {
            if (emb_ptrs && emb_ptrs[b]) fill_embed_4stream(emb_ptrs[b], reinterpret_cast<float*>(base + sc.hyper + b * 8192ull * 4ull));
            else emb.decode_embed_4stream(tokens[b], reinterpret_cast<float*>(base + sc.hyper + b * 8192ull * 4ull));
            emb.decode_ngram_step(tokens[b], reinterpret_cast<float*>(base + sc.ng_emb + b * 2048ull * 4ull));
            ver_hist_after[b] = {emb.hist[0], emb.hist[1]};
            uint32_t p = pos + b;
            std::memcpy(base + sc.pos_u32 + b * 4ull, &p, 4);
            uint32_t rp = uint32_t(int32_t(p) + rope_delta);
            uint32_t rp4[4] = {pos3_override ? pos3_override[b * 4u + 0u] : rp, pos3_override ? pos3_override[b * 4u + 1u] : rp, pos3_override ? pos3_override[b * 4u + 2u] : rp, 0u};
            std::memcpy(base + sc.rope_pos + b * 16ull, rp4, 16);
        }
        spill_write_guard(pos, nb);

        if (has_pooled_layers) {
            auto tw0 = std::chrono::steady_clock::now();
            run_verify_hybrid(state_idx, nb, need_logits);
            auto tw1 = std::chrono::steady_clock::now();
            t_gpu += std::chrono::duration<double>(tw1 - tw0).count();
            spill_sel_guard(reinterpret_cast<const uint32_t*>(base + sc.idx_sel), pos, nb);
            return;
        }

        auto& slot = need_logits ? cb_ver_log[state_idx][nb - 2] : cb_ver_nolog[state_idx][nb - 2];
        if (slot == VK_NULL_HANDLE) {
            slot = ctx.cmd();
            vk::Ctx::begin(slot, false);
            record_verify_cb(slot, state_idx, nb, need_logits);
            vk::Ctx::end(slot);
        }

        auto tw0 = std::chrono::steady_clock::now();
        ctx.submit(slot, fence);
        ctx.wait_spin(fence);
        auto tw1 = std::chrono::steady_clock::now();
        t_gpu += std::chrono::duration<double>(tw1 - tw0).count();
        spill_sel_guard(reinterpret_cast<const uint32_t*>(base + sc.idx_sel), pos, nb);
    }

    // Commit the first `accepted` tokens (1 <= accepted <= nb) of the last verify_batch call in O(1).
    void commit_verify(uint32_t accepted) {
        if (accepted < 1 || accepted > 4) throw std::runtime_error("bad accepted count");
        emb.hist[0] = ver_hist_after[accepted - 1][0];
        emb.hist[1] = ver_hist_after[accepted - 1][1];
        pos += accepted;
        state_idx = (state_idx + accepted) & 3u;
        last_hyper_slot = accepted - 1u;
        if (has_pooled_layers) hybrid_pool.tick();
    }

    // Fast matrix-matrix prefill chunk (1 <= nb <= pf_max_nb) using exl3_xmvl16 + pure GPU expert-major grouping.
    // Updates GDN/PLE recurrent state in-place at state_idx; optionally runs batched MTP KV prefill in the same submit.
    uint32_t prefill_chunk(const uint32_t* tokens, uint32_t nb, bool need_logits, const uint32_t* mtp_next_tokens = nullptr, uint32_t mtp_count = 0, const float* const* emb_ptrs = nullptr, const uint32_t* pos3_override = nullptr, const float* const* mtp_emb_ptrs = nullptr) {
        if (nb == 0 || nb > pf_max_nb) throw std::runtime_error("prefill_chunk: invalid nb");
        if (pos + nb > opt.max_ctx) throw std::runtime_error("context exceeded max_ctx");
        if (!opt.mtp) mtp_count = 0;
        if (mtp_count > nb) mtp_count = nb;

        auto* pbase = static_cast<uint8_t*>(pf_buf.map);
        for (uint32_t b = 0; b < nb; ++b) {
            if (emb_ptrs && emb_ptrs[b]) fill_embed_4stream(emb_ptrs[b], reinterpret_cast<float*>(pbase + pf.hyper + uint64_t(b) * 8192ull * 4ull));
            else emb.decode_embed_4stream(tokens[b], reinterpret_cast<float*>(pbase + pf.hyper + uint64_t(b) * 8192ull * 4ull));
            emb.decode_ngram_step(tokens[b], reinterpret_cast<float*>(pbase + pf.ng_emb + uint64_t(b) * 2048ull * 4ull));
        }
        if (pos3_override) {
            std::memcpy(pbase + pf.rope_pos, pos3_override, uint64_t(nb) * 16ull);
        } else {
            auto* rp_dst = reinterpret_cast<uint32_t*>(pbase + pf.rope_pos);
            for (uint32_t b = 0; b < nb; ++b) {
                uint32_t rp = uint32_t(int32_t(pos + b) + rope_delta);
                rp_dst[b * 4u + 0u] = rp; rp_dst[b * 4u + 1u] = rp; rp_dst[b * 4u + 2u] = rp; rp_dst[b * 4u + 3u] = 0u;
            }
        }
        if (mtp_count > 0 && mtp_next_tokens) {
            float emb4[8192];
            for (uint32_t b = 0; b < mtp_count; ++b) {
                if (mtp_emb_ptrs && mtp_emb_ptrs[b]) std::memcpy(pbase + pf.mtp_emb + uint64_t(b) * 2048ull * 4ull, mtp_emb_ptrs[b], 2048ull * 4ull);
                else {
                    emb.decode_embed_4stream(mtp_next_tokens[b], emb4);
                    std::memcpy(pbase + pf.mtp_emb + uint64_t(b) * 2048ull * 4ull, emb4, 2048ull * 4ull);
                }
            }
        }
        std::memcpy(pbase + pf.pos_u32, &pos, 4);
        spill_write_guard(pos, nb);

        if (has_pooled_layers) {
            auto tw0 = std::chrono::steady_clock::now();
            run_prefill_hybrid(state_idx, nb, need_logits, mtp_count);
            auto tw1 = std::chrono::steady_clock::now();
            t_gpu += std::chrono::duration<double>(tw1 - tw0).count();
            hybrid_pool.tick();
            spill_prefill_sel_guard(pos, nb, mtp_count);
            pos += nb;
            last_hyper_slot = 0;
            if (!need_logits) return 0;
            return argmax_at(0);
        }

        VkCommandBuffer run_cb = VK_NULL_HANDLE;
        const bool do_prof = opt.prof && qpool != VK_NULL_HANDLE;
        const bool can_cache = (!do_prof && !need_logits && nb == pf_max_nb && (mtp_count == 0 || mtp_count == pf_max_nb));
        if (can_cache) {
            auto& slot = (mtp_count > 0) ? cb_pf_full_mtp[state_idx] : cb_pf_full[state_idx];
            if (slot == VK_NULL_HANDLE) {
                slot = ctx.cmd();
                vk::Ctx::begin(slot, false);
                record_prefill_cb(slot, state_idx, nb, false, mtp_count, pf.dense_ents_full);
                vk::Ctx::end(slot);
            }
            run_cb = slot;
        } else {
            run_cb = cb;
            vkResetCommandBuffer(cb, 0);
            vk::Ctx::begin(cb, true);
            if (do_prof) {
                prof_recs.clear();
                vkCmdResetQueryPool(cb, qpool, 0, MAX_TS);
                vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qpool, 0);
                vk::Ctx::on_dispatch_ctx = this;
                vk::Ctx::on_dispatch = [](void* self_p, VkCommandBuffer c, const vk::Pipeline& p) {
                    auto* self = static_cast<Qwen4FlashEngine*>(self_p);
                    uint32_t idx = uint32_t(self->prof_recs.size()) + 1u;
                    if (idx < MAX_TS) {
                        vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, self->qpool, idx);
                        const char* nm = p.name.c_str();
                        const char* sl = std::strrchr(nm, '/');
                        self->prof_recs.push_back({sl ? sl + 1 : nm, idx});
                    }
                };
            }
            record_prefill_cb(cb, state_idx, nb, need_logits, mtp_count, pf.dense_ents_dyn);
            if (do_prof) {
                vk::Ctx::on_dispatch = nullptr;
                vk::Ctx::on_dispatch_ctx = nullptr;
            }
            vk::Ctx::end(cb);
        }

        auto tw0 = std::chrono::steady_clock::now();
        ctx.submit(run_cb, fence);
        ctx.wait_spin(fence);
        auto tw1 = std::chrono::steady_clock::now();
        t_gpu += std::chrono::duration<double>(tw1 - tw0).count();
        spill_prefill_sel_guard(pos, nb, mtp_count);
        if (do_prof && !prof_recs.empty()) {
            uint32_t n = uint32_t(prof_recs.size()) + 1u;
            auto ts = ctx.read_ts(qpool, n);
            for (size_t i = 0; i < prof_recs.size(); ++i) {
                double ms = double(ts[i + 1] - ts[i]) * ctx.ts_period_ns * 1e-6;
                auto& e = prof_acc[prof_recs[i].name];
                e.first += 1;
                e.second += ms;
            }
            prof_gpu_wait_ms += std::chrono::duration<double, std::milli>(tw1 - tw0).count();
            prof_tokens += nb;
        }

        pos += nb;
        last_hyper_slot = 0;
        if (!need_logits) return 0;
        return argmax_at(0);
    }

    void reset_slot(uint32_t s) {
        if (s >= 4u) throw std::runtime_error("reset_slot: invalid slot");
        slots[s] = SlotState{};
        if (kv_spill.active) {
            const uint32_t sblks = slot_ctx / 4u;
            kv_spill.free_block_range(s * sblks, (s + 1u) * sblks);
        }
        std::memset(gdn_S_ring[s].map, 0, gdn_S_ring[s].size);
        std::memset(gdn_conv_ring[s].map, 0, gdn_conv_ring[s].size);
        std::memset(ple_conv_ring[s].map, 0, ple_conv_ring[s].size);
    }

    void emit_idx_run_slot(VkCommandBuffer c, const LayerRef& L, uint32_t s, uint64_t iqk, uint64_t qi, uint64_t sel, uint64_t pos_addr, uint64_t rope_pos_addr, uint32_t nb, uint64_t bmp_ptr = 0ull) {
        PcIdxPrep ip{iqk, L.idx_q_norm, qi, idx_rk_slot(L.sub_idx, s), pos_addr, 1e7f, 0u, rope_pos_addr, idx_rk_pos_slot(L.sub_idx, s)};
        vk::Ctx::dispatch(c, pIdxPrep, &ip, 5, nb, 1);
        vk::Ctx::barrier(c);
        PcIdxPool il{idx_rk_slot(L.sub_idx, s), idx_pk_slot(L.sub_idx, s), L.idx_k_norm, pos_addr, nb, 1e7f, idx_rk_pos_slot(L.sub_idx, s)};
        vk::Ctx::dispatch(c, pIdxPool, &il, (nb + 3u) / 4u + 1u, 1, 1);
        vk::Ctx::barrier(c);
        for (uint32_t t0 = 0; t0 < nb; t0 += 16u) {
            uint32_t cnt = std::min<uint32_t>(16u, nb - t0);
            PcIdxSelect is{qi, idx_pk_slot(L.sub_idx, s), sel, idx_scr_buf.addr, pos_addr, bmp_ptr, t0, 2052u, idx_max_blocks()};
            vk::Ctx::dispatch(c, pIdxSel, &is, 1, cnt, 1);
            vk::Ctx::barrier(c);
        }
    }

    // M6: Record static resident CB for an ascending subset of slots (1 <= nb <= 4).
    void record_batch_cb(VkCommandBuffer c, const uint32_t* slot_ids, uint32_t nb, bool need_logits) {
        const uint64_t S0 = scratch_buf.addr;
        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            const auto& L = layers[l];
            if (l == 1) {
                for (uint32_t b = 0; b < nb; ++b) {
                    PcPle p0{S0 + sc.ng_emb + b * 2048ull * 4ull, ple_key_proj, ple_val_proj,
                             S0 + sc.ple_k + b * 8192ull * 4ull, S0 + sc.ple_v + b * 2048ull * 4ull, 0, 0, 0, 0};
                    vk::Ctx::dispatch(c, pPle, &p0, 2560, 1, 1);
                }
                vk::Ctx::barrier(c);
                for (uint32_t b = 0; b < nb; ++b) {
                    PcPle p1{S0 + sc.ple_k + b * 8192ull * 4ull, S0 + sc.hyper + b * 8192ull * 4ull, S0 + sc.ple_v + b * 2048ull * 4ull,
                             ple_norm_k, ple_norm_q, ple_norm_c,
                             S0 + sc.ple_gv + b * 8192ull * 4ull, S0 + sc.ple_gvn + b * 8192ull * 4ull, 1};
                    vk::Ctx::dispatch(c, pPle, &p1, 4, 1, 1);
                }
                vk::Ctx::barrier(c);
                for (uint32_t b = 0; b < nb; ++b) {
                    uint64_t pst = ple_conv_ring[slot_ids[b]].addr;
                    PcPle p2{S0 + sc.hyper + b * 8192ull * 4ull, S0 + sc.ple_gv + b * 8192ull * 4ull, S0 + sc.ple_gvn + b * 8192ull * 4ull,
                             ple_conv_w, pst, pst, 0, 0, 2};
                    vk::Ctx::dispatch(c, pPle, &p2, 32, 1, 1);
                }
                vk::Ctx::barrier(c);
            }
            if (nb == 1u) emit_hc_pre(c, L.attn_hc, true);
            else emit_hc_pre_nb(c, nb, L.attn_hc, true);

            if (!L.is_qsa) {
                if (nb == 1u) emit_exl3_lin_batch2(c, L.in_qkv, S0 + sc.x_in, S0 + sc.qkv, L.in_z, S0 + sc.x_in, S0 + sc.gdn_z);
                else emit_exl3_lin_batch2_nb(c, nb, L.in_qkv, S0 + sc.x_in, S0 + sc.qkv, L.in_z, S0 + sc.x_in, S0 + sc.gdn_z);
                const uint64_t conv_off = uint64_t(L.sub_idx) * (3ull * 8192ull * 4ull);
                const uint64_t s_off    = uint64_t(L.sub_idx) * (32ull * 128ull * 128ull * 4ull);
                for (uint32_t b = 0; b < nb; ++b) {
                    uint64_t cst = gdn_conv_ring[slot_ids[b]].addr + conv_off;
                    PcGdn g0{S0 + sc.qkv + b * 8192ull * 4ull, L.conv_w, cst, cst, 0, 0, 0, 0, 0, 0, 0, 0};
                    vk::Ctx::dispatch(c, pGdn, &g0, 16, 1, 1);
                }
                vk::Ctx::barrier(c);
                for (uint32_t b = 0; b < nb; ++b) {
                    uint64_t sst = gdn_S_ring[slot_ids[b]].addr + s_off;
                    PcGdn g1{S0 + sc.qkv + b * 8192ull * 4ull, S0 + sc.gdn_z + b * 4096ull * 4ull, S0 + sc.x_in + b * 2048ull * 4ull,
                             L.in_a, L.in_b, L.a_log, L.dt_bias, L.gdn_norm, sst, sst, S0 + sc.gdn_o + b * 4096ull * 4ull, 1};
                    vk::Ctx::dispatch(c, pGdn, &g1, 32, 1, 1);
                }
                vk::Ctx::barrier(c);
                if (nb == 1u) emit_exl3_lin(c, L.gdn_out, S0 + sc.gdn_o, S0 + sc.block_out);
                else emit_exl3_lin_nb(c, nb, L.gdn_out, S0 + sc.gdn_o, S0 + sc.block_out);
            } else {
                emit_qsa_proj_sc(c, L, nb);
                constexpr uint32_t QSA_SPLITS = 16u;
                constexpr uint64_t PART_STRIDE = 16ull * 16ull * 260ull * 4ull;
                auto make_q = [&](uint32_t b, uint32_t mode) {
                    uint64_t sp = opt.sparse_idx ? (S0 + sc.idx_sel + b * 2052ull * 4ull) : 0ull;
                    return PcQsa{S0 + sc.qsa_qg + b * 8192ull * 4ull, S0 + sc.qsa_k + b * 512ull * 4ull, S0 + sc.qsa_v + b * 512ull * 4ull,
                                 L.q_norm, L.k_norm, kv_layer_slot(L.sub_idx, slot_ids[b]), S0 + sc.qsa_o + b * 4096ull * 4ull, S0 + sc.qsa_part + b * PART_STRIDE,
                                 S0 + sc.pos_u32 + b * 4ull, QSA_SPLITS, mode, 1e7f, sp, 2052u, 0u, kv_map_slot(slot_ids[b]), S0 + sc.rope_pos + b * 16ull};
                };
                for (uint32_t b = 0; b < nb; ++b) { auto q = make_q(b, 0); vk::Ctx::dispatch(c, pQsa, &q, 18, 1, 1); }
                if (opt.sparse_idx) {
                    for (uint32_t b = 0; b < nb; ++b) {
                        emit_idx_run_slot(c, L, slot_ids[b], S0 + sc.idx_iqk + b * 640ull * 4ull,
                                          S0 + sc.idx_qi + b * 512ull * 4ull, S0 + sc.idx_sel + b * 2052ull * 4ull,
                                          S0 + sc.pos_u32 + b * 4ull, S0 + sc.rope_pos + b * 16ull, 1u);
                    }
                } else {
                    vk::Ctx::barrier(c);
                }
                for (uint32_t b = 0; b < nb; ++b) { auto q = make_q(b, 1); vk::Ctx::dispatch(c, pQsa, &q, 2, QSA_SPLITS, 1); }
                vk::Ctx::barrier(c);
                for (uint32_t b = 0; b < nb; ++b) { auto q = make_q(b, 2); vk::Ctx::dispatch(c, pQsa, &q, 16, 1, 1); }
                vk::Ctx::barrier(c);
                if (nb == 1u) emit_exl3_lin(c, L.o_proj, S0 + sc.qsa_o, S0 + sc.block_out);
                else emit_exl3_lin_nb(c, nb, L.o_proj, S0 + sc.qsa_o, S0 + sc.block_out);
            }

            if (nb == 1u) { emit_hc_inject(c, l); emit_hc_pre(c, L.mlp_hc, true); }
            else { emit_hc_inject_nb(c, nb, l); emit_hc_pre_nb(c, nb, L.mlp_hc, true); }

            const auto& pMoe = moe_pipe(exp_k2[l]);
            const uint64_t xh_g  = S0 + sc.xh_gu;
            const uint64_t xh_u  = S0 + sc.xh_gu + uint64_t(nb) * 8ull * 2048ull * 4ull;
            const uint64_t g_raw = S0 + sc.gu_raw;
            const uint64_t u_raw = S0 + sc.gu_raw + uint64_t(nb) * 8ull * 512ull * 4ull;
            const uint32_t kh = exp_k2[l], kh_dn = exp_k2_dn[l];
            const uint32_t tb_dn = 65536u * kh_dn, tb_gu = 65536u * kh;
            const uint32_t off_d_tr = 5124u, off_g_tr = 5124u + tb_dn + 5124u, off_u_tr = off_g_tr + tb_gu + 5124u;

            PcRouter pr0{S0 + sc.x_in, L.router_w, L.sh_gate_w, S0 + sc.eid, S0 + sc.wt, S0 + sc.slot_addrs, exp_base[l], S0 + sc.router_logits, exp_slot[l], 0, nb};
            vk::Ctx::dispatch(c, pRouter, &pr0, 257, 1, 1);
            if (nb == 1u) { emit_lin_in(c, L.sh_gate, S0 + sc.x_in, S0 + sc.lin_xt); emit_lin_in(c, L.sh_up, S0 + sc.x_in, S0 + sc.lin_xt2); }
            else { emit_lin_in_nb(c, nb, L.sh_gate, S0 + sc.x_in, S0 + sc.lin_xt); emit_lin_in_nb(c, nb, L.sh_up, S0 + sc.x_in, S0 + sc.lin_xt2); }
            vk::Ctx::barrier(c);

            PcRouter pr1 = pr0; pr1.mode = 1; if (nb > 1u) pr1.slot_ptr = 0;
            vk::Ctx::dispatch(c, pRouter, &pr1, 1, nb, 1);
            uint32_t ns_sg = (nb == 1u) ? emit_lin_xmv(c, L.sh_gate, S0 + sc.lin_xt, S0 + sc.lin_yt) : emit_lin_xmv_nb(c, nb, L.sh_gate, S0 + sc.lin_xt, S0 + sc.lin_yt);
            uint32_t ns_su = (nb == 1u) ? emit_lin_xmv(c, L.sh_up, S0 + sc.lin_xt2, S0 + sc.lin_yt2) : emit_lin_xmv_nb(c, nb, L.sh_up, S0 + sc.lin_xt2, S0 + sc.lin_yt2);
            vk::Ctx::barrier(c);
            if (nb > 1u) { PcRouter pr2 = pr0; pr2.mode = 2; vk::Ctx::dispatch(c, pRouter, &pr2, 1, 1, 1); }

            if (nb == 1u) { emit_lin_out(c, L.sh_gate, S0 + sc.lin_yt, S0 + sc.sh_g, ns_sg); emit_lin_out(c, L.sh_up, S0 + sc.lin_yt2, S0 + sc.sh_u, ns_su); }
            else { emit_lin_out_nb(c, nb, L.sh_gate, S0 + sc.lin_yt, S0 + sc.sh_g, ns_sg); emit_lin_out_nb(c, nb, L.sh_up, S0 + sc.lin_yt2, S0 + sc.sh_u, ns_su); }
            PcMoeOps m0{exp_base[l], S0 + sc.eid, S0 + sc.wt, S0 + sc.x_in, xh_g, xh_u, exp_slot[l], 0, kh_dn, kh};
            vk::Ctx::dispatch(c, pMoe, &m0, 128, nb, 1);
            vk::Ctx::barrier(c);

            PcMoeOps sh_act{0, 0, 0, S0 + sc.sh_g, S0 + sc.sh_u, S0 + sc.sh_act, 0, 3, 0, 0};
            vk::Ctx::dispatch(c, pMoe, &sh_act, 4, nb, 1);
            if (nb == 1u) {
                PcXmv xgu{S0 + sc.slot_addrs, xh_g, g_raw, 128, 32, off_g_tr, off_u_tr, 2048, 8 * 2048, 512, 8 * 512};
                vk::Ctx::dispatch(c, xmv_pipe(kh), &xgu, 16, 2, 8);
            } else {
                PcXmvb xgu{S0 + sc.slot_addrs, xh_g, g_raw, 128, 32, off_g_tr, off_u_tr, 2048, nb * 8u * 2048u, 512, nb * 8u * 512u, 0, 0};
                vk::Ctx::dispatch(c, xmvb_pipe(kh, nb), &xgu, 16, 2, 8u * nb);
            }
            vk::Ctx::barrier(c);

            if (nb == 1u) emit_lin_in(c, L.sh_down, S0 + sc.sh_act, S0 + sc.lin_xt);
            else emit_lin_in_nb(c, nb, L.sh_down, S0 + sc.sh_act, S0 + sc.lin_xt);
            PcMoeOps m1{exp_base[l], S0 + sc.eid, S0 + sc.wt, g_raw, u_raw, S0 + sc.xh_d, exp_slot[l], 1, kh_dn, kh};
            vk::Ctx::dispatch(c, pMoe, &m1, 32, nb, 1);
            vk::Ctx::barrier(c);

            uint32_t ns_sd = (nb == 1u) ? emit_lin_xmv(c, L.sh_down, S0 + sc.lin_xt, S0 + sc.lin_yt) : emit_lin_xmv_nb(c, nb, L.sh_down, S0 + sc.lin_xt, S0 + sc.lin_yt);
            if (nb == 1u) {
                PcXmv xd{S0 + sc.slot_addrs, S0 + sc.xh_d, S0 + sc.d_raw, 32, 128, off_d_tr, 0, 512, 0, 2048, 0};
                vk::Ctx::dispatch(c, xmv_pipe(kh_dn), &xd, 64, 1, 8);
            } else {
                PcXmvb xd{S0 + sc.slot_addrs, S0 + sc.xh_d, S0 + sc.d_raw, 32, 128, off_d_tr, 0, 512, 0, 2048, 0, 0, 0};
                vk::Ctx::dispatch(c, xmvb_pipe(kh_dn, nb), &xd, 64, 1, 8u * nb);
            }
            vk::Ctx::barrier(c);

            if (nb == 1u) emit_lin_out(c, L.sh_down, S0 + sc.lin_yt, S0 + sc.sh_out, ns_sd);
            else emit_lin_out_nb(c, nb, L.sh_down, S0 + sc.lin_yt, S0 + sc.sh_out, ns_sd);
            vk::Ctx::barrier(c);
            PcMoeOps m2{exp_base[l], S0 + sc.eid, S0 + sc.wt, S0 + sc.d_raw, S0 + sc.sh_out, S0 + sc.block_out, exp_slot[l], 2, kh_dn, kh};
            vk::Ctx::dispatch(c, pMoe, &m2, 16, nb, 1);
            vk::Ctx::barrier(c);
            if (nb == 1u) emit_hc_inject(c, l);
            else emit_hc_inject_nb(c, nb, l);
        }
        if (need_logits) {
            if (nb == 1u) {
                emit_hc_pre(c, final_hc, false);
                emit_exl3_lin(c, lm_head, S0 + sc.x_in, S0 + sc.logits);
                PcArgmax pa{S0 + sc.logits, S0 + sc.argmax_out, VOCAB, 2};
                vk::Ctx::dispatch(c, pArgmax, &pa, 1, 1, 1);
            } else {
                emit_hc_pre_nb(c, nb, final_hc, false);
                emit_exl3_lin_nb(c, nb, lm_head, S0 + sc.x_in, S0 + sc.logits);
                for (uint32_t b = 0; b < nb; ++b) {
                    PcArgmax pa{S0 + sc.logits + uint64_t(b) * VOCAB * 4ull, S0 + sc.argmax_out + uint64_t(b) * 4096ull, VOCAB, 2};
                    vk::Ctx::dispatch(c, pArgmax, &pa, 1, 1, 1);
                }
            }
        }
    }

    // M6: Simultaneous multi-agent decode step (1 <= nb <= 4 independent slots in one GPU pass).
    void batch_step(const uint32_t* slot_ids, const uint32_t* tokens, uint32_t nb, bool need_logits = true) {
        if (nb < 1 || nb > 4) throw std::runtime_error("batch_step requires 1 <= nb <= 4");
        auto* base = static_cast<uint8_t*>(scratch_buf.map);
        const uint64_t S0 = scratch_buf.addr;
        bool ascending = true;
        uint32_t mask = 0;
        for (uint32_t b = 0; b < nb; ++b) {
            uint32_t s = slot_ids[b];
            if (s >= 4u) throw std::runtime_error("batch_step: bad slot");
            if (b > 0 && s <= slot_ids[b - 1]) ascending = false;
            mask |= (1u << s);
            if (slots[s].pos >= slot_ctx) throw std::runtime_error("batch_step: slot_ctx exceeded");
            emb.decode_embed_4stream(tokens[b], reinterpret_cast<float*>(base + sc.hyper + b * 8192ull * 4ull));
            emb.hist[0] = slots[s].hist[0]; emb.hist[1] = slots[s].hist[1];
            emb.decode_ngram_step(tokens[b], reinterpret_cast<float*>(base + sc.ng_emb + b * 2048ull * 4ull));
            slots[s].hist[0] = emb.hist[0]; slots[s].hist[1] = emb.hist[1];
            uint32_t p = slots[s].pos;
            std::memcpy(base + sc.pos_u32 + b * 4ull, &p, 4);
            uint32_t rp4[4] = {p, p, p, 0u};
            std::memcpy(base + sc.rope_pos + b * 16ull, rp4, 16);
        }
        spill_write_guard_batch(slot_ids, nb);

        if (!has_pooled_layers && !kv_spill.has_spilled() && ascending && mask > 0u && mask < 16u) {
            auto& cached = need_logits ? cb_batch_log[mask] : cb_batch_nolog[mask];
            if (cached == VK_NULL_HANDLE) {
                cached = ctx.cmd();
                vk::Ctx::begin(cached, false);
                record_batch_cb(cached, slot_ids, nb, need_logits);
                vk::Ctx::end(cached);
            }
            auto tw0 = std::chrono::steady_clock::now();
            ctx.submit(cached, fence);
            ctx.wait_spin(fence);
            t_gpu += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
            for (uint32_t b = 0; b < nb; ++b) ++slots[slot_ids[b]].pos;
            return;
        }

        auto tw0 = std::chrono::steady_clock::now();
        vkResetCommandBuffer(cb, 0);
        vk::Ctx::begin(cb, true);
        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            const auto& L = layers[l];
            if (l == 1) {
                for (uint32_t b = 0; b < nb; ++b) {
                    PcPle p0{S0 + sc.ng_emb + b * 2048ull * 4ull, ple_key_proj, ple_val_proj,
                             S0 + sc.ple_k + b * 8192ull * 4ull, S0 + sc.ple_v + b * 2048ull * 4ull, 0, 0, 0, 0};
                    vk::Ctx::dispatch(cb, pPle, &p0, 2560, 1, 1);
                }
                vk::Ctx::barrier(cb);
                for (uint32_t b = 0; b < nb; ++b) {
                    PcPle p1{S0 + sc.ple_k + b * 8192ull * 4ull, S0 + sc.hyper + b * 8192ull * 4ull, S0 + sc.ple_v + b * 2048ull * 4ull,
                             ple_norm_k, ple_norm_q, ple_norm_c,
                             S0 + sc.ple_gv + b * 8192ull * 4ull, S0 + sc.ple_gvn + b * 8192ull * 4ull, 1};
                    vk::Ctx::dispatch(cb, pPle, &p1, 4, 1, 1);
                }
                vk::Ctx::barrier(cb);
                for (uint32_t b = 0; b < nb; ++b) {
                    uint64_t pst = ple_conv_ring[slot_ids[b]].addr;
                    PcPle p2{S0 + sc.hyper + b * 8192ull * 4ull, S0 + sc.ple_gv + b * 8192ull * 4ull, S0 + sc.ple_gvn + b * 8192ull * 4ull,
                             ple_conv_w, pst, pst, 0, 0, 2};
                    vk::Ctx::dispatch(cb, pPle, &p2, 32, 1, 1);
                }
                vk::Ctx::barrier(cb);
            }
            if (nb == 1u) emit_hc_pre(cb, L.attn_hc, true);
            else emit_hc_pre_nb(cb, nb, L.attn_hc, true);

            if (!L.is_qsa) {
                if (nb == 1u) emit_exl3_lin_batch2(cb, L.in_qkv, S0 + sc.x_in, S0 + sc.qkv, L.in_z, S0 + sc.x_in, S0 + sc.gdn_z);
                else emit_exl3_lin_batch2_nb(cb, nb, L.in_qkv, S0 + sc.x_in, S0 + sc.qkv, L.in_z, S0 + sc.x_in, S0 + sc.gdn_z);
                const uint64_t conv_off = uint64_t(L.sub_idx) * (3ull * 8192ull * 4ull);
                const uint64_t s_off    = uint64_t(L.sub_idx) * (32ull * 128ull * 128ull * 4ull);
                for (uint32_t b = 0; b < nb; ++b) {
                    uint64_t cst = gdn_conv_ring[slot_ids[b]].addr + conv_off;
                    PcGdn g0{S0 + sc.qkv + b * 8192ull * 4ull, L.conv_w, cst, cst, 0, 0, 0, 0, 0, 0, 0, 0};
                    vk::Ctx::dispatch(cb, pGdn, &g0, 16, 1, 1);
                }
                vk::Ctx::barrier(cb);
                for (uint32_t b = 0; b < nb; ++b) {
                    uint64_t sst = gdn_S_ring[slot_ids[b]].addr + s_off;
                    PcGdn g1{S0 + sc.qkv + b * 8192ull * 4ull, S0 + sc.gdn_z + b * 4096ull * 4ull, S0 + sc.x_in + b * 2048ull * 4ull,
                             L.in_a, L.in_b, L.a_log, L.dt_bias, L.gdn_norm, sst, sst, S0 + sc.gdn_o + b * 4096ull * 4ull, 1};
                    vk::Ctx::dispatch(cb, pGdn, &g1, 32, 1, 1);
                }
                vk::Ctx::barrier(cb);
                if (nb == 1u) emit_exl3_lin(cb, L.gdn_out, S0 + sc.gdn_o, S0 + sc.block_out);
                else emit_exl3_lin_nb(cb, nb, L.gdn_out, S0 + sc.gdn_o, S0 + sc.block_out);
            } else {
                emit_qsa_proj_sc(cb, L, nb);
                constexpr uint32_t QSA_SPLITS = 16u;
                constexpr uint64_t PART_STRIDE = 16ull * 16ull * 260ull * 4ull;
                auto make_q = [&](uint32_t b, uint32_t mode) {
                    uint64_t sp = opt.sparse_idx ? (S0 + sc.idx_sel + b * 2052ull * 4ull) : 0ull;
                    return PcQsa{S0 + sc.qsa_qg + b * 8192ull * 4ull, S0 + sc.qsa_k + b * 512ull * 4ull, S0 + sc.qsa_v + b * 512ull * 4ull,
                                 L.q_norm, L.k_norm, kv_layer_slot(L.sub_idx, slot_ids[b]), S0 + sc.qsa_o + b * 4096ull * 4ull, S0 + sc.qsa_part + b * PART_STRIDE,
                                 S0 + sc.pos_u32 + b * 4ull, QSA_SPLITS, mode, 1e7f, sp, 2052u, 0u, kv_map_slot(slot_ids[b]), S0 + sc.rope_pos + b * 16ull};
                };
                for (uint32_t b = 0; b < nb; ++b) { auto q = make_q(b, 0); vk::Ctx::dispatch(cb, pQsa, &q, 18, 1, 1); }
                if (opt.sparse_idx) {
                    for (uint32_t b = 0; b < nb; ++b) {
                        emit_idx_run_slot(cb, L, slot_ids[b], S0 + sc.idx_iqk + b * 640ull * 4ull,
                                          S0 + sc.idx_qi + b * 512ull * 4ull, S0 + sc.idx_sel + b * 2052ull * 4ull,
                                          S0 + sc.pos_u32 + b * 4ull, S0 + sc.rope_pos + b * 16ull, 1u);
                    }
                    if (kv_spill.has_spilled()) {
                        emit_host_read_barrier(cb);
                        vk::Ctx::end(cb);
                        ctx.submit(cb, fence);
                        ctx.wait_spin(fence);
                        spill_sel_guard_batch(reinterpret_cast<const uint32_t*>(base + sc.idx_sel), slot_ids, nb);
                        vkResetCommandBuffer(cb, 0);
                        vk::Ctx::begin(cb, true);
                    }
                } else {
                    vk::Ctx::barrier(cb);
                }
                for (uint32_t b = 0; b < nb; ++b) { auto q = make_q(b, 1); vk::Ctx::dispatch(cb, pQsa, &q, 2, QSA_SPLITS, 1); }
                vk::Ctx::barrier(cb);
                for (uint32_t b = 0; b < nb; ++b) { auto q = make_q(b, 2); vk::Ctx::dispatch(cb, pQsa, &q, 16, 1, 1); }
                vk::Ctx::barrier(cb);
                if (nb == 1u) emit_exl3_lin(cb, L.o_proj, S0 + sc.qsa_o, S0 + sc.block_out);
                else emit_exl3_lin_nb(cb, nb, L.o_proj, S0 + sc.qsa_o, S0 + sc.block_out);
            }

            if (nb == 1u) { emit_hc_inject(cb, l); emit_hc_pre(cb, L.mlp_hc, true); }
            else { emit_hc_inject_nb(cb, nb, l); emit_hc_pre_nb(cb, nb, L.mlp_hc, true); }

            const bool res = exp_resident[l];
            const auto& pMoe = moe_pipe(exp_k2[l]);
            const uint64_t xh_g  = S0 + sc.xh_gu;
            const uint64_t xh_u  = S0 + sc.xh_gu + uint64_t(nb) * 8ull * 2048ull * 4ull;
            const uint64_t g_raw = S0 + sc.gu_raw;
            const uint64_t u_raw = S0 + sc.gu_raw + uint64_t(nb) * 8ull * 512ull * 4ull;
            const uint32_t kh = exp_k2[l], kh_dn = exp_k2_dn[l];
            const uint32_t tb_dn = 65536u * kh_dn, tb_gu = 65536u * kh;
            const uint32_t off_d_tr = 5124u, off_g_tr = 5124u + tb_dn + 5124u, off_u_tr = off_g_tr + tb_gu + 5124u;

            PcRouter pr0{S0 + sc.x_in, L.router_w, L.sh_gate_w, S0 + sc.eid, S0 + sc.wt, res ? (S0 + sc.slot_addrs) : 0ull, res ? exp_base[l] : 0ull, S0 + sc.router_logits, res ? exp_slot[l] : 0u, 0, nb};
            vk::Ctx::dispatch(cb, pRouter, &pr0, 257, 1, 1);
            if (nb == 1u) { emit_lin_in(cb, L.sh_gate, S0 + sc.x_in, S0 + sc.lin_xt); emit_lin_in(cb, L.sh_up, S0 + sc.x_in, S0 + sc.lin_xt2); }
            else { emit_lin_in_nb(cb, nb, L.sh_gate, S0 + sc.x_in, S0 + sc.lin_xt); emit_lin_in_nb(cb, nb, L.sh_up, S0 + sc.x_in, S0 + sc.lin_xt2); }
            vk::Ctx::barrier(cb);

            PcRouter pr1 = pr0; pr1.mode = 1; if (nb > 1u) pr1.slot_ptr = 0;
            vk::Ctx::dispatch(cb, pRouter, &pr1, 1, nb, 1);
            uint32_t ns_sg = (nb == 1u) ? emit_lin_xmv(cb, L.sh_gate, S0 + sc.lin_xt, S0 + sc.lin_yt) : emit_lin_xmv_nb(cb, nb, L.sh_gate, S0 + sc.lin_xt, S0 + sc.lin_yt);
            uint32_t ns_su = (nb == 1u) ? emit_lin_xmv(cb, L.sh_up, S0 + sc.lin_xt2, S0 + sc.lin_yt2) : emit_lin_xmv_nb(cb, nb, L.sh_up, S0 + sc.lin_xt2, S0 + sc.lin_yt2);
            if (!res) {
                emit_host_read_barrier(cb);
                vk::Ctx::end(cb);
                ctx.submit(cb, fence);
                ctx.wait_spin(fence);
                uint32_t eids[32];
                std::memcpy(eids, base + sc.eid, nb * 8u * 4ull);
                hybrid_pool.resolve_decode(l, eids, nb, reinterpret_cast<uint64_t*>(base + sc.eid_slots),
                                           (nb == 1u) ? reinterpret_cast<uint64_t*>(base + sc.slot_addrs) : nullptr,
                                           (nb > 1u) ? reinterpret_cast<HybridXmvbEnt*>(base + sc.slot_addrs) : nullptr);
                vkResetCommandBuffer(cb, 0);
                vk::Ctx::begin(cb, true);
            } else {
                vk::Ctx::barrier(cb);
                if (nb > 1u) { PcRouter pr2 = pr0; pr2.mode = 2; vk::Ctx::dispatch(cb, pRouter, &pr2, 1, 1, 1); }
            }

            const uint64_t m_base = res ? exp_base[l] : (S0 + sc.eid_slots);
            const uint32_t m_slot = res ? exp_slot[l] : 0u;
            if (nb == 1u) { emit_lin_out(cb, L.sh_gate, S0 + sc.lin_yt, S0 + sc.sh_g, ns_sg); emit_lin_out(cb, L.sh_up, S0 + sc.lin_yt2, S0 + sc.sh_u, ns_su); }
            else { emit_lin_out_nb(cb, nb, L.sh_gate, S0 + sc.lin_yt, S0 + sc.sh_g, ns_sg); emit_lin_out_nb(cb, nb, L.sh_up, S0 + sc.lin_yt2, S0 + sc.sh_u, ns_su); }
            PcMoeOps m0{m_base, S0 + sc.eid, S0 + sc.wt, S0 + sc.x_in, xh_g, xh_u, m_slot, 0, kh_dn, kh};
            vk::Ctx::dispatch(cb, pMoe, &m0, 128, nb, 1);
            vk::Ctx::barrier(cb);

            PcMoeOps sh_act{0, 0, 0, S0 + sc.sh_g, S0 + sc.sh_u, S0 + sc.sh_act, 0, 3, 0, 0};
            vk::Ctx::dispatch(cb, pMoe, &sh_act, 4, nb, 1);
            if (nb == 1u) {
                PcXmv xgu{S0 + sc.slot_addrs, xh_g, g_raw, 128, 32, off_g_tr, off_u_tr, 2048, 8 * 2048, 512, 8 * 512};
                vk::Ctx::dispatch(cb, xmv_pipe(kh), &xgu, 16, 2, 8);
            } else {
                PcXmvb xgu{S0 + sc.slot_addrs, xh_g, g_raw, 128, 32, off_g_tr, off_u_tr, 2048, nb * 8u * 2048u, 512, nb * 8u * 512u, 0, 0};
                vk::Ctx::dispatch(cb, xmvb_pipe(kh, nb), &xgu, 16, 2, 8u * nb);
            }
            vk::Ctx::barrier(cb);

            if (nb == 1u) emit_lin_in(cb, L.sh_down, S0 + sc.sh_act, S0 + sc.lin_xt);
            else emit_lin_in_nb(cb, nb, L.sh_down, S0 + sc.sh_act, S0 + sc.lin_xt);
            PcMoeOps m1{m_base, S0 + sc.eid, S0 + sc.wt, g_raw, u_raw, S0 + sc.xh_d, m_slot, 1, kh_dn, kh};
            vk::Ctx::dispatch(cb, pMoe, &m1, 32, nb, 1);
            vk::Ctx::barrier(cb);

            uint32_t ns_sd = (nb == 1u) ? emit_lin_xmv(cb, L.sh_down, S0 + sc.lin_xt, S0 + sc.lin_yt) : emit_lin_xmv_nb(cb, nb, L.sh_down, S0 + sc.lin_xt, S0 + sc.lin_yt);
            if (nb == 1u) {
                PcXmv xd{S0 + sc.slot_addrs, S0 + sc.xh_d, S0 + sc.d_raw, 32, 128, off_d_tr, 0, 512, 0, 2048, 0};
                vk::Ctx::dispatch(cb, xmv_pipe(kh_dn), &xd, 64, 1, 8);
            } else {
                PcXmvb xd{S0 + sc.slot_addrs, S0 + sc.xh_d, S0 + sc.d_raw, 32, 128, off_d_tr, 0, 512, 0, 2048, 0, 0, 0};
                vk::Ctx::dispatch(cb, xmvb_pipe(kh_dn, nb), &xd, 64, 1, 8u * nb);
            }
            vk::Ctx::barrier(cb);

            if (nb == 1u) emit_lin_out(cb, L.sh_down, S0 + sc.lin_yt, S0 + sc.sh_out, ns_sd);
            else emit_lin_out_nb(cb, nb, L.sh_down, S0 + sc.lin_yt, S0 + sc.sh_out, ns_sd);
            vk::Ctx::barrier(cb);
            PcMoeOps m2{m_base, S0 + sc.eid, S0 + sc.wt, S0 + sc.d_raw, S0 + sc.sh_out, S0 + sc.block_out, m_slot, 2, kh_dn, kh};
            vk::Ctx::dispatch(cb, pMoe, &m2, 16, nb, 1);
            vk::Ctx::barrier(cb);
            if (nb == 1u) emit_hc_inject(cb, l);
            else emit_hc_inject_nb(cb, nb, l);
        }
        if (need_logits) {
            if (nb == 1u) {
                emit_hc_pre(cb, final_hc, false);
                emit_exl3_lin(cb, lm_head, S0 + sc.x_in, S0 + sc.logits);
                PcArgmax pa{S0 + sc.logits, S0 + sc.argmax_out, VOCAB, 2};
                vk::Ctx::dispatch(cb, pArgmax, &pa, 1, 1, 1);
            } else {
                emit_hc_pre_nb(cb, nb, final_hc, false);
                emit_exl3_lin_nb(cb, nb, lm_head, S0 + sc.x_in, S0 + sc.logits);
                for (uint32_t b = 0; b < nb; ++b) {
                    PcArgmax pa{S0 + sc.logits + uint64_t(b) * VOCAB * 4ull, S0 + sc.argmax_out + uint64_t(b) * 4096ull, VOCAB, 2};
                    vk::Ctx::dispatch(cb, pArgmax, &pa, 1, 1, 1);
                }
            }
        }
        vk::Ctx::end(cb);
        ctx.submit(cb, fence);
        ctx.wait_spin(fence);
        auto tw1 = std::chrono::steady_clock::now();
        t_gpu += std::chrono::duration<double>(tw1 - tw0).count();
        if (has_pooled_layers) hybrid_pool.tick();
        for (uint32_t b = 0; b < nb; ++b) ++slots[slot_ids[b]].pos;
    }

    // M6: Prefill nb tokens into a specific agent slot s (0..3) using fast exl3_xmvl16 chunks.
    uint32_t prefill_slot(uint32_t s, const uint32_t* tokens, uint32_t nb, bool need_logits) {
        if (s >= 4u) throw std::runtime_error("prefill_slot: bad slot");
        if (nb == 0) return 0;
        if (slots[s].pos + nb > slot_ctx) throw std::runtime_error("prefill_slot: slot_ctx exceeded");
        if (nb < 5u) {
            for (uint32_t b = 0; b < nb; ++b) batch_step(&s, &tokens[b], 1u, need_logits && (b + 1u == nb));
            return need_logits ? argmax_at(0) : 0u;
        }
        size_t off = 0;
        while (off < nb) {
            uint32_t csz = uint32_t(std::min<size_t>(pf_max_nb, nb - off));
            bool last = (off + csz == nb);
            if (csz < 5u) {
                for (uint32_t b = 0; b < csz; ++b) batch_step(&s, &tokens[off + b], 1u, need_logits && last && (b + 1u == csz));
                off += csz;
                continue;
            }
            auto* pbase = static_cast<uint8_t*>(pf_buf.map);
            const uint64_t P0 = pf_buf.addr;
            const uint64_t S0 = scratch_buf.addr;
            emb.hist[0] = slots[s].hist[0]; emb.hist[1] = slots[s].hist[1];
            for (uint32_t b = 0; b < csz; ++b) {
                emb.decode_embed_4stream(tokens[off + b], reinterpret_cast<float*>(pbase + pf.hyper + uint64_t(b) * 8192ull * 4ull));
                emb.decode_ngram_step(tokens[off + b], reinterpret_cast<float*>(pbase + pf.ng_emb + uint64_t(b) * 2048ull * 4ull));
            }
            slots[s].hist[0] = emb.hist[0]; slots[s].hist[1] = emb.hist[1];
            auto* rp_dst = reinterpret_cast<uint32_t*>(pbase + pf.rope_pos);
            for (uint32_t b = 0; b < csz; ++b) {
                uint32_t rp = slots[s].pos + b;
                rp_dst[b * 4u + 0u] = rp; rp_dst[b * 4u + 1u] = rp; rp_dst[b * 4u + 2u] = rp; rp_dst[b * 4u + 3u] = 0u;
            }
            std::memcpy(pbase + pf.pos_u32, &slots[s].pos, 4);
            spill_write_guard_slot(s, slots[s].pos, csz);
            auto tw0 = std::chrono::steady_clock::now();
            uint32_t ent_cur = 0;
            vkResetCommandBuffer(cb, 0);
            vk::Ctx::begin(cb, true);
            for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
                const auto& L = layers[l];
                if (l == 1) {
                    PcPle p0{P0 + pf.ng_emb, ple_key_proj, ple_val_proj, P0 + pf.qkv, P0 + pf.ple_v, 0, 0, 0, 0, csz};
                    vk::Ctx::dispatch(cb, pPle, &p0, 2560, (csz + 7u) / 8u, 1);
                    vk::Ctx::barrier(cb);
                    PcPle p1{P0 + pf.qkv, P0 + pf.hyper, P0 + pf.ple_v, ple_norm_k, ple_norm_q, ple_norm_c, P0 + pf.ple_gv, P0 + pf.ple_gvn, 1, csz};
                    vk::Ctx::dispatch(cb, pPle, &p1, 4, csz, 1);
                    vk::Ctx::barrier(cb);
                    PcPle p2{P0 + pf.hyper, P0 + pf.ple_gv, P0 + pf.ple_gvn, ple_conv_w, ple_conv_ring[s].addr, ple_conv_ring[s].addr, 0, 0, 2, csz};
                    vk::Ctx::dispatch(cb, pPle, &p2, 32, 1, 1);
                    vk::Ctx::barrier(cb);
                }
                emit_hc_pre_pf(cb, csz, L.attn_hc, true, P0 + pf.hyper);
                if (!L.is_qsa) {
                    emit_exl3_lin_batch2_pf(cb, csz, L.in_qkv, P0 + pf.x_in, P0 + pf.qkv, L.in_z, P0 + pf.x_in, P0 + pf.gdn_z, pf.dense_ents_dyn, ent_cur);
                    const uint64_t conv_st = gdn_conv_ring[s].addr + uint64_t(L.sub_idx) * (3ull * 8192ull * 4ull);
                    const uint64_t s_st    = gdn_S_ring[s].addr    + uint64_t(L.sub_idx) * (32ull * 128ull * 128ull * 4ull);
                    PcGdn g0{P0 + pf.qkv, L.conv_w, conv_st, conv_st, 0, 0, 0, 0, 0, 0, 0, 2, csz};
                    vk::Ctx::dispatch(cb, pGdn, &g0, 16, 1, 1);
                    vk::Ctx::barrier(cb);
                    PcGdn g1{P0 + pf.qkv, P0 + pf.gdn_z, P0 + pf.x_in, L.in_a, L.in_b, L.a_log, L.dt_bias, L.gdn_norm, s_st, s_st, P0 + pf.gdn_o, 3, csz};
                    vk::Ctx::dispatch(cb, pGdn, &g1, 32, 1, 1);
                    vk::Ctx::barrier(cb);
                    emit_exl3_lin_pf(cb, csz, L.gdn_out, P0 + pf.gdn_o, P0 + pf.block_out, pf.dense_ents_dyn, ent_cur);
                } else {
                    emit_qsa_proj_pf(cb, L, csz, pf.dense_ents_dyn, ent_cur);
                    const uint64_t sel_p = opt.sparse_idx ? (P0 + pf.idx_sel) : 0ull;
                    PcQsa q0{P0 + pf.qkv, P0 + pf.qsa_k, P0 + pf.qsa_v, L.q_norm, L.k_norm, kv_layer_slot(L.sub_idx, s), P0 + pf.gdn_z, 0, P0 + pf.pos_u32, 0, 0, 1e7f, sel_p, 2052u, 0u, kv_map_slot(s), P0 + pf.rope_pos};
                    vk::Ctx::dispatch(cb, pQsa, &q0, 18, csz, 1);
                    if (opt.sparse_idx) {
                        const bool need_spill = kv_spill.has_spilled() && idx_bmp_buf.size > 0;
                        const uint64_t bmp_p = need_spill ? idx_bmp_layer(L.sub_idx) : 0ull;
                        if (need_spill) {
                            const uint32_t slot_bmp_words = ((slot_ctx / 4u) + 31u) / 32u;
                            vkCmdFillBuffer(cb, idx_bmp_buf.buf, uint64_t(L.sub_idx) * uint64_t(idx_bmp_words()) * 4ull, uint64_t(slot_bmp_words) * 4ull, 0);
                            vk::Ctx::barrier(cb);
                        }
                        emit_idx_run_slot(cb, L, s, P0 + pf.idx_iqk, P0 + pf.idx_qi, sel_p, P0 + pf.pos_u32, P0 + pf.rope_pos, csz, bmp_p);
                        if (need_spill) {
                            emit_host_read_barrier(cb);
                            vk::Ctx::end(cb);
                            ctx.submit(cb, fence);
                            ctx.wait_spin(fence);
                            spill_prefill_layer_guard_slot(s, L.sub_idx, slots[s].pos, csz);
                            vkResetCommandBuffer(cb, 0);
                            vk::Ctx::begin(cb, true);
                        }
                    } else vk::Ctx::barrier(cb);
                    PcQsa q1 = q0; q1.mode = 1;
                    vk::Ctx::dispatch(cb, pQsa, &q1, 2, csz, 1);
                    vk::Ctx::barrier(cb);
                    emit_exl3_lin_pf(cb, csz, L.o_proj, P0 + pf.gdn_z, P0 + pf.block_out, pf.dense_ents_dyn, ent_cur);
                }
                emit_hc_inject_pf(cb, csz, P0 + pf.hyper, l);
                emit_hc_pre_pf(cb, csz, L.mlp_hc, true, P0 + pf.hyper);
                if (has_pooled_layers) emit_moe_pf_hybrid(csz, l, L, ent_cur);
                else emit_moe_pf(cb, csz, l, L, pf.dense_ents_dyn, ent_cur);
                emit_hc_inject_pf(cb, csz, P0 + pf.hyper, l);
            }
            if (last && need_logits) {
                VkMemoryBarrier cb2t{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &cb2t, 0, nullptr, 0, nullptr);
                VkBufferCopy cp{pf.hyper + uint64_t(csz - 1u) * 8192ull * 4ull, sc.hyper, 8192ull * 4ull};
                vkCmdCopyBuffer(cb, pf_buf.buf, scratch_buf.buf, 1, &cp);
                VkMemoryBarrier tb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT};
                vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &tb, 0, nullptr, 0, nullptr);
                emit_hc_pre(cb, final_hc, false);
                emit_exl3_lin(cb, lm_head, S0 + sc.x_in, S0 + sc.logits);
                PcArgmax pa{S0 + sc.logits, S0 + sc.argmax_out, VOCAB, 2};
                vk::Ctx::dispatch(cb, pArgmax, &pa, 1, 1, 1);
            }
            vk::Ctx::end(cb);
            ctx.submit(cb, fence);
            ctx.wait_spin(fence);
            t_gpu += std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
            if (has_pooled_layers) hybrid_pool.tick();
            slots[s].pos += csz;
            off += csz;
        }
        return need_logits ? argmax_at(0) : 0u;
    }

    uint32_t argmax_at(uint32_t b) const {
        uint32_t id = 0;
        std::memcpy(&id, static_cast<const uint8_t*>(scratch_buf.map) + sc.argmax_out + uint64_t(b) * 4096ull, 4);
        return id;
    }
    const uint32_t* topk_ptr_at(uint32_t b) const {
        return reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(scratch_buf.map) + sc.argmax_out + uint64_t(b) * 4096ull);
    }
    const float* logits_ptr_at(uint32_t b) const {
        return reinterpret_cast<const float*>(static_cast<const uint8_t*>(scratch_buf.map) + sc.logits + uint64_t(b) * VOCAB * 4ull);
    }
    const float* logits_ptr() const {
        return reinterpret_cast<const float*>(static_cast<const uint8_t*>(scratch_buf.map) + sc.logits);
    }
    const float* hyper_ptr() const {
        return reinterpret_cast<const float*>(static_cast<const uint8_t*>(scratch_buf.map) + sc.hyper);
    }

private:
    const vk::Pipeline& xmv_pipe(uint32_t k2) const {
        switch (k2) {
            case 4:  return pXmvK2;
            case 5:  return pXmvK25;
            case 6:  return pXmvK3;
            case 8:  return pXmvK4;
            case 10: return pXmvK5;
            case 12: return pXmvK6;
            case 14: return pXmvK7;
            default: throw std::runtime_error("unsupported EXL3 K2=" + std::to_string(k2));
        }
    }
    const vk::Pipeline& xmv_ks_pipe(uint32_t k2) const {
        if (k2 == 14) return pXmvK7Ks;
        if (k2 == 12) return pXmvK6Ks;
        if (k2 == 8)  return pXmvK4Ks;
        throw std::runtime_error("unsupported EXL3 KS K2=" + std::to_string(k2));
    }
    static uint32_t nb_idx(uint32_t nb) { return (nb <= 2u) ? 0u : ((nb == 3u) ? 1u : 2u); }
    const vk::Pipeline& xmvb_pipe(uint32_t k2, uint32_t nb = 4) const {
        const uint32_t i = nb_idx(nb);
        switch (k2) {
            case 4:  return pXmvbK2[i];
            case 5:  return pXmvbK25[i];
            case 6:  return pXmvbK3[i];
            case 8:  return pXmvbK4[i];
            case 10: return pXmvbK5[i];
            case 12: return pXmvbK6[i];
            case 14: return pXmvbK7[i];
            default: throw std::runtime_error("unsupported EXL3 batch K2=" + std::to_string(k2));
        }
    }
    const vk::Pipeline& xmvb_ks_pipe(uint32_t k2, uint32_t nb) const {
        const uint32_t i = nb_idx(nb);
        if (k2 == 14) return pXmvbK7Ks[i];
        return (k2 == 8) ? pXmvbK4Ks[i] : pXmvbK6Ks[i];
    }
    static uint32_t ksplit_ns(const LinRef& L) {
        if (L.k2 != 14 && L.k2 != 12 && L.k2 != 8) return 1;
        if (L.in_dim >= 2048 && L.out_dim <= 512)  return 8;
        if (L.in_dim >= 2048 && L.out_dim <= 1024) return 4;
        if (L.in_dim >= 4096 && L.out_dim <= 2048) return 4;
        if (L.in_dim >= 2048 && L.out_dim <= 4096) return 2;
        if (L.in_dim == 512  && L.out_dim == 2048) return 2;
        return 1;
    }
    const vk::Pipeline& moe_pipe(uint32_t /*k2*/) const {
        return pMoeK25;
    }
    const vk::Pipeline& xl_pipe(uint32_t k2) const {
        switch (k2) {
            case 4:  return pXlK2;
            case 5:  return pXlK25;
            case 6:  return pXlK3;
            case 8:  return pXlK4;
            case 10: return pXlK5;
            case 12: return pXlK6;
            case 14: return pXlK7;
            default: throw std::runtime_error("unsupported EXL3 xmvl16 K2=" + std::to_string(k2));
        }
    }
    const vk::Pipeline& xl16_pipe(uint32_t k2) const {
        switch (k2) {
            case 4:  return pXl16K2;
            case 5:  return pXl16K25;
            case 6:  return pXl16K3;
            case 8:  return pXl16K4;
            case 10: return pXl16K5;
            case 12: return pXl16K6;
            case 14: return pXl16K7;
            default: throw std::runtime_error("unsupported EXL3 xmvl16_p16 K2=" + std::to_string(k2));
        }
    }
    const vk::Pipeline& xlw8_pipe(uint32_t k2) const {
        switch (k2) {
            case 4:  return pXlW8K2;
            case 5:  return pXlW8K25;
            case 6:  return pXlW8K3;
            case 8:  return pXlW8K4;
            case 10: return pXlW8K5;
            case 12: return pXlW8K6;
            case 14: return pXlW8K7;
            default: throw std::runtime_error("unsupported EXL3 xmvl16_w8 K2=" + std::to_string(k2));
        }
    }

    void emit_hc_pre(VkCommandBuffer c, const HcRef& hc, bool use_combine) {
        const uint64_t S0 = scratch_buf.addr;
        PcHc h0{S0 + sc.hyper, hc.norm, S0 + sc.x_norm, 0, 0, 0, 1e-6f};
        vk::Ctx::dispatch(c, pHc, &h0, 4, 1, 1);
        vk::Ctx::barrier(c);
        PcHc h1{S0 + sc.x_norm, hc.w_down, hc.w_inj, S0 + sc.hc_z, use_combine ? (S0 + sc.hc_inj) : 0, 1, 1e-6f};
        vk::Ctx::dispatch(c, pHc, &h1, use_combine ? 260 : 256, 1, 1);
        vk::Ctx::barrier(c);
        PcHc h2{S0 + sc.x_norm, hc.w_up, S0 + sc.hc_z, S0 + sc.x_in, 0, 2, 1e-6f};
        vk::Ctx::dispatch(c, pHc, &h2, 512, 1, 1);
        vk::Ctx::barrier(c);
    }

    void emit_hc_inject(VkCommandBuffer c, uint32_t l = NUM_LAYERS) {
        const uint64_t S0 = scratch_buf.addr;
        if (l < NUM_LAYERS && ablit_ptr[l] != 0ull) {
            PcHc h6{S0 + sc.hyper, S0 + sc.block_out, S0 + sc.hc_inj, ablit_ptr[l], ablit_buf.addr, 6, 1e-6f, 1u};
            vk::Ctx::dispatch(c, pHc, &h6, 1, 1, 1);
        } else {
            PcHc h3{S0 + sc.hyper, S0 + sc.block_out, S0 + sc.hc_inj, 0, 0, 3, 1e-6f};
            vk::Ctx::dispatch(c, pHc, &h3, 8, 1, 1);
        }
        vk::Ctx::barrier(c);
    }

    void emit_lin_in(VkCommandBuffer c, const LinRef& L, uint64_t x_addr, uint64_t xt_addr) {
        PcLinIO pi{x_addr, L.suh, xt_addr, 0, 1, 0, 0};
        vk::Ctx::dispatch(c, pLinIn, &pi, L.in_dim / 128, 1, 1);
    }
    uint32_t emit_lin_xmv(VkCommandBuffer c, const LinRef& L, uint64_t xt_addr, uint64_t yt_addr) {
        uint32_t ns = ksplit_ns(L);
        if (ns > 1) {
            uint32_t kt_s = (L.in_dim / 16) / ns;
            PcXmv px{L.slot_entry, xt_addr, yt_addr, kt_s, L.out_dim / 16, 0, 0, kt_s * 16, 0, L.out_dim, 0};
            vk::Ctx::dispatch(c, xmv_ks_pipe(L.k2), &px, L.out_dim / 32, 1, ns);
        } else {
            PcXmv px{L.slot_entry, xt_addr, yt_addr, L.in_dim / 16, L.out_dim / 16, 0, 0, 0, 0, 0, 0};
            vk::Ctx::dispatch(c, xmv_pipe(L.k2), &px, L.out_dim / 32, 1, 1);
        }
        return ns;
    }
    void emit_lin_out(VkCommandBuffer c, const LinRef& L, uint64_t yt_addr, uint64_t y_addr, uint32_t ns) {
        PcLinIO po{yt_addr, L.svh, y_addr, 0, ns, 0, 0};
        vk::Ctx::dispatch(c, pLinOut, &po, L.out_dim / 128, 1, 1);
    }
    void emit_exl3_lin(VkCommandBuffer c, const LinRef& L, uint64_t x_addr, uint64_t y_addr) {
        const uint64_t S0 = scratch_buf.addr;
        emit_lin_in(c, L, x_addr, S0 + sc.lin_xt);
        vk::Ctx::barrier(c);
        uint32_t ns = emit_lin_xmv(c, L, S0 + sc.lin_xt, S0 + sc.lin_yt);
        vk::Ctx::barrier(c);
        emit_lin_out(c, L, S0 + sc.lin_yt, y_addr, ns);
        vk::Ctx::barrier(c);
    }
    void emit_exl3_lin_batch2(VkCommandBuffer c, const LinRef& L0, uint64_t x0, uint64_t y0,
                                                 const LinRef& L1, uint64_t x1, uint64_t y1) {
        const uint64_t S0 = scratch_buf.addr;
        emit_lin_in(c, L0, x0, S0 + sc.lin_xt);
        emit_lin_in(c, L1, x1, S0 + sc.lin_xt2);
        vk::Ctx::barrier(c);
        uint32_t ns0 = emit_lin_xmv(c, L0, S0 + sc.lin_xt,  S0 + sc.lin_yt);
        uint32_t ns1 = emit_lin_xmv(c, L1, S0 + sc.lin_xt2, S0 + sc.lin_yt2);
        vk::Ctx::barrier(c);
        emit_lin_out(c, L0, S0 + sc.lin_yt,  y0, ns0);
        emit_lin_out(c, L1, S0 + sc.lin_yt2, y1, ns1);
        vk::Ctx::barrier(c);
    }
    void emit_exl3_lin_batch3(VkCommandBuffer c, const LinRef& L0, uint64_t x0, uint64_t y0,
                                                 const LinRef& L1, uint64_t x1, uint64_t y1,
                                                 const LinRef& L2, uint64_t x2, uint64_t y2) {
        const uint64_t S0 = scratch_buf.addr;
        emit_lin_in(c, L0, x0, S0 + sc.lin_xt);
        emit_lin_in(c, L1, x1, S0 + sc.lin_xt2);
        emit_lin_in(c, L2, x2, S0 + sc.lin_xt3);
        vk::Ctx::barrier(c);
        uint32_t ns0 = emit_lin_xmv(c, L0, S0 + sc.lin_xt,  S0 + sc.lin_yt);
        uint32_t ns1 = emit_lin_xmv(c, L1, S0 + sc.lin_xt2, S0 + sc.lin_yt2);
        uint32_t ns2 = emit_lin_xmv(c, L2, S0 + sc.lin_xt3, S0 + sc.lin_yt3);
        vk::Ctx::barrier(c);
        emit_lin_out(c, L0, S0 + sc.lin_yt,  y0, ns0);
        emit_lin_out(c, L1, S0 + sc.lin_yt2, y1, ns1);
        emit_lin_out(c, L2, S0 + sc.lin_yt3, y2, ns2);
        vk::Ctx::barrier(c);
    }
    void emit_exl3_lin_batch4(VkCommandBuffer c, const LinRef* Ls[4], uint64_t x, const uint64_t ys[4]) {
        const uint64_t S0 = scratch_buf.addr;
        const uint64_t xts[4] = {S0 + sc.lin_xt, S0 + sc.lin_xt2, S0 + sc.lin_xt3, S0 + sc.lin_xt4};
        const uint64_t yts[4] = {S0 + sc.lin_yt, S0 + sc.lin_yt2, S0 + sc.lin_yt3, S0 + sc.lin_yt4};
        uint32_t ns[4];
        for (int i = 0; i < 4; ++i) emit_lin_in(c, *Ls[i], x, xts[i]);
        vk::Ctx::barrier(c);
        for (int i = 0; i < 4; ++i) ns[i] = emit_lin_xmv(c, *Ls[i], xts[i], yts[i]);
        vk::Ctx::barrier(c);
        for (int i = 0; i < 4; ++i) emit_lin_out(c, *Ls[i], yts[i], ys[i], ns[i]);
        vk::Ctx::barrier(c);
    }

    void emit_hc_pre_nb(VkCommandBuffer c, uint32_t nb, const HcRef& hc, bool use_combine) {
        const uint64_t S0 = scratch_buf.addr;
        PcHc h0{S0 + sc.hyper, hc.norm, S0 + sc.x_norm, 0, 0, 0, 1e-6f, nb};
        vk::Ctx::dispatch(c, pHc, &h0, 4, nb, 1);
        vk::Ctx::barrier(c);
        PcHc h1{S0 + sc.x_norm, hc.w_down, hc.w_inj, S0 + sc.hc_z, use_combine ? (S0 + sc.hc_inj) : 0, 1, 1e-6f, nb};
        vk::Ctx::dispatch(c, pHc, &h1, use_combine ? 260 : 256, 1, 1);
        vk::Ctx::barrier(c);
        PcHc h2{S0 + sc.x_norm, hc.w_up, S0 + sc.hc_z, S0 + sc.x_in, 0, 2, 1e-6f, nb};
        vk::Ctx::dispatch(c, pHc, &h2, 512, 1, 1);
        vk::Ctx::barrier(c);
    }

    void emit_hc_inject_nb(VkCommandBuffer c, uint32_t nb, uint32_t l = NUM_LAYERS) {
        const uint64_t S0 = scratch_buf.addr;
        if (l < NUM_LAYERS && ablit_ptr[l] != 0ull) {
            PcHc h6{S0 + sc.hyper, S0 + sc.block_out, S0 + sc.hc_inj, ablit_ptr[l], ablit_buf.addr, 6, 1e-6f, nb};
            vk::Ctx::dispatch(c, pHc, &h6, 1, nb, 1);
        } else {
            PcHc h3{S0 + sc.hyper, S0 + sc.block_out, S0 + sc.hc_inj, 0, 0, 3, 1e-6f, nb};
            vk::Ctx::dispatch(c, pHc, &h3, 8, nb, 1);
        }
        vk::Ctx::barrier(c);
    }

    void emit_lin_in_nb(VkCommandBuffer c, uint32_t nb, const LinRef& L, uint64_t x_addr, uint64_t xt_addr) {
        PcLinIO pi{x_addr, L.suh, xt_addr, 0, 1, L.in_dim, L.in_dim};
        vk::Ctx::dispatch(c, pLinIn, &pi, L.in_dim / 128, nb, 1);
    }
    uint32_t emit_lin_xmv_nb(VkCommandBuffer c, uint32_t nb, const LinRef& L, uint64_t xt_addr, uint64_t yt_addr) {
        uint32_t ns = ksplit_ns(L);
        if (ns > 1) {
            uint32_t kt_s = (L.in_dim / 16) / ns;
            PcXmvb px{L.ent(nb), xt_addr, yt_addr, kt_s, L.out_dim / 16, 0, 0, L.in_dim, 0, L.out_dim * ns, 0, 0, L.out_dim};
            vk::Ctx::dispatch(c, xmvb_ks_pipe(L.k2, nb), &px, L.out_dim / 32, 1, ns);
        } else {
            PcXmvb px{L.ent(nb), xt_addr, yt_addr, L.in_dim / 16, L.out_dim / 16, 0, 0, L.in_dim, 0, L.out_dim, 0, 0, 0};
            vk::Ctx::dispatch(c, xmvb_pipe(L.k2, nb), &px, L.out_dim / 32, 1, 1);
        }
        return ns;
    }
    void emit_lin_out_nb(VkCommandBuffer c, uint32_t nb, const LinRef& L, uint64_t yt_addr, uint64_t y_addr, uint32_t ns) {
        PcLinIO po{yt_addr, L.svh, y_addr, 0, ns, L.out_dim * ns, L.out_dim};
        vk::Ctx::dispatch(c, pLinOut, &po, L.out_dim / 128, nb, 1);
    }
    void emit_exl3_lin_nb(VkCommandBuffer c, uint32_t nb, const LinRef& L, uint64_t x_addr, uint64_t y_addr) {
        const uint64_t S0 = scratch_buf.addr;
        emit_lin_in_nb(c, nb, L, x_addr, S0 + sc.lin_xt);
        vk::Ctx::barrier(c);
        uint32_t ns = emit_lin_xmv_nb(c, nb, L, S0 + sc.lin_xt, S0 + sc.lin_yt);
        vk::Ctx::barrier(c);
        emit_lin_out_nb(c, nb, L, S0 + sc.lin_yt, y_addr, ns);
        vk::Ctx::barrier(c);
    }
    void emit_exl3_lin_batch2_nb(VkCommandBuffer c, uint32_t nb, const LinRef& L0, uint64_t x0, uint64_t y0,
                                                                 const LinRef& L1, uint64_t x1, uint64_t y1) {
        const uint64_t S0 = scratch_buf.addr;
        emit_lin_in_nb(c, nb, L0, x0, S0 + sc.lin_xt);
        emit_lin_in_nb(c, nb, L1, x1, S0 + sc.lin_xt2);
        vk::Ctx::barrier(c);
        uint32_t ns0 = emit_lin_xmv_nb(c, nb, L0, S0 + sc.lin_xt,  S0 + sc.lin_yt);
        uint32_t ns1 = emit_lin_xmv_nb(c, nb, L1, S0 + sc.lin_xt2, S0 + sc.lin_yt2);
        vk::Ctx::barrier(c);
        emit_lin_out_nb(c, nb, L0, S0 + sc.lin_yt,  y0, ns0);
        emit_lin_out_nb(c, nb, L1, S0 + sc.lin_yt2, y1, ns1);
        vk::Ctx::barrier(c);
    }
    void emit_exl3_lin_batch3_nb(VkCommandBuffer c, uint32_t nb, const LinRef& L0, uint64_t x0, uint64_t y0,
                                                                 const LinRef& L1, uint64_t x1, uint64_t y1,
                                                                 const LinRef& L2, uint64_t x2, uint64_t y2) {
        const uint64_t S0 = scratch_buf.addr;
        emit_lin_in_nb(c, nb, L0, x0, S0 + sc.lin_xt);
        emit_lin_in_nb(c, nb, L1, x1, S0 + sc.lin_xt2);
        emit_lin_in_nb(c, nb, L2, x2, S0 + sc.lin_xt3);
        vk::Ctx::barrier(c);
        uint32_t ns0 = emit_lin_xmv_nb(c, nb, L0, S0 + sc.lin_xt,  S0 + sc.lin_yt);
        uint32_t ns1 = emit_lin_xmv_nb(c, nb, L1, S0 + sc.lin_xt2, S0 + sc.lin_yt2);
        uint32_t ns2 = emit_lin_xmv_nb(c, nb, L2, S0 + sc.lin_xt3, S0 + sc.lin_yt3);
        vk::Ctx::barrier(c);
        emit_lin_out_nb(c, nb, L0, S0 + sc.lin_yt,  y0, ns0);
        emit_lin_out_nb(c, nb, L1, S0 + sc.lin_yt2, y1, ns1);
        emit_lin_out_nb(c, nb, L2, S0 + sc.lin_yt3, y2, ns2);
        vk::Ctx::barrier(c);
    }
    void emit_exl3_lin_batch4_nb(VkCommandBuffer c, uint32_t nb, const LinRef* Ls[4], uint64_t x, const uint64_t ys[4]) {
        const uint64_t S0 = scratch_buf.addr;
        const uint64_t xts[4] = {S0 + sc.lin_xt, S0 + sc.lin_xt2, S0 + sc.lin_xt3, S0 + sc.lin_xt4};
        const uint64_t yts[4] = {S0 + sc.lin_yt, S0 + sc.lin_yt2, S0 + sc.lin_yt3, S0 + sc.lin_yt4};
        uint32_t ns[4];
        for (int i = 0; i < 4; ++i) emit_lin_in_nb(c, nb, *Ls[i], x, xts[i]);
        vk::Ctx::barrier(c);
        for (int i = 0; i < 4; ++i) ns[i] = emit_lin_xmv_nb(c, nb, *Ls[i], xts[i], yts[i]);
        vk::Ctx::barrier(c);
        for (int i = 0; i < 4; ++i) emit_lin_out_nb(c, nb, *Ls[i], yts[i], ys[i], ns[i]);
        vk::Ctx::barrier(c);
    }

    void run_verify_hybrid(uint32_t sidx, uint32_t nb, bool need_logits) {
        const uint64_t S0 = scratch_buf.addr;
        auto* base = static_cast<uint8_t*>(scratch_buf.map);
        auto st_in  = [sidx](const std::array<vk::Buffer, 4>& ring, uint32_t b) { return ring[(sidx + b) & 3u].addr; };
        auto st_out = [sidx](const std::array<vk::Buffer, 4>& ring, uint32_t b) { return ring[(sidx + b + 1u) & 3u].addr; };
        vkResetCommandBuffer(cb, 0);
        vk::Ctx::begin(cb, true);
        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            const auto& L = layers[l];
            if (l == 1) {
                for (uint32_t b = 0; b < nb; ++b) {
                    PcPle p0{S0 + sc.ng_emb + b * 2048ull * 4ull, ple_key_proj, ple_val_proj,
                             S0 + sc.ple_k + b * 8192ull * 4ull, S0 + sc.ple_v + b * 2048ull * 4ull, 0, 0, 0, 0};
                    vk::Ctx::dispatch(cb, pPle, &p0, 2560, 1, 1);
                }
                vk::Ctx::barrier(cb);
                for (uint32_t b = 0; b < nb; ++b) {
                    PcPle p1{S0 + sc.ple_k + b * 8192ull * 4ull, S0 + sc.hyper + b * 8192ull * 4ull, S0 + sc.ple_v + b * 2048ull * 4ull,
                             ple_norm_k, ple_norm_q, ple_norm_c,
                             S0 + sc.ple_gv + b * 8192ull * 4ull, S0 + sc.ple_gvn + b * 8192ull * 4ull, 1};
                    vk::Ctx::dispatch(cb, pPle, &p1, 4, 1, 1);
                }
                vk::Ctx::barrier(cb);
                for (uint32_t b = 0; b < nb; ++b) {
                    PcPle p2{S0 + sc.hyper + b * 8192ull * 4ull, S0 + sc.ple_gv + b * 8192ull * 4ull, S0 + sc.ple_gvn + b * 8192ull * 4ull,
                             ple_conv_w, st_in(ple_conv_ring, b), st_out(ple_conv_ring, b), 0, 0, 2};
                    vk::Ctx::dispatch(cb, pPle, &p2, 32, 1, 1);
                    vk::Ctx::barrier(cb);
                }
            }
            emit_hc_pre_nb(cb, nb, L.attn_hc, true);
            if (!L.is_qsa) {
                emit_exl3_lin_batch2_nb(cb, nb, L.in_qkv, S0 + sc.x_in, S0 + sc.qkv,
                                                L.in_z,   S0 + sc.x_in, S0 + sc.gdn_z);
                const uint64_t conv_off = uint64_t(L.sub_idx) * (3ull * 8192ull * 4ull);
                const uint64_t s_off    = uint64_t(L.sub_idx) * (32ull * 128ull * 128ull * 4ull);
                { PcGdn g0{S0 + sc.qkv, L.conv_w, st_in(gdn_conv_ring, 0) + conv_off,
                           st_out(gdn_conv_ring, 0) + conv_off, 0, 0, 0, 0, 0, 0, 0, 0};
                  vk::Ctx::dispatch(cb, pGdn, &g0, 16, 1, 1); vk::Ctx::barrier(cb); }
                for (uint32_t b = 0; b < nb; ++b) {
                    PcGdn g1{S0 + sc.qkv + b * 8192ull * 4ull, S0 + sc.gdn_z + b * 4096ull * 4ull, S0 + sc.x_in + b * 2048ull * 4ull,
                             L.in_a, L.in_b, L.a_log, L.dt_bias, L.gdn_norm,
                             st_in(gdn_S_ring, b) + s_off, st_out(gdn_S_ring, b) + s_off,
                             S0 + sc.gdn_o + b * 4096ull * 4ull, 1};
                    vk::Ctx::dispatch(cb, pGdn, &g1, 32, 1, 1);
                    if (b + 1 < nb) {
                        PcGdn g0n{S0 + sc.qkv + (b + 1) * 8192ull * 4ull, L.conv_w,
                                  st_in(gdn_conv_ring, b + 1) + conv_off,
                                  st_out(gdn_conv_ring, b + 1) + conv_off, 0, 0, 0, 0, 0, 0, 0, 0};
                        vk::Ctx::dispatch(cb, pGdn, &g0n, 16, 1, 1);
                    }
                    vk::Ctx::barrier(cb);
                }
                emit_exl3_lin_nb(cb, nb, L.gdn_out, S0 + sc.gdn_o, S0 + sc.block_out);
            } else {
                emit_qsa_proj_sc(cb, L, nb);
                const uint64_t kv_layer = qsa_kv_buf.addr + uint64_t(L.sub_idx) * uint64_t(res_ctx) * kv_pos_bytes();
                constexpr uint32_t QSA_SPLITS = 16u;
                constexpr uint64_t PART_STRIDE = 16ull * 16ull * 260ull * 4ull;
                auto make_q = [&](uint32_t b, uint32_t mode) {
                    uint64_t sp = opt.sparse_idx ? (S0 + sc.idx_sel + b * 2052ull * 4ull) : 0ull;
                    return PcQsa{S0 + sc.qsa_qg + b * 8192ull * 4ull, S0 + sc.qsa_k + b * 512ull * 4ull, S0 + sc.qsa_v + b * 512ull * 4ull,
                                 L.q_norm, L.k_norm, kv_layer, S0 + sc.qsa_o + b * 4096ull * 4ull, S0 + sc.qsa_part + b * PART_STRIDE,
                                 S0 + sc.pos_u32 + b * 4ull, QSA_SPLITS, mode, 1e7f, sp, 2052u, 0u, kv_spill.active ? kv_map_buf.addr : 0ull, S0 + sc.rope_pos + b * 16ull};
                };
                for (uint32_t b = 0; b < nb; ++b) { auto q = make_q(b, 0); vk::Ctx::dispatch(cb, pQsa, &q, 18, 1, 1); }
                if (opt.sparse_idx) emit_idx_run(cb, L, S0 + sc.idx_iqk, S0 + sc.idx_qi, S0 + sc.idx_sel, S0 + sc.pos_u32, S0 + sc.rope_pos, nb);
                else vk::Ctx::barrier(cb);
                for (uint32_t b = 0; b < nb; ++b) { auto q = make_q(b, 1); vk::Ctx::dispatch(cb, pQsa, &q, 2, QSA_SPLITS, 1); }
                vk::Ctx::barrier(cb);
                for (uint32_t b = 0; b < nb; ++b) { auto q = make_q(b, 2); vk::Ctx::dispatch(cb, pQsa, &q, 16, 1, 1); }
                vk::Ctx::barrier(cb);
                emit_exl3_lin_nb(cb, nb, L.o_proj, S0 + sc.qsa_o, S0 + sc.block_out);
            }
            emit_hc_inject_nb(cb, nb, l);
            emit_hc_pre_nb(cb, nb, L.mlp_hc, true);

            const bool res = exp_resident[l];
            const auto& pMoe = moe_pipe(exp_k2[l]);
            const uint64_t xh_g  = S0 + sc.xh_gu;
            const uint64_t xh_u  = S0 + sc.xh_gu + uint64_t(nb) * 8ull * 2048ull * 4ull;
            const uint64_t g_raw = S0 + sc.gu_raw;
            const uint64_t u_raw = S0 + sc.gu_raw + uint64_t(nb) * 8ull * 512ull * 4ull;
            const uint32_t kh = exp_k2[l], kh_dn = exp_k2_dn[l];
            const uint32_t tb_dn = 65536u * kh_dn, tb_gu = 65536u * kh;
            const uint32_t off_d_tr = 5124u, off_g_tr = 5124u + tb_dn + 5124u, off_u_tr = off_g_tr + tb_gu + 5124u;

            PcRouter pr0{S0 + sc.x_in, L.router_w, L.sh_gate_w, S0 + sc.eid, S0 + sc.wt, S0 + sc.slot_addrs, res ? exp_base[l] : 0ull, S0 + sc.router_logits, res ? exp_slot[l] : 0u, 0, nb};
            vk::Ctx::dispatch(cb, pRouter, &pr0, 257, 1, 1);
            emit_lin_in_nb(cb, nb, L.sh_gate, S0 + sc.x_in, S0 + sc.lin_xt);
            emit_lin_in_nb(cb, nb, L.sh_up,   S0 + sc.x_in, S0 + sc.lin_xt2);
            vk::Ctx::barrier(cb);

            PcRouter pr1 = pr0; pr1.mode = 1; pr1.slot_ptr = 0;
            vk::Ctx::dispatch(cb, pRouter, &pr1, 1, nb, 1);
            uint32_t ns_sg = emit_lin_xmv_nb(cb, nb, L.sh_gate, S0 + sc.lin_xt,  S0 + sc.lin_yt);
            uint32_t ns_su = emit_lin_xmv_nb(cb, nb, L.sh_up,   S0 + sc.lin_xt2, S0 + sc.lin_yt2);
            if (!res) {
                emit_host_read_barrier(cb);
                vk::Ctx::end(cb);
                ctx.submit(cb, fence);
                ctx.wait_spin(fence);
                uint32_t eids[32];
                std::memcpy(eids, base + sc.eid, nb * 8u * 4ull);
                hybrid_pool.resolve_decode(l, eids, nb, reinterpret_cast<uint64_t*>(base + sc.eid_slots),
                                           nullptr, reinterpret_cast<HybridXmvbEnt*>(base + sc.slot_addrs));
                vkResetCommandBuffer(cb, 0);
                vk::Ctx::begin(cb, true);
            } else {
                vk::Ctx::barrier(cb);
                PcRouter pr2 = pr0; pr2.mode = 2;
                vk::Ctx::dispatch(cb, pRouter, &pr2, 1, 1, 1);
            }

            const uint64_t m_base = res ? exp_base[l] : (S0 + sc.eid_slots);
            const uint32_t m_slot = res ? exp_slot[l] : 0u;
            emit_lin_out_nb(cb, nb, L.sh_gate, S0 + sc.lin_yt,  S0 + sc.sh_g, ns_sg);
            emit_lin_out_nb(cb, nb, L.sh_up,   S0 + sc.lin_yt2, S0 + sc.sh_u, ns_su);
            PcMoeOps m0{m_base, S0 + sc.eid, S0 + sc.wt, S0 + sc.x_in, xh_g, xh_u, m_slot, 0, kh_dn, kh};
            vk::Ctx::dispatch(cb, pMoe, &m0, 128, nb, 1);
            vk::Ctx::barrier(cb);

            PcMoeOps sh_act{0, 0, 0, S0 + sc.sh_g, S0 + sc.sh_u, S0 + sc.sh_act, 0, 3, 0, 0};
            vk::Ctx::dispatch(cb, pMoe, &sh_act, 4, nb, 1);
            PcXmvb xgu{S0 + sc.slot_addrs, xh_g, g_raw, 128, 32, off_g_tr, off_u_tr, 2048, nb * 8u * 2048u, 512, nb * 8u * 512u, 0, 0};
            vk::Ctx::dispatch(cb, xmvb_pipe(kh, nb), &xgu, 16, 2, 8u * nb);
            vk::Ctx::barrier(cb);

            emit_lin_in_nb(cb, nb, L.sh_down, S0 + sc.sh_act, S0 + sc.lin_xt);
            PcMoeOps m1{m_base, S0 + sc.eid, S0 + sc.wt, g_raw, u_raw, S0 + sc.xh_d, m_slot, 1, kh_dn, kh};
            vk::Ctx::dispatch(cb, pMoe, &m1, 32, nb, 1);
            vk::Ctx::barrier(cb);

            uint32_t ns_sd = emit_lin_xmv_nb(cb, nb, L.sh_down, S0 + sc.lin_xt, S0 + sc.lin_yt);
            PcXmvb xd{S0 + sc.slot_addrs, S0 + sc.xh_d, S0 + sc.d_raw, 32, 128, off_d_tr, 0, 512, 0, 2048, 0, 0, 0};
            vk::Ctx::dispatch(cb, xmvb_pipe(kh_dn, nb), &xd, 64, 1, 8u * nb);
            vk::Ctx::barrier(cb);

            emit_lin_out_nb(cb, nb, L.sh_down, S0 + sc.lin_yt, S0 + sc.sh_out, ns_sd);
            vk::Ctx::barrier(cb);
            PcMoeOps m2{m_base, S0 + sc.eid, S0 + sc.wt, S0 + sc.d_raw, S0 + sc.sh_out, S0 + sc.block_out, m_slot, 2, kh_dn, kh};
            vk::Ctx::dispatch(cb, pMoe, &m2, 16, nb, 1);
            vk::Ctx::barrier(cb);
            emit_hc_inject_nb(cb, nb, l);
        }
        if (need_logits) {
            emit_hc_pre_nb(cb, nb, final_hc, false);
            emit_exl3_lin_nb(cb, nb, lm_head, S0 + sc.x_in, S0 + sc.logits);
            for (uint32_t b = 0; b < nb; ++b) {
                PcArgmax pa{S0 + sc.logits + uint64_t(b) * VOCAB * 4ull, S0 + sc.argmax_out + uint64_t(b) * 4096ull, VOCAB, 2};
                vk::Ctx::dispatch(cb, pArgmax, &pa, 1, 1, 1);
            }
        }
        vk::Ctx::end(cb);
        ctx.submit(cb, fence);
        ctx.wait_spin(fence);
    }

    void record_verify_cb(VkCommandBuffer c, uint32_t sidx, uint32_t nb, bool need_logits) {
        const uint64_t S0 = scratch_buf.addr;
        auto st_in  = [sidx](const std::array<vk::Buffer, 4>& ring, uint32_t b) { return ring[(sidx + b) & 3u].addr; };
        auto st_out = [sidx](const std::array<vk::Buffer, 4>& ring, uint32_t b) { return ring[(sidx + b + 1u) & 3u].addr; };

        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            const auto& L = layers[l];
            if (l == 1) {
                for (uint32_t b = 0; b < nb; ++b) {
                    PcPle p0{S0 + sc.ng_emb + b * 2048ull * 4ull, ple_key_proj, ple_val_proj,
                             S0 + sc.ple_k + b * 8192ull * 4ull, S0 + sc.ple_v + b * 2048ull * 4ull, 0, 0, 0, 0};
                    vk::Ctx::dispatch(c, pPle, &p0, 2560, 1, 1);
                }
                vk::Ctx::barrier(c);
                for (uint32_t b = 0; b < nb; ++b) {
                    PcPle p1{S0 + sc.ple_k + b * 8192ull * 4ull, S0 + sc.hyper + b * 8192ull * 4ull, S0 + sc.ple_v + b * 2048ull * 4ull,
                             ple_norm_k, ple_norm_q, ple_norm_c,
                             S0 + sc.ple_gv + b * 8192ull * 4ull, S0 + sc.ple_gvn + b * 8192ull * 4ull, 1};
                    vk::Ctx::dispatch(c, pPle, &p1, 4, 1, 1);
                }
                vk::Ctx::barrier(c);
                for (uint32_t b = 0; b < nb; ++b) {
                    PcPle p2{S0 + sc.hyper + b * 8192ull * 4ull, S0 + sc.ple_gv + b * 8192ull * 4ull, S0 + sc.ple_gvn + b * 8192ull * 4ull,
                             ple_conv_w, st_in(ple_conv_ring, b), st_out(ple_conv_ring, b), 0, 0, 2};
                    vk::Ctx::dispatch(c, pPle, &p2, 32, 1, 1);
                    vk::Ctx::barrier(c);
                }
            }

            emit_hc_pre_nb(c, nb, L.attn_hc, true);

            if (!L.is_qsa) {
                emit_exl3_lin_batch2_nb(c, nb, L.in_qkv, S0 + sc.x_in, S0 + sc.qkv,
                                               L.in_z,   S0 + sc.x_in, S0 + sc.gdn_z);
                const uint64_t conv_off = uint64_t(L.sub_idx) * (3ull * 8192ull * 4ull);
                const uint64_t s_off    = uint64_t(L.sub_idx) * (32ull * 128ull * 128ull * 4ull);
                { PcGdn g0{S0 + sc.qkv, L.conv_w, st_in(gdn_conv_ring, 0) + conv_off,
                           st_out(gdn_conv_ring, 0) + conv_off, 0, 0, 0, 0, 0, 0, 0, 0};
                  vk::Ctx::dispatch(c, pGdn, &g0, 16, 1, 1); vk::Ctx::barrier(c); }
                for (uint32_t b = 0; b < nb; ++b) {
                    PcGdn g1{S0 + sc.qkv + b * 8192ull * 4ull, S0 + sc.gdn_z + b * 4096ull * 4ull, S0 + sc.x_in + b * 2048ull * 4ull,
                             L.in_a, L.in_b, L.a_log, L.dt_bias, L.gdn_norm,
                             st_in(gdn_S_ring, b) + s_off, st_out(gdn_S_ring, b) + s_off,
                             S0 + sc.gdn_o + b * 4096ull * 4ull, 1};
                    vk::Ctx::dispatch(c, pGdn, &g1, 32, 1, 1);
                    if (b + 1 < nb) {
                        PcGdn g0n{S0 + sc.qkv + (b + 1) * 8192ull * 4ull, L.conv_w,
                                  st_in(gdn_conv_ring, b + 1) + conv_off,
                                  st_out(gdn_conv_ring, b + 1) + conv_off, 0, 0, 0, 0, 0, 0, 0, 0};
                        vk::Ctx::dispatch(c, pGdn, &g0n, 16, 1, 1);
                    }
                    vk::Ctx::barrier(c);
                }
                emit_exl3_lin_nb(c, nb, L.gdn_out, S0 + sc.gdn_o, S0 + sc.block_out);
            } else {
                emit_qsa_proj_sc(c, L, nb);
                const uint64_t kv_layer = qsa_kv_buf.addr + uint64_t(L.sub_idx) * uint64_t(res_ctx) * kv_pos_bytes();
                constexpr uint32_t QSA_SPLITS = 16u;
                constexpr uint64_t PART_STRIDE = 16ull * 16ull * 260ull * 4ull;
                auto make_q = [&](uint32_t b, uint32_t mode) {
                    uint64_t sp = opt.sparse_idx ? (S0 + sc.idx_sel + b * 2052ull * 4ull) : 0ull;
                    return PcQsa{S0 + sc.qsa_qg + b * 8192ull * 4ull, S0 + sc.qsa_k + b * 512ull * 4ull, S0 + sc.qsa_v + b * 512ull * 4ull,
                                 L.q_norm, L.k_norm, kv_layer, S0 + sc.qsa_o + b * 4096ull * 4ull, S0 + sc.qsa_part + b * PART_STRIDE,
                                 S0 + sc.pos_u32 + b * 4ull, QSA_SPLITS, mode, 1e7f, sp, 2052u, 0u, kv_spill.active ? kv_map_buf.addr : 0ull, S0 + sc.rope_pos + b * 16ull};
                };
                for (uint32_t b = 0; b < nb; ++b) { auto q = make_q(b, 0); vk::Ctx::dispatch(c, pQsa, &q, 18, 1, 1); }
                if (opt.sparse_idx) emit_idx_run(c, L, S0 + sc.idx_iqk, S0 + sc.idx_qi, S0 + sc.idx_sel, S0 + sc.pos_u32, S0 + sc.rope_pos, nb);
                else vk::Ctx::barrier(c);
                for (uint32_t b = 0; b < nb; ++b) { auto q = make_q(b, 1); vk::Ctx::dispatch(c, pQsa, &q, 2, QSA_SPLITS, 1); }
                vk::Ctx::barrier(c);
                for (uint32_t b = 0; b < nb; ++b) { auto q = make_q(b, 2); vk::Ctx::dispatch(c, pQsa, &q, 16, 1, 1); }
                vk::Ctx::barrier(c);
                emit_exl3_lin_nb(c, nb, L.o_proj, S0 + sc.qsa_o, S0 + sc.block_out);
            }

            emit_hc_inject_nb(c, nb, l);
            emit_hc_pre_nb(c, nb, L.mlp_hc, true);

            const auto& pMoe = moe_pipe(exp_k2[l]);
            const uint64_t xh_g  = S0 + sc.xh_gu;
            const uint64_t xh_u  = S0 + sc.xh_gu + uint64_t(nb) * 8ull * 2048ull * 4ull;
            const uint64_t g_raw = S0 + sc.gu_raw;
            const uint64_t u_raw = S0 + sc.gu_raw + uint64_t(nb) * 8ull * 512ull * 4ull;
            const uint32_t kh = exp_k2[l], kh_dn = exp_k2_dn[l];
            const uint32_t tb_dn = 65536u * kh_dn, tb_gu = 65536u * kh;
            const uint32_t off_d_tr = 5124u;
            const uint32_t off_g_tr = 5124u + tb_dn + 5124u;
            const uint32_t off_u_tr = off_g_tr + tb_gu + 5124u;

            PcRouter pr0{S0 + sc.x_in, L.router_w, L.sh_gate_w, S0 + sc.eid, S0 + sc.wt, S0 + sc.slot_addrs, exp_base[l], S0 + sc.router_logits, exp_slot[l], 0, nb};
            vk::Ctx::dispatch(c, pRouter, &pr0, 257, 1, 1);
            emit_lin_in_nb(c, nb, L.sh_gate, S0 + sc.x_in, S0 + sc.lin_xt);
            emit_lin_in_nb(c, nb, L.sh_up,   S0 + sc.x_in, S0 + sc.lin_xt2);
            vk::Ctx::barrier(c);

            PcRouter pr1 = pr0; pr1.mode = 1; pr1.slot_ptr = 0;
            vk::Ctx::dispatch(c, pRouter, &pr1, 1, nb, 1);
            uint32_t ns_sg = emit_lin_xmv_nb(c, nb, L.sh_gate, S0 + sc.lin_xt,  S0 + sc.lin_yt);
            uint32_t ns_su = emit_lin_xmv_nb(c, nb, L.sh_up,   S0 + sc.lin_xt2, S0 + sc.lin_yt2);
            vk::Ctx::barrier(c);

            PcRouter pr2 = pr0; pr2.mode = 2;
            vk::Ctx::dispatch(c, pRouter, &pr2, 1, 1, 1);
            emit_lin_out_nb(c, nb, L.sh_gate, S0 + sc.lin_yt,  S0 + sc.sh_g, ns_sg);
            emit_lin_out_nb(c, nb, L.sh_up,   S0 + sc.lin_yt2, S0 + sc.sh_u, ns_su);
            PcMoeOps m0{exp_base[l], S0 + sc.eid, S0 + sc.wt, S0 + sc.x_in, xh_g, xh_u, exp_slot[l], 0, kh_dn, kh};
            vk::Ctx::dispatch(c, pMoe, &m0, 128, nb, 1);
            vk::Ctx::barrier(c);

            PcMoeOps sh_act{0, 0, 0, S0 + sc.sh_g, S0 + sc.sh_u, S0 + sc.sh_act, 0, 3, 0, 0};
            vk::Ctx::dispatch(c, pMoe, &sh_act, 4, nb, 1);
            PcXmvb xgu{S0 + sc.slot_addrs, xh_g, g_raw, 128, 32, off_g_tr, off_u_tr, 2048, nb * 8u * 2048u, 512, nb * 8u * 512u, 0, 0};
            vk::Ctx::dispatch(c, xmvb_pipe(kh, nb), &xgu, 16, 2, 8u * nb);
            vk::Ctx::barrier(c);

            emit_lin_in_nb(c, nb, L.sh_down, S0 + sc.sh_act, S0 + sc.lin_xt);
            PcMoeOps m1{exp_base[l], S0 + sc.eid, S0 + sc.wt, g_raw, u_raw, S0 + sc.xh_d, exp_slot[l], 1, kh_dn, kh};
            vk::Ctx::dispatch(c, pMoe, &m1, 32, nb, 1);
            vk::Ctx::barrier(c);

            uint32_t ns_sd = emit_lin_xmv_nb(c, nb, L.sh_down, S0 + sc.lin_xt, S0 + sc.lin_yt);
            PcXmvb xd{S0 + sc.slot_addrs, S0 + sc.xh_d, S0 + sc.d_raw, 32, 128, off_d_tr, 0, 512, 0, 2048, 0, 0, 0};
            vk::Ctx::dispatch(c, xmvb_pipe(kh_dn, nb), &xd, 64, 1, 8u * nb);
            vk::Ctx::barrier(c);

            emit_lin_out_nb(c, nb, L.sh_down, S0 + sc.lin_yt, S0 + sc.sh_out, ns_sd);
            vk::Ctx::barrier(c);
            PcMoeOps m2{exp_base[l], S0 + sc.eid, S0 + sc.wt, S0 + sc.d_raw, S0 + sc.sh_out, S0 + sc.block_out, exp_slot[l], 2, kh_dn, kh};
            vk::Ctx::dispatch(c, pMoe, &m2, 16, nb, 1);
            vk::Ctx::barrier(c);

            emit_hc_inject_nb(c, nb, l);
        }

        if (need_logits) {
            emit_hc_pre_nb(c, nb, final_hc, false);
            emit_exl3_lin_nb(c, nb, lm_head, S0 + sc.x_in, S0 + sc.logits);
            for (uint32_t b = 0; b < nb; ++b) {
                PcArgmax pa{S0 + sc.logits + uint64_t(b) * VOCAB * 4ull, S0 + sc.argmax_out + uint64_t(b) * 4096ull, VOCAB, 2};
                vk::Ctx::dispatch(c, pArgmax, &pa, 1, 1, 1);
            }
        }
    }

    void emit_hc_pre_pf(VkCommandBuffer c, uint32_t nb, const HcRef& hc, bool use_combine, uint64_t hyper_addr) {
        const uint64_t P0 = pf_buf.addr;
        PcHc h0{hyper_addr, hc.norm, P0 + pf.x_norm, 0, 0, 0, 1e-6f, nb};
        vk::Ctx::dispatch(c, pHc, &h0, 4, nb, 1);
        vk::Ctx::barrier(c);
        if (nb >= 16u) {
            const uint32_t gy = (nb + 63u) / 64u;
            PcHc h1{P0 + pf.x_norm, hc.w_down, hc.w_inj, P0 + pf.hc_z, use_combine ? (P0 + pf.hc_inj) : 0, 0, 1e-6f, nb};
            vk::Ctx::dispatch(c, pHcGemm, &h1, use_combine ? 9 : 8, gy, 1);
            vk::Ctx::barrier(c);
            PcHc h2{P0 + pf.x_norm, hc.w_up, P0 + pf.hc_z, P0 + pf.x_in, 0, 1, 1e-6f, nb};
            vk::Ctx::dispatch(c, pHcGemm, &h2, 64, gy, 1);
            vk::Ctx::barrier(c);
        } else {
            const uint32_t gy = (nb + 15u) / 16u;
            PcHc h1{P0 + pf.x_norm, hc.w_down, hc.w_inj, P0 + pf.hc_z, use_combine ? (P0 + pf.hc_inj) : 0, 1, 1e-6f, nb};
            vk::Ctx::dispatch(c, pHc, &h1, use_combine ? 260 : 256, gy, 1);
            vk::Ctx::barrier(c);
            PcHc h2{P0 + pf.x_norm, hc.w_up, P0 + pf.hc_z, P0 + pf.x_in, 0, 2, 1e-6f, nb};
            vk::Ctx::dispatch(c, pHc, &h2, 512, gy, 1);
            vk::Ctx::barrier(c);
        }
    }
    void emit_hc_inject_pf(VkCommandBuffer c, uint32_t nb, uint64_t hyper_addr, uint32_t l = NUM_LAYERS) {
        const uint64_t P0 = pf_buf.addr;
        if (l < NUM_LAYERS && ablit_ptr[l] != 0ull) {
            PcHc h6{hyper_addr, P0 + pf.block_out, P0 + pf.hc_inj, ablit_ptr[l], ablit_buf.addr, 6, 1e-6f, nb};
            vk::Ctx::dispatch(c, pHc, &h6, 1, nb, 1);
        } else {
            PcHc h3{hyper_addr, P0 + pf.block_out, P0 + pf.hc_inj, 0, 0, 3, 1e-6f, nb};
            vk::Ctx::dispatch(c, pHc, &h3, 8, nb, 1);
        }
        vk::Ctx::barrier(c);
    }
    void emit_lin_in_pf(VkCommandBuffer c, uint32_t nb, const LinRef& L, uint64_t x_addr, uint64_t xt_addr) {
        PcLinIO pi{x_addr, L.suh, xt_addr, 0, 1, L.in_dim, L.in_dim};
        vk::Ctx::dispatch(c, pLinIn, &pi, L.in_dim / 128, nb, 1);
    }
    void emit_lin_xl_pf(VkCommandBuffer c, uint32_t nb, const LinRef& L, uint64_t xt_addr, uint64_t yt_addr, uint64_t ents_off, uint32_t& ent_cur) {
        const uint32_t pt = (nb <= 16u) ? 16u : ((nb <= 64u) ? 64u : 128u);
        const uint32_t ne = (nb + pt - 1u) / pt;
        auto* dst = reinterpret_cast<XlEnt*>(static_cast<uint8_t*>(pf_buf.map) + ents_off) + ent_cur;
        for (uint32_t e = 0; e < ne; ++e) {
            dst[e] = XlEnt{L.trellis, std::min<uint32_t>(pt, nb - e * pt), e * pt};
        }
        const uint64_t ent_addr = pf_buf.addr + ents_off + uint64_t(ent_cur) * sizeof(XlEnt);
        ent_cur += ne;
        PcXl px{ent_addr, xt_addr, yt_addr, pf_buf.addr + pf.dense_plist,
                L.in_dim / 16u, L.out_dim / 16u, 0u, 0u, 0u, 0u, L.in_dim * 4u, L.out_dim * 4u};
        const auto& pipe = (pt == 16u) ? xl16_pipe(L.k2) : ((pt == 64u) ? xl_pipe(L.k2) : xlw8_pipe(L.k2));
        vk::Ctx::dispatch(c, pipe, &px, L.out_dim / 128u, 1u, ne);
    }
    void emit_lin_out_pf(VkCommandBuffer c, uint32_t nb, const LinRef& L, uint64_t yt_addr, uint64_t y_addr) {
        PcLinIO po{yt_addr, L.svh, y_addr, 0, 1, L.out_dim, L.out_dim};
        vk::Ctx::dispatch(c, pLinOut, &po, L.out_dim / 128, nb, 1);
    }
    void emit_exl3_lin_pf(VkCommandBuffer c, uint32_t nb, const LinRef& L, uint64_t x_addr, uint64_t y_addr, uint64_t ents_off, uint32_t& ent_cur) {
        const uint64_t P0 = pf_buf.addr;
        emit_lin_in_pf(c, nb, L, x_addr, P0 + pf.lin_xt);
        vk::Ctx::barrier(c);
        emit_lin_xl_pf(c, nb, L, P0 + pf.lin_xt, P0 + pf.lin_yt, ents_off, ent_cur);
        vk::Ctx::barrier(c);
        emit_lin_out_pf(c, nb, L, P0 + pf.lin_yt, y_addr);
        vk::Ctx::barrier(c);
    }
    void emit_exl3_lin_batch2_pf(VkCommandBuffer c, uint32_t nb, const LinRef& L0, uint64_t x0, uint64_t y0,
                                                                 const LinRef& L1, uint64_t x1, uint64_t y1,
                                                                 uint64_t ents_off, uint32_t& ent_cur) {
        const uint64_t P0 = pf_buf.addr;
        emit_lin_in_pf(c, nb, L0, x0, P0 + pf.lin_xt);
        emit_lin_in_pf(c, nb, L1, x1, P0 + pf.lin_xt2);
        vk::Ctx::barrier(c);
        emit_lin_xl_pf(c, nb, L0, P0 + pf.lin_xt,  P0 + pf.lin_yt,  ents_off, ent_cur);
        emit_lin_xl_pf(c, nb, L1, P0 + pf.lin_xt2, P0 + pf.lin_yt2, ents_off, ent_cur);
        vk::Ctx::barrier(c);
        emit_lin_out_pf(c, nb, L0, P0 + pf.lin_yt,  y0);
        emit_lin_out_pf(c, nb, L1, P0 + pf.lin_yt2, y1);
        vk::Ctx::barrier(c);
    }
    void emit_exl3_lin_batch3_pf(VkCommandBuffer c, uint32_t nb, const LinRef& L0, uint64_t x0, uint64_t y0,
                                                                 const LinRef& L1, uint64_t x1, uint64_t y1,
                                                                 const LinRef& L2, uint64_t x2, uint64_t y2,
                                                                 uint64_t ents_off, uint32_t& ent_cur) {
        const uint64_t P0 = pf_buf.addr;
        emit_lin_in_pf(c, nb, L0, x0, P0 + pf.lin_xt);
        emit_lin_in_pf(c, nb, L1, x1, P0 + pf.lin_xt2);
        emit_lin_in_pf(c, nb, L2, x2, P0 + pf.lin_xt3);
        vk::Ctx::barrier(c);
        emit_lin_xl_pf(c, nb, L0, P0 + pf.lin_xt,  P0 + pf.lin_yt,  ents_off, ent_cur);
        emit_lin_xl_pf(c, nb, L1, P0 + pf.lin_xt2, P0 + pf.lin_yt2, ents_off, ent_cur);
        emit_lin_xl_pf(c, nb, L2, P0 + pf.lin_xt3, P0 + pf.lin_yt3, ents_off, ent_cur);
        vk::Ctx::barrier(c);
        emit_lin_out_pf(c, nb, L0, P0 + pf.lin_yt,  y0);
        emit_lin_out_pf(c, nb, L1, P0 + pf.lin_yt2, y1);
        emit_lin_out_pf(c, nb, L2, P0 + pf.lin_yt3, y2);
        vk::Ctx::barrier(c);
    }
    void emit_exl3_lin_batch4_pf(VkCommandBuffer c, uint32_t nb, const LinRef* Ls[4], uint64_t x, const uint64_t ys[4], uint64_t ents_off, uint32_t& ent_cur) {
        const uint64_t P0 = pf_buf.addr;
        const uint64_t xts[4] = {P0 + pf.lin_xt, P0 + pf.lin_xt2, P0 + pf.lin_xt3, P0 + pf.lin_xt4};
        const uint64_t yts[4] = {P0 + pf.lin_yt, P0 + pf.lin_yt2, P0 + pf.lin_yt3, P0 + pf.lin_yt4};
        for (int i = 0; i < 4; ++i) emit_lin_in_pf(c, nb, *Ls[i], x, xts[i]);
        vk::Ctx::barrier(c);
        for (int i = 0; i < 4; ++i) emit_lin_xl_pf(c, nb, *Ls[i], xts[i], yts[i], ents_off, ent_cur);
        vk::Ctx::barrier(c);
        for (int i = 0; i < 4; ++i) emit_lin_out_pf(c, nb, *Ls[i], yts[i], ys[i]);
        vk::Ctx::barrier(c);
    }
    void emit_moe_pf(VkCommandBuffer c, uint32_t nb, uint32_t l_idx, const LayerRef& L, uint64_t ents_off, uint32_t& ent_cur) {
        const uint64_t P0 = pf_buf.addr;
        const uint32_t kh = exp_k2[l_idx], kh_dn = exp_k2_dn[l_idx];
        const auto& pMoe = moe_pipe(kh);
        const uint32_t tot_pairs = nb * 8u;
        const uint32_t moe_pt    = (nb >= 256u) ? 64u : 16u;
        const uint32_t max_ents  = std::min<uint32_t>(tot_pairs, 256u + tot_pairs / moe_pt);
        const uint64_t xh_g  = P0 + pf.xh_gu;
        const uint64_t xh_u  = xh_g + uint64_t(tot_pairs) * 2048ull * 4ull;
        const uint64_t g_raw = P0 + pf.gu_raw;
        const uint64_t u_raw = g_raw + uint64_t(tot_pairs) * 512ull * 4ull;
        const uint64_t d_raw = P0 + pf.xh_gu;  // aliases xh_gu safely after Stage D
        const uint32_t tb_dn = 65536u * kh_dn, tb_gu = 65536u * kh;
        const uint32_t off_d_tr = 5124u;
        const uint32_t off_g_tr = 5124u + tb_dn + 5124u;
        const uint32_t off_u_tr = off_g_tr + tb_gu + 5124u;

        PcRouter pr0{P0 + pf.x_in, L.router_w, L.sh_gate_w, P0 + pf.eid, P0 + pf.wt, 0, exp_base[l_idx], P0 + pf.router_logits, exp_slot[l_idx], 0, nb};
        vk::Ctx::dispatch(c, pRouter, &pr0, 257, (nb + 15u) / 16u, 1);
        emit_lin_in_pf(c, nb, L.sh_gate, P0 + pf.x_in, P0 + pf.lin_xt);
        emit_lin_in_pf(c, nb, L.sh_up,   P0 + pf.x_in, P0 + pf.lin_xt2);
        vk::Ctx::barrier(c);

        PcRouter pr1 = pr0; pr1.mode = 1;
        vk::Ctx::dispatch(c, pRouter, &pr1, 1, nb, 1);
        emit_lin_xl_pf(c, nb, L.sh_gate, P0 + pf.lin_xt,  P0 + pf.lin_yt,  ents_off, ent_cur);
        emit_lin_xl_pf(c, nb, L.sh_up,   P0 + pf.lin_xt2, P0 + pf.lin_yt2, ents_off, ent_cur);
        vk::Ctx::barrier(c);

        PcMoeGrp mg{P0 + pf.eid, P0 + pf.moe_ents, P0 + pf.moe_plist, exp_base[l_idx], exp_slot[l_idx], tot_pairs, max_ents, moe_pt};
        vk::Ctx::dispatch(c, pMoeGrp, &mg, 1, 1, 1);
        emit_lin_out_pf(c, nb, L.sh_gate, P0 + pf.lin_yt,  P0 + pf.sh_g);
        emit_lin_out_pf(c, nb, L.sh_up,   P0 + pf.lin_yt2, P0 + pf.sh_u);
        PcMoeOps m0{exp_base[l_idx], P0 + pf.eid, P0 + pf.wt, P0 + pf.x_in, xh_g, xh_u, exp_slot[l_idx], 0, kh_dn, kh};
        vk::Ctx::dispatch(c, pMoe, &m0, 128, nb, 1);
        vk::Ctx::barrier(c);

        PcMoeOps sh_act{0, 0, 0, P0 + pf.sh_g, P0 + pf.sh_u, P0 + pf.sh_act, 0, 3, 0, 0};
        vk::Ctx::dispatch(c, pMoe, &sh_act, 4, nb, 1);
        PcXl xgu{P0 + pf.moe_ents, xh_g, g_raw, P0 + pf.moe_plist, 128u, 32u, off_g_tr, off_u_tr, tot_pairs * 2048u, tot_pairs * 512u, 2048u * 4u, 512u * 4u};
        vk::Ctx::dispatch(c, (moe_pt == 64u) ? xl_pipe(kh) : xl16_pipe(kh), &xgu, 4, 2, max_ents);
        vk::Ctx::barrier(c);

        emit_lin_in_pf(c, nb, L.sh_down, P0 + pf.sh_act, P0 + pf.lin_xt);
        PcMoeOps m1{exp_base[l_idx], P0 + pf.eid, P0 + pf.wt, g_raw, u_raw, P0 + pf.xh_d, exp_slot[l_idx], 1, kh_dn, kh};
        vk::Ctx::dispatch(c, pMoe, &m1, 32, nb, 1);
        vk::Ctx::barrier(c);

        emit_lin_xl_pf(c, nb, L.sh_down, P0 + pf.lin_xt, P0 + pf.lin_yt, ents_off, ent_cur);
        PcXl xd{P0 + pf.moe_ents, P0 + pf.xh_d, d_raw, P0 + pf.moe_plist, 32u, 128u, off_d_tr, 0u, 0u, 0u, 512u * 4u, 2048u * 4u};
        vk::Ctx::dispatch(c, (moe_pt == 64u) ? xl_pipe(kh_dn) : xl16_pipe(kh_dn), &xd, 16, 1, max_ents);
        vk::Ctx::barrier(c);

        emit_lin_out_pf(c, nb, L.sh_down, P0 + pf.lin_yt, P0 + pf.sh_out);
        vk::Ctx::barrier(c);
        PcMoeOps m2{exp_base[l_idx], P0 + pf.eid, P0 + pf.wt, d_raw, P0 + pf.sh_out, P0 + pf.block_out, exp_slot[l_idx], 2, kh_dn, kh};
        vk::Ctx::dispatch(c, pMoe, &m2, 16, nb, 1);
        vk::Ctx::barrier(c);
    }

    void emit_moe_pf_hybrid(uint32_t nb, uint32_t l_idx, const LayerRef& L, uint32_t& ent_cur) {
        if (exp_resident[l_idx]) {
            emit_moe_pf(cb, nb, l_idx, L, pf.dense_ents_dyn, ent_cur);
            return;
        }
        const uint64_t P0 = pf_buf.addr;
        auto* pbase = static_cast<uint8_t*>(pf_buf.map);
        const uint32_t kh = exp_k2[l_idx], kh_dn = exp_k2_dn[l_idx];
        const auto& pMoe = moe_pipe(kh);
        const uint32_t tot_pairs = nb * 8u;
        const uint32_t moe_pt    = (nb >= 256u) ? 64u : 16u;
        const uint32_t max_ents  = std::min<uint32_t>(tot_pairs, 256u + tot_pairs / moe_pt);
        const uint64_t xh_g  = P0 + pf.xh_gu;
        const uint64_t xh_u  = xh_g + uint64_t(tot_pairs) * 2048ull * 4ull;
        const uint64_t g_raw = P0 + pf.gu_raw;
        const uint64_t u_raw = g_raw + uint64_t(tot_pairs) * 512ull * 4ull;
        const uint64_t d_raw = P0 + pf.xh_gu;
        const uint32_t tb_dn = 65536u * kh_dn, tb_gu = 65536u * kh;
        const uint32_t off_d_tr = 5124u;
        const uint32_t off_g_tr = 5124u + tb_dn + 5124u;
        const uint32_t off_u_tr = off_g_tr + tb_gu + 5124u;

        PcRouter pr0{P0 + pf.x_in, L.router_w, L.sh_gate_w, P0 + pf.eid, P0 + pf.wt, 0, 0, P0 + pf.router_logits, 0, 0, nb};
        vk::Ctx::dispatch(cb, pRouter, &pr0, 257, (nb + 15u) / 16u, 1);
        emit_lin_in_pf(cb, nb, L.sh_gate, P0 + pf.x_in, P0 + pf.lin_xt);
        emit_lin_in_pf(cb, nb, L.sh_up,   P0 + pf.x_in, P0 + pf.lin_xt2);
        vk::Ctx::barrier(cb);

        PcRouter pr1 = pr0; pr1.mode = 1;
        vk::Ctx::dispatch(cb, pRouter, &pr1, 1, nb, 1);
        emit_lin_xl_pf(cb, nb, L.sh_gate, P0 + pf.lin_xt,  P0 + pf.lin_yt,  pf.dense_ents_dyn, ent_cur);
        emit_lin_xl_pf(cb, nb, L.sh_up,   P0 + pf.lin_xt2, P0 + pf.lin_yt2, pf.dense_ents_dyn, ent_cur);
        emit_host_read_barrier(cb);
        vk::Ctx::end(cb);
        ctx.submit(cb, fence);
        ctx.wait_spin(fence);

        std::vector<uint32_t> eids(tot_pairs);
        std::memcpy(eids.data(), pbase + pf.eid, uint64_t(tot_pairs) * 4ull);
        hybrid_pool.resolve_prefill(l_idx, eids.data(), nb,
                                    reinterpret_cast<uint64_t*>(pbase + pf.exp_lut),
                                    reinterpret_cast<uint64_t*>(pbase + pf.eid_slots));
        ent_cur = 0;
        vkResetCommandBuffer(cb, 0);
        vk::Ctx::begin(cb, true);

        PcMoeGrp mg{P0 + pf.eid, P0 + pf.moe_ents, P0 + pf.moe_plist, P0 + pf.exp_lut, 0u, tot_pairs, max_ents, moe_pt};
        vk::Ctx::dispatch(cb, pMoeGrp, &mg, 1, 1, 1);
        emit_lin_out_pf(cb, nb, L.sh_gate, P0 + pf.lin_yt,  P0 + pf.sh_g);
        emit_lin_out_pf(cb, nb, L.sh_up,   P0 + pf.lin_yt2, P0 + pf.sh_u);
        PcMoeOps m0{P0 + pf.eid_slots, P0 + pf.eid, P0 + pf.wt, P0 + pf.x_in, xh_g, xh_u, 0u, 0, kh_dn, kh};
        vk::Ctx::dispatch(cb, pMoe, &m0, 128, nb, 1);
        vk::Ctx::barrier(cb);

        PcMoeOps sh_act{0, 0, 0, P0 + pf.sh_g, P0 + pf.sh_u, P0 + pf.sh_act, 0, 3, 0, 0};
        vk::Ctx::dispatch(cb, pMoe, &sh_act, 4, nb, 1);
        PcXl xgu{P0 + pf.moe_ents, xh_g, g_raw, P0 + pf.moe_plist, 128u, 32u, off_g_tr, off_u_tr, tot_pairs * 2048u, tot_pairs * 512u, 2048u * 4u, 512u * 4u};
        vk::Ctx::dispatch(cb, (moe_pt == 64u) ? xl_pipe(kh) : xl16_pipe(kh), &xgu, 4, 2, max_ents);
        vk::Ctx::barrier(cb);

        emit_lin_in_pf(cb, nb, L.sh_down, P0 + pf.sh_act, P0 + pf.lin_xt);
        PcMoeOps m1{P0 + pf.eid_slots, P0 + pf.eid, P0 + pf.wt, g_raw, u_raw, P0 + pf.xh_d, 0u, 1, kh_dn, kh};
        vk::Ctx::dispatch(cb, pMoe, &m1, 32, nb, 1);
        vk::Ctx::barrier(cb);

        emit_lin_xl_pf(cb, nb, L.sh_down, P0 + pf.lin_xt, P0 + pf.lin_yt, pf.dense_ents_dyn, ent_cur);
        PcXl xd{P0 + pf.moe_ents, P0 + pf.xh_d, d_raw, P0 + pf.moe_plist, 32u, 128u, off_d_tr, 0u, 0u, 0u, 512u * 4u, 2048u * 4u};
        vk::Ctx::dispatch(cb, (moe_pt == 64u) ? xl_pipe(kh_dn) : xl16_pipe(kh_dn), &xd, 16, 1, max_ents);
        vk::Ctx::barrier(cb);

        emit_lin_out_pf(cb, nb, L.sh_down, P0 + pf.lin_yt, P0 + pf.sh_out);
        vk::Ctx::barrier(cb);
        PcMoeOps m2{P0 + pf.eid_slots, P0 + pf.eid, P0 + pf.wt, d_raw, P0 + pf.sh_out, P0 + pf.block_out, 0u, 2, kh_dn, kh};
        vk::Ctx::dispatch(cb, pMoe, &m2, 16, nb, 1);
        vk::Ctx::barrier(cb);
    }

    void run_prefill_hybrid(uint32_t sidx, uint32_t nb, bool need_logits, uint32_t mtp_count) {
        const uint64_t P0 = pf_buf.addr;
        const uint64_t S0 = scratch_buf.addr;
        uint32_t ent_cur = 0;
        vkResetCommandBuffer(cb, 0);
        vk::Ctx::begin(cb, true);

        if (opt.sparse_idx && kv_spill.active && idx_bmp_buf.size > 0) {
            const uint64_t bmp_words = uint64_t(idx_bmp_words()) * 4ull;
            const uint64_t n_l = opt.mtp ? 11ull : 10ull;
            for (uint64_t l = 0; l < n_l; ++l) vkCmdFillBuffer(cb, idx_bmp_buf.buf, l * bmp_words, bmp_words, 0);
            vk::Ctx::barrier(cb);
        }

        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            const auto& L = layers[l];
            if (l == 1) {
                PcPle p0{P0 + pf.ng_emb, ple_key_proj, ple_val_proj, P0 + pf.qkv, P0 + pf.ple_v, 0, 0, 0, 0, nb};
                vk::Ctx::dispatch(cb, pPle, &p0, 2560, (nb + 7u) / 8u, 1);
                vk::Ctx::barrier(cb);
                PcPle p1{P0 + pf.qkv, P0 + pf.hyper, P0 + pf.ple_v, ple_norm_k, ple_norm_q, ple_norm_c, P0 + pf.ple_gv, P0 + pf.ple_gvn, 1, nb};
                vk::Ctx::dispatch(cb, pPle, &p1, 4, nb, 1);
                vk::Ctx::barrier(cb);
                PcPle p2{P0 + pf.hyper, P0 + pf.ple_gv, P0 + pf.ple_gvn, ple_conv_w, ple_conv_ring[sidx].addr, ple_conv_ring[sidx].addr, 0, 0, 2, nb};
                vk::Ctx::dispatch(cb, pPle, &p2, 32, 1, 1);
                vk::Ctx::barrier(cb);
            }
            emit_hc_pre_pf(cb, nb, L.attn_hc, true, P0 + pf.hyper);
            if (!L.is_qsa) {
                emit_exl3_lin_batch2_pf(cb, nb, L.in_qkv, P0 + pf.x_in, P0 + pf.qkv,
                                                L.in_z,   P0 + pf.x_in, P0 + pf.gdn_z, pf.dense_ents_dyn, ent_cur);
                const uint64_t conv_st = gdn_conv_ring[sidx].addr + uint64_t(L.sub_idx) * (3ull * 8192ull * 4ull);
                const uint64_t s_st    = gdn_S_ring[sidx].addr    + uint64_t(L.sub_idx) * (32ull * 128ull * 128ull * 4ull);
                PcGdn g0{P0 + pf.qkv, L.conv_w, conv_st, conv_st, 0, 0, 0, 0, 0, 0, 0, 2, nb};
                vk::Ctx::dispatch(cb, pGdn, &g0, 16, 1, 1);
                vk::Ctx::barrier(cb);
                PcGdn g1{P0 + pf.qkv, P0 + pf.gdn_z, P0 + pf.x_in, L.in_a, L.in_b, L.a_log, L.dt_bias, L.gdn_norm, s_st, s_st, P0 + pf.gdn_o, 3, nb};
                vk::Ctx::dispatch(cb, pGdn, &g1, 32, 1, 1);
                vk::Ctx::barrier(cb);
                emit_exl3_lin_pf(cb, nb, L.gdn_out, P0 + pf.gdn_o, P0 + pf.block_out, pf.dense_ents_dyn, ent_cur);
            } else {
                emit_qsa_proj_pf(cb, L, nb, pf.dense_ents_dyn, ent_cur);
                const uint64_t kv_layer = qsa_kv_buf.addr + uint64_t(L.sub_idx) * uint64_t(res_ctx) * kv_pos_bytes();
                const uint64_t sel_p = opt.sparse_idx ? (P0 + pf.idx_sel) : 0ull;
                PcQsa q0{P0 + pf.qkv, P0 + pf.qsa_k, P0 + pf.qsa_v, L.q_norm, L.k_norm, kv_layer, P0 + pf.gdn_z, 0, P0 + pf.pos_u32, 0, 0, 1e7f, sel_p, 2052u, 0u, kv_spill.active ? kv_map_buf.addr : 0ull, P0 + pf.rope_pos};
                vk::Ctx::dispatch(cb, pQsa, &q0, 18, nb, 1);
                if (opt.sparse_idx) emit_idx_run(cb, L, P0 + pf.idx_iqk, P0 + pf.idx_qi, sel_p, P0 + pf.pos_u32, P0 + pf.rope_pos, nb, kv_spill.active ? idx_bmp_layer(L.sub_idx) : 0ull);
                else vk::Ctx::barrier(cb);
                PcQsa q1 = q0; q1.mode = 1;
                vk::Ctx::dispatch(cb, pQsa, &q1, 2, nb, 1);
                vk::Ctx::barrier(cb);
                emit_exl3_lin_pf(cb, nb, L.o_proj, P0 + pf.gdn_z, P0 + pf.block_out, pf.dense_ents_dyn, ent_cur);
            }
            emit_hc_inject_pf(cb, nb, P0 + pf.hyper, l);
            emit_hc_pre_pf(cb, nb, L.mlp_hc, true, P0 + pf.hyper);
            emit_moe_pf_hybrid(nb, l, L, ent_cur);
            emit_hc_inject_pf(cb, nb, P0 + pf.hyper, l);
        }

        VkMemoryBarrier cb2t{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &cb2t, 0, nullptr, 0, nullptr);
        VkBufferCopy cp{pf.hyper + uint64_t(nb - 1u) * 8192ull * 4ull, sc.hyper, 8192ull * 4ull};
        vkCmdCopyBuffer(cb, pf_buf.buf, scratch_buf.buf, 1, &cp);
        VkMemoryBarrier tb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &tb, 0, nullptr, 0, nullptr);

        if (mtp_count > 0 && opt.mtp) {
            PcHc n_h{P0 + pf.hyper, mtp_norm_hid, P0 + pf.x_norm, 0, 0, 0, 1e-6f, mtp_count};
            vk::Ctx::dispatch(cb, pHc, &n_h, 4, mtp_count, 1);
            PcHc n_e{P0 + pf.mtp_emb, mtp_norm_emb, P0 + pf.mtp_emb_n, 0, 0, 4, 1e-6f, mtp_count};
            vk::Ctx::dispatch(cb, pHc, &n_e, 1, mtp_count, 1);
            vk::Ctx::barrier(cb);
            emit_exl3_lin_pf(cb, mtp_count,      mtp_fc_emb, P0 + pf.mtp_emb_n, P0 + pf.mtp_fc_e, pf.dense_ents_dyn, ent_cur);
            emit_exl3_lin_pf(cb, 4u * mtp_count, mtp_fc_hid, P0 + pf.x_norm,    P0 + pf.mtp_fc_h, pf.dense_ents_dyn, ent_cur);
            PcHc comb{P0 + pf.mtp_fc_h, P0 + pf.mtp_fc_e, P0 + pf.mtp_hyper, 0, 0, 5, 1e-6f, mtp_count};
            vk::Ctx::dispatch(cb, pHc, &comb, 8, mtp_count, 1);
            vk::Ctx::barrier(cb);
            const auto& ML = mtp_layer;
            emit_hc_pre_pf(cb, mtp_count, ML.attn_hc, true, P0 + pf.mtp_hyper);
            emit_qsa_proj_pf(cb, ML, mtp_count, pf.dense_ents_dyn, ent_cur);
            const uint64_t sel_p = opt.sparse_idx ? (P0 + pf.idx_sel) : 0ull;
            PcQsa q0{P0 + pf.qkv, P0 + pf.qsa_k, P0 + pf.qsa_v, ML.q_norm, ML.k_norm, mtp_kv_buf.addr, P0 + pf.gdn_z, 0, P0 + pf.pos_u32, 0, 0, 1e7f, sel_p, 2052u, 0u, kv_spill.active ? kv_map_buf.addr : 0ull, P0 + pf.rope_pos};
            vk::Ctx::dispatch(cb, pQsa, &q0, 18, mtp_count, 1);
            if (opt.sparse_idx) emit_idx_run(cb, ML, P0 + pf.idx_iqk, P0 + pf.idx_qi, sel_p, P0 + pf.pos_u32, P0 + pf.rope_pos, mtp_count, kv_spill.active ? idx_bmp_layer(ML.sub_idx) : 0ull);
            else vk::Ctx::barrier(cb);
            PcQsa q1 = q0; q1.mode = 1;
            vk::Ctx::dispatch(cb, pQsa, &q1, 2, mtp_count, 1);
            vk::Ctx::barrier(cb);
            emit_exl3_lin_pf(cb, mtp_count, ML.o_proj, P0 + pf.gdn_z, P0 + pf.block_out, pf.dense_ents_dyn, ent_cur);
            emit_hc_inject_pf(cb, mtp_count, P0 + pf.mtp_hyper);
            emit_hc_pre_pf(cb, mtp_count, ML.mlp_hc, true, P0 + pf.mtp_hyper);
            emit_moe_pf_hybrid(mtp_count, NUM_LAYERS, ML, ent_cur);
            emit_hc_inject_pf(cb, mtp_count, P0 + pf.mtp_hyper);
        }

        if (need_logits) {
            emit_hc_pre(cb, final_hc, false);
            emit_exl3_lin(cb, lm_head, S0 + sc.x_in, S0 + sc.logits);
            PcArgmax pa{S0 + sc.logits, S0 + sc.argmax_out, VOCAB, 2};
            vk::Ctx::dispatch(cb, pArgmax, &pa, 1, 1, 1);
        }
        vk::Ctx::end(cb);
        ctx.submit(cb, fence);
        ctx.wait_spin(fence);
    }

    void record_prefill_cb(VkCommandBuffer c, uint32_t sidx, uint32_t nb, bool need_logits, uint32_t mtp_count, uint64_t ents_off) {
        const uint64_t P0 = pf_buf.addr;
        const uint64_t S0 = scratch_buf.addr;
        uint32_t ent_cur = 0;

        // Zero the per-layer distinct-block bitmaps (idx_select atomics accumulate during the chunk;
        // CPU reads them after the fence for NVMe load; re-zeroed here for the next chunk use)
        if (opt.sparse_idx && kv_spill.active && idx_bmp_buf.size > 0) {
            const uint64_t bmp_words = uint64_t(idx_bmp_words()) * 4ull;
            const uint64_t n_l = opt.mtp ? 11ull : 10ull;
            for (uint64_t l = 0; l < n_l; ++l) vkCmdFillBuffer(c, idx_bmp_buf.buf, l * bmp_words, bmp_words, 0);
            vk::Ctx::barrier(c);
        }

        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            const auto& L = layers[l];
            if (l == 1) {
                PcPle p0{P0 + pf.ng_emb, ple_key_proj, ple_val_proj, P0 + pf.qkv, P0 + pf.ple_v, 0, 0, 0, 0, nb};
                vk::Ctx::dispatch(c, pPle, &p0, 2560, (nb + 7u) / 8u, 1);
                vk::Ctx::barrier(c);
                PcPle p1{P0 + pf.qkv, P0 + pf.hyper, P0 + pf.ple_v, ple_norm_k, ple_norm_q, ple_norm_c, P0 + pf.ple_gv, P0 + pf.ple_gvn, 1, nb};
                vk::Ctx::dispatch(c, pPle, &p1, 4, nb, 1);
                vk::Ctx::barrier(c);
                PcPle p2{P0 + pf.hyper, P0 + pf.ple_gv, P0 + pf.ple_gvn, ple_conv_w, ple_conv_ring[sidx].addr, ple_conv_ring[sidx].addr, 0, 0, 2, nb};
                vk::Ctx::dispatch(c, pPle, &p2, 32, 1, 1);
                vk::Ctx::barrier(c);
            }

            emit_hc_pre_pf(c, nb, L.attn_hc, true, P0 + pf.hyper);

            if (!L.is_qsa) {
                emit_exl3_lin_batch2_pf(c, nb, L.in_qkv, P0 + pf.x_in, P0 + pf.qkv,
                                               L.in_z,   P0 + pf.x_in, P0 + pf.gdn_z, ents_off, ent_cur);
                const uint64_t conv_st = gdn_conv_ring[sidx].addr + uint64_t(L.sub_idx) * (3ull * 8192ull * 4ull);
                const uint64_t s_st    = gdn_S_ring[sidx].addr    + uint64_t(L.sub_idx) * (32ull * 128ull * 128ull * 4ull);
                PcGdn g0{P0 + pf.qkv, L.conv_w, conv_st, conv_st, 0, 0, 0, 0, 0, 0, 0, 2, nb};
                vk::Ctx::dispatch(c, pGdn, &g0, 16, 1, 1);
                vk::Ctx::barrier(c);
                PcGdn g1{P0 + pf.qkv, P0 + pf.gdn_z, P0 + pf.x_in, L.in_a, L.in_b, L.a_log, L.dt_bias, L.gdn_norm, s_st, s_st, P0 + pf.gdn_o, 3, nb};
                vk::Ctx::dispatch(c, pGdn, &g1, 32, 1, 1);
                vk::Ctx::barrier(c);
                emit_exl3_lin_pf(c, nb, L.gdn_out, P0 + pf.gdn_o, P0 + pf.block_out, ents_off, ent_cur);
            } else {
                emit_qsa_proj_pf(c, L, nb, ents_off, ent_cur);
                const uint64_t kv_layer = qsa_kv_buf.addr + uint64_t(L.sub_idx) * uint64_t(res_ctx) * kv_pos_bytes();
                const uint64_t sel_p = opt.sparse_idx ? (P0 + pf.idx_sel) : 0ull;
                PcQsa q0{P0 + pf.qkv, P0 + pf.qsa_k, P0 + pf.qsa_v, L.q_norm, L.k_norm, kv_layer, P0 + pf.gdn_z, 0, P0 + pf.pos_u32, 0, 0, 1e7f, sel_p, 2052u, 0u, kv_spill.active ? kv_map_buf.addr : 0ull, P0 + pf.rope_pos};
                vk::Ctx::dispatch(c, pQsa, &q0, 18, nb, 1);
                if (opt.sparse_idx) emit_idx_run(c, L, P0 + pf.idx_iqk, P0 + pf.idx_qi, sel_p, P0 + pf.pos_u32, P0 + pf.rope_pos, nb, kv_spill.active ? idx_bmp_layer(L.sub_idx) : 0ull);
                else vk::Ctx::barrier(c);
                PcQsa q1 = q0; q1.mode = 1;
                vk::Ctx::dispatch(c, pQsa, &q1, 2, nb, 1);
                vk::Ctx::barrier(c);
                emit_exl3_lin_pf(c, nb, L.o_proj, P0 + pf.gdn_z, P0 + pf.block_out, ents_off, ent_cur);
            }

            emit_hc_inject_pf(c, nb, P0 + pf.hyper, l);
            emit_hc_pre_pf(c, nb, L.mlp_hc, true, P0 + pf.hyper);
            emit_moe_pf(c, nb, l, L, ents_off, ent_cur);
            emit_hc_inject_pf(c, nb, P0 + pf.hyper, l);
        }

        // Copy last token's 4-stream hyper state to scratch_buf[sc.hyper] for logits & subsequent MTP decode
        VkMemoryBarrier cb2t{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &cb2t, 0, nullptr, 0, nullptr);
        VkBufferCopy cp{pf.hyper + uint64_t(nb - 1u) * 8192ull * 4ull, sc.hyper, 8192ull * 4ull};
        vkCmdCopyBuffer(c, pf_buf.buf, scratch_buf.buf, 1, &cp);
        VkMemoryBarrier tb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                           VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_HOST_READ_BIT};
        vkCmdPipelineBarrier(c, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &tb, 0, nullptr, 0, nullptr);

        if (mtp_count > 0 && opt.mtp) {
            PcHc n_h{P0 + pf.hyper, mtp_norm_hid, P0 + pf.x_norm, 0, 0, 0, 1e-6f, mtp_count};
            vk::Ctx::dispatch(c, pHc, &n_h, 4, mtp_count, 1);
            PcHc n_e{P0 + pf.mtp_emb, mtp_norm_emb, P0 + pf.mtp_emb_n, 0, 0, 4, 1e-6f, mtp_count};
            vk::Ctx::dispatch(c, pHc, &n_e, 1, mtp_count, 1);
            vk::Ctx::barrier(c);
            emit_exl3_lin_pf(c, mtp_count,      mtp_fc_emb, P0 + pf.mtp_emb_n, P0 + pf.mtp_fc_e, ents_off, ent_cur);
            emit_exl3_lin_pf(c, 4u * mtp_count, mtp_fc_hid, P0 + pf.x_norm,    P0 + pf.mtp_fc_h, ents_off, ent_cur);
            PcHc comb{P0 + pf.mtp_fc_h, P0 + pf.mtp_fc_e, P0 + pf.mtp_hyper, 0, 0, 5, 1e-6f, mtp_count};
            vk::Ctx::dispatch(c, pHc, &comb, 8, mtp_count, 1);
            vk::Ctx::barrier(c);

            const auto& ML = mtp_layer;
            emit_hc_pre_pf(c, mtp_count, ML.attn_hc, true, P0 + pf.mtp_hyper);
            emit_qsa_proj_pf(c, ML, mtp_count, ents_off, ent_cur);
            const uint64_t sel_p = opt.sparse_idx ? (P0 + pf.idx_sel) : 0ull;
            PcQsa q0{P0 + pf.qkv, P0 + pf.qsa_k, P0 + pf.qsa_v, ML.q_norm, ML.k_norm, mtp_kv_buf.addr, P0 + pf.gdn_z, 0, P0 + pf.pos_u32, 0, 0, 1e7f, sel_p, 2052u, 0u, kv_spill.active ? kv_map_buf.addr : 0ull, P0 + pf.rope_pos};
            vk::Ctx::dispatch(c, pQsa, &q0, 18, mtp_count, 1);
            if (opt.sparse_idx) emit_idx_run(c, ML, P0 + pf.idx_iqk, P0 + pf.idx_qi, sel_p, P0 + pf.pos_u32, P0 + pf.rope_pos, mtp_count, kv_spill.active ? idx_bmp_layer(ML.sub_idx) : 0ull);
            else vk::Ctx::barrier(c);
            PcQsa q1 = q0; q1.mode = 1;
            vk::Ctx::dispatch(c, pQsa, &q1, 2, mtp_count, 1);
            vk::Ctx::barrier(c);
            emit_exl3_lin_pf(c, mtp_count, ML.o_proj, P0 + pf.gdn_z, P0 + pf.block_out, ents_off, ent_cur);
            emit_hc_inject_pf(c, mtp_count, P0 + pf.mtp_hyper);
            emit_hc_pre_pf(c, mtp_count, ML.mlp_hc, true, P0 + pf.mtp_hyper);
            emit_moe_pf(c, mtp_count, NUM_LAYERS, ML, ents_off, ent_cur);
            emit_hc_inject_pf(c, mtp_count, P0 + pf.mtp_hyper);
        }

        if (need_logits) {
            emit_hc_pre(c, final_hc, false);
            emit_exl3_lin(c, lm_head, S0 + sc.x_in, S0 + sc.logits);
            PcArgmax pa{S0 + sc.logits, S0 + sc.argmax_out, VOCAB, 2};
            vk::Ctx::dispatch(c, pArgmax, &pa, 1, 1, 1);
        }
    }

    void load_pipelines() {
        const std::string& s = opt.shaders;
        pHc     = ctx.pipeline(s + "/qwen4_hc.spv",          sizeof(PcHc),     64);
        pHcGemm = ctx.pipeline(s + "/qwen4_hc_gemm.spv",     sizeof(PcHc),     32);
        pPle    = ctx.pipeline(s + "/qwen4_ple.spv",         sizeof(PcPle),    64);
        pGdn    = ctx.pipeline(s + "/qwen4_gdn.spv",         sizeof(PcGdn),    64);
        const char* qsa_spv = (opt.kv_bits == 4u) ? "/qwen4_qsa_q4.spv" : ((opt.kv_bits == 8u) ? "/qwen4_qsa_q8.spv" : "/qwen4_qsa.spv");
        pQsa    = ctx.pipeline(s + qsa_spv,                  sizeof(PcQsa),       64);
        pIdxPrep= ctx.pipeline(s + "/qwen4_idx_prep.spv",    sizeof(PcIdxPrep),   64);
        pIdxPool= ctx.pipeline(s + "/qwen4_idx_pool.spv",    sizeof(PcIdxPool),   64);
        pIdxSel = ctx.pipeline(s + "/qwen4_idx_select.spv",  sizeof(PcIdxSelect), 64);
        pRouter = ctx.pipeline(s + "/qwen4_router.spv",      sizeof(PcRouter), 64);
        pMoeGrp = ctx.pipeline(s + "/qwen4_moe_group.spv",   sizeof(PcMoeGrp), 64);
        pMoeK2  = ctx.pipeline(s + "/qwen4_moe_ops_k2.spv",  sizeof(PcMoeOps), 64);
        pMoeK25 = ctx.pipeline(s + "/qwen4_moe_ops_k25.spv", sizeof(PcMoeOps), 64);
        pMoeK3  = ctx.pipeline(s + "/qwen4_moe_ops_k3.spv",  sizeof(PcMoeOps), 64);
        if (vision.ready) pVit = ctx.pipeline(s + "/qwen4_vit.spv", sizeof(PcVit), 64);
        pLinIn  = ctx.pipeline(s + "/ds_lin_in.spv",         sizeof(PcLinIO),  64);
        pLinOut = ctx.pipeline(s + "/ds_lin_out.spv",        sizeof(PcLinIO),  64);
        pArgmax = ctx.pipeline(s + "/argmax.spv",            sizeof(PcArgmax), 64);
        pXmvK2  = ctx.pipeline(s + "/exl3_xmv_k2.spv",       sizeof(PcXmv),    32);
        pXmvK25 = ctx.pipeline(s + "/exl3_xmv_k25.spv",      sizeof(PcXmv),    32);
        pXmvK3  = ctx.pipeline(s + "/exl3_xmv_k3.spv",       sizeof(PcXmv),    32);
        pXmvK4  = ctx.pipeline(s + "/exl3_xmv_k4.spv",       sizeof(PcXmv),    32);
        pXmvK4Ks= ctx.pipeline(s + "/exl3_xmv_k4_ks.spv",    sizeof(PcXmv),    32);
        pXmvK6  = ctx.pipeline(s + "/exl3_xmv_k6.spv",       sizeof(PcXmv),    32);
        pXmvK5  = ctx.pipeline(s + "/exl3_xmv_k5.spv",       sizeof(PcXmv),    32);
        pXmvK6Ks= ctx.pipeline(s + "/exl3_xmv_k6_ks.spv",    sizeof(PcXmv),    32);
        pXmvK7  = ctx.pipeline(s + "/exl3_xmv_k7.spv",       sizeof(PcXmv),    32);
        pXmvK7Ks= ctx.pipeline(s + "/exl3_xmv_k7_ks.spv",    sizeof(PcXmv),    32);
        const char* xbp[3] = {"/exl3_xmvb2_", "/exl3_xmvb3_", "/exl3_xmvb_"};
        for (int i = 0; i < 3; ++i) {
            std::string px = s + xbp[i];
            pXmvbK2[i]   = ctx.pipeline(px + "k2.spv",    sizeof(PcXmvb), 32);
            pXmvbK25[i]  = ctx.pipeline(px + "k25.spv",   sizeof(PcXmvb), 32);
            pXmvbK3[i]   = ctx.pipeline(px + "k3.spv",    sizeof(PcXmvb), 32);
            pXmvbK4[i]   = ctx.pipeline(px + "k4.spv",    sizeof(PcXmvb), 32);
            pXmvbK4Ks[i] = ctx.pipeline(px + "k4_ks.spv", sizeof(PcXmvb), 32);
            pXmvbK6[i]   = ctx.pipeline(px + "k6.spv",    sizeof(PcXmvb), 32);
            pXmvbK5[i]   = ctx.pipeline(px + "k5.spv",    sizeof(PcXmvb), 32);
            pXmvbK6Ks[i] = ctx.pipeline(px + "k6_ks.spv", sizeof(PcXmvb), 32);
            pXmvbK7[i]   = ctx.pipeline(px + "k7.spv",    sizeof(PcXmvb), 32);
            pXmvbK7Ks[i] = ctx.pipeline(px + "k7_ks.spv", sizeof(PcXmvb), 32);
        }
        pXlK2   = ctx.pipeline(s + "/exl3_xmvl16_k2.spv",    sizeof(PcXl),     32);
        pXlK25  = ctx.pipeline(s + "/exl3_xmvl16_k25.spv",   sizeof(PcXl),     32);
        pXlK3   = ctx.pipeline(s + "/exl3_xmvl16_k3.spv",    sizeof(PcXl),     32);
        pXlK4   = ctx.pipeline(s + "/exl3_xmvl16_k4.spv",    sizeof(PcXl),     32);
        pXlK5   = ctx.pipeline(s + "/exl3_xmvl16_k5.spv",    sizeof(PcXl),     32);
        pXlK6   = ctx.pipeline(s + "/exl3_xmvl16_k6.spv",    sizeof(PcXl),     32);
        pXlK7   = ctx.pipeline(s + "/exl3_xmvl16_k7.spv",    sizeof(PcXl),     32);
        pXl16K2 = ctx.pipeline(s + "/exl3_xmvl16_p16_k2.spv",  sizeof(PcXl),   32);
        pXl16K25= ctx.pipeline(s + "/exl3_xmvl16_p16_k25.spv", sizeof(PcXl),   32);
        pXl16K3 = ctx.pipeline(s + "/exl3_xmvl16_p16_k3.spv",  sizeof(PcXl),   32);
        pXl16K4 = ctx.pipeline(s + "/exl3_xmvl16_p16_k4.spv",  sizeof(PcXl),   32);
        pXl16K5 = ctx.pipeline(s + "/exl3_xmvl16_p16_k5.spv",  sizeof(PcXl),   32);
        pXl16K6 = ctx.pipeline(s + "/exl3_xmvl16_p16_k6.spv",  sizeof(PcXl),   32);
        pXl16K7 = ctx.pipeline(s + "/exl3_xmvl16_p16_k7.spv",  sizeof(PcXl),   32);
        pXlW8K2 = ctx.pipeline(s + "/exl3_xmvl16_w8_k2.spv",   sizeof(PcXl),   32);
        pXlW8K25= ctx.pipeline(s + "/exl3_xmvl16_w8_k25.spv",  sizeof(PcXl),   32);
        pXlW8K3 = ctx.pipeline(s + "/exl3_xmvl16_w8_k3.spv",   sizeof(PcXl),   32);
        pXlW8K4 = ctx.pipeline(s + "/exl3_xmvl16_w8_k4.spv",   sizeof(PcXl),   32);
        pXlW8K5 = ctx.pipeline(s + "/exl3_xmvl16_w8_k5.spv",   sizeof(PcXl),   32);
        pXlW8K6 = ctx.pipeline(s + "/exl3_xmvl16_w8_k6.spv",   sizeof(PcXl),   32);
        pXlW8K7 = ctx.pipeline(s + "/exl3_xmvl16_w8_k7.spv",   sizeof(PcXl),   32);
    }

    struct TInfo { uint64_t off, len; std::vector<uint32_t> shape; };
    static std::unordered_map<std::string, TInfo> parse_st(const std::string& hdr) {
        std::unordered_map<std::string, TInfo> m;
        size_t i = 0, n = hdr.size();
        auto skip_ws = [&]() { while (i < n && (hdr[i] == ' ' || hdr[i] == '\n' || hdr[i] == '\r' || hdr[i] == '\t' || hdr[i] == ',' || hdr[i] == ':')) ++i; };
        auto read_str = [&]() -> std::string {
            while (i < n && hdr[i] != '"') ++i;
            if (i >= n) return "";
            ++i;
            size_t st = i;
            while (i < n && hdr[i] != '"') ++i;
            std::string s = hdr.substr(st, i - st);
            if (i < n) ++i;
            return s;
        };
        while (i < n && hdr[i] != '{') ++i;
        ++i;
        while (i < n) {
            skip_ws();
            if (i >= n || hdr[i] == '}') break;
            std::string key = read_str();
            skip_ws();
            if (i >= n || hdr[i] != '{') break;
            size_t obj_end = hdr.find('}', i);
            if (obj_end == std::string::npos) break;
            std::string body = hdr.substr(i, obj_end - i + 1);
            i = obj_end + 1;
            if (key == "__metadata__") continue;
            TInfo ti{};
            auto dp = body.find("\"data_offsets\":");
            if (dp != std::string::npos) {
                auto lb = body.find('[', dp);
                auto cm = body.find(',', lb);
                uint64_t a = std::stoull(body.substr(lb + 1));
                uint64_t b = std::stoull(body.substr(cm + 1));
                ti.off = a; ti.len = b - a;
            }
            auto sp = body.find("\"shape\":");
            if (sp != std::string::npos) {
                auto lb = body.find('[', sp);
                auto rb = body.find(']', lb);
                std::string sh = body.substr(lb + 1, rb - lb - 1);
                std::stringstream ss(sh);
                std::string tok;
                while (std::getline(ss, tok, ',')) if (!tok.empty()) ti.shape.push_back(uint32_t(std::stoul(tok)));
            }
            m.emplace(std::move(key), std::move(ti));
        }
        return m;
    }

    void load_trunk() {
        std::string path = opt.dir + "/" + opt.prefix + "_trunk.safetensors";
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        uint64_t base = 0;
        std::string hdr = EmbedNgramLoader::read_st_header(fd, base);
        auto tmap = parse_st(hdr);
        struct stat st{};
        if (::fstat(fd, &st) != 0) throw std::runtime_error("fstat trunk failed");
        uint64_t payload = uint64_t(st.st_size) - base;
        auto t0 = std::chrono::steady_clock::now();
        trunk_buf = ctx.create(payload, true, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        uint64_t done = 0;
        while (done < payload) {
            size_t chunk = std::min<size_t>(16u << 20, payload - done);
            ssize_t r = ::pread(fd, static_cast<uint8_t*>(trunk_buf.map) + done, chunk, base + done);
            if (r <= 0) throw std::runtime_error("pread trunk failed");
            done += size_t(r);
        }
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[qwen4] trunk loaded: %.1f MiB in %.0f ms\n", double(payload) / (1 << 20), ms);

        std::vector<uint64_t> slot_entries;
        std::vector<XmvbEnt> ent_entries;
        slot_entries.reserve(512);
        ent_entries.reserve(1536);
        auto get_addr = [&](const std::string& k) -> uint64_t {
            auto it = tmap.find(k);
            if (it == tmap.end()) throw std::runtime_error("missing trunk tensor: " + k);
            return trunk_buf.addr + it->second.off;
        };
        auto get_lin = [&](const std::string& pfx) -> LinRef {
            LinRef r;
            r.suh = get_addr(pfx + ".suh");
            r.svh = get_addr(pfx + ".svh");
            auto it = tmap.find(pfx + ".trellis");
            if (it == tmap.end() || it->second.shape.size() != 3)
                throw std::runtime_error("bad trellis: " + pfx);
            r.trellis = trunk_buf.addr + it->second.off;
            r.in_dim  = it->second.shape[0] * 16u;
            r.out_dim = it->second.shape[1] * 16u;
            r.k2      = it->second.shape[2] / 8u;
            r.slot_entry = slot_entries.size();
            r.ent_base   = ent_entries.size();
            slot_entries.push_back(r.trellis);
            for (uint32_t nb = 2; nb <= 4; ++nb) {
                ent_entries.push_back(XmvbEnt{r.trellis, nb, {0, 1, 2, 3}, 0});
            }
            return r;
        };
        auto get_hc = [&](const std::string& pfx, bool has_inj) -> HcRef {
            HcRef h;
            h.norm   = get_addr(pfx + ".hc_norm.weight");
            h.w_down = get_addr(pfx + ".input_mix_weight_down.weight");
            h.w_up   = get_addr(pfx + ".input_mix_weight_up.weight");
            if (has_inj) h.w_inj = get_addr(pfx + ".block_inject_weight.weight");
            return h;
        };

        // PLE (layer 1)
        const std::string ple_p = "model.language_model.layers.1.ple";
        ple_key_proj = get_addr(ple_p + ".key_proj.weight");
        ple_val_proj = get_addr(ple_p + ".value_proj.weight");
        ple_norm_k   = get_addr(ple_p + ".norm_key.weight");
        ple_norm_q   = get_addr(ple_p + ".norm_query.weight");
        ple_norm_c   = get_addr(ple_p + ".norm_conv.weight");
        ple_conv_w   = get_addr(ple_p + ".conv1d.weight");

        int gdn_i = 0, qsa_i = 0;
        for (uint32_t l = 0; l < NUM_LAYERS; ++l) {
            auto& L = layers[l];
            const std::string lp = "model.language_model.layers." + std::to_string(l);
            L.is_qsa = (l % 4 == 3);
            L.sub_idx = L.is_qsa ? qsa_i++ : gdn_i++;
            L.attn_hc = get_hc(lp + ".attn_hyper_connection", true);
            L.mlp_hc  = get_hc(lp + ".mlp_hyper_connection", true);
            if (!L.is_qsa) {
                const std::string ap = lp + ".linear_attn";
                L.in_qkv   = get_lin(ap + ".in_proj_qkv");
                L.in_z     = get_lin(ap + ".in_proj_z");
                L.gdn_out  = get_lin(ap + ".out_proj");
                L.conv_w   = get_addr(ap + ".conv1d.weight");
                L.in_a     = get_addr(ap + ".in_proj_a.weight");
                L.in_b     = get_addr(ap + ".in_proj_b.weight");
                L.a_log    = get_addr(ap + ".A_log");
                L.dt_bias  = get_addr(ap + ".dt_bias");
                L.gdn_norm = get_addr(ap + ".norm.weight");
            } else {
                const std::string ap = lp + ".self_attn";
                L.q_proj = get_lin(ap + ".q_proj");
                L.k_proj = get_lin(ap + ".k_proj");
                L.v_proj = get_lin(ap + ".v_proj");
                L.o_proj = get_lin(ap + ".o_proj");
                L.q_norm = get_addr(ap + ".q_norm.weight");
                L.k_norm = get_addr(ap + ".k_norm.weight");
                L.idx_qk_proj = get_lin(ap + ".indexer.index_qk_proj");
                L.idx_q_norm  = get_addr(ap + ".indexer.q_layernorm.weight");
                L.idx_k_norm  = get_addr(ap + ".indexer.k_layernorm.weight");
            }
            const std::string mp = lp + ".mlp";
            L.router_w  = get_addr(mp + ".gate.weight");
            L.sh_gate_w = get_addr(mp + ".shared_expert_gate.weight");
            L.sh_gate   = get_lin(mp + ".shared_expert.gate_proj");
            L.sh_up     = get_lin(mp + ".shared_expert.up_proj");
            L.sh_down   = get_lin(mp + ".shared_expert.down_proj");
        }
        final_hc = get_hc("model.language_model.hyper_connection_mixer", false);
        lm_head  = get_lin("lm_head");

        if (opt.mtp) {
            mtp_norm_emb = get_addr("mtp.pre_fc_norm_embedding.weight");
            mtp_norm_hid = get_addr("mtp.pre_fc_norm_hidden.weight");
            mtp_fc_emb   = get_lin("mtp.fc_embedding");
            mtp_fc_hid   = get_lin("mtp.fc_hidden");
            mtp_layer.is_qsa = true;
            mtp_layer.sub_idx = 10;
            mtp_layer.attn_hc = get_hc("mtp.layers.0.attn_hyper_connection", true);
            mtp_layer.mlp_hc  = get_hc("mtp.layers.0.mlp_hyper_connection", true);
            mtp_layer.q_proj = get_lin("mtp.layers.0.self_attn.q_proj");
            mtp_layer.k_proj = get_lin("mtp.layers.0.self_attn.k_proj");
            mtp_layer.v_proj = get_lin("mtp.layers.0.self_attn.v_proj");
            mtp_layer.o_proj = get_lin("mtp.layers.0.self_attn.o_proj");
            mtp_layer.q_norm = get_addr("mtp.layers.0.self_attn.q_norm.weight");
            mtp_layer.k_norm = get_addr("mtp.layers.0.self_attn.k_norm.weight");
            mtp_layer.idx_qk_proj = get_lin("mtp.layers.0.self_attn.indexer.index_qk_proj");
            mtp_layer.idx_q_norm  = get_addr("mtp.layers.0.self_attn.indexer.q_layernorm.weight");
            mtp_layer.idx_k_norm  = get_addr("mtp.layers.0.self_attn.indexer.k_layernorm.weight");
            mtp_layer.router_w  = get_addr("mtp.layers.0.mlp.gate.weight");
            mtp_layer.sh_gate_w = get_addr("mtp.layers.0.mlp.shared_expert_gate.weight");
            mtp_layer.sh_gate   = get_lin("mtp.layers.0.mlp.shared_expert.gate_proj");
            mtp_layer.sh_up     = get_lin("mtp.layers.0.mlp.shared_expert.up_proj");
            mtp_layer.sh_down   = get_lin("mtp.layers.0.mlp.shared_expert.down_proj");
            mtp_final_hc = get_hc("mtp.hyper_connection_mixer", false);
        }

        slot_tbl_buf = ctx.create(slot_entries.size() * 8ull, true, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        std::memcpy(slot_tbl_buf.map, slot_entries.data(), slot_entries.size() * 8ull);
        ent_tbl_buf = ctx.create(ent_entries.size() * sizeof(XmvbEnt), true, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        std::memcpy(ent_tbl_buf.map, ent_entries.data(), ent_entries.size() * sizeof(XmvbEnt));
        auto patch = [&](LinRef& r) {
            r.slot_entry = slot_tbl_buf.addr + r.slot_entry * 8ull;
            r.ent_base   = ent_tbl_buf.addr  + r.ent_base * sizeof(XmvbEnt);
        };
        for (auto& L : layers) {
            if (!L.is_qsa) { patch(L.in_qkv); patch(L.in_z); patch(L.gdn_out); }
            else           { patch(L.q_proj); patch(L.k_proj); patch(L.v_proj); patch(L.o_proj); patch(L.idx_qk_proj); }
            patch(L.sh_gate); patch(L.sh_up); patch(L.sh_down);
        }
        patch(lm_head);
        if (opt.mtp) {
            patch(mtp_fc_emb); patch(mtp_fc_hid);
            patch(mtp_layer.q_proj); patch(mtp_layer.k_proj); patch(mtp_layer.v_proj); patch(mtp_layer.o_proj); patch(mtp_layer.idx_qk_proj);
            patch(mtp_layer.sh_gate); patch(mtp_layer.sh_up); patch(mtp_layer.sh_down);
        }
    }

    void load_experts() {
        std::string txt_path = opt.dir + "/" + opt.prefix + ".txt";
        std::string pack_path = opt.dir + "/" + opt.prefix + ".pack";
        std::ifstream tf(txt_path);
        if (!tf) throw std::runtime_error("cannot open " + txt_path);
        const uint32_t n_layers = opt.mtp ? (NUM_LAYERS + 1u) : NUM_LAYERS;
        exp_bufs.resize(n_layers);
        std::array<uint64_t, NUM_LAYERS + 1> file_base{};
        std::array<uint32_t, NUM_LAYERS + 1> file_slot{};
        uint32_t max_slot = 0;
        uint64_t all_exp_bytes = 0;
        uint32_t l, slot, span;
        uint64_t base;
        std::string k2s;
        while (tf >> l >> k2s >> slot >> base >> span) {
            if (l >= n_layers) continue;
            uint32_t k_gu = 0, k_dn = 0;
            const auto col = k2s.find(':');
            if (col != std::string::npos) {
                k_gu = uint32_t(std::stoul(k2s.substr(0, col)));
                k_dn = uint32_t(std::stoul(k2s.substr(col + 1)));
            } else {
                k_gu = k_dn = uint32_t(std::stoul(k2s));
            }
            exp_slot[l] = slot;
            exp_k2[l] = k_gu;
            exp_k2_dn[l] = k_dn;
            file_base[l] = base;
            file_slot[l] = slot;
            if (slot > max_slot) max_slot = slot;
            all_exp_bytes += uint64_t(slot) * 256ull;
        }

        const bool want_hybrid = (opt.mode == "hybrid");
        uint64_t res_budget = all_exp_bytes;
        uint32_t pslots = 0;
        if (want_hybrid) {
            if (FILE* f = std::fopen("/proc/sys/vm/drop_caches", "w")) { std::fputs("3\n", f); std::fclose(f); }
            const uint64_t mem_avail_kib = meminfo_kib("MemAvailable:");
            const uint64_t gpu_recl_kib  = meminfo_kib("GPUReclaim:");
            const uint64_t cma_kib       = meminfo_kib("CmaFree:");
            const uint64_t avail_kib     = mem_avail_kib + gpu_recl_kib;
            const uint64_t avail_b       = ((avail_kib > cma_kib) ? ((avail_kib - cma_kib) * 1024ull) : 0ull) + vram_left;
            const uint64_t non_exp_res   = (252ull + 160ull + 320ull) * (1ull << 20) + uint64_t(opt.kv_reserve_mib * double(1ull << 20));
            if (avail_b < non_exp_res + all_exp_bytes) {
                pslots = (opt.pool_slots > 0u) ? std::max<uint32_t>(256u, opt.pool_slots) : 512u;
                const uint64_t stride = (uint64_t(max_slot) + 4095ull) & ~4095ull;
                const uint64_t pool_b = uint64_t(pslots) * stride;
                res_budget = (avail_b > non_exp_res + pool_b) ? (avail_b - non_exp_res - pool_b) : 0ull;
            }
        }

        // Select resident layers: keep MTP (L40) resident first if enabled, then L0..L39 while within budget
        uint64_t planned_res = 0;
        exp_resident.fill(false);
        auto try_pick = [&](uint32_t li) {
            uint64_t lb = uint64_t(exp_slot[li]) * 256ull;
            if (!want_hybrid || planned_res + lb <= res_budget) {
                exp_resident[li] = true;
                planned_res += lb;
            }
        };
        if (opt.mtp) try_pick(NUM_LAYERS);
        for (uint32_t li = 0; li < NUM_LAYERS; ++li) try_pick(li);

        int fd = ::open(pack_path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + pack_path);
        auto t0 = std::chrono::steady_clock::now();
        uint64_t tot_bytes = 0;
        n_resident_layers = 0;
        n_pooled_layers = 0;
        for (uint32_t li = 0; li < n_layers; ++li) {
            if (!exp_resident[li]) {
                ++n_pooled_layers;
                continue;
            }
            uint64_t lbytes = uint64_t(exp_slot[li]) * 256ull;
            exp_bufs[li] = alloc_gpu(lbytes);
            uint64_t done = 0;
            while (done < lbytes) {
                size_t chunk = std::min<size_t>(16u << 20, lbytes - done);
                ssize_t r = ::pread(fd, static_cast<uint8_t*>(exp_bufs[li].map) + done, chunk, file_base[li] + done);
                if (r <= 0) throw std::runtime_error("pread pack failed at layer " + std::to_string(li));
                done += size_t(r);
            }
            exp_base[li] = exp_bufs[li].addr;
            tot_bytes += lbytes;
            ++n_resident_layers;
        }
        ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        ::close(fd);

        has_pooled_layers = (n_pooled_layers > 0u);
        if (has_pooled_layers) {
            if (pslots == 0u) pslots = (opt.pool_slots > 0u) ? std::max<uint32_t>(256u, opt.pool_slots) : 512u;
            hybrid_pool.init(ctx, pack_path, n_layers, max_slot, pslots, file_base, file_slot, emb.lowmem_extra, emb.lowmem_extra_bytes);
        }

        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (has_pooled_layers) {
            std::fprintf(stderr, "[qwen4] hybrid experts loaded: %u/%u resident (%.2f GiB, %.0f MiB in VRAM carve), %u pooled in %.2f s (%.2f GB/s)\n",
                         n_resident_layers, n_layers, double(tot_bytes) / double(1ull << 30),
                         double(vram_used_bytes) / (1 << 20), n_pooled_layers, s, double(tot_bytes) / 1e9 / std::max(s, 1e-3));
        } else {
            std::fprintf(stderr, "[qwen4] resident experts loaded: %.2f GiB (%u layers x 256, %.0f MiB in VRAM carve) in %.2f s (%.2f GB/s)\n",
                         double(tot_bytes) / double(1ull << 30), n_resident_layers, double(vram_used_bytes) / (1 << 20), s, double(tot_bytes) / 1e9 / std::max(s, 1e-3));
        }
    }

    void alloc_state_and_scratch() {
        for (int i = 0; i < 4; ++i) {
            gdn_S_ring[i]    = alloc_gpu(30ull * 32ull * 128ull * 128ull * 4ull);
            gdn_conv_ring[i] = alloc_gpu(30ull * 3ull * 8192ull * 4ull);
            ple_conv_ring[i] = alloc_gpu(9ull * 8192ull * 4ull);
        }

        size_t off = 0;
        auto alloc = [&](size_t bytes) -> uint64_t {
            off = (off + 255u) & ~size_t(255u);
            uint64_t p = off;
            off += bytes * 4u;
            return p;
        };
        sc.hyper      = alloc(8192 * 4);
        sc.x_norm     = alloc(8192 * 4);
        sc.hc_z       = alloc(256 * 4);
        sc.hc_inj     = alloc(4 * 4);
        sc.x_in       = alloc(2048 * 4);
        sc.block_out  = alloc(2048 * 4);
        sc.ng_emb     = alloc(2048 * 4);
        sc.ple_k      = alloc(8192 * 4);
        sc.ple_v      = alloc(2048 * 4);
        sc.ple_gv     = alloc(8192 * 4);
        sc.ple_gvn    = alloc(8192 * 4);
        sc.qkv        = alloc(8192 * 4);
        sc.gdn_z      = alloc(4096 * 4);
        sc.gdn_o      = alloc(4096 * 4);
        sc.qsa_qg     = alloc(8192 * 4);
        sc.qsa_k      = alloc(512 * 4);
        sc.qsa_v      = alloc(512 * 4);
        sc.qsa_o      = alloc(4096 * 4);
        sc.qsa_part   = alloc(16 * 16 * 260 * 4);
        sc.idx_iqk    = alloc(640 * 4);
        sc.idx_qi     = alloc(512 * 4);
        sc.idx_sel    = alloc(4 * 2052 * 4);  // 4-token verify batch: one 2052-vector per token
        sc.eid        = alloc(8 * 4);
        sc.wt         = alloc(9 * 4);
        sc.slot_addrs    = alloc(8 * 32);
        sc.eid_slots     = alloc(8 * 8);
        sc.router_logits = alloc(256 * 4);
        sc.xh_gu      = alloc(16 * 2048 * 4);
        sc.gu_raw     = alloc(16 * 512 * 4);
        sc.xh_d       = alloc(8 * 512 * 4);
        sc.d_raw      = alloc(8 * 2048 * 4);
        sc.sh_g       = alloc(512 * 4);
        sc.sh_u       = alloc(512 * 4);
        sc.sh_act     = alloc(512 * 4);
        sc.sh_out     = alloc(2048 * 4);
        sc.lin_xt        = alloc(8192 * 4);
        sc.lin_xt2       = alloc(8192 * 4);
        sc.lin_xt3       = alloc(8192 * 4);
        sc.lin_xt4       = alloc(2048 * 4);
        sc.lin_yt        = alloc(VOCAB * 4);
        sc.lin_yt2       = alloc(32768 * 4);
        sc.lin_yt3       = alloc(32768 * 4);
        sc.lin_yt4       = alloc(4096 * 4);
        sc.logits        = alloc(VOCAB * 4);
        sc.argmax_out    = alloc(4096);
        sc.pos_u32       = alloc(16);
        sc.rope_pos      = alloc(4 * 16);
        sc.mtp_hyper     = alloc(8192 * 4);
        sc.mtp_emb       = alloc(2048 * 4);
        sc.mtp_emb_n     = alloc(2048 * 4);
        sc.mtp_fc_e      = alloc(2048 * 4);
        sc.mtp_fc_h      = alloc(8192 * 4);
        sc.mtp_pos_u32   = alloc(16);
        sc.mtp_rope_pos  = alloc(16);
        sc.total_bytes = off;
        scratch_buf = alloc_gpu(off);

        // Allocate prefill matrix-matrix scratch buffer for up to pf_max_nb tokens
        pf_max_nb = std::clamp<uint32_t>(opt.prefill_chunk, 16u, 512u);
        size_t poff = 0;
        auto palloc = [&](size_t bytes) -> uint64_t {
            poff = (poff + 255u) & ~size_t(255u);
            uint64_t p = poff;
            poff += bytes;
            return p;
        };
        const size_t B = pf_max_nb;
        pf.hyper         = palloc(B * 8192 * 4);
        pf.x_norm        = palloc(B * 8192 * 4);
        pf.hc_z          = palloc(B * 256 * 4);
        pf.hc_inj        = palloc(B * 4 * 4);
        pf.x_in          = palloc(B * 2048 * 4);
        pf.block_out     = palloc(B * 2048 * 4);
        pf.ng_emb        = palloc(B * 2048 * 4);
        pf.qkv           = palloc(B * 8192 * 4);
        pf.gdn_z         = palloc(B * 4096 * 4);
        pf.gdn_o         = palloc(B * 4096 * 4);
        pf.qsa_k         = palloc(B * 512 * 4);
        pf.qsa_v         = palloc(B * 512 * 4);
        pf.idx_iqk       = palloc(B * 640 * 4);
        pf.idx_qi        = palloc(B * 512 * 4);
        pf.idx_sel       = palloc(B * 2052ull * 4ull);  // per-QSA-layer sel regions
        pf.ple_v         = palloc(B * 2048 * 4);
        pf.ple_gv        = palloc(B * 8192 * 4);
        pf.ple_gvn       = palloc(B * 8192 * 4);
        pf.eid           = palloc(B * 8 * 4);
        pf.wt            = palloc(B * 9 * 4);
        pf.router_logits = palloc(B * 256 * 4);
        pf.moe_ents      = palloc((256 + B * 8 / 16 + 16) * sizeof(XlEnt));
        pf.moe_plist     = palloc(B * 8 * 4);
        pf.eid_slots     = palloc(B * 8 * 8);
        pf.exp_lut       = palloc(256 * 8);
        pf.xh_gu         = palloc(2 * B * 8 * 2048 * 4);
        pf.gu_raw        = palloc(2 * B * 8 * 512 * 4);
        pf.xh_d          = palloc(B * 8 * 512 * 4);
        pf.sh_g          = palloc(B * 512 * 4);
        pf.sh_u          = palloc(B * 512 * 4);
        pf.sh_act        = palloc(B * 512 * 4);
        pf.sh_out        = palloc(B * 2048 * 4);
        pf.lin_xt        = palloc(B * 8192 * 4);
        pf.lin_xt2       = palloc(B * 4096 * 4);
        pf.lin_xt3       = palloc(B * 2048 * 4);
        pf.lin_xt4       = palloc(B * 2048 * 4);
        pf.lin_yt        = palloc(B * 8192 * 4);
        pf.lin_yt2       = palloc(B * 4096 * 4);
        pf.lin_yt3       = palloc(B * 512 * 4);
        pf.lin_yt4       = palloc(B * 640 * 4);
        pf.pos_u32       = palloc(16);
        pf.rope_pos      = palloc(B * 16);
        pf.dense_plist   = palloc(4 * B * 4);
        pf.dense_ents_full = palloc(2048 * sizeof(XlEnt));
        pf.dense_ents_dyn  = palloc(2048 * sizeof(XlEnt));
        if (opt.mtp) {
            pf.mtp_hyper = palloc(B * 8192 * 4);
            pf.mtp_emb   = palloc(B * 2048 * 4);
            pf.mtp_emb_n = palloc(B * 2048 * 4);
            pf.mtp_fc_e  = palloc(B * 2048 * 4);
            pf.mtp_fc_h  = palloc(B * 8192 * 4);
        }
        pf.total_bytes = poff;
        pf_buf = alloc_gpu(poff);
        auto* dp = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(pf_buf.map) + pf.dense_plist);
        for (uint32_t i = 0; i < 4u * pf_max_nb; ++i) dp[i] = i;
        const uint64_t n_qsa_l_all = opt.mtp ? 11ull : 10ull;
        uint64_t usable_b = 0;
        if (opt.max_ctx == 0 || !opt.kv_store.empty()) {
            // Drop file caches (matching flash_engine.hpp) and include TTM GPUReclaim pool in auto-sized GDDR6 budget
            if (FILE* f = std::fopen("/proc/sys/vm/drop_caches", "w")) { std::fputs("3\n", f); std::fclose(f); }
            const uint64_t mem_avail_kib = meminfo_kib("MemAvailable:");
            const uint64_t gpu_recl_kib  = meminfo_kib("GPUReclaim:");
            const uint64_t cma_kib       = meminfo_kib("CmaFree:");
            const uint64_t avail_kib     = mem_avail_kib + gpu_recl_kib;
            const uint64_t res_kib       = 384ull * 1024ull;
            usable_b = (avail_kib > cma_kib + res_kib) ? ((avail_kib - cma_kib - res_kib) * 1024ull) : 0ull;
        }
        if (opt.kv_store.empty()) {
            if (opt.max_ctx == 0) {
                const uint64_t idx_per_tok = opt.sparse_idx ? (n_qsa_l_all * 33ull + 16ull) : 0ull;
                const uint64_t kv_per_tok  = n_qsa_l_all * kv_pos_bytes() + idx_per_tok;
                uint32_t auto_ctx          = uint32_t((usable_b / kv_per_tok) & ~1023ull);
                opt.max_ctx                = std::clamp<uint32_t>(auto_ctx, 4096u, 524288u);
                std::fprintf(stderr, "[qwen4] auto max_ctx=%u (kv=%u-bit %llu B/pos/L, sparse=%d, MemAvailable+GPUReclaim - 256 MiB reserve = %.0f MiB usable)\n",
                             opt.max_ctx, opt.kv_bits, (unsigned long long)kv_pos_bytes(), opt.sparse_idx ? 1 : 0, double(usable_b) / (1 << 20));
            }
            res_ctx = opt.max_ctx;
        } else {
            // NVMe spill: max_ctx = logical context (up to 1M, NVMe-backed), res_ctx = RAM-resident window
            const uint32_t LOGICAL = 1u << 20;
            opt.max_ctx = std::clamp<uint32_t>(opt.max_ctx == 0 ? LOGICAL : opt.max_ctx, 4096u, LOGICAL);
            const uint64_t max_blk   = uint64_t(opt.max_ctx) / 4u;
            const uint64_t idx_bytes = opt.sparse_idx ? (n_qsa_l_all * (max_blk * 132ull + 1024ull * 256ull) + 16ull * max_blk * 4ull) : 0ull;
            const uint64_t kv_tok    = n_qsa_l_all * kv_pos_bytes();
            uint64_t rem = (usable_b > idx_bytes + kv_tok * 4096ull) ? (usable_b - idx_bytes) : 0ull;
            uint32_t win = uint32_t((rem / kv_tok) & ~1023ull);
            res_ctx = std::clamp<uint32_t>(win, 4096u, opt.max_ctx);
            if (const char* rc = std::getenv("QWEN4_RES_CTX_CAP")) {
                uint32_t cap = uint32_t(std::strtoul(rc, nullptr, 10)) & ~1023u;
                if (cap >= 4096u && cap < res_ctx) res_ctx = cap;
            }
            std::fprintf(stderr, "[qwen4] kv-store %s: max_ctx=%u (logical, NVMe-backed), res_ctx=%u (RAM window), kv=%u-bit, idx pool=%.0f MiB, %.0f MiB usable\n",
                         opt.kv_store.c_str(), opt.max_ctx, res_ctx, opt.kv_bits, double(idx_bytes) / (1 << 20), double(usable_b) / (1 << 20));
        }
        qsa_kv_buf = alloc_gpu(10ull * uint64_t(res_ctx) * kv_pos_bytes());
        if (opt.mtp) mtp_kv_buf = alloc_gpu(uint64_t(res_ctx) * kv_pos_bytes());
        if (opt.sparse_idx) {
            const uint64_t n_qsa_l = opt.mtp ? 11ull : 10ull;
            idx_rk_buf  = alloc_gpu(4ull * n_qsa_l * 1024ull * 256ull);
            idx_rk_pos_buf = alloc_gpu(4ull * n_qsa_l * 1024ull * 16ull);
            idx_pk_buf  = alloc_gpu(n_qsa_l * uint64_t(idx_max_blocks()) * 132ull);
            idx_scr_buf = alloc_gpu(16ull * uint64_t(idx_max_blocks()) * 4ull);
            idx_bmp_buf = alloc_gpu(n_qsa_l * uint64_t(idx_bmp_words()) * 4ull);
            if (idx_bmp_buf.map) std::memset(idx_bmp_buf.map, 0, idx_bmp_buf.size);
        }
        if (!opt.kv_store.empty()) {
            kv_map_buf = alloc_gpu(uint64_t(idx_max_blocks()) * 4ull);
            kv_spill.init(opt.kv_store + "/spill.bin", opt.max_ctx, res_ctx, 10u + (opt.mtp ? 1u : 0u), kv_pos_bytes(),
                          (uint32_t*)kv_map_buf.map, (uint8_t*)qsa_kv_buf.map,
                          opt.mtp ? (uint8_t*)mtp_kv_buf.map : nullptr);
            const std::string fp = opt.prefix + "-kv" + std::to_string(opt.kv_bits) + (opt.mtp ? "m1" : "m0") + (opt.sparse_idx ? "s" : "d");
            sess.open(opt.kv_store, fp, opt.kv_store_gb);
        }
        slot_ctx = kv_spill.active
            ? std::max<uint32_t>(1024u, (opt.max_ctx / 4u) & ~1023u)
            : std::max<uint32_t>(1024u, (res_ctx / 4u) & ~1023u);
        std::fprintf(stderr, "[qwen4] state+scratch allocated: KV=%.1f MiB (max_ctx=%u, %u-bit), IDX=%.1f MiB (sparse=%d), GDN=251.5 MiB, scratch=%.2f MiB, pf=%.2f MiB (chunk=%u), VRAM carve=%.1f MiB\n",
                     double(qsa_kv_buf.size + mtp_kv_buf.size) / (1 << 20), opt.max_ctx, opt.kv_bits,
                     double(idx_rk_buf.size + idx_pk_buf.size + idx_scr_buf.size) / (1 << 20), opt.sparse_idx ? 1 : 0,
                     double(off) / (1 << 20), double(poff) / (1 << 20), pf_max_nb, double(vram_used_bytes) / (1 << 20));
    }
};

}  // namespace ps5lm::qwen4
