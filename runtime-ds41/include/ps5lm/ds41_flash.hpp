// ds41_flash.hpp -- Custom Vulkan compute engine for DeepSeek-V4.1-Flash-1214 on the PS5 (GFX1013, RADV).
//
// The forward mirrors the validated reference port (_work/ds4b/ds4-dfm-rs: ds4_ds41_forward.inc + cuda/ds41_*.cuh)
// operation for operation, including every bf16 rounding point:
//   embed (Q4_K, CPU row fetch) -> expand to 4 mHC lanes -> 40 x layer -> hc_pre(pre_mix) -> norm -> Q4_K head.
//   layer: [Engram on L1/L14] -> hc_half(attn) -> attention -> hc_post -> hc_half(ffn) -> MoE -> hc_post
//   hc_half: mix (F32 [24 x 20480] GEMV, rms-scaled) -> fused (sigmoid pre/post, 20-iter Sinkhorn comb,
//            x = bf16(sum pre_in . hc) with the PREVIOUS half's pre, xn = bf16(norm(x))) -> swap pre/pre_mix.
//   attention: q = rope(bf16(q_b(norm(bf16(q_a(xn)))))); kv = fp8q(rope(norm(bf16(wkv(xn))))) -> window rows;
//              ratio-2 layers (L2..19) / ratio-1 (L20..39): compressor -> CKV/IDXK packs on the KV-source layers
//              (2, 8, 14, 20), lightning indexer top-512 on the index sources (2, 8, 14, 20, 24, 28, 32, 36);
//              sparse attention (window 128 + top-k compressed rows, V = K, sink in the denominator) ->
//              inverse rope -> grouped wo_a (8 x 4096->1024) -> wo_b (8192->5120).
//   MoE: router (BF16 gate, sqrt(softplus), +exp_probs_b for selection, top-6, w = p/sum*1.5) ->
//        routed hVQ DQV3 experts (streamed from NVMe, io_uring O_DIRECT into a udmabuf slab) + shared Q4_K
//        expert -> y = bf16(sum_k w_k part_k + shared).
//   Abliteration (rank 2, mrfakename): y -= s (Q Q^T) y on attn_output_b and ffn_down_shexp outputs, runtime toggle.
//
// Memory: the trunk is loaded without mtp.* (DSpark towers, not run here) and without token_embd (rows are read
// from the file per token); the expert pool is sized from MemAvailable after the trunk is resident, minus a reserve
// for the front-end and the OS -- the pool never pins past what the kernel reports free (an over-pinned pool once
// hung the console).
#pragma once

#include "ps5lm/vk.hpp"
#include "ps5lm/platform.hpp"
#include "ps5lm/expert_streamer.hpp"
#include "ps5lm/ds41_engram.hpp"
#include "ps5lm/ds41_dspark.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include <thread>
#include <deque>

namespace ps5lm::ds41 {

struct EngineOpts {
    std::string model_dir;
    std::string shader_dir;
    uint32_t    max_ctx      = 1048576u;   // config.json max_position_embeddings (the card's 1M context)
    double      pool_gib     = 0.0;    // > 0: upper bound for the expert pool; the pool is always capped by MemAvailable
    uint32_t    reserve_mib  = 384u;   // left free after the pool (plan budget: 384 MiB OS reserve)
    std::string lowmem_dev   = "/dev/ps5lowmem";   // CPU-only reserved RAM: token_embd rows + the expert L2 tier
    uint32_t    tier_threads = 4u, tier_window = 64u;
    bool        ced          = true;   // encoder-only prefill for every 2048-token chunk but the last (reference CED)
    uint32_t    pf_tokens    = 4096u;  // wide prefill: tokens per layer-major pass (scratch from retired pool slots)
    unsigned    engram_threads = 16u;
    float       route_bias   = 0.35f;
    std::string ablit        = "auto"; // "auto", "on", "off", or file path
    float       ablit_scale  = 0.0f;   // 0 = Stock, 1 = Uncensored
    std::string dspark       = "auto";
    bool        use_engram   = true;
    bool        use_lowmem   = true;
    bool        verbose      = false;
};

struct STTensor {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t offset = 0;   // relative to data_start
    uint64_t nbytes = 0;
};

inline std::unordered_map<std::string, STTensor> parse_safetensors_header(const std::string& path, uint64_t& data_start) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("cannot open safetensors: " + path);
    uint64_t hlen = 0;
    f.read(reinterpret_cast<char*>(&hlen), 8);
    if (!f || hlen == 0 || hlen > (128ull << 20)) throw std::runtime_error("invalid safetensors header: " + path);
    std::string hdr(hlen, '\0');
    f.read(hdr.data(), std::streamsize(hlen));
    data_start = 8ull + hlen;
    std::unordered_map<std::string, STTensor> out;
    size_t pos = 0;
    auto skip_ws = [&]() { while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == '\n' || hdr[pos] == '\r' || hdr[pos] == '\t')) ++pos; };
    auto read_str = [&]() -> std::string {
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] != '"') return "";
        ++pos;
        std::string s;
        while (pos < hdr.size() && hdr[pos] != '"') { if (hdr[pos] == '\\' && pos + 1 < hdr.size()) ++pos; s.push_back(hdr[pos++]); }
        if (pos < hdr.size()) ++pos;
        return s;
    };
    auto read_u64 = [&]() -> uint64_t {
        skip_ws();
        uint64_t v = 0;
        while (pos < hdr.size() && hdr[pos] >= '0' && hdr[pos] <= '9') v = v * 10ull + uint64_t(hdr[pos++] - '0');
        return v;
    };
    auto skip_val = [&]() {
        skip_ws();
        if (pos >= hdr.size()) return;
        if (hdr[pos] == '"') { read_str(); return; }
        if (hdr[pos] == '{' || hdr[pos] == '[') {
            char open = hdr[pos], close = (open == '{') ? '}' : ']';
            int depth = 0;
            bool in_s = false;
            while (pos < hdr.size()) {
                char c = hdr[pos++];
                if (c == '\\' && in_s) { ++pos; continue; }
                if (c == '"') in_s = !in_s;
                else if (!in_s && c == open) ++depth;
                else if (!in_s && c == close && --depth == 0) break;
            }
            return;
        }
        while (pos < hdr.size() && hdr[pos] != ',' && hdr[pos] != '}' && hdr[pos] != ']') ++pos;
    };
    skip_ws();
    if (pos < hdr.size() && hdr[pos] == '{') ++pos;
    while (pos < hdr.size()) {
        skip_ws();
        if (pos >= hdr.size() || hdr[pos] == '}') break;
        if (hdr[pos] == ',') { ++pos; continue; }
        std::string name = read_str();
        skip_ws(); if (pos < hdr.size() && hdr[pos] == ':') ++pos;
        skip_ws();
        if (name == "__metadata__" || pos >= hdr.size() || hdr[pos] != '{') { skip_val(); continue; }
        ++pos;
        STTensor t;
        while (pos < hdr.size()) {
            skip_ws();
            if (pos >= hdr.size() || hdr[pos] == '}') { ++pos; break; }
            if (hdr[pos] == ',') { ++pos; continue; }
            std::string k = read_str();
            skip_ws(); if (pos < hdr.size() && hdr[pos] == ':') ++pos;
            skip_ws();
            if (k == "dtype") t.dtype = read_str();
            else if (k == "shape") {
                if (pos < hdr.size() && hdr[pos] == '[') ++pos;
                while (pos < hdr.size()) {
                    skip_ws();
                    if (hdr[pos] == ']') { ++pos; break; }
                    if (hdr[pos] == ',') { ++pos; continue; }
                    t.shape.push_back(read_u64());
                }
            } else if (k == "data_offsets") {
                if (pos < hdr.size() && hdr[pos] == '[') ++pos;
                uint64_t a = read_u64();
                skip_ws(); if (pos < hdr.size() && hdr[pos] == ',') ++pos;
                uint64_t b = read_u64();
                skip_ws(); if (pos < hdr.size() && hdr[pos] == ']') ++pos;
                t.offset = a;
                t.nbytes = (b > a) ? (b - a) : 0;
            } else skip_val();
        }
        out.emplace(std::move(name), std::move(t));
    }
    return out;
}

// ---- push-constant layouts (must match shaders/ds41_*.comp, scalar layout) ----
struct PC_Dense { uint64_t w, x, y, wgs; uint32_t M, K, nb, xs, ys, xg, yg, flags; };
struct PC_HC    { uint64_t p[11]; uint32_t mode, E, iters, pad; float rms_eps, hc_eps; };
struct PC_Misc  { uint64_t a, b, c; uint32_t mode, n, dim, pad; float eps, scale, s0, s1; };
struct PC_KV    { uint64_t a, b, freq; uint32_t mode, rows, dim, n_head, n_rot, kind, inverse, pos_base, pos_mul, g_base, window, pad; };
struct PC_Attn  { uint64_t q, win, ckv, idx, sink, o; uint32_t pos0, window, ng, topk, n_head, p0, p1, p2; float scale; };
struct PC_Index { uint64_t a, b, c, d, e; uint32_t mode, T, pos0, ratio, ng, cap, dim, kcap; };
struct PC_Router{ uint64_t x, w, bias, res_bits, out_ids, out_wts; uint32_t n_exp, H, topk, nb; float route_bias, scale; };
struct PC_HVQ   { uint64_t cb, pairs, x, y; uint32_t rows, cols, n_pairs, off_a, off_b, K, p0, p1; float clamp_lim; };
struct PC_MoE   { uint64_t a, b, c, d; uint32_t mode, n, K, E; float lim; };
struct PC_Engram{ uint64_t a, b, c, d; uint32_t mode, E, n_rows, pad; float eps; };
struct PC_HVQG  { uint64_t cb, ex, pairs, x, y; uint32_t rows, cols, off_a, off_b, K, pad; float clamp_lim; };

class DS41FlashEngine {
public:
    // Model geometry (config.json of deepseek-ai/DeepSeek-V4.1-Flash-1214, text_config).
    static constexpr uint32_t N_LAYERS = 40u, E = 5120u, NH = 64u, HD = 512u, N_ROT = 64u;
    static constexpr uint32_t Q_LORA = 1280u, O_LORA = 1024u, O_GROUPS = 8u, SWA = 128u;
    static constexpr uint32_t IH = 32u, IK = 128u, ITOPK = 512u;
    static constexpr uint32_t N_EXPERTS = 384u, TOP_K = 6u, FF = 2304u, VOCAB_SIZE = 129280u;
    static constexpr uint32_t N_HC = 4u, MIX = 24u, SINKHORN = 20u;
    static constexpr float RMS_EPS = 1e-20f, HC_EPS = 1e-6f, SWIGLU_LIM = 10.0f, ROUTE_SCALE = 1.5f;
    static constexpr uint32_t MAX_NB = 8u;   // tokens per forward block (decode / verify)
    static constexpr uint32_t PF_T = 256u;   // wide prefill: attention tile rows (window rings hold SWA + PF_T rows)
    static constexpr uint32_t ENGRAM_COLS = 24u, ENGRAM_HD = 256u, ENGRAM_IN = ENGRAM_COLS * ENGRAM_HD;   // 6144
    static constexpr uint32_t ENGRAM_OUT = (N_HC + 1u) * E;                                              // 25600
    // C2 candidate blocks (config: candidate_source_layer_id 20, candidate_topk_blocks 2048, candidate_block_size 8)
    static constexpr uint32_t CAND_SRC = 20u, CAND_TOPK = 2048u, CAND_BS = 8u;
    static constexpr uint32_t MTP_TOWERS = 3u, MTP_EXPERTS = 128u, MTP_TOPK = 3u, MTP_BLOCK = 5u;
    static constexpr uint32_t MTP_NOISE_ID = 128799u, MTP_MARKOV_RANK = 256u, MTP_TARGET_FIRST = 37u;
    static constexpr uint32_t MTP_CACHE_SLOTS = 32u;
    static constexpr uint32_t PF_CHUNK = 2048u;   // reference DS4_V41_CHUNK: the prefill chunk the CED split follows
    static constexpr uint64_t VRAM_MARGIN = 48ull << 20;   // carve left to RADV internals (glm_flash.hpp Dev)

    static uint32_t ratio_of(uint32_t l) { return l < 2u ? 0u : (l < 20u ? 2u : 1u); }   // compress_ratios
    static int kv_src_of(uint32_t l) { return l < 2u ? -1 : l < 8u ? 2 : l < 14u ? 8 : l < 20u ? 14 : 20; }
    static bool is_kv_src(uint32_t l) { return l == 2u || l == 8u || l == 14u || l == 20u; }
    static bool is_idx_src(uint32_t l) { return is_kv_src(l) || l == 24u || l == 28u || l == 32u || l == 36u; }
    static int src_slot(uint32_t l) { return l == 2u ? 0 : l == 8u ? 1 : l == 14u ? 2 : l == 20u ? 3 : -1; }

    EngineOpts opt;
    vk::Ctx    ctx;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence         fence = VK_NULL_HANDLE;

    // Public state used by the front-end.
    EngramStreamer engram;
    bool     dspark_on = false;
    uint32_t ablit_layers = N_LAYERS;
    uint64_t dec_hits = 0, dec_misses = 0, l2_hits = 0;
    double   t_io = 0.0, t_gpu = 0.0;
    double   resident_gib = 0.0;

    explicit DS41FlashEngine(const EngineOpts& o) : opt(o) {
        if (opt.max_ctx < 256u) opt.max_ctx = 256u;
        vk::Ctx::g_barrier_host = false;
        cb = ctx.cmd();
        fence = ctx.fence();
        ttm_drain("start");
        load_pipelines();
        init_state();        // small state first: it lives in the VRAM carve, the large KV caches in GTT
        load_codebooks();
        load_ablit();
        open_lowmem();
        want_dspark_ = check_dspark_available();
        load_trunk();        // fills what is left of the carve, then GTT
        open_expert_pack();
        if (want_dspark_) init_dspark();
        if (opt.use_engram) {
            if (engram.open(opt.model_dir + "/ds41_engram_meta.bin", opt.model_dir + "/ds41_engram_mxfp4.bin"))
                std::fprintf(stderr, "[ds41] Engram MXFP4 active\n");
            else
                std::fprintf(stderr, "[ds41] Engram sidecar not found; running without Engram\n");
        }
        alloc_pool();
        enable_tier();
        plan_arena();
        resident_gib = double(trunk_buf.size + trunk_vram_.size + cb_buf.size + state_bytes_ + pool_bytes_ + mtp_cache_.size + mtp_cb_buf_.size) / double(1ull << 30);
        std::fprintf(stderr, "[ds41] Ready: max_ctx=%u trunk=%.2f GiB (%.0f MiB in the VRAM carve) state=%.0f MiB pool=%.2f GiB (%u slots, %s) "
                     "lowmem: embd=%.0f MiB tier=%.0f MiB resident=%.2f GiB ablit=%s dspark=%d engram=%d\n",
                     opt.max_ctx, double(trunk_buf.size + trunk_vram_.size) / double(1ull << 30), double(trunk_vram_.size) / double(1ull << 20),
                     double(state_bytes_) / double(1ull << 20), double(pool_bytes_) / double(1ull << 30),
                     n_slots_, udmabuf_ ? "udmabuf" : "host-import", double(embd_map_bytes_) / double(1ull << 20),
                     double(tier_bytes_) / double(1ull << 20), resident_gib,
                     ablit_avail_ ? (ablit_sc_ > 0.0f ? "on" : "ready") : "none", dspark_on ? 1 : 0, engram.active() ? 1 : 0);
    }

    ~DS41FlashEngine() {
        vkDeviceWaitIdle(ctx.dev);
        streamer_.reset();
        if (qp_) vkDestroyQueryPool(ctx.dev, qp_, nullptr);
        if (fence) vkDestroyFence(ctx.dev, fence, nullptr);
        if (udmabuf_) platform::unmap(slab_);
        else if (slab_ptr_) ::munmap(slab_ptr_, pool_bytes_);
        if (embd_fd_ >= 0) ::close(embd_fd_);
        if (embd_map_) ::munmap(embd_map_, embd_map_bytes_);
        if (lowmem_fd_ >= 0) ::close(lowmem_fd_);
    }

    uint32_t max_ctx() const { return opt.max_ctx; }
    uint32_t vocab()   const { return VOCAB_SIZE; }
    uint32_t seq_pos() const { return pos_; }
    bool  ablit_available() const { return ablit_avail_; }
    bool  ablit_enabled()   const { return ablit_avail_ && ablit_sc_ > 0.0f; }
    float ablit_scale()     const { return ablit_sc_; }
    void  set_ablit(float s) { ablit_sc_ = ablit_avail_ ? std::clamp(s, 0.0f, 2.0f) : 0.0f; }

    // New sequence: the window rings, compressor pending rows and caches restart at position 0.
    void reset() {
        pos_ = 0;
        win_from_.fill(0u);
        engram.reset();
        mainh_end_ = -1;
        mtp_win_end_ = -1;
        mtp_win_len_ = 0u;
        snap_on_ = false;
    }

    // Speculative verification snapshot/rollback: save the window rows about to be overwritten by nb tokens,
    // and capture pre-pool compressor inputs during forward_tokens so partial acceptance restores exact state.
    void spec_snapshot(uint32_t nb) {
        if (!dspark_on || nb == 0u || nb > MAX_NB) return;
        snap_pos0_ = pos_;
        snap_nb_ = nb;
        snap_on_ = true;
        vk::Ctx::begin(cb);
        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            PC_KV pc{};
            pc.a = win_[l].addr; pc.b = snap_win_[l].addr; pc.mode = 4u; pc.dim = HD;
            pc.pos_base = snap_pos0_; pc.g_base = 0u; pc.window = SWA; pc.inverse = 0u;
            vk::Ctx::dispatch(cb, p_kv_, &pc, nb);
        }
        B(cb);
        vk::Ctx::end(cb);
        submit_wait();
    }

    void spec_rollback(uint32_t keep) {
        if (!snap_on_) return;
        snap_on_ = false;
        const uint32_t drop = (keep < snap_nb_) ? (snap_nb_ - keep) : 0u;
        const uint32_t pos_new = snap_pos0_ + keep;
        if (drop > 0u) {
            vk::Ctx::begin(cb);
            for (uint32_t l = 0; l < N_LAYERS; ++l) {
                PC_KV pc{};
                pc.a = win_[l].addr; pc.b = snap_win_[l].addr; pc.mode = 4u; pc.dim = HD;
                pc.pos_base = snap_pos0_; pc.g_base = keep; pc.window = SWA; pc.inverse = 1u;
                vk::Ctx::dispatch(cb, p_kv_, &pc, drop);
            }
            for (uint32_t s = 0; s < 3u; ++s) {
                if (pos_new % 2u == 1u) {
                    const uint32_t idx = (snap_pos0_ % 2u) + keep - 1u;
                    copy(cb, snap_cpre_kv_[s].addr + uint64_t(idx) * HD * 4u, cpend_kv_[s].addr, HD);
                    copy(cb, snap_cpre_sc_[s].addr + uint64_t(idx) * HD * 4u, cpend_sc_[s].addr, HD);
                }
            }
            B(cb);
            vk::Ctx::end(cb);
            submit_wait();
            engram.truncate(pos_new);
        }
        pos_ = pos_new;
        mainh_end_ = int64_t(pos_new) - 1;
    }

    // Run one DSpark 3-stage MTP draft round from confirmed token `tok` at position `pos_`,
    // writing MTP_BLOCK draft token IDs to out_ids[0..MTP_BLOCK-1] and confidence logits to out_conf[0..MTP_BLOCK-1].
    bool dspark_draft(uint32_t tok, uint32_t* out_ids, float* out_conf) {
        if (!dspark_on || pos_ == 0u) return false;
        const uint32_t pos_main = pos_ - 1u;
        if (mainh_end_ != int64_t(pos_main)) return false;
        int64_t first = mtp_win_end_ + 1;
        if (int64_t(pos_main) - first + 1 > int64_t(SWA)) first = int64_t(pos_main) - int64_t(SWA) + 1;
        if (first < 0) first = 0;
        const uint32_t rows = uint32_t(int64_t(pos_main) - first + 1);
        if (rows > 0u) {
            vk::Ctx::begin(cb);
            PC_Misc rg{mainh_.addr, mtp_mainh_lin_.addr, 0, 6u, uint32_t(first % int64_t(SWA)), 3u * E, SWA, 0.0f, 1.0f, 0.0f, 0.0f};
            vk::Ctx::dispatch(cb, p_misc_, &rg, (3u * E) / 256u, rows);
            B(cb);
            dense(cb, p_fp8_, A("mtp.main_proj.weight"), mtp_mainh_lin_.addr, mtp_mainx_raw_.addr, E, 3u * E, true, 1u, 0, 0u, 0u, 3u * E, E, rows);
            B(cb);
            rmsnorm(cb, mtp_mainx_raw_.addr, A("mtp.main_norm.weight"), mtp_mainx_.addr, rows, E);
            B(cb);
            for (uint32_t t = 0; t < MTP_TOWERS; ++t) {
                const VkDeviceAddress stage = mtp_win_[t].addr + uint64_t(SWA) * HD * 4u;
                dense(cb, p_fp8_, M(t, "attn_kv.weight"), mtp_mainx_.addr, mtp_kv_.addr, HD, E, true, 1u, 0, 0u, 0u, E, HD, rows);
                B(cb);
                rmsnorm(cb, mtp_kv_.addr, M(t, "attn_kv_a_norm.weight"), stage, rows, HD);
                B(cb);
                rope(cb, stage, rows, 1u, HD, 0u, uint32_t(first), 1u, false);
                B(cb);
                act_quant(cb, stage, rows, HD, 0u);
                B(cb);
                PC_KV sh{};
                sh.a = mtp_win_[t].addr; sh.mode = 5u; sh.rows = rows; sh.dim = HD; sh.pos_base = mtp_win_len_; sh.window = SWA;
                vk::Ctx::dispatch(cb, p_kv_, &sh, 1u);
                B(cb);
            }
            vk::Ctx::end(cb);
            submit_wait();
            mtp_win_len_ = std::min(SWA, mtp_win_len_ + rows);
            mtp_win_end_ = int64_t(pos_main);
        }
        const uint32_t B_tok = MTP_BLOCK;
        uint32_t btoks[MTP_BLOCK];
        btoks[0] = tok;
        for (uint32_t i = 1; i < B_tok; ++i) btoks[i] = MTP_NOISE_ID;
        embed_rows(btoks, B_tok);
        T_ = B_tok;
        pos0_ = pos_;
        pre_a_ = &pre_buf_[0];
        pre_b_ = &pre_buf_[1];
        hc_a_ = &hc_buf_[0];
        hc_b_ = &hc_buf_[1];
        {
            float* pm = pre_b_->as<float>();
            std::memset(pm, 0, size_t(B_tok) * N_HC * sizeof(float));
            for (uint32_t i = 0; i < B_tok; ++i) pm[i * N_HC] = 1.0f;
        }
        mtp_ids_.as<uint32_t>()[0] = tok;
        vk::Ctx::begin(cb);
        {
            PC_HC pc{}; pc.mode = 4u; pc.E = E; pc.p[0] = hc_a_->addr; pc.p[1] = x_in_.addr;
            vk::Ctx::dispatch(cb, p_hc_, &pc, E / 256u, B_tok);
            B(cb);
        }
        record_mtp_attn_and_router(cb, 0u);
        vk::Ctx::end(cb);
        submit_wait();
        for (uint32_t t = 0; t < MTP_TOWERS; ++t) {
            stream_mtp_experts(t);
            vk::Ctx::begin(cb);
            record_mtp_moe(cb, t);
            if (t + 1u < MTP_TOWERS) {
                record_mtp_attn_and_router(cb, t + 1u);
            } else {
                PC_HC hp{}; hp.mode = 3u; hp.E = E; hp.p[0] = mtp_h_.addr; hp.p[1] = hc_a_->addr; hp.p[2] = pre_b_->addr;
                vk::Ctx::dispatch(cb, p_hc_, &hp, E / 256u, B_tok);
                B(cb);
                rmsnorm(cb, mtp_h_.addr, A("mtp.out_norm.weight"), xn_.addr, B_tok, E);
                B(cb);
                dense(cb, p_q4k_, A("output.weight"), xn_.addr, logits_.addr, VOCAB_SIZE, E, false);
                B(cb);
                const uint32_t R = MTP_MARKOV_RANK;
                for (uint32_t i = 0; i < B_tok; ++i) {
                    const VkDeviceAddress me = mtp_mk_embed_.addr + uint64_t(i) * R * 4u;
                    const VkDeviceAddress lg = logits_.addr + uint64_t(i) * VOCAB_SIZE * 4u;
                    PC_Misc gr{A("mtp.markov_embd.weight"), me, mtp_ids_.addr, 8u, 0u, R, i, 0.0f, 1.0f, 0.0f, 0.0f};
                    vk::Ctx::dispatch(cb, p_misc_, &gr, (R + 255u) / 256u);
                    B(cb);
                    dense(cb, p_bf16_, A("mtp.markov_head.weight"), me, mtp_mk_bias_.addr, VOCAB_SIZE, R, false, 1u, 0, 0u, 0u, R, VOCAB_SIZE, 1u);
                    B(cb);
                    PC_Misc ad{lg, mtp_mk_bias_.addr, lg, 7u, VOCAB_SIZE, 0u, 0u, 0.0f, 1.0f, 0.0f, 0.0f};
                    vk::Ctx::dispatch(cb, p_misc_, &ad, (VOCAB_SIZE + 255u) / 256u);
                    B(cb);
                    PC_Misc a1{lg, amax_v_.addr, amax_i_.addr, 2u, VOCAB_SIZE, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
                    vk::Ctx::dispatch(cb, p_misc_, &a1, 256u, 1u);
                    B(cb);
                    PC_Misc a2{amax_v_.addr, amax_i_.addr, mtp_ids_.addr + uint64_t(i + 1u) * 4u, 3u, 256u, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
                    vk::Ctx::dispatch(cb, p_misc_, &a2, 1u, 1u);
                    B(cb);
                }
                for (uint32_t i = 0; i < B_tok; ++i) {
                    const VkDeviceAddress ci = mtp_conf_in_.addr + uint64_t(i) * (E + R) * 4u;
                    copy(cb, mtp_h_.addr + uint64_t(i) * E * 4u, ci, E);
                    copy(cb, mtp_mk_embed_.addr + uint64_t(i) * R * 4u, ci + uint64_t(E) * 4u, R);
                }
                B(cb);
                dense(cb, p_bf16_, A("mtp.confidence.weight"), mtp_conf_in_.addr, mtp_conf_.addr, 1u, E + R, false, 1u, 0, 0u, 0u, E + R, 1u, B_tok);
                B(cb);
            }
            vk::Ctx::end(cb);
            submit_wait();
        }
        const uint32_t* ids_out = mtp_ids_.as<const uint32_t>();
        const float* conf_out = mtp_conf_.as<const float>();
        for (uint32_t i = 0; i < B_tok; ++i) {
            out_ids[i] = ids_out[i + 1u];
            out_conf[i] = conf_out[i];
        }
        return true;
    }

    // Reference prefill slicing (v41_chunk_nc): 2048-token chunks from `start`, the last chunk keeps at least a
    // window. Returns where the last chunk starts: every position before it runs the encoder segment only (CED).
    static uint32_t ced_edge_pos(uint32_t start, uint32_t np) {
        uint32_t c0 = start;
        while (c0 < np) {
            uint32_t nc = std::min(np - c0, PF_CHUNK);
            const uint32_t rest = np - c0 - nc;
            if (rest > 0u && rest < SWA && nc > SWA) nc -= SWA - rest;
            if (c0 + nc == np) return c0;
            c0 += nc;
        }
        return np;
    }

    const float* logits_ptr(uint32_t b = 0) const { return logits_.as<const float>() + size_t(b) * VOCAB_SIZE; }
    uint32_t argmax_at(uint32_t b = 0) const { return argmax_out_.as<const uint32_t>()[b]; }

    // Forward nb tokens (1..MAX_NB) at positions pos_ .. pos_+nb-1; logits for every row when need_logits.
    // ced: encoder-only block (layers 0..19 + layer 20's compressed KV; no logits). Layers >= 20 write no window
    // rows, so their window floor moves past this block (reference win_from).
    void forward_tokens(const uint32_t* toks, uint32_t nb, bool need_logits, bool ced = false) {
        if (nb == 0 || nb > MAX_NB) throw std::invalid_argument("invalid nb");
        if (pos_ + nb > opt.max_ctx) throw std::runtime_error("context full");
        using C = std::chrono::steady_clock;
        const auto t0 = C::now();
        T_ = nb;
        pos0_ = pos_;
        rb_ = opt.route_bias;
        auto& cache = streamer_->cache();
        cache.decode_mode(!ced);
        cache.tick();
        if (tier_bytes_) streamer_->tier_admit_enable(!ced && nb <= 6u);   // pool -> tier copies in decode / verify only
        // Engram rows for both engram layers (hash on the host, MXFP4 rows by pread).
        if (engram.active()) {
            std::array<uint64_t, MAX_NB * 2u * ENGRAM_COLS> hashes{};
            engram.push_and_hash(toks, nb, hashes.data());
            for (uint32_t ei = 0; ei < 2u; ++ei) engram.fetch_rows(ei, hashes.data(), nb, erow_raw_[ei].as<uint8_t>());
        }
        embed_rows(toks, nb);
        // pre_mix = one-hot on lane 0 at every block start (reference v41_forward_body)
        pre_a_ = &pre_buf_[0];
        pre_b_ = &pre_buf_[1];
        hc_a_ = &hc_buf_[0];
        hc_b_ = &hc_buf_[1];
        {
            float* pm = pre_b_->as<float>();
            std::memset(pm, 0, size_t(nb) * N_HC * sizeof(float));
            for (uint32_t t = 0; t < nb; ++t) pm[t * N_HC] = 1.0f;
        }
        vk::Ctx::begin(cb);
        {
            PC_HC pc{}; pc.mode = 4u; pc.E = E; pc.p[0] = hc_a_->addr; pc.p[1] = x_in_.addr;
            vk::Ctx::dispatch(cb, p_hc_, &pc, E / 256u, nb);
            vk::Ctx::barrier(cb);
        }
        record_attn_layer(cb, 0u);
        record_ffn_pre(cb, 0u);
        vk::Ctx::end(cb);
        submit_wait();
        const uint32_t last_layer = ced ? CAND_SRC - 1u : N_LAYERS - 1u;
        for (uint32_t l = 0; l <= last_layer; ++l) {
            cache.set_layer(l);
            const auto tio = C::now();
            stream_experts(l);
            t_io += std::chrono::duration<double>(C::now() - tio).count();
            vk::Ctx::begin(cb);
            record_moe(cb, l);
            if (ced && l == last_layer) {
                hc_half(cb, CAND_SRC, true);       // the edge layer: only its compressed KV + index key
                compress_source(cb, CAND_SRC);
            } else if (l + 1u < N_LAYERS) {
                record_attn_layer(cb, l + 1u);
                record_ffn_pre(cb, l + 1u);
            } else if (need_logits) {
                record_head(cb);
            }
            vk::Ctx::end(cb);
            submit_wait();
            for (uint32_t s : pinned_) streamer_->cache().unpin(s);
            pinned_.clear();
        }
        if (ced) for (uint32_t l = CAND_SRC; l < N_LAYERS; ++l) win_from_[l] = pos_ + nb;
        else if (dspark_on) mainh_end_ = int64_t(pos_ + nb) - 1;
        pos_ += nb;
        t_gpu += std::chrono::duration<double>(C::now() - t0).count();
    }

    // ================= wide (layer-major) prefill =================
    // n tokens at positions pos_ .. pos_+n-1 (n <= pf_cap()) in ONE pass per layer: attention, router and shared expert
    // in PF_T-row tiles, then every routed expert of the layer runs once over all of its tokens (hVQ GEMM). Each layer
    // reads its experts once per pass (all 384 for a pass of >= 1024 tokens; the next layer's set streams in while this
    // one computes). Scratch comes from retired expert-pool slots (no new memory); the decode buffers are swapped for
    // views into it and restored afterwards. ced: layers 0..19 + layer 20's compressed KV only (no logits).
    uint32_t pf_cap() const { return pf_cap_; }

    // GPU fence wait that keeps the expert reads moving: completions are reaped every 200 us (a blocking wait would let
    // the 1024-entry CQ fill after ~1.8 GB of reads and stall the SQ poller, idling the SSD for the rest of the GPU work).
    void wait_reaping() {
        for (;;) {
            const VkResult r = vkWaitForFences(ctx.dev, 1, &fence, VK_TRUE, 200'000ull);
            if (r == VK_SUCCESS) break;
            if (r != VK_TIMEOUT) throw std::runtime_error("vkWaitForFences failed");
            streamer_->reap(false);
            pump();
        }
        vkResetFences(ctx.dev, 1, &fence);
    }
    // Prefetch queue of the wide pass: (layer, expert) reads issued as ring space frees, never blocking the host
    // (a blocking issue of 1,536 parts through the 512-entry ring would hold the next GPU submission until half the
    // next layer had landed). Each issued slot is pinned to its layer until that layer's MoE has run.
    std::deque<std::pair<uint32_t, uint32_t>> pf_q_;
    std::array<std::vector<uint32_t>, N_LAYERS> pf_pins_;
    void pump() {
        auto& cache = streamer_->cache();
        bool any = false;
        while (!pf_q_.empty()) {
            const auto [l, e] = pf_q_.front();
            const SlotCache::Lookup r = streamer_->request(l, e);
            if (r.slot == kNoSlot) break;
            cache.pin(r.slot);
            pf_pins_[l].push_back(r.slot);
            pf_q_.pop_front();
            any = true;
        }
        if (any) streamer_->submit();
    }
    // every queued read of layers <= l issued (blocking: layer l's MoE needs them)
    void pump_through(uint32_t l) {
        for (;;) {
            pump();
            if (pf_q_.empty() || pf_q_.front().first > l) return;
            streamer_->reap(true);
        }
    }

    // ---- DS41_PROF=1: GPU time per phase of the wide pass (timestamps after each phase's barrier) ----
    enum ProfCat : uint8_t { PC_START, PC_EXPAND, PC_PROJ, PC_COMP, PC_ATTN, PC_OPROJ, PC_ROUTER, PC_SHEXP, PC_GGU, PC_GDN, PC_TAIL, PC_HEAD, PC_N };
    bool prof_ = std::getenv("DS41_PROF") != nullptr;
    bool prof_on_ = false;   // marks are recorded only inside a wide pass
    VkQueryPool qp_ = VK_NULL_HANDLE;
    static constexpr uint32_t QMAX = 16384u;
    std::vector<uint8_t> qcat_;
    double prof_acc_[PC_N] = {};
    void mark(VkCommandBuffer c, uint8_t cat) {
        if (!prof_on_ || qcat_.size() >= QMAX) return;
        vkCmdWriteTimestamp(c, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp_, uint32_t(qcat_.size()));
        qcat_.push_back(cat);
    }
    void prof_begin(VkCommandBuffer c) {
        if (!prof_) return;
        if (!qp_) qp_ = ctx.timestamps(QMAX);
        prof_on_ = true;
        vkCmdResetQueryPool(c, qp_, 0, QMAX);
        qcat_.clear();
        mark(c, PC_START);
    }
    void prof_collect() {
        if (!prof_ || qcat_.size() < 2) return;
        const auto ts = ctx.read_ts(qp_, uint32_t(qcat_.size()));
        for (size_t i = 1; i < ts.size(); ++i) prof_acc_[qcat_[i]] += double(ts[i] - ts[i - 1]) * ctx.ts_period_ns * 1e-9;
        qcat_.clear();
    }

    // ================= wide (layer-major) prefill =================
    // n tokens at positions pos_ .. pos_+n-1 (n <= pf_cap()) in ONE pass per layer: attention, router and shared expert
    // in PF_T-row tiles, then every routed expert of the layer runs once over all of its tokens (hVQ GEMM). Each layer's
    // experts are read once per pass, the next layer's set streaming in while this one computes. Scratch comes from
    // retired expert-pool slots (no new memory). The first ced_rows rows are encoder-only (reference CED): layers 0..19,
    // then layer 20's compressed KV; the rest run all 40 layers. Layer-major order keeps every dependency (a row needs
    // the same layer's earlier rows and its own earlier layers), so one pass replaces the chunk-by-chunk passes.
    void prefill_wide(const uint32_t* toks, uint32_t n, uint32_t ced_rows, bool need_logits) {
        try {
            prefill_wide_body(toks, n, ced_rows, need_logits);
        } catch (...) {   // give the pool back (pins, retired slots, decode buffers) before the error propagates
            pf_q_.clear();
            auto& cache = streamer_->cache();
            for (auto& v : pf_pins_) { for (uint32_t s2 : v) cache.unpin(s2); v.clear(); }
            prof_on_ = false;
            if (arena_active_) arena_end();
            throw;
        }
    }
    void prefill_wide_body(const uint32_t* toks, uint32_t n, uint32_t ced_rows, bool need_logits) {
        if (n == 0) return;
        if (n > pf_cap_) throw std::invalid_argument("prefill_wide: n > pf_cap");
        if (pos_ + n > opt.max_ctx) throw std::runtime_error("context full");
        ced_rows = std::min(ced_rows, need_logits ? n - 1u : n);
        using C = std::chrono::steady_clock;
        const auto t0 = C::now();
        rb_ = 0.0f;   // every expert of the layer is resident in a wide pass: exact routing
        streamer_->cache().decode_mode(false);
        if (tier_bytes_) streamer_->tier_admit_enable(false);
        arena_begin(n);
        const uint32_t base_pos = pos_;
        const uint64_t bytes0 = streamer_->stats().bytes_read;
        for (auto& a : prof_acc_) a = 0;
        // Engram: hashes in order on this thread, the 2 x 24 rows per token fetched in parallel meanwhile.
        std::vector<uint64_t> hashes;
        std::thread eth;
        if (engram.active()) {
            hashes.resize(size_t(n) * 2u * ENGRAM_COLS);
            engram.push_and_hash(toks, n, hashes.data());
            eth = std::thread([&] { for (uint32_t ei = 0; ei < 2u; ++ei) engram.fetch_rows_par(ei, hashes.data(), n, wa_erow_[ei], opt.engram_threads); });
        }
        {   // embeddings -> xn region (the expand input), pre_mix = one-hot lane 0
            const uint32_t row_bytes = (E / 256u) * 144u;
            float* dst = reinterpret_cast<float*>(wa_xn_);
            std::vector<std::thread> th;
            const unsigned nt = 8u;
            for (unsigned w = 0; w < nt; ++w)
                th.emplace_back([&, w] {
                    std::vector<uint8_t> row(row_bytes);
                    for (uint32_t t = w; t < n; t += nt) {
                        const uint32_t id = toks[t] < VOCAB_SIZE ? toks[t] : 0u;
                        if (embd_map_) { dequant_q4k_row(embd_map_ + uint64_t(id) * row_bytes, dst + size_t(t) * E, E); continue; }
                        if (::pread(embd_fd_, row.data(), row_bytes, off_t(embd_off_ + uint64_t(id) * row_bytes)) == ssize_t(row_bytes))
                            dequant_q4k_row(row.data(), dst + size_t(t) * E, E);
                    }
                });
            for (auto& t : th) t.join();
            float* pm = reinterpret_cast<float*>(wa_preb_);
            std::memset(pm, 0, size_t(n) * N_HC * 4u);
            for (uint32_t t = 0; t < n; ++t) pm[t * N_HC] = 1.0f;
        }
        // layers >= CAND_SRC never look at the window rows of encoder-only tokens
        if (ced_rows) for (uint32_t l = CAND_SRC; l < N_LAYERS; ++l) win_from_[l] = base_pos + ced_rows;
        const uint32_t last_layer = ced_rows == n ? CAND_SRC : N_LAYERS - 1u;
        auto lo_of = [&](uint32_t l) { return l >= CAND_SRC ? ced_rows : 0u; };   // first row that runs layer l's FFN
        auto& cache = streamer_->cache();
        auto acquire = [&](uint32_t l, uint32_t e) {
            for (int tries = 0; ; ++tries) {
                const SlotCache::Lookup r = streamer_->request(l, e);
                if (r.slot != kNoSlot) return r;
                streamer_->submit();
                streamer_->reap(true);
                if (tries > 1000000) throw std::runtime_error("expert pool saturated (wide prefill)");
            }
        };
        // a layer whose FFN runs >= 128 rows routes to (nearly) every expert: queue the whole layer ahead
        auto prefetch_layer = [&](uint32_t l) {
            if (l > last_layer || n - lo_of(l) < 128u || (ced_rows == n && l == CAND_SRC)) return;
            for (uint32_t e = 0; e < N_EXPERTS; ++e) pf_q_.push_back({l, e});
            pump();
        };
        pf_q_.clear();
        for (auto& v : pf_pins_) v.clear();
        prefetch_layer(0);
        const double t_setup = std::chrono::duration<double>(C::now() - t0).count();
        double t_fence = 0, t_eng = 0, t_stage = 0;
        vk::Ctx::begin(cb);   // expand + layer 0's tile phase
        prof_begin(cb);
        set_views(0, n);
        {
            PC_HC pc{}; pc.mode = 4u; pc.E = E; pc.p[0] = hc_a_->addr; pc.p[1] = wa_xn_addr_;
            vk::Ctx::dispatch(cb, p_hc_, &pc, E / 256u, n);
            vk::Ctx::barrier(cb);
        }
        mark(cb, PC_EXPAND);
        bool open = true;
        for (uint32_t l = 0; l <= last_layer; ++l) {
            if (l == 1u && eth.joinable()) { const auto te = C::now(); eth.join(); t_eng += std::chrono::duration<double>(C::now() - te).count(); }
            const uint32_t lo = lo_of(l);
            // tile phase: attention, ffn half, router, shared expert (PF_T rows at a time; tiles never straddle ced_rows)
            for (uint32_t r0 = 0; r0 < n; ) {
                const bool ced_tile = l == CAND_SRC && r0 < ced_rows;
                const uint32_t end = ced_tile ? ced_rows : n;
                if (l > CAND_SRC && r0 < ced_rows) { r0 = ced_rows; continue; }
                const uint32_t nr = std::min(PF_T, end - r0);
                set_views(r0, nr);
                pos0_ = base_pos + r0;
                if (ced_tile) {   // encoder edge: the attention half's compressed KV only
                    hc_half(cb, l, true);
                    compress_source(cb, l);
                    mark(cb, PC_COMP);
                    r0 += nr;
                    continue;
                }
                record_attn_layer(cb, l);
                record_ffn_pre(cb, l);
                mark(cb, PC_ROUTER);
                dense(cb, p_q4k_, L(l, "ffn_gate_shexp.weight"), xn_.addr, sg_.addr, FF, E, true);
                dense(cb, p_q4k_, L(l, "ffn_up_shexp.weight"), xn_.addr, su_.addr, FF, E, true);
                B(cb);
                PC_MoE sw{sg_.addr, sg_.addr, su_.addr, 0, 0u, T_ * FF, 0u, 0u, SWIGLU_LIM};
                vk::Ctx::dispatch(cb, p_moe_, &sw, (T_ * FF + 255u) / 256u);
                B(cb);
                const VkDeviceAddress so = wa_so_addr_ + uint64_t(r0) * E * 4u;
                dense(cb, p_q4k_, L(l, "ffn_down_shexp.weight"), sg_.addr, so, E, FF, true);
                B(cb);
                ablit(cb, so, l, 1u);
                mark(cb, PC_SHEXP);
                r0 += nr;
            }
            vk::Ctx::end(cb);
            const auto tf = C::now();
            ctx.submit(cb, fence);
            wait_reaping();   // layer l-1's MoE (same submission) is done: its experts can go
            t_fence += std::chrono::duration<double>(C::now() - tf).count();
            open = false;
            prof_collect();
            if (l) { for (uint32_t s2 : pf_pins_[l - 1u]) cache.unpin(s2); pf_pins_[l - 1u].clear(); }
            if (l == last_layer && ced_rows == n) break;   // encoder-only pass ends at layer 20's compressed KV
            const auto tio = C::now();
            prefetch_layer(l + 1u);   // streams behind this layer's MoE + the next tile phase
            pump_through(l);
            // group this layer's (token, k) pairs by expert; every routed expert pinned and ready
            const uint32_t* rid = reinterpret_cast<const uint32_t*>(wa_rid_);
            std::vector<uint32_t> cnt(N_EXPERTS, 0u), first(N_EXPERTS, 0u), fill(N_EXPERTS, 0u);
            std::vector<uint32_t> slot_of(N_EXPERTS, kNoSlot);
            for (uint32_t i = lo * TOP_K; i < n * TOP_K; ++i) cnt[rid[i] < N_EXPERTS ? rid[i] : 0u]++;
            uint32_t* ex = reinterpret_cast<uint32_t*>(wa_ex_);
            uint32_t* pr = reinterpret_cast<uint32_t*>(wa_pairs_);
            uint32_t acc = 0;
            for (uint32_t e = 0; e < N_EXPERTS; ++e) {
                if (!cnt[e]) continue;
                const auto r = acquire(l, e);
                cache.pin(r.slot);
                pf_pins_[l].push_back(r.slot);
                slot_of[e] = r.slot;
                first[e] = acc;
                acc += cnt[e];
            }
            streamer_->submit();
            for (uint32_t i = lo * TOP_K; i < n * TOP_K; ++i) {
                const uint32_t e = rid[i] < N_EXPERTS ? rid[i] : 0u, at = first[e] + fill[e]++;
                pr[at * 2u] = i / TOP_K;
                pr[at * 2u + 1u] = i % TOP_K;
            }
            const uint64_t err0 = streamer_->stats().io_errors;
            uint32_t ntiles = 0;
            for (uint32_t e = 0; e < N_EXPERTS; ++e) {
                if (!cnt[e]) continue;
                while (!cache.ready(slot_of[e])) {
                    streamer_->reap(true);
                    pump();
                    if (streamer_->stats().io_errors != err0) throw std::runtime_error("expert read failed (layer " + std::to_string(l) + ")");
                }
                const uint64_t a = slot_addr(slot_of[e]);
                for (uint32_t p0 = 0; p0 < cnt[e]; p0 += 64u) {
                    uint32_t* x = ex + ntiles * 4u;
                    x[0] = uint32_t(a); x[1] = uint32_t(a >> 32); x[2] = first[e] + p0; x[3] = std::min(64u, cnt[e] - p0);
                    ++ntiles;
                }
            }
            const double st = std::chrono::duration<double>(C::now() - tio).count();
            t_io += st;
            t_stage += st;
            // MoE phase over rows [lo, n); the next layer's tile phase follows in the same submission
            vk::Ctx::begin(cb);
            prof_begin(cb);
            open = true;
            set_views(lo, n - lo);
            const LayerVQ& v = lvq_[l];
            if (ntiles) {
                PC_HVQG gu{cb_buf.addr + v.cb_off, wa_ex_addr_, wa_pairs_addr_, wa_xn_addr_, wa_h_addr_, FF, E, v.w1, v.w3, TOP_K, 0u, SWIGLU_LIM};
                vk::Ctx::dispatch(cb, v.ext ? p_ggu13_ : p_ggu12_, &gu, FF / 64u, ntiles, 1u);
                B(cb);
                mark(cb, PC_GGU);
                PC_HVQG dn{cb_buf.addr + v.cb_off, wa_ex_addr_, wa_pairs_addr_, wa_h_addr_, wa_part_addr_, E, FF, v.w2, 0u, TOP_K, 0u, 0.0f};
                vk::Ctx::dispatch(cb, v.ext ? p_gdn13_ : p_gdn12_, &dn, E / 64u, ntiles, 1u);
                B(cb);
                mark(cb, PC_GDN);
            }
            const VkDeviceAddress so = wa_so_addr_ + uint64_t(lo) * E * 4u;
            PC_MoE tl{so, wa_part_addr_ + uint64_t(lo) * TOP_K * E * 2u, router_wts_.addr, so, 2u, 0u, TOP_K, E, 0.0f};
            vk::Ctx::dispatch(cb, p_moe_, &tl, E / 256u, n - lo);
            B(cb);
            hc_post(cb, so);
            mark(cb, PC_TAIL);
        }
        if (eth.joinable()) eth.join();
        if (open) {   // the last layer's MoE phase (+ the head on the last row)
            if (need_logits) {
                set_views(n - 1u, 1u);
                record_head(cb);
                mark(cb, PC_HEAD);
            }
            vk::Ctx::end(cb);
            const auto tf = C::now();
            ctx.submit(cb, fence);
            wait_reaping();
            t_fence += std::chrono::duration<double>(C::now() - tf).count();
            prof_collect();
        }
        pf_q_.clear();
        for (auto& v : pf_pins_) { for (uint32_t s2 : v) cache.unpin(s2); v.clear(); }
        prof_on_ = false;
        pos_ = base_pos + n;
        if (dspark_on && ced_rows < n) mainh_end_ = int64_t(pos_) - 1;
        arena_end();
        const double tot = std::chrono::duration<double>(C::now() - t0).count();
        const double gb = double(streamer_->stats().bytes_read - bytes0) / 1e9;
        t_gpu += tot;
        std::fprintf(stderr, "[ds41] wide pass: %u tok (%u encoder-only) layers=%u %.2fs = setup %.2f + gpu %.2f + stage %.2f + engram %.2f; "
                             "read %.1f GB (%.2f GB/s) -> %.0f tok/s\n",
                     n, ced_rows, last_layer + 1u, tot, t_setup, t_fence, t_stage, t_eng, gb, gb / tot, n / tot);
        if (prof_) {
            static const char* nm[PC_N] = {"start", "expand", "proj", "comp", "attn", "oproj", "router", "shexp", "ggu", "gdn", "tail", "head"};
            std::fprintf(stderr, "[ds41] gpu profile (s):");
            for (int i = 1; i < PC_N; ++i) if (prof_acc_[i] > 0) std::fprintf(stderr, " %s %.2f", nm[i], prof_acc_[i]);
            std::fprintf(stderr, "\n");
        }
    }

private:
    // ---------------- weights ----------------
    vk::Buffer trunk_buf, trunk_vram_, cb_buf, ablit_buf_;
    // /dev/ps5lowmem: [0, tier_bytes_) = expert L2 tier (LowTier), [tier_bytes_, end) = token_embd Q4_K rows
    int      lowmem_fd_ = -1;
    uint64_t lowmem_bytes_ = 0, tier_bytes_ = 0, embd_map_bytes_ = 0;
    uint8_t* embd_map_ = nullptr;
    std::array<uint32_t, N_LAYERS> win_from_{};
    std::unordered_map<std::string, VkDeviceAddress> addr_;
    std::unordered_map<std::string, uint64_t> bytes_;
    uint64_t embd_off_ = 0;   // file offset of token_embd rows
    int      embd_fd_ = -1;
    std::array<float, 2u * N_LAYERS> ablit_scales_{};
    bool  ablit_avail_ = false;
    float ablit_sc_ = 0.0f;

    // ---------------- expert pack / pool ----------------
    struct LayerVQ { uint64_t base = 0; uint32_t slot_bytes = 0, w1 = 0, w3 = 0, w2 = 0; bool ext = false; uint64_t cb_off = 0; };
    std::array<LayerVQ, N_LAYERS> lvq_{};
    uint32_t max_slot_ = 0, n_slots_ = 0, spc_ = 0;
    uint64_t pool_bytes_ = 0;
    bool udmabuf_ = false;
    platform::UdmabufSlab slab_;
    void* slab_ptr_ = nullptr;
    std::vector<vk::Buffer> slab_chunks_;
    std::unique_ptr<ExpertStreamer> streamer_;
    std::vector<uint32_t> pinned_;

    // ---------------- pipelines ----------------
    vk::Pipeline p_q4k_, p_bf16_, p_fp8_, p_hc_, p_misc_, p_kv_, p_attn_, p_index_, p_router_;
    vk::Pipeline p_gu12_, p_gu13_, p_dn12_, p_dn13_, p_moe_, p_engram_;
    vk::Pipeline p_q4k_g_, p_bf16_g_, p_fp8_g_, p_ggu12_, p_ggu13_, p_gdn12_, p_gdn13_, p_attn_pf_;
    float rb_ = 0.0f;   // route bias of the current pass (decode: opt.route_bias; wide prefill: 0 = exact routing)

    // ---------------- wide-prefill arena (retired expert-pool slots) ----------------
    struct ArenaItem { const char* name; uint64_t bytes; vk::Buffer* tile; uint64_t* addr_out; uint8_t** ptr_out; uint32_t chunk; uint64_t off; };
    std::vector<ArenaItem> arena_;
    std::vector<std::pair<uint32_t, uint32_t>> arena_slots_;   // [first, end) retired slot ranges
    std::vector<std::pair<vk::Buffer*, vk::Buffer>> arena_saved_;
    uint32_t pf_cap_ = 0;
    VkDeviceAddress wa_hc_addr_ = 0, wa_prea_addr_ = 0, wa_preb_addr_ = 0, wa_xn_addr_ = 0, wa_post_addr_ = 0, wa_comb_addr_ = 0;
    VkDeviceAddress wa_rid_addr_ = 0, wa_rwt_addr_ = 0, wa_so_addr_ = 0, wa_h_addr_ = 0, wa_part_addr_ = 0, wa_ex_addr_ = 0, wa_pairs_addr_ = 0;
    VkDeviceAddress wa_erow_addr_[2] = {0, 0};
    uint8_t *wa_hc_ = nullptr, *wa_prea_ = nullptr, *wa_preb_ = nullptr, *wa_xn_ = nullptr, *wa_post_ = nullptr, *wa_comb_ = nullptr;
    uint8_t *wa_rid_ = nullptr, *wa_rwt_ = nullptr, *wa_so_ = nullptr, *wa_h_ = nullptr, *wa_part_ = nullptr, *wa_ex_ = nullptr, *wa_pairs_ = nullptr;
    uint8_t *wa_erow_[2] = {nullptr, nullptr};

    // Lay the arena out once for W = pf_cap_ tokens: first-fit-decreasing into the tails of the pool's full udmabuf
    // chunks (a buffer never spans two chunks). The pool keeps >= 2 layers of experts + 64 slots while it is out.
    void plan_arena() {
        const uint32_t nfull = n_slots_ / spc_;
        const uint64_t cap_bytes = uint64_t(spc_) * max_slot_;
        const uint32_t keep = 2u * N_EXPERTS + 64u;
        for (uint32_t W = std::max(PF_T, opt.pf_tokens / PF_T * PF_T); W >= PF_T; W -= PF_T) {
            const uint64_t w = W, t = PF_T;
            std::vector<ArenaItem> it = {
                {"hc", w * N_HC * E * 4u, nullptr, &wa_hc_addr_, &wa_hc_}, {"prea", w * N_HC * 4u, nullptr, &wa_prea_addr_, &wa_prea_},
                {"preb", w * N_HC * 4u, nullptr, &wa_preb_addr_, &wa_preb_}, {"xn", w * E * 4u, nullptr, &wa_xn_addr_, &wa_xn_},
                {"post", w * N_HC * 4u, nullptr, &wa_post_addr_, &wa_post_}, {"comb", w * 16u * 4u, nullptr, &wa_comb_addr_, &wa_comb_},
                {"rid", w * TOP_K * 4u, nullptr, &wa_rid_addr_, &wa_rid_}, {"rwt", w * TOP_K * 4u, nullptr, &wa_rwt_addr_, &wa_rwt_},
                {"so", w * E * 4u, nullptr, &wa_so_addr_, &wa_so_}, {"h", w * TOP_K * FF * 2u, nullptr, &wa_h_addr_, &wa_h_},
                {"part", w * TOP_K * E * 2u, nullptr, &wa_part_addr_, &wa_part_}, {"ex", (uint64_t(N_EXPERTS) + (w * TOP_K) / 64u) * 16u, nullptr, &wa_ex_addr_, &wa_ex_},
                {"pairs", w * TOP_K * 8u, nullptr, &wa_pairs_addr_, &wa_pairs_},
                {"erow0", w * ENGRAM_COLS * 136u, nullptr, &wa_erow_addr_[0], &wa_erow_[0]}, {"erow1", w * ENGRAM_COLS * 136u, nullptr, &wa_erow_addr_[1], &wa_erow_[1]},
                {"q", t * NH * HD * 4u, &q_}, {"o", t * NH * HD * 4u, &o_}, {"low", t * O_GROUPS * O_LORA * 4u, &low_},
                {"attn_out", t * E * 4u, &attn_out_}, {"kv", t * HD * 4u, &kv_}, {"qr", t * Q_LORA * 4u, &qr_},
                {"ckv", t * HD * 4u, &ckv_}, {"csc", t * HD * 4u, &csc_}, {"pooled", t * HD * 4u, &pooled_}, {"ktmp", t * IK * 4u, &ktmp_},
                {"iq", t * IH * IK * 4u, &iq_}, {"iw", t * IH * 4u, &iw_}, {"idx", t * ITOPK * 4u, &idx_},
                {"cand", t * (1u + CAND_TOPK) * 4u, &cand_}, {"erows", t * ENGRAM_IN * 4u, &erows_}, {"ekv", t * ENGRAM_OUT * 4u, &ekv_},
                {"x", t * E * 4u, &x_}, {"mix", t * MIX * 4u, &mix_}, {"rlog", t * N_EXPERTS * 4u, &rlog_}, {"sg", t * FF * 4u, &sg_}, {"su", t * FF * 4u, &su_}, {"sh", t * FF * 4u, &sh_},
            };
            for (auto& a : it) a.bytes = (a.bytes + 255u) & ~uint64_t(255);
            std::vector<size_t> order(it.size());
            for (size_t i = 0; i < order.size(); ++i) order[i] = i;
            std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return it[a].bytes > it[b].bytes; });
            std::vector<uint64_t> used(nfull, 0);
            bool ok = true;
            for (size_t i : order) {
                // fill the LAST chunks first: chunk nfull-1, then nfull-2, ...
                bool placed = false;
                for (uint32_t k = 0; k < nfull && !placed; ++k) {
                    const uint32_t c = nfull - 1u - k;
                    if (used[c] + it[i].bytes <= cap_bytes) { it[i].chunk = c; it[i].off = used[c]; used[c] += it[i].bytes; placed = true; }
                }
                if (!placed) { ok = false; break; }
            }
            uint32_t nret = 0;
            for (uint32_t c = 0; c < nfull; ++c) nret += uint32_t((used[c] + max_slot_ - 1u) / max_slot_);
            if (!ok || n_slots_ < nret + keep) continue;
            arena_ = it;
            arena_slots_.clear();
            for (uint32_t c = 0; c < nfull; ++c) {
                const uint32_t k = uint32_t((used[c] + max_slot_ - 1u) / max_slot_);
                if (k) arena_slots_.push_back({c * spc_ + spc_ - k, c * spc_ + spc_});
            }
            pf_cap_ = W;
            std::fprintf(stderr, "[ds41] wide prefill: %u tokens per layer pass, scratch %.0f MiB from %u retired pool slots\n",
                         W, double(nret) * max_slot_ / double(1ull << 20), nret);
            return;
        }
        std::fprintf(stderr, "[ds41] wide prefill OFF: the pool is too small for its scratch\n");
    }

    bool arena_active_ = false;
    void arena_begin(uint32_t n) {
        (void)n;
        arena_active_ = true;
        auto& cache = streamer_->cache();
        while (streamer_->in_flight() > 0u || (streamer_->tier() && streamer_->tier()->pending() > 0u)) streamer_->reap(true);
        for (auto [a, b] : arena_slots_)
            for (uint32_t sl = a; sl < b; ++sl)
                if (!cache.retire(sl)) throw std::runtime_error("wide prefill: pool slot " + std::to_string(sl) + " busy");
        arena_saved_.clear();
        for (auto& a : arena_) {
            const uint32_t first = [&] { for (auto [x, y] : arena_slots_) if (x / spc_ == a.chunk) return x; return 0u; }();
            const VkDeviceAddress ad = slot_addr(first) + a.off;
            uint8_t* hp = static_cast<uint8_t*>(slab_ptr_) + uint64_t(first) * max_slot_ + a.off;
            if (a.addr_out) { *a.addr_out = ad; *a.ptr_out = hp; }
            if (a.tile) {
                arena_saved_.push_back({a.tile, *a.tile});
                a.tile->addr = ad; a.tile->map = hp; a.tile->size = a.bytes;
            }
        }
        for (vk::Buffer* b : {&hc_buf_[0], &hc_buf_[1], &pre_buf_[0], &pre_buf_[1], &xn_, &post_, &comb_, &router_ids_, &router_wts_, &erow_raw_[0], &erow_raw_[1]})
            arena_saved_.push_back({b, *b});
    }
    void arena_end() {
        arena_active_ = false;
        for (auto& [b, saved] : arena_saved_) *b = saved;
        arena_saved_.clear();
        auto& cache = streamer_->cache();
        for (auto [a, b] : arena_slots_)
            for (uint32_t sl = a; sl < b; ++sl) cache.unretire(sl);
        hc_a_ = &hc_buf_[0]; hc_b_ = &hc_buf_[1]; pre_a_ = &pre_buf_[0]; pre_b_ = &pre_buf_[1];
    }
    // Rows [r0, r0 + nr) of the wide pass: the per-token tensors become views at that row (hc updated in place).
    void set_views(uint32_t r0, uint32_t nr) {
        T_ = nr;
        auto v = [&](vk::Buffer& b, VkDeviceAddress a, uint8_t* p, uint64_t row_bytes) { b.addr = a + r0 * row_bytes; b.map = p + r0 * row_bytes; };
        v(hc_buf_[0], wa_hc_addr_, wa_hc_, uint64_t(N_HC) * E * 4u);
        v(hc_buf_[1], wa_hc_addr_, wa_hc_, uint64_t(N_HC) * E * 4u);
        v(pre_buf_[0], wa_prea_addr_, wa_prea_, N_HC * 4u);
        v(pre_buf_[1], wa_preb_addr_, wa_preb_, N_HC * 4u);
        v(xn_, wa_xn_addr_, wa_xn_, E * 4u);
        v(post_, wa_post_addr_, wa_post_, N_HC * 4u);
        v(comb_, wa_comb_addr_, wa_comb_, 16u * 4u);
        v(router_ids_, wa_rid_addr_, wa_rid_, TOP_K * 4u);
        v(router_wts_, wa_rwt_addr_, wa_rwt_, TOP_K * 4u);
        v(erow_raw_[0], wa_erow_addr_[0], wa_erow_[0], ENGRAM_COLS * 136u);
        v(erow_raw_[1], wa_erow_addr_[1], wa_erow_[1], ENGRAM_COLS * 136u);
        hc_a_ = &hc_buf_[0]; hc_b_ = &hc_buf_[1]; pre_a_ = &pre_buf_[0]; pre_b_ = &pre_buf_[1];
    }

    // ---------------- activations / state ----------------
    uint64_t state_bytes_ = 0;
    vk::Buffer hc_buf_[2], pre_buf_[2];
    vk::Buffer *hc_a_ = nullptr, *hc_b_ = nullptr, *pre_a_ = nullptr, *pre_b_ = nullptr;
    vk::Buffer x_in_, mix_, post_, comb_, x_, xn_, kv_, qr_, q_, o_, low_, attn_out_;
    vk::Buffer ckv_, csc_, pooled_, ktmp_, iq_, iw_, score_, idx_, cand_, cand_blk_;
    vk::Buffer router_ids_, router_wts_, res_bits_, pairs_, hpair_, part_, sg_, su_, sh_, so_, y_;
    vk::Buffer erow_raw_[2], erows_, ekv_;
    vk::Buffer rlog_;   // wide prefill only: router logits [PF_T][384] (an arena view; empty outside a wide pass)
    vk::Buffer logits_, amax_v_, amax_i_, argmax_out_;
    vk::Buffer freq_[2];                         // RoPE tables: [0] window layers (theta 1e4), [1] compressor layers
    std::array<vk::Buffer, N_LAYERS> win_;       // f32 [SWA + PF_T][HD]
    std::array<vk::Buffer, 4> ckv_cache_, idxk_cache_, cpend_kv_, cpend_sc_;
    uint32_t T_ = 0, pos0_ = 0, pos_ = 0;
    uint32_t idx_topk_ = 0;                      // top-k width written by the most recent index source this block

    // ---------------- DSpark 3-stage MTP state ----------------
    bool     want_dspark_ = false;
    DSparkPack dspark_pack_;
    vk::Buffer mtp_cb_buf_, mtp_cache_, mainh_, mtp_mainh_lin_, mtp_mainx_raw_, mtp_mainx_, mtp_kv_;
    vk::Buffer mtp_h_, mtp_mk_embed_, mtp_mk_bias_, mtp_conf_in_, mtp_conf_, mtp_ids_;
    std::array<vk::Buffer, MTP_TOWERS> mtp_win_;
    std::array<vk::Buffer, N_LAYERS> snap_win_;
    std::array<vk::Buffer, 3> snap_cpre_kv_, snap_cpre_sc_;
    int64_t  mainh_end_ = -1, mtp_win_end_ = -1;
    uint32_t mtp_win_len_ = 0u;
    bool     snap_on_ = false;
    uint32_t snap_pos0_ = 0u, snap_nb_ = 0u;
    struct MtpSlot { uint32_t key = UINT32_MAX; uint64_t tick = 0; };
    std::array<MtpSlot, MTP_CACHE_SLOTS> mtp_slots_{};
    uint64_t mtp_tick_ = 0;

    bool check_dspark_available() const {
        if (opt.dspark == "off") return false;
        struct stat st{};
        return ::stat((opt.model_dir + "/ds41_dspark.pack").c_str(), &st) == 0;
    }
    VkDeviceAddress M(uint32_t t, const char* n) const { return A("mtp." + std::to_string(t) + "." + n); }
    void init_dspark() {
        if (!addr_.count("mtp.main_proj.weight") || !addr_.count("mtp.markov_embd.weight") || !addr_.count("mtp.confidence.weight")) {
            std::fprintf(stderr, "[ds41] DSpark: mtp.* tensors missing from trunk; running without DSpark\n");
            return;
        }
        mtp_cb_buf_ = ctx.create(uint64_t(MTP_TOWERS) * DSparkPack::NC * DSparkPack::DIM * 2u, true);
        if (!dspark_pack_.open(opt.model_dir + "/ds41_dspark.pack", mtp_cb_buf_.as<uint16_t>())) {
            std::fprintf(stderr, "[ds41] DSpark: failed to open ds41_dspark.pack; running without DSpark\n");
            return;
        }
        const uint64_t F = 4u;
        mtp_cache_ = ctx.create(uint64_t(MTP_CACHE_SLOTS) * dspark_pack_.slot_bytes(), true, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        mainh_ = buf(uint64_t(SWA) * MTP_TOWERS * E * F);
        mtp_mainh_lin_ = buf(uint64_t(SWA) * MTP_TOWERS * E * F);
        mtp_mainx_raw_ = buf(uint64_t(SWA) * E * F);
        mtp_mainx_ = buf(uint64_t(SWA) * E * F);
        mtp_kv_ = buf(uint64_t(SWA) * HD * F);
        mtp_h_ = buf(uint64_t(MTP_BLOCK) * E * F);
        mtp_mk_embed_ = buf(uint64_t(MTP_BLOCK) * MTP_MARKOV_RANK * F);
        mtp_mk_bias_ = buf(uint64_t(VOCAB_SIZE) * F);
        mtp_conf_in_ = buf(uint64_t(MTP_BLOCK) * (E + MTP_MARKOV_RANK) * F);
        mtp_conf_ = buf(uint64_t(MTP_BLOCK) * F);
        mtp_ids_ = buf(uint64_t(MTP_BLOCK + 1u) * 4u);
        for (uint32_t t = 0; t < MTP_TOWERS; ++t) mtp_win_[t] = buf(uint64_t(SWA + SWA) * HD * F);
        for (uint32_t l = 0; l < N_LAYERS; ++l) snap_win_[l] = buf(uint64_t(MAX_NB) * HD * F);
        for (uint32_t s = 0; s < 3u; ++s) {
            snap_cpre_kv_[s] = buf(uint64_t(MAX_NB + 2u) * HD * F);
            snap_cpre_sc_[s] = buf(uint64_t(MAX_NB + 2u) * HD * F);
        }
        dspark_on = true;
        std::fprintf(stderr, "[ds41] DSpark 3-stage MTP active: %u towers x %u experts top-%u (block=%u, cache=%.0f MiB)\n",
                     MTP_TOWERS, MTP_EXPERTS, MTP_TOPK, MTP_BLOCK, double(mtp_cache_.size) / double(1ull << 20));
    }
    void stream_mtp_experts(uint32_t t) {
        const uint32_t* ids = router_ids_.as<const uint32_t>();
        uint32_t* pairs = pairs_.as<uint32_t>();
        const uint32_t np = T_ * MTP_TOPK;
        std::array<uint32_t, MTP_EXPERTS> slot_of;
        slot_of.fill(UINT32_MAX);
        std::array<bool, MTP_CACHE_SLOTS> pinned{};
        std::vector<std::pair<uint32_t, uint32_t>> misses;
        ++mtp_tick_;
        for (uint32_t i = 0; i < np; ++i) {
            const uint32_t e = ids[i] < MTP_EXPERTS ? ids[i] : 0u;
            if (slot_of[e] != UINT32_MAX) continue;
            const uint32_t key = t * MTP_EXPERTS + e;
            uint32_t hit_s = UINT32_MAX;
            for (uint32_t s = 0; s < MTP_CACHE_SLOTS; ++s) {
                if (mtp_slots_[s].key == key) { hit_s = s; break; }
            }
            if (hit_s != UINT32_MAX) {
                mtp_slots_[hit_s].tick = mtp_tick_;
                pinned[hit_s] = true;
                slot_of[e] = hit_s;
            } else {
                uint32_t vic = 0u;
                uint64_t best = UINT64_MAX;
                for (uint32_t s = 0; s < MTP_CACHE_SLOTS; ++s) {
                    if (pinned[s]) continue;
                    if (mtp_slots_[s].tick < best) { best = mtp_slots_[s].tick; vic = s; }
                }
                mtp_slots_[vic] = {key, mtp_tick_};
                pinned[vic] = true;
                slot_of[e] = vic;
                misses.push_back({e, vic});
            }
        }
        if (misses.size() == 1u) {
            const auto [e, sl] = misses[0];
            dspark_pack_.read_expert(t, e, mtp_cache_.as<uint8_t>() + size_t(sl) * dspark_pack_.slot_bytes());
        } else if (misses.size() > 1u) {
            const unsigned nt = std::min<unsigned>(4u, unsigned(misses.size()));
            std::vector<std::thread> th;
            for (unsigned w = 0; w < nt; ++w) {
                th.emplace_back([&, w] {
                    for (size_t k = w; k < misses.size(); k += nt) {
                        const auto [e, sl] = misses[k];
                        dspark_pack_.read_expert(t, e, mtp_cache_.as<uint8_t>() + size_t(sl) * dspark_pack_.slot_bytes());
                    }
                });
            }
            for (auto& x : th) x.join();
        }
        for (uint32_t i = 0; i < np; ++i) {
            const uint32_t e = ids[i] < MTP_EXPERTS ? ids[i] : 0u;
            const uint64_t a = mtp_cache_.addr + uint64_t(slot_of[e]) * dspark_pack_.slot_bytes();
            pairs[i * 4u + 0u] = uint32_t(a);
            pairs[i * 4u + 1u] = uint32_t(a >> 32);
            pairs[i * 4u + 2u] = i / MTP_TOPK;
            pairs[i * 4u + 3u] = i % MTP_TOPK;
        }
    }
    void hc_half_mtp(VkCommandBuffer c, uint32_t t, bool attn) {
        const char* fn = attn ? "hc_attn_fn.weight" : "hc_ffn_fn.weight";
        const char* sc = attn ? "hc_attn_scale.weight" : "hc_ffn_scale.weight";
        const char* bs = attn ? "hc_attn_base.weight" : "hc_ffn_base.weight";
        const char* nm = attn ? "attn_norm.weight" : "ffn_norm.weight";
        PC_HC m{};
        m.mode = 0u; m.E = E; m.rms_eps = RMS_EPS; m.p[0] = mix_.addr; m.p[1] = hc_a_->addr; m.p[2] = M(t, fn);
        vk::Ctx::dispatch(c, p_hc_, &m, MIX, T_);
        B(c);
        PC_HC f{};
        f.mode = 1u; f.E = E; f.iters = SINKHORN; f.rms_eps = RMS_EPS; f.hc_eps = HC_EPS;
        f.p[0] = pre_a_->addr; f.p[1] = post_.addr; f.p[2] = comb_.addr; f.p[3] = x_.addr; f.p[4] = xn_.addr;
        f.p[5] = mix_.addr; f.p[6] = hc_a_->addr; f.p[7] = pre_b_->addr; f.p[8] = M(t, sc); f.p[9] = M(t, bs); f.p[10] = M(t, nm);
        vk::Ctx::dispatch(c, p_hc_, &f, 1u, T_);
        B(c);
        std::swap(pre_a_, pre_b_);
    }
    void record_mtp_attn_and_router(VkCommandBuffer c, uint32_t t) {
        hc_half_mtp(c, t, true);
        dense(c, p_fp8_, M(t, "attn_kv.weight"), xn_.addr, kv_.addr, HD, E, true);
        dense(c, p_fp8_, M(t, "attn_q_a.weight"), xn_.addr, qr_.addr, Q_LORA, E, true);
        B(c);
        const VkDeviceAddress stage = mtp_win_[t].addr + uint64_t(SWA) * HD * 4u;
        rmsnorm(c, kv_.addr, M(t, "attn_kv_a_norm.weight"), stage, T_, HD);
        rmsnorm(c, qr_.addr, M(t, "attn_q_a_norm.weight"), qr_.addr, T_, Q_LORA);
        B(c);
        rope(c, stage, T_, 1u, HD, 0u, pos0_, 1u, false);
        dense(c, p_fp8_, M(t, "attn_q_b.weight"), qr_.addr, q_.addr, NH * HD, Q_LORA, true);
        B(c);
        act_quant(c, stage, T_, HD, 0u);
        rope(c, q_.addr, T_, NH, HD, 0u, pos0_, 1u, false);
        B(c);
        PC_Attn pa{q_.addr, mtp_win_[t].addr, 0ul, 0ul, M(t, "attn_sinks.weight"), o_.addr,
                   mtp_win_len_, SWA, 0u, 0u, NH, 0u, T_, 0u, float(1.0 / std::sqrt(double(HD)))};
        vk::Ctx::dispatch(c, p_attn_, &pa, NH, T_);
        B(c);
        rope(c, o_.addr, T_, NH, HD, 0u, pos0_, 1u, true);
        B(c);
        const uint32_t gdim = (NH / O_GROUPS) * HD;
        dense(c, p_fp8_, M(t, "attn_output_a.weight"), o_.addr, low_.addr, O_LORA, gdim, true, O_GROUPS,
              uint64_t(O_GROUPS) * O_LORA * gdim, gdim, O_LORA, NH * HD, O_GROUPS * O_LORA);
        B(c);
        dense(c, p_fp8_, M(t, "attn_output_b.weight"), low_.addr, attn_out_.addr, E, O_GROUPS * O_LORA, true);
        B(c);
        hc_post(c, attn_out_.addr);
        hc_half_mtp(c, t, false);
        PC_Router rt{xn_.addr, M(t, "ffn_gate_inp.weight"), M(t, "exp_probs_b.bias"), 0ul,
                     router_ids_.addr, router_wts_.addr, MTP_EXPERTS, E, MTP_TOPK, T_, 0.0f, ROUTE_SCALE};
        vk::Ctx::dispatch(c, p_router_, &rt, 1u, T_);
        B(c);
    }
    void record_mtp_moe(VkCommandBuffer c, uint32_t t) {
        dense(c, p_fp8_, M(t, "ffn_gate_shexp.weight"), xn_.addr, sg_.addr, FF, E, true);
        dense(c, p_fp8_, M(t, "ffn_up_shexp.weight"), xn_.addr, su_.addr, FF, E, true);
        const uint32_t np = T_ * MTP_TOPK;
        const uint32_t ps = dspark_pack_.pay_stride();
        const VkDeviceAddress cb_addr = mtp_cb_buf_.addr + uint64_t(t) * DSparkPack::NC * DSparkPack::DIM * 2u;
        PC_HVQ gu{cb_addr, pairs_.addr, xn_.addr, hpair_.addr, FF, E, np, 0u, ps, MTP_TOPK, 0u, 0u, SWIGLU_LIM};
        vk::Ctx::dispatch(c, p_gu12_, &gu, FF / 4u, np);
        B(c);
        PC_MoE sw{sh_.addr, sg_.addr, su_.addr, 0, 0u, T_ * FF, 0u, 0u, SWIGLU_LIM};
        vk::Ctx::dispatch(c, p_moe_, &sw, (T_ * FF + 255u) / 256u);
        PC_HVQ dn{cb_addr, pairs_.addr, hpair_.addr, part_.addr, E, FF, np, 2u * ps, 0u, MTP_TOPK, 0u, 0u, 0.0f};
        vk::Ctx::dispatch(c, p_dn12_, &dn, E / 4u, np);
        B(c);
        dense(c, p_fp8_, M(t, "ffn_down_shexp.weight"), sh_.addr, so_.addr, E, FF, true);
        B(c);
        PC_MoE tl{y_.addr, part_.addr, router_wts_.addr, so_.addr, 1u, 0u, MTP_TOPK, E, 0.0f};
        vk::Ctx::dispatch(c, p_moe_, &tl, E / 256u, T_);
        B(c);
        hc_post(c, y_.addr);
    }

    // ================= setup =================
    static uint64_t meminfo_kib(const char* key) {
        FILE* f = std::fopen("/proc/meminfo", "r");
        if (!f) return 0;
        char line[256];
        uint64_t v = 0;
        const size_t kl = std::strlen(key);
        while (std::fgets(line, sizeof line, f)) {
            if (std::strncmp(line, key, kl) == 0) { v = std::strtoull(line + kl, nullptr, 10); break; }
        }
        std::fclose(f);
        return v;
    }
    // amdgpu's TTM page pool keeps freed GTT pages that MemAvailable does not count; each debugfs read frees one batch.
    static void ttm_drain(const char* when) {
        uint64_t first = 0, last = 0;
        for (int i = 0; i < 4096; ++i) {
            FILE* f = std::fopen("/sys/kernel/debug/ttm/page_pool_shrink", "r");
            if (!f) return;
            unsigned long a = 0, b = 0;
            const int r = std::fscanf(f, "%*d: %lu/%lu", &a, &b);
            std::fclose(f);
            if (r < 1) break;
            if (a > (1ul << 60)) a = 0;
            if (i == 0) first = a;
            last = a;
            if (a == 0) break;
        }
        const uint64_t freed = first - std::min(first, last);
        if (freed >= 256) std::fprintf(stderr, "[ds41] ttm pool (%s): %.0f MiB of cached GTT pages released\n", when, double(freed) * 4096.0 / 1048576.0);
    }

    void load_pipelines() {
        auto P = [&](const char* f, uint32_t pb) { return ctx.pipeline(opt.shader_dir + "/" + f, pb, 64); };
        p_q4k_   = P("ds41_q4k_mv.spv",  sizeof(PC_Dense));
        p_bf16_  = P("ds41_bf16_mv.spv", sizeof(PC_Dense));
        p_fp8_   = P("ds41_fp8_mv.spv",  sizeof(PC_Dense));
        p_hc_    = P("ds41_hc.spv",      sizeof(PC_HC));
        p_misc_  = P("ds41_misc.spv",    sizeof(PC_Misc));
        p_kv_    = P("ds41_kv.spv",      sizeof(PC_KV));
        p_attn_  = P("ds41_attn.spv",    sizeof(PC_Attn));
        p_index_ = P("ds41_index.spv",   sizeof(PC_Index));
        p_router_= P("ds41_router.spv",  sizeof(PC_Router));
        p_gu12_  = P("ds41_hvq_gu_12.spv", sizeof(PC_HVQ));
        p_gu13_  = P("ds41_hvq_gu_13.spv", sizeof(PC_HVQ));
        p_dn12_  = P("ds41_hvq_dn_12.spv", sizeof(PC_HVQ));
        p_dn13_  = P("ds41_hvq_dn_13.spv", sizeof(PC_HVQ));
        p_moe_   = P("ds41_moe.spv",     sizeof(PC_MoE));
        p_engram_= P("ds41_engram.spv",  sizeof(PC_Engram));
        p_q4k_g_ = P("ds41_q4k_gemm.spv",  sizeof(PC_Dense));
        p_bf16_g_= P("ds41_bf16_gemm.spv", sizeof(PC_Dense));
        p_fp8_g_ = P("ds41_fp8_gemm.spv",  sizeof(PC_Dense));
        p_ggu12_ = P("ds41_hvq_ggu_12.spv", sizeof(PC_HVQG));
        p_ggu13_ = P("ds41_hvq_ggu_13.spv", sizeof(PC_HVQG));
        p_gdn12_ = P("ds41_hvq_gdn_12.spv", sizeof(PC_HVQG));
        p_gdn13_ = P("ds41_hvq_gdn_13.spv", sizeof(PC_HVQG));
        p_attn_pf_ = P("ds41_attn_pf.spv", sizeof(PC_Attn));
    }

    void load_trunk() {
        const std::string path = opt.model_dir + "/ds41_trunk_k4.safetensors";
        uint64_t data_start = 0;
        auto ts = parse_safetensors_header(path, data_start);
        auto emb = ts.find("token_embd.weight");
        if (emb == ts.end() || emb->second.nbytes != uint64_t(VOCAB_SIZE) * (E / 256u) * 144u)
            throw std::runtime_error("trunk: token_embd.weight missing or not Q4_K [129280 x 5120]");
        embd_off_ = data_start + emb->second.offset;
        // Resident set: everything but the DSpark towers (mtp.*) and the embedding table.
        std::vector<std::pair<std::string, STTensor>> keep;
        uint64_t total = 0;
        for (auto& [name, t] : ts) {
            if ((!want_dspark_ && name.rfind("mtp.", 0) == 0) || name == "token_embd.weight" || t.nbytes == 0) continue;
            keep.emplace_back(name, t);
        }
        std::sort(keep.begin(), keep.end(), [](const auto& a, const auto& b) { return a.second.offset < b.second.offset; });
        for (auto& [name, t] : keep) total = ((total + 255u) & ~uint64_t(255)) + t.nbytes;
        // The free VRAM carve (512 MiB, invisible to Linux) takes tensors first, first-fit; the rest go to one GTT
        // buffer. Every carve byte used is a byte of Linux RAM the expert pool gets instead.
        const uint64_t vtot = sysfs_u64("/sys/class/drm/card0/device/mem_info_vram_total");
        const uint64_t vuse = sysfs_u64("/sys/class/drm/card0/device/mem_info_vram_used");
        if (vtot > vuse + VRAM_MARGIN + (64ull << 20)) {
            const uint64_t sz = std::min<uint64_t>(total, vtot - vuse - VRAM_MARGIN) & ~((2ull << 20) - 1);
            try {
                trunk_vram_ = ctx.create(sz, true, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
                if (!(ctx.memprops.memoryTypes[trunk_vram_.mem_type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                    ctx.destroy(trunk_vram_);
                    trunk_vram_ = {};
                }
            } catch (const std::exception&) { trunk_vram_ = {}; }
        }
        std::vector<std::pair<int, uint64_t>> place(keep.size());   // (0 = carve / 1 = GTT, offset)
        uint64_t vtop = 0, gtop = 0;
        for (size_t i = 0; i < keep.size(); ++i) {
            const uint64_t nbytes = keep[i].second.nbytes, vo = (vtop + 255u) & ~uint64_t(255);
            if (trunk_vram_.buf && vo + nbytes <= trunk_vram_.size) { place[i] = {0, vo}; vtop = vo + nbytes; }
            else { const uint64_t go = (gtop + 255u) & ~uint64_t(255); place[i] = {1, go}; gtop = go + nbytes; }
        }
        trunk_buf = ctx.create(std::max<uint64_t>(gtop, 256u), true, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        auto read_into = [&](char* dst, uint64_t off, uint64_t nbytes, const std::string& name) {
            uint64_t done = 0;
            while (done < nbytes) {
                const ssize_t n = ::pread(fd, dst + done, std::min<uint64_t>(64ull << 20, nbytes - done), off_t(off + done));
                if (n <= 0) { ::close(fd); throw std::runtime_error("short read on trunk tensor " + name); }
                done += uint64_t(n);
            }
        };
        for (size_t i = 0; i < keep.size(); ++i) {
            const auto& [name, t] = keep[i];
            const vk::Buffer& b = place[i].first == 0 ? trunk_vram_ : trunk_buf;
            read_into(static_cast<char*>(b.map) + place[i].second, data_start + t.offset, t.nbytes, name);
            addr_[name] = b.addr + place[i].second;
            bytes_[name] = t.nbytes;
        }
        if (embd_map_) {   // token_embd rows into the lowmem tail: CPU lookups, no per-token disk read
            read_into(reinterpret_cast<char*>(embd_map_), embd_off_, emb->second.nbytes, "token_embd.weight");
        }
        ::close(fd);
        if (!embd_map_) {
            embd_fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (embd_fd_ < 0) throw std::runtime_error("cannot reopen " + path);
        }
        verify_trunk();
        std::fprintf(stderr, "[ds41] trunk resident: %zu tensors, %.2f GiB (%.0f MiB in the VRAM carve, %.2f GiB GTT); token_embd %s\n",
                     keep.size(), double(total) / double(1ull << 30), double(vtop) / double(1ull << 20), double(gtop) / double(1ull << 30),
                     embd_map_ ? "in /dev/ps5lowmem" : "read from disk");
    }

    // Byte-size checks: a wrong layout fails here by name instead of producing garbage.
    void verify_trunk() const {
        auto q4 = [](uint64_t rows, uint64_t cols) { return rows * (cols / 256u) * 144u; };
        auto need = [&](const std::string& n, uint64_t b) {
            auto it = bytes_.find(n);
            if (it == bytes_.end()) throw std::runtime_error("trunk: missing tensor " + n);
            if (it->second != b) throw std::runtime_error("trunk: " + n + " has " + std::to_string(it->second) + " B, expected " + std::to_string(b));
        };
        need("output.weight", q4(VOCAB_SIZE, E));
        need("output_norm.weight", E * 4u);
        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            need(p + "attn_norm.weight", E * 4u);
            need(p + "ffn_norm.weight", E * 4u);
            for (const char* h : {"hc_attn_", "hc_ffn_"}) {
                need(p + h + std::string("fn.weight"), uint64_t(MIX) * N_HC * E * 4u);
                need(p + h + std::string("base.weight"), MIX * 4u);
            }
            need(p + "attn_q_a.weight", q4(Q_LORA, E));
            need(p + "attn_q_a_norm.weight", Q_LORA * 4u);
            need(p + "attn_q_b.weight", q4(uint64_t(NH) * HD, Q_LORA));
            need(p + "attn_kv.weight", q4(HD, E));
            need(p + "attn_kv_a_norm.weight", HD * 4u);
            need(p + "attn_sinks.weight", NH * 4u);
            need(p + "attn_output_a.weight", uint64_t(O_GROUPS) * q4(O_LORA, (NH / O_GROUPS) * HD));
            need(p + "attn_output_b.weight", q4(E, uint64_t(O_GROUPS) * O_LORA));
            need(p + "ffn_gate_inp.weight", uint64_t(N_EXPERTS) * E * 2u);
            need(p + "exp_probs_b.bias", N_EXPERTS * 4u);
            need(p + "ffn_gate_shexp.weight", q4(FF, E));
            need(p + "ffn_up_shexp.weight", q4(FF, E));
            need(p + "ffn_down_shexp.weight", q4(E, FF));
            if (is_kv_src(l)) {
                need(p + "attn_compressor_kv.weight", uint64_t(HD) * E * 2u);
                if (ratio_of(l) > 1u) need(p + "attn_compressor_gate.weight", uint64_t(HD) * E * 2u);
                need(p + "attn_compressor_norm.weight", HD * 4u);
                need(p + "indexer.wk.weight", uint64_t(IK) * HD * 2u);
                need(p + "indexer.k_norm.weight", IK * 4u);
            }
            if (is_idx_src(l)) {
                need(p + "indexer.attn_q_b.weight", q4(uint64_t(IH) * IK, Q_LORA));
                need(p + "indexer.proj.weight", uint64_t(IH) * E * 2u);
            }
            if (l == 1u || l == 14u) {
                need(p + "engram_wkv.weight", uint64_t(ENGRAM_OUT) * ENGRAM_IN + uint64_t(ENGRAM_OUT / 32u) * (ENGRAM_IN / 32u));
                need(p + "engram_q.weight", uint64_t(N_HC) * E * 4u);
                need(p + "engram_k.weight", uint64_t(N_HC) * E * 4u);
            }
        }
    }

    VkDeviceAddress A(const std::string& n) const {
        auto it = addr_.find(n);
        if (it == addr_.end()) throw std::runtime_error("trunk tensor not resident: " + n);
        return it->second;
    }
    VkDeviceAddress L(uint32_t l, const char* n) const { return A("blk." + std::to_string(l) + "." + n); }

    void load_codebooks() {
        const std::string path = opt.model_dir + "/ds41_codebooks_f16.bin";
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) throw std::runtime_error("cannot open " + path);
        const size_t sz = size_t(f.tellg());
        f.seekg(0);
        cb_buf = ctx.create(sz, true);
        f.read(static_cast<char*>(cb_buf.map), std::streamsize(sz));
    }

    void load_ablit() {
        if (opt.ablit == "off") return;
        const std::string path = (opt.ablit == "auto" || opt.ablit == "on") ? (opt.model_dir + "/ds41_ablit_r2.safetensors") : opt.ablit;
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0) return;
        uint64_t data_start = 0;
        auto ts = parse_safetensors_header(path, data_start);
        if (!ts.count("Q") || !ts.count("scales")) return;
        if (ts["Q"].nbytes != uint64_t(E) * 2u * 4u || ts["scales"].nbytes != sizeof(ablit_scales_)) return;
        std::ifstream f(path, std::ios::binary);
        ablit_buf_ = ctx.create(ts["Q"].nbytes, true);
        f.seekg(std::streamoff(data_start + ts["Q"].offset));
        f.read(static_cast<char*>(ablit_buf_.map), std::streamsize(ts["Q"].nbytes));
        f.seekg(std::streamoff(data_start + ts["scales"].offset));
        f.read(reinterpret_cast<char*>(ablit_scales_.data()), std::streamsize(sizeof(ablit_scales_)));
        ablit_avail_ = true;
        ablit_sc_ = (opt.ablit == "on") ? std::max(opt.ablit_scale, 1.0f) : opt.ablit_scale;
    }

    // Small state prefers the VRAM carve; anything >= 16 MiB (the 1M-context KV caches, scores) goes to GTT so the
    // carve keeps its room for the trunk and RADV.
    vk::Buffer buf(uint64_t bytes) {
        bytes = std::max<uint64_t>(bytes, 256u);
        state_bytes_ += bytes;
        vk::Buffer b = bytes >= (16ull << 20) ? ctx.create(bytes, true, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) : ctx.create(bytes, true);
        if (b.map) std::memset(b.map, 0, bytes);
        return b;
    }

    uint32_t nb_cap() const { return (opt.max_ctx + CAND_BS - 1u) / CAND_BS + 1u; }   // candidate blocks per row (ratio 1)
    static uint64_t sysfs_u64(const char* path) {
        uint64_t v = 0;
        if (FILE* f = std::fopen(path, "r")) { if (std::fscanf(f, "%llu", reinterpret_cast<unsigned long long*>(&v)) != 1) v = 0; std::fclose(f); }
        return v;
    }

    // /dev/ps5lowmem (scripts/console/s31/ps5lowmem.c): firmware-reserved RAM outside the page allocator, mapped
    // write-back, CPU only. Plan budget: token_embd (355 MiB) at the tail, the rest is the expert L2 tier.
    void open_lowmem() {
        if (!opt.use_lowmem || opt.lowmem_dev.empty()) return;
        lowmem_bytes_ = sysfs_u64("/sys/module/ps5lowmem/parameters/tier_bytes") & ~uint64_t(4095);
        const uint64_t ebytes = (uint64_t(VOCAB_SIZE) * (E / 256u) * 144u + 4095u) & ~uint64_t(4095);
        if (lowmem_bytes_ < ebytes) { std::fprintf(stderr, "[ds41] lowmem: module not loaded or too small; token_embd from disk\n"); lowmem_bytes_ = 0; return; }
        lowmem_fd_ = ::open(opt.lowmem_dev.c_str(), O_RDWR | O_CLOEXEC);
        if (lowmem_fd_ < 0) { std::fprintf(stderr, "[ds41] lowmem: open %s failed; token_embd from disk\n", opt.lowmem_dev.c_str()); lowmem_bytes_ = 0; return; }
        const uint64_t off = lowmem_bytes_ - ebytes;
        void* p = ::mmap(nullptr, ebytes, PROT_READ | PROT_WRITE, MAP_SHARED, lowmem_fd_, off_t(off));
        if (p == MAP_FAILED) { std::fprintf(stderr, "[ds41] lowmem: mmap failed; token_embd from disk\n"); return; }
        embd_map_ = static_cast<uint8_t*>(p);
        embd_map_bytes_ = ebytes;
        tier_bytes_ = off;   // [0, off) for the tier
    }

    // S31 expert tier in the rest of lowmem: evicted experts stay one memcpy away instead of an SSD read.
    void enable_tier() {
        if (!tier_bytes_ || tier_bytes_ < max_slot_) { tier_bytes_ = 0; return; }
        try {
            streamer_->enable_tier(opt.lowmem_dev, tier_bytes_, opt.tier_threads, opt.tier_window);
            std::fprintf(stderr, "[ds41] lowmem tier: %.0f MiB (%u expert slots)\n", double(tier_bytes_) / double(1ull << 20),
                         uint32_t(tier_bytes_ / max_slot_));
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[ds41] lowmem tier OFF: %s\n", ex.what());
            tier_bytes_ = 0;
        }
    }

    void init_state() {
        const uint64_t F = 4u, T = MAX_NB;
        for (int i = 0; i < 2; ++i) { hc_buf_[i] = buf(T * N_HC * E * F); pre_buf_[i] = buf(T * N_HC * F); }
        x_in_ = buf(T * E * F);   mix_ = buf(T * MIX * F);  post_ = buf(T * N_HC * F); comb_ = buf(T * 16u * F);
        x_ = buf(T * E * F);      xn_ = buf(T * E * F);     kv_ = buf(T * HD * F);
        qr_ = buf(T * Q_LORA * F); q_ = buf(T * NH * HD * F); o_ = buf(T * NH * HD * F);
        low_ = buf(T * O_GROUPS * O_LORA * F); attn_out_ = buf(T * E * F);
        ckv_ = buf(T * HD * F); csc_ = buf(T * HD * F); pooled_ = buf(T * HD * F); ktmp_ = buf(T * IK * F);
        iq_ = buf(T * IH * IK * F); iw_ = buf(T * IH * F);
        score_ = buf(T * uint64_t(opt.max_ctx) * F); idx_ = buf(T * ITOPK * F);
        cand_ = buf(T * (1u + CAND_TOPK) * 4u);
        cand_blk_ = buf(T * uint64_t(nb_cap()) * F);
        router_ids_ = buf(T * TOP_K * 4u); router_wts_ = buf(T * TOP_K * F); res_bits_ = buf(16u * 4u);
        pairs_ = buf(T * TOP_K * 16u); hpair_ = buf(T * TOP_K * FF * F); part_ = buf(T * TOP_K * E * F);
        sg_ = buf(T * FF * F); su_ = buf(T * FF * F); sh_ = buf(T * FF * F); so_ = buf(T * E * F); y_ = buf(T * E * F);
        for (int i = 0; i < 2; ++i) erow_raw_[i] = buf(T * ENGRAM_COLS * 136u);
        erows_ = buf(T * ENGRAM_IN * F); ekv_ = buf(T * uint64_t(ENGRAM_OUT) * F);
        logits_ = buf(T * uint64_t(VOCAB_SIZE) * F); amax_v_ = buf(T * 256u * F); amax_i_ = buf(T * 256u * 4u); argmax_out_ = buf(T * 4u);
        for (uint32_t l = 0; l < N_LAYERS; ++l) win_[l] = buf(uint64_t(SWA + PF_T) * HD * F);
        for (uint32_t s = 0; s < 4u; ++s) {
            const uint32_t ratio = s < 3u ? 2u : 1u, ngcap = opt.max_ctx / ratio + 2u;
            ckv_cache_[s] = buf(uint64_t(ngcap) * 288u);
            idxk_cache_[s] = buf(uint64_t(ngcap) * 72u);
            cpend_kv_[s] = buf(uint64_t(ratio) * HD * F);
            cpend_sc_[s] = buf(uint64_t(ratio) * HD * F);
        }
        // RoPE frequency tables, the reference v41_rope_freq expression in f32 (glibc powf/logf ~ CUDA's).
        for (int k = 0; k < 2; ++k) {
            freq_[k] = buf(32u * F);
            float* f = freq_[k].as<float>();
            const float theta = k ? 160000.0f : 10000.0f;
            const uint32_t osl = k ? 65536u : 0u, dim = N_ROT;
            const float factor = 16.0f, beta_fast = 32.0f, beta_slow = 1.0f;
            for (uint32_t i = 0; i < N_ROT / 2u; ++i) {
                float fr = 1.0f / std::pow(theta, float(2u * i) / float(dim));
                if (osl > 0u) {
                    const float lt = 2.0f * std::log(theta);
                    float low = std::floor(float(dim) * std::log(float(osl) / (beta_fast * 2.0f * float(M_PI))) / lt);
                    float high = std::ceil(float(dim) * std::log(float(osl) / (beta_slow * 2.0f * float(M_PI))) / lt);
                    low = std::max(low, 0.0f);
                    high = std::min(high, float(dim - 1u));
                    float ramp = (float(i) - low) / std::max(high - low, 1e-3f);
                    ramp = std::min(std::max(ramp, 0.0f), 1.0f);
                    const float smooth = 1.0f - ramp;
                    fr = fr / factor * (1.0f - smooth) + fr * smooth;
                }
                f[i] = fr;
            }
        }
    }

    void open_expert_pack() {
        const std::string path = opt.model_dir + "/ds41_hvq16.pack";
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("cannot open " + path);
        struct { char magic[8]; uint32_t version, n_layers, n_experts, n_slots; } hdr{};
        if (::pread(fd, &hdr, sizeof hdr, 0) != ssize_t(sizeof hdr) || std::memcmp(hdr.magic, "DS41HVQ1", 8) != 0 ||
            hdr.n_layers != N_LAYERS || hdr.n_experts != N_EXPERTS || hdr.n_slots != N_LAYERS * N_EXPERTS) {
            ::close(fd);
            throw std::runtime_error("invalid DS41HVQ1 pack header: " + path);
        }
        // Directory: n_slots x <QIIII> (file offset, slot bytes, w1, w3, w2) in layer-major order from byte 24.
        std::vector<uint8_t> dir(size_t(hdr.n_slots) * 24u);
        if (::pread(fd, dir.data(), dir.size(), 24) != ssize_t(dir.size())) { ::close(fd); throw std::runtime_error("short pack directory"); }
        ::close(fd);
        auto ent = [&](uint32_t i, uint64_t& off, uint32_t& len, uint32_t& w1, uint32_t& w3, uint32_t& w2) {
            const uint8_t* p = dir.data() + size_t(i) * 24u;
            std::memcpy(&off, p, 8); std::memcpy(&len, p + 8, 4); std::memcpy(&w1, p + 12, 4); std::memcpy(&w3, p + 16, 4); std::memcpy(&w2, p + 20, 4);
        };
        // gate/up payload = 32 B header + 2304 f16 gains + 2304 x 960 B index stream (+ 2304 x 80 B 13th-bit plane)
        const uint32_t base12 = 32u + FF * 2u + FF * ((E / 8u) * 12u / 8u);
        uint64_t cb_off = 0;
        for (uint32_t l = 0; l < N_LAYERS; ++l) {
            LayerVQ& v = lvq_[l];
            uint64_t off; uint32_t len, w1, w3, w2;
            ent(l * N_EXPERTS, off, len, w1, w3, w2);
            v.base = off; v.slot_bytes = len; v.w1 = w1; v.w3 = w3; v.w2 = w2;
            for (uint32_t e = 1; e < N_EXPERTS; ++e) {   // the streamer addresses slots as base + e * slot_bytes
                uint64_t o2; uint32_t l2, a, b, c;
                ent(l * N_EXPERTS + e, o2, l2, a, b, c);
                if (o2 != off + uint64_t(e) * len || l2 != len || a != w1 || b != w3 || c != w2)
                    throw std::runtime_error("pack: layer " + std::to_string(l) + " slots are not uniform");
            }
            if (w1 != 0u || len % 4096u) throw std::runtime_error("pack: unexpected slot geometry");
            v.ext = w3 >= base12 + FF * ((E / 8u + 7u) / 8u);
            v.cb_off = cb_off;
            cb_off += uint64_t(v.ext ? 8192u : 4096u) * 8u * 2u;
            max_slot_ = std::max(max_slot_, len);
        }
        if (cb_off > cb_buf.size) throw std::runtime_error("codebook file smaller than the 40 layers need");
    }

    void alloc_pool() {
        ttm_drain("pool");
        const uint64_t avail = meminfo_kib("MemAvailable:") * 1024ull, cma = meminfo_kib("CmaFree:") * 1024ull;
        const uint64_t reserve = uint64_t(opt.reserve_mib) << 20;
        uint64_t want = (avail > cma + reserve) ? avail - cma - reserve : 0;
        if (opt.pool_gib > 0.0) want = std::min<uint64_t>(want, uint64_t(opt.pool_gib * double(1ull << 30)));
        spc_ = uint32_t((1ull << 30) / max_slot_);
        n_slots_ = uint32_t(want / max_slot_);
        if (n_slots_ < 2u * MAX_NB * TOP_K)
            throw std::runtime_error("not enough free memory for the expert pool (MemAvailable " + std::to_string(avail >> 20) + " MiB)");
        pool_bytes_ = uint64_t(n_slots_) * max_slot_;
        try {
            slab_ = platform::map_udmabuf(pool_bytes_, uint64_t(spc_) * max_slot_);
            for (size_t c = 0; c < slab_.dmabufs.size(); ++c) {
                const uint64_t len = std::min<uint64_t>(uint64_t(spc_) * max_slot_, slab_.bytes - uint64_t(c) * spc_ * max_slot_);
                slab_chunks_.push_back(ctx.import_dmabuf(slab_.dmabufs[c], len));
            }
            slab_ptr_ = slab_.ptr;
            udmabuf_ = true;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[ds41] udmabuf pool unavailable (%s); falling back to a host import\n", ex.what());
            for (auto& b : slab_chunks_) ctx.destroy(b);
            slab_chunks_.clear();
            if (slab_.ptr) platform::unmap(slab_);
            void* p = ::mmap(nullptr, pool_bytes_, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
            if (p == MAP_FAILED) throw std::runtime_error("expert pool mmap failed");
            if (::mlock(p, pool_bytes_) != 0) { ::munmap(p, pool_bytes_); throw std::runtime_error("expert pool mlock failed"); }
            slab_ptr_ = p;
            for (uint64_t off = 0; off < pool_bytes_; off += uint64_t(spc_) * max_slot_)
                slab_chunks_.push_back(ctx.import_host(static_cast<char*>(p) + off, std::min<uint64_t>(uint64_t(spc_) * max_slot_, pool_bytes_ - off)));
        }
        StreamerConfig sc;
        sc.pack_path = opt.model_dir + "/ds41_hvq16.pack";
        sc.layers = N_LAYERS;
        sc.experts = N_EXPERTS;
        sc.slot_bytes = max_slot_;
        for (uint32_t l = 0; l < N_LAYERS; ++l) { sc.layer_base.push_back(lvq_[l].base); sc.layer_bytes.push_back(lvq_[l].slot_bytes); }
        sc.policy = Policy::LFU;
        sc.split = 4u;
        sc.iopoll = false;   // as the served Qwen/GLM engines (flash_engine.hpp, glm_flash.hpp): interrupt completions
        streamer_ = std::make_unique<ExpertStreamer>(sc, static_cast<std::byte*>(slab_ptr_), pool_bytes_);
        streamer_->cache().lfu_set_half_life(4.0);
        streamer_->cache().set_cycle(0.5);
    }

    VkDeviceAddress slot_addr(uint32_t s) const { return slab_chunks_[s / spc_].addr + uint64_t(s % spc_) * max_slot_; }

    // ================= host steps =================
    static float fp16_to_f32(uint16_t h) {
        const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
        uint32_t bits;
        if (e == 0) { if (m == 0) bits = s; else { const float v = std::ldexp(float(m), -24); return s ? -v : v; } }
        else if (e == 31) bits = s | 0x7F800000u | (m << 13);
        else bits = s | ((e + 112u) << 23) | (m << 13);
        float f;
        std::memcpy(&f, &bits, 4);
        return f;
    }
    // Q4_K row decode, expression-identical to ds4_quantfmt.c ds4_deq_q4_K.
    static void dequant_q4k_row(const uint8_t* src, float* dst, uint32_t K) {
        for (uint32_t b = 0; b < K / 256u; ++b) {
            const uint8_t* p = src + size_t(b) * 144u;
            uint16_t hd, hm;
            std::memcpy(&hd, p, 2); std::memcpy(&hm, p + 2, 2);
            const float d = fp16_to_f32(hd), dmin = fp16_to_f32(hm);
            const uint8_t* sc = p + 4;
            const uint8_t* qs = p + 16;
            for (uint32_t j = 0; j < 8u; ++j) {
                uint32_t si, mi;
                if (j < 4u) { si = sc[j] & 63u; mi = sc[j + 4u] & 63u; }
                else { si = (sc[j + 4u] & 0xFu) | ((sc[j - 4u] >> 6) << 4); mi = (sc[j + 4u] >> 4) | ((sc[j] >> 6) << 4); }
                const float ds = d * float(si), dm = dmin * float(mi);
                const uint8_t* qb = qs + (j >> 1) * 32u;
                const uint32_t sh = (j & 1u) * 4u;
                float* out = dst + b * 256u + j * 32u;
                for (uint32_t i = 0; i < 32u; ++i) out[i] = ds * float((qb[i] >> sh) & 0xFu) - dm;
            }
        }
    }
    void embed_rows(const uint32_t* toks, uint32_t nb) {
        const uint32_t row_bytes = (E / 256u) * 144u;
        std::vector<uint8_t> row(row_bytes);
        float* dst = x_in_.as<float>();
        for (uint32_t t = 0; t < nb; ++t) {
            const uint32_t id = toks[t] < VOCAB_SIZE ? toks[t] : 0u;
            if (embd_map_) {
                dequant_q4k_row(embd_map_ + uint64_t(id) * row_bytes, dst + size_t(t) * E, E);
                continue;
            }
            if (::pread(embd_fd_, row.data(), row_bytes, off_t(embd_off_ + uint64_t(id) * row_bytes)) != ssize_t(row_bytes))
                throw std::runtime_error("token_embd row read failed");
            dequant_q4k_row(row.data(), dst + size_t(t) * E, E);
        }
    }

    void submit_wait() {
        ctx.submit(cb, fence);
        ctx.wait_spin(fence);
    }

    // Router picks -> pinned, ready pool slots -> the (token, expert) pair table for this layer.
    void stream_experts(uint32_t l) {
        const uint32_t* ids = router_ids_.as<const uint32_t>();
        uint32_t* pairs = pairs_.as<uint32_t>();
        std::array<uint32_t, N_EXPERTS> slot_of;
        slot_of.fill(UINT32_MAX);
        auto& cache = streamer_->cache();
        for (uint32_t i = 0; i < T_ * TOP_K; ++i) {
            const uint32_t e = ids[i] < N_EXPERTS ? ids[i] : 0u;
            if (slot_of[e] != UINT32_MAX) continue;
            SlotCache::Lookup r{};
            for (int tries = 0; ; ++tries) {
                r = streamer_->request(l, e);
                if (r.slot != kNoSlot) break;
                streamer_->submit();
                streamer_->reap(true);
                if (tries > 100000) throw std::runtime_error("expert pool saturated");
            }
            cache.pin(r.slot);
            pinned_.push_back(r.slot);
            slot_of[e] = r.slot;
            if (r.hit) ++dec_hits; else ++dec_misses;
        }
        streamer_->submit();
        const uint64_t err0 = streamer_->stats().io_errors;
        for (uint32_t s : pinned_) {
            while (!cache.ready(s)) {
                streamer_->reap(true);
                if (streamer_->stats().io_errors != err0) throw std::runtime_error("expert read failed (layer " + std::to_string(l) + ")");
            }
        }
        for (uint32_t i = 0; i < T_ * TOP_K; ++i) {
            const uint32_t e = ids[i] < N_EXPERTS ? ids[i] : 0u;
            const uint64_t a = slot_addr(slot_of[e]);
            pairs[i * 4u + 0u] = uint32_t(a);
            pairs[i * 4u + 1u] = uint32_t(a >> 32);
            pairs[i * 4u + 2u] = i / TOP_K;
            pairs[i * 4u + 3u] = i % TOP_K;
        }
    }

    // ================= recording =================
    static void B(VkCommandBuffer c) { vk::Ctx::barrier(c); }

    void dense(VkCommandBuffer c, const vk::Pipeline& p, VkDeviceAddress w, VkDeviceAddress x, VkDeviceAddress y,
               uint32_t M, uint32_t K, bool round, uint32_t groups = 1u, uint64_t wgs = 0, uint32_t xg = 0, uint32_t yg = 0,
               uint32_t xs = 0, uint32_t ys = 0, uint32_t nb = 0) {
        if (!nb) nb = T_;
        PC_Dense pc{w, x, y, wgs, M, K, nb, xs ? xs : K * groups, ys ? ys : M * groups, xg, yg, round ? 1u : 0u};
        const vk::Pipeline* g = &p == &p_q4k_ ? &p_q4k_g_ : &p == &p_bf16_ ? &p_bf16_g_ : &p == &p_fp8_ ? &p_fp8_g_ : nullptr;
        if (nb > MAX_NB && g) {   // wide block: tiled GEMM (weights read once per 64 tokens)
            vk::Ctx::dispatch(c, *g, &pc, (M + 63u) / 64u, (nb + 63u) / 64u, groups);
            return;
        }
        vk::Ctx::dispatch(c, p, &pc, std::min(M, 32768u), (M + 32767u) / 32768u, groups);   // row = y * 32768 + x
    }
    void rmsnorm(VkCommandBuffer c, VkDeviceAddress x, VkDeviceAddress w, VkDeviceAddress y, uint32_t rows, uint32_t dim) {
        PC_Misc pc{x, w, y, 0u, 0u, dim, 0u, RMS_EPS, 1.0f, 0.0f, 0.0f};
        vk::Ctx::dispatch(c, p_misc_, &pc, rows);
    }
    void scale_round(VkCommandBuffer c, VkDeviceAddress x, VkDeviceAddress y, uint32_t n, float s) {
        PC_Misc pc{x, y, 0, 1u, n, 0u, 0u, 0.0f, s, 0.0f, 0.0f};
        vk::Ctx::dispatch(c, p_misc_, &pc, (n + 255u) / 256u);
    }
    void copy(VkCommandBuffer c, VkDeviceAddress x, VkDeviceAddress y, uint32_t n) {
        PC_Misc pc{x, y, 0, 4u, n, 0u, 0u, 0.0f, 1.0f, 0.0f, 0.0f};
        vk::Ctx::dispatch(c, p_misc_, &pc, (n + 255u) / 256u);
    }
    void rope(VkCommandBuffer c, VkDeviceAddress x, uint32_t rows, uint32_t n_head, uint32_t dim, uint32_t ratio,
              uint32_t pos_base, uint32_t pos_mul, bool inverse) {
        PC_KV pc{};
        pc.a = x; pc.freq = freq_[ratio ? 1 : 0].addr; pc.mode = 0u; pc.rows = rows; pc.dim = dim; pc.n_head = n_head;
        pc.n_rot = N_ROT; pc.inverse = inverse ? 1u : 0u; pc.pos_base = pos_base; pc.pos_mul = pos_mul;
        vk::Ctx::dispatch(c, p_kv_, &pc, n_head, rows);
    }
    void act_quant(VkCommandBuffer c, VkDeviceAddress x, uint32_t rows, uint32_t dim, uint32_t kind) {
        PC_KV pc{};
        pc.a = x; pc.mode = 1u; pc.rows = rows; pc.dim = dim; pc.kind = kind;
        vk::Ctx::dispatch(c, p_kv_, &pc, (rows * (dim / 32u) + 63u) / 64u);
    }
    void pack(VkCommandBuffer c, VkDeviceAddress x, VkDeviceAddress cache, uint32_t rows, uint32_t dim, uint32_t kind, uint32_t g_base) {
        PC_KV pc{};
        pc.a = x; pc.b = cache; pc.mode = 2u; pc.rows = rows; pc.dim = dim; pc.kind = kind; pc.g_base = g_base;
        const uint32_t blk = kind == 0u ? 16u : 32u;
        vk::Ctx::dispatch(c, p_kv_, &pc, (rows * (dim / blk) + 63u) / 64u);
    }
    void ablit(VkCommandBuffer c, VkDeviceAddress y, uint32_t l, uint32_t comp) {
        if (!ablit_enabled() || l >= ablit_layers) return;
        const float s = ablit_sc_ * ablit_scales_[l * 2u + comp];
        PC_Misc pc{y, ablit_buf_.addr, 0, 5u, 0u, E, 0u, 0.0f, 1.0f, s, s};
        vk::Ctx::dispatch(c, p_misc_, &pc, T_);
        B(c);
    }

    // hc_half: mix -> fused (pre/post/comb + x/xn from the incoming pre_mix) -> swap pre/pre_mix
    void hc_half(VkCommandBuffer c, uint32_t l, bool attn) {
        const char* fn = attn ? "hc_attn_fn.weight" : "hc_ffn_fn.weight";
        const char* sc = attn ? "hc_attn_scale.weight" : "hc_ffn_scale.weight";
        const char* bs = attn ? "hc_attn_base.weight" : "hc_ffn_base.weight";
        const char* nm = attn ? "attn_norm.weight" : "ffn_norm.weight";
        PC_HC m{};
        m.mode = 0u; m.E = E; m.rms_eps = RMS_EPS; m.p[0] = mix_.addr; m.p[1] = hc_a_->addr; m.p[2] = L(l, fn);
        vk::Ctx::dispatch(c, p_hc_, &m, MIX, T_);
        B(c);
        PC_HC f{};
        f.mode = 1u; f.E = E; f.iters = SINKHORN; f.rms_eps = RMS_EPS; f.hc_eps = HC_EPS;
        f.p[0] = pre_a_->addr; f.p[1] = post_.addr; f.p[2] = comb_.addr; f.p[3] = x_.addr; f.p[4] = xn_.addr;
        f.p[5] = mix_.addr; f.p[6] = hc_a_->addr; f.p[7] = pre_b_->addr; f.p[8] = L(l, sc); f.p[9] = L(l, bs); f.p[10] = L(l, nm);
        vk::Ctx::dispatch(c, p_hc_, &f, 1u, T_);
        B(c);
        std::swap(pre_a_, pre_b_);   // pre_b_ (pre_mix) now holds this half's pre
    }
    void hc_post(VkCommandBuffer c, VkDeviceAddress y) {
        PC_HC p{};
        p.mode = 2u; p.E = E; p.p[0] = hc_b_->addr; p.p[1] = y; p.p[2] = hc_a_->addr; p.p[3] = post_.addr; p.p[4] = comb_.addr;
        vk::Ctx::dispatch(c, p_hc_, &p, E / 256u, T_);
        B(c);
        std::swap(hc_a_, hc_b_);
    }

    void engram_apply(VkCommandBuffer c, uint32_t l) {
        if (!engram.active()) return;
        const uint32_t ei = l == 1u ? 0u : 1u;
        PC_Engram r{erow_raw_[ei].addr, erows_.addr, 0, 0, 0u, E, T_ * ENGRAM_COLS, 0u, RMS_EPS};
        vk::Ctx::dispatch(c, p_engram_, &r, T_ * ENGRAM_COLS);
        B(c);
        // wkv: official FP8 32x32 (e4m3 + e8m0 tiles) [25600 x 6144] -> bf16
        dense(c, p_fp8_, L(l, "engram_wkv.weight"), erows_.addr, ekv_.addr, ENGRAM_OUT, ENGRAM_IN, true);
        B(c);
        PC_Engram g{hc_a_->addr, ekv_.addr, L(l, "engram_q.weight"), L(l, "engram_k.weight"), 1u, E, 0u, 0u, RMS_EPS};
        vk::Ctx::dispatch(c, p_engram_, &g, N_HC, T_);
        B(c);
    }

    // Compressor on a KV-source layer: new groups -> norm -> indexer key (IDXK pack) and compressed KV (CKV pack).
    void compress_source(VkCommandBuffer c, uint32_t l) {
        const uint32_t ratio = ratio_of(l), s = uint32_t(src_slot(l));
        const uint32_t ng_before = pos0_ / ratio, ng_after = (pos0_ + T_) / ratio, np = ng_after - ng_before;
        if (ratio > 1u) {
            dense(c, p_bf16_, L(l, "attn_compressor_kv.weight"), xn_.addr, ckv_.addr, HD, E, false);
            dense(c, p_bf16_, L(l, "attn_compressor_gate.weight"), xn_.addr, csc_.addr, HD, E, false);
            B(c);
            if (snap_on_ && s < 3u) {
                const uint32_t pend = pos0_ % ratio;
                if (pend) {
                    copy(c, cpend_kv_[s].addr, snap_cpre_kv_[s].addr, HD);
                    copy(c, cpend_sc_[s].addr, snap_cpre_sc_[s].addr, HD);
                }
                copy(c, ckv_.addr, snap_cpre_kv_[s].addr + uint64_t(pend) * HD * 4u, T_ * HD);
                copy(c, csc_.addr, snap_cpre_sc_[s].addr + uint64_t(pend) * HD * 4u, T_ * HD);
                B(c);
            }
            PC_Index pc{ckv_.addr, csc_.addr, cpend_kv_[s].addr, cpend_sc_[s].addr, pooled_.addr, 0u, T_, pos0_, ratio, 0u, 0u, HD, 0u};
            vk::Ctx::dispatch(c, p_index_, &pc, 1u);
            B(c);
        } else {
            dense(c, p_bf16_, L(l, "attn_compressor_kv.weight"), xn_.addr, pooled_.addr, HD, E, true);
            B(c);
        }
        if (np == 0u) return;
        rmsnorm(c, pooled_.addr, L(l, "attn_compressor_norm.weight"), pooled_.addr, np, HD);   // latent (in place)
        B(c);
        // indexer key: k = k_norm(bf16(wk . latent)) -> rope(group pos) -> FP4/e8m0 pack
        dense(c, p_bf16_, L(l, "indexer.wk.weight"), pooled_.addr, ktmp_.addr, IK, HD, true, 1u, 0, 0u, 0u, HD, IK, np);
        B(c);
        rmsnorm(c, ktmp_.addr, L(l, "indexer.k_norm.weight"), ktmp_.addr, np, IK);
        B(c);
        rope(c, ktmp_.addr, np, 1u, IK, ratio, ng_before * ratio, ratio, false);
        rope(c, pooled_.addr, np, 1u, HD, ratio, ng_before * ratio, ratio, false);   // compressed KV: latent -> rope
        B(c);
        pack(c, ktmp_.addr, idxk_cache_[s].addr, np, IK, 1u, ng_before);
        pack(c, pooled_.addr, ckv_cache_[s].addr, np, HD, 0u, ng_before);
        B(c);
    }

    // Index source: q/w -> score every visible group of the KV source -> top-k (idx_ holds it for the next layers).
    void index_source(VkCommandBuffer c, uint32_t l) {
        const uint32_t ratio = ratio_of(l), src = uint32_t(kv_src_of(l)), s = uint32_t(src_slot(src));
        const uint32_t ng = (pos0_ + T_) / ratio;
        idx_topk_ = std::min(ITOPK, ng);
        if (ng == 0u) return;
        dense(c, p_q4k_, L(l, "indexer.attn_q_b.weight"), qr_.addr, iq_.addr, IH * IK, Q_LORA, true);
        dense(c, p_bf16_, L(l, "indexer.proj.weight"), xn_.addr, iw_.addr, IH, E, true);
        B(c);
        rope(c, iq_.addr, T_, IH, IK, ratio, pos0_, 1u, false);
        scale_round(c, iw_.addr, iw_.addr, T_ * IH, float(1.0 / std::sqrt(double(IK)) / std::sqrt(double(IH))));
        B(c);
        act_quant(c, iq_.addr, T_ * IH, IK, 1u);
        B(c);
        // C2: the candidate source (L20) scores its full row and writes the block lists; later index sources score
        // only the compact row of their lists (ns = min(2048 * 8, ng) items); top-k maps back to real groups.
        // Rows go through score -> candidates -> top-k MAX_NB at a time (the score buffer holds MAX_NB full rows).
        const bool uses_cand = l > CAND_SRC;
        const uint32_t n = uses_cand ? std::min(CAND_TOPK * CAND_BS, ng) : ng;
        const uint64_t lrow = uint64_t(1u + CAND_TOPK) * 4u;
        for (uint32_t r0 = 0; r0 < T_; r0 += MAX_NB) {
            const uint32_t nr = std::min(MAX_NB, T_ - r0), p0 = pos0_ + r0;
            const VkDeviceAddress cl = uses_cand ? cand_.addr + r0 * lrow : 0;
            PC_Index sc{iq_.addr + uint64_t(r0) * IH * IK * 4u, idxk_cache_[s].addr, iw_.addr + uint64_t(r0) * IH * 4u, score_.addr, cl,
                        1u, nr, p0, ratio, ng, 0u, CAND_BS, CAND_TOPK};
            vk::Ctx::dispatch(c, p_index_, &sc, (n + 255u) / 256u, nr);
            B(c);
            if (l == CAND_SRC) {
                PC_Index cd{score_.addr, cand_.addr + r0 * lrow, cand_blk_.addr, 0, 0, 3u, nr, p0, ratio, ng, nb_cap(), CAND_BS, CAND_TOPK};
                vk::Ctx::dispatch(c, p_index_, &cd, 1u, nr);
            }
            PC_Index tk{score_.addr, idx_.addr + uint64_t(r0) * idx_topk_ * 4u, 0, 0, cl, 2u, nr, p0, ratio, ng, idx_topk_, CAND_BS, CAND_TOPK};
            vk::Ctx::dispatch(c, p_index_, &tk, 1u, nr);
            B(c);
        }
    }

    void record_attn_layer(VkCommandBuffer c, uint32_t l) {
        const uint32_t ratio = ratio_of(l);
        if (l == 1u || l == 14u) engram_apply(c, l);
        if (dspark_on && l >= MTP_TARGET_FIRST && l < MTP_TARGET_FIRST + MTP_TOWERS) {
            const uint32_t rows = std::min(T_, SWA), src0 = T_ - rows;
            PC_HC hm{};
            hm.mode = 5u; hm.E = E; hm.iters = pos0_ + src0;
            hm.pad = ((l - MTP_TARGET_FIRST) << 16) | SWA;
            hm.p[0] = mainh_.addr;
            hm.p[1] = hc_a_->addr + uint64_t(src0) * N_HC * E * 4u;
            vk::Ctx::dispatch(c, p_hc_, &hm, E / 256u, rows);
            B(c);
        }
        hc_half(c, l, true);
        // ---- attn_in ----
        dense(c, p_q4k_, L(l, "attn_kv.weight"), xn_.addr, kv_.addr, HD, E, true);
        dense(c, p_q4k_, L(l, "attn_q_a.weight"), xn_.addr, qr_.addr, Q_LORA, E, true);
        B(c);
        const VkDeviceAddress stage = win_[l].addr + uint64_t(SWA) * HD * 4u;   // this block's window rows
        rmsnorm(c, kv_.addr, L(l, "attn_kv_a_norm.weight"), stage, T_, HD);
        rmsnorm(c, qr_.addr, L(l, "attn_q_a_norm.weight"), qr_.addr, T_, Q_LORA);
        B(c);
        rope(c, stage, T_, 1u, HD, ratio, pos0_, 1u, false);
        dense(c, p_q4k_, L(l, "attn_q_b.weight"), qr_.addr, q_.addr, NH * HD, Q_LORA, true);
        B(c);
        act_quant(c, stage, T_, HD, 0u);
        rope(c, q_.addr, T_, NH, HD, ratio, pos0_, 1u, false);
        B(c);
        mark(c, PC_PROJ);
        // ---- attn_cache ----
        uint32_t ng = 0u, topk = 0u;
        VkDeviceAddress comp = 0;
        if (ratio) {
            if (is_kv_src(l)) compress_source(c, l);
            if (is_idx_src(l)) index_source(c, l);
            mark(c, PC_COMP);
            const int src = kv_src_of(l);
            ng = (pos0_ + T_) / ratio;
            if (ng && idx_topk_) { comp = ckv_cache_[src_slot(uint32_t(src))].addr; topk = idx_topk_; }
        }
        PC_Attn pa{q_.addr, win_[l].addr, comp, idx_.addr, L(l, "attn_sinks.weight"), o_.addr,
                   pos0_, SWA, ng, std::max(topk, 1u), NH, win_from_[l], 0u, 0u, float(1.0 / std::sqrt(double(HD)))};
        if (!comp) pa.topk = 0u;
        if (T_ > MAX_NB) vk::Ctx::dispatch(c, p_attn_pf_, &pa, 1u, T_);   // wide: one workgroup per token, all heads
        else vk::Ctx::dispatch(c, p_attn_, &pa, NH, T_);
        B(c);
        {   // commit this block's last min(T, SWA) rows into the ring after the attention read the history
            const uint32_t nc = std::min(T_, SWA);
            PC_KV pc{};
            pc.a = win_[l].addr; pc.mode = 3u; pc.dim = HD; pc.pos_base = pos0_ + T_ - nc; pc.window = SWA; pc.g_base = T_ - nc;
            vk::Ctx::dispatch(c, p_kv_, &pc, nc);
        }
        mark(c, PC_ATTN);
        // ---- attn_out ----
        rope(c, o_.addr, T_, NH, HD, ratio, pos0_, 1u, true);
        B(c);
        const uint32_t gdim = (NH / O_GROUPS) * HD;   // 4096
        dense(c, p_q4k_, L(l, "attn_output_a.weight"), o_.addr, low_.addr, O_LORA, gdim, true, O_GROUPS,
              uint64_t(O_LORA) * (gdim / 256u) * 144u, gdim, O_LORA, NH * HD, O_GROUPS * O_LORA);
        B(c);
        dense(c, p_q4k_, L(l, "attn_output_b.weight"), low_.addr, attn_out_.addr, E, O_GROUPS * O_LORA, true);
        B(c);
        ablit(c, attn_out_.addr, l, 0u);
        hc_post(c, attn_out_.addr);
        mark(c, PC_OPROJ);
    }

    void record_ffn_pre(VkCommandBuffer c, uint32_t l) {
        hc_half(c, l, false);
        // resident-expert bitset for the cache-aware route bias (selection only; weights stay the exact probs)
        uint32_t* bits = res_bits_.as<uint32_t>();
        std::memset(bits, 0, 16u * 4u);
        if (rb_ != 0.0f) {
            auto& cache = streamer_->cache();
            for (uint32_t e = 0; e < N_EXPERTS; ++e) {
                const uint32_t s = cache.find(l, e);
                if ((s != kNoSlot && cache.ready(s)) || streamer_->tier_has(l, e)) bits[e >> 5] |= 1u << (e & 31u);
            }
        }
        PC_Router rt{xn_.addr, L(l, "ffn_gate_inp.weight"), L(l, "exp_probs_b.bias"), res_bits_.addr,
                     router_ids_.addr, router_wts_.addr, N_EXPERTS, E, TOP_K, T_, rb_, ROUTE_SCALE};
        if (T_ > MAX_NB && rlog_.addr) {   // wide: logits for the whole tile as one GEMM (gate weights read once per 64 rows)
            dense(c, p_bf16_, rt.w, xn_.addr, rlog_.addr, N_EXPERTS, E, false);
            B(c);
            rt.x = rlog_.addr;
            rt.w = 0;
        }
        vk::Ctx::dispatch(c, p_router_, &rt, 1u, T_);
        B(c);
    }

    void record_moe(VkCommandBuffer c, uint32_t l) {
        // shared expert: w1/w3 -> bf16 -> swiglu(clamp) -> bf16 -> w2 -> bf16 (+ ablation)
        dense(c, p_q4k_, L(l, "ffn_gate_shexp.weight"), xn_.addr, sg_.addr, FF, E, true);
        dense(c, p_q4k_, L(l, "ffn_up_shexp.weight"), xn_.addr, su_.addr, FF, E, true);
        // routed gate/up over every (token, expert) pair
        const LayerVQ& v = lvq_[l];
        const uint32_t np = T_ * TOP_K;
        PC_HVQ gu{cb_buf.addr + v.cb_off, pairs_.addr, xn_.addr, hpair_.addr, FF, E, np, v.w1, v.w3, TOP_K, 0u, 0u, SWIGLU_LIM};
        vk::Ctx::dispatch(c, v.ext ? p_gu13_ : p_gu12_, &gu, FF / 4u, np);
        B(c);
        PC_MoE sw{sh_.addr, sg_.addr, su_.addr, 0, 0u, T_ * FF, 0u, 0u, SWIGLU_LIM};
        vk::Ctx::dispatch(c, p_moe_, &sw, (T_ * FF + 255u) / 256u);
        PC_HVQ dn{cb_buf.addr + v.cb_off, pairs_.addr, hpair_.addr, part_.addr, E, FF, np, v.w2, 0u, TOP_K, 0u, 0u, 0.0f};
        vk::Ctx::dispatch(c, v.ext ? p_dn13_ : p_dn12_, &dn, E / 4u, np);
        B(c);
        dense(c, p_q4k_, L(l, "ffn_down_shexp.weight"), sh_.addr, so_.addr, E, FF, true);
        B(c);
        ablit(c, so_.addr, l, 1u);
        PC_MoE tl{y_.addr, part_.addr, router_wts_.addr, so_.addr, 1u, 0u, TOP_K, E, 0.0f};
        vk::Ctx::dispatch(c, p_moe_, &tl, E / 256u, T_);
        B(c);
        hc_post(c, y_.addr);
    }

    void record_head(VkCommandBuffer c) {
        PC_HC p{};
        p.mode = 3u; p.E = E; p.p[0] = x_.addr; p.p[1] = hc_a_->addr; p.p[2] = pre_b_->addr;
        vk::Ctx::dispatch(c, p_hc_, &p, E / 256u, T_);
        B(c);
        rmsnorm(c, x_.addr, A("output_norm.weight"), xn_.addr, T_, E);
        B(c);
        dense(c, p_q4k_, A("output.weight"), xn_.addr, logits_.addr, VOCAB_SIZE, E, false);
        B(c);
        PC_Misc a1{logits_.addr, amax_v_.addr, amax_i_.addr, 2u, VOCAB_SIZE, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
        vk::Ctx::dispatch(c, p_misc_, &a1, 256u, T_);
        B(c);
        PC_Misc a2{amax_v_.addr, amax_i_.addr, argmax_out_.addr, 3u, 256u, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
        vk::Ctx::dispatch(c, p_misc_, &a2, 1u, T_);
        B(c);
    }
};

} // namespace ps5lm::ds41
