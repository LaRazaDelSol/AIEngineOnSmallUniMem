// glm_flash.hpp -- GLM-5.3-Flash on the Qwen flash engine (fork of flash_engine.hpp, specialized; 2026-11-17).
//
// Owner directive: bring the Qwen3.8-Flash-Next engine over and fit GLM into it. Everything host-side is the flash
// engine's (S14-S35): 2 MiB hugetlb slab + early reserve + footprint, pool auto-sizing (reserve 256), SQPOLL streamer,
// one command buffer per token with gate A (resident experts start while the misses stream) and gate B, router + top-k
// on the GPU into uncached mailboxes, depth-1 predictor fused with the router (trained matrices pred_d{d}_l{l}.bf16),
// prefetch_max / min_w / pref_expire / deferred deep prefetch, S24 cache-aware routing with route_cand / route_keep /
// S35 shadow use + shadow fetch / tier bias, S25 chunk lookahead, S20 elastic KV, snapshots + S25 persistence, pool
// persistence (save_residency / warm), argmax on the GPU.
// GLM blocks (transformers modeling_glm5_next.py @59cbf794, docs/GLM53-FLASH-ENGINE-SPEC.md), kernels of runtime-glm:
//   45 layers: KDA at l % 4 != 3 (34), DSA = absorbed NoPE MLA (latent 512) at l % 4 == 3 (11); dense MLP 0-2, MoE 3-44
//   (288 experts top-8 by sigmoid + e_score bias, w = s / sum x 2.5, + 1 shared); mHC 4 x 4096 (Sinkhorn 20); head =
//   mean of the 4 streams -> norm -> lm_head. Layer 45 = MTP (nextn). Weights: yamz EXL3 pack (tools/glm/pack_glm.py).
#pragma once

#include "ps5lm/ds_engine.hpp"   // STFile / TRef, bf16f / f16f, the GLM push-constant structs (PcLin, PcMv, PcOps, ...)
#include "ps5lm/expert_streamer.hpp"
#include "ps5lm/platform.hpp"
#include "ps5lm/quant.hpp"
#include "ps5lm/vk.hpp"
#include "ps5lm/vision_cpu.hpp"
#include <dirent.h>

#include <fcntl.h>
#include <liburing.h>
#include <malloc.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <string>
#include <tuple>
#include <thread>
#include <vector>
#include <deque>
#include <type_traits>
#include <map>

namespace ps5lm::glmf {

namespace qn = ps5lm::q;
using ds::bf16f; using ds::f16f; using ds::STFile; using ds::TRef;
using ds::PcLin; using ds::PcMv; using ds::PcMv6; using ds::PcOps; using ds::PcHc; using ds::PcHad; using ds::PcAct; using ds::PcCmb;
using ds::PcXl; using ds::PcMoeB; using ds::XEnt; using ds::PairE;
using DsPcAttn = ds::PcAttn;

// S15: hugetlb count to restore if the process is killed by a signal (systemd stop, kill). The destructor never runs then,
// and the slab's 2 MiB pages stayed reserved as FREE hugepages (measured: 5,572 pages = 10.9 GiB): invisible to
// MemAvailable, so the next start sized a near-empty pool. Written by the engine, used by hugepage_signal_restore().
inline volatile long g_hugepages_restore = -1;
inline void hugepage_signal_restore(int sig) {  // async-signal-safe: open/write/close/_exit only
    const long n = g_hugepages_restore;
    if (n >= 0) {
        char b[24];
        int k = 0;
        long v = n;
        char t[24];
        do { t[k++] = char('0' + v % 10); v /= 10; } while (v && k < 23);
        int m = 0;
        while (k) b[m++] = t[--k];
        b[m++] = '\n';
        const int fd = ::open("/proc/sys/vm/nr_hugepages", O_WRONLY);
        if (fd >= 0) { ssize_t w = ::write(fd, b, size_t(m)); (void)w; ::close(fd); }
    }
    ::_exit(128 + sig);
}
using Clock = std::chrono::steady_clock;
inline double secs(Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double>(b - a).count(); }

// ---------------------------------------------------------------- GLM-5.3-Flash geometry (compile-time)
inline constexpr uint32_t L = 45, E = 288, K = 8, HID = 4096, HC = 4, HCH = HC * HID, TAB = 16;
inline constexpr uint32_t NH = 64, QR = 1536, KVR = 512, QK = 256, VD = 256, KH_ = 64, KD = 128, QKV = 8192, CONV = 3 * QKV,
                          FFN = 2048, DFFN = 12288, VOCAB = 154880, MOE0 = 3, NDSA = 11, NKDA = 34;
inline constexpr uint32_t PROJ = 2 * QKV + KH_;   // KDA per-token projection row (f_b | g_b | b)
inline constexpr uint32_t EOS = 154820;           // history sentinel only (no n-gram table in GLM)
inline constexpr float EPS = 1e-5f, HC_EPS = 1e-6f, ROUTE_SCALE = 2.5f;
inline constexpr uint32_t DENSE_MAX_CTX = 2051;   // index_topk 2048 / kpool 4 = 512 pools + tail 3: everything selected
inline constexpr uint32_t MAX_CTX = 1048576;      // config max_position_embeddings
inline constexpr uint32_t IDX_LIST = 2052;        // selection list per query: 512 pools x 4 + tail 3 (+ 1 pad)
inline constexpr uint32_t IDX_QG = 32;            // prefill queries per score / select pass (score rows in the scratch)
inline bool is_dsa(uint32_t l) { return l % 4 == 3; }
inline uint32_t dsa_i(uint32_t l) { return l / 4; }       // 3 -> 0 ... 43 -> 10, MTP (45) -> NDSA
inline uint32_t kda_i(uint32_t l) { return l - l / 4; }   // KDA layers in order -> 0..33
inline const char* PFX = "model.language_model.";

struct alignas(8) PcConv { uint64_t x, w, state, outp, state_out; uint32_t n; };
struct alignas(8) PcKda { uint64_t conv, proj, state, alog, dtb, normw, outp, state_out; float eps; };
struct alignas(8) PcRowput { uint64_t src, base, pos; uint32_t n, rowbytes; };
struct alignas(8) PcHcx { uint64_t mixes, base, scale, mix, h, normw, xa, xn; uint32_t n; float eps, hc_eps; uint32_t iters; };
struct alignas(8) PcStore { uint64_t addr; uint32_t val, pad; };
struct alignas(8) PcMvZ { uint64_t w, s, x, y; uint32_t K, fmt, outm, pad, xs, ys, zx, zy; };   // ds_mv_z.comp
struct alignas(8) PcHg { uint64_t w, x, y; uint32_t K, N, T, outm, wb, xs, ys, zx, zy, pad; };   // glm_hgemm.comp
struct alignas(8) PcWConv { uint64_t x, w, state, outp; uint32_t n, xs, os, nt; };   // w_gdn_conv.comp
struct alignas(8) PcWKda { uint64_t conv, proj, state, alog, dtb, normw, outp; float eps; uint32_t cs, ps, os, nt, pad; };   // w_kda_step.comp
struct alignas(8) PcEmbed { uint64_t emb, h; uint32_t T, pad; };   // glm_embed.comp
struct alignas(8) PcIdx { uint64_t a, b, c, d, pos; uint32_t sa, sb, sd, T; };            // glm_idx.comp (all modes)
struct alignas(8) PcRowpack { uint64_t src, base, pos; uint32_t n, cols; uint64_t ring; uint32_t flags, pad; };   // glm_rowpack.comp
struct alignas(8) PcArgmax { uint64_t logits, outp; uint32_t n, pad; };
struct alignas(8) PcGate { uint64_t flag, err, src0, dst0, src1, dst1, src2, dst2; uint32_t n0, n1, n2, ntok, sstr, dstr01, dstr2, pad; };
struct alignas(8) PcTopkG { uint64_t logits, mail; uint32_t n_exp, k, seq, pad; uint64_t bias; };
struct alignas(8) PcTopk2G { uint64_t logits, mail; uint32_t n_exp, k, seq, pad; uint64_t logits2, mail2; uint32_t seq2, pad2; uint64_t bias, bias2; };
struct Lin { uint64_t suh = 0, svh = 0, tab = 0; uint32_t k = 0, n = 0, K = 0, ks = 1; };   // EXL3 linear (ks = K slices)

struct EngineOptions {
    std::string dir = ".", shaders = "shaders", pack = "glm205";
    std::vector<std::pair<std::string, double>> mirrors;   // S23 --pack-mirror PATH[:MB/s]
    std::string tier_dev;           // S31 lowmem tier (/dev/ps5lowmem)
    uint64_t tier_mib = 0;
    uint32_t tier_threads = 4, tier_window = 64;
    double tier_min_score = 0;
    uint32_t tier_min_ctx = 0;
    float tier_bias = 1.0f;
    double pack_mbps = 6400;
    double pool_gib = 0;            // set from pool_mib
    uint64_t pool_mib = 0;          // 0 = auto: MemAvailable - CmaFree - pool_reserve_mib after everything else is resident
    uint32_t pool_floor_mib = 192;  // hard ceiling margin (S14: pinning past the edge hung the console)
    uint32_t pool_reserve_mib = 256;
    bool force_pool = false;
    bool slab_hugetlb = true;       // S14b 2 MiB hugetlb slab
    bool hp_early = true, hp_vmemmap = true;   // S18 early reserve
    bool pool_auto_ = false;
    bool size_classes = true;       // K2 / K3 slot classes
    int bits = 3;                   // EXL3 (map_pool's class logic)
    uint32_t predict = 1;           // depth of the GPU predictor (1 = fused with the router; 2 = + layer l+2)
    std::string pred_dir;           // trained predictors pred_d{d}_l{l}.bf16 [288][4096] (empty: <dir>/pred_glm if present)
    uint32_t prefetch_max = 6;      // predicted experts read per predicted layer (highest predicted weight first)
    bool prefetch_max_set = false;
    float prefetch_min_w = 0;       // ... with raw sigmoid score >= this
    bool cold_prefetch = false;
    bool pf_async = false;          // 2026-11-18: prefill MoE batches submitted without waiting (table ring, deferred unpin)
    bool pf_late = false;           // 2026-11-18: next-layer prefetch issued after this layer's demand reads landed
    bool pref_expire = true;        // S17: unused prefetches go to the LRU tail when their layer binds
    uint32_t defer_from = 0, defer_qd = 1;   // S17 idle-SSD deep prefetch
    double lfu_half_life = 4, cyc_beta = 0.5;   // S37 GLM defaults (decode LFU + cycle-aware eviction)
    uint32_t read_split = 1;
    int sqpoll_cpu = 0;             // flash engine default: SQPOLL thread on CPU 0 (-1 = syscall submit)
    bool iopoll = false;            // H1: polled NVMe completions (needs nvme.poll_queues > 0 on the kernel cmdline)
    // S24 cache-aware routing (GLM: selection score = sigmoid + e_score_bias, + bias on resident / in-flight experts)
    float route_bias = 0, route_mtp = 0;
    // 2026-11-17 displacement budget (replaces the additive bias when > 0): GLM's selection score is sigmoid + an
    // e_score_correction_bias of 5..14.5 (measured), so no additive or log-domain bonus has a fixed meaning. Quality
    // tracks the displaced share of the true top-K routing weight (S24/S35), so bound THAT: non-resident true top-K
    // experts (lowest weight first) are swapped for resident runners-up only while the displaced sigmoid weight stays
    // <= route_budget x the true top-K weight (Qwen's free band: <= 6%).
    float route_budget = 0;
    bool route_budget_sym = false;
    // window 4: positions 0..1 (the template prefix, GLM's attention sink) carried KL 0.7-1.8 under every lossy routing and
    // every later token attends to them: positions < route_sink always route exactly (decode and prefill)
    uint32_t route_sink = 16;
    bool staged = false;
    bool hcx2 = false;              // window 16: glm_hcx2 (the mHC Sinkhorn on 16 lanes instead of thread 0, bit-identical)
    bool pk16 = false;              // 2026-11-18: prefill GEMM (exl3_xmvl) in packed fp16 (2 FMAs / instruction, half the LDS bytes)
    bool prof_pf = false;           // --prof-pf: per-kernel GPU time of the prefill
    bool idx_score1 = false;        // --idx-score1: the old one-thread-per-pool prefill score kernel
    bool attn_hg = false;           // --attn-hg: the P5 head-grouped prefill attention instead of glm_attn_mq
    bool attn_mq1 = false;          // 2026-11-18: glm_attn_mq (1 head x 64 dims per lane) instead of glm_attn_mq4
    bool xl128 = false;             // 2026-11-18 --pk16: exl3_xmvl16 XL_W8 (256 threads x 128-pair entries)
    bool xlt84 = false;             // 2026-11-18 --pk16: exl3_xmvl16 XL_T84 (256 threads, 8 x 4 thread tile, <= 128 VGPRs)
    bool route_check = false;       // 2026-11-18: prefill routing with addv AND the per-expert lookups, count mismatches
    bool no_lin2 = false;           // 2026-11-18: decode linears one by one (no lin2 phase pairing)
    bool attn_dec_old = false;      // 2026-11-18: decode attention with glm_attn (one workgroup per head) instead of glm_attn_dq
    bool attn_dq4 = false;          // 2026-11-18: glm_attn_dq with 4 heads per lane x 256 threads (window 37) instead of dq2
    bool idx_dec_score1 = false;    // 2026-11-18: decode indexer score with MODE 2 (256 pools per WG) instead of SCORE2
    bool no_hgemm = false;          // --no-hgemm: the per-token ds_mv / ds_mv_z matvecs in the prefill
    bool nt4 = false;               // window 16: alternative matvec tiling (nt_tiles n-tiles per wave), bit-identical per output
    uint32_t nt_tiles = 4;          // with nt4: 4 (half the waves, measured slower) or 1 (twice the waves)
    // window 13 dynamic top-k (decode only, never at the sink): skip_w = drop routed experts whose weight (x2.5 scale) < this;
    // skip_miss_w = drop only NON-resident ones below this (a skipped miss = no read, no compute; weights not renormalised)
    // 2026-11-18 route_drop (decode, route_full): a resident runner-up the bias pulled in is NOT computed (weight 0, skipped);
    // the kept true picks keep s / sum(s over the true top-K) x 2.5 (no renormalisation). Offline (moe_quality.py, layer 20,
    // served weights): routed-MoE error vs exact 0.299 -> 0.202 at bias 0.3 with the same misses, and ~3.4 fewer experts
    // computed per layer (experts are near-orthogonal: a substitute only adds noise).
    bool route_drop = false;
    std::string vision_dir;          // 2026-11-18: dir of the HF shards holding model.visual.* (vision encoder on; "" = text only)
    std::string vis_cache;           // vision embeddings cache dir (bf16 rows per image hash; default <dir>/vis)
    uint32_t vis_slots = 0;          // slots borrowed for an encode (0 = what the largest segment needs)
    bool pool_true = false;          // 2026-11-18: bias substitutes are not counted as LFU uses (pool tracks true demand)
    // window 40: route_drop doubled KL (0.124 -> 0.263 at bias 0.3): dropping shrinks the MoE output norm to ~0.83x (the
    // model punishes a norm deficit; the substitute rule keeps ~1.04x). route_drop_norm: the kept true picks are scaled by
    // sqrt(sum s^2 over the true top-K / sum s^2 over the kept ones) = the expected norm for near-orthogonal experts.
    bool route_drop_norm = false;
    float skip_w = 0, skip_miss_w = 0;            // window 11: staged expert reads (gate/up + down header first, then the down trellis), gate B1/B2  // also cap the ADDED side: the swapped-in runners-up' weight <= route_budget x top-K
    bool route_pf = true;           // bias the prefill too (GLM measured: cold-pool prefill thrash without it)
    uint32_t route_cand = 16, route_keep = 0;
    uint32_t route_fetch = 0;
    float route_shadow = 0, route_shadow_fetch = 0;
    bool route_ready = false;
    std::string bias_map;           // per-layer bias "a-b:v,..."
    uint32_t pf_ahead = 512;        // S25 chunk lookahead (layer-major prefill)
    uint32_t max_ctx = DENSE_MAX_CTX;   // up to 1,048,576; above 2,051 the DSA indexer selects 512 pools + tail per query
    uint32_t kv_base = 0;           // S20 elastic KV: positions backed at start (0 = auto: 8192 when max_ctx is larger)
    uint32_t kvq = 0;               // latent rows: 0 = bf16 (exact), 8 = int8 + per-row step (528 B, C2), 4 = rotated int4 (272 B, C3)
    uint32_t snapshots = 0;         // prefix-reuse slots (each = the KDA state, ~152 MiB host memory)
    bool persist = false;
    uint32_t prefill_chunk = 4096;  // layer-major prefill tokens per chunk (S4: slices of 512 inside; S25 lookahead >= 1,024)
    bool mtp = false;               // layer 45 resident (MTP draft head)
    bool verify_on = false;         // 2026-12-07: enable 2-token verify without layer-45 MTP (for --pld)
    std::string mtp_eh_st;
    bool prof = false;              // no one-cb: per-section GPU timestamps
    bool prof2 = false;             // one-cb: a timestamp after every dispatch -> ms/token per kernel
    bool idx_dense = false;         // debug: the indexer selects every visible position (diagnosis of the selection)
    bool dump_moe = false;          // S15: MoE input of every layer per token (predictor training data)
    bool record_trace = false;
    bool spin_wait = false;
    bool mtp_class_share = true;
    double mtp_lfu_w = 1.0;
    bool onecb = true;
    bool vram_carve = true;
};

struct EngineStats {
    // S25 layer-major prefill anatomy: GPU time by phase (0 MoE, 1 GDN pre-step, 2 attention pre-step, 3 MTP KV fill) and
    // host time by job (0 n-gram rows + setup, 1 MoE pair tables, 2 router mails -> requests, 3 embedding rows)
    double pf_gpu[4] = {0, 0, 0, 0}, pf_host[4] = {0, 0, 0, 0};
    uint64_t pfa_issued = 0, pfa_used = 0, pfa_layers = 0, pfa_uniq = 0;  // S25 chunk lookahead: reads issued / later routed, layer sweeps, unique experts routed
    uint64_t wide_ents = 0, wide_pairs = 0;  // S21: expert-major entries / (token, k) pairs of the wide MoE
    uint64_t tokens = 0, demand = 0, pred_total = 0, pred_correct = 0, pref_issued = 0;
    double t_gpu = 0, t_io = 0, t_gpu_pure = 0, t_host = 0, t_ngram = 0;
    uint64_t rc_n = 0, rc_bad = 0;   // --route-check
    double pf_dwait = 0;             // --pf-async: waits for a table region (GPU behind the host)
    double pf_route = 0, pf_tab = 0;   // 2026-11-18: inside routed MoE: host routing of the chunk, host table building
    double pf_pre = 0, pf_moe = 0, pf_post = 0;   // S4 prefill wall split: attention + ffn input slices | routed MoE | combine  // t_ngram: wait for the n-gram batch (exposed part)
    uint64_t mtp_drafts = 0, mtp_demand = 0, mtp_pred_total = 0, mtp_pred_ok = 0, mtp_skipped = 0;
    uint64_t trt_issued = 0, trt_total = 0, trt_ok = 0;  // S19 token-route table: reads issued, guesses scored / right
    double t_mtp = 0, t_mtp_io = 0, t_mtp_fill = 0, t_verify = 0;
    double t_v_mail = 0, t_v_io = 0, t_v_tail = 0;   // 2026-11-20 verify split: waiting for mailboxes (GPU) / reads / the tail  // S16: wall time of MTP draft steps (incl. their expert I/O) / KV fills
    uint64_t spec_cycles = 0, spec_drafted = 0, spec_accepted = 0;  // S16 verify
    uint64_t prefill_chunks = 0;  // S20 batched prefill chunks
    // S16 wait anatomy (feed): per layer, class 0 = all experts ready, 1 = only prefetches in flight, 2 = >= 1 demand miss
    double wait_cls[3] = {0, 0, 0}, wait_by_dem[8] = {};
    uint64_t layers_cls[3] = {0, 0, 0}, layers_by_dem[8] = {}, n_dem = 0, n_pin = 0;
    // S17 prefetch outcome at the target layer's bind: [0] immediate (depth < defer_from), [1] deferred (idle SSD)
    uint64_t pref_used[2] = {0, 0}, pref_unused[2] = {0, 0}, pref_def_issued = 0, pref_def_dropped = 0;
    uint64_t early_total = 0, early_correct = 0, early_issued = 0;  // S17 early routing
    uint64_t rr_sel = 0, rr_swaps = 0, rr_miss_kept = 0;  // S24 cache-aware routing: biased selections, substituted experts, non-resident experts kept
    double rr_mass = 0;                 // ... and the true top-K weight share that was displaced (sum over selections)
    double rr_gain = 0;             // GLM budget: the sigmoid weight share the swapped-in runners-up carry (the added side)
    uint64_t skipped = 0;               // window 13 dynamic top-k: experts skipped in decode
    double skipped_w = 0;           // ... and their summed routing weight (x2.5 scale)
    uint64_t rr_shadow = 0;  // S35 shadow uses given to displaced experts
    uint64_t rr_bg = 0, rr_bg_dropped = 0;  // S24 background reads of displaced experts issued / dropped (queue full)
    double gate_t[3] = {0, 0, 0};  // S17 one-cb: GPU time spent waiting in gates A (resident), B (all ready), N (n-gram)
};

struct Dev {
    // Host-visible device memory for the resident tensors (S14 rewrite, memory is the I/O lever):
    //  * the FIRST chunk fills the free VRAM carve (512 MiB on the PS5, invisible to Linux otherwise; the old
    //    allocator put one 256 MiB chunk there and left ~247 MiB idle);
    //  * later chunks are GTT (DEVICE_LOCAL avoided explicitly), 128 MiB, FIRST-FIT across all chunks, and
    //    tensors larger than a chunk get an exact-size chunk (the old bump allocator abandoned every chunk's
    //    tail: 2.85 GiB of tensors occupied 3.4 GiB).
    struct Chunk { vk::Buffer b; uint64_t top = 0; };
    vk::Ctx* ctx;
    std::vector<Chunk> chunks;
    uint64_t used = 0, allocated = 0, vram_bytes = 0;
    uint64_t vram_margin = 48ull << 20;  // left for RADV internals (shaders, command/upload buffers) + the console
    static constexpr uint64_t kChunk = 128ull << 20;
    std::function<void(uint64_t)> before_gtt;
    static uint64_t sysfs_u64(const char* path) {
        uint64_t v = 0;
        if (FILE* f = std::fopen(path, "r")) { if (std::fscanf(f, "%llu", reinterpret_cast<unsigned long long*>(&v)) != 1) v = 0; std::fclose(f); }
        return v;
    }
    std::pair<uint64_t, void*> zalloc(uint64_t bytes) { auto r = alloc(bytes); std::memset(r.second, 0, bytes); return r; }
    std::pair<uint64_t, void*> alloc(uint64_t bytes, uint64_t align = 256) {
        for (auto& c : chunks) {  // first fit
            const uint64_t off = (c.top + align - 1) / align * align;
            if (off + bytes <= c.b.size) {
                c.top = off + bytes;
                used += bytes;
                return {c.b.addr + off, static_cast<uint8_t*>(c.b.map) + off};
            }
        }
        Chunk c;
        if (chunks.empty()) {  // VRAM carve first
            const uint64_t tot = sysfs_u64("/sys/class/drm/card0/device/mem_info_vram_total");
            const uint64_t use = sysfs_u64("/sys/class/drm/card0/device/mem_info_vram_used");
            if (tot > use + vram_margin + bytes && tot - use - vram_margin >= (64ull << 20)) {
                const uint64_t sz = (tot - use - vram_margin) & ~((2ull << 20) - 1);
                try {
                    c.b = ctx->create(sz, true, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
                    if (!(ctx->memprops.memoryTypes[c.b.mem_type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                        ctx->destroy(c.b);  // no CPU-visible VRAM type: fall through to GTT
                    } else {
                        vram_bytes = sz;
                    }
                } catch (const std::exception&) { c.b = {}; }
            }
        }
        if (!c.b.buf) {
            const uint64_t sz = std::max<uint64_t>((bytes + 4095) & ~4095ull, kChunk);
            if (before_gtt) before_gtt(sz);  // S18: the engine may hand early-reserved hugepages back first
            c.b = ctx->create(sz, true, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);  // GTT
        }
        allocated += c.b.size;
        c.top = bytes;
        used += bytes;
        chunks.push_back(c);
        return {c.b.addr, c.b.map};
    }
    VkBuffer buf_of(uint64_t addr, uint64_t& off) const {
        for (auto& c : chunks) if (addr >= c.b.addr && addr < c.b.addr + c.b.size) { off = addr - c.b.addr; return c.b.buf; }
        return VK_NULL_HANDLE;
    }
};

// S18: read a file straight into `dst` (e.g. a host-visible GTT mapping): no transient heap buffer. Returns false on a
// short read.
inline bool read_into(const std::string& p, void* dst, size_t bytes) {
    int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) return false;
    size_t got = 0;
    while (got < bytes) { ssize_t r = ::pread(fd, static_cast<uint8_t*>(dst) + got, bytes - got, off_t(got)); if (r <= 0) break; got += size_t(r); }
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
    return got == bytes;
}
inline std::vector<uint8_t> read_file(const std::string& p) {
    int fd = ::open(p.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("missing " + p);
    struct stat st;
    fstat(fd, &st);
    std::vector<uint8_t> b(size_t(st.st_size));
    size_t got = 0;
    while (got < b.size()) { ssize_t r = ::pread(fd, b.data() + got, b.size() - got, off_t(got)); if (r <= 0) break; got += size_t(r); }
    ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);  // S14: 2.6 GB of weight files must not linger as page cache
    ::close(fd);
    return b;
}

struct LW {
    uint64_t hc_attn_fn = 0, hc_attn_base = 0, hc_attn_scale = 0, hc_ffn_fn = 0, hc_ffn_base = 0, hc_ffn_scale = 0;
    uint64_t in_norm = 0, post_norm = 0;
    Lin qkv, o;                                                                       // KDA
    uint64_t conv_w = 0, fa = 0, fb = 0, ga = 0, gb = 0, bp = 0, alog = 0, dtb = 0, onorm = 0;
    Lin qa, qb, kva;                                                                  // DSA
    uint64_t qa_norm = 0, kva_norm = 0, wkbT = 0, wvb = 0;
    Lin iwq;                                                                          // indexer wq_b (EXL3 K4) [4096, 1536]
    uint64_t iwk = 0, igate = 0, iwp = 0, ikn_w = 0, ikn_b = 0, iape = 0;             // wk / compress_gate / weights_proj fp16, k_norm + ape fp32
    Lin mg, mu, md, sg, su, sd;                                                       // dense MLP / shared expert
    uint64_t gate_w = 0, ebias = 0;                                                   // router fp16 [288][4096], e_score bias fp32 [288]
};

class FlashEngine {
public:
    explicit FlashEngine(const EngineOptions& o) : o_(o), d_{&ctx_}, ne_(o.dir + "/" + o.pack + "_nonexpert.safetensors") {
        if (o_.max_ctx > MAX_CTX) o_.max_ctx = MAX_CTX;
        if (o_.kvq != 0 && o_.kvq != 8 && o_.kvq != 4) throw std::runtime_error("--kv: bf16, q8 or q4");
        idx_on_ = o_.max_ctx > DENSE_MAX_CTX;
        if (o_.idx_dense) {   // debug: every visible position attended (no selection), lists sized to the context
            if (o_.max_ctx > 16384) throw std::runtime_error("--idx-dense: max_ctx <= 16384");
            idx_list_ = ((o_.max_ctx + 255) & ~255u) + 4;
        }
        if (idx_on_ && o_.kv_base == 0) o_.kv_base = std::min<uint32_t>(8192, o_.max_ctx / 2);
        if (!(o_.kv_base > 0 && o_.kv_base < o_.max_ctx)) o_.prefill_chunk = std::min<uint32_t>(o_.prefill_chunk, 256);   // no elastic rows: resident
        if (idx_on_) o_.max_ctx = (o_.max_ctx + 255) & ~255u;   // S25 persistence granularity (kKvGran); dense stays <= 2051
        o_.pool_gib = o_.pool_mib ? double(o_.pool_mib) / 1024.0 : 0.0;
        if (o_.prefill_chunk > o_.max_ctx) o_.prefill_chunk = o_.max_ctx;
        load_geometry();
        if (o_.slab_hugetlb && o_.hp_early) early_reserve();
        d_.before_gtt = [this](uint64_t b) { guard_early(b); };
        load_weights();
        alloc_activations();
        map_pool();
        ek_init_pool();
        vision_init();
        load_pipelines();
        record();
        hist_ = {EOS, EOS};
        ::malloc_trim(0);
    }
    ~FlashEngine() {
        vkDeviceWaitIdle(ctx_.dev);
        if (o_.slab_hugetlb && prev_hugepages_ >= 0) set_hugepages(prev_hugepages_);
    }
    FlashEngine(const FlashEngine&) = delete;
    FlashEngine& operator=(const FlashEngine&) = delete;

    // ---- the runtime-glm driver API (glm_decode protocol): step / prefill at explicit positions
    uint32_t chunk() const { return o_.prefill_chunk; }
    double t_io = 0, t_gpu = 0;
    uint64_t hits = 0, misses = 0, skipped = 0, n_submit = 0;
    void sync_counters() {
        const auto& cs = st_->cache().stats();
        hits = cs.hits; misses = cs.misses;
        t_io = stats_.t_io; t_gpu = stats_.t_gpu;
    }
    uint32_t step(int64_t tok, uint32_t p, std::vector<float>* logits = nullptr) {
        if (p != pos()) throw std::runtime_error("glm_flash: step at position " + std::to_string(p) + ", engine at " + std::to_string(pos()));
        const uint32_t best = feed(tok, true);
        if (logits) logits->assign(this->logits(), this->logits() + VOCAB);
        sync_counters();
        return best;
    }
    uint32_t prefill(const int64_t* tok, uint32_t T, uint32_t p0, std::vector<float>* logits = nullptr) {
        if (p0 != pos()) throw std::runtime_error("glm_flash: prefill at position " + std::to_string(p0) + ", engine at " + std::to_string(pos()));
        const uint32_t best = prefill_chunk(tok, T);
        if (logits) logits->assign(this->logits(), this->logits() + VOCAB);
        sync_counters();
        return best;
    }
    // --prof: one-cb section split (GPU timestamps after every block, ms per decoded token)
    uint64_t io_bytes() const { return st_->stats().bytes_read; }
    void prof_report(uint64_t = 0) const {
        if (kv_pass_) {   // 2026-11-20: the verify pass, ms per pass (2 tokens)
            std::vector<std::pair<double, std::string>> v;
            double tot = 0;
            for (const auto& [n, tc] : kvt_) { v.push_back({tc.first, n}); tot += tc.first; }
            std::sort(v.rbegin(), v.rend());
            std::fprintf(stderr, "[glm] verify prof2 over %llu passes: %.2f ms/pass in %zu kernels\n", (unsigned long long)kv_pass_, 1e3 * tot / kv_pass_, v.size());
            for (size_t i = 0; i < v.size() && i < 30; ++i) {
                const auto& tc = kvt_.at(v[i].second);
                std::fprintf(stderr, "[glm]   %-34s %7.3f ms/pass  %5.1f%%  %4u x/pass  %6.1f us each\n", v[i].second.c_str(),
                             1e3 * v[i].first / kv_pass_, 100.0 * v[i].first / tot, tc.second, 1e6 * v[i].first / kv_pass_ / std::max(1u, tc.second));
            }
        }
        if (k_tok_) {
            std::vector<std::pair<double, std::string>> v;
            double tot = 0;
            for (const auto& [n, tc] : kt_) { v.push_back({tc.first, n}); tot += tc.first; }
            std::sort(v.rbegin(), v.rend());
            std::fprintf(stderr, "[glm] prof2 over %llu tokens: %.2f ms/token in %zu kernels\n", (unsigned long long)k_tok_, 1e3 * tot / k_tok_, v.size());
            for (size_t i = 0; i < v.size() && i < 30; ++i) {
                const auto& tc = kt_.at(v[i].second);
                std::fprintf(stderr, "[glm]   %-34s %7.3f ms/token  %5.1f%%  %4u x/token  %6.1f us each\n", v[i].second.c_str(),
                             1e3 * v[i].first / k_tok_, 100.0 * v[i].first / tot, tc.second, 1e6 * v[i].first / k_tok_ / std::max(1u, tc.second));
            }
        }
        if (!prof_tok_) return;
        static const char* nm[kSecN] = {"mHC attn-in", "KDA attention", "DSA attention", "mHC ffn-in", "dense MLP", "router+pred+shared",
                                        "gate A wait", "experts (resident)", "gate B wait", "experts (streamed)+combine", "head"};
        double tot = 0;
        for (double v : prof_t_) tot += v;
        std::fprintf(stderr, "[glm] prof over %llu tokens: %.2f ms/token GPU wall\n", (unsigned long long)prof_tok_, 1e3 * tot / prof_tok_);
        for (uint32_t i = 0; i < kSecN; ++i)
            if (prof_t_[i] > 0) std::fprintf(stderr, "[glm]   %-28s %7.2f ms  %5.1f%%\n", nm[i], 1e3 * prof_t_[i] / prof_tok_, 100.0 * prof_t_[i] / tot);
    }

    uint32_t pos() const { return uint32_t(hist_.size() - 2); }
    std::vector<int64_t> tokens() const { return {hist_.begin() + 2, hist_.end()}; }
    int64_t token_at(uint32_t i) const { return hist_[size_t(i) + 2]; }  // S23: history without the copy (PLD index)
    uint32_t max_ctx() const { return o_.max_ctx; }
    bool full() const { return NL_ == L; }
    const float* logits() const { return static_cast<const float*>(lg_.map); }
    uint32_t vocab() const { return VOCAB; }
    double resident_gib() const { return double(d_.used) / double(1ull << 30); }
    double allocated_gib() const { return double(d_.allocated) / double(1ull << 30); }
    double vram_gib() const { return double(d_.vram_bytes) / double(1ull << 30); }
    double pool_gib() const { return double(n_slots_) * slot_bytes_ / double(1ull << 30); }
    uint32_t pool_slots() const { return n_slots_; }
    ExpertStreamer& streamer() { return *st_; }
    EngineStats& stats() { return stats_; }
    const std::vector<std::vector<uint16_t>>& trace() const { return trace_; }
    const float* dump_area() const { return static_cast<const float*>(pDump_); }
    size_t dump_floats() const { return size_t(NL_ + 1) * HCH; }
    const float* moe_in() const { return static_cast<const float*>(pMoe_); }
    size_t moe_in_floats() const { return size_t(NL_) * HID; }

    // ---- recurrent state management (prefix reuse across requests) ----
    // Snapshot slots hold the recurrent state (KDA S, KDA conv) at a position p plus the tokens
    // 0..p-1. KV entries are NOT copied: a slot is restorable only while the KV cache still holds the same
    // tokens at positions [0, p) (kv_hist_ tracks what each KV position was last written with).
    void reset() {
        ctx_.run(cb_reset_);
        hist_ = {EOS, EOS};
        carry_release();
        ek_shrink(0);
    }
    uint32_t n_snapshots() const { return uint32_t(snaps_.size()); }
    void snapshot(uint32_t slot) {
        auto& sn = snaps_.at(slot);
        // GPU state -> 16 MiB HOST_CACHED staging -> plain heap memory (S14: snapshots used to be 113 MiB of pinned
        // GPU memory each; heap pages are movable, so they can even live in the KHO/CMA scratch the pool cannot use)
        if (sn.host.size() != rstate_bytes_) sn.host.resize(rstate_bytes_);
        for (size_t k = 0; k < seg_save_.size(); ++k) {
            ctx_.run(seg_save_[k]);
            const uint64_t off = uint64_t(k) * kSeg, len = std::min<uint64_t>(kSeg, rstate_bytes_ - off);
            std::memcpy(sn.host.data() + off, stage_.map, len);
        }
        sn.hist = hist_;
        sn.valid = true;
        sn.last_use = ++use_clock_;
    }
    // Tokens 0..p-1 of a slot, or empty if the slot is unusable (never taken, or KV overwritten since).
    std::vector<int64_t> snapshot_tokens(uint32_t slot) const {
        const auto& sn = snaps_.at(slot);
        if (!sn.valid) return {};
        const size_t p = sn.hist.size() - 2;
        if (kv_hist_.size() < p || !std::equal(sn.hist.begin() + 2, sn.hist.end(), kv_hist_.begin())) return {};
        return {sn.hist.begin() + 2, sn.hist.end()};
    }
    void touch_snapshot(uint32_t slot) { snaps_.at(slot).last_use = ++use_clock_; }
    uint64_t snapshot_last_use(uint32_t slot) const { return snaps_.at(slot).valid ? snaps_.at(slot).last_use : 0; }
    bool restore(uint32_t slot) {
        auto& sn = snaps_.at(slot);
        if (!sn.valid) return false;
        for (size_t k = 0; k < seg_restore_.size(); ++k) {
            const uint64_t off = uint64_t(k) * kSeg, len = std::min<uint64_t>(kSeg, rstate_bytes_ - off);
            std::memcpy(stage_.map, sn.host.data() + off, len);
            ctx_.run(seg_restore_[k]);
        }
        hist_ = sn.hist;
        sn.last_use = ++use_clock_;
        carry_release();
        ek_shrink(pos());
        return true;
    }

    // ---- S25 persistent context: the per-position caches and the recurrent state to / from files ----
    // What a position costs to recompute is ~3 ms of GPU; what it costs to read back is 19 KB. session_store.hpp keeps
    // conversations on the SSD with these primitives. File layout of the KV rows: blocks of kKvBlock positions, inside a
    // block one run per cache (allocation order), so rows append in place and every transfer is 4 KiB aligned
    // (kKvGran positions of any cache are a multiple of 4096 bytes). All of them run with the GPU idle.
    static constexpr uint32_t kKvGran = 256, kKvBlock = 4096;
    bool persist_ok() const { return stage_.buf && !kvb_.empty() && o_.max_ctx % kKvGran == 0 && rstate_bytes_ % 4096 == 0; }
    size_t kv_caches() const { return kvb_.size(); }
    uint64_t kv_per_pos(size_t i) const { return kvb_[i].per_pos; }
    uint64_t kv_row_bytes() const { uint64_t t = 0; for (auto& k : kvb_) t += k.per_pos; return t; }
    uint64_t rstate_bytes() const { return rstate_bytes_; }
    const std::vector<int64_t>& kv_tokens() const { return kv_hist_; }
    uint64_t kv_rows_backed() const { return kv_backed(); }
    int bits() const { return o_.bits; }
    uint64_t kv_file_off(size_t i, uint64_t row) const {
        uint64_t pre = 0;
        for (size_t j = 0; j < i; ++j) pre += kvb_[j].per_pos;
        return row / kKvBlock * kv_row_bytes() * kKvBlock + pre * kKvBlock + (row % kKvBlock) * kvb_[i].per_pos;
    }
    static void io_full(int fd, bool wr, uint8_t* p, uint64_t len, uint64_t off) {
        for (uint64_t done = 0; done < len;) {
            const ssize_t r = wr ? ::pwrite(fd, p + done, len - done, off_t(off + done)) : ::pread(fd, p + done, len - done, off_t(off + done));
            if (r <= 0) throw std::runtime_error(std::string("session file ") + (wr ? "write" : "read") + " failed: " + (r < 0 ? std::strerror(errno) : "short"));
            done += uint64_t(r);
        }
    }
    uint8_t* bounce() {
        if (!bounce_ && ::posix_memalign(reinterpret_cast<void**>(&bounce_), 4096, kSeg) != 0) throw std::runtime_error("bounce buffer");
        return bounce_;
    }
    // rows [lo, hi) of every cache <-> fd (lo, hi multiples of kKvGran, hi <= max_ctx)
    void kv_io(int fd, bool save, uint64_t lo, uint64_t hi) {
        if (hi <= lo) return;
        if (lo % kKvGran || hi % kKvGran || hi > o_.max_ctx) throw std::runtime_error("kv_io: unaligned row range");
        if (!save) ek_ensure(hi);
        else if (hi > kv_backed()) throw std::runtime_error("kv_io: rows beyond the backed range");
        uint8_t* bb = bounce();
        struct Part { size_t i; uint64_t boff, soff, len, foff; };
        std::vector<Part> parts;
        uint64_t used = 0;
        auto flush = [&]() {
            if (parts.empty()) return;
            if (!save) {
                for (auto& p : parts) io_full(fd, false, bb + p.soff, p.len, p.foff);
                std::memcpy(stage_.map, bb, used);
            }
            VkCommandBuffer cb = ctx_.cmd();
            vk::Ctx::begin(cb);
            xbar(cb);
            for (auto& p : parts) {
                uint64_t off = 0;
                VkBuffer b = kvb_[p.i].sparse ? kvb_[p.i].sparse : d_.buf_of(kvb_[p.i].addr, off);
                const VkBufferCopy rg = save ? VkBufferCopy{off + p.boff, p.soff, p.len} : VkBufferCopy{p.soff, off + p.boff, p.len};
                vkCmdCopyBuffer(cb, save ? b : stage_.buf, save ? stage_.buf : b, 1, &rg);
            }
            xbar(cb);
            vk::Ctx::barrier(cb);
            vk::Ctx::end(cb);
            ctx_.run(cb);
            vkFreeCommandBuffers(ctx_.dev, ctx_.pool, 1, &cb);
            if (save) {
                std::memcpy(bb, stage_.map, used);
                for (auto& p : parts) io_full(fd, true, bb + p.soff, p.len, p.foff);
            }
            parts.clear();
            used = 0;
        };
        for (size_t i = 0; i < kvb_.size(); ++i) {
            const uint64_t pp = kvb_[i].per_pos;
            for (uint64_t r = lo; r < hi;) {
                const uint64_t room = (kSeg - used) / (pp * kKvGran) * kKvGran;
                if (!room) { flush(); continue; }
                const uint64_t n = std::min({hi, (r / kKvBlock + 1) * kKvBlock, r + room}) - r;
                parts.push_back({i, r * pp, used, n * pp, kv_file_off(i, r)});
                used += n * pp;
                r += n;
            }
        }
        flush();
    }
    // the live recurrent state <-> fd (offset 0)
    void rstate_io(int fd, bool save) {
        uint8_t* bb = bounce();
        for (size_t k = 0; k < seg_save_.size(); ++k) {
            const uint64_t off = uint64_t(k) * kSeg, len = std::min<uint64_t>(kSeg, rstate_bytes_ - off);
            if (save) {
                ctx_.run(seg_save_[k]);
                std::memcpy(bb, stage_.map, len);
                io_full(fd, true, bb, len, off);
            } else {
                io_full(fd, false, bb, len, off);
                std::memcpy(stage_.map, bb, len);
                ctx_.run(seg_restore_[k]);
            }
        }
    }
    // an in-memory snapshot's recurrent state -> fd (no GPU work); false if the slot is not usable
    bool snapshot_write(uint32_t slot, int fd) {
        const auto& sn = snaps_.at(slot);
        if (!sn.valid || sn.host.size() != rstate_bytes_) return false;
        uint8_t* bb = bounce();
        for (uint64_t off = 0; off < rstate_bytes_; off += kSeg) {
            const uint64_t len = std::min<uint64_t>(kSeg, rstate_bytes_ - off);
            std::memcpy(bb, sn.host.data() + off, len);
            io_full(fd, true, bb, len, off);
        }
        return true;
    }
    // After kv_io(load) + rstate_io(load): the engine is at position toks.size() of that conversation; kv_toks = what the
    // KV rows now hold from position 0 (>= toks; in-memory snapshots past the first difference stop matching by themselves).
    void adopt(const std::vector<int64_t>& toks, const std::vector<int64_t>& kv_toks) {
        hist_.assign({int64_t(EOS), int64_t(EOS)});
        hist_.insert(hist_.end(), toks.begin(), toks.end());
        kv_hist_ = kv_toks;
        carry_release();
        ek_shrink(pos());
    }

    // ---- one token: ONE command buffer (S17), gate A / gate B per MoE layer ----
    void service() {
        st_->reap(false);
        if (o_.defer_from) pump_deferred();
        if (!rr_q_.empty()) rr_pump();
    }
    void ctl_fail() {
        if (vkGetFenceStatus(ctx_.dev, fence_) == VK_SUCCESS) {  // the GPU finished without publishing: a gate timed out
            vkResetFences(ctx_.dev, 1, &fence_);
            throw std::runtime_error("one-cb: GPU gate timed out (control error " + std::to_string(*ctlw(kCtlErr)) + ")");
        }
    }
    void wait_word(uint64_t off, uint32_t want) {
        for (uint32_t n = 1; *ctlw(off) != want; ++n) {
            service();
            if ((n & 0xFFFF) == 0) ctl_fail();
            __builtin_ia32_pause();
        }
    }
    uint32_t feed(int64_t tok, bool want_out) {
        carry_release();
        st_->tier_admit_enable(pos() >= o_.tier_min_ctx);  // S31
        ek_ensure(uint64_t(pos()) + 2);
        st_->cache().tick();
        st_->cache().decode_mode(true);
        if (pos() >= o_.max_ctx) throw std::runtime_error("context full");
        auto t_h0 = Clock::now();
        hist_.push_back(tok);
        embed_rows(&tok, 1, h_host_, 0);
        par_host_[0] = pos() - 1;       // this token's latent row
        ntab_host_[0] = pos();          // attention over rows 0 .. pos - 1 (dense: every cached latent)
        if (kv_hist_.size() < pos()) kv_hist_.resize(pos());
        kv_hist_[pos() - 1] = tok;
        if (o_.record_trace) trace_.emplace_back();
        for (uint32_t s = MOE0; s < L; ++s) {
            *ctlw(kCtlMail + uint64_t(s) * 256 + 128) = 0;
            *ctlw(stage(s) + 448) = 0;
            *ctlw(stage(s) + 452) = 0;
            *ctlw(stage(s) + 456) = 0;
            for (uint32_t dd = 1; dd <= o_.predict && dd < 4; ++dd) *ctlw(kCtlPmail + (uint64_t(dd) * L + s) * 256 + 128) = 0;
        }
        if (*ctlw(kCtlErr)) throw std::runtime_error("one-cb: control error set");
        __builtin_ia32_sfence();
        deferred_.clear();
        dq_head_ = 0;
        for (auto& v : pref_rec_) v.clear();
        pmail_host_ = ctlp_ + kCtlPmail;
        stats_.t_host += secs(t_h0, Clock::now());
        auto a = Clock::now();
        ctx_.submit(tok_cb_, fence_);
        ++n_submit;
        // layer MOE0's predicted experts (the dense layer MOE0-1 runs its router on its own ffn input)
        for (uint32_t dd = 1; dd <= o_.predict && MOE0 - 1 + dd < L; ++dd) wait_word(kCtlPmail + (uint64_t(dd) * L + MOE0 - 1 + dd) * 256 + 128, MOE0 + dd);
        prefetch(MOE0 - 1);
        st_->submit();
        for (uint32_t s = MOE0; s < L; ++s) {
            cur_layer_ = s;
            st_->cache().set_layer(s);   // S37 cycle-aware eviction + decode guard key off the layer being bound
            wait_word(kCtlMail + uint64_t(s) * 256 + 128, s + 1);  // PRE(s) done (and POSTMOE(s-1): its pins can go)
            stats_.t_gpu += secs(a, Clock::now());
            for (SlotId q : pinned_) st_->cache().unpin(q);
            pinned_.clear();
            uint32_t mail[32];
            {   // all 288 router logits (one 1.1 KB uncached read), routed on the host exactly as the GLM reference engine
                float lg[E];
                std::memcpy(lg, ctlp_ + kCtlLog + uint64_t(s) * kLogRow, sizeof lg);
                route_full(s, lg, mail, pos() - 1 < o_.route_sink ? 0.f : lb(s));
            }
            const float* mw = reinterpret_cast<const float*>(mail + 16);
            bool sub[K];
            for (uint32_t k = 0; k < K; ++k) sub[k] = rr_sub_[k];
            auto c = Clock::now();
            SlotId sl[K];
            for (uint32_t k = 0; k < K; ++k) if (mail[k] >= E) throw std::runtime_error("invalid expert id " + std::to_string(mail[k]) + " at layer " + std::to_string(s));
            if (o_.record_trace) for (uint32_t k = 0; k < K; ++k) trace_.back().push_back(uint16_t(mail[k]));
            uint32_t n_dem = 0, n_pin = 0;
            bool skip[K] = {};
            const bool may_skip = pos() - 1 >= o_.route_sink;
            for (uint32_t k = 0; k < K; ++k) {
                const SlotId f = st_->cache().find(s, uint16_t(mail[k]));
                if (may_skip && (((o_.route_drop || o_.route_drop_norm) && mw[k] <= 0.f) || (o_.skip_w > 0 && mw[k] < o_.skip_w) ||
                                 (o_.skip_miss_w > 0 && f == kNoSlot && mw[k] < o_.skip_miss_w))) {
                    skip[k] = true;
                    ++stats_.skipped;
                    stats_.skipped_w += mw[k];
                    continue;
                }
                if (f == kNoSlot) ++n_dem; else if (!st_->cache().ready(f)) ++n_pin;
            }
            for (int pass = 0; pass < 2; ++pass)   // resident first: a miss never evicts this layer's own pick
                for (uint32_t k = 0; k < K; ++k) {
                    if (skip[k]) { sl[k] = kNoSlot; continue; }
                    const bool present = st_->cache().find(s, uint16_t(mail[k])) != kNoSlot;
                    if (present != (pass == 0)) continue;
                    // pool_true: a substitute's lookup is speculative for the LFU (no use counted): the pool follows the
                    // model's true demand, not the bias's own picks (sim_served eng --true-only: +1.1%, disp 0.318 -> 0.316)
                    SlotCache::Lookup r = request_wait(s, uint16_t(mail[k]), false, o_.pool_true && sub[k]);
                    st_->cache().pin(r.slot);
                    pinned_.push_back(r.slot);
                    sl[k] = r.slot;
                    ++stats_.demand;
                }
            st_->submit();  // demand reads first
            expire_prefetches(s, mail);
            uint64_t ta[TAB] = {};
            for (uint32_t k = 0; k < K; ++k) ta[k] = !skip[k] && st_->cache().ready(sl[k]) ? slot_addr(sl[k]) : 0;
            std::memcpy(ctlp_ + stage(s), ta, sizeof ta);
            {   // flag A: resident experts start (gate/up/act/down) while the misses stream; their weights go with them
                float twa[TAB] = {};
                for (uint32_t k = 0; k < K; ++k) twa[k] = mw[k];
                std::memcpy(ctlp_ + stage(s) + 384, twa, sizeof twa);
            }
            __builtin_ia32_sfence();
            *ctlw(stage(s) + 448) = 1;
            for (uint32_t dd = 1; dd <= o_.predict && s >= MOE0 - 1 + dd; ++dd) {   // score the predictions made for layer s
                const uint32_t* pm = reinterpret_cast<const uint32_t*>(pmail_host_ + (uint64_t(dd) * L + s) * 256);
                for (uint32_t k = 0; k < K; ++k) {
                    ++stats_.pred_total;
                    for (uint32_t j = 0; j < K; ++j) if (pm[k] == mail[j]) { ++stats_.pred_correct; break; }
                }
            }
            for (uint32_t dd = 1; dd <= o_.predict && s + dd < L; ++dd) wait_word(kCtlPmail + (uint64_t(dd) * L + s + dd) * 256 + 128, s + dd + 1);
            // 2026-11-18 pf_late: the drive is work-conserving, so prefetches issued beside this layer's demand reads only
            // share its bandwidth with them (the GPU waits on the demand ones). Demand first, prefetch once they landed:
            // the demand reads finish at D/BW instead of (D+P)/BW, the prefetches still at (D+P)/BW.
            const bool pf_late = o_.pf_late && (n_dem + n_pin) > 0;
            if (!pf_late) {
                prefetch(s);
                st_->submit();
            }
            // the misses (re-request a failed read). Staged: first until every streamed expert's stage 1 landed -> tables +
            // flag B1 (gate/up/act start), then until all bytes landed -> flag B2 (down + combine). A read that fails after
            // B1 published its slot address cannot move: re-request into the same slot or fail the request.
            auto wait_misses = [&](bool stage1, bool published) {
                for (;;) {
                    bool all = true;
                    for (uint32_t k = 0; k < K; ++k) {
                        if (skip[k] || (stage1 ? st_->stage1_ready(sl[k]) : st_->cache().ready(sl[k]))) continue;
                        all = false;
                        if (st_->cache().state(sl[k]) == SlotState::Free) {
                            SlotCache::Lookup r = request_wait(s, uint16_t(mail[k]));
                            st_->cache().pin(r.slot);
                            pinned_.push_back(r.slot);
                            if (published && r.slot != sl[k]) throw std::runtime_error("staged expert read failed after gate B1 (slot moved)");
                            sl[k] = r.slot;
                        }
                    }
                    if (all) break;
                    st_->reap(true);
                    service();
                }
            };
            const bool stg = o_.staged && st_->staged();
            wait_misses(stg, false);
            if (stg) {
                uint64_t tsl[TAB] = {}, tb[TAB] = {};
                for (uint32_t k = 0; k < K; ++k) { tsl[k] = skip[k] ? 0 : slot_addr(sl[k]); tb[k] = ta[k] ? 0 : tsl[k]; }
                std::memcpy(ctlp_ + stage(s) + 128, tsl, sizeof tsl);
                std::memcpy(ctlp_ + stage(s) + 256, tb, sizeof tb);
                __builtin_ia32_sfence();
                *ctlw(stage(s) + 456) = 1;   // flag B1
                wait_misses(false, true);
            }
            if (pf_late) {
                prefetch(s);
                st_->submit();
            }
            st_->reap(false);
            {
                const double w = secs(c, Clock::now());
                stats_.t_io += w;
                const int cls = n_dem ? 2 : n_pin ? 1 : 0;
                stats_.wait_cls[cls] += w;
                ++stats_.layers_cls[cls];
                stats_.n_dem += n_dem;
                stats_.n_pin += n_pin;
                if (n_dem < 8) { stats_.wait_by_dem[n_dem] += w; ++stats_.layers_by_dem[n_dem]; }
                if (n_dem) ++misses_layers_;
            }
            uint64_t tsl[TAB] = {}, tb[TAB] = {};
            for (uint32_t k = 0; k < K; ++k) { tsl[k] = skip[k] ? 0 : slot_addr(sl[k]); tb[k] = ta[k] ? 0 : tsl[k]; }
            std::memcpy(ctlp_ + stage(s) + 128, tsl, sizeof tsl);
            std::memcpy(ctlp_ + stage(s) + 256, tb, sizeof tb);
            __builtin_ia32_sfence();
            *ctlw(stage(s) + 452) = 1;  // flag B: streamed experts + combine + shared + post
            a = Clock::now();
        }
        {  // tail: POSTMOE(44) + head + argmax
            VkResult r;
            while ((r = vkGetFenceStatus(ctx_.dev, fence_)) == VK_NOT_READY) { service(); __builtin_ia32_pause(); }
            vk::check(r, "vkGetFenceStatus");
            vkResetFences(ctx_.dev, 1, &fence_);
        }
        stats_.t_gpu += secs(a, Clock::now());
        for (SlotId p : pinned_) st_->cache().unpin(p);
        pinned_.clear();
        if (*ctlw(kCtlErr)) throw std::runtime_error("one-cb: GPU gate timed out");
        mh_ = hm_; mh_prev_ = 0;
        if (tsq1_) {
            auto ts = ctx_.read_ts(tsq1_, tsq1_n_);
            double gates = 0;
            for (uint32_t q = 1, gi = 0; q + 1 < tsq1_n_; q += 2, ++gi) {
                const double d = double(ts[q + 1] - ts[q]);
                gates += d;
                if (gi < gate_kind_.size()) stats_.gate_t[gate_kind_[gi]] += d * ctx_.ts_period_ns * 1e-9;
            }
            stats_.t_gpu_pure += (double(ts[tsq1_n_ - 1] - ts[0]) - gates) * ctx_.ts_period_ns * 1e-9;
        }
        {
            if (tsq3_) {
                auto t3 = ctx_.read_ts(tsq3_, tsq3_n_);
                for (uint32_t i = 1; i < tsq3_n_; ++i) kt_[k_name_[i]].first += double(t3[i] - t3[i - 1]) * ctx_.ts_period_ns * 1e-9;
                ++k_tok_;
            }
            if (tsq2_) {
                auto t2 = ctx_.read_ts(tsq2_, tsq2_n_);
                for (uint32_t i = 1; i < tsq2_n_; ++i) prof_t_[prof_sec_[i]] += double(t2[i] - t2[i - 1]) * ctx_.ts_period_ns * 1e-9;
                ++prof_tok_;
            }
        }
        ++stats_.tokens;
        if (st_->stats().io_errors > 64) throw std::runtime_error("expert I/O errors");
        (void)want_out;
        return static_cast<uint32_t*>(arg_.map)[0];
    }

    // ---- layer-major prefill of T <= prefill_chunk tokens at pos() (each layer's routed experts read once per chunk) ----
    uint32_t prefill_chunk(const int64_t* tok, uint32_t T) {
        if (T == 0 || T > o_.prefill_chunk) throw std::runtime_error("prefill: chunk size");
        const uint32_t p0 = pos();
        if (p0 + T > o_.max_ctx) throw std::runtime_error("context full");
        st_->tier_admit_enable(false);   // (the arena pages stay bound across consecutive chunks; feed() releases them)  // S31: no pool -> tier copies during a prefill
        ek_ensure(uint64_t(p0) + T + 2);
        st_->cache().decode_mode(false);
        batch_grow(T);
        {   // bf16 rows straight into the staging buffer; glm_embed expands them to the 4 streams in the first layer's buffer
            for (uint32_t t = 0; t < T; ++t) embed_bf16(tok[t], bemb_host_ + uint64_t(t) * HID);
        }
        for (uint32_t t = 0; t < T; ++t) { bntab_host_[t] = p0 + t + 1; st_->cache().tick(); }
        if (kv_hist_.size() < p0 + T) kv_hist_.resize(p0 + T);
        for (uint32_t t = 0; t < T; ++t) kv_hist_[p0 + t] = tok[t];
        pf_chunk_ = T;
        pf_p0_ = p0;
        pf_release();
        if (o_.prof_pf) {
            if (!pfq_) pfq_ = ctx_.timestamps(kPfqCap);
            pf_on_ = true;
            pf_tokens_ += T;
        }
        for (uint32_t l = 0; l < L; ++l) layer_b(l, T, p0);
        pf_on_ = false;
        vk::Ctx::on_dispatch = nullptr;
        pf_release();
        if (mtp_on()) mtp_fill_chunk(T, p0);
        mh_ = hm_; mh_prev_ = 0;
        VkCommandBuffer cb = begin();   // head of the last token only
        const uint64_t hl = bh_ + uint64_t(T - 1) * HCH * 4;
        ops(cb, 2, hl, meanw_, hm_, 0, HID, 0, 0, HID / 128);
        rms(cb, hm_, w_norm_, xn_, HID);
        lin(cb, head_, xn_, lg_.addr, false);
        PcArgmax am{lg_.addr, arg_.addr, VOCAB, 0};
        vk::Ctx::dispatch(cb, pAm_, &am, 1);
        vk::Ctx::barrier(cb);
        submit(cb);
        for (uint32_t t = 0; t < T; ++t) hist_.push_back(tok[t]);
        stats_.tokens += T;
        ++stats_.prefill_chunks;
        if (st_->stats().io_errors > 64) throw std::runtime_error("expert I/O errors");
        return static_cast<uint32_t*>(arg_.map)[0];
    }

    static void xbar(VkCommandBuffer cb) {  // compute <-> transfer (vk::Ctx::barrier orders compute -> compute only)
        VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
        mb.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        mb.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        mb.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_TRANSFER_BIT;
        mb.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT;
        VkDependencyInfo di{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
        di.memoryBarrierCount = 1;
        di.pMemoryBarriers = &mb;
        vkCmdPipelineBarrier2(cb, &di);
    }

    // ---- S25 chunk lookahead (--pf-ahead) ----
    // The layer-major prefill learns a layer's experts only when that layer's router has run, so the reads of layer s
    // started during PRE(s) and the MoE of layer s then waited for the rest: 0.5-0.9 ms of every 3.4-3.8 ms prefill
    // token, with the SSD idle through every MoE (measured S25: busy 56-70%). A 4,096-token chunk uses 400-475 of a
    // layer's 512 experts and consecutive chunks of one document use nearly the same ones, so when the MoE of layer
    // s - 1 is released to the GPU the experts layer s used in the previous chunk (every expert, for the first chunk)
    // are read ahead, pinned until PRE(s) has made its own requests. Speculative lookups: no LFU use is counted, and a
    // wrong guess is the next victim once unpinned. Routing and arithmetic are untouched (exact routing stays exact).
    // Chunks of fewer than kPfAheadMin tokens are left alone.
    void pf_release() {
        for (SlotId q : pf_pins_) st_->cache().unpin(q);
        pf_pins_.clear();
    }
    void pf_lookahead(uint32_t s) {
        // Only for chunks that use most of a layer's experts: a 128-token chunk uses about 200 of 512, and reading the
        // other 300 per layer made a short append after a restart take 8.4 s instead of 3 (measured S25).
        if (!o_.pf_ahead || s >= NL_ || pf_chunk_ < kPfAheadMin) return;
        auto th = Clock::now();
        auto& cc = st_->cache();
        if (pf_cnt_.empty()) { pf_cnt_.assign(uint64_t(L) * E, 0); pf_seen_.assign(L, 0); pf_mark_.assign(E, 0); }
        pf_release();
        std::fill(pf_mark_.begin(), pf_mark_.end(), 0);
        std::vector<std::pair<uint32_t, uint16_t>> cand;
        for (uint32_t e = 0; e < E; ++e) {
            const uint32_t c = pf_seen_[s] ? pf_cnt_[uint64_t(s) * E + e] : 1;
            if (!c) continue;
            const SlotId r = cc.find(s, e);
            if (r != kNoSlot) { cc.pin(r); pf_pins_.push_back(r); continue; }  // resident: must not be this batch's victim
            cand.push_back({c, uint16_t(e)});
        }
        std::sort(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        const uint32_t ev = cc.evictable_in_class(cc.layer_class(s));
        const uint32_t budget = std::min<uint32_t>(o_.pf_ahead, ev > 64 ? ev - 64 : 0);
        uint32_t n = 0;
        for (const auto& ce : cand) {
            if (n >= budget) break;
            const auto r = st_->request(s, ce.second, true, true);
            if (r.slot == kNoSlot) break;
            cc.pin(r.slot);
            pf_pins_.push_back(r.slot);
            pf_mark_[ce.second] = 1;
            ++n;
        }
        st_->submit();
        stats_.pfa_issued += n;
        stats_.pfa_layers += 1;
        stats_.t_host += secs(th, Clock::now());
    }
    // layer s of an N-token chunk has been routed (lm_mail_): remember its experts for the next chunk, drop the pins
    void pf_note(uint32_t s, uint32_t N) {
        if (!o_.pf_ahead || s >= NL_) return;
        if (N < kPfAheadMin) { pf_release(); return; }  // keep the last large chunk's sets
        if (pf_cnt_.empty()) { pf_cnt_.assign(uint64_t(L) * E, 0); pf_seen_.assign(L, 0); pf_mark_.assign(E, 0); }
        uint32_t* row = pf_cnt_.data() + uint64_t(s) * E;
        std::fill(row, row + E, 0u);
        const uint32_t* m = lm_mail_.data() + uint64_t(s) * N * K;
        for (uint64_t q = 0; q < uint64_t(N) * K; ++q) ++row[m[q]];
        for (uint32_t e = 0; e < E; ++e) { stats_.pfa_used += pf_mark_[e] && row[e]; stats_.pfa_uniq += row[e] != 0; pf_mark_[e] = 0; }
        pf_seen_[s] = 1;
        pf_release();
    }
    SlotCache::Lookup request_wait(uint32_t layer, uint32_t expert, bool cold = false, bool spec = false) {
        SlotCache::Lookup r;
        uint64_t idle = 0;
        Clock::time_point t0;
        while ((r = st_->request(layer, expert, cold, spec)).slot == kNoSlot) {
            if (!pf_pins_.empty()) { pf_release(); continue; }  // S25: lookahead pins never starve a demand request
            st_->reap(true);
            if (st_->in_flight()) { idle = 0; continue; }
            if (idle++ == 0) t0 = Clock::now();
            else if ((idle & 0x3FF) == 0 && secs(t0, Clock::now()) > 2.0)
                throw std::runtime_error("expert pool saturated at layer " + std::to_string(layer) + ": every slot of its size class is pinned (" +
                                         std::to_string(st_->cache().stats().saturated) + " refused lookups)");
        }
        return r;
    }
    // ---- S24 cache-aware routing, GLM-specialized ----
    // mail = a HOST COPY of the mailbox row: ids[16] sorted by the model's selection score s + e_score_bias, w[16] = raw
    // sigmoid s. On return its first K entries are the kept experts in rank order, weights s / sum(s over kept) x 2.5
    // (Glm5NextTextTopkRouter on the kept set). bias > 0: resident (or in-flight unless route_ready) experts and experts
    // chosen by earlier tokens of the batch (also[]) get + bias on the selection score; tier residents + bias x tier_bias.
    // route_keep: the top ranks are never displaced. S35 shadow use / shadow fetch for displaced true top-K experts.
    std::vector<float> lbias_;
    float lb(uint32_t l) const { return l < lbias_.size() ? lbias_[l] : o_.route_bias; }
    void build_lbias() {
        lbias_.assign(L + 1, o_.route_bias);
        if (o_.route_mtp > 0) lbias_[L] = o_.route_mtp;
        const std::string& m = o_.bias_map;
        size_t at = 0;
        while (at < m.size()) {
            size_t c = m.find(',', at); if (c == std::string::npos) c = m.size();
            unsigned a = 0, b = 0; float v = 0;
            if (std::sscanf(m.substr(at, c - at).c_str(), "%u-%u:%f", &a, &b, &v) == 3)
                for (unsigned l = a; l <= b && l <= L; ++l) lbias_[l] = v;
            at = c + 1;
        }
    }
    bool route_on(uint32_t s) const { return lb(s) > 0; }
    // the GPU top-k delivers route_cand candidates always: the host re-sorts them on its own sigmoid (exact routing), and
    // the cache-aware choice needs more than K
    uint32_t kr(uint32_t) const { return std::min<uint32_t>(16, std::max(o_.route_cand, K)); }
    void route_select(uint32_t s, uint32_t* mail, float bias, const uint32_t* also = nullptr, uint32_t n_also = 0) {
        const uint32_t C = kr(s);
        float* w = reinterpret_cast<float*>(mail + 16);
        {   // raw router logits -> s = sigmoid on the host (the old host routing's expression), then the model's order
            const float* ebr = ebias_host_.data() + uint64_t(s) * E;
            std::pair<float, uint32_t> o[16];
            float sv[16];
            for (uint32_t c = 0; c < C; ++c) {
                sv[c] = mail[c] < E ? 1.0f / (1.0f + std::exp(-w[c])) : 0.f;
                o[c] = {mail[c] < E ? sv[c] + ebr[mail[c]] : -std::numeric_limits<float>::infinity(), c};
            }
            std::sort(o, o + C, [&](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : mail[a.second] < mail[b.second]; });
            uint32_t ids[16]; float ws[16];
            for (uint32_t c = 0; c < C; ++c) { ids[c] = mail[o[c].second]; ws[c] = sv[o[c].second]; }
            for (uint32_t c = 0; c < C; ++c) { mail[c] = ids[c]; w[c] = ws[c]; }
        }
        if (bias <= 0) {  // exact routing: the GPU's top-K, renormalised
            float tot = 0;
            for (uint32_t k = 0; k < K; ++k) tot += w[k];
            for (uint32_t k = 0; k < K; ++k) w[k] = w[k] / (tot + 1e-20f) * ROUTE_SCALE;
            return;
        }
        const float* eb = ebias_host_.data() + uint64_t(s) * E;
        float sc[16];
        bool keep[16] = {}, res[16] = {};
        for (uint32_t c = 0; c < C; ++c) {
            if (mail[c] >= E) { sc[c] = -std::numeric_limits<float>::infinity(); continue; }
            sc[c] = w[c] + eb[mail[c]];
            const SlotId f = st_->cache().find(s, uint16_t(mail[c]));
            res[c] = f != kNoSlot && (!o_.route_ready || st_->cache().ready(f));
            for (uint32_t j = 0; j < n_also && !res[c]; ++j) res[c] = also[j] == mail[c];
            if (c < o_.route_keep) sc[c] = std::numeric_limits<float>::infinity();
            else if (res[c]) sc[c] += bias;
            else if (st_->tier_has(s, mail[c])) { sc[c] += bias * o_.tier_bias; res[c] = o_.tier_bias >= 1.0f; }  // S31
        }
        for (uint32_t n = 0; n < K; ++n) {  // the K best scores; ties go to the higher true rank
            uint32_t b = C;
            for (uint32_t c = 0; c < C; ++c) if (!keep[c] && (b == C || sc[c] > sc[b])) b = c;
            keep[b] = true;
        }
        uint32_t ids[K], n = 0;
        float ww[K], sum = 0, top = 0, lost = 0;
        for (uint32_t c = 0; c < C; ++c) {
            if (c < K) top += w[c];
            if (!keep[c]) {
                if (c < K) {
                    lost += w[c];
                    if (o_.route_shadow > 0 && s != L && mail[c] < E) {  // S35: the pool keeps the true demand
                        st_->cache().shadow_use(s, uint16_t(mail[c]), double(o_.route_shadow) * double(K) * double(w[c]) / double(std::max(top, 1e-20f)));
                        ++stats_.rr_shadow;
                        if (o_.route_shadow_fetch > 0 && st_->cache().find(s, uint16_t(mail[c])) == kNoSlot &&
                            st_->cache().expert_score_now(s, uint16_t(mail[c])) >= o_.route_shadow_fetch) {
                            if (rr_q_.size() >= 96) { rr_q_.erase(rr_q_.begin(), rr_q_.begin() + 32); stats_.rr_bg_dropped += 32; }
                            rr_q_.push_back({s, uint16_t(mail[c])});
                        }
                    }
                    if (o_.route_fetch && !o_.route_shadow_fetch && s != L && mail[c] < E) {
                        if (rr_q_.size() >= 96) { rr_q_.erase(rr_q_.begin(), rr_q_.begin() + 32); stats_.rr_bg_dropped += 32; }
                        rr_q_.push_back({s, uint16_t(mail[c])});
                    }
                }
                continue;
            }
            ids[n] = mail[c]; ww[n] = w[c]; sum += w[c]; ++n;
            if (c >= K) ++stats_.rr_swaps;
            if (!res[c]) ++stats_.rr_miss_kept;
        }
        for (uint32_t k = 0; k < K; ++k) { mail[k] = ids[k]; w[k] = ww[k] / (sum + 1e-20f) * ROUTE_SCALE; }
        ++stats_.rr_sel;
        stats_.rr_mass += top > 0 ? lost / top : 0;
    }
    // GLM routing over ALL 288 experts (Glm5NextTextTopkRouter + the old GLM engine's cache-aware rule, bit-identical at
    // bias 0): s = sigmoid(logit) (host expression), selection score s + e_score_bias, + bias on resident / in-flight (or
    // tier) experts and on experts earlier tokens of the batch chose (also[]); route_keep: the top R by the model's own
    // score are never displaced (S24 keep = the old --route-protect); S35 shadow use / shadow fetch for displaced true
    // top-K experts. Out: mail ids[0..K) in selection order, weights mail[16..16+K) = s / sum(s) x 2.5.
    // addv (prefill, 2026-11-18): the per-expert score add of the cache-aware path, precomputed by the caller (resident or
    // picked earlier in the chunk: + bias, tier: + bias * tier_bias) = the same adds without 288 lookups + an `also` scan
    // per token (5.6 s of a 7.5k prefill). Residency cannot change meanwhile (nothing reaps during the routing loop).
    bool rr_sub_[K] = {};   // route_full: kept expert k is a bias substitute (not in the model's true top-K)
    void route_full(uint32_t s, const float* lg, uint32_t* mail, float bias, const uint32_t* also = nullptr, uint32_t n_also = 0, const float* addv = nullptr) {
        const float* eb = ebias_host_.data() + uint64_t(s) * E;
        float sg[E], tr[E], sc[E];
        for (uint32_t e = 0; e < E; ++e) { sg[e] = 1.0f / (1.0f + std::exp(-lg[e])); tr[e] = sg[e] + eb[e]; sc[e] = tr[e]; }
        auto topk = [&](const float* v, uint32_t* idx, uint32_t n) {   // first max in index order = ties to the lower id
            bool used[E] = {};
            for (uint32_t k = 0; k < n; ++k) {
                uint32_t b = 0; float bv = -INFINITY;
                for (uint32_t e = 0; e < E; ++e) if (!used[e] && v[e] > bv) { bv = v[e]; b = e; }
                used[b] = true; idx[k] = b;
            }
        };
        uint32_t idx[K];
        bool dropk[K] = {};
        for (uint32_t k = 0; k < K; ++k) rr_sub_[k] = false;
        float denom = -1.f;   // route_drop: the true top-K's sum
        if (o_.route_budget > 0 && bias > 0) {   // displacement budget (bias only marks the layer as routed)
            topk(tr, idx, K);
            float top = 0;
            for (uint32_t k = 0; k < K; ++k) top += sg[idx[k]];
            auto resident = [&](uint32_t e) {
                const SlotId f = st_->cache().find(s, uint16_t(e));
                bool r = f != kNoSlot && (!o_.route_ready || st_->cache().ready(f));
                for (uint32_t j = 0; j < n_also && !r; ++j) r = also[j] == e;
                return r || (o_.tier_bias >= 1.0f && st_->tier_has(s, e));
            };
            bool res[K];
            for (uint32_t k = 0; k < K; ++k) res[k] = resident(idx[k]);
            uint32_t run[16], nr = 0;   // resident runners-up in the model's order (ranks K .. K + 15)
            {
                uint32_t more[K + 16];
                topk(tr, more, std::min<uint32_t>(K + 16, E));
                for (uint32_t r = K; r < K + 16 && nr < 16; ++r) if (resident(more[r])) run[nr++] = more[r];
            }
            uint32_t ord[K];
            for (uint32_t k = 0; k < K; ++k) ord[k] = k;
            std::sort(ord, ord + K, [&](uint32_t a, uint32_t b) { return sg[idx[a]] < sg[idx[b]]; });
            float lost = 0, gain = 0;
            uint32_t ri = 0;
            for (uint32_t q = 0; q < K && ri < nr; ++q) {
                const uint32_t k = ord[q];
                if (res[k] || k < o_.route_keep) continue;
                if ((lost + sg[idx[k]]) > o_.route_budget * top) break;   // lowest first: the next ones are heavier
                if (o_.route_budget_sym && gain + sg[run[ri]] > o_.route_budget * top) break;
                lost += sg[idx[k]];
                gain += sg[run[ri]];
                idx[k] = run[ri++];
                ++stats_.rr_swaps;
            }
            ++stats_.rr_sel;
            stats_.rr_mass += top > 0 ? lost / top : 0;
            stats_.rr_gain += top > 0 ? gain / top : 0;
        } else if (bias > 0) {
            uint32_t tk[K];
            topk(tr, tk, K);   // the model's own top-K (keep ranks, shadow accounting)
            if (addv) { for (uint32_t e = 0; e < E; ++e) if (addv[e] != 0.f) sc[e] += addv[e]; }
            else for (uint32_t e = 0; e < E; ++e) {
                const SlotId f = st_->cache().find(s, uint16_t(e));
                bool res = f != kNoSlot && (!o_.route_ready || st_->cache().ready(f));
                for (uint32_t j = 0; j < n_also && !res; ++j) res = also[j] == e;
                if (res) sc[e] += bias;
                else if (st_->tier_has(s, e)) sc[e] += bias * o_.tier_bias;   // S31
            }
            for (uint32_t r = 0; r < o_.route_keep && r < K; ++r) sc[tk[r]] = INFINITY;
            topk(sc, idx, K);
            float top = 0, lost = 0;
            for (uint32_t k = 0; k < K; ++k) top += sg[tk[k]];
            for (uint32_t k = 0; k < K; ++k) {
                bool kept = false;
                for (uint32_t j = 0; j < K; ++j) kept |= idx[j] == tk[k];
                if (kept) continue;
                lost += sg[tk[k]];
                if (o_.route_shadow > 0 && s != L) {   // S35: the pool keeps the true demand
                    st_->cache().shadow_use(s, uint16_t(tk[k]), double(o_.route_shadow) * double(K) * double(sg[tk[k]]) / double(std::max(top, 1e-20f)));
                    ++stats_.rr_shadow;
                    if (o_.route_shadow_fetch > 0 && st_->cache().find(s, uint16_t(tk[k])) == kNoSlot &&
                        st_->cache().expert_score_now(s, uint16_t(tk[k])) >= o_.route_shadow_fetch) {
                        if (rr_q_.size() >= 96) { rr_q_.erase(rr_q_.begin(), rr_q_.begin() + 32); stats_.rr_bg_dropped += 32; }
                        rr_q_.push_back({s, uint16_t(tk[k])});
                    }
                }
            }
            for (uint32_t k = 0; k < K; ++k) {
                bool was = false;
                for (uint32_t j = 0; j < K; ++j) was |= tk[j] == idx[k];
                if (!was) ++stats_.rr_swaps;
            }
            ++stats_.rr_sel;
            stats_.rr_mass += top > 0 ? lost / top : 0;
            for (uint32_t k = 0; k < K; ++k) {   // 2026-11-18 pool_true: substitutes (not in the true top-K) for the cache
                bool was = false;
                for (uint32_t j = 0; j < K; ++j) was |= tk[j] == idx[k];
                rr_sub_[k] = !was;
            }
            if (o_.route_drop || o_.route_drop_norm) {
                float sq_true = 0, sq_kept = 0;
                for (uint32_t k = 0; k < K; ++k) {
                    bool was = false;
                    for (uint32_t j = 0; j < K; ++j) was |= tk[j] == idx[k];
                    dropk[k] = !was;
                    sq_true += sg[tk[k]] * sg[tk[k]];
                    if (was) sq_kept += sg[idx[k]] * sg[idx[k]];
                }
                denom = top;
                if (o_.route_drop_norm && sq_kept > 0) denom = top / std::sqrt(sq_true / sq_kept);
            }
        } else topk(tr, idx, K);
        float tot = 0;
        for (uint32_t k = 0; k < K; ++k) tot += sg[idx[k]];
        if (denom > 0) tot = denom;
        float* w = reinterpret_cast<float*>(mail + 16);
        for (uint32_t k = 0; k < K; ++k) { mail[k] = idx[k]; w[k] = dropk[k] ? 0.f : sg[idx[k]] / (tot + 1e-20f) * ROUTE_SCALE; }
    }
    // host mailbox for the prefill (the batch router logits are read back): top-C candidates by s + e_score_bias
    void host_mail(uint32_t s, const float* lg, uint32_t* mail) const {
        const float* eb = ebias_host_.data() + uint64_t(s) * E;
        const uint32_t C = kr(s);
        std::pair<float, uint32_t> c[E];
        float sg[E];
        for (uint32_t e = 0; e < E; ++e) { sg[e] = 1.0f / (1.0f + std::exp(-lg[e])); c[e] = {sg[e] + eb[e], e}; }
        std::partial_sort(c, c + C, c + E, [](auto& a, auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        float* w = reinterpret_cast<float*>(mail + 16);
        for (uint32_t k = 0; k < 16; ++k) { mail[k] = k < C ? c[k].second : 0xFFFFFFFFu; w[k] = k < C ? lg[c[k].second] : 0.f; }
    }
    // S24: issue queued background reads (newest first) while the SSD has room; called from every wait loop
    void rr_pump() {
        bool any = false;
        const uint32_t cap = o_.route_fetch ? o_.route_fetch : 4;  // S35: shadow fetch without --route-fetch
        while (!rr_q_.empty() && st_->in_flight() < cap) {
            const Deferred c = rr_q_.back();
            rr_q_.pop_back();
            if (st_->cache().find(c.layer, c.expert) != kNoSlot) continue;
            if (st_->request(c.layer, c.expert).slot == kNoSlot) break;
            any = true;
            ++stats_.rr_bg;
        }
        if (any) st_->submit();
    }
    // prefetch the predicted experts of layers s+1..s+D (predictions made on layer s's MoE input)
    void prefetch(uint32_t s) {
        if (o_.predict >= 1 && s + 1 < NL_ && ctlp_) {   // depth 1: the predicted logits of layer s+1, ranked like its routing
            const uint32_t t = s + 1;
            float lg[E];
            std::memcpy(lg, ctlp_ + kCtlPlog + uint64_t(t) * kLogRow, sizeof lg);
            const float* eb = ebias_host_.data() + uint64_t(t) * E;
            const float bias = lb(t);
            std::pair<float, uint32_t> c[E];
            for (uint32_t e = 0; e < E; ++e) {
                const float sgm = 1.0f / (1.0f + std::exp(-lg[e]));
                float v = sgm + eb[e];
                if (bias > 0 && st_->cache().find(t, uint16_t(e)) != kNoSlot) v += bias;
                c[e] = {v, e};
            }
            const uint32_t np = std::min<uint32_t>(o_.prefetch_max, E);
            std::partial_sort(c, c + np, c + E, [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
            for (uint32_t k = 0; k < np; ++k) {
                const uint16_t e = uint16_t(c[k].second);
                if (st_->cache().find(t, e) != kNoSlot) continue;
                const auto r = st_->request(t, e, o_.cold_prefetch, true);
                if (r.slot == kNoSlot) continue;
                ++stats_.pref_issued;
                if (!r.hit && o_.pref_expire) pref_rec_[t].push_back({r.slot, e, 0});
            }
        }
        for (uint32_t dd = 2; dd <= o_.predict && s + dd < NL_; ++dd) {
            const uint32_t* pm = reinterpret_cast<const uint32_t*>(pmail_host_ + (uint64_t(dd) * L + s + dd) * 256);
            const float* pw = reinterpret_cast<const float*>(pm + 16);  // top-k is sorted by weight
            const bool defer = o_.defer_from && dd >= o_.defer_from;
            for (uint32_t k = 0; k < std::min(K, o_.prefetch_max); ++k) {
                if (pw[k] < o_.prefetch_min_w || pm[k] >= E || st_->cache().find(s + dd, uint16_t(pm[k])) != kNoSlot) continue;
                if (defer) { deferred_.push_back({s + dd, uint16_t(pm[k])}); continue; }
                const auto r = st_->request(s + dd, uint16_t(pm[k]), o_.cold_prefetch, true);
                if (r.slot == kNoSlot) continue;
                ++stats_.pref_issued;
                if (!r.hit && o_.pref_expire) pref_rec_[s + dd].push_back({r.slot, uint16_t(pm[k]), 0});
            }
        }
    }
    // S17: issue queued (deep) predictions while the SSD is nearly idle; stale ones (target layer bound) are dropped
    void pump_deferred() {
        bool any = false;
        while (dq_head_ < deferred_.size() && st_->in_flight() < o_.defer_qd) {
            const Deferred c = deferred_[dq_head_++];
            if (c.layer <= cur_layer_) { ++stats_.pref_def_dropped; continue; }
            if (st_->cache().find(c.layer, c.expert) != kNoSlot) continue;
            const auto r = st_->request(c.layer, c.expert, o_.cold_prefetch, true);
            if (r.slot == kNoSlot) break;
            any = true;
            ++stats_.pref_def_issued;
            if (!r.hit && o_.pref_expire) pref_rec_[c.layer].push_back({r.slot, c.expert, 1});
        }
        if (dq_head_ == deferred_.size()) { deferred_.clear(); dq_head_ = 0; }
        if (any) st_->submit();
    }
    // GPU step wait: plain fence wait, or (deferred prefetches queued) a fence poll that keeps the SSD fed meanwhile
    void gpu_wait() {
        if (!o_.defer_from) {
            if (o_.spin_wait) ctx_.wait_spin(fence_); else ctx_.wait(fence_);
            return;
        }
        VkResult r;
        while ((r = vkGetFenceStatus(ctx_.dev, fence_)) == VK_NOT_READY) {
            st_->reap(false);
            pump_deferred();
            __builtin_ia32_pause();
        }
        vk::check(r, "vkGetFenceStatus");
        vkResetFences(ctx_.dev, 1, &fence_);
    }
    // S17: layer s just bound its experts (mail): prefetches aimed at s that it did not use go to the LRU tail
    void expire_prefetches(uint32_t s, const uint32_t* mail) {
        auto& v = pref_rec_[s];
        for (const auto& r : v) {
            if (st_->cache().find(s, r.expert) != r.slot) continue;  // evicted / remapped since
            bool used = false;
            for (uint32_t k = 0; k < K; ++k) used |= mail[k] == r.expert;
            if (used) ++stats_.pref_used[r.def]; else { ++stats_.pref_unused[r.def]; st_->cache().demote(r.slot); }
        }
        v.clear();
    }

    // ---- expert pool persistence ----
    // Text file: one "layer expert" per line, most valuable first (the order in which warm() loads them).
    bool save_residency(const std::string& path) {
        FILE* f = std::fopen(path.c_str(), "w");
        if (!f) return false;
        auto keys = st_->cache().resident_keys_mru();
        for (uint32_t k : keys) std::fprintf(f, "%u %u\n", k / E, k % E);
        std::fclose(f);
        return true;
    }
    // Preload up to pool_slots() experts listed in `path` (missing file = no-op). Returns slots loaded.
    // S30: up to the slots the KV has left (n_slots_live_); reset = false keeps the hit statistics (a session restore).
    uint32_t warm(const std::string& path, bool reset = true) {
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) return 0;
        std::vector<std::pair<uint32_t, uint32_t>> want;
        unsigned l, e;
        while (std::fscanf(f, "%u %u", &l, &e) == 2) if (l < NL_ && e < E) want.push_back({l, e});
        std::fclose(f);
        const uint32_t n = std::min<uint32_t>(uint32_t(want.size()), n_slots_live_ ? n_slots_live_ : n_slots_);
        // Load in reverse so the first-listed (most valuable) ends up most recently used.
        uint32_t loaded = 0;
        for (uint32_t i = n; i-- > 0;) {
            SlotCache::Lookup r;
            r = request_wait(want[i].first, want[i].second);
            if (!r.hit) ++loaded;
            if (st_->in_flight() >= 64) st_->reap(true);
        }
        while (st_->in_flight()) st_->reap(true);
        if (reset) st_->cache().reset_stats();
        return loaded;
    }

private:
    // ------------------------------------------------------------ loading (yamz pack, tools/glm/pack_glm.py)
    // pack .txt: "layer K2 slot_bytes base span [fmt]" per MoE layer (3..45); K2 = 2K (4 = K2, 6 = K3); fmt 0 = EXL3 mul1
    // (default), 1 = pk2rL (2026-11-18 F2, _work/phase0/requant.py: same slot layout, zero-mean pk2r codebook, K2 only)
    void load_geometry() {
        ex_k2_.assign(L + 1, 0); ex_slot_.assign(L + 1, 0); ex_base_.assign(L + 1, 0); ex_fmt_.assign(L + 1, 0);
        std::ifstream f(o_.dir + "/" + o_.pack + ".txt");
        if (!f) throw std::runtime_error(o_.pack + ".txt missing (tools/glm/pack_glm.py)");
        std::string line;
        uint32_t got = 0;
        while (std::getline(f, line)) {
            std::istringstream ss(line);
            uint32_t l, k2; uint64_t sl, b, sp;
            if (!(ss >> l >> k2 >> sl >> b >> sp)) continue;
            if (l < MOE0 || l > L) throw std::runtime_error("pack txt: layer out of range");
            const uint64_t want = 3ull * 12292 + 3ull * 524288 * k2;   // glm_exl3.glsl GLM_SPAN
            if (sp != want) throw std::runtime_error("pack txt: layer " + std::to_string(l) + " span != shader layout");
            if (k2 != 4 && k2 != 6) throw std::runtime_error("pack txt: unsupported expert K2 " + std::to_string(k2));
            if (sl % 4096 || b % 4096) throw std::runtime_error("pack txt: unaligned slot");
            uint32_t fm = 0;
            if (!(ss >> fm)) fm = 0;
            if (fm > 1 || (fm == 1 && k2 != 4)) throw std::runtime_error("pack txt: layer " + std::to_string(l) + " bad fmt");
            ex_k2_[l] = k2; ex_slot_[l] = uint32_t(sl); ex_base_[l] = b; ex_fmt_[l] = uint8_t(fm); any_pk_ |= fm == 1; ++got;
        }
        if (got != L - MOE0 + 1) throw std::runtime_error("pack txt: expected 43 expert layers");
        if (!o_.mtp) { ex_k2_[L] = 0; ex_slot_[L] = 0; ex_base_[L] = 0; }
    }
    uint64_t walloc(uint64_t bytes, void** host = nullptr) { auto r = d_.alloc(bytes); if (host) *host = r.second; return r.first; }
    uint64_t raw(const std::string& n, const char* want_dtype = nullptr) {
        const TRef& r = ne_.at(n);
        if (want_dtype && r.dtype != want_dtype) throw std::runtime_error(n + ": dtype " + r.dtype + ", expected " + want_dtype);
        void* h = nullptr;
        const uint64_t a = walloc(r.bytes, &h);
        ne_.read(r, h);
        return a;
    }
    uint64_t f32of(const std::string& n, std::vector<float>* keep = nullptr) {   // any float tensor -> f32 on the GPU
        const TRef& r = ne_.at(n);
        std::vector<uint8_t> b(r.bytes);
        ne_.read(r, b.data());
        const size_t cnt = r.dtype == "F32" ? r.bytes / 4 : r.bytes / 2;
        void* h = nullptr;
        const uint64_t a = walloc(cnt * 4, &h);
        float* d = static_cast<float*>(h);
        for (size_t i = 0; i < cnt; ++i) {
            if (r.dtype == "F32") std::memcpy(&d[i], &b[i * 4], 4);
            else if (r.dtype == "BF16") { uint16_t v; std::memcpy(&v, &b[i * 2], 2); d[i] = bf16f(v); }
            else if (r.dtype == "F16") { uint16_t v; std::memcpy(&v, &b[i * 2], 2); d[i] = f16f(v); }
            else throw std::runtime_error("f32of dtype " + r.dtype + " for " + n);
        }
        if (keep) keep->assign(d, d + cnt);
        return a;
    }
    Lin linq(const std::string& n, uint32_t wantK) {   // EXL3 linear: suh f16 [k], svh f16 [n], trellis [k/16][n/16][16K]
        Lin x;
        const TRef& su = ne_.at(n + ".suh");
        const TRef& sv = ne_.at(n + ".svh");
        const TRef& tr = ne_.at(n + ".trellis");
        x.k = uint32_t(su.shape[0]); x.n = uint32_t(sv.shape[0]); x.K = uint32_t(tr.shape[2] / 16);
        if (wantK && x.K != wantK) throw std::runtime_error(n + ": K=" + std::to_string(x.K) + ", expected " + std::to_string(wantK));
        if (tr.shape[0] != x.k / 16 || tr.shape[1] != x.n / 16) throw std::runtime_error(n + ": trellis shape");
        // K-split so narrow outputs fill the GPU (waves = n/32 * ks <= 640, ks | kt/4, ks <= 16)
        while (x.K != 2 && x.ks < 16 && (x.n / 32) * x.ks * 2 <= 640 && (x.k / 16) % (x.ks * 4) == 0) x.ks *= 2;
        x.suh = raw(n + ".suh", "F16"); x.svh = raw(n + ".svh", "F16");
        const uint64_t t = raw(n + ".trellis");
        x.tab = tab_ + ttop_;
        tab_host_[ttop_ / 8] = t;
        ttop_ += 8;
        if (ttop_ >= kTabBytes) throw std::runtime_error("trellis table full");
        return x;
    }
    // kv_b_proj [64 * (256 k + 256 v), 512] fp16 -> absorbed decode: q_lat[h] = W_k[h]^T q[h] (W_kbT [h][512][256]) and
    // v[h] = W_v[h] o_lat[h] (W_vb [h][256][512], rows as stored)
    void absorb_kvb(LW& w, const std::string& a) {
        const TRef& kb = ne_.at(a + "kv_b_proj.weight");
        if (kb.dtype != "F16" || kb.shape[0] != uint64_t(NH) * (QK + VD) || kb.shape[1] != KVR) throw std::runtime_error("kv_b_proj shape/dtype");
        std::vector<uint16_t> m(kb.bytes / 2);
        ne_.read(kb, m.data());
        void *hk = nullptr, *hv = nullptr;
        w.wkbT = walloc(uint64_t(NH) * KVR * QK * 2, &hk); w.wvb = walloc(uint64_t(NH) * VD * KVR * 2, &hv);
        uint16_t* kt = static_cast<uint16_t*>(hk);
        uint16_t* vb = static_cast<uint16_t*>(hv);
        for (uint32_t h = 0; h < NH; ++h) {
            const uint16_t* rk = m.data() + size_t(h) * (QK + VD) * KVR;
            for (uint32_t d = 0; d < QK; ++d) for (uint32_t c = 0; c < KVR; ++c) kt[(size_t(h) * KVR + c) * QK + d] = rk[size_t(d) * KVR + c];
            std::memcpy(vb + size_t(h) * VD * KVR, rk + size_t(QK) * KVR, size_t(VD) * KVR * 2);
        }
    }
    void load_router(LW& w, const std::string& m, uint32_t l) {
        w.gate_w = raw(m + "gate.weight", "F16");
        std::vector<float> b;
        w.ebias = f32of(m + "gate.e_score_correction_bias", &b);
        std::copy(b.begin(), b.end(), ebias_host_.begin() + uint64_t(l) * E);
    }
    void load_weights() {
        auto t_load = Clock::now();
        {   // trellis address table (EXL3 linears read their trellis base from slots[0])
            void* h = nullptr;
            tab_ = walloc(kTabBytes, &h);
            tab_host_ = static_cast<uint64_t*>(h);
        }
        ebias_host_.assign(uint64_t(L + 1) * E, 0.f);
        W_.resize(L + 1);
        for (uint32_t l = 0; l < L; ++l) {
            const std::string p = std::string(PFX) + "layers." + std::to_string(l) + ".";
            LW& w = W_[l];
            w.hc_attn_fn = f32of(p + "hc_attn_fn"); w.hc_attn_base = f32of(p + "hc_attn_base"); w.hc_attn_scale = f32of(p + "hc_attn_scale");
            w.hc_ffn_fn = f32of(p + "hc_ffn_fn"); w.hc_ffn_base = f32of(p + "hc_ffn_base"); w.hc_ffn_scale = f32of(p + "hc_ffn_scale");
            w.in_norm = f32of(p + "input_layernorm.weight"); w.post_norm = f32of(p + "post_attention_layernorm.weight");
            const std::string a = p + "self_attn.";
            if (is_dsa(l)) {
                w.qa = linq(a + "q_a_proj", 4); w.qb = linq(a + "q_b_proj", 4); w.kva = linq(a + "kv_a_proj_with_mqa", 4);
                w.o = linq(a + "o_proj", 4);
                w.qa_norm = f32of(a + "q_a_layernorm.weight"); w.kva_norm = f32of(a + "kv_a_layernorm.weight");
                absorb_kvb(w, a);
                if (idx_on_) {
                    const std::string ix = a + "indexer.";
                    w.iwq = linq(ix + "wq_b", 4);
                    w.iwk = raw(ix + "wk.weight", "F16"); w.igate = raw(ix + "index_kpool_compress_gate", "F16");
                    w.iwp = raw(ix + "weights_proj.weight", "F16");
                    w.ikn_w = f32of(ix + "k_norm.weight"); w.ikn_b = f32of(ix + "k_norm.bias"); w.iape = f32of(ix + "index_kpool_compress_ape");
                }
            } else {
                w.qkv = linq(a + "qkv_proj", 4); w.o = linq(a + "o_proj", 4);
                w.conv_w = f32of(a + "conv1d.weight");   // [24576, 1, 4] -> f32 [ch][4] (gdn_conv layout)
                w.fa = raw(a + "f_a_proj.weight", "F16"); w.fb = raw(a + "f_b_proj.weight", "F16");
                w.ga = raw(a + "g_a_proj.weight", "F16"); w.gb = raw(a + "g_b_proj.weight", "F16");
                w.bp = raw(a + "b_proj.weight", "F16");
                w.alog = f32of(a + "A_log"); w.dtb = f32of(a + "dt_bias"); w.onorm = f32of(a + "o_norm.weight");
            }
            const std::string m = p + "mlp.";
            if (l < MOE0) {
                w.mg = linq(m + "gate_proj", 3); w.mu = linq(m + "up_proj", 3); w.md = linq(m + "down_proj", 3);
            } else {
                load_router(w, m, l);
                w.sg = linq(m + "shared_experts.gate_proj", 4); w.su = linq(m + "shared_experts.up_proj", 4);
                w.sd = linq(m + "shared_experts.down_proj", 4);
            }
            std::fprintf(stderr, "\rloaded layer %u/%u (%.0f s)", l + 1, L, secs(t_load, Clock::now()));
        }
        if (o_.mtp) {   // layer 45: DSA attention + routed MoE + eh_proj / enorm / hnorm / shared_head.norm (only with --mtp)
            const std::string p = std::string(PFX) + "layers.45.", a = p + "self_attn.";
            LW& w = W_[L];
            w.in_norm = f32of(p + "input_layernorm.weight"); w.post_norm = f32of(p + "post_attention_layernorm.weight");
            w.qa = linq(a + "q_a_proj", 0); w.qb = linq(a + "q_b_proj", 0); w.kva = linq(a + "kv_a_proj_with_mqa", 0);
            w.o = linq(a + "o_proj", 0);
            w.qa_norm = f32of(a + "q_a_layernorm.weight"); w.kva_norm = f32of(a + "kv_a_layernorm.weight");
            absorb_kvb(w, a);
            load_router(w, p + "mlp.", L);
            mtp_eh_ = linq(p + "eh_proj", 0);
            mtp_enorm_ = f32of(p + "enorm.weight"); mtp_hnorm_ = f32of(p + "hnorm.weight");
            mtp_head_norm_ = f32of(p + "shared_head.norm.weight");
            if (!o_.mtp_eh_st.empty()) mtp_eh16_ = load_st_bf16(o_.mtp_eh_st, p + "eh_proj.weight", uint64_t(HID) * 2 * HID);
        }
        head_ = linq("lm_head", 5);
        w_norm_ = f32of(std::string(PFX) + "norm.weight");
        if (o_.pred_dir.empty()) { struct stat st; if (::stat((o_.dir + "/pred_glm").c_str(), &st) == 0) o_.pred_dir = o_.dir + "/pred_glm"; }
        if (o_.pred_dir == "none") o_.pred_dir.clear();
        pred_w_.assign(o_.predict + 1, std::vector<uint64_t>(L + 1, 0));
        if (!o_.pred_dir.empty()) {   // S15/S17 trained predictors: router_{l+d} + ridge correction on real MoE inputs
            uint32_t n = 0;
            for (uint32_t dd = 1; dd <= o_.predict; ++dd)
                for (uint32_t l = MOE0 - 1; l + dd < L; ++l) {
                    const std::string f = o_.pred_dir + "/pred_d" + std::to_string(dd) + "_l" + std::to_string(l) + ".bf16";
                    struct stat st;
                    if (::stat(f.c_str(), &st) != 0 || size_t(st.st_size) != size_t(E) * HID * 2) continue;
                    void* h = nullptr;
                    pred_w_[dd][l] = walloc(size_t(E) * HID * 2, &h);
                    if (!read_into(f, h, size_t(E) * HID * 2)) throw std::runtime_error("predictor read " + f);
                    ++n;
                }
            std::fprintf(stderr, "\ntrained predictor: %u matrices from %s", n, o_.pred_dir.c_str());
        }
        std::fprintf(stderr, "\nweights resident: %.2f GiB in %zu chunks (%.2f GiB allocated, %.0f MiB in the VRAM carve), load %.0f s\n",
                     double(d_.used) / double(1ull << 30), d_.chunks.size(), double(d_.allocated) / double(1ull << 30),
                     double(d_.vram_bytes) / 1048576.0, secs(t_load, Clock::now()));
    }
    // per-token prefill rows of a T-token chunk at `base` (buffer-major: a smaller chunk uses only the arena's head)
    // S4 (Qwen S20/S21 chunk/slice split): the attention / ffn-input part of a layer runs in slices of <= kSlice tokens over
    // SLICE rows (reused by every slice), while the rows the layer's MoE and the next layer need live for the whole chunk:
    // residual streams before (bh) / after (bh2) attention, the MoE input (bxfn), the routed + shared sums, the ffn mix.
    // ~176 KB per chunk token instead of 0.86 MB: 4,096-token chunks (each expert read once per 4,096 tokens).
    static constexpr uint32_t kSlice = 512;
    static uint32_t slice_of(uint32_t T) { return std::min(kSlice, T); }
    uint64_t batch_layout(uint32_t T, uint64_t base) {
        const uint64_t S = slice_of(T);
        uint64_t off = 0;
        auto put = [&](uint64_t& f, uint64_t floats) { f = base + off; off = (off + floats * 4 + 255) & ~255ull; };
        put(bmixes_, S * 32); put(bmixA_, S * 32);
        for (uint64_t* f : {&bxa_, &bxn_, &bxf_, &bao_, &bffo_}) put(*f, S * HID);
        put(bxt_, S * NH * QK); put(byt_, std::max<uint64_t>(S * CONV, 2ull * VOCAB));
        // one region, three phases never live together inside a slice: the KDA scratch | the DSA (+ indexer) scratch | ffn
        const uint64_t u0 = off;
        put(bqkv_, S * CONV); put(bconv_, S * CONV); put(bfa_, S * KD); put(bga_, S * KD); put(bproj_, S * PROJ); put(bkout_, S * QKV);
        const uint64_t u_kda = off;
        off = u0;
        put(bqa_, S * QR); put(bqr_, S * QR); put(bq_, S * NH * QK); put(bqlat_, S * NH * KVR);
        put(bkv_, S * KVR); put(bkvn_, S * KVR); put(bob_, S * NH * KVR); put(bvout_, S * NH * VD);
        if (idx_on_) {
            put(bisrc_, S * 256); put(biq_, S * 32 * 128); put(biw_, S * 32);
            put(bsel_, S * idx_list_); put(bselcnt_, S);
        }
        const uint64_t u_dsa = off;
        off = u0;
        for (uint64_t* f : {&bshg_, &bshu_, &bshh_}) put(*f, S * FFN);
        for (uint64_t* f : {&bdg_, &bdu_, &bdh_}) put(*f, S * DFFN);
        off = std::max({off, u_kda, u_dsa});
        // chunk rows
        put(bh_, uint64_t(T) * HCH); put(bh2_, uint64_t(T) * HCH);
        for (uint64_t* f : {&bxfn_, &bysum_, &bshy_}) put(*f, uint64_t(T) * HID);
        put(bmixF_, uint64_t(T) * 32);
        return off;
    }
    // S21 elastic: the arena is a sparse buffer over the largest chunk; kBatchBase tokens' rows are backed permanently,
    // longer chunks bind pages of retired expert slots while they run (batch_grow) and give them back (carry_release)
    static constexpr uint32_t kBatchBase = 128;
    void alloc_batch_arena() {
        const uint32_t C = o_.prefill_chunk, B = std::min(C, kBatchBase);
        const uint64_t full = batch_layout(C, 0), basebytes = batch_layout(B, 0);
        if (ek_on() && ctx_.has_sparse && !ek_.empty() && C > B) {
            VkDeviceSize al = 0;
            uint32_t bits = 0;
            cek_.b = ctx_.create_sparse(full, al, bits);
            if (al != ek_page_) throw std::runtime_error("elastic prefill rows: sparse alignment differs from the KV buffers");
            ek_bits_ &= bits;
            cek_.per_pos = 0;
            cek_.pages = cek_base_ = (basebytes + ek_page_ - 1) / ek_page_;
            ek_back_base(cek_, bits);
            arena_ = cek_.b.addr;
            std::fprintf(stderr, "elastic prefill rows: %u tokens (%.0f MiB) reserved, %u backed (%.0f MiB)\n", C, double(full) / 1048576.0, B,
                         double(cek_.pages * ek_page_) / 1048576.0);
        } else {
            arena_ = d_.zalloc(full).first;
            std::fprintf(stderr, "prefill rows: %u tokens, %.0f MiB resident\n", C, double(full) / 1048576.0);
        }
        arena_bytes_ = full;
        batch_layout(C, arena_);
    }
    // bind the arena's pages for a T-token chunk (GPU idle) and lay the rows out for T
    void batch_grow(uint32_t T) {
        batch_layout(T, arena_);
        if (!cek_.b.buf) return;
        const uint64_t need = batch_layout(T, 0);
        batch_layout(T, arena_);
        if ((need + ek_page_ - 1) / ek_page_ <= cek_.pages) return;
        if (!ek_grow_ok_) throw std::runtime_error("prefill rows cannot grow (memory type): use --chunk <= " + std::to_string(kBatchBase));
        for (SlotId q : pinned_) st_->cache().unpin(q);
        pinned_.clear();
        const auto t0 = Clock::now();
        const uint64_t r0 = ek_retired_;
        ek_grow_buf(cek_, need);
        n_slots_live_ = n_slots_ - uint32_t(ek_retired_);
        std::fprintf(stderr, "elastic prefill rows: %u tokens backed (+%llu slots retired), %.1f ms\n", T, (unsigned long long)(ek_retired_ - r0),
                     secs(t0, Clock::now()) * 1e3);
    }
    uint64_t arena_ = 0, arena_bytes_ = 0;
    // ---- 2026-11-18 vision input: virtual ids 2^30 + (h + j) mod 2^30 (glm_media) -> row j of image h's embeddings ----
public:
    static constexpr int64_t kVBase = int64_t(1) << 30;
    bool vision() const { return vstore_ != nullptr; }
    // V h= rows= grids=TxHxW,... path=: make image h's embedding rows available (encoded once, cached on the SSD by hash)
    std::string vision_encode(uint32_t h, uint32_t rows, const std::vector<std::array<int, 3>>& grids, const std::string& path) {
        if (!vstore_) return "VERR no vision encoder (engine started without --vision)";
        const std::string ef = vcache_ + "/" + hex8(h) + ".emb";
        struct stat sb {};
        uint64_t nr = 0;
        for (auto& g : grids) nr += uint64_t(g[0]) * g[1] * g[2] / 4;
        if (nr != rows) return "VERR rows " + std::to_string(rows) + " != grids " + std::to_string(nr);
        if (::stat(ef.c_str(), &sb) == 0 && uint64_t(sb.st_size) == uint64_t(rows) * HID * 2) { vreg(h, rows, ef); return "VOK cached"; }
        const auto t0 = Clock::now();
        // scratch: borrow a contiguous run of class-0 slots (GPU idle between requests: drop the last layer's pins)
        size_t nmax = 0;
        for (auto& g : grids) nmax = std::max<size_t>(nmax, size_t(g[1]) * g[2]);
        vis::Encoder enc(*vstore_);
        const size_t need = enc.scratch_bytes(nmax) + nmax * vis::Encoder::PDIM * 4 + nmax / 4 * HID * 4 + (1u << 20);
        for (SlotId q : pinned_) st_->cache().unpin(q);
        pinned_.clear();
        std::vector<SlotId> got;
        std::byte* base = vis_borrow(need, got);
        if (!base) return "VERR could not borrow " + std::to_string(need >> 20) + " MiB of expert slots";
        std::string err;
        try {
            vis::Arena ar{base, need, 0};
            float* P = ar.f(nmax * vis::Encoder::PDIM);
            float* O = ar.f(nmax / 4 * HID);
            const int pf = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
            if (pf < 0) throw std::runtime_error("open " + path);
            const std::string tmp = ef + ".tmp";
            const int of = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
            if (of < 0) { ::close(pf); throw std::runtime_error("create " + tmp); }
            uint64_t prow = 0, orow = 0;
            std::vector<uint16_t> ob(size_t(HID) * 256);
            for (auto& g : grids) {
                for (int t = 0; t < g[0]; ++t) {
                    const size_t n = size_t(g[1]) * g[2];
                    const size_t by = n * vis::Encoder::PDIM * 2;
                    // fp16 patches read into the upper half of P, widened in place (write 4i never passes the unread 2n + 2i)
                    const size_t ne = n * vis::Encoder::PDIM;
                    uint16_t* h16 = reinterpret_cast<uint16_t*>(P) + ne;
                    if (::pread(pf, h16, by, off_t(prow * vis::Encoder::PDIM * 2)) != ssize_t(by)) throw std::runtime_error("short patch file");
                    for (size_t i = 0; i < ne; ++i) P[i] = vis::h2f(h16[i]);
                    enc.encode(P, g[1], g[2], O, ar);
                    for (size_t r0 = 0; r0 < n / 4; r0 += 256) {   // bf16 rows (the reference casts to the text dtype)
                        const size_t rn = std::min<size_t>(256, n / 4 - r0);
                        for (size_t i = 0; i < rn * HID; ++i) ob[i] = vis::f2bf(O[r0 * HID + i]);
                        if (::pwrite(of, ob.data(), rn * HID * 2, off_t((orow + r0) * HID * 2)) != ssize_t(rn * HID * 2)) throw std::runtime_error("write emb");
                    }
                    prow += n;
                    orow += n / 4;
                }
            }
            ::close(pf);
            ::fsync(of);
            ::close(of);
            if (::rename(tmp.c_str(), ef.c_str()) != 0) throw std::runtime_error("rename emb");
        } catch (const std::exception& ex) { err = ex.what(); }
        for (SlotId q : got) st_->cache().unretire(q);
        if (!err.empty()) return "VERR " + err;
        vreg(h, rows, ef);
        char b[96];
        std::snprintf(b, sizeof b, "VOK encoded rows=%u s=%.2f", rows, secs(t0, Clock::now()));
        std::fprintf(stderr, "[glm] vision: image %08x, %u rows in %.2f s (%zu slots borrowed)\n", h, rows, secs(t0, Clock::now()), got.size());
        return b;
    }

private:
    std::unique_ptr<vis::Store> vstore_;
    std::string vcache_;
    struct VEnt { uint32_t h, rows; int fd; };
    std::deque<VEnt> vreg_;
    static std::string hex8(uint32_t h) { char b[16]; std::snprintf(b, sizeof b, "%08x", h); return b; }
    void vision_init() {
        if (o_.vision_dir.empty()) return;
        auto st = std::make_unique<vis::Store>();
        if (DIR* d = ::opendir(o_.vision_dir.c_str())) {
            while (dirent* e = ::readdir(d)) {
                const std::string n = e->d_name;
                if (n.size() > 12 && n.rfind("model-", 0) == 0 && n.compare(n.size() - 12, 12, ".safetensors") == 0) st->add_file(o_.vision_dir + "/" + n);
            }
            ::closedir(d);
        }
        if (!st->has("patch_embed.proj.weight") || !st->has("merger.down_proj.trellis")) {
            std::fprintf(stderr, "[glm] vision: no model.visual tensors under %s: text only\n", o_.vision_dir.c_str());
            return;
        }
        vcache_ = o_.vis_cache.empty() ? o_.dir + "/vis" : o_.vis_cache;
        ::mkdir(vcache_.c_str(), 0755);
        std::fprintf(stderr, "[glm] vision encoder on (%zu tensors, CPU, %u threads), embeddings in %s\n", st->size(), vis::n_threads(), vcache_.c_str());
        vstore_ = std::move(st);
    }
    void vreg(uint32_t h, uint32_t rows, const std::string& path) {
        for (auto it = vreg_.begin(); it != vreg_.end(); ++it)
            if (it->h == h && it->rows == rows) { VEnt e = *it; vreg_.erase(it); vreg_.push_back(e); return; }
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("vision: open " + path);
        vreg_.push_back({h, rows, fd});
        while (vreg_.size() > 256) { ::close(vreg_.front().fd); vreg_.pop_front(); }
    }
    // a contiguous run of class-0 slots covering `bytes` (retired while borrowed; their experts are dropped)
    std::byte* vis_borrow(size_t bytes, std::vector<SlotId>& got) {
        auto& cc = st_->cache();
        const SlotId b = cc.class_begin(0), e = cc.class_end(0);
        auto off = [&](SlotId s) { return ex_off_.empty() ? uint64_t(s) * st_->config_slot_bytes() : ex_off_[s]; };
        if (e - b < 2) return nullptr;
        const uint64_t sz = off(b + 1) - off(b);
        const uint32_t n = uint32_t((bytes + sz - 1) / sz);
        for (SlotId s0 = b; s0 + n <= e; ) {
            bool ok = true;
            for (SlotId s = s0; s < s0 + n && ok; ++s) ok = !cc.retired(s) && cc.pins(s) == 0 && (s + 1 == s0 + n || off(s + 1) == off(s) + sz);
            if (!ok) { ++s0; continue; }
            for (SlotId s = s0; s < s0 + n; ++s) {
                int tries = 0;
                while (!cc.retire(s)) { st_->reap(true); if (++tries > 100000) break; }
                if (!cc.retired(s)) { for (SlotId q : got) cc.unretire(q); got.clear(); return nullptr; }
                got.push_back(s);
            }
            return st_->slab().data() + off(s0);
        }
        return nullptr;
    }
    void embed_bf16(int64_t tok, uint16_t* dst) {
        if (tok >= kVBase) {
            const uint32_t v = uint32_t(tok - kVBase);
            for (auto it = vreg_.rbegin(); it != vreg_.rend(); ++it) {
                const uint32_t j = (v - it->h) & uint32_t(kVBase - 1);
                if (j < it->rows) {
                    if (::pread(it->fd, dst, HID * 2, off_t(uint64_t(j) * HID * 2)) != ssize_t(HID * 2)) throw std::runtime_error("vision embed read");
                    return;
                }
            }
            throw std::runtime_error("image token " + std::to_string(tok) + " has no encoded image (V command missing)");
        }
        if (tok < 0 || tok >= int64_t(VOCAB)) throw std::runtime_error("token id out of range: " + std::to_string(tok));
        const TRef& er = ne_.at(std::string(PFX) + "embed_tokens.weight");
        if (::pread(ne_.fd, dst, HID * 2, off_t(er.off + uint64_t(tok) * HID * 2)) != ssize_t(HID * 2)) throw std::runtime_error("embed");
    }

public:
    // bf16 embedding rows of `n` tokens -> 4 identical streams each (modeling L1506), into host-mapped GPU memory
    void embed_rows(const int64_t* tok, uint32_t n, float* dst, uint32_t row0) {
        for (uint32_t t = 0; t < n; ++t) {
            embed_bf16(tok[t], row_.data());
            float* h = dst + (uint64_t(row0) + t) * HCH;
            for (uint32_t d = 0; d < HID; ++d) { const float v = bf16f(row_[d]); for (uint32_t c = 0; c < HC; ++c) h[c * HID + d] = v; }
        }
    }

    void alloc_activations() {
        auto act = [&](uint64_t n) { return d_.zalloc(std::max<uint64_t>(n, 64) * 4).first; };
        row_.resize(HID);
        {
            void* hh = nullptr;
            std::tie(h_, hh) = d_.zalloc(uint64_t(HCH) * 4);
            h_host_ = static_cast<float*>(hh);
        }
        h2_ = act(HCH); mixA_ = act(32); mixF_ = act(32); mixes_ = act(32);
        {
            auto r = d_.zalloc(256);
            meanw_ = r.first;
            for (int c = 0; c < 4; ++c) static_cast<float*>(r.second)[c] = 0.25f;
        }
        hm_ = act(2 * HID);
        xa_ = act(HID); xn_ = act(HID); xf_ = act(HID); xfn_ = act(HID); ao_ = act(HID); ffo_ = act(HID); ysum_ = act(HID); shy_ = act(HID);
        xt_ = act(32768); yt_ = act(std::max<uint64_t>(uint64_t(16) * 16384, VOCAB));
        xt2_ = act(32768); yt2_ = act(uint64_t(16) * 16384);   // lin2: the second linear's scratch
        qkv_ = act(CONV); convo_ = act(CONV);
        fa_ = act(KD); ga_ = act(KD); proj_ = act(PROJ); kout_ = act(QKV);
        qa_ = act(QR); qr_ = act(QR); q_ = act(NH * QK); qlat_ = act(NH * KVR); kv_ = act(KVR); kvn_ = act(KVR); ob_ = act(NH * KVR); vout_ = act(NH * VD);
        dqpart_ = act(uint64_t(kDqS) * NH * 516);   // glm_attn_dq partials
        dg_ = act(DFFN); du_ = act(DFFN); dh_ = act(DFFN);
        shg_ = act(FFN); shu_ = act(FFN); shh_ = act(FFN);
        rlog_ = act(E); rlog2_ = act(E);
        ex_xt_ = act(K * 2 * HID); ex_pre_ = act(K * 2 * FFN); ex_hd_ = act(K * FFN); ex_yd_ = act(K * HID);
        {
            void* p = nullptr;
            std::tie(par_, p) = d_.zalloc(256); par_host_ = static_cast<uint32_t*>(p);
            std::tie(ntab_, p) = d_.zalloc(256); ntab_host_ = static_cast<uint32_t*>(p);
        }
        {   // dense attention list: every cached latent row (the indexer selects everything below 2,051 visible tokens)
            void* p = nullptr;
            const uint32_t nd = std::min(o_.max_ctx, DENSE_MAX_CTX + 1);
            std::tie(idx_, p) = d_.zalloc(uint64_t(nd) * 4);
            for (uint32_t i = 0; i < nd; ++i) static_cast<uint32_t*>(p)[i] = 0x40000000u | i;
            std::tie(sink_, p) = d_.zalloc(NH * 4);
            for (uint32_t h = 0; h < NH; ++h) static_cast<float*>(p)[h] = -INFINITY;   // GLM has no sink: exp(-inf) = 0
        }
        // recurrent state in ONE region (snapshot / restore / reset = one copy): KDA S fp32 [64][128][128] + conv fp32 [24576][3]
        const uint64_t kda_b = uint64_t(KH_) * KD * KD * 4, conv_b = uint64_t(CONV) * 3 * 4;
        rstate_core_ = uint64_t(NKDA) * (kda_b + conv_b);
        rstate_bytes_ = rstate_core_ + (idx_on_ ? uint64_t(NDSA) * kRkRing * 512 : 0)   // + the indexer row rings (S30)
                      + (o_.kvq ? uint64_t(NDSA) * 128 * 1024 : 0);                    // + C5 window rings (bf16, 128 positions)
        rstate_ = d_.zalloc(rstate_bytes_).first;
        kstate_ = rstate_; cstate_ = rstate_ + uint64_t(NKDA) * kda_b;
        uint64_t ring = rstate_ + rstate_core_;
        wring_.assign(NDSA + 1, 0);
        snaps_.resize(o_.snapshots);
        // per-position caches (S20 elastic when kv_base < max_ctx): the normalized latent rows of the 11 DSA layers (+ MTP)
        lat_.assign(NDSA + 1, 0);
        irow_.assign(NDSA + 1, 0); ipk_.assign(NDSA + 1, 0);
        for (uint32_t i = 0; i < NDSA; ++i) {   // per position: latent 1 KB bf16 (+ pooled key 128 B; raw indexer rows in rings)
            lat_[i] = kv_alloc(lat_row());
            if (idx_on_) { irow_[i] = ring; ring += uint64_t(kRkRing) * 512; ipk_[i] = kv_alloc(o_.kvq ? 48 : 128); }   // pooled keys: f32 512 B / int8 192 B per pool
        }
        if (o_.mtp) lat_[NDSA] = kv_alloc(lat_row());
        if (o_.kvq) for (uint32_t i = 0; i < NDSA; ++i) { wring_[i] = ring; ring += 128 * 1024; }   // C5
        if (idx_on_) {   // decode indexer scratch + selection; prefill: IDX_QG query rows of scores, every token's list
            isrc_ = act(256); iq_ = act(32 * 128); iw_ = act(32);
            iscr_ = act(uint64_t(IDX_QG) * (o_.max_ctx / 4));
            sel_ = act(idx_list_); selcnt_ = act(64);
            const uint64_t T = o_.prefill_chunk;
            void* p = nullptr;
            std::tie(bposg_, p) = d_.zalloc(((T + IDX_QG - 1) / IDX_QG + 1) * 4); bposg_host_ = static_cast<uint32_t*>(p);
        }
        {   // layer-major prefill: per-token rows in one arena laid out per chunk (batch_layout); fixed tables resident
            const uint64_t T = o_.prefill_chunk;
            void* p = nullptr;
            std::tie(bemb_, p) = d_.zalloc(T * HID * 2); bemb_host_ = static_cast<uint16_t*>(p);   // bf16 embedding rows (host)
            alloc_batch_arena();
            std::tie(bents_, p) = d_.zalloc(65536 * 4); bents_host_ = static_cast<uint8_t*>(p);
            std::tie(bplist_, p) = d_.zalloc(std::max<uint64_t>(T, PB) * 4);
            for (uint32_t i = 0; i < std::max<uint64_t>(T, PB); ++i) static_cast<uint32_t*>(p)[i] = i;
            std::tie(bntab_, p) = d_.zalloc(T * 4); bntab_host_ = static_cast<uint32_t*>(p);
            std::tie(bpos_, p) = d_.zalloc(256); bpos_host_ = static_cast<uint32_t*>(p);
            brlog_ = ctx_.create(T * E * 4, true, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            std::tie(pairs_, p) = d_.zalloc(PB * 16 * kPR); pairs_host_ = static_cast<uint8_t*>(p);   // kPR regions: --pf-async ring
            std::tie(ptoks_, p) = d_.zalloc(PB * 48 * kPR); ptoks_host_ = static_cast<uint32_t*>(p);
            std::tie(pents_, p) = d_.zalloc(PB * 16 * kPR); pents_host_ = static_cast<uint8_t*>(p);
            pxt_ = act(PB * 2 * HID); ppre_ = act(PB * 2 * FFN); phd_ = act(PB * FFN); pyd_ = act(PB * HID);
        }
        // per-layer tables (row = layer; layer L = MTP): full slots, resident (A), streamed (B), routing weights
        const uint64_t rows = L + 1;
        std::tie(aSl_, pSl_) = d_.zalloc(rows * TAB * 8);
        std::tie(aSlA_, pSlA_) = d_.zalloc(rows * TAB * 8);
        std::tie(aSlB_, pSlB_) = d_.zalloc(rows * TAB * 8);
        std::tie(aWt_, pWt_) = d_.zalloc(rows * TAB * 4);
        if (o_.dump_moe) std::tie(aMoe_, pMoe_) = d_.zalloc(uint64_t(L) * HID * 4);
        // logits + argmax in HOST_CACHED memory (the sampler reads all 154,880 logits)
        lg_ = ctx_.create(uint64_t(VOCAB) * 4, true, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        arg_ = ctx_.create(4096, true, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (o_.mtp) mtp_alloc();
        else if (o_.verify_on) verify_alloc();
    }

    // ---- S20 elastic KV (the latent rows; carry / chunk rows later) ----
    struct EkBuf { vk::Buffer b; uint64_t per_pos = 0; uint64_t pages = 0; VkDeviceMemory base = VK_NULL_HANDLE; std::vector<std::pair<VkDeviceMemory, uint64_t>> ext; };
    bool ek_on() const { return o_.kv_base > 0 && o_.kv_base < o_.max_ctx; }
    uint64_t kv_alloc(uint64_t per_pos) {
        if (!ek_on() || !ctx_.has_sparse) {
            const uint64_t a = d_.zalloc(uint64_t(o_.max_ctx) * per_pos).first;
            kvb_.push_back({a, per_pos, VK_NULL_HANDLE});
            return a;
        }
        EkBuf e;
        VkDeviceSize al = 0;
        uint32_t bits = 0;
        e.b = ctx_.create_sparse(uint64_t(o_.max_ctx) * per_pos, al, bits);
        e.per_pos = per_pos;
        if (!ek_page_) { ek_page_ = al; ek_bits_ = bits; }
        if (al != ek_page_) throw std::runtime_error("elastic KV: sparse alignment differs between buffers");
        ek_bits_ &= bits;
        e.pages = (uint64_t(o_.kv_base) * per_pos + ek_page_ - 1) / ek_page_;
        uint32_t type = 0;
        guard_early(e.pages * ek_page_);
        e.base = ctx_.alloc_raw(e.pages * ek_page_, bits, type);
        ek_base_bytes_ += e.pages * ek_page_;
        VkSparseMemoryBind mb{0, e.pages * ek_page_, e.base, 0, 0};
        VkSparseBufferMemoryBindInfo bi{e.b.buf, 1, &mb};
        ctx_.bind_sparse({bi});
        ek_.push_back(std::move(e));
        ek_commit_ = o_.kv_base;
        kvb_.push_back({ek_.back().b.addr, per_pos, ek_.back().b.buf});
        return ek_.back().b.addr;
    }
    uint32_t ek_chunk_of(uint64_t g) const {  // slab chunk holding byte g
        uint32_t c = uint32_t(std::upper_bound(ex_chunk_start_.begin(), ex_chunk_start_.end(), g) - ex_chunk_start_.begin());
        return c ? c - 1 : 0;
    }
    // Pages from the retired region of class c down to slab offset lo (descending, chunk-aligned)
    void ek_harvest(int c, uint64_t lo) {
        uint64_t g = ek_hlo_[c];
        while (g > lo) {
            const uint32_t ch = ek_chunk_of(g - 1);
            const uint64_t cs = ex_chunk_start_[ch];
            const uint64_t top = (g - cs) / ek_page_ * ek_page_;
            if (top < ek_page_) { g = cs; continue; }
            const uint64_t q = cs + top - ek_page_;
            if (q < lo) break;
            ek_free_.push_back({sch_[ch].mem, q - cs});
            g = q;
        }
        ek_hlo_[c] = g;
    }
    bool ek_retire_one() {  // the class with the smaller retired fraction gives its last live slot
        auto& cc = st_->cache();
        const int nc = int(cc.n_classes());
        int best = -1;
        double bf = 2.0;
        for (int c = 0; c < nc; ++c) {
            const uint32_t b = cc.class_begin(c), e = cc.class_end(c);
            if (ek_rb_[c] <= b + (e - b) / 4) continue;  // never more than 3/4 of a class
            if (ek_rb_[c] <= b + kClassFloor) continue;  // S24: nor below what the wide prefill pins at once
            const double f = double(e - ek_rb_[c]) / double(e - b);
            if (f < bf) { bf = f; best = c; }
        }
        if (best < 0) return false;
        const SlotId s = ek_rb_[best] - 1;
        for (int tries = 0; !cc.retire(s); ++tries) {
            if (cc.pins(s) || tries > 100000) return false;
            st_->reap(true);
        }
        ek_rb_[best] = s;
        ++ek_retired_;
        ek_harvest(best, ex_off_[s]);
        return true;
    }
    void ek_init_pool() {  // after map_pool: retirement bookkeeping (slots per class, slab offsets)
        if (ek_.empty()) return;
        auto& cc = st_->cache();
        ek_grow_ok_ = !ex_off_.empty() && !sch_.empty();
        for (auto& ch : sch_) ek_grow_ok_ &= (ek_bits_ & (1u << ch.mem_type)) != 0;
        for (uint32_t c = 0; c < cc.n_classes() && c < 2; ++c) ek_rb_[c] = cc.class_end(int(c));
        if (ek_grow_ok_) ek_init_pool_offsets();
        std::fprintf(stderr, "elastic KV: %zu sparse caches, %u positions backed (%.0f MiB), page %llu KiB, growth from the expert pool %s\n",
                     ek_.size(), o_.kv_base, double(ek_base_bytes_) / 1048576.0, (unsigned long long)(ek_page_ >> 10),
                     ek_grow_ok_ ? "on" : "UNAVAILABLE (memory type)");
    }
    uint64_t slab_bytes_used() const { uint64_t t = 0; for (auto& ch : sch_) t += ch.size; return ex_chunk_start_.empty() ? t : ex_chunk_start_.back() + sch_.back().size; }
    // Back positions [0, pos_end) (+ headroom, 4096-position steps)
    void ek_ensure(uint64_t pos_end) {
        if (ek_.empty() || pos_end <= ek_commit_) return;
        if (!ek_grow_ok_) throw std::runtime_error("context full (elastic KV cannot grow: memory type)");
        const uint64_t target = std::min<uint64_t>(o_.max_ctx, (pos_end + 1024 + 4095) / 4096 * 4096);
        uint64_t need = 0;
        for (auto& e : ek_) need += (target * e.per_pos + ek_page_ - 1) / ek_page_ - e.pages;
        for (SlotId q : pinned_) st_->cache().unpin(q);  // GPU idle: the last layer's pins can go now
        pinned_.clear();
        auto t0 = Clock::now();
        const uint64_t r0 = ek_retired_;
        while (ek_free_.size() < need)
            if (!ek_retire_one()) throw std::runtime_error("context full (elastic KV: no more slots to retire)");
        std::vector<std::vector<VkSparseMemoryBind>> mbs(ek_.size());
        std::vector<VkSparseBufferMemoryBindInfo> bi;
        for (size_t i = 0; i < ek_.size(); ++i) {
            auto& e = ek_[i];
            const uint64_t want = (target * e.per_pos + ek_page_ - 1) / ek_page_;
            for (uint64_t p = e.pages; p < want; ++p) {
                const auto pg = ek_free_.back();
                ek_free_.pop_back();
                mbs[i].push_back({p * ek_page_, std::min<uint64_t>(ek_page_, e.b.size - p * ek_page_), pg.first, pg.second, 0});
                e.ext.push_back(pg);
            }
            e.pages = want;
            if (!mbs[i].empty()) bi.push_back({e.b.buf, uint32_t(mbs[i].size()), mbs[i].data()});
        }
        ctx_.bind_sparse(bi);
        ek_commit_ = uint32_t(target);
        n_slots_live_ = n_slots_ - uint32_t(ek_retired_);
        std::fprintf(stderr, "elastic KV: %llu positions backed (+%llu slots retired, %llu total = %.2f GiB of the pool), %.1f ms\n",
                     (unsigned long long)target, (unsigned long long)(ek_retired_ - r0), (unsigned long long)ek_retired_,
                     double(ek_retired_) * slot_bytes_ / double(1ull << 30), secs(t0, Clock::now()) * 1e3);
    }
    // Give the pages above max(kv_base, pos_keep) back; at kv_base every retired slot returns to the pool
    void ek_shrink(uint64_t pos_keep) {
        if (ek_.empty()) return;
        const uint64_t target = std::max<uint64_t>(o_.kv_base, std::min<uint64_t>(o_.max_ctx, (pos_keep + 1024 + 4095) / 4096 * 4096));
        if (target >= ek_commit_) return;
        std::vector<std::vector<VkSparseMemoryBind>> mbs(ek_.size());
        std::vector<VkSparseBufferMemoryBindInfo> bi;
        for (size_t i = 0; i < ek_.size(); ++i) {
            auto& e = ek_[i];
            const uint64_t base_pages = (uint64_t(o_.kv_base) * e.per_pos + ek_page_ - 1) / ek_page_;
            const uint64_t want = std::max(base_pages, (target * e.per_pos + ek_page_ - 1) / ek_page_);
            while (e.pages > want) {
                --e.pages;
                mbs[i].push_back({e.pages * ek_page_, std::min<uint64_t>(ek_page_, e.b.size - e.pages * ek_page_), VK_NULL_HANDLE, 0, 0});
                ek_free_.push_back(e.ext.back());
                e.ext.pop_back();
            }
            if (!mbs[i].empty()) bi.push_back({e.b.buf, uint32_t(mbs[i].size()), mbs[i].data()});
        }
        ctx_.bind_sparse(bi);
        ek_commit_ = uint32_t(target);
        if (kv_hist_.size() > target) kv_hist_.resize(target);  // snapshots past the kept range are invalid now
        if (target == o_.kv_base) ek_return_all();
    }
    // every extension page (KV and carry) unbound: the retired slots go back to the pool
    void ek_return_all() {
        if (!ek_retired_ || ek_commit_ != o_.kv_base || !cek_.ext.empty() || !xek_.ext.empty()) return;
        auto& cc = st_->cache();
        for (uint32_t c = 0; c < cc.n_classes() && c < 2; ++c) {
            for (SlotId s = ek_rb_[c]; s < cc.class_end(int(c)); ++s) cc.unretire(s);
            ek_rb_[c] = cc.class_end(int(c));
        }
        ek_free_.clear();
        ek_retired_ = 0;
        ek_init_pool_offsets();
        n_slots_live_ = n_slots_;
        std::fprintf(stderr, "elastic KV: back to %u positions, every slot returned to the pool\n", o_.kv_base);
    }
    // S21 elastic carry: back the residual carry for N tokens (pages from retired expert slots, GPU idle); S22: and the
    // [X | Y] rows of the chunk-wide expert-major MoE
    void carry_grow(uint32_t N) {
        const bool c = cek_.b.buf && (uint64_t(N) * HCH * 4 + ek_page_ - 1) / ek_page_ > cek_.pages;
        const bool x = xek_.b.buf && xm_on() && (uint64_t(N) * XYS + ek_page_ - 1) / ek_page_ > xek_.pages;
        if (!c && !x) return;
        if (!ek_grow_ok_) throw std::runtime_error("prefill carry cannot grow (memory type): use --prefill-chunk <= 1024");
        for (SlotId q : pinned_) st_->cache().unpin(q);
        pinned_.clear();
        auto t0 = Clock::now();
        const uint64_t r0 = ek_retired_;
        if (c) ek_grow_buf(cek_, uint64_t(N) * HCH * 4);
        if (x) ek_grow_buf(xek_, uint64_t(N) * XYS);
        n_slots_live_ = n_slots_ - uint32_t(ek_retired_);
        std::fprintf(stderr, "elastic carry: %u tokens backed (+%llu slots retired), %.1f ms\n", N, (unsigned long long)(ek_retired_ - r0),
                     secs(t0, Clock::now()) * 1e3);
    }
    void ek_grow_buf(EkBuf& e, uint64_t bytes) {
        const uint64_t want = (bytes + ek_page_ - 1) / ek_page_;
        if (want <= e.pages) return;
        while (ek_free_.size() < want - e.pages)
            if (!ek_retire_one()) throw std::runtime_error("prefill carry: no more expert slots to retire");
        std::vector<VkSparseMemoryBind> mb;
        for (uint64_t pg = e.pages; pg < want; ++pg) {
            const auto f = ek_free_.back();
            ek_free_.pop_back();
            mb.push_back({pg * ek_page_, std::min<uint64_t>(ek_page_, e.b.size - pg * ek_page_), f.first, f.second, 0});
            e.ext.push_back(f);
        }
        e.pages = want;
        ctx_.bind_sparse({VkSparseBufferMemoryBindInfo{e.b.buf, uint32_t(mb.size()), mb.data()}});
    }
    void ek_release_buf(EkBuf& e, uint64_t base) {
        if (e.ext.empty()) return;
        std::vector<VkSparseMemoryBind> mb;
        while (e.pages > base) {
            --e.pages;
            mb.push_back({e.pages * ek_page_, std::min<uint64_t>(ek_page_, e.b.size - e.pages * ek_page_), VK_NULL_HANDLE, 0, 0});
            ek_free_.push_back(e.ext.back());
            e.ext.pop_back();
        }
        ctx_.bind_sparse({VkSparseBufferMemoryBindInfo{e.b.buf, uint32_t(mb.size()), mb.data()}});
    }
    // ... and give those pages back (first token after a prefill, reset, restore)
    void carry_release() {
        if (cek_.ext.empty() && xek_.ext.empty()) return;
        ek_release_buf(cek_, cek_base_);
        ek_release_buf(xek_, xek_base_);
        ek_return_all();
    }
    // S22: back the first e.pages pages of a sparse buffer from a resident chunk's slack (or its own allocation)
    void ek_back_base(EkBuf& e, uint32_t bits) {
        VkDeviceMemory bm = VK_NULL_HANDLE;
        uint64_t boff = 0;
        for (const auto& ch : d_.chunks)
            if (((bits >> ch.b.mem_type) & 1u) && ch.b.size - std::min(ch.b.size, (ch.top + ek_page_ - 1) / ek_page_ * ek_page_) >= e.pages * ek_page_) {
                const uint64_t a = d_.alloc(e.pages * ek_page_, ek_page_).first;
                for (const auto& c2 : d_.chunks)
                    if (a >= c2.b.addr && a < c2.b.addr + c2.b.size) { bm = c2.b.mem; boff = a - c2.b.addr; }
                break;
            }
        if (!bm) { uint32_t type = 0; guard_early(e.pages * ek_page_); e.base = bm = ctx_.alloc_raw(e.pages * ek_page_, bits, type); }
        VkSparseMemoryBind mb{0, e.pages * ek_page_, bm, boff, 0};
        ctx_.bind_sparse({VkSparseBufferMemoryBindInfo{e.b.buf, 1, &mb}});
    }
    bool xm_on() const { return false; }
    void ek_init_pool_offsets() {
        auto& cc = st_->cache();
        for (uint32_t c = 0; c < cc.n_classes() && c < 2; ++c) {
            const SlotId last = cc.class_end(int(c)) - 1;
            ek_hlo_[c] = last + 1 < ex_off_.size() ? ex_off_[last + 1] : slab_bytes_used();
        }
    }
    uint32_t kv_backed() const { return ek_.empty() ? o_.max_ctx : ek_commit_; }
    std::string footprint_path() const {
        char b[160];
        std::snprintf(b, sizeof b, "/footprint_glmf_m%d_c%u_s%u_p%u.txt", o_.mtp ? 1 : (o_.verify_on ? 2 : 0), ek_on() ? o_.kv_base : o_.max_ctx, o_.snapshots, o_.prefill_chunk);
        return o_.dir + b;
    }
    void ttm_drain(const char* when) {
        uint64_t first = 0, last = 0;
        for (int i = 0; i < 4096; ++i) {  // "node: count/scanned": count = pages in the pool before this batch
            FILE* f = std::fopen("/sys/kernel/debug/ttm/page_pool_shrink", "r");
            if (!f) return;
            unsigned long a = 0, b = 0;
            const int r = std::fscanf(f, "%*d: %lu/%lu", &a, &b);
            std::fclose(f);
            if (r < 1) break;
            if (a > (1ul << 60)) a = 0;  // SHRINK_EMPTY (-2) once the pool is empty
            if (i == 0) first = a;
            last = a;
            if (a == 0) break;
        }
        const uint64_t freed = first - std::min(first, last);
        if (freed >= 256) std::fprintf(stderr, "ttm pool (%s): %.0f MiB of cached GTT pages released\n", when, double(freed) * 4096.0 / 1048576.0);
    }
    void early_reserve() {
        ttm_drain("early");
        ::malloc_trim(0);
        ::sync();
        if (FILE* f = std::fopen("/proc/sys/vm/drop_caches", "w")) { std::fputs("3\n", f); std::fclose(f); }
        if (FILE* f = std::fopen("/proc/sys/vm/compact_memory", "w")) { std::fputs("1\n", f); std::fclose(f); }
        {  // leaked free hugepages (an engine killed before the S15 handler) go back first
            const long tot = hugepages(), fr = long(meminfo_kib("HugePages_Free:")), rs = long(meminfo_kib("HugePages_Rsvd:"));
            const long in_use = std::max(0L, tot - fr + rs);
            if (tot > in_use) set_hugepages(in_use);
        }
        avail0_kib_ = meminfo_kib("MemAvailable:") - meminfo_kib("CmaFree:");
        // S22: the file holds "largest last" (KiB). The largest-ever value under-reserved by ~1.1 GiB (2722 vs 1584 MiB
        // measured on the next run): every 2 MiB block not reserved here must come from memory the dense weights' 4 KiB
        // pages have fragmented (measured: 147-362 hugepages = 3-7% of the slots lost). guard_early hands pages back if a
        // load allocation runs short, so the last measurement + 64 MiB is used (never more than the largest); the measurement counts the pages handed back.
        double fp = 0, fpl = 0;
        if (FILE* f = std::fopen(footprint_path().c_str(), "r")) {
            const int r = std::fscanf(f, "%lf %lf", &fp, &fpl);
            if (r < 1) fp = 0;
            if (r < 2) fpl = fp;
            std::fclose(f);
        }
        if (fp <= 0) { std::fprintf(stderr, "hugetlb early: no footprint for this configuration yet (measured this run)\n"); return; }
        const double fpmax = fp;
        fp = std::min(fpmax, fpl + 64.0 * 1024);
        const double rst = double(NKDA) * (double(KH_) * KD * KD * 4 + double(CONV) * 3 * 4);
        const double cma = meminfo_kib("CmaFree:"), snaps = double(o_.snapshots) * rst / 1024.0;
        const double kib = avail0_kib_ - fp - double(o_.pool_reserve_mib) * 1024 - std::max(0.0, snaps - cma) - 64.0 * 1024;  // 64 MiB margin
        long n = long(kib / (2048.0 - (o_.hp_vmemmap ? 28.0 : 0.0)));  // vm.hugetlb_optimize_vmemmap returns 28 KiB per page
        if (o_.pool_gib > 0) n = std::min(n, long(o_.pool_gib * 1024.0 * 1024.0 / 2048.0) + 8);
        if (n < 256) return;
        prev_hugepages_ = hugepages();
        g_hugepages_restore = prev_hugepages_;
        const long got = set_hugepages(prev_hugepages_ + n) - prev_hugepages_;
        early_hp_ = std::max(0L, got);
        avail_e_kib_ = meminfo_kib("MemAvailable:") - meminfo_kib("CmaFree:");  // after the reservation (incl. returned vmemmap)
        std::fprintf(stderr, "hugetlb early: %ld of %ld x 2 MiB reserved before the weights (footprint %.0f MiB: last %.0f + 64, largest %.0f)\n",
                     early_hp_, n, fp / 1024, fpl / 1024, fpmax / 1024);
    }
    // S18: an allocation of `bytes` is about to come from ordinary memory while early hugepages are held: if it would leave
    // less than 192 MiB, give hugepages back first (the OOM killer would otherwise take the engine mid-load)
    void guard_early(uint64_t bytes) {
        if (early_hp_ <= 0) return;
        const double free_kib = meminfo_kib("MemAvailable:") - meminfo_kib("CmaFree:"), need_kib = double(bytes) / 1024.0 + 192.0 * 1024;
        if (free_kib >= need_kib) return;
        const long rel = std::min(early_hp_, long((need_kib - free_kib) / 2048.0) + 1);
        set_hugepages(hugepages() - rel);
        early_hp_ -= rel;
        early_back_ += rel;
        std::fprintf(stderr, "hugetlb early: memory short during load, %ld hugepages handed back\n", rel);
    }
    void map_pool() {
        ttm_drain("pool");
        ::malloc_trim(0);  // MemAvailable must not count the loader's freed buffers as used
        if (o_.slab_hugetlb) {  // S17: clean page cache + reclaimable slab (TTM page pool shrinker) out, then compact
            ::sync();
            if (FILE* f = std::fopen("/proc/sys/vm/drop_caches", "w")) { std::fputs("3\n", f); std::fclose(f); }
            if (FILE* f = std::fopen("/proc/sys/vm/compact_memory", "w")) { std::fputs("1\n", f); std::fclose(f); }
        }
        if (o_.slab_hugetlb) {
            // S15: free hugepages nobody has reserved are a leak (an engine killed by a signal before the S15 handler):
            // release them BEFORE sizing the pool so MemAvailable counts them; only in-use pages are restored at exit.
            const long tot = hugepages(), fr = long(meminfo_kib("HugePages_Free:")), rs = long(meminfo_kib("HugePages_Rsvd:"));
            const long in_use = std::max(0L, tot - fr + rs);
            if (tot > in_use + early_hp_) {
                std::fprintf(stderr, "hugetlb: released %ld leaked free hugepages (%ld in use by others)\n", tot - in_use - early_hp_, in_use);
                set_hugepages(in_use + early_hp_);
            }
            // S18: this configuration's memory footprint (weights, activations, KV, state) for the next early reservation
            if (avail0_kib_ > 0) {
                // pages guard_early handed back raised MemAvailable by ~2020 KiB each: they were consumed by the load too
                const double fp = (early_hp_ || early_back_ ? avail_e_kib_ : avail0_kib_) - (meminfo_kib("MemAvailable:") - meminfo_kib("CmaFree:"))
                                + double(early_back_) * (2048.0 - (o_.hp_vmemmap ? 28.0 : 0.0));
                double old = 0;
                if (FILE* f = std::fopen(footprint_path().c_str(), "r")) { if (std::fscanf(f, "%lf", &old) != 1) old = 0; std::fclose(f); }
                std::fprintf(stderr, "hugetlb footprint: measured %.0f MiB (file %.0f), early %ld pages, MemAvailable-CmaFree %.0f -> %.0f -> %.0f MiB%c",
                             fp / 1024, old / 1024, early_hp_, avail0_kib_ / 1024, avail_e_kib_ / 1024,
                             (meminfo_kib("MemAvailable:") - meminfo_kib("CmaFree:")) / 1024, 10);
                if (fp > 0)
                    if (FILE* f = std::fopen(footprint_path().c_str(), "w")) { std::fprintf(f, "%.0f %.0f\n", std::max(fp, old), fp); std::fclose(f); }
            }
        }
        slot_bytes_ = o_.bits == 3 ? *std::max_element(ex_slot_.begin(), ex_slot_.end())  // v0: one pool, largest slot
                                   : uint32_t(o_.bits == 4 ? qn::ExpertLayout<4>().bytes : qn::ExpertLayout<2>().bytes);
        spc_ = uint32_t((1ull << 30) / slot_bytes_);
        // Hard ceiling, also for an explicit --pool-gib (S14: a 9.9 GiB pool, 130 MiB past the edge, left the console
        // unreachable: the killed engine's pinned pages could not be released fast enough and userspace starved).
        const double cma0 = meminfo_kib("CmaFree:"), snaps0 = double(o_.snapshots) * double(rstate_bytes_) / 1024.0;
        const double ceiling_gib = (meminfo_kib("MemAvailable:") - cma0 - double(o_.pool_floor_mib) * 1024 - std::max(0.0, snaps0 - cma0) + double(early_hp_) * 2048.0) / (1024.0 * 1024.0);
        if (o_.pool_gib > 0 && o_.pool_gib > ceiling_gib && !o_.force_pool) {
            std::fprintf(stderr, "pool %.2f GiB exceeds what can be pinned safely (%.2f GiB): clamped (--force-pool overrides)\n", o_.pool_gib, ceiling_gib);
            o_.pool_gib = ceiling_gib;
        }
        o_.pool_auto_ = o_.pool_gib <= 0;
        if (o_.pool_gib <= 0) {
            // auto (S14): what the kernel can still give us AFTER the weights are resident. CmaFree is excluded:
            // udmabuf long-term-pins its pages and pinned pages may not live in CMA (a 9.5 GiB pool OOM-killed
            // NetworkManager/sshd although MemAvailable said it fit).
            // host snapshots are allocated later from movable memory: CMA-typed pages cover them first
            const double cma = meminfo_kib("CmaFree:"), snaps = double(o_.snapshots) * double(rstate_bytes_) / 1024.0;
            const double avail = meminfo_kib("MemAvailable:") - cma - double(o_.pool_reserve_mib) * 1024 - std::max(0.0, snaps - cma) + double(early_hp_) * 2048.0;
            o_.pool_gib = std::max(0.5, avail / (1024.0 * 1024.0));
            std::fprintf(stderr, "pool auto: %.2f GiB (MemAvailable - CmaFree - %u MiB)\n", o_.pool_gib, o_.pool_reserve_mib);
        }
        uint64_t want_slots = uint64_t(o_.pool_gib * double(1ull << 30)) / slot_bytes_;
        if (o_.slab_hugetlb) {
            // 2 MiB hugetlb slab (S14b): with vm.hugetlb_optimize_vmemmap=1 every hugepage returns 28 KiB of struct-page
            // memmap (~150 MiB on a 10.6 GiB pool) and the slab needs no 4 KiB page tables (~18 MiB). Reserve in two
            // steps so an auto-sized pool also absorbs the memmap the first step gave back.
            const uint64_t HP = 2ull << 20;
            if (!early_hp_) prev_hugepages_ = hugepages();  // S18: else set by early_reserve (our early pages are not "previous")
            g_hugepages_restore = prev_hugepages_;
            const bool autosz = o_.pool_auto_;
            long need = long((want_slots * slot_bytes_ + HP - 1) / HP);
            long got = set_hugepages(need);
            // S17: the dense weights (2.7 GiB of scattered 4 KiB GTT pages) were just allocated: the buddy lists can be
            // short of 2 MiB blocks (measured: 4,720 of 5,450 -> the whole slab fell back to 4 KiB pages, -3.4% slots).
            // Compact and retry a few times before falling back.
            for (int tries = 0; got < need && tries < 4; ++tries) {
                if (FILE* f = std::fopen("/proc/sys/vm/compact_memory", "w")) { std::fputs("1\n", f); std::fclose(f); }
                const long g2 = set_hugepages(need);
                std::fprintf(stderr, "hugetlb: compaction pass %d: %ld -> %ld of %ld hugepages\n", tries + 1, got, g2, need);
                if (g2 <= got && tries > 0) { got = g2; break; }
                got = g2;
            }
            if (autosz && got == need) {
                const double extra_kib = meminfo_kib("MemAvailable:") - meminfo_kib("CmaFree:") - double(o_.pool_reserve_mib) * 1024
                                       - std::max(0.0, double(o_.snapshots) * double(rstate_bytes_) / 1024.0 - meminfo_kib("CmaFree:"));
                if (extra_kib > 64.0 * 1024) { need += long(extra_kib * 1024.0 / double(HP)); got = set_hugepages(need); }
            }
            const long need0 = long((want_slots * slot_bytes_ + HP - 1) / HP);
            if (got < need0 * 9 / 10) {  // fragmented (long uptime): fall back to the 4 KiB slab at the computed size
                std::fprintf(stderr, "hugetlb slab: only %ld of %ld hugepages available, using 4 KiB pages\n", got, need0);
                set_hugepages(prev_hugepages_);
                o_.slab_hugetlb = false;
            } else {
                const uint64_t fit = uint64_t(got) * HP / slot_bytes_;
                if (autosz) want_slots = fit; else want_slots = std::min(want_slots, fit);
            }
            o_.pool_gib = double(want_slots * slot_bytes_) / double(1ull << 30);
            if (o_.slab_hugetlb) std::fprintf(stderr, "hugetlb slab: %ld x 2 MiB reserved -> %.2f GiB pool (%llu slots)\n", got, o_.pool_gib, (unsigned long long)want_slots);
            if (want_slots == 0) throw std::runtime_error("no hugepages could be reserved");
        }
        StreamerConfig cfg;
        uint64_t slab_bytes = want_slots * slot_bytes_;
        std::vector<size_t> chunk_lens;
        if (o_.bits == 3 && o_.size_classes) {
            // S15b: two slot classes (GLM: K2 layers / K3 layers) instead of the largest slot for every expert.
            // Class share of the slots = share of layers (a layer's experts only live in its class's LRU).
            uint32_t b[2] = {0, 0}, nl[2] = {0, 0};
            std::vector<uint8_t> lc(L + 1, 0);
            const uint32_t big = *std::max_element(ex_slot_.begin(), ex_slot_.begin() + L);  // class 1 = the larger slot size
            for (uint32_t l = 0; l < L; ++l) { if (!ex_slot_[l]) continue; lc[l] = ex_slot_[l] == big; b[lc[l]] = std::max(b[lc[l]], ex_slot_[l]); ++nl[lc[l]]; }
            if (ex_slot_[L]) {  // S18: the MTP layer joins the class of its slot size (2.68 pack + 3.18 MTP experts: K=3 = class 1)
                lc[L] = ex_slot_[L] == big;
                if (o_.mtp_class_share) ++nl[lc[L]];
                if (ex_slot_[L] > b[lc[L]]) throw std::runtime_error("MTP expert slot larger than its size class");
            }
            // window 7: ONE slot size (glm205u2: every layer K2) = one class, still laid out explicitly. Without this the pool fell
            // to the implicit uniform layout (no slot offsets) and elastic growth (KV past kv_base, prefill rows past 128)
            // was unavailable: every served prompt of > 128 new tokens failed with "prefill rows cannot grow"
            const bool one = !(nl[0] && nl[1]);
            if (one) { std::fill(lc.begin(), lc.end(), uint8_t(0)); b[0] = big; b[1] = big; nl[0] += nl[1]; nl[1] = 0; }
            {
                const double f1 = one ? 0.0 : double(nl[1]) / double(nl[0] + nl[1]);
                uint64_t n = uint64_t(double(slab_bytes) / (f1 * b[1] + (1 - f1) * b[0]));
                uint64_t n1 = uint64_t(std::llround(f1 * double(n))), n0 = n - n1;
                while (n0 * b[0] + n1 * b[1] > slab_bytes) { if (n0 > n1 * 5) --n0; else --n1; }
                // S24: the wide prefill pins the experts of two consecutive layers of a chunk (<= E each, same class for
                // layers 0-3 / 44-47): a class below 2 E + slack saturates and the prefill can never finish
                const uint64_t floor = kClassFloor;
                if (!one && n1 < floor && slab_bytes > floor * (b[0] + b[1])) { n1 = floor; n0 = (slab_bytes - n1 * b[1]) / b[0]; }
                if (!one && n0 < floor && slab_bytes > floor * (b[0] + b[1])) { n0 = floor; n1 = (slab_bytes - n0 * b[0]) / b[1]; }
                uint64_t off = 0;
                for (int c = 0; c < 2; ++c) {
                    const uint64_t per = (1ull << 30) / b[c], cnt = c ? n1 : n0;
                    for (uint64_t s = 0; s < cnt; s += per) {
                        const uint64_t k = std::min(per, cnt - s);
                        cfg.chunks.push_back({off, k * b[c]});
                        chunk_lens.push_back(size_t(k * b[c]));
                        for (uint64_t j = 0; j < k; ++j) {
                            cfg.slot_off.push_back(off + j * b[c]);
                            cfg.slot_chunk.push_back(uint16_t(cfg.chunks.size() - 1));
                        }
                        off += k * b[c];
                    }
                }
                cfg.layer_class = lc;
                cfg.n_class0 = uint32_t(n0);
                std::fprintf(stderr, "EXL3 size classes: %llu x %.2f MB (K2 layers 3-28) + %llu x %.2f MB (K3 layers 29-44) = %llu slots (uniform: %llu)\n",
                             (unsigned long long)n0, b[0] / 1e6, (unsigned long long)n1, b[1] / 1e6, (unsigned long long)(n0 + n1),
                             (unsigned long long)want_slots);
                slab_bytes = off;
            }
        }
        slab_ = platform::map_udmabuf(slab_bytes, uint64_t(spc_) * slot_bytes_, o_.slab_hugetlb, chunk_lens.empty() ? nullptr : &chunk_lens);
        cfg.pack_path = o_.dir + "/" + o_.pack + ".pack";
        cfg.primary_mbps = o_.pack_mbps;
        for (const auto& [path, mbps] : o_.mirrors) {
            cfg.mirrors.push_back({path, mbps});
            std::fprintf(stderr, "pack mirror: %s (%.0f MB/s)\n", path.c_str(), mbps);
        }
        cfg.layers = L + 1;
        cfg.experts = E;
        cfg.slot_bytes = slot_bytes_;
        cfg.iopoll = false;
        if (o_.iopoll) {   // H1: only with poll queues (an IOPOLL ring on a drive without them fails every read)
            uint64_t pq = 0;
            if (FILE* f = std::fopen("/sys/module/nvme/parameters/poll_queues", "r")) { if (std::fscanf(f, "%llu", reinterpret_cast<unsigned long long*>(&pq)) != 1) pq = 0; std::fclose(f); }
            cfg.iopoll = pq > 0;
            std::fprintf(stderr, "iopoll: %s (nvme poll_queues %llu)\n", cfg.iopoll ? "on" : "OFF: add nvme.poll_queues=4 to the kernel cmdline", (unsigned long long)pq);
        }
        cfg.policy = o_.lfu_half_life > 0 ? Policy::LFU : Policy::LRU;
        cfg.split = o_.read_split;
        if (o_.bits == 3) {  // expert (l, e) at base[l] + e * slot[l]; layer 45 = MTP (pack layer 45)
            cfg.layer_base.assign(ex_base_.begin(), ex_base_.end());
            cfg.layer_bytes.assign(ex_slot_.begin(), ex_slot_.end());
            // no MTP layer: give its (never read) row the SMALL slot of class 0, the class it defaults to. With the largest slot
            // here, the lowmem tier sized every class-0 (K2) entry 9.48 instead of 6.33 MB: 83 instead of ~104 entries
            if (!ex_slot_[L]) { cfg.layer_base[L] = 0; cfg.layer_bytes[L] = ex_slot_[MOE0]; }
        }
        if (o_.staged && o_.bits == 3) {   // GLM slot: down hdr | down trellis | gate hdr+trellis | up hdr+trellis
            cfg.stage_lo.assign(L + 1, 0);
            cfg.stage_hi.assign(L + 1, 0);
            for (uint32_t l = 0; l <= L; ++l) {
                const uint32_t k2 = ex_k2_[l] ? ex_k2_[l] : ex_k2_[MOE0];
                if (l < MOE0) continue;
                cfg.stage_lo[l] = 16384;                                     // down suh/svh/mul1 (12,292 B) + 4 KiB of its trellis
                cfg.stage_hi[l] = (12292u + 524288u * k2) & ~4095u;          // gate header (2,109,444 at K2) rounded down
            }
            std::fprintf(stderr, "staged expert reads: stage 1 = [0, 16 KiB) + [%u, end) (K2), then the down trellis\n", cfg.stage_hi[MOE0]);
        }
        cfg.sqpoll_cpu = o_.sqpoll_cpu;
        st_ = std::make_unique<ExpertStreamer>(cfg, slab_.ptr, slab_bytes);
        if (o_.lfu_half_life > 0) st_->cache().lfu_set_half_life(o_.lfu_half_life);
        if (o_.cyc_beta > 0 && o_.lfu_half_life > 0) st_->cache().set_cycle(o_.cyc_beta);   // S37
        if (!o_.tier_dev.empty()) {  // S31
            try {
                st_->enable_tier(o_.tier_dev, o_.tier_mib << 20, o_.tier_threads, o_.tier_window, o_.tier_min_score);
            } catch (const std::exception& ex) {
                std::fprintf(stderr, "lowmem tier OFF: %s\n", ex.what());
            }
        }
        if (o_.lfu_half_life > 0 && o_.mtp && o_.mtp_lfu_w != 1.0) st_->cache().lfu_set_layer_weight(L, o_.mtp_lfu_w);
        n_slots_ = st_->cache().n_slots();
        for (size_t c = 0; c < slab_.dmabufs.size(); ++c) {
            const uint64_t len = chunk_lens.empty() ? std::min<uint64_t>(slab_.chunk_bytes, slab_.bytes - c * slab_.chunk_bytes)
                                                    : (c + 1 == chunk_lens.size() ? slab_.bytes - cfg.chunks[c].first : chunk_lens[c]);
            sch_.push_back(ctx_.import_dmabuf(slab_.dmabufs[c], len));
        }
        if (!cfg.slot_off.empty()) {
            ex_off_ = cfg.slot_off;
            ex_chunk_ = cfg.slot_chunk;
            for (auto& ch : cfg.chunks) ex_chunk_start_.push_back(ch.first);
        }
    }
    static long hugepages() {
        long n = -1;
        if (FILE* f = std::fopen("/proc/sys/vm/nr_hugepages", "r")) { if (std::fscanf(f, "%ld", &n) != 1) n = -1; std::fclose(f); }
        return n;
    }
    static long set_hugepages(long n) {
        if (FILE* f = std::fopen("/proc/sys/vm/nr_hugepages", "w")) { std::fprintf(f, "%ld\n", n); std::fclose(f); }
        return hugepages();
    }
    long prev_hugepages_ = -1;
    long early_hp_ = 0;        // S18: hugepages reserved before the weights
    long early_back_ = 0;      // S22: of those, handed back by guard_early during the load
    double avail0_kib_ = 0, avail_e_kib_ = 0;
    static double meminfo_kib(const char* key) {
        FILE* f = std::fopen("/proc/meminfo", "r");
        if (!f) return 0;
        char k[64];
        double v = 0, out = 0;
        while (std::fscanf(f, "%63s %lf kB", k, &v) == 2) if (!std::strcmp(k, key)) { out = v; break; }
        std::fclose(f);
        return out;
    }
    uint64_t slot_addr(SlotId s) const {
        if (!ex_off_.empty()) return sch_[ex_chunk_[s]].addr + (ex_off_[s] - ex_chunk_start_[ex_chunk_[s]]);
        return sch_[s / spc_].addr + uint64_t(s % spc_) * slot_bytes_;
    }

    // ------------------------------------------------------------ pipelines
    void load_pipelines() {
        const std::string& s = o_.shaders;
        pLinIn_ = ctx_.pipeline(s + "/ds_lin_in.spv", sizeof(PcLin), 0);
        pLinOut_ = ctx_.pipeline(s + "/ds_lin_out.spv", sizeof(PcLin), 0);
        pOps_ = ctx_.pipeline(s + "/ds_ops.spv", sizeof(PcOps), 32);
        pHc_ = ctx_.pipeline(s + "/glm_hc.spv", sizeof(PcHc), 32);
        pHcx_ = ctx_.pipeline(s + (o_.hcx2 ? "/glm_hcx2.spv" : "/glm_hcx.spv"), sizeof(PcHcx), 32);
        const std::string kq = o_.kvq == 8 ? "_q8" : o_.kvq == 4 ? "_q4" : "";
        pAttn_ = ctx_.pipeline(s + "/glm_attn" + kq + ".spv", sizeof(DsPcAttn), 32);
        pRowpack_ = ctx_.pipeline(s + "/glm_rowpack" + kq + ".spv", sizeof(PcRowpack), 0);
        if (o_.kvq != 4) pAttnHg_ = ctx_.pipeline(s + "/glm_attn_hg" + kq + ".spv", sizeof(DsPcAttn), 32);   // q4 rows: per-head kernel (rotation)
        if (!o_.no_hgemm) pHg_ = ctx_.pipeline(s + "/glm_hgemm.spv", sizeof(PcHg), 32);   // prefill fp16-weight GEMM
        if (o_.kvq == 0 && !o_.attn_dec_old) {   // 2026-11-18: decode attention = MQA over row splits + combine
            pAttnDq_ = ctx_.pipeline(s + (o_.attn_dq4 ? "/glm_attn_dq.spv" : "/glm_attn_dq2.spv"), sizeof(DsPcAttn), 32);
            pAttnDqc_ = ctx_.pipeline(s + "/glm_attn_dqc.spv", sizeof(DsPcAttn), 32);
        }
        if (o_.kvq == 0 && !o_.attn_hg) pAttnMq_ = ctx_.pipeline(s + (o_.attn_mq1 ? "/glm_attn_mq.spv" : "/glm_attn_mq4.spv"), sizeof(DsPcAttn), 32);   // bf16 rows: MQA prefill attention
        pWcv_ = ctx_.pipeline(s + "/w_gdn_conv.spv", sizeof(PcWConv), 0);
        pEmb_ = ctx_.pipeline(s + "/glm_embed.spv", sizeof(PcEmbed), 0);
        pMvZ_ = ctx_.pipeline(s + "/ds_mv_z.spv", sizeof(PcMvZ), 32);
        pWkda_ = ctx_.pipeline(s + "/w_kda_step.spv", sizeof(PcWKda), 0);
        if (idx_on_) {
            pIdx_[0] = ctx_.pipeline(s + "/glm_idx_prep.spv", sizeof(PcIdx), 0);
            const std::string pq = o_.kvq ? "_q8" : "";   // C4: int8 pooled keys with a quantized KV
            pIdx_[1] = ctx_.pipeline(s + "/glm_idx_pool" + pq + ".spv", sizeof(PcIdx), 0);
            pIdx_[2] = ctx_.pipeline(s + "/glm_idx_score" + pq + ".spv", sizeof(PcIdx), 0);
            pIdx_[3] = ctx_.pipeline(s + "/glm_idx_select.spv", sizeof(PcIdx), 0);
            if (!o_.idx_score1) pIdxS2_ = ctx_.pipeline(s + "/glm_idx_score2" + pq + ".spv", sizeof(PcIdx), 0);   // prefill score: 64 pools x 2 queries per WG
        }
        pMv_ = ctx_.pipeline(s + "/ds_mv.spv", sizeof(PcMv), 32);
        pConv_ = ctx_.pipeline(s + "/gdn_conv.spv", sizeof(PcConv), 0);
        pKda_ = ctx_.pipeline(s + "/kda_step.spv", sizeof(PcKda), 0);
        pRowput_ = ctx_.pipeline(s + "/glm_rowput.spv", sizeof(PcRowput), 0);
        pAm_ = ctx_.pipeline(s + "/argmax.spv", sizeof(PcArgmax), 0);
        pTk_ = ctx_.pipeline(s + "/topk_glm.spv", sizeof(PcTopkG));
        pTk2_ = ctx_.pipeline(s + "/topk2_glm.spv", sizeof(PcTopk2G));
        pGate_ = ctx_.pipeline(s + "/gate.spv", sizeof(PcGate), 64);
        for (uint32_t k : {3u, 4u, 5u}) {
            pXmvK_[k] = ctx_.pipeline(s + "/exl3_xmv_k" + std::to_string(k) + ".spv", sizeof(PcMv6), 32);
            pXmvKs_[k] = ctx_.pipeline(s + "/exl3_xmv_k" + std::to_string(k) + "_ks.spv", sizeof(PcMv6), 32);
            if (o_.nt4) {
                const std::string sf = o_.nt_tiles == 1 ? "_nt1.spv" : "_nt4.spv";
                pXmvKN_[k] = ctx_.pipeline(s + "/exl3_xmv_k" + std::to_string(k) + sf, sizeof(PcMv6), 32);
                pXmvKsN_[k] = ctx_.pipeline(s + "/exl3_xmv_k" + std::to_string(k) + "_ks" + sf, sizeof(PcMv6), 32);
            }
        }
        const char* tag[2] = {"k2", "k3"};
        for (int i = 0; i < 2; ++i) {
            pHad_[i] = ctx_.pipeline(s + "/glm_had_in_" + std::string(tag[i]) + ".spv", sizeof(PcHad), 0);
            {   // window 17 diagnostics: GLM_XE_SUFFIX=_nodec|_nox swaps the K2 expert matvec (timing only, wrong output)
                const char* sfx = std::getenv("GLM_XE_SUFFIX");
                pXe_[i] = ctx_.pipeline(s + "/exl3_xmv_" + std::string(tag[i]) + (sfx && i == 0 ? sfx : "") + ".spv", sizeof(PcMv6), 32);
            }
            if (o_.nt4) pXeN_[i] = ctx_.pipeline(s + "/exl3_xmv_" + std::string(tag[i]) + (o_.nt_tiles == 1 ? "_nt1.spv" : "_nt4.spv"), sizeof(PcMv6), 32);
            pAct_[i] = ctx_.pipeline(s + "/glm_act_" + std::string(tag[i]) + ".spv", sizeof(PcAct), 32);
            pCmb_[i] = ctx_.pipeline(s + "/glm_combine_" + std::string(tag[i]) + ".spv", sizeof(PcCmb), 0);
            pXlE_[i] = ctx_.pipeline(s + (o_.pk16 ? "/exl3_xmvl16_glm_" : "/exl3_xmvl_glm_") + std::string(tag[i]) + xsuf() + ".spv", sizeof(PcXl), 32);
            pMoeB_[i] = ctx_.pipeline(s + "/glm_moe_b_" + std::string(tag[i]) + ".spv", sizeof(PcMoeB), 32);
        }
        if (any_pk_) {   // pk2rL expert layers: decode matvec + pk16 prefill GEMM compiled with -DPK2RL
            if (o_.nt4 || !o_.pk16) throw std::runtime_error("pk2rL pack layers need --pk16, no --nt4");
            pXeP_ = ctx_.pipeline(s + "/exl3_xmv_k2_pk2rl.spv", sizeof(PcMv6), 32);
            pXlEP_ = ctx_.pipeline(s + "/exl3_xmvl16_glm_k2" + std::string(xsuf()) + "_pk2rl.spv", sizeof(PcXl), 32);
            uint32_t n = 0;
            for (uint32_t l = MOE0; l < L; ++l) n += ex_fmt_[l];
            std::fprintf(stderr, "[glm] pk2rL expert layers: %u\n", n);
        }
        pXmvK_[2] = pXe_[0];   // K=2 trunk (MTP layer): the K2 expert matvec
        if (o_.nt4) pXmvKN_[2] = pXeN_[0];
        pXlK_[3] = pXlE_[1];   // K=3 dense MLP batch: the K3 expert shader
        pXlK_[4] = ctx_.pipeline(s + (o_.pk16 ? "/exl3_xmvl16_k4" + std::string(xsuf()) + ".spv" : std::string("/exl3_xmvl_k4.spv")), sizeof(PcXl), 32);   // --pk16: packed fp16 GEMM
        pXlK_[5] = ctx_.pipeline(s + (o_.pk16 ? "/exl3_xmvl16_k5" + std::string(xsuf()) + ".spv" : std::string("/exl3_xmvl_k5.spv")), sizeof(PcXl), 32);
        if (o_.mtp || o_.verify_on) {   // 2026-11-18 verify2: NB = 2 decode-once matvecs by K + the mailbox publish store
            for (uint32_t k : {2u, 3u, 4u, 5u}) pXb_[k] = ctx_.pipeline(s + "/exl3_xmvb_glm_k" + std::to_string(k) + "_2.spv", sizeof(PcXb), 32);
            if (any_pk_) pXbP_ = ctx_.pipeline(s + "/exl3_xmvb_glm_k2_2_pk2rl.spv", sizeof(PcXb), 32);   // 2026-11-20: pk2rL expert layers
            for (uint32_t k : {3u, 4u, 5u}) pXbKs_[k] = ctx_.pipeline(s + "/exl3_xmvb_glm_k" + std::to_string(k) + "_2_ks.spv", sizeof(PcXb), 32);
            pStore_ = ctx_.pipeline(s + "/glm_store.spv", sizeof(PcStore), 0);
            v2_ok_ = o_.prefill_chunk >= 2;
            if (o_.mtp)
                std::fprintf(stderr, "[glm] MTP: %s (layer 45 experts K%u, eh_proj %s)\n",
                             v2_ok_ && ex_k2_[L] != 0 ? "on" : "OFF (needs --chunk >= 2 and layer 45 in the pack)",
                             ex_k2_[L] / 2, mtp_eh16_ ? "BF16 sidecar" : "EXL3");
            else
                std::fprintf(stderr, "[glm] verify2 (PLD): %s\n", v2_ok_ ? "on" : "OFF (needs --chunk >= 2)");
        }
    }

    // ------------------------------------------------------------ command helpers (runtime-glm kernels)
    VkCommandBuffer begin() {
        auto cb = ctx_.cmd();
        vk::Ctx::begin(cb);
        if (pf_on_) {   // --prof-pf: a timestamp before every dispatch of this command buffer
            vkCmdResetQueryPool(cb, pfq_, 0, kPfqCap);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, pfq_, 0);   // ts[i + 1] follows dispatch i (hook after it)
            pfq_n_ = 1;
            pf_names_.clear();
            vk::Ctx::on_dispatch = &FlashEngine::pf_hook;
            vk::Ctx::on_dispatch_ctx = this;
        }
        return cb;
    }
    void submit(VkCommandBuffer cb) {
        vk::Ctx::end(cb);
        const auto t0 = Clock::now();
        ctx_.run(cb);
        stats_.t_gpu += secs(t0, Clock::now());
        if (pf_on_ && pfq_n_ > 1) {
            auto ts = ctx_.read_ts(pfq_, pfq_n_);
            for (uint32_t i = 0; i + 1 < pfq_n_ && i < pf_names_.size(); ++i) {
                auto& e = pkt_[pf_names_[i]];
                e.first += double(ts[i + 1] - ts[i]) * ctx_.ts_period_ns * 1e-9;
                ++e.second;
            }
        }
        ++n_submit;
        eoff_ = 0;
        vkFreeCommandBuffers(ctx_.dev, ctx_.pool, 1, &cb);
    }
    // --pf-async: submit without waiting; the fence + command buffer are retired by pf_drain (FIFO = submission order)
    struct PfPend { VkFence f; VkCommandBuffer cb; };
    std::deque<PfPend> pf_pend_;
    std::vector<int32_t> te_;    // moe_b scratch: token -> combine entry
    std::vector<uint32_t> tkh_;  // moe_b scratch: combine entries (host copy)
    void submit_async(VkCommandBuffer cb) {
        vk::Ctx::end(cb);
        VkFence f = ctx_.fence();
        ctx_.submit(cb, f);
        pf_pend_.push_back({f, cb});
        ++n_submit;
    }
    void pf_drain(size_t keep) {
        while (pf_pend_.size() > keep) {
            const auto t0 = Clock::now();
            ctx_.wait(pf_pend_.front().f);
            stats_.t_gpu += secs(t0, Clock::now());
            vkDestroyFence(ctx_.dev, pf_pend_.front().f, nullptr);
            vkFreeCommandBuffers(ctx_.dev, ctx_.pool, 1, &pf_pend_.front().cb);
            pf_pend_.pop_front();
        }
    }
    void fullbar(VkCommandBuffer cb) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    void ops(VkCommandBuffer cb, uint32_t op, uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint32_t n, float eps, uint32_t aux,
             uint32_t gx, uint32_t gy = 1) {
        PcOps pc{a, b, c, d, op, n, eps, aux};
        vk::Ctx::dispatch(cb, pOps_, &pc, gx, gy); vk::Ctx::barrier(cb);
    }
    void rms(VkCommandBuffer cb, uint64_t x, uint64_t w, uint64_t y, uint32_t n) { ops(cb, 1, x, w, y, 0, n, EPS, 0, 1); }
    void xmv_disp(VkCommandBuffer cb, const Lin& w, uint64_t xt, uint64_t yt) {   // the EXL3 matvec of lin (no barrier)
        if (w.ks > 1) {   // K slices write partials [ks][n]; ds_lin_out sums them in order
            PcMv6 pm{w.tab, xt, yt, w.k / 16 / w.ks, w.n / 16, 0, 0, w.k / w.ks, 0, w.n, 0};
            const bool n4 = o_.nt4 && w.n % (16 * o_.nt_tiles) == 0 && pXmvKsN_[w.K].pipe;
            vk::Ctx::dispatch(cb, n4 ? pXmvKsN_[w.K] : pXmvKs_[w.K], &pm, w.n / (n4 ? 16 * o_.nt_tiles : 32), 1, w.ks);
        } else {
            PcMv6 pm{w.tab, xt, yt, w.k / 16, w.n / 16, 0, 0, 0, 0, 0, 0};
            const bool n4 = o_.nt4 && w.n % (16 * o_.nt_tiles) == 0 && pXmvKN_[w.K].pipe;
            vk::Ctx::dispatch(cb, n4 ? pXmvKN_[w.K] : pXmvK_[w.K], &pm, w.n / (n4 ? 16 * o_.nt_tiles : 32), 1, 1);
        }
    }
    // y = bf16(W x) (EXL3). `mid` (optional): independent dispatches recorded beside the matvec (2026-11-18: KDA's small
    // fp16 projections hide under the qkv matvec instead of running alone at 8-16 workgroups).
    template <class Mid = std::nullptr_t>
    void lin(VkCommandBuffer cb, const Lin& w, uint64_t x, uint64_t y, bool rnd = true, Mid mid = nullptr) {
        PcLin pi{x, w.suh, xt_, 0, 1};
        vk::Ctx::dispatch(cb, pLinIn_, &pi, w.k / 128); vk::Ctx::barrier(cb);
        xmv_disp(cb, w, xt_, yt_);
        if constexpr (!std::is_same_v<Mid, std::nullptr_t>) mid();
        vk::Ctx::barrier(cb);
        PcLin po{yt_, w.svh, y, rnd ? 1u : 0u, w.ks};
        vk::Ctx::dispatch(cb, pLinOut_, &po, w.n / 128); vk::Ctx::barrier(cb);
    }
    // 2026-11-18: two independent EXL3 linears recorded phase by phase (both Hadamard-ins | both matvecs | both outs):
    // 3 barriers instead of 6 and the two small matvecs share the GPU. Same kernels, same inputs = bit-identical.
    // `pre` (optional) records more independent dispatches into the first phase (no barrier of their own).
    template <class Pre = std::nullptr_t>
    void lin2(VkCommandBuffer cb, const Lin& a, uint64_t xa, uint64_t ya, const Lin& b, uint64_t xb, uint64_t yb, Pre pre = nullptr) {
        if (o_.no_lin2) {
            if constexpr (!std::is_same_v<Pre, std::nullptr_t>) { pre(); vk::Ctx::barrier(cb); }
            lin(cb, a, xa, ya); lin(cb, b, xb, yb); return;
        }
        const Lin* w[2] = {&a, &b};
        const uint64_t xs[2] = {xa, xb}, ys[2] = {ya, yb}, xt[2] = {xt_, xt2_}, yt[2] = {yt_, yt2_};
        if constexpr (!std::is_same_v<Pre, std::nullptr_t>) pre();
        for (int i = 0; i < 2; ++i) { PcLin pi{xs[i], w[i]->suh, xt[i], 0, 1}; vk::Ctx::dispatch(cb, pLinIn_, &pi, w[i]->k / 128); }
        vk::Ctx::barrier(cb);
        for (int i = 0; i < 2; ++i) xmv_disp(cb, *w[i], xt[i], yt[i]);
        vk::Ctx::barrier(cb);
        for (int i = 0; i < 2; ++i) { PcLin po{yt[i], w[i]->svh, ys[i], 1u, w[i]->ks}; vk::Ctx::dispatch(cb, pLinOut_, &po, w[i]->n / 128); }
        vk::Ctx::barrier(cb);
    }
    // fp16 [N][K] matvec (ds_mv FMT 2); outm 1 = bf16-rounded out
    void mv16(VkCommandBuffer cb, uint64_t w, uint64_t x, uint64_t y, uint32_t K_, uint32_t N_, uint32_t outm, bool bar = true) {
        PcMv pc{w, 0, x, y, K_, 2, outm, 0};
        vk::Ctx::dispatch(cb, pMv_, &pc, N_ / 8); if (bar) vk::Ctx::barrier(cb);
    }
    // mHC unit + collapse + norm: pass 0 (24 WGs), then glm_hcx (pass 1 + collapse + norm in one workgroup)
    void hcn(VkCommandBuffer cb, uint64_t h, uint64_t fn, uint64_t base, uint64_t scale, uint64_t mix, uint64_t normw, uint64_t xa, uint64_t xn) {
        PcHc p0{h, fn, mixes_, base, scale, mix, 0, EPS, HC_EPS, 20};
        vk::Ctx::dispatch(cb, pHc_, &p0, 24); vk::Ctx::barrier(cb);
        PcHcx px{mixes_, base, scale, mix, h, normw, xa, xn, HID, EPS, HC_EPS, 20};
        vk::Ctx::dispatch(cb, pHcx_, &px, 1); vk::Ctx::barrier(cb);
    }
    void kda(VkCommandBuffer cb, uint32_t l) {
        const LW& w = W_[l];
        const uint32_t k = kda_i(l);
        const uint64_t cs = cstate_ + uint64_t(k) * CONV * 3 * 4;
        PcConv pc{qkv_, w.conv_w, cs, convo_, cs, CONV};
        if (!o_.no_lin2) {   // 2026-11-18: f_a, g_a, b_proj (x only) run beside the qkv matvec; conv + f_b + g_b under one barrier
            lin(cb, w.qkv, xn_, qkv_, true, [&] {
                mv16(cb, w.fa, xn_, fa_, HID, KD, 1, false);
                mv16(cb, w.ga, xn_, ga_, HID, KD, 1, false);
                mv16(cb, w.bp, xn_, proj_ + uint64_t(2 * QKV) * 4, HID, KH_, 1, false);
            });
            vk::Ctx::dispatch(cb, pConv_, &pc, CONV / 256);
            mv16(cb, w.fb, fa_, proj_, KD, QKV, 1, false);
            mv16(cb, w.gb, ga_, proj_ + uint64_t(QKV) * 4, KD, QKV, 1);
        } else {
        lin(cb, w.qkv, xn_, qkv_);
        // conv, f_a, g_a, b_proj are independent: one barrier for the four, then f_b + g_b under one
        vk::Ctx::dispatch(cb, pConv_, &pc, CONV / 256);
        mv16(cb, w.fa, xn_, fa_, HID, KD, 1, false);
        mv16(cb, w.ga, xn_, ga_, HID, KD, 1, false);
        mv16(cb, w.bp, xn_, proj_ + uint64_t(2 * QKV) * 4, HID, KH_, 1);   // proj[16384..] = b_proj(x)
        mv16(cb, w.fb, fa_, proj_, KD, QKV, 1, false);                      // proj[0..8191]   = f_b(f_a(x))
        mv16(cb, w.gb, ga_, proj_ + uint64_t(QKV) * 4, KD, QKV, 1);         // proj[8192..]    = g_b(g_a(x))
        }
        const uint64_t ss = kstate_ + uint64_t(k) * KH_ * KD * KD * 4;
        PcKda pk{convo_, proj_, ss, w.alog, w.dtb, w.onorm, kout_, ss, EPS};
        vk::Ctx::dispatch(cb, pKda_, &pk, KH_); vk::Ctx::barrier(cb);
        lin(cb, w.o, kout_, ao_);
    }
    // DSA with the position read from par_ (latent row) / ntab_ (rows attended): the command buffer is recorded once
    void dsa(VkCommandBuffer cb, uint32_t l, uint32_t ci) {
        const LW& w = W_[l];
        lin2(cb, w.qa, xn_, qa_, w.kva, xn_, kv_);   // 2026-11-18: both from xn_ (was qa, rms, qb, then kva)
        rms(cb, qa_, w.qa_norm, qr_, QR);
        lin(cb, w.qb, qr_, q_);
        const uint64_t lc = lat_[ci];
        rms(cb, kv_, w.kva_norm, kvn_, KVR);
        PcRowpack rp{kvn_, lc, par_, KVR, KVR, wring_[ci], 3u, 0};   // this position's latent row (+ C5 window ring)
        vk::Ctx::dispatch(cb, pRowpack_, &rp, KVR / 512); vk::Ctx::barrier(cb);
        PcMv pq{w.wkbT, 0, q_, qlat_, QK, 2, 1, KVR, QK, KVR};   // absorbed query, all 64 heads in one dispatch
        vk::Ctx::dispatch(cb, pMv_, &pq, KVR / 8, NH);
        if (idx_on_) indexer(cb, w, ci, xn_, qr_, par_, 1); else vk::Ctx::barrier(cb);
        DsPcAttn pa{qlat_, wring_[ci], lc, idx_on_ ? sel_ : idx_, 0, ob_, 0, 1.0f / std::sqrt(float(QK)), par_, idx_on_ ? selcnt_ : ntab_, 0, 0};
        if (pAttnDq_.pipe && dqpart_) {   // 2026-11-18: rows read once per 32 heads, kDqS row splits, then the combine
            pa.sink = dqpart_; pa.pad = kDqS;
            vk::Ctx::dispatch(cb, pAttnDq_, &pa, o_.attn_dq4 ? 2 : 8, kDqS); vk::Ctx::barrier(cb);   // dq2: 8 heads per WG
            vk::Ctx::dispatch(cb, pAttnDqc_, &pa, NH); vk::Ctx::barrier(cb);
        } else { vk::Ctx::dispatch(cb, pAttn_, &pa, NH); vk::Ctx::barrier(cb); }
        PcMv pv{w.wvb, 0, ob_, vout_, KVR, 2, 1, VD, KVR, VD};   // v[h] = W_v[h] o_lat[h], all heads in one dispatch
        vk::Ctx::dispatch(cb, pMv_, &pv, VD / 8, NH); vk::Ctx::barrier(cb);
        lin(cb, w.o, vout_, ao_);
    }
    // DSA indexer for T tokens at positions [pos, pos + T) (pos = address of a host-written word): rows + pools of the
    // batch, then each query's scores over its complete pools and its selection list (decode T = 1: sel_ / selcnt_;
    // prefill: query groups of IDX_QG through the score scratch, lists into bsel_ / bselcnt_)
    void indexer(VkCommandBuffer cb, const LW& w, uint32_t ci, uint64_t x, uint64_t qres, uint64_t pos, uint32_t T, uint32_t xs = HID, uint32_t qs = QR) {
        const bool dec = T == 1;
        const uint64_t src = dec ? isrc_ : bisrc_, iq = dec ? iq_ : biq_, iw = dec ? iw_ : biw_;
        if (dec) {
            if (!o_.no_lin2) lin(cb, w.iwq, qres, iq, true, [&] {   // 2026-11-18: the three x-only projections beside iwq's matvec
                mv16(cb, w.iwk, x, src, HID, 128, 1, false);
                mv16(cb, w.igate, x, src + 128 * 4, HID, 128, 1, false);
                mv16(cb, w.iwp, x, iw, HID, 32, 1, false);
            });
            else {
            lin(cb, w.iwq, qres, iq);
            mv16(cb, w.iwk, x, src, HID, 128, 1, false);
            mv16(cb, w.igate, x, src + 128 * 4, HID, 128, 1, false);
            mv16(cb, w.iwp, x, iw, HID, 32, 1);
            }
        } else {
            blin(cb, w.iwq, qres, qs, iq, 32 * 128, T);
            mvb16(cb, w.iwk, x, xs, src, 256, HID, 128, 1, T);
            mvb16(cb, w.igate, x, xs, src + 128 * 4, 256, HID, 128, 1, T);
            mvb16(cb, w.iwp, x, xs, iw, 32, HID, 32, 1, T);
        }
        PcIdx pp{src, w.ikn_w, w.ikn_b, irow_[ci], pos, 256, 0, 0, T};
        vk::Ctx::dispatch(cb, pIdx_[0], &pp, T); vk::Ctx::barrier(cb);
        PcIdx pl{irow_[ci], w.iape, ipk_[ci], 0, pos, 0, 0, 0, T};
        vk::Ctx::dispatch(cb, pIdx_[1], &pl, T / 4 + 1); vk::Ctx::barrier(cb);
        const uint32_t pmax = o_.max_ctx / 4, sgrid = (pmax + 255) / 256;
        for (uint32_t g = 0; g * IDX_QG < T; ++g) {
            const uint32_t n = std::min(IDX_QG, T - g * IDX_QG);
            const uint64_t gpos = dec ? pos : bposg_ + uint64_t(g) * 4;
            PcIdx sc{iq + uint64_t(g) * IDX_QG * 32 * 128 * 4, iw + uint64_t(g) * IDX_QG * 32 * 4, ipk_[ci], iscr_, gpos, 32 * 128, 32, pmax, n};
            if (!dec && !vb_ && pIdxS2_.pipe) {   // 2026-11-18: grid from the group's known positions (64 pools x 2 queries per WG)
                const uint32_t pq_ = (bposg_host_[g] + n) / 4;
                if (pq_ > 512) vk::Ctx::dispatch(cb, pIdxS2_, &sc, (pq_ + 63) / 64, (n + 1) / 2);
                vk::Ctx::barrier(cb);
            } else if (dec && !vb_ && pIdxS2_.pipe && !o_.idx_dec_score1) {   // 2026-11-18 decode: 64 pools per WG (was 256: 8 WGs at 7.5k)
                vk::Ctx::dispatch(cb, pIdxS2_, &sc, (pmax + 63) / 64, 1); vk::Ctx::barrier(cb);   // recorded once: max-ctx grid, empty WGs exit
            } else {
                vk::Ctx::dispatch(cb, pIdx_[2], &sc, sgrid); vk::Ctx::barrier(cb);   // tiled: the group's queries in one pass over the keys
            }
            const uint64_t lst = dec ? sel_ : bsel_ + uint64_t(g) * IDX_QG * idx_list_ * 4, cnt = dec ? selcnt_ : bselcnt_ + uint64_t(g) * IDX_QG * 4;
            PcIdx se{iscr_, lst, cnt, 0, gpos, pmax, idx_list_, o_.idx_dense ? 1u : 0u, n};
            vk::Ctx::dispatch(cb, pIdx_[3], &se, n); vk::Ctx::barrier(cb);
        }
    }
    // experts of layer l bound in `table` (0 = skip): input Hadamard, gate/up, act, down -> ex_yd_ rows (per-k independent)
    void EX_ALL(VkCommandBuffer cb, uint32_t l, uint64_t table) { EX_GU(cb, l, table); EX_D(cb, l, table); }
    // staged reads: input Hadamard + gate/up + act (stage-1 bytes: down header, gate, up) | down (the down trellis)
    void EX_GU(VkCommandBuffer cb, uint32_t l, uint64_t table) {
        const int kv = ex_k2_[l] == 6 ? 1 : 0;
        const uint32_t TB = 524288u * ex_k2_[l], HDR = 12292u, D_TR = HDR, G_TR = HDR + TB + HDR, U_TR = G_TR + TB + HDR;
        PcHad ph{xfn_, table, ex_xt_};
        vk::Ctx::dispatch(cb, pHad_[kv], &ph, HID / 128, 2, K); vk::Ctx::barrier(cb);
        PcMv6 pgu{table, ex_xt_, ex_pre_, HID / 16, FFN / 16, G_TR, U_TR, 2 * HID, HID, 2 * FFN, FFN};
        if (o_.nt4) vk::Ctx::dispatch(cb, pXeN_[kv], &pgu, FFN / (16 * o_.nt_tiles), 2, K); else vk::Ctx::dispatch(cb, ex_fmt_[l] ? pXeP_ : pXe_[kv], &pgu, FFN / 32, 2, K);
        vk::Ctx::barrier(cb);
        PcAct pa{ex_pre_, table, ex_hd_, aWt_ + uint64_t(l) * TAB * 4};
        vk::Ctx::dispatch(cb, pAct_[kv], &pa, FFN / 128, K); vk::Ctx::barrier(cb);
    }
    void EX_D(VkCommandBuffer cb, uint32_t l, uint64_t table) {
        const int kv = ex_k2_[l] == 6 ? 1 : 0;
        const uint32_t HDR = 12292u, D_TR = HDR;
        PcMv6 pdn{table, ex_hd_, ex_yd_, FFN / 16, HID / 16, D_TR, D_TR, FFN, 0, HID, 0};
        if (o_.nt4) vk::Ctx::dispatch(cb, pXeN_[kv], &pdn, HID / (16 * o_.nt_tiles), 1, K); else vk::Ctx::dispatch(cb, ex_fmt_[l] ? pXeP_ : pXe_[kv], &pdn, HID / 32, 1, K);
        vk::Ctx::barrier(cb);
    }
    // PRE(l): mHC + attention (KDA | DSA) + mHC (ffn input); dense layers run their MLP here; MoE layers write the router
    // top-k + the predictor's top-k into the mailboxes, then the shared expert runs while the host binds
    void PRE(VkCommandBuffer cb, uint32_t l) {
        const LW& w = W_[l];
        hcn(cb, h_, w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale, mixA_, w.in_norm, xa_, xn_);
        pmark(cb, 0);
        if (is_dsa(l)) dsa(cb, l, dsa_i(l)); else kda(cb, l);
        pmark(cb, is_dsa(l) ? 2 : 1);
        ops(cb, 3, h_, ao_, mixA_, h2_, HID, 0, 0, HID / 128, HC);
        hcn(cb, h2_, w.hc_ffn_fn, w.hc_ffn_base, w.hc_ffn_scale, mixF_, w.post_norm, xf_, xfn_);
        pmark(cb, 3);
        if (o_.dump_moe && l >= MOE0) {   // S15: predictor training data (MoE input after post_norm)
            uint64_t so = 0, doff = 0;
            VkBuffer sb = d_.buf_of(xfn_, so), db = d_.buf_of(aMoe_ + uint64_t(l) * HID * 4, doff);
            VkBufferCopy rg{so, doff, HID * 4};
            xbar(cb);
            vkCmdCopyBuffer(cb, sb, db, 1, &rg);
            xbar(cb);
        }
        const uint64_t c = ctl_.addr;
        auto predict_into = [&](uint32_t from) {   // depth-1 (fused below when l is a MoE layer) and deeper predictions
            for (uint32_t dd = (from >= MOE0 ? 2u : 1u); dd <= o_.predict && from + dd < L; ++dd) {
                const uint32_t tl = from + dd;
                const uint64_t pw = pred_w_[dd][from] ? pred_w_[dd][from] : W_[tl].gate_w;
                const uint64_t pl = dd == 1 ? c + kCtlPlog + uint64_t(tl) * kLogRow : rlog2_;
                mv16(cb, pw, xfn_, pl, HID, E, 0);
                PcTopkG t{pl, c + kCtlPmail + (uint64_t(dd) * L + tl) * 256, E, K, tl + 1, 0, W_[tl].ebias};
                vk::Ctx::dispatch(cb, pTk_, &t, 1);
                vk::Ctx::barrier(cb);
            }
        };
        if (l < MOE0) {
            lin2(cb, w.mg, xfn_, dg_, w.mu, xfn_, du_);
            ops(cb, 5, dg_, du_, dh_, 0, DFFN, 0, 0, DFFN / 128);
            if (l + 1 == MOE0) predict_into(l);   // layer MOE0's experts start streaming under the dense MLP
            lin(cb, w.md, dh_, ffo_);
            ops(cb, 3, h2_, ffo_, mixF_, h_, HID, 0, 0, HID / 128, HC);
            return;
        }
        // router (fp32 logits) + depth-1 predictor (trained matrix or the next router) on the same input, both top-k in one dispatch
        const bool two = o_.predict >= 1 && l + 1 < L;
        const uint64_t lgA = c + kCtlLog + uint64_t(l) * kLogRow;   // the host reads all 288 (GLM's flat routing needs them)
        mv16(cb, w.gate_w, xfn_, lgA, HID, E, 0, !two);
        if (two) {
            const uint64_t pw = pred_w_[1][l] ? pred_w_[1][l] : W_[l + 1].gate_w;
            mv16(cb, pw, xfn_, c + kCtlPlog + uint64_t(l + 1) * kLogRow, HID, E, 0);   // the host ranks all 288 (prefetch)
            PcTopk2G t{lgA, c + kCtlMail + uint64_t(l) * 256, E, kr(l), l + 1, 1, c + kCtlPlog + uint64_t(l + 1) * kLogRow, c + kCtlPmail + (uint64_t(1) * L + l + 1) * 256, l + 2, 0,
                       w.ebias, W_[l + 1].ebias};
            vk::Ctx::dispatch(cb, pTk2_, &t, 2);
        } else {
            PcTopkG t{lgA, c + kCtlMail + uint64_t(l) * 256, E, kr(l), l + 1, 1, w.ebias};
            vk::Ctx::dispatch(cb, pTk_, &t, 1);
        }
        vk::Ctx::barrier(cb);
        predict_into(l);
        lin2(cb, w.sg, xfn_, shg_, w.su, xfn_, shu_);   // shared expert while the host binds
        ops(cb, 5, shg_, shu_, shh_, 0, FFN, 0, 0, FFN / 128);
        lin(cb, w.sd, shh_, shy_);
    }
    // after gate B: the streamed experts, then combine (all K: weighted, bf16) + shared + mHC post
    void POSTMOE(VkCommandBuffer cb, uint32_t l, bool gu_done = false) {
        const int kv = ex_k2_[l] == 6 ? 1 : 0;
        if (gu_done) EX_D(cb, l, aSlB_ + uint64_t(l) * TAB * 8);   // staged: gate/up/act ran after gate B1
        else EX_ALL(cb, l, aSlB_ + uint64_t(l) * TAB * 8);
        PcCmb pc{ex_yd_, aSl_ + uint64_t(l) * TAB * 8, aWt_ + uint64_t(l) * TAB * 4, ysum_, K, 0};
        vk::Ctx::dispatch(cb, pCmb_[kv], &pc, HID / 128); vk::Ctx::barrier(cb);
        ops(cb, 8, ysum_, shy_, ffo_, 0, HID, 0, 0, HID / 128);   // routed + shared (bf16)
        ops(cb, 3, h2_, ffo_, mixF_, h_, HID, 0, 0, HID / 128, HC);
    }
    void HEAD(VkCommandBuffer cb) {
        ops(cb, 2, h_, meanw_, hm_, 0, HID, 0, 0, HID / 128);   // hm_ = mean of the 4 streams (the MTP input)
        rms(cb, hm_, w_norm_, xn_, HID);
        lin(cb, head_, xn_, lg_.addr, false);
        PcArgmax am{lg_.addr, arg_.addr, VOCAB, 0};
        vk::Ctx::dispatch(cb, pAm_, &am, 1);
        vk::Ctx::barrier(cb);
    }

    // ---------------------------------------------------------------- S17 one command buffer per token
    static constexpr uint64_t kCtlErr = 0, kCtlMail = 4096, kCtlPmail = kCtlMail + uint64_t(L + 1) * 256,
                              kCtlStage = kCtlPmail + uint64_t(4) * L * 256, kStageRow = 512,
                              kCtlLog = kCtlStage + uint64_t(L + 1) * kStageRow, kLogRow = 1280,   // 288 f32 logits per layer
                              kCtlPlog = kCtlLog + uint64_t(L + 1) * kLogRow,   // depth-1 predictor logits per TARGET layer
                              kCtlBytes = kCtlPlog + uint64_t(L + 1) * kLogRow;
    // stage row of layer s: slA u64[16] @0 | sl u64[16] @128 | slB u64[16] @256 | wt f32[16] @384 | flagA @448 | flagB @452
    uint64_t stage(uint32_t s) const { return kCtlStage + uint64_t(s) * kStageRow; }
    volatile uint32_t* ctlw(uint64_t off) { return reinterpret_cast<volatile uint32_t*>(ctlp_ + off); }
    void GATE(VkCommandBuffer cb, uint64_t flag_off, uint64_t s0, uint64_t d0, uint32_t n0, uint64_t s1 = 0, uint64_t d1 = 0, uint32_t n1 = 0,
              uint64_t s2 = 0, uint64_t d2 = 0, uint32_t n2 = 0) {
        gate_kind_.push_back((flag_off - kCtlStage) % kStageRow == 448 ? 0 : 1);
        if (tsq1_) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsq1_, tsq1_n_++);
        const uint64_t c = ctl_.addr;
        PcGate g{c + flag_off, c + kCtlErr, s0 ? c + s0 : 0, d0, s1 ? c + s1 : 0, d1, s2 ? c + s2 : 0, d2, n0, n1, n2, 1, 0, 0, 0, 0};
        vk::Ctx::dispatch(cb, pGate_, &g, 1);
        vk::Ctx::barrier(cb);
        if (tsq1_) vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsq1_, tsq1_n_++);
    }
    void record_onecb() {
        ctl_ = ctx_.create_uncached(kCtlBytes);
        ctlp_ = static_cast<uint8_t*>(ctl_.map);
        std::memset(ctlp_, 0, kCtlBytes);
        const uint32_t ngate = (o_.staged ? 3 : 2) * (L - MOE0), nts = 2 + 2 * ngate;
        if (o_.prof || o_.prof2) tsq1_ = ctx_.timestamps(nts);
        const uint64_t nd0 = vk::Ctx::n_dispatch, nb0 = vk::Ctx::n_barrier;
        VkCommandBuffer cb = ctx_.cmd();
        vk::Ctx::begin(cb, false);
        if (tsq1_) {
            vkCmdResetQueryPool(cb, tsq1_, 0, nts);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, tsq1_, 0);
            tsq1_n_ = 1;
        }
        if (o_.prof2) {
            tsq3_cap_ = 4096;
            tsq3_ = ctx_.timestamps(tsq3_cap_);
            vkCmdResetQueryPool(cb, tsq3_, 0, tsq3_cap_);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, tsq3_, 0);
            tsq3_n_ = 1;
            k_name_.assign(1, "");
            vk::Ctx::on_dispatch = &FlashEngine::prof2_hook;
            vk::Ctx::on_dispatch_ctx = this;
        }
        if (o_.prof) {
            tsq2_cap_ = 8 + 10 * (L + 1);
            tsq2_ = ctx_.timestamps(tsq2_cap_);
            vkCmdResetQueryPool(cb, tsq2_, 0, tsq2_cap_);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, tsq2_, 0);
            tsq2_n_ = 1;
            prof_sec_.assign(1, 255);
        }
        gate_kind_.clear();
        for (uint32_t s = 0; s <= L; ++s) {
            if (s > MOE0) {  // layer s-1: wait for its full binding (all experts ready), then the rest of its MoE
                const uint64_t r = stage(s - 1);
                if (o_.staged) {   // B1: tables + the stage-1 bytes of the streamed experts -> gate/up/act; B2: all bytes -> down
                    GATE(cb, r + 456, r + 128, aSl_ + uint64_t(s - 1) * TAB * 8, 2 * K, r + 256, aSlB_ + uint64_t(s - 1) * TAB * 8, 2 * K);
                    pmark(cb, 8);
                    EX_GU(cb, s - 1, aSlB_ + uint64_t(s - 1) * TAB * 8);
                    pmark(cb, 9);
                    GATE(cb, r + 452, 0, 0, 0);
                    pmark(cb, 8);
                    POSTMOE(cb, s - 1, true);
                    pmark(cb, 9);
                } else {
                    GATE(cb, r + 452, r + 128, aSl_ + uint64_t(s - 1) * TAB * 8, 2 * K, r + 256, aSlB_ + uint64_t(s - 1) * TAB * 8, 2 * K);
                    pmark(cb, 8);
                    POSTMOE(cb, s - 1);
                    pmark(cb, 9);
                }
            }
            if (s == L) { HEAD(cb); pmark(cb, 10); break; }
            PRE(cb, s);
            pmark(cb, s < MOE0 ? 4 : 5);
            if (s < MOE0) continue;
            vk::Ctx::barrier(cb);
            const uint64_t r = stage(s);
            // gate A: resident table + the routing weights (the resident experts' down rows are weighted in the combine)
            GATE(cb, r + 448, r, aSlA_ + uint64_t(s) * TAB * 8, 2 * K, r + 384, aWt_ + uint64_t(s) * TAB * 4, K);
            pmark(cb, 6);
            EX_ALL(cb, s, aSlA_ + uint64_t(s) * TAB * 8);   // HITS: resident experts while the misses stream
            pmark(cb, 7);
        }
        if (tsq1_) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsq1_, tsq1_n_++);
            if (tsq1_n_ != nts) throw std::runtime_error("onecb timestamp count");
        }
        vk::Ctx::on_dispatch = nullptr;
        if (tsq3_) for (size_t i = 1; i < k_name_.size(); ++i) ++kt_[k_name_[i]].second;
        vk::Ctx::end(cb);
        tok_cb_ = cb;
        std::fprintf(stderr, "one command buffer per token: control block %llu KiB (GPU-uncached), %u gates/token, %llu dispatches + %llu barriers\n",
                     (unsigned long long)(kCtlBytes >> 10), ngate, (unsigned long long)(vk::Ctx::n_dispatch - nd0),
                     (unsigned long long)(vk::Ctx::n_barrier - nb0));
    }
    void record() {
        fence_ = ctx_.fence();
        build_lbias();
        if (!snaps_.empty() || o_.persist) {   // snapshot / persistence staging (S14 / S25)
            stage_ = ctx_.create(kSeg, true, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            uint64_t so = 0;
            VkBuffer sb = d_.buf_of(rstate_, so);
            for (uint64_t off = 0; off < rstate_bytes_; off += kSeg) {
                const uint64_t len = std::min<uint64_t>(kSeg, rstate_bytes_ - off);
                for (int dir = 0; dir < 2; ++dir) {
                    VkCommandBuffer cb = ctx_.cmd();
                    vk::Ctx::begin(cb, false);
                    VkBufferCopy rg = dir == 0 ? VkBufferCopy{so + off, 0, len} : VkBufferCopy{0, so + off, len};
                    vkCmdCopyBuffer(cb, dir == 0 ? sb : stage_.buf, dir == 0 ? stage_.buf : sb, 1, &rg);
                    vk::Ctx::barrier(cb);
                    vk::Ctx::end(cb);
                    (dir == 0 ? seg_save_ : seg_restore_).push_back(cb);
                }
            }
        }
        record_onecb();
        if (o_.prof) {   // the floor cost of one dependent tiny dispatch + barrier on this GPU (1 workgroup each, 1000 in a row)
            for (int rep = 0; rep < 2; ++rep) {
                VkCommandBuffer mb = begin();
                for (int i = 0; i < 1000; ++i) flat(mb, 8, xa_, xa_, xa_, 128);
                const auto t0 = Clock::now();
                submit(mb);
                if (rep) std::fprintf(stderr, "[glm] dispatch floor: %.2f us per dependent 1-WG dispatch + barrier\n",
                                      1e6 * secs(t0, Clock::now()) / 1000.0);
            }
        }
        cb_reset_ = ctx_.cmd();
        vk::Ctx::begin(cb_reset_, false);
        {
            uint64_t off = 0;
            VkBuffer b = d_.buf_of(rstate_, off);
            vkCmdFillBuffer(cb_reset_, b, off, rstate_bytes_, 0);
            vk::Ctx::barrier(cb_reset_);
        }
        vk::Ctx::end(cb_reset_);
    }

    // ---------------------------------------------------------------- layer-major prefill (runtime-glm batch kernels)
    void opsb(VkCommandBuffer cb, uint32_t op, uint64_t a, uint32_t sa, uint64_t b, uint32_t sb, uint64_t c, uint32_t sc, uint64_t d,
              uint32_t sd, uint32_t n, float eps, uint32_t aux, uint32_t gx, uint32_t gy, uint32_t gz) {
        PcOps pc{a, b, c, d, op, n, eps, aux, sa, sb, sc, sd};
        vk::Ctx::dispatch(cb, pOps_, &pc, gx, gy, gz); vk::Ctx::barrier(cb);
    }
    void flat(VkCommandBuffer cb, uint32_t op, uint64_t a, uint64_t b, uint64_t c, uint32_t n) {
        PcOps pc{a, b, c, 0, op, n, 0, 0};
        vk::Ctx::dispatch(cb, pOps_, &pc, (n + 127) / 128); vk::Ctx::barrier(cb);
    }
    bool xw8() const { return o_.pk16 && o_.xl128; }
    const char* xsuf() const { return xw8() ? "_w8" : (o_.pk16 && o_.xlt84) ? "_t84" : ""; }
    uint32_t xpt() const { return xw8() ? 128u : 64u; }   // pairs per exl3_xmvl entry
    void mvb16(VkCommandBuffer cb, uint64_t w, uint64_t x, uint32_t xs, uint64_t y, uint32_t ys, uint32_t K_, uint32_t N_, uint32_t outm, uint32_t T) {
        if (T >= 16 && pHg_.pipe && !vb_ && K_ % 32 == 0) {   // 2026-11-18: tiled GEMM (weights read once per 64 tokens)
            PcHg h{w, x, y, K_, N_, T, outm, 0, 0, 0, xs, ys, 0};
            vk::Ctx::dispatch(cb, pHg_, &h, (N_ + 63) / 64, (T + 63) / 64, 1); vk::Ctx::barrier(cb);
            return;
        }
        PcMv pc{w, 0, x, y, K_, 2, outm, 0, xs, ys};
        vk::Ctx::dispatch(cb, pMv_, &pc, N_ / 8, T); vk::Ctx::barrier(cb);
    }
    uint64_t trellis_of(const Lin& w) const { return tab_host_[(w.tab - tab_) / 8]; }
    // batched EXL3 linear: T rows of x (stride xs floats) -> T rows of y (stride ys floats); weights read once per 64 rows
    void blin(VkCommandBuffer cb, const Lin& w, uint64_t x, uint32_t xs, uint64_t y, uint32_t ys, uint32_t T, bool rnd = true) {
        if (vb_ && T == 2) { blin2(cb, w, x, xs, y, ys, rnd); return; }   // MTP verify: decode-once NB = 2
        PcLin pi{x, w.suh, bxt_, 0, 1, xs, w.k};
        vk::Ctx::dispatch(cb, pLinIn_, &pi, w.k / 128, T); vk::Ctx::barrier(cb);
        const uint32_t xp = xpt(), ne = (T + xp - 1) / xp;
        XEnt* en = reinterpret_cast<XEnt*>(bents_host_ + uint64_t(eoff_) * 16);
        for (uint32_t e = 0; e < ne; ++e) en[e] = {trellis_of(w), std::min(xp, T - e * xp), e * xp};
        PcXl xl{bents_ + uint64_t(eoff_) * 16, bxt_, byt_, bplist_, w.k / 16, w.n / 16, 0, 0, 0, 0, w.k * 4, w.n * 4};
        eoff_ += ne;
        vk::Ctx::dispatch(cb, pXlK_[w.K], &xl, w.n / 128, 1, ne); vk::Ctx::barrier(cb);
        PcLin po{byt_, w.svh, y, rnd ? 1u : 0u, 1, w.n, ys};
        vk::Ctx::dispatch(cb, pLinOut_, &po, w.n / 128, T); vk::Ctx::barrier(cb);
    }
    void hcb(VkCommandBuffer cb, uint64_t h, uint64_t fn, uint64_t base, uint64_t scale, uint64_t outp, uint32_t T) {
        PcHc p0{h, fn, bmixes_, base, scale, outp, 0, EPS, HC_EPS, 20};
        vk::Ctx::dispatch(cb, pHc_, &p0, 24, T); vk::Ctx::barrier(cb);
        PcHc p1 = p0; p1.pass = 1;
        vk::Ctx::dispatch(cb, pHc_, &p1, 1, T); vk::Ctx::barrier(cb);
    }
    void layer_b(uint32_t l, uint32_t T, uint32_t p0) {
        const LW& w = W_[l];
        const uint32_t HS = HC * HID, S = slice_of(T);
        const auto tp0 = Clock::now();
        for (uint32_t a = 0; a < T; a += S) {
            const uint32_t n = std::min(S, T - a);
            bpos_host_[0] = p0 + a;                                   // this slice's first position (latents, indexer, window)
            bpos_host_[1] = p0 + a + n - std::min<uint32_t>(n, 128);  // C5 window ring rows of this slice
            if (idx_on_) for (uint32_t g = 0; g * IDX_QG < n; ++g) bposg_host_[g] = p0 + a + g * IDX_QG;
            const uint64_t hA = bh_ + uint64_t(a) * HS * 4, h2A = bh2_ + uint64_t(a) * HS * 4, xfnA = bxfn_ + uint64_t(a) * HID * 4,
                           mixFA = bmixF_ + uint64_t(a) * 32 * 4, shyA = bshy_ + uint64_t(a) * HID * 4, ntA = bntab_ + uint64_t(a) * 4;
            auto cb = begin();
            if (l == 0 && a == 0) {   // the chunk's embeddings (bf16 staging) -> 4 identical f32 streams per token
                PcEmbed pe{bemb_, bh_, T};
                vk::Ctx::dispatch(cb, pEmb_, &pe, HID / 512, T); vk::Ctx::barrier(cb);
            }
            hcb(cb, hA, w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale, bmixA_, n);
            opsb(cb, 2, hA, HS, bmixA_, 32, bxa_, HID, 0, 0, HID, 0, 0, HID / 128, 1, n);
            opsb(cb, 1, bxa_, HID, w.in_norm, 0, bxn_, HID, 0, 0, HID, EPS, 0, 1, 1, n);
            if (is_dsa(l)) dsa_b(cb, l, n, ntA); else kda_b(cb, l, n);
            opsb(cb, 3, hA, HS, bao_, HID, bmixA_, 32, h2A, HS, HID, 0, 0, HID / 128, HC, n);
            hcb(cb, h2A, w.hc_ffn_fn, w.hc_ffn_base, w.hc_ffn_scale, mixFA, n);
            opsb(cb, 2, h2A, HS, mixFA, 32, bxf_, HID, 0, 0, HID, 0, 0, HID / 128, 1, n);
            opsb(cb, 1, bxf_, HID, w.post_norm, 0, xfnA, HID, 0, 0, HID, EPS, 0, 1, 1, n);
            if (l < MOE0) {   // dense MLP + its combine inside the slice
                blin(cb, w.mg, xfnA, HID, bdg_, DFFN, n);
                blin(cb, w.mu, xfnA, HID, bdu_, DFFN, n);
                flat(cb, 5, bdg_, bdu_, bdh_, n * DFFN);
                blin(cb, w.md, bdh_, DFFN, bffo_, HID, n);
                opsb(cb, 3, h2A, HS, bffo_, HID, mixFA, 32, hA, HS, HID, 0, 0, HID / 128, HC, n);
                submit(cb);
                continue;
            }
            mvb16(cb, w.gate_w, xfnA, HID, brlog_.addr + uint64_t(a) * E * 4, E, HID, E, 0, n);
            blin(cb, w.sg, xfnA, HID, bshg_, FFN, n);
            blin(cb, w.su, xfnA, HID, bshu_, FFN, n);
            flat(cb, 5, bshg_, bshu_, bshh_, n * FFN);
            blin(cb, w.sd, bshh_, FFN, shyA, HID, n);
            if (a + n == T) {   // the routed sums of the whole chunk start at zero
                fullbar(cb);
                uint64_t off = 0;
                VkBuffer b = cek_.b.buf ? cek_.b.buf : d_.buf_of(bysum_, off);
                if (cek_.b.buf) off = bysum_ - cek_.b.addr;
                vkCmdFillBuffer(cb, b, off, uint64_t(T) * HID * 4, 0);
                fullbar(cb);
            }
            submit(cb);
        }
        const auto tp1 = Clock::now();
        stats_.pf_pre += secs(tp0, tp1);
        if (l < MOE0) return;
        moe_b(l, T);   // expert-major over the whole chunk: each expert read once per chunk
        const auto tp2 = Clock::now();
        stats_.pf_moe += secs(tp1, tp2);
        auto cb = begin();
        flat(cb, 8, bysum_, bshy_, bysum_, T * HID);   // routed + shared (bf16), in place
        opsb(cb, 3, bh2_, HS, bysum_, HID, bmixF_, 32, bh_, HS, HID, 0, 0, HID / 128, HC, T);
        submit(cb);
        stats_.pf_post += secs(tp2, Clock::now());
    }
    void kda_b(VkCommandBuffer cb, uint32_t l, uint32_t T) {
        const LW& w = W_[l];
        const uint32_t k = kda_i(l);
        blin(cb, w.qkv, bxn_, HID, bqkv_, CONV, T);
        mvb16(cb, w.fa, bxn_, HID, bfa_, KD, HID, KD, 1, T);
        mvb16(cb, w.fb, bfa_, KD, bproj_, PROJ, KD, QKV, 1, T);
        mvb16(cb, w.ga, bxn_, HID, bga_, KD, HID, KD, 1, T);
        mvb16(cb, w.gb, bga_, KD, bproj_ + uint64_t(QKV) * 4, PROJ, KD, QKV, 1, T);
        mvb16(cb, w.bp, bxn_, HID, bproj_ + uint64_t(2 * QKV) * 4, PROJ, HID, KH_, 1, T);
        const uint64_t cs = cstate_ + uint64_t(k) * CONV * 3 * 4, ss = kstate_ + uint64_t(k) * KH_ * KD * KD * 4;
        // flash engine S21: the conv over the chunk in one dispatch (state per channel in registers), then the recurrence over
        // the chunk in one dispatch (state in registers across the tokens): 2 dispatches instead of 2 T
        PcWConv pc{bqkv_, w.conv_w, cs, bconv_, CONV, CONV * 4, CONV * 4, T};
        vk::Ctx::dispatch(cb, pWcv_, &pc, CONV / 256); vk::Ctx::barrier(cb);
        PcWKda pk{bconv_, bproj_, ss, w.alog, w.dtb, w.onorm, bkout_, EPS, CONV * 4, PROJ * 4, QKV * 4, T, 0};
        vk::Ctx::dispatch(cb, pWkda_, &pk, KH_); vk::Ctx::barrier(cb);
        blin(cb, w.o, bkout_, QKV, bao_, HID, T);
    }
    void dsa_b(VkCommandBuffer cb, uint32_t l, uint32_t T, uint64_t ntab) {
        const LW& w = W_[l];
        blin(cb, w.qa, bxn_, HID, bqa_, QR, T);
        opsb(cb, 1, bqa_, QR, w.qa_norm, 0, bqr_, QR, 0, 0, QR, EPS, 0, 1, 1, T);
        blin(cb, w.qb, bqr_, QR, bq_, NH * QK, T);
        blin(cb, w.kva, bxn_, HID, bkv_, KVR, T);
        const uint64_t lc = lat_[dsa_i(l)];
        opsb(cb, 1, bkv_, KVR, w.kva_norm, 0, bkvn_, KVR, 0, 0, KVR, EPS, 0, 1, 1, T);   // the chunk's latents (bf16-valued)
        PcRowpack rp{bkvn_, lc, bpos_, T * KVR, KVR, 0, 1u, 0};   // cache rows only (the window ring after the attention)
        vk::Ctx::dispatch(cb, pRowpack_, &rp, T * KVR / 512);
        if (T >= 16 && pHg_.pipe && !vb_) {   // 2026-11-18: per-head GEMM over the slice's tokens (W_kb read once per 64 tokens)
            PcHg h{w.wkbT, bq_, bqlat_, QK, KVR, T, 1, KVR, QK, KVR, NH * QK, NH * KVR, 0};
            vk::Ctx::dispatch(cb, pHg_, &h, KVR / 64, (T + 63) / 64, NH); vk::Ctx::barrier(cb);
        } else {   // absorbed query of every head and token in ONE dispatch (was 64): grid (512 / 8, heads, tokens)
            PcMvZ pq{w.wkbT, 0, bq_, bqlat_, QK, 2, 1, KVR, QK, KVR, NH * QK, NH * KVR};
            vk::Ctx::dispatch(cb, pMvZ_, &pq, KVR / 8, NH, T); vk::Ctx::barrier(cb);
        }
        if (idx_on_) indexer(cb, w, dsa_i(l), bxn_, bqr_, bpos_, T);
        DsPcAttn pa{bqlat_, wring_[dsa_i(l)], lc, idx_on_ ? bsel_ : idx_, o_.kvq ? bkvn_ : 0, bob_, 0, 1.0f / std::sqrt(float(QK)), bpos_, idx_on_ ? bselcnt_ : ntab, idx_on_ ? idx_list_ : 0u, 0};
        if (pAttnMq_.pipe) vk::Ctx::dispatch(cb, pAttnMq_, &pa, 2, T);        // 2026-11-18: MQA, each row read once per 32 heads
        else if (pAttnHg_.pipe) vk::Ctx::dispatch(cb, pAttnHg_, &pa, NH / 8, T);   // P5: each row read once per 8 heads
        else vk::Ctx::dispatch(cb, pAttn_, &pa, NH, T);
        vk::Ctx::barrier(cb);
        if (o_.kvq) {   // C5: the chunk's newest <= 128 rows into the window ring (bpos_ word 1 = their first position)
            const uint32_t nr = std::min<uint32_t>(T, 128);
            PcRowpack wr{bkvn_ + uint64_t(T - nr) * KVR * 4, lc, bpos_ + 4, nr * KVR, KVR, wring_[dsa_i(l)], 2u, 0};
            vk::Ctx::dispatch(cb, pRowpack_, &wr, nr); vk::Ctx::barrier(cb);
        }
        if (T >= 16 && pHg_.pipe && !vb_) {
            PcHg h{w.wvb, bob_, bvout_, KVR, VD, T, 1, VD, KVR, VD, NH * KVR, NH * VD, 0};
            vk::Ctx::dispatch(cb, pHg_, &h, VD / 64, (T + 63) / 64, NH); vk::Ctx::barrier(cb);
        } else {   // v = W_v o_lat of every head and token in ONE dispatch (was 64)
            PcMvZ pv{w.wvb, 0, bob_, bvout_, KVR, 2, 1, VD, KVR, VD, NH * KVR, NH * VD};
            vk::Ctx::dispatch(cb, pMvZ_, &pv, VD / 8, NH, T); vk::Ctx::barrier(cb);
        }
        blin(cb, w.o, bvout_, NH * VD, bao_, HID, T);
    }
    uint32_t n_slots_cls(int c) const { return st_->cache().class_end(c) - st_->cache().class_begin(c); }
    // routed experts of one layer over T tokens: tokens route in order through route_select (earlier tokens' picks count as
    // resident), the union is read in pipelined waves that fit the size class, pairs in batches (expert-major xmvl)
    void moe_b(uint32_t l, uint32_t T) {
        const float* rlog = static_cast<const float*>(brlog_.map);
        std::vector<std::vector<std::pair<uint32_t, float>>> per(E);
        std::vector<uint32_t> also;
        also.reserve(uint64_t(T) * K);
        const float bias = o_.route_pf ? lb(l) : 0.f;
        const auto tr0 = Clock::now();
        std::vector<float> addv;   // route_full's cache-aware adds for this layer (see there)
        if (bias > 0 && o_.route_budget <= 0) {
            addv.assign(E, 0.f);
            for (uint32_t e = 0; e < E; ++e) {
                const SlotId f = st_->cache().find(l, uint16_t(e));
                if (f != kNoSlot && (!o_.route_ready || st_->cache().ready(f))) addv[e] = bias;
                else if (st_->tier_has(l, e)) addv[e] = bias * o_.tier_bias;
            }
        }
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t mail[32];
            route_full(l, rlog + uint64_t(t) * E, mail, pf_p0_ + t < o_.route_sink ? 0.f : bias, also.data(), uint32_t(also.size()),
                       addv.empty() ? nullptr : addv.data());
            if (o_.route_check && !addv.empty()) {
                uint32_t m2[32];
                route_full(l, rlog + uint64_t(t) * E, m2, pf_p0_ + t < o_.route_sink ? 0.f : bias, also.data(), uint32_t(also.size()));
                ++stats_.rc_n;
                stats_.rc_bad += std::memcmp(mail, m2, sizeof(uint32_t) * K) != 0 || std::memcmp(mail + 16, m2 + 16, sizeof(uint32_t) * K) != 0;   // words K..15 unset
            }
            const float* mw = reinterpret_cast<const float*>(mail + 16);
            for (uint32_t k = 0; k < K; ++k) {
                if (per[mail[k]].empty()) { also.push_back(mail[k]); if (!addv.empty()) addv[mail[k]] = bias; }
                per[mail[k]].push_back({t, mw[k]});
            }
        }
        stats_.pf_route += secs(tr0, Clock::now());
        std::vector<uint32_t> U;
        for (uint32_t e = 0; e < E; ++e) if (!per[e].empty()) U.push_back(e);
        st_->cache().set_layer(l);
        const int kv = ex_k2_[l] == 6 ? 1 : 0;
        const uint32_t TB = 524288u * ex_k2_[l], HDR = 12292u, D_TR = HDR, G_TR = HDR + TB + HDR, U_TR = G_TR + TB + HDR;
        const uint32_t cs = n_slots_cls(st_->cache().layer_class(l));
        const uint32_t wave = std::max<uint32_t>(16, cs * 45 / 100);   // two pinned waves must fit one size class
        std::vector<SlotId> sl_cur, sl_nxt;
        auto issue = [&](size_t w0, std::vector<SlotId>& sl) {
            const size_t w1 = std::min(U.size(), w0 + wave);
            sl.assign(w1 - w0, kNoSlot);
            for (size_t i = w0; i < w1; ++i) {
                SlotCache::Lookup r = request_wait(l, uint16_t(U[i]));
                st_->cache().pin(r.slot);
                sl[i - w0] = r.slot;
                ++stats_.demand;
            }
            st_->submit();
        };
        auto wait_wave = [&](size_t w0, std::vector<SlotId>& sl) {
            const auto t0 = Clock::now();
            for (size_t k = 0; k < sl.size(); ++k)
                while (!st_->cache().ready(sl[k])) {
                    st_->reap(true);
                    service();
                    if (!st_->cache().ready(sl[k]) && st_->cache().state(sl[k]) == SlotState::Free) {   // failed read
                        st_->cache().unpin(sl[k]);
                        SlotCache::Lookup r = request_wait(l, uint16_t(U[w0 + k]));
                        st_->cache().pin(r.slot);
                        sl[k] = r.slot;
                        st_->submit();
                    }
                }
            stats_.t_io += secs(t0, Clock::now());
        };
        // --pf-async: wave w's batches run on the GPU while the host waits for wave w + 1's reads and builds its tables;
        // wave w stays pinned until its batches retire (drained after wave w + 1 landed, before wave w + 2 is issued:
        // at most two waves pinned, as the synchronous path). Table regions rotate over kPR batches in flight.
        const bool async = o_.pf_async && !pf_on_;
        std::vector<SlotId> sl_prev;
        uint32_t ring = 0;
        if (!U.empty()) issue(0, sl_nxt);
        for (size_t w0 = 0; w0 < U.size(); w0 += wave) {
            const size_t w1 = std::min(U.size(), w0 + wave);
            sl_cur.swap(sl_nxt);
            wait_wave(w0, sl_cur);
            if (async) { pf_drain(0); for (SlotId x : sl_prev) st_->cache().unpin(x); sl_prev.clear(); }
            if (w1 < U.size()) issue(w1, sl_nxt);
            else if (l + 1 < L) pf_lookahead(l + 1);   // S25: the next layer's reads run under this MoE
            auto tt0 = Clock::now();
            std::vector<uint64_t> addr(w1 - w0);
            for (size_t k = 0; k < addr.size(); ++k) addr[k] = slot_addr(sl_cur[k]);
            std::vector<PairE> pv;
            std::vector<XEnt> ev;
            for (size_t i = w0; i < w1; ++i) {
                const auto& lst = per[U[i]];
                for (size_t a = 0; a < lst.size(); a += xpt()) {
                    const uint32_t n = uint32_t(std::min<size_t>(xpt(), lst.size() - a));
                    ev.push_back({addr[i - w0], n, uint32_t(pv.size())});
                    for (uint32_t k = 0; k < n; ++k) pv.push_back({addr[i - w0], lst[a + k].first, lst[a + k].second});
                }
            }
            for (size_t b0 = 0; b0 < ev.size();) {
                size_t b1 = b0; uint32_t np = 0;
                while (b1 < ev.size() && np + ev[b1].n <= PB) np += ev[b1++].n;
                const uint32_t q0 = ev[b0].p0;
                const uint32_t rg = async ? ring++ % kPR : 0;
                if (async) { const auto td = Clock::now(); pf_drain(kPR - 1); stats_.pf_dwait += secs(td, Clock::now()); }   // region rg's previous batch retired
                const uint64_t pairs_g = pairs_ + uint64_t(rg) * PB * 16, pents_g = pents_ + uint64_t(rg) * PB * 16, ptoks_g = ptoks_ + uint64_t(rg) * PB * 48;
                PairE* pt = reinterpret_cast<PairE*>(pairs_host_ + uint64_t(rg) * PB * 16);
                for (uint32_t q = 0; q < np; ++q) pt[q] = pv[q0 + q];
                XEnt* et = reinterpret_cast<XEnt*>(pents_host_ + uint64_t(rg) * PB * 16);
                for (size_t e = b0; e < b1; ++e) et[e - b0] = {ev[e].slot, ev[e].n, ev[e].p0 - q0};
                // combine entries: one per token (token | n | q[8]), no write race. Built in host memory and copied once: the
                // tables live in host-visible VRAM (write-combined), where the z[1]++ read-modify-writes were uncached reads.
                te_.assign(T, -1);
                tkh_.resize(uint64_t(PB) * 12);
                uint32_t* tk = tkh_.data();
                uint32_t nte = 0;
                for (uint32_t q = 0; q < np; ++q) {
                    const uint32_t t = pv[q0 + q].token;
                    if (te_[t] < 0) { te_[t] = int32_t(nte); tk[nte * 12] = t; tk[nte * 12 + 1] = 0; ++nte; }
                    uint32_t* z = tk + te_[t] * 12;
                    z[2 + z[1]++] = q;
                }
                std::memcpy(ptoks_host_ + uint64_t(rg) * PB * 12, tk, uint64_t(nte) * 12 * 4);
                const uint32_t nent = uint32_t(b1 - b0);
                stats_.pf_tab += secs(tt0, Clock::now());
                auto cb = begin();
                PcMoeB m0{bxfn_, pxt_, 0, pairs_g, 0, 0, 0};
                vk::Ctx::dispatch(cb, pMoeB_[kv], &m0, HID / 128, 2, np); vk::Ctx::barrier(cb);
                PcXl gu{pents_g, pxt_, ppre_, bplist_, HID / 16, FFN / 16, G_TR, U_TR, HID, FFN, 2 * HID * 4, 2 * FFN * 4};
                vk::Ctx::dispatch(cb, ex_fmt_[l] ? pXlEP_ : pXlE_[kv], &gu, FFN / 128, 2, nent); vk::Ctx::barrier(cb);
                PcMoeB m1{ppre_, phd_, 0, pairs_g, 0, 1, 0};
                vk::Ctx::dispatch(cb, pMoeB_[kv], &m1, FFN / 128, np); vk::Ctx::barrier(cb);
                PcXl dn{pents_g, phd_, pyd_, bplist_, FFN / 16, HID / 16, D_TR, D_TR, 0, 0, FFN * 4, HID * 4};
                vk::Ctx::dispatch(cb, ex_fmt_[l] ? pXlEP_ : pXlE_[kv], &dn, HID / 128, 1, nent); vk::Ctx::barrier(cb);
                PcMoeB m2{pyd_, bysum_, 0, pairs_g, ptoks_g, 2, 0};
                vk::Ctx::dispatch(cb, pMoeB_[kv], &m2, HID / 128, nte); vk::Ctx::barrier(cb);
                if (async) submit_async(cb); else submit(cb);
                tt0 = Clock::now();
                b0 = b1;
            }
            if (async) sl_prev = sl_cur;
            else for (SlotId x : sl_cur) st_->cache().unpin(x);
        }
        if (async) { pf_drain(0); for (SlotId x : sl_prev) st_->cache().unpin(x); }
        pf_note_layer(l, per);
    }
    // S25: remember layer l's experts of this chunk for the next chunk's lookahead
    void pf_note_layer(uint32_t l, const std::vector<std::vector<std::pair<uint32_t, float>>>& per) {
        if (!o_.pf_ahead) return;
        if (pf_cnt_.empty()) { pf_cnt_.assign(uint64_t(L) * E, 0); pf_seen_.assign(L, 0); pf_mark_.assign(E, 0); }
        if (pf_chunk_ < kPfAheadMin) { pf_release(); return; }
        uint32_t* row = pf_cnt_.data() + uint64_t(l) * E;
        for (uint32_t e = 0; e < E; ++e) {
            row[e] = uint32_t(per[e].size());
            stats_.pfa_used += pf_mark_[e] && row[e];
            stats_.pfa_uniq += row[e] != 0;
            pf_mark_[e] = 0;
        }
        pf_seen_[l] = 1;
        pf_release();
    }

    // ================================================================ 2026-11-18 MTP: draft head (layer 45) + 2-token verify
    // Port of glm_engine's mtp_draft / record_v2_cb / bind2 / step2_onecb onto the flash fork (docs/GLM53-MTP-V2-DESIGN.md,
    // D2 verify exact, D3 snapshot after t0). Draft: the token after `x` (position q + 1) from the main hidden of position q
    // (mh_) and emb(x): plain residual block, its own latent cache row q (lat_[NDSA]), attention over the newest kMtpWin
    // rows, routed experts only. Verify: x (position p) and the draft (p + 1) through the main model in ONE command buffer:
    // trunk linears decode every EXL3 tile once for both tokens (exl3_xmvb NB = 2), KDA per token with the decode kernels
    // (bit-identical to decode) and the KDA / conv state copied after token 0 (the rollback point), DSA = the prefill's
    // batched block at T = 2, per MoE layer one gate: the host routes both tokens (earlier picks count resident), loads the
    // union, prefetches both tokens' next-layer guesses and publishes the xmvb / pair tables.
public:
    bool mtp_on() const { return o_.mtp && v2_ok_ && ex_k2_[L] != 0; }
    bool verify_on() const { return (o_.mtp || o_.verify_on) && v2_ok_; }
    // the draft for position q + 1. fill_tok >= 0: first fill MTP row q - 1 from (mh_prev_, fill_tok) (the accepted draft)
    uint32_t mtp_draft(int64_t x, uint32_t q, int64_t fill_tok = -1) {
        if (q + 1 >= o_.max_ctx) return 0;
        const auto td0 = Clock::now();
        ek_ensure(uint64_t(q) + 2);
        const LW& w = W_[L];
        auto cb = begin();
        auto emb_f32 = [&](int64_t tok, uint32_t slot) {   // bf16 row -> f32 (host-mapped me_)
            embed_bf16(tok, row_.data());
            float* e = me_host_ + uint64_t(slot) * HID;
            for (uint32_t d = 0; d < HID; ++d) e[d] = bf16f(row_[d]);
        };
        auto pre = [&](uint64_t h, uint32_t slot) {   // mx_ = eh_proj(cat(enorm(e), hnorm(h))), xn_ = in_norm(mx_)
            rms(cb, me_ + uint64_t(slot) * HID * 4, mtp_enorm_, mcat_, HID);
            rms(cb, h, mtp_hnorm_, mcat_ + uint64_t(HID) * 4, HID);
            if (mtp_eh16_) { PcMv pc{mtp_eh16_, 0, mcat_, mx_, 2 * HID, 0, 1, 0}; vk::Ctx::dispatch(cb, pMv_, &pc, HID / 8); vk::Ctx::barrier(cb); }
            else lin(cb, mtp_eh_, mcat_, mx_);
            rms(cb, mx_, w.in_norm, xn_, HID);
        };
        if (fill_tok >= 0 && q > 0) {   // row q - 1 = (h_{q-1}, e_q): only its latent (kv_a -> norm -> row)
            emb_f32(fill_tok, 1);
            mpar_host_[1] = q - 1;
            pre(mh_prev_, 1);
            lin(cb, w.kva, xn_, kv_);
            rms(cb, kv_, w.kva_norm, kvn_, KVR);
            PcRowpack rp{kvn_, lat_[NDSA], mpar_ + 4, KVR, KVR, 0, 1u, 0};
            vk::Ctx::dispatch(cb, pRowpack_, &rp, KVR / 512); vk::Ctx::barrier(cb);
        }
        emb_f32(x, 0);
        mpar_host_[0] = q;
        {   // attention list: the newest kMtpWin rows 0 .. q (row q written below, before the attention reads it)
            const uint32_t n = std::min<uint32_t>(q + 1, kMtpWin);
            for (uint32_t i = 0; i < n; ++i) mlist_host_[i] = 0x40000000u | (q + 1 - n + i);
            mcnt_host_[0] = n;
        }
        pre(mh_, 0);
        lin(cb, w.qa, xn_, qa_);
        rms(cb, qa_, w.qa_norm, qr_, QR);
        lin(cb, w.qb, qr_, q_);
        lin(cb, w.kva, xn_, kv_);
        rms(cb, kv_, w.kva_norm, kvn_, KVR);
        {
            PcRowpack rp{kvn_, lat_[NDSA], mpar_, KVR, KVR, 0, 1u, 0};
            vk::Ctx::dispatch(cb, pRowpack_, &rp, KVR / 512); vk::Ctx::barrier(cb);
            PcMv pq{w.wkbT, 0, q_, qlat_, QK, 2, 1, KVR, QK, KVR};
            vk::Ctx::dispatch(cb, pMv_, &pq, KVR / 8, NH); vk::Ctx::barrier(cb);
            DsPcAttn pa{qlat_, 0, lat_[NDSA], mlist_, 0, ob_, 0, 1.0f / std::sqrt(float(QK)), mpar_, mcnt_, 0, 0};
            vk::Ctx::dispatch(cb, pAttn_, &pa, NH); vk::Ctx::barrier(cb);
            PcMv pv{w.wvb, 0, ob_, vout_, KVR, 2, 1, VD, KVR, VD};
            vk::Ctx::dispatch(cb, pMv_, &pv, VD / 8, NH); vk::Ctx::barrier(cb);
            lin(cb, w.o, vout_, ao_);
        }
        ops(cb, 8, mx_, ao_, mx2_, 0, HID, 0, 0, HID / 128);   // residual
        rms(cb, mx2_, w.post_norm, xfn_, HID);
        mv16(cb, w.gate_w, xfn_, mlog_, HID, E, 0);
        submit(cb);
        uint32_t mail[32];
        {
            float lg[E];
            std::memcpy(lg, mlog_host_, sizeof lg);
            route_full(L, lg, mail, lb(L));
        }
        const float* mw = reinterpret_cast<const float*>(mail + 16);
        st_->cache().set_layer(L);
        SlotId sl[K];
        for (int pass = 0; pass < 2; ++pass)   // resident first (pinned), then the misses
            for (uint32_t k = 0; k < K; ++k) {
                const bool present = st_->cache().find(L, uint16_t(mail[k])) != kNoSlot;
                if (present != (pass == 0)) continue;
                const SlotCache::Lookup r = request_wait(L, uint16_t(mail[k]));
                st_->cache().pin(r.slot);
                sl[k] = r.slot;
                ++stats_.mtp_demand;
            }
        st_->submit();
        const auto ti = Clock::now();
        for (uint32_t k = 0; k < K; ++k)
            while (!st_->cache().ready(sl[k])) {
                st_->reap(true);
                if (!st_->cache().ready(sl[k]) && st_->cache().state(sl[k]) == SlotState::Free) {   // failed read: again
                    st_->cache().unpin(sl[k]);
                    const SlotCache::Lookup r = request_wait(L, uint16_t(mail[k]));
                    st_->cache().pin(r.slot);
                    sl[k] = r.slot;
                    st_->submit();
                }
            }
        stats_.t_mtp_io += secs(ti, Clock::now());
        {
            uint64_t* ts = static_cast<uint64_t*>(pSl_) + uint64_t(L) * TAB;
            float* tw = static_cast<float*>(pWt_) + uint64_t(L) * TAB;
            for (uint32_t k = 0; k < TAB; ++k) { ts[k] = k < K ? slot_addr(sl[k]) : 0; tw[k] = k < K ? mw[k] : 0.f; }
        }
        cb = begin();
        const uint64_t tab = aSl_ + uint64_t(L) * TAB * 8;
        EX_ALL(cb, L, tab);
        PcCmb pc{ex_yd_, tab, aWt_ + uint64_t(L) * TAB * 4, ysum_, K, 0};
        vk::Ctx::dispatch(cb, pCmb_[ex_k2_[L] == 6 ? 1 : 0], &pc, HID / 128); vk::Ctx::barrier(cb);
        ops(cb, 8, mx2_, ysum_, mx_, 0, HID, 0, 0, HID / 128);
        rms(cb, mx_, mtp_head_norm_, xn_, HID);
        lin(cb, head_, xn_, lg_.addr, false);
        PcArgmax am{lg_.addr, arg_.addr, VOCAB, 0};
        vk::Ctx::dispatch(cb, pAm_, &am, 1);
        vk::Ctx::barrier(cb);
        submit(cb);
        for (uint32_t k = 0; k < K; ++k) st_->cache().unpin(sl[k]);
        ++stats_.mtp_drafts;
        stats_.t_mtp += secs(td0, Clock::now());
        return static_cast<uint32_t*>(arg_.map)[0];
    }
    // x at position p (= pos()) and the draft d at p + 1 in one pass: lg0 = logits after x, lg1 = after d
    void verify2(int64_t x, int64_t d, uint32_t p, std::vector<float>& lg0, std::vector<float>& lg1) {
        if (p != pos()) throw std::runtime_error("verify2 at position " + std::to_string(p) + ", engine at " + std::to_string(pos()));
        if (p + 2 > o_.max_ctx) throw std::runtime_error("context full");
        const auto tv0 = Clock::now();
        carry_release();
        st_->tier_admit_enable(pos() >= o_.tier_min_ctx);
        ek_ensure(uint64_t(p) + 4);
        batch_layout(2, arena_);   // the T = 2 layout the verify command buffer was recorded with (deterministic)
        if (!v2_cb_ || v2_arena_ != arena_) record_v2();
        {
            const int64_t tk[2] = {x, d};
            for (uint32_t t = 0; t < 2; ++t) embed_bf16(tk[t], bemb_host_ + uint64_t(t) * HID);
        }
        bntab_host_[0] = p + 1; bntab_host_[1] = p + 2;
        bpos_host_[0] = p; bpos_host_[1] = p;
        if (idx_on_) bposg_host_[0] = p;
        if (kv_hist_.size() < p + 2) kv_hist_.resize(p + 2);
        kv_hist_[p] = x; kv_hist_[p + 1] = d;
        st_->cache().tick(); st_->cache().tick();
        st_->cache().decode_mode(true);
        *vctlw(0) = 0;
        for (uint32_t li = 0; li < L - MOE0; ++li) { *vctlw(vmail(li) + kVSeq) = 0; *vctlw(vstage(li) + kVFlag) = 0; *vctlw(vstage(li) + kVFlagA) = 0; }
        __builtin_ia32_sfence();
        ctx_.submit(v2_cb_, v2_fence_);
        ++n_submit;
        std::vector<SlotId> pins;
        float rl[2 * E], g2[2 * E];
        static const int v2pf = [] { const char* e = std::getenv("GLM_V2_PF"); return e ? std::atoi(e) : 2; }();   // A/B: 0 none, 1 token 0, 2 both
        auto tm = Clock::now();
        for (uint32_t l = MOE0; l < L; ++l) {
            const uint32_t li = l - MOE0;
            for (uint32_t n = 1; *vctlw(vmail(li) + kVSeq) == 0; ++n) {
                service();
                if ((n & 0xFFFF) == 0 && vkGetFenceStatus(ctx_.dev, v2_fence_) == VK_SUCCESS)
                    throw std::runtime_error("verify: the GPU finished without publishing layer " + std::to_string(l) + " (gate timeout " +
                                             std::to_string(*vctlw(0)) + ")");
                __builtin_ia32_pause();
            }
            const auto tb = Clock::now();
            stats_.t_v_mail += secs(tm, tb);
            for (SlotId q : pins) st_->cache().unpin(q);   // the mailbox of l means layer l - 1's experts ran
            pins.clear();
            std::memcpy(rl, vctlp_ + vmail(li), sizeof rl);
            const bool pf = o_.predict >= 1 && l + 1 < L && v2pf > 0;
            if (pf) std::memcpy(g2, vctlp_ + vmail(li) + 2 * E * 4, sizeof g2);
            bind2(l, p, rl, pf ? g2 : nullptr, vctlp_ + vstage(li), pins, vctlw(vstage(li) + kVFlagA), v2pf >= 2 ? 2u : 1u);
            __builtin_ia32_sfence();
            *vctlw(vstage(li) + kVFlag) = 1;
            tm = Clock::now();
            stats_.t_v_io += secs(tb, tm);
        }
        {
            VkResult r;
            while ((r = vkGetFenceStatus(ctx_.dev, v2_fence_)) == VK_NOT_READY) { service(); __builtin_ia32_pause(); }
            vk::check(r, "vkGetFenceStatus");
            vkResetFences(ctx_.dev, 1, &v2_fence_);
        }
        stats_.t_v_tail += secs(tm, Clock::now());
        if (tsqv_) {
            auto tv = ctx_.read_ts(tsqv_, tsqv_n_);
            for (uint32_t i = 1; i < tsqv_n_; ++i) kvt_[kv_name_[i]].first += double(tv[i] - tv[i - 1]) * ctx_.ts_period_ns * 1e-9;
            ++kv_pass_;
        }
        for (SlotId q : pins) st_->cache().unpin(q);
        if (*vctlw(0)) throw std::runtime_error("verify: GPU gate timed out");
        hist_.push_back(x); hist_.push_back(d);
        stats_.tokens += 2;
        ++stats_.spec_cycles;
        const float* lg = static_cast<const float*>(vlog_.map);
        lg0.assign(lg, lg + VOCAB);
        lg1.assign(lg + VOCAB, lg + 2ull * VOCAB);
        mh_prev_ = vhm_;                       // h of x (row p)
        mh_ = vhm_ + uint64_t(HID) * 4;        // h of d (row p + 1)
        stats_.t_verify += secs(tv0, Clock::now());
        sync_counters();
    }
    // the draft was rejected: back to the state after x (KDA / conv from the snapshot; the rows at p + 1 are rewritten later)
    void verify_reject() {
        ctx_.run(cb_vroll_);
        hist_.pop_back();
        if (kv_hist_.size() > pos()) kv_hist_.resize(pos());
        mh_ = vhm_;          // the next draft starts from x's hidden (position p)
        mh_prev_ = 0;
    }
    void verify_accept() { ++stats_.spec_accepted; }
    // 2026-11-20 (S18 port): the last draft's confidence = MTP top-1 softmax probability, from the draft head logits still
    // in lg_ (host-cached) right after mtp_draft(). Fast exp (Schraudolph, ~4% error: fine for a gate), terms below e^-30
    // dropped; one vectorizable pass over the vocabulary (~0.1 ms).
    float mtp_conf() const {
        const float* lg = logits();
        const float mx = lg[static_cast<const uint32_t*>(arg_.map)[0]];
        float s = 0.f;
        for (uint32_t i = 0; i < VOCAB; ++i) {
            const float x = std::max(lg[i] - mx, -30.f);
            const int32_t b = int32_t(x * 12102203.0f) + 1065353216;
            float e;
            std::memcpy(&e, &b, 4);
            s += e;
        }
        return s > 0.f ? 1.f / s : 0.f;
    }
    uint64_t mtp_hidden_prev() const { return mh_prev_; }
private:
    static constexpr uint32_t kMtpWin = 4096;   // MTP attention window (newest rows); the draft only steers acceptance
    vk::Pipeline pXb_[6], pXbP_, pXbKs_[6], pStore_;
    const bool kNoVks = std::getenv("GLM_NO_VKS") != nullptr;   // A/B: the verify's trunk without K slices
    static constexpr uint64_t kVksBytes = 2ull * 10240 * 4 * 2;   // (x2 margin)
    uint64_t vks_ = 0;
    uint64_t mtp_eh16_ = 0, me_ = 0, mcat_ = 0, mx_ = 0, mx2_ = 0, mlog_ = 0, mpar_ = 0, mlist_ = 0, mcnt_ = 0;
    float *me_host_ = nullptr, *mlog_host_ = nullptr;
    uint32_t *mpar_host_ = nullptr, *mlist_host_ = nullptr, *mcnt_host_ = nullptr;
    uint64_t mh_ = 0, mh_prev_ = 0;                 // MTP input hidden of the last processed position / the one before
    uint64_t ksnap_ = 0, csnap_ = 0, vfix_ = 0, vents_ = 0, vhm_ = 0;
    uint8_t* vents_host_ = nullptr;
    uint32_t voff_ = 0;
    vk::Buffer vlog_, vctl_;
    uint8_t* vctlp_ = nullptr;
    VkCommandBuffer v2_cb_ = VK_NULL_HANDLE, cb_vroll_ = VK_NULL_HANDLE;
    VkFence v2_fence_ = VK_NULL_HANDLE;
    uint64_t v2_arena_ = 0;
    bool vb_ = false, v2_ok_ = false;
    struct alignas(8) PcXb { uint64_t ents, xin, out; uint32_t kt, nt, tr0, tr1, xs_e, xs_m, os_e, os_m, tstride, pad; };
    static constexpr uint64_t kVMail = 4096, kVMailRow = 8192, kVSeq = 4608;   // logits t0 @0 t1 @1152, guesses @2304 / 3456
    // stage row: entsA @0 | pairsA @512 | entsB @768 | pairsB @1280 | pairs (all) @1536 | toks @1792 | flag A @1920 | flag B @1924
    static constexpr uint64_t kVStage = kVMail + uint64_t(L - MOE0) * kVMailRow, kVStageRow = 2048, kVFlagA = 1920, kVFlag = 1924;
    static constexpr uint64_t kVBytes = kVStage + uint64_t(L - MOE0) * kVStageRow;
    uint64_t vmail(uint32_t li) const { return kVMail + uint64_t(li) * kVMailRow; }
    uint64_t vstage(uint32_t li) const { return kVStage + uint64_t(li) * kVStageRow; }
    volatile uint32_t* vctlw(uint64_t off) { return reinterpret_cast<volatile uint32_t*>(vctlp_ + off); }

    // MTP latent rows of a prefill chunk: row t = (h_t = mean of the final streams, e_{t+1}) for t = p0 .. p0 + T - 2; the
    // chunk's last row waits for the next token (the next chunk's first token here, or the first draft of the reply)
    uint32_t mf_pos_ = UINT32_MAX;
    uint64_t mfh_ = 0;
    void mtp_fill_chunk(uint32_t T, uint32_t p0) {
        const auto tf = Clock::now();
        const LW& w = W_[L];
        const uint32_t S = slice_of(T), HS = HC * HID;
        auto rows = [&](VkCommandBuffer cb, uint64_t emb, uint64_t h, uint32_t hs, uint32_t n) {   // n rows from bpos_ word 0
            PcEmbed pe{emb, bh2_, n};   // e rows -> 4 identical f32 streams (bh2_ is free after the last layer)
            vk::Ctx::dispatch(cb, pEmb_, &pe, HID / 512, n); vk::Ctx::barrier(cb);
            opsb(cb, 1, bh2_, HS, mtp_enorm_, 0, bxt_, 2 * HID, 0, 0, HID, EPS, 0, 1, 1, n);
            opsb(cb, 1, h, hs, mtp_hnorm_, 0, bxt_ + uint64_t(HID) * 4, 2 * HID, 0, 0, HID, EPS, 0, 1, 1, n);
            if (mtp_eh16_) { PcMv pm{mtp_eh16_, 0, bxt_, bxf_, 2 * HID, 0, 1, 0, 2 * HID, HID}; vk::Ctx::dispatch(cb, pMv_, &pm, HID / 8, n); vk::Ctx::barrier(cb); }
            else blin(cb, mtp_eh_, bxt_, 2 * HID, bxf_, HID, n);
            opsb(cb, 1, bxf_, HID, w.in_norm, 0, bxn_, HID, 0, 0, HID, EPS, 0, 1, 1, n);
            blin(cb, w.kva, bxn_, HID, bkv_, KVR, n);
            opsb(cb, 1, bkv_, KVR, w.kva_norm, 0, bkvn_, KVR, 0, 0, KVR, EPS, 0, 1, 1, n);
            PcRowpack rp{bkvn_, lat_[NDSA], bpos_, n * KVR, KVR, 0, 1u, 0};
            vk::Ctx::dispatch(cb, pRowpack_, &rp, n * KVR / 512); vk::Ctx::barrier(cb);
        };
        if (p0 > 0 && mf_pos_ == p0 - 1) {   // the previous chunk's last row: e = this chunk's first token
            bpos_host_[0] = p0 - 1;
            auto cb = begin();
            rows(cb, bemb_, mfh_, HID, 1);
            submit(cb);
        }
        for (uint32_t a = 0; a + 1 < T; a += S) {
            const uint32_t n = std::min(S, T - 1 - a);
            bpos_host_[0] = p0 + a;
            auto cb = begin();
            opsb(cb, 2, bh_ + uint64_t(a) * HS * 4, HS, meanw_, 0, bxa_, HID, 0, 0, HID, 0, 0, HID / 128, 1, n);   // h_t
            rows(cb, bemb_ + uint64_t(a + 1) * HID * 2, bxa_, HID, n);
            submit(cb);
        }
        {   // keep the last row's hidden for the next chunk
            auto cb = begin();
            opsb(cb, 2, bh_ + uint64_t(T - 1) * HS * 4, HS, meanw_, 0, mfh_, HID, 0, 0, HID, 0, 0, HID / 128, 1, 1);
            submit(cb);
            mf_pos_ = p0 + T - 1;
        }
        stats_.t_mtp_fill += secs(tf, Clock::now());
    }
    void verify_alloc() {   // alloc_activations (before the pool is sized): 2-token verify buffers only (no layer-45 MTP)
        auto z = [&](uint64_t bytes, void** h = nullptr) { auto r = d_.zalloc(std::max<uint64_t>(bytes, 256)); if (h) *h = r.second; return r.first; };
        void* p = nullptr;
        ksnap_ = z(uint64_t(NKDA) * KH_ * KD * KD * 4);
        csnap_ = z(uint64_t(NKDA) * CONV * 3 * 4);
        vfix_ = z(2048);
        vents_ = z(4096 * 32, &p); vents_host_ = static_cast<uint8_t*>(p);
        vhm_ = z(2ull * HID * 4);
        vks_ = z(kVksBytes);   // 2026-11-20: verify K-split partials [2][ks][n] (ks * n <= 10240 by the loader's rule)
        vlog_ = ctx_.create(2ull * VOCAB * 4, true, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        mh_ = hm_;
    }
    void mtp_alloc() {   // alloc_activations (before the pool is sized)
        auto z = [&](uint64_t bytes, void** h = nullptr) { auto r = d_.zalloc(std::max<uint64_t>(bytes, 256)); if (h) *h = r.second; return r.first; };
        void* p = nullptr;
        me_ = z(2ull * HID * 4, &p); me_host_ = static_cast<float*>(p);
        mcat_ = z(2ull * HID * 4); mx_ = z(uint64_t(HID) * 4); mx2_ = z(uint64_t(HID) * 4);
        mlog_ = z(uint64_t(E) * 4, &p); mlog_host_ = static_cast<float*>(p);
        mpar_ = z(256, &p); mpar_host_ = static_cast<uint32_t*>(p);
        mlist_ = z(uint64_t(kMtpWin) * 4, &p); mlist_host_ = static_cast<uint32_t*>(p);
        mcnt_ = z(256, &p); mcnt_host_ = static_cast<uint32_t*>(p);
        mfh_ = z(uint64_t(HID) * 4);
        verify_alloc();
    }
    uint64_t load_st_bf16(const std::string& path, const std::string& name, uint64_t elems) {
        const int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("open " + path);
        uint64_t hl = 0;
        if (::pread(fd, &hl, 8, 0) != 8) throw std::runtime_error("st header " + path);
        std::string h(hl, ' ');
        if (::pread(fd, h.data(), hl, 8) != ssize_t(hl)) throw std::runtime_error("st header " + path);
        const size_t at = h.find("\"" + name + "\"");
        if (at == std::string::npos) throw std::runtime_error("st: no " + name);
        if (h.find("BF16", at) == std::string::npos) throw std::runtime_error("st: " + name + " not BF16");
        const size_t dd = h.find("data_offsets", at);
        unsigned long long a = 0, b = 0;
        if (dd == std::string::npos || std::sscanf(h.c_str() + h.find('[', dd), "[%llu,%llu]", &a, &b) != 2) throw std::runtime_error("st: offsets of " + name);
        if (b - a != elems * 2) throw std::runtime_error("st: size of " + name);
        void* host = nullptr;
        const uint64_t addr = walloc(b - a, &host);
        if (::pread(fd, host, b - a, off_t(8 + hl + a)) != ssize_t(b - a)) throw std::runtime_error("st read " + name);
        ::close(fd);
        std::fprintf(stderr, "[glm] %s: BF16 from %s (%.0f MB)\n", name.c_str(), path.c_str(), double(b - a) / 1e6);
        return addr;
    }
    uint64_t vent(uint64_t slot, uint32_t n, const uint32_t* tk) {   // one exl3_xmvb entry: slot | n | tk[4] | pad
        if (voff_ >= 4096) throw std::runtime_error("verify: xmvb entry table full");
        uint8_t* b = vents_host_ + uint64_t(voff_) * 32;
        std::memset(b, 0, 32);
        std::memcpy(b, &slot, 8); std::memcpy(b + 8, &n, 4); std::memcpy(b + 12, tk, 16);
        return vents_ + uint64_t(voff_++) * 32;
    }
    // trunk linear for the 2 verify tokens: every EXL3 tile decoded once (exl3_xmvb NB = 2), x / y rows like blin
    void blin2(VkCommandBuffer cb, const Lin& w, uint64_t x, uint32_t xs, uint64_t y, uint32_t ys, bool rnd) {
        PcLin pi{x, w.suh, bxt_, 0, 1, xs, w.k};
        vk::Ctx::dispatch(cb, pLinIn_, &pi, w.k / 128, 2); vk::Ctx::barrier(cb);
        const uint32_t tk[4] = {0u, 1u, 0u, 0u};
        if (w.ks > 1 && pXbKs_[w.K].pipe && !kNoVks) {   // 2026-11-20: K slices (as the decode's _ks matvecs), partials [token][ks][n]
            // partials in their own buffer: the T = 2 batch layout sizes byt_ for 2 x n only (window 60: K-split into
            // byt_ overran the arena, oracle KL 0.132 -> 0.144 at bias 0)
            if (uint64_t(2) * w.ks * w.n * 4 > kVksBytes) throw std::runtime_error("verify K-split partials buffer too small");
            PcXb xb{vent(trellis_of(w), 2, tk), bxt_, vks_, w.k / 16 / w.ks, w.n / 16, 0, 0, w.k, 0, w.ks * w.n, 0, 0, w.n};
            vk::Ctx::dispatch(cb, pXbKs_[w.K], &xb, w.n / 32, 1, w.ks); vk::Ctx::barrier(cb);
            PcLin po{vks_, w.svh, y, rnd ? 1u : 0u, w.ks, w.ks * w.n, ys};
            vk::Ctx::dispatch(cb, pLinOut_, &po, w.n / 128, 2); vk::Ctx::barrier(cb);
            return;
        }
        PcXb xb{vent(trellis_of(w), 2, tk), bxt_, byt_, w.k / 16, w.n / 16, 0, 0, w.k, 0, w.n, 0, 0, 0};
        vk::Ctx::dispatch(cb, pXb_[w.K], &xb, w.n / 32, 1, 1); vk::Ctx::barrier(cb);
        PcLin po{byt_, w.svh, y, rnd ? 1u : 0u, 1, w.n, ys};
        vk::Ctx::dispatch(cb, pLinOut_, &po, w.n / 128, 2); vk::Ctx::barrier(cb);
    }
    void store_abs(VkCommandBuffer cb, uint64_t addr, uint32_t val) {
        fullbar(cb);
        PcStore st{addr, val, 0};
        vk::Ctx::dispatch(cb, pStore_, &st, 1); vk::Ctx::barrier(cb);
    }
    void zero_rows(VkCommandBuffer cb, uint64_t addr, uint64_t bytes) {   // arena (sparse) or plain memory
        uint64_t off = 0;
        VkBuffer b = cek_.b.buf ? cek_.b.buf : d_.buf_of(addr, off);
        if (cek_.b.buf) off = addr - cek_.b.addr;
        fullbar(cb);
        vkCmdFillBuffer(cb, b, off, bytes, 0);
        fullbar(cb);
    }
    void copy_dev(VkCommandBuffer cb, uint64_t src, uint64_t dst, uint64_t bytes) {
        uint64_t so = 0, dof = 0;
        VkBuffer sb = d_.buf_of(src, so), db = d_.buf_of(dst, dof);
        VkBufferCopy rg{so, dof, bytes};
        vkCmdCopyBuffer(cb, sb, db, 1, &rg);
    }
    // KDA of the 2 verify tokens with the decode kernels (bit-identical per token), the layer's state copied after token 0
    void kda2(VkCommandBuffer cb, uint32_t l) {
        const LW& w = W_[l];
        const uint32_t k = kda_i(l);
        blin(cb, w.qkv, bxn_, HID, bqkv_, CONV, 2);
        mvb16(cb, w.fa, bxn_, HID, bfa_, KD, HID, KD, 1, 2);
        mvb16(cb, w.fb, bfa_, KD, bproj_, PROJ, KD, QKV, 1, 2);
        mvb16(cb, w.ga, bxn_, HID, bga_, KD, HID, KD, 1, 2);
        mvb16(cb, w.gb, bga_, KD, bproj_ + uint64_t(QKV) * 4, PROJ, KD, QKV, 1, 2);
        mvb16(cb, w.bp, bxn_, HID, bproj_ + uint64_t(2 * QKV) * 4, PROJ, HID, KH_, 1, 2);
        const uint64_t cso = uint64_t(k) * CONV * 3 * 4, sso = uint64_t(k) * KH_ * KD * KD * 4;
        const uint64_t cs = cstate_ + cso, ss = kstate_ + sso;
        for (uint32_t t = 0; t < 2; ++t) {
            PcConv pc{bqkv_ + uint64_t(t) * CONV * 4, w.conv_w, cs, bconv_ + uint64_t(t) * CONV * 4, cs, CONV};
            vk::Ctx::dispatch(cb, pConv_, &pc, CONV / 256); vk::Ctx::barrier(cb);
            PcKda pk{bconv_ + uint64_t(t) * CONV * 4, bproj_ + uint64_t(t) * PROJ * 4, ss, w.alog, w.dtb, w.onorm,
                     bkout_ + uint64_t(t) * QKV * 4, ss, EPS};
            vk::Ctx::dispatch(cb, pKda_, &pk, KH_); vk::Ctx::barrier(cb);
            if (t == 0) {   // the rollback point of this layer
                fullbar(cb);
                copy_dev(cb, ss, ksnap_ + sso, uint64_t(KH_) * KD * KD * 4);
                copy_dev(cb, cs, csnap_ + cso, uint64_t(CONV) * 3 * 4);
                fullbar(cb);
            }
        }
        blin(cb, w.o, bkout_, QKV, bao_, HID, 2);
    }
    // the verify MoE on gate-copied fixed tables: 16 xmvb entries @Ea + their 16 pairs @Pp (the other phase's slots zero,
    // so its pairs are skipped); pair q's rows are the same in both phases. moe2_cmb: per-token combine over all pairs @Pa.
    void moe2_cmb(VkCommandBuffer cb, uint32_t l, uint64_t Pa, uint64_t Tk) {
        const int kv = ex_k2_[l] == 6 ? 1 : 0;
        PcMoeB m2{pyd_, bysum_, 0, Pa, Tk, 2, 0};
        vk::Ctx::dispatch(cb, pMoeB_[kv], &m2, HID / 128, 2); vk::Ctx::barrier(cb);
    }
    void moe2(VkCommandBuffer cb, uint32_t l, uint64_t Ea, uint64_t Pp) {
        const int kv = ex_k2_[l] == 6 ? 1 : 0;
        const uint32_t TB = 524288u * ex_k2_[l], HDR = 12292u, D_TR = HDR, G_TR = HDR + TB + HDR, U_TR = G_TR + TB + HDR;
        PcMoeB m0{bxfn_, pxt_, 0, Pp, 0, 0, 0};
        vk::Ctx::dispatch(cb, pMoeB_[kv], &m0, HID / 128, 2, 2 * K); vk::Ctx::barrier(cb);
        PcXb gu{Ea, pxt_, ppre_, HID / 16, FFN / 16, G_TR, U_TR, 2 * HID, HID, 2 * FFN, FFN, 0, 0};
        const vk::Pipeline& px = ex_fmt_[l] ? pXbP_ : pXb_[ex_k2_[l] / 2];   // 2026-11-20: pk2rL layers (fmt 1)
        vk::Ctx::dispatch(cb, px, &gu, FFN / 32, 2, 2 * K); vk::Ctx::barrier(cb);
        PcMoeB m1{ppre_, phd_, 0, Pp, 0, 1, 0};
        vk::Ctx::dispatch(cb, pMoeB_[kv], &m1, FFN / 128, 2 * K); vk::Ctx::barrier(cb);
        PcXb dn{Ea, phd_, pyd_, FFN / 16, HID / 16, D_TR, D_TR, FFN, 0, HID, 0, 0, 0};
        vk::Ctx::dispatch(cb, px, &dn, HID / 32, 1, 2 * K); vk::Ctx::barrier(cb);
    }
    void record_v2() {
        if (!vctlp_) {
            vctl_ = ctx_.create_uncached(kVBytes);
            vctlp_ = static_cast<uint8_t*>(vctl_.map);
            std::memset(vctlp_, 0, kVBytes);
            v2_fence_ = ctx_.fence();
            cb_vroll_ = ctx_.cmd();
            vk::Ctx::begin(cb_vroll_, false);
            copy_dev(cb_vroll_, ksnap_, kstate_, uint64_t(NKDA) * KH_ * KD * KD * 4);
            copy_dev(cb_vroll_, csnap_, cstate_, uint64_t(NKDA) * CONV * 3 * 4);
            fullbar(cb_vroll_);
            vk::Ctx::end(cb_vroll_);
        }
        batch_layout(2, arena_);
        v2_arena_ = arena_;
        voff_ = 0;
        vb_ = true;
        VkCommandBuffer cb = ctx_.cmd();
        vk::Ctx::begin(cb, false);
        if (o_.prof2) {   // 2026-11-20: per-kernel GPU time of the verify pass (same convention as the decode --prof2)
            if (!tsqv_) tsqv_ = ctx_.timestamps(kTsqV);
            vkCmdResetQueryPool(cb, tsqv_, 0, kTsqV);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, tsqv_, 0);
            tsqv_n_ = 1;
            kv_name_.assign(1, "");
            vk::Ctx::on_dispatch = &FlashEngine::prof2v_hook;
            vk::Ctx::on_dispatch_ctx = this;
        }
        const uint32_t HS = HC * HID;
        const uint64_t c = vctl_.addr;
        {
            PcEmbed pe{bemb_, bh_, 2};
            vk::Ctx::dispatch(cb, pEmb_, &pe, HID / 512, 2); vk::Ctx::barrier(cb);
        }
        for (uint32_t l = 0; l < L; ++l) {
            const LW& w = W_[l];
            hcb(cb, bh_, w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale, bmixA_, 2);
            opsb(cb, 2, bh_, HS, bmixA_, 32, bxa_, HID, 0, 0, HID, 0, 0, HID / 128, 1, 2);
            opsb(cb, 1, bxa_, HID, w.in_norm, 0, bxn_, HID, 0, 0, HID, EPS, 0, 1, 1, 2);
            if (is_dsa(l)) dsa_b(cb, l, 2, bntab_); else kda2(cb, l);
            opsb(cb, 3, bh_, HS, bao_, HID, bmixA_, 32, bh2_, HS, HID, 0, 0, HID / 128, HC, 2);
            hcb(cb, bh2_, w.hc_ffn_fn, w.hc_ffn_base, w.hc_ffn_scale, bmixF_, 2);
            opsb(cb, 2, bh2_, HS, bmixF_, 32, bxf_, HID, 0, 0, HID, 0, 0, HID / 128, 1, 2);
            opsb(cb, 1, bxf_, HID, w.post_norm, 0, bxfn_, HID, 0, 0, HID, EPS, 0, 1, 1, 2);
            if (l < MOE0) {
                blin(cb, w.mg, bxfn_, HID, bdg_, DFFN, 2);
                blin(cb, w.mu, bxfn_, HID, bdu_, DFFN, 2);
                flat(cb, 5, bdg_, bdu_, bdh_, 2 * DFFN);
                blin(cb, w.md, bdh_, DFFN, bffo_, HID, 2);
                opsb(cb, 3, bh2_, HS, bffo_, HID, bmixF_, 32, bh_, HS, HID, 0, 0, HID / 128, HC, 2);
                continue;
            }
            const uint32_t li = l - MOE0;
            mvb16(cb, w.gate_w, bxfn_, HID, c + vmail(li), E, HID, E, 0, 2);   // both tokens' router logits -> the mailbox
            if (o_.predict >= 1 && l + 1 < L) mvb16(cb, W_[l + 1].gate_w, bxfn_, HID, c + vmail(li) + 2 * E * 4, E, HID, E, 0, 2);
            store_abs(cb, c + vmail(li) + kVSeq, 1);                             // publish
            blin(cb, w.sg, bxfn_, HID, bshg_, FFN, 2);                           // shared expert while the host binds
            blin(cb, w.su, bxfn_, HID, bshu_, FFN, 2);
            flat(cb, 5, bshg_, bshu_, bshh_, 2 * FFN);
            blin(cb, w.sd, bshh_, FFN, bshy_, HID, 2);
            zero_rows(cb, bysum_, uint64_t(2) * HID * 4);
            const uint64_t st = vstage(li);
            {   // gate A: the resident experts (entries + pairs) run while the misses stream
                PcGate g{c + st + kVFlagA, c, c + st, vfix_, c + st + 512, vfix_ + 512, 0, 0, 128, 64, 0, 1, 0, 0, 0, 0};
                vk::Ctx::dispatch(cb, pGate_, &g, 1); vk::Ctx::barrier(cb);
            }
            moe2(cb, l, vfix_, vfix_ + 512);
            {   // gate B: the streamed experts + all pairs and the per-token lists for the combine
                PcGate g{c + st + kVFlag, c, c + st + 768, vfix_ + 768, c + st + 1280, vfix_ + 1280, c + st + 1536, vfix_ + 1536, 128, 64, 88, 1, 0, 0, 0, 0};
                vk::Ctx::dispatch(cb, pGate_, &g, 1); vk::Ctx::barrier(cb);
            }
            moe2(cb, l, vfix_ + 768, vfix_ + 1280);
            moe2_cmb(cb, l, vfix_ + 1536, vfix_ + 1792);
            flat(cb, 8, bysum_, bshy_, bffo_, 2 * HID);
            opsb(cb, 3, bh2_, HS, bffo_, HID, bmixF_, 32, bh_, HS, HID, 0, 0, HID / 128, HC, 2);
        }
        opsb(cb, 2, bh_, HS, meanw_, 0, vhm_, HID, 0, 0, HID, 0, 0, HID / 128, 1, 2);   // MTP inputs of both positions
        opsb(cb, 1, vhm_, HID, w_norm_, 0, bxn_, HID, 0, 0, HID, EPS, 0, 1, 1, 2);
        blin(cb, head_, bxn_, HID, vlog_.addr, VOCAB, 2, false);
        if (tsqv_) {
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsqv_, tsqv_n_++);
            kv_name_.push_back("(tail)");
            vk::Ctx::on_dispatch = nullptr;
            for (size_t i = 1; i < kv_name_.size(); ++i) ++kvt_[kv_name_[i]].second;
        }
        vk::Ctx::end(cb);
        vb_ = false;
        v2_cb_ = cb;
        std::fprintf(stderr, "[glm] MTP verify: one command buffer per 2-token pass (%u gates, %u xmvb entries)\n", L - MOE0, voff_);
    }
    // host half of moe2: route both tokens of layer l (token 1 counts token 0's picks resident), load + pin the union,
    // prefetch both tokens' layer l + 1 guesses behind the demand reads, wait, write the tables into stage row `st`
    void bind2(uint32_t l, uint32_t p, const float* rl, const float* g2, uint8_t* st, std::vector<SlotId>& pins, volatile uint32_t* flagA,
               uint32_t pf_tokens = 2) {
        cur_layer_ = l;
        st_->cache().set_layer(l);
        uint32_t mail[2][32];
        uint32_t also[K];
        for (uint32_t t = 0; t < 2; ++t) {
            route_full(l, rl + uint64_t(t) * E, mail[t], p + t < o_.route_sink ? 0.f : lb(l), t ? also : nullptr, t ? K : 0);
            if (t == 0) for (uint32_t k = 0; k < K; ++k) also[k] = mail[0][k];
        }
        uint32_t U[2 * K], nu = 0;
        int ui[2][K];
        for (uint32_t t = 0; t < 2; ++t)
            for (uint32_t k = 0; k < K; ++k) {
                int f = -1;
                for (uint32_t i = 0; i < nu; ++i) if (U[i] == mail[t][k]) { f = int(i); break; }
                if (f < 0) { f = int(nu); U[nu++] = mail[t][k]; }
                ui[t][k] = f;
            }
        SlotId sl[2 * K];
        for (int pass = 0; pass < 2; ++pass)
            for (uint32_t i = 0; i < nu; ++i) {
                const bool present = st_->cache().find(l, uint16_t(U[i])) != kNoSlot;
                if (present != (pass == 0)) continue;
                const SlotCache::Lookup r = request_wait(l, uint16_t(U[i]));
                st_->cache().pin(r.slot);
                pins.push_back(r.slot);
                sl[i] = r.slot;
                ++stats_.demand;
            }
        st_->submit();
        // tables: entries [16 x 32 B] (slot | n | pair ids[4]), pairs [16 x 16 B] (slot | token | weight), 2 lists [12 u32].
        // Pair q = (token t, rank k) in token-major rank order in every table; A = resident (ready) experts, B = the rest.
        std::memset(st, 0, 1920);
        uint32_t en_n[2 * K] = {}, en_tk[2 * K][4] = {};
        PairE* pall = reinterpret_cast<PairE*>(st + 1536);
        uint32_t* tkb = reinterpret_cast<uint32_t*>(st + 1792);
        {
            uint32_t np = 0;
            for (uint32_t t = 0; t < 2; ++t) {
                tkb[t * 12] = t;
                const float* mw = reinterpret_cast<const float*>(mail[t] + 16);
                for (uint32_t k = 0; k < K; ++k) {
                    const uint32_t i = uint32_t(ui[t][k]);
                    pall[np] = {slot_addr(sl[i]), t, mw[k]};
                    en_tk[i][en_n[i]++] = np;
                    tkb[t * 12 + 2 + tkb[t * 12 + 1]++] = np;
                    ++np;
                }
            }
        }
        auto put_phase = [&](uint32_t eoff, uint32_t poff, bool a) {   // a: the ready experts, else the others
            PairE* pp = reinterpret_cast<PairE*>(st + poff);
            uint32_t ne = 0;
            for (uint32_t i = 0; i < nu; ++i) {
                if (st_->cache().ready(sl[i]) != a) continue;
                uint8_t* b = st + eoff + uint64_t(ne++) * 32;
                const uint64_t sa = slot_addr(sl[i]);
                std::memcpy(b, &sa, 8); std::memcpy(b + 8, &en_n[i], 4); std::memcpy(b + 12, en_tk[i], 16);
                for (uint32_t j = 0; j < en_n[i]; ++j) pp[en_tk[i][j]] = pall[en_tk[i][j]];
            }
        };
        std::vector<uint8_t> isA(nu);
        for (uint32_t i = 0; i < nu; ++i) isA[i] = st_->cache().ready(sl[i]) ? 1 : 0;
        put_phase(0, 512, true);
        __builtin_ia32_sfence();
        *flagA = 1;   // gate A: the resident experts start
        if (g2) {
            for (uint32_t t = 0; t < pf_tokens; ++t) {
                const uint32_t tl = l + 1;
                const float* eb = ebias_host_.data() + uint64_t(tl) * E;
                const float bias = lb(tl);
                std::pair<float, uint32_t> cnd[E];
                for (uint32_t e = 0; e < E; ++e) {
                    float v = 1.0f / (1.0f + std::exp(-g2[uint64_t(t) * E + e])) + eb[e];
                    if (bias > 0 && st_->cache().find(tl, uint16_t(e)) != kNoSlot) v += bias;
                    cnd[e] = {v, e};
                }
                const uint32_t np = std::min<uint32_t>(o_.prefetch_max, E);
                std::partial_sort(cnd, cnd + np, cnd + E, [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
                for (uint32_t k = 0; k < np; ++k) {
                    if (st_->cache().find(tl, uint16_t(cnd[k].second)) != kNoSlot) continue;
                    const auto r = st_->request(tl, uint16_t(cnd[k].second), o_.cold_prefetch, true);
                    if (r.slot != kNoSlot) ++stats_.pref_issued;
                }
            }
            st_->submit();
        }
        const auto t0 = Clock::now();
        for (uint32_t i = 0; i < nu; ++i)
            while (!st_->cache().ready(sl[i])) {
                st_->reap(true);
                service();
                if (!st_->cache().ready(sl[i]) && st_->cache().state(sl[i]) == SlotState::Free) {
                    const SlotCache::Lookup r = request_wait(l, uint16_t(U[i]));
                    st_->cache().pin(r.slot);
                    pins.push_back(r.slot);
                    sl[i] = r.slot;
                    st_->submit();
                }
            }
        stats_.t_io += secs(t0, Clock::now());
        {   // phase B = every expert that was not in phase A (a failed read moved slots: refresh the pair slots)
            uint32_t np = 0;
            for (uint32_t t = 0; t < 2; ++t)
                for (uint32_t k = 0; k < K; ++k) pall[np++].slot = slot_addr(sl[uint32_t(ui[t][k])]);
            PairE* pp = reinterpret_cast<PairE*>(st + 1280);
            uint32_t ne = 0;
            for (uint32_t i = 0; i < nu; ++i) {
                if (isA[i]) continue;
                uint8_t* b = st + 768 + uint64_t(ne++) * 32;
                const uint64_t sa = slot_addr(sl[i]);
                std::memcpy(b, &sa, 8); std::memcpy(b + 8, &en_n[i], 4); std::memcpy(b + 12, en_tk[i], 16);
                for (uint32_t j = 0; j < en_n[i]; ++j) pp[en_tk[i][j]] = pall[en_tk[i][j]];
            }
        }
    }
private:
    // ---------------------------------------------------------------- members
    EngineOptions o_;
    vk::Ctx ctx_;
    Dev d_;
    STFile ne_;
    static constexpr uint32_t NL_ = L;
    static constexpr uint32_t PB = 1024;           // pairs per MoE batch (prefill)
    static constexpr uint32_t kPR = 4;
    static constexpr uint32_t kDqS = 24;           // glm_attn_dq row splits (2 x 24 workgroups)             // MoE batch table regions (--pf-async: batches in flight)
    static constexpr uint64_t kTabBytes = 1 << 16;
    std::vector<LW> W_;
    std::vector<float> ebias_host_;               // [layer][288] e_score_correction_bias (host routing)
    std::vector<std::vector<uint64_t>> pred_w_;   // [depth][source layer] trained predictor (0 = the target router)
    uint64_t tab_ = 0, ttop_ = 0;
    uint64_t* tab_host_ = nullptr;
    Lin head_, mtp_eh_;
    uint64_t w_norm_ = 0, mtp_enorm_ = 0, mtp_hnorm_ = 0, mtp_head_norm_ = 0;
    std::vector<uint16_t> row_;
    // decode activations (GPU addresses)
    uint64_t h_ = 0, h2_ = 0, mixA_ = 0, mixF_ = 0, mixes_ = 0, meanw_ = 0, hm_ = 0, xa_ = 0, xn_ = 0, xf_ = 0, xfn_ = 0, ao_ = 0, ffo_ = 0,
             ysum_ = 0, shy_ = 0, xt_ = 0, yt_ = 0, xt2_ = 0, yt2_ = 0, qkv_ = 0, convo_ = 0, fa_ = 0, ga_ = 0, proj_ = 0, kout_ = 0, qa_ = 0, qr_ = 0, q_ = 0,
             qlat_ = 0, kv_ = 0, kvn_ = 0, ob_ = 0, dqpart_ = 0, vout_ = 0, dg_ = 0, du_ = 0, dh_ = 0, shg_ = 0, shu_ = 0, shh_ = 0, rlog_ = 0, rlog2_ = 0,
             ex_xt_ = 0, ex_pre_ = 0, ex_hd_ = 0, ex_yd_ = 0, par_ = 0, ntab_ = 0, idx_ = 0, sink_ = 0;
    bool idx_on_ = false;   // DSA indexer (max_ctx > 2051)
    uint32_t idx_list_ = IDX_LIST;   // selection list entries per query (--idx-dense: max_ctx)
    uint64_t lat_row() const { return o_.kvq == 8 ? 528 : o_.kvq == 4 ? 272 : uint64_t(KVR) * 2; }   // = glm_attn / glm_rowpack ROWB
    uint64_t isrc_ = 0, iq_ = 0, iw_ = 0, iscr_ = 0, sel_ = 0, selcnt_ = 0, bisrc_ = 0, biq_ = 0, biw_ = 0, bsel_ = 0, bselcnt_ = 0, bposg_ = 0,
             bpos_ = 0, bkvn_ = 0;
    uint32_t *bposg_host_ = nullptr, *bpos_host_ = nullptr;
    std::vector<uint64_t> irow_, ipk_, wring_;
    static constexpr uint32_t kRkRing = 2048;   // = glm_idx.comp RKR; >= prefill chunk + 3
    float* h_host_ = nullptr;
    uint32_t *par_host_ = nullptr, *ntab_host_ = nullptr;
    // prefill batch rows
    uint64_t bh_ = 0, bh2_ = 0, bmixes_ = 0, bmixA_ = 0, bmixF_ = 0, bxa_ = 0, bxn_ = 0, bxf_ = 0, bxfn_ = 0, bao_ = 0, bffo_ = 0, bysum_ = 0,
             bshy_ = 0, bshg_ = 0, bshu_ = 0, bshh_ = 0, bdg_ = 0, bdu_ = 0, bdh_ = 0, bxt_ = 0, byt_ = 0, bents_ = 0, bplist_ = 0, bqkv_ = 0,
             bconv_ = 0, bfa_ = 0, bga_ = 0, bproj_ = 0, bkout_ = 0, bqa_ = 0, bqr_ = 0, bq_ = 0, bqlat_ = 0, bkv_ = 0, bob_ = 0, bvout_ = 0,
             bntab_ = 0, pairs_ = 0, ptoks_ = 0, pents_ = 0, pxt_ = 0, ppre_ = 0, phd_ = 0, pyd_ = 0;
    uint64_t bemb_ = 0;
    uint16_t* bemb_host_ = nullptr;
    uint32_t *bntab_host_ = nullptr, *ptoks_host_ = nullptr;
    uint8_t *bents_host_ = nullptr, *pairs_host_ = nullptr, *pents_host_ = nullptr;
    uint32_t eoff_ = 0;
    vk::Buffer brlog_, lg_, arg_;
    // recurrent state + per-position caches
    uint64_t rstate_ = 0, rstate_bytes_ = 0, rstate_core_ = 0, kstate_ = 0, cstate_ = 0;
    std::vector<uint64_t> lat_;
    // per-layer tables
    uint64_t aSl_ = 0, aSlA_ = 0, aSlB_ = 0, aWt_ = 0, aMoe_ = 0;
    void *pSl_ = nullptr, *pSlA_ = nullptr, *pSlB_ = nullptr, *pWt_ = nullptr, *pMoe_ = nullptr, *pDump_ = nullptr;
    // pipelines
    vk::Pipeline pLinIn_, pLinOut_, pOps_, pHc_, pHcx_, pAttn_, pMv_, pConv_, pKda_, pRowput_, pAm_, pTk_, pTk2_, pGate_, pRowpack_, pIdx_[4], pIdxS2_, pAttnMq_, pAttnDq_, pAttnDqc_, pHg_, pWcv_, pWkda_, pMvZ_, pEmb_, pAttnHg_;
    vk::Pipeline pXmvKN_[6], pXmvKsN_[6], pXeN_[2];   // NT4 variants (o_.nt4)
    vk::Pipeline pXmvK_[6], pXmvKs_[6], pHad_[2], pXe_[2], pAct_[2], pCmb_[2], pXlK_[6], pXlE_[2], pMoeB_[2];
    // pool / streamer
    platform::UdmabufSlab slab_;
    std::unique_ptr<ExpertStreamer> st_;
    std::vector<vk::Buffer> sch_;
    uint32_t slot_bytes_ = 0, spc_ = 0, n_slots_ = 0;
    vk::Pipeline pXeP_, pXlEP_;   // pk2rL expert layers (ex_fmt_ == 1)
    std::vector<uint8_t> ex_fmt_;
    bool any_pk_ = false;
    std::vector<uint32_t> ex_k2_, ex_slot_;
    std::vector<uint64_t> ex_base_, ex_off_, ex_chunk_start_;
    std::vector<uint16_t> ex_chunk_;
    // one cb
    vk::Buffer ctl_;
    uint8_t* ctlp_ = nullptr;
    VkQueryPool tsq1_ = VK_NULL_HANDLE;
    static constexpr uint32_t kSecN = 11;
    VkQueryPool tsq2_ = VK_NULL_HANDLE;   // --prof section marks
    uint32_t tsq2_n_ = 0, tsq2_cap_ = 0;
    std::vector<uint8_t> prof_sec_;
    double prof_t_[kSecN] = {};
    static constexpr uint32_t kTsqV = 8192;
    VkQueryPool tsqv_ = VK_NULL_HANDLE;   // --prof2: the MTP verify pass
    uint32_t tsqv_n_ = 0;
    uint64_t kv_pass_ = 0;
    std::vector<std::string> kv_name_;
    std::map<std::string, std::pair<double, uint32_t>> kvt_;
    VkQueryPool tsq3_ = VK_NULL_HANDLE;   // --prof2
    uint32_t tsq3_n_ = 0, tsq3_cap_ = 0;
    std::vector<std::string> k_name_;
    std::map<std::string, std::pair<double, uint32_t>> kt_;   // kernel -> (seconds, dispatches per token)
    uint64_t k_tok_ = 0;
    // ---- 2026-11-18 --prof-pf: per-kernel GPU time of the layer-major prefill (every begin() / submit() pair)
    static constexpr uint32_t kPfqCap = 16384;
    VkQueryPool pfq_ = VK_NULL_HANDLE;
    uint32_t pfq_n_ = 0;
    bool pf_on_ = false;
    std::vector<std::string> pf_names_;
    std::map<std::string, std::pair<double, uint64_t>> pkt_;
    static void pf_hook(void* self, VkCommandBuffer cb, const vk::Pipeline& p) {
        auto* e = static_cast<FlashEngine*>(self);
        if (e->pfq_n_ >= kPfqCap) return;
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, e->pfq_, e->pfq_n_++);
        const auto sl = p.name.find_last_of('/');
        e->pf_names_.push_back(sl == std::string::npos ? p.name : p.name.substr(sl + 1));
    }
public:
    void prof_pf_report() const {
        if (pkt_.empty()) return;
        std::vector<std::pair<double, std::string>> v;
        double tot = 0;
        for (const auto& [n, tc] : pkt_) { v.push_back({tc.first, n}); tot += tc.first; }
        std::sort(v.rbegin(), v.rend());
        std::fprintf(stderr, "[glm] prefill prof over %llu tokens: %.1f s GPU in %zu kernels (%.2f ms/token)\n", (unsigned long long)pf_tokens_, tot,
                     v.size(), pf_tokens_ ? 1e3 * tot / double(pf_tokens_) : 0.0);
        for (size_t i = 0; i < v.size() && i < 24; ++i)
            std::fprintf(stderr, "[glm]   %-36s %8.2f s  %5.1f%%  %8llu x  %9.1f us each\n", v[i].second.c_str(), v[i].first, 100.0 * v[i].first / tot,
                         (unsigned long long)pkt_.at(v[i].second).second, 1e6 * v[i].first / double(pkt_.at(v[i].second).second));
    }
private:
    uint64_t pf_tokens_ = 0;
    static void prof2v_hook(void* self, VkCommandBuffer cb, const vk::Pipeline& p) {
        auto* e = static_cast<FlashEngine*>(self);
        if (e->tsqv_n_ >= kTsqV) return;
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, e->tsqv_, e->tsqv_n_++);
        const auto sl = p.name.find_last_of('/');
        e->kv_name_.push_back(sl == std::string::npos ? p.name : p.name.substr(sl + 1));
    }
    static void prof2_hook(void* self, VkCommandBuffer cb, const vk::Pipeline& p) {
        auto* e = static_cast<FlashEngine*>(self);
        if (e->tsq3_n_ >= e->tsq3_cap_) return;
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, e->tsq3_, e->tsq3_n_++);
        const auto sl = p.name.find_last_of('/');
        e->k_name_.push_back(sl == std::string::npos ? p.name : p.name.substr(sl + 1));
    }
    uint64_t prof_tok_ = 0;
    void pmark(VkCommandBuffer cb, uint8_t sec) {
        if (!tsq2_) return;
        if (tsq2_n_ >= tsq2_cap_) throw std::runtime_error("prof timestamp pool");
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, tsq2_, tsq2_n_++);
        prof_sec_.push_back(sec);
    }
    uint32_t tsq1_n_ = 0;
    std::vector<uint8_t> gate_kind_;
    VkCommandBuffer tok_cb_ = VK_NULL_HANDLE, cb_reset_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    uint8_t* pmail_host_ = nullptr;
    uint64_t misses_layers_ = 0;
    // snapshots / persistence (S14 / S25)
    struct Snap { uint64_t last_use = 0; std::vector<uint8_t> host; std::vector<int64_t> hist; bool valid = false; };
    static constexpr uint64_t kSeg = 16ull << 20;
    vk::Buffer stage_;
    std::vector<VkCommandBuffer> seg_save_, seg_restore_;
    std::vector<int64_t> hist_, kv_hist_;
    struct KvReg { uint64_t addr, per_pos; VkBuffer sparse; };
    std::vector<KvReg> kvb_;
    uint8_t* bounce_ = nullptr;
    std::vector<Snap> snaps_;
    uint64_t use_clock_ = 0;
    std::vector<SlotId> pinned_;
    // S20 elastic KV / S21 carry (the carry / chunk rows stay resident until plan step 7)
    std::vector<EkBuf> ek_;
    std::vector<std::pair<VkDeviceMemory, uint64_t>> ek_free_;
    uint64_t ek_page_ = 0, ek_base_bytes_ = 0, ek_retired_ = 0, ek_hlo_[2] = {0, 0};
    uint32_t ek_bits_ = ~0u, ek_commit_ = 0, ek_rb_[2] = {0, 0}, n_slots_live_ = 0;
    bool ek_grow_ok_ = false;
    EkBuf cek_, xek_;
    uint64_t cek_base_ = 0, xek_base_ = 0;
    static constexpr uint64_t XYS = 2 * HID * 4;
    // live slots a size class must keep: GLM's layer-major MoE pins two waves of <= 45% of the class each, decode pins two
    // layers x 8; Qwen's 2 E + 64 (two whole layers pinned) would force the K3 class past its share of the pool
    static constexpr uint32_t kClassFloor = 4 * K + 64;
    // S25 chunk lookahead
    std::vector<uint32_t> pf_cnt_;
    std::vector<uint8_t> pf_seen_, pf_mark_;
    std::vector<SlotId> pf_pins_;
    uint32_t pf_chunk_ = 0;
    std::vector<uint32_t> lm_mail_;
    static constexpr uint32_t kPfAheadMin = 1024;
    uint32_t pf_p0_ = 0;   // the running prefill chunk's first position (route_sink)
    // prefetch / routing queues
    struct Deferred { uint32_t layer; uint16_t expert; };
    struct PrefRec { SlotId slot; uint16_t expert; uint8_t def; };
    std::vector<Deferred> deferred_, rr_q_;
    size_t dq_head_ = 0;
    uint32_t cur_layer_ = 0;
    std::vector<PrefRec> pref_rec_[L + 1];
    std::vector<std::vector<uint16_t>> trace_;
    EngineStats stats_;
};

}  // namespace ps5lm::glmf
