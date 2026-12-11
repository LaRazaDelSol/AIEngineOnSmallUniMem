// glm_engine.hpp -- GLM-5.3-Flash decode engine for the PS5 (GFX1013, Vulkan). M1 = correct output at any speed.
// Specialized fork of ds_engine.hpp (fork + specialize, never generalize). Forward = transformers modeling_glm5_next.py
// @59cbf794 (docs/GLM53-FLASH-ENGINE-SPEC.md):
//   45 layers: KDA at l % 4 != 3 (34), DSA (NoPE MLA, latent 512) at l % 4 == 3 (11); dense MLP 0-2, MoE 3-44
//   (288 experts top-8 + 1 shared, sigmoid + bias routing x 2.5); mHC 4 streams, final head = mean of the streams.
// Weights: yamz EXL3 (tools/glm/pack_glm.py): trunk K=4 (dense MLP K=3, head K=5), experts K=2 (L3-28) / K=3 (L29-44),
// small linears fp16, norms bf16, hc/A_log/dt_bias fp32.
// M1 scope: decode path only (prompt = one step per token), host routing, dense attention over every cached latent
// (exact while the context is <= 2051 tokens: the DSA indexer then selects everything, spec section 5), no MTP.
#pragma once
#include "ps5lm/ds_engine.hpp"   // STFile / TRef, bf16f / f16f / bf16r, push-constant structs, platform + streamer

namespace ps5lm::glm {
using ds::bf16f; using ds::bf16r; using ds::f16f; using ds::PcAct; using ds::PcAttn; using ds::PcCmb; using ds::PcHad;
using ds::PcHc; using ds::PcLin; using ds::PcMv; using ds::PcMv6; using ds::PcOps; using ds::STFile; using ds::TRef;
using ds::PcXl; using ds::PcMoeB; using ds::XEnt; using ds::PairE;

inline constexpr uint32_t MTPL = 45;   // the nextn layer (DSA-type, routed MoE, no hc, no shared expert)
inline constexpr uint32_t L = 45, HID = 4096, HC = 4, NH = 64, QR = 1536, KVR = 512, QK = 256, VD = 256, KH_ = 64,
                          KD = 128, QKV = 8192, CONV = 3 * QKV, FFN = 2048, DFFN = 12288, E = 288, TOPK = 8,
                          VOCAB = 154880, MOE0 = 3, NMOE = 43, NDSA = 11, NKDA = 34;   // MoE layers 3..45 (45 = MTP)
inline constexpr float EPS = 1e-5f, HC_EPS = 1e-6f, ROUTE_SCALE = 2.5f;
inline constexpr uint32_t DENSE_MAX_CTX = 2051;
inline constexpr double GTT_SLACK_MIB = 512;   // GTT aperture kept free after the pool (command buffers, page tables, transients)   // index_topk 2048 / kpool 4 = 512 pools + tail 3: all selected
inline bool is_dsa(uint32_t l) { return l % 4 == 3; }
inline uint32_t dsa_i(uint32_t l) { return l / 4; }            // 3 -> 0 ... 43 -> 10
inline uint32_t kda_i(uint32_t l) { return l - l / 4; }        // KDA layers in order: 0,1,2,4,5,6,... -> 0..33
inline const char* P = "model.language_model.";

struct alignas(8) PcConv { uint64_t x, w, state, outp, state_out; uint32_t n; };
struct alignas(8) PcKda { uint64_t conv, proj, state, alog, dtb, normw, outp, state_out; float eps; };
struct alignas(8) PcGate { uint64_t flag, err, src0, dst0, src1, dst1, src2, dst2; uint32_t n0, n1, n2, ntok, sstr, dstr01, dstr2, pad; };
struct alignas(8) PcRowput { uint64_t src, base, pos; uint32_t n, rowbytes; };
struct alignas(8) PcHcx { uint64_t mixes, base, scale, mix, h, normw, xa, xn; uint32_t n; float eps, hc_eps; uint32_t iters; };
struct alignas(8) PcStore { uint64_t addr; uint32_t val, pad; };
struct Lin { uint64_t suh = 0, svh = 0, tab = 0; uint32_t k = 0, n = 0, K = 0, ks = 1; };   // EXL3 linear, K bits; ks = K slices

struct Options {
    std::string dir = ".", shaders = "shaders", pack = "glm205";
    // 0 = auto (flash_engine S14 rule): after the trunk + state are resident, pool = MemAvailable - CmaFree - reserve.
    // Hard ceiling also for an explicit size: MemAvailable - CmaFree - floor (S14: pinning past the edge hung the console).
    uint64_t pool_mib = 0;
    // udmabuf slab: 768 MiB kernel reserve (the hugetlb-era 256 hit amdgpu CS ENOMEM -> driver VM-list corruption, 2026-11-16)
    uint32_t pool_reserve_mib = 768, pool_floor_mib = 512;
    bool mtp_bias = true;       // cache-aware bias on the MTP draft layer (--mtp-exact-draft = off)
    std::string mtp_eh_st;      // 2026-11-17: BF16 eh_proj sidecar (mtp_eh_proj.st, kyojin: +~0.1 acceptance vs the quantized one)
    std::string tier_dev;       // S31 low-memory tier (/dev/ps5lowmem): CPU-reserved RAM as a second expert cache
    uint64_t tier_mib = 0;      // 0 = all the module exposes
    double tier_min = 0;
    float skip_w = 0;           // 2026-11-17 dynamic top-k: skip routed experts whose normalized weight (x2.5) < this (0 = off)
    uint32_t pf_depth = 1, pf2 = 4;   // 2026-11-17: also predict layer l+2 from layer l's ffn input (its router), pf2 reads
    uint32_t route_protect = 0; // 2026-11-17: the top R experts by the model's own score are never displaced by the cache bias
    std::string bias_map;       // per-layer bias ranges "a-b:v,..." (layers 3..45), else route_bias everywhere
    float route_bias = 0;       // S24 cache-aware routing: + this to the selection score of resident experts (0 = exact)
    std::vector<std::pair<std::string, double>> mirrors;   // S23 --pack-mirror PATH[:MB/s]: byte-identical pack copies
    uint32_t prefetch = 0;      // DS L3: layer l+1's router on layer l's ffn input -> this many speculative reads (0 = off)
    bool prof = false;          // GPU timestamps per section (--prof)
    bool mtp_res_only = false;  // draft layer resident-only (--mtp-res-only): 66% -> 35% acceptance on GLM, off
    bool v2onecb = true;        // 2026-11-17: MTP verify as one command buffer (--no-v2onecb = the 43-submit step2)
    bool onecb = true;          // flash_engine S17: the whole token is ONE command buffer (recorded once), host binds via gates
    bool vram_carve = true;     // weights in the free VRAM carve, 160 MiB margin (2026-11-17: safe once pick_type honours `avoid`)
    uint32_t prefill_chunk = 256;   // wide prefill tokens per chunk (batch buffers ~1.3 MB/token, allocated before the pool)
    double lfu_half_life = 4, cyc_beta = 0.5;   // S37 defaults (decode LFU + cycle-aware eviction)
    uint32_t max_ctx = DENSE_MAX_CTX;
    int sqpoll_cpu = -1;
    uint32_t read_split = 1;
};

class Engine {
public:
    explicit Engine(const Options& o) : o_(o), ne_(o.dir + "/" + o.pack + "_nonexpert.safetensors") {
        if (o_.max_ctx > DENSE_MAX_CTX) throw std::runtime_error("M1 engine: max_ctx > 2051 needs the DSA indexer");
        load_pipelines();
        load_pack_geometry();
        load_weights();
        alloc_state();
        build_lbias();
        if (o_.onecb && !o_.prof) { record_tok_cb(); if (o_.v2onecb && o_.prefill_chunk >= 2) record_v2_cb(); }
    }
    uint32_t vocab() const { return VOCAB; }
    uint32_t max_ctx() const { return o_.max_ctx; }
    uint32_t chunk() const { return o_.prefill_chunk; }
    void prof_report(uint64_t tokens) const {
        double tot = 0;
        for (uint32_t i = 0; i < NSEC; ++i) tot += sec_ns_[i];
        for (uint32_t i = 0; i < NSEC; ++i) std::fprintf(stderr, "[prof] %-16s %8.2f ms/token\n", kSec[i], sec_ns_[i] / 1e6 / double(tokens));
        std::fprintf(stderr, "[prof] %-16s %8.2f ms/token\n", "total GPU", tot / 1e6 / double(tokens));
    }
    // new conversation: zero the KDA conv + recurrent states (latent rows are overwritten position by position)
    void reset() { std::memset(cstate_.map, 0, cstate_.size); std::memset(kstate_.map, 0, kstate_.size); }
    double t_io = 0, t_gpu = 0;
    uint64_t n_submit = 0, misses = 0, hits = 0, pf_issued = 0, skipped = 0;

    // one decode step at position p for token tok; returns argmax and (optionally) the f32 logits
    uint32_t step(int64_t tok, uint32_t p, std::vector<float>* logits = nullptr) {
        if (p >= o_.max_ctx) throw std::runtime_error("context beyond --max-ctx");
        if (tok_cb_) return step_onecb(tok, p, logits);
        {   // embedding row (bf16) -> 4 identical hc streams (modeling L1506)
            const TRef& er = ne_.at(std::string(P) + "embed_tokens.weight");
            std::vector<uint16_t> row(HID);
            if (::pread(ne_.fd, row.data(), HID * 2, off_t(er.off + uint64_t(tok) * HID * 2)) != ssize_t(HID * 2)) throw std::runtime_error("embed");
            float* h = h_.as<float>();
            for (uint32_t c = 0; c < HC; ++c) for (uint32_t d = 0; d < HID; ++d) h[c * HID + d] = bf16f(row[d]);
        }
        st_->cache().tick();
        st_->cache().decode_mode(true);
        if (!o_.tier_dev.empty()) st_->tier_admit_enable(true);
        // one submit per MoE layer boundary (ds_engine pattern): [experts of l + attention/router/shared of l+1]; the host
        // routes in between. Dense layers 0-2 and layer 3's attention share the first command buffer. 43 submits per token.
        auto dense = [&](VkCommandBuffer c, uint32_t l) {
            const LW& w = lw_[l];
            lin(c, w.mg, xfn_.addr, dg_.addr);
            lin(c, w.mu, xfn_.addr, du_.addr);
            ops(c, 5, dg_.addr, du_.addr, dh_.addr, 0, DFFN, 0, 0, DFFN / 128);
            lin(c, w.md, dh_.addr, ffo_.addr);
            ops(c, 3, h2_.addr, ffo_.addr, mixF_.addr, h_.addr, HID, 0, 0, HID / 128, HC);
            mark(c, 7);
        };
        auto cb = begin();
        recA(cb, 0, p);
        dense(cb, 0);
        for (uint32_t l = 0; l < L; ++l) {
            if (l >= MOE0) {
                submit(cb);   // router logits + shared expert of l are done; route on the host
                route_and_load(l);
                cb = begin();
                recB(cb, l);
            }
            if (l + 1 < L) {
                recA(cb, l + 1, p);
                if (l + 1 < MOE0) dense(cb, l + 1);
            }
        }
        // head (same command buffer as the last layer's experts): mean of the 4 streams -> norm -> lm_head (fp32 logits)
        ops(cb, 2, h_.addr, meanw_.addr, hm_.addr, 0, HID, 0, 0, HID / 128);   // hm_[0]: the MTP input
        rms(cb, hm_.addr, w_norm_, xn_.addr, HID);
        lin(cb, head_, xn_.addr, logit_.addr, false);
        mark(cb, 8);
        submit(cb);
        const float* lg = logit_.as<float>();
        uint32_t best = 0;
        for (uint32_t i = 1; i < VOCAB; ++i) if (lg[i] > lg[best]) best = i;
        if (logits) logits->assign(lg, lg + VOCAB);
        return best;
    }

    // ---------------- flash_engine S17: one command buffer per token
    // GPU: per MoE layer, PRE (hc, attention, ffn hc, router logits + the next layer's guess -> the mailbox in uncached control
    // memory, then a sequence word), then a GATE waiting for the host's slot table, then the routed experts + shared + hc_post.
    // Host: polls each mailbox, routes (cache-aware bias), issues demand reads + next-layer prefetch, waits for them, stages
    // the table and raises the flag. No per-token recording, no submits or fences between layers.
    uint32_t step_onecb(int64_t tok, uint32_t p, std::vector<float>* logits) {
        {
            const TRef& er = ne_.at(std::string(P) + "embed_tokens.weight");
            std::vector<uint16_t> row(HID);
            if (::pread(ne_.fd, row.data(), HID * 2, off_t(er.off + uint64_t(tok) * HID * 2)) != ssize_t(HID * 2)) throw std::runtime_error("embed");
            float* h = h_.as<float>();
            for (uint32_t c = 0; c < HC; ++c) for (uint32_t d = 0; d < HID; ++d) h[c * HID + d] = bf16f(row[d]);
        }
        par_.as<uint32_t>()[0] = p;
        ntab1_.as<uint32_t>()[0] = p + 1;
        *ctlw(kErr) = 0;
        for (uint32_t li = 0; li < L - MOE0; ++li) { *ctlw(mail(li) + kSeqOff) = 0; *ctlw(stage(li) + kFlagOff) = 0; }
        __builtin_ia32_sfence();
        st_->cache().tick();
        st_->cache().decode_mode(true);
        if (!o_.tier_dev.empty()) st_->tier_admit_enable(true);
        const auto t0 = std::chrono::steady_clock::now();
        ctx_.submit(tok_cb_, tok_fence_);
        std::vector<SlotId> pins;
        for (uint32_t l = MOE0; l < L; ++l) {
            const uint32_t li = l - MOE0;
            for (uint32_t n = 1; *ctlw(mail(li) + kSeqOff) == 0; ++n) {
                st_->reap(false);
                if ((n & 0xFFFF) == 0 && vkGetFenceStatus(ctx_.dev, tok_fence_) == VK_SUCCESS)
                    throw std::runtime_error("one-cb: the GPU finished without publishing layer " + std::to_string(l) + " (gate timeout)");
                __builtin_ia32_pause();
            }
            for (SlotId x : pins) st_->cache().unpin(x);   // the mailbox of l means POSTMOE(l-1) ran
            pins.clear();
            float lg[E], lg2[E], lg3[E];
            const bool has3 = o_.prefetch && o_.pf_depth >= 2 && l + 2 < L;
            if (has3) std::memcpy(lg3, ctlp_ + mail(li) + kNext2Off, sizeof lg3);
            std::memcpy(lg, ctlp_ + mail(li), sizeof lg);
            if (o_.prefetch && l + 1 < L) std::memcpy(lg2, ctlp_ + mail(li) + kNextOff, sizeof lg2);
            uint64_t sa[TOPK]; float wt[TOPK];
            bind(l, lg, o_.prefetch && l + 1 < L ? lg2 : nullptr, sa, wt, pins, has3 ? lg3 : nullptr);
            std::memcpy(ctlp_ + stage(li), sa, sizeof sa);
            std::memcpy(ctlp_ + stage(li) + 128, wt, sizeof wt);
            __builtin_ia32_sfence();
            *ctlw(stage(li) + kFlagOff) = 1;
        }
        ctx_.wait(tok_fence_);
        vkResetFences(ctx_.dev, 1, &tok_fence_);
        t_gpu += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (SlotId x : pins) st_->cache().unpin(x);
        if (*ctlw(kErr)) throw std::runtime_error("one-cb: GPU gate timed out");
        ++n_submit;
        const float* lg = logit_.as<float>();
        uint32_t best = 0;
        for (uint32_t i = 1; i < VOCAB; ++i) if (lg[i] > lg[best]) best = i;
        if (logits) logits->assign(lg, lg + VOCAB);
        return best;
    }

    // ---------------- MTP (S18-style speculative decoding, the model's own nextn layer 45)
    // draft: the token after `tok` (at position q + 1) from the main hidden of position q (hm_[slot]) and emb(tok).
    // Plain residual block (no hc), its own latent cache row q. Returns the argmax draft.
    double t_draft = 0, t_verify = 0;
    uint32_t mtp_draft(int64_t tok, uint32_t q, uint32_t slot) {
        if (q >= o_.max_ctx) return 0;
        const auto td0 = std::chrono::steady_clock::now();
        struct TD { double& acc; std::chrono::steady_clock::time_point t; ~TD() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } } td_{t_draft, td0};
        const LW& w = lw_[MTPL];
        {
            const TRef& er = ne_.at(std::string(P) + "embed_tokens.weight");
            std::vector<uint16_t> row(HID);
            if (::pread(ne_.fd, row.data(), HID * 2, off_t(er.off + uint64_t(tok) * HID * 2)) != ssize_t(HID * 2)) throw std::runtime_error("embed");
            float* e = me_.as<float>();
            for (uint32_t d = 0; d < HID; ++d) e[d] = bf16f(row[d]);
        }
        auto cb = begin();
        rms(cb, me_.addr, mtp_enorm_, mcat_.addr, HID);                                       // cat(enorm(e), hnorm(h))
        rms(cb, hm_.addr + uint64_t(slot) * HID * 4, mtp_hnorm_, mcat_.addr + uint64_t(HID) * 4, HID);
        if (mtp_eh16_) { PcMv pc{mtp_eh16_, 0, mcat_.addr, mx_.addr, 2 * HID, 0, 1, 0}; vk::Ctx::dispatch(cb, pMv_, &pc, HID / 8); vk::Ctx::barrier(cb); }
        else lin(cb, mtp_eh_, mcat_.addr, mx_.addr);
        rms(cb, mx_.addr, w.in_norm, xn_.addr, HID);
        dsa_core(cb, w, NDSA, q);                                                              // -> ao_
        ops(cb, 8, mx_.addr, ao_.addr, mx2_.addr, 0, HID, 0, 0, HID / 128);                    // residual
        rms(cb, mx2_.addr, w.post_norm, xfn_.addr, HID);
        mv16(cb, w.gate_w, xfn_.addr, rlog_.addr, HID, E, 0);
        submit(cb);
        route_and_load(MTPL);
        cb = begin();
        experts_into(cb, MTPL, ysum_.addr);                                                    // routed only (no shared)
        ops(cb, 8, mx2_.addr, ysum_.addr, mx_.addr, 0, HID, 0, 0, HID / 128);
        rms(cb, mx_.addr, mtp_head_norm_, xn_.addr, HID);
        lin(cb, head_, xn_.addr, logit_.addr, false);
        submit(cb);
        const float* lg = logit_.as<float>();
        uint32_t best = 0;
        for (uint32_t i = 1; i < VOCAB; ++i) if (lg[i] > lg[best]) best = i;
        return best;
    }
    // verify: tokens t0 (position p) and t1 (position p + 1) through the main model in one pass; every EXL3 weight tile
    // is decoded once for both (exl3_xmvb NB=2). Logits of both positions into lg0 / lg1, main hiddens into hm_[0] / hm_[1].
    // The KDA conv + recurrent state after t0 is snapshotted (restore_after_t0() rolls a rejected draft back).
    void step2(int64_t t0, int64_t t1, uint32_t p, std::vector<float>& lg0, std::vector<float>& lg1) {
        if (p + 2 > o_.max_ctx) throw std::runtime_error("context beyond --max-ctx");
        if (o_.prefill_chunk < 2) throw std::runtime_error("step2 needs --chunk >= 2 (batch buffers)");
        if (v2_cb_) { const auto tv0 = std::chrono::steady_clock::now(); step2_onecb(t0, t1, p, lg0, lg1); t_verify += std::chrono::duration<double>(std::chrono::steady_clock::now() - tv0).count(); return; }
        {
            const TRef& er = ne_.at(std::string(P) + "embed_tokens.weight");
            std::vector<uint16_t> row(HID);
            float* h = bh_.as<float>();
            const int64_t tk[2] = {t0, t1};
            for (uint32_t t = 0; t < 2; ++t) {
                if (::pread(ne_.fd, row.data(), HID * 2, off_t(er.off + uint64_t(tk[t]) * HID * 2)) != ssize_t(HID * 2)) throw std::runtime_error("embed");
                for (uint32_t c = 0; c < HC; ++c) for (uint32_t d = 0; d < HID; ++d) h[(size_t(t) * HC + c) * HID + d] = bf16f(row[d]);
                bntab_.as<uint32_t>()[t] = p + t + 1;
            }
        }
        st_->cache().tick();
        st_->cache().decode_mode(true);
        if (!o_.tier_dev.empty()) st_->tier_admit_enable(true);
        const uint32_t HS = HC * HID;
        auto cb = begin();
        for (uint32_t l = 0; l < L; ++l) {
            const LW& w = lw_[l];
            hcb(cb, bh_.addr, w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale, bmixA_.addr, 2);
            opsb(cb, 2, bh_.addr, HS, bmixA_.addr, 32, bxa_.addr, HID, 0, 0, HID, 0, 0, HID / 128, 1, 2);
            opsb(cb, 1, bxa_.addr, HID, w.in_norm, 0, bxn_.addr, HID, 0, 0, HID, EPS, 0, 1, 1, 2);
            if (is_dsa(l)) dsa2(cb, l, p); else kda2(cb, l);
            opsb(cb, 3, bh_.addr, HS, bao_.addr, HID, bmixA_.addr, 32, bh2_.addr, HS, HID, 0, 0, HID / 128, HC, 2);
            hcb(cb, bh2_.addr, w.hc_ffn_fn, w.hc_ffn_base, w.hc_ffn_scale, bmixF_.addr, 2);
            opsb(cb, 2, bh2_.addr, HS, bmixF_.addr, 32, bxf_.addr, HID, 0, 0, HID, 0, 0, HID / 128, 1, 2);
            opsb(cb, 1, bxf_.addr, HID, w.post_norm, 0, bxfn_.addr, HID, 0, 0, HID, EPS, 0, 1, 1, 2);
            if (l < MOE0) {
                blin2(cb, w.mg, bxfn_.addr, HID, bdg_.addr, DFFN);
                blin2(cb, w.mu, bxfn_.addr, HID, bdu_.addr, DFFN);
                flat(cb, 5, bdg_.addr, bdu_.addr, bdh_.addr, 2 * DFFN);
                blin2(cb, w.md, bdh_.addr, DFFN, bffo_.addr, HID);
                opsb(cb, 3, bh2_.addr, HS, bffo_.addr, HID, bmixF_.addr, 32, bh_.addr, HS, HID, 0, 0, HID / 128, HC, 2);
                continue;
            }
            mvb16(cb, w.gate_w, bxfn_.addr, HID, brlog_.addr, E, HID, E, 0, 2);
            if (o_.prefetch && l + 1 < L) mvb16(cb, lw_[l + 1].gate_w, bxfn_.addr, HID, brlog2_.addr, E, HID, E, 0, 2);
            blin2(cb, w.sg, bxfn_.addr, HID, bshg_.addr, FFN);
            blin2(cb, w.su, bxfn_.addr, HID, bshu_.addr, FFN);
            flat(cb, 5, bshg_.addr, bshu_.addr, bshh_.addr, 2 * FFN);
            blin2(cb, w.sd, bshh_.addr, FFN, bshy_.addr, HID);
            submit(cb);
            for (SlotId x : pins2_) st_->cache().unpin(x);   // the previous layer's experts have run
            pins2_.clear();
            cb = begin();
            moe2(cb, l);                                                                       // -> bysum_ (routed, both tokens)
            flat(cb, 8, bysum_.addr, bshy_.addr, bffo_.addr, 2 * HID);
            opsb(cb, 3, bh2_.addr, HS, bffo_.addr, HID, bmixF_.addr, 32, bh_.addr, HS, HID, 0, 0, HID / 128, HC, 2);
        }
        opsb(cb, 2, bh_.addr, HS, meanw_.addr, 0, hm_.addr, HID, 0, 0, HID, 0, 0, HID / 128, 1, 2);   // hm_[0], hm_[1]
        opsb(cb, 1, hm_.addr, HID, w_norm_, 0, bxn_.addr, HID, 0, 0, HID, EPS, 0, 1, 1, 2);
        blin2(cb, head_, bxn_.addr, HID, blog2_.addr, VOCAB, false);
        submit(cb);
        for (SlotId x : pins2_) st_->cache().unpin(x);
        pins2_.clear();
        const float* lg = blog2_.as<float>();
        lg0.assign(lg, lg + VOCAB);
        lg1.assign(lg + VOCAB, lg + 2ull * VOCAB);
    }
    // the draft was rejected: KDA conv + recurrent states back to "after t0" (the latent row p + 1 is rewritten later)
    void restore_after_t0() {
        auto cb = begin();
        VkBufferCopy r1{0, 0, ksnap_.size}, r2{0, 0, csnap_.size};
        vkCmdCopyBuffer(cb, ksnap_.buf, kstate_.buf, 1, &r1);
        vkCmdCopyBuffer(cb, csnap_.buf, cstate_.buf, 1, &r2);
        submit(cb);
    }

    // ---------------- wide prefill: T <= prefill_chunk tokens from position p0, layer-major (each layer's routed experts are
    // read once per chunk instead of once per token). Same state as T decode steps; returns the argmax of the last token.
    uint32_t prefill(const int64_t* tok, uint32_t T, uint32_t p0, std::vector<float>* logits = nullptr) {
        if (T == 0 || T > o_.prefill_chunk) throw std::runtime_error("prefill: chunk size");
        if (p0 + T > o_.max_ctx) throw std::runtime_error("prefill: context beyond --max-ctx");
        {
            const TRef& er = ne_.at(std::string(P) + "embed_tokens.weight");
            std::vector<uint16_t> row(HID);
            float* h = bh_.as<float>();
            for (uint32_t t = 0; t < T; ++t) {
                if (::pread(ne_.fd, row.data(), HID * 2, off_t(er.off + uint64_t(tok[t]) * HID * 2)) != ssize_t(HID * 2)) throw std::runtime_error("embed");
                for (uint32_t c = 0; c < HC; ++c) for (uint32_t d = 0; d < HID; ++d) h[(size_t(t) * HC + c) * HID + d] = bf16f(row[d]);
                bntab_.as<uint32_t>()[t] = p0 + t + 1;   // causal: token t sees positions 0 .. p0 + t
                st_->cache().tick();
            }
        }
        st_->cache().decode_mode(false);
        if (!o_.tier_dev.empty()) st_->tier_admit_enable(false);
        for (uint32_t l = 0; l < L; ++l) layer_b(l, T, p0);
        auto cb = begin();   // head of the last token only
        const uint64_t hl = bh_.addr + uint64_t(T - 1) * HC * HID * 4;
        ops(cb, 2, hl, meanw_.addr, hm_.addr, 0, HID, 0, 0, HID / 128);
        rms(cb, hm_.addr, w_norm_, xn_.addr, HID);
        lin(cb, head_, xn_.addr, logit_.addr, false);
        submit(cb);
        const float* lg = logit_.as<float>();
        uint32_t best = 0;
        for (uint32_t i = 1; i < VOCAB; ++i) if (lg[i] > lg[best]) best = i;
        if (logits) logits->assign(lg, lg + VOCAB);
        return best;
    }

private:
    Options o_;
    vk::Ctx ctx_;
    STFile ne_;
    vk::Pipeline pLinIn_, pLinOut_, pOps_, pHc_, pAttn_, pMv_, pConv_, pKda_;
    const bool nt4_ = std::getenv("GLM_NT4") != nullptr;   // 2026-11-17 A/B: 4 n-tiles per wave in the EXL3 matvecs
    vk::Pipeline pXmvK_[6], pXmvKs_[6];              // trunk EXL3 matvec by K (3, 4, 5 used); K-split variants
    vk::Pipeline pHad_[2], pXe_[2], pAct_[2], pCmb_[2];   // experts: [0] K=2, [1] K=3
    vk::Pipeline pXlK_[6], pXlE_[2], pMoeB_[2];
    vk::Pipeline pXb_[6];                               // MTP verify: NB=2 batched matvec by K (2..5)         // wide prefill: batched EXL3 GEMM (trunk by K, experts) + pair helpers
    static constexpr uint32_t PROJ = 2 * QKV + KH_;     // KDA per-token projection row (fb | gb | b)
    static constexpr uint32_t PB = 1024;                // pairs per MoE batch
    vk::Buffer bh_, bh2_, bmixes_, bmixA_, bmixF_, bxa_, bxn_, bxf_, bxfn_, bao_, bffo_, bysum_, bshy_, bshg_, bshu_, bshh_,
        bdg_, bdu_, bdh_, bxt_, byt_, bents_, bplist_, bqkv_, bconv_, bfa_, bga_, bproj_, bkout_, bqa_, bqr_, bq_, bqlat_, bkv_,
        bob_, bvout_, bntab_, brlog_, brlog2_, pairs_, ptoks_, pents_, pxt_, ppre_, phd_, pyd_;
    uint32_t eoff_ = 0;
    uint32_t K2_[NMOE]; uint64_t slot_[NMOE], base_[NMOE], span_[NMOE];
    int pack_fd_ = -1;
    struct Chunk { vk::Buffer b; uint64_t top = 0; };
    std::vector<Chunk> wch_;
    vk::Buffer tabbuf_;
    uint64_t wtotal_ = 0, ttop_ = 0;
    struct LW {
        uint64_t hc_attn_fn = 0, hc_attn_base = 0, hc_attn_scale = 0, hc_ffn_fn = 0, hc_ffn_base = 0, hc_ffn_scale = 0;
        uint64_t in_norm = 0, post_norm = 0;
        // KDA
        Lin qkv, o;
        uint64_t conv_w = 0, fa = 0, fb = 0, ga = 0, gb = 0, bp = 0, alog = 0, dtb = 0, onorm = 0;
        // DSA
        Lin qa, qb, kva;
        uint64_t qa_norm = 0, kva_norm = 0, wkbT = 0, wvb = 0;
        // MLP
        Lin mg, mu, md, sg, su, sd;
        uint64_t gate_w = 0;
    } lw_[L + 1];                       // [45] = the MTP (nextn) layer
    std::vector<float> rbias_[L + 1];
    uint64_t mtp_eh16_ = 0;             // BF16 [4096][8192] eh_proj (when --mtp-eh-st), else the EXL3 mtp_eh_
    Lin mtp_eh_;                        // MTP eh_proj [8192 -> 4096] over cat(enorm(emb), hnorm(h))
    uint64_t mtp_enorm_ = 0, mtp_hnorm_ = 0, mtp_head_norm_ = 0;
    Lin head_;
    uint64_t w_norm_ = 0;
    vk::Buffer h_, h2_, mixA_, mixF_, mixes_, meanw_, xa_, xn_, xf_, xfn_, ao_, ffo_, ysum_, xt_, yt_, logit_,
        qkv_, convo_, cstate_, kstate_, fa_, ga_, proj_, kout_, qa_, qr_, q_, qlat_, kv_, latc_, ob_, vout_, idx_, sink_,
        hm_, me_, mcat_, mx_, mx2_, blog2_, vents_, ksnap_, csnap_,
        dg_, du_, dh_, rlog_, rlog2_, shg_, shu_, shh_, shy_, slots_, wt_, ex_xt_, ex_pre_, ex_hd_, ex_yd_;
    StreamerConfig scfg_;
    platform::UdmabufSlab slab_;
    std::unique_ptr<ExpertStreamer> st_;
    std::vector<vk::Buffer> sch_;

    static double meminfo_kib(const char* key) {
        std::ifstream f("/proc/meminfo");
        std::string k; double v;
        while (f >> k >> v) { if (k == key) return v; f.ignore(256, '\n'); }
        return 0;
    }
    static uint64_t sysfs_u64(const char* path) {
        uint64_t v = 0;
        if (FILE* f = std::fopen(path, "r")) { if (std::fscanf(f, "%llu", reinterpret_cast<unsigned long long*>(&v)) != 1) v = 0; std::fclose(f); }
        return v;
    }

    // ---------------- setup
    void load_pipelines() {
        const std::string& s = o_.shaders;
        pLinIn_ = ctx_.pipeline(s + "/ds_lin_in.spv", sizeof(PcLin), 0);
        pLinOut_ = ctx_.pipeline(s + "/ds_lin_out.spv", sizeof(PcLin), 0);
        pOps_ = ctx_.pipeline(s + "/ds_ops.spv", sizeof(PcOps), 32);
        pHc_ = ctx_.pipeline(s + "/glm_hc.spv", sizeof(PcHc), 32);
        pHcx_ = ctx_.pipeline(s + "/glm_hcx.spv", sizeof(PcHcx), 32);
        pAttn_ = ctx_.pipeline(s + "/ds_attn.spv", sizeof(PcAttn), 32);
        pMv_ = ctx_.pipeline(s + "/ds_mv.spv", sizeof(PcMv), 32);
        pConv_ = ctx_.pipeline(s + "/gdn_conv.spv", sizeof(PcConv), 0);
        pKda_ = ctx_.pipeline(s + "/kda_step.spv", sizeof(PcKda), 0);
        for (uint32_t k : {3u, 4u, 5u}) {
            pXmvK_[k] = ctx_.pipeline(s + "/exl3_xmv_k" + std::to_string(k) + ".spv", sizeof(PcMv6), 32);
            pXmvKs_[k] = ctx_.pipeline(s + "/exl3_xmv_k" + std::to_string(k) + "_ks.spv", sizeof(PcMv6), 32);
            if (nt4_) {
                pXmvK_[k] = ctx_.pipeline(s + "/exl3_xmv_k" + std::to_string(k) + "_nt4.spv", sizeof(PcMv6), 32);
                pXmvKs_[k] = ctx_.pipeline(s + "/exl3_xmv_k" + std::to_string(k) + "_ks_nt4.spv", sizeof(PcMv6), 32);
            }
        }
        const char* tag[2] = {"k2", "k3"};
        for (int i = 0; i < 2; ++i) {
            pHad_[i] = ctx_.pipeline(s + "/glm_had_in_" + std::string(tag[i]) + ".spv", sizeof(PcHad), 0);
            pXe_[i] = ctx_.pipeline(s + "/exl3_xmv_" + std::string(tag[i]) + (nt4_ ? "_nt4" : "") + ".spv", sizeof(PcMv6), 32);
            pAct_[i] = ctx_.pipeline(s + "/glm_act_" + std::string(tag[i]) + ".spv", sizeof(PcAct), 32);
            pCmb_[i] = ctx_.pipeline(s + "/glm_combine_" + std::string(tag[i]) + ".spv", sizeof(PcCmb), 0);
            pXlE_[i] = ctx_.pipeline(s + "/exl3_xmvl_glm_" + std::string(tag[i]) + ".spv", sizeof(PcXl), 32);
            pMoeB_[i] = ctx_.pipeline(s + "/glm_moe_b_" + std::string(tag[i]) + ".spv", sizeof(PcMoeB), 32);
        }
        pXmvK_[2] = pXe_[0];   // K=2 trunk (MTP layer): the K2 expert matvec is the same shader
        for (uint32_t k : {2u, 3u, 4u, 5u}) pXb_[k] = ctx_.pipeline(s + "/exl3_xmvb_glm_k" + std::to_string(k) + "_2.spv", sizeof(PcXb), 32);
        pXlK_[3] = pXlE_[1];   // K=3 (dense MLP layers): the same shader as the K3 experts (exl3_xmvl -DKH=6)
        pXlK_[4] = ctx_.pipeline(s + "/exl3_xmvl_k4.spv", sizeof(PcXl), 32);
        pXlK_[5] = ctx_.pipeline(s + "/exl3_xmvl_k5.spv", sizeof(PcXl), 32);
    }
    void load_pack_geometry() {
        std::ifstream f(o_.dir + "/" + o_.pack + ".txt");
        std::string line;
        uint32_t got = 0;
        while (std::getline(f, line)) {
            std::istringstream ss(line);
            uint32_t l, k2; uint64_t sl, b, sp;
            if (ss >> l >> k2 >> sl >> b >> sp) {
                if (l < MOE0 || l >= MOE0 + NMOE) throw std::runtime_error("pack txt: layer out of range");
                const uint32_t i = l - MOE0;
                K2_[i] = k2; slot_[i] = sl; base_[i] = b; span_[i] = sp; ++got;
                const uint64_t want = 3ull * 12292 + 3ull * 524288 * k2;   // glm_exl3.glsl GLM_SPAN
                if (sp != want) throw std::runtime_error("pack txt: layer " + std::to_string(l) + " span " + std::to_string(sp) + " != shader layout " + std::to_string(want));
                if (k2 != 4 && k2 != 6) throw std::runtime_error("pack txt: unsupported expert K2 " + std::to_string(k2));
            }
        }
        if (got != NMOE) throw std::runtime_error("pack txt: expected 43 expert layers");
        pack_fd_ = ::open((o_.dir + "/" + o_.pack + ".pack").c_str(), O_RDONLY | O_DIRECT);
        if (pack_fd_ < 0) throw std::runtime_error("open pack");
    }
    // one BF16 tensor of a safetensors file into GPU weight memory (header: u64 length + JSON with data_offsets)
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
        const size_t d = h.find("data_offsets", at);
        uint64_t a = 0, b = 0;
        if (d == std::string::npos || std::sscanf(h.c_str() + h.find('[', d), "[%llu,%llu]", (unsigned long long*)&a, (unsigned long long*)&b) != 2)
            throw std::runtime_error("st: offsets of " + name);
        if (b - a != elems * 2) throw std::runtime_error("st: size of " + name);
        const uint64_t addr = walloc(b - a);
        if (::pread(fd, wmap(addr), b - a, off_t(8 + hl + a)) != ssize_t(b - a)) throw std::runtime_error("st read " + name);
        ::close(fd);
        std::fprintf(stderr, "[glm] %s: BF16 from %s (%.0f MB)\n", name.c_str(), path.c_str(), double(b - a) / 1e6);
        return addr;
    }
    static constexpr uint64_t KCHUNK = 128ull << 20;
    uint64_t walloc(uint64_t bytes) {   // S14/S36 allocator: first chunk = the free VRAM carve, later chunks GTT
        const uint64_t align = 256;
        wtotal_ += bytes;
        for (auto& c : wch_) {
            const uint64_t off = (c.top + align - 1) / align * align;
            if (off + bytes <= c.b.size) { c.top = off + bytes; return c.b.addr + off; }
        }
        Chunk c;
        if (wch_.empty() && o_.vram_carve) {   // OFF by default: with weights in the 512 MiB carve, big pools + more GPU buffers
            // left amdgpu (page tables / submission buffers in VRAM) without room -> CS ENOMEM -> VM-list corruption (2026-11-16 x5)
            const uint64_t tot = sysfs_u64("/sys/class/drm/card0/device/mem_info_vram_total");
            const uint64_t use = sysfs_u64("/sys/class/drm/card0/device/mem_info_vram_used");
            // 2026-11-16: the earlier "VRAM full" readings were VRAM leaked by engines that crashed in a corrupted driver, not
            // page tables (fresh boot: 9 MiB used with the engine running). Keep a modest margin.
            const uint64_t margin = 160ull << 20;   // radv puts command-buffer (IB) memory in VRAM: wide prefill needs room
            if (tot > use + margin + bytes && tot - use - margin >= (64ull << 20)) {
                try {
                    c.b = ctx_.create((tot - use - margin) & ~((2ull << 20) - 1), true, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
                    if (!(ctx_.memprops.memoryTypes[c.b.mem_type].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) { ctx_.destroy(c.b); c.b = {}; }
                } catch (const std::exception&) { c.b = {}; }
            }
        }
        if (!c.b.buf) c.b = ctx_.create(std::max<uint64_t>((bytes + 4095) & ~4095ull, KCHUNK), true, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        c.top = bytes;
        wch_.push_back(c);
        return c.b.addr;
    }
    void* wmap(uint64_t addr) {
        for (auto& c : wch_) if (addr >= c.b.addr && addr < c.b.addr + c.b.size) return static_cast<uint8_t*>(c.b.map) + (addr - c.b.addr);
        throw std::runtime_error("wmap");
    }
    uint64_t raw(const std::string& n, const char* want_dtype = nullptr) {
        const TRef& r = ne_.at(n);
        if (want_dtype && r.dtype != want_dtype) throw std::runtime_error(n + ": dtype " + r.dtype + ", expected " + want_dtype);
        const uint64_t a = walloc(r.bytes);
        ne_.read(r, wmap(a));
        return a;
    }
    uint64_t f32of(const std::string& n) {   // any float tensor -> f32 on the GPU
        const TRef& r = ne_.at(n);
        std::vector<uint8_t> b(r.bytes);
        ne_.read(r, b.data());
        const size_t cnt = r.dtype == "F32" ? r.bytes / 4 : r.bytes / 2;
        const uint64_t a = walloc(cnt * 4);
        float* d = static_cast<float*>(wmap(a));
        for (size_t i = 0; i < cnt; ++i) {
            if (r.dtype == "F32") std::memcpy(&d[i], &b[i * 4], 4);
            else if (r.dtype == "BF16") { uint16_t v; std::memcpy(&v, &b[i * 2], 2); d[i] = bf16f(v); }
            else if (r.dtype == "F16") { uint16_t v; std::memcpy(&v, &b[i * 2], 2); d[i] = f16f(v); }
            else throw std::runtime_error("f32of dtype " + r.dtype + " for " + n);
        }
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
        // ds_engine lin6 rule: K-split so narrow outputs fill the GPU (waves = n/32 * ks <= 640, ks | kt/4, ks <= 16)
        while (x.K != 2 && x.ks < 16 && (x.n / 32) * x.ks * 2 <= 640 && (x.k / 16) % (x.ks * 4) == 0) x.ks *= 2;
        x.suh = raw(n + ".suh", "F16"); x.svh = raw(n + ".svh", "F16");
        const uint64_t t = raw(n + ".trellis");
        x.tab = tabbuf_.addr + ttop_;
        static_cast<uint64_t*>(tabbuf_.map)[ttop_ / 8] = t;
        ttop_ += 8;
        return x;
    }
    void load_weights() {
        tabbuf_ = ctx_.create(1 << 16, true, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        for (uint32_t l = 0; l < L; ++l) {
            const std::string p = std::string(P) + "layers." + std::to_string(l) + ".";
            LW& w = lw_[l];
            w.hc_attn_fn = f32of(p + "hc_attn_fn"); w.hc_attn_base = f32of(p + "hc_attn_base"); w.hc_attn_scale = f32of(p + "hc_attn_scale");
            w.hc_ffn_fn = f32of(p + "hc_ffn_fn"); w.hc_ffn_base = f32of(p + "hc_ffn_base"); w.hc_ffn_scale = f32of(p + "hc_ffn_scale");
            w.in_norm = f32of(p + "input_layernorm.weight"); w.post_norm = f32of(p + "post_attention_layernorm.weight");
            const std::string a = p + "self_attn.";
            if (is_dsa(l)) {
                w.qa = linq(a + "q_a_proj", 4); w.qb = linq(a + "q_b_proj", 4); w.kva = linq(a + "kv_a_proj_with_mqa", 4);
                w.o = linq(a + "o_proj", 4);
                w.qa_norm = f32of(a + "q_a_layernorm.weight"); w.kva_norm = f32of(a + "kv_a_layernorm.weight");
                // kv_b_proj [64 * (256 k + 256 v), 512] fp16 -> absorbed decode: q_lat[h] = W_k[h]^T q_nope[h] (W_kbT [h][512][256])
                // and v[h] = W_v[h] o_lat[h] (W_vb [h][256][512], rows as stored)
                const TRef& kb = ne_.at(a + "kv_b_proj.weight");
                if (kb.dtype != "F16" || kb.shape[0] != uint64_t(NH) * (QK + VD) || kb.shape[1] != KVR) throw std::runtime_error("kv_b_proj shape/dtype");
                std::vector<uint16_t> m(kb.bytes / 2);
                ne_.read(kb, m.data());
                w.wkbT = walloc(uint64_t(NH) * KVR * QK * 2); w.wvb = walloc(uint64_t(NH) * VD * KVR * 2);
                uint16_t* kt = static_cast<uint16_t*>(wmap(w.wkbT));
                uint16_t* vb = static_cast<uint16_t*>(wmap(w.wvb));
                for (uint32_t h = 0; h < NH; ++h) {
                    const uint16_t* rk = m.data() + size_t(h) * (QK + VD) * KVR;
                    for (uint32_t d = 0; d < QK; ++d) for (uint32_t c = 0; c < KVR; ++c) kt[(size_t(h) * KVR + c) * QK + d] = rk[size_t(d) * KVR + c];
                    std::memcpy(vb + size_t(h) * VD * KVR, rk + size_t(QK) * KVR, size_t(VD) * KVR * 2);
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
                w.gate_w = raw(m + "gate.weight", "F16");
                const uint64_t b = f32of(m + "gate.e_score_correction_bias");
                rbias_[l].assign(static_cast<const float*>(wmap(b)), static_cast<const float*>(wmap(b)) + E);
                w.sg = linq(m + "shared_experts.gate_proj", 4); w.su = linq(m + "shared_experts.up_proj", 4);
                w.sd = linq(m + "shared_experts.down_proj", 4);
            }
        }
        {   // MTP layer 45: DSA attention + routed MoE (pack layer 45) + eh_proj / enorm / hnorm / shared_head.norm
            const std::string p = std::string(P) + "layers.45.", a = p + "self_attn.";
            LW& w = lw_[MTPL];
            w.in_norm = f32of(p + "input_layernorm.weight"); w.post_norm = f32of(p + "post_attention_layernorm.weight");
            w.qa = linq(a + "q_a_proj", 0); w.qb = linq(a + "q_b_proj", 0); w.kva = linq(a + "kv_a_proj_with_mqa", 0);
            w.o = linq(a + "o_proj", 0);
            w.qa_norm = f32of(a + "q_a_layernorm.weight"); w.kva_norm = f32of(a + "kv_a_layernorm.weight");
            const TRef& kb = ne_.at(a + "kv_b_proj.weight");
            std::vector<uint16_t> m(kb.bytes / 2);
            ne_.read(kb, m.data());
            w.wkbT = walloc(uint64_t(NH) * KVR * QK * 2); w.wvb = walloc(uint64_t(NH) * VD * KVR * 2);
            uint16_t* kt = static_cast<uint16_t*>(wmap(w.wkbT));
            uint16_t* vb = static_cast<uint16_t*>(wmap(w.wvb));
            for (uint32_t h = 0; h < NH; ++h) {
                const uint16_t* rk = m.data() + size_t(h) * (QK + VD) * KVR;
                for (uint32_t d = 0; d < QK; ++d) for (uint32_t c = 0; c < KVR; ++c) kt[(size_t(h) * KVR + c) * QK + d] = rk[size_t(d) * KVR + c];
                std::memcpy(vb + size_t(h) * VD * KVR, rk + size_t(QK) * KVR, size_t(VD) * KVR * 2);
            }
            w.gate_w = raw(p + "mlp.gate.weight", "F16");
            const uint64_t b = f32of(p + "mlp.gate.e_score_correction_bias");
            rbias_[MTPL].assign(static_cast<const float*>(wmap(b)), static_cast<const float*>(wmap(b)) + E);
            mtp_eh_ = linq(p + "eh_proj", 0);
            if (!o_.mtp_eh_st.empty()) mtp_eh16_ = load_st_bf16(o_.mtp_eh_st, p + "eh_proj.weight", uint64_t(HID) * 2 * HID);
            mtp_enorm_ = f32of(p + "enorm.weight"); mtp_hnorm_ = f32of(p + "hnorm.weight");
            mtp_head_norm_ = f32of(p + "shared_head.norm.weight");
        }
        head_ = linq("lm_head", 5);
        w_norm_ = f32of(std::string(P) + "norm.weight");
        std::fprintf(stderr, "[glm] trunk %.2f GiB on the GPU\n", double(wtotal_) / (1ull << 30));
    }
    // every state buffer is touched at creation: GTT pages are populated lazily, and the auto pool is sized from MemAvailable
    vk::Buffer buf(uint64_t floats) {
        vk::Buffer b = ctx_.create(std::max<uint64_t>(floats * 4, 256), true, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        std::memset(b.map, 0, b.size);
        return b;
    }
    vk::Buffer bufc(uint64_t floats) {
        vk::Buffer b = ctx_.create(std::max<uint64_t>(floats * 4, 256), true, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        std::memset(b.map, 0, b.size);
        return b;
    }
    void alloc_state() {
        h_ = buf(HC * HID); h2_ = buf(HC * HID); mixA_ = buf(32); mixF_ = buf(32); mixes_ = buf(32);
        meanw_ = buf(32); for (int c = 0; c < 4; ++c) meanw_.as<float>()[c] = 0.25f;
        hm_ = buf(2 * HID); me_ = buf(HID); mcat_ = buf(2 * HID); mx_ = buf(HID); mx2_ = buf(HID);
        blog2_ = bufc(2ull * VOCAB); vents_ = buf(1024 * 8);   // xmvb entries: uncached control memory
        ksnap_ = buf(uint64_t(NKDA) * KH_ * KD * KD); csnap_ = buf(uint64_t(NKDA) * CONV * 3);   // verify rollback
        for (vk::Buffer* b : {&xa_, &xn_, &xf_, &xfn_, &ao_, &ffo_, &ysum_, &shy_}) *b = buf(HID);
        xt_ = buf(32768); yt_ = buf(VOCAB); logit_ = bufc(VOCAB);
        qkv_ = buf(CONV); convo_ = buf(CONV);
        cstate_ = buf(uint64_t(NKDA) * CONV * 3);
        kstate_ = buf(uint64_t(NKDA) * KH_ * KD * KD);
        std::memset(cstate_.map, 0, cstate_.size); std::memset(kstate_.map, 0, kstate_.size);
        fa_ = buf(KD); ga_ = buf(KD); proj_ = buf(2 * QKV + KH_); kout_ = buf(QKV);
        qa_ = buf(QR); qr_ = buf(QR); q_ = buf(NH * QK); qlat_ = buf(NH * KVR); kv_ = buf(KVR); ob_ = buf(NH * KVR); vout_ = buf(NH * VD);
        latc_ = buf(uint64_t(NDSA + 1) * o_.max_ctx * KVR);   // + the MTP layer's own latent cache (index NDSA)
        idx_ = buf(o_.max_ctx);
        for (uint32_t i = 0; i < o_.max_ctx; ++i) idx_.as<uint32_t>()[i] = 0x40000000u | i;   // every cached latent row
        sink_ = buf(NH); for (uint32_t h = 0; h < NH; ++h) sink_.as<float>()[h] = -INFINITY;   // GLM has no sink: exp(-inf) = 0
        dg_ = buf(DFFN); du_ = buf(DFFN); dh_ = buf(DFFN);
        rlog_ = bufc(E); rlog2_ = bufc(E); shg_ = buf(FFN); shu_ = buf(FFN); shh_ = buf(FFN);
        slots_ = buf(2 * TOPK); wt_ = buf(TOPK);
        ex_xt_ = buf(TOPK * 2 * HID); ex_pre_ = buf(TOPK * 2 * FFN); ex_hd_ = buf(TOPK * FFN); ex_yd_ = buf(TOPK * HID);
        {   // wide prefill batch state: allocated BEFORE the pool is sized (the pool then takes what is left)
            const uint64_t T = o_.prefill_chunk;
            bh_ = buf(T * HC * HID); bh2_ = buf(T * HC * HID);
            bmixes_ = buf(T * 32); bmixA_ = buf(T * 32); bmixF_ = buf(T * 32);
            for (vk::Buffer* b : {&bxa_, &bxn_, &bxf_, &bxfn_, &bao_, &bffo_, &bysum_, &bshy_}) *b = buf(T * HID);
            for (vk::Buffer* b : {&bshg_, &bshu_, &bshh_}) *b = buf(T * FFN);
            for (vk::Buffer* b : {&bdg_, &bdu_, &bdh_}) *b = buf(T * DFFN);
            bxt_ = buf(T * NH * QK); byt_ = buf(std::max<uint64_t>(T * CONV, 2ull * VOCAB));   // + the 2-token verify head   // largest linear input 16384 (DSA o_proj), output 24576 (qkv)
            bents_ = buf(65536 * 4);
            bplist_ = buf(std::max<uint64_t>(T, PB));
            for (uint32_t i = 0; i < std::max<uint64_t>(T, PB); ++i) bplist_.as<uint32_t>()[i] = i;
            bqkv_ = buf(T * CONV); bconv_ = buf(T * CONV); bfa_ = buf(T * KD); bga_ = buf(T * KD); bproj_ = buf(T * PROJ); bkout_ = buf(T * QKV);
            bqa_ = buf(T * QR); bqr_ = buf(T * QR); bq_ = buf(T * NH * QK); bqlat_ = buf(T * NH * KVR); bkv_ = buf(T * KVR);
            bob_ = buf(T * NH * KVR); bvout_ = buf(T * NH * VD); bntab_ = buf(T);
            brlog_ = bufc(T * E); brlog2_ = bufc(T * E);
            pairs_ = buf(PB * 4); ptoks_ = buf(PB * 12); pents_ = buf(PB * 4);
            pxt_ = buf(PB * 2 * HID); ppre_ = buf(PB * 2 * FFN); phd_ = buf(PB * FFN); pyd_ = buf(PB * HID);
            // GTT pages are populated lazily: touch every batch buffer NOW so MemAvailable (and with it the auto pool) counts
            // them; otherwise the first prefill submit finds no memory left ("Not enough memory for command submission")
            for (vk::Buffer* b : {&bh_, &bh2_, &bmixes_, &bmixA_, &bmixF_, &bxa_, &bxn_, &bxf_, &bxfn_, &bao_, &bffo_, &bysum_, &bshy_,
                                  &bshg_, &bshu_, &bshh_, &bdg_, &bdu_, &bdh_, &bxt_, &byt_, &bents_, &bqkv_, &bconv_, &bfa_, &bga_,
                                  &bproj_, &bkout_, &bqa_, &bqr_, &bq_, &bqlat_, &bkv_, &bob_, &bvout_, &bntab_, &brlog_, &pairs_,
                                  &ptoks_, &pents_, &pxt_, &ppre_, &phd_, &pyd_})
                std::memset(b->map, 0, b->size);
            for (uint32_t i = 0; i < std::max<uint64_t>(T, PB); ++i) bplist_.as<uint32_t>()[i] = i;
        }
        // expert slab: two size classes (K2 / K3 layers), slots per class in proportion to the layers of each class
        uint64_t b[2] = {~0ull, 0};
        uint32_t nl[2] = {0, 0};
        for (uint32_t i = 0; i < NMOE; ++i) { b[0] = std::min(b[0], slot_[i]); b[1] = std::max(b[1], slot_[i]); }
        std::vector<uint8_t> lc(NMOE);
        for (uint32_t i = 0; i < NMOE; ++i) { lc[i] = slot_[i] == b[1] && b[1] != b[0]; ++nl[lc[i]]; }
        const double avail_mib = (meminfo_kib("MemAvailable:") - meminfo_kib("CmaFree:")) / 1024.0;
        // GLM's slab is udmabuf imported into amdgpu (not the Qwen hugetlb slab): every slab page also needs GPU page tables
        // and BO validation at each submit, and an ENOMEM there corrupted the driver's VM lists (2026-11-16, reboot needed).
        // Two budgets: RAM (reserve 768 MiB for the kernel) and the GTT aperture (gttsize), keeping GTT_SLACK of it free.
        const double gtt_total = double(sysfs_u64("/sys/class/drm/card0/device/mem_info_gtt_total")) / (1 << 20);
        const double gtt_used = double(sysfs_u64("/sys/class/drm/card0/device/mem_info_gtt_used")) / (1 << 20);
        const double gtt_room = gtt_total > 0 ? gtt_total - gtt_used - GTT_SLACK_MIB : 1e18;
        const double ceil_mib = std::min(avail_mib - o_.pool_floor_mib, gtt_room);
        double pool = o_.pool_mib ? double(o_.pool_mib) : std::min(avail_mib - o_.pool_reserve_mib, gtt_room);
        if (pool > ceil_mib) {
            std::fprintf(stderr, "[glm] pool %.0f MiB exceeds what can be pinned safely (%.0f MiB): clamped\n", pool, ceil_mib);
            pool = ceil_mib;
        }
        std::fprintf(stderr, "[glm] pool %s: %.0f MiB (MemAvailable - CmaFree %.0f MiB, reserve %u; GTT %.0f / %.0f MiB used, room %.0f)\n",
                     o_.pool_mib ? "fixed" : "auto", pool, avail_mib, o_.pool_reserve_mib, gtt_used, gtt_total, gtt_room);
        const uint64_t want = uint64_t(std::max(512.0, pool)) << 20;
        const double f1 = double(nl[1]) / NMOE;
        const uint64_t n = uint64_t(double(want) / (f1 * double(b[1]) + (1 - f1) * double(b[0])));
        const uint64_t n1 = uint64_t(std::llround(f1 * double(n))), n0 = n - n1;
        std::vector<size_t> chunk_lens;
        uint64_t off = 0;
        for (int c = 0; c < 2; ++c) {
            const uint64_t per = (1ull << 30) / b[c], cnt = c ? n1 : n0;
            for (uint64_t s0 = 0; s0 < cnt; s0 += per) {
                const uint64_t k = std::min(per, cnt - s0);
                scfg_.chunks.push_back({off, k * b[c]});
                chunk_lens.push_back(size_t(k * b[c]));
                for (uint64_t j = 0; j < k; ++j) { scfg_.slot_off.push_back(off + j * b[c]); scfg_.slot_chunk.push_back(uint16_t(scfg_.chunks.size() - 1)); }
                off += k * b[c];
            }
        }
        scfg_.layer_class = lc;
        scfg_.n_class0 = uint32_t(n0);
        scfg_.pack_path = o_.dir + "/" + o_.pack + ".pack";
        scfg_.layers = NMOE;
        scfg_.experts = E;
        scfg_.slot_bytes = uint32_t(b[1]);
        scfg_.layer_base.assign(base_, base_ + NMOE);
        scfg_.layer_bytes.resize(NMOE);
        for (uint32_t i = 0; i < NMOE; ++i) scfg_.layer_bytes[i] = uint32_t(slot_[i]);
        scfg_.iopoll = false;
        scfg_.policy = o_.lfu_half_life > 0 ? Policy::LFU : Policy::LRU;
        scfg_.sqpoll_cpu = o_.sqpoll_cpu;
        scfg_.split = o_.read_split;
        for (const auto& [path, mbps] : o_.mirrors) scfg_.mirrors.push_back({path, mbps});
        slab_ = platform::map_udmabuf(off, 1ull << 30, false, &chunk_lens);
        st_ = std::make_unique<ExpertStreamer>(scfg_, slab_.ptr, off);
        if (o_.lfu_half_life > 0) st_->cache().lfu_set_half_life(o_.lfu_half_life);
        if (o_.cyc_beta > 0 && o_.lfu_half_life > 0) st_->cache().set_cycle(o_.cyc_beta);
        if (!o_.tier_dev.empty()) {
            st_->enable_tier(o_.tier_dev, o_.tier_mib << 20, 4, 64, o_.tier_min);
            std::fprintf(stderr, "[glm] low-memory tier on %s\n", o_.tier_dev.c_str());
        }
        for (size_t c = 0; c < slab_.dmabufs.size(); ++c) sch_.push_back(ctx_.import_dmabuf(slab_.dmabufs[c], scfg_.chunks[c].second));
        std::fprintf(stderr, "[glm] expert slab %llu x %.2f MB (K2) + %llu x %.2f MB (K3) = %.2f GiB; KDA state %.0f MiB; VRAM %llu / %llu MiB used\n",
                     (unsigned long long)n0, b[0] / 1e6, (unsigned long long)n1, b[1] / 1e6, double(off) / (1ull << 30),
                     double(kstate_.size) / (1 << 20),
                     (unsigned long long)(sysfs_u64("/sys/class/drm/card0/device/mem_info_vram_used") >> 20),
                     (unsigned long long)(sysfs_u64("/sys/class/drm/card0/device/mem_info_vram_total") >> 20));
    }

    // ---------------- command helpers
    // ---- --prof: GPU timestamps at section ends, accumulated (ds_engine mark/prof_report)
    static constexpr const char* kSec[] = {"hc+norm attn", "kda qkv", "kda rest", "dsa", "hc+norm ffn", "router+shared",
                                           "routed experts", "dense mlp", "head"};
    static constexpr uint32_t NSEC = 9, MAXTS = 1024;
    VkQueryPool qp_ = VK_NULL_HANDLE;
    uint32_t nts_ = 0;
    std::vector<uint32_t> tsec_;
    double sec_ns_[NSEC] = {};
    void mark(VkCommandBuffer cb, uint32_t sec) {
        if (!o_.prof || nts_ >= MAXTS) return;
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp_, nts_++);
        tsec_.push_back(sec);
    }
    VkCommandBuffer begin() {
        auto cb = ctx_.cmd(); vk::Ctx::begin(cb);
        if (o_.prof) {
            if (!qp_) qp_ = ctx_.timestamps(MAXTS);
            vkCmdResetQueryPool(cb, qp_, 0, MAXTS);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp_, 0);
            nts_ = 1; tsec_.assign(1, 0);
        }
        return cb;
    }
    void submit(VkCommandBuffer cb) {
        vk::Ctx::end(cb);
        const auto t0 = std::chrono::steady_clock::now();
        ctx_.run(cb);
        t_gpu += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        ++n_submit;
        eoff_ = 0;   // blin's entry table is consumed by the submitted work
        voff_ = 0;
        if (o_.prof && nts_ > 1) {
            auto ts = ctx_.read_ts(qp_, nts_);
            for (uint32_t i = 1; i < nts_; ++i) sec_ns_[tsec_[i]] += double(ts[i] - ts[i - 1]) * ctx_.ts_period_ns;
        }
        vkFreeCommandBuffers(ctx_.dev, ctx_.pool, 1, &cb);
    }
    void ops(VkCommandBuffer cb, uint32_t op, uint64_t a, uint64_t b, uint64_t c, uint64_t d, uint32_t n, float eps, uint32_t aux,
             uint32_t gx, uint32_t gy = 1) {
        PcOps pc{a, b, c, d, op, n, eps, aux};
        vk::Ctx::dispatch(cb, pOps_, &pc, gx, gy); vk::Ctx::barrier(cb);
    }
    void rms(VkCommandBuffer cb, uint64_t x, uint64_t w, uint64_t y, uint32_t n) { ops(cb, 1, x, w, y, 0, n, EPS, 0, 1); }
    void lin(VkCommandBuffer cb, const Lin& w, uint64_t x, uint64_t y, bool rnd = true) {   // y = bf16(W x) (EXL3)
        PcLin pi{x, w.suh, xt_.addr, 0, 1};
        vk::Ctx::dispatch(cb, pLinIn_, &pi, w.k / 128); vk::Ctx::barrier(cb);
        if (w.ks > 1) {   // K slices write partials [ks][n]; ds_lin_out sums them in order
            PcMv6 pm{w.tab, xt_.addr, yt_.addr, w.k / 16 / w.ks, w.n / 16, 0, 0, w.k / w.ks, 0, w.n, 0};
            vk::Ctx::dispatch(cb, pXmvKs_[w.K], &pm, w.n / (nt4_ ? 64 : 32), 1, w.ks); vk::Ctx::barrier(cb);
        } else {
            PcMv6 pm{w.tab, xt_.addr, yt_.addr, w.k / 16, w.n / 16, 0, 0, 0, 0, 0, 0};
            vk::Ctx::dispatch(cb, pXmvK_[w.K], &pm, w.n / (nt4_ ? 64 : 32), 1, 1); vk::Ctx::barrier(cb);
        }
        PcLin po{yt_.addr, w.svh, y, rnd ? 1u : 0u, w.ks};
        vk::Ctx::dispatch(cb, pLinOut_, &po, w.n / 128); vk::Ctx::barrier(cb);
    }
    // fp16 [N][K] matvec (ds_mv FMT 2); outm 1 = bf16-rounded out (the reference's bf16 linear outputs)
    void mv16(VkCommandBuffer cb, uint64_t w, uint64_t x, uint64_t y, uint32_t K_, uint32_t N_, uint32_t outm, bool bar = true) {
        PcMv pc{w, 0, x, y, K_, 2, outm, 0};
        vk::Ctx::dispatch(cb, pMv_, &pc, N_ / 8); if (bar) vk::Ctx::barrier(cb);
    }
    void hc(VkCommandBuffer cb, uint64_t h, uint64_t fn, uint64_t base, uint64_t scale, uint64_t outp) {
        PcHc p0{h, fn, mixes_.addr, base, scale, outp, 0, EPS, HC_EPS, 20};
        vk::Ctx::dispatch(cb, pHc_, &p0, 24); vk::Ctx::barrier(cb);
        PcHc p1 = p0; p1.pass = 1;
        vk::Ctx::dispatch(cb, pHc_, &p1, 1); vk::Ctx::barrier(cb);
    }

    // mHC unit + collapse + norm: pass 0 (24 WGs), then glm_hcx (pass 1 + op 2 + op 1 in one workgroup). Same values as
    // hc() + ops(2) + rms().
    void hcn(VkCommandBuffer cb, uint64_t h, uint64_t fn, uint64_t base, uint64_t scale, uint64_t mix, uint64_t normw, uint64_t xa, uint64_t xn) {
        PcHc p0{h, fn, mixes_.addr, base, scale, mix, 0, EPS, HC_EPS, 20};
        vk::Ctx::dispatch(cb, pHc_, &p0, 24); vk::Ctx::barrier(cb);
        PcHcx px{mixes_.addr, base, scale, mix, h, normw, xa, xn, HID, EPS, HC_EPS, 20};
        vk::Ctx::dispatch(cb, pHcx_, &px, 1); vk::Ctx::barrier(cb);
    }
    // ---------------- one layer: attention sub-block, ffn input, router + shared expert (MoE layers)
    void recA(VkCommandBuffer& cb, uint32_t l, uint32_t p) {
        const LW& w = lw_[l];
        hcn(cb, h_.addr, w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale, mixA_.addr, w.in_norm, xa_.addr, xn_.addr);
        mark(cb, 0);
        if (is_dsa(l)) { dsa(cb, l, p); mark(cb, 3); } else kda(cb, l);
        ops(cb, 3, h_.addr, ao_.addr, mixA_.addr, h2_.addr, HID, 0, 0, HID / 128, HC);
        hcn(cb, h2_.addr, w.hc_ffn_fn, w.hc_ffn_base, w.hc_ffn_scale, mixF_.addr, w.post_norm, xf_.addr, xfn_.addr);
        mark(cb, 4);
        if (l < MOE0) return;
        mv16(cb, w.gate_w, xfn_.addr, rlog_.addr, HID, E, 0);   // router logits fp32 (moe_router_dtype float32)
        if (o_.prefetch && l + 1 < L) mv16(cb, lw_[l + 1].gate_w, xfn_.addr, rlog2_.addr, HID, E, 0);   // next layer's guess
        lin(cb, w.sg, xfn_.addr, shg_.addr);
        lin(cb, w.su, xfn_.addr, shu_.addr);
        ops(cb, 5, shg_.addr, shu_.addr, shh_.addr, 0, FFN, 0, 0, FFN / 128);
        lin(cb, w.sd, shh_.addr, shy_.addr);
        mark(cb, 5);
    }
    void kda(VkCommandBuffer cb, uint32_t l) {
        const LW& w = lw_[l];
        const uint32_t k = kda_i(l);
        lin(cb, w.qkv, xn_.addr, qkv_.addr);
        mark(cb, 1);
        const uint64_t cs = cstate_.addr + uint64_t(k) * CONV * 3 * 4;
        PcConv pc{qkv_.addr, w.conv_w, cs, convo_.addr, cs, CONV};
        // 2026-11-17: conv, f_a, g_a, b_proj are independent (distinct outputs, inputs written before the last barrier): one
        // barrier for the four, then f_b + g_b under one barrier (was a full drain after each of the 6 dispatches)
        vk::Ctx::dispatch(cb, pConv_, &pc, CONV / 256);
        mv16(cb, w.fa, xn_.addr, fa_.addr, HID, KD, 1, false);
        mv16(cb, w.ga, xn_.addr, ga_.addr, HID, KD, 1, false);
        mv16(cb, w.bp, xn_.addr, proj_.addr + uint64_t(2 * QKV) * 4, HID, KH_, 1);   // proj[16384..] = b_proj(x)
        mv16(cb, w.fb, fa_.addr, proj_.addr, KD, QKV, 1, false);                       // proj[0..8191]   = f_b(f_a(x))
        mv16(cb, w.gb, ga_.addr, proj_.addr + uint64_t(QKV) * 4, KD, QKV, 1);   // proj[8192..]    = g_b(g_a(x))
        const uint64_t ss = kstate_.addr + uint64_t(k) * KH_ * KD * KD * 4;
        PcKda pk{convo_.addr, proj_.addr, ss, w.alog, w.dtb, w.onorm, kout_.addr, ss, EPS};
        vk::Ctx::dispatch(cb, pKda_, &pk, KH_); vk::Ctx::barrier(cb);
        lin(cb, w.o, kout_.addr, ao_.addr);
        mark(cb, 2);
    }
    void dsa(VkCommandBuffer cb, uint32_t l, uint32_t p) {
        const LW& w = lw_[l];
        lin(cb, w.qa, xn_.addr, qa_.addr);
        rms(cb, qa_.addr, w.qa_norm, qr_.addr, QR);
        lin(cb, w.qb, qr_.addr, q_.addr);
        lin(cb, w.kva, xn_.addr, kv_.addr);
        const uint64_t lc = latc_.addr + uint64_t(dsa_i(l)) * o_.max_ctx * KVR * 4;
        rms(cb, kv_.addr, w.kva_norm, lc + uint64_t(p) * KVR * 4, KVR);   // this position's latent (no RoPE: NoPE MLA)
        {   // absorbed query, all 64 heads in one dispatch: q_lat[h] = W_k[h]^T q[h]  (ds_mv FMT 2, per-head weights via pad)
            PcMv pq{w.wkbT, 0, q_.addr, qlat_.addr, QK, 2, 1, KVR, QK, KVR};
            vk::Ctx::dispatch(cb, pMv_, &pq, KVR / 8, NH); vk::Ctx::barrier(cb);
        }
        PcAttn pa{qlat_.addr, lc, lc, idx_.addr, sink_.addr, ob_.addr, p + 1, 1.0f / std::sqrt(float(QK))};
        vk::Ctx::dispatch(cb, pAttn_, &pa, NH); vk::Ctx::barrier(cb);
        {   // v[h] = W_v[h] o_lat[h], all heads in one dispatch
            PcMv pv{w.wvb, 0, ob_.addr, vout_.addr, KVR, 2, 1, VD, KVR, VD};
            vk::Ctx::dispatch(cb, pMv_, &pv, VD / 8, NH); vk::Ctx::barrier(cb);
        }
        lin(cb, w.o, vout_.addr, ao_.addr);
    }

    // 2026-11-17 per-layer cache bias: --bias-map "a-b:v,..." overrides route_bias on layer ranges (MTP layer 45 included)
    std::vector<float> lbias_;
    float lb(uint32_t l) const { return l < lbias_.size() ? lbias_[l] : o_.route_bias; }
    void build_lbias() {
        lbias_.assign(L + 1, o_.route_bias);
        std::string m = o_.bias_map;
        size_t at = 0;
        while (at < m.size()) {
            size_t c = m.find(',', at); if (c == std::string::npos) c = m.size();
            unsigned a = 0, b = 0; float v = 0;
            if (std::sscanf(m.substr(at, c - at).c_str(), "%u-%u:%f", &a, &b, &v) == 3)
                for (unsigned l = a; l <= b && l <= L; ++l) lbias_[l] = v;
            at = c + 1;
        }
        if (!m.empty()) { std::fprintf(stderr, "[glm] per-layer bias:"); for (uint32_t l = MOE0; l <= L; ++l) std::fprintf(stderr, " %.2f", lbias_[l]); std::fputc(10, stderr); }
    }
    // ---------------- one-cb recording + host binding
    static constexpr uint64_t kErr = 0, kMail = 4096, kMailRow = 4096, kNextOff = 1152, kNext2Off = 2304, kSeqOff = 4032;
    static constexpr uint64_t kStage = kMail + uint64_t(L - MOE0) * kMailRow, kStageRow = 512, kFlagOff = 448;
    static constexpr uint64_t kCtlBytes = kStage + uint64_t(L - MOE0) * kStageRow;
    uint64_t mail(uint32_t li) const { return kMail + uint64_t(li) * kMailRow; }
    uint64_t stage(uint32_t li) const { return kStage + uint64_t(li) * kStageRow; }
    volatile uint32_t* ctlw(uint64_t off) { return reinterpret_cast<volatile uint32_t*>(ctlp_ + off); }
    vk::Buffer ctl_, par_, ntab1_, kvn_;
    uint8_t* ctlp_ = nullptr;
    VkCommandBuffer tok_cb_ = VK_NULL_HANDLE;
    VkFence tok_fence_ = VK_NULL_HANDLE;
    vk::Pipeline pGate_, pRowput_, pStore_, pHcx_;
    void gate(VkCommandBuffer cb, uint64_t flag, uint64_t s0, uint64_t d0, uint32_t n0, uint64_t s1, uint64_t d1, uint32_t n1) {
        const uint64_t c = ctl_.addr;
        PcGate g{c + flag, c + kErr, c + s0, d0, c + s1, d1, 0, 0, n0, n1, 0, 1, 0, 0, 0, 0};
        vk::Ctx::dispatch(cb, pGate_, &g, 1); vk::Ctx::barrier(cb);
    }
    void store(VkCommandBuffer cb, uint64_t off, uint32_t val) {
        fullbar(cb);
        PcStore st{ctl_.addr + off, val, 0};
        vk::Ctx::dispatch(cb, pStore_, &st, 1); vk::Ctx::barrier(cb);
    }
    // the DSA block with the position read from par_ / ntab1_ (the command buffer is recorded once)
    void dsa_oc(VkCommandBuffer cb, uint32_t l) {
        const LW& w = lw_[l];
        lin(cb, w.qa, xn_.addr, qa_.addr);
        rms(cb, qa_.addr, w.qa_norm, qr_.addr, QR);
        lin(cb, w.qb, qr_.addr, q_.addr);
        lin(cb, w.kva, xn_.addr, kv_.addr);
        const uint64_t lc = latc_.addr + uint64_t(dsa_i(l)) * o_.max_ctx * KVR * 4;
        rms(cb, kv_.addr, w.kva_norm, kvn_.addr, KVR);
        PcRowput rp{kvn_.addr, lc, par_.addr, KVR, KVR * 4};
        vk::Ctx::dispatch(cb, pRowput_, &rp, KVR / 256); vk::Ctx::barrier(cb);
        PcMv pq{w.wkbT, 0, q_.addr, qlat_.addr, QK, 2, 1, KVR, QK, KVR};
        vk::Ctx::dispatch(cb, pMv_, &pq, KVR / 8, NH); vk::Ctx::barrier(cb);
        PcAttn pa{qlat_.addr, lc, lc, idx_.addr, sink_.addr, ob_.addr, 0, 1.0f / std::sqrt(float(QK)), 0, ntab1_.addr, 0, 0};
        vk::Ctx::dispatch(cb, pAttn_, &pa, NH); vk::Ctx::barrier(cb);
        PcMv pv{w.wvb, 0, ob_.addr, vout_.addr, KVR, 2, 1, VD, KVR, VD};
        vk::Ctx::dispatch(cb, pMv_, &pv, VD / 8, NH); vk::Ctx::barrier(cb);
        lin(cb, w.o, vout_.addr, ao_.addr);
    }
    void record_tok_cb() {
        ctl_ = ctx_.create_uncached(kCtlBytes);
        ctlp_ = static_cast<uint8_t*>(ctl_.map);
        std::memset(ctlp_, 0, kCtlBytes);
        par_ = buf(64); ntab1_ = buf(64); kvn_ = buf(KVR);
        const std::string& sd = o_.shaders;
        pGate_ = ctx_.pipeline(sd + "/gate.spv", sizeof(PcGate), 64);
        pRowput_ = ctx_.pipeline(sd + "/glm_rowput.spv", sizeof(PcRowput), 0);
        pStore_ = ctx_.pipeline(sd + "/glm_store.spv", sizeof(PcStore), 0);
        tok_fence_ = ctx_.fence();
        VkCommandBuffer cb = ctx_.cmd();
        vk::Ctx::begin(cb, false);
        auto dense = [&](uint32_t l) {
            const LW& w = lw_[l];
            lin(cb, w.mg, xfn_.addr, dg_.addr);
            lin(cb, w.mu, xfn_.addr, du_.addr);
            ops(cb, 5, dg_.addr, du_.addr, dh_.addr, 0, DFFN, 0, 0, DFFN / 128);
            lin(cb, w.md, dh_.addr, ffo_.addr);
            ops(cb, 3, h2_.addr, ffo_.addr, mixF_.addr, h_.addr, HID, 0, 0, HID / 128, HC);
        };
        for (uint32_t l = 0; l < L; ++l) {
            const LW& w = lw_[l];
            hcn(cb, h_.addr, w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale, mixA_.addr, w.in_norm, xa_.addr, xn_.addr);
            if (is_dsa(l)) dsa_oc(cb, l); else kda(cb, l);
            ops(cb, 3, h_.addr, ao_.addr, mixA_.addr, h2_.addr, HID, 0, 0, HID / 128, HC);
            hcn(cb, h2_.addr, w.hc_ffn_fn, w.hc_ffn_base, w.hc_ffn_scale, mixF_.addr, w.post_norm, xf_.addr, xfn_.addr);
            if (l < MOE0) { dense(l); continue; }
            const uint32_t li = l - MOE0;
            mv16(cb, w.gate_w, xfn_.addr, ctl_.addr + mail(li), HID, E, 0, !(o_.prefetch && l + 1 < L));  // mailbox: logits
            const bool pf2 = o_.prefetch && o_.pf_depth >= 2 && l + 2 < L;
            if (o_.prefetch && l + 1 < L) mv16(cb, lw_[l + 1].gate_w, xfn_.addr, ctl_.addr + mail(li) + kNextOff, HID, E, 0, !pf2);
            if (pf2) mv16(cb, lw_[l + 2].gate_w, xfn_.addr, ctl_.addr + mail(li) + kNext2Off, HID, E, 0);
            store(cb, mail(li) + kSeqOff, 1);                                                            // publish
            lin(cb, w.sg, xfn_.addr, shg_.addr);                                                          // shared expert while
            lin(cb, w.su, xfn_.addr, shu_.addr);                                                          // the host binds
            ops(cb, 5, shg_.addr, shu_.addr, shh_.addr, 0, FFN, 0, 0, FFN / 128);
            lin(cb, w.sd, shh_.addr, shy_.addr);
            gate(cb, stage(li) + kFlagOff, stage(li), slots_.addr, 2 * TOPK, stage(li) + 128, wt_.addr, TOPK);
            recB(cb, l);
        }
        ops(cb, 2, h_.addr, meanw_.addr, hm_.addr, 0, HID, 0, 0, HID / 128);
        rms(cb, hm_.addr, w_norm_, xn_.addr, HID);
        lin(cb, head_, xn_.addr, logit_.addr, false);
        vk::Ctx::end(cb);
        tok_cb_ = cb;
        std::fprintf(stderr, "[glm] one command buffer per token: %u gates, control block %llu KiB\n", L - MOE0,
                     (unsigned long long)(kCtlBytes >> 10));
    }
    // host routing + residency for layer l from its mailbox logits (same rules as route_and_load); slot addresses / weights
    // out, the slots stay pinned in `pins` until the GPU has run them
    void bind(uint32_t l, const float* lg, const float* lg2, uint64_t* sa, float* wt, std::vector<SlotId>& pins, const float* lg3 = nullptr) {
        const uint32_t li = l - MOE0;
        st_->cache().set_layer(li);
        float s[E], sel[E];
        for (uint32_t e = 0; e < E; ++e) {
            s[e] = 1.0f / (1.0f + std::exp(-lg[e]));
            sel[e] = s[e] + rbias_[l][e];
            if (lb(l) > 0 && st_->cache().find(li, e) != kNoSlot) sel[e] += lb(l);
        }
        uint32_t idx[TOPK];
        bool used[E] = {};
        for (uint32_t k = 0; k < TOPK; ++k) {
            uint32_t b = 0; float bv = -INFINITY;
            for (uint32_t e = 0; e < E; ++e) { const float v_ = k < o_.route_protect ? s[e] + rbias_[l][e] : sel[e]; if (!used[e] && v_ > bv) { bv = v_; b = e; } }
            used[b] = true; idx[k] = b;
        }
        float tot = 0;
        for (uint32_t k = 0; k < TOPK; ++k) tot += s[idx[k]];
        for (uint32_t k = 0; k < TOPK; ++k) wt[k] = s[idx[k]] / (tot + 1e-20f) * ROUTE_SCALE;
        SlotId sl[TOPK];
        bool skip[TOPK];
        for (uint32_t k = 0; k < TOPK; ++k) skip[k] = wt[k] < o_.skip_w;   // dynamic top-k: no read, no compute
        for (int pass = 0; pass < 2; ++pass)   // resident first (pin), then misses: a miss never evicts this layer's own pick
            for (uint32_t k = 0; k < TOPK; ++k) {
                if (skip[k]) continue;
                const bool present = st_->cache().find(li, idx[k]) != kNoSlot;
                if (present != (pass == 0)) continue;
                auto r = st_->request(li, idx[k]);
                while (r.slot == kNoSlot) { st_->submit(); st_->reap(true); r = st_->request(li, idx[k]); }
                st_->cache().pin(r.slot);
                pins.push_back(r.slot);
                sl[k] = r.slot;
                if (r.hit) ++hits; else ++misses;
            }
        st_->submit();
        if (lg2) {   // the next layer's predicted experts, behind this layer's demand reads
            std::pair<float, uint32_t> c[E];
            for (uint32_t e = 0; e < E; ++e) {
                float v = 1.0f / (1.0f + std::exp(-lg2[e])) + rbias_[l + 1][e];
                if (lb(l + 1) > 0 && st_->cache().find(li + 1, e) != kNoSlot) v += lb(l + 1);
                c[e] = {v, e};
            }
            const uint32_t np = std::min(o_.prefetch, TOPK);
            std::partial_sort(c, c + np, c + E, [](auto& a, auto& b) { return a.first > b.first; });
            for (uint32_t k = 0; k < np; ++k) { const auto r = st_->request(li + 1, c[k].second, false, true); if (r.slot != kNoSlot && !r.hit) ++pf_issued; }
            st_->submit();
        }
        if (lg3) {   // two layers ahead (cross-layer gate prediction from this layer's ffn input), behind everything above
            std::pair<float, uint32_t> c[E];
            for (uint32_t e = 0; e < E; ++e) {
                float v = 1.0f / (1.0f + std::exp(-lg3[e])) + rbias_[l + 2][e];
                if (lb(l + 2) > 0 && st_->cache().find(li + 2, e) != kNoSlot) v += lb(l + 2);
                c[e] = {v, e};
            }
            const uint32_t np = std::min(o_.pf2, TOPK);
            std::partial_sort(c, c + np, c + E, [](auto& a, auto& b) { return a.first > b.first; });
            for (uint32_t k = 0; k < np; ++k) { const auto r = st_->request(li + 2, c[k].second, false, true); if (r.slot != kNoSlot && !r.hit) ++pf_issued; }
            st_->submit();
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t k = 0; k < TOPK; ++k)
            while (!skip[k] && !st_->cache().ready(sl[k])) {
                st_->reap(true);
                if (!st_->cache().ready(sl[k]) && st_->cache().state(sl[k]) != SlotState::InFlight) {
                    auto r = st_->request(li, idx[k]);
                    while (r.slot == kNoSlot) { st_->submit(); st_->reap(true); r = st_->request(li, idx[k]); }
                    st_->cache().pin(r.slot); pins.push_back(r.slot); sl[k] = r.slot; st_->submit();
                }
            }
        t_io += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (uint32_t k = 0; k < TOPK; ++k) { sa[k] = skip[k] ? 0 : slot_addr(sl[k]); if (skip[k]) ++skipped; }
    }

    // ---------------- 2026-11-17: MTP verify as ONE command buffer (flash_engine S18 stage C, specialized for GLM T = 2)
    // Recorded once like record_tok_cb(): per MoE layer the GPU writes both tokens' router logits + next-layer guesses to a
    // mailbox (GPU-uncached control memory) and publishes a sequence word, runs the shared expert, then a gate waits for the
    // host's per-layer tables (xmvb entries of the union, the 16 (token, k) pairs, the per-token pair lists), copies them into
    // fixed buffers and runs moe2's kernels with fixed grids (16 entries / 16 pairs; zero slots are skipped by xmvb). The
    // host routes both tokens with moe2's rule (earlier picks count as resident), loads the union and prefetches both
    // tokens' layer l+1 guesses while the GPU is busy: one submit per verify pass instead of 43.
    static constexpr uint64_t kVMail = 4096, kVMailRow = 8192, kVSeq = 4608;                 // logits t0 @0 t1 @1152, guesses @2304 / 3456
    static constexpr uint64_t kVStage = kVMail + uint64_t(L - MOE0) * kVMailRow, kVStageRow = 2048, kVFlag = 1024;   // ents @0, pairs @512, toks @768
    static constexpr uint64_t kVBytes = kVStage + uint64_t(L - MOE0) * kVStageRow;
    uint64_t vmail(uint32_t li) const { return kVMail + uint64_t(li) * kVMailRow; }
    uint64_t vstage(uint32_t li) const { return kVStage + uint64_t(li) * kVStageRow; }
    volatile uint32_t* vctlw(uint64_t off) { return reinterpret_cast<volatile uint32_t*>(vctlp_ + off); }
    vk::Buffer vctl_, vfix_, vents_oc_, bkvn2_;
    uint8_t* vctlp_ = nullptr;
    VkCommandBuffer v2_cb_ = VK_NULL_HANDLE;
    VkFence v2_fence_ = VK_NULL_HANDLE;
    void store_abs(VkCommandBuffer cb, uint64_t addr, uint32_t val) {
        fullbar(cb);
        PcStore st{addr, val, 0};
        vk::Ctx::dispatch(cb, pStore_, &st, 1); vk::Ctx::barrier(cb);
    }
    // DSA block of verify with the positions read from par_ (latent rows p, p + 1 via rowput) and bntab_
    void dsa2_oc(VkCommandBuffer cb, uint32_t l) {
        const LW& w = lw_[l];
        blin2(cb, w.qa, bxn_.addr, HID, bqa_.addr, QR);
        opsb(cb, 1, bqa_.addr, QR, w.qa_norm, 0, bqr_.addr, QR, 0, 0, QR, EPS, 0, 1, 1, 2);
        blin2(cb, w.qb, bqr_.addr, QR, bq_.addr, NH * QK);
        blin2(cb, w.kva, bxn_.addr, HID, bkv_.addr, KVR);
        const uint64_t lc = latc_.addr + uint64_t(dsa_i(l)) * o_.max_ctx * KVR * 4;
        opsb(cb, 1, bkv_.addr, KVR, w.kva_norm, 0, bkvn2_.addr, KVR, 0, 0, KVR, EPS, 0, 1, 1, 2);
        PcRowput rp{bkvn2_.addr, lc, par_.addr, 2 * KVR, KVR * 4};   // rows p and p + 1 are contiguous
        vk::Ctx::dispatch(cb, pRowput_, &rp, 2 * KVR / 256); vk::Ctx::barrier(cb);
        for (uint32_t t = 0; t < 2; ++t) {
            PcMv pq{w.wkbT, 0, bq_.addr + uint64_t(t) * NH * QK * 4, bqlat_.addr + uint64_t(t) * NH * KVR * 4, QK, 2, 1, KVR, QK, KVR};
            vk::Ctx::dispatch(cb, pMv_, &pq, KVR / 8, NH); vk::Ctx::barrier(cb);
        }
        PcAttn pa{bqlat_.addr, lc, lc, idx_.addr, sink_.addr, bob_.addr, 0, 1.0f / std::sqrt(float(QK)), 0, bntab_.addr, 0, 0};
        vk::Ctx::dispatch(cb, pAttn_, &pa, NH, 2); vk::Ctx::barrier(cb);
        for (uint32_t t = 0; t < 2; ++t) {
            PcMv pv{w.wvb, 0, bob_.addr + uint64_t(t) * NH * KVR * 4, bvout_.addr + uint64_t(t) * NH * VD * 4, KVR, 2, 1, VD, KVR, VD};
            vk::Ctx::dispatch(cb, pMv_, &pv, VD / 8, NH); vk::Ctx::barrier(cb);
        }
        blin2(cb, w.o, bvout_.addr, NH * VD, bao_.addr, HID);
    }
    // moe2's kernels on fixed tables (entries at E, pairs at Pp, per-token lists at Tk), fixed grids
    void rec_moe2(VkCommandBuffer cb, uint32_t l, uint64_t Ea, uint64_t Pp, uint64_t Tk) {
        const uint32_t li = l - MOE0;
        const int kv = K2_[li] == 6 ? 1 : 0;
        const uint32_t TB = 524288u * K2_[li], HDR = 12292u, D_TR = HDR, G_TR = HDR + TB + HDR, U_TR = G_TR + TB + HDR;
        fullbar(cb);
        vkCmdFillBuffer(cb, bysum_.buf, 0, uint64_t(2) * HID * 4, 0);
        fullbar(cb);
        PcMoeB m0{bxfn_.addr, pxt_.addr, 0, Pp, 0, 0, 0};
        vk::Ctx::dispatch(cb, pMoeB_[kv], &m0, HID / 128, 2, 2 * TOPK); vk::Ctx::barrier(cb);
        PcXb gu{Ea, pxt_.addr, ppre_.addr, HID / 16, FFN / 16, G_TR, U_TR, 2 * HID, HID, 2 * FFN, FFN, 0, 0};
        vk::Ctx::dispatch(cb, pXb_[K2_[li] / 2], &gu, FFN / 32, 2, 2 * TOPK); vk::Ctx::barrier(cb);
        PcMoeB m1{ppre_.addr, phd_.addr, 0, Pp, 0, 1, 0};
        vk::Ctx::dispatch(cb, pMoeB_[kv], &m1, FFN / 128, 2 * TOPK); vk::Ctx::barrier(cb);
        PcXb dn{Ea, phd_.addr, pyd_.addr, FFN / 16, HID / 16, D_TR, D_TR, FFN, 0, HID, 0, 0, 0};
        vk::Ctx::dispatch(cb, pXb_[K2_[li] / 2], &dn, HID / 32, 1, 2 * TOPK); vk::Ctx::barrier(cb);
        PcMoeB m2{pyd_.addr, bysum_.addr, 0, Pp, Tk, 2, 0};
        vk::Ctx::dispatch(cb, pMoeB_[kv], &m2, HID / 128, 2); vk::Ctx::barrier(cb);
    }
    void record_v2_cb() {
        vctl_ = ctx_.create_uncached(kVBytes);
        vctlp_ = static_cast<uint8_t*>(vctl_.map);
        std::memset(vctlp_, 0, kVBytes);
        vfix_ = buf(256); bkvn2_ = buf(2 * KVR);
        vents_oc_ = buf(1024 * 8);
        std::swap(vents_, vents_oc_);   // the recorded trunk entries live in their own region (vent() writes at record time)
        const uint32_t voff_saved = voff_;
        voff_ = 0;
        v2_fence_ = ctx_.fence();
        VkCommandBuffer cb = ctx_.cmd();
        vk::Ctx::begin(cb, false);
        const uint32_t HS = HC * HID;
        const uint64_t c = vctl_.addr;
        for (uint32_t l = 0; l < L; ++l) {
            const LW& w = lw_[l];
            hcb(cb, bh_.addr, w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale, bmixA_.addr, 2);
            opsb(cb, 2, bh_.addr, HS, bmixA_.addr, 32, bxa_.addr, HID, 0, 0, HID, 0, 0, HID / 128, 1, 2);
            opsb(cb, 1, bxa_.addr, HID, w.in_norm, 0, bxn_.addr, HID, 0, 0, HID, EPS, 0, 1, 1, 2);
            if (is_dsa(l)) dsa2_oc(cb, l); else kda2(cb, l);
            opsb(cb, 3, bh_.addr, HS, bao_.addr, HID, bmixA_.addr, 32, bh2_.addr, HS, HID, 0, 0, HID / 128, HC, 2);
            hcb(cb, bh2_.addr, w.hc_ffn_fn, w.hc_ffn_base, w.hc_ffn_scale, bmixF_.addr, 2);
            opsb(cb, 2, bh2_.addr, HS, bmixF_.addr, 32, bxf_.addr, HID, 0, 0, HID, 0, 0, HID / 128, 1, 2);
            opsb(cb, 1, bxf_.addr, HID, w.post_norm, 0, bxfn_.addr, HID, 0, 0, HID, EPS, 0, 1, 1, 2);
            if (l < MOE0) {
                blin2(cb, w.mg, bxfn_.addr, HID, bdg_.addr, DFFN);
                blin2(cb, w.mu, bxfn_.addr, HID, bdu_.addr, DFFN);
                flat(cb, 5, bdg_.addr, bdu_.addr, bdh_.addr, 2 * DFFN);
                blin2(cb, w.md, bdh_.addr, DFFN, bffo_.addr, HID);
                opsb(cb, 3, bh2_.addr, HS, bffo_.addr, HID, bmixF_.addr, 32, bh_.addr, HS, HID, 0, 0, HID / 128, HC, 2);
                continue;
            }
            const uint32_t li = l - MOE0;
            mvb16(cb, w.gate_w, bxfn_.addr, HID, c + vmail(li), E, HID, E, 0, 2);                       // mailbox: both logits
            if (o_.prefetch && l + 1 < L) mvb16(cb, lw_[l + 1].gate_w, bxfn_.addr, HID, c + vmail(li) + 2 * E * 4, E, HID, E, 0, 2);
            store_abs(cb, c + vmail(li) + kVSeq, 1);                                                      // publish
            blin2(cb, w.sg, bxfn_.addr, HID, bshg_.addr, FFN);                                            // shared expert while
            blin2(cb, w.su, bxfn_.addr, HID, bshu_.addr, FFN);                                            // the host binds
            flat(cb, 5, bshg_.addr, bshu_.addr, bshh_.addr, 2 * FFN);
            blin2(cb, w.sd, bshh_.addr, FFN, bshy_.addr, HID);
            {   // gate: the host's tables for this layer -> the fixed tables
                const uint64_t st = vstage(li);
                PcGate g{c + st + kVFlag, c, c + st, vfix_.addr, c + st + 512, vfix_.addr + 512, c + st + 768, vfix_.addr + 768,
                         128, 64, 24, 1, 0, 0, 0, 0};
                vk::Ctx::dispatch(cb, pGate_, &g, 1); vk::Ctx::barrier(cb);
            }
            rec_moe2(cb, l, vfix_.addr, vfix_.addr + 512, vfix_.addr + 768);
            flat(cb, 8, bysum_.addr, bshy_.addr, bffo_.addr, 2 * HID);
            opsb(cb, 3, bh2_.addr, HS, bffo_.addr, HID, bmixF_.addr, 32, bh_.addr, HS, HID, 0, 0, HID / 128, HC, 2);
        }
        opsb(cb, 2, bh_.addr, HS, meanw_.addr, 0, hm_.addr, HID, 0, 0, HID, 0, 0, HID / 128, 1, 2);   // hm_[0], hm_[1]
        opsb(cb, 1, hm_.addr, HID, w_norm_, 0, bxn_.addr, HID, 0, 0, HID, EPS, 0, 1, 1, 2);
        blin2(cb, head_, bxn_.addr, HID, blog2_.addr, VOCAB, false);
        vk::Ctx::end(cb);
        v2_cb_ = cb;
        std::swap(vents_, vents_oc_);
        voff_ = voff_saved;
        std::fprintf(stderr, "[glm] MTP verify: one command buffer per 2-token pass (%u gates)\n", L - MOE0);
    }
    // host half of moe2 for the one-cb verify: route both tokens of layer l from rl[2][E] (moe2's rule), load the union
    // (pinned into `pins`), prefetch both tokens' layer l+1 guesses g2[2][E], then write the tables into stage row `st`
    void bind2(uint32_t l, const float* rl, const float* g2, uint8_t* st, std::vector<SlotId>& pins) {
        const uint32_t li = l - MOE0;
        st_->cache().set_layer(li);
        std::vector<std::pair<uint32_t, float>> per[E];
        bool vres[E];
        for (uint32_t e = 0; e < E; ++e) vres[e] = lb(l) > 0 && st_->cache().find(li, e) != kNoSlot;
        for (uint32_t t = 0; t < 2; ++t) {
            float s[E], sel[E];
            for (uint32_t e = 0; e < E; ++e) {
                s[e] = 1.0f / (1.0f + std::exp(-rl[size_t(t) * E + e]));
                sel[e] = s[e] + rbias_[l][e] + (vres[e] ? lb(l) : 0.f);
            }
            uint32_t idx[TOPK]; bool used[E] = {}; float tot = 0;
            for (uint32_t k = 0; k < TOPK; ++k) {
                uint32_t b = 0; float bv = -INFINITY;
                for (uint32_t e = 0; e < E; ++e) { const float v_ = k < o_.route_protect ? s[e] + rbias_[l][e] : sel[e]; if (!used[e] && v_ > bv) { bv = v_; b = e; } }
                used[b] = true; idx[k] = b; tot += s[b];
            }
            for (uint32_t k = 0; k < TOPK; ++k) { per[idx[k]].push_back({t, s[idx[k]] / (tot + 1e-20f) * ROUTE_SCALE}); vres[idx[k]] = lb(l) > 0; }
        }
        uint32_t U[2 * TOPK], nu = 0;
        for (uint32_t e = 0; e < E; ++e) if (!per[e].empty()) U[nu++] = e;
        SlotId sl[2 * TOPK];
        for (int pass = 0; pass < 2; ++pass)   // resident first (pin), then misses
            for (uint32_t i = 0; i < nu; ++i) {
                const bool present = st_->cache().find(li, U[i]) != kNoSlot;
                if (present != (pass == 0)) continue;
                auto r = st_->request(li, U[i]);
                while (r.slot == kNoSlot) { st_->submit(); st_->reap(true); r = st_->request(li, U[i]); }
                st_->cache().pin(r.slot);
                pins.push_back(r.slot);
                sl[i] = r.slot;
                if (r.hit) ++hits; else ++misses;
            }
        st_->submit();
        if (g2) {   // both tokens' next-layer guesses, behind the demand reads
            for (uint32_t t = 0; t < 2; ++t) {
                std::pair<float, uint32_t> c[E];
                for (uint32_t e = 0; e < E; ++e) {
                    float v = 1.0f / (1.0f + std::exp(-g2[size_t(t) * E + e])) + rbias_[l + 1][e];
                    if (lb(l + 1) > 0 && st_->cache().find(li + 1, e) != kNoSlot) v += lb(l + 1);
                    c[e] = {v, e};
                }
                const uint32_t np2 = std::min(o_.prefetch, TOPK);
                std::partial_sort(c, c + np2, c + E, [](auto& a, auto& b) { return a.first > b.first; });
                for (uint32_t k = 0; k < np2; ++k) { const auto r = st_->request(li + 1, c[k].second, false, true); if (r.slot != kNoSlot && !r.hit) ++pf_issued; }
            }
            st_->submit();
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < nu; ++i)
            while (!st_->cache().ready(sl[i])) {
                st_->reap(true);
                if (!st_->cache().ready(sl[i]) && st_->cache().state(sl[i]) != SlotState::InFlight) {
                    auto r = st_->request(li, U[i]);
                    while (r.slot == kNoSlot) { st_->submit(); st_->reap(true); r = st_->request(li, U[i]); }
                    st_->cache().pin(r.slot); pins.push_back(r.slot); sl[i] = r.slot; st_->submit();
                }
            }
        t_io += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        // tables (moe2's layout): entries [16 x 32 B] zero-padded, pairs [16 x 16 B], per-token lists [2 x 12 u32]
        std::memset(st, 0, 1024);
        PairE* pt = reinterpret_cast<PairE*>(st + 512);
        uint32_t np = 0;
        for (uint32_t i = 0; i < nu; ++i) {
            const uint64_t sa = slot_addr(sl[i]);
            uint32_t tk[4] = {0, 0, 0, 0}, n = 0;
            for (auto& [t, wt] : per[U[i]]) { pt[np] = {sa, t, wt}; tk[n++] = np++; }
            uint8_t* b = st + uint64_t(i) * 32;
            std::memcpy(b, &sa, 8); std::memcpy(b + 8, &n, 4); std::memcpy(b + 12, tk, 16);
        }
        uint32_t* tkb = reinterpret_cast<uint32_t*>(st + 768);
        for (uint32_t t = 0; t < 2; ++t) { tkb[t * 12] = t; tkb[t * 12 + 1] = 0; }
        for (uint32_t q = 0; q < np; ++q) { uint32_t* z = tkb + pt[q].token * 12; z[2 + z[1]++] = q; }
    }
    void step2_onecb(int64_t t0, int64_t t1, uint32_t p, std::vector<float>& lg0, std::vector<float>& lg1) {
        {
            const TRef& er = ne_.at(std::string(P) + "embed_tokens.weight");
            std::vector<uint16_t> row(HID);
            float* h = bh_.as<float>();
            const int64_t tk[2] = {t0, t1};
            for (uint32_t t = 0; t < 2; ++t) {
                if (::pread(ne_.fd, row.data(), HID * 2, off_t(er.off + uint64_t(tk[t]) * HID * 2)) != ssize_t(HID * 2)) throw std::runtime_error("embed");
                for (uint32_t c = 0; c < HC; ++c) for (uint32_t d = 0; d < HID; ++d) h[(size_t(t) * HC + c) * HID + d] = bf16f(row[d]);
                bntab_.as<uint32_t>()[t] = p + t + 1;
            }
        }
        par_.as<uint32_t>()[0] = p;
        *vctlw(0) = 0;
        for (uint32_t li = 0; li < L - MOE0; ++li) { *vctlw(vmail(li) + kVSeq) = 0; *vctlw(vstage(li) + kVFlag) = 0; }
        __builtin_ia32_sfence();
        st_->cache().tick();
        st_->cache().decode_mode(true);
        if (!o_.tier_dev.empty()) st_->tier_admit_enable(true);
        const auto tg = std::chrono::steady_clock::now();
        ctx_.submit(v2_cb_, v2_fence_);
        std::vector<SlotId> pins;
        static thread_local std::vector<float> rl(2 * E), g2(2 * E);
        for (uint32_t l = MOE0; l < L; ++l) {
            const uint32_t li = l - MOE0;
            for (uint32_t n = 1; *vctlw(vmail(li) + kVSeq) == 0; ++n) {
                st_->reap(false);
                if ((n & 0xFFFF) == 0 && vkGetFenceStatus(ctx_.dev, v2_fence_) == VK_SUCCESS)
                    throw std::runtime_error("verify one-cb: the GPU finished without publishing layer " + std::to_string(l));
                __builtin_ia32_pause();
            }
            for (SlotId x : pins) st_->cache().unpin(x);   // the mailbox of l means layer l-1's experts ran
            pins.clear();
            std::memcpy(rl.data(), vctlp_ + vmail(li), 2 * E * 4);
            const bool pf = o_.prefetch && l + 1 < L;
            if (pf) std::memcpy(g2.data(), vctlp_ + vmail(li) + 2 * E * 4, 2 * E * 4);
            bind2(l, rl.data(), pf ? g2.data() : nullptr, vctlp_ + vstage(li), pins);
            __builtin_ia32_sfence();
            *vctlw(vstage(li) + kVFlag) = 1;
        }
        ctx_.wait(v2_fence_);
        t_gpu += std::chrono::duration<double>(std::chrono::steady_clock::now() - tg).count();
        for (SlotId x : pins) st_->cache().unpin(x);
        if (*vctlw(0)) throw std::runtime_error("verify one-cb: GPU gate timed out");
        ++n_submit;
        const float* lg = blog2_.as<float>();
        lg0.assign(lg, lg + VOCAB);
        lg1.assign(lg + VOCAB, lg + 2ull * VOCAB);
    }

    // ---------------- MTP verify helpers (2 tokens, decode kernels with NB=2)
    struct alignas(8) PcXb { uint64_t ents, xin, out; uint32_t kt, nt, tr0, tr1, xs_e, xs_m, os_e, os_m, tstride, pad; };
    uint32_t voff_ = 0;   // entries used in vents_ (32 B each) since the last submit
    std::vector<SlotId> pins2_;   // verify: expert slots pinned until the submit that runs them
    uint64_t vent(uint64_t slot, uint32_t n, const uint32_t* tk) {   // one exl3_xmvb entry: slot | n | tk[4]
        uint8_t* b = vents_.as<uint8_t>() + uint64_t(voff_) * 32;
        std::memcpy(b, &slot, 8); std::memcpy(b + 8, &n, 4);
        for (uint32_t c = 0; c < 4; ++c) { const uint32_t v = c < n ? tk[c] : 0; std::memcpy(b + 12 + 4 * c, &v, 4); }
        return vents_.addr + uint64_t(voff_++) * 32;
    }
    // 2 rows of x (stride xs) -> 2 rows of y (stride ys): the pair index k = token (x at k*xs_e, out at k*os_e)
    void blin2(VkCommandBuffer cb, const Lin& w, uint64_t x, uint32_t xs, uint64_t y, uint32_t ys, bool rnd = true) {
        PcLin pi{x, w.suh, bxt_.addr, 0, 1, xs, w.k};
        vk::Ctx::dispatch(cb, pLinIn_, &pi, w.k / 128, 2); vk::Ctx::barrier(cb);
        const uint32_t tk[2] = {0u, 1u};
        PcXb xb{vent(trellis_of(w), 2, tk), bxt_.addr, byt_.addr, w.k / 16, w.n / 16, 0, 0, w.k, 0, w.n, 0, 0, 0};
        vk::Ctx::dispatch(cb, pXb_[w.K], &xb, w.n / 32, 1, 1); vk::Ctx::barrier(cb);
        PcLin po{byt_.addr, w.svh, y, rnd ? 1u : 0u, 1, w.n, ys};
        vk::Ctx::dispatch(cb, pLinOut_, &po, w.n / 128, 2); vk::Ctx::barrier(cb);
    }
    void kda2(VkCommandBuffer cb, uint32_t l) {
        const LW& w = lw_[l];
        const uint32_t k = kda_i(l);
        blin2(cb, w.qkv, bxn_.addr, HID, bqkv_.addr, CONV);
        mvb16(cb, w.fa, bxn_.addr, HID, bfa_.addr, KD, HID, KD, 1, 2);
        mvb16(cb, w.fb, bfa_.addr, KD, bproj_.addr, PROJ, KD, QKV, 1, 2);
        mvb16(cb, w.ga, bxn_.addr, HID, bga_.addr, KD, HID, KD, 1, 2);
        mvb16(cb, w.gb, bga_.addr, KD, bproj_.addr + uint64_t(QKV) * 4, PROJ, KD, QKV, 1, 2);
        mvb16(cb, w.bp, bxn_.addr, HID, bproj_.addr + uint64_t(2 * QKV) * 4, PROJ, HID, KH_, 1, 2);
        const uint64_t cso = uint64_t(k) * CONV * 3 * 4, sso = uint64_t(k) * KH_ * KD * KD * 4;
        const uint64_t cs = cstate_.addr + cso, ss = kstate_.addr + sso;
        for (uint32_t t = 0; t < 2; ++t) {
            PcConv pc{bqkv_.addr + uint64_t(t) * CONV * 4, w.conv_w, cs, bconv_.addr + uint64_t(t) * CONV * 4, cs, CONV};
            vk::Ctx::dispatch(cb, pConv_, &pc, CONV / 256); vk::Ctx::barrier(cb);
            PcKda pk{bconv_.addr + uint64_t(t) * CONV * 4, bproj_.addr + uint64_t(t) * PROJ * 4, ss, w.alog, w.dtb, w.onorm,
                     bkout_.addr + uint64_t(t) * QKV * 4, ss, EPS};
            vk::Ctx::dispatch(cb, pKda_, &pk, KH_); vk::Ctx::barrier(cb);
            if (t == 0) {   // snapshot of this layer's state after t0
                fullbar(cb);
                VkBufferCopy r1{sso, sso, uint64_t(KH_) * KD * KD * 4}, r2{cso, cso, uint64_t(CONV) * 3 * 4};
                vkCmdCopyBuffer(cb, kstate_.buf, ksnap_.buf, 1, &r1);
                vkCmdCopyBuffer(cb, cstate_.buf, csnap_.buf, 1, &r2);
                fullbar(cb);
            }
        }
        blin2(cb, w.o, bkout_.addr, QKV, bao_.addr, HID);
    }
    void dsa2(VkCommandBuffer cb, uint32_t l, uint32_t p) {
        const LW& w = lw_[l];
        blin2(cb, w.qa, bxn_.addr, HID, bqa_.addr, QR);
        opsb(cb, 1, bqa_.addr, QR, w.qa_norm, 0, bqr_.addr, QR, 0, 0, QR, EPS, 0, 1, 1, 2);
        blin2(cb, w.qb, bqr_.addr, QR, bq_.addr, NH * QK);
        blin2(cb, w.kva, bxn_.addr, HID, bkv_.addr, KVR);
        const uint64_t lc = latc_.addr + uint64_t(dsa_i(l)) * o_.max_ctx * KVR * 4;
        opsb(cb, 1, bkv_.addr, KVR, w.kva_norm, 0, lc + uint64_t(p) * KVR * 4, KVR, 0, 0, KVR, EPS, 0, 1, 1, 2);
        for (uint32_t t = 0; t < 2; ++t) {
            PcMv pq{w.wkbT, 0, bq_.addr + uint64_t(t) * NH * QK * 4, bqlat_.addr + uint64_t(t) * NH * KVR * 4, QK, 2, 1, KVR, QK, KVR};
            vk::Ctx::dispatch(cb, pMv_, &pq, KVR / 8, NH); vk::Ctx::barrier(cb);
        }
        PcAttn pa{bqlat_.addr, lc, lc, idx_.addr, sink_.addr, bob_.addr, 0, 1.0f / std::sqrt(float(QK)), 0, bntab_.addr, 0, 0};
        vk::Ctx::dispatch(cb, pAttn_, &pa, NH, 2); vk::Ctx::barrier(cb);
        for (uint32_t t = 0; t < 2; ++t) {
            PcMv pv{w.wvb, 0, bob_.addr + uint64_t(t) * NH * KVR * 4, bvout_.addr + uint64_t(t) * NH * VD * 4, KVR, 2, 1, VD, KVR, VD};
            vk::Ctx::dispatch(cb, pMv_, &pv, VD / 8, NH); vk::Ctx::barrier(cb);
        }
        blin2(cb, w.o, bvout_.addr, NH * VD, bao_.addr, HID);
    }
    // routed experts of both verify tokens: union of their 16 picks, each expert's tiles decoded once (xmvb NB=2)
    void moe2(VkCommandBuffer& cb, uint32_t l) {
        const uint32_t li = l - MOE0;
        st_->cache().set_layer(li);
        const float* rlog = brlog_.as<float>();
        std::vector<std::pair<uint32_t, float>> per[E];
        // 2026-11-17: tokens route in order; an expert picked by an earlier token of the batch counts as resident for the bias
        // (it will be before the batch computes) = the decode path's self-reinforcing rule. Before, every token routed against
        // the pre-batch residency (cold pool: prefill union 60-116 experts / layer, the layers evicted each other).
        bool vres[E];
        for (uint32_t e = 0; e < E; ++e) vres[e] = lb(l) > 0 && st_->cache().find(li, e) != kNoSlot;
        for (uint32_t t = 0; t < 2; ++t) {
            float s[E], sel[E];
            for (uint32_t e = 0; e < E; ++e) {
                s[e] = 1.0f / (1.0f + std::exp(-rlog[size_t(t) * E + e]));
                sel[e] = s[e] + rbias_[l][e] + (vres[e] ? lb(l) : 0.f);
            }
            uint32_t idx[TOPK]; bool used[E] = {}; float tot = 0;
            for (uint32_t k = 0; k < TOPK; ++k) {
                uint32_t b = 0; float bv = -INFINITY;
                for (uint32_t e = 0; e < E; ++e) { const float v_ = k < o_.route_protect ? s[e] + rbias_[l][e] : sel[e]; if (!used[e] && v_ > bv) { bv = v_; b = e; } }
                used[b] = true; idx[k] = b; tot += s[b];
            }
            for (uint32_t k = 0; k < TOPK; ++k) { per[idx[k]].push_back({t, s[idx[k]] / (tot + 1e-20f) * ROUTE_SCALE}); vres[idx[k]] = lb(l) > 0; }
        }
        std::vector<uint32_t> U;
        for (uint32_t e = 0; e < E; ++e) if (!per[e].empty()) U.push_back(e);
        std::vector<SlotId> sl(U.size());
        for (size_t i = 0; i < U.size(); ++i) {
            auto r = st_->request(li, U[i]);
            while (r.slot == kNoSlot) { st_->submit(); st_->reap(true); r = st_->request(li, U[i]); }
            st_->cache().pin(r.slot);
            sl[i] = r.slot;
            if (r.hit) ++hits; else ++misses;
        }
        st_->submit();
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < U.size(); ++i)
            while (!st_->cache().ready(sl[i])) {
                st_->reap(true);
                if (!st_->cache().ready(sl[i]) && st_->cache().state(sl[i]) != SlotState::InFlight) {
                    st_->cache().unpin(sl[i]);
                    auto r = st_->request(li, U[i]);
                    while (r.slot == kNoSlot) { st_->submit(); st_->reap(true); r = st_->request(li, U[i]); }
                    st_->cache().pin(r.slot); sl[i] = r.slot; st_->submit();
                }
            }
        t_io += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        const int kv = K2_[li] == 6 ? 1 : 0;
        const uint32_t TB = 524288u * K2_[li], HDR = 12292u, D_TR = HDR, G_TR = HDR + TB + HDR, U_TR = G_TR + TB + HDR;
        PairE* pt = reinterpret_cast<PairE*>(pairs_.as<uint8_t>());
        uint32_t np = 0;
        std::vector<uint64_t> ents;
        for (size_t i = 0; i < U.size(); ++i) {
            const uint64_t sa = slot_addr(sl[i]);
            uint32_t tk[2]; uint32_t n = 0;
            for (auto& [t, wt] : per[U[i]]) { pt[np] = {sa, t, wt}; tk[n++] = np++; }
            ents.push_back(vent(sa, n, tk));
        }
        // entries are contiguous in vents_ (vent() hands them out in order): one dispatch per stage
        uint32_t* tkb = ptoks_.as<uint32_t>();
        for (uint32_t t = 0; t < 2; ++t) { tkb[t * 12] = t; tkb[t * 12 + 1] = 0; }
        for (uint32_t q = 0; q < np; ++q) { uint32_t* z = tkb + pt[q].token * 12; z[2 + z[1]++] = q; }
        fullbar(cb);
        vkCmdFillBuffer(cb, bysum_.buf, 0, uint64_t(2) * HID * 4, 0);
        fullbar(cb);
        PcMoeB m0{bxfn_.addr, pxt_.addr, 0, pairs_.addr, 0, 0, 0};
        vk::Ctx::dispatch(cb, pMoeB_[kv], &m0, HID / 128, 2, np); vk::Ctx::barrier(cb);
        PcXb gu{ents[0], pxt_.addr, ppre_.addr, HID / 16, FFN / 16, G_TR, U_TR, 2 * HID, HID, 2 * FFN, FFN, 0, 0};
        vk::Ctx::dispatch(cb, pXb_[K2_[li] / 2], &gu, FFN / 32, 2, uint32_t(ents.size())); vk::Ctx::barrier(cb);
        PcMoeB m1{ppre_.addr, phd_.addr, 0, pairs_.addr, 0, 1, 0};
        vk::Ctx::dispatch(cb, pMoeB_[kv], &m1, FFN / 128, np); vk::Ctx::barrier(cb);
        PcXb dn{ents[0], phd_.addr, pyd_.addr, FFN / 16, HID / 16, D_TR, D_TR, FFN, 0, HID, 0, 0, 0};
        vk::Ctx::dispatch(cb, pXb_[K2_[li] / 2], &dn, HID / 32, 1, uint32_t(ents.size())); vk::Ctx::barrier(cb);
        PcMoeB m2{pyd_.addr, bysum_.addr, 0, pairs_.addr, ptoks_.addr, 2, 0};
        vk::Ctx::dispatch(cb, pMoeB_[kv], &m2, HID / 128, 2); vk::Ctx::barrier(cb);
        pins2_.insert(pins2_.end(), sl.begin(), sl.end());   // unpinned after the submit that runs these kernels
        if (o_.prefetch && l + 1 < L) {   // speculative reads for layer l+1 from both tokens' predicted routes
            const float* g2 = brlog2_.as<float>();
            for (uint32_t t = 0; t < 2; ++t) {
                std::pair<float, uint32_t> c[E];
                for (uint32_t e = 0; e < E; ++e) {
                    float v = 1.0f / (1.0f + std::exp(-g2[size_t(t) * E + e])) + rbias_[l + 1][e];
                    if (lb(l + 1) > 0 && st_->cache().find(li + 1, e) != kNoSlot) v += lb(l + 1);
                    c[e] = {v, e};
                }
                const uint32_t np2 = std::min(o_.prefetch, TOPK);
                std::partial_sort(c, c + np2, c + E, [](auto& a, auto& b) { return a.first > b.first; });
                for (uint32_t k = 0; k < np2; ++k) { const auto r = st_->request(li + 1, c[k].second, false, true); if (r.slot != kNoSlot && !r.hit) ++pf_issued; }
            }
            st_->submit();
        }
    }
    // decode-path DSA core for an explicit layer weight set and latent-cache index (the MTP layer uses index NDSA)
    void dsa_core(VkCommandBuffer cb, const LW& w, uint32_t ci, uint32_t p) {
        lin(cb, w.qa, xn_.addr, qa_.addr);
        rms(cb, qa_.addr, w.qa_norm, qr_.addr, QR);
        lin(cb, w.qb, qr_.addr, q_.addr);
        lin(cb, w.kva, xn_.addr, kv_.addr);
        const uint64_t lc = latc_.addr + uint64_t(ci) * o_.max_ctx * KVR * 4;
        rms(cb, kv_.addr, w.kva_norm, lc + uint64_t(p) * KVR * 4, KVR);
        PcMv pq{w.wkbT, 0, q_.addr, qlat_.addr, QK, 2, 1, KVR, QK, KVR};
        vk::Ctx::dispatch(cb, pMv_, &pq, KVR / 8, NH); vk::Ctx::barrier(cb);
        PcAttn pa{qlat_.addr, lc, lc, idx_.addr, sink_.addr, ob_.addr, p + 1, 1.0f / std::sqrt(float(QK))};
        vk::Ctx::dispatch(cb, pAttn_, &pa, NH); vk::Ctx::barrier(cb);
        PcMv pv{w.wvb, 0, ob_.addr, vout_.addr, KVR, 2, 1, VD, KVR, VD};
        vk::Ctx::dispatch(cb, pMv_, &pv, VD / 8, NH); vk::Ctx::barrier(cb);
        lin(cb, w.o, vout_.addr, ao_.addr);
    }
    // decode-path routed experts of layer l (slots_ / wt_ from route_and_load) summed into `out` (no shared, no hc)
    void experts_into(VkCommandBuffer cb, uint32_t l, uint64_t out) {
        const uint32_t li = l - MOE0;
        const int kv = K2_[li] == 6 ? 1 : 0;
        const uint32_t TB = 524288u * K2_[li], HDR = 12292u, D_TR = HDR, G_TR = HDR + TB + HDR, U_TR = G_TR + TB + HDR;
        PcHad ph{xfn_.addr, slots_.addr, ex_xt_.addr};
        vk::Ctx::dispatch(cb, pHad_[kv], &ph, HID / 128, 2, TOPK); vk::Ctx::barrier(cb);
        PcMv6 pgu{slots_.addr, ex_xt_.addr, ex_pre_.addr, HID / 16, FFN / 16, G_TR, U_TR, 2 * HID, HID, 2 * FFN, FFN};
        vk::Ctx::dispatch(cb, pXe_[kv], &pgu, FFN / (nt4_ ? 64 : 32), 2, TOPK); vk::Ctx::barrier(cb);
        PcAct pa{ex_pre_.addr, slots_.addr, ex_hd_.addr, wt_.addr};
        vk::Ctx::dispatch(cb, pAct_[kv], &pa, FFN / 128, TOPK); vk::Ctx::barrier(cb);
        PcMv6 pdn{slots_.addr, ex_hd_.addr, ex_yd_.addr, FFN / 16, HID / 16, D_TR, D_TR, FFN, 0, HID, 0};
        vk::Ctx::dispatch(cb, pXe_[kv], &pdn, HID / (nt4_ ? 64 : 32), 1, TOPK); vk::Ctx::barrier(cb);
        PcCmb pc{ex_yd_.addr, slots_.addr, wt_.addr, out, TOPK, 0};
        vk::Ctx::dispatch(cb, pCmb_[kv], &pc, HID / 128); vk::Ctx::barrier(cb);
    }

    // ---------------- wide prefill helpers (ds_engine batch forms)
    void fullbar(VkCommandBuffer cb) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    void opsb(VkCommandBuffer cb, uint32_t op, uint64_t a, uint32_t sa, uint64_t b, uint32_t sb, uint64_t c, uint32_t sc, uint64_t d,
              uint32_t sd, uint32_t n, float eps, uint32_t aux, uint32_t gx, uint32_t gy, uint32_t gz) {
        PcOps pc{a, b, c, d, op, n, eps, aux, sa, sb, sc, sd};
        vk::Ctx::dispatch(cb, pOps_, &pc, gx, gy, gz); vk::Ctx::barrier(cb);
    }
    void flat(VkCommandBuffer cb, uint32_t op, uint64_t a, uint64_t b, uint64_t c, uint32_t n) {
        PcOps pc{a, b, c, 0, op, n, 0, 0};
        vk::Ctx::dispatch(cb, pOps_, &pc, (n + 127) / 128); vk::Ctx::barrier(cb);
    }
    void mvb16(VkCommandBuffer cb, uint64_t w, uint64_t x, uint32_t xs, uint64_t y, uint32_t ys, uint32_t K_, uint32_t N_, uint32_t outm, uint32_t T) {
        PcMv pc{w, 0, x, y, K_, 2, outm, 0, xs, ys};
        vk::Ctx::dispatch(cb, pMv_, &pc, N_ / 8, T); vk::Ctx::barrier(cb);
    }
    uint64_t trellis_of(const Lin& w) const { return static_cast<const uint64_t*>(tabbuf_.map)[(w.tab - tabbuf_.addr) / 8]; }
    // batched EXL3 linear: T rows of x (stride xs floats) -> T rows of y (stride ys floats); weights read once per 64 rows
    void blin(VkCommandBuffer cb, const Lin& w, uint64_t x, uint32_t xs, uint64_t y, uint32_t ys, uint32_t T, bool rnd = true) {
        PcLin pi{x, w.suh, bxt_.addr, 0, 1, xs, w.k};
        vk::Ctx::dispatch(cb, pLinIn_, &pi, w.k / 128, T); vk::Ctx::barrier(cb);
        const uint32_t ne = (T + 63) / 64;
        XEnt* en = reinterpret_cast<XEnt*>(bents_.as<uint8_t>() + uint64_t(eoff_) * 16);
        for (uint32_t e = 0; e < ne; ++e) en[e] = {trellis_of(w), std::min(64u, T - e * 64), e * 64};
        PcXl xl{bents_.addr + uint64_t(eoff_) * 16, bxt_.addr, byt_.addr, bplist_.addr, w.k / 16, w.n / 16, 0, 0, 0, 0, w.k * 4, w.n * 4};
        eoff_ += ne;
        vk::Ctx::dispatch(cb, pXlK_[w.K], &xl, w.n / 128, 1, ne); vk::Ctx::barrier(cb);
        PcLin po{byt_.addr, w.svh, y, rnd ? 1u : 0u, 1, w.n, ys};
        vk::Ctx::dispatch(cb, pLinOut_, &po, w.n / 128, T); vk::Ctx::barrier(cb);
    }
    void hcb(VkCommandBuffer cb, uint64_t h, uint64_t fn, uint64_t base, uint64_t scale, uint64_t outp, uint32_t T) {
        PcHc p0{h, fn, bmixes_.addr, base, scale, outp, 0, EPS, HC_EPS, 20};
        vk::Ctx::dispatch(cb, pHc_, &p0, 24, T); vk::Ctx::barrier(cb);
        PcHc p1 = p0; p1.pass = 1;
        vk::Ctx::dispatch(cb, pHc_, &p1, 1, T); vk::Ctx::barrier(cb);
    }

    // one layer over T tokens
    void layer_b(uint32_t l, uint32_t T, uint32_t p0) {
        const LW& w = lw_[l];
        const uint32_t HS = HC * HID;
        auto cb = begin();
        hcb(cb, bh_.addr, w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale, bmixA_.addr, T);
        opsb(cb, 2, bh_.addr, HS, bmixA_.addr, 32, bxa_.addr, HID, 0, 0, HID, 0, 0, HID / 128, 1, T);
        opsb(cb, 1, bxa_.addr, HID, w.in_norm, 0, bxn_.addr, HID, 0, 0, HID, EPS, 0, 1, 1, T);
        if (is_dsa(l)) dsa_b(cb, l, T, p0); else kda_b(cb, l, T);
        opsb(cb, 3, bh_.addr, HS, bao_.addr, HID, bmixA_.addr, 32, bh2_.addr, HS, HID, 0, 0, HID / 128, HC, T);
        hcb(cb, bh2_.addr, w.hc_ffn_fn, w.hc_ffn_base, w.hc_ffn_scale, bmixF_.addr, T);
        opsb(cb, 2, bh2_.addr, HS, bmixF_.addr, 32, bxf_.addr, HID, 0, 0, HID, 0, 0, HID / 128, 1, T);
        opsb(cb, 1, bxf_.addr, HID, w.post_norm, 0, bxfn_.addr, HID, 0, 0, HID, EPS, 0, 1, 1, T);
        if (l < MOE0) {
            blin(cb, w.mg, bxfn_.addr, HID, bdg_.addr, DFFN, T);
            blin(cb, w.mu, bxfn_.addr, HID, bdu_.addr, DFFN, T);
            flat(cb, 5, bdg_.addr, bdu_.addr, bdh_.addr, T * DFFN);
            blin(cb, w.md, bdh_.addr, DFFN, bffo_.addr, HID, T);
            opsb(cb, 3, bh2_.addr, HS, bffo_.addr, HID, bmixF_.addr, 32, bh_.addr, HS, HID, 0, 0, HID / 128, HC, T);
            submit(cb);
            return;
        }
        mvb16(cb, w.gate_w, bxfn_.addr, HID, brlog_.addr, E, HID, E, 0, T);
        blin(cb, w.sg, bxfn_.addr, HID, bshg_.addr, FFN, T);
        blin(cb, w.su, bxfn_.addr, HID, bshu_.addr, FFN, T);
        flat(cb, 5, bshg_.addr, bshu_.addr, bshh_.addr, T * FFN);
        blin(cb, w.sd, bshh_.addr, FFN, bshy_.addr, HID, T);
        fullbar(cb);
        vkCmdFillBuffer(cb, bysum_.buf, 0, uint64_t(T) * HID * 4, 0);
        fullbar(cb);
        submit(cb);
        moe_b(l, T);
        cb = begin();
        flat(cb, 8, bysum_.addr, bshy_.addr, bffo_.addr, T * HID);   // routed + shared (bf16)
        opsb(cb, 3, bh2_.addr, HS, bffo_.addr, HID, bmixF_.addr, 32, bh_.addr, HS, HID, 0, 0, HID / 128, HC, T);
        submit(cb);
    }
    void kda_b(VkCommandBuffer cb, uint32_t l, uint32_t T) {
        const LW& w = lw_[l];
        const uint32_t k = kda_i(l);
        blin(cb, w.qkv, bxn_.addr, HID, bqkv_.addr, CONV, T);
        mvb16(cb, w.fa, bxn_.addr, HID, bfa_.addr, KD, HID, KD, 1, T);
        mvb16(cb, w.fb, bfa_.addr, KD, bproj_.addr, PROJ, KD, QKV, 1, T);
        mvb16(cb, w.ga, bxn_.addr, HID, bga_.addr, KD, HID, KD, 1, T);
        mvb16(cb, w.gb, bga_.addr, KD, bproj_.addr + uint64_t(QKV) * 4, PROJ, KD, QKV, 1, T);
        mvb16(cb, w.bp, bxn_.addr, HID, bproj_.addr + uint64_t(2 * QKV) * 4, PROJ, HID, KH_, 1, T);
        const uint64_t cs = cstate_.addr + uint64_t(k) * CONV * 3 * 4, ss = kstate_.addr + uint64_t(k) * KH_ * KD * KD * 4;
        // the conv and the recurrence are sequential in time: one dispatch per token (state carried in place)
        for (uint32_t t = 0; t < T; ++t) {
            PcConv pc{bqkv_.addr + uint64_t(t) * CONV * 4, w.conv_w, cs, bconv_.addr + uint64_t(t) * CONV * 4, cs, CONV};
            vk::Ctx::dispatch(cb, pConv_, &pc, CONV / 256); vk::Ctx::barrier(cb);
        }
        for (uint32_t t = 0; t < T; ++t) {
            PcKda pk{bconv_.addr + uint64_t(t) * CONV * 4, bproj_.addr + uint64_t(t) * PROJ * 4, ss, w.alog, w.dtb, w.onorm,
                     bkout_.addr + uint64_t(t) * QKV * 4, ss, EPS};
            vk::Ctx::dispatch(cb, pKda_, &pk, KH_); vk::Ctx::barrier(cb);
        }
        blin(cb, w.o, bkout_.addr, QKV, bao_.addr, HID, T);
    }
    void dsa_b(VkCommandBuffer cb, uint32_t l, uint32_t T, uint32_t p0) {
        const LW& w = lw_[l];
        blin(cb, w.qa, bxn_.addr, HID, bqa_.addr, QR, T);
        opsb(cb, 1, bqa_.addr, QR, w.qa_norm, 0, bqr_.addr, QR, 0, 0, QR, EPS, 0, 1, 1, T);
        blin(cb, w.qb, bqr_.addr, QR, bq_.addr, NH * QK, T);
        blin(cb, w.kva, bxn_.addr, HID, bkv_.addr, KVR, T);
        const uint64_t lc = latc_.addr + uint64_t(dsa_i(l)) * o_.max_ctx * KVR * 4;
        opsb(cb, 1, bkv_.addr, KVR, w.kva_norm, 0, lc + uint64_t(p0) * KVR * 4, KVR, 0, 0, KVR, EPS, 0, 1, 1, T);   // the chunk's latents
        for (uint32_t h = 0; h < NH; ++h)
            mvb16(cb, w.wkbT + uint64_t(h) * KVR * QK * 2, bq_.addr + uint64_t(h) * QK * 4, NH * QK, bqlat_.addr + uint64_t(h) * KVR * 4, NH * KVR, QK, KVR, 1, T);
        PcAttn pa{bqlat_.addr, lc, lc, idx_.addr, sink_.addr, bob_.addr, 0, 1.0f / std::sqrt(float(QK)), 0, bntab_.addr, 0, 0};
        vk::Ctx::dispatch(cb, pAttn_, &pa, NH, T); vk::Ctx::barrier(cb);
        for (uint32_t h = 0; h < NH; ++h)
            mvb16(cb, w.wvb + uint64_t(h) * VD * KVR * 2, bob_.addr + uint64_t(h) * KVR * 4, NH * KVR, bvout_.addr + uint64_t(h) * VD * 4, NH * VD, KVR, VD, 1, T);
        blin(cb, w.o, bvout_.addr, NH * VD, bao_.addr, HID, T);
    }
    uint32_t n_slots_cls(int c) const { return c == 0 ? scfg_.n_class0 : uint32_t(scfg_.slot_off.size()) - scfg_.n_class0; }
    // routed experts of one layer over T tokens: union of experts in pipelined waves that fit the pool, pairs in batches
    void moe_b(uint32_t l, uint32_t T) {
        const uint32_t li = l - MOE0;
        st_->cache().set_layer(li);
        const float* rlog = brlog_.as<float>();
        std::vector<std::vector<std::pair<uint32_t, float>>> per(E);   // expert -> (token, weight)
        // 2026-11-17: tokens route in order; an expert picked by an earlier token of the batch counts as resident for the bias
        // (it will be before the batch computes) = the decode path's self-reinforcing rule. Before, every token routed against
        // the pre-batch residency (cold pool: prefill union 60-116 experts / layer, the layers evicted each other).
        bool vres[E];
        for (uint32_t e = 0; e < E; ++e) vres[e] = lb(l) > 0 && st_->cache().find(li, e) != kNoSlot;
        for (uint32_t t = 0; t < T; ++t) {   // Glm5NextTextTopkRouter, as route_and_load (same cache-aware rule)
            float s[E], sel[E];
            for (uint32_t e = 0; e < E; ++e) {
                s[e] = 1.0f / (1.0f + std::exp(-rlog[size_t(t) * E + e]));
                sel[e] = s[e] + rbias_[l][e] + (vres[e] ? lb(l) : 0.f);
            }
            uint32_t idx[TOPK];
            bool used[E] = {};
            float tot = 0;
            for (uint32_t k = 0; k < TOPK; ++k) {
                uint32_t b = 0; float bv = -INFINITY;
                for (uint32_t e = 0; e < E; ++e) { const float v_ = k < o_.route_protect ? s[e] + rbias_[l][e] : sel[e]; if (!used[e] && v_ > bv) { bv = v_; b = e; } }
                used[b] = true; idx[k] = b; tot += s[b];
            }
            for (uint32_t k = 0; k < TOPK; ++k) { per[idx[k]].push_back({t, s[idx[k]] / (tot + 1e-20f) * ROUTE_SCALE}); vres[idx[k]] = lb(l) > 0; }
        }
        std::vector<uint32_t> U;
        for (uint32_t e = 0; e < E; ++e) if (!per[e].empty()) U.push_back(e);
        if (std::getenv("GLM_MOEB_DBG")) {
            uint32_t res = 0, ures = 0;
            for (uint32_t e = 0; e < E; ++e) if (st_->cache().find(li, e) != kNoSlot) { ++res; if (!per[e].empty()) ++ures; }
            std::fprintf(stderr, "[moe_b] l %u T %u union %zu resident %u (picked %u) class slots %u\n", l, T, U.size(), res, ures, n_slots_cls(scfg_.layer_class[li]));
        }
        const int kv = K2_[li] == 6 ? 1 : 0;
        const uint32_t TB = 524288u * K2_[li], HDR = 12292u, D_TR = HDR, G_TR = HDR + TB + HDR, U_TR = G_TR + TB + HDR;
        // S37 pipelined waves: wave w+1's reads run while wave w computes; two pinned waves must fit one size class
        const uint32_t cs = n_slots_cls(scfg_.layer_class[li]);
        const uint32_t wave = std::max<uint32_t>(16, cs * 45 / 100);
        std::vector<SlotId> sl_cur, sl_nxt;
        auto issue = [&](size_t w0, std::vector<SlotId>& sl) {
            const size_t w1 = std::min(U.size(), w0 + wave);
            sl.assign(w1 - w0, kNoSlot);
            for (size_t i = w0; i < w1; ++i) {
                auto r = st_->request(li, U[i]);
                while (r.slot == kNoSlot) { st_->submit(); st_->reap(true); r = st_->request(li, U[i]); }
                st_->cache().pin(r.slot);
                sl[i - w0] = r.slot;
                if (r.hit) ++hits; else ++misses;
            }
            st_->submit();
        };
        auto wait_wave = [&](size_t w0, std::vector<SlotId>& sl) {
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t k = 0; k < sl.size(); ++k)
                while (!st_->cache().ready(sl[k])) {
                    st_->reap(true);
                    if (!st_->cache().ready(sl[k]) && st_->cache().state(sl[k]) != SlotState::InFlight) {   // failed read
                        st_->cache().unpin(sl[k]);
                        auto r = st_->request(li, U[w0 + k]);
                        while (r.slot == kNoSlot) { st_->submit(); st_->reap(true); r = st_->request(li, U[w0 + k]); }
                        st_->cache().pin(r.slot);
                        sl[k] = r.slot;
                        st_->submit();
                    }
                }
            t_io += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        };
        if (!U.empty()) issue(0, sl_nxt);
        for (size_t w0 = 0; w0 < U.size(); w0 += wave) {
            const size_t w1 = std::min(U.size(), w0 + wave);
            sl_cur.swap(sl_nxt);
            wait_wave(w0, sl_cur);
            if (w1 < U.size()) issue(w1, sl_nxt);
            std::vector<uint64_t> addr(w1 - w0);
            for (size_t k = 0; k < addr.size(); ++k) addr[k] = slot_addr(sl_cur[k]);
            std::vector<PairE> pv;
            std::vector<XEnt> ev;
            for (size_t i = w0; i < w1; ++i) {
                const auto& lst = per[U[i]];
                for (size_t a = 0; a < lst.size(); a += 64) {
                    const uint32_t n = uint32_t(std::min<size_t>(64, lst.size() - a));
                    ev.push_back({addr[i - w0], n, uint32_t(pv.size())});
                    for (uint32_t k = 0; k < n; ++k) pv.push_back({addr[i - w0], lst[a + k].first, lst[a + k].second});
                }
            }
            for (size_t b0 = 0; b0 < ev.size();) {
                size_t b1 = b0; uint32_t np = 0;
                while (b1 < ev.size() && np + ev[b1].n <= PB) np += ev[b1++].n;
                const uint32_t q0 = ev[b0].p0;
                PairE* pt = reinterpret_cast<PairE*>(pairs_.as<uint8_t>());
                for (uint32_t q = 0; q < np; ++q) pt[q] = pv[q0 + q];
                XEnt* et = reinterpret_cast<XEnt*>(pents_.as<uint8_t>());
                for (size_t e = b0; e < b1; ++e) et[e - b0] = {ev[e].slot, ev[e].n, ev[e].p0 - q0};
                // combine entries: one per token (token | n | q[8], 48 B): a token's <= 8 pairs of this batch, no write race
                std::vector<int32_t> te(T, -1);
                uint32_t* tk = ptoks_.as<uint32_t>();
                uint32_t nte = 0;
                for (uint32_t q = 0; q < np; ++q) {
                    const uint32_t t = pt[q].token;
                    if (te[t] < 0) { te[t] = int32_t(nte); tk[nte * 12] = t; tk[nte * 12 + 1] = 0; ++nte; }
                    uint32_t* z = tk + te[t] * 12;
                    z[2 + z[1]++] = q;
                }
                const uint32_t nent = uint32_t(b1 - b0);
                auto cb = begin();
                PcMoeB m0{bxfn_.addr, pxt_.addr, 0, pairs_.addr, 0, 0, 0};
                vk::Ctx::dispatch(cb, pMoeB_[kv], &m0, HID / 128, 2, np); vk::Ctx::barrier(cb);
                PcXl gu{pents_.addr, pxt_.addr, ppre_.addr, bplist_.addr, HID / 16, FFN / 16, G_TR, U_TR, HID, FFN, 2 * HID * 4, 2 * FFN * 4};
                vk::Ctx::dispatch(cb, pXlE_[kv], &gu, FFN / 128, 2, nent); vk::Ctx::barrier(cb);
                PcMoeB m1{ppre_.addr, phd_.addr, 0, pairs_.addr, 0, 1, 0};
                vk::Ctx::dispatch(cb, pMoeB_[kv], &m1, FFN / 128, np); vk::Ctx::barrier(cb);
                PcXl dn{pents_.addr, phd_.addr, pyd_.addr, bplist_.addr, FFN / 16, HID / 16, D_TR, D_TR, 0, 0, FFN * 4, HID * 4};
                vk::Ctx::dispatch(cb, pXlE_[kv], &dn, HID / 128, 1, nent); vk::Ctx::barrier(cb);
                PcMoeB m2{pyd_.addr, bysum_.addr, 0, pairs_.addr, ptoks_.addr, 2, 0};
                vk::Ctx::dispatch(cb, pMoeB_[kv], &m2, HID / 128, nte); vk::Ctx::barrier(cb);
                submit(cb);
                b0 = b1;
            }
            for (SlotId x : sl_cur) st_->cache().unpin(x);
        }
    }

    // ---------------- routing (host) + expert residency
    uint64_t slot_addr(SlotId sl) const {
        const uint16_t c = scfg_.slot_chunk[sl];
        return sch_[c].addr + (scfg_.slot_off[sl] - scfg_.chunks[c].first);
    }
    void route_and_load(uint32_t l) {
        const uint32_t li = l - MOE0;
        st_->cache().set_layer(li);
        // Glm5NextTextTopkRouter (L158-183): s = sigmoid(logits); pick top-8 by s + bias (n_group 1); w = s / sum(s) * 2.5
        const float* lg = rlog_.as<float>();
        float s[E], sel[E];
        for (uint32_t e = 0; e < E; ++e) {
            s[e] = 1.0f / (1.0f + std::exp(-lg[e]));
            sel[e] = s[e] + rbias_[l][e];
            // S24 cache-aware routing: experts resident in the pool (or the low-memory tier) get a selection bonus.
            // Changes the output (0 = exact model routing); the weights stay the model's s / sum(s) of the chosen.
            // 2026-11-17: the MTP draft layer is biased too: a draft never changes the output (verify does), only acceptance
            if (lb(l) > 0 && (l != MTPL || o_.mtp_bias) && st_->cache().find(li, e) != kNoSlot) sel[e] += lb(l);
        }
        uint32_t idx[TOPK];
        bool used[E] = {};
        for (uint32_t k = 0; k < TOPK; ++k) {
            uint32_t b = 0; float bv = -INFINITY;
            for (uint32_t e = 0; e < E; ++e) { const float v_ = k < o_.route_protect ? s[e] + rbias_[l][e] : sel[e]; if (!used[e] && v_ > bv) { bv = v_; b = e; } }
            used[b] = true; idx[k] = b;
        }
        float tot = 0;
        for (uint32_t k = 0; k < TOPK; ++k) tot += s[idx[k]];
        float* wt = wt_.as<float>();
        for (uint32_t k = 0; k < TOPK; ++k) wt[k] = s[idx[k]] / (tot + 1e-20f) * ROUTE_SCALE;
        std::vector<SlotId> sl(TOPK);
        bool skipk[TOPK] = {};
        for (uint32_t k = 0; k < TOPK; ++k) {
            if (l == MTPL && o_.mtp_res_only) {   // flash_engine S18 lossy draft: resident experts only, misses read for later
                const SlotId f = st_->cache().find(li, idx[k]);
                if (f == kNoSlot || !st_->cache().ready(f)) { st_->request(li, idx[k], false, true); skipk[k] = true; continue; }
            }
            auto r = st_->request(li, idx[k]);
            while (r.slot == kNoSlot) { st_->submit(); st_->reap(true); r = st_->request(li, idx[k]); }
            sl[k] = r.slot;
            if (r.hit) ++hits; else ++misses;
        }
        st_->submit();
        if (o_.prefetch && l + 1 < L) {   // speculative reads for layer l+1, queued behind this layer's demand reads
            const float* g2 = rlog2_.as<float>();
            std::pair<float, uint32_t> c[E];
            for (uint32_t e = 0; e < E; ++e) {
                float v = 1.0f / (1.0f + std::exp(-g2[e])) + rbias_[l + 1][e];
                if (lb(l + 1) > 0 && st_->cache().find(li + 1, e) != kNoSlot) v += lb(l + 1);
                c[e] = {v, e};
            }
            const uint32_t np = std::min(o_.prefetch, TOPK);
            std::partial_sort(c, c + np, c + E, [](auto& a, auto& b) { return a.first > b.first; });
            for (uint32_t k = 0; k < np; ++k) {
                const auto r = st_->request(li + 1, c[k].second, false, true);
                if (r.slot != kNoSlot && !r.hit) ++pf_issued;
            }
            st_->submit();
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t k = 0; k < TOPK; ++k)
            while (!skipk[k] && !st_->cache().ready(sl[k])) {
                st_->reap(true);
                if (!st_->cache().ready(sl[k]) && st_->cache().state(sl[k]) != SlotState::InFlight) {
                    auto r = st_->request(li, idx[k]); sl[k] = r.slot; st_->submit();
                }
            }
        t_io += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        uint64_t* sa = slots_.as<uint64_t>();
        for (uint32_t k = 0; k < TOPK; ++k) sa[k] = skipk[k] ? 0 : slot_addr(sl[k]);
    }
    // routed experts (8) + shared (already in shy_) + ffn hc_post
    void recB(VkCommandBuffer& cb, uint32_t l) {
        const uint32_t li = l - MOE0;
        const int kv = K2_[li] == 6 ? 1 : 0;
        const uint32_t TB = 524288u * K2_[li], HDR = 12292u;   // glm_exl3.glsl offsets
        const uint32_t D_TR = HDR, G_TR = HDR + TB + HDR, U_TR = G_TR + TB + HDR;
        PcHad ph{xfn_.addr, slots_.addr, ex_xt_.addr};
        vk::Ctx::dispatch(cb, pHad_[kv], &ph, HID / 128, 2, TOPK); vk::Ctx::barrier(cb);
        PcMv6 pgu{slots_.addr, ex_xt_.addr, ex_pre_.addr, HID / 16, FFN / 16, G_TR, U_TR, 2 * HID, HID, 2 * FFN, FFN};
        vk::Ctx::dispatch(cb, pXe_[kv], &pgu, FFN / (nt4_ ? 64 : 32), 2, TOPK); vk::Ctx::barrier(cb);
        PcAct pa{ex_pre_.addr, slots_.addr, ex_hd_.addr, wt_.addr};
        vk::Ctx::dispatch(cb, pAct_[kv], &pa, FFN / 128, TOPK); vk::Ctx::barrier(cb);
        PcMv6 pdn{slots_.addr, ex_hd_.addr, ex_yd_.addr, FFN / 16, HID / 16, D_TR, D_TR, FFN, 0, HID, 0};
        vk::Ctx::dispatch(cb, pXe_[kv], &pdn, HID / (nt4_ ? 64 : 32), 1, TOPK); vk::Ctx::barrier(cb);
        PcCmb pc{ex_yd_.addr, slots_.addr, wt_.addr, ysum_.addr, TOPK, 0};
        vk::Ctx::dispatch(cb, pCmb_[kv], &pc, HID / 128); vk::Ctx::barrier(cb);
        ops(cb, 8, ysum_.addr, shy_.addr, ffo_.addr, 0, HID, 0, 0, HID / 128);   // routed + shared (bf16)
        ops(cb, 3, h2_.addr, ffo_.addr, mixF_.addr, h_.addr, HID, 0, 0, HID / 128, HC);
        mark(cb, 6);
    }
};

}  // namespace ps5lm::glm
