// ds_engine.hpp (S36) -- DeepSeek-V4.1-Flash-1017 decode engine for the PS5 (GFX1013, Vulkan), specialized:
// L=40, E=384, K=6, HID=5120, HC=4, heads 64 x 512 (one KV head), window 128, compress ratios 0/2/1.
// Weights: turboderp 2.68bpw EXL3 (trunk K=6, experts K=2.5/3 from ds268.pack) + the small tensors byte-exact from
// DeepSeek's release (ds_src_exact.safetensors) + Engram rows read per token from the release's FP8 tables.
// Numerics follow DeepSeek's model.py (bf16 stores, FP8 per-32 activation quant before quantized linears, FP4 KV/index
// quant); tools/s36/ref/kernel.py is the definition.
// M3: indexer selection (top-512 per index-source layer, layer-20 candidate blocks) chosen on the host per token.
#pragma once
#include "ps5lm/expert_streamer.hpp"
#include "ps5lm/platform.hpp"
#include "ps5lm/vk.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <list>
#include <memory>
#include <thread>
#include <atomic>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ps5lm::ds {

inline constexpr uint32_t L = 40, E = 384, K = 6, HID = 5120, HC = 4, NH = 64, HD = 512, WIN = 128, QR = 1280,
                          FFN = 2304, VOCAB = 129280, OG = 8, OR = 1024, IDX_TOPK = 512;
inline constexpr float EPS = 1e-20f, HC_EPS = 1e-6f, ROUTE_SCALE = 1.5f;
inline constexpr int RATIO[L] = {0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
                                 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
inline bool kv_source(uint32_t l) { return l == 2 || l == 8 || l == 14 || l == 20; }
inline uint32_t kv_src_of(uint32_t l) { return l < 2 ? 0 : l < 8 ? 2 : l < 14 ? 8 : l < 20 ? 14 : 20; }
inline bool engram_layer(uint32_t l) { return l == 1 || l == 14; }
inline bool index_source(uint32_t l) { return l == 2 || l == 8 || l == 14 || l == 20 || l == 24 || l == 28 || l == 32 || l == 36; }
inline uint32_t index_src_of(uint32_t l) { uint32_t s = 2; for (uint32_t x : {2u, 8u, 14u, 20u, 24u, 28u, 32u, 36u}) if (x <= l) s = x; return s; }
inline constexpr uint32_t CAND_SRC = 20, CAND_BLOCKS = 2048, CAND_BS = 8;

// ---------------------------------------------------------------- safetensors index
struct TRef { uint64_t off = 0, bytes = 0; std::string dtype; std::vector<uint64_t> shape; };
struct STFile {
    int fd = -1;
    std::unordered_map<std::string, TRef> t;
    explicit STFile(const std::string& p) {
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("open " + p);
        uint64_t hl = 0;
        if (::pread(fd, &hl, 8, 0) != 8) throw std::runtime_error("hdr " + p);
        std::string h(hl, '\0');
        if (::pread(fd, h.data(), hl, 8) != ssize_t(hl)) throw std::runtime_error("hdr " + p);
        h.erase(std::remove_if(h.begin(), h.end(), [](char c) { return c == ' ' || c == '\n' || c == '\t'; }), h.end());  // names have no spaces
        // tiny parser for {"name":{"dtype":"X","shape":[..],"data_offsets":[a,b]},...}
        size_t i = 1;
        while ((i = h.find('"', i)) != std::string::npos) {
            const size_t j = h.find('"', i + 1);
            const std::string name = h.substr(i + 1, j - i - 1);
            const size_t ob = h.find('{', j), cb = h.find('}', ob);
            const std::string body = h.substr(ob, cb - ob);
            i = cb + 1;
            if (name == "__metadata__") continue;
            TRef r;
            const size_t dp = body.find("\"dtype\":\"");
            r.dtype = body.substr(dp + 9, body.find('"', dp + 9) - dp - 9);
            const size_t sp = body.find("\"shape\":[");
            for (const char* p = body.c_str() + sp + 9; *p && *p != ']';) { char* q; const uint64_t v = std::strtoull(p, &q, 10); if (q == p) throw std::runtime_error("safetensors shape"); r.shape.push_back(v); p = q; if (*p == ',') ++p; }
            const size_t op = body.find("\"data_offsets\":[");
            char* q;
            const uint64_t a = std::strtoull(body.c_str() + op + 16, &q, 10), b = std::strtoull(q + 1, &q, 10);
            r.off = 8 + hl + a; r.bytes = b - a;
            t[name] = r;
        }
    }
    const TRef* find(const std::string& n) const { auto it = t.find(n); return it == t.end() ? nullptr : &it->second; }
    const TRef& at(const std::string& n) const { auto* r = find(n); if (!r) throw std::runtime_error("missing tensor " + n); return *r; }
    void read(const TRef& r, void* dst) const { if (::pread(fd, dst, r.bytes, off_t(r.off)) != ssize_t(r.bytes)) throw std::runtime_error("pread"); }
};

inline float bf16f(uint16_t v) { uint32_t u = uint32_t(v) << 16; float f; std::memcpy(&f, &u, 4); return f; }
inline float f16f(uint16_t h) {
    const uint32_t sg = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? INFINITY : std::ldexp(float(m | 1024), int(e) - 25);
    return sg ? -v : v;
}
inline float bf16r(float x) { uint32_t u; std::memcpy(&u, &x, 4); u += 0x7FFFu + ((u >> 16) & 1u); u &= 0xFFFF0000u; float f; std::memcpy(&f, &u, 4); return f; }
inline float e4m3f(uint8_t b) {
    const uint32_t s = b >> 7, e = (b >> 3) & 15, m = b & 7;
    float v = e == 0 ? float(m) * 0.001953125f : std::ldexp(1.0f + float(m) / 8.0f, int(e) - 7);
    return s ? -v : v;
}

// ---------------------------------------------------------------- push constants
struct alignas(8) PcLin { uint64_t a, s, b; uint32_t rnd, ns, xs = 0, ts = 0; };
struct alignas(8) PcMv6 { uint64_t slots, xin, out; uint32_t kt, nt, tr0, tr1, xs_e, xs_m, os_e, os_m; };
struct alignas(8) PcOps { uint64_t a, b, c, d; uint32_t op, n; float eps; uint32_t aux; uint32_t sa = 0, sb = 0, sc = 0, sd = 0; };
struct alignas(8) PcHc { uint64_t h, fn, mixes, base, scale, outp; uint32_t pass; float eps, hc_eps; uint32_t iters; };
struct alignas(8) PcAttn { uint64_t q, ring, ckv, idx, sink, outp; uint32_t nidx; float scale; uint64_t chunk = 0, ntab = 0; uint32_t istride = 0, pad = 0; };
struct alignas(8) PcMv { uint64_t w, s, x, y; uint32_t K, fmt, outm, pad; uint32_t xs = 0, ys = 0; };
struct alignas(8) PcMisc { uint64_t a, b, c, d; uint32_t op, aux; float eps, fx; };
struct alignas(8) PcHad { uint64_t x, slots, xt; };
struct alignas(8) PcAct { uint64_t pre, slots, hd, wt; };
struct alignas(8) PcCmb { uint64_t yd, slots, wt, out; uint32_t nexp, pad; };
struct alignas(8) PcIsc { uint64_t q, k, w, outp; uint32_t clen, pad; uint64_t ctab = 0; uint32_t ostride = 0, pad2 = 0; };
struct alignas(8) PcXl { uint64_t ents, xin, out, plist; uint32_t kt, nt, tr0, tr1, xs_m, os_m, xstride, ostride; };
struct alignas(8) PcMoeB { uint64_t a, b, c, pairs, toks; uint32_t op, pad; };
struct XEnt { uint64_t slot; uint32_t n, p0; };
struct PairE { uint64_t slot; uint32_t token; float wt; };

struct Lin { uint64_t suh = 0, svh = 0, tab = 0; uint32_t k = 0, n = 0, ks = 1; };   // EXL3 K=6 linear; ks = K slices

struct Options {
    std::string dir = ".", shaders = "shaders", pack = "ds268", engram_file;
    uint64_t pool_mib = 5600;
    bool engram = true;
    double lfu_half_life = 4;   // LFU half-life in tokens (0 = LRU). S36 sim: h=8 0.529 vs LRU 0.559, Belady 0.348; S37: h=4 + cyc 0.5 = 600-token gen 3.53 -> 3.66 tok/s (exact)
    double cyc_beta = 0.5;      // S37 cycle-aware LFU eviction (decode): key log(count) - beta*log(layer steps to next use); 0 = off
    std::string tier_dev;       // S31 low-memory tier (/dev/ps5lowmem): CPU-reserved RAM as a second expert cache
    uint64_t tier_mib = 0;      // 0 = all the module exposes
    double tier_min = 0;        // S37: copy a victim into the tier only if its decayed use count >= this (0 = all)
    // routing levers (change the output; scored with tools/s36/api_score.py). 0 = exact model routing.
    float drop_w = 0;           // L8: drop routed experts whose final weight (x1.5, normalized) is below this
    float res_bias = 0;         // L5: add to the selection score (s + bias) of experts resident in the pool
    bool prof = false;          // GPU timestamps per section (accumulated, printed by prof_report)
    uint32_t prefill_chunk = 2048;   // wide prefill: tokens per chunk (each layer's experts read once per chunk)
    uint32_t read_split = 1;    // T3: each expert read as N page-aligned SQEs
    int sqpoll_cpu = -1;        // T3: io_uring SQPOLL kernel thread on this CPU (-1 = syscall submit)
    uint32_t pf_wave = 0;       // S37: wave size in % of the size class (0 = 45 pipelined / 75)
    bool pf_pipe = true;        // S37: wide-prefill expert waves pipelined (reads of wave w+1 during wave w's GPU work)
    bool attn_hg = true;        // S37: wide-prefill attention 8 heads per KV row read (ds_attn_hg); false = v2 per head
    bool onecb = true;          // T1: router mailbox + async submits (shared expert / prefetch router overlap the reads)
    std::string act_dump;       // S37 L7: per (token, layer) 6 x 18 f32 = energy of each 128-block of down's input (hd)
    std::string trace;          // T6: per (token, layer) routed experts + weights (binary: u16 l, u8 n, u16 e[n], f32 w[n])
    uint32_t prefetch = 2;   // L3 (measured S36: 2 = 2.98 tok/s, 0 = 2.70, 6 = 2.65): next layer's router on this layer's ffn input -> speculative reads (0 = off)
    uint32_t max_ctx = 4096;
};

class Engine {
public:
    explicit Engine(const Options& o) : o_(o), ne_(o.dir + "/" + o.pack + "_nonexpert.safetensors"),
                                        ex_(o.dir + "/ds_src_exact.safetensors") {
        load_pipelines();
        load_pack_geometry();
        load_weights();
        alloc_state();
        if (o_.engram) load_engram();
    }
    uint32_t vocab() const { return VOCAB; }
    double t_io = 0, t_gpu = 0;   // seconds waiting for expert reads / inside GPU submits (incl. fence wait)
    uint64_t n_submit = 0;
    double t_rec = 0;   // host time spent recording command buffers (begin -> submit)
    std::chrono::steady_clock::time_point rec0_;
    double t_phase[6] = {};   // wide prefill: 0 attn+norm, 1 moe, 2 shared+residual, 3 head, 4 host engram rows, 5 host moe
    int phase_ = 0;
    uint64_t misses = 0, hits = 0, pf_issued = 0, pf_used = 0, dropped = 0, swapped = 0;

    // one decode step at position p for token tok; returns argmax and (optionally) the f32 logits
    uint32_t step(int64_t tok, uint32_t p, std::vector<float>* logits = nullptr) {
        // embedding row -> 4 hc copies
        {
            const TRef& er = ne_.at("embed.weight");
            std::vector<uint16_t> row(HID);
            if (::pread(ne_.fd, row.data(), HID * 2, off_t(er.off + uint64_t(tok) * HID * 2)) != ssize_t(HID * 2)) throw std::runtime_error("embed");
            float* h = h_.as<float>();
            for (uint32_t c = 0; c < HC; ++c) for (uint32_t d = 0; d < HID; ++d) h[c * HID + d] = bf16f(row[d]);
            float* pm = premix_.as<float>();
            pm[0] = 1; pm[1] = pm[2] = pm[3] = 0;
        }
        engram_push(tok, p);
        st_->cache().tick();
        st_->cache().decode_mode(true);
        if (!o_.tier_dev.empty()) st_->tier_admit_enable(true);
        write_rope(p);
        // T7: Engram rows depend only on token ids: read them on a thread while layer 0 runs (joined before layer 1)
        std::thread egt;
        if (o_.engram) egt = std::thread([this, p] { engram_rows(0, p, eg_in_.as<float>()); engram_rows(1, p, eg_in_.as<float>() + 6144); });
        // one submit per layer boundary: [experts of l + attention/router of l+1]; the host routes in between
        auto cb = begin();
        recA(cb, 0, p);
        if (o_.onecb) submit_async(cb); else submit(cb);
        for (uint32_t l = 0; l < L; ++l) {
            if (o_.onecb) wait_mail(mseq_);      // router done: issue reads while the GPU runs the tail
            else if (pend_f_) finish_pending();
            route_and_load(l);
            if (l == 0 && egt.joinable()) egt.join();   // layer 1's Engram input is recorded next
            finish_pending();
            cb = begin();
            recB(cb, l);
            if (l + 1 < L) { recA(cb, l + 1, p); if (o_.onecb) { submit_async(cb); continue; } }
            else {   // head: hc_pre(h, pre_mix) -> norm -> head (fp32 logits)
                ops(cb, 2, h_.addr, mixF_.addr, xa_.addr, 0, HID, 0, 0, HID / 128);   // last layer ffn_pre
                ops(cb, 1, xa_.addr, w_norm_, xn_.addr, 0, HID, EPS, 0, 1);
                lin(cb, head_, xn_.addr, logit_.addr, false);
                mark(cb, 11);
            }
            submit(cb);
        }
        dump_act(L - 1);
        const float* lg = logit_.as<float>();
        uint32_t best = 0;
        for (uint32_t i = 1; i < VOCAB; ++i) if (lg[i] > lg[best]) best = i;
        if (logits) logits->assign(lg, lg + VOCAB);
        return best;
    }

    // ---------------- S36 wide prefill: T tokens from position p0, layer-major; returns argmax of the last token.
    // all_logits: f32 [T][VOCAB] of every position (teacher-forced scoring), or null.
    uint32_t prefill(const int64_t* tok, uint32_t T, uint32_t p0, std::vector<float>* all_logits = nullptr) {
        if (T > o_.prefill_chunk) throw std::runtime_error("prefill: chunk larger than --prefill-chunk");
        ensure_batch();
        if (p0 + T > o_.max_ctx) throw std::runtime_error("prefill: context beyond --max-ctx");
        for (uint32_t t = 0; t < T; ++t) { engram_push(tok[t], p0 + t); st_->cache().tick(); }
        st_->cache().decode_mode(false);   // S37: layer-major waves (own pins), not the decode cycle
        if (!o_.tier_dev.empty()) st_->tier_admit_enable(false);
        {   // embeddings (4 hc copies), Engram rows (both layers), RoPE tables, layer-0 pre-mix
            const TRef& er = ne_.at("embed.weight");
            std::vector<uint16_t> row(HID);
            float* h = bh_.as<float>();
            float* eg = beg_.as<float>();
            float* rp = brope_.as<float>();
            float* pm = bpre_.as<float>();
            float fp[32], fy[32];
            freqs(fp, false); freqs(fy, true);
            for (uint32_t t = 0; t < T; ++t) {
                if (::pread(ne_.fd, row.data(), HID * 2, off_t(er.off + uint64_t(tok[t]) * HID * 2)) != ssize_t(HID * 2)) throw std::runtime_error("embed");
                for (uint32_t c = 0; c < HC; ++c) for (uint32_t d = 0; d < HID; ++d) h[(size_t(t) * HC + c) * HID + d] = bf16f(row[d]);
                const uint32_t p = p0 + t;
                for (int i = 0; i < 32; ++i) {
                    const float a0 = float(p) * fp[i], a1 = float(p) * fy[i], a2 = float(p ? p - 1 : 0) * fy[i];
                    float* r = rp + size_t(t) * 192;
                    r[2 * i] = std::cos(a0); r[2 * i + 1] = std::sin(a0);
                    r[64 + 2 * i] = std::cos(a1); r[64 + 2 * i + 1] = std::sin(a1);
                    r[128 + 2 * i] = std::cos(a2); r[128 + 2 * i + 1] = std::sin(a2);
                }
                pm[t * 32] = 1; pm[t * 32 + 1] = pm[t * 32 + 2] = pm[t * 32 + 3] = 0;
            }
        }
        if (o_.engram) {
            const auto te0 = std::chrono::steady_clock::now();
            float* eg = beg_.as<float>();
            std::vector<std::thread> th;
            const uint32_t NTH = 8;
            for (uint32_t k = 0; k < NTH; ++k)
                th.emplace_back([&, k] { for (uint32_t t = k; t < T; t += NTH) { engram_rows(0, p0 + t, eg + size_t(t) * 12288); engram_rows(1, p0 + t, eg + size_t(t) * 12288 + 6144); } });
            for (auto& x : th) x.join();
            t_phase[4] += std::chrono::duration<double>(std::chrono::steady_clock::now() - te0).count();
        }
        selb_.assign(T, {});
        candb_.assign(T, {});
        static const char* hd_env = std::getenv("DS_HDUMP");   // S37 debug: hidden rows 0..70 of the 4 hc copies after each layer
        for (uint32_t l = 0; l < L; ++l) {
            layer_b(l, T, p0);
            if (hd_env && p0 == 0) {
                static std::FILE* hf = std::fopen(hd_env, "wb");
                std::fwrite(bh_.as<float>(), 4, size_t(std::min<uint32_t>(T, 71)) * 20480, hf);
                std::fflush(hf);
            }
        }
        phase_ = 3;
        // head over every position (scoring) or only the last
        uint32_t best = 0;
        const uint32_t h0 = all_logits ? 0 : T - 1;
        if (all_logits) all_logits->resize(size_t(T) * VOCAB);
        for (uint32_t t0 = h0; t0 < T; t0 += 64) {
            const uint32_t tt = std::min(64u, T - t0);
            auto cb = begin();
            opsb(cb, 2, bh_.addr + uint64_t(t0) * 20480 * 4, 20480, bmixF_.addr + uint64_t(t0) * 128, 32, bxa_.addr + uint64_t(t0) * HID * 4, HID, 0, 0, HID, 0, 0, HID / 128, 1, tt);
            opsb(cb, 1, bxa_.addr + uint64_t(t0) * HID * 4, HID, w_norm_, 0, bxn_.addr + uint64_t(t0) * HID * 4, HID, 0, 0, HID, EPS, 0, 1, 1, tt);
            blin(cb, head_, bxn_.addr + uint64_t(t0) * HID * 4, HID, blog_.addr, VOCAB, tt, false);
            submit(cb);
            const float* lg = blog_.as<float>();
            if (all_logits) std::memcpy(all_logits->data() + size_t(t0) * VOCAB, lg, size_t(tt) * VOCAB * 4);
            if (t0 + tt == T) { const float* lt = lg + size_t(tt - 1) * VOCAB; for (uint32_t i = 1; i < VOCAB; ++i) if (lt[i] > lt[best]) best = i; }
        }
        phase_ = 0;
        return best;
    }

private:
    // ---- batch state (allocated on first prefill)
    uint32_t TT_ = 256, PB_ = 1024, eoff_ = 0;
    bool batch_ready_ = false;
    vk::Buffer bh_, bh2_, bxa_, bxn_, bxq_, bxf_, bxfn_, bffo_, bysum_, bao_, bshg_, bshu_, bshh_, bshy_, bmixes_, bmixA_,
        bmixF_, bpre_, brlog_, broute_, brope_, bchunk_, beg_, begkv_, bqa_, bqr_, bqrq_, bq_, bob_, boa_, boaq_, bkvt_, bca_,
        bcb_, blat_, bkk_, bqi_, biw_, bisc_, bclen_, bidx_, bnidx_, bxt_, byt_, bents_, bplist_, blog_, pairs_, ptoks_,
        pents_, pxt_, ppre_, phd_, pyd_;
    std::vector<std::vector<uint32_t>> selb_;   // per token: selected compressed positions of the current index source
    std::vector<std::vector<uint8_t>> candb_;   // per token: layer-20 candidate blocks
    void ensure_batch() {
        if (batch_ready_) return;
        const uint64_t T = o_.prefill_chunk, TT = TT_;
        bh_ = buf(T * 20480); bh2_ = buf(T * 20480);
        for (vk::Buffer* b : {&bxa_, &bxn_, &bxq_, &bxf_, &bxfn_, &bffo_, &bysum_, &bao_, &bshy_}) *b = buf(T * HID);
        for (vk::Buffer* b : {&bshg_, &bshu_, &bshh_}) *b = buf(T * FFN);
        bmixes_ = buf(T * 32); bmixA_ = buf(T * 32); bmixF_ = buf(T * 32); bpre_ = buf(T * 32);
        brlog_ = bufc(T * E); broute_ = bufc(T * 16); brope_ = buf(T * 192); bchunk_ = buf(T * HD); beg_ = buf(T * 12288);
        begkv_ = buf(TT * 25600); bqa_ = buf(TT * QR); bqr_ = buf(TT * QR); bqrq_ = buf(TT * QR); bq_ = buf(TT * 32768);
        bob_ = buf(TT * 32768); boa_ = buf(TT * 8192); boaq_ = buf(TT * 8192); bkvt_ = buf(TT * HD); bca_ = buf(TT * HD);
        bcb_ = buf(TT * HD); blat_ = buf(TT * HD); bkk_ = buf(TT * 128); bqi_ = buf(TT * 4096); biw_ = buf(TT * 32);
        bisc_ = bufc(TT * uint64_t(o_.max_ctx)); bclen_ = buf(TT); bidx_ = buf(T * (WIN + IDX_TOPK)); bnidx_ = buf(T);   // S37: per chunk token (record-time host writes)
        bxt_ = buf(TT * 32768); byt_ = buf(std::max<uint64_t>(TT * 32768, 64ull * VOCAB)); blog_ = bufc(64ull * VOCAB);
        bents_ = buf(65536 * 4); bplist_ = buf(std::max<uint64_t>(T, PB_));
        for (uint32_t i = 0; i < std::max<uint64_t>(T, PB_); ++i) bplist_.as<uint32_t>()[i] = i;
        pairs_ = buf(PB_ * 4); ptoks_ = buf(PB_ * 8); pents_ = buf(PB_ * 4);
        pxt_ = buf(PB_ * 2 * HID); ppre_ = buf(PB_ * 2 * FFN); phd_ = buf(PB_ * FFN); pyd_ = buf(PB_ * HID);
        batch_ready_ = true;
    }
    // DS_SYNC=1: submit + wait after every prefill section and print it (locates a GPU fault)
    const bool dsync_ = std::getenv("DS_SYNC") != nullptr;
    void dbg(VkCommandBuffer& cb, uint32_t l, const char* what) {
        if (!dsync_) return;
        submit(cb);
        std::fprintf(stderr, "[sync] layer %u %s ok\n", l, what);
        sdump(l, what);
        cb = begin();
    }
    void sdump(uint32_t l, const char* what) {   // S37 debug (DS_SYNC + DS_SDUMP): layer-0 section buffers, rows 0..70
        static const char* env = std::getenv("DS_SDUMP");
        if (!env || l != 0) return;
        static std::FILE* f = std::fopen(env, "wb");
        char nm[32] = {};
        std::snprintf(nm, sizeof nm, "%s", what);
        std::fwrite(nm, 1, 32, f);
        for (vk::Buffer* b : {&bxn_, &bchunk_, &bao_, &bh2_, &bxfn_, &bysum_, &bh_}) {
            const uint32_t w = b == &bh_ || b == &bh2_ ? 20480 : b == &bchunk_ ? HD : HID;
            std::fwrite(b->as<float>(), 4, size_t(71) * w, f);
        }
        std::fflush(f);
    }
    void fullbar(VkCommandBuffer cb) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    }
    vk::Buffer* buf_of(uint64_t addr, uint64_t& off) {   // which state buffer holds addr (for transfer commands)
        for (vk::Buffer* b : {&ring_, &ckv_, &kidx_, &cstate_, &bchunk_, &bca_, &bcb_, &bysum_})
            if (addr >= b->addr && addr < b->addr + b->size) { off = addr - b->addr; return b; }
        throw std::runtime_error("buf_of");
    }
    void copy(VkCommandBuffer cb, uint64_t src, uint64_t dst, uint64_t bytes) {
        uint64_t so, dof;
        vk::Buffer* sb = buf_of(src, so);
        vk::Buffer* db = buf_of(dst, dof);
        VkBufferCopy rg{so, dof, bytes};
        vkCmdCopyBuffer(cb, sb->buf, db->buf, 1, &rg);
    }
    void opsb(VkCommandBuffer cb, uint32_t op, uint64_t a, uint32_t sa, uint64_t b, uint32_t sb, uint64_t c, uint32_t sc, uint64_t d,
              uint32_t sd, uint32_t n, float eps, uint32_t aux, uint32_t gx, uint32_t gy, uint32_t gz) {
        PcOps pc{a, b, c, d, op, n, eps, aux, sa, sb, sc, sd};
        vk::Ctx::dispatch(cb, pOps_, &pc, gx, gy, gz); vk::Ctx::barrier(cb);
    }
    void flat(VkCommandBuffer cb, uint32_t op, uint64_t a, uint64_t b, uint64_t c, uint32_t n, float eps = 0, uint32_t aux = 0) {
        PcOps pc{a, b, c, 0, op, n, eps, aux};
        vk::Ctx::dispatch(cb, pOps_, &pc, (n + 127) / 128); vk::Ctx::barrier(cb);
    }
    void copyqb(VkCommandBuffer cb, uint64_t src, uint64_t dst, uint32_t n) { flat(cb, 7, src, 0, dst, n); flat(cb, 0, dst, 0, 0, n); }
    void mvb(VkCommandBuffer cb, uint64_t w, uint64_t s, uint64_t x, uint32_t xs, uint64_t y, uint32_t ys, uint32_t K_, uint32_t N_,
             uint32_t fmt, uint32_t outm, uint32_t T) {
        PcMv pc{w, s, x, y, K_, fmt, outm, 0, xs, ys};
        vk::Ctx::dispatch(cb, pMv_, &pc, N_ / 8, T); vk::Ctx::barrier(cb);
    }
    uint64_t trellis_of(const Lin& w) const { return static_cast<const uint64_t*>(tabbuf_.map)[(w.tab - tabbuf_.addr) / 8]; }
    // batched EXL3 K=6 linear: T rows of x (stride xs floats) -> T rows of y (stride ys floats); weights read once per 64 rows
    void blin(VkCommandBuffer cb, const Lin& w, uint64_t x, uint32_t xs, uint64_t y, uint32_t ys, uint32_t T, bool rnd = true,
              uint64_t trellis = 0, uint64_t suh = 0, uint64_t svh = 0) {
        PcLin pi{x, suh ? suh : w.suh, bxt_.addr, 0, 1, xs, w.k};
        vk::Ctx::dispatch(cb, pLinIn_, &pi, w.k / 128, T); vk::Ctx::barrier(cb);
        const uint32_t ne = (T + 63) / 64;
        XEnt* en = reinterpret_cast<XEnt*>(bents_.as<uint8_t>() + uint64_t(eoff_) * 16);
        for (uint32_t e = 0; e < ne; ++e) en[e] = {trellis ? trellis : trellis_of(w), std::min(64u, T - e * 64), e * 64};
        PcXl xl{bents_.addr + uint64_t(eoff_) * 16, bxt_.addr, byt_.addr, bplist_.addr, w.k / 16, w.n / 16, 0, 0, 0, 0, w.k * 4, w.n * 4};
        eoff_ += ne;
        vk::Ctx::dispatch(cb, pXlK6_, &xl, w.n / 128, 1, ne); vk::Ctx::barrier(cb);
        PcLin po{byt_.addr, svh ? svh : w.svh, y, rnd ? 1u : 0u, 1, w.n, ys};
        vk::Ctx::dispatch(cb, pLinOut_, &po, w.n / 128, T); vk::Ctx::barrier(cb);
    }

    // ---- one layer over T tokens
    void layer_b(uint32_t l, uint32_t T, uint32_t p0) {
        const LW& w = lw_[l];
        phase_ = 0;
        auto cb = begin();
        if (o_.engram && engram_layer(l)) {
            const uint32_t li = l == 1 ? 0 : 1;
            for (uint32_t t0 = 0; t0 < T; t0 += TT_) {
                const uint32_t tt = std::min(TT_, T - t0);
                for (uint32_t t = 0; t < tt; ++t) flat(cb, 0, beg_.addr + (uint64_t(t0 + t) * 12288 + li * 6144) * 4, 0, 0, 6144);
                mvb(cb, w.eg_wkv, w.eg_wkv_s, beg_.addr + (uint64_t(t0) * 12288 + li * 6144) * 4, 12288, begkv_.addr, 25600, 6144, 25600, 1, 1, tt);
                PcMisc pg{bh_.addr + uint64_t(t0) * 20480 * 4, begkv_.addr, w.eg_qk, 0, 2, 0, EPS, 0};
                vk::Ctx::dispatch(cb, pMisc_, &pg, 4, tt); vk::Ctx::barrier(cb);
            }
        }
        dbg(cb, l, "engram");
        mark(cb, 0);
        // attention sub-block input
        { PcHc p0h{bh_.addr, w.hc_attn_fn, bmixes_.addr, w.hc_attn_base, w.hc_attn_scale, bmixA_.addr, 0, EPS, HC_EPS, 20};
          vk::Ctx::dispatch(cb, pHc_, &p0h, 24, T); vk::Ctx::barrier(cb);
          PcHc p1h = p0h; p1h.pass = 1; vk::Ctx::dispatch(cb, pHc_, &p1h, 1, T); vk::Ctx::barrier(cb); }
        opsb(cb, 2, bh_.addr, 20480, l == 0 ? bpre_.addr : bmixF_.addr, 32, bxa_.addr, HID, 0, 0, HID, 0, 0, HID / 128, 1, T);
        opsb(cb, 1, bxa_.addr, HID, w.attn_norm, 0, bxn_.addr, HID, 0, 0, HID, EPS, 0, 1, 1, T);
        dbg(cb, l, "hc+norm");
        mark(cb, 1);
        for (uint32_t t0 = 0; t0 < T; t0 += TT_) attn_tile(cb, l, p0, t0, std::min(TT_, T - t0));
        // the chunk's last <= 128 window rows into the ring (decode continues from it)
        fullbar(cb);
        const uint64_t ring = ring_.addr + uint64_t(l) * WIN * HD * 4;
        for (uint32_t t = T > WIN ? T - WIN : 0; t < T; ++t)
            copy(cb, bchunk_.addr + uint64_t(t) * HD * 4, ring + uint64_t((p0 + t) % WIN) * HD * 4, HD * 4);
        fullbar(cb);
        dbg(cb, l, "ring copy");
        opsb(cb, 3, bh_.addr, 20480, bao_.addr, HID, bmixA_.addr, 32, bh2_.addr, 20480, HID, 0, 0, HID / 128, HC, T);
        dbg(cb, l, "hc_post");
        mark(cb, 10);
        // ffn input + router
        { PcHc p0h{bh2_.addr, w.hc_ffn_fn, bmixes_.addr, w.hc_ffn_base, w.hc_ffn_scale, bmixF_.addr, 0, EPS, HC_EPS, 20};
          vk::Ctx::dispatch(cb, pHc_, &p0h, 24, T); vk::Ctx::barrier(cb);
          PcHc p1h = p0h; p1h.pass = 1; vk::Ctx::dispatch(cb, pHc_, &p1h, 1, T); vk::Ctx::barrier(cb); }
        opsb(cb, 2, bh2_.addr, 20480, bmixA_.addr, 32, bxf_.addr, HID, 0, 0, HID, 0, 0, HID / 128, 1, T);
        opsb(cb, 1, bxf_.addr, HID, w.ffn_norm, 0, bxfn_.addr, HID, 0, 0, HID, EPS, 0, 1, 1, T);
        mvb(cb, w.gate_w, 0, bxfn_.addr, HID, brlog_.addr, E, HID, E, 0, 0, T);
        PcMisc pr{brlog_.addr, w.gate_b, 0, broute_.addr, 0, 0, 0, ROUTE_SCALE};
        vk::Ctx::dispatch(cb, pMisc_, &pr, 1, T); vk::Ctx::barrier(cb);
        mark(cb, 7);
        copyqb(cb, bxfn_.addr, bxq_.addr, T * HID);
        fullbar(cb);
        vkCmdFillBuffer(cb, bysum_.buf, 0, uint64_t(T) * HID * 4, 0);
        fullbar(cb);
        submit(cb);
        if (dsync_) std::fprintf(stderr, "[sync] layer %u router ok\n", l);
        phase_ = 1;
        moe_b(l, T);
        phase_ = 2;
        sdump(l, "moe");
        if (dsync_) std::fprintf(stderr, "[sync] layer %u moe ok\n", l);
        cb = begin();
        // shared expert + residual
        blin(cb, w.sh1, bxq_.addr, HID, bshg_.addr, FFN, T);
        blin(cb, w.sh3, bxq_.addr, HID, bshu_.addr, FFN, T);
        flat(cb, 5, bshg_.addr, bshu_.addr, bshh_.addr, T * FFN);
        flat(cb, 0, bshh_.addr, 0, 0, T * FFN);
        blin(cb, w.sh2, bshh_.addr, FFN, bshy_.addr, HID, T);
        flat(cb, 8, bysum_.addr, bshy_.addr, bffo_.addr, T * HID);
        opsb(cb, 3, bh2_.addr, 20480, bffo_.addr, HID, bmixF_.addr, 32, bh_.addr, 20480, HID, 0, 0, HID / 128, HC, T);
        submit(cb);
    }

    void attn_tile(VkCommandBuffer& cb, uint32_t l, uint32_t p0, uint32_t t0, uint32_t tt) {
        const LW& w = lw_[l];
        const int r = RATIO[l];
        const uint32_t rt = r == 0 ? 0 : 1;
        const uint64_t ropeT = brope_.addr + (uint64_t(t0) * 192 + rt * 64) * 4;
        copyqb(cb, bxn_.addr + uint64_t(t0) * HID * 4, bxq_.addr + uint64_t(t0) * HID * 4, tt * HID);
        blin(cb, w.wq_a, bxq_.addr + uint64_t(t0) * HID * 4, HID, bqa_.addr, QR, tt);
        opsb(cb, 1, bqa_.addr, QR, w.q_norm, 0, bqr_.addr, QR, 0, 0, QR, EPS, 0, 1, 1, tt);
        copyqb(cb, bqr_.addr, bqrq_.addr, tt * QR);
        dbg(cb, l, "q a");
        blin(cb, w.wq_b, bqrq_.addr, QR, bq_.addr, NH * HD, tt);
        opsb(cb, 4, bq_.addr, NH * HD, ropeT, 192, 0, 0, 0, 0, HD, 0, 0, NH, 1, tt);
        dbg(cb, l, "q path");
        mark(cb, 2);
        blin(cb, w.wkv, bxq_.addr + uint64_t(t0) * HID * 4, HID, bkvt_.addr, HD, tt);
        const uint64_t chunk_rows = bchunk_.addr + uint64_t(t0) * HD * 4;
        opsb(cb, 1, bkvt_.addr, HD, w.kv_norm, 0, chunk_rows, HD, 0, 0, HD, EPS, 0, 1, 1, tt);
        opsb(cb, 4, chunk_rows, HD, ropeT, 192, 0, 0, 0, 0, HD, 0, 0, 1, 1, tt);
        flat(cb, 0, chunk_rows, 0, 0, tt * HD);
        dbg(cb, l, "kv");
        uint64_t ckv = 0, kidx = 0;
        if (r > 0) {
            const uint32_t src = kv_src_of(l), si = src == 2 ? 0 : src == 8 ? 1 : src == 14 ? 2 : 3;
            ckv = ckv_.addr + uint64_t(si) * o_.max_ctx * HD * 4;
            kidx = kidx_.addr + uint64_t(si) * o_.max_ctx * 128 * 4;
            if (kv_source(l)) {
                uint32_t G = 0, g0 = 0;
                uint64_t gRope = 0; uint32_t gStride = 0;
                if (r == 1) {
                    mvb(cb, w.cmp_wkv, 0, bxn_.addr + uint64_t(t0) * HID * 4, HID, blat_.addr, HD, HID, HD, 0, 1, tt);
                    G = tt; g0 = p0 + t0; gRope = brope_.addr + (uint64_t(t0) * 192 + 64) * 4; gStride = 192;
                } else {
                    mvb(cb, w.cmp_wkv, 0, bxn_.addr + uint64_t(t0) * HID * 4, HID, bca_.addr, HD, HID, HD, 0, 0, tt);
                    mvb(cb, w.cmp_wgate, 0, bxn_.addr + uint64_t(t0) * HID * 4, HID, bcb_.addr, HD, HID, HD, 0, 0, tt);
                    const uint32_t f = (p0 + t0) % 2 == 1 ? 0 : 1;
                    G = f < tt ? (tt - 1 - f) / 2 + 1 : 0;
                    g0 = (p0 + t0 + f) / 2;
                    gRope = brope_.addr + (uint64_t(t0 + f) * 192 + 128) * 4; gStride = 384;
                    const uint64_t cst = cstate_.addr + uint64_t(si) * 2048 * 4;
                    if (G) { PcMisc pc{bca_.addr, bcb_.addr, cst, blat_.addr, 3, f, 0, 0}; vk::Ctx::dispatch(cb, pMisc_, &pc, 1, G); vk::Ctx::barrier(cb); }
                    if ((p0 + t0 + tt - 1) % 2 == 0) {   // last position even: it pairs with the next tile / decode step
                        fullbar(cb);
                        copy(cb, bca_.addr + uint64_t(tt - 1) * HD * 4, cst, HD * 4);
                        copy(cb, bcb_.addr + uint64_t(tt - 1) * HD * 4, cst + 1024 * 4, HD * 4);
                        fullbar(cb);
                    }
                }
                if (G) {
                    const uint64_t crow = ckv + uint64_t(g0) * HD * 4, krow = kidx + uint64_t(g0) * 128 * 4;
                    opsb(cb, 1, blat_.addr, HD, w.cmp_norm, 0, crow, HD, 0, 0, HD, EPS, 0, 1, 1, G);
                    mvb(cb, w.idx_wk, 0, crow, HD, bkk_.addr, 128, HD, 128, 0, 1, G);
                    opsb(cb, 1, bkk_.addr, 128, w.idx_knorm, 0, krow, 128, 0, 0, 128, EPS, 0, 1, 1, G);
                    opsb(cb, 4, krow, 128, gRope, gStride, 0, 0, 0, 0, 128, 0, 0, 1, 1, G);
                    flat(cb, 6, krow, 0, 0, G * 128, 0, 32);
                    opsb(cb, 4, crow, HD, gRope, gStride, 0, 0, 0, 0, HD, 0, 0, 1, 1, G);
                    flat(cb, 6, crow, 0, 0, G * HD, 0, 16);
                }
            }
        }
        dbg(cb, l, "compressor");
        mark(cb, 3);
        // compressed positions per token: index sources choose (top-512 when more are visible), others reuse
        uint32_t maxc = 0;
        std::vector<uint32_t> clen(tt, 0);
        if (r > 0) for (uint32_t t = 0; t < tt; ++t) { clen[t] = (p0 + t0 + t + 1) / uint32_t(r); maxc = std::max(maxc, clen[t]); }
        if (r > 0 && l == index_src_of(l)) {
            if (maxc > IDX_TOPK) {
                blin(cb, w.idx_wq_b, bqrq_.addr, QR, bqi_.addr, 4096, tt);
                opsb(cb, 4, bqi_.addr, 4096, brope_.addr + (uint64_t(t0) * 192 + 64) * 4, 192, 0, 0, 0, 0, 128, 0, 0, 32, 1, tt);
                flat(cb, 6, bqi_.addr, 0, 0, tt * 4096, 0, 32);
                mvb(cb, w.idx_wproj, 0, bxn_.addr + uint64_t(t0) * HID * 4, HID, biw_.addr, 32, HID, 32, 0, 1, tt);
                flat(cb, 9, biw_.addr, 0, biw_.addr, tt * 32, 1.0f / std::sqrt(128.0f) / std::sqrt(32.0f));
                std::memcpy(bclen_.as<uint32_t>(), clen.data(), tt * 4);
                PcIsc pc{bqi_.addr, kidx, biw_.addr, bisc_.addr, 0, 0, bclen_.addr, maxc, 0};
                vk::Ctx::dispatch(cb, pIsc_, &pc, (maxc + 63) / 64, tt); vk::Ctx::barrier(cb);
                mark(cb, 12);
                submit(cb);
                const float* scb = bisc_.as<float>();
                for (uint32_t t = 0; t < tt; ++t) select_b(l, t0 + t, scb + size_t(t) * maxc, clen[t]);
                cb = begin();
            } else {
                for (uint32_t t = 0; t < tt; ++t) { selb_[t0 + t].resize(clen[t]); for (uint32_t g = 0; g < clen[t]; ++g) selb_[t0 + t][g] = g;
                                                    if (l == CAND_SRC) candb_[t0 + t].assign((clen[t] + CAND_BS - 1) / CAND_BS, 1); }
            }
        }
        // index lists: window (positions p-127..p, oldest first; before p0 -> ring rows, inside the chunk -> chunk rows)
        // S37 fix: this tile's own region of the lists (written now, read when the layer's command buffer runs)
        uint32_t* ix = bidx_.as<uint32_t>() + size_t(t0) * (WIN + IDX_TOPK);
        uint32_t* nx = bnidx_.as<uint32_t>() + t0;
        for (uint32_t t = 0; t < tt; ++t) {
            const int64_t p = int64_t(p0 + t0 + t);
            uint32_t* lst = ix + size_t(t) * (WIN + IDX_TOPK);
            uint32_t n = 0;
            for (int64_t q = p - int64_t(WIN) + 1; q <= p; ++q) {
                if (q < 0) lst[n++] = 0x80000000u;
                else if (q < int64_t(p0)) lst[n++] = uint32_t(q % WIN);
                else lst[n++] = 0x20000000u | uint32_t(q - p0);
            }
            if (r > 0) for (uint32_t g : selb_[t0 + t]) lst[n++] = 0x40000000u | g;
            nx[t] = n;
        }
        PcAttn pa{bq_.addr, ring_.addr + uint64_t(l) * WIN * HD * 4, ckv ? ckv : ring_.addr,
                  bidx_.addr + uint64_t(t0) * (WIN + IDX_TOPK) * 4, w.sink, bob_.addr, 0,
                  1.0f / std::sqrt(float(HD)), bchunk_.addr, bnidx_.addr + uint64_t(t0) * 4, WIN + IDX_TOPK, 0};
        dbg(cb, l, "lists");
        if (o_.attn_hg) vk::Ctx::dispatch(cb, pAttnHg_, &pa, NH / 8, tt); else vk::Ctx::dispatch(cb, pAttn_, &pa, NH, tt);
        vk::Ctx::barrier(cb);
        dbg(cb, l, "attention");
        mark(cb, 4);
        opsb(cb, 4, bob_.addr, NH * HD, ropeT, 192, 0, 0, 0, 0, HD, 0, 1, NH, 1, tt);
        flat(cb, 0, bob_.addr, 0, 0, tt * NH * HD);
        {   // wo_a: 8 slices, each a batched GEMM over the tile
            PcLin pi{bob_.addr, w.woa_suh, bxt_.addr, 0, 1, OG * 4096, OG * 4096};
            vk::Ctx::dispatch(cb, pLinIn_, &pi, OG * 4096 / 128, tt); vk::Ctx::barrier(cb);
            const uint32_t ne = (tt + 63) / 64;
            for (uint32_t g = 0; g < OG; ++g) {
                XEnt* en = reinterpret_cast<XEnt*>(bents_.as<uint8_t>() + uint64_t(eoff_) * 16);
                for (uint32_t e = 0; e < ne; ++e) en[e] = {trellis_of(w.wo_a[g]), std::min(64u, tt - e * 64), e * 64};
                PcXl xl{bents_.addr + uint64_t(eoff_) * 16, bxt_.addr + uint64_t(g) * 4096 * 4, byt_.addr + uint64_t(g) * OR * 4, bplist_.addr,
                        4096 / 16, OR / 16, 0, 0, 0, 0, OG * 4096 * 4, OG * OR * 4};
                eoff_ += ne;
                vk::Ctx::dispatch(cb, pXlK6_, &xl, OR / 128, 1, ne);
            }
            vk::Ctx::barrier(cb);
            PcLin po{byt_.addr, w.woa_svh, boa_.addr, 1u, 1, OG * OR, OG * OR};
            vk::Ctx::dispatch(cb, pLinOut_, &po, OG * OR / 128, tt); vk::Ctx::barrier(cb);
        }
        dbg(cb, l, "wo_a");
        copyqb(cb, boa_.addr, boaq_.addr, tt * OG * OR);
        blin(cb, w.wo_b, boaq_.addr, OG * OR, bao_.addr + uint64_t(t0) * HID * 4, HID, tt);
        mark(cb, 5);
    }

    // host selection for one token at an index-source layer (same rules as index_select)
    void select_b(uint32_t l, uint32_t t, const float* scr, uint32_t clen) {
        std::vector<float> sc(scr, scr + clen);
        if (l == CAND_SRC) {
            const uint32_t nb = (clen + CAND_BS - 1) / CAND_BS, last = (clen - 1) / CAND_BS;
            candb_[t].assign(nb, 1);
            if (nb > CAND_BLOCKS) {
                std::vector<std::pair<float, uint32_t>> bsc(nb);
                for (uint32_t b = 0; b < nb; ++b) {
                    float m = -INFINITY;
                    for (uint32_t q = b * CAND_BS; q < std::min(clen, (b + 1) * CAND_BS); ++q) m = std::max(m, sc[q]);
                    bsc[b] = {b == last ? INFINITY : m, b};
                }
                std::nth_element(bsc.begin(), bsc.begin() + CAND_BLOCKS, bsc.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
                std::fill(candb_[t].begin(), candb_[t].end(), 0);
                for (uint32_t i = 0; i < CAND_BLOCKS; ++i) candb_[t][bsc[i].second] = 1;
            }
        } else if (l > CAND_SRC) {
            for (uint32_t q = 0; q < clen; ++q) if (q / CAND_BS >= candb_[t].size() || !candb_[t][q / CAND_BS]) sc[q] = -INFINITY;
        }
        if (clen <= IDX_TOPK) { selb_[t].resize(clen); for (uint32_t g = 0; g < clen; ++g) selb_[t][g] = g; return; }
        std::vector<std::pair<float, uint32_t>> v(clen);
        for (uint32_t q = 0; q < clen; ++q) v[q] = {sc[q], q};
        std::nth_element(v.begin(), v.begin() + IDX_TOPK, v.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        selb_[t].resize(IDX_TOPK);
        for (uint32_t i = 0; i < IDX_TOPK; ++i) selb_[t][i] = v[i].second;
        std::sort(selb_[t].begin(), selb_[t].end());
    }

    // routed experts of one layer over T tokens: union of experts in waves that fit the pool, pairs in batches of PB_
    void moe_b(uint32_t l, uint32_t T) {
        const uint32_t* rt = broute_.as<uint32_t>();
        const float* rlog = brlog_.as<float>();
        std::vector<std::vector<std::pair<uint32_t, float>>> per(E);   // expert -> (token, weight)
        std::vector<uint32_t> tok_np(T, 0);
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t ri[6]; float rw[6];
            for (uint32_t k = 0; k < 6; ++k) { ri[k] = rt[t * 16 + k]; rw[k] = reinterpret_cast<const float*>(rt + t * 16 + 8)[k]; }
            uint32_t n = 6;
            if (o_.drop_w > 0 || o_.res_bias > 0) {
                // same rule as route_host, on this token's logits
                float sv[E], sel[E];
                for (uint32_t e = 0; e < E; ++e) {
                    const float x = rlog[size_t(t) * E + e];
                    sv[e] = std::sqrt(x > 20.f ? x : std::log1p(std::exp(x)));
                    sel[e] = sv[e] + hbias_[l][e] + (o_.res_bias > 0 && st_->cache().find(l, e) != kNoSlot ? o_.res_bias : 0.f);
                }
                bool used[E] = {};
                float tot = 0;
                for (uint32_t k = 0; k < 6; ++k) {
                    uint32_t b = 0; float bv = -1e30f;
                    for (uint32_t e = 0; e < E; ++e) if (!used[e] && sel[e] > bv) { bv = sel[e]; b = e; }
                    used[b] = true; ri[k] = b; tot += sv[b];
                }
                n = 0;
                for (uint32_t k = 0; k < 6; ++k) {
                    const float wv = sv[ri[k]] / (tot + 1e-20f) * ROUTE_SCALE;
                    if (o_.drop_w > 0 && wv < o_.drop_w && k >= 2) { ++dropped; continue; }
                    ri[n] = ri[k]; rw[n] = wv; ++n;
                }
            }
            for (uint32_t k = 0; k < n; ++k) per[ri[k]].push_back({t, rw[k]});
        }
        std::vector<uint32_t> U;
        for (uint32_t e = 0; e < E; ++e) if (!per[e].empty()) U.push_back(e);
        const int kv = K2_[l] == 6 ? 1 : 0;
        const uint32_t TB = 737280u * K2_[l], HDR = 14852, W1_TR = HDR, W2_TR = HDR + TB + HDR, W3_TR = W2_TR + TB + HDR;
        // S37 pipelined waves: wave w+1's reads run while wave w computes. Two waves (pinned) must fit one size class.
        const uint32_t cs = n_slots_cls(scfg_.layer_class[l]);
        const uint32_t wave = std::max<uint32_t>(16, (cs * (o_.pf_wave ? o_.pf_wave : o_.pf_pipe ? 45u : 75u)) / 100);
        std::vector<SlotId> sl_cur, sl_nxt;
        auto issue = [&](size_t w0, std::vector<SlotId>& sl) {
            const size_t w1 = std::min(U.size(), w0 + wave);
            sl.assign(w1 - w0, kNoSlot);
            for (size_t i = w0; i < w1; ++i) {
                auto r = st_->request(l, U[i]);
                while (r.slot == kNoSlot) { st_->submit(); st_->reap(true); r = st_->request(l, U[i]); }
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
                    if (!st_->cache().ready(sl[k]) && st_->cache().state(sl[k]) != SlotState::InFlight) {   // failed read: re-request
                        st_->cache().unpin(sl[k]);
                        auto r = st_->request(l, U[w0 + k]);
                        while (r.slot == kNoSlot) { st_->submit(); st_->reap(true); r = st_->request(l, U[w0 + k]); }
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
            if (w1 < U.size()) {
                if (o_.pf_pipe) issue(w1, sl_nxt);
                else sl_nxt.clear();
            }
            std::vector<uint64_t> addr(w1 - w0);
            for (size_t k = 0; k < addr.size(); ++k) addr[k] = slot_addr(sl_cur[k]);
            // pairs of this wave, grouped by expert, in batches of <= PB_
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
                // take whole entries while the batch holds <= PB_ pairs
                size_t b1 = b0; uint32_t np = 0;
                while (b1 < ev.size() && np + ev[b1].n <= PB_) np += ev[b1++].n;
                const uint32_t q0 = ev[b0].p0;
                PairE* pt = reinterpret_cast<PairE*>(pairs_.as<uint8_t>());
                for (uint32_t q = 0; q < np; ++q) pt[q] = pv[q0 + q];
                XEnt* et = reinterpret_cast<XEnt*>(pents_.as<uint8_t>());
                for (size_t e = b0; e < b1; ++e) et[e - b0] = {ev[e].slot, ev[e].n, ev[e].p0 - q0};
                // token entries for the combine: token | n | q[6]
                std::vector<int32_t> te(T, -1);
                uint32_t* tk = ptoks_.as<uint32_t>();
                uint32_t nte = 0;
                for (uint32_t q = 0; q < np; ++q) {
                    const uint32_t t = pt[q].token;
                    if (te[t] < 0 || tk[te[t] * 8 + 1] == 6) { te[t] = int32_t(nte); tk[nte * 8] = t; tk[nte * 8 + 1] = 0; ++nte; }
                    uint32_t* z = tk + te[t] * 8;
                    z[2 + z[1]++] = q;
                }
                const uint32_t nent = uint32_t(b1 - b0);
                auto cb = begin();
                PcMoeB m0{bxq_.addr, pxt_.addr, 0, pairs_.addr, 0, 0, 0};
                vk::Ctx::dispatch(cb, pMoeB_[kv], &m0, HID / 128, 2, np); vk::Ctx::barrier(cb);
                PcXl gu{pents_.addr, pxt_.addr, ppre_.addr, bplist_.addr, HID / 16, FFN / 16, W1_TR, W3_TR, HID, FFN, 2 * HID * 4, 2 * FFN * 4};
                vk::Ctx::dispatch(cb, pXlE_[kv], &gu, FFN / 128, 2, nent); vk::Ctx::barrier(cb);
                PcMoeB m1{ppre_.addr, phd_.addr, 0, pairs_.addr, 0, 1, 0};
                vk::Ctx::dispatch(cb, pMoeB_[kv], &m1, FFN / 128, np); vk::Ctx::barrier(cb);
                PcXl dn{pents_.addr, phd_.addr, pyd_.addr, bplist_.addr, FFN / 16, HID / 16, W2_TR, W2_TR, 0, 0, FFN * 4, HID * 4};
                vk::Ctx::dispatch(cb, pXlE_[kv], &dn, HID / 128, 1, nent); vk::Ctx::barrier(cb);
                PcMoeB m2{pyd_.addr, bysum_.addr, 0, pairs_.addr, ptoks_.addr, 2, 0};
                vk::Ctx::dispatch(cb, pMoeB_[kv], &m2, HID / 128, nte); vk::Ctx::barrier(cb);
                submit(cb);
                b0 = b1;
            }
            for (SlotId x : sl_cur) st_->cache().unpin(x);
            if (!o_.pf_pipe && w1 < U.size()) issue(w1, sl_nxt);
        }
    }
    uint32_t n_slots_cls(int c) const { return c == 0 ? scfg_.n_class0 : uint32_t(scfg_.slot_off.size()) - scfg_.n_class0; }

private:
    Options o_;
    STFile ne_, ex_;
    vk::Ctx ctx_;
    vk::Pipeline pLinIn_, pLinOut_, pMv6_, pMv6s_, pOps_, pHc_, pAttn_, pAttnHg_, pMv_, pMisc_, pIsc_;
    std::vector<uint32_t> sel_[L];              // per index-source layer: selected compressed positions (this token)
    std::vector<uint8_t> cand_;                 // layer-20 candidate blocks (this token)
    vk::Pipeline pHad_[2], pXmv_[2], pAct_[2], pCmb_[2];   // [0] K=2.5, [1] K=3
    vk::Pipeline pXlK6_, pXlE_[2], pMoeB_[2];               // S36 wide prefill
    // pack geometry
    uint32_t K2_[L]; uint64_t slot_[L], base_[L], span_[L];
    int pack_fd_ = -1;
    // weights
    // resident tensors (S14 allocator from flash_engine.hpp): first chunk fills the free VRAM carve (512 MiB on the PS5),
    // later chunks are GTT with DEVICE_LOCAL avoided, 128 MiB first-fit. (1 GiB DEVICE_LOCAL-preferring chunks were
    // charged twice on this console: GPU + anon, OOM-killed with 8 GiB of tensors.)
    struct Chunk { vk::Buffer b; uint64_t top = 0; };
    std::vector<Chunk> wch_;
    vk::Buffer tabbuf_;
    uint64_t wtotal_ = 0, ttop_ = 0;
    static uint64_t sysfs_u64(const char* path) {
        uint64_t v = 0;
        if (FILE* f = std::fopen(path, "r")) { if (std::fscanf(f, "%llu", reinterpret_cast<unsigned long long*>(&v)) != 1) v = 0; std::fclose(f); }
        return v;
    }
    struct LW {
        Lin wq_a, wq_b, wkv, wo_a[OG], wo_b, sh1, sh2, sh3, idx_wq_b;
        uint64_t woa_suh = 0, woa_svh = 0, woa_tab = 0;   // all 8 slices: suh [8][4096], svh [8][1024], tab [8]
        uint64_t attn_norm, ffn_norm, q_norm, kv_norm, sink, hc_attn_fn, hc_attn_base, hc_attn_scale, hc_ffn_fn,
                 hc_ffn_base, hc_ffn_scale, gate_w, gate_b, cmp_wkv = 0, cmp_wgate = 0, cmp_norm = 0, idx_wk = 0,
                 idx_knorm = 0, eg_wkv = 0, eg_wkv_s = 0, eg_qk = 0, idx_wproj = 0;
    } lw_[L];
    Lin head_;
    uint64_t w_norm_ = 0;
    // state
    vk::Buffer h_, h2_, premix_, mixA_, mixF_, mixes_, xa_, xn_, xq_, qa_, qr_, qrq_, q_, kvt_, ob_, oa_, oaq_, ao_, xf_,
        xfn_, ffo_, ysum_, shg_, shu_, shh_, shy_, logit_, xt_, yt_, rope_, idx_, route_, wt_, slots_, ex_xt_, ex_pre_,
        ex_hd_, ex_yd_, ring_, ckv_, kidx_, cstate_, cmp_a_, cmp_b_, lat_, kk_, eg_in_, eg_kv_, rlog_, rmail_, qi_, iw_, isc_, route2_, lg2_;
    std::vector<uint32_t> pf_pred_;
    std::vector<float> hbias_[L];
    FILE* trf_ = nullptr;
    // ---- profiling: section timestamps within each submit
    static constexpr const char* kSec[] = {"engram", "hc_attn+norm", "q path", "kv+compress", "attention", "o proj",
                                           "hc_ffn+norm", "router", "routed experts", "shared expert", "hc_post", "head", "indexer"};
    static constexpr uint32_t NSEC = 13, MAXTS = 1024;
    VkQueryPool qp_ = VK_NULL_HANDLE;
    uint32_t nts_ = 0;
    std::vector<uint32_t> tsec_;
    double sec_ns_[NSEC] = {};
    void mark(VkCommandBuffer cb, uint32_t sec) {   // timestamp at the end of section `sec`
        if (!o_.prof || nts_ >= MAXTS) return;
        vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, qp_, nts_++);
        tsec_.push_back(sec);
    }
public:
    void prof_report(uint64_t tokens) const {
        double tot = 0;
        for (uint32_t i = 0; i < NSEC; ++i) tot += sec_ns_[i];
        for (uint32_t i = 0; i < NSEC; ++i) std::fprintf(stderr, "[prof] %-16s %8.2f ms/token\n", kSec[i], sec_ns_[i] / 1e6 / double(tokens));
        std::fprintf(stderr, "[prof] %-16s %8.2f ms/token\n", "total GPU", tot / 1e6 / double(tokens));
    }
private:
    uint32_t nsel_ = 6;   // experts prefetched for the next layer (to count how many it used)
    // expert pool (LRU)
    // expert slab: two size classes (K=2.5 / K=3 layers), udmabuf chunks imported into Vulkan, io_uring READ_FIXED
    StreamerConfig scfg_;
    platform::UdmabufSlab slab_;
    std::unique_ptr<ExpertStreamer> st_;
    std::vector<vk::Buffer> sch_;
    int pack_fd_buf_ = -1;
    // engram
    STFile* eg_ = nullptr;
    std::vector<int32_t> tmap_;
    int64_t mult_[2][4], primes_[2][3][8], offs_[2][24];
    int32_t pad_id_ = 0;
    std::vector<int64_t> ctok_;   // compressed token history

    // ---------------- setup
    void load_pipelines() {
        const std::string& s = o_.shaders;
        pLinIn_ = ctx_.pipeline(s + "/ds_lin_in.spv", sizeof(PcLin), 0);
        pLinOut_ = ctx_.pipeline(s + "/ds_lin_out.spv", sizeof(PcLin), 0);
        pMv6_ = ctx_.pipeline(s + "/exl3_xmv_k6.spv", sizeof(PcMv6), 32);
        pMv6s_ = ctx_.pipeline(s + "/exl3_xmv_k6_ks.spv", sizeof(PcMv6), 32);
        pOps_ = ctx_.pipeline(s + "/ds_ops.spv", sizeof(PcOps), 32);
        pHc_ = ctx_.pipeline(s + "/ds_hc.spv", sizeof(PcHc), 32);
        pAttn_ = ctx_.pipeline(s + "/ds_attn.spv", sizeof(PcAttn), 32);
        pAttnHg_ = ctx_.pipeline(s + "/ds_attn_hg.spv", sizeof(PcAttn), 32);   // S37 prefill: 8 heads per row read
        pMv_ = ctx_.pipeline(s + "/ds_mv.spv", sizeof(PcMv), 32);
        pMisc_ = ctx_.pipeline(s + "/ds_misc.spv", sizeof(PcMisc), 32);
        pIsc_ = ctx_.pipeline(s + "/ds_iscore.spv", sizeof(PcIsc), 0);
        pXlK6_ = ctx_.pipeline(s + "/exl3_xmvl_k6.spv", sizeof(PcXl), 32);
        const char* tag[2] = {"k25", "k3"};
        for (int i = 0; i < 2; ++i) {
            pHad_[i] = ctx_.pipeline(s + "/ds_had_in_" + tag[i] + ".spv", sizeof(PcHad), 0);
            pXmv_[i] = ctx_.pipeline(s + "/exl3_xmv_" + std::string(tag[i]) + ".spv", sizeof(PcMv6), 32);
            pAct_[i] = ctx_.pipeline(s + "/ds_act_" + tag[i] + ".spv", sizeof(PcAct), 32);
            pCmb_[i] = ctx_.pipeline(s + "/ds_combine_" + tag[i] + ".spv", sizeof(PcCmb), 0);
            pXlE_[i] = ctx_.pipeline(s + "/exl3_xmvl_ds_" + std::string(tag[i]) + ".spv", sizeof(PcXl), 32);
            pMoeB_[i] = ctx_.pipeline(s + "/ds_moe_b_" + std::string(tag[i]) + ".spv", sizeof(PcMoeB), 32);
        }
    }
    void load_pack_geometry() {
        std::ifstream f(o_.dir + "/" + o_.pack + ".txt");
        std::string line;
        while (std::getline(f, line)) {
            std::istringstream ss(line);
            uint32_t l, k2; uint64_t sl, b, sp;
            if (ss >> l >> k2 >> sl >> b >> sp) { K2_[l] = k2; slot_[l] = sl; base_[l] = b; span_[l] = sp; }
        }
        pack_fd_ = ::open((o_.dir + "/" + o_.pack + ".pack").c_str(), O_RDONLY | O_DIRECT);
        pack_fd_buf_ = ::open((o_.dir + "/" + o_.pack + ".pack").c_str(), O_RDONLY);
        if (pack_fd_ < 0 || pack_fd_buf_ < 0) throw std::runtime_error("open pack");
    }
    static constexpr uint64_t WCH = 1ull << 30, KCHUNK = 128ull << 20;
    uint64_t walloc(uint64_t bytes) {
        const uint64_t align = 256;
        wtotal_ += bytes;
        for (auto& c : wch_) {
            const uint64_t off = (c.top + align - 1) / align * align;
            if (off + bytes <= c.b.size) { c.top = off + bytes; return c.b.addr + off; }
        }
        Chunk c;
        if (wch_.empty()) {
            const uint64_t tot = sysfs_u64("/sys/class/drm/card0/device/mem_info_vram_total");
            const uint64_t use = sysfs_u64("/sys/class/drm/card0/device/mem_info_vram_used");
            const uint64_t margin = 48ull << 20;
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
    uint64_t raw(const STFile& f, const std::string& n) { const TRef& r = f.at(n); const uint64_t a = walloc(r.bytes); f.read(r, wmap(a)); return a; }
    uint64_t f32of(const STFile& f, const std::string& n) {   // any float tensor -> f32 on the GPU
        const TRef& r = f.at(n);
        std::vector<uint8_t> b(r.bytes);
        f.read(r, b.data());
        size_t cnt = r.dtype == "F32" ? r.bytes / 4 : r.bytes / 2;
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
    Lin lin6(const std::string& n) {
        Lin x;
        const TRef& su = ne_.at(n + ".suh");
        const TRef& sv = ne_.at(n + ".svh");
        x.k = uint32_t(su.shape[0]); x.n = uint32_t(sv.shape[0]);
        // K-split so narrow outputs fill the GPU: waves = n/32 * ks; ks | kt/2, ks <= 16, waves <= 640
        while (x.ks < 16 && (x.n / 32) * x.ks * 2 <= 640 && (x.k / 16) % (x.ks * 4) == 0) x.ks *= 2;
        x.suh = raw(ne_, n + ".suh"); x.svh = raw(ne_, n + ".svh");
        const uint64_t tr = raw(ne_, n + ".trellis");
        x.tab = tabbuf_.addr + ttop_;
        static_cast<uint64_t*>(tabbuf_.map)[ttop_ / 8] = tr;
        ttop_ += 8;
        return x;
    }
    void load_weights() {
        tabbuf_ = ctx_.create(1 << 16, true, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        for (uint32_t l = 0; l < L; ++l) {
            const std::string p = "layers." + std::to_string(l) + ".";
            LW& w = lw_[l];
            w.wq_a = lin6(p + "attn.wq_a"); w.wq_b = lin6(p + "attn.wq_b"); w.wkv = lin6(p + "attn.wkv");
            for (uint32_t g = 0; g < OG; ++g) w.wo_a[g] = lin6(p + "attn.wo_a.slice." + std::to_string(g));
            w.woa_suh = walloc(OG * 4096 * 2); w.woa_svh = walloc(OG * OR * 2);
            w.woa_tab = tabbuf_.addr + ttop_;
            for (uint32_t g = 0; g < OG; ++g) {
                std::memcpy(static_cast<uint8_t*>(wmap(w.woa_suh)) + g * 4096 * 2, wmap(w.wo_a[g].suh), 4096 * 2);
                std::memcpy(static_cast<uint8_t*>(wmap(w.woa_svh)) + g * OR * 2, wmap(w.wo_a[g].svh), OR * 2);
                static_cast<uint64_t*>(tabbuf_.map)[ttop_ / 8] = static_cast<uint64_t*>(tabbuf_.map)[(w.wo_a[g].tab - tabbuf_.addr) / 8];
                ttop_ += 8;
            }
            w.wo_b = lin6(p + "attn.wo_b");
            w.sh1 = lin6(p + "ffn.shared_experts.w1"); w.sh2 = lin6(p + "ffn.shared_experts.w2"); w.sh3 = lin6(p + "ffn.shared_experts.w3");
            w.attn_norm = f32of(ne_, p + "attn_norm.weight"); w.ffn_norm = f32of(ne_, p + "ffn_norm.weight");
            w.q_norm = f32of(ne_, p + "attn.q_norm.weight"); w.kv_norm = f32of(ne_, p + "attn.kv_norm.weight");
            w.sink = f32of(ex_, p + "attn.attn_sink");
            w.hc_attn_fn = f32of(ex_, p + "hc_attn_fn"); w.hc_attn_base = f32of(ex_, p + "hc_attn_base"); w.hc_attn_scale = f32of(ex_, p + "hc_attn_scale");
            w.hc_ffn_fn = f32of(ex_, p + "hc_ffn_fn"); w.hc_ffn_base = f32of(ex_, p + "hc_ffn_base"); w.hc_ffn_scale = f32of(ex_, p + "hc_ffn_scale");
            w.gate_w = raw(ex_, p + "ffn.gate.weight"); w.gate_b = f32of(ex_, p + "ffn.gate.bias");
            hbias_[l].assign(static_cast<const float*>(wmap(w.gate_b)), static_cast<const float*>(wmap(w.gate_b)) + E);
            if (kv_source(l)) {
                w.cmp_wkv = raw(ex_, p + "attn.compressor.wkv.weight");
                if (RATIO[l] == 2) w.cmp_wgate = raw(ex_, p + "attn.compressor.wgate.weight");
                w.cmp_norm = f32of(ne_, p + "attn.compressor.norm.weight");
                w.idx_wk = raw(ex_, p + "attn.indexer.wk.weight");
                w.idx_knorm = f32of(ne_, p + "attn.indexer.k_norm.weight");
            }
            if (index_source(l)) {
                w.idx_wq_b = lin6(p + "attn.indexer.wq_b");
                w.idx_wproj = raw(ex_, p + "attn.indexer.weights_proj.weight");
            }
            if (engram_layer(l)) {
                w.eg_wkv = raw(ex_, p + "engram.wkv.weight"); w.eg_wkv_s = raw(ex_, p + "engram.wkv.scale");
                const uint64_t q = f32of(ex_, p + "engram.q_weight"), k = f32of(ex_, p + "engram.k_weight");
                if (k != q + 20480 * 4) throw std::runtime_error("engram q/k not contiguous");
                w.eg_qk = q;   // q then k contiguous (ds_misc op 2 reads k at +20480 floats)
            }
        }
        head_ = lin6("head");
        w_norm_ = f32of(ne_, "norm.weight");
        std::fprintf(stderr, "[ds] trunk %.2f GiB on the GPU\n", double(wtotal_) / (1ull << 30));
    }
    vk::Buffer buf(uint64_t floats) { return ctx_.create(std::max<uint64_t>(floats * 4, 256), true, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); }
    // buffers the HOST reads back (logits, routes, router logits, indexer scores): host-cached memory; uncached GTT reads
    // cost ~36 ms/token on the 517 KB logits alone (S36 measured; QFN allocated its logits HOST_CACHED for this)
    vk::Buffer bufc(uint64_t floats) { return ctx_.create(std::max<uint64_t>(floats * 4, 256), true, VK_MEMORY_PROPERTY_HOST_CACHED_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT); }
    void alloc_state() {
        h_ = buf(HC * HID); h2_ = buf(HC * HID); premix_ = buf(32); mixA_ = buf(32); mixF_ = buf(32); mixes_ = buf(32);
        xa_ = buf(HID); xn_ = buf(HID); xq_ = buf(HID); qa_ = buf(QR); qr_ = buf(QR); qrq_ = buf(QR); q_ = buf(NH * HD);
        kvt_ = buf(HD); ob_ = buf(NH * HD); oa_ = buf(OG * OR); oaq_ = buf(OG * OR); ao_ = buf(HID); xf_ = buf(HID); xfn_ = buf(HID);
        ffo_ = buf(HID); ysum_ = buf(HID); shg_ = buf(FFN); shu_ = buf(FFN); shh_ = buf(FFN); shy_ = buf(HID);
        logit_ = bufc(VOCAB); xt_ = buf(32768); yt_ = buf(VOCAB); rope_ = buf(3 * 64); idx_ = buf(WIN + 8192);
        route_ = bufc(16); rmail_ = ctx_.create_uncached(256); route2_ = buf(16); lg2_ = buf(E); wt_ = buf(16); slots_ = buf(16); ex_xt_ = buf(8 * 2 * HID); ex_pre_ = buf(8 * 2 * FFN);
        ex_hd_ = buf(8 * FFN); ex_yd_ = buf(8 * HID);
        ring_ = buf(uint64_t(L) * WIN * HD);
        ckv_ = buf(uint64_t(4) * o_.max_ctx * HD);          // per kv source (2, 8, 14: ratio 2 -> max_ctx/2 rows used)
        kidx_ = buf(uint64_t(4) * o_.max_ctx * 128);
        cstate_ = buf(3 * 2048); cmp_a_ = buf(HD); cmp_b_ = buf(HD); lat_ = buf(HD); kk_ = buf(128);
        eg_in_ = buf(2 * 6144); eg_kv_ = buf(25600); rlog_ = bufc(E); qi_ = buf(4096); iw_ = buf(32); isc_ = bufc(o_.max_ctx);
        // expert slab: slots per class in proportion to the layers of each class
        uint64_t b[2] = {~0ull, 0};
        uint32_t nl[2] = {0, 0};
        for (uint32_t l = 0; l < L; ++l) { b[0] = std::min(b[0], slot_[l]); b[1] = std::max(b[1], slot_[l]); }
        std::vector<uint8_t> lc(L);
        for (uint32_t l = 0; l < L; ++l) { lc[l] = slot_[l] == b[1] && b[1] != b[0]; ++nl[lc[l]]; }
        const uint64_t want = o_.pool_mib << 20;
        const double f1 = double(nl[1]) / L;
        const uint64_t n = uint64_t(double(want) / (f1 * double(b[1]) + (1 - f1) * double(b[0])));
        uint64_t n1 = uint64_t(std::llround(f1 * double(n))), n0 = n - n1;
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
        scfg_.layers = L;
        scfg_.experts = E;
        scfg_.slot_bytes = uint32_t(b[1]);
        scfg_.layer_base.assign(base_, base_ + L);
        scfg_.layer_bytes.resize(L);
        for (uint32_t l = 0; l < L; ++l) scfg_.layer_bytes[l] = uint32_t(slot_[l]);
        scfg_.iopoll = false;
        scfg_.policy = o_.lfu_half_life > 0 ? Policy::LFU : Policy::LRU;
        scfg_.sqpoll_cpu = o_.sqpoll_cpu;
        scfg_.split = o_.read_split;
        slab_ = platform::map_udmabuf(off, 1ull << 30, false, &chunk_lens);
        st_ = std::make_unique<ExpertStreamer>(scfg_, slab_.ptr, off);
        if (o_.lfu_half_life > 0) st_->cache().lfu_set_half_life(o_.lfu_half_life);
        if (o_.cyc_beta > 0 && o_.lfu_half_life > 0) st_->cache().set_cycle(o_.cyc_beta);
        if (!o_.tier_dev.empty()) {
            st_->enable_tier(o_.tier_dev, o_.tier_mib << 20, 4, 64, o_.tier_min);
            std::fprintf(stderr, "[ds] low-memory tier on %s\n", o_.tier_dev.c_str());
        }
        for (size_t c = 0; c < slab_.dmabufs.size(); ++c) sch_.push_back(ctx_.import_dmabuf(slab_.dmabufs[c], scfg_.chunks[c].second));
        std::fprintf(stderr, "[ds] expert slab %llu x %.2f MB (K=2.5) + %llu x %.2f MB (K=3) = %.2f GiB\n", (unsigned long long)n0,
                     b[0] / 1e6, (unsigned long long)n1, b[1] / 1e6, double(off) / (1ull << 30));
    }
    void load_engram() {
        std::ifstream f(o_.dir + "/ds_engram_tables.bin", std::ios::binary);
        char magic[4]; uint32_t V, nl, mn, nh;
        f.read(magic, 4); f.read(reinterpret_cast<char*>(&V), 4); f.read(reinterpret_cast<char*>(&nl), 4);
        f.read(reinterpret_cast<char*>(&mn), 4); f.read(reinterpret_cast<char*>(&nh), 4); f.read(reinterpret_cast<char*>(&pad_id_), 4);
        tmap_.resize(V);
        f.read(reinterpret_cast<char*>(tmap_.data()), V * 4);
        f.read(reinterpret_cast<char*>(mult_), sizeof(mult_));
        f.read(reinterpret_cast<char*>(primes_), sizeof(primes_));
        f.read(reinterpret_cast<char*>(offs_), sizeof(offs_));
        if (!f || std::memcmp(magic, "ENG1", 4) != 0) throw std::runtime_error("engram tables");
        eg_ = new STFile(o_.engram_file.empty() ? o_.dir + "/ngram_embedding.safetensors" : o_.engram_file);
    }

    // ---------------- command helpers
    VkCommandBuffer begin() {
        rec0_ = std::chrono::steady_clock::now();
        auto cb = ctx_.cmd(); vk::Ctx::begin(cb);
        if (o_.prof) {
            if (!qp_) qp_ = ctx_.timestamps(MAXTS);
            vkCmdResetQueryPool(cb, qp_, 0, MAXTS);
            vkCmdWriteTimestamp(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, qp_, 0);
            nts_ = 1; tsec_.assign(1, 0);
        }
        return cb;
    }
    // T1: async submit; the fence is waited before the next command buffer is recorded
    VkFence pend_f_ = VK_NULL_HANDLE;
    VkCommandBuffer pend_cb_ = VK_NULL_HANDLE;
    std::chrono::steady_clock::time_point pend_t0_;
    uint32_t mseq_ = 0;
    void submit_async(VkCommandBuffer cb) {
        vk::Ctx::end(cb);
        pend_t0_ = std::chrono::steady_clock::now();
        t_rec += std::chrono::duration<double>(pend_t0_ - rec0_).count();
        pend_f_ = ctx_.fence();
        ctx_.submit(cb, pend_f_);
        pend_cb_ = cb;
        ++n_submit;
    }
    void finish_pending() {
        if (!pend_f_) return;
        ctx_.wait(pend_f_);
        const double dt_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - pend_t0_).count();
        t_gpu += dt_;
        vkDestroyFence(ctx_.dev, pend_f_, nullptr);
        vkFreeCommandBuffers(ctx_.dev, ctx_.pool, 1, &pend_cb_);
        pend_f_ = VK_NULL_HANDLE;
        eoff_ = 0;
    }
    void wait_mail(uint32_t seq) {   // spin until the router of this (token, layer) published its results
        volatile uint32_t* m = reinterpret_cast<volatile uint32_t*>(rmail_.as<uint8_t>() + 56);
        const auto t0 = std::chrono::steady_clock::now();
        while (*m != seq) {
            __builtin_ia32_pause();
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(10)) throw std::runtime_error("router mailbox timeout");
        }
        std::atomic_thread_fence(std::memory_order_acquire);
    }
    void submit(VkCommandBuffer cb) {
        vk::Ctx::end(cb);
        const auto t0 = std::chrono::steady_clock::now();
        t_rec += std::chrono::duration<double>(t0 - rec0_).count();
        ctx_.run(cb);
        const double dt_ = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        t_gpu += dt_;
        t_phase[phase_] += dt_;
        ++n_submit;
        eoff_ = 0;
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
    void actq(VkCommandBuffer cb, uint64_t x, uint32_t n) { ops(cb, 0, x, 0, 0, 0, n, 0, 0, n / 128); }
    void copyq(VkCommandBuffer cb, uint64_t src, uint64_t dst, uint32_t n) {   // dst = actq(src)
        ops(cb, 7, src, 0, dst, 0, n, 0, 0, n / 128);
        actq(cb, dst, n);
    }
    void rms(VkCommandBuffer cb, uint64_t x, uint64_t w, uint64_t y, uint32_t n) { ops(cb, 1, x, w, y, 0, n, EPS, 0, 1); }
    void lin(VkCommandBuffer cb, const Lin& w, uint64_t x, uint64_t y, bool rnd = true) {
        PcLin pi{x, w.suh, xt_.addr, 0, 1};
        vk::Ctx::dispatch(cb, pLinIn_, &pi, w.k / 128); vk::Ctx::barrier(cb);
        if (w.ks > 1) {
            PcMv6 pm{w.tab, xt_.addr, yt_.addr, w.k / 16 / w.ks, w.n / 16, 0, 0, w.k / w.ks, 0, w.n, 0};
            vk::Ctx::dispatch(cb, pMv6s_, &pm, w.n / 32, 1, w.ks); vk::Ctx::barrier(cb);
        } else {
            PcMv6 pm{w.tab, xt_.addr, yt_.addr, w.k / 16, w.n / 16, 0, 0, 0, 0, 0, 0};
            vk::Ctx::dispatch(cb, pMv6_, &pm, w.n / 32, 1, 1); vk::Ctx::barrier(cb);
        }
        PcLin po{yt_.addr, w.svh, y, rnd ? 1u : 0u, w.ks};
        vk::Ctx::dispatch(cb, pLinOut_, &po, w.n / 128); vk::Ctx::barrier(cb);
    }
    void mv(VkCommandBuffer cb, uint64_t w, uint64_t s, uint64_t x, uint64_t y, uint32_t K_, uint32_t N_, uint32_t fmt, uint32_t outm) {
        PcMv pc{w, s, x, y, K_, fmt, outm, 0};
        vk::Ctx::dispatch(cb, pMv_, &pc, N_ / 8); vk::Ctx::barrier(cb);   // 8 rows (subgroups) per workgroup
    }
    void hc(VkCommandBuffer cb, uint64_t h, uint64_t fn, uint64_t base, uint64_t scale, uint64_t outp) {
        PcHc p0{h, fn, mixes_.addr, base, scale, outp, 0, EPS, HC_EPS, 20};
        vk::Ctx::dispatch(cb, pHc_, &p0, 24); vk::Ctx::barrier(cb);
        PcHc p1 = p0; p1.pass = 1;
        vk::Ctx::dispatch(cb, pHc_, &p1, 1); vk::Ctx::barrier(cb);
    }
    void rope(VkCommandBuffer cb, uint64_t x, uint32_t nheads, uint32_t hd, uint32_t table, bool inverse) {
        ops(cb, 4, x, rope_.addr + table * 256, 0, 0, hd, 0, inverse ? 1u : 0u, nheads);
    }

    // ---------------- RoPE tables for this step: [0] plain theta 1e4 at p, [1] YaRN at p, [2] YaRN at p-1
    static void freqs(float* f, bool yarn) {
        const int dim = 64;
        const double base = yarn ? 160000.0 : 10000.0;
        for (int i = 0; i < 32; ++i) f[i] = float(1.0 / std::pow(base, double(2 * i) / dim));
        if (!yarn) return;
        const double orig = 65536, factor = 16, bf = 32, bs = 1;
        auto cd = [&](double r) { return dim * std::log(orig / (r * 2 * M_PI)) / (2 * std::log(base)); };
        const double low = std::max(std::floor(cd(bf)), 0.0), high = std::min(std::ceil(cd(bs)), double(dim - 1));
        for (int i = 0; i < 32; ++i) {
            const float ramp = std::clamp(float((i - low) / std::max(high - low, 1e-3)), 0.f, 1.f), smooth = 1 - ramp;
            f[i] = f[i] / float(factor) * (1 - smooth) + f[i] * smooth;
        }
    }
    void write_rope(uint32_t p) {
        float fp[32], fy[32];
        freqs(fp, false); freqs(fy, true);
        float* r = rope_.as<float>();
        auto put = [&](int t, const float* f, uint32_t pos) {
            for (int i = 0; i < 32; ++i) { const float a = float(pos) * f[i]; r[t * 64 + 2 * i] = std::cos(a); r[t * 64 + 2 * i + 1] = std::sin(a); }
        };
        put(0, fp, p); put(1, fy, p); put(2, fy, p ? p - 1 : 0);
    }

    // ---------------- Engram: hash ids of the n-grams ending at p, rows from the FP8 table (host side)
    void engram_push(int64_t tok, uint32_t p) {
        if (!o_.engram) return;
        if (ctok_.size() <= p) ctok_.resize(p + 1);
        ctok_[p] = tmap_[size_t(tok)];
    }
    void engram_rows(uint32_t li, uint32_t p, float* out6144) {
        int64_t t[4];
        bool blocked = false;
        for (int s = 0; s < 4; ++s) {
            blocked = blocked || int64_t(p) < s;
            t[s] = blocked ? pad_id_ : ctok_[p - s];
        }
        const std::string nm = "layers." + std::to_string(li == 0 ? 1 : 14) + ".engram.embed.";
        const TRef& wr = eg_->at(nm + "weight");
        const TRef& sr = eg_->at(nm + "scale");
        int64_t roll = t[0] * mult_[li][0];
        int col = 0;
        for (int i = 1; i < 4; ++i) {
            roll ^= t[i] * mult_[li][i];
            for (int hh = 0; hh < 8; ++hh, ++col) {
                const int64_t row = roll % primes_[li][i - 1][hh] + offs_[li][col];
                uint8_t v[256], sc[8];
                if (::pread(eg_->fd, v, 256, off_t(wr.off + uint64_t(row) * 256)) != 256 ||
                    ::pread(eg_->fd, sc, 8, off_t(sr.off + uint64_t(row) * 8)) != 8) throw std::runtime_error("engram row");
                for (int d = 0; d < 256; ++d) {
                    const float s = std::ldexp(1.0f, int(sc[d / 32]) - 127);
                    out6144[col * 256 + d] = bf16r(e4m3f(v[d]) * s);
                }
            }
        }
    }

    // ---------------- expert residency: all of a layer's misses in flight together (io_uring), then wait
    uint64_t slot_addr(SlotId sl) const {
        const uint16_t c = scfg_.slot_chunk[sl];
        return sch_[c].addr + (scfg_.slot_off[sl] - scfg_.chunks[c].first);
    }
    void experts(uint32_t l, const uint32_t* ids, uint32_t n, uint64_t* out, const uint32_t* pf = nullptr, uint32_t pl = 0) {
        std::vector<SlotId> sl(n);   // n: 6 (decode) or a whole wave of experts (wide prefill)
        for (uint32_t k = 0; k < n; ++k) {
            auto r = st_->request(l, ids[k]);
            while (r.slot == kNoSlot) { st_->submit(); st_->reap(true); r = st_->request(l, ids[k]); }
            sl[k] = r.slot;
            if (r.hit) ++hits; else ++misses;
        }
        st_->submit();
        if (pf) {   // speculative reads for the next layer, queued behind this layer's demand reads
            for (uint32_t k = 0; k < o_.prefetch && k < 6; ++k) {
                const auto r = st_->request(pl, pf[k], false, true);
                if (r.slot != kNoSlot && !r.hit) ++pf_issued;
                pf_pred_.push_back(pf[k]);
            }
            st_->submit();
        }
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t k = 0; k < n; ++k)
            while (!st_->cache().ready(sl[k])) {
                st_->reap(true);
                if (!st_->cache().ready(sl[k]) && st_->cache().state(sl[k]) != SlotState::InFlight) {   // failed read: re-request
                    auto r = st_->request(l, ids[k]);
                    sl[k] = r.slot;
                    st_->submit();
                }
            }
        t_io += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        for (uint32_t k = 0; k < n; ++k) out[k] = slot_addr(sl[k]);
    }

    // ---------------- host routing (levers L5 / L8); logits f32[384] are in eg_kv_ (router output)
    void route_host(uint32_t l, uint32_t* ri, float* rw) {
        const float* lg = rlog_.as<float>();
        float sv[E], sel[E];
        for (uint32_t e = 0; e < E; ++e) {
            const float x = lg[e];
            sv[e] = std::sqrt(x > 20.f ? x : std::log1p(std::exp(x)));
            sel[e] = sv[e] + hbias_[l][e];
            if (o_.res_bias > 0) {
                const SlotId q = st_->cache().find(l, e);
                if (q != kNoSlot) sel[e] += o_.res_bias;
            }
        }
        uint32_t idx[6];
        bool used[E] = {};
        for (uint32_t k = 0; k < 6; ++k) {
            uint32_t b = 0; float bv = -1e30f;
            for (uint32_t e = 0; e < E; ++e) if (!used[e] && sel[e] > bv) { bv = sel[e]; b = e; }
            used[b] = true; idx[k] = b;
        }
        if (o_.res_bias > 0) for (uint32_t k = 0; k < 6; ++k) { bool same = false; for (uint32_t q = 0; q < 6; ++q) same |= ri[q] == idx[k]; swapped += !same; }
        float tot = 0;
        for (uint32_t k = 0; k < 6; ++k) tot += sv[idx[k]];
        uint32_t n = 0;
        for (uint32_t k = 0; k < 6; ++k) {
            const float w = sv[idx[k]] / (tot + 1e-20f) * ROUTE_SCALE;
            if (o_.drop_w > 0 && w < o_.drop_w && k >= 2) { ++dropped; continue; }   // keep at least the top 2
            ri[n] = idx[k]; rw[n] = w; ++n;
        }
        nsel_ = n;
    }

    // ---------------- one layer
    // attention sub-block + ffn input + router (and the next layer's predicted router) of layer l
    void recA(VkCommandBuffer& cb, uint32_t l, uint32_t p) {
        const LW& w = lw_[l];
        if (o_.engram && engram_layer(l)) {
            const uint64_t in = eg_in_.addr + (l == 1 ? 0 : 6144 * 4);
            actq(cb, in, 6144);
            mv(cb, w.eg_wkv, w.eg_wkv_s, in, eg_kv_.addr, 6144, 25600, 1, 1);
            PcMisc pg{h_.addr, eg_kv_.addr, w.eg_qk, 0, 2, 0, EPS, 0};
            vk::Ctx::dispatch(cb, pMisc_, &pg, 4); vk::Ctx::barrier(cb);
            mark(cb, 0);
        }
        hc(cb, h_.addr, w.hc_attn_fn, w.hc_attn_base, w.hc_attn_scale, mixA_.addr);
        ops(cb, 2, h_.addr, l == 0 ? premix_.addr : mixF_.addr, xa_.addr, 0, HID, 0, 0, HID / 128);
        rms(cb, xa_.addr, w.attn_norm, xn_.addr, HID);
        mark(cb, 1);
        attention(cb, l, p);
        ops(cb, 3, h_.addr, ao_.addr, mixA_.addr, h2_.addr, HID, 0, 0, HID / 128, HC);
        mark(cb, 10);
        hc(cb, h2_.addr, w.hc_ffn_fn, w.hc_ffn_base, w.hc_ffn_scale, mixF_.addr);
        ops(cb, 2, h2_.addr, mixA_.addr, xf_.addr, 0, HID, 0, 0, HID / 128);
        rms(cb, xf_.addr, w.ffn_norm, xfn_.addr, HID);
        mark(cb, 6);
        // next layer's predicted experts first (into the mailbox at +64 when async), so the host reads a fresh prediction
        if (o_.prefetch && l + 1 < L) {
            mv(cb, lw_[l + 1].gate_w, 0, xfn_.addr, lg2_.addr, HID, E, 0, 0);
            PcMisc p2{lg2_.addr, lw_[l + 1].gate_b, 0, o_.onecb ? rmail_.addr + 64 : route2_.addr, 0, 0, 0, ROUTE_SCALE};
            vk::Ctx::dispatch(cb, pMisc_, &p2, 1); vk::Ctx::barrier(cb);
        }
        mv(cb, w.gate_w, 0, xfn_.addr, rlog_.addr, HID, E, 0, 0);
        ++mseq_;
        PcMisc pr{rlog_.addr, w.gate_b, 0, o_.onecb ? rmail_.addr : route_.addr, 0, mseq_, 0, ROUTE_SCALE};
        vk::Ctx::dispatch(cb, pMisc_, &pr, 1); vk::Ctx::barrier(cb);
        // shared expert (depends only on the ffn input): runs on the GPU while the host issues this layer's reads
        copyq(cb, xfn_.addr, xq_.addr, HID);
        lin(cb, w.sh1, xq_.addr, shg_.addr);
        lin(cb, w.sh3, xq_.addr, shu_.addr);
        ops(cb, 5, shg_.addr, shu_.addr, shh_.addr, 0, FFN, 0, 0, FFN / 128);
        actq(cb, shh_.addr, FFN);
        lin(cb, w.sh2, shh_.addr, shy_.addr);
        mark(cb, 7);
    }

    // host: routing levers, prefetch accounting, expert reads (all of layer l's misses in flight together)
    void dump_act(uint32_t l) {   // S37 L7: hd of layer l is final once layer l+1's router (same cb, later) published
        if (o_.act_dump.empty()) return;
        if (!adf_) adf_ = std::fopen(o_.act_dump.c_str(), "wb");
        const float* hd = ex_hd_.as<float>();
        float en[6 * 18] = {};
        for (uint32_t e = 0; e < 6; ++e)
            for (uint32_t n = 0; n < FFN; ++n) en[e * 18 + n / 128] += hd[e * FFN + n] * hd[e * FFN + n];
        const uint16_t l16 = uint16_t(l);
        std::fwrite(&l16, 2, 1, adf_); std::fwrite(en, 4, 6 * 18, adf_);
    }
    std::FILE* adf_ = nullptr;
    void route_and_load(uint32_t l) {
        st_->cache().set_layer(l);
        if (l > 0) dump_act(l - 1);
        uint32_t riv[6]; float rwv[6];
        {   // copy out of the mailbox (uncached) / the cached route buffer
            const uint8_t* src = o_.onecb ? rmail_.as<uint8_t>() : route_.as<uint8_t>();
            std::memcpy(riv, src, 24); std::memcpy(rwv, src + 32, 24);
        }
        uint32_t* ri = riv;
        float* rw = rwv;
        nsel_ = 6;
        if (o_.drop_w > 0 || o_.res_bias > 0) route_host(l, ri, rw);
        uint64_t* sl = slots_.as<uint64_t>();
        float* wt = wt_.as<float>();
        if (!pf_pred_.empty()) {
            for (uint32_t k = 0; k < nsel_; ++k) pf_used += std::find(pf_pred_.begin(), pf_pred_.end(), ri[k]) != pf_pred_.end();
            pf_pred_.clear();
        }
        uint32_t pfv[6];
        if (l + 1 < L && o_.prefetch) std::memcpy(pfv, o_.onecb ? rmail_.as<uint8_t>() + 64 : route2_.as<uint8_t>(), 24);
        if (!o_.trace.empty()) {
            if (!trf_) trf_ = std::fopen(o_.trace.c_str(), "wb");
            const uint16_t l16 = uint16_t(l); const uint8_t n8 = uint8_t(nsel_);
            std::fwrite(&l16, 2, 1, trf_); std::fwrite(&n8, 1, 1, trf_);
            for (uint32_t k = 0; k < nsel_; ++k) { const uint16_t e16 = uint16_t(ri[k]); std::fwrite(&e16, 2, 1, trf_); }
            std::fwrite(rw, 4, nsel_, trf_);
            // v2: top-16 candidates by selection score (sqrt(softplus(l)) + bias) with their raw scores
            const float* lg = rlog_.as<float>();
            std::pair<float, uint16_t> cand[E];
            float svv[E];
            for (uint32_t e = 0; e < E; ++e) { const float x = lg[e]; svv[e] = std::sqrt(x > 20.f ? x : std::log1p(std::exp(x))); cand[e] = {svv[e] + hbias_[l][e], uint16_t(e)}; }
            std::partial_sort(cand, cand + 16, cand + E, [](auto& x, auto& y) { return x.first > y.first; });
            for (int k = 0; k < 16; ++k) { std::fwrite(&cand[k].second, 2, 1, trf_); std::fwrite(&svv[cand[k].second], 4, 1, trf_); }
        }
        experts(l, ri, nsel_, sl, l + 1 < L && o_.prefetch ? pfv : nullptr, l + 1);
        for (uint32_t k = 0; k < nsel_; ++k) wt[k] = rw[k];
        for (uint32_t k = nsel_; k < 6; ++k) { sl[k] = 0; wt[k] = 0; }   // skipped slots: kernels ignore slot 0
    }

    // routed experts + shared expert + hc_post of layer l
    void recB(VkCommandBuffer& cb, uint32_t l) {
        const LW& w = lw_[l];
        const int kv = K2_[l] == 6 ? 1 : 0;
        const uint32_t TB = 737280u * K2_[l], HDR = 14852, W1_TR = HDR, W2_TR = HDR + TB + HDR, W3_TR = W2_TR + TB + HDR;
        PcHad ph{xq_.addr, slots_.addr, ex_xt_.addr};
        vk::Ctx::dispatch(cb, pHad_[kv], &ph, HID / 128, 2, 6); vk::Ctx::barrier(cb);
        PcMv6 pgu{slots_.addr, ex_xt_.addr, ex_pre_.addr, HID / 16, FFN / 16, W1_TR, W3_TR, 2 * HID, HID, 2 * FFN, FFN};
        vk::Ctx::dispatch(cb, pXmv_[kv], &pgu, FFN / 32, 2, 6); vk::Ctx::barrier(cb);
        PcAct pa{ex_pre_.addr, slots_.addr, ex_hd_.addr, wt_.addr};
        vk::Ctx::dispatch(cb, pAct_[kv], &pa, FFN / 128, 6); vk::Ctx::barrier(cb);
        PcMv6 pdn{slots_.addr, ex_hd_.addr, ex_yd_.addr, FFN / 16, HID / 16, W2_TR, W2_TR, FFN, 0, HID, 0};
        vk::Ctx::dispatch(cb, pXmv_[kv], &pdn, HID / 32, 1, 6); vk::Ctx::barrier(cb);
        PcCmb pc{ex_yd_.addr, slots_.addr, wt_.addr, ysum_.addr, 6, 0};
        vk::Ctx::dispatch(cb, pCmb_[kv], &pc, HID / 128); vk::Ctx::barrier(cb);
        mark(cb, 8);
        ops(cb, 8, ysum_.addr, shy_.addr, ffo_.addr, 0, HID, 0, 0, HID / 128);
        mark(cb, 9);
        ops(cb, 3, h2_.addr, ffo_.addr, mixF_.addr, h_.addr, HID, 0, 0, HID / 128, HC);
        mark(cb, 10);
    }

    void index_select(VkCommandBuffer& cb, uint32_t l, uint32_t p, uint32_t clen) {
        const LW& w = lw_[l];
        const uint32_t rt = 1;   // index source layers all compress (YaRN table at p)
        lin(cb, w.idx_wq_b, qrq_.addr, qi_.addr);              // FP8 linear on the act-quantized qr
        rope(cb, qi_.addr, 32, 128, rt, false);
        ops(cb, 6, qi_.addr, 0, 0, 0, 4096, 0, 32, 4096 / 128);  // FP4, E8M0 per 32
        mv(cb, w.idx_wproj, 0, xn_.addr, iw_.addr, HID, 32, 0, 1);
        const uint32_t src = kv_src_of(l) , si = src == 2 ? 0 : src == 8 ? 1 : src == 14 ? 2 : 3;
        PcIsc pc{qi_.addr, kidx_.addr + uint64_t(si) * o_.max_ctx * 128 * 4, iw_.addr, isc_.addr, clen, 0};
        // weights * (softmax_scale * n_heads^-0.5) in bf16, done on the host-visible buffer after the GPU wrote it
        submit(cb);
        float* iw = iw_.as<float>();
        for (int h = 0; h < 32; ++h) iw[h] = bf16r(iw[h] * (1.0f / std::sqrt(128.0f) / std::sqrt(32.0f)));
        cb = begin();
        vk::Ctx::dispatch(cb, pIsc_, &pc, (clen + 63) / 64); vk::Ctx::barrier(cb);
        submit(cb);
        std::vector<float> sc(isc_.as<float>(), isc_.as<float>() + clen);
        if (l == CAND_SRC) {
            const uint32_t nb = (clen + CAND_BS - 1) / CAND_BS, last = (clen - 1) / CAND_BS;
            cand_.assign(nb, 1);
            if (nb > CAND_BLOCKS) {
                std::vector<std::pair<float, uint32_t>> bsc(nb);
                for (uint32_t b = 0; b < nb; ++b) {
                    float m = -INFINITY;
                    for (uint32_t t = b * CAND_BS; t < std::min(clen, (b + 1) * CAND_BS); ++t) m = std::max(m, sc[t]);
                    bsc[b] = {b == last ? INFINITY : m, b};
                }
                std::nth_element(bsc.begin(), bsc.begin() + CAND_BLOCKS, bsc.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
                std::fill(cand_.begin(), cand_.end(), 0);
                for (uint32_t i = 0; i < CAND_BLOCKS; ++i) cand_[bsc[i].second] = 1;
            }
        } else if (l > CAND_SRC) {
            for (uint32_t t = 0; t < clen; ++t) if (t / CAND_BS >= cand_.size() || !cand_[t / CAND_BS]) sc[t] = -INFINITY;
        }
        std::vector<std::pair<float, uint32_t>> v(clen);
        for (uint32_t t = 0; t < clen; ++t) v[t] = {sc[t], t};
        std::nth_element(v.begin(), v.begin() + IDX_TOPK, v.end(), [](auto& a, auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
        sel_[l].resize(IDX_TOPK);
        for (uint32_t i = 0; i < IDX_TOPK; ++i) sel_[l][i] = v[i].second;
        std::sort(sel_[l].begin(), sel_[l].end());
        cb = begin();
        (void)p;
    }

    void attention(VkCommandBuffer& cb, uint32_t l, uint32_t p) {
        const LW& w = lw_[l];
        const int r = RATIO[l];
        const uint32_t rt = r == 0 ? 0 : 1;           // rope table for this layer at p
        copyq(cb, xn_.addr, xq_.addr, HID);
        lin(cb, w.wq_a, xq_.addr, qa_.addr);
        rms(cb, qa_.addr, w.q_norm, qr_.addr, QR);
        copyq(cb, qr_.addr, qrq_.addr, QR);
        lin(cb, w.wq_b, qrq_.addr, q_.addr);
        rope(cb, q_.addr, NH, HD, rt, false);
        mark(cb, 2);
        // window KV row p % 128
        const uint64_t ring = ring_.addr + uint64_t(l) * WIN * HD * 4, row = ring + uint64_t(p % WIN) * HD * 4;
        lin(cb, w.wkv, xq_.addr, kvt_.addr);
        rms(cb, kvt_.addr, w.kv_norm, row, HD);
        rope(cb, row, 1, HD, rt, false);
        actq(cb, row, HD);
        // compressed KV (kv sources write; every ratio > 0 layer reads its source's cache)
        uint32_t clen = 0;
        uint64_t ckv = 0;
        if (r > 0) {
            const uint32_t src = kv_src_of(l), si = src == 2 ? 0 : src == 8 ? 1 : src == 14 ? 2 : 3;
            ckv = ckv_.addr + uint64_t(si) * o_.max_ctx * HD * 4;
            clen = (p + 1) / uint32_t(r);
            if (kv_source(l)) {
                bool have = false;
                if (r == 1) {
                    mv(cb, w.cmp_wkv, 0, xn_.addr, lat_.addr, HID, HD, 0, 1);
                    have = true;
                } else {
                    mv(cb, w.cmp_wkv, 0, xn_.addr, cmp_a_.addr, HID, HD, 0, 0);
                    mv(cb, w.cmp_wgate, 0, xn_.addr, cmp_b_.addr, HID, HD, 0, 0);
                    const bool done = (p + 1) % 2 == 0;
                    PcMisc pc{cmp_a_.addr, cmp_b_.addr, cstate_.addr + uint64_t(si) * 2048 * 4, lat_.addr, 1, (p % 2) | (done ? 256u : 0u), 0, 0};
                    vk::Ctx::dispatch(cb, pMisc_, &pc, 1); vk::Ctx::barrier(cb);
                    have = done;
                }
                if (have) {
                    const uint32_t g = p / uint32_t(r);
                    const uint64_t crow = ckv + uint64_t(g) * HD * 4;
                    rms(cb, lat_.addr, w.cmp_norm, crow, HD);           // latent (pre-RoPE), stored in place
                    // indexer key (owns_k): k_norm(wk(latent)), RoPE, FP4 (E8M0 / 32)
                    const uint64_t krow = kidx_.addr + (uint64_t(si) * o_.max_ctx + g) * 128 * 4;
                    mv(cb, w.idx_wk, 0, crow, kk_.addr, HD, 128, 0, 1);
                    rms(cb, kk_.addr, w.idx_knorm, krow, 128);
                    const uint32_t ct = r == 2 ? 2 : 1;                 // group position p + 1 - ratio
                    rope(cb, krow, 1, 128, ct, false);
                    ops(cb, 6, krow, 0, 0, 0, 128, 0, 32, 1);
                    rope(cb, crow, 1, HD, ct, false);
                    ops(cb, 6, crow, 0, 0, 0, HD, 0, 16, HD / 128);
                }
            }
        }
        // compressed positions to attend: the index source's top-512 (all of them while clen <= 512)
        const std::vector<uint32_t>* sel = nullptr;
        if (r > 0 && clen > 0) {
            const uint32_t is = index_src_of(l);
            if (l == is) {
                if (clen <= IDX_TOPK) {
                    sel_[l].resize(clen);
                    for (uint32_t g = 0; g < clen; ++g) sel_[l][g] = g;
                    if (l == CAND_SRC) cand_.assign((clen + CAND_BS - 1) / CAND_BS, 1);
                } else {
                    index_select(cb, l, p, clen);
                }
            }
            sel = &sel_[is];
        }
        uint32_t* ix = idx_.as<uint32_t>();
        const uint32_t oldest = p % WIN + 1;
        uint32_t n = 0;
        for (uint32_t k = 0; k < WIN; ++k) {
            const uint32_t slot = (oldest + k) % WIN;
            ix[n++] = slot > p ? 0x80000000u : slot;
        }
        if (sel) for (uint32_t g : *sel) ix[n++] = 0x40000000u | g;
        mark(cb, 3);
        PcAttn pa{q_.addr, ring, ckv ? ckv : ring, idx_.addr, w.sink, ob_.addr, n, 1.0f / std::sqrt(float(HD))};
        vk::Ctx::dispatch(cb, pAttn_, &pa, NH); vk::Ctx::barrier(cb);
        mark(cb, 4);
        rope(cb, ob_.addr, NH, HD, rt, true);
        actq(cb, ob_.addr, NH * HD);
        {   // wo_a, all 8 groups in one linear: H128 blocks never cross a 4096 slice, so per-slice math is unchanged
            PcLin pi{ob_.addr, w.woa_suh, xt_.addr, 0, 1};
            vk::Ctx::dispatch(cb, pLinIn_, &pi, OG * 4096 / 128); vk::Ctx::barrier(cb);
            PcMv6 pm{w.woa_tab, xt_.addr, yt_.addr, 4096 / 16, OR / 16, 0, 0, 4096, 0, OR, 0};
            vk::Ctx::dispatch(cb, pMv6_, &pm, OR / 32, 1, OG); vk::Ctx::barrier(cb);
            PcLin po{yt_.addr, w.woa_svh, oa_.addr, 1u, 1};
            vk::Ctx::dispatch(cb, pLinOut_, &po, OG * OR / 128); vk::Ctx::barrier(cb);
        }
        copyq(cb, oa_.addr, oaq_.addr, OG * OR);
        lin(cb, w.wo_b, oaq_.addr, ao_.addr);
        mark(cb, 5);
    }
};

}  // namespace ps5lm::ds
