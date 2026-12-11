// glm_flash_decode -- the GLM-5.3-Flash flash engine (glm_flash.hpp, fork of the Qwen flash engine) behind the glm_decode
// protocol: same flags for the shared options, same --serve line protocol (tools/glm_server.py --bin).
//   glm_decode --dir DIR --shaders DIR [--pack glm205] [--pool-mib N] [--max-ctx N] --ids 1,2,3 [--gen N] [--eos ID]
//   glm_decode ... --ids-file F --dump LOGITS.f16   (every line = one sequence from position 0; fp16 logits of every
//                                                     position, comparable with tools/glm/ref_glm.py)
// Prompt ids go through the decode path one by one (M1: no wide prefill). Generated ids on stdout, timings on stderr.
#include <array>
#include "ps5lm/glm_flash.hpp"
#include "ps5lm/session_store_glm.hpp"

#include <chrono>
#include <csignal>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

static std::vector<int64_t> parse_ids(const std::string& s) {
    std::vector<int64_t> v;
    size_t p = 0;
    while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); if (q > p) v.push_back(std::stoll(s.substr(p, q - p))); p = q + 1; }
    return v;
}

// ---------------------------------------------------------------- --serve: the ps5lm_server.py line protocol
//   -> READY max_ctx=N vocab=V model=glm-5.3-flash
//   <- G n= t= p= k= m= r= pp= fp= s= snap= stop=a,b ids=...   (generate)   -> T <id> ... then D k=v ...
//   <- X (cancel the running generation)    <- I (info line)
// The engine keeps its state between requests: ids that extend the previous sequence prefill only the new tokens;
// anything else resets the KDA state and prefills from 0 (KDA state cannot be rewound).
#include <cctype>
#include <poll.h>
#include <sys/mman.h>
#include <random>
#include <sstream>
#include <unordered_map>

static bool g_wide = true;   // wide (layer-major) prefill for prompts; --no-wide = one decode step per prompt token

static bool cancel_pending() {   // a pending "X" on stdin (read and consumed); other lines are not expected mid-generation
    pollfd pf{0, POLLIN, 0};
    if (::poll(&pf, 1, 0) <= 0) return false;
    char buf[64];
    const ssize_t n = ::read(0, buf, sizeof buf);
    return n > 0 && std::memchr(buf, 'X', size_t(n)) != nullptr;
}

static uint32_t sample(std::vector<float>& lg, double t, double tp, int tk, double mp, double rp, double pp, double fp,
                       const std::vector<int64_t>& ctx, const std::unordered_map<int64_t, int>& gen_cnt, std::mt19937_64& rng) {
    if (rp != 1.0) for (int64_t id : ctx) { if (id < 0 || size_t(id) >= lg.size()) continue;   // image tokens (virtual ids)
                                            float& x = lg[size_t(id)]; x = x > 0 ? float(x / rp) : float(x * rp); }   // prompt + output
    for (auto& [id, c] : gen_cnt) lg[size_t(id)] -= float(pp + fp * c);                                            // output only (S34)
    if (t <= 0) return uint32_t(std::max_element(lg.begin(), lg.end()) - lg.begin());
    std::vector<std::pair<float, uint32_t>> c(lg.size());
    for (size_t i = 0; i < lg.size(); ++i) c[i] = {float(lg[i] / t), uint32_t(i)};
    const size_t keep = tk > 0 ? std::min<size_t>(size_t(tk), c.size()) : std::min<size_t>(1024, c.size());
    std::partial_sort(c.begin(), c.begin() + keep, c.end(), [](auto& a, auto& b) { return a.first > b.first; });
    c.resize(keep);
    const float mx = c[0].first;
    double z = 0;
    for (auto& e : c) { e.first = std::exp(e.first - mx); z += e.first; }
    double acc = 0;
    size_t n = 0;
    for (; n < c.size(); ++n) {
        if (mp > 0 && c[n].first / c[0].first < mp) break;
        acc += c[n].first / z;
        if (acc >= tp) { ++n; break; }
    }
    n = std::max<size_t>(n, 1);
    double tot = 0;
    for (size_t i = 0; i < n; ++i) tot += c[i].first;
    double r = std::uniform_real_distribution<double>(0, tot)(rng);
    for (size_t i = 0; i < n; ++i) { r -= c[i].first; if (r <= 0) return c[i].second; }
    return c[n - 1].second;
}

// 2026-11-20 MTP confidence gate (port of the Qwen engine's S18 --spec-gate, made adaptive). A draft is verified only if
// that is expected to be faster than a plain step: (1 + P(accept | confidence bin)) * t_step > t_verify. Fixed mode
// (--mtp-gate p >= 0): verify iff the bin centre >= p. Adaptive (default, --mtp-gate -1): acceptance per bin and both
// times are measured online (EMA 0.3; the first verify records the command buffer and is not timed); priors acc = bin
// centre, t_verify = 1.6 t_step. A bin that is not verified is re-measured every 16th decision, and a plain step is
// forced after 32 verifies, so no estimate goes stale (window 56: one slow first verify had stalled the gate).
static constexpr uint32_t kGateBins = 10;
struct MtpGate {
    double fixed = -1.0;
    double acc_n[kGateBins] = {}, acc_k[kGateBins] = {};
    double t_step = 0, t_ver = 0;
    uint32_t skip_run[kGateBins] = {}, ver_run = 0, n_ver = 0;
    unsigned long long plain = 0;
    double acc(uint32_t b) const { return (acc_k[b] + 2.0 * (b + 0.5) / kGateBins) / (acc_n[b] + 2.0); }
    bool verify(uint32_t b) {
        if (fixed >= 0) return (b + 0.5) / kGateBins >= fixed;
        if (ver_run >= 32) { ver_run = 0; return false; }   // refresh t_step
        const double ts = t_step > 0 ? t_step : (t_ver > 0 ? t_ver / 1.6 : 0);
        const bool v = ts <= 0 || t_ver <= 0 || (1.0 + acc(b)) * ts > t_ver;
        if (!v && ++skip_run[b] >= 16) { skip_run[b] = 0; ++ver_run; return true; }   // re-measure this bin
        if (v) { skip_run[b] = 0; ++ver_run; }
        return v;
    }
    void result(uint32_t b, bool ok) { acc_n[b] = 0.98 * acc_n[b] + 1.0; acc_k[b] = 0.98 * acc_k[b] + (ok ? 1.0 : 0.0); }
    void step_ms(double ms) { t_step = t_step > 0 ? 0.7 * t_step + 0.3 * ms : ms; }
    void verify_ms(double ms) { if (n_ver++ == 0) return; t_ver = t_ver > 0 ? 0.7 * t_ver + 0.3 * ms : ms; }
};
static MtpGate g_gate;
// 2026-12-07 Prompt Lookup Decoding (--pld N): zero-cost n-gram draft from the conversation history verified by verify2.
// Exact for both greedy and stochastic sampling (deterministic draft d accepted iff y ~ p(.|x) equals d).
struct Pld {
    uint32_t min_match = 0;
    std::vector<int64_t> s;
    std::unordered_map<uint64_t, uint32_t> last;
    double ema = 0.75;
    uint32_t skipped = 0, cur_n = 0;
    uint64_t cycles = 0, drafted = 0, accepted = 0, matches = 0;
    static uint64_t hash(const int64_t* g, uint32_t n) {
        uint64_t h = 0x243F6A8885A308D3ull;
        for (uint32_t i = 0; i < n; ++i) { h ^= uint64_t(g[i]); h *= 0x100000001B3ull; h ^= h >> 29; }
        return h;
    }
    void clear() { s.clear(); last.clear(); }
    void sync(const ps5lm::glmf::FlashEngine& e) {
        const uint32_t n = e.pos();
        if (n < s.size() || (!s.empty() && e.token_at(uint32_t(s.size() - 1)) != s.back())) clear();
        s.reserve(n + 64);
        for (uint32_t i = uint32_t(s.size()); i < n; ++i) {
            s.push_back(e.token_at(i));
            if (s.size() > min_match) last[hash(&s[s.size() - 1 - min_match], min_match)] = uint32_t(s.size() - 2);
        }
    }
    uint32_t propose(int64_t cur, uint32_t maxn, int64_t* out) {
        cur_n = 0;
        if (!min_match || min_match > 32 || s.size() + 1 < size_t(min_match) + 1 || !maxn) return 0;
        int64_t g[32];
        for (uint32_t i = 0; i + 1 < min_match; ++i) g[i] = s[s.size() - (min_match - 1) + i];
        g[min_match - 1] = cur;
        const auto it = last.find(hash(g, min_match));
        if (it == last.end()) return 0;
        const uint32_t j = it->second;
        for (uint32_t i = 0; i < min_match; ++i) if (s[j + 1 - min_match + i] != g[i]) return 0;
        ++matches;
        if (ema < 0.65) {  // GLM T=2 verify2 break-even is ~0.65 (measured 2026-12-07)
            if (++skipped < 16) return 0;
            maxn = 1;
        }
        skipped = 0;
        uint32_t n = 0;
        for (; n < maxn; ++n) {
            const size_t q = size_t(j) + 1 + n;
            if (q < s.size()) out[n] = s[q];
            else if (q == s.size()) out[n] = cur;
            else break;
        }
        return cur_n = n;
    }
    void report(uint32_t m) {
        if (!cur_n) return;
        ++cycles; drafted += cur_n; accepted += std::min(m, cur_n);
        ema = 0.8 * ema + 0.2 * double(std::min(m, cur_n)) / double(cur_n);
        cur_n = 0;
    }
};
static Pld g_pld;
static bool g_dump_mtp = false;   // --dump-mtp: teacher-forced dump through the 2-token verify (quality of the MTP routing)
static ps5lm::glmf::SessionStore::Opt g_so;   // S25 --kv-store: conversations on the SSD (resume instead of re-prefill)
static int serve_loop(const ps5lm::glmf::EngineOptions& o) {
    ps5lm::glmf::FlashEngine eng(o);
    ps5lm::glmf::SessionStore store;
    if (!g_so.root.empty()) store.open(eng, g_so);
    // S34: the served engine never swaps (its pages locked as they fault in); swap stays the margin for the daemons
    if (::mlockall(MCL_CURRENT | MCL_FUTURE | MCL_ONFAULT) != 0) std::fprintf(stderr, "[glm] mlockall failed (continuing)\n");
    // flash engine S14: the expert pool survives restarts (most valuable first; a missing file = cold start)
    const std::string resid = o.dir + "/residency_glmf.txt";
    {
        const auto tw = std::chrono::steady_clock::now();
        const uint32_t n = eng.warm(resid);
        std::fprintf(stderr, "[glm] pool warmed: %u experts from %s (%.1f s)\n", n, resid.c_str(),
                     std::chrono::duration<double>(std::chrono::steady_clock::now() - tw).count());
    }
    std::printf("READY max_ctx=%u vocab=%u model=glm-5.3-flash vision=%d\n", eng.max_ctx(), eng.vocab(), eng.vision() ? 1 : 0);
    std::fflush(stdout);
    std::vector<int64_t> seq;   // tokens whose effect is in the engine state (positions 0..seq.size()-1)
    std::vector<float> lg;
    uint64_t nreq = 0;
    std::string line;
    char lbuf[1 << 20];
    using C = std::chrono::steady_clock;
    while (std::fgets(lbuf, sizeof lbuf, stdin)) {
        line.assign(lbuf);
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        if (line.empty() || line == "X") continue;
        if (line == "Q") break;   // server shutdown
        if (line == "I") {
            std::printf("I ctx=%zu requests=%llu hits=%llu misses=%llu io_s=%.1f gpu_s=%.1f\n", seq.size(), (unsigned long long)nreq,
                        (unsigned long long)eng.hits, (unsigned long long)eng.misses, eng.t_io, eng.t_gpu);
            std::fflush(stdout);
            continue;
        }
        if (line[0] == 'V' && line.size() > 1 && line[1] == ' ') {   // 2026-11-18: V h= rows= grids=TxHxW,... path=
            std::unordered_map<std::string, std::string> kv;
            std::istringstream ss(line.substr(2));
            std::string tok;
            while (ss >> tok) { const size_t q = tok.find('='); if (q != std::string::npos) kv[tok.substr(0, q)] = tok.substr(q + 1); }
            std::string r;
            try {
                std::vector<std::array<int, 3>> grids;
                std::istringstream gs(kv["grids"]);
                std::string g;
                while (std::getline(gs, g, ',')) { int t = 0, h = 0, w = 0; if (std::sscanf(g.c_str(), "%dx%dx%d", &t, &h, &w) == 3) grids.push_back({t, h, w}); }
                r = eng.vision_encode(uint32_t(std::stoul(kv["h"])), uint32_t(std::stoul(kv["rows"])), grids, kv["path"]);
            } catch (const std::exception& ex) { r = std::string("VERR ") + ex.what(); }
            std::printf("%s\n", r.c_str());
            std::fflush(stdout);
            continue;
        }
        if (line[0] != 'G') { std::printf("E unknown command\n"); std::fflush(stdout); continue; }
        std::unordered_map<std::string, std::string> kv;
        std::istringstream ss(line.substr(1));
        std::string tok;
        while (ss >> tok) { const size_t q = tok.find('='); if (q != std::string::npos) kv[tok.substr(0, q)] = tok.substr(q + 1); }
        auto num = [&](const char* k, double d) { auto it = kv.find(k); return it == kv.end() || it->second.empty() ? d : std::stod(it->second); };
        const std::vector<int64_t> ids = parse_ids(kv["ids"]), stops = parse_ids(kv["stop"]);
        const int n_max = int(num("n", 256));
        std::mt19937_64 rng(uint64_t(num("s", 0)));
        ++nreq;
        const auto t0 = C::now();
        const uint64_t h0 = eng.hits, m0 = eng.misses;
        // prefix reuse: only an extension of what the state already holds
        size_t reuse = 0;
        if (ids.size() > seq.size() && std::equal(seq.begin(), seq.end(), ids.begin())) reuse = seq.size();
        else { eng.reset(); seq.clear(); g_pld.clear(); }
        size_t sys_end = 0;   // the system / tools block (the server's first snapshot position)
        if (store.on() && ids.size() > 1) {   // S25: the longest stored resume point of any conversation, when it beats the live state
            const auto h = store.best(ids, ids.size() - 1);
            if (h.s >= 0 && h.pos >= reuse + store.opt().min_gain) {
                try {
                    store.load(eng, h);
                    seq.assign(ids.begin(), ids.begin() + h.pos);
                    g_pld.clear();
                    reuse = h.pos;
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[glm] session load failed (%s): prefill instead\n", ex.what());
                    store.drop(h.s);
                    eng.reset(); seq.clear(); g_pld.clear(); reuse = 0;
                }
            }
            for (int64_t sp : parse_ids(kv["snap"])) if (sp > 0 && size_t(sp) < ids.size()) { sys_end = size_t(sp); break; }
            store.bind(ids, sys_end);
        }
        // 2026-11-18: a resume point AT the end of the system/tools block (shared by every new conversation). The port never
        // took one: the store held only end-of-prompt states (they include that chat's own first message), so each new chat
        // re-prefilled the same ~1,045-token block (4.3 s TTFT). The prefill chunk now ends at sys_end (chunking is
        // bit-identical, P4) and that state is committed; the next chat resumes from it in ~0.1 s.
        const bool sys_ck = store.on() && sys_end >= reuse + store.opt().min_gain && sys_end + 1 < ids.size();
        size_t last_commit = reuse;
        std::string reason = "length";
        uint32_t nxt = 0;
        bool cancelled = false;
        if (ids.size() > eng.max_ctx()) reason = "context";
        // wide prefill (layer-major chunks) for the new prompt tokens; the decode path for a single new token
        for (size_t i = reuse; reason != "context" && i < ids.size();) {
            const size_t left = ids.size() - i;
            if (g_wide && left >= 2) {
                uint32_t n = uint32_t(std::min<size_t>(left, eng.chunk()));
                if (sys_ck && i < sys_end && i + n > sys_end && sys_end - i >= 2) n = uint32_t(sys_end - i);
                nxt = eng.prefill(ids.data() + i, n, uint32_t(i), i + n == ids.size() ? &lg : nullptr);
                seq.insert(seq.end(), ids.begin() + i, ids.begin() + i + n);
                if (sys_ck && i + n == sys_end) { store.commit(eng, true); last_commit = i + n; }
                else if (store.on() && store.opt().every && i + n - last_commit >= store.opt().every) { store.commit(eng, true); last_commit = i + n; }
                i += n;
            } else {
                nxt = eng.step(ids[i], uint32_t(i), i + 1 == ids.size() ? &lg : nullptr);
                seq.push_back(ids[i]);
                ++i;
            }
            std::printf("P %zu %zu\n", i - reuse, ids.size() - reuse); std::fflush(stdout);
            if (cancel_pending()) { cancelled = true; reason = "cancel"; break; }
        }
        const auto t1 = C::now();
        const double g1 = eng.t_gpu, i1 = eng.t_io;   // gen-phase GPU / expert-wait seconds
        const auto s1 = eng.stats();
        const unsigned long long plain0 = g_gate.plain;   // gen-phase deltas: GPU-pure, gate waits, displaced weight
        const uint64_t pld_c0 = g_pld.cycles, pld_a0 = g_pld.accepted;
        int gen = 0;
        std::unordered_map<int64_t, int> gen_cnt;
        if (!cancelled && reason != "context") {
            std::vector<int64_t> ctxv = seq;
            if (eng.mtp_on()) {   // MTP: x = the next token (sampled, not yet processed); draft d; verify (x, d); exact acceptance
                auto smp = [&](std::vector<float>& l) {
                    return sample(l, num("t", 0), num("p", 1), int(num("k", 0)), num("m", 0), num("r", 1), num("pp", 0), num("fp", 0), ctxv, gen_cnt, rng);
                };
                auto emit = [&](uint32_t t) {   // false = stop generating after t
                    std::printf("T %u\n", t);
                    std::fflush(stdout);
                    ++gen;
                    if (std::find(stops.begin(), stops.end(), int64_t(t)) != stops.end()) { reason = "stop"; return false; }
                    if (gen >= n_max) { reason = "length"; return false; }
                    if (cancel_pending()) { reason = "cancel"; return false; }
                    return true;
                };
                std::vector<float> lgA, lgB;
                uint32_t x = smp(lg);
                int64_t fill = -1;
                bool go = emit(x);
                while (go) {
                    const uint32_t p = uint32_t(seq.size());
                    if (p + 2 >= eng.max_ctx()) { reason = "context"; break; }
                    const uint32_t d = eng.mtp_draft(x, p - 1, fill);
                    const float cf = eng.mtp_conf();
                    const uint32_t bin = std::min<uint32_t>(kGateBins - 1, uint32_t(cf * kGateBins));
                    if (!g_gate.verify(bin)) {   // S18 gate: a plain step for x; the draft only filled its MTP row
                        const auto ts0 = C::now();
                        eng.step(x, p, &lgA);
                        g_gate.step_ms(1e3 * std::chrono::duration<double>(C::now() - ts0).count());
                        ++g_gate.plain;
                        seq.push_back(x); ctxv.push_back(x); ++gen_cnt[x];
                        x = smp(lgA);
                        fill = -1;
                        go = emit(x);
                        continue;
                    }
                    const auto tv0 = C::now();
                    eng.verify2(x, d, p, lgA, lgB);
                    g_gate.verify_ms(1e3 * std::chrono::duration<double>(C::now() - tv0).count());
                    seq.push_back(x); ctxv.push_back(x); ++gen_cnt[x];
                    const uint32_t y = smp(lgA);
                    g_gate.result(bin, y == d);
                    if (y == d) {   // accepted: d is in the state; the token after it comes from lgB
                        eng.verify_accept();
                        seq.push_back(d); ctxv.push_back(d); ++gen_cnt[d];
                        if (!(go = emit(y))) break;
                        x = smp(lgB);
                        fill = d;
                    } else {
                        eng.verify_reject();
                        x = y;
                        fill = -1;
                    }
                    go = emit(x);
                }
            } else if (g_pld.min_match > 0 && eng.verify_on()) {   // 2026-12-07 PLD: zero-cost n-gram draft verified by verify2
                auto smp = [&](std::vector<float>& l) {
                    return sample(l, num("t", 0), num("p", 1), int(num("k", 0)), num("m", 0), num("r", 1), num("pp", 0), num("fp", 0), ctxv, gen_cnt, rng);
                };
                auto emit = [&](uint32_t t) {
                    std::printf("T %u\n", t);
                    std::fflush(stdout);
                    ++gen;
                    if (std::find(stops.begin(), stops.end(), int64_t(t)) != stops.end()) { reason = "stop"; return false; }
                    if (gen >= n_max) { reason = "length"; return false; }
                    if (cancel_pending()) { reason = "cancel"; return false; }
                    return true;
                };
                std::vector<float> lgA, lgB;
                uint32_t x = smp(lg);
                bool go = emit(x);
                while (go) {
                    const uint32_t p = uint32_t(seq.size());
                    if (p >= eng.max_ctx()) { reason = "context"; break; }
                    g_pld.sync(eng);
                    int64_t draft = -1;
                    const bool has_pld = (p + 2 <= eng.max_ctx()) && g_pld.propose(x, 1, &draft) > 0 && draft >= 0 && draft < int64_t(eng.vocab());
                    if (!has_pld) {
                        eng.step(x, p, &lgA);
                        seq.push_back(x); ctxv.push_back(x); ++gen_cnt[x];
                        x = smp(lgA);
                        go = emit(x);
                        continue;
                    }
                    const uint32_t d = uint32_t(draft);
                    eng.verify2(x, d, p, lgA, lgB);
                    seq.push_back(x); ctxv.push_back(x); ++gen_cnt[x];
                    const uint32_t y = smp(lgA);
                    g_pld.report(y == d ? 1u : 0u);
                    if (y == d) {
                        eng.verify_accept();
                        seq.push_back(d); ctxv.push_back(d); ++gen_cnt[d];
                        if (!(go = emit(y))) break;
                        x = smp(lgB);
                    } else {
                        eng.verify_reject();
                        x = y;
                    }
                    go = emit(x);
                }
            } else
            for (; gen < n_max; ++gen) {
                nxt = sample(lg, num("t", 0), num("p", 1), int(num("k", 0)), num("m", 0), num("r", 1), num("pp", 0), num("fp", 0), ctxv, gen_cnt, rng);
                std::printf("T %u\n", nxt);
                std::fflush(stdout);
                if (std::find(stops.begin(), stops.end(), int64_t(nxt)) != stops.end()) { reason = "stop"; ++gen; break; }
                if (seq.size() >= eng.max_ctx()) { reason = "context"; ++gen; break; }
                if (cancel_pending()) { reason = "cancel"; ++gen; break; }
                eng.step(nxt, uint32_t(seq.size()), &lg);
                seq.push_back(nxt);
                ctxv.push_back(nxt);
                ++gen_cnt[nxt];
            }
        }
        const auto t2 = C::now();
        const double pf = std::chrono::duration<double>(t1 - t0).count(), gs = std::chrono::duration<double>(t2 - t1).count();
        const uint64_t hh = eng.hits - h0, mm = eng.misses - m0;
        const double gpu_ms = gen ? 1e3 * (eng.t_gpu - g1) / gen : 0, io_ms = gen ? 1e3 * (eng.t_io - i1) / gen : 0;
        const auto& rs = eng.stats();
        const double nsel = double(rs.rr_sel - s1.rr_sel);
        const double disp = nsel > 0 ? (rs.rr_mass - s1.rr_mass) / nsel : 0.0, dadd = nsel > 0 ? (rs.rr_gain - s1.rr_gain) / nsel : 0.0;
        const double pure_ms = gen ? 1e3 * (rs.t_gpu_pure - s1.t_gpu_pure) / gen : 0, ga_ms = gen ? 1e3 * (rs.gate_t[0] - s1.gate_t[0]) / gen : 0,
                     gb_ms = gen ? 1e3 * (rs.gate_t[1] - s1.gate_t[1]) / gen : 0;
        std::printf("D prompt=%zu reused=%zu gen=%d prefill_s=%.3f gen_s=%.3f tps=%.2f hit=%.3f gpu_ms=%.1f io_ms=%.1f pure_ms=%.1f gateA_ms=%.1f gateB_ms=%.1f disp=%.4f disp_add=%.4f mtp_rounds=%llu mtp_acc=%.3f draft_ms=%.1f draft_io_ms=%.1f verify_ms=%.1f vmail_ms=%.1f vio_ms=%.1f vtail_ms=%.1f mtp_plain=%llu pld_cycles=%llu pld_acc=%.3f reason=%s\n", ids.size(),
                    reuse, gen, pf, gs, gs > 0 ? gen / gs : 0.0, hh + mm ? double(hh) / double(hh + mm) : 0.0, gpu_ms, io_ms, pure_ms, ga_ms, gb_ms, disp, dadd, (unsigned long long)(rs.spec_cycles - s1.spec_cycles),
                    rs.spec_cycles > s1.spec_cycles ? double(rs.spec_accepted - s1.spec_accepted) / double(rs.spec_cycles - s1.spec_cycles) : 0.0,
                    rs.spec_cycles > s1.spec_cycles ? 1e3 * (rs.t_mtp - s1.t_mtp) / double(rs.spec_cycles - s1.spec_cycles) : 0.0,
                    rs.spec_cycles > s1.spec_cycles ? 1e3 * (rs.t_mtp_io - s1.t_mtp_io) / double(rs.spec_cycles - s1.spec_cycles) : 0.0,
                    rs.spec_cycles > s1.spec_cycles ? 1e3 * (rs.t_verify - s1.t_verify) / double(rs.spec_cycles - s1.spec_cycles) : 0.0,
                    rs.spec_cycles > s1.spec_cycles ? 1e3 * (rs.t_v_mail - s1.t_v_mail) / double(rs.spec_cycles - s1.spec_cycles) : 0.0,
                    rs.spec_cycles > s1.spec_cycles ? 1e3 * (rs.t_v_io - s1.t_v_io) / double(rs.spec_cycles - s1.spec_cycles) : 0.0,
                    rs.spec_cycles > s1.spec_cycles ? 1e3 * (rs.t_v_tail - s1.t_v_tail) / double(rs.spec_cycles - s1.spec_cycles) : 0.0,
                    g_gate.plain - plain0, (unsigned long long)(g_pld.cycles - pld_c0),
                    g_pld.cycles > pld_c0 ? double(g_pld.accepted - pld_a0) / double(g_pld.cycles - pld_c0) : 0.0, reason.c_str());
        std::fflush(stdout);
        eng.save_residency(resid);   // after the reply: the next start warms what this session used
        if (store.on()) store.commit(eng, true);   // S25: the next request (or a restart) finds this one on the drive
    }
    if (o.prof2) eng.prof_report();   // 2026-11-20: decode + verify kernel tables at Q (test runs)
    return 0;
}

static void route_report(ps5lm::glmf::FlashEngine& eng) {   // budget sweep / GPU split (test modes)
    const auto& rs = eng.stats();
    const double n = rs.rr_sel ? double(rs.rr_sel) : 1.0;
    std::fprintf(stderr, "[glm] route sel %llu swaps %llu disp %.4f disp_add %.4f; gpu pure %.1f s gateA %.1f s gateB %.1f s\n",
                 (unsigned long long)rs.rr_sel, (unsigned long long)rs.rr_swaps, rs.rr_mass / n, rs.rr_gain / n, rs.t_gpu_pure,
                 rs.gate_t[0], rs.gate_t[1]);
    eng.prof_report();
    eng.prof_pf_report();
    if (rs.skipped) std::fprintf(stderr, "[glm] dynamic top-k: %llu experts skipped (mean weight %.3f of 2.5)\n", (unsigned long long)rs.skipped,
                                 rs.skipped_w / double(rs.skipped));
    std::fprintf(stderr, "[glm] io: %.2f GB read, prefetch issued %llu used %llu unused %llu (deep used %llu unused %llu), demand %llu\n",
                 double(eng.io_bytes()) / 1e9, (unsigned long long)rs.pref_issued, (unsigned long long)rs.pref_used[0],
                 (unsigned long long)rs.pref_unused[0], (unsigned long long)rs.pref_used[1], (unsigned long long)rs.pref_unused[1],
                 (unsigned long long)rs.demand);
    std::fprintf(stderr, "[glm] predictor: %llu of %llu predicted picks correct (%.1f%%)\n", (unsigned long long)rs.pred_correct,
                 (unsigned long long)rs.pred_total, rs.pred_total ? 100.0 * double(rs.pred_correct) / double(rs.pred_total) : 0.0);
    if (rs.pf_pre + rs.pf_moe > 0)
        std::fprintf(stderr, "[glm] prefill wall: attn+ffn-in %.1f s, routed MoE %.1f s (io wait %.1f s, routing %.2f s, tables %.2f s incl. ring wait %.2f s), combine %.1f s\n", rs.pf_pre, rs.pf_moe,
                     rs.t_io, rs.pf_route, rs.pf_tab, rs.pf_dwait, rs.pf_post);
    if (rs.rc_n) std::fprintf(stderr, "[glm] route-check: %llu tokens, %llu mismatches\n", (unsigned long long)rs.rc_n, (unsigned long long)rs.rc_bad);
    if (g_pld.min_match > 0)
        std::fprintf(stderr, "[glm] pld (min=%u): matches %llu cycles %llu drafted %llu accepted %llu (%.1f%%)\n",
                     g_pld.min_match, (unsigned long long)g_pld.matches, (unsigned long long)g_pld.cycles,
                     (unsigned long long)g_pld.drafted, (unsigned long long)g_pld.accepted,
                     g_pld.drafted ? 100.0 * double(g_pld.accepted) / double(g_pld.drafted) : 0.0);
}
int main(int argc, char** argv) {
    ps5lm::glmf::EngineOptions o;
    std::vector<int64_t> ids;
    std::vector<int64_t> eos = {154820, 154827, 154829};   // config.json eos_token_id
    int gen = 32;
    bool serve = false, warm_test = false;
    size_t prefill_n = 0;
    std::string moe_path, trace_path;
    std::string dump, ids_file;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "--dir") o.dir = nx();
        else if (a == "--shaders") o.shaders = nx();
        else if (a == "--pack") o.pack = nx();
        else if (a == "--pool-mib") o.pool_mib = std::stoull(nx());   // 0 = auto (default)
        else if (a == "--pool-reserve-mib") o.pool_reserve_mib = uint32_t(std::stoul(nx()));
        else if (a == "--tier") o.tier_dev = nx();
        else if (a == "--route-bias") o.route_bias = std::stof(nx());
        else if (a == "--prefetch" || a == "--prefetch-max") { o.prefetch_max = uint32_t(std::stoul(nx())); o.prefetch_max_set = true; }
        else if (a == "--prefetch-min-w") o.prefetch_min_w = std::stof(nx());
        else if (a == "--predict") o.predict = uint32_t(std::stoul(nx()));
        else if (a == "--pred-dir") o.pred_dir = nx();
        else if (a == "--no-pref-expire") o.pref_expire = false;
        else if (a == "--defer-from") o.defer_from = uint32_t(std::stoul(nx()));
        else if (a == "--route-cand") o.route_cand = uint32_t(std::stoul(nx()));
        else if (a == "--route-keep") o.route_keep = uint32_t(std::stoul(nx()));
        else if (a == "--route-budget") o.route_budget = std::stof(nx());
        else if (a == "--route-sink") o.route_sink = uint32_t(std::stoul(nx()));
        else if (a == "--staged") o.staged = std::stoul(nx()) != 0;   // staged expert reads (gate B1 / B2)
        else if (a == "--skip-w") o.skip_w = std::stof(nx());
        else if (a == "--route-drop") o.route_drop = true;
        else if (a == "--route-drop-norm") o.route_drop_norm = true;   // drop + norm-matched scale (window 41)   // displaced true picks are dropped, not substituted (no renormalisation)
        else if (a == "--pf-async") o.pf_async = true;   // prefill MoE batches without host waits
        else if (a == "--pf-late") o.pf_late = true;   // next-layer prefetch after this layer's demand reads (no bandwidth split)
        else if (a == "--cold-prefetch") o.cold_prefetch = true;   // prefetches enter at the LRU tail (a wrong guess evicts first)
        else if (a == "--skip-miss-w") o.skip_miss_w = std::stof(nx());
        else if (a == "--warm") warm_test = true;   // test modes: warm the pool from residency_glmf.txt like the server (steady-state speed)
        else if (a == "--route-budget-sym") o.route_budget_sym = true;   // displaced-weight cap per selection (0.06 = Qwen free band)
        else if (a == "--route-shadow") o.route_shadow = std::stof(nx());
        else if (a == "--route-shadow-fetch") o.route_shadow_fetch = std::stof(nx());
        else if (a == "--route-fetch") o.route_fetch = uint32_t(std::stoul(nx()));
        else if (a == "--route-ready") o.route_ready = true;
        else if (a == "--no-route-pf") o.route_pf = false;
        else if (a == "--tier-bias") o.tier_bias = std::stof(nx());
        else if (a == "--pf-ahead") o.pf_ahead = uint32_t(std::stoul(nx()));
        else if (a == "--no-hugetlb") o.slab_hugetlb = false;
        else if (a == "--snapshots") o.snapshots = uint32_t(std::stoul(nx()));
        else if (a == "--kv-base") o.kv_base = uint32_t(std::stoul(nx()));
        else if (a == "--dump-moe") { o.dump_moe = true; moe_path = nx(); }      // [T][42][4096] f32 per generated token (predictor data)
        else if (a == "--trace-out") { o.record_trace = true; trace_path = nx(); }   // ps5lm-trace-txt/1 of the generated tokens
        else if (a == "--kv-store") { g_so.root = nx(); o.persist = true; }
        else if (a == "--kv-store-gb") g_so.cap_gb = std::stod(nx());
        else if (a == "--kv-store-every") g_so.every = uint32_t(std::stoul(nx()));
        else if (a == "--kv-store-min") g_so.min_gain = uint32_t(std::stoul(nx()));
        else if (a == "--kv-store-gap") g_so.ck_gap = uint32_t(std::stoul(nx()));
        else if (a == "--kv") { const std::string v = nx(); o.kvq = v == "q8" ? 8u : v == "q4" ? 4u : 0u; }
        else if (a == "--force-pool") o.force_pool = true;
        else if (a == "--iopoll") o.iopoll = true;
        else if (a == "--idx-dense") o.idx_dense = true;
        else if (a == "--prefill") prefill_n = std::stoul(nx());   // --ids-file test: first N positions as a prefill
        else if (a == "--pack-mirror") {   // PATH[:MB/s] (default 880 MB/s = one 10 Gbps USB port, R6)
            const std::string m = nx();
            const size_t c = m.rfind(':');
            const bool bw = c != std::string::npos && c + 1 < m.size() && std::isdigit(static_cast<unsigned char>(m[c + 1]));
            o.mirrors.push_back({bw ? m.substr(0, c) : m, bw ? std::stod(m.substr(c + 1)) : 880.0});
        }
        else if (a == "--tier-mib") o.tier_mib = std::stoull(nx());
        else if (a == "--tier-min") o.tier_min_score = std::stod(nx());
        else if (a == "--max-ctx") o.max_ctx = uint32_t(std::stoul(nx()));
        else if (a == "--lfu") o.lfu_half_life = std::stod(nx());
        else if (a == "--cyc") o.cyc_beta = std::stod(nx());
        else if (a == "--pool-true") o.pool_true = true;
        else if (a == "--vision") o.vision_dir = nx();
        else if (a == "--vis-cache") o.vis_cache = nx();
        else if (a == "--split") o.read_split = uint32_t(std::stoul(nx()));
        else if (a == "--sqpoll") o.sqpoll_cpu = std::stoi(nx());
        else if (a == "--gen") gen = std::stoi(nx());
        else if (a == "--eos") eos = {std::stoll(nx())};
        else if (a == "--dump") dump = nx();
        else if (a == "--ids-file") ids_file = nx();
        else if (a == "--ids") ids = parse_ids(nx());
        else if (a == "--serve") serve = true;
        else if (a == "--no-wide") g_wide = false;
        else if (a == "--prof") o.prof = true;
        else if (a == "--prof2") o.prof2 = true;   // per-kernel GPU time of the one-cb
        else if (a == "--nt4") o.nt4 = true;     // NT4 matvecs (4 n-tiles per wave)
        else if (a == "--nt1") { o.nt4 = true; o.nt_tiles = 1; }   // NT1 matvecs (1 n-tile per wave, twice the waves)
        else if (a == "--hcx2") o.hcx2 = true;
        else if (a == "--bar-nohost") ps5lm::vk::Ctx::g_barrier_host = false;   // G3 A/B: compute-only barriers inside the one-cb (host reads follow the fence)
        else if (a == "--pk16") o.pk16 = true;
        else if (a == "--prof-pf") o.prof_pf = true;
        else if (a == "--idx-score1") o.idx_score1 = true;
        else if (a == "--attn-hg") o.attn_hg = true;
        else if (a == "--attn-mq1") o.attn_mq1 = true;
        else if (a == "--xl128") o.xl128 = true;
        else if (a == "--xl-t84") o.xlt84 = true;
        else if (a == "--route-check") o.route_check = true;
        else if (a == "--no-lin2") o.no_lin2 = true;
        else if (a == "--attn-dec-old") o.attn_dec_old = true;
        else if (a == "--idx-dec-score1") o.idx_dec_score1 = true;
        else if (a == "--attn-dq4") o.attn_dq4 = true;
        else if (a == "--no-hgemm") o.no_hgemm = true;   // A/B: per-token fp16 matvecs in the prefill   // A/B: the P5 head-grouped prefill attention   // A/B: the old prefill indexer score kernel   // per-kernel GPU time of the prefill (report at exit)   // prefill GEMM in packed fp16 (KL-gated)   // mHC Sinkhorn on 16 lanes
        else if (a == "--dump-mtp") g_dump_mtp = true;
        else if (a == "--mtp-gate") g_gate.fixed = std::stod(nx());   // 2026-11-20: fixed confidence threshold (-1 = adaptive)
        else if (a == "--mtp") o.mtp = true;   // 2026-11-18: layer-45 draft + 2-token one-cb verify (with --mtp-eh-st)
        else if (a == "--pld") { g_pld.min_match = uint32_t(std::stoul(nx())); if (g_pld.min_match > 0) o.verify_on = true; }
        else if (a == "--bias-map") o.bias_map = nx();
        else if (a == "--mtp-eh-st") o.mtp_eh_st = nx();
        else if (a == "--chunk") o.prefill_chunk = uint32_t(std::stoul(nx()));
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    using C = std::chrono::steady_clock;
    // S15/S16: a signal (systemd stop, kill, crash) never leaks the hugetlb slab: the handler restores nr_hugepages
    for (int sg : {SIGTERM, SIGHUP, SIGINT, SIGSEGV, SIGBUS, SIGABRT, SIGFPE}) std::signal(sg, ps5lm::glmf::hugepage_signal_restore);
    g_so.tag = o.pack + " glmf kvq=" + std::to_string(o.kvq) + " idx=" + std::to_string(o.max_ctx > 2051 ? 1 : 0);
    if (serve) return serve_loop(o);
    if (!ids_file.empty()) {
        ps5lm::glmf::FlashEngine eng(o);
        if (warm_test) std::fprintf(stderr, "[glm] pool warmed: %u experts\n", eng.warm(o.dir + "/residency_glmf.txt"));
        FILE* df = std::fopen(dump.c_str(), "wb");
        if (!df) { std::fprintf(stderr, "--dump required with --ids-file\n"); return 2; }
        std::ifstream f(ids_file);
        std::string line;
        std::vector<float> lg;
        std::vector<_Float16> hb;
        size_t nseq = 0, ntok = 0;
        const auto t0 = C::now();
        while (std::getline(f, line)) {
            const auto v = parse_ids(line);
            if (v.empty()) continue;
            ps5lm::glmf::FlashEngine* e = &eng;   // M1: one sequence per engine instance (state reset = new engine)
            if (nseq > 0) { std::fprintf(stderr, "[glm] M1 scores one sequence per run\n"); break; }
            size_t i0 = 0;
            if (prefill_n > 1) {   // test path: the first N positions through the layer-major prefill (chunks of chunk()),
                                   // row N-1 = the prefill's last-token logits, then one decode step per position
                const size_t n = std::min(prefill_n, v.size());
                for (size_t a = 0; a < n;) {
                    const uint32_t c = uint32_t(std::min<size_t>(n - a, e->chunk()));
                    e->prefill(v.data() + a, c, uint32_t(a), a + c == n ? &lg : nullptr);
                    a += c;
                }
                hb.resize(lg.size());
                for (size_t k = 0; k < lg.size(); ++k) hb[k] = static_cast<_Float16>(lg[k]);
                std::fwrite(hb.data(), 2, hb.size(), df);
                i0 = n;
            }
            std::vector<float> lgB;
            auto put = [&](const std::vector<float>& x) {
                hb.resize(x.size());
                for (size_t k = 0; k < x.size(); ++k) hb[k] = static_cast<_Float16>(x[k]);
                std::fwrite(hb.data(), 2, hb.size(), df);
            };
            for (size_t i = i0; i < v.size();) {
                if (g_dump_mtp && e->mtp_on() && i + 1 < v.size()) {   // 2026-11-20: rows i, i+1 from ONE verify pass (the
                    e->verify2(v[i], v[i + 1], uint32_t(i), lg, lgB);   // served MTP routing, every draft accepted = worst case)
                    e->verify_accept();
                    put(lg); put(lgB);
                    i += 2;
                    continue;
                }
                const uint32_t top = e->step(v[i], uint32_t(i), &lg);
                put(lg);
                std::fprintf(stderr, "[glm] pos %zu top-1 %u\n", i, top);
                ++i;
            }
            ++nseq; ntok += v.size();
        }
        std::fclose(df);
        const double el = std::chrono::duration<double>(C::now() - t0).count();
        std::fprintf(stderr, "[glm] scored %zu positions in %.1f s; hits %llu misses %llu; io wait %.1f s, gpu %.1f s\n", ntok, el,
                     (unsigned long long)eng.hits, (unsigned long long)eng.misses, eng.t_io, eng.t_gpu);
        route_report(eng);
        return 0;
    }
    if (ids.empty()) { std::fprintf(stderr, "no --ids\n"); return 1; }
    ps5lm::glmf::FlashEngine eng(o);
    if (warm_test) std::fprintf(stderr, "[glm] pool warmed: %u experts\n", eng.warm(o.dir + "/residency_glmf.txt"));
    const auto t0 = C::now();
    uint32_t pos = 0, nxt = 0;
    for (size_t i = 0; i < ids.size();) {
        if (g_wide && ids.size() - i >= 2) {
            const uint32_t n = uint32_t(std::min<size_t>(ids.size() - i, eng.chunk()));
            nxt = eng.prefill(ids.data() + i, n, pos);
            pos += n; i += n;
        } else { nxt = eng.step(ids[i], pos++); ++i; }
        std::fprintf(stderr, "\r[glm] prompt %zu/%zu", i, ids.size());
    }
    std::fprintf(stderr, "\n");
    const auto t1 = C::now();
    std::string out;
    int n = 0;
    FILE* moef = moe_path.empty() ? nullptr : std::fopen(moe_path.c_str(), "wb");
    const size_t tr0 = eng.trace().size();   // generated tokens only (the dump covers the same steps)
    using ps5lm::glmf::MOE0; using ps5lm::glmf::HID; using ps5lm::glmf::L;
    if (g_pld.min_match > 0 && eng.verify_on() && !moef && trace_path.empty()) {
        std::vector<float> lgA, lgB;
        auto argmax = [](const std::vector<float>& v) { return uint32_t(std::max_element(v.begin(), v.end()) - v.begin()); };
        auto is_eos = [&](int64_t tok) { for (int64_t e : eos) if (tok == e) return true; return false; };
        auto emit = [&](uint32_t t) {
            out += (n ? "," : "") + std::to_string(t);
            ++n;
            return !is_eos(t) && n < gen;
        };
        uint32_t x = nxt;
        bool go = emit(x);
        while (go) {
            if (pos >= o.max_ctx) break;
            g_pld.sync(eng);
            int64_t draft = -1;
            const bool has_pld = (pos + 2 <= o.max_ctx) && g_pld.propose(x, 1, &draft) > 0 && draft >= 0 && draft < int64_t(eng.vocab());
            if (!has_pld) {
                x = eng.step(x, pos++);
                go = emit(x);
                continue;
            }
            const uint32_t d = uint32_t(draft);
            eng.verify2(x, d, pos, lgA, lgB);
            const uint32_t y = argmax(lgA);
            g_pld.report(y == d ? 1u : 0u);
            if (y == d) {
                eng.verify_accept();
                pos += 2;
                if (!(go = emit(y))) break;
                x = argmax(lgB);
            } else {
                eng.verify_reject();
                ++pos;
                x = y;
            }
            go = emit(x);
        }
    } else
    for (; n < gen; ++n) {
        out += (n ? "," : "") + std::to_string(nxt);
        bool stop = false;
        for (int64_t e : eos) stop |= int64_t(nxt) == e;
        if (stop || pos >= o.max_ctx) { ++n; break; }
        nxt = eng.step(nxt, pos++);
        if (moef) std::fwrite(eng.moe_in() + size_t(MOE0) * HID, 4, size_t(L - MOE0) * HID, moef);
    }
    if (moef) std::fclose(moef);
    if (!trace_path.empty()) {
        const auto& tr = eng.trace();
        if (FILE* f = std::fopen(trace_path.c_str(), "w")) {
            std::fprintf(f, "ps5lm-trace-txt/1 %zu %u %u\n", tr.size() - tr0, L - MOE0, ps5lm::glmf::E);
            for (size_t t = tr0; t < tr.size(); ++t)
                for (uint32_t l = 0; l < L - MOE0; ++l) {
                    std::fprintf(f, "%u", ps5lm::glmf::K);
                    for (uint32_t k = 0; k < ps5lm::glmf::K; ++k) std::fprintf(f, " %u", unsigned(tr[t][size_t(l) * ps5lm::glmf::K + k]));
                    std::fputc('\n', f);
                }
            std::fclose(f);
        }
    }
    const auto t2 = C::now();
    std::printf("%s\n", out.c_str());
    if (o.prof || o.prof2) eng.prof_report(uint64_t(ids.size()) + uint64_t(n));
    const double pf = std::chrono::duration<double>(t1 - t0).count(), dc = std::chrono::duration<double>(t2 - t1).count();
    std::fprintf(stderr, "[glm] prompt %zu tok %.1f s (%.2f tok/s); gen %d tok %.1f s (%.2f tok/s); hits %llu misses %llu, io wait %.1f s\n",
                 ids.size(), pf, ids.size() / pf, n, dc, n / dc, (unsigned long long)eng.hits, (unsigned long long)eng.misses, eng.t_io);
    route_report(eng);
    return 0;
}
