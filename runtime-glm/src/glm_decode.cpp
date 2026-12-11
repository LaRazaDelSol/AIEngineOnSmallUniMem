// glm_decode -- greedy decode / teacher-forced scoring with the GLM-5.3-Flash engine (M1 bring-up driver).
//   glm_decode --dir DIR --shaders DIR [--pack glm205] [--pool-mib N] [--max-ctx N] --ids 1,2,3 [--gen N] [--eos ID]
//   glm_decode ... --ids-file F --dump LOGITS.f16   (every line = one sequence from position 0; fp16 logits of every
//                                                     position, comparable with tools/glm/ref_glm.py)
// Prompt ids go through the decode path one by one (M1: no wide prefill). Generated ids on stdout, timings on stderr.
#include "ps5lm/glm_engine.hpp"

#include <chrono>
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
    if (rp != 1.0) for (int64_t id : ctx) { float& x = lg[size_t(id)]; x = x > 0 ? float(x / rp) : float(x * rp); }   // prompt + output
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

static int serve_loop(const ps5lm::glm::Options& o) {
    ps5lm::glm::Engine eng(o);
    // S34: the served engine never swaps (its pages locked as they fault in); swap stays the margin for the daemons
    if (::mlockall(MCL_CURRENT | MCL_FUTURE | MCL_ONFAULT) != 0) std::fprintf(stderr, "[glm] mlockall failed (continuing)\n");
    std::printf("READY max_ctx=%u vocab=%u model=glm-5.3-flash\n", eng.max_ctx(), eng.vocab());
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
        else { eng.reset(); seq.clear(); }
        std::string reason = "length";
        uint32_t nxt = 0;
        bool cancelled = false;
        if (ids.size() > eng.max_ctx()) reason = "context";
        // wide prefill (layer-major chunks) for the new prompt tokens; the decode path for a single new token
        for (size_t i = reuse; reason != "context" && i < ids.size();) {
            const size_t left = ids.size() - i;
            if (g_wide && left >= 2) {
                const uint32_t n = uint32_t(std::min<size_t>(left, eng.chunk()));
                nxt = eng.prefill(ids.data() + i, n, uint32_t(i), i + n == ids.size() ? &lg : nullptr);
                seq.insert(seq.end(), ids.begin() + i, ids.begin() + i + n);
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
        int gen = 0;
        std::unordered_map<int64_t, int> gen_cnt;
        if (!cancelled && reason != "context") {
            std::vector<int64_t> ctxv = seq;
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
        std::printf("D prompt=%zu reused=%zu gen=%d prefill_s=%.3f gen_s=%.3f tps=%.2f hit=%.3f gpu_ms=%.1f io_ms=%.1f reason=%s\n", ids.size(),
                    reuse, gen, pf, gs, gs > 0 ? gen / gs : 0.0, hh + mm ? double(hh) / double(hh + mm) : 0.0, gpu_ms, io_ms, reason.c_str());
        std::fflush(stdout);
    }
    return 0;
}

int main(int argc, char** argv) {
    ps5lm::glm::Options o;
    std::vector<int64_t> ids;
    std::vector<int64_t> eos = {154820, 154827, 154829};   // config.json eos_token_id
    int gen = 32;
    bool serve = false, mtp = false;
    size_t prefill_n = 0;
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
        else if (a == "--prefetch") o.prefetch = uint32_t(std::stoul(nx()));
        else if (a == "--pack-mirror") {   // PATH[:MB/s] (default 880 MB/s = one 10 Gbps USB port, R6)
            const std::string m = nx();
            const size_t c = m.rfind(':');
            const bool bw = c != std::string::npos && c + 1 < m.size() && std::isdigit(static_cast<unsigned char>(m[c + 1]));
            o.mirrors.push_back({bw ? m.substr(0, c) : m, bw ? std::stod(m.substr(c + 1)) : 880.0});
        }
        else if (a == "--tier-mib") o.tier_mib = std::stoull(nx());
        else if (a == "--tier-min") o.tier_min = std::stod(nx());
        else if (a == "--max-ctx") o.max_ctx = uint32_t(std::stoul(nx()));
        else if (a == "--lfu") o.lfu_half_life = std::stod(nx());
        else if (a == "--cyc") o.cyc_beta = std::stod(nx());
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
        else if (a == "--mtp") mtp = true;
        else if (a == "--no-onecb") o.onecb = false;
        else if (a == "--no-v2onecb") o.v2onecb = false;
        else if (a == "--mtp-res-only") o.mtp_res_only = true;
        else if (a == "--no-vram-carve") o.vram_carve = false;
        else if (a == "--skip-w") o.skip_w = std::stof(nx());
        else if (a == "--bias-map") o.bias_map = nx();
        else if (a == "--pf-depth") o.pf_depth = uint32_t(std::stoul(nx()));
        else if (a == "--pf2") o.pf2 = uint32_t(std::stoul(nx()));
        else if (a == "--route-protect") o.route_protect = uint32_t(std::stoul(nx()));
        else if (a == "--mtp-eh-st") o.mtp_eh_st = nx();
        else if (a == "--mtp-exact-draft") o.mtp_bias = false;
        else if (a == "--chunk") o.prefill_chunk = uint32_t(std::stoul(nx()));
        else if (a == "--prefill") prefill_n = std::stoul(nx());
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    using C = std::chrono::steady_clock;
    if (serve) return serve_loop(o);
    if (!ids_file.empty()) {
        ps5lm::glm::Engine eng(o);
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
            ps5lm::glm::Engine* e = &eng;   // M1: one sequence per engine instance (state reset = new engine)
            if (nseq > 0) { std::fprintf(stderr, "[glm] M1 scores one sequence per run\n"); break; }
            size_t i0 = 0;
            if (prefill_n > 1) {   // 2026-11-17 test path (= glm_flash_decode --prefill): first N positions as wide prefill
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
            for (size_t i = i0; i < v.size(); ++i) {
                const uint32_t top = e->step(v[i], uint32_t(i), &lg);
                hb.resize(lg.size());
                for (size_t k = 0; k < lg.size(); ++k) hb[k] = static_cast<_Float16>(lg[k]);
                std::fwrite(hb.data(), 2, hb.size(), df);
                std::fprintf(stderr, "[glm] pos %zu top-1 %u\n", i, top);
            }
            ++nseq; ntok += v.size();
        }
        std::fclose(df);
        const double el = std::chrono::duration<double>(C::now() - t0).count();
        std::fprintf(stderr, "[glm] scored %zu positions in %.1f s; hits %llu misses %llu; io wait %.1f s, gpu %.1f s\n", ntok, el,
                     (unsigned long long)eng.hits, (unsigned long long)eng.misses, eng.t_io, eng.t_gpu);
        return 0;
    }
    if (ids.empty()) { std::fprintf(stderr, "no --ids\n"); return 1; }
    ps5lm::glm::Engine eng(o);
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
    uint64_t passes = 0, accepted = 0;
    auto is_stop = [&](uint32_t t) { for (int64_t e : eos) if (int64_t(t) == e) return true; return false; };
    if (mtp) {
        // MTP speculative decoding (greedy, exact): verify [x at pos, draft d at pos+1] in one pass; keep d only if it is
        // the main model's own argmax at pos+1, then the pass also gives the token at pos+2 for free.
        std::vector<float> L0, L1;
        uint32_t x = nxt;
        out += std::to_string(x); ++n;
        uint32_t d = eng.mtp_draft(x, pos - 1, 0);
        while (n < gen && !is_stop(x) && pos + 2 <= o.max_ctx) {
            eng.step2(x, d, pos, L0, L1);
            ++passes;
            const uint32_t y = uint32_t(std::max_element(L0.begin(), L0.end()) - L0.begin());
            if (y == d) {
                ++accepted;
                const uint32_t z = uint32_t(std::max_element(L1.begin(), L1.end()) - L1.begin());
                out += "," + std::to_string(d); ++n;
                if (is_stop(d) || n >= gen) { x = d; break; }
                out += "," + std::to_string(z); ++n;
                x = z; pos += 2;
                d = eng.mtp_draft(z, pos - 1, 1);
            } else {
                eng.restore_after_t0();
                out += "," + std::to_string(y); ++n;
                x = y; pos += 1;
                d = eng.mtp_draft(y, pos - 1, 0);
            }
        }
    } else
    for (; n < gen; ++n) {
        out += (n ? "," : "") + std::to_string(nxt);
        bool stop = false;
        for (int64_t e : eos) stop |= int64_t(nxt) == e;
        if (stop || pos >= o.max_ctx) { ++n; break; }
        nxt = eng.step(nxt, pos++);
    }
    if (mtp) std::fprintf(stderr, "[glm] mtp: %llu passes, %llu drafts accepted (%.0f%%), %.2f tokens/pass\n", (unsigned long long)passes,
                          (unsigned long long)accepted, passes ? 100.0 * double(accepted) / double(passes) : 0.0, passes ? double(n - 1) / double(passes) : 0.0);
    if (mtp) std::fprintf(stderr, "[glm] mtp time: draft %.1f ms/pass, verify %.1f ms/pass\n", passes ? 1e3 * eng.t_draft / double(passes) : 0.0,
                          passes ? 1e3 * eng.t_verify / double(passes) : 0.0);
    const auto t2 = C::now();
    std::printf("%s\n", out.c_str());
    if (o.prof) eng.prof_report(uint64_t(ids.size()) + uint64_t(n));
    const double pf = std::chrono::duration<double>(t1 - t0).count(), dc = std::chrono::duration<double>(t2 - t1).count();
    std::fprintf(stderr, "[glm] prompt %zu tok %.1f s (%.2f tok/s); gen %d tok %.1f s (%.2f tok/s); hits %llu misses %llu, io wait %.1f s\n",
                 ids.size(), pf, ids.size() / pf, n, dc, n / dc, (unsigned long long)eng.hits, (unsigned long long)eng.misses, eng.t_io);
    if (o.skip_w > 0) std::fprintf(stderr, "[glm] skipped experts %llu (skip-w %.3f)\n", (unsigned long long)eng.skipped, o.skip_w);
    return 0;
}
