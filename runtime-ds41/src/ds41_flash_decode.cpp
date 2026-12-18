// ds41_flash_decode.cpp -- CLI + --serve line-protocol engine for DeepSeek-V4.1-Flash-1214 on PS5.
//
// Line protocol (--serve, compatible with ds41_server.py & Strata dashboard):
//   Startup: READY max_ctx=... vocab=129280 model=deepseek-v4.1-flash-1214 mode=hvq16 ...
//            ablit_avail=1 ablit=0 ablit_scale=0.00 ablit_layers=40 dspark=1 engram=1
//   Commands:
//     P n_max=... temp=... top_p=... top_k=... min_p=... rep_p=... seed=... stops=... | <tok_id ...>
//     A [enabled=0|1] [scale=0.0..2.0]
//     I
//     R
//     X / Q
#include "ps5lm/ds41_flash.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <unordered_map>
#include <vector>

namespace {

struct TopDist {
    std::vector<uint32_t> ids;
    std::vector<double> probs;
};

TopDist build_dist(const float* logits, uint32_t vocab, double temp, double top_p, int top_k,
                   double min_p, double rep_p, const std::unordered_map<uint32_t, int>& gen_cnt) {
    struct Cand { uint32_t id; float v; };
    std::vector<Cand> cands;
    cands.reserve(vocab);
    float max_v = -1e30f;
    for (uint32_t i = 0; i < vocab; ++i) {
        float v = logits[i];
        if (rep_p != 1.0 && !gen_cnt.empty()) {
            auto it = gen_cnt.find(i);
            if (it != gen_cnt.end() && it->second > 0) {
                v = (v > 0.0f) ? float(v / rep_p) : float(v * rep_p);
            }
        }
        if (v > max_v) max_v = v;
        cands.push_back({i, v});
    }
    const size_t k = (top_k > 0 && size_t(top_k) < cands.size()) ? size_t(top_k) : std::min<size_t>(256, cands.size());
    std::partial_sort(cands.begin(), cands.begin() + k, cands.end(),
                      [](const Cand& a, const Cand& b) { return a.v > b.v; });
    cands.resize(k);

    std::vector<double> probs(k);
    double sum = 0.0;
    const double inv_t = 1.0 / temp;
    for (size_t i = 0; i < k; ++i) {
        probs[i] = std::exp((double(cands[i].v) - double(max_v)) * inv_t);
        sum += probs[i];
    }
    TopDist out;
    if (sum <= 0.0) {
        out.ids.push_back(cands[0].id);
        out.probs.push_back(1.0);
        return out;
    }
    for (double& p : probs) p /= sum;

    const double p0 = probs[0];
    double cum = 0.0;
    size_t keep = k;
    for (size_t i = 0; i < k; ++i) {
        if (min_p > 0.0 && probs[i] < p0 * min_p && i > 0) { keep = i; break; }
        cum += probs[i];
        if (top_p < 1.0 && cum >= top_p) { keep = i + 1; break; }
    }
    double rsum = 0.0;
    for (size_t i = 0; i < keep; ++i) rsum += probs[i];
    out.ids.resize(keep);
    out.probs.resize(keep);
    for (size_t i = 0; i < keep; ++i) {
        out.ids[i] = cands[i].id;
        out.probs[i] = (rsum > 0.0) ? (probs[i] / rsum) : (1.0 / double(keep));
    }
    return out;
}

uint32_t draw_from_dist(const TopDist& d, std::mt19937_64& rng, uint32_t exclude_id = UINT32_MAX) {
    double total = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] != exclude_id) total += d.probs[i];
    }
    if (total <= 0.0) return d.ids[0];
    std::uniform_real_distribution<double> dist(0.0, total);
    double u = dist(rng);
    double acc = 0.0;
    uint32_t last = d.ids[0];
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == exclude_id) continue;
        last = d.ids[i];
        acc += d.probs[i];
        if (u <= acc) return d.ids[i];
    }
    return last;
}

uint32_t sample_token(const float* logits, uint32_t vocab, double temp, double top_p, int top_k,
                      double min_p, double rep_p, const std::unordered_map<uint32_t, int>& gen_cnt,
                      std::mt19937_64& rng) {
    if (temp <= 1e-6) {
        uint32_t best = 0;
        float bv = logits[0];
        for (uint32_t i = 1; i < vocab; ++i) {
            if (logits[i] > bv) { bv = logits[i]; best = i; }
        }
        return best;
    }
    TopDist d = build_dist(logits, vocab, temp, top_p, top_k, min_p, rep_p, gen_cnt);
    return draw_from_dist(d, rng);
}

int serve_loop(const ps5lm::ds41::EngineOpts& opt) {
    ps5lm::ds41::DS41FlashEngine eng(opt);
    // MCL_CURRENT only: the pool is mlocked at allocation; locking every FUTURE mapping pinned transient
    // allocations too and pushed the console into the OOM killer.
    if (::mlockall(MCL_CURRENT) != 0) {
        std::fprintf(stderr, "[ds41] mlockall failed (continuing)\n");
    }
    std::printf("READY max_ctx=%u vocab=%u model=deepseek-v4.1-flash-1214 mode=hvq16 resident_gib=%.2f "
                "ablit_avail=%d ablit=%d ablit_scale=%.2f ablit_layers=%u dspark=%d engram=%d route_bias=%.2f\n",
                eng.max_ctx(), eng.vocab(), eng.resident_gib,
                eng.ablit_available() ? 1 : 0, eng.ablit_enabled() ? 1 : 0, eng.ablit_scale(), eng.ablit_layers,
                eng.dspark_on ? 1 : 0, eng.engram.active() ? 1 : 0, opt.route_bias);
    std::fflush(stdout);

    std::vector<uint32_t> seq;
    uint64_t nreq = 0;
    ps5lm::ds41::DSparkSched sched;
    std::vector<char> lbuf(2u << 20);
    std::string line;
    using C = std::chrono::steady_clock;

    while (std::fgets(lbuf.data(), int(lbuf.size()), stdin)) {
        line.assign(lbuf.data());
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        if (line.empty() || line == "X") continue;
        if (line == "Q") break;
        if (line == "R") {
            eng.reset();
            seq.clear();
            std::printf("R ok=1\n");
            std::fflush(stdout);
            continue;
        }
        if (line[0] == 'A' && (line.size() == 1 || line[1] == ' ')) {
            if (!eng.ablit_available()) {
                std::printf("A ok=0 err=unavailable\n");
                std::fflush(stdout);
                continue;
            }
            float sc = eng.ablit_enabled() ? 0.0f : 1.0f;
            std::istringstream ass(line.size() > 1 ? line.substr(1) : "");
            std::string tok;
            while (ass >> tok) {
                size_t eq = tok.find('=');
                if (eq != std::string::npos) {
                    std::string k = tok.substr(0, eq), v = tok.substr(eq + 1);
                    if (k == "scale") sc = std::clamp(float(std::stod(v)), 0.0f, 2.0f);
                    else if (k == "enabled") sc = (std::stod(v) != 0.0) ? 1.0f : 0.0f;
                } else {
                    sc = std::clamp(float(std::stod(tok)), 0.0f, 2.0f);
                }
            }
            eng.set_ablit(sc);
            eng.reset();
            seq.clear();
            std::printf("A ok=1 enabled=%d scale=%.2f layers=%u\n",
                        eng.ablit_enabled() ? 1 : 0, eng.ablit_scale(), eng.ablit_layers);
            std::fflush(stdout);
            continue;
        }
        if (line == "I") {
            std::printf("I ctx=%zu requests=%llu hits=%llu misses=%llu l2_hits=%llu io_s=%.3f gpu_s=%.3f "
                        "ablit=%d ablit_scale=%.2f dspark=%d engram_reads=%llu\n",
                        seq.size(), (unsigned long long)nreq,
                        (unsigned long long)eng.dec_hits, (unsigned long long)eng.dec_misses,
                        (unsigned long long)eng.l2_hits, eng.t_io, eng.t_gpu,
                        eng.ablit_enabled() ? 1 : 0, eng.ablit_scale(),
                        eng.dspark_on ? 1 : 0, (unsigned long long)eng.engram.reads());
            std::fflush(stdout);
            continue;
        }
        if (line[0] != 'P') continue;
        ++nreq;

        int n_max = 512, top_k = 40;
        double temp = 0.6, top_p = 0.95, min_p = 0.0, rep_p = 1.0;
        uint64_t seed = 42;
        std::vector<uint32_t> stops;
        std::vector<uint32_t> ids;

        size_t bar = line.find('|');
        std::string hdr = (bar == std::string::npos) ? line.substr(1) : line.substr(1, bar - 1);
        std::istringstream hss(hdr);
        std::string kv;
        while (hss >> kv) {
            size_t eq = kv.find('=');
            if (eq == std::string::npos) continue;
            std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
            if (k == "n_max") n_max = std::stoi(v);
            else if (k == "temp") temp = std::stod(v);
            else if (k == "top_p") top_p = std::stod(v);
            else if (k == "top_k") top_k = std::stoi(v);
            else if (k == "min_p") min_p = std::stod(v);
            else if (k == "rep_p") rep_p = std::stod(v);
            else if (k == "seed") seed = std::stoull(v);
            else if (k == "stops") {
                std::istringstream sss(v);
                std::string s;
                while (std::getline(sss, s, ',')) {
                    if (!s.empty()) stops.push_back(uint32_t(std::stoul(s)));
                }
            }
        }
        if (bar != std::string::npos) {
            std::istringstream tss(line.substr(bar + 1));
            uint32_t id = 0;
            while (tss >> id) ids.push_back(id);
        }
        if (ids.empty()) {
            std::printf("DONE prompt=0 reused=0 gen=0 prefill_s=0.0 gen_s=0.0 reason=empty\n");
            std::fflush(stdout);
            continue;
        }

        // Prefix reuse: only a pure append continues the cached state. The window rings, the compressor's
        // pending rows and the Engram history cannot be rolled back to an earlier position, so a divergent
        // prefix restarts the sequence.
        size_t reuse = 0;
        while (reuse < seq.size() && reuse + 1 < ids.size() && seq[reuse] == ids[reuse]) ++reuse;
        if (reuse < seq.size()) {
            eng.reset();
            seq.clear();
            reuse = 0;
        }

        auto t_pf0 = C::now();
        std::string reason = "length";
        uint32_t last_b = 0;
        if (ids.size() >= eng.max_ctx()) {
            reason = "context";
        } else {
            // Reference prefill: 2048-token chunks; every chunk but the last runs the encoder segment only (CED),
            // the last (>= one window) runs all 40 layers. Blocks never straddle the edge.
            const size_t edge = opt.ced ? ps5lm::ds41::DS41FlashEngine::ced_edge_pos(uint32_t(reuse), uint32_t(ids.size())) : reuse;
            size_t i = reuse;
            const uint32_t cap = eng.pf_cap();
            while (i < ids.size()) {
                const size_t lim = i < edge ? edge : ids.size();
                const bool ced = i < edge;
                if (cap && ids.size() - i >= 64u) {   // wide layer-major pass: encoder-only rows + final rows together
                    const uint32_t chunk = uint32_t(std::min<size_t>(cap, ids.size() - i));
                    const bool last = (i + chunk == ids.size());
                    const uint32_t ced_rows = i < edge ? uint32_t(std::min<size_t>(edge - i, chunk)) : 0u;
                    eng.prefill_wide(ids.data() + i, chunk, ced_rows, last);
                    for (uint32_t b = 0; b < chunk; ++b) seq.push_back(ids[i + b]);
                    if (last) last_b = 0u;
                    i += chunk;
                    continue;
                }
                uint32_t chunk = uint32_t(std::min<size_t>(ps5lm::ds41::DS41FlashEngine::MAX_NB, lim - i));
                const bool last = (i + chunk == ids.size());
                eng.forward_tokens(ids.data() + i, chunk, last, ced);
                for (uint32_t b = 0; b < chunk; ++b) seq.push_back(ids[i + b]);
                if (last) last_b = chunk - 1u;
                i += chunk;
            }
        }
        auto t_gen0 = C::now();
        double pf_s = std::chrono::duration<double>(t_gen0 - t_pf0).count();

        int gen = 0;
        uint32_t spec_rounds = 0, spec_acc = 0, spec_off = 0;
        std::mt19937_64 rng(seed);
        std::unordered_map<uint32_t, int> gen_cnt;
        const bool use_spec = eng.dspark_on;
        sched.pred1 = 0.0;
        sched.real1 = 0.0;
        if (reason != "context" && n_max > 0) {
            uint32_t nxt = (temp <= 1e-6) ? eng.argmax_at(last_b)
                                          : sample_token(eng.logits_ptr(last_b), eng.vocab(), temp, top_p, top_k, min_p, rep_p, gen_cnt, rng);
            while (gen < n_max) {
                std::printf("T %u\n", nxt);
                std::fflush(stdout);
                ++gen;
                ++gen_cnt[nxt];
                if (std::find(stops.begin(), stops.end(), nxt) != stops.end()) {
                    reason = "stop";
                    break;
                }
                if (seq.size() + 1u >= eng.max_ctx()) {
                    reason = "context";
                    break;
                }
                if (gen >= n_max) {
                    reason = "length";
                    break;
                }
                if (use_spec) {
                    constexpr uint32_t B = ps5lm::ds41::DS41FlashEngine::MTP_BLOCK;
                    uint32_t draft_ids[B];
                    float draft_conf[B];
                    const auto td0 = C::now();
                    const bool drafted = eng.dspark_draft(nxt, draft_ids, draft_conf);
                    const double draft_ms = std::chrono::duration<double, std::milli>(C::now() - td0).count();
                    if (drafted) {
                        sched.record_draft(draft_ms);
                        uint32_t k = sched.pick_k(draft_conf, B);
                        const uint32_t room_ctx = uint32_t(eng.max_ctx() - seq.size() - 1u);
                        const uint32_t room_gen = (n_max - gen > 1) ? uint32_t(n_max - gen - 1) : 0u;
                        k = std::min({k, B, room_ctx, room_gen});
                        uint32_t batch[B + 1u];
                        batch[0] = nxt;
                        for (uint32_t i = 0; i < k; ++i) batch[i + 1u] = draft_ids[i];
                        const uint32_t nb = 1u + k;
                        if (k > 0u) eng.spec_snapshot(nb);
                        const auto tv0 = C::now();
                        eng.forward_tokens(batch, nb, true);
                        const double ver_ms = std::chrono::duration<double, std::milli>(C::now() - tv0).count();
                        sched.record_verify(nb, ver_ms);
                        uint32_t acc = 0;
                        uint32_t next_tok = 0;
                        if (temp <= 1e-6 && rep_p == 1.0) {
                            uint32_t want[B + 1u];
                            for (uint32_t i = 0; i < nb; ++i) want[i] = eng.argmax_at(i);
                            while (acc < k && want[acc] == batch[acc + 1u]) ++acc;
                            next_tok = want[acc];
                        } else {
                            std::unordered_map<uint32_t, int> sim_cnt;
                            const auto* cnt_ptr = &gen_cnt;
                            if (rep_p != 1.0) { sim_cnt = gen_cnt; cnt_ptr = &sim_cnt; }
                            bool rejected = false;
                            std::uniform_real_distribution<double> u01(0.0, 1.0);
                            for (uint32_t i = 0; i < k; ++i) {
                                const uint32_t draft_tok = batch[i + 1u];
                                if (temp <= 1e-6) {
                                    const uint32_t want_i = sample_token(eng.logits_ptr(i), eng.vocab(), temp, top_p, top_k, min_p, rep_p, *cnt_ptr, rng);
                                    if (want_i == draft_tok) {
                                        ++acc;
                                        if (rep_p != 1.0) ++sim_cnt[draft_tok];
                                    } else {
                                        next_tok = want_i;
                                        rejected = true;
                                        break;
                                    }
                                } else {
                                    TopDist d = build_dist(eng.logits_ptr(i), eng.vocab(), temp, top_p, top_k, min_p, rep_p, *cnt_ptr);
                                    double p_draft = 0.0;
                                    for (size_t j = 0; j < d.ids.size(); ++j) {
                                        if (d.ids[j] == draft_tok) { p_draft = d.probs[j]; break; }
                                    }
                                    if (p_draft > 0.0 && u01(rng) < p_draft) {
                                        ++acc;
                                        if (rep_p != 1.0) ++sim_cnt[draft_tok];
                                    } else {
                                        next_tok = draw_from_dist(d, rng, draft_tok);
                                        rejected = true;
                                        break;
                                    }
                                }
                            }
                            if (!rejected) {
                                next_tok = sample_token(eng.logits_ptr(k), eng.vocab(), temp, top_p, top_k, min_p, rep_p, *cnt_ptr, rng);
                            }
                        }
                        sched.observe(draft_conf, k ? (acc >= 1u) : (next_tok == draft_ids[0]));
                        if (k > 0u) {
                            ++spec_rounds;
                            spec_off += k;
                            spec_acc += acc;
                            eng.spec_rollback(1u + acc);
                            for (uint32_t i = 0; i <= acc; ++i) seq.push_back(batch[i]);
                            bool stopped = false;
                            for (uint32_t i = 0; i < acc; ++i) {
                                const uint32_t t = batch[i + 1u];
                                std::printf("T %u\n", t);
                                std::fflush(stdout);
                                ++gen;
                                ++gen_cnt[t];
                                if (std::find(stops.begin(), stops.end(), t) != stops.end()) {
                                    reason = "stop";
                                    stopped = true;
                                    break;
                                }
                                if (gen >= n_max) {
                                    reason = "length";
                                    stopped = true;
                                    break;
                                }
                            }
                            if (stopped) break;
                            nxt = next_tok;
                        } else {
                            seq.push_back(nxt);
                            nxt = next_tok;
                        }
                        continue;
                    }
                }
                eng.forward_tokens(&nxt, 1u, true);
                seq.push_back(nxt);
                nxt = (temp <= 1e-6) ? eng.argmax_at(0)
                                     : sample_token(eng.logits_ptr(0), eng.vocab(), temp, top_p, top_k, min_p, rep_p, gen_cnt, rng);
            }
        }
        double gen_s = std::chrono::duration<double>(C::now() - t_gen0).count();
        double tps = (gen > 0 && gen_s > 0.0) ? (double(gen) / gen_s) : 0.0;
        std::printf("DONE prompt=%zu reused=%zu gen=%d prefill_s=%.4f gen_s=%.4f reason=%s "
                    "hits=%llu misses=%llu l2_hits=%llu tps=%.2f spec_rounds=%u spec_acc=%u spec_off=%u\n",
                    ids.size(), reuse, gen, pf_s, gen_s, reason.c_str(),
                    (unsigned long long)eng.dec_hits, (unsigned long long)eng.dec_misses,
                    (unsigned long long)eng.l2_hits, tps, spec_rounds, spec_acc, spec_off);
        std::fflush(stdout);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    ps5lm::ds41::EngineOpts opt;
    bool serve = false;
    std::vector<uint32_t> prompt_ids;
    int n_gen = 32;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if (a == "--model" || a == "--model-dir") opt.model_dir = nx();
        else if (a == "--shaders")    opt.shader_dir = nx();
        else if (a == "--ctx")        opt.max_ctx = uint32_t(std::stoul(nx()));
        else if (a == "--pool-gib")   opt.pool_gib = std::stod(nx());
        else if (a == "--reserve-mib") opt.reserve_mib = uint32_t(std::stoul(nx()));
        else if (a == "--route-bias") opt.route_bias = float(std::stod(nx()));
        else if (a == "--ablit")      opt.ablit = (i + 1 < argc && argv[i + 1][0] != '-') ? nx() : "auto";
        else if (a == "--ablit-scale")opt.ablit_scale = std::clamp(float(std::stod(nx())), 0.0f, 2.0f);
        else if (a == "--dspark")     opt.dspark = (i + 1 < argc && argv[i + 1][0] != '-') ? nx() : "auto";
        else if (a == "--no-dspark")  opt.dspark = "off";
        else if (a == "--no-engram")  opt.use_engram = false;
        else if (a == "--no-lowmem")  opt.use_lowmem = false;
        else if (a == "--no-ced")     opt.ced = false;
        else if (a == "--pf-tokens")  opt.pf_tokens = uint32_t(std::stoul(nx()));
        else if (a == "--lowmem")     opt.lowmem_dev = nx();
        else if (a == "--serve")      serve = true;
        else if (a == "--gen")        n_gen = std::stoi(nx());
        else if (a == "--verbose")    opt.verbose = true;
        else if (a == "--ids") {
            std::istringstream ss(nx());
            std::string s;
            while (std::getline(ss, s, ',')) if (!s.empty()) prompt_ids.push_back(uint32_t(std::stoul(s)));
        }
    }
    if (opt.model_dir.empty()) {
        std::fprintf(stderr, "usage: ds41_flash_decode --model DIR --shaders DIR [--ctx N] [--pool-gib G] [--reserve-mib M] "
                             "[--route-bias F] [--ablit auto|on|off] [--dspark auto|on|off] [--serve]\n");
        return 2;
    }
    if (opt.shader_dir.empty()) opt.shader_dir = "shaders";

    try {
        if (serve) return serve_loop(opt);
        ps5lm::ds41::DS41FlashEngine eng(opt);
        if (prompt_ids.empty()) prompt_ids = {0u, 1u};
        using C = std::chrono::steady_clock;
        const uint32_t n_pf = uint32_t(std::min<size_t>(prompt_ids.size(), ps5lm::ds41::DS41FlashEngine::MAX_NB));
        eng.forward_tokens(prompt_ids.data(), n_pf, true);
        uint32_t tok = eng.argmax_at(n_pf - 1u);
        auto t0 = C::now();
        ps5lm::ds41::DSparkSched sched;
        uint32_t spec_rounds = 0, spec_acc = 0, spec_off = 0;
        int g = 0;
        while (g < n_gen) {
            std::printf("%u%s", tok, (g + 1 < n_gen) ? " " : "\n");
            ++g;
            if (g >= n_gen) break;
            if (eng.dspark_on) {
                constexpr uint32_t B = ps5lm::ds41::DS41FlashEngine::MTP_BLOCK;
                uint32_t draft_ids[B];
                float draft_conf[B];
                const auto td0 = C::now();
                const bool drafted = eng.dspark_draft(tok, draft_ids, draft_conf);
                const double draft_ms = std::chrono::duration<double, std::milli>(C::now() - td0).count();
                if (drafted) {
                    sched.record_draft(draft_ms);
                    uint32_t k = sched.pick_k(draft_conf, B);
                    const uint32_t room_gen = (n_gen - g > 1) ? uint32_t(n_gen - g - 1) : 0u;
                    k = std::min({k, B, room_gen});
                    uint32_t batch[B + 1u];
                    batch[0] = tok;
                    for (uint32_t i = 0; i < k; ++i) batch[i + 1u] = draft_ids[i];
                    const uint32_t nb = 1u + k;
                    if (k > 0u) eng.spec_snapshot(nb);
                    const auto tv0 = C::now();
                    eng.forward_tokens(batch, nb, true);
                    const double ver_ms = std::chrono::duration<double, std::milli>(C::now() - tv0).count();
                    sched.record_verify(nb, ver_ms);
                    uint32_t want[B + 1u];
                    for (uint32_t i = 0; i < nb; ++i) want[i] = eng.argmax_at(i);
                    uint32_t acc = 0;
                    while (acc < k && want[acc] == batch[acc + 1u]) ++acc;
                    sched.observe(draft_conf, k ? (acc >= 1u) : (want[0] == draft_ids[0]));
                    if (k > 0u) {
                        ++spec_rounds;
                        spec_off += k;
                        spec_acc += acc;
                        eng.spec_rollback(1u + acc);
                        for (uint32_t i = 0; i < acc && g < n_gen; ++i) {
                            std::printf("%u%s", batch[i + 1u], (g + 1 < n_gen) ? " " : "\n");
                            ++g;
                        }
                        tok = want[acc];
                    } else {
                        tok = want[0];
                    }
                    continue;
                }
            }
            eng.forward_tokens(&tok, 1u, true);
            tok = eng.argmax_at(0);
        }
        double dt = std::chrono::duration<double>(C::now() - t0).count();
        std::fprintf(stderr, "[ds41] generated %d tokens in %.2fs (%.2f tok/s, hits=%llu misses=%llu, spec=%u rounds acc=%u/%u)\n",
                     g, dt, double(g) / std::max(dt, 1e-6),
                     (unsigned long long)eng.dec_hits, (unsigned long long)eng.dec_misses,
                     spec_rounds, spec_acc, spec_off);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ds41] fatal: %s\n", e.what());
        return 1;
    }
}
