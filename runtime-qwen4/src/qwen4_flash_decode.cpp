// qwen4_flash_decode.cpp -- Resident-mode CLI + --serve line-protocol engine for Qwen4-35B-A3B.
#include "ps5lm/qwen4_flash.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <poll.h>
#include <random>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <unordered_map>
#include <vector>

namespace {

std::vector<uint32_t> parse_u32_csv(const std::string& s) {
    std::vector<uint32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) if (!tok.empty()) out.push_back(uint32_t(std::stoul(tok)));
    return out;
}

bool cancel_pending() {
    struct pollfd p{0, POLLIN, 0};
    if (::poll(&p, 1, 0) > 0 && (p.revents & POLLIN)) {
        char c = 0;
        if (::read(0, &c, 1) == 1) {
            if (c == 'X') {
                char nl = 0;
                while (::poll(&p, 1, 0) > 0 && ::read(0, &nl, 1) == 1 && nl != '\n') {}
                return true;
            }
        }
    }
    return false;
}

uint32_t sample_token(const float* raw_lg, const uint32_t* gpu_topk, uint32_t V, double temp, double top_p, int top_k, double min_p,
                      double rep_p, double pres_p, double freq_p,
                      const std::unordered_map<uint32_t, int>& gen_cnt,
                      std::mt19937_64& rng) {
    const bool has_pen = (rep_p != 1.0 || pres_p != 0.0 || freq_p != 0.0) && !gen_cnt.empty();
    if (temp <= 0.0 && !has_pen) {
        uint32_t best = 0;
        if (gpu_topk) { std::memcpy(&best, gpu_topk, 4); return best; }
        float bv = raw_lg[0];
        for (uint32_t i = 1; i < V; ++i) if (raw_lg[i] > bv) { bv = raw_lg[i]; best = i; }
        return best;
    }
    uint32_t k = (top_k > 0 && uint32_t(top_k) < V) ? uint32_t(top_k) : std::min<uint32_t>(V, 256u);
    // Fast path: sample directly from GPU-extracted top-256 candidates (~2 KiB vs 1 MiB WC VRAM read)
    if (gpu_topk && !has_pen && temp > 0.0 && k <= 256u) {
        uint32_t hdr[4];
        std::memcpy(hdr, gpu_topk, 16);
        uint32_t cnt = std::min<uint32_t>(hdr[2], 256u);
        uint32_t n_strict = std::min<uint32_t>(hdr[3], cnt);
        if (cnt > 0 && (n_strict >= k || cnt < 256u)) {
            uint32_t buf[512];
            std::memcpy(buf, gpu_topk + 4, cnt * 8u);
            struct Cand { uint32_t id; float v; };
            Cand cands[256];
            for (uint32_t i = 0; i < cnt; ++i) {
                cands[i].id = buf[2 * i];
                std::memcpy(&cands[i].v, &buf[2 * i + 1], 4);
            }
            uint32_t ke = std::min<uint32_t>(k, cnt);
            std::partial_sort(cands, cands + ke, cands + cnt, [](const Cand& a, const Cand& b) {
                return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
            });
            float max_l = cands[0].v;
            double probs[256];
            double sum = 0.0;
            for (uint32_t i = 0; i < ke; ++i) {
                probs[i] = std::exp((double(cands[i].v) - double(max_l)) / temp);
                sum += probs[i];
            }
            if (sum <= 0.0) return cands[0].id;
            for (uint32_t i = 0; i < ke; ++i) probs[i] /= sum;
            double p0 = probs[0], cum = 0.0;
            uint32_t cut = ke;
            for (uint32_t i = 0; i < ke; ++i) {
                if (i > 0 && min_p > 0.0 && probs[i] < p0 * min_p) { cut = i; break; }
                cum += probs[i];
                if (top_p < 1.0 && cum >= top_p) { cut = i + 1; break; }
            }
            double r = std::uniform_real_distribution<double>(0.0, cum)(rng);
            double acc = 0.0;
            for (uint32_t i = 0; i < cut; ++i) {
                acc += probs[i];
                if (r <= acc) return cands[i].id;
            }
            return cands[cut - 1].id;
        }
    }
    std::vector<float> lg(raw_lg, raw_lg + V);
    if (has_pen) {
        for (const auto& [id, cnt] : gen_cnt) {
            if (id >= V) continue;
            if (rep_p != 1.0) lg[id] = (lg[id] > 0.0f) ? float(lg[id] / rep_p) : float(lg[id] * rep_p);
            if (pres_p != 0.0) lg[id] -= float(pres_p);
            if (freq_p != 0.0) lg[id] -= float(freq_p * cnt);
        }
    }
    if (temp <= 0.0) {
        return uint32_t(std::max_element(lg.begin(), lg.end()) - lg.begin());
    }
    std::vector<uint32_t> idx(V);
    for (uint32_t i = 0; i < V; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](uint32_t a, uint32_t b) { return lg[a] > lg[b]; });
    float max_l = lg[idx[0]];
    std::vector<double> probs(k);
    double sum = 0.0;
    for (uint32_t i = 0; i < k; ++i) {
        probs[i] = std::exp((double(lg[idx[i]]) - double(max_l)) / temp);
        sum += probs[i];
    }
    if (sum <= 0.0) return idx[0];
    for (uint32_t i = 0; i < k; ++i) probs[i] /= sum;
    double p0 = probs[0];
    double cum = 0.0;
    uint32_t cut = k;
    for (uint32_t i = 0; i < k; ++i) {
        if (i > 0 && min_p > 0.0 && probs[i] < p0 * min_p) { cut = i; break; }
        cum += probs[i];
        if (top_p < 1.0 && cum >= top_p) { cut = i + 1; break; }
    }
    double r = std::uniform_real_distribution<double>(0.0, cum)(rng);
    double acc = 0.0;
    for (uint32_t i = 0; i < cut; ++i) {
        acc += probs[i];
        if (r <= acc) return idx[i];
    }
    return idx[cut - 1];
}

std::pair<bool, uint32_t> verify_draft_sample(
        const float* raw_lg, const uint32_t* gpu_topk, uint32_t gpu_argmax, uint32_t V, uint32_t draft_id,
        double temp, double top_p, int top_k, double min_p,
        double rep_p, double pres_p, double freq_p,
        const std::unordered_map<uint32_t, int>& gen_cnt,
        std::mt19937_64& rng) {
    const bool has_pen = (rep_p != 1.0 || pres_p != 0.0 || freq_p != 0.0) && !gen_cnt.empty();
    if (temp <= 0.0 && !has_pen) {
        return {gpu_argmax == draft_id, gpu_argmax};
    }
    uint32_t k = (top_k > 0 && uint32_t(top_k) < V) ? uint32_t(top_k) : std::min<uint32_t>(V, 256u);
    // Fast path: verify directly against GPU-extracted top-256 candidates
    if (gpu_topk && !has_pen && temp > 0.0 && k <= 256u) {
        uint32_t hdr[4];
        std::memcpy(hdr, gpu_topk, 16);
        uint32_t cnt = std::min<uint32_t>(hdr[2], 256u);
        uint32_t n_strict = std::min<uint32_t>(hdr[3], cnt);
        if (cnt > 0 && (n_strict >= k || cnt < 256u)) {
            uint32_t buf[512];
            std::memcpy(buf, gpu_topk + 4, cnt * 8u);
            struct Cand { uint32_t id; float v; };
            Cand cands[256];
            for (uint32_t i = 0; i < cnt; ++i) {
                cands[i].id = buf[2 * i];
                std::memcpy(&cands[i].v, &buf[2 * i + 1], 4);
            }
            uint32_t ke = std::min<uint32_t>(k, cnt);
            std::partial_sort(cands, cands + ke, cands + cnt, [](const Cand& a, const Cand& b) {
                return (a.v != b.v) ? (a.v > b.v) : (a.id < b.id);
            });
            float max_l = cands[0].v;
            double probs[256];
            double sum = 0.0;
            for (uint32_t i = 0; i < ke; ++i) {
                probs[i] = std::exp((double(cands[i].v) - double(max_l)) / temp);
                sum += probs[i];
            }
            if (sum <= 0.0) return {cands[0].id == draft_id, cands[0].id};
            for (uint32_t i = 0; i < ke; ++i) probs[i] /= sum;
            double p0 = probs[0], cum = 0.0;
            uint32_t cut = ke;
            for (uint32_t i = 0; i < ke; ++i) {
                if (i > 0 && min_p > 0.0 && probs[i] < p0 * min_p) { cut = i; break; }
                cum += probs[i];
                if (top_p < 1.0 && cum >= top_p) { cut = i + 1; break; }
            }
            double p_draft = 0.0;
            uint32_t draft_pos = cut;
            for (uint32_t i = 0; i < cut; ++i) {
                if (cands[i].id == draft_id) { p_draft = probs[i] / cum; draft_pos = i; break; }
            }
            double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
            if (u < p_draft) return {true, draft_id};
            double rem_sum = cum - (draft_pos < cut ? probs[draft_pos] : 0.0);
            if (rem_sum <= 0.0) return {false, cands[0].id};
            double r = std::uniform_real_distribution<double>(0.0, rem_sum)(rng);
            double acc = 0.0;
            uint32_t last_valid = cands[0].id;
            for (uint32_t i = 0; i < cut; ++i) {
                if (i == draft_pos) continue;
                last_valid = cands[i].id;
                acc += probs[i];
                if (r <= acc) return {false, cands[i].id};
            }
            return {false, last_valid};
        }
    }
    std::vector<float> lg(raw_lg, raw_lg + V);
    if (has_pen) {
        for (const auto& [id, cnt] : gen_cnt) {
            if (id >= V) continue;
            if (rep_p != 1.0) lg[id] = (lg[id] > 0.0f) ? float(lg[id] / rep_p) : float(lg[id] * rep_p);
            if (pres_p != 0.0) lg[id] -= float(pres_p);
            if (freq_p != 0.0) lg[id] -= float(freq_p * cnt);
        }
    }
    if (temp <= 0.0) {
        uint32_t best = uint32_t(std::max_element(lg.begin(), lg.end()) - lg.begin());
        return {best == draft_id, best};
    }
    std::vector<uint32_t> idx(V);
    for (uint32_t i = 0; i < V; ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](uint32_t a, uint32_t b) { return lg[a] > lg[b]; });
    float max_l = lg[idx[0]];
    std::vector<double> probs(k);
    double sum = 0.0;
    for (uint32_t i = 0; i < k; ++i) {
        probs[i] = std::exp((double(lg[idx[i]]) - double(max_l)) / temp);
        sum += probs[i];
    }
    if (sum <= 0.0) return {idx[0] == draft_id, idx[0]};
    for (uint32_t i = 0; i < k; ++i) probs[i] /= sum;
    double p0 = probs[0];
    double cum = 0.0;
    uint32_t cut = k;
    for (uint32_t i = 0; i < k; ++i) {
        if (i > 0 && min_p > 0.0 && probs[i] < p0 * min_p) { cut = i; break; }
        cum += probs[i];
        if (top_p < 1.0 && cum >= top_p) { cut = i + 1; break; }
    }
    double p_draft = 0.0;
    uint32_t draft_pos = cut;
    for (uint32_t i = 0; i < cut; ++i) {
        if (idx[i] == draft_id) { p_draft = probs[i] / cum; draft_pos = i; break; }
    }
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    if (u < p_draft) return {true, draft_id};
    double rem_sum = cum - (draft_pos < cut ? probs[draft_pos] : 0.0);
    if (rem_sum <= 0.0) return {false, idx[0]};
    double r = std::uniform_real_distribution<double>(0.0, rem_sum)(rng);
    double acc = 0.0;
    uint32_t last_valid = idx[0];
    for (uint32_t i = 0; i < cut; ++i) {
        if (i == draft_pos) continue;
        last_valid = idx[i];
        acc += probs[i];
        if (r <= acc) return {false, idx[i]};
    }
    return {false, last_valid};
}

// Online-calibrated multi-depth MTP gate (D = 0..max_k).
// mode < 0: adaptive (maximize expected tokens/ms using per-depth confidence bins & measured latencies).
// mode == 0: ungated (always draft max_k). mode > 0: fixed confidence threshold.
struct MtpGate {
    static constexpr uint32_t kBins = 10;
    double mode = 0.0;
    double last_temp = -1.0;
    double acc_n[3][kBins]{}, acc_k[3][kBins]{};
    double avg_p[3]{0.85, 0.75, 0.60};
    double t_step = 0.0, t_draft = 0.0, t_ver[4]{};
    uint32_t n_step = 0, n_draft = 0, n_ver[4]{};
    uint32_t skip_run[3][kBins]{};
    uint32_t d_hist[4]{};

    static uint32_t to_bin(float conf) {
        int b = int(std::floor(std::clamp(double(conf), 0.0, 0.9999) * kBins));
        return uint32_t(std::clamp(b, 0, int(kBins - 1)));
    }
    void set_temp(double temp) {
        if (last_temp >= 0.0 && std::abs(temp - last_temp) > 0.15) {
            for (uint32_t j = 0; j < 3; ++j)
                for (uint32_t b = 0; b < kBins; ++b) { acc_n[j][b] *= 0.25; acc_k[j][b] *= 0.25; }
        }
        last_temp = temp;
    }
    double est_acc(uint32_t j, uint32_t b) const {
        static constexpr double kScale[3] = {1.0, 0.85, 0.75};
        double prior = ((double(b) + 0.5) / double(kBins)) * kScale[std::min<uint32_t>(j, 2u)];
        return (acc_k[j][b] + 2.0 * prior) / (acc_n[j][b] + 2.0);
    }
    double ms_step() const { return t_step > 0.0 ? t_step : 14.0; }
    double ms_draft() const { return t_draft > 0.0 ? t_draft : 1.3; }
    double ms_ver(uint32_t d) const {
        if (d >= 1 && d <= 3 && t_ver[d] > 0.0) return t_ver[d];
        static constexpr double kMult[4] = {1.0, 1.38, 1.72, 2.02};
        return ms_step() * kMult[std::min<uint32_t>(d, 3u)];
    }
    void obs_step(double ms) { if (n_step++ == 0 && ms > 30.0) return; t_step = t_step > 0.0 ? 0.7 * t_step + 0.3 * ms : ms; }
    void obs_draft(double ms) { if (n_draft++ < 2) return; t_draft = t_draft > 0.0 ? 0.7 * t_draft + 0.3 * ms : ms; }
    void obs_ver(uint32_t d, double ms) {
        if (d < 1 || d > 3) return;
        if (n_ver[d]++ == 0 && ms > 60.0) return;
        t_ver[d] = t_ver[d] > 0.0 ? 0.7 * t_ver[d] + 0.3 * ms : ms;
    }
    void obs_acc(uint32_t j, uint32_t b, bool ok) {
        if (j >= 3 || b >= kBins) return;
        acc_n[j][b] = 0.96 * acc_n[j][b] + 1.0;
        acc_k[j][b] = 0.96 * acc_k[j][b] + (ok ? 1.0 : 0.0);
        avg_p[j] = 0.92 * avg_p[j] + 0.08 * (ok ? 1.0 : 0.0);
    }
    // Decide whether to even draft step j (j >= 1) given current cumulative expected tokens and chain prob.
    bool want_draft(uint32_t j, double cur_exp, double chain_p, uint32_t cur_d) const {
        if (mode == 0.0 || mode > 0.0) return true;
        if (j >= 3 || chain_p < (j == 1 ? 0.84 : 0.78)) return false;
        if (n_ver[j + 1] < 2u) return true;
        double td = ms_draft();
        double p_exp = 0.5 * (est_acc(j, kBins - 1) + avg_p[j]);
        double cur_rate = cur_exp / (double(cur_d) * td + ms_ver(cur_d));
        double opt_rate = (cur_exp + chain_p * p_exp) / (double(j + 1) * td + ms_ver(j + 1));
        return opt_rate > cur_rate * 1.02;
    }
    // Decide whether to include drafted token j (with confidence conf) into verify batch.
    bool want_verify(uint32_t j, float conf, double cur_exp, double chain_p, uint32_t drafted_cnt) {
        if (mode == 0.0) return true;
        if (mode > 0.0) return double(conf) >= mode;
        uint32_t b = to_bin(conf);
        double pj = est_acc(j, b);
        double td = ms_draft();
        double cur_t = (j == 0) ? (double(drafted_cnt) * td + ms_step()) : (double(j) * td + ms_ver(j));
        double nxt_t = (j == 0) ? (double(drafted_cnt) * td + ms_ver(1)) : (double(j + 1) * td + ms_ver(j + 1));
        double cur_rate = cur_exp / cur_t;
        double nxt_rate = (cur_exp + chain_p * pj) / nxt_t;
        bool ok = nxt_rate > cur_rate * (j == 0 ? 1.0 : 1.01);
        if (!ok && ++skip_run[j][b] >= (j == 0 ? 16u : 24u)) { skip_run[j][b] = 0; ok = true; }
        else if (ok) { skip_run[j][b] = 0; }
        return ok;
    }
};

int serve_loop(const ps5lm::qwen4::EngineOpts& opt, uint32_t mtp_k, double mtp_gate) {
    ps5lm::qwen4::Qwen4FlashEngine eng(opt);
    if (::mlockall(MCL_CURRENT | MCL_FUTURE | MCL_ONFAULT) != 0)
        std::fprintf(stderr, "[qwen4] mlockall failed (continuing)\n");
    double res_gib = double(eng.trunk_buf.size + eng.slot_tbl_buf.size + eng.ent_tbl_buf.size) / double(1ull << 30);
    for (const auto& b : eng.exp_bufs) res_gib += double(b.size) / double(1ull << 30);
    std::printf("READY max_ctx=%u slot_ctx=%u res_ctx=%u max_batch=4 vocab=%u model=qwen4-35b-a3b mode=%s kv_bits=%u mtp=%u mtp_gate=%.2f resident_gib=%.2f vision=%d ablit_avail=%d ablit=%d ablit_scale=%.2f ablit_layers=%u\n",
                eng.max_ctx(), eng.slot_ctx, eng.res_ctx, eng.vocab(), opt.mode.c_str(), opt.kv_bits, opt.mtp ? mtp_k : 0u, mtp_gate, res_gib, eng.has_vision() ? 1 : 0,
                eng.ablit_available() ? 1 : 0, eng.ablit_enabled() ? 1 : 0, eng.ablit_scale(), eng.ablit_layers);
    std::fflush(stdout);

    struct VisItem { uint32_t kind, gt, gh, gw; std::vector<float> emb; };
    std::vector<VisItem> vis_queue;
    constexpr uint32_t IMG_TOK = 248056u, VID_TOK = 248057u;
    bool seq_has_vis = false;

    std::vector<uint32_t> seq;
    int sess_bound = -1;
    size_t sess_saved_len = 0;
    MtpGate gate;
    gate.mode = mtp_gate;
    uint64_t nreq = 0;
    std::string line;
    std::vector<char> lbuf(1 << 20);
    using C = std::chrono::steady_clock;

    struct BatchSlot {
        bool active = false;
        bool prefilling = false;
        uint32_t cur_tok = 0;
        size_t prompt_len = 0;
        size_t reused = 0;
        size_t pf_off = 0;
        std::vector<uint32_t> seq;
        std::vector<uint32_t> pf_ids;
        int gen = 0, n_max = 512;
        double temp = 0.7, top_p = 0.8, min_p = 0.0, rep_p = 1.0, pres_p = 0.0, freq_p = 0.0;
        int top_k = 20;
        std::vector<uint32_t> stops;
        std::unordered_map<uint32_t, int> gen_cnt;
        std::mt19937_64 rng;
        C::time_point t_pf0, t_gen0;
        double pf_s = 0.0;
    };
    std::array<BatchSlot, 4> bslots{};
    uint32_t pf_tick = 0;
    uint32_t pf_rr = 0;
    auto finish_bslot = [&](uint32_t s, const char* reason) {
        auto& bs = bslots[s];
        if (!bs.active) return;
        double gen_s = 0.0;
        if (bs.prefilling) {
            bs.pf_s = std::chrono::duration<double>(C::now() - bs.t_pf0).count();
            bs.prefilling = false;
            bs.pf_ids.clear();
        } else {
            gen_s = std::chrono::duration<double>(C::now() - bs.t_gen0).count();
        }
        double tps = (bs.gen > 0 && gen_s > 0.0) ? (double(bs.gen) / gen_s) : 0.0;
        uint64_t h_hits = eng.has_pooled_layers ? eng.hybrid_pool.dec_hits : 1ull;
        uint64_t h_miss = eng.has_pooled_layers ? eng.hybrid_pool.dec_misses : 0ull;
        uint64_t h_l2   = eng.has_pooled_layers ? eng.hybrid_pool.l2_hits : 0ull;
        std::printf("BD %u prompt=%zu reused=%zu gen=%d prefill_s=%.4f gen_s=%.4f reason=%s hits=%llu misses=%llu l2_hits=%llu tps=%.2f\n",
                    s, bs.prompt_len, bs.reused, bs.gen, bs.pf_s, gen_s, reason, (unsigned long long)h_hits, (unsigned long long)h_miss, (unsigned long long)h_l2, tps);
        bs.active = false;
        bs.prefilling = false;
        bs.pf_ids.clear();
        bs.gen_cnt.clear();
    };
    auto emit_first_tok = [&](uint32_t s) {
        auto& bs = bslots[s];
        bs.t_gen0 = C::now();
        bs.pf_s = std::chrono::duration<double>(bs.t_gen0 - bs.t_pf0).count();
        if (bs.n_max <= 0) {
            finish_bslot(s, "length");
            return;
        }
        uint32_t nxt = (bs.temp <= 0.0) ? eng.argmax_at(0) :
            sample_token(eng.logits_ptr_at(0), eng.topk_ptr_at(0), eng.vocab(), bs.temp, bs.top_p, bs.top_k, bs.min_p, bs.rep_p, bs.pres_p, bs.freq_p, bs.gen_cnt, bs.rng);
        std::printf("BT %u %u\n", s, nxt);
        ++bs.gen;
        ++bs.gen_cnt[nxt];
        bs.cur_tok = nxt;
        bool is_stop = std::find(bs.stops.begin(), bs.stops.end(), nxt) != bs.stops.end();
        if (is_stop) finish_bslot(s, "stop");
        else if (bs.gen >= bs.n_max) finish_bslot(s, "length");
        else if (eng.slots[s].pos + 1u >= eng.slot_ctx) finish_bslot(s, "context");
    };

    while (std::fgets(lbuf.data(), int(lbuf.size()), stdin)) {
        line.assign(lbuf.data());
        while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
        if (line.empty() || line == "X") continue;
        if (line == "Q") break;
        if (line[0] == 'A' && (line.size() == 1 || line[1] == ' ')) {
            if (!eng.ablit_available()) {
                std::printf("A ok=0 err=unavailable\n");
                std::fflush(stdout);
                continue;
            }
            bool any_act = false;
            for (uint32_t i = 0; i < 4u; ++i) if (bslots[i].active) any_act = true;
            if (any_act) {
                std::printf("A ok=0 err=busy\n");
                std::fflush(stdout);
                continue;
            }
            float sc = eng.ablit_enabled() ? 0.0f : 1.0f;
            std::istringstream ass(line.size() > 1 ? line.substr(1) : "");
            std::string tok;
            while (ass >> tok) {
                size_t q = tok.find('=');
                if (q != std::string::npos) {
                    std::string k = tok.substr(0, q), v = tok.substr(q + 1);
                    if (k == "scale") sc = std::clamp(float(std::stod(v)), 0.0f, 2.0f);
                    else if (k == "enabled") sc = (std::stod(v) != 0.0) ? 1.0f : 0.0f;
                } else {
                    sc = std::clamp(float(std::stod(tok)), 0.0f, 2.0f);
                }
            }
            eng.set_ablit(sc);
            eng.reset();
            seq.clear();
            sess_bound = -1;
            sess_saved_len = 0;
            seq_has_vis = false;
            for (auto& b : bslots) b.seq.clear();
            std::printf("A ok=1 enabled=%d scale=%.2f layers=%u\n",
                        eng.ablit_enabled() ? 1 : 0, eng.ablit_scale(), eng.ablit_layers);
            std::fflush(stdout);
            continue;
        }
        if (line == "I") {
            uint32_t nact = 0; for (uint32_t i = 0; i < 4u; ++i) if (bslots[i].active) ++nact;
            uint64_t h_l2 = eng.has_pooled_layers ? eng.hybrid_pool.l2_hits : 0ull;
            std::printf("I ctx=%zu requests=%llu hits=%zu misses=0 l2_hits=%llu active_batch=%u io_s=0.0 gpu_s=%.1f\n",
                        seq.size(), (unsigned long long)nreq, seq.size(), (unsigned long long)h_l2, nact, eng.t_gpu);
            std::fflush(stdout);
            continue;
        }
        if (line[0] == 'V') {
            vis_queue.clear();
            std::string vpath;
            std::istringstream vss(line.substr(1));
            std::string vt;
            while (vss >> vt) {
                size_t q = vt.find('=');
                if (q != std::string::npos && vt.substr(0, q) == "path") vpath = vt.substr(q + 1);
            }
            if (!eng.has_vision()) { std::printf("E vision not enabled\n"); std::fflush(stdout); continue; }
            try {
                auto tv0 = C::now();
                std::ifstream vf(vpath, std::ios::binary);
                if (!vf) throw std::runtime_error("cannot open " + vpath);
                uint32_t magic = 0, n_items = 0;
                vf.read(reinterpret_cast<char*>(&magic), 4);
                vf.read(reinterpret_cast<char*>(&n_items), 4);
                if (magic != 0x51345649u) throw std::runtime_error("bad vision magic");
                size_t tot_toks = 0;
                for (uint32_t k = 0; k < n_items; ++k) {
                    VisItem it{};
                    vf.read(reinterpret_cast<char*>(&it.kind), 4);
                    vf.read(reinterpret_cast<char*>(&it.gt), 4);
                    vf.read(reinterpret_cast<char*>(&it.gh), 4);
                    vf.read(reinterpret_cast<char*>(&it.gw), 4);
                    size_t np = size_t(it.gt) * it.gh * it.gw;
                    std::vector<float> patches(np * 1536ull);
                    vf.read(reinterpret_cast<char*>(patches.data()), std::streamsize(patches.size() * 4ull));
                    if (!vf) throw std::runtime_error("truncated vision file");
                    eng.encode_vision(patches.data(), it.gt, it.gh, it.gw, it.emb);
                    tot_toks += it.emb.size() / 2048ull;
                    vis_queue.push_back(std::move(it));
                }
                double ms = std::chrono::duration<double, std::milli>(C::now() - tv0).count();
                std::printf("V ok=1 items=%u tokens=%zu ms=%.1f\n", n_items, tot_toks, ms);
            } catch (const std::exception& e) {
                vis_queue.clear();
                std::printf("E vision: %s\n", e.what());
            }
            std::fflush(stdout);
            continue;
        }
        if (line.size() >= 2 && line[0] == 'B') {
            if (line[1] == '+') {
                std::unordered_map<std::string, std::string> kv;
                std::istringstream ss(line.substr(2));
                std::string tok;
                while (ss >> tok) {
                    size_t q = tok.find('=');
                    if (q != std::string::npos) kv[tok.substr(0, q)] = tok.substr(q + 1);
                }
                auto num = [&](const char* k, double d) {
                    auto it = kv.find(k);
                    return (it == kv.end() || it->second.empty()) ? d : std::stod(it->second);
                };
                uint32_t s = uint32_t(num("slot", 0));
                if (s >= 4u) { std::printf("E bad slot\n"); std::fflush(stdout); continue; }
                if (!seq.empty() || eng.pos > 0u) {
                    eng.reset();
                    for (auto& b : bslots) b.seq.clear();
                }
                seq.clear(); sess_bound = -1; sess_saved_len = 0; seq_has_vis = false;
                auto& bs = bslots[s];
                auto prev_seq = std::move(bs.seq);
                bs = BatchSlot{};
                auto ids = parse_u32_csv(kv["ids"]);
                bs.stops = parse_u32_csv(kv["stop"]);
                bs.prompt_len = ids.size();
                bs.n_max = int(num("n", 512));
                bs.temp = num("t", 0.7); bs.top_p = num("p", 0.8); bs.min_p = num("m", 0.0);
                bs.top_k = int(num("k", 20));
                bs.rep_p = num("r", 1.0); bs.pres_p = num("pp", 0.0); bs.freq_p = num("fp", 0.0);
                uint64_t seed = uint64_t(num("s", 0));
                if (seed == 0) seed = uint64_t(C::now().time_since_epoch().count()) ^ (uint64_t(s + 1) * 0x9e3779b97f4a7c15ull);
                bs.rng.seed(seed);
                ++nreq;
                bs.t_pf0 = C::now();
                if (ids.empty() || ids.size() >= eng.slot_ctx) {
                    bs.active = true; bs.t_gen0 = C::now();
                    finish_bslot(s, "context");
                } else {
                    size_t reuse = 0;
                    if (!prev_seq.empty() && prev_seq.size() == eng.slots[s].pos && ids.size() > prev_seq.size() &&
                        std::equal(prev_seq.begin(), prev_seq.end(), ids.begin())) {
                        reuse = prev_seq.size();
                    }
                    bs.reused = reuse;
                    if (reuse == 0) eng.reset_slot(s);
                    bool has_other_dec = false;
                    for (uint32_t i = 0; i < 4u; ++i) if (i != s && bslots[i].active && !bslots[i].prefilling) has_other_dec = true;
                    const size_t todo = ids.size() - reuse;
                    const size_t init_slice = has_other_dec ? 512u : 2048u;
                    if (todo <= init_slice) {
                        eng.prefill_slot(s, ids.data() + reuse, uint32_t(todo), true);
                        bs.seq = std::move(ids);
                        bs.active = true;
                        emit_first_tok(s);
                    } else {
                        eng.prefill_slot(s, ids.data() + reuse, uint32_t(init_slice), false);
                        bs.pf_off = reuse + init_slice;
                        bs.seq.assign(ids.begin(), ids.begin() + bs.pf_off);
                        bs.pf_ids = std::move(ids);
                        bs.prefilling = true;
                        bs.active = true;
                        std::printf("BP %u %zu %zu\n", s, bs.pf_off, bs.prompt_len);
                    }
                }
                uint32_t nact = 0; for (uint32_t i = 0; i < 4u; ++i) if (bslots[i].active) ++nact;
                std::printf("BK %u\n", nact);
                std::fflush(stdout);
                continue;
            }
            if (line[1] == 'S') {
                uint32_t sids[4], toks[4], nb = 0;
                for (uint32_t s = 0; s < 4u; ++s) {
                    if (bslots[s].active && !bslots[s].prefilling) { sids[nb] = s; toks[nb] = bslots[s].cur_tok; ++nb; }
                }
                if (nb > 0u) {
                    eng.batch_step(sids, toks, nb, true);
                    for (uint32_t b = 0; b < nb; ++b) {
                        uint32_t s = sids[b];
                        auto& bs = bslots[s];
                        bs.seq.push_back(bs.cur_tok);
                        const bool has_pen = (bs.rep_p != 1.0 || bs.pres_p != 0.0 || bs.freq_p != 0.0) && !bs.gen_cnt.empty();
                        uint32_t nxt = (bs.temp <= 0.0 && !has_pen) ? eng.argmax_at(b) :
                            sample_token(eng.logits_ptr_at(b), eng.topk_ptr_at(b), eng.vocab(), bs.temp, bs.top_p, bs.top_k, bs.min_p, bs.rep_p, bs.pres_p, bs.freq_p, bs.gen_cnt, bs.rng);
                        std::printf("BT %u %u\n", s, nxt);
                        ++bs.gen;
                        ++bs.gen_cnt[nxt];
                        bs.cur_tok = nxt;
                        bool is_stop = std::find(bs.stops.begin(), bs.stops.end(), nxt) != bs.stops.end();
                        if (is_stop) finish_bslot(s, "stop");
                        else if (bs.gen >= bs.n_max) finish_bslot(s, "length");
                        else if (eng.slots[s].pos + 1u >= eng.slot_ctx) finish_bslot(s, "context");
                    }
                }
                // Interleave chunked prefill (round-robin, starvation-free): 1024 tok every 4 decode steps (or 2048 when no slot is decoding).
                ++pf_tick;
                if (nb == 0u || (pf_tick & 3u) == 0u) {
                    const size_t slice = (nb == 0u) ? 2048u : 1024u;
                    for (uint32_t k = 0; k < 4u; ++k) {
                        uint32_t s = (pf_rr + k) & 3u;
                        auto& bs = bslots[s];
                        if (!bs.active || !bs.prefilling) continue;
                        size_t rem = bs.pf_ids.size() - bs.pf_off;
                        size_t n = std::min(rem, slice);
                        bool done = (n == rem);
                        eng.prefill_slot(s, bs.pf_ids.data() + bs.pf_off, uint32_t(n), done);
                        bs.seq.insert(bs.seq.end(), bs.pf_ids.begin() + bs.pf_off, bs.pf_ids.begin() + bs.pf_off + n);
                        bs.pf_off += n;
                        pf_rr = (s + 1u) & 3u;
                        if (done) {
                            bs.prefilling = false;
                            bs.pf_ids.clear();
                            emit_first_tok(s);
                        } else {
                            std::printf("BP %u %zu %zu\n", s, bs.pf_off, bs.prompt_len);
                        }
                        break;
                    }
                }
                uint32_t nact = 0; for (uint32_t i = 0; i < 4u; ++i) if (bslots[i].active) ++nact;
                std::printf("BK %u\n", nact);
                std::fflush(stdout);
                continue;
            }
            if (line[1] == 'F') {
                uint32_t s = 4u;
                size_t q = line.find("slot=");
                if (q != std::string::npos) s = uint32_t(std::stoul(line.substr(q + 5)));
                if (s < 4u && !bslots[s].active) {
                    eng.reset_slot(s);
                    bslots[s].seq.clear();
                }
                uint32_t nact = 0; for (uint32_t i = 0; i < 4u; ++i) if (bslots[i].active) ++nact;
                std::printf("BK %u\n", nact);
                std::fflush(stdout);
                continue;
            }
            if (line[1] == 'X') {
                uint32_t s = 4u;
                size_t q = line.find("slot=");
                if (q != std::string::npos) s = uint32_t(std::stoul(line.substr(q + 5)));
                if (s < 4u && bslots[s].active) finish_bslot(s, "cancel");
                uint32_t nact = 0; for (uint32_t i = 0; i < 4u; ++i) if (bslots[i].active) ++nact;
                std::printf("BK %u\n", nact);
                std::fflush(stdout);
                continue;
            }
        }
        if (line[0] != 'G') {
            std::printf("E unknown command\n");
            std::fflush(stdout);
            continue;
        }
        std::unordered_map<std::string, std::string> kv;
        std::istringstream ss(line.substr(1));
        std::string tok;
        while (ss >> tok) {
            size_t q = tok.find('=');
            if (q != std::string::npos) kv[tok.substr(0, q)] = tok.substr(q + 1);
        }
        auto num = [&](const char* k, double d) {
            auto it = kv.find(k);
            return (it == kv.end() || it->second.empty()) ? d : std::stod(it->second);
        };
        auto ids = parse_u32_csv(kv["ids"]);
        auto stops = parse_u32_csv(kv["stop"]);
        int n_max = int(num("n", 512));
        double temp = num("t", 0.7), top_p = num("p", 0.8), min_p = num("m", 0.0);
        int top_k = int(num("k", 20));
        double rep_p = num("r", 1.0), pres_p = num("pp", 0.0), freq_p = num("fp", 0.0);
        uint64_t seed = uint64_t(num("s", 0));
        if (seed == 0) seed = uint64_t(C::now().time_since_epoch().count());
        std::mt19937_64 rng(seed);
        ++nreq;

        auto t0 = C::now();
        bool has_vis = std::any_of(ids.begin(), ids.end(), [&](uint32_t x) { return x == IMG_TOK || x == VID_TOK; });
        size_t vis_q_toks = 0;
        for (const auto& v : vis_queue) vis_q_toks += v.emb.size() / 2048ull;
        size_t reuse = 0;
        bool did_reset = false;
        if (ids.size() > seq.size() && std::equal(seq.begin(), seq.end(), ids.begin())) {
            reuse = seq.size();
        }
        if (reuse > 0 && !vis_queue.empty()) {
            size_t vis_old = 0, vis_new = 0;
            for (size_t k = 0; k < reuse; ++k) if (ids[k] == IMG_TOK || ids[k] == VID_TOK) ++vis_old;
            for (size_t k = reuse; k < ids.size(); ++k) if (ids[k] == IMG_TOK || ids[k] == VID_TOK) ++vis_new;
            if (vis_new == vis_q_toks) {
                // vis_queue holds only the new tail media items
            } else if (vis_old + vis_new == vis_q_toks) {
                size_t skip = 0, dropped_toks = 0;
                while (skip < vis_queue.size() && dropped_toks < vis_old) {
                    dropped_toks += vis_queue[skip].emb.size() / 2048ull;
                    ++skip;
                }
                if (dropped_toks == vis_old) {
                    vis_queue.erase(vis_queue.begin(), vis_queue.begin() + skip);
                } else {
                    reuse = 0;
                }
            } else {
                reuse = 0;
            }
        }
        if (reuse == 0) {
            eng.reset();
            seq.clear();
            for (auto& b : bslots) b.seq.clear();
            seq_has_vis = false;
            sess_bound = -1;
            sess_saved_len = 0;
            did_reset = true;
        }
        if (has_vis) seq_has_vis = true;
        if (!has_vis && !seq_has_vis && eng.sess_on() && ids.size() >= 256 && reuse < ids.size()) {
            auto hit = eng.sess_best(ids, ids.size());
            if (hit.s >= 0 && hit.pos > reuse) {
                if (!did_reset) { eng.reset(); seq.clear(); }
                sess_bound = hit.s;
                const uint32_t r = eng.session_restore(hit.s, hit.pos);
                if (r > 0) {
                    reuse = r;
                    sess_saved_len = r;
                    seq.assign(ids.begin(), ids.begin() + r);
                    std::fprintf(stderr, "[qwen4] kv-store: resumed %u tokens (session %d)\n", r, hit.s);
                }
            }
        }
        std::string reason = "length";
        bool cancelled = false;
        if (ids.size() > eng.max_ctx()) reason = "context";

        std::vector<const float*> emb_ptrs;
        std::vector<uint32_t> pos3_all;
        if (!vis_queue.empty() && reason != "context" && reuse < ids.size()) {
            struct VisSlice { uint32_t lh, lw; const float* ptr; };
            std::vector<VisSlice> slices;
            for (const auto& v : vis_queue) {
                uint32_t lh = v.gh / 2u, lw = v.gw / 2u;
                for (uint32_t t = 0; t < v.gt; ++t) {
                    slices.push_back({lh, lw, v.emb.data() + size_t(t) * lh * lw * 2048ull});
                }
            }
            emb_ptrs.assign(ids.size(), nullptr);
            pos3_all.assign(ids.size() * 4ull, 0u);
            uint32_t cur_pos = uint32_t(int32_t(reuse) + eng.rope_delta);
            size_t sl_i = 0;
            for (size_t k = reuse; k < ids.size(); ) {
                if (ids[k] == IMG_TOK || ids[k] == VID_TOK) {
                    if (sl_i >= slices.size()) {
                        pos3_all[k * 4u + 0] = pos3_all[k * 4u + 1] = pos3_all[k * 4u + 2] = cur_pos++;
                        ++k;
                        continue;
                    }
                    const auto& sl = slices[sl_i++];
                    size_t n = size_t(sl.lh) * sl.lw;
                    for (size_t j = 0; j < n && k + j < ids.size(); ++j) {
                        uint32_t hi = uint32_t(j / sl.lw), wi = uint32_t(j % sl.lw);
                        emb_ptrs[k + j] = sl.ptr + j * 2048ull;
                        pos3_all[(k + j) * 4u + 0] = cur_pos;
                        pos3_all[(k + j) * 4u + 1] = cur_pos + hi;
                        pos3_all[(k + j) * 4u + 2] = cur_pos + wi;
                    }
                    cur_pos += std::max(sl.lh, sl.lw);
                    k += n;
                } else {
                    pos3_all[k * 4u + 0] = pos3_all[k * 4u + 1] = pos3_all[k * 4u + 2] = cur_pos++;
                    ++k;
                }
            }
            eng.rope_delta = int32_t(cur_pos) - int32_t(ids.size());
        }
        const bool use_vis_arr = !emb_ptrs.empty();
        uint32_t last_slot = 0;
        if (reason != "context" && reuse < ids.size()) {
            if (opt.mtp && reuse > 0) {
                eng.mtp_step(ids[reuse], uint32_t(reuse - 1), true, false, nullptr, 0xFFFFFFFFu, use_vis_arr ? emb_ptrs[reuse] : nullptr);
            }
            size_t i = reuse;
            size_t last_prog = reuse;
            while (i < ids.size()) {
                const size_t rem = ids.size() - i;
                uint32_t chunk = (rem >= 5) ? uint32_t(std::min<size_t>(eng.pf_max_nb, rem)) : uint32_t(rem);
                bool last = (i + chunk == ids.size());
                const float* const* ep = use_vis_arr ? (emb_ptrs.data() + i) : nullptr;
                const uint32_t* p3 = use_vis_arr ? (pos3_all.data() + i * 4ull) : nullptr;
                if (chunk >= 5) {
                    uint32_t mtp_cnt = opt.mtp ? uint32_t(std::min<size_t>(chunk, ids.size() - 1 - i)) : 0u;
                    const float* const* mep = (use_vis_arr && mtp_cnt > 0) ? (emb_ptrs.data() + i + 1) : nullptr;
                    eng.prefill_chunk(ids.data() + i, chunk, last, mtp_cnt > 0 ? (ids.data() + i + 1) : nullptr, mtp_cnt, ep, p3, mep);
                    if (last) last_slot = 0;
                } else if (chunk >= 2) {
                    eng.verify_batch(ids.data() + i, chunk, last, ep, p3);
                    eng.commit_verify(chunk);
                    if (opt.mtp) {
                        for (uint32_t b = 0; b < chunk && (i + b + 1) < ids.size(); ++b) {
                            eng.mtp_step(ids[i + b + 1], uint32_t(i + b), true, false, nullptr, b, use_vis_arr ? emb_ptrs[i + b + 1] : nullptr, p3 ? (p3 + b * 4u) : nullptr);
                        }
                    }
                    if (last) last_slot = chunk - 1;
                } else {
                    eng.step(ids[i], last, ep ? ep[0] : nullptr, p3);
                    if (opt.mtp && (i + 1) < ids.size()) {
                        eng.mtp_step(ids[i + 1], uint32_t(i), true, false, nullptr, 0, use_vis_arr ? emb_ptrs[i + 1] : nullptr, p3);
                    }
                    if (last) last_slot = 0;
                }
                for (uint32_t b = 0; b < chunk; ++b) seq.push_back(ids[i + b]);
                i += chunk;
                if (!seq_has_vis && eng.sess_on() && !last && seq.size() >= sess_saved_len + eng.sess.ck_gap) {
                    eng.session_save(sess_bound, seq);
                    if (sess_bound >= 0) sess_saved_len = seq.size();
                }
                if ((i - last_prog >= 32) || last) {
                    last_prog = i;
                    std::printf("P %zu %zu\n", i - reuse, ids.size() - reuse);
                    std::fflush(stdout);
                    if (cancel_pending()) { cancelled = true; reason = "cancel"; break; }
                }
            }
        }
        auto t1 = C::now();
        double gpu_s0 = eng.t_gpu;
        int gen = 0;
        uint32_t mtp_drafts = 0, mtp_acc = 0;
        uint32_t req_d[4]{};
        gate.set_temp(temp);
        std::unordered_map<uint32_t, int> gen_cnt;
        auto is_stop = [&](uint32_t id) { return std::find(stops.begin(), stops.end(), id) != stops.end(); };
        auto pick_tok = [&](uint32_t slot) -> uint32_t {
            const bool has_pen = (rep_p != 1.0 || pres_p != 0.0 || freq_p != 0.0) && !gen_cnt.empty();
            if (temp <= 0.0 && !has_pen) return eng.argmax_at(slot);
            return sample_token(eng.logits_ptr_at(slot), eng.topk_ptr_at(slot), eng.vocab(), temp, top_p, top_k, min_p, rep_p, pres_p, freq_p, gen_cnt, rng);
        };
        if (!cancelled && reason != "context" && n_max > 0) {
            uint32_t nxt = pick_tok(last_slot);
            while (gen < n_max) {
                std::printf("T %u\n", nxt);
                std::fflush(stdout);
                ++gen;
                ++gen_cnt[nxt];
                if (is_stop(nxt)) { reason = "stop"; break; }
                if (gen >= n_max) { reason = "length"; break; }
                if (seq.size() + 1 >= eng.max_ctx()) { reason = "context"; break; }
                if (cancel_pending()) { cancelled = true; reason = "cancel"; break; }
                if (opt.mtp) {
                    uint32_t rem_gen = uint32_t(n_max - gen);
                    uint32_t rem_ctx = uint32_t(eng.max_ctx() - seq.size() - 1);
                    uint32_t max_D = std::min<uint32_t>(mtp_k, std::min<uint32_t>(rem_gen, rem_ctx));
                    if (max_D >= 1) {
                        uint32_t cand[4];
                        uint32_t draft_bins[3]{};
                        cand[0] = nxt;
                        uint32_t base_pos = eng.pos - 1;
                        uint32_t prev = nxt;
                        uint32_t D = 0;
                        double cur_exp = 1.0, chain_p = 1.0;
                        for (uint32_t j = 0; j < max_D; ++j) {
                            if (j > 0 && !gate.want_draft(j, cur_exp, chain_p, D)) break;
                            float conf = 0.0f;
                            auto td0 = C::now();
                            prev = eng.mtp_step(prev, base_pos + j, j == 0, true, &conf);
                            gate.obs_draft(std::chrono::duration<double, std::milli>(C::now() - td0).count());
                            if (!gate.want_verify(j, conf, cur_exp, chain_p, j + 1)) break;
                            uint32_t bin = MtpGate::to_bin(conf);
                            draft_bins[j] = bin;
                            cand[j + 1] = prev;
                            chain_p *= gate.est_acc(j, bin);
                            cur_exp += chain_p;
                            D = j + 1;
                        }
                        if (D >= 1) {
                            ++req_d[D];
                            mtp_drafts += D;
                            double g0 = eng.t_gpu;
                            eng.verify_batch(cand, 1 + D, true);
                            gate.obs_ver(D, (eng.t_gpu - g0) * 1000.0);
                            uint32_t acc = 1;
                            uint32_t bonus = 0;
                            bool stopped = false;
                            for (uint32_t j = 0; j < D; ++j) {
                                auto [ok, tok_out] = verify_draft_sample(
                                    eng.logits_ptr_at(j), eng.topk_ptr_at(j), eng.argmax_at(j), eng.vocab(), cand[j + 1],
                                    temp, top_p, top_k, min_p, rep_p, pres_p, freq_p, gen_cnt, rng);
                                gate.obs_acc(j, draft_bins[j], ok);
                                if (ok) {
                                    std::printf("T %u\n", tok_out);
                                    std::fflush(stdout);
                                    ++gen;
                                    ++gen_cnt[tok_out];
                                    ++mtp_acc;
                                    if (is_stop(tok_out)) { reason = "stop"; stopped = true; break; }
                                    if (gen >= n_max) { reason = "length"; stopped = true; break; }
                                    ++acc;
                                } else {
                                    bonus = tok_out;
                                    break;
                                }
                            }
                            if (!stopped && acc == 1 + D) {
                                bonus = pick_tok(D);
                            }
                            eng.commit_verify(acc);
                            for (uint32_t j = 0; j < acc; ++j) seq.push_back(cand[j]);
                            if (stopped) break;
                            nxt = bonus;
                            continue;
                        }
                    }
                }
                double g0 = eng.t_gpu;
                eng.step(nxt, true);
                gate.obs_step((eng.t_gpu - g0) * 1000.0);
                ++req_d[0];
                seq.push_back(nxt);
                nxt = pick_tok(0);
            }
        }
        auto t2 = C::now();
        double pf_s = std::chrono::duration<double>(t1 - t0).count();
        double gen_s = std::chrono::duration<double>(t2 - t1).count();
        double gpu_ms = gen > 0 ? ((eng.t_gpu - gpu_s0) * 1000.0 / double(gen)) : 0.0;
        double tps = (gen > 0 && gen_s > 0.0) ? (double(gen) / gen_s) : 0.0;
        if (mtp_drafts > 0 || opt.mtp) {
            double sa = mtp_drafts > 0 ? double(mtp_acc) / double(mtp_drafts) : 0.0;
            uint64_t h_hits = eng.has_pooled_layers ? eng.hybrid_pool.dec_hits : 1ull;
            uint64_t h_miss = eng.has_pooled_layers ? eng.hybrid_pool.dec_misses : 0ull;
            uint64_t h_l2   = eng.has_pooled_layers ? eng.hybrid_pool.l2_hits : 0ull;
            std::printf("D prompt=%zu reused=%zu gen=%d prefill_s=%.4f gen_s=%.4f reason=%s hits=%llu misses=%llu l2_hits=%llu spec_acc=%.4f drafts=%u acc=%u d0=%u d1=%u d2=%u d3=%u tps=%.2f gpu_ms=%.2f\n",
                        ids.size(), reuse, gen, pf_s, gen_s, reason.c_str(), (unsigned long long)h_hits, (unsigned long long)h_miss, (unsigned long long)h_l2, sa, mtp_drafts, mtp_acc, req_d[0], req_d[1], req_d[2], req_d[3], tps, gpu_ms);
        } else {
            uint64_t h_hits = eng.has_pooled_layers ? eng.hybrid_pool.dec_hits : 1ull;
            uint64_t h_miss = eng.has_pooled_layers ? eng.hybrid_pool.dec_misses : 0ull;
            uint64_t h_l2   = eng.has_pooled_layers ? eng.hybrid_pool.l2_hits : 0ull;
            std::printf("D prompt=%zu reused=%zu gen=%d prefill_s=%.4f gen_s=%.4f reason=%s hits=%llu misses=%llu l2_hits=%llu tps=%.2f gpu_ms=%.2f\n",
                        ids.size(), reuse, gen, pf_s, gen_s, reason.c_str(), (unsigned long long)h_hits, (unsigned long long)h_miss, (unsigned long long)h_l2, tps, gpu_ms);
        }
        std::fflush(stdout);
        vis_queue.clear();
        if (!seq_has_vis && eng.sess_on() && seq.size() >= 256 && (sess_bound < 0 || seq.size() >= sess_saved_len + 256)) {
            eng.session_save(sess_bound, seq);
            if (sess_bound >= 0) sess_saved_len = seq.size();
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    ps5lm::qwen4::EngineOpts opt;
    std::string ids_str = "760,6511,314,9338,369";
    std::string dump_logits;
    uint32_t gen = 32;
    uint32_t eos = 248044;
    uint32_t mtp_k = 1;
    double mtp_gate = 0.0;
    uint32_t prompt_len = 0;
    bool serve = false;
    bool test_mtp = false;
    uint32_t bench_batch = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error("missing value for " + a);
            return argv[++i];
        };
        if      (a == "--dir")         opt.dir = nx();
        else if (a == "--shaders")     opt.shaders = nx();
        else if (a == "--prefix" || a == "--pack") opt.prefix = nx();
        else if (a == "--mode")        opt.mode = nx();
        else if (a == "--pool-slots")  opt.pool_slots = uint32_t(std::stoul(nx()));
        else if (a == "--kv-reserve-mb") opt.kv_reserve_mib = std::stod(nx());
        else if (a == "--max-ctx")     opt.max_ctx = uint32_t(std::stoul(nx()));
        else if (a == "--kv-bits")     opt.kv_bits = uint32_t(std::stoul(nx()));
        else if (a == "--sparse-idx")  opt.sparse_idx = (std::stoul(nx()) != 0);
        else if (a == "--no-sparse")   opt.sparse_idx = false;
        else if (a == "--kv-store")    opt.kv_store = nx();
        else if (a == "--kv-store-gb") opt.kv_store_gb = std::stod(nx());
        else if (a == "--vision")      opt.vision = (i + 1 < argc && argv[i + 1][0] != '-') ? nx() : "auto";
        else if (a == "--ablit")       opt.ablit = (i + 1 < argc && argv[i + 1][0] != '-') ? nx() : "auto";
        else if (a == "--ablit-scale") opt.ablit_scale = std::clamp(float(std::stod(nx())), 0.0f, 2.0f);
        else if (a == "--prefill-chunk") opt.prefill_chunk = uint32_t(std::stoul(nx()));
        else if (a == "--prompt-len")  prompt_len = uint32_t(std::stoul(nx()));
        else if (a == "--ids")         ids_str = nx();
        else if (a == "--gen")         gen = uint32_t(std::stoul(nx()));
        else if (a == "--eos")         eos = uint32_t(std::stoul(nx()));
        else if (a == "--dump-logits") dump_logits = nx();
        else if (a == "--prof")        opt.prof = true;
        else if (a == "--mtp")         opt.mtp = true;
        else if (a == "--mtp-k")       { opt.mtp = true; mtp_k = std::clamp<uint32_t>(uint32_t(std::stoul(nx())), 1u, 3u); }
        else if (a == "--mtp-gate")    { opt.mtp = true; mtp_gate = std::stod(nx()); }
        else if (a == "--test-mtp")    { opt.mtp = true; test_mtp = true; }
        else if (a == "--serve")       serve = true;
        else if (a == "--bench-batch") bench_batch = std::clamp<uint32_t>(uint32_t(std::stoul(nx())), 1u, 4u);
        else if (a == "--pool-mib")    (void)nx();  // compatibility with server wrapper
    }

    if (serve) return serve_loop(opt, mtp_k, mtp_gate);

    auto ids = parse_u32_csv(ids_str);
    if (ids.empty()) { std::fprintf(stderr, "no prompt ids\n"); return 1; }
    if (prompt_len > ids.size()) {
        size_t base_n = ids.size();
        ids.reserve(prompt_len);
        while (ids.size() < prompt_len) ids.push_back(ids[ids.size() % base_n]);
    }

    ps5lm::qwen4::Qwen4FlashEngine eng(opt);

    if (bench_batch > 0) {
        uint32_t sids[4] = {0, 1, 2, 3};
        uint32_t cur[4]{};
        std::vector<std::vector<uint32_t>> outs(bench_batch);
        auto tp0 = std::chrono::steady_clock::now();
        for (uint32_t b = 0; b < bench_batch; ++b) {
            eng.reset_slot(b);
            std::vector<uint32_t> p = ids;
            if (b > 0) p.push_back(uint32_t(13 + b));  // distinct prompt per agent slot
            cur[b] = eng.prefill_slot(b, p.data(), uint32_t(p.size()), true);
            outs[b].push_back(cur[b]);
        }
        double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        auto td0 = std::chrono::steady_clock::now();
        uint32_t steps = (gen > 1) ? (gen - 1u) : 0u;
        for (uint32_t g = 0; g < steps; ++g) {
            eng.batch_step(sids, cur, bench_batch, true);
            for (uint32_t b = 0; b < bench_batch; ++b) {
                cur[b] = eng.argmax_at(b);
                outs[b].push_back(cur[b]);
            }
        }
        double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        uint32_t tot_tok = steps * bench_batch;
        double agg_tps = (dec_ms > 0.0) ? (double(tot_tok) * 1000.0 / dec_ms) : 0.0;
        std::fprintf(stderr, "[qwen4-batch] B=%u slot_ctx=%u res_ctx=%u prefill=%.1f ms | decode %u steps (%u tok) in %.1f ms -> %.2f tok/s aggregate (%.2f tok/s/agent, %.2f ms/step) | spill evicts=%llu loads=%llu\n",
                     bench_batch, eng.slot_ctx, eng.res_ctx, pf_ms, steps, tot_tok, dec_ms, agg_tps, agg_tps / double(bench_batch), dec_ms / std::max(1u, steps),
                     (unsigned long long)eng.kv_spill.stat_evicts, (unsigned long long)eng.kv_spill.stat_loads);
        for (uint32_t b = 0; b < bench_batch; ++b) {
            std::printf("SLOT%u:", b);
            for (size_t k = 0; k < std::min<size_t>(16, outs[b].size()); ++k) std::printf(" %u", outs[b][k]);
            std::printf("\n");
        }
        return 0;
    }

    // Prompt ingestion (matrix-matrix exl3_xmvl16 prefill_chunk for >=5 tokens, nb<=4 verify_batch for tiny tails)
    auto tp0 = std::chrono::steady_clock::now();
    uint32_t next_id = 0, last_slot = 0;
    if ((!opt.prof || prompt_len > 0) && ids.size() >= 2) {
        size_t i = 0;
        while (i < ids.size()) {
            const size_t rem = ids.size() - i;
            uint32_t chunk = (rem >= 5) ? uint32_t(std::min<size_t>(eng.pf_max_nb, rem)) : uint32_t(rem);
            bool last = (i + chunk == ids.size());
            if (chunk >= 5) {
                uint32_t mtp_cnt = opt.mtp ? uint32_t(std::min<size_t>(chunk, ids.size() - 1 - i)) : 0u;
                next_id = eng.prefill_chunk(ids.data() + i, chunk, last, mtp_cnt > 0 ? (ids.data() + i + 1) : nullptr, mtp_cnt);
                if (last) last_slot = 0;
            } else if (chunk >= 2) {
                eng.verify_batch(ids.data() + i, chunk, last);
                eng.commit_verify(chunk);
                if (opt.mtp) {
                    for (uint32_t b = 0; b < chunk && (i + b + 1) < ids.size(); ++b) {
                        eng.mtp_step(ids[i + b + 1], uint32_t(i + b), true, false, nullptr, b);
                    }
                }
                if (last) { next_id = eng.argmax_at(chunk - 1); last_slot = chunk - 1; }
            } else {
                next_id = eng.step(ids[i], last);
                if (opt.mtp && (i + 1) < ids.size()) {
                    eng.mtp_step(ids[i + 1], uint32_t(i), true, false, nullptr, 0);
                }
                if (last) last_slot = 0;
            }
            i += chunk;
        }
    } else {
        for (size_t i = 0; i < ids.size(); ++i) {
            if (opt.mtp && i > 0) eng.mtp_step(ids[i], uint32_t(i - 1), true, false);
            bool last = (i + 1 == ids.size());
            next_id = eng.step(ids[i], last);
        }
    }
    double pf_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
    std::fprintf(stderr, "[qwen4] prompt %zu tokens in %.1f ms (%.1f tok/s) -> first pred=%u\n",
                 ids.size(), pf_ms, double(ids.size()) * 1000.0 / std::max(pf_ms, 1e-3), next_id);

    const float* lg = eng.logits_ptr_at(last_slot);
    std::vector<uint32_t> idx(ps5lm::qwen4::Qwen4FlashEngine::VOCAB);
    for (uint32_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](uint32_t a, uint32_t b) { return lg[a] > lg[b]; });
    std::fprintf(stderr, "[qwen4] top5:");
    for (int k = 0; k < 5; ++k) std::fprintf(stderr, " %u(%.3f)", idx[k], lg[idx[k]]);
    std::fprintf(stderr, "\n");

    if (!dump_logits.empty()) {
        std::ofstream f(dump_logits, std::ios::binary);
        f.write(reinterpret_cast<const char*>(lg), ps5lm::qwen4::Qwen4FlashEngine::VOCAB * sizeof(float));
        std::fprintf(stderr, "[qwen4] dumped logits to %s\n", dump_logits.c_str());
    }

    std::vector<uint32_t> out_ids;
    if (test_mtp && gen > 0) {
        // Measure exact 1-step, 2-step, 3-step MTP acceptance rate and draft latency
        uint32_t acc1 = 0, acc2 = 0, acc3 = 0, n_eval = 0;
        double draft_ms_tot = 0.0;
        uint32_t draft_calls = 0;
        out_ids.push_back(next_id);
        for (uint32_t g = 1; g < gen; ++g) {
            if (next_id == eos) break;
            uint32_t base_pos = eng.pos - 1;  // trunk just finished pos-1
            auto tm0 = std::chrono::steady_clock::now();
            float c1 = 0, c2 = 0, c3 = 0;
            uint32_t d1 = eng.mtp_step(next_id, base_pos, true, true, &c1);
            uint32_t d2 = eng.mtp_step(d1, base_pos + 1, false, true, &c2);
            uint32_t d3 = eng.mtp_step(d2, base_pos + 2, false, true, &c3);
            draft_ms_tot += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
            draft_calls += 3;
            // Advance trunk on next_id to get true next token t1
            uint32_t t1 = eng.step(next_id, true);
            out_ids.push_back(t1);
            if (d1 == t1) ++acc1;
            ++n_eval;
            if (g <= 5) std::fprintf(stderr, "  [mtp g=%u] d1=%u(p=%.2f) true=%u %s | d2=%u(p=%.2f) d3=%u(p=%.2f)\n",
                                     g, d1, c1, t1, d1 == t1 ? "HIT" : "miss", d2, c2, d3, c3);
            next_id = t1;
        }
        std::fprintf(stderr, "[qwen4 mtp] D=1 accept: %u/%u (%.1f%%) | avg draft time: %.2f ms/draft\n",
                     acc1, n_eval, 100.0 * double(acc1) / std::max<uint32_t>(n_eval, 1),
                     draft_ms_tot / std::max<uint32_t>(draft_calls, 1));
        (void)acc2; (void)acc3;
    } else if (opt.mtp && gen > 0) {
        MtpGate gate;
        gate.mode = mtp_gate;
        out_ids.push_back(next_id);
        auto td0 = std::chrono::steady_clock::now();
        uint32_t produced = 0, verify_calls = 0, draft_toks = 0, acc_drafts = 0;
        uint32_t d_hist[4]{};
        double draft_ms = 0.0, verify_ms = 0.0;
        while (produced + 1 < gen && next_id != eos) {
            uint32_t rem = gen - 1 - produced;
            uint32_t max_D = std::min<uint32_t>(mtp_k, rem);
            if (max_D == 0 || eng.pos + 1 + max_D > eng.max_ctx()) {
                next_id = eng.step(next_id, true);
                out_ids.push_back(next_id);
                ++produced;
                continue;
            }
            uint32_t cand[4];
            uint32_t draft_bins[3]{};
            cand[0] = next_id;
            uint32_t base_pos = eng.pos - 1;
            uint32_t prev = next_id;
            uint32_t D = 0;
            double cur_exp = 1.0, chain_p = 1.0;
            for (uint32_t j = 0; j < max_D; ++j) {
                if (j > 0 && !gate.want_draft(j, cur_exp, chain_p, D)) break;
                float conf = 0.0f;
                auto tm0 = std::chrono::steady_clock::now();
                prev = eng.mtp_step(prev, base_pos + j, j == 0, true, &conf);
                double dms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tm0).count();
                draft_ms += dms;
                gate.obs_draft(dms);
                if (!gate.want_verify(j, conf, cur_exp, chain_p, j + 1)) break;
                uint32_t bin = MtpGate::to_bin(conf);
                draft_bins[j] = bin;
                cand[j + 1] = prev;
                chain_p *= gate.est_acc(j, bin);
                cur_exp += chain_p;
                D = j + 1;
            }
            if (D == 0) {
                double g0 = eng.t_gpu;
                next_id = eng.step(next_id, true);
                gate.obs_step((eng.t_gpu - g0) * 1000.0);
                ++d_hist[0];
                out_ids.push_back(next_id);
                ++produced;
                continue;
            }
            ++d_hist[D];
            draft_toks += D;

            double g0 = eng.t_gpu;
            auto tv0 = std::chrono::steady_clock::now();
            eng.verify_batch(cand, 1 + D, true);
            verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
            gate.obs_ver(D, (eng.t_gpu - g0) * 1000.0);
            ++verify_calls;

            uint32_t acc = 1;
            uint32_t bonus = eng.argmax_at(0);
            for (uint32_t j = 0; j < D; ++j) {
                bool ok = (bonus == cand[j + 1] && bonus != eos);
                gate.obs_acc(j, draft_bins[j], ok);
                if (ok) {
                    ++acc;
                    ++acc_drafts;
                    bonus = eng.argmax_at(j + 1);
                } else {
                    break;
                }
            }
            eng.commit_verify(acc);
            for (uint32_t j = 1; j < acc && produced + 1 < gen; ++j) {
                out_ids.push_back(cand[j]);
                ++produced;
            }
            if (produced + 1 < gen) {
                out_ids.push_back(bonus);
                ++produced;
            }
            next_id = bonus;
        }
        double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        if (produced > 0) {
            uint32_t tot_calls = verify_calls + d_hist[0];
            std::fprintf(stderr, "[qwen4 mtp] decode %u tokens in %.1f ms -> %.2f tok/s (%.2f ms/tok) | D<=%u gate=%.2f calls=%u mean_acc=%.2f (draft=%.1fms verify=%.1fms acc=%u/%u=%.1f%% d=%u/%u/%u/%u)\n",
                         produced, dec_ms, double(produced) * 1000.0 / dec_ms, dec_ms / double(produced),
                         mtp_k, mtp_gate, tot_calls, double(produced) / std::max<uint32_t>(tot_calls, 1),
                         draft_ms / std::max<uint32_t>(tot_calls, 1), verify_ms / std::max<uint32_t>(verify_calls, 1),
                         acc_drafts, draft_toks, 100.0 * double(acc_drafts) / std::max<uint32_t>(draft_toks, 1),
                         d_hist[0], d_hist[1], d_hist[2], d_hist[3]);
        }
    } else if (gen > 0) {
        out_ids.push_back(next_id);
        auto td0 = std::chrono::steady_clock::now();
        uint32_t produced = 0;
        for (uint32_t g = 1; g < gen; ++g) {
            if (next_id == eos) break;
            next_id = eng.step(next_id, true);
            out_ids.push_back(next_id);
            ++produced;
        }
        double dec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
        if (produced > 0) {
            std::fprintf(stderr, "[qwen4] decode %u tokens in %.1f ms -> %.2f tok/s (%.2f ms/tok)\n",
                         produced, dec_ms, double(produced) * 1000.0 / dec_ms, dec_ms / double(produced));
        }
    }

    if (eng.has_pooled_layers) {
        uint64_t tot = eng.hybrid_pool.dec_hits + eng.hybrid_pool.dec_misses;
        std::fprintf(stderr, "[qwen4-hybrid] res=%u pool=%u dec_hit=%.1f%% (%llu/%llu) pf_misses=%llu\n",
                     eng.n_resident_layers, eng.n_pooled_layers,
                     tot ? 100.0 * double(eng.hybrid_pool.dec_hits) / double(tot) : 0.0,
                     (unsigned long long)eng.hybrid_pool.dec_hits, (unsigned long long)tot,
                     (unsigned long long)eng.hybrid_pool.pf_misses);
    }
    eng.print_prof();
    std::printf("IDS:");
    for (uint32_t id : out_ids) std::printf(" %u", id);
    std::printf("\n");
    return 0;
}
