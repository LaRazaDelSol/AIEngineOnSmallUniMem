// ds_decode (S36) -- greedy decode with the DS engine (M2 bring-up driver).
//   ds_decode --dir DIR --shaders DIR [--pool-mib N] [--no-engram] [--engram-file F] --ids 1,2,3 [--gen N] [--eos ID]
// Feeds the prompt ids one by one (decode path), then generates N tokens greedily. Prints generated ids on stdout
// (one line, comma-separated) and timings on stderr.
#include "ps5lm/ds_engine.hpp"

#include <chrono>
#include <fstream>
#include <cstdio>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    ps5lm::ds::Options o;
    std::vector<int64_t> ids;
    int gen = 32;
    int64_t eos = 1;
    std::string dump, ids_file;
    bool wide = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() { return std::string(argv[++i]); };
        if (a == "--dir") o.dir = nx();
        else if (a == "--shaders") o.shaders = nx();
        else if (a == "--pool-mib") o.pool_mib = std::stoull(nx());
        else if (a == "--no-engram") o.engram = false;
        else if (a == "--prefetch") o.prefetch = uint32_t(std::stoul(nx()));
        else if (a == "--engram-file") o.engram_file = nx();
        else if (a == "--gen") gen = std::stoi(nx());
        else if (a == "--eos") eos = std::stoll(nx());
        else if (a == "--dump") dump = nx();
        else if (a == "--ids-file") ids_file = nx();
        else if (a == "--lfu") o.lfu_half_life = std::stod(nx());
        else if (a == "--cyc") o.cyc_beta = std::stod(nx());
        else if (a == "--tier") o.tier_dev = nx();
        else if (a == "--tier-mib") o.tier_mib = std::stoull(nx());
        else if (a == "--tier-min") o.tier_min = std::stod(nx());
        else if (a == "--drop-w") o.drop_w = std::stof(nx());
        else if (a == "--prof") o.prof = true;
        else if (a == "--trace") o.trace = nx();
        else if (a == "--act-dump") o.act_dump = nx();
        else if (a == "--no-onecb") o.onecb = false;
        else if (a == "--no-attn-hg") o.attn_hg = false;
        else if (a == "--no-pf-pipe") o.pf_pipe = false;
        else if (a == "--pf-wave") o.pf_wave = uint32_t(std::stoul(nx()));
        else if (a == "--split") o.read_split = uint32_t(std::stoul(nx()));
        else if (a == "--sqpoll") o.sqpoll_cpu = std::stoi(nx());
        else if (a == "--wide") { o.prefill_chunk = uint32_t(std::stoul(nx())); wide = true; }
        else if (a == "--max-ctx") o.max_ctx = uint32_t(std::stoul(nx()));
        else if (a == "--res-bias") o.res_bias = std::stof(nx());
        else if (a == "--ids") {
            std::string s = nx();
            size_t p = 0;
            while (p < s.size()) { size_t q = s.find(',', p); if (q == std::string::npos) q = s.size(); ids.push_back(std::stoll(s.substr(p, q - p))); p = q + 1; }
        }
    }
    if (!ids_file.empty()) {
        // teacher-forced scoring: every line is one sequence from position 0; fp16 logits of every position to --dump
        ps5lm::ds::Engine eng(o);
        FILE* df = std::fopen(dump.c_str(), "wb");
        std::ifstream f(ids_file);
        std::string line;
        std::vector<float> lg;
        std::vector<_Float16> hb;
        size_t nseq = 0, ntok = 0;
        const auto t0 = std::chrono::steady_clock::now();
        while (std::getline(f, line)) {
            std::vector<int64_t> v;
            size_t p = 0;
            while (p < line.size()) { size_t q = line.find(',', p); if (q == std::string::npos) q = line.size(); if (q > p) v.push_back(std::stoll(line.substr(p, q - p))); p = q + 1; }
            if (wide) {   // wide prefill over the whole sequence (chunks of --wide tokens), logits of every position
                for (size_t c0 = 0; c0 < v.size(); c0 += o.prefill_chunk) {
                    const uint32_t n = uint32_t(std::min<size_t>(o.prefill_chunk, v.size() - c0));
                    eng.prefill(v.data() + c0, n, uint32_t(c0), &lg);
                    hb.resize(lg.size());
                    for (size_t k = 0; k < lg.size(); ++k) hb[k] = static_cast<_Float16>(lg[k]);
                    std::fwrite(hb.data(), 2, hb.size(), df);
                }
            } else
            for (size_t i = 0; i < v.size(); ++i) {
                eng.step(v[i], uint32_t(i), &lg);
                hb.resize(lg.size());
                for (size_t k = 0; k < lg.size(); ++k) hb[k] = static_cast<_Float16>(lg[k]);
                std::fwrite(hb.data(), 2, hb.size(), df);
            }
            ++nseq; ntok += v.size();
            std::fprintf(stderr, "[ds] seq %zu: %zu tokens (%.0f s)\n", nseq, v.size(),
                         std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        std::fclose(df);
        if (o.prof) eng.prof_report(ntok);
        if (wide) std::fprintf(stderr, "[ds] wide phases: attn+norm %.1f s, moe %.1f s, shared %.1f s, head %.1f s, engram rows %.1f s\n",
                               eng.t_phase[0], eng.t_phase[1], eng.t_phase[2], eng.t_phase[3], eng.t_phase[4]);
        const double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[ds] host: recording %.2f s, submits %llu\n", eng.t_rec, (unsigned long long)eng.n_submit);
        std::fprintf(stderr, "[ds] scored %zu sequences, %zu positions in %.1f s = %.3f tok/s; hits %llu misses %llu (hit %.3f); io wait %.1f s, gpu %.1f s, other %.1f s; prefetch issued %llu; dropped %llu swapped %llu\n",
                     nseq, ntok, el, ntok / el, (unsigned long long)eng.hits, (unsigned long long)eng.misses,
                     double(eng.hits) / double(eng.hits + eng.misses), eng.t_io, eng.t_gpu, el - eng.t_io - eng.t_gpu,
                     (unsigned long long)eng.pf_issued, (unsigned long long)eng.dropped, (unsigned long long)eng.swapped);
        return 0;
    }
    if (ids.empty()) { std::fprintf(stderr, "no --ids\n"); return 1; }
    ps5lm::ds::Engine eng(o);
    using C = std::chrono::steady_clock;
    auto t0 = C::now();
    uint32_t pos = 0, nxt = 0;
    FILE* df = dump.empty() ? nullptr : std::fopen(dump.c_str(), "wb");
    std::vector<float> lg;
    std::vector<_Float16> hb;
    auto to_half = [&]() { hb.resize(lg.size()); for (size_t k = 0; k < lg.size(); ++k) hb[k] = static_cast<_Float16>(lg[k]); };
    if (wide && !df) {
        for (size_t c0 = 0; c0 < ids.size(); c0 += o.prefill_chunk) {
            const uint32_t n = uint32_t(std::min<size_t>(o.prefill_chunk, ids.size() - c0));
            nxt = eng.prefill(ids.data() + c0, n, pos);
            pos += n;
        }
    } else
    for (size_t i = 0; i < ids.size(); ++i) {
        nxt = eng.step(ids[i], pos++, df ? &lg : nullptr);
        if (df) { to_half(); std::fwrite(hb.data(), 2, hb.size(), df); }
        std::fprintf(stderr, "\r[ds] prompt %zu/%zu", i + 1, ids.size());
    }
    std::fprintf(stderr, "\n");
    if (df) std::fclose(df);
    auto t1 = C::now();
    const double io0 = eng.t_io, g0 = eng.t_gpu; const uint64_t s0 = eng.n_submit, m0 = eng.misses, h0 = eng.hits;
    std::string out;
    int n = 0;
    for (; n < gen; ++n) {
        out += (n ? "," : "") + std::to_string(nxt);
        if (int64_t(nxt) == eos) { ++n; break; }
        nxt = eng.step(nxt, pos++);
    }
    auto t2 = C::now();
    std::fprintf(stderr, "[ds] gen phase: io wait %.2f s, gpu submits %.2f s (%llu submits), other %.2f s; misses %llu hits %llu\n",
                 eng.t_io - io0, eng.t_gpu - g0, (unsigned long long)(eng.n_submit - s0),
                 std::chrono::duration<double>(t2 - t1).count() - (eng.t_io - io0) - (eng.t_gpu - g0),
                 (unsigned long long)(eng.misses - m0), (unsigned long long)(eng.hits - h0));
    const double pf = std::chrono::duration<double>(t1 - t0).count(), dc = std::chrono::duration<double>(t2 - t1).count();
    std::printf("%s\n", out.c_str());
    std::fprintf(stderr, "[ds] prompt %zu tok %.1f s (%.2f tok/s); gen %d tok %.1f s (%.2f tok/s); expert hits %llu misses %llu, io wait %.1f s; prefetch issued %llu, routed-to %llu\n",
                 ids.size(), pf, ids.size() / pf, n, dc, n / dc, (unsigned long long)eng.hits, (unsigned long long)eng.misses, eng.t_io, (unsigned long long)eng.pf_issued, (unsigned long long)eng.pf_used);
    return 0;
}
