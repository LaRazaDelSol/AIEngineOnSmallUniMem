#pragma once
// vision_gpu.hpp -- On-demand Vulkan GPU ViT encoder for Qwen4-35B-A3B (27 layers, EXL3 K6).
// Streams one ViT block (~11.6 MiB) at a time from NVMe into the idle prefill arena (zero extra resident RAM).
#include "ps5lm/qwen4_embed.hpp"
#include "ps5lm/vk.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace ps5lm::qwen4 {

struct PcVit {
    uint64_t a_ptr, b_ptr, c_ptr, d_ptr, e_ptr, f_ptr;
    uint32_t n_tok, dim, aux0, mode;
};

class VisionGpuEncoder {
public:
    static constexpr uint32_t DEPTH = 27;
    static constexpr uint32_t HID = 1152;
    static constexpr uint32_t HEADS = 16;
    static constexpr uint32_t HEAD_DIM = 72;
    static constexpr uint32_t INTER_VALID = 4304;
    static constexpr uint32_t INTER_PAD = 4352;
    static constexpr uint32_t MERGE_DIM = 4608;
    static constexpr uint32_t OUT_DIM = 2048;
    static constexpr uint32_t POS_GRID = 48; // 48*48 = 2304

    struct Span { uint64_t off = 0, len = 0; };
    struct LinSpan { Span trellis, suh, svh, bias; uint32_t in_dim = 0, out_dim = 0; };
    struct BlockSpans {
        Span n1_w, n1_b, n2_w, n2_b;
        LinSpan q, k, v, proj, fc1, fc2;
    };

    bool ready = false;
    std::string path;
    int fd = -1;
    uint64_t data_base = 0;

    Span patch_w, patch_b;
    std::vector<float> pos_embed_f32; // [2304, 1152] decoded from BF16 once (~10.6 MiB CPU RAM)
    std::array<BlockSpans, DEPTH> blocks{};
    Span m_norm_w, m_norm_b;
    LinSpan m_fc1, m_fc2;

    ~VisionGpuEncoder() {
        if (fd >= 0) ::close(fd);
    }

    bool open(const std::string& st_path) {
        path = st_path;
        fd = ::open(st_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        uint64_t base = 0;
        std::string hdr = EmbedNgramLoader::read_st_header(fd, base);
        data_base = base;

        auto map = parse_spans(hdr);
        auto req = [&](const std::string& k) -> Span {
            auto it = map.find(k);
            if (it == map.end()) throw std::runtime_error("vision: missing tensor " + k);
            return it->second;
        };
        auto req_lin = [&](const std::string& pfx, uint32_t in_d, uint32_t out_d) -> LinSpan {
            return LinSpan{
                req(pfx + ".trellis"),
                req(pfx + ".suh"),
                req(pfx + ".svh"),
                req(pfx + ".bias"),
                in_d, out_d
            };
        };

        patch_w = req("model.visual.patch_embed.proj.weight");
        patch_b = req("model.visual.patch_embed.proj.bias");

        Span pe = req("model.visual.pos_embed.weight");
        std::vector<uint16_t> pe_bf16(pe.len / 2);
        pread_all(pe.off, pe_bf16.data(), pe.len);
        pos_embed_f32.resize(pe_bf16.size());
        for (size_t i = 0; i < pe_bf16.size(); ++i) {
            uint32_t u = uint32_t(pe_bf16[i]) << 16u;
            std::memcpy(&pos_embed_f32[i], &u, 4);
        }

        for (uint32_t l = 0; l < DEPTH; ++l) {
            std::string p = "model.visual.blocks." + std::to_string(l) + ".";
            auto& B = blocks[l];
            B.n1_w = req(p + "norm1.weight");
            B.n1_b = req(p + "norm1.bias");
            B.n2_w = req(p + "norm2.weight");
            B.n2_b = req(p + "norm2.bias");
            B.q    = req_lin(p + "attn.q_proj", HID, HID);
            B.k    = req_lin(p + "attn.k_proj", HID, HID);
            B.v    = req_lin(p + "attn.v_proj", HID, HID);
            B.proj = req_lin(p + "attn.proj",   HID, HID);
            B.fc1  = req_lin(p + "mlp.linear_fc1", HID, INTER_PAD);
            B.fc2  = req_lin(p + "mlp.linear_fc2", INTER_PAD, HID);
        }

        m_norm_w = req("model.visual.merger.norm.weight");
        m_norm_b = req("model.visual.merger.norm.bias");
        m_fc1    = req_lin("model.visual.merger.linear_fc1", MERGE_DIM, MERGE_DIM);
        m_fc2    = req_lin("model.visual.merger.linear_fc2", MERGE_DIM, OUT_DIM);

        ready = true;
        std::fprintf(stderr, "[qwen4] vision encoder indexed: %s (27 layers, on-demand GPU streaming)\n", st_path.c_str());
        return true;
    }

    // Encode patches [grid_t * grid_h * grid_w, 1536] (in 2x2 spatial-merge order)
    // into merged LLM embeddings [grid_t * (grid_h/2) * (grid_w/2), 2048] float32.
    void encode(const float* patches, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                std::vector<float>& out_embeds,
                vk::Ctx& ctx, vk::Buffer& reuse_buf, VkCommandBuffer cb, VkFence fence,
                const vk::Pipeline& pVit, const vk::Pipeline& pLinIn, const vk::Pipeline& pLinOut,
                const vk::Pipeline& pXl16K6, const vk::Pipeline& pXlK6, const vk::Pipeline& pXlW8K6) {
        if (!ready) throw std::runtime_error("vision encoder not initialized");
        if (grid_t == 0 || (grid_h & 1u) || (grid_w & 1u)) {
            throw std::runtime_error("vision: invalid grid_thw");
        }
        const uint32_t frame_n = grid_h * grid_w;
        const uint32_t frame_m = frame_n / 4u;
        out_embeds.resize(size_t(grid_t) * frame_m * OUT_DIM);

        // Compute per-frame interpolated pos_embed [frame_n, 1152] and 2D axial RoPE cos_sin [frame_n, 72]
        std::vector<float> frame_pos(size_t(frame_n) * HID);
        std::vector<float> frame_cs(size_t(frame_n) * HEAD_DIM);
        build_frame_pos_and_rope(grid_h, grid_w, frame_pos.data(), frame_cs.data());

        // Choose t_batch so everything fits in reuse_buf (typically ~159 MiB) when possible
        constexpr uint64_t kWeightBytes = 26ull << 20; // max(merger ~23.1 MiB, block ~11.6 MiB)
        constexpr uint32_t kLinChunk = 256u;
        constexpr uint64_t kLinScratch = 2ull * kLinChunk * MERGE_DIM * 4ull + 131072ull; // ~9.6 MiB
        auto bytes_for_n = [&](uint32_t N) -> uint64_t {
            uint64_t M = N / 4u;
            uint64_t h_b   = uint64_t(N) * HID * 4ull;
            uint64_t xn_b  = uint64_t(N) * HID * 4ull;
            uint64_t wa_b  = std::max<uint64_t>(uint64_t(N) * INTER_PAD * 4ull, M * MERGE_DIM * 4ull);
            uint64_t po_b  = std::max<uint64_t>(uint64_t(N) * HID * 4ull, M * OUT_DIM * 4ull);
            uint64_t cs_b  = uint64_t(N) * HEAD_DIM * 4ull;
            return kWeightBytes + kLinScratch + h_b + xn_b + wa_b + po_b + cs_b + (1ull << 20);
        };

        uint32_t t_batch = 1;
        while (t_batch < grid_t && bytes_for_n((t_batch + 1u) * frame_n) <= reuse_buf.size) {
            ++t_batch;
        }
        const uint64_t need = bytes_for_n(t_batch * frame_n);
        vk::Buffer tmp_buf;
        vk::Buffer* arena = &reuse_buf;
        if (need > reuse_buf.size) {
            tmp_buf = ctx.create(need, true, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            arena = &tmp_buf;
        }

        struct XlEnt { uint64_t slot; uint32_t n; uint32_t p0; };
        struct PcLinIO { uint64_t a, b, c; uint32_t rnd, ns, s0, s1; };
        struct PcXl { uint64_t ents, xin, out_addr, plist; uint32_t kt, nt, tr0, tr1, xsm, osm, xs, os; };

        for (uint32_t t0 = 0; t0 < grid_t; t0 += t_batch) {
            const uint32_t tb = std::min<uint32_t>(t_batch, grid_t - t0);
            const uint32_t N = tb * frame_n;
            const uint32_t M = tb * frame_m;

            // Partition arena
            uint64_t cur = 0;
            auto aalloc = [&](uint64_t sz) -> uint64_t {
                cur = (cur + 255ull) & ~255ull;
                uint64_t r = cur;
                cur += sz;
                return r;
            };
            const uint64_t off_w   = aalloc(kWeightBytes);
            const uint64_t off_h   = aalloc(uint64_t(N) * HID * 4ull);
            const uint64_t off_xn  = aalloc(uint64_t(N) * HID * 4ull);
            const uint64_t off_wa  = aalloc(std::max<uint64_t>(uint64_t(N) * INTER_PAD * 4ull, uint64_t(M) * MERGE_DIM * 4ull));
            const uint64_t off_po  = aalloc(std::max<uint64_t>(uint64_t(N) * HID * 4ull, uint64_t(M) * OUT_DIM * 4ull));
            const uint64_t off_cs  = aalloc(uint64_t(N) * HEAD_DIM * 4ull);
            const uint64_t off_xt  = aalloc(uint64_t(kLinChunk) * MERGE_DIM * 4ull);
            const uint64_t off_yt  = aalloc(uint64_t(kLinChunk) * MERGE_DIM * 4ull);
            const uint64_t off_pl  = aalloc(uint64_t(kLinChunk) * 4ull);
            const uint64_t off_ent = aalloc(65536ull);

            auto* base_m = static_cast<uint8_t*>(arena->map);
            const uint64_t A0 = arena->addr;

            // Init identity plist [0..kLinChunk-1]
            { auto* pl = reinterpret_cast<uint32_t*>(base_m + off_pl); for (uint32_t i = 0; i < kLinChunk; ++i) pl[i] = i; }

            // Copy patches, pos_embed, cos_sin
            std::memcpy(base_m + off_wa, patches + size_t(t0) * frame_n * 1536ull, size_t(N) * 1536ull * 4ull);
            for (uint32_t f = 0; f < tb; ++f) {
                std::memcpy(base_m + off_po + size_t(f) * frame_n * HID * 4ull, frame_pos.data(), size_t(frame_n) * HID * 4ull);
                std::memcpy(base_m + off_cs + size_t(f) * frame_n * HEAD_DIM * 4ull, frame_cs.data(), size_t(frame_n) * HEAD_DIM * 4ull);
            }

            // Stage weight helper: streams spans into [off_w + slot_off ..)
            constexpr uint64_t kSlotStride = 13ull << 20; // 2 slots fit in 26 MiB kWeightBytes
            uint64_t w_base = off_w, w_cur = 0;
            auto reset_w = [&](uint32_t slot = 0) { w_base = off_w + uint64_t(slot) * kSlotStride; w_cur = 0; };
            auto stage_span = [&](const Span& sp) -> uint64_t {
                w_cur = (w_cur + 255ull) & ~255ull;
                uint64_t off = w_base + w_cur;
                pread_all(sp.off, base_m + off, sp.len);
                w_cur += sp.len;
                return A0 + off;
            };
            struct GpuLin { uint64_t trellis, suh, svh, bias; uint32_t in_dim, out_dim; };
            auto stage_lin = [&](const LinSpan& ls) -> GpuLin {
                return GpuLin{stage_span(ls.trellis), stage_span(ls.suh), stage_span(ls.svh), stage_span(ls.bias), ls.in_dim, ls.out_dim};
            };

            uint32_t ent_cur = 0;
            auto emit_exl3_chunked = [&](VkCommandBuffer c, const GpuLin& L, uint32_t n_rows, uint64_t x_addr, uint64_t y_addr) {
                for (uint32_t r0 = 0; r0 < n_rows; r0 += kLinChunk) {
                    uint32_t nb = std::min<uint32_t>(kLinChunk, n_rows - r0);
                    uint64_t xr = x_addr + uint64_t(r0) * L.in_dim * 4ull;
                    uint64_t yr = y_addr + uint64_t(r0) * L.out_dim * 4ull;
                    PcLinIO pi{xr, L.suh, A0 + off_xt, 0, 1, L.in_dim, L.in_dim};
                    vk::Ctx::dispatch(c, pLinIn, &pi, L.in_dim / 128u, nb, 1);
                    vk::Ctx::barrier(c);

                    uint32_t pt = (nb <= 16u) ? 16u : ((nb <= 64u) ? 64u : 128u);
                    uint32_t ne = (nb + pt - 1u) / pt;
                    auto* dst = reinterpret_cast<XlEnt*>(base_m + off_ent) + ent_cur;
                    for (uint32_t e = 0; e < ne; ++e) dst[e] = XlEnt{L.trellis, std::min<uint32_t>(pt, nb - e * pt), e * pt};
                    uint64_t ent_addr = A0 + off_ent + uint64_t(ent_cur) * sizeof(XlEnt);
                    ent_cur += ne;
                    PcXl px{ent_addr, A0 + off_xt, A0 + off_yt, A0 + off_pl, L.in_dim / 16u, L.out_dim / 16u, 0, 0, 0, 0, L.in_dim * 4u, L.out_dim * 4u};
                    const auto& pipe = (pt == 16u) ? pXl16K6 : ((pt == 64u) ? pXlK6 : pXlW8K6);
                    vk::Ctx::dispatch(c, pipe, &px, L.out_dim / 128u, 1u, ne);
                    vk::Ctx::barrier(c);

                    PcLinIO po{A0 + off_yt, L.svh, yr, 0, 1, L.out_dim, L.out_dim};
                    vk::Ctx::dispatch(c, pLinOut, &po, L.out_dim / 128u, nb, 1);
                    vk::Ctx::barrier(c);
                }
            };
            // Batched 3-way projection for same-shape Q/K/V (HID=1152; 3x fits in MERGE_DIM=4608 xt/yt)
            auto emit_exl3_chunked_batch3 = [&](VkCommandBuffer c, const GpuLin* Ls[3], uint32_t n_rows, uint64_t x_addr, const uint64_t ys[3]) {
                const uint32_t id = Ls[0]->in_dim, od = Ls[0]->out_dim;
                const uint64_t x_step = uint64_t(kLinChunk) * id * 4ull;
                const uint64_t y_step = uint64_t(kLinChunk) * od * 4ull;
                for (uint32_t r0 = 0; r0 < n_rows; r0 += kLinChunk) {
                    uint32_t nb = std::min<uint32_t>(kLinChunk, n_rows - r0);
                    uint64_t xr = x_addr + uint64_t(r0) * id * 4ull;
                    for (int i = 0; i < 3; ++i) {
                        PcLinIO pi{xr, Ls[i]->suh, A0 + off_xt + uint64_t(i) * x_step, 0, 1, id, id};
                        vk::Ctx::dispatch(c, pLinIn, &pi, id / 128u, nb, 1);
                    }
                    vk::Ctx::barrier(c);
                    uint32_t pt = (nb <= 16u) ? 16u : ((nb <= 64u) ? 64u : 128u);
                    uint32_t ne = (nb + pt - 1u) / pt;
                    const auto& pipe = (pt == 16u) ? pXl16K6 : ((pt == 64u) ? pXlK6 : pXlW8K6);
                    for (int i = 0; i < 3; ++i) {
                        auto* dst = reinterpret_cast<XlEnt*>(base_m + off_ent) + ent_cur;
                        for (uint32_t e = 0; e < ne; ++e) dst[e] = XlEnt{Ls[i]->trellis, std::min<uint32_t>(pt, nb - e * pt), e * pt};
                        uint64_t ent_addr = A0 + off_ent + uint64_t(ent_cur) * sizeof(XlEnt);
                        ent_cur += ne;
                        PcXl px{ent_addr, A0 + off_xt + uint64_t(i) * x_step, A0 + off_yt + uint64_t(i) * y_step, A0 + off_pl, id / 16u, od / 16u, 0, 0, 0, 0, id * 4u, od * 4u};
                        vk::Ctx::dispatch(c, pipe, &px, od / 128u, 1u, ne);
                    }
                    vk::Ctx::barrier(c);
                    for (int i = 0; i < 3; ++i) {
                        uint64_t yr = ys[i] + uint64_t(r0) * od * 4ull;
                        PcLinIO po{A0 + off_yt + uint64_t(i) * y_step, Ls[i]->svh, yr, 0, 1, od, od};
                        vk::Ctx::dispatch(c, pLinOut, &po, od / 128u, nb, 1);
                    }
                    vk::Ctx::barrier(c);
                }
            };

            // 1. Patch embed + pos_embed -> h
            reset_w();
            uint64_t pw = stage_span(patch_w);
            uint64_t pb = stage_span(patch_b);
            vkResetCommandBuffer(cb, 0);
            vk::Ctx::begin(cb, true);
            { PcVit pc{A0 + off_wa, pw, A0 + off_po, A0 + off_h, 0, pb, N, HID, 0, 0u};
              vk::Ctx::dispatch(cb, pVit, &pc, (HID + 255u) / 256u, N, 1); }
            vk::Ctx::end(cb);
            ctx.submit(cb, fence);
            ctx.wait_spin(fence);

            // 2. 27 ViT blocks (double-buffered: overlap NVMe pread of l+1 with GPU exec of l)
            const uint64_t off_q = off_wa;
            const uint64_t off_k = off_wa + uint64_t(N) * HID * 4ull;
            const uint64_t off_v = off_wa + 2ull * uint64_t(N) * HID * 4ull;
            struct StagedBlk { uint64_t n1w, n1b, n2w, n2b; GpuLin gq, gk, gv, gproj, gfc1, gfc2; };
            auto stage_blk = [&](uint32_t l, uint32_t slot) -> StagedBlk {
                reset_w(slot);
                const auto& B = blocks[l];
                return StagedBlk{stage_span(B.n1_w), stage_span(B.n1_b), stage_span(B.n2_w), stage_span(B.n2_b),
                                 stage_lin(B.q), stage_lin(B.k), stage_lin(B.v), stage_lin(B.proj), stage_lin(B.fc1), stage_lin(B.fc2)};
            };
            VkCommandBuffer cb2 = ctx.cmd();
            VkFence fence2 = ctx.fence();
            VkCommandBuffer cbs[2] = {cb, cb2};
            VkFence fences[2] = {fence, fence2};
            StagedBlk sb[2];
            sb[0] = stage_blk(0, 0);
            for (uint32_t l = 0; l < DEPTH; ++l) {
                const uint32_t slot = l & 1u;
                ent_cur = slot * 2048u;
                const auto& S = sb[slot];
                VkCommandBuffer c = cbs[slot];
                vkResetCommandBuffer(c, 0);
                vk::Ctx::begin(c, true);

                // norm1(h) -> xn
                { PcVit pc{A0 + off_h, S.n1w, S.n1b, A0 + off_xn, 0, 0, N, HID, 0, 1u};
                  vk::Ctx::dispatch(c, pVit, &pc, N, 1, 1); }
                vk::Ctx::barrier(c);

                // Batched Q, K, V projections (3x CU occupancy, 1/3 barriers)
                const GpuLin* qkv_l[3] = {&S.gq, &S.gk, &S.gv};
                const uint64_t qkv_y[3] = {A0 + off_q, A0 + off_k, A0 + off_v};
                emit_exl3_chunked_batch3(c, qkv_l, N, A0 + off_xn, qkv_y);

                // Q/K bias + 2D axial RoPE; V bias
                { PcVit pc{A0 + off_q, A0 + off_k, 0, S.gq.bias, S.gk.bias, A0 + off_cs, N, HID, 0, 2u};
                  vk::Ctx::dispatch(c, pVit, &pc, HEADS, N, 1); }
                { PcVit pc{A0 + off_v, S.gv.bias, 0, 0, 0, 0, N, HID, 0, 7u};
                  vk::Ctx::dispatch(c, pVit, &pc, (HID + 255u) / 256u, N, 1); }
                vk::Ctx::barrier(c);

                // Non-causal full attention per frame -> po
                { PcVit pc{A0 + off_q, A0 + off_k, A0 + off_v, A0 + off_po, 0, 0, N, HID, frame_n, 3u};
                  vk::Ctx::dispatch(c, pVit, &pc, HEADS, N, 1); }
                vk::Ctx::barrier(c);

                // proj(po) -> xn, then h += xn + proj.bias
                emit_exl3_chunked(c, S.gproj, N, A0 + off_po, A0 + off_xn);
                { PcVit pc{A0 + off_h, A0 + off_xn, S.gproj.bias, 0, 0, 0, N, HID, 0, 4u};
                  vk::Ctx::dispatch(c, pVit, &pc, (HID + 255u) / 256u, N, 1); }
                vk::Ctx::barrier(c);

                // norm2(h) -> xn
                { PcVit pc{A0 + off_h, S.n2w, S.n2b, A0 + off_xn, 0, 0, N, HID, 0, 1u};
                  vk::Ctx::dispatch(c, pVit, &pc, N, 1, 1); }
                vk::Ctx::barrier(c);

                // fc1(xn) -> wa [N, 4352], bias + gelu_tanh + zero-pad [4304..4352), fc2(wa) -> xn, h += xn + fc2.bias
                emit_exl3_chunked(c, S.gfc1, N, A0 + off_xn, A0 + off_wa);
                { PcVit pc{A0 + off_wa, S.gfc1.bias, 0, 0, 0, 0, N, INTER_PAD, INTER_VALID, 5u};
                  vk::Ctx::dispatch(c, pVit, &pc, (INTER_PAD + 255u) / 256u, N, 1); }
                vk::Ctx::barrier(c);
                emit_exl3_chunked(c, S.gfc2, N, A0 + off_wa, A0 + off_xn);
                { PcVit pc{A0 + off_h, A0 + off_xn, S.gfc2.bias, 0, 0, 0, N, HID, 0, 4u};
                  vk::Ctx::dispatch(c, pVit, &pc, (HID + 255u) / 256u, N, 1); }

                vk::Ctx::end(c);
                ctx.submit(c, fences[slot]);
                if (l + 1u < DEPTH) sb[(l + 1u) & 1u] = stage_blk(l + 1u, (l + 1u) & 1u);
                ctx.wait_spin(fences[slot]);
            }
            vkFreeCommandBuffers(ctx.dev, ctx.pool, 1, &cb2);
            vkDestroyFence(ctx.dev, fence2, nullptr);

            // 3. Patch merger: norm(h) [N, 1152] -> view [M, 4608] -> fc1 + gelu_exact -> fc2 + bias -> po [M, 2048]
            reset_w();
            ent_cur = 0;
            uint64_t mnw = stage_span(m_norm_w), mnb = stage_span(m_norm_b);
            GpuLin gm1 = stage_lin(m_fc1), gm2 = stage_lin(m_fc2);

            vkResetCommandBuffer(cb, 0);
            vk::Ctx::begin(cb, true);
            { PcVit pc{A0 + off_h, mnw, mnb, A0 + off_xn, 0, 0, N, HID, 0, 1u};
              vk::Ctx::dispatch(cb, pVit, &pc, N, 1, 1); }
            vk::Ctx::barrier(cb);
            emit_exl3_chunked(cb, gm1, M, A0 + off_xn, A0 + off_wa);
            { PcVit pc{A0 + off_wa, gm1.bias, 0, 0, 0, 0, M, MERGE_DIM, 0, 6u};
              vk::Ctx::dispatch(cb, pVit, &pc, (MERGE_DIM + 255u) / 256u, M, 1); }
            vk::Ctx::barrier(cb);
            emit_exl3_chunked(cb, gm2, M, A0 + off_wa, A0 + off_po);
            { PcVit pc{A0 + off_po, gm2.bias, 0, 0, 0, 0, M, OUT_DIM, 0, 7u};
              vk::Ctx::dispatch(cb, pVit, &pc, (OUT_DIM + 255u) / 256u, M, 1); }
            vk::Ctx::end(cb);
            ctx.submit(cb, fence);
            ctx.wait_spin(fence);

            // Burst-copy merged embeddings out of WC GDDR6
            std::memcpy(out_embeds.data() + size_t(t0) * frame_m * OUT_DIM, base_m + off_po, size_t(M) * OUT_DIM * 4ull);
        }

        ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        if (tmp_buf.buf) ctx.destroy(tmp_buf);
    }

private:
    void pread_all(uint64_t rel_off, void* dst, uint64_t len) const {
        uint64_t done = 0;
        auto* p = static_cast<uint8_t*>(dst);
        while (done < len) {
            ssize_t r = ::pread(fd, p + done, size_t(len - done), off_t(data_base + rel_off + done));
            if (r <= 0) throw std::runtime_error("vision: pread failed");
            done += uint64_t(r);
        }
    }

    static std::unordered_map<std::string, Span> parse_spans(const std::string& hdr) {
        std::unordered_map<std::string, Span> out;
        size_t i = 0;
        while (true) {
            size_t kq = hdr.find('"', i);
            if (kq == std::string::npos) break;
            size_t ke = hdr.find('"', kq + 1);
            if (ke == std::string::npos) break;
            std::string key = hdr.substr(kq + 1, ke - kq - 1);
            size_t ob = hdr.find('{', ke);
            if (ob == std::string::npos) break;
            size_t oe = hdr.find('}', ob);
            if (oe == std::string::npos) break;
            if (key != "__metadata__") {
                std::string body = hdr.substr(ob, oe - ob + 1);
                size_t dp = body.find("data_offsets");
                if (dp != std::string::npos) {
                    size_t lb = body.find('[', dp);
                    size_t cm = body.find(',', lb);
                    uint64_t a = std::stoull(body.substr(lb + 1));
                    uint64_t b = std::stoull(body.substr(cm + 1));
                    out[key] = Span{a, b - a};
                }
            }
            i = oe + 1;
        }
        return out;
    }

    void build_frame_pos_and_rope(uint32_t grid_h, uint32_t grid_w, float* pos_out, float* cs_out) const {
        const uint32_t bw_cnt = grid_w / 2u;
        const uint32_t frame_n = grid_h * grid_w;
        float inv_freq[18];
        for (uint32_t j = 0; j < 18u; ++j) {
            inv_freq[j] = 1.0f / std::pow(10000.0f, float(2u * j) / 36.0f);
        }
        for (uint32_t idx = 0; idx < frame_n; ++idx) {
            uint32_t bm = idx >> 2u;
            uint32_t sub = idx & 3u;
            uint32_t bh = bm / bw_cnt;
            uint32_t bw = bm % bw_cnt;
            uint32_t h = (bh << 1u) + (sub >> 1u);
            uint32_t w = (bw << 1u) + (sub & 1u);

            // Bilinear align_corners=True interpolation on 48x48 pos_embed
            float hf = (grid_h > 1u) ? (float(h) * float(POS_GRID - 1u) / float(grid_h - 1u)) : 0.0f;
            float wf = (grid_w > 1u) ? (float(w) * float(POS_GRID - 1u) / float(grid_w - 1u)) : 0.0f;
            uint32_t h0 = uint32_t(std::floor(hf)), h1 = std::min<uint32_t>(h0 + 1u, POS_GRID - 1u);
            uint32_t w0 = uint32_t(std::floor(wf)), w1 = std::min<uint32_t>(w0 + 1u, POS_GRID - 1u);
            float dh = hf - float(h0), dw = wf - float(w0);
            float w00 = (1.0f - dh) * (1.0f - dw), w01 = (1.0f - dh) * dw;
            float w10 = dh * (1.0f - dw),          w11 = dh * dw;
            const float* e00 = pos_embed_f32.data() + size_t(h0 * POS_GRID + w0) * HID;
            const float* e01 = pos_embed_f32.data() + size_t(h0 * POS_GRID + w1) * HID;
            const float* e10 = pos_embed_f32.data() + size_t(h1 * POS_GRID + w0) * HID;
            const float* e11 = pos_embed_f32.data() + size_t(h1 * POS_GRID + w1) * HID;
            float* dst = pos_out + size_t(idx) * HID;
            for (uint32_t d = 0; d < HID; ++d) {
                dst[d] = w00 * e00[d] + w01 * e01[d] + w10 * e10[d] + w11 * e11[d];
            }

            // 2D axial RoPE cos/sin [36 cos | 36 sin]
            float* cs = cs_out + size_t(idx) * HEAD_DIM;
            for (uint32_t j = 0; j < 18u; ++j) {
                float ah = float(h) * inv_freq[j];
                float aw = float(w) * inv_freq[j];
                cs[j]          = std::cos(ah);
                cs[18u + j]    = std::cos(aw);
                cs[36u + j]    = std::sin(ah);
                cs[54u + j]    = std::sin(aw);
            }
        }
    }
};

} // namespace ps5lm::qwen4
