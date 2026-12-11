// exl3_common.glsl (S15b) -- EXL3 "mul1" expert slots streamed byte-for-byte from turboderp's shards.
// Slot = the expert's contiguous safetensors span, 4 KiB aligned by runtime/tools/s15/pack_exl3.py:
//   down.suh f16[640] | down.svh f16[2560] | down.mul1 u32 | down.trellis [40][160][16K u16]
//   gate.suh f16[2560] | gate.svh f16[640] | gate.mul1 | gate.trellis [160][40][16K u16] | up.(same as gate)
// Linear map (exllamav3 exl3.py get_weight_tensor): W = diag(suh) H128 W_inner H128 diag(svh)  (H128 = normalized
// Sylvester, block-diagonal), so y = H128(H128(x * suh) . W_inner) * svh.
// mul1 value = (1024 + bytesum(idx * 0x83DCD12D)) * K_INV + K_BIAS (exllamav3 codebook.cuh, fp16 constants 0x1EEE / 0xC931).
// KH = 2K: 6 (K=3), 5 (K=2.5), 7 (K=3.5) or 12 (K=6, S36 DS trunk); odd KH = exllamav3 dq8_half.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_integer_dot_product : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer U32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer H16 { float16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer V2 { vec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer V4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer U64 { uint64_t v[]; };

#ifdef PK2RL
// pk2rL slots (_work/phase0/requant.py): raw pk2r values are zero-mean by definition and all scale lives in svh
const float K_INV = 1.0;
const float K_BIAS = 0.0;
#else
const float K_INV = 0.0067672729;   // fp16 0x1EEE = 1.732421875 * 2^-8 (exact)
const float K_BIAS = -10.3828125;   // fp16 0xC931
#endif
const float RSQRT128 = 0.08838834764831845;

#ifndef KH
#define KH 6
#endif
const uint TBYTES = 102400u * KH;   // one 2560x640 trellis: 640*2560*K/8 = 102400 * 2K
// byte offsets inside a slot
const uint OFF_D_SUH = 0u, OFF_D_SVH = 1280u, OFF_D_TR = 6404u;
const uint OFF_G_SUH = 6404u + TBYTES, OFF_G_SVH = OFF_G_SUH + 5120u, OFF_G_TR = OFF_G_SUH + 6404u;
const uint OFF_U_SUH = OFF_G_TR + TBYTES, OFF_U_SVH = OFF_U_SUH + 5120u, OFF_U_TR = OFF_U_SUH + 6404u;
const uint TW = 4u * KH;            // uint32 words per 256-weight tile: 256*K/32 = 4 * 2K

// (1024 + s) of one 16-bit window as an fp16 bit pattern, consumed by a mixed-precision FMA (no convert)
#ifdef EXP_NODEC
float dec(uint w) { return uintBitsToFloat(w | 0x3c000000u); }   // window 17 DIAGNOSTIC ONLY: no trellis decode (wrong output)
#else
float dec(uint w) {
#ifdef EXL3_MULLO
    const uint p = w * 0x83DCD12Du;
#else
    // 2026-11-17: w < 2^16, so w * M = w * Ml + ((w * Mh) << 16) with 16-bit halves -> two full-rate v_mul_u32_u24 + one
    // v_lshl_add (3 cycles) instead of the quarter-rate v_mul_lo_u32 (4). The halves are made opaque (z = 0 at run time,
    // unknown to the compiler) so NIR cannot re-fuse the constant split into one 32-bit multiply (S15b R47); `& 0xFFFF`
    // keeps their upper bound provable for ACO's 24-bit multiply selection. Bit-identical.
    const uint z = gl_NumWorkGroups.x >> 31;
    const uint ml = (0xD12Du | z) & 0xFFFFu, mh = (0x83DCu | z) & 0xFFFFu;
    const uint p = w * ml + ((w * mh) << 16);
#endif
    return float(unpackFloat2x16(dotPacked4x8AccSatEXT(p, 0x01010101u, 0x6400u)).x);
}
#endif

// Windows of tile positions 8t..8t+7 for lane t (exllamav3 dq8 / dq8_half): two 32-bit funnel results; positions
// 0..3 come from wlo, 4..7 from whi. Word indices / shifts depend only on the lane (precomputed by tile_geom).
struct Geom { uint ia0, ib0, s0, ia1, ib1, s1; };
Geom tile_geom(uint t) {
    Geom g;
#if KH == 6
    const int b1 = int(t * 8u + 257u) * 3, b0 = b1 - 16, b2 = b1 + 21;   // dq8<3,cb,4>
    g.ia0 = uint(b0 >> 5) % TW; g.ib0 = uint((b2 - 1) >> 5) % TW;
    g.s0 = uint(((b2 - 1) >> 5) + 1) * 32u - uint(b2);
    g.ia1 = g.ia0; g.ib1 = g.ib0; g.s1 = g.s0;                        // one 64-bit window covers all 8
#elif (KH % 2) == 0 && KH != 6
    // S36 integer K = KH/2 in {2, 4, 6} (DS trunk K=6, DSpark experts K=2, main_proj K=4): window of position p ends at
    // stream bit K(p+1) (+256K, the tile size). Lane t's 8 windows lie in the 3 words from (8Kt + K + 256K - 16)>>5
    // (mod TW); in-word phase r = that & 31; window j sits at shift 80 - Kj - r of the 96-bit word triple.
    const uint KI_ = uint(KH) / 2u;
    const uint b_ = t * 8u * KI_ + KI_ + 256u * KI_ - 16u;
    g.ia0 = (b_ >> 5) % TW; g.ib0 = ((b_ >> 5) + 1u) % TW; g.ia1 = ((b_ >> 5) + 2u) % TW; g.ib1 = 0u;
    g.s0 = b_ & 31u; g.s1 = 0u;
#else
    // dq8_half<KA>, KA = (KH - 1) / 2 (K = 2.5 -> KH 5, K = 3.5 -> KH 7): bits per two positions = KH, four windows
    // span GSPAN = 18 + 3 KA bits (exllamav3 exl3_dq.cuh)
    const int GSPAN = 18 + 3 * ((KH - 1) / 2);
    const int e7 = int(t * 4u + 4u) * KH + 128 * KH, e3 = e7 - 2 * KH;
    g.ia1 = uint((e7 - GSPAN) >> 5) % TW; g.ib1 = uint((e7 - 1) >> 5) % TW; g.s1 = uint(((e7 - 1) >> 5) + 1) * 32u - uint(e7);
    g.ia0 = uint((e3 - GSPAN) >> 5) % TW; g.ib0 = uint((e3 - 1) >> 5) % TW; g.s0 = uint(((e3 - 1) >> 5) + 1) * 32u - uint(e3);
#endif
    return g;
}
// S17: the words one lane needs from one tile (loaded ahead of the decode: software pipelining)
struct TWords { uint a0, b0, a1, b1; };
TWords tile_load(uint64_t tile, Geom g) {
    TWords w;
    w.a0 = U32(tile).v[g.ia0]; w.b0 = U32(tile).v[g.ib0];
#if KH == 6
    w.a1 = 0u; w.b1 = 0u;
#elif (KH % 2) == 0 && KH != 6
    w.a1 = U32(tile).v[g.ia1]; w.b1 = 0u;
#else
    w.a1 = U32(tile).v[g.ia1]; w.b1 = U32(tile).v[g.ib1];
#endif
    return w;
}
// same arithmetic as tile_dec, from preloaded words
void tile_dec_w(TWords tw, Geom g, out float d[8]) {
#if KH == 6
    const uint64_t v = (uint64_t(tw.a0) << 32) | uint64_t(tw.b0);
    const uint w7 = uint(v >> g.s0), w3 = uint(v >> (g.s0 + 12u));
    d[0] = dec(bitfieldExtract(w3, 9, 16)); d[1] = dec(bitfieldExtract(w3, 6, 16));
    d[2] = dec(bitfieldExtract(w3, 3, 16)); d[3] = dec(w3 & 0xFFFFu);
    d[4] = dec(bitfieldExtract(w7, 9, 16)); d[5] = dec(bitfieldExtract(w7, 6, 16));
    d[6] = dec(bitfieldExtract(w7, 3, 16)); d[7] = dec(w7 & 0xFFFFu);
#elif (KH % 2) == 0 && KH != 6
    {
        const uint64_t hp_ = (uint64_t(tw.a0) << 32) | uint64_t(tw.b0), lp_ = (uint64_t(tw.b0) << 32) | uint64_t(tw.a1);
        [[unroll]] for (uint j_ = 0u; j_ < 8u; ++j_) {
            const uint s_ = 80u - (uint(KH) / 2u) * j_ - g.s0;
            d[j_] = dec(uint(s_ >= 32u ? (hp_ >> (s_ - 32u)) : (lp_ >> s_)) & 0xFFFFu);
        }
    }
#else
    const uint w7 = uint(((uint64_t(tw.a1) << 32) | uint64_t(tw.b1)) >> g.s1);
    const uint w3 = uint(((uint64_t(tw.a0) << 32) | uint64_t(tw.b0)) >> g.s0);
    const int KA = (KH - 1) / 2, S6 = KA + 1, S5 = 2 * KA + 1, S4 = 3 * KA + 2;
    d[7] = dec(w7 & 0xFFFFu); d[6] = dec(bitfieldExtract(w7, S6, 16));
    d[5] = dec(bitfieldExtract(w7, S5, 16)); d[4] = dec(bitfieldExtract(w7, S4, 16));
    d[3] = dec(w3 & 0xFFFFu); d[2] = dec(bitfieldExtract(w3, S6, 16));
    d[1] = dec(bitfieldExtract(w3, S5, 16)); d[0] = dec(bitfieldExtract(w3, S4, 16));
#endif
}
// S19: the same words and windows with (a) 32-bit byte offsets, so a load is uniform tile base (SGPRs) + lane offset
// (global_load saddr+voffset: the U32(tile).v[index] form cost a 64-bit add pair per load) and (b) funnel shifts as
// 32-bit ops, (b >> s) | ((a << 1) << (31 - s)) == low 32 bits of (a:b) >> s for s in 0..31 (the uint64 shift
// form compiled to movs + 64-bit shifts). Bit-identical words -> bit-identical decode.
struct GeomS { uint oa0, ob0, oa1, ob1, s0, r0, s1, r1; };
#if KH == 4 || KH == 8 || KH == 10
// 2026-11-17 (GLM): integer K = 2, 4, 5 without per-window 64-bit shifts. Window j (16 bits) sits at shift
// S_j = 80 - K j - r of the 96-bit triple a0:b0:a1 (r = lane phase). Windows j >= J1 = 7 - floor(16/K) lie in the 32 bits
// from S_7 (X1), windows j < J1 in the 32 bits from S_{J1-1} (X0); K = 2 needs X1 only. Each X = one funnel of two words
// picked per lane (word q of the triple holds bits 32q..32q+31; q = 2 -> a0). Same windows -> bit-identical decode.
const uint EK_ = uint(KH) / 2u, EFW_ = 16u / EK_, EJ1_ = EFW_ >= 7u ? 0u : 7u - EFW_;
void ek_words(uint ia0, uint B, out uint ohi, out uint olo) {
    const uint q = B >> 5;                       // 0..2; word index of range q = ia0 + 2 - q; q = 2 has no higher word
    olo = ((ia0 + 2u - q) % TW) * 4u;
    ohi = ((ia0 + 2u - min(q + 1u, 2u)) % TW) * 4u;   // any word works for q = 2 (its bits land above the used windows)
}
GeomS tile_geom_s(uint t) {
    const uint b_ = t * 8u * EK_ + EK_ + 256u * EK_ - 16u, ia0 = (b_ >> 5) % TW, r = b_ & 31u;
    GeomS q;
    const uint B1 = 80u - 7u * EK_ - r;
    ek_words(ia0, B1, q.oa1, q.ob1); q.s1 = B1 & 31u; q.r1 = 31u - q.s1;
    if (EJ1_ > 0u) { const uint B0 = 80u - EK_ * (EJ1_ - 1u) - r; ek_words(ia0, B0, q.oa0, q.ob0); q.s0 = B0 & 31u; q.r0 = 31u - q.s0; }
    else { q.oa0 = q.oa1; q.ob0 = q.ob1; q.s0 = q.s1; q.r0 = q.r1; }
#if defined(PK2RL) && KH == 4
    // pk2rL layout: lane t reads words m = t >> 1 (low) and m + 1 (high) of the 16-word tile; funnels at s = 8 (t & 1)
    // and s + 4 put its 4 windows (trellis steps 8m + 2(t & 1) + {0, 1, 4, 5}) on 16-bit boundaries.
    q.ob1 = (t >> 1) * 4u; q.oa1 = (((t >> 1) + 1u) & 15u) * 4u; q.s1 = (t & 1u) * 8u; q.r1 = 31u - q.s1;
#endif
    return q;
}
#else
GeomS tile_geom_s(uint t) {
    const Geom g = tile_geom(t);
    GeomS q;
    q.oa0 = g.ia0 * 4u; q.ob0 = g.ib0 * 4u; q.oa1 = g.ia1 * 4u; q.ob1 = g.ib1 * 4u;
    q.s0 = g.s0; q.r0 = 31u - g.s0; q.s1 = g.s1; q.r1 = 31u - g.s1;
    return q;
}
#endif
TWords tile_load_s(uint64_t tile, GeomS g) {
    TWords w;
#if KH == 4
    w.a1 = U32(tile + uint64_t(g.oa1)).v[0]; w.b1 = U32(tile + uint64_t(g.ob1)).v[0]; w.a0 = 0u; w.b0 = 0u;
    return w;
#elif KH == 8 || KH == 10
    w.a0 = U32(tile + uint64_t(g.oa0)).v[0]; w.b0 = U32(tile + uint64_t(g.ob0)).v[0];
    w.a1 = U32(tile + uint64_t(g.oa1)).v[0]; w.b1 = U32(tile + uint64_t(g.ob1)).v[0];
    return w;
#endif
    w.a0 = U32(tile + uint64_t(g.oa0)).v[0]; w.b0 = U32(tile + uint64_t(g.ob0)).v[0];
#if KH == 6
    w.a1 = 0u; w.b1 = 0u;
#elif (KH % 2) == 0 && KH != 6
    w.a1 = U32(tile + uint64_t(g.oa1)).v[0]; w.b1 = 0u;
#else
    w.a1 = U32(tile + uint64_t(g.oa1)).v[0]; w.b1 = U32(tile + uint64_t(g.ob1)).v[0];
#endif
    return w;
}
#ifdef EXL3_FSH3
uint fsh(uint a, uint b, uint s, uint r) { return (b >> s) | ((a << 1u) << r); }
#else
// 2026-11-18: written in the form nir_opt_algebraic folds to nir_op_shfr (has_shfr32 on RADV), which ACO selects as ONE
// v_alignbit_b32 per funnel instead of lshr + lshl + lshl_or (3 VALU; 8 funnels per main-loop pass). Same bits.
// The shift is made opaque (| z, z = 0 at run time) so NIR keeps one SSA value for both shifts (it strips the & 31 from
// the ushr only, which breaks the match).
uint fsh(uint a, uint b, uint s, uint r) {
    const uint c = s | (gl_NumWorkGroups.x >> 31);
    return c == 0u ? b : ((a << (32u - c)) | (b >> c));
}
#endif
// 2026-11-18: the window at bit offset 0 used to be `x & 0xFFFF`; NIR then drops the mask from the (w * mh) << 16 half
// (only the low 16 bits of w reach the result), so ACO could not prove w < 2^24 and emitted the quarter-rate
// v_mul_lo_u32 + v_mad_u32_u16 + v_lshl_add (1 of 8 weights at K2, 2 of 8 at K4). An opaque zero offset keeps the
// 16-bit bfe (one full-rate op, bound provable) -> the same v_mul_u32_u24_sdwa + v_mad_u32_u24 pair. Same window bits.
int bfe_off(uint o) {
#ifdef EXL3_BFE0_MASK
    return int(o);
#else
    return o == 0u ? int(gl_NumWorkGroups.x >> 31) : int(o);
#endif
}
#if defined(PK2R) || defined(PK2RL)
// 2026-11-18 F2 (an internal hand-off note (not published)): pk2r codebook, K = 2 bits/weight, V = 2 weights per 16-bit window
// (trellis step = 4 bits). Lane t's 4 windows are the K=2 mul1 windows of positions 8t+1, +3, +5, +7 (same words, same
// funnel x1): window i at shift 4 (3 - i) yields weights 2i, 2i+1:
//   x = w * PK_A (v_mul_u32_u24), y = rot(x, 8) (v_alignbit), value pair = halves((x & M) | C) + halves((y & M) | C)
// Raw values are affine-normalized like mul1: v = raw * PK_INV + PK_BIAS (folded into the xmv output, K_INV/K_BIAS).
// The quantizer (_work/phase0/viterbi_cuda.py cb 2) must emit tiles in the exllamav3 position order.
const uint PK_A = 11869479u;
vec2 pk2r_pair(uint w) {
    const uint x = w * PK_A;
    const uint y = (x >> 8) | (x << 24);
    return vec2(unpackFloat2x16((x & 0x8FFF8FFFu) | 0x30003000u) + unpackFloat2x16((y & 0x8FFF8FFFu) | 0x30003000u));
}
#endif
void tile_dec_s(TWords tw, GeomS g, out float d[8]) {
#if defined(PK2RL) && KH == 4
    // pk2rL: windows = 16-bit halves of two funnels (no bfe): xa.lo / xb.lo / xa.hi / xb.hi = steps +0 / +1 / +4 / +5
    const uint xa = fsh(tw.a1, tw.b1, g.s1, g.r1), xb = fsh(tw.a1, tw.b1, g.s1 + 4u, g.r1);
    vec2 p_ = pk2r_pair(xa & 0xFFFFu); d[0] = p_.x; d[1] = p_.y;
    p_ = pk2r_pair(xb & 0xFFFFu); d[2] = p_.x; d[3] = p_.y;
    p_ = pk2r_pair(xa >> 16); d[4] = p_.x; d[5] = p_.y;
    p_ = pk2r_pair(xb >> 16); d[6] = p_.x; d[7] = p_.y;
#elif defined(PK2R) && KH == 4
    const uint x1 = fsh(tw.a1, tw.b1, g.s1, g.r1);
    [[unroll]] for (uint i_ = 0u; i_ < 4u; ++i_) {
        const vec2 p_ = pk2r_pair(bitfieldExtract(x1, bfe_off(4u * (3u - i_)), 16));
        d[2u * i_] = p_.x; d[2u * i_ + 1u] = p_.y;
    }
#elif KH == 4 || KH == 8 || KH == 10
    const uint x1 = fsh(tw.a1, tw.b1, g.s1, g.r1);
    [[unroll]] for (uint j_ = EJ1_; j_ < 8u; ++j_) d[j_] = dec(bitfieldExtract(x1, bfe_off(EK_ * (7u - j_)), 16));
    if (EJ1_ > 0u) {
        const uint x0 = fsh(tw.a0, tw.b0, g.s0, g.r0);
        [[unroll]] for (uint j_ = 0u; j_ < EJ1_; ++j_) d[j_] = dec(bitfieldExtract(x0, bfe_off(EK_ * (EJ1_ - 1u - j_)), 16));
    }
#elif KH == 6
    // w7 = (a:b) >> s0; w3 = (a:b) >> (s0 + 12) = (w7 >> 12) | ((a >> s0) << 20)  (s0 <= 31)
    const uint w7 = fsh(tw.a0, tw.b0, g.s0, g.r0);
    const uint w3 = (w7 >> 12u) | ((tw.a0 >> g.s0) << 20u);
    d[0] = dec(bitfieldExtract(w3, 9, 16)); d[1] = dec(bitfieldExtract(w3, 6, 16));
    d[2] = dec(bitfieldExtract(w3, 3, 16)); d[3] = dec(w3 & 0xFFFFu);
    d[4] = dec(bitfieldExtract(w7, 9, 16)); d[5] = dec(bitfieldExtract(w7, 6, 16));
    d[6] = dec(bitfieldExtract(w7, 3, 16)); d[7] = dec(w7 & 0xFFFFu);
#elif (KH % 2) == 0 && KH != 6
    {
        const uint64_t hp_ = (uint64_t(tw.a0) << 32) | uint64_t(tw.b0), lp_ = (uint64_t(tw.b0) << 32) | uint64_t(tw.a1);
        [[unroll]] for (uint j_ = 0u; j_ < 8u; ++j_) {
            const uint s_ = 80u - (uint(KH) / 2u) * j_ - g.s0;
            d[j_] = dec(uint(s_ >= 32u ? (hp_ >> (s_ - 32u)) : (lp_ >> s_)) & 0xFFFFu);
        }
    }
#else
    const uint w7 = fsh(tw.a1, tw.b1, g.s1, g.r1);
    const uint w3 = fsh(tw.a0, tw.b0, g.s0, g.r0);
    const int KA = (KH - 1) / 2, S6 = KA + 1, S5 = 2 * KA + 1, S4 = 3 * KA + 2;
    d[7] = dec(w7 & 0xFFFFu); d[6] = dec(bitfieldExtract(w7, S6, 16));
    d[5] = dec(bitfieldExtract(w7, S5, 16)); d[4] = dec(bitfieldExtract(w7, S4, 16));
    d[3] = dec(w3 & 0xFFFFu); d[2] = dec(bitfieldExtract(w3, S6, 16));
    d[1] = dec(bitfieldExtract(w3, S5, 16)); d[0] = dec(bitfieldExtract(w3, S4, 16));
#endif
}
// decoded (1024 + s) of the lane's 8 positions in one tile at word address `tile` (byte address)
void tile_dec(uint64_t tile, Geom g, out float d[8]) {
#if KH == 6
    const uint a = U32(tile).v[g.ia0], b = U32(tile).v[g.ib0];
    const uint64_t v = (uint64_t(a) << 32) | uint64_t(b);
    const uint w7 = uint(v >> g.s0), w3 = uint(v >> (g.s0 + 12u));
    d[0] = dec(bitfieldExtract(w3, 9, 16)); d[1] = dec(bitfieldExtract(w3, 6, 16));
    d[2] = dec(bitfieldExtract(w3, 3, 16)); d[3] = dec(w3 & 0xFFFFu);
    d[4] = dec(bitfieldExtract(w7, 9, 16)); d[5] = dec(bitfieldExtract(w7, 6, 16));
    d[6] = dec(bitfieldExtract(w7, 3, 16)); d[7] = dec(w7 & 0xFFFFu);
#elif (KH % 2) == 0 && KH != 6
    const uint a0_ = U32(tile).v[g.ia0], b0_ = U32(tile).v[g.ib0], a1_ = U32(tile).v[g.ia1];
    {
        const uint64_t hp_ = (uint64_t(a0_) << 32) | uint64_t(b0_), lp_ = (uint64_t(b0_) << 32) | uint64_t(a1_);
        [[unroll]] for (uint j_ = 0u; j_ < 8u; ++j_) {
            const uint s_ = 80u - (uint(KH) / 2u) * j_ - g.s0;
            d[j_] = dec(uint(s_ >= 32u ? (hp_ >> (s_ - 32u)) : (lp_ >> s_)) & 0xFFFFu);
        }
    }
#else
    const uint a1 = U32(tile).v[g.ia1], b1 = U32(tile).v[g.ib1];
    const uint w7 = uint(((uint64_t(a1) << 32) | uint64_t(b1)) >> g.s1);
    const uint a0 = U32(tile).v[g.ia0], b0 = U32(tile).v[g.ib0];
    const uint w3 = uint(((uint64_t(a0) << 32) | uint64_t(b0)) >> g.s0);
    // odd positions carry the extra bit: w6 = w7 >> (KA+1), w5 = w6 >> KA, w4 = w5 >> (KA+1)  (KA = 3: 4 / 7 / 11)
    const int KA = (KH - 1) / 2, S6 = KA + 1, S5 = 2 * KA + 1, S4 = 3 * KA + 2;
    d[7] = dec(w7 & 0xFFFFu); d[6] = dec(bitfieldExtract(w7, S6, 16));
    d[5] = dec(bitfieldExtract(w7, S5, 16)); d[4] = dec(bitfieldExtract(w7, S4, 16));
    d[3] = dec(w3 & 0xFFFFu); d[2] = dec(bitfieldExtract(w3, S6, 16));
    d[1] = dec(bitfieldExtract(w3, S5, 16)); d[0] = dec(bitfieldExtract(w3, S4, 16));
#endif
}
