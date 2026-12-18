// ds41_common.glsl -- shared numerics for the DS4.1 Vulkan engine (GFX1013, wave64).
// Bit-level ports of the reference primitives (_work/ds4b/ds4-dfm-rs/cuda/ds41_primitives.cuh,
// ds41_fp8blk.cuh): bf16 RNE round, E4M3FN / E8M0 / E2M1 codecs, the FP4 nibble map.
#ifndef DS41_COMMON_GLSL
#define DS41_COMMON_GLSL

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_scalar_block_layout : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require

layout(buffer_reference, scalar, buffer_reference_align = 4) buffer F32 { float v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer U32 { uint v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 4) buffer I32 { int v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 2) buffer U16 { uint16_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 1) buffer U8  { uint8_t v[]; };
layout(buffer_reference, scalar, buffer_reference_align = 8) buffer U64 { uint64_t v[]; };

const float NEG_BIG = -1e30;

// v41_bf16r: round-to-nearest-even to the bf16 grid (Inf/NaN pass through).
float bf16r(float x) {
    uint u = floatBitsToUint(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return x;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uintBitsToFloat(u & 0xFFFF0000u);
}
float bf16_to_f32(uint h) { return uintBitsToFloat(h << 16); }

// ds4_e4m3fn_to_f32: abs==0x7f NaN, exp==0 subnormal man*2^-9.
float e4m3_to_f32(uint x) {
    uint a = x & 0x7Fu;
    bool s = (x & 0x80u) != 0u;
    if (a == 0u) return s ? -0.0 : 0.0;
    if (a == 0x7Fu) return uintBitsToFloat(0x7FC00000u);
    int e = int((x >> 3) & 0x0Fu);
    int m = int(x & 0x07u);
    float v = (e == 0) ? ldexp(float(m), -9) : ldexp(1.0 + float(m) / 8.0, e - 7);
    return s ? -v : v;
}
// ds4_e8m0_to_f32: e=0 is the 0x00400000 bit pattern (2^-127).
float e8m0_to_f32(uint e) { return uintBitsToFloat(e == 0u ? 0x00400000u : (e << 23)); }

float e4m3_value(int i) {
    int e = (i >> 3) & 0x0F, m = i & 0x07;
    return e == 0 ? float(m) * 0.001953125 : (1.0 + float(m) * 0.125) * ldexp(1.0, e - 7);
}
// ds4_e4m3fn_round: nearest representable, ties to even mantissa, clamp 448.
float e4m3_round(float x) {
    float sg = x < 0.0 ? -1.0 : 1.0;
    float ax = min(abs(x), 448.0);
    int lo = 0, hi = 126;
    while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (e4m3_value(mid) <= ax) lo = mid; else hi = mid - 1; }
    int best = lo;
    if (best < 126) {
        float bd = abs(ax - e4m3_value(best)), nd = abs(ax - e4m3_value(best + 1));
        if (nd < bd || (nd == bd && ((best + 1) & 1) == 0 && (best & 1) != 0)) best++;
    }
    return sg * e4m3_value(best);
}
uint e4m3_f32_to_byte(float x) {
    float v = e4m3_round(x);
    float av = abs(v);
    int lo = 0, hi = 126;
    while (lo < hi) { int mid = (lo + hi + 1) >> 1; if (e4m3_value(mid) <= av) lo = mid; else hi = mid - 1; }
    return (v < 0.0 && av != 0.0) ? uint(lo | 0x80) : uint(lo);
}
const float E2M1_V[8] = float[8](0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0);
// ds4_e2m1fn_round: nearest of the 8 magnitudes, ties to the even index.
int e2m1_index(float ax) {
    int best = 0;
    float bd = abs(ax - E2M1_V[0]);
    for (int i = 1; i < 8; i++) {
        float d = abs(ax - E2M1_V[i]);
        if (d < bd || (d == bd && (i & 1) == 0 && (best & 1) != 0)) { best = i; bd = d; }
    }
    return best;
}
float e2m1_round(float x) {
    float sg = x < 0.0 ? -1.0 : 1.0;
    return sg * E2M1_V[e2m1_index(min(abs(x), 6.0))];
}
uint fp4_f32_to_nibble(float x) {
    int i = e2m1_index(min(abs(x), 6.0));
    if (i == 0) return 0u;
    return x < 0.0 ? uint(i | 8) : uint(i);
}
float fp4_nibble_to_f32(uint n) {
    float v = E2M1_V[n & 7u];
    return (n & 8u) != 0u ? -v : v;
}
uint e8m0_f32_to_byte(float s) {
    uint b = floatBitsToUint(s);
    if (b == 0x00400000u) return 0u;
    return (b >> 23) & 0xFFu;
}
// v41_pow2_ceil_log2: 2^ceil(log2 v) via frexp (exact for powers of two).
float pow2_ceil_log2(float v) {
    int e;
    float m = frexp(v, e);
    return ldexp(1.0, (m == 0.5) ? e - 1 : e);
}

// One byte from a 4-byte-aligned uint stream.
uint rd_u8(uint64_t base, uint64_t i) {
    U32 w = U32(base + ((i >> 2) << 2));
    return (w.v[0] >> (uint(i & 3ul) * 8u)) & 0xFFu;
}

#endif
