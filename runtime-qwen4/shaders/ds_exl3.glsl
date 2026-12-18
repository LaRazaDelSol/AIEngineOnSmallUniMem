// ds_exl3.glsl (S36) -- DeepSeek-V4.1-Flash-1017 EXL3 expert slot (turboderp 2.68bpw, fetch_pack_ds.py):
//   w1.suh f16[5120] | w1.svh f16[2304] | w1.mul1 u32 | w1.trellis [320][144][16K u16]   (gate 5120 -> 2304)
//   w2.suh f16[2304] | w2.svh f16[5120] | w2.mul1 u32 | w2.trellis [144][320][16K u16]   (down 2304 -> 5120)
//   w3.suh f16[5120] | w3.svh f16[2304] | w3.mul1 u32 | w3.trellis [320][144][16K u16]   (up   5120 -> 2304)
// Linear map as exl3_common.glsl: y = H128(H128(x * suh) . W_inner) * svh. KH = 2K (5 = K2.5, 6 = K3).
#include "exl3_common.glsl"

const uint DS_HID = 5120u, DS_FFN = 2304u;
const uint DS_TB = 737280u * KH;                    // 5120*2304*K/8 bytes per trellis
const uint DS_HDR = 14852u;                         // suh + svh + mul1 of one linear (10240 + 4608 + 4)
const uint DS_W1_SUH = 0u, DS_W1_SVH = 10240u, DS_W1_TR = DS_HDR;
const uint DS_W2_SUH = DS_HDR + DS_TB, DS_W2_SVH = DS_W2_SUH + 4608u, DS_W2_TR = DS_W2_SUH + DS_HDR;
const uint DS_W3_SUH = DS_W2_TR + DS_TB, DS_W3_SVH = DS_W3_SUH + 10240u, DS_W3_TR = DS_W3_SUH + DS_HDR;
const float DS_SWIGLU_LIMIT = 10.0;

// in-register 128-point Sylvester Hadamard across a 128-thread workgroup (unnormalized), via shared scratch
#define DS_HAD128(v, sh, i)                                         \
    sh[i] = v;                                                      \
    barrier();                                                      \
    [[unroll]] for (uint h_ = 1u; h_ < 128u; h_ <<= 1) {           \
        const float o_ = sh[i ^ h_];                                \
        barrier();                                                  \
        v = (i & h_) == 0u ? v + o_ : o_ - v;                       \
        sh[i] = v;                                                  \
        barrier();                                                  \
    }

// ---- S36 numerics of DeepSeek's model.py / kernel.py (see tools/s36/ref/kernel.py) ----
// round to bf16 (RNE), kept in an f32 register: every point where model.py stores a bf16 tensor
float bf16r(float x) {
    uint u = floatBitsToUint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uintBitsToFloat(u & 0xFFFF0000u);
}
// 2^ceil(log2(v)) for positive normal v (kernel.py fast_round_scale)
float pow2ceil(float v) {
    const uint b = floatBitsToUint(v);
    const int e = int((b >> 23) & 0xFFu) - 127 + ((b & 0x7FFFFFu) != 0u ? 1 : 0);
    return uintBitsToFloat(uint(e + 127) << 23);
}
// round |v| <= 448 to the nearest E4M3 value (RNE; subnormal step 2^-9)
float fp8r(float v) {
    const float a = abs(v);
    float step;
    if (a < 0.015625) step = 0.001953125;
    else step = uintBitsToFloat((((floatBitsToUint(a) >> 23) & 0xFFu) - 3u) << 23);
    return sign(v) * roundEven(a / step) * step;
}
// round |v| <= 6 to the nearest E2M1 value, ties to the even code
float fp4r(float v) {
    const float a = abs(v);
    float r;
    if (a <= 0.25) r = 0.0;
    else if (a < 0.75) r = 0.5;
    else if (a <= 1.25) r = 1.0;
    else if (a < 1.75) r = 1.5;
    else if (a <= 2.5) r = 2.0;
    else if (a < 3.5) r = 3.0;
    else if (a <= 5.0) r = 4.0;
    else r = 6.0;
    return sign(v) * r;
}
