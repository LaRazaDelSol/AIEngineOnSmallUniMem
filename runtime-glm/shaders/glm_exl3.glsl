// glm_exl3.glsl -- GLM-5.3-Flash EXL3 expert slot (yamz-labs/GLM-5.3-Flash-EXL3-Yamz, tools/glm/pack_glm.py).
// Read from the shard headers (layer 3 = K2, layer 29 = K3), exllamav3 1.4.4 file order:
//   down.suh f16[2048] | down.svh f16[4096] | down.mul1 u32 | down.trellis [128][256][16K u16]   (down 2048 -> 4096)
//   gate.suh f16[4096] | gate.svh f16[2048] | gate.mul1 u32 | gate.trellis [256][128][16K u16]   (gate 4096 -> 2048)
//   up.suh   f16[4096] | up.svh   f16[2048] | up.mul1   u32 | up.trellis   [256][128][16K u16]   (up   4096 -> 2048)
// span: K2 6,328,332 B, K3 9,474,060 B (slot = span rounded up to 4 KiB). Every trellis offset is 4-byte aligned.
// Linear map as exl3_common.glsl: y = H128(H128(x * suh) . W_inner) * svh. KH = 2K (4 = K2, 6 = K3).
#include "exl3_common.glsl"

const uint GLM_HID = 4096u, GLM_FFN = 2048u;
const uint GLM_TB = 524288u * KH;                   // 4096*2048*K/8 bytes per trellis (K2: 2 MiB, K3: 3 MiB)
const uint GLM_HDR = 12292u;                        // suh + svh + mul1 of one linear (4096 + 8192 + 4 = 8192 + 4096 + 4)
const uint GLM_D_SUH = 0u, GLM_D_SVH = 4096u, GLM_D_TR = GLM_HDR;
const uint GLM_G_SUH = GLM_HDR + GLM_TB, GLM_G_SVH = GLM_G_SUH + 8192u, GLM_G_TR = GLM_G_SUH + GLM_HDR;
const uint GLM_U_SUH = GLM_G_TR + GLM_TB, GLM_U_SVH = GLM_U_SUH + 8192u, GLM_U_TR = GLM_U_SUH + GLM_HDR;
const uint GLM_SPAN = GLM_U_TR + GLM_TB;            // K2: 6,328,332  K3: 9,474,060 (asserted on the host vs <pack>.json)
const float GLM_SWIGLU_LIMIT = 10.0;               // gate <= 10, -10 <= up <= 10 (modeling_glm5_next L102-103)
