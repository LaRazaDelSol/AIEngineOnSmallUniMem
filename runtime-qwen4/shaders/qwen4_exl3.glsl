// qwen4_exl3.glsl -- EXL3 expert slot byte offsets for Qwen4-35B-A3B (H=2048, I=512, E=256).
// Matches runtime-qwen4/tools/pack_qwen4.py and qwen4_265.json byte-for-byte for any KH = 2*K (4, 5, 6).
// Slot layout:
//   down.suh f16[512] (1024 B) | down.svh f16[2048] (4096 B) | down.mul1 u32 (4 B) | down.trellis (65536*KH B)
//   gate.suh f16[2048] (4096 B) | gate.svh f16[512] (1024 B) | gate.mul1 u32 (4 B) | gate.trellis (65536*KH B)
//   up.suh   f16[2048] (4096 B) | up.svh   f16[512] (1024 B) | up.mul1   u32 (4 B) | up.trellis   (65536*KH B)

const uint Q4_H = 2048u;
const uint Q4_I = 512u;
const uint Q4_TBYTES = 65536u * KH;

const uint Q4_OFF_D_SUH = 0u;
const uint Q4_OFF_D_SVH = 1024u;
const uint Q4_OFF_D_TR  = 5124u;

const uint Q4_OFF_G_SUH = 5124u + Q4_TBYTES;
const uint Q4_OFF_G_SVH = Q4_OFF_G_SUH + 4096u;
const uint Q4_OFF_G_TR  = Q4_OFF_G_SUH + 5124u;

const uint Q4_OFF_U_SUH = Q4_OFF_G_TR + Q4_TBYTES;
const uint Q4_OFF_U_SVH = Q4_OFF_U_SUH + 4096u;
const uint Q4_OFF_U_TR  = Q4_OFF_U_SUH + 5124u;
