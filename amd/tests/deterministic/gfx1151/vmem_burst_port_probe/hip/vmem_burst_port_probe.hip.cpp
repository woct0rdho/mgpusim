#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kWaveSize = 32;
constexpr uint32_t kMaxWaves = 16;
constexpr uint32_t kFillWord = 0x3f800000u; // FP32 1.0f

__device__ __forceinline__ uint32_t lane_id() {
  return threadIdx.x & (kWaveSize - 1u);
}

__device__ __forceinline__ uint32_t wave_id() {
  return threadIdx.x / kWaveSize;
}

__device__ __forceinline__ uint32_t compact_rank(uint32_t mask, uint32_t w) {
  (void)mask;
  return w;
}

__device__ __forceinline__ uint32_t get_shader_cycles() {
  uint32_t v = 0;
  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES)" : "=s"(v));
  return v;
}

__device__ __forceinline__ uint64_t delta_shader_cycles(uint32_t t0, uint32_t t1) {
  return static_cast<uint64_t>((t1 - t0) & 0xFFFFFu);
}

__device__ __forceinline__ uint32_t step_bytes_for(uint32_t iter_bytes, uint32_t param0) {
  if (param0 == 0u) {
    return iter_bytes;
  }
  uint32_t ring_bytes = param0 + 1u;
  if (iter_bytes >= ring_bytes) {
    return 0u;
  }
  return iter_bytes;
}

// Macro helpers for clean zero-VALU inline-asm VMEM loops using SAddr + immediate offsets.
// Each wave advances a 64-bit SGPR base pointer (cur_lo/cur_hi) from base_lo/base_hi + off,
// with off wrapped by eff_mask (0xFFFFFFFF for streaming, or power-of-2 - 1 for ring).

#define VMEM_LOOP_PROLOGUE(ITER_BYTES) \
  const uint32_t w = wave_id(); \
  if (((active_mask >> w) & 1u) == 0u) return; \
  const uint32_t lane = lane_id(); \
  const uint32_t rank = compact_rank(active_mask, w); \
  const uint64_t wave_base = reinterpret_cast<uint64_t>(in_buf) + \
      static_cast<uint64_t>(rank) * static_cast<uint64_t>(wave_stride_bytes); \
  const uint32_t eff_mask = (param0 == 0u) ? 0xFFFFFFFFu : param0; \
  const uint32_t step = step_bytes_for(ITER_BYTES, param0); \
  const uint32_t base_lo = static_cast<uint32_t>(wave_base & 0xFFFFFFFFull); \
  const uint32_t base_hi = static_cast<uint32_t>(wave_base >> 32); \
  uint64_t cur_ptr = wave_base; \
  uint32_t off = 0u; \
  uint32_t cnt = repeat_groups;

#define VMEM_LOOP_TAIL \
  "s_add_u32 %[off], %[off], %[step]\n\t" \
  "s_and_b32 %[off], %[off], %[rmask]\n\t" \
  "s_add_u32 %[cur], %[blo], %[off]\n\t" \
  "s_addc_u32 %[cur_hi], %[bhi], 0\n\t" \
  "s_add_i32 %[cnt], %[cnt], -1\n\t" \
  "s_cmp_eq_u32 %[cnt], 0\n\t" \
  "s_cbranch_scc0 1b\n\t"

// Helper: emit loads using fixed register names to prevent compiler reordering or
// accidental WAW/WAR hazards. We save/restore via clobber lists.

#define GLD128_0  "global_load_b128 v[16:19], %[v0], %[p] offset:0\n\t"
#define GLD128_1  "global_load_b128 v[20:23], %[v0], %[p] offset:512\n\t"
#define GLD128_2  "global_load_b128 v[24:27], %[v0], %[p] offset:1024\n\t"
#define GLD128_3  "global_load_b128 v[28:31], %[v0], %[p] offset:1536\n\t"
#define GLD128_4  "global_load_b128 v[32:35], %[v0], %[p] offset:2048\n\t"
#define GLD128_5  "global_load_b128 v[36:39], %[v0], %[p] offset:2560\n\t"
#define GLD128_6  "global_load_b128 v[40:43], %[v0], %[p] offset:3072\n\t"
#define GLD128_7  "global_load_b128 v[44:47], %[v0], %[p] offset:3584\n\t"

#define GLD128_8  "global_load_b128 v[48:51], %[v1], %[p] offset:0\n\t"
#define GLD128_9  "global_load_b128 v[52:55], %[v1], %[p] offset:512\n\t"
#define GLD128_10 "global_load_b128 v[56:59], %[v1], %[p] offset:1024\n\t"
#define GLD128_11 "global_load_b128 v[60:63], %[v1], %[p] offset:1536\n\t"
#define GLD128_12 "global_load_b128 v[64:67], %[v1], %[p] offset:2048\n\t"
#define GLD128_13 "global_load_b128 v[68:71], %[v1], %[p] offset:2560\n\t"
#define GLD128_14 "global_load_b128 v[72:75], %[v1], %[p] offset:3072\n\t"
#define GLD128_15 "global_load_b128 v[76:79], %[v1], %[p] offset:3584\n\t"

#define GLD128_16 "global_load_b128 v[80:83], %[v2], %[p] offset:0\n\t"
#define GLD128_17 "global_load_b128 v[84:87], %[v2], %[p] offset:512\n\t"
#define GLD128_18 "global_load_b128 v[88:91], %[v2], %[p] offset:1024\n\t"
#define GLD128_19 "global_load_b128 v[92:95], %[v2], %[p] offset:1536\n\t"
#define GLD128_20 "global_load_b128 v[96:99], %[v2], %[p] offset:2048\n\t"
#define GLD128_21 "global_load_b128 v[100:103], %[v2], %[p] offset:2560\n\t"
#define GLD128_22 "global_load_b128 v[104:107], %[v2], %[p] offset:3072\n\t"
#define GLD128_23 "global_load_b128 v[108:111], %[v2], %[p] offset:3584\n\t"

#define CLOBBER_V16_47 \
  "v16","v17","v18","v19","v20","v21","v22","v23", \
  "v24","v25","v26","v27","v28","v29","v30","v31", \
  "v32","v33","v34","v35","v36","v37","v38","v39", \
  "v40","v41","v42","v43","v44","v45","v46","v47"

#define CLOBBER_V48_79 \
  "v48","v49","v50","v51","v52","v53","v54","v55", \
  "v56","v57","v58","v59","v60","v61","v62","v63", \
  "v64","v65","v66","v67","v68","v69","v70","v71", \
  "v72","v73","v74","v75","v76","v77","v78","v79"

#define CLOBBER_V80_111 \
  "v80","v81","v82","v83","v84","v85","v86","v87", \
  "v88","v89","v90","v91","v92","v93","v94","v95", \
  "v96","v97","v98","v99","v100","v101","v102","v103", \
  "v104","v105","v106","v107","v108","v109","v110","v111"

// Helper to run an N-load b128 burst kernel (N <= 8) with explicit SGPR pair s[16:17]
// so SAddr is never s[0:1].
#define DEFINE_BURST_B128_LE8(NAME, N, BODY_ASM, LAST_VREG) \
extern "C" __global__ void NAME( \
    uint64_t* wave_cycles, uint32_t* wave_checksums, \
    const uint32_t* in_buf, uint32_t* out_buf, \
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask, \
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) { \
  (void)out_buf; (void)role_mask; (void)param1; \
  VMEM_LOOP_PROLOGUE((N) * 512u) \
  const uint32_t voff0 = lane * 16u; \
  uint32_t t0 = 0u, t1 = 0u, chk = 0u; \
  asm volatile( \
      "s_mov_b32 s16, %[blo]\n\t" \
      "s_mov_b32 s17, %[bhi]\n\t" \
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t" \
      "1:\n\t" \
      BODY_ASM \
      "s_waitcnt vmcnt(0)\n\t" \
      "s_add_u32 %[off], %[off], %[step]\n\t" \
      "s_and_b32 %[off], %[off], %[rmask]\n\t" \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t" \
      "s_add_i32 %[cnt], %[cnt], -1\n\t" \
      "s_cmp_eq_u32 %[cnt], 0\n\t" \
      "s_cbranch_scc0 1b\n\t" \
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t" \
      "v_add_nc_u32 %[chk], v16, " LAST_VREG "\n\t" \
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk), \
        [off] "+s"(off), [cnt] "+s"(cnt) \
      : [blo] "s"(base_lo), [bhi] "s"(base_hi), \
        [step] "s"(step), [rmask] "s"(eff_mask), \
        [v0] "v"(voff0) \
      : "s16", "s17", "scc", "memory", CLOBBER_V16_47); \
  if (blockIdx.x == 0 && lane == 0) { \
    wave_cycles[w] = delta_shader_cycles(t0, t1); \
    wave_checksums[w] = chk; \
  } \
}

#define DEFINE_BURST_B128_LE16(NAME, N, BODY_ASM, LAST_VREG) \
extern "C" __global__ void NAME( \
    uint64_t* wave_cycles, uint32_t* wave_checksums, \
    const uint32_t* in_buf, uint32_t* out_buf, \
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask, \
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) { \
  (void)out_buf; (void)role_mask; (void)param1; \
  VMEM_LOOP_PROLOGUE((N) * 512u) \
  const uint32_t voff0 = lane * 16u; \
  const uint32_t voff1 = lane * 16u + 4096u; \
  uint32_t t0 = 0u, t1 = 0u, chk = 0u; \
  asm volatile( \
      "s_mov_b32 s16, %[blo]\n\t" \
      "s_mov_b32 s17, %[bhi]\n\t" \
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t" \
      "1:\n\t" \
      BODY_ASM \
      "s_waitcnt vmcnt(0)\n\t" \
      "s_add_u32 %[off], %[off], %[step]\n\t" \
      "s_and_b32 %[off], %[off], %[rmask]\n\t" \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t" \
      "s_add_i32 %[cnt], %[cnt], -1\n\t" \
      "s_cmp_eq_u32 %[cnt], 0\n\t" \
      "s_cbranch_scc0 1b\n\t" \
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t" \
      "v_add_nc_u32 %[chk], v16, " LAST_VREG "\n\t" \
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk), \
        [off] "+s"(off), [cnt] "+s"(cnt) \
      : [blo] "s"(base_lo), [bhi] "s"(base_hi), \
        [step] "s"(step), [rmask] "s"(eff_mask), \
        [v0] "v"(voff0), [v1] "v"(voff1) \
      : "s16", "s17", "scc", "memory", CLOBBER_V16_47, CLOBBER_V48_79); \
  if (blockIdx.x == 0 && lane == 0) { \
    wave_cycles[w] = delta_shader_cycles(t0, t1); \
    wave_checksums[w] = chk; \
  } \
}

#define S16_GLD128(DST, VREG, OFF) "global_load_b128 " DST ", %[" VREG "], s[16:17] offset:" #OFF "\n\t"

// ============================================================================
// Study 1A: Burst global_load_b128 + s_waitcnt vmcnt(0), N = 1,2,4,6,8,12,16,24
// ============================================================================

DEFINE_BURST_B128_LE8(vmem_burst_b128_n1_kernel, 1,
    S16_GLD128("v[16:19]", "v0", 0), "v19")

DEFINE_BURST_B128_LE8(vmem_burst_b128_n2_kernel, 2,
    S16_GLD128("v[16:19]", "v0", 0)
    S16_GLD128("v[20:23]", "v0", 512), "v23")

DEFINE_BURST_B128_LE8(vmem_burst_b128_n4_kernel, 4,
    S16_GLD128("v[16:19]", "v0", 0)
    S16_GLD128("v[20:23]", "v0", 512)
    S16_GLD128("v[24:27]", "v0", 1024)
    S16_GLD128("v[28:31]", "v0", 1536), "v31")

DEFINE_BURST_B128_LE8(vmem_burst_b128_n6_kernel, 6,
    S16_GLD128("v[16:19]", "v0", 0)
    S16_GLD128("v[20:23]", "v0", 512)
    S16_GLD128("v[24:27]", "v0", 1024)
    S16_GLD128("v[28:31]", "v0", 1536)
    S16_GLD128("v[32:35]", "v0", 2048)
    S16_GLD128("v[36:39]", "v0", 2560), "v39")

DEFINE_BURST_B128_LE8(vmem_burst_b128_n8_kernel, 8,
    S16_GLD128("v[16:19]", "v0", 0)
    S16_GLD128("v[20:23]", "v0", 512)
    S16_GLD128("v[24:27]", "v0", 1024)
    S16_GLD128("v[28:31]", "v0", 1536)
    S16_GLD128("v[32:35]", "v0", 2048)
    S16_GLD128("v[36:39]", "v0", 2560)
    S16_GLD128("v[40:43]", "v0", 3072)
    S16_GLD128("v[44:47]", "v0", 3584), "v47")

DEFINE_BURST_B128_LE16(vmem_burst_b128_n12_kernel, 12,
    S16_GLD128("v[16:19]", "v0", 0)
    S16_GLD128("v[20:23]", "v0", 512)
    S16_GLD128("v[24:27]", "v0", 1024)
    S16_GLD128("v[28:31]", "v0", 1536)
    S16_GLD128("v[32:35]", "v0", 2048)
    S16_GLD128("v[36:39]", "v0", 2560)
    S16_GLD128("v[40:43]", "v0", 3072)
    S16_GLD128("v[44:47]", "v0", 3584)
    S16_GLD128("v[48:51]", "v1", 0)
    S16_GLD128("v[52:55]", "v1", 512)
    S16_GLD128("v[56:59]", "v1", 1024)
    S16_GLD128("v[60:63]", "v1", 1536), "v63")

DEFINE_BURST_B128_LE16(vmem_burst_b128_n16_kernel, 16,
    S16_GLD128("v[16:19]", "v0", 0)
    S16_GLD128("v[20:23]", "v0", 512)
    S16_GLD128("v[24:27]", "v0", 1024)
    S16_GLD128("v[28:31]", "v0", 1536)
    S16_GLD128("v[32:35]", "v0", 2048)
    S16_GLD128("v[36:39]", "v0", 2560)
    S16_GLD128("v[40:43]", "v0", 3072)
    S16_GLD128("v[44:47]", "v0", 3584)
    S16_GLD128("v[48:51]", "v1", 0)
    S16_GLD128("v[52:55]", "v1", 512)
    S16_GLD128("v[56:59]", "v1", 1024)
    S16_GLD128("v[60:63]", "v1", 1536)
    S16_GLD128("v[64:67]", "v1", 2048)
    S16_GLD128("v[68:71]", "v1", 2560)
    S16_GLD128("v[72:75]", "v1", 3072)
    S16_GLD128("v[76:79]", "v1", 3584), "v79")

extern "C" __global__ void vmem_burst_b128_n24_kernel(
    uint64_t* wave_cycles, uint32_t* wave_checksums,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf; (void)role_mask; (void)param1;
  VMEM_LOOP_PROLOGUE(24u * 512u)
  const uint32_t voff0 = lane * 16u;
  const uint32_t voff1 = lane * 16u + 4096u;
  const uint32_t voff2 = lane * 16u + 8192u;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "s_mov_b32 s16, %[blo]\n\t"
      "s_mov_b32 s17, %[bhi]\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      S16_GLD128("v[16:19]", "v0", 0)
      S16_GLD128("v[20:23]", "v0", 512)
      S16_GLD128("v[24:27]", "v0", 1024)
      S16_GLD128("v[28:31]", "v0", 1536)
      S16_GLD128("v[32:35]", "v0", 2048)
      S16_GLD128("v[36:39]", "v0", 2560)
      S16_GLD128("v[40:43]", "v0", 3072)
      S16_GLD128("v[44:47]", "v0", 3584)
      S16_GLD128("v[48:51]", "v1", 0)
      S16_GLD128("v[52:55]", "v1", 512)
      S16_GLD128("v[56:59]", "v1", 1024)
      S16_GLD128("v[60:63]", "v1", 1536)
      S16_GLD128("v[64:67]", "v1", 2048)
      S16_GLD128("v[68:71]", "v1", 2560)
      S16_GLD128("v[72:75]", "v1", 3072)
      S16_GLD128("v[76:79]", "v1", 3584)
      S16_GLD128("v[80:83]", "v2", 0)
      S16_GLD128("v[84:87]", "v2", 512)
      S16_GLD128("v[88:91]", "v2", 1024)
      S16_GLD128("v[92:95]", "v2", 1536)
      S16_GLD128("v[96:99]", "v2", 2048)
      S16_GLD128("v[100:103]", "v2", 2560)
      S16_GLD128("v[104:107]", "v2", 3072)
      S16_GLD128("v[108:111]", "v2", 3584)
      "s_waitcnt vmcnt(0)\n\t"
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_add_i32 %[cnt], %[cnt], -1\n\t"
      "s_cmp_eq_u32 %[cnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], v16, v111\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk),
        [off] "+s"(off), [cnt] "+s"(cnt)
      : [blo] "s"(base_lo), [bhi] "s"(base_hi),
        [step] "s"(step), [rmask] "s"(eff_mask),
        [v0] "v"(voff0), [v1] "v"(voff1), [v2] "v"(voff2)
      : "s16", "s17", "scc", "memory", CLOBBER_V16_47, CLOBBER_V48_79, CLOBBER_V80_111);
  if (blockIdx.x == 0 && lane == 0) {
    wave_cycles[w] = delta_shader_cycles(t0, t1);
    wave_checksums[w] = chk;
  }
}

// ============================================================================
// Study 1B: Width, coalescing, and store decomposition (N = 8)
// ============================================================================

extern "C" __global__ void vmem_width_b32_contig_n8_kernel(
    uint64_t* wave_cycles, uint32_t* wave_checksums,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf; (void)role_mask; (void)param1;
  VMEM_LOOP_PROLOGUE(8u * 128u)
  const uint32_t voff0 = lane * 4u;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "s_mov_b32 s16, %[blo]\n\t"
      "s_mov_b32 s17, %[bhi]\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "global_load_b32 v16, %[v0], s[16:17] offset:0\n\t"
      "global_load_b32 v17, %[v0], s[16:17] offset:128\n\t"
      "global_load_b32 v18, %[v0], s[16:17] offset:256\n\t"
      "global_load_b32 v19, %[v0], s[16:17] offset:384\n\t"
      "global_load_b32 v20, %[v0], s[16:17] offset:512\n\t"
      "global_load_b32 v21, %[v0], s[16:17] offset:640\n\t"
      "global_load_b32 v22, %[v0], s[16:17] offset:768\n\t"
      "global_load_b32 v23, %[v0], s[16:17] offset:896\n\t"
      "s_waitcnt vmcnt(0)\n\t"
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_add_i32 %[cnt], %[cnt], -1\n\t"
      "s_cmp_eq_u32 %[cnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], v16, v23\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk),
        [off] "+s"(off), [cnt] "+s"(cnt)
      : [blo] "s"(base_lo), [bhi] "s"(base_hi),
        [step] "s"(step), [rmask] "s"(eff_mask),
        [v0] "v"(voff0)
      : "s16", "s17", "scc", "memory", CLOBBER_V16_47);
  if (blockIdx.x == 0 && lane == 0) {
    wave_cycles[w] = delta_shader_cycles(t0, t1);
    wave_checksums[w] = chk;
  }
}

extern "C" __global__ void vmem_width_b64_contig_n8_kernel(
    uint64_t* wave_cycles, uint32_t* wave_checksums,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf; (void)role_mask; (void)param1;
  VMEM_LOOP_PROLOGUE(8u * 256u)
  const uint32_t voff0 = lane * 8u;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "s_mov_b32 s16, %[blo]\n\t"
      "s_mov_b32 s17, %[bhi]\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "global_load_b64 v[16:17], %[v0], s[16:17] offset:0\n\t"
      "global_load_b64 v[18:19], %[v0], s[16:17] offset:256\n\t"
      "global_load_b64 v[20:21], %[v0], s[16:17] offset:512\n\t"
      "global_load_b64 v[22:23], %[v0], s[16:17] offset:768\n\t"
      "global_load_b64 v[24:25], %[v0], s[16:17] offset:1024\n\t"
      "global_load_b64 v[26:27], %[v0], s[16:17] offset:1280\n\t"
      "global_load_b64 v[28:29], %[v0], s[16:17] offset:1536\n\t"
      "global_load_b64 v[30:31], %[v0], s[16:17] offset:1792\n\t"
      "s_waitcnt vmcnt(0)\n\t"
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_add_i32 %[cnt], %[cnt], -1\n\t"
      "s_cmp_eq_u32 %[cnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], v16, v31\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk),
        [off] "+s"(off), [cnt] "+s"(cnt)
      : [blo] "s"(base_lo), [bhi] "s"(base_hi),
        [step] "s"(step), [rmask] "s"(eff_mask),
        [v0] "v"(voff0)
      : "s16", "s17", "scc", "memory", CLOBBER_V16_47);
  if (blockIdx.x == 0 && lane == 0) {
    wave_cycles[w] = delta_shader_cycles(t0, t1);
    wave_checksums[w] = chk;
  }
}

extern "C" __global__ void vmem_width_b128_same_n8_kernel(
    uint64_t* wave_cycles, uint32_t* wave_checksums,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf; (void)role_mask; (void)param1;
  // All 32 lanes read inside one 128 B line per load (4x duplicated), 8 distinct lines/iter.
  VMEM_LOOP_PROLOGUE(8u * 128u)
  const uint32_t voff0 = (lane & 7u) * 16u;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "s_mov_b32 s16, %[blo]\n\t"
      "s_mov_b32 s17, %[bhi]\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      S16_GLD128("v[16:19]", "v0", 0)
      S16_GLD128("v[20:23]", "v0", 128)
      S16_GLD128("v[24:27]", "v0", 256)
      S16_GLD128("v[28:31]", "v0", 384)
      S16_GLD128("v[32:35]", "v0", 512)
      S16_GLD128("v[36:39]", "v0", 640)
      S16_GLD128("v[40:43]", "v0", 768)
      S16_GLD128("v[44:47]", "v0", 896)
      "s_waitcnt vmcnt(0)\n\t"
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_add_i32 %[cnt], %[cnt], -1\n\t"
      "s_cmp_eq_u32 %[cnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], v16, v47\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk),
        [off] "+s"(off), [cnt] "+s"(cnt)
      : [blo] "s"(base_lo), [bhi] "s"(base_hi),
        [step] "s"(step), [rmask] "s"(eff_mask),
        [v0] "v"(voff0)
      : "s16", "s17", "scc", "memory", CLOBBER_V16_47);
  if (blockIdx.x == 0 && lane == 0) {
    wave_cycles[w] = delta_shader_cycles(t0, t1);
    wave_checksums[w] = chk;
  }
}

extern "C" __global__ void vmem_width_b32_stride128_n8_kernel(
    uint64_t* wave_cycles, uint32_t* wave_checksums,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf; (void)role_mask; (void)param1;
  // Each lane hits a distinct 128 B line (32 lines/load = 4096 B/load); offsets select 4 B within each line.
  VMEM_LOOP_PROLOGUE(4096u)
  const uint32_t voff0 = lane * 128u;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "s_mov_b32 s16, %[blo]\n\t"
      "s_mov_b32 s17, %[bhi]\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "global_load_b32 v16, %[v0], s[16:17] offset:0\n\t"
      "global_load_b32 v17, %[v0], s[16:17] offset:4\n\t"
      "global_load_b32 v18, %[v0], s[16:17] offset:8\n\t"
      "global_load_b32 v19, %[v0], s[16:17] offset:12\n\t"
      "global_load_b32 v20, %[v0], s[16:17] offset:16\n\t"
      "global_load_b32 v21, %[v0], s[16:17] offset:20\n\t"
      "global_load_b32 v22, %[v0], s[16:17] offset:24\n\t"
      "global_load_b32 v23, %[v0], s[16:17] offset:28\n\t"
      "s_waitcnt vmcnt(0)\n\t"
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_add_i32 %[cnt], %[cnt], -1\n\t"
      "s_cmp_eq_u32 %[cnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], v16, v23\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk),
        [off] "+s"(off), [cnt] "+s"(cnt)
      : [blo] "s"(base_lo), [bhi] "s"(base_hi),
        [step] "s"(step), [rmask] "s"(eff_mask),
        [v0] "v"(voff0)
      : "s16", "s17", "scc", "memory", CLOBBER_V16_47);
  if (blockIdx.x == 0 && lane == 0) {
    wave_cycles[w] = delta_shader_cycles(t0, t1);
    wave_checksums[w] = chk;
  }
}

extern "C" __global__ void vmem_width_st128_contig_n8_kernel(
    uint64_t* wave_cycles, uint32_t* wave_checksums,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)in_buf; (void)role_mask; (void)param1;
  const uint32_t w = wave_id();
  if (((active_mask >> w) & 1u) == 0u) return;
  const uint32_t lane = lane_id();
  const uint32_t rank = compact_rank(active_mask, w);
  const uint64_t wave_base = reinterpret_cast<uint64_t>(out_buf) +
      static_cast<uint64_t>(rank) * static_cast<uint64_t>(wave_stride_bytes);
  const uint32_t eff_mask = (param0 == 0u) ? 0xFFFFFFFFu : param0;
  const uint32_t step = step_bytes_for(8u * 512u, param0);
  const uint32_t base_lo = static_cast<uint32_t>(wave_base & 0xFFFFFFFFull);
  const uint32_t base_hi = static_cast<uint32_t>(wave_base >> 32);
  uint32_t off = 0u, cnt = repeat_groups;
  const uint32_t voff0 = lane * 16u;
  uint32_t t0 = 0u, t1 = 0u;
  asm volatile(
      "v_mov_b32 v16, 0x3f800000\n\t"
      "v_mov_b32 v17, 0x3f800000\n\t"
      "v_mov_b32 v18, 0x3f800000\n\t"
      "v_mov_b32 v19, 0x3f800000\n\t"
      "s_mov_b32 s16, %[blo]\n\t"
      "s_mov_b32 s17, %[bhi]\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:0\n\t"
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:512\n\t"
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:1024\n\t"
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:1536\n\t"
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:2048\n\t"
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:2560\n\t"
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:3072\n\t"
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:3584\n\t"
      "s_waitcnt_vscnt null, 0\n\t"
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_add_i32 %[cnt], %[cnt], -1\n\t"
      "s_cmp_eq_u32 %[cnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1),
        [off] "+s"(off), [cnt] "+s"(cnt)
      : [blo] "s"(base_lo), [bhi] "s"(base_hi),
        [step] "s"(step), [rmask] "s"(eff_mask),
        [v0] "v"(voff0)
      : "s16", "s17", "scc", "memory", "v16", "v17", "v18", "v19");
  if (blockIdx.x == 0 && lane == 0) {
    wave_cycles[w] = delta_shader_cycles(t0, t1);
    wave_checksums[w] = out_buf[rank * (wave_stride_bytes / 4u)];
  }
}

// ============================================================================
// Study 2: Software-pipelined sliding s_waitcnt vmcnt(K) & sustained nowait
// All b128 kernels unroll 16 loads/iter into 16 distinct dst tuples v[16:79].
// ============================================================================

#define DEFINE_PIPE_B128_K(NAME, K) \
extern "C" __global__ void NAME( \
    uint64_t* wave_cycles, uint32_t* wave_checksums, \
    const uint32_t* in_buf, uint32_t* out_buf, \
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask, \
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) { \
  (void)out_buf; (void)role_mask; (void)param1; \
  VMEM_LOOP_PROLOGUE(16u * 512u) \
  const uint32_t voff0 = lane * 16u; \
  const uint32_t voff1 = lane * 16u + 4096u; \
  uint32_t t0 = 0u, t1 = 0u, chk = 0u; \
  asm volatile( \
      "s_mov_b32 s16, %[blo]\n\t" \
      "s_mov_b32 s17, %[bhi]\n\t" \
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t" \
      "1:\n\t" \
      S16_GLD128("v[16:19]", "v0", 0)    "s_waitcnt vmcnt(" #K ")\n\t" \
      S16_GLD128("v[20:23]", "v0", 512)  "s_waitcnt vmcnt(" #K ")\n\t" \
      S16_GLD128("v[24:27]", "v0", 1024) "s_waitcnt vmcnt(" #K ")\n\t" \
      S16_GLD128("v[28:31]", "v0", 1536) "s_waitcnt vmcnt(" #K ")\n\t" \
      S16_GLD128("v[32:35]", "v0", 2048) "s_waitcnt vmcnt(" #K ")\n\t" \
      S16_GLD128("v[36:39]", "v0", 2560) "s_waitcnt vmcnt(" #K ")\n\t" \
      S16_GLD128("v[40:43]", "v0", 3072) "s_waitcnt vmcnt(" #K ")\n\t" \
      S16_GLD128("v[44:47]", "v0", 3584) "s_waitcnt vmcnt(" #K ")\n\t" \
      S16_GLD128("v[48:51]", "v1", 0)    "s_waitcnt vmcnt(" #K ")\n\t" \
      S16_GLD128("v[52:55]", "v1", 512)  "s_waitcnt vmcnt(" #K ")\n\t" \
      S16_GLD128("v[56:59]", "v1", 1024) "s_waitcnt vmcnt(" #K ")\n\t" \
      S16_GLD128("v[60:63]", "v1", 1536) "s_waitcnt vmcnt(" #K ")\n\t" \
      S16_GLD128("v[64:67]", "v1", 2048) "s_waitcnt vmcnt(" #K ")\n\t" \
      S16_GLD128("v[68:71]", "v1", 2560) "s_waitcnt vmcnt(" #K ")\n\t" \
      S16_GLD128("v[72:75]", "v1", 3072) "s_waitcnt vmcnt(" #K ")\n\t" \
      S16_GLD128("v[76:79]", "v1", 3584) "s_waitcnt vmcnt(" #K ")\n\t" \
      "s_add_u32 %[off], %[off], %[step]\n\t" \
      "s_and_b32 %[off], %[off], %[rmask]\n\t" \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t" \
      "s_add_i32 %[cnt], %[cnt], -1\n\t" \
      "s_cmp_eq_u32 %[cnt], 0\n\t" \
      "s_cbranch_scc0 1b\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t" \
      "v_add_nc_u32 %[chk], v16, v79\n\t" \
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk), \
        [off] "+s"(off), [cnt] "+s"(cnt) \
      : [blo] "s"(base_lo), [bhi] "s"(base_hi), \
        [step] "s"(step), [rmask] "s"(eff_mask), \
        [v0] "v"(voff0), [v1] "v"(voff1) \
      : "s16", "s17", "scc", "memory", CLOBBER_V16_47, CLOBBER_V48_79); \
  if (blockIdx.x == 0 && lane == 0) { \
    wave_cycles[w] = delta_shader_cycles(t0, t1); \
    wave_checksums[w] = chk; \
  } \
}

DEFINE_PIPE_B128_K(vmem_pipe_b128_k0_kernel, 0)
DEFINE_PIPE_B128_K(vmem_pipe_b128_k1_kernel, 1)
DEFINE_PIPE_B128_K(vmem_pipe_b128_k2_kernel, 2)
DEFINE_PIPE_B128_K(vmem_pipe_b128_k4_kernel, 4)
DEFINE_PIPE_B128_K(vmem_pipe_b128_k6_kernel, 6)
DEFINE_PIPE_B128_K(vmem_pipe_b128_k8_kernel, 8)
DEFINE_PIPE_B128_K(vmem_pipe_b128_k12_kernel, 12)
DEFINE_PIPE_B128_K(vmem_pipe_b128_k15_kernel, 15)
DEFINE_PIPE_B128_K(vmem_pipe_b128_k24_kernel, 24)

extern "C" __global__ void vmem_pipe_b128_nowait_kernel(
    uint64_t* wave_cycles, uint32_t* wave_checksums,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf; (void)role_mask; (void)param1;
  VMEM_LOOP_PROLOGUE(16u * 512u)
  const uint32_t voff0 = lane * 16u;
  const uint32_t voff1 = lane * 16u + 4096u;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "s_mov_b32 s16, %[blo]\n\t"
      "s_mov_b32 s17, %[bhi]\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      S16_GLD128("v[16:19]", "v0", 0)
      S16_GLD128("v[20:23]", "v0", 512)
      S16_GLD128("v[24:27]", "v0", 1024)
      S16_GLD128("v[28:31]", "v0", 1536)
      S16_GLD128("v[32:35]", "v0", 2048)
      S16_GLD128("v[36:39]", "v0", 2560)
      S16_GLD128("v[40:43]", "v0", 3072)
      S16_GLD128("v[44:47]", "v0", 3584)
      S16_GLD128("v[48:51]", "v1", 0)
      S16_GLD128("v[52:55]", "v1", 512)
      S16_GLD128("v[56:59]", "v1", 1024)
      S16_GLD128("v[60:63]", "v1", 1536)
      S16_GLD128("v[64:67]", "v1", 2048)
      S16_GLD128("v[68:71]", "v1", 2560)
      S16_GLD128("v[72:75]", "v1", 3072)
      S16_GLD128("v[76:79]", "v1", 3584)
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_add_i32 %[cnt], %[cnt], -1\n\t"
      "s_cmp_eq_u32 %[cnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_waitcnt vmcnt(0)\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], v16, v79\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk),
        [off] "+s"(off), [cnt] "+s"(cnt)
      : [blo] "s"(base_lo), [bhi] "s"(base_hi),
        [step] "s"(step), [rmask] "s"(eff_mask),
        [v0] "v"(voff0), [v1] "v"(voff1)
      : "s16", "s17", "scc", "memory", CLOBBER_V16_47, CLOBBER_V48_79);
  if (blockIdx.x == 0 && lane == 0) {
    wave_cycles[w] = delta_shader_cycles(t0, t1);
    wave_checksums[w] = chk;
  }
}

extern "C" __global__ void vmem_pipe_b128_nowait_samedst_kernel(
    uint64_t* wave_cycles, uint32_t* wave_checksums,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf; (void)role_mask; (void)param1;
  // All 16 loads target the same dst v[16:19] to test VMEM-to-VMEM WAW stalls.
  VMEM_LOOP_PROLOGUE(16u * 512u)
  const uint32_t voff0 = lane * 16u;
  const uint32_t voff1 = lane * 16u + 4096u;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "s_mov_b32 s16, %[blo]\n\t"
      "s_mov_b32 s17, %[bhi]\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      S16_GLD128("v[16:19]", "v0", 0)
      S16_GLD128("v[16:19]", "v0", 512)
      S16_GLD128("v[16:19]", "v0", 1024)
      S16_GLD128("v[16:19]", "v0", 1536)
      S16_GLD128("v[16:19]", "v0", 2048)
      S16_GLD128("v[16:19]", "v0", 2560)
      S16_GLD128("v[16:19]", "v0", 3072)
      S16_GLD128("v[16:19]", "v0", 3584)
      S16_GLD128("v[16:19]", "v1", 0)
      S16_GLD128("v[16:19]", "v1", 512)
      S16_GLD128("v[16:19]", "v1", 1024)
      S16_GLD128("v[16:19]", "v1", 1536)
      S16_GLD128("v[16:19]", "v1", 2048)
      S16_GLD128("v[16:19]", "v1", 2560)
      S16_GLD128("v[16:19]", "v1", 3072)
      S16_GLD128("v[16:19]", "v1", 3584)
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_add_i32 %[cnt], %[cnt], -1\n\t"
      "s_cmp_eq_u32 %[cnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_waitcnt vmcnt(0)\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], v16, v19\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk),
        [off] "+s"(off), [cnt] "+s"(cnt)
      : [blo] "s"(base_lo), [bhi] "s"(base_hi),
        [step] "s"(step), [rmask] "s"(eff_mask),
        [v0] "v"(voff0), [v1] "v"(voff1)
      : "s16", "s17", "scc", "memory", "v16", "v17", "v18", "v19");
  if (blockIdx.x == 0 && lane == 0) {
    wave_cycles[w] = delta_shader_cycles(t0, t1);
    wave_checksums[w] = chk;
  }
}

extern "C" __global__ void vmem_pipe_b32_nowait_kernel(
    uint64_t* wave_cycles, uint32_t* wave_checksums,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf; (void)role_mask; (void)param1;
  // 32 distinct global_load_b32 (1 line each = 4096 B/iter) with zero s_waitcnt in loop.
  VMEM_LOOP_PROLOGUE(32u * 128u)
  const uint32_t voff0 = lane * 4u;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "s_mov_b32 s16, %[blo]\n\t"
      "s_mov_b32 s17, %[bhi]\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "global_load_b32 v16, %[v0], s[16:17] offset:0\n\t"
      "global_load_b32 v17, %[v0], s[16:17] offset:128\n\t"
      "global_load_b32 v18, %[v0], s[16:17] offset:256\n\t"
      "global_load_b32 v19, %[v0], s[16:17] offset:384\n\t"
      "global_load_b32 v20, %[v0], s[16:17] offset:512\n\t"
      "global_load_b32 v21, %[v0], s[16:17] offset:640\n\t"
      "global_load_b32 v22, %[v0], s[16:17] offset:768\n\t"
      "global_load_b32 v23, %[v0], s[16:17] offset:896\n\t"
      "global_load_b32 v24, %[v0], s[16:17] offset:1024\n\t"
      "global_load_b32 v25, %[v0], s[16:17] offset:1152\n\t"
      "global_load_b32 v26, %[v0], s[16:17] offset:1280\n\t"
      "global_load_b32 v27, %[v0], s[16:17] offset:1408\n\t"
      "global_load_b32 v28, %[v0], s[16:17] offset:1536\n\t"
      "global_load_b32 v29, %[v0], s[16:17] offset:1664\n\t"
      "global_load_b32 v30, %[v0], s[16:17] offset:1792\n\t"
      "global_load_b32 v31, %[v0], s[16:17] offset:1920\n\t"
      "global_load_b32 v32, %[v0], s[16:17] offset:2048\n\t"
      "global_load_b32 v33, %[v0], s[16:17] offset:2176\n\t"
      "global_load_b32 v34, %[v0], s[16:17] offset:2304\n\t"
      "global_load_b32 v35, %[v0], s[16:17] offset:2432\n\t"
      "global_load_b32 v36, %[v0], s[16:17] offset:2560\n\t"
      "global_load_b32 v37, %[v0], s[16:17] offset:2688\n\t"
      "global_load_b32 v38, %[v0], s[16:17] offset:2816\n\t"
      "global_load_b32 v39, %[v0], s[16:17] offset:2944\n\t"
      "global_load_b32 v40, %[v0], s[16:17] offset:3072\n\t"
      "global_load_b32 v41, %[v0], s[16:17] offset:3200\n\t"
      "global_load_b32 v42, %[v0], s[16:17] offset:3328\n\t"
      "global_load_b32 v43, %[v0], s[16:17] offset:3456\n\t"
      "global_load_b32 v44, %[v0], s[16:17] offset:3584\n\t"
      "global_load_b32 v45, %[v0], s[16:17] offset:3712\n\t"
      "global_load_b32 v46, %[v0], s[16:17] offset:3840\n\t"
      "global_load_b32 v47, %[v0], s[16:17] offset:3968\n\t"
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_add_i32 %[cnt], %[cnt], -1\n\t"
      "s_cmp_eq_u32 %[cnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_waitcnt vmcnt(0)\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], v16, v47\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk),
        [off] "+s"(off), [cnt] "+s"(cnt)
      : [blo] "s"(base_lo), [bhi] "s"(base_hi),
        [step] "s"(step), [rmask] "s"(eff_mask),
        [v0] "v"(voff0)
      : "s16", "s17", "scc", "memory", CLOBBER_V16_47);
  if (blockIdx.x == 0 && lane == 0) {
    wave_cycles[w] = delta_shader_cycles(t0, t1);
    wave_checksums[w] = chk;
  }
}

extern "C" __global__ void vmem_pipe_b64_nowait_kernel(
    uint64_t* wave_cycles, uint32_t* wave_checksums,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf; (void)role_mask; (void)param1;
  // 16 distinct global_load_b64 (2 lines each = 4096 B/iter) with zero s_waitcnt in loop.
  VMEM_LOOP_PROLOGUE(16u * 256u)
  const uint32_t voff0 = lane * 8u;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "s_mov_b32 s16, %[blo]\n\t"
      "s_mov_b32 s17, %[bhi]\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "global_load_b64 v[16:17], %[v0], s[16:17] offset:0\n\t"
      "global_load_b64 v[18:19], %[v0], s[16:17] offset:256\n\t"
      "global_load_b64 v[20:21], %[v0], s[16:17] offset:512\n\t"
      "global_load_b64 v[22:23], %[v0], s[16:17] offset:768\n\t"
      "global_load_b64 v[24:25], %[v0], s[16:17] offset:1024\n\t"
      "global_load_b64 v[26:27], %[v0], s[16:17] offset:1280\n\t"
      "global_load_b64 v[28:29], %[v0], s[16:17] offset:1536\n\t"
      "global_load_b64 v[30:31], %[v0], s[16:17] offset:1792\n\t"
      "global_load_b64 v[32:33], %[v0], s[16:17] offset:2048\n\t"
      "global_load_b64 v[34:35], %[v0], s[16:17] offset:2304\n\t"
      "global_load_b64 v[36:37], %[v0], s[16:17] offset:2560\n\t"
      "global_load_b64 v[38:39], %[v0], s[16:17] offset:2816\n\t"
      "global_load_b64 v[40:41], %[v0], s[16:17] offset:3072\n\t"
      "global_load_b64 v[42:43], %[v0], s[16:17] offset:3328\n\t"
      "global_load_b64 v[44:45], %[v0], s[16:17] offset:3584\n\t"
      "global_load_b64 v[46:47], %[v0], s[16:17] offset:3840\n\t"
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_add_i32 %[cnt], %[cnt], -1\n\t"
      "s_cmp_eq_u32 %[cnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_waitcnt vmcnt(0)\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], v16, v47\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk),
        [off] "+s"(off), [cnt] "+s"(cnt)
      : [blo] "s"(base_lo), [bhi] "s"(base_hi),
        [step] "s"(step), [rmask] "s"(eff_mask),
        [v0] "v"(voff0)
      : "s16", "s17", "scc", "memory", CLOBBER_V16_47);
  if (blockIdx.x == 0 && lane == 0) {
    wave_cycles[w] = delta_shader_cycles(t0, t1);
    wave_checksums[w] = chk;
  }
}

extern "C" __global__ void vmem_pipe_b128_same_nowait_kernel(
    uint64_t* wave_cycles, uint32_t* wave_checksums,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf; (void)role_mask; (void)param1;
  // 16 distinct global_load_b128 (each hits 1 128 B line, writes 4 VGPRs/lane).
  VMEM_LOOP_PROLOGUE(16u * 128u)
  const uint32_t voff0 = (lane & 7u) * 16u;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "s_mov_b32 s16, %[blo]\n\t"
      "s_mov_b32 s17, %[bhi]\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      S16_GLD128("v[16:19]", "v0", 0)
      S16_GLD128("v[20:23]", "v0", 128)
      S16_GLD128("v[24:27]", "v0", 256)
      S16_GLD128("v[28:31]", "v0", 384)
      S16_GLD128("v[32:35]", "v0", 512)
      S16_GLD128("v[36:39]", "v0", 640)
      S16_GLD128("v[40:43]", "v0", 768)
      S16_GLD128("v[44:47]", "v0", 896)
      S16_GLD128("v[48:51]", "v0", 1024)
      S16_GLD128("v[52:55]", "v0", 1152)
      S16_GLD128("v[56:59]", "v0", 1280)
      S16_GLD128("v[60:63]", "v0", 1408)
      S16_GLD128("v[64:67]", "v0", 1536)
      S16_GLD128("v[68:71]", "v0", 1664)
      S16_GLD128("v[72:75]", "v0", 1792)
      S16_GLD128("v[76:79]", "v0", 1920)
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_add_i32 %[cnt], %[cnt], -1\n\t"
      "s_cmp_eq_u32 %[cnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_waitcnt vmcnt(0)\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], v16, v79\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk),
        [off] "+s"(off), [cnt] "+s"(cnt)
      : [blo] "s"(base_lo), [bhi] "s"(base_hi),
        [step] "s"(step), [rmask] "s"(eff_mask),
        [v0] "v"(voff0)
      : "s16", "s17", "scc", "memory", CLOBBER_V16_47, CLOBBER_V48_79);
  if (blockIdx.x == 0 && lane == 0) {
    wave_cycles[w] = delta_shader_cycles(t0, t1);
    wave_checksums[w] = chk;
  }
}

extern "C" __global__ void vmem_pipe_st128_nowait_kernel(
    uint64_t* wave_cycles, uint32_t* wave_checksums,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)in_buf; (void)role_mask; (void)param1;
  const uint32_t w = wave_id();
  if (((active_mask >> w) & 1u) == 0u) return;
  const uint32_t lane = lane_id();
  const uint32_t rank = compact_rank(active_mask, w);
  const uint64_t wave_base = reinterpret_cast<uint64_t>(out_buf) +
      static_cast<uint64_t>(rank) * static_cast<uint64_t>(wave_stride_bytes);
  const uint32_t eff_mask = (param0 == 0u) ? 0xFFFFFFFFu : param0;
  const uint32_t step = step_bytes_for(16u * 512u, param0);
  const uint32_t base_lo = static_cast<uint32_t>(wave_base & 0xFFFFFFFFull);
  const uint32_t base_hi = static_cast<uint32_t>(wave_base >> 32);
  uint32_t off = 0u, cnt = repeat_groups;
  const uint32_t voff0 = lane * 16u;
  const uint32_t voff1 = lane * 16u + 4096u;
  uint32_t t0 = 0u, t1 = 0u;
  asm volatile(
      "v_mov_b32 v16, 0x3f800000\n\t"
      "v_mov_b32 v17, 0x3f800000\n\t"
      "v_mov_b32 v18, 0x3f800000\n\t"
      "v_mov_b32 v19, 0x3f800000\n\t"
      "s_mov_b32 s16, %[blo]\n\t"
      "s_mov_b32 s17, %[bhi]\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:0\n\t"
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:512\n\t"
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:1024\n\t"
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:1536\n\t"
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:2048\n\t"
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:2560\n\t"
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:3072\n\t"
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:3584\n\t"
      "global_store_b128 %[v1], v[16:19], s[16:17] offset:0\n\t"
      "global_store_b128 %[v1], v[16:19], s[16:17] offset:512\n\t"
      "global_store_b128 %[v1], v[16:19], s[16:17] offset:1024\n\t"
      "global_store_b128 %[v1], v[16:19], s[16:17] offset:1536\n\t"
      "global_store_b128 %[v1], v[16:19], s[16:17] offset:2048\n\t"
      "global_store_b128 %[v1], v[16:19], s[16:17] offset:2560\n\t"
      "global_store_b128 %[v1], v[16:19], s[16:17] offset:3072\n\t"
      "global_store_b128 %[v1], v[16:19], s[16:17] offset:3584\n\t"
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_add_i32 %[cnt], %[cnt], -1\n\t"
      "s_cmp_eq_u32 %[cnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_waitcnt_vscnt null, 0\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1),
        [off] "+s"(off), [cnt] "+s"(cnt)
      : [blo] "s"(base_lo), [bhi] "s"(base_hi),
        [step] "s"(step), [rmask] "s"(eff_mask),
        [v0] "v"(voff0), [v1] "v"(voff1)
      : "s16", "s17", "scc", "memory", "v16", "v17", "v18", "v19");
  if (blockIdx.x == 0 && lane == 0) {
    wave_cycles[w] = delta_shader_cycles(t0, t1);
    wave_checksums[w] = out_buf[rank * (wave_stride_bytes / 4u)];
  }
}

// ============================================================================
// Study 3: Clauses, VALU<->VMEM interlocks, and Burst VMEM + WMMA/VALU overlap
// ============================================================================

DEFINE_BURST_B128_LE8(vmem_clause_b128_n8_kernel, 8,
    "s_clause 0x7\n\t"
    S16_GLD128("v[16:19]", "v0", 0)
    S16_GLD128("v[20:23]", "v0", 512)
    S16_GLD128("v[24:27]", "v0", 1024)
    S16_GLD128("v[28:31]", "v0", 1536)
    S16_GLD128("v[32:35]", "v0", 2048)
    S16_GLD128("v[36:39]", "v0", 2560)
    S16_GLD128("v[40:43]", "v0", 3072)
    S16_GLD128("v[44:47]", "v0", 3584), "v47")

extern "C" __global__ void vmem_interlock_valu_gld_kernel(
    uint64_t* wave_cycles, uint32_t* wave_checksums,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf; (void)role_mask; (void)param1;
  // 8x (independent v_add_f32 + global_load_b128) in a sustained loop to measure
  // whether VA_VDST blocks independent global_load_b128.
  VMEM_LOOP_PROLOGUE(8u * 512u)
  const uint32_t voff0 = lane * 16u;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "v_mov_b32 v80, 0\n\t"
      "v_mov_b32 v81, 0x3f800000\n\t"
      "s_mov_b32 s16, %[blo]\n\t"
      "s_mov_b32 s17, %[bhi]\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "v_add_f32 v80, v80, v81\n\t" S16_GLD128("v[16:19]", "v0", 0)
      "v_add_f32 v80, v80, v81\n\t" S16_GLD128("v[20:23]", "v0", 512)
      "v_add_f32 v80, v80, v81\n\t" S16_GLD128("v[24:27]", "v0", 1024)
      "v_add_f32 v80, v80, v81\n\t" S16_GLD128("v[28:31]", "v0", 1536)
      "v_add_f32 v80, v80, v81\n\t" S16_GLD128("v[32:35]", "v0", 2048)
      "v_add_f32 v80, v80, v81\n\t" S16_GLD128("v[36:39]", "v0", 2560)
      "v_add_f32 v80, v80, v81\n\t" S16_GLD128("v[40:43]", "v0", 3072)
      "v_add_f32 v80, v80, v81\n\t" S16_GLD128("v[44:47]", "v0", 3584)
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_add_i32 %[cnt], %[cnt], -1\n\t"
      "s_cmp_eq_u32 %[cnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_waitcnt vmcnt(0)\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], v16, v47\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk),
        [off] "+s"(off), [cnt] "+s"(cnt)
      : [blo] "s"(base_lo), [bhi] "s"(base_hi),
        [step] "s"(step), [rmask] "s"(eff_mask),
        [v0] "v"(voff0)
      : "s16", "s17", "scc", "memory", CLOBBER_V16_47, "v80", "v81");
  if (blockIdx.x == 0 && lane == 0) {
    wave_cycles[w] = delta_shader_cycles(t0, t1);
    wave_checksums[w] = chk;
  }
}

extern "C" __global__ void vmem_interlock_gld_valu_war_kernel(
    uint64_t* wave_cycles, uint32_t* wave_checksums,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf; (void)role_mask; (void)param1;
  // global_load_b128 followed immediately by v_add_nc_u32 overwriting the address VGPR
  // to measure VM_VSRC WAR holdoff (single load + vmcnt(0)).
  VMEM_LOOP_PROLOGUE(512u)
  uint32_t voff0 = lane * 16u;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "s_mov_b32 s16, %[blo]\n\t"
      "s_mov_b32 s17, %[bhi]\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "global_load_b128 v[16:19], %[v0], s[16:17] offset:0\n\t"
      "v_add_nc_u32 %[v0], 0, %[v0]\n\t"
      "s_waitcnt vmcnt(0)\n\t"
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_add_i32 %[cnt], %[cnt], -1\n\t"
      "s_cmp_eq_u32 %[cnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], v16, v19\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk),
        [off] "+s"(off), [cnt] "+s"(cnt), [v0] "+v"(voff0)
      : [blo] "s"(base_lo), [bhi] "s"(base_hi),
        [step] "s"(step), [rmask] "s"(eff_mask)
      : "s16", "s17", "scc", "memory", "v16", "v17", "v18", "v19");
  if (blockIdx.x == 0 && lane == 0) {
    wave_cycles[w] = delta_shader_cycles(t0, t1);
    wave_checksums[w] = chk;
  }
}

extern "C" __global__ void vmem_overlap_b128_n4_wmma_kernel(
    uint64_t* wave_cycles, uint32_t* wave_checksums,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf;
  const uint32_t w = wave_id();
  if (((active_mask >> w) & 1u) == 0u) return;
  const uint32_t lane = lane_id();
  const bool is_loader = (((role_mask >> w) & 1u) != 0u);
  const uint32_t mult = (param1 == 0u) ? 1u : param1;

  if (is_loader) {
    const uint32_t rank = compact_rank(active_mask & role_mask, w);
    const uint64_t wave_base = reinterpret_cast<uint64_t>(in_buf) +
        static_cast<uint64_t>(rank) * static_cast<uint64_t>(wave_stride_bytes);
    const uint32_t eff_mask = (param0 == 0u) ? 0xFFFFFFFFu : param0;
    const uint32_t step = step_bytes_for(4u * 512u, param0);
    const uint32_t base_lo = static_cast<uint32_t>(wave_base & 0xFFFFFFFFull);
    const uint32_t base_hi = static_cast<uint32_t>(wave_base >> 32);
    uint32_t off = 0u, cnt = repeat_groups * mult;
    const uint32_t voff0 = lane * 16u;
    uint32_t t0 = 0u, t1 = 0u, chk = 0u;
    asm volatile(
        "s_mov_b32 s16, %[blo]\n\t"
        "s_mov_b32 s17, %[bhi]\n\t"
        "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
        "1:\n\t"
        S16_GLD128("v[16:19]", "v0", 0)
        S16_GLD128("v[20:23]", "v0", 512)
        S16_GLD128("v[24:27]", "v0", 1024)
        S16_GLD128("v[28:31]", "v0", 1536)
        "s_waitcnt vmcnt(0)\n\t"
        "s_add_u32 %[off], %[off], %[step]\n\t"
        "s_and_b32 %[off], %[off], %[rmask]\n\t"
        "s_add_u32 s16, %[blo], %[off]\n\t"
        "s_addc_u32 s17, %[bhi], 0\n\t"
        "s_add_i32 %[cnt], %[cnt], -1\n\t"
        "s_cmp_eq_u32 %[cnt], 0\n\t"
        "s_cbranch_scc0 1b\n\t"
        "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
        "v_add_nc_u32 %[chk], v16, v31\n\t"
        : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk),
          [off] "+s"(off), [cnt] "+s"(cnt)
        : [blo] "s"(base_lo), [bhi] "s"(base_hi),
          [step] "s"(step), [rmask] "s"(eff_mask),
          [v0] "v"(voff0)
        : "s16", "s17", "scc", "memory", CLOBBER_V16_47);
    if (blockIdx.x == 0 && lane == 0) {
      wave_cycles[w] = delta_shader_cycles(t0, t1);
      wave_checksums[w] = chk;
    }
    return;
  }

  // WMMA wave: 4x C-reuse v_wmma_f32_16x16x16_f16 (A==B = 0x3c003c00 -> +16.0f per WMMA).
  uint32_t cnt = repeat_groups;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "v_mov_b32 v16, 0x3c003c00\n\t"
      "v_mov_b32 v17, 0x3c003c00\n\t"
      "v_mov_b32 v18, 0x3c003c00\n\t"
      "v_mov_b32 v19, 0x3c003c00\n\t"
      "v_mov_b32 v20, 0x3c003c00\n\t"
      "v_mov_b32 v21, 0x3c003c00\n\t"
      "v_mov_b32 v22, 0x3c003c00\n\t"
      "v_mov_b32 v23, 0x3c003c00\n\t"
      "v_mov_b32 v24, 0\n\t" "v_mov_b32 v25, 0\n\t"
      "v_mov_b32 v26, 0\n\t" "v_mov_b32 v27, 0\n\t"
      "v_mov_b32 v28, 0\n\t" "v_mov_b32 v29, 0\n\t"
      "v_mov_b32 v30, 0\n\t" "v_mov_b32 v31, 0\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "v_wmma_f32_16x16x16_f16 v[24:31], v[16:23], v[16:23], v[24:31]\n\t"
      "v_wmma_f32_16x16x16_f16 v[24:31], v[16:23], v[16:23], v[24:31]\n\t"
      "v_wmma_f32_16x16x16_f16 v[24:31], v[16:23], v[16:23], v[24:31]\n\t"
      "v_wmma_f32_16x16x16_f16 v[24:31], v[16:23], v[16:23], v[24:31]\n\t"
      "s_add_i32 %[cnt], %[cnt], -1\n\t"
      "s_cmp_eq_u32 %[cnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_mov_b32 %[chk], v24\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk), [cnt] "+s"(cnt)
      :
      : "scc", CLOBBER_V16_47);
  if (blockIdx.x == 0 && lane == 0) {
    wave_cycles[w] = delta_shader_cycles(t0, t1);
    wave_checksums[w] = chk;
  }
}

extern "C" __global__ void vmem_overlap_b128_pipe_k4_wmma_kernel(
    uint64_t* wave_cycles, uint32_t* wave_checksums,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf;
  const uint32_t w = wave_id();
  if (((active_mask >> w) & 1u) == 0u) return;
  const uint32_t lane = lane_id();
  const bool is_loader = (((role_mask >> w) & 1u) != 0u);
  const uint32_t mult = (param1 == 0u) ? 1u : param1;

  if (is_loader) {
    const uint32_t rank = compact_rank(active_mask & role_mask, w);
    const uint64_t wave_base = reinterpret_cast<uint64_t>(in_buf) +
        static_cast<uint64_t>(rank) * static_cast<uint64_t>(wave_stride_bytes);
    const uint32_t eff_mask = (param0 == 0u) ? 0xFFFFFFFFu : param0;
    const uint32_t step = step_bytes_for(8u * 512u, param0);
    const uint32_t base_lo = static_cast<uint32_t>(wave_base & 0xFFFFFFFFull);
    const uint32_t base_hi = static_cast<uint32_t>(wave_base >> 32);
    uint32_t off = 0u, cnt = repeat_groups * mult;
    const uint32_t voff0 = lane * 16u;
    uint32_t t0 = 0u, t1 = 0u, chk = 0u;
    asm volatile(
        "s_mov_b32 s16, %[blo]\n\t"
        "s_mov_b32 s17, %[bhi]\n\t"
        "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
        "1:\n\t"
        S16_GLD128("v[16:19]", "v0", 0)    "s_waitcnt vmcnt(4)\n\t"
        S16_GLD128("v[20:23]", "v0", 512)  "s_waitcnt vmcnt(4)\n\t"
        S16_GLD128("v[24:27]", "v0", 1024) "s_waitcnt vmcnt(4)\n\t"
        S16_GLD128("v[28:31]", "v0", 1536) "s_waitcnt vmcnt(4)\n\t"
        S16_GLD128("v[32:35]", "v0", 2048) "s_waitcnt vmcnt(4)\n\t"
        S16_GLD128("v[36:39]", "v0", 2560) "s_waitcnt vmcnt(4)\n\t"
        S16_GLD128("v[40:43]", "v0", 3072) "s_waitcnt vmcnt(4)\n\t"
        S16_GLD128("v[44:47]", "v0", 3584) "s_waitcnt vmcnt(4)\n\t"
        "s_add_u32 %[off], %[off], %[step]\n\t"
        "s_and_b32 %[off], %[off], %[rmask]\n\t"
        "s_add_u32 s16, %[blo], %[off]\n\t"
        "s_addc_u32 s17, %[bhi], 0\n\t"
        "s_add_i32 %[cnt], %[cnt], -1\n\t"
        "s_cmp_eq_u32 %[cnt], 0\n\t"
        "s_cbranch_scc0 1b\n\t"
        "s_waitcnt vmcnt(0)\n\t"
        "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
        "v_add_nc_u32 %[chk], v16, v47\n\t"
        : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk),
          [off] "+s"(off), [cnt] "+s"(cnt)
        : [blo] "s"(base_lo), [bhi] "s"(base_hi),
          [step] "s"(step), [rmask] "s"(eff_mask),
          [v0] "v"(voff0)
        : "s16", "s17", "scc", "memory", CLOBBER_V16_47);
    if (blockIdx.x == 0 && lane == 0) {
      wave_cycles[w] = delta_shader_cycles(t0, t1);
      wave_checksums[w] = chk;
    }
    return;
  }

  uint32_t cnt = repeat_groups;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "v_mov_b32 v16, 0x3c003c00\n\t"
      "v_mov_b32 v17, 0x3c003c00\n\t"
      "v_mov_b32 v18, 0x3c003c00\n\t"
      "v_mov_b32 v19, 0x3c003c00\n\t"
      "v_mov_b32 v20, 0x3c003c00\n\t"
      "v_mov_b32 v21, 0x3c003c00\n\t"
      "v_mov_b32 v22, 0x3c003c00\n\t"
      "v_mov_b32 v23, 0x3c003c00\n\t"
      "v_mov_b32 v24, 0\n\t" "v_mov_b32 v25, 0\n\t"
      "v_mov_b32 v26, 0\n\t" "v_mov_b32 v27, 0\n\t"
      "v_mov_b32 v28, 0\n\t" "v_mov_b32 v29, 0\n\t"
      "v_mov_b32 v30, 0\n\t" "v_mov_b32 v31, 0\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "v_wmma_f32_16x16x16_f16 v[24:31], v[16:23], v[16:23], v[24:31]\n\t"
      "v_wmma_f32_16x16x16_f16 v[24:31], v[16:23], v[16:23], v[24:31]\n\t"
      "v_wmma_f32_16x16x16_f16 v[24:31], v[16:23], v[16:23], v[24:31]\n\t"
      "v_wmma_f32_16x16x16_f16 v[24:31], v[16:23], v[16:23], v[24:31]\n\t"
      "s_add_i32 %[cnt], %[cnt], -1\n\t"
      "s_cmp_eq_u32 %[cnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_mov_b32 %[chk], v24\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk), [cnt] "+s"(cnt)
      :
      : "scc", CLOBBER_V16_47);
  if (blockIdx.x == 0 && lane == 0) {
    wave_cycles[w] = delta_shader_cycles(t0, t1);
    wave_checksums[w] = chk;
  }
}

extern "C" __global__ void vmem_overlap_b128_nowait_valu_kernel(
    uint64_t* wave_cycles, uint32_t* wave_checksums,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t active_mask, uint32_t role_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf;
  const uint32_t w = wave_id();
  if (((active_mask >> w) & 1u) == 0u) return;
  const uint32_t lane = lane_id();
  const bool is_loader = (((role_mask >> w) & 1u) != 0u);
  const uint32_t mult = (param1 == 0u) ? 1u : param1;

  if (is_loader) {
    const uint32_t rank = compact_rank(active_mask & role_mask, w);
    const uint64_t wave_base = reinterpret_cast<uint64_t>(in_buf) +
        static_cast<uint64_t>(rank) * static_cast<uint64_t>(wave_stride_bytes);
    const uint32_t eff_mask = (param0 == 0u) ? 0xFFFFFFFFu : param0;
    const uint32_t step = step_bytes_for(8u * 512u, param0);
    const uint32_t base_lo = static_cast<uint32_t>(wave_base & 0xFFFFFFFFull);
    const uint32_t base_hi = static_cast<uint32_t>(wave_base >> 32);
    uint32_t off = 0u, cnt = repeat_groups * mult;
    const uint32_t voff0 = lane * 16u;
    uint32_t t0 = 0u, t1 = 0u, chk = 0u;
    asm volatile(
        "s_mov_b32 s16, %[blo]\n\t"
        "s_mov_b32 s17, %[bhi]\n\t"
        "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
        "1:\n\t"
        S16_GLD128("v[16:19]", "v0", 0)
        S16_GLD128("v[20:23]", "v0", 512)
        S16_GLD128("v[24:27]", "v0", 1024)
        S16_GLD128("v[28:31]", "v0", 1536)
        S16_GLD128("v[32:35]", "v0", 2048)
        S16_GLD128("v[36:39]", "v0", 2560)
        S16_GLD128("v[40:43]", "v0", 3072)
        S16_GLD128("v[44:47]", "v0", 3584)
        "s_add_u32 %[off], %[off], %[step]\n\t"
        "s_and_b32 %[off], %[off], %[rmask]\n\t"
        "s_add_u32 s16, %[blo], %[off]\n\t"
        "s_addc_u32 s17, %[bhi], 0\n\t"
        "s_add_i32 %[cnt], %[cnt], -1\n\t"
        "s_cmp_eq_u32 %[cnt], 0\n\t"
        "s_cbranch_scc0 1b\n\t"
        "s_waitcnt vmcnt(0)\n\t"
        "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
        "v_add_nc_u32 %[chk], v16, v47\n\t"
        : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk),
          [off] "+s"(off), [cnt] "+s"(cnt)
        : [blo] "s"(base_lo), [bhi] "s"(base_hi),
          [step] "s"(step), [rmask] "s"(eff_mask),
          [v0] "v"(voff0)
        : "s16", "s17", "scc", "memory", CLOBBER_V16_47);
    if (blockIdx.x == 0 && lane == 0) {
      wave_cycles[w] = delta_shader_cycles(t0, t1);
      wave_checksums[w] = chk;
    }
    return;
  }

  // Pure VALU wave: 16 independent v_add_f32 per iter.
  uint32_t cnt = repeat_groups;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "v_mov_b32 v16, 0\n\t" "v_mov_b32 v17, 0\n\t"
      "v_mov_b32 v18, 0\n\t" "v_mov_b32 v19, 0\n\t"
      "v_mov_b32 v20, 0x3f800000\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "v_add_f32 v16, v16, v20\n\t" "v_add_f32 v17, v17, v20\n\t"
      "v_add_f32 v18, v18, v20\n\t" "v_add_f32 v19, v19, v20\n\t"
      "v_add_f32 v16, v16, v20\n\t" "v_add_f32 v17, v17, v20\n\t"
      "v_add_f32 v18, v18, v20\n\t" "v_add_f32 v19, v19, v20\n\t"
      "v_add_f32 v16, v16, v20\n\t" "v_add_f32 v17, v17, v20\n\t"
      "v_add_f32 v18, v18, v20\n\t" "v_add_f32 v19, v19, v20\n\t"
      "v_add_f32 v16, v16, v20\n\t" "v_add_f32 v17, v17, v20\n\t"
      "v_add_f32 v18, v18, v20\n\t" "v_add_f32 v19, v19, v20\n\t"
      "s_add_i32 %[cnt], %[cnt], -1\n\t"
      "s_cmp_eq_u32 %[cnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_mov_b32 %[chk], v16\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk), [cnt] "+s"(cnt)
      :
      : "scc", "v16", "v17", "v18", "v19", "v20");
  if (blockIdx.x == 0 && lane == 0) {
    wave_cycles[w] = delta_shader_cycles(t0, t1);
    wave_checksums[w] = chk;
  }
}

using KernelFn = void (*)(uint64_t*, uint32_t*, const uint32_t*, uint32_t*,
                          uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

struct KernelEntry {
  const char* name;
  KernelFn fn;
  uint32_t iter_bytes;
  bool is_store;
  bool is_overlap;
  bool overlap_wmma;
};

const KernelEntry kKernels[] = {
    {"vmem_burst_b128_n1_kernel", vmem_burst_b128_n1_kernel, 1u * 512u, false, false, false},
    {"vmem_burst_b128_n2_kernel", vmem_burst_b128_n2_kernel, 2u * 512u, false, false, false},
    {"vmem_burst_b128_n4_kernel", vmem_burst_b128_n4_kernel, 4u * 512u, false, false, false},
    {"vmem_burst_b128_n6_kernel", vmem_burst_b128_n6_kernel, 6u * 512u, false, false, false},
    {"vmem_burst_b128_n8_kernel", vmem_burst_b128_n8_kernel, 8u * 512u, false, false, false},
    {"vmem_burst_b128_n12_kernel", vmem_burst_b128_n12_kernel, 12u * 512u, false, false, false},
    {"vmem_burst_b128_n16_kernel", vmem_burst_b128_n16_kernel, 16u * 512u, false, false, false},
    {"vmem_burst_b128_n24_kernel", vmem_burst_b128_n24_kernel, 24u * 512u, false, false, false},
    {"vmem_width_b32_contig_n8_kernel", vmem_width_b32_contig_n8_kernel, 8u * 128u, false, false, false},
    {"vmem_width_b64_contig_n8_kernel", vmem_width_b64_contig_n8_kernel, 8u * 256u, false, false, false},
    {"vmem_width_b128_same_n8_kernel", vmem_width_b128_same_n8_kernel, 8u * 128u, false, false, false},
    {"vmem_width_b32_stride128_n8_kernel", vmem_width_b32_stride128_n8_kernel, 4096u, false, false, false},
    {"vmem_width_st128_contig_n8_kernel", vmem_width_st128_contig_n8_kernel, 8u * 512u, true, false, false},
    {"vmem_pipe_b128_k0_kernel", vmem_pipe_b128_k0_kernel, 16u * 512u, false, false, false},
    {"vmem_pipe_b128_k1_kernel", vmem_pipe_b128_k1_kernel, 16u * 512u, false, false, false},
    {"vmem_pipe_b128_k2_kernel", vmem_pipe_b128_k2_kernel, 16u * 512u, false, false, false},
    {"vmem_pipe_b128_k4_kernel", vmem_pipe_b128_k4_kernel, 16u * 512u, false, false, false},
    {"vmem_pipe_b128_k6_kernel", vmem_pipe_b128_k6_kernel, 16u * 512u, false, false, false},
    {"vmem_pipe_b128_k8_kernel", vmem_pipe_b128_k8_kernel, 16u * 512u, false, false, false},
    {"vmem_pipe_b128_k12_kernel", vmem_pipe_b128_k12_kernel, 16u * 512u, false, false, false},
    {"vmem_pipe_b128_k15_kernel", vmem_pipe_b128_k15_kernel, 16u * 512u, false, false, false},
    {"vmem_pipe_b128_k24_kernel", vmem_pipe_b128_k24_kernel, 16u * 512u, false, false, false},
    {"vmem_pipe_b128_nowait_kernel", vmem_pipe_b128_nowait_kernel, 16u * 512u, false, false, false},
    {"vmem_pipe_b128_nowait_samedst_kernel", vmem_pipe_b128_nowait_samedst_kernel, 16u * 512u, false, false, false},
    {"vmem_pipe_b32_nowait_kernel", vmem_pipe_b32_nowait_kernel, 32u * 128u, false, false, false},
    {"vmem_pipe_b64_nowait_kernel", vmem_pipe_b64_nowait_kernel, 16u * 256u, false, false, false},
    {"vmem_pipe_b128_same_nowait_kernel", vmem_pipe_b128_same_nowait_kernel, 16u * 128u, false, false, false},
    {"vmem_pipe_st128_nowait_kernel", vmem_pipe_st128_nowait_kernel, 16u * 512u, true, false, false},
    {"vmem_clause_b128_n8_kernel", vmem_clause_b128_n8_kernel, 8u * 512u, false, false, false},
    {"vmem_interlock_valu_gld_kernel", vmem_interlock_valu_gld_kernel, 8u * 512u, false, false, false},
    {"vmem_interlock_gld_valu_war_kernel", vmem_interlock_gld_valu_war_kernel, 512u, false, false, false},
    {"vmem_overlap_b128_n4_wmma_kernel", vmem_overlap_b128_n4_wmma_kernel, 4u * 512u, false, true, true},
    {"vmem_overlap_b128_pipe_k4_wmma_kernel", vmem_overlap_b128_pipe_k4_wmma_kernel, 8u * 512u, false, true, true},
    {"vmem_overlap_b128_nowait_valu_kernel", vmem_overlap_b128_nowait_valu_kernel, 8u * 512u, false, true, false},
};

void check_hip(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    std::fprintf(stderr, "HIP error %s: %s\n", what, hipGetErrorString(err));
    std::exit(1);
  }
}

uint32_t expected_checksum(const KernelEntry& e, uint32_t repeat, bool is_peer_loader) {
  if (e.is_store) return kFillWord;
  if (e.is_overlap && !is_peer_loader) {
    float v = e.overlap_wmma ? (static_cast<float>(repeat) * 64.0f)
                             : (static_cast<float>(repeat) * 4.0f);
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
  }
  return kFillWord + kFillWord;
}

uint32_t compute_wave_stride(uint32_t iter_bytes, uint32_t repeat, uint32_t param0, uint32_t param1) {
  uint32_t mult = (param1 == 0u) ? 1u : param1;
  uint32_t need = (param0 == 0u)
      ? (iter_bytes * repeat * mult)
      : std::max(param0 + 1u, iter_bytes);
  // Align to 4096 B.
  return (need + 4095u) & ~4095u;
}

}  // namespace

int main(int argc, char** argv) {
  std::string kernel_name = "vmem_burst_b128_n8_kernel";
  uint32_t grid_x = 1;
  uint32_t wg_x = 256;
  uint32_t repeat_groups = 64;
  uint32_t active_mask = 0x1;
  uint32_t role_mask = 0x0;
  uint32_t param0 = 0;
  uint32_t param1 = 0;
  uint32_t warmup = 2;
  uint32_t iters = 1;
  bool verify = true;

  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    auto next_u32 = [&]() -> uint32_t {
      if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", arg.c_str()); std::exit(2); }
      return static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
    };
    if (arg == "--kernel") {
      if (i + 1 >= argc) std::exit(2);
      kernel_name = argv[++i];
    } else if (arg == "--grid-x") { grid_x = next_u32();
    } else if (arg == "--wg-x") { wg_x = next_u32();
    } else if (arg == "--repeat-groups") { repeat_groups = next_u32();
    } else if (arg == "--mask") { active_mask = next_u32();
    } else if (arg == "--role") { role_mask = next_u32();
    } else if (arg == "--param0") { param0 = next_u32();
    } else if (arg == "--param1") { param1 = next_u32();
    } else if (arg == "--warmup") { warmup = next_u32();
    } else if (arg == "--iters") { iters = next_u32();
    } else if (arg == "--no-verify") { verify = false;
    } else if (arg == "--list") {
      for (const auto& k : kKernels) std::printf("%s\n", k.name);
      return 0;
    } else {
      std::fprintf(stderr, "unknown arg: %s\n", arg.c_str());
      return 2;
    }
  }

  const KernelEntry* entry = nullptr;
  for (const auto& k : kKernels) {
    if (kernel_name == k.name) { entry = &k; break; }
  }
  if (!entry) {
    std::fprintf(stderr, "unknown kernel: %s\n", kernel_name.c_str());
    return 2;
  }

  uint32_t waves = wg_x / kWaveSize;
  uint32_t loader_mask = entry->is_overlap ? (active_mask & role_mask) : active_mask;
  uint32_t num_slots = (loader_mask == 0u) ? 1u : (32u - static_cast<uint32_t>(__builtin_clz(loader_mask)));
  uint32_t wave_stride = compute_wave_stride(entry->iter_bytes, repeat_groups, param0,
                                             entry->is_overlap ? param1 : 0u);
  size_t buf_bytes = std::max<size_t>(4096u, static_cast<size_t>(num_slots) * wave_stride);

  std::vector<uint32_t> h_in(buf_bytes / 4u, kFillWord);
  uint32_t* d_in = nullptr;
  uint32_t* d_out = nullptr;
  uint64_t* d_cyc = nullptr;
  uint32_t* d_chk = nullptr;
  check_hip(hipMalloc(&d_in, buf_bytes), "hipMalloc d_in");
  check_hip(hipMalloc(&d_out, buf_bytes), "hipMalloc d_out");
  check_hip(hipMalloc(&d_cyc, kMaxWaves * sizeof(uint64_t)), "hipMalloc d_cyc");
  check_hip(hipMalloc(&d_chk, kMaxWaves * sizeof(uint32_t)), "hipMalloc d_chk");
  check_hip(hipMemcpy(d_in, h_in.data(), buf_bytes, hipMemcpyHostToDevice), "H2D in");
  check_hip(hipMemset(d_out, 0, buf_bytes), "memset out");
  check_hip(hipMemset(d_cyc, 0, kMaxWaves * sizeof(uint64_t)), "memset cyc");
  check_hip(hipMemset(d_chk, 0, kMaxWaves * sizeof(uint32_t)), "memset chk");

  auto launch = [&]() {
    hipLaunchKernelGGL(entry->fn, dim3(grid_x), dim3(wg_x), 0, 0,
                       d_cyc, d_chk, d_in, d_out,
                       repeat_groups, active_mask, role_mask,
                       param0, param1, wave_stride);
  };

  for (uint32_t i = 0; i < warmup; ++i) {
    launch();
    check_hip(hipDeviceSynchronize(), "warmup sync");
  }
  for (uint32_t i = 0; i < iters; ++i) {
    launch();
    check_hip(hipDeviceSynchronize(), "timed sync");
  }

  std::vector<uint64_t> h_cyc(kMaxWaves, 0);
  std::vector<uint32_t> h_chk(kMaxWaves, 0);
  check_hip(hipMemcpy(h_cyc.data(), d_cyc, kMaxWaves * sizeof(uint64_t), hipMemcpyDeviceToHost), "D2H cyc");
  check_hip(hipMemcpy(h_chk.data(), d_chk, kMaxWaves * sizeof(uint32_t), hipMemcpyDeviceToHost), "D2H chk");

  std::printf("vmem_burst_port_probe: kernel=%s grid=(%u,1,1) block=(%u,1,1) repeat=%u mask=0x%x role=0x%x param0=0x%x param1=%u stride=%u buf=%zuB\n",
              entry->name, grid_x, wg_x, repeat_groups, active_mask, role_mask, param0, param1, wave_stride, buf_bytes);
  for (uint32_t w = 0; w < waves; ++w) {
    if (((active_mask >> w) & 1u) == 0u) continue;
    std::printf("wave%u: timer_cycles=%llu checksum=0x%x\n",
                w, static_cast<unsigned long long>(h_cyc[w]), h_chk[w]);
    if (verify) {
      bool is_loader = (((role_mask >> w) & 1u) != 0u);
      uint32_t want = expected_checksum(*entry, repeat_groups, is_loader);
      if (h_chk[w] != want) {
        std::fprintf(stderr, "ERROR wave %u checksum mismatch: got 0x%x want 0x%x\n",
                     w, h_chk[w], want);
        return 1;
      }
    }
  }

  check_hip(hipFree(d_in), "free in");
  check_hip(hipFree(d_out), "free out");
  check_hip(hipFree(d_cyc), "free cyc");
  check_hip(hipFree(d_chk), "free chk");
  return 0;
}
