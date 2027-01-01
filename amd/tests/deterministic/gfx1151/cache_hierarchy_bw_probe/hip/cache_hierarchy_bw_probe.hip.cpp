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
  return __builtin_amdgcn_readfirstlane(threadIdx.x / kWaveSize);
}

__device__ __forceinline__ uint32_t get_hw_id1() {
  uint32_t v = 0;
  asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)" : "=s"(v));
  return v;
}

__device__ __forceinline__ uint64_t delta_shader_cycles(uint32_t t0, uint32_t t1) {
  return static_cast<uint64_t>((t1 - t0) & 0xFFFFFu);
}

__device__ __forceinline__ void record_hwid(uint32_t* block_hwids, uint32_t w, uint32_t lane) {
  if (w == 0u && lane == 0u) {
    block_hwids[blockIdx.x] = get_hw_id1();
  }
}

__device__ __forceinline__ void record_wave_result(
    uint64_t* block_cycles, uint32_t* block_checksums,
    uint32_t w, uint32_t lane, uint32_t t0, uint32_t t1, uint32_t chk) {
  if (lane == 0u) {
    const uint32_t idx = blockIdx.x * kMaxWaves + w;
    block_cycles[idx] = delta_shader_cycles(t0, t1);
    block_checksums[idx] = chk;
  }
}

__device__ __forceinline__ uint32_t sa_index_from_hwid1(uint32_t hwid1) {
  // RDNA 3.5 HW_ID1: SA_ID=[16], SE_ID=[19:18] (4 Shader Arrays total: SE*2 + SA).
  const uint32_t sa = (hwid1 >> 16) & 0x1u;
  const uint32_t se = (hwid1 >> 18) & 0x3u;
  return (se * 2u + sa) & 0x3u;
}

}  // namespace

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

// ============================================================================
// Study 1: In-dispatch pointer chase (8 hops/group) with cache modifiers
// ============================================================================
#define DEFINE_PCHASE_KERNEL(NAME, MOD) \
extern "C" __global__ void NAME( \
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids, \
    const uint32_t* in_buf, uint32_t* out_buf, \
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask, \
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) { \
  (void)out_buf; (void)param0; (void)param1; (void)wave_stride_bytes; \
  const uint32_t w = wave_id(); \
  const uint32_t lane = lane_id(); \
  record_hwid(block_hwids, w, lane); \
  if (((active_mask >> w) & 1u) == 0u) return; \
  const uint64_t base = reinterpret_cast<uint64_t>(in_buf); \
  const uint32_t blo = static_cast<uint32_t>(base & 0xFFFFFFFFull); \
  const uint32_t bhi = static_cast<uint32_t>(base >> 32); \
  uint32_t t0 = 0u, t1 = 0u, cur = 0u; \
  uint32_t wcnt = warmup_groups; \
  uint32_t rcnt = repeat_groups; \
  asm volatile( \
      "s_mov_b32 s16, %[blo]\n\t" \
      "s_mov_b32 s17, %[bhi]\n\t" \
      "v_mov_b32 v16, 0\n\t" \
      "s_cmp_eq_u32 %[wcnt], 0\n\t" \
      "s_cbranch_scc1 2f\n\t" \
      "1:\n\t" \
      "global_load_b32 v17, v16, s[16:17]" MOD "\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "global_load_b32 v16, v17, s[16:17]" MOD "\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "global_load_b32 v17, v16, s[16:17]" MOD "\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "global_load_b32 v16, v17, s[16:17]" MOD "\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "global_load_b32 v17, v16, s[16:17]" MOD "\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "global_load_b32 v16, v17, s[16:17]" MOD "\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "global_load_b32 v17, v16, s[16:17]" MOD "\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "global_load_b32 v16, v17, s[16:17]" MOD "\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "s_add_i32 %[wcnt], %[wcnt], -1\n\t" \
      "s_cmp_eq_u32 %[wcnt], 0\n\t" \
      "s_cbranch_scc0 1b\n\t" \
      "2:\n\t" \
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t" \
      "3:\n\t" \
      "global_load_b32 v17, v16, s[16:17]" MOD "\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "global_load_b32 v16, v17, s[16:17]" MOD "\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "global_load_b32 v17, v16, s[16:17]" MOD "\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "global_load_b32 v16, v17, s[16:17]" MOD "\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "global_load_b32 v17, v16, s[16:17]" MOD "\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "global_load_b32 v16, v17, s[16:17]" MOD "\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "global_load_b32 v17, v16, s[16:17]" MOD "\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "global_load_b32 v16, v17, s[16:17]" MOD "\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t" \
      "s_cmp_eq_u32 %[rcnt], 0\n\t" \
      "s_cbranch_scc0 3b\n\t" \
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t" \
      "v_mov_b32 %[cur], v16\n\t" \
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [cur] "=&v"(cur), \
        [wcnt] "+s"(wcnt), [rcnt] "+s"(rcnt) \
      : [blo] "s"(blo), [bhi] "s"(bhi) \
      : "s16", "s17", "v16", "v17", "scc", "memory"); \
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, cur); \
}

DEFINE_PCHASE_KERNEL(ch_pchase_default_kernel, "")
DEFINE_PCHASE_KERNEL(ch_pchase_glc_kernel, " glc")
DEFINE_PCHASE_KERNEL(ch_pchase_slc_kernel, " slc")
DEFINE_PCHASE_KERNEL(ch_pchase_dlc_kernel, " dlc")
DEFINE_PCHASE_KERNEL(ch_pchase_glc_slc_kernel, " glc slc")
DEFINE_PCHASE_KERNEL(ch_pchase_glc_slc_dlc_kernel, " glc slc dlc")

// Scalar L0S pointer chase (8 hops/group).
extern "C" __global__ void ch_spchase_kernel(
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf; (void)param0; (void)param1; (void)wave_stride_bytes;
  const uint32_t w = wave_id();
  const uint32_t lane = lane_id();
  record_hwid(block_hwids, w, lane);
  if (((active_mask >> w) & 1u) == 0u) return;
  const uint64_t base = reinterpret_cast<uint64_t>(in_buf);
  const uint32_t blo = static_cast<uint32_t>(base & 0xFFFFFFFFull);
  const uint32_t bhi = static_cast<uint32_t>(base >> 32);
  uint32_t t0 = 0u, t1 = 0u, cur = 0u;
  uint32_t wcnt = warmup_groups;
  uint32_t rcnt = repeat_groups;
  #define SHOP \
      "s_add_u32 s18, %[blo], s20\n\t" \
      "s_addc_u32 s19, %[bhi], 0\n\t" \
      "s_load_b32 s20, s[18:19], 0x0\n\t" \
      "s_waitcnt lgkmcnt(0)\n\t"
  asm volatile(
      "s_mov_b32 s20, 0\n\t"
      "s_cmp_eq_u32 %[wcnt], 0\n\t"
      "s_cbranch_scc1 2f\n\t"
      "1:\n\t"
      SHOP SHOP SHOP SHOP SHOP SHOP SHOP SHOP
      "s_add_i32 %[wcnt], %[wcnt], -1\n\t"
      "s_cmp_eq_u32 %[wcnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "2:\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "3:\n\t"
      SHOP SHOP SHOP SHOP SHOP SHOP SHOP SHOP
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t"
      "s_cmp_eq_u32 %[rcnt], 0\n\t"
      "s_cbranch_scc0 3b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "s_mov_b32 %[cur], s20\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [cur] "=&s"(cur),
        [wcnt] "+s"(wcnt), [rcnt] "+s"(rcnt)
      : [blo] "s"(blo), [bhi] "s"(bhi)
      : "s18", "s19", "s20", "scc", "memory");
  #undef SHOP
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, cur);
}

// Standalone buffer_gl0_inv throughput/latency (16x/group).
extern "C" __global__ void ch_gl0_inv_standalone_kernel(
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)in_buf; (void)out_buf; (void)warmup_groups;
  (void)param0; (void)param1; (void)wave_stride_bytes;
  const uint32_t w = wave_id();
  const uint32_t lane = lane_id();
  record_hwid(block_hwids, w, lane);
  if (((active_mask >> w) & 1u) == 0u) return;
  uint32_t t0 = 0u, t1 = 0u;
  uint32_t rcnt = repeat_groups;
  asm volatile(
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "buffer_gl0_inv\n\t" "buffer_gl0_inv\n\t" "buffer_gl0_inv\n\t" "buffer_gl0_inv\n\t"
      "buffer_gl0_inv\n\t" "buffer_gl0_inv\n\t" "buffer_gl0_inv\n\t" "buffer_gl0_inv\n\t"
      "buffer_gl0_inv\n\t" "buffer_gl0_inv\n\t" "buffer_gl0_inv\n\t" "buffer_gl0_inv\n\t"
      "buffer_gl0_inv\n\t" "buffer_gl0_inv\n\t" "buffer_gl0_inv\n\t" "buffer_gl0_inv\n\t"
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t"
      "s_cmp_eq_u32 %[rcnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_waitcnt vmcnt(0)\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [rcnt] "+s"(rcnt)
      :
      : "scc", "memory");
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, kFillWord);
}

// Pointer chase warming into L0V, then invalidating L0V before every hop via buffer_gl0_inv.
extern "C" __global__ void ch_pchase_gl0_inv_kernel(
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf; (void)param0; (void)param1; (void)wave_stride_bytes;
  const uint32_t w = wave_id();
  const uint32_t lane = lane_id();
  record_hwid(block_hwids, w, lane);
  if (((active_mask >> w) & 1u) == 0u) return;
  const uint64_t base = reinterpret_cast<uint64_t>(in_buf);
  const uint32_t blo = static_cast<uint32_t>(base & 0xFFFFFFFFull);
  const uint32_t bhi = static_cast<uint32_t>(base >> 32);
  uint32_t t0 = 0u, t1 = 0u, cur = 0u;
  uint32_t wcnt = warmup_groups;
  uint32_t rcnt = repeat_groups;
  asm volatile(
      "s_mov_b32 s16, %[blo]\n\t"
      "s_mov_b32 s17, %[bhi]\n\t"
      "v_mov_b32 v16, 0\n\t"
      "s_cmp_eq_u32 %[wcnt], 0\n\t"
      "s_cbranch_scc1 2f\n\t"
      "1:\n\t"
      "global_load_b32 v17, v16, s[16:17]\n\t" "s_waitcnt vmcnt(0)\n\t"
      "global_load_b32 v16, v17, s[16:17]\n\t" "s_waitcnt vmcnt(0)\n\t"
      "global_load_b32 v17, v16, s[16:17]\n\t" "s_waitcnt vmcnt(0)\n\t"
      "global_load_b32 v16, v17, s[16:17]\n\t" "s_waitcnt vmcnt(0)\n\t"
      "global_load_b32 v17, v16, s[16:17]\n\t" "s_waitcnt vmcnt(0)\n\t"
      "global_load_b32 v16, v17, s[16:17]\n\t" "s_waitcnt vmcnt(0)\n\t"
      "global_load_b32 v17, v16, s[16:17]\n\t" "s_waitcnt vmcnt(0)\n\t"
      "global_load_b32 v16, v17, s[16:17]\n\t" "s_waitcnt vmcnt(0)\n\t"
      "s_add_i32 %[wcnt], %[wcnt], -1\n\t"
      "s_cmp_eq_u32 %[wcnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "2:\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "3:\n\t"
      "buffer_gl0_inv\n\t" "global_load_b32 v17, v16, s[16:17]\n\t" "s_waitcnt vmcnt(0)\n\t"
      "buffer_gl0_inv\n\t" "global_load_b32 v16, v17, s[16:17]\n\t" "s_waitcnt vmcnt(0)\n\t"
      "buffer_gl0_inv\n\t" "global_load_b32 v17, v16, s[16:17]\n\t" "s_waitcnt vmcnt(0)\n\t"
      "buffer_gl0_inv\n\t" "global_load_b32 v16, v17, s[16:17]\n\t" "s_waitcnt vmcnt(0)\n\t"
      "buffer_gl0_inv\n\t" "global_load_b32 v17, v16, s[16:17]\n\t" "s_waitcnt vmcnt(0)\n\t"
      "buffer_gl0_inv\n\t" "global_load_b32 v16, v17, s[16:17]\n\t" "s_waitcnt vmcnt(0)\n\t"
      "buffer_gl0_inv\n\t" "global_load_b32 v17, v16, s[16:17]\n\t" "s_waitcnt vmcnt(0)\n\t"
      "buffer_gl0_inv\n\t" "global_load_b32 v16, v17, s[16:17]\n\t" "s_waitcnt vmcnt(0)\n\t"
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t"
      "s_cmp_eq_u32 %[rcnt], 0\n\t"
      "s_cbranch_scc0 3b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_mov_b32 %[cur], v16\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [cur] "=&v"(cur),
        [wcnt] "+s"(wcnt), [rcnt] "+s"(rcnt)
      : [blo] "s"(blo), [bhi] "s"(bhi)
      : "s16", "s17", "v16", "v17", "scc", "memory");
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, cur);
}

// ============================================================================
// Study 2: Multi-WGP read bandwidth (16x global_load_b128/iter = 8192 B/wave/iter)
//   param0: ring_mask (power-of-2 minus 1, >= 8191; 0 => linear streaming)
//   param1: sharing mode
//     0 = disjoint per block (each block has wave_stride_bytes * waves region,
//         wrapped by ring_mask if param0 != 0)
//     1 = global shared ring [0 .. param0] across all blocks & waves
//     2 = per-SA shared ring (4 disjoint regions of size param0+1 indexed by
//         physical SE*2+SA from HW_ID1)
// ============================================================================
#define STREAM_GLD128_16(MOD) \
      "global_load_b128 v[16:19], %[v0], s[16:17] offset:0" MOD "\n\t" \
      "global_load_b128 v[20:23], %[v0], s[16:17] offset:512" MOD "\n\t" \
      "global_load_b128 v[24:27], %[v0], s[16:17] offset:1024" MOD "\n\t" \
      "global_load_b128 v[28:31], %[v0], s[16:17] offset:1536" MOD "\n\t" \
      "global_load_b128 v[32:35], %[v0], s[16:17] offset:2048" MOD "\n\t" \
      "global_load_b128 v[36:39], %[v0], s[16:17] offset:2560" MOD "\n\t" \
      "global_load_b128 v[40:43], %[v0], s[16:17] offset:3072" MOD "\n\t" \
      "global_load_b128 v[44:47], %[v0], s[16:17] offset:3584" MOD "\n\t" \
      "global_load_b128 v[48:51], %[v1], s[16:17] offset:0" MOD "\n\t" \
      "global_load_b128 v[52:55], %[v1], s[16:17] offset:512" MOD "\n\t" \
      "global_load_b128 v[56:59], %[v1], s[16:17] offset:1024" MOD "\n\t" \
      "global_load_b128 v[60:63], %[v1], s[16:17] offset:1536" MOD "\n\t" \
      "global_load_b128 v[64:67], %[v1], s[16:17] offset:2048" MOD "\n\t" \
      "global_load_b128 v[68:71], %[v1], s[16:17] offset:2560" MOD "\n\t" \
      "global_load_b128 v[72:75], %[v1], s[16:17] offset:3072" MOD "\n\t" \
      "global_load_b128 v[76:79], %[v1], s[16:17] offset:3584" MOD "\n\t"

#define DEFINE_STREAM_READ_B128(NAME, MOD) \
extern "C" __global__ void NAME( \
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids, \
    const uint32_t* in_buf, uint32_t* out_buf, \
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask, \
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) { \
  (void)out_buf; \
  const uint32_t w = wave_id(); \
  const uint32_t lane = lane_id(); \
  record_hwid(block_hwids, w, lane); \
  if (((active_mask >> w) & 1u) == 0u) return; \
  const uint32_t rmask = (param0 == 0u) ? 0xFFFFFFFFu : param0; \
  const uint32_t ring_bytes = (param0 == 0u) ? 0u : (param0 + 1u); \
  const uint32_t step = (param0 != 0u && ring_bytes <= 8192u) ? 0u : 8192u; \
  uint64_t region_base = reinterpret_cast<uint64_t>(in_buf); \
  uint32_t init_off = 0u; \
  if (param1 == 0u) { \
    const uint32_t waves_per_blk = blockDim.x / kWaveSize; \
    const uint64_t slot = static_cast<uint64_t>(blockIdx.x) * waves_per_blk + w; \
    region_base += slot * static_cast<uint64_t>(wave_stride_bytes); \
  } else if (param1 == 1u) { \
    init_off = ((blockIdx.x * 8u + w) * 8192u) & rmask; \
  } else { \
    const uint32_t sa_idx = sa_index_from_hwid1(get_hw_id1()); \
    region_base += static_cast<uint64_t>(sa_idx) * static_cast<uint64_t>(ring_bytes); \
    init_off = ((blockIdx.x * 8u + w) * 8192u) & rmask; \
  } \
  const uint32_t blo = static_cast<uint32_t>(region_base & 0xFFFFFFFFull); \
  const uint32_t bhi = static_cast<uint32_t>(region_base >> 32); \
  const uint32_t voff0 = lane * 16u; \
  const uint32_t voff1 = lane * 16u + 4096u; \
  uint32_t off = init_off; \
  uint32_t wcnt = warmup_groups; \
  uint32_t rcnt = repeat_groups; \
  uint32_t t0 = 0u, t1 = 0u, chk = 0u; \
  asm volatile( \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t" \
      "s_cmp_eq_u32 %[wcnt], 0\n\t" \
      "s_cbranch_scc1 2f\n\t" \
      "1:\n\t" \
      STREAM_GLD128_16(MOD) \
      "s_add_u32 %[off], %[off], %[step]\n\t" \
      "s_and_b32 %[off], %[off], %[rmask]\n\t" \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t" \
      "s_add_i32 %[wcnt], %[wcnt], -1\n\t" \
      "s_cmp_eq_u32 %[wcnt], 0\n\t" \
      "s_cbranch_scc0 1b\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "2:\n\t" \
      "s_mov_b32 %[off], %[init_off]\n\t" \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t" \
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t" \
      "3:\n\t" \
      STREAM_GLD128_16(MOD) \
      "s_add_u32 %[off], %[off], %[step]\n\t" \
      "s_and_b32 %[off], %[off], %[rmask]\n\t" \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t" \
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t" \
      "s_cmp_eq_u32 %[rcnt], 0\n\t" \
      "s_cbranch_scc0 3b\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t" \
      "v_add_nc_u32 %[chk], v16, v76\n\t" \
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk), \
        [off] "+s"(off), [wcnt] "+s"(wcnt), [rcnt] "+s"(rcnt) \
      : [blo] "s"(blo), [bhi] "s"(bhi), [init_off] "s"(init_off), \
        [step] "s"(step), [rmask] "s"(rmask), \
        [v0] "v"(voff0), [v1] "v"(voff1) \
      : "s16", "s17", "scc", "memory", CLOBBER_V16_47, CLOBBER_V48_79); \
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, chk); \
}

DEFINE_STREAM_READ_B128(ch_stream_read_b128_kernel, "")
DEFINE_STREAM_READ_B128(ch_stream_read_b128_glc_kernel, " glc")

// Study 2b: GL2 / L0V slice & set XOR hash stride probe.
// Issues 16 single-line global_load_b32 per group stepping by param0 (stride_bytes)
// modulo (param1 * param0), where param1 is N lines (power of 2, e.g. 16 or 32).
#define SLICE_LOAD_STEP(DST, MOD) \
      "global_load_b32 " DST ", v16, s[16:17]" MOD "\n\t" \
      "s_add_u32 %[off], %[off], %[stride]\n\t" \
      "s_and_b32 %[off], %[off], %[span_mask]\n\t" \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t"

#define DEFINE_SLICE_STRIDE(NAME, MOD) \
extern "C" __global__ void NAME( \
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids, \
    const uint32_t* in_buf, uint32_t* out_buf, \
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask, \
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) { \
  (void)out_buf; (void)wave_stride_bytes; \
  const uint32_t w = wave_id(); \
  const uint32_t lane = lane_id(); \
  record_hwid(block_hwids, w, lane); \
  if (((active_mask >> w) & 1u) == 0u) return; \
  const uint32_t stride = (param0 == 0u) ? 128u : param0; \
  const uint32_t nlines = (param1 == 0u) ? 16u : param1; \
  const uint32_t span_mask = nlines * stride - 1u; \
  const uint64_t base = reinterpret_cast<uint64_t>(in_buf); \
  const uint32_t blo = static_cast<uint32_t>(base & 0xFFFFFFFFull); \
  const uint32_t bhi = static_cast<uint32_t>(base >> 32); \
  const uint32_t init_off = ((blockIdx.x * 8u + w) * stride) & span_mask; \
  uint32_t off = init_off; \
  uint32_t wcnt = warmup_groups; \
  uint32_t rcnt = repeat_groups; \
  uint32_t t0 = 0u, t1 = 0u, chk = 0u; \
  asm volatile( \
      "v_mov_b32 v16, 0\n\t" \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t" \
      "s_cmp_eq_u32 %[wcnt], 0\n\t" \
      "s_cbranch_scc1 2f\n\t" \
      "1:\n\t" \
      SLICE_LOAD_STEP("v17", MOD) SLICE_LOAD_STEP("v18", MOD) \
      SLICE_LOAD_STEP("v19", MOD) SLICE_LOAD_STEP("v20", MOD) \
      SLICE_LOAD_STEP("v21", MOD) SLICE_LOAD_STEP("v22", MOD) \
      SLICE_LOAD_STEP("v23", MOD) SLICE_LOAD_STEP("v24", MOD) \
      SLICE_LOAD_STEP("v25", MOD) SLICE_LOAD_STEP("v26", MOD) \
      SLICE_LOAD_STEP("v27", MOD) SLICE_LOAD_STEP("v28", MOD) \
      SLICE_LOAD_STEP("v29", MOD) SLICE_LOAD_STEP("v30", MOD) \
      SLICE_LOAD_STEP("v31", MOD) SLICE_LOAD_STEP("v32", MOD) \
      "s_add_i32 %[wcnt], %[wcnt], -1\n\t" \
      "s_cmp_eq_u32 %[wcnt], 0\n\t" \
      "s_cbranch_scc0 1b\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "2:\n\t" \
      "s_mov_b32 %[off], %[init_off]\n\t" \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t" \
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t" \
      "3:\n\t" \
      SLICE_LOAD_STEP("v17", MOD) SLICE_LOAD_STEP("v18", MOD) \
      SLICE_LOAD_STEP("v19", MOD) SLICE_LOAD_STEP("v20", MOD) \
      SLICE_LOAD_STEP("v21", MOD) SLICE_LOAD_STEP("v22", MOD) \
      SLICE_LOAD_STEP("v23", MOD) SLICE_LOAD_STEP("v24", MOD) \
      SLICE_LOAD_STEP("v25", MOD) SLICE_LOAD_STEP("v26", MOD) \
      SLICE_LOAD_STEP("v27", MOD) SLICE_LOAD_STEP("v28", MOD) \
      SLICE_LOAD_STEP("v29", MOD) SLICE_LOAD_STEP("v30", MOD) \
      SLICE_LOAD_STEP("v31", MOD) SLICE_LOAD_STEP("v32", MOD) \
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t" \
      "s_cmp_eq_u32 %[rcnt], 0\n\t" \
      "s_cbranch_scc0 3b\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t" \
      "v_add_nc_u32 %[chk], v17, v32\n\t" \
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk), \
        [off] "+s"(off), [wcnt] "+s"(wcnt), [rcnt] "+s"(rcnt) \
      : [blo] "s"(blo), [bhi] "s"(bhi), [init_off] "s"(init_off), \
        [stride] "s"(stride), [span_mask] "s"(span_mask) \
      : "s16", "s17", "scc", "memory", CLOBBER_V16_47); \
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, chk); \
}

DEFINE_SLICE_STRIDE(ch_slice_stride_glc_kernel, " glc")
DEFINE_SLICE_STRIDE(ch_slice_stride_default_kernel, "")

// ============================================================================
// Study 3: Global stores (b128/b64/b32), vscnt(K), LDS store control, copy, scratch
// ============================================================================
#define STORE_B128_16_WAIT(WAIT_ASM) \
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:0\n\t" WAIT_ASM \
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:512\n\t" WAIT_ASM \
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:1024\n\t" WAIT_ASM \
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:1536\n\t" WAIT_ASM \
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:2048\n\t" WAIT_ASM \
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:2560\n\t" WAIT_ASM \
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:3072\n\t" WAIT_ASM \
      "global_store_b128 %[v0], v[16:19], s[16:17] offset:3584\n\t" WAIT_ASM \
      "global_store_b128 %[v1], v[16:19], s[16:17] offset:0\n\t" WAIT_ASM \
      "global_store_b128 %[v1], v[16:19], s[16:17] offset:512\n\t" WAIT_ASM \
      "global_store_b128 %[v1], v[16:19], s[16:17] offset:1024\n\t" WAIT_ASM \
      "global_store_b128 %[v1], v[16:19], s[16:17] offset:1536\n\t" WAIT_ASM \
      "global_store_b128 %[v1], v[16:19], s[16:17] offset:2048\n\t" WAIT_ASM \
      "global_store_b128 %[v1], v[16:19], s[16:17] offset:2560\n\t" WAIT_ASM \
      "global_store_b128 %[v1], v[16:19], s[16:17] offset:3072\n\t" WAIT_ASM \
      "global_store_b128 %[v1], v[16:19], s[16:17] offset:3584\n\t" WAIT_ASM

#define DEFINE_STORE_B128_KERNEL(NAME, WAIT_ASM) \
extern "C" __global__ void NAME( \
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids, \
    const uint32_t* in_buf, uint32_t* out_buf, \
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask, \
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) { \
  (void)in_buf; \
  const uint32_t w = wave_id(); \
  const uint32_t lane = lane_id(); \
  record_hwid(block_hwids, w, lane); \
  if (((active_mask >> w) & 1u) == 0u) return; \
  const uint32_t rmask = (param0 == 0u) ? 0xFFFFFFFFu : param0; \
  const uint32_t ring_bytes = (param0 == 0u) ? 0u : (param0 + 1u); \
  const uint32_t step = (param0 != 0u && ring_bytes <= 8192u) ? 0u : 8192u; \
  uint64_t region_base = reinterpret_cast<uint64_t>(out_buf); \
  uint32_t init_off = 0u; \
  if (param1 == 0u) { \
    const uint32_t waves_per_blk = blockDim.x / kWaveSize; \
    const uint64_t slot = static_cast<uint64_t>(blockIdx.x) * waves_per_blk + w; \
    region_base += slot * static_cast<uint64_t>(wave_stride_bytes); \
  } else { \
    init_off = ((blockIdx.x * 8u + w) * 8192u) & rmask; \
  } \
  const uint32_t blo = static_cast<uint32_t>(region_base & 0xFFFFFFFFull); \
  const uint32_t bhi = static_cast<uint32_t>(region_base >> 32); \
  const uint32_t voff0 = lane * 16u; \
  const uint32_t voff1 = lane * 16u + 4096u; \
  uint32_t off = init_off; \
  uint32_t wcnt = warmup_groups; \
  uint32_t rcnt = repeat_groups; \
  uint32_t t0 = 0u, t1 = 0u; \
  asm volatile( \
      "v_mov_b32 v16, 0x3f800000\n\t" \
      "v_mov_b32 v17, 0x3f800000\n\t" \
      "v_mov_b32 v18, 0x3f800000\n\t" \
      "v_mov_b32 v19, 0x3f800000\n\t" \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t" \
      "s_cmp_eq_u32 %[wcnt], 0\n\t" \
      "s_cbranch_scc1 2f\n\t" \
      "1:\n\t" \
      STORE_B128_16_WAIT("") \
      "s_add_u32 %[off], %[off], %[step]\n\t" \
      "s_and_b32 %[off], %[off], %[rmask]\n\t" \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t" \
      "s_add_i32 %[wcnt], %[wcnt], -1\n\t" \
      "s_cmp_eq_u32 %[wcnt], 0\n\t" \
      "s_cbranch_scc0 1b\n\t" \
      "s_waitcnt_vscnt null, 0\n\t" \
      "2:\n\t" \
      "s_mov_b32 %[off], %[init_off]\n\t" \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t" \
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t" \
      "3:\n\t" \
      STORE_B128_16_WAIT(WAIT_ASM) \
      "s_add_u32 %[off], %[off], %[step]\n\t" \
      "s_and_b32 %[off], %[off], %[rmask]\n\t" \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t" \
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t" \
      "s_cmp_eq_u32 %[rcnt], 0\n\t" \
      "s_cbranch_scc0 3b\n\t" \
      "s_waitcnt_vscnt null, 0\n\t" \
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t" \
      : [t0] "=&s"(t0), [t1] "=&s"(t1), \
        [off] "+s"(off), [wcnt] "+s"(wcnt), [rcnt] "+s"(rcnt) \
      : [blo] "s"(blo), [bhi] "s"(bhi), [init_off] "s"(init_off), \
        [step] "s"(step), [rmask] "s"(rmask), \
        [v0] "v"(voff0), [v1] "v"(voff1) \
      : "s16", "s17", "v16", "v17", "v18", "v19", "scc", "memory"); \
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, kFillWord); \
}

DEFINE_STORE_B128_KERNEL(ch_store_b128_vscnt0_kernel, "s_waitcnt_vscnt null, 0\n\t")
DEFINE_STORE_B128_KERNEL(ch_store_b128_vscnt2_kernel, "s_waitcnt_vscnt null, 2\n\t")
DEFINE_STORE_B128_KERNEL(ch_store_b128_vscnt4_kernel, "s_waitcnt_vscnt null, 4\n\t")
DEFINE_STORE_B128_KERNEL(ch_store_b128_vscnt8_kernel, "s_waitcnt_vscnt null, 8\n\t")
DEFINE_STORE_B128_KERNEL(ch_store_b128_nowait_kernel, "")

// Store width variants (b64, b32) + LDS store control for SQ_VMEM_BUS_STALL sub-counters.
extern "C" __global__ void ch_store_b64_nowait_kernel(
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)in_buf; (void)warmup_groups; (void)param1;
  const uint32_t w = wave_id();
  const uint32_t lane = lane_id();
  record_hwid(block_hwids, w, lane);
  if (((active_mask >> w) & 1u) == 0u) return;
  const uint32_t rmask = (param0 == 0u) ? 0xFFFFFFFFu : param0;
  const uint32_t step = (param0 != 0u && (param0 + 1u) <= 4096u) ? 0u : 4096u;
  const uint32_t waves_per_blk = blockDim.x / kWaveSize;
  const uint64_t base = reinterpret_cast<uint64_t>(out_buf) +
      (static_cast<uint64_t>(blockIdx.x) * waves_per_blk + w) * wave_stride_bytes;
  const uint32_t blo = static_cast<uint32_t>(base & 0xFFFFFFFFull);
  const uint32_t bhi = static_cast<uint32_t>(base >> 32);
  const uint32_t voff0 = lane * 8u;
  uint32_t off = 0u, rcnt = repeat_groups, t0 = 0u, t1 = 0u;
  asm volatile(
      "v_mov_b32 v16, 0x3f800000\n\t"
      "v_mov_b32 v17, 0x3f800000\n\t"
      "s_mov_b32 s16, %[blo]\n\t"
      "s_mov_b32 s17, %[bhi]\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "global_store_b64 %[v0], v[16:17], s[16:17] offset:0\n\t"
      "global_store_b64 %[v0], v[16:17], s[16:17] offset:256\n\t"
      "global_store_b64 %[v0], v[16:17], s[16:17] offset:512\n\t"
      "global_store_b64 %[v0], v[16:17], s[16:17] offset:768\n\t"
      "global_store_b64 %[v0], v[16:17], s[16:17] offset:1024\n\t"
      "global_store_b64 %[v0], v[16:17], s[16:17] offset:1280\n\t"
      "global_store_b64 %[v0], v[16:17], s[16:17] offset:1536\n\t"
      "global_store_b64 %[v0], v[16:17], s[16:17] offset:1792\n\t"
      "global_store_b64 %[v0], v[16:17], s[16:17] offset:2048\n\t"
      "global_store_b64 %[v0], v[16:17], s[16:17] offset:2304\n\t"
      "global_store_b64 %[v0], v[16:17], s[16:17] offset:2560\n\t"
      "global_store_b64 %[v0], v[16:17], s[16:17] offset:2816\n\t"
      "global_store_b64 %[v0], v[16:17], s[16:17] offset:3072\n\t"
      "global_store_b64 %[v0], v[16:17], s[16:17] offset:3328\n\t"
      "global_store_b64 %[v0], v[16:17], s[16:17] offset:3584\n\t"
      "global_store_b64 %[v0], v[16:17], s[16:17] offset:3840\n\t"
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t"
      "s_cmp_eq_u32 %[rcnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_waitcnt_vscnt null, 0\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [off] "+s"(off), [rcnt] "+s"(rcnt)
      : [blo] "s"(blo), [bhi] "s"(bhi), [step] "s"(step), [rmask] "s"(rmask), [v0] "v"(voff0)
      : "s16", "s17", "v16", "v17", "scc", "memory");
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, kFillWord);
}

extern "C" __global__ void ch_store_b32_nowait_kernel(
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)in_buf; (void)warmup_groups; (void)param1;
  const uint32_t w = wave_id();
  const uint32_t lane = lane_id();
  record_hwid(block_hwids, w, lane);
  if (((active_mask >> w) & 1u) == 0u) return;
  const uint32_t rmask = (param0 == 0u) ? 0xFFFFFFFFu : param0;
  const uint32_t step = (param0 != 0u && (param0 + 1u) <= 2048u) ? 0u : 2048u;
  const uint32_t waves_per_blk = blockDim.x / kWaveSize;
  const uint64_t base = reinterpret_cast<uint64_t>(out_buf) +
      (static_cast<uint64_t>(blockIdx.x) * waves_per_blk + w) * wave_stride_bytes;
  const uint32_t blo = static_cast<uint32_t>(base & 0xFFFFFFFFull);
  const uint32_t bhi = static_cast<uint32_t>(base >> 32);
  const uint32_t voff0 = lane * 4u;
  uint32_t off = 0u, rcnt = repeat_groups, t0 = 0u, t1 = 0u;
  asm volatile(
      "v_mov_b32 v16, 0x3f800000\n\t"
      "s_mov_b32 s16, %[blo]\n\t"
      "s_mov_b32 s17, %[bhi]\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "global_store_b32 %[v0], v16, s[16:17] offset:0\n\t"
      "global_store_b32 %[v0], v16, s[16:17] offset:128\n\t"
      "global_store_b32 %[v0], v16, s[16:17] offset:256\n\t"
      "global_store_b32 %[v0], v16, s[16:17] offset:384\n\t"
      "global_store_b32 %[v0], v16, s[16:17] offset:512\n\t"
      "global_store_b32 %[v0], v16, s[16:17] offset:640\n\t"
      "global_store_b32 %[v0], v16, s[16:17] offset:768\n\t"
      "global_store_b32 %[v0], v16, s[16:17] offset:896\n\t"
      "global_store_b32 %[v0], v16, s[16:17] offset:1024\n\t"
      "global_store_b32 %[v0], v16, s[16:17] offset:1152\n\t"
      "global_store_b32 %[v0], v16, s[16:17] offset:1280\n\t"
      "global_store_b32 %[v0], v16, s[16:17] offset:1408\n\t"
      "global_store_b32 %[v0], v16, s[16:17] offset:1536\n\t"
      "global_store_b32 %[v0], v16, s[16:17] offset:1664\n\t"
      "global_store_b32 %[v0], v16, s[16:17] offset:1792\n\t"
      "global_store_b32 %[v0], v16, s[16:17] offset:1920\n\t"
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t"
      "s_cmp_eq_u32 %[rcnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_waitcnt_vscnt null, 0\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [off] "+s"(off), [rcnt] "+s"(rcnt)
      : [blo] "s"(blo), [bhi] "s"(bhi), [step] "s"(step), [rmask] "s"(rmask), [v0] "v"(voff0)
      : "s16", "s17", "v16", "scc", "memory");
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, kFillWord);
}

extern "C" __global__ void ch_lds_store_b128_nowait_kernel(
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)in_buf; (void)out_buf; (void)warmup_groups;
  (void)param0; (void)param1; (void)wave_stride_bytes;
  __shared__ uint32_t lds_buf[4096];
  const uint32_t w = wave_id();
  const uint32_t lane = lane_id();
  record_hwid(block_hwids, w, lane);
  if (((active_mask >> w) & 1u) == 0u) return;
  const uint32_t vaddr = static_cast<uint32_t>(
      reinterpret_cast<uintptr_t>(&lds_buf[(w & 7u) * 512u + lane * 4u]));
  uint32_t rcnt = repeat_groups, t0 = 0u, t1 = 0u;
  asm volatile(
      "v_mov_b32 v16, 0x3f800000\n\t"
      "v_mov_b32 v17, 0x3f800000\n\t"
      "v_mov_b32 v18, 0x3f800000\n\t"
      "v_mov_b32 v19, 0x3f800000\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "ds_store_b128 %[va], v[16:19] offset:0\n\t"
      "ds_store_b128 %[va], v[16:19] offset:512\n\t"
      "ds_store_b128 %[va], v[16:19] offset:1024\n\t"
      "ds_store_b128 %[va], v[16:19] offset:1536\n\t"
      "ds_store_b128 %[va], v[16:19] offset:0\n\t"
      "ds_store_b128 %[va], v[16:19] offset:512\n\t"
      "ds_store_b128 %[va], v[16:19] offset:1024\n\t"
      "ds_store_b128 %[va], v[16:19] offset:1536\n\t"
      "ds_store_b128 %[va], v[16:19] offset:0\n\t"
      "ds_store_b128 %[va], v[16:19] offset:512\n\t"
      "ds_store_b128 %[va], v[16:19] offset:1024\n\t"
      "ds_store_b128 %[va], v[16:19] offset:1536\n\t"
      "ds_store_b128 %[va], v[16:19] offset:0\n\t"
      "ds_store_b128 %[va], v[16:19] offset:512\n\t"
      "ds_store_b128 %[va], v[16:19] offset:1024\n\t"
      "ds_store_b128 %[va], v[16:19] offset:1536\n\t"
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t"
      "s_cmp_eq_u32 %[rcnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_waitcnt lgkmcnt(0)\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [rcnt] "+s"(rcnt)
      : [va] "v"(vaddr)
      : "v16", "v17", "v18", "v19", "scc", "memory");
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, kFillWord);
}

// Read+Write copy stream: 8x load_b128 + 8x store_b128 (4096 B read + 4096 B written per iter).
extern "C" __global__ void ch_copy_b128_kernel(
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  const uint32_t w = wave_id();
  const uint32_t lane = lane_id();
  record_hwid(block_hwids, w, lane);
  if (((active_mask >> w) & 1u) == 0u) return;
  const uint32_t rmask = (param0 == 0u) ? 0xFFFFFFFFu : param0;
  const uint32_t step = (param0 != 0u && (param0 + 1u) <= 4096u) ? 0u : 4096u;
  uint64_t in_base = reinterpret_cast<uint64_t>(in_buf);
  uint64_t out_base = reinterpret_cast<uint64_t>(out_buf);
  uint32_t init_off = 0u;
  if (param1 == 0u) {
    const uint32_t waves_per_blk = blockDim.x / kWaveSize;
    const uint64_t slot = static_cast<uint64_t>(blockIdx.x) * waves_per_blk + w;
    in_base += slot * wave_stride_bytes;
    out_base += slot * wave_stride_bytes;
  } else {
    init_off = ((blockIdx.x * 8u + w) * 4096u) & rmask;
  }
  const uint32_t ilo = static_cast<uint32_t>(in_base & 0xFFFFFFFFull);
  const uint32_t ihi = static_cast<uint32_t>(in_base >> 32);
  const uint32_t olo = static_cast<uint32_t>(out_base & 0xFFFFFFFFull);
  const uint32_t ohi = static_cast<uint32_t>(out_base >> 32);
  const uint32_t voff0 = lane * 16u;
  uint32_t off = init_off, wcnt = warmup_groups, rcnt = repeat_groups;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;
  #define COPY_BODY \
      "global_load_b128 v[16:19], %[v0], s[16:17] offset:0\n\t" \
      "global_load_b128 v[20:23], %[v0], s[16:17] offset:512\n\t" \
      "global_load_b128 v[24:27], %[v0], s[16:17] offset:1024\n\t" \
      "global_load_b128 v[28:31], %[v0], s[16:17] offset:1536\n\t" \
      "global_load_b128 v[32:35], %[v0], s[16:17] offset:2048\n\t" \
      "global_load_b128 v[36:39], %[v0], s[16:17] offset:2560\n\t" \
      "global_load_b128 v[40:43], %[v0], s[16:17] offset:3072\n\t" \
      "global_load_b128 v[44:47], %[v0], s[16:17] offset:3584\n\t" \
      "s_waitcnt vmcnt(0)\n\t" \
      "global_store_b128 %[v0], v[16:19], s[18:19] offset:0\n\t" \
      "global_store_b128 %[v0], v[20:23], s[18:19] offset:512\n\t" \
      "global_store_b128 %[v0], v[24:27], s[18:19] offset:1024\n\t" \
      "global_store_b128 %[v0], v[28:31], s[18:19] offset:1536\n\t" \
      "global_store_b128 %[v0], v[32:35], s[18:19] offset:2048\n\t" \
      "global_store_b128 %[v0], v[36:39], s[18:19] offset:2560\n\t" \
      "global_store_b128 %[v0], v[40:43], s[18:19] offset:3072\n\t" \
      "global_store_b128 %[v0], v[44:47], s[18:19] offset:3584\n\t"
  asm volatile(
      "s_add_u32 s16, %[ilo], %[off]\n\t" "s_addc_u32 s17, %[ihi], 0\n\t"
      "s_add_u32 s18, %[olo], %[off]\n\t" "s_addc_u32 s19, %[ohi], 0\n\t"
      "s_cmp_eq_u32 %[wcnt], 0\n\t" "s_cbranch_scc1 2f\n\t"
      "1:\n\t"
      COPY_BODY
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[ilo], %[off]\n\t" "s_addc_u32 s17, %[ihi], 0\n\t"
      "s_add_u32 s18, %[olo], %[off]\n\t" "s_addc_u32 s19, %[ohi], 0\n\t"
      "s_add_i32 %[wcnt], %[wcnt], -1\n\t" "s_cmp_eq_u32 %[wcnt], 0\n\t" "s_cbranch_scc0 1b\n\t"
      "s_waitcnt_vscnt null, 0\n\t"
      "2:\n\t"
      "s_mov_b32 %[off], %[init_off]\n\t"
      "s_add_u32 s16, %[ilo], %[off]\n\t" "s_addc_u32 s17, %[ihi], 0\n\t"
      "s_add_u32 s18, %[olo], %[off]\n\t" "s_addc_u32 s19, %[ohi], 0\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "3:\n\t"
      COPY_BODY
      "s_add_u32 %[off], %[off], %[step]\n\t"
      "s_and_b32 %[off], %[off], %[rmask]\n\t"
      "s_add_u32 s16, %[ilo], %[off]\n\t" "s_addc_u32 s17, %[ihi], 0\n\t"
      "s_add_u32 s18, %[olo], %[off]\n\t" "s_addc_u32 s19, %[ohi], 0\n\t"
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t" "s_cmp_eq_u32 %[rcnt], 0\n\t" "s_cbranch_scc0 3b\n\t"
      "s_waitcnt_vscnt null, 0\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], v16, v44\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk),
        [off] "+s"(off), [wcnt] "+s"(wcnt), [rcnt] "+s"(rcnt)
      : [ilo] "s"(ilo), [ihi] "s"(ihi), [olo] "s"(olo), [ohi] "s"(ohi),
        [init_off] "s"(init_off), [step] "s"(step), [rmask] "s"(rmask), [v0] "v"(voff0)
      : "s16", "s17", "s18", "s19", "scc", "memory", CLOBBER_V16_47);
  #undef COPY_BODY
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, chk);
}

// ============================================================================
// Study 3c: Cached scratch_* spill latency & bandwidth probes
// Reserve a private stack array so the compiler sets private_segment_fixed_size
// in the kernel descriptor; access it directly via SVE=0 scratch_* instructions
// (matching register-spill codegen in mm_fp16).
// ============================================================================
extern "C" __global__ void ch_scratch_bw_b128_kernel(
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)in_buf; (void)out_buf; (void)warmup_groups;
  (void)param0; (void)param1; (void)wave_stride_bytes;
  volatile uint32_t spill_frame[32];
  // Force compiler to allocate the 128 B/lane private segment without touching timed loop.
  if (repeat_groups == 0xFFFFFFFFu) {
    spill_frame[threadIdx.x & 31u] = kFillWord;
  }
  const uint32_t w = wave_id();
  const uint32_t lane = lane_id();
  record_hwid(block_hwids, w, lane);
  if (((active_mask >> w) & 1u) == 0u) return;
  uint32_t rcnt = repeat_groups, t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "v_mov_b32 v16, 0x3f800000\n\t" "v_mov_b32 v17, 0x3f800000\n\t"
      "v_mov_b32 v18, 0x3f800000\n\t" "v_mov_b32 v19, 0x3f800000\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "scratch_store_b128 off, v[16:19], off offset:0\n\t"
      "scratch_store_b128 off, v[16:19], off offset:16\n\t"
      "scratch_store_b128 off, v[16:19], off offset:32\n\t"
      "scratch_store_b128 off, v[16:19], off offset:48\n\t"
      "scratch_store_b128 off, v[16:19], off offset:64\n\t"
      "scratch_store_b128 off, v[16:19], off offset:80\n\t"
      "scratch_store_b128 off, v[16:19], off offset:96\n\t"
      "scratch_store_b128 off, v[16:19], off offset:112\n\t"
      "s_waitcnt_vscnt null, 0\n\t"
      "scratch_load_b128 v[20:23], off, off offset:0\n\t"
      "scratch_load_b128 v[24:27], off, off offset:16\n\t"
      "scratch_load_b128 v[28:31], off, off offset:32\n\t"
      "scratch_load_b128 v[32:35], off, off offset:48\n\t"
      "scratch_load_b128 v[36:39], off, off offset:64\n\t"
      "scratch_load_b128 v[40:43], off, off offset:80\n\t"
      "scratch_load_b128 v[44:47], off, off offset:96\n\t"
      "scratch_load_b128 v[16:19], off, off offset:112\n\t"
      "s_waitcnt vmcnt(0)\n\t"
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t"
      "s_cmp_eq_u32 %[rcnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], v20, v16\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk), [rcnt] "+s"(rcnt)
      :
      : "scc", "memory", CLOBBER_V16_47);
  if (repeat_groups == 0xFFFFFFFFu) {
    chk += spill_frame[0];
  }
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, chk);
}

extern "C" __global__ void ch_scratch_load_l0v_b128_kernel(
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)in_buf; (void)out_buf; (void)warmup_groups;
  (void)param0; (void)param1; (void)wave_stride_bytes;
  volatile uint32_t spill_frame[32];
  if (repeat_groups == 0xFFFFFFFFu) {
    spill_frame[threadIdx.x & 31u] = kFillWord;
  }
  const uint32_t w = wave_id();
  const uint32_t lane = lane_id();
  record_hwid(block_hwids, w, lane);
  if (((active_mask >> w) & 1u) == 0u) return;
  uint32_t rcnt = repeat_groups, t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "v_mov_b32 v16, 0x3f800000\n\t" "v_mov_b32 v17, 0x3f800000\n\t"
      "v_mov_b32 v18, 0x3f800000\n\t" "v_mov_b32 v19, 0x3f800000\n\t"
      "scratch_store_b128 off, v[16:19], off offset:0\n\t"
      "scratch_store_b128 off, v[16:19], off offset:16\n\t"
      "scratch_store_b128 off, v[16:19], off offset:32\n\t"
      "scratch_store_b128 off, v[16:19], off offset:48\n\t"
      "scratch_store_b128 off, v[16:19], off offset:64\n\t"
      "scratch_store_b128 off, v[16:19], off offset:80\n\t"
      "scratch_store_b128 off, v[16:19], off offset:96\n\t"
      "scratch_store_b128 off, v[16:19], off offset:112\n\t"
      "s_waitcnt_vscnt null, 0\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "scratch_load_b128 v[16:19], off, off offset:0\n\t"
      "scratch_load_b128 v[20:23], off, off offset:16\n\t"
      "scratch_load_b128 v[24:27], off, off offset:32\n\t"
      "scratch_load_b128 v[28:31], off, off offset:48\n\t"
      "scratch_load_b128 v[32:35], off, off offset:64\n\t"
      "scratch_load_b128 v[36:39], off, off offset:80\n\t"
      "scratch_load_b128 v[40:43], off, off offset:96\n\t"
      "scratch_load_b128 v[44:47], off, off offset:112\n\t"
      "s_waitcnt vmcnt(0)\n\t"
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t"
      "s_cmp_eq_u32 %[rcnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], v16, v44\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk), [rcnt] "+s"(rcnt)
      :
      : "scc", "memory", CLOBBER_V16_47);
  if (repeat_groups == 0xFFFFFFFFu) {
    chk += spill_frame[0];
  }
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, chk);
}

// 2048 B/lane = 64 KiB/wave scratch footprint (overflows 32 KiB L0V -> GL1).
extern "C" __global__ void ch_scratch_load_gl1_b128_kernel(
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)in_buf; (void)out_buf; (void)warmup_groups;
  (void)param0; (void)param1; (void)wave_stride_bytes;
  volatile uint32_t spill_frame[512];
  if (repeat_groups == 0xFFFFFFFFu) {
    spill_frame[threadIdx.x & 511u] = kFillWord;
  }
  const uint32_t w = wave_id();
  const uint32_t lane = lane_id();
  record_hwid(block_hwids, w, lane);
  if (((active_mask >> w) & 1u) == 0u) return;
  uint32_t rcnt = repeat_groups, t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "v_mov_b32 v16, 0x3f800000\n\t" "v_mov_b32 v17, 0x3f800000\n\t"
      "v_mov_b32 v18, 0x3f800000\n\t" "v_mov_b32 v19, 0x3f800000\n\t"
      "scratch_store_b128 off, v[16:19], off offset:0\n\t"
      "scratch_store_b128 off, v[16:19], off offset:128\n\t"
      "scratch_store_b128 off, v[16:19], off offset:256\n\t"
      "scratch_store_b128 off, v[16:19], off offset:384\n\t"
      "scratch_store_b128 off, v[16:19], off offset:512\n\t"
      "scratch_store_b128 off, v[16:19], off offset:640\n\t"
      "scratch_store_b128 off, v[16:19], off offset:768\n\t"
      "scratch_store_b128 off, v[16:19], off offset:896\n\t"
      "scratch_store_b128 off, v[16:19], off offset:1024\n\t"
      "scratch_store_b128 off, v[16:19], off offset:1152\n\t"
      "scratch_store_b128 off, v[16:19], off offset:1280\n\t"
      "scratch_store_b128 off, v[16:19], off offset:1408\n\t"
      "scratch_store_b128 off, v[16:19], off offset:1536\n\t"
      "scratch_store_b128 off, v[16:19], off offset:1664\n\t"
      "scratch_store_b128 off, v[16:19], off offset:1792\n\t"
      "scratch_store_b128 off, v[16:19], off offset:1920\n\t"
      "s_waitcnt_vscnt null, 0\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "scratch_load_b128 v[16:19], off, off offset:0\n\t"
      "scratch_load_b128 v[20:23], off, off offset:128\n\t"
      "scratch_load_b128 v[24:27], off, off offset:256\n\t"
      "scratch_load_b128 v[28:31], off, off offset:384\n\t"
      "scratch_load_b128 v[32:35], off, off offset:512\n\t"
      "scratch_load_b128 v[36:39], off, off offset:640\n\t"
      "scratch_load_b128 v[40:43], off, off offset:768\n\t"
      "scratch_load_b128 v[44:47], off, off offset:896\n\t"
      "scratch_load_b128 v[48:51], off, off offset:1024\n\t"
      "scratch_load_b128 v[52:55], off, off offset:1152\n\t"
      "scratch_load_b128 v[56:59], off, off offset:1280\n\t"
      "scratch_load_b128 v[60:63], off, off offset:1408\n\t"
      "scratch_load_b128 v[64:67], off, off offset:1536\n\t"
      "scratch_load_b128 v[68:71], off, off offset:1664\n\t"
      "scratch_load_b128 v[72:75], off, off offset:1792\n\t"
      "scratch_load_b128 v[76:79], off, off offset:1920\n\t"
      "s_waitcnt vmcnt(0)\n\t"
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t"
      "s_cmp_eq_u32 %[rcnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], v16, v76\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk), [rcnt] "+s"(rcnt)
      :
      : "scc", "memory", CLOBBER_V16_47, CLOBBER_V48_79);
  if (repeat_groups == 0xFFFFFFFFu) {
    chk += spill_frame[0];
  }
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, chk);
}

// Serial scratch_load_b32 + vmcnt(0) latency probe (8x/group).
extern "C" __global__ void ch_scratch_lat_load_b32_kernel(
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)in_buf; (void)out_buf; (void)warmup_groups;
  (void)param0; (void)param1; (void)wave_stride_bytes;
  volatile uint32_t spill_frame[32];
  if (repeat_groups == 0xFFFFFFFFu) {
    spill_frame[threadIdx.x & 31u] = kFillWord;
  }
  const uint32_t w = wave_id();
  const uint32_t lane = lane_id();
  record_hwid(block_hwids, w, lane);
  if (((active_mask >> w) & 1u) == 0u) return;
  uint32_t rcnt = repeat_groups, t0 = 0u, t1 = 0u, chk = 0u;
  asm volatile(
      "v_mov_b32 v16, 0x3f800000\n\t"
      "scratch_store_b32 off, v16, off offset:0\n\t"
      "scratch_store_b32 off, v16, off offset:16\n\t"
      "scratch_store_b32 off, v16, off offset:32\n\t"
      "scratch_store_b32 off, v16, off offset:48\n\t"
      "scratch_store_b32 off, v16, off offset:64\n\t"
      "scratch_store_b32 off, v16, off offset:80\n\t"
      "scratch_store_b32 off, v16, off offset:96\n\t"
      "scratch_store_b32 off, v16, off offset:112\n\t"
      "s_waitcnt_vscnt null, 0\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "scratch_load_b32 v16, off, off offset:0\n\t" "s_waitcnt vmcnt(0)\n\t"
      "scratch_load_b32 v17, off, off offset:16\n\t" "s_waitcnt vmcnt(0)\n\t"
      "scratch_load_b32 v18, off, off offset:32\n\t" "s_waitcnt vmcnt(0)\n\t"
      "scratch_load_b32 v19, off, off offset:48\n\t" "s_waitcnt vmcnt(0)\n\t"
      "scratch_load_b32 v20, off, off offset:64\n\t" "s_waitcnt vmcnt(0)\n\t"
      "scratch_load_b32 v21, off, off offset:80\n\t" "s_waitcnt vmcnt(0)\n\t"
      "scratch_load_b32 v22, off, off offset:96\n\t" "s_waitcnt vmcnt(0)\n\t"
      "scratch_load_b32 v23, off, off offset:112\n\t" "s_waitcnt vmcnt(0)\n\t"
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t"
      "s_cmp_eq_u32 %[rcnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], v16, v23\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk), [rcnt] "+s"(rcnt)
      :
      : "scc", "memory", CLOBBER_V16_47);
  if (repeat_groups == 0xFFFFFFFFu) {
    chk += spill_frame[0];
  }
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, chk);
}

// Serial scratch_store_b32 + vscnt(0) commit latency probe (8x/group).
extern "C" __global__ void ch_scratch_lat_store_b32_kernel(
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)in_buf; (void)out_buf; (void)warmup_groups;
  (void)param0; (void)param1; (void)wave_stride_bytes;
  volatile uint32_t spill_frame[32];
  if (repeat_groups == 0xFFFFFFFFu) {
    spill_frame[threadIdx.x & 31u] = kFillWord;
  }
  const uint32_t w = wave_id();
  const uint32_t lane = lane_id();
  record_hwid(block_hwids, w, lane);
  if (((active_mask >> w) & 1u) == 0u) return;
  uint32_t rcnt = repeat_groups, t0 = 0u, t1 = 0u;
  asm volatile(
      "v_mov_b32 v16, 0x3f800000\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "scratch_store_b32 off, v16, off offset:0\n\t" "s_waitcnt_vscnt null, 0\n\t"
      "scratch_store_b32 off, v16, off offset:16\n\t" "s_waitcnt_vscnt null, 0\n\t"
      "scratch_store_b32 off, v16, off offset:32\n\t" "s_waitcnt_vscnt null, 0\n\t"
      "scratch_store_b32 off, v16, off offset:48\n\t" "s_waitcnt_vscnt null, 0\n\t"
      "scratch_store_b32 off, v16, off offset:64\n\t" "s_waitcnt_vscnt null, 0\n\t"
      "scratch_store_b32 off, v16, off offset:80\n\t" "s_waitcnt_vscnt null, 0\n\t"
      "scratch_store_b32 off, v16, off offset:96\n\t" "s_waitcnt_vscnt null, 0\n\t"
      "scratch_store_b32 off, v16, off offset:112\n\t" "s_waitcnt_vscnt null, 0\n\t"
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t"
      "s_cmp_eq_u32 %[rcnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [rcnt] "+s"(rcnt)
      :
      : "v16", "scc", "memory");
  uint32_t chk = kFillWord;
  if (repeat_groups == 0xFFFFFFFFu) {
    chk += spill_frame[0];
  }
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, chk);
}

// ============================================================================
// Study 4: Coalescing, element width, 32 B sectoring, & misalignment
//   param0: lane_stride_bytes (0 = uniform broadcast, elem = unit stride, etc.)
//   param1: base_misalign_bytes (0, 4, 16, 32, 64)
//   wave_stride_bytes: ring_mask (power-of-2 minus 1, >= 8 * load_step)
// ============================================================================
__device__ __forceinline__ uint32_t next_pow2_u32(uint32_t v) {
  uint32_t p = 128u;
  while (p < v && p < (1u << 20)) p <<= 1;
  return p;
}

#define COAL_LOAD_STEP(OP, DST) \
      OP " " DST ", %[voff], s[16:17]\n\t" \
      "s_add_u32 %[off], %[off], %[lstep]\n\t" \
      "s_and_b32 %[off], %[off], %[rmask]\n\t" \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t"

#define DEFINE_COALESCE_KERNEL(NAME, OP, D0, D1, D2, D3, D4, D5, D6, D7, LAST_S, ELEM_BYTES) \
extern "C" __global__ void NAME( \
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids, \
    const uint32_t* in_buf, uint32_t* out_buf, \
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask, \
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) { \
  (void)out_buf; \
  const uint32_t w = wave_id(); \
  const uint32_t lane = lane_id(); \
  record_hwid(block_hwids, w, lane); \
  if (((active_mask >> w) & 1u) == 0u) return; \
  const uint32_t lstride = param0; \
  const uint32_t misalign = param1; \
  const uint32_t span = (lstride == 0u) ? (ELEM_BYTES) : (31u * lstride + (ELEM_BYTES)); \
  const uint32_t lstep = next_pow2_u32(span + misalign); \
  const uint32_t rmask = (wave_stride_bytes == 0u) ? 0xFFFFFFFFu : wave_stride_bytes; \
  const uint64_t base = reinterpret_cast<uint64_t>(in_buf); \
  const uint32_t blo = static_cast<uint32_t>(base & 0xFFFFFFFFull); \
  const uint32_t bhi = static_cast<uint32_t>(base >> 32); \
  const uint32_t voff = lane * lstride + misalign; \
  const uint32_t init_off = (w * lstep * 8u) & rmask; \
  uint32_t off = init_off, wcnt = warmup_groups, rcnt = repeat_groups; \
  uint32_t t0 = 0u, t1 = 0u, chk = 0u; \
  asm volatile( \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t" \
      "s_cmp_eq_u32 %[wcnt], 0\n\t" \
      "s_cbranch_scc1 2f\n\t" \
      "1:\n\t" \
      COAL_LOAD_STEP(OP, D0) COAL_LOAD_STEP(OP, D1) \
      COAL_LOAD_STEP(OP, D2) COAL_LOAD_STEP(OP, D3) \
      COAL_LOAD_STEP(OP, D4) COAL_LOAD_STEP(OP, D5) \
      COAL_LOAD_STEP(OP, D6) COAL_LOAD_STEP(OP, D7) \
      "s_waitcnt vmcnt(0)\n\t" \
      "s_add_i32 %[wcnt], %[wcnt], -1\n\t" \
      "s_cmp_eq_u32 %[wcnt], 0\n\t" \
      "s_cbranch_scc0 1b\n\t" \
      "2:\n\t" \
      "s_mov_b32 %[off], %[init_off]\n\t" \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t" \
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t" \
      "3:\n\t" \
      COAL_LOAD_STEP(OP, D0) COAL_LOAD_STEP(OP, D1) \
      COAL_LOAD_STEP(OP, D2) COAL_LOAD_STEP(OP, D3) \
      COAL_LOAD_STEP(OP, D4) COAL_LOAD_STEP(OP, D5) \
      COAL_LOAD_STEP(OP, D6) COAL_LOAD_STEP(OP, D7) \
      "s_waitcnt vmcnt(0)\n\t" \
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t" \
      "s_cmp_eq_u32 %[rcnt], 0\n\t" \
      "s_cbranch_scc0 3b\n\t" \
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t" \
      "v_add_nc_u32 %[chk], v16, " LAST_S "\n\t" \
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk), \
        [off] "+s"(off), [wcnt] "+s"(wcnt), [rcnt] "+s"(rcnt) \
      : [blo] "s"(blo), [bhi] "s"(bhi), [init_off] "s"(init_off), \
        [lstep] "s"(lstep), [rmask] "s"(rmask), [voff] "v"(voff) \
      : "s16", "s17", "scc", "memory", CLOBBER_V16_47); \
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, chk); \
}

DEFINE_COALESCE_KERNEL(ch_coalesce_b128_kernel, "global_load_b128",
                       "v[16:19]", "v[20:23]", "v[24:27]", "v[28:31]",
                       "v[32:35]", "v[36:39]", "v[40:43]", "v[44:47]", "v44", 16u)
DEFINE_COALESCE_KERNEL(ch_coalesce_b64_kernel, "global_load_b64",
                       "v[16:17]", "v[18:19]", "v[20:21]", "v[22:23]",
                       "v[24:25]", "v[26:27]", "v[28:29]", "v[30:31]", "v30", 8u)
DEFINE_COALESCE_KERNEL(ch_coalesce_b32_kernel, "global_load_b32",
                       "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v23", 4u)
DEFINE_COALESCE_KERNEL(ch_coalesce_u16_kernel, "global_load_u16",
                       "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v23", 2u)

// Uniform scalar load control (8x s_load_b128 + lgkmcnt(0)).
extern "C" __global__ void ch_coalesce_sload_b128_kernel(
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf; (void)param0; (void)param1;
  const uint32_t w = wave_id();
  const uint32_t lane = lane_id();
  record_hwid(block_hwids, w, lane);
  if (((active_mask >> w) & 1u) == 0u) return;
  const uint32_t rmask = (wave_stride_bytes == 0u) ? 0xFFFFFFFFu : wave_stride_bytes;
  const uint32_t lstep = 128u;
  const uint64_t base = reinterpret_cast<uint64_t>(in_buf);
  const uint32_t blo = static_cast<uint32_t>(base & 0xFFFFFFFFull);
  const uint32_t bhi = static_cast<uint32_t>(base >> 32);
  const uint32_t init_off = (w * lstep * 8u) & rmask;
  uint32_t off = init_off, wcnt = warmup_groups, rcnt = repeat_groups;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;
  #define SLOAD_STEP(DST) \
      "s_load_b128 " DST ", s[16:17], 0x0\n\t" \
      "s_add_u32 %[off], %[off], %[lstep]\n\t" \
      "s_and_b32 %[off], %[off], %[rmask]\n\t" \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t"
  asm volatile(
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_cmp_eq_u32 %[wcnt], 0\n\t"
      "s_cbranch_scc1 2f\n\t"
      "1:\n\t"
      SLOAD_STEP("s[20:23]") SLOAD_STEP("s[24:27]")
      SLOAD_STEP("s[28:31]") SLOAD_STEP("s[40:43]")
      SLOAD_STEP("s[44:47]") SLOAD_STEP("s[48:51]")
      SLOAD_STEP("s[52:55]") SLOAD_STEP("s[56:59]")
      "s_waitcnt lgkmcnt(0)\n\t"
      "s_add_i32 %[wcnt], %[wcnt], -1\n\t"
      "s_cmp_eq_u32 %[wcnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "2:\n\t"
      "s_mov_b32 %[off], %[init_off]\n\t"
      "s_add_u32 s16, %[blo], %[off]\n\t"
      "s_addc_u32 s17, %[bhi], 0\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "3:\n\t"
      SLOAD_STEP("s[20:23]") SLOAD_STEP("s[24:27]")
      SLOAD_STEP("s[28:31]") SLOAD_STEP("s[40:43]")
      SLOAD_STEP("s[44:47]") SLOAD_STEP("s[48:51]")
      SLOAD_STEP("s[52:55]") SLOAD_STEP("s[56:59]")
      "s_waitcnt lgkmcnt(0)\n\t"
      "s_add_i32 %[rcnt], %[rcnt], -1\n\t"
      "s_cmp_eq_u32 %[rcnt], 0\n\t"
      "s_cbranch_scc0 3b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "s_add_u32 %[chk], s20, s56\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&s"(chk),
        [off] "+s"(off), [wcnt] "+s"(wcnt), [rcnt] "+s"(rcnt)
      : [blo] "s"(blo), [bhi] "s"(bhi), [init_off] "s"(init_off),
        [lstep] "s"(lstep), [rmask] "s"(rmask)
      : "s16", "s17", "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27",
        "s28", "s29", "s30", "s31", "s40", "s41", "s42", "s43",
        "s44", "s45", "s46", "s47", "s48", "s49", "s50", "s51",
        "s52", "s53", "s54", "s55", "s56", "s57", "s58", "s59", "scc", "memory");
  #undef SLOAD_STEP
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, chk);
}

// ============================================================================
// Study 3b: Strided / partial-line global_store_b128 (exact Feather C-shuffle
// epilogue store cadence & GL2/MALL write-no-allocate zero-RFO verification)
// param0 = ring_mask (power-of-two - 1)
// param1 = (pattern << 24) | row_stride_bytes
//   pattern 0: full64_8L (8 rows x 64 B, 8 sectors -> 16 cy/op)
//   pattern 1: part32_16L (Feather C-shuffle: 16 rows x 32 B, 16 sectors -> 32 cy/op)
//   pattern 2: stride128_32L (32 rows x 16 B, 32 sectors -> 64 cy/op)
// ============================================================================
template <bool Vscnt0>
__device__ __forceinline__ void run_store_b128_strided(
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids,
    uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask,
    uint32_t param0, uint32_t param1) {
  const uint32_t w = wave_id();
  const uint32_t lane = lane_id();
  record_hwid(block_hwids, w, lane);
  if (((active_mask >> w) & 1u) == 0u) return;

  const uint32_t pattern = (param1 >> 24) & 0x3u;
  const uint32_t row_stride = param1 & 0x00FFFFFFu;
  const uint32_t rmask = (param0 == 0u) ? 0xFFFFFu : param0;
  uint32_t voff = 0u;
  uint32_t op_step = 0u;
  if (pattern == 0u) {
    const uint32_t row = lane >> 2;
    const uint32_t col = (lane & 3u) * 16u;
    voff = row * row_stride + col;
    op_step = 8u * row_stride;
  } else if (pattern == 1u) {
    const uint32_t row = lane >> 1;
    const uint32_t col = (lane & 1u) * 16u;
    voff = row * row_stride + col;
    op_step = 16u * row_stride;
  } else {
    voff = lane * 128u;
    op_step = 4096u;
  }

  const uint32_t waves_per_blk = blockDim.x / kWaveSize;
  const uint32_t slot = blockIdx.x * waves_per_blk + w;
  const uint32_t init_off = (slot * op_step * 8u) & rmask;
  const uint64_t base = reinterpret_cast<uint64_t>(out_buf);
  const uint32_t blo = static_cast<uint32_t>(base & 0xFFFFFFFFull);
  const uint32_t bhi = static_cast<uint32_t>(base >> 32);

  uint32_t off = init_off;
  uint32_t wcnt = warmup_groups;
  uint32_t rcnt = repeat_groups;
  uint32_t t0 = 0u, t1 = 0u;
  #define STRIDED_STORE_STEP(WAIT_STR) \
      "global_store_b128 %[voff], v[16:19], s[16:17]\n\t" WAIT_STR \
      "s_add_u32 %[off], %[off], %[step]\n\t" \
      "s_and_b32 %[off], %[off], %[rmask]\n\t" \
      "s_add_u32 s16, %[blo], %[off]\n\t" \
      "s_addc_u32 s17, %[bhi], 0\n\t"
  if constexpr (Vscnt0) {
    asm volatile(
        "v_mov_b32 v16, 0x3f800000\n\t" "v_mov_b32 v17, 0x3f800000\n\t"
        "v_mov_b32 v18, 0x3f800000\n\t" "v_mov_b32 v19, 0x3f800000\n\t"
        "s_add_u32 s16, %[blo], %[off]\n\t" "s_addc_u32 s17, %[bhi], 0\n\t"
        "s_cmp_eq_u32 %[wcnt], 0\n\t" "s_cbranch_scc1 2f\n\t"
        "1:\n\t"
        STRIDED_STORE_STEP("") STRIDED_STORE_STEP("")
        STRIDED_STORE_STEP("") STRIDED_STORE_STEP("")
        "s_add_i32 %[wcnt], %[wcnt], -1\n\t" "s_cmp_eq_u32 %[wcnt], 0\n\t" "s_cbranch_scc0 1b\n\t"
        "s_waitcnt_vscnt null, 0\n\t"
        "2:\n\t"
        "s_mov_b32 %[off], %[init_off]\n\t"
        "s_add_u32 s16, %[blo], %[off]\n\t" "s_addc_u32 s17, %[bhi], 0\n\t"
        "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
        "3:\n\t"
        STRIDED_STORE_STEP("s_waitcnt_vscnt null, 0\n\t")
        STRIDED_STORE_STEP("s_waitcnt_vscnt null, 0\n\t")
        STRIDED_STORE_STEP("s_waitcnt_vscnt null, 0\n\t")
        STRIDED_STORE_STEP("s_waitcnt_vscnt null, 0\n\t")
        "s_add_i32 %[rcnt], %[rcnt], -1\n\t" "s_cmp_eq_u32 %[rcnt], 0\n\t" "s_cbranch_scc0 3b\n\t"
        "s_waitcnt_vscnt null, 0\n\t"
        "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
        : [t0] "=&s"(t0), [t1] "=&s"(t1),
          [off] "+s"(off), [wcnt] "+s"(wcnt), [rcnt] "+s"(rcnt)
        : [blo] "s"(blo), [bhi] "s"(bhi), [init_off] "s"(init_off),
          [step] "s"(op_step), [rmask] "s"(rmask), [voff] "v"(voff)
        : "s16", "s17", "v16", "v17", "v18", "v19", "scc", "memory");
  } else {
    asm volatile(
        "v_mov_b32 v16, 0x3f800000\n\t" "v_mov_b32 v17, 0x3f800000\n\t"
        "v_mov_b32 v18, 0x3f800000\n\t" "v_mov_b32 v19, 0x3f800000\n\t"
        "s_add_u32 s16, %[blo], %[off]\n\t" "s_addc_u32 s17, %[bhi], 0\n\t"
        "s_cmp_eq_u32 %[wcnt], 0\n\t" "s_cbranch_scc1 2f\n\t"
        "1:\n\t"
        STRIDED_STORE_STEP("") STRIDED_STORE_STEP("")
        STRIDED_STORE_STEP("") STRIDED_STORE_STEP("")
        STRIDED_STORE_STEP("") STRIDED_STORE_STEP("")
        STRIDED_STORE_STEP("") STRIDED_STORE_STEP("")
        "s_add_i32 %[wcnt], %[wcnt], -1\n\t" "s_cmp_eq_u32 %[wcnt], 0\n\t" "s_cbranch_scc0 1b\n\t"
        "s_waitcnt_vscnt null, 0\n\t"
        "2:\n\t"
        "s_mov_b32 %[off], %[init_off]\n\t"
        "s_add_u32 s16, %[blo], %[off]\n\t" "s_addc_u32 s17, %[bhi], 0\n\t"
        "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
        "3:\n\t"
        STRIDED_STORE_STEP("") STRIDED_STORE_STEP("")
        STRIDED_STORE_STEP("") STRIDED_STORE_STEP("")
        STRIDED_STORE_STEP("") STRIDED_STORE_STEP("")
        STRIDED_STORE_STEP("") STRIDED_STORE_STEP("")
        "s_add_i32 %[rcnt], %[rcnt], -1\n\t" "s_cmp_eq_u32 %[rcnt], 0\n\t" "s_cbranch_scc0 3b\n\t"
        "s_waitcnt_vscnt null, 0\n\t"
        "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
        : [t0] "=&s"(t0), [t1] "=&s"(t1),
          [off] "+s"(off), [wcnt] "+s"(wcnt), [rcnt] "+s"(rcnt)
        : [blo] "s"(blo), [bhi] "s"(bhi), [init_off] "s"(init_off),
          [step] "s"(op_step), [rmask] "s"(rmask), [voff] "v"(voff)
        : "s16", "s17", "v16", "v17", "v18", "v19", "scc", "memory");
  }
  #undef STRIDED_STORE_STEP
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, kFillWord);
}

extern "C" __global__ void ch_store_b128_strided_kernel(
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)in_buf; (void)wave_stride_bytes;
  run_store_b128_strided<false>(block_cycles, block_checksums, block_hwids, out_buf,
                                repeat_groups, warmup_groups, active_mask, param0, param1);
}

extern "C" __global__ void ch_store_b128_strided_vscnt0_kernel(
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)in_buf; (void)wave_stride_bytes;
  run_store_b128_strided<true>(block_cycles, block_checksums, block_hwids, out_buf,
                               repeat_groups, warmup_groups, active_mask, param0, param1);
}

// ============================================================================
// Study 2c: Multi-WGP 2D-grouped A+B tile reuse (group_m x group_n swizzle)
// param0 = (num_m << 16) | num_n
// param1 = (gm << 16) | gn
// wave_stride_bytes = k_iters (each K-step reads 16 KiB A + 16 KiB B per block)
// in_buf holds A [num_m * k_iters * 16 KiB] followed by B [num_n * k_iters * 16 KiB].
// ============================================================================
extern "C" __global__ void ch_tile_reuse_2d_kernel(
    uint64_t* block_cycles, uint32_t* block_checksums, uint32_t* block_hwids,
    const uint32_t* in_buf, uint32_t* out_buf,
    uint32_t repeat_groups, uint32_t warmup_groups, uint32_t active_mask,
    uint32_t param0, uint32_t param1, uint32_t wave_stride_bytes) {
  (void)out_buf; (void)repeat_groups; (void)warmup_groups;
  const uint32_t w = wave_id();
  const uint32_t lane = lane_id();
  record_hwid(block_hwids, w, lane);
  if (((active_mask >> w) & 1u) == 0u) return;

  const uint32_t num_m = param0 >> 16;
  const uint32_t num_n = param0 & 0xFFFFu;
  const uint32_t gm = param1 >> 16;
  const uint32_t gn = param1 & 0xFFFFu;
  const uint32_t k_iters = (wave_stride_bytes == 0u) ? 8u : wave_stride_bytes;

  const uint32_t bid = blockIdx.x;
  const uint32_t num_n_groups = (num_n + gn - 1u) / gn;
  const uint32_t bpg = gm * gn;
  const uint32_t gid = bid / bpg;
  const uint32_t ing = bid - gid * bpg;
  const uint32_t gmi = gid / num_n_groups;
  const uint32_t gni = gid - gmi * num_n_groups;
  const uint32_t mb = gmi * gm + (ing % gm);
  const uint32_t nb = gni * gn + (ing / gm);
  if (mb >= num_m || nb >= num_n) {
    record_wave_result(block_cycles, block_checksums, w, lane, 0u, 0u, kFillWord + kFillWord);
    return;
  }

  // Each block (256 threads = 8 waves) reads 16 KiB A + 16 KiB B per K-step:
  // each wave reads 2048 B A (4x global_load_b128) + 2048 B B (4x global_load_b128).
  const uint64_t a_bytes = static_cast<uint64_t>(num_m) * k_iters * 16384ull;
  const uint64_t base_in = reinterpret_cast<uint64_t>(in_buf);
  const uint64_t a_base = base_in + (static_cast<uint64_t>(mb) * k_iters) * 16384ull + w * 2048ull;
  const uint64_t b_base = base_in + a_bytes + (static_cast<uint64_t>(nb) * k_iters) * 16384ull + w * 2048ull;
  const uint32_t alo = static_cast<uint32_t>(a_base & 0xFFFFFFFFull);
  const uint32_t ahi = static_cast<uint32_t>(a_base >> 32);
  const uint32_t blo = static_cast<uint32_t>(b_base & 0xFFFFFFFFull);
  const uint32_t bhi = static_cast<uint32_t>(b_base >> 32);
  const uint32_t voff = lane * 16u;
  uint32_t kcnt = k_iters;
  uint32_t off = 0u;
  uint32_t t0 = 0u, t1 = 0u, chk = 0u;

  asm volatile(
      "v_mov_b32 %[chk], 0\n\t"
      "s_getreg_b32 %[t0], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "1:\n\t"
      "s_add_u32 s16, %[alo], %[off]\n\t" "s_addc_u32 s17, %[ahi], 0\n\t"
      "s_add_u32 s18, %[blo], %[off]\n\t" "s_addc_u32 s19, %[bhi], 0\n\t"
      "global_load_b128 v[16:19], %[voff], s[16:17] offset:0\n\t"
      "global_load_b128 v[20:23], %[voff], s[16:17] offset:512\n\t"
      "global_load_b128 v[24:27], %[voff], s[16:17] offset:1024\n\t"
      "global_load_b128 v[28:31], %[voff], s[16:17] offset:1536\n\t"
      "global_load_b128 v[32:35], %[voff], s[18:19] offset:0\n\t"
      "global_load_b128 v[36:39], %[voff], s[18:19] offset:512\n\t"
      "global_load_b128 v[40:43], %[voff], s[18:19] offset:1024\n\t"
      "global_load_b128 v[44:47], %[voff], s[18:19] offset:1536\n\t"
      "s_waitcnt vmcnt(0)\n\t"
      "v_xor_b32 %[chk], %[chk], v16\n\t" "v_xor_b32 %[chk], %[chk], v20\n\t"
      "v_xor_b32 %[chk], %[chk], v24\n\t" "v_xor_b32 %[chk], %[chk], v28\n\t"
      "v_xor_b32 %[chk], %[chk], v32\n\t" "v_xor_b32 %[chk], %[chk], v36\n\t"
      "v_xor_b32 %[chk], %[chk], v40\n\t" "v_xor_b32 %[chk], %[chk], v44\n\t"
      "s_add_u32 %[off], %[off], 16384\n\t"
      "s_add_i32 %[kcnt], %[kcnt], -1\n\t"
      "s_cmp_eq_u32 %[kcnt], 0\n\t"
      "s_cbranch_scc0 1b\n\t"
      "s_getreg_b32 %[t1], hwreg(HW_REG_SHADER_CYCLES)\n\t"
      "v_add_nc_u32 %[chk], %[chk], v16\n\t"
      "v_add_nc_u32 %[chk], %[chk], v44\n\t"
      : [t0] "=&s"(t0), [t1] "=&s"(t1), [chk] "=&v"(chk),
        [off] "+s"(off), [kcnt] "+s"(kcnt)
      : [alo] "s"(alo), [ahi] "s"(ahi), [blo] "s"(blo), [bhi] "s"(bhi), [voff] "v"(voff)
      : "s16", "s17", "s18", "s19", "scc", "memory", CLOBBER_V16_47);
  record_wave_result(block_cycles, block_checksums, w, lane, t0, t1, chk);
}

// ============================================================================
// Host harness
// ============================================================================
namespace {

enum class KernelKind {
  PChase,
  StreamRead,
  SliceStride,
  StoreB128,
  StoreB64,
  StoreB32,
  LDSStore,
  CopyB128,
  Scratch,
  Coalesce,
  CoalesceU16,
  GL0Inv,
  StoreStrided,
  TileReuse2D,
};

using KernelFn = void (*)(uint64_t*, uint32_t*, uint32_t*, const uint32_t*, uint32_t*,
                          uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

struct KernelEntry {
  const char* name;
  KernelFn fn;
  KernelKind kind;
  uint32_t ops_per_group;
};

const KernelEntry kKernels[] = {
    {"ch_pchase_default_kernel", ch_pchase_default_kernel, KernelKind::PChase, 8},
    {"ch_pchase_glc_kernel", ch_pchase_glc_kernel, KernelKind::PChase, 8},
    {"ch_pchase_slc_kernel", ch_pchase_slc_kernel, KernelKind::PChase, 8},
    {"ch_pchase_dlc_kernel", ch_pchase_dlc_kernel, KernelKind::PChase, 8},
    {"ch_pchase_glc_slc_kernel", ch_pchase_glc_slc_kernel, KernelKind::PChase, 8},
    {"ch_pchase_glc_slc_dlc_kernel", ch_pchase_glc_slc_dlc_kernel, KernelKind::PChase, 8},
    {"ch_spchase_kernel", ch_spchase_kernel, KernelKind::PChase, 8},
    {"ch_gl0_inv_standalone_kernel", ch_gl0_inv_standalone_kernel, KernelKind::GL0Inv, 16},
    {"ch_pchase_gl0_inv_kernel", ch_pchase_gl0_inv_kernel, KernelKind::PChase, 8},
    {"ch_stream_read_b128_kernel", ch_stream_read_b128_kernel, KernelKind::StreamRead, 16},
    {"ch_stream_read_b128_glc_kernel", ch_stream_read_b128_glc_kernel, KernelKind::StreamRead, 16},
    {"ch_slice_stride_glc_kernel", ch_slice_stride_glc_kernel, KernelKind::SliceStride, 16},
    {"ch_slice_stride_default_kernel", ch_slice_stride_default_kernel, KernelKind::SliceStride, 16},
    {"ch_store_b128_vscnt0_kernel", ch_store_b128_vscnt0_kernel, KernelKind::StoreB128, 16},
    {"ch_store_b128_vscnt2_kernel", ch_store_b128_vscnt2_kernel, KernelKind::StoreB128, 16},
    {"ch_store_b128_vscnt4_kernel", ch_store_b128_vscnt4_kernel, KernelKind::StoreB128, 16},
    {"ch_store_b128_vscnt8_kernel", ch_store_b128_vscnt8_kernel, KernelKind::StoreB128, 16},
    {"ch_store_b128_nowait_kernel", ch_store_b128_nowait_kernel, KernelKind::StoreB128, 16},
    {"ch_store_b64_nowait_kernel", ch_store_b64_nowait_kernel, KernelKind::StoreB64, 16},
    {"ch_store_b32_nowait_kernel", ch_store_b32_nowait_kernel, KernelKind::StoreB32, 16},
    {"ch_lds_store_b128_nowait_kernel", ch_lds_store_b128_nowait_kernel, KernelKind::LDSStore, 16},
    {"ch_copy_b128_kernel", ch_copy_b128_kernel, KernelKind::CopyB128, 8},
    {"ch_scratch_bw_b128_kernel", ch_scratch_bw_b128_kernel, KernelKind::Scratch, 16},
    {"ch_scratch_load_l0v_b128_kernel", ch_scratch_load_l0v_b128_kernel, KernelKind::Scratch, 8},
    {"ch_scratch_load_gl1_b128_kernel", ch_scratch_load_gl1_b128_kernel, KernelKind::Scratch, 16},
    {"ch_scratch_lat_load_b32_kernel", ch_scratch_lat_load_b32_kernel, KernelKind::Scratch, 8},
    {"ch_scratch_lat_store_b32_kernel", ch_scratch_lat_store_b32_kernel, KernelKind::GL0Inv, 8},
    {"ch_coalesce_b128_kernel", ch_coalesce_b128_kernel, KernelKind::Coalesce, 8},
    {"ch_coalesce_b64_kernel", ch_coalesce_b64_kernel, KernelKind::Coalesce, 8},
    {"ch_coalesce_b32_kernel", ch_coalesce_b32_kernel, KernelKind::Coalesce, 8},
    {"ch_coalesce_u16_kernel", ch_coalesce_u16_kernel, KernelKind::CoalesceU16, 8},
    {"ch_coalesce_sload_b128_kernel", ch_coalesce_sload_b128_kernel, KernelKind::Coalesce, 8},
    {"ch_store_b128_strided_kernel", ch_store_b128_strided_kernel, KernelKind::StoreStrided, 8},
    {"ch_store_b128_strided_vscnt0_kernel", ch_store_b128_strided_vscnt0_kernel, KernelKind::StoreStrided, 4},
    {"ch_tile_reuse_2d_kernel", ch_tile_reuse_2d_kernel, KernelKind::TileReuse2D, 8},
};

void check_hip(hipError_t err, const char* what) {
  if (err != hipSuccess) {
    std::fprintf(stderr, "HIP error %s: %s\n", what, hipGetErrorString(err));
    std::exit(1);
  }
}

uint32_t build_pchase_table(std::vector<uint32_t>& buf, uint32_t working_set_bytes,
                            uint32_t stride_bytes, bool cyclic, uint64_t total_hops) {
  if (stride_bytes < 4u) stride_bytes = 128u;
  uint32_t nodes = working_set_bytes / stride_bytes;
  if (nodes < 2u) nodes = 2u;
  const size_t bytes = static_cast<size_t>(nodes) * stride_bytes;
  buf.assign(bytes / 4u, 0u);
  std::vector<uint32_t> order(nodes);
  for (uint32_t i = 0; i < nodes; ++i) order[i] = i;
  if (!cyclic) {
    // Deterministic Fisher-Yates shuffle on nodes[1..nodes-1] to form a single Hamiltonian cycle.
    uint64_t rng = 0x123456789ABCDEF0ull;
    for (uint32_t i = nodes - 1u; i > 1u; --i) {
      rng = rng * 6364136223846793005ull + 1442695040888963407ull;
      uint32_t j = 1u + static_cast<uint32_t>((rng >> 32) % i);
      std::swap(order[i], order[j]);
    }
  }
  for (uint32_t i = 0; i < nodes; ++i) {
    uint32_t cur = order[i];
    uint32_t nxt = order[(i + 1u) % nodes];
    buf[(static_cast<size_t>(cur) * stride_bytes) / 4u] = nxt * stride_bytes;
  }
  uint32_t cur_off = 0u;
  for (uint64_t h = 0; h < total_hops; ++h) {
    cur_off = buf[cur_off / 4u];
  }
  return cur_off;
}

}  // namespace

int main(int argc, char** argv) {
  std::string kernel_name = "ch_pchase_default_kernel";
  uint32_t grid_x = 1;
  uint32_t wg_x = 32;
  uint32_t repeat_groups = 128;
  uint32_t warmup_groups = 0;
  uint32_t active_mask = 0x1;
  uint32_t param0 = 8192;
  uint32_t param1 = 128;
  uint32_t wave_stride_arg = 0;
  uint32_t host_warmup = 1;
  uint32_t iters = 1;
  bool cyclic = false;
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
    } else if (arg == "--warmup-groups") { warmup_groups = next_u32();
    } else if (arg == "--mask") { active_mask = next_u32();
    } else if (arg == "--param0") { param0 = next_u32();
    } else if (arg == "--param1") { param1 = next_u32();
    } else if (arg == "--wave-stride") { wave_stride_arg = next_u32();
    } else if (arg == "--host-warmup") { host_warmup = next_u32();
    } else if (arg == "--iters") { iters = next_u32();
    } else if (arg == "--cyclic") { cyclic = true;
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

  const uint32_t waves = wg_x / kWaveSize;
  uint32_t wave_stride = wave_stride_arg;
  size_t in_bytes = 4096u;
  size_t out_bytes = 4096u;
  std::vector<uint32_t> h_in;
  uint32_t want_chk = kFillWord + kFillWord;

  switch (entry->kind) {
    case KernelKind::PChase: {
      const uint32_t stride = (param1 == 0u) ? 128u : param1;
      const uint32_t ws = std::max(param0, 2u * stride);
      const uint64_t total_hops = 8ull * (static_cast<uint64_t>(warmup_groups) + repeat_groups);
      want_chk = build_pchase_table(h_in, ws, stride, cyclic, total_hops);
      in_bytes = h_in.size() * 4u;
      break;
    }
    case KernelKind::StreamRead: {
      if (param1 == 1u) {
        in_bytes = std::max<size_t>(8192u, static_cast<size_t>(param0) + 1u);
      } else if (param1 == 2u) {
        in_bytes = 4u * std::max<size_t>(8192u, static_cast<size_t>(param0) + 1u);
      } else {
        uint32_t need = (param0 == 0u) ? (8192u * std::max(1u, warmup_groups + repeat_groups))
                                       : std::max(8192u, param0 + 1u);
        wave_stride = (need + 4095u) & ~4095u;
        in_bytes = static_cast<size_t>(grid_x) * waves * wave_stride;
      }
      break;
    }
    case KernelKind::SliceStride: {
      const uint32_t stride = (param0 == 0u) ? 128u : param0;
      const uint32_t nlines = (param1 == 0u) ? 16u : param1;
      in_bytes = std::max<size_t>(4096u, static_cast<size_t>(nlines) * stride);
      break;
    }
    case KernelKind::StoreB128:
    case KernelKind::StoreB64:
    case KernelKind::StoreB32: {
      const uint32_t iter_b = (entry->kind == KernelKind::StoreB128) ? 8192u
                            : (entry->kind == KernelKind::StoreB64) ? 4096u : 2048u;
      if (param1 == 1u) {
        out_bytes = std::max<size_t>(iter_b, static_cast<size_t>(param0) + 1u);
      } else {
        uint32_t need = (param0 == 0u) ? (iter_b * std::max(1u, warmup_groups + repeat_groups))
                                       : std::max(iter_b, param0 + 1u);
        wave_stride = (need + 4095u) & ~4095u;
        out_bytes = static_cast<size_t>(grid_x) * waves * wave_stride;
      }
      want_chk = kFillWord;
      break;
    }
    case KernelKind::CopyB128: {
      if (param1 == 1u) {
        in_bytes = std::max<size_t>(4096u, static_cast<size_t>(param0) + 1u);
        out_bytes = in_bytes;
      } else {
        uint32_t need = (param0 == 0u) ? (4096u * std::max(1u, warmup_groups + repeat_groups))
                                       : std::max(4096u, param0 + 1u);
        wave_stride = (need + 4095u) & ~4095u;
        in_bytes = static_cast<size_t>(grid_x) * waves * wave_stride;
        out_bytes = in_bytes;
      }
      break;
    }
    case KernelKind::Coalesce:
    case KernelKind::CoalesceU16: {
      const uint32_t span = (param0 == 0u) ? 16u : (31u * param0 + 16u);
      uint32_t lstep = 128u;
      while (lstep < span + param1 && lstep < (1u << 20)) lstep <<= 1;
      uint32_t min_ring = lstep * 8u * waves;
      if (wave_stride == 0u) {
        uint32_t p = 4096u;
        while (p < min_ring) p <<= 1;
        wave_stride = p - 1u;
      }
      in_bytes = static_cast<size_t>(wave_stride) + 1u + lstep + param1 + 64u;
      if (entry->kind == KernelKind::CoalesceU16) {
        const uint32_t half = ((param1 & 2u) == 0u) ? (kFillWord & 0xFFFFu) : (kFillWord >> 16);
        want_chk = half + half;
      }
      break;
    }
    case KernelKind::Scratch:
      want_chk = kFillWord + kFillWord;
      break;
    case KernelKind::LDSStore:
    case KernelKind::GL0Inv:
      want_chk = kFillWord;
      break;
    case KernelKind::StoreStrided: {
      const uint32_t pat = (param1 >> 24) & 0x3u;
      const uint32_t rs = param1 & 0x00FFFFFFu;
      const uint32_t op_step = (pat == 0u) ? (8u * rs) : (pat == 1u) ? (16u * rs) : 4096u;
      const size_t ring_b = (param0 == 0u) ? (1u << 20) : (static_cast<size_t>(param0) + 1u);
      out_bytes = ring_b + std::max<size_t>(4096u, op_step);
      want_chk = kFillWord;
      break;
    }
    case KernelKind::TileReuse2D: {
      const uint32_t nm = param0 >> 16;
      const uint32_t nn = param0 & 0xFFFFu;
      const uint32_t kit = (wave_stride == 0u) ? 8u : wave_stride;
      in_bytes = static_cast<size_t>(nm + nn) * kit * 16384u;
      want_chk = kFillWord + kFillWord;
      break;
    }
  }

  uint32_t* d_in = nullptr;
  uint32_t* d_out = nullptr;
  uint64_t* d_cyc = nullptr;
  uint32_t* d_chk = nullptr;
  uint32_t* d_hwid = nullptr;
  check_hip(hipMalloc(&d_in, in_bytes), "hipMalloc d_in");
  check_hip(hipMalloc(&d_out, out_bytes), "hipMalloc d_out");
  check_hip(hipMalloc(&d_cyc, static_cast<size_t>(grid_x) * kMaxWaves * sizeof(uint64_t)), "hipMalloc d_cyc");
  check_hip(hipMalloc(&d_chk, static_cast<size_t>(grid_x) * kMaxWaves * sizeof(uint32_t)), "hipMalloc d_chk");
  check_hip(hipMalloc(&d_hwid, static_cast<size_t>(grid_x) * sizeof(uint32_t)), "hipMalloc d_hwid");

  if (!h_in.empty()) {
    check_hip(hipMemcpy(d_in, h_in.data(), in_bytes, hipMemcpyHostToDevice), "H2D pchase");
  } else {
    // Fast fill with kFillWord via host chunked copy (avoids huge host allocation for 128+ MiB).
    const size_t chunk = std::min<size_t>(in_bytes, 16u * 1024u * 1024u);
    std::vector<uint32_t> tmp(chunk / 4u, kFillWord);
    for (size_t off = 0; off < in_bytes; off += chunk) {
      const size_t n = std::min(chunk, in_bytes - off);
      check_hip(hipMemcpy(reinterpret_cast<uint8_t*>(d_in) + off, tmp.data(), n, hipMemcpyHostToDevice), "H2D fill");
    }
  }
  check_hip(hipMemset(d_out, 0, out_bytes), "memset out");
  check_hip(hipMemset(d_cyc, 0, static_cast<size_t>(grid_x) * kMaxWaves * sizeof(uint64_t)), "memset cyc");
  check_hip(hipMemset(d_chk, 0, static_cast<size_t>(grid_x) * kMaxWaves * sizeof(uint32_t)), "memset chk");
  check_hip(hipMemset(d_hwid, 0, static_cast<size_t>(grid_x) * sizeof(uint32_t)), "memset hwid");

  auto launch = [&]() {
    hipLaunchKernelGGL(entry->fn, dim3(grid_x), dim3(wg_x), 0, 0,
                       d_cyc, d_chk, d_hwid, d_in, d_out,
                       repeat_groups, warmup_groups, active_mask,
                       param0, param1, wave_stride);
  };

  for (uint32_t i = 0; i < host_warmup; ++i) {
    launch();
    check_hip(hipDeviceSynchronize(), "warmup sync");
  }

  hipEvent_t ev0, ev1;
  check_hip(hipEventCreate(&ev0), "ev0");
  check_hip(hipEventCreate(&ev1), "ev1");
  float total_ms = 0.0f;
  for (uint32_t i = 0; i < iters; ++i) {
    check_hip(hipEventRecord(ev0, 0), "rec0");
    launch();
    check_hip(hipEventRecord(ev1, 0), "rec1");
    check_hip(hipEventSynchronize(ev1), "sync1");
    float ms = 0.0f;
    check_hip(hipEventElapsedTime(&ms, ev0, ev1), "elapsed");
    total_ms += ms;
  }
  check_hip(hipEventDestroy(ev0), "d0");
  check_hip(hipEventDestroy(ev1), "d1");

  std::vector<uint64_t> h_cyc(static_cast<size_t>(grid_x) * kMaxWaves, 0);
  std::vector<uint32_t> h_chk(static_cast<size_t>(grid_x) * kMaxWaves, 0);
  std::vector<uint32_t> h_hwid(grid_x, 0);
  check_hip(hipMemcpy(h_cyc.data(), d_cyc, h_cyc.size() * sizeof(uint64_t), hipMemcpyDeviceToHost), "D2H cyc");
  check_hip(hipMemcpy(h_chk.data(), d_chk, h_chk.size() * sizeof(uint32_t), hipMemcpyDeviceToHost), "D2H chk");
  check_hip(hipMemcpy(h_hwid.data(), d_hwid, h_hwid.size() * sizeof(uint32_t), hipMemcpyDeviceToHost), "D2H hwid");

  double mean_cyc = 0.0;
  uint64_t min_cyc = UINT64_MAX, max_cyc = 0;
  uint32_t count = 0;
  for (uint32_t b = 0; b < grid_x; ++b) {
    for (uint32_t w = 0; w < waves; ++w) {
      if (((active_mask >> w) & 1u) == 0u) continue;
      const uint32_t idx = b * kMaxWaves + w;
      const uint64_t c = h_cyc[idx];
      mean_cyc += static_cast<double>(c);
      min_cyc = std::min(min_cyc, c);
      max_cyc = std::max(max_cyc, c);
      ++count;
      if (verify && h_chk[idx] != want_chk) {
        std::fprintf(stderr, "ERROR block=%u wave=%u checksum mismatch: got 0x%x want 0x%x\n",
                     b, w, h_chk[idx], want_chk);
        return 1;
      }
    }
  }
  if (count > 0) mean_cyc /= static_cast<double>(count);

  std::printf("cache_hierarchy_bw_probe: kernel=%s grid=(%u,1,1) block=(%u,1,1) "
              "repeat=%u warmup=%u mask=0x%x param0=0x%x param1=%u wave_stride=%u "
              "in=%zuB out=%zuB avg_ms=%.6f mean_cycles=%.2f min_cycles=%llu max_cycles=%llu\n",
              entry->name, grid_x, wg_x, repeat_groups, warmup_groups, active_mask,
              param0, param1, wave_stride, in_bytes, out_bytes,
              total_ms / static_cast<float>(std::max(1u, iters)), mean_cyc,
              static_cast<unsigned long long>(min_cyc), static_cast<unsigned long long>(max_cyc));
  for (uint32_t b = 0; b < grid_x; ++b) {
    const uint32_t id = h_hwid[b];
    const uint32_t wgp = (id >> 10) & 0xfu;
    const uint32_t sa = (id >> 16) & 0x1u;
    const uint32_t se = (id >> 18) & 0x3u;
    std::printf("block%u: hwid1=0x%x se=%u sa=%u wgp=%u wave0_cycles=%llu\n",
                b, id, se, sa, wgp, static_cast<unsigned long long>(h_cyc[b * kMaxWaves]));
  }

  check_hip(hipFree(d_in), "free in");
  check_hip(hipFree(d_out), "free out");
  check_hip(hipFree(d_cyc), "free cyc");
  check_hip(hipFree(d_chk), "free chk");
  check_hip(hipFree(d_hwid), "free hwid");
  return 0;
}
