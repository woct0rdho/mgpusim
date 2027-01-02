#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kWaveSize = 32;

__device__ __forceinline__ uint32_t read_shader_cycles() {
    uint32_t cyc = 0;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES)\n" : "=s"(cyc));
    return cyc;
}

__device__ __forceinline__ uint32_t read_hw_id1() {
    uint32_t id = 0;
    asm volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID1)\n" : "=s"(id));
    return id;
}

}  // namespace

// ============================================================================
// Study 1: TRANS32 <-> WMMA overlap, cadence, and credit sharing
// ============================================================================

#define S1_CLOBBERS \
    "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", \
    "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", \
    "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", \
    "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", \
    "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", \
    "v56", "v57", "v58", "v59", "v60", "v61", "v62", "v63", \
    "scc"

#define S1_LOOP(BODY) \
    asm volatile( \
        "1:\n" \
        BODY \
        "s_add_u32 %0, %0, -1\n" \
        "s_cmp_lg_u32 %0, 0\n" \
        "s_cbranch_scc1 1b\n" \
        : "+s"(cnt) \
        : \
        : S1_CLOBBERS)

#define W_BF16_C0 "v_wmma_f32_16x16x16_bf16 v[38:45], v[16:23], v[25:32], v[38:45]\n"
#define W_BF16_C1 "v_wmma_f32_16x16x16_bf16 v[46:53], v[16:23], v[25:32], v[46:53]\n"
#define W_F16_C0  "v_wmma_f32_16x16x16_f16  v[38:45], v[16:23], v[25:32], v[38:45]\n"
#define W_F16_C1  "v_wmma_f32_16x16x16_f16  v[46:53], v[16:23], v[25:32], v[46:53]\n"

// Fixed register map for Study 1:
//   A  = v[16:23] (bank 0)
//   B0 = v[24:31] (bank 0), B1 = v[25:32] (bank 1)
//   C0 = v[38:45] (bank 2, banks {2,3}), C1 = v[46:53] (bank 2, banks {2,3})
//   Scratch VALU/TRANS32 = v56..v63 (independent of A, B, C)
extern "C" __global__ void attn_trans_wmma_kernel(
    uint32_t* __restrict__ out,
    uint32_t repeat,
    uint32_t mask,
    uint32_t mode) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave_id = tid >> 5;
    if (((mask >> wave_id) & 1u) == 0u) {
        return;
    }

    // BF16 {0.5, 0.5} = 0x3f003f00; FP16 {0.5, 0.5} = 0x38003800.
    const uint32_t init_ab = (mode == 15) ? 0x38003800u : 0x3f003f00u;
    // FP32 0.25 = 0x3e800000; FP16 {0.25, 0.25} = 0x34003400.
    const uint32_t init_tr = (mode == 2 || mode == 3 || mode == 14) ? 0x34003400u : 0x3e800000u;

    asm volatile(
        "v_mov_b32 v16, %0\n" "v_mov_b32 v17, %0\n" "v_mov_b32 v18, %0\n" "v_mov_b32 v19, %0\n"
        "v_mov_b32 v20, %0\n" "v_mov_b32 v21, %0\n" "v_mov_b32 v22, %0\n" "v_mov_b32 v23, %0\n"
        "v_mov_b32 v24, %0\n" "v_mov_b32 v25, %0\n" "v_mov_b32 v26, %0\n" "v_mov_b32 v27, %0\n"
        "v_mov_b32 v28, %0\n" "v_mov_b32 v29, %0\n" "v_mov_b32 v30, %0\n" "v_mov_b32 v31, %0\n"
        "v_mov_b32 v32, %0\n" "v_mov_b32 v33, %0\n" "v_mov_b32 v34, %0\n" "v_mov_b32 v35, %0\n"
        "v_mov_b32 v38, 0\n"  "v_mov_b32 v39, 0\n"  "v_mov_b32 v40, 0\n"  "v_mov_b32 v41, 0\n"
        "v_mov_b32 v42, 0\n"  "v_mov_b32 v43, 0\n"  "v_mov_b32 v44, 0\n"  "v_mov_b32 v45, 0\n"
        "v_mov_b32 v46, 0\n"  "v_mov_b32 v47, 0\n"  "v_mov_b32 v48, 0\n"  "v_mov_b32 v49, 0\n"
        "v_mov_b32 v50, 0\n"  "v_mov_b32 v51, 0\n"  "v_mov_b32 v52, 0\n"  "v_mov_b32 v53, 0\n"
        "v_mov_b32 v56, %1\n" "v_mov_b32 v57, %1\n" "v_mov_b32 v58, %1\n" "v_mov_b32 v59, %1\n"
        "v_mov_b32 v60, %1\n" "v_mov_b32 v61, %1\n" "v_mov_b32 v62, %1\n" "v_mov_b32 v63, %1\n"
        : : "v"(init_ab), "v"(init_tr)
        : S1_CLOBBERS);

    const uint32_t t0 = read_shader_cycles();
    uint32_t cnt = repeat;

    switch (mode) {
        case 0: // 8x independent v_exp_f32_e32 (rate)
            S1_LOOP(
                "v_exp_f32_e32 v56, v16\n" "v_exp_f32_e32 v57, v17\n"
                "v_exp_f32_e32 v58, v18\n" "v_exp_f32_e32 v59, v19\n"
                "v_exp_f32_e32 v60, v20\n" "v_exp_f32_e32 v61, v21\n"
                "v_exp_f32_e32 v62, v22\n" "v_exp_f32_e32 v63, v23\n");
            break;
        case 1: // 8x dependent v_exp_f32_e32 (RAW latency)
            S1_LOOP(
                "v_exp_f32_e32 v56, v56\n" "v_exp_f32_e32 v56, v56\n"
                "v_exp_f32_e32 v56, v56\n" "v_exp_f32_e32 v56, v56\n"
                "v_exp_f32_e32 v56, v56\n" "v_exp_f32_e32 v56, v56\n"
                "v_exp_f32_e32 v56, v56\n" "v_exp_f32_e32 v56, v56\n");
            break;
        case 2: // 8x independent v_exp_f16_e32 (True16 rate)
            S1_LOOP(
                "v_exp_f16_e32 v56.l, v56.h\n" "v_exp_f16_e32 v57.l, v57.h\n"
                "v_exp_f16_e32 v58.l, v58.h\n" "v_exp_f16_e32 v59.l, v59.h\n"
                "v_exp_f16_e32 v60.l, v60.h\n" "v_exp_f16_e32 v61.l, v61.h\n"
                "v_exp_f16_e32 v62.l, v62.h\n" "v_exp_f16_e32 v63.l, v63.h\n");
            break;
        case 3: // 8x dependent v_exp_f16_e32 (RAW latency)
            S1_LOOP(
                "v_exp_f16_e32 v56.l, v56.l\n" "v_exp_f16_e32 v56.l, v56.l\n"
                "v_exp_f16_e32 v56.l, v56.l\n" "v_exp_f16_e32 v56.l, v56.l\n"
                "v_exp_f16_e32 v56.l, v56.l\n" "v_exp_f16_e32 v56.l, v56.l\n"
                "v_exp_f16_e32 v56.l, v56.l\n" "v_exp_f16_e32 v56.l, v56.l\n");
            break;
        case 4: // 8x independent v_exp_f32_e64 with neg modifier
            S1_LOOP(
                "v_exp_f32_e64 v56, -v16\n" "v_exp_f32_e64 v57, -v17\n"
                "v_exp_f32_e64 v58, -v18\n" "v_exp_f32_e64 v59, -v19\n"
                "v_exp_f32_e64 v60, -v20\n" "v_exp_f32_e64 v61, -v21\n"
                "v_exp_f32_e64 v62, -v22\n" "v_exp_f32_e64 v63, -v23\n");
            break;
        case 5: // 8x independent v_rcp_f32 + v_log_f32 mix
            S1_LOOP(
                "v_rcp_f32_e32 v56, v16\n" "v_log_f32_e32 v57, v17\n"
                "v_rcp_f32_e32 v58, v18\n" "v_log_f32_e32 v59, v19\n"
                "v_rcp_f32_e32 v60, v20\n" "v_log_f32_e32 v61, v21\n"
                "v_rcp_f32_e32 v62, v22\n" "v_log_f32_e32 v63, v23\n");
            break;
        case 6: // 4x conflict-free BF16 WMMA (A=b0, B=b1, C=b2 alternating)
            S1_LOOP(W_BF16_C0 W_BF16_C1 W_BF16_C0 W_BF16_C1);
            break;
        case 7: // 4x BF16 WMMA literal-0 C, conflict-free A=b0 B=b1
            S1_LOOP(
                "v_wmma_f32_16x16x16_bf16 v[38:45], v[16:23], v[25:32], 0\n"
                "v_wmma_f32_16x16x16_bf16 v[46:53], v[16:23], v[25:32], 0\n"
                "v_wmma_f32_16x16x16_bf16 v[38:45], v[16:23], v[25:32], 0\n"
                "v_wmma_f32_16x16x16_bf16 v[46:53], v[16:23], v[25:32], 0\n");
            break;
        case 8: // 4x BF16 WMMA literal-0 C, colliding A=b0 B=b0 (v16, v24)
            S1_LOOP(
                "v_wmma_f32_16x16x16_bf16 v[38:45], v[16:23], v[24:31], 0\n"
                "v_wmma_f32_16x16x16_bf16 v[46:53], v[16:23], v[24:31], 0\n"
                "v_wmma_f32_16x16x16_bf16 v[38:45], v[16:23], v[24:31], 0\n"
                "v_wmma_f32_16x16x16_bf16 v[46:53], v[16:23], v[24:31], 0\n");
            break;
        case 9: // 4x BF16 WMMA conflict-free C-reuse (same C0 every WMMA)
            S1_LOOP(W_BF16_C0 W_BF16_C0 W_BF16_C0 W_BF16_C0);
            break;
        case 10: // 4x (1 BF16 WMMA + 1 v_exp_f32 independent)
            S1_LOOP(
                W_BF16_C0 "v_exp_f32_e32 v56, v57\n"
                W_BF16_C1 "v_exp_f32_e32 v58, v59\n"
                W_BF16_C0 "v_exp_f32_e32 v60, v61\n"
                W_BF16_C1 "v_exp_f32_e32 v62, v63\n");
            break;
        case 11: // 4x (1 BF16 WMMA + 2 v_exp_f32 independent)
            S1_LOOP(
                W_BF16_C0 "v_exp_f32_e32 v56, v16\n" "v_exp_f32_e32 v57, v17\n"
                W_BF16_C1 "v_exp_f32_e32 v58, v18\n" "v_exp_f32_e32 v59, v19\n"
                W_BF16_C0 "v_exp_f32_e32 v60, v20\n" "v_exp_f32_e32 v61, v21\n"
                W_BF16_C1 "v_exp_f32_e32 v62, v22\n" "v_exp_f32_e32 v63, v23\n");
            break;
        case 12: // 4x (1 BF16 WMMA + 4 v_exp_f32 independent)
            S1_LOOP(
                W_BF16_C0 "v_exp_f32_e32 v56, v16\n" "v_exp_f32_e32 v57, v17\n"
                          "v_exp_f32_e32 v58, v18\n" "v_exp_f32_e32 v59, v19\n"
                W_BF16_C1 "v_exp_f32_e32 v60, v20\n" "v_exp_f32_e32 v61, v21\n"
                          "v_exp_f32_e32 v62, v22\n" "v_exp_f32_e32 v63, v23\n"
                W_BF16_C0 "v_exp_f32_e32 v56, v16\n" "v_exp_f32_e32 v57, v17\n"
                          "v_exp_f32_e32 v58, v18\n" "v_exp_f32_e32 v59, v19\n"
                W_BF16_C1 "v_exp_f32_e32 v60, v20\n" "v_exp_f32_e32 v61, v21\n"
                          "v_exp_f32_e32 v62, v22\n" "v_exp_f32_e32 v63, v23\n");
            break;
        case 13: // 4x (1 BF16 WMMA + 8 v_exp_f32 independent)
            S1_LOOP(
                W_BF16_C0 "v_exp_f32_e32 v56, v16\n" "v_exp_f32_e32 v57, v17\n"
                          "v_exp_f32_e32 v58, v18\n" "v_exp_f32_e32 v59, v19\n"
                          "v_exp_f32_e32 v60, v20\n" "v_exp_f32_e32 v61, v21\n"
                          "v_exp_f32_e32 v62, v22\n" "v_exp_f32_e32 v63, v23\n"
                W_BF16_C1 "v_exp_f32_e32 v56, v16\n" "v_exp_f32_e32 v57, v17\n"
                          "v_exp_f32_e32 v58, v18\n" "v_exp_f32_e32 v59, v19\n"
                          "v_exp_f32_e32 v60, v20\n" "v_exp_f32_e32 v61, v21\n"
                          "v_exp_f32_e32 v62, v22\n" "v_exp_f32_e32 v63, v23\n"
                W_BF16_C0 "v_exp_f32_e32 v56, v16\n" "v_exp_f32_e32 v57, v17\n"
                          "v_exp_f32_e32 v58, v18\n" "v_exp_f32_e32 v59, v19\n"
                          "v_exp_f32_e32 v60, v20\n" "v_exp_f32_e32 v61, v21\n"
                          "v_exp_f32_e32 v62, v22\n" "v_exp_f32_e32 v63, v23\n"
                W_BF16_C1 "v_exp_f32_e32 v56, v16\n" "v_exp_f32_e32 v57, v17\n"
                          "v_exp_f32_e32 v58, v18\n" "v_exp_f32_e32 v59, v19\n"
                          "v_exp_f32_e32 v60, v20\n" "v_exp_f32_e32 v61, v21\n"
                          "v_exp_f32_e32 v62, v22\n" "v_exp_f32_e32 v63, v23\n");
            break;
        case 14: // 4x (1 BF16 WMMA + 4 v_exp_f16 independent)
            S1_LOOP(
                W_BF16_C0 "v_exp_f16_e32 v56.l, v56.h\n" "v_exp_f16_e32 v57.l, v57.h\n"
                          "v_exp_f16_e32 v58.l, v58.h\n" "v_exp_f16_e32 v59.l, v59.h\n"
                W_BF16_C1 "v_exp_f16_e32 v60.l, v60.h\n" "v_exp_f16_e32 v61.l, v61.h\n"
                          "v_exp_f16_e32 v62.l, v62.h\n" "v_exp_f16_e32 v63.l, v63.h\n"
                W_BF16_C0 "v_exp_f16_e32 v56.l, v56.h\n" "v_exp_f16_e32 v57.l, v57.h\n"
                          "v_exp_f16_e32 v58.l, v58.h\n" "v_exp_f16_e32 v59.l, v59.h\n"
                W_BF16_C1 "v_exp_f16_e32 v60.l, v60.h\n" "v_exp_f16_e32 v61.l, v61.h\n"
                          "v_exp_f16_e32 v62.l, v62.h\n" "v_exp_f16_e32 v63.l, v63.h\n");
            break;
        case 15: // 4x (1 F16 WMMA + 4 v_exp_f32 independent)
            S1_LOOP(
                W_F16_C0 "v_exp_f32_e32 v56, v16\n" "v_exp_f32_e32 v57, v17\n"
                         "v_exp_f32_e32 v58, v18\n" "v_exp_f32_e32 v59, v19\n"
                W_F16_C1 "v_exp_f32_e32 v60, v20\n" "v_exp_f32_e32 v61, v21\n"
                         "v_exp_f32_e32 v62, v22\n" "v_exp_f32_e32 v63, v23\n"
                W_F16_C0 "v_exp_f32_e32 v56, v16\n" "v_exp_f32_e32 v57, v17\n"
                         "v_exp_f32_e32 v58, v18\n" "v_exp_f32_e32 v59, v19\n"
                W_F16_C1 "v_exp_f32_e32 v60, v20\n" "v_exp_f32_e32 v61, v21\n"
                         "v_exp_f32_e32 v62, v22\n" "v_exp_f32_e32 v63, v23\n");
            break;
        case 16: // 4x (1 BF16 WMMA + 4 v_rcp_f32 independent)
            S1_LOOP(
                W_BF16_C0 "v_rcp_f32_e32 v56, v16\n" "v_rcp_f32_e32 v57, v17\n"
                          "v_rcp_f32_e32 v58, v18\n" "v_rcp_f32_e32 v59, v19\n"
                W_BF16_C1 "v_rcp_f32_e32 v60, v20\n" "v_rcp_f32_e32 v61, v21\n"
                          "v_rcp_f32_e32 v62, v22\n" "v_rcp_f32_e32 v63, v23\n"
                W_BF16_C0 "v_rcp_f32_e32 v56, v16\n" "v_rcp_f32_e32 v57, v17\n"
                          "v_rcp_f32_e32 v58, v18\n" "v_rcp_f32_e32 v59, v19\n"
                W_BF16_C1 "v_rcp_f32_e32 v60, v20\n" "v_rcp_f32_e32 v61, v21\n"
                          "v_rcp_f32_e32 v62, v22\n" "v_rcp_f32_e32 v63, v23\n");
            break;
        case 17: // Control: 4x (1 BF16 WMMA + 4 v_fma_f32 independent)
            S1_LOOP(
                W_BF16_C0 "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                W_BF16_C1 "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                W_BF16_C0 "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                W_BF16_C1 "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n");
            break;
        case 18: // 3-way: 4x (1 BF16 WMMA + 2 v_exp_f32 + 2 v_fma_f32)
            S1_LOOP(
                W_BF16_C0 "v_exp_f32_e32 v56, v16\n" "v_fma_f32 v57, v58, v59, v57\n"
                          "v_exp_f32_e32 v60, v17\n" "v_fma_f32 v61, v62, v63, v61\n"
                W_BF16_C1 "v_exp_f32_e32 v56, v18\n" "v_fma_f32 v57, v58, v59, v57\n"
                          "v_exp_f32_e32 v60, v19\n" "v_fma_f32 v61, v62, v63, v61\n"
                W_BF16_C0 "v_exp_f32_e32 v56, v20\n" "v_fma_f32 v57, v58, v59, v57\n"
                          "v_exp_f32_e32 v60, v21\n" "v_fma_f32 v61, v62, v63, v61\n"
                W_BF16_C1 "v_exp_f32_e32 v56, v22\n" "v_fma_f32 v57, v58, v59, v57\n"
                          "v_exp_f32_e32 v60, v23\n" "v_fma_f32 v61, v62, v63, v61\n");
            break;
        case 19: // Burst separation: 4x (4 v_exp_f32 + 1 BF16 WMMA + 4 v_fma_f32)
            S1_LOOP(
                "v_exp_f32_e32 v56, v16\n" "v_exp_f32_e32 v57, v17\n"
                "v_exp_f32_e32 v58, v18\n" "v_exp_f32_e32 v59, v19\n"
                W_BF16_C0
                "v_fma_f32 v60, v61, v62, v60\n" "v_fma_f32 v61, v62, v63, v61\n"
                "v_fma_f32 v62, v63, v60, v62\n" "v_fma_f32 v63, v60, v61, v63\n"
                "v_exp_f32_e32 v56, v16\n" "v_exp_f32_e32 v57, v17\n"
                "v_exp_f32_e32 v58, v18\n" "v_exp_f32_e32 v59, v19\n"
                W_BF16_C1
                "v_fma_f32 v60, v61, v62, v60\n" "v_fma_f32 v61, v62, v63, v61\n"
                "v_fma_f32 v62, v63, v60, v62\n" "v_fma_f32 v63, v60, v61, v63\n"
                "v_exp_f32_e32 v56, v16\n" "v_exp_f32_e32 v57, v17\n"
                "v_exp_f32_e32 v58, v18\n" "v_exp_f32_e32 v59, v19\n"
                W_BF16_C0
                "v_fma_f32 v60, v61, v62, v60\n" "v_fma_f32 v61, v62, v63, v61\n"
                "v_fma_f32 v62, v63, v60, v62\n" "v_fma_f32 v63, v60, v61, v63\n"
                "v_exp_f32_e32 v56, v16\n" "v_exp_f32_e32 v57, v17\n"
                "v_exp_f32_e32 v58, v18\n" "v_exp_f32_e32 v59, v19\n"
                W_BF16_C1
                "v_fma_f32 v60, v61, v62, v60\n" "v_fma_f32 v61, v62, v63, v61\n"
                "v_fma_f32 v62, v63, v60, v62\n" "v_fma_f32 v63, v60, v61, v63\n");
            break;
        default:
            break;
    }

    const uint32_t t1 = read_shader_cycles();
    uint32_t chk = 0;
    asm volatile(
        "v_add_nc_u32 %0, v38, v46\n"
        "v_xor_b32 %0, %0, v56\n"
        "v_add_nc_u32 %0, %0, v60\n"
        "v_xor_b32 %0, %0, v57\n"
        : "=v"(chk));
    if (lane == 0) {
        const uint32_t wg_waves = blockDim.x >> 5;
        const uint32_t gid = blockIdx.x * wg_waves + wave_id;
        out[gid * 4u + 0u] = t1 - t0;
        out[gid * 4u + 1u] = chk;
        out[gid * 4u + 2u] = read_hw_id1();
        out[gid * 4u + 3u] = gid;
    }
}

// ============================================================================
// Study 2: Softmax / transpose VALU & cross-lane ops + multi-wave WMMA+VALU
// ============================================================================

#define S2_CLOBBERS \
    S1_CLOBBERS, "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27", "vcc"

#define S2_LOOP(BODY) \
    asm volatile( \
        "1:\n" \
        BODY \
        "s_add_u32 %0, %0, -1\n" \
        "s_cmp_lg_u32 %0, 0\n" \
        "s_cbranch_scc1 1b\n" \
        : "+s"(cnt) \
        : \
        : S2_CLOBBERS)

extern "C" __global__ __launch_bounds__(512, 2) void attn_softmax_valu_kernel(
    uint32_t* __restrict__ out,
    uint32_t repeat,
    uint32_t mask,
    uint32_t mode) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave_id = tid >> 5;
    if (((mask >> wave_id) & 1u) == 0u) {
        return;
    }

    const uint32_t init_ab = 0x3f003f00u;  // BF16 {0.5, 0.5}
    const uint32_t init_val = 0x3f800000u + (lane << 16);
    asm volatile(
        "s_mov_b32 s20, 0x76543210\n"
        "s_mov_b32 s21, 0xfedcba98\n"
        "s_mov_b32 s22, 0\n"
        "s_mov_b32 s23, 0\n"
        "s_mov_b32 s24, 0\n"
        "s_mov_b32 s25, 0\n"
        "s_mov_b32 s26, 0\n"
        "s_mov_b32 s27, 0\n"
        "v_mov_b32 v16, %0\n" "v_mov_b32 v17, %0\n" "v_mov_b32 v18, %0\n" "v_mov_b32 v19, %0\n"
        "v_mov_b32 v20, %0\n" "v_mov_b32 v21, %0\n" "v_mov_b32 v22, %0\n" "v_mov_b32 v23, %0\n"
        "v_mov_b32 v25, %0\n" "v_mov_b32 v26, %0\n" "v_mov_b32 v27, %0\n" "v_mov_b32 v28, %0\n"
        "v_mov_b32 v29, %0\n" "v_mov_b32 v30, %0\n" "v_mov_b32 v31, %0\n" "v_mov_b32 v32, %0\n"
        "v_mov_b32 v38, 0\n"  "v_mov_b32 v39, 0\n"  "v_mov_b32 v40, 0\n"  "v_mov_b32 v41, 0\n"
        "v_mov_b32 v42, 0\n"  "v_mov_b32 v43, 0\n"  "v_mov_b32 v44, 0\n"  "v_mov_b32 v45, 0\n"
        "v_mov_b32 v46, 0\n"  "v_mov_b32 v47, 0\n"  "v_mov_b32 v48, 0\n"  "v_mov_b32 v49, 0\n"
        "v_mov_b32 v50, 0\n"  "v_mov_b32 v51, 0\n"  "v_mov_b32 v52, 0\n"  "v_mov_b32 v53, 0\n"
        "v_mov_b32 v56, %1\n" "v_mov_b32 v57, %1\n" "v_mov_b32 v58, %1\n" "v_mov_b32 v59, %1\n"
        "v_mov_b32 v60, %1\n" "v_mov_b32 v61, %1\n" "v_mov_b32 v62, %1\n" "v_mov_b32 v63, %1\n"
        "v_cmp_lt_u32_e32 vcc_lo, 16, v56\n"
        : : "v"(init_ab), "v"(init_val)
        : S2_CLOBBERS);

    const uint32_t t0 = read_shader_cycles();
    uint32_t cnt = repeat;

    switch (mode) {
        case 0: // 8x independent v_permlanex16_b32 (rate)
            S2_LOOP(
                "v_permlanex16_b32 v56, v16, s20, s21 op_sel:[0,1]\n"
                "v_permlanex16_b32 v57, v17, s20, s21 op_sel:[0,1]\n"
                "v_permlanex16_b32 v58, v18, s20, s21 op_sel:[0,1]\n"
                "v_permlanex16_b32 v59, v19, s20, s21 op_sel:[0,1]\n"
                "v_permlanex16_b32 v60, v20, s20, s21 op_sel:[0,1]\n"
                "v_permlanex16_b32 v61, v21, s20, s21 op_sel:[0,1]\n"
                "v_permlanex16_b32 v62, v22, s20, s21 op_sel:[0,1]\n"
                "v_permlanex16_b32 v63, v23, s20, s21 op_sel:[0,1]\n");
            break;
        case 1: // 8x dependent v_permlanex16_b32 (RAW latency)
            S2_LOOP(
                "v_permlanex16_b32 v56, v56, s20, s21 op_sel:[0,1]\n"
                "v_permlanex16_b32 v56, v56, s20, s21 op_sel:[0,1]\n"
                "v_permlanex16_b32 v56, v56, s20, s21 op_sel:[0,1]\n"
                "v_permlanex16_b32 v56, v56, s20, s21 op_sel:[0,1]\n"
                "v_permlanex16_b32 v56, v56, s20, s21 op_sel:[0,1]\n"
                "v_permlanex16_b32 v56, v56, s20, s21 op_sel:[0,1]\n"
                "v_permlanex16_b32 v56, v56, s20, s21 op_sel:[0,1]\n"
                "v_permlanex16_b32 v56, v56, s20, s21 op_sel:[0,1]\n");
            break;
        case 2: // 8x independent v_readlane_b32 (distinct SGPRs, rate)
            S2_LOOP(
                "v_readlane_b32 s20, v56, 0\n" "v_readlane_b32 s21, v57, 1\n"
                "v_readlane_b32 s22, v58, 2\n" "v_readlane_b32 s23, v59, 3\n"
                "v_readlane_b32 s24, v60, 4\n" "v_readlane_b32 s25, v61, 5\n"
                "v_readlane_b32 s26, v62, 6\n" "v_readlane_b32 s27, v63, 7\n");
            break;
        case 3: // 4x (v_readlane_b32 -> s_add_u32 -> v_xor_b32): VA_SDST into SALU
            S2_LOOP(
                "v_readlane_b32 s22, v56, 3\n" "s_add_u32 s22, s22, 1\n" "v_xor_b32 v56, s22, v56\n"
                "v_readlane_b32 s23, v57, 4\n" "s_add_u32 s23, s23, 1\n" "v_xor_b32 v57, s23, v57\n"
                "v_readlane_b32 s24, v58, 5\n" "s_add_u32 s24, s24, 1\n" "v_xor_b32 v58, s24, v58\n"
                "v_readlane_b32 s25, v59, 6\n" "s_add_u32 s25, s25, 1\n" "v_xor_b32 v59, s25, v59\n");
            break;
        case 4: // 4x (v_readlane_b32 -> v_xor_b32): VA_SDST into VALU SGPR consumer
            S2_LOOP(
                "v_readlane_b32 s22, v56, 3\n" "v_xor_b32 v56, s22, v56\n"
                "v_readlane_b32 s23, v57, 4\n" "v_xor_b32 v57, s23, v57\n"
                "v_readlane_b32 s24, v58, 5\n" "v_xor_b32 v58, s24, v58\n"
                "v_readlane_b32 s25, v59, 6\n" "v_xor_b32 v59, s25, v59\n");
            break;
        case 5: // 4x (v_readfirstlane_b32 -> s_add_u32 -> v_xor_b32): VA_SDST into SALU
            S2_LOOP(
                "v_readfirstlane_b32 s22, v56\n" "s_add_u32 s22, s22, 1\n" "v_xor_b32 v56, s22, v56\n"
                "v_readfirstlane_b32 s23, v57\n" "s_add_u32 s23, s23, 1\n" "v_xor_b32 v57, s23, v57\n"
                "v_readfirstlane_b32 s24, v58\n" "s_add_u32 s24, s24, 1\n" "v_xor_b32 v58, s24, v58\n"
                "v_readfirstlane_b32 s25, v59\n" "s_add_u32 s25, s25, 1\n" "v_xor_b32 v59, s25, v59\n");
            break;
        case 6: // 8x independent v_perm_b32 (rate)
            S2_LOOP(
                "v_perm_b32 v56, v16, v17, 0x05040100\n" "v_perm_b32 v57, v17, v18, 0x07060302\n"
                "v_perm_b32 v58, v18, v19, 0x05040100\n" "v_perm_b32 v59, v19, v20, 0x07060302\n"
                "v_perm_b32 v60, v20, v21, 0x05040100\n" "v_perm_b32 v61, v21, v22, 0x07060302\n"
                "v_perm_b32 v62, v22, v23, 0x05040100\n" "v_perm_b32 v63, v23, v16, 0x07060302\n");
            break;
        case 7: // 8x dependent v_perm_b32 (RAW latency)
            S2_LOOP(
                "v_perm_b32 v56, v56, v17, 0x05040100\n" "v_perm_b32 v56, v56, v17, 0x07060302\n"
                "v_perm_b32 v56, v56, v17, 0x05040100\n" "v_perm_b32 v56, v56, v17, 0x07060302\n"
                "v_perm_b32 v56, v56, v17, 0x05040100\n" "v_perm_b32 v56, v56, v17, 0x07060302\n"
                "v_perm_b32 v56, v56, v17, 0x05040100\n" "v_perm_b32 v56, v56, v17, 0x07060302\n");
            break;
        case 8: // 8x independent v_max3_f32 (rate)
            S2_LOOP(
                "v_max3_f32 v56, v16, v17, v18\n" "v_max3_f32 v57, v17, v18, v19\n"
                "v_max3_f32 v58, v18, v19, v20\n" "v_max3_f32 v59, v19, v20, v21\n"
                "v_max3_f32 v60, v20, v21, v22\n" "v_max3_f32 v61, v21, v22, v23\n"
                "v_max3_f32 v62, v22, v23, v16\n" "v_max3_f32 v63, v23, v16, v17\n");
            break;
        case 9: // 8x dependent v_max3_f32 (RAW latency)
            S2_LOOP(
                "v_max3_f32 v56, v56, v17, v18\n" "v_max3_f32 v56, v56, v17, v18\n"
                "v_max3_f32 v56, v56, v17, v18\n" "v_max3_f32 v56, v56, v17, v18\n"
                "v_max3_f32 v56, v56, v17, v18\n" "v_max3_f32 v56, v56, v17, v18\n"
                "v_max3_f32 v56, v56, v17, v18\n" "v_max3_f32 v56, v56, v17, v18\n");
            break;
        case 10: // 8x independent 3-src int VALU (add3, and_or, or3, xad)
            S2_LOOP(
                "v_add3_u32 v56, v16, v17, v18\n"   "v_and_or_b32 v57, v17, v18, v19\n"
                "v_or3_b32 v58, v18, v19, v20\n"    "v_xad_u32 v59, v19, v20, v21\n"
                "v_add3_u32 v60, v20, v21, v22\n"   "v_and_or_b32 v61, v21, v22, v23\n"
                "v_or3_b32 v62, v22, v23, v16\n"    "v_xad_u32 v63, v23, v16, v17\n");
            break;
        case 11: // 8x dependent v_xad_u32 (RAW latency)
            S2_LOOP(
                "v_xad_u32 v56, v56, v17, v18\n" "v_xad_u32 v56, v56, v17, v18\n"
                "v_xad_u32 v56, v56, v17, v18\n" "v_xad_u32 v56, v56, v17, v18\n"
                "v_xad_u32 v56, v56, v17, v18\n" "v_xad_u32 v56, v56, v17, v18\n"
                "v_xad_u32 v56, v56, v17, v18\n" "v_xad_u32 v56, v56, v17, v18\n");
            break;
        case 12: // 8x independent softmax VOPD pairs (cndmask, max, add/sub, mul)
            S2_LOOP(
                "v_dual_cndmask_b32 v56, v16, v17 :: v_dual_and_b32 v57, 0x78, v18\n"
                "v_dual_max_f32 v58, v19, v20 :: v_dual_max_f32 v59, v21, v22\n"
                "v_dual_add_f32 v60, v16, v17 :: v_dual_sub_f32 v61, v18, v19\n"
                "v_dual_mul_f32 v62, v20, v21 :: v_dual_mul_f32 v63, v22, v23\n"
                "v_dual_cndmask_b32 v56, v16, v17 :: v_dual_and_b32 v57, 0x78, v18\n"
                "v_dual_max_f32 v58, v19, v20 :: v_dual_max_f32 v59, v21, v22\n"
                "v_dual_add_f32 v60, v16, v17 :: v_dual_sub_f32 v61, v18, v19\n"
                "v_dual_mul_f32 v62, v20, v21 :: v_dual_mul_f32 v63, v22, v23\n");
            break;
        case 13: // 8x independent v_mov_b16_e64 (True16 transpose move)
            S2_LOOP(
                "v_mov_b16_e64 v56.l, v16.h op_sel:[1,0]\n" "v_mov_b16_e64 v57.l, v17.h op_sel:[1,0]\n"
                "v_mov_b16_e64 v58.l, v18.h op_sel:[1,0]\n" "v_mov_b16_e64 v59.l, v19.h op_sel:[1,0]\n"
                "v_mov_b16_e64 v60.l, v20.h op_sel:[1,0]\n" "v_mov_b16_e64 v61.l, v21.h op_sel:[1,0]\n"
                "v_mov_b16_e64 v62.l, v22.h op_sel:[1,0]\n" "v_mov_b16_e64 v63.l, v23.h op_sel:[1,0]\n");
            break;
        case 14: // 4x (1 BF16 WMMA + 0 VALU) - multi-wave occupancy baseline
            S2_LOOP(W_BF16_C0 W_BF16_C1 W_BF16_C0 W_BF16_C1);
            break;
        case 15: // 4x (1 BF16 WMMA + 4 v_fma_f32)
            S2_LOOP(
                W_BF16_C0 "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                W_BF16_C1 "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                W_BF16_C0 "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                W_BF16_C1 "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n");
            break;
        case 16: // 4x (1 BF16 WMMA + 8 v_fma_f32)
            S2_LOOP(
                W_BF16_C0 "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                          "v_fma_f32 v57, v58, v59, v57\n" "v_fma_f32 v60, v61, v62, v60\n"
                          "v_fma_f32 v63, v56, v58, v63\n" "v_fma_f32 v61, v59, v62, v61\n"
                W_BF16_C1 "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                          "v_fma_f32 v57, v58, v59, v57\n" "v_fma_f32 v60, v61, v62, v60\n"
                          "v_fma_f32 v63, v56, v58, v63\n" "v_fma_f32 v61, v59, v62, v61\n"
                W_BF16_C0 "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                          "v_fma_f32 v57, v58, v59, v57\n" "v_fma_f32 v60, v61, v62, v60\n"
                          "v_fma_f32 v63, v56, v58, v63\n" "v_fma_f32 v61, v59, v62, v61\n"
                W_BF16_C1 "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                          "v_fma_f32 v57, v58, v59, v57\n" "v_fma_f32 v60, v61, v62, v60\n"
                          "v_fma_f32 v63, v56, v58, v63\n" "v_fma_f32 v61, v59, v62, v61\n");
            break;
        case 17: // 4x (1 BF16 WMMA + 16 v_fma_f32)
            S2_LOOP(
                W_BF16_C0 "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                          "v_fma_f32 v57, v58, v59, v57\n" "v_fma_f32 v60, v61, v62, v60\n"
                          "v_fma_f32 v63, v56, v58, v63\n" "v_fma_f32 v61, v59, v62, v61\n"
                          "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                          "v_fma_f32 v57, v58, v59, v57\n" "v_fma_f32 v60, v61, v62, v60\n"
                          "v_fma_f32 v63, v56, v58, v63\n" "v_fma_f32 v61, v59, v62, v61\n"
                W_BF16_C1 "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                          "v_fma_f32 v57, v58, v59, v57\n" "v_fma_f32 v60, v61, v62, v60\n"
                          "v_fma_f32 v63, v56, v58, v63\n" "v_fma_f32 v61, v59, v62, v61\n"
                          "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                          "v_fma_f32 v57, v58, v59, v57\n" "v_fma_f32 v60, v61, v62, v60\n"
                          "v_fma_f32 v63, v56, v58, v63\n" "v_fma_f32 v61, v59, v62, v61\n"
                W_BF16_C0 "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                          "v_fma_f32 v57, v58, v59, v57\n" "v_fma_f32 v60, v61, v62, v60\n"
                          "v_fma_f32 v63, v56, v58, v63\n" "v_fma_f32 v61, v59, v62, v61\n"
                          "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                          "v_fma_f32 v57, v58, v59, v57\n" "v_fma_f32 v60, v61, v62, v60\n"
                          "v_fma_f32 v63, v56, v58, v63\n" "v_fma_f32 v61, v59, v62, v61\n"
                W_BF16_C1 "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                          "v_fma_f32 v57, v58, v59, v57\n" "v_fma_f32 v60, v61, v62, v60\n"
                          "v_fma_f32 v63, v56, v58, v63\n" "v_fma_f32 v61, v59, v62, v61\n"
                          "v_fma_f32 v56, v57, v58, v56\n" "v_fma_f32 v59, v60, v61, v59\n"
                          "v_fma_f32 v62, v63, v57, v62\n" "v_fma_f32 v58, v61, v63, v58\n"
                          "v_fma_f32 v57, v58, v59, v57\n" "v_fma_f32 v60, v61, v62, v60\n"
                          "v_fma_f32 v63, v56, v58, v63\n" "v_fma_f32 v61, v59, v62, v61\n");
            break;
        case 18: // 4x (1 BF16 WMMA + 8 mixed softmax ops)
            S2_LOOP(
                W_BF16_C0 "v_max3_f32 v56, v16, v17, v18\n"
                          "v_max3_f32 v57, v19, v20, v21\n"
                          "v_permlanex16_b32 v58, v16, s20, s21 op_sel:[0,1]\n"
                          "v_permlanex16_b32 v59, v17, s20, s21 op_sel:[0,1]\n"
                          "v_perm_b32 v60, v18, v19, 0x05040100\n"
                          "v_perm_b32 v61, v20, v21, 0x07060302\n"
                          "v_dual_mul_f32 v62, v16, v17 :: v_dual_mul_f32 v63, v18, v19\n"
                          "v_dual_add_f32 v56, v56, v57 :: v_dual_sub_f32 v57, v61, v60\n"
                W_BF16_C1 "v_max3_f32 v56, v16, v17, v18\n"
                          "v_max3_f32 v57, v19, v20, v21\n"
                          "v_permlanex16_b32 v58, v16, s20, s21 op_sel:[0,1]\n"
                          "v_permlanex16_b32 v59, v17, s20, s21 op_sel:[0,1]\n"
                          "v_perm_b32 v60, v18, v19, 0x05040100\n"
                          "v_perm_b32 v61, v20, v21, 0x07060302\n"
                          "v_dual_mul_f32 v62, v16, v17 :: v_dual_mul_f32 v63, v18, v19\n"
                          "v_dual_add_f32 v56, v56, v57 :: v_dual_sub_f32 v57, v61, v60\n"
                W_BF16_C0 "v_max3_f32 v56, v16, v17, v18\n"
                          "v_max3_f32 v57, v19, v20, v21\n"
                          "v_permlanex16_b32 v58, v16, s20, s21 op_sel:[0,1]\n"
                          "v_permlanex16_b32 v59, v17, s20, s21 op_sel:[0,1]\n"
                          "v_perm_b32 v60, v18, v19, 0x05040100\n"
                          "v_perm_b32 v61, v20, v21, 0x07060302\n"
                          "v_dual_mul_f32 v62, v16, v17 :: v_dual_mul_f32 v63, v18, v19\n"
                          "v_dual_add_f32 v56, v56, v57 :: v_dual_sub_f32 v57, v61, v60\n"
                W_BF16_C1 "v_max3_f32 v56, v16, v17, v18\n"
                          "v_max3_f32 v57, v19, v20, v21\n"
                          "v_permlanex16_b32 v58, v16, s20, s21 op_sel:[0,1]\n"
                          "v_permlanex16_b32 v59, v17, s20, s21 op_sel:[0,1]\n"
                          "v_perm_b32 v60, v18, v19, 0x05040100\n"
                          "v_perm_b32 v61, v20, v21, 0x07060302\n"
                          "v_dual_mul_f32 v62, v16, v17 :: v_dual_mul_f32 v63, v18, v19\n"
                          "v_dual_add_f32 v56, v56, v57 :: v_dual_sub_f32 v57, v61, v60\n");
            break;
        case 19: // 4x (1 BF16 WMMA + 4 v_permlanex16_b32)
            S2_LOOP(
                W_BF16_C0 "v_permlanex16_b32 v56, v16, s20, s21 op_sel:[0,1]\n"
                          "v_permlanex16_b32 v57, v17, s20, s21 op_sel:[0,1]\n"
                          "v_permlanex16_b32 v58, v18, s20, s21 op_sel:[0,1]\n"
                          "v_permlanex16_b32 v59, v19, s20, s21 op_sel:[0,1]\n"
                W_BF16_C1 "v_permlanex16_b32 v60, v20, s20, s21 op_sel:[0,1]\n"
                          "v_permlanex16_b32 v61, v21, s20, s21 op_sel:[0,1]\n"
                          "v_permlanex16_b32 v62, v22, s20, s21 op_sel:[0,1]\n"
                          "v_permlanex16_b32 v63, v23, s20, s21 op_sel:[0,1]\n"
                W_BF16_C0 "v_permlanex16_b32 v56, v16, s20, s21 op_sel:[0,1]\n"
                          "v_permlanex16_b32 v57, v17, s20, s21 op_sel:[0,1]\n"
                          "v_permlanex16_b32 v58, v18, s20, s21 op_sel:[0,1]\n"
                          "v_permlanex16_b32 v59, v19, s20, s21 op_sel:[0,1]\n"
                W_BF16_C1 "v_permlanex16_b32 v60, v20, s20, s21 op_sel:[0,1]\n"
                          "v_permlanex16_b32 v61, v21, s20, s21 op_sel:[0,1]\n"
                          "v_permlanex16_b32 v62, v22, s20, s21 op_sel:[0,1]\n"
                          "v_permlanex16_b32 v63, v23, s20, s21 op_sel:[0,1]\n");
            break;
        default:
            break;
    }

    const uint32_t t1 = read_shader_cycles();
    uint32_t chk = 0;
    asm volatile(
        "v_xor_b32 %0, v38, v46\n"
        "v_xor_b32 %0, %0, v56\n"
        "v_xor_b32 %0, %0, v59\n"
        "v_xor_b32 %0, %0, s22\n"
        : "=v"(chk));
    if (lane == 0) {
        const uint32_t wg_waves = blockDim.x >> 5;
        const uint32_t gid = blockIdx.x * wg_waves + wave_id;
        out[gid * 4u + 0u] = t1 - t0;
        out[gid * 4u + 1u] = chk;
        out[gid * 4u + 2u] = read_hw_id1();
        out[gid * 4u + 3u] = gid;
    }
}

// ============================================================================
// Study 3: Attention LDS fragment loads, ds_store_2addr_b32, counted lgkmcnt
// ============================================================================

extern "C" __global__ __launch_bounds__(512, 2) void attn_lds_frag_kernel(
    uint32_t* __restrict__ out,
    uint32_t repeat,
    uint32_t mask,
    uint32_t mode) {
    // 32 KiB LDS/WG allows up to 2 WGs/WGP (64 KiB total).
    __shared__ __align__(128) uint32_t sh[8192];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave_id = tid >> 5;
    const uint32_t row = lane & 15u;  // Duplicated half-wave: lanes 16..31 mirror 0..15.

    // Initialize LDS deterministically with BF16 {0.5, 0.5} = 0x3f003f00.
    for (uint32_t idx = tid; idx < 8192u; idx += blockDim.x) {
        sh[idx] = 0x3f003f00u;
    }
    __syncthreads();

    if (((mask >> wave_id) & 1u) == 0u) {
        return;
    }

    // Compute per-lane byte address inside sh[] according to mode.
    uint32_t addr = 0;
    uint32_t pitch = 144u;
    switch (mode) {
        case 0:
        case 1:
        case 10:
        case 11:
        case 12:
        case 14:
            pitch = 144u;
            addr = row * pitch;
            break;
        case 2:
            pitch = 272u;
            addr = row * pitch;
            break;
        case 3: {
            // XOR-swizzled 128 B pitch (8x 16B chunks per row, bank-free for row 0..15).
            const uint32_t chunk = (row & 7u) ^ ((row >> 3) & 1u);
            addr = row * 128u + chunk * 16u;
            break;
        }
        case 4:
            pitch = 128u;
            addr = row * pitch;
            break;
        case 5:
        case 15:
            pitch = 136u;
            addr = row * pitch;
            break;
        case 6:
            pitch = 148u;
            addr = row * pitch;
            break;
        case 7:
        case 8:
        case 9:
            // ds_store_2addr_b32: lane * 4 B base per wave (separate 512 B slice/wave).
            addr = (wave_id & 15u) * 512u + lane * 4u;
            break;
        case 13:
            // Per-wave fragment start-offset rotation (wave_id * 16 B mod 128 B).
            pitch = 144u;
            addr = row * pitch + ((wave_id & 7u) * 16u);
            break;
        default:
            addr = row * 144u;
            break;
    }

    // Base LDS byte offset of sh[0] is 0 (only __shared__ object in kernel).
    const uint32_t lds_addr = addr;
    const uint32_t init_ab = 0x3f003f00u;

    asm volatile(
        "v_mov_b32 v16, %0\n" "v_mov_b32 v17, %0\n" "v_mov_b32 v18, %0\n" "v_mov_b32 v19, %0\n"
        "v_mov_b32 v20, %0\n" "v_mov_b32 v21, %0\n" "v_mov_b32 v22, %0\n" "v_mov_b32 v23, %0\n"
        "v_mov_b32 v24, %0\n" "v_mov_b32 v25, %0\n" "v_mov_b32 v26, %0\n" "v_mov_b32 v27, %0\n"
        "v_mov_b32 v28, %0\n" "v_mov_b32 v29, %0\n" "v_mov_b32 v30, %0\n" "v_mov_b32 v31, %0\n"
        "v_mov_b32 v32, %0\n" "v_mov_b32 v33, %0\n" "v_mov_b32 v34, %0\n" "v_mov_b32 v35, %0\n"
        "v_mov_b32 v36, %0\n" "v_mov_b32 v37, %0\n" "v_mov_b32 v38, 0\n"  "v_mov_b32 v39, 0\n"
        "v_mov_b32 v40, 0\n"  "v_mov_b32 v41, 0\n"  "v_mov_b32 v42, 0\n"  "v_mov_b32 v43, 0\n"
        "v_mov_b32 v44, 0\n"  "v_mov_b32 v45, 0\n"  "v_mov_b32 v46, 0\n"  "v_mov_b32 v47, 0\n"
        "v_mov_b32 v48, 0\n"  "v_mov_b32 v49, 0\n"  "v_mov_b32 v50, 0\n"  "v_mov_b32 v51, 0\n"
        "v_mov_b32 v52, 0\n"  "v_mov_b32 v53, 0\n"  "v_mov_b32 v54, %1\n" "v_mov_b32 v55, %0\n"
        : : "v"(init_ab), "v"(lds_addr)
        : S1_CLOBBERS);

    if (mode == 14) {
        if ((wave_id & 1u) == 0u) {
            asm volatile("s_setprio 1\n");
        } else {
            asm volatile("s_setprio 0\n");
        }
    }

    const uint32_t t0 = read_shader_cycles();
    uint32_t cnt = repeat;

    switch (mode) {
        case 0: // Isolated duplicated half-wave ds_load_b128 + lgkmcnt(0) (144 B)
            S1_LOOP(
                "ds_load_b128 v[16:19], v54 offset:0\n"  "s_waitcnt lgkmcnt(0)\n"
                "ds_load_b128 v[20:23], v54 offset:16\n" "s_waitcnt lgkmcnt(0)\n"
                "ds_load_b128 v[24:27], v54 offset:32\n" "s_waitcnt lgkmcnt(0)\n"
                "ds_load_b128 v[28:31], v54 offset:48\n" "s_waitcnt lgkmcnt(0)\n");
            break;
        case 1: // Burst 8x duplicated half-wave ds_load_b128 (144 B)
        case 2: // Burst 8x (272 B)
        case 3: // Burst 8x (XOR-swizzled 128 B)
        case 4: // Burst 8x (unpadded 128 B)
        case 5: // Burst 8x (misaligned 136 B)
        case 6: // Burst 8x (misaligned 148 B)
            S1_LOOP(
                "ds_load_b128 v[16:19], v54 offset:0\n"
                "ds_load_b128 v[20:23], v54 offset:16\n"
                "ds_load_b128 v[24:27], v54 offset:32\n"
                "ds_load_b128 v[28:31], v54 offset:48\n"
                "ds_load_b128 v[16:19], v54 offset:64\n"
                "ds_load_b128 v[20:23], v54 offset:80\n"
                "ds_load_b128 v[24:27], v54 offset:96\n"
                "ds_load_b128 v[28:31], v54 offset:112\n"
                "s_waitcnt lgkmcnt(0)\n");
            break;
        case 7: // Isolated ds_store_2addr_b32 (offset0=0, offset1=36) + lgkmcnt(0)
            S1_LOOP(
                "ds_store_2addr_b32 v54, v16, v17 offset0:0 offset1:36\n" "s_waitcnt lgkmcnt(0)\n"
                "ds_store_2addr_b32 v54, v18, v19 offset0:0 offset1:36\n" "s_waitcnt lgkmcnt(0)\n"
                "ds_store_2addr_b32 v54, v20, v21 offset0:0 offset1:36\n" "s_waitcnt lgkmcnt(0)\n"
                "ds_store_2addr_b32 v54, v22, v23 offset0:0 offset1:36\n" "s_waitcnt lgkmcnt(0)\n");
            break;
        case 8: // Burst 8x ds_store_2addr_b32 (offset0=0, offset1=36, conflict-free)
            S1_LOOP(
                "ds_store_2addr_b32 v54, v16, v17 offset0:0 offset1:36\n"
                "ds_store_2addr_b32 v54, v18, v19 offset0:0 offset1:36\n"
                "ds_store_2addr_b32 v54, v20, v21 offset0:0 offset1:36\n"
                "ds_store_2addr_b32 v54, v22, v23 offset0:0 offset1:36\n"
                "ds_store_2addr_b32 v54, v16, v17 offset0:0 offset1:36\n"
                "ds_store_2addr_b32 v54, v18, v19 offset0:0 offset1:36\n"
                "ds_store_2addr_b32 v54, v20, v21 offset0:0 offset1:36\n"
                "ds_store_2addr_b32 v54, v22, v23 offset0:0 offset1:36\n"
                "s_waitcnt lgkmcnt(0)\n");
            break;
        case 9: // Burst 8x ds_store_2addr_b32 (offset0=0, offset1=32 -> 2-way bank conflict)
            S1_LOOP(
                "ds_store_2addr_b32 v54, v16, v17 offset0:0 offset1:32\n"
                "ds_store_2addr_b32 v54, v18, v19 offset0:0 offset1:32\n"
                "ds_store_2addr_b32 v54, v20, v21 offset0:0 offset1:32\n"
                "ds_store_2addr_b32 v54, v22, v23 offset0:0 offset1:32\n"
                "ds_store_2addr_b32 v54, v16, v17 offset0:0 offset1:32\n"
                "ds_store_2addr_b32 v54, v18, v19 offset0:0 offset1:32\n"
                "ds_store_2addr_b32 v54, v20, v21 offset0:0 offset1:32\n"
                "ds_store_2addr_b32 v54, v22, v23 offset0:0 offset1:32\n"
                "s_waitcnt lgkmcnt(0)\n");
            break;
        case 10: // Synchronous lgkmcnt(0): 4x (2 ds_load_b128 -> lgkmcnt(0) -> BF16 WMMA)
            S1_LOOP(
                "ds_load_b128 v[24:27], v54 offset:0\n"
                "ds_load_b128 v[28:31], v54 offset:16\n"
                "s_waitcnt lgkmcnt(0)\n"
                "v_wmma_f32_16x16x16_bf16 v[38:45], v[16:23], v[24:31], v[38:45]\n"
                "ds_load_b128 v[24:27], v54 offset:32\n"
                "ds_load_b128 v[28:31], v54 offset:48\n"
                "s_waitcnt lgkmcnt(0)\n"
                "v_wmma_f32_16x16x16_bf16 v[46:53], v[16:23], v[24:31], v[46:53]\n"
                "ds_load_b128 v[24:27], v54 offset:64\n"
                "ds_load_b128 v[28:31], v54 offset:80\n"
                "s_waitcnt lgkmcnt(0)\n"
                "v_wmma_f32_16x16x16_bf16 v[38:45], v[16:23], v[24:31], v[38:45]\n"
                "ds_load_b128 v[24:27], v54 offset:96\n"
                "ds_load_b128 v[28:31], v54 offset:112\n"
                "s_waitcnt lgkmcnt(0)\n"
                "v_wmma_f32_16x16x16_bf16 v[46:53], v[16:23], v[24:31], v[46:53]\n");
            break;
        case 11: // Prefetch depth 1: lgkmcnt(2) double-buffered B0=v[24:31], B1=v[56:63]
        case 13: // Same with per-wave offset rotation
        case 14: // Same with s_setprio 1/0 contrast
        case 15: // Same with misaligned 136 B pitch
            asm volatile(
                "ds_load_b128 v[24:27], v54 offset:0\n"
                "ds_load_b128 v[28:31], v54 offset:16\n"
                "1:\n"
                "ds_load_b128 v[56:59], v54 offset:32\n"
                "ds_load_b128 v[60:63], v54 offset:48\n"
                "s_waitcnt lgkmcnt(2)\n"
                "v_wmma_f32_16x16x16_bf16 v[38:45], v[16:23], v[24:31], v[38:45]\n"
                "ds_load_b128 v[24:27], v54 offset:64\n"
                "ds_load_b128 v[28:31], v54 offset:80\n"
                "s_waitcnt lgkmcnt(2)\n"
                "v_wmma_f32_16x16x16_bf16 v[46:53], v[16:23], v[56:63], v[46:53]\n"
                "ds_load_b128 v[56:59], v54 offset:96\n"
                "ds_load_b128 v[60:63], v54 offset:112\n"
                "s_waitcnt lgkmcnt(2)\n"
                "v_wmma_f32_16x16x16_bf16 v[38:45], v[16:23], v[24:31], v[38:45]\n"
                "ds_load_b128 v[24:27], v54 offset:0\n"
                "ds_load_b128 v[28:31], v54 offset:16\n"
                "s_waitcnt lgkmcnt(2)\n"
                "v_wmma_f32_16x16x16_bf16 v[46:53], v[16:23], v[56:63], v[46:53]\n"
                "s_add_u32 %0, %0, -1\n"
                "s_cmp_lg_u32 %0, 0\n"
                "s_cbranch_scc1 1b\n"
                "s_waitcnt lgkmcnt(0)\n"
                : "+s"(cnt) : : S1_CLOBBERS);
            break;
        case 12: // Prefetch depth 2: lgkmcnt(4) triple-buffered B0=v[24:31], B1=v[56:63], B2=v[64:71]
            asm volatile(
                "ds_load_b128 v[24:27], v54 offset:0\n"
                "ds_load_b128 v[28:31], v54 offset:16\n"
                "ds_load_b128 v[56:59], v54 offset:32\n"
                "ds_load_b128 v[60:63], v54 offset:48\n"
                "1:\n"
                "ds_load_b128 v[64:67], v54 offset:64\n"
                "ds_load_b128 v[68:71], v54 offset:80\n"
                "s_waitcnt lgkmcnt(4)\n"
                "v_wmma_f32_16x16x16_bf16 v[38:45], v[16:23], v[24:31], v[38:45]\n"
                "ds_load_b128 v[24:27], v54 offset:96\n"
                "ds_load_b128 v[28:31], v54 offset:112\n"
                "s_waitcnt lgkmcnt(4)\n"
                "v_wmma_f32_16x16x16_bf16 v[46:53], v[16:23], v[56:63], v[46:53]\n"
                "ds_load_b128 v[56:59], v54 offset:0\n"
                "ds_load_b128 v[60:63], v54 offset:16\n"
                "s_waitcnt lgkmcnt(4)\n"
                "v_wmma_f32_16x16x16_bf16 v[38:45], v[16:23], v[64:71], v[38:45]\n"
                "ds_load_b128 v[64:67], v54 offset:32\n"
                "ds_load_b128 v[68:71], v54 offset:48\n"
                "s_waitcnt lgkmcnt(4)\n"
                "v_wmma_f32_16x16x16_bf16 v[46:53], v[16:23], v[24:31], v[46:53]\n"
                "s_add_u32 %0, %0, -1\n"
                "s_cmp_lg_u32 %0, 0\n"
                "s_cbranch_scc1 1b\n"
                "s_waitcnt lgkmcnt(0)\n"
                : "+s"(cnt) :
                : S1_CLOBBERS, "v64", "v65", "v66", "v67", "v68", "v69", "v70", "v71");
            break;
        default:
            break;
    }

    if (mode == 14) {
        asm volatile("s_setprio 0\n");
    }

    const uint32_t t1 = read_shader_cycles();
    uint32_t chk = 0;
    asm volatile(
        "v_xor_b32 %0, v16, v24\n"
        "v_xor_b32 %0, %0, v38\n"
        "v_xor_b32 %0, %0, v46\n"
        : "=v"(chk));
    if (lane == 0) {
        const uint32_t wg_waves = blockDim.x >> 5;
        const uint32_t gid = blockIdx.x * wg_waves + wave_id;
        out[gid * 4u + 0u] = t1 - t0;
        out[gid * 4u + 1u] = chk ^ sh[wave_id * 128u];
        out[gid * 4u + 2u] = read_hw_id1();
        out[gid * 4u + 3u] = gid;
    }
}

// ============================================================================
// Study 4: global_store_d16_hi_b16 epilogue stores
// ============================================================================

extern "C" __global__ void attn_d16_hi_store_kernel(
    uint8_t* __restrict__ dst,
    uint32_t* __restrict__ out,
    uint32_t repeat,
    uint32_t mask,
    uint32_t mode) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave_id = tid >> 5;
    if (((mask >> wave_id) & 1u) == 0u) {
        return;
    }

    const uint32_t wg_waves = blockDim.x >> 5;
    const uint32_t gid = blockIdx.x * wg_waves + wave_id;

    // Give each active wave a dedicated 64 KiB region inside dst (strided safely).
    uint64_t wave_base = reinterpret_cast<uint64_t>(dst) + static_cast<uint64_t>(gid) * 65536ull;
    uint32_t lane_stride = 2u;
    switch (mode) {
        case 0:
        case 4:
        case 5:
            lane_stride = 2u;
            break;
        case 1:
        case 7:
            lane_stride = 4u;
            break;
        case 2:
            lane_stride = 8u;
            break;
        case 3:
        case 6:
            lane_stride = 128u;
            break;
        default:
            lane_stride = 2u;
            break;
    }

    const uint64_t lane_addr = wave_base + static_cast<uint64_t>(lane) * lane_stride;
    const uint32_t val = ((0x3c00u + ((gid + lane) & 0x3ffu)) << 16) | 0x1234u;

    const uint32_t t0 = read_shader_cycles();
    uint32_t cnt = repeat;

    switch (mode) {
        case 0: // Isolated d16_hi_b16 (2 B/lane, 64 B/wave) + vscnt(0)
        case 1: // Isolated d16_hi_b16 (4 B/lane, 128 B/wave) + vscnt(0)
        case 2: // Isolated d16_hi_b16 (8 B/lane, 256 B/wave) + vscnt(0)
        case 3: // Isolated d16_hi_b16 (128 B/lane, 32 lines) + vscnt(0)
            asm volatile(
                "1:\n"
                "global_store_d16_hi_b16 %1, %2, off offset:0\n"
                "s_waitcnt_vscnt null, 0\n"
                "global_store_d16_hi_b16 %1, %2, off offset:0\n"
                "s_waitcnt_vscnt null, 0\n"
                "global_store_d16_hi_b16 %1, %2, off offset:0\n"
                "s_waitcnt_vscnt null, 0\n"
                "global_store_d16_hi_b16 %1, %2, off offset:0\n"
                "s_waitcnt_vscnt null, 0\n"
                "s_add_u32 %0, %0, -1\n"
                "s_cmp_lg_u32 %0, 0\n"
                "s_cbranch_scc1 1b\n"
                : "+s"(cnt)
                : "v"(lane_addr), "v"(val)
                : "memory", "scc");
            break;
        case 4: // Burst 16x d16_hi_b16 contiguous (+64 B/store = 1024 B/iter)
            asm volatile(
                "1:\n"
                "global_store_d16_hi_b16 %1, %2, off offset:0\n"
                "global_store_d16_hi_b16 %1, %2, off offset:64\n"
                "global_store_d16_hi_b16 %1, %2, off offset:128\n"
                "global_store_d16_hi_b16 %1, %2, off offset:192\n"
                "global_store_d16_hi_b16 %1, %2, off offset:256\n"
                "global_store_d16_hi_b16 %1, %2, off offset:320\n"
                "global_store_d16_hi_b16 %1, %2, off offset:384\n"
                "global_store_d16_hi_b16 %1, %2, off offset:448\n"
                "global_store_d16_hi_b16 %1, %2, off offset:512\n"
                "global_store_d16_hi_b16 %1, %2, off offset:576\n"
                "global_store_d16_hi_b16 %1, %2, off offset:640\n"
                "global_store_d16_hi_b16 %1, %2, off offset:704\n"
                "global_store_d16_hi_b16 %1, %2, off offset:768\n"
                "global_store_d16_hi_b16 %1, %2, off offset:832\n"
                "global_store_d16_hi_b16 %1, %2, off offset:896\n"
                "global_store_d16_hi_b16 %1, %2, off offset:960\n"
                "s_add_u32 %0, %0, -1\n"
                "s_cmp_lg_u32 %0, 0\n"
                "s_cbranch_scc1 1b\n"
                "s_waitcnt_vscnt null, 0\n"
                : "+s"(cnt)
                : "v"(lane_addr), "v"(val)
                : "memory", "scc");
            break;
        case 5: // Burst 16x d16_hi_b16 row-strided (+256 B/store = D128 bf16 rows)
            asm volatile(
                "1:\n"
                "global_store_d16_hi_b16 %1, %2, off offset:0\n"
                "global_store_d16_hi_b16 %1, %2, off offset:256\n"
                "global_store_d16_hi_b16 %1, %2, off offset:512\n"
                "global_store_d16_hi_b16 %1, %2, off offset:768\n"
                "global_store_d16_hi_b16 %1, %2, off offset:1024\n"
                "global_store_d16_hi_b16 %1, %2, off offset:1280\n"
                "global_store_d16_hi_b16 %1, %2, off offset:1536\n"
                "global_store_d16_hi_b16 %1, %2, off offset:1792\n"
                "global_store_d16_hi_b16 %1, %2, off offset:2048\n"
                "global_store_d16_hi_b16 %1, %2, off offset:2304\n"
                "global_store_d16_hi_b16 %1, %2, off offset:2560\n"
                "global_store_d16_hi_b16 %1, %2, off offset:2816\n"
                "global_store_d16_hi_b16 %1, %2, off offset:3072\n"
                "global_store_d16_hi_b16 %1, %2, off offset:3328\n"
                "global_store_d16_hi_b16 %1, %2, off offset:3584\n"
                "global_store_d16_hi_b16 %1, %2, off offset:3840\n"
                "s_add_u32 %0, %0, -1\n"
                "s_cmp_lg_u32 %0, 0\n"
                "s_cbranch_scc1 1b\n"
                "s_waitcnt_vscnt null, 0\n"
                : "+s"(cnt)
                : "v"(lane_addr), "v"(val)
                : "memory", "scc");
            break;
        case 6: // Burst 16x d16_hi_b16 uncoalesced (128 B/lane, +2 B/store)
            asm volatile(
                "1:\n"
                "global_store_d16_hi_b16 %1, %2, off offset:0\n"
                "global_store_d16_hi_b16 %1, %2, off offset:2\n"
                "global_store_d16_hi_b16 %1, %2, off offset:4\n"
                "global_store_d16_hi_b16 %1, %2, off offset:6\n"
                "global_store_d16_hi_b16 %1, %2, off offset:8\n"
                "global_store_d16_hi_b16 %1, %2, off offset:10\n"
                "global_store_d16_hi_b16 %1, %2, off offset:12\n"
                "global_store_d16_hi_b16 %1, %2, off offset:14\n"
                "global_store_d16_hi_b16 %1, %2, off offset:16\n"
                "global_store_d16_hi_b16 %1, %2, off offset:18\n"
                "global_store_d16_hi_b16 %1, %2, off offset:20\n"
                "global_store_d16_hi_b16 %1, %2, off offset:22\n"
                "global_store_d16_hi_b16 %1, %2, off offset:24\n"
                "global_store_d16_hi_b16 %1, %2, off offset:26\n"
                "global_store_d16_hi_b16 %1, %2, off offset:28\n"
                "global_store_d16_hi_b16 %1, %2, off offset:30\n"
                "s_add_u32 %0, %0, -1\n"
                "s_cmp_lg_u32 %0, 0\n"
                "s_cbranch_scc1 1b\n"
                "s_waitcnt_vscnt null, 0\n"
                : "+s"(cnt)
                : "v"(lane_addr), "v"(val)
                : "memory", "scc");
            break;
        case 7: // Control: Burst 16x global_store_b32 contiguous (+128 B/store)
            asm volatile(
                "1:\n"
                "global_store_b32 %1, %2, off offset:0\n"
                "global_store_b32 %1, %2, off offset:128\n"
                "global_store_b32 %1, %2, off offset:256\n"
                "global_store_b32 %1, %2, off offset:384\n"
                "global_store_b32 %1, %2, off offset:512\n"
                "global_store_b32 %1, %2, off offset:640\n"
                "global_store_b32 %1, %2, off offset:768\n"
                "global_store_b32 %1, %2, off offset:896\n"
                "global_store_b32 %1, %2, off offset:1024\n"
                "global_store_b32 %1, %2, off offset:1152\n"
                "global_store_b32 %1, %2, off offset:1280\n"
                "global_store_b32 %1, %2, off offset:1408\n"
                "global_store_b32 %1, %2, off offset:1536\n"
                "global_store_b32 %1, %2, off offset:1664\n"
                "global_store_b32 %1, %2, off offset:1792\n"
                "global_store_b32 %1, %2, off offset:1920\n"
                "s_add_u32 %0, %0, -1\n"
                "s_cmp_lg_u32 %0, 0\n"
                "s_cbranch_scc1 1b\n"
                "s_waitcnt_vscnt null, 0\n"
                : "+s"(cnt)
                : "v"(lane_addr), "v"(val)
                : "memory", "scc");
            break;
        default:
            break;
    }

    const uint32_t t1 = read_shader_cycles();
    if (lane == 0) {
        out[gid * 4u + 0u] = t1 - t0;
        out[gid * 4u + 1u] = val;
        out[gid * 4u + 2u] = read_hw_id1();
        out[gid * 4u + 3u] = gid;
    }
}

// ============================================================================
// Host driver
// ============================================================================

#define HIP_CHECK(expr) \
    do { \
        hipError_t _err = (expr); \
        if (_err != hipSuccess) { \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n", \
                static_cast<int>(_err), hipGetErrorString(_err), __FILE__, __LINE__); \
            std::exit(1); \
        } \
    } while (0)

static uint32_t parse_u32(const char* s) {
    return static_cast<uint32_t>(std::strtoul(s, nullptr, 0));
}

int main(int argc, char** argv) {
    std::string kernel = "attn_trans_wmma_kernel";
    uint32_t grid_x = 1;
    uint32_t wg_x = 256;
    uint32_t repeat = 64;
    uint32_t mask = 0x01;
    uint32_t mode = 0;
    uint32_t warmup = 1;
    uint32_t iters = 1;
    bool dump_waves = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next_val = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", arg.c_str());
                std::exit(1);
            }
            return argv[++i];
        };
        if (arg == "--kernel") {
            kernel = next_val();
        } else if (arg == "--grid-x") {
            grid_x = parse_u32(next_val());
        } else if (arg == "--wg-x") {
            wg_x = parse_u32(next_val());
        } else if (arg == "--repeat") {
            repeat = parse_u32(next_val());
        } else if (arg == "--mask") {
            mask = parse_u32(next_val());
        } else if (arg == "--mode") {
            mode = parse_u32(next_val());
        } else if (arg == "--warmup") {
            warmup = parse_u32(next_val());
        } else if (arg == "--iters") {
            iters = parse_u32(next_val());
        } else if (arg == "--dump-waves") {
            dump_waves = true;
        } else {
            std::fprintf(stderr, "unknown arg: %s\n", arg.c_str());
            return 1;
        }
    }

    const uint32_t wg_waves = wg_x / kWaveSize;
    const uint32_t total_waves = grid_x * wg_waves;
    const size_t out_u32 = std::max<size_t>(static_cast<size_t>(total_waves) * 4u, 4096u);

    uint32_t* d_out = nullptr;
    uint8_t* d_dst = nullptr;
    HIP_CHECK(hipMalloc(&d_out, out_u32 * sizeof(uint32_t)));
    HIP_CHECK(hipMemset(d_out, 0, out_u32 * sizeof(uint32_t)));

    const bool is_store = (kernel == "attn_d16_hi_store_kernel");
    size_t dst_bytes = 0;
    if (is_store) {
        dst_bytes = static_cast<size_t>(total_waves) * 65536ull;
        HIP_CHECK(hipMalloc(&d_dst, dst_bytes));
        HIP_CHECK(hipMemset(d_dst, 0, dst_bytes));
    }

    auto launch_once = [&]() {
        dim3 grid(grid_x, 1, 1);
        dim3 block(wg_x, 1, 1);
        if (kernel == "attn_trans_wmma_kernel") {
            hipLaunchKernelGGL(attn_trans_wmma_kernel, grid, block, 0, 0, d_out, repeat, mask, mode);
        } else if (kernel == "attn_softmax_valu_kernel") {
            hipLaunchKernelGGL(attn_softmax_valu_kernel, grid, block, 0, 0, d_out, repeat, mask, mode);
        } else if (kernel == "attn_lds_frag_kernel") {
            hipLaunchKernelGGL(attn_lds_frag_kernel, grid, block, 0, 0, d_out, repeat, mask, mode);
        } else if (kernel == "attn_d16_hi_store_kernel") {
            hipLaunchKernelGGL(attn_d16_hi_store_kernel, grid, block, 0, 0, d_dst, d_out, repeat, mask, mode);
        } else {
            std::fprintf(stderr, "unknown kernel: %s\n", kernel.c_str());
            std::exit(1);
        }
    };

    for (uint32_t i = 0; i < warmup; ++i) {
        launch_once();
    }
    HIP_CHECK(hipDeviceSynchronize());

    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    HIP_CHECK(hipEventRecord(ev0, 0));
    for (uint32_t i = 0; i < iters; ++i) {
        launch_once();
    }
    HIP_CHECK(hipEventRecord(ev1, 0));
    HIP_CHECK(hipEventSynchronize(ev1));
    float ms = 0.0f;
    HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));

    std::vector<uint32_t> h_out(out_u32, 0);
    HIP_CHECK(hipMemcpy(h_out.data(), d_out, out_u32 * sizeof(uint32_t), hipMemcpyDeviceToHost));

    uint64_t sum_cy = 0;
    uint32_t active = 0;
    uint32_t min_cy = 0xffffffffu;
    uint32_t max_cy = 0;
    uint32_t chk_xor = 0;
    for (uint32_t w = 0; w < total_waves; ++w) {
        const uint32_t cy = h_out[w * 4u + 0u];
        const uint32_t chk = h_out[w * 4u + 1u];
        const uint32_t hwid = h_out[w * 4u + 2u];
        if (cy == 0 && chk == 0 && hwid == 0) {
            continue;
        }
        if (dump_waves) {
            std::printf("wave=%u cy=%u chk=%#08x hwid=%#08x se=%u sa=%u wgp=%u simd=%u slot=%u\n",
                w, cy, chk, hwid, (hwid >> 18) & 7u, (hwid >> 16) & 1u,
                (hwid >> 10) & 0xfu, (hwid >> 8) & 3u, hwid & 0x1fu);
        }
        sum_cy += cy;
        min_cy = std::min(min_cy, cy);
        max_cy = std::max(max_cy, cy);
        chk_xor ^= chk;
        active++;
    }
    if (active == 0) {
        min_cy = 0;
    }

    uint32_t mem_chk = 0;
    if (is_store && active > 0) {
        // Verify first wave's written 16-bit high-halfword pattern.
        std::vector<uint16_t> first_page(128, 0);
        HIP_CHECK(hipMemcpy(first_page.data(), d_dst, first_page.size() * sizeof(uint16_t),
            hipMemcpyDeviceToHost));
        for (uint16_t v : first_page) {
            mem_chk = (mem_chk * 131u) ^ v;
        }
    }

    std::printf(
        "SUMMARY kernel=%s grid=%u wg=%u repeat=%u mask=%#x mode=%u active=%u "
        "mean=%.2f min=%u max=%u chk=%#08x mem_chk=%#08x elapsed_ns=%.1f\n",
        kernel.c_str(), grid_x, wg_x, repeat, mask, mode, active,
        active > 0 ? static_cast<double>(sum_cy) / active : 0.0,
        min_cy, max_cy, chk_xor, mem_chk,
        (static_cast<double>(ms) * 1e6) / std::max<uint32_t>(1u, iters));

    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    HIP_CHECK(hipFree(d_out));
    if (d_dst != nullptr) {
        HIP_CHECK(hipFree(d_dst));
    }
    return 0;
}
