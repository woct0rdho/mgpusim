#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kWaveSize = 32;
constexpr uint32_t kMaxWaves = 16;
constexpr uint32_t kSharedWords = 2048;
constexpr uint32_t kInputVecs = 131072; // 131072 * 16B = 2 MiB (fits MALL, > L0V)
constexpr uint32_t kHalfOnePair = 0x3c003c00u;
constexpr uint32_t kPeerWord = 0x3f800000u;

using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using fp16x16_t = uint16_t __attribute__((ext_vector_type(16)));
using fp32x8_t = float __attribute__((ext_vector_type(8)));

[[noreturn]] void fail(const std::string& message)
{
    throw std::runtime_error(message);
}

void checkHip(const hipError_t status, const char* what)
{
    if (status != hipSuccess) {
        fail(std::string(what) + ": " + hipGetErrorString(status));
    }
}

uint32_t parseUint(char** argv, int& index, const int argc)
{
    if (index + 1 >= argc) {
        fail(std::string(argv[index]) + " requires a value");
    }
    ++index;
    return static_cast<uint32_t>(std::strtoul(argv[index], nullptr, 0));
}

__device__ __forceinline__ uint64_t readShaderCycles()
{
    return static_cast<uint64_t>(clock64());
}

__device__ __forceinline__ fp16x16_t makeHalfFrag(uint16_t h)
{
    fp16x16_t f = {};
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        f[i] = h;
    }
    return f;
}

__device__ __forceinline__ fp32x8_t makeZeroAcc()
{
    fp32x8_t c = {};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        c[i] = 0.0f;
    }
    return c;
}

__device__ __forceinline__ fp32x8_t makeOneAcc()
{
    fp32x8_t c = {};
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        c[i] = 1.0f;
    }
    return c;
}

__device__ __forceinline__ uint32_t floatBits(float x)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return bits;
}

template <int N>
__device__ __forceinline__ void emitSNops()
{
    if constexpr (N > 0) {
        asm volatile("s_nop 0" ::: "memory");
        emitSNops<N - 1>();
    }
}

__device__ __forceinline__ void emitSNopsRuntime(uint32_t n)
{
    // Exact 1-cycle s_nop 0 count without branches inside the sled is achieved
    // by templating the phase loop below. This helper is unused in hot loops.
    (void)n;
}

#define PROBE_ARGS                                                             \
    uint64_t* waveCycles,                                                      \
    uint32_t* waveChecksums,                                                   \
    const uint32_t* input,                                                     \
    uint32_t repeatGroups,                                                     \
    uint32_t activeMask,                                                       \
    uint32_t roleMask,                                                         \
    uint32_t param0,                                                           \
    uint32_t param1

#define PROBE_PREAMBLE()                                                       \
    (void)input;                                                               \
    (void)roleMask;                                                            \
    (void)param0;                                                              \
    (void)param1;                                                              \
    const uint32_t wave = threadIdx.x >> 5;                                    \
    const uint32_t lane = threadIdx.x & (kWaveSize - 1u);                      \
    const bool writeOut = blockIdx.x == 0;                                     \
    if (lane == 0 && writeOut) {                                               \
        waveCycles[wave] = 0;                                                  \
        waveChecksums[wave] = 0;                                               \
    }                                                                          \
    __shared__ __align__(16) uint32_t sharedBuf[kSharedWords];                 \
    _Pragma("unroll 1")                                                        \
    for (uint32_t i = lane; i < kSharedWords; i += kWaveSize) {                \
        sharedBuf[i] = kPeerWord;                                              \
    }                                                                          \
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");                         \
    __syncthreads();                                                           \
    if ((activeMask & (1u << wave)) == 0) {                                    \
        return;                                                                \
    }

// ============================================================================
// Study A1: s_delay_alu VALU_DEP_* on back-to-back C-reuse v_wmma bursts
// Pure inline-asm loop so the compiler emits zero hidden s_delay_alu.
// DelayMode:
//   0 = no s_delay_alu
//   1 = s_delay_alu instid0(VALU_DEP_1) at loop head (before WMMA #0)
//   2 = s_delay_alu instid0(VALU_DEP_1) before last WMMA (Burst >= 2)
//   3 = s_delay_alu instid0(VALU_DEP_2) before last WMMA (Burst >= 4)
//   4 = s_delay_alu instid0(VALU_DEP_4) before last WMMA (Burst >= 6)
// ============================================================================
template <int Burst, int DelayMode>
__device__ __forceinline__ void runCreuseDelayBody(
    fp32x8_t& c, const fp16x16_t& a, const fp16x16_t& b, uint32_t reps)
{
    uint32_t cnt = reps;
    if constexpr (Burst == 1 && DelayMode == 0) {
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Burst == 1 && DelayMode == 1) {
        asm volatile(
            "1:\n"
            "s_delay_alu instid0(VALU_DEP_1)\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Burst == 2 && DelayMode == 0) {
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Burst == 2 && DelayMode == 1) {
        asm volatile(
            "1:\n"
            "s_delay_alu instid0(VALU_DEP_1)\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Burst == 2 && DelayMode == 2) {
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_delay_alu instid0(VALU_DEP_1)\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Burst == 4 && DelayMode == 0) {
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Burst == 4 && DelayMode == 1) {
        asm volatile(
            "1:\n"
            "s_delay_alu instid0(VALU_DEP_1)\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Burst == 4 && DelayMode == 2) {
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_delay_alu instid0(VALU_DEP_1)\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Burst == 4 && DelayMode == 3) {
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_delay_alu instid0(VALU_DEP_2)\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Burst == 6 && DelayMode == 0) {
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Burst == 6 && DelayMode == 1) {
        asm volatile(
            "1:\n"
            "s_delay_alu instid0(VALU_DEP_1)\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Burst == 6 && DelayMode == 2) {
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_delay_alu instid0(VALU_DEP_1)\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Burst == 6 && DelayMode == 4) {
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_delay_alu instid0(VALU_DEP_4)\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    }
}

template <int Burst, int DelayMode>
__device__ __forceinline__ void runCreuseDelay(PROBE_ARGS)
{
    PROBE_PREAMBLE();
    fp16x16_t a = makeHalfFrag(0x3c00u);
    fp16x16_t b = makeHalfFrag(0x3c00u);
    fp32x8_t c = makeZeroAcc();
    const uint64_t t0 = readShaderCycles();
    runCreuseDelayBody<Burst, DelayMode>(c, a, b, repeatGroups);
    const uint64_t t1 = readShaderCycles();
    if (lane == 0 && writeOut) {
        waveCycles[wave] = t1 - t0;
        waveChecksums[wave] = floatBits(c[0]);
    }
}

#define DEFINE_CREUSE_KERNEL(name, burst, dmode)                               \
    extern "C" __global__ void name(PROBE_ARGS)                                \
    {                                                                          \
        runCreuseDelay<burst, dmode>(                                          \
            waveCycles, waveChecksums, input, repeatGroups, activeMask,        \
            roleMask, param0, param1);                                         \
    }

DEFINE_CREUSE_KERNEL(wmma_hz_creuse_b1_nodly_kernel, 1, 0)
DEFINE_CREUSE_KERNEL(wmma_hz_creuse_b1_dly1head_kernel, 1, 1)
DEFINE_CREUSE_KERNEL(wmma_hz_creuse_b2_nodly_kernel, 2, 0)
DEFINE_CREUSE_KERNEL(wmma_hz_creuse_b2_dly1head_kernel, 2, 1)
DEFINE_CREUSE_KERNEL(wmma_hz_creuse_b2_dly1mid_kernel, 2, 2)
DEFINE_CREUSE_KERNEL(wmma_hz_creuse_b4_nodly_kernel, 4, 0)
DEFINE_CREUSE_KERNEL(wmma_hz_creuse_b4_dly1head_kernel, 4, 1)
DEFINE_CREUSE_KERNEL(wmma_hz_creuse_b4_dly1mid_kernel, 4, 2)
DEFINE_CREUSE_KERNEL(wmma_hz_creuse_b4_dly2mid_kernel, 4, 3)
DEFINE_CREUSE_KERNEL(wmma_hz_creuse_b6_nodly_kernel, 6, 0)
DEFINE_CREUSE_KERNEL(wmma_hz_creuse_b6_dly1head_kernel, 6, 1)
DEFINE_CREUSE_KERNEL(wmma_hz_creuse_b6_dly1mid_kernel, 6, 2)
DEFINE_CREUSE_KERNEL(wmma_hz_creuse_b6_dly4mid_kernel, 6, 4)

// ============================================================================
// Study A2: Consumer-type isolation after v_wmma with/without s_delay_alu
// Kind:
//   0 = indep_wmma (c0 then c1, distinct accumulators, no RAW)
//   1 = indep_valu (c0 then v_add_f32 v_indep, v_indep, 1.0, no RAW)
//   2 = dep_valu   (c0 then v_add_f32 c0[0], c0[0], 1.0, RAW on WMMA D)
//   3 = indep_valu_n4 (c0 -> 4x s_nop 0 -> s_delay_alu VALU_DEP_1 -> v_add_f32)
// ============================================================================
template <int Kind, int UseDelay>
__device__ __forceinline__ void runConsumerDelay(PROBE_ARGS)
{
    PROBE_PREAMBLE();
    fp16x16_t a = makeHalfFrag(0x3c00u);
    fp16x16_t b = makeHalfFrag(0x3c00u);
    fp32x8_t c0 = makeZeroAcc();
    fp32x8_t c1 = makeZeroAcc();
    float vIndep = 0.0f;
    uint32_t cnt = repeatGroups;
    const uint64_t t0 = readShaderCycles();
    if constexpr (Kind == 0 && UseDelay == 0) {
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %3, %4, %0\n"
            "v_wmma_f32_16x16x16_f16 %1, %3, %4, %1\n"
            "s_add_i32 %2, %2, -1\n"
            "s_cmp_lg_u32 %2, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c0), "+v"(c1), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Kind == 0 && UseDelay == 1) {
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %3, %4, %0\n"
            "s_delay_alu instid0(VALU_DEP_1)\n"
            "v_wmma_f32_16x16x16_f16 %1, %3, %4, %1\n"
            "s_add_i32 %2, %2, -1\n"
            "s_cmp_lg_u32 %2, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c0), "+v"(c1), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Kind == 1 && UseDelay == 0) {
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %3, %4, %0\n"
            "v_add_f32 %1, %1, 1.0\n"
            "s_add_i32 %2, %2, -1\n"
            "s_cmp_lg_u32 %2, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c0), "+v"(vIndep), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Kind == 1 && UseDelay == 1) {
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %3, %4, %0\n"
            "s_delay_alu instid0(VALU_DEP_1)\n"
            "v_add_f32 %1, %1, 1.0\n"
            "s_add_i32 %2, %2, -1\n"
            "s_cmp_lg_u32 %2, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c0), "+v"(vIndep), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Kind == 2 && UseDelay == 0) {
        float cOut = 0.0f;
        asm volatile(
            "v_mov_b32 v40, 0\n"
            "v_mov_b32 v41, 0\n"
            "v_mov_b32 v42, 0\n"
            "v_mov_b32 v43, 0\n"
            "v_mov_b32 v44, 0\n"
            "v_mov_b32 v45, 0\n"
            "v_mov_b32 v46, 0\n"
            "v_mov_b32 v47, 0\n"
            "1:\n"
            "v_wmma_f32_16x16x16_f16 v[40:47], %2, %3, v[40:47]\n"
            "v_add_f32 v40, v40, 1.0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            "v_mov_b32 %0, v40\n"
            : "=v"(cOut), "+s"(cnt) : "v"(a), "v"(b)
            : "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "scc", "memory");
        c0[0] = cOut;
    } else if constexpr (Kind == 2 && UseDelay == 1) {
        float cOut = 0.0f;
        asm volatile(
            "v_mov_b32 v40, 0\n"
            "v_mov_b32 v41, 0\n"
            "v_mov_b32 v42, 0\n"
            "v_mov_b32 v43, 0\n"
            "v_mov_b32 v44, 0\n"
            "v_mov_b32 v45, 0\n"
            "v_mov_b32 v46, 0\n"
            "v_mov_b32 v47, 0\n"
            "1:\n"
            "v_wmma_f32_16x16x16_f16 v[40:47], %2, %3, v[40:47]\n"
            "s_delay_alu instid0(VALU_DEP_1)\n"
            "v_add_f32 v40, v40, 1.0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            "v_mov_b32 %0, v40\n"
            : "=v"(cOut), "+s"(cnt) : "v"(a), "v"(b)
            : "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", "scc", "memory");
        c0[0] = cOut;
    } else if constexpr (Kind == 3 && UseDelay == 1) {
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %3, %4, %0\n"
            "s_nop 0\n"
            "s_nop 0\n"
            "s_nop 0\n"
            "s_nop 0\n"
            "s_delay_alu instid0(VALU_DEP_1)\n"
            "v_add_f32 %1, %1, 1.0\n"
            "s_add_i32 %2, %2, -1\n"
            "s_cmp_lg_u32 %2, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c0), "+v"(vIndep), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    }
    const uint64_t t1 = readShaderCycles();
    if (lane == 0 && writeOut) {
        waveCycles[wave] = t1 - t0;
        float out = (Kind == 0) ? (c0[0] + c1[0]) : (c0[0] + vIndep);
        waveChecksums[wave] = floatBits(out);
    }
}

#define DEFINE_CONS_KERNEL(name, kind, ud)                                     \
    extern "C" __global__ void name(PROBE_ARGS)                                \
    {                                                                          \
        runConsumerDelay<kind, ud>(                                            \
            waveCycles, waveChecksums, input, repeatGroups, activeMask,        \
            roleMask, param0, param1);                                         \
    }

DEFINE_CONS_KERNEL(wmma_hz_cons_indep_wmma_nodly_kernel, 0, 0)
DEFINE_CONS_KERNEL(wmma_hz_cons_indep_wmma_dly1_kernel, 0, 1)
DEFINE_CONS_KERNEL(wmma_hz_cons_indep_valu_nodly_kernel, 1, 0)
DEFINE_CONS_KERNEL(wmma_hz_cons_indep_valu_dly1_kernel, 1, 1)
DEFINE_CONS_KERNEL(wmma_hz_cons_dep_valu_nodly_kernel, 2, 0)
DEFINE_CONS_KERNEL(wmma_hz_cons_dep_valu_dly1_kernel, 2, 1)
DEFINE_CONS_KERNEL(wmma_hz_cons_indep_valu_n4_dly1_kernel, 3, 1)

// ============================================================================
// Study A3: SQ_WAIT_INST_SCA and v_mov-before-WMMA FIFO stall isolation
// Mode:
//   0 = empty scalar loop (0 WMMA)
//   1 = 1 WMMA + s_add + s_cmp + s_cbranch (no s_delay_alu)
//   2 = 1 WMMA + s_add + s_delay_alu SALU_CYCLE_1 + s_cmp + s_cbranch
//   3 = 1 WMMA + 4x s_add + s_cmp + s_cbranch
//   4 = 7x v_mov_b32 + s_mov + 1x WMMA + s_add + s_cmp + s_cbranch
//   5 = 7x v_mov_b32 + s_mov + 2x inner WMMA loop (mirrors staged w2)
// ============================================================================
template <int Mode>
__device__ __forceinline__ void runSaluStall(PROBE_ARGS)
{
    PROBE_PREAMBLE();
    fp16x16_t a = makeHalfFrag(0x3c00u);
    fp16x16_t b = makeHalfFrag(0x3c00u);
    fp32x8_t c = makeZeroAcc();
    uint32_t cnt = repeatGroups;
    uint32_t accS = 0;
    uint32_t tmpV = kHalfOnePair;
    uint32_t v1 = 0, v2 = 0, v3 = 0, v4 = 0, v5 = 0, v6 = 0, v7 = 0;
    uint32_t innerS = 0;
    const uint64_t t0 = readShaderCycles();
    if constexpr (Mode == 0) {
        asm volatile(
            "1:\n"
            "s_add_i32 %0, %0, -1\n"
            "s_cmp_lg_u32 %0, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+s"(cnt) :: "scc", "memory");
    } else if constexpr (Mode == 1) {
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Mode == 2) {
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_delay_alu instid0(SALU_CYCLE_1)\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Mode == 3) {
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %3, %4, %0\n"
            "s_add_i32 %2, %2, 1\n"
            "s_add_i32 %2, %2, 1\n"
            "s_add_i32 %2, %2, 1\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt), "+s"(accS) : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Mode == 4) {
        asm volatile(
            "1:\n"
            "v_mov_b32 %2, %9\n"
            "v_mov_b32 %3, %9\n"
            "v_mov_b32 %4, %9\n"
            "v_mov_b32 %5, %9\n"
            "v_mov_b32 %6, %9\n"
            "v_mov_b32 %7, %9\n"
            "v_mov_b32 %8, %9\n"
            "s_mov_b32 %10, 1\n"
            "s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)\n"
            "v_wmma_f32_16x16x16_f16 %0, %11, %12, %0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt), "=v"(v1), "=v"(v2), "=v"(v3), "=v"(v4),
              "=v"(v5), "=v"(v6), "=v"(v7), "+v"(tmpV), "+s"(innerS)
            : "v"(a), "v"(b) : "scc", "memory");
    } else if constexpr (Mode == 5) {
        asm volatile(
            "1:\n"
            "v_mov_b32 %2, %9\n"
            "v_mov_b32 %3, %9\n"
            "v_mov_b32 %4, %9\n"
            "v_mov_b32 %5, %9\n"
            "v_mov_b32 %6, %9\n"
            "v_mov_b32 %7, %9\n"
            "v_mov_b32 %8, %9\n"
            "s_mov_b32 %10, 2\n"
            "2:\n"
            "s_delay_alu instid0(VALU_DEP_1) | instskip(SKIP_1) | instid1(SALU_CYCLE_1)\n"
            "v_wmma_f32_16x16x16_f16 %0, %11, %12, %0\n"
            "s_add_i32 %10, %10, -1\n"
            "s_cmp_lg_u32 %10, 0\n"
            "s_cbranch_scc1 2b\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt), "=v"(v1), "=v"(v2), "=v"(v3), "=v"(v4),
              "=v"(v5), "=v"(v6), "=v"(v7), "+v"(tmpV), "+s"(innerS)
            : "v"(a), "v"(b) : "scc", "memory");
    }
    const uint64_t t1 = readShaderCycles();
    if (lane == 0 && writeOut) {
        waveCycles[wave] = t1 - t0;
        uint32_t chk = floatBits(c[0]) ^ accS ^ (v1 & 1u) ^ (v7 & 1u);
        waveChecksums[wave] = chk;
    }
}

#define DEFINE_SALU_KERNEL(name, mode)                                         \
    extern "C" __global__ void name(PROBE_ARGS)                                \
    {                                                                          \
        runSaluStall<mode>(                                                    \
            waveCycles, waveChecksums, input, repeatGroups, activeMask,        \
            roleMask, param0, param1);                                         \
    }

DEFINE_SALU_KERNEL(wmma_hz_salu_w0_kernel, 0)
DEFINE_SALU_KERNEL(wmma_hz_salu_w1_kernel, 1)
DEFINE_SALU_KERNEL(wmma_hz_salu_w1_dlysalu_kernel, 2)
DEFINE_SALU_KERNEL(wmma_hz_salu_w1_4salu_kernel, 3)
DEFINE_SALU_KERNEL(wmma_hz_salu_w1_vmov7_kernel, 4)
DEFINE_SALU_KERNEL(wmma_hz_salu_w2_vmov7_kernel, 5)

// ============================================================================
// Study B1: Pure asynchronous peer VGPR-port contention (ZERO VALU in peer!)
// roleMask bit == 0: WMMA wave (4x back-to-back C-reuse v_wmma / iter)
// roleMask bit == 1: Peer wave (repeatGroups * max(1, param0) iters of pure
//   DS or GLOBAL loads/stores with ZERO VALU instructions in the loop!)
// PeerKind:
//   0 = ds_load_b128 x1 + lgkmcnt(0)
//   1 = ds_load_b128 x4 + lgkmcnt(0)
//   2 = ds_load_b128 x8 + lgkmcnt(0)
//   3 = ds_load_b128 x8 + lgkmcnt(4) (continuous streaming returns)
//   4 = ds_load_b32  x4 + lgkmcnt(0) (1-VGPR writeback)
//   5 = ds_store_b128 x4 + lgkmcnt(0) (4-VGPR read, 0 writeback)
//   6 = ds_store_b128 x8 + lgkmcnt(0)
//   7 = global_load_b128 L0V-hit x1 + vmcnt(0)
//   8 = global_load_b128 L0V-hit x4 + vmcnt(0)
//   9 = global_load_b128 MALL-stream x1 + vmcnt(0) (scalar base advance, 0 VALU)
//  10 = global_load_b128 MALL-stream x4 + vmcnt(0)
// ============================================================================
template <int PeerKind>
__device__ __forceinline__ void runPeerVgpr(PROBE_ARGS)
{
    PROBE_PREAMBLE();
    const bool isPeer = ((roleMask >> wave) & 1u) != 0;
    const uint32_t ldsAddr =
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(sharedBuf)) +
        (wave & 3u) * 1024u + (lane & 15u) * 16u + ((lane >> 4) * 256u);

    if (!isPeer) {
        fp16x16_t a = makeHalfFrag(0x3c00u);
        fp16x16_t b = makeHalfFrag(0x3c00u);
        fp32x8_t c = makeZeroAcc();
        uint32_t cnt = repeatGroups;
        const uint64_t t0 = readShaderCycles();
        asm volatile(
            "1:\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "v_wmma_f32_16x16x16_f16 %0, %2, %3, %0\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(c), "+s"(cnt) : "v"(a), "v"(b) : "scc", "memory");
        const uint64_t t1 = readShaderCycles();
        if (lane == 0 && writeOut) {
            waveCycles[wave] = t1 - t0;
            waveChecksums[wave] = floatBits(c[0]);
        }
        return;
    }

    const uint32_t mult = (param0 > 0) ? param0 : 1u;
    uint32_t cnt = repeatGroups * mult;
    u32x4_t d0 = {kPeerWord, kPeerWord, kPeerWord, kPeerWord};
    u32x4_t d1 = d0, d2 = d0, d3 = d0;
    uint32_t w0 = kPeerWord, w1 = kPeerWord, w2 = kPeerWord, w3 = kPeerWord;
    const uint64_t basePtr = reinterpret_cast<uint64_t>(input);
    const uint32_t laneOff = lane * 16u;
    uint64_t curPtr = basePtr;
    uint32_t stepIdx = 0;

    const uint64_t t0 = readShaderCycles();
    if constexpr (PeerKind == 0) {
        asm volatile(
            "1:\n"
            "ds_load_b128 %0, %2\n"
            "s_waitcnt lgkmcnt(0)\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(d0), "+s"(cnt) : "v"(ldsAddr) : "scc", "memory");
    } else if constexpr (PeerKind == 1) {
        asm volatile(
            "1:\n"
            "ds_load_b128 %0, %5\n"
            "ds_load_b128 %1, %5\n"
            "ds_load_b128 %2, %5\n"
            "ds_load_b128 %3, %5\n"
            "s_waitcnt lgkmcnt(0)\n"
            "s_add_i32 %4, %4, -1\n"
            "s_cmp_lg_u32 %4, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(d0), "+v"(d1), "+v"(d2), "+v"(d3), "+s"(cnt)
            : "v"(ldsAddr) : "scc", "memory");
    } else if constexpr (PeerKind == 2) {
        asm volatile(
            "1:\n"
            "ds_load_b128 %0, %5\n"
            "ds_load_b128 %1, %5\n"
            "ds_load_b128 %2, %5\n"
            "ds_load_b128 %3, %5\n"
            "ds_load_b128 %0, %5\n"
            "ds_load_b128 %1, %5\n"
            "ds_load_b128 %2, %5\n"
            "ds_load_b128 %3, %5\n"
            "s_waitcnt lgkmcnt(0)\n"
            "s_add_i32 %4, %4, -1\n"
            "s_cmp_lg_u32 %4, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(d0), "+v"(d1), "+v"(d2), "+v"(d3), "+s"(cnt)
            : "v"(ldsAddr) : "scc", "memory");
    } else if constexpr (PeerKind == 3) {
        asm volatile(
            "1:\n"
            "ds_load_b128 %0, %5\n"
            "ds_load_b128 %1, %5\n"
            "ds_load_b128 %2, %5\n"
            "ds_load_b128 %3, %5\n"
            "s_waitcnt lgkmcnt(4)\n"
            "ds_load_b128 %0, %5\n"
            "ds_load_b128 %1, %5\n"
            "ds_load_b128 %2, %5\n"
            "ds_load_b128 %3, %5\n"
            "s_waitcnt lgkmcnt(4)\n"
            "s_add_i32 %4, %4, -1\n"
            "s_cmp_lg_u32 %4, 0\n"
            "s_cbranch_scc1 1b\n"
            "s_waitcnt lgkmcnt(0)\n"
            : "+v"(d0), "+v"(d1), "+v"(d2), "+v"(d3), "+s"(cnt)
            : "v"(ldsAddr) : "scc", "memory");
    } else if constexpr (PeerKind == 4) {
        asm volatile(
            "1:\n"
            "ds_load_b32 %0, %5\n"
            "ds_load_b32 %1, %5\n"
            "ds_load_b32 %2, %5\n"
            "ds_load_b32 %3, %5\n"
            "s_waitcnt lgkmcnt(0)\n"
            "s_add_i32 %4, %4, -1\n"
            "s_cmp_lg_u32 %4, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(w0), "+v"(w1), "+v"(w2), "+v"(w3), "+s"(cnt)
            : "v"(ldsAddr) : "scc", "memory");
    } else if constexpr (PeerKind == 5) {
        asm volatile(
            "1:\n"
            "ds_store_b128 %1, %2\n"
            "ds_store_b128 %1, %3\n"
            "ds_store_b128 %1, %4\n"
            "ds_store_b128 %1, %5\n"
            "s_waitcnt lgkmcnt(0)\n"
            "s_add_i32 %0, %0, -1\n"
            "s_cmp_lg_u32 %0, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+s"(cnt)
            : "v"(ldsAddr), "v"(d0), "v"(d1), "v"(d2), "v"(d3) : "scc", "memory");
    } else if constexpr (PeerKind == 6) {
        asm volatile(
            "1:\n"
            "ds_store_b128 %1, %2\n"
            "ds_store_b128 %1, %3\n"
            "ds_store_b128 %1, %4\n"
            "ds_store_b128 %1, %5\n"
            "ds_store_b128 %1, %2\n"
            "ds_store_b128 %1, %3\n"
            "ds_store_b128 %1, %4\n"
            "ds_store_b128 %1, %5\n"
            "s_waitcnt lgkmcnt(0)\n"
            "s_add_i32 %0, %0, -1\n"
            "s_cmp_lg_u32 %0, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+s"(cnt)
            : "v"(ldsAddr), "v"(d0), "v"(d1), "v"(d2), "v"(d3) : "scc", "memory");
    } else if constexpr (PeerKind == 7) {
        asm volatile(
            "1:\n"
            "global_load_b128 %0, %2, %3\n"
            "s_waitcnt vmcnt(0)\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(d0), "+s"(cnt) : "v"(laneOff), "s"(basePtr) : "scc", "memory");
    } else if constexpr (PeerKind == 8) {
        asm volatile(
            "1:\n"
            "global_load_b128 %0, %5, %6\n"
            "global_load_b128 %1, %5, %6 offset:512\n"
            "global_load_b128 %2, %5, %6 offset:1024\n"
            "global_load_b128 %3, %5, %6 offset:1536\n"
            "s_waitcnt vmcnt(0)\n"
            "s_add_i32 %4, %4, -1\n"
            "s_cmp_lg_u32 %4, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(d0), "+v"(d1), "+v"(d2), "+v"(d3), "+s"(cnt)
            : "v"(laneOff), "s"(basePtr) : "scc", "memory");
    } else if constexpr (PeerKind == 9) {
        // Step 512 B per iter over a 2 MiB ring (4096 steps = mask 0xfff) using
        // pure SALU ops (zero VALU instructions in the peer loop!).
        uint32_t baseLo = static_cast<uint32_t>(basePtr);
        uint32_t baseHi = static_cast<uint32_t>(basePtr >> 32);
        uint32_t offBytes = 0;
        (void)curPtr;
        asm volatile(
            "1:\n"
            "s_and_b32 %3, %2, 4095\n"
            "s_lshl_b32 %3, %3, 9\n"
            "s_add_u32 s20, %5, %3\n"
            "s_addc_u32 s21, %6, 0\n"
            "global_load_b128 %0, %4, s[20:21]\n"
            "s_waitcnt vmcnt(0)\n"
            "s_add_i32 %2, %2, 1\n"
            "s_add_i32 %1, %1, -1\n"
            "s_cmp_lg_u32 %1, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(d0), "+s"(cnt), "+s"(stepIdx), "+s"(offBytes)
            : "v"(laneOff), "s"(baseLo), "s"(baseHi) : "s20", "s21", "scc", "memory");
    } else if constexpr (PeerKind == 10) {
        uint32_t baseLo = static_cast<uint32_t>(basePtr);
        uint32_t baseHi = static_cast<uint32_t>(basePtr >> 32);
        uint32_t offBytes = 0;
        (void)curPtr;
        asm volatile(
            "1:\n"
            "s_and_b32 %6, %5, 1023\n"
            "s_lshl_b32 %6, %6, 11\n"
            "s_add_u32 s20, %8, %6\n"
            "s_addc_u32 s21, %9, 0\n"
            "global_load_b128 %0, %7, s[20:21]\n"
            "global_load_b128 %1, %7, s[20:21] offset:512\n"
            "global_load_b128 %2, %7, s[20:21] offset:1024\n"
            "global_load_b128 %3, %7, s[20:21] offset:1536\n"
            "s_waitcnt vmcnt(0)\n"
            "s_add_i32 %5, %5, 1\n"
            "s_add_i32 %4, %4, -1\n"
            "s_cmp_lg_u32 %4, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+v"(d0), "+v"(d1), "+v"(d2), "+v"(d3), "+s"(cnt),
              "+s"(stepIdx), "+s"(offBytes)
            : "v"(laneOff), "s"(baseLo), "s"(baseHi) : "s20", "s21", "scc", "memory");
    }
    const uint64_t t1 = readShaderCycles();
    if (lane == 0 && writeOut) {
        waveCycles[wave] = t1 - t0;
        waveChecksums[wave] = (PeerKind == 4)
            ? (w0 + w1 + w2 + w3)
            : (d0[0] + d1[0] + d2[0] + d3[0]);
    }
}

#define DEFINE_PEER_KERNEL(name, pk)                                           \
    extern "C" __global__ void name(PROBE_ARGS)                                \
    {                                                                          \
        runPeerVgpr<pk>(                                                       \
            waveCycles, waveChecksums, input, repeatGroups, activeMask,        \
            roleMask, param0, param1);                                         \
    }

DEFINE_PEER_KERNEL(wmma_hz_peer_ds_ld128_n1_kernel, 0)
DEFINE_PEER_KERNEL(wmma_hz_peer_ds_ld128_n4_kernel, 1)
DEFINE_PEER_KERNEL(wmma_hz_peer_ds_ld128_n8_kernel, 2)
DEFINE_PEER_KERNEL(wmma_hz_peer_ds_ld128_n8_k4_kernel, 3)
DEFINE_PEER_KERNEL(wmma_hz_peer_ds_ld32_n4_kernel, 4)
DEFINE_PEER_KERNEL(wmma_hz_peer_ds_st128_n4_kernel, 5)
DEFINE_PEER_KERNEL(wmma_hz_peer_ds_st128_n8_kernel, 6)
DEFINE_PEER_KERNEL(wmma_hz_peer_gld128_l0v_n1_kernel, 7)
DEFINE_PEER_KERNEL(wmma_hz_peer_gld128_l0v_n4_kernel, 8)
DEFINE_PEER_KERNEL(wmma_hz_peer_gld128_mall_n1_kernel, 9)
DEFINE_PEER_KERNEL(wmma_hz_peer_gld128_mall_n4_kernel, 10)

// ============================================================================
// Study B2: Barrier-synchronized 1-cycle phase tomography (0..35 cycles)
// param0 = peer s_nop count (0..35)
// param1 = 0: WMMA starts immediately (isolates peer ISSUE during WMMA)
//          1: WMMA delays 20 cycles   (isolates peer RETURN during WMMA)
// PeerOpKind:
//   0 = ds_load_b128 + lgkmcnt(0)
//   1 = ds_store_b128 + lgkmcnt(0)
//   2 = global_load_b128 (L0V hit) + vmcnt(0)
// ============================================================================
template <int PeerOpKind, int Phase, int WmmaDelay>
__device__ __forceinline__ void runPhaseBody(
    fp32x8_t& c, const fp16x16_t& a, const fp16x16_t& b,
    u32x4_t& d0, uint32_t ldsAddr, uint32_t laneOff, uint64_t basePtr,
    uint32_t reps, bool isPeer)
{
    if (!isPeer) {
        #pragma unroll 1
        for (uint32_t i = 0; i < reps; ++i) {
            asm volatile("s_barrier" ::: "memory");
            emitSNops<WmmaDelay>();
            asm volatile(
                "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0\n"
                "v_wmma_f32_16x16x16_f16 %0, %1, %2, %0\n"
                "s_waitcnt_depctr depctr_va_vdst(0)\n"
                : "+v"(c) : "v"(a), "v"(b) : "memory");
        }
    } else {
        #pragma unroll 1
        for (uint32_t i = 0; i < reps; ++i) {
            asm volatile("s_barrier" ::: "memory");
            emitSNops<Phase>();
            if constexpr (PeerOpKind == 0) {
                asm volatile(
                    "ds_load_b128 %0, %1\n"
                    "s_waitcnt lgkmcnt(0)\n"
                    : "+v"(d0) : "v"(ldsAddr) : "memory");
            } else if constexpr (PeerOpKind == 1) {
                asm volatile(
                    "ds_store_b128 %0, %1\n"
                    "s_waitcnt lgkmcnt(0)\n"
                    :: "v"(ldsAddr), "v"(d0) : "memory");
            } else if constexpr (PeerOpKind == 2) {
                asm volatile(
                    "global_load_b128 %0, %1, %2\n"
                    "s_waitcnt vmcnt(0)\n"
                    : "+v"(d0) : "v"(laneOff), "s"(basePtr) : "memory");
            }
        }
    }
}

template <int PeerOpKind, int WmmaDelay>
__device__ __forceinline__ void dispatchPhase(
    uint32_t phase,
    fp32x8_t& c, const fp16x16_t& a, const fp16x16_t& b,
    u32x4_t& d0, uint32_t ldsAddr, uint32_t laneOff, uint64_t basePtr,
    uint32_t reps, bool isPeer)
{
    switch (phase) {
    case 0:  runPhaseBody<PeerOpKind, 0,  WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 1:  runPhaseBody<PeerOpKind, 1,  WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 2:  runPhaseBody<PeerOpKind, 2,  WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 3:  runPhaseBody<PeerOpKind, 3,  WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 4:  runPhaseBody<PeerOpKind, 4,  WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 5:  runPhaseBody<PeerOpKind, 5,  WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 6:  runPhaseBody<PeerOpKind, 6,  WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 7:  runPhaseBody<PeerOpKind, 7,  WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 8:  runPhaseBody<PeerOpKind, 8,  WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 9:  runPhaseBody<PeerOpKind, 9,  WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 10: runPhaseBody<PeerOpKind, 10, WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 11: runPhaseBody<PeerOpKind, 11, WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 12: runPhaseBody<PeerOpKind, 12, WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 14: runPhaseBody<PeerOpKind, 14, WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 16: runPhaseBody<PeerOpKind, 16, WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 18: runPhaseBody<PeerOpKind, 18, WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 20: runPhaseBody<PeerOpKind, 20, WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 24: runPhaseBody<PeerOpKind, 24, WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 28: runPhaseBody<PeerOpKind, 28, WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    case 32: runPhaseBody<PeerOpKind, 32, WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    default: runPhaseBody<PeerOpKind, 0,  WmmaDelay>(c,a,b,d0,ldsAddr,laneOff,basePtr,reps,isPeer); break;
    }
}

template <int PeerOpKind>
__device__ __forceinline__ void runPhaseSweep(PROBE_ARGS)
{
    (void)param1;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & (kWaveSize - 1u);
    const bool writeOut = blockIdx.x == 0;
    if (lane == 0 && writeOut) {
        waveCycles[wave] = 0;
        waveChecksums[wave] = 0;
    }
    __shared__ __align__(16) uint32_t sharedBuf[kSharedWords];
    #pragma unroll 1
    for (uint32_t i = lane; i < kSharedWords; i += kWaveSize) {
        sharedBuf[i] = kPeerWord;
    }
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __syncthreads();

    if ((activeMask & (1u << wave)) == 0) {
        #pragma unroll 1
        for (uint32_t i = 0; i < repeatGroups; ++i) {
            asm volatile("s_barrier" ::: "memory");
        }
        return;
    }

    const bool isPeer = ((roleMask >> wave) & 1u) != 0;
    const uint32_t ldsAddr =
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(sharedBuf)) +
        (wave & 3u) * 1024u + (lane & 15u) * 16u + ((lane >> 4) * 256u);
    const uint64_t basePtr = reinterpret_cast<uint64_t>(input);
    const uint32_t laneOff = lane * 16u;
    fp16x16_t a = makeHalfFrag(0x3c00u);
    fp16x16_t b = makeHalfFrag(0x3c00u);
    fp32x8_t c = makeZeroAcc();
    u32x4_t d0 = {kPeerWord, kPeerWord, kPeerWord, kPeerWord};

    const uint64_t t0 = readShaderCycles();
    if (param1 == 0) {
        dispatchPhase<PeerOpKind, 0>(
            param0, c, a, b, d0, ldsAddr, laneOff, basePtr, repeatGroups, isPeer);
    } else {
        dispatchPhase<PeerOpKind, 20>(
            param0, c, a, b, d0, ldsAddr, laneOff, basePtr, repeatGroups, isPeer);
    }
    const uint64_t t1 = readShaderCycles();
    if (lane == 0 && writeOut) {
        waveCycles[wave] = t1 - t0;
        waveChecksums[wave] = isPeer ? d0[0] : floatBits(c[0]);
    }
}

#define DEFINE_PHASE_KERNEL(name, pk)                                          \
    extern "C" __global__ void name(PROBE_ARGS)                                \
    {                                                                          \
        runPhaseSweep<pk>(                                                     \
            waveCycles, waveChecksums, input, repeatGroups, activeMask,        \
            roleMask, param0, param1);                                         \
    }

DEFINE_PHASE_KERNEL(wmma_hz_phase_ds_ld128_kernel, 0)
DEFINE_PHASE_KERNEL(wmma_hz_phase_ds_st128_kernel, 1)
DEFINE_PHASE_KERNEL(wmma_hz_phase_gld128_l0v_kernel, 2)

using KernelFn = void (*)(PROBE_ARGS);

struct KernelEntry {
    const char* name;
    KernelFn fn;
};

const KernelEntry kKernels[] = {
    {"wmma_hz_creuse_b1_nodly_kernel", wmma_hz_creuse_b1_nodly_kernel},
    {"wmma_hz_creuse_b1_dly1head_kernel", wmma_hz_creuse_b1_dly1head_kernel},
    {"wmma_hz_creuse_b2_nodly_kernel", wmma_hz_creuse_b2_nodly_kernel},
    {"wmma_hz_creuse_b2_dly1head_kernel", wmma_hz_creuse_b2_dly1head_kernel},
    {"wmma_hz_creuse_b2_dly1mid_kernel", wmma_hz_creuse_b2_dly1mid_kernel},
    {"wmma_hz_creuse_b4_nodly_kernel", wmma_hz_creuse_b4_nodly_kernel},
    {"wmma_hz_creuse_b4_dly1head_kernel", wmma_hz_creuse_b4_dly1head_kernel},
    {"wmma_hz_creuse_b4_dly1mid_kernel", wmma_hz_creuse_b4_dly1mid_kernel},
    {"wmma_hz_creuse_b4_dly2mid_kernel", wmma_hz_creuse_b4_dly2mid_kernel},
    {"wmma_hz_creuse_b6_nodly_kernel", wmma_hz_creuse_b6_nodly_kernel},
    {"wmma_hz_creuse_b6_dly1head_kernel", wmma_hz_creuse_b6_dly1head_kernel},
    {"wmma_hz_creuse_b6_dly1mid_kernel", wmma_hz_creuse_b6_dly1mid_kernel},
    {"wmma_hz_creuse_b6_dly4mid_kernel", wmma_hz_creuse_b6_dly4mid_kernel},
    {"wmma_hz_cons_indep_wmma_nodly_kernel", wmma_hz_cons_indep_wmma_nodly_kernel},
    {"wmma_hz_cons_indep_wmma_dly1_kernel", wmma_hz_cons_indep_wmma_dly1_kernel},
    {"wmma_hz_cons_indep_valu_nodly_kernel", wmma_hz_cons_indep_valu_nodly_kernel},
    {"wmma_hz_cons_indep_valu_dly1_kernel", wmma_hz_cons_indep_valu_dly1_kernel},
    {"wmma_hz_cons_dep_valu_nodly_kernel", wmma_hz_cons_dep_valu_nodly_kernel},
    {"wmma_hz_cons_dep_valu_dly1_kernel", wmma_hz_cons_dep_valu_dly1_kernel},
    {"wmma_hz_cons_indep_valu_n4_dly1_kernel", wmma_hz_cons_indep_valu_n4_dly1_kernel},
    {"wmma_hz_salu_w0_kernel", wmma_hz_salu_w0_kernel},
    {"wmma_hz_salu_w1_kernel", wmma_hz_salu_w1_kernel},
    {"wmma_hz_salu_w1_dlysalu_kernel", wmma_hz_salu_w1_dlysalu_kernel},
    {"wmma_hz_salu_w1_4salu_kernel", wmma_hz_salu_w1_4salu_kernel},
    {"wmma_hz_salu_w1_vmov7_kernel", wmma_hz_salu_w1_vmov7_kernel},
    {"wmma_hz_salu_w2_vmov7_kernel", wmma_hz_salu_w2_vmov7_kernel},
    {"wmma_hz_peer_ds_ld128_n1_kernel", wmma_hz_peer_ds_ld128_n1_kernel},
    {"wmma_hz_peer_ds_ld128_n4_kernel", wmma_hz_peer_ds_ld128_n4_kernel},
    {"wmma_hz_peer_ds_ld128_n8_kernel", wmma_hz_peer_ds_ld128_n8_kernel},
    {"wmma_hz_peer_ds_ld128_n8_k4_kernel", wmma_hz_peer_ds_ld128_n8_k4_kernel},
    {"wmma_hz_peer_ds_ld32_n4_kernel", wmma_hz_peer_ds_ld32_n4_kernel},
    {"wmma_hz_peer_ds_st128_n4_kernel", wmma_hz_peer_ds_st128_n4_kernel},
    {"wmma_hz_peer_ds_st128_n8_kernel", wmma_hz_peer_ds_st128_n8_kernel},
    {"wmma_hz_peer_gld128_l0v_n1_kernel", wmma_hz_peer_gld128_l0v_n1_kernel},
    {"wmma_hz_peer_gld128_l0v_n4_kernel", wmma_hz_peer_gld128_l0v_n4_kernel},
    {"wmma_hz_peer_gld128_mall_n1_kernel", wmma_hz_peer_gld128_mall_n1_kernel},
    {"wmma_hz_peer_gld128_mall_n4_kernel", wmma_hz_peer_gld128_mall_n4_kernel},
    {"wmma_hz_phase_ds_ld128_kernel", wmma_hz_phase_ds_ld128_kernel},
    {"wmma_hz_phase_ds_st128_kernel", wmma_hz_phase_ds_st128_kernel},
    {"wmma_hz_phase_gld128_l0v_kernel", wmma_hz_phase_gld128_l0v_kernel},
};

KernelFn findKernel(const std::string& name)
{
    for (const auto& e : kKernels) {
        if (name == e.name) {
            return e.fn;
        }
    }
    fail("unknown kernel: " + name);
}

}  // namespace

int main(int argc, char** argv)
{
    std::string kernelName = "wmma_hz_creuse_b2_nodly_kernel";
    uint32_t gridX = 1;
    uint32_t blockX = 256;
    uint32_t repeatGroups = 256;
    uint32_t activeMask = 0x01;
    uint32_t roleMask = 0x00;
    uint32_t param0 = 0;
    uint32_t param1 = 0;
    uint32_t warmup = 2;
    uint32_t iters = 1;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--kernel") == 0) {
            if (i + 1 >= argc) fail("--kernel requires a value");
            kernelName = argv[++i];
        } else if (std::strcmp(argv[i], "--grid-x") == 0) {
            gridX = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--block-x") == 0) {
            blockX = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--repeat") == 0) {
            repeatGroups = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--mask") == 0) {
            activeMask = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--role") == 0) {
            roleMask = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--param0") == 0) {
            param0 = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--param1") == 0) {
            param1 = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--warmup") == 0) {
            warmup = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--iters") == 0) {
            iters = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--list") == 0) {
            for (const auto& e : kKernels) {
                std::cout << e.name << "\n";
            }
            return 0;
        } else {
            fail(std::string("unknown argument: ") + argv[i]);
        }
    }

    KernelFn fn = findKernel(kernelName);
    const uint32_t waves = blockX / kWaveSize;
    std::vector<uint32_t> hostIn(kInputVecs * 4u, kPeerWord);
    uint64_t* devCycles = nullptr;
    uint32_t* devChk = nullptr;
    uint32_t* devIn = nullptr;
    checkHip(hipMalloc(&devCycles, kMaxWaves * sizeof(uint64_t)), "hipMalloc cycles");
    checkHip(hipMalloc(&devChk, kMaxWaves * sizeof(uint32_t)), "hipMalloc chk");
    checkHip(hipMalloc(&devIn, hostIn.size() * sizeof(uint32_t)), "hipMalloc input");
    checkHip(hipMemcpy(devIn, hostIn.data(), hostIn.size() * sizeof(uint32_t), hipMemcpyHostToDevice), "hipMemcpy in");

    for (uint32_t i = 0; i < warmup; ++i) {
        hipLaunchKernelGGL(
            fn, dim3(gridX, 1, 1), dim3(blockX, 1, 1), 0, nullptr,
            devCycles, devChk, devIn, repeatGroups, activeMask, roleMask, param0, param1);
    }
    checkHip(hipDeviceSynchronize(), "warmup sync");

    for (uint32_t i = 0; i < iters; ++i) {
        hipLaunchKernelGGL(
            fn, dim3(gridX, 1, 1), dim3(blockX, 1, 1), 0, nullptr,
            devCycles, devChk, devIn, repeatGroups, activeMask, roleMask, param0, param1);
    }
    checkHip(hipDeviceSynchronize(), "run sync");

    std::vector<uint64_t> hostCycles(kMaxWaves, 0);
    std::vector<uint32_t> hostChk(kMaxWaves, 0);
    checkHip(hipMemcpy(hostCycles.data(), devCycles, kMaxWaves * sizeof(uint64_t), hipMemcpyDeviceToHost), "copy cycles");
    checkHip(hipMemcpy(hostChk.data(), devChk, kMaxWaves * sizeof(uint32_t), hipMemcpyDeviceToHost), "copy chk");

    std::cout << "kernel=" << kernelName << " grid_x=" << gridX << " block_x=" << blockX
              << " repeat=" << repeatGroups << " mask=0x" << std::hex << activeMask
              << " role=0x" << roleMask << std::dec
              << " param0=" << param0 << " param1=" << param1 << "\n";
    for (uint32_t w = 0; w < waves; ++w) {
        if ((activeMask & (1u << w)) == 0) continue;
        std::cout << "wave" << w << ": timer_cycles=" << hostCycles[w]
                  << " checksum=0x" << std::hex << hostChk[w] << std::dec << "\n";
    }

    checkHip(hipFree(devCycles), "free cycles");
    checkHip(hipFree(devChk), "free chk");
    checkHip(hipFree(devIn), "free input");
    return 0;
}
