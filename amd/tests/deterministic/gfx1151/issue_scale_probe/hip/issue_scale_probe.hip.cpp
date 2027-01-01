#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kWaveSize = 32;
constexpr uint32_t kWGX = 256;
constexpr uint32_t kWavesPerWG = kWGX / kWaveSize;

using v4u_t = uint32_t __attribute__((vector_size(16)));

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

__device__ __forceinline__ bool waveSelected(const uint32_t wave, const uint32_t mask)
{
    return (mask & (1u << wave)) != 0;
}

#define ISSUE_SCALE_PROBE_ARGS                                                \
    uint64_t* waveCycles,                                                     \
    uint32_t* waveChecksums,                                                  \
    uint32_t* waveSinks,                                                      \
    const uint32_t* input,                                                    \
    uint64_t* auxA,                                                           \
    uint64_t* auxB,                                                           \
    uint32_t repeatGroups,                                                    \
    uint32_t activeMask,                                                      \
    uint32_t roleMask,                                                        \
    uint32_t param0,                                                          \
    uint32_t param1,                                                          \
    uint32_t param2,                                                          \
    uint32_t loadRanks

#define PROBE_PROLOGUE()                                                      \
    (void)waveSinks;                                                          \
    (void)input;                                                              \
    (void)auxA;                                                               \
    (void)auxB;                                                               \
    (void)roleMask;                                                           \
    (void)param0;                                                             \
    (void)param1;                                                             \
    (void)param2;                                                             \
    (void)loadRanks;                                                          \
    const uint32_t wave = threadIdx.x >> 5;                                   \
    const uint32_t lane = threadIdx.x & (kWaveSize - 1u);                     \
    const bool writeOut = blockIdx.x == 0;                                    \
    if (lane == 0 && writeOut) {                                              \
        waveCycles[wave] = 0;                                                 \
        waveChecksums[wave] = 0;                                              \
        waveSinks[wave] = 0;                                                  \
    }                                                                         \
    if (!waveSelected(wave, activeMask)) {                                    \
        return;                                                               \
    }                                                                         \
    const uint64_t probeStart = clock64()

#define PROBE_EPILOGUE(checksumExpr)                                          \
    const uint64_t probeEnd = clock64();                                      \
    const uint32_t probeChecksum = (checksumExpr);                            \
    if (lane == 0 && writeOut) {                                              \
        waveCycles[wave] = probeEnd - probeStart;                             \
        waveChecksums[wave] = probeChecksum;                                  \
        waveSinks[wave] = wave + 1u;                                          \
    }

#define SALU_ADD4()                                                           \
    "s_add_u32 %0, %0, 1\n\t"                                                 \
    "s_add_u32 %1, %1, 1\n\t"                                                 \
    "s_add_u32 %2, %2, 1\n\t"                                                 \
    "s_add_u32 %3, %3, 1\n\t"

#define SALU_ADD32()                                                          \
    SALU_ADD4() SALU_ADD4() SALU_ADD4() SALU_ADD4()                           \
    SALU_ADD4() SALU_ADD4() SALU_ADD4() SALU_ADD4()

#define VALU_ADD4()                                                           \
    "v_add_nc_u32_e32 %0, 1, %0\n\t"                                          \
    "v_add_nc_u32_e32 %1, 1, %1\n\t"                                          \
    "v_add_nc_u32_e32 %2, 1, %2\n\t"                                          \
    "v_add_nc_u32_e32 %3, 1, %3\n\t"

#define VALU_ADD16()                                                          \
    VALU_ADD4() VALU_ADD4() VALU_ADD4() VALU_ADD4()

#define LOOP_TAIL(base)                                                       \
    "s_add_u32 " base ", " base ", 1\n\t"                                     \
    "s_cmp_lt_u32 " base ", %5\n\t"                                           \
    "s_cbranch_scc1 .Lloop_%=\n\t"

#define DEFINE_KERNEL(name, body)                                             \
    extern "C" __global__ void name(ISSUE_SCALE_PROBE_ARGS)                   \
    {                                                                         \
        PROBE_PROLOGUE();                                                     \
        const uint32_t checksum = body;                                       \
        PROBE_EPILOGUE(checksum + wave);                                      \
    }

__device__ __forceinline__ uint32_t bodySaluIndep(const uint32_t repeat)
{
    uint32_t a = 0, b = 0, c = 0, d = 0, ctr = 0;
    asm volatile(
        ".Lloop_%=:\n\t"
        SALU_ADD32()
        "s_add_u32 %4, %4, 1\n\t"
        "s_cmp_lt_u32 %4, %5\n\t"
        "s_cbranch_scc1 .Lloop_%=\n\t"
        : "+s"(a), "+s"(b), "+s"(c), "+s"(d), "+s"(ctr)
        : "s"(repeat)
        : "memory");
    return a + b + c + d;
}

__device__ __forceinline__ uint32_t bodySaluDep(const uint32_t repeat)
{
    uint32_t a = 0, ctr = 0;
    asm volatile(
        ".Lloop_%=:\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %1, %1, 1\n\t"
        "s_cmp_lt_u32 %1, %2\n\t"
        "s_cbranch_scc1 .Lloop_%=\n\t"
        : "+s"(a), "+s"(ctr)
        : "s"(repeat)
        : "memory");
    return a;
}

#define DEFINE_CMP_BRANCH_KERNEL(name, fillers)                               \
__device__ __forceinline__ uint32_t body_##name(const uint32_t repeat)        \
{                                                                             \
    uint32_t ctr = 0, limit = repeat, f0 = 0, f1 = 0, f2 = 0, f3 = 0;         \
    uint32_t f4 = 0, f5 = 0, f6 = 0, f7 = 0;                                  \
    asm volatile(                                                             \
        ".Lloop_%=:\n\t"                                                      \
        "s_add_u32 %0, %0, 1\n\t"                                             \
        "s_cmp_lt_u32 %0, %1\n\t"                                             \
        fillers                                                               \
        "s_cbranch_scc1 .Lloop_%=\n\t"                                        \
        : "+s"(ctr), "+s"(limit),                                             \
          "+s"(f0), "+s"(f1), "+s"(f2), "+s"(f3),                             \
          "+s"(f4), "+s"(f5), "+s"(f6), "+s"(f7)                              \
        :                                                                     \
        : "memory");                                                          \
    return ctr;                                                               \
}                                                                             \
DEFINE_KERNEL(name, body_##name(repeatGroups))

#define FILL0 ""
#define FILL1 "s_mov_b32 %2, 1\n\t"
#define FILL2 FILL1 "s_mov_b32 %3, 1\n\t"
#define FILL4 FILL2 "s_mov_b32 %4, 1\n\t" "s_mov_b32 %5, 1\n\t"
#define FILL8 FILL4 "s_mov_b32 %6, 1\n\t" "s_mov_b32 %7, 1\n\t" \
              "s_mov_b32 %8, 1\n\t" "s_mov_b32 %9, 1\n\t"

DEFINE_CMP_BRANCH_KERNEL(issue_scale_probe_cmp_branch_f0_kernel, FILL0)
DEFINE_CMP_BRANCH_KERNEL(issue_scale_probe_cmp_branch_f1_kernel, FILL1)
DEFINE_CMP_BRANCH_KERNEL(issue_scale_probe_cmp_branch_f2_kernel, FILL2)
DEFINE_CMP_BRANCH_KERNEL(issue_scale_probe_cmp_branch_f4_kernel, FILL4)
DEFINE_CMP_BRANCH_KERNEL(issue_scale_probe_cmp_branch_f8_kernel, FILL8)

__device__ __forceinline__ uint32_t bodyBranchNotTaken(const uint32_t repeat)
{
    uint32_t ctr = 0;
    asm volatile(
        ".Lloop_%=:\n\t"
        "s_cbranch_execz .Lnt_%=_0\n\t"
        ".Lnt_%=_0:\n\t"
        "s_cbranch_execz .Lnt_%=_1\n\t"
        ".Lnt_%=_1:\n\t"
        "s_cbranch_execz .Lnt_%=_2\n\t"
        ".Lnt_%=_2:\n\t"
        "s_cbranch_execz .Lnt_%=_3\n\t"
        ".Lnt_%=_3:\n\t"
        "s_cbranch_execz .Lnt_%=_4\n\t"
        ".Lnt_%=_4:\n\t"
        "s_cbranch_execz .Lnt_%=_5\n\t"
        ".Lnt_%=_5:\n\t"
        "s_cbranch_execz .Lnt_%=_6\n\t"
        ".Lnt_%=_6:\n\t"
        "s_cbranch_execz .Lnt_%=_7\n\t"
        ".Lnt_%=_7:\n\t"
        "s_add_u32 %0, %0, 1\n\t"
        "s_cmp_lt_u32 %0, %1\n\t"
        "s_cbranch_scc1 .Lloop_%=\n\t"
        : "+s"(ctr)
        : "s"(repeat)
        : "memory");
    return ctr;
}
DEFINE_KERNEL(issue_scale_probe_branch_nottaken_kernel,
              bodyBranchNotTaken(repeatGroups))

__device__ __forceinline__ uint32_t bodySaluIndep8(const uint32_t repeat)
{
    uint32_t a = 0, b = 0, c = 0, d = 0, ctr = 0;
    asm volatile(
        ".Lloop_%=:\n\t"
        SALU_ADD4() SALU_ADD4()
        "s_add_u32 %4, %4, 1\n\t"
        "s_cmp_lt_u32 %4, %5\n\t"
        "s_cbranch_scc1 .Lloop_%=\n\t"
        : "+s"(a), "+s"(b), "+s"(c), "+s"(d), "+s"(ctr)
        : "s"(repeat)
        : "memory");
    return a + b + c + d;
}
DEFINE_KERNEL(issue_scale_probe_salu_indep_kernel,
              bodySaluIndep(repeatGroups))

__device__ __forceinline__ uint32_t bodySaluDep32(const uint32_t repeat)
{
    uint32_t a = 0, ctr = 0;
    asm volatile(
        ".Lloop_%=:\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t" "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %0, %0, 1\n\t"
        "s_add_u32 %1, %1, 1\n\t"
        "s_cmp_lt_u32 %1, %2\n\t"
        "s_cbranch_scc1 .Lloop_%=\n\t"
        : "+s"(a), "+s"(ctr)
        : "s"(repeat)
        : "memory");
    return a;
}
DEFINE_KERNEL(issue_scale_probe_salu_dep_kernel,
              bodySaluDep32(repeatGroups))

__device__ __forceinline__ uint32_t bodyGetregB2B(const uint32_t repeat)
{
    uint32_t g = 0, acc = 0, ctr = 0;
    asm volatile(
        ".Lloop_%=:\n\t"
        "s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
        "s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
        "s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
        "s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
        "s_and_b32 %0, %0, 0\n\t"
        "s_add_u32 %1, %1, %0\n\t"
        "s_add_u32 %2, %2, 1\n\t"
        "s_cmp_lt_u32 %2, %3\n\t"
        "s_cbranch_scc1 .Lloop_%=\n\t"
        : "+&s"(g), "+s"(acc), "+s"(ctr)
        : "s"(repeat)
        : "memory");
    return acc + ctr;
}
DEFINE_KERNEL(issue_scale_probe_getreg_b2b_kernel,
              bodyGetregB2B(repeatGroups))

#define DEFINE_GETREG_KERNEL(name, fillers)                                   \
__device__ __forceinline__ uint32_t body_##name(const uint32_t repeat)        \
{                                                                             \
    uint32_t g = 0, acc = 0, ctr = 0;                                         \
    uint32_t f0 = 0, f1 = 0, f2 = 0, f3 = 0;                                  \
    uint32_t f4 = 0, f5 = 0, f6 = 0, f7 = 0;                                  \
    asm volatile(                                                             \
        ".Lloop_%=:\n\t"                                                      \
        "s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"             \
        fillers                                                               \
        "s_and_b32 %0, %0, 0\n\t"                                             \
        "s_add_u32 %1, %1, %0\n\t"                                            \
        "s_add_u32 %2, %2, 1\n\t"                                             \
        "s_cmp_lt_u32 %2, %11\n\t"                                            \
        "s_cbranch_scc1 .Lloop_%=\n\t"                                        \
        : "+&s"(g), "+s"(acc), "+s"(ctr),                                     \
          "+s"(f0), "+s"(f1), "+s"(f2), "+s"(f3),                             \
          "+s"(f4), "+s"(f5), "+s"(f6), "+s"(f7)                              \
        : "s"(repeat)                                                         \
        : "memory");                                                          \
    return acc + ctr;                                                         \
}                                                                             \
DEFINE_KERNEL(name, body_##name(repeatGroups))

DEFINE_GETREG_KERNEL(issue_scale_probe_getreg_f0_kernel, "")
DEFINE_GETREG_KERNEL(issue_scale_probe_getreg_f4_kernel,
                     "s_mov_b32 %3, 1\n\t" "s_mov_b32 %4, 1\n\t"
                     "s_mov_b32 %5, 1\n\t" "s_mov_b32 %6, 1\n\t")
DEFINE_GETREG_KERNEL(issue_scale_probe_getreg_f8_kernel,
                     "s_mov_b32 %3, 1\n\t" "s_mov_b32 %4, 1\n\t"
                     "s_mov_b32 %5, 1\n\t" "s_mov_b32 %6, 1\n\t"
                     "s_mov_b32 %7, 1\n\t" "s_mov_b32 %8, 1\n\t"
                     "s_mov_b32 %9, 1\n\t" "s_mov_b32 %10, 1\n\t")
DEFINE_GETREG_KERNEL(issue_scale_probe_getreg_f16_kernel,
                     "s_mov_b32 %3, 1\n\t" "s_mov_b32 %4, 1\n\t"
                     "s_mov_b32 %5, 1\n\t" "s_mov_b32 %6, 1\n\t"
                     "s_mov_b32 %7, 1\n\t" "s_mov_b32 %8, 1\n\t"
                     "s_mov_b32 %9, 1\n\t" "s_mov_b32 %10, 1\n\t"
                     "s_mov_b32 %3, 1\n\t" "s_mov_b32 %4, 1\n\t"
                     "s_mov_b32 %5, 1\n\t" "s_mov_b32 %6, 1\n\t"
                     "s_mov_b32 %7, 1\n\t" "s_mov_b32 %8, 1\n\t"
                     "s_mov_b32 %9, 1\n\t" "s_mov_b32 %10, 1\n\t")

#define DEFINE_VALU_KERNEL(name, delayString)                                \
__device__ __forceinline__ uint32_t body_##name(const uint32_t repeat)        \
{                                                                             \
    uint32_t a = 0, b = 0, c = 0, d = 0, ctr = 0;                             \
    asm volatile(                                                             \
        ".Lloop_%=:\n\t"                                                      \
        "v_add_nc_u32_e32 %0, 1, %0\n\t"                                      \
        "v_add_nc_u32_e32 %1, 1, %1\n\t"                                      \
        delayString                                                           \
        "v_add_nc_u32_e32 %2, 1, %2\n\t"                                      \
        "v_add_nc_u32_e32 %3, 1, %3\n\t"                                      \
        "v_add_nc_u32_e32 %0, 1, %0\n\t"                                      \
        "v_add_nc_u32_e32 %1, 1, %1\n\t"                                      \
        "v_add_nc_u32_e32 %2, 1, %2\n\t"                                      \
        "v_add_nc_u32_e32 %3, 1, %3\n\t"                                      \
        "v_add_nc_u32_e32 %0, 1, %0\n\t"                                      \
        "v_add_nc_u32_e32 %1, 1, %1\n\t"                                      \
        "v_add_nc_u32_e32 %2, 1, %2\n\t"                                      \
        "v_add_nc_u32_e32 %3, 1, %3\n\t"                                      \
        "v_add_nc_u32_e32 %0, 1, %0\n\t"                                      \
        "v_add_nc_u32_e32 %1, 1, %1\n\t"                                      \
        "v_add_nc_u32_e32 %2, 1, %2\n\t"                                      \
        "v_add_nc_u32_e32 %3, 1, %3\n\t"                                      \
        "s_add_u32 %4, %4, 1\n\t"                                             \
        "s_cmp_lt_u32 %4, %5\n\t"                                             \
        "s_cbranch_scc1 .Lloop_%=\n\t"                                        \
        : "+v"(a), "+v"(b), "+v"(c), "+v"(d), "+s"(ctr)                       \
        : "s"(repeat)                                                         \
        : "memory");                                                          \
    return a + b + c + d;                                                     \
}                                                                             \
DEFINE_KERNEL(name, body_##name(repeatGroups))

DEFINE_VALU_KERNEL(issue_scale_probe_valu_only_kernel, "")
DEFINE_VALU_KERNEL(issue_scale_probe_valu_delay8_kernel,
    "s_delay_alu instid0(NO_DEP)\n\t"
    "s_delay_alu instid0(NO_DEP)\n\t"
    "s_delay_alu instid0(NO_DEP)\n\t"
    "s_delay_alu instid0(NO_DEP)\n\t"
    "s_delay_alu instid0(NO_DEP)\n\t"
    "s_delay_alu instid0(NO_DEP)\n\t"
    "s_delay_alu instid0(NO_DEP)\n\t"
    "s_delay_alu instid0(NO_DEP)\n\t")

#define VALU_A1_NO_ASM "v_add_nc_u32" "\n\t"
__device__ __forceinline__ uint32_t bodyValuA1(const uint32_t repeat) {
    uint32_t a = 0, ctr = 0;
    asm volatile(
        ".Lloop_%=:\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_add_u32 %1, %1, 1\n\t"
        "s_cmp_lt_u32 %1, %2\n\t"
        "s_cbranch_scc1 .Lloop_%=\n\t"
        : "+v"(a), "+s"(ctr)
        : "s"(repeat)
        : "memory");
    return a;
}
DEFINE_KERNEL(issue_scale_probe_valu_a1_kernel, bodyValuA1(repeatGroups))

#define VALU_A2_NO_ASM "v_add_nc_u32" "\n\t"
__device__ __forceinline__ uint32_t bodyValuA2(const uint32_t repeat) {
    uint32_t a = 0, b = 0, ctr = 0;
    asm volatile(
        ".Lloop_%=:\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_add_u32 %2, %2, 1\n\t"
        "s_cmp_lt_u32 %2, %3\n\t"
        "s_cbranch_scc1 .Lloop_%=\n\t"
        : "+v"(a), "+v"(b), "+s"(ctr)
        : "s"(repeat)
        : "memory");
    return a + b;
}
DEFINE_KERNEL(issue_scale_probe_valu_a2_kernel, bodyValuA2(repeatGroups))

#define VALU_A3_NO_ASM "v_add_nc_u32" "\n\t"
__device__ __forceinline__ uint32_t bodyValuA3(const uint32_t repeat) {
    uint32_t a = 0, b = 0, c = 0, ctr = 0;
    asm volatile(
        ".Lloop_%=:\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_add_u32 %3, %3, 1\n\t"
        "s_cmp_lt_u32 %3, %4\n\t"
        "s_cbranch_scc1 .Lloop_%=\n\t"
        : "+v"(a), "+v"(b), "+v"(c), "+s"(ctr)
        : "s"(repeat)
        : "memory");
    return a + b + c;
}
DEFINE_KERNEL(issue_scale_probe_valu_a3_kernel, bodyValuA3(repeatGroups))

#define VALU_A4_NO_ASM "v_add_nc_u32" "\n\t"
__device__ __forceinline__ uint32_t bodyValuA4(const uint32_t repeat) {
    uint32_t a = 0, b = 0, c = 0, d = 0, ctr = 0;
    asm volatile(
        ".Lloop_%=:\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %3, 1, %3\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %3, 1, %3\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %3, 1, %3\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %3, 1, %3\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %3, 1, %3\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %3, 1, %3\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %3, 1, %3\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %3, 1, %3\n\t"
        "s_add_u32 %4, %4, 1\n\t"
        "s_cmp_lt_u32 %4, %5\n\t"
        "s_cbranch_scc1 .Lloop_%=\n\t"
        : "+v"(a), "+v"(b), "+v"(c), "+v"(d), "+s"(ctr)
        : "s"(repeat)
        : "memory");
    return a + b + c + d;
}
DEFINE_KERNEL(issue_scale_probe_valu_a4_kernel, bodyValuA4(repeatGroups))

#define VALU_A5_NO_ASM "v_add_nc_u32" "\n\t"
__device__ __forceinline__ uint32_t bodyValuA5(const uint32_t repeat) {
    uint32_t a = 0, b = 0, c = 0, d = 0, e = 0, ctr = 0;
    asm volatile(
        ".Lloop_%=:\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %3, 1, %3\n\t"
        "v_add_nc_u32_e32 %4, 1, %4\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %3, 1, %3\n\t"
        "v_add_nc_u32_e32 %4, 1, %4\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %3, 1, %3\n\t"
        "v_add_nc_u32_e32 %4, 1, %4\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %3, 1, %3\n\t"
        "v_add_nc_u32_e32 %4, 1, %4\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %3, 1, %3\n\t"
        "v_add_nc_u32_e32 %4, 1, %4\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "v_add_nc_u32_e32 %3, 1, %3\n\t"
        "v_add_nc_u32_e32 %4, 1, %4\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_add_u32 %5, %5, 1\n\t"
        "s_cmp_lt_u32 %5, %6\n\t"
        "s_cbranch_scc1 .Lloop_%=\n\t"
        : "+v"(a), "+v"(b), "+v"(c), "+v"(d), "+v"(e), "+s"(ctr)
        : "s"(repeat)
        : "memory");
    return a + b + c + d + e;
}
DEFINE_KERNEL(issue_scale_probe_valu_a5_kernel, bodyValuA5(repeatGroups))

__device__ __forceinline__ uint32_t bodyValuA1Delay(const uint32_t repeat) {
    uint32_t a = 0, ctr = 0;
    asm volatile(
        ".Lloop_%=:\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_1)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_add_u32 %1, %1, 1\n\t"
        "s_cmp_lt_u32 %1, %2\n\t"
        "s_cbranch_scc1 .Lloop_%=\n\t"
        : "+v"(a), "+s"(ctr)
        : "s"(repeat)
        : "memory");
    return a;
}
DEFINE_KERNEL(issue_scale_probe_valu_a1_delay_kernel, bodyValuA1Delay(repeatGroups))

__device__ __forceinline__ uint32_t bodyValuA2Delay(const uint32_t repeat) {
    uint32_t a = 0, b = 0, ctr = 0;
    asm volatile(
        ".Lloop_%=:\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_2)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_add_u32 %2, %2, 1\n\t"
        "s_cmp_lt_u32 %2, %3\n\t"
        "s_cbranch_scc1 .Lloop_%=\n\t"
        : "+v"(a), "+v"(b), "+s"(ctr)
        : "s"(repeat)
        : "memory");
    return a + b;
}
DEFINE_KERNEL(issue_scale_probe_valu_a2_delay_kernel, bodyValuA2Delay(repeatGroups))

__device__ __forceinline__ uint32_t bodyValuA3Delay(const uint32_t repeat) {
    uint32_t a = 0, b = 0, c = 0, ctr = 0;
    asm volatile(
        ".Lloop_%=:\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %2, 1, %2\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %0, 1, %0\n\t"
        "s_delay_alu instid0(VALU_DEP_3)\n\t"
        "v_add_nc_u32_e32 %1, 1, %1\n\t"
        "s_add_u32 %3, %3, 1\n\t"
        "s_cmp_lt_u32 %3, %4\n\t"
        "s_cbranch_scc1 .Lloop_%=\n\t"
        : "+v"(a), "+v"(b), "+v"(c), "+s"(ctr)
        : "s"(repeat)
        : "memory");
    return a + b + c;
}
DEFINE_KERNEL(issue_scale_probe_valu_a3_delay_kernel, bodyValuA3Delay(repeatGroups))


#define SMEM_LOAD_ASM(off)                                                    \
    "s_load_b128 %0, %1, " #off "\n\t"                                        \
    "s_waitcnt lgkmcnt(0)\n\t"

__device__ __forceinline__ uint32_t bodySmemLatency(
    const uint32_t* input, const uint32_t repeat)
{
    uint64_t addr = reinterpret_cast<uintptr_t>(input);
    v4u_t d = {0, 0, 0, 0};
    uint32_t offset = 0;
    #pragma unroll 1
    for (uint32_t i = 0; i < repeat; ++i) {
        const uint64_t base = addr + offset;
        asm volatile(
            SMEM_LOAD_ASM(0) SMEM_LOAD_ASM(16)
            SMEM_LOAD_ASM(32) SMEM_LOAD_ASM(48)
            SMEM_LOAD_ASM(64) SMEM_LOAD_ASM(80)
            SMEM_LOAD_ASM(96) SMEM_LOAD_ASM(112)
            SMEM_LOAD_ASM(128) SMEM_LOAD_ASM(144)
            SMEM_LOAD_ASM(160) SMEM_LOAD_ASM(176)
            SMEM_LOAD_ASM(192) SMEM_LOAD_ASM(208)
            SMEM_LOAD_ASM(224) SMEM_LOAD_ASM(240)
            : "+s"(d)
            : "s"(base)
            : "memory");
        offset = (offset + 256u) & 8191u;
    }
    return d[0] + d[1] + d[2] + d[3];
}
DEFINE_KERNEL(issue_scale_probe_smem_latency_kernel,
              bodySmemLatency(input, repeatGroups))

__device__ __forceinline__ uint32_t bodySmemBurst4(
    const uint32_t* input, const uint32_t repeat)
{
    uint64_t addr = reinterpret_cast<uintptr_t>(input);
    v4u_t d = {0, 0, 0, 0};
    uint32_t offset = 0;
    #pragma unroll 1
    for (uint32_t i = 0; i < repeat; ++i) {
        const uint64_t base = addr + offset;
        asm volatile(
            "s_load_b128 %0, %1, 0\n\t"
            "s_load_b128 %0, %1, 16\n\t"
            "s_load_b128 %0, %1, 32\n\t"
            "s_load_b128 %0, %1, 48\n\t"
            "s_waitcnt lgkmcnt(0)\n\t"
            "s_load_b128 %0, %1, 64\n\t"
            "s_load_b128 %0, %1, 80\n\t"
            "s_load_b128 %0, %1, 96\n\t"
            "s_load_b128 %0, %1, 112\n\t"
            "s_waitcnt lgkmcnt(0)\n\t"
            "s_load_b128 %0, %1, 128\n\t"
            "s_load_b128 %0, %1, 144\n\t"
            "s_load_b128 %0, %1, 160\n\t"
            "s_load_b128 %0, %1, 176\n\t"
            "s_waitcnt lgkmcnt(0)\n\t"
            "s_load_b128 %0, %1, 192\n\t"
            "s_load_b128 %0, %1, 208\n\t"
            "s_load_b128 %0, %1, 224\n\t"
            "s_load_b128 %0, %1, 240\n\t"
            "s_waitcnt lgkmcnt(0)\n\t"
            : "+s"(d)
            : "s"(base)
            : "memory");
        offset = (offset + 256u) & 8191u;
    }
    return d[0] + d[1] + d[2] + d[3];
}
DEFINE_KERNEL(issue_scale_probe_smem_burst4_kernel,
              bodySmemBurst4(input, repeatGroups))

#define VALU_OP1 "v_add_nc_u32_e32 %0, 1, %0\n\t"
#define VALU_OP2 VALU_OP1 "v_add_nc_u32_e32 %1, 1, %1\n\t"
#define VALU_OP4 VALU_OP2 "v_add_nc_u32_e32 %2, 1, %2\n\t" "v_add_nc_u32_e32 %3, 1, %3\n\t"
#define VALU_OP8 VALU_OP4 VALU_OP4
#define VALU_OP16 VALU_OP8 VALU_OP8
#define VALU_OP32 VALU_OP16 VALU_OP16

#define DEFINE_CLAUSE_BODY(name, clause, block, seq)                          \
__device__ __forceinline__ uint32_t body_##name(const uint32_t repeat)        \
{                                                                             \
    uint32_t a = 0, b = 0, c = 0, d = 0, ctr = 0;                             \
    asm volatile(                                                             \
        ".Lloop_%=:\n\t"                                                      \
        seq                                                                   \
        "s_add_u32 %4, %4, 1\n\t"                                             \
        "s_cmp_lt_u32 %4, %5\n\t"                                             \
        "s_cbranch_scc1 .Lloop_%=\n\t"                                        \
        : "+v"(a), "+v"(b), "+v"(c), "+v"(d), "+s"(ctr)                       \
        : "s"(repeat)                                                         \
        : "memory");                                                          \
    return a + b + c + d;                                                     \
}                                                                             \
DEFINE_KERNEL(name, body_##name(repeatGroups))

#define CLAUSE4(im) "s_clause " im "\n\t" VALU_OP4
#define CLAUSE8(im) "s_clause " im "\n\t" VALU_OP8
#define CLAUSE16(im) "s_clause " im "\n\t" VALU_OP16
#define CLAUSE32(im) "s_clause " im "\n\t" VALU_OP32

DEFINE_CLAUSE_BODY(issue_scale_probe_clause_off_kernel, , , VALU_OP16 VALU_OP16)
DEFINE_CLAUSE_BODY(issue_scale_probe_clause_l4_kernel, , ,
                   CLAUSE4("3") CLAUSE4("3") CLAUSE4("3") CLAUSE4("3")
                   CLAUSE4("3") CLAUSE4("3") CLAUSE4("3") CLAUSE4("3"))
DEFINE_CLAUSE_BODY(issue_scale_probe_clause_l8_kernel, , ,
                   CLAUSE8("7") CLAUSE8("7") CLAUSE8("7") CLAUSE8("7"))
DEFINE_CLAUSE_BODY(issue_scale_probe_clause_l16_kernel, , ,
                   CLAUSE16("15") CLAUSE16("15"))
DEFINE_CLAUSE_BODY(issue_scale_probe_clause_l32_kernel, , ,
                   CLAUSE32("31"))
DEFINE_CLAUSE_BODY(issue_scale_probe_clause_l16_b4_kernel, , ,
                   CLAUSE16("0x40f") CLAUSE16("0x40f"))

#define DEFINE_PRIO_KERNEL(name, valuOps)                                     \
__device__ __forceinline__ uint32_t body_##name(                              \
    const uint32_t repeat, const uint32_t wave)                               \
{                                                                             \
    if (wave == 0) {                                                          \
        asm volatile("s_setprio 3\n\t" ::: "memory");                         \
    } else {                                                                  \
        asm volatile("s_setprio 0\n\t" ::: "memory");                         \
    }                                                                         \
    uint32_t a = 0, b = 0, c = 0, d = 0, ctr = 0;                             \
    asm volatile(                                                             \
        ".Lloop_%=:\n\t"                                                      \
        valuOps                                                               \
        "s_add_u32 %4, %4, 1\n\t"                                             \
        "s_cmp_lt_u32 %4, %5\n\t"                                             \
        "s_cbranch_scc1 .Lloop_%=\n\t"                                        \
        : "+v"(a), "+v"(b), "+v"(c), "+v"(d), "+s"(ctr)                       \
        : "s"(repeat)                                                         \
        : "memory");                                                          \
    return a + b + c + d;                                                     \
}                                                                             \
extern "C" __global__ void name(ISSUE_SCALE_PROBE_ARGS)                       \
{                                                                             \
    PROBE_PROLOGUE();                                                         \
    const uint32_t checksum = body_##name(repeatGroups, wave);                \
    PROBE_EPILOGUE(checksum + wave);                                          \
}

DEFINE_PRIO_KERNEL(issue_scale_probe_prio_valu_kernel, VALU_ADD16() VALU_ADD16())

__device__ __forceinline__ uint32_t bodyPrioSalu(
    const uint32_t repeat, const uint32_t wave)
{
    if (wave == 0) {
        asm volatile("s_setprio 3\n\t" ::: "memory");
    } else {
        asm volatile("s_setprio 0\n\t" ::: "memory");
    }
    uint32_t a = 0, b = 0, c = 0, d = 0, ctr = 0;
    asm volatile(
        ".Lloop_%=:\n\t"
        SALU_ADD4() SALU_ADD4() SALU_ADD4() SALU_ADD4()
        SALU_ADD4() SALU_ADD4() SALU_ADD4() SALU_ADD4()
        "s_add_u32 %4, %4, 1\n\t"
        "s_cmp_lt_u32 %4, %5\n\t"
        "s_cbranch_scc1 .Lloop_%=\n\t"
        : "+s"(a), "+s"(b), "+s"(c), "+s"(d), "+s"(ctr)
        : "s"(repeat)
        : "memory");
    return a + b + c + d;
}
extern "C" __global__ void issue_scale_probe_prio_salu_kernel(
    ISSUE_SCALE_PROBE_ARGS)
{
    PROBE_PROLOGUE();
    const uint32_t checksum = bodyPrioSalu(repeatGroups, wave);
    PROBE_EPILOGUE(checksum + wave);
}

#define DEFINE_SLEEP_KERNEL(name, units)                                      \
__device__ __forceinline__ uint32_t body_##name(const uint32_t repeat)        \
{                                                                             \
    uint32_t ctr = 0;                                                         \
    asm volatile(                                                             \
        ".Lloop_%=:\n\t"                                                      \
        "s_sleep " #units "\n\t"                                              \
        "s_add_u32 %0, %0, 1\n\t"                                             \
        "s_cmp_lt_u32 %0, %1\n\t"                                             \
        "s_cbranch_scc1 .Lloop_%=\n\t"                                        \
        : "+s"(ctr)                                                           \
        : "s"(repeat)                                                         \
        : "memory");                                                          \
    return ctr;                                                               \
}                                                                             \
DEFINE_KERNEL(name, body_##name(repeatGroups))

DEFINE_SLEEP_KERNEL(issue_scale_probe_sleep_0_kernel, 0)
DEFINE_SLEEP_KERNEL(issue_scale_probe_sleep_1_kernel, 1)
DEFINE_SLEEP_KERNEL(issue_scale_probe_sleep_2_kernel, 2)
DEFINE_SLEEP_KERNEL(issue_scale_probe_sleep_4_kernel, 4)
DEFINE_SLEEP_KERNEL(issue_scale_probe_sleep_8_kernel, 8)

#define DEFINE_SLEEP_LONG_KERNEL(name, units)                                 \
__device__ __forceinline__ uint32_t body_##name(const uint32_t repeat)        \
{                                                                             \
    uint32_t a = 0, b = 0, c = 0, d = 0, ctr = 0;                             \
    asm volatile(                                                             \
        ".Lloop_%=:\n\t"                                                      \
        "s_sleep " #units "\n\t"                                              \
        VALU_ADD16()                                                          \
        "s_add_u32 %4, %4, 1\n\t"                                            \
        "s_cmp_lt_u32 %4, %5\n\t"                                            \
        "s_cbranch_scc1 .Lloop_%=\n\t"                                       \
        : "+v"(a), "+v"(b), "+v"(c), "+v"(d), "+s"(ctr)                       \
        : "s"(repeat)                                                         \
        : "memory");                                                          \
    return ctr;                                                               \
}                                                                             \
DEFINE_KERNEL(name, body_##name(repeatGroups))

DEFINE_SLEEP_LONG_KERNEL(issue_scale_probe_sleep_0_long_kernel, 0)
DEFINE_SLEEP_LONG_KERNEL(issue_scale_probe_sleep_1_long_kernel, 1)

extern "C" __global__ void issue_scale_probe_wakeup_kernel(
    ISSUE_SCALE_PROBE_ARGS)
{
    PROBE_PROLOGUE();
    uint32_t checksum = 0;
    if (wave == 0) {
        uint32_t a = 0, b = 0, c = 0, d = 0, ctr = 0;
        asm volatile(
            ".Lproducer_%=:\n\t"
            VALU_ADD16() VALU_ADD16()
            "s_add_u32 %4, %4, 1\n\t"
            "s_cmp_lt_u32 %4, %5\n\t"
            "s_cbranch_scc1 .Lproducer_%=\n\t"
            : "+v"(a), "+v"(b), "+v"(c), "+v"(d), "+s"(ctr)
            : "s"(param0)
            : "memory");
        asm volatile("s_wakeup\n\t" ::: "memory");
        checksum = a + b + c + d;
    } else {
        asm volatile("s_sleep 64\n\t" ::: "memory");
        checksum = 1;
    }
    PROBE_EPILOGUE(checksum + wave);
}

#define DEFINE_DEPCTR_KERNEL(name, bodyAsm, extraInputs)                      \
__device__ __forceinline__ uint32_t body_##name(const uint32_t repeat)        \
{                                                                             \
    uint32_t s = 0, v = 0, ctr = 0;                                           \
    uint32_t f0 = 0, f1 = 0, f2 = 0, f3 = 0;                                  \
    uint32_t f4 = 0, f5 = 0, f6 = 0, f7 = 0;                                  \
    asm volatile(                                                             \
        ".Lloop_%=:\n\t"                                                      \
        bodyAsm                                                               \
        "s_add_u32 %10, %10, 1\n\t"                                           \
        "s_cmp_lt_u32 %10, %11\n\t"                                           \
        "s_cbranch_scc1 .Lloop_%=\n\t"                                        \
        : "+&s"(s), "+v"(v),                                                  \
          "+v"(f0), "+v"(f1), "+v"(f2), "+v"(f3),                             \
          "+v"(f4), "+v"(f5), "+v"(f6), "+v"(f7),                             \
          "+s"(ctr)                                                           \
        : "s"(repeat)                                                         \
        : "memory");                                                          \
    asm volatile("" :: "s"(s), "v"(v),                                        \
        "v"(f0), "v"(f1), "v"(f2), "v"(f3),                                   \
        "v"(f4), "v"(f5), "v"(f6), "v"(f7));                                  \
    return ctr;                                                               \
}                                                                             \
DEFINE_KERNEL(name, body_##name(repeatGroups))

#define DEP_VADD0 "v_add_nc_u32_e32 %2, 1, %2\n\t"
#define DEP_VADD1 "v_add_nc_u32_e32 %3, 1, %3\n\t"
#define DEP_VADD2 "v_add_nc_u32_e32 %4, 1, %4\n\t"
#define DEP_VADD3 "v_add_nc_u32_e32 %5, 1, %5\n\t"
#define DEP_VADD4 "v_add_nc_u32_e32 %6, 1, %6\n\t"
#define DEP_VADD5 "v_add_nc_u32_e32 %7, 1, %7\n\t"
#define DEP_VADD6 "v_add_nc_u32_e32 %8, 1, %8\n\t"
#define DEP_VADD7 "v_add_nc_u32_e32 %9, 1, %9\n\t"

#define DEP_SDST_FILL0 \
    "v_readfirstlane_b32 %0, %1\n\t"                                          \
    "s_waitcnt_depctr depctr_va_sdst(0)\n\t"                                  \
    "s_add_u32 %0, %0, 1\n\t"
#define DEP_SDST_FILL1 \
    "v_readfirstlane_b32 %0, %1\n\t"                                          \
    DEP_VADD0                                                                 \
    "s_waitcnt_depctr depctr_va_sdst(0)\n\t"                                  \
    "s_add_u32 %0, %0, 1\n\t"
#define DEP_SDST_FILL2 \
    "v_readfirstlane_b32 %0, %1\n\t"                                          \
    DEP_VADD0 DEP_VADD1                                                       \
    "s_waitcnt_depctr depctr_va_sdst(0)\n\t"                                  \
    "s_add_u32 %0, %0, 1\n\t"
#define DEP_SDST_FILL4 \
    "v_readfirstlane_b32 %0, %1\n\t"                                          \
    DEP_VADD0 DEP_VADD1 DEP_VADD2 DEP_VADD3                                   \
    "s_waitcnt_depctr depctr_va_sdst(0)\n\t"                                  \
    "s_add_u32 %0, %0, 1\n\t"
#define DEP_SDST_FILL8 \
    "v_readfirstlane_b32 %0, %1\n\t"                                          \
    DEP_VADD0 DEP_VADD1 DEP_VADD2 DEP_VADD3                                   \
    DEP_VADD4 DEP_VADD5 DEP_VADD6 DEP_VADD7                                   \
    "s_waitcnt_depctr depctr_va_sdst(0)\n\t"                                  \
    "s_add_u32 %0, %0, 1\n\t"

DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_va_sdst_f0_kernel, DEP_SDST_FILL0,)
DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_va_sdst_f1_kernel, DEP_SDST_FILL1,)
DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_va_sdst_f2_kernel, DEP_SDST_FILL2,)
DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_va_sdst_f4_kernel, DEP_SDST_FILL4,)
DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_va_sdst_f8_kernel, DEP_SDST_FILL8,)

#define DEP_VCC_FILL0 \
    "v_cmp_eq_u32_e32 vcc_lo, %1, %1\n\t"                                     \
    "s_waitcnt_depctr depctr_va_vcc(0)\n\t"                                   \
    "s_cselect_b32 %0, 1, 0\n\t"
#define DEP_VCC_FILL1 \
    "v_cmp_eq_u32_e32 vcc_lo, %1, %1\n\t"                                     \
    DEP_VADD0                                                                 \
    "s_waitcnt_depctr depctr_va_vcc(0)\n\t"                                   \
    "s_cselect_b32 %0, 1, 0\n\t"
#define DEP_VCC_FILL2 \
    "v_cmp_eq_u32_e32 vcc_lo, %1, %1\n\t"                                     \
    DEP_VADD0 DEP_VADD1                                                       \
    "s_waitcnt_depctr depctr_va_vcc(0)\n\t"                                   \
    "s_cselect_b32 %0, 1, 0\n\t"
#define DEP_VCC_FILL4 \
    "v_cmp_eq_u32_e32 vcc_lo, %1, %1\n\t"                                     \
    DEP_VADD0 DEP_VADD1 DEP_VADD2 DEP_VADD3                                   \
    "s_waitcnt_depctr depctr_va_vcc(0)\n\t"                                   \
    "s_cselect_b32 %0, 1, 0\n\t"
#define DEP_VCC_FILL8 \
    "v_cmp_eq_u32_e32 vcc_lo, %1, %1\n\t"                                     \
    DEP_VADD0 DEP_VADD1 DEP_VADD2 DEP_VADD3                                   \
    DEP_VADD4 DEP_VADD5 DEP_VADD6 DEP_VADD7                                   \
    "s_waitcnt_depctr depctr_va_vcc(0)\n\t"                                   \
    "s_cselect_b32 %0, 1, 0\n\t"

DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_va_vcc_f0_kernel, DEP_VCC_FILL0,)
DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_va_vcc_f1_kernel, DEP_VCC_FILL1,)
DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_va_vcc_f2_kernel, DEP_VCC_FILL2,)
DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_va_vcc_f4_kernel, DEP_VCC_FILL4,)
DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_va_vcc_f8_kernel, DEP_VCC_FILL8,)

#define DEP_SA_FILL0 \
    "s_add_u32 %0, %0, 1\n\t"                                                 \
    "s_waitcnt_depctr depctr_sa_sdst(0)\n\t"                                  \
    "v_add_nc_u32_e32 %1, %0, %1\n\t"
#define DEP_SA_FILL1 \
    "s_add_u32 %0, %0, 1\n\t"                                                 \
    DEP_VADD0                                                                 \
    "s_waitcnt_depctr depctr_sa_sdst(0)\n\t"                                  \
    "v_add_nc_u32_e32 %1, %0, %1\n\t"
#define DEP_SA_FILL2 \
    "s_add_u32 %0, %0, 1\n\t"                                                 \
    DEP_VADD0 DEP_VADD1                                                       \
    "s_waitcnt_depctr depctr_sa_sdst(0)\n\t"                                  \
    "v_add_nc_u32_e32 %1, %0, %1\n\t"
#define DEP_SA_FILL4 \
    "s_add_u32 %0, %0, 1\n\t"                                                 \
    DEP_VADD0 DEP_VADD1 DEP_VADD2 DEP_VADD3                                   \
    "s_waitcnt_depctr depctr_sa_sdst(0)\n\t"                                  \
    "v_add_nc_u32_e32 %1, %0, %1\n\t"
#define DEP_SA_FILL8 \
    "s_add_u32 %0, %0, 1\n\t"                                                 \
    DEP_VADD0 DEP_VADD1 DEP_VADD2 DEP_VADD3                                   \
    DEP_VADD4 DEP_VADD5 DEP_VADD6 DEP_VADD7                                   \
    "s_waitcnt_depctr depctr_sa_sdst(0)\n\t"                                  \
    "v_add_nc_u32_e32 %1, %0, %1\n\t"

DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_sa_sdst_f0_kernel, DEP_SA_FILL0,)
DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_sa_sdst_f1_kernel, DEP_SA_FILL1,)
DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_sa_sdst_f2_kernel, DEP_SA_FILL2,)
DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_sa_sdst_f4_kernel, DEP_SA_FILL4,)
DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_sa_sdst_f8_kernel, DEP_SA_FILL8,)

#define DEP_SSRC_FILL0 \
    "v_add_nc_u32_e32 %1, %0, %1\n\t"                                         \
    "s_waitcnt_depctr depctr_va_ssrc(0)\n\t"                                  \
    "s_add_u32 %0, %0, 1\n\t"
#define DEP_SSRC_FILL1 \
    "v_add_nc_u32_e32 %1, %0, %1\n\t"                                         \
    DEP_VADD0                                                                 \
    "s_waitcnt_depctr depctr_va_ssrc(0)\n\t"                                  \
    "s_add_u32 %0, %0, 1\n\t"
#define DEP_SSRC_FILL2 \
    "v_add_nc_u32_e32 %1, %0, %1\n\t"                                         \
    DEP_VADD0 DEP_VADD1                                                       \
    "s_waitcnt_depctr depctr_va_ssrc(0)\n\t"                                  \
    "s_add_u32 %0, %0, 1\n\t"
#define DEP_SSRC_FILL4 \
    "v_add_nc_u32_e32 %1, %0, %1\n\t"                                         \
    DEP_VADD0 DEP_VADD1 DEP_VADD2 DEP_VADD3                                   \
    "s_waitcnt_depctr depctr_va_ssrc(0)\n\t"                                  \
    "s_add_u32 %0, %0, 1\n\t"
#define DEP_SSRC_FILL8 \
    "v_add_nc_u32_e32 %1, %0, %1\n\t"                                         \
    DEP_VADD0 DEP_VADD1 DEP_VADD2 DEP_VADD3                                   \
    DEP_VADD4 DEP_VADD5 DEP_VADD6 DEP_VADD7                                   \
    "s_waitcnt_depctr depctr_va_ssrc(0)\n\t"                                  \
    "s_add_u32 %0, %0, 1\n\t"

DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_va_ssrc_f0_kernel, DEP_SSRC_FILL0,)
DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_va_ssrc_f1_kernel, DEP_SSRC_FILL1,)
DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_va_ssrc_f2_kernel, DEP_SSRC_FILL2,)
DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_va_ssrc_f4_kernel, DEP_SSRC_FILL4,)
DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_va_ssrc_f8_kernel, DEP_SSRC_FILL8,)

#define DEP_COMBINED_FILL0 \
    "v_readfirstlane_b32 %0, %1\n\t"                                          \
    "v_cmp_eq_u32_e32 vcc_lo, %1, %1\n\t"                                     \
    "s_waitcnt_depctr depctr_va_sdst(0) depctr_va_vcc(0)\n\t"                 \
    "s_add_u32 %0, %0, 1\n\t"                                                 \
    "s_cselect_b32 %0, 1, 0\n\t"
#define DEP_COMBINED_FILL4 \
    "v_readfirstlane_b32 %0, %1\n\t"                                          \
    "v_cmp_eq_u32_e32 vcc_lo, %1, %1\n\t"                                     \
    DEP_VADD0 DEP_VADD1 DEP_VADD2 DEP_VADD3                                   \
    "s_waitcnt_depctr depctr_va_sdst(0) depctr_va_vcc(0)\n\t"                 \
    "s_add_u32 %0, %0, 1\n\t"                                                 \
    "s_cselect_b32 %0, 1, 0\n\t"

DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_combined_f0_kernel,
                     DEP_COMBINED_FILL0,)
DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_combined_f4_kernel,
                     DEP_COMBINED_FILL4,)

// Extended filler sweeps for depctr producer vs. drain separation (refinement).
#define DEP_FILL4 DEP_VADD0 DEP_VADD1 DEP_VADD2 DEP_VADD3
#define DEP_FILL8 DEP_VADD0 DEP_VADD1 DEP_VADD2 DEP_VADD3 DEP_VADD4 DEP_VADD5 DEP_VADD6 DEP_VADD7
#define DEP_FILL6 DEP_VADD0 DEP_VADD1 DEP_VADD2 DEP_VADD3 DEP_VADD4 DEP_VADD5
#define DEP_FILL12 DEP_FILL8 DEP_FILL4
#define DEP_FILL16 DEP_FILL8 DEP_FILL8
#define DEP_FILL20 DEP_FILL16 DEP_FILL4

#define DEP_BODY_SDST(fill) \
    "v_readfirstlane_b32 %0, %1\n\t" fill \
    "s_waitcnt_depctr depctr_va_sdst(0)\n\t" \
    "s_add_u32 %0, %0, 1\n\t"
#define DEP_BODY_VCC(fill) \
    "v_cmp_eq_u32_e32 vcc_lo, %1, %1\n\t" fill \
    "s_waitcnt_depctr depctr_va_vcc(0)\n\t" \
    "s_cselect_b32 %0, 1, 0\n\t"
#define DEP_BODY_SA(fill) \
    "s_add_u32 %0, %0, 1\n\t" fill \
    "s_waitcnt_depctr depctr_sa_sdst(0)\n\t" \
    "v_add_nc_u32_e32 %1, %0, %1\n\t"
#define DEP_BODY_SSRC(fill) \
    "v_add_nc_u32_e32 %1, %0, %1\n\t" fill \
    "s_waitcnt_depctr depctr_va_ssrc(0)\n\t" \
    "s_add_u32 %0, %0, 1\n\t"
#define DEP_BODY_VDST(fill) \
    "v_add_nc_u32_e32 %1, 1, %1\n\t" fill \
    "s_waitcnt_depctr depctr_va_vdst(0)\n\t" \
    "s_add_u32 %0, %0, 1\n\t"

// Explicit definitions below avoid macro token pasting ambiguity.
#define DEFINE_DEP_EXT(metric, metricUpper, fill, fillMacro) \
    DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_##metric##_f##fill##_kernel, \
        DEP_BODY_##metricUpper(fillMacro),)

#define DEFINE_DEP_EXT_SET(fill, fillMacro) \
    DEFINE_DEP_EXT(va_sdst, SDST, fill, fillMacro) \
    DEFINE_DEP_EXT(va_vcc, VCC, fill, fillMacro) \
    DEFINE_DEP_EXT(sa_sdst, SA, fill, fillMacro) \
    DEFINE_DEP_EXT(va_ssrc, SSRC, fill, fillMacro)

DEFINE_DEP_EXT_SET(6, DEP_FILL6)
DEFINE_DEP_EXT_SET(12, DEP_FILL12)
DEFINE_DEP_EXT_SET(16, DEP_FILL16)
DEFINE_DEP_EXT_SET(20, DEP_FILL20)

#define DEFINE_DEP_VDST_SET(fill, fillMacro) \
    DEFINE_DEPCTR_KERNEL(issue_scale_probe_depctr_va_vdst_f##fill##_kernel, \
        DEP_BODY_VDST(fillMacro),)
DEFINE_DEP_VDST_SET(0, )
DEFINE_DEP_VDST_SET(4, DEP_FILL4)
DEFINE_DEP_VDST_SET(8, DEP_FILL8)
DEFINE_DEP_VDST_SET(12, DEP_FILL12)
DEFINE_DEP_VDST_SET(16, DEP_FILL16)
DEFINE_DEP_VDST_SET(20, DEP_FILL20)

// SALU-filler variants: s_mov_b32 fillers avoid perturbing VALU counters.
#define DEFINE_DEPCTR_SALU_KERNEL(name, bodyAsm)                              \
__device__ __forceinline__ uint32_t body_##name(const uint32_t repeat)        \
{                                                                             \
    uint32_t s = 0, v = 0, ctr = 0;                                           \
    uint32_t f0 = 0, f1 = 0, f2 = 0, f3 = 0;                                  \
    uint32_t f4 = 0, f5 = 0, f6 = 0, f7 = 0;                                  \
    uint32_t g0 = 0, g1 = 0, g2 = 0, g3 = 0;                                  \
    uint32_t g4 = 0, g5 = 0, g6 = 0, g7 = 0;                                  \
    asm volatile(                                                             \
        ".Lloop_%=:\n\t"                                                      \
        bodyAsm                                                               \
        "s_add_u32 %10, %10, 1\n\t"                                           \
        "s_cmp_lt_u32 %10, %19\n\t"                                           \
        "s_cbranch_scc1 .Lloop_%=\n\t"                                        \
        : "+&s"(s), "+v"(v),                                                  \
          "+v"(f0), "+v"(f1), "+v"(f2), "+v"(f3),                             \
          "+v"(f4), "+v"(f5), "+v"(f6), "+v"(f7),                             \
          "+s"(ctr),                                                          \
          "+s"(g0), "+s"(g1), "+s"(g2), "+s"(g3),                             \
          "+s"(g4), "+s"(g5), "+s"(g6), "+s"(g7)                              \
        : "s"(repeat)                                                         \
        : "memory");                                                          \
    asm volatile("" :: "s"(s), "v"(v),                                        \
        "v"(f0), "v"(f1), "v"(f2), "v"(f3),                                   \
        "v"(f4), "v"(f5), "v"(f6), "v"(f7),                                   \
        "s"(g0), "s"(g1), "s"(g2), "s"(g3),                                   \
        "s"(g4), "s"(g5), "s"(g6), "s"(g7));                                  \
    return ctr;                                                               \
}                                                                             \
DEFINE_KERNEL(name, body_##name(repeatGroups))

#define DEP_SMOV0 "s_mov_b32 %11, 1\n\t"
#define DEP_SMOV1 "s_mov_b32 %12, 1\n\t"
#define DEP_SMOV2 "s_mov_b32 %13, 1\n\t"
#define DEP_SMOV3 "s_mov_b32 %14, 1\n\t"
#define DEP_SMOV4 "s_mov_b32 %15, 1\n\t"
#define DEP_SMOV5 "s_mov_b32 %16, 1\n\t"
#define DEP_SMOV6 "s_mov_b32 %17, 1\n\t"
#define DEP_SMOV7 "s_mov_b32 %18, 1\n\t"
#define DEP_SFILL0 ""
#define DEP_SFILL4 DEP_SMOV0 DEP_SMOV1 DEP_SMOV2 DEP_SMOV3
#define DEP_SFILL8 DEP_SFILL4 DEP_SMOV4 DEP_SMOV5 DEP_SMOV6 DEP_SMOV7
#define DEP_SFILL12 DEP_SFILL8 DEP_SFILL4
#define DEP_SFILL16 DEP_SFILL8 DEP_SFILL8
#define DEP_SFILL20 DEP_SFILL16 DEP_SFILL4

#define DEFINE_DEP_SALU_SET(fill, fillMacro) \
    DEFINE_DEPCTR_SALU_KERNEL(issue_scale_probe_depctr_va_sdst_s##fill##_kernel, \
        DEP_BODY_SDST(fillMacro)) \
    DEFINE_DEPCTR_SALU_KERNEL(issue_scale_probe_depctr_va_vcc_s##fill##_kernel, \
        DEP_BODY_VCC(fillMacro)) \
    DEFINE_DEPCTR_SALU_KERNEL(issue_scale_probe_depctr_sa_sdst_s##fill##_kernel, \
        DEP_BODY_SA(fillMacro)) \
    DEFINE_DEPCTR_SALU_KERNEL(issue_scale_probe_depctr_va_ssrc_s##fill##_kernel, \
        DEP_BODY_SSRC(fillMacro))

DEFINE_DEP_SALU_SET(0, DEP_SFILL0)
DEFINE_DEP_SALU_SET(4, DEP_SFILL4)
DEFINE_DEP_SALU_SET(8, DEP_SFILL8)
DEFINE_DEP_SALU_SET(12, DEP_SFILL12)
DEFINE_DEP_SALU_SET(16, DEP_SFILL16)
DEFINE_DEP_SALU_SET(20, DEP_SFILL20)


// Study 4: sequential L0I loops. Each iteration executes exactly `bytes` of
// instruction footprint (VALU body plus the three-instruction loop latch).
#define IC_VALU(N) "v_add_nc_u32_e32 %" #N ", 1, %" #N "\n\t"
#define IC_VALU16 \
    IC_VALU(0) IC_VALU(1) IC_VALU(2) IC_VALU(3)                               \
    IC_VALU(4) IC_VALU(5) IC_VALU(6) IC_VALU(7)                               \
    IC_VALU(8) IC_VALU(9) IC_VALU(10) IC_VALU(11)                             \
    IC_VALU(12) IC_VALU(13) IC_VALU(14) IC_VALU(15)
#define IC_VALU13 \
    IC_VALU(0) IC_VALU(1) IC_VALU(2) IC_VALU(3)                               \
    IC_VALU(4) IC_VALU(5) IC_VALU(6) IC_VALU(7)                               \
    IC_VALU(8) IC_VALU(9) IC_VALU(10) IC_VALU(11)                             \
    IC_VALU(12)

#define DEFINE_ICACHE_VARIANT(name, k, pf)                                    \
__device__ __forceinline__ uint32_t body_##name(const uint32_t repeat)        \
{                                                                             \
    uint32_t v0 = 0, v1 = 0, v2 = 0, v3 = 0;                                  \
    uint32_t v4 = 0, v5 = 0, v6 = 0, v7 = 0;                                  \
    uint32_t v8 = 0, v9 = 0, v10 = 0, v11 = 0;                                \
    uint32_t v12 = 0, v13 = 0, v14 = 0, v15 = 0;                              \
    uint32_t ctr = 0;                                                         \
    asm volatile(                                                             \
        pf                                                                    \
        ".Lloop_%=:\n\t"                                                      \
        ".rept " #k "\n\t"                                                    \
        IC_VALU16                                                             \
        ".endr\n\t"                                                           \
        IC_VALU13                                                             \
        "s_add_u32 %16, %16, 1\n\t"                                           \
        "s_cmp_lt_u32 %16, %17\n\t"                                           \
        "s_cbranch_scc1 .Lloop_%=\n\t"                                        \
        : "+v"(v0), "+v"(v1), "+v"(v2), "+v"(v3),                             \
          "+v"(v4), "+v"(v5), "+v"(v6), "+v"(v7),                             \
          "+v"(v8), "+v"(v9), "+v"(v10), "+v"(v11),                           \
          "+v"(v12), "+v"(v13), "+v"(v14), "+v"(v15),                         \
          "+s"(ctr)                                                           \
        : "s"(repeat)                                                         \
        : "memory");                                                          \
    return v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7 +                            \
        v8 + v9 + v10 + v11 + v12 + v13 + v14 + v15;                          \
}                                                                             \
DEFINE_KERNEL(name, body_##name(repeatGroups))

#define DEFINE_ICACHE_FOOTPRINT(k, bytes)                                     \
    DEFINE_ICACHE_VARIANT(issue_scale_probe_icache_fp##bytes##_pf0_kernel,    \
                          k, "")                                              \
    DEFINE_ICACHE_VARIANT(issue_scale_probe_icache_fp##bytes##_pf1_kernel,    \
                          k, "s_set_inst_prefetch_distance 1\n\t")            \
    DEFINE_ICACHE_VARIANT(issue_scale_probe_icache_fp##bytes##_pf2_kernel,    \
                          k, "s_set_inst_prefetch_distance 2\n\t")            \
    DEFINE_ICACHE_VARIANT(issue_scale_probe_icache_fp##bytes##_pf3_kernel,    \
                          k, "s_set_inst_prefetch_distance 3\n\t")

DEFINE_ICACHE_FOOTPRINT(1, 128)
DEFINE_ICACHE_FOOTPRINT(2, 192)
DEFINE_ICACHE_FOOTPRINT(3, 256)
DEFINE_ICACHE_FOOTPRINT(4, 320)
DEFINE_ICACHE_FOOTPRINT(5, 384)
DEFINE_ICACHE_FOOTPRINT(7, 512)
DEFINE_ICACHE_FOOTPRINT(15, 1024)
DEFINE_ICACHE_FOOTPRINT(31, 2048)
DEFINE_ICACHE_FOOTPRINT(63, 4096)
DEFINE_ICACHE_FOOTPRINT(39, 2560)
DEFINE_ICACHE_FOOTPRINT(47, 3072)
DEFINE_ICACHE_FOOTPRINT(55, 3584)
DEFINE_ICACHE_FOOTPRINT(127, 8192)
DEFINE_ICACHE_FOOTPRINT(1023, 65536)

// Host-only dispatch and measurement harness.

using LaunchFn = void (*)();

__host__ void launchKernelByName(
    const std::string& name,
    uint32_t gridX,
    uint64_t* cycles,
    uint32_t* checksums,
    uint32_t* sinks,
    const uint32_t* input,
    uint32_t repeat,
    uint32_t mask,
    uint32_t role,
    uint32_t param0)
{
#define LAUNCH_ONE(kernel)                                                     \
    if (name == #kernel) {                                                     \
        hipLaunchKernelGGL(kernel, dim3(gridX, 1, 1), dim3(kWGX, 1, 1), 0,     \
                           nullptr, cycles, checksums, sinks, input,           \
                           nullptr, nullptr, repeat, mask, role, param0, 0u,   \
                           0u, 0u);                                            \
        return;                                                                \
    }

    LAUNCH_ONE(issue_scale_probe_salu_indep_kernel)
    LAUNCH_ONE(issue_scale_probe_salu_dep_kernel)
    LAUNCH_ONE(issue_scale_probe_cmp_branch_f0_kernel)
    LAUNCH_ONE(issue_scale_probe_cmp_branch_f1_kernel)
    LAUNCH_ONE(issue_scale_probe_cmp_branch_f2_kernel)
    LAUNCH_ONE(issue_scale_probe_cmp_branch_f4_kernel)
    LAUNCH_ONE(issue_scale_probe_cmp_branch_f8_kernel)
    LAUNCH_ONE(issue_scale_probe_branch_nottaken_kernel)
    LAUNCH_ONE(issue_scale_probe_getreg_b2b_kernel)
    LAUNCH_ONE(issue_scale_probe_getreg_f0_kernel)
    LAUNCH_ONE(issue_scale_probe_getreg_f4_kernel)
    LAUNCH_ONE(issue_scale_probe_getreg_f8_kernel)
    LAUNCH_ONE(issue_scale_probe_getreg_f16_kernel)
    LAUNCH_ONE(issue_scale_probe_valu_only_kernel)
    LAUNCH_ONE(issue_scale_probe_valu_delay8_kernel)
    LAUNCH_ONE(issue_scale_probe_valu_a1_kernel)
    LAUNCH_ONE(issue_scale_probe_valu_a2_kernel)
    LAUNCH_ONE(issue_scale_probe_valu_a3_kernel)
    LAUNCH_ONE(issue_scale_probe_valu_a4_kernel)
    LAUNCH_ONE(issue_scale_probe_valu_a5_kernel)
    LAUNCH_ONE(issue_scale_probe_valu_a1_delay_kernel)
    LAUNCH_ONE(issue_scale_probe_valu_a2_delay_kernel)
    LAUNCH_ONE(issue_scale_probe_valu_a3_delay_kernel)
    LAUNCH_ONE(issue_scale_probe_smem_latency_kernel)
    LAUNCH_ONE(issue_scale_probe_smem_burst4_kernel)
    LAUNCH_ONE(issue_scale_probe_clause_off_kernel)
    LAUNCH_ONE(issue_scale_probe_clause_l4_kernel)
    LAUNCH_ONE(issue_scale_probe_clause_l8_kernel)
    LAUNCH_ONE(issue_scale_probe_clause_l16_kernel)
    LAUNCH_ONE(issue_scale_probe_clause_l32_kernel)
    LAUNCH_ONE(issue_scale_probe_clause_l16_b4_kernel)
    LAUNCH_ONE(issue_scale_probe_prio_valu_kernel)
    LAUNCH_ONE(issue_scale_probe_prio_salu_kernel)
    LAUNCH_ONE(issue_scale_probe_sleep_0_kernel)
    LAUNCH_ONE(issue_scale_probe_sleep_1_kernel)
    LAUNCH_ONE(issue_scale_probe_sleep_0_long_kernel)
    LAUNCH_ONE(issue_scale_probe_sleep_1_long_kernel)
    LAUNCH_ONE(issue_scale_probe_sleep_2_kernel)
    LAUNCH_ONE(issue_scale_probe_sleep_4_kernel)
    LAUNCH_ONE(issue_scale_probe_sleep_8_kernel)
    LAUNCH_ONE(issue_scale_probe_wakeup_kernel)
#define LAUNCH_ICACHE(bytes)                                                  \
    LAUNCH_ONE(issue_scale_probe_icache_fp##bytes##_pf0_kernel)               \
    LAUNCH_ONE(issue_scale_probe_icache_fp##bytes##_pf1_kernel)               \
    LAUNCH_ONE(issue_scale_probe_icache_fp##bytes##_pf2_kernel)               \
    LAUNCH_ONE(issue_scale_probe_icache_fp##bytes##_pf3_kernel)
    LAUNCH_ICACHE(128)
    LAUNCH_ICACHE(192)
    LAUNCH_ICACHE(256)
    LAUNCH_ICACHE(320)
    LAUNCH_ICACHE(384)
    LAUNCH_ICACHE(512)
    LAUNCH_ICACHE(1024)
    LAUNCH_ICACHE(2048)
    LAUNCH_ICACHE(4096)
    LAUNCH_ICACHE(2560)
    LAUNCH_ICACHE(3072)
    LAUNCH_ICACHE(3584)
    LAUNCH_ICACHE(8192)
    LAUNCH_ICACHE(65536)
#undef LAUNCH_ICACHE
#define LAUNCH_DEP(metric, fill)                                               \
    LAUNCH_ONE(issue_scale_probe_depctr_##metric##_f##fill##_kernel)
    LAUNCH_DEP(va_sdst, 0)
    LAUNCH_DEP(va_sdst, 1)
    LAUNCH_DEP(va_sdst, 2)
    LAUNCH_DEP(va_sdst, 4)
    LAUNCH_DEP(va_sdst, 8)
    LAUNCH_DEP(va_vcc, 0)
    LAUNCH_DEP(va_vcc, 1)
    LAUNCH_DEP(va_vcc, 2)
    LAUNCH_DEP(va_vcc, 4)
    LAUNCH_DEP(va_vcc, 8)
    LAUNCH_DEP(sa_sdst, 0)
    LAUNCH_DEP(sa_sdst, 1)
    LAUNCH_DEP(sa_sdst, 2)
    LAUNCH_DEP(sa_sdst, 4)
    LAUNCH_DEP(sa_sdst, 8)
    LAUNCH_DEP(va_ssrc, 0)
    LAUNCH_DEP(va_ssrc, 1)
    LAUNCH_DEP(va_ssrc, 2)
    LAUNCH_DEP(va_ssrc, 4)
    LAUNCH_DEP(va_ssrc, 8)
    LAUNCH_DEP(va_sdst, 6)
    LAUNCH_DEP(va_sdst, 12)
    LAUNCH_DEP(va_sdst, 16)
    LAUNCH_DEP(va_sdst, 20)
    LAUNCH_DEP(va_vcc, 6)
    LAUNCH_DEP(va_vcc, 12)
    LAUNCH_DEP(va_vcc, 16)
    LAUNCH_DEP(va_vcc, 20)
    LAUNCH_DEP(sa_sdst, 6)
    LAUNCH_DEP(sa_sdst, 12)
    LAUNCH_DEP(sa_sdst, 16)
    LAUNCH_DEP(sa_sdst, 20)
    LAUNCH_DEP(va_ssrc, 6)
    LAUNCH_DEP(va_ssrc, 12)
    LAUNCH_DEP(va_ssrc, 16)
    LAUNCH_DEP(va_ssrc, 20)
    LAUNCH_DEP(va_vdst, 0)
    LAUNCH_DEP(va_vdst, 4)
    LAUNCH_DEP(va_vdst, 8)
    LAUNCH_DEP(va_vdst, 12)
    LAUNCH_DEP(va_vdst, 16)
    LAUNCH_DEP(va_vdst, 20)
#define LAUNCH_DEP_SALU(metric, fill)                                          \
    LAUNCH_ONE(issue_scale_probe_depctr_##metric##_s##fill##_kernel)
    LAUNCH_DEP_SALU(va_sdst, 0)
    LAUNCH_DEP_SALU(va_sdst, 4)
    LAUNCH_DEP_SALU(va_sdst, 8)
    LAUNCH_DEP_SALU(va_sdst, 12)
    LAUNCH_DEP_SALU(va_sdst, 16)
    LAUNCH_DEP_SALU(va_sdst, 20)
    LAUNCH_DEP_SALU(va_vcc, 0)
    LAUNCH_DEP_SALU(va_vcc, 4)
    LAUNCH_DEP_SALU(va_vcc, 8)
    LAUNCH_DEP_SALU(va_vcc, 12)
    LAUNCH_DEP_SALU(va_vcc, 16)
    LAUNCH_DEP_SALU(va_vcc, 20)
    LAUNCH_DEP_SALU(sa_sdst, 0)
    LAUNCH_DEP_SALU(sa_sdst, 4)
    LAUNCH_DEP_SALU(sa_sdst, 8)
    LAUNCH_DEP_SALU(sa_sdst, 12)
    LAUNCH_DEP_SALU(sa_sdst, 16)
    LAUNCH_DEP_SALU(sa_sdst, 20)
    LAUNCH_DEP_SALU(va_ssrc, 0)
    LAUNCH_DEP_SALU(va_ssrc, 4)
    LAUNCH_DEP_SALU(va_ssrc, 8)
    LAUNCH_DEP_SALU(va_ssrc, 12)
    LAUNCH_DEP_SALU(va_ssrc, 16)
    LAUNCH_DEP_SALU(va_ssrc, 20)
    LAUNCH_DEP(combined, 0)
    LAUNCH_DEP(combined, 4)
#undef LAUNCH_DEP
#undef LAUNCH_DEP_SALU
#undef LAUNCH_ONE

    fail("unknown kernel: " + name);
}

uint32_t parseUint(char** argv, int& i, int argc)
{
    if (i + 1 >= argc) {
        fail("missing integer argument");
    }
    return static_cast<uint32_t>(std::strtoul(argv[++i], nullptr, 0));
}

}  // namespace


uint32_t expectedChecksum(const std::string& kernel, uint32_t repeat,
                         uint32_t wave, uint32_t param0)
{
    auto has = [&](const char* needle) {
        return kernel.find(needle) != std::string::npos;
    };
    if (has("salu_indep") || has("salu_dep")) {
        return 32u * repeat + wave;
    }
    if (has("cmp_branch") || has("branch_nottaken")) {
        return repeat + wave;
    }
    if (has("getreg")) {
        return repeat + wave;
    }
    if (has("valu_a")) {
        return 32u * repeat + wave;
    }
    if (has("valu_only") || has("valu_delay8")) {
        return 16u * repeat + wave;
    }
    if (has("smem")) {
        const uint32_t lastOffset = ((repeat - 1u) * 256u) % 8192u;
        const uint32_t idx = (lastOffset + 240u) / 4u;
        return 4u * idx + 6u + wave;
    }
    if (has("clause")) {
        return 32u * repeat + wave;
    }
    if (has("prio_valu") || has("prio_salu")) {
        return 32u * repeat + wave;
    }
    if (has("sleep")) {
        return repeat + wave;
    }
    if (has("wakeup")) {
        return (wave == 0 ? 32u * param0 : 1u) + wave;
    }
    if (has("depctr")) {
        return repeat + wave;
    }
    if (has("icache")) {
        const size_t fp = kernel.find("_fp");
        const size_t pf = kernel.find("_pf", fp);
        const uint32_t bytes = static_cast<uint32_t>(
            std::strtoul(kernel.substr(fp + 3, pf - fp - 3).c_str(), nullptr, 10));
        return (bytes / 4u - 3u) * repeat + wave;
    }
    fail("no expected checksum rule for " + kernel);
}

int main(int argc, char** argv)
{
    std::string kernel = "issue_scale_probe_salu_indep_kernel";
    uint32_t repeat = 256;
    uint32_t gridX = 1;
    uint32_t mask = 0x01;
    uint32_t role = 0;
    uint32_t param0 = 1;
    uint32_t warmup = 5;
    uint32_t iters = 5;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--kernel") == 0) {
            if (i + 1 >= argc) {
                fail("--kernel requires a value");
            }
            kernel = argv[++i];
        } else if (std::strcmp(argv[i], "--repeat") == 0) {
            repeat = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--grid-x") == 0) {
            gridX = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--mask") == 0) {
            mask = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--role") == 0) {
            role = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--param0") == 0) {
            param0 = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--warmup") == 0) {
            warmup = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--iters") == 0) {
            iters = parseUint(argv, i, argc);
        } else {
            fail(std::string("unknown argument: ") + argv[i]);
        }
    }

    std::vector<uint32_t> hostInput(2048);
    for (size_t i = 0; i < hostInput.size(); ++i) {
        hostInput[i] = static_cast<uint32_t>(i);
    }
    std::vector<uint64_t> hostCycles(kWavesPerWG, 0);
    std::vector<uint32_t> hostChecksums(kWavesPerWG, 0);
    std::vector<uint32_t> hostSinks(kWavesPerWG, 0);
    std::vector<long double> sumCycles(kWavesPerWG, 0.0L);
    std::vector<uint32_t> lastChecksums(kWavesPerWG, 0);

    uint32_t* deviceInput = nullptr;
    uint64_t* deviceCycles = nullptr;
    uint32_t* deviceChecksums = nullptr;
    uint32_t* deviceSinks = nullptr;
    checkHip(hipMalloc(&deviceInput, hostInput.size() * sizeof(uint32_t)), "input");
    checkHip(hipMalloc(&deviceCycles, kWavesPerWG * sizeof(uint64_t)), "cycles");
    checkHip(hipMalloc(&deviceChecksums, kWavesPerWG * sizeof(uint32_t)), "checksums");
    checkHip(hipMalloc(&deviceSinks, kWavesPerWG * sizeof(uint32_t)), "sinks");
    if (kernel.find("smem") != std::string::npos) {
        // Only scalar-memory kernels read the input buffer. Skipping the copy
        // for register/front-end kernels avoids an internal copy-buffer
        // dispatch before the target kernel, which would otherwise consume the
        // first-dispatch ATT capture.
        checkHip(hipMemcpy(deviceInput, hostInput.data(),
                           hostInput.size() * sizeof(uint32_t), hipMemcpyHostToDevice),
                 "copy input");
    }

    for (uint32_t i = 0; i < warmup + iters; ++i) {
        launchKernelByName(kernel, gridX, deviceCycles, deviceChecksums,
                           deviceSinks, deviceInput, repeat, mask, role, param0);
        checkHip(hipGetLastError(), "kernel launch");
        checkHip(hipDeviceSynchronize(), "synchronize");
        if (i >= warmup) {
            checkHip(hipMemcpy(hostCycles.data(), deviceCycles,
                               kWavesPerWG * sizeof(uint64_t), hipMemcpyDeviceToHost),
                     "copy cycles");
            checkHip(hipMemcpy(hostChecksums.data(), deviceChecksums,
                               kWavesPerWG * sizeof(uint32_t), hipMemcpyDeviceToHost),
                     "copy checksums");
            for (uint32_t w = 0; w < kWavesPerWG; ++w) {
                sumCycles[w] += static_cast<long double>(hostCycles[w]);
                lastChecksums[w] = hostChecksums[w];
                if ((mask & (1u << w)) == 0) {
                    if (lastChecksums[w] != 0) {
                        fail("inactive wave checksum mismatch");
                    }
                    continue;
                }
                const uint32_t want = expectedChecksum(kernel, repeat, w, param0);
                if (lastChecksums[w] != want) {
                    fail("checksum mismatch for wave " + std::to_string(w));
                }
            }
        }
    }

    std::cout << "issue_scale_probe: kernel=" << kernel
              << " grid_x=" << gridX << " repeat=" << repeat << " mask=" << mask
              << " role=" << role << " param0=" << param0 << "\n";
    for (uint32_t w = 0; w < kWavesPerWG; ++w) {
        if ((mask & (1u << w)) == 0) {
            continue;
        }
        const long double avg = sumCycles[w] / iters;
        std::cout << "  wave" << w << ": avg_cycles=" << static_cast<double>(avg)
                  << " checksum=" << lastChecksums[w] << "\n";
    }

    (void)hipFree(deviceInput);
    (void)hipFree(deviceCycles);
    (void)hipFree(deviceChecksums);
    (void)hipFree(deviceSinks);
    return 0;
}
