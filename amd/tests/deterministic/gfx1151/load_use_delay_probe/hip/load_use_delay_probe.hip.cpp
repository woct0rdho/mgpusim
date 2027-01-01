#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kWaveSize = 32;
constexpr uint32_t kWGX = 256;
constexpr uint32_t kWavesPerWG = kWGX / kWaveSize;
constexpr uint32_t kLoadElementsPerVector = 4;
constexpr uint32_t kDefaultLoadMask = 0x01u;
constexpr uint32_t kDefaultValuMask = 0x00u;
constexpr uint32_t kDefaultPostUseFillerOps = 64u;
constexpr uint32_t kShaderCycleCounterBits = 20u;
constexpr uint64_t kShaderCycleCounterMask =
    (1ull << kShaderCycleCounterBits) - 1ull;

using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));

enum class ConsumerMode : uint32_t {
    kDependent = 0,
    kIndependent = 1,
};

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

uint32_t parseUintArg(char** argv, int& index, const int argc, const char* flag)
{
    if (index + 1 >= argc) {
        fail(std::string(flag) + " requires a value");
    }

    ++index;
    return static_cast<uint32_t>(std::strtoul(argv[index], nullptr, 10));
}

uint32_t parseMaskArg(char** argv, int& index, const int argc, const char* flag)
{
    if (index + 1 >= argc) {
        fail(std::string(flag) + " requires a value");
    }

    ++index;
    return static_cast<uint32_t>(std::strtoul(argv[index], nullptr, 0));
}

ConsumerMode parseConsumerMode(const char* raw)
{
    if (std::strcmp(raw, "dependent") == 0) {
        return ConsumerMode::kDependent;
    }
    if (std::strcmp(raw, "independent") == 0) {
        return ConsumerMode::kIndependent;
    }

    fail(std::string("unknown consumer mode: ") + raw);
}

const char* consumerModeName(const ConsumerMode mode)
{
    switch (mode) {
    case ConsumerMode::kDependent:
        return "dependent";
    case ConsumerMode::kIndependent:
        return "independent";
    default:
        return "unknown";
    }
}

__host__ __device__ bool waveSelected(const uint32_t waveInWG, const uint32_t mask)
{
    return (mask & (1u << waveInWG)) != 0;
}

__host__ __device__ uint32_t selectedWaveCount(const uint32_t mask)
{
    return static_cast<uint32_t>(__builtin_popcount(mask));
}

uint32_t encodeLoadWaveRanks(const uint32_t mask)
{
    uint32_t encoded = 0;
    uint32_t nextRank = 0;
    for (uint32_t wave = 0; wave < kWavesPerWG; ++wave) {
        if (!waveSelected(wave, mask)) {
            continue;
        }

        encoded |= (nextRank & 0xfu) << (wave * 4u);
        ++nextRank;
    }

    return encoded;
}

size_t inputElementCount(
    const uint32_t repeatGroups,
    const uint32_t loadsPerGroup,
    const uint32_t loadMask)
{
    const size_t vectors = static_cast<size_t>(selectedWaveCount(loadMask)) *
        repeatGroups * loadsPerGroup * kWaveSize;
    return std::max<size_t>(vectors * kLoadElementsPerVector, kLoadElementsPerVector);
}

uint32_t expectedLoadWaveChecksum(
    const uint32_t repeatGroups,
    const uint32_t loadsPerGroup)
{
    return repeatGroups * loadsPerGroup * 5u;
}

uint32_t expectedWaveSink(
    const uint32_t wave,
    const uint32_t repeatGroups,
    const uint32_t loadsPerGroup,
    const uint32_t preUseFillerOps,
    const uint32_t postUseFillerOps,
    const uint32_t loadMask,
    const uint32_t valuMask)
{
    uint32_t sink = (wave + 1u) * 0x9e3779b9u;
    if (waveSelected(wave, loadMask)) {
        return sink + repeatGroups * loadsPerGroup * (preUseFillerOps + postUseFillerOps);
    }
    if (!waveSelected(wave, valuMask)) {
        return sink;
    }

    const uint32_t peerOps = preUseFillerOps + postUseFillerOps + 8u;
    for (uint32_t group = 0; group < repeatGroups; ++group) {
        for (uint32_t loadIdx = 0; loadIdx < loadsPerGroup; ++loadIdx) {
            const uint32_t salt =
                (group + 1u) * 0x85ebca6bu ^ (loadIdx + 1u) * 0xc2b2ae35u;
            for (uint32_t i = 0; i < peerOps; ++i) {
                sink ^= salt + i + 0x9e3779b9u;
                sink = sink * 1664525u + 1013904223u;
            }
        }
    }

    return sink;
}

bool isSupportedPreUseFillerOps(const uint32_t opCount)
{
    switch (opCount) {
    case 0:
    case 4:
    case 8:
    case 12:
    case 16:
    case 24:
    case 32:
    case 48:
    case 64:
        return true;
    default:
        return false;
    }
}

bool isSupportedPostUseFillerOps(const uint32_t opCount)
{
    return opCount == 0 || opCount == 64;
}

__device__ __forceinline__ uint32_t runFillerOps(
    uint32_t state,
    const uint32_t salt,
    const uint32_t opCount)
{
    #pragma unroll 1
    for (uint32_t i = 0; i < opCount; ++i) {
        state ^= salt + i + 0x9e3779b9u;
        state = state * 1664525u + 1013904223u;
    }

    return state;
}

#define AMDGPU_FILL_OP_1 "v_add_nc_u32_e32 %1, 1, %1\n\t"
#define AMDGPU_FILL_OP_2 AMDGPU_FILL_OP_1 AMDGPU_FILL_OP_1
#define AMDGPU_FILL_OP_4 AMDGPU_FILL_OP_2 AMDGPU_FILL_OP_2
#define AMDGPU_FILL_OP_8 AMDGPU_FILL_OP_4 AMDGPU_FILL_OP_4
#define AMDGPU_FILL_OP_12 AMDGPU_FILL_OP_8 AMDGPU_FILL_OP_4
#define AMDGPU_FILL_OP_16 AMDGPU_FILL_OP_8 AMDGPU_FILL_OP_8
#define AMDGPU_FILL_OP_24 AMDGPU_FILL_OP_16 AMDGPU_FILL_OP_8
#define AMDGPU_FILL_OP_32 AMDGPU_FILL_OP_16 AMDGPU_FILL_OP_16
#define AMDGPU_FILL_OP_48 AMDGPU_FILL_OP_32 AMDGPU_FILL_OP_16
#define AMDGPU_FILL_OP_64 AMDGPU_FILL_OP_32 AMDGPU_FILL_OP_32

#define AMDGPU_DEPENDENT_LOAD_USE_ASM(preFill, postFill) \
    preFill \
    "v_add_nc_u32_e32 %0, v20, %0\n\t" postFill \
    "v_add_nc_u32_e32 %0, v20, %0\n\t" \
    "v_add_nc_u32_e32 %0, v21, %0\n\t" \
    "v_add_nc_u32_e32 %0, v22, %0\n\t" \
    "v_add_nc_u32_e32 %0, v23, %0\n\t"

#define AMDGPU_INDEPENDENT_LOAD_USE_ASM(preFill, postFill) \
    preFill \
    "v_add_nc_u32_e32 %0, 1, %0\n\t" postFill \
    "v_add_nc_u32_e32 %0, v20, %0\n\t" \
    "v_add_nc_u32_e32 %0, v21, %0\n\t" \
    "v_add_nc_u32_e32 %0, v22, %0\n\t" \
    "v_add_nc_u32_e32 %0, v23, %0\n\t"

template <bool dependentFirstUse, uint32_t preUseFillerOps, uint32_t postUseFillerOps>
__device__ __forceinline__ void runAsmLoadUseSequence(
    uint32_t& checksum,
    uint32_t& scratch,
    uint32_t& vmcntWaitCycles,
    uint32_t& vdstWaitCycles,
    const uint64_t addr)
{
    if constexpr (dependentFirstUse) {
        if constexpr (preUseFillerOps == 0 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 0 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 4 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_FILL_OP_4
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 4 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_FILL_OP_4
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 8 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_FILL_OP_8
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 8 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_FILL_OP_8
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 12 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_FILL_OP_12
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 12 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_FILL_OP_12
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 16 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_FILL_OP_16
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 16 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_FILL_OP_16
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 24 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_FILL_OP_24
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 24 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_FILL_OP_24
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 32 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_FILL_OP_32
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 32 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_FILL_OP_32
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 48 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_FILL_OP_48
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 48 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_FILL_OP_48
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 64 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_FILL_OP_64
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 64 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_FILL_OP_64
                AMDGPU_DEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        }
    } else {
        if constexpr (preUseFillerOps == 0 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 0 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 4 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                AMDGPU_FILL_OP_4
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 4 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                AMDGPU_FILL_OP_4
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 8 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                AMDGPU_FILL_OP_8
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 8 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                AMDGPU_FILL_OP_8
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 12 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                AMDGPU_FILL_OP_12
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 12 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                AMDGPU_FILL_OP_12
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 16 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                AMDGPU_FILL_OP_16
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 16 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                AMDGPU_FILL_OP_16
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 24 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                AMDGPU_FILL_OP_24
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 24 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                AMDGPU_FILL_OP_24
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 32 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                AMDGPU_FILL_OP_32
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 32 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                AMDGPU_FILL_OP_32
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 48 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                AMDGPU_FILL_OP_48
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 48 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                AMDGPU_FILL_OP_48
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 64 && postUseFillerOps == 0) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                AMDGPU_FILL_OP_64
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", "")
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        } else if constexpr (preUseFillerOps == 64 && postUseFillerOps == 64) {
            asm volatile(
                "global_load_b128 v[20:23], v[24:25], off\n\t"
                AMDGPU_FILL_OP_64
                "s_getreg_b32 %2, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %2, s30, %2\n\t"
                "s_and_b32 %2, 0xfffff, %2\n\t"
                "s_getreg_b32 %3, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_waitcnt_depctr depctr_va_vdst(0)\n\t"
                "s_getreg_b32 s30, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"
                "s_sub_u32 %3, s30, %3\n\t"
                "s_and_b32 %3, 0xfffff, %3\n\t"
                AMDGPU_INDEPENDENT_LOAD_USE_ASM("", AMDGPU_FILL_OP_64)
                         : "+v"(checksum), "+v"(scratch), "=&s"(vmcntWaitCycles), "=&s"(vdstWaitCycles)
                         : "{v[24:25]}"(addr)
                         : "v20", "v21", "v22", "v23", "s30", "memory");
        }
    }
}

#undef AMDGPU_INDEPENDENT_LOAD_USE_ASM
#undef AMDGPU_DEPENDENT_LOAD_USE_ASM
#undef AMDGPU_FILL_OP_64
#undef AMDGPU_FILL_OP_48
#undef AMDGPU_FILL_OP_32
#undef AMDGPU_FILL_OP_24
#undef AMDGPU_FILL_OP_16
#undef AMDGPU_FILL_OP_12
#undef AMDGPU_FILL_OP_8
#undef AMDGPU_FILL_OP_4
#undef AMDGPU_FILL_OP_2
#undef AMDGPU_FILL_OP_1

template <bool dependentFirstUse, uint32_t preUseFillerOps,
          uint32_t postUseFillerOps, uint32_t Ring = 0>
__device__ __forceinline__ void runLoadUseDelayProbe(
    uint64_t* waveCycles,
    uint32_t* waveVMCntWaitCycles,
    uint32_t* waveVDSTWaitCycles,
    uint32_t* waveChecksums,
    uint32_t* waveSinks,
    const uint32_t* loadIn,
    const uint32_t repeatGroups,
    const uint32_t loadsPerGroup,
    const uint32_t loadMask,
    const uint32_t valuMask,
    const uint32_t loadRanks)
{
    const uint32_t lane = threadIdx.x & (kWaveSize - 1);
    const uint32_t waveInWG = threadIdx.x / kWaveSize;
    const auto* loadVecs = reinterpret_cast<const u32x4_t*>(loadIn);

    uint64_t elapsed = 0;
    uint32_t vmcntWait = 0;
    uint32_t vdstWait = 0;
    uint32_t checksum = 0;
    uint32_t sink = (waveInWG + 1u) * 0x9e3779b9u + lane;

    if (waveSelected(waveInWG, loadMask)) {
        const uint32_t rank = (loadRanks >> (waveInWG * 4u)) & 0xfu;

        #pragma unroll 1
        for (uint32_t group = 0; group < repeatGroups; ++group) {
            // Time the load/use body. The 20-bit shader counter wraps on long
            // runs, so accumulate modular per-group deltas.
            asm volatile("" ::: "memory");
            const uint64_t start = clock64();

            const size_t streamBase =
                (static_cast<size_t>(rank) * repeatGroups + group) * loadsPerGroup * kWaveSize;
            const size_t ringBase = static_cast<size_t>(rank) * Ring * kWaveSize;

            #pragma unroll 1
            for (uint32_t loadIdx = 0; loadIdx < loadsPerGroup; ++loadIdx) {
                const size_t vecIndex = Ring != 0
                    ? ringBase + ((group * loadsPerGroup + loadIdx) % Ring) *
                        kWaveSize + lane
                    : streamBase + loadIdx * kWaveSize + lane;
                const uint64_t addr = reinterpret_cast<uint64_t>(&loadVecs[vecIndex]);
                uint32_t vmcntWaitDelta = 0;
                uint32_t vdstWaitDelta = 0;
                runAsmLoadUseSequence<dependentFirstUse, preUseFillerOps,
                    postUseFillerOps>(
                    checksum,
                    sink,
                    vmcntWaitDelta,
                    vdstWaitDelta,
                    addr);
                vmcntWait += vmcntWaitDelta;
                vdstWait += vdstWaitDelta;
            }

            asm volatile("" : "+v"(checksum) :: "memory");
            const uint64_t end = clock64();
            elapsed += (end - start) & kShaderCycleCounterMask;
        }
    } else if (waveSelected(waveInWG, valuMask)) {
        const uint32_t peerOps = preUseFillerOps + postUseFillerOps + 8u;

        #pragma unroll 1
        for (uint32_t group = 0; group < repeatGroups; ++group) {
            #pragma unroll 1
            for (uint32_t loadIdx = 0; loadIdx < loadsPerGroup; ++loadIdx) {
                sink = runFillerOps(
                    sink,
                    (group + 1u) * 0x85ebca6bu ^ (loadIdx + 1u) * 0xc2b2ae35u,
                    peerOps);
            }
        }
    }

    if (lane == 0) {
        waveCycles[waveInWG] = elapsed;
        waveVMCntWaitCycles[waveInWG] = vmcntWait;
        waveVDSTWaitCycles[waveInWG] = vdstWait;
        waveChecksums[waveInWG] = checksum;
        waveSinks[waveInWG] = sink;
    }
}

#define DEFINE_LOAD_USE_KERNEL_VARIANT(dependent, modeName, pre, post, suffix, ring) \
    extern "C" __global__ void                                                 \
        load_use_delay_probe_##modeName##_p##pre##_q##post##suffix##_kernel(   \
            uint64_t* waveCycles,                                              \
            uint32_t* waveVMCntWaitCycles,                                     \
            uint32_t* waveVDSTWaitCycles,                                      \
            uint32_t* waveChecksums,                                           \
            uint32_t* waveSinks,                                               \
            const uint32_t* loadIn,                                            \
            uint32_t repeatGroups,                                             \
            uint32_t loadsPerGroup,                                            \
            uint32_t preUseFillerOps,                                          \
            uint32_t postUseFillerOps,                                         \
            uint32_t loadMask,                                                 \
            uint32_t valuMask,                                                 \
            uint32_t loadRanks)                                                \
    {                                                                          \
        (void)preUseFillerOps;                                                 \
        (void)postUseFillerOps;                                                \
        runLoadUseDelayProbe<dependent, pre, post, ring>(                      \
            waveCycles, waveVMCntWaitCycles, waveVDSTWaitCycles,               \
            waveChecksums, waveSinks, loadIn, repeatGroups, loadsPerGroup,     \
            loadMask, valuMask, loadRanks);                                    \
    }

#define DEFINE_LOAD_USE_KERNEL(dependent, modeName, pre, post)                 \
    DEFINE_LOAD_USE_KERNEL_VARIANT(dependent, modeName, pre, post, , 0)

#define DEFINE_LOAD_USE_KERNEL_RING16(dependent, modeName, pre, post)          \
    DEFINE_LOAD_USE_KERNEL_VARIANT(dependent, modeName, pre, post, _ring16, 16)

#define DEFINE_LOAD_USE_KERNEL_RING64(dependent, modeName, pre, post)          \
    DEFINE_LOAD_USE_KERNEL_VARIANT(dependent, modeName, pre, post, _ring64, 64)

#define DEFINE_LOAD_USE_MODE(mode, modeName)                                   \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 0, 0)                               \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 0, 64)                              \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 4, 0)                               \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 4, 64)                              \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 8, 0)                               \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 8, 64)                              \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 12, 0)                              \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 12, 64)                             \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 16, 0)                              \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 16, 64)                             \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 24, 0)                              \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 24, 64)                             \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 32, 0)                              \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 32, 64)                             \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 48, 0)                              \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 48, 64)                             \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 64, 0)                              \
    DEFINE_LOAD_USE_KERNEL(mode, modeName, 64, 64)

#define DEFINE_LOAD_USE_MODE_RING16(mode, modeName)                            \
    DEFINE_LOAD_USE_KERNEL_RING16(mode, modeName, 0, 64)                       \
    DEFINE_LOAD_USE_KERNEL_RING16(mode, modeName, 4, 64)                       \
    DEFINE_LOAD_USE_KERNEL_RING16(mode, modeName, 8, 64)                       \
    DEFINE_LOAD_USE_KERNEL_RING16(mode, modeName, 12, 64)                      \
    DEFINE_LOAD_USE_KERNEL_RING16(mode, modeName, 16, 64)                      \
    DEFINE_LOAD_USE_KERNEL_RING16(mode, modeName, 24, 64)                      \
    DEFINE_LOAD_USE_KERNEL_RING16(mode, modeName, 32, 64)                      \
    DEFINE_LOAD_USE_KERNEL_RING16(mode, modeName, 48, 64)                      \
    DEFINE_LOAD_USE_KERNEL_RING16(mode, modeName, 64, 64)

#define DEFINE_LOAD_USE_MODE_RING64(mode, modeName)                            \
    DEFINE_LOAD_USE_KERNEL_RING64(mode, modeName, 0, 64)                       \
    DEFINE_LOAD_USE_KERNEL_RING64(mode, modeName, 4, 64)                       \
    DEFINE_LOAD_USE_KERNEL_RING64(mode, modeName, 8, 64)                       \
    DEFINE_LOAD_USE_KERNEL_RING64(mode, modeName, 12, 64)                      \
    DEFINE_LOAD_USE_KERNEL_RING64(mode, modeName, 16, 64)                      \
    DEFINE_LOAD_USE_KERNEL_RING64(mode, modeName, 24, 64)                      \
    DEFINE_LOAD_USE_KERNEL_RING64(mode, modeName, 32, 64)                      \
    DEFINE_LOAD_USE_KERNEL_RING64(mode, modeName, 48, 64)                      \
    DEFINE_LOAD_USE_KERNEL_RING64(mode, modeName, 64, 64)

DEFINE_LOAD_USE_MODE(true, dependent)
DEFINE_LOAD_USE_MODE(false, independent)
DEFINE_LOAD_USE_MODE_RING16(true, dependent)
DEFINE_LOAD_USE_MODE_RING16(false, independent)
DEFINE_LOAD_USE_MODE_RING64(true, dependent)
DEFINE_LOAD_USE_MODE_RING64(false, independent)


template <uint32_t Keep>
__device__ __forceinline__ uint32_t waitBurstVmcnt(uint32_t& waitCycles)
{
    uint32_t waitStart = 0;
    uint32_t waitEnd = 0;
    uint32_t token = 0;

#define BURST_WAIT_ASM(k)                                                    \
    asm volatile(                                                            \
        "s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"           \
        "s_waitcnt vmcnt(" #k ")\n\t"                                       \
        "s_getreg_b32 %1, hwreg(HW_REG_SHADER_CYCLES, 0, 20)\n\t"           \
        "s_mov_b32 %2, 0\n\t"                                               \
        : "=&s"(waitStart), "=&s"(waitEnd), "=s"(token)                      \
        :                                                                    \
        : "memory")

    if constexpr (Keep == 0) {
        BURST_WAIT_ASM(0);
    } else if constexpr (Keep == 1) {
        BURST_WAIT_ASM(1);
    } else if constexpr (Keep == 2) {
        BURST_WAIT_ASM(2);
    } else if constexpr (Keep == 4) {
        BURST_WAIT_ASM(4);
    } else if constexpr (Keep == 6) {
        BURST_WAIT_ASM(6);
    } else if constexpr (Keep == 8) {
        BURST_WAIT_ASM(8);
    } else if constexpr (Keep == 12) {
        BURST_WAIT_ASM(12);
    } else {
        static_assert(Keep == 0, "unsupported burst vmcnt keep value");
    }
#undef BURST_WAIT_ASM

    waitCycles = (waitEnd - waitStart) & kShaderCycleCounterMask;
    return token;
}

#define BURST_KEEP_VALUE(i) "+v"(values[i].x), "+v"(values[i].y), \
    "+v"(values[i].z), "+v"(values[i].w)
#define BURST_KEEP_ASM_1() asm volatile("" : BURST_KEEP_VALUE(0) :: "memory")
#define BURST_KEEP_ASM_2() asm volatile("" : BURST_KEEP_VALUE(0), \
    BURST_KEEP_VALUE(1) :: "memory")
#define BURST_KEEP_ASM_4() asm volatile("" : BURST_KEEP_VALUE(0), \
    BURST_KEEP_VALUE(1), BURST_KEEP_VALUE(2), BURST_KEEP_VALUE(3) :: "memory")
#define BURST_KEEP_ASM_8() asm volatile("" : BURST_KEEP_VALUE(0), \
    BURST_KEEP_VALUE(1), BURST_KEEP_VALUE(2), BURST_KEEP_VALUE(3), \
    BURST_KEEP_VALUE(4), BURST_KEEP_VALUE(5), BURST_KEEP_VALUE(6), \
    BURST_KEEP_VALUE(7) :: "memory")
#define BURST_KEEP_ASM_16() asm volatile("" : BURST_KEEP_VALUE(0), \
    BURST_KEEP_VALUE(1), BURST_KEEP_VALUE(2), BURST_KEEP_VALUE(3), \
    BURST_KEEP_VALUE(4), BURST_KEEP_VALUE(5), BURST_KEEP_VALUE(6), \
    BURST_KEEP_VALUE(7), BURST_KEEP_VALUE(8), BURST_KEEP_VALUE(9), \
    BURST_KEEP_VALUE(10), BURST_KEEP_VALUE(11), BURST_KEEP_VALUE(12), \
    BURST_KEEP_VALUE(13), BURST_KEEP_VALUE(14), BURST_KEEP_VALUE(15) :: \
    "memory")

#define BURST_BIND_ASM_1(dep) asm volatile("" : BURST_KEEP_VALUE(0) : "s"(dep) : "memory")
#define BURST_BIND_ASM_2(dep) asm volatile("" : BURST_KEEP_VALUE(0), \
    BURST_KEEP_VALUE(1) : "s"(dep) : "memory")
#define BURST_BIND_ASM_4(dep) asm volatile("" : BURST_KEEP_VALUE(0), \
    BURST_KEEP_VALUE(1), BURST_KEEP_VALUE(2), BURST_KEEP_VALUE(3) : \
    "s"(dep) : "memory")
#define BURST_BIND_ASM_8(dep) asm volatile("" : BURST_KEEP_VALUE(0), \
    BURST_KEEP_VALUE(1), BURST_KEEP_VALUE(2), BURST_KEEP_VALUE(3), \
    BURST_KEEP_VALUE(4), BURST_KEEP_VALUE(5), BURST_KEEP_VALUE(6), \
    BURST_KEEP_VALUE(7) : "s"(dep) : "memory")
#define BURST_BIND_ASM_16(dep) asm volatile("" : BURST_KEEP_VALUE(0), \
    BURST_KEEP_VALUE(1), BURST_KEEP_VALUE(2), BURST_KEEP_VALUE(3), \
    BURST_KEEP_VALUE(4), BURST_KEEP_VALUE(5), BURST_KEEP_VALUE(6), \
    BURST_KEEP_VALUE(7), BURST_KEEP_VALUE(8), BURST_KEEP_VALUE(9), \
    BURST_KEEP_VALUE(10), BURST_KEEP_VALUE(11), BURST_KEEP_VALUE(12), \
    BURST_KEEP_VALUE(13), BURST_KEEP_VALUE(14), BURST_KEEP_VALUE(15) : \
    "s"(dep) : "memory")

#define BURST_FINAL_ASM_1(dep) asm volatile("s_waitcnt vmcnt(0)" : \
    BURST_KEEP_VALUE(0) : "s"(dep) : "memory")
#define BURST_FINAL_ASM_2(dep) asm volatile("s_waitcnt vmcnt(0)" : \
    BURST_KEEP_VALUE(0), BURST_KEEP_VALUE(1) : "s"(dep) : "memory")
#define BURST_FINAL_ASM_4(dep) asm volatile("s_waitcnt vmcnt(0)" : \
    BURST_KEEP_VALUE(0), BURST_KEEP_VALUE(1), BURST_KEEP_VALUE(2), \
    BURST_KEEP_VALUE(3) : "s"(dep) : "memory")
#define BURST_FINAL_ASM_8(dep) asm volatile("s_waitcnt vmcnt(0)" : \
    BURST_KEEP_VALUE(0), BURST_KEEP_VALUE(1), BURST_KEEP_VALUE(2), \
    BURST_KEEP_VALUE(3), BURST_KEEP_VALUE(4), BURST_KEEP_VALUE(5), \
    BURST_KEEP_VALUE(6), BURST_KEEP_VALUE(7) : "s"(dep) : "memory")
#define BURST_FINAL_ASM_16(dep) asm volatile("s_waitcnt vmcnt(0)" : \
    BURST_KEEP_VALUE(0), BURST_KEEP_VALUE(1), BURST_KEEP_VALUE(2), \
    BURST_KEEP_VALUE(3), BURST_KEEP_VALUE(4), BURST_KEEP_VALUE(5), \
    BURST_KEEP_VALUE(6), BURST_KEEP_VALUE(7), BURST_KEEP_VALUE(8), \
    BURST_KEEP_VALUE(9), BURST_KEEP_VALUE(10), BURST_KEEP_VALUE(11), \
    BURST_KEEP_VALUE(12), BURST_KEEP_VALUE(13), BURST_KEEP_VALUE(14), \
    BURST_KEEP_VALUE(15) : "s"(dep) : "memory")

template <uint32_t N, uint32_t Keep>
__device__ __forceinline__ void finalBurstWait(uint4 (&values)[N], uint32_t dep)
{
    if constexpr (Keep == 0) {
        if constexpr (N == 1) {
            BURST_BIND_ASM_1(dep);
        } else if constexpr (N == 2) {
            BURST_BIND_ASM_2(dep);
        } else if constexpr (N == 4) {
            BURST_BIND_ASM_4(dep);
        } else if constexpr (N == 8) {
            BURST_BIND_ASM_8(dep);
        } else if constexpr (N == 16) {
            BURST_BIND_ASM_16(dep);
        }
    } else if constexpr (N == 1) {
        BURST_FINAL_ASM_1(dep);
    } else if constexpr (N == 2) {
        BURST_FINAL_ASM_2(dep);
    } else if constexpr (N == 4) {
        BURST_FINAL_ASM_4(dep);
    } else if constexpr (N == 8) {
        BURST_FINAL_ASM_8(dep);
    } else if constexpr (N == 16) {
        BURST_FINAL_ASM_16(dep);
    }
}

template <uint32_t N>
__device__ __forceinline__ void keepBurstValuesLive(uint4 (&values)[N])
{
    if constexpr (N == 1) {
        BURST_KEEP_ASM_1();
    } else if constexpr (N == 2) {
        BURST_KEEP_ASM_2();
    } else if constexpr (N == 4) {
        BURST_KEEP_ASM_4();
    } else if constexpr (N == 8) {
        BURST_KEEP_ASM_8();
    } else if constexpr (N == 16) {
        BURST_KEEP_ASM_16();
    }
}

template <uint32_t N, uint32_t Keep = 0, uint32_t Consume = 0,
          uint32_t Ring = 0>
__device__ __forceinline__ void runBurstProbe(
    uint64_t* waveCycles,
    uint32_t* waveVMCntWaitCycles,
    uint32_t* waveVDSTWaitCycles,
    uint32_t* waveChecksums,
    uint32_t* waveSinks,
    const uint32_t* loadIn,
    const uint32_t repeatGroups,
    const uint32_t loadMask,
    const uint32_t loadRanks,
    const uint32_t ringWaveMask = 0)
{
    const uint32_t lane = threadIdx.x & (kWaveSize - 1);
    const uint32_t waveInWG = threadIdx.x / kWaveSize;
    const auto* loadVecs = reinterpret_cast<const uint4*>(loadIn);

    if (!waveSelected(waveInWG, loadMask)) {
        if (lane == 0) {
            waveCycles[waveInWG] = 0;
            waveVMCntWaitCycles[waveInWG] = 0;
            waveVDSTWaitCycles[waveInWG] = 0;
            waveChecksums[waveInWG] = 0;
            waveSinks[waveInWG] = (waveInWG + 1u) * 0x9e3779b9u;
        }
        return;
    }

    const uint32_t rank = (loadRanks >> (waveInWG * 4u)) & 0xfu;
    const bool ringWave = Ring != 0 &&
        (ringWaveMask == 0 || (ringWaveMask & (1u << waveInWG)) != 0);
    uint64_t elapsed = 0;
    uint32_t vmcntWait = 0;
    uint32_t checksum = 0;

    #pragma unroll 1
    for (uint32_t group = 0; group < repeatGroups; ++group) {
        // A ring reuses the same lines within one dispatch, so the L0V
        // state survives across repeat groups without an AQL launch flush.
        const size_t ringBase =
            static_cast<size_t>(rank) * Ring * kWaveSize;
        const size_t groupBase = ringWave
            ? ringBase
            : (static_cast<size_t>(rank) * repeatGroups + group) *
                N * kWaveSize;
        uint4 values[N];

        asm volatile("" ::: "memory");
        const uint64_t start = clock64();
        if (ringWave) {
            #pragma unroll
            for (uint32_t i = 0; i < N; ++i) {
                const size_t vecIndex = ringBase +
                    ((group * N + i) % Ring) * kWaveSize + lane;
                values[i] = loadVecs[vecIndex];
            }
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < N; ++i) {
                values[i] = loadVecs[groupBase + i * kWaveSize + lane];
            }
        }
        __builtin_amdgcn_sched_barrier(0);

        uint32_t partialWait = 0;
        waitBurstVmcnt<Keep>(partialWait);
        vmcntWait += partialWait;

        // Drain everything before consuming the values. The partial wait above
        // is the measured event; the final wait keeps the checksum valid. Use
        // the compiler intrinsic: an opaque inline-asm wait makes LLVM's
        // waitcnt pass insert one vmcnt wait before each values[i] read.
        finalBurstWait<N, Keep>(values, partialWait);

        if constexpr (Consume == 1) {
            // Keep every load live without a VALU checksum. This isolates
            // the VMEM path from the dependency chain used by the default
            // consumer.
            #pragma unroll
            for (uint32_t i = 0; i < N; ++i) {
                asm volatile("" :: "v"(values[i].x), "v"(values[i].y),
                             "v"(values[i].z), "v"(values[i].w));
            }
            checksum += 1u;
        } else if constexpr (Consume == 2) {
            // Four independent accumulators remove the serial dependency
            // chain while keeping the same number of arithmetic operations.
            uint32_t s0 = 0;
            uint32_t s1 = 0;
            uint32_t s2 = 0;
            uint32_t s3 = 0;
            #pragma unroll
            for (uint32_t i = 0; i < N; ++i) {
                s0 += values[i].x;
                s1 += values[i].y;
                s2 += values[i].z;
                s3 += values[i].w;
            }
            checksum += s0 + s1 + s2 + s3;
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < N; ++i) {
                checksum += values[i].x + values[i].y +
                    values[i].z + values[i].w;
            }
        }

        asm volatile("" : "+v"(checksum) :: "memory");
        const uint64_t end = clock64();
        elapsed += (end - start) & kShaderCycleCounterMask;
    }

    if (lane == 0) {
        waveCycles[waveInWG] = elapsed;
        waveVMCntWaitCycles[waveInWG] = vmcntWait;
        waveVDSTWaitCycles[waveInWG] = 0;
        waveChecksums[waveInWG] = checksum;
        waveSinks[waveInWG] = (waveInWG + 1u) * 0x9e3779b9u;
    }
}

#define DEFINE_BURST_KERNEL(n)                                               \
    extern "C" __global__ void load_use_delay_probe_burst##n##_kernel(       \
        uint64_t* waveCycles,                                                \
        uint32_t* waveVMCntWaitCycles,                                       \
        uint32_t* waveVDSTWaitCycles,                                        \
        uint32_t* waveChecksums,                                             \
        uint32_t* waveSinks,                                                 \
        const uint32_t* loadIn,                                              \
        uint32_t repeatGroups,                                               \
        uint32_t loadsPerGroup,                                              \
        uint32_t preUseFillerOps,                                            \
        uint32_t postUseFillerOps,                                           \
        uint32_t loadMask,                                                   \
        uint32_t valuMask,                                                   \
        uint32_t loadRanks)                                                  \
    {                                                                        \
        (void)loadsPerGroup;                                                 \
        (void)preUseFillerOps;                                               \
        (void)postUseFillerOps;                                              \
        (void)valuMask;                                                      \
        runBurstProbe<n>(waveCycles, waveVMCntWaitCycles,                    \
                         waveVDSTWaitCycles, waveChecksums, waveSinks,       \
                         loadIn, repeatGroups, loadMask, loadRanks);         \
    }

DEFINE_BURST_KERNEL(1)
DEFINE_BURST_KERNEL(2)
DEFINE_BURST_KERNEL(4)
DEFINE_BURST_KERNEL(8)
DEFINE_BURST_KERNEL(16)

#define DEFINE_BURST_RING_KERNEL(ring)                                       \
    extern "C" __global__ void                                               \
        load_use_delay_probe_burst1_ring##ring##_kernel(                     \
            uint64_t* waveCycles,                                            \
            uint32_t* waveVMCntWaitCycles,                                   \
            uint32_t* waveVDSTWaitCycles,                                    \
            uint32_t* waveChecksums,                                         \
            uint32_t* waveSinks,                                             \
            const uint32_t* loadIn,                                          \
            uint32_t repeatGroups,                                           \
            uint32_t loadsPerGroup,                                          \
            uint32_t preUseFillerOps,                                        \
            uint32_t postUseFillerOps,                                       \
            uint32_t loadMask,                                               \
            uint32_t valuMask,                                               \
            uint32_t loadRanks)                                              \
    {                                                                        \
        (void)loadsPerGroup;                                                 \
        (void)preUseFillerOps;                                               \
        (void)postUseFillerOps;                                              \
        (void)valuMask;                                                      \
        runBurstProbe<1, 0, 0, ring>(waveCycles, waveVMCntWaitCycles,        \
                                     waveVDSTWaitCycles, waveChecksums,      \
                                     waveSinks, loadIn, repeatGroups,        \
                                     loadMask, loadRanks);                   \
    }

DEFINE_BURST_RING_KERNEL(16)
DEFINE_BURST_RING_KERNEL(32)
DEFINE_BURST_RING_KERNEL(64)
DEFINE_BURST_RING_KERNEL(128)

#define DEFINE_BURST_MASK_KERNEL(n, ring)                                    \
    extern "C" __global__ void                                               \
        load_use_delay_probe_burst##n##_ring##ring##_mask_kernel(            \
            uint64_t* waveCycles,                                            \
            uint32_t* waveVMCntWaitCycles,                                   \
            uint32_t* waveVDSTWaitCycles,                                    \
            uint32_t* waveChecksums,                                         \
            uint32_t* waveSinks,                                             \
            const uint32_t* loadIn,                                          \
            uint32_t repeatGroups,                                           \
            uint32_t loadsPerGroup,                                          \
            uint32_t preUseFillerOps,                                        \
            uint32_t postUseFillerOps,                                       \
            uint32_t loadMask,                                               \
            uint32_t ringWaveMask,                                           \
            uint32_t loadRanks)                                              \
    {                                                                        \
        (void)loadsPerGroup;                                                 \
        (void)preUseFillerOps;                                               \
        (void)postUseFillerOps;                                              \
        runBurstProbe<n, 0, 0, ring>(waveCycles, waveVMCntWaitCycles,        \
                                     waveVDSTWaitCycles, waveChecksums,      \
                                     waveSinks, loadIn, repeatGroups,        \
                                     loadMask, loadRanks, ringWaveMask);     \
    }

DEFINE_BURST_MASK_KERNEL(1, 16)
DEFINE_BURST_MASK_KERNEL(4, 16)
DEFINE_BURST_MASK_KERNEL(1, 64)
DEFINE_BURST_MASK_KERNEL(4, 64)
#define DEFINE_BURST_KEEP_KERNEL(n, k)                                        \
    extern "C" __global__ void                                                \
        load_use_delay_probe_burst##n##_keep##k##_kernel(                     \
            uint64_t* waveCycles,                                             \
            uint32_t* waveVMCntWaitCycles,                                    \
            uint32_t* waveVDSTWaitCycles,                                     \
            uint32_t* waveChecksums,                                          \
            uint32_t* waveSinks,                                              \
            const uint32_t* loadIn,                                           \
            uint32_t repeatGroups,                                            \
            uint32_t loadsPerGroup,                                           \
            uint32_t preUseFillerOps,                                         \
            uint32_t postUseFillerOps,                                        \
            uint32_t loadMask,                                                \
            uint32_t valuMask,                                                \
            uint32_t loadRanks)                                               \
    {                                                                         \
        (void)loadsPerGroup;                                                  \
        (void)preUseFillerOps;                                                \
        (void)postUseFillerOps;                                               \
        (void)valuMask;                                                       \
        runBurstProbe<n, k>(waveCycles, waveVMCntWaitCycles,                  \
                            waveVDSTWaitCycles, waveChecksums, waveSinks,     \
                            loadIn, repeatGroups, loadMask, loadRanks);       \
    }

DEFINE_BURST_KEEP_KERNEL(8, 2)
DEFINE_BURST_KEEP_KERNEL(8, 4)
DEFINE_BURST_KEEP_KERNEL(8, 6)
DEFINE_BURST_KEEP_KERNEL(16, 4)
DEFINE_BURST_KEEP_KERNEL(16, 8)
DEFINE_BURST_KEEP_KERNEL(16, 12)

#define DEFINE_BURST_CONSUME_KERNEL(n, c)                                      \
    extern "C" __global__ void                                                 \
        load_use_delay_probe_burst##n##_consume##c##_kernel(                   \
            uint64_t* waveCycles,                                              \
            uint32_t* waveVMCntWaitCycles,                                     \
            uint32_t* waveVDSTWaitCycles,                                      \
            uint32_t* waveChecksums,                                           \
            uint32_t* waveSinks,                                               \
            const uint32_t* loadIn,                                            \
            uint32_t repeatGroups,                                             \
            uint32_t loadsPerGroup,                                            \
            uint32_t preUseFillerOps,                                          \
            uint32_t postUseFillerOps,                                         \
            uint32_t loadMask,                                                 \
            uint32_t valuMask,                                                 \
            uint32_t loadRanks)                                                \
    {                                                                          \
        (void)loadsPerGroup;                                                   \
        (void)preUseFillerOps;                                                 \
        (void)postUseFillerOps;                                                \
        (void)valuMask;                                                        \
        runBurstProbe<n, 0, c>(waveCycles, waveVMCntWaitCycles,                \
                               waveVDSTWaitCycles, waveChecksums, waveSinks,   \
                               loadIn, repeatGroups, loadMask, loadRanks);     \
    }

DEFINE_BURST_CONSUME_KERNEL(16, 1)
DEFINE_BURST_CONSUME_KERNEL(16, 2)

}  // namespace

int main(int argc, char** argv)
{
    uint32_t repeatGroups = 4096;
    uint32_t loadsPerGroup = 1;
    uint32_t burstLoads = 0;
    uint32_t burstKeep = 0;
    uint32_t burstConsume = 0;
    uint32_t ringLoads = 0;
    uint32_t ringWaveMask = 0;
    uint32_t preUseFillerOps = 0;
    uint32_t postUseFillerOps = kDefaultPostUseFillerOps;
    uint32_t warmup = 10;
    uint32_t iters = 50;
    uint32_t loadMask = kDefaultLoadMask;
    uint32_t valuMask = kDefaultValuMask;
    ConsumerMode consumerMode = ConsumerMode::kDependent;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--repeat-groups") == 0) {
            repeatGroups = parseUintArg(argv, i, argc, "--repeat-groups");
        } else if (std::strcmp(argv[i], "--loads-per-group") == 0) {
            loadsPerGroup = parseUintArg(argv, i, argc, "--loads-per-group");
        } else if (std::strcmp(argv[i], "--burst-loads") == 0) {
            burstLoads = parseUintArg(argv, i, argc, "--burst-loads");
        } else if (std::strcmp(argv[i], "--burst-keep") == 0) {
            burstKeep = parseUintArg(argv, i, argc, "--burst-keep");
        } else if (std::strcmp(argv[i], "--burst-consume") == 0) {
            burstConsume = parseUintArg(argv, i, argc, "--burst-consume");
        } else if (std::strcmp(argv[i], "--ring-loads") == 0) {
            ringLoads = parseUintArg(argv, i, argc, "--ring-loads");
        } else if (std::strcmp(argv[i], "--ring-wave-mask") == 0) {
            ringWaveMask = parseMaskArg(argv, i, argc, "--ring-wave-mask");
        } else if (std::strcmp(argv[i], "--pre-use-filler-ops") == 0) {
            preUseFillerOps = parseUintArg(argv, i, argc, "--pre-use-filler-ops");
        } else if (std::strcmp(argv[i], "--post-use-filler-ops") == 0) {
            postUseFillerOps = parseUintArg(argv, i, argc, "--post-use-filler-ops");
        } else if (std::strcmp(argv[i], "--warmup") == 0) {
            warmup = parseUintArg(argv, i, argc, "--warmup");
        } else if (std::strcmp(argv[i], "--iters") == 0) {
            iters = parseUintArg(argv, i, argc, "--iters");
        } else if (std::strcmp(argv[i], "--load-mask") == 0) {
            loadMask = parseMaskArg(argv, i, argc, "--load-mask");
        } else if (std::strcmp(argv[i], "--valu-mask") == 0) {
            valuMask = parseMaskArg(argv, i, argc, "--valu-mask");
        } else if (std::strcmp(argv[i], "--consumer") == 0) {
            if (i + 1 >= argc) {
                fail("--consumer requires a value");
            }
            ++i;
            consumerMode = parseConsumerMode(argv[i]);
        } else {
            fail(std::string("unknown argument: ") + argv[i]);
        }
    }

    if (repeatGroups == 0 || loadsPerGroup == 0 || warmup == 0 || iters == 0) {
        fail("repeat-groups, loads-per-group, warmup, and iters must be positive");
    }

    if (burstLoads != 0 && burstLoads != 1 && burstLoads != 2 &&
        burstLoads != 4 && burstLoads != 8 && burstLoads != 16) {
        fail("--burst-loads must be 0, 1, 2, 4, 8, or 16");
    }
    if (burstConsume > 2) {
        fail("--burst-consume must be 0, 1, or 2");
    }
    if (burstConsume != 0 && burstKeep != 0) {
        fail("--burst-consume and --burst-keep cannot be combined");
    }
    if (burstConsume != 0 && burstLoads != 16) {
        fail("--burst-consume currently supports 16 loads");
    }
    if (ringLoads != 0 && burstLoads != 0 && burstLoads != 1 &&
        !(burstLoads == 4 && ringWaveMask != 0)) {
        fail("--ring-loads requires the latency kernel, burst 1, or burst 4 with --ring-wave-mask");
    }
    if (ringLoads != 0 && ringLoads != 16 && ringLoads != 32 &&
        ringLoads != 64 && ringLoads != 128) {
        fail("--ring-loads must be 16, 32, 64, or 128");
    }
    if (ringLoads != 0 && burstLoads == 0 &&
        (postUseFillerOps != 64 || (ringLoads != 16 && ringLoads != 64))) {
        fail("latency-kernel ring loads currently require post=64 and ring=16 or 64");
    }
    if (ringWaveMask != 0) {
        if (burstLoads != 1 && burstLoads != 4) {
            fail("--ring-wave-mask requires --burst-loads 1 or 4");
        }
        if (ringLoads != 16 && ringLoads != 64) {
            fail("--ring-wave-mask requires --ring-loads 16 or 64");
        }
        if ((ringWaveMask & ~loadMask) != 0) {
            fail("--ring-wave-mask must select only load waves");
        }
    }

    const bool supportedKeep =
        burstKeep == 0 ||
        (burstLoads == 8 && (burstKeep == 2 || burstKeep == 4 || burstKeep == 6)) ||
        (burstLoads == 16 && (burstKeep == 4 || burstKeep == 8 || burstKeep == 12));
    if (!supportedKeep) {
        fail("unsupported --burst-keep for this burst depth");
    }

    if (loadMask == 0) {
        fail("--load-mask must select at least one load wave");
    }

    if ((loadMask | valuMask) >= (1u << kWavesPerWG)) {
        fail("load and valu masks must use only the low 8 bits");
    }

    if (!isSupportedPreUseFillerOps(preUseFillerOps)) {
        fail("unsupported --pre-use-filler-ops value");
    }

    if (!isSupportedPostUseFillerOps(postUseFillerOps)) {
        fail("unsupported --post-use-filler-ops value");
    }

    if ((loadMask & valuMask) != 0) {
        fail("load and valu masks must be disjoint");
    }

    const uint32_t loadRanks = encodeLoadWaveRanks(loadMask);
    const uint32_t effectiveLoads = burstLoads != 0 ? burstLoads : loadsPerGroup;
    size_t inputElems = inputElementCount(repeatGroups, effectiveLoads, loadMask);
    if (ringLoads != 0) {
        inputElems = std::max<size_t>(inputElems,
            static_cast<size_t>(selectedWaveCount(loadMask)) * ringLoads *
                kWaveSize * kLoadElementsPerVector);
    }
    uint32_t expectedChecksum = burstLoads != 0
        ? repeatGroups * burstLoads * 4u
        : expectedLoadWaveChecksum(repeatGroups, loadsPerGroup);
    if (burstLoads != 0 && burstConsume == 1) {
        expectedChecksum = repeatGroups;
    }

    std::vector<uint32_t> hostIn(inputElems, 1u);
    std::vector<uint64_t> hostCycles(kWavesPerWG, 0);
    std::vector<uint32_t> hostVMCntWaitCycles(kWavesPerWG, 0);
    std::vector<uint32_t> hostVDSTWaitCycles(kWavesPerWG, 0);
    std::vector<uint32_t> hostChecksums(kWavesPerWG, 0);
    std::vector<uint32_t> hostSinks(kWavesPerWG, 0);
    std::vector<long double> accumulatedCycles(kWavesPerWG, 0.0L);
    std::vector<long double> accumulatedVMCntWaitCycles(kWavesPerWG, 0.0L);
    std::vector<long double> accumulatedVDSTWaitCycles(kWavesPerWG, 0.0L);

    uint32_t* deviceIn = nullptr;
    uint64_t* deviceCycles = nullptr;
    uint32_t* deviceVMCntWaitCycles = nullptr;
    uint32_t* deviceVDSTWaitCycles = nullptr;
    uint32_t* deviceChecksums = nullptr;
    uint32_t* deviceSinks = nullptr;
    checkHip(hipMalloc(&deviceIn, inputElems * sizeof(uint32_t)), "hipMalloc input");
    checkHip(hipMalloc(&deviceCycles, kWavesPerWG * sizeof(uint64_t)), "hipMalloc cycles");
    checkHip(hipMalloc(&deviceVMCntWaitCycles, kWavesPerWG * sizeof(uint32_t)), "hipMalloc vmcnt waits");
    checkHip(hipMalloc(&deviceVDSTWaitCycles, kWavesPerWG * sizeof(uint32_t)), "hipMalloc vdst waits");
    checkHip(hipMalloc(&deviceChecksums, kWavesPerWG * sizeof(uint32_t)), "hipMalloc checksums");
    checkHip(hipMalloc(&deviceSinks, kWavesPerWG * sizeof(uint32_t)), "hipMalloc sinks");
    checkHip(
        hipMemcpy(deviceIn, hostIn.data(), inputElems * sizeof(uint32_t), hipMemcpyHostToDevice),
        "hipMemcpyHtoD input");

    const auto launchProbe = [&]() {
        if (burstLoads != 0) {
#define LAUNCH_BURST_RING(ring)                                             \
            hipLaunchKernelGGL(                                             \
                load_use_delay_probe_burst1_ring##ring##_kernel,            \
                dim3(1, 1, 1), dim3(kWGX, 1, 1), 0, nullptr,                \
                deviceCycles, deviceVMCntWaitCycles,                        \
                deviceVDSTWaitCycles, deviceChecksums, deviceSinks,         \
                deviceIn, repeatGroups, loadsPerGroup, preUseFillerOps,     \
                postUseFillerOps, loadMask, burstConsume, loadRanks);       \
            return
            if (ringLoads != 0 && ringWaveMask == 0) {
                if (ringLoads == 16) {
                    LAUNCH_BURST_RING(16);
                } else if (ringLoads == 32) {
                    LAUNCH_BURST_RING(32);
                } else if (ringLoads == 64) {
                    LAUNCH_BURST_RING(64);
                }
                LAUNCH_BURST_RING(128);
            }
#undef LAUNCH_BURST_RING
            if (ringWaveMask != 0) {
#define LAUNCH_BURST_MASK(n, ring)                                            \
                hipLaunchKernelGGL(                                           \
                    load_use_delay_probe_burst##n##_ring##ring##_mask_kernel, \
                    dim3(1, 1, 1), dim3(kWGX, 1, 1), 0, nullptr,              \
                    deviceCycles, deviceVMCntWaitCycles,                      \
                    deviceVDSTWaitCycles, deviceChecksums, deviceSinks,       \
                    deviceIn, repeatGroups, loadsPerGroup,                    \
                    preUseFillerOps, postUseFillerOps, loadMask,              \
                    ringWaveMask, loadRanks);                                 \
                return
                if (ringLoads == 16) {
                    if (burstLoads == 1) {
                        LAUNCH_BURST_MASK(1, 16);
                    }
                    LAUNCH_BURST_MASK(4, 16);
                }
                if (burstLoads == 1) {
                    LAUNCH_BURST_MASK(1, 64);
                }
                LAUNCH_BURST_MASK(4, 64);
#undef LAUNCH_BURST_MASK
            }
#define LAUNCH_BURST_KEEP(n, k)                                               \
            hipLaunchKernelGGL(                                               \
                load_use_delay_probe_burst##n##_keep##k##_kernel,             \
                dim3(1, 1, 1), dim3(kWGX, 1, 1), 0, nullptr, deviceCycles,    \
                deviceVMCntWaitCycles, deviceVDSTWaitCycles,                  \
                deviceChecksums, deviceSinks, deviceIn, repeatGroups,         \
                loadsPerGroup, preUseFillerOps, postUseFillerOps, loadMask,   \
                burstConsume, loadRanks);                                     \
            return
            if (burstKeep != 0) {
                if (burstLoads == 8) {
                    switch (burstKeep) {
                    case 2: LAUNCH_BURST_KEEP(8, 2);
                    case 4: LAUNCH_BURST_KEEP(8, 4);
                    case 6: LAUNCH_BURST_KEEP(8, 6);
                    }
                } else {
                    switch (burstKeep) {
                    case 4: LAUNCH_BURST_KEEP(16, 4);
                    case 8: LAUNCH_BURST_KEEP(16, 8);
                    case 12: LAUNCH_BURST_KEEP(16, 12);
                    }
                }
            }
#define LAUNCH_BURST(n)                                                      \
            hipLaunchKernelGGL(                                              \
                load_use_delay_probe_burst##n##_kernel, dim3(1, 1, 1),       \
                dim3(kWGX, 1, 1), 0, nullptr, deviceCycles,                  \
                deviceVMCntWaitCycles, deviceVDSTWaitCycles,                 \
                deviceChecksums, deviceSinks, deviceIn, repeatGroups,        \
                loadsPerGroup, preUseFillerOps, postUseFillerOps, loadMask,  \
                burstConsume, loadRanks);                                    \
            return
            if (burstConsume != 0 && burstLoads == 16) {
#define LAUNCH_BURST_CONSUME(c)                                            \
                hipLaunchKernelGGL(                                        \
                    load_use_delay_probe_burst16_consume##c##_kernel,      \
                    dim3(1, 1, 1), dim3(kWGX, 1, 1), 0, nullptr,           \
                    deviceCycles, deviceVMCntWaitCycles,                   \
                    deviceVDSTWaitCycles, deviceChecksums, deviceSinks,    \
                    deviceIn, repeatGroups, loadsPerGroup,                 \
                    preUseFillerOps, postUseFillerOps, loadMask,           \
                    burstConsume, loadRanks);                              \
                return
                if (burstConsume == 1) {
                    LAUNCH_BURST_CONSUME(1);
                }
                LAUNCH_BURST_CONSUME(2);
#undef LAUNCH_BURST_CONSUME
            }
            switch (burstLoads) {
            case 1: LAUNCH_BURST(1);
            case 2: LAUNCH_BURST(2);
            case 4: LAUNCH_BURST(4);
            case 8: LAUNCH_BURST(8);
            case 16: LAUNCH_BURST(16);
            }
#undef LAUNCH_BURST
#undef LAUNCH_BURST_KEEP
        }

        const uint64_t packedFillerOps =
            (static_cast<uint64_t>(preUseFillerOps) << 32) | postUseFillerOps;
#define LAUNCH_LOAD_USE_VARIANT(modeName, preOps, postOps, suffix)                 \
            hipLaunchKernelGGL(                                                    \
                load_use_delay_probe_##modeName##_p##preOps##_q##postOps##suffix##_kernel, \
                dim3(1, 1, 1), dim3(kWGX, 1, 1), 0, nullptr,                       \
                deviceCycles, deviceVMCntWaitCycles, deviceVDSTWaitCycles,         \
                deviceChecksums, deviceSinks, deviceIn, repeatGroups,              \
                loadsPerGroup, preUseFillerOps, postUseFillerOps, loadMask,        \
                valuMask, loadRanks);                                              \
            return
#define DISPATCH_LOAD_USE(modeName, suffix)                                        \
        switch (packedFillerOps) {                                                 \
        case (static_cast<uint64_t>(0) << 32) | 0:                                 \
            LAUNCH_LOAD_USE_VARIANT(modeName, 0, 0, suffix);                       \
        case (static_cast<uint64_t>(0) << 32) | 64:                                \
            LAUNCH_LOAD_USE_VARIANT(modeName, 0, 64, suffix);                      \
        case (static_cast<uint64_t>(4) << 32) | 0:                                 \
            LAUNCH_LOAD_USE_VARIANT(modeName, 4, 0, suffix);                       \
        case (static_cast<uint64_t>(4) << 32) | 64:                                \
            LAUNCH_LOAD_USE_VARIANT(modeName, 4, 64, suffix);                      \
        case (static_cast<uint64_t>(8) << 32) | 0:                                 \
            LAUNCH_LOAD_USE_VARIANT(modeName, 8, 0, suffix);                       \
        case (static_cast<uint64_t>(8) << 32) | 64:                                \
            LAUNCH_LOAD_USE_VARIANT(modeName, 8, 64, suffix);                      \
        case (static_cast<uint64_t>(12) << 32) | 0:                                \
            LAUNCH_LOAD_USE_VARIANT(modeName, 12, 0, suffix);                      \
        case (static_cast<uint64_t>(12) << 32) | 64:                               \
            LAUNCH_LOAD_USE_VARIANT(modeName, 12, 64, suffix);                     \
        case (static_cast<uint64_t>(16) << 32) | 0:                                \
            LAUNCH_LOAD_USE_VARIANT(modeName, 16, 0, suffix);                      \
        case (static_cast<uint64_t>(16) << 32) | 64:                               \
            LAUNCH_LOAD_USE_VARIANT(modeName, 16, 64, suffix);                     \
        case (static_cast<uint64_t>(24) << 32) | 0:                                \
            LAUNCH_LOAD_USE_VARIANT(modeName, 24, 0, suffix);                      \
        case (static_cast<uint64_t>(24) << 32) | 64:                               \
            LAUNCH_LOAD_USE_VARIANT(modeName, 24, 64, suffix);                     \
        case (static_cast<uint64_t>(32) << 32) | 0:                                \
            LAUNCH_LOAD_USE_VARIANT(modeName, 32, 0, suffix);                      \
        case (static_cast<uint64_t>(32) << 32) | 64:                               \
            LAUNCH_LOAD_USE_VARIANT(modeName, 32, 64, suffix);                     \
        case (static_cast<uint64_t>(48) << 32) | 0:                                \
            LAUNCH_LOAD_USE_VARIANT(modeName, 48, 0, suffix);                      \
        case (static_cast<uint64_t>(48) << 32) | 64:                               \
            LAUNCH_LOAD_USE_VARIANT(modeName, 48, 64, suffix);                     \
        case (static_cast<uint64_t>(64) << 32) | 0:                                \
            LAUNCH_LOAD_USE_VARIANT(modeName, 64, 0, suffix);                      \
        case (static_cast<uint64_t>(64) << 32) | 64:                               \
            LAUNCH_LOAD_USE_VARIANT(modeName, 64, 64, suffix);                     \
        default:                                                                   \
            fail("unsupported filler combination");                                \
        }

#define DISPATCH_LOAD_USE_RING(modeName, suffix)                                  \
        switch (packedFillerOps) {                                                \
        case (static_cast<uint64_t>(0) << 32) | 64:                               \
            LAUNCH_LOAD_USE_VARIANT(modeName, 0, 64, suffix);                     \
        case (static_cast<uint64_t>(4) << 32) | 64:                               \
            LAUNCH_LOAD_USE_VARIANT(modeName, 4, 64, suffix);                     \
        case (static_cast<uint64_t>(8) << 32) | 64:                               \
            LAUNCH_LOAD_USE_VARIANT(modeName, 8, 64, suffix);                     \
        case (static_cast<uint64_t>(12) << 32) | 64:                              \
            LAUNCH_LOAD_USE_VARIANT(modeName, 12, 64, suffix);                    \
        case (static_cast<uint64_t>(16) << 32) | 64:                              \
            LAUNCH_LOAD_USE_VARIANT(modeName, 16, 64, suffix);                    \
        case (static_cast<uint64_t>(24) << 32) | 64:                              \
            LAUNCH_LOAD_USE_VARIANT(modeName, 24, 64, suffix);                    \
        case (static_cast<uint64_t>(32) << 32) | 64:                              \
            LAUNCH_LOAD_USE_VARIANT(modeName, 32, 64, suffix);                    \
        case (static_cast<uint64_t>(48) << 32) | 64:                              \
            LAUNCH_LOAD_USE_VARIANT(modeName, 48, 64, suffix);                    \
        case (static_cast<uint64_t>(64) << 32) | 64:                              \
            LAUNCH_LOAD_USE_VARIANT(modeName, 64, 64, suffix);                    \
        default:                                                                  \
            fail("unsupported ring filler combination");                          \
        }

        if (ringLoads != 0) {
            if (ringLoads == 16) {
                if (consumerMode == ConsumerMode::kDependent) {
                    DISPATCH_LOAD_USE_RING(dependent, _ring16);
                }
                DISPATCH_LOAD_USE_RING(independent, _ring16);
            }
            if (consumerMode == ConsumerMode::kDependent) {
                DISPATCH_LOAD_USE_RING(dependent, _ring64);
            }
            DISPATCH_LOAD_USE_RING(independent, _ring64);
        }
#undef DISPATCH_LOAD_USE_RING

        if (consumerMode == ConsumerMode::kDependent) {
            DISPATCH_LOAD_USE(dependent, );
        }
        DISPATCH_LOAD_USE(independent, );
#undef DISPATCH_LOAD_USE
#undef LAUNCH_LOAD_USE_VARIANT
    };

    for (uint32_t i = 0; i < warmup; ++i) {
        launchProbe();
    }
    checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

    for (uint32_t iter = 0; iter < iters; ++iter) {
        launchProbe();
        checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize iteration");
        checkHip(
            hipMemcpy(hostCycles.data(), deviceCycles, kWavesPerWG * sizeof(uint64_t), hipMemcpyDeviceToHost),
            "hipMemcpyDtoH cycles");
        checkHip(
            hipMemcpy(
                hostVMCntWaitCycles.data(),
                deviceVMCntWaitCycles,
                kWavesPerWG * sizeof(uint32_t),
                hipMemcpyDeviceToHost),
            "hipMemcpyDtoH vmcnt waits");
        checkHip(
            hipMemcpy(
                hostVDSTWaitCycles.data(),
                deviceVDSTWaitCycles,
                kWavesPerWG * sizeof(uint32_t),
                hipMemcpyDeviceToHost),
            "hipMemcpyDtoH vdst waits");
        checkHip(
            hipMemcpy(
                hostChecksums.data(),
                deviceChecksums,
                kWavesPerWG * sizeof(uint32_t),
                hipMemcpyDeviceToHost),
            "hipMemcpyDtoH checksums");
        checkHip(
            hipMemcpy(hostSinks.data(), deviceSinks, kWavesPerWG * sizeof(uint32_t), hipMemcpyDeviceToHost),
            "hipMemcpyDtoH sinks");

        for (uint32_t wave = 0; wave < kWavesPerWG; ++wave) {
            const bool isLoadWave = waveSelected(wave, loadMask);
            const uint32_t wantChecksum = isLoadWave ? expectedChecksum : 0u;
            if (hostChecksums[wave] != wantChecksum) {
                fail(
                    "unexpected checksum for wave " + std::to_string(wave) +
                    ": got " + std::to_string(hostChecksums[wave]) +
                    ", want " + std::to_string(wantChecksum));
            }

            const uint32_t wantSink = burstLoads != 0 && isLoadWave
                ? (wave + 1u) * 0x9e3779b9u
                : expectedWaveSink(
                      wave,
                      repeatGroups,
                      loadsPerGroup,
                      preUseFillerOps,
                      postUseFillerOps,
                      loadMask,
                      valuMask);
            if (hostSinks[wave] != wantSink) {
                fail(
                    "unexpected sink for wave " + std::to_string(wave) +
                    ": got " + std::to_string(hostSinks[wave]) +
                    ", want " + std::to_string(wantSink));
            }

            if (!isLoadWave) {
                continue;
            }

            if (hostCycles[wave] == 0) {
                fail("timed load wave reported zero cycles for wave " + std::to_string(wave));
            }

            accumulatedCycles[wave] += static_cast<long double>(hostCycles[wave]);
            accumulatedVMCntWaitCycles[wave] += static_cast<long double>(hostVMCntWaitCycles[wave]);
            accumulatedVDSTWaitCycles[wave] += static_cast<long double>(hostVDSTWaitCycles[wave]);
        }
    }

    const long double loadsPerWave =
        static_cast<long double>(repeatGroups) *
        static_cast<long double>(burstLoads != 0 ? burstLoads : loadsPerGroup);
    long double activeWaveCycleSum = 0.0L;
    uint32_t activeLoadWaves = 0;

    std::cout << "load_use_delay_probe\n"
              << "  consumer: " << consumerModeName(consumerMode) << "\n"
              << "  load_mask: 0x" << std::hex << loadMask << std::dec << "\n"
              << "  valu_mask: 0x" << std::hex << valuMask << std::dec << "\n"
              << "  repeat_groups: " << repeatGroups << "\n"
              << "  loads_per_group: " << loadsPerGroup << "\n"
              << "  burst_loads: " << burstLoads << "\n"
              << "  burst_keep: " << burstKeep << "\n"
              << "  pre_use_filler_ops: " << preUseFillerOps << "\n"
              << "  post_use_filler_ops: " << postUseFillerOps << "\n"
              << "  warmup: " << warmup << "\n"
              << "  iters: " << iters << "\n"
              << "  load_wave_count: " << selectedWaveCount(loadMask) << "\n";

    std::cout << std::fixed << std::setprecision(2);
    for (uint32_t wave = 0; wave < kWavesPerWG; ++wave) {
        if (!waveSelected(wave, loadMask)) {
            continue;
        }

        const long double avgCycles = accumulatedCycles[wave] / static_cast<long double>(iters);
        const long double avgCyclesPerLoad = avgCycles / loadsPerWave;
        const long double avgVMCntWaitCycles =
            accumulatedVMCntWaitCycles[wave] / static_cast<long double>(iters);
        const long double avgVDSTWaitCycles =
            accumulatedVDSTWaitCycles[wave] / static_cast<long double>(iters);
        activeWaveCycleSum += avgCycles;
        ++activeLoadWaves;

        std::cout << "  wave" << wave << ": avg_cycles=" << avgCycles
                  << ", avg_cycles_per_load=" << avgCyclesPerLoad
                  << ", avg_vmcnt_wait_cycles_per_load=" << (avgVMCntWaitCycles / loadsPerWave)
                  << ", avg_vdst_wait_cycles_per_load=" << (avgVDSTWaitCycles / loadsPerWave)
                  << "\n";
    }

    if (activeLoadWaves > 0) {
        const long double avgCyclesPerWave = activeWaveCycleSum / static_cast<long double>(activeLoadWaves);
        std::cout << "  active_load_wave_avg_cycles: " << avgCyclesPerWave << "\n"
                  << "  active_load_wave_avg_cycles_per_load: "
                  << (avgCyclesPerWave / loadsPerWave) << "\n";

        long double activeWaveVMCntWaitSum = 0.0L;
        long double activeWaveVDSTWaitSum = 0.0L;
        for (uint32_t wave = 0; wave < kWavesPerWG; ++wave) {
            if (!waveSelected(wave, loadMask)) {
                continue;
            }
            activeWaveVMCntWaitSum += accumulatedVMCntWaitCycles[wave] / static_cast<long double>(iters);
            activeWaveVDSTWaitSum += accumulatedVDSTWaitCycles[wave] / static_cast<long double>(iters);
        }

        std::cout << "  active_load_wave_avg_vmcnt_wait_cycles_per_load: "
                  << ((activeWaveVMCntWaitSum / static_cast<long double>(activeLoadWaves)) / loadsPerWave) << "\n"
                  << "  active_load_wave_avg_vdst_wait_cycles_per_load: "
                  << ((activeWaveVDSTWaitSum / static_cast<long double>(activeLoadWaves)) / loadsPerWave) << "\n";
    }

    checkHip(hipFree(deviceIn), "hipFree input");
    checkHip(hipFree(deviceCycles), "hipFree cycles");
    checkHip(hipFree(deviceVMCntWaitCycles), "hipFree vmcnt waits");
    checkHip(hipFree(deviceVDSTWaitCycles), "hipFree vdst waits");
    checkHip(hipFree(deviceChecksums), "hipFree checksums");
    checkHip(hipFree(deviceSinks), "hipFree sinks");

    return 0;
}
