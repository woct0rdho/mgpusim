#include "kernel.h"

#include <hip/hip_fp16.h>

namespace {

using fp16x16_t = uint16_t __attribute__((ext_vector_type(16)));
using fp32x8_t = float __attribute__((ext_vector_type(8)));
using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));

constexpr uint32_t kWaveSize = 32;
constexpr uint32_t kLoadWaveMaskEnableBit = 0x80000000u;

__device__ __forceinline__ fp32x8_t run_wmma_group(
    const fp16x16_t a_frag,
    const fp16x16_t b_frag,
    fp32x8_t c_frag)
{
    c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
    c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
    c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
    c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
    c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
    c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
    c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
    c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
    return c_frag;
}

__device__ __forceinline__ bool wave_runs_load(
    const uint32_t wave_in_wg,
    const uint32_t load_wave_count,
    const uint32_t load_wave_mask)
{
    if ((load_wave_mask & kLoadWaveMaskEnableBit) != 0) {
        return ((load_wave_mask & ~kLoadWaveMaskEnableBit) & (1u << wave_in_wg)) != 0;
    }

    return wave_in_wg < load_wave_count;
}

__device__ __forceinline__ uint32_t load_waves_per_workgroup(
    const uint32_t waves_per_wg,
    const LoadWMMADualwaveMode mode,
    const uint32_t load_wave_count,
    const uint32_t load_wave_mask)
{
    if ((load_wave_mask & kLoadWaveMaskEnableBit) != 0) {
        return load_wave_count;
    }

    if (load_wave_count <= waves_per_wg) {
        return load_wave_count;
    }

    switch (mode) {
    case kLoadWMMADualwaveModeOverlap:
        return waves_per_wg / 2;
    case kLoadWMMADualwaveModeWMMAOnly:
        return 0;
    case kLoadWMMADualwaveModeLoadOnly:
        return waves_per_wg;
    default:
        return 0;
    }
}

__device__ __forceinline__ uint32_t load_wave_rank(
    const uint32_t wave_in_wg,
    const uint32_t load_wave_ranks)
{
    return (load_wave_ranks >> (wave_in_wg * 4u)) & 0xfu;
}

}  // namespace

extern "C" __global__ void load_wmma_dualwave_scheduler_kernel(
    float* out,
    const uint32_t* load_in,
    uint32_t repeat_groups,
    uint32_t mode,
    uint32_t loads_per_group,
    uint32_t load_wave_count,
    uint32_t load_wave_mask,
    uint32_t load_wave_ranks)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x & (kWaveSize - 1);
    const uint32_t wave_in_wg = threadIdx.x / kWaveSize;
    const uint32_t waves_per_wg = blockDim.x / kWaveSize;
    const auto kernel_mode = static_cast<LoadWMMADualwaveMode>(mode);

    const uint32_t active_load_waves =
        load_waves_per_workgroup(waves_per_wg, kernel_mode, load_wave_count, load_wave_mask);

    if (wave_runs_load(wave_in_wg, active_load_waves, load_wave_mask)) {
        const uint32_t load_waves_per_wg = active_load_waves;
        const uint32_t load_wave_rank_in_wg = load_wave_rank(wave_in_wg, load_wave_ranks);
        const auto* load_vecs = reinterpret_cast<const u32x4_t*>(load_in);
        float acc = 0.0f;

        #pragma unroll 1
        for (uint32_t group = 0; group < repeat_groups; ++group) {
            const uint32_t group_base =
                (((blockIdx.x * load_waves_per_wg) + load_wave_rank_in_wg) * repeat_groups + group) *
                loads_per_group * kWaveSize;

            #pragma unroll 1
            for (uint32_t load_idx = 0; load_idx < loads_per_group; ++load_idx) {
                const u32x4_t loaded = load_vecs[group_base + load_idx * kWaveSize + lane];
                acc += static_cast<float>(loaded[0] + loaded[1] + loaded[2] + loaded[3]);
            }
        }

        out[tid] = acc;
        return;
    }

    if (kernel_mode == kLoadWMMADualwaveModeLoadOnly) {
        out[tid] = 0.0f;
        return;
    }

    half reg_a[16];
    half reg_b[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        reg_a[i] = static_cast<half>(1.0f);
        reg_b[i] = static_cast<half>(1.0f);
    }

    const fp16x16_t a_frag = *reinterpret_cast<const fp16x16_t*>(reg_a);
    const fp16x16_t b_frag = *reinterpret_cast<const fp16x16_t*>(reg_b);
    fp32x8_t c_frag = {};

    #pragma unroll 1
    for (uint32_t group = 0; group < repeat_groups; ++group) {
        c_frag = run_wmma_group(a_frag, b_frag, c_frag);
    }

    out[tid] = c_frag[0];
}
