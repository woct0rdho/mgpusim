#include "kernel.h"

#include <hip/hip_fp16.h>

namespace {

using fp16x16_t = uint16_t __attribute__((ext_vector_type(16)));
using fp32x8_t = float __attribute__((ext_vector_type(8)));
using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));

constexpr uint32_t kWaveSize = 32;
constexpr uint32_t kLoadWaveMaskEnableBit = 0x80000000u;
constexpr uint32_t kStagedFragmentHalfOne = 0x3c003c00u;
constexpr uint32_t kStagedWaveStrideBytes = 4096u;
constexpr uint32_t kPipeBufStrideBytes = 32768u;
constexpr uint32_t kPipeWaveStrideBytes = 4096u;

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

template <bool UseClause>
__device__ __forceinline__ void ds_load_b128_pair(
    u32x4_t& lo, u32x4_t& hi, const uint32_t lo_addr)
{
    if constexpr (UseClause) {
        asm volatile(
            "s_clause 0x1\n\t"
            "ds_load_b128 %0, %2 offset:0\n\t"
            "ds_load_b128 %1, %2 offset:16\n\t"
            : "=v"(lo), "=v"(hi)
            : "v"(lo_addr)
            : "memory");
    } else {
        asm volatile(
            "ds_load_b128 %0, %2 offset:0\n\t"
            "ds_load_b128 %1, %2 offset:16\n\t"
            : "=v"(lo), "=v"(hi)
            : "v"(lo_addr)
            : "memory");
    }
}

__device__ __forceinline__ void ds_store_b128(const uint32_t addr, const u32x4_t value)
{
    asm volatile("ds_store_b128 %0, %1" :: "v"(addr), "v"(value) : "memory");
}

__device__ __forceinline__ fp16x16_t staged_fragment(
    const u32x4_t lo, const u32x4_t hi)
{
    union {
        u32x4_t parts[2];
        fp16x16_t frag;
    } u;
    u.parts[0] = lo;
    u.parts[1] = hi;
    return u.frag;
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
    case kLoadWMMADualwaveModeStaged:
    case kLoadWMMADualwaveModePipelined:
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

__device__ __forceinline__ void run_staged_kernel(
    float* out,
    const uint32_t* load_in,
    uint32_t repeat_groups,
    uint32_t loads_per_group,
    uint32_t load_wave_count,
    uint32_t load_wave_mask,
    uint32_t load_wave_ranks,
    uint32_t lds_pitch,
    uint32_t wmma_per_fragment,
    uint32_t schedule_policy)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x & (kWaveSize - 1);
    const uint32_t wave_in_wg = threadIdx.x / kWaveSize;
    const bool loader = wave_runs_load(
        wave_in_wg, load_wave_count, load_wave_mask);
    const uint32_t load_waves_per_wg = load_wave_count;
    const uint32_t rank = load_wave_rank(wave_in_wg, load_wave_ranks);
    const auto* load_vecs = reinterpret_cast<const u32x4_t*>(load_in);

    __shared__ __align__(16) uint32_t staged_lds[8 * 1024];
    const uint32_t lds_base =
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(staged_lds));
    const uint32_t wave_base = lds_base + wave_in_wg * kStagedWaveStrideBytes;
    const uint32_t row = lane & 15u;
    const uint32_t half = (lane >> 4) * 16u;
    const uint32_t store_addr = wave_base + row * lds_pitch + half;
    const uint32_t load_lo_addr = wave_base + row * lds_pitch;

    const auto policy = static_cast<LoadWMMASchedulePolicy>(schedule_policy);
    const bool use_clause = policy == kLoadWMMAScheduleClause;
    const bool use_setprio = policy == kLoadWMMAScheduleSetprio;
    const bool use_sleepwakeup = policy == kLoadWMMAScheduleSleepWakeup;

    if (use_setprio) {
        if (loader) {
            asm volatile("s_setprio 3" ::: "memory");
        } else {
            asm volatile("s_setprio 0" ::: "memory");
        }
    }
    if (policy == kLoadWMMAScheduleDephase) {
        const uint32_t delay = wave_in_wg * 16u;
        #pragma unroll 1
        for (uint32_t i = 0; i < delay; ++i) {
            asm volatile("s_nop 0" ::: "memory");
        }
    }

    fp16x16_t b_frag = {};
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        b_frag[i] = static_cast<uint16_t>(0x3c00u);
    }
    fp32x8_t c_frag = {};
    const u32x4_t constant_word = {
        kStagedFragmentHalfOne, kStagedFragmentHalfOne,
        kStagedFragmentHalfOne, kStagedFragmentHalfOne};

    #pragma unroll 1
    for (uint32_t group = 0; group < repeat_groups; ++group) {
        const uint32_t group_base =
            (((blockIdx.x * load_waves_per_wg) + rank) * repeat_groups + group) *
            loads_per_group * kWaveSize;

        #pragma unroll 1
        for (uint32_t load_idx = 0; load_idx < loads_per_group; ++load_idx) {
            u32x4_t loaded = constant_word;
            if (loader) {
                loaded = load_vecs[group_base + load_idx * kWaveSize + lane];
                asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
            }
            ds_store_b128(store_addr, loaded);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");

        if (use_sleepwakeup) {
            if (loader) {
                asm volatile("s_wakeup" ::: "memory");
            } else {
                asm volatile("s_sleep 16" ::: "memory");
            }
        }

        if (policy != kLoadWMMAScheduleDephase) {
            asm volatile("s_barrier" ::: "memory");
        }

        u32x4_t lo = {};
        u32x4_t hi = {};
        if (use_clause) {
            ds_load_b128_pair<true>(lo, hi, load_lo_addr);
        } else {
            ds_load_b128_pair<false>(lo, hi, load_lo_addr);
        }
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        const fp16x16_t a_frag = staged_fragment(lo, hi);
        #pragma unroll 1
        for (uint32_t w = 0; w < wmma_per_fragment; ++w) {
            c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                a_frag, b_frag, c_frag);
        }
    }

    if (use_setprio) {
        asm volatile("s_setprio 0" ::: "memory");
    }
    out[tid] = c_frag[0];
}

template <uint32_t Loads, bool UseClause>
__device__ __forceinline__ void pipe_issue_global_burst(
    u32x4_t& g0, u32x4_t& g1, u32x4_t& g2, u32x4_t& g3,
    u32x4_t& g4, u32x4_t& g5, u32x4_t& g6, u32x4_t& g7,
    const uint64_t base_ptr,
    const uint32_t voff)
{
    if constexpr (Loads == 1) {
        asm volatile(
            "global_load_b128 %0, %1, %2 offset:0\n\t"
            : "=v"(g0)
            : "v"(voff), "s"(base_ptr)
            : "memory");
    } else if constexpr (Loads == 2) {
        if constexpr (UseClause) {
            asm volatile(
                "s_clause 0x1\n\t"
                "global_load_b128 %0, %2, %3 offset:0\n\t"
                "global_load_b128 %1, %2, %3 offset:512\n\t"
                : "=v"(g0), "=v"(g1)
                : "v"(voff), "s"(base_ptr)
                : "memory");
        } else {
            asm volatile(
                "global_load_b128 %0, %2, %3 offset:0\n\t"
                "global_load_b128 %1, %2, %3 offset:512\n\t"
                : "=v"(g0), "=v"(g1)
                : "v"(voff), "s"(base_ptr)
                : "memory");
        }
    } else if constexpr (Loads == 4) {
        if constexpr (UseClause) {
            asm volatile(
                "s_clause 0x3\n\t"
                "global_load_b128 %0, %4, %5 offset:0\n\t"
                "global_load_b128 %1, %4, %5 offset:512\n\t"
                "global_load_b128 %2, %4, %5 offset:1024\n\t"
                "global_load_b128 %3, %4, %5 offset:1536\n\t"
                : "=v"(g0), "=v"(g1), "=v"(g2), "=v"(g3)
                : "v"(voff), "s"(base_ptr)
                : "memory");
        } else {
            asm volatile(
                "global_load_b128 %0, %4, %5 offset:0\n\t"
                "global_load_b128 %1, %4, %5 offset:512\n\t"
                "global_load_b128 %2, %4, %5 offset:1024\n\t"
                "global_load_b128 %3, %4, %5 offset:1536\n\t"
                : "=v"(g0), "=v"(g1), "=v"(g2), "=v"(g3)
                : "v"(voff), "s"(base_ptr)
                : "memory");
        }
    } else if constexpr (Loads == 8) {
        if constexpr (UseClause) {
            asm volatile(
                "s_clause 0x7\n\t"
                "global_load_b128 %0, %8, %9 offset:0\n\t"
                "global_load_b128 %1, %8, %9 offset:512\n\t"
                "global_load_b128 %2, %8, %9 offset:1024\n\t"
                "global_load_b128 %3, %8, %9 offset:1536\n\t"
                "global_load_b128 %4, %8, %9 offset:2048\n\t"
                "global_load_b128 %5, %8, %9 offset:2560\n\t"
                "global_load_b128 %6, %8, %9 offset:3072\n\t"
                "global_load_b128 %7, %8, %9 offset:3584\n\t"
                : "=v"(g0), "=v"(g1), "=v"(g2), "=v"(g3),
                  "=v"(g4), "=v"(g5), "=v"(g6), "=v"(g7)
                : "v"(voff), "s"(base_ptr)
                : "memory");
        } else {
            asm volatile(
                "global_load_b128 %0, %8, %9 offset:0\n\t"
                "global_load_b128 %1, %8, %9 offset:512\n\t"
                "global_load_b128 %2, %8, %9 offset:1024\n\t"
                "global_load_b128 %3, %8, %9 offset:1536\n\t"
                "global_load_b128 %4, %8, %9 offset:2048\n\t"
                "global_load_b128 %5, %8, %9 offset:2560\n\t"
                "global_load_b128 %6, %8, %9 offset:3072\n\t"
                "global_load_b128 %7, %8, %9 offset:3584\n\t"
                : "=v"(g0), "=v"(g1), "=v"(g2), "=v"(g3),
                  "=v"(g4), "=v"(g5), "=v"(g6), "=v"(g7)
                : "v"(voff), "s"(base_ptr)
                : "memory");
        }
    }
}

template <uint32_t Loads, bool UseClause, bool PartialWait>
__device__ __forceinline__ void pipe_wait_and_store_lds(
    const uint32_t dst_addr,
    const u32x4_t g0, const u32x4_t g1, const u32x4_t g2, const u32x4_t g3,
    const u32x4_t g4, const u32x4_t g5, const u32x4_t g6, const u32x4_t g7)
{
    if constexpr (Loads == 1) {
        asm volatile(
            "s_waitcnt vmcnt(0)\n\t"
            "ds_store_b128 %0, %1 offset:0\n\t"
            :: "v"(dst_addr), "v"(g0)
            : "memory");
    } else if constexpr (Loads == 2) {
        if constexpr (PartialWait) {
            asm volatile(
                "s_waitcnt vmcnt(1)\n\t"
                "ds_store_b128 %0, %1 offset:0\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "ds_store_b128 %0, %2 offset:32\n\t"
                :: "v"(dst_addr), "v"(g0), "v"(g1)
                : "memory");
        } else if constexpr (UseClause) {
            asm volatile(
                "s_waitcnt vmcnt(0)\n\t"
                "s_clause 0x1\n\t"
                "ds_store_b128 %0, %1 offset:0\n\t"
                "ds_store_b128 %0, %2 offset:32\n\t"
                :: "v"(dst_addr), "v"(g0), "v"(g1)
                : "memory");
        } else {
            asm volatile(
                "s_waitcnt vmcnt(0)\n\t"
                "ds_store_b128 %0, %1 offset:0\n\t"
                "ds_store_b128 %0, %2 offset:32\n\t"
                :: "v"(dst_addr), "v"(g0), "v"(g1)
                : "memory");
        }
    } else if constexpr (Loads == 4) {
        if constexpr (PartialWait) {
            asm volatile(
                "s_waitcnt vmcnt(3)\n\t"
                "ds_store_b128 %0, %1 offset:0\n\t"
                "s_waitcnt vmcnt(2)\n\t"
                "ds_store_b128 %0, %2 offset:32\n\t"
                "s_waitcnt vmcnt(1)\n\t"
                "ds_store_b128 %0, %3 offset:64\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "ds_store_b128 %0, %4 offset:96\n\t"
                :: "v"(dst_addr), "v"(g0), "v"(g1), "v"(g2), "v"(g3)
                : "memory");
        } else if constexpr (UseClause) {
            asm volatile(
                "s_waitcnt vmcnt(0)\n\t"
                "s_clause 0x3\n\t"
                "ds_store_b128 %0, %1 offset:0\n\t"
                "ds_store_b128 %0, %2 offset:32\n\t"
                "ds_store_b128 %0, %3 offset:64\n\t"
                "ds_store_b128 %0, %4 offset:96\n\t"
                :: "v"(dst_addr), "v"(g0), "v"(g1), "v"(g2), "v"(g3)
                : "memory");
        } else {
            asm volatile(
                "s_waitcnt vmcnt(0)\n\t"
                "ds_store_b128 %0, %1 offset:0\n\t"
                "ds_store_b128 %0, %2 offset:32\n\t"
                "ds_store_b128 %0, %3 offset:64\n\t"
                "ds_store_b128 %0, %4 offset:96\n\t"
                :: "v"(dst_addr), "v"(g0), "v"(g1), "v"(g2), "v"(g3)
                : "memory");
        }
    } else if constexpr (Loads == 8) {
        if constexpr (PartialWait) {
            asm volatile(
                "s_waitcnt vmcnt(7)\n\t"
                "ds_store_b128 %0, %1 offset:0\n\t"
                "s_waitcnt vmcnt(6)\n\t"
                "ds_store_b128 %0, %2 offset:32\n\t"
                "s_waitcnt vmcnt(5)\n\t"
                "ds_store_b128 %0, %3 offset:64\n\t"
                "s_waitcnt vmcnt(4)\n\t"
                "ds_store_b128 %0, %4 offset:96\n\t"
                "s_waitcnt vmcnt(3)\n\t"
                "ds_store_b128 %0, %5 offset:0\n\t"
                "s_waitcnt vmcnt(2)\n\t"
                "ds_store_b128 %0, %6 offset:32\n\t"
                "s_waitcnt vmcnt(1)\n\t"
                "ds_store_b128 %0, %7 offset:64\n\t"
                "s_waitcnt vmcnt(0)\n\t"
                "ds_store_b128 %0, %8 offset:96\n\t"
                :: "v"(dst_addr), "v"(g0), "v"(g1), "v"(g2), "v"(g3),
                   "v"(g4), "v"(g5), "v"(g6), "v"(g7)
                : "memory");
        } else if constexpr (UseClause) {
            asm volatile(
                "s_waitcnt vmcnt(0)\n\t"
                "s_clause 0x7\n\t"
                "ds_store_b128 %0, %1 offset:0\n\t"
                "ds_store_b128 %0, %2 offset:32\n\t"
                "ds_store_b128 %0, %3 offset:64\n\t"
                "ds_store_b128 %0, %4 offset:96\n\t"
                "ds_store_b128 %0, %5 offset:0\n\t"
                "ds_store_b128 %0, %6 offset:32\n\t"
                "ds_store_b128 %0, %7 offset:64\n\t"
                "ds_store_b128 %0, %8 offset:96\n\t"
                :: "v"(dst_addr), "v"(g0), "v"(g1), "v"(g2), "v"(g3),
                   "v"(g4), "v"(g5), "v"(g6), "v"(g7)
                : "memory");
        } else {
            asm volatile(
                "s_waitcnt vmcnt(0)\n\t"
                "ds_store_b128 %0, %1 offset:0\n\t"
                "ds_store_b128 %0, %2 offset:32\n\t"
                "ds_store_b128 %0, %3 offset:64\n\t"
                "ds_store_b128 %0, %4 offset:96\n\t"
                "ds_store_b128 %0, %5 offset:0\n\t"
                "ds_store_b128 %0, %6 offset:32\n\t"
                "ds_store_b128 %0, %7 offset:64\n\t"
                "ds_store_b128 %0, %8 offset:96\n\t"
                :: "v"(dst_addr), "v"(g0), "v"(g1), "v"(g2), "v"(g3),
                   "v"(g4), "v"(g5), "v"(g6), "v"(g7)
                : "memory");
        }
    }
}

template <uint32_t WMMACount>
__device__ __forceinline__ void pipe_run_wmmas(
    const fp16x16_t a_frag, const fp16x16_t b_frag, fp32x8_t& c0, fp32x8_t& c1)
{
    if constexpr (WMMACount == 1) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
    } else {
        #pragma unroll
        for (uint32_t w = 0; w < WMMACount; ++w) {
            if ((w & 1u) == 0u) {
                c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
            } else {
                c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
            }
        }
    }
}

template <uint32_t Loads, uint32_t WMMACount, bool UseClause, bool PartialWait>
__device__ __forceinline__ void run_pipelined_body(
    float* out,
    const uint32_t* load_in,
    uint32_t repeat_groups,
    uint32_t load_wave_count,
    uint32_t load_wave_mask,
    uint32_t load_wave_ranks,
    uint32_t lds_pitch,
    uint32_t schedule_policy,
    uint32_t ring_groups)
{
    __shared__ __align__(16) uint32_t pipe_lds[16 * 1024];
    const uint32_t lds_base =
        static_cast<uint32_t>(reinterpret_cast<uintptr_t>(pipe_lds));

    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x & (kWaveSize - 1);
    const uint32_t wave_in_wg =
        static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(threadIdx.x / kWaveSize));
    const uint32_t waves_per_wg = blockDim.x / kWaveSize;
    const uint32_t active_load_waves = load_waves_per_workgroup(
        waves_per_wg, kLoadWMMADualwaveModePipelined, load_wave_count, load_wave_mask);
    const bool loader = wave_runs_load(wave_in_wg, active_load_waves, load_wave_mask);
    const uint32_t rank = load_wave_rank(wave_in_wg, load_wave_ranks);

    const uint32_t wave_off = wave_in_wg * kPipeWaveStrideBytes;
    const uint32_t row = lane & 15u;
    const uint32_t half = (lane >> 4) * 16u;
    const uint32_t store_rel = wave_off + row * lds_pitch + half;
    const uint32_t load_lo_rel = wave_off + row * lds_pitch;

    const uint32_t store_buf0 = lds_base + store_rel;
    const uint32_t store_buf1 = store_buf0 + kPipeBufStrideBytes;
    const uint32_t load_lo_buf0 = lds_base + load_lo_rel;

    const uint32_t iter_bytes = Loads * kWaveSize * 16u;
    const uint32_t stride_groups = ring_groups != 0u ? ring_groups : (repeat_groups + 1u);
    const uint64_t wave_global_base =
        reinterpret_cast<uint64_t>(load_in) +
        static_cast<uint64_t>((blockIdx.x * active_load_waves) + rank) *
            static_cast<uint64_t>(stride_groups) * static_cast<uint64_t>(iter_bytes);
    const uint32_t ring_byte_mask =
        ring_groups != 0u ? (ring_groups * iter_bytes - 1u) : 0xFFFFFFFFu;
    const uint32_t voff = lane * 16u;

    const auto policy = static_cast<LoadWMMASchedulePolicy>(schedule_policy);
    const bool use_barrier = policy != kLoadWMMAScheduleDephase;
    const bool use_setprio = policy == kLoadWMMAScheduleSetprio;
    const bool use_sleepwakeup = policy == kLoadWMMAScheduleSleepWakeup;

    const u32x4_t constant_word = {
        kStagedFragmentHalfOne, kStagedFragmentHalfOne,
        kStagedFragmentHalfOne, kStagedFragmentHalfOne};

    // Prologue: populate both ping/pong LDS buffers so every wave (including
    // non-loader consumers on asymmetric masks) reads valid 0x3c003c00 tiles.
    ds_store_b128(store_buf0, constant_word);
    ds_store_b128(store_buf1, constant_word);
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    asm volatile("s_barrier" ::: "memory");

    if (use_setprio) {
        if (loader) {
            asm volatile("s_setprio 3" ::: "memory");
        } else {
            asm volatile("s_setprio 0" ::: "memory");
        }
    }
    if (policy == kLoadWMMAScheduleDephase) {
        const uint32_t delay = wave_in_wg * 16u;
        #pragma unroll 1
        for (uint32_t i = 0; i < delay; ++i) {
            asm volatile("s_nop 0" ::: "memory");
        }
    }

    fp16x16_t b_frag = {};
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        b_frag[i] = static_cast<uint16_t>(0x3c00u);
    }
    fp32x8_t c0 = {};
    fp32x8_t c1 = {};

    u32x4_t g0 = constant_word, g1 = constant_word, g2 = constant_word, g3 = constant_word;
    u32x4_t g4 = constant_word, g5 = constant_word, g6 = constant_word, g7 = constant_word;

    uint32_t byte_off = 0u;
    uint32_t cur_load_lo = load_lo_buf0;
    uint32_t next_store = store_buf1;
    const uint32_t xor_buf = kPipeBufStrideBytes;

    // Warm tile 0 into buf0 before entering the software-pipelined mainloop.
    if (loader) {
        pipe_issue_global_burst<Loads, UseClause>(
            g0, g1, g2, g3, g4, g5, g6, g7, wave_global_base, voff);
        pipe_wait_and_store_lds<Loads, UseClause, PartialWait>(
            store_buf0, g0, g1, g2, g3, g4, g5, g6, g7);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    }
    if (use_barrier) {
        asm volatile("s_barrier" ::: "memory");
    }

    // Software-pipelined double-buffered mainloop:
    //   1. Loaders issue next tile's global_load_b128 burst (no wait yet).
    //   2. All waves read current tile from LDS and execute W WMMAs while
    //      global loads are in flight.
    //   3. Loaders drain vmcnt and store next tile into next_buf.
    //   4. Barrier (unless dephase) and ping-pong buffer flip.
    #pragma unroll 1
    for (uint32_t group = 0; group < repeat_groups; ++group) {
        if (loader) {
            byte_off = (byte_off + iter_bytes) & ring_byte_mask;
            const uint64_t next_ptr = wave_global_base + static_cast<uint64_t>(byte_off);
            pipe_issue_global_burst<Loads, UseClause>(
                g0, g1, g2, g3, g4, g5, g6, g7, next_ptr, voff);
        }

        u32x4_t lo = {};
        u32x4_t hi = {};
        ds_load_b128_pair<UseClause>(lo, hi, cur_load_lo);
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        const fp16x16_t a_frag = staged_fragment(lo, hi);
        pipe_run_wmmas<WMMACount>(a_frag, b_frag, c0, c1);

        if (loader) {
            pipe_wait_and_store_lds<Loads, UseClause, PartialWait>(
                next_store, g0, g1, g2, g3, g4, g5, g6, g7);
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        }

        if (use_sleepwakeup) {
            if (loader) {
                asm volatile("s_wakeup" ::: "memory");
            } else {
                asm volatile("s_sleep 4" ::: "memory");
            }
        }

        if (use_barrier) {
            asm volatile("s_barrier" ::: "memory");
        }
        cur_load_lo ^= xor_buf;
        next_store ^= xor_buf;
    }

    if (use_setprio) {
        asm volatile("s_setprio 0" ::: "memory");
    }
    out[tid] = c0[0] + c1[0];
}

}  // namespace

#define DEFINE_PIPE_KERNEL(L, W, SUFFIX, USE_CLAUSE, PARTIAL_WAIT) \
    extern "C" __global__ void load_wmma_pipe_l##L##_w##W##_##SUFFIX( \
        float* out,                                                   \
        const uint32_t* load_in,                                      \
        uint32_t repeat_groups,                                       \
        uint32_t load_wave_count,                                     \
        uint32_t load_wave_mask,                                      \
        uint32_t load_wave_ranks,                                     \
        uint32_t lds_pitch,                                           \
        uint32_t schedule_policy,                                     \
        uint32_t ring_groups)                                         \
    {                                                                 \
        run_pipelined_body<L, W, USE_CLAUSE, PARTIAL_WAIT>(           \
            out, load_in, repeat_groups, load_wave_count,             \
            load_wave_mask, load_wave_ranks, lds_pitch,               \
            schedule_policy, ring_groups);                            \
    }

#define DEFINE_PIPE_FOR_L(L)                             \
    DEFINE_PIPE_KERNEL(L, 1, std, false, false)          \
    DEFINE_PIPE_KERNEL(L, 2, std, false, false)          \
    DEFINE_PIPE_KERNEL(L, 4, std, false, false)          \
    DEFINE_PIPE_KERNEL(L, 8, std, false, false)          \
    DEFINE_PIPE_KERNEL(L, 1, clause, true, false)        \
    DEFINE_PIPE_KERNEL(L, 2, clause, true, false)        \
    DEFINE_PIPE_KERNEL(L, 4, clause, true, false)        \
    DEFINE_PIPE_KERNEL(L, 8, clause, true, false)        \
    DEFINE_PIPE_KERNEL(L, 1, partial, false, true)       \
    DEFINE_PIPE_KERNEL(L, 2, partial, false, true)       \
    DEFINE_PIPE_KERNEL(L, 4, partial, false, true)       \
    DEFINE_PIPE_KERNEL(L, 8, partial, false, true)

DEFINE_PIPE_FOR_L(1)
DEFINE_PIPE_FOR_L(2)
DEFINE_PIPE_FOR_L(4)
DEFINE_PIPE_FOR_L(8)

#undef DEFINE_PIPE_FOR_L
#undef DEFINE_PIPE_KERNEL

extern "C" __global__ void load_wmma_dualwave_scheduler_kernel(
    float* out,
    const uint32_t* load_in,
    uint32_t repeat_groups,
    uint32_t mode,
    uint32_t loads_per_group,
    uint32_t load_wave_count,
    uint32_t load_wave_mask,
    uint32_t load_wave_ranks,
    uint32_t lds_pitch,
    uint32_t wmma_per_fragment,
    uint32_t schedule_policy)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x & (kWaveSize - 1);
    const uint32_t wave_in_wg = threadIdx.x / kWaveSize;
    const uint32_t waves_per_wg = blockDim.x / kWaveSize;
    const auto kernel_mode = static_cast<LoadWMMADualwaveMode>(mode);
    const uint32_t active_load_waves =
        load_waves_per_workgroup(waves_per_wg, kernel_mode, load_wave_count, load_wave_mask);

    if (kernel_mode == kLoadWMMADualwaveModeStaged) {
        run_staged_kernel(
            out,
            load_in,
            repeat_groups,
            loads_per_group,
            active_load_waves,
            load_wave_mask,
            load_wave_ranks,
            lds_pitch,
            wmma_per_fragment,
            schedule_policy);
        return;
    }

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
