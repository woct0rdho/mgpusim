#include <hip/hip_fp16.h>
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

__device__ __forceinline__ constexpr uint32_t c_row_logi_to_phys_16(uint32_t x) {
    return ((x & 7u) << 1) | ((x >> 3) & 1u);
}

}  // namespace

// ============================================================================
// Study 1: CP/SPI launch overhead, dispatch pacing, and intra-WG wave skew
// ============================================================================

extern "C" __global__ void lev_empty_kernel() {
    // Minimal s_endpgm kernel with zero kernarg traffic.
}

extern "C" __global__ void lev_wave_launch_skew_kernel(
    uint32_t* __restrict__ out,
    uint32_t spin_iters) {
    uint32_t t0 = 0;
    uint32_t hwid = 0;
    asm volatile(
        "s_getreg_b32 %0, hwreg(HW_REG_SHADER_CYCLES)\n"
        "s_getreg_b32 %1, hwreg(HW_REG_HW_ID1)\n"
        : "=s"(t0), "=s"(hwid));

    uint32_t s = spin_iters;
    if (s > 0) {
        asm volatile(
            "1:\n"
            "s_nop 15\n"
            "s_add_u32 %0, %0, -1\n"
            "s_cmp_lg_u32 %0, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+s"(s)
            :
            : "scc");
    }

    uint32_t t1 = read_shader_cycles();
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    if (lane == 0) {
        const uint32_t wave_id = tid >> 5;
        const uint32_t wg_waves = blockDim.x >> 5;
        const uint32_t gid = blockIdx.x * wg_waves + wave_id;
        out[gid * 4u + 0u] = t0;
        out[gid * 4u + 1u] = t1;
        out[gid * 4u + 2u] = hwid;
        out[gid * 4u + 3u] = (blockIdx.x << 8) | wave_id;
    }
}

// ============================================================================
// Study 2: Multi-WG WGP co-residency and s_sendmsg(MSG_DEALLOC_VGPRS)
// ============================================================================

template <uint32_t kLDSBytes>
__device__ __forceinline__ void mwg_coresidency_body(
    uint32_t* __restrict__ out,
    uint32_t repeat) {
    __shared__ __align__(16) uint32_t sh[kLDSBytes / 4u];

    const uint32_t t0 = read_shader_cycles();
    const uint32_t hwid = read_hw_id1();
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave_id = tid >> 5;
    const uint32_t wg_waves = blockDim.x >> 5;

    using fp16x16 = __fp16 __attribute__((ext_vector_type(16)));
    using fp32x8 = float __attribute__((ext_vector_type(8)));

    fp16x16 frag_a;
    fp16x16 frag_b;
    const __fp16 aval = static_cast<__fp16>(0.5f);
    const __fp16 bval = static_cast<__fp16>(0.25f);
    for (int i = 0; i < 16; ++i) {
        frag_a[i] = aval;
        frag_b[i] = bval;
    }
    fp32x8 c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    fp32x8 c1 = {0, 0, 0, 0, 0, 0, 0, 0};

    // Each wave uses 512 B (128 u32) inside the WG's LDS allocation:
    // 32 lanes * 16 B (uint4) = 512 B, conflict-free across 32 banks.
    const uint32_t wave_base = wave_id * 128u;
    const uint32_t peer_base = ((wave_id + 1u) & (wg_waves - 1u)) * 128u;
    const uint32_t st_idx = wave_base + lane * 4u;
    const uint32_t ld_idx = peer_base + lane * 4u;

    uint32_t acc_xor = 0;
    for (uint32_t it = 0; it < repeat; ++it) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(frag_a, frag_b, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(frag_a, frag_b, c1);
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(frag_a, frag_b, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(frag_a, frag_b, c1);

        uint4 sv;
        sv.x = __float_as_uint(c0[0]);
        sv.y = __float_as_uint(c0[1]);
        sv.z = __float_as_uint(c1[0]);
        sv.w = __float_as_uint(c1[1]);
        *reinterpret_cast<uint4*>(&sh[st_idx]) = sv;
        __syncthreads();

        uint4 lv = *reinterpret_cast<const uint4*>(&sh[ld_idx]);
        acc_xor ^= (lv.x + lv.y + lv.z + lv.w);
        __syncthreads();
    }

    const uint32_t t1 = read_shader_cycles();
    if (lane == 0) {
        const uint32_t gid = blockIdx.x * wg_waves + wave_id;
        out[gid * 4u + 0u] = t0;
        out[gid * 4u + 1u] = t1;
        out[gid * 4u + 2u] = hwid;
        out[gid * 4u + 3u] = acc_xor ^ __float_as_uint(c0[0] + c1[0]);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void lev_mwg_lds16_kernel(
    uint32_t* __restrict__ out,
    uint32_t repeat) {
    mwg_coresidency_body<16384u>(out, repeat);
}

extern "C" __global__ __launch_bounds__(128, 4) void lev_mwg_lds32_kernel(
    uint32_t* __restrict__ out,
    uint32_t repeat) {
    mwg_coresidency_body<32768u>(out, repeat);
}

extern "C" __global__ __launch_bounds__(128, 2) void lev_mwg_lds48_kernel(
    uint32_t* __restrict__ out,
    uint32_t repeat) {
    mwg_coresidency_body<49152u>(out, repeat);
}

extern "C" __global__ __launch_bounds__(128, 2) void lev_mwg_lds64_kernel(
    uint32_t* __restrict__ out,
    uint32_t repeat) {
    mwg_coresidency_body<65536u>(out, repeat);
}

// High-VGPR store-drain kernels to isolate s_sendmsg(MSG_DEALLOC_VGPRS).
// With wg=512 (16 waves = 4 waves/SIMD) and >=216 VGPRs/wave (clobbering v215),
// 1 WG uses 4*216 = 864 VGPRs/SIMD <= 1536, while 2 WGs need 1728 > 1536.
// Both kDealloc=false and kDealloc=true emit identical ISA except that the
// final instruction before s_endpgm is `s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)`
// vs `s_nop 0`.
template <bool kDealloc, bool kTouchV215, uint32_t kLDSBytes>
__device__ __forceinline__ void dealloc_vgprs_body(
    uint32_t* __restrict__ dst,
    uint32_t* __restrict__ meta,
    uint32_t n_stores,
    uint32_t stride_u32) {
    uint32_t lds_sink = 0;
    if constexpr (kLDSBytes > 0) {
        __shared__ __align__(16) uint32_t sh[kLDSBytes / 4u];
        sh[threadIdx.x] = threadIdx.x;
        __syncthreads();
        lds_sink = sh[threadIdx.x ^ 1u];
    }

    const uint32_t t0 = read_shader_cycles();
    const uint32_t hwid = read_hw_id1();
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave_id = tid >> 5;
    const uint32_t wg_waves = blockDim.x >> 5;
    const uint32_t gid = blockIdx.x * wg_waves + wave_id;

    // Force high VGPR allocation (192 or 216 VGPRs/wave) without touching scratch.
    if constexpr (kTouchV215) {
        asm volatile("v_mov_b32 v215, %0\n" : : "v"(lds_sink) : "v215");
    } else {
        asm volatile("v_mov_b32 v191, %0\n" : : "v"(lds_sink) : "v191");
    }

    // Store entry metadata early (will be confirmed before/with drain).
    if (lane == 0) {
        meta[gid * 4u + 0u] = t0;
        meta[gid * 4u + 2u] = hwid;
        meta[gid * 4u + 3u] = (blockIdx.x << 8) | wave_id;
    }

    // Prepare 128-bit payload and destination byte pointer for this lane.
    uint64_t addr = reinterpret_cast<uint64_t>(
        dst + static_cast<uint64_t>(gid) * stride_u32 + lane * 4u);
    uint32_t val = (gid << 8) ^ lane ^ 0x5a3c0000u ^ lds_sink;

    // Issue n_stores back-to-back global_store_b128 (each writes 512 B across
    // 32 lanes = 4 cache lines) without waiting for vscnt(0), record t_pre_end,
    // and then immediately either deallocate VGPRs or nop before s_endpgm.
    uint32_t addr_lo = static_cast<uint32_t>(addr & 0xffffffffull);
    uint32_t addr_hi = static_cast<uint32_t>(addr >> 32);
    uint32_t cnt = n_stores;
    uint32_t t_pre = 0;
    uint64_t meta_t1_addr = reinterpret_cast<uint64_t>(&meta[gid * 4u + 1u]);
    uint32_t is_lane0 = (lane == 0) ? 1u : 0u;
    if constexpr (kDealloc) {
        asm volatile(
            "v_mov_b32 v14, %0\n"
            "v_mov_b32 v15, %1\n"
            "v_mov_b32 v16, %3\n"
            "v_add_nc_u32 v17, 1, %3\n"
            "v_add_nc_u32 v18, 2, %3\n"
            "v_add_nc_u32 v19, 3, %3\n"
            "1:\n"
            "global_store_b128 v[14:15], v[16:19], off\n"
            "v_add_co_u32 v14, vcc_lo, v14, 512\n"
            "s_delay_alu instid0(VALU_DEP_1)\n"
            "v_add_co_ci_u32 v15, vcc_lo, v15, 0, vcc_lo\n"
            "s_add_u32 %2, %2, -1\n"
            "s_cmp_lg_u32 %2, 0\n"
            "s_cbranch_scc1 1b\n"
            "s_getreg_b32 %4, hwreg(HW_REG_SHADER_CYCLES)\n"
            "v_cmp_ne_u32 vcc_lo, 0, %6\n"
            "s_and_saveexec_b32 s30, vcc_lo\n"
            "v_mov_b32 v20, %4\n"
            "global_store_b32 %5, v20, off\n"
            "s_mov_b32 exec_lo, s30\n"
            "s_nop 0\n"
            "s_sendmsg sendmsg(MSG_DEALLOC_VGPRS)\n"
            "s_endpgm\n"
            : "+v"(addr_lo), "+v"(addr_hi), "+s"(cnt), "+v"(val), "=s"(t_pre)
            : "v"(meta_t1_addr), "v"(is_lane0)
            : "v14", "v15", "v16", "v17", "v18", "v19", "v20", "s30", "vcc", "scc", "memory");
    } else {
        asm volatile(
            "v_mov_b32 v14, %0\n"
            "v_mov_b32 v15, %1\n"
            "v_mov_b32 v16, %3\n"
            "v_add_nc_u32 v17, 1, %3\n"
            "v_add_nc_u32 v18, 2, %3\n"
            "v_add_nc_u32 v19, 3, %3\n"
            "1:\n"
            "global_store_b128 v[14:15], v[16:19], off\n"
            "v_add_co_u32 v14, vcc_lo, v14, 512\n"
            "s_delay_alu instid0(VALU_DEP_1)\n"
            "v_add_co_ci_u32 v15, vcc_lo, v15, 0, vcc_lo\n"
            "s_add_u32 %2, %2, -1\n"
            "s_cmp_lg_u32 %2, 0\n"
            "s_cbranch_scc1 1b\n"
            "s_getreg_b32 %4, hwreg(HW_REG_SHADER_CYCLES)\n"
            "v_cmp_ne_u32 vcc_lo, 0, %6\n"
            "s_and_saveexec_b32 s30, vcc_lo\n"
            "v_mov_b32 v20, %4\n"
            "global_store_b32 %5, v20, off\n"
            "s_mov_b32 exec_lo, s30\n"
            "s_nop 0\n"
            "s_nop 0\n"
            "s_endpgm\n"
            : "+v"(addr_lo), "+v"(addr_hi), "+s"(cnt), "+v"(val), "=s"(t_pre)
            : "v"(meta_t1_addr), "v"(is_lane0)
            : "v14", "v15", "v16", "v17", "v18", "v19", "v20", "s30", "vcc", "scc", "memory");
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void lev_dealloc_off_kernel(
    uint32_t* __restrict__ dst,
    uint32_t* __restrict__ meta,
    uint32_t n_stores,
    uint32_t stride_u32) {
    dealloc_vgprs_body<false, true, 0u>(dst, meta, n_stores, stride_u32);
}

extern "C" __global__ __launch_bounds__(512, 1) void lev_dealloc_on_kernel(
    uint32_t* __restrict__ dst,
    uint32_t* __restrict__ meta,
    uint32_t n_stores,
    uint32_t stride_u32) {
    dealloc_vgprs_body<true, true, 0u>(dst, meta, n_stores, stride_u32);
}

// Control at 192 VGPRs/wave (4*192 = 768 VGPRs/SIMD -> 2 WGs fit per WGP on 1536 VGPRs).
extern "C" __global__ __launch_bounds__(512, 1) void lev_dealloc_v192_off_kernel(
    uint32_t* __restrict__ dst,
    uint32_t* __restrict__ meta,
    uint32_t n_stores,
    uint32_t stride_u32) {
    dealloc_vgprs_body<false, false, 0u>(dst, meta, n_stores, stride_u32);
}

extern "C" __global__ __launch_bounds__(512, 1) void lev_dealloc_lds32_off_kernel(
    uint32_t* __restrict__ dst,
    uint32_t* __restrict__ meta,
    uint32_t n_stores,
    uint32_t stride_u32) {
    dealloc_vgprs_body<false, true, 32768u>(dst, meta, n_stores, stride_u32);
}

extern "C" __global__ __launch_bounds__(512, 1) void lev_dealloc_lds32_on_kernel(
    uint32_t* __restrict__ dst,
    uint32_t* __restrict__ meta,
    uint32_t n_stores,
    uint32_t stride_u32) {
    dealloc_vgprs_body<true, true, 32768u>(dst, meta, n_stores, stride_u32);
}

// ============================================================================
// Study 3: Epilogue ds_store_b16 / ds_store_b16_d16_hi & C-shuffle LDS timing
// ============================================================================

__device__ __forceinline__ uint32_t b16_addr_for_mode(
    uint32_t wave_id, uint32_t lane, uint32_t addr_mode) {
    // Give each wave a 4 KiB private LDS region (8 waves * 4 KiB = 32 KiB).
    const uint32_t base = wave_id * 4096u;
    switch (addr_mode) {
        case 0: return base + lane * 4u;               // 32 distinct banks, even halfword (%4 == 0)
        case 1: return base + lane * 4u + 2u;          // 32 distinct banks, odd halfword (%4 == 2)
        case 2: return base + lane * 2u;               // unit-stride 2B: pairs hit same 32b bank word (lo+hi)
        case 3: return base + (lane >> 1) * 4u;        // pairs hit exact same 16b halfword
        case 4: return base + lane * 128u;             // 32-way bank conflict (distinct words, bank 0)
        case 5: return base + lane * 4u + 1u;          // unaligned odd byte within 1 dword (%4 == 1)
        case 6: return base + lane * 4u + 3u;          // unaligned odd byte crossing 2 dwords (%4 == 3)
        default: return base + lane * 4u;
    }
}

template <bool kHi, bool kBurst>
__device__ __forceinline__ void ds_store_b16_body(
    uint32_t* __restrict__ out,
    uint32_t repeat,
    uint32_t mask,
    uint32_t addr_mode) {
    __shared__ __align__(16) uint8_t sh[32768];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave_id = tid >> 5;
    const uint32_t base = wave_id * 4096u;

    // Zero this wave's 4 KiB slice so final readback checksum is deterministic.
    for (uint32_t off = lane * 4u; off < 4096u; off += 128u) {
        *reinterpret_cast<uint32_t*>(&sh[base + off]) = 0u;
    }
    __syncthreads();

    if (((mask >> wave_id) & 1u) == 0u) {
        return;
    }

    const uint32_t addr = b16_addr_for_mode(wave_id, lane, addr_mode);
    const uint32_t lo16 = (0x1200u + (wave_id << 5) + lane) & 0xffffu;
    const uint32_t hi16 = (0x3400u + (wave_id << 5) + lane) & 0xffffu;
    uint32_t data = lo16 | (hi16 << 16);

    const uint32_t t0 = read_shader_cycles();
    uint32_t cnt = repeat;
    if constexpr (!kBurst) {
        if constexpr (!kHi) {
            asm volatile(
                "1:\n"
                "ds_store_b16 %1, %2\n"
                "s_waitcnt lgkmcnt(0)\n"
                "s_add_u32 %0, %0, -1\n"
                "s_cmp_lg_u32 %0, 0\n"
                "s_cbranch_scc1 1b\n"
                : "+s"(cnt)
                : "v"(addr), "v"(data)
                : "scc", "memory");
        } else {
            asm volatile(
                "1:\n"
                "ds_store_b16_d16_hi %1, %2\n"
                "s_waitcnt lgkmcnt(0)\n"
                "s_add_u32 %0, %0, -1\n"
                "s_cmp_lg_u32 %0, 0\n"
                "s_cbranch_scc1 1b\n"
                : "+s"(cnt)
                : "v"(addr), "v"(data)
                : "scc", "memory");
        }
    } else {
        if constexpr (!kHi) {
            asm volatile(
                "1:\n"
                "ds_store_b16 %1, %2\n"
                "ds_store_b16 %1, %2\n"
                "ds_store_b16 %1, %2\n"
                "ds_store_b16 %1, %2\n"
                "ds_store_b16 %1, %2\n"
                "ds_store_b16 %1, %2\n"
                "ds_store_b16 %1, %2\n"
                "ds_store_b16 %1, %2\n"
                "ds_store_b16 %1, %2\n"
                "ds_store_b16 %1, %2\n"
                "ds_store_b16 %1, %2\n"
                "ds_store_b16 %1, %2\n"
                "ds_store_b16 %1, %2\n"
                "ds_store_b16 %1, %2\n"
                "ds_store_b16 %1, %2\n"
                "ds_store_b16 %1, %2\n"
                "s_add_u32 %0, %0, -1\n"
                "s_cmp_lg_u32 %0, 0\n"
                "s_cbranch_scc1 1b\n"
                "s_waitcnt lgkmcnt(0)\n"
                : "+s"(cnt)
                : "v"(addr), "v"(data)
                : "scc", "memory");
        } else {
            asm volatile(
                "1:\n"
                "ds_store_b16_d16_hi %1, %2\n"
                "ds_store_b16_d16_hi %1, %2\n"
                "ds_store_b16_d16_hi %1, %2\n"
                "ds_store_b16_d16_hi %1, %2\n"
                "ds_store_b16_d16_hi %1, %2\n"
                "ds_store_b16_d16_hi %1, %2\n"
                "ds_store_b16_d16_hi %1, %2\n"
                "ds_store_b16_d16_hi %1, %2\n"
                "ds_store_b16_d16_hi %1, %2\n"
                "ds_store_b16_d16_hi %1, %2\n"
                "ds_store_b16_d16_hi %1, %2\n"
                "ds_store_b16_d16_hi %1, %2\n"
                "ds_store_b16_d16_hi %1, %2\n"
                "ds_store_b16_d16_hi %1, %2\n"
                "ds_store_b16_d16_hi %1, %2\n"
                "ds_store_b16_d16_hi %1, %2\n"
                "s_add_u32 %0, %0, -1\n"
                "s_cmp_lg_u32 %0, 0\n"
                "s_cbranch_scc1 1b\n"
                "s_waitcnt lgkmcnt(0)\n"
                : "+s"(cnt)
                : "v"(addr), "v"(data)
                : "scc", "memory");
        }
    }
    const uint32_t t1 = read_shader_cycles();

    // Deterministic lane-0 readback checksum over this wave's 4 KiB LDS slice
    // (avoids DPP/permlane instructions outside the probe's timing scope).
    if (lane == 0) {
        uint32_t sum = 0;
        for (uint32_t off = 0u; off < 4096u; off += 4u) {
            sum ^= *reinterpret_cast<uint32_t*>(&sh[base + off]);
        }
        out[wave_id * 4u + 0u] = t1 - t0;
        out[wave_id * 4u + 1u] = sum;
        out[wave_id * 4u + 2u] = read_hw_id1();
        out[wave_id * 4u + 3u] = wave_id;
    }
}

extern "C" __global__ void lev_ds_store_b16_lat_kernel(
    uint32_t* __restrict__ out,
    uint32_t repeat,
    uint32_t mask,
    uint32_t addr_mode) {
    ds_store_b16_body<false, false>(out, repeat, mask, addr_mode);
}

extern "C" __global__ void lev_ds_store_b16_hi_lat_kernel(
    uint32_t* __restrict__ out,
    uint32_t repeat,
    uint32_t mask,
    uint32_t addr_mode) {
    ds_store_b16_body<true, false>(out, repeat, mask, addr_mode);
}

extern "C" __global__ void lev_ds_store_b16_burst_kernel(
    uint32_t* __restrict__ out,
    uint32_t repeat,
    uint32_t mask,
    uint32_t addr_mode) {
    ds_store_b16_body<false, true>(out, repeat, mask, addr_mode);
}

extern "C" __global__ void lev_ds_store_b16_hi_burst_kernel(
    uint32_t* __restrict__ out,
    uint32_t repeat,
    uint32_t mask,
    uint32_t addr_mode) {
    ds_store_b16_body<true, true>(out, repeat, mask, addr_mode);
}

// Exact Feather mm_fp16 C-shuffle epilogue kernel (16x16 FP16 tile per wave).
// mode 0: 8x v_cvt_f16_f32 + 8x ds_store_b16 -> wait lgkm(0) -> ds_load_b128 -> wait lgkm(0)
// mode 1: 4x (v_cvt_f16_f32 lo/hi + ds_store_b16 + ds_store_b16_d16_hi) -> wait -> ds_load_b128 -> wait -> 4x v_pk_add_f16
// mode 2: 4x (v_cvt_pk_rtz_f16_f32 + ds_store_b16 + ds_store_b16_d16_hi) -> wait -> ds_load_b128 -> wait
extern "C" __global__ void lev_cshuffle_lds_kernel(
    uint32_t* __restrict__ out,
    uint32_t repeat,
    uint32_t mask,
    uint32_t mode) {
    __shared__ __align__(16) uint16_t sh_c[8][16][16];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave_id = tid >> 5;
    // Initialize this wave's 512 B LDS tile before mask exit so sh_c stays
    // allocated (4096 B) and __syncthreads() is uniform across the workgroup.
    for (uint32_t i = lane; i < 256u; i += 32u) {
        sh_c[wave_id][i >> 4][i & 15u] = 0u;
    }
    __syncthreads();
    if (((mask >> wave_id) & 1u) == 0u) {
        return;
    }

    const uint32_t base_b = wave_id * 512u;
    const uint32_t subgroup = lane >> 4;
    const uint32_t col = lane & 15u;
    // Exact Feather c_row_logi_to_phys_16 offsets for acc_idx = 0..7.
    uint32_t st_addr[8];
    for (uint32_t a = 0; a < 8u; ++a) {
        uint32_t row_phys = c_row_logi_to_phys_16(a * 2u + subgroup);
        st_addr[a] = base_b + (row_phys * 16u + col) * 2u;
    }
    const uint32_t read_row = lane >> 1;
    const uint32_t read_row_phys = c_row_logi_to_phys_16(read_row);
    const uint32_t read_col_base = (lane & 1u) * 8u;
    const uint32_t ld_addr = base_b + (read_row_phys * 16u + read_col_base) * 2u;

    float f0 = 1.0f + 0.03125f * static_cast<float>(lane);
    float f1 = 2.0f + 0.03125f * static_cast<float>(lane);
    float f2 = 3.0f + 0.03125f * static_cast<float>(lane);
    float f3 = 4.0f + 0.03125f * static_cast<float>(lane);
    float f4 = 5.0f + 0.03125f * static_cast<float>(lane);
    float f5 = 6.0f + 0.03125f * static_cast<float>(lane);
    float f6 = 7.0f + 0.03125f * static_cast<float>(lane);
    float f7 = 8.0f + 0.03125f * static_cast<float>(lane);

    uint32_t bias_pk = 0x38003800u;  // {0.5h, 0.5h}
    uint32_t sink0 = 0, sink1 = 0, sink2 = 0, sink3 = 0;
    const uint32_t t0 = read_shader_cycles();
    uint32_t cnt = repeat;

    if (mode == 0u) {
        // Unpacked: 8x v_cvt_f16_f32 + 8x ds_store_b16 + ds_load_b128
        uint32_t a0 = st_addr[0], a1 = st_addr[1], a2 = st_addr[2], a3 = st_addr[3];
        uint32_t a4 = st_addr[4], a5 = st_addr[5], a6 = st_addr[6], a7 = st_addr[7];
        asm volatile(
            "1:\n"
            "v_cvt_f16_f32 v32, %5\n"
            "v_cvt_f16_f32 v33, %6\n"
            "v_cvt_f16_f32 v34, %7\n"
            "v_cvt_f16_f32 v35, %8\n"
            "v_cvt_f16_f32 v36, %9\n"
            "v_cvt_f16_f32 v37, %10\n"
            "v_cvt_f16_f32 v38, %11\n"
            "v_cvt_f16_f32 v39, %12\n"
            "ds_store_b16 %13, v32\n"
            "ds_store_b16 %14, v33\n"
            "ds_store_b16 %15, v34\n"
            "ds_store_b16 %16, v35\n"
            "ds_store_b16 %17, v36\n"
            "ds_store_b16 %18, v37\n"
            "ds_store_b16 %19, v38\n"
            "ds_store_b16 %20, v39\n"
            "s_waitcnt lgkmcnt(0)\n"
            "ds_load_b128 v[40:43], %21\n"
            "s_waitcnt lgkmcnt(0)\n"
            "v_xor_b32 %1, %1, v40\n"
            "v_xor_b32 %2, %2, v41\n"
            "v_xor_b32 %3, %3, v42\n"
            "v_xor_b32 %4, %4, v43\n"
            "s_add_u32 %0, %0, -1\n"
            "s_cmp_lg_u32 %0, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+s"(cnt), "+v"(sink0), "+v"(sink1), "+v"(sink2), "+v"(sink3)
            : "v"(f0), "v"(f1), "v"(f2), "v"(f3),
              "v"(f4), "v"(f5), "v"(f6), "v"(f7),
              "v"(a0), "v"(a1), "v"(a2), "v"(a3),
              "v"(a4), "v"(a5), "v"(a6), "v"(a7),
              "v"(ld_addr)
            : "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39",
              "v40", "v41", "v42", "v43", "scc", "memory");
    } else if (mode == 1u) {
        // Packed True16 + ds_store_b16 / d16_hi + ds_load_b128 + v_pk_add_f16 bias
        uint32_t a0 = st_addr[0], a1 = st_addr[1], a2 = st_addr[2], a3 = st_addr[3];
        uint32_t a4 = st_addr[4], a5 = st_addr[5], a6 = st_addr[6], a7 = st_addr[7];
        asm volatile(
            "1:\n"
            "v_cvt_f16_f32 v32.l, %5\n"
            "v_cvt_f16_f32 v33.l, %7\n"
            "v_cvt_f16_f32 v34.l, %9\n"
            "v_cvt_f16_f32 v35.l, %11\n"
            "v_cvt_f16_f32 v32.h, %6\n"
            "v_cvt_f16_f32 v33.h, %8\n"
            "v_cvt_f16_f32 v34.h, %10\n"
            "v_cvt_f16_f32 v35.h, %12\n"
            "ds_store_b16 %13, v32\n"
            "ds_store_b16_d16_hi %14, v32\n"
            "ds_store_b16 %15, v33\n"
            "ds_store_b16_d16_hi %16, v33\n"
            "ds_store_b16 %17, v34\n"
            "ds_store_b16_d16_hi %18, v34\n"
            "ds_store_b16 %19, v35\n"
            "ds_store_b16_d16_hi %20, v35\n"
            "s_waitcnt lgkmcnt(0)\n"
            "ds_load_b128 v[40:43], %21\n"
            "s_waitcnt lgkmcnt(0)\n"
            "v_pk_add_f16 v40, v40, %22\n"
            "v_pk_add_f16 v41, v41, %22\n"
            "v_pk_add_f16 v42, v42, %22\n"
            "v_pk_add_f16 v43, v43, %22\n"
            "v_xor_b32 %1, %1, v40\n"
            "v_xor_b32 %2, %2, v41\n"
            "v_xor_b32 %3, %3, v42\n"
            "v_xor_b32 %4, %4, v43\n"
            "s_add_u32 %0, %0, -1\n"
            "s_cmp_lg_u32 %0, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+s"(cnt), "+v"(sink0), "+v"(sink1), "+v"(sink2), "+v"(sink3)
            : "v"(f0), "v"(f1), "v"(f2), "v"(f3),
              "v"(f4), "v"(f5), "v"(f6), "v"(f7),
              "v"(a0), "v"(a1), "v"(a2), "v"(a3),
              "v"(a4), "v"(a5), "v"(a6), "v"(a7),
              "v"(ld_addr), "v"(bias_pk)
            : "v32", "v33", "v34", "v35",
              "v40", "v41", "v42", "v43", "scc", "memory");
    } else {
        // v_cvt_pk_rtz_f16_f32 + ds_store_b16 / d16_hi + ds_load_b128
        uint32_t a0 = st_addr[0], a1 = st_addr[1], a2 = st_addr[2], a3 = st_addr[3];
        uint32_t a4 = st_addr[4], a5 = st_addr[5], a6 = st_addr[6], a7 = st_addr[7];
        asm volatile(
            "1:\n"
            "v_cvt_pk_rtz_f16_f32 v32, %5, %6\n"
            "v_cvt_pk_rtz_f16_f32 v33, %7, %8\n"
            "v_cvt_pk_rtz_f16_f32 v34, %9, %10\n"
            "v_cvt_pk_rtz_f16_f32 v35, %11, %12\n"
            "ds_store_b16 %13, v32\n"
            "ds_store_b16_d16_hi %14, v32\n"
            "ds_store_b16 %15, v33\n"
            "ds_store_b16_d16_hi %16, v33\n"
            "ds_store_b16 %17, v34\n"
            "ds_store_b16_d16_hi %18, v34\n"
            "ds_store_b16 %19, v35\n"
            "ds_store_b16_d16_hi %20, v35\n"
            "s_waitcnt lgkmcnt(0)\n"
            "ds_load_b128 v[40:43], %21\n"
            "s_waitcnt lgkmcnt(0)\n"
            "v_xor_b32 %1, %1, v40\n"
            "v_xor_b32 %2, %2, v41\n"
            "v_xor_b32 %3, %3, v42\n"
            "v_xor_b32 %4, %4, v43\n"
            "s_add_u32 %0, %0, -1\n"
            "s_cmp_lg_u32 %0, 0\n"
            "s_cbranch_scc1 1b\n"
            : "+s"(cnt), "+v"(sink0), "+v"(sink1), "+v"(sink2), "+v"(sink3)
            : "v"(f0), "v"(f1), "v"(f2), "v"(f3),
              "v"(f4), "v"(f5), "v"(f6), "v"(f7),
              "v"(a0), "v"(a1), "v"(a2), "v"(a3),
              "v"(a4), "v"(a5), "v"(a6), "v"(a7),
              "v"(ld_addr)
            : "v32", "v33", "v34", "v35",
              "v40", "v41", "v42", "v43", "scc", "memory");
    }

    const uint32_t t1 = read_shader_cycles();
    uint32_t chk = sink0 ^ sink1 ^ sink2 ^ sink3 ^
                   static_cast<uint32_t>(sh_c[wave_id][0][lane & 15u]);
    if (lane == 0) {
        out[wave_id * 4u + 0u] = t1 - t0;
        out[wave_id * 4u + 1u] = chk;
        out[wave_id * 4u + 2u] = read_hw_id1();
        out[wave_id * 4u + 3u] = wave_id;
    }
}

// ============================================================================
// Study 4: Hot mm_fp16 VALU rates, TRANS32 s_delay_alu, VOP3b SGPR carry,
//          and controlled WMMA A/B/C VGPR bank matrix
// ============================================================================

#define VALU_LOOP(BODY) \
    asm volatile( \
        "1:\n" \
        BODY \
        "s_add_u32 %0, %0, -1\n" \
        "s_cmp_lg_u32 %0, 0\n" \
        "s_cbranch_scc1 1b\n" \
        : "+s"(cnt) \
        : \
        : "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", \
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", \
          "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", \
          "s20", "s21", "s22", "s23", "vcc", "scc")

extern "C" __global__ void lev_valu_rate_kernel(
    uint32_t* __restrict__ out,
    uint32_t repeat,
    uint32_t mask,
    uint32_t op_mode) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave_id = tid >> 5;
    if (((mask >> wave_id) & 1u) == 0u) {
        return;
    }

    // Initialize fixed VGPRs v16..v39 deterministically so all ops have clean
    // finite inputs (avoiding NaN/denorm/inf on rcp/exp/fp16).
    const float init_f = 1.0f + 0.015625f * static_cast<float>(lane);
    const uint32_t init_u = __float_as_uint(init_f);
    const uint32_t init_pk = 0x38003800u;  // {0.5h, 0.5h}
    const uint32_t init_small = 0x3a000000u + (lane << 12);  // small positive float for exp/rcp
    asm volatile(
        "v_mov_b32 v16, %0\n" "v_mov_b32 v17, %0\n" "v_mov_b32 v18, %0\n" "v_mov_b32 v19, %0\n"
        "v_mov_b32 v20, %0\n" "v_mov_b32 v21, %0\n" "v_mov_b32 v22, %0\n" "v_mov_b32 v23, %0\n"
        "v_mov_b32 v24, %1\n" "v_mov_b32 v25, %1\n" "v_mov_b32 v26, %1\n" "v_mov_b32 v27, %1\n"
        "v_mov_b32 v28, %1\n" "v_mov_b32 v29, %1\n" "v_mov_b32 v30, %1\n" "v_mov_b32 v31, %1\n"
        "v_mov_b32 v32, %2\n" "v_mov_b32 v33, %2\n" "v_mov_b32 v34, %2\n" "v_mov_b32 v35, %2\n"
        "v_mov_b32 v36, %2\n" "v_mov_b32 v37, %2\n" "v_mov_b32 v38, %2\n" "v_mov_b32 v39, %2\n"
        : : "v"(init_u), "v"(init_pk), "v"(init_small)
        : "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
          "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39");

    const uint32_t t0 = read_shader_cycles();
    uint32_t cnt = repeat;

    switch (op_mode) {
        case 0: // v_add_f32 indep (8 ops/iter)
            VALU_LOOP(
                "v_add_f32 v16, v16, 0.5\n" "v_add_f32 v17, v17, 0.5\n"
                "v_add_f32 v18, v18, 0.5\n" "v_add_f32 v19, v19, 0.5\n"
                "v_add_f32 v20, v20, 0.5\n" "v_add_f32 v21, v21, 0.5\n"
                "v_add_f32 v22, v22, 0.5\n" "v_add_f32 v23, v23, 0.5\n");
            break;
        case 1: // v_add_f32 dep chain, no delay_alu (8 ops/iter)
            VALU_LOOP(
                "v_add_f32 v16, v16, 0.5\n" "v_add_f32 v16, v16, 0.5\n"
                "v_add_f32 v16, v16, 0.5\n" "v_add_f32 v16, v16, 0.5\n"
                "v_add_f32 v16, v16, 0.5\n" "v_add_f32 v16, v16, 0.5\n"
                "v_add_f32 v16, v16, 0.5\n" "v_add_f32 v16, v16, 0.5\n");
            break;
        case 2: // v_add_f32 dep chain + VALU_DEP_1 (8 ops/iter)
            VALU_LOOP(
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_add_f32 v16, v16, 0.5\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_add_f32 v16, v16, 0.5\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_add_f32 v16, v16, 0.5\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_add_f32 v16, v16, 0.5\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_add_f32 v16, v16, 0.5\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_add_f32 v16, v16, 0.5\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_add_f32 v16, v16, 0.5\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_add_f32 v16, v16, 0.5\n");
            break;
        case 3: // v_cvt_f16_f32 indep (8 ops/iter)
            VALU_LOOP(
                "v_cvt_f16_f32 v24.l, v16\n" "v_cvt_f16_f32 v25.l, v17\n"
                "v_cvt_f16_f32 v26.l, v18\n" "v_cvt_f16_f32 v27.l, v19\n"
                "v_cvt_f16_f32 v28.l, v20\n" "v_cvt_f16_f32 v29.l, v21\n"
                "v_cvt_f16_f32 v30.l, v22\n" "v_cvt_f16_f32 v31.l, v23\n");
            break;
        case 4: // v_cvt_f16_f32 -> v_cvt_f32_f16 dep chain, no delay_alu (8 ops/iter)
            VALU_LOOP(
                "v_cvt_f16_f32 v24.l, v16\n" "v_cvt_f32_f16 v16, v24.l\n"
                "v_cvt_f16_f32 v24.l, v16\n" "v_cvt_f32_f16 v16, v24.l\n"
                "v_cvt_f16_f32 v24.l, v16\n" "v_cvt_f32_f16 v16, v24.l\n"
                "v_cvt_f16_f32 v24.l, v16\n" "v_cvt_f32_f16 v16, v24.l\n");
            break;
        case 5: // v_cvt_f16_f32 -> v_cvt_f32_f16 dep chain + VALU_DEP_1 (8 ops/iter)
            VALU_LOOP(
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_cvt_f16_f32 v24.l, v16\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_cvt_f32_f16 v16, v24.l\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_cvt_f16_f32 v24.l, v16\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_cvt_f32_f16 v16, v24.l\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_cvt_f16_f32 v24.l, v16\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_cvt_f32_f16 v16, v24.l\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_cvt_f16_f32 v24.l, v16\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_cvt_f32_f16 v16, v24.l\n");
            break;
        case 6: // v_cvt_pk_rtz_f16_f32 indep (8 ops/iter)
            VALU_LOOP(
                "v_cvt_pk_rtz_f16_f32 v24, v16, v17\n" "v_cvt_pk_rtz_f16_f32 v25, v17, v18\n"
                "v_cvt_pk_rtz_f16_f32 v26, v18, v19\n" "v_cvt_pk_rtz_f16_f32 v27, v19, v20\n"
                "v_cvt_pk_rtz_f16_f32 v28, v20, v21\n" "v_cvt_pk_rtz_f16_f32 v29, v21, v22\n"
                "v_cvt_pk_rtz_f16_f32 v30, v22, v23\n" "v_cvt_pk_rtz_f16_f32 v31, v23, v16\n");
            break;
        case 7: // v_cvt_pk_rtz_f16_f32 -> v_pk_add_f16 dep chain, no delay_alu (8 ops/iter)
            VALU_LOOP(
                "v_cvt_pk_rtz_f16_f32 v24, v16, v17\n" "v_pk_add_f16 v24, v24, v25\n"
                "v_cvt_pk_rtz_f16_f32 v24, v16, v17\n" "v_pk_add_f16 v24, v24, v25\n"
                "v_cvt_pk_rtz_f16_f32 v24, v16, v17\n" "v_pk_add_f16 v24, v24, v25\n"
                "v_cvt_pk_rtz_f16_f32 v24, v16, v17\n" "v_pk_add_f16 v24, v24, v25\n");
            break;
        case 8: // v_pk_add_f16 indep (8 ops/iter)
            VALU_LOOP(
                "v_pk_add_f16 v24, v24, v25\n" "v_pk_add_f16 v26, v26, v27\n"
                "v_pk_add_f16 v28, v28, v29\n" "v_pk_add_f16 v30, v30, v31\n"
                "v_pk_add_f16 v25, v25, v24\n" "v_pk_add_f16 v27, v27, v26\n"
                "v_pk_add_f16 v29, v29, v28\n" "v_pk_add_f16 v31, v31, v30\n");
            break;
        case 9: // v_pk_add_f16 dep chain, no delay_alu (8 ops/iter)
            VALU_LOOP(
                "v_pk_add_f16 v24, v24, v25\n" "v_pk_add_f16 v24, v24, v25\n"
                "v_pk_add_f16 v24, v24, v25\n" "v_pk_add_f16 v24, v24, v25\n"
                "v_pk_add_f16 v24, v24, v25\n" "v_pk_add_f16 v24, v24, v25\n"
                "v_pk_add_f16 v24, v24, v25\n" "v_pk_add_f16 v24, v24, v25\n");
            break;
        case 10: // v_pk_add_f16 dep chain + VALU_DEP_1 (8 ops/iter)
            VALU_LOOP(
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_pk_add_f16 v24, v24, v25\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_pk_add_f16 v24, v24, v25\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_pk_add_f16 v24, v24, v25\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_pk_add_f16 v24, v24, v25\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_pk_add_f16 v24, v24, v25\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_pk_add_f16 v24, v24, v25\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_pk_add_f16 v24, v24, v25\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_pk_add_f16 v24, v24, v25\n");
            break;
        case 11: // v_lshlrev_b64 indep (8 ops/iter across 8 distinct 64b pairs)
            VALU_LOOP(
                "v_lshlrev_b64 v[16:17], 1, v[16:17]\n" "v_lshlrev_b64 v[18:19], 1, v[18:19]\n"
                "v_lshlrev_b64 v[20:21], 1, v[20:21]\n" "v_lshlrev_b64 v[22:23], 1, v[22:23]\n"
                "v_lshlrev_b64 v[24:25], 1, v[24:25]\n" "v_lshlrev_b64 v[26:27], 1, v[26:27]\n"
                "v_lshlrev_b64 v[28:29], 1, v[28:29]\n" "v_lshlrev_b64 v[30:31], 1, v[30:31]\n");
            break;
        case 12: // v_lshlrev_b64 dep chain, no delay_alu (8 ops/iter)
            VALU_LOOP(
                "v_lshlrev_b64 v[16:17], 1, v[16:17]\n" "v_lshlrev_b64 v[16:17], 1, v[16:17]\n"
                "v_lshlrev_b64 v[16:17], 1, v[16:17]\n" "v_lshlrev_b64 v[16:17], 1, v[16:17]\n"
                "v_lshlrev_b64 v[16:17], 1, v[16:17]\n" "v_lshlrev_b64 v[16:17], 1, v[16:17]\n"
                "v_lshlrev_b64 v[16:17], 1, v[16:17]\n" "v_lshlrev_b64 v[16:17], 1, v[16:17]\n");
            break;
        case 13: // v_lshlrev_b64 dep chain + VALU_DEP_1 (8 ops/iter)
            VALU_LOOP(
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_lshlrev_b64 v[16:17], 1, v[16:17]\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_lshlrev_b64 v[16:17], 1, v[16:17]\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_lshlrev_b64 v[16:17], 1, v[16:17]\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_lshlrev_b64 v[16:17], 1, v[16:17]\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_lshlrev_b64 v[16:17], 1, v[16:17]\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_lshlrev_b64 v[16:17], 1, v[16:17]\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_lshlrev_b64 v[16:17], 1, v[16:17]\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_lshlrev_b64 v[16:17], 1, v[16:17]\n");
            break;
        case 14: // v_add_co_u32 + v_add_co_ci_u32_e64 via vcc_lo, 4 pairs interleaved (8 ops/iter)
            VALU_LOOP(
                "v_add_co_u32 v16, vcc_lo, v16, 1\n" "v_add_co_ci_u32 v17, vcc_lo, v17, 0, vcc_lo\n"
                "v_add_co_u32 v18, vcc_lo, v18, 1\n" "v_add_co_ci_u32 v19, vcc_lo, v19, 0, vcc_lo\n"
                "v_add_co_u32 v20, vcc_lo, v20, 1\n" "v_add_co_ci_u32 v21, vcc_lo, v21, 0, vcc_lo\n"
                "v_add_co_u32 v22, vcc_lo, v22, 1\n" "v_add_co_ci_u32 v23, vcc_lo, v23, 0, vcc_lo\n");
            break;
        case 15: // v_add_co_u32 + v_add_co_ci_u32_e64 via vcc_lo, dep chain (8 ops/iter)
            VALU_LOOP(
                "v_add_co_u32 v16, vcc_lo, v16, 1\n" "v_add_co_ci_u32 v17, vcc_lo, v17, v16, vcc_lo\n"
                "v_add_co_u32 v16, vcc_lo, v16, v17\n" "v_add_co_ci_u32 v17, vcc_lo, v17, v16, vcc_lo\n"
                "v_add_co_u32 v16, vcc_lo, v16, v17\n" "v_add_co_ci_u32 v17, vcc_lo, v17, v16, vcc_lo\n"
                "v_add_co_u32 v16, vcc_lo, v16, v17\n" "v_add_co_ci_u32 v17, vcc_lo, v17, v16, vcc_lo\n");
            break;
        case 16: // VOP3b SGPR carry (s20..s23), 4 indep 64-bit add pairs (8 ops/iter)
            VALU_LOOP(
                "v_add_co_u32 v16, s20, v16, 1\n" "v_add_co_u32 v18, s21, v18, 1\n"
                "v_add_co_u32 v20, s22, v20, 1\n" "v_add_co_u32 v22, s23, v22, 1\n"
                "v_add_co_ci_u32_e64 v17, null, v17, 0, s20\n"
                "v_add_co_ci_u32_e64 v19, null, v19, 0, s21\n"
                "v_add_co_ci_u32_e64 v21, null, v21, 0, s22\n"
                "v_add_co_ci_u32_e64 v23, null, v23, 0, s23\n");
            break;
        case 17: // VOP3b SGPR carry (s20), immediate back-to-back carry-only dep (8 ops/iter)
            VALU_LOOP(
                "v_add_co_u32 v16, s20, v16, 1\n" "v_add_co_ci_u32_e64 v17, null, v17, 0, s20\n"
                "v_add_co_u32 v18, s20, v18, 1\n" "v_add_co_ci_u32_e64 v19, null, v19, 0, s20\n"
                "v_add_co_u32 v20, s20, v20, 1\n" "v_add_co_ci_u32_e64 v21, null, v21, 0, s20\n"
                "v_add_co_u32 v22, s20, v22, 1\n" "v_add_co_ci_u32_e64 v23, null, v23, 0, s20\n");
            break;
        case 18: // v_mul_lo_u32 indep (quarter-rate VALU control, 8 ops/iter)
            VALU_LOOP(
                "v_mul_lo_u32 v16, v16, v24\n" "v_mul_lo_u32 v17, v17, v25\n"
                "v_mul_lo_u32 v18, v18, v26\n" "v_mul_lo_u32 v19, v19, v27\n"
                "v_mul_lo_u32 v20, v20, v28\n" "v_mul_lo_u32 v21, v21, v29\n"
                "v_mul_lo_u32 v22, v22, v30\n" "v_mul_lo_u32 v23, v23, v31\n");
            break;
        case 19: // v_mul_lo_u32 + 3x indep v_add_f32 (2 groups = 8 ops/iter)
            VALU_LOOP(
                "v_mul_lo_u32 v24, v24, v25\n"
                "v_add_f32 v16, v16, 0.5\n" "v_add_f32 v17, v17, 0.5\n" "v_add_f32 v18, v18, 0.5\n"
                "v_mul_lo_u32 v26, v26, v27\n"
                "v_add_f32 v19, v19, 0.5\n" "v_add_f32 v20, v20, 0.5\n" "v_add_f32 v21, v21, 0.5\n");
            break;
        case 20: // v_rcp_f32 indep (8 ops/iter)
            VALU_LOOP(
                "v_rcp_f32 v32, v32\n" "v_rcp_f32 v33, v33\n"
                "v_rcp_f32 v34, v34\n" "v_rcp_f32 v35, v35\n"
                "v_rcp_f32 v36, v36\n" "v_rcp_f32 v37, v37\n"
                "v_rcp_f32 v38, v38\n" "v_rcp_f32 v39, v39\n");
            break;
        case 21: // v_rcp_f32 dep chain, no delay_alu (8 ops/iter)
            VALU_LOOP(
                "v_rcp_f32 v32, v32\n" "v_rcp_f32 v32, v32\n"
                "v_rcp_f32 v32, v32\n" "v_rcp_f32 v32, v32\n"
                "v_rcp_f32 v32, v32\n" "v_rcp_f32 v32, v32\n"
                "v_rcp_f32 v32, v32\n" "v_rcp_f32 v32, v32\n");
            break;
        case 22: // v_rcp_f32 dep chain + TRANS32_DEP_1 (8 ops/iter)
            VALU_LOOP(
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_rcp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_rcp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_rcp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_rcp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_rcp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_rcp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_rcp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_rcp_f32 v32, v32\n");
            break;
        case 23: // v_exp_f32 indep (8 ops/iter; keep input small by using v16..v23 read-only)
            VALU_LOOP(
                "v_exp_f32 v32, v16\n" "v_exp_f32 v33, v17\n"
                "v_exp_f32 v34, v18\n" "v_exp_f32 v35, v19\n"
                "v_exp_f32 v36, v20\n" "v_exp_f32 v37, v21\n"
                "v_exp_f32 v38, v22\n" "v_exp_f32 v39, v23\n");
            break;
        case 24: // v_exp_f32 -> v_rcp_f32 dep chain, no delay_alu (stays finite, 8 ops/iter)
            VALU_LOOP(
                "v_exp_f32 v32, v32\n" "v_rcp_f32 v32, v32\n"
                "v_exp_f32 v32, v32\n" "v_rcp_f32 v32, v32\n"
                "v_exp_f32 v32, v32\n" "v_rcp_f32 v32, v32\n"
                "v_exp_f32 v32, v32\n" "v_rcp_f32 v32, v32\n");
            break;
        case 25: // v_exp_f32 -> v_rcp_f32 dep chain + TRANS32_DEP_1 (8 ops/iter)
            VALU_LOOP(
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_exp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_rcp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_exp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_rcp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_exp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_rcp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_exp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_rcp_f32 v32, v32\n");
            break;
        case 26: // v_rcp_f32 -> v_add_f32 dep pair, no delay_alu (4 pairs = 8 ops/iter)
            VALU_LOOP(
                "v_rcp_f32 v32, v32\n" "v_add_f32 v32, v32, 0.5\n"
                "v_rcp_f32 v32, v32\n" "v_add_f32 v32, v32, 0.5\n"
                "v_rcp_f32 v32, v32\n" "v_add_f32 v32, v32, 0.5\n"
                "v_rcp_f32 v32, v32\n" "v_add_f32 v32, v32, 0.5\n");
            break;
        case 27: // v_rcp_f32 -> v_add_f32 dep pair + TRANS32_DEP_1 (4 pairs = 8 ops/iter)
            VALU_LOOP(
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_rcp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_add_f32 v32, v32, 0.5\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_rcp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_add_f32 v32, v32, 0.5\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_rcp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_add_f32 v32, v32, 0.5\n"
                "s_delay_alu instid0(VALU_DEP_1)\n" "v_rcp_f32 v32, v32\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n" "v_add_f32 v32, v32, 0.5\n");
            break;
        case 28: // v_rcp_f32 -> (VALU_DEP_1) -> indep v_add_f32 (tests if VALU_DEP_1 waits for TRANS!)
            VALU_LOOP(
                "v_rcp_f32 v32, v16\n" "s_delay_alu instid0(VALU_DEP_1)\n" "v_add_f32 v24, v24, 0.5\n"
                "v_rcp_f32 v33, v17\n" "s_delay_alu instid0(VALU_DEP_1)\n" "v_add_f32 v25, v25, 0.5\n"
                "v_rcp_f32 v34, v18\n" "s_delay_alu instid0(VALU_DEP_1)\n" "v_add_f32 v26, v26, 0.5\n"
                "v_rcp_f32 v35, v19\n" "s_delay_alu instid0(VALU_DEP_1)\n" "v_add_f32 v27, v27, 0.5\n");
            break;
        case 29: // v_exp_f32 + 1x indep v_add_f32 (4 groups = 8 ops/iter)
            VALU_LOOP(
                "v_exp_f32 v32, v16\n" "v_add_f32 v24, v24, 0.5\n"
                "v_exp_f32 v33, v17\n" "v_add_f32 v25, v25, 0.5\n"
                "v_exp_f32 v34, v18\n" "v_add_f32 v26, v26, 0.5\n"
                "v_exp_f32 v35, v19\n" "v_add_f32 v27, v27, 0.5\n");
            break;
        case 30: // v_exp_f32 + 3x indep v_add_f32 (2 groups = 8 ops/iter)
            VALU_LOOP(
                "v_exp_f32 v32, v16\n"
                "v_add_f32 v24, v24, 0.5\n" "v_add_f32 v25, v25, 0.5\n" "v_add_f32 v26, v26, 0.5\n"
                "v_exp_f32 v33, v17\n"
                "v_add_f32 v27, v27, 0.5\n" "v_add_f32 v28, v28, 0.5\n" "v_add_f32 v29, v29, 0.5\n");
            break;
        case 31: // v_exp_f32 + 4x indep v_add_f32 (2 groups = 10 ops/iter)
            VALU_LOOP(
                "v_exp_f32 v32, v16\n"
                "v_add_f32 v24, v24, 0.5\n" "v_add_f32 v25, v25, 0.5\n"
                "v_add_f32 v26, v26, 0.5\n" "v_add_f32 v27, v27, 0.5\n"
                "v_exp_f32 v33, v17\n"
                "v_add_f32 v28, v28, 0.5\n" "v_add_f32 v29, v29, 0.5\n"
                "v_add_f32 v30, v30, 0.5\n" "v_add_f32 v31, v31, 0.5\n");
            break;
        case 32: // v_exp_f32 -> 2x indep v_add_f32 -> TRANS32_DEP_1 -> dep v_add_f32 (2 groups = 8 ops/iter)
            VALU_LOOP(
                "v_exp_f32 v32, v16\n"
                "v_add_f32 v24, v24, 0.5\n" "v_add_f32 v25, v25, 0.5\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n"
                "v_add_f32 v26, v32, 0.5\n"
                "v_exp_f32 v33, v17\n"
                "v_add_f32 v27, v27, 0.5\n" "v_add_f32 v28, v28, 0.5\n"
                "s_delay_alu instid0(TRANS32_DEP_1)\n"
                "v_add_f32 v29, v33, 0.5\n");
            break;
        case 33: // 2x v_exp_f32 -> TRANS32_DEP_2 -> dep v_add_f32 on 1st (2 groups = 6 ops/iter)
            VALU_LOOP(
                "v_exp_f32 v32, v16\n" "v_exp_f32 v33, v17\n"
                "s_delay_alu instid0(TRANS32_DEP_2)\n" "v_add_f32 v24, v32, 0.5\n"
                "v_exp_f32 v34, v18\n" "v_exp_f32 v35, v19\n"
                "s_delay_alu instid0(TRANS32_DEP_2)\n" "v_add_f32 v25, v34, 0.5\n");
            break;
        case 34: // v_cvt_f16_f32_e32 .l/.h pairs (4 pairs = 8 ops/iter; True16 sub-reg writes)
            VALU_LOOP(
                "v_cvt_f16_f32_e32 v24.l, v16\n" "v_cvt_f16_f32_e32 v24.h, v17\n"
                "v_cvt_f16_f32_e32 v25.l, v18\n" "v_cvt_f16_f32_e32 v25.h, v19\n"
                "v_cvt_f16_f32_e32 v26.l, v20\n" "v_cvt_f16_f32_e32 v26.h, v21\n"
                "v_cvt_f16_f32_e32 v27.l, v22\n" "v_cvt_f16_f32_e32 v27.h, v23\n");
            break;
        case 35: { // s_mul_i32 8x indep (half-rate SALU: 2.00 cy/op)
            uint32_t s0 = 1u, s1 = 3u, s2 = 5u, s3 = 7u, s4 = 9u, s5 = 11u, s6 = 13u, s7 = 15u;
            asm volatile(
                "1:\n"
                "s_mul_i32 %1, %1, 3\n" "s_mul_i32 %2, %2, 5\n"
                "s_mul_i32 %3, %3, 7\n" "s_mul_i32 %4, %4, 9\n"
                "s_mul_i32 %5, %5, 11\n" "s_mul_i32 %6, %6, 13\n"
                "s_mul_i32 %7, %7, 15\n" "s_mul_i32 %8, %8, 17\n"
                "s_add_u32 %0, %0, -1\n" "s_cmp_lg_u32 %0, 0\n" "s_cbranch_scc1 1b\n"
                "v_xor_b32 v16, %1, v16\n" "v_xor_b32 v17, %8, v17\n"
                : "+s"(cnt), "+s"(s0), "+s"(s1), "+s"(s2), "+s"(s3), "+s"(s4), "+s"(s5), "+s"(s6), "+s"(s7)
                : : "v16", "v17", "scc");
            break;
        }
        case 36: { // s_mul_i32 8x dep chain (3.00 cy/op RAW)
            uint32_t s0 = 1u;
            asm volatile(
                "1:\n"
                "s_mul_i32 %1, %1, 3\n" "s_mul_i32 %1, %1, 5\n"
                "s_mul_i32 %1, %1, 7\n" "s_mul_i32 %1, %1, 9\n"
                "s_mul_i32 %1, %1, 11\n" "s_mul_i32 %1, %1, 13\n"
                "s_mul_i32 %1, %1, 15\n" "s_mul_i32 %1, %1, 17\n"
                "s_add_u32 %0, %0, -1\n" "s_cmp_lg_u32 %0, 0\n" "s_cbranch_scc1 1b\n"
                "v_xor_b32 v16, %1, v16\n"
                : "+s"(cnt), "+s"(s0) : : "v16", "scc");
            break;
        }
        case 37: { // s_mul_hi_u32 8x indep (2.00 cy/op)
            uint32_t s0 = 0x12345678u, s1 = 0x9abcdef1u, s2 = 0x13579bdfu, s3 = 0x2468ace1u;
            uint32_t s4 = 0x11111111u, s5 = 0x22222222u, s6 = 0x33333333u, s7 = 0x44444444u;
            asm volatile(
                "1:\n"
                "s_mul_hi_u32 %1, %1, %2\n" "s_mul_hi_u32 %3, %3, %4\n"
                "s_mul_hi_u32 %5, %5, %6\n" "s_mul_hi_u32 %7, %7, %8\n"
                "s_mul_hi_u32 %1, %1, %2\n" "s_mul_hi_u32 %3, %3, %4\n"
                "s_mul_hi_u32 %5, %5, %6\n" "s_mul_hi_u32 %7, %7, %8\n"
                "s_add_u32 %0, %0, -1\n" "s_cmp_lg_u32 %0, 0\n" "s_cbranch_scc1 1b\n"
                "v_xor_b32 v16, %1, v16\n" "v_xor_b32 v17, %7, v17\n"
                : "+s"(cnt), "+s"(s0), "+s"(s1), "+s"(s2), "+s"(s3), "+s"(s4), "+s"(s5), "+s"(s6), "+s"(s7)
                : : "v16", "v17", "scc");
            break;
        }
        case 38: { // s_mul_hi_u32 8x dep chain (3.00 cy/op RAW)
            uint32_t s0 = 0x12345678u, s1 = 0x9abcdef1u;
            asm volatile(
                "1:\n"
                "s_mul_hi_u32 %1, %1, %2\n" "s_mul_hi_u32 %1, %1, %2\n"
                "s_mul_hi_u32 %1, %1, %2\n" "s_mul_hi_u32 %1, %1, %2\n"
                "s_mul_hi_u32 %1, %1, %2\n" "s_mul_hi_u32 %1, %1, %2\n"
                "s_mul_hi_u32 %1, %1, %2\n" "s_mul_hi_u32 %1, %1, %2\n"
                "s_add_u32 %0, %0, -1\n" "s_cmp_lg_u32 %0, 0\n" "s_cbranch_scc1 1b\n"
                "v_xor_b32 v16, %1, v16\n"
                : "+s"(cnt), "+s"(s0), "+s"(s1) : : "v16", "scc");
            break;
        }
        case 39: { // s_mul_f32 8x indep (WriteSFPU: 1.00 cy/op)
            uint32_t s0 = 0x3f800000u, s1 = 0x3f800000u, s2 = 0x3f800000u, s3 = 0x3f800000u;
            uint32_t s4 = 0x3f800000u, s5 = 0x3f800000u, s6 = 0x3f800000u, s7 = 0x3f800000u;
            asm volatile(
                "1:\n"
                "s_mul_f32 %1, %1, 1.0\n" "s_mul_f32 %2, %2, 1.0\n"
                "s_mul_f32 %3, %3, 1.0\n" "s_mul_f32 %4, %4, 1.0\n"
                "s_mul_f32 %5, %5, 1.0\n" "s_mul_f32 %6, %6, 1.0\n"
                "s_mul_f32 %7, %7, 1.0\n" "s_mul_f32 %8, %8, 1.0\n"
                "s_add_u32 %0, %0, -1\n" "s_cmp_lg_u32 %0, 0\n" "s_cbranch_scc1 1b\n"
                "v_xor_b32 v16, %1, v16\n" "v_xor_b32 v17, %8, v17\n"
                : "+s"(cnt), "+s"(s0), "+s"(s1), "+s"(s2), "+s"(s3), "+s"(s4), "+s"(s5), "+s"(s6), "+s"(s7)
                : : "v16", "v17", "scc");
            break;
        }
        case 40: { // s_mul_f32 8x dep chain (WriteSFPU: 4.00 cy/op RAW)
            uint32_t s0 = 0x3f800000u;
            asm volatile(
                "1:\n"
                "s_mul_f32 %1, %1, 1.0\n" "s_mul_f32 %1, %1, 1.0\n"
                "s_mul_f32 %1, %1, 1.0\n" "s_mul_f32 %1, %1, 1.0\n"
                "s_mul_f32 %1, %1, 1.0\n" "s_mul_f32 %1, %1, 1.0\n"
                "s_mul_f32 %1, %1, 1.0\n" "s_mul_f32 %1, %1, 1.0\n"
                "s_add_u32 %0, %0, -1\n" "s_cmp_lg_u32 %0, 0\n" "s_cbranch_scc1 1b\n"
                "v_xor_b32 v16, %1, v16\n"
                : "+s"(cnt), "+s"(s0) : : "v16", "scc");
            break;
        }
        case 41: { // s_cvt_f32_u32 + s_cvt_u32_f32 8x dep chain (WriteSFPU: 4.00 cy/op RAW)
            uint32_t s0 = 7u;
            asm volatile(
                "1:\n"
                "s_cvt_f32_u32 %1, %1\n" "s_cvt_u32_f32 %1, %1\n"
                "s_cvt_f32_u32 %1, %1\n" "s_cvt_u32_f32 %1, %1\n"
                "s_cvt_f32_u32 %1, %1\n" "s_cvt_u32_f32 %1, %1\n"
                "s_cvt_f32_u32 %1, %1\n" "s_cvt_u32_f32 %1, %1\n"
                "s_add_u32 %0, %0, -1\n" "s_cmp_lg_u32 %0, 0\n" "s_cbranch_scc1 1b\n"
                "v_xor_b32 v16, %1, v16\n"
                : "+s"(cnt), "+s"(s0) : : "v16", "scc");
            break;
        }
        case 42: { // v_cmp_gt_i64_e64 8x distinct SGPRs (half-rate 64b compare: 2.00 cy/op)
            asm volatile(
                "1:\n"
                "v_cmp_gt_i64_e64 s20, v[16:17], v[18:19]\n"
                "v_cmp_gt_i64_e64 s21, v[16:17], v[18:19]\n"
                "v_cmp_gt_i64_e64 s22, v[16:17], v[18:19]\n"
                "v_cmp_gt_i64_e64 s23, v[16:17], v[18:19]\n"
                "v_cmp_gt_i64_e64 s24, v[16:17], v[18:19]\n"
                "v_cmp_gt_i64_e64 s25, v[16:17], v[18:19]\n"
                "v_cmp_gt_i64_e64 s26, v[16:17], v[18:19]\n"
                "v_cmp_gt_i64_e64 s27, v[16:17], v[18:19]\n"
                "s_add_u32 %0, %0, -1\n" "s_cmp_lg_u32 %0, 0\n" "s_cbranch_scc1 1b\n"
                : "+s"(cnt)
                : : "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27", "scc");
            break;
        }
        case 43: // v_cmpx_lt_u32_e32 -> v_add_f32 (EXEC->VALU +5 cy)
            VALU_LOOP(
                "v_cmpx_lt_u32_e32 0, v16\n" "v_add_f32 v17, v17, 0.5\n"
                "v_cmpx_lt_u32_e32 0, v16\n" "v_add_f32 v18, v18, 0.5\n"
                "v_cmpx_lt_u32_e32 0, v16\n" "v_add_f32 v19, v19, 0.5\n"
                "v_cmpx_lt_u32_e32 0, v16\n" "v_add_f32 v20, v20, 0.5\n");
            break;
        case 44: // v_cmpx_lt_u32_e32 -> s_cbranch_execz (EXEC->branch +18 cy)
            asm volatile(
                "1:\n"
                "v_cmpx_lt_u32_e32 0, v16\n" "s_cbranch_execz 2f\n"
                "2:\n"
                "s_add_u32 %0, %0, -1\n" "s_cmp_lg_u32 %0, 0\n" "s_cbranch_scc1 1b\n"
                : "+s"(cnt) : : "scc");
            break;
        case 45: // s_and_saveexec_b32 -> s_cbranch_execz (SALU EXEC->branch)
            asm volatile(
                "s_mov_b32 s22, -1\n"
                "1:\n"
                "s_and_saveexec_b32 s21, s22\n" "s_cbranch_execz 2f\n"
                "2:\n"
                "s_add_u32 %0, %0, -1\n" "s_cmp_lg_u32 %0, 0\n" "s_cbranch_scc1 1b\n"
                : "+s"(cnt) : : "s21", "s22", "scc");
            break;
        case 46: // s_cbranch_execz -> s_and_saveexec_b32 (s_cbranch_execz does NOT write EXEC)
            asm volatile(
                "s_mov_b32 s22, -1\n"
                "1:\n"
                "s_cbranch_execz 2f\n"
                "2:\n"
                "s_and_saveexec_b32 s21, s22\n"
                "s_add_u32 %0, %0, -1\n" "s_cmp_lg_u32 %0, 0\n" "s_cbranch_scc1 1b\n"
                : "+s"(cnt) : : "s21", "s22", "scc");
            break;
        case 47: { // s_cmp_lg_u32 + s_mul_i32 (non-SCC writer!) + s_cbranch_scc1
            uint32_t s0 = 1u;
            asm volatile(
                "1:\n"
                "s_add_u32 %0, %0, -1\n" "s_cmp_lg_u32 %0, 0\n"
                "s_mul_i32 %1, %1, 3\n" "s_cbranch_scc1 1b\n"
                "v_xor_b32 v16, %1, v16\n"
                : "+s"(cnt), "+s"(s0) : : "v16", "scc");
            break;
        }
        default:
            break;
    }

    const uint32_t t1 = read_shader_cycles();
    uint32_t chk = 0;
    asm volatile(
        "v_xor_b32 %0, v16, v17\n"
        "v_xor_b32 %0, %0, v24\n"
        "v_xor_b32 %0, %0, v32\n"
        "v_xor_b32 %0, %0, v33\n"
        : "=v"(chk) : : );
    if (lane == 0) {
        out[wave_id * 4u + 0u] = t1 - t0;
        out[wave_id * 4u + 1u] = chk;
        out[wave_id * 4u + 2u] = read_hw_id1();
        out[wave_id * 4u + 3u] = wave_id;
    }
}

#define WMMA_BANK_LOOP(W0, W1) \
    asm volatile( \
        "1:\n" \
        W0 W1 W0 W1 W0 W1 W0 W1 \
        "s_add_u32 %0, %0, -1\n" \
        "s_cmp_lg_u32 %0, 0\n" \
        "s_cbranch_scc1 1b\n" \
        : "+s"(cnt) \
        : \
        : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", \
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15", \
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", \
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31", \
          "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39", \
          "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47", \
          "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55", \
          "scc")

// Controlled WMMA VGPR bank matrix (8 WMMAs per iter).
// Registers:
//   A0 = v[16:23] (bank 0)
//   B0 = v[24:31] (bank 0), B1 = v[25:32] (bank 1), B2 = v[26:33] (bank 2), B3 = v[27:34] (bank 3)
//   C_b0: v[36:43] / v[44:51] (bank 0)
//   C_b1: v[37:44] / v[45:52] (bank 1)  -- non-overlapping: v[37:44] and v[45:52]!
//   C_b2: v[38:45] / v[46:53] (bank 2)
extern "C" __global__ void lev_wmma_bank_kernel(
    uint32_t* __restrict__ out,
    uint32_t repeat,
    uint32_t mask,
    uint32_t bank_mode) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave_id = tid >> 5;
    if (((mask >> wave_id) & 1u) == 0u) {
        return;
    }

    const uint32_t fp16_half = 0x38003800u;  // {0.5h, 0.5h}
    // Initialize v16..v35 to {0.5h, 0.5h} and v36..v55 to 0.0f.
    asm volatile(
        "v_mov_b32 v16, %0\n" "v_mov_b32 v17, %0\n" "v_mov_b32 v18, %0\n" "v_mov_b32 v19, %0\n"
        "v_mov_b32 v20, %0\n" "v_mov_b32 v21, %0\n" "v_mov_b32 v22, %0\n" "v_mov_b32 v23, %0\n"
        "v_mov_b32 v24, %0\n" "v_mov_b32 v25, %0\n" "v_mov_b32 v26, %0\n" "v_mov_b32 v27, %0\n"
        "v_mov_b32 v28, %0\n" "v_mov_b32 v29, %0\n" "v_mov_b32 v30, %0\n" "v_mov_b32 v31, %0\n"
        "v_mov_b32 v32, %0\n" "v_mov_b32 v33, %0\n" "v_mov_b32 v34, %0\n" "v_mov_b32 v35, %0\n"
        "v_mov_b32 v36, 0\n" "v_mov_b32 v37, 0\n" "v_mov_b32 v38, 0\n" "v_mov_b32 v39, 0\n"
        "v_mov_b32 v40, 0\n" "v_mov_b32 v41, 0\n" "v_mov_b32 v42, 0\n" "v_mov_b32 v43, 0\n"
        "v_mov_b32 v44, 0\n" "v_mov_b32 v45, 0\n" "v_mov_b32 v46, 0\n" "v_mov_b32 v47, 0\n"
        "v_mov_b32 v48, 0\n" "v_mov_b32 v49, 0\n" "v_mov_b32 v50, 0\n" "v_mov_b32 v51, 0\n"
        "v_mov_b32 v52, 0\n" "v_mov_b32 v53, 0\n" "v_mov_b32 v54, 0\n" "v_mov_b32 v55, 0\n"
        : : "v"(fp16_half)
        : "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31",
          "v32", "v33", "v34", "v35", "v36", "v37", "v38", "v39",
          "v40", "v41", "v42", "v43", "v44", "v45", "v46", "v47",
          "v48", "v49", "v50", "v51", "v52", "v53", "v54", "v55");

    const uint32_t t0 = read_shader_cycles();
    uint32_t cnt = repeat;

    switch (bank_mode) {
        case 0: // A==B (b0,b0), C_b0, no C-reuse
            WMMA_BANK_LOOP(
                "v_wmma_f32_16x16x16_f16 v[36:43], v[16:23], v[16:23], v[36:43]\n",
                "v_wmma_f32_16x16x16_f16 v[44:51], v[16:23], v[16:23], v[44:51]\n");
            break;
        case 1: // A==B (b0,b0), C_b0, C-reuse
            WMMA_BANK_LOOP(
                "v_wmma_f32_16x16x16_f16 v[36:43], v[16:23], v[16:23], v[36:43]\n",
                "v_wmma_f32_16x16x16_f16 v[36:43], v[16:23], v[16:23], v[36:43]\n");
            break;
        case 2: // A!=B same bank (b0,b0), C_b0, no C-reuse
            WMMA_BANK_LOOP(
                "v_wmma_f32_16x16x16_f16 v[36:43], v[16:23], v[24:31], v[36:43]\n",
                "v_wmma_f32_16x16x16_f16 v[44:51], v[16:23], v[24:31], v[44:51]\n");
            break;
        case 3: // A!=B same bank (b0,b0), C_b0, C-reuse
            WMMA_BANK_LOOP(
                "v_wmma_f32_16x16x16_f16 v[36:43], v[16:23], v[24:31], v[36:43]\n",
                "v_wmma_f32_16x16x16_f16 v[36:43], v[16:23], v[24:31], v[36:43]\n");
            break;
        case 4: // A!=B diff bank (b0,b1), C_b0, no C-reuse
            WMMA_BANK_LOOP(
                "v_wmma_f32_16x16x16_f16 v[36:43], v[16:23], v[25:32], v[36:43]\n",
                "v_wmma_f32_16x16x16_f16 v[44:51], v[16:23], v[25:32], v[44:51]\n");
            break;
        case 5: // A!=B diff bank (b0,b2), C_b0, no C-reuse
            WMMA_BANK_LOOP(
                "v_wmma_f32_16x16x16_f16 v[36:43], v[16:23], v[26:33], v[36:43]\n",
                "v_wmma_f32_16x16x16_f16 v[44:51], v[16:23], v[26:33], v[44:51]\n");
            break;
        case 6: // A!=B diff bank (b0,b1), C_b0, C-reuse
            WMMA_BANK_LOOP(
                "v_wmma_f32_16x16x16_f16 v[36:43], v[16:23], v[25:32], v[36:43]\n",
                "v_wmma_f32_16x16x16_f16 v[36:43], v[16:23], v[25:32], v[36:43]\n");
            break;
        case 7: // A!=B diff bank (b0,b1), C_b2 (all 3 distinct banks!), no C-reuse
            WMMA_BANK_LOOP(
                "v_wmma_f32_16x16x16_f16 v[38:45], v[16:23], v[25:32], v[38:45]\n",
                "v_wmma_f32_16x16x16_f16 v[46:53], v[16:23], v[25:32], v[46:53]\n");
            break;
        case 8: // A==B (b0,b0), C_b1 (C distinct from A/B), no C-reuse
            WMMA_BANK_LOOP(
                "v_wmma_f32_16x16x16_f16 v[37:44], v[16:23], v[16:23], v[37:44]\n",
                "v_wmma_f32_16x16x16_f16 v[45:52], v[16:23], v[16:23], v[45:52]\n");
            break;
        case 9: // A!=B same bank (b0,b0), C_b1 (C distinct from A/B), no C-reuse
            WMMA_BANK_LOOP(
                "v_wmma_f32_16x16x16_f16 v[37:44], v[16:23], v[24:31], v[37:44]\n",
                "v_wmma_f32_16x16x16_f16 v[45:52], v[16:23], v[24:31], v[45:52]\n");
            break;
        case 10: // A(b0)!=B(b1), C_b2 (all 4 banks disjoint: {0},{1},{2,3}), WITH C-reuse (32 cy!)
            WMMA_BANK_LOOP(
                "v_wmma_f32_16x16x16_f16 v[38:45], v[16:23], v[25:32], v[38:45]\n",
                "v_wmma_f32_16x16x16_f16 v[38:45], v[16:23], v[25:32], v[38:45]\n");
            break;
        case 11: // A==B(b0), C_b1 ({0},{1,2} disjoint), WITH C-reuse (32 cy!)
            WMMA_BANK_LOOP(
                "v_wmma_f32_16x16x16_f16 v[37:44], v[16:23], v[16:23], v[37:44]\n",
                "v_wmma_f32_16x16x16_f16 v[37:44], v[16:23], v[16:23], v[37:44]\n");
            break;
        case 12: // A(b0)!=B(b1), C_b3 ({3,0} collides with A on b0!), no C-reuse (33 cy!)
            WMMA_BANK_LOOP(
                "v_wmma_f32_16x16x16_f16 v[39:46], v[16:23], v[25:32], v[39:46]\n",
                "v_wmma_f32_16x16x16_f16 v[47:54], v[16:23], v[25:32], v[47:54]\n");
            break;
        default:
            break;
    }

    const uint32_t t1 = read_shader_cycles();
    uint32_t chk = 0;
    asm volatile(
        "v_xor_b32 %0, v36, v37\n"
        "v_xor_b32 %0, %0, v38\n"
        "v_xor_b32 %0, %0, v44\n"
        "v_xor_b32 %0, %0, v45\n"
        "v_xor_b32 %0, %0, v46\n"
        : "=v"(chk) : : );
    if (lane == 0) {
        out[wave_id * 4u + 0u] = t1 - t0;
        out[wave_id * 4u + 1u] = chk;
        out[wave_id * 4u + 2u] = read_hw_id1();
        out[wave_id * 4u + 3u] = wave_id;
    }
}

// Study 4C: s_clause 0x3 on 4x s_load_b128 (SMEM) vs un-claused (reads from out + 256)
extern "C" __global__ void lev_smem_clause_kernel(
    uint32_t* __restrict__ out,
    uint32_t repeat,
    uint32_t mask,
    uint32_t use_clause) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave_id = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
    if (((mask >> wave_id) & 1u) == 0u) {
        return;
    }
    const uint32_t* base = out + 256u + wave_id * 128u;
    uint32_t cnt = repeat;
    uint32_t acc = 0u;
    const uint32_t t0 = read_shader_cycles();
    if (use_clause != 0u) {
        asm volatile(
            "1:\n"
            "s_clause 0x3\n"
            "s_load_b128 s[12:15], %2, 0x0\n"
            "s_load_b128 s[16:19], %2, 0x10\n"
            "s_load_b128 s[20:23], %2, 0x20\n"
            "s_load_b128 s[24:27], %2, 0x30\n"
            "s_waitcnt lgkmcnt(0)\n"
            "s_xor_b32 %1, %1, s12\n" "s_xor_b32 %1, %1, s24\n"
            "s_add_u32 %0, %0, -1\n" "s_cmp_lg_u32 %0, 0\n" "s_cbranch_scc1 1b\n"
            : "+s"(cnt), "+s"(acc)
            : "s"(base)
            : "s12", "s13", "s14", "s15", "s16", "s17", "s18", "s19",
              "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27", "scc", "memory");
    } else {
        asm volatile(
            "1:\n"
            "s_load_b128 s[12:15], %2, 0x0\n"
            "s_load_b128 s[16:19], %2, 0x10\n"
            "s_load_b128 s[20:23], %2, 0x20\n"
            "s_load_b128 s[24:27], %2, 0x30\n"
            "s_waitcnt lgkmcnt(0)\n"
            "s_xor_b32 %1, %1, s12\n" "s_xor_b32 %1, %1, s24\n"
            "s_add_u32 %0, %0, -1\n" "s_cmp_lg_u32 %0, 0\n" "s_cbranch_scc1 1b\n"
            : "+s"(cnt), "+s"(acc)
            : "s"(base)
            : "s12", "s13", "s14", "s15", "s16", "s17", "s18", "s19",
              "s20", "s21", "s22", "s23", "s24", "s25", "s26", "s27", "scc", "memory");
    }
    const uint32_t t1 = read_shader_cycles();
    if (lane == 0) {
        out[wave_id * 4u + 0u] = t1 - t0;
        out[wave_id * 4u + 1u] = acc;
        out[wave_id * 4u + 2u] = read_hw_id1();
        out[wave_id * 4u + 3u] = wave_id;
    }
}

// Study 4D: Multi-wave s_barrier + buffer_gl0_inv + global_load_b128 (exact mm_fp16 pattern)
extern "C" __global__ void lev_bar_gl0inv_kernel(
    uint32_t* __restrict__ out,
    uint32_t repeat,
    uint32_t mask,
    uint32_t with_inv) {
    (void)mask;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave_id = threadIdx.x >> 5;
    const uint4* ptr = reinterpret_cast<const uint4*>(out + 256u) + wave_id * 32u + lane;
    uint4 v = *ptr;
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    const uint32_t t0 = read_shader_cycles();
    uint32_t acc = v.x;
    for (uint32_t r = 0; r < repeat; ++r) {
        asm volatile("s_barrier\n" ::: "memory");
        if (with_inv != 0u) {
            asm volatile("buffer_gl0_inv\n" ::: "memory");
        }
        uint4 x;
        asm volatile("global_load_b128 %0, %1, off\n s_waitcnt vmcnt(0)\n"
                     : "=v"(x) : "v"(ptr) : "memory");
        acc ^= x.x;
    }
    const uint32_t t1 = read_shader_cycles();
    if (lane == 0) {
        out[wave_id * 4u + 0u] = t1 - t0;
        out[wave_id * 4u + 1u] = acc;
        out[wave_id * 4u + 2u] = read_hw_id1();
        out[wave_id * 4u + 3u] = wave_id;
    }
}

// ============================================================================
// Host CLI runner for silicon characterization & verification
// ============================================================================

static void check_hip(hipError_t err, const char* what) {
    if (err != hipSuccess) {
        std::fprintf(stderr, "HIP error (%s): %s\n", what, hipGetErrorString(err));
        std::exit(1);
    }
}

int main(int argc, char** argv) {
    std::string kernel = "lev_empty_kernel";
    uint32_t grid_x = 1;
    uint32_t wg_x = 32;
    uint32_t repeat = 64;
    uint32_t mask = 0x01;
    uint32_t param0 = 0;
    uint32_t param1 = 0;
    uint32_t launches = 1;
    uint32_t warmup = 0;
    bool sync_each = true;
    bool dump_waves = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "Missing value for %s\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--kernel") kernel = next();
        else if (a == "--grid-x") grid_x = std::strtoul(next(), nullptr, 0);
        else if (a == "--wg-x") wg_x = std::strtoul(next(), nullptr, 0);
        else if (a == "--repeat") repeat = std::strtoul(next(), nullptr, 0);
        else if (a == "--mask") mask = std::strtoul(next(), nullptr, 0);
        else if (a == "--param0") param0 = std::strtoul(next(), nullptr, 0);
        else if (a == "--param1") param1 = std::strtoul(next(), nullptr, 0);
        else if (a == "--launches") launches = std::strtoul(next(), nullptr, 0);
        else if (a == "--warmup") warmup = std::strtoul(next(), nullptr, 0);
        else if (a == "--no-sync-each") sync_each = false;
        else if (a == "--dump-waves") dump_waves = true;
        else {
            std::fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            return 2;
        }
    }

    const uint32_t wg_waves = wg_x / kWaveSize;
    const uint32_t total_waves = grid_x * wg_waves;
    const size_t out_u32 = std::max<size_t>(total_waves * 4u, 4096u);

    uint32_t* d_out = nullptr;
    uint32_t* d_dst = nullptr;
    check_hip(hipMalloc(&d_out, out_u32 * sizeof(uint32_t)), "malloc d_out");
    check_hip(hipMemset(d_out, 0, out_u32 * sizeof(uint32_t)), "memset d_out");

    const bool is_dealloc = (kernel.find("lev_dealloc_") == 0);
    uint32_t stride_u32 = param1 ? param1 : 8192u;
    if (is_dealloc) {
        const size_t dst_bytes = static_cast<size_t>(total_waves) * stride_u32 * sizeof(uint32_t);
        check_hip(hipMalloc(&d_dst, dst_bytes), "malloc d_dst");
        check_hip(hipMemset(d_dst, 0, dst_bytes), "memset d_dst");
    }

    auto launch_one = [&]() {
        dim3 grid(grid_x, 1, 1);
        dim3 block(wg_x, 1, 1);
        if (kernel == "lev_empty_kernel") {
            hipLaunchKernelGGL(lev_empty_kernel, grid, block, 0, 0);
        } else if (kernel == "lev_wave_launch_skew_kernel") {
            hipLaunchKernelGGL(lev_wave_launch_skew_kernel, grid, block, 0, 0, d_out, param0);
        } else if (kernel == "lev_mwg_lds16_kernel") {
            hipLaunchKernelGGL(lev_mwg_lds16_kernel, grid, block, 0, 0, d_out, repeat);
        } else if (kernel == "lev_mwg_lds32_kernel") {
            hipLaunchKernelGGL(lev_mwg_lds32_kernel, grid, block, 0, 0, d_out, repeat);
        } else if (kernel == "lev_mwg_lds48_kernel") {
            hipLaunchKernelGGL(lev_mwg_lds48_kernel, grid, block, 0, 0, d_out, repeat);
        } else if (kernel == "lev_mwg_lds64_kernel") {
            hipLaunchKernelGGL(lev_mwg_lds64_kernel, grid, block, 0, 0, d_out, repeat);
        } else if (kernel == "lev_dealloc_off_kernel") {
            hipLaunchKernelGGL(lev_dealloc_off_kernel, grid, block, 0, 0, d_dst, d_out, repeat, stride_u32);
        } else if (kernel == "lev_dealloc_on_kernel") {
            hipLaunchKernelGGL(lev_dealloc_on_kernel, grid, block, 0, 0, d_dst, d_out, repeat, stride_u32);
        } else if (kernel == "lev_dealloc_v192_off_kernel") {
            hipLaunchKernelGGL(lev_dealloc_v192_off_kernel, grid, block, 0, 0, d_dst, d_out, repeat, stride_u32);
        } else if (kernel == "lev_dealloc_lds32_off_kernel") {
            hipLaunchKernelGGL(lev_dealloc_lds32_off_kernel, grid, block, 0, 0, d_dst, d_out, repeat, stride_u32);
        } else if (kernel == "lev_dealloc_lds32_on_kernel") {
            hipLaunchKernelGGL(lev_dealloc_lds32_on_kernel, grid, block, 0, 0, d_dst, d_out, repeat, stride_u32);
        } else if (kernel == "lev_ds_store_b16_lat_kernel") {
            hipLaunchKernelGGL(lev_ds_store_b16_lat_kernel, grid, block, 0, 0, d_out, repeat, mask, param0);
        } else if (kernel == "lev_ds_store_b16_hi_lat_kernel") {
            hipLaunchKernelGGL(lev_ds_store_b16_hi_lat_kernel, grid, block, 0, 0, d_out, repeat, mask, param0);
        } else if (kernel == "lev_ds_store_b16_burst_kernel") {
            hipLaunchKernelGGL(lev_ds_store_b16_burst_kernel, grid, block, 0, 0, d_out, repeat, mask, param0);
        } else if (kernel == "lev_ds_store_b16_hi_burst_kernel") {
            hipLaunchKernelGGL(lev_ds_store_b16_hi_burst_kernel, grid, block, 0, 0, d_out, repeat, mask, param0);
        } else if (kernel == "lev_cshuffle_lds_kernel") {
            hipLaunchKernelGGL(lev_cshuffle_lds_kernel, grid, block, 0, 0, d_out, repeat, mask, param0);
        } else if (kernel == "lev_valu_rate_kernel") {
            hipLaunchKernelGGL(lev_valu_rate_kernel, grid, block, 0, 0, d_out, repeat, mask, param0);
        } else if (kernel == "lev_wmma_bank_kernel") {
            hipLaunchKernelGGL(lev_wmma_bank_kernel, grid, block, 0, 0, d_out, repeat, mask, param0);
        } else if (kernel == "lev_smem_clause_kernel") {
            hipLaunchKernelGGL(lev_smem_clause_kernel, grid, block, 0, 0, d_out, repeat, mask, param0);
        } else if (kernel == "lev_bar_gl0inv_kernel") {
            hipLaunchKernelGGL(lev_bar_gl0inv_kernel, grid, block, 0, 0, d_out, repeat, mask, param0);
        } else {
            std::fprintf(stderr, "Unknown kernel: %s\n", kernel.c_str());
            std::exit(2);
        }
        check_hip(hipGetLastError(), "launch");
    };

    for (uint32_t w = 0; w < warmup; ++w) {
        launch_one();
        check_hip(hipDeviceSynchronize(), "warmup sync");
    }
    for (uint32_t l = 0; l < launches; ++l) {
        launch_one();
        if (sync_each) {
            check_hip(hipDeviceSynchronize(), "launch sync");
        }
    }
    if (!sync_each) {
        check_hip(hipDeviceSynchronize(), "final sync");
    }

    std::vector<uint32_t> h_out(out_u32, 0);
    check_hip(hipMemcpy(h_out.data(), d_out, out_u32 * sizeof(uint32_t), hipMemcpyDeviceToHost), "memcpy");

    if (kernel != "lev_empty_kernel") {
        uint64_t sum_cy = 0;
        uint32_t active = 0;
        uint32_t min_cy = ~0u, max_cy = 0u;
        uint32_t chk_xor = 0;
        for (uint32_t w = 0; w < total_waves; ++w) {
            uint32_t a = h_out[w * 4u + 0u];
            uint32_t b = h_out[w * 4u + 1u];
            uint32_t c = h_out[w * 4u + 2u];
            uint32_t d = h_out[w * 4u + 3u];
            if (kernel == "lev_wave_launch_skew_kernel" ||
                kernel.find("lev_mwg_") == 0 || is_dealloc) {
                uint32_t dur = b - a;
                sum_cy += dur;
                min_cy = std::min(min_cy, dur);
                max_cy = std::max(max_cy, dur);
                chk_xor ^= d;
                active++;
                if (dump_waves) {
                    uint32_t wv = c & 0x1fu;
                    uint32_t simd = (c >> 8) & 0x3u;
                    uint32_t wgp = (c >> 10) & 0xfu;
                    uint32_t sa = (c >> 16) & 0x1u;
                    uint32_t se = (c >> 18) & 0x7u;
                    std::printf("wave=%u wg=%u w=%u t0=%u t1=%u dur=%u se=%u sa=%u wgp=%u simd=%u slot=%u chk=0x%08x\n",
                                w, w / wg_waves, w % wg_waves, a, b, dur, se, sa, wgp, simd, wv, d);
                }
            } else {
                if (a == 0 && b == 0 && c == 0) continue;
                sum_cy += a;
                min_cy = std::min(min_cy, a);
                max_cy = std::max(max_cy, a);
                chk_xor ^= b;
                active++;
                if (dump_waves) {
                    std::printf("wave=%u cy=%u chk=0x%08x hwid=0x%08x\n", w, a, b, c);
                }
            }
        }
        double mean = active ? static_cast<double>(sum_cy) / active : 0.0;
        std::printf("SUMMARY kernel=%s grid=%u wg=%u repeat=%u param0=%u active=%u mean=%.2f min=%u max=%u chk=0x%08x\n",
                    kernel.c_str(), grid_x, wg_x, repeat, param0, active, mean,
                    active ? min_cy : 0u, max_cy, chk_xor);
    } else {
        std::printf("SUMMARY kernel=%s grid=%u wg=%u launches=%u\n",
                    kernel.c_str(), grid_x, wg_x, launches);
    }

    if (d_dst) check_hip(hipFree(d_dst), "free d_dst");
    check_hip(hipFree(d_out), "free d_out");
    return 0;
}
