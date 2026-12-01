#include "kernel.h"

#include <hip/hip_fp16.h>

namespace {

using fp16x16_t = uint16_t __attribute__((ext_vector_type(16)));
using fp32x8_t = float __attribute__((ext_vector_type(8)));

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

}  // namespace

extern "C" __global__ void wmma_dualwave_scheduler_kernel(
    float* out,
    uint32_t repeat_groups)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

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

extern "C" __global__ void wmma_valu_scheduler_kernel(
    float* out,
    uint32_t repeat_groups)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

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

    float s0 = float(tid), s1 = float(tid), s2 = float(tid), s3 = float(tid);
    float s4 = float(tid), s5 = float(tid), s6 = float(tid), s7 = float(tid);

    #pragma unroll 1
    for (uint32_t group = 0; group < repeat_groups; ++group) {
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        s0 += 1.0f;
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        s1 += 1.0f;
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        s2 += 1.0f;
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        s3 += 1.0f;
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        s4 += 1.0f;
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        s5 += 1.0f;
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        s6 += 1.0f;
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        s7 += 1.0f;
    }

    asm volatile("" :: "v"(s0), "v"(s1), "v"(s2), "v"(s3),
                       "v"(s4), "v"(s5), "v"(s6), "v"(s7));
    out[tid] = c_frag[0];
}

extern "C" __global__ void wmma_valu_chain_scheduler_kernel(
    float* out,
    uint32_t repeat_groups)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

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
    float s = float(tid);

    #pragma unroll 1
    for (uint32_t group = 0; group < repeat_groups; ++group) {
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        s += 1.0f;
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        s += 1.0f;
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        s += 1.0f;
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        s += 1.0f;
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        s += 1.0f;
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        s += 1.0f;
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        s += 1.0f;
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        s += 1.0f;
    }

    asm volatile("" :: "v"(s));
    out[tid] = c_frag[0];
}

extern "C" __global__ void wmma_valu_novopd_scheduler_kernel(
    float* out,
    uint32_t repeat_groups)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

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
    float one = 1.0f;
    float s0 = float(tid), s1 = float(tid), s2 = float(tid), s3 = float(tid);
    float s4 = float(tid), s5 = float(tid), s6 = float(tid), s7 = float(tid);

    #pragma unroll 1
    for (uint32_t group = 0; group < repeat_groups; ++group) {
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        asm volatile("v_add_f32 %0, %0, %1" : "+v"(s0) : "v"(one));
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        asm volatile("v_add_f32 %0, %0, %1" : "+v"(s1) : "v"(one));
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        asm volatile("v_add_f32 %0, %0, %1" : "+v"(s2) : "v"(one));
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        asm volatile("v_add_f32 %0, %0, %1" : "+v"(s3) : "v"(one));
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        asm volatile("v_add_f32 %0, %0, %1" : "+v"(s4) : "v"(one));
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        asm volatile("v_add_f32 %0, %0, %1" : "+v"(s5) : "v"(one));
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        asm volatile("v_add_f32 %0, %0, %1" : "+v"(s6) : "v"(one));
        c_frag = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c_frag);
        asm volatile("v_add_f32 %0, %0, %1" : "+v"(s7) : "v"(one));
    }

    asm volatile("" :: "v"(s0), "v"(s1), "v"(s2), "v"(s3),
                       "v"(s4), "v"(s5), "v"(s6), "v"(s7));
    out[tid] = c_frag[0];
}

extern "C" __global__ void wmma_indep2_scheduler_kernel(
    float* out,
    uint32_t repeat_groups)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    half reg_a[16];
    half reg_b[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        reg_a[i] = static_cast<half>(1.0f);
        reg_b[i] = static_cast<half>(1.0f);
    }

    const fp16x16_t a_frag = *reinterpret_cast<const fp16x16_t*>(reg_a);
    const fp16x16_t b_frag = *reinterpret_cast<const fp16x16_t*>(reg_b);
    fp32x8_t c0 = {}, c1 = {};

    #pragma unroll 1
    for (uint32_t group = 0; group < repeat_groups; ++group) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
    }

    out[tid] = c0[0] + c1[0];
}

extern "C" __global__ void wmma_indep4_scheduler_kernel(
    float* out,
    uint32_t repeat_groups)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    half reg_a[16];
    half reg_b[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        reg_a[i] = static_cast<half>(1.0f);
        reg_b[i] = static_cast<half>(1.0f);
    }

    const fp16x16_t a_frag = *reinterpret_cast<const fp16x16_t*>(reg_a);
    const fp16x16_t b_frag = *reinterpret_cast<const fp16x16_t*>(reg_b);
    fp32x8_t c0 = {}, c1 = {}, c2 = {}, c3 = {};

    #pragma unroll 1
    for (uint32_t group = 0; group < repeat_groups; ++group) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c2);
        c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c3);
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c2);
        c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c3);
    }

    out[tid] = c0[0] + c1[0] + c2[0] + c3[0];
}

extern "C" __global__ void wmma_indep2_valu_scheduler_kernel(
    float* out,
    uint32_t repeat_groups)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    half reg_a[16];
    half reg_b[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        reg_a[i] = static_cast<half>(1.0f);
        reg_b[i] = static_cast<half>(1.0f);
    }

    const fp16x16_t a_frag = *reinterpret_cast<const fp16x16_t*>(reg_a);
    const fp16x16_t b_frag = *reinterpret_cast<const fp16x16_t*>(reg_b);
    fp32x8_t c0 = {}, c1 = {};
    float s0 = tid, s1 = tid, s2 = tid, s3 = tid;
    float s4 = tid, s5 = tid, s6 = tid, s7 = tid;

    #pragma unroll 1
    for (uint32_t group = 0; group < repeat_groups; ++group) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
        s0 += 1.0f;
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
        s1 += 1.0f;
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
        s2 += 1.0f;
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
        s3 += 1.0f;
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
        s4 += 1.0f;
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
        s5 += 1.0f;
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
        s6 += 1.0f;
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
        s7 += 1.0f;
    }

    asm volatile("" :: "v"(s0), "v"(s1), "v"(s2), "v"(s3),
                       "v"(s4), "v"(s5), "v"(s6), "v"(s7));
    out[tid] = c0[0] + c1[0];
}

extern "C" __global__ void wmma_indep4_valu_scheduler_kernel(
    float* out,
    uint32_t repeat_groups)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    half reg_a[16];
    half reg_b[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        reg_a[i] = static_cast<half>(1.0f);
        reg_b[i] = static_cast<half>(1.0f);
    }

    const fp16x16_t a_frag = *reinterpret_cast<const fp16x16_t*>(reg_a);
    const fp16x16_t b_frag = *reinterpret_cast<const fp16x16_t*>(reg_b);
    fp32x8_t c0 = {}, c1 = {}, c2 = {}, c3 = {};
    float s0 = tid, s1 = tid, s2 = tid, s3 = tid;
    float s4 = tid, s5 = tid, s6 = tid, s7 = tid;

    #pragma unroll 1
    for (uint32_t group = 0; group < repeat_groups; ++group) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
        s0 += 1.0f;
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
        s1 += 1.0f;
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c2);
        s2 += 1.0f;
        c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c3);
        s3 += 1.0f;
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
        s4 += 1.0f;
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c1);
        s5 += 1.0f;
        c2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c2);
        s6 += 1.0f;
        c3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c3);
        s7 += 1.0f;
    }

    asm volatile("" :: "v"(s0), "v"(s1), "v"(s2), "v"(s3),
                       "v"(s4), "v"(s5), "v"(s6), "v"(s7));
    out[tid] = c0[0] + c1[0] + c2[0] + c3[0];
}

#include "kernel_study2.inc"

extern "C" __global__ void wmma_dab_chain_scheduler_kernel(
    float* out,
    uint32_t repeat_groups)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;

    half reg_a[16];
    half reg_b[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        reg_a[i] = static_cast<half>(0.0f);
        reg_b[i] = static_cast<half>(1.0f);
    }

    const fp16x16_t a_frag = *reinterpret_cast<const fp16x16_t*>(reg_a);
    const fp16x16_t b_frag = *reinterpret_cast<const fp16x16_t*>(reg_b);
    // Pack two fp16 1.0h values (0x3c003c00) into each lane element of c0 so
    // c0 = WMMA(0, 1, c0) preserves c0 across iterations and a_from_d feeds
    // sixteen 1.0h elements into c1 without overflowing fp16.
    const uint32_t packed_ones_bits = 0x3c003c00u;
    float packed_ones = 0.0f;
    __builtin_memcpy(&packed_ones, &packed_ones_bits, sizeof(packed_ones));
    fp32x8_t c0 = {
        packed_ones, packed_ones, packed_ones, packed_ones,
        packed_ones, packed_ones, packed_ones, packed_ones,
    };
    fp32x8_t c1 = {};

    #pragma unroll 1
    for (uint32_t group = 0; group < repeat_groups; ++group) {
        c0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, c0);
        const fp16x16_t a_from_d = *reinterpret_cast<const fp16x16_t*>(&c0);
        c1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_from_d, b_frag, c1);
    }

    out[tid] = c1[0];
}
