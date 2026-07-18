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
