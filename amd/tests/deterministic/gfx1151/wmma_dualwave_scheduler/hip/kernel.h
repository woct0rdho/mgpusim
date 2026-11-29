#pragma once

#include <hip/hip_runtime.h>

extern "C" __global__ void wmma_dualwave_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_valu_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_valu_chain_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_valu_novopd_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_indep2_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_indep4_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_indep2_valu_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_indep4_valu_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_ratio_k0_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_ratio_vop2_k1_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_ratio_vop2_k2_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_ratio_vop2_k4_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_ratio_vop2_k8_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_ratio_vop2_k16_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_ratio_vop2_k24_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_ratio_vop2_k32_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_ratio_vopd_k2_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_ratio_vopd_k4_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_ratio_vopd_k8_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_ratio_vopd_k16_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_ratio_vopd_k24_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_ratio_vopd_k32_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);

extern "C" __global__ void wmma_dab_chain_scheduler_kernel(
    float* out,
    uint32_t repeat_groups);
