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
