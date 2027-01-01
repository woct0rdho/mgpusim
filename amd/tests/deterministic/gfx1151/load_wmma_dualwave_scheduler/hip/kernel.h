#pragma once

#include <hip/hip_runtime.h>

enum LoadWMMADualwaveMode : uint32_t {
    kLoadWMMADualwaveModeOverlap = 0,
    kLoadWMMADualwaveModeWMMAOnly = 1,
    kLoadWMMADualwaveModeLoadOnly = 2,
    kLoadWMMADualwaveModeStaged = 3,
    kLoadWMMADualwaveModePipelined = 4,
};

enum LoadWMMASchedulePolicy : uint32_t {
    kLoadWMMAScheduleLockstep = 0,
    kLoadWMMAScheduleDephase = 1,
    kLoadWMMAScheduleClause = 2,
    kLoadWMMAScheduleSetprio = 3,
    kLoadWMMAScheduleSleepWakeup = 4,
    kLoadWMMASchedulePartialWait = 5,
};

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
    uint32_t schedule_policy);

using LoadWMMAPipelinedKernelFn = void (*)(
    float* out,
    const uint32_t* load_in,
    uint32_t repeat_groups,
    uint32_t load_wave_count,
    uint32_t load_wave_mask,
    uint32_t load_wave_ranks,
    uint32_t lds_pitch,
    uint32_t schedule_policy,
    uint32_t ring_groups);

#define DECLARE_PIPE_KERNEL(L, W, SUFFIX)                              \
    extern "C" __global__ void load_wmma_pipe_l##L##_w##W##_##SUFFIX(  \
        float* out,                                                    \
        const uint32_t* load_in,                                       \
        uint32_t repeat_groups,                                        \
        uint32_t load_wave_count,                                      \
        uint32_t load_wave_mask,                                       \
        uint32_t load_wave_ranks,                                      \
        uint32_t lds_pitch,                                            \
        uint32_t schedule_policy,                                      \
        uint32_t ring_groups)

#define DECLARE_PIPE_FOR_L(L)          \
    DECLARE_PIPE_KERNEL(L, 1, std);    \
    DECLARE_PIPE_KERNEL(L, 2, std);    \
    DECLARE_PIPE_KERNEL(L, 4, std);    \
    DECLARE_PIPE_KERNEL(L, 8, std);    \
    DECLARE_PIPE_KERNEL(L, 1, clause); \
    DECLARE_PIPE_KERNEL(L, 2, clause); \
    DECLARE_PIPE_KERNEL(L, 4, clause); \
    DECLARE_PIPE_KERNEL(L, 8, clause); \
    DECLARE_PIPE_KERNEL(L, 1, partial);\
    DECLARE_PIPE_KERNEL(L, 2, partial);\
    DECLARE_PIPE_KERNEL(L, 4, partial);\
    DECLARE_PIPE_KERNEL(L, 8, partial)

DECLARE_PIPE_FOR_L(1);
DECLARE_PIPE_FOR_L(2);
DECLARE_PIPE_FOR_L(4);
DECLARE_PIPE_FOR_L(8);

#undef DECLARE_PIPE_FOR_L
#undef DECLARE_PIPE_KERNEL
