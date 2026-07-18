#pragma once

#include <hip/hip_runtime.h>

enum LoadWMMADualwaveMode : uint32_t {
    kLoadWMMADualwaveModeOverlap = 0,
    kLoadWMMADualwaveModeWMMAOnly = 1,
    kLoadWMMADualwaveModeLoadOnly = 2,
};

extern "C" __global__ void load_wmma_dualwave_scheduler_kernel(
    float* out,
    const uint32_t* load_in,
    uint32_t repeat_groups,
    uint32_t mode,
    uint32_t loads_per_group,
    uint32_t load_wave_count,
    uint32_t load_wave_mask,
    uint32_t load_wave_ranks);
