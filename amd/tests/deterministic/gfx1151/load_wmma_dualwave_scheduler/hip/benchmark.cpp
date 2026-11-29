#include "kernel.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kWaveSize = 32;
constexpr uint32_t kWGX = 256;
constexpr uint32_t kWmmaOpsPerRepeatGroup = 8;
constexpr uint32_t kProductsPerWmma = 16;
constexpr uint32_t kLoadElementsPerVector = 4;
constexpr int kDefaultLoadWaveCount = -1;
constexpr uint32_t kLoadWaveMaskEnableBit = 0x80000000u;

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

uint32_t parseUintArg(char** argv, int& index, int argc, const char* flag)
{
    if (index + 1 >= argc) {
        fail(std::string(flag) + " requires a value");
    }

    ++index;
    return static_cast<uint32_t>(std::strtoul(argv[index], nullptr, 10));
}

uint32_t parseMaskArg(char** argv, int& index, int argc, const char* flag)
{
    if (index + 1 >= argc) {
        fail(std::string(flag) + " requires a value");
    }

    ++index;
    return static_cast<uint32_t>(std::strtoul(argv[index], nullptr, 0));
}

LoadWMMADualwaveMode parseModeArg(const char* raw)
{
    if (std::strcmp(raw, "overlap") == 0) {
        return kLoadWMMADualwaveModeOverlap;
    }
    if (std::strcmp(raw, "wmma-only") == 0) {
        return kLoadWMMADualwaveModeWMMAOnly;
    }
    if (std::strcmp(raw, "load-only") == 0) {
        return kLoadWMMADualwaveModeLoadOnly;
    }

    fail(std::string("unknown mode: ") + raw);
}

const char* modeName(const LoadWMMADualwaveMode mode)
{
    switch (mode) {
    case kLoadWMMADualwaveModeOverlap:
        return "overlap";
    case kLoadWMMADualwaveModeWMMAOnly:
        return "wmma-only";
    case kLoadWMMADualwaveModeLoadOnly:
        return "load-only";
    default:
        return "unknown";
    }
}

bool waveRunsLoad(
    const uint32_t wave_in_wg,
    const uint32_t load_wave_count,
    const uint32_t load_wave_mask)
{
    if ((load_wave_mask & kLoadWaveMaskEnableBit) != 0) {
        return ((load_wave_mask & ~kLoadWaveMaskEnableBit) & (1u << wave_in_wg)) != 0;
    }

    return wave_in_wg < load_wave_count;
}

uint32_t loadWavesPerWorkgroup(
    const uint32_t waves_per_wg,
    const LoadWMMADualwaveMode mode,
    const int load_wave_count,
    const uint32_t load_wave_mask)
{
    if ((load_wave_mask & kLoadWaveMaskEnableBit) != 0) {
        return static_cast<uint32_t>(__builtin_popcount(load_wave_mask & ~kLoadWaveMaskEnableBit));
    }

    if (load_wave_count != kDefaultLoadWaveCount) {
        if (load_wave_count < 0 || load_wave_count > static_cast<int>(waves_per_wg)) {
            fail("--load-wave-count must be between 0 and " + std::to_string(waves_per_wg));
        }

        return static_cast<uint32_t>(load_wave_count);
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

uint32_t encodeLoadWaveRanks(
    const uint32_t waves_per_wg,
    const LoadWMMADualwaveMode mode,
    const int load_wave_count,
    const uint32_t load_wave_mask)
{
    uint32_t encoded = 0;
    uint32_t next_rank = 0;
    const uint32_t active_load_waves = loadWavesPerWorkgroup(waves_per_wg, mode, load_wave_count, load_wave_mask);
    for (uint32_t wave = 0; wave < waves_per_wg; ++wave) {
        if (!waveRunsLoad(wave, active_load_waves, load_wave_mask)) {
            continue;
        }

        encoded |= (next_rank & 0xfu) << (wave * 4u);
        ++next_rank;
    }

    return encoded;
}

size_t inputElementCount(
    const uint32_t grid_x,
    const uint32_t repeat_groups,
    const uint32_t loads_per_group,
    const LoadWMMADualwaveMode mode,
    const int load_wave_count,
    const uint32_t load_wave_mask)
{
    const uint32_t waves_per_wg = kWGX / kWaveSize;
    const uint32_t load_waves_per_wg =
        loadWavesPerWorkgroup(waves_per_wg, mode, load_wave_count, load_wave_mask);
    if (load_waves_per_wg == 0) {
        return kLoadElementsPerVector;
    }

    const size_t vector_count = static_cast<size_t>(grid_x) * load_waves_per_wg * repeat_groups *
        loads_per_group * kWaveSize;
    return vector_count * kLoadElementsPerVector;
}

float expectedOutput(
    const size_t tid,
    const uint32_t repeat_groups,
    const uint32_t loads_per_group,
    const LoadWMMADualwaveMode mode,
    const int load_wave_count,
    const uint32_t load_wave_mask)
{
    const uint32_t wave_in_wg = (tid % kWGX) / kWaveSize;
    const uint32_t waves_per_wg = kWGX / kWaveSize;
    const uint32_t load_waves_per_wg =
        loadWavesPerWorkgroup(waves_per_wg, mode, load_wave_count, load_wave_mask);
    if (waveRunsLoad(wave_in_wg, load_waves_per_wg, load_wave_mask)) {
        return static_cast<float>(repeat_groups * loads_per_group * kLoadElementsPerVector);
    }

    if (mode == kLoadWMMADualwaveModeLoadOnly) {
        return 0.0f;
    }

    return static_cast<float>(repeat_groups * kWmmaOpsPerRepeatGroup * kProductsPerWmma);
}

}  // namespace

int main(int argc, char** argv)
{
    uint32_t repeat_groups = 16384;
    uint32_t loads_per_group = 1;
    uint32_t grid_x = 1;
    uint32_t warmup = 5;
    uint32_t iters = 50;
    int load_wave_count = kDefaultLoadWaveCount;
    uint32_t load_wave_mask = 0;
    auto mode = kLoadWMMADualwaveModeOverlap;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--repeat-groups") == 0) {
            repeat_groups = parseUintArg(argv, i, argc, "--repeat-groups");
        } else if (std::strcmp(argv[i], "--loads-per-group") == 0) {
            loads_per_group = parseUintArg(argv, i, argc, "--loads-per-group");
        } else if (std::strcmp(argv[i], "--grid-x") == 0) {
            grid_x = parseUintArg(argv, i, argc, "--grid-x");
        } else if (std::strcmp(argv[i], "--warmup") == 0) {
            warmup = parseUintArg(argv, i, argc, "--warmup");
        } else if (std::strcmp(argv[i], "--iters") == 0) {
            iters = parseUintArg(argv, i, argc, "--iters");
        } else if (std::strcmp(argv[i], "--mode") == 0) {
            if (i + 1 >= argc) {
                fail("--mode requires a value");
            }

            mode = parseModeArg(argv[++i]);
        } else if (std::strcmp(argv[i], "--load-wave-count") == 0) {
            load_wave_count = static_cast<int>(parseUintArg(argv, i, argc, "--load-wave-count"));
        } else if (std::strcmp(argv[i], "--load-wave-mask") == 0) {
            load_wave_mask = kLoadWaveMaskEnableBit | parseMaskArg(argv, i, argc, "--load-wave-mask");
        } else {
            fail(std::string("unknown argument: ") + argv[i]);
        }
    }

    if (grid_x == 0 || repeat_groups == 0 || loads_per_group == 0 || iters == 0) {
        fail("--grid-x, --repeat-groups, --loads-per-group, and --iters must be positive");
    }

    const size_t thread_count = static_cast<size_t>(grid_x) * kWGX;
    const size_t out_bytes = thread_count * sizeof(float);
    if ((load_wave_mask & ~kLoadWaveMaskEnableBit) >= (1u << (kWGX / kWaveSize))) {
        fail("--load-wave-mask must use only the low 8 bits");
    }

    const uint32_t load_waves_per_wg =
        loadWavesPerWorkgroup(kWGX / kWaveSize, mode, load_wave_count, load_wave_mask);
    const uint32_t load_wave_ranks =
        encodeLoadWaveRanks(kWGX / kWaveSize, mode, load_wave_count, load_wave_mask);
    const size_t in_elems =
        inputElementCount(grid_x, repeat_groups, loads_per_group, mode, load_wave_count, load_wave_mask);
    const size_t in_bytes = in_elems * sizeof(uint32_t);

    std::vector<uint32_t> host_in(in_elems, 1);
    uint32_t* device_in = nullptr;
    float* device_out = nullptr;
    checkHip(hipMalloc(&device_in, in_bytes), "hipMalloc input");
    checkHip(hipMalloc(&device_out, out_bytes), "hipMalloc output");
    checkHip(hipMemcpy(device_in, host_in.data(), in_bytes, hipMemcpyHostToDevice), "hipMemcpyHtoD input");

    for (uint32_t i = 0; i < warmup; ++i) {
        hipLaunchKernelGGL(
            load_wmma_dualwave_scheduler_kernel,
            dim3(grid_x, 1, 1),
            dim3(kWGX, 1, 1),
            0,
            nullptr,
            device_out,
            device_in,
            repeat_groups,
            static_cast<uint32_t>(mode),
            loads_per_group,
            load_waves_per_wg,
            load_wave_mask,
            load_wave_ranks);
    }
    checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    checkHip(hipEventCreate(&start), "hipEventCreate start");
    checkHip(hipEventCreate(&stop), "hipEventCreate stop");

    checkHip(hipEventRecord(start, nullptr), "hipEventRecord start");
    for (uint32_t i = 0; i < iters; ++i) {
        hipLaunchKernelGGL(
            load_wmma_dualwave_scheduler_kernel,
            dim3(grid_x, 1, 1),
            dim3(kWGX, 1, 1),
            0,
            nullptr,
            device_out,
            device_in,
            repeat_groups,
            static_cast<uint32_t>(mode),
            loads_per_group,
            load_waves_per_wg,
            load_wave_mask,
            load_wave_ranks);
    }
    checkHip(hipEventRecord(stop, nullptr), "hipEventRecord stop");
    checkHip(hipEventSynchronize(stop), "hipEventSynchronize stop");

    float elapsed_ms = 0.0f;
    checkHip(hipEventElapsedTime(&elapsed_ms, start, stop), "hipEventElapsedTime");

    hipLaunchKernelGGL(
        load_wmma_dualwave_scheduler_kernel,
        dim3(grid_x, 1, 1),
        dim3(kWGX, 1, 1),
        0,
        nullptr,
        device_out,
        device_in,
        repeat_groups,
        static_cast<uint32_t>(mode),
        loads_per_group,
        load_waves_per_wg,
        load_wave_mask,
        load_wave_ranks);
    checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize verify");

    std::vector<float> host_out(thread_count, 0.0f);
    checkHip(hipMemcpy(host_out.data(), device_out, out_bytes, hipMemcpyDeviceToHost), "hipMemcpyDtoH");

    for (size_t i = 0; i < host_out.size(); ++i) {
        if (host_out[i] == expectedOutput(
                i,
                repeat_groups,
                loads_per_group,
                mode,
                load_wave_count,
                load_wave_mask)) {
            continue;
        }

        fail("unexpected output at thread " + std::to_string(i));
    }

    std::cout << "load_wmma_dualwave_scheduler benchmark\n"
              << "  mode: " << modeName(mode) << "\n"
              << "  grid_x: " << grid_x << "\n"
              << "  wg_x: " << kWGX << "\n"
              << "  repeat_groups: " << repeat_groups << "\n"
              << "  loads_per_group: " << loads_per_group << "\n"
              << "  load_wave_count: " << load_waves_per_wg << "\n"
              << "  load_wave_mask: 0x" << std::hex << (load_wave_mask & ~kLoadWaveMaskEnableBit) << std::dec << "\n"
              << "  load_input_bytes: " << in_bytes << "\n"
              << "  avg ms: " << (elapsed_ms / static_cast<float>(iters)) << "\n";

    checkHip(hipEventDestroy(start), "hipEventDestroy start");
    checkHip(hipEventDestroy(stop), "hipEventDestroy stop");
    checkHip(hipFree(device_in), "hipFree input");
    checkHip(hipFree(device_out), "hipFree output");

    return 0;
}
