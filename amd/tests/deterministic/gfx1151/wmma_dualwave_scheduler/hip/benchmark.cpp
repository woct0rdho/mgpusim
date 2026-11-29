#include "kernel.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kWaveSize = 32;
constexpr uint32_t kWmmaOpsPerRepeatGroup = 8;
constexpr uint32_t kProductsPerWmma = 16;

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

float expectedOutput(const uint32_t repeat_groups)
{
    return static_cast<float>(repeat_groups * kWmmaOpsPerRepeatGroup * kProductsPerWmma);
}

// readSclkMHz reads the DPM-selected SCLK from sysfs. It returns zero when the
// file is unavailable, so the benchmark still works outside this APU.
double readSclkMHz()
{
    std::ifstream input("/sys/class/drm/card0/device/pp_dpm_sclk");
    std::string line;
    while (std::getline(input, line)) {
        if (line.find('*') == std::string::npos) {
            continue;
        }

        const std::size_t colon = line.find(':');
        if (colon == std::string::npos) {
            continue;
        }

        try {
            return std::stod(line.substr(colon + 1));
        } catch (const std::exception&) {
            return 0.0;
        }
    }

    return 0.0;
}

float percentile(std::vector<float> values, const float fraction)
{
    if (values.empty()) {
        return 0.0f;
    }

    std::sort(values.begin(), values.end());
    const std::size_t last = values.size() - 1;
    const std::size_t index = static_cast<std::size_t>(
        std::llround(fraction * static_cast<float>(last)));
    return values[std::min(index, last)];
}

using KernelFn = void (*)(float*, uint32_t);

void launchKernel(KernelFn kernel, uint32_t grid_x, uint32_t wg_x,
                  float* device_out, uint32_t repeat_groups)
{
    void* args[] = {&device_out, &repeat_groups};
    checkHip(hipLaunchKernel(
                 reinterpret_cast<const void*>(kernel),
                 dim3(grid_x, 1, 1),
                 dim3(wg_x, 1, 1),
                 args,
                 0,
                 nullptr),
             "hipLaunchKernel");
}

}  // namespace

int main(int argc, char** argv)
{
    uint32_t repeat_groups = 16384;
    uint32_t wg_x = 256;
    uint32_t grid_x = 1;
    uint32_t warmup = 5;
    uint32_t iters = 50;
    bool valu = false;
    bool valu_chain = false;
    bool valu_novopd = false;
    bool indep2 = false;
    bool indep4 = false;
    bool indep2_valu = false;
    bool indep4_valu = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--repeat-groups") == 0) {
            repeat_groups = parseUintArg(argv, i, argc, "--repeat-groups");
        } else if (std::strcmp(argv[i], "--wg-x") == 0) {
            wg_x = parseUintArg(argv, i, argc, "--wg-x");
        } else if (std::strcmp(argv[i], "--grid-x") == 0) {
            grid_x = parseUintArg(argv, i, argc, "--grid-x");
        } else if (std::strcmp(argv[i], "--warmup") == 0) {
            warmup = parseUintArg(argv, i, argc, "--warmup");
        } else if (std::strcmp(argv[i], "--iters") == 0) {
            iters = parseUintArg(argv, i, argc, "--iters");
        } else if (std::strcmp(argv[i], "--valu") == 0) {
            valu = true;
        } else if (std::strcmp(argv[i], "--valu-chain") == 0) {
            valu_chain = true;
        } else if (std::strcmp(argv[i], "--valu-novopd") == 0) {
            valu_novopd = true;
        } else if (std::strcmp(argv[i], "--indep2") == 0) {
            indep2 = true;
        } else if (std::strcmp(argv[i], "--indep4") == 0) {
            indep4 = true;
        } else if (std::strcmp(argv[i], "--indep2-valu") == 0) {
            indep2_valu = true;
        } else if (std::strcmp(argv[i], "--indep4-valu") == 0) {
            indep4_valu = true;
        } else {
            fail(std::string("unknown argument: ") + argv[i]);
        }
    }

    if (wg_x == 0 || wg_x % kWaveSize != 0 || wg_x > 1024) {
        fail("--wg-x must be a positive multiple of 32 and not exceed 1024");
    }

    if (grid_x == 0 || repeat_groups == 0 || iters == 0) {
        fail("--grid-x, --repeat-groups, and --iters must be positive");
    }

    const size_t thread_count = static_cast<size_t>(grid_x) * wg_x;
    const size_t out_bytes = thread_count * sizeof(float);
    float* device_out = nullptr;
    checkHip(hipMalloc(&device_out, out_bytes), "hipMalloc");

    const KernelFn kernel = indep2_valu
        ? wmma_indep2_valu_scheduler_kernel
        : (indep4_valu
            ? wmma_indep4_valu_scheduler_kernel
            : (indep2
                ? wmma_indep2_scheduler_kernel
                : (indep4
                    ? wmma_indep4_scheduler_kernel
                    : (valu_novopd
                        ? wmma_valu_novopd_scheduler_kernel
                        : (valu_chain
                            ? wmma_valu_chain_scheduler_kernel
                            : (valu ? wmma_valu_scheduler_kernel : wmma_dualwave_scheduler_kernel))))));

    for (uint32_t i = 0; i < warmup; ++i) {
        launchKernel(kernel, grid_x, wg_x, device_out, repeat_groups);
    }
    checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

    const double warm_sclk_mhz = readSclkMHz();

    std::vector<hipEvent_t> starts(iters, nullptr);
    std::vector<hipEvent_t> stops(iters, nullptr);
    for (uint32_t i = 0; i < iters; ++i) {
        checkHip(hipEventCreate(&starts[i]), "hipEventCreate start");
        checkHip(hipEventCreate(&stops[i]), "hipEventCreate stop");
        checkHip(hipEventRecord(starts[i], nullptr), "hipEventRecord start");
        launchKernel(kernel, grid_x, wg_x, device_out, repeat_groups);
        checkHip(hipEventRecord(stops[i], nullptr), "hipEventRecord stop");
    }
    checkHip(hipEventSynchronize(stops.back()), "hipEventSynchronize stop");

    std::vector<float> samples_ms(iters, 0.0f);
    float elapsed_ms = 0.0f;
    for (uint32_t i = 0; i < iters; ++i) {
        checkHip(hipEventElapsedTime(&samples_ms[i], starts[i], stops[i]),
                 "hipEventElapsedTime");
        elapsed_ms += samples_ms[i];
    }

    const double timed_sclk_mhz = readSclkMHz();

    launchKernel(kernel, grid_x, wg_x, device_out, repeat_groups);
    checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize verify");

    std::vector<float> host_out(thread_count, 0.0f);
    checkHip(hipMemcpy(host_out.data(), device_out, out_bytes, hipMemcpyDeviceToHost), "hipMemcpyDtoH");

    const float want = expectedOutput(repeat_groups);
    for (size_t i = 0; i < host_out.size(); ++i) {
        if (host_out[i] == want) {
            continue;
        }

        fail("unexpected output at thread " + std::to_string(i));
    }

    const float avg_ms = elapsed_ms / static_cast<float>(iters);
    const float min_ms = *std::min_element(samples_ms.begin(), samples_ms.end());
    const float max_ms = *std::max_element(samples_ms.begin(), samples_ms.end());

    std::cout << "wmma_dualwave_scheduler benchmark\n"
              << "  grid_x: " << grid_x << "\n"
              << "  wg_x: " << wg_x << "\n"
              << "  repeat_groups: " << repeat_groups << "\n"
              << "  waves_per_wg: " << (wg_x / kWaveSize) << "\n"
              << "  valu_interleave: " << (valu ? "yes" : "no") << "\n"
              << "  valu_chain: " << (valu_chain ? "yes" : "no") << "\n"
              << "  valu_novopd: " << (valu_novopd ? "yes" : "no") << "\n"
              << "  warm_sclk_mhz: " << warm_sclk_mhz << "\n"
              << "  timed_sclk_mhz: " << timed_sclk_mhz << "\n"
              << "  avg ms: " << avg_ms << "\n"
              << "  min ms: " << min_ms << "\n"
              << "  median ms: " << percentile(samples_ms, 0.5f) << "\n"
              << "  p90 ms: " << percentile(samples_ms, 0.9f) << "\n"
              << "  max ms: " << max_ms << "\n"
              << "  expected output: " << want << "\n";

    for (uint32_t i = 0; i < iters; ++i) {
        checkHip(hipEventDestroy(starts[i]), "hipEventDestroy start");
        checkHip(hipEventDestroy(stops[i]), "hipEventDestroy stop");
    }
    checkHip(hipFree(device_out), "hipFree");

    return 0;
}
