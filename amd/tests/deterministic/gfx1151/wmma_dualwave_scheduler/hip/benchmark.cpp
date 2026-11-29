#include "kernel.h"

#include <hip/hip_runtime.h>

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

}  // namespace

int main(int argc, char** argv)
{
    uint32_t repeat_groups = 16384;
    uint32_t wg_x = 256;
    uint32_t grid_x = 1;
    uint32_t warmup = 5;
    uint32_t iters = 50;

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

    for (uint32_t i = 0; i < warmup; ++i) {
        hipLaunchKernelGGL(
            wmma_dualwave_scheduler_kernel,
            dim3(grid_x, 1, 1),
            dim3(wg_x, 1, 1),
            0,
            nullptr,
            device_out,
            repeat_groups);
    }
    checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    checkHip(hipEventCreate(&start), "hipEventCreate start");
    checkHip(hipEventCreate(&stop), "hipEventCreate stop");

    checkHip(hipEventRecord(start, nullptr), "hipEventRecord start");
    for (uint32_t i = 0; i < iters; ++i) {
        hipLaunchKernelGGL(
            wmma_dualwave_scheduler_kernel,
            dim3(grid_x, 1, 1),
            dim3(wg_x, 1, 1),
            0,
            nullptr,
            device_out,
            repeat_groups);
    }
    checkHip(hipEventRecord(stop, nullptr), "hipEventRecord stop");
    checkHip(hipEventSynchronize(stop), "hipEventSynchronize stop");

    float elapsed_ms = 0.0f;
    checkHip(hipEventElapsedTime(&elapsed_ms, start, stop), "hipEventElapsedTime");

    hipLaunchKernelGGL(
        wmma_dualwave_scheduler_kernel,
        dim3(grid_x, 1, 1),
        dim3(wg_x, 1, 1),
        0,
        nullptr,
        device_out,
        repeat_groups);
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

    std::cout << "wmma_dualwave_scheduler benchmark\n"
              << "  grid_x: " << grid_x << "\n"
              << "  wg_x: " << wg_x << "\n"
              << "  repeat_groups: " << repeat_groups << "\n"
              << "  waves_per_wg: " << (wg_x / kWaveSize) << "\n"
              << "  avg ms: " << (elapsed_ms / static_cast<float>(iters)) << "\n"
              << "  expected output: " << want << "\n";

    checkHip(hipEventDestroy(start), "hipEventDestroy start");
    checkHip(hipEventDestroy(stop), "hipEventDestroy stop");
    checkHip(hipFree(device_out), "hipFree");

    return 0;
}
