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
constexpr uint32_t kWGX = 256;
constexpr uint32_t kWavesPerWG = kWGX / kWaveSize;
constexpr uint32_t kLoadWaveMaskEnableBit = 0x80000000u;
constexpr uint32_t kLoadElementsPerVector = 4;

using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));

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
    return kLoadWaveMaskEnableBit |
        static_cast<uint32_t>(std::strtoul(argv[index], nullptr, 0));
}

__host__ __device__ bool waveRunsLoad(const uint32_t waveInWG, const uint32_t mask)
{
    return ((mask & ~kLoadWaveMaskEnableBit) & (1u << waveInWG)) != 0;
}

__host__ __device__ uint32_t loadWaveCount(const uint32_t mask)
{
    return static_cast<uint32_t>(__builtin_popcount(mask & ~kLoadWaveMaskEnableBit));
}

uint32_t encodeLoadWaveRanks(const uint32_t mask)
{
    uint32_t encoded = 0;
    uint32_t nextRank = 0;
    for (uint32_t wave = 0; wave < kWavesPerWG; ++wave) {
        if (!waveRunsLoad(wave, mask)) {
            continue;
        }

        encoded |= (nextRank & 0xfu) << (wave * 4u);
        ++nextRank;
    }

    return encoded;
}

size_t inputElementCount(
    const uint32_t phase0Groups,
    const uint32_t phase1Groups,
    const uint32_t loadsPerGroup,
    const uint32_t phase0Mask,
    const uint32_t phase1Mask)
{
    const size_t vectors =
        static_cast<size_t>(loadWaveCount(phase0Mask)) * phase0Groups * loadsPerGroup * kWaveSize +
        static_cast<size_t>(loadWaveCount(phase1Mask)) * phase1Groups * loadsPerGroup * kWaveSize;
    return std::max<size_t>(vectors * kLoadElementsPerVector, kLoadElementsPerVector);
}

extern "C" __global__ void overload_latch_probe_kernel(
    float* out,
    const uint32_t* loadIn,
    uint32_t phase0Groups,
    uint32_t phase1Groups,
    uint32_t loadsPerGroup,
    uint32_t phase0Mask,
    uint32_t phase1Mask,
    uint32_t phase0Ranks,
    uint32_t phase1Ranks)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x & (kWaveSize - 1);
    const uint32_t waveInWG = threadIdx.x / kWaveSize;
    const auto* loadVecs = reinterpret_cast<const u32x4_t*>(loadIn);

    float acc = 0.0f;
    size_t phaseBase = 0;

    if (waveRunsLoad(waveInWG, phase0Mask)) {
        const uint32_t rank = (phase0Ranks >> (waveInWG * 4u)) & 0xfu;
        for (uint32_t group = 0; group < phase0Groups; ++group) {
            const size_t groupBase =
                (static_cast<size_t>(rank) * phase0Groups + group) * loadsPerGroup * kWaveSize;
            for (uint32_t loadIdx = 0; loadIdx < loadsPerGroup; ++loadIdx) {
                const u32x4_t loaded = loadVecs[groupBase + loadIdx * kWaveSize + lane];
                acc += static_cast<float>(loaded[0] + loaded[1] + loaded[2] + loaded[3]);
            }
        }
    }

    phaseBase =
        static_cast<size_t>(loadWaveCount(phase0Mask)) * phase0Groups * loadsPerGroup * kWaveSize;
    if (waveRunsLoad(waveInWG, phase1Mask)) {
        const uint32_t rank = (phase1Ranks >> (waveInWG * 4u)) & 0xfu;
        for (uint32_t group = 0; group < phase1Groups; ++group) {
            const size_t groupBase = phaseBase +
                (static_cast<size_t>(rank) * phase1Groups + group) * loadsPerGroup * kWaveSize;
            for (uint32_t loadIdx = 0; loadIdx < loadsPerGroup; ++loadIdx) {
                const u32x4_t loaded = loadVecs[groupBase + loadIdx * kWaveSize + lane];
                acc += static_cast<float>(loaded[0] + loaded[1] + loaded[2] + loaded[3]);
            }
        }
    }

    out[tid] = acc;
}

float expectedOutput(
    const uint32_t tid,
    const uint32_t phase0Groups,
    const uint32_t phase1Groups,
    const uint32_t loadsPerGroup,
    const uint32_t phase0Mask,
    const uint32_t phase1Mask)
{
    const uint32_t waveInWG = (tid % kWGX) / kWaveSize;
    uint32_t totalGroups = 0;
    if (waveRunsLoad(waveInWG, phase0Mask)) {
        totalGroups += phase0Groups;
    }
    if (waveRunsLoad(waveInWG, phase1Mask)) {
        totalGroups += phase1Groups;
    }

    return static_cast<float>(totalGroups * loadsPerGroup * kLoadElementsPerVector);
}

}  // namespace

int main(int argc, char** argv)
{
	uint32_t phase0Groups = 8192;
	uint32_t phase1Groups = 8192;
	uint32_t loadsPerGroup = 1;
	uint32_t warmup = 10;
	uint32_t iters = 100;
	uint32_t phase0Mask = kLoadWaveMaskEnableBit | 0x0fu;
	uint32_t phase1Mask = kLoadWaveMaskEnableBit | 0x1fu;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--phase0-groups") == 0) {
            phase0Groups = parseUintArg(argv, i, argc, "--phase0-groups");
        } else if (std::strcmp(argv[i], "--phase1-groups") == 0) {
            phase1Groups = parseUintArg(argv, i, argc, "--phase1-groups");
        } else if (std::strcmp(argv[i], "--loads-per-group") == 0) {
            loadsPerGroup = parseUintArg(argv, i, argc, "--loads-per-group");
        } else if (std::strcmp(argv[i], "--warmup") == 0) {
            warmup = parseUintArg(argv, i, argc, "--warmup");
        } else if (std::strcmp(argv[i], "--iters") == 0) {
            iters = parseUintArg(argv, i, argc, "--iters");
        } else if (std::strcmp(argv[i], "--phase0-mask") == 0) {
            phase0Mask = parseMaskArg(argv, i, argc, "--phase0-mask");
        } else if (std::strcmp(argv[i], "--phase1-mask") == 0) {
            phase1Mask = parseMaskArg(argv, i, argc, "--phase1-mask");
        } else {
            fail(std::string("unknown argument: ") + argv[i]);
        }
    }

    if (loadsPerGroup == 0 || warmup == 0 || iters == 0) {
        fail("--loads-per-group, --warmup, and --iters must be positive");
    }

    const uint32_t rawPhase0Mask = phase0Mask & ~kLoadWaveMaskEnableBit;
    const uint32_t rawPhase1Mask = phase1Mask & ~kLoadWaveMaskEnableBit;
    if (rawPhase0Mask >= (1u << kWavesPerWG) || rawPhase1Mask >= (1u << kWavesPerWG)) {
        fail("phase masks must use only the low 8 bits");
    }

    const uint32_t phase0Ranks = encodeLoadWaveRanks(phase0Mask);
    const uint32_t phase1Ranks = encodeLoadWaveRanks(phase1Mask);
    const size_t threadCount = kWGX;
    const size_t inElems = inputElementCount(
        phase0Groups, phase1Groups, loadsPerGroup, phase0Mask, phase1Mask);

    std::vector<uint32_t> hostIn(inElems, 1);
    std::vector<float> hostOut(threadCount, 0.0f);
    uint32_t* deviceIn = nullptr;
    float* deviceOut = nullptr;
    checkHip(hipMalloc(&deviceIn, inElems * sizeof(uint32_t)), "hipMalloc input");
    checkHip(hipMalloc(&deviceOut, threadCount * sizeof(float)), "hipMalloc output");
    checkHip(
        hipMemcpy(deviceIn, hostIn.data(), inElems * sizeof(uint32_t), hipMemcpyHostToDevice),
        "hipMemcpyHtoD input");

    for (uint32_t i = 0; i < warmup; ++i) {
        hipLaunchKernelGGL(
            overload_latch_probe_kernel,
            dim3(1, 1, 1),
            dim3(kWGX, 1, 1),
            0,
            nullptr,
            deviceOut,
            deviceIn,
            phase0Groups,
            phase1Groups,
            loadsPerGroup,
            phase0Mask,
            phase1Mask,
            phase0Ranks,
            phase1Ranks);
    }
    checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize warmup");

    hipEvent_t start = nullptr;
    hipEvent_t stop = nullptr;
    checkHip(hipEventCreate(&start), "hipEventCreate start");
    checkHip(hipEventCreate(&stop), "hipEventCreate stop");

    checkHip(hipEventRecord(start, nullptr), "hipEventRecord start");
    for (uint32_t i = 0; i < iters; ++i) {
        hipLaunchKernelGGL(
            overload_latch_probe_kernel,
            dim3(1, 1, 1),
            dim3(kWGX, 1, 1),
            0,
            nullptr,
            deviceOut,
            deviceIn,
            phase0Groups,
            phase1Groups,
            loadsPerGroup,
            phase0Mask,
            phase1Mask,
            phase0Ranks,
            phase1Ranks);
    }
    checkHip(hipEventRecord(stop, nullptr), "hipEventRecord stop");
    checkHip(hipEventSynchronize(stop), "hipEventSynchronize stop");

    float elapsedMs = 0.0f;
    checkHip(hipEventElapsedTime(&elapsedMs, start, stop), "hipEventElapsedTime");

    hipLaunchKernelGGL(
        overload_latch_probe_kernel,
        dim3(1, 1, 1),
        dim3(kWGX, 1, 1),
        0,
        nullptr,
        deviceOut,
        deviceIn,
        phase0Groups,
        phase1Groups,
        loadsPerGroup,
        phase0Mask,
        phase1Mask,
        phase0Ranks,
        phase1Ranks);
    checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize verify");
    checkHip(
        hipMemcpy(hostOut.data(), deviceOut, threadCount * sizeof(float), hipMemcpyDeviceToHost),
        "hipMemcpyDtoH output");

    for (uint32_t tid = 0; tid < threadCount; ++tid) {
        if (hostOut[tid] == expectedOutput(
                tid,
                phase0Groups,
                phase1Groups,
                loadsPerGroup,
                phase0Mask,
                phase1Mask)) {
            continue;
        }

        fail("unexpected output at thread " + std::to_string(tid));
    }

    std::cout << "overload_latch_probe\n"
              << "  phase0_groups: " << phase0Groups << "\n"
              << "  phase1_groups: " << phase1Groups << "\n"
              << "  loads_per_group: " << loadsPerGroup << "\n"
              << "  phase0_mask: 0x" << std::hex << rawPhase0Mask << std::dec << "\n"
              << "  phase1_mask: 0x" << std::hex << rawPhase1Mask << std::dec << "\n"
              << "  avg ms: " << (elapsedMs / static_cast<float>(iters)) << "\n";

    checkHip(hipEventDestroy(start), "hipEventDestroy start");
    checkHip(hipEventDestroy(stop), "hipEventDestroy stop");
    checkHip(hipFree(deviceIn), "hipFree input");
    checkHip(hipFree(deviceOut), "hipFree output");

    return 0;
}
