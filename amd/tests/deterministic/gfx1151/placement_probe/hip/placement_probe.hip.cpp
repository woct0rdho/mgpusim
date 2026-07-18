#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

constexpr uint32_t kWaveSize = 32;
constexpr uint32_t kWGX = 256;
constexpr uint32_t kWavesPerWG = kWGX / kWaveSize;
constexpr uint32_t kLoadElementsPerVector = 4;
constexpr uint32_t kWMMAOpsPerRepeatGroup = 8;
constexpr uint32_t kWMMAProductsPerOp = 16;
constexpr uint32_t kLoadWaveMaskEnableBit = 0x80000000u;
constexpr int kDefaultLoadWaveCount = -1;
constexpr uint32_t kHWRegHWID1 = 0xF817u;
constexpr uint32_t kHWRegHWID2 = 0xF818u;

using fp16x16_t = uint16_t __attribute__((ext_vector_type(16)));
using fp32x8_t = float __attribute__((ext_vector_type(8)));
using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));

enum LoadWMMADualwaveMode : uint32_t {
    kLoadWMMADualwaveModeOverlap = 0,
    kLoadWMMADualwaveModeWMMAOnly = 1,
    kLoadWMMADualwaveModeLoadOnly = 2,
};

struct WavePlacementSnapshot {
    uint32_t launch;
    uint32_t block;
    uint32_t wave_in_wg;
    uint32_t is_load_wave;
    uint32_t entry_hw_id1;
    uint32_t entry_hw_id2;
    uint32_t mid_hw_id1;
    uint32_t mid_hw_id2;
    uint32_t exit_hw_id1;
    uint32_t exit_hw_id2;
};

struct HWIDDecoded {
    uint32_t wave_id;
    uint32_t simd_id;
    uint32_t wgp_id;
    uint32_t sa_id;
    uint32_t se_id;
    uint32_t wg_id;
};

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

__host__ __device__ bool waveRunsLoad(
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
    const LoadWMMADualwaveMode mode,
    const int load_wave_count,
    const uint32_t load_wave_mask)
{
    if ((load_wave_mask & kLoadWaveMaskEnableBit) != 0) {
        return static_cast<uint32_t>(__builtin_popcount(load_wave_mask & ~kLoadWaveMaskEnableBit));
    }

    if (load_wave_count != kDefaultLoadWaveCount) {
        if (load_wave_count < 0 || load_wave_count > static_cast<int>(kWavesPerWG)) {
            fail("--load-wave-count must be between 0 and 8");
        }

        return static_cast<uint32_t>(load_wave_count);
    }

    switch (mode) {
    case kLoadWMMADualwaveModeOverlap:
        return kWavesPerWG / 2;
    case kLoadWMMADualwaveModeWMMAOnly:
        return 0;
    case kLoadWMMADualwaveModeLoadOnly:
        return kWavesPerWG;
    default:
        return 0;
    }
}

float expectedOutput(
    const size_t thread_id,
    const uint32_t repeat_groups,
    const uint32_t loads_per_group,
    const LoadWMMADualwaveMode mode,
    const uint32_t load_wave_count,
    const uint32_t load_wave_mask)
{
    const uint32_t wave_in_wg = static_cast<uint32_t>((thread_id % kWGX) / kWaveSize);
    if (waveRunsLoad(wave_in_wg, load_wave_count, load_wave_mask)) {
        return static_cast<float>(repeat_groups * loads_per_group * kLoadElementsPerVector);
    }
    if (mode == kLoadWMMADualwaveModeLoadOnly) {
        return 0.0f;
    }
    return static_cast<float>(repeat_groups * kWMMAOpsPerRepeatGroup * kWMMAProductsPerOp);
}

uint32_t encodeLoadWaveRanks(
    const LoadWMMADualwaveMode mode,
    const int load_wave_count,
    const uint32_t load_wave_mask)
{
    uint32_t encoded = 0;
    uint32_t next_rank = 0;
    const uint32_t active_load_waves = loadWavesPerWorkgroup(mode, load_wave_count, load_wave_mask);
    for (uint32_t wave = 0; wave < kWavesPerWG; ++wave) {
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
    const uint32_t load_waves_per_wg = loadWavesPerWorkgroup(mode, load_wave_count, load_wave_mask);
    if (load_waves_per_wg == 0) {
        return 4;
    }

    return static_cast<size_t>(grid_x) * load_waves_per_wg * repeat_groups * loads_per_group * kWaveSize * 4;
}

__device__ __forceinline__ uint32_t readHWID1()
{
    return __builtin_amdgcn_s_getreg(kHWRegHWID1);
}

__device__ __forceinline__ uint32_t readHWID2()
{
    return __builtin_amdgcn_s_getreg(kHWRegHWID2);
}

__device__ __forceinline__ fp32x8_t runWmmaGroup(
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

extern "C" __global__ void load_wmma_dualwave_scheduler_placement_probe_kernel(
    float* out,
    const uint32_t* load_in,
    uint32_t repeat_groups,
    uint32_t mode,
    uint32_t loads_per_group,
    uint32_t load_wave_count,
    uint32_t load_wave_mask,
    uint32_t load_wave_ranks,
    WavePlacementSnapshot* snapshots,
    uint32_t launch)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t lane = threadIdx.x & (kWaveSize - 1);
    const uint32_t wave_in_wg = threadIdx.x / kWaveSize;
    const auto kernel_mode = static_cast<LoadWMMADualwaveMode>(mode);
    const uint32_t active_load_waves = load_wave_count;
    const bool runs_load = waveRunsLoad(wave_in_wg, active_load_waves, load_wave_mask);
    const uint32_t snapshot_index = launch * (gridDim.x * kWavesPerWG) + blockIdx.x * kWavesPerWG + wave_in_wg;

    uint32_t entry_hw_id1 = 0;
    uint32_t entry_hw_id2 = 0;
    uint32_t mid_hw_id1 = 0;
    uint32_t mid_hw_id2 = 0;
    uint32_t exit_hw_id1 = 0;
    uint32_t exit_hw_id2 = 0;

    if (lane == 0) {
        entry_hw_id1 = readHWID1();
        entry_hw_id2 = readHWID2();
        mid_hw_id1 = entry_hw_id1;
        mid_hw_id2 = entry_hw_id2;
    }

    if (runs_load) {
        const uint32_t load_wave_rank_in_wg = (load_wave_ranks >> (wave_in_wg * 4u)) & 0xfu;
        const auto* load_vecs = reinterpret_cast<const u32x4_t*>(load_in);
        float acc = 0.0f;

        #pragma unroll 1
        for (uint32_t group = 0; group < repeat_groups; ++group) {
            const uint32_t group_base =
                (((blockIdx.x * active_load_waves) + load_wave_rank_in_wg) * repeat_groups + group) *
                loads_per_group * kWaveSize;

            #pragma unroll 1
            for (uint32_t load_idx = 0; load_idx < loads_per_group; ++load_idx) {
                const u32x4_t loaded = load_vecs[group_base + load_idx * kWaveSize + lane];
                acc += static_cast<float>(loaded[0] + loaded[1] + loaded[2] + loaded[3]);
            }

            if (lane == 0 && group == repeat_groups / 2) {
                mid_hw_id1 = readHWID1();
                mid_hw_id2 = readHWID2();
            }
        }

        if (lane == 0) {
            exit_hw_id1 = readHWID1();
            exit_hw_id2 = readHWID2();
        }

        out[tid] = acc;
    } else {
        if (kernel_mode == kLoadWMMADualwaveModeLoadOnly) {
            if (lane == 0) {
                exit_hw_id1 = readHWID1();
                exit_hw_id2 = readHWID2();
            }

            out[tid] = 0.0f;
        } else {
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
                c_frag = runWmmaGroup(a_frag, b_frag, c_frag);

                if (lane == 0 && group == repeat_groups / 2) {
                    mid_hw_id1 = readHWID1();
                    mid_hw_id2 = readHWID2();
                }
            }

            if (lane == 0) {
                exit_hw_id1 = readHWID1();
                exit_hw_id2 = readHWID2();
            }

            out[tid] = c_frag[0];
        }
    }

    if (lane == 0) {
        snapshots[snapshot_index] = WavePlacementSnapshot{
            launch,
            blockIdx.x,
            wave_in_wg,
            runs_load ? 1u : 0u,
            entry_hw_id1,
            entry_hw_id2,
            mid_hw_id1,
            mid_hw_id2,
            exit_hw_id1,
            exit_hw_id2,
        };
    }
}

HWIDDecoded decodeHWIDs(const uint32_t hw_id1, const uint32_t hw_id2)
{
    return HWIDDecoded{
        hw_id1 & 0x1fu,
        (hw_id1 >> 8) & 0x3u,
        (hw_id1 >> 10) & 0xfu,
        (hw_id1 >> 16) & 0x1u,
        (hw_id1 >> 18) & 0x7u,
        (hw_id2 >> 16) & 0x1fu,
    };
}

std::string placementTupleString(const uint32_t hw_id1, const uint32_t hw_id2)
{
    const auto decoded = decodeHWIDs(hw_id1, hw_id2);
    return "SE" + std::to_string(decoded.se_id) +
        ".SA" + std::to_string(decoded.sa_id) +
        ".WGP" + std::to_string(decoded.wgp_id) +
        ".SIMD" + std::to_string(decoded.simd_id) +
        ".WAVE" + std::to_string(decoded.wave_id) +
        ".WG" + std::to_string(decoded.wg_id);
}

void printSnapshotRow(const WavePlacementSnapshot& snapshot)
{
    const auto entry = decodeHWIDs(snapshot.entry_hw_id1, snapshot.entry_hw_id2);
    const auto mid = decodeHWIDs(snapshot.mid_hw_id1, snapshot.mid_hw_id2);
    const auto exit = decodeHWIDs(snapshot.exit_hw_id1, snapshot.exit_hw_id2);

    std::cout << std::setw(6) << snapshot.launch
              << std::setw(6) << snapshot.block
              << std::setw(6) << snapshot.wave_in_wg
              << std::setw(8) << (snapshot.is_load_wave ? "load" : "wmma")
              << std::setw(7) << entry.simd_id
              << std::setw(7) << entry.wave_id
              << std::setw(6) << entry.wgp_id
              << std::setw(6) << entry.sa_id
              << std::setw(6) << entry.se_id
              << std::setw(7) << mid.simd_id
              << std::setw(7) << mid.wave_id
              << std::setw(6) << mid.wgp_id
              << std::setw(7) << exit.simd_id
              << std::setw(7) << exit.wave_id
              << std::setw(6) << exit.wgp_id
              << std::setw(8)
              << ((snapshot.entry_hw_id1 == snapshot.mid_hw_id1 &&
                   snapshot.entry_hw_id2 == snapshot.mid_hw_id2 &&
                   snapshot.entry_hw_id1 == snapshot.exit_hw_id1 &&
                   snapshot.entry_hw_id2 == snapshot.exit_hw_id2)
                      ? "stable"
                      : "moved")
              << "\n";
}

void printLaunchSummary(
    const std::vector<WavePlacementSnapshot>& snapshots,
    const uint32_t launch,
    const uint32_t grid_x)
{
    std::cout << "launch " << launch << " summary\n";
    std::cout << "launch block  wave    role  e_simd e_wave e_wgp  e_sa  e_se m_simd m_wave m_wgp x_simd x_wave x_wgp  state\n";
    for (uint32_t block = 0; block < grid_x; ++block) {
        for (uint32_t wave = 0; wave < kWavesPerWG; ++wave) {
            const auto& snapshot = snapshots[launch * (grid_x * kWavesPerWG) + block * kWavesPerWG + wave];
            printSnapshotRow(snapshot);
        }
    }
}

void printAggregateSummary(
    const std::vector<WavePlacementSnapshot>& snapshots,
    const uint32_t launches,
    const uint32_t grid_x)
{
    std::cout << "aggregate placement patterns\n";
    for (uint32_t block = 0; block < grid_x; ++block) {
        for (uint32_t wave = 0; wave < kWavesPerWG; ++wave) {
            std::map<std::string, uint32_t> patterns;
            uint32_t moves = 0;
            std::string role = "unknown";
            for (uint32_t launch = 0; launch < launches; ++launch) {
                const auto& snapshot = snapshots[launch * (grid_x * kWavesPerWG) + block * kWavesPerWG + wave];
                role = snapshot.is_load_wave ? "load" : "wmma";
                patterns[placementTupleString(snapshot.entry_hw_id1, snapshot.entry_hw_id2)]++;
                if (snapshot.entry_hw_id1 != snapshot.mid_hw_id1 ||
                    snapshot.entry_hw_id2 != snapshot.mid_hw_id2 ||
                    snapshot.entry_hw_id1 != snapshot.exit_hw_id1 ||
                    snapshot.entry_hw_id2 != snapshot.exit_hw_id2) {
                    moves++;
                }
            }

            std::cout << "  block=" << block
                      << " wave=" << wave
                      << " role=" << role
                      << " unique_entry_patterns=" << patterns.size()
                      << " moved_launches=" << moves << "/" << launches
                      << " patterns=";
            bool first = true;
            for (const auto& [pattern, count] : patterns) {
                if (!first) {
                    std::cout << ", ";
                }
                first = false;
                std::cout << pattern << " x" << count;
            }
            std::cout << "\n";
        }
    }
}

}  // namespace

int main(int argc, char** argv)
{
    uint32_t repeat_groups = 16384;
    uint32_t loads_per_group = 1;
    uint32_t grid_x = 1;
    uint32_t launches = 8;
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
        } else if (std::strcmp(argv[i], "--launches") == 0) {
            launches = parseUintArg(argv, i, argc, "--launches");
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

    if (grid_x == 0 || repeat_groups == 0 || loads_per_group == 0 || launches == 0) {
        fail("--grid-x, --repeat-groups, --loads-per-group, and --launches must be positive");
    }

    if ((load_wave_mask & ~kLoadWaveMaskEnableBit) >= (1u << kWavesPerWG)) {
        fail("--load-wave-mask must use only the low 8 bits");
    }

    const uint32_t load_waves_per_wg = loadWavesPerWorkgroup(mode, load_wave_count, load_wave_mask);
    const uint32_t load_wave_ranks = encodeLoadWaveRanks(mode, load_wave_count, load_wave_mask);
    const size_t thread_count = static_cast<size_t>(grid_x) * kWGX;
    const size_t out_bytes = thread_count * sizeof(float);
    const size_t in_elems = inputElementCount(grid_x, repeat_groups, loads_per_group, mode, load_wave_count, load_wave_mask);
    const size_t in_bytes = in_elems * sizeof(uint32_t);
    const size_t snapshot_count = static_cast<size_t>(launches) * grid_x * kWavesPerWG;
    const size_t snapshot_bytes = snapshot_count * sizeof(WavePlacementSnapshot);

    std::vector<uint32_t> host_in(in_elems, 1);
    std::vector<float> host_out(thread_count, 0.0f);
    std::vector<WavePlacementSnapshot> host_snapshots(snapshot_count);
    uint32_t* device_in = nullptr;
    float* device_out = nullptr;
    WavePlacementSnapshot* device_snapshots = nullptr;

    checkHip(hipMalloc(&device_in, in_bytes), "hipMalloc input");
    checkHip(hipMalloc(&device_out, out_bytes), "hipMalloc output");
    checkHip(hipMalloc(&device_snapshots, snapshot_bytes), "hipMalloc snapshots");
    checkHip(hipMemcpy(device_in, host_in.data(), in_bytes, hipMemcpyHostToDevice), "hipMemcpyHtoD input");

    for (uint32_t launch = 0; launch < launches; ++launch) {
        hipLaunchKernelGGL(
            load_wmma_dualwave_scheduler_placement_probe_kernel,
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
            load_wave_ranks,
            device_snapshots,
            launch);
        checkHip(hipDeviceSynchronize(), "hipDeviceSynchronize launch");
    }

    checkHip(hipMemcpy(host_out.data(), device_out, out_bytes, hipMemcpyDeviceToHost), "hipMemcpyDtoH output");
    checkHip(hipMemcpy(host_snapshots.data(), device_snapshots, snapshot_bytes, hipMemcpyDeviceToHost), "hipMemcpyDtoH snapshots");

    for (size_t thread_id = 0; thread_id < host_out.size(); ++thread_id) {
        const float want = expectedOutput(
            thread_id,
            repeat_groups,
            loads_per_group,
            mode,
            load_waves_per_wg,
            load_wave_mask);
        if (host_out[thread_id] != want) {
            fail(
                "unexpected output at thread " + std::to_string(thread_id) +
                ": got " + std::to_string(host_out[thread_id]) +
                ", want " + std::to_string(want));
        }
    }

    for (uint32_t launch = 0; launch < launches; ++launch) {
        for (uint32_t block = 0; block < grid_x; ++block) {
            for (uint32_t wave = 0; wave < kWavesPerWG; ++wave) {
                const auto& snapshot =
                    host_snapshots[launch * (grid_x * kWavesPerWG) + block * kWavesPerWG + wave];
                const uint32_t want_load = waveRunsLoad(wave, load_waves_per_wg, load_wave_mask) ? 1u : 0u;
                if (snapshot.launch != launch || snapshot.block != block || snapshot.wave_in_wg != wave ||
                    snapshot.is_load_wave != want_load) {
                    fail(
                        "unexpected snapshot metadata at launch " + std::to_string(launch) +
                        " block " + std::to_string(block) + " wave " + std::to_string(wave));
                }
                if (snapshot.entry_hw_id1 != snapshot.mid_hw_id1 ||
                    snapshot.entry_hw_id2 != snapshot.mid_hw_id2 ||
                    snapshot.entry_hw_id1 != snapshot.exit_hw_id1 ||
                    snapshot.entry_hw_id2 != snapshot.exit_hw_id2) {
                    fail(
                        "placement changed during launch " + std::to_string(launch) +
                        " block " + std::to_string(block) + " wave " + std::to_string(wave));
                }
            }
        }
    }

    std::cout << "load_wmma_dualwave_scheduler placement probe\n"
              << "  mode: " << modeName(mode) << "\n"
              << "  grid_x: " << grid_x << "\n"
              << "  wg_x: " << kWGX << "\n"
              << "  repeat_groups: " << repeat_groups << "\n"
              << "  loads_per_group: " << loads_per_group << "\n"
              << "  load_wave_count: " << load_waves_per_wg << "\n"
              << "  load_wave_mask: 0x" << std::hex << (load_wave_mask & ~kLoadWaveMaskEnableBit) << std::dec << "\n"
              << "  launches: " << launches << "\n";

    for (uint32_t launch = 0; launch < launches; ++launch) {
        printLaunchSummary(host_snapshots, launch, grid_x);
    }
    printAggregateSummary(host_snapshots, launches, grid_x);

    checkHip(hipFree(device_in), "hipFree input");
    checkHip(hipFree(device_out), "hipFree output");
    checkHip(hipFree(device_snapshots), "hipFree snapshots");

    return 0;
}
