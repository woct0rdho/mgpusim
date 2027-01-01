#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kWaveSize = 32;
constexpr uint32_t kMaxWaves = 16;
constexpr uint32_t kSharedWords = 2048;
constexpr uint32_t kInitSeed = 0x9e3779b1u;
constexpr uint32_t kInitXor = 0x5a5a5a5au;
constexpr uint32_t kStoreWord = 0x12345678u;
constexpr uint32_t kFragmentHalfOne = 0x3c003c00u;

using u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using fp16x16_t = uint16_t __attribute__((ext_vector_type(16)));
using fp32x8_t = float __attribute__((ext_vector_type(8)));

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

uint32_t parseUint(char** argv, int& index, const int argc)
{
    if (index + 1 >= argc) {
        fail(std::string(argv[index]) + " requires a value");
    }
    ++index;
    return static_cast<uint32_t>(std::strtoul(argv[index], nullptr, 0));
}

__device__ __forceinline__ void waitLgkm0()
{
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
}

template <int K>
__device__ __forceinline__ void waitLgkm()
{
    if constexpr (K == 0) {
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    } else if constexpr (K == 1) {
        asm volatile("s_waitcnt lgkmcnt(1)" ::: "memory");
    } else if constexpr (K == 2) {
        asm volatile("s_waitcnt lgkmcnt(2)" ::: "memory");
    } else if constexpr (K == 3) {
        asm volatile("s_waitcnt lgkmcnt(3)" ::: "memory");
    } else if constexpr (K == 4) {
        asm volatile("s_waitcnt lgkmcnt(4)" ::: "memory");
    } else if constexpr (K == 5) {
        asm volatile("s_waitcnt lgkmcnt(5)" ::: "memory");
    } else if constexpr (K == 6) {
        asm volatile("s_waitcnt lgkmcnt(6)" ::: "memory");
    } else {
        asm volatile("s_waitcnt lgkmcnt(7)" ::: "memory");
    }
}

__device__ __forceinline__ void waitLgkm2Depend(u32x4_t& lo, u32x4_t& hi)
{
    asm volatile("s_waitcnt lgkmcnt(2)" : "+v"(lo), "+v"(hi) :: "memory");
}

template <int W>
struct DsTraits;

template <>
struct DsTraits<32> {
    using T = uint32_t;
    __device__ __forceinline__ static T load(uint32_t addr)
    {
        T v = 0;
        asm volatile("ds_load_b32 %0, %1" : "=v"(v) : "v"(addr) : "memory");
        return v;
    }
    __device__ __forceinline__ static void store(uint32_t addr, T data)
    {
        asm volatile("ds_store_b32 %0, %1" :: "v"(addr), "v"(data) : "memory");
    }
    __device__ __forceinline__ static uint32_t fold(T v) { return v; }
    __device__ __forceinline__ static T storeData() { return kStoreWord; }
};

template <>
struct DsTraits<64> {
    using T = u32x2_t;
    __device__ __forceinline__ static T load(uint32_t addr)
    {
        T v = {};
        asm volatile("ds_load_b64 %0, %1" : "=v"(v) : "v"(addr) : "memory");
        return v;
    }
    __device__ __forceinline__ static void store(uint32_t addr, T data)
    {
        asm volatile("ds_store_b64 %0, %1" :: "v"(addr), "v"(data) : "memory");
    }
    __device__ __forceinline__ static uint32_t fold(T v) { return v[0] + v[1]; }
    __device__ __forceinline__ static T storeData()
    {
        return T{kStoreWord, kStoreWord + 1u};
    }
};

template <>
struct DsTraits<128> {
    using T = u32x4_t;
    __device__ __forceinline__ static T load(uint32_t addr)
    {
        T v = {};
        asm volatile("ds_load_b128 %0, %1" : "=v"(v) : "v"(addr) : "memory");
        return v;
    }
    __device__ __forceinline__ static void store(uint32_t addr, T data)
    {
        asm volatile("ds_store_b128 %0, %1" :: "v"(addr), "v"(data) : "memory");
    }
    __device__ __forceinline__ static uint32_t fold(T v)
    {
        return v[0] + v[1] + v[2] + v[3];
    }
    __device__ __forceinline__ static T storeData()
    {
        return T{kStoreWord, kStoreWord + 1u, kStoreWord + 2u, kStoreWord + 3u};
    }
};

template <int N>
__device__ __forceinline__ void runFiller(
    uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d)
{
    if constexpr (N >= 4) {
        asm volatile(
            "v_add_nc_u32_e32 %0, 1, %0\n\t"
            "v_add_nc_u32_e32 %1, 1, %1\n\t"
            "v_add_nc_u32_e32 %2, 1, %2\n\t"
            "v_add_nc_u32_e32 %3, 1, %3\n\t"
            : "+v"(a), "+v"(b), "+v"(c), "+v"(d));
        runFiller<N - 4>(a, b, c, d);
    } else if constexpr (N > 0) {
        asm volatile("v_add_nc_u32_e32 %0, 1, %0" : "+v"(a));
        runFiller<N - 1>(b, c, d, a);
    }
}

__device__ __forceinline__ uint32_t patternAddr(
    const uint32_t lane, const uint32_t stride, const uint32_t pattern,
    const uint32_t offset)
{
    switch (pattern) {
    case 1: return 0;
    case 2: return (lane & 15u) * stride;
    case 3: return lane * stride + 4u;
    case 4: return lane * stride + 8u;
    case 5: return (lane & 15u) * stride + offset;
    default: return lane * stride + offset;
    }
}

__device__ __forceinline__ uint32_t reduceAdd(
    uint32_t v, const uint32_t wave, const uint32_t lane)
{
    const uint32_t base = 4096u + wave * 128u;
    const uint32_t addr = base + lane * 4u;
    asm volatile("ds_store_b32 %0, %1" :: "v"(addr), "v"(v) : "memory");
    waitLgkm0();
    uint32_t sum = 0;
    #pragma unroll 1
    for (uint32_t i = 0; i < 32u; ++i) {
        const uint32_t loadAddr = base + i * 4u;
        uint32_t word = 0;
        asm volatile("ds_load_b32 %0, %1" : "=v"(word) : "v"(loadAddr) : "memory");
        waitLgkm0();
        sum += word;
    }
    return sum;
}

#define PROBE_ARGS                                                             \
    uint64_t* waveCycles,                                                      \
    uint32_t* waveChecksums,                                                   \
    uint32_t* waveSinks,                                                       \
    const uint32_t* input,                                                     \
    uint64_t* auxA,                                                            \
    uint64_t* auxB,                                                            \
    uint32_t repeatGroups,                                                     \
    uint32_t activeMask,                                                       \
    uint32_t roleMask,                                                         \
    uint32_t param0,                                                           \
    uint32_t param1,                                                           \
    uint32_t param2,                                                           \
    uint32_t param3

#define PROBE_UNUSED()                                                         \
    (void)waveSinks;                                                           \
    (void)input;                                                               \
    (void)auxA;                                                                \
    (void)auxB;                                                                \
    (void)roleMask;                                                            \
    (void)param3

#define PROBE_HEADER_WORDS(mode, WORDS)                                        \
    PROBE_UNUSED();                                                            \
    const uint32_t wave = threadIdx.x >> 5;                                    \
    const uint32_t lane = threadIdx.x & (kWaveSize - 1u);                      \
    const bool writeOut = blockIdx.x == 0;                                     \
    if (lane == 0 && writeOut) {                                               \
        waveCycles[wave] = 0;                                                  \
        waveChecksums[wave] = 0;                                               \
    }                                                                          \
    __shared__ __align__(16) uint32_t sharedBuf[WORDS];                        \
    _Pragma("unroll 1")                                                        \
    for (uint32_t initI = lane; initI < (WORDS);                               \
         initI += kWaveSize) {                                                 \
        uint32_t initVal = (initI * kInitSeed) ^ kInitXor;                     \
        if ((mode) == 1) {                                                     \
            initVal = kFragmentHalfOne;                                        \
        } else if ((mode) == 2) {                                              \
            initVal = 0;                                                       \
        }                                                                      \
        sharedBuf[initI] = initVal;                                            \
    }                                                                          \
    waitLgkm0();                                                               \
    __syncthreads();                                                           \
    if (lane == 0 && writeOut) {                                               \
        waveSinks[wave] = sharedBuf[0];                                        \
    }                                                                          \
    if ((activeMask & (1u << wave)) == 0) {                                    \
        return;                                                                \
    }

#define PROBE_HEADER(mode) PROBE_HEADER_WORDS(mode, kSharedWords)

template <int W, int F, int N, int K, bool STORE>
__device__ __forceinline__ void runGeneric(
    uint64_t* waveCycles, uint32_t* waveChecksums,
    const uint32_t wave, const uint32_t lane, const bool writeOut,
    const uint32_t repeatGroups, const uint32_t addr)
{
    using Traits = DsTraits<W>;
    using T = typename Traits::T;
    T vals[N];
    #pragma unroll
    for (int j = 0; j < N; ++j) {
        vals[j] = {};
    }
    const T storeVal = Traits::storeData();
    uint32_t fa = lane, fb = wave + 1u, fc = lane ^ 0x55u, fd = wave ^ 0xaa;
    uint32_t ctr = 0;
    const uint64_t t0 = clock64();
    for (; ctr < repeatGroups; ++ctr) {
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            if constexpr (STORE) {
                Traits::store(addr, storeVal);
            } else {
                vals[j] = Traits::load(addr);
            }
        }
        runFiller<F>(fa, fb, fc, fd);
        waitLgkm<K>();
    }
    const uint64_t t1 = clock64();
    waitLgkm0();
    uint32_t acc = fa + fb + fc + fd;
    uint32_t got = 0;
    if constexpr (STORE) {
        T readback = Traits::load(addr);
        waitLgkm0();
        got = Traits::fold(readback);
    } else {
        #pragma unroll
        for (int j = 0; j < N; ++j) {
            got += Traits::fold(vals[j]);
        }
    }
    acc += got + repeatGroups;
    acc = reduceAdd(acc, wave, lane);
    if (lane == 0 && writeOut) {
        waveCycles[wave] = t1 - t0;
        waveChecksums[wave] = acc;
    }
}

#define DEFINE_GENERIC(name, W, F, N, K, STORE)                                \
extern "C" __global__ void name(PROBE_ARGS)                                    \
{                                                                              \
    constexpr bool kStore = STORE;                                             \
    PROBE_HEADER(0);                                                           \
    (void)repeatGroups;                                                        \
    (void)param0;                                                              \
    (void)param1;                                                              \
    (void)param2;                                                              \
    const uint32_t addr = patternAddr(lane, param0, param1, param2);           \
    runGeneric<W, F, N, K, kStore>(                                            \
        waveCycles, waveChecksums, wave, lane, writeOut,                       \
        repeatGroups, addr);                                                   \
}

#define DEFINE_CONFLICT(name, W, STORE)                                        \
extern "C" __global__ void name(PROBE_ARGS)                                    \
{                                                                              \
    PROBE_HEADER(0);                                                           \
    (void)repeatGroups;                                                        \
    const uint32_t addr = patternAddr(lane, param0, param1, param2);           \
    runGeneric<W, 0, 1, 0, STORE>(                                             \
        waveCycles, waveChecksums, wave, lane, writeOut,                       \
        repeatGroups, addr);                                                   \
}

// Study 1: latency with pre-use filler.
#define GEN_LAT(W, F) \
    DEFINE_GENERIC(lds_probe_w##W##_ld_f##F##_n1_k0_kernel, W, F, 1, 0, false)
#define GEN_LAT_ST(W, F) \
    DEFINE_GENERIC(lds_probe_w##W##_st_f##F##_n1_k0_kernel, W, F, 1, 0, true)

GEN_LAT(32, 4)  GEN_LAT(32, 8)  GEN_LAT(32, 16)  GEN_LAT(32, 24)  GEN_LAT(32, 32)
GEN_LAT(64, 4)  GEN_LAT(64, 8)  GEN_LAT(64, 16)  GEN_LAT(64, 24)  GEN_LAT(64, 32)
GEN_LAT(128, 4) GEN_LAT(128, 8) GEN_LAT(128, 16) GEN_LAT(128, 24) GEN_LAT(128, 32)
DEFINE_GENERIC(lds_probe_w32_st_f0_n1_k0_kernel, 32, 0, 1, 0, true)
DEFINE_GENERIC(lds_probe_w64_st_f0_n1_k0_kernel, 64, 0, 1, 0, true)
DEFINE_GENERIC(lds_probe_w128_st_f0_n1_k0_kernel, 128, 0, 1, 0, true)
GEN_LAT_ST(32, 4)  GEN_LAT_ST(32, 8)
GEN_LAT_ST(64, 4)  GEN_LAT_ST(64, 8)
GEN_LAT_ST(128, 4) GEN_LAT_ST(128, 8)

// Study 1: pipelined bursts, N loads/stores and counted lgkmcnt K.
#define GEN_BURST_LD(W, N, K) \
    DEFINE_GENERIC(lds_probe_w##W##_ld_f0_n##N##_k##K##_kernel, W, 0, N, K, false)
#define GEN_BURST_ST(W, N, K) \
    DEFINE_GENERIC(lds_probe_w##W##_st_f0_n##N##_k##K##_kernel, W, 0, N, K, true)
#define GEN_BURST_W(W) \
    GEN_BURST_LD(W, 1, 0) GEN_BURST_LD(W, 1, 1) GEN_BURST_LD(W, 1, 2) GEN_BURST_LD(W, 1, 3) \
    GEN_BURST_LD(W, 2, 0) GEN_BURST_LD(W, 2, 1) GEN_BURST_LD(W, 2, 2) GEN_BURST_LD(W, 2, 3) \
    GEN_BURST_LD(W, 4, 0) GEN_BURST_LD(W, 4, 1) GEN_BURST_LD(W, 4, 2) GEN_BURST_LD(W, 4, 3) \
    GEN_BURST_LD(W, 8, 0) GEN_BURST_LD(W, 8, 1) GEN_BURST_LD(W, 8, 2) GEN_BURST_LD(W, 8, 3)
GEN_BURST_W(32)
GEN_BURST_W(64)
GEN_BURST_W(128)
// Extended counted waits for the N=8 conflict-free load queue (K=4..7).
GEN_BURST_LD(128, 8, 4) GEN_BURST_LD(128, 8, 5) GEN_BURST_LD(128, 8, 6) GEN_BURST_LD(128, 8, 7)
#define GEN_BURST_W128_ST
// Extended conflict-free bursts N=12,16.
DEFINE_GENERIC(lds_probe_w128_ld_f0_n12_k0_kernel, 128, 0, 12, 0, false)
DEFINE_GENERIC(lds_probe_w128_ld_f0_n16_k0_kernel, 128, 0, 16, 0, false)
DEFINE_GENERIC(lds_probe_w128_st_f0_n12_k0_kernel, 128, 0, 12, 0, true)
DEFINE_GENERIC(lds_probe_w128_st_f0_n16_k0_kernel, 128, 0, 16, 0, true)

// Fixed-address conflict bursts (N=8,12,16) for FIFO/queue depth sweeps.
#define DEFINE_CONFLICT_BURST(name, W, N, K, STORE)                            \
extern "C" __global__ void name(PROBE_ARGS)                                    \
{                                                                              \
    PROBE_HEADER(0);                                                           \
    const uint32_t addr = patternAddr(lane, param0, param1, param2);           \
    runGeneric<W, 0, N, K, STORE>(                                             \
        waveCycles, waveChecksums, wave, lane, writeOut,                       \
        repeatGroups, addr);                                                   \
}
DEFINE_CONFLICT_BURST(lds_probe_conflict_w128_ld_n8_k0_kernel, 128, 8, 0, false)
DEFINE_CONFLICT_BURST(lds_probe_conflict_w128_ld_n12_k0_kernel, 128, 12, 0, false)
DEFINE_CONFLICT_BURST(lds_probe_conflict_w128_ld_n16_k0_kernel, 128, 16, 0, false)
DEFINE_CONFLICT_BURST(lds_probe_conflict_w128_st_n8_k0_kernel, 128, 8, 0, true)
DEFINE_CONFLICT_BURST(lds_probe_conflict_w128_st_n12_k0_kernel, 128, 12, 0, true)
DEFINE_CONFLICT_BURST(lds_probe_conflict_w128_st_n16_k0_kernel, 128, 16, 0, true) \
    GEN_BURST_ST(128, 1, 1) GEN_BURST_ST(128, 1, 2) GEN_BURST_ST(128, 1, 3) \
    GEN_BURST_ST(128, 2, 0) GEN_BURST_ST(128, 2, 1) GEN_BURST_ST(128, 2, 2) GEN_BURST_ST(128, 2, 3) \
    GEN_BURST_ST(128, 4, 0) GEN_BURST_ST(128, 4, 1) GEN_BURST_ST(128, 4, 2) GEN_BURST_ST(128, 4, 3) \
    GEN_BURST_ST(128, 8, 0) GEN_BURST_ST(128, 8, 1) GEN_BURST_ST(128, 8, 2) GEN_BURST_ST(128, 8, 3)
GEN_BURST_W128_ST

// Study 2: conflict / broadcast / duplicate / misalignment sweeps.
DEFINE_CONFLICT(lds_probe_conflict_w32_ld_kernel, 32, false)
DEFINE_CONFLICT(lds_probe_conflict_w64_ld_kernel, 64, false)
DEFINE_CONFLICT(lds_probe_conflict_w128_ld_kernel, 128, false)
DEFINE_CONFLICT(lds_probe_conflict_w32_st_kernel, 32, true)
DEFINE_CONFLICT(lds_probe_conflict_w64_st_kernel, 64, true)
DEFINE_CONFLICT(lds_probe_conflict_w128_st_kernel, 128, true)

// Study 2: concurrent read/write peer waves (roleMask bit selects writer).
template <int W, bool INIT_WRITE = false>
__device__ __forceinline__ void runReadWrite(
    uint64_t* waveCycles, uint32_t* waveChecksums,
    const uint32_t wave, const uint32_t lane, const bool writeOut,
    const uint32_t repeatGroups, const uint32_t addr,
    const uint32_t readAddr, const bool writer, const uint32_t activeLanes,
    const uint32_t* shared = nullptr)
{
    using Traits = DsTraits<W>;
    using T = typename Traits::T;
    T val = {};
    T storeVal = Traits::storeData();
    if constexpr (INIT_WRITE) {
        const uint32_t base = addr / 4u;
        if constexpr (W == 32) {
            storeVal = shared[base];
        } else if constexpr (W == 64) {
            storeVal = T{shared[base], shared[base + 1u]};
        } else {
            storeVal = T{shared[base], shared[base + 1u],
                        shared[base + 2u], shared[base + 3u]};
        }
    }
    const bool active = activeLanes == 0 || lane < activeLanes;
    const uint64_t t0 = clock64();
    if (active) {
        if (writer) {
            for (uint32_t ctr = 0; ctr < repeatGroups; ++ctr) {
                Traits::store(addr, storeVal);
                waitLgkm0();
            }
        } else {
            for (uint32_t ctr = 0; ctr < repeatGroups; ++ctr) {
                val = Traits::load(readAddr);
                waitLgkm0();
            }
        }
    }
    const uint64_t t1 = clock64();
    waitLgkm0();
    uint32_t acc = 0;
    if (active) {
        acc = Traits::fold(val);
        if (writer) {
            T readback = Traits::load(addr);
            waitLgkm0();
            acc = Traits::fold(readback);
        }
        acc += repeatGroups;
    }
    acc = reduceAdd(acc, wave, lane);
    if (lane == 0 && writeOut) {
        waveCycles[wave] = t1 - t0;
        waveChecksums[wave] = acc;
    }
}

#define DEFINE_RW(name, W)                                                     \
extern "C" __global__ void name(PROBE_ARGS)                                    \
{                                                                              \
    PROBE_HEADER(0);                                                           \
    const bool writer = (roleMask & (1u << wave)) != 0;                        \
    const uint32_t addr = patternAddr(lane, param0, param1, param2);           \
    const uint32_t readDelta = param3 != 0 ? param3 : 2048u;                   \
    runReadWrite<W>(                                                           \
        waveCycles, waveChecksums, wave, lane, writeOut,                       \
        repeatGroups, addr, addr + readDelta, writer, 0);                      \
}

DEFINE_RW(lds_probe_rw_w32_kernel, 32)
DEFINE_RW(lds_probe_rw_w128_kernel, 128)

// Branch-free 1R/1W bank-port probe with explicit read delta and lane limit.
#define DEFINE_RW2(name, W)                                                    \
extern "C" __global__ void name(PROBE_ARGS)                                    \
{                                                                              \
    PROBE_HEADER(0);                                                           \
    (void)param1;                                                              \
    (void)param2;                                                              \
    const bool writer = (roleMask & (1u << wave)) != 0;                        \
    const uint32_t addr = lane * param0;                                       \
    const uint32_t readDelta = param2 != 0 ? param2 : 2048u;                   \
    const uint32_t activeLanes = param3 != 0 ? param3 : 32u;                   \
    runReadWrite<W, true>(                                                     \
        waveCycles, waveChecksums, wave, lane, writeOut,                       \
        repeatGroups, addr, addr + readDelta, writer, activeLanes, sharedBuf); \
}

DEFINE_RW2(lds_probe_rw2_w32_kernel, 32)
DEFINE_RW2(lds_probe_rw2_w128_kernel, 128)

// Study 2: explicit 48 KiB / 64 KiB LDS allocation kernels. These let the
// operator select an address offset (param2) and a target block (param3) to
// observe high-partition access, straddling allocations, and two co-resident
// work-groups per WGP.
#define DEFINE_PARTITION_KERNEL(name, WORDS)                                   \
extern "C" __global__ void name(PROBE_ARGS)                                    \
{                                                                              \
    PROBE_HEADER_WORDS(0, WORDS);                                              \
    const uint32_t addr = patternAddr(lane, param0, param1, param2);           \
    u32x4_t val = {};                                                          \
    uint32_t ctr = 0;                                                          \
    const uint64_t t0 = clock64();                                             \
    for (; ctr < repeatGroups; ++ctr) {                                        \
        val = DsTraits<128>::load(addr);                                       \
        waitLgkm0();                                                           \
    }                                                                          \
    const uint64_t t1 = clock64();                                             \
    waitLgkm0();                                                               \
    uint32_t acc = lane + (wave + 1u) + (lane ^ 0x55u) + (wave ^ 0xaau);       \
    acc += DsTraits<128>::fold(val) + repeatGroups;                            \
    acc = reduceAdd(acc, wave, lane);                                          \
    if (lane == 0) {                                                           \
        waveChecksums[wave] = acc;                                             \
        if (blockIdx.x == param3) {                                            \
            waveCycles[wave] = t1 - t0;                                        \
        }                                                                      \
    }                                                                          \
}
DEFINE_PARTITION_KERNEL(
    lds_probe_partition48_w128_ld_f0_n1_k0_kernel, 12288)
DEFINE_PARTITION_KERNEL(
    lds_probe_partition64_w128_ld_f0_n1_k0_kernel, 16384)

// Study 3: WMMA fragment loads, pitch/alignment and depth-1/depth-2 prefetch.
__device__ __forceinline__ fp32x8_t runWmma(
    const fp16x16_t a, const fp16x16_t b, fp32x8_t c)
{
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ fp16x16_t fragmentFromLoads(u32x4_t lo, u32x4_t hi)
{
    union {
        u32x4_t parts[2];
        fp16x16_t frag;
    } u;
    u.parts[0] = lo;
    u.parts[1] = hi;
    return u.frag;
}

template <int WMMA>
__device__ __forceinline__ void consumeFragment(
    u32x4_t lo, u32x4_t hi, fp32x8_t& c, fp16x16_t b)
{
    if constexpr (WMMA > 0) {
        fp16x16_t a = fragmentFromLoads(lo, hi);
        #pragma unroll
        for (int w = 0; w < WMMA; ++w) {
            c = runWmma(a, b, c);
        }
    }
}

template <int WMMA>
__device__ __forceinline__ void runFragment(
    uint64_t* waveCycles, uint32_t* waveChecksums,
    const uint32_t wave, const uint32_t lane, const bool writeOut,
    const uint32_t repeatGroups, const uint32_t pitch, const uint32_t base,
    const uint32_t depth)
{
    const uint32_t addr = (lane & 15u) * pitch + base;
    const uint32_t addr1 = addr + 16u;
    fp32x8_t c = {};
    fp16x16_t b = {};
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        b[i] = static_cast<uint16_t>(0x3c00u);
    }

    u32x4_t lastLo = {}, lastHi = {};
    u32x4_t aLo = {}, aHi = {};
    const uint64_t t0 = clock64();
    if (depth == 0 || repeatGroups == 1) {
        for (uint32_t ctr = 0; ctr < repeatGroups; ++ctr) {
            u32x4_t lo = DsTraits<128>::load(addr);
            u32x4_t hi = DsTraits<128>::load(addr1);
            waitLgkm0();
            if constexpr (WMMA > 0) {
                consumeFragment<WMMA>(lo, hi, c, b);
            } else {
                lastLo = lo;
                lastHi = hi;
            }
        }
    } else if constexpr (WMMA > 0) {
        // Four fragment register banks keep a new load's writeback away from
        // the WMMA source ranges still being consumed by the matrix pipe.
        u32x4_t l0 = DsTraits<128>::load(addr);
        u32x4_t h0 = DsTraits<128>::load(addr1);
        u32x4_t l1, h1, l2, h2, l3, h3;
        uint32_t consumed = 0;
        while (consumed + 3 < repeatGroups) {
            l1 = DsTraits<128>::load(addr);
            h1 = DsTraits<128>::load(addr1);
            waitLgkm2Depend(l0, h0);
            consumeFragment<WMMA>(l0, h0, c, b);
            ++consumed;
            l2 = DsTraits<128>::load(addr);
            h2 = DsTraits<128>::load(addr1);
            waitLgkm2Depend(l1, h1);
            consumeFragment<WMMA>(l1, h1, c, b);
            ++consumed;
            l3 = DsTraits<128>::load(addr);
            h3 = DsTraits<128>::load(addr1);
            waitLgkm2Depend(l2, h2);
            consumeFragment<WMMA>(l2, h2, c, b);
            ++consumed;
            l0 = DsTraits<128>::load(addr);
            h0 = DsTraits<128>::load(addr1);
            waitLgkm2Depend(l3, h3);
            consumeFragment<WMMA>(l3, h3, c, b);
            ++consumed;
        }
        while (consumed < repeatGroups) {
            waitLgkm0();
            consumeFragment<WMMA>(l0, h0, c, b);
            ++consumed;
            if (consumed < repeatGroups) {
                l0 = DsTraits<128>::load(addr);
                h0 = DsTraits<128>::load(addr1);
            }
        }
        waitLgkm0();
    } else {
        aLo = DsTraits<128>::load(addr);
        aHi = DsTraits<128>::load(addr1);
        uint32_t consumed = 0;
        while (consumed < repeatGroups) {
            if (consumed + 1 < repeatGroups) {
                u32x4_t bLo = DsTraits<128>::load(addr);
                u32x4_t bHi = DsTraits<128>::load(addr1);
                waitLgkm2Depend(aLo, aHi);
                consumed++;
                if (consumed < repeatGroups) {
                    if (consumed + 1 < repeatGroups) {
                        aLo = DsTraits<128>::load(addr);
                        aHi = DsTraits<128>::load(addr1);
                        waitLgkm2Depend(bLo, bHi);
                        consumed++;
                        continue;
                    }
                    waitLgkm0();
                    consumed++;
                    break;
                }
                waitLgkm0();
                consumed++;
                break;
            } else {
                waitLgkm0();
                consumed++;
                break;
            }
        }
        waitLgkm0();
        lastLo = aLo;
        lastHi = aHi;
    }
    const uint64_t t1 = clock64();

    uint32_t checksum = 0;
    if constexpr (WMMA == 0) {
        uint32_t fold = DsTraits<128>::fold(lastLo) + DsTraits<128>::fold(lastHi);
        checksum = reduceAdd(fold + repeatGroups, wave, lane);
    } else {
        checksum = __float_as_uint(c[0]);
    }
    if (lane == 0 && writeOut) {
        waveCycles[wave] = t1 - t0;
        waveChecksums[wave] = checksum;
    }
}

#define DEFINE_FRAGMENT(name, WMMA)                                            \
extern "C" __global__ void name(PROBE_ARGS)                                    \
{                                                                              \
    PROBE_HEADER(1);                                                           \
    (void)repeatGroups;                                                        \
    (void)param3;                                                              \
    runFragment<WMMA>(                                                         \
        waveCycles, waveChecksums, wave, lane, writeOut,                       \
        repeatGroups, param0, param1, param2);                                 \
}

DEFINE_FRAGMENT(lds_probe_fragment_load_kernel, 0)
DEFINE_FRAGMENT(lds_probe_fragment_wmma1_kernel, 1)
DEFINE_FRAGMENT(lds_probe_fragment_wmma2_kernel, 2)

// Study 4: barrier and producer-consumer handoff.
extern "C" __global__ void lds_probe_barrier_kernel(PROBE_ARGS)
{
    PROBE_HEADER(2);
    (void)param0;
    (void)param1;
    (void)param2;
    uint32_t f = lane + wave;
    uint32_t ctr = 0;
    const uint64_t t0 = clock64();
    for (; ctr < repeatGroups; ++ctr) {
        asm volatile("s_barrier" ::: "memory");
    }
    const uint64_t t1 = clock64();
    uint32_t acc = reduceAdd(f, wave, lane) + repeatGroups;
    if (lane == 0 && writeOut) {
        waveCycles[wave] = t1 - t0;
        waveChecksums[wave] = acc;
    }
}

template <int SKEW>
__device__ __forceinline__ void barrierSkewBody(
    uint32_t wave, uint32_t lane, uint32_t repeatGroups, uint64_t* waveCycles,
    uint32_t* waveChecksums, bool writeOut)
{
    uint32_t a = lane, b = wave + 1u, c = lane ^ 0x55u, d = wave ^ 0xaau;
    uint32_t f = lane + wave;
    uint32_t ctr = 0;
    const uint64_t t0 = clock64();
    for (; ctr < repeatGroups; ++ctr) {
        if ((wave & 1u) != 0) {
            runFiller<SKEW>(a, b, c, d);
        }
        asm volatile("s_barrier" ::: "memory");
    }
    const uint64_t t1 = clock64();
    uint32_t acc = reduceAdd(f, wave, lane) + repeatGroups;
    if (lane == 0 && writeOut) {
        waveCycles[wave] = t1 - t0;
        waveChecksums[wave] = acc;
    }
}

#define DEFINE_BARRIER_SKEW(name, SKEW)                                        \
extern "C" __global__ void name(PROBE_ARGS)                                    \
{                                                                              \
    PROBE_HEADER(2);                                                           \
    barrierSkewBody<SKEW>(wave, lane, repeatGroups, waveCycles,                \
                          waveChecksums, writeOut);                            \
}
DEFINE_BARRIER_SKEW(lds_probe_barrier_skew16_kernel, 16)
DEFINE_BARRIER_SKEW(lds_probe_barrier_skew64_kernel, 64)

// Control kernels separate loop/branch overhead from LDS service time.
extern "C" __global__ void lds_probe_empty_kernel(PROBE_ARGS)
{
    PROBE_HEADER(2);
    (void)param0;
    (void)param1;
    (void)param2;
    uint32_t ctr = 0;
    const uint64_t t0 = clock64();
    for (; ctr < repeatGroups; ++ctr) {
        asm volatile("" ::: "memory");
    }
    const uint64_t t1 = clock64();
    uint32_t acc = reduceAdd(lane + wave, wave, lane) + repeatGroups;
    if (lane == 0 && writeOut) {
        waveCycles[wave] = t1 - t0;
        waveChecksums[wave] = acc;
    }
}

template <int F>
__device__ __forceinline__ void fillerControlBody(
    uint32_t wave, uint32_t lane, uint32_t repeatGroups, uint64_t* waveCycles,
    uint32_t* waveChecksums, bool writeOut)
{
    uint32_t a = lane, b = wave + 1u, c = lane ^ 0x55u, d = wave ^ 0xaau;
    uint32_t ctr = 0;
    const uint64_t t0 = clock64();
    for (; ctr < repeatGroups; ++ctr) {
        runFiller<F>(a, b, c, d);
    }
    const uint64_t t1 = clock64();
    uint32_t acc = reduceAdd(a + b + c + d + repeatGroups, wave, lane);
    if (lane == 0 && writeOut) {
        waveCycles[wave] = t1 - t0;
        waveChecksums[wave] = acc;
    }
}

#define DEFINE_FILLER_CONTROL(name, F)                                         \
extern "C" __global__ void name(PROBE_ARGS)                                    \
{                                                                              \
    PROBE_HEADER(2);                                                           \
    fillerControlBody<F>(wave, lane, repeatGroups, waveCycles,                 \
                         waveChecksums, writeOut);                             \
}
DEFINE_FILLER_CONTROL(lds_probe_filler_f4_kernel, 4)
DEFINE_FILLER_CONTROL(lds_probe_filler_f8_kernel, 8)
DEFINE_FILLER_CONTROL(lds_probe_filler_f16_kernel, 16)
DEFINE_FILLER_CONTROL(lds_probe_filler_f24_kernel, 24)
DEFINE_FILLER_CONTROL(lds_probe_filler_f32_kernel, 32)

extern "C" __global__ void lds_probe_barrier_pc_kernel(PROBE_ARGS)
{
    PROBE_HEADER(2);
    (void)repeatGroups;
    (void)param0;
    (void)param1;
    (void)param2;
    const uint32_t addr = (lane & 15u) * 32u + (lane & 15u) * 0u;
    // Every lane uses a unique 16-byte slot; duplicate wave peers use the
    // same slots and data so the handoff has a deterministic checksum.
    const uint32_t slot = lane * 16u;
    const u32x4_t data = {lane + 1u, lane + 2u, lane + 3u, lane + 4u};
    u32x4_t out = {};
    uint32_t ctr = 0;
    const uint64_t t0 = clock64();
    for (; ctr < repeatGroups; ++ctr) {
        DsTraits<128>::store(slot, data);
        waitLgkm0();
        asm volatile("s_barrier" ::: "memory");
        out = DsTraits<128>::load(slot);
        waitLgkm0();
        asm volatile("s_barrier" ::: "memory");
    }
    const uint64_t t1 = clock64();
    uint32_t acc = reduceAdd(DsTraits<128>::fold(out) + repeatGroups, wave, lane);
    if (lane == 0 && writeOut) {
        waveCycles[wave] = t1 - t0;
        waveChecksums[wave] = acc;
    }
    (void)addr;
}


// Host-only dispatch and measurement harness.

__host__ void launchKernelByName(
    const std::string& name,
    uint32_t gridX, uint32_t blockX,
    uint64_t* cycles, uint32_t* checksums, uint32_t* sinks,
    const uint32_t* input, uint64_t* auxA, uint64_t* auxB,
    uint32_t repeat, uint32_t mask, uint32_t role,
    uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3)
{
#define LAUNCH_ONE(kernel)                                                     \
    if (name == #kernel) {                                                     \
        hipLaunchKernelGGL(kernel, dim3(gridX, 1, 1), dim3(blockX, 1, 1), 0,   \
                           nullptr, cycles, checksums, sinks, input, auxA,     \
                           auxB, repeat, mask, role, p0, p1, p2, p3);          \
        return;                                                                \
    }
    LAUNCH_ONE(lds_probe_w32_ld_f4_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f8_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f16_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f24_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f32_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f4_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f8_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f16_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f24_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f32_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f4_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f8_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f16_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f24_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f32_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w32_st_f4_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w32_st_f8_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w64_st_f4_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w64_st_f8_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f4_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f8_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f0_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w32_st_f0_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w64_st_f0_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f0_n1_k1_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f0_n1_k2_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f0_n1_k3_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f0_n2_k0_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f0_n2_k1_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f0_n2_k2_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f0_n2_k3_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f0_n4_k0_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f0_n4_k1_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f0_n4_k2_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f0_n4_k3_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f0_n8_k0_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f0_n8_k1_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f0_n8_k2_kernel)
    LAUNCH_ONE(lds_probe_w32_ld_f0_n8_k3_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f0_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f0_n1_k1_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f0_n1_k2_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f0_n1_k3_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f0_n2_k0_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f0_n2_k1_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f0_n2_k2_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f0_n2_k3_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f0_n4_k0_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f0_n4_k1_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f0_n4_k2_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f0_n4_k3_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f0_n8_k0_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f0_n8_k1_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f0_n8_k2_kernel)
    LAUNCH_ONE(lds_probe_w64_ld_f0_n8_k3_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n1_k1_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n1_k2_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n1_k3_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n2_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n2_k1_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n2_k2_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n2_k3_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n4_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n4_k1_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n4_k2_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n4_k3_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n8_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n8_k1_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n8_k2_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n8_k3_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n8_k4_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n8_k5_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n8_k6_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n8_k7_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n12_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_ld_f0_n16_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n12_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n16_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n1_k1_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n1_k2_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n1_k3_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n2_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n2_k1_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n2_k2_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n2_k3_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n4_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n4_k1_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n4_k2_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n4_k3_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n8_k0_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n8_k1_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n8_k2_kernel)
    LAUNCH_ONE(lds_probe_w128_st_f0_n8_k3_kernel)
    LAUNCH_ONE(lds_probe_conflict_w32_ld_kernel)
    LAUNCH_ONE(lds_probe_conflict_w64_ld_kernel)
    LAUNCH_ONE(lds_probe_conflict_w128_ld_kernel)
    LAUNCH_ONE(lds_probe_conflict_w32_st_kernel)
    LAUNCH_ONE(lds_probe_conflict_w64_st_kernel)
    LAUNCH_ONE(lds_probe_conflict_w128_st_kernel)
    LAUNCH_ONE(lds_probe_conflict_w128_ld_n8_k0_kernel)
    LAUNCH_ONE(lds_probe_conflict_w128_ld_n12_k0_kernel)
    LAUNCH_ONE(lds_probe_conflict_w128_ld_n16_k0_kernel)
    LAUNCH_ONE(lds_probe_conflict_w128_st_n8_k0_kernel)
    LAUNCH_ONE(lds_probe_conflict_w128_st_n12_k0_kernel)
    LAUNCH_ONE(lds_probe_conflict_w128_st_n16_k0_kernel)
    LAUNCH_ONE(lds_probe_partition48_w128_ld_f0_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_partition64_w128_ld_f0_n1_k0_kernel)
    LAUNCH_ONE(lds_probe_rw_w32_kernel)
    LAUNCH_ONE(lds_probe_rw_w128_kernel)
    LAUNCH_ONE(lds_probe_rw2_w32_kernel)
    LAUNCH_ONE(lds_probe_rw2_w128_kernel)
    LAUNCH_ONE(lds_probe_fragment_load_kernel)
    LAUNCH_ONE(lds_probe_fragment_wmma1_kernel)
    LAUNCH_ONE(lds_probe_fragment_wmma2_kernel)
    LAUNCH_ONE(lds_probe_barrier_kernel)
    LAUNCH_ONE(lds_probe_barrier_skew16_kernel)
    LAUNCH_ONE(lds_probe_barrier_skew64_kernel)
    LAUNCH_ONE(lds_probe_empty_kernel)
    LAUNCH_ONE(lds_probe_filler_f4_kernel)
    LAUNCH_ONE(lds_probe_filler_f8_kernel)
    LAUNCH_ONE(lds_probe_filler_f16_kernel)
    LAUNCH_ONE(lds_probe_filler_f24_kernel)
    LAUNCH_ONE(lds_probe_filler_f32_kernel)
    LAUNCH_ONE(lds_probe_barrier_pc_kernel)
#undef LAUNCH_ONE
    fail("unknown kernel: " + name);
}

__host__ uint32_t initWord(uint32_t word)
{
    return (word * kInitSeed) ^ kInitXor;
}

__host__ uint32_t patternAddress(
    uint32_t lane, uint32_t stride, uint32_t pattern, uint32_t offset)
{
    switch (pattern) {
    case 1: return 0;
    case 2: return (lane & 15u) * stride;
    case 3: return lane * stride + 4u;
    case 4: return lane * stride + 8u;
    case 5: return (lane & 15u) * stride + offset;
    default: return lane * stride + offset;
    }
}

__host__ uint32_t initFoldAt(uint32_t byteAddr)
{
    const uint32_t word = byteAddr / 4u;
    const uint32_t shift = (byteAddr % 4u) * 8u;
    const uint64_t combined = static_cast<uint64_t>(initWord(word)) |
        (static_cast<uint64_t>(initWord(word + 1u)) << 32);
    return static_cast<uint32_t>((combined >> shift) & 0xffffffffu);
}

__host__ uint32_t readFold(
    uint32_t lane, uint32_t width, uint32_t stride, uint32_t pattern,
    uint32_t offset, bool fragment, bool store)
{
    if (fragment) {
        return 8u * kFragmentHalfOne;
    }
    uint32_t addr = patternAddress(lane, stride, pattern, offset);
    uint32_t sum = 0;
    if (store) {
        for (uint32_t w = 0; w < width / 32u; ++w) {
            sum += kStoreWord + w;
        }
        return sum;
    }
    for (uint32_t w = 0; w < width / 32u; ++w) {
        sum += initFoldAt(addr + 4u * w);
    }
    return sum;
}

__host__ uint32_t expectedChecksum(
    const std::string& kernel, uint32_t repeat, uint32_t wave,
    uint32_t stride, uint32_t pattern, uint32_t offset,
    uint32_t role, uint32_t skewStep, bool wmma, uint32_t wmmaCount,
    uint32_t p2, uint32_t p3)
{
    bool isStore = kernel.find("_st_") != std::string::npos;
    bool isFragment = kernel.find("fragment_") != std::string::npos;
    if (kernel.find("barrier_pc") != std::string::npos) {
        return 2304u + 32u * repeat;
    }
    if (kernel.find("empty_") != std::string::npos) {
        return 496u + 32u * wave + repeat;
    }
    if (kernel.find("filler_") != std::string::npos) {
        auto fp = kernel.find("filler_f");
        uint32_t f = static_cast<uint32_t>(std::strtoul(kernel.c_str() + fp + 8, nullptr, 10));
        uint32_t base = 496u + 32u * (wave + 1u) + 2544u + 32u * (wave ^ 0xaau);
        return base + 32u * f * repeat + 32u * repeat;
    }
    if (kernel.find("barrier_") != std::string::npos) {
        uint32_t skew = ((wave & 1u) != 0) ? skewStep : 0u;
        return 496u + 32u * wave + 32u * skew * repeat + repeat;
    }
    if (isFragment) {
        if (wmma) {
            float v = static_cast<float>(16u * wmmaCount * repeat);
            uint32_t bits = 0;
            std::memcpy(&bits, &v, sizeof(bits));
            return bits;
        }
        uint32_t fold = 8u * kFragmentHalfOne;
        return 32u * (fold + repeat);
    }

    uint32_t width = 32;
    if (kernel.find("_w64_") != std::string::npos) {
        width = 64;
    } else if (kernel.find("_w128_") != std::string::npos) {
        width = 128;
    }
    uint32_t n = 1;
    auto pos = kernel.find("_n");
    if (pos != std::string::npos) {
        n = static_cast<uint32_t>(std::strtoul(kernel.c_str() + pos + 2, nullptr, 10));
    }
    bool isRW2 = kernel.find("_rw2_") != std::string::npos;
    if (kernel.find("_rw_") != std::string::npos || isRW2) {
        bool writer = (role & (1u << wave)) != 0;
        uint32_t readDelta = 2048u;
        uint32_t activeLanes = 32u;
        if (isRW2) {
            readDelta = p2 != 0 ? p2 : 2048u;
            activeLanes = p3 != 0 ? p3 : 32u;
        } else {
            readDelta = p3 != 0 ? p3 : 2048u;
        }
        uint32_t sum = 0;
        for (uint32_t lane = 0; lane < 32; ++lane) {
            if (lane >= activeLanes) continue;
            uint32_t addr = isRW2 ? lane * stride : patternAddress(lane, stride, pattern, offset);
            uint32_t got = 0;
            uint32_t shifted = writer ? addr : addr + readDelta;
            if (writer && !isRW2) {
                got = readFold(lane, width, stride, pattern, offset, false, true);
            } else {
                for (uint32_t w = 0; w < width / 32u; ++w) {
                    got += initFoldAt(shifted + 4u * w);
                }
            }
            sum += got + repeat;
        }
        return sum;
    }
    uint32_t filler = 0;
    auto fpos = kernel.find("_f");
    if (fpos != std::string::npos) {
        filler = static_cast<uint32_t>(std::strtoul(kernel.c_str() + fpos + 2, nullptr, 10));
    }
    uint32_t sum = 0;
    const uint32_t copies = isStore ? 1u : n;
    for (uint32_t lane = 0; lane < 32; ++lane) {
        uint32_t got = readFold(lane, width, stride, pattern, offset, false, isStore);
        uint32_t base = lane + (wave + 1u) + (lane ^ 0x55u) + (wave ^ 0xaau);
        sum += base + copies * got + repeat;
    }
    sum += 32u * filler * repeat;
    return sum;
}

bool isWmmaKernel(const std::string& k)
{
    return k == "lds_probe_fragment_wmma1_kernel" ||
           k == "lds_probe_fragment_wmma2_kernel";
}

uint32_t wmmaCountForKernel(const std::string& k)
{
    return k == "lds_probe_fragment_wmma2_kernel" ? 2u : 1u;
}

}  // namespace

int main(int argc, char** argv)
{
    std::string kernel = "lds_probe_w128_ld_f0_n1_k0_kernel";
    uint32_t repeat = 256;
    uint32_t gridX = 1;
    uint32_t blockX = 32;
    uint32_t mask = 0x01;
    uint32_t role = 0;
    uint32_t p0 = 4, p1 = 0, p2 = 0, p3 = 0;
    uint32_t warmup = 2;
    uint32_t iters = 3;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--kernel") == 0) {
            if (i + 1 >= argc) fail("--kernel requires a value");
            kernel = argv[++i];
        } else if (std::strcmp(argv[i], "--repeat") == 0) {
            repeat = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--grid-x") == 0) {
            gridX = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--block-x") == 0) {
            blockX = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--mask") == 0) {
            mask = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--role") == 0) {
            role = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--param0") == 0) {
            p0 = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--param1") == 0) {
            p1 = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--param2") == 0) {
            p2 = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--param3") == 0) {
            p3 = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--warmup") == 0) {
            warmup = parseUint(argv, i, argc);
        } else if (std::strcmp(argv[i], "--iters") == 0) {
            iters = parseUint(argv, i, argc);
        } else {
            fail(std::string("unknown argument: ") + argv[i]);
        }
    }
    if (blockX == 0 || blockX % kWaveSize != 0 || blockX > kMaxWaves * kWaveSize) {
        fail("--block-x must be a multiple of 32 and at most 512");
    }
    const uint32_t waves = blockX / kWaveSize;
    std::vector<uint32_t> hostInput(2048);
    for (size_t i = 0; i < hostInput.size(); ++i) {
        hostInput[i] = static_cast<uint32_t>(i);
    }
    std::vector<uint64_t> hostCycles(kMaxWaves, 0);
    std::vector<uint32_t> hostChecksums(kMaxWaves, 0);
    std::vector<uint32_t> hostSinks(kMaxWaves, 0);
    std::vector<long double> sumCycles(kMaxWaves, 0.0L);
    std::vector<uint32_t> lastChecksums(kMaxWaves, 0);

    uint32_t* deviceInput = nullptr;
    uint64_t* deviceCycles = nullptr;
    uint32_t* deviceChecksums = nullptr;
    uint32_t* deviceSinks = nullptr;
    uint64_t* deviceAuxA = nullptr;
    uint64_t* deviceAuxB = nullptr;
    checkHip(hipMalloc(&deviceInput, hostInput.size() * sizeof(uint32_t)), "input");
    checkHip(hipMalloc(&deviceCycles, kMaxWaves * sizeof(uint64_t)), "cycles");
    checkHip(hipMalloc(&deviceChecksums, kMaxWaves * sizeof(uint32_t)), "checksums");
    checkHip(hipMalloc(&deviceSinks, kMaxWaves * sizeof(uint32_t)), "sinks");
    checkHip(hipMalloc(&deviceAuxA, 16 * sizeof(uint64_t)), "auxA");
    checkHip(hipMalloc(&deviceAuxB, 16 * sizeof(uint64_t)), "auxB");
    checkHip(hipMemcpy(deviceInput, hostInput.data(),
                       hostInput.size() * sizeof(uint32_t), hipMemcpyHostToDevice),
             "copy input");

    for (uint32_t i = 0; i < warmup + iters; ++i) {
        launchKernelByName(kernel, gridX, blockX, deviceCycles, deviceChecksums,
                           deviceSinks, deviceInput, deviceAuxA, deviceAuxB,
                           repeat, mask, role, p0, p1, p2, p3);
        checkHip(hipGetLastError(), "kernel launch");
        checkHip(hipDeviceSynchronize(), "synchronize");
        if (i >= warmup) {
            checkHip(hipMemcpy(hostCycles.data(), deviceCycles,
                               kMaxWaves * sizeof(uint64_t), hipMemcpyDeviceToHost),
                     "copy cycles");
            checkHip(hipMemcpy(hostChecksums.data(), deviceChecksums,
                               kMaxWaves * sizeof(uint32_t), hipMemcpyDeviceToHost),
                     "copy checksums");
            bool wmma = isWmmaKernel(kernel);
            uint32_t wmmaCount = wmma ? wmmaCountForKernel(kernel) : 0;
            for (uint32_t w = 0; w < waves; ++w) {
                sumCycles[w] += static_cast<long double>(hostCycles[w]);
                lastChecksums[w] = hostChecksums[w];
                if ((mask & (1u << w)) == 0) {
                    if (lastChecksums[w] != 0) {
                        fail("inactive wave checksum mismatch");
                    }
                    continue;
                }
                const uint32_t want = expectedChecksum(
                    kernel, repeat, w, p0, p1, p2, role, p0, wmma, wmmaCount,
                    p2, p3);
                if (lastChecksums[w] != want) {
                    std::cerr << "checksum mismatch wave " << w << ": got "
                              << lastChecksums[w] << " want " << want << "\n";
                    fail("checksum mismatch");
                }
            }
        }
    }

    std::cout << "lds_fragment_probe: kernel=" << kernel
              << " grid_x=" << gridX << " block_x=" << blockX
              << " repeat=" << repeat << " mask=" << mask
              << " role=" << role << " p0=" << p0 << " p1=" << p1
              << " p2=" << p2 << " p3=" << p3 << "\n";
    for (uint32_t w = 0; w < waves; ++w) {
        if ((mask & (1u << w)) == 0) {
            continue;
        }
        const long double avg = sumCycles[w] / iters;
        std::cout << "  wave" << w << ": avg_cycles=" << static_cast<double>(avg)
                  << " checksum=" << lastChecksums[w] << "\n";
    }
    (void)hipFree(deviceInput);
    (void)hipFree(deviceCycles);
    (void)hipFree(deviceChecksums);
    (void)hipFree(deviceSinks);
    (void)hipFree(deviceAuxA);
    (void)hipFree(deviceAuxB);
    return 0;
}
