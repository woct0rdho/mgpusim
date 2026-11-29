#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#define CHECK_HIP(cmd)                                                           \
    do {                                                                         \
        const hipError_t error__ = (cmd);                                        \
        if (error__ != hipSuccess) {                                             \
            std::ostringstream stream__;                                         \
            stream__ << "HIP error: " << hipGetErrorString(error__)             \
                     << " at " << __FILE__ << ':' << __LINE__;                  \
            throw std::runtime_error(stream__.str());                            \
        }                                                                        \
    } while (false)

namespace {

constexpr int kWaveSize = 32;
constexpr int kWmmaM = 16;
constexpr int kWmmaN = 16;
constexpr int kWmmaK = 16;

struct Options {
    std::string target;
    std::string hsaco;
    std::string output;
    std::string kernel_config;
    std::string input_pattern;
    int64_t m = 16;
    int64_t n = 32;
    int64_t k = 32;
    bool bias = false;
    bool scale = false;
    bool use_fp8_e5m2 = false;
    bool output_fp16 = false;
    bool input_pattern_set = false;
};

struct MMConfig {
    int block_warps_m;
    int block_warps_n;
    int unroll_k;
    int repeat_m;
    int repeat_n;
};

struct ScaledConfig {
    int block_warps_m;
    int block_warps_n;
    int unroll_k;
    int repeat_m;
    int repeat_n;
    bool prefetch;
    bool use_fp8_e5m2;
    bool output_fp16;
};

struct Fp8Value {
    uint8_t bits;
    float value;
};

constexpr std::array<Fp8Value, 6> kFP8E4M3Values{{
    {0x38, 1.0f},
    {0xb8, -1.0f},
    {0x30, 0.5f},
    {0xb0, -0.5f},
    {0x3c, 1.5f},
    {0xbc, -1.5f},
}};

constexpr std::array<Fp8Value, 6> kFP8E5M2Values{{
    {0x3c, 1.0f},
    {0xbc, -1.0f},
    {0x38, 0.5f},
    {0xb8, -0.5f},
    {0x3e, 1.5f},
    {0xbe, -1.5f},
}};

std::vector<std::string> split_csv(const std::string& raw)
{
    std::vector<std::string> parts;
    std::stringstream stream(raw);
    std::string part;
    while (std::getline(stream, part, ',')) {
        parts.push_back(part);
    }
    return parts;
}

bool parse_bool_field(const std::string& raw)
{
    if (raw == "0" || raw == "false" || raw == "FALSE") {
        return false;
    }

    if (raw == "1" || raw == "true" || raw == "TRUE") {
        return true;
    }

    throw std::runtime_error("boolean field must be one of 0, 1, false, true: " + raw);
}

int parse_int_field(const std::string& raw, const std::string& field_name)
{
    try {
        return std::stoi(raw);
    } catch (const std::exception& err) {
        throw std::runtime_error("failed to parse " + field_name + ": " + err.what());
    }
}

int64_t parse_int64_field(const std::string& raw, const std::string& field_name)
{
    try {
        return std::stoll(raw);
    } catch (const std::exception& err) {
        throw std::runtime_error("failed to parse " + field_name + ": " + err.what());
    }
}

Options parse_options(int argc, char** argv)
{
    Options opts;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_value = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("missing value for ") + name);
            }

            return argv[++i];
        };

        if (arg == "-target") {
            opts.target = need_value("-target");
        } else if (arg == "-hsaco") {
            opts.hsaco = need_value("-hsaco");
        } else if (arg == "-output") {
            opts.output = need_value("-output");
        } else if (arg == "-kernel-config") {
            opts.kernel_config = need_value("-kernel-config");
        } else if (arg == "-input-pattern") {
            opts.input_pattern = need_value("-input-pattern");
            opts.input_pattern_set = true;
        } else if (arg == "-m") {
            opts.m = parse_int64_field(need_value("-m"), "-m");
        } else if (arg == "-n") {
            opts.n = parse_int64_field(need_value("-n"), "-n");
        } else if (arg == "-k") {
            opts.k = parse_int64_field(need_value("-k"), "-k");
        } else if (arg == "-bias") {
            opts.bias = true;
        } else if (arg == "-scale") {
            opts.scale = true;
        } else if (arg == "-use-fp8-e5m2") {
            opts.use_fp8_e5m2 = true;
        } else if (arg == "-output-fp16") {
            opts.output_fp16 = true;
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }

    if (opts.target != "mm_fp16" && opts.target != "scaled_mm") {
        throw std::runtime_error("-target must be one of mm_fp16 or scaled_mm");
    }

    if (opts.kernel_config.empty()) {
        throw std::runtime_error("-kernel-config is required");
    }

    if (opts.output.empty()) {
        throw std::runtime_error("-output is required");
    }

    if (!opts.input_pattern_set) {
        opts.input_pattern = opts.target == "mm_fp16" ? "zero" : "checker";
    }

    if (opts.hsaco.empty()) {
        throw std::runtime_error(
            "-hsaco is required: pass the gfx1151 HSACO extracted from the "
            "Feather host object");
    }

    return opts;
}

MMConfig parse_mm_config(const std::string& raw)
{
    const auto parts = split_csv(raw);
    if (parts.size() != 5 && parts.size() != 8) {
        throw std::runtime_error(
            "invalid mm_fp16 -kernel-config: want 5 comma-separated tile fields");
    }

    MMConfig config{};
    config.block_warps_m = parse_int_field(parts[0], "block_warps_m");
    config.block_warps_n = parse_int_field(parts[1], "block_warps_n");
    config.unroll_k = parse_int_field(parts[2], "unroll_k");
    config.repeat_m = parse_int_field(parts[3], "repeat_m");
    config.repeat_n = parse_int_field(parts[4], "repeat_n");
    return config;
}

ScaledConfig parse_scaled_config(const std::string& raw)
{
    const auto parts = split_csv(raw);
    if (parts.size() != 6) {
        throw std::runtime_error(
            "invalid scaled_mm -kernel-config: want 6 comma-separated fields");
    }

    ScaledConfig config{};
    config.block_warps_m = parse_int_field(parts[0], "block_warps_m");
    config.block_warps_n = parse_int_field(parts[1], "block_warps_n");
    config.unroll_k = parse_int_field(parts[2], "unroll_k");
    config.repeat_m = parse_int_field(parts[3], "repeat_m");
    config.repeat_n = parse_int_field(parts[4], "repeat_n");
    config.prefetch = parse_bool_field(parts[5]);
    return config;
}

void validate_launch_dimensions(
    const int threads_per_block,
    const int64_t block_m,
    const int64_t block_n,
    const int64_t chunk_k,
    const Options& opts)
{
    if (threads_per_block > 1024) {
        throw std::runtime_error("kernel config exceeds 1024 threads per block");
    }

    if (opts.m % block_m != 0 || opts.n % block_n != 0 || opts.k % chunk_k != 0) {
        throw std::runtime_error("launch dimensions do not satisfy the kernel tiling constraints");
    }
}

uint16_t float32_to_half_bits(const float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));

    const uint16_t sign = static_cast<uint16_t>((bits >> 31) & 0x1u);
    const int exp = static_cast<int>((bits >> 23) & 0xffu);
    const uint32_t frac = bits & 0x7fffffu;

    uint16_t half_exp = 0;
    uint16_t half_frac = 0;

    if (exp == 0) {
        half_exp = 0;
        half_frac = 0;
    } else if (exp == 0xff) {
        half_exp = 31;
        if (frac != 0) {
            half_frac = 1;
        }
    } else {
        const int new_exp = exp - 127 + 15;
        if (new_exp >= 31) {
            half_exp = 31;
            half_frac = 0;
        } else if (new_exp <= 0) {
            half_exp = 0;
            half_frac = 0;
        } else {
            half_exp = static_cast<uint16_t>(new_exp);
            half_frac = static_cast<uint16_t>(frac >> 13);
        }
    }

    return static_cast<uint16_t>((sign << 15) | (half_exp << 10) | half_frac);
}

uint16_t float32_to_bfloat16_bits(const float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<uint16_t>(bits >> 16);
}

uint16_t float32_to_output_bits(const float value, const bool output_fp16)
{
    if (output_fp16) {
        return float32_to_half_bits(value);
    }

    return float32_to_bfloat16_bits(value);
}

void put_uint64(std::vector<uint8_t>& buffer, const size_t offset, const uint64_t value)
{
    std::memcpy(buffer.data() + offset, &value, sizeof(value));
}

void put_uint32(std::vector<uint8_t>& buffer, const size_t offset, const uint32_t value)
{
    std::memcpy(buffer.data() + offset, &value, sizeof(value));
}

bool mm_a_wsgr(const MMConfig& config, const int64_t m)
{
    if (config.block_warps_n == 1) {
        return false;
    }

    if (config.repeat_m == 1 || config.repeat_m >= 8) {
        return false;
    }

    if (config.repeat_m == 2) {
        if (config.block_warps_m > config.block_warps_n) {
            return config.unroll_k == 2 || m >= 512;
        }
        return false;
    }

    return config.block_warps_m == config.block_warps_n && config.unroll_k == 2;
}

bool mm_b_prefetch(const MMConfig& config, const int64_t m, const int64_t n, const int64_t k)
{
    const int64_t block_n = static_cast<int64_t>(kWmmaN * config.block_warps_n * config.repeat_n);

    if (k >= 8192) {
        if (config.block_warps_n >= 4) {
            return true;
        }

        if (config.block_warps_m == config.block_warps_n) {
            return m <= 512;
        }

        return m <= 256 || m >= 2048;
    }

    if (k <= 2048 && n >= 8192) {
        if (block_n >= 256) {
            return m <= 2048;
        }
        return false;
    }

    return false;
}

bool mm_tail_free(const MMConfig& config, const Options& opts)
{
    return opts.m % (kWmmaM * config.block_warps_m * config.repeat_m) == 0 &&
           opts.n % (kWmmaN * config.block_warps_n * config.repeat_n) == 0 &&
           opts.k % (kWmmaK * config.unroll_k) == 0;
}

std::string mm_kernel_symbol(const MMConfig& config, const Options& opts)
{
    std::ostringstream stream;
    stream << "_ZN12_GLOBAL__N_114mm_fp16_kernelILi"
           << config.block_warps_m
           << "ELi" << config.block_warps_n
           << "ELi" << config.unroll_k
           << "ELi" << config.repeat_m
           << "ELi" << config.repeat_n
           << "ELb" << static_cast<int>(mm_a_wsgr(config, opts.m))
           << "ELb" << static_cast<int>(mm_b_prefetch(config, opts.m, opts.n, opts.k))
           << "ELb" << static_cast<int>(mm_tail_free(config, opts))
           << "EEEvPK6__halfS3_S3_PS1_llliii";
    return stream.str();
}

std::string scaled_kernel_symbol(const ScaledConfig& config, const Options& opts)
{
    const bool tail_free =
        opts.m % (kWmmaM * config.block_warps_m * config.repeat_m) == 0 &&
        opts.n % (kWmmaN * config.block_warps_n * config.repeat_n) == 0 &&
        opts.k % (kWmmaK * config.unroll_k) == 0;
    std::ostringstream stream;
    stream << "_ZN12_GLOBAL__N_116scaled_mm_kernelILi"
           << config.block_warps_m
           << "ELi" << config.block_warps_n
           << "ELi" << config.unroll_k
           << "ELi" << config.repeat_m
           << "ELi" << config.repeat_n
           << "ELb" << static_cast<int>(config.use_fp8_e5m2)
           << "ELb0"
           << "ELb" << static_cast<int>(config.output_fp16)
           << "ELb" << static_cast<int>(tail_free)
           << "ELb" << static_cast<int>(config.prefetch)
           << "EEEvPKtPKhPKfS2_Ptlllii";
    return stream.str();
}

template <typename T>
void write_binary_file(const std::string& path, const std::vector<T>& data)
{
    const auto out_path = std::filesystem::path(path);
    if (out_path.has_parent_path()) {
        std::filesystem::create_directories(out_path.parent_path());
    }

    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("failed to open output file: " + path);
    }

    output.write(reinterpret_cast<const char*>(data.data()),
                 static_cast<std::streamsize>(data.size() * sizeof(T)));
    if (!output) {
        throw std::runtime_error("failed to write output file: " + path);
    }
}

void launch_mm_fp16_oracle(const Options& opts)
{
    const MMConfig config = parse_mm_config(opts.kernel_config);
    const int threads_per_block = kWaveSize * config.block_warps_m * config.block_warps_n;
    const int64_t block_m = static_cast<int64_t>(kWmmaM * config.block_warps_m * config.repeat_m);
    const int64_t block_n = static_cast<int64_t>(kWmmaN * config.block_warps_n * config.repeat_n);
    const int64_t chunk_k = static_cast<int64_t>(kWmmaK * config.unroll_k);
    validate_launch_dimensions(threads_per_block, block_m, block_n, chunk_k, opts);

    const size_t a_elems = static_cast<size_t>(opts.m * opts.k);
    const size_t b_elems = static_cast<size_t>(opts.k * opts.n);
    const size_t bias_elems = static_cast<size_t>(opts.n);
    const size_t out_elems = static_cast<size_t>(opts.m * opts.n);

    std::vector<uint16_t> a_data(a_elems, 0);
    std::vector<uint16_t> b_prepacked(b_elems, 0);
    std::vector<uint16_t> bias_data(bias_elems, 0);
    std::vector<uint16_t> out_data(out_elems, 0);

    if (opts.input_pattern == "checker") {
        for (int64_t row = 0; row < opts.m; ++row) {
            for (int64_t kk = 0; kk < opts.k; ++kk) {
                const size_t index = static_cast<size_t>(row * opts.k + kk);
                a_data[index] = float32_to_half_bits(static_cast<float>((row + kk) & 1));
            }
        }

        for (int64_t kk_base = 0; kk_base < opts.k; kk_base += 8) {
            for (int64_t col = 0; col < opts.n; ++col) {
                for (int64_t kk1 = 0; kk1 < 8; ++kk1) {
                    const size_t dst = static_cast<size_t>(kk_base * opts.n + col * 8 + kk1);
                    b_prepacked[dst] = float32_to_half_bits(static_cast<float>(((kk_base + kk1) + col) & 1));
                }
            }
        }

        if (opts.bias) {
            for (int64_t col = 0; col < opts.n; ++col) {
                bias_data[static_cast<size_t>(col)] = float32_to_half_bits(static_cast<float>(col & 1));
            }
        }
    } else if (opts.input_pattern != "zero") {
        throw std::runtime_error("unsupported input pattern: " + opts.input_pattern);
    }

    hipModule_t module = nullptr;
    hipFunction_t function = nullptr;
    void* d_a = nullptr;
    void* d_b = nullptr;
    void* d_bias = nullptr;
    void* d_out = nullptr;

    CHECK_HIP(hipModuleLoad(&module, opts.hsaco.c_str()));
    const std::string symbol = mm_kernel_symbol(config, opts);
    CHECK_HIP(hipModuleGetFunction(&function, module, symbol.c_str()));

    CHECK_HIP(hipMalloc(&d_a, a_data.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_b, b_prepacked.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_bias, bias_data.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_out, out_data.size() * sizeof(uint16_t)));

    CHECK_HIP(hipMemcpy(d_a, a_data.data(), a_data.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_b, b_prepacked.data(), b_prepacked.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_bias, bias_data.data(), bias_data.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(d_out, 0, out_data.size() * sizeof(uint16_t)));

    // Grouping trades A-panel reuse for B-panel reuse; the shipped heuristic
    // only groups a small M against a very large weight.
    int group_m = 1;
    int group_n = 1;
    const int64_t num_m_blocks = (opts.m + block_m - 1) / block_m;
    if (opts.m <= 512 && num_m_blocks > 1 && opts.n * opts.k * 2 >= (int64_t(512) << 20)) {
        group_m = 8;
    }
    const int64_t num_n_blocks = (opts.n + block_n - 1) / block_n;
    const int64_t num_m_groups = (num_m_blocks + group_m - 1) / group_m;
    const int64_t num_n_groups = (num_n_blocks + group_n - 1) / group_n;
    const uint32_t grid_x = static_cast<uint32_t>(
        num_m_groups * num_n_groups * group_m * group_n);

    std::vector<uint8_t> kernargs(68, 0);
    put_uint64(kernargs, 0, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_a)));
    put_uint64(kernargs, 8, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_b)));
    put_uint64(kernargs, 16, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_bias)));
    put_uint64(kernargs, 24, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_out)));
    put_uint64(kernargs, 32, static_cast<uint64_t>(opts.m));
    put_uint64(kernargs, 40, static_cast<uint64_t>(opts.n));
    put_uint64(kernargs, 48, static_cast<uint64_t>(opts.k));
    if (opts.bias) {
        put_uint32(kernargs, 56, 1);
    }
    put_uint32(kernargs, 60, static_cast<uint32_t>(group_m));
    put_uint32(kernargs, 64, static_cast<uint32_t>(group_n));
    size_t kernarg_size = kernargs.size();
    void* extra[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER,
        kernargs.data(),
        HIP_LAUNCH_PARAM_BUFFER_SIZE,
        &kernarg_size,
        HIP_LAUNCH_PARAM_END,
    };

    CHECK_HIP(hipModuleLaunchKernel(
        function,
        grid_x,
        1,
        1,
        static_cast<uint32_t>(threads_per_block),
        1,
        1,
        0,
        nullptr,
        nullptr,
        extra));
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(out_data.data(), d_out, out_data.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

    write_binary_file(opts.output, out_data);

    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_bias));
    CHECK_HIP(hipFree(d_b));
    CHECK_HIP(hipFree(d_a));
    CHECK_HIP(hipModuleUnload(module));
}

void launch_scaled_mm_oracle(const Options& opts)
{
    ScaledConfig config = parse_scaled_config(opts.kernel_config);
    config.use_fp8_e5m2 = opts.use_fp8_e5m2;
    config.output_fp16 = opts.output_fp16;
    const int threads_per_block = kWaveSize * config.block_warps_m * config.block_warps_n;
    const int64_t block_m = static_cast<int64_t>(kWmmaM * config.block_warps_m * config.repeat_m);
    const int64_t block_n = static_cast<int64_t>(kWmmaN * config.block_warps_n * config.repeat_n);
    const int64_t chunk_k = static_cast<int64_t>(kWmmaK * config.unroll_k);
    validate_launch_dimensions(threads_per_block, block_m, block_n, chunk_k, opts);

    const size_t a_elems = static_cast<size_t>(opts.m * opts.k);
    const size_t b_elems = static_cast<size_t>(opts.k * opts.n);
    const size_t bias_elems = static_cast<size_t>(opts.n);
    const size_t out_elems = static_cast<size_t>(opts.m * opts.n);

    std::vector<uint16_t> a_data(a_elems, 0);
    std::vector<uint8_t> b_data(b_elems, 0);
    std::vector<float> scale_data(1, 0.0f);
    std::vector<uint16_t> bias_data(bias_elems, 0);
    std::vector<uint16_t> out_data(out_elems, 0);

    if (opts.input_pattern == "checker") {
        const std::array<float, 4> a_pattern{{1.0f, -0.5f, 0.75f, -1.25f}};
        for (int64_t row = 0; row < opts.m; ++row) {
            for (int64_t kk = 0; kk < opts.k; ++kk) {
                const float value = a_pattern[static_cast<size_t>((row + kk) % a_pattern.size())];
                a_data[static_cast<size_t>(row * opts.k + kk)] = float32_to_half_bits(value);
            }
        }

        const auto& fp8_pattern = config.use_fp8_e5m2 ? kFP8E5M2Values : kFP8E4M3Values;
        for (int64_t kk_base = 0; kk_base < opts.k; kk_base += kWmmaK) {
            for (int64_t col = 0; col < opts.n; ++col) {
                for (int64_t kk1 = 0; kk1 < kWmmaK; ++kk1) {
                    const auto& entry = fp8_pattern[static_cast<size_t>((((kk_base + kk1) * 3) + col) % fp8_pattern.size())];
                    const size_t dst = static_cast<size_t>(kk_base * opts.n + col * kWmmaK + kk1);
                    b_data[dst] = entry.bits;
                }
            }
        }

        if (opts.scale) {
            scale_data[0] = 0.5f;
        }

        if (opts.bias) {
            const std::array<float, 4> bias_pattern{{-0.25f, 0.0f, 0.25f, 0.5f}};
            for (int64_t col = 0; col < opts.n; ++col) {
                const float value = bias_pattern[static_cast<size_t>(col % bias_pattern.size())];
                bias_data[static_cast<size_t>(col)] =
                    float32_to_output_bits(value, config.output_fp16);
            }
        }
    } else if (opts.input_pattern == "zero") {
        if (opts.scale) {
            scale_data[0] = 1.0f;
        }
    } else {
        throw std::runtime_error("unsupported input pattern: " + opts.input_pattern);
    }

    hipModule_t module = nullptr;
    hipFunction_t function = nullptr;
    void* d_a = nullptr;
    void* d_b = nullptr;
    void* d_scale = nullptr;
    void* d_bias = nullptr;
    void* d_out = nullptr;

    CHECK_HIP(hipModuleLoad(&module, opts.hsaco.c_str()));
    const std::string symbol = scaled_kernel_symbol(config, opts);
    CHECK_HIP(hipModuleGetFunction(&function, module, symbol.c_str()));

    CHECK_HIP(hipMalloc(&d_a, a_data.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_b, b_data.size() * sizeof(uint8_t)));
    CHECK_HIP(hipMalloc(&d_scale, scale_data.size() * sizeof(float)));
    CHECK_HIP(hipMalloc(&d_bias, bias_data.size() * sizeof(uint16_t)));
    CHECK_HIP(hipMalloc(&d_out, out_data.size() * sizeof(uint16_t)));

    CHECK_HIP(hipMemcpy(d_a, a_data.data(), a_data.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_b, b_data.data(), b_data.size() * sizeof(uint8_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(
        d_scale,
        scale_data.data(),
        scale_data.size() * sizeof(float),
        hipMemcpyHostToDevice));
    CHECK_HIP(hipMemcpy(d_bias, bias_data.data(), bias_data.size() * sizeof(uint16_t), hipMemcpyHostToDevice));
    CHECK_HIP(hipMemset(d_out, 0, out_data.size() * sizeof(uint16_t)));

    const uint32_t grid_x = static_cast<uint32_t>(opts.n / block_n);
    const uint32_t grid_y = static_cast<uint32_t>(opts.m / block_m);
    std::vector<uint8_t> kernargs(72, 0);
    put_uint64(kernargs, 0, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_a)));
    put_uint64(kernargs, 8, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_b)));
    put_uint64(kernargs, 16, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_scale)));
    put_uint64(kernargs, 24, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_bias)));
    put_uint64(kernargs, 32, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_out)));
    put_uint64(kernargs, 40, static_cast<uint64_t>(opts.m));
    put_uint64(kernargs, 48, static_cast<uint64_t>(opts.n));
    put_uint64(kernargs, 56, static_cast<uint64_t>(opts.k));
    if (opts.scale) {
        put_uint32(kernargs, 64, 1);
    }
    if (opts.bias) {
        put_uint32(kernargs, 68, 1);
    }
    size_t kernarg_size = kernargs.size();
    void* extra[] = {
        HIP_LAUNCH_PARAM_BUFFER_POINTER,
        kernargs.data(),
        HIP_LAUNCH_PARAM_BUFFER_SIZE,
        &kernarg_size,
        HIP_LAUNCH_PARAM_END,
    };

    CHECK_HIP(hipModuleLaunchKernel(
        function,
        grid_x,
        grid_y,
        1,
        static_cast<uint32_t>(threads_per_block),
        1,
        1,
        0,
        nullptr,
        nullptr,
        extra));
    CHECK_HIP(hipDeviceSynchronize());
    CHECK_HIP(hipMemcpy(out_data.data(), d_out, out_data.size() * sizeof(uint16_t), hipMemcpyDeviceToHost));

    write_binary_file(opts.output, out_data);

    CHECK_HIP(hipFree(d_out));
    CHECK_HIP(hipFree(d_bias));
    CHECK_HIP(hipFree(d_scale));
    CHECK_HIP(hipFree(d_b));
    CHECK_HIP(hipFree(d_a));
    CHECK_HIP(hipModuleUnload(module));
}

} // namespace

int main(int argc, char** argv)
{
    try {
        const Options opts = parse_options(argc, argv);
        if (opts.target == "mm_fp16") {
            launch_mm_fp16_oracle(opts);
        } else {
            launch_scaled_mm_oracle(opts);
        }
    } catch (const std::exception& err) {
        std::cerr << err.what() << std::endl;
        return 1;
    }

    return 0;
}
