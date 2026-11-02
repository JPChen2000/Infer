// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include "src/kernel/block_quantized_linear.h"

#include <limits>
#include <cstdlib>
#include <cstring>

#include "src/kernel/cuda/kernel_io.cuh"
#include "src/operator/block_quantized_linear_op.h"

namespace feather::kernel {
namespace {
constexpr int kWarps = 4;

__device__ float HalfScale(const uint8_t* block) {
    return __half2float(__ushort_as_half(static_cast<uint16_t>(block[0]) |
                                       (static_cast<uint16_t>(block[1]) << 8)));
}

// One warp owns an output channel. All lanes read adjacent packed weights
// and activations; weights stay compressed in the ordinary CUDA tensor cache.
// Prefill rows reuse that cache without materializing an expanded weight copy.
template <typename T, bool Q8>
__global__ void Project(const T* input, const uint8_t* weights, const T* bias, T* output,
                         int64_t k, int64_t n, size_t stride) {
    const int lane = threadIdx.x & 31;
    const int64_t channel = static_cast<int64_t>(blockIdx.x) * kWarps + threadIdx.x / 32;
    if (channel >= n) return;
    const T* activation = input + static_cast<int64_t>(blockIdx.y) * k;
    const uint8_t* packed = weights + channel * stride;
    float sum = 0.f;
    if constexpr (Q8) {
        for (int64_t b = 0; b < k / 32; ++b) {
            const uint8_t* block = packed + b * 34;
            const float w = __fmul_rn(HalfScale(block), static_cast<float>(static_cast<int8_t>(block[2 + lane])));
            sum += cuda_detail::ReadDevice(activation, b * 32 + lane) * w;
        }
    } else {
        for (int64_t b = 0; b < k / 256; ++b) {
            const uint8_t* block = packed + b * 144;
            const float d = HalfScale(block), dmin = HalfScale(block + 2);
            const uint8_t* scales = block + 4;
#pragma unroll
            for (int group = 0; group < 8; ++group) {
                const int scale = group < 4 ? scales[group] & 63
                    : (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
                const int minimum = group < 4 ? scales[group + 4] & 63
                    : (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
                const uint8_t levels = block[16 + (group / 2) * 32 + lane];
                const int level = group & 1 ? levels >> 4 : levels & 15;
                // Decode with separate rounded operations, as in DecodeQ4_K.
                const float w = __fsub_rn(__fmul_rn(__fmul_rn(d, static_cast<float>(scale)), static_cast<float>(level)),
                                          __fmul_rn(dmin, static_cast<float>(minimum)));
                sum += cuda_detail::ReadDevice(activation, b * 256 + group * 32 + lane) * w;
            }
        }
    }
    for (int delta = 16; delta; delta /= 2) sum += __shfl_down_sync(0xffffffffu, sum, delta);
    if (lane == 0) {
        if (bias) sum += cuda_detail::ReadDevice(bias, channel);
        cuda_detail::WriteDevice(output, static_cast<int64_t>(blockIdx.y) * n + channel, sum);
    }
}

// Two/four adjacent original lanes become independent accumulators in one
// thread. A warp owns several channels, sharing header/loop instructions.
// The reductions reproduce the scalar kernel's FP32 addition tree exactly.
// memcpy permits Q8's two-byte-aligned blocks without unaligned word loads.
template <int Values>
__device__ unsigned PackedBytes(const uint8_t* source) {
    if constexpr (Values == 2) {
        uint16_t value;
        memcpy(&value,source,sizeof(value));
        return value;
    } else {
        unsigned value;
        memcpy(&value,source,sizeof(value));
        return value;
    }
}

template <typename T, bool Q8, int Values>
__global__ void ProjectPacked(const T* input, const uint8_t* weights, const T* bias, T* output,
                              int64_t k, int64_t n, size_t stride) {
    constexpr int lanes = 32/Values;
    const int lane = threadIdx.x&31;
    const int64_t channel = (static_cast<int64_t>(blockIdx.x)*kWarps+threadIdx.x/32)*Values+lane/lanes;
    if (channel >= n) return;
    const unsigned mask = __activemask();
    const int column = (lane%lanes)*Values;
    const T* activation = input+static_cast<int64_t>(blockIdx.y)*k;
    const auto* packed = weights+channel*stride;
    float partial[Values] = {};
    if constexpr (Q8) {
        for (int64_t b = 0; b < k/32; ++b) {
            const auto* block = packed+b*34;
            const float d = HalfScale(block);
            const unsigned levels = PackedBytes<Values>(block+2+column);
#pragma unroll
            for (int j = 0; j < Values; ++j) {
                const float weight = __fmul_rn(d,static_cast<float>(static_cast<int8_t>(levels>>(8*j))));
                partial[j] += cuda_detail::ReadDevice(activation,b*32+column+j)*weight;
            }
        }
    } else {
        for (int64_t b = 0; b < k/256; ++b) {
            const auto* block = packed+b*144;
            const float d = HalfScale(block), dmin = HalfScale(block+2);
            const auto* scales = block+4;
#pragma unroll
            for (int group = 0; group < 8; ++group) {
                const int scale = group < 4 ? scales[group]&63
                    : (scales[group+4]&15)|((scales[group-4]>>6)<<4);
                const int minimum = group < 4 ? scales[group+4]&63
                    : (scales[group+4]>>4)|((scales[group]>>6)<<4);
                const unsigned levels = PackedBytes<Values>(block+16+(group/2)*32+column);
#pragma unroll
                for (int j = 0; j < Values; ++j) {
                    const int level = (levels>>(8*j+4*(group&1)))&15;
                    const float weight = __fsub_rn(__fmul_rn(__fmul_rn(d,static_cast<float>(scale)),static_cast<float>(level)),
                                                  __fmul_rn(dmin,static_cast<float>(minimum)));
                    partial[j] += cuda_detail::ReadDevice(activation,b*256+group*32+column+j)*weight;
                }
            }
        }
    }
    for (int delta = lanes/2; delta; delta /= 2) {
#pragma unroll
        for (int j = 0; j < Values; ++j) partial[j] += __shfl_down_sync(mask,partial[j],delta,lanes);
    }
    if (lane%lanes == 0) {
        float sum;
        if constexpr (Values == 2) sum = partial[0]+partial[1];
        else sum = (partial[0]+partial[2])+(partial[1]+partial[3]);
        if (bias) sum += cuda_detail::ReadDevice(bias,channel);
        cuda_detail::WriteDevice(output,static_cast<int64_t>(blockIdx.y)*n+channel,sum);
    }
}

template <typename T, int Values>
void LaunchPacked(const T* input, const uint8_t* weights, const T* bias, T* output,
                   int64_t k, int64_t n, int64_t rows, size_t stride, bool q8) {
    const dim3 grid(static_cast<unsigned>((n+kWarps*Values-1)/(kWarps*Values)),static_cast<unsigned>(rows));
    if (q8) ProjectPacked<T,true,Values><<<grid,kWarps*32,0,cuda_detail::InferenceStream()>>>(input,weights,bias,output,k,n,stride);
    else ProjectPacked<T,false,Values><<<grid,kWarps*32,0,cuda_detail::InferenceStream()>>>(input,weights,bias,output,k,n,stride);
}

template <DataType Dtype>
class CudaBlockQuantizedLinear final : public KernelBase {
 public:
    Status Supports() const override {
        const auto* p = ParamAs<operators::BlockQuantizedLinearParam>();
        if (!p || !p->input || p->input->data_type() != Dtype ||
            operators::BlockQuantizedLinearOp("validate", *p).CheckShape() != 0 ||
            p->n > std::numeric_limits<int>::max() || p->input->numel() / p->k > 65535)
            return Status::Error(StatusCode::kUnsupported, "invalid CUDA block quantized linear descriptors");
        return Status::Ok();
    }

    int32_t Prepare() override {
        if (!Supports().ok()) return -1;
        return ValidateWeights(*ParamAs<operators::BlockQuantizedLinearParam>()) ? 0 : -1;
    }

    int32_t compute() override {
        if (!Supports().ok()) return -1;
        auto* p = ParamAs<operators::BlockQuantizedLinearParam>();
        if (!cuda_detail::IsTensorReady<Dtype>(p->input.get()) ||
            (p->bias && !cuda_detail::IsTensorReady<Dtype>(p->bias.get())) || !ValidateWeights(*p)) return -1;
        auto shape = p->input->dims().data(); shape.back() = p->n;
        size_t bytes = 0;
        if (!CheckedTensorBytes(shape, Dtype, &bytes)) return -1;
        if (!p->out->IsInitialized() || p->out->memory_size() < bytes)
            p->out->ResetBuffer(std::make_shared<Buffer>(bytes), bytes);
        p->out->Resize(shape); p->out->set_data_type(Dtype); p->out->set_layout(p->input->layout());
        using T = cuda_detail::StorageT<Dtype>;
        cuda_detail::DeviceBuffer<T> input, bias, output;
        cuda_detail::DeviceBuffer<uint8_t> weight;
        if (cuda_detail::CopyTensorToDevice(p->input.get(), &input) != 0 ||
            cuda_detail::CopyTensorToDevice(p->weight.get(), &weight) != 0 ||
            (p->bias && cuda_detail::CopyTensorToDevice(p->bias.get(), &bias) != 0) ||
            cuda_detail::AllocateTensorOnDevice(p->out.get(), &output) != 0) return -1;
        const dim3 grid(static_cast<unsigned>((p->n + kWarps - 1) / kWarps),
                        static_cast<unsigned>(p->input->numel() / p->k));
        const size_t stride = quant::BlockQuantizedRowBytes(p->format, p->k);
        const char* mode = std::getenv("FEATHER_CUDA_BLOCK_QUANTIZED_LINEAR");
        const bool forced = mode && (std::strcmp(mode,"packed2") == 0 || std::strcmp(mode,"packed4") == 0);
        // Single-token projections need the scalar kernel's greater channel
        // parallelism to sustain cold-weight bandwidth. Prefill has more rows.
        if (p->n >= 128 && (p->input->numel()/p->k > 1 || forced) && (!mode || std::strcmp(mode,"scalar") != 0)) {
            // Four values amortize Q4 header decoding on wide projections;
            // two retain more parallel channels for Q8 and narrower outputs.
            const bool four = mode && std::strcmp(mode,"packed4") == 0 ? true
                : mode && std::strcmp(mode,"packed2") == 0 ? false
                : p->format == quant::BlockQuantFormat::kQ4_K && p->n >= 3072;
            if (four) LaunchPacked<T,4>(input.get(),weight.get(),bias.get(),output.get(),p->k,p->n,
                                       p->input->numel()/p->k,stride,p->format == quant::BlockQuantFormat::kQ8_0);
            else LaunchPacked<T,2>(input.get(),weight.get(),bias.get(),output.get(),p->k,p->n,
                                   p->input->numel()/p->k,stride,p->format == quant::BlockQuantFormat::kQ8_0);
        } else if (p->format == quant::BlockQuantFormat::kQ8_0)
            Project<T, true><<<grid, kWarps*32, 0, cuda_detail::InferenceStream()>>>(
                input.get(), weight.get(), bias.get(), output.get(), p->k, p->n, stride);
        else
            Project<T, false><<<grid, kWarps*32, 0, cuda_detail::InferenceStream()>>>(
                input.get(), weight.get(), bias.get(), output.get(), p->k, p->n, stride);
        if (cuda_detail::CudaCheck(cudaGetLastError()) != 0) return -1;
        return cuda_detail::CopyDeviceToTensor(&output, p->out.get());
    }

 private:
    bool ValidateWeights(const operators::BlockQuantizedLinearParam& p) {
        const auto& weight = *p.weight;
        size_t bytes = 0;
        if (!CheckedTensorBytes(weight.dims().data(), DataType::UINT8, &bytes) ||
            !weight.IsInitialized() || weight.memory_size() < bytes) return false;
        if (weight.is_immutable() && validated_storage_ == weight.storage()->id() &&
            validated_version_ == weight.mutation_version() && validated_offset_ == weight.offset() &&
            validated_bytes_ == bytes && validated_format_ == p.format) return true;
        const auto* packed = static_cast<const uint8_t*>(weight.raw_data());
        const bool q8 = p.format == quant::BlockQuantFormat::kQ8_0;
        const size_t block_bytes = q8 ? 34 : 144;
        for (size_t i = 0; i < bytes; i += block_bytes) {
            for (size_t h = 0; h < (q8 ? 2u : 4u); h += 2) {
                const uint16_t bits = static_cast<uint16_t>(packed[i+h]) |
                                      (static_cast<uint16_t>(packed[i+h+1]) << 8);
                // Accept finite nonnegative scales, including signed zero.
                if ((bits & 0x7c00u) == 0x7c00u || ((bits & 0x8000u) && (bits & 0x7fffu))) return false;
            }
        }
        validated_storage_ = weight.storage()->id(); validated_version_ = weight.mutation_version();
        validated_offset_ = weight.offset(); validated_bytes_ = bytes; validated_format_ = p.format;
        return true;
    }
    uint64_t validated_storage_{0}, validated_version_{0};
    size_t validated_offset_{0}, validated_bytes_{0};
    quant::BlockQuantFormat validated_format_{quant::BlockQuantFormat::kQ8_0};
};
}  // namespace

void EnsureCudaBlockQuantizedLinearKernelsRegistered() {
    static const bool registered = [] {
        auto& dispatcher = KernelDispatcher::instance();
        dispatcher.registerKernel(DeviceType::CUDA, DataType::FP32, "BlockQuantizedLinear",
            [] { return std::make_unique<CudaBlockQuantizedLinear<DataType::FP32>>(); });
        dispatcher.registerKernel(DeviceType::CUDA, DataType::FP16, "BlockQuantizedLinear",
            [] { return std::make_unique<CudaBlockQuantizedLinear<DataType::FP16>>(); });
        dispatcher.registerKernel(DeviceType::CUDA, DataType::BF16, "BlockQuantizedLinear",
            [] { return std::make_unique<CudaBlockQuantizedLinear<DataType::BF16>>(); });
        return true;
    }();
    (void)registered;
}
}  // namespace feather::kernel
