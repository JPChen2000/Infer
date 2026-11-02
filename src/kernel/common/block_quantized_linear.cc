// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include "src/kernel/block_quantized_linear.h"

#include <memory>
#include <vector>

#include "src/operator/block_quantized_linear_op.h"
#include "util/bf16.h"
#include "util/fp16.h"
#include "util/cpu_features.h"
#if defined(FEATHER_WITH_X86)
#include "src/kernel/x86/block_quantized_linear.h"
#endif

namespace feather::kernel {
namespace {

template <DataType Dtype>
float Read(const void* data, size_t index) {
    if constexpr (Dtype == DataType::FP32) return static_cast<const float*>(data)[index];
    if constexpr (Dtype == DataType::FP16) return HalfToFloat(static_cast<const uint16_t*>(data)[index]);
    if constexpr (Dtype == DataType::BF16) return BFloat16ToFloat(static_cast<const BFloat16*>(data)[index].bits);
}

template <DataType Dtype>
void Write(void* data, size_t index, float value) {
    if constexpr (Dtype == DataType::FP32) static_cast<float*>(data)[index] = value;
    if constexpr (Dtype == DataType::FP16) static_cast<uint16_t*>(data)[index] = FloatToHalf(value);
    if constexpr (Dtype == DataType::BF16) static_cast<BFloat16*>(data)[index].bits = FloatToBFloat16(value);
}

template <DataType Dtype>
class CommonBlockQuantizedLinear final : public KernelBase {
 public:
    Status Supports() const override {
        const auto* p = ParamAs<operators::BlockQuantizedLinearParam>();
        if (!p || !p->input || p->input->data_type() != Dtype ||
            operators::BlockQuantizedLinearOp("validate", *p).CheckShape() != 0) {
            return Status::Error(StatusCode::kUnsupported, "invalid block quantized linear descriptors");
        }
        return Status::Ok();
    }

    int32_t compute() override {
        if (!Supports().ok()) return -1;
        auto* p = ParamAs<operators::BlockQuantizedLinearParam>();
        size_t input_bytes = 0, weight_bytes = 0, bias_bytes = 0;
        if (!CheckedTensorBytes(p->input->dims().data(), Dtype, &input_bytes) ||
            !CheckedTensorBytes(p->weight->dims().data(), DataType::UINT8, &weight_bytes) ||
            !p->input->IsInitialized() || p->input->memory_size() < input_bytes ||
            !p->weight->IsInitialized() || p->weight->memory_size() < weight_bytes) return -1;
        if (p->bias && (!CheckedTensorBytes(p->bias->dims().data(), Dtype, &bias_bytes) ||
                        !p->bias->IsInitialized() || p->bias->memory_size() < bias_bytes)) return -1;

        const size_t k = static_cast<size_t>(p->k), n = static_cast<size_t>(p->n);
        const size_t row_bytes = quant::BlockQuantizedRowBytes(p->format, k);
        const size_t rows = static_cast<size_t>(p->input->numel()) / k;
        auto output_shape = p->input->dims().data();
        output_shape.back() = p->n;
        size_t output_bytes = 0;
        if (!CheckedTensorBytes(output_shape, Dtype, &output_bytes)) return -1;
        if (!p->out->IsInitialized() || p->out->memory_size() < output_bytes) {
            p->out->ResetBuffer(std::make_shared<Buffer>(output_bytes), output_bytes);
        }
        p->out->Resize(output_shape);
        p->out->set_data_type(Dtype);
        p->out->set_layout(p->input->layout());
        const void* input = p->input->raw_data();
        const void* bias = p->bias ? p->bias->raw_data() : nullptr;
        void* output = p->out->mutable_data(output_bytes);
        const auto* packed = static_cast<const uint8_t*>(p->weight->raw_data());
        // Only one row of weights is expanded, keeping persistent weights
        // compressed. Reuse it across prefill rows before decoding the next.
        std::vector<float> decoded(k);
        for (size_t channel = 0; channel < n; ++channel) {
            const auto* row_weight = packed + channel * row_bytes;
            const bool ok = p->format == quant::BlockQuantFormat::kQ8_0
                ? quant::DecodeQ8_0(row_weight, row_bytes, k, decoded.data())
                : quant::DecodeQ4_K(row_weight, row_bytes, k, decoded.data());
            if (!ok) return -1;
            for (size_t row = 0; row < rows; ++row) {
                float sum = 0.0f;
                for (size_t index = 0; index < k; ++index) {
                    sum += Read<Dtype>(input, row * k + index) * decoded[index];
                }
                if (bias) sum += Read<Dtype>(bias, channel);
                Write<Dtype>(output, row * n + channel, sum);
            }
        }
        return 0;
    }
};

template <DataType Dtype>
std::unique_ptr<KernelBase> Make() {
    return std::make_unique<CommonBlockQuantizedLinear<Dtype>>();
}

bool g_registered = [] {
    auto& dispatcher = KernelDispatcher::instance();
    dispatcher.registerKernel(DeviceType::COMMON, DataType::FP32, "BlockQuantizedLinear", Make<DataType::FP32>);
    dispatcher.registerKernel(DeviceType::COMMON, DataType::FP16, "BlockQuantizedLinear", Make<DataType::FP16>);
    dispatcher.registerKernel(DeviceType::COMMON, DataType::BF16, "BlockQuantizedLinear", Make<DataType::BF16>);
#if defined(FEATHER_WITH_X86)
    // Registration stays ISA-neutral; do not execute AVX2 code at startup.
    for (auto dtype : {DataType::FP32,DataType::FP16,DataType::BF16}) {
        for (auto format : {quant::BlockQuantFormat::kQ8_0,quant::BlockQuantFormat::kQ4_K}) {
            dispatcher.RegisterCandidate(DeviceType::X86,dtype,DataLayout::ND,"BlockQuantizedLinear",
                format == quant::BlockQuantFormat::kQ8_0 ? "q8_0_avx2" : "q4_k_avx2",
                [dtype,format] { return x86::CreateBlockQuantizedLinear(dtype,format); },
                [format](const KernelRequest& request) {
                    if (!HostSupportsX86Kernels()) return Status::Error(StatusCode::kUnsupported,"AVX2/FMA/F16C required");
                    if (request.workspace_limit != size_t(-1)) {
                        if (request.tensors.empty() || !request.tensors[0] || request.tensors[0]->dims().empty())
                            return Status::Error(StatusCode::kUnsupported,"activation shape required for workspace check");
                        const auto& shape=request.tensors[0]->dims();
                        const int64_t k=shape[shape.size()-1];
                        if (k<=0 || x86::BlockQuantizedLinearWorkspaceBytes(format,static_cast<size_t>(k))>request.workspace_limit)
                            return Status::Error(StatusCode::kUnsupported,"activation workspace exceeds limit");
                    }
                    return Status::Ok();
                });
        }
    }
#endif
    return true;
}();

}  // namespace

std::unique_ptr<KernelBase> CreateBlockQuantizedLinearCommonKernel(DataType activation_type) {
    KernelBase::Factory factory;
    switch (activation_type) {
        case DataType::FP32: factory = Make<DataType::FP32>; break;
        case DataType::FP16: factory = Make<DataType::FP16>; break;
        case DataType::BF16: factory = Make<DataType::BF16>; break;
        default: return nullptr;
    }
    auto kernel = factory();
    kernel->SetMetadata(DeviceType::COMMON, activation_type, DataLayout::ND, "BlockQuantizedLinear");
    kernel->SetFactory(std::move(factory));
    return kernel;
}

void EnsureBlockQuantizedLinearKernelsRegistered() { (void)g_registered; }

}  // namespace feather::kernel
