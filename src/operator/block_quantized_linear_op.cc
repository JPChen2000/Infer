// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include "src/operator/block_quantized_linear_op.h"

#include <utility>

#include "core/operator_registry.h"
#include "src/kernel/block_quantized_linear.h"

namespace feather::operators {
namespace {

std::shared_ptr<OpBase> BuildBlockQuantizedLinear(const model::NodeDesc& node,
                                                OperatorRegistry::TensorMap& tensors,
                                                const OperatorRegistry::BuildContext& context) {
    if (node.inputs.size() < 2 || node.inputs.size() > 3 || node.outputs.size() != 1) return nullptr;
    BlockQuantizedLinearParam param;
    param.input = tensors[node.inputs[0]];
    param.weight = tensors[node.inputs[1]];
    param.bias = node.inputs.size() == 3 ? tensors[node.inputs[2]] : nullptr;
    param.out = tensors[node.outputs[0]];
    auto format = node.attributes.find("format");
    auto k = node.attributes.find("K");
    auto n = node.attributes.find("N");
    if (format == node.attributes.end() || k == node.attributes.end() || n == node.attributes.end() ||
        !std::get_if<std::string>(&format->second) || !std::get_if<int64_t>(&k->second) ||
        !std::get_if<int64_t>(&n->second)) return nullptr;
    const auto& format_name = *std::get_if<std::string>(&format->second);
    if (format_name == "q8_0") param.format = quant::BlockQuantFormat::kQ8_0;
    else if (format_name == "q4_k") param.format = quant::BlockQuantFormat::kQ4_K;
    else return nullptr;
    param.k = *std::get_if<int64_t>(&k->second);
    param.n = *std::get_if<int64_t>(&n->second);
    auto op = std::make_shared<BlockQuantizedLinearOp>(node.name.empty() ? "BlockQuantizedLinear" : node.name, param);
    if (op->CheckShape() != 0 || op->InferOutputShapes() != 0) return nullptr;
    kernel::EnsureBlockQuantizedLinearKernelsRegistered();
    auto kernel = CreateKernelForTensor(context.device, "BlockQuantizedLinear",
                                       {param.input, param.weight, param.bias, param.out});
    if (!kernel) return nullptr;
    op->AttachKernel(std::move(kernel));
    return op;
}

bool g_registered = [] {
    OperatorRegistry::instance().Register("BlockQuantizedLinear", BuildBlockQuantizedLinear);
    return true;
}();

}  // namespace

BlockQuantizedLinearOp::BlockQuantizedLinearOp(std::string name, const BlockQuantizedLinearParam& param)
    : OpBase(std::move(name), "BlockQuantizedLinear"), param_(param) { SyncIO(); }

void BlockQuantizedLinearOp::SyncIO() {
    if (param_.bias) SetInputs({param_.input, param_.weight, param_.bias});
    else SetInputs({param_.input, param_.weight});
    SetOutputs({param_.out});
}

int32_t BlockQuantizedLinearOp::CheckShape() const {
    if (!param_.input || !param_.weight || !param_.out || param_.k <= 0 || param_.n <= 0 ||
        param_.input->dims().empty() || param_.input->dims()[param_.input->dims().size() - 1] != param_.k ||
        param_.weight->data_type() != DataType::UINT8 || param_.weight->dims().size() != 2 ||
        param_.weight->dims()[0] != param_.n) return -1;
    const auto dtype = param_.input->data_type();
    if (dtype != DataType::FP32 && dtype != DataType::FP16 && dtype != DataType::BF16) return -1;
    size_t count = 0, bytes = 0;
    if (!CheckedElementCount(param_.input->dims().data(), &count) || count == 0) return -1;
    auto output_shape = param_.input->dims().data();
    output_shape.back() = param_.n;
    if (!CheckedTensorBytes(output_shape, dtype, &bytes)) return -1;
    if (param_.bias && (param_.bias->data_type() != dtype || param_.bias->dims().size() != 1 ||
                       param_.bias->dims()[0] != param_.n)) return -1;
    const size_t row_bytes = quant::BlockQuantizedRowBytes(param_.format, static_cast<size_t>(param_.k));
    if (!CheckedTensorBytes(param_.weight->dims().data(), DataType::UINT8, &bytes)) return -1;
    return row_bytes != 0 && param_.weight->dims()[1] == static_cast<int64_t>(row_bytes) ? 0 : -1;
}

int32_t BlockQuantizedLinearOp::InferOutputShapes() {
    if (CheckShape() != 0) return -1;
    auto shape = param_.input->dims().data();
    shape.back() = param_.n;
    const auto dtype = param_.input->data_type();
    size_t bytes = 0;
    if (!CheckedTensorBytes(shape, dtype, &bytes)) return -1;
    if (!param_.out->IsInitialized() || param_.out->memory_size() < bytes) {
        // Keep the graph's output handle and honor deferred allocation during
        // static graph construction.
        Tensor storage(bytes);
        param_.out->ShareDataWith(storage);
    }
    param_.out->Resize(shape);
    param_.out->set_data_type(dtype);
    param_.out->set_layout(param_.input->layout());
    SyncIO(); return 0;
}

void BlockQuantizedLinearOp::AttachKernel(std::unique_ptr<KernelBase> kernel) {
    kernel_ = std::move(kernel);
    if (kernel_) kernel_->SetParamOwner(std::make_shared<BlockQuantizedLinearParam>(param_));
}

int32_t BlockQuantizedLinearOp::Run() {
    if (InferOutputShapes() != 0 || !kernel_) return -1;
    kernel_->SetParamOwner(std::make_shared<BlockQuantizedLinearParam>(param_));
    return kernel_->compute();
}

void EnsureBlockQuantizedLinearOperatorRegistered() { (void)g_registered; }
}  // namespace feather::operators
