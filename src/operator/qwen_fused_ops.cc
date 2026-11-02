// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include "src/operator/qwen_fused_ops.h"

#include <cmath>

#include "core/operator_registry.h"
#include "core/operator_semantics.h"
#include "src/operator/qwen_gated_delta_sequence_param.h"

namespace feather::operators {
namespace {
bool Floating(const std::shared_ptr<Tensor>& t) {
    size_t bytes = 0;
    return t && (t->data_type() == DataType::BF16 || t->data_type() == DataType::FP32) &&
           !t->dims().empty() && CheckedTensorBytes(t->dims().data(), t->data_type(), &bytes) && bytes > 0;
}
template <typename Param>
class QwenFusedOp final : public OpBase {
 public:
    QwenFusedOp(const model::NodeDesc& node, Param p) : OpBase(node.name, node.op_type), param_(std::move(p)) {
        std::vector<std::shared_ptr<Tensor>> inputs;
        param_.VisitTensors([&](const auto& t) { inputs.push_back(t); });
        inputs.pop_back();  // Every parameter visitor places the output last; retain repeated input slots.
        SetInputs(std::move(inputs)); SetOutputs({param_.out});
    }
    int32_t CheckShape() const override { return ValidateQwenFused(param_) ? 0 : -1; }
    int32_t InferOutputShapes() override {
        if (CheckShape() != 0) return -1;
        size_t bytes = 0;
        if (!CheckedTensorBytes(param_.out->dims().data(), param_.out->data_type(), &bytes)) return -1;
        if (!param_.out->IsInitialized() || param_.out->memory_size() < bytes) {
            Tensor storage(bytes); param_.out->SwapStorage(storage);
        }
        return 0;
    }
    void AttachKernel(std::unique_ptr<KernelBase> k) override {
        kernel_ = std::move(k);
        if (kernel_) kernel_->SetParamOwner(std::make_shared<Param>(param_));
    }
    std::unique_ptr<KernelBase> DetachKernel() override { return std::move(kernel_); }
    bool HasKernel() const override { return kernel_ != nullptr; }
    const KernelBase* kernel() const override { return kernel_.get(); }
    int32_t Run() override { return InferOutputShapes() == 0 && kernel_ ? kernel_->compute() : -1; }
 private:
    Param param_;
    std::unique_ptr<KernelBase> kernel_;
};

template <typename Param>
std::shared_ptr<OpBase> Build(const model::NodeDesc& node, Param param,
                             const OperatorRegistry::BuildContext& context) {
    if (context.device != DeviceType::CUDA) return nullptr;
    auto op = std::make_shared<QwenFusedOp<Param>>(node, std::move(param));
    if (op->CheckShape() != 0 || op->InferOutputShapes() != 0) return nullptr;
    auto tensors = op->inputs(); tensors.push_back(op->outputs()[0]);
    auto k = CreateKernelForTensor(context.device, node.op_type, tensors, op->inputs()[0]->data_type());
    if (!k) return nullptr;
    op->AttachKernel(std::move(k)); return op;
}
bool Integer(const model::NodeDesc& node, const std::string& key, int64_t* value) {
    auto it = node.attributes.find(key);
    if (it == node.attributes.end()) return false;
    auto result = std::get_if<int64_t>(&it->second);
    if (!result) return false;
    *value = *result; return true;
}

class QwenCausalConvOp final : public OpBase {
 public:
    QwenCausalConvOp(const model::NodeDesc& node, QwenCausalConvParam p)
        : OpBase(node.name,node.op_type), param_(std::move(p)) {
        SetInputs({param_.state,param_.input,param_.weight});
        SetOutputs({param_.out,param_.next_state});
    }
    int32_t CheckShape() const override { return ValidateQwenFused(param_) ? 0 : -1; }
    int32_t InferOutputShapes() override {
        if (CheckShape() != 0) return -1;
        for (const auto& t : outputs()) {
            size_t bytes = 0;
            if (!CheckedTensorBytes(t->dims().data(),t->data_type(),&bytes)) return -1;
            if (!qwen_sequence_detail::HasCapacity(*t,bytes)) {
                Tensor storage(bytes); t->ResetStorage(storage.storage(),bytes);
            }
        }
        return 0;
    }
    void AttachKernel(std::unique_ptr<KernelBase> k) override {
        kernel_ = std::move(k);
        if (kernel_) kernel_->SetParamOwner(std::make_shared<QwenCausalConvParam>(param_));
    }
    std::unique_ptr<KernelBase> DetachKernel() override { return std::move(kernel_); }
    bool HasKernel() const override { return kernel_ != nullptr; }
    const KernelBase* kernel() const override { return kernel_.get(); }
    int32_t Run() override { return InferOutputShapes() == 0 && kernel_ ? kernel_->compute() : -1; }
 private:
    QwenCausalConvParam param_;
    std::unique_ptr<KernelBase> kernel_;
};
std::shared_ptr<OpBase> BuildCausalConv(const model::NodeDesc& n, OperatorRegistry::TensorMap& t,
                                      const OperatorRegistry::BuildContext& c) {
    if (c.device != DeviceType::CUDA || n.inputs.size() != 3 || n.outputs.size() != 2) return nullptr;
    QwenCausalConvParam p{t[n.inputs[0]],t[n.inputs[1]],t[n.inputs[2]],t[n.outputs[0]],t[n.outputs[1]]};
    p.inplace_state = n.op_type == "QwenCausalConvSiluInplace";
    auto op = std::make_shared<QwenCausalConvOp>(n,p);
    if (op->InferOutputShapes() != 0) return nullptr;
    auto k = CreateKernelForTensor(c.device,"QwenCausalConvSilu",{p.input,p.out},DataType::BF16);
    if (!k) return nullptr;
    op->AttachKernel(std::move(k)); return op;
}
}  // namespace

bool ValidateQwenFused(const QwenL2NormParam& p) {
    size_t epsilon_bytes = 0;
    return Floating(p.input) && Floating(p.out) && p.input != p.out && p.input->dims() == p.out->dims() &&
           p.out->data_type() == DataType::FP32 && p.input->dims()[p.input->dims().size()-1] <= 4096 &&
           p.epsilon && p.epsilon != p.out && p.epsilon->data_type() == DataType::FP32 &&
           CheckedTensorBytes(p.epsilon->dims().data(),DataType::FP32,&epsilon_bytes) && epsilon_bytes == sizeof(float);
}
bool ValidateQwenFused(const QwenRotaryParam& p) {
    if (!Floating(p.input) || !Floating(p.out) || !Floating(p.cos) || !Floating(p.sin) ||
        p.out == p.input || p.out == p.cos || p.out == p.sin ||
        p.input->data_type() != DataType::BF16 || p.out->data_type() != DataType::BF16 ||
        p.cos->data_type() != DataType::BF16 || p.sin->data_type() != DataType::BF16 ||
        p.input->dims() != p.out->dims() || p.input->dims().size() != 4 || p.input->dims()[0] != 1 ||
        p.rotary_dim <= 0 || p.rotary_dim % 2 || p.rotary_dim > p.input->dims()[3]) return false;
    const std::vector<int64_t> trig{1, 1, p.input->dims()[2], p.rotary_dim};
    return p.cos->dims().data() == trig && p.sin->dims().data() == trig;
}
bool ValidateQwenFused(const QwenRotaryPositionParam& p) {
    for (const auto& t : {p.input,p.offsets,p.inverse_freq,p.out})
        if (!Floating(t) || t->quantization().enabled) return false;
    if (!p.position || p.position->data_type() != DataType::INT64 || p.position->quantization().enabled ||
        p.position->dims().data() != std::vector<int64_t>{1} ||
        p.input->data_type() != DataType::BF16 || p.out->data_type() != DataType::BF16 ||
        p.offsets->data_type() != DataType::FP32 || p.inverse_freq->data_type() != DataType::FP32 ||
        p.input->dims().size() != 4 || p.input->dims()[0] != 1 || p.input->dims() != p.out->dims() ||
        p.rotary_dim <= 0 || p.rotary_dim % 2 || p.rotary_dim > p.input->dims()[3] ||
        p.offsets->dims().data() != std::vector<int64_t>{p.input->dims()[2]} ||
        p.inverse_freq->dims().data() != std::vector<int64_t>{p.rotary_dim/2} || p.out->is_immutable()) return false;
    for (const auto& input : {p.input,p.position,p.offsets,p.inverse_freq})
        if (qwen_sequence_detail::Overlaps(*input,*p.out)) return false;
    return true;
}
bool ValidateQwenFused(const QwenUnaryMulParam& p) {
    if (!Floating(p.input) || !Floating(p.factor) || !Floating(p.out) || p.out == p.input || p.out == p.factor ||
        p.input->dims().size() > 8 || p.input->dims() != p.out->dims() ||
        p.input->data_type() != p.out->data_type() || p.input->data_type() != p.factor->data_type() ||
        p.activation < 0 || p.activation > 2 || p.factor->dims().size() > p.input->dims().size()) return false;
    const size_t gap = p.input->dims().size() - p.factor->dims().size();
    for (size_t i = 0; i < p.factor->dims().size(); ++i)
        if (p.factor->dims()[i] != 1 && p.factor->dims()[i] != p.input->dims()[gap+i]) return false;
    return true;
}
bool ValidateQwenFused(const QwenGatedRmsNormParam& p) {
    for (const auto& t : {p.input,p.weight,p.epsilon,p.gate,p.out})
        if (!Floating(t) || t->quantization().enabled) return false;
    if (p.input->dims().size() != 4 || p.input->dims()[0] != 1 ||
        p.gate->dims() != p.input->dims() || p.gate->data_type() != DataType::BF16 ||
        p.out->data_type() != DataType::BF16 || p.weight->data_type() != DataType::FP32 ||
        p.epsilon->data_type() != DataType::FP32 || p.epsilon->dims().data() != std::vector<int64_t>{1} ||
        p.out->is_immutable()) return false;
    const int64_t hidden = p.input->dims()[3];
    if (hidden > 4096 || p.weight->dims().data() != std::vector<int64_t>{hidden}) return false;
    if (!p.epsilon->IsInitialized() || p.epsilon->memory_size() < sizeof(float)) return false;
    const float epsilon = p.epsilon->data<float>()[0];
    if (!std::isfinite(epsilon) || epsilon < 0.f) return false;
    const std::vector<int64_t> flat{1,p.input->dims()[1],p.input->dims()[2]*hidden};
    if (p.out->dims() != p.input->dims() && p.out->dims().data() != flat) return false;
    for (const auto& input : {p.input,p.weight,p.epsilon,p.gate})
        if (qwen_sequence_detail::Overlaps(*input,*p.out)) return false;
    return true;
}

bool ValidateQwenFused(const QwenDecayParam& p) {
    for (const auto& t : {p.input,p.dt_bias,p.a_log,p.out})
        if (!Floating(t) || t->quantization().enabled) return false;
    if (p.input->data_type() != DataType::BF16 || p.dt_bias->data_type() != DataType::BF16 ||
        p.a_log->data_type() != DataType::FP32 || p.out->data_type() != DataType::FP32 ||
        p.input->dims().size() != 3 || p.input->dims()[0] != 1 || p.input->dims() != p.out->dims() ||
        p.dt_bias->dims().data() != std::vector<int64_t>{p.input->dims()[2]} ||
        p.a_log->dims() != p.dt_bias->dims() || p.out->is_immutable()) return false;
    for (const auto& input : {p.input,p.dt_bias,p.a_log})
        if (qwen_sequence_detail::Overlaps(*input,*p.out)) return false;
    return true;
}

bool ValidateQwenFused(const QwenCausalConvParam& p) {
    for (const auto& t : {p.state,p.input,p.weight,p.out,p.next_state})
        if (!Floating(t) || t->data_type() != DataType::BF16 || t->quantization().enabled ||
            NormalizeDataLayout(t->layout()) == DataLayout::NHWC) return false;
    if (p.state->dims().size() != 3 || p.input->dims().size() != 3 ||
        p.input->dims()[0] != 1 || p.out->dims() != p.input->dims()) return false;
    const int64_t channels = p.input->dims()[2];
    if (p.state->dims().data() != std::vector<int64_t>{1,channels,3} ||
        p.next_state->dims() != p.state->dims() ||
        p.weight->dims().data() != std::vector<int64_t>{channels,1,1,4} ||
        p.out->is_immutable() || p.next_state->is_immutable() || (p.inplace_state && p.state->is_immutable())) return false;
    for (const auto& input : {p.state,p.input,p.weight})
        for (const auto& output : {p.out,p.next_state})
            if (qwen_sequence_detail::Overlaps(*input,*output)) return false;
    if (qwen_sequence_detail::Overlaps(*p.out,*p.next_state)) return false;
    if (p.inplace_state && (qwen_sequence_detail::Overlaps(*p.state,*p.input) ||
                            qwen_sequence_detail::Overlaps(*p.state,*p.weight))) return false;
    return true;
}

void EnsureQwenFusedOperatorsRegistered() {
    static const bool registered = [] {
        auto& registry = OperatorRegistry::instance();
        registry.Register("QwenCausalConvSilu",BuildCausalConv);
        OperatorSemantics inplace;
        inplace.input_count = 3; inplace.mutable_inputs = {0};
        inplace.external_inputs = {0}; inplace.exclusive_inputs = {0};
        inplace.serial_execution = true; inplace.aliases = {{1,0,true}};
        RegisterOperatorSemantics("QwenCausalConvSiluInplace",std::move(inplace));
        registry.Register("QwenCausalConvSiluInplace",BuildCausalConv);
        registry.Register("QwenL2Norm", [](const auto& n, auto& t, const auto& c) -> std::shared_ptr<OpBase> {
            if (n.inputs.size() != 2 || n.outputs.size() != 1) return nullptr;
            return Build(n, QwenL2NormParam{t[n.inputs[0]], t[n.inputs[1]], t[n.outputs[0]]}, c);
        });
        registry.Register("QwenRotary", [](const auto& n, auto& t, const auto& c) -> std::shared_ptr<OpBase> {
            if (n.inputs.size() != 3 || n.outputs.size() != 1) return nullptr;
            QwenRotaryParam p{t[n.inputs[0]], t[n.inputs[1]], t[n.inputs[2]], t[n.outputs[0]]};
            if (!Integer(n, "rotary_dim", &p.rotary_dim)) return nullptr;
            return Build(n, p, c);
        });
        registry.Register("QwenRotaryPosition", [](const auto& n, auto& t, const auto& c) -> std::shared_ptr<OpBase> {
            if (n.inputs.size() != 4 || n.outputs.size() != 1) return nullptr;
            QwenRotaryPositionParam p{t[n.inputs[0]],t[n.inputs[1]],t[n.inputs[2]],t[n.inputs[3]],t[n.outputs[0]]};
            if (!Integer(n,"rotary_dim",&p.rotary_dim)) return nullptr;
            return Build(n,p,c);
        });
        registry.Register("QwenUnaryMul", [](const auto& n, auto& t, const auto& c) -> std::shared_ptr<OpBase> {
            if (n.inputs.size() != 2 || n.outputs.size() != 1) return nullptr;
            QwenUnaryMulParam p{t[n.inputs[0]], t[n.inputs[1]], t[n.outputs[0]]};
            if (!Integer(n, "activation", &p.activation)) return nullptr;
            return Build(n, p, c);
        });
        registry.Register("QwenGatedRmsNorm", [](const auto& n, auto& t, const auto& c) -> std::shared_ptr<OpBase> {
            if (n.inputs.size() != 4 || n.outputs.size() != 1) return nullptr;
            return Build(n,QwenGatedRmsNormParam{t[n.inputs[0]],t[n.inputs[1]],t[n.inputs[2]],t[n.inputs[3]],
                                               t[n.outputs[0]]},c);
        });
        registry.Register("QwenDecay", [](const auto& n, auto& t, const auto& c) -> std::shared_ptr<OpBase> {
            if (n.inputs.size() != 3 || n.outputs.size() != 1) return nullptr;
            return Build(n,QwenDecayParam{t[n.inputs[0]],t[n.inputs[1]],t[n.inputs[2]],t[n.outputs[0]]},c);
        });
        return true;
    }();
    (void)registered;
}
}  // namespace feather::operators
