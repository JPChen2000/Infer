// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#ifndef FEATHER_OPERATOR_QWEN_FUSED_OPS_H
#define FEATHER_OPERATOR_QWEN_FUSED_OPS_H
#include "core/tensor.h"

namespace feather::operators {
struct QwenL2NormParam {
    std::shared_ptr<Tensor> input, epsilon, out;
    template <typename Visitor> void VisitTensors(Visitor&& visit) { visit(input); visit(epsilon); visit(out); }
};
struct QwenRotaryParam {
    std::shared_ptr<Tensor> input, cos, sin, out;
    int64_t rotary_dim{0};
    template <typename Visitor> void VisitTensors(Visitor&& visit) { visit(input); visit(cos); visit(sin); visit(out); }
};
struct QwenRotaryPositionParam {
    std::shared_ptr<Tensor> input, position, offsets, inverse_freq, out;
    int64_t rotary_dim{0};
    template <typename Visitor> void VisitTensors(Visitor&& visit) {
        visit(input); visit(position); visit(offsets); visit(inverse_freq); visit(out);
    }
};
struct QwenUnaryMulParam {
    std::shared_ptr<Tensor> input, factor, out;
    // 0 = SiLU, 1 = Sigmoid, 2 = Softplus. Activation is rounded before multiplication.
    int64_t activation{0};
    template <typename Visitor> void VisitTensors(Visitor&& visit) { visit(input); visit(factor); visit(out); }
};
struct QwenGatedRmsNormParam {
    // FP32 core values are rounded to BF16 before the RMS reduction.
    std::shared_ptr<Tensor> input, weight, epsilon, gate, out;
    template <typename Visitor> void VisitTensors(Visitor&& visit) {
        visit(input); visit(weight); visit(epsilon); visit(gate); visit(out);
    }
};
struct QwenDecayParam {
    std::shared_ptr<Tensor> input, dt_bias, a_log, out;
    template <typename Visitor> void VisitTensors(Visitor&& visit) {
        visit(input); visit(dt_bias); visit(a_log); visit(out);
    }
};
struct QwenCausalConvParam {
    std::shared_ptr<Tensor> state, input, weight, out, next_state;
    bool inplace_state{false};
    template <typename Visitor> void VisitTensors(Visitor&& visit) {
        visit(state); visit(input); visit(weight); visit(out); visit(next_state);
    }
};

bool ValidateQwenFused(const QwenL2NormParam& p);
bool ValidateQwenFused(const QwenRotaryParam& p);
bool ValidateQwenFused(const QwenRotaryPositionParam& p);
bool ValidateQwenFused(const QwenUnaryMulParam& p);
bool ValidateQwenFused(const QwenGatedRmsNormParam& p);
bool ValidateQwenFused(const QwenDecayParam& p);
bool ValidateQwenFused(const QwenCausalConvParam& p);
void EnsureQwenFusedOperatorsRegistered();
}  // namespace feather::operators
#endif
