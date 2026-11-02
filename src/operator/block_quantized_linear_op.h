// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#ifndef FEATHER_OPERATOR_BLOCK_QUANTIZED_LINEAR_OP_H
#define FEATHER_OPERATOR_BLOCK_QUANTIZED_LINEAR_OP_H
#include "core/operator.h"
#include "src/operator/params.h"
namespace feather::operators {
class BlockQuantizedLinearOp final : public OpBase {
 public:
    BlockQuantizedLinearOp(std::string name, const BlockQuantizedLinearParam& param);
    int32_t CheckShape() const override;
    int32_t InferOutputShapes() override;
    void AttachKernel(std::unique_ptr<KernelBase> kernel) override;
    std::unique_ptr<KernelBase> DetachKernel() override { return std::move(kernel_); }
    bool HasKernel() const override { return kernel_ != nullptr; }
    const KernelBase* kernel() const override { return kernel_.get(); }
    int32_t Run() override;
 private:
    void SyncIO();
    BlockQuantizedLinearParam param_;
    std::unique_ptr<KernelBase> kernel_;
};
void EnsureBlockQuantizedLinearOperatorRegistered();
}
#endif
