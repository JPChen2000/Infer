// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#ifndef FEATHER_PASS_QWEN_CUDA_FUSION_PASS_H
#define FEATHER_PASS_QWEN_CUDA_FUSION_PASS_H
#include "pass/graph_pass.h"
namespace feather {
class QwenCudaFusionPass final : public GraphPass {
 public:
    const std::string& name() const override;
    bool SupportsDevice(DeviceType device) const override { return device == DeviceType::CUDA; }
    int32_t Run(StaticGraph* graph) override;
};
}
#endif
