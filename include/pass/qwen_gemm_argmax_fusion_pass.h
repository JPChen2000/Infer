// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef FEATHER_PASS_QWEN_GEMM_ARGMAX_FUSION_PASS_H
#define FEATHER_PASS_QWEN_GEMM_ARGMAX_FUSION_PASS_H

#include <string>
#include <unordered_set>

#include "pass/graph_pass.h"

namespace feather {

class QwenGemmArgmaxFusionPass : public GraphPass {
   public:
    explicit QwenGemmArgmaxFusionPass(std::unordered_set<std::string> terminal_argmax_outputs = {});
    const std::string& name() const override;
    int32_t Run(StaticGraph* graph) override;

   private:
    std::unordered_set<std::string> terminal_argmax_outputs_;
};

}  // namespace feather

#endif  // FEATHER_PASS_QWEN_GEMM_ARGMAX_FUSION_PASS_H
