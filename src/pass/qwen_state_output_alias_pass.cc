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

#include "pass/qwen_state_output_alias_pass.h"

#include <string>
#include <utility>

#include "core/static_graph.h"

namespace feather {

namespace {

const std::string kQwenStateOutputAliasPassName = "QwenStateOutputAliasPass";

}  // namespace

QwenStateOutputAliasPass::QwenStateOutputAliasPass(std::unordered_set<std::string> state_outputs_allowing_alias)
    : state_outputs_allowing_alias_(std::move(state_outputs_allowing_alias)) {}

const std::string& QwenStateOutputAliasPass::name() const { return kQwenStateOutputAliasPassName; }

int32_t QwenStateOutputAliasPass::Run(StaticGraph* graph) {
    if (graph == nullptr) {
        return -1;
    }
    if (state_outputs_allowing_alias_.empty() ||
        (graph->KernelDevice() != DeviceType::X86 && graph->KernelDevice() != DeviceType::CUDA)) {
        return 0;
    }

    for (const auto& node : graph->nodes()) {
        if (!node.removed && node.op_type == "Identity" && node.outputs.size() == 1 &&
            state_outputs_allowing_alias_.count(node.outputs[0])) {
            // An incompatible relay remains in the graph, for example if it requantizes its input.
            graph->RemoveNodeWithOutputAlias(node.name);
        }
    }
    return 0;
}

}  // namespace feather
