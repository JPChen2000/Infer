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

#include "pass/matmul_add_fusion_pass.h"

#include <algorithm>
#include <string>
#include <vector>

#include "core/static_graph.h"

namespace feather {

namespace {

bool IsValidGemmBias(const Tensor& bias, const DDim& projection) {
    const auto& dims = bias.dims().data();
    if (!bias.IsInitialized() || dims.empty() || dims.back() != projection[projection.size() - 1]) {
        return false;
    }
    return (projection.size() == 2 && bias.dims() == projection) ||
           std::all_of(dims.begin(), dims.end() - 1, [](int64_t dim) { return dim == 1; });
}

const StaticNode* MatchProjection(const StaticGraph& graph, const StaticNode& add, size_t input_index) {
    const auto& projection_name = add.inputs[input_index];
    const auto* matmul = graph.GetNode(graph.GetProducer(projection_name));
    if (!matmul || matmul->op_type != "MatMul" || matmul->inputs.size() != 2 || matmul->outputs.size() != 1 ||
        graph.IsGraphOutputValue(projection_name)) {
        return nullptr;
    }
    const auto users = graph.GetUsers(projection_name);
    if (users.size() != 1 || users.front() != add.name) return nullptr;

    const auto a = graph.GetTensor(matmul->inputs[0]);
    const auto b = graph.GetTensor(matmul->inputs[1]);
    const auto bias = graph.GetTensor(add.inputs[1 - input_index]);
    const auto projection = graph.GetTensor(projection_name);
    const auto output = graph.GetTensor(add.outputs.front());
    if (!a || !b || !bias || !projection || !output || a->dims().size() < 2 || b->dims().size() != 2) {
        return nullptr;
    }
    // INT8 Add consumes an activation. INT8 Gemm expects accumulator-domain bias.
    const auto dtype = a->data_type();
    if (dtype == DataType::INT8 || b->data_type() != dtype || bias->data_type() != dtype ||
        projection->data_type() != dtype || output->data_type() != dtype) {
        return nullptr;
    }
    // Add can increase the projection rank through broadcasting.
    const auto k = a->dims()[a->dims().size() - 1];
    if (k <= 0 || k != b->dims()[0] || projection->dims() != output->dims() ||
        !IsValidGemmBias(*bias, projection->dims())) {
        return nullptr;
    }
    return matmul;
}

}  // namespace

const std::string& MatMulAddFusionPass::name() const {
    static const std::string name = "MatMulAddFusionPass";
    return name;
}

int32_t MatMulAddFusionPass::Run(StaticGraph* graph) {
    if (!graph) return -1;

    std::vector<std::string> add_names;
    for (const auto& node : graph->nodes()) {
        if (!node.removed && node.op_type == "Add") add_names.push_back(node.name);
    }
    for (const auto& name : add_names) {
        const auto* add = graph->GetNode(name);
        if (!add || add->inputs.size() != 2 || add->outputs.size() != 1 || add->inputs[0] == add->inputs[1]) {
            continue;
        }
        for (size_t index = 0; index < 2; ++index) {
            const auto* matmul = MatchProjection(*graph, *add, index);
            if (!matmul) continue;
            const std::string projection = matmul->name;
            const std::vector<std::string> inputs = {matmul->inputs[0], matmul->inputs[1], add->inputs[1 - index]};
            if (!graph->ReplaceNodeOp(name, "Gemm", inputs) || !graph->RemoveNode(projection)) return -1;
            break;
        }
    }
    return 0;
}

}  // namespace feather
