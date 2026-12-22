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

#ifndef FEATHER_TOOLS_INT8_MODEL_SESSION_H
#define FEATHER_TOOLS_INT8_MODEL_SESSION_H

#include <cstring>
#include <memory>
#include <string>

#include "core/execution_plan.h"
#include "demo/image_io.h"
#include "model/model_io.h"

namespace feather::tools {

inline const model::ValueDesc* FindValue(const model::ModelDesc& model, const std::string& name) {
    for (const auto& value : model.graph.values) {
        if (value.tensor.name == name) return &value;
    }
    return nullptr;
}

class Int8ModelSession {
   public:
    Status Open(model::ModelLoader& loader, const model::TensorDesc& input, DeviceType device) {
        StaticGraph graph;
        graph.SetKernelDevice(device);
        if (graph.SetModel(loader.model()) != 0) {
            return Status::Error(StatusCode::kBuildFailed, "failed to set model");
        }
        for (const auto& value : loader.model().graph.values) {
            if (!value.constant) continue;
            auto weight = loader.CreateWeightTensor(value.tensor.name);
            if (!weight || graph.SetTensor(value.tensor.name, weight) != 0) {
                return Status::Error(StatusCode::kBuildFailed, "failed to bind constant: " + value.tensor.name);
            }
        }
        size_t bytes = 0;
        if (!CheckedTensorBytes(input.dims, input.data_type, &bytes) || bytes == 0) {
            return Status::Error(StatusCode::kInvalidArgument, "invalid image input: " + input.name);
        }
        input_ = input;
        image_ = std::make_shared<Tensor>(bytes);
        image_->Resize(input.dims);
        image_->set_layout(input.layout);
        image_->set_data_type(input.data_type);
        std::memset(image_->mutable_data(bytes), 0, bytes);
        if (graph.SetTensor(input.name, image_) != 0) {
            return Status::Error(StatusCode::kBuildFailed, "failed to bind image input: " + input.name);
        }
        auto status = graph.BuildStatus();
        if (!status.ok()) return status;
        // Calibration and tracing need the original nodes and their intermediate values.
        std::shared_ptr<const CompiledGraph> compiled;
        status = CompiledGraph::Compile(graph, &compiled);
        if (!status.ok()) return status;
        SessionOptions options;
        options.reuse_memory = false;
        return compiled->CreateSession(&session_, options);
    }

    Status Run(const demo::ImageData& image, int size) {
        demo::LetterboxInfo letterbox;
        if (demo::PreprocessImageToTensor(image, size, input_.data_type, image_.get(), &letterbox) != 0) {
            return Status::Error(StatusCode::kInvalidArgument, "failed to preprocess image");
        }
        auto status = session_->BindInput(input_.name, image_);
        if (status.ok()) status = session_->Run();
        if (status.ok()) return status;
        return Status::Error(StatusCode::kExecutionFailed, status.message());
    }

    ExecutionSession& session() { return *session_; }

    std::shared_ptr<Tensor> ObservedTensor(const model::ValueDesc& value) const {
        const auto& runtime = session_->runtime();
        const auto& name = value.tensor.name;
        // Converted models can retain descriptors for values with no producer.
        if (!value.constant && name != input_.name && !runtime.GetProducerNode(name)) return nullptr;
        return runtime.GetTensor(name);
    }

   private:
    model::TensorDesc input_;
    std::shared_ptr<Tensor> image_;
    std::unique_ptr<ExecutionSession> session_;
};

}  // namespace feather::tools

#endif  // FEATHER_TOOLS_INT8_MODEL_SESSION_H
