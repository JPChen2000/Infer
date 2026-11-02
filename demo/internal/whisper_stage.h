// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#ifndef FEATHER_DEMO_INTERNAL_WHISPER_STAGE_H
#define FEATHER_DEMO_INTERNAL_WHISPER_STAGE_H
#include <cstring>
#include <memory>
#include <string>

#include "core/execution_plan.h"
#include "model/model_io.h"

namespace feather {
namespace demo {
namespace whisper_detail {
inline Status Error(const std::string& message) {
    return Status::Error(StatusCode::kInvalidArgument, "Whisper: " + message);
}
inline const model::TensorDesc* Descriptor(const model::ModelDesc& model, const std::string& name) {
    for (const auto& value : model.graph.values)
        if (value.tensor.name == name) return &value.tensor;
    return nullptr;
}
inline std::shared_ptr<Tensor> ZeroTensor(const model::TensorDesc& desc) {
    size_t bytes = 0;
    if (!CheckedTensorBytes(desc.dims, desc.data_type, &bytes) || bytes > size_t(2) * 1024 * 1024 * 1024)
        return nullptr;
    auto tensor = std::make_shared<Tensor>(bytes);
    tensor->Resize(desc.dims);
    tensor->set_data_type(desc.data_type);
    tensor->set_layout(desc.layout);
    if (bytes) std::memset(tensor->mutable_data(bytes), 0, bytes);
    return tensor;
}

// Internal shared plumbing for the runner and numerical validation probe.
struct Stage {
    model::ModelLoader loader;
    std::shared_ptr<const CompiledGraph> compiled;
    std::unique_ptr<ExecutionSession> session;

    Status Open(const std::string& path, DeviceType device) {
        if (!loader.Load(path)) return Error("cannot load " + path);
        StaticGraph graph;
        graph.SetKernelDevice(device);
        if (device == DeviceType::CUDA) graph.SetFallbackPolicy(KernelFallbackPolicy::kRequireRequested);
        if (graph.SetModel(loader.model()) != 0) return Error("invalid graph: " + path);
        size_t total = 0;
        for (const auto& value : loader.model().graph.values) {
            size_t bytes = 0;
            if (!CheckedTensorBytes(value.tensor.dims, value.tensor.data_type, &bytes) ||
                bytes > size_t(2) * 1024 * 1024 * 1024 || total > size_t(8) * 1024 * 1024 * 1024 - bytes)
                return Error("oversized graph value: " + value.tensor.name);
            total += bytes;
            if (value.constant) {
                auto tensor = loader.CreateWeightTensor(value.tensor.name);
                if (!tensor || graph.SetTensor(value.tensor.name, tensor) != 0)
                    return Error("cannot attach weight: " + value.tensor.name);
            }
        }
        for (const auto& name : loader.model().graph.inputs) {
            const auto* desc = Descriptor(loader.model(), name);
            auto tensor = desc ? ZeroTensor(*desc) : nullptr;
            if (!tensor || graph.SetTensor(name, tensor) != 0) return Error("invalid input: " + name);
        }
        auto status = graph.BuildStatus();
        if (!status.ok()) return status.WithContext(path);
        // Shape inference may replace a serialized output descriptor. Check
        // public boundaries again before allocating the execution session.
        for (const auto* names : {&loader.model().graph.inputs, &loader.model().graph.outputs}) {
            for (const auto& name : *names) {
                const auto* desc = Descriptor(loader.model(), name);
                const auto tensor = graph.GetTensor(name);
                if (!desc || !tensor || tensor->dims().data() != desc->dims || tensor->data_type() != desc->data_type ||
                    !HasSameQuantization(tensor->quantization(), desc->quantization))
                    return Error("inferred boundary descriptor differs from model: " + name);
            }
        }
        status = CompiledGraph::Compile(graph, &compiled);
        if (!status.ok()) return status;
        return compiled->CreateSession(&session);
    }
    Status Bind(const std::string& name, const std::shared_ptr<Tensor>& tensor) {
        auto status = session->BindInput(name, tensor);
        if (!status.ok() && tensor) {
            const auto expected = session->runtime().GetTensor(name);
            if (expected)
                return status.WithContext(
                    "binding " + name + " layout " + std::to_string(static_cast<int>(tensor->layout())) + " -> " +
                    std::to_string(static_cast<int>(expected->layout())) + ", bytes " +
                    std::to_string(tensor->memory_size()) + " -> " + std::to_string(expected->memory_size()));
        }
        return status;
    }
    Status BindBytes(const std::string& name, const void* data, size_t bytes) {
        const auto* desc = Descriptor(loader.model(), name);
        size_t expected = 0;
        if (!desc || !CheckedTensorBytes(desc->dims, desc->data_type, &expected) || expected != bytes ||
            (bytes && !data))
            return Error("invalid input bytes: " + name);
        auto tensor = ZeroTensor(*desc);
        if (!tensor) return Error("cannot allocate input: " + name);
        if (bytes) std::memcpy(tensor->mutable_data(bytes), data, bytes);
        return Bind(name, tensor);
    }
    Status ResetCaches() {
        for (const auto& name : loader.model().graph.inputs) {
            if (name.rfind("cache_k.", 0) != 0 && name.rfind("cache_v.", 0) != 0) continue;
            auto tensor = ZeroTensor(*Descriptor(loader.model(), name));
            if (!tensor) return Error("cannot reset cache: " + name);
            auto status = Bind(name, tensor);
            if (!status.ok()) return status;
        }
        return Status::Ok();
    }
};
}  // namespace whisper_detail
}  // namespace demo
}  // namespace feather
#endif
