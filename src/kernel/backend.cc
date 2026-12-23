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

#include "core/backend.h"
#include <unordered_map>
#ifdef FEATHER_WITH_CUDA
#include "src/kernel/cuda/runtime.h"
#endif

namespace feather {
#ifdef FEATHER_WITH_CUDA
namespace {
struct CudaGraphExecOwner {
    cudaGraphExec_t executable{nullptr};
    ~CudaGraphExecOwner() { if (executable) (void)cudaGraphExecDestroy(executable); }
};

class CudaCapture final : public ExecutionCapture {
 public:
    CudaCapture(std::shared_ptr<kernel::cuda_detail::CudaExecutionContext> context, cudaGraphExec_t executable,
                std::shared_ptr<void> allocations)
        : context_(std::move(context)), executable_(executable), allocations_(std::move(allocations)) {}
    ~CudaCapture() override {
        kernel::cuda_detail::ExecutionContextScope scope(context_);
        (void)kernel::cuda_detail::SynchronizeInferenceStream();
        (void)cudaGraphExecDestroy(executable_);
    }
    void RetainAllocations(std::shared_ptr<void> allocations) noexcept { allocations_ = std::move(allocations); }
    Status Launch() override {
        kernel::cuda_detail::ExecutionContextScope scope(context_);
        const auto stream = kernel::cuda_detail::InferenceStream();
        return stream && cudaGraphLaunch(executable_, stream) == cudaSuccess ? Status::Ok()
            : Status::Error(StatusCode::kExecutionFailed, "CUDA graph launch failed");
    }
 private:
    std::shared_ptr<kernel::cuda_detail::CudaExecutionContext> context_;
    cudaGraphExec_t executable_{nullptr};
    std::shared_ptr<void> allocations_;
};
class CudaBackendContext final : public BackendContext {
    using CudaScope = kernel::cuda_detail::ExecutionContextScope;
    struct ActiveScope final : Scope {
        explicit ActiveScope(const std::shared_ptr<kernel::cuda_detail::CudaExecutionContext>& context) : scope(context) {}
        CudaScope scope;
    };
    struct ExecutionScope final : Scope {
        explicit ExecutionScope(const std::shared_ptr<kernel::cuda_detail::CudaExecutionContext>& context) : scope(context) {}
        CudaScope scope;
        kernel::cuda_detail::DeferredHostSyncScope deferred;
    };
 public:
    CudaBackendContext() : context_(kernel::cuda_detail::CreateExecutionContext()) {}
    explicit CudaBackendContext(std::shared_ptr<kernel::cuda_detail::CudaExecutionContext> context)
        : context_(context ? std::move(context) : kernel::cuda_detail::CreateExecutionContext()) {}
    ~CudaBackendContext() override { Clear(); }
    void RegisterTensor(std::shared_ptr<Tensor> tensor) override {
        auto scope = Enter();
        if (tensor && registered_.emplace(tensor.get(), tensor).second)
            kernel::cuda_detail::RegisterTensorDeviceUser(tensor.get());
    }
    BackendCapabilities Capabilities(DeviceType device) const override {
        return device == DeviceType::CUDA ? BackendCapabilities{true, false, false, false}
                                         : BackendContext::Capabilities(device);
    }
    std::unique_ptr<Scope> Enter() override { return std::make_unique<ActiveScope>(context_); }
    std::unique_ptr<Scope> EnterExecution() override { return std::make_unique<ExecutionScope>(context_); }
    const std::shared_ptr<kernel::cuda_detail::CudaExecutionContext>& CudaContext() const override { return context_; }
    Status Capture(const std::function<Status()>& run, std::unique_ptr<ExecutionCapture>* result) override {
        if (!result || !run) return Status::Error(StatusCode::kInvalidArgument, "invalid capture destination or callback");
        auto scope = Enter();
        const auto stream = kernel::cuda_detail::InferenceStream();
        if (!stream) return Status::Error(StatusCode::kUnsupported, "CUDA stream unavailable");
        kernel::cuda_detail::CaptureAllocationScope allocations;
        if (!allocations.valid()) return Status::Error(StatusCode::kUnsupported, "nested CUDA allocation capture unavailable");
        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            (void)cudaGetLastError();
            return Status::Error(StatusCode::kUnsupported, "CUDA stream capture unavailable");
        }
        Status status;
        try { status = run(); } catch (const std::exception& error) {
            status = Status::Error(StatusCode::kExecutionFailed, error.what());
        }
        cudaGraph_t graph = nullptr;
        const auto ended = cudaStreamEndCapture(stream, &graph);
        if (!status.ok() || ended != cudaSuccess || !graph) {
            if (graph) (void)cudaGraphDestroy(graph);
            (void)cudaGetLastError();
            return status.ok() ? Status::Error(StatusCode::kUnsupported, "CUDA graph capture failed") : status;
        }
        cudaGraphExec_t executable = nullptr;
        const auto instantiated = cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0);
        (void)cudaGraphDestroy(graph);
        if (instantiated != cudaSuccess || !executable) {
            if (executable) (void)cudaGraphExecDestroy(executable);
            (void)cudaGetLastError();
            return Status::Error(StatusCode::kUnsupported, "CUDA graph instantiation failed");
        }
        CudaGraphExecOwner owner{executable};
        auto capture = std::make_unique<CudaCapture>(context_, executable, nullptr);
        owner.executable = nullptr;
        // Allocate the executable owner before committing cache metadata. Any
        // allocation failure still leaves the scope able to roll back capture.
        capture->RetainAllocations(allocations.Retain());
        *result = std::move(capture);
        return Status::Ok();
    }
    Status Synchronize() override {
        auto scope = Enter();
        return Result(kernel::cuda_detail::SynchronizeInferenceStream(), "CUDA synchronization failed");
    }
    Status Upload(Tensor& tensor) override {
        size_t bytes = 0;
        if (!tensor.IsInitialized() || !CheckedTensorBytes(tensor.dims().data(), tensor.data_type(), &bytes))
            return Status::Error(StatusCode::kInvalidArgument, "invalid CUDA upload tensor");
        auto scope = EnterExecution();
        void* device = nullptr;
        return Result(kernel::cuda_detail::AcquireTensorDevice(&tensor, bytes, tensor.raw_data(), &device),
                      "CUDA upload failed");
    }
    void SetWorkspaceLimit(size_t bytes) override {
        auto scope = Enter(); kernel::cuda_detail::SetWorkspaceLimit(bytes);
    }
    void SetFp8WeightCacheLimit(size_t bytes) override {
        auto scope = Enter(); kernel::cuda_detail::SetFp8WeightCacheLimit(bytes);
    }
    Status ReadHost(Tensor& tensor) override {
        auto scope = Enter();
        size_t bytes = 0;
        if (!CheckedTensorBytes(tensor.dims().data(), tensor.data_type(), &bytes)) bytes = tensor.memory_size();
        return Result(kernel::cuda_detail::SyncTensorToHostIfNeeded(&tensor, bytes, tensor.raw_data()), "CUDA host read failed");
    }
    void HostWritten(Tensor& tensor) override {
        auto scope = Enter(); kernel::cuda_detail::InvalidateTensorDevice(&tensor);
    }
    void MarkPersistent(const Tensor& tensor, bool persistent) override {
        auto scope = Enter(); kernel::cuda_detail::MarkTensorDevicePersistent(&tensor, persistent);
    }
    bool IsPersistent(const Tensor& tensor) const override {
        CudaScope scope(context_); return kernel::cuda_detail::IsTensorDevicePersistent(&tensor);
    }
    void Release(const Tensor& tensor) override {
        auto scope = Enter(); kernel::cuda_detail::ReleaseTensorDevice(&tensor);
    }
    std::shared_ptr<const Storage> DeviceStorage(const Tensor& tensor) const override {
        CudaScope scope(context_); return kernel::cuda_detail::GetTensorDeviceStorage(&tensor);
    }
    Status ShareImmutableWeight(BackendContext& source, const Tensor& from, const Tensor& to) override {
        if (!source.CudaContext()) return Status::Ok();
        auto scope = Enter();
        return Result(kernel::cuda_detail::ShareImmutableTensorDevice(source.CudaContext(), &from, &to),
                      "CUDA immutable weight sharing failed");
    }
    void Clear() override {
        auto scope = Enter();
        // Only this graph's registrations are removed; the shared context and
        // every surviving graph retain their tensor/device identities.
        std::vector<const Tensor*> tensors;
        tensors.reserve(registered_.size());
        for (const auto& tensor : registered_) tensors.push_back(tensor.first);
        kernel::cuda_detail::UnregisterTensorDeviceUsers(tensors);
        registered_.clear();
    }
    Status CopyState(Tensor& input, const Tensor& output) override {
        auto scope = Enter(); return Result(kernel::cuda_detail::CopyTensorStateOnDevice(&input, &output), "CUDA state copy failed");
    }
    Status SwapState(Tensor& input, Tensor& output) override {
        auto scope = Enter(); return Result(kernel::cuda_detail::SwapTensorDeviceStorage(&input, &output), "CUDA state swap failed");
    }
    Status AppendState(Tensor& input, const Tensor& output, int axis) override {
        auto scope = Enter(); return Result(kernel::cuda_detail::AppendTensorStateOnDevice(&input, &output, axis), "CUDA state append failed");
    }
 private:
    static Status Result(int code, const char* message) {
        return code == 0 ? Status::Ok() : Status::Error(StatusCode::kExecutionFailed,
            std::string(message) + ": " + kernel::cuda_detail::CudaLastErrorMessage());
    }
    std::shared_ptr<kernel::cuda_detail::CudaExecutionContext> context_;
    std::unordered_map<const Tensor*, std::shared_ptr<Tensor>> registered_;
};
}
std::unique_ptr<BackendContext> CreateBackendContext(std::shared_ptr<kernel::cuda_detail::CudaExecutionContext> context) {
    return std::make_unique<CudaBackendContext>(std::move(context));
}
std::unique_ptr<BackendContext> CreateBackendContext() { return std::make_unique<CudaBackendContext>(); }
#else
std::unique_ptr<BackendContext> CreateBackendContext() { return std::make_unique<BackendContext>(); }
#endif
}  // namespace feather
