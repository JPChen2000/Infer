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

#include "src/kernel/split.h"

#include <memory>
#include <numeric>
#include <vector>

#include "core/kernel.h"
#include "src/kernel/cuda/kernel_io.cuh"
#include "src/operator/params.h"
#include "util/timer.h"

namespace feather {
namespace kernel {

namespace {

bool g_cuda_split_kernels_registered = []() {
    auto& dispatcher = KernelDispatcher::instance();
    dispatcher.registerKernel(DeviceType::CUDA, DataType::FP32, "Split",
                              []() { return std::make_unique<SplitKernel<DeviceType::CUDA, DataType::FP32>>(); });
    dispatcher.registerKernel(DeviceType::CUDA, DataType::FP16, "Split",
                              []() { return std::make_unique<SplitKernel<DeviceType::CUDA, DataType::FP16>>(); });
    dispatcher.registerKernel(DeviceType::CUDA, DataType::BF16, "Split",
                              []() { return std::make_unique<SplitKernel<DeviceType::CUDA, DataType::BF16>>(); });
    return true;
}();

template <typename T>
__global__ void SplitCopyKernelCuda(const T* input, T* out, int64_t total, int64_t output_axis, int64_t inner,
                                    int64_t input_axis, int64_t axis_offset) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (linear >= total) {
        return;
    }
    const int64_t inner_idx = linear % inner;
    const int64_t axis_idx = (linear / inner) % output_axis;
    const int64_t outer_idx = linear / (output_axis * inner);
    const int64_t input_idx = (outer_idx * input_axis + axis_offset + axis_idx) * inner + inner_idx;
    out[linear] = input[input_idx];
}

template <typename T, int OutputCount>
struct SplitOutputSetCuda {
    T* data[OutputCount];
    int64_t axis_size[OutputCount];
    int64_t axis_offset[OutputCount];
    int64_t end[OutputCount];
};

template <typename T, int OutputCount>
__global__ void SplitMultiOutputKernelCuda(const T* input, SplitOutputSetCuda<T, OutputCount> outputs,
                                           int64_t total, int64_t inner, int64_t input_axis) {
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (linear >= total) return;

    int output = 0;
    while (output + 1 < OutputCount && linear >= outputs.end[output]) ++output;
    const int64_t previous_end = output == 0 ? 0 : outputs.end[output - 1];
    const int64_t local = linear - previous_end;
    const int64_t axis_size = outputs.axis_size[output];
    const int64_t inner_idx = local % inner;
    const int64_t axis_idx = (local / inner) % axis_size;
    const int64_t outer_idx = local / (axis_size * inner);
    const int64_t input_idx = (outer_idx * input_axis + outputs.axis_offset[output] + axis_idx) * inner + inner_idx;
    outputs.data[output][local] = input[input_idx];
}

template <typename T, int OutputCount>
int LaunchSplitMultiOutputCuda(const T* input, std::vector<cuda_detail::DeviceBuffer<T>>& buffers,
                               const std::vector<int64_t>& axis_sizes, int64_t outer, int64_t inner,
                               int64_t input_axis, int64_t total) {
    SplitOutputSetCuda<T, OutputCount> outputs{};
    int64_t axis_offset = 0;
    int64_t element_end = 0;
    for (int i = 0; i < OutputCount; ++i) {
        outputs.data[i] = buffers[static_cast<size_t>(i)].get();
        outputs.axis_size[i] = axis_sizes[static_cast<size_t>(i)];
        outputs.axis_offset[i] = axis_offset;
        axis_offset += outputs.axis_size[i];
        element_end += outer * outputs.axis_size[i] * inner;
        outputs.end[i] = element_end;
    }
    if (total == 0) return 0;
    SplitMultiOutputKernelCuda<T, OutputCount>
        <<<static_cast<int>(cuda_detail::DivUp(total, cuda_detail::kCudaThreads)), cuda_detail::kCudaThreads, 0,
           cuda_detail::InferenceStream()>>>(input, outputs, total, inner, input_axis);
    return cuda_detail::CudaCheck(cudaGetLastError());
}

template <typename T>
int LaunchSplitMultiOutputCuda(const T* input, std::vector<cuda_detail::DeviceBuffer<T>>& buffers,
                               const std::vector<int64_t>& axis_sizes, int64_t outer, int64_t inner,
                               int64_t input_axis, int64_t total) {
    switch (buffers.size()) {
        case 1: return LaunchSplitMultiOutputCuda<T, 1>(input, buffers, axis_sizes, outer, inner, input_axis, total);
        case 2: return LaunchSplitMultiOutputCuda<T, 2>(input, buffers, axis_sizes, outer, inner, input_axis, total);
        case 3: return LaunchSplitMultiOutputCuda<T, 3>(input, buffers, axis_sizes, outer, inner, input_axis, total);
        case 4: return LaunchSplitMultiOutputCuda<T, 4>(input, buffers, axis_sizes, outer, inner, input_axis, total);
        case 5: return LaunchSplitMultiOutputCuda<T, 5>(input, buffers, axis_sizes, outer, inner, input_axis, total);
        case 6: return LaunchSplitMultiOutputCuda<T, 6>(input, buffers, axis_sizes, outer, inner, input_axis, total);
        case 7: return LaunchSplitMultiOutputCuda<T, 7>(input, buffers, axis_sizes, outer, inner, input_axis, total);
        case 8: return LaunchSplitMultiOutputCuda<T, 8>(input, buffers, axis_sizes, outer, inner, input_axis, total);
        default: return -1;
    }
}

template <DataType dtype>
int RunSplit(feather::operators::SplitParam* param, const char* timer_name) {
    AutoTimer timer(timer_name);
    using T = cuda_detail::StorageT<dtype>;
    if (param == nullptr || param->input == nullptr || param->outputs.empty()) {
        return -1;
    }
    const auto& in_dims = param->input->dims().data();
    int axis = param->axis < 0 ? param->axis + static_cast<int>(in_dims.size()) : param->axis;
    if (axis < 0 || axis >= static_cast<int>(in_dims.size())) {
        return -1;
    }
    const int64_t outer = cuda_detail::ComputeProduct(in_dims, 0, static_cast<size_t>(axis));
    const int64_t inner = cuda_detail::ComputeProduct(in_dims, static_cast<size_t>(axis) + 1, in_dims.size());
    const int64_t input_axis = in_dims[static_cast<size_t>(axis)];
    cuda_detail::DeviceBuffer<T> input;
    if (cuda_detail::CopyTensorToDevice(param->input.get(), &input) != 0) {
        return -1;
    }
    std::vector<cuda_detail::DeviceBuffer<T>> outputs(param->outputs.size());
    std::vector<int64_t> output_axis_sizes(param->outputs.size());
    for (size_t i = 0; i < param->outputs.size(); ++i) {
        if (param->outputs[i] == nullptr ||
            cuda_detail::AllocateTensorOnDevice(param->outputs[i].get(), &outputs[i]) != 0) {
            return -1;
        }
        param->outputs[i]->set_data_type(dtype);
        if (param->outputs[i]->dims().size() != in_dims.size()) return -1;
        output_axis_sizes[i] = param->outputs[i]->dims()[axis];
    }
    if (param->outputs.size() <= 8) {
        const int64_t output_axis_sum = std::accumulate(output_axis_sizes.begin(), output_axis_sizes.end(), int64_t{0});
        if (output_axis_sum != input_axis ||
            LaunchSplitMultiOutputCuda(input.get(), outputs, output_axis_sizes, outer, inner, input_axis,
                                       param->input->numel()) != 0) return -1;
    } else {
        int64_t axis_offset = 0;
        for (size_t i = 0; i < param->outputs.size(); ++i) {
            const int64_t output_axis = output_axis_sizes[i];
            const int64_t copy_count = output_axis * inner;
            const int64_t total = outer * copy_count;
            if (total > 0) {
                SplitCopyKernelCuda<T><<<static_cast<int>(cuda_detail::DivUp(total, cuda_detail::kCudaThreads)),
                                         cuda_detail::kCudaThreads, 0, cuda_detail::InferenceStream()>>>(
                    input.get(), outputs[i].get(), total, output_axis, inner, input_axis, axis_offset);
                if (cuda_detail::CudaCheck(cudaGetLastError()) != 0) {
                    return -1;
                }
            }
            axis_offset += output_axis;
        }
    }
    for (size_t i = 0; i < param->outputs.size(); ++i) {
        if (cuda_detail::CopyDeviceToTensor(&outputs[i], param->outputs[i].get()) != 0) {
            return -1;
        }
    }
    return 0;
}

}  // namespace

template <>
int32_t SplitKernel<DeviceType::CUDA, DataType::FP32>::compute() {
    return RunSplit<DataType::FP32>(ParamAs<feather::operators::SplitParam>(), "CUDA::Split::FP32");
}

template <>
int32_t SplitKernel<DeviceType::CUDA, DataType::FP16>::compute() {
    return RunSplit<DataType::FP16>(ParamAs<feather::operators::SplitParam>(), "CUDA::Split::FP16");
}

template <>
int32_t SplitKernel<DeviceType::CUDA, DataType::BF16>::compute() {
    return RunSplit<DataType::BF16>(ParamAs<feather::operators::SplitParam>(), "CUDA::Split::BF16");
}

void EnsureCudaSplitKernelsRegistered() { (void)g_cuda_split_kernels_registered; }

}  // namespace kernel
}  // namespace feather
