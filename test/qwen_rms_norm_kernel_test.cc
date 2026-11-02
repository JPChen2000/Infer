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

#include <gtest/gtest.h>

#include <cmath>
#include <memory>
#include <vector>

#include "core/kernel.h"
#ifdef FEATHER_WITH_CUDA
#include <cuda_runtime_api.h>
#include "core/backend.h"
#endif
#include "core/tensor.h"
#include "src/kernel/qwen_rms_norm.h"
#include "src/operator/params.h"
#include "util/bf16.h"

namespace {

using feather::BFloat16;
using feather::BFloat16ToFloat;
using feather::FloatToBFloat16;

std::shared_ptr<feather::Tensor> MakeBf16(const std::vector<float>& values, const std::vector<int64_t>& dims) {
    std::vector<BFloat16> converted;
    converted.reserve(values.size());
    for (const float value : values) {
        converted.push_back(BFloat16{FloatToBFloat16(value)});
    }
    auto tensor = std::make_shared<feather::Tensor>();
    tensor->Assign<BFloat16>(converted, dims);
    return tensor;
}

std::shared_ptr<feather::Tensor> MakeFp32(const std::vector<float>& values, const std::vector<int64_t>& dims) {
    auto tensor = std::make_shared<feather::Tensor>();
    tensor->Assign<float>(values, dims);
    return tensor;
}

float Reference(const std::vector<float>& input, const std::vector<float>& weight, int64_t row, int64_t hidden,
                float epsilon, int64_t column) {
    float sum_square = 0.0f;
    for (int64_t index = 0; index < hidden; ++index) {
        const float value = input[static_cast<size_t>(row * hidden + index)];
        sum_square += value * value;
    }
    const float inverse = 1.0f / std::sqrt(sum_square / static_cast<float>(hidden) + epsilon);
    return input[static_cast<size_t>(row * hidden + column)] * inverse * weight[static_cast<size_t>(column)];
}

TEST(qwen_rms_norm_kernel_test, NormalizesBf16RowsAndWritesBf16) {
    const std::vector<float> input_values = {1.0f, -2.0f, 0.5f, 4.0f, -3.0f, 2.0f, 1.0f, -0.25f};
    const std::vector<float> weight_values = {0.5f, 1.25f, -0.75f, 2.0f};
    auto input = MakeBf16(input_values, {2, 4});
    auto weight = MakeFp32(weight_values, {4});
    auto epsilon = MakeFp32({1.0e-5f}, {1});
    auto output = std::make_shared<feather::Tensor>(std::vector<int64_t>{2, 4});
    output->set_data_type(feather::DataType::BF16);

    feather::operators::QwenRmsNormParam param{};
    param.input = input;
    param.weight = weight;
    param.epsilon = epsilon;
    param.out = output;
    auto kernel = feather::KernelDispatcher::instance().create(feather::DeviceType::X86, feather::DataType::BF16,
                                                                "QwenRmsNorm");
    ASSERT_NE(kernel, nullptr);
    kernel->SetParam(&param);
    ASSERT_EQ(kernel->compute(), 0);

    for (int64_t row = 0; row < 2; ++row) {
        for (int64_t column = 0; column < 4; ++column) {
            const size_t offset = static_cast<size_t>(row * 4 + column);
            EXPECT_NEAR(BFloat16ToFloat(output->data<BFloat16>()[offset].bits),
                        Reference(input_values, weight_values, row, 4, 1.0e-5f, column), 0.03f);
        }
    }
}

TEST(qwen_rms_norm_kernel_test, KeepsFp32OutputForGatedPath) {
    const std::vector<float> input_values = {0.25f, -1.5f, 2.0f, 0.75f};
    const std::vector<float> weight_values = {1.0f, 0.5f, 1.5f, -2.0f};
    auto input = MakeBf16(input_values, {1, 4});
    auto weight = MakeFp32(weight_values, {4});
    auto epsilon = MakeFp32({1.0e-6f}, {1});
    auto output = std::make_shared<feather::Tensor>(std::vector<int64_t>{1, 4});
    output->set_data_type(feather::DataType::FP32);

    feather::operators::QwenRmsNormParam param{};
    param.input = input;
    param.weight = weight;
    param.epsilon = epsilon;
    param.out = output;
    auto kernel = feather::KernelDispatcher::instance().create(feather::DeviceType::X86, feather::DataType::BF16,
                                                                "QwenRmsNorm");
    ASSERT_NE(kernel, nullptr);
    kernel->SetParam(&param);
    ASSERT_EQ(kernel->compute(), 0);

    for (int64_t column = 0; column < 4; ++column) {
        EXPECT_NEAR(output->data<float>()[column], Reference(input_values, weight_values, 0, 4, 1.0e-6f, column),
                    1.0e-5f);
    }
}

#ifdef FEATHER_WITH_CUDA
TEST(qwen_rms_norm_kernel_test, CudaNormalizesAnalyticRowsAcrossReductionTailsAndMixedDtypes) {
    using namespace feather;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP();
    for (int64_t hidden : {1,17,128,257,1024,3584})
    for (bool input_bf16 : {false,true}) for (bool weight_bf16 : {false,true}) for (bool output_bf16 : {false,true}) {
        SCOPED_TRACE(hidden);
        SCOPED_TRACE(input_bf16);
        SCOPED_TRACE(weight_bf16);
        SCOPED_TRACE(output_bf16);
        auto backend = CreateBackendContext();
        auto scope = backend->Enter();
        std::vector<float> values(4*hidden), weights(hidden);
        const float magnitudes[] = {1.f,2.f,.5f,4.f};
        for (int64_t r = 0; r < 4; ++r) for (int64_t c = 0; c < hidden; ++c)
            values[r*hidden+c] = (c%2 ? -1.f : 1.f)*magnitudes[r];
        for (int64_t c = 0; c < hidden; ++c) weights[c] = .125f*(c%9-4);
        operators::QwenRmsNormParam param;
        param.input = input_bf16 ? MakeBf16(values,{4,hidden}) : MakeFp32(values,{4,hidden});
        param.weight = weight_bf16 ? MakeBf16(weights,{hidden}) : MakeFp32(weights,{hidden});
        param.epsilon = MakeFp32({0.f},{1});
        param.out = output_bf16 ? MakeBf16(std::vector<float>(4*hidden),{4,hidden})
                                : MakeFp32(std::vector<float>(4*hidden),{4,hidden});
        param.weight_offset = 1.f;
        KernelRequest request{DeviceType::CUDA,param.input->data_type(),DataLayout::ND,"QwenRmsNorm",
                              {param.input,param.weight,param.epsilon,param.out}};
        auto native = KernelDispatcher::instance().create(request,KernelFallbackPolicy::kRequireRequested);
        ASSERT_NE(native,nullptr);
        native->SetParamOwner(std::make_shared<operators::QwenRmsNormParam>(param));
        ASSERT_TRUE(KernelBase::FinalizeSelection(&native).ok());
        ASSERT_EQ(native->device(),DeviceType::CUDA);
        ASSERT_EQ(native->compute(),0);
        for (int64_t r = 0; r < 4; ++r) for (int64_t c = 0; c < hidden; ++c) {
            const float expected = (c%2 ? -1.f : 1.f)*(weights[c]+1.f);
            const float actual = output_bf16 ? BFloat16ToFloat(param.out->data<BFloat16>()[r*hidden+c].bits)
                                             : param.out->data<float>()[r*hidden+c];
            ASSERT_FLOAT_EQ(actual,expected) << r << ',' << c;
        }
    }
}
#endif

}  // namespace
