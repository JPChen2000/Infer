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

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "demo/image_io.h"
#include "model/model_io.h"
#include "tools/int8_model_session.h"
#include "util/bf16.h"
#include "util/fp16.h"

namespace {

struct Output {
    std::vector<int64_t> dims;
    std::vector<float> values;
};

void Usage(const char* program) {
    std::cerr << "usage: " << program
              << " --model-a MODEL --model-b MODEL --image IMAGE [--backend common|x86]\n";
}

bool ValueAfter(int argc, char** argv, int* index, std::string* value) {
    if (index == nullptr || value == nullptr || *index + 1 >= argc) return false;
    *value = argv[++*index];
    return true;
}

bool ReadOutput(const feather::Tensor& tensor, Output* output) {
    if (output == nullptr || !tensor.IsInitialized() || tensor.numel() <= 0) return false;
    output->dims = tensor.dims().data();
    output->values.resize(static_cast<size_t>(tensor.numel()));
    for (int64_t index = 0; index < tensor.numel(); ++index) {
        switch (tensor.data_type()) {
            case feather::DataType::FP32:
                output->values[static_cast<size_t>(index)] = tensor.data<float>()[index];
                break;
            case feather::DataType::FP16:
                output->values[static_cast<size_t>(index)] = feather::HalfToFloat(tensor.data<uint16_t>()[index]);
                break;
            case feather::DataType::BF16:
                output->values[static_cast<size_t>(index)] =
                    feather::BFloat16ToFloat(tensor.data<feather::BFloat16>()[index].bits);
                break;
            default:
                return false;
        }
    }
    return true;
}

bool RunModel(const std::string& path, const feather::demo::ImageData& image,
              feather::DeviceType device, Output* output) {
    if (output == nullptr) return false;
    feather::model::ModelLoader loader;
    if (!loader.Load(path)) return false;
    const auto& model = loader.model();
    if (model.graph.inputs.empty() || model.graph.outputs.empty()) return false;
    const auto* input = feather::tools::FindValue(model, model.graph.inputs.front());
    if (input == nullptr || input->tensor.dims.size() != 4 ||
        (input->tensor.data_type != feather::DataType::FP32 &&
         input->tensor.data_type != feather::DataType::FP16)) {
        return false;
    }
    feather::ImageShape4D shape;
    if (!feather::DecodeImageShape4D(input->tensor.dims, input->tensor.layout, &shape) ||
        shape.n != 1 || shape.c != 3 || shape.h <= 0 || shape.h != shape.w) {
        return false;
    }

    feather::tools::Int8ModelSession model_session;
    if (!model_session.Open(loader, input->tensor, device).ok() ||
        !model_session.Run(image, static_cast<int>(shape.h)).ok()) {
        return false;
    }
    std::shared_ptr<feather::Tensor> result;
    return model_session.session().ReadOutput(model.graph.outputs.front(), &result).ok() && ReadOutput(*result, output);
}

}  // namespace

int main(int argc, char** argv) {
    std::string model_a;
    std::string model_b;
    std::string image_path;
    std::string backend = "common";
    for (int index = 1; index < argc; ++index) {
        const std::string argument = argv[index];
        if (argument == "--model-a") {
            if (!ValueAfter(argc, argv, &index, &model_a)) { Usage(argv[0]); return 2; }
        } else if (argument == "--model-b") {
            if (!ValueAfter(argc, argv, &index, &model_b)) { Usage(argv[0]); return 2; }
        } else if (argument == "--image") {
            if (!ValueAfter(argc, argv, &index, &image_path)) { Usage(argv[0]); return 2; }
        } else if (argument == "--backend") {
            if (!ValueAfter(argc, argv, &index, &backend)) { Usage(argv[0]); return 2; }
        } else {
            Usage(argv[0]);
            return 2;
        }
    }
    if (model_a.empty() || model_b.empty() || image_path.empty() ||
        (backend != "common" && backend != "x86")) {
        Usage(argv[0]);
        return 2;
    }
    feather::demo::ImageData image;
    if (feather::demo::LoadImage(image_path, &image) != 0) {
        std::cerr << "failed to load image: " << image_path << '\n';
        return 3;
    }
    const auto device = backend == "x86" ? feather::DeviceType::X86 : feather::DeviceType::COMMON;
    Output reference;
    Output candidate;
    if (!RunModel(model_a, image, device, &reference) || !RunModel(model_b, image, device, &candidate)) {
        std::cerr << "failed to run one of the models\n";
        return 4;
    }
    if (reference.dims != candidate.dims || reference.values.size() != candidate.values.size() ||
        reference.values.empty()) {
        std::cerr << "output shape or size mismatch\n";
        return 5;
    }
    double sum_abs = 0.0;
    double sum_sq = 0.0;
    double sum_reference_abs = 0.0;
    float max_abs = 0.0f;
    size_t max_index = 0;
    for (size_t index = 0; index < reference.values.size(); ++index) {
        const float diff = std::fabs(reference.values[index] - candidate.values[index]);
        sum_abs += diff;
        sum_sq += static_cast<double>(diff) * diff;
        sum_reference_abs += std::fabs(reference.values[index]);
        if (diff > max_abs) {
            max_abs = diff;
            max_index = index;
        }
    }
    const double count = static_cast<double>(reference.values.size());
    std::cout << "backend=" << backend << " elements=" << reference.values.size()
              << " max_abs=" << max_abs << " mean_abs=" << sum_abs / count
              << " rmse=" << std::sqrt(sum_sq / count)
              << " relative_l1=" << sum_abs / std::max(sum_reference_abs, 1e-12)
              << " max_index=" << max_index
              << " reference=" << reference.values[max_index]
              << " candidate=" << candidate.values[max_index] << '\n';
    return 0;
}
