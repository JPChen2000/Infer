// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
// Numerical validation utility. Raw graph files use declared native dtypes.
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "demo/internal/whisper_stage.h"
#include "demo/whisper_audio.h"

namespace {
using namespace feather;
using feather::demo::whisper_detail::Stage;
bool Check(Status status) {
    if (!status.ok()) std::cerr << status.message() << '\n';
    return status.ok();
}
bool Read(const std::string& path, void* data, size_t bytes) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input || input.tellg() != static_cast<std::streamoff>(bytes)) return false;
    input.seekg(0);
    input.read(static_cast<char*>(data), bytes);
    return static_cast<bool>(input);
}
bool Write(const std::filesystem::path& path, const void* data, size_t bytes) {
    std::ofstream output(path, std::ios::binary);
    output.write(static_cast<const char*>(data), bytes);
    return static_cast<bool>(output);
}
int Audio(int argc, char** argv) {
    std::map<std::string, std::string> values;
    for (int i = 2; i < argc; i += 2)
        if (i + 1 >= argc || !values.emplace(argv[i], argv[i + 1]).second) return 2;
    if (values.size() != 3 || !values.count("--input") || !values.count("--output") || !values.count("--mel-bins"))
        return 2;
    const auto mel = values["--mel-bins"];
    if (mel != "80" && mel != "128") return 2;
    std::vector<float> samples, features;
    if (!Check(feather::demo::ReadWhisperWav(values["--input"], &samples)) ||
        !Check(feather::demo::WhisperLogMel(samples, mel == "80" ? 80 : 128, &features)))
        return 1;
    return Write(values["--output"], features.data(), features.size() * sizeof(float)) ? 0 : 1;
}
int Decoder(int argc, char** argv) {
    if (argc < 6) return 2;
    const std::string backend = argv[4];
    if (backend != "common" && backend != "cuda") return 2;
    Stage stage;
    if (!Check(stage.Open(argv[2], backend == "cuda" ? DeviceType::CUDA : DeviceType::COMMON))) return 1;
    std::map<std::string, std::string> bindings;
    for (int i = 6; i < argc; ++i) {
        const std::string text = argv[i];
        const auto equal = text.find('=');
        if (equal == std::string::npos || !bindings.emplace(text.substr(0, equal), text.substr(equal + 1)).second)
            return 2;
    }
    for (const auto& name : stage.loader.model().graph.inputs) {
        if (name == "input_ids" || name == "position") continue;
        const auto found = bindings.find(name);
        if (found == bindings.end()) {
            if (name.rfind("cache_", 0) == 0) continue;
            std::cerr << "missing input: " << name << '\n';
            return 2;
        }
        const auto* desc = feather::demo::whisper_detail::Descriptor(stage.loader.model(), name);
        auto tensor = feather::demo::whisper_detail::ZeroTensor(*desc);
        if (!tensor || !Read(found->second, tensor->mutable_data(tensor->memory_size()), tensor->memory_size()) ||
            !Check(stage.Bind(name, tensor)))
            return 1;
        bindings.erase(found);
    }
    if (!bindings.empty()) return 2;
    const auto bytes = std::filesystem::file_size(argv[5]);
    if (bytes == 0 || bytes % sizeof(int64_t) || bytes > 100000 * sizeof(int64_t)) return 2;
    std::vector<int64_t> tokens(bytes / sizeof(int64_t));
    if (!Read(argv[5], tokens.data(), bytes)) return 1;
    const auto& metadata = stage.loader.model().metadata;
    const auto capacity = metadata.find("whisper.max_target_positions");
    const auto vocabulary = metadata.find("whisper.vocab_size");
    if (capacity == metadata.end() || vocabulary == metadata.end() ||
        !std::holds_alternative<int64_t>(capacity->second) || !std::holds_alternative<int64_t>(vocabulary->second) ||
        tokens.size() > static_cast<size_t>(std::get<int64_t>(capacity->second)))
        return 2;
    const auto vocab = std::get<int64_t>(vocabulary->second);
    std::filesystem::path output_dir(argv[3]);
    std::filesystem::create_directories(output_dir);
    for (size_t i = 0; i < tokens.size(); ++i) {
        const int64_t position = i;
        if (tokens[i] < 0 || tokens[i] >= vocab || !Check(stage.BindBytes("input_ids", &tokens[i], sizeof(int64_t))) ||
            !Check(stage.BindBytes("position", &position, sizeof(int64_t))) || !Check(stage.session->Run()))
            return 1;
        std::shared_ptr<Tensor> logits;
        if (!Check(stage.session->ReadOutput("logits", &logits)) ||
            !Write(output_dir / ("logits." + std::to_string(i) + ".bin"), logits->raw_data(), logits->memory_size()))
            return 1;
    }
    for (const auto& name : stage.loader.model().graph.inputs) {
        if (name.rfind("cache_", 0) != 0) continue;
        auto tensor = stage.session->runtime().GetTensor(name);
        if (!tensor || !Check(stage.session->runtime().Backend().ReadHost(*tensor)) ||
            !Write(output_dir / (name + ".bin"), tensor->raw_data(), tensor->memory_size()))
            return 1;
    }
    return 0;
}
}  // namespace
int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--audio-features") return Audio(argc, argv);
        if (argc > 1 && std::string(argv[1]) == "decoder") return Decoder(argc, argv);
        std::cerr << "usage: whisper_probe --audio-features --input WAV --output RAW --mel-bins 80|128\n"
                     "   or: whisper_probe decoder MODEL OUTPUT_DIR common|cuda TOKENS_RAW NAME=RAW ...\n";
        return 2;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
