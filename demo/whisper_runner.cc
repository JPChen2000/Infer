// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include "demo/whisper_runner.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>

#include "demo/internal/whisper_stage.h"
#include "demo/whisper_audio.h"
#include "demo/whisper_tokenizer.h"

namespace feather {
namespace demo {
using whisper_detail::Descriptor;
using whisper_detail::Error;
namespace {
bool HasShape(const model::ModelDesc& model, const std::string& name, const std::vector<int64_t>& shape,
              DataType dtype) {
    const auto* desc = Descriptor(model, name);
    return desc && desc->dims == shape && desc->data_type == dtype && !desc->quantization.enabled;
}
Status ValidateModel(const model::ModelDesc& model, const WhisperConfig& c, bool encoder) {
    const std::pair<const char*, int64_t> metadata[] = {{"schema", 1},
                                                        {"mel_bins", c.mel_bins},
                                                        {"audio_positions", c.audio_positions},
                                                        {"d_model", c.d_model},
                                                        {"decoder_layers", c.decoder_layers},
                                                        {"decoder_heads", c.decoder_heads},
                                                        {"vocab_size", c.vocab_size},
                                                        {"max_target_positions", c.max_target_positions}};
    for (const auto& item : metadata) {
        const auto found = model.metadata.find("whisper." + std::string(item.first));
        const auto* value = found == model.metadata.end() ? nullptr : std::get_if<int64_t>(&found->second);
        if (!value || *value != item.second) return Error("inconsistent metadata: " + std::string(item.first));
    }
    auto component = model.metadata.find("whisper.component");
    const auto* name = component == model.metadata.end() ? nullptr : std::get_if<std::string>(&component->second);
    if (!name || *name != (encoder ? "encoder" : "decoder")) return Error("incorrect component metadata");
    std::set<std::string> inputs, outputs;
    auto check = [&](const std::string& n, const std::vector<int64_t>& shape, DataType dtype) {
        return HasShape(model, n, shape, dtype);
    };
    if (encoder) {
        inputs = {"input_features"};
        outputs = {"encoder_hidden_states"};
        if (!check("input_features", {1, c.mel_bins, 2 * c.audio_positions}, DataType::FP32) ||
            !check("encoder_hidden_states", {1, c.audio_positions, c.d_model}, DataType::FP32))
            return Error("invalid encoder descriptors");
    } else {
        inputs = {"input_ids", "position"};
        outputs = {"logits"};
        if (!check("input_ids", {1, 1}, DataType::INT64) || !check("position", {1}, DataType::INT64) ||
            !check("logits", {1, 1, c.vocab_size}, DataType::FP32))
            return Error("invalid decoder descriptors");
    }
    for (int layer = 0; layer < c.decoder_layers; ++layer) {
        for (const auto* kind : {"k", "v"}) {
            const auto cross = "cross_" + std::string(kind) + "." + std::to_string(layer);
            const std::vector<int64_t> shape{1, c.decoder_heads, c.audio_positions, c.d_model / c.decoder_heads};
            if (!check(cross, shape, DataType::FP32)) return Error("invalid cross-attention descriptor: " + cross);
            (encoder ? outputs : inputs).insert(cross);
            if (!encoder) {
                const auto cache = "cache_" + std::string(kind) + "." + std::to_string(layer);
                if (!check(cache, {1, c.decoder_heads, c.max_target_positions, c.d_model / c.decoder_heads},
                           DataType::FP32))
                    return Error("invalid cache descriptor: " + cache);
                inputs.insert(cache);
            }
        }
    }
    if (std::set<std::string>(model.graph.inputs.begin(), model.graph.inputs.end()) != inputs ||
        std::set<std::string>(model.graph.outputs.begin(), model.graph.outputs.end()) != outputs ||
        model.graph.inputs.size() != inputs.size() || model.graph.outputs.size() != outputs.size())
        return Error("unexpected component input/output names");
    return Status::Ok();
}
}  // namespace
struct WhisperRunner::Impl {
    WhisperTokenizer tokenizer;
    WhisperOptions options;
    whisper_detail::Stage encoder, decoder;
    int64_t position{0};

    Status Step(int64_t token, std::vector<float>* logits) {
        const auto& c = tokenizer.config();
        if (token < 0 || token >= c.vocab_size || position < 0 || position >= c.max_target_positions)
            return Error("decoder token or position is out of range");
        auto status = decoder.BindBytes("input_ids", &token, sizeof(token));
        if (status.ok()) status = decoder.BindBytes("position", &position, sizeof(position));
        if (status.ok()) status = decoder.session->Run();
        std::shared_ptr<Tensor> output;
        if (status.ok()) status = decoder.session->ReadOutput("logits", &output);
        if (!status.ok()) return status;
        size_t bytes = 0;
        if (!output || output->dims().data() != std::vector<int64_t>{1, 1, c.vocab_size} ||
            output->data_type() != DataType::FP32 ||
            !CheckedTensorBytes(output->dims().data(), output->data_type(), &bytes) || bytes > output->memory_size())
            return Error("invalid runtime logits descriptor");
        logits->assign(output->data<float>(), output->data<float>() + c.vocab_size);
        for (float value : *logits)
            if (!std::isfinite(value)) return Error("nonfinite decoder logits");
        ++position;
        return Status::Ok();
    }
    Status Run(const std::vector<float>& samples, WhisperResult* output) {
        const auto& c = tokenizer.config();
        std::vector<float> features;
        auto status = WhisperLogMel(samples, c.mel_bins, &features);
        if (!status.ok()) return status;
        const size_t frames = 2 * c.audio_positions;
        if (frames != 3000) {
            std::vector<float> cropped(c.mel_bins * frames);
            for (int mel = 0; mel < c.mel_bins; ++mel)
                std::copy_n(features.begin() + mel * 3000, frames, cropped.begin() + mel * frames);
            features.swap(cropped);
        }
        status = encoder.BindBytes("input_features", features.data(), features.size() * sizeof(float));
        if (status.ok()) status = encoder.session->Run();
        if (!status.ok()) return status;
        for (int layer = 0; layer < c.decoder_layers; ++layer) {
            for (const auto* kind : {"k", "v"}) {
                const auto name = "cross_" + std::string(kind) + "." + std::to_string(layer);
                std::shared_ptr<Tensor> tensor;
                status = encoder.session->ReadOutput(name, &tensor);
                if (!status.ok()) return status;
                for (size_t i = 0; i < tensor->numel(); ++i)
                    if (!std::isfinite(tensor->data<float>()[i])) return Error("nonfinite encoder output");
                // Encoder views can inherit NCHW layout from the convolution.
                // The cross-attention bytes have a validated contiguous head order;
                // copy them using the decoder's declared ND input descriptor.
                const auto* desc = Descriptor(decoder.loader.model(), name);
                if (!desc || tensor->dims().data() != desc->dims || tensor->data_type() != DataType::FP32)
                    return Error("incompatible encoder output: " + name);
                status = decoder.BindBytes(name, tensor->raw_data(), tensor->memory_size());
                if (!status.ok()) return status;
            }
        }
        status = decoder.ResetCaches();
        if (!status.ok()) return status;
        position = 0;
        std::vector<float> logits;
        status = Step(c.decoder_start_token_id, &logits);
        if (!status.ok()) return status;
        WhisperResult result;
        result.language = c.multilingual ? options.language : "en";
        if (c.multilingual) {
            int64_t language_token = -1;
            if (options.language == "auto") {
                float best = -std::numeric_limits<float>::infinity();
                for (const auto& item : c.language_tokens) {
                    if (logits[item.second] > best ||
                        (logits[item.second] == best && (language_token < 0 || item.second < language_token))) {
                        best = logits[item.second];
                        language_token = item.second;
                        result.language = item.first;
                    }
                }
            } else
                language_token = c.language_tokens.at(options.language);
            if (language_token < 0) return Error("no language token is available");
            status = Step(language_token, &logits);
            if (status.ok()) status = Step(c.transcribe_token_id, &logits);
            if (!status.ok()) return status;
        }
        status = Step(c.no_timestamps_token_id, &logits);
        if (!status.ok()) return status;
        std::vector<bool> suppressed(c.vocab_size, false);
        for (auto token : c.suppress_tokens) suppressed[token] = true;
        const int budget = std::min(options.max_new_tokens, c.max_target_positions - static_cast<int>(position));
        for (int generated = 0; generated < budget; ++generated) {
            int64_t best = -1;
            float best_value = -std::numeric_limits<float>::infinity();
            for (int token = 0; token < c.vocab_size; ++token) {
                if (suppressed[token] ||
                    (generated == 0 && std::find(c.begin_suppress_tokens.begin(), c.begin_suppress_tokens.end(),
                                                 token) != c.begin_suppress_tokens.end()))
                    continue;
                if (logits[token] > best_value) {
                    best = token;
                    best_value = logits[token];
                }
            }
            if (best < 0) return Error("all generation tokens are suppressed");
            if (best == c.eos_token_id) break;
            result.tokens.push_back(best);
            if (generated + 1 == budget) break;
            status = Step(best, &logits);
            if (!status.ok()) return status;
        }
        status = tokenizer.Decode(result.tokens, &result.text);
        if (status.ok()) *output = std::move(result);
        return status;
    }
};
WhisperRunner::WhisperRunner() = default;
WhisperRunner::~WhisperRunner() = default;
Status WhisperRunner::Finish(Status status) {
    last_error_ = status.message();
    return status;
}
bool ParseWhisperBackend(const std::string& text, WhisperBackend* backend) {
    if (!backend) return false;
    if (text == "common")
        *backend = WhisperBackend::kCommon;
    else if (text == "host")
        *backend = WhisperBackend::kHost;
    else if (text == "x86")
        *backend = WhisperBackend::kX86;
    else if (text == "cuda")
        *backend = WhisperBackend::kCuda;
    else
        return false;
    return true;
}
Status WhisperRunner::Load(const std::string& directory, const WhisperOptions& options) {
    impl_.reset();
    try {
        if (options.max_new_tokens <= 0 || options.max_new_tokens > 100000)
            return Finish(Error("max_new_tokens must be a positive bounded integer"));
        if (options.language.empty()) return Finish(Error("language must be auto or a model language code"));
        if (options.backend != WhisperBackend::kCommon && options.backend != WhisperBackend::kHost &&
            options.backend != WhisperBackend::kX86 && options.backend != WhisperBackend::kCuda)
            return Finish(Error("unsupported backend"));
#ifndef FEATHER_WITH_CUDA
        if (options.backend == WhisperBackend::kCuda) return Finish(Error("this build has no CUDA support"));
#endif
        auto impl = std::make_unique<Impl>();
        auto status = impl->tokenizer.Load(directory);
        if (!status.ok()) return Finish(status);
        const auto& c = impl->tokenizer.config();
        if ((c.mel_bins != 80 && c.mel_bins != 128) || c.audio_positions <= 0 || c.audio_positions > 1500 ||
            c.max_target_positions < (c.multilingual ? 4 : 2) || c.decoder_heads <= 0 || c.d_model % c.decoder_heads ||
            c.decoder_layers <= 0)
            return Finish(Error("unsupported model dimensions"));
        if (options.language != "auto" &&
            (c.multilingual ? !c.language_tokens.count(options.language) : options.language != "en"))
            return Finish(Error("language is unsupported by this model: " + options.language));
        for (const auto* component : {"encoder", "decoder"}) {
            model::ModelLoader loader;
            const auto path = directory + "/" + component + ".fth";
            if (!loader.Load(path)) return Finish(Error("cannot load " + path));
            status = ValidateModel(loader.model(), c, std::string(component) == "encoder");
            if (!status.ok()) return Finish(status);
        }
        const auto device = options.backend == WhisperBackend::kCuda   ? DeviceType::CUDA
                            : options.backend == WhisperBackend::kX86  ? DeviceType::X86
                            : options.backend == WhisperBackend::kHost ? GetHostRuntimeDevice()
                                                                       : DeviceType::COMMON;
        status = impl->encoder.Open(directory + "/encoder.fth", device);
        if (status.ok()) status = impl->decoder.Open(directory + "/decoder.fth", device);
        if (!status.ok()) return Finish(status);
        impl->options = options;
        impl_ = std::move(impl);
        return Finish(Status::Ok());
    } catch (const std::exception& error) {
        return Finish(Error(error.what()));
    }
}
Status WhisperRunner::Transcribe(const std::vector<float>& samples, WhisperResult* result) {
    if (!result) return Finish(Error("null transcription result"));
    if (!impl_) return Finish(Error("model is not loaded"));
    try {
        return Finish(impl_->Run(samples, result));
    } catch (const std::exception& error) {
        return Finish(Error(error.what()));
    }
}
Status WhisperRunner::TranscribeWav(const std::string& path, WhisperResult* result) {
    if (!result) return Finish(Error("null transcription result"));
    if (!impl_) return Finish(Error("model is not loaded"));
    std::vector<float> samples;
    const auto status = ReadWhisperWav(path, &samples);
    return status.ok() ? Transcribe(samples, result) : Finish(status);
}
}  // namespace demo
}  // namespace feather
