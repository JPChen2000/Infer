// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#ifndef FEATHER_DEMO_WHISPER_RUNNER_H
#define FEATHER_DEMO_WHISPER_RUNNER_H
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "core/status.h"

namespace feather {
namespace demo {
enum class WhisperBackend { kCommon, kHost, kX86, kCuda };
bool ParseWhisperBackend(const std::string& text, WhisperBackend* backend);
struct WhisperOptions {
    WhisperBackend backend{WhisperBackend::kCommon};
    std::string language{"auto"};
    int max_new_tokens{128};
};
struct WhisperResult {
    std::string text, language;
    std::vector<int64_t> tokens;
};
// Batch-one, at most 30 seconds of 16 kHz mono audio. Calls must be serialized.
class WhisperRunner {
   public:
    WhisperRunner();
    ~WhisperRunner();
    WhisperRunner(const WhisperRunner&) = delete;
    WhisperRunner& operator=(const WhisperRunner&) = delete;
    Status Load(const std::string& model_dir, const WhisperOptions& options = {});
    Status Transcribe(const std::vector<float>& samples, WhisperResult* result);
    Status TranscribeWav(const std::string& path, WhisperResult* result);
    const std::string& LastError() const { return last_error_; }

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    Status Finish(Status status);
    std::string last_error_;
};
}  // namespace demo
}  // namespace feather
#endif
