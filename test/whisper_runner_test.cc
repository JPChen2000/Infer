// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include "demo/whisper_runner.h"

#include <gtest/gtest.h>

namespace feather {
namespace demo {
TEST(WhisperRunnerTest, RejectsUnloadedCallsAndPreservesResult) {
    WhisperRunner runner;
    WhisperResult result;
    result.text = "previous";
    result.language = "zh";
    result.tokens = {9};
    EXPECT_FALSE(runner.Transcribe(std::vector<float>(100, 0), &result).ok());
    EXPECT_FALSE(runner.LastError().empty());
    EXPECT_EQ(result.text, "previous");
    EXPECT_EQ(result.language, "zh");
    EXPECT_EQ(result.tokens, (std::vector<int64_t>{9}));
    EXPECT_FALSE(runner.Transcribe({}, nullptr).ok());
}
TEST(WhisperRunnerTest, RejectsInvalidGenerationOptionsAndMissingResources) {
    WhisperRunner runner;
    WhisperOptions options;
    options.max_new_tokens = 0;
    EXPECT_FALSE(runner.Load("/no/whisper/model", options).ok());
    EXPECT_NE(runner.LastError().find("max_new_tokens"), std::string::npos);
    options.max_new_tokens = 4;
    options.language.clear();
    EXPECT_FALSE(runner.Load("/no/whisper/model", options).ok());
    options.language = "auto";
    EXPECT_FALSE(runner.Load("/no/whisper/model", options).ok());
    WhisperResult result;
    EXPECT_FALSE(runner.Transcribe({0.1f}, &result).ok());
}
}  // namespace demo
}  // namespace feather
