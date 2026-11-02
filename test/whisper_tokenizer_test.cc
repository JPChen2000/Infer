// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0

#include "demo/whisper_tokenizer.h"

#include <gtest/gtest.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {
using feather::demo::WhisperTokenizer;

void Put(std::string* data, uint64_t value, int bytes) {
    for (int i = 0; i < bytes; ++i) data->push_back(static_cast<char>((value >> (8 * i)) & 255));
}

// Independently specified tiny fixture. Characters intentionally cross token
// boundaries; individual pieces are not valid UTF-8 strings.
std::string Fixture(const std::vector<std::string>& prefix_pieces = {}) {
    std::string data = "FWHSP001";
    for (uint32_t v : {80, 4, 8, 2, 2, 12, 16}) Put(&data, v, 4);
    for (uint64_t v : {7, 8, 9, 10, 11}) Put(&data, v, 8);
    Put(&data, 1, 1);
    Put(&data, 1, 4); Put(&data, 11, 8);
    Put(&data, 1, 4); Put(&data, 0, 8);
    Put(&data, 1, 4); Put(&data, 2, 4); data += "zh"; Put(&data, 6, 8);
    Put(&data, 12, 4);
    std::vector<std::string> pieces = {" hello", "\xe4", "\xbd\xa0", "\xe5\xa5\xbd", "!",
                                       std::string("\0", 1), "language", "start", "eos",
                                       "transcribe", "no timestamps", "no speech"};
    for (size_t i = 0; i < prefix_pieces.size(); ++i) pieces.at(i) = prefix_pieces[i];
    for (size_t i = 0; i < pieces.size(); ++i) {
        Put(&data, i >= 6, 1);
        Put(&data, pieces[i].size(), 4);
        data += pieces[i];
    }
    return data;
}

class ResourceFixture : public ::testing::Test {
   protected:
    void SetUp() override {
        directory = std::filesystem::temp_directory_path() /
                    ("feather_whisper_resources_" + std::to_string(
                        std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(directory);
    }
    void TearDown() override {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
    }
    void Write(const std::string& data) {
        std::ofstream stream(directory / "whisper.resources", std::ios::binary);
        stream.write(data.data(), data.size());
        ASSERT_TRUE(stream.good());
    }
    std::filesystem::path directory;
};

TEST_F(ResourceFixture, ConcatenatesRawChineseBytesAndSkipsAllSpecials) {
    Write(Fixture());
    WhisperTokenizer tokenizer;
    auto status = tokenizer.Load(directory.string());
    ASSERT_TRUE(status.ok()) << status.message();
    std::string text = "previous";
    ASSERT_TRUE(tokenizer.Decode({7, 6, 9, 10, 0, 1, 2, 3, 4, 8, 11}, &text).ok());
    EXPECT_EQ(text, " hello你好!");
    ASSERT_TRUE(tokenizer.Decode({5}, &text).ok());
    EXPECT_EQ(text, std::string("\0", 1));
    ASSERT_TRUE(tokenizer.Decode({}, &text).ok());
    EXPECT_TRUE(text.empty());
    const auto& cfg = tokenizer.config();
    EXPECT_EQ(cfg.mel_bins, 80);
    EXPECT_EQ(cfg.audio_positions, 4);
    EXPECT_EQ(cfg.decoder_heads, 2);
    EXPECT_EQ(cfg.eos_token_id, 8);
    EXPECT_EQ(cfg.language_tokens.at("zh"), 6);
    EXPECT_EQ(cfg.suppress_tokens, (std::vector<int64_t>{11}));
    EXPECT_EQ(cfg.begin_suppress_tokens, (std::vector<int64_t>{0}));
}

TEST_F(ResourceFixture, DecodeFailurePreservesTextAndNullOutputFails) {
    WhisperTokenizer tokenizer;
    std::string text = "keep";
    EXPECT_FALSE(tokenizer.Decode({}, &text).ok());
    EXPECT_EQ(text, "keep");
    Write(Fixture());
    ASSERT_TRUE(tokenizer.Load(directory.string()).ok());
    EXPECT_FALSE(tokenizer.Decode({0, -1}, &text).ok());
    EXPECT_FALSE(tokenizer.Decode({0, 12}, &text).ok());
    EXPECT_FALSE(tokenizer.Decode({}, nullptr).ok());
    EXPECT_EQ(text, "keep");
}

TEST_F(ResourceFixture, ReplacesMalformedAndIncompleteFinalUtf8LikePython) {
    // Expected strings independently obtained with bytes.decode('utf-8', 'replace').
    // Include maximal valid prefixes, illegal continuations, overlong forms,
    // surrogate encodings, Unicode's upper bound, and preserved embedded NUL.
    const std::vector<std::pair<std::string, std::string>> cases = {
        {"\xe4", "�"}, {"\xe4\xbd", "�"}, {"\xe4\xbd" "A", "�A"},
        {"\x80\xbf", "��"}, {"\xc0\xaf", "��"}, {"\xed\xa0\x80", "���"},
        {"\xf4\x90\x80\x80", "����"}, {"\xf0\x90\x80", "�"},
        {"\xf0" "A\x80", "�A�"}, {"\xf4\x8f\xbf\xbf", "\xf4\x8f\xbf\xbf"},
        {std::string("\0\xe4", 2), std::string("\0", 1) + "�"},
    };
    for (const auto& item : cases) {
        Write(Fixture({item.first}));
        WhisperTokenizer tokenizer;
        ASSERT_TRUE(tokenizer.Load(directory.string()).ok());
        std::string text;
        ASSERT_TRUE(tokenizer.Decode({0}, &text).ok());
        EXPECT_EQ(text, item.second);
    }
    // A valid prefix interrupted by skipped special IDs still joins its tails.
    Write(Fixture());
    WhisperTokenizer tokenizer;
    ASSERT_TRUE(tokenizer.Load(directory.string()).ok());
    std::string text;
    ASSERT_TRUE(tokenizer.Decode({1, 7, 2}, &text).ok());
    EXPECT_EQ(text, "你");
}

TEST_F(ResourceFixture, RejectsEveryTruncationAndPreservesLoadedState) {
    const auto data = Fixture();
    Write(data);
    WhisperTokenizer tokenizer;
    ASSERT_TRUE(tokenizer.Load(directory.string()).ok());
    for (size_t size = 0; size < data.size(); ++size) {
        Write(data.substr(0, size));
        EXPECT_FALSE(tokenizer.Load(directory.string()).ok()) << "size=" << size;
    }
    std::string text;
    ASSERT_TRUE(tokenizer.Decode({1, 2, 3}, &text).ok());
    EXPECT_EQ(text, "你好");
    EXPECT_EQ(tokenizer.config().eos_token_id, 8);
}

TEST_F(ResourceFixture, RejectsMalformedDimensionsIdsFlagsCountsAndTrailingBytes) {
    const auto good = Fixture();
    // Offsets derive directly from the public resource format, not a reader.
    const std::vector<std::pair<size_t, unsigned char>> corruptions = {
        {0, 'X'}, {8, 79}, {16, 7}, {24, 0}, {36, 12}, {44, 7}, {76, 2},
        {77, 13}, {81, 12}, {105, 0}, {111, 7}, {119, 11}, {123, 2},
        {167, 0}, {180, 0}};
    WhisperTokenizer tokenizer;
    for (auto corruption : corruptions) {
        auto data = good;
        data[corruption.first] = static_cast<char>(corruption.second);
        Write(data);
        EXPECT_FALSE(tokenizer.Load(directory.string()).ok()) << "offset=" << corruption.first;
    }
    Write(good + "extra");
    EXPECT_FALSE(tokenizer.Load(directory.string()).ok());
}

TEST_F(ResourceFixture, RejectsDuplicateSuppressionsLanguagesAndOversizedFile) {
    auto duplicate_suppression = Fixture();
    duplicate_suppression[77] = 2;
    duplicate_suppression.insert(89, duplicate_suppression.substr(81, 8));
    Write(duplicate_suppression);
    WhisperTokenizer tokenizer;
    EXPECT_FALSE(tokenizer.Load(directory.string()).ok());
    auto duplicate_language = Fixture();
    duplicate_language[101] = 2;
    duplicate_language.insert(119, duplicate_language.substr(105, 14));
    Write(duplicate_language);
    EXPECT_FALSE(tokenizer.Load(directory.string()).ok());
    std::ofstream stream(directory / "whisper.resources", std::ios::binary);
    stream.seekp(64 * 1024 * 1024);
    stream.put('x');
    stream.close();
    EXPECT_FALSE(tokenizer.Load(directory.string()).ok());
}
}  // namespace
