// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include "demo/whisper_audio.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {
using feather::demo::ReadWhisperWav;
using feather::demo::WhisperLogMel;
using Bytes = std::vector<uint8_t>;
void U16(Bytes* b, uint16_t n) {
    b->push_back(n & 255);
    b->push_back(n >> 8);
}
void U32(Bytes* b, uint32_t n) {
    U16(b, n & 65535);
    U16(b, n >> 16);
}
void Set32(Bytes* b, size_t at, uint32_t n) {
    for (int i = 0; i < 4; ++i) (*b)[at + i] = (n >> (8 * i)) & 255;
}
void Chunk(Bytes* b, const std::string& id, const Bytes& body) {
    b->insert(b->end(), id.begin(), id.end());
    U32(b, body.size());
    b->insert(b->end(), body.begin(), body.end());
    if (body.size() % 2) b->push_back(0);
}
Bytes Wav(Bytes data, uint16_t encoding = 1, uint16_t bits = 16, uint16_t channels = 1, uint32_t rate = 16000,
          bool data_first = false) {
    Bytes b{'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E'};
    Bytes fmt;
    U16(&fmt, encoding);
    U16(&fmt, channels);
    U32(&fmt, rate);
    U32(&fmt, rate * channels * bits / 8);
    U16(&fmt, channels * bits / 8);
    U16(&fmt, bits);
    Chunk(&b, "JUNK", Bytes{42});
    if (data_first) Chunk(&b, "data", data);
    Chunk(&b, "fmt ", fmt);
    if (!data_first) Chunk(&b, "data", data);
    Set32(&b, 4, b.size() - 8);
    return b;
}
class WavFile {
   public:
    explicit WavFile(const Bytes& bytes)
        : path_(std::filesystem::temp_directory_path() /
                ("feather_whisper_audio_" +
                 std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".wav")) {
        std::ofstream out(path_, std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    ~WavFile() {
        std::error_code ec;
        std::filesystem::remove(path_, ec);
    }
    std::string path() const { return path_.string(); }

   private:
    std::filesystem::path path_;
};
void Reject(const Bytes& bytes) {
    WavFile file(bytes);
    std::vector<float> output{17.0f, 23.0f};
    EXPECT_FALSE(ReadWhisperWav(file.path(), &output).ok());
    EXPECT_EQ(output, (std::vector<float>{17.0f, 23.0f}));
}
}  // namespace

TEST(WhisperAudio, ReadsPcm16WithOddAncillaryChunkAndDataBeforeFormat) {
    Bytes data;
    for (uint16_t s : {uint16_t(0), uint16_t(32767), uint16_t(32768), uint16_t(65535)}) U16(&data, s);
    WavFile file(Wav(data, 1, 16, 1, 16000, true));
    std::vector<float> output;
    ASSERT_TRUE(ReadWhisperWav(file.path(), &output).ok());
    EXPECT_EQ(output, (std::vector<float>{0.0f, 32767.0f / 32768, -1.0f, -1.0f / 32768}));
}

TEST(WhisperAudio, ReadsFiniteFloat32WithoutClipping) {
    Bytes data;
    for (float s : {-1.25f, 0.0f, 0.5f, 2.0f}) {
        uint32_t word;
        std::memcpy(&word, &s, 4);
        U32(&data, word);
    }
    WavFile file(Wav(data, 3, 32));
    std::vector<float> output;
    ASSERT_TRUE(ReadWhisperWav(file.path(), &output).ok());
    EXPECT_EQ(output, (std::vector<float>{-1.25f, 0.0f, 0.5f, 2.0f}));
}

TEST(WhisperAudio, RejectsUnsupportedOrInconsistentFormatPreservingOutput) {
    Reject(Wav({0, 0}, 1, 16, 2));
    Reject(Wav({0, 0}, 1, 16, 1, 8000));
    Reject(Wav({0, 0}, 6));
    Reject(Wav({0, 0, 0}, 1, 24));
    auto b = Wav({0, 0});
    b[42] = 1;
    Reject(b);  // block alignment
    b = Wav({0, 0});
    b[38] = 1;
    Reject(b);  // byte rate
    Reject(Wav({0}));
    Reject(Wav({}));
}

TEST(WhisperAudio, RejectsMalformedRiffAndChunksPreservingOutput) {
    Reject({});
    auto b = Wav({0, 0});
    b[0] = 'X';
    Reject(b);
    b = Wav({0, 0});
    b[8] = 'X';
    Reject(b);
    b = Wav({0, 0});
    b.pop_back();
    Reject(b);
    b = Wav({0, 0});
    b.push_back(0);
    Reject(b);
    b = Wav({0, 0});
    Set32(&b, 16, UINT32_MAX);
    Reject(b);  // oversized JUNK
    b = Wav({0, 0});
    Chunk(&b, "data", {0, 0});
    Set32(&b, 4, b.size() - 8);
    Reject(b);
    b = Wav({0, 0});
    b[22] = 'n';
    Reject(b);  // missing fmt
    b = Wav({0, 0});
    b[46] = 'n';
    Reject(b);  // missing data
    b = Wav({0, 0});
    b.resize(21);
    Set32(&b, 4, b.size() - 8);
    Reject(b);  // missing odd pad
}

TEST(WhisperAudio, RejectsNonfiniteAndOverlongAudioButAcceptsThirtySeconds) {
    for (uint32_t bits : {uint32_t(0x7f800000), uint32_t(0xff800000), uint32_t(0x7fc00000)}) {
        Bytes data;
        U32(&data, bits);
        Reject(Wav(data, 3, 32));
    }
    Reject(Wav(Bytes(480001 * 2)));
    WavFile file(Wav(Bytes(480000 * 2)));
    std::vector<float> samples;
    ASSERT_TRUE(ReadWhisperWav(file.path(), &samples).ok());
    EXPECT_EQ(samples.size(), 480000u);
}

TEST(WhisperAudio, RejectsMissingPathAndNullOutput) {
    std::vector<float> output{9};
    EXPECT_FALSE(ReadWhisperWav("/no/such/feather-whisper.wav", &output).ok());
    EXPECT_EQ(output, (std::vector<float>{9}));
    WavFile file(Wav({0, 0}));
    EXPECT_FALSE(ReadWhisperWav(file.path(), nullptr).ok());
}

TEST(WhisperAudio, SilenceHasOfficialLogFloorAndShapeForBothMelSizes) {
    for (int bins : {80, 128}) {
        std::vector<float> output{42};
        ASSERT_TRUE(WhisperLogMel({0.0f}, bins, &output).ok());
        ASSERT_EQ(output.size(), static_cast<size_t>(bins * 3000));
        for (float value : output) EXPECT_FLOAT_EQ(value, -1.5f);
    }
}

TEST(WhisperAudio, InvalidFeatureInputsPreserveOutput) {
    std::vector<float> output{17, 23};
    EXPECT_FALSE(WhisperLogMel({}, 80, &output).ok());
    EXPECT_FALSE(WhisperLogMel({0}, 79, &output).ok());
    EXPECT_FALSE(WhisperLogMel({0}, 129, &output).ok());
    EXPECT_FALSE(WhisperLogMel(std::vector<float>(480001), 80, &output).ok());
    EXPECT_FALSE(WhisperLogMel({std::numeric_limits<float>::infinity()}, 80, &output).ok());
    EXPECT_FALSE(WhisperLogMel({std::numeric_limits<float>::quiet_NaN()}, 80, &output).ok());
    EXPECT_FALSE(WhisperLogMel({0}, 80, nullptr).ok());
    EXPECT_EQ(output, (std::vector<float>{17, 23}));
}
