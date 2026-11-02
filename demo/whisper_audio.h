// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#ifndef FEATHER_DEMO_WHISPER_AUDIO_H
#define FEATHER_DEMO_WHISPER_AUDIO_H
#include <string>
#include <vector>

#include "core/status.h"
namespace feather::demo {
// Read 16 kHz mono PCM16 or IEEE float32 RIFF/WAVE (at most 30 seconds).
// Failures leave samples unchanged.
Status ReadWhisperWav(const std::string& path, std::vector<float>* samples);
// Official Whisper frontend, returning row-major [mel_bins, 3000].
// mel_bins must be 80 or 128. Failures leave features unchanged.
Status WhisperLogMel(const std::vector<float>& samples, int mel_bins, std::vector<float>* features);
}  // namespace feather::demo
#endif  // FEATHER_DEMO_WHISPER_AUDIO_H
