// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0

#ifndef FEATHER_DEMO_WHISPER_TOKENIZER_H
#define FEATHER_DEMO_WHISPER_TOKENIZER_H

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "core/status.h"

namespace feather::demo {

struct WhisperConfig {
    int mel_bins{}, audio_positions{}, d_model{}, decoder_layers{}, decoder_heads{}, vocab_size{},
        max_target_positions{};
    int64_t decoder_start_token_id{}, eos_token_id{}, transcribe_token_id{}, no_timestamps_token_id{},
        no_speech_token_id{-1};
    bool multilingual{true};
    std::vector<int64_t> suppress_tokens, begin_suppress_tokens;
    std::map<std::string, int64_t> language_tokens;
};

// Reads whisper.resources v1; format and Python writer are documented in
// tools/whisper_resources.py. Decode joins raw pieces before replacing malformed
// UTF-8 like Hugging Face (errors="replace"). Failed operations preserve state/output.
class WhisperTokenizer {
   public:
    Status Load(const std::string& model_dir);
    Status Decode(const std::vector<int64_t>& tokens, std::string* text) const;
    const WhisperConfig& config() const { return config_; }

   private:
    WhisperConfig config_;
    std::vector<std::string> pieces_;
    std::vector<uint8_t> special_;
};

}  // namespace feather::demo

#endif  // FEATHER_DEMO_WHISPER_TOKENIZER_H
