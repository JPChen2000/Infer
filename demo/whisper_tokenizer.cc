// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0

#include "demo/whisper_tokenizer.h"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <utility>

namespace feather::demo {
namespace {
constexpr size_t kMaxFile = 64 * 1024 * 1024;
constexpr uint32_t kMaxDimension = 1000000;

Status Invalid(const std::string& reason) {
    return Status::Error(StatusCode::kInvalidArgument, "Whisper resources: " + reason);
}

class Reader {
   public:
    explicit Reader(const std::string& data) : data_(data) {}
    bool Unsigned(int bytes, uint64_t* value) {
        if (static_cast<size_t>(bytes) > data_.size() - position_) return false;
        *value = 0;
        for (int i = 0; i < bytes; ++i)
            *value |= static_cast<uint64_t>(static_cast<unsigned char>(data_[position_++])) << (8 * i);
        return true;
    }
    bool U32(uint32_t* value) {
        uint64_t raw;
        if (!Unsigned(4, &raw)) return false;
        *value = static_cast<uint32_t>(raw);
        return true;
    }
    bool I64(int64_t* value) {
        uint64_t raw;
        if (!Unsigned(8, &raw)) return false;
        std::memcpy(value, &raw, sizeof(raw));
        return true;
    }
    bool String(uint32_t max_length, std::string* value) {
        uint32_t length;
        if (!U32(&length) || length > max_length || length > data_.size() - position_) return false;
        value->assign(data_, position_, length);
        position_ += length;
        return true;
    }
    bool SkipMagic() {
        if (data_.compare(0, 8, "FWHSP001") != 0) return false;
        position_ = 8;
        return true;
    }
    size_t remaining() const { return data_.size() - position_; }
   private:
    const std::string& data_;
    size_t position_{};
};

bool IsToken(int64_t token, int vocab) { return token >= 0 && token < vocab; }

bool ReadTokenList(Reader* reader, int vocab, std::vector<int64_t>* values) {
    uint32_t count;
    if (!reader->U32(&count) || count > static_cast<uint32_t>(vocab) ||
        count > reader->remaining() / 8) return false;
    std::set<int64_t> seen;
    for (uint32_t i = 0; i < count; ++i) {
        int64_t value;
        if (!reader->I64(&value) || !IsToken(value, vocab) || !seen.insert(value).second) return false;
        values->push_back(value);
    }
    return true;
}

// Match Python/HF UTF-8 errors="replace" on the complete byte stream. Consume
// each maximal valid prefix of an incomplete/invalid sequence as one error;
// leave the first invalid continuation byte for the next iteration.
std::string ReplaceInvalidUtf8(const std::string& bytes) {
    std::string text;
    text.reserve(bytes.size());
    for (size_t offset = 0; offset < bytes.size();) {
        const auto lead = static_cast<unsigned char>(bytes[offset]);
        if (lead < 0x80) {
            text.push_back(bytes[offset++]);
            continue;
        }
        size_t length = 0;
        unsigned char second_min = 0x80, second_max = 0xbf;
        if (lead >= 0xc2 && lead <= 0xdf) length = 2;
        else if (lead >= 0xe0 && lead <= 0xef) {
            length = 3;
            if (lead == 0xe0) second_min = 0xa0;  // no overlong encodings
            if (lead == 0xed) second_max = 0x9f;  // no UTF-16 surrogates
        } else if (lead >= 0xf0 && lead <= 0xf4) {
            length = 4;
            if (lead == 0xf0) second_min = 0x90;
            if (lead == 0xf4) second_max = 0x8f;  // <= U+10FFFF
        }
        size_t consumed = 1;
        while (consumed < length && consumed < bytes.size() - offset) {
            const auto next = static_cast<unsigned char>(bytes[offset + consumed]);
            const unsigned char lower = consumed == 1 ? second_min : 0x80;
            const unsigned char upper = consumed == 1 ? second_max : 0xbf;
            if (next < lower || next > upper) break;
            ++consumed;
        }
        if (length && consumed == length) text.append(bytes, offset, length);
        else text += "\xef\xbf\xbd";
        offset += consumed;
    }
    return text;
}
}  // namespace

Status WhisperTokenizer::Load(const std::string& model_dir) {
    const auto path = std::filesystem::path(model_dir) / "whisper.resources";
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) return Status::Error(StatusCode::kNotFound, "Cannot open " + path.string());
    const auto size = stream.tellg();
    if (size < 0 || size > static_cast<std::streamoff>(kMaxFile)) return Invalid("invalid file size");
    std::string data(static_cast<size_t>(size), '\0');
    stream.seekg(0);
    if (!stream.read(data.data(), static_cast<std::streamsize>(data.size()))) return Invalid("file read failed");
    Reader reader(data);
    if (!reader.SkipMagic()) return Invalid("bad magic/version");
    WhisperConfig config;
    for (int* dimension : {&config.mel_bins, &config.audio_positions, &config.d_model,
                           &config.decoder_layers, &config.decoder_heads, &config.vocab_size,
                           &config.max_target_positions}) {
        uint32_t value;
        if (!reader.U32(&value) || value == 0 || value > kMaxDimension) return Invalid("invalid dimension");
        *dimension = static_cast<int>(value);
    }
    if ((config.mel_bins != 80 && config.mel_bins != 128) || config.d_model % config.decoder_heads)
        return Invalid("unsupported Mel count or incompatible head dimension");
    std::set<int64_t> controls;
    for (int64_t* token : {&config.decoder_start_token_id, &config.eos_token_id,
                          &config.transcribe_token_id, &config.no_timestamps_token_id,
                          &config.no_speech_token_id}) {
        if (!reader.I64(token)) return Invalid("truncated control IDs");
        if (token == &config.no_speech_token_id && *token == -1) continue;
        if (!IsToken(*token, config.vocab_size) || !controls.insert(*token).second)
            return Invalid("invalid or duplicate control ID");
    }
    uint64_t multilingual;
    if (!reader.Unsigned(1, &multilingual) || multilingual > 1) return Invalid("invalid multilingual flag");
    config.multilingual = multilingual != 0;
    if (!ReadTokenList(&reader, config.vocab_size, &config.suppress_tokens) ||
        !ReadTokenList(&reader, config.vocab_size, &config.begin_suppress_tokens))
        return Invalid("invalid suppression list");
    uint32_t language_count;
    if (!reader.U32(&language_count) || language_count > 256 ||
        (config.multilingual && language_count == 0)) return Invalid("invalid language count");
    std::set<int64_t> language_ids;
    for (uint32_t i = 0; i < language_count; ++i) {
        std::string code;
        int64_t token;
        if (!reader.String(16, &code) || code.size() < 2 || !reader.I64(&token))
            return Invalid("invalid language entry");
        for (char c : code) if (c < 'a' || c > 'z') return Invalid("invalid language code");
        if (!IsToken(token, config.vocab_size) || controls.count(token) ||
            !language_ids.insert(token).second || !config.language_tokens.emplace(code, token).second)
            return Invalid("invalid or duplicate language token");
    }
    uint32_t token_count;
    if (!reader.U32(&token_count) || token_count != static_cast<uint32_t>(config.vocab_size) ||
        token_count > reader.remaining() / 5) return Invalid("invalid vocabulary size");
    std::vector<std::string> pieces(token_count);
    std::vector<uint8_t> special(token_count);
    for (uint32_t i = 0; i < token_count; ++i) {
        uint64_t flag;
        if (!reader.Unsigned(1, &flag) || flag > 1 || !reader.String(65536, &pieces[i]))
            return Invalid("invalid token entry");
        special[i] = static_cast<uint8_t>(flag);
    }
    if (reader.remaining() != 0) return Invalid("trailing data");
    for (auto token : controls) if (!special[token]) return Invalid("control token is not special");
    for (auto token : language_ids) if (!special[token]) return Invalid("language token is not special");
    config_ = std::move(config);
    pieces_ = std::move(pieces);
    special_ = std::move(special);
    return Status::Ok();
}

Status WhisperTokenizer::Decode(const std::vector<int64_t>& tokens, std::string* text) const {
    if (!text) return Invalid("null text output");
    if (pieces_.empty()) return Invalid("tokenizer not loaded");
    size_t length = 0;
    for (int64_t token : tokens) {
        if (!IsToken(token, config_.vocab_size)) return Invalid("decode token out of range");
        if (!special_[token]) {
            if (pieces_[token].size() > text->max_size() - length) return Invalid("decoded text too large");
            length += pieces_[token].size();
        }
    }
    std::string result;
    result.reserve(length);
    for (int64_t token : tokens) if (!special_[token]) result += pieces_[token];
    *text = ReplaceInvalidUtf8(result);
    return Status::Ok();
}
}  // namespace feather::demo
