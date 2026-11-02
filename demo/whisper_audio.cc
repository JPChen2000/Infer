// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include "demo/whisper_audio.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <utility>

namespace feather::demo {
namespace {
constexpr int kSamples = 480000;
constexpr int kFft = 400;
constexpr int kHop = 160;
constexpr int kFrames = 3000;
constexpr double kPi = 3.1415926535897932384626433832795;
using Complex = std::complex<double>;
Status Invalid(const std::string& message) {
    return Status::Error(StatusCode::kInvalidArgument, "Whisper audio: " + message);
}
uint16_t U16(const uint8_t* p) { return uint16_t(p[0]) | (uint16_t(p[1]) << 8); }
uint32_t U32(const uint8_t* p) { return uint32_t(U16(p)) | (uint32_t(U16(p + 2)) << 16); }
bool Read(std::ifstream& input, uint8_t* bytes, size_t count) {
    return bool(input.read(reinterpret_cast<char*>(bytes), static_cast<std::streamsize>(count)));
}
bool Is(const uint8_t* bytes, const char* tag) { return std::memcmp(bytes, tag, 4) == 0; }

const std::array<Complex, kFft>& Roots() {
    static const auto roots = [] {
        std::array<Complex, kFft> values{};
        for (int i = 0; i < kFft; ++i) {
            double phase = -2 * kPi * i / kFft;
            values[i] = Complex(std::cos(phase), std::sin(phase));
        }
        return values;
    }();
    return roots;
}
// Cooley-Tukey, factored as 4 x 4 x 5 x 5. The fixed radices keep the
// 400-point transform O(N log N), without an external FFT dependency.
template <int N>
void Fft(const double* input, int stride, Complex* output, const std::array<Complex, kFft>& roots) {
    if constexpr (N == 1) {
        output[0] = *input;
    } else {
        constexpr int radix = N % 4 == 0 ? 4 : 5;
        constexpr int width = N / radix;
        std::array<Complex, N> partial{};
        for (int p = 0; p < radix; ++p)
            Fft<width>(input + p * stride, stride * radix, partial.data() + p * width, roots);
        for (int k = 0; k < width; ++k) {
            for (int j = 0; j < radix; ++j) {
                Complex sum{};
                for (int p = 0; p < radix; ++p) {
                    sum += partial[p * width + k] * roots[(p * (k + j * width) * (kFft / N)) % kFft];
                }
                output[k + j * width] = sum;
            }
        }
    }
}

double HzToMel(double hz) { return hz < 1000 ? hz * 3 / 200 : 15 + std::log(hz / 1000) / (std::log(6.4) / 27); }
double MelToHz(double mel) { return mel < 15 ? mel * 200 / 3 : 1000 * std::exp((mel - 15) * (std::log(6.4) / 27)); }
struct MelWeight {
    int frequency;
    double weight;
};
std::vector<std::vector<MelWeight>> MelFilters(int bins) {
    std::vector<double> edges(bins + 2);
    for (int i = 0; i < bins + 2; ++i) edges[i] = MelToHz(HzToMel(8000) * i / (bins + 1));
    std::vector<std::vector<MelWeight>> filters(bins);
    for (int m = 0; m < bins; ++m) {
        double norm = 2 / (edges[m + 2] - edges[m]);
        for (int f = 0; f <= kFft / 2; ++f) {
            double hz = f * 16000.0 / kFft;
            double weight = std::max(0.0, std::min((hz - edges[m]) / (edges[m + 1] - edges[m]),
                                                   (edges[m + 2] - hz) / (edges[m + 2] - edges[m + 1])));
            if (weight > 0) filters[m].push_back({f, weight * norm});
        }
    }
    return filters;
}
}  // namespace

Status ReadWhisperWav(const std::string& path, std::vector<float>* samples) {
    if (!samples) return Invalid("null sample output");
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input) return Status::Error(StatusCode::kNotFound, "Whisper audio: cannot open " + path);
    const auto end = input.tellg();
    if (end < 12) return Invalid("truncated RIFF header");
    const uint64_t file_size = static_cast<uint64_t>(end);
    input.seekg(0);
    std::array<uint8_t, 12> header{};
    if (!Read(input, header.data(), header.size()) || !Is(header.data(), "RIFF") || !Is(header.data() + 8, "WAVE")) {
        return Invalid("expected little-endian RIFF/WAVE");
    }
    if (uint64_t(U32(header.data() + 4)) + 8 != file_size) return Invalid("RIFF size does not match file size");
    bool have_format = false, have_data = false;
    uint16_t encoding = 0, bits = 0, alignment = 0;
    uint64_t data_offset = 0;
    uint32_t data_size = 0;
    for (uint64_t offset = 12; offset < file_size;) {
        if (file_size - offset < 8) return Invalid("truncated chunk header");
        std::array<uint8_t, 8> chunk{};
        if (!Read(input, chunk.data(), chunk.size())) return Invalid("cannot read chunk header");
        uint32_t length = U32(chunk.data() + 4);
        const uint64_t next = offset + 8 + uint64_t(length) + (length & 1u);
        if (next > file_size) return Invalid("chunk extends beyond RIFF boundary");
        if (Is(chunk.data(), "fmt ")) {
            if (have_format || length < 16 || length == 17) return Invalid("invalid or duplicate format chunk");
            std::array<uint8_t, 18> format{};
            if (!Read(input, format.data(), length == 16 ? 16 : 18)) return Invalid("truncated format chunk");
            if (length > 16 && uint32_t(U16(format.data() + 16)) + 18 != length)
                return Invalid("invalid format extension size");
            encoding = U16(format.data());
            bits = U16(format.data() + 14);
            alignment = U16(format.data() + 12);
            if ((encoding != 1 || bits != 16) && (encoding != 3 || bits != 32)) {
                return Status::Error(StatusCode::kUnsupported,
                                     "Whisper audio: only PCM16 and IEEE float32 WAV are supported");
            }
            if (U16(format.data() + 2) != 1 || U32(format.data() + 4) != 16000)
                return Invalid("WAV must be mono at 16000 Hz");
            if (alignment != bits / 8 || U32(format.data() + 8) != 16000u * alignment)
                return Invalid("inconsistent WAV block alignment or byte rate");
            have_format = true;
        } else if (Is(chunk.data(), "data")) {
            if (have_data) return Invalid("duplicate data chunk");
            data_offset = offset + 8;
            data_size = length;
            have_data = true;
        }
        input.seekg(static_cast<std::streamoff>(next));
        if (!input) return Invalid("cannot seek to next WAV chunk");
        offset = next;
    }
    if (!have_format || !have_data) return Invalid("missing format or data chunk");
    if (data_size == 0 || data_size % alignment != 0) return Invalid("empty or misaligned WAV data");
    const size_t count = data_size / alignment;
    if (count > kSamples) return Invalid("audio exceeds 30 seconds");
    std::vector<uint8_t> data(data_size);
    input.seekg(static_cast<std::streamoff>(data_offset));
    if (!Read(input, data.data(), data.size())) return Invalid("truncated WAV data");
    std::vector<float> result(count);
    for (size_t i = 0; i < count; ++i) {
        const uint8_t* bytes = data.data() + i * alignment;
        if (encoding == 1) {
            const uint16_t word = U16(bytes);
            const int32_t value = word < 32768 ? int32_t(word) : int32_t(word) - 65536;
            result[i] = static_cast<float>(value) / 32768.0f;
        } else {
            uint32_t word = U32(bytes);
            std::memcpy(&result[i], &word, sizeof(float));
            if (!std::isfinite(result[i])) return Invalid("nonfinite float WAV sample");
        }
    }
    samples->swap(result);
    return Status::Ok();
}

Status WhisperLogMel(const std::vector<float>& samples, int mel_bins, std::vector<float>* features) {
    if (!features) return Invalid("null feature output");
    if (mel_bins != 80 && mel_bins != 128) return Invalid("Mel bins must be 80 or 128");
    if (samples.empty() || samples.size() > kSamples) return Invalid("audio must contain 1 to 480000 samples");
    for (float sample : samples)
        if (!std::isfinite(sample)) return Invalid("nonfinite audio sample");
    const auto filters = MelFilters(mel_bins);
    const auto& roots = Roots();
    std::array<double, kFft> window{};
    for (int i = 0; i < kFft; ++i) window[i] = 0.5 - 0.5 * std::cos(2 * kPi * i / kFft);
    std::vector<float> result(mel_bins * kFrames);
    float maximum = -std::numeric_limits<float>::infinity();
    for (int frame = 0; frame < kFrames; ++frame) {
        std::array<double, kFft> signal{};
        bool nonzero = false;
        for (int i = 0; i < kFft; ++i) {
            // Pad to 30 seconds first, then use the centered STFT reflect boundary.
            int index = frame * kHop + i - kFft / 2;
            if (index < 0) index = -index;
            if (index >= kSamples) index = 2 * kSamples - 2 - index;
            double value = static_cast<size_t>(index) < samples.size() ? samples[index] : 0;
            signal[i] = value * window[i];
            nonzero = nonzero || signal[i] != 0;
        }
        std::array<Complex, kFft> spectrum{};
        std::array<double, kFft / 2 + 1> power{};
        if (nonzero) {
            Fft<kFft>(signal.data(), 1, spectrum.data(), roots);
            for (int i = 0; i <= kFft / 2; ++i) power[i] = std::norm(spectrum[i]);
        }
        for (int m = 0; m < mel_bins; ++m) {
            double energy = 0;
            for (const auto& filter : filters[m]) energy += power[filter.frequency] * filter.weight;
            float value = static_cast<float>(std::log10(std::max(energy, 1e-10)));
            result[m * kFrames + frame] = value;
            maximum = std::max(maximum, value);
        }
    }
    for (float& value : result) value = (std::max(value, maximum - 8.0f) + 4.0f) / 4.0f;
    features->swap(result);
    return Status::Ok();
}
}  // namespace feather::demo
