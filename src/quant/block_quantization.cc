// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include "src/quant/block_quantization.h"

#include <algorithm>
#include <cmath>
#include <limits>

#include "util/fp16.h"

namespace feather::quant {
namespace {

uint16_t Half(float value) { return FloatToHalf(value); }
float Float(uint16_t value) { return HalfToFloat(value); }

bool Valid(const float* source, size_t k, const uint8_t* destination, size_t bytes, size_t row_bytes) {
    return source != nullptr && destination != nullptr && k != 0 && row_bytes != 0 && bytes == row_bytes;
}

void Store16(uint8_t* p, uint16_t value) { p[0] = value & 255; p[1] = value >> 8; }
uint16_t Load16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (static_cast<uint16_t>(p[1]) << 8));
}

uint8_t RoundClamp(float value, float low, float high) {
    return static_cast<uint8_t>(std::max(low, std::min(high, std::round(value))));
}

void GetQ4KScaleMin(size_t index, const uint8_t* scales, uint8_t* scale, uint8_t* minimum) {
    if (index < 4) {
        *scale = scales[index] & 63;
        *minimum = scales[index + 4] & 63;
    } else {
        *scale = (scales[index + 4] & 0x0f) | ((scales[index - 4] >> 6) << 4);
        *minimum = (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4);
    }
}

}  // namespace

bool EncodeQ8_0(const float* source, size_t k, uint8_t* destination, size_t destination_bytes) {
    const size_t row_bytes = Q8_0RowBytes(k);
    if (!Valid(source, k, destination, destination_bytes, row_bytes)) return false;
    for (size_t block = 0; block < k / Q8_0BlockElements; ++block) {
        const float* values = source + block * Q8_0BlockElements;
        float amax = 0.0f;
        for (size_t i = 0; i < Q8_0BlockElements; ++i) {
            if (!std::isfinite(values[i])) return false;
            amax = std::max(amax, std::abs(values[i]));
        }
        const float scale = amax / 127.0f;
        if (!std::isfinite(Float(Half(scale)))) return false;
        uint8_t* out = destination + block * Q8_0BlockBytes;
        Store16(out, Half(scale));
        for (size_t i = 0; i < Q8_0BlockElements; ++i) {
            const float q = scale == 0.0f ? 0.0f : values[i] / scale;
            out[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(std::max(-128.0f, std::min(127.0f, std::round(q)))));
        }
    }
    return true;
}

bool DecodeQ8_0(const uint8_t* source, size_t source_bytes, size_t k, float* destination) {
    const size_t row_bytes = Q8_0RowBytes(k);
    if (source == nullptr || destination == nullptr || row_bytes == 0 || source_bytes != row_bytes) return false;
    for (size_t block = 0; block < k / Q8_0BlockElements; ++block) {
        const uint8_t* in = source + block * Q8_0BlockBytes;
        const float scale = Float(Load16(in));
        if (!std::isfinite(scale) || scale < 0.0f) return false;
        for (size_t i = 0; i < Q8_0BlockElements; ++i) {
            destination[block * Q8_0BlockElements + i] = scale * static_cast<float>(static_cast<int8_t>(in[2 + i]));
        }
    }
    return true;
}

bool EncodeQ4_K(const float* source, size_t k, uint8_t* destination, size_t destination_bytes) {
    const size_t row_bytes = Q4_KRowBytes(k);
    if (!Valid(source, k, destination, destination_bytes, row_bytes)) return false;
    for (size_t block = 0; block < k / Q4_KBlockElements; ++block) {
        const float* values = source + block * Q4_KBlockElements;
        uint8_t* out = destination + block * Q4_KBlockBytes;
        std::fill(out, out + Q4_KBlockBytes, 0);
        float scales[8]{};
        float mins[8]{};
        float max_scale = 0.0f;
        float max_min = 0.0f;
        for (size_t group = 0; group < 8; ++group) {
            float lo = std::numeric_limits<float>::infinity();
            float hi = -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < 32; ++i) {
                const float value = values[group * 32 + i];
                if (!std::isfinite(value)) return false;
                lo = std::min(lo, value); hi = std::max(hi, value);
            }
            // Q4_K stores a non-negative minimum term.  For an all-positive
            // sub-block the representable interval starts at zero, so the
            // scale must cover [0, hi] rather than the raw [lo, hi] range.
            mins[group] = std::max(0.0f, -lo);
            scales[group] = (hi + mins[group]) / 15.0f;
            max_scale = std::max(max_scale, scales[group]);
            max_min = std::max(max_min, mins[group]);
        }
        const float scale_factor = max_scale / 63.0f;
        const float min_factor = max_min / 63.0f;
        if (!std::isfinite(Float(Half(scale_factor))) || !std::isfinite(Float(Half(min_factor)))) return false;
        uint8_t* packed_scales = out + 4;
        for (size_t group = 0; group < 8; ++group) {
            const uint8_t qs = RoundClamp(scale_factor == 0.0f ? 0.0f : scales[group] / scale_factor, 0.0f, 63.0f);
            const uint8_t qm = RoundClamp(min_factor == 0.0f ? 0.0f : mins[group] / min_factor, 0.0f, 63.0f);
            if (group < 4) {
                packed_scales[4 + group] = qm;
                packed_scales[group] = qs;
            } else {
                packed_scales[group + 4] = static_cast<uint8_t>((qs & 0x0f) | ((qm & 0x0f) << 4));
                packed_scales[group - 4] |= static_cast<uint8_t>((qs >> 4) << 6);
                packed_scales[group] |= static_cast<uint8_t>((qm >> 4) << 6);
            }
        }
        // GGML Q4_K layout: d, dmin, 12-byte packed scales/mins, then 128 q nibbles.
        Store16(out, Half(scale_factor));
        Store16(out + 2, Half(min_factor));
        uint8_t levels[Q4_KBlockElements]{};
        for (size_t group = 0; group < 8; ++group) {
            uint8_t qs = 0, qm = 0;
            GetQ4KScaleMin(group, out + 4, &qs, &qm);
            const float scale = Float(Load16(out)) * qs;
            const float minimum = Float(Load16(out + 2)) * qm;
            for (size_t i = 0; i < 32; ++i) {
                const float q = scale == 0.0f ? 0.0f : (values[group * 32 + i] + minimum) / scale;
                levels[group * 32 + i] = RoundClamp(q, 0.0f, 15.0f);
            }
        }
        for (size_t i = 0; i < Q4_KBlockElements; i += 64)
            for (size_t j = 0; j < 32; ++j) out[16 + i / 2 + j] = levels[i + j] | (levels[i + j + 32] << 4);
    }
    return true;
}

bool DecodeQ4_K(const uint8_t* source, size_t source_bytes, size_t k, float* destination) {
    const size_t row_bytes = Q4_KRowBytes(k);
    if (source == nullptr || destination == nullptr || row_bytes == 0 || source_bytes != row_bytes) return false;
    for (size_t block = 0; block < k / Q4_KBlockElements; ++block) {
        const uint8_t* in = source + block * Q4_KBlockBytes;
        const float d = Float(Load16(in));
        const float dmin = Float(Load16(in + 2));
        if (!std::isfinite(d) || !std::isfinite(dmin) || d < 0.0f || dmin < 0.0f) return false;
        size_t scale_index = 0;
        for (size_t j = 0; j < 256; j += 64) {
            uint8_t scale = 0, minimum = 0;
            GetQ4KScaleMin(scale_index++, in + 4, &scale, &minimum);
            const float ds = d * scale, dm = dmin * minimum;
            for (size_t i = 0; i < 32; ++i) destination[block * 256 + j + i] = ds * (in[16 + j / 2 + i] & 0x0f) - dm;
            GetQ4KScaleMin(scale_index++, in + 4, &scale, &minimum);
            const float ds2 = d * scale, dm2 = dmin * minimum;
            for (size_t i = 0; i < 32; ++i) destination[block * 256 + j + 32 + i] = ds2 * (in[16 + j / 2 + i] >> 4) - dm2;
        }
    }
    return true;
}

}  // namespace feather::quant
