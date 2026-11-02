// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#ifndef FEATHER_QUANT_BLOCK_QUANTIZATION_H
#define FEATHER_QUANT_BLOCK_QUANTIZATION_H

#include <cstddef>
#include <cstdint>
#include <limits>

namespace feather::quant {

enum class BlockQuantFormat : int32_t { kQ8_0 = 0, kQ4_K = 1 };

constexpr size_t Q8_0BlockElements = 32;
constexpr size_t Q8_0BlockBytes = 34;
constexpr size_t Q4_KBlockElements = 256;
constexpr size_t Q4_KBlockBytes = 144;

inline size_t Q8_0RowBytes(size_t k) {
    return k % Q8_0BlockElements == 0 && k / Q8_0BlockElements <= std::numeric_limits<size_t>::max() / Q8_0BlockBytes
        ? (k / Q8_0BlockElements) * Q8_0BlockBytes : 0;
}
inline size_t Q4_KRowBytes(size_t k) {
    return k % Q4_KBlockElements == 0 && k / Q4_KBlockElements <= std::numeric_limits<size_t>::max() / Q4_KBlockBytes
        ? (k / Q4_KBlockElements) * Q4_KBlockBytes : 0;
}

inline size_t BlockQuantizedRowBytes(BlockQuantFormat format, size_t k) {
    switch (format) {
        case BlockQuantFormat::kQ8_0: return Q8_0RowBytes(k);
        case BlockQuantFormat::kQ4_K: return Q4_KRowBytes(k);
    }
    return 0;
}

bool EncodeQ8_0(const float* source, size_t k, uint8_t* destination, size_t destination_bytes);
bool DecodeQ8_0(const uint8_t* source, size_t source_bytes, size_t k, float* destination);
bool EncodeQ4_K(const float* source, size_t k, uint8_t* destination, size_t destination_bytes);
bool DecodeQ4_K(const uint8_t* source, size_t source_bytes, size_t k, float* destination);

}  // namespace feather::quant
#endif  // FEATHER_QUANT_BLOCK_QUANTIZATION_H
