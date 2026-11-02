// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#ifndef FEATHER_KERNEL_X86_BLOCK_QUANTIZED_LINEAR_H
#define FEATHER_KERNEL_X86_BLOCK_QUANTIZED_LINEAR_H

#include "src/kernel/block_quantized_linear.h"

namespace feather::kernel::x86 {

// Internal activation workspace, independent of the on-disk weight ABI.
// Q8_0 scales are rounded to FP16, then held as float in the workspace.
struct Q8ActivationBlock {
    float d;
    int8_t qs[32];
};
struct Q8KActivationBlock {
    float d;
    int8_t qs[256];
    int16_t sums[16];
};

inline size_t BlockQuantizedLinearWorkspaceBytes(quant::BlockQuantFormat format, size_t k) {
    if (!quant::BlockQuantizedRowBytes(format, k)) return 0;
    return format == quant::BlockQuantFormat::kQ8_0
        ? k / 32 * sizeof(Q8ActivationBlock) : k / 256 * sizeof(Q8KActivationBlock);
}

std::unique_ptr<KernelBase> CreateBlockQuantizedLinear(DataType dtype, quant::BlockQuantFormat format);
}  // namespace feather::kernel::x86
#endif
