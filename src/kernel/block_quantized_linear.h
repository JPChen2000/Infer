// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#ifndef FEATHER_KERNEL_BLOCK_QUANTIZED_LINEAR_H
#define FEATHER_KERNEL_BLOCK_QUANTIZED_LINEAR_H
#include "core/kernel.h"
#include "src/operator/params.h"
namespace feather::kernel {
std::unique_ptr<KernelBase> CreateBlockQuantizedLinearCommonKernel(DataType activation_type);
void EnsureBlockQuantizedLinearKernelsRegistered();
}
#endif
