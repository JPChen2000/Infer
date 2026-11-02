// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#ifndef FEATHER_DEMO_QWEN_PROFILE_H
#define FEATHER_DEMO_QWEN_PROFILE_H

#include <iosfwd>
#include "core/graph.h"

namespace feather { namespace demo {

struct QwenProfileRecord {
    RuntimeProfileSummary timing;
    int layer{-1};  // -1: embedding, output head, or no explicit layer scope.
    int64_t sequence_length{1};
    int64_t context_size{0};
};

std::vector<QwenProfileRecord> CollectQwenRuntimeProfile(
    const RuntimeGraph& graph, int64_t sequence_length, int64_t context_size);
void WriteQwenRuntimeProfile(std::ostream& output, const std::vector<QwenProfileRecord>& records);

} }  // namespace feather::demo
#endif
