// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include "demo/qwen_profile.h"

#include <charconv>
#include <iomanip>
#include <map>
#include <ostream>
#include <regex>

namespace feather { namespace demo {
namespace {
int LayerFromName(const std::string& name) {
    static const std::regex pattern(
        R"((?:^|[._/])(?:layer_|layers[._]|(?:next_)?(?:(?:conv|recurrent)_state_|[kv]_cache_))([0-9]+)(?:[._/]|$))");
    std::smatch match;
    if (!std::regex_search(name, match, pattern)) return -1;
    const std::string digits = match[1].str();
    int layer = -1;
    if (std::from_chars(digits.data(), digits.data() + digits.size(), layer).ec != std::errc{}) return -1;
    return layer;
}

int NodeLayer(const RuntimeNode& node) {
    // Outputs identify the current block even when residual inputs belong to
    // the preceding block. Do not attribute an unscoped output head to its
    // last-layer activation input.
    for (const auto& name : node.outputs) {
        const int layer = LayerFromName(name);
        if (layer >= 0) return layer;
    }
    const int named_layer = LayerFromName(node.name);
    if (named_layer >= 0) return named_layer;
    for (const auto& name : node.inputs) {
        if (name.compare(0, 7, "weight_") != 0 && name.find("_state_") == std::string::npos &&
            name.find("_cache_") == std::string::npos) continue;
        const int layer = LayerFromName(name);
        if (layer >= 0) return layer;
    }
    return -1;
}
}  // namespace

std::vector<QwenProfileRecord> CollectQwenRuntimeProfile(
    const RuntimeGraph& graph, int64_t sequence_length, int64_t context_size) {
    std::vector<QwenProfileRecord> records;
    records.reserve(graph.ProfileSummaries().size());
    for (const auto& timing : graph.ProfileSummaries()) {
        const auto* node = graph.GetNode(timing.node_name);
        records.push_back({timing, node ? NodeLayer(*node) : LayerFromName(timing.node_name),
                           sequence_length, context_size});
    }
    return records;
}

void WriteQwenRuntimeProfile(std::ostream& output, const std::vector<QwenProfileRecord>& records) {
    const auto flags = output.flags();
    const auto precision = output.precision();
    output << std::fixed << std::setprecision(6);
    std::map<int, std::vector<const QwenProfileRecord*>> layers;
    double total_ms = 0;
    int64_t calls = 0;
    for (const auto& record : records) {
        layers[record.layer].push_back(&record);
        calls += record.timing.call_count;
        total_ms += record.timing.total_ms;
    }
    output << "[debug] operator_time_report nodes=" << records.size()
           << " calls=" << calls << " total_ms=" << total_ms << '\n';
    for (const auto& layer : layers) {
        double layer_ms = 0;
        for (const auto* record : layer.second) layer_ms += record->timing.total_ms;
        const std::string label = layer.first < 0 ? "unscoped" : "layer_" + std::to_string(layer.first);
        output << "[debug] layer=" << label << " nodes=" << layer.second.size()
               << " total_ms=" << layer_ms
               << " percent=" << (total_ms > 0 ? 100.0 * layer_ms / total_ms : 0.0) << '\n';
        for (const auto* record : layer.second) {
            const auto& timing = record->timing;
            output << "[debug]   node=" << timing.node_name << " op=" << timing.op_type
                   << " sequence=" << record->sequence_length << " context=" << record->context_size
                   << " calls=" << timing.call_count << " total_ms=" << timing.total_ms
                   << " avg_ms=" << timing.avg_ms << " min_ms=" << timing.min_ms
                   << " max_ms=" << timing.max_ms << '\n';
        }
    }
    output.flags(flags);
    output.precision(precision);
}

} }  // namespace feather::demo
