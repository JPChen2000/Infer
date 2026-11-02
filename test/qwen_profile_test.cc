#include <gtest/gtest.h>

#include <sstream>

#include "demo/qwen_profile.h"

namespace feather { namespace demo { namespace {

TEST(qwen_profile_test, AttributesOperatorsFromOutputsBeforeResidualInputs) {
    RuntimeGraph graph;
    graph.SetProfilingEnabled(true);
    RuntimeNode node;
    node.name = "add_7";
    node.op_type = "Add";
    node.inputs = {"layer_1_residual", "weight_model_layers_2_norm"};
    node.outputs = {"layer_2_residual"};
    graph.AddNode(std::move(node));
    graph.RecordNodeProfile("add_7", "Add", 1.0);
    graph.RecordNodeProfile("add_7", "Add", 3.0);
    const auto records = CollectQwenRuntimeProfile(graph, 8, 64);
    ASSERT_EQ(records.size(), 1u);
    EXPECT_EQ(records[0].layer, 2);
    EXPECT_EQ(records[0].sequence_length, 8);
    EXPECT_EQ(records[0].context_size, 64);
    EXPECT_EQ(records[0].timing.call_count, 2);
    EXPECT_DOUBLE_EQ(records[0].timing.avg_ms, 2.0);
}

TEST(qwen_profile_test, RecognizesCheckpointAndStateNamesAndKeepsUnscopedHead) {
    RuntimeGraph graph;
    graph.SetProfilingEnabled(true);
    for (const auto& output : {"model.language_model.layers.12.output", "next_recurrent_state_3", "logits"}) {
        RuntimeNode node;
        node.name = output;
        node.op_type = "Identity";
        node.inputs = {"layer_23_hidden"};
        node.outputs = {output};
        graph.AddNode(std::move(node));
        graph.RecordNodeProfile(output, "Identity", 0.5);
    }
    const auto records = CollectQwenRuntimeProfile(graph, 1, 64);
    ASSERT_EQ(records.size(), 3u);
    EXPECT_EQ(records[0].layer, 12);
    EXPECT_EQ(records[1].layer, 3);
    EXPECT_EQ(records[2].layer, -1);
}

TEST(qwen_profile_test, RecognizesLegacyCacheOutputsAndWeightOnlyLayerScope) {
    RuntimeGraph graph;
    graph.SetProfilingEnabled(true);
    for (const auto& output : {"next_k_cache_7", "next_v_cache_11", "unnamed_activation"}) {
        RuntimeNode node;
        node.name = output;
        node.op_type = "Identity";
        node.inputs = {"weight_model_language_model_layers_13_norm_weight"};
        node.outputs = {output};
        graph.AddNode(std::move(node));
        graph.RecordNodeProfile(output, "Identity", 0.5);
    }
    const auto records = CollectQwenRuntimeProfile(graph, 1, 64);
    ASSERT_EQ(records.size(), 3u);
    EXPECT_EQ(records[0].layer, 7);
    EXPECT_EQ(records[1].layer, 11);
    EXPECT_EQ(records[2].layer, 13);
}

TEST(qwen_profile_test, ReportIncludesEveryOperatorInNumericLayerOrderAndRestoresStream) {
    std::vector<QwenProfileRecord> records;
    for (int layer : {10, 2}) {
        for (int i = 0; i < 32; ++i) {
            RuntimeProfileSummary timing;
            timing.node_name = "node_" + std::to_string(layer) + "_" + std::to_string(i);
            timing.op_type = "Add";
            timing.call_count = 2;
            timing.total_ms = 4.0;
            timing.avg_ms = 2.0;
            timing.min_ms = 1.0;
            timing.max_ms = 3.0;
            records.push_back({timing, layer, 1, 64});
        }
    }
    std::ostringstream output;
    const auto flags = output.flags();
    const auto precision = output.precision();
    WriteQwenRuntimeProfile(output, records);
    const auto text = output.str();
    EXPECT_LT(text.find("layer=layer_2 "), text.find("layer=layer_10 "));
    EXPECT_NE(text.find("nodes=64 calls=128 total_ms=256.000000"), std::string::npos);
    EXPECT_NE(text.find("node=node_2_31 op=Add sequence=1 context=64 calls=2 total_ms=4.000000 avg_ms=2.000000 min_ms=1.000000 max_ms=3.000000"), std::string::npos);
    EXPECT_EQ(output.flags(), flags);
    EXPECT_EQ(output.precision(), precision);
}

} } }
