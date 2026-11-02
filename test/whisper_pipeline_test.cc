// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "demo/whisper_runner.h"
#include "model/model_io.h"

namespace {
using feather::DataLayout;
using feather::DataType;
using feather::Tensor;
using feather::demo::WhisperOptions;
using feather::demo::WhisperResult;
using feather::demo::WhisperRunner;
using feather::model::ModelDesc;
using feather::model::NodeDesc;
using feather::model::ValueDesc;
using Weights = std::unordered_map<std::string, std::shared_ptr<Tensor>>;
constexpr int kVocab = 12;
constexpr int64_t kStart = 5, kEn = 6, kZh = 7, kEos = 8, kTask = 9, kNoTime = 10;

ValueDesc Value(const std::string& name, std::vector<int64_t> shape, DataType type = DataType::FP32,
                bool constant = false, DataLayout layout = DataLayout::ND) {
    ValueDesc result;
    result.tensor.name = name;
    result.tensor.dims = std::move(shape);
    result.tensor.data_type = type;
    result.tensor.layout = layout;
    result.constant = constant;
    return result;
}
NodeDesc Node(const std::string& op, std::vector<std::string> inputs, const std::string& output) {
    NodeDesc node;
    node.name = output + "_node";
    node.op_type = op;
    node.inputs = std::move(inputs);
    node.outputs = {output};
    return node;
}
template <class T>
std::shared_ptr<Tensor> Weight(const std::vector<T>& data, const std::vector<int64_t>& shape,
                               DataLayout layout = DataLayout::ND) {
    auto tensor = std::make_shared<Tensor>();
    tensor->Assign<T>(data, shape);
    tensor->set_layout(layout);
    return tensor;
}
void Put(std::string* bytes, uint64_t value, int width) {
    for (int i = 0; i < width; ++i) bytes->push_back(static_cast<char>((value >> (8 * i)) & 255));
}

class WhisperPipeline : public ::testing::Test {
   protected:
    void SetUp() override {
        directory =
            std::filesystem::temp_directory_path() /
            ("feather_whisper_pipeline_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        std::filesystem::create_directories(directory);
        SetTable();
    }
    void TearDown() override {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
    }
    void SetTable() {
        logits.assign(context * kVocab, -100.0f);
        for (int p = 0; p < context; ++p) Set(p, kEos, 10);
        Set(0, kEn, 20);
        Set(0, kZh, 30);
        Set(0, 3, 100);  // auto detection must restrict to language IDs
        if ((multilingual ? 3 : 1) < context) Set(multilingual ? 3 : 1, 0, 20);
    }
    void Set(int position, int token, float score) { logits.at(position * kVocab + token) = score; }
    void Metadata(ModelDesc* model, bool is_encoder) {
        model->name = is_encoder ? "fixture_encoder" : "fixture_decoder";
        model->version = 1;
        model->graph.name = model->name;
        model->metadata["whisper.component"] = std::string(is_encoder ? "encoder" : "decoder");
        const std::vector<std::pair<std::string, int64_t>> values = {
            {"schema", 1},         {"mel_bins", 80},     {"audio_positions", 4}, {"d_model", 4},
            {"decoder_layers", 1}, {"decoder_heads", 1}, {"vocab_size", kVocab}, {"max_target_positions", context}};
        for (const auto& entry : values) model->metadata["whisper." + entry.first] = entry.second;
    }
    void Build() {
        encoder = ModelDesc{};
        decoder = ModelDesc{};
        encoder_weights.clear();
        decoder_weights.clear();
        Metadata(&encoder, true);
        Metadata(&decoder, false);
        encoder.graph.inputs = {"input_features"};
        encoder.graph.outputs = {"encoder_hidden_states", "cross_k.0", "cross_v.0"};
        encoder.graph.values = {Value("input_features", {1, 80, 8}),
                                Value("hidden_weight", {1, 4, 4}, DataType::FP32, true),
                                Value("encoder_hidden_states", {1, 4, 4})};
        encoder_weights["hidden_weight"] = Weight<float>(std::vector<float>(16, 0.5f), {1, 4, 4});
        encoder.graph.nodes = {Node("Identity", {"hidden_weight"}, "encoder_hidden_states")};
        for (const auto* key : {"cross_k.0", "cross_v.0"}) {
            std::string weight = std::string(key) + "_weight";
            encoder.graph.values.push_back(Value(weight, {1, 1, 4, 4}, DataType::FP32, true, cross_layout));
            encoder.graph.values.push_back(Value(key, {1, 1, 4, 4}, DataType::FP32, false, cross_layout));
            encoder_weights[weight] = Weight<float>(std::vector<float>(16, 0.25f), {1, 1, 4, 4}, cross_layout);
            encoder.graph.nodes.push_back(Node("Identity", {weight}, key));
        }
        decoder.graph.inputs = {"input_ids", "position", "cross_k.0", "cross_v.0", "cache_k.0", "cache_v.0"};
        decoder.graph.outputs = {"logits"};
        decoder.graph.values = {Value("input_ids", {1, 1}, DataType::INT64),
                                Value("position", {1}, DataType::INT64),
                                Value("cross_k.0", {1, 1, 4, 4}),
                                Value("cross_v.0", {1, 1, 4, 4}),
                                Value("cache_k.0", {1, 1, context, 4}),
                                Value("cache_v.0", {1, 1, context, 4}),
                                Value("logits", {1, 1, kVocab})};
        if (conditioned_prefix) {
            // Nonfinite rows reject incorrect input tokens even when their logits
            // would otherwise be ignored while consuming the language/task prefix.
            std::vector<float> table(context * kVocab * kVocab, std::numeric_limits<float>::quiet_NaN());
            auto row = [&](int p, int token) {
                std::copy_n(logits.begin() + p * kVocab, kVocab, table.begin() + (p * kVocab + token) * kVocab);
            };
            row(0, kStart);
            if (multilingual) {
                row(1, expected_language);
                row(2, kTask);
                row(3, kNoTime);
                row(4, 0);
            } else {
                row(1, kNoTime);
                row(2, 0);
            }
            decoder.graph.values.push_back(Value("table", {context, kVocab, kVocab}, DataType::FP32, true));
            decoder_weights["table"] = Weight<float>(table, {context, kVocab, kVocab});
            decoder.graph.values.push_back(Value("position_rows", {1, kVocab, kVocab}));
            decoder.graph.values.push_back(Value("token_row", {1, 1, 1, kVocab}));
            decoder.graph.values.push_back(Value("logits_shape", {3}, DataType::INT64, true));
            decoder_weights["logits_shape"] = Weight<int64_t>({1, 1, kVocab}, {3});
            auto positions = Node("Gather", {"table", "position"}, "position_rows");
            positions.attributes["axis"] = int64_t{0};
            decoder.graph.nodes.push_back(positions);
            auto tokens = Node("Gather", {"position_rows", "input_ids"}, "token_row");
            tokens.attributes["axis"] = int64_t{1};
            decoder.graph.nodes.push_back(tokens);
            decoder.graph.nodes.push_back(Node("Reshape", {"token_row", "logits_shape"}, "logits"));
        } else {
            decoder.graph.values.push_back(Value("table", {context, kVocab}, DataType::FP32, true));
            decoder_weights["table"] = Weight<float>(logits, {context, kVocab});
            decoder.graph.values.push_back(Value("row", {1, kVocab}));
            decoder.graph.values.push_back(Value("logits_shape", {3}, DataType::INT64, true));
            decoder_weights["logits_shape"] = Weight<int64_t>({1, 1, kVocab}, {3});
            auto gather = Node("Gather", {"table", "position"}, "row");
            gather.attributes["axis"] = int64_t{0};
            decoder.graph.nodes.push_back(gather);
            decoder.graph.nodes.push_back(Node("Reshape", {"row", "logits_shape"}, "logits"));
        }
    }
    void Write() {
        std::string resources = "FWHSP001";
        for (uint32_t n : {80, 4, 4, 1, 1, kVocab, context}) Put(&resources, n, 4);
        for (int64_t n : {kStart, kEos, kTask, kNoTime, int64_t{11}}) Put(&resources, n, 8);
        Put(&resources, multilingual, 1);
        for (const auto* list : {&suppress, &begin_suppress}) {
            Put(&resources, list->size(), 4);
            for (auto id : *list) Put(&resources, id, 8);
        }
        Put(&resources, multilingual ? 2 : 0, 4);
        if (multilingual) {
            for (const auto& language : {std::make_pair("en", reverse_language_ids ? kZh : kEn),
                                         std::make_pair("zh", reverse_language_ids ? kEn : kZh)}) {
                Put(&resources, 2, 4);
                resources += language.first;
                Put(&resources, language.second, 8);
            }
        }
        Put(&resources, kVocab, 4);
        const std::vector<std::string> pieces = {"A",  "B",  "C",   "wrong", "!",       "start",
                                                 "en", "zh", "eos", "task",  "no_time", "no_speech"};
        for (int i = 0; i < kVocab; ++i) {
            Put(&resources, i >= 5, 1);
            Put(&resources, pieces[i].size(), 4);
            resources += pieces[i];
        }
        std::ofstream out(directory / "whisper.resources", std::ios::binary);
        out.write(resources.data(), resources.size());
        ASSERT_TRUE(out.good());
        out.close();
        feather::model::ModelWriter writer;
        ASSERT_TRUE(writer.Save((directory / "encoder.fth").string(), encoder, encoder_weights));
        ASSERT_TRUE(writer.Save((directory / "decoder.fth").string(), decoder, decoder_weights));
    }
    void Prepare() {
        Build();
        Write();
    }
    void Load(WhisperRunner* runner, const WhisperOptions& options = {}) {
        auto status = runner->Load(directory.string(), options);
        ASSERT_TRUE(status.ok()) << status.message();
    }
    void ExpectPreserved(const WhisperResult& result) {
        EXPECT_EQ(result.text, "previous");
        EXPECT_EQ(result.language, "old");
        EXPECT_EQ(result.tokens, (std::vector<int64_t>{4}));
    }
    std::filesystem::path directory;
    int context{8};
    bool multilingual{true}, conditioned_prefix{false}, reverse_language_ids{false};
    int64_t expected_language{kZh};
    DataLayout cross_layout{DataLayout::ND};
    std::vector<int64_t> suppress, begin_suppress;
    std::vector<float> logits;
    ModelDesc encoder, decoder;
    Weights encoder_weights, decoder_weights;
};

TEST_F(WhisperPipeline, AutoLanguageUsesRestrictedScoresAndExactPrefixOnRepeatedCalls) {
    conditioned_prefix = true;
    Prepare();
    WhisperRunner runner;
    Load(&runner);
    for (int i = 0; i < 3; ++i) {
        WhisperResult result;
        auto status = runner.Transcribe(std::vector<float>(100, 0.1f), &result);
        ASSERT_TRUE(status.ok()) << status.message();
        EXPECT_EQ(result.language, "zh");
        EXPECT_EQ(result.tokens, (std::vector<int64_t>{0}));
        EXPECT_EQ(result.text, "A");
    }
}
TEST_F(WhisperPipeline, AutoLanguageTiesChooseLowestTokenIdRatherThanLanguageName) {
    reverse_language_ids = true;
    Set(0, kEn, 30);
    Set(0, kZh, 30);
    Prepare();
    WhisperRunner runner;
    Load(&runner);
    WhisperResult result;
    auto status = runner.Transcribe(std::vector<float>(100), &result);
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(result.language, "zh");
}
TEST_F(WhisperPipeline, RejectsInvalidBackendEnumBeforeOpeningModelResources) {
    Prepare();
    WhisperRunner runner;
    WhisperOptions options;
    options.backend = static_cast<feather::demo::WhisperBackend>(999);
    EXPECT_FALSE(runner.Load(directory.string(), options).ok());
    auto status = runner.Load((directory / "absent").string(), options);
    EXPECT_FALSE(status.ok());
    EXPECT_NE(status.message().find("backend"), std::string::npos);
}
TEST_F(WhisperPipeline, ExplicitLanguageFeedsRequestedLanguageDespiteAutoScores) {
    conditioned_prefix = true;
    expected_language = kEn;
    Prepare();
    WhisperOptions options;
    options.language = "en";
    WhisperRunner runner;
    Load(&runner, options);
    WhisperResult result;
    auto status = runner.Transcribe(std::vector<float>(100), &result);
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(result.language, "en");
    EXPECT_EQ(result.text, "A");
}
TEST_F(WhisperPipeline, EnglishOnlyUsesStartAndNoTimestampsPrefix) {
    multilingual = false;
    conditioned_prefix = true;
    SetTable();
    Prepare();
    WhisperRunner runner;
    Load(&runner);
    WhisperResult result;
    auto status = runner.Transcribe(std::vector<float>(100), &result);
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(result.language, "en");
    EXPECT_EQ(result.tokens, (std::vector<int64_t>{0}));
}
TEST_F(WhisperPipeline, AppliesAlwaysSuppressionAndBeginSuppressionOnlyOnFirstToken) {
    suppress = {2};
    begin_suppress = {1};
    Set(3, 2, 100);
    Set(3, 1, 90);
    Set(3, 0, 80);
    Set(4, 2, 100);
    Set(4, 1, 90);
    Prepare();
    WhisperRunner runner;
    Load(&runner);
    WhisperResult result;
    auto status = runner.Transcribe(std::vector<float>(100), &result);
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(result.tokens, (std::vector<int64_t>{0, 1}));
    EXPECT_EQ(result.text, "AB");
}
TEST_F(WhisperPipeline, StopsAtEosWithoutAppendingOrDecodingIt) {
    Set(3, kEos, 50);
    Prepare();
    WhisperRunner runner;
    Load(&runner);
    WhisperResult result;
    auto status = runner.Transcribe(std::vector<float>(100), &result);
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_TRUE(result.tokens.empty());
    EXPECT_TRUE(result.text.empty());
}
TEST_F(WhisperPipeline, RespectsMaximumNewTokens) {
    Set(4, 1, 50);
    Set(5, 2, 50);
    Prepare();
    WhisperOptions options;
    options.max_new_tokens = 2;
    WhisperRunner runner;
    Load(&runner, options);
    WhisperResult result;
    auto status = runner.Transcribe(std::vector<float>(100), &result);
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(result.tokens, (std::vector<int64_t>{0, 1}));
}
TEST_F(WhisperPipeline, TotalSequenceLengthNeverExceedsDecoderContext) {
    for (int length : {4, 5, 6}) {
        context = length;
        SetTable();
        for (int p = 3; p < context; ++p) Set(p, 0, 30);
        Prepare();
        WhisperRunner runner;
        Load(&runner);
        WhisperResult result;
        auto status = runner.Transcribe(std::vector<float>(100), &result);
        ASSERT_TRUE(status.ok()) << status.message();
        EXPECT_EQ(result.tokens, std::vector<int64_t>(length - 4, 0)) << "context=" << length;
    }
}
TEST_F(WhisperPipeline, BindsContiguousCrossOutputWithDifferentRuntimeLayout) {
    cross_layout = DataLayout::NCHW;
    Prepare();
    WhisperRunner runner;
    Load(&runner);
    WhisperResult result;
    auto status = runner.Transcribe(std::vector<float>(100), &result);
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(result.text, "A");
}
TEST_F(WhisperPipeline, InvalidAudioAndMissingWavPreserveOutputAndAllowRecovery) {
    Prepare();
    WhisperRunner runner;
    Load(&runner);
    WhisperResult result{"previous", "old", {4}};
    EXPECT_FALSE(runner.Transcribe({}, &result).ok());
    ExpectPreserved(result);
    EXPECT_FALSE(runner.Transcribe({std::numeric_limits<float>::quiet_NaN()}, &result).ok());
    ExpectPreserved(result);
    EXPECT_FALSE(runner.TranscribeWav((directory / "absent.wav").string(), &result).ok());
    ExpectPreserved(result);
    auto status = runner.Transcribe(std::vector<float>(100), &result);
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(result.text, "A");
    EXPECT_TRUE(runner.LastError().empty());
}
TEST_F(WhisperPipeline, NonfiniteDecoderAndAllSuppressedDistributionPreserveOutput) {
    Set(4, 0, std::numeric_limits<float>::quiet_NaN());
    Prepare();
    WhisperRunner runner;
    Load(&runner);
    WhisperResult result{"previous", "old", {4}};
    EXPECT_FALSE(runner.Transcribe(std::vector<float>(100), &result).ok());
    ExpectPreserved(result);
    SetTable();
    for (int token = 0; token < kVocab; ++token) suppress.push_back(token);
    Prepare();
    Load(&runner);
    EXPECT_FALSE(runner.Transcribe(std::vector<float>(100), &result).ok());
    ExpectPreserved(result);
    suppress.clear();
    Prepare();
    Load(&runner);
    auto status = runner.Transcribe(std::vector<float>(100), &result);
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(result.text, "A");
}
TEST_F(WhisperPipeline, ActualEncoderInferenceFailurePreservesOutputAndSameSessionRecovers) {
    Build();
    // Silence features are exactly -1.5. Compute cross_k as
    // 0.25 / mean(features + 1.5): silence produces infinity, while a nonzero
    // impulse is finite. This fails inside inference and succeeds on the next
    // request without reloading or replacing the runner.
    encoder.graph.values.push_back(Value("bias", {1}, DataType::FP32, true));
    encoder_weights["bias"] = Weight<float>({1.5f}, {1});
    encoder.graph.values.push_back(Value("shifted", {1, 80, 8}));
    encoder.graph.values.push_back(Value("mean", {1, 1, 1}));
    encoder.graph.values.push_back(Value("mean_shape", {4}, DataType::INT64, true));
    encoder_weights["mean_shape"] = Weight<int64_t>({1, 1, 1, 1}, {4});
    encoder.graph.values.push_back(Value("mean4", {1, 1, 1, 1}));
    encoder.graph.nodes.erase(encoder.graph.nodes.begin() + 1);  // replace only cross_k producer
    encoder.graph.nodes.push_back(Node("Add", {"input_features", "bias"}, "shifted"));
    auto reduce = Node("ReduceMean", {"shifted"}, "mean");
    reduce.attributes["axes"] = std::vector<int64_t>{0, 1, 2};
    reduce.attributes["keepdims"] = int64_t{1};
    encoder.graph.nodes.push_back(reduce);
    encoder.graph.nodes.push_back(Node("Reshape", {"mean", "mean_shape"}, "mean4"));
    encoder.graph.nodes.push_back(Node("Div", {"cross_k.0_weight", "mean4"}, "cross_k.0"));
    Write();
    WhisperRunner runner;
    Load(&runner);
    WhisperResult result{"previous", "old", {4}};
    auto status = runner.Transcribe(std::vector<float>(100), &result);
    EXPECT_FALSE(status.ok());
    EXPECT_NE(status.message().find("nonfinite encoder"), std::string::npos);
    ExpectPreserved(result);
    status = runner.Transcribe({0.25f}, &result);
    ASSERT_TRUE(status.ok()) << status.message();
    EXPECT_EQ(result.text, "A");
    EXPECT_TRUE(runner.LastError().empty());
}
TEST_F(WhisperPipeline, FailedReloadUnloadsPreviousModelAndCanLoadAgain) {
    Prepare();
    WhisperRunner runner;
    Load(&runner);
    WhisperResult result;
    ASSERT_TRUE(runner.Transcribe(std::vector<float>(100), &result).ok());
    EXPECT_FALSE(runner.Load((directory / "absent").string()).ok());
    result = {"previous", "old", {4}};
    EXPECT_FALSE(runner.Transcribe(std::vector<float>(100), &result).ok());
    ExpectPreserved(result);
    Load(&runner);
    ASSERT_TRUE(runner.Transcribe(std::vector<float>(100), &result).ok());
    EXPECT_EQ(result.text, "A");
}
TEST_F(WhisperPipeline, RejectsIncorrectMetadataAndInputOutputContracts) {
    for (int corruption = 0; corruption < 9; ++corruption) {
        Build();
        switch (corruption) {
            case 0:
                encoder.metadata.erase("whisper.schema");
                break;
            case 1:
                decoder.metadata["whisper.schema"] = 1.0f;
                break;
            case 2:
                encoder.metadata["whisper.component"] = std::string("decoder");
                break;
            case 3:
                decoder.metadata["whisper.vocab_size"] = int64_t{13};
                break;
            case 4:
                encoder.graph.values[0].tensor.dims = {1, 80, 10};
                break;
            case 5:
                decoder.graph.values[0].tensor.data_type = DataType::FP32;
                break;
            case 6:
                decoder.graph.inputs.push_back("position");
                break;
            case 7:
                encoder.graph.outputs.pop_back();
                break;
            case 8:
                decoder.graph.values[4].tensor.dims = {1, 1, context + 1, 4};
                break;
        }
        Write();
        WhisperRunner runner;
        EXPECT_FALSE(runner.Load(directory.string()).ok()) << "corruption=" << corruption;
    }
}
TEST_F(WhisperPipeline, RejectsBoundaryShapesChangedByProducerInference) {
    for (int component = 0; component < 3; ++component) {
        Build();
        if (component == 0) {
            // The serialized boundary descriptor is correct, but Identity infers
            // one actual float. Accepting this graph lets Step read past logits.
            decoder.graph.values.push_back(Value("wrong_logits", {1, 1, 1}, DataType::FP32, true));
            decoder_weights["wrong_logits"] = Weight<float>({1.0f}, {1, 1, 1});
            decoder.graph.nodes = {Node("Identity", {"wrong_logits"}, "logits")};
        } else {
            const std::string name = component == 1 ? "cross_k.0_weight" : "hidden_weight";
            const std::vector<int64_t> shape =
                component == 1 ? std::vector<int64_t>{1, 1, 1, 1} : std::vector<int64_t>{1, 1, 1};
            for (auto& value : encoder.graph.values)
                if (value.tensor.name == name) value.tensor.dims = shape;
            encoder_weights[name] = Weight<float>({1.0f}, shape);
        }
        Write();
        WhisperRunner runner;
        EXPECT_FALSE(runner.Load(directory.string()).ok()) << "inferred component=" << component;
    }
}
TEST_F(WhisperPipeline, RejectsUnsupportedLanguageAndTooShortPrefixContext) {
    Prepare();
    WhisperRunner runner;
    WhisperOptions options;
    options.language = "fr";
    EXPECT_FALSE(runner.Load(directory.string(), options).ok());
    context = 3;
    SetTable();
    Build();
    Write();
    options.language = "auto";
    EXPECT_FALSE(runner.Load(directory.string(), options).ok());
}
}  // namespace
