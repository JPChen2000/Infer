// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>

#ifdef FEATHER_WITH_CUDA
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include "core/graph_lowering.h"
#include "core/operator_registry.h"
#include "core/static_graph.h"
#include "core/execution_plan.h"
#include "pass/qwen_cuda_fusion_pass.h"
#include "src/kernel/cuda/runtime.h"
#include "src/operator/qwen_fused_ops.h"
#include "util/bf16.h"

namespace feather {
namespace {
struct FusionFixture {
    model::ModelDesc model;
    std::map<std::string, std::shared_ptr<Tensor>> inputs;
    FusionFixture() { model.name = "qwen_cuda_fusion_test"; model.graph.name = "main"; model.version = 1; }
    void Value(const std::string& name, std::vector<int64_t> dims, DataType dtype) {
        model::ValueDesc value;
        value.tensor.name = name; value.tensor.dims = std::move(dims); value.tensor.data_type = dtype;
        model.graph.values.push_back(value);
    }
    void Data(const std::string& name, std::vector<int64_t> dims, DataType dtype, bool constant = false) {
        Value(name, dims, dtype);
        model.graph.values.back().constant = constant;
        if (!constant) model.graph.inputs.push_back(name);
        auto tensor = std::make_shared<Tensor>();
        size_t count = 1;
        for (auto dim : dims) count *= dim;
        std::vector<float> data(count);
        for (size_t i = 0; i < count; ++i) data[i] = std::sin(i * .71f) * 3.f + .03125f;
        if (dtype == DataType::FP32) tensor->Assign<float>(data, dims);
        else {
            std::vector<BFloat16> bf16;
            for (auto value : data) bf16.push_back({FloatToBFloat16(value)});
            tensor->Assign<BFloat16>(bf16, dims);
        }
        inputs[name] = tensor;
    }
    model::NodeDesc& Node(const std::string& name, const std::string& type,
                          std::vector<std::string> inputs, std::vector<std::string> outputs) {
        model::NodeDesc node;
        node.name = name; node.op_type = type; node.inputs = std::move(inputs); node.outputs = std::move(outputs);
        model.graph.nodes.push_back(node);
        return model.graph.nodes.back();
    }
};

FusionFixture L2(int64_t sequence, int64_t hidden, DataType input_type = DataType::BF16) {
    FusionFixture f;
    const std::vector<int64_t> shape{1, sequence, 3, hidden}, reduced{1, sequence, 3, 1};
    f.Data("x", shape, input_type);
    f.Data("eps", {1}, DataType::FP32, true);
    f.inputs["eps"]->mutable_data<float>()[0] = 1e-6f;
    for (const auto& name : {"x32", "square", "out"}) f.Value(name, shape, DataType::FP32);
    for (const auto& name : {"sum", "eps_sum", "root"}) f.Value(name, reduced, DataType::FP32);
    f.Node("cast", "Cast", {"x"}, {"x32"}).attributes["to"] = int64_t{1};
    f.Node("square", "Mul", {"x32", "x32"}, {"square"});
    auto& sum = f.Node("sum", "ReduceSum", {"square"}, {"sum"});
    sum.attributes["axes"] = std::vector<int64_t>{-1}; sum.attributes["keepdims"] = int64_t{1};
    f.Node("add", "Add", {"sum", "eps"}, {"eps_sum"});
    f.Node("root", "Sqrt", {"eps_sum"}, {"root"});
    f.Node("normalize", "Div", {"x32", "root"}, {"out"});
    f.model.graph.outputs = {"out"};
    return f;
}

FusionFixture UnaryMul(const std::string& kind, DataType dtype, int64_t sequence, bool reverse) {
    FusionFixture f;
    const std::vector<int64_t> shape{1, sequence, 17};
    f.Data("x", shape, dtype); f.Data("factor", {17}, dtype);
    f.Value("activated", shape, dtype); f.Value("out", shape, dtype);
    f.Node("activation", kind, {"x"}, {"activated"});
    f.Node("product", "Mul", reverse ? std::vector<std::string>{"factor", "activated"}
                                     : std::vector<std::string>{"activated", "factor"}, {"out"});
    f.model.graph.outputs = {"out"};
    return f;
}

FusionFixture Rotary(int64_t sequence, bool partial = true) {
    FusionFixture f;
    const std::vector<int64_t> full{1, 2, sequence, partial ? 12 : 8}, rot{1, 2, sequence, 8}, half{1, 2, sequence, 4};
    f.Data("x", full, DataType::BF16);
    f.Data("cos", {1, 1, sequence, 8}, DataType::BF16);
    f.Data("sin", {1, 1, sequence, 8}, DataType::BF16);
    f.Value("rot", rot, DataType::BF16); f.Value("pass", half, DataType::BF16);
    for (const auto& name : {"first", "second", "negative"}) f.Value(name, half, DataType::BF16);
    for (const auto& name : {"rotated", "a", "b", "sum"}) f.Value(name, rot, DataType::BF16);
    f.Value("out", full, DataType::BF16);
    if (partial) {
        auto& split = f.Node("split", "Split", {"x"}, {"rot", "pass"});
        split.attributes["axis"] = int64_t{3}; split.attributes["split_sizes"] = std::vector<int64_t>{8, 4};
    }
    const std::string rotated_input = partial ? "rot" : "x";
    auto& halves = f.Node("halves", "Split", {rotated_input}, {"first", "second"});
    halves.attributes["axis"] = int64_t{3}; halves.attributes["split_sizes"] = std::vector<int64_t>{4, 4};
    f.Node("negative", "Neg", {"second"}, {"negative"});
    f.Node("rotate", "Concat", {"negative", "first"}, {"rotated"}).attributes["axis"] = int64_t{3};
    f.Node("cos_product", "Mul", {rotated_input, "cos"}, {"a"});
    f.Node("sin_product", "Mul", {"rotated", "sin"}, {"b"});
    f.Node("sum", "Add", {"a", "b"}, {partial ? "sum" : "out"});
    if (partial) f.Node("result", "Concat", {"sum", "pass"}, {"out"}).attributes["axis"] = int64_t{3};
    f.model.graph.outputs = {"out"};
    return f;
}

FusionFixture RotaryPosition(int64_t sequence, bool partial = true) {
    auto f = Rotary(sequence,partial);
    auto rotation = std::move(f.model.graph.nodes);
    f.model.graph.nodes.clear();
    for (const auto& name : {"cos","sin"}) {
        f.inputs.erase(name);
        auto& inputs = f.model.graph.inputs;
        inputs.erase(std::remove(inputs.begin(),inputs.end(),name),inputs.end());
    }
    f.Value("position",{1},DataType::INT64); f.model.graph.inputs.push_back("position");
    auto position = std::make_shared<Tensor>(); position->Assign<int64_t>({7},{1}); f.inputs["position"] = position;
    f.Data("offsets",{sequence},DataType::FP32);
    f.Data("inverse",{4},DataType::FP32);
    for (int64_t t = 0; t < sequence; ++t) f.inputs["offsets"]->mutable_data<float>()[t] = static_cast<float>(t);
    f.Value("position32",{1},DataType::FP32);
    f.Value("positions",{sequence},DataType::FP32);
    f.Value("column",{sequence,1},DataType::FP32);
    f.Value("freq",{sequence,4},DataType::FP32);
    f.Value("freq_concat",{sequence,8},DataType::FP32);
    for (const auto& name : {"freq4","cos32","sin32"}) f.Value(name,{1,1,sequence,8},DataType::FP32);
    f.Node("position32","Cast",{"position"},{"position32"}).attributes["to"] = int64_t{1};
    f.Node("positions","Add",{"position32","offsets"},{"positions"});
    f.Node("column","Reshape",{"positions"},{"column"}).attributes["shape"] = std::vector<int64_t>{sequence,1};
    f.Node("freq","Mul",{"column","inverse"},{"freq"});
    f.Node("freq_concat","Concat",{"freq","freq"},{"freq_concat"}).attributes["axis"] = int64_t{1};
    f.Node("freq4","Reshape",{"freq_concat"},{"freq4"}).attributes["shape"] = std::vector<int64_t>{1,1,sequence,8};
    f.Node("cos32","Cos",{"freq4"},{"cos32"});
    f.Node("sin32","Sin",{"freq4"},{"sin32"});
    f.Node("cos","Cast",{"cos32"},{"cos"}).attributes["to"] = int64_t{16};
    f.Node("sin","Cast",{"sin32"},{"sin"}).attributes["to"] = int64_t{16};
    f.model.graph.nodes.insert(f.model.graph.nodes.end(),rotation.begin(),rotation.end());
    return f;
}

FusionFixture Decay(int64_t tokens, int64_t heads) {
    FusionFixture f;
    const std::vector<int64_t> shape{1,tokens,heads};
    f.Data("x",shape,DataType::BF16);
    f.Data("dt",{heads},DataType::BF16);
    f.Data("alog",{heads},DataType::FP32);
    for (const auto& name : {"a32","sum","softplus","product","out"}) f.Value(name,shape,DataType::FP32);
    for (const auto& name : {"dt32","aexp","negative"}) f.Value(name,{heads},DataType::FP32);
    f.Node("a_cast","Cast",{"x"},{"a32"}).attributes["to"] = int64_t{1};
    f.Node("dt_cast","Cast",{"dt"},{"dt32"}).attributes["to"] = int64_t{1};
    f.Node("sum","Add",{"a32","dt32"},{"sum"});
    f.Node("softplus","Softplus",{"sum"},{"softplus"});
    f.Node("aexp","Exp",{"alog"},{"aexp"});
    f.Node("negative","Neg",{"aexp"},{"negative"});
    f.Node("product","Mul",{"softplus","negative"},{"product"});
    f.Node("result","Exp",{"product"},{"out"});
    f.model.graph.outputs = {"out"};
    return f;
}

FusionFixture GatedNorm(int64_t tokens, int64_t hidden, bool core_cast = true, bool flatten = true) {
    FusionFixture f;
    const std::vector<int64_t> shape{1,tokens,3,hidden};
    f.Data("x",shape,core_cast ? DataType::FP32 : DataType::BF16);
    f.Data("gate",shape,DataType::BF16);
    f.Data("weight",{hidden},DataType::FP32);
    f.Data("eps",{1},DataType::FP32);
    f.inputs["eps"]->mutable_data<float>()[0] = 1e-6f;
    if (core_cast) {
        f.Value("core_bf16",shape,DataType::BF16);
        f.Node("core_cast","Cast",{"x"},{"core_bf16"}).attributes["to"] = int64_t{16};
    }
    for (const auto& name : {"norm","gate32","silu","product"}) f.Value(name,shape,DataType::FP32);
    f.Node("norm","QwenRmsNorm",{core_cast ? "core_bf16" : "x","weight","eps"},{"norm"});
    f.Node("gate_cast","Cast",{"gate"},{"gate32"}).attributes["to"] = int64_t{1};
    f.Node("silu","SiLU",{"gate32"},{"silu"});
    f.Node("product","Mul",{"norm","silu"},{"product"});
    auto output_shape = shape;
    if (flatten) {
        output_shape = {1,tokens,3*hidden};
        f.Value("flat",output_shape,DataType::FP32);
        f.Node("flat","Reshape",{"product"},{"flat"}).attributes["shape"] = output_shape;
    }
    f.Value("out",output_shape,DataType::BF16);
    f.Node("result","Cast",{flatten ? "flat" : "product"},{"out"}).attributes["to"] = int64_t{16};
    f.model.graph.outputs = {"out"};
    return f;
}

void Build(FusionFixture& f, StaticGraph& graph, bool fused) {
    graph.SetKernelDevice(DeviceType::CUDA);
    graph.SetFallbackPolicy(KernelFallbackPolicy::kRequireRequested);
    f.model.name = "generic_transformer_fixture";
    f.model.graph.name = "main";
    ASSERT_EQ(graph.SetModel(f.model), 0);
    for (const auto& item : f.inputs) ASSERT_EQ(graph.SetTensor(item.first, item.second), 0);
    ASSERT_EQ(graph.Build(), 0);
    graph.SetPassManager(fused ? CreateDefaultPassManager() : std::make_shared<PassManager>());
    ASSERT_EQ(graph.ApplyPasses(), 0);
}

void Compare(FusionFixture f, const std::string& expected_op) {
    StaticGraph original, fused;
    Build(f, original, false); Build(f, fused, true);
    ASSERT_EQ(fused.NodeSize(), 1U);
    ASSERT_EQ(fused.nodes().back().op_type, expected_op);
    RuntimeGraph old_runtime, new_runtime;
    old_runtime.SetThreadMode(RuntimeThreadMode::kSerialGraph);
    new_runtime.SetThreadMode(RuntimeThreadMode::kSerialGraph);
    ASSERT_EQ(GraphLowering().Lower(original, &old_runtime), 0);
    ASSERT_EQ(GraphLowering().Lower(fused, &new_runtime), 0);
    for (int run = 0; run < 2; ++run) {
        ASSERT_EQ(old_runtime.Run(), 0); ASSERT_EQ(new_runtime.Run(), 0);
        const auto old_out = old_runtime.GetTensor("out"), new_out = new_runtime.GetTensor("out");
        ASSERT_TRUE(old_runtime.Backend().ReadHost(*old_out).ok());
        ASSERT_TRUE(new_runtime.Backend().ReadHost(*new_out).ok());
        ASSERT_EQ(old_out->memory_size(), new_out->memory_size());
        EXPECT_EQ(std::memcmp(old_out->raw_data(), new_out->raw_data(), old_out->memory_size()), 0);
        // New input upload must remain visible after lowering and execution.
        auto input = f.inputs.at("x");
        if (input->data_type() == DataType::FP32) input->mutable_data<float>()[0] = -4.125f;
        else input->mutable_data<BFloat16>()[0].bits = FloatToBFloat16(-4.125f);
        old_runtime.Backend().HostWritten(*input); new_runtime.Backend().HostWritten(*input);
    }
}

FusionFixture CausalConv(int64_t tokens, int64_t channels = 17) {
    FusionFixture f;
    f.Data("x", {1,tokens,channels}, DataType::BF16);
    f.Data("state", {1,channels,3}, DataType::BF16);
    f.Data("weight", {channels,1,1,4}, DataType::BF16, true);
    f.Value("channels", {1,channels,tokens}, DataType::BF16);
    f.Value("joined", {1,channels,tokens+3}, DataType::BF16);
    f.Value("next_state", {1,channels,3}, DataType::BF16);
    f.Value("input4", {1,channels,1,tokens+3}, DataType::BF16);
    f.Value("conv", {1,channels,1,tokens}, DataType::BF16);
    for (const auto& name : {"flat", "activated"}) f.Value(name,{1,channels,tokens},DataType::BF16);
    f.Value("out",{1,tokens,channels},DataType::BF16);
    f.Node("channels","Transpose",{"x"},{"channels"}).attributes["perm"] = std::vector<int64_t>{0,2,1};
    f.Node("join","Concat",{"state","channels"},{"joined"}).attributes["axis"] = int64_t{2};
    auto& slice = f.Node("next","Slice",{"joined"},{"next_state"});
    slice.attributes["axis"] = int64_t{2}; slice.attributes["start"] = tokens; slice.attributes["end"] = tokens+3;
    f.Node("input4","Reshape",{"joined"},{"input4"}).attributes["shape"] = std::vector<int64_t>{1,channels,1,tokens+3};
    auto& conv = f.Node("conv","Conv",{"input4","weight"},{"conv"});
    conv.attributes["group"] = channels;
    conv.attributes["strides"] = std::vector<int64_t>{1,1};
    conv.attributes["pads"] = std::vector<int64_t>{0,0,0,0};
    conv.attributes["dilations"] = std::vector<int64_t>{1,1};
    f.Node("flat","Reshape",{"conv"},{"flat"}).attributes["shape"] = std::vector<int64_t>{1,channels,tokens};
    f.Node("silu","SiLU",{"flat"},{"activated"});
    f.Node("result","Transpose",{"activated"},{"out"}).attributes["perm"] = std::vector<int64_t>{0,2,1};
    f.model.graph.outputs = {"out","next_state"};
    return f;
}

TEST(qwen_cuda_fusion_test, CausalConvMatchesAtomicPathAndKeepsFunctionalState) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP();
    for (int64_t tokens : {1,2,4,17}) {
        auto f = CausalConv(tokens);
        const auto initial = f.inputs["state"];
        const std::vector<BFloat16> initial_state(initial->data<BFloat16>(),initial->data<BFloat16>()+initial->numel());
        StaticGraph original, fused;
        Build(f,original,false); Build(f,fused,true);
        ASSERT_EQ(fused.NodeSize(),1U);
        ASSERT_EQ(fused.GetNode("result")->op_type,"QwenCausalConvSilu");
        RuntimeGraph a,b;
        a.SetThreadMode(RuntimeThreadMode::kSerialGraph); b.SetThreadMode(RuntimeThreadMode::kSerialGraph);
        ASSERT_EQ(GraphLowering().Lower(original,&a),0);
        ASSERT_EQ(GraphLowering().Lower(fused,&b),0);
        for (int run = 0; run < 3; ++run) {
            ASSERT_EQ(a.Run(),0); ASSERT_EQ(b.Run(),0);
            for (const auto& name : {"out","next_state"}) {
                const auto x = a.GetTensor(name), y = b.GetTensor(name);
                ASSERT_TRUE(a.Backend().ReadHost(*x).ok()); ASSERT_TRUE(b.Backend().ReadHost(*y).ok());
                EXPECT_EQ(std::memcmp(x->raw_data(),y->raw_data(),x->memory_size()),0) << name << " T=" << tokens;
            }
            ASSERT_TRUE(b.Backend().ReadHost(*initial).ok());
            EXPECT_EQ(std::memcmp(initial->raw_data(),initial_state.data(),initial->memory_size()),0);
            auto input = f.inputs["x"];
            input->mutable_data<BFloat16>()[0].bits = FloatToBFloat16(-.75f*run);
            a.Backend().HostWritten(*input); b.Backend().HostWritten(*input);
        }
    }
}

TEST(qwen_cuda_fusion_test, CausalConvRejectsUnsupportedConvolutionAttributes) {
    for (int mode = 0; mode < 3; ++mode) {
        auto f = CausalConv(4);
        auto& attributes = f.model.graph.nodes[4].attributes;
        if (mode == 0) attributes["pads"] = std::vector<int64_t>{0,0,0,1};
        if (mode == 1) attributes["strides"] = std::vector<int64_t>{1,2};
        if (mode == 2) attributes["auto_pad"] = std::string("SAME_UPPER");
        StaticGraph graph; Build(f,graph,true);
        ASSERT_NE(graph.GetNode("result"),nullptr);
        EXPECT_EQ(graph.GetNode("result")->op_type,"Transpose");
    }
}

TEST(qwen_cuda_fusion_test, CausalConvRejectsMalformedDirectParametersAndStorageAliases) {
    auto f = CausalConv(1,3);
    StaticGraph graph; Build(f,graph,false);
    auto compute = KernelDispatcher::instance().create(DeviceType::CUDA,DataType::BF16,"QwenCausalConvSilu");
    ASSERT_NE(compute,nullptr);
    const operators::QwenCausalConvParam valid{graph.GetTensor("state"),graph.GetTensor("x"),graph.GetTensor("weight"),
                                               graph.GetTensor("out"),graph.GetTensor("next_state")};
    auto reject = [&](operators::QwenCausalConvParam p) {
        EXPECT_FALSE(operators::ValidateQwenFused(p));
        compute->SetParam(&p); EXPECT_NE(compute->compute(),0);
    };
    auto p = valid; p.out = p.input; reject(p);
    p = valid; p.next_state = p.state; reject(p);
    p = valid; p.state.reset(); reject(p);
    p = valid; p.inplace_state = true;
    auto alias = std::make_shared<Tensor>(); alias->Resize(p.input->dims()); alias->set_data_type(DataType::BF16);
    alias->ResetStorage(p.state->storage(),p.input->memory_size()); p.input = alias; reject(p);
    p = valid;
    auto malformed = std::make_shared<Tensor>(); malformed->Resize(std::vector<int64_t>{1,-1,3});
    malformed->set_data_type(DataType::BF16); p.input = malformed; reject(p);
    p = valid; malformed = std::make_shared<Tensor>();
    malformed->Resize(std::vector<int64_t>{3,1,1,4}); malformed->set_data_type(DataType::FP32);
    p.weight = malformed; reject(p);
}

TEST(qwen_cuda_fusion_test, CausalConvRetainsDiagnosticsAndSharedConsumers) {
    for (const auto& name : {"channels","joined","input4","conv","flat","activated"}) {
        for (bool graph_output : {false,true}) {
            auto f = CausalConv(4);
            if (graph_output) f.model.graph.outputs.push_back(name);
            else {
                auto desc = *std::find_if(f.model.graph.values.begin(),f.model.graph.values.end(),
                                         [&](const auto& v) { return v.tensor.name == name; });
                desc.tensor.name = "diagnostic"; f.model.graph.values.push_back(desc);
                f.Node("diagnostic","Neg",{name},{"diagnostic"});
                f.model.graph.outputs.push_back("diagnostic");
            }
            StaticGraph graph; Build(f,graph,true);
            ASSERT_NE(graph.GetNode("result"),nullptr);
            EXPECT_EQ(graph.GetNode("result")->op_type,"Transpose") << name;
        }
    }
}

TEST(qwen_cuda_fusion_test, CausalConvInplaceSessionPreservesStateAcrossChunksAndReset) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP();
    auto f = CausalConv(4), reference = CausalConv(4);
    StaticGraph fused, original;
    Build(f,fused,true); Build(reference,original,false);
    ASSERT_TRUE(fused.ReplaceNodeOp("result","QwenCausalConvSiluInplace",{"state","x","weight"}));
    std::shared_ptr<const CompiledGraph> plan;
    ASSERT_TRUE(CompiledGraph::Compile(fused,&plan,{"state"}).ok());
    SessionOptions options; options.mutable_state["state"] = f.inputs["state"];
    std::unique_ptr<ExecutionSession> session;
    ASSERT_TRUE(plan->CreateSession(&session,options).ok());
    RuntimeGraph old;
    old.SetThreadMode(RuntimeThreadMode::kSerialGraph);
    ASSERT_EQ(GraphLowering().Lower(original,&old),0);
    auto& now = session->runtime();
    auto state = now.GetTensor("state");
    const auto storage = state->storage();
    std::unique_ptr<ExecutionCapture> captured;
    for (int reset = 0; reset < 2; ++reset) {
        if (reset) {
            std::memset(state->mutable_data(state->memory_size()),0,state->memory_size());
            now.Backend().HostWritten(*state);
            auto old_state = old.GetTensor("state");
            std::memset(old_state->mutable_data(old_state->memory_size()),0,old_state->memory_size());
            old.Backend().HostWritten(*old_state);
        }
        for (int chunk = 0; chunk < 4; ++chunk) {
            ASSERT_EQ(old.Run(),0);
            if (chunk == 0) ASSERT_TRUE(session->Run().ok());
            else {
                ASSERT_NE(captured,nullptr);
                ASSERT_TRUE(captured->Launch().ok());
                auto scope = now.Backend().Enter();
                for (const auto& name : {"state","out","next_state"}) {
                    auto output = now.GetTensor(name);
                    ASSERT_EQ(kernel::cuda_detail::SyncTensorToHost(
                        output.get(),output->memory_size(),output->raw_data()),0);
                }
            }
            EXPECT_EQ(state->storage(),storage);
            EXPECT_EQ(now.Backend().DeviceStorage(*state),now.Backend().DeviceStorage(*now.GetTensor("next_state")));
            for (const auto& name : {"out","next_state"}) {
                auto a = old.GetTensor(name), b = now.GetTensor(name);
                ASSERT_TRUE(old.Backend().ReadHost(*a).ok()); ASSERT_TRUE(now.Backend().ReadHost(*b).ok());
                EXPECT_EQ(std::memcmp(a->raw_data(),b->raw_data(),a->memory_size()),0) << name;
            }
            auto next = old.GetTensor("next_state"), old_state = old.GetTensor("state");
            std::memcpy(old_state->mutable_data(old_state->memory_size()),next->raw_data(),next->memory_size());
            old.Backend().HostWritten(*old_state);
            if (!captured) {
                auto scope = now.Backend().EnterExecution();
                ASSERT_TRUE(now.Backend().Capture([&] {
                    return now.GetNode("result")->kernel->compute() == 0 ? Status::Ok()
                        : Status::Error(StatusCode::kExecutionFailed,"causal convolution capture");
                },&captured).ok());
            }
        }
    }
}

TEST(qwen_cuda_fusion_test, L2NormPreservesScalarReductionBitsAndTails) {
    for (auto dtype : {DataType::BF16, DataType::FP32})
        for (int64_t sequence : {1, 4}) for (int64_t hidden : {17, 128, 257})
            Compare(L2(sequence, hidden, dtype), "QwenL2Norm");
}
TEST(qwen_cuda_fusion_test, GatedNormFusesCastsAndPreservesRmsTreeAndBf16Boundary) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP();
    for (int64_t tokens : {1,4}) for (int64_t hidden : {17,128,257,1024,4096})
        for (bool core_cast : {false,true}) for (bool flatten : {false,true})
            Compare(GatedNorm(tokens,hidden,core_cast,flatten),"QwenGatedRmsNorm");
}
TEST(qwen_cuda_fusion_test, DecayFusesCastsAndPreservesFp32OperationBoundaries) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP();
    for (int64_t tokens : {1,4,17}) for (int64_t heads : {1,16,37,257})
        Compare(Decay(tokens,heads),"QwenDecay");
}
TEST(qwen_cuda_fusion_test, DecayPreservesExtremeFiniteInputsAndCommutedOperations) {
    for (bool add : {false,true}) for (bool mul : {false,true}) {
        auto f = Decay(4,16);
        for (int64_t i = 0; i < f.inputs["x"]->numel(); ++i)
            f.inputs["x"]->mutable_data<BFloat16>()[i].bits = FloatToBFloat16((i%9-4)*32.f);
        for (int i = 0; i < 16; ++i) {
            f.inputs["dt"]->mutable_data<BFloat16>()[i].bits = FloatToBFloat16((i%7-3)*16.f);
            f.inputs["alog"]->mutable_data<float>()[i] = (i%5-2)*40.f;
        }
        for (auto& node : f.model.graph.nodes)
            if ((add && node.name == "sum") || (mul && node.name == "product"))
                std::swap(node.inputs[0],node.inputs[1]);
        Compare(f,"QwenDecay");
    }
}
TEST(qwen_cuda_fusion_test, DecayRetainsDiagnosticIntermediatesAndSharedUsers) {
    for (const auto& name : {"a32","dt32","sum","softplus","aexp","negative","product"})
        for (bool exposed : {false,true}) {
            auto f = Decay(4,16);
            if (exposed) f.model.graph.outputs.push_back(name);
            else {
                auto value = *std::find_if(f.model.graph.values.begin(),f.model.graph.values.end(),
                                          [&](const auto& v) { return v.tensor.name == name; });
                value.tensor.name = "diagnostic"; f.model.graph.values.push_back(value);
                f.Node("diagnostic","Neg",{name},{"diagnostic"});
                f.model.graph.outputs.push_back("diagnostic");
            }
            StaticGraph original,fused;
            Build(f,original,false); Build(f,fused,true);
            EXPECT_NE(fused.GetNode("result")->op_type,"QwenDecay");
            RuntimeGraph a,b;
            a.SetThreadMode(RuntimeThreadMode::kSerialGraph); b.SetThreadMode(RuntimeThreadMode::kSerialGraph);
            ASSERT_EQ(GraphLowering().Lower(original,&a),0); ASSERT_EQ(GraphLowering().Lower(fused,&b),0);
            ASSERT_EQ(a.Run(),0); ASSERT_EQ(b.Run(),0);
            for (const auto& output : f.model.graph.outputs) {
                auto x = a.GetTensor(output), y = b.GetTensor(output);
                ASSERT_TRUE(a.Backend().ReadHost(*x).ok()); ASSERT_TRUE(b.Backend().ReadHost(*y).ok());
                EXPECT_EQ(std::memcmp(x->raw_data(),y->raw_data(),x->memory_size()),0) << name;
            }
        }
}
TEST(qwen_cuda_fusion_test, DecayRejectsMalformedDescriptorsAndOutputAliases) {
    auto f = Decay(1,16);
    auto out = std::make_shared<Tensor>(); out->Assign<float>(std::vector<float>(16),{1,1,16});
    operators::QwenDecayParam p{f.inputs["x"],f.inputs["dt"],f.inputs["alog"],out};
    ASSERT_TRUE(operators::ValidateQwenFused(p));
    for (int mode = 0; mode < 7; ++mode) {
        auto bad = p;
        if (mode == 0) bad.out = bad.input;
        if (mode == 1) bad.input.reset();
        if (mode == 2) bad.out = bad.a_log;
        if (mode >= 3) {
            auto t = std::make_shared<Tensor>(); t->Assign<float>({0.f},{1});
            if (mode == 3) bad.dt_bias = t;
            if (mode == 4) bad.a_log = t;
            if (mode == 5) bad.out = t;
            if (mode == 6) bad.input = t;
        }
        EXPECT_FALSE(operators::ValidateQwenFused(bad)) << mode;
    }
}
TEST(qwen_cuda_fusion_test, DecayRejectsOverlappingStorageWithOtherwiseValidDescriptors) {
    auto f = Decay(1,16);
    for (int slot = 0; slot < 3; ++slot) {
        auto storage = std::make_shared<Tensor>(256);
        auto out = std::make_shared<Tensor>(); out->Resize(std::vector<int64_t>{1,1,16});
        out->set_data_type(DataType::FP32); out->ResetStorage(storage->storage(),64,16);
        operators::QwenDecayParam p{f.inputs["x"],f.inputs["dt"],f.inputs["alog"],out};
        ASSERT_TRUE(operators::ValidateQwenFused(p));
        auto input = slot == 0 ? p.input : slot == 1 ? p.dt_bias : p.a_log;
        auto alias = std::make_shared<Tensor>(); alias->Resize(input->dims());
        alias->set_data_type(input->data_type()); alias->ResetStorage(storage->storage(),input->memory_size());
        if (slot == 0) p.input = alias;
        if (slot == 1) p.dt_bias = alias;
        if (slot == 2) p.a_log = alias;
        EXPECT_FALSE(operators::ValidateQwenFused(p)) << slot;
        // Disjoint views into one allocation remain supported.
        out->ResetStorage(storage->storage(),64,128);
        EXPECT_TRUE(operators::ValidateQwenFused(p)) << slot;
    }
}
TEST(qwen_cuda_fusion_test, DecayRejectsImmutableOutputAndQuantization) {
    for (int slot = 0; slot < 5; ++slot) {
        auto f = Decay(1,16);
        auto out = std::make_shared<Tensor>(); out->Assign<float>(std::vector<float>(16),{1,1,16});
        operators::QwenDecayParam p{f.inputs["x"],f.inputs["dt"],f.inputs["alog"],out};
        ASSERT_TRUE(operators::ValidateQwenFused(p));
        if (slot == 4) out->set_immutable(true);
        else {
            auto t = slot == 0 ? p.input : slot == 1 ? p.dt_bias : slot == 2 ? p.a_log : out;
            QuantizationParams q; q.enabled = true; q.scale = .5f; t->set_quantization(q);
        }
        EXPECT_FALSE(operators::ValidateQwenFused(p)) << slot;
    }
}
TEST(qwen_cuda_fusion_test, DecayRejectsMalformedOrQuantizedIntermediateDescriptors) {
    for (const auto& name : {"a32","dt32","sum","softplus","aexp","negative","product"})
        for (bool quantized : {false,true}) {
            auto f = Decay(4,16);
            StaticGraph graph; Build(f,graph,false);
            auto t = graph.GetTensor(name);
            if (quantized) {
                QuantizationParams q; q.enabled = true; q.scale = .5f; t->set_quantization(q);
            } else t->Resize(std::vector<int64_t>{1});
            ASSERT_EQ(QwenCudaFusionPass().Run(&graph),0);
            EXPECT_NE(graph.GetNode("result")->op_type,"QwenDecay") << name;
        }
}
TEST(qwen_cuda_fusion_test, DecayPreservesSignedZeroSubnormalAndOverflowBoundaries) {
    auto f = Decay(4,16);
    const uint16_t bits[]{0,0x8000,1,0x8001,0x7f7f,0xff7f};
    const float logs[]{-110.f,-104.f,-90.f,88.f,89.f,100.f};
    for (int64_t i = 0; i < f.inputs["x"]->numel(); ++i) f.inputs["x"]->mutable_data<BFloat16>()[i].bits = bits[i%6];
    for (int i = 0; i < 16; ++i) {
        f.inputs["dt"]->mutable_data<BFloat16>()[i].bits = bits[i%4];
        f.inputs["alog"]->mutable_data<float>()[i] = logs[i%6];
    }
    Compare(f,"QwenDecay");
}
TEST(qwen_cuda_fusion_test, GatedNormPreservesExposedAndSharedIntermediates) {
    for (const auto& name : {"core_bf16","norm","gate32","silu","product","flat"})
        for (bool exposed : {false,true}) {
            auto f = GatedNorm(4,128);
            if (exposed) f.model.graph.outputs.push_back(name);
            else {
                auto value = *std::find_if(f.model.graph.values.begin(),f.model.graph.values.end(),
                                          [&](const auto& v) { return v.tensor.name == name; });
                value.tensor.name = "diagnostic"; f.model.graph.values.push_back(value);
                f.Node("diagnostic","Neg",{name},{"diagnostic"});
                f.model.graph.outputs.push_back("diagnostic");
            }
            StaticGraph original,fused;
            Build(f,original,false); Build(f,fused,true);
            const auto* result = fused.GetNode("result"); ASSERT_NE(result,nullptr);
            if (std::string(name) == "core_bf16") {
                EXPECT_EQ(result->op_type,"QwenGatedRmsNorm");
                EXPECT_EQ(result->inputs[0],"core_bf16");
            } else { EXPECT_NE(result->op_type,"QwenGatedRmsNorm"); }
            RuntimeGraph a,b;
            a.SetThreadMode(RuntimeThreadMode::kSerialGraph); b.SetThreadMode(RuntimeThreadMode::kSerialGraph);
            ASSERT_EQ(GraphLowering().Lower(original,&a),0); ASSERT_EQ(GraphLowering().Lower(fused,&b),0);
            ASSERT_EQ(a.Run(),0); ASSERT_EQ(b.Run(),0);
            for (const auto& output : f.model.graph.outputs) {
                auto x = a.GetTensor(output), y = b.GetTensor(output);
                ASSERT_TRUE(a.Backend().ReadHost(*x).ok()); ASSERT_TRUE(b.Backend().ReadHost(*y).ok());
                EXPECT_EQ(std::memcmp(x->raw_data(),y->raw_data(),x->memory_size()),0) << name;
            }
        }
}
TEST(qwen_cuda_fusion_test, GatedNormAcceptsCommutedProductAndRejectsWeightOffset) {
    auto f = GatedNorm(4,128);
    for (auto& n : f.model.graph.nodes) if (n.name == "product") std::swap(n.inputs[0],n.inputs[1]);
    Compare(f,"QwenGatedRmsNorm");
    for (auto& n : f.model.graph.nodes) if (n.name == "norm") n.attributes["weight_offset"] = 1.f;
    StaticGraph graph; Build(f,graph,true);
    EXPECT_NE(graph.GetNode("result")->op_type,"QwenGatedRmsNorm");
}
TEST(qwen_cuda_fusion_test, GatedNormRejectsOutputAliasesAndInvalidDescriptors) {
    auto f = GatedNorm(1,128);
    auto out = std::make_shared<Tensor>(); out->Assign<BFloat16>(std::vector<BFloat16>(384),{1,1,384});
    operators::QwenGatedRmsNormParam p{f.inputs["x"],f.inputs["weight"],f.inputs["eps"],f.inputs["gate"],out};
    ASSERT_TRUE(operators::ValidateQwenFused(p));
    for (int mode = 0; mode < 6; ++mode) {
        auto bad = p;
        if (mode == 0) bad.out = bad.gate;
        if (mode == 1) bad.input.reset();
        if (mode >= 2) {
            auto t = std::make_shared<Tensor>(); t->Assign<float>({0.f},{1});
            if (mode == 2) bad.weight = t;
            if (mode == 3) bad.gate = t;
            if (mode == 4) bad.out = t;
            if (mode == 5) bad.epsilon = bad.gate;
        }
        EXPECT_FALSE(operators::ValidateQwenFused(bad)) << mode;
    }
}
TEST(qwen_cuda_fusion_test, GatedNormRejectsNegativeAndNonfiniteEpsilon) {
    auto f = GatedNorm(1,128);
    auto out = std::make_shared<Tensor>(); out->Assign<BFloat16>(std::vector<BFloat16>(384),{1,1,384});
    operators::QwenGatedRmsNormParam p{f.inputs["x"],f.inputs["weight"],f.inputs["eps"],f.inputs["gate"],out};
    for (float epsilon : {-1.f,std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
        f.inputs["eps"]->mutable_data<float>()[0] = epsilon;
        EXPECT_FALSE(operators::ValidateQwenFused(p));
    }
}

TEST(qwen_cuda_fusion_test, RotaryPositionFusesFrequencyGenerationAndPreservesRounding) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP();
    for (bool partial : {false,true}) for (int64_t tokens : {1,4,17}) {
        for (int64_t position : {int64_t{0},int64_t{63},int64_t{16777217},int64_t{2147483647}}) {
            auto f = RotaryPosition(tokens,partial);
            f.inputs["position"]->mutable_data<int64_t>()[0] = position;
            Compare(f,"QwenRotaryPosition");
        }
    }
}
TEST(qwen_cuda_fusion_test, UnaryMulPreservesActivationRoundingAndBroadcast) {
    for (const auto& kind : {"SiLU", "Sigmoid", "Softplus"})
        for (auto dtype : {DataType::FP32, DataType::BF16})
            for (int64_t sequence : {1, 4}) for (bool reverse : {false, true})
                Compare(UnaryMul(kind, dtype, sequence, reverse), "QwenUnaryMul");
}
TEST(qwen_cuda_fusion_test, RotaryPositionAcceptsCommutedAddAndMul) {
    for (bool add : {false,true}) for (bool mul : {false,true}) {
        auto f = RotaryPosition(4);
        for (auto& node : f.model.graph.nodes)
            if ((add && node.name == "positions") || (mul && node.name == "freq"))
                std::swap(node.inputs[0],node.inputs[1]);
        Compare(f,"QwenRotaryPosition");
    }
}
TEST(qwen_cuda_fusion_test, RotaryPositionKeepsExposedOrSharedFrequencyIntermediates) {
    for (const auto& name : {"positions","column","freq","freq_concat","freq4",
                             "cos32","sin32","cos","sin"}) for (bool exposed : {false,true}) {
        auto f = RotaryPosition(4);
        if (exposed) f.model.graph.outputs.push_back(name);
        else {
            auto value = *std::find_if(f.model.graph.values.begin(),f.model.graph.values.end(),
                                      [&](const auto& v) { return v.tensor.name == name; });
            value.tensor.name = "diagnostic"; f.model.graph.values.push_back(value);
            f.Node("diagnostic","Neg",{name},{"diagnostic"});
            f.model.graph.outputs.push_back("diagnostic");
        }
        StaticGraph original,fused;
        Build(f,original,false); Build(f,fused,true);
        for (const auto& n : fused.nodes()) {
            if (!n.removed) { EXPECT_NE(n.op_type,"QwenRotaryPosition"); }
        }
        RuntimeGraph a,b;
        a.SetThreadMode(RuntimeThreadMode::kSerialGraph); b.SetThreadMode(RuntimeThreadMode::kSerialGraph);
        ASSERT_EQ(GraphLowering().Lower(original,&a),0); ASSERT_EQ(GraphLowering().Lower(fused,&b),0);
        ASSERT_EQ(a.Run(),0); ASSERT_EQ(b.Run(),0);
        for (const auto& output : f.model.graph.outputs) {
            auto x = a.GetTensor(output), y = b.GetTensor(output);
            ASSERT_TRUE(a.Backend().ReadHost(*x).ok()); ASSERT_TRUE(b.Backend().ReadHost(*y).ok());
            EXPECT_EQ(std::memcmp(x->raw_data(),y->raw_data(),x->memory_size()),0) << name;
        }
    }
}
TEST(qwen_cuda_fusion_test, RotaryPositionRetainsSharedPositionCastWhileFusingPrivateChain) {
    for (bool exposed : {false,true}) {
        auto f = RotaryPosition(4);
        if (exposed) f.model.graph.outputs.push_back("position32");
        else {
            f.Value("diagnostic",{1},DataType::FP32);
            f.Node("diagnostic","Neg",{"position32"},{"diagnostic"});
            f.model.graph.outputs.push_back("diagnostic");
        }
        StaticGraph original,fused;
        Build(f,original,false); Build(f,fused,true);
        ASSERT_NE(fused.GetNode("result"),nullptr);
        EXPECT_EQ(fused.GetNode("result")->op_type,"QwenRotaryPosition");
        ASSERT_NE(fused.GetNode("position32"),nullptr);
        EXPECT_FALSE(fused.GetNode("position32")->removed);
        RuntimeGraph a,b;
        a.SetThreadMode(RuntimeThreadMode::kSerialGraph); b.SetThreadMode(RuntimeThreadMode::kSerialGraph);
        ASSERT_EQ(GraphLowering().Lower(original,&a),0); ASSERT_EQ(GraphLowering().Lower(fused,&b),0);
        ASSERT_EQ(a.Run(),0); ASSERT_EQ(b.Run(),0);
        for (const auto& name : f.model.graph.outputs) {
            auto x = a.GetTensor(name), y = b.GetTensor(name);
            ASSERT_TRUE(a.Backend().ReadHost(*x).ok()); ASSERT_TRUE(b.Backend().ReadHost(*y).ok());
            EXPECT_EQ(std::memcmp(x->raw_data(),y->raw_data(),x->memory_size()),0);
        }
    }
}
TEST(qwen_cuda_fusion_test, RotaryPositionRejectsInvalidDescriptorsAndOutputAliases) {
    auto f = RotaryPosition(4);
    auto out = std::make_shared<Tensor>();
    out->Assign<BFloat16>(std::vector<BFloat16>(96),{1,2,4,12});
    operators::QwenRotaryPositionParam p{f.inputs["x"],f.inputs["position"],f.inputs["offsets"],f.inputs["inverse"],out,8};
    ASSERT_TRUE(operators::ValidateQwenFused(p));
    for (int mode = 0; mode < 8; ++mode) {
        auto bad = p;
        if (mode == 0) bad.position.reset();
        if (mode == 1) bad.rotary_dim = 7;
        if (mode == 2) bad.rotary_dim = 14;
        if (mode == 3) bad.out = bad.input;
        if (mode >= 4) {
            auto t = std::make_shared<Tensor>(); t->Assign<float>({0.f},{1});
            if (mode == 4) bad.position = t;
            if (mode == 5) bad.offsets = t;
            if (mode == 6) bad.inverse_freq = t;
            if (mode == 7) bad.out = t;
        }
        EXPECT_FALSE(operators::ValidateQwenFused(bad)) << mode;
    }
}
TEST(qwen_cuda_fusion_test, RotaryPreservesBf16ProductsPartialRotationAndMultipleTokens) {
    for (int64_t sequence : {1, 4}) for (bool partial : {false, true}) Compare(Rotary(sequence,partial), "QwenRotary");
}
TEST(qwen_cuda_fusion_test, L2NormPreservesZeroTinyAndOverflowingSquareRows) {
    auto f = L2(1,128);
    auto* values = f.inputs["x"]->mutable_data<BFloat16>();
    for (int64_t col = 0; col < 128; ++col) {
        values[col].bits = FloatToBFloat16(0.f);
        values[128+col].bits = FloatToBFloat16(col%2 ? 1e-30f : -1e-30f);
        values[256+col].bits = FloatToBFloat16(col%2 ? 1e20f : -1e20f);
    }
    Compare(f,"QwenL2Norm");
}
TEST(qwen_cuda_fusion_test, CapturedFusionsReadNewUploadsAndMatchIndependentAtomicOutputs) {
    for (auto f : {L2(4,128), Rotary(4), RotaryPosition(4), Decay(4,16), GatedNorm(4,128,false), GatedNorm(4,128,true),
                   UnaryMul("SiLU",DataType::BF16,4,false), CausalConv(4)}) {
        StaticGraph original, fused;
        Build(f,original,false); Build(f,fused,true);
        RuntimeGraph old_runtime, new_runtime;
        old_runtime.SetThreadMode(RuntimeThreadMode::kSerialGraph);
        new_runtime.SetThreadMode(RuntimeThreadMode::kSerialGraph);
        ASSERT_EQ(GraphLowering().Lower(original,&old_runtime),0);
        ASSERT_EQ(GraphLowering().Lower(fused,&new_runtime),0);
        const RuntimeNode* fused_node = nullptr;
        for (const auto& node : fused.nodes()) if (!node.removed) fused_node = new_runtime.GetNode(node.name);
        ASSERT_NE(fused_node,nullptr);
        auto scope = new_runtime.Backend().EnterExecution();
        ASSERT_EQ(fused_node->kernel->compute(),0);
        ASSERT_TRUE(new_runtime.Backend().Synchronize().ok());
        std::unique_ptr<ExecutionCapture> captured;
        ASSERT_TRUE(new_runtime.Backend().Capture([&] {
            return fused_node->kernel->compute() == 0 ? Status::Ok()
                : Status::Error(StatusCode::kExecutionFailed,"fused operator capture");
        },&captured).ok());
        for (int run = 0; run < 2; ++run) {
            auto input = f.inputs["x"];
            for (int64_t i = 0; i < input->numel(); ++i) {
                const float value = std::sin(i*.17f)*(run == 0 ? .25f : -3.f);
                if (input->data_type() == DataType::FP32) input->mutable_data<float>()[i] = value;
                else input->mutable_data<BFloat16>()[i].bits = FloatToBFloat16(value);
            }
            old_runtime.Backend().HostWritten(*input); new_runtime.Backend().HostWritten(*input);
            if (f.inputs.count("alog")) {
                auto dt = f.inputs["dt"], alog = f.inputs["alog"];
                for (int64_t j = 0; j < dt->numel(); ++j) {
                    dt->mutable_data<BFloat16>()[j].bits = FloatToBFloat16(std::sin(j*.13f)*(run+1));
                    alog->mutable_data<float>()[j] = std::cos(j*.37f)*(run+1);
                }
                for (const auto& t : {dt,alog}) {
                    old_runtime.Backend().HostWritten(*t); new_runtime.Backend().HostWritten(*t);
                    void* uploaded = nullptr;
                    ASSERT_EQ(kernel::cuda_detail::AcquireTensorDevice(t.get(),t->memory_size(),t->raw_data(),&uploaded),0);
                }
            }
            if (f.inputs.count("gate")) {
                auto gate = f.inputs["gate"];
                for (int64_t j = 0; j < gate->numel(); ++j)
                    gate->mutable_data<BFloat16>()[j].bits = FloatToBFloat16(std::cos(j*.13f)*(run+1));
                old_runtime.Backend().HostWritten(*gate); new_runtime.Backend().HostWritten(*gate);
                void* uploaded_gate = nullptr;
                ASSERT_EQ(kernel::cuda_detail::AcquireTensorDevice(gate.get(),gate->memory_size(),gate->raw_data(),&uploaded_gate),0);
            }
            if (f.inputs.count("position")) {
                f.inputs["position"]->mutable_data<int64_t>()[0] = run == 0 ? 23 : 16777217;
                for (int i = 0; i < 4; ++i) {
                    f.inputs["offsets"]->mutable_data<float>()[i] = i*.75f+run;
                    f.inputs["inverse"]->mutable_data<float>()[i] = .03125f*(i+1)*(run+1);
                }
                for (const auto& name : {"position","offsets","inverse"}) {
                    auto t = f.inputs[name];
                    old_runtime.Backend().HostWritten(*t); new_runtime.Backend().HostWritten(*t);
                    void* device = nullptr;
                    ASSERT_EQ(kernel::cuda_detail::AcquireTensorDevice(t.get(),t->memory_size(),t->raw_data(),&device),0);
                }
            }
            ASSERT_EQ(old_runtime.Run(),0);
            auto reference = old_runtime.GetTensor("out");
            ASSERT_TRUE(old_runtime.Backend().ReadHost(*reference).ok());
            const auto* data = static_cast<const uint8_t*>(reference->raw_data());
            const std::vector<uint8_t> expected(data,data+reference->memory_size());
            void* uploaded = nullptr;
            ASSERT_EQ(kernel::cuda_detail::AcquireTensorDevice(input.get(),input->memory_size(),input->raw_data(),&uploaded),0);
            ASSERT_TRUE(captured->Launch().ok());
            auto output = new_runtime.GetTensor("out");
            ASSERT_EQ(kernel::cuda_detail::SyncTensorToHost(output.get(),output->memory_size(),output->raw_data()),0);
            EXPECT_EQ(std::memcmp(output->raw_data(),expected.data(),expected.size()),0);
        }
    }
}
TEST(qwen_cuda_fusion_test, RetainsDiagnosticIntermediatesAndSharedConsumers) {
    for (int mode = 0; mode < 3; ++mode) {
        auto f = mode == 0 ? L2(1, 128) : mode == 1 ? UnaryMul("SiLU", DataType::BF16, 1, false) : Rotary(1);
        const std::string intermediate = mode == 0 ? "square" : mode == 1 ? "activated" : "negative";
        for (bool exposed : {true, false}) {
            auto copy = f;
            if (exposed) copy.model.graph.outputs.push_back(intermediate);
            else {
                const auto value = std::find_if(copy.model.graph.values.begin(), copy.model.graph.values.end(),
                                               [&](const auto& v) { return v.tensor.name == intermediate; });
                auto extra = *value; extra.tensor.name = "diagnostic";
                copy.model.graph.values.push_back(extra);
                copy.Node("diagnostic", "Neg", {intermediate}, {"diagnostic"});
                copy.model.graph.outputs.push_back("diagnostic");
            }
            StaticGraph graph;
            Build(copy, graph, true);
            EXPECT_GT(graph.NodeSize(), 1U);
            for (const auto& node : graph.nodes()) {
                if (!node.removed) {
                    EXPECT_NE(node.op_type, mode == 0 ? "QwenL2Norm" : mode == 1 ? "QwenUnaryMul" : "QwenRotary");
                }
            }
        }
    }
}
TEST(qwen_cuda_fusion_test, KeepsActivationWhenItsOutputIsBothMultiplyInputs) {
    auto f = UnaryMul("Sigmoid", DataType::BF16, 1, false);
    f.model.graph.nodes.back().inputs = {"activated", "activated"};
    StaticGraph graph;
    Build(f, graph, true);
    EXPECT_EQ(graph.NodeSize(), 2U);
    ASSERT_NE(graph.GetNode("activation"), nullptr);
    ASSERT_NE(graph.GetNode("product"), nullptr);
    EXPECT_EQ(graph.GetNode("product")->op_type, "Mul");
}
TEST(qwen_cuda_fusion_test, AllocatesFusedOutputsWithoutChangingTheirDescriptors) {
    auto f = UnaryMul("Sigmoid", DataType::BF16, 1, false);
    StaticGraph graph;
    Build(f, graph, false);
    OperatorRegistry::TensorMap tensors;
    tensors["x"] = f.inputs["x"]; tensors["factor"] = f.inputs["factor"];
    tensors["out"] = std::make_shared<Tensor>();
    tensors["out"]->Resize(std::vector<int64_t>{1,1,17});
    tensors["out"]->set_data_type(DataType::BF16);
    model::NodeDesc node;
    node.name = "fused"; node.op_type = "QwenUnaryMul";
    node.inputs = {"x","factor"}; node.outputs = {"out"}; node.attributes["activation"] = int64_t{1};
    OperatorRegistry::BuildContext context;
    context.device = DeviceType::CUDA;
    auto op = OperatorRegistry::instance().Create(node,tensors,context);
    ASSERT_NE(op,nullptr);
    EXPECT_EQ(tensors["out"]->dims().data(), (std::vector<int64_t>{1,1,17}));
    EXPECT_EQ(tensors["out"]->data_type(),DataType::BF16);
    EXPECT_EQ(op->Run(),0);
}
TEST(qwen_cuda_fusion_test, DirectKernelsRejectMismatchedTemplateDtypes) {
    auto f = UnaryMul("Sigmoid",DataType::FP32,1,false);
    StaticGraph graph; Build(f,graph,false);
    auto output = std::make_shared<Tensor>(); output->Assign<float>(std::vector<float>(17),{1,1,17});
    auto unary = KernelDispatcher::instance().create(DeviceType::CUDA,DataType::BF16,"QwenUnaryMul");
    ASSERT_NE(unary,nullptr);
    unary->SetParamOwner(std::make_shared<operators::QwenUnaryMulParam>(operators::QwenUnaryMulParam{
        f.inputs["x"],f.inputs["factor"],output,1}));
    EXPECT_NE(unary->compute(),0);
    auto eps = std::make_shared<Tensor>(); eps->Assign<float>({1e-6f},{1});
    auto norm = KernelDispatcher::instance().create(DeviceType::CUDA,DataType::BF16,"QwenL2Norm");
    ASSERT_NE(norm,nullptr);
    output->set_data_type(DataType::FP32);
    norm->SetParamOwner(std::make_shared<operators::QwenL2NormParam>(operators::QwenL2NormParam{
        f.inputs["x"],eps,output}));
    EXPECT_NE(norm->compute(),0);
}
TEST(qwen_cuda_fusion_test, RejectsOutputAliasesAndInvalidEpsilonDescriptors) {
    auto f = UnaryMul("Sigmoid",DataType::FP32,1,false);
    operators::QwenUnaryMulParam p{f.inputs["x"],f.inputs["factor"],f.inputs["x"],1};
    EXPECT_FALSE(operators::ValidateQwenFused(p));
    auto eps = std::make_shared<Tensor>(); eps->Resize(std::vector<int64_t>{-1}); eps->set_data_type(DataType::FP32);
    auto output = std::make_shared<Tensor>(); output->Assign<float>(std::vector<float>(17),{1,1,17});
    operators::QwenL2NormParam norm{f.inputs["x"],eps,output};
    EXPECT_NO_THROW({ EXPECT_FALSE(operators::ValidateQwenFused(norm)); });
}
}  // namespace
}  // namespace feather
#endif
