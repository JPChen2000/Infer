// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "src/kernel/block_quantized_linear.h"
#include "src/quant/block_quantization.h"
#include "util/cpu_features.h"
#include "util/bf16.h"
#include "util/fp16.h"

namespace {

TEST(BlockQuantizationTest, Q8ZeroBlockRoundTripsWithReferenceScale) {
    const std::vector<float> source(32, 0.0f);
    std::vector<uint8_t> encoded(feather::quant::Q8_0RowBytes(32));
    ASSERT_TRUE(feather::quant::EncodeQ8_0(source.data(), 32, encoded.data(), encoded.size()));

    std::vector<float> decoded(32, 1.0f);
    ASSERT_TRUE(feather::quant::DecodeQ8_0(encoded.data(), encoded.size(), 32, decoded.data()));
    for (float value : decoded) EXPECT_FLOAT_EQ(value, 0.0f);
}

TEST(BlockQuantizationTest, Q4KDecodesEverySubBlock) {
    std::vector<float> source(256);
    for (size_t i = 0; i < source.size(); ++i) source[i] = std::sin(static_cast<float>(i) * 0.07f);
    std::vector<uint8_t> encoded(feather::quant::Q4_KRowBytes(256));
    ASSERT_TRUE(feather::quant::EncodeQ4_K(source.data(), 256, encoded.data(), encoded.size()));

    std::vector<float> decoded(256);
    ASSERT_TRUE(feather::quant::DecodeQ4_K(encoded.data(), encoded.size(), 256, decoded.data()));
    float max_error = 0.0f;
    for (size_t i = 0; i < source.size(); ++i) max_error = std::max(max_error, std::abs(source[i] - decoded[i]));
    EXPECT_LT(max_error, 0.20f);
}

TEST(BlockQuantizedLinearTest, CommonKernelComputesQ8Rows) {
    auto input = std::make_shared<feather::Tensor>();
    std::vector<float> input_values(32, 0.0f);
    input_values[0] = 1.0f; input_values[1] = -2.0f; input_values[2] = 0.5f; input_values[3] = 3.0f;
    input->Assign<float>(input_values, {1, 32});
    std::vector<float> weights(2 * 32, 0.0f);
    weights[0] = 1.0f; weights[1] = 2.0f; weights[2] = 3.0f; weights[3] = 4.0f;
    weights[32] = -1.0f; weights[33] = 0.5f; weights[34] = 2.0f; weights[35] = -3.0f;
    std::vector<uint8_t> packed(2 * feather::quant::Q8_0RowBytes(32));
    for (int row = 0; row < 2; ++row) {
        ASSERT_TRUE(feather::quant::EncodeQ8_0(weights.data() + row * 32, 32,
                                               packed.data() + row * feather::quant::Q8_0RowBytes(32),
                                               feather::quant::Q8_0RowBytes(32)));
    }
    auto weight = std::make_shared<feather::Tensor>();
    weight->Assign<uint8_t>(packed, {2, static_cast<int64_t>(feather::quant::Q8_0RowBytes(32))});
    auto output = std::make_shared<feather::Tensor>();
    feather::operators::BlockQuantizedLinearParam param;
    param.input = input; param.weight = weight; param.out = output; param.format = feather::quant::BlockQuantFormat::kQ8_0;
    param.k = 32; param.n = 2;
    auto kernel = feather::kernel::CreateBlockQuantizedLinearCommonKernel(feather::DataType::FP32);
    ASSERT_NE(kernel, nullptr);
    kernel->SetParamOwner(std::make_shared<feather::operators::BlockQuantizedLinearParam>(param));
    ASSERT_EQ(kernel->compute(), 0);
    ASSERT_EQ(output->dims().data(), std::vector<int64_t>({1, 2}));
    EXPECT_NEAR(output->data<float>()[0], 10.5f, 0.20f);
    EXPECT_NEAR(output->data<float>()[1], -10.0f, 0.20f);
}

}  // namespace

namespace {
using namespace feather;
using Param = operators::BlockQuantizedLinearParam;

std::unique_ptr<KernelBase> SelectX86(const Param& p, size_t workspace = size_t(-1),
                                   KernelFallbackPolicy policy = KernelFallbackPolicy::kRequireRequested) {
    kernel::EnsureBlockQuantizedLinearKernelsRegistered();
    KernelRequest request{DeviceType::X86, p.input->data_type(), DataLayout::ND,
                          "BlockQuantizedLinear", {p.input, p.weight, p.bias, p.out}, nullptr, workspace};
    auto result = KernelDispatcher::instance().create(request, policy);
    if (result) {
        result->SetParamOwner(std::make_shared<Param>(p));
        if (!KernelBase::FinalizeSelection(&result).ok()) return nullptr;
    }
    return result;
}

TEST(BlockQuantizedLinearX86Test, SignedQ8ExtremeWeightsAndFreshActivationRows) {
    if (!HostSupportsX86Kernels()) GTEST_SKIP();
    Param p;
    p.k = 256; p.n = 2;
    p.input = std::make_shared<Tensor>(); p.weight = std::make_shared<Tensor>(); p.out = std::make_shared<Tensor>();
    p.input->Assign<float>(std::vector<float>(256, 127.0f), {1, 1, 256});
    std::vector<uint8_t> weights(2 * 8 * 34);
    for (int c = 0; c < 2; ++c) for (int b = 0; b < 8; ++b) {
        auto* w = weights.data() + (c * 8 + b) * 34;
        w[0] = 0; w[1] = 0x3c; // half scale = 1
        for (int i = 0; i < 32; ++i) w[2+i] = c == 0 ? 128 : 127;
    }
    p.weight->Assign<uint8_t>(weights, {2, 272});
    auto native = SelectX86(p);
    ASSERT_NE(native, nullptr);
    EXPECT_EQ(native->device(), DeviceType::X86);
    ASSERT_EQ(native->compute(), 0);
    EXPECT_FLOAT_EQ(p.out->data<float>()[0], -4161536.0f);
    EXPECT_FLOAT_EQ(p.out->data<float>()[1], 4129024.0f);
    // Reusing workspace must not reuse the old quantized activation.
    p.input->Assign<float>(std::vector<float>(3 * 256, -127.0f), {1, 3, 256});
    ASSERT_EQ(native->compute(), 0);
    EXPECT_EQ(p.out->dims().data(), std::vector<int64_t>({1, 3, 2}));
    for (int r = 0; r < 3; ++r) {
        EXPECT_FLOAT_EQ(p.out->data<float>()[2*r], 4161536.0f);
        EXPECT_FLOAT_EQ(p.out->data<float>()[2*r+1], -4129024.0f);
    }
    // A rebound session shares weights but owns its activation/output buffers.
    auto other_input = std::make_shared<Tensor>();
    other_input->Assign<float>(std::vector<float>(256,0.0f),{256});
    auto other_output = std::make_shared<Tensor>();
    auto clone = native->Clone();
    ASSERT_NE(clone,nullptr);
    KernelBase::TensorBindings bindings{{p.input.get(),other_input},{p.weight.get(),p.weight},{p.out.get(),other_output}};
    ASSERT_TRUE(native->SnapshotParameters()(*clone,bindings).ok());
    ASSERT_EQ(clone->compute(),0);
    EXPECT_EQ(other_output->dims().data(),std::vector<int64_t>({2}));
    EXPECT_FLOAT_EQ(other_output->data<float>()[0],0.0f);
    ASSERT_EQ(native->compute(),0);
    EXPECT_FLOAT_EQ(p.out->data<float>()[0],4161536.0f);
}

TEST(BlockQuantizedLinearX86Test, EveryNonnegativeFiniteHalfScalePreservesItsExactValue) {
    if (!HostSupportsX86Kernels()) GTEST_SKIP();
    for (auto format : {quant::BlockQuantFormat::kQ8_0,quant::BlockQuantFormat::kQ4_K}) {
        Param p;
        p.format = format;
        p.k = format == quant::BlockQuantFormat::kQ8_0 ? 32 : 256;
        p.n = 0x7c00;  // Zero, all subnormals, and every positive normal FP16.
        p.input = std::make_shared<Tensor>();
        p.input->Assign<float>(std::vector<float>(p.k,127.0f),{1,p.k});
        p.weight = std::make_shared<Tensor>();
        p.out = std::make_shared<Tensor>();
        const size_t stride = quant::BlockQuantizedRowBytes(format,p.k);
        std::vector<uint8_t> weights(p.n*stride);
        for (int64_t c = 0; c < p.n; ++c) {
            auto* w = weights.data()+c*stride;
            w[0] = static_cast<uint8_t>(c);
            w[1] = static_cast<uint8_t>(c>>8);
            if (format == quant::BlockQuantFormat::kQ8_0) {
                std::fill(w+2,w+34,1);
            } else {
                // Every subblock has q=1, scale=1, minimum=0.
                for (int g = 0; g < 4; ++g) { w[4+g]=1; w[12+g]=1; }
                std::fill(w+16,w+144,0x11);
            }
        }
        p.weight->Assign<uint8_t>(weights,{p.n,static_cast<int64_t>(stride)});
        auto native = SelectX86(p);
        ASSERT_NE(native,nullptr);
        ASSERT_EQ(native->compute(),0);
        const float* actual = p.out->data<float>();
        for (int64_t c = 0; c < p.n; ++c) {
            // Both factors have few enough significant bits for an exact FP32
            // product, independently of SIMD reduction or activation rounding.
            const float expected = HalfToFloat(static_cast<uint16_t>(c)) * (p.k*127.0f);
            ASSERT_EQ(actual[c],expected) << "format=" << static_cast<int>(format) << " scale=" << c;
        }
    }
}

TEST(BlockQuantizedLinearX86Test, Q4KUsesAllScaleBitsAndMinimumCompensation) {
    if (!HostSupportsX86Kernels()) GTEST_SKIP();
    Param p;
    p.format = quant::BlockQuantFormat::kQ4_K; p.k = 256; p.n = 1;
    p.input = std::make_shared<Tensor>(); p.weight = std::make_shared<Tensor>(); p.out = std::make_shared<Tensor>();
    const float values[] = {127,-127,64,-64,32,-32,16,-16};
    std::vector<float> input(512);
    for (int g = 0; g < 8; ++g) for (int i = 0; i < 32; ++i) input[g*32+i] = values[g];
    p.input->Assign<float>(input, {2, 256});
    std::vector<uint8_t> weights(144, 0x21);
    const uint8_t header[] = {0,0x3c,0,0x38,65,66,195,196,66,131,132,197,16,15,240,239};
    std::copy(std::begin(header), std::end(header), weights.begin());
    p.weight->Assign<uint8_t>(weights, {1,144});
    auto native = SelectX86(p);
    ASSERT_NE(native, nullptr);
    ASSERT_EQ(native->compute(), 0);
    // Scales: 1,2,3,4,16,31,48,63; mins: 2,3,4,5,17,32,47,62.
    // q=1 in even groups and 2 in odd groups, d=1 and dmin=0.5.
    EXPECT_FLOAT_EQ(p.out->data<float>()[0], -94896.0f);
    EXPECT_FLOAT_EQ(p.out->data<float>()[1], 0.0f);
}

TEST(BlockQuantizedLinearX86Test, DtypesMatchCommonWithinActivationQuantizationError) {
    if (!HostSupportsX86Kernels()) GTEST_SKIP();
    for (auto format : {quant::BlockQuantFormat::kQ8_0, quant::BlockQuantFormat::kQ4_K}) {
        for (auto dtype : {DataType::FP32, DataType::FP16, DataType::BF16}) {
            SCOPED_TRACE(static_cast<int>(format));
            SCOPED_TRACE(static_cast<int>(dtype));
            // Enough channels to exercise the OpenMP output partition.
            constexpr int n = 385;
            Param p; p.format = format; p.k = 768; p.n = n;
            p.input = std::make_shared<Tensor>(); p.weight = std::make_shared<Tensor>();
            p.bias = std::make_shared<Tensor>(); p.out = std::make_shared<Tensor>();
            std::vector<float> input(3*768), weights(n*768), bias(n);
            for (size_t i=0;i<input.size();++i) input[i] = std::sin(i*0.137f)*0.8f;
            for (size_t i=0;i<weights.size();++i) weights[i] = std::cos(i*0.071f)*0.13f;
            for (size_t i=0;i<bias.size();++i) bias[i] = i*0.01f;
            auto assign = [dtype](Tensor& t, const std::vector<float>& v, std::vector<int64_t> shape) {
                if (dtype == DataType::FP32) t.Assign<float>(v, shape);
                else {
                    std::vector<uint16_t> bits(v.size());
                    for (size_t i=0;i<v.size();++i) bits[i] = dtype == DataType::FP16 ? FloatToHalf(v[i]) : FloatToBFloat16(v[i]);
                    t.Assign<uint16_t>(bits, shape); t.set_data_type(dtype);
                }
            };
            assign(*p.input, input, {1,3,768}); assign(*p.bias, bias, {n});
            size_t stride = quant::BlockQuantizedRowBytes(format, 768);
            std::vector<uint8_t> packed(n*stride);
            for (int c=0;c<n;++c) {
                ASSERT_TRUE(format == quant::BlockQuantFormat::kQ8_0
                    ? quant::EncodeQ8_0(weights.data()+c*768,768,packed.data()+c*stride,stride)
                    : quant::EncodeQ4_K(weights.data()+c*768,768,packed.data()+c*stride,stride));
            }
            p.weight->Assign<uint8_t>(packed, {n,static_cast<int64_t>(stride)});
            auto native = SelectX86(p);
            ASSERT_NE(native,nullptr);
            auto common_param = p; common_param.out = std::make_shared<Tensor>();
            auto common = kernel::CreateBlockQuantizedLinearCommonKernel(dtype);
            common->SetParamOwner(std::make_shared<Param>(common_param));
            ASSERT_EQ(native->compute(),0); ASSERT_EQ(common->compute(),0);
            auto read = [dtype](const Tensor& t,size_t i) {
                if (dtype == DataType::FP32) return t.data<float>()[i];
                auto b = static_cast<const uint16_t*>(t.raw_data())[i];
                return dtype == DataType::FP16 ? HalfToFloat(b) : BFloat16ToFloat(b);
            };
            EXPECT_EQ(p.out->data_type(),dtype);
            for (size_t i=0;i<3*n;++i) EXPECT_NEAR(read(*p.out,i),read(*common_param.out,i),0.05f);
            EXPECT_EQ(SelectX86(p,0),nullptr);
            auto fallback = SelectX86(p,0,KernelFallbackPolicy::kAllowCommon);
            ASSERT_NE(fallback,nullptr); EXPECT_EQ(fallback->device(),DeviceType::COMMON);
        }
    }
}

TEST(BlockQuantizedLinearX86Test, RejectsNonFiniteInputAndInvalidWeightScaleAtRuntime) {
    if (!HostSupportsX86Kernels()) GTEST_SKIP();
    for (auto format : {quant::BlockQuantFormat::kQ8_0,quant::BlockQuantFormat::kQ4_K}) {
        Param p; p.format=format; p.k=256; p.n=1;
        p.input=std::make_shared<Tensor>(); p.weight=std::make_shared<Tensor>(); p.out=std::make_shared<Tensor>();
        p.input->Assign<float>(std::vector<float>(256,1.0f),{1,256});
        const size_t stride=quant::BlockQuantizedRowBytes(format,256);
        std::vector<uint8_t> packed(stride,0);
        p.weight->Assign<uint8_t>(packed,{1,static_cast<int64_t>(stride)});
        auto native=SelectX86(p);
        ASSERT_NE(native,nullptr);
        ASSERT_EQ(native->compute(),0);
        p.input->mutable_data<float>()[0]=std::numeric_limits<float>::quiet_NaN();
        EXPECT_EQ(native->compute(),-1);
        p.input->mutable_data<float>()[0]=1.0f;
        packed[1]=0x7c; // Infinite FP16 scale.
        p.weight->Assign<uint8_t>(packed,{1,static_cast<int64_t>(stride)});
        EXPECT_EQ(native->compute(),-1);
        packed[1]=0xbc; // Negative scale.
        p.weight->Assign<uint8_t>(packed,{1,static_cast<int64_t>(stride)});
        EXPECT_EQ(native->compute(),-1);
        p.weight->ResetBuffer(std::make_shared<Buffer>(1),1);
        EXPECT_EQ(native->compute(),-1);
    }
}

TEST(BlockQuantizedLinearX86Test, VnniPreservesAvx2LanesForMixedSignsAndChannelTails) {
    if (!HostSupportsAvxVnni()) GTEST_SKIP();
    // A misplaced sign/byte pair changes FP32 accumulation across blocks.
    // Include all 256 weight codes, distinct scales, five input rows, four
    // channel tiles and a final single-channel tail.
    constexpr int k=1024, n=389, rows=5;
    Param p; p.k=k; p.n=n;
    p.input=std::make_shared<Tensor>(); p.weight=std::make_shared<Tensor>(); p.out=std::make_shared<Tensor>();
    std::vector<float> input(rows*k);
    for (size_t i=0;i<input.size();++i) input[i]=std::sin(i*0.137f)*3.0f;
    p.input->Assign<float>(input,{rows,k});
    const size_t stride=quant::Q8_0RowBytes(k);
    std::vector<uint8_t> weights(n*stride);
    for (int c=0;c<n;++c) for (int b=0;b<k/32;++b) {
        auto* w=weights.data()+c*stride+b*34;
        const uint16_t scale=0x2400+(c%16)*0x80+b;
        w[0]=static_cast<uint8_t>(scale); w[1]=static_cast<uint8_t>(scale>>8);
        for (int i=0;i<32;++i) w[i+2]=static_cast<uint8_t>(c*7+b*31+i*13);
    }
    p.weight->Assign<uint8_t>(weights,{n,static_cast<int64_t>(stride)});
    auto native=SelectX86(p);
    ASSERT_NE(native,nullptr);
    ASSERT_EQ(native->compute(),0);
    const std::vector<float> expected(p.out->data<float>(),p.out->data<float>()+rows*n);
    struct RestoreEnvironment {
        bool had_value=std::getenv("FEATHER_DISABLE_AVX_VNNI")!=nullptr;
        std::string value=had_value?std::getenv("FEATHER_DISABLE_AVX_VNNI"):"";
        ~RestoreEnvironment() {
            if (had_value) setenv("FEATHER_DISABLE_AVX_VNNI",value.c_str(),1);
            else unsetenv("FEATHER_DISABLE_AVX_VNNI");
        }
    } restore;
    setenv("FEATHER_DISABLE_AVX_VNNI","1",1);
    ASSERT_EQ(native->compute(),0);
    for (size_t i=0;i<expected.size();++i) ASSERT_EQ(p.out->data<float>()[i],expected[i]) << i;
}

TEST(BlockQuantizedLinearX86Test, ImmutableScaleValidationRefreshesAfterCopyOnWriteAndStorageReplacement) {
    if (!HostSupportsX86Kernels()) GTEST_SKIP();
    for (auto format : {quant::BlockQuantFormat::kQ8_0,quant::BlockQuantFormat::kQ4_K}) {
        Param p; p.format=format; p.k=256; p.n=5;
        p.input=std::make_shared<Tensor>(); p.weight=std::make_shared<Tensor>(); p.out=std::make_shared<Tensor>();
        p.input->Assign<float>(std::vector<float>(256,1.0f),{1,256});
        const size_t stride=quant::BlockQuantizedRowBytes(format,256);
        const std::vector<uint8_t> packed(p.n*stride,0);
        p.weight->Assign<uint8_t>(packed,{p.n,static_cast<int64_t>(stride)});
        const auto owner=std::make_shared<const std::vector<uint8_t>>(packed);
        p.weight->ResetBuffer(std::make_shared<Buffer>(owner->data(),owner->size(),owner),owner->size());
        p.weight->set_immutable(true);
        auto native=SelectX86(p);
        ASSERT_NE(native,nullptr);
        ASSERT_EQ(native->compute(),0);
        ASSERT_EQ(native->compute(),0);  // Reuse a validated immutable storage.
        // Version changes must invalidate validation, including the tail row.
        p.weight->mutable_data<uint8_t>()[4*stride+1]=0x7c;
        EXPECT_EQ((*owner)[4*stride+1],0);  // The mapped constant survives COW.
        p.weight->set_immutable(true);
        EXPECT_EQ(native->compute(),-1);
        p.weight->Assign<uint8_t>(packed,{p.n,static_cast<int64_t>(stride)});
        ASSERT_EQ(native->compute(),0);
        p.weight->ResetBuffer(std::make_shared<Buffer>(packed.size()),packed.size());
        std::copy(packed.begin(),packed.end(),p.weight->mutable_data<uint8_t>());
        ASSERT_EQ(native->compute(),0);
        if (format==quant::BlockQuantFormat::kQ4_K) {
            p.weight->mutable_data<uint8_t>()[4*stride+3]=0x7c;  // dmin is checked too.
            EXPECT_EQ(native->compute(),-1);
        }
    }
}

TEST(BlockQuantizedLinearX86Test, UnavailableCpuUsesCommonOnlyWhenFallbackIsAllowed) {
    // Also run in a separate process with FEATHER_DISABLE_X86=1.
    if (HostSupportsX86Kernels()) GTEST_SKIP();
    Param p; p.k=32; p.n=1;
    p.input=std::make_shared<Tensor>(); p.weight=std::make_shared<Tensor>(); p.out=std::make_shared<Tensor>();
    p.input->Assign<float>(std::vector<float>(32,1.0f),{1,32});
    p.weight->Assign<uint8_t>(std::vector<uint8_t>(34,0),{1,34});
    EXPECT_EQ(SelectX86(p),nullptr);
    auto fallback=SelectX86(p,size_t(-1),KernelFallbackPolicy::kAllowCommon);
    ASSERT_NE(fallback,nullptr);
    EXPECT_EQ(fallback->device(),DeviceType::COMMON);
    ASSERT_EQ(fallback->compute(),0);
    EXPECT_FLOAT_EQ(p.out->data<float>()[0],0.0f);
}
}  // namespace
