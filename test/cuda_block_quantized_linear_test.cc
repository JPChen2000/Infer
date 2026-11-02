// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include <gtest/gtest.h>

#ifdef FEATHER_WITH_CUDA
#include <cuda_runtime_api.h>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <tuple>
#include "core/backend.h"
#include "src/kernel/block_quantized_linear.h"
#include "src/kernel/cuda/runtime.h"
#include "src/operator/block_quantized_linear_op.h"
#include "util/bf16.h"
#include "util/fp16.h"

namespace {
using namespace feather;
using Param = operators::BlockQuantizedLinearParam;
using Format = quant::BlockQuantFormat;

std::shared_ptr<Tensor> Floating(DataType dtype, const std::vector<float>& values,
                                 const std::vector<int64_t>& shape) {
    auto tensor = std::make_shared<Tensor>();
    if (dtype == DataType::FP32) tensor->Assign<float>(values, shape);
    else if (dtype == DataType::FP16) {
        std::vector<uint16_t> bits;
        for (float value : values) bits.push_back(FloatToHalf(value));
        tensor->Assign<uint16_t>(bits, shape);
    } else {
        std::vector<BFloat16> bits;
        for (float value : values) bits.push_back({FloatToBFloat16(value)});
        tensor->Assign<BFloat16>(bits, shape);
    }
    return tensor;
}

float Value(const Tensor& tensor, size_t i) {
    if (tensor.data_type() == DataType::FP32) return tensor.data<float>()[i];
    if (tensor.data_type() == DataType::FP16) return HalfToFloat(tensor.data<uint16_t>()[i]);
    return BFloat16ToFloat(tensor.data<BFloat16>()[i].bits);
}

Param Fixture(DataType dtype, Format format, int64_t rows, bool bias) {
    Param p;
    p.format = format; p.k = 512; p.n = 5;  // Multiple blocks and a partial output warp group.
    std::vector<float> inputs(rows * p.k), weights(p.n * p.k);
    for (size_t i = 0; i < inputs.size(); ++i) inputs[i] = std::sin(i * .17f) * .5f;
    for (size_t i = 0; i < weights.size(); ++i) weights[i] = std::cos(i * .07f) * .25f;
    p.input = Floating(dtype, inputs, {1, rows, p.k});
    p.out = Floating(dtype, std::vector<float>(rows * p.n), {1, rows, p.n});
    const size_t stride = quant::BlockQuantizedRowBytes(format, p.k);
    std::vector<uint8_t> packed(p.n * stride);
    for (int64_t c = 0; c < p.n; ++c) {
        const bool ok = format == Format::kQ8_0
            ? quant::EncodeQ8_0(weights.data() + c*p.k, p.k, packed.data() + c*stride, stride)
            : quant::EncodeQ4_K(weights.data() + c*p.k, p.k, packed.data() + c*stride, stride);
        EXPECT_TRUE(ok);
    }
    if (format == Format::kQ8_0) packed[2] = 128;  // Signed -128 must survive device unpacking.
    p.weight = std::make_shared<Tensor>();
    p.weight->Assign<uint8_t>(packed, {p.n, static_cast<int64_t>(stride)});
    p.weight->set_immutable(true);
    if (bias) p.bias = Floating(dtype, {.25f, -.5f, 0.f, .1f, -.1f}, {p.n});
    return p;
}

std::unique_ptr<KernelBase> Native(const Param& p) {
    KernelRequest request{DeviceType::CUDA, p.input->data_type(), DataLayout::ND,
                          "BlockQuantizedLinear", {p.input, p.weight, p.bias, p.out}};
    auto result = KernelDispatcher::instance().create(request, KernelFallbackPolicy::kRequireRequested);
    if (result) {
        result->SetParamOwner(std::make_shared<Param>(p));
        if (!KernelBase::FinalizeSelection(&result).ok()) return nullptr;
    }
    return result;
}

// Include outliers, zeros, a partial output tile, signed -128, and every
// part of the Q4 six-bit scale/minimum header. Both packed variants must
// retain the original scalar CUDA kernel's output bits.
const int kQ4Scales[] = {0,1,15,16,31,32,47,63};
const int kQ4Minima[] = {63,47,32,31,16,15,1,0};
Param PackedFixture(Format format) {
    Param p;
    p.format = format; p.k = 512; p.n = 129;
    std::vector<float> values(4*p.k), bias(p.n);
    for (int64_t i = 0; i < p.k; ++i) {
        values[i] = i%32 == 0 ? 127.f : static_cast<float>(i%31-15)*.125f;
        values[2*p.k+i] = std::sin(i*.17f)*.5f;
        values[3*p.k+i] = -.125f;
    }
    for (int64_t c = 0; c < p.n; ++c) bias[c] = (c%7-3)*.125f;
    p.input = Floating(DataType::BF16, values, {1,4,p.k});
    p.bias = Floating(DataType::BF16, bias, {p.n});
    p.out = Floating(DataType::BF16, std::vector<float>(4*p.n), {1,4,p.n});
    const size_t stride = quant::BlockQuantizedRowBytes(format, p.k);
    std::vector<uint8_t> packed(p.n*stride);
    const bool q8 = format == Format::kQ8_0;
    const int block_size = q8 ? 32 : 256, block_bytes = q8 ? 34 : 144;
    for (int64_t c = 0; c < p.n; ++c) for (int b = 0; b < p.k/block_size; ++b) {
        auto* w = packed.data()+c*stride+b*block_bytes;
        const uint16_t d = FloatToHalf((c+b)%7 == 6 ? 0.f : .03125f);
        std::memcpy(w, &d, 2);
        if (q8) {
            for (int j = 0; j < 32; ++j) w[2+j] = static_cast<uint8_t>((j*19+c*7+b*3)%256);
            w[2] = 128;
        } else {
            const uint16_t dmin = FloatToHalf(.015625f);
            std::memcpy(w+2, &dmin, 2);
            for (int g = 0; g < 4; ++g) {
                const int lo = (g+c)%8, hi = (g+4+c)%8;
                w[4+g] = kQ4Scales[lo] | ((kQ4Scales[hi]>>4)<<6);
                w[8+g] = kQ4Minima[lo] | ((kQ4Minima[hi]>>4)<<6);
                w[12+g] = (kQ4Scales[hi]&15) | ((kQ4Minima[hi]&15)<<4);
            }
            for (int g = 0; g < 8; ++g) for (int j = 0; j < 32; ++j)
                w[16+(g/2)*32+j] |= ((j*3+c+b)%16) << (4*(g%2));
        }
    }
    p.weight = std::make_shared<Tensor>();
    p.weight->Assign<uint8_t>(packed, {p.n,static_cast<int64_t>(stride)});
    p.weight->set_immutable(true);
    return p;
}

TEST(CudaBlockQuantizedPackedTest, ExceptionalActivationBlocksKeepFloatingSemantics) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP();
    for (const auto format : {Format::kQ8_0, Format::kQ4_K}) {
        SCOPED_TRACE(static_cast<int>(format));
        auto backend = CreateBackendContext();
        auto scope = backend->Enter();
        auto p = PackedFixture(format);
        std::vector<float> inputs(4*p.k);
        inputs[0] = std::numeric_limits<float>::quiet_NaN();
        inputs[p.k] = std::numeric_limits<float>::infinity();
        for (int64_t i = 0; i < p.k; ++i) {
            inputs[2*p.k+i] = 0x1p-130f;
            inputs[3*p.k+i] = BFloat16ToFloat(0x7f7f);
        }
        p.input = Floating(DataType::BF16,inputs,{1,4,p.k});
        p.bias = Floating(DataType::BF16,std::vector<float>(p.n),{p.n});
        // A zero-weight channel stays zero for finite input even when the
        // sum of 32 individually finite activations overflows FP32.
        const size_t stride = quant::BlockQuantizedRowBytes(format,p.k);
        std::memset(p.weight->mutable_data<uint8_t>(),0,stride);
        p.weight->set_immutable(true);
        auto reference = p;
        reference.out = std::make_shared<Tensor>();
        auto common = kernel::CreateBlockQuantizedLinearCommonKernel(DataType::BF16);
        common->SetParamOwner(std::make_shared<Param>(reference));
        auto native = Native(p);
        ASSERT_NE(native,nullptr);
        ASSERT_EQ(common->compute(),0);
        ASSERT_EQ(native->compute(),0);
        for (int64_t r = 0; r < 4; ++r) for (int64_t c = 0; c < (r == 3 ? 1 : p.n); ++c) {
            const int64_t i = r*p.n+c;
            const float expected = Value(*reference.out,i), actual = Value(*p.out,i);
            if (std::isnan(expected)) ASSERT_TRUE(std::isnan(actual)) << i;
            else if (std::isinf(expected)) ASSERT_EQ(actual,expected) << i;
            else ASSERT_NEAR(actual,expected,.016f*std::abs(expected)+std::numeric_limits<float>::denorm_min()) << i;
        }
    }
}

TEST(CudaBlockQuantizedPackedTest, ScaleProductsPreserveZeroAndSubnormalResults) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP();
    for (const auto format : {Format::kQ8_0, Format::kQ4_K}) for (const bool large : {true,false}) {
        SCOPED_TRACE(static_cast<int>(format));
        SCOPED_TRACE(large);
        auto backend = CreateBackendContext();
        auto scope = backend->Enter();
        auto p = PackedFixture(format);
        std::vector<float> inputs(p.k,large ? 0.f : std::numeric_limits<float>::min()*127.f);
        if (large) for (int64_t i = 0; i < p.k; i += 32) {
            inputs[i] = BFloat16ToFloat(0x7f7f);
            inputs[i+16] = -inputs[i];  // FP32 activation sum cancels without overflowing.
        }
        p.input = Floating(DataType::BF16,inputs,{1,1,p.k});
        p.bias = Floating(DataType::BF16,std::vector<float>(p.n),{p.n});
        const size_t stride = quant::BlockQuantizedRowBytes(format,p.k);
        std::vector<uint8_t> packed(p.n*stride);
        const int bytes = format == Format::kQ8_0 ? 34 : 144;
        for (size_t start = 0; start < packed.size(); start += bytes) {
            auto* w = packed.data()+start;
            const uint16_t scale = large ? FloatToHalf(65504.f) : 1;  // Smallest finite half scale.
            std::memcpy(w,&scale,2);
            if (format == Format::kQ8_0) std::memset(w+2,large ? 0 : 127,32);
            else {
                std::memset(w+4,255,4);
                std::memset(w+12,15,4);  // All eight group scales = 63, minima = 0.
                std::memset(w+16,large ? 0 : 255,128);
            }
        }
        p.weight->Assign<uint8_t>(packed,{p.n,static_cast<int64_t>(stride)});
        p.weight->set_immutable(true);
        auto reference = p;
        reference.out = std::make_shared<Tensor>();
        auto common = kernel::CreateBlockQuantizedLinearCommonKernel(DataType::BF16);
        common->SetParamOwner(std::make_shared<Param>(reference));
        auto native = Native(p);
        ASSERT_NE(native,nullptr);
        ASSERT_EQ(common->compute(),0);
        ASSERT_EQ(native->compute(),0);
        for (int64_t i = 0; i < p.n; ++i) {
            const float expected = Value(*reference.out,i);
            ASSERT_TRUE(std::isfinite(expected));
            if (!large) ASSERT_GT(expected,0);
            ASSERT_NEAR(Value(*p.out,i),expected,.016f*std::abs(expected)+BFloat16ToFloat(1)) << i;
        }
    }
}

class ProjectionMode {
 public:
    explicit ProjectionMode(const char* value) {
        if (const char* previous = std::getenv("FEATHER_CUDA_BLOCK_QUANTIZED_LINEAR")) {
            had_value_ = true; previous_ = previous;
        }
        if (value) setenv("FEATHER_CUDA_BLOCK_QUANTIZED_LINEAR",value,1);
        else unsetenv("FEATHER_CUDA_BLOCK_QUANTIZED_LINEAR");
    }
    ~ProjectionMode() {
        if (had_value_) setenv("FEATHER_CUDA_BLOCK_QUANTIZED_LINEAR",previous_.c_str(),1);
        else unsetenv("FEATHER_CUDA_BLOCK_QUANTIZED_LINEAR");
    }
 private:
    bool had_value_{false};
    std::string previous_;
};

TEST(CudaBlockQuantizedPackedTest, PreservesScalarBitsWithFreshInputsAndChannelTails) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP();
    for (const auto format : {Format::kQ8_0, Format::kQ4_K})
    for (const auto dtype : {DataType::FP32, DataType::FP16, DataType::BF16}) {
        SCOPED_TRACE(static_cast<int>(format));
        SCOPED_TRACE(static_cast<int>(dtype));
        auto backend = CreateBackendContext();
        auto scope = backend->Enter();
        auto p = PackedFixture(format);
        std::vector<float> values(p.input->numel()), bias(p.n);
        for (size_t i = 0; i < values.size(); ++i) values[i] = Value(*p.input,i);
        for (int64_t c = 0; c < p.n; ++c) bias[c] = Value(*p.bias,c);
        p.input = Floating(dtype,values,{1,4,p.k});
        p.bias = Floating(dtype,bias,{p.n});
        p.out = Floating(dtype,std::vector<float>(4*p.n),{1,4,p.n});
        auto native = Native(p);
        ASSERT_NE(native,nullptr);
        for (int run = 0; run < 2; ++run) {
            { ProjectionMode scalar("scalar"); ASSERT_EQ(native->compute(),0); }
            const auto* data = static_cast<const uint8_t*>(p.out->raw_data());
            const std::vector<uint8_t> expected(data,data+p.out->numel()*(dtype == DataType::FP32 ? 4 : 2));
            for (const char* mode : {static_cast<const char*>(nullptr),"packed2","packed4"}) {
                SCOPED_TRACE(mode ? mode : "automatic");
                ProjectionMode selected(mode);
                ASSERT_EQ(native->compute(),0);
                EXPECT_EQ(std::memcmp(p.out->raw_data(),expected.data(),expected.size()),0);
            }
            for (auto& value : values) value = -value*.5f;
            auto replacement = Floating(dtype,values,{1,4,p.k});
            std::memcpy(p.input->mutable_data(p.input->memory_size()),replacement->raw_data(),p.input->memory_size());
            if (run == 0) p.input->Resize({1,1,p.k});
            backend->HostWritten(*p.input);
        }
    }
}

TEST(CudaBlockQuantizedPackedTest, CapturedVariantsPreserveScalarBitsAfterInputUpload) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP();
    for (const auto format : {Format::kQ8_0,Format::kQ4_K})
    for (const char* mode : {"packed2","packed4"}) {
        SCOPED_TRACE(static_cast<int>(format));
        SCOPED_TRACE(mode);
        ProjectionMode selected(mode);
        auto backend = CreateBackendContext();
        auto scope = backend->Enter();
        auto p = PackedFixture(format);
        auto native = Native(p);
        ASSERT_NE(native,nullptr);
        auto reference = p;
        reference.out = std::make_shared<Tensor>();
        auto reference_native = Native(reference);
        ASSERT_NE(reference_native,nullptr);
        kernel::cuda_detail::DeferredHostSyncScope deferred;
        ASSERT_EQ(native->compute(),0);
        ASSERT_TRUE(backend->Synchronize().ok());
        std::unique_ptr<ExecutionCapture> capture;
        ASSERT_TRUE(backend->Capture([&] {
            return native->compute() == 0 ? Status::Ok() : Status::Error(StatusCode::kExecutionFailed,"packed projection");
        },&capture).ok());
        for (int run = 0; run < 2; ++run) {
            auto* values = p.input->mutable_data<BFloat16>();
            for (int64_t i = 0; i < p.input->numel(); ++i)
                values[i].bits = FloatToBFloat16((i%32 == 0 ? 127.f : (i%31-15)*.125f)*(run == 0 ? 1.f : -.5f));
            backend->HostWritten(*p.input);
            { ProjectionMode scalar("scalar"); ASSERT_EQ(reference_native->compute(),0); }
            ASSERT_EQ(kernel::cuda_detail::SyncTensorToHost(reference.out.get(),reference.out->memory_size(),reference.out->raw_data()),0);
            const auto* raw = static_cast<const uint8_t*>(reference.out->raw_data());
            const std::vector<uint8_t> expected(raw,raw+reference.out->numel()*2);
            ASSERT_TRUE(capture->Launch().ok());
            ASSERT_EQ(kernel::cuda_detail::SyncTensorToHost(p.out.get(),p.out->memory_size(),p.out->raw_data()),0);
            EXPECT_EQ(std::memcmp(p.out->raw_data(),expected.data(),expected.size()),0);
        }
    }
}

class CudaBlockQuantizedLinearTest : public testing::TestWithParam<std::tuple<DataType, Format>> {
    void SetUp() override {
        int count = 0;
        if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) GTEST_SKIP() << "CUDA device unavailable";
    }
};

TEST_P(CudaBlockQuantizedLinearTest, NativeDecodeAndPrefillMatchCommonWithFreshActivations) {
    auto backend = CreateBackendContext();
    auto scope = backend->Enter();
    const auto [dtype, format] = GetParam();
    for (int64_t rows : {1, 4}) for (bool bias : {false, true}) {
        auto p = Fixture(dtype, format, rows, bias);
        auto native = Native(p);
        ASSERT_NE(native, nullptr) << "CUDA quantized projection must not fall back to Common";
        ASSERT_EQ(native->device(), DeviceType::CUDA);
        ASSERT_EQ(native->Prepare(), 0);
        auto reference = p;
        reference.out = Floating(dtype, std::vector<float>(rows*p.n), {1, rows, p.n});
        auto common = kernel::CreateBlockQuantizedLinearCommonKernel(dtype);
        common->SetParamOwner(std::make_shared<Param>(reference));
        for (int run = 0; run < 2; ++run) {
            ASSERT_EQ(common->compute(), 0);
            ASSERT_EQ(native->compute(), 0);
            for (int64_t i = 0; i < rows*p.n; ++i) {
                const float expected = Value(*reference.out, i);
                const float tolerance = dtype == DataType::BF16 ? .016f : dtype == DataType::FP16 ? .002f : .00005f;
                EXPECT_NEAR(Value(*p.out, i), expected, tolerance * (1.f + std::abs(expected))) << i;
            }
            // The second invocation must observe a new storage version and signs.
            auto replacement = Floating(dtype, std::vector<float>(rows*p.k, -.125f), {1, rows, p.k});
            std::memcpy(p.input->mutable_data(p.input->memory_size()), replacement->raw_data(), p.input->memory_size());
            backend->HostWritten(*p.input);
        }
    }
}

TEST_P(CudaBlockQuantizedLinearTest, RejectsInvalidScaleAfterImmutableCopyOnWrite) {
    auto backend = CreateBackendContext();
    auto scope = backend->Enter();
    const auto [dtype, format] = GetParam();
    auto p = Fixture(dtype, format, 1, false);
    const auto* original = p.weight->data<uint8_t>();
    const auto owner = std::make_shared<const std::vector<uint8_t>>(original, original + p.weight->numel());
    p.weight->ResetBuffer(std::make_shared<Buffer>(owner->data(), owner->size(), owner), owner->size());
    ASSERT_TRUE(p.weight->storage()->read_only());
    auto native = Native(p);
    ASSERT_NE(native, nullptr);
    ASSERT_EQ(native->Prepare(), 0);
    ASSERT_EQ(native->compute(), 0);
    auto* packed = p.weight->mutable_data<uint8_t>();
    packed[0] = 0; packed[1] = 0x7c;  // Non-finite half scale.
    EXPECT_NE(p.weight->raw_data(), owner->data());
    EXPECT_NE((*owner)[1], 0x7c);  // The read-only source survives COW.
    p.weight->set_immutable(true);
    EXPECT_NE(native->compute(), 0);
    packed = p.weight->mutable_data<uint8_t>();
    packed[0] = 0; packed[1] = 0xbc;  // Negative scale.
    EXPECT_NE(native->compute(), 0);
    p.weight->Assign<uint8_t>(*owner, {p.n, static_cast<int64_t>(owner->size()/p.n)});
    p.weight->set_immutable(true);
    ASSERT_EQ(native->compute(), 0);  // New valid storage must replace the rejected view.
    if (format == Format::kQ4_K) {
        p.weight->mutable_data<uint8_t>()[3] = 0x7c;  // dmin must also be finite.
        EXPECT_NE(native->compute(), 0);
    }
}

TEST_P(CudaBlockQuantizedLinearTest, CapturedReplayStaysOnDeviceAndReadsUploadedInput) {
    auto backend = CreateBackendContext();
    auto scope = backend->Enter();
    const auto [dtype, format] = GetParam();
    auto p = Fixture(dtype, format, 1, false);
    auto native = Native(p);
    ASSERT_NE(native, nullptr);
    ASSERT_EQ(native->Prepare(), 0);
    kernel::cuda_detail::DeferredHostSyncScope deferred;
    ASSERT_EQ(native->compute(), 0);
    ASSERT_TRUE(backend->Synchronize().ok());
    std::unique_ptr<ExecutionCapture> capture;
    ASSERT_TRUE(backend->Capture([&] {
        return native->compute() == 0 ? Status::Ok() : Status::Error(StatusCode::kExecutionFailed, "projection");
    }, &capture).ok());
    ASSERT_NE(capture, nullptr);
    auto reference = p;
    reference.out = Floating(dtype, std::vector<float>(p.n), {1, 1, p.n});
    auto common = kernel::CreateBlockQuantizedLinearCommonKernel(dtype);
    common->SetParamOwner(std::make_shared<Param>(reference));
    for (int run = 0; run < 2; ++run) {
        auto values = Floating(dtype, std::vector<float>(p.k, run == 0 ? .25f : -.5f), {1,1,p.k});
        std::memcpy(p.input->mutable_data(p.input->memory_size()), values->raw_data(), p.input->memory_size());
        backend->HostWritten(*p.input);
        void* input_device = nullptr;
        ASSERT_EQ(kernel::cuda_detail::AcquireTensorDevice(p.input.get(), p.input->memory_size(), p.input->raw_data(), &input_device), 0);
        ASSERT_TRUE(capture->Launch().ok());
        ASSERT_EQ(kernel::cuda_detail::SyncTensorToHost(p.out.get(), p.out->memory_size(), p.out->raw_data()), 0);
        ASSERT_EQ(common->compute(), 0);
        for (int64_t i=0; i<p.n; ++i)
            EXPECT_NEAR(Value(*p.out,i), Value(*reference.out,i), .016f*(1.f+std::abs(Value(*reference.out,i))));
    }
}

INSTANTIATE_TEST_SUITE_P(FormatsAndTypes, CudaBlockQuantizedLinearTest,
    testing::Combine(testing::Values(DataType::FP32, DataType::FP16, DataType::BF16),
                     testing::Values(Format::kQ8_0, Format::kQ4_K)));
}  // namespace
#endif
