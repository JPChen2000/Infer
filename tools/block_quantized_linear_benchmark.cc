// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
// Usage: block_quantized_linear_benchmark [M K N iterations]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

#include "src/kernel/block_quantized_linear.h"
#include "src/kernel/x86/linear.h"
#include "util/bf16.h"
#include "util/cpu_features.h"

namespace {
using namespace feather;
using Clock = std::chrono::steady_clock;
template <class F> double Measure(F run, int iterations) {
    for (int i=0;i<3;++i) if (run()!=0) throw std::runtime_error("kernel failed");
    std::vector<double> times;
    for (int i=0;i<iterations;++i) {
        const auto start=Clock::now();
        if (run()!=0) throw std::runtime_error("kernel failed");
        times.push_back(std::chrono::duration<double,std::milli>(Clock::now()-start).count());
    }
    std::sort(times.begin(),times.end()); return times[times.size()/2];
}
}

int main(int argc,char** argv) try {
    using namespace feather;
    if (!HostSupportsX86Kernels()) throw std::runtime_error("AVX2/FMA/F16C required");
    const int64_t m=argc>1?std::stoll(argv[1]):1,k=argc>2?std::stoll(argv[2]):1024,n=argc>3?std::stoll(argv[3]):3584;
    const int iterations=argc>4?std::stoi(argv[4]):21;
    size_t input_bytes,weight_bytes,output_bytes;
    if (m<=0 || k<=0 || n<=0 || iterations<=0 || !quant::Q4_KRowBytes(k) ||
        !CheckedTensorBytes({m,k},DataType::BF16,&input_bytes) ||
        !CheckedTensorBytes({n,k},DataType::FP32,&weight_bytes) ||
        !CheckedTensorBytes({m,n},DataType::BF16,&output_bytes)) throw std::runtime_error("invalid dimensions");
    std::mt19937 rng(42); std::normal_distribution<float> normal;
    std::vector<uint16_t> input(input_bytes/2),bf16_weights(weight_bytes/4),bf16_output(output_bytes/2);
    std::vector<float> weights(weight_bytes/4);
    for (auto& v:input) v=FloatToBFloat16(normal(rng));
    for (size_t i=0;i<weights.size();++i) {
        bf16_weights[i]=FloatToBFloat16(normal(rng)*0.02f);
        weights[i]=BFloat16ToFloat(bf16_weights[i]);
    }
    auto x=std::make_shared<Tensor>(); x->Assign<uint16_t>(input,{m,k}); x->set_data_type(DataType::BF16);
    kernel::EnsureBlockQuantizedLinearKernelsRegistered();
    std::cout<<"format,backend,M,K,N,median_ms,relative_rmse_vs_common,max_error_vs_common\n";
    for (auto format:{quant::BlockQuantFormat::kQ8_0,quant::BlockQuantFormat::kQ4_K}) {
        const size_t stride=quant::BlockQuantizedRowBytes(format,k);
        std::vector<uint8_t> packed(n*stride);
        for (int64_t c=0;c<n;++c) {
            const bool ok=format==quant::BlockQuantFormat::kQ8_0
                ? quant::EncodeQ8_0(weights.data()+c*k,k,packed.data()+c*stride,stride)
                : quant::EncodeQ4_K(weights.data()+c*k,k,packed.data()+c*stride,stride);
            if (!ok) throw std::runtime_error("encode failed");
        }
        operators::BlockQuantizedLinearParam p; p.input=x; p.weight=std::make_shared<Tensor>();
        p.weight->Assign<uint8_t>(packed,{n,static_cast<int64_t>(stride)});
        p.weight->set_immutable(true);  // Match loaded model constants and their validation cache.
        p.k=k; p.n=n; p.format=format; p.out=std::make_shared<Tensor>();
        auto reference=kernel::CreateBlockQuantizedLinearCommonKernel(DataType::BF16);
        reference->SetParamOwner(std::make_shared<operators::BlockQuantizedLinearParam>(p));
        const double common_ms=Measure([&]{return reference->compute();},iterations);
        auto expected=p.out;
        p.out=std::make_shared<Tensor>();
        auto native=KernelDispatcher::instance().create(DeviceType::X86,DataType::BF16,"BlockQuantizedLinear");
        if (!native) throw std::runtime_error("no x86 candidate");
        native->SetParamOwner(std::make_shared<operators::BlockQuantizedLinearParam>(p));
        if (!KernelBase::FinalizeSelection(&native).ok() || native->device()!=DeviceType::X86)
            throw std::runtime_error("no native x86 candidate");
        const double native_ms=Measure([&]{return native->compute();},iterations);
        double error=0,squares=0,max_error=0;
        for (size_t i=0;i<bf16_output.size();++i) {
            const double ref=BFloat16ToFloat(static_cast<const uint16_t*>(expected->raw_data())[i]);
            const double got=BFloat16ToFloat(static_cast<const uint16_t*>(p.out->raw_data())[i]);
            error+=(got-ref)*(got-ref); squares+=ref*ref; max_error=std::max(max_error,std::abs(got-ref));
        }
        const char* name=format==quant::BlockQuantFormat::kQ8_0?"q8_0":"q4_k";
        std::cout<<name<<",common,"<<m<<','<<k<<','<<n<<','<<common_ms<<",0,0\n"
                 <<name<<",x86,"<<m<<','<<k<<','<<n<<','<<native_ms<<','<<std::sqrt(error/std::max(squares,1e-30))<<','<<max_error<<'\n';
    }
    // Prepared BF16 projection is a useful speed baseline; packing is outside
    // timing, just as model weight loading and quantization are outside timing.
    kernel::x86::PackedBf16TransposedRhs rhs;
    if (!rhs.Pack(bf16_weights.data(),k,n)) throw std::runtime_error("BF16 packing failed");
    kernel::x86::Bf16LinearWorkspace workspace;
    const double bf16_ms=Measure([&]{
        if (m==1) return kernel::x86::ComputeLinearRowMajorX86Bf16PackedTransposedRhs(
            input.data(),bf16_weights.data(),rhs,nullptr,m,k,n,kernel::x86::LinearBiasType::kNone,
            1.0f,0.0f,bf16_output.data(),&workspace);
        return kernel::x86::ComputeLinearRowMajorX86Bf16TransposedRhs(
            input.data(),bf16_weights.data(),nullptr,m,k,n,kernel::x86::LinearBiasType::kNone,
            1.0f,0.0f,bf16_output.data(),&workspace);
    },iterations);
    std::cout<<"bf16,x86,"<<m<<','<<k<<','<<n<<','<<bf16_ms<<",n/a,n/a\n";
    return 0;
} catch (const std::exception& error) { std::cerr<<error.what()<<'\n'; return 1; }
