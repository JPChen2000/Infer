// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include "src/operator/qwen_fused_ops.h"
#include "core/kernel.h"
#include "src/kernel/cuda/kernel_io.cuh"

namespace feather::kernel {
namespace {
using namespace cuda_detail;

template <typename T>
__global__ void QwenL2NormCuda(const T* input, const float* epsilon, float* out, int64_t hidden) {
    extern __shared__ float squares[];
    const int64_t base = static_cast<int64_t>(blockIdx.x) * hidden;
    for (int64_t col = threadIdx.x; col < hidden; col += blockDim.x) {
        const float x = ReadDevice(input, base+col);
        squares[col] = __fmul_rn(x,x);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        // Retain the original ReduceSum's left-to-right FP32 accumulation.
        float sum = 0.f;
        for (int64_t col = 0; col < hidden; ++col) sum = __fadd_rn(sum,squares[col]);
        squares[0] = sqrtf(sum+epsilon[0]);
    }
    __syncthreads();
    for (int64_t col = threadIdx.x; col < hidden; col += blockDim.x)
        out[base+col] = ReadDevice(input,base+col)/squares[0];
}

__device__ float RoundBf16(float x) {
    BFloat16 temporary;
    WriteDevice(&temporary,0,x);
    return ReadDevice(&temporary,0);
}
__global__ void QwenDecayCuda(const BFloat16* input, const BFloat16* dt, const float* a_log,
                              float* out, int64_t count, int64_t heads) {
    const int64_t index = static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (index >= count) return;
    const int64_t head = index%heads;
    const float x = __fadd_rn(ReadDevice(input,index),ReadDevice(dt,head));
    // Retain FP32 stores between Add, Softplus, Exp/Neg and Mul. Explicit
    // rounded operations prevent contraction across those original boundaries.
    const float softplus = __fadd_rn(fmaxf(x,0.f),log1pf(expf(-fabsf(x))));
    const float negative = -expf(a_log[head]);
    out[index] = expf(__fmul_rn(softplus,negative));
}
template <typename T>
__global__ void QwenGatedRmsNormCuda(const T* input, const float* weight, const float* epsilon,
                                     const BFloat16* gate, BFloat16* out, int64_t hidden) {
    __shared__ float partial[256];
    const int lane = threadIdx.x;
    const int64_t base = static_cast<int64_t>(blockIdx.x)*hidden;
    float sum = 0.f;
    for (int64_t col = lane; col < hidden; col += blockDim.x) {
        const float x = RoundBf16(ReadDevice(input,base+col));
        sum += x*x;
    }
    partial[lane] = sum;
    __syncthreads();
    // Identical per-thread sums and reduction tree to QwenRmsNormKernelCuda.
    if (lane < 32) {
        float a = partial[lane]+partial[lane+128];
        float b = partial[lane+32]+partial[lane+160];
        const float c = partial[lane+64]+partial[lane+192];
        const float d = partial[lane+96]+partial[lane+224];
        a += c; b += d; a += b;
        for (int delta = 16; delta; delta /= 2) a += __shfl_down_sync(0xffffffffu,a,delta);
        if (lane == 0) partial[0] = rsqrtf(a/static_cast<float>(hidden)+epsilon[0]);
    }
    __syncthreads();
    for (int64_t col = lane; col < hidden; col += blockDim.x) {
        const float x = RoundBf16(ReadDevice(input,base+col));
        const float scale = __fadd_rn(weight[col],0.f);
        const float normalized = __fmul_rn(__fmul_rn(x,partial[0]),scale);
        const float z = ReadDevice(gate,base+col);
        const float activation = z/(1.f+__expf(-z));
        WriteDevice(out,base+col,__fmul_rn(normalized,activation));
    }
}
__global__ void QwenCausalConvSiluCuda(const BFloat16* state, const BFloat16* input,
                                      const BFloat16* weight, BFloat16* out, BFloat16* next,
                                      int64_t channels, int64_t tokens) {
    const int64_t c = static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (c >= channels) return;
    float a = ReadDevice(state,c*3), b = ReadDevice(state,c*3+1), d = ReadDevice(state,c*3+2);
    const float w0 = ReadDevice(weight,c*4), w1 = ReadDevice(weight,c*4+1);
    const float w2 = ReadDevice(weight,c*4+2), w3 = ReadDevice(weight,c*4+3);
    for (int64_t t = 0; t < tokens; ++t) {
        const float x = ReadDevice(input,t*channels+c);
        // Match Conv2D's FP32 accumulation and its BF16 output boundary
        // before applying the existing direct SiLU formula.
        float value = 0.f;
        value += a*w0; value += b*w1; value += d*w2; value += x*w3;
        value = RoundBf16(value);
        WriteDevice(out,t*channels+c,value/(1.f+__expf(-value)));
        a = b; b = d; d = x;
    }
    // One thread owns an entire history, so the final store also supports
    // exact state/next-state device aliasing without cross-thread races.
    WriteDevice(next,c*3,a); WriteDevice(next,c*3+1,b); WriteDevice(next,c*3+2,d);
}
__global__ void QwenRotaryCuda(const BFloat16* input, const BFloat16* cosine, const BFloat16* sine,
                               BFloat16* out, int64_t count, int64_t hidden, int64_t rotary, int64_t tokens) {
    const int64_t index = static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (index >= count) return;
    const int64_t col = index%hidden;
    if (col >= rotary) { out[index] = input[index]; return; }
    const int64_t trig = ((index/hidden)%tokens)*rotary+col;
    const int64_t partner = index+(col < rotary/2 ? rotary/2 : -rotary/2);
    const float rotated = col < rotary/2 ? -ReadDevice(input,partner) : ReadDevice(input,partner);
    // The atomic graph rounds each product before adding them in BF16.
    const float a = RoundBf16(__fmul_rn(ReadDevice(input,index),ReadDevice(cosine,trig)));
    const float b = RoundBf16(__fmul_rn(rotated,ReadDevice(sine,trig)));
    WriteDevice(out,index,__fadd_rn(a,b));
}
__global__ void QwenRotaryPositionCuda(const BFloat16* input, const int64_t* position, const float* offsets,
                                       const float* inverse, BFloat16* out, int64_t count,
                                       int64_t hidden, int64_t rotary, int64_t tokens) {
    const int64_t index = static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (index >= count) return;
    const int64_t col = index%hidden;
    if (col >= rotary) { out[index] = input[index]; return; }
    const int64_t token = (index/hidden)%tokens;
    // Cast -> Add -> Mul has distinct FP32 rounding points. Do not contract
    // offset addition with inverse-frequency multiplication.
    const float p = __fadd_rn(ReadDevice(position,0),offsets[token]);
    const float angle = __fmul_rn(p,inverse[col%(rotary/2)]);
    const float cosine = RoundBf16(cosf(angle)), sine = RoundBf16(sinf(angle));
    const int64_t partner = index+(col < rotary/2 ? rotary/2 : -rotary/2);
    const float rotated = col < rotary/2 ? -ReadDevice(input,partner) : ReadDevice(input,partner);
    const float a = RoundBf16(__fmul_rn(ReadDevice(input,index),cosine));
    const float b = RoundBf16(__fmul_rn(rotated,sine));
    WriteDevice(out,index,__fadd_rn(a,b));
}

template <typename T>
__global__ void QwenUnaryMulCuda(const T* input, const T* factor, T* out, int64_t count,
                                 CudaShape shape, CudaShape factor_shape, int activation) {
    const int64_t index = static_cast<int64_t>(blockIdx.x)*blockDim.x+threadIdx.x;
    if (index >= count) return;
    int64_t rest = index, offset = 0;
    const int gap = shape.rank-factor_shape.rank;
    for (int axis = 0; axis < shape.rank; ++axis) {
        const int64_t coordinate = rest/shape.strides[axis]; rest %= shape.strides[axis];
        if (axis >= gap && factor_shape.dims[axis-gap] != 1) offset += coordinate*factor_shape.strides[axis-gap];
    }
    const float x = ReadDevice(input,index);
    float value;
    if (activation == 0) value = x/(1.f+__expf(-x));
    else if (activation == 1) value = 1.f/(1.f+expf(-x));
    else value = fmaxf(x,0.f)+log1pf(expf(-fabsf(x)));
    T rounded;
    WriteDevice(&rounded,0,value);
    WriteDevice(out,index,ReadDevice(&rounded,0)*ReadDevice(factor,offset));
}

template <DataType Dtype>
class L2Kernel final : public KernelBase {
 public:
    Status Supports() const override {
        const auto* p = ParamAs<operators::QwenL2NormParam>();
        return p && operators::ValidateQwenFused(*p) && p->input->data_type() == Dtype ? Status::Ok()
            : Status::Error(StatusCode::kUnsupported,"invalid CUDA L2 norm descriptors");
    }
    int32_t compute() override {
        auto* p = ParamAs<operators::QwenL2NormParam>();
        if (!Supports().ok()) return -1;
        using T = StorageT<Dtype>;
        DeviceBuffer<T> input; DeviceBuffer<float> eps, output;
        if (CopyTensorToDevice(p->input.get(),&input) || CopyTensorToDevice(p->epsilon.get(),&eps) ||
            AllocateTensorOnDevice(p->out.get(),&output)) return -1;
        const int64_t hidden = p->input->dims()[p->input->dims().size()-1];
        QwenL2NormCuda<<<static_cast<unsigned>(p->input->numel()/hidden),128,hidden*sizeof(float),InferenceStream()>>>(
            input.get(),eps.get(),output.get(),hidden);
        return CudaCheck(cudaGetLastError()) == 0 ? CopyDeviceToTensor(&output,p->out.get()) : -1;
    }
};
class RotaryKernel final : public KernelBase {
 public:
    Status Supports() const override {
        const auto* p = ParamAs<operators::QwenRotaryParam>();
        return p && operators::ValidateQwenFused(*p) ? Status::Ok()
            : Status::Error(StatusCode::kUnsupported,"invalid CUDA rotary descriptors");
    }
    int32_t compute() override {
        auto* p = ParamAs<operators::QwenRotaryParam>();
        if (!Supports().ok()) return -1;
        DeviceBuffer<BFloat16> input, cosine, sine, output;
        if (CopyTensorToDevice(p->input.get(),&input) || CopyTensorToDevice(p->cos.get(),&cosine) ||
            CopyTensorToDevice(p->sin.get(),&sine) || AllocateTensorOnDevice(p->out.get(),&output)) return -1;
        QwenRotaryCuda<<<static_cast<unsigned>(DivUp(p->out->numel(),256)),256,0,InferenceStream()>>>(
            input.get(),cosine.get(),sine.get(),output.get(),p->out->numel(),p->input->dims()[3],
            p->rotary_dim,p->input->dims()[2]);
        return CudaCheck(cudaGetLastError()) == 0 ? CopyDeviceToTensor(&output,p->out.get()) : -1;
    }
};
class CausalConvKernel final : public KernelBase {
 public:
    Status Supports() const override {
        const auto* p = ParamAs<operators::QwenCausalConvParam>();
        return p && operators::ValidateQwenFused(*p) ? Status::Ok()
            : Status::Error(StatusCode::kUnsupported,"invalid CUDA causal convolution descriptors");
    }
    int32_t compute() override {
        auto* p = ParamAs<operators::QwenCausalConvParam>();
        if (!Supports().ok()) return -1;
        DeviceBuffer<BFloat16> state,input,weight,out,next;
        if (CopyTensorToDevice(p->state.get(),&state) || CopyTensorToDevice(p->input.get(),&input) ||
            CopyTensorToDevice(p->weight.get(),&weight) || AllocateTensorOnDevice(p->out.get(),&out)) return -1;
        if (p->inplace_state) {
            if (AllocateTensorOnDevice(p->state.get(),&next) ||
                AliasTensorDeviceStorage(p->state.get(),p->next_state.get(),next.count()*sizeof(BFloat16))) return -1;
        } else if (AllocateTensorOnDevice(p->next_state.get(),&next)) return -1;
        const int64_t channels = p->input->dims()[2];
        QwenCausalConvSiluCuda<<<static_cast<unsigned>(DivUp(channels,256)),256,0,InferenceStream()>>>(
            state.get(),input.get(),weight.get(),out.get(),next.get(),channels,p->input->dims()[1]);
        if (CudaCheck(cudaGetLastError()) || CopyDeviceToTensor(&out,p->out.get()) ||
            CopyDeviceToTensor(&next,p->next_state.get())) return -1;
        return p->inplace_state ? CopyDeviceToTensor(&next,p->state.get()) : 0;
    }
};
class DecayKernel final : public KernelBase {
 public:
    Status Supports() const override {
        const auto* p = ParamAs<operators::QwenDecayParam>();
        return p && operators::ValidateQwenFused(*p) ? Status::Ok()
            : Status::Error(StatusCode::kUnsupported,"invalid CUDA decay descriptors");
    }
    int32_t compute() override {
        if (!Supports().ok()) return -1;
        auto* p = ParamAs<operators::QwenDecayParam>();
        DeviceBuffer<BFloat16> input,dt; DeviceBuffer<float> a_log,out;
        if (CopyTensorToDevice(p->input.get(),&input) || CopyTensorToDevice(p->dt_bias.get(),&dt) ||
            CopyTensorToDevice(p->a_log.get(),&a_log) || AllocateTensorOnDevice(p->out.get(),&out)) return -1;
        QwenDecayCuda<<<static_cast<unsigned>(DivUp(p->out->numel(),256)),256,0,InferenceStream()>>>(
            input.get(),dt.get(),a_log.get(),out.get(),p->out->numel(),p->input->dims()[2]);
        return CudaCheck(cudaGetLastError()) == 0 ? CopyDeviceToTensor(&out,p->out.get()) : -1;
    }
};
class GatedRmsNormKernel final : public KernelBase {
 public:
    Status Supports() const override {
        const auto* p = ParamAs<operators::QwenGatedRmsNormParam>();
        return p && operators::ValidateQwenFused(*p) ? Status::Ok()
            : Status::Error(StatusCode::kUnsupported,"invalid CUDA gated RMS descriptors");
    }
    template <typename T> int Run(operators::QwenGatedRmsNormParam* p) {
        DeviceBuffer<T> input; DeviceBuffer<float> weight,epsilon; DeviceBuffer<BFloat16> gate,out;
        if (CopyTensorToDevice(p->input.get(),&input) || CopyTensorToDevice(p->weight.get(),&weight) ||
            CopyTensorToDevice(p->epsilon.get(),&epsilon) || CopyTensorToDevice(p->gate.get(),&gate) ||
            AllocateTensorOnDevice(p->out.get(),&out)) return -1;
        const int64_t hidden = p->input->dims()[3];
        QwenGatedRmsNormCuda<<<static_cast<unsigned>(p->input->numel()/hidden),256,0,InferenceStream()>>>(
            input.get(),weight.get(),epsilon.get(),gate.get(),out.get(),hidden);
        return CudaCheck(cudaGetLastError()) == 0 ? CopyDeviceToTensor(&out,p->out.get()) : -1;
    }
    int32_t compute() override {
        if (!Supports().ok()) return -1;
        auto* p = ParamAs<operators::QwenGatedRmsNormParam>();
        return p->input->data_type() == DataType::FP32 ? Run<float>(p) : Run<BFloat16>(p);
    }
};
class RotaryPositionKernel final : public KernelBase {
 public:
    Status Supports() const override {
        const auto* p = ParamAs<operators::QwenRotaryPositionParam>();
        return p && operators::ValidateQwenFused(*p) ? Status::Ok()
            : Status::Error(StatusCode::kUnsupported,"invalid CUDA position rotary descriptors");
    }
    int32_t compute() override {
        auto* p = ParamAs<operators::QwenRotaryPositionParam>();
        if (!Supports().ok()) return -1;
        DeviceBuffer<BFloat16> input,out; DeviceBuffer<int64_t> position; DeviceBuffer<float> offsets,inverse;
        if (CopyTensorToDevice(p->input.get(),&input) || CopyTensorToDevice(p->position.get(),&position) ||
            CopyTensorToDevice(p->offsets.get(),&offsets) || CopyTensorToDevice(p->inverse_freq.get(),&inverse) ||
            AllocateTensorOnDevice(p->out.get(),&out)) return -1;
        QwenRotaryPositionCuda<<<static_cast<unsigned>(DivUp(p->out->numel(),256)),256,0,InferenceStream()>>>(
            input.get(),position.get(),offsets.get(),inverse.get(),out.get(),p->out->numel(),p->input->dims()[3],
            p->rotary_dim,p->input->dims()[2]);
        return CudaCheck(cudaGetLastError()) == 0 ? CopyDeviceToTensor(&out,p->out.get()) : -1;
    }
};
template <DataType Dtype>
class UnaryMulKernel final : public KernelBase {
 public:
    Status Supports() const override {
        const auto* p = ParamAs<operators::QwenUnaryMulParam>();
        return p && operators::ValidateQwenFused(*p) && p->input->data_type() == Dtype ? Status::Ok()
            : Status::Error(StatusCode::kUnsupported,"invalid CUDA unary-multiply descriptors");
    }
    int32_t compute() override {
        auto* p = ParamAs<operators::QwenUnaryMulParam>();
        if (!Supports().ok()) return -1;
        using T = StorageT<Dtype>;
        DeviceBuffer<T> input, factor, output;
        CudaShape shape, factor_shape;
        if (!MakeCudaShape(p->input->dims().data(),&shape) || !MakeCudaShape(p->factor->dims().data(),&factor_shape) ||
            CopyTensorToDevice(p->input.get(),&input) || CopyTensorToDevice(p->factor.get(),&factor) ||
            AllocateTensorOnDevice(p->out.get(),&output)) return -1;
        QwenUnaryMulCuda<<<static_cast<unsigned>(DivUp(p->out->numel(),256)),256,0,InferenceStream()>>>(
            input.get(),factor.get(),output.get(),p->out->numel(),shape,factor_shape,p->activation);
        return CudaCheck(cudaGetLastError()) == 0 ? CopyDeviceToTensor(&output,p->out.get()) : -1;
    }
};
}  // namespace

void EnsureCudaQwenFusedKernelsRegistered() {
    static const bool registered = [] {
        auto& d = KernelDispatcher::instance();
        d.registerKernel(DeviceType::CUDA,DataType::BF16,"QwenCausalConvSilu",[] { return std::make_unique<CausalConvKernel>(); });
        d.registerKernel(DeviceType::CUDA,DataType::BF16,"QwenL2Norm",[] { return std::make_unique<L2Kernel<DataType::BF16>>(); });
        d.registerKernel(DeviceType::CUDA,DataType::FP32,"QwenL2Norm",[] { return std::make_unique<L2Kernel<DataType::FP32>>(); });
        d.registerKernel(DeviceType::CUDA,DataType::BF16,"QwenRotary",[] { return std::make_unique<RotaryKernel>(); });
        d.registerKernel(DeviceType::CUDA,DataType::BF16,"QwenRotaryPosition",[] { return std::make_unique<RotaryPositionKernel>(); });
        d.registerKernel(DeviceType::CUDA,DataType::BF16,"QwenDecay",[] { return std::make_unique<DecayKernel>(); });
        for (auto type : {DataType::FP32,DataType::BF16})
            d.registerKernel(DeviceType::CUDA,type,"QwenGatedRmsNorm",[] { return std::make_unique<GatedRmsNormKernel>(); });
        d.registerKernel(DeviceType::CUDA,DataType::BF16,"QwenUnaryMul",[] { return std::make_unique<UnaryMulKernel<DataType::BF16>>(); });
        d.registerKernel(DeviceType::CUDA,DataType::FP32,"QwenUnaryMul",[] { return std::make_unique<UnaryMulKernel<DataType::FP32>>(); });
        return true;
    }();
    (void)registered;
}
}  // namespace feather::kernel
