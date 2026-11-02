// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include "src/kernel/x86/block_quantized_linear.h"

#include <immintrin.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include "src/operator/block_quantized_linear_op.h"
#include "util/bf16.h"
#include "util/cpu_features.h"
#include "util/fp16.h"
#include "util/threading.h"
#if defined(FEATHER_WITH_OPENMP)
#include <omp.h>
#endif

namespace feather::kernel::x86 {
namespace {

inline float LoadHalf(const uint8_t* p) {
    // This TU is guarded by AVX2/FMA/F16C dispatch. A scale is read for every
    // weight block: use the hardware conversion rather than scalar bit decoding.
    return _cvtsh_ss(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

template <DataType Dtype>
inline float Read(const void* p, size_t i) {
    if constexpr (Dtype == DataType::FP32) return static_cast<const float*>(p)[i];
    if constexpr (Dtype == DataType::FP16) return HalfToFloat(static_cast<const uint16_t*>(p)[i]);
    if constexpr (Dtype == DataType::BF16) return BFloat16ToFloat(static_cast<const uint16_t*>(p)[i]);
}
template <DataType Dtype>
inline void Write(void* p, size_t i, float v) {
    if constexpr (Dtype == DataType::FP32) static_cast<float*>(p)[i] = v;
    if constexpr (Dtype == DataType::FP16) static_cast<uint16_t*>(p)[i] = FloatToHalf(v);
    if constexpr (Dtype == DataType::BF16) static_cast<uint16_t*>(p)[i] = FloatToBFloat16(v);
}
template <DataType Dtype>
inline __m256 Load8(const void* p, size_t i) {
    if constexpr (Dtype == DataType::FP32) return _mm256_loadu_ps(static_cast<const float*>(p)+i);
    const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(static_cast<const uint16_t*>(p)+i));
    if constexpr (Dtype == DataType::FP16) return _mm256_cvtph_ps(bits);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits),16));
}

// Quantize once per input row, outside the output-channel loop. Round halfway
// away from zero, matching the existing Q8_0 encoder. No weight expansion.
template <DataType Dtype, size_t Count>
bool Quantize(const void* input, size_t offset, float* scale, int8_t* qs) {
    alignas(32) float values[Count];
    __m256 maximum = _mm256_setzero_ps();
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (size_t i=0;i<Count;i+=8) {
        const __m256 v = Load8<Dtype>(input,offset+i);
        const __m256 a = _mm256_andnot_ps(sign,v);
        if (_mm256_movemask_ps(_mm256_cmp_ps(a,_mm256_set1_ps(std::numeric_limits<float>::max()),_CMP_LE_OQ)) != 255)
            return false;
        maximum = _mm256_max_ps(maximum,a);
        _mm256_store_ps(values+i,v);
    }
    alignas(32) float maxima[8];
    _mm256_store_ps(maxima,maximum);
    const float d = *std::max_element(maxima,maxima+8) / 127.0f;
    *scale = Count == 32 ? HalfToFloat(FloatToHalf(d)) : d;
    if (!std::isfinite(*scale)) return false;
    if (d == 0.0f) { std::fill(qs,qs+Count,0); return true; }
    const __m256 divisor = _mm256_set1_ps(d);
    for (size_t i=0;i<Count;i+=8) {
        const __m256 v = _mm256_div_ps(_mm256_load_ps(values+i),divisor);
        const __m256 half = _mm256_or_ps(_mm256_set1_ps(0.5f),_mm256_and_ps(v,sign));
        const __m256 rounded = _mm256_add_ps(v,half);
        __m256i q = _mm256_cvttps_epi32(rounded);
        q = _mm256_min_epi32(_mm256_set1_epi32(127),_mm256_max_epi32(_mm256_set1_epi32(-127),q));
        const __m128i q16 = _mm_packs_epi32(_mm256_castsi256_si128(q),_mm256_extracti128_si256(q,1));
        const __m128i q8 = _mm_packs_epi16(q16,q16);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(qs+i),q8);
    }
    return true;
}

inline int32_t Sum8(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v),_mm256_extracti128_si256(v,1));
    s = _mm_hadd_epi32(s,s); s = _mm_hadd_epi32(s,s);
    return _mm_cvtsi128_si32(s);
}

// Activations are in [-127,127], so negating them is safe even for a weight
// of -128. abs(weight) is an unsigned byte (including 128). The largest
// maddubs pair is 2*128*127=32512, below int16 saturation. Keep the original
// pair/lane grouping so FP32 accumulation is unchanged.
inline __m256i DotSigned32(const uint8_t* w, __m256i input) {
    const __m256i weights = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    const __m256i pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(weights),_mm256_sign_epi8(input,weights));
    return _mm256_add_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(pairs)),
                           _mm256_cvtepi16_epi32(_mm256_extracti128_si256(pairs,1)));
}

template <bool CheckScales>
bool Dot(const uint8_t* w, const Q8ActivationBlock* x, size_t blocks, float* result) {
    __m256 sum = _mm256_setzero_ps();
    for (size_t b=0;b<blocks;++b,w+=34) {
        const float d = LoadHalf(w);
        if constexpr (CheckScales) {
            if (!std::isfinite(d) || d < 0.0f) return false;
        }
        const __m256i dot = DotSigned32(w+2,_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs)));
        sum = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot),_mm256_set1_ps(d*x[b].d),sum);
    }
    alignas(32) float partial[8]; _mm256_store_ps(partial,sum);
    *result = 0.0f;
    for (float v : partial) *result += v;
    return true;
}

// Four independent output channels hide the dot/FMA latency and share each
// activation load. Each channel retains the single-row accumulation order.
template <bool CheckScales>
bool Dot4(const uint8_t* w, size_t stride, const Q8ActivationBlock* x, size_t blocks, float* result) {
    __m256 sums[4] = {_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps(),_mm256_setzero_ps()};
    for (size_t b=0;b<blocks;++b,w+=34) {
        const __m256i input = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs));
#pragma GCC unroll 4
        for (int c=0;c<4;++c) {
            const auto* weight = w+c*stride;
            const float d = LoadHalf(weight);
            if constexpr (CheckScales) {
                if (!std::isfinite(d) || d < 0.0f) return false;
            }
            const __m256i dot = DotSigned32(weight+2,input);
            sums[c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot),_mm256_set1_ps(d*x[b].d),sums[c]);
        }
    }
    for (int c=0;c<4;++c) {
        alignas(32) float partial[8]; _mm256_store_ps(partial,sums[c]);
        result[c] = 0.0f;
        for (float v : partial) result[c] += v;
    }
    return true;
}

#if defined(FEATHER_HAS_AVX_VNNI)
inline __m256i InterleaveQ8Pairs(__m256i v) {
    v = _mm256_permute4x64_epi64(v,_MM_SHUFFLE(3,1,2,0));
    return _mm256_shuffle_epi8(v,_mm256_setr_epi8(
        0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15,
        0,1,8,9,2,3,10,11,4,5,12,13,6,7,14,15));
}

// VNNI sums four bytes per lane. Pair-interleaving keeps precisely the AVX2
// lanes, including its FP32 summation order; activations are rearranged once.
template <int Columns, bool CheckScales>
__attribute__((target("avxvnni")))
bool DotQ8Vnni(const uint8_t* w, size_t stride, const Q8ActivationBlock* x, size_t blocks, float* result) {
    __m256 sums[Columns];
    for (auto& sum : sums) sum = _mm256_setzero_ps();
    for (size_t b=0;b<blocks;++b,w+=34) {
        const __m256i input = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs));
#pragma GCC unroll 4
        for (int c=0;c<Columns;++c) {
            const auto* weight = w+c*stride;
            const float d = LoadHalf(weight);
            if constexpr (CheckScales) {
                if (!std::isfinite(d) || d < 0.0f) return false;
            }
            const __m256i q = InterleaveQ8Pairs(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(weight+2)));
            const __m256i dot = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(),
                _mm256_abs_epi8(q),_mm256_sign_epi8(input,q));
            sums[c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(dot),_mm256_set1_ps(d*x[b].d),sums[c]);
        }
    }
    for (int c=0;c<Columns;++c) {
        alignas(32) float partial[8]; _mm256_store_ps(partial,sums[c]);
        result[c] = 0.0f;
        for (float v : partial) result[c] += v;
    }
    return true;
}
#endif

template <bool CheckScales>
bool Dot(const uint8_t* w, const Q8KActivationBlock* x, size_t blocks, float* result) {
    float sum = 0.0f;
    const __m256i mask = _mm256_set1_epi8(15);
    for (size_t b=0;b<blocks;++b,w+=144) {
        const float d=LoadHalf(w), dmin=LoadHalf(w+2);
        if constexpr (CheckScales) {
            if (!std::isfinite(d) || !std::isfinite(dmin) || d < 0.0f || dmin < 0.0f) return false;
        }
        __m256i scaled = _mm256_setzero_si256();
        // Unpack all eight 6-bit scales/minima from the 12-byte header once.
        // memcpy permits unaligned headers without reading outside the block.
        uint32_t low_scales, low_mins, high;
        std::memcpy(&low_scales,w+4,4);
        std::memcpy(&low_mins,w+8,4);
        std::memcpy(&high,w+12,4);
        const uint32_t high_scales = (high & 0x0f0f0f0fu) | ((low_scales >> 6 & 0x03030303u) << 4);
        const uint32_t high_mins = (high >> 4 & 0x0f0f0f0fu) | ((low_mins >> 6 & 0x03030303u) << 4);
        const __m128i scale_bytes = _mm_set_epi32(0,0,high_scales,low_scales & 0x3f3f3f3fu);
        const __m256i scale_words = _mm256_broadcastsi128_si256(_mm_unpacklo_epi8(scale_bytes,_mm_setzero_si128()));
        const __m128i mins = _mm_cvtepu8_epi16(_mm_set_epi32(0,0,high_mins,low_mins & 0x3f3f3f3fu));
        const __m128i sums = _mm_hadd_epi16(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[b].sums)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(x[b].sums+8)));
        __m128i correction4 = _mm_madd_epi16(mins,sums);
        correction4 = _mm_hadd_epi32(correction4,correction4);
        correction4 = _mm_hadd_epi32(correction4,correction4);
        const int32_t correction = _mm_cvtsi128_si32(correction4);
        for (int pair=0;pair<4;++pair) {
            const __m256i packed = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+16+pair*32));
            const __m256i q[] = {_mm256_and_si256(packed,mask),
                                _mm256_and_si256(_mm256_srli_epi16(packed,4),mask)};
            for (int half=0;half<2;++half) {
                const int g=pair*2+half;
                const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[b].qs+g*32));
                // Unsigned nibbles * signed activations; pair magnitude <=3840,
                // so maddubs' saturating int16 intermediate cannot overflow.
                const __m256i s = _mm256_shuffle_epi8(scale_words,
                    _mm256_set1_epi16(static_cast<int16_t>((2*g) | ((2*g+1)<<8))));
                // Fold the scale into madd's int16 multiplier. This produces
                // the same int32 lanes while avoiding a separate mullo_epi32.
                const __m256i dot = _mm256_madd_epi16(_mm256_maddubs_epi16(q[half],a),
                                                     s);
                scaled = _mm256_add_epi32(scaled,dot);
            }
        }
        sum += x[b].d * (d*static_cast<float>(Sum8(scaled))-dmin*static_cast<float>(correction));
    }
    *result=sum; return true;
}

int Workers(size_t k, size_t n) {
#if defined(FEATHER_WITH_OPENMP)
    if (!omp_in_parallel() && n >= 32 && k >= (size_t(1)<<18)/n) {
        return static_cast<int>(std::max<size_t>(1,std::min({DefaultThreadCount(),n,
                                               static_cast<size_t>(omp_get_max_threads())})));
    }
#endif
    return 1;
}

template <DataType Dtype, typename Activation, bool CheckScales>
int ComputeColumns(const uint8_t* weights, size_t stride, const Activation* activation,
                   size_t blocks, size_t n, const void* bias, void* output, size_t offset,
                   int workers, bool vnni) {
    constexpr bool IsQ8 = std::is_same_v<Activation,Q8ActivationBlock>;
    int failed=0;
#if defined(FEATHER_WITH_OPENMP)
#pragma omp parallel for schedule(static) num_threads(workers) if(workers > 1) reduction(|:failed)
#endif
    for (int64_t c=0;c<static_cast<int64_t>(n);c+=(IsQ8 ? 4 : 1)) {
        if constexpr (IsQ8) {
            if (c+4<=static_cast<int64_t>(n)) {
                float sums[4];
                bool ok;
#if defined(FEATHER_HAS_AVX_VNNI)
                if (vnni) ok=DotQ8Vnni<4,CheckScales>(weights+c*stride,stride,activation,blocks,sums);
                else
#endif
                    ok=Dot4<CheckScales>(weights+c*stride,stride,activation,blocks,sums);
                if (!ok) { failed=1; continue; }
                for (int i=0;i<4;++i) {
                    if (bias) sums[i]+=Read<Dtype>(bias,c+i);
                    Write<Dtype>(output,offset+c+i,sums[i]);
                }
                continue;
            }
        }
        for (int64_t tail=c;tail<std::min<int64_t>(static_cast<int64_t>(n),c+(IsQ8 ? 4 : 1));++tail) {
            float sum;
            bool ok;
#if defined(FEATHER_HAS_AVX_VNNI)
            if constexpr (IsQ8) {
                if (vnni) ok=DotQ8Vnni<1,CheckScales>(weights+tail*stride,stride,activation,blocks,&sum);
                else ok=Dot<CheckScales>(weights+tail*stride,activation,blocks,&sum);
            } else
#endif
                ok=Dot<CheckScales>(weights+tail*stride,activation,blocks,&sum);
            if (!ok) { failed=1; continue; }
            if (bias) sum+=Read<Dtype>(bias,tail);
            Write<Dtype>(output,offset+tail,sum);
        }
    }
    return failed ? -1 : 0;
}

template <DataType Dtype, quant::BlockQuantFormat Format>
class BlockQuantizedLinear final : public KernelBase {
    static constexpr bool IsQ8 = Format == quant::BlockQuantFormat::kQ8_0;
    static constexpr size_t Count = IsQ8 ? 32 : 256;
    using Activation = std::conditional_t<IsQ8,Q8ActivationBlock,Q8KActivationBlock>;
 public:
    Status Supports() const override {
        const auto* p = ParamAs<operators::BlockQuantizedLinearParam>();
        if (!p || !p->input || p->input->data_type()!=Dtype || p->format!=Format ||
            operators::BlockQuantizedLinearOp("validate",*p).CheckShape()!=0)
            return Status::Error(StatusCode::kUnsupported,"invalid x86 block quantized linear descriptors");
        return Status::Ok();
    }
    int32_t compute() override {
        if (!Supports().ok()) return -1;
        auto* p = ParamAs<operators::BlockQuantizedLinearParam>();
        size_t bytes=0;
        for (const auto& tensor : {p->input,p->weight,p->bias}) {
            if (tensor && (!CheckedTensorBytes(tensor->dims().data(),tensor->data_type(),&bytes) ||
                           !tensor->IsInitialized() || tensor->memory_size()<bytes)) return -1;
        }
        const size_t k=p->k,n=p->n,rows=static_cast<size_t>(p->input->numel())/k,blocks=k/Count;
        const size_t stride=quant::BlockQuantizedRowBytes(Format,k);
        auto shape=p->input->dims().data(); shape.back()=p->n;
        if (!CheckedTensorBytes(shape,Dtype,&bytes)) return -1;
        if (!p->out->IsInitialized() || p->out->memory_size()<bytes)
            p->out->ResetBuffer(std::make_shared<Buffer>(bytes),bytes);
        p->out->Resize(shape); p->out->set_data_type(Dtype); p->out->set_layout(p->input->layout());
        void* output=p->out->mutable_data(bytes);
        const void* input=p->input->raw_data();
        const void* bias=p->bias ? p->bias->raw_data() : nullptr;
        const auto* weights=static_cast<const uint8_t*>(p->weight->raw_data());
        workspace_.resize(blocks);
        const int workers=Workers(k,n);
        const bool vnni = IsQ8 && HostSupportsAvxVnni();
        const bool trusted = p->weight->is_immutable();
        if (trusted && !ValidateWeights(*p->weight,n*stride)) return -1;
        for (size_t r=0;r<rows;++r) {
            for (size_t b=0;b<blocks;++b) {
                auto& a=workspace_[b];
                if (!Quantize<Dtype,Count>(input,r*k+b*Count,&a.d,a.qs)) return -1;
#if defined(FEATHER_HAS_AVX_VNNI)
                if constexpr (IsQ8) {
                    if (vnni) _mm256_storeu_si256(reinterpret_cast<__m256i*>(a.qs),
                        InterleaveQ8Pairs(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs))));
                }
#endif
                if constexpr (!IsQ8) {
                    for (int g=0;g<16;++g) {
                        int sum=0;
                        for (int j=0;j<16;++j) sum+=a.qs[g*16+j];
                        a.sums[g]=static_cast<int16_t>(sum);
                    }
                }
            }
            const int status = trusted
                ? ComputeColumns<Dtype,Activation,false>(weights,stride,workspace_.data(),blocks,n,bias,output,r*n,workers,vnni)
                : ComputeColumns<Dtype,Activation,true>(weights,stride,workspace_.data(),blocks,n,bias,output,r*n,workers,vnni);
            if (status) return -1;
        }
        return 0;
    }
 private:
    bool ValidateWeights(const Tensor& weight, size_t bytes) {
        const auto storage_id = weight.storage()->id();
        const auto version = weight.mutation_version();
        if (validated_storage_ == storage_id && validated_version_ == version &&
            validated_offset_ == weight.offset() && validated_bytes_ == bytes) return true;
        const auto* data = static_cast<const uint8_t*>(weight.raw_data());
        constexpr size_t block_bytes = IsQ8 ? 34 : 144;
        for (size_t i=0;i<bytes;i+=block_bytes) {
            const float d = LoadHalf(data+i);
            if (!std::isfinite(d) || d < 0.0f) return false;
            if constexpr (!IsQ8) {
                const float dmin = LoadHalf(data+i+2);
                if (!std::isfinite(dmin) || dmin < 0.0f) return false;
            }
        }
        validated_storage_=storage_id; validated_version_=version;
        validated_offset_=weight.offset(); validated_bytes_=bytes;
        return true;
    }
    // Immutable weights can still be rebound or changed through copy-on-write.
    // Validate every new storage/version/view before entering the unchecked dot.
    uint64_t validated_storage_=0, validated_version_=0;
    size_t validated_offset_=0, validated_bytes_=0;
    std::vector<Activation> workspace_;
};

template <DataType Dtype>
std::unique_ptr<KernelBase> Make(quant::BlockQuantFormat format) {
    if (format == quant::BlockQuantFormat::kQ8_0)
        return std::make_unique<BlockQuantizedLinear<Dtype,quant::BlockQuantFormat::kQ8_0>>();
    if (format == quant::BlockQuantFormat::kQ4_K)
        return std::make_unique<BlockQuantizedLinear<Dtype,quant::BlockQuantFormat::kQ4_K>>();
    return nullptr;
}
}  // namespace

std::unique_ptr<KernelBase> CreateBlockQuantizedLinear(DataType dtype, quant::BlockQuantFormat format) {
    switch (dtype) {
        case DataType::FP32: return Make<DataType::FP32>(format);
        case DataType::FP16: return Make<DataType::FP16>(format);
        case DataType::BF16: return Make<DataType::BF16>(format);
        default: return nullptr;
    }
}
}  // namespace feather::kernel::x86
