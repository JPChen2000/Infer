// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include "src/kernel/qwen_gated_delta_sequence.h"

#include <immintrin.h>
#include <algorithm>
#include <cstdlib>
#include "util/threading.h"
#include "util/timer.h"
#if defined(FEATHER_WITH_OPENMP)
#include <omp.h>
#endif

// Built with -ffp-contract=off: preserve Common's separate multiply/add
// operations. FMA differences can accumulate in the recurrent state.
namespace feather::kernel {
namespace {
constexpr int64_t kQwenGatedDeltaParallelMinimumElements = 65536;
constexpr size_t kQwenDefaultWorkerLimit = 4;

// Keep a value tile's reduction and output accumulators in registers. Each
// lane still reduces K in the original order, with separate multiply/add.
// Finishing both state passes for this tile keeps its input rows in L1 and
// avoids reloading/storing the output vector for every key row.
template <int Vectors>
void ComputeValueTile(const float* state, float* next, const float* k, const float* q,
                      const float* v, float* out, int64_t key, int64_t value,
                      float decay, float beta) {
    __m256 residual[Vectors], result[Vectors];
    for (int lane = 0; lane < Vectors; ++lane) residual[lane] = _mm256_setzero_ps();
    for (int64_t i = 0; i < key; ++i) {
        const __m256 scale = _mm256_set1_ps(decay * k[i]);
#pragma GCC unroll 4
        for (int lane = 0; lane < Vectors; ++lane)
            residual[lane] = _mm256_add_ps(residual[lane],
                _mm256_mul_ps(_mm256_loadu_ps(state + i * value + lane * 8), scale));
    }
#pragma GCC unroll 4
    for (int lane = 0; lane < Vectors; ++lane) {
        residual[lane] = _mm256_sub_ps(_mm256_loadu_ps(v + lane * 8), residual[lane]);
        result[lane] = _mm256_setzero_ps();
    }
    const __m256 decay8 = _mm256_set1_ps(decay), beta8 = _mm256_set1_ps(beta);
    for (int64_t i = 0; i < key; ++i) {
        const __m256 ki = _mm256_set1_ps(k[i]), qi = _mm256_set1_ps(q[i]);
#pragma GCC unroll 4
        for (int lane = 0; lane < Vectors; ++lane) {
            const __m256 updated = _mm256_add_ps(
                _mm256_mul_ps(_mm256_loadu_ps(state + i * value + lane * 8), decay8),
                _mm256_mul_ps(_mm256_mul_ps(ki, residual[lane]), beta8));
            _mm256_storeu_ps(next + i * value + lane * 8, updated);
            result[lane] = _mm256_add_ps(result[lane], _mm256_mul_ps(updated, qi));
        }
    }
#pragma GCC unroll 4
    for (int lane = 0; lane < Vectors; ++lane) _mm256_storeu_ps(out + lane * 8, result[lane]);
}

size_t QwenGatedDeltaWorkerCount(int64_t heads) {
    if (heads <= 1) {
        return 1;
    }

    // Decode uses this FP32 state update alongside BF16 projections. Honor the
    // same process-level cap so one setting controls the entire decode path.
    size_t worker_limit = std::min(DefaultThreadCount(), kQwenDefaultWorkerLimit);
    const char* configured_limit = std::getenv("FEATHER_X86_BF16_THREADS");
    if (configured_limit != nullptr && configured_limit[0] != '\0') {
        char* end = nullptr;
        const unsigned long parsed_limit = std::strtoul(configured_limit, &end, 10);
        if (end != configured_limit && *end == '\0' && parsed_limit > 0) {
            worker_limit = std::min(worker_limit, static_cast<size_t>(parsed_limit));
        }
    }
#if defined(FEATHER_WITH_OPENMP)
    const int openmp_limit = omp_get_max_threads();
    if (openmp_limit > 0) {
        worker_limit = std::min(worker_limit, static_cast<size_t>(openmp_limit));
    }
#endif
    return std::min(worker_limit, static_cast<size_t>(heads));
}

}  // namespace

Status QwenGatedDeltaSequenceKernel<DeviceType::X86, DataType::FP32>::Supports() const {
    if (!operators::qwen_sequence_detail::Validate(ParamAs<operators::QwenGatedDeltaSequenceParam>(), false))
        return Status::Error(StatusCode::kUnsupported, "invalid x86 gated delta sequence descriptors");
    return Status::Ok();
}

int32_t QwenGatedDeltaSequenceKernel<DeviceType::X86, DataType::FP32>::compute() {
    AutoTimer timer("X86::QwenGatedDeltaSequence::FP32");
    auto* p = ParamAs<operators::QwenGatedDeltaSequenceParam>();
    if (!operators::qwen_sequence_detail::Validate(p, true) || p->inplace_state) return -1;
    const int64_t sequence = p->k->dims()[1], heads = p->state->dims()[1];
    const int64_t key = p->state->dims()[2], value = p->state->dims()[3];
    const auto* initial = p->state->data<float>();
    const auto* keys = p->k->data<float>();
    const auto* queries = p->q->data<float>();
    const auto* values = p->v->data<float>();
    const auto* betas = p->beta->data<float>();
    const auto* decays = p->decay->data<float>();
    auto* next = p->next_state->mutable_data<float>();
    auto* output = p->out->mutable_data<float>();
    auto compute_head = [&](int64_t h) {
        float* next_head = next + h * key * value;
        for (int64_t t = 0; t < sequence; ++t) {
            const int64_t token_head = t * heads + h;
            const float* state = t == 0 ? initial + h * key * value : next_head;
            const float* k = keys + token_head * key;
            const float* q = queries + token_head * key;
            const float* v = values + token_head * value;
            float* out = output + token_head * value;
            const float decay = decays[token_head], beta = betas[token_head];
            int64_t j = 0;
            for (; j + 32 <= value; j += 32)
                ComputeValueTile<4>(state+j, next_head+j, k, q, v+j, out+j, key, value, decay, beta);
            for (; j + 8 <= value; j += 8) {
                ComputeValueTile<1>(state+j, next_head+j, k, q, v+j, out+j, key, value, decay, beta);
            }
            for (; j < value; ++j) {
                float sum = 0.0f;
                for (int64_t i = 0; i < key; ++i) sum += state[i*value+j]*(decay*k[i]);
                const float residual = v[j] - sum;
                float result = 0.0f;
                for (int64_t i = 0; i < key; ++i) {
                    const float updated = state[i*value+j]*decay + k[i]*residual*beta;
                    next_head[i*value+j] = updated;
                    result += updated*q[i];
                }
                out[j] = result;
            }
        }
    };
    const size_t workers = QwenGatedDeltaWorkerCount(heads);
#if defined(FEATHER_WITH_OPENMP)
    if (workers > 1 && p->state->numel() >= kQwenGatedDeltaParallelMinimumElements && !omp_in_parallel()) {
#pragma omp parallel for schedule(static) num_threads(static_cast<int>(workers))
        for (int64_t h = 0; h < heads; ++h) compute_head(h);
        return 0;
    }
#else
    (void)workers;
#endif
    for (int64_t h = 0; h < heads; ++h) compute_head(h);
    return 0;
}

}  // namespace feather::kernel
