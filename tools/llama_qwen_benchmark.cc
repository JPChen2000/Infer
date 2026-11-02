// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
// Optional external benchmark; build against llama.cpp b10488 (see docs).
#include <ggml-backend.h>
#include <llama.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <vector>
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }
int main(int argc, char** argv) try {
    if (argc != 5 && argc != 6)
        throw std::runtime_error("model token_lines output_tsv llama_backend_directory [cpu|cuda]");
    const std::string backend = argc == 6 ? argv[5] : "cpu";
    if (backend != "cpu" && backend != "cuda") throw std::runtime_error("backend must be cpu or cuda");
    const bool cuda = backend == "cuda";
    // Retain offload diagnostics without per-decode DEBUG logging in timed runs.
    auto log = [](ggml_log_level level, const char* text, void*) {
        if (level != GGML_LOG_LEVEL_DEBUG) std::fputs(text, stderr);
    };
    llama_log_set(log, nullptr);
    ggml_log_set(log, nullptr);
    ggml_backend_load_all_from_path(argv[4]);
    llama_backend_init();
    if (cuda && !llama_supports_gpu_offload()) throw std::runtime_error("CUDA GPU offload is unavailable");
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = cuda ? -1 : 0;
    auto* model = llama_model_load_from_file(argv[1], mp);
    if (!model) throw std::runtime_error("model load failed");
    auto cp = llama_context_default_params();
    cp.n_ctx = 64;
    cp.n_batch = 4;
    cp.n_ubatch = 4;
    cp.n_threads = 4;
    cp.n_threads_batch = 4;
    cp.offload_kqv = cuda;
    cp.op_offload = cuda;
    cp.type_k = GGML_TYPE_BF16;
    cp.type_v = GGML_TYPE_BF16;
    auto* ctx = llama_init_from_model(model, cp);
    if (!ctx) throw std::runtime_error("ctx creation failed");
    std::cerr << "benchmark backend=" << backend << " requested_context=64 actual_context=" << llama_n_ctx(ctx)
              << " batch=4 ubatch=4 kv=bf16 generated_tokens=8 warmup=1 repeats=3\n";
    int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto greedy = [&]() {
        float* p = llama_get_logits_ith(ctx, -1);
        if (!p) throw std::runtime_error("no logits");
        return static_cast<llama_token>(std::max_element(p, p + vocab) - p);
    };
    auto decode = [&](llama_token* ids, int n) {
        if (llama_decode(ctx, llama_batch_get_one(ids, n))) throw std::runtime_error("decode failed");
    };
    std::ifstream input(argv[2]);
    if (!input) throw std::runtime_error("input failed");
    std::ofstream out(argv[3]);
    if (!out) throw std::runtime_error("output failed");
    out << std::setprecision(17)
        << "document\trun\tttft_ms\tprefill_ms\tdecode_ms\tdecode_steps\ttotal_ms\tcuda_graph_launches\tdevice_used_"
           "bytes\n";
    std::string line;
    int doc = 0;
    while (std::getline(input, line)) {
        std::istringstream in(line);
        std::vector<llama_token> ids;
        llama_token id;
        while (in >> id) ids.push_back(id);
        if (ids.empty()) throw std::runtime_error("empty document");
        std::vector<llama_token> reference_tokens;
        for (int run = 0; run <= 3; ++run) {
            llama_memory_clear(llama_get_memory(ctx), true);
            auto start = Clock::now();
            for (size_t b = 0; b < ids.size(); b += 4) decode(ids.data() + b, std::min<size_t>(4, ids.size() - b));
            llama_token token = greedy();
            double prefill = ms(start), first = 0, last = 0;
            std::vector<llama_token> generated;
            for (int n = 0; n < 8; ++n) {
                double callback = ms(start);
                if (n == 0) first = callback;
                last = callback;
                generated.push_back(token);
                decode(&token, 1);
                token = greedy();
            }
            if (run == 0) reference_tokens = generated;
            else if (generated != reference_tokens) throw std::runtime_error("generation changed between repeated runs");
            out << doc << '\t' << run << '\t' << first << '\t' << prefill << '\t' << last - first << "\t7\t"
                << ms(start) << (cuda ? "\t\t\n" : "\t0\t0\n");  // CUDA counters are not exposed by this API.
            if (run == 0) {
                std::ofstream tokens(std::string(argv[3]) + ".generated_" + std::to_string(doc));
                for (auto tok : generated) tokens << tok << ' ';
            }
        }
        ++doc;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
