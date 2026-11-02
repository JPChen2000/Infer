// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
#include <charconv>
#include <chrono>
#include <iostream>
#include <string>

#include "demo/whisper_runner.h"

int main(int argc, char** argv) {
    using namespace feather::demo;
    const auto usage = [] {
        std::cout << "usage: whisper_demo --model-dir DIR --audio FILE.wav [--backend common|host|x86|cuda] "
                     "[--language auto|zh|en|CODE] [--max-new-tokens N]\n"
                     "Input: 16 kHz mono PCM16 or float32 WAV, at most 30 seconds.\n";
    };
    std::string directory, audio;
    WhisperOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--help" || key == "-h") {
            usage();
            return 0;
        }
        if (i + 1 >= argc) {
            std::cerr << "missing value for " << key << '\n';
            return 2;
        }
        const std::string value = argv[++i];
        if (key == "--model-dir")
            directory = value;
        else if (key == "--audio")
            audio = value;
        else if (key == "--language")
            options.language = value;
        else if (key == "--backend") {
            if (!ParseWhisperBackend(value, &options.backend)) {
                std::cerr << "unsupported Whisper backend: " << value << '\n';
                return 2;
            }
        } else if (key == "--max-new-tokens") {
            const auto parsed = std::from_chars(value.data(), value.data() + value.size(), options.max_new_tokens);
            if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || options.max_new_tokens <= 0 ||
                options.max_new_tokens > 100000) {
                std::cerr << "invalid --max-new-tokens\n";
                return 2;
            }
        } else {
            std::cerr << "unknown option: " << key << '\n';
            return 2;
        }
    }
    if (directory.empty() || audio.empty()) {
        usage();
        std::cerr << "--model-dir and --audio are required\n";
        return 2;
    }
    try {
        WhisperRunner runner;
        auto begin = std::chrono::steady_clock::now();
        auto status = runner.Load(directory, options);
        WhisperResult result;
        if (status.ok()) status = runner.TranscribeWav(audio, &result);
        if (!status.ok()) {
            std::cerr << status.message() << '\n';
            return 1;
        }
        std::cout << result.text << '\n';
        std::cerr << "language=" << result.language << " tokens=" << result.tokens.size() << " total_ms="
                  << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count()
                  << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Whisper: " << error.what() << '\n';
        return 1;
    }
}
