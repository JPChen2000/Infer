// Copyright 2026 JPChen2000 and the Feather contributors.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef FEATHER_UTIL_CPU_FEATURES_H
#define FEATHER_UTIL_CPU_FEATURES_H
#include <cstdlib>

namespace feather {
// GCC 11 added the AVX-VNNI target and VEX-encoded intrinsics. Older
// toolchains retain the AVX2 implementation without raising the global ISA.
#if defined(FEATHER_WITH_X86) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 11 && \
    (defined(__x86_64__) || defined(__i386__))
#define FEATHER_HAS_AVX_VNNI 1
#endif

// All native x86 kernels currently share this ISA baseline. This function and
// the registration unit must themselves be compiled without those ISA flags.
inline bool HostSupportsX86Kernels() {
    const char* disabled = std::getenv("FEATHER_DISABLE_X86");
    if (disabled != nullptr && disabled[0] == '1') return false;
#if defined(FEATHER_WITH_X86) && (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    return false;
#endif
}

inline bool HostSupportsAvxVnni() {
    const char* disabled = std::getenv("FEATHER_DISABLE_AVX_VNNI");
    if (disabled != nullptr && disabled[0] == '1') return false;
#if defined(FEATHER_HAS_AVX_VNNI)
    return HostSupportsX86Kernels() && __builtin_cpu_supports("avxvnni");
#else
    return false;
#endif
}
}  // namespace feather
#endif
