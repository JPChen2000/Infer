# Copyright 2026 JPChen2000 and the Feather contributors.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

cmake_minimum_required(VERSION 3.20)
project(Infer CXX)

option(BUILD_UNITTEST "BUILD UNITTEST" OFF)
option(FEATHER_DEBUG "Enable Feather debug logging and operator timers" OFF)
option(FEATHER_ENABLE_CUDA "Enable CUDA kernels when a CUDA compiler is available" ON)
option(FEATHER_ENABLE_CUDNN "Enable cuDNN acceleration when cuDNN is available" ON)
option(FEATHER_ENABLE_CUBLASLT "Enable cuBLASLt acceleration when available" ON)
option(FEATHER_ENABLE_OPENMP "Enable OpenMP acceleration for CPU kernels" ON)
set(FEATHER_CUDA_ARCHITECTURES "89" CACHE STRING "CUDA architectures used for CUDA targets")
if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "${FEATHER_CUDA_ARCHITECTURES}" CACHE STRING
        "CUDA architectures used for CUDA targets" FORCE)
endif()
if (DEFINED FEATHER_WITH_CUDA)
    # Preserve the historical command-line spelling while keeping
    # FEATHER_WITH_CUDA as the detected backend state below.
    set(FEATHER_ENABLE_CUDA "${FEATHER_WITH_CUDA}" CACHE BOOL
        "Enable CUDA kernels when a CUDA compiler is available" FORCE)
    unset(FEATHER_WITH_CUDA CACHE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if (NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "Release" CACHE STRING "Build type" FORCE)
endif()

set(FEATHER_X86_HOST OFF)
if (CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i.86)$")
    set(FEATHER_X86_HOST ON)
endif()
option(FEATHER_ENABLE_X86 "Build native x86 kernels" ${FEATHER_X86_HOST})
if (FEATHER_ENABLE_X86 AND NOT FEATHER_X86_HOST)
    message(FATAL_ERROR "Native x86 kernels require an x86 target")
endif()
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall")

List(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
include(util)

find_package(Threads REQUIRED)
option(FEATHER_ENABLE_ICU "Enable Unicode normalization and token splitting for Qwen tokenizers" ON)
if (FEATHER_ENABLE_ICU)
    find_package(ICU COMPONENTS uc i18n QUIET)
endif()
if (FEATHER_ENABLE_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
endif()

set(FEATHER_WITH_CUDA OFF)
set(FEATHER_WITH_CUDNN OFF)
set(FEATHER_WITH_CUBLASLT OFF)
if (FEATHER_ENABLE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if (CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        find_package(CUDAToolkit REQUIRED)
        set(FEATHER_WITH_CUDA ON)
        if (FEATHER_ENABLE_CUBLASLT AND TARGET CUDA::cublasLt)
            set(FEATHER_WITH_CUBLASLT ON)
        endif()
        if (FEATHER_ENABLE_CUDNN)
            find_path(CUDNN_INCLUDE_DIR cudnn.h
                HINTS
                ${CUDAToolkit_ROOT}/include
                ${CUDAToolkit_ROOT}/targets/x86_64-linux/include
                ${CUDAToolkit_INCLUDE_DIRS}
                /usr/local/cuda/include
                /usr/include)
            find_library(CUDNN_LIBRARY cudnn
                HINTS
                ${CUDAToolkit_ROOT}/lib64
                ${CUDAToolkit_ROOT}/targets/x86_64-linux/lib
                /usr/local/cuda/targets/x86_64-linux/lib
                /usr/local/cuda/lib64
                /usr/lib/x86_64-linux-gnu)
            if (CUDNN_INCLUDE_DIR AND CUDNN_LIBRARY)
                set(FEATHER_WITH_CUDNN ON)
            else()
                message(WARNING "cuDNN not found, CUDA Conv2D will use fallback kernels only")
            endif()
        endif()
    else()
        message(WARNING "CUDA compiler not found, CUDA kernels will not be built")
    endif()
endif()

Normalize(BUILD_UNITTEST)

if (CONAN_EXPORTED)
    include(${CMAKE_BINARY_DIR}/conanbuildinfo.cmake)
    conan_basic_setup(TARGETS)
else()
    if (NOT DEFINED ENV{CONAN_USER_HOME})
        set(ENV{CONAN_USER_HOME} "${CMAKE_SOURCE_DIR}/.conan_local")
    endif()
    set(CONAN_CMAKE_PATH "${CMAKE_BINARY_DIR}/conan.cmake")
    set(CONAN_CMAKE_URL
        "https://raw.githubusercontent.com/conan-io/cmake-conan/0.18.1/conan.cmake")
    set(NEEDS_CONAN_CMAKE_DOWNLOAD TRUE)
    if (EXISTS "${CONAN_CMAKE_PATH}")
        file(READ "${CONAN_CMAKE_PATH}" CONAN_CMAKE_CONTENTS)
        if (CONAN_CMAKE_CONTENTS MATCHES "conan_cmake_run")
            set(NEEDS_CONAN_CMAKE_DOWNLOAD FALSE)
        endif()
    endif()
    if (NEEDS_CONAN_CMAKE_DOWNLOAD)
        file(DOWNLOAD
            "${CONAN_CMAKE_URL}" "${CONAN_CMAKE_PATH}" SHOW_PROGRESS
            STATUS CONAN_CMAKE_DOWNLOAD_STATUS TLS_VERIFY ON)
        list(GET CONAN_CMAKE_DOWNLOAD_STATUS 0 CONAN_CMAKE_DOWNLOAD_RESULT)
        list(GET CONAN_CMAKE_DOWNLOAD_STATUS 1 CONAN_CMAKE_DOWNLOAD_MESSAGE)
        if (NOT CONAN_CMAKE_DOWNLOAD_RESULT EQUAL 0)
            message(FATAL_ERROR
                "Failed to download the Conan 1 CMake helper: ${CONAN_CMAKE_DOWNLOAD_MESSAGE}")
        endif()
    endif()
    include("${CONAN_CMAKE_PATH}")
    if (NOT COMMAND conan_cmake_run)
        message(FATAL_ERROR "The Conan CMake helper does not define conan_cmake_run.")
    endif()
    set(CONAN_PROFILE_ARGUMENT)
    if (DEFINED CONAN_PROFILE_PATH AND NOT "${CONAN_PROFILE_PATH}" STREQUAL "")
        set(CONAN_PROFILE_ARGUMENT PROFILE "${CONAN_PROFILE_PATH}")
    endif()
    conan_cmake_run(CONANFILE conanfile.py
        BASIC_SETUP CMAKE_TARGETS UPDATE
        BUILD missing
        ${CONAN_PROFILE_ARGUMENT}
        SETTINGS build_type=${CMAKE_BUILD_TYPE}
        OPTIONS
        BUILD_UNITTEST=${BUILD_UNITTEST})
endif()


list(APPEND CMAKE_MODULE_PATH ${CMAKE_CURRENT_SOURCE_DIR}/cmake)
set(SRC "src/core/memory.cc"
    "src/core/dim.cc"
    "src/core/tensor.cc"
    "src/quant/static_quantizer.cc"
    "src/quant/block_quantization.cc"
    "src/core/graph.cc"
    "src/core/operator_semantics.cc"
    "src/core/graph_lowering.cc"
    "src/core/operator_registry.cc"
    "src/core/static_graph.cc"
    "src/pass/dead_node_elimination_pass.cc"
    "src/pass/graph_pass.cc"
    "src/pass/identity_elimination_pass.cc"
    "src/pass/matmul_add_fusion_pass.cc"
    "src/pass/qwen_gated_delta_fusion_pass.cc"
    "src/pass/qwen_depthwise_conv_fusion_pass.cc"
    "src/pass/qwen_matmul_add_fusion_pass.cc"
    "src/pass/qwen_gemm_argmax_fusion_pass.cc"
    "src/pass/qwen_rms_norm_fusion_pass.cc"
    "src/pass/qwen_cuda_fusion_pass.cc"
    "src/pass/qwen_state_output_alias_pass.cc"
    "src/pass/no_op_elimination_pass.cc"
    "src/pass/resize_concat_fusion_pass.cc"
    "src/pass/reshape_chain_elimination_pass.cc"
    "src/pass/sigmoid_mul_fusion_pass.cc"
    "src/pass/yolo_decode_fusion_pass.cc"
    "src/model/model_io.cc"
    "src/model/layout_transform.cc"
    "src/model/weight_store.cc"
    "src/operator/register_all.cc"
    "src/operator/conv2d_op.cc"
    "src/operator/add_op.cc"
    "src/operator/batch_normalization_op.cc"
    "src/operator/div_op.cc"
    "src/operator/erf_op.cc"
    "src/operator/exp_op.cc"
    "src/operator/sin_op.cc"
    "src/operator/cos_op.cc"
    "src/operator/neg_op.cc"
    "src/operator/softplus_op.cc"
    "src/operator/concat_op.cc"
    "src/operator/fc_op.cc"
    "src/operator/flatten_op.cc"
    "src/operator/global_average_pool_op.cc"
    "src/operator/gemm_op.cc"
    "src/operator/identity_op.cc"
    "src/operator/matmul_op.cc"
    "src/operator/mul_op.cc"
    "src/operator/pool_op.cc"
    "src/operator/pow_op.cc"
    "src/operator/relu_op.cc"
    "src/operator/reshape_op.cc"
    "src/operator/resize_op.cc"
    "src/operator/resize_concat_op.cc"
    "src/operator/silu_op.cc"
    "src/operator/slice_op.cc"
    "src/operator/softmax_op.cc"
    "src/operator/sigmoid_op.cc"
    "src/operator/split_op.cc"
    "src/operator/transpose_op.cc"
    "src/operator/unsqueeze_op.cc"
    "src/operator/squeeze_op.cc"
    "src/operator/cast_op.cc"
    "src/operator/quantize_linear_op.cc"
    "src/operator/dequantize_linear_op.cc"
    "src/operator/reduce_mean_op.cc"
    "src/operator/reduce_sum_op.cc"
    "src/operator/gather_op.cc"
    "src/operator/yolo_selection_ops.cc"
    "src/operator/conv_transpose_op.cc"
    "src/operator/non_max_suppression_op.cc"
    "src/operator/normalization_ops.cc"
    "src/operator/cached_attention_op.cc"
    "src/operator/scaled_dot_product_attention_op.cc"
    "src/operator/block_quantized_linear_op.cc"
    "src/operator/equal_op.cc"
    "src/operator/sqrt_op.cc"
    "src/operator/sub_op.cc"
    "src/operator/tanh_op.cc"
    "src/operator/shape_op.cc"
    "src/operator/constant_of_shape_op.cc"
    "src/operator/expand_op.cc"
    "src/operator/where_op.cc"
    "src/operator/qwen_gated_delta_op.cc"
    "src/operator/qwen_gated_delta_sequence_op.cc"
    "src/operator/qwen_gemm_argmax_op.cc"
    "src/operator/qwen_depthwise_conv_op.cc"
    "src/operator/qwen_rms_norm_op.cc"
    "src/operator/qwen_fused_ops.cc"
    "src/operator/yolo_decode_op.cc"
    "src/kernel/common/add.cc"
    "src/kernel/common/batch_normalization.cc"
    "src/kernel/common/div.cc"
    "src/kernel/common/erf.cc"
    "src/kernel/common/exp.cc"
    "src/kernel/common/sin.cc"
    "src/kernel/common/cos.cc"
    "src/kernel/common/neg.cc"
    "src/kernel/common/softplus.cc"
    "src/kernel/common/concat.cc"
    "src/kernel/common/conv2d.cc"
    "src/kernel/common/fc.cc"
    "src/kernel/common/global_average_pool.cc"
    "src/kernel/common/flatten.cc"
    "src/kernel/common/gemm.cc"
    "src/kernel/common/identity.cc"
    "src/kernel/common/matmul.cc"
    "src/kernel/common/block_quantized_linear.cc"
    "src/kernel/common/mul.cc"
    "src/kernel/common/pool.cc"
    "src/kernel/common/pow.cc"
    "src/kernel/register_all.cc"
    "src/kernel/common/reshape.cc"
    "src/kernel/common/relu.cc"
    "src/kernel/common/silu.cc"
    "src/kernel/common/slice.cc"
    "src/kernel/common/softmax.cc"
    "src/kernel/common/sigmoid.cc"
    "src/kernel/common/split.cc"
    "src/kernel/common/transpose.cc"
    "src/kernel/common/unsqueeze.cc"
    "src/kernel/common/squeeze.cc"
    "src/kernel/common/cast.cc"
    "src/kernel/common/quantize_linear.cc"
    "src/kernel/common/dequantize_linear.cc"
    "src/kernel/common/int8_standard.cc"
    src/kernel/common/int8_fused.cc
    "src/kernel/common/reduce_mean.cc"
    "src/kernel/common/reduce_sum.cc"
    "src/kernel/common/gather.cc"
    "src/kernel/common/yolo_selection.cc"
    "src/kernel/common/conv_transpose.cc"
    "src/kernel/common/non_max_suppression.cc"
    "src/kernel/common/normalization.cc"
    "src/kernel/common/cached_attention.cc"
    "src/kernel/common/scaled_dot_product_attention.cc"
    "src/kernel/common/equal.cc"
    "src/kernel/common/shape.cc"
    "src/kernel/common/constant_of_shape.cc"
    "src/kernel/common/expand.cc"
    "src/kernel/common/where.cc"
    "src/kernel/common/qwen_gated_delta.cc"
    "src/kernel/common/qwen_gated_delta_sequence.cc"
    "src/kernel/common/qwen_gemm_argmax.cc"
    "src/kernel/common/qwen_rms_norm.cc"
    "src/kernel/common/sqrt.cc"
    "src/kernel/common/sub.cc"
    "src/kernel/common/tanh.cc"
    "src/kernel/common/resize.cc"
    "src/kernel/common/resize_concat.cc"
    "src/kernel/common/yolo_decode.cc"
    "src/kernel/common/fp8.cc"
    "src/kernel/x86/add.cc"
    "src/kernel/x86/batch_normalization.cc"
    "src/kernel/x86/block_quantized_linear.cc"
    "src/kernel/x86/cast.cc"
    "src/kernel/x86/concat.cc"
    "src/kernel/x86/conv2d.cc"
    "src/kernel/x86/div.cc"
    "src/kernel/x86/erf.cc"
    "src/kernel/x86/exp.cc"
    "src/kernel/x86/direct_conv_fp32.cc"
    "src/kernel/x86/expand.cc"
    "src/kernel/x86/fc.cc"
    "src/kernel/x86/int8.cc"
    "src/kernel/x86/flatten.cc"
    "src/kernel/x86/gemm.cc"
    "src/kernel/x86/identity.cc"
    "src/kernel/x86/linear.cc"
    "src/kernel/x86/linear_fp16.cc"
    "src/kernel/x86/linear_fp8.cc"
    "src/kernel/x86/fp8_utils.cc"
    "src/kernel/x86/linear_fp32.cc"
    "src/kernel/x86/matmul.cc"
    "src/kernel/x86/mul.cc"
    "src/kernel/x86/pointwise_conv_fp32.cc"
    "src/kernel/x86/pool.cc"
    "src/kernel/x86/pow.cc"
    "src/kernel/x86/reduce_sum.cc"
    "src/kernel/x86/reduce_mean.cc"
    "src/kernel/x86/relu.cc"
    "src/kernel/x86/resize.cc"
    "src/kernel/x86/reshape.cc"
    "src/kernel/x86/silu.cc"
    "src/kernel/x86/sigmoid.cc"
    "src/kernel/x86/slice.cc"
    "src/kernel/x86/split.cc"
    "src/kernel/x86/softmax.cc"
    "src/kernel/x86/sqrt.cc"
    "src/kernel/x86/sub.cc"
    "src/kernel/x86/transpose.cc"
    "src/kernel/x86/qwen_gated_delta.cc"
    "src/kernel/x86/qwen_gated_delta_sequence.cc"
    "src/kernel/x86/qwen_gemm_argmax.cc"
    "src/kernel/x86/qwen_depthwise_conv.cc"
    "src/kernel/x86/qwen_rms_norm.cc"
    "src/kernel/x86/yolo_decode.cc"
    src/kernel/x86/int8_fused.cc
    "src/kernel/x86/fp8.cc"
    "src/demo/classification_demo.cc"
    "src/demo/classification_runner.cc"
    "src/demo/image_io.cc"
    "src/demo/qwen_chat_template.cc"
    "src/demo/qwen_chat_session.cc"
    "src/demo/qwen_context.cc"
    "src/demo/qwen_sequence.cc"
    "src/demo/qwen_demo.cc"
    "src/demo/qwen_profile.cc"
    "src/demo/qwen_runner.cc"
    "src/demo/qwen_runner_growth.cc"
    "src/demo/qwen_tokenizer.cc"
    "src/demo/flux2_runner.cc"
    "src/demo/yolo_postprocess.cc"
    "src/demo/yolov5_postprocess.cc"
    "src/demo/yolov5_runner.cc")

set(CUDA_SRC
    "src/kernel/cuda/add.cu"
    "src/kernel/cuda/batch_normalization.cu"
    "src/kernel/cuda/div.cu"
    "src/kernel/cuda/erf.cu"
    "src/kernel/cuda/exp.cu"
    "src/kernel/cuda/sin.cu"
    "src/kernel/cuda/cos.cu"
    "src/kernel/cuda/neg.cu"
    "src/kernel/cuda/softplus.cu"
    "src/kernel/cuda/concat.cu"
    "src/kernel/cuda/conv2d.cu"
    "src/kernel/cuda/conv_transpose.cu"
    "src/kernel/cuda/non_max_suppression.cu"
    "src/kernel/cuda/normalization.cu"
    "src/kernel/cuda/cached_attention.cu"
    "src/kernel/cuda/scaled_dot_product_attention.cu"
    "src/demo/yolo_postprocess_cuda.cu"
    "src/kernel/cuda/fc.cu"
    "src/kernel/cuda/int8.cu"
    "src/kernel/cuda/int8_standard.cu"
    src/kernel/cuda/int8_fused.cu
    "src/kernel/cuda/flatten.cu"
    "src/kernel/cuda/gemm.cu"
    "src/kernel/cuda/block_quantized_linear.cu"
    "src/kernel/cuda/global_average_pool.cu"
    "src/kernel/cuda/identity.cu"
    "src/kernel/cuda/matmul.cu"
    "src/kernel/cuda/mul.cu"
    "src/kernel/cuda/pool.cu"
    "src/kernel/cuda/pow.cu"
    "src/kernel/cuda/register_all.cu"
    "src/kernel/cuda/relu.cu"
    "src/kernel/cuda/reshape.cu"
    "src/kernel/cuda/resize.cu"
    "src/kernel/cuda/resize_concat.cu"
    "src/kernel/cuda/runtime.cu"
    "src/kernel/cuda/silu.cu"
    "src/kernel/cuda/sigmoid.cu"
    "src/kernel/cuda/slice.cu"
    "src/kernel/cuda/softmax.cu"
    "src/kernel/cuda/split.cu"
    "src/kernel/cuda/unsqueeze.cu"
    "src/kernel/cuda/squeeze.cu"
    "src/kernel/cuda/cast.cu"
    "src/kernel/cuda/reduce_mean.cu"
    "src/kernel/cuda/reduce_sum.cu"
    "src/kernel/cuda/gather.cu"
    "src/kernel/cuda/yolo_topk.cu"
    "src/kernel/cuda/yolo_selection.cu"
    "src/kernel/cuda/equal.cu"
    "src/kernel/cuda/expand.cu"
    "src/kernel/cuda/where.cu"
    "src/kernel/cuda/transpose.cu"
    "src/kernel/cuda/sqrt.cu"
    "src/kernel/cuda/sub.cu"
    "src/kernel/cuda/tanh.cu"
    "src/kernel/cuda/yolo_decode.cu"
    "src/kernel/cuda/qwen_rms_norm.cu"
    "src/kernel/cuda/qwen_fused.cu"
    "src/kernel/cuda/qwen_depthwise_conv.cu"
    "src/kernel/cuda/qwen_gated_delta.cu"
    "src/kernel/cuda/qwen_gated_delta_sequence.cu"
    "src/kernel/cuda/qwen_gemm_argmax.cu"
    "src/kernel/cuda/fp8.cu")

if (FEATHER_WITH_CUDA)
    add_executable(cuda_diagnostics tools/cuda_diagnostics.cu)
    target_link_libraries(cuda_diagnostics PRIVATE CUDA::cudart)
    list(APPEND SRC ${CUDA_SRC})
endif()

list(APPEND SRC "src/kernel/x86_registration.cc" "src/kernel/backend.cc" "src/core/execution_plan.cc" "src/core/stateful_session.cc")
if (NOT FEATHER_ENABLE_X86)
    list(FILTER SRC EXCLUDE REGEX "^src/kernel/x86/")
endif()

set(INFER_CORE_SRC ${SRC})
list(FILTER INFER_CORE_SRC EXCLUDE REGEX "^src/kernel/")
list(FILTER INFER_CORE_SRC EXCLUDE REGEX "^src/model/")
list(FILTER INFER_CORE_SRC EXCLUDE REGEX "^src/demo/")

set(INFER_BACKEND_SRC ${SRC})
list(FILTER INFER_BACKEND_SRC INCLUDE REGEX "^src/kernel/")

set(INFER_MODEL_SRC ${SRC})
list(FILTER INFER_MODEL_SRC INCLUDE REGEX "^src/model/")

set(INFER_DEMO_SRC ${SRC})
list(FILTER INFER_DEMO_SRC INCLUDE REGEX "^src/demo/")

set(INFER_INCLUDE_DIRS
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR})

add_library(infer_core OBJECT ${INFER_CORE_SRC})
add_library(infer_backend OBJECT ${INFER_BACKEND_SRC})
add_library(infer_model OBJECT ${INFER_MODEL_SRC})
add_library(infer ${INFER_DEMO_SRC}
    $<TARGET_OBJECTS:infer_core>
    $<TARGET_OBJECTS:infer_backend>
    $<TARGET_OBJECTS:infer_model>)

foreach(INFER_TARGET infer_core infer_backend infer_model infer)
    target_include_directories(${INFER_TARGET} PUBLIC ${INFER_INCLUDE_DIRS})
endforeach()

if (FEATHER_ENABLE_X86)
    foreach(INFER_TARGET infer_core infer_backend infer_model infer)
        target_compile_definitions(${INFER_TARGET} PUBLIC FEATHER_WITH_X86)
    endforeach()
endif()

target_link_libraries(infer_core PUBLIC Threads::Threads)
target_link_libraries(infer_backend PUBLIC infer_core)
target_link_libraries(infer_model PUBLIC infer_core)
target_link_libraries(infer PUBLIC infer_core infer_backend infer_model)
if (FEATHER_ENABLE_ICU AND ICU_FOUND)
    target_compile_definitions(infer PUBLIC FEATHER_WITH_ICU)
    target_link_libraries(infer PUBLIC ICU::uc ICU::i18n)
    message(STATUS "Qwen tokenizer Unicode normalization: ICU")
else()
    message(STATUS "Qwen tokenizer Unicode normalization: disabled (NFC tokenizers require ICU)")
endif()

if (FEATHER_ENABLE_OPENMP)
    target_compile_definitions(infer_core PUBLIC FEATHER_WITH_OPENMP)
    target_compile_definitions(infer_backend PUBLIC FEATHER_WITH_OPENMP)
    target_link_libraries(infer_core PUBLIC OpenMP::OpenMP_CXX)
    target_link_libraries(infer_backend PUBLIC OpenMP::OpenMP_CXX)
endif()
if (FEATHER_WITH_CUDA)
    # Keep public ABI feature definitions consistent. Vendor runtime calls and
    # libraries belong to infer_backend; core only uses BackendContext.
    target_compile_definitions(infer_core PUBLIC FEATHER_WITH_CUDA)
    target_compile_definitions(infer_backend PUBLIC FEATHER_WITH_CUDA)
    target_link_libraries(infer_backend PUBLIC CUDA::cudart CUDA::cublas)
    if (FEATHER_WITH_CUBLASLT)
        target_compile_definitions(infer_backend PUBLIC FEATHER_WITH_CUBLASLT)
        target_link_libraries(infer_backend PUBLIC CUDA::cublasLt)
    endif()
    if (FEATHER_WITH_CUDNN)
        target_compile_definitions(infer_backend PUBLIC FEATHER_WITH_CUDNN)
        target_include_directories(infer_backend PUBLIC ${CUDNN_INCLUDE_DIR})
        target_link_libraries(infer_backend PUBLIC ${CUDNN_LIBRARY})
    endif()
    set_target_properties(infer_backend PROPERTIES
        CUDA_STANDARD 17
        CUDA_STANDARD_REQUIRED ON
        CUDA_EXTENSIONS OFF)
endif()

add_executable(yolov5_demo demo/yolov5_infer_demo.cc)
add_executable(yolo_demo demo/yolo_infer_demo.cc)
add_executable(execution_plan_benchmark tools/execution_plan_benchmark.cc)
target_link_libraries(execution_plan_benchmark PRIVATE infer)
add_executable(yolov5_benchmark_demo demo/yolov5_benchmark_demo.cc)
add_executable(resnet_demo demo/resnet_infer_demo.cc)
add_executable(resent_demo demo/resent_infer_demo.cc)
add_executable(repvgg_demo demo/repvgg_infer_demo.cc)
add_executable(vit_demo demo/vit_infer_demo.cc)
add_executable(qwen_demo demo/qwen_infer_demo.cc src/demo/qwen_demo.cc)
add_executable(qwen_eval tools/qwen_eval.cc)
target_include_directories(qwen_eval PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen_eval PRIVATE infer)
add_executable(fth_layout_convert demo/fth_layout_convert_demo.cc)
add_executable(flux2_component_probe tools/flux2_component_probe.cc)
target_link_libraries(flux2_component_probe PRIVATE infer)
add_executable(flux2_demo demo/flux2_infer_demo.cc)
target_link_libraries(flux2_demo PRIVATE infer)
add_library(infer_whisper_demo STATIC
    demo/whisper_audio.cc
    demo/whisper_tokenizer.cc
    demo/whisper_runner.cc)
target_link_libraries(infer_whisper_demo PUBLIC infer)
add_executable(whisper_demo demo/whisper_infer_demo.cc)
target_link_libraries(whisper_demo PRIVATE infer_whisper_demo)
add_executable(whisper_probe tools/whisper_probe.cc)
target_link_libraries(whisper_probe PRIVATE infer_whisper_demo)
if (FEATHER_ENABLE_X86)
    add_executable(x86_conv_benchmark_demo demo/x86_conv_benchmark_demo.cc)
endif()
if (FEATHER_ENABLE_X86)
    add_executable(x86_linear_benchmark_demo demo/x86_linear_benchmark_demo.cc)
endif()
if (FEATHER_ENABLE_X86)
    add_executable(x86_softmax_benchmark_demo demo/x86_softmax_benchmark_demo.cc)
endif()
add_executable(int8_quantize tools/int8_quantize.cc)
target_include_directories(int8_quantize PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(int8_quantize infer)
add_executable(int8_calibrate tools/int8_calibrate.cc)
target_include_directories(int8_calibrate PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(int8_calibrate infer)
add_executable(int8_compare tools/int8_compare.cc)
target_include_directories(int8_compare PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(int8_compare infer)
add_executable(int8_trace tools/int8_trace.cc)
target_include_directories(int8_trace PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(int8_trace infer)
if (FEATHER_DEBUG)
    target_compile_definitions(infer_core PUBLIC FEATHER_DEBUG)
    target_compile_definitions(infer_backend PUBLIC FEATHER_DEBUG)
    target_compile_definitions(infer_model PUBLIC FEATHER_DEBUG)
endif()
set_source_files_properties(
    src/kernel/x86/add.cc
    src/kernel/x86/batch_normalization.cc
    src/kernel/x86/block_quantized_linear.cc
    src/kernel/x86/cast.cc
    src/kernel/x86/concat.cc
    src/kernel/x86/conv2d.cc
    src/kernel/x86/div.cc
    src/kernel/x86/erf.cc
    src/kernel/x86/exp.cc
    src/kernel/x86/direct_conv_fp32.cc
    src/kernel/x86/expand.cc
    src/kernel/x86/fc.cc
    src/kernel/x86/flatten.cc
    src/kernel/x86/gemm.cc
    src/kernel/x86/identity.cc
    src/kernel/x86/linear.cc
    src/kernel/x86/linear_fp16.cc
    src/kernel/x86/linear_fp8.cc
    src/kernel/x86/fp8_utils.cc
    src/kernel/x86/linear_fp32.cc
    src/kernel/x86/matmul.cc
    src/kernel/x86/mul.cc
    src/kernel/x86/pointwise_conv_fp32.cc
    src/kernel/x86/pool.cc
    src/kernel/x86/pow.cc
    src/kernel/x86/reduce_sum.cc
    src/kernel/x86/reduce_mean.cc
    src/kernel/x86/relu.cc
    src/kernel/x86/resize.cc
    src/kernel/x86/reshape.cc
    src/kernel/x86/silu.cc
    src/kernel/x86/sigmoid.cc
    src/kernel/x86/slice.cc
    src/kernel/x86/split.cc
    src/kernel/x86/softmax.cc
    src/kernel/x86/sqrt.cc
    src/kernel/x86/sub.cc
    src/kernel/x86/transpose.cc
    src/kernel/x86/qwen_gated_delta.cc
    src/kernel/x86/qwen_gated_delta_sequence.cc
    src/kernel/x86/qwen_depthwise_conv.cc
    src/kernel/x86/qwen_rms_norm.cc
    src/kernel/x86/yolo_decode.cc
   src/kernel/x86/fp8.cc
   PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")
set_property(SOURCE src/kernel/x86/qwen_gated_delta_sequence.cc APPEND PROPERTY COMPILE_OPTIONS "-ffp-contract=off")

# The INT8 X86 convolution has an AVX2 microkernel. Keep the ISA requirement
# local to this source so the rest of the backend retains its existing build
# portability and runtime dispatch behavior.
set_source_files_properties(src/kernel/x86/int8.cc PROPERTIES COMPILE_OPTIONS "-mavx2")
target_include_directories(yolov5_demo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(yolov5_demo infer)
target_include_directories(yolo_demo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(yolo_demo infer)
target_include_directories(resnet_demo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(resnet_demo infer)
target_include_directories(resent_demo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(resent_demo infer)
target_include_directories(repvgg_demo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(repvgg_demo infer)
target_include_directories(vit_demo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(vit_demo infer)
target_include_directories(qwen_demo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(qwen_demo infer)
target_include_directories(yolov5_benchmark_demo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(yolov5_benchmark_demo infer CONAN_PKG::benchmark)
target_include_directories(fth_layout_convert PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(fth_layout_convert infer)
if (FEATHER_ENABLE_X86)
target_include_directories(x86_conv_benchmark_demo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(x86_conv_benchmark_demo infer CONAN_PKG::benchmark)
endif()
if (FEATHER_ENABLE_X86)
add_executable(block_quantized_linear_benchmark tools/block_quantized_linear_benchmark.cc)
target_include_directories(block_quantized_linear_benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(block_quantized_linear_benchmark infer)
target_include_directories(x86_linear_benchmark_demo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(x86_linear_benchmark_demo infer CONAN_PKG::benchmark)
endif()
if (FEATHER_ENABLE_X86)
target_include_directories(x86_softmax_benchmark_demo PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(x86_softmax_benchmark_demo infer CONAN_PKG::benchmark)
endif()
message("${CMAKE_CURRENT_SOURCE_DIR}")

if (BUILD_UNITTEST)
    # MACRO(UNITTEST TESTNAME EXTRA_LIBS)
    #     message("name ${TESTNAME}")
    #     add_executable(${TESTNAME} ${TESTNAME}.cc ${CMAKE_CURRENT_SOURCE_DIR}/unittest_main.cc)
    #     message("test >>>> " ${CMAKE_CURRENT_SOURCE_DIR})
    #     target_include_directories(${TESTNAME}
    #         PRIVATE
    #         ${CMAKE_CURRENT_SOURCE_DIR}/../include
    #         ${CMAKE_CURRENT_SOURCE_DIR/include})
    #     target_link_libraries(${TESTNAME} ${EXTRA_LIBS} CONAN_PKG::gtest)
    # ENDMACRO(UNITTEST)
    file(GLOB TESTS ${CMAKE_CURRENT_SOURCE_DIR}/test/*.cc)
    if (NOT FEATHER_ENABLE_X86)
        list(FILTER TESTS EXCLUDE REGEX "/x86_[^/]*\\.cc$")
        list(FILTER TESTS EXCLUDE REGEX "/common_int8_kernel_test\\.cc$")
    endif()
    add_executable(unit_tests ${TESTS})
    target_include_directories(unit_tests PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(unit_tests infer infer_whisper_demo CONAN_PKG::gtest)
    enable_testing()
    add_test(NAME infer_unit_tests COMMAND unit_tests)
    set_tests_properties(infer_unit_tests PROPERTIES
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()
message("\n")
message("unittest: " ${BUILD_UNITTEST})
message("debug: " ${FEATHER_DEBUG})
message("cuda: " ${FEATHER_WITH_CUDA})
message("cudnn: " ${FEATHER_WITH_CUDNN})
message("cublasLt: " ${FEATHER_WITH_CUBLASLT})
if (FEATHER_WITH_CUDA)
    message("cuda toolkit root: " ${CUDAToolkit_ROOT})
    message("cuda architectures: " ${CMAKE_CUDA_ARCHITECTURES})
    message("cudnn include: " ${CUDNN_INCLUDE_DIR})
    message("cudnn library: " ${CUDNN_LIBRARY})
endif()
message("\n")
