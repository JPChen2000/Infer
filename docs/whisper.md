# Whisper 语音识别

`whisper_demo` 将本地 WAV 转为原语言文字。模型导出为原生 FTH encoder 和带 KV 缓存的 decoder，音频处理、语言检测、贪心解码和文本还原都由 C++ 执行，运行时不依赖 Python、PyTorch、ONNX Runtime 或 whisper.cpp。

首版面向多语言 **Whisper tiny/base** 架构，batch=1、FP32。已完成真实 tiny 权重的中英文转写及 Common CPU / CUDA 对照；base 已校验官方配置和真实权重头中的全部形状，尚未完成真实 base 转写验收。

## 准备与导出模型

Python 仅用于权重转换和参考验证。转换依赖 `numpy`、`ml_dtypes`、`safetensors`、`torch`；下载可使用 `huggingface_hub`：

```sh
python -m pip install numpy ml_dtypes safetensors torch huggingface_hub
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    'openai/whisper-tiny',
    local_dir='models/whisper-source/tiny',
    allow_patterns=['*.safetensors', 'config.json', 'generation_config.json',
                    'tokenizer.json', 'tokenizer_config.json', 'vocab.json',
                    'merges.txt', 'added_tokens.json', 'preprocessor_config.json'],
)
PY
python tools/export_whisper_model.py \
  --model-dir models/whisper-source/tiny \
  --output-dir models/whisper-tiny
```

下载受网络环境限制时可在运行下载命令前设置 `HF_ENDPOINT=https://hf-mirror.com`。也可以直接提供完整的本地 Hugging Face snapshot。`whisper-base` 使用相同命令，替换仓库和目录；不接受量化 checkpoint 或 OpenAI `.pt` 格式。

输出目录包含 `encoder.fth`、`decoder.fth`、`whisper.resources` 和 `export_info.json`。后者记录源文件 SHA256 和导出配置；资源文件保存精确词表字节、特殊 token、语言和抑制 token 配置。导出器先校验全部权重形状和有限值，再发布完整模型目录；非空输出目录会被拒绝，以保留已有模型。tiny 的本机导出文件合计约 221 MiB。

## 构建与运行

沿用项目的 CMake / Conan 1.x 构建流程：

```sh
cmake -S . -B build-cpu -DFEATHER_ENABLE_CUDA=OFF -DBUILD_UNITTEST=ON
cmake --build build-cpu --parallel 4
build-cpu/bin/whisper_demo \
  --model-dir models/whisper-tiny \
  --audio sample.wav --backend host --language auto
```

CUDA 构建需要匹配的 Toolkit 和 GPU 架构；例如 RTX 4070 使用 `89`：

```sh
cmake -S . -B build-cuda -DFEATHER_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DBUILD_UNITTEST=ON
cmake --build build-cuda --parallel 4
build-cuda/bin/whisper_demo \
  --model-dir models/whisper-tiny \
  --audio sample.wav --backend cuda --language zh --max-new-tokens 128
```

`--language auto` 限制在模型语言 token 上检测语言；`zh`、`en` 等代码固定识别语言。标准输出只有转写文字，标准错误输出语言、生成 token 数和总耗时。`common` 使用通用 CPU 实现，`host` 自动选择宿主 CPU 路径，`x86` 请求 x86 路径并允许缺失算子回退 Common。显式 CUDA 路径要求数值节点具有 CUDA 实现，CPU-only 构建请求 CUDA 会报错。

输入要求：16 kHz、单声道、PCM16 或 IEEE float32 的小端 RIFF/WAVE，长度为 1～480000 个样本。其他格式可预先转换，例如将前 30 秒转成兼容 WAV：

```sh
ffmpeg -i input.mp3 -t 30 -ar 16000 -ac 1 -c:a pcm_s16le sample.wav
```

当前不包含麦克风采集、重采样、长音频分段、翻译、beam search、时间戳、VAD 或静音过滤。Whisper 可能对静音产生文字，tiny 也可能误识别发音；应用需要按场景评估模型质量。生成遇到 EOS、`--max-new-tokens` 或模型总序列容量即停止；达到长度限制可能截断一句话。

## C++ 接入

链接独立目标 `infer_whisper_demo`，头文件位于 `demo/`：

```cpp
#include "demo/whisper_runner.h"

feather::demo::WhisperRunner runner;
feather::demo::WhisperOptions options;
options.language = "auto";
options.backend = feather::demo::WhisperBackend::kCommon;
auto status = runner.Load("models/whisper-tiny", options);
feather::demo::WhisperResult result;
if (status.ok()) status = runner.TranscribeWav("sample.wav", &result);
// Check status before using result.text / result.language / result.tokens.
```

已有 16 kHz 单声道浮点样本可调用 `Transcribe(samples, &result)`。同一个 runner 的调用需要串行执行。模型和执行计划只加载一次，每次转写重新编码音频并清空 decoder 状态；转写失败保留调用者原有结果，下一次请求重新初始化状态。失败的 `Load()` 会卸载先前模型。

Whisper demo 支持代码单独构建，头文件不属于框架 `include/` 公共接口。计算使用已有 Conv2D、LayerNormalization、基础 GELU、ScaledDotProductAttention 和 CachedAttention；encoder 一次生成 cross-attention K/V，逐 token decoder 重用这些投影及 self-attention KV。

## 验证范围与复现

已验证：

- WAV 边界、格式、非有限值、截断和错误结果保留；80/128 Mel 特征的 10 组独立 Transformers / PyTorch 对照，最大 Transformers 绝对误差约 `1.2e-7`。
- 缩小但完整的两层 encoder / 两层 decoder 网络，在 Common 和 CUDA 上对照 encoder 输出、所有 cross K/V、连续八步 logits 和最终 self-attention KV；FP32 比较使用 `atol=2e-5, rtol=3e-4`。
- 词表字节、UTF-8、特殊 token、语言检测、前缀、抑制策略、EOS、生成预算、重复调用、失败恢复，以及编译前后边界形状一致性。
- 真实 `openai/whisper-tiny`，源版本 `169d4a4341b33bc18d8881c4b69c2e104e1cc0af`，中英文录音均在 Common 和 CUDA 上与明确配置的 HF 贪心参考对齐。

真实样本及一次本机测量（RTX 4070；总耗时含模型加载）。Common 和 Host 验证期间存在并行进程，以下记录仅用于复现验收，不是隔离环境下的性能基准；Host 列使用自动语言检测：

| 录音 | 长度 | 输出 token 数 | Common CPU | Host CPU | CUDA | 与 HF 参考 |
| --- | --- | --- | --- | --- | --- | --- |
| Narsil/asr_dummy `1.flac` 英语 | 10.435 秒 | 38 | 约 166 秒 | 约 3.73 秒 | 约 0.70 秒 | 文本、语言及 token 数一致 |
| FLEURS `cmn_hans_cn` test 首条，id=1906 | 10.38 秒 | 23 | 约 158 秒 | 约 3.39 秒 | 约 0.48 秒 | 文本、语言及 token 数一致 |

中文录音原文为“这并不是告别。这是一个篇章的结束，也是新篇章的开始。”tiny 与参考都输出“这并不是告别这是一个偏胶的结束也是新偏胶的开始”。这些检查确认原生推理与参考的一致性，不构成中文识别准确率、WER/CER 或全量数据集质量评估。

本机权重源文件与 SHA256 位于 `models/whisper-source/tiny/source_manifest.json`；录音来源、版本、哈希和验收 JSON 保存在 `models/whisper-audio/`。模型和录音由 Git 忽略。base 的真实配置和 safetensors header 形状检查记录位于 `models/whisper-source/base-shapes/`。

```sh
build-cuda/bin/unit_tests --gtest_filter='Whisper*:*ResourceFixture*'
FEATHER_WHISPER_PROBE="$PWD/build-cuda/bin/whisper_probe" \
  python tools/whisper_audio_test.py
FEATHER_WHISPER_PROBE="$PWD/build-cuda/bin/whisper_probe" \
FEATHER_FLUX2_PROBE="$PWD/build-cuda/bin/flux2_component_probe" \
  python tools/whisper_export_test.py
python tools/whisper_resources_test.py
FEATHER_WHISPER_DEMO="$PWD/build-cuda/bin/whisper_demo" \
  python tools/whisper_runner_test.py
```

Python 参考测试另外需要 `transformers`，音频实测脚本还需要 `soundfile`。纯 CPU 环境设置 `FEATHER_TEST_CUDA=0` 省略 CUDA 数值组合，并将可执行文件路径换成 CPU 构建目录。

对自己的真实录音与本地源模型做完整参考比较：

```sh
python tools/whisper_reference_test.py \
  --source-dir models/whisper-source/tiny --model-dir models/whisper-tiny \
  --audio sample.wav --language zh --backends host cuda \
  --demo build-cuda/bin/whisper_demo --output whisper-validation.json
```
