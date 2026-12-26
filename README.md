# rumlx

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-red.svg)](https://github.com/the-shop/mitnc/blob/v1.1/LICENSE)

纯 Rust 单二进制 Apple Silicon 本地多模态推理引擎与控制台。编译产物仅为单个独立 Mach-O 可执行文件 `rumlx`（`minos = 15.0`，约 `54 MiB`），内置零构建 Web 控制台与全部 **5 份 GPU 着色器库**（`mlx.metallib`、`rumlx_mlx_base.metallib`、`rumlx_mlx_nax.metallib`、`rumlx_base.metallib`、`rumlx_nax.metallib`）；五大核心推理模态（`llm`、`image`、`tts`、`asr`、`video`）运行时**零 Python、零 venv、零 Node、零 `ffmpeg`、零 Swift 外部依赖**，拷贝到任意空目录在 `env -i` 下即可独立运行。可选的 `:9006` 本地视频修复模态（`rumlx-restore`）仅在容器解码/封装阶段调用系统 `ffmpeg`/`ffprobe`。

## 核心架构与 v2.0 特性

- **OS 进程级隔离监督器（`rumlx-ctl`）**：主进程监听控制面端口，按需自派生（`self-exec`）各模态子进程 `rumlx worker --kind <modality>`。单个模态发生 Metal OOM 或异常退出仅影响该槽位，控制面与其他已启动模型持续在线；主进程通过 `kqueue EVFILT_PROC` 与继承匿名管道实现**父死子灭**，不留孤儿进程。
- **双引擎 GPU 后端（兼容 M1–M6，`MACOSX_DEPLOYMENT_TARGET = 15.0`）**：
  - **MLX `v0.32.5` + 自研 Metal 3.2 / Metal 4 NAX 原语桥（`rumlx-mlx`）**：服务 LLM、Image、TTS、ASR；在保持 Mach-O `minos = 15.0` 下解耦 Metal 4 NAX 双门禁，M5/M6 自动启用 NAX 算子，M1–M4 自动走离线 Metal 3.2 路径。
  - **原生 Metal 4 NAX + MPS 引擎（`rumlx-metal`）**：服务 Video（FastH3），零 MLX 依赖，内置 Hadamard-256 旋转 W8A8 INT8 NAX GEMM、动态 VSA 稀疏注意力、双缓冲 SSD 流式加载及原生 `AVAssetWriter` H.264 + AAC MP4 封装。
- **LLM 极速投机解码与融合内核**：
  - 支持 **Lightning MTP**（多请求连续批共享验证 + `CoarseDraftHead`）、**DFlash2 Turbo**（60% `DraftVocabulary` + 动态 `DFlashConfidenceSizer` 严格 causal 停时）、**双向 DSpark**（Inkling-2 / DeepSeek-V4.1）、**Gemma 4 无状态助手头**（逻辑时间滑窗环回滚）、**`ContextCopy-15`**、0-ULP `row_exact_verify` 与融合单 Launch GDN / QSA / 16-Head GPU PLE / `banded_sink_attn` / `gemma4_moe_decode`。
- **纯 Rust 原生 GGUF + 极限内存优化 + `oQh v1 & v2` 全量算子**：
  - 纯 Rust GGUF v2/v3 多分片与 `mmproj` 流式加载（`F_NOCACHE` + `<= 32 MiB` 暂存 + 27 种 `MDGG0001` GPU 重排 + Metal 3.2 / Metal 4 NAX 实时计算核 + 内存级 Tokenizer）。
  - **237 MiB** 硬上限连续 Flat Arena SSD `PleRowCache`、唯一专家分块 `OffloadSwitchLinear`（支持 48/64 GB 低内存机型弹性卸载）、**4.5 bpw NVFP4 KV Cache**（GQA8 / GQA12）。
  - 完整支持 **`oQh v1`**（Hadamard 旋转行缩放/GS128 分组仿射 + 分架构 SiLU/Sigmoid Producer FWHT）与 **`oQh v2`**（FITQ 16×16 Trellis 全 7 码型 `T2..T6` + `TrellisLinear` / `TrellisMoE` / `TrellisExperts`）。
- **现代 7 组 LLM 架构家族（统一 `LlmModel: Send` + `ModelChatAdapter`）**：
  - 覆盖 **`Qwen4-MoE`**、**`Qwen3.5/3.6/3.8` + `Qwen3-Next`**、**`Inkling-2-Mini`**（48-visit 循环无 RoPE + NVFP4/MXFP8/Affine8 三格式混量 + 双向 DSpark）、**`Inkling Small`**（8-head MTP）、**`Hy-MT3-30B-A3B`（`glm4_moe` / `hy_v3`）**、**`Gemma 4`**（稠密 + MoE + donor KV）及 **`DeepSeek-V4.1 Flash`**（单机量化 Flash 版：CSA2、mHC、纯 Rust `PCG64` SSD Engram、DSpark）；自动隔离草稿目录并显式拒绝老旧架构与超单机非 Flash 完整版。
- **动态统一内存准入与零开销内部可视化**：
  - 基于 Mach `host_statistics64` 与 Metal `recommendedMaxWorkingSetSize` 实时准入；所有 Worker 暴露静态拓扑 `/api/graph` 与 4 Hz SSE `/api/trace/stream`（仅订阅期间收集专家分布热图，关闭订阅零开销）。

## 端口分配（默认 `--port 9000`）

若指定 `--port <P>`，各模态 Worker 自动映射到 `P+1` 至 `P+6`（同类模型单实例互斥，冲突返回 `409 Conflict`）：

| 端口 | 组件 / 模态 | 兼容 API 路由 | 说明 |
| --- | --- | --- | --- |
| `:9000` | 控制面 & 内嵌 Web UI | `GET /`, `/api/*`, `/proxy/{kind}/*` | 控制台、同源流式反代、TTS 自动调 ASR 回填 `ref_text` |
| `:9001` | LLM (`llm`) | `POST /v1/chat/completions` | 现代 7 组 LLM、流式/非流式对话、思考块、工具调用、多模态视觉 |
| `:9002` | 图像 (`image`) | `POST /v1/images/generations` | 文生图 / 图生图（PNG `b64_json`）、步间进度与取消 |
| `:9003` | 语音合成 (`tts`) | `POST /v1/audio/speech` | 64 帧流式因果 DAC（WAV/PCM）、多参考声音克隆 |
| `:9004` | 语音识别 (`asr`) | `POST /v1/audio/transcriptions` | 多语种转写、`verbatim`/`clean` 模式、词级时间戳、SRT/VTT |
| `:9005` | 视频生成 (`video`) | `POST /v1/videos/generations` | 音画同步 T2AV（H.264 + AAC MP4）、按权重能力自动门控 |
| `:9006` | 视频修复 (`restore`) | `POST /v1/restore/jobs` | 仅限本机回环；Topaz-StarLightPrecise 本地视频修复（调用系统 `ffmpeg`/`ffprobe`） |

每个运行中的 Worker 均直接提供 `/health`、`/v1/models`、`/api/stats`、`/api/progress`、`/api/cancel`、`/api/graph`、`/api/trace`、`/api/trace/stream` 与 `/api/trace/reset`。

## Apple M5 Max (128 GB) 实测验收基准

以下全部数据均在 Apple M5 Max（18C CPU / 40C GPU / Metal 4 NAX / 128 GB 统一内存 / macOS 27.2.1）上由独立重定位单二进制 `target/release/rumlx`（`minos = 15.0`，`env -i PATH=/usr/bin:/bin HOME=/tmp`）及 `--release` 串行实机测试采集（关闭 SSE 订阅采集纯吞吐，另行开启 `/api/trace/stream` 验证全层/专家计数）：

| 模态 | 实盘验证模型 | 架构标识 | 实测速度 / 耗时 | 真实内存占用 (`phys_footprint`) | 关键验证点 |
| --- | --- | --- | --- | --- | --- |
| **LLM** | `Qwen4-35B-A3B-Uncensored-oQ6e-mtp` | `qwen4_moe` | MTP **`142.23 tok/s`**（`env -i` `134.90`）；DFlash2 文 **`142.30`** / 代码 **`163.36 tok/s`**（`env -i` `158.75`，TTFT **`72.9 ms`**） | `46.4–46.7 GiB` | 40L/256E SSE、双请求并发 MTP + 前缀缓存 100% 比特一致、0-ULP `row_exact_verify` `116.98 tok/s` |
| **LLM (GGUF)** | `Qwen3.8-Flash-Next-Uncensored-GGUF`（80 GB） | `qwen4_moe` | 暖态 256-tok **`54.73 tok/s`**（E2E `54.28 tok/s`） | **`53.94–54.21 GiB`**（`<= 58 GiB` 门禁） | 纯 Rust 多分片 GGUF + 26.8 GiB SSD PLE（237 MiB Arena）+ 48L/512E SSE + 中英双语零 `U+FFFD` |
| **LLM** | `Inkling-2-Mini-Uncensored-MLX-oQ8` | `inkling2_loop` | Standard **`61.12 tok/s`**；双向 DSpark **`73.23 tok/s`**（`1.20x`，接受率 `51.86%`；`env -i` 256-tok `62.52 tok/s`） | `17.34–19.30 GiB` | 24 层 3 趟 48 visits 无 RoPE、NVFP4+MXFP8+Affine8 混量、0-ULP 376-tok 逐字一致、48V/128E SSE |
| **LLM** | `Hy-MT3-30B-A3B-abliterated-MLX`（2 级子目录） | `glm4_moe_hy_v3` | 暖态 256-tok **`117.71 tok/s`**（TTFT `186.2 ms`） | `21.37–21.38 GiB` | 2 级嵌套目录自动发现、精确无偏 `noaux_tc`（`2.826`）、EOS `120025`、47/47 MoE×128E SSE |
| **Image** | `Qwen-Image-2.1-Turbo` | `qwen_image21` | 512×512 4 步暖态 **`1.16 s`** | `23.98 GiB` | 34/34 图节点激活、Q4 就地量化 + 3 轴 RoPE + Prompt 缓存 |
| **TTS** | `fish-audio-drama-3-4bit` | `fish_drama3` | 暖态 **`1.66 s`**（WAV 430 KB，~2.9× 实时） | `26.41 GiB` | 55/55 图节点激活、64 帧流式 DAC、联合音色前缀缓存 |
| **ASR** | `cohere-transcribe-2.0-8bit` | `cohere_asr_v2` | 暖态 **`0.07 s`**（17.76s 长音频冷态 `0.92 s`，`19.3×` 实时） | `2.75 GiB` | 60/62 图节点激活、与 Fish TTS 端到端闭环逐字转写一致 |
| **Video** | `FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree` | `minimax_h3_fast` | 768×448 49 帧 4 步冷态 **`47.76–50.80 s`** / 暖态 **`40.35 s`** | **`30.70–32.61 GiB`**（`<= 40 GiB` 门禁） | 105/105 图节点激活、Metal 4 NAX W8A8 Hadamard-256 + 动态 VSA + 原生 H.264/AAC MP4 |

## 支持的全部现代 LLM 架构家族

| 架构家族 | `ArchitectureId` | 载体支持 | 关键特性 |
| --- | --- | --- | --- |
| Qwen4 MoE / Flash-Next | `qwen4_moe` | Safetensors / `oQh v1 & v2` / GGUF | GDN + QSA + 16-Head GPU/SSD PLE + Lightning MTP / DFlash2 / NVFP4 KV |
| Qwen3.5 / 3.6 / 3.8 / Qwen3-Next | `qwen3_5` | Safetensors / ModelOpt / `oQh` / GGUF | 3:1 SiLU-GDN、`in_proj_qkvz`/`in_proj_ba` 拆分、YaRN 1M、MTP / DFlash2 |
| Inkling-2-Mini | `inkling2_loop` | Safetensors / `oQh v2` / GGUF | 48-visit 循环无 RoPE、Attention Residuals、三格式混量、双向 DSpark、视觉 |
| Inkling Small | `inkling_small` | Safetensors / `oQh v2` | muP 非循环 MoE + 8-Head 级联 MTP |
| Hy-MT3 / GLM4-MoE / Hy-V3 | `glm4_moe_hy_v3` | Safetensors（含 2 级嵌套目录） | L0 稠密 + L1..47 128E/8A 精确无偏 `noaux_tc`、无后缀 & `:opensource` 双模板 |
| Gemma 4 | `gemma4` | Safetensors | 稠密 & 26B-A4B MoE、donor KV 共享、`gemma4_moe_decode` 融合核、无状态 4 层助手头 |
| DeepSeek-V4.1 Flash（量化单机版） | `deepseek_v41_flash` | Safetensors / `oQh v1 & v2` | CSA2 余数回滚、mHC Sinkhorn、纯 Rust `PCG64` SSD Engram、双向 DSpark、非 Flash 巨型尺寸拦截 |

## 安装与启动

### 1. 构建并安装单二进制

需要 Apple Silicon Mac、macOS 15+（M5/M6 Metal 4 NAX 推荐 macOS 26.2+）、Xcode Command Line Tools 与 Rust 工具链：

```bash
# 编译发布版单二进制（产物：target/release/rumlx，minos = 15.0）
cargo build --release

# 安装至 ~/.local/bin/rumlx 并自动校验单二进制完整性
./scripts/install-macos.sh

# 或指定安装目录
./scripts/install-macos.sh --dir /usr/local/bin
```

### 2. 环境体检与模型发现

```bash
# 检查芯片、Metal 4 NAX、Mach 内存、Wired 90% 上限与 5 份内嵌 metallib SHA-256
rumlx doctor

# 扫描本地模型目录（支持 2 级子目录、单/分片 GGUF，自动过滤草稿子目录）
rumlx models --models-dir /Volumes/DFBBDISK/ai/local/models
```

### 3. 启动控制面与 Web 控制台

```bash
rumlx serve --host 0.0.0.0 --port 9000 --models-dir /Volumes/DFBBDISK/ai/local/models
```

启动后在浏览器访问 `http://127.0.0.1:9000`（或局域网 IP `:9000`）即可启停模型、调整参数、使用 5 模态交互工作台并查看实时吞吐、DAG 激活与 MoE 专家分布热图。

## OpenAI 兼容调用示例

```bash
# LLM 对话（直连 :9001 或经控制面 :9000/proxy/llm）
curl -sN http://127.0.0.1:9001/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-Uncensored-oQ6e-mtp","stream":true,"messages":[{"role":"user","content":"用两句话解释 Apple Silicon 统一内存。"}]}'

# 图像生成（:9002）
curl -s http://127.0.0.1:9002/v1/images/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"A red ceramic teapot on a wooden table in morning light","width":1024,"height":1024,"steps":4}'

# 语音合成（:9003，声音克隆通过控制面 /proxy/tts 可在运行 ASR 时自动回填 ref_text）
curl -s http://127.0.0.1:9003/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"欢迎使用纯 Rust 本地语音合成引擎。","response_format":"wav"}' \
  --output speech.wav

# 语音识别（:9004）
curl -s http://127.0.0.1:9004/v1/audio/transcriptions \
  -F 'file=@sample.wav' -F 'language=auto' -F 'transcript_mode=clean'

# 音画同步视频生成（:9005）
curl -s http://127.0.0.1:9005/v1/videos/generations \
  -H 'Content-Type: application/json' \
  -d '{"prompt":"Ocean waves breaking against coastal cliffs at golden hour","width":768,"height":448,"num_frames":49,"steps":4}'
```

## Workspace 结构

- `crates/rumlx-core`：模型目录发现 v2（2 级目录、GGUF 元数据、`oQh`、草稿隔离）、硬件与内存准入、静态架构图与零屏障追踪
- `crates/rumlx-mlx` / `mlx-sys`：MLX `v0.32.5`、嵌入式 `mlx/rumlx_mlx_{base,nax}.metallib`、`RumlxMetalPrimitive` 桥、纯 Rust GGUF 加载与核、`oQh v1/v2` Trellis、NVFP4 KV、融合 GDN/QSA/Inkling2/Gemma4 算子
- `crates/rumlx-metal`：原生 Metal 4 NAX + MPS 引擎、`rumlx_{base,nax}.metallib`、`SsdBlockStreamer` 与 `AVAssetWriter` MP4 封装
- `crates/rumlx-audio-io`：纯 Rust 音频解码（`symphonia`）、重采样（`rubato`）、STFT/Mel 与流式 WAV 编码
- `crates/rumlx-server`：共享 Worker HTTP 基础路由、父死子灭看门狗、SSE 实时追踪与取消机制
- `crates/rumlx-llm` / `rumlx-image` / `rumlx-tts` / `rumlx-asr` / `rumlx-video`：五大核心零外部依赖模态推理引擎（LLM 覆盖 7 组现代模型族与统一投机解码）
- `crates/rumlx-restore`：可选本地视频修复模态引擎（`:9006`，Topaz-StarLightPrecise，仅限回环访问，容器解码/封装调用系统 `ffmpeg`/`ffprobe`）
- `crates/rumlx-ctl` & `web/`：控制面监督器、流式反代与内嵌零构建 Web SPA
- `crates/rumlx-cli`：`rumlx` 单二进制入口（`serve` / `worker` / `models` / `doctor`）
