# rumlx

纯 Rust 单二进制 Apple Silicon 本地多模态推理引擎与控制台。编译产物仅为单个独立 Mach-O 可执行文件 `rumlx`，内置零构建 Web 控制台与全部 3 份 GPU 着色器库（`mlx.metallib`、`rumlx_base.metallib`、`rumlx_nax.metallib`），运行时**零 Python、零 Node、零 `ffmpeg` 外部依赖**，拷贝到任意空目录即可独立启动。

## 核心架构

- **OS 进程级隔离监督器（`rumlx-ctl`）**：主进程监听控制面端口，按需自派生（`self-exec`）各模态子进程 `rumlx worker --kind <modality>`。单个模态发生 Metal OOM 或异常退出仅影响该槽位，控制面与其他已启动模型持续在线；主进程通过 `kqueue EVFILT_PROC` 与继承匿名管道实现**父死子灭**，不留孤儿进程。
- **双引擎 GPU 后端**：
  - **MLX 引擎（`rumlx-mlx`）**：服务 LLM、Image、TTS、ASR；进程启动首行按 SHA-256 原子解压内嵌 `mlx.metallib` 并注入路径，在 M5/M6 macOS 26.2+ 上完整启用 Metal 4 NAX。
  - **原生 Metal 4 NAX + MPS 引擎（`rumlx-metal`）**：服务 Video（FastH3），零 MLX 依赖，内置 Hadamard-256 旋转 W8A8 INT8 NAX GEMM、动态 VSA 稀疏注意力、双缓冲 SSD 流式加载，以及基于 `AVAssetWriter` 的原生 H.264 + AAC MP4 封装。
- **动态统一内存与 Metal Wired 准入**：通过 macOS Mach `host_statistics64` 与 Metal `recommendedMaxWorkingSetSize` 实时评估各模态运行态预算（绝不以目录磁盘体积粗暴判定），支持多模态并发安全准入与低内存机型自适应流式策略。
- **零开销内部架构可视化**：所有 Worker 暴露静态拓扑 `/api/graph` 与 4 Hz SSE `/api/trace/stream`，前向仅做 CPU `AtomicU64` 计数（无层间 GPU 同步屏障）；仅在 Web 面板订阅期间于步末自然 `eval` 后统计 256 专家 MoE 激活热图。

## 端口分配（默认 `--port 9000`）

若指定 `--port <P>`，各模态 Worker 自动映射到 `P+1` 至 `P+5`（同类模型单实例互斥，冲突返回 `409 Conflict`）：

| 端口 | 组件 / 模态 | 兼容 API 路由 | 说明 |
| --- | --- | --- | --- |
| `:9000` | 控制面 & 内嵌 Web UI | `GET /`, `/api/*`, `/proxy/{kind}/*` | 控制台、同源流式反代、TTS 自动调 ASR 回填 `ref_text` |
| `:9001` | LLM (`llm`) | `POST /v1/chat/completions` | OpenAI 流式/非流式对话、推理块、工具调用、可选视觉输入 |
| `:9002` | 图像 (`image`) | `POST /v1/images/generations` | 文生图 / 图生图（PNG `b64_json`）、步间进度与取消 |
| `:9003` | 语音合成 (`tts`) | `POST /v1/audio/speech` | 64 帧流式因果 DAC（WAV/PCM）、多参考声音克隆 |
| `:9004` | 语音识别 (`asr`) | `POST /v1/audio/transcriptions` | 多语种转写、`verbatim`/`clean` 模式、词级时间戳、SRT/VTT |
| `:9005` | 视频生成 (`video`) | `POST /v1/videos/generations` | 音画同步 T2AV（H.264 + AAC MP4）、按权重能力自动门控 |

每个运行中的 Worker 均直接提供 `/health`、`/v1/models`、`/api/stats`、`/api/progress`、`/api/cancel`、`/api/graph`、`/api/trace`、`/api/trace/stream` 与 `/api/trace/reset`。

## 五大基准模型能力表

| 模态 | 基准模型 | 架构标识 | 关键特性与内存策略 | 最低内存建议 |
| --- | --- | --- | --- | --- |
| **LLM** | `Qwen4-35B-A3B-Uncensored-oQ6e-mtp` | `qwen4_moe` | 40 层混合（30 Gated DeltaNet + 10 QSA）256×8 MoE、Layer-1 PLE（自动 `in_ram`/`ssd`）、MTP 推测解码、双形态快照前缀缓存 | ≥48 GB（PLE 走 SSD）；≥96 GB 全常驻 |
| **Image** | `Qwen-Image-2.1-Turbo` | `qwen_image21` | 32 层 DiT 逐分片就地 Q4/Q8 量化 + 3 轴 RoPE + 4 步 FlowMatch Turbo + Qwen3-VL-8B 文本编码器三档驻留（`Resident`/`UnloadAfterEncode`/`SsdLayerStream`）+ Prompt LRU 缓存 | ≥16 GB（Q4 + 文本编码器流式） |
| **TTS** | `fish-audio-drama-3-4bit` | `fish_drama3` | 40 层混合 MoE 骨干 + 13 层跨帧 Codebook Tower + 64 帧流式 Fish S1 DAC + 联合音色前缀 LRU 缓存（克隆强制校验 `ref_text`，经控制面代理可自动调 ASR 回填） | ≥36 GB |
| **ASR** | `cohere-transcribe-2.0-8bit` | `cohere_asr_v2` | 8× BF16 下采样 + 48 层 Conformer + 8 层 GQA/MHA 解码器 + L8/L24 词级时间戳对齐 + 35s 静音谷长音频切分 | ≥16 GB（运行态约 2.8 GiB） |
| **Video** | `FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree` | `minimax_h3_fast` | 4 步 DMD 蒸馏（`[999,749,500,250]`）+ 50 层 DiT 动态 VSA + Metal 4 NAX W8A8 Hadamard-256 / M1–M4 MPS FP16 解耦调度 + 单层流式 Qwen3-VL-32B + 原生 `AVAssetWriter` MP4 | ≥16 GB（两块流式低分）；128 GB M5 峰值 ≤40 GiB |

## 安装与启动

### 1. 构建并安装单二进制

需要 Apple Silicon Mac、macOS 15+（M5/M6 Metal 4 NAX 推荐 macOS 26.2+）、Xcode Command Line Tools 与 Rust 工具链：

```bash
# 编译发布版单二进制（产物：target/release/rumlx）
cargo build --release

# 安装至 ~/.local/bin/rumlx 并自动校验单二进制完整性
./scripts/install-macos.sh

# 或指定安装目录
./scripts/install-macos.sh --dir /usr/local/bin
```

### 2. 环境体检与模型发现

```bash
# 检查芯片、Metal 4 NAX、Mach 内存、Wired 90% 上限与 3 份内嵌 metallib SHA-256
rumlx doctor

# 扫描本地模型目录，显示架构、运行态预估内存与兼容性
rumlx models --models-dir /Volumes/DFBBDISK/ai/local/models
```

### 3. 启动控制面与 Web 控制台

```bash
rumlx serve --host 0.0.0.0 --port 9000 --models-dir /Volumes/DFBBDISK/ai/local/models
```

启动后在浏览器访问 `http://127.0.0.1:9000`（或局域网 IP `:9000`）即可启停模型、调整参数、使用 5 模态交互工作台并查看实时吞吐、DAG 激活与 256 专家 MoE 热图。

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

- `crates/rumlx-core`：模型目录发现、硬件与内存准入、静态架构图与零屏障追踪
- `crates/rumlx-mlx` / `mlx-sys`：嵌入式 `mlx.metallib`、MLX FFI、共享量化/MoE/GatedDeltaNet/KV 算子
- `crates/rumlx-metal`：原生 Metal 4 NAX + MPS 引擎、`rumlx_base/nax.metallib`、`SsdBlockStreamer` 与 `AVAssetWriter` MP4 封装
- `crates/rumlx-audio-io`：纯 Rust 音频解码（`symphonia`）、重采样（`rubato`）、STFT/Mel 与流式 WAV 编码
- `crates/rumlx-server`：共享 Worker HTTP 基础路由、父死子灭看门狗、SSE 实时追踪与取消机制
- `crates/rumlx-llm` / `rumlx-image` / `rumlx-tts` / `rumlx-asr` / `rumlx-video`：五大模态推理引擎
- `crates/rumlx-ctl` & `web/`：控制面监督器、流式反代与内嵌零构建 Web SPA
- `crates/rumlx-cli`：`rumlx` 单二进制入口（`serve` / `worker` / `models` / `doctor`）
