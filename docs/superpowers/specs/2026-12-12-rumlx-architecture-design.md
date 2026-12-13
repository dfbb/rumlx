# `rumlx` 架构设计文档（v1.2 审计定稿版）

> 日期：2026-12-12
> 目标仓库：`https://github.com/dfbb/rumlx`
> 目标平台：macOS（Apple Silicon M1–M6；核心开发与基准测试机为 Apple M5 Max / 128 GB 统一内存 / macOS 27.2.1 / Metal 4）

---

## 1. 背景与核心动机（Intent & Why）

当前本机本地推理依赖 `ctl.py` 调度多套异构引擎（`omlx`、`mflux`、`mlx-audio`、`h3-metal` 等），每类模型需要独立的 Python 虚拟环境、依赖链与外部工具（如 `ffmpeg`），安装复杂、维护割裂且启动与运维门槛高。

`rumlx` 的目标是从零构建一个**纯 Rust、单程序分发的 All-in-One macOS 本地推理引擎**：让任何 Apple Silicon Mac 用户只需安装一个原生程序，即可零 Python、零 venv、零外部 `ffmpeg` 依赖地开箱运行**文本（LLM）、图像、TTS、ASR、视频**五类本地推理服务，并通过内置 Web 界面完成模型启停、交互测试、吞吐监控与内部层级/专家激活可视化。

---

## 2. 目标、非目标与反目标（Goals, Non-Goals, Anti-Goals）

### Goals（必须达成）
1. **单程序极简体验**：交付单一原生 `rumlx` 可执行文件（可进一步封装为 `.app` / Homebrew Formula），内置 Web 前端静态资源与内嵌 `mlx.metallib`（通过自有 C++ FFI 注入解压路径），零 Python/venv/ffmpeg 依赖。
2. **高度模块化**：控制面、通用服务协议、MLX 底座、原生 Metal 底座与 5 类模态引擎严格解耦；新增模型家族只需在对应模态 crate 注册实现，不影响其他模态。
3. **速度优先**：在 M5 Max 上逐项对齐参考引擎的核心加速技术（`omlx`、`mflux`、`mlx-audio`、`h3metal`/`mmh3`），热路径无多余框架抽象、无 Python GIL、无不必要的 GPU 同步屏障。
4. **全系 Apple Silicon 硬件自适应**：在 M5/M6 上默认启用 Metal 4 NAX 矩阵单元追求极速；在 M1–M4 及中小内存 Mac 上按真实权重体积与 `recommendedMaxWorkingSetSize` 自动启用 FP16/MPS、逐层/按块 SSD 流式加载，或对超出硬件物理承载能力的特定大模型给出清晰最低内存门禁（不虚标可运行档位）。
5. **进程崩溃隔离与统一内存配额治理**：端口 `9001`–`9005` 按模态运行在独立 OS 子进程中，实现**进程级崩溃隔离**（任一模态 panic / abort / Metal 异常不拖垮 `9000` 控制面与其他 4 类模态）；同时在控制面实现**跨 Worker 统一内存峰值配额与运行期准入治理**（同类单实例互斥 + 跨模态预算之和不超过物理内存与 Metal Wired 上限）。
6. **内置 Web 控制台与极轻可视化**：端口 `9000` 提供统一管理面板、文本 Chat 界面、图像/TTS/ASR/视频上传与提示词推理工作台、吞吐速度监控，以及基于静态结构图的**每层激活次数与 MoE 专家分布**实时可视化（不测单层耗时，零层间同步开销）。
7. **五组实机基准模型全量验通**：在 `mac-host` 上以 `/Volumes/DFBBDISK/ai/local/models` 下的五组真实模型完成端到端编译、API 验通与性能基线测试。

### Non-Goals（首期不做）
1. 不支持 Linux/CUDA 或 Windows 后端（专注 macOS Apple Silicon 极致体验）。
2. 不做多机分布式集群推理或 RDMA 跨节点切分。
3. 不做模型训练、微调或离线权重格式转换工具链（仅支持运行期按需量化如 `mflux` `-q 4/-q 8` 以及加载已有量化权重）。
4. 不做重型张量探针（不回读中间隐状态分布、不绘制 Attention 矩阵热力图、不统计逐层 GPU 耗时）。
5. 不内置模型下载器/市场（扫描本地模型目录即可）。

### Anti-Goals（绝不允许发生的失败形态）
1. **伪“纯 Rust”**：不得在运行时拉起 Python 子进程、`ffmpeg` 子进程或依赖系统 Homebrew 动态环境。
2. **共享进程炸全家**：不得将多个模态引擎塞进同一进程多线程运行，导致一次 Metal abort 拉垮整个服务。
3. **监控拖慢推理**：可视化探针在任何情况下都不得在层间插入 `eval()` / Metal completion wait 同步屏障，也不得在无人查看监控页时产生可测吞吐损失。
4. **盲算磁盘体积或重复计页**：内存守卫绝不得拿目录 `.safetensors` 磁盘体积充当运行态内存，也不得把 XNU `free_count` 与 `speculative_count` 重复相加。

---

## 3. 硬件、环境与模型约束（Constraints）

### 运行与构建环境
- **开发/编译/测试宿主机**：Apple M5 Max（18 核 CPU / 40 核 GPU / Metal 4 NAX）、128 GB 统一内存、macOS 27.2.1、`rustc 1.100.1`、`Xcode 27.2`、`clang 21`、`cmake 4.5.1`。
- **远端执行约束**：工作区位于 VirtioFS 挂载路径 `/Volumes/DFBBDISK/ai/local/rumlx`；代码编辑在本地 Linux 侧直接操作文件系统，所有 Rust 编译、Metal 编译、单元/集成测试与实机模型基准均在 macOS 宿主机执行（首选 MCP `mac-host`，失败回退 `ssh dfbb@mac-host`）。
- **代码仓库**：GitHub 仓库 `https://github.com/dfbb/rumlx`（通过 `gh` 登录管理）；任何 `git push` 或远程操作前先本地展示命令/diff 并获确认。

### 端口、模态与五组实测基准模型契约
以下权重体积与张量结构均已对照 `/Volumes/DFBBDISK/ai/local/models` 一手 `config.json` 与 `.safetensors` 文件头核实：

| 端口 | 模态 (`kind`) | 测试模型目录 | 实测权重构成（GiB） | 架构参考 | 性能对齐 | 核心架构与实测约束 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `9000` | `control` | — | — | `inf/ctl.py` | — | 控制面 + 多模态工作台 + 速度监控 + 静态图/激活计数可视化 |
| `9001` | `llm` | `Qwen4-35B-A3B-Uncensored-oQ6e-mtp` | 总 **45.37 GiB**（骨干 27.17 + PLE 16.71 + MTP 0.66 + Vision 0.83） | `3rd/OminiX-MLX` | `3rd/omlx` | `qwen4_moe`：40层（30 GatedDeltaNet + 10 QSA FullAttn）、256 专家/top-8、4路 HC、PLE（Layer 1，`dilation=3` 卷积）、1层 hybrid MTP、逐模块 `oQ6e` 混合量化；标准/分组 `RmsNorm` 为未偏移零中心化 BF16（加载折叠 `+1`），30层 `linear_attn.norm` 为 1-centered `RmsNormGated`（**禁止 `+1`**，门控 `Sigmoid`） |
| `9002` | `image` | `Qwen-Image-2.1-Turbo` | 总 ~29 GiB（TextEnc 15.8 GiB BF16 + DiT ~13 GiB BF16 + VAE） | `3rd/OminiX-MLX` | `3rd/mflux` (`qwen21`) | `QwenImage21Pipeline`：Qwen3-VL-8B TextEnc（`skip_quantization=true`）+ 32层 `QwenImage21Transformer2DModel`（`causal_condition=true`、3轴 RoPE `[16,56,56]`、4步 Turbo FlowMatch）+ `AutoencoderKLQwenImage21` VAE |
| `9003` | `tts` | `fish-audio-drama-3-4bit` | 总 **22.13 GiB**（6 分片 + 1.5 GB codec；峰值 ~26 GiB） | `3rd/OminiX-MLX` | `3rd/mlx-audio` (`fish_drama3`) | `FishOmniModel`：Qwen3.5-MoE 混合骨干（4/8-bit 混合精度；Norm 权重已预 `+1` 偏移且须 F32 计算；DeltaNet 门控为 `SiLU`）+ 13层有状态跨帧 KV Codebook Tower（4共享+9残差）+ Fish S1 DAC；克隆强制配对 `(ref_audio, ref_text)` |
| `9004` | `asr` | `cohere-transcribe-2.0-8bit` | ~2.1 GiB（8-bit affine `group_size=64` + BF16 卷积） | `3rd/OminiX-MLX` | `3rd/mlx-audio` (`cohere_asr_v2`) | `CohereAsrV2ForConditionalGeneration`：128-bin Mel + 8× 下采样 + 48层 Conformer/RoPE 编码器（卷积权重为 BF16）+ 共享 `1280→1024` 投影 + 8层解码器（Self-Attn 为 **8Q/4KV GQA**，Cross-Attn 为 **8Q/8KV MHA**）+ 可选词对齐头 |
| `9005` | `video` | `FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree` | 磁盘 **129 GiB**（TextEnc 前50层 ~45.4–49.5 GiB BF16 + DiT 65.29 GiB 含 24.23 GiB 调制/41.05 GiB 核心 + VAE 9.8 GB + AudioVAE 578 MB） | `3rd/mmh3` | `3rd/h3metal` + `inf/h3-metal` | `MiniMaxH3Transformer3DModel`：本地权重**仅支持 `t2av`**（无 `transformer_ref`，Ref2VA 按能力门控）；50层 DiT + 2 Refiner + 4步 `[999,749,500,250]`；VSA 64-token 分块、动态 `K=ceil(0.1×视频块数)`、对 `Q/K/V` 同时池化计算块级粗注意力并广播叠加 `fine + gate * broadcast(coarse)` |

---

## 4. 架构方案对比与选型（Approaches）

评估三条可行工程路线（已排除无法容忍 Metal/OOM 崩溃的单进程多线程方案，以及违背纯 Rust 定位的 Python 胶水方案）：

### 方案 1（已选定）：单二进制自派生 + 干净模块化自研 Workspace
- **形态**：交付单个原生可执行文件 `rumlx`（内嵌 Web SPA 并内嵌 `mlx.metallib`，首次运行按 SHA-256 解压后通过自有 C++ FFI 注入 MLX 路径）。`rumlx serve` 运行 `9000` 控制面；启动任一模态时自派生子进程 `rumlx worker --kind <modality> --port 900x`。
- **代码组织**：`3rd/` 仅作算法、权重映射与 Metal kernel 蓝图；核心运行时、统一 trait、零开销激活/专家探针及 5 套模态引擎在自有 Cargo Workspace 下干净实现（MLX 底层基于 `mlx-c` + 极薄 C++ shim，视频基于自有原生 Metal 4 / MPS 运行时）。
- **权衡**：首期工程体量最大，需按垂直切片逐模态对齐精度与性能；但能从第一天原生落 `omlx` 完整状态前缀缓存、`h3metal` NAX 核与零开销探针，模块边界最干净、单程序分发最彻底。

### 方案 2（未选）：单二进制自派生 + 直接复用 `OminiX-MLX` 与 `mmh3` 现有 Crate
- **权衡**：最早跑通 Qwen4 与 FastH3；但 `OminiX-MLX` 偏单请求脚本设计且无完整多状态前缀缓存，`mmh3` 依赖 Swift 构建链且优化路线与 `h3metal` 分歧，后续叠优化和探针易演化为脆弱补丁层。

### 方案 3（未选）：微内核多二进制安装包（`rumlx-ctl` + 5 个独立 Worker 二进制）
- **权衡**：单模态编译与热替换最解耦；但崩溃隔离收益与方案 1 相同，却增加 macOS 多 Mach-O 签名公证与 `@rpath` 动态库分发复杂度。

### 选型结论
选定**方案 1** + 计算后端**方案 A**（LLM/Image/TTS/ASR 走 MLX + 自定义 Metal 核；Video 走同二进制内置原生 Metal 4 NAX / M1–M4 MPS 流式回退通道）。

---

## 5. 系统总体架构（System Architecture）

### 5.1 进程崩溃隔离 vs 统一内存配额治理

**明确区分两个正交边界**：
1. **故障/崩溃隔离（OS 进程级）**：5 个模态 Worker 各自为独立子进程（`std::env::current_exe()` 自派生），拥有独立地址空间、独立 Metal 上下文、独立环形日志文件与独立端口（`9001`–`9005`）。任一 Worker 发生 panic、C++/MLX abort、Metal 命令超时或被系统 jetsam 强杀，控制面通过 `waitpid` 捕获退出码与日志尾部并仅将该模态标为 `crashed`，`9000` 与其余 4 个模态不受进程级连带崩溃影响。
2. **统一内存资源治理（跨 Worker 全局预算 + 运行期硬上限）**：所有 Worker 共享同一块 Apple Silicon 物理统一内存与 GPU Wired 配额；仅靠进程隔离无法阻止一个运行中 Worker 的 KV Cache / 激活工作集无限膨胀挤占其他已运行 Worker。因此建立两层硬治理：
   - **启动准入（Admission Control）**：由各模态的 `ModelFactory::estimate_budget(entry, effective_params, hw_profile)` 基于**实际生效运行参数**计算精确运行态预算：
     ```rust
     pub struct MemoryBudget {
         pub resident_weights_bytes: u64,   // 实际常驻权重（非目录磁盘总大小）
         pub runtime_workspace_bytes: u64,  // KV 上限 / 激活 / VAE / DAC 分块工作集峰值
         pub metal_wired_bytes: u64,        // 预计占用的 Metal GPU wired working set
         pub hard_ram_cap_bytes: u64,       // 下发给 Worker 的运行期硬上限
     }
     ```
   - **正确 Mach 物理内存读取与双门槛校验（`rumlx-core/memory.rs`）**：
     - 严格禁止 `free_count + inactive_count + speculative_count`（XNU `vm_statistics64_data_t` 中 `free_count` **已包含** `speculative_count`，直接相加必然重复计数），也禁止忽略大文件 mmap 读入后停留在 `active_count` 中的干净可回收文件页。
     - 统一内存可用容量按 XNU 语义计算：
       `reclaimable_bytes = ((free_count.saturating_sub(speculative_count)) + speculative_count + inactive_count + purgeable_count) * page_size`（即 `free_count + inactive_count + purgeable_count`，不重复加 `speculative_count`），并叠加可回收外部干净文件缓存估算（`external_page_count` 中未计入 `inactive` 的部分受 `total_ram - wired - compressor - internal_active` 上界约束，避免读取 138 GB 模型文件后因页面仍在 file cache 而误拒热切模型）；同时通过 `sysctl hw.memsize` 与 Metal `MTLDevice.recommendedMaxWorkingSetSize`（`metal_wired_limit`）获取硬件硬上限。
     - 启动准入必须**同时**满足三条约束（读取每个 `Running` Worker 实时 RSS `proc_pid_rusage`，计入其尚未兑现的峰值承诺 `unspent_running = sum(running.hard_ram_cap_bytes.saturating_sub(running.current_rss_bytes))` 以及全部 `Starting` Worker 的完整承诺 `starting_committed = sum(starting.hard_ram_cap_bytes)`）：
       1. `sum(all_active.hard_ram_cap_bytes) + candidate.hard_ram_cap_bytes + safety_margin <= total_ram`（防总承诺超物理内存）。
       2. `candidate.hard_ram_cap_bytes + starting_committed + unspent_running + safety_margin <= effective_available_ram`（扣除系统其他进程与已运行 Worker 尚未兑现的峰值增长，防并发达到峰值时超额；64 GB+ 默认 `safety_margin = 8 GiB`，16–32 GB 动态为 `min(4 GiB, 15% total_ram)`）。
       3. `sum(all_active.metal_wired_bytes) + candidate.metal_wired_bytes <= 0.90 * metal_wired_limit`（防止突破 64 GB Mac 约 48 GiB / 32 GB Mac 约 24 GiB 的 Metal Wired 上限触发 GPU OOM）。
   - **运行期硬边界执行（应用层显式硬限 + MLX 软回收协同）**：启动 Worker 时由控制面传入 `--memory-cap-bytes` 与 `--metal-wired-cap-bytes`：
     - **不把 MLX API 当硬墙**：`mlx_set_memory_limit` 仅是触发缓存回收的指导阈值，`mlx_set_cache_limit` 仅约束空闲复用池，活跃张量仍可突破二者。因此必须在**应用层数据结构上执行硬配额**：LLM 固定 Paged KV 物理块池上限、前缀缓存字节上限、单次分块 prefill token 上限与最大并发槽数；Image/TTS/ASR/Video 固定最大分辨/帧数/分块工作集并按单请求串行或有界队列准入；超配额时按 LRU 淘汰前缀缓存或排队等待，同时将 `mlx_set_memory_limit` / `mlx_set_cache_limit` 作为辅助回收信号。
     - Metal 原生 Worker（`rumlx-video`）严格按配额锁定缓冲池与驻留块数。
     - 若某模型在当前 Mac 硬件上即使启用最低内存运行模式，其单实例最小 `metal_wired_bytes` 仍超过 `0.90 * metal_wired_limit`，控制面在列表页直接标注“本机内存不足（需 ≥XX GB）”并拒绝启动，不虚标运行能力。

```text
                       ┌───────────────────────────────────────────────┐
  Browser / Client ──▶ │  rumlx serve  (PID 1000, :9000)               │
                       │  • Embedded Web UI (Control / Studio / Trace) │
                       │  • Auto-Scanner + Capability & Min-RAM Check  │
                       │  • Per-Kind Mutex + Global Unified/Wired Guard│
                       │  • Child Process Supervisor + kqueue Watchdog │
                       └────┬────────┬────────┬────────┬────────┬──────┘
                            │ self-exec (--memory-cap-bytes / --metal-wired-cap-bytes)
              ┌─────────────┘        │        │        │        └─────────────┐
              ▼                      ▼        ▼        ▼                      ▼
   ┌──────────────────┐   ┌────────────────┐ ┌───────────┐ ┌───────────┐ ┌──────────────────┐
   │ worker --kind llm│   │ worker image   │ │ worker tts│ │ worker asr│ │ worker video     │
   │ :9001 (MLX)      │   │ :9002 (MLX)    │ │ :9003(MLX)│ │ :9004(MLX)│ │ :9005 (Metal4/   │
   │ PID 1001         │   │ PID 1002       │ │ PID 1003  │ │ PID 1004  │ │ MPS) PID 1005    │
   └──────────────────┘   └────────────────┘ └───────────┘ └───────────┘ └──────────────────┘
```

**父死子灭与优雅关停**：控制面为每个子进程继承一条匿名管道，子进程监听管道 EOF 配合 macOS `kqueue` `EVFILT_PROC`（`NOTE_EXIT`），父进程异常退出时 Worker 在 100 ms 内自动退出释放显存；正常停机发送 `SIGTERM`（等 5 秒），超时 `SIGKILL`。

### 5.2 单二进制内嵌 `mlx.metallib` 路径注入机制（核心硬约定）

上游 `mlx-c`（`metal.h`）未导出 C++ 的 `mlx::core::metal::set_metallib_path`，且静态链接 `libmlx.a` 时不支持环境变量覆盖路径（默认只找 `<exe_dir>/mlx.metallib` 或编译期写死的 `METAL_PATH`）。为兑现真正单文件 `rumlx` 脱离编译机任意路径运行：
1. 在 `rumlx-mlx/mlx-sys` 内新增极薄 C++ FFI 桥接文件 `shim/metallib_shim.cpp`，导出：
   ```c
   int rumlx_mlx_set_metallib_path(const char* path); // 调用 mlx::core::metal::set_metallib_path(path)
   ```
2. 编译期将 `mlx.metallib`（及自有 `.metallib`）嵌入二进制；**每个 MLX Worker 进程启动后，在调用任何 MLX API（包括 `mlx_metal_device_info`）之前**，必须先按 SHA-256 原子解压 `mlx.metallib` 到 `~/Library/Caches/rumlx/metallib/<sha256>/mlx.metallib`，并第一时间调用 `rumlx_mlx_set_metallib_path(...)` 完成路径注入。

### 5.3 Cargo Workspace 模块划分

```text
rumlx/
├── Cargo.toml                  # Workspace root (edition 2024, release LTO)
├── crates/
│   ├── rumlx-core/             # 零 MLX/Metal 依赖的纯 Rust 核心契约层
│   │   ├── model_kind.rs       # ModelKind, Port 映射, CapabilityFlags, 统一错误类型
│   │   ├── discovery.rs        # 自动扫描模型目录 -> ModelEntry / ArchitectureId / Capabilities
│   │   ├── memory.rs           # Mach HOST_VM_INFO64（无重复计页）+ Metal Wired 限额 + 全局预算表
│   │   ├── trace.rs            # ModelGraphSpec (静态DAG) + AtomicU64 激活/专家计数探针
│   │   ├── config.rs           # 参数 schema、硬件自适应默认值、state.json 持久化
│   │   └── engine.rs           # WorkerEngine / ModelFactory / MemoryBudget / EngineStats trait
│   ├── rumlx-mlx/              # MLX 底层绑定与参数化共享高效算子层
│   │   ├── mlx-sys/            # 精简 mlx-c FFI + shim/metallib_shim.cpp（路径注入与内存上限）
│   │   ├── runtime.rs          # 单线程专用 Metal GPU 执行器 + MLX memory/cache limit 绑定
│   │   ├── quant.rs            # 通用 affine 4/6/8-bit、逐模块混合精度与真实张量 dtype 识别加载器
│   │   ├── kernels/            # 自定义 MLX Metal kernel（Fused GatedDeltaNet、MoE gather_qmm、RoPE）
│   │   └── nn/                 # 显式参数化共享块：RmsNorm(zero_centered_unshifted, group_size, compute_f32)、
│   │                           # 独立 1-centered RmsNormGated(gate_act: Silu|Sigmoid)、GatedDeltaNet、GQA/MHA、MoE、KVCache/ArraysCache
│   ├── rumlx-metal/            # 原生 Metal 运行时（极薄 Objective-C/Metal 4 静态桥接，零 Swift 依赖）
│   │   ├── device.rs           # GPU 能力探测（Metal 4 NAX、recommendedMaxWorkingSetSize）
│   │   ├── kernels/            # .metal 着色器：W8A8/W4A8 NAX GEMM、Hadamard 旋转、VSA 池化粗+细+门控核、BF16 VAE
│   │   ├── streaming.rs        # 通用 SSD 逐层/双块异步预取流式器（同时覆盖 TextEnc 与 FastH3 DiT 含 to_gate_compress）
│   │   └── media.rs            # 原生 AVFoundation (AVAssetWriter) + VideoToolbox H.264 / AudioToolbox AAC MP4 封装（零 ffmpeg）
│   ├── rumlx-audio-io/         # 纯 Rust 音频编解码与重采样（symphonia + rubato + WAV/PCM + 128-bin Mel FFT）
│   ├── rumlx-server/           # 5 个 Worker 共用的 axum HTTP 底座
│   ├── rumlx-llm/              # 文本引擎（Qwen4-MoE + 完整状态前缀缓存 + MTP）
│   ├── rumlx-image/            # 图像引擎（Qwen-Image-2.1-Turbo + 惰性分片量化 + 低内存流式 TextEnc）
│   ├── rumlx-tts/              # TTS 引擎（Fish-Audio-Drama-3 + Backbone/Tower 联合快照 + 64帧流式 DAC）
│   ├── rumlx-asr/              # ASR 引擎（Cohere-Transcribe-2.0-8bit + 8Q/8KV Cross-Attn MHA）
│   ├── rumlx-video/            # 视频引擎（FastVideo-FastH3 + 完整 VSA + NAX/流式双路径）
│   ├── rumlx-ctl/              # 9000 控制面：Supervisor、内存预算账本、同源反代、rust-embed Web 前端
│   └── rumlx-cli/              # 单一二进制入口 `rumlx`（serve / worker / models / doctor）
├── web/                        # 轻量单页前端构建产物，编译期嵌入 rumlx-ctl
└── docs/
    └── superpowers/specs/
```

---

## 6. 五大模态引擎与速度优化对齐设计

### 6.1 文本引擎 `rumlx-llm`（端口 `9001`）
- **测试模型**：`Qwen4-35B-A3B-Uncensored-oQ6e-mtp`（总权重 45.37 GiB：骨干 27.17 + PLE 16.71 + MTP 0.66 + Vision 0.83；`--language-only` 44.54 GiB；`PleMode::Ssd` 常驻 ~27.83 GiB）。
- **共享算子参数化（严格区分两类 Norm，防冲突硬约定）**：
  - 标准与分组 `RmsNorm`（含 4 路 `hc_norm` 与 PLE 层的分组 F32 RMSNorm）：`RmsNormConfig { zero_centered_unshifted: true, group_size, compute_f32 }`（加载阶段将零中心化原始权重折叠为 `1.0 + weight`）。
  - 30 层 Gated DeltaNet 输出门控规范化（`linear_attn.norm.weight`，实测中位数 `0.961–1.672`）：使用独立的 **`RmsNormGated`**，权重恒为 **1-centered（绝不再 `+1`）**，并配置 `gate_act: OutputGateAct::Sigmoid`（对应 `config.json` `output_gate_type: "sigmoid"`）。
- **硬件自适应 `PleMode` 与内存门禁**：
  - `PleMode` 不按简单“64 GB+ 全开 `InRam`”，而是严格按 `non_ple_bytes + ple_bytes + kv_reserve <= 0.85 * metal_wired_limit` 判定：
    - **96 GB+ Mac**（如 128 GB M5 Max，Wired 上限 ~96–108 GiB）：默认 `PleMode::InRam`（全量常驻极致速度）。
    - **48–64 GB Mac**（64 GB Wired 上限 ~48 GiB）：对 45.37 GiB `oQ6e` 自动选 `PleMode::Ssd`（常驻压至 ~27.83 GiB + KV，安全落于 48 GiB 内）。
    - **≤32 GB Mac**（32 GB Wired 上限 ~24 GiB）：`oQ6e` 常驻骨干已达 27.17 GiB 超出 24 GiB Wired 上限，模型发现与启动守卫诚实提示该 6-bit 权重需要 ≥48 GB（或由用户换用 4-bit/更小参数量模型；不在首期虚标无损塞入 16–32 GB）。
- **性能优化对齐（`3rd/omlx`）与完整逻辑边界快照**：
  1. **专用单线程 GPU 调度 + `async_eval` 流水线**：独立 MLX 推理线程将当前 token 采样/SSE 推送与下一 token 计算重叠。
  2. **双形态状态快照：前缀边界快照 vs MTP 推测验证窗口快照（严格解耦）**：
     - **前缀边界快照（`Qwen4BoundarySnapshot`，仅用于固定边界 `T` 存档与多轮恢复）**：Paged 前缀块大小固定为 `indexer_compress_ratio = 4` 的整数倍（默认 `block_size = 16` token），保证 10 层 Full-Attention KV 与 10 层 `QsaIndexerCache` 严格按块对齐切片；边界 `T` 一次性保存并恢复全部 5 类单点状态：
       ```rust
       pub struct Qwen4BoundarySnapshot {
           pub token_pos: usize,
           pub full_attn_kv_len: usize,         // 10 层 Full-Attn KV 逻辑截断点
           pub qsa_indexer: Vec<QsaIndexerSnap>,// 10 层 block_keys_buf + tail(<4) + total_len
           pub deltanet: Vec<DeltaNetSnap>,     // 30 层 (recurrent_state, conv_state, step)
           pub ple_cache: PleLayerSnap,         // Layer 1: 末尾 2 token_history + dilation=3 conv_state [B, 9, 2048]
           pub mtp_state: Option<MtpSnap>,      // 1 层 hybrid MTP 的 Full-Attn KV/QSA Indexer + 末尾 hc_hidden [B, 1, 8192]
       }
       ```
     - **MTP 推测验证窗口快照（`Qwen4SpeculativeWindow`，支持 `0..=num_drafts` 任意部分接受精准回滚）**：验证长度为 `W = num_drafts + 1` 的草稿窗口后，设接受 `accepted ∈ 0..=num_drafts`、拒绝 `rejected = num_drafts - accepted`、保留 `retained = accepted + 1`（对齐 `qwen4-mlx/src/model.rs:548-593` 与 `qwen4-ple-mtp/src/mtp.rs:1642-1665`）：
       - **主干 10 层 Full-Attn KV**：同步执行 `qsa_cache.kv.trim(rejected)` 截断被拒草稿的 KV 槽位。
       - **`QsaIndexerSpeculativeSnapshot`（主干 10 层）**：保存 `prev_block_count`、`prev_tail`、`prev_total_len` 与验证窗口原始未压缩索引键 `raw_k_window [B, W, indexer_head_dim]`，按 `accepted` 与 `mrope_position_delta` 精确重放跨 `compress_ratio = 4` 块的压缩状态。
       - **`DeltaNetSpeculativeSnapshot`（主干 30 层）**：保存验证窗口内每一步后的递归状态 `step_states: Vec<Array>`（长度 `W`）、拼接卷积窗口 `conv_combined: [prev_conv_state, new_qkv_cf]` 及 `prev_step`；取 `step_states[accepted]` 并按 `retained` 切片 `conv_combined` 恢复精确状态。
       - **`PleSpeculativeSnapshot`（Layer 1）**：保存验证前 `token_history`、卷积输入窗口及窗口 token IDs，按 `accepted` 精准切片恢复 `PleCache`。
       - **MTP 缓存零漂移同步（绝不残留草稿态）**：先将 MTP 缓存回退至 `mtp_offset_before + 1`（槽位 `mtp_offset_before` 为草稿步 0 的精确 `(last_h, last_tok)`）；若 `accepted > 0`，立即用**目标模型真实隐藏状态** `verify_out.hc_hidden[:, 0..accepted]` 与 `embed(draft_tokens[0..accepted])` 执行一次单批 MTP 前向重放写入 MTP KV，再置下一轮状态 `last_token = final_tok`、`last_hc_hidden = verify_out.hc_hidden[:, accepted..accepted+1]`。
  3. **长上下文 KV 量化（TurboQuant 4/8-bit KV）+ 可选 SSD 前缀溢写 + 分块 Prefill + 连续批调度 + 可选 DFlash2 草稿模型**，所有缓存与批槽严格受 `--memory-cap-bytes` 硬限约束。
  4. **自定义 Metal 核**：`rumlx-mlx/kernels` 落 GatedDeltaNet 融合递推核与低比特 MoE `gather_qmm` 优化。

### 6.2 图像引擎 `rumlx-image`（端口 `9002`）
- **测试模型**：`Qwen-Image-2.1-Turbo`（Qwen3-VL-8B TextEnc **15.8 GiB BF16** + 32 层 `QwenImage21Transformer2DModel` + `AutoencoderKLQwenImage21` VAE + 4 步 FlowMatchEulerDiscreteScheduler）。
- **核心架构与性能优化对齐（`3rd/mflux` `qwen21`）**：
  1. **原生 `qwen21` 管线**：对齐 `causal_condition: true`、3 轴 RoPE `[16, 56, 56]`、Turbo `sample_sigmas`、文生图与图生图（`image_b64` + `image_strength`）。
  2. **逐组件分片惰性加载与量化（防峰值爆内存）**：
     - 严禁先将 31 GB BF16 全量加载入内存再量化。加载 `transformer/` 时按 safetensors 分片逐层读取并立即就地 MLX affine 量化（`quantize: 4 | 8 | none`，默认 `4`），完成后释放原始 BF16 临时缓冲，DiT 量化后常驻仅 ~4–7 GiB。
     - 对齐 `mflux` `qwen21_weight_definition.py`（`skip_quantization=true`），不量化 Qwen3-VL-8B 文本编码器以保语义质量；在 **≥48 GB Mac** 上默认常驻 TextEnc 追求极速，在 **32–36 GB Mac** 上编码后释放，在 **≤24 GB Mac** 上对 `15.8 GiB` BF16 TextEnc 启用**按层 SSD 流式前向**（对齐 `mflux` `Streamer(cycle=False)`，逐层读盘即算即放，避免击穿 16 GB Mac 的 ~11–12 GiB Metal Wired 上限）。
  3. **Prompt 嵌入 LRU 缓存 + Tiled VAE + 步间取消**：重复 Prompt 迭代直接跳过文本编码；低内存大图自动切瓦片 VAE 解码。

### 6.3 TTS 引擎 `rumlx-tts`（端口 `9003`）
- **测试模型**：`fish-audio-drama-3-4bit`（总权重 **22.13 GiB**，生成峰值 **~26 GiB**；最小推荐内存 **≥36 GB**，≤24 GB Mac 由守卫明确提示内存不足）。
- **共享算子参数化（防冲突硬约定）**：
  - 实测权重中 Norm gamma 已被 `convert.py` **预先 `+1` 偏移**且须 F32 计算，同时 `GatedDeltaNet` 输出门控为 **SiLU**。
  - 实例化共享块时显式传入 `RmsNormConfig { zero_centered_unshifted: false, group_size: None, compute_f32: true }` 与 1-centered `RmsNormGated { gate_act: OutputGateAct::Silu }`，彻底杜绝重复 `+1` 导致的全网输出乱码。
- **核心架构与性能优化对齐（`3rd/mlx-audio` `fish_drama3`）**：
  1. **双阶段帧级自回归 + RAS 采样**：Backbone 采样语义主 token（RAS 窗口 16），13 层有状态 Codebook Tower（4 层 `shared_enrichment` + 9 层 `residual`）按帧推进采样码本 1..9。
  2. **强制配对 `(ref_audio, ref_text)` 克隆契约**：
     - `POST /v1/audio/speech`（multipart 或 JSON base64）与 Web UI TTS 工作台显式定义配对的 `ref_audio` 与 `ref_text` 字段（支持多段参考）；模型标记 `requires_ref_text = true`。
     - 若请求传了 `ref_audio` 但未传 `ref_text`：直连 `:9003` 返回明确 `400 Bad Request` 校验错误；经由 `:9000` 控制面/Web UI 提交时，若 `:9004` ASR 正在运行，控制面可自动先调 `:9004` 转写补齐 `ref_text` 再转发 `:9003`，若 `:9004` 未运行则提示用户填写参考文本或先启动 ASR。
  3. **Backbone + 13 层 Tower 联合深拷贝音色快照缓存（LRU=4）**：
     - 缓存键为 `sha256(ref_audio_bytes || ref_text || speaker_tag)`。
     - 快照内容必须同时深拷贝 **Backbone 全部层（KV + DeltaNet 状态）** 与 **Tower 全部 13 层跨帧 `KVCache` 及对应时序 RoPE `offset`**；命中缓存时同步恢复两者，保证时间步对齐、零破音。
  4. **分块因果 DAC 流式解码（`DECODE_FRAMES = 64`）**：每 64 帧送入 Fish S1 DAC 解码一次，将声码器峰值工作集从 ~20 GiB 压至 ~4 GiB 且支持 HTTP 流式音频输出；纯 Rust `rumlx-audio-io` 处理全部音频 I/O。

### 6.4 ASR 引擎 `rumlx-asr`（端口 `9004`）
- **测试模型**：`cohere-transcribe-2.0-8bit`（~2.1 GiB，可在全部 16 GB+ Apple Silicon Mac 流畅运行）。
- **核心架构与真实张量结构对齐（`3rd/mlx-audio` `cohere_asr_v2`）**：
  1. **纯 Rust 音频前端**：`rumlx-audio-io` 解码 WAV/MP3/FLAC/M4A/OGG → 16 kHz 重采样 → 128-bin log-Mel 频谱图，零 `ffmpeg`。
  2. **按真实张量类型加载**：加载器按 safetensors key 是否伴随 `.scales`/`.biases` 决定构建 `QuantizedLinear`（8-bit affine `group_size=64`）还是全精度/BF16 层（**编码器深度可分离卷积与下采样卷积权重实际为 BF16**）。
  3. **精确编解码注意力维度**：
     - 48 层 Conformer/RoPE 编码器（`hidden=1280`、`qk_norm=true`、`ff_residual_scale=0.5`、`conv_kernel=9`）。
     - 编码器输出先经过**共享 `1280 → 1024` 投影层**，再送入 8 层解码器一次性预计算并缓存各层 Cross-Attention K/V。
     - 8 层解码器（`hidden=1024`、`head_dim=128`）严格区分：**Self-Attention 为 8Q / 4KV GQA**（权重投影输出 512 维），**Cross-Attention 为 8Q / 8KV MHA**（权重投影输出 1024 维）。
  4. **长音频滑窗分段 + 可选词级对齐头**：支持第 8 层词时间戳与第 24 层膨胀卷积词边界头，`verbatim` / `clean` 模式可选。

### 6.5 视频引擎 `rumlx-video`（端口 `9005`）
- **测试模型**：`FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree`（磁盘 129 GiB：`text_encoder` 前 50 层 ~45.4–49.5 GiB BF16、`transformer` 65.29 GiB 含 24.23 GiB 调制表与 41.05 GiB 核心权重、`vae` 9.8 GB、`audio_vae` 578 MB）。
- **能力门控（Capability Gating，严禁虚标）**：
  - 本地 `FastVideo-FastH3` 仅包含 `t2av` 权重，**不包含** `transformer_ref`（`modular_model_index.json` 中指向外部 `MiniMaxAI/MiniMax-H3`）。
  - `discovery.rs` 在扫描视频模型时检测 `transformer_ref/` 是否本地存在，输出 `VideoCapabilities { t2av: true, fl2va: bool, ref2va: bool }`。未检测到 `transformer_ref` 时，`ref2va` 明确关闭（`/v1/videos/generations` 收到参考图/音视频字段返回 `400 Unsupported for current checkpoint`，Web UI 同步隐藏或置灰参考图上传区）；当用户加载完整含 `transformer_ref` 的 MiniMax-H3 权重时自动解锁。
- **VSA 块稀疏注意力完整数学定义（`3rd/mmh3/crates/mmh3-core/src/dit/vsa.rs:204-225, 257-259`）**：
  - 采用 **64-token** 视频时空分块（`vsa_tile_size = 64`）与可配置稀疏度（默认 `vsa_sparsity = 0.9`）。
  - 对每个分块按块内均值**同时池化 $Q, K, V$** 得到块级张量 $Q_{\text{pool}}, K_{\text{pool}}, V_{\text{pool}}$，计算块级相似度矩阵 $S_{\text{coarse}} = (Q_{\text{pool}} K_{\text{pool}}^T) / \sqrt{d}$。
  - 动态选取每查询视频块保留的键值视频块数：**`K = ceil((1.0 - vsa_sparsity) * num_video_tiles)`**（绝不写死 `Top-12/120`，适配任意分辨率与帧数网格）；非视频前缀 token（文本、音频条件）保留完整注意力掩码规则，不参与稀疏丢弃。
  - 全部 50 层 DiT 均加载 `attn.to_gate_compress.weight`（`[7168, 5376]`），先计算块级粗注意力输出 $\text{Coarse}_{\text{tile}} = \text{softmax}(S_{\text{coarse}}) V_{\text{pool}}$ 并将其**广播到该查询块内的每个 token $t$**，再与细粒度稀疏注意力加权求和：
    $$\text{out}[t] = \text{Attn}_{\text{fine}}(Q[t], K_{\text{top-}K}, V_{\text{top-}K}) + \text{gate}[t] \odot \text{Coarse}_{\text{tile}(t)}$$
- **计算精度与显存驻留解耦（全系 Apple Silicon 真实可落地档位）**：
  1. **TextEncoder 策略**：**<96 GB 机型一律对 `text_encoder`（Qwen3-VL-32B 前 50 层，45.4–49.5 GiB BF16）走单层双缓冲 SSD 流式加载**（每层从磁盘读入计算后立刻释放，仅常驻几 MB 的文本条件嵌入张量，并按 Prompt 哈希 LRU 缓存条件嵌入）；仅 96 GB+ 机型在内存余量充裕时允许选择常驻或同样走流式以省出内存给其他模态（128 GB M5 Max 默认流式 TextEnc + 缓存条件嵌入，整机视频峰值稳控在 **~35–40 GiB**，且与 LLM 等其他模态共存余量充裕）。
  2. **DiT 计算精度与驻留策略彻底解耦**：
     - **M5/M6 Metal 4 NAX 路径（W8A8 动态按行 INT8 + Hadamard 256 旋转 + 预计算 4 步调制表，DiT 核心降至 ~20.5 GiB）**：
       - `48 GB+`：TextEnc 流式（仅留条件嵌入）+ INT8 DiT 热驻留（~20.5 GiB）+ BF16 Video VAE 热驻留 → 峰值 **~35–40 GiB**，目标 ~18s 热机出片。
       - `32–36 GB`：TextEnc 流式 → 释放 → INT8 DiT 加载去噪（~20.5 GiB）→ 释放 → VAE 解码 → 峰值 **~23–25 GiB**。
       - `16–24 GB`：TextEnc 流式 + DiT 双块 SSD 异步流式 + FP16 非驻留 VAE（关闭 BF16 VAE 省 ~3 GiB）→ 峰值 **~11–18 GiB**。
     - **M1–M4 无 NAX 路径（FP16/MPS 核，DiT 核心 41.05 GiB）**：
       - `64 GB+`：TextEnc 流式 + FP16 DiT 驻留（或按可用 Wired 上限自适应留 N 块 + 其余流式）+ VAE。
       - `≤48 GB`（含 32–36 GB 与 16–24 GB）：TextEnc 流式 + **DiT 自适应 N 块 / 双块 SSD 异步流式**（`streaming.rs` 原生支持 FastH3 diffusers 拆分权重、`attn.to_gate_compress` 与动态 LoRA 注入，彻底突破 `inf/h3-metal` 下 FastH3 禁用流式的限制）+ 低内存 VAE。
  3. **原生 AVFoundation / VideoToolbox / AudioToolbox MP4 输出**：VideoToolbox 仅负责硬件视频编码，音频编码与 MP4 容器复用由 `rumlx-metal/media.rs` 桥接 macOS 系统内置的 **`AVFoundation`（`AVAssetWriter` + `AVAssetWriterInput`）** 联合调用 VideoToolbox H.264 硬件编码与 AudioToolbox AAC 音频编码并直接写出音视频同步 MP4，零 `ffmpeg` 依赖。

---

## 7. API 契约与模型自动发现

### 7.1 自动模型发现与配置覆写
- 启动参数 `rumlx serve --models-dir /Volumes/DFBBDISK/ai/local/models`（支持多目录）扫描一级子目录，解析 `config.json` / `model_index.json` / `modular_model_index.json` 及关键子目录（如 `transformer_ref`）自动识别 `ModelKind`、`ArchitectureId`、`Capabilities`、`MemoryBudget` 与结合当前 Mac 芯片/内存推导的默认参数。
- 用户参数覆写保存在 `~/.config/rumlx/state.json`（或 `--data-dir`），支持可选 `models.toml` 补充别名或默认 LoRA。

### 7.2 统一 Worker HTTP 契约（`9001`–`9005`）

| 端口 | 推理端点（OpenAI 兼容） | 共享观测与控制端点 |
| :--- | :--- | :--- |
| `9001` (`llm`) | `POST /v1/chat/completions`（SSE 流式 + 可选图像输入） | `GET /health`、`GET /v1/models`（含 `capabilities`）、`GET /api/stats`、`GET /api/graph`、`GET /api/trace`、`GET /api/trace/stream`、`POST /api/trace/reset` |
| `9002` (`image`) | `POST /v1/images/generations`（文生图 + `image_b64` 图生图） | 同上 + `GET /api/progress`、`POST /api/cancel` |
| `9003` (`tts`) | `POST /v1/audio/speech`（纯文本合成；语音克隆需配对 `ref_audio` + `ref_text`，支持流式 WAV/PCM） | 同上 + `GET /api/progress`、`POST /api/cancel` |
| `9004` (`asr`) | `POST /v1/audio/transcriptions`（multipart 音频上传 + 语言/`verbatim|clean`/词时间戳） | 同上 |
| `9005` (`video`) | `POST /v1/videos/generations`（`t2av` 音视频生成 + LoRA；`ref2va`/`fl2va` 随 `capabilities` 门控开放） | 同上 + `GET /api/progress`、`POST /api/cancel` |

### 7.3 控制面 `9000` API（`rumlx-ctl`）
- `GET /`：内嵌 Web 控制与工作台单页应用。
- `GET /api/system`：芯片型号、Metal 4 NAX 能力、统一内存总量/实时可用量、`metal_wired_limit`、已承诺预算汇总与本机局域网 IP 列表。
- `GET /api/models`：所有已发现模型、`capabilities`、当前硬件下的 `MemoryBudget`、最低内存兼容性状态、运行状态（`stopped | starting | running | crashed`）、最近崩溃摘要与 OpenAI 调用示例。
- `POST /api/models/{id}/start` / `POST /api/models/{id}/stop` / `PUT /api/models/{id}/params`：启动（同类互斥 + 双门槛内存预算守卫）、停止、保存参数。
- `GET /api/models/{id}/logs`：Worker 环形日志尾部。
- `/proxy/{kind}/*`：同源反代到 `9001`–`9005`；对 TTS 克隆请求缺少 `ref_text` 且 `:9004` 在线时支持自动代调转写补齐。

---

## 8. 零开销架构可视化与内置 Web UI 设计

### 8.1 零开销探针机制（`rumlx-core/trace.rs`）
严格遵循用户要求：**展示静态结构图，实时统计每层激活次数与 MoE 专家调用分布，不统计单层耗时**。

1. **静态结构图（`GET /api/graph`）**：模型加载完成时一次性生成不可变 JSON DAG，包含节点（`id`、`label`、`stage`、`layer_idx`、`layer_type`、可选 `num_experts` / `top_k`）与数据流边。
2. **原子级计数采集（热路径零 GPU 同步屏障）**：
   - 每个节点对应 `TraceRegistry` 连续切片 `Box<[AtomicU64]>` 中的固定下标；调度到该层时仅做一次 CPU 侧 `fetch_add(1, Ordering::Relaxed)`（~1 ns，不插入任何 GPU `eval()`）。
   - **MoE 专家分布统计**：为每个 MoE 层维护 `[AtomicU64; num_experts]` 计数器；借助全局 `AtomicBool` 开关，仅跟随既有解码步结束或分块 prefill 边界的自然 `eval()` 顺路读取极小 `uint32` top-k 专家索引数组累加直方图，绝不在层间强制同步 GPU。
   - **速度指标（`/api/stats`）**：
     - LLM：`decode_tok_s`、`prefill_tok_s`、`ttft_ms`、累计 `prompt_tokens` / `completion_tokens` / `total_tokens`、MTP 接受率、前缀缓存命中率。
     - Image：`steps_per_sec`、最近生成耗时（秒/图）、累计张数。
     - TTS / ASR：`rtf`、音频倍速、累计时长。
     - Video：`sec_per_clip`、`sec_per_dit_step`、有效 `fps`、累计出片数。
3. **推送机制**：监控页打开时订阅 `GET /api/trace/stream`（4 Hz SSE 增量推送，无人打开零序列化）；支持 `POST /api/trace/reset` 一键清零。

### 8.2 内置 Web UI 布局草图（`9000` 端口）

```text
┌──────────────────────────────────────────────────────────────────────────────┐
│  rumlx  │ [控制台] [Chat·9001] [图像·9002] [TTS·9003] [ASR·9004] [视频·9005] │
│         │  M5 Max · Metal 4 NAX ✓ · Wired 46/108 GB · 可用 82 / 128 GB      │
├──────────────────────────────┬───────────────────────────────────────────────┤
│ 左侧：推理交互工作台         │ 右侧：实时监控 & 内部架构可视化 [重置计数]   │
│                              │ ┌───────────────────────────────────────────┐ │
│ (按当前模态与能力动态渲染)   │ │ 速度指标：78.4 tok/s | 总 Token: 14,280   │ │
│ • LLM: 多轮 Chat + 图片附件  │ │ Prefill: 1,420 tok/s | Prefix 命中: 86%   │ │
│ • Image: Prompt + 参考图上传 │ └───────────────────────────────────────────┘ │
│ • TTS: 文本 + 参考音频 +     │ ┌───────────────────────────────────────────┐ │
│        参考文本(可自动ASR填) │ │ 静态结构图 + 实时激活计数（无层耗时）     │ │
│ • ASR: 音频拖拽上传/录音     │ │  [Embed ·128] ─▶ [PLE ·128]               │ │
│ • Video: Prompt (+能力支持时 │ │  ┌─ Layer 00 DeltaNet [● 412] MoE 256 ──┐ │ │
│          开放首尾帧/参考上传)│ │  ├─ Layer 01 DeltaNet [● 412] MoE 256 ──┤ │ │
│                              │ │  ├─ Layer 03 FullAttn [● 412] MoE 256 ──┤ │ │
│ [生成 / 取消]  [参数折叠面板] │ │  └─ ... 40 Layers ──▶ [MTP ·128]        │ │ │
│                              │ │  点击任意 MoE 层展开 256 专家调用热图     │ │ │
│                              │ │  Top 专家: #42(381) #117(340) #09(312)... │ │ │
│                              │ └───────────────────────────────────────────┘ │
└──────────────────────────────┴───────────────────────────────────────────────┘
```

---

## 9. 分期垂直切片交付与验证策略（Phased Delivery）

按严格垂直切片推进，每一阶段均在 `mac-host` 实机编译并用真实模型验通 API、Web 界面与静态图计数可视化：

1. **Phase 1 — 基座、控制面与可视化骨架**：`rumlx-core`、`rumlx-server`、`rumlx-ctl`、`rumlx-cli`、内嵌 Web UI（控制台 + 通用监控与静态图渲染器）+ Mock Worker 验证进程自派生、同类互斥、崩溃隔离、Mach/Wired 双门槛内存守卫与零开销计数流。
2. **Phase 2 — MLX 底座与文本引擎 (`9001`)**：`rumlx-mlx`（含 `rumlx_mlx_set_metallib_path` C++ shim 与参数化 `RmsNorm` / 独立 1-centered `RmsNormGated` / `GatedDeltaNet`）+ `rumlx-llm`，实机跑通 `Qwen4-35B-A3B-Uncensored-oQ6e-mtp`（混合精度 + PLE + MTP + `Qwen4BoundarySnapshot` 前缀缓存 + `Qwen4SpeculativeWindow` 精准部分接受回滚 + 自定义核），对齐 `omlx` 吞吐并验证 40 层激活与 256 专家分布热图。
3. **Phase 3 — 音频双引擎 (`9004` ASR → `9003` TTS)**：`rumlx-audio-io` + `rumlx-asr`（`cohere-transcribe-2.0-8bit`，验证 8Q/4KV Self-Attn + 8Q/8KV Cross-Attn MHA + BF16 卷积）+ `rumlx-tts`（`fish-audio-drama-3-4bit`，验证 pre-shifted F32 RMSNorm + SiLU DeltaNet + `(ref_audio, ref_text)` + Backbone/Tower 13 层联合快照 + 64 帧流式 DAC）。
4. **Phase 4 — 图像引擎 (`9002`)**：`rumlx-image` 跑通 `Qwen-Image-2.1-Turbo`（分片惰性 `-q 4/-q 8` 量化、≤24 GB TextEnc 逐层流式、4 步 Turbo、文生图/图生图与 Prompt 缓存）。
5. **Phase 5 — 原生 Metal 视频引擎 (`9005`)**：`rumlx-metal` + `rumlx-video` 跑通 `FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree`（单层流式 TextEnc + M5 Metal 4 NAX INT8 + 预计算调制 + 动态 K 池化 Q/K/V 广播粗分支的完整 VSA + BF16 VAE + 原生 `AVAssetWriter` MP4 封装 + 低内存/M1–M4 流式回退），实机验证 ~35–40 GiB 内稳态出片速度。
6. **Phase 6 — 打包与全量回归**：单二进制内嵌 `.metallib` 自动解压路径注入验证、全 5 模态并发隔离/故障注入/预算超限拒启压测、一键安装脚本 / Homebrew Formula / `.app` 封装与文档收尾。

---

## 10. 留给实现者自行决策的细节（Left to the Builder）

以下工程细节不影响核心架构与对外契约，授权实现者在计划与编码阶段择优定夺：
- Web 前端具体实现技术栈（原生 TypeScript + Canvas/SVG 或轻量 Preact/Svelte + Vite 单包输出），要求编译期嵌入 `rumlx` 二进制且 256 专家热图交互流畅。
- `rumlx-mlx/mlx-sys` 绑定生成方式（`bindgen` 或精简手写绑定）及本地 `mlx-c` 源码/预编译缓存策略（但必须包含 §5.2 规定的 `rumlx_mlx_set_metallib_path` C++ shim）。
- `rumlx-metal` 与 Objective-C Metal 4 API 桥接实现方式（`cc` 编译薄 `.m` 静态库或 `objc2` 绑定）。
- Worker 日志轮转大小、SSE 心跳间隔、参数表单分组样式与单元测试拆分粒度。
- 各阶段性能调优时的具体 Metal threadgroup tile 尺寸、split-K 切片阈值与预取队列深度（以 `mac-host` 实机基准数据为准）。
