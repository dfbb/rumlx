# `rumlx-restore`：Topaz-StarLightPrecise 纯 Rust 视频修复引擎设计文档

- **日期**：2026-12-18
- **状态**：已批准定稿（Approved by User — 2026-12-18）
- **参考实现**：上游 `https://github.com/dfbb/videomod`（固定锚定 `main` 分支提交 `a8d541a`，含 `src/inf/StarLightPrecise/mac/slp26.py`、`independent.py`、`slp26-linux.py`、`StarLightPrecise.quant` 与 `lib/teacache`；注：本地 `/Volumes/DFBBDISK/ai/topaz/videomod` 检出停留在较早提交 `8c1a103`，本文已将上游关键内核与调度公式内联为自包含规格，如需交叉核对上游源码须通过只读 `gh api` 读取 `dfbb/videomod@a8d541a`，不得改动本地外部目录）
- **目标模型**：`/Volumes/DFBBDISK/ai/local/models/Topaz-StarLightPrecise`
- **验收素材**：输入 `/Volumes/DFBBDISK/ai/topaz/videomod/test/test.mp4`（`384×288`, 25 fps, 46 帧 + AAC），参考正确输出 `/Volumes/DFBBDISK/ai/topaz/videomod/test/test_slp.mp4`（`1280×960`, 25 fps, 46 帧 + AAC；验收时缩放到 `960×720` 对比）

---

## 1. 背景、目标与红线

### 1.1 意图与核心目标

在 `rumlx` 单二进制 Apple Silicon 推理体系中，以**纯 Rust**（零 Python 运行时依赖、零 Topaz 加密模块依赖）完整实现 `Topaz-StarLightPrecise`（SLP26：3B NaDiT + 3D Causal VAE）模糊视频修复推理，达成以下目标：

1. **架构零侵入扩展**：新增独立 crate `crates/rumlx-restore` 与第 6 模态 `ModelKind::Restore`（端口偏移 `6`，默认 `:9006`），完全不修改现有 `crates/rumlx-video`（纯 Metal `MiniMaxH3Fast`，`:9005`）的推理路径。
2. **开箱即用的本地视频修复界面与 CLI**：在 `rumlx` Web 控制台新增独立标签页「修复·9006」，支持选择本地视频文件并直接在**原视频所在目录**输出修复结果（不覆盖原文件），编解码调用 macOS 本机 `ffmpeg` / `ffprobe`；同步提供 `rumlx restore` CLI 子命令供无头批处理与自动化基准评测。
3. **清晰的分辨率策略**：支持 `自动 / 480p / 720p` 三档目标高度——自动模式下输入高度 `≤ 480` 缩放到 `480p`，输入高度 `> 480` 缩放到 `720p`；可显式指定 `480p` 或 `720p`（验收 `test.mp4` 对标 `test_slp.mp4` 时显式运行 `720p` 并将 `test_slp.mp4` 等比缩放到 `960×720` 对比）。
4. **先忠实基线、再双梯队渐进优化**：全部编译、推理、A/B 评测与画质检查都在 `mac-host`（Apple M5 Max 128 GB）实机运行。先交付 50 步全 CFG BF16 无损忠实基线，再系统性验证 **第一梯队（严格无损系统/图/Metal 融合）** 与 **第二梯队（近无损算法缓存与敏感层保护量化）** 优化——深度吸收 `https://github.com/dfbb/videomod` 的 Mac Metal 与 Linux NDHWC 实战优化；**任何单项优化若导致画质下降或耗时变慢，立即回退**。

### 1.2 非目标（Non-Goals）

- 不在本次范围实现 Topaz 其它 ONNX 视频模型（Proteus/Gaia/Artemis/Nyx 等）或加密 `.so`/blob 解密流程。
- 不支持原生 1080p/4K 窗口重标定（固定在已验证的 `480p` / `720p` 体系内）。
- 不为 VFR（可变帧率）视频重建逐帧时间戳（沿用 `videomod` 恒定帧率 writer 约束）。
- 不在当前阶段构建独立原生 AppKit/SwiftUI 桌面应用（沿用 `rumlx` 嵌入式 Web 控制台 + CLI 单二进制形态）。

### 1.3 红线（Anti-Goals）

1. **严禁把降步数或省 CFG 算作优化成绩**：降低采样步数（如 `50 → 20`）和减少/跳过 CFG 负分支推理（如 `videomod` 的 `cfg_cache` / `k=6/12` 或调低 `cfg_scale`）**只能作为 UI/CLI 中明确标注的“速度/画质权衡参数建议”**，绝不允许出现在任何优化前后的提速基准结论中。所有优化成绩必须在 `steps=50, cfg_scale=7.5`（全 CFG 双分支）条件下横向测算。
2. **严禁运行时依赖 Python 或未验证近似**：不得通过子进程调用 Python 读取 `.pt` 权重或执行推理；不得为了提速擅自把联合窗口注意力拆成独立视频/文本注意力，也不得改回 FP16 引发后段 NaN。
3. **严禁静默覆盖原视频或静默吞掉 NaN**：输出默认写同目录新文件名（冲突自动顺延序号），且各阶段保留有限值检查（finite guard），杜绝静默产出黑片。

---

## 2. 硬件与工程约束

| 维度 | 约束事实 |
|---|---|
| 构建与评测主机 | `mac-host`（Apple M5 Max 128 GB 统一内存，macOS 27.2.1，Rust 1.100.1，Xcode 27.2），通过 `mac-host` MCP（优先）或 `ssh dfbb@mac-host` 执行 |
| 推理底座 | `rumlx-mlx`（MLX v0.32.5，原生 `NDHWC` `conv3d`、`fast::rms_norm`、`fast::scaled_dot_product_attention`、`fast::metal_kernel`、`CompiledFn::compile_shapeless`、`ops::quantize` / `ops::quantized_matmul`） |
| 媒体 I/O | 允许调用 macOS 本机 `ffmpeg` 与 `ffprobe`（仅限 `rumlx-restore` 媒体编解码，不影响其他模态零外部依赖特性） |
| 模型资产 | `/Volumes/DFBBDISK/ai/local/models/Topaz-StarLightPrecise`（总计 7.4 GB）：32 个 `nadit_blocks_3b/blocks/block_XXXX.safetensors`（约 6.2 GB）、6 个 `io_components/*.safetensors`（115 MB）、`vae_encoder_bf16.safetensors`（191 MB）、3 个 `vae_decoder*_bf16.safetensors`（各 288 MB）、`pos_emb.pt`（593,920 B，`ZIP_STORED` BF16 `[58, 5120]`）、`neg_emb.pt`（655,360 B，`ZIP_STORED` BF16 `[64, 5120]`） |
| 历史清单陷阱 | `nadit_blocks_3b/block_manifest.json` 内含旧绝对路径 `/Users/dfbb/Sites/tmp/...`，**严禁直接使用**，加载时一律基于 `model_dir` 拼接相对路径 |

---

## 3. 架构方案对比与选型

前期围绕如何接入 `rumlx` 评估了三种方案：

1. **方案 1：扩展 `rumlx-video`（`:9005`）增加 `rumlx-mlx` 路径**
   - *权衡*：复用现有 5 模态控制面，改动面最小；但会让原本零 MLX 的 `rumlx-video`（`MiniMaxH3Fast`）引入 MLX 依赖，且无法与文生视频模型同时驻留。
2. **方案 2（用户已选定）：新建独立 crate `crates/rumlx-restore` + 第 6 模态 `ModelKind::Restore`（`:9006`）**
   - *权衡*：`rumlx-video` 保持 100% 零改动，文生视频与视频修复职责清晰、端口与内存准入独立、高内存 Mac 可同时运行；基于 `rumlx-mlx` + 定制 `fast::metal_kernel` 实现，兼顾快速基线对齐与 M5 Max 极致性能。代价是同步更新 `rumlx-core`、`rumlx-ctl`、`rumlx-cli`、`web/` 中的模态枚举与标签页（范围清晰、可控）。
3. **方案 3：在 `rumlx-video` 内纯 `rumlx-metal` 手写全部 3D VAE + NaDiT 算子**
   - *权衡*：零 MLX 依赖；但手写 BF16 3D 因果卷积、PixelShuffle3D、3D RoPE、窗口 SDPA 与 3B GEMM 开发风险极高，且很难超越 MLX v0.32.5 在 M5 Max NAX 上的原生 BF16 GEMM/SDPA/NDHWC `conv3d` 吞吐。

**选定结果**：采用 **方案 2**，并以 **第二梯队** 为优化验证目标，重点吸收 `https://github.com/dfbb/videomod` 的 Mac Metal 融合内核、Linux 全 NDHWC VAE、内存稳定策略以及量化/缓存实测经验。

---

## 4. `rumlx` 全栈集成设计

### 4.1 `rumlx-core` 契约扩展

- **`ModelKind`**（`crates/rumlx-core/src/model_kind.rs`）：
  - 新增 `ModelKind::Restore`，`ModelKind::ALL` 扩展为 6 项。
  - `port_offset() -> 6`，`default_port() -> 9006`，`as_str() -> "restore"`。
  - `FromStr` 支持 `"restore"` 与别名 `"video_restore"`。
- **`ArchitectureId` 与 `ModelCapabilities`**：
  - 新增 `ArchitectureId::TopazStarLightPrecise`（`as_str() -> "topaz_starlight_precise"`）。
  - `ModelCapabilities` 新增 `pub video_restore: bool`。
- **模型自动发现**（`crates/rumlx-core/src/discovery.rs`）：
  - 在 `inspect_model_dir_shallow` 中识别 Topaz-StarLightPrecise 目录：同时存在 `nadit_blocks_3b/blocks/block_0000.safetensors`、`nadit_blocks_3b/io_components/vid_in.safetensors`、`vae_encoder_bf16.safetensors`、`vae_decoder_bf16.safetensors`、`pos_emb.pt`、`neg_emb.pt` 时，识别为 `ModelKind::Restore` / `ArchitectureId::TopazStarLightPrecise` / `capabilities.video_restore = true`。
  - 绝不向内递归扫描 `nadit_blocks_3b/` 子目录，避免误扫子目录。
- **硬件自适应默认参数与参数生命周期分层**（`crates/rumlx-core/src/config.rs`）：
  - **Worker 启动期参数（`effective_params`，修改后重启 `:9006` 生效）**：
    - `block_residency`：`total_ram_bytes >= 24 * GIB` 时默认 `"resident"`（32 层常驻统一内存）；`< 24 * GIB` 时自动切 `"streaming"`（单层流式加载）。
    - `precision`：基线 `"bf16"`；若 `T2-5` 通过 `mac-host` 验收，则在 `"resident"` 模式下支持 `"q8_mixed"`（加载时内存即时量化，不改动磁盘模型目录；`"streaming"` 模式始终保持 `"bf16"`，避免每步重复量化）。
  - **单次任务可热切参数（提交任务时生效，无需重启 Worker）**：
    - `resolution_mode`: `"auto"`（`≤480 → 480p`，`>480 → 720p`）
    - `decoder`: `"vae_decoder_bf16.safetensors"`（支持热切 `default` / `m05` / `m10`，切换时先释放旧 288 MB 解码器再懒加载目标变体）
    - `step_cache_mode`: 默认启用经 `mac-host` 验收通过的 Tier 2 步骤缓存（仅运行期逻辑切换，零权重重载）
    - 用户权衡与高级参数：`steps` (`50`)、`cfg_scale` (`7.5`)、`cfg_cache` (`false`)、`noise_scale` (`0.25`)、`seed` (`42`)、`shared_noise` (`false`)、`chunk_size` (`9`)、`overlap` (`3`)、`vae_split_size` (`4`)。

### 4.2 `rumlx-ctl` 控制面、安全边界（仅本机回环）与本地选文件桥接

1. **Supervisor 接入**（`crates/rumlx-ctl/src/supervisor.rs`）：
   - `shutdown_all` 补充 `self.stop_kind_locked(ModelKind::Restore, None)`。
   - `fallback_architecture_budget` 为 `TopazStarLightPrecise` 配置实测预算：
     - `>= 24 GiB`（BF16 常驻）：`resident_weights = 7.0 GiB`, `runtime_workspace = 5.0 GiB`, `metal_wired = 10.5 GiB`, `hard_ram_cap = 12.0 GiB`。
     - `>= 24 GiB`（`q8_mixed` 常驻，仅在 `T2-5` 验收后启用）：`resident_weights = 4.3 GiB`, `runtime_workspace = 5.0 GiB`, `metal_wired = 8.0 GiB`, `hard_ram_cap = 9.5 GiB`。
     - `< 24 GiB`（BF16 流式）：`resident_weights = 1.2 GiB`, `runtime_workspace = 4.8 GiB`, `metal_wired = 5.0 GiB`, `hard_ram_cap = 6.0 GiB`。
   - `build_openai_example` 为 `ModelKind::Restore` 生成本机 `/v1/restore/jobs` curl 示例。
   - 启动 `ModelKind::Restore` 子进程时，`:9006` Worker 监听地址强制绑定本机回环 `127.0.0.1`（即使 `rumlx serve` 以 `0.0.0.0` 对局域网提供其他模态服务，也不向局域网直接暴露读写宿主机文件的 `:9006` 端口）。
2. **仅本机回环安全边界与本地文件桥接路由**（`crates/rumlx-ctl/src/api.rs`；用户已选定方案 **1B**）：
   - `serve_control_plane_on_listener` 启用 `into_make_service_with_connect_info::<SocketAddr>()`，校验真实对端 IP。
   - **严格本机回环与同源隔离**：`/api/fs/*` 路由拆出独立子 Router，**不挂载 `CorsLayer::permissive()`**；对 `/api/fs/*` 以及 `/proxy/restore`（`ModelKind::Restore` 代理请求）同时强制：
     1. 对端 IP 必须为 loopback（`127.0.0.1` 或 `::1`），否则直接返回 `403 Forbidden`（`{ "error": "local_only", "message": "..." }`）；
     2. 若请求携带 `Origin` 或 `Sec-Fetch-Site` 头，必须满足同源（`Origin` 主机为本机回环且同端口，`Sec-Fetch-Site` 为 `same-origin` 或 `none`），阻止外部网页通过本机浏览器发起跨站探测或调用。
   - `POST /api/fs/pick-video`：在 macOS 上调用 `osascript` 执行 `POSIX path of (choose file of type {"public.movie"} with prompt "选择要修复的本地视频")` 返回 `{ "path": "/abs/path/video.mp4" }`。
     - 用户取消弹窗（exit code 1 / `-128`）返回 `{ "cancelled": true }`（HTTP 200）。
     - 无 GUI 会话（例如通过 SSH 无头启动 `rumlx serve`）返回明确错误码 `gui_unavailable`（HTTP 409），前端自动无缝回退到内置目录浏览弹窗或手动路径输入。
   - `GET /api/fs/list?dir=<path>`：只读列出指定目录的子目录及常见视频文件（`.mp4/.mov/.mkv/.avi/.webm/.m4v/.ts`，跳过隐藏点文件），缺省目录依次取上次目录、`/Volumes` 或 `$HOME`；校验路径规范化，拒绝含 `..` 穿越或非目录路径。
   - `GET /api/fs/video?path=<abs_path>`：只读流式视频预览端点，支持标准 HTTP `Range` 分片请求（`206 Partial Content`），仅允许已存在的视频扩展名普通文件，用于前端原地左右/切换对比原视频与刚生成的 `<stem>_slp.mp4`。

### 4.3 `rumlx-cli` 入口与 Mock 兼容

- `Commands::Worker`：新增 `ModelKind::Restore => rumlx_restore::run_worker(...)`。
- `Commands::Restore(RestoreArgs)`：独立 CLI 命令，直接加载模型并原地转换，无需先启 HTTP 服务，核心参数：
  - `-i, --input <PATH>`（必填）
  - `-o, --output <PATH>`（可选，默认同目录 `<stem>_slp.mp4`，若已存在且未传 `--overwrite` 则顺延 `_slp_1.mp4`）
  - `--model <DIR>`（默认自动从 `/Volumes/DFBBDISK/ai/local/models` 发现 `Topaz-StarLightPrecise`）
  - `--resolution <auto|480|720>`（默认 `auto`）
  - `--decoder <vae_decoder_bf16.safetensors|vae_decoder_m05_bf16.safetensors|vae_decoder_m10_bf16.safetensors>`
  - `--steps <N>`（默认 `50`；标注参数建议，不计入优化成绩）
  - `--cfg-scale <F>`（默认 `7.5`；标注参数建议）
  - `--cfg-cache`（默认关闭；明确标注为有损省 CFG 参数建议，不计入优化成绩）
  - `--seed <U64>`（默认 `42`）、`--noise-scale <F>`（默认 `0.25`）、`--shared-noise`
  - `--chunk-size <N>`（默认 `9`）、`--overlap <N>`（默认 `3`）、`--vae-split-size <N>`（默认 `4`）
  - `--opt-profile <baseline|tier1|tier2>` 及单项开关（供 `mac-host` 逐项 A/B 与回退验证）
  - `--noise-dump <PATH>` / `--noise-load <PATH>`（仅用于基线数值校验：导出或加载固定噪声张量，消除跨框架 RNG 差异）
  - `--stage-metrics <JSON_PATH>`（输出分阶段 wall-time、显存峰值、缓存命中率、帧数等结构化基准报告）
- `mock_worker.rs`：补充 `ModelKind::Restore` 路由、5 节点静态 DAG 拓扑及模拟任务状态，保持 `--mock-workers` 全仓测试通过。

### 4.4 `web/` 控制台「修复·9006」工作台与 `:9006` 单槽并发契约

- **`:9006` 异步任务服务契约（用户已选定方案 2A）**：
  - 采用与 `:9005` `rumlx-video` 一致的**单槽互斥**模型：同一时刻最多执行 1 个修复任务；运行期间再次收到 `POST /v1/restore/jobs` 直接返回 `429 Too Many Requests`（`{ "error": "restore_worker_busy" }`），不维护多任务排队队列。
  - HTTP `POST /v1/restore/jobs` **严格锁定**只输出到输入视频所在目录的不覆盖自动文件名（`<stem>_slp[_N].mp4`），不接受调用方自定义 `output_path` 或 `overwrite` 字段（自定义 `-o` 与 `--overwrite` 仅限本机 CLI `rumlx restore`）。
  - 端点清单：`POST /v1/restore/jobs`（创建并启动单槽异步任务，立即返回 `202 Accepted` + `job_id` + `output_path`）、`GET /v1/restore/jobs/{id}`（查询状态/当前阶段/分阶段耗时/完成路径或错误）、`POST /v1/restore/jobs/{id}/cancel`（触发取消并清理子进程），同时复用 `rumlx-server` 全局 `/api/progress` 与 `/api/cancel`；内存仅保留活动任务与最近 16 条已完成摘要。
- **Web 工作台 `#studio-restore` 交互**：
  - 导航栏新增 `修复·9006` 标签（`data-tab="restore"`，`data-kind-port="restore"`），状态点实时反映 `:9006` worker 启停状态。
  - 若从非本机地址打开页面且调用 `/api/fs/*` 或 `/proxy/restore/*` 收到 `403 local_only`，页面直接展示提示引导在 Mac 本机 `http://127.0.0.1:9000` 访问修复工作台。
  - 面板 `#studio-restore` 核心流程：
    1. **选片区**：本地路径输入框 +「选择本地文件...」按钮（优先调用 `/api/fs/pick-video` 弹原生 Finder，若无 GUI 会话收到 `409` 则自动切「浏览本机目录」模态框调用 `/api/fs/list`）。
    2. **输出预览条**：根据输入路径与目标高度实时计算并展示“将输出至同目录：`<stem>_slp.mp4`”。
    3. **单次任务可热切选项**：目标分辨率（`自动 / 480p / 720p`，注明 `≤480→480p，>480→720p`）、VAE Decoder 变体（默认 / `m05` / `m10`，任务间按需热切 288 MB 解码器）。
    4. **高级参数区（清晰分层）**：
       - *已验收运行期优化开关*：默认开启经 `mac-host` 实测通过的 Tier 2 步骤缓存（模型权重级精度如 BF16/`q8_mixed` 与常驻/流式模式归属控制台模型 `params` 区，修改后重启 `:9006` 生效）。
       - *速度/画质权衡参数建议（明确标注非无损优化）*：`steps`（默认 50，提示“可手动试 20–30 步提速”）、`cfg_scale`（默认 7.5）、`省 CFG 负分支缓存`（默认关闭）、`seed`（默认 42）。
    5. **任务进度与结果对比**：提交后锁定提交按钮并轮询 `/proxy/restore/v1/restore/jobs/{id}` 实时渲染阶段进度条、已用时间、各阶段耗时与一键取消按钮；完成后通过 `/api/fs/video?path=...` 在页面直接并排/切换播放原片与修复成片，并展示输出路径与分阶段统计。

---

## 5. 纯 Rust 推理引擎详细规格（`crates/rumlx-restore`）

### 5.1 Crate 依赖与模块布局

- 依赖：`rumlx-core`、`rumlx-mlx`、`rumlx-server`、`safetensors`、`memmap2`、`half`、`bytemuck`、`serde`/`serde_json`、`tokio`、`axum`、`anyhow`、`thiserror`、`tracing`、`rand`、`uuid`、`libc`。**零 Python 依赖、零新增第三方 ZIP/pickle crate**。
- 模块：
  - `src/lib.rs`：`RestoreFactory`（实现 `ModelFactory`）与 `run_worker` 导出
  - `src/config.rs`：请求/运行配置、分辨率与 padding 几何计算、安全输出路径解析
  - `src/pt_loader.rs`：零依赖纯 Rust PyTorch `.pt` (`ZIP_STORED` + minimal pickle) BF16 张量读取器
  - `src/media.rs`：macOS `ffmpeg` / `ffprobe` 流式解码器与编码器封装
  - `src/vae.rs`：全原生 `NDHWC` `VideoAutoencoder3D`（`Encoder3D` + `Decoder3D` + 因果流式状态）
  - `src/dit.rs`：`NaDiT3B`（IO 组件 + 32 层 `NaMMSRTransformerBlock` + 常驻/流式权重管理 + 窗口/RoPE 静态缓存）
  - `src/schedule.rs`：流匹配时间步、分辨率敏感 `timestep_transform`、条件噪声增广、CFG 合成、Euler 更新、时间块切分与余弦融合
  - `src/kernels.rs`：面向 `rumlx-mlx::fast::metal_kernel` 的定制 BF16 Metal MSL 内核（全 `int64_t` 索引）
  - `src/step_cache.rs`：Tier 2 算法缓存（FBCache / TaylorSeer / SLP-TeaCache / MagCache / 误差门控速度缓存）
  - `src/pipeline.rs`：端到端流水线编排、阶段计时、有限值守卫、取消令牌
  - `src/server.rs`：`:9006` 异步任务 Worker HTTP 服务

### 5.2 零依赖纯 Rust `.pt` 加载器（`pt_loader.rs`）

已实测验证 `pos_emb.pt`（593,920 B）与 `neg_emb.pt`（655,360 B）均为标准 PyTorch ZIP 归档且所有条目 `compress_type = 0`（`ZIP_STORED` 未压缩）：

1. 反向定位 ZIP End-of-Central-Directory（`0x06054b50`），遍历 Central Directory（`0x02014b50`），定位以 `/data.pkl`、`/byteorder`、`/data/0` 结尾的条目，校验压缩方式为 `0`。
2. 校验 `byteorder` 为 `"little"`。
3. 解析极简 pickle 字节码（支持协议 2–4 的 `GLOBAL` / `BINUNICODE` / `SHORT_BINUNICODE` / `BININT*` / `MARK` / `TUPLE`）：提取存储类型（必须为 `torch.BFloat16Storage`）、元素总数与 2D 形状 `(rows, cols)`（如 `(58, 5120)`、`(64, 5120)`）。
4. 校验 `data/0` 字节长度严格等于 `rows * cols * 2`，直接调用 `MlxArray::from_raw_bytes(raw, &[rows, cols], Dtype::BFloat16)`，零拷贝转入统一内存。

### 5.3 视频几何、时间补帧与 macOS `ffmpeg` 管道（`media.rs`）

严格遵循 `videomod/src/doc/StarLightPrecise/slp26-inference-cautions.md` 与 `slp26.py` 已验证的不变量：

1. **分辨率计算**：
   - `Auto`：`orig_h <= 480 => target_h = 480`，`orig_h > 480 => target_h = 720`；显式 `480` / `720` 直接采用。
   - `scaled_w = max(2, ((orig_w as f64 * target_h as f64 / orig_h as f64).floor() as usize) & !1)`（按比例缩放后向下取偶数）。
   - `padded_w = ((scaled_w + 15) / 16) * 16`；解码后仅对宽度右侧执行对称反射填充（`pad_right = padded_w - scaled_w`），输出前裁回 `0..scaled_w`。
2. **时间反射补帧（`4k + 1`）**：
   - 设真实帧数为 `N`（`N >= 1`），`padded_n = 1 + 4 * ((N.saturating_sub(1) + 3) / 4)`。
   - 当 `padded_n > N` 时，严格按 `videomod` `padded_frame_indices` 倒序镜像尾部帧（如 `N=92 → 93` 追加索引 `90` 而非重复 `91`；`N=46 → 49` 追加 `44, 43, 42`；若 `N=1` 则重复 `0`），解码输出后严格裁回前 `N` 帧。
3. **流式解码 Reader**：
   - 调用 `ffmpeg -v error -i <input> -fps_mode passthrough -vf scale=<scaled_w>:<target_h>:flags=lanczos -f rawvideo -pix_fmt rgb24 pipe:1`。
   - **必须保留 `-fps_mode passthrough`**，防止 `ffmpeg` 凭时间戳多复制帧。
   - 仅按 VAE 编码切片需求分片拉取（首片 `split_size + 1 = 5` 帧，后续每片 `4` 帧），尾部不足时利用短环形缓冲生成反射帧，避免长视频将全量 RGB 帧缓存在内存。
4. **流式编码 Writer**：
   - 调用 `ffmpeg -y -v error -f rawvideo -pix_fmt rgb24 -s <scaled_w>x<target_h> -r <fps_frac> -i pipe:0`（若有音轨追加 `-i <input> -map 0:v:0 -map 1:a:0 -c:a copy`）+ `-frames:v <N> -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -movflags +faststart <tmp_out>`。
   - **严禁使用 `-shortest`**，用 `-frames:v <N>` 锁定严格帧数。
   - 完成后原子 `rename` 到目标同目录路径（如 `/dir/foo.mp4 -> /dir/foo_slp.mp4`，若重名自动取 `foo_slp_1.mp4`）。

### 5.4 全原生 `NDHWC` 3D Causal VAE（`vae.rs`）

- **布局核心优势**：PyTorch `Conv3d` 默认 `NCDHW`，而 MLX `ops::conv3d` 原生要求输入 `(N, T, H, W, C)` 与权重 `(C_out, kT, kH, kW, C_in)`。全 VAE 保持在 **`NDHWC`** 布局下运算，权重加载时一次性将 safetensors `(O, I, kT, kH, kW)` 转置为 `(O, kT, kH, kW, I)`，彻底消除每层 `BCTHW <-> NDHWC` 转置开销（`videomod` Windows/Linux 实测该布局单一项即提速 VAE 约 38%）。
- **数值不变量**：
  - 输入归一化：`x = rgb_u8 / 127.5 - 1.0`（BF16，`[-1, 1]`）；输出反归一化：`clamp(-1, 1) -> (x + 1.0) * 127.5 -> u8`。
  - `scaling_factor = 0.9152`，`shifting_factor = 0.0`；**无 `quant_conv` / `post_quant_conv`**（严格校验 encoder 106 tensors、decoder 144 tensors 全量加载）。`Encoder3D` `conv_out` 输出 32 通道，严格切取前 16 通道均值（丢弃后 16 通道 logvar）再乘 `0.9152`。
  - `UNetMidBlock3D` / `SelfAttention3D`：编解码器 `mid_block` 均包含 `resnets.0 -> attentions.0 (SelfAttention3D(512, groups=32, eps=1e-6)) -> resnets.1`（逐帧空间自注意力，对应 safetensors 中各 10 个 `mid_block.attentions.0.*` 权重键）。
  - `InflatedCausalConv3d`：含 `spatial_same: bool` 开关；时间维左填充 `temporal_context = dilation_t * (kt - 1)`，首块显式复制第 0 帧拼接（避免任何 replicate pad 边界异常），后续流式块拼接上一块保存的最后 `cache_size = max(0, temporal_context - stride_t + 1)` 帧；缓存必须单独 `eval` 拷贝成紧凑小张量，切断对整块激活的引用。
  - `Downsample3D`：与 `slp26.py:850-853` 严格一致，设 `spatial_same = false`，卷积前仅在空间下/右两侧各补 1 像素（`NDHWC` 轴 H/W `low=0, high=1`）；`down_blocks[0]` 为纯空间 `(1,3,3)` stride `(1,2,2)`，`down_blocks[1..=2]` 为时空 `(3,3,3)` stride `(2,2,2)`。
  - `framewise_norm`：对每帧 `(H, W, C)` 按 `groups = min(32, C)`、`eps = 1e-6` 在 FP32 中计算均值方差并应用 affine `weight`/`bias`，转回 BF16。
  - `Upsample3D`：`upscale_conv(1×1×1, C -> C*(8 or 4))`（`up_blocks[0..=1]` `temporal=true, z=2`，`up_blocks[2]` `temporal=false, z=1`）后按 `NDHWC` `reshape([b, t, h, w, 2, 2, z, c]) -> transpose([0, 1, 6, 2, 4, 3, 5, 7]) -> reshape([b, t*z, h*2, w*2, c])` 精确复现 `slp26.py:879`；`temporal=true` 且首片/非流式时丢弃重排后的第 1 帧保留 `[0, 2..]`。
  - `decode_sliced` 步长安全护栏（精确继承 `dfbb/videomod@a8d541a` `slp26.py:911-920`）：
    - 设 `base_step = max(1, split_size / 4)`。基线路径固定 `latent_step = base_step`（`split_size=4` 时 `latent_step=1, first_step=2`）。
    - Tier 1 优化路径在 `base_step == 1` 且 `z_h > 0, z_w > 0` 时，检查最高分辨率 128 通道 8× 空间 BF16 激活字节数：`bytes_for_step2 = (4 * 2 + 3) * 128 * (z_h * 8) * (z_w * 8) * 2`；仅当 `bytes_for_step2 < (2^31 - 64 MiB)` 时升级为 `latent_step = 2, first_step = 3`（`960×720` 下约 `1.81 GiB < 1.94 GiB` 安全通过，超宽屏如 `2160×720` 自动退回 `1`），且全部自定义 Metal 内核统一使用 `int64_t` 偏移防止 32 位索引溢出。
    - 每片解码完直接写入 `ffmpeg` 管道并调用 `eval + clear_cache()`，确保长视频显存恒定不膨胀。
  - **解码器变体热切**：`Decoder3D` 仅约 288 MB 且只在扩散结束后运行；当新任务指定不同 `decoder` 变体（默认 / `m05` / `m10`）时，先 drop 旧 `Decoder3D` 并 `clear_cache()`，再按需加载目标变体，保持常驻显存不翻倍。

### 5.5 3B NaDiT 扩散主干与调度（`dit.rs`、`schedule.rs`）

- **权重结构与校验**：
  - `io_components` 6 文件：`vid_in` (`132 -> 2560`)、`txt_in` (`5120 -> 2560`)、`emb_in` (`256 -> 2560 -> 2560 -> 15360`)、`vid_out_norm` (affine `RMSNorm(2560, eps=1e-5)`)、`vid_out_ada` (`out_scale`, `out_shift`)、`vid_out` (`2560 -> 64`)。
  - 32 个 `block_XXXX.safetensors`：Block `0..=9` 含独立 `vid` / `txt` 分支参数；Block `10..=31` 含共享 `all` 参数。加载时校验除 `attn.rope.rope.freqs` 外的全部权重键 100% 匹配，否则立即报错。
- **单块计算流（`NaMMSRTransformerBlock`）**：
  - `dim = 2560`, `heads = 20`, `head_dim = 128`, `SwiGLU hidden = ceil((8*2560/3)/256)*256 = 6912`。
  - AdaLN：`e = emb.reshape(2560, 6)` 与每层 `ada[branch]` 6 向量逐元素相加得到 `(attn_shift, attn_scale, attn_gate, mlp_shift, mlp_scale, mlp_gate)`。
  - `RMSNorm(eps=1e-5)`（FP32 方差归一化后转 BF16）+ 调制 `norm(x) * scale + shift` -> `proj_qkv` -> 拆 20 头 -> 头内 QK-RMSNorm (`eps=1e-5`) -> 3D `mm_rope`（前 `6 * (128/6) = 126` 维旋转，后 2 维直通；视频时间位置偏移 `txt_len`；角度在 FP32 生成后严格先转 **BF16** 再计算 `cos`/`sin`，且正分支 `txt_len=58` 与负分支 `txt_len=64` 独立缓存，对齐 `slp26.py:1030-1055`）与 `text_rope`。
  - **交替 720p 等面积窗口联合注意力**：偶数层 `720pwin_by_size_bysize`，奇数层 `720pswin_by_size_bysize`；`scale = sqrt(45*80 / (h*w))`，窗口遍历顺序严格 `W -> H -> T`；每个窗口拼接 `[vid_win, txt_all]` 执行 `fast::scaled_dot_product_attention`；视频输出回写对应窗口索引，文本输出累加后除以窗口数。
  - 残差 + 门控 `proj_out` -> 二次 RMSNorm+AdaLN -> SwiGLU -> 残差 + 门控。
- **采样调度与时间块融合**：
  - 时间块：`chunk_size = 9`, `overlap = 3`（允许尾块短于 9），块间以余弦斜坡权重 `temporal_weights` 加权融合。
  - `uniform_trailing_timesteps(1000, steps)`；`timestep_transform(t, shape)` 按 `(frames > 1 ? video_shift : image_shift)` 计算偏移。
  - **关键细节**：每个时间块起始独立重置 `seed` 并依次采样 `base_noise`（即初始 `z`）与 `aug_noise`；`latent_condition_noise(condition, base_noise, aug_noise, noise_scale)` 调用 `strength = timestep_transform(noise_scale * 1000, (H, W, 16)) / 1000.0`（与 `slp26.py:1472-1477` 严格一致）并返回 `(1.0 - strength) * condition + strength * (0.1 * base_noise + 0.05 * aug_noise)`，而每步扩散传入当前块的 `(T, H, W)`。
  - `euler_v_lerp_step(x_t, v, t, s) = x_t + (s - t) / 1000.0 * v`，其中 `v = cfg_combine(v_neg, v_pos, cfg_scale) = v_neg + cfg_scale * (v_pos - v_neg)`。
  - **每步单标量有限值守卫与背压同步**（继承 `dfbb/videomod@a8d541a` `slp26.py:2190-2204`）：每步扩散结束后在 GPU 合并计算 `ok = isfinite(pred_pos).all() & isfinite(pred_neg).all() & isfinite(velocity).all() & isfinite(z).all()` 并仅同步这 1 个 bool 标量（同时充当步间队列背压屏障，防止长视频异步队列无界堆积）；仅当 `ok == false` 时再分别定位报错。

---

## 6. 源自 `dfbb/videomod` 与前沿研究的双梯队优化路线

### 6.1 严格实测与回退纪律

1. **基线先验收**：先实现清晰、零魔改的纯 Rust BF16 基准路径（`steps=50`, `cfg_scale=7.5`, `target_height=720`），在 `mac-host` 通过两项基线验证：
   - **数值对齐**：使用 `--noise-load` 注入与 `slp26.py` 完全相同的初始噪声，核对 VAE Encode/Decode 与 50 步扩散输出（要求与 Python BF16 路径 PSNR ≥ 35 dB、SSIM ≥ 0.98，VAE 往返 PSNR ≥ 45 dB）。
   - **参考成片对照**：将 `test_slp.mp4` 用 `ffmpeg lanczos` 缩放到 `960×720`，记录 Rust 基线相对参考片的 PSNR/SSIM，并抽查首/中/尾关键帧（`f00 / f22 / f45`）人工确认画质清晰、无伪影、无灰条/闪烁。
2. **单项增量 A/B**：每次只合入 **1 项**优化，在 `mac-host` 相同电源/热态条件下交替跑 3 轮取中位数，分阶段记录 `Decode / VAE-Enc / NaDiT / VAE-Dec / Encode / Total` 耗时与峰值显存。
3. **硬性保留/回退门槛与校准覆盖**：
   - **第一梯队（无损）**：相对上一保留版本 **PSNR ≥ 45 dB 且 SSIM ≥ 0.998**，抽帧零退化，且端到端中位耗时严格下降 -> 保留；否则立即回退并记录原因。
   - **第二梯队（近无损，锁定 `steps=50, cfg_scale=7.5`）**：
     - *主量化门槛（同种子确定性对照）*：相对 Rust 50 步全 CFG BF16 基线 **PSNR ≥ 38 dB 且 SSIM ≥ 0.985**（混合精度量化项要求更严：**PSNR ≥ 40 dB 且 SSIM ≥ 0.99**）。
     - *辅助参考片防崩坏守卫（设计方建议容差）*：因 `test_slp.mp4`（`1280×960`）来自上游不同分辨率与未知随机种子，与 Rust `seed=42` 720p 并非同噪声像素对齐，相对 `test_slp.mp4`（缩放 `960×720`）的对比设定随机噪声容差带 **`ΔPSNR ≥ -0.15 dB` 且 `ΔSSIM ≥ -0.002`**（既拦截真实画质退化，又避免非对齐随机抖动导致合格优化被误回退），并强制通过 `f00 / f22 / f45` 关键帧人工目视检查（无文字模糊/边缘重影/时序闪烁）。
     - *校准与跨分辨率复验*：Tier 2 阈值在 `test.mp4` `720p` 上标定；候选优胜配置在设为默认开启前，必须额外在 `test.mp4` `480p`（`auto` 模式）交叉验证满足同等画质门槛，不达标则降级为仅显式启用或回退。

### 6.2 第一梯队：严格无损系统、图与 Metal 融合优化（自包含规格，锚定 `dfbb/videomod@a8d541a`）

| 编号 | 优化项 | 灵感来源 | 精确机理与内核规格 |
|---|---|---|---|
| **T1-1** | **32 层统一内存常驻 + 零冗余初始化加载** | `dfbb/videomod@a8d541a` `load_persistent_blocks` + `c23e522` | `>= 24 GiB` Mac 一次性将 32 层（~6.2 GiB）常驻统一内存，彻底消除 50 步 × 32 层磁盘/内存往返；加载时直接由 `safetensors` mmap 构造权重，跳过零张量预初始化 |
| **T1-2** | **全原生 `NDHWC` VAE + 安全 `latent_step` 自适应 + 管道零落盘流式收发** | `dfbb/videomod@a8d541a` `slp26.py:911-995` + `d6fa554`/`60c6b9c`/`a8d541a` | 全程原生 MLX `NDHWC` 消除 `BCTHW <-> NDHWC` 转置；按 5.4 节公式在 `< 2 GiB - 64 MiB` 安全界内启用 `latent_step=2`；直连 `ffmpeg` 管道并逐片 `eval + clear_cache`，防止长视频显存暴涨与队列假卡死 |
| **T1-3** | **Block 0 共享视频 QKV + Blocks 1..31 CFG 批处理视频 GEMM + 融合 `mlp_gu` GEMM** | `dfbb/videomod@a8d541a` `slp26.py:1356-1383` + `5e05c09` + 新增 CFG 批处理 | Block 0 正负分支视频输入与时间嵌入完全相同，先算一次 `qkv_v` 供双分支复用；Block 1..31 将 `[vid_pos, vid_neg]` 拼成 `[2*N_vid, 2560]` 执行单次批处理视频线性投影提升 M5 Max ALU 利用率；加载时合并 `proj_in_gate` 与 `proj_in` 权重为单次 `2560 → 13824` `mlp_gu` GEMM |
| **T1-4** | **静态缓存 + MLX `fast::metal_kernel` 融合 NaDiT 算子与零拷贝分桶窗口 SDPA** | `dfbb/videomod@a8d541a` `slp26.py:37-299, 1189-1288`（适配 MLX 函数式全新分配输出语义，无跨 kernel 原地写） | 静态缓存 `txt_in` 投影、按 `(vid_shape, txt_len)` 区分的 3D/text RoPE `cos/sin` 与按 `(n_tok, seq_len)` 分桶的打包窗口索引表；通过 `fast::metal_kernel`（全 `int64_t` 索引，单次 launch 写满整个输出缓冲，零未初始化内存）实现 6 个融合内核：① `fused_rmsnorm_ada_2560_bf16(x, scale, shift) -> out`；② 合并原视频打包与文本散布为单个联合内核 `fused_qkv_qknorm_rope_pack_joint_sdpa_bf16(qkv_v, norm_q, norm_k, cos_h, sin_h, qt, kt, vt, row_plan...) -> (q_buf, k_buf, v_buf)` 一次写满所有视频+文本行（或按桶直出 `(qb, kb, vb)`）；③ 按桶批调 `fast::scaled_dot_product_attention([b_win, 20, seq_len, 128])`，每桶切片视频部分 `ab[:, :, :n_tok, :]` 并在桶循环外将文本部分 `ab[:, :, n_tok:, :].sum(axis=0)` 规约累加到 `outs_t`，全部桶视频拼接为紧凑 `[n_vid, 20, 128]` 后由单个全帧重排内核 `unpack_sdpa_all_vid_bf16(packed_vid, inv_tok_perm, n_vid) -> yv_attn[n_vid, 2560]` 一次写满全帧视频输出；④ `fused_res_gate_rmsnorm_ada_2560_bf16(vid, yv_proj, attn_gate, mlp_scale, mlp_shift) -> (yv, hv2)`；⑤ `fused_swiglu_gu_bf16(gu_13824) -> h_6912`；⑥ `fused_res_gate_bf16(yv, mlp_v, mlp_gate) -> out`。同步与 `CompiledFn::compile_shapeless` 做 A/B 择优保留 |
| **T1-5** | **VAE 原生 `NDHWC` Metal 融合算子** | `dfbb/videomod@a8d541a` `slp26.py:301-510` + `d6fa554`/`c23e522`/`a8d541a` | 以原生 `NDHWC` 布局 + `int64_t` 索引实现 3 个融合内核：① `ndhwc_groupnorm_silu_causal_pad_bf16`（单次遍历完成每帧 GroupNorm+SiLU 并直接写出左侧拼接了因果缓存帧与空间零填充的 Conv3d 输入缓冲）；② `ndhwc_upsample3d_shuffle_causal_pad_bf16`（融合 PixelShuffle3D 2×2×(1|2) 重排、首块丢弃第 1 帧与下一层因果填充）；③ `ndhwc_to_rgb24_finite_bf16`（融合裁宽、反归一化、clamp 量化 `u8` 与整块 finite 标记产出） |

### 6.3 第二梯队：近无损算法缓存与敏感层保护量化（严格保持 50 步与完整 CFG）

| 编号 | 优化项 | 灵感来源 | 精确算法与取舍策略 |
|---|---|---|---|
| **T2-1** | **First-Block Cache（FBCache）** | `rumlx-image/src/step_cache.rs` | 每步仅跑 Block 0，按 `(chunk, branch)` 独立计算 Block 0 残差相对 L1 变化 `rel_l1 = ||r0_t - r0_prev||_1 / (||r0_prev||_1 + eps)`；在首尾保护步（如前 10 步与后 8 步）外且 `rel_l1 < thresh`、连续跳过数 `<= 2` 时复用上次 Blocks 1–31 残差，全程保留 50 步与正负双分支 |
| **T2-2** | **TaylorSeer（一/二阶泰勒特征预测）** | ICCV TaylorSeer | 在 FBCache / 残差缓存命中步中，用前 2–3 次完整计算步记录的 Blocks 1–31 残差构造一阶/二阶有限差分泰勒外推预测，替代零阶静态拷贝，重点检验对文字边缘与细节纹理的保真度增益 |
| **T2-3** | **SLP 校准 TeaCache / MagCache** | `videomod/src/inf/lib/teacache` + NeurIPS MagCache | 基于时间嵌入变化多项式（TeaCache）或单样本校准残差幅值衰减律（MagCache）按 `(chunk, branch)` 动态决策跳过，与 `T2-1`/`T2-2` 横向对比，仅保留最优单一或正交组合策略 |
| **T2-4** | **误差门控平滑速度缓存（50 步全 CFG 版）** | `dfbb/videomod@a8d541a` `slp26.py:2006-2047`（仅取 `step_cache` 思想，**严格关闭 `cfg_cache`**） | 依据 `slp26.py` 划分保护区：`warmup = max(3, steps / 5)`、`early_end = warmup + 1`（50 步时保护前 11 步 `0..=10`）、`tail_start = max(early_end + 2, steps - max(3, round(steps * 0.15)))`（50 步时保护后 8 步 `42..=49`）、中段候选区 `mid_start..mid_end`（`12..41`）。在候选区内不盲目固定步距跳过，而是结合上两步速度二阶差/Block 0 探针相对误差门控（低于校准阈值且连续跳过 `<= 2` 时才复用 `last_velocity` 执行 `euler_v_lerp_step`），**每次计算步均保持完整双分支 CFG**；仅在满足 6.1 门槛且优于 `T2-1..T2-3` 时保留 |
| **T2-5** | **敏感层保护的 MLX 原生 Q8 混合精度（`quantized_matmul`）** | `videomod/src/doc/StarLightPrecise.quant/plan.md` | 严格保留 VAE 全层（或至少 `conv_in`/`conv_out`）、所有 Norm/RoPE/AdaLN、`vid_in`/`txt_in`/`vid_out` 及 DiT Block 0–1 为 BF16；测试对 Block 2–31（或共享层 Block 10–31）线性投影在 `resident` 模式加载时执行内存即时 `ops::quantize(w, 64, 8)` 并走 `ops::quantized_matmul`（不写磁盘模型目录；`< 24 GiB` `streaming` 模式保持 BF16；通过 Worker 启动期 `precision` 参数切换，不做单任务重载）。实测 M5 Max 速度与 `PSNR ≥ 40 dB, SSIM ≥ 0.99` 门槛，任一项不达标即回退 BF16 |

### 6.4 明确排除出优化成绩的用户参数建议

以下选项会在 Web UI 与 CLI 中作为显式参数提供，并标注「速度/画质权衡参数建议（非无损优化）」，**绝不作为优化提速数据汇报**：

- `--steps`：默认 `50`，提示用户如需更快出片可手动下调至 `20–30` 步。
- `--cfg-scale`（默认 `7.5`）与 `--cfg-cache`（默认关闭）：仅由用户主动选择启用。启用 `--cfg-cache` 且 `steps >= 8` 时精确复现 `dfbb/videomod@a8d541a`（`slp26.py:1988-2003, 2177-2181`）：对 `idx ∈ [max(3, steps/5), steps-1)`，允许连续跳过负分支最多 `max_consec = (idx >= floor(steps*0.6)) ? 2 : 1` 步，跳过步直接用上一次全 CFG 差值 `cfg_delta = pred_pos - pred_neg` 计算 `guided = pred_pos + (cfg_scale - 1.0) * cfg_delta`（若同时与步骤缓存叠加，则按 `slp26.py:2035-2046` 在计算步上交替跳过负分支）。

---

## 7. 交付验收清单

1. `cargo test --workspace` 在 `mac-host` 全部通过（含 `rumlx-restore` 的 `.pt` 解析、几何/补帧、因果流式卷积等价性、窗口切分、时间步变换、mock worker 与 `rumlx-ctl` API 单测）。
2. `rumlx models` 自动识别 `/Volumes/DFBBDISK/ai/local/models/Topaz-StarLightPrecise` 为 `restore` 模态（`:9006`）；`rumlx serve` 启动后 Web 控制台可展示并启停该模型，且不影响 `:9005` `rumlx-video`。
3. 端到端实测验证（`mac-host`）：
   - `test.mp4` 在 `auto` 模式下正确输出 `640×480`、46 帧、25 fps、含原 AAC 音频的同目录成片；
   - `test.mp4` 在 `720p` 模式下正确输出 `960×720`、46 帧、25 fps、含原 AAC 音频的成片，完成与 `slp26.py` 数值对齐及与 `test_slp.mp4`（缩放至 `960×720`）的画质对比；
   - 输出完整的**分阶段耗时与优化决策账本**（记录基线、每一项 Tier 1 / Tier 2 候选优化的耗时、PSNR/SSIM、观感判定及“保留/回退”结论）。

---

## 8. 留给实现者决定的事项（Left to the Builder）

以下工程细节无需提前锁死，由后续计划与实现阶段根据 `mac-host` 实测决定：

- `fast::metal_kernel` 具体 threadgroup 尺寸（如 128 vs 256）与 SIMDgroup 规约实现细节。
- `ffmpeg` / `ffprobe` 可执行文件探测优先级（环境变量覆盖 -> `PATH` -> `/opt/homebrew/bin` -> `/usr/local/bin`）。
- 取消任务时残留 `ffmpeg` 子进程的清理超时与优雅/强杀升级策略。
- Web UI `#studio-restore` 视觉排布细节（复用 `web/styles.css` 现有组件样式）。
- 优化基准日志与抽帧检查脚本在 `scratch/` 或 `crates/rumlx-restore/examples/` 中的具体组织形式。

---

## 9. 设计方代为拍板的工程默认值（Our Calls — 供审阅复核）

以下次级工程细节已由设计方先按最稳健的默认方案落笔，审阅时如有异议可随时调整：

1. **上游参考自包含锚定**：固定以 `https://github.com/dfbb/videomod@a8d541a` 为准并将关键公式与融合内核契约直接内联至本文第 5–6 节，避免依赖落后的本地外部检出（`8c1a103`）。
2. **HTTP 输出路径锁定**：HTTP `POST /v1/restore/jobs` 严格写同目录自动不覆盖路径（`<stem>_slp[_N].mp4`），不接收自定义 `output_path`/`overwrite`；自定义路径与覆盖仅限本机 CLI `rumlx restore`。
3. **`T2-5` Q8 权重生命周期与参数热切边界**：若 `T2-5` 通过验收，仅在 `>= 24 GiB` `resident` 模式下于加载时内存即时量化（不写磁盘模型目录），`< 24 GiB` `streaming` 模式保持 BF16；精度切换属 Worker 启动期 `effective_params`（需重启 `:9006`），而 Tier 2 步骤缓存与 288 MB VAE Decoder 变体（`default`/`m05`/`m10`）支持单次任务按需热切。
4. **Tier 2 参考片噪声容差与 480p 交叉验证**：主门槛严格对标同种子 Rust 50 步基线（缓存 `PSNR ≥ 38 dB / SSIM ≥ 0.985`，量化 `≥ 40 dB / ≥ 0.99`），对非同种子 `test_slp.mp4` 缩放 720p 设防崩坏噪声容差带 `ΔPSNR ≥ -0.15 dB` 且 `ΔSSIM ≥ -0.002` + `f00/f22/f45` 目视确认；优胜配置需在 `test.mp4` `480p` 复验通过后才默认开启。
