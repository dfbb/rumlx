# `rumlx` LLM 极速化、原生 GGUF / `oQh v1+v2` 与现代模型族实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 `rumlx` 升级至 MLX `v0.32.5` + 嵌入式双 `metallib` C++ 原生 Metal 4 NAX 原语底座，落地 Lightning MTP、DFlash2 Turbo、`ContextCopy-15`、纯 Rust 原生 GGUF（含 `Qwen3.8-Flash-Next-Uncensored-GGUF` 内存优化）、`oQh v1+v2`（含 FITQ Trellis）以及 7 组现代单机模型族（含实盘 `Inkling-2-Mini` 与 `Hy-MT3-30B-A3B`）。

**Architecture:** 坚持纯 Rust 零 Python 单二进制方案一（统一 MLX `v0.32.5` 底座 + 5 载体权重抽象 + C++ `mlx::core::Primitive` 零开销桥接）。按 3 个顺序阶段推进（阶段 1 底座升级与 LLM 极速化 → 阶段 2 原生 GGUF / 极限内存优化 / `oQh v1+v2` → 阶段 3 统一 `LlmModel` Trait 与 7 组现代模型族），每阶段末强制执行全仓单测 + `0` clippy 警告 + Carbon/Astra 双轨致命问题终审清零 + Apple M5 Max 实机串口验收。

**Tech Stack:** Rust 2024 (`1.100.1`), MLX `v0.32.5` (`cfc675e9`), `mlx-c` (`v0.7.0` ABI), Metal 3.2 / Metal 4.0 NAX (`mpp::tensor_ops::matmul2d`), `axum 0.8`, `tokenizers 0.21`, `safetensors 0.6`, `memmap2 0.9`, `libc`, `sha2`.

**Spec:** `docs/superpowers/specs/2026-12-13-llm-turbo-gguf-oqh-modern-models-design.md` (v2.1 + MLX v0.32.5 ABI 校订)

## Global Constraints

- **单二进制零依赖**：零 Python、零 venv、零 `ffmpeg`、零外部 `splash`/`llama.cpp` 子进程、零终端用户 Xcode 依赖；严禁调用私有 `AppleNeuralEngine.framework`。
- **上游锁版本与兼容底线**：锁定 MLX `v0.32.5`（`cfc675e9`）；在 `.cargo/config.toml` 与全仓构建环境统一设置 `MACOSX_DEPLOYMENT_TARGET=15.0`（保证全部测试产物与 `target/release/rumlx` 的 Mach-O `LC_BUILD_VERSION` 均为 `minos 15.0`，绝不回落 `11.0`），同时在 `FetchContent_Declare(mlx ... PATCH_COMMAND ...)` 施加幂等补丁解耦 `MLX_METAL_VERSION >= 400` 与 `DEPLOYMENT_TARGET >= 26.2` 两道 NAX 静态门禁，在 M5/M6 运行时经独立 Metal/OS 探针与原生 `mlx::core::metal::is_nax_available()` 启用 NAX。
- **Xcode Metal 4.0 编译边界**：离线 `rumlx_mlx_nax.metallib`（`-std=metal4.0 -mmacosx-version-min=26.2`）仅编译复数 `execution_simdgroups<N>` 核；单数 `execution_simdgroup` 寄存器级核（`nax_skinny_qmm`/`m5_gather_qmm_nax`/`oq_a8_nax`/`trellis_gemm_nax`）采用内嵌源码 + 启动期 `FragmentLayout` 探针 + `newLibraryWithSource:` 缓存预热。
- **MLX C++ Primitive 与显存安全契约**：严格使用 `mlx::core::metal::get_command_encoder(stream())`、`enc.add_temporary(tmp)`、`d.get_library(name, cache_dir)`、`d.get_kernel(name, lib)` 及 `array::make_arrays`；MoE/大表原语强制传入缩小 `data_size()` 的零拷贝首地址视图（`>= 8` 元素）并强持底表生命周期以避开 50 MiB command-buffer 自动 flush；绝不就地改写非 donated 输入，绝不出现分歧 `threadgroup_barrier`。
- **双硬内存门禁与零同步追踪**：所有模型准入同时受 Mach `HOST_VM_INFO64` 与 `0.90 × recommendedMaxWorkingSetSize`（M5 Max 为 `96.77 GiB`）限制；`/api/graph` + `/api/trace` 保持第 1 档轻量零 GPU 同步屏障统计（实盘核验专家统计时必须按 `rumlx-core/src/trace.rs:86` 与 `rumlx-server/src/sse.rs:40-44` 先持有 `/api/trace/stream` SSE 订阅，吞吐基准另行关闭订阅）。
- **构建与测试宿主机**：全部编译、clippy 与单测在 `mac-host`（Apple M5 Max 128 GB）执行；实盘 `--ignored` 大模型验收必须**严格串行**；每阶段结束须经 **Carbon + Codex CLI Astra** 只读双轨致命审计清零，绝不未经用户确认执行 `git push`。

## Review Focus

1. **M1–M4 无 NAX 回退与 M5 NAX 启用双路径**：单二进制在 M5 Max 上验证原生 `mlx::core::metal::is_nax_available() == true`、`has_metal4_nax() == true` 且最终 `target/release/rumlx` 与测试二进制 Mach-O `minos == 15.0`，在强制 `RUMLX_FORCE_DISABLE_NAX=1` 模拟 M1–M4 环境下全部自定义原语安全回退 `rumlx_mlx_base.metallib` 零崩溃（由 **Task 1 & Task 2** 单测锁定）。
2. **`OffloadSwitchLinear` 批唯一专家超容量与异步图槽位竞争**：16 行验证触发 `unique(experts) > slot_capacity` 时必须按唯一专家集合分块执行并在覆写物理槽位前完成上块 GPU 依赖，输出与全常驻位精确一致，并通过 48/64 GB 两档预算模拟验证（由 **Task 7** 单测锁定）。
3. **非连续 `VerifyTree` 接受路径与 QSA/GDN/PLE 状态零污染**：树验证接受非连续路径 `[0, 1, 5, 11]` 时，禁止兄弟分支进入 `compress_ratio=4` Indexer 压缩块，且 KV / GDN `conv1d(K=4)` / PLE `dilation=3` 卷积 / MRoPE 接受后按路径 gather 压实与干净单步序列完全等价（由 **Task 4** 单测锁定）。
4. **`oQh v1` Sigmoid vs SiLU 门控隔离与 `CoarseDraftHead` 多载体安全降级**：确保 Qwen4 `output_gate_type="sigmoid"` 绝不误入 SiLU `oqh_gnorm`（多乘 `z`），且 `CoarseDraftHead` 在阶段 1 对非 Affine (`Nvfp4`/`Mxfp4`)、Task 7 对 `Gguf(MDGG0001)`、Task 8 对 `OqhV2Trellis` 自动返回 `None`，并对 `OqhV1` 启用旋转重打分（分别由 **Task 4、Task 7、Task 8** 单测分阶段锁定，零跨阶段符号前向引用）。
5. **实盘 `Inkling-2-Mini` 三格式混量（L20–23 MXFP8）+ 加偏置选路无偏聚合 + 交错 `w13` + DSpark `PostFinalNorm(48)` 抽头与尾词表掩码，以及 `Hy-MT3` 无后缀模板真实 HTTP 推理**：验证 `L20–23` 按 `mxfp8` 加载、`w13` 偶奇拆分前 `global_scale/2688.0` 缩放、router 加 `router_bias` 选 Top-8 后取无偏权重、DSpark 前三抽头 `[5,23,41]` 与 `PostFinalNorm(48)` 分离及 `[200058..201024)` `-inf` 掩码，以及 `Inkling-2-Mini`（EOS `200006`）与 `Hy-MT3`（无后缀 `<think>`/`<tool_sep>` + EOS `120025`）在真实 `/v1/chat/completions` 路径下无 `Thinking` 死锁（由 **Task 9、Task 10、Task 11** 单测与实盘测试锁定）。

---

## File Structure

### Workspace & `crates/rumlx-mlx/mlx-sys/`
- Create: `.cargo/config.toml` — 统一设置 `[env] MACOSX_DEPLOYMENT_TARGET = "15.0"`，确保全仓测试与发布 Mach-O 产物均为 `minos 15.0`。
- Modify: `crates/rumlx-mlx/mlx-sys/build.rs` — 补链 `IOKit`、离线编译并内嵌 `rumlx_mlx_base.metallib` 与 `rumlx_mlx_nax.metallib`、补齐 `csrc/rumlx_primitives.{h,cpp}`/`csrc/patch_mlx_nax.cmake`/`metal/base`/`metal/nax` 的 `cargo:rerun-if-changed`。
- Create: `crates/rumlx-mlx/mlx-sys/csrc/patch_mlx_nax.cmake` — 由 `FetchContent_Declare(mlx ... PATCH_COMMAND ...)` 在 `add_subdirectory` 求值前执行的幂等补丁，增加独立 Metal 4 编译器探针并同步适配 `mlx/backend/metal/CMakeLists.txt` 与 `mlx/backend/metal/kernels/CMakeLists.txt`。
- Modify: `crates/rumlx-mlx/mlx-sys/csrc/mlx-c/CMakeLists.txt` — MLX `GIT_TAG` 升级至 `v0.32.5`、配置 `PATCH_COMMAND`、并将 `${CMAKE_CURRENT_LIST_DIR}/../rumlx_primitives.cpp` 并入 `mlxc-src` 复用 `mlx` 与 `_deps/metal_cpp-src` 头路径。
- Modify: `crates/rumlx-mlx/mlx-sys/csrc/mlx-c/mlx/c/fast.{h,cpp}` — 声明与实现同步适配 `v0.32.5` `scaled_dot_product_attention(..., window_size, ..., force_fused)` 并保留旧调用入口、新增 `mlx_fast_scaled_dot_product_attention_ex`。
- Modify: `crates/rumlx-mlx/mlx-sys/csrc/mlx-c/mlx/c/ops.{h,cpp}` — 保持原生 `mlx_quantized_matmul` 签名不变（`mlx/ops.h:1609-1618` 无 `global_scale`），为 `mlx_quantize`/`mlx_dequantize`/`mlx_gather_qmm` 保留旧入口并新增可空 `global_scale` 变体（仅用于 `nvfp4`，`mxfp8` 传空）。
- Modify: `crates/rumlx-mlx/mlx-sys/csrc/metallib_shim.cpp` & `crates/rumlx-mlx/mlx-sys/src/lib.rs` — 导出 3 份嵌入式 metallib、原生 `mlx_metal_is_nax_available()` 与独立宿主 Metal 4 NAX 探针。
- Create: `crates/rumlx-mlx/mlx-sys/csrc/rumlx_primitives.{h,cpp}` — C++ `mlx::core::Primitive` 桥接（统一使用 `metal::get_command_encoder(stream())`、`enc.add_temporary(tmp)`、`d.get_library(name, dir)`、`d.get_kernel`、`array::make_arrays`）。
- Create: `crates/rumlx-mlx/mlx-sys/metal/base/*.metal` — `verify_qmm.metal` (`msg`/`sg8`/`row_exact_qmv`)、`gdn_qsa_fused.metal`、`dflash_select_attn.metal`、`ple_gpu_hash.metal`、`moe_fused.metal`、`oqh_v1.metal`、`trellis_v2.metal`、`gguf_repack.metal`、`gguf_base.metal` (`column`/`sgmatrix`/`gather_row`)、`nvfp4_kv.metal`（含 GQA8 & GQA12）、`inkling2_kernels.metal`、`gemma4_qwen35.metal`。
- Create: `crates/rumlx-mlx/mlx-sys/metal/nax/*.metal` — `gguf_staged_nax.metal`、`moe_gguf_nax.metal`（`execution_simdgroups<N>` 离线编译）及内嵌源码模块 `metal/nax_jit_src/{nax_skinny_qmm,m5_gather_qmm_nax,oq_a8_nax,trellis_nax}.metal`（`execution_simdgroup` 启动预热）。

### `crates/rumlx-mlx/` & 非 LLM 模态穷尽匹配同步
- Modify: `crates/rumlx-mlx/Cargo.toml` — 新增 `tokenizers.workspace = true` 与 `libc.workspace = true`（同步更新 `Cargo.lock`）。
- Modify: `crates/rumlx-mlx/src/{metallib.rs, runtime.rs, ops.rs, fast.rs, quant.rs, lib.rs}` — 暴露 `QuantMode::{Affine, Mxfp4, Nvfp4, Mxfp8}`、`*_with_global_scale` FFI、双 `metallib` 原子解压校验、`is_nax_available()` + 独立 `has_metal4_nax()`、`QmmDispatchMode`、`SafetensorsLoader` 支持 `<prefix>.global_scale` 与 `gs=16` (`Nvfp4`) / `gs=32, bits=8` (`Mxfp8`)、`set_fd_nocache` 提升为 `pub(crate)`。
- Create: `crates/rumlx-mlx/src/primitives.rs` — 安全 Rust 封装调用 `rumlx_primitives` C ABI。
- Modify: `crates/rumlx-mlx/src/nn/{linear.rs, moe.rs, deltanet.rs, cache.rs}` — `QuantizedLinear` / `SwitchLinear::Quantized` 增加 `pub global_scale: Option<MlxArray>`；5 载体 `MaybeQuantizedLinear` 与 `MaybeQuantizedEmbedding`（含统一 `collect_eval_arrays`/`eval_weights`/`activation_dtype` 辅助方法）；混合载体安全 `grouped_forward`；`OffloadSwitchLinear`；`GatedDeltaNetLayer` 构造期 `a_is_neg_exp` 直通 + 融合 `forward_step_fused`；`Nvfp4KvCache`（4.5 bpw, GQA8/GQA12）。
- Create: `crates/rumlx-mlx/src/gguf.rs`, `oqh.rs`, `kernels/{verify_qmm.rs, gguf.rs, oqh.rs, trellis.rs}` — 复用 `rumlx_core::gguf_meta` 加载张量与构建内存词表；`oQh v1/v2` 模块与核。
- Modify: `crates/rumlx-mlx/src/kernels/moe.rs`, `crates/rumlx-image/src/{transformer.rs, lora.rs}`, `crates/rumlx-asr/src/conformer.rs`, `crates/rumlx-tts/src/{tower.rs, backbone.rs}` — 同步适配扩展后的 `MaybeQuantizedLinear` / `MaybeQuantizedEmbedding`，杜绝跨 crate `E0004`。

### `crates/rumlx-core/`, `crates/rumlx-ctl/` & `crates/rumlx-cli/`
- Create: `crates/rumlx-core/src/gguf_meta.rs` — 零 GPU 纯 Rust GGUF v2/v3 头部/KV/分片/`mmproj` 元数据扫描器（被 `rumlx-core::discovery` 与 `rumlx-mlx::gguf` 共同复用，保持 `rumlx-core -> rumlx-mlx -> rumlx-llm` 严格无环）。
- Modify: `crates/rumlx-core/src/{lib.rs, model_kind.rs, discovery.rs, config.rs}` — 2 级目录发现、单/分片 GGUF + `mmproj` 发现、草稿过滤、7 组现代 `ArchitectureId` 枚举、拒绝老旧/超单机模型诊断、`oQh`/`NVFP4`/`MXFP8` 探测、`hardware_default_params` 补全全部新架构并确保 GGUF `SsdStreamingRows` PLE 默认走 SSD 卸载（不被 128 GB 宿主覆写为 `in_ram`）。
- Modify: `crates/rumlx-ctl/src/supervisor.rs` — `fallback_architecture_budget` 补全全部新 `ArchitectureId` 分支。
- Modify: `crates/rumlx-cli/src/main.rs` — `rumlx doctor` 输出新增嵌入式 `metallib` 校验信息、`rumlx worker` 兼容单文件/无 `config.json` GGUF 路径并新增 `--language-only` CLI 参数。

### `crates/rumlx-llm/src/`
- Create: `traits.rs` — `LlmModel: Send` trait（由 `Mutex<Box<dyn LlmModel>>` + 现有 GPU executor 串行保护，匹配 `MlxArray: Send`）、`HiddenTapKind`、`ModelChatAdapter`（`stop_token_ids`、`image_pad_token_id`、`encode_chat_prompt`、`build_response_parser`）、`ModelCache`、`SpeculativeDrafter`、`ToolThinkingFormat`；重导出 `rumlx_mlx::kernels::VerifyTree`。
- Create: `speculative/{mod.rs, coarse_head.rs, lightning_mtp.rs, dflash_turbo.rs, dspark.rs, gemma4_assistant.rs, context_copy.rs, batch_policy.rs}` — 统一投机解码栈。
- Modify: `qwen4/{model.rs, qsa.rs, ple.rs, hc.rs, mtp.rs, dflash.rs, vision.rs}` — 接入 `LlmModel`、载体无关权重探测（支持 Trellis `.tq_words` / `gate_up_proj`）、GGUF `qwen4exp` 规范化、16-head GPU/SSD `PleRowCache`、层间 `async_eval`、融合 GDN/QSA、双帧视觉 `v.patch_embd.weight{.1}`。
- Create: `models/{mod.rs, qwen35.rs, inkling2.rs, inkling_small.rs, glm4_moe.rs, gemma4.rs, deepseek_v41.rs}` — 6 组新增现代模型实现（含 GGUF `inkling2`/`qwen35*` 分支）。
- Modify: `cache.rs`, `config.rs`, `scheduler.rs`, `server.rs`, `tokenizer.rs`, `lib.rs` — 连续批处理 Lightning MTP、NVFP4 KV (`KvQuantFormat` + 签名 + Paged/SSD 恢复)、移除全部 Qwen4 硬编码 token ID/模板/解析器、修复 `HfCompat` 逐 token UTF-8 流式解码并新增 `from_in_memory`、精确 GiB 内存准入（含 GGUF+`mmproj` 字节核算）与 `LlmFactory::supports` 全架构支持、`--language-only` 与 `idle_release_secs`。

---

## 阶段 1：MLX `v0.32.5` 升级 + 双 `metallib` C++ 原语桥 + LLM 极速化

### Task 1: 升级 MLX `v0.32.5`、`mlx-c` ABI、解耦 NAX 双门禁与双 `metallib` C++ Primitive 桥

**Files:**
- Create: `.cargo/config.toml`
- Create: `crates/rumlx-mlx/mlx-sys/csrc/patch_mlx_nax.cmake`
- Modify: `crates/rumlx-mlx/mlx-sys/csrc/mlx-c/CMakeLists.txt:30-75`
- Modify: `crates/rumlx-mlx/mlx-sys/csrc/mlx-c/mlx/c/fast.{h,cpp}`
- Modify: `crates/rumlx-mlx/mlx-sys/csrc/mlx-c/mlx/c/ops.{h,cpp}`
- Modify: `crates/rumlx-mlx/mlx-sys/build.rs:43-195`
- Modify: `crates/rumlx-mlx/mlx-sys/csrc/metallib_shim.cpp`, `crates/rumlx-mlx/mlx-sys/src/lib.rs`
- Create: `crates/rumlx-mlx/mlx-sys/csrc/rumlx_primitives.{h,cpp}`
- Create: `crates/rumlx-mlx/mlx-sys/metal/base/smoke.metal`, `crates/rumlx-mlx/mlx-sys/metal/nax/smoke_nax.metal`
- Modify: `crates/rumlx-mlx/src/{metallib.rs, runtime.rs, ops.rs, fast.rs, quant.rs, lib.rs}`, `crates/rumlx-mlx/src/nn/{linear.rs, moe.rs}`
- Create: `crates/rumlx-mlx/src/primitives.rs`
- Modify: `crates/rumlx-cli/src/main.rs`
- Test: `crates/rumlx-mlx/tests/mlx_foundation_tests.rs`

**Interfaces:**
- Consumes: 现有 `rumlx_mlx_set_metallib_path`、`rumlx-metal` 的 `has_metal4_nax()` 探测模式。
- Produces:
  - `pub enum QuantMode { Affine, Mxfp4, Nvfp4, Mxfp8 }`
  - 保留既有 `quantize`/`dequantize`/`quantized_matmul`/`gather_qmm` 与 `scaled_dot_product_attention` 签名兼容；新增 `ops::quantize_with_global_scale(...)`、`ops::dequantize_with_global_scale(...)`、`ops::gather_qmm_with_global_scale(...)`（`global_scale` 仅限 `Nvfp4`；`Mxfp8` 固定传 `None`；原生 `mlx::core::quantized_matmul` 无 `global_scale` 参数，`QuantizedLinear::forward` 对 `Nvfp4` 在 Rust 包装层施加输出缩放，`gather_qmm` 走原生参数绝不重复缩放）
  - `QuantizedLinear` 与 `SwitchLinear::Quantized` 新增 `pub global_scale: Option<MlxArray>`；`SafetensorsLoader` 支持读取 `<prefix>.global_scale` 及 `resolve_quant_config` 识别 `gs=16` (`Nvfp4`) 与 `gs=32, bits=8` (`Mxfp8`)
  - `fast::scaled_dot_product_attention_ex(..., window_size: Option<i32>, force_fused: bool)`（同步更新 `fast.h` + `fast.cpp` + Rust FFI）
  - `runtime::is_nax_available() -> bool`（包装原生 `mlx::core::metal::is_nax_available()`）与 `runtime::has_metal4_nax() -> bool`（独立宿主 Metal 4 探针，支持 `RUMLX_FORCE_DISABLE_NAX=1` 覆盖）
  - `metallib::ensure_all_metallibs_loaded() -> Result<MetallibInventory, MlxError>`（按 SHA-256 原子解压 `mlx.metallib`、`rumlx_mlx_base.metallib`、`rumlx_mlx_nax.metallib` 并返回目录与哈希）
  - C ABI `rumlx_prim_smoke_add(...)` & C++ 基类 `RumlxMetalPrimitive`（封装 `metal::get_command_encoder(stream())`、`enc.add_temporary(tmp)`、`d.get_library(name, cache_dir)`、`output_shapes`、`is_equivalent`、`array::make_arrays`）。

- [ ] **Step 1: 编写失败单测（覆盖 `v0.32.5`、`nvfp4`/`mxfp8` `global_scale`、载体字段、NAX 探测及 C++ Primitive 往返）**

在 `crates/rumlx-mlx/tests/mlx_foundation_tests.rs` 新增：
- `test_mlx_v0325_nvfp4_mxfp8_global_scale_and_window_sdpa`：验证 `QuantMode::Nvfp4`（F32 标量 `quantize/dequantize_with_global_scale`、`[E]` F32 `gather_qmm_with_global_scale` 与 `QuantizedLinear` 包装层缩放，误差 `< 1e-2`）、`QuantMode::Mxfp8`（`gs=32, bits=8, global_scale=None`）、`SafetensorsLoader` 识别 `gs=16`/`gs=32,bits=8` + `.global_scale`，以及带 `window_size=4` 的 `scaled_dot_product_attention_ex`。
- `test_mlx_nax_enabled_on_m5_with_macos15_deployment_target_and_disable_override`：断言 M5 宿主 `has_metal4_nax() == true`、MLX 原生 `is_nax_available() == true`、`RUMLX_FORCE_DISABLE_NAX=1` 使 `has_metal4_nax() == false`、3 份嵌入式 `metallib` SHA-256 非空、C++ `RumlxMetalPrimitive` 冒烟核计算正确且可进 `CompiledFn`。

- [ ] **Step 2: 在 `mac-host` 运行确认测试因符号缺失失败**

Run: `cargo test -p rumlx-mlx --test mlx_foundation_tests test_mlx_v0325`
Expected: FAIL（编译失败，缺少新枚举/函数）。

- [ ] **Step 3: 升级 `mlx-sys` 至 `v0.32.5` 并实现 `mlx-c` ABI、NAX `PATCH_COMMAND` 双门禁补丁与 `RumlxMetalPrimitive` 桥**

1. 创建 `.cargo/config.toml` 设置 `[env] MACOSX_DEPLOYMENT_TARGET = "15.0"`。
2. 在 `crates/rumlx-mlx/mlx-sys/csrc/mlx-c/CMakeLists.txt`：
   - 将 MLX `GIT_TAG` 改为 `v0.32.5`；
   - 在 `FetchContent_Declare(mlx ...)` 配置 `PATCH_COMMAND ${CMAKE_COMMAND} -P ${CMAKE_CURRENT_LIST_DIR}/../patch_mlx_nax.cmake`，在 `FetchContent_MakeAvailable(mlx)` 执行 `add_subdirectory` **之前**施加幂等补丁：普通 Metal 保持部署目标 `15.0`，新增独立 Metal 4.0 编译器探针控制 `mlx/backend/metal/CMakeLists.txt`（及关闭 JIT 路径下的 `mlx/backend/metal/kernels/CMakeLists.txt`）的 NAX 宏门禁，运行时走 `__builtin_available(macOS 26.2, *)`；
   - 将 `${CMAKE_CURRENT_LIST_DIR}/../rumlx_primitives.cpp` 并入 `mlxc-src`（与 `metallib_shim.cpp` 一致，直接复用 `mlx` 与 `_deps/metal_cpp-src` 头路径）。
3. 在 `mlx-sys/build.rs`：
   - 添加 `println!("cargo:rustc-link-lib=framework=IOKit");`；
   - 使用 `xcrun metal`/`xcrun metallib` 离线编译 `metal/base/*.metal` → `rumlx_mlx_base.metallib`（`-std=metal3.2 -mmacosx-version-min=15.0`）与 `metal/nax/*.metal` → `rumlx_mlx_nax.metallib`（`-std=metal4.0 -mmacosx-version-min=26.2`）并通过 `include_bytes!` 内嵌；
   - 补齐 `csrc/rumlx_primitives.{h,cpp}`、`csrc/patch_mlx_nax.cmake`、`metal/base`、`metal/nax` 的 `cargo:rerun-if-changed`。
4. 同步更新 `fast.{h,cpp}`（SDPA 补 `window_size`/`force_fused`）、`ops.{h,cpp}`（`quantize`/`dequantize`/`gather_qmm` 补可空 `global_scale` 变体，保持原 `quantized_matmul` 签名）、`metallib_shim.cpp`（导出 `mlx_metal_is_nax_available`）、`nn/{linear.rs, moe.rs}` 与 `quant.rs`（`global_scale` 字段 + `gs=16`/`mxfp8` 解析）、`primitives.rs`、`metallib.rs`、`runtime.rs` 及 `rumlx doctor`。

- [ ] **Step 4: 在 `mac-host` 运行全套验证并精确断言 Mach-O `minos == 15.0`**

Run:
```bash
cargo test -p rumlx-mlx --test mlx_foundation_tests && \
cargo clippy -p mlx-sys -p rumlx-mlx -p rumlx-cli --all-targets -- -D warnings && \
BIN=$(cargo test -p rumlx-mlx --test mlx_foundation_tests --no-run --message-format=json | jq -r 'select(.executable != null) | .executable' | tail -n 1) && \
MINOS=$(otool -l "$BIN" | awk '/LC_BUILD_VERSION/{f=1} f && /minos/{print $2; exit}') && \
test "$MINOS" = "15.0"
```
Expected: PASS（全部通过，0 警告，`MINOS=15.0` 且 M5 `is_nax_available() == true`）。

- [ ] **Step 5: 本地提交**

```bash
git add .cargo/config.toml crates/rumlx-mlx crates/rumlx-cli
git commit -m "feat(mlx): upgrade to MLX v0.32.5, decouple NAX dual gate, add split metallib C++ Primitive bridge and global_scale carriers"
```

---

### Task 2: 落地验证形态与 M5 NAX 矩阵算子（`msg`/`sg8`/`nax_skinny_qmm`/`row_exact_qmv`/`m5_gather_qmm_nax`/`oq_a8_nax`）

**Files:**
- Create: `crates/rumlx-mlx/mlx-sys/metal/base/verify_qmm.metal`
- Create: `crates/rumlx-mlx/mlx-sys/metal/nax_jit_src/{nax_skinny_qmm.metal, m5_gather_qmm_nax.metal, oq_a8_nax.metal}`
- Modify: `crates/rumlx-mlx/mlx-sys/csrc/rumlx_primitives.{h,cpp}`
- Create: `crates/rumlx-mlx/src/kernels/verify_qmm.rs`
- Modify: `crates/rumlx-mlx/src/kernels/{mod.rs, moe.rs}`, `crates/rumlx-mlx/src/nn/{linear.rs, moe.rs}`, `crates/rumlx-mlx/src/primitives.rs`
- Test: `crates/rumlx-mlx/tests/optimization_kernels_tests.rs`

**Interfaces:**
- Consumes: Task 1 的 `RumlxMetalPrimitive`、`has_metal4_nax()`、`QuantMode`、`global_scale`。
- Produces:
  - `pub enum QmmDispatchMode { Normal, VerifyFast, VerifyRowExact }` + RAII 守卫 `with_qmm_dispatch_mode(mode, || ...)`
  - `QuantizedLinear::forward(&self, x: &MlxArray)` 自动按 `(M, N, K, bits, group_size, mode, has_nax)` 分发 `msg`（`N>=16384, M=2..=8`）、`sg8`（`M=4..=8, bits 2..=6, N>=1024`, `128+q`）、`nax_skinny_qmm`（M5 `M=9..=48, bits 4/5/6/8 GS64, N>=1024`）、`oq_a8_nax`（白名单长 Prefill `M>=128`）
  - `MaybeQuantizedLinear::grouped_forward(layers: &[&MaybeQuantizedLinear], x: &MlxArray) -> Result<Vec<MlxArray>, MlxError>` 与 `MaybeQuantizedLinear::swiglu_mlp_forward(gate, up, x)`：先按载体分派，同构兼容量化/MDGG0001 走 2/3/4 合 1 融合核（`row_exact_qmv`、`vk_group_sg8`、`vk_swiglu_sg8`），混合载体（如实盘 GGUF 原生 BF16 `indexer.{q,k}_proj` 混异构量化 Q/K/V）自动拆分兼容子集或独立投影
  - `MoeLayer` 接入 `M<=3` 内联 softmax+top-k 与 M5 `m5_gather_qmm_nax` 分段单专家 tile + 融合 SwiGLU + 零拷贝 `row_map`（含 `K % 64 != 0` 尾块与缩小 `data_size()` 单专家视图）。

- [ ] **Step 1: 编写失败数值精度、实际核命中与回退单测**

在 `crates/rumlx-mlx/tests/optimization_kernels_tests.rs` 新增：
- `test_verify_qmm_msg_sg8_nax_skinny_and_grouped_row_exact_parity`：分别对 `M in {1, 2, 4, 8, 12, 16}`、`N in {2048, 6144, 248320}`、`bits in {3, 4, 5, 6, 8}`（`K=2048` 搭配 `GS=64`，尾块 `K=2080` 搭配 `GS=32` 满足 MLX `K % group_size == 0` 约束）对比 stock `quantized_matmul`（误差 `< 2e-2` BF16 精度内），断言各分支实际命中目标核、`VerifyRowExact` 模式下 `M=4` 每行与 `M=1` 逐位一致、`grouped_forward` 支持混合 Dense+Quantized 载体，并在 `RUMLX_FORCE_DISABLE_NAX=1` 下全部通过。
- `test_m5_gather_qmm_nax_swiglu_row_map_and_oq_a8_whitelist_parity`：验证 MoE `256E/8A`（`M=1, 3, 8, 128`；`K=2048, GS=64` 与尾块 `K=2080, GS=32`）与 `oq_a8_nax` 白名单（`K=2048, AF4/5/8G64`）实际命中目标核且输出与参考误差 `< 2e-2`，`M<=3` 内联路由输出精确匹配。

- [ ] **Step 2: 运行测试确认失败**

Run: `cargo test -p rumlx-mlx --test optimization_kernels_tests test_verify_qmm`
Expected: FAIL（符号未定义）。

- [ ] **Step 3: 实现 Metal 核、内嵌源码 NAX 预热缓存、C++ 原语与 Rust 分发层**

1. 移植 `3rd/omlx/omlx/patches/{qwen35_verify_qmm.py, row_exact_qmv.py, m5_gather_qmm_nax.py}` 与 `custom_kernels/{nax_skinny_qmm.py, quant_matmul/csrc/oq_a8_nax.metal}` 核心算法至纯 Metal + `rumlx_primitives.cpp`（含 `vk_group_sg8`、`vk_swiglu_sg8`）；单数 `execution_simdgroup` 核在 M5/M6 启动期经 `FragmentLayout` 探针 + `newLibraryWithSource:` 缓存预热。
2. 补齐 `MaybeQuantizedLinear::grouped_forward`/`swiglu_mlp_forward`、`QuantizedLinear::forward` 与 `MoeLayer` 路由/NAX 接入，保持非白名单格式安全回退。

- [ ] **Step 4: 在 `mac-host` 验证全部精度与 M1–M4 模拟回退**

Run: `cargo test -p rumlx-mlx --test optimization_kernels_tests && RUMLX_FORCE_DISABLE_NAX=1 cargo test -p rumlx-mlx --test optimization_kernels_tests test_verify_qmm && cargo clippy -p rumlx-mlx --all-targets -- -D warnings`
Expected: PASS（全部通过，0 警告）。

- [ ] **Step 5: 本地提交**

```bash
git add crates/rumlx-mlx
git commit -m "perf(mlx): add verify-shape QMM (msg/sg8/vk_group/vk_swiglu/row_exact/nax_skinny), m5_gather_qmm_nax, and oq_a8_nax"
```

---

### Task 3: 融合 GDN 单 Launch 步、QSA 融合核、层间 `async_eval` 与 16-Head GPU Resident PLE

**Files:**
- Create: `crates/rumlx-mlx/mlx-sys/metal/base/{gdn_qsa_fused.metal, ple_gpu_hash.metal}`
- Modify: `crates/rumlx-mlx/mlx-sys/csrc/rumlx_primitives.{h,cpp}`, `crates/rumlx-mlx/src/primitives.rs`
- Modify: `crates/rumlx-mlx/src/nn/deltanet.rs`, `crates/rumlx-mlx/src/kernels/{deltanet.rs, qsa.rs}`
- Modify: `crates/rumlx-llm/src/qwen4/{model.rs, qsa.rs, ple.rs}`
- Test: `crates/rumlx-mlx/tests/optimization_kernels_tests.rs`, `crates/rumlx-llm/tests/qwen4_tests.rs`

**Interfaces:**
- Consumes: Task 2 的 `MaybeQuantizedLinear::grouped_forward`/`swiglu_mlp_forward`、`QmmDispatchMode`。
- Produces:
  - `pub struct VerifyTree { pub parent: Vec<i32>, pub depth: Vec<i32>, pub ancestors: Vec<u32>, pub valid_rows: usize }`（定义于 `crates/rumlx-mlx/src/kernels/mod.rs` 供 `rumlx-mlx` 核与 `rumlx-llm` 调度器共享，Task 9 在 `rumlx-llm::traits` 重导出）
  - `GdnStepOptions { a_is_neg_exp: bool, tiled_v_heads: bool, output_gate_sigmoid: bool }`
  - `GatedDeltaNetLayer`（`rumlx-mlx/src/nn/deltanet.rs` 真实类型）构造期接入 `a_is_neg_exp: bool`（GGUF `ssm_a` 跳过构造期 `-exp(a_log)` 防止双重取指数），并新增 `GatedDeltaNetLayer::forward_step_fused(..., opts: GdnStepOptions, tree: Option<&VerifyTree>) -> Result<MlxArray, MlxError>`（1-launch 融合 conv+SiLU+split+L2+decay+replay+recurrence+RmsNormGated）
  - `qsa::prep_qk_mrope_fused(...)` & `qsa::verify_sdpa_fused(..., ancestors_mask: Option<&MlxArray>)`
  - `ple::gpu_hash_and_gather_16head(...)`（精确按 `(ngram_size-1)*heads_per_ngram = 16` 头分别查表 **concat**，使用权重 `layer_multipliers`/`head_offsets`/`head_vocab_sizes` 及专属 `ple_eos_token_id`）
  - `Qwen4Model` 全部真实前向入口（普通 decode、`forward_verify_deferred`、`forward_with_snapshot`、批处理）接入 GDN 4 投影/MLP 2 投影 (`vk_swiglu_sg8`)/QSA QKV (`vk_group_sg8`, 兼容混合载体 BF16 `indexer.{q,k}_proj`) 与每 `8` 层轻量 `async_eval`。

- [ ] **Step 1: 编写失败单测（`GatedDeltaNetLayer` 构造期直通 + 融合步 + tiled_v_heads + Sigmoid/SiLU、QSA/GDN/MLP 分组投影、16-head GPU PLE concat）**

在 `crates/rumlx-mlx/tests/optimization_kernels_tests.rs` 与 `crates/rumlx-llm/tests/qwen4_tests.rs` 新增：
- `test_gdn_single_launch_fused_matches_ops_for_sigmoid_silu_neg_exp_and_tiled_heads`：直接测试 `GatedDeltaNetLayer` 构造期 `a_is_neg_exp=false/true`（验证 `a_is_neg_exp=true` 不做二次 `-exp`）、`M=1, 4, 8`、`tiled_v_heads=false/true`（16K/48V）、`output_gate_sigmoid=true/false` 误差 `< 1e-2`。
- `test_ple_16head_gpu_hash_concat_matches_cpu_with_dedicated_ple_eos`：验证 `ngram_size=3, heads_per_ngram=8`（16 头）输出维度 `16*128=2048` 与 `16*160=2560`、含 `ple_eos_token_id != tokenizer_eos` 时 GPU 与 CPU 行号 100% 比特一致且输出误差 `< 1e-3`。

- [ ] **Step 2: 运行测试确认失败**

Run: `cargo test -p rumlx-mlx test_gdn_single_launch && cargo test -p rumlx-llm test_ple_16head_gpu`
Expected: FAIL。

- [ ] **Step 3: 实现融合 Metal 核并在 `GatedDeltaNetLayer` 与 `Qwen4Model` 全部真实入口接入**

1. 实现 `gdn_qsa_fused.metal` 与 `ple_gpu_hash.metal` 并挂入 `rumlx_primitives.cpp`。
2. 在 `GatedDeltaNetLayer` 构造期落地 `a_is_neg_exp` 直通并挂入 4 投影 `grouped_forward` + `forward_step_fused`；在 `qwen4/qsa.rs` 接入混合载体安全 `grouped_forward`（支持分离 BF16 `indexer.{q_proj,k_proj}`）、`prep_qk_mrope_fused`、`verify_sdpa_fused`；在 `qwen4/ple.rs` 对常驻 PLE 接入 `gpu_hash_and_gather_16head`；在 `qwen4/model.rs` 的全部真实前向路径（含 `forward_verify_deferred`/`forward_with_snapshot`）接入稠密/共享 MLP `vk_swiglu_sg8` 与每 8 层 `async_eval`，同时确保 128 GB 宿主下 35B `16.69 GiB` safetensors PLE 保持常驻。

- [ ] **Step 4: 在 `mac-host` 运行验证**

Run: `cargo test -p rumlx-mlx -p rumlx-llm && cargo clippy -p rumlx-mlx -p rumlx-llm --all-targets -- -D warnings`
Expected: PASS（0 警告）。

- [ ] **Step 5: 本地提交**

```bash
git add crates/rumlx-mlx crates/rumlx-llm
git commit -m "perf(llm): fuse GDN/QSA/MLP projections and single-launch steps, add 16-head GPU PLE concat and mid-trunk async_eval"
```

---

### Task 4: 统一投机解码引擎（Lightning MTP、`CoarseDraftHead`、DFlash2 Turbo、可选 `VerifyTree`、`ContextCopy-15`）

**Files:**
- Create: `crates/rumlx-mlx/mlx-sys/metal/base/dflash_select_attn.metal`
- Modify: `crates/rumlx-mlx/mlx-sys/csrc/rumlx_primitives.{h,cpp}`, `crates/rumlx-mlx/src/primitives.rs`
- Create: `crates/rumlx-llm/src/speculative/{mod.rs, coarse_head.rs, batch_policy.rs, context_copy.rs, dflash_turbo.rs, lightning_mtp.rs}`
- Modify: `crates/rumlx-llm/src/qwen4/{dflash.rs, model.rs, ple.rs, qsa.rs}`, `crates/rumlx-llm/src/{scheduler.rs, cache.rs, config.rs, lib.rs}`
- Test: `crates/rumlx-llm/tests/qwen4_tests.rs`

**Interfaces:**
- Consumes: Task 2 的 `with_qmm_dispatch_mode`、Task 3 的融合 GDN/QSA、`VerifyTree` 与 GPU PLE。
- Produces:
  - 非连续路径提交 `commit_accepted_path(&mut cache, accepted_rows: &[usize])`（消费 Task 3 `rumlx_mlx::kernels::VerifyTree`）
  - `CoarseDraftHead::build(lm_head: &MaybeQuantizedLinear) -> Result<Option<Self>, MlxError>`（阶段 1 覆盖 `Dense`、`Quantized(Affine)` 构建 3-bit GS128 粗排头，非 Affine 量化模式如 `Nvfp4`/`Mxfp4` 返回 `None`；阶段 2 Task 7/8 再扩展 `Gguf -> None`、`OqhV2Trellis -> None` 与 `OqhV1` 旋转重打分；`rescore_topk` 对 `Affine` 逐请求 gather `weight/scales/biases` 做原 bits/GS 量化点积并输出稀疏归一化提议分布）
  - `BatchPolicy`（按 `tok/ms` 对比 `score(0)`，连续 4 次 `<0.9×` 自动停放 + `ParkMemory` 128..4096 指数退避）
  - `DFlash2DraftModel::quantize_linear_layers_only_q4()`（仅量化维度整除 GS64 的 `Linear`，严禁量化 `candidate_selector` 两张 BF16 codebook、3D conv 与 Norm）+ `DraftVocabulary`（60% 裁剪 + 查表前局部→全局 ID 映射）+ 融合 `CandidateSelector` + 原地环缓存 `block_attention` + `predraft` `async_eval` 重叠 + 默认因果块上限 `4`
  - `ContextCopy`（在发射下轮草稿**之前**触发，修复 `!has_pending_draft` 失活 bug，支持 16 行目标扩窗至 `MAX_COPY = 15`）
  - Lightning MTP 多请求连续批共享验证（每 UID 独立 `QsaIndexer`/接受长度/回滚，带旋转滑窗缓存模型投机限 `B=1` 或独立逻辑环指针）。

- [ ] **Step 1: 编写失败回归单测（涵盖 Review Focus #3 与阶段 1 #4，零跨阶段前向引用）**

在 `crates/rumlx-llm/tests/qwen4_tests.rs` 新增：
- `test_coarse_draft_head_quantized_rescore_per_request_and_disables_non_affine`：断言 8-bit GS64 `Affine` 与 `Dense` `lm_head` 逐请求收集 3 张量重打分误差 `< 1e-3`（绝不走 dense），随机投机保留合法稀疏概率分布，现有非 Affine 量化模式（`Nvfp4`/`Mxfp4`）返回 `None`。（`Gguf(MDGG0001)` 与 `OqhV2Trellis`/`OqhV1` 分别在 Task 7 与 Task 8 落地后锁定。）
- `test_dflash2_turbo_linear_only_q4_vocab_global_id_fused_selector_and_predraft`：断言 4-bit 量化后 `candidate_selector` codebook 仍为 BF16、60% 裁剪尾段映射回全局 ID 正确、融合 Selector 与参考误差 `< 1e-3`、原地环缓存 `block_attention` 与 concat 参考等价、默认因果窗口为 `4`。
- `test_context_copy_15_fires_on_warm_mtp_and_dflash`：断言热 MTP 第 1 轮后仍触发 `ContextCopy` 且全中后扩窗至 `15`。
- `test_lightning_mtp_multi_request_shared_verify_independent_rollback_and_batch_policy`：断言双请求异构接受步长各自精确回滚、输出与单请求贪心 100% 一致，且连续 4 次低效触发 `BatchPolicy` 停放。
- `test_verify_tree_non_contiguous_path_commit_qsa_gdn_ple_exact_parity`（Review Focus #3）：构造分支树接受非连续路径 `[0, 1, 5, 11]`，断言 MRoPE `base+depth[r]`、QSA `ancestors` 掩码、GDN `conv1d` 沿 `parent` 回溯、PLE `dilation=3` 卷积回溯及压实提交后状态与干净 4-token 序列完全等价（无兄弟污染）。
- `#[ignore] test_qwen4_real_dual_request_concurrent_mtp_and_prefix_cache`：实盘以 `max_concurrent_requests=2` 验证双请求共享 Lightning MTP 验证与前缀缓存命中/复用零回归（覆盖 D271）。

- [ ] **Step 2: 运行非 ignored 测试确认失败**

Run: `cargo test -p rumlx-llm test_coarse_draft_head`
Expected: FAIL。

- [ ] **Step 3: 实现 `dflash_select_attn.metal` 与 `crates/rumlx-llm/src/speculative/` 全套模块并接入调度器**

1. 实现融合单 Launch `CandidateSelector` 与零拷贝原地环缓存 `block_attention` Metal 核。
2. 落地 `CoarseDraftHead`、`BatchPolicy`、`ContextCopy-15`、`DFlash2` Turbo 流水（`predraft`/`adopt_predraft`）与 Lightning MTP 连续批共享验证，及 `VerifyTree` 全链路契约（默认阶段 1 走单链线性验证，提供参数开关开启树验证）。

- [ ] **Step 4: 阶段 1 全仓单测 + Clippy + Mach-O 断言 + 双轨审计 + M5 Max 实盘 Qwen4 速度与并发验收**

1. Run:
```bash
cargo test --workspace && \
cargo clippy --workspace --all-targets -- -D warnings && \
cargo build --release && \
test "$(otool -l target/release/rumlx | awk '/LC_BUILD_VERSION/{f=1} f && /minos/{print $2; exit}')" = "15.0"
```
2. 派发 **Carbon（内置）+ Codex CLI Astra（外部）** 对阶段 1 全部改动执行只读致命问题终审并清零所有致命问题。
3. 串行运行实盘验收：
   - `cargo test --release -p rumlx-llm --test qwen4_tests test_qwen4_real_model_e2e -- --ignored --nocapture`
   - `cargo test --release -p rumlx-llm --test qwen4_tests test_qwen4_real_dual_request_concurrent_mtp_and_prefix_cache -- --ignored --nocapture`
   - 启动发布二进制测 `Qwen4-35B-A3B-Uncensored-oQ6e-mtp` 暖态 256-tok（关闭 SSE 追踪）：验收 MTP 与 DFlash2 显著超越 `99.78 tok/s`（目标 MTP `≥140 tok/s`、DFlash2 `≥150 tok/s` 且 DFlash2 不倒挂），贪心一致性 100%。

- [ ] **Step 5: 本地提交阶段 1**

```bash
git add crates/rumlx-mlx crates/rumlx-llm
git commit -m "perf(llm): ship Phase 1 Lightning MTP, DFlash2 Turbo, CoarseDraftHead, ContextCopy-15 and VerifyTree"
```

---

## 阶段 2：纯 Rust 原生 GGUF + 极限内存优化 + `oQh v1 & v2` 全量算子

### Task 5: 纯 Rust GGUF v2/v3 元数据下沉 (`rumlx-core`)、内存 `Tokenizer` 与 `F_NOCACHE` 5 类张量流式加载

**Files:**
- Create: `crates/rumlx-core/src/gguf_meta.rs`
- Modify: `crates/rumlx-core/src/lib.rs`
- Modify: `crates/rumlx-mlx/Cargo.toml`（新增 `tokenizers.workspace = true`、`libc.workspace = true`；同步更新 `Cargo.lock`）
- Modify: `crates/rumlx-mlx/src/quant.rs`（将 `set_fd_nocache` 调整为 `pub(crate)`）
- Create: `crates/rumlx-mlx/src/gguf.rs`
- Create: `crates/rumlx-mlx/mlx-sys/metal/base/gguf_repack.metal`
- Modify: `crates/rumlx-mlx/mlx-sys/csrc/rumlx_primitives.{h,cpp}`, `crates/rumlx-mlx/src/{primitives.rs, lib.rs}`
- Test: `crates/rumlx-mlx/tests/gguf_loader_tests.rs`

**Interfaces:**
- Consumes: Task 1 的 `RumlxMetalPrimitive`、`rumlx-mlx/src/quant.rs` `pub(crate) fn set_fd_nocache`。
- Produces:
  - `rumlx_core::gguf_meta::GgufMetadataIndex::open_dir_or_file(path: &Path) -> Result<GgufMetadataIndex, CoreError>`（零 GPU 依赖，毫秒级扫描单文件/分片/子目录 `VARIANT/` + 关联 `mmproj` + 跳过 `imatrix`/`mtp-*` + 跳过 250K 词表数组加速头解析，供 `rumlx-core::discovery` 与 `rumlx-mlx::gguf` 共享，彻底杜绝循环依赖）
  - `rumlx_mlx::gguf::GgufArchive`（复用 `GgufMetadataIndex`）：`build_tokenizer() -> Result<tokenizers::Tokenizer, MlxError>`（覆盖 `qwen35`/`qwen4`/`inkling2` BPE profile）
  - `GgufTensorClass::{MdggPlanar, SmallQuantDequant, NativeFloat, RawEmbedRows, SsdStreamingRows}`（精确 5 类分流：仅 `N % 64 == 0` 量化非 `F32` 进 `MDGG0001`；`<64` 行小量化投影反量化或 pad；`token_embd` 留 GGML 原生行；`per_layer_token_embd` 留磁盘 SSD 字节偏移）
  - `GgufLinear { plane0, plane1, meta, fmt: GgufQuantFormat, in_features, out_features }`（32 MiB 总 staging 上限 + GPU `gguf_repack`，16-bit 专家无损检测 `MXFP8`）。

- [ ] **Step 1: 编写失败单测（合成 GGUF 分片 + 实盘 `Qwen3.8-Flash-Next-Uncensored-GGUF` 1,224+334 头解析）**

在 `crates/rumlx-mlx/tests/gguf_loader_tests.rs` 新增：
- `test_gguf_parse_split_real_flash_next_headers_tokenizer_and_5class_routing`：实盘只读解析 `/Volumes/DFBBDISK/ai/local/models/Qwen3.8-Flash-Next-Uncensored-GGUF`，断言 1,224 主张量 + 334 mmproj 张量、11 种类型、`per_layer_token_embd.weight` 分流为 `SsdStreamingRows`（28,800,138,240 B = `26.822 GiB`）、`hc_*_inject` (`N=4`) 与 `ssm_{alpha,beta}` (`N=48`) 分流为 `SmallQuantDequant`、`token_embd` (`IQ3_S`) 为 `RawEmbedRows`、`ffn_gate_inp*` (`F32`) 为 `NativeFloat`，且内存 `Tokenizer` 对中英文编码/解码往返 100% 准确。
- `test_gguf_repack_all_11_quant_formats_lossless_roundtrip`：验证 `IQ3_XXS`/`IQ4_NL`/`IQ2_S`/`IQ3_S`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`MXFP4`/`NVFP4`/`BF16` 经 GPU `gguf_repack` 后解包与参考 GGML 反量化比特级一致，且 staging 缓冲峰值 `<= 32 MiB`。

- [ ] **Step 2: 运行测试确认失败**

Run: `cargo test -p rumlx-mlx --test gguf_loader_tests`
Expected: FAIL。

- [ ] **Step 3: 实现 `rumlx-core/src/gguf_meta.rs`、`rumlx-mlx/src/gguf.rs` 与 `gguf_repack.metal`**

严格对齐 `3rd/splash/runtime/metal/abi/{QuantFormat.h, QuantTables.h}`（Apache-2.0）与 `3rd/omlx/omlx/gguf.py` 的 BPE profile；在 `rumlx-mlx/Cargo.toml` 补齐 `tokenizers.workspace = true` 与 `libc.workspace = true` 并复用 `pub(crate) set_fd_nocache`。

- [ ] **Step 4: 在 `mac-host` 运行验证**

Run: `cargo test -p rumlx-core -p rumlx-mlx --test gguf_loader_tests && cargo clippy -p rumlx-core -p rumlx-mlx --all-targets -- -D warnings`
Expected: PASS（0 警告）。

- [ ] **Step 5: 本地提交**

```bash
git add Cargo.lock crates/rumlx-core crates/rumlx-mlx
git commit -m "feat(mlx): add pure-Rust split GGUF metadata scanner (core), in-memory tokenizer, F_NOCACHE 5-class streaming and GPU MDGG0001 repack"
```

---

### Task 6: GGUF 实时 Metal / Metal 4 NAX 计算算子与全仓载体匹配同步

**Files:**
- Create: `crates/rumlx-mlx/mlx-sys/metal/base/gguf_base.metal`
- Create: `crates/rumlx-mlx/mlx-sys/metal/nax/{gguf_staged_nax.metal, moe_gguf_nax.metal}`
- Create: `crates/rumlx-mlx/src/kernels/gguf.rs`
- Modify: `crates/rumlx-mlx/mlx-sys/csrc/rumlx_primitives.{h,cpp}`, `crates/rumlx-mlx/src/{primitives.rs, nn/linear.rs, nn/moe.rs, kernels/moe.rs}`
- Modify: `crates/rumlx-image/src/{transformer.rs, lora.rs}`, `crates/rumlx-asr/src/conformer.rs`, `crates/rumlx-tts/src/{tower.rs, backbone.rs}`（更新全部 7 处无通配穷尽 `match`）
- Test: `crates/rumlx-mlx/tests/gguf_loader_tests.rs`

**Interfaces:**
- Consumes: Task 5 的 `GgufLinear`、`GgufQuantFormat`、`RawEmbedRows`。
- Produces:
  - `MaybeQuantizedLinear::Gguf(GgufLinear)` 自动分发：`M=1..=2` → `gguf_column`；`M=3..=8` 或无 NAX → `gguf_sgmatrix`；M5/M6 `M>=4` → `gguf_staged_nax`（`execution_simdgroups<N>`，INT8 Prefill 仅限格式白名单 `Q8_0`/`AF4G64`/`AF5G64`/`AF8G64`，`IQ3_XXS`/`IQ4_NL` 保持 BF16/FP16 解包）
  - `SwitchLinear::Gguf(GgufSwitchLinear)` 走 `moe_gguf_nax`（16 行单专家 tile，缩小 `data_size()` 视图防 50 MiB flush）
  - `MaybeQuantizedEmbedding::Gguf(GgufEmbedding)` 实时解包 `IQ3_S`/`IQ4_NL`/`Q6_K`/`Q8_0` 原生行（直接兼容 `Qwen4Model` 现有 embedding 字段）
  - 在 `MaybeQuantizedLinear` 与 `MaybeQuantizedEmbedding` 上暴露共用 `collect_eval_arrays` / `eval_weights` / `activation_dtype` 方法，供 `rumlx-image`/`rumlx-asr`/`rumlx-tts` 安全消费（非 LLM 模态遇不支持载体显式返回错误）。

- [ ] **Step 1: 编写失败数值精度与性能单测**

在 `crates/rumlx-mlx/tests/gguf_loader_tests.rs` 新增：
- `test_gguf_realtime_kernels_match_dequant_reference_across_m_and_nax_fallback`：对 `IQ3_XXS`/`IQ4_NL`/`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`IQ2_S`/`IQ3_S` 在 `M in {1, 2, 4, 8, 64}` 上对比参考反量化 GEMM（相对误差 `< 1.5e-2`），覆盖 MoE 512E/10A 与 `MaybeQuantizedEmbedding::Gguf` (`IQ3_S`) gather，并在 `RUMLX_FORCE_DISABLE_NAX=1` 下全部通过。

- [ ] **Step 2: 运行测试确认失败**

Run: `cargo test -p rumlx-mlx --test gguf_loader_tests test_gguf_realtime_kernels`
Expected: FAIL。

- [ ] **Step 3: 实现 GGUF Metal 3.2 与 Metal 4.0 NAX 核并同步全仓载体匹配**

参考 `3rd/splash/runtime/metal/kernels/{decode/linear_gguf_column.metal, decode/linear_gguf_sgmatrix.metal, common/gguf_staged_tile.h, decode/moe_gguf.metal}`（Apache-2.0），确保离线 `rumlx_mlx_nax.metallib` 仅使用复数 `execution_simdgroups<N>`；同步更新 `rumlx-mlx/src/kernels/moe.rs:1216-1259`、`rumlx-image/src/{transformer.rs, lora.rs}`、`rumlx-asr/src/conformer.rs` 与 `rumlx-tts/src/{tower.rs, backbone.rs}` 全部穷尽匹配。

- [ ] **Step 4: 在 `mac-host` 执行全仓编译与验证**

Run: `cargo check --workspace --all-targets && cargo test -p rumlx-mlx --test gguf_loader_tests && RUMLX_FORCE_DISABLE_NAX=1 cargo test -p rumlx-mlx --test gguf_loader_tests test_gguf_realtime_kernels && cargo clippy --workspace --all-targets -- -D warnings`
Expected: PASS（全仓 0 编译错误，0 警告）。

- [ ] **Step 5: 本地提交**

```bash
git add crates/rumlx-mlx crates/rumlx-image crates/rumlx-asr crates/rumlx-tts
git commit -m "feat(mlx): add on-the-fly GGUF Metal 3.2/4 NAX kernels and update workspace linear/embedding carriers"
```

---

### Task 7: 极限内存优化（237 MiB SSD `PleRowCache`、唯一专家分块 `OffloadSwitchLinear`、4.5 bpw NVFP4 KV GQA8/GQA12）与实盘 `Qwen3.8-Flash-Next-GGUF` 全链路打通

**Files:**
- Create: `crates/rumlx-mlx/mlx-sys/metal/base/nvfp4_kv.metal`
- Modify: `crates/rumlx-mlx/mlx-sys/csrc/rumlx_primitives.{h,cpp}`, `crates/rumlx-mlx/src/primitives.rs`
- Modify: `crates/rumlx-mlx/src/nn/{moe.rs, cache.rs}`, `crates/rumlx-mlx/src/kernels/quant_kv.rs`
- Modify: `crates/rumlx-core/src/{discovery.rs, config.rs}`（前置最小 GGUF 目录/单文件识别与 `SsdStreamingRows` PLE 默认 SSD 策略）
- Modify: `crates/rumlx-cli/src/main.rs`（`worker` 兼容无 `config.json` GGUF 目录/单文件并新增 `--language-only` CLI 参数）
- Modify: `crates/rumlx-llm/src/qwen4/{model.rs, ple.rs, qsa.rs, vision.rs}`, `crates/rumlx-llm/src/{cache.rs, scheduler.rs, tokenizer.rs, config.rs, server.rs, speculative/coarse_head.rs}`
- Test: `crates/rumlx-llm/tests/qwen4_tests.rs`

**Interfaces:**
- Consumes: Task 3 融合 GDN（`a_is_neg_exp` + `GDN_TILED_HEADS`）、Task 5 `rumlx_core::gguf_meta` + `GgufArchive`、Task 6 GGUF 核。
- Produces:
  - `SsdPleRowCache`（237 MiB LRU，支持 safetensors 与 GGUF `IQ4_NL` 90 B/row 直接 `F_NOCACHE` `pread` + 16-head concat 解包）
  - `OffloadSwitchLinear`（同时支持 safetensors 与 GGUF 专家流读；强制按 `unique(routed_experts) <= slot_capacity` 分块 + 在途槽位同步保护 + 原路由顺序归并）
  - `KvQuantFormat::{Full, Affine4, Affine8, Nvfp4Gqa8, Nvfp4Gqa12}` + `QsaKvStorage::Nvfp4`（4.5 bpw：每 16 值 1B E4M3 scale + 8B E2M1，无全局 scale；独立 **GQA8 `16Q/2KV/256D`** 与 **GQA12 `24Q/2KV/256D`** 写/稀疏读/提交核），贯通 `config.rs` → `scheduler.rs` → `qsa.rs` → `cache.rs`（`compat_sig` 纳入 `kv_mode`、`GQA8/12` 与布局版本，Paged/SSD 块恢复按格式分发并拒绝跨格式错用）
  - 内存预算与默认策略解耦：`LlmWeightBreakdown::inspect_dir` 支持 `.gguf` + `mmproj` 真实字节核算；对 GGUF `SsdStreamingRows` PLE，在 `rumlx-core/src/config.rs` (`hardware_default_params`) 与 `rumlx-llm/src/config.rs` (`PleMode::Auto`) 均固定默认解析为 `ResolvedPleMode::Ssd`（`+237 MiB PleRowCache`，即使在 128 GB M5 Max 上也绝不强制覆写为 `in_ram`），同时保留 35B safetensors 的 GPU/RAM 常驻优先
  - `Qwen4Tokenizer::from_in_memory(tokenizers::Tokenizer)` + 修复 `HfCompat` 逐 token UTF-8 流式解码（改用累计序列差分/`DecodeStream`，根治多 token 切分中文/emoji 输出 `U+FFFD` 乱码）
  - `Qwen4Model::load_from_gguf(path, params)`（完整执行 GGUF `qwen4exp` 规范化：`[K,N,E]->[E,N,K]`、`ssm_a` 构造期直通、7 张量 `tiled->grouped` 逆置换 + `GDN_TILED_HEADS`、分离 BF16 `indexer.{q,k}_proj`、0-based `ple.layers=[1]` + `ple.eos_token_id=248044`、1-centered Norm、无内置 MTP 降级、`mmproj` 双帧 `v.patch_embd.weight{.1}` 拼接、`--language-only`、`idle_release_secs`）
  - `CoarseDraftHead::build` 对 `MaybeQuantizedLinear::Gguf` 显式返回 `None`。

- [ ] **Step 1: 编写失败单测（含 Review Focus #2、48/64 GB 预算模拟、NVFP4 缓存隔离、UTF-8 流式修复、GGUF 实盘 E2E）**

在 `crates/rumlx-llm/tests/qwen4_tests.rs` 新增：
- `test_offload_switch_linear_unique_expert_chunking_and_48_64gb_budget_simulation`（Review Focus #2）：设置 `slot_capacity = 12` 模拟 `M=16` 验证路由 `48` 个唯一专家分 4 块零槽位污染（误差 `< 1e-4`），并补齐 **48 GB 与 64 GB** 两档宿主预算模拟测试（对齐 D276）。
- `test_nvfp4_kv_cache_4_5bpw_gqa8_gqa12_paged_ssd_restore_and_sig_isolation`：分别验证 `16Q/2KV/256D` 与 `24Q/2KV/256D`（`kv_len=2560 > 2048`）读写与 BF16 参考误差 `< 3e-2`、精确 `4.5 bpw`、Paged/SSD 落盘恢复等价，以及 `Affine4` vs `Nvfp4Gqa8` vs `Nvfp4Gqa12` `compat_sig` 严格互斥拒绝。
- `test_hf_compat_streaming_utf8_cjk_emoji_and_coarse_head_disables_mdgg`：验证 `Qwen4Tokenizer::from_in_memory` 对多 token 切分的中文/emoji 流式解码无 `U+FFFD` 乱码，且 `CoarseDraftHead::build` 对 `MaybeQuantizedLinear::Gguf` 返回 `None`。
- `test_flash_next_gguf_memory_budget_exact_gib_ssd_ple_default_and_qwen4exp_normalization`：断言 128 GB 宿主下 `hardware_default_params` 与 `PleMode::Auto` 对 Flash-Next GGUF 均默认 `ResolvedPleMode::Ssd`（35B safetensors 保持常驻）、扣除 `26.822 GiB` PLE 后含 `mmproj`+`237 MiB` 缓存常驻基线为 `53.61 ± 0.5 GiB`、32K BF16 KV 准入 `≤58 GiB`、256K BF16 KV 计入 `6.00 GiB` KV、`ple.layers=[1]` 绑定 Layer 1。
- `#[ignore] test_qwen38_flash_next_gguf_real_e2e_under_58gib`：沿真实 `inspect_model_dir` + worker 入口加载 `/Volumes/DFBBDISK/ai/local/models/Qwen3.8-Flash-Next-Uncensored-GGUF`（32K ctx, BF16 KV），断言峰值 RSS `≤ 58 GiB`、输出连贯无乱码中英文回复；**先持有 `/api/trace/stream` SSE 订阅**验证 48 层与 512 专家计数非零，另行关闭订阅测解码吞吐。

- [ ] **Step 2: 运行非 ignored 测试确认失败**

Run: `cargo test -p rumlx-llm test_offload_switch_linear`
Expected: FAIL。

- [ ] **Step 3: 实现内存优化、NVFP4 KV 全链路、`HfCompat` 流式 UTF-8 修复与 Flash-Next GGUF Worker 入口**

严格按设计文档 §5.1–§5.2 实现全部规范化、缓存签名、SSD PLE 默认策略与 `--language-only` 参数贯通。

- [ ] **Step 4: 在 `mac-host` 验证单测与全仓编译**

Run: `cargo check --workspace --all-targets && cargo test -p rumlx-core -p rumlx-mlx -p rumlx-llm && cargo clippy -p rumlx-core -p rumlx-cli -p rumlx-mlx -p rumlx-llm --all-targets -- -D warnings`
Expected: PASS（0 警告）。

- [ ] **Step 5: 本地提交**

```bash
git add crates/rumlx-core crates/rumlx-cli crates/rumlx-mlx crates/rumlx-llm
git commit -m "feat(llm): add 237MiB SSD PLE cache, chunked OffloadSwitchLinear, 4.5bpw NVFP4 KV (GQA8/12), UTF-8 stream fix, and Qwen3.8-Flash-Next GGUF E2E"
```

---

### Task 8: `oQh v1`（Hadamard 旋转行/分组 + 分架构 Producer FWHT）与 `oQh v2`（FITQ 16×16 Trellis 7 码型 + `TrellisMoE`/`TrellisExperts` + 完整模型接入）

**Files:**
- Create: `crates/rumlx-mlx/mlx-sys/metal/base/{oqh_v1.metal, trellis_v2.metal}`
- Create: `crates/rumlx-mlx/mlx-sys/metal/nax_jit_src/trellis_nax.metal`
- Create: `crates/rumlx-mlx/src/kernels/{oqh.rs, trellis.rs}`, `crates/rumlx-mlx/src/oqh.rs`
- Modify: `crates/rumlx-mlx/mlx-sys/csrc/rumlx_primitives.{h,cpp}`, `crates/rumlx-mlx/src/{primitives.rs, quant.rs, nn/linear.rs, nn/moe.rs, kernels/moe.rs, lib.rs}`
- Modify: `crates/rumlx-llm/src/qwen4/{model.rs, mtp.rs, qsa.rs}`, `crates/rumlx-llm/src/speculative/coarse_head.rs`
- Test: `crates/rumlx-mlx/tests/oqh_trellis_tests.rs`, `crates/rumlx-llm/tests/qwen4_tests.rs`

**Interfaces:**
- Consumes: Task 1–2 的 `RumlxMetalPrimitive`、`m5_gather_qmm_nax`、Task 4 的 `CoarseDraftHead`、Task 6 的共用 `MaybeQuantizedLinear` 辅助方法。
- Produces:
  - `OqhLinear`（行缩放 `bits in {2,3,4,5,6,8}` + 分组仿射 `oqh_scales/oqh_biases GS128`）、`OqhSwitchLinear`
  - `OqhProducerFusion`：`_MEMO` 校验 `(input_id, block, signs_id)`、`oqh_norm` 跳过 `D % 256 != 0 || D > 8192` 及 Qwen4 4-stream `hc_norm`、`oqh_gnorm` 显式枚举 `GatedNormAct::{SiLU, Sigmoid}` + 一次性 `_HANDOFF`、`oqh_act` (`m0`/`m2`/`m3`)、FP32 自动 cast BF16/FP16
  - `TrellisCode::{T2, T2p5, T3, T3p5, T4, T5, T6}`（`W in {16,20,24,28,32,40,48}`, `rot_out=128`, 缩放 `1/sqrt(rot_in*128)` 不重复乘 unit, 运行时 `set_bytes` 参数 `(N,K,NE,TOPK)`）
  - `TrellisLinear`、`TrellisMoE`（含门控 shared_expert + SwiGLU）、`TrellisExperts`（支持无 shared_expert `Inkling2` `SiTU(4,25)` 与无门控 shared_expert `down.tq_rscale*2` 折叠 + `swiglu_limit` `DeepSeek-V4.1`；精确专家维：`gate_up` 共享 2D `tq_isign`、`down` 带 3D 专家轴 `tq_isign`；`rot_in = min(K & -K, 4096)`；覆盖 `switch_mlp`/`ffn.experts`/`mlp.experts`）
  - 载体无关权重探测接入 `qwen4/{model.rs, mtp.rs, qsa.rs}`：替换 `.weight` 硬探测为逻辑投影探测（支持 `.tq_words`/`.tq_scales`/`.tq_isign`/`.tq_rscale` 与 `gate_up_proj`），确保独立 `lm_head`、MoE 专家、共享专家与 Indexer 正确接入 `TrellisMoE`/`TrellisExperts`；更新 `CoarseDraftHead` 支持 `OqhV1` 旋转重打分并禁用 `OqhV2Trellis`。

- [ ] **Step 1: 编写失败数值精度与完整模型前向单测（含 Review Focus #4，严格 `< 1e-2` 精度门槛）**

在 `crates/rumlx-mlx/tests/oqh_trellis_tests.rs` 与 `crates/rumlx-llm/tests/qwen4_tests.rs` 新增：
- `test_oqh_v1_row_scale_group_affine_and_producer_sigmoid_vs_silu_isolation`（Review Focus #4）：覆盖 `bits in {2,3,4,5,6,8}` 行缩放、`bits=4/6` GS128 分组仿射、Qwen4 Sigmoid vs Qwen3.5 SiLU `oqh_gnorm` + `_HANDOFF`、`_MEMO` 符号不匹配拒绝复用、FP32 输入自动转型，与参考旋转反量化误差 **`< 1e-2`**。
- `test_oqh_v2_trellis_all_7_codes_linear_moe_and_trellis_experts_parity`：覆盖全部 7 种码型 `t2..t6`（`M=1, 4, 16, 64`）、`TrellisMoE`（shared 2D `gate_up.tq_isign` vs 3D `down.tq_isign`, `rot_in=4096`）与 `TrellisExperts`（`Inkling2` `SiTU` 无共享专家 & `DeepSeek-V4.1` 无门控共享折叠），全部码型相对误差严格 **`< 1e-2`**（对齐 D276）。
- `test_qwen4_synthetic_trellis_safetensors_full_forward_and_coarse_head_oqh_policy`（位于 `qwen4_tests.rs`）：构造合成 `oQh v2 Trellis` safetensors（含 `.tq_words` 独立 `lm_head`、`gate_up_proj` 专家、共享专家与 Indexer）跑通 `Qwen4Model` 完整加载与前向，并断言 `CoarseDraftHead` 对 `OqhV1` 启用旋转重打分、对 `OqhV2Trellis` 返回 `None`。

- [ ] **Step 2: 运行测试确认失败**

Run: `cargo test -p rumlx-mlx --test oqh_trellis_tests && cargo test -p rumlx-llm test_qwen4_synthetic_trellis`
Expected: FAIL。

- [ ] **Step 3: 实现 `oqh_v1.metal`、`trellis_v2.metal`、`trellis_nax.metal`、Rust 模块与 `qwen4` Trellis 权重加载接入**

对照 `3rd/omlx/omlx/oqh/{format,modules,runtime,trellis,writer}.py` 与 `3rd/omlx/omlx/custom_kernels/{oqh,trellis}/` 精确实现，保证 `trellis` 核无按层维度编译期 JIT 爆炸，并在 `qwen4/{model,mtp,qsa}.rs` 完成载体无关逻辑投影探测。

- [ ] **Step 4: 阶段 2 全仓单测 + Clippy + Mach-O 断言 + 双轨审计 + 实盘 `Qwen3.8-Flash-Next-GGUF` 验收**

1. Run:
```bash
cargo check --workspace --all-targets && \
cargo test --workspace && \
cargo clippy --workspace --all-targets -- -D warnings && \
cargo build --release && \
test "$(otool -l target/release/rumlx | awk '/LC_BUILD_VERSION/{f=1} f && /minos/{print $2; exit}')" = "15.0"
```
2. 派发 **Carbon（内置）+ Codex CLI Astra（外部）** 对阶段 2 全部改动执行只读致命问题终审并清零。
3. 串行运行实盘验收：`cargo test --release -p rumlx-llm --test qwen4_tests test_qwen38_flash_next_gguf_real_e2e_under_58gib -- --ignored --nocapture`（验收峰值 RSS `≤ 58 GiB`、连贯输出、SSE 订阅下 48L/512E 专家统计非零与独立无订阅解码吞吐）。

- [ ] **Step 5: 本地提交阶段 2**

```bash
git add crates/rumlx-mlx crates/rumlx-llm
git commit -m "feat(mlx): ship Phase 2 oQh v1/v2 Trellis kernels, Qwen4 Trellis loader, and verified Qwen3.8-Flash-Next GGUF E2E"
```

---

## 阶段 3：统一 `LlmModel` Trait + 发现升级 + 现代 7 组模型族与全量实盘验收

### Task 9: 发现器 v2（2 级目录/GGUF/草稿隔离/`oQh`/现代族枚举）、全仓架构预算与 `LlmModel: Send` Trait（含模板/停止词/解析器解耦）

**Files:**
- Modify: `crates/rumlx-core/src/{model_kind.rs, discovery.rs, config.rs}`, `crates/rumlx-core/tests/core_tests.rs`
- Modify: `crates/rumlx-ctl/src/supervisor.rs`（`fallback_architecture_budget` 补齐全部新 `ArchitectureId`）
- Modify: `crates/rumlx-cli/src/main.rs`（适配 2 级与单文件 GGUF `inspect_model_dir`）
- Create: `crates/rumlx-llm/src/traits.rs`, `crates/rumlx-llm/src/models/mod.rs`
- Modify: `crates/rumlx-llm/src/{scheduler.rs, server.rs, cache.rs, config.rs, tokenizer.rs, lib.rs, qwen4/model.rs}`
- Test: `crates/rumlx-core/tests/core_tests.rs`, `crates/rumlx-llm/tests/qwen4_tests.rs`

**Interfaces:**
- Consumes: Task 4 统一投机解码、Task 5 `rumlx_core::gguf_meta`（无反向依赖 `rumlx-mlx`）、`serde_json` 读取 `omlx_oqh` 元数据。
- Produces:
  - `ArchitectureId` 扩展：`Qwen4Moe`, `Qwen35`, `Inkling2Loop`, `InklingSmall`, `Glm4MoeHyV3`, `Gemma4`, `DeepSeekV41Flash`（老旧架构与超单机大尺寸标记拒绝诊断原因）；同步更新 `rumlx-core/src/config.rs` (`hardware_default_params`)、`rumlx-ctl/src/supervisor.rs` (`fallback_architecture_budget`) 与 `rumlx-llm/src/config.rs` (`LlmFactory::supports`)
  - `discover_models` 支持 2 级嵌套目录、单/分片 GGUF + `mmproj`、草稿辅助目录过滤（`*_mtp`/`*_assistant`/`dflash_config`/`DFlash2DraftModel`）、`text_config.model_type` 与量化元数据探测
  - `pub enum HiddenTapKind { PreMixer4Stream, NextLayerMix, AttnResVisit, PostFinalNorm }`
  - `pub trait LlmModel: Send`（因 `MlxArray` 仅实现 `Send`，与现行 `Mutex<Box<dyn LlmModel>>` + 专用 GPU executor 线程隔离完全对齐；重导出 `VerifyTree`）+ `ModelChatAdapter` 接口（`stop_token_ids()`、`image_pad_token_id()`、`encode_chat_prompt(...)`、`build_response_parser(...)`），彻底移除 `server.rs:316` 与 `scheduler.rs` 中的全部 Qwen4 硬编码 token ID（`248046`/`248044`/`248056`/`248069`）
  - `load_llm_model(entry, params)` 动态路由工厂（`Qwen4Model` 实现 `LlmModel`，零行为回归）。

- [ ] **Step 1: 编写失败发现、预算分派与 Trait 解耦单测**

在 `crates/rumlx-core/tests/core_tests.rs` 与 `crates/rumlx-llm/tests/qwen4_tests.rs` 新增：
- `test_discovery_v2_real_all_local_models_2level_gguf_and_drafter_filter`：扫描 `/Volumes/DFBBDISK/ai/local/models`，断言全部 4 个实盘 LLM（`Qwen4-35B-A3B-Uncensored-oQ6e-mtp`、`Qwen3.8-Flash-Next-Uncensored-GGUF`、`Inkling-2-Mini-Uncensored-MLX-oQ8`、`Hy-MT3-30B-A3B-abliterated-MLX` 指向二级子目录 `Hy-MT3-30B-A3B-abliterated-MLX-22GB`）+ 4 个非 LLM 模态均精确识别，且 `Qwen4-35B-A3B-DFlash2` 草稿子目录绝不作为独立模型列出；同时断言合成 `qwen2`/`qwen3`/`deepseek_v3`/`gemma3` 与巨型非 Flash `deepseek_v41` 被明确拒绝。
- `test_llm_model_trait_adapter_removes_hardcoded_qwen4_stops_and_thinking_deadlock`：验证非 Qwen4 模型的 `stop_token_ids`/`image_pad_token_id`/流式响应解析器不依赖 `248046`/`248069`，且 `LlmFactory::supports`、`hardware_default_params`、`fallback_architecture_budget` 覆盖全部 7 组现代架构。

- [ ] **Step 2: 运行测试确认失败**

Run: `cargo test -p rumlx-core test_discovery_v2`
Expected: FAIL。

- [ ] **Step 3: 升级 `discovery.rs`/`model_kind.rs`/`core/config.rs`/`ctl/supervisor.rs` 并落地 `LlmModel: Send` Trait 与协议解耦**

- [ ] **Step 4: 在 `mac-host` 运行全仓回归验证**

Run: `cargo check --workspace --all-targets && cargo test -p rumlx-core -p rumlx-ctl -p rumlx-cli -p rumlx-llm && cargo clippy -p rumlx-core -p rumlx-ctl -p rumlx-cli -p rumlx-llm --all-targets -- -D warnings`
Expected: PASS（0 警告，现有 `qwen4_tests` 全绿）。

- [ ] **Step 5: 本地提交**

```bash
git add crates/rumlx-core crates/rumlx-ctl crates/rumlx-cli crates/rumlx-llm
git commit -m "refactor(llm): introduce LlmModel: Send trait, chat/parser decoupling, discovery v2, and full architecture budgets"
```

---

### Task 10: 实现 `Inkling-2-Mini`（`inkling2_loop` + GGUF `inkling2` + 三格式混量 + 双向 DSpark + 视觉）与 `Inkling Small`

**Files:**
- Create: `crates/rumlx-mlx/mlx-sys/metal/base/inkling2_kernels.metal`
- Modify: `crates/rumlx-mlx/mlx-sys/csrc/rumlx_primitives.{h,cpp}`, `crates/rumlx-mlx/src/primitives.rs`
- Create: `crates/rumlx-llm/src/models/{inkling2.rs, inkling_small.rs}`
- Create: `crates/rumlx-llm/src/speculative/dspark.rs`
- Modify: `crates/rumlx-llm/src/{models/mod.rs, speculative/mod.rs, tokenizer.rs}`
- Test: `crates/rumlx-llm/tests/inkling2_tests.rs`

**Interfaces:**
- Consumes: Task 1 `QuantMode::{Nvfp4, Mxfp8}` + `global_scale`、Task 5–6 GGUF `GgufArchive`/`MdggLinear`、Task 8 `TrellisExperts`、Task 9 `LlmModel: Send` + `HiddenTapKind::{AttnResVisit, PostFinalNorm}` + `ModelChatAdapter`。
- Produces:
  - `Inkling2Model`（同时支持 Safetensors 与 GGUF `inkling2` 权重加载及张量映射；24 权重层循环 3 趟 = 48 visits，每 visit 独立滑窗/全注意缓存，后续 pass 从 prelude 重启 + 预打包 `loop_down`/`loop_gain_forget`/`loop_message.query`；Attention Residuals 每 6 层块；无 RoPE `sconv(k=4)` + `rel_extent=1024` 相对偏置 + sink logit；20 滑窗 6 合 1 `attn.in_proj` & 4 全局 4 合 1 `attn.q_proj` + `k_proj/v_proj` + `k_static/v_static`；逐层识别 `layers.0..19` `nvfp4` + `layers.20..23` `mxfp8` + `affine-8`；奇偶交错 `w13` + softcap 前 `global_scale / 2688.0`；**FP32 `sigmoid(logits) + router_bias` 选 Top-8，再取无偏 `sigmoid(logits)[inds]` 归一化 × `route_scale=8.0`**；`inkling2_vision`）
  - `Inkling2DSparkDrafter`（实盘 `mtp.safetensors`：独立 RoPE `θ=1e6`、最近 1023 上下文、独立 `k_proj_ctx/v_proj_ctx/k_norm_ctx`、4 路抽头精确区分前 3 路 **`AttnResVisit([5, 23, 41])`** 与第 4 路 **`PostFinalNorm(48)`** 经 `softmax(fuse_weight)` 融合、**块内双向注意**、RNN Markov head + `softcap=30.0` + `[200058..201024)` `-inf` 掩码）
  - `Inkling2ChatAdapter`（在 `tokenizer.rs` 注册实盘 `<|message_user|>`/`<|content_text|>`/`<|content_thinking|>`/`<|end_message|>`/`<|content_model_end_sampling|>` 模板、流式解析器、EOS `200006` 与图像占位符 `200054`）
  - `InklingSmallModel`（`inkling`/`inkling_mm_model` + 8-head MTP）。

- [ ] **Step 1: 编写失败单测（含 Review Focus #5、GGUF `inkling2` 映射、`InklingSmall` 合成验收与 `#[ignore]` 实盘 HTTP E2E）**

在 `crates/rumlx-llm/tests/inkling2_tests.rs` 新增：
- `test_inkling2_tri_format_router_bias_interleaved_w13_softcap_and_gguf_mapping`（Review Focus #5）：验证 `L0..19 NVFP4 (global_scale/2688.0 before softcap)` + `L20..23 MXFP8` + `w13` 偶奇拆分 + **加 `router_bias` 选 Top-8 后取无偏权重** + 3-pass 循环从 prelude 重启 + GGUF `inkling2` 键映射，与参考数值误差 `< 1e-2`。
- `test_inkling2_dspark_visit_vs_post_final_norm_bidirectional_mask_and_chat_template`（Review Focus #5）：验证 DSpark 独立 RoPE、双向块注意、前 3 路 `AttnResVisit([5,23,41])` 与第 4 路 `PostFinalNorm(48)` 抽头分离、`[200058..201024)` 严格 `-inf`、实盘 `Inkling-2-Mini` Chat 模板（EOS `200006` / Image `200054` / 无 `Thinking` 死锁），并校验实盘 `Inkling-2-Mini-Uncensored-MLX-oQ8/{config.json, model.safetensors.index.json, mtp.safetensors}` 全部键名与形状映射零缺失。
- `test_inkling_small_synthetic_forward_and_8head_mtp_parity`：合成权重验证 `InklingSmallModel` 主干前向与 8-head MTP 等价（补齐无本地实盘权重的验收闭环）。
- `#[ignore] test_inkling2_mini_real_e2e_with_dspark`：通过真实 HTTP `/v1/chat/completions` 运行 `Inkling-2-Mini-Uncensored-MLX-oQ8`（验证非空 `content` 与 EOS `200006` 停止、开启与关闭 DSpark 对比贪心一致性、**先持有 `/api/trace/stream` SSE 订阅**验证 48 visits 与 128 专家计数非零）。

- [ ] **Step 2: 运行非 ignored 测试确认失败**

Run: `cargo test -p rumlx-llm --test inkling2_tests`
Expected: FAIL。

- [ ] **Step 3: 实现 `inkling2_kernels.metal`、`inkling2.rs`、`dspark.rs`、`inkling_small.rs` 与 `Inkling2ChatAdapter`**

对照 `3rd/omlx/omlx/patches/inkling2/{model.py, loader.py, kernels.py, dspark.py, vision.py}` 与 `mlx_vlm_inkling_compat/` 精确实现。

- [ ] **Step 4: 在 `mac-host` 验证单测**

Run: `cargo test -p rumlx-mlx -p rumlx-llm --test inkling2_tests && cargo clippy -p rumlx-mlx -p rumlx-llm --all-targets -- -D warnings`
Expected: PASS（0 警告）。

- [ ] **Step 5: 本地提交**

```bash
git add crates/rumlx-mlx crates/rumlx-llm
git commit -m "feat(llm): add Inkling-2-Mini (looped no-RoPE, NVFP4+MXFP8, GGUF, bidirectional DSpark, chat adapter) and Inkling Small"
```

---

### Task 11: 实现 `Hy-MT3-30B-A3B`（`glm4_moe` / `hy_v3` 精确 `noaux_tc` 路由与双变体模板解析）

**Files:**
- Create: `crates/rumlx-llm/src/models/glm4_moe.rs`
- Modify: `crates/rumlx-llm/src/{models/mod.rs, tokenizer.rs}`
- Test: `crates/rumlx-llm/tests/hy_mt3_tests.rs`

**Interfaces:**
- Consumes: Task 2 矩阵核、Task 4 `ContextCopy`、Task 9 `LlmModel: Send` + `ModelChatAdapter` + 2 级发现。
- Produces:
  - `Glm4MoeModel`（兼容 `glm4_moe` 与原生 `hy_v3`：L0 稠密 + L1..47 MoE 128E/8A + 复数键 `shared_experts.*`、`use_qk_norm`、4/5/6/8-bit 混合 affine GS64、FP32 `orig = sigmoid(x @ gate.T)` + `orig + e_score_correction_bias` 仅选 Top-8 + **无偏 `orig[inds]` 归一化 × `routed_scaling_factor`**）
  - `HyV3ChatAdapter` & `HyV3ResponseParser`（经 `LlmModel` 挂入调度器与 HTTP 服务，按实盘 `tokenizer_config.json` 与 `chat_template.jinja` 动态选择无后缀 `<think>`/`</think>`/`<tool_sep>`/`<arg_key>` + EOS `120025` 或 `:opensource` 变体）。

- [ ] **Step 1: 编写失败单测（含 Review Focus #5 与 `#[ignore]` 实盘 `Hy-MT3` HTTP E2E）**

在 `crates/rumlx-llm/tests/hy_mt3_tests.rs` 新增：
- `test_hy_mt3_noaux_tc_unbiased_weights_and_unsuffixed_vs_opensource_parsers`（Review Focus #5）：验证 router 加 bias 仅改选路不污染聚合权重、实盘 `Hy-MT3-30B-A3B-abliterated-MLX-22GB` 全部 safetensors 键映射无遗漏、`HYTK=''` 无后缀与 `:opensource` 两种模板均通过 `ModelChatAdapter` 正确切分思考与工具调用且无 `Thinking` 死锁。
- `#[ignore] test_hy_mt3_30b_a3b_real_e2e`：通过真实 HTTP `/v1/chat/completions` 加载 `Hy-MT3-30B-A3B-abliterated-MLX`（二级子目录自动发现）验证非空中文/英文翻译与对话回复、EOS `120025` 正常停止，并**先持有 `/api/trace/stream` SSE 订阅**核验 48 层与 128 专家分布非零。

- [ ] **Step 2: 运行非 ignored 测试确认失败**

Run: `cargo test -p rumlx-llm --test hy_mt3_tests`
Expected: FAIL。

- [ ] **Step 3: 实现 `glm4_moe.rs` 与 `HyV3ChatAdapter` / `HyV3ResponseParser`**

对照 `3rd/omlx/omlx/patches/hy_v3/{hy_v3_model.py, hy_v3_tool_parser.py, __init__.py}` 精确实现。

- [ ] **Step 4: 在 `mac-host` 验证单测**

Run: `cargo test -p rumlx-llm --test hy_mt3_tests && cargo clippy -p rumlx-llm --all-targets -- -D warnings`
Expected: PASS（0 警告）。

- [ ] **Step 5: 本地提交**

```bash
git add crates/rumlx-llm
git commit -m "feat(llm): add Hy-MT3 / glm4_moe / hy_v3 engine with exact noaux_tc routing and dual template adapter"
```

---

### Task 12: 实现 `Qwen3.5/3.6/3.8`（含 `Qwen3-Next` `in_proj_qkvz`/`in_proj_ba` 拆分）与 `Gemma 4`（含 donor/无状态助手 KV 共享）

**Files:**
- Create: `crates/rumlx-mlx/mlx-sys/metal/base/gemma4_qwen35.metal`
- Modify: `crates/rumlx-mlx/mlx-sys/csrc/rumlx_primitives.{h,cpp}`, `crates/rumlx-mlx/src/primitives.rs`
- Create: `crates/rumlx-llm/src/models/{qwen35.rs, gemma4.rs}`
- Create: `crates/rumlx-llm/src/speculative/gemma4_assistant.rs`
- Modify: `crates/rumlx-llm/src/{models/mod.rs, speculative/mod.rs, tokenizer.rs}`
- Test: `crates/rumlx-llm/tests/qwen35_gemma4_tests.rs`

**Interfaces:**
- Consumes: Task 2–4 融合 GDN（SiLU 门控）与 Lightning MTP / DFlash2、Task 5–6 GGUF、Task 8 `oQh`、Task 9 `LlmModel: Send` + `ModelChatAdapter` + `HiddenTapKind::PostFinalNorm`。
- Produces:
  - `Qwen35Model`（支持 `qwen3_5`/`qwen3_5_moe`/`qwen3_next` + GGUF `qwen35`/`qwen35moe`：3:1 SiLU-GDN + `head_dim=256` SDPA + YaRN 1M + ModelOpt FP8/NVFP4 混合 + 嵌套 ViT + `qwen3_next` 按 key head 拆分 `in_proj_qkvz`/`in_proj_ba` + 对应模板/停止词适配器）
  - `Gemma4Model`（支持 `gemma4`/`gemma4_unified` 稠密与 26B-A4B MoE 128E/8A：主干 `num_kv_shared_layers` donor 映射、`gemma4_moe_decode` 融合路由与累加、视觉/音频编码器接口 + Gemma 4 模板/停止词适配器）+ `Gemma4AssistantDrafter`（无状态 4 层助手头、消费 `PostFinalNorm` hidden、查询位恒 `valid_len - 1`、拒绝后按逻辑时间裁尾旋转滑窗环）。

- [ ] **Step 1: 编写失败合成权重精确等价单测**

在 `crates/rumlx-llm/tests/qwen35_gemma4_tests.rs` 新增：
- `test_qwen35_dense_moe_and_qwen3_next_qkvz_ba_split_parity`：验证 `qwen3_5` 稠密、`qwen3_5_moe` 及 `qwen3_next`（`in_proj_qkvz`+`in_proj_ba` 按 key head 拆分）前向、模板适配与 Lightning MTP 回滚精确等价。
- `test_gemma4_donor_vs_non_donor_moe_fusion_and_stateless_assistant_logical_ring_rollback`：验证 `num_kv_shared_layers=0`（26B/31B）与 `>0`（E2B/E4B）分离、`gemma4_moe_decode` 与参考 bit 级一致、Gemma 4 模板/停止词、无状态助手头拒绝后旋转环按逻辑时间裁尾输出与单步解码一致。

- [ ] **Step 2: 运行测试确认失败**

Run: `cargo test -p rumlx-llm --test qwen35_gemma4_tests`
Expected: FAIL。

- [ ] **Step 3: 实现 `gemma4_qwen35.metal`、`qwen35.rs`、`gemma4.rs`、`gemma4_assistant.rs` 与各自 `ModelChatAdapter`**

对照 `3rd/omlx/omlx/patches/{qwen35_*, qwen38_modelopt_mixed.py, gemma4_*, mlx_vlm_mtp/gemma4_vlm_runtime.py}` 精确实现。

- [ ] **Step 4: 在 `mac-host` 验证**

Run: `cargo test -p rumlx-mlx -p rumlx-llm --test qwen35_gemma4_tests && cargo clippy -p rumlx-mlx -p rumlx-llm --all-targets -- -D warnings`
Expected: PASS（0 警告）。

- [ ] **Step 5: 本地提交**

```bash
git add crates/rumlx-mlx crates/rumlx-llm
git commit -m "feat(llm): add Qwen3.5/3.6/3.8 + Qwen3-Next and Gemma 4 (donor KV + stateless assistant MTP + chat adapters)"
```

---

### Task 13: 实现 `DeepSeek-V4.1 Flash`（仅限量化 Flash 单机尺寸：CSA2、mHC、独立 Engram SSD、双向 DSpark）

**Files:**
- Create: `crates/rumlx-llm/src/models/deepseek_v41.rs`
- Modify: `crates/rumlx-llm/src/{models/mod.rs, speculative/dspark.rs, config.rs, tokenizer.rs}`
- Test: `crates/rumlx-llm/tests/deepseek_v41_tests.rs`

**Interfaces:**
- Consumes: Task 2 核、Task 8 `oQh v1/v2` (`TrellisExperts`)、Task 9 `LlmModel: Send` + `ModelChatAdapter`、Task 10 双向 DSpark 底座。
- Produces:
  - `DeepSeekV41FlashModel`（准入层强制拦截超单机非 Flash 完整版；CSA2 压缩稀疏 MLA 含共享 `kv_source_layers`/`index_source_layers`、LoRA 分解 `o_groups`、`compress_rope_theta`+YaRN、可学习 `attn_sink [n_heads]`、`norm_eps=1e-20`、请求级保存/回滚未满 `ratio` 的 `(kv_rem, gate_rem)` 余数缓冲；单 pass mHC 保留配置 `hc_sinkhorn_iters`；`sqrtsoftplus` MoE + `swiglu_limit`；独立 **DeepSeek Engram**：`NFKC+NFD+去重音+小写+单空格 \ue000` 词表压缩 + `PCG64(10007*layer_id)` 奇乘数 + 全局不重复素数 + Rolling XOR + 图像边界 + 复用 SSD 字节流；双向 DSpark + DeepSeek-V4.1 模板/停止词适配器）。

- [ ] **Step 1: 编写失败合成权重单测（含 Engram 哈希精确对齐、CSA2 余数回滚与超大尺寸门禁）**

在 `crates/rumlx-llm/tests/deepseek_v41_tests.rs` 新增：
- `test_deepseek_v41_engram_pcg64_hash_csa2_rem_rollback_mhc_sinkhorn_and_flash_size_gate`：断言 Engram 哈希与 `3rd/omlx/omlx/patches/deepseek_v41/engram.py` 黄金向量 100% 比特一致、CSA2 `(kv_rem, gate_rem)` 投机回滚精确恢复、mHC 执行精确 `hc_sinkhorn_iters`、双向 DSpark 与模板适配器正确工作、且模拟非 Flash 巨型尺寸被准入层显式拒绝。

- [ ] **Step 2: 运行测试确认失败**

Run: `cargo test -p rumlx-llm --test deepseek_v41_tests`
Expected: FAIL。

- [ ] **Step 3: 实现 `deepseek_v41.rs` 并接入工厂、模板适配器与内存准入**

对照 `3rd/omlx/omlx/patches/deepseek_v41/{config.py, engram.py, language.py, hyper_connection.py, mtp.py, dspark.py}` 精确实现。

- [ ] **Step 4: 在 `mac-host` 验证**

Run: `cargo test -p rumlx-llm --test deepseek_v41_tests && cargo clippy -p rumlx-llm --all-targets -- -D warnings`
Expected: PASS（0 警告）。

- [ ] **Step 5: 本地提交**

```bash
git add crates/rumlx-llm
git commit -m "feat(llm): add DeepSeek-V4.1 Flash quantized engine (CSA2, mHC, PCG64 Engram SSD, DSpark, chat adapter, size gate)"
```

---

### Task 14: 阶段 3 终极双轨审计（Carbon + Astra）、全部 8 实盘模型/模态全量串行验收与 `env -i` 单二进制验证

**Files:**
- Modify: `README.md`（更新新增模型、GGUF、`oQh v1+v2` 与实测数据，仅限实测产出后）
- Test: 全仓单测 + 全部 8 实盘模型/模态串行验收 + 重定位单二进制 `env -i` 全量真实推理验证

**Interfaces:**
- Consumes: Task 1–13 全部产物。
- Produces: 经过终轮 Carbon + Astra 零致命缺陷审计与 M5 Max 全量实机基准核验的可交付单二进制 `target/release/rumlx`（Mach-O `minos == 15.0`）。

- [ ] **Step 1: 全仓单测、零警告 Clippy、Release 构建与 Mach-O `minos == 15.0` 断言**

Run on `mac-host`:
```bash
cargo test --workspace && \
cargo clippy --workspace --all-targets -- -D warnings && \
cargo build --release && \
test "$(otool -l target/release/rumlx | awk '/LC_BUILD_VERSION/{f=1} f && /minos/{print $2; exit}')" = "15.0"
```
Expected: PASS（0 失败，0 警告，产出可重定位单二进制 `target/release/rumlx`，`minos == 15.0`）。

- [ ] **Step 2: 终轮 Carbon（内置）+ Codex CLI Astra（外部）双轨只读致命审计与清零**

按用户铁律对阶段 3 及跨模块集成变更执行双轨只读审计，只修致命核心问题，修复后重跑 Step 1 确认 100% 通过并本地提交。

- [ ] **Step 3: 严格串行运行全部 4 个实盘大模型 + 原有 4 模态 `--ignored` 实机验收（绝不并发 GPU 大模型！）**

依次在 `mac-host` 以 `--release` 串行运行全部 8 项实盘测试：
1. `cargo test --release -p rumlx-llm --test qwen4_tests test_qwen4_real_model_e2e -- --ignored --nocapture`
2. `cargo test --release -p rumlx-llm --test qwen4_tests test_qwen4_real_dual_request_concurrent_mtp_and_prefix_cache -- --ignored --nocapture`
3. `cargo test --release -p rumlx-llm --test qwen4_tests test_qwen38_flash_next_gguf_real_e2e_under_58gib -- --ignored --nocapture`
4. `cargo test --release -p rumlx-llm --test inkling2_tests test_inkling2_mini_real_e2e_with_dspark -- --ignored --nocapture`
5. `cargo test --release -p rumlx-llm --test hy_mt3_tests test_hy_mt3_30b_a3b_real_e2e -- --ignored --nocapture`
6. `cargo test --release -p rumlx-image -- --ignored --nocapture`（实盘 `Qwen-Image-2.1-Turbo`）
7. `cargo test --release -p rumlx-tts -- --ignored --nocapture`（实盘 `fish-audio-drama-3-4bit`）与 `cargo test --release -p rumlx-asr -- --ignored --nocapture`（实盘 `cohere-transcribe-2.0-8bit`）
8. `cargo test --release -p rumlx-video -- --ignored --nocapture`（实盘 `FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree`）。

- [ ] **Step 4: 重定位单二进制 `env -i` 独立全量端到端验证与暖态吞吐基准（非 `--mock-workers`！）**

将 `target/release/rumlx` 拷贝至 `/tmp/rumlx-v2-verify/rumlx`，在 `env -i PATH=/usr/bin:/bin HOME=/tmp` 下依次验证：
- `rumlx doctor`（含 5 份嵌入式 metallib SHA-256 与 M5 NAX `ENABLED ✓`）
- `rumlx models --models-dir /Volumes/DFBBDISK/ai/local/models`（4 大模型 + 4 模态全部正确识别，零草稿误列）
- 启动 `:9000` 控制面**严格串行**依次拉起全部 **8 个真实模型/模态 worker**（4 个实盘 LLM `:9001` + 图像 `:9002` + TTS `:9003` + ASR `:9004` + 视频 `:9005`，严禁 `--mock-workers` 替代）：
  - 对每个模型先持有 `/api/trace/stream` SSE 订阅执行真实请求并验证 `/api/graph` 与 `/api/trace` 层/专家激活计数非零；
  - 对 4 个大模型另行关闭 SSE 订阅采集暖态 256-tok `tok/s`、TTFT 与峰值 RSS，对 4 个非 LLM 模态采集生成耗时与峰值 RSS；
  - 每次停机与最终 `SIGTERM` 后验证 **`0` 孤儿进程**并清理临时目录。

- [ ] **Step 5: 更新 `README.md` 实测数据、本地提交并向用户展示 `git push` 命令待审批**

```bash
git add README.md
git commit -m "docs: update README with v2.0 benchmarks, GGUF, oQh v1+v2, and modern LLM families"
```
