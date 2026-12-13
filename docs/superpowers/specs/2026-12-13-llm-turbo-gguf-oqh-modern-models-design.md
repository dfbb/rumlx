# `rumlx` 大模型极速化、原生 GGUF / `oQh v1+v2` 与现代模型族扩展架构设计（v2.1 — 双轨终审定稿版）

- **日期**：2026-12-13（v2.1：已全部闭环 Carbon 6 项 + Codex CLI Astra 15 项共 14 组去重致命审定问题）
- **目标仓库**：`https://github.com/dfbb/rumlx`（纯 Rust、零 Python、零 venv、零外部推理进程的单二进制 Apple Silicon 推理引擎）
- **上游底座锁定**：**MLX `v0.32.5`**（最新稳定标签 `cfc675e9`，上游 `ml-explore/mlx` 已核验无更高版本）+ 对齐 **`mlx-c v0.7.0` ABI**
- **参考基准**：`3rd/omlx`、`3rd/splash`（Apache-2.0）、实盘测试模型目录 `/Volumes/DFBBDISK/ai/local/models/`
- **验证宿主机**：Apple M5 Max（18 核 CPU / 40 核 GPU / Metal 4 NAX / 128 GB 统一内存 / `recommendedMaxWorkingSetSize = 107.52 GiB` / macOS 27.2.1），向下兼容 Apple M1–M6（macOS 15.0+）

---

## 1. 背景、意图与核心目标

### 1.1 现状诊断（基于 M5 Max 实测与源码级对比）

当前 `rumlx` 已完成 5 模态端到端闭环（`6d03d79`，185/185 单测通过），但在大语言模型（`:9001`）侧存在三项核心差距：

1. **解码吞吐未达硬件上限**：实盘 `Qwen4-35B-A3B-Uncensored-oQ6e-mtp` 暖态 MTP 为 `99.78 tok/s`、DFlash2 为 `86.89 tok/s`，显著低于 `3rd/omlx` 与 `3rd/splash`（35B-A3B 在 M3 Max / M5 Pro 上达 `175–210 tok/s`）。源码级对比已定位 8 项确切根因：
   - `QuantizedLinear` 无条件走 stock MLX `quantized_matmul`，缺失 `M=2..48` 投机验证专用核（`msg` 8-sg `lm_head`、`sg8` `128+q` 寄存器核、M5 `nax_skinny_qmm`、4 合 1 `row_exact_qmv`）。
   - MTP 草稿链每步扫描完整 248,320 词表 8-bit `lm_head`（~508 MB/步），缺 3-bit `CoarseDraftHead` 粗排 + Top-64 量化重打分与 60% 词表裁剪。
   - DFlash2 叠加 7 项降速：BF16 线性层未在加载期量化为 4-bit g64（4× 带宽）、无 `async_eval`/`predraft` 重叠导致每轮 2 次硬同步、`CandidateSelector` 退化为全词表 `argpartition` + ~84 次碎片 launch、每步全量 KV `concatenate`、无词表裁剪、未接 `ContextCopy`、默认 `cur_block=7` 对 MoE 导致单层路由专家数翻倍。
   - 30 层 GDN 验证/解码未融合 `conv_state + conv1d + SiLU + L2 norm + decay + recurrence + RmsNormGated`（每轮多出 ~360–450 次 launch）。
   - 10 层 QSA 缺失 4 合 1 投影融合、QK-Norm+MRoPE 融合与低开销 verify SDPA。
   - CPU 侧 PLE n-gram 哈希迫使 draft→verify 之间插入同步读回屏障，且 40 层主干缺少每隔数层的 `async_eval` 提前提交。
   - MoE verify 缺失 `M<=3` 内联 softmax+top-k 与 M5 NAX 跨行专家权重重用。
   - `scheduler.rs` 中 `!has_pending_draft` 门控导致 `ContextCopy` 在热 MTP 第 1 轮起永久失活，且窗口限制在 `2..8` 而非 `15`。
2. **缺失原生 GGUF 与 `oQh` 量化算子**：
   - 实盘 `Qwen3.8-Flash-Next-Uncensored-GGUF` 为 79.351 GiB（85,202,668,032 B）两片分片 GGUF + 0.845 GiB（907,543,008 B）`mmproj-BF16`，共 1,224 个主模型张量与 334 个视觉张量，架构为 `qwen4exp`（48 层、H=2560、512 专家选 10、HC=4、16K/48V GDN、24Q/2KV QSA），混合 11 种张量类型（`IQ3_XXS`/`IQ4_NL`/`Q6_K`/`Q8_0`/`Q4_K`/`IQ2_S`/`IQ3_S`/`Q5_K`/`F32`/`BF16`/`F16`），**不含内置 MTP 权重**；仅 `per_layer_token_embd.weight`（`IQ4_NL [160, 320001536]`，`90 B/row`）即占 **26.822 GiB（28.800 GB）**。
   - `oQh` 是 `3rd/omlx` 专有的 MLX safetensors 量化格式（v1：Hadamard 旋转行缩放/分组仿射；v2：FITQ 16×16 Trellis 网格编码），并非 GGUF 格式，需独立于 GGUF 建设原生算子。
3. **LLM 仅支持单一 Qwen4 架构**：`rumlx-llm` 与 `discovery.rs` 尚不支持实盘 `Inkling-2-Mini-Uncensored-MLX-oQ8`（`inkling2_loop` + `affine-8`/`nvfp4`/`mxfp8` 三格式混量 + `mtp.safetensors` DSpark）、`Hy-MT3-30B-A3B-abliterated-MLX`（二级目录 `Hy-MT3-30B-A3B-abliterated-MLX-22GB/`、`glm4_moe`/`hy_v3`）、以及现代单机主流族（`Qwen3.5/3.6/3.8`/`Qwen3-Next`、`Gemma 4`、`DeepSeek-V4.1 Flash`、`Inkling Small`）。

### 1.2 目标、非目标与硬约束

**核心目标**：
- **单二进制零依赖**：保持纯 Rust 单可执行文件，零 Python、零外部 `splash`/`llama.cpp` 子进程、零终端用户 Xcode 依赖；Metal 核按规则预编译为嵌入式 `metallib`（对 Xcode Metal 4.0 离线 AIR 存在 bug 的单数 `execution_simdgroup` 寄存器核，沿用 `rumlx-metal` 已验证的内嵌源码启动期 `newLibraryWithSource:` 缓存预热机制）。
- **LLM 速度突破**：在 Apple M5 Max 上，实盘 `Qwen4-35B-A3B-Uncensored-oQ6e-mtp` 暖态解码冲刺 **140–190+ tok/s**（较当前 `99.78 tok/s` 显著提速），且 **DFlash2 显著快于或持平 MTP**（彻底消除倒挂）；支持 Lightning MTP 多请求连续批处理共享验证。
- **GGUF + 极限内存优化**：零反量化膨胀运行实盘 79.351 GiB `Qwen3.8-Flash-Next-Uncensored-GGUF`（+ 0.845 GiB `mmproj`），通过 `F_NOCACHE` 流式重排 + 237 MiB SSD PLE 行缓存（立省 26.822 GiB）+ 可选弹性 MoE SSD 卸载 + BF16/INT8/NVFP4 KV 缓存，在 128 GB M5 Max 上 **32K BF16 KV 或 256K INT8 KV 配置下总峰值内存 ≤58 GiB**（满 256K BF16 KV 约 62–65 GiB，仍远低于 96.77 GiB Metal 90% 门禁；48–64 GB Mac 经弹性 MoE 卸载亦可运行）。
- **`oQh v1 + v2` 全量算子**：完整支持 `oQh v1`（行缩放 + GS128 分组旋转 + 分架构 producer 融合 FWHT）与 `oQh v2`（FITQ 16×16 Trellis 7 码型 `t2..t6`、`TrellisLinear` + `TrellisMoE` + `TrellisExperts`）。
- **7 组现代单机模型族全覆盖**：通过统一 `LlmModel` trait 与共享积木支持 `Qwen4`/`Qwen3.8-Flash-Next`、`Qwen3.5/3.6/3.8`/`Qwen3-Next`、`Inkling-2-Mini`/`Inkling Small`、`Hy-MT3`/`glm4_moe`/`hy_v3`、`Gemma 4`、`DeepSeek-V4.1 Flash`（量化版），并保持第 1 档轻量零同步 `/api/graph` + `/api/trace` 层激活与专家统计。

**明确非目标（Out of Scope）**：
- 不移植 `Qwen2`、普通 `Qwen3`、`DeepSeek-V3`、`Gemma 3`、`Llama 1/2/3`、`Mistral`、`Phi` 等旧模型。
- 不支持超单机大尺寸模型（非 Flash 完整版 DeepSeek-V4.1、Muse-Spark 816B 等）及多机 Tensor Parallel 集群。
- 不新增 Embedding / Reranker / Decision (`/v1/systemone`) 服务模态。
- 不调用私有 `AppleNeuralEngine.framework`（坚持纯公开 Metal / Metal 4 + MLX API）。

---

## 2. 架构方案对比与最终选型

| 方案 | 核心架构 | 核心优势 | 核心权衡 |
| :--- | :--- | :--- | :--- |
| **方案一（已选定）** | **统一 MLX v0.32.5 底座 + 5 载体权重抽象 + 嵌入式原生 Metal 4 NAX 原语** | 每组模型仅写 **1 份** Rust 前向，通吃 Safetensors / `NVFP4` / `MXFP8` / `oQh v1+v2` / GGUF；100% 复用 Paged/SSD Prefix Cache 与调度器；风险与审计成本最低 | 受 MLX 图封装轻微开销影响，GGUF 极限约达 `splash` 单图上限的 85–95% |
| 方案二 | MLX 跑 Safetensors/`oQh` + `rumlx-metal` 独立原生 `CommandGraph` 跑 GGUF | GGUF 路径可逼近 `splash` 100% 延迟极限 | `qwen4exp`/`qwen3_5`/`inkling2` 全部前向/缓存/调度器需双写两套，研发与审计成本翻倍 |
| 方案三 | 放弃 MLX LLM，全量纯 Metal 4 `CommandGraph` 重写 | 理论延迟天花板最高 | 推翻现有已验证成果，7 组异构模型 + `oQh` 全手写 Metal 周期长 3–4× |

**选型理由**：选定 **方案一**。实盘 `Qwen3.8-Flash-Next-Uncensored-GGUF` 底层即 `qwen4exp`，将 GGUF `MDGG0001` 与 `oQh v1/v2` 作为一等权重载体接入 `rumlx-mlx` 后，全部 7 组现代模型共享一套前向、缓存、投机解码与内存治理引擎。

---

## 3. 总体系统架构与 `mlx-sys` v0.32.5 底层契约

### 3.1 分层架构图

```mermaid
flowchart TD
    CTL["rumlx-ctl (:9000) / rumlx-core Discovery v2\n(2-level scan + GGUF + oQh + drafter filter)"]
    SRV["rumlx-llm Server (:9001)\nOpenAI Chat + Tool Calls + Vision + /api/graph & /api/trace"]
    SCH["Unified Continuous-Batching Scheduler\nLightning MTP | DFlash2 Turbo (Linear + Optional VerifyTree) | DSpark | Gemma4 Asst | ContextCopy-15"]
    CACHE["Unified Prefix & State Cache\nBlockPagedPrefixCache + PagedSsdCacheStore + HybridRecurrentSidecar + BF16/INT8/NVFP4(4.5bpw) KV"]
    FAM["LlmModel Trait (7 Modern Families)\nQwen4/Flash-Next | Qwen3.5-3.8/Next | Inkling2/Small | Hy-MT3(glm4_moe/hy_v3) | Gemma4 | DeepSeek-V4.1-Flash"]
    CARRIER["Multi-Carrier Linear / MoE / Embedding\nDense | Affine/MXFP4/NVFP4/MXFP8 | oQh v1 | oQh v2 Trellis | GGUF MDGG0001+Small/Row | SSD Offload (PLE/Engram/MoE)"]
    PRIM["mlx-sys (MLX v0.32.5 + mlx-c v0.7.0 ABI + IOKit) + C++ Custom Primitives"]
    BASE["rumlx_mlx_base.metallib (macOS 15.0+, M1-M6)\nmsg / sg8 / row_exact_qmv / oqh / trellis / gguf_sgmatrix / gdn+qsa+selector fused"]
    NAX["rumlx_mlx_nax.metallib (Metal 4.0 execution_simdgroups<N>) + Embedded Source JIT Cache (execution_simdgroup)\nnax_skinny_qmm / m5_gather_qmm_nax / oq_a8_nax / gguf_staged_nax / moe_gguf_nax"]

    CTL --> SRV --> SCH --> FAM
    SCH --> CACHE
    FAM --> CARRIER --> PRIM
    PRIM --> BASE
    PRIM --> NAX
```

### 3.2 MLX `v0.32.5` 升级、`mlx-c` ABI 适配与 NAX 双轨编译契约（关键前置）

1. **升级 MLX至 `v0.32.5` 与 `mlx-c` ABI 同步**：
   - 将 `crates/rumlx-mlx/mlx-sys/csrc/mlx-c/CMakeLists.txt` 中 MLX `GIT_TAG` 升级至上游最新标签 **`v0.32.5`**（`cfc675e9`）。
   - 同步升级/补齐 `mlx-c`（对齐 `v0.7.0` C++ 调用签名）以解决两处破坏性 API 变更与一处新增系统框架：
     - `mlx/c/fast.{h,cpp}`：`scaled_dot_product_attention` 在 `scale` 后显式补入 `int window_size = -1`（以及为滑窗核暴露可选 `window_size` 接口），在 `StreamOrDevice` 前补入 `bool force_fused = false`（声明与实现同步更新）。
     - `mlx/c/ops.{h,cpp}`：核实 MLX `v0.32.5` 真实签名——仅 `mlx::core::quantize`、`mlx::core::dequantize` 与 `mlx::core::gather_qmm` 接受可空 `std::optional<array> global_scale`（且仅用于 `nvfp4`，`mxfp8` 固定传 `std::nullopt`），`mlx::core::quantized_matmul` 无 `global_scale` 参数；在 C/Rust FFI 保留旧调用入口并新增 `*_with_global_scale` 变体，`QuantizedLinear` 的 `nvfp4` 输出缩放在 Rust 包装层施加（`gather_qmm` 走原生参数不重复缩放）。
     - `crates/rumlx-mlx/mlx-sys/build.rs`：新增链接 **`println!("cargo:rustc-link-lib=framework=IOKit")`**（满足 MLX v0.32.5 `mlx/backend/metal/device.cpp` 新增的 IOKit 依赖）。
2. **macOS 15.0 通用兼容与 M5/M6 NAX 编译门禁解耦**：
   - **关键约束**：上游 MLX `v0.32.5` 存在两道门禁——顶层 `CMakeLists.txt:222-230` 在 `CMAKE_OSX_DEPLOYMENT_TARGET=15.0` 下探测 `__METAL_VERSION__` 仅得 `320`，而 `mlx/backend/metal/CMakeLists.txt:89-116`（及关 JIT 时的 `kernels/CMakeLists.txt:167-195`）同时要求 `DEPLOYMENT_TARGET >= 26.2` 且 `MLX_METAL_VERSION >= 400`，否则强制定义 `MLX_METAL_NO_NAX`，导致原生 `mlx::core::metal::is_nax_available()` 恒返回 `false`。
   - **解决契约**：
     - 在 Cargo 层统一设置 `MACOSX_DEPLOYMENT_TARGET = 15.0`（保留 `libclang_rt.osx.a` 链接以支持 `__builtin_available(macOS 26.2, *)`），在 `csrc/mlx-c/CMakeLists.txt` 的 `FetchContent_Declare(mlx ...)` 通过 `PATCH_COMMAND` 在 `FetchContent_MakeAvailable(mlx)` 求值前施加幂等补丁：普通 Metal 保持 15.0，新增独立的 Metal 4.0 编译器探针控制 NAX 编译门禁，运行时由 `__builtin_available(macOS 26.2, *)` 与 `MTLDevice::supportsFamily(MTLGPUFamilyApple10)` 门控，并在单测与发布二进制显式断言 M5 Max 上 `is_nax_available() == true` 且 Mach-O `LC_BUILD_VERSION` `minos = 15.0`。
     - **完全独立的宿主 NAX 探测**：自定义 NAX 算子分发**不依赖 MLX 内部宏**，统一走 `rumlx-metal` 已验证的直接 Metal/OS 运行时探测（`has_metal4_nax()`），确保 M1–M4 安全走 `base`、M5/M6 100% 启用 NAX。
3. **双 `metallib` + 内嵌源码预热（规避 Xcode Metal 4.0 AIR Bug）**：
   - **`rumlx_mlx_base.metallib`**（`-std=metal3.2 -mmacosx-version-min=15.0`，M1–M6）：离线编译全部非 NAX 自定义核（`msg`、`sg8`、`row_exact_qmv`、`oqh` v1、`trellis` v2 基础核、`gguf_repack`/`gguf_column`/`gguf_sgmatrix`、`gdn_step_fused`、`qsa_prep_qk_mrope`/`qsa_verify_sdpa`、`dflash_select_kernel`/`dflash_block_attn`、`moe_router_fused`、`ple_gpu_hash_gather`）。其中 `trellis` 核的 `(N, K, NE, TOPK)` 全部参数化为运行时 `set_bytes` 常量（仅按 7 种码型 + `rot_in` 少量分桶，杜绝按层形状 JIT 爆炸）。
   - **`rumlx_mlx_nax.metallib`**（`-std=metal4.0 -mmacosx-version-min=26.2`，M5/M6）：离线编译所有使用复数 **`execution_simdgroups<N>`**（threadgroup/device `tensor_inline`，对齐 `3rd/splash` `gguf_linear.metal`）的 Metal 4 NAX 核（`gguf_staged_nax`、`moe_gguf_nax` 等）。
   - **单数 `execution_simdgroup` 寄存器级 NAX 核**（`nax_skinny_qmm`、`m5_gather_qmm_nax`、`oq_a8_nax`、`trellis_gemm_nax`）：为规避 Xcode 离线 `.air -> .metallib` lowering bug 并动态适配 M5/M6 `FragmentLayout`，沿用 `rumlx-metal` 已验证模式——以纯 Rust 内嵌 Metal 4.0 源码，在 M5/M6 启动期经 `FragmentLayout` 探针 + `newLibraryWithSource:` 一次性编译并按二进制哈希缓存。
   - `rumlx doctor` 校验并打印 `mlx.metallib`、`rumlx_mlx_base.metallib`、`rumlx_mlx_nax.metallib` 及现有 `rumlx_{base,nax}.metallib` 的大小与 SHA-256。
4. **C++ `mlx::core::Primitive` 精确真实 API 与 50 MiB Flush 防护（`csrc/rumlx_primitives.{h,cpp}`）**：
   - 严格使用 MLX v0.32.5 真实导出 C++ 接口：
     - 命令编码：`auto& enc = mlx::core::metal::get_command_encoder(stream());`
     - 临时缓冲生命周期：`enc.add_temporary(tmp);`（严禁就地改写非 donated 输入）
     - 库加载：启动期沿用现有 SHA-256 原子解压机制将两份嵌入式 `.metallib` 解压至缓存目录，调用 `d.get_library(lib_name, cache_dir)` 与 `d.get_kernel(kernel_name, lib)`（`get_library` 仅接受磁盘目录路径，无内存重载）。
     - `Primitive` 虚方法：覆盖 `eval_cpu`（显式报错或 CPU 回退）、`eval_gpu`、`name`、`output_shapes`、`is_equivalent`（支持进入 `mlx_compile`）；多输出通过 `array::make_arrays` 创建；纯推理无需覆盖 `jvp`/`vjp`/`vmap`（复用 MLX v0.32.5 默认实现）。
   - **50 MiB Command Buffer Flush 规避**：因 MLX `device.cpp` 按输入数组的 `a.data_size()`（元素总数）计入自动提交阈值，大权重表（256/512 专家 MoE、248K 词表等）**绝不使用全表绑定加字节偏移**，必须传入与原分配共享首地址但 `data_size()` 真正缩小至 `>= 8` 元素的连续零拷贝视图（`make_one_expert_view`），同时由外层强持有原大数组防止提前释放。

---

## 4. 模块一：LLM 速度极限优化与投机解码重构（阶段 1）

### 4.1 统一验证形态与 M5 NAX 矩阵算子（根治瓶颈 #1）

在 `rumlx-mlx` 引入线程局部 `QmmDispatchMode`（`Normal` / `VerifyFast` / `VerifyRowExact`），仅在投机验证前向窗口内武装，所有 `QuantizedLinear` / `MoeLayer` 按 `(M, N, K, bits, group_size, has_nax)` 自动分发：

- **大词表 `lm_head` 专用 `msg` 核**：`N >= 16384`、`M in 2..=8`（4/5/6/8-bit affine），8-simdgroup 无屏障列块归约（对齐 `3rd/omlx/omlx/patches/qwen35_verify_qmm.py`，M=4 提速 `2.6–3.3×`）。
- **窄批 `M=4..=8` 寄存器 `sg8` 核（`128+q` 技巧）**：2–6 bit affine、`N >= 1024`，每 lane 寄存器直接构造 BF16 `128+q` `simdgroup_matrix` 操作数，零 threadgroup tile 反量化；含 `vk_group_sg8`（多投影单 launch）与 `vk_swiglu_sg8`（稠密 MLP 单 launch）。
- **M5 NAX 窄批张量核 `nax_skinny_qmm`**：M5/M6 上 `M in 9..=48`、4/5/6/8-bit GS64、`N >= 1024`，权重只读一次供全部验证行共享。
- **分组多投影单 Launch 核 `row_exact_qmv`（`grouped_forward`）**：将同一输入 `x` 的多路线性投影（QSA `q/k/v/index_qk` 4 路、GDN `qkv/z/a/b` 4 路、MLP `gate/up` 2 路）合为 **1 次 Metal launch**，只读 1 次激活且保证多行累加顺序与 `M=1` 逐位一致（支撑 `VerifyRowExact`）。
- **M5 NAX 分段 MoE `m5_gather_qmm_nax` + 白名单 `oq_a8_nax` Prefill**：
  - Prefill 与 `M >= 4` MoE 验证采用单专家分段 tile（`BM in {64, 96, 128}`）+ 融合 `SwiGLU` epilogue + 零拷贝 `row_map`（消除 `[T*k, 1, K]` 激活排序拷贝），支持 `K % 64 != 0` 尾块安全。
  - 长 Prefill（`M >= 128`）按格式白名单启用 `oq_a8_nax`（Dense：`AF4G64`/`AF5G64`/`AF8G64`/`Q8_0`；MoE：`AF4G64`/`AF5G64`），其余量化格式保持 BF16/FP16 解包计算路径。
- **MoE 窄步融合（`M <= 3`）**：将 `softmax + top-k` 内联进 `gate+up` 首 launch（40 层省 40 次 launch/cycle），同时保留独立路由接口以兼容 Inkling/Hy-MT3/DeepSeek-V4.1 的非 softmax 路由。

### 4.2 30/36 层 GDN、10/12 层 QSA 融合核、层间 `async_eval` 与 16-Head GPU PLE

- **GDN 单 Launch 融合步（`gdn_step_fused`）**：融合 `conv_state concat + depthwise conv1d + SiLU + QKV split + L2 norm + beta/decay + deferred replay + GDN recurrence + RmsNormGated` 为单个 Metal launch，并支持：
  - `a_is_neg_exp` 开关（safetensors 传 `A_log` 算 `-exp(A_log)`；GGUF `ssm_a` 已是 `-exp(A_log)` 全负数，**直通不重复取 `-exp`**）；
  - `GDN_TILED_HEADS` 运行时输出头重排标志（用于 GGUF `qwen4exp` 48 个 V-head 的 `[3, 16]` tiled 顺序，使输出与不可零反量化重排列的 `IQ3_XXS` `ssm_out.weight` 精确对齐）；
  - 架构门控开关（Qwen4 为 **Sigmoid** 门控，Qwen3.5/3.6/3.8 为 **SiLU** 门控）。
- **QSA 融合核**：支持融合 `index_qk_proj` 与分离 `indexer.{q_proj,k_proj}`（GGUF），4 合 1 投影 + 单核 `qsa_prep_qk_mrope`（QK-Norm + MRoPE + KV 写入）+ 无拷贝 `qsa_verify_sdpa`（与已有 2-Pass 直接索引稀疏量化 KV SDPA 统一）。
- **主干层间分段 `async_eval`**：每 `8` 层插入轻量 `async_eval`，让 Metal GPU 在 CPU 编码后半段层时提前启动执行。
- **16-Head GPU Resident PLE（精确修正！）**：
  - 实盘 Qwen4-35B 与 Flash-Next 均为 `ngram_size = 3, heads_per_ngram = 8`，实际为 **`(ngram_size - 1) * heads_per_ngram = 16` 个哈希头**。
  - 常驻 PLE 时，单核 `ple_gpu_hash_gather` 直接在 GPU 上基于权重/KV 内置的 `layer_multipliers`、`head_offsets[16]`、`head_vocab_sizes[16]` 与 **PLE 专属 `ple.eos_token_id`**（如 Flash-Next 为 `248044`，区别于 tokenizer EOS `248046`）计算全部 16 头索引并**分别查表拼接（concat）**成 `16 × 128 = 2048`（35B）或 `16 × 160 = 2560`（Flash-Next）（绝非 8-head 求和！），彻底消除 draft→verify 的 CPU 同步读回屏障。
  - **常驻优先策略**：仅当全常驻权重超出宿主可用预算时（`force_ssd_offload`）才自动切换 SSD PLE；在 128 GB M5 Max 上，35B 实盘 `16.69 GiB` PLE 默认保持全常驻，确保提速验收 100% 命中 GPU 无同步路径。

### 4.3 统一投机解码框架：Lightning MTP + DFlash2 Turbo + DSpark + Gemma4 Asst + ContextCopy-15

1. **Lightning MTP（多请求连续批处理 + 量化感知 `CoarseDraftHead`）**：
   - **多请求共享验证与独立回滚**：兼容连续批中多条请求共享主干线性投影验证，但每条请求（UID）保有独立 `QsaIndexer`/KV 长度/接受步长/回滚快照；带旋转滑窗缓存的架构（`Inkling2`、`Gemma4`）在投机解码时限 `B=1` 或为每请求维护独立逻辑时间环指针，严禁对批旋转环做错位截断。
   - **多载体安全 `CoarseDraftHead`**：
     - 加载期将主模型 `lm_head` 分块反量化后量化一份 3-bit `group_size = 128` 粗排副本（~195 MiB），**仅对 `Dense`、`Affine`、`oQh v1` `lm_head` 启用**；**对 `oQh v2 (Trellis)`（含 `rot_out = 128` 输出轴旋转不可单行切片）与 `MDGG0001`（64 行交错 tile，除非后续另建专用 `mdgg_indexed_gemv`）自动禁用**。
     - Top-64 精确重打分严格按原载体分发：`Dense` 走 `_dense_rescore`；**`Affine`（实盘 8-bit GS64 `U32[248320,512]` + `scales/biases`）逐请求收集全部 3 张量对应 64 行并执行原 bits/GS 量化点积**（绝不送入 `_dense_rescore`，且不跨请求混用 Top-64）；`oQh v1` 先对激活施加输入旋转再点积乘 `rscale[ids]`；随机投机保存 Top-64 候选归一化后的稀疏提议分布供拒绝/残差采样使用。
   - **实测 `tok/ms` `BatchPolicy` + `ParkMemory` + `Prompt Priming`**。
2. **DFlash2 Turbo（根治全部 7 项缺陷，明确线性主线 + 严格树验证契约）**：
   - **加载期安全 4-bit 量化白名单**：**仅量化维度整除 `GS=64` 的 `Linear` 层**；**严禁量化** `candidate_selector.{predecessor,successor}_codebook`（保持 BF16 `[248320, 256]`）、3D `attention_conv`/`mlp_conv` 与 Norm 权重。
   - **60% `DraftVocabulary` 裁剪 + 全局 ID 映射**：对 Qwen 248,320 词表在草稿阶段仅打分前 148,288 + 尾 320 行；命中子集时在 `CandidateSelector` 查表、链式前驱更新与稀疏提议分布构造前，**先将局部 ID 映射回全局原始 token ID**（落出子集自动回退全词表）。
   - **融合单 Launch `CandidateSelector` + 原地环缓存 `block_attention` + 异步 `predraft` 流水**：替换 84-launch 碎片选择与每步全量 KV `concatenate`；验证后先发射下轮 `predraft` `async_eval` 再做 SSE 解码推流。
   - **验证模式清晰分界**：
     - **阶段 1 默认主线（单链线性块验证，对齐 `3rd/omlx`）**：因果 Qwen4 DFlash2 默认块上限收窄为 `4`（由实测代价 `DraftDepthController` 动态调节），结合 15-token `ContextCopy` 与上述全部核，无分支状态污染风险，优先把单链解码推上 150–190+ tok/s。
     - **可选 8→16 行树形验证（`VerifyTree` 完整契约，阶段 1 尾 / 阶段 2 扩展）**：仅当全链路实现 `VerifyTree { parent, depth, ancestors, valid_rows }` 后方可开启——MRoPE 按 `base + depth[r]` 编码、`qsa_verify_sdpa` 消费 32-bit `ancestors` 掩码屏蔽同块兄弟、GDN `conv1d (K=4)` 沿 `parent` 回溯 3 代、PLE 3-gram 与 **`dilation=3, K=4` 膨胀卷积 `ple_conv1d`** 沿树祖先链回溯 `3, 6, 9` 步、verify 期间禁止将兄弟分支写入 `compress_ratio=4` QSA Indexer 压缩块、接受非连续路径（如 `[0, 1, 5, 11]`）后执行路径 gather 压实再提交 KV / Indexer / GDN / PLE / drafter taps。
3. **DSpark 双向块草稿器（独立于因果 DFlash2）**：
   - 与 DFlash2 仅共享底层环缓存与 `predraft` 框架，**独立实现双向块内自注意、独立 RoPE、抽头混合与提交协议**（不复用因果 mask）：
     - `Inkling-2-Mini`（实盘 `mtp.safetensors`）：3 层含独立 **RoPE（`θ=1e6`）** + 独立 `k_proj_ctx/v_proj_ctx/k_norm_ctx` + 最近 `1023` 上下文 + 4 个 visit 抽头 `[5, 23, 41, 48]` 经 `softmax(fuse_weight)` 混合 + 块内**双向**注意 + RNN Markov head（`markov_w1`, `rnn_proj`, `hidden_out` 折叠后加 `softcap=30.0` 并对 `[200058..201024)` 尾词表掩码 `-inf`）。
     - `DeepSeek-V4.1-Flash`：同样走块内**双向**注意，草稿 KV 不写入已提交上下文环。
4. **Gemma 4 无状态 KV 共享助手头**：不持有独立 KV cache，查询位置恒为 `valid_len - 1`，消费 **`final_norm` 之后**的 hidden，直接读取主干最后滑窗与全注意暂存 KV，拒绝后对按**逻辑时间排列**的旋转环先裁尾。
5. **修复并增强 `ContextCopy-15`**：将 `ContextCopy` 检查提前至下轮草稿预发射之前（彻底修复 `!has_pending_draft` 门控 bug），支持 16 行验证的目标模型在全中后自动扩窗至 `MAX_COPY = 15`，同时覆盖 Lightning MTP 与 DFlash2。

---

## 5. 模块二：原生 GGUF、极限内存优化与 `oQh v1+v2` 算子（阶段 2）

### 5.1 纯 Rust 原生 GGUF 加载、`MDGG0001` 五类分流与 `qwen4exp` 规范化

1. **GGUF v2/v3 解析与内存 Tokenizer 构造（`crates/rumlx-mlx/src/gguf.rs`）**：
   - 支持单文件 `.gguf`、分片 `*-0000K-of-0000N.gguf`、`VARIANT/` 子目录与 `mmproj-*.gguf`（`bf16 > f16 > f32`）；跳过 `imatrix` 与非目标 `mtp-*`。
   - 扫描阶段跳过 250K 词表字符串数组实现毫秒级发现；加载时从 GGUF `tokenizer.ggml.*` 直接在内存中构造 `tokenizers::Tokenizer`（`qwen35`/`qwen4`/`inkling2` BPE profile）。
2. **`F_NOCACHE` 32 MiB 流式加载 + 5 类张量精确分流（修复 `QUANT_TILE_ROWS=64` 与 `F32` 冲突）**：
   - 全程使用 `fcntl(fd, F_NOCACHE, 1)` 多线程分块读取（总 staging ≤ **32 MiB**），避免 macOS UBC 缓存第二份 79 GiB 权重副本。
   - 按张量几何与类型精确分流（**绝不对全部张量盲目套用 `MDGG0001`**）：
     1. **常规 `N % 64 == 0` 量化投影与 MoE 专家**（`IQ3_XXS`/`IQ4_NL`/`IQ4_XS`/`IQ3_S`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`IQ1_S`/`IQ1_M`/`Q2_K`..`Q6_K`/`Q8_0`/`Q4_0/1`/`Q5_0/1`/`MXFP4`/`NVFP4`/`BF16`/`F16`，不含 `F32`）：GPU `gguf_repack` 无损重排为 `MDGG0001` 三平面（`plane0`/`plane1`/`meta`）；16-bit 专家若无损匹配 `MXFP8` 则自动转存 `MXFP8`。
     2. **`N < 64` 小量化投影**：如实盘 `hc_{attn,ffn}_inject.weight`（`Q6_K, N=4`）加载期反量化为 `F32 [4, 10240]`；`ssm_{alpha,beta}.weight`（`IQ3_XXS, N=48`）合并 `96 -> 128` 行补齐或反量化为原生 BF16。
     3. **原生浮点权重**：`ffn_gate_inp*`（`F32`）、`indexer.{q,k}_proj`（`BF16`）、视觉塔 `mmproj`（`BF16/F32`，如 `N=4304`）直走原生浮点投影，不进 `MDGG0001`。
     4. **词嵌入 `token_embd.weight`（实盘 `IQ3_S`）**：保留 GGML 原生行布局供 token gather 实时解包，绝不重排为 64 行交错 tile。
     5. **SSD 大表 `per_layer_token_embd.weight`（实盘 `IQ4_NL [160, 320001536]`）**：保持磁盘原始分片行，由 237 MiB `PleRowCache` 按需 `pread` + 行解包。
3. **GGUF `qwen4exp` 专用权重规范化步骤（实盘 1,224 + 334 张量零误差闭环）**：
   - GGUF 张量维序 `[K, N, E]` 规范映射为逻辑 `[E, N, K]`；
   - `blk.*.ssm_a` 标记 `a_is_neg_exp = true`（直通不取 `-exp`）；
   - 7 个 GDN 输入张量（`attn_qkv` V 段、`attn_gate`、`ssm_{beta,alpha}`、`ssm_conv1d` V 段、`ssm_a`、`ssm_dt.bias`）加载期执行 `tiled -> grouped` 逆置换 `src = (h % 3) * 16 + h / 3`，并在 GDN 核开启 `GDN_TILED_HEADS` 匹配未重排列的 `IQ3_XXS` `ssm_out.weight`；
   - 支持分离 `indexer.q_proj` + `indexer.k_proj`（加载期按 Q 后 K 合并或双路直算）；
   - 识别 GGUF `qwen4exp.ple.layers = [1]` 为 **0-based**（绑定至 Layer 1，绝不减 1），读取 GGUF KV 16-head 哈希参数与 `ple.eos_token_id = 248044`；
   - 自动检测 1-centered Norm，无 MTP 张量时静默降级无内置 MTP；
   - `mmproj` 将 `v.patch_embd.weight` 与 `v.patch_embd.weight.1` 拼接为双时间帧 3D patch 卷积适配现有 Qwen3-VL 视觉塔。
4. **GGUF 实时计算核**：`M=1..2` 走 `gguf_column`；`M=3..8` 或 M1–M4 走 `gguf_sgmatrix`；M5/M6 `M>=4` 走 `gguf_staged_nax`（`execution_simdgroups<N>` + `matmul2d`，仅格式白名单启用 INT8 Prefill，`IQ3_XXS`/`IQ4_NL` 保持 BF16/FP16 解包）与 `moe_gguf_nax`。

### 5.2 精确内存核算与五层压缩治理

1. **实盘 `Qwen3.8-Flash-Next-Uncensored-GGUF` 精确内存账本（单位全统一为 GiB）**：
   - 磁盘总计：主模型两片 `79.351 GiB`（85.203 GB）+ `mmproj` `0.845 GiB`（0.908 GB）= **`80.196 GiB`**。
   - SSD 卸载 PLE 表：`per_layer_token_embd.weight`（`[160, 320001536]`, `IQ4_NL 90 B/row`）= **`26.822 GiB`**（28.800 GB）。
   - 扣除 PLE 并计入 `mmproj` + `237 MiB` `PleRowCache` 后常驻权重基线 ≈ **`53.61 GiB`**（不含重排对齐开销 ~0.5–1.0 GiB）。
   - KV + Indexer + GDN + 工作区：
     - **32K 上下文 BF16 KV**（12L × 2KV × 256D）：KV `0.75 GiB` + Indexer `0.02 GiB` + GDN/工作区 ~`2.0 GiB` → 总峰值 **≈ 56.5–57.5 GiB（≤58 GiB）**。
     - **256K 上下文 INT8 KV**：KV `~3.2 GiB` + Indexer `0.19 GiB` + GDN/工作区 ~`1.5 GiB` → 总峰值 **≈ 58–59 GiB**（开 `--language-only` 省 `0.85 GiB` 后 **≤58 GiB**）。
     - **256K 上下文 BF16 KV**：KV `6.00 GiB` + Indexer `0.19 GiB` + GDN/工作区 → 总峰值 **≈ 62–65 GiB**（仍在 128 GB M5 Max `96.77 GiB` Metal 90% 上限内安全运行）。
2. **弹性 MoE 专家 SSD 按需卸载（`OffloadSwitchLinear` — 唯一专家分块 + 在途槽位保护）**：
   - 适用于 48/64 GB Mac 跑 `Qwen3.8-Flash-Next` 或 24/36 GB Mac 跑 `Qwen4-35B-A3B`。
   - **关键安全契约**：物理槽位池容量 `slot_capacity` 不限于单 token `top_k`；对任意 Prefill / 16 行 Verify 批（Flash-Next 最多 160 个唯一专家），按**唯一路由专家集合 `<= slot_capacity`** 自动拆分为多个子块顺序执行，维护 `logical_expert -> physical_slot` 映射表与**在途槽位锁/GPU 同步屏障**（严禁在未执行完的 MLX 惰性图释放前覆盖槽位），最后按原路由顺序归并输出。
3. **KV 与循环状态压缩（明确 4.5 bpw 与 GQA8 / GQA12 隔离）**：
   - 支持 `BF16`、`INT8`（非对称 RHT 2-Pass 直接索引稀疏核）及 **NVFP4（真实 `4.5 bpw`：每 16 元素 1B E4M3 scale + 8B E2M1，无全局 scale）**。
   - **GQA 隔离**：Qwen4-35B 使用 `16Q/2KV/256D`（GQA8）NVFP4 核；Flash-Next（`24Q/2KV/256D`，GQA12）需使用独立编写并经数值验证的 **GQA12 NVFP4 写/稀疏读/提交核**与独立缓存签名（未验证前 Flash-Next 默认走 `BF16`/`INT8`）。
4. **`--language-only` 视觉跳过** & **可选空闲权重释放（`idle_release_secs`）**。

### 5.3 `oQh v1 + v2` 完整原生量化算子体系

1. **`oQh v1`（`config["omlx_oqh"]["version"] == 1`，Hadamard 旋转量化）**：
   - 支持行缩放子模式（`bits in {2,3,4,5,6,8}`, `.weight` + `.rscale` + `.oqh_signs`）与分组仿射旋转子模式（`bits >= 4`, `.weight` + `.oqh_scales` + `.oqh_biases` + `.oqh_signs`, `group_size=128`）。
   - **严格 Producer 融合与门控边界**：
     - `oqh_norm_{fp16,bf16}` 仅对 `D % 256 == 0 && D <= 8192` 的标准单流 `RMSNorm` 启用，**自动跳过 Qwen4 4-stream `hc_norm`**（Qwen4 仅启用 MoE `gate|up` `_pair` 融合）；输出 `(rotated, plain)`，通过 `_MEMO` 强匹配 `(input_id, block, signs_id)` 复用 `rotated` 并保持 `plain` 原语义给未旋转消费者。
     - `oqh_gnorm_{fp16,bf16}` 严格区分 **Qwen3.5 SiLU 门控（`n * z * sigmoid(z)`）** 与 **Qwen4 Sigmoid 门控（`n * sigmoid(z)`）**，因下游 reshape 通过一次性消费的 `_HANDOFF` 交接给 `out_proj`（不满足条件时独立旋转，绝不误乘 `z`）。
     - `oqh_act_*_k{128,256}_m{0,2,3}[_s]` 融合 SwiGLU / clamped SwiGLU / 纯旋转 + FWHT。
     - FP32 激活（如 DeepSeek-V4.1）入核前统一转型为 BF16/FP16。
   - 解码走原生 `oqh_qmv_*[_pair]_r{1,4,8}` / `oqh_gather_qmv_*_s{1,0}[_pair]`；Prefill 经 `bits <= 5` 折入或 `bits >= 6` `unit_view`+后乘 `rscale` 自动走 MLX / M5 NAX。
2. **`oQh v2`（`config["omlx_oqh"]["version"] == 2`，FITQ 16×16 Trellis 网格编码）**：
   - 完整 7 码型：`t2`(W=16)、`t2p5`(W=20)、`t3`(W=24)、`t3p5`(W=28)、`t4`(W=32)、`t5`(W=40)、`t6`(W=48)，`rot_out = 128`，行缩放严格乘 `1 / sqrt(rot_in * 128)`（码型 unit 已折入 `.tq_rscale`，绝不重复乘）。
   - **完整双 MoE 模块与专家维契约**：
     - **`TrellisMoE`**：用于含门控 `shared_expert` + `SwiGLU` 的架构（Qwen3.5/Qwen4）；
     - **`TrellisExperts`**：用于无共享专家的 **`Inkling-2-Mini`**（支持 `SiTU(4.0, 25.0)` 激活）以及无门控共享专家（`down.tq_rscale * 2` 折叠 + `swiglu_limit`）的 **`DeepSeek-V4.1`**。
     - 精确模块路径覆盖 `switch_mlp`、`ffn.experts`、`mlp.experts`；精确专家维广播规则：**routed `gate_up_proj` 的 `tq_isign` 为共享 2D，`down_proj` 的 `tq_isign` 带 3D 专家轴**（`tq_words`/`tq_rscale`/`tq_osign` 均带专家轴）；MoE 输入旋转块 **`rot_in = min(K & -K, 4096)`**（上限 `4096`，非 `256`）。

---

## 6. 模块三：7 组现代模型族与统一 `LlmModel` 架构（阶段 3）

### 6.1 统一 `LlmModel` Trait 与发现升级

1. **`rumlx-core/src/discovery.rs` 升级**：
   - 支持 **2 级嵌套目录扫描**（修复实盘 `Hy-MT3-30B-A3B-abliterated-MLX/Hy-MT3-30B-A3B-abliterated-MLX-22GB/`）；
   - 支持单文件/分片 GGUF + `mmproj` 关联 + `imatrix`/`mtp-*` 忽略；
   - 严格过滤草稿/辅助模型目录（`*_mtp`、`*_assistant`、`dflash_config`、`DFlash2DraftModel`），仅作为对应主模型的草稿候选；
   - 解析顶层与 `text_config.model_type`、`omlx_oqh`（v1/v2）、`quantization`/`quantization_config`（逐层识别 `affine`/`mxfp4`/`nvfp4`/`mxfp8`）与 GGUF 张量分布；
   - 明确拒绝老旧架构（Qwen2/普通 Qwen3/DeepSeek-V3/Gemma 3 等）及超单机大尺寸非 Flash 模型并给出清晰原因。
2. **`LlmModel` Trait & `HiddenTap` 显式枚举（`crates/rumlx-llm/src/traits.rs`）**：
   - `HiddenTapKind` 显式区分 4 种抽头语义：`PreMixer4Stream`（Qwen4 MTP）、`NextLayerMix`（Qwen4/Qwen3.5 DFlash2）、`AttnResVisit`（Inkling-2 DSpark `[5,23,41]` + `PostFinalNorm` `48`）、`PostFinalNorm`（Gemma 4 助手头 / 标准头）。
   - 所有 7 组模型复用统一 HTTP 服务、连续批处理调度、BlockPaged + SSD Prefix Cache、取消隔离与零同步 `/api/graph` + `/api/trace`。

### 6.2 7 组现代单机模型精确规格与特例闭环

1. **`qwen4_moe` / `qwen4_exp` / GGUF `qwen4exp`**（实盘 `Qwen4-35B-A3B-oQ6e-mtp` & `Qwen3.8-Flash-Next-GGUF`）：40L/48L、GDN+QSA、HC=4、256E/512E MoE、16-head PLE（Resident/SSD 237 MiB）、Qwen3-VL 视觉塔（含 GGUF 双帧 `v.patch_embd.weight{.1}`）；支持 Lightning MTP、DFlash2 Turbo、`ContextCopy-15`。
2. **`qwen3_5` / `qwen3_5_moe` / `qwen3_next` / GGUF `qwen35`, `qwen35moe`**（Qwen3.5/3.6/3.8 27B/35B/122B 量化版）：3:1 GDN（SiLU 门控）+ FullAttn（`head_dim=256` SDPA）、YaRN 1M、ModelOpt FP8/NVFP4 混合加载、嵌套 ViT；**为 `qwen3_next` 单独实现 `in_proj_qkvz` + `in_proj_ba` 按 key head 分组拆分转换**后再复用 GDN。
3. **`inkling2_loop` / `inkling2` / GGUF `inkling2`**（实盘 `Inkling-2-Mini-Uncensored-MLX-oQ8` + `mtp.safetensors`）：
   - **三格式混量**：`layers.0..19` 专家为 **`nvfp4`（gs=16, `[128]` F32 `global_scale`）**，**`layers.20..23` 专家为 `mxfp8`（bits=8, gs=32, 无 `global_scale`）**，其余层 `affine-8bit GS64`，逐权重解析；
   - **交错 `w13` 与缩放时机**：`w13`（2304 行）按奇偶行 `[gate0, up0, ...]` 拆分，`nvfp4` 乘数 **`global_scale[idx] / (6.0 * 448.0)` 在 `tanh(gate/4)*4` / `tanh(up/25)*25` softcap 之前施加且只乘一次**；
   - **专属路由**：FP32 `sigmoid` + 加 bias 选 Top-8 + **无偏分数归一化 × `route_scale = 8.0`**；
   - **无 RoPE 主干 + 循环层 + 实盘预融合键**：24 权重层循环 3 趟（48 visits，后续 pass 从 prelude 输出重启，跨 pass 经预打包 `loop_down`/`loop_gain_forget`/`loop_message.query` 交互）；Attention Residuals（每 6 层块）；20 滑窗层 6 合 1 `attn.in_proj` + `sconv` (`k=4`) + `rel_extent=1024` 相对偏置 + sink logit；4 全局层 4 合 1 `attn.q_proj` + 动态卷积 `k_proj/v_proj` + `k_static/v_static` + 独立 `{q,k,v}_input_norm`；
   - **实盘 `mtp.safetensors` DSpark**（独立 RoPE `θ=1e6`、双向块注意、最近 1023 上下文、4-visit `fuse_weight` 抽头、RNN Markov head + `softcap=30.0` + `[200058..201024)` `-inf` 掩码）+ `inkling2_vision`。
4. **`inkling` / `inkling_mm_model`**（Inkling Small VLM）：与 `inkling2` 共享视觉与处理器，精简非循环主干 + 8 头 MTP。
5. **`glm4_moe` / `hy_v3`**（实盘 `Hy-MT3-30B-A3B-abliterated-MLX/Hy-MT3-30B-A3B-abliterated-MLX-22GB/`）：
   - 48L（L0 稠密 + L1..47 MoE 128E/8A + 复数键名 `shared_experts.*`）、`use_qk_norm`、混合 4/5/6/8-bit affine GS64；
   - **精确 `noaux_tc` 路由**：FP32 下计算 `orig = sigmoid(x @ gate.T)`，用 `orig + e_score_correction_bias` **仅作 Top-8 选路**，聚合权重取**未加 bias 的 `orig[inds]`** 归一化再乘 `routed_scaling_factor = 2.826`；
   - **模板与思考/工具解析**：动态按实盘 `tokenizer_config.json` 与 `chat_template.jinja` 自动选择**无后缀**（实盘 `HYTK=''`：`<think>`/`</think>`、`<tool_calls><tool_call>NAME<tool_sep>\n<arg_key>...`、EOS `120025=<eos:6124c78e>`）或 `:opensource` 变体。
6. **`gemma4` / `gemma4_unified`**（Gemma 4 最新版：E2B/E4B/31B 稠密 & 26B-A4B MoE 128E/8A）：
   - 区分主干 `num_kv_shared_layers` donor 共享（26B/31B 为 `0`，E2B/E4B > `0`）与无状态 `gemma4_assistant` 助手头 KV 共享（消费 `final_norm` 后 hidden、查询位恒 `valid_len - 1`、旋转环按逻辑时间裁尾）；
   - 融合 MoE top-k 路由与累加核（`gemma4_moe_decode`）+ 可选视觉/音频编码器。
7. **`deepseek_v41`（仅限 Flash 量化版，非 Flash 超大尺寸在准入层显式拒绝）**：
   - **CSA2 压缩稀疏 MLA**：滑窗 + 压缩 KV + 共享 `kv_source_layers`/`index_source_layers` + LoRA 分解 `o_groups` + `compress_rope_theta`/YaRN + 可学习 `attn_sink [n_heads]` + `norm_eps = 1e-20`；请求级 Cache 跨步保存并回滚 `Compressor` 未满 `ratio` 的 `(kv_rem, gate_rem)` 余数缓冲；
   - **单 pass mHC**（保留配置 `hc_sinkhorn_iters` 迭代）+ `sqrtsoftplus` MoE（含 `swiglu_limit`）+ 双向 DSpark；
   - **独立 DeepSeek Engram（绝不复用 Qwen4 SplitMix64）**：与 SSD 字节流设施解耦，独立实现 `NFKC+NFD+去重音+小写+单空格 \ue000 保护` 词表压缩映射、`PCG64(10007 * layer_id)` 奇乘数、全局不重复素数表、Rolling XOR 哈希与图像边界处理。

---

## 7. 分阶段实施路线与实机验收标准

严格按 3 个顺序阶段实施，**每阶段必须先完成全仓单测 + `0` clippy 警告 + Carbon & Codex CLI Astra 双轨致命问题审计并清零，再执行 M5 Max 实机速度验收**：

1. **阶段 1：MLX `v0.32.5` 升级 + 双 `metallib` C++ 原语桥 + LLM 极速化**
   - 升级 `mlx-sys` 至 MLX `v0.32.5` + `mlx-c` ABI（SDPA/`global_scale`/`IOKit`）+ macOS 15 基座与 NAX 门禁解耦；落地 `rumlx_mlx_{base,nax}.metallib` 与 `execution_simdgroup` 内嵌源码预热 + C++ `Primitive` 桥接。
   - 落地 `msg`/`sg8`/`nax_skinny_qmm`/`row_exact_qmv`/`m5_gather_qmm_nax`/`oq_a8_nax`、融合 GDN/QSA、层间 `async_eval`、16-head GPU Resident PLE、Lightning MTP（连续批共享验证 + 多载体安全 `CoarseDraftHead` + `BatchPolicy`）、DFlash2 Turbo（仅量化 Linear + 60% 词表全局映射 + 融合 Selector + 原地环缓存 + `predraft`）、修复并扩窗 `ContextCopy-15`（可选按完整 `VerifyTree` 契约扩展树验证）。
   - **阶段 1 实机门槛**：M5 Max 上实盘 `Qwen4-35B-A3B-oQ6e-mtp` 暖态 256-tok 解码显著超越 `99.78 tok/s`（目标 MTP `≥140 tok/s`，DFlash2 `≥150 tok/s` 且不倒挂），贪心输出与单步解码一致，连续双请求批处理与前缀缓存零回归，Mach-O `minos=15.0` 且 `is_nax_available()==true`。
2. **阶段 2：纯 Rust 原生 GGUF + 极限内存优化 + `oQh v1 & v2` 全量算子**
   - 落地 GGUF v2/v3 分片解析 + 内存 `Tokenizer` + `F_NOCACHE` 32 MiB 流式重排 + 5 类张量分流 + `qwen4exp` 规范化 + 实时 GGUF 核（`column`/`sgmatrix`/`staged_nax`/`moe_gguf_nax`）。
   - 落地 237 MiB SSD `PleRowCache`（`IQ4_NL` 16-head 直读）+ 唯一专家分块 `OffloadSwitchLinear` + 4.5 bpw NVFP4 KV（含独立 GQA8/GQA12 核与缓存隔离）+ `--language-only`。
   - 落地 `oQh v1`（行/分组旋转 + Sigmoid/SiLU 分架构 producer FWHT + `_MEMO`/`_HANDOFF`）与 `oQh v2`（7 码型 `t2..t6`、`TrellisLinear` + `TrellisMoE` + `TrellisExperts` + `rot_in <= 4096`）。
   - **阶段 2 实机门槛**：实盘 79.351 GiB `Qwen3.8-Flash-Next-Uncensored-GGUF`（+ `mmproj`）零 Python 启动推理，**32K BF16 KV 或 256K INT8 KV 配置下峰值内存 ≤58 GiB**，多轮连贯输出且高解码吞吐；48/64 GB 预算模拟下 `OffloadSwitchLinear` 稳定无槽位冲突；`oQh v1/v2` 全部码型与参考反量化数值误差 `< 1e-2`。
3. **阶段 3：现代 7 组模型族接入 + 发现升级 + 全量双轨终审与实机验收**
   - 重构 `rumlx-llm` 为 `LlmModel` trait + `HiddenTapKind`；升级 `discovery.rs`（2 级目录、GGUF、草稿过滤、`oQh`/`NVFP4`/`MXFP8` 识别）。
   - 接入 `Inkling-2-Mini`（三格式专家 + 交错 `w13` + 48-visit 循环 + `mtp.safetensors` 双向 DSpark + 视觉）+ `Inkling Small`、`Hy-MT3-30B-A3B`（`glm4_moe`/`hy_v3` 精确 `noaux_tc` + 无后缀/`:opensource` 解析）、`Qwen3.5/3.6/3.8` + `Qwen3-Next`、`Gemma 4`（donor KV + 无状态助手）、`DeepSeek-V4.1 Flash`（CSA2 + mHC + 独立 Engram + DSpark + 单机门禁）。
   - **阶段 3 实机门槛**：全部 **4 个本地实盘大模型**（`Qwen4-35B-A3B-oQ6e-mtp`、`Qwen3.8-Flash-Next-GGUF`、`Inkling-2-Mini-MLX-oQ8`、`Hy-MT3-30B-A3B-MLX`）+ 原有 4 模态（Image/TTS/ASR/Video）在单二进制 `env -i` 隔离环境下全部通过实机推理、`/api/graph` & `/api/trace` 核验与 `0` 孤儿进程检查；无本地权重的新架构通过严格对齐 `3rd/omlx` 数值的合成权重测试与双轨终审。

---

## 8. 留待实施计划与构建器细化的工程决策

- 各 Metal 核的具体 threadgroup tile 尺寸与 `WaveLaw` 阈值（按 M5 Max 实机微基准调优，保留 M1–M4 安全分支）。
- `rumlx-llm` 内部各模型族优先作为 `crates/rumlx-llm/src/models/` 子模块组织，以控制编译链接时间。
- `CoarseDraftHead` 与 `DFlash2` 加载期 4-bit 量化结果的可选 `<data_dir>/quant_cache` 磁盘缓存（按源权重文件 `len+mtime+sha256` 校验失效）。
