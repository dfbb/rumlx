# rumlx 全参考推理项目优化技术与推理步骤代码级对标审计报告

> 审计日期：2026-12-13  
> 审计基线：commit `6c9ed53`（已完成首轮 Carbon + Astra 19 项致命问题修复，110/110 单测通过，0 Clippy 警告）  
> 对标参考仓：`3rd/omlx`、`3rd/OminiX-MLX`、`3rd/mflux`、`3rd/mlx-audio`、`3rd/h3metal`、`/Volumes/DFBBDISK/ai/local/inf/h3-metal`、`3rd/mmh3`

本报告基于逐行源码实读，总结 `rumlx` 在 **LLM (`rumlx-llm` + `rumlx-mlx`)**、**Image (`rumlx-image`)**、**TTS & ASR & Audio-IO (`rumlx-tts` + `rumlx-asr` + `rumlx-audio-io`)**、**Video (`rumlx-video` + `rumlx-metal`)** 四大子系统上相对各参考项目的所有具体实现差异、缺失优化技术与缺失推理步骤，并作为后续全量优化补齐波次的直接实施依据。

---

# 第一部分：LLM（`rumlx-llm` + `rumlx-mlx` vs `3rd/omlx` & `3rd/OminiX-MLX`）

已完成 `crates/rumlx-llm/` 与 `crates/rumlx-mlx/` 对标 `3rd/omlx/` 与 `3rd/OminiX-MLX/` 的全维度只读深度性能优化审计（严禁改文件，所有路径、行号、符号与数值参数均已逐行核验）。

## 基准现状总览

`rumlx` 架构演进自 `OminiX-MLX/qwen4-*` 且在多处已超越 `OminiX-MLX`：
- 底层 `mlx-sys` 已绑定 **MLX v0.32.0** 并开启 Metal JIT 与 Metal 4 NAX 编译（`crates/rumlx-mlx/mlx-sys/csrc/mlx-c/CMakeLists.txt:38`, `build.rs:53-74,173-179`），**不存在** `OminiX-MLX/OPTIMIZATION_DETAILS.md:33-125` 的历史 v0.29.1 `<128` token SDPA 性能断崖。
- 已具备 1 个自定义 Metal 核 `deltanet_step.metal`（含 `RUMLX_DELTA_WRITE_TRACE`）、Qwen4 5 组状态 MTP 事务回滚、`QuantizedKvCache` 与内存级 `PrefixCachePool`。

但对照 `3rd/omlx/` 的全栈生产优化（及 `OminiX-MLX` 局部协议/算子细节），`rumlx` 全仓库仅有 **1 个**自定义 Metal 核、`is_nax_available()`（`metallib.rs:168`）零处消费、`mlx_compile` 零封装、调度器为单锁 `B=1` 串行。以下按 **P0（14 项）/ P1（13 项）/ P2（9 项）** 汇总全部代码级差异：

---

## P0（显著速度瓶颈 / 缺失关键优化 / 显存与稳定性阻塞，预期提速 >=15% 或大幅降显存）

### P0-1. [维度1] MoE Decode/Verify 极致融合与 1-Expert View 规避 50MB Command Buffer 强制提交
- **参考源码**：
  - `3rd/omlx/omlx/patches/qwen35_moe_router.py:72-200,445-620`（`omlx_router_softmax_row`/`omlx_router_topk`/`router_gemv`/`_COMBINE_SOURCE`）
  - `3rd/omlx/omlx/patches/qwen35_moe_gate_up.py:115-198`（`_fuse_one`）& `moe_gate_up_fusion.py:103-123`
  - `3rd/omlx/omlx/patches/qwen35_moe_routed_decode.py:69-76,109-133,361-657`（2-Launch 融合 `shared+routed gate_up+SwiGLU` 与 `down+combine+shared_gate`）
  - `3rd/omlx/omlx/patches/moe_verify_gather.py:1-200`（专家序分组 verify QMV，支持 2/3/4/5/6/8-bit GS32/64/128）
- **rumlx 现状**：`crates/rumlx-mlx/src/nn/moe.rs:42-47,196-227,321-387`（`MoeLayer::forward_with_indices`/`SwitchGlu::forward`/`SharedMlp::forward`）拆分执行 router FP32 matmul -> `neg` -> `argpartition` -> `slice` -> `take_along_axis` -> `softmax` -> 两次独立 `gather_qmm`（未融合 `gate_up_proj`）-> 非融合 `silu*up` -> `down_proj` -> FP32 加权和 -> `SharedMlp` 3 次独立 linear + `shared_expert_gate` + `sigmoid/mul/add`，共 15+ 串行 launch，且直接绑定整块 256-expert 数组。
- **缺失算法与改造方案**：
  1) 加载期将 `switch_mlp.{gate_proj,up_proj}` 沿 `axis=1` 拼接为 `gate_up_proj: [256, 1024, packed]`（兼容 Q6 GS64，bit-identical）；
  2) `router_gemv`（1 simdgroup/expert）+ `omlx_router_topk`（BF16 打包键 `((bf16_bits+1)<<16)|expert` 单 `simd_max` 选 top-8）；
  3) 实现 2-Launch Decode/Verify（支持 `bits∈{3,4,5,6,8}`, `GS∈{32,64,128}`）：Launch 1 合并 `shared_expert_gate` + `shared/routed gate_up + SwiGLU`（`M<=3` 内联 router top-k 消除屏障），Launch 2 分配 `TOPK+1=9` 个 simdgroup 并行 `down_proj` 并 TG 归约加权和 + `sigmoid(shared_gate)*shared` 一步写回 `[M, H]`；
  4) **1-Expert View 技巧**：Metal 核仅绑定同基址 `weight[0:1]` 视图，避免 MLX 默认 50MB Command Buffer 字节上限导致每层强制刷新提交（省 ~10–20us/层）。
- **预期收益**：仅 router 融合即把 256 专家路由从 ~51us 压至 ~5us/层（40 层省 **~1.84ms/tok**）；整块 MoE 15+ launch 压至 3–4 launch 且消除 40 次 cmd-buffer 刷新，Decode 提速 **1.35×–1.7×**，MTP Verify 提速 **1.8×–2.5×**。

### P0-2. [维度1] MoE Prefill NAX 分段 Gather-QMM + 融合 SwiGLU Epilogue + Row-Map 零拷贝 + 原生 Weighted-Sum
- **参考源码**：
  - `3rd/omlx/omlx/patches/m5_gather_qmm_nax.py:1-97,115-125,184-200`（`omlx_gqmm_tile_scan`、`seg`/`db` 单专家 `BM(64/96/128)×64` NAX、`sorted_gather_qmm_swiglu`、`row_map` 间接寻址，支持 affine 4/5/6/8-bit）
  - `3rd/omlx/omlx/patches/m5_gather_qmm_a8.py:1-108,159-200`（`omlx_a8_gather_nax`，`_BITS=(2,3,4,6,8)` INT8×INT8→INT32 NAX + SwiGLU epilogue）
  - `3rd/omlx/omlx/patches/qwen35_moe_weighted_sum.py:75-173` & `custom_kernels/quant_matmul/csrc/moe_weighted_sum.metal:5-25`（`moe_weighted_sum_tiled`，`topk=4/6/8/10/16`）
- **rumlx 现状**：`crates/rumlx-mlx/src/nn/moe.rs:139-170,206-214,365-370` 在 `B*L*K>=64` 时 `gather_sort` 物化 8× 膨胀的 `x_sorted`（`[T*8,1,2048]`），两次独立 `gather_qmm` 写两份 `[T*8,512]`，再 `scatter_unsort` 写回 `[B,L,8,2048]` 后转 FP32 加权和。
- **缺失算法与改造方案**：引入单 TG `omlx_gqmm_tile_scan` 切分单专家 tile -> Gate+Up 核通过 `row_map: uint32[M]` 直接寻址未复制 `[T,1,K]` 并在寄存器融合 SwiGLU epilogue 仅写 `[M,512]`（M5 上进一步支持 `oQ6e` `bits=6` INT8 NAX）；`L>=1024` 启用 `moe_weighted_sum_tiled` 直接消费排序态 `down_proj` 输出 + `inv_order` 跳过 `scatter_unsort`。
- **预期收益**：8K chunk 下消除 **0.4–0.5 GB/层** 激活复制与 **~256 MB** `[B,L,8,2048]` 峰值，叠加 M5 NAX/A8 预填充专家吞吐提升 **1.4×–2.0×**。

### P0-3. [维度1] Qwen4 4-Stream Hyper-Connections (HC) 全路径融合核与跨层延迟残差写
- **参考源码**：
  - `3rd/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/hc_fused.py:65-200,249-422,1749-1920`（2-Launch Decode/Verify，`_NDN_SOURCE_TEMPLATE` + `_NDN_WRITE_LOAD`，支持 `bits∈(4,5,6,8)`, `GS∈(32,64)`, `MAX_ROWS=16`）
  - `3rd/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/hc_prefill_nax.py:1-35,68-200,855-1042`（3-Launch NAX Prefill：`norm_inject(inv=True)` + `down_silu` + `up_tail`）
  - `3rd/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py:3241-3304,5411-5474,5538-5588`（`defer_write`）
- **rumlx 现状**：`crates/rumlx-llm/src/qwen4/hc.rs:34-52,183-245`、`crates/rumlx-mlx/src/nn/norm.rs:136-159`、`model.rs:566-596` 81 个 HC 块每块执行 ~14 个非融合小 op（8 步分组 RMSNorm + 3 次独立 linear + `silu`/`sigmoid`/`mean` + 独立 `inject_residual`），40 层单 token 约 **1,100+ 次** HC launch 且每层两次读写 `[B,L,4*H]`。
- **缺失算法与改造方案**：实现跨子块 `defer_write` 将残差注入并入下一个 HC norm 核（省 80 次 `[B,L,8192]` 全局读写）；Decode/Verify（`M<=16`）用 `KS=4`（每 slice=1 stream）2-Launch 融合（TG 驻留 `xs[H]` 完成残差写+分组 norm+down/inject QMV -> 规约+silu+up+4流均值混合）；Prefill（`M>64`）用 NAX 3-Launch 仅写 `[M,4]` `inv_rms`，实时重建 normed 激活彻底消除两份 `[M,4*H]` 中间缓冲。
- **预期收益**：81 个 HC 从 ~1,100 launch 压至 ~162 launch，预计端到端 Decode 提速 **15%–25%**、Prefill 提速 **10%–18%**。

### P0-4. [维度1] Gated DeltaNet 融合三件套（Decode 单 Launch + Prefill Pipelined + Verify 延迟状态回放）
- **参考源码**：
  - `3rd/omlx/omlx/patches/qwen35_gdn_prework.py:252-742,1023-1220`（`omlx_qwen4_gdn_decode_step`、`qwen4_decode_step_fused`、`_qwen4_prefill`、`_QWEN4_VERIFY_DEFERRED_STATES`）
  - `3rd/omlx/omlx/patches/qwen35_gdn_verify_fused.py:1-200`（`_PROLOGUE`/`_REPLAY`/`_MAIN`/`_NORM_GATE` 寄存器内延迟回放）
  - `3rd/omlx/omlx/custom_kernels/attention/gated_delta.py:1-200,450-628,730-930`（`gated_delta_pipelined` 默认生产核 vs `blocked_seq` vs WY `gated_delta_chunked_metal`）
- **rumlx 现状**：`crates/rumlx-mlx/src/nn/deltanet.rs:192-270,274-323` & `kernels/deltanet_step.metal:1-97`：Decode 每层 ~20+ launch（4 次独立 `in_proj` + `transpose`/`concat` + 4-tap 循环 `causal_conv1d` + 2 次非融合 `l2_norm_f32` + `decay/beta` + 递推核 + 非融合 `RmsNormGated`）；Prefill 仍跑无 TG staging 的串行 `deltanet_step.metal`；MTP Verify 开启 `RUMLX_DELTA_WRITE_TRACE` 每轮写出 30 层 `[1,L,32,128,128]` FP32 `state_trace`（单轮 **300–480 MB** 显存写带宽）。
- **缺失算法与改造方案**：
  1) Decode 单 Launch `omlx_qwen4_gdn_decode_step`（512 线程/head：SG0-2 做 conv1d+SiLU+L2 norm 写 TG，SG3 算 beta/decay，全 TG 按 4 lanes/row 完成递推，SG0 原地执行 1-centered `RmsNormGated(sigmoid)`），将 15 op 压至 1 launch；
  2) Prefill（`T>=64`）部署 `gated_delta_pipelined`（128 线程/TG = 16 v-row × 8 lanes，TB=12 TG staging 双缓冲软件流水，4 步 `q·S` reduce-scatter 与 decay/FMA 重叠）+ 融合 `prework`/`norm_gate`；
  3) Verify（`S<=16`）改用延迟状态回放核：不写 `state_trace`，仅存轻量 `(k,v,a,b)`，下次入口 `_REPLAY` 在寄存器内重放已接受 `m` 步。
- **预期收益**：Prefill DeltaNet 相对无 staging 串行核提速 **2.5×–4×**（`omlx` 实测 `pipelined` 8K 单层 3.0ms）；Decode 30 层从 ~600 launch 压至 ~90 launch；Verify 彻底消除每次 **300–480 MB** trace 写带宽。

### P0-5. [维度1] QSA Lightning Indexer + 直接索引 Sparse GQA Attention（零 Gather / 零稠密 Mask + NAX + Radix Top-512）
- **参考源码**：
  - `3rd/omlx/omlx/custom_kernels/sparse_index/csrc/dsa_indexer.cpp:290-415,904-954`, `sparse_index/fast.py:210-260`（Steel `64×64×16` `qwen4_qsa_indexer_score` + O(1) workspace `qwen4_qsa_fp32_topk_indices_topk512_t256`）& `patches/glm_moe_dsa/indexer_nax.py:1-178`
  - `3rd/omlx/omlx/custom_kernels/attention/csrc/steel_sparse_gqa_attention.h:41-180`, `attention/fast.py:153-186`（`qwen4_qsa_sparse_gqa_attention` `gqa=8/12, D=256`）
  - `3rd/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/{qsa_nax.py:1-200,360-420, qsa_fast.py:40-49,98-393,1602-1920, qsa_batch_rows.py:1-192}`（M5 NAX `half2 PV`、4-pass 8-bit 1024t Radix Top-512、融合评分选块、批处理无拷贝稀疏注意力）
- **rumlx 现状**：`crates/rumlx-llm/src/qwen4/qsa.rs:674-755,1010-1165`：Indexer 物化 `[B,4,S,n_blocks]` FP32 巨型矩阵后 `relu/sum/where/neg/argpartition`；Decode `sparse_decode_sdpa`（1038-1065）显式 `take_axis` 拷贝 2051×256 KV；Prefill 在 `kv_len < 32768` 时 `build_selection_mask`（1156-1165）物化 `[B,1,S,kv_len]` 稠密 bool 掩码跑全量稠密 SDPA，丧失全部稀疏加速，`>=32768` 则按 128 query × `n_kv_heads` 循环 `take_axis` 拷贝巨型 KV。
- **缺失算法与改造方案**：Prefill 接入寄存器内 ReLU+Sum+因果掩码的 Steel/NAX Indexer 评分核 + Radix Top-512 核 + 直接按选中块索引读取 KV 的 `sparse_gqa_attention`/`qsa_nax`（核内展开 `compress_ratio=4` 与 0..3 因果尾部）；Decode/Verify 单 Launch 融合评分+Radix Top-512，接无拷贝 `qsa_batch_rows`/`masked_decode_sdpa`。
- **预期收益**：`omlx` 实测 M3 Ultra 64K 下 Lightning MTP **48→63–65 tok/s（+33%）**；4K–256K 长文 Prefill TTFT 提速 **3×–8×**，分数/掩码峰值显存从 O(S×kv_len) 降至有界 128–256 MiB。

### P0-6. [维度2] MLX 编译图（`mlx_compile` / `shapeless=True`）C API 已内置却零封装零调用
- **参考源码**：
  - `3rd/OminiX-MLX/mlx-rs/src/transforms/compile/mod.rs:158-200`（`compile`/`compile_with_state` + `Drop` 调 `mlx_detail_compile_erase`）
  - `3rd/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/{language.py:3479-3487, hc_fused.py:1083-1116}`（`compile_hyper_connections` + `shapeless=True`）& `patches/laguna/laguna_model.py:49-79`（融合 SwiGLU/softplus/topk/combine）；避坑：`utils/sampling.py:4-11`（不编译 `mx.random.state` 防 RNG 冻结）
- **rumlx 现状**：`crates/rumlx-mlx/mlx-sys/csrc/mlx-c/mlx/c/compile.h:30-48` 与 `build.rs:133-151` 已生成 `mlx_compile` / `mlx_detail_compile` / `mlx_detail_compile_erase` 绑定，但 `crates/rumlx-mlx/src/` **零封装、零调用**。
- **缺失算法与改造方案**：新增 `crates/rumlx-mlx/src/compile.rs` 安全封装 `CompiledFn`（支持 `shapeless=True` 与 `Drop` 清理），在手写自定义核落地前先立即对 4-stream HC、SwiGLU、MoE weighted sum + shared expert add、分组 RMSNorm、PLE signed-sqrt gate 启用编译融合（排除 RNG）。
- **预期收益**：零 Metal 开发成本即可削减 ~300–400 次小 kernel dispatch/token，单步 Decode 提速 **12%–25%**，临时激活显存降 10%–15%。

### P0-7. [维度2] MTP 起草/验证同步阻塞与缺失融合 Replay+Draft0 / 单次 GPU 同步验证
- **参考源码**：
  - `3rd/omlx/omlx/patches/mlx_lm_mtp/batch_generator.py:3453-3634`（`_chain_next_drafts` 单次 `mtp_forward(..., logits_keep=1)` 融合 `0..accepted` replay 与 step-0 draft，链内 `mx.async_eval(tok, h)` 零 host 同步，链尾 `mx.async_eval(state.drafts)` 与 SSE 发射重叠）
  - `3rd/omlx/omlx/patches/mlx_lm_mtp/batch_generator.py:4475-4672,4788-5083`（`_stochastic_verify_tokens_sparse`/`_verify_on_support`/`_nucleus_support(512)`/`_run_verify_cycle_chain`：贪心和随机均在 GPU 图内算 `cumprod` 接受数 + 残差采样 + bonus 采样，整轮仅 **1 次** `~32B` int32 host 回传）
- **rumlx 现状**：`crates/rumlx-llm/src/scheduler.rs:1084-1138,1177-1266` & `cache.rs:696-714`：每步 draft 阻塞 `eval_and_record_experts` + `item_u32()`/`to_vec_f32()`（每轮 K 次同步气泡）；非贪心/有 penalty 时把 `(K+1)×248k×4B ≈ 4–9 MB` F32 logits 拷回 CPU 构造 `SparseDistribution`；回滚后单独跑一次 `mtp.forward` replay，下一轮 step 0 又单独跑一次 `mtp.forward`，且未 `async_eval` 重叠 SSE。
- **缺失算法与改造方案**：合并 rollback replay 与下轮 step-0 draft 为单次 `mtp.forward`（仅末位算 `lm_head`）；draft 链全程 GPU 驻留 + 链内/链尾 `async_eval`；将拒绝采样、残差 `max(p-q,0)` 采样与 bonus 采样下沉至 MLX GPU 图，全轮合并为 **1 次** `eval` + `int32[2K+2]` 回传。
- **预期收益**：单请求 MTP 有效解码吞吐 **+35%–70%**（彻底消除 K+1 次 sync bubble 与 4–9 MB/轮 host 拷贝）。

### P0-8. [维度2] Metal 异步 `clear_cache()` 安全隐患与动态显存治理缺失
- **参考源码**：
  - `3rd/omlx/omlx/server.py:10451-10459`（启动设 `mx.set_cache_limit(total_mem)` 防 `allocator::free()` 异步释放在途 GPU buffer 引发 M4 内核 panic）
  - `3rd/omlx/omlx/utils/metal_sync.py:39,56-91,114-176`（`_sync_and_clear_cache` 先 `mx.synchronize(stream)`+`mx.synchronize()` 再 `clear_cache`；`set_chunk_memory_limit`）
  - `3rd/omlx/omlx/scheduler.py:2163,3172-3206,6446-6531,15660-15682`（长 decode 每 **1024 tok** 同步清 pool 防 IOGPU ~4096 residency handles 耗尽；512 步门槛清理 `2–16 GiB`；请求完成后延迟 `_DEFERRED_CLEAR_DELAY=8` 步清理）
  - `3rd/omlx/omlx/process_memory_enforcer.py:61-138,176-352,1810-1915`（`iogpu.wired_limit_mb` 校验+5% OS 留白、三级水位动态驱逐）& `3rd/OminiX-MLX/mlx-rs-core/src/memory.rs:90-203`（`eval_with_retry`）
- **rumlx 现状**：`crates/rumlx-mlx/src/array.rs:766-770` `clear_cache()` 直接调 `mlx_clear_cache()` 未先 `synchronize`；`crates/rumlx-llm/src/server.rs:536-539` 未设 `cache_limit` 且 `set_wired_limit` 未校验 `iogpu.wired_limit_mb` 与 5% OS 留白；长 decode 从不周期清缓存；无 OOM 自动清缓存重试与 prefill chunk 动态背压。
- **缺失算法与改造方案**：全部裸 `clear_cache()` 替换为 `sync_and_clear_cache(stream)`；启动设 `set_cache_limit(total_ram)` 并夹紧 wired limit 留 >=5% OS 余量；解码接入 1024-tok 周期清理、延迟 8 步清理、prefill 动态 `set_memory_limit` 背压及 `eval_with_retry`。
- **预期收益**：根除 M3/M4 高负载下 Metal 内核 panic 与长生成 IOGPU 4096 handle 崩溃，长 prefill 显存峰值降 **20%–40%**。

### P0-9. [维度3] 量化 KV Cache 每步全量反量化回 BF16 执行 SDPA，缺融合量化注意力核与 TurboQuant
- **参考源码**：
  - `3rd/omlx/omlx/patches/turboquant_attention.py:51-198,319-474,585-650,970-1145`（2-pass `simdgroup_matrix` 核直读 packed 码查 codebook 计算 `QK^T`/`PV`，支持 1/2/4/8-bit、GQA 共享解包、MTP verify `QRows<=4`、长 prefill `256×16384` tiled quantized SDPA）
  - `3rd/omlx/omlx/turboquant_kv.py:24-42,109-128,384-650`（PolarQuant 极坐标 + QJL 1-bit 残差修正 + 分数位宽如 2.5/3.5-bit 非对称 `key_bits=floor, val_bits=ceil` + `BatchTurboQuantKVCache`）
  - `3rd/omlx/omlx/affine4.py:92-400,803-1026`（正交 RHT 旋转 + 单核融合量化 + Metal 4 `mpp::tensor_ops` 2-pass 注意力核 `BK=64`）
  - `3rd/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/cache.py:8-22`（`should_quantize_kv_layer` 保护末层全注意力不量化）
- **rumlx 现状**：`crates/rumlx-mlx/src/nn/cache.rs:247-427`（`QuantizedKvCache`）仅支持裸对称 `Affine(group_size=64, bits=4|8)`，无 RHT 旋转/PolarQuant/QJL/非对称位宽/末层保护；且 `crates/rumlx-llm/src/qwen4/qsa.rs:82-91` 调 `update_and_fetch_dequantized`（`nn/cache.rs:401-427`）**每步将全部 `[0..offset]` KV 反量化回 BF16** 再送 SDPA，反而放大带宽和显存峰值。
- **缺失算法与改造方案**：新增融合 RHT+量化编码核与 2-pass 融合量化注意力核（直读 packed 码支持 GQA 8× 共享解包、MTP verify、QSA sparse 与 tiled prefill）；扩展支持 TurboQuant（Lloyd-Max + QJL/PolarQuant + K/V 非对称位宽）并跳过末层 QSA 量化。
- **预期收益**：32K–128K 量化 KV Decode 提速 **2×–4×**（消除每步全量反量化读写与临时 BF16 峰值）；KV 显存压缩 **4×–5.3×**（BF16 `22.5 KB/tok` → `~4.5–6.6 KB/tok`）且精度显著优于裸 affine4。

### P0-10. [维度3] Prefix Cache 整段快照深拷贝（`O(N²/chunk)` 内存写放大、无块共享/CoW/尾块、跳过 VLM）
- **参考源码**：
  - `3rd/omlx/omlx/cache/paged_cache.py:45-194,200-378,608-883,994-1253,1339-1418`（链式 SHA-256 + VLM `extra_key_ranges`、`CacheBlock` `ref_count`/`is_shared`、`FreeKVCacheBlockQueue` O(1) LRU、锁内防 TOCTOU、`_tail_index` 非对齐尾块索引、`fork_block_table` + CoW）
  - `3rd/omlx/omlx/cache/prefix_cache.py:812-1141,1803-1988`（增量块存盘与前缀自愈）& `type_handlers.py:1603-1844`（`Qwen4QSAKVCacheHandler` 分块切片/拼接）
- **rumlx 现状**：`crates/rumlx-llm/src/cache.rs:236-452,484-627` 与 `scheduler.rs:713,942-953`：`PrefixCachePool` 每个条目存 `0..cursor` **整段全量深拷贝**，512-tok chunked prefill 在 32K prompt 上产生 64 份递增整段拷贝（`O(N²/chunk)` ~23 GiB 写放大）；无 `ref_count`/CoW；无尾块匹配；`if preproc_images.is_empty()` 完全绕过 VLM 前缀缓存。
- **缺失算法与改造方案**：将 10 层 QSA KV + Indexer + MTP KV 重构为 `block_size=16/64` 的独立 `CacheBlock` 池 + `ref_count`/CoW + O(1) LRU + `_tail_index`，`store` 仅写增量块，引入 `extra_key_ranges`（图像 hash + token 区间）打通 VLM 前缀缓存。
- **预期收益**：长上下文/多轮 Prefix Cache 内存降 **5×–30×**，多请求共享零拷贝，VLM 多轮 TTFT 降 **50%–90%**。

### P0-11. [维度3] 缺失 SSD 分层 KV Prefix Cache（热冷分层、异步写盘、后台预取、重启恢复）
- **参考源码**：
  - `3rd/omlx/omlx/cache/paged_ssd_cache.py:295-382,1034-1129,1641-2250,2545-2658,3388-3477,4580-4891,5145-5241`（`PagedSSDCacheManager`、`SharedHotCacheBudget`、`_pending_write_buffers` 写后即读、无 Metal 锁后台 `_write_safetensors_no_mx` + `tmp->fsync->rename->fsync_dir`、8 MiB 后台 OS page-cache 预取、启动 header-only 扫描恢复与撕裂 `_tmp_` 清理、`cache_compat_signature`、30s TTL 动态磁盘水位/ENOSPC 自救）
  - `3rd/omlx/omlx/scheduler.py:11390-11458`（非阻塞 SSD 预取 deferral + 就绪请求超车）
- **rumlx 现状**：仅存在纯内存 `PrefixCachePool`（`crates/rumlx-llm/src/cache.rs:484`，容量受限于 `--memory-cap-bytes` 余量 `headroom/2`），48–64GB Mac 几乎无 RAM 余量且进程重启全部失效。
- **缺失算法与改造方案**：实现 `PagedSsdCacheManager`（16 桶 hex 目录 safetensors + 后台无锁写盘 + `pending_write_buffers` + `SharedHotCacheBudget` + 后台 OS page-cache 预取 + 启动 header 扫描恢复 + 兼容性签名校验）。
- **预期收益**：48–64GB Mac 可将前缀缓存扩展至 **数十–百 GB SSD** 并跨重启持久化，长上下文跨会话 TTFT 提速 **5×–20×**，零常驻 GPU 显存增长。

### P0-12. [维度3] KV & Indexer Cache 固定 `step=256` 触发 `O(N²/256)` 反复拷贝，缺预分配/阶梯增长与 `BatchKvCache`
- **参考源码**：
  - `3rd/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py:246,300-362,504-505,638-673,1391-1392`（`step=8192`, `geometric_growth=True`, `reserve_prefill_capacity(tokens)`）
  - `3rd/omlx/omlx/patches/vlm_batch_kv_capacity.py:25-35,113-400`（`_BANK_FRACTION=8` 比例阶梯 + `_move_rows` 空行复用 + `left_padding` 对齐）& `patches/kv_roll.py:11-62`（GPU 原生 `roll_rows`）
- **rumlx 现状**：`crates/rumlx-mlx/src/nn/cache.rs:30,102-124,265,342-382` 与 `crates/rumlx-llm/src/qwen4/qsa.rs:180,241-256` 全部固定 `step=256`、无 `reserve_prefill_capacity`（32K prefill 触发 **64 次** `zeros + slice_update_axis` 全量历史搬运 >22 GiB）；`reset()` 丢弃已分配缓冲不复用；无 `BatchKvCache`。
- **缺失算法与改造方案**：为 `KvCache`/`QuantizedKvCache`/`QsaIndexerCache` 增加 `reserve_capacity(prompt_len + spare)`、比例/几何阶梯增长（受 `max_capacity` 封顶）与 `reset_keep_capacity()`；新增 `BatchKvCache`（维护 `left_padding`/`_phys_end`/`_row_ends`/`trim_rows`/`roll_rows`）。
- **预期收益**：32K–128K 长上下文 Prefill 降耗时 **10%–25%**，消除 decode 跨 256 步长时的全层拷贝延迟毛刺。

### P0-13. [维度4] 缺失迭代级 Continuous Batching 与多请求并发解码（单锁串行队头阻塞）
- **参考源码**：
  - `3rd/omlx/omlx/scheduler.py:2095-2126,13857-14135,16394-16545`（`SchedulerConfig(max_num_seqs=256, completion_batch_size=32, prefill_step_size=2048)`、`_schedule_waiting`、`step`）
  - `3rd/omlx/omlx/engine_core.py:341-380,554-700`（`_step_burst` 并发 30ms / 单路 100ms、首字 `_awaits_first_text` 零延迟破窗）
- **rumlx 现状**：`crates/rumlx-llm/src/scheduler.rs:510-599,624-1438` 与 `crates/rumlx-mlx/src/runtime.rs:17-89` 虽有 `Semaphore`，但整个 `run_single_chat_request` 独占单线程 `MlxGpuExecutor` FIFO 与 `engine.model.lock()`（629 行）直至生成结束；`scheduler.rs:574` 使用全局单一 `reset_cancel()`（新请求会覆盖旧请求取消状态）；全程 `B=1`。
- **缺失算法与改造方案**：重构为迭代级 `Scheduler::step()` 事件循环（`waiting`/`prefilling`/`running` 三队列 + per-request `request_id` 取消令牌），搭配 `BatchQwen4Cache`（Batch KV/DeltaNet/PLE/QSA）支持动态 `insert/extend/filter/extract`，每步交错推进 1 prefill chunk 与 1 步 `B=len(running)` 批量 decode。
- **预期收益**：4–8 并发请求系统总解码吞吐提升 **3×–6×**，彻底消除短请求 10–40s 级队头阻塞。

### P0-14. [维度4] Sampling 全词表 248k CPU 拷贝与 Introselect（缺 GPU Sampling Metal 核与惩罚算子）
- **参考源码**：
  - `3rd/omlx/omlx/utils/sampling.py:32-78,84-407,474-689,819-860`（两阶段自定义 Metal 核 `omlx_topk_block_max_lse` [128-wide block `simd_max`+online LSE, `V<=262144, K<=64`] + `omlx_topk_merge_sorted` + `omlx_fused_topk_sample` 单 simdgroup 融合 `top_p+min_p+temp+prefix_sum+采样+logq`；`apply_xtc`/`make_no_repeat_ngram`/`make_logit_bias`；`_shared_sampler` 同参合批）
  - `3rd/omlx/omlx/scheduler.py:4036-4057,8986-9000`（`repetition/presence/frequency_penalty` + `repetition_context_size`）
- **rumlx 现状**：`crates/rumlx-llm/src/scheduler.rs:32-42,92-377` & `server.rs:38-66` 仅无 penalty 贪心走 GPU `argmax_axis`；任何 `temp>0` 或 `repetition_penalty!=1.0` 每步拷贝 993 KB F32 logits 至 CPU（`to_vec_f32`）、全历史 `sort_unstable+dedup`、每步堆分配 248k `Vec<(u32,f32)>` + `select_nth_unstable_by`；且缺失 `min_p`/`presence_penalty`/`frequency_penalty`/`repetition_context_size`/`xtc`/`logit_bias`/`logprobs`；`crates/rumlx-mlx/src/ops.rs:1184-1325,1952-2045` 已封装的 GPU 采样原语与 `fast::MetalKernel` 完全未用。
- **缺失算法与改造方案**：移植上述 3 个 GPU Top-K/融合采样 Metal 核到 `rumlx-mlx/src/kernels/`，用 GPU `take_axis`/`put_along_axis` 实现 windowed 惩罚与 `min_p`/`top_p`/`xtc`/`logit_bias`，采样结果保持 `MlxArray([B,1])` 接入 `async_eval`。
- **预期收益**：非贪心采样延迟从 **~1.5–3.5 ms/tok 降至 <0.1 ms/tok**（Qwen4 248k 词表下解码吞吐 **+10%–25%**）。

---

## P1（中等/高价值优化与缺失核心功能步骤）

### P1-1. [维度1] Dense-Arm Qwen4 注意力融合（`prep_qk` + `dense_sdpa_gate` + FA-256 防抢占 + Verify Split + `sdpa_decode`）
- **参考源码**：`3rd/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/{attn_fused.py:59-200,541-742, language.py:3054-3188}`、`patches/qwen35_fa256_attention.py:33-200` & `custom_kernels/attention/csrc/fa256_attention.cpp:32-180`、`custom_kernels/attention/csrc/sdpa_decode.cpp:86-170`、`patches/qwen35_verify_sdpa_split.py:1-200`。
- **rumlx 现状**：`crates/rumlx-llm/src/qwen4/qsa.rs:918-1035` & `vision.rs:174-218` 拆分 4 次投影 + 2 次 norm + 2 次 RoPE（多模态 M-RoPE 走 8+ 步非融合 F32 ops）+ 单次 SDPA（`q_len*gqa>32` 退化到未融合且 `offset>0` 物化 `create_causal_bool_mask`）+ 非融合 `sigmoid(gate)*out`。
- **改造方案**：部署 `prep_qk`（单核融合 Q/K `1+w` RMSNorm + partial M-RoPE `ROT=64,D=256`）与 `dense_sdpa_gate`（融合 1/2-pass SDPA+gate）；引入 Steel FA-256（10ms 自动校准 `dispatch_budget` 防 pre-NAX IOGPU 抢占断崖）、Verify SDPA Split（按 `q_len*gqa<=32` 切块或 NAX `_gqa_causal_sdpa`）及 `omlx_sdpa_decode`（`TK=4` + 128-bit 向量加载）。
- **预期收益**：Verify 提速 **+4%–9%**、消除长文 Prefill 抢占断崖与 O(L²) 显存爆炸（M1 Max 降峰 8.9GB→0.6GB）、10 层 dense-arm 减 ~150 launch/步。

### P1-2. [维度1] 分组 Quantized Matmul & Verify 专核（`row_exact_qmv` + `msg`/`sg8`/`nax_skinny_qmm` + `affine_qmm_nax`）
- **参考源码**：`3rd/omlx/omlx/patches/row_exact_qmv.py:1-200`（`_BITS=(2,3,4,5,6,8)`）、`patches/qwen35_verify_qmm.py:1-200`（大 N `lm_head` 用 `msg` `NSG=8`；`M=4..8` 用 `sg8` 寄存器 `128+q` 零 TG dequant）、`custom_kernels/nax_skinny_qmm.py:1-180`（M5 `M=9..48`）、`custom_kernels/quant_matmul/csrc/affine_qmm_nax.metal:19-120`。
- **rumlx 现状**：`crates/rumlx-mlx/src/nn/linear.rs:121-139` & `ops.rs:1496-1529` 全形状透传 stock `mlx_quantized_matmul`，GDN `in_proj_{qkv,z,a,b}` 与 QSA `{q,k,v,index_qk}_proj` 各分 4 次独立 launch。
- **改造方案**：同输入投影改走 `row_exact_qmv` 单 launch 合并（40 层减 120 launch/token）；Verify 按 `M` 与 `N` 分档路由至 `msg`/`sg8`/`nax_skinny_qmm`；Prefill 接入 `affine_qmm_nax` 6 组调优 tile。
- **预期收益**：`omlx` 实测 M3 Ultra `M=3..4` 时 `lm_head` 提速 **2.6×–3.3×**（4.3ms→1.4ms），每轮 verify 投影省 **~15 ms**。

### P1-3. [维度1] oQ A8 INT8 激活量化 NAX GEMM（M5 下 `oQ6e` Q6/Q8 Prefill 2× 算力通道）
- **参考源码**：`3rd/omlx/omlx/custom_kernels/quant_matmul/csrc/{oq_a8.cpp:77-118, oq_a8_nax.metal:1-200, oq_q8_a8_nax.metal:1-200}`、`quant_matmul/fast.py:358-504`、`patches/qwen35_oq_a8.py:1-437`（共享 Stage A `_MIN_TOKENS_DEFAULT=128`）。
- **rumlx 现状**：`crates/rumlx-mlx/src/quant.rs:20-24` & `nn/linear.rs:121-139` 无动态 INT8 激活量化与 INT8×INT8→INT32 NAX 路径。
- **改造方案**：底层 `oq_a8.cpp:102` 与 `oq_a8_nax.metal` 已原生支持 `bits=6`（96-bit 窗口寄存器直解）与 `bits=8`（`^0x80808080u`），在 `M>=128` 时对共享输入（GDN 4 投影、MLP gate+up、MoE）执行一次 Stage A，跑 `16×32×16` INT8 NAX GEMM + GS64 仿射校正。
- **预期收益**：M5 上 `oQ6e` 大上下文 Prefill 提速 **1.3×–1.7×**（实测 128 行即达 **1.6×**），零常驻显存增量。

### P1-4. [维度1&5] PLE 深度优化（SSD Lookahead 异步预取 + 合并 `pread` + RAM 窗口 Metal 核 / 单表融合 + 扩张深度 Conv1d 核 + 分组 RMSNorm/RMSNormGated）
- **参考源码**：
  - `3rd/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/__init__.py:124-158`（`_prompt_with_ple_lookahead` 在 chunk `i` 前向之前异步触发 chunk `i+1` 的 `prefetch_ple`）
  - `3rd/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py:3580-3880,4101-4380`（`DiskBackedShardedEmbedding`：`_ple_plan_row_runs` 去重并按 `MAX_GAP=64KiB`/`BATCH_ROWS=256` 合并多线程 `os.pread`、`_seen_pages` 位图 + `mincore` 驱逐检测、全部 touched shards 汇入 **1 份连续缓冲仅做 3 次 GPU 上传 + 1 次 `mx.dequantize`**）
  - `language.py:4467-4760,4807-4943,5185-5278`（RAM 模式 `_shard_gather_kernel(window<=9)` + `_bound_rows` 规避 50M 元素 cmd-buffer 刷新、>=192GB `fuse_quantized_shards` 单表零 host 同步、自定义 `omlx_qwen4_depthwise_conv1d` 扩张深度卷积核；`language.py:1537-1548` 分组 norm 用 `fast.rms_norm(grouped, None, eps)*scale`；`qwen35_gdn_prework.py:359-380` 独立 `RmsNormGated` 融合核）
- **rumlx 现状**：
  - `crates/rumlx-llm/src/qwen4/ple.rs:808-893`（`SsdShardedEmbedding::lookup_flat`）：单线程同步逐 shard 逐行从 `mmap` 拷贝（无去重、无合并并行 `pread`、无 chunk 间 lookahead 后台预取），且每个 touched shard 单独 `from_raw_bytes` + `ops::dequantize`（prefill 最多 128 次！）再 `concatenate` + `take_axis`；
  - `ple.rs:501-555`（`InRamShardedEmbedding`）：每次 lookup host 端 `HashMap` 分组 + 多 shard `take_axis`/`dequantize`/`concat`/`take_axis`，无设备端窗口核与大内存单表融合；
  - `ple.rs:1245-1262`（`short_conv`）：`K=4, dilation=3, C=10240` 用 4-tap `slice_axis+mul+add` F32 循环；`crates/rumlx-mlx/src/nn/norm.rs:136-159,219-232` 分组 `RmsNorm` 用 8 op 而非 `fast::rms_norm`，`RmsNormGated` 占 5 op。
- **改造方案**：SSD PLE 引入 chunk lookahead 后台预取线程池 + 去重/64KB 合并多线程 `pread` + 单次 3 缓冲上传与 1 次 `dequantize`；RAM PLE 按内存支持单表拼接或 9-shard 窗口 Metal 核 + `_bound_rows`；`short_conv` 替换为 `omlx_qwen4_depthwise_conv1d`；分组 `RmsNorm` 立刻改为 `fast::rms_norm(grouped, None, eps)*w`。
- **预期收益**：SSD 模式下长 Prefill PLE I/O 与 GPU 计算完全重叠（省 **30%–60%** SSD PLE 阻塞）；PLE 扩张深度卷积 `~8.7ms → <0.5ms`（**>15×**）；RAM 模式消除每步 host 同步与 50M 元素 cmd-buffer 刷新。

### P1-5. [维度2] MTP 固定深度 K 缺自适应控制器（`DepthController`）与并发 Parking 退避（`BatchPolicy`）
- **参考源码**：`3rd/omlx/omlx/patches/mlx_lm_mtp/batch_generator.py:2755-2955`（`_DepthController`：`ALPHA=0.08, TAU_MS=400, HYSTERESIS=1.03, EXIT_MARGIN=1.15, EXIT_STREAK=16`，按 `(1+p1+p1*p2+...)/t_est(d)` 动态选 `d∈[0..max_depth]` 并支持 `_park_mtp_to_standard`）& `batch_policy.py:9-200`（`BatchPolicy` + `ParkMemory` 指数退避 `128→4096`）。
- **rumlx 现状**：`crates/rumlx-llm/src/scheduler.rs:1036` 锁死 `k = params.num_draft_tokens.clamp(1, 8)`（默认 3），从不动态调 K 或在低接受率/高并发下退避。
- **改造方案**：实现零额外 GPU sync 的条件接受率 + wall-clock EMA `DepthController` 与 `ParkMemory`，连续落败自动 park 切回纯 `async_eval` 解码。
- **预期收益**：高熵/创意文本/并发场景挽回 **15%–35%** 负加速回退；代码/结构化文本自动升至最优 K（**+10%–25%**）。

### P1-6. [维度2] 缺失多请求 Batch MTP（共享 Verify + 批量 MTP Head + Ragged 回滚/SDPA）
- **参考源码**：`3rd/omlx/omlx/patches/mlx_lm_mtp/{fused_batch.py:157-400, batched_head.py:30-180}`（`_ragged_trim_rows`、`_verify_rows_together`、批量 MTP head 缓存）、`patches/mlx_vlm_mtp/qwen35_verify_attention.py:17-200`（`omlx_qwen_verify_ragged_sdpa` 按每行 `pads[batch_idx]` 直读原生 KV buffer）。
- **rumlx 现状**：`crates/rumlx-llm/src/scheduler.rs:1034-1293`、`cache.rs:644-720`、`qwen4/mtp.rs:44-70` 均为单行标量 `accepted: usize`。
- **改造方案**：配合 P0-13 为 Batch 缓存补齐 per-row `trim_rows(drops)` 与 `omlx_qwen_verify_ragged_sdpa`，同深度并发请求合批跑 `[B, K+1]` verify 与批量 MTP drafting。
- **预期收益**：2–4 并发下保持 MTP 加速（对比普通批解码 **+40%–80%**）。

### P1-7. [维度2] 缺失 MTP 3-bit `CoarseDraftHead` 与 3-gram `ContextCopy`（Prompt Lookup）
- **参考源码**：`3rd/omlx/omlx/patches/mlx_lm_mtp/batch_generator.py:1853-2217`（将 248k `lm_head` 量化 3-bit/g128 粗头取 `_COARSE_CANDIDATES=64`，仅对 64 行做精确重打分 + `omlx_mtp_candidate_sample`；稠密 `mtp.fc` 量化 4-bit/g64）& `context_copy.py:39-176`（20-bit 打包 3-gram 索引，提案 7–15 tokens）。
- **rumlx 现状**：`crates/rumlx-llm/src/scheduler.rs:1095` 每步 draft 对 248k 词表跑完整高精度 `lm_head`（~250–500 MB/步权重带宽），无 Prompt Lookup。
- **改造方案**：懒构建 3-bit/g128 `CoarseDraftHead`（~190 MB）+ top-64 精确重算，并接入 3-gram `ContextCopy`。
- **预期收益**：MTP 单步 draft 耗时降 **40%–60%**；代码重构/编辑场景提速 **2×–4×**。

### P1-8. [维度2&5] `DFlash2DraftModel` 仅实现加载骨架，完全未接入主循环与专属优化
- **参考源码**：`3rd/omlx/omlx/speculative/dflash/{drafter.py:23-27,110-200,450-650, kernels.py:13-195, depth.py:15-573}`（ring context cache、`predraft_batch`、`omlx_dflash2_conv`、`omlx_dflash2_select` 16 候选 Markov 重排核、`ConfidenceSizer` 无同步动态窗口）。
- **rumlx 现状**：`crates/rumlx-llm/src/qwen4/dflash.rs:138-203` & `model.rs:839-843,1008-1031` 加载了权重但 `scheduler.rs` **零调用**，`model.rs` 未捕获 `target_layer_ids=[19,23,27,31,35]` 隐态，且 `dflash.rs` 缺上述核与调度逻辑。
- **改造方案**：在 `Qwen4Model` 补齐多层隐态捕获，在 `scheduler.rs` 接入 `dflash_enabled` 分支并补齐 `omlx_dflash2_conv`/`select`、`predraft` 与 `ConfidenceSizer`。
- **预期收益**：启用 DFlash2 时并行草稿 7–15 token，较 1-layer 自回归 MTP 再提速 **1.3×–1.8×**。

### P1-9. [维度3] Hybrid 5 状态快照缺分离式 Sidecar、DeltaNet RHT-INT8/16 压缩、Indexer 增量 Delta 与 Walk-Back 截断
- **参考源码**：`3rd/omlx/omlx/cache/{boundary_snapshot_store.py:55-376,1353-1720, paged_ssd_cache.py:1489-1527,2659-2860, pooling_delta.py:22-122, prefix_cache.py:409-588,3078-3155,5546-5652}`（`split_recurrent_v1`、`gdn_sidecar_state_dtype=rht_int8/rht_int16` + 批量 `isfinite` 防 NaN、`compact_pooling_cache_snapshot`、`_find_walk_back_truncation_point`、独立内存 MTP sidecar）。
- **rumlx 现状**：`crates/rumlx-llm/src/cache.rs:236-374,496-516` 5 状态强耦合打包；30 层 FP32 DeltaNet（**60 MiB/快照**）零压缩；`QsaIndexerSnap` 全量拷贝无 delta；无 walk-back；`has_mtp` 写入 salt 致开关 MTP 全量失效。
- **改造方案**：拆分主块与递推 sidecar，对 DeltaNet（`D=128`）支持 `bf16`/`rht_int8`/`rht_int16` 压缩与 `isfinite` 校验，补齐 walk-back 截断，MTP 拆为挂在 backbone tip 的独立 LRU sidecar。
- **预期收益**：DeltaNet 快照体积降 **2×–4×**（60 MiB→15–30 MiB），多分支 partial hit 命中率显著提升。

### P1-10. [维度3&5] 缺失 `VisionFeatureCache`（图像特征 RAM+SSD 两级缓存）
- **参考源码**：`3rd/omlx/omlx/cache/vision_feature_cache.py:46-399`（`VisionFeatureSSDCache`：按 `(model#numerics, sha256(image))` 缓存 `visual_embeds` + `grid_thw`，RAM LRU 20 条/1 GiB + SSD 10 GiB safetensors + `_features_finite` + 后台异步写盘）。
- **rumlx 现状**：`crates/rumlx-llm/src/scheduler.rs:636-657,726-746` 每轮多模态请求无条件重跑 `preprocess_image_bytes` + 27 层 `Qwen4VisionTower::forward`。
- **改造方案**：新增两级 `VisionFeatureCache`（含 `grid_thw` 命中跳过图像解码/resize），结合 P0-10 `extra_key_ranges` 打通多轮 VLM 前缀复用。
- **预期收益**：多轮 VLM 每图省 **100–500 ms**，叠加 VLM Prefix Cache 总 TTFT 降 **50%–85%**。

### P1-11. [维度4] 缺失 Chunked Prefill 公平性调度（Decode Fairness 债务制）与 `PackedPrefill`
- **参考源码**：`3rd/omlx/omlx/scheduler.py:1917-1988,6904-7024,8137-8558`、`engine/forward_fairness.py:27-107`（`_DECODE_STALL_TARGET_MS=500`, `_DECODE_FAIR_SHARE=0.5`, `_CONTENDED_CHUNK_GRID=64`, `_CONTENDED_CHUNK_FLOOR=256`）、`prefill/packed.py:35-45,219-233,304-379`（`_qwen4_exp_mixers` 已支持 Qwen4，1~4 请求拼 `(1,T)` 共享 MoE/HC/Linear，GDN/QSA/PLE 逐行切片）、`scheduler.py:3252-3345`（`_async_store_cache_worker` 异步快照存储）。
- **rumlx 现状**：`crates/rumlx-llm/src/scheduler.rs:723,868-959` 固定 512 chunk 连续跑完不交错 decode，无多请求打包预填充，且每 chunk 主路径同步 `Qwen4BoundarySnapshot::capture`+`eval`。
- **改造方案**：实现 `DecodeFairnessGate` 限幅 chunk 时长与债务偿还；实现 Qwen4 `PackedPrefill`（<=4 路共享前向）；快照存储下沉后台异步线程。
- **预期收益**：预填充+解码混跑时在途 decode 保持 ~3× 吞吐且单次卡顿 <=500ms；并发预填充 MoE 吞吐 **+25%–50%**，单请求 TTFT 降 **10%–20%**。

### P1-12. [维度5] 模型加载与 `oQ6e` 混合精度/架构兼容性与性能缺陷
- **参考源码**：
  - `3rd/omlx/omlx/oq.py:885-1026`（`oQ4e`/`oQ6e` 对 `linear_attn.out_proj`/`in_proj_*`/`q_proj`/`k_proj` 广泛使用 **5-bit**）& `3rd/OminiX-MLX/qwen4-ple-mtp/src/weights.rs:177`（支持 `2|3|4|5|6|8`）
  - `3rd/omlx/omlx/utils/model_loading.py:232-318,1653-1814`（`expand_per_layer_quant_keys` 全前缀别名、`materialize_lazy_state` 分块 eval 防 GPU watchdog 超时、`cast_bf16_params_to_fp16` 面向 M1/M2 原生 FP16 加速）
  - `3rd/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/qwen4_exp.py:58-192,274-314`（8-anchor `hc_norm.weight` 中位数投票 + FP32 精确重中心化 `_normalize_ones_centered_rmsnorm_weights`、`_from_mlx_lm_layout`、量化 `experts.gate_up_proj.{scales,biases}` 与 `experts.0.*` 堆叠）& `patches/mlx_vlm_mtp/qwen38_fp8.py:1-63`（Block-128 FP8 解码）
  - `crates/rumlx-mlx/mlx-sys/csrc/mlx-c/mlx/c/io.h:40`（`mlx_load_safetensors` 原生并行读取）
- **rumlx 现状**：
  1) **Bug**：`crates/rumlx-mlx/src/quant.rs:481,500` `matches!(inferred_bits, 2 | 3 | 4 | 6 | 8)` **遗漏 `5`**，且 `quant.rs:461-471` 仅剥离 `"language_model."`（未处理 `model.language_model.` ↔ `language_model.model.`），导致 `oQ4e`/`oQ6e` 5-bit 混合精度层前缀未命中时直接加载报错；
  2) `crates/rumlx-llm/src/qwen4/model.rs:1145-1151` `detect_zero_centered_norms` 仅靠 key 前缀猜测而非检测张量均值，且 `mtp.rs:390-405` 仅支持稠密 `experts.gate_up_proj`（不支持量化 `experts.gate_up_proj.{scales,biases}`、per-expert `experts.0.*`、`mlx-lm` 合并 HC 布局及 FP8）；
  3) `quant.rs:261-268` + `array.rs:294-328` 单线程逐张量从 `memmap2` 同步 `memcpy` 到 `mlx_array_new_data` 且未 `MADV_DONTNEED` 释放文件页缓存（加载 30–45 GB 权重期间导致双倍 RSS 峰值），且无 M1/M2 BF16→FP16 重铸。
- **改造方案**：补全 `5-bit` 推导与双向 key 别名展开；改用 8-anchor 中位数校验 RMSNorm 中心化；补全 `experts` 量化/散装与 FP8 兼容；加载改用 `mlx_load_safetensors`（或 `MADV_SEQUENTIAL`+分片后 `MADV_DONTNEED` + 分块 `eval`）；在 M1/M2 增加可选 `cast_bf16_params_to_fp16`。
- **预期收益**：修复 `oQ4e`/`oQ6e` 5-bit 与社区转换权重加载兼容性 bug；模型冷加载提速 **1.5×–3×** 并消除加载期双倍页缓存峰值；M1/M2 推理提速 **12%–25%**。

### P1-13. [维度5] Tool Calling / Thinking / Chat Template 关键功能缺陷与解析漏洞
- **参考源码**：
  - `3rd/OminiX-MLX/qwen4-ple-mtp/src/chat.rs:202,362-428,628-703,876-1050`（`ChatMessage.tool_calls`、`reorder_tool_results` 按 `tool_call_id` 重排、assistant 空白规整、`parse_assistant_response_ids` 基于控制 Token ID 解析、`decode_parameter_value` Schema 引导类型转换）
  - `3rd/omlx/omlx/api/tool_calling.py:355-450,1195-1290,2696-2760`（`_coerce_param_value` 含 JSON 修复/碎片合并、`_parse_hermes_tool_calls` 回退、`ToolCallStreamFilter` 包络边界状态机退出后恢复正常文本流）
  - `3rd/omlx/omlx/api/grammar.py:116-200`（`compile_qwen4_grammar` + `GrammarConstraintProcessor` 带推测回滚 `sync` 的 xgrammar 结构化输出约束）
- **rumlx 现状**：
  1) **多轮工具调用断链**：`crates/rumlx-llm/src/server.rs:85-93`（`OpenAiMessage`）与 `tokenizer.rs:765-770,889-897`（`ChatMessage`）完全没有 `tool_calls` 字段，多轮对话中历史 assistant 工具调用被丢弃且无 `reorder_tool_results`；
  2) **控制符注入与类型损坏**：`tokenizer.rs:1015-1170`（`StreamingResponseParser`）纯按文本子串匹配 `<think>`/`<tool_call>`（代码/正文出现字面标签即误触发，未用 `THINK_END_ID=248069`/`TOOL_CALL_START_ID=248058` 控制 token ID）；`parse_tool_parameters`（1031-1046）无 Schema 类型检查，会把 `"type":"string"` 的 `"123"`/`"true"` 强转成数字/布尔；
  3) **流式解析缺陷**：`StreamPhase::ToolCalls`（1120-1146）每 token 对全量 `self.buffer` 重跑正则（`O(N²)`）、永不退出回到 `Content`、且 `finish()`（1167）静默丢弃未闭合缓冲；
  4) `server.rs:38-66` 缺少 `tool_choice`、`response_format`（JSON schema / grammar 约束）、`stream_options`、`preserve_thinking`。
- **改造方案**：补齐 `OpenAiMessage`/`ChatMessage` `tool_calls` 渲染与 `reorder_tool_results`；流式解析改基于控制 Token ID 状态机 + 游标增量 drain + Schema 引导参数解码 + Hermes JSON 回退 + EOF 残余容错；接入结构化输出 bitmask 约束（如 `llguidance`/`xgrammar` 风格）并补齐 OpenAI 请求字段。
- **预期收益**：修复 Agent 多轮工具调用正确性、代码场景 `<think>`/`<tool_call>` 误切分与长工具调用 CPU 卡顿。

---

## P2（低收益、精细化体验或面向扩展架构）

### P2-1. [维度1] 4-bit Tile-Repacked `PackedLinear`（面向 `oQ4e` / 稠密 Qwen3.5 M5 Verify）
- **参考**：`3rd/omlx/omlx/patches/qwen35_packed_linear.py:1-200`（`TILE_N=128` 加载期零增量原地重排 + NAX `uint4b_format` 连续流核，同输入投影共享 buffer）。
- **rumlx 现状**：`crates/rumlx-mlx/src/nn/linear.rs:82-153` 仅保留 checkpoint 行主序布局。
- **方案与收益**：对 4-bit GS64 权重按需重排，使 M5 深度 MTP verify（`M=2..8`）突破 SIMD ALU 瓶颈跑满 DRAM 带宽。

### P2-2. [维度1&5] 超低比特量化 / MoE SSD Offload / `IndexCache` / MLA 生态与轻量 `fused_swiglu`
- **参考**：`3rd/omlx/omlx/custom_kernels/{lowbit/fast.py:47-113, oqh/fast.py:1-199, trellis/{gemm,gemv,moe}.py, moe_staging/__init__.py:1-88, quant_matmul/csrc/grouped_expert.cpp:12-102, attention/fast.py:31-151}`、`patches/moe_expert_offload.py:1-160`、`utils/model_loading.py:1846-1855`（`IndexCache` 跳步复用稀疏索引）、`3rd/OminiX-MLX/mlx-rs-core/src/metal_kernels.rs:268-316`（`fused_swiglu`）。
- **rumlx 现状**：`crates/rumlx-mlx/src/quant.rs:20-24` 仅 `Affine`/`Mxfp4`；无 MoE Expert Offload 与 `IndexCache`；非融合回退路径未用 `fused_swiglu`。
- **方案与收益**：即插即用落地 `fused_swiglu` 加速回退路径；后续按模型路线按需引入 `oQh`/`Trellis`（1.58–3 bit 显存降 2×–3.5×）、MoE SSD Offload 及 `IndexCache`。

### P2-3. [维度2] Prefill 层间双缓冲异步流水线（`LayerPipeline`）
- **参考**：`3rd/omlx/omlx/utils/layer_pipeline.py:32-73`（`LayerPipeline(depth=1, lazy_last=True)` 每层 `async_eval`、最多 2 层在途）。
- **rumlx 现状**：`crates/rumlx-llm/src/qwen4/model.rs:1008-1031` + `scheduler.rs:847-858,927-938` 40 层全构图后整 chunk 同步 `eval`。
- **方案与收益**：`L>=512` 长 chunk 在层循环引入 `depth=1` `async_eval` 窗口，峰值激活显存降 **20%–30%**，吞吐稳增 **5%–15%**。

### P2-4. [维度3] 多架构缓存处理器（Rotating/StaticPrefix/Recovery）与滑动窗口 MTP Undo Log 契约
- **参考**：`3rd/omlx/omlx/cache/{type_handlers.py:29-48,471-728,964-1215, recovery.py:22-129}`、`qwen4_exp/cache.py:1637-1803,2733-2848`（`StaticPrefixKVCache` 只读系统提示词零拷贝共享）、`patches/mlx_lm_mtp/cache_rollback.py:69-177`、`mlx_vlm_mtp/glm5_next_vlm_runtime.py:937-971`（`mtp_clamp_accept`）。
- **rumlx 现状**：`crates/rumlx-mlx/src/nn/cache.rs` 无 `RotatingKvCache`/`StaticPrefixKvCache`；`rumlx-llm/src/cache.rs` 强耦合 Qwen4 且无缓存损坏自动降级重算。
- **方案与收益**：抽象 `LayerCacheHandler` / `SpeculativeRollback` trait，静态 system prompt 多并发共享省 `(B-1)×` 显存，避免多架构扩展时满窗覆盖回滚漂移。

### P2-5. [维度3] QSA Indexer 快照遗漏 `tail_mrope` 与 `rope_pos_delta != 0` 逐块 RoPE 循环
- **参考**：`3rd/omlx/omlx/cache/type_handlers.py:1553-1600` & `qwen4_exp/language.py:246-395`。
- **rumlx 现状**：`crates/rumlx-llm/src/cache.rs:44-75`（`QsaIndexerSnap`）未保存 `tail_mrope`（`qsa.rs:167`）；`crates/rumlx-llm/src/qwen4/qsa.rs:560-577` 在 `rope_pos_delta!=0 && num_new_blocks>1` 时用 Rust `for` 循环逐块调 `fast::rope`+`concat`。
- **方案与收益**：快照补存 `tail_mrope`（或边界严格对齐 `compress_ratio=4`），将逐块 RoPE 向量化为单次调用减少长多模态图膨胀。

### P2-6. [维度3] `plan_runtime_memory_caps` 硬编码 Qwen4-35B 常量且 `memory_cap_bytes==0` 时静默关闭 Prefix Cache
- **参考**：`3rd/omlx/omlx/cache/paged_ssd_cache.py:92-145,1913-1928` & `affine4.py:1055-1080`。
- **rumlx 现状**：`crates/rumlx-llm/src/config.rs:463-549` 硬编码 `DELTANET_STATE_PER_SLOT_BYTES=64MiB`/`INDEXER_BYTES_PER_TOKEN=640`/`kv_bytes_per_token=6656|12288|22528`，且 `memory_cap_bytes==0` 时 `541` 行将 `prefix_cache_max_bytes` 置 `0`。
- **方案与收益**：按 `Qwen4TextConfig` + 量化方案动态计算每 token 字节，无 cap 时基于 `HardwareProfile` 给安全默认容量。

### P2-7. [维度4] Prefix-Aware 队列调度与超长上下文 `SpecPrefill`
- **参考**：`3rd/omlx/omlx/scheduler.py:11448-11515,11948-11973,13990-13997`（非阻塞同前缀 freshness wait + SSD 预取超车）& `specprefill/{policy.py:20-54, draft.py:78-200, target.py:57-200}`。
- **rumlx 现状**：`crates/rumlx-llm/src/scheduler.rs:713-719` 同步查表无队列聚合重排，无 SpecPrefill。
- **方案与收益**：并发同 system prompt 避免重复预填充；超长上下文（>32K）可选 SpecPrefill 提速 **1.5×–3×**。

### P2-8. [维度4] 流式 SSE 精细优化（Stop 尾窗防泄漏、MTP 轮内合包、有状态处理器回滚）
- **参考**：`3rd/omlx/omlx/scheduler.py:322-460,14816-15000`（`_StopOutputState`）、`engine_core.py:347,630-684`（`stream_interval`）、`speculative/processing_sampler.py:75-198`。
- **rumlx 现状**：`crates/rumlx-llm/src/scheduler.rs:996-1008` stop sequence 在 emit 后才检测 `ends_with`（泄漏 stop 串且 `emitted_text` 无限增长）；`scheduler.rs:1272-1289` MTP 单轮 `m+1` token 逐个发独立 SSE 事件（`server.rs:425-457`）。
- **方案与收益**：增加 `max_stop_len-1` 字符尾窗暂存消除 stop 泄漏；MTP 同轮多 token 合并单次 `Delta` 下发（首字即时），SSE 序列化开销降 **50%–75%**。

### P2-9. [维度5] Vision & Dense Linear 微优化
- **参考**：`3rd/OminiX-MLX/qwen4-vision/src/vision.rs:146`（`ops::addmm`）、`3rd/omlx/omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/vision.py:44-99`（视频 `grid_t>1` / deepstack 兼容）。
- **rumlx 现状**：`crates/rumlx-mlx/src/nn/linear.rs:46-57` 即使同 dtype 仍插 `astype` 且 bias 用 `matmul+add` 而非 `ops::addmm`；`crates/rumlx-llm/src/qwen4/vision.rs:264-340,371-375,60-170` 仅支持静态图（`grid_t=1`）、仅稠密 ViT 权重、CPU 标量算 M-RoPE `cos/sin`。
- **方案与收益**：`Linear::forward` 同 dtype 跳过 `astype` 并改用 `ops::addmm`；按需补齐量化 ViT、视频多帧与 GPU M-RoPE。

---

## 推荐落地优先级（面向 `Qwen4-35B-A3B-oQ6e-mtp` 最大端到端 ROI）
1. **第一波（最快低成本止血 + 单路 Decode/MTP 爆发）**：P0-8（Metal 同步清缓存安全加固）→ P1-12（补 5-bit/规范化加载 bug）→ P1-13（多轮 tool_calls 修复）→ P0-6（封装 `mlx_compile(shapeless=True)`）→ P0-7 + P0-14（异步 MTP 链 + GPU Sampling 核）→ P0-12（KV 预分配与阶梯扩容）。
2. **第二波（Qwen4 定制 Metal 融合核攻坚）**：P0-1（MoE `gate_up` 拼接 + 2-Launch Decode/Verify + Router + 1-Expert View）→ P0-3（HC 2-Launch + `defer_write`）→ P0-4（GDN 单 Launch Decode + `gated_delta_pipelined` Prefill + Verify 延迟回放）→ P0-5（QSA Steel/NAX 评分 + Radix Top-512 + 无拷贝稀疏注意力）→ P1-2 + P1-4（`row_exact_qmv` + `lm_head` Verify `msg` + PLE 异步预取/合并 `pread`/卷积核）。
3. **第三波（长上下文/多并发/显存突破）**：P0-9（量化 KV 融合注意力核 + TurboQuant）→ P0-10 + P0-11 + P1-9 + P1-10（Block Paged + SSD 分层 Prefix Cache + RHT-INT8 GDN Sidecar + VisionFeatureCache）→ P0-13 + P1-5 + P1-6 + P1-11（迭代级 Continuous Batching + 自适应/Batch MTP + Decode Fairness & Packed Prefill）→ P0-2 + P1-3（M5 NAX/oQ A8 预填充）→ P1-7 + P1-8（CoarseDraftHead / ContextCopy / DFlash2）。

---

# 第二部分：Image（`rumlx-image` vs `3rd/mflux` & `3rd/OminiX-MLX`）

已完成 `crates/rumlx-image/`（及 `crates/rumlx-mlx/`）与 `3rd/mflux`（`qwen21/`、`common/`、`common_models/qwen3_vl/`）及 `3rd/OminiX-MLX/qwen-image-mlx/` 的逐行性能优化与推理步骤对标审计（只读未改文件）。

## 核心结论（按收益优先级排序）

1. **最大确定性速度/内存缺口（无损）**：
   - 缺 **`mx.compile` 图编译**（`mlx-c` 已有 `mlx_compile` 但 `rumlx-mlx` 未封装）
   - 缺 **QKV / SwiGLU 权重融合打包**（每步多出 96 次独立 GEMM）
   - 缺 **自定义 Metal `fused_qk_norm_rope` 内核**（每步多出 ~900 个小 op，且 `rumlx-mlx` 已有 `fast::MetalKernel`）
   - **VAE 实锤热路径重转型 Bug**：`Qwen-Image-2.1-Turbo/vae/*.safetensors` 实测全为 BF16，而我方按 BF16 存权重却以 F32 跑编解码，导致每个 row-strip 的每次 Conv2d/ChannelNorm 都反复将 BF16 权重 cast 成 F32
   - 缺 **`async_eval` 异步流水与 SSD 流式预取重叠**（TextEnc 流式逐层同步阻塞，且 CFG 模式下读盘两遍 14.1 GiB；去噪环每步同步 `latents.eval()?`）
   - **AdaLN 调制 32 块重复计算 + 废弃双行计算**（`1+scale` / `tanh(gate)` 重复算 32×，每次 `[sigma, 0.0]` 浪费 50%）
   - **CFG 无 `batch=2` 合并 / 无 `cfg_end` 截断**（开启 True CFG 时权重读取翻倍）
2. **可选有损/硬件特化加速缺口**：`StepCache`（TeaCache/FBCache，40 步 1.40×–1.77×）、`W8A8 int8_convrot`（Apple M5 TensorOps INT8×INT8 GEMM）、`ComputePrecision` FP16 计算流（M1/M2 提速 12%–27%）、`Qwen21SmallTextEncoder`（0.8B+158M 替代 17.5 GB 编码器）。
3. **关键推理步骤/数值边界差异**：
   - TextEncoder 最终 `RMSNorm` 与官方 Diffusers/ComfyUI/Edit 相反（我方对齐了 `mflux` 旧 `text_mode=True`，而官方/Edit 为 pre-final-norm）
   - 缺失 `QwenImage21Edit` 完整多图参考编辑管线（视觉塔+DeepStack+`QwenImage21Layout`+inpaint 掩码）、Turbo 默认步数 `4` vs 官方/`mflux` `8`、Base `mu` 额外 clamp、空 `negative_prompt` 静默关 CFG、无 RGBA 透明输出与输入 EXIF/Alpha 白底预处理。

---

## 一、已对齐的优化与步骤（简要）

- **TextEncoder 不量化 + LRU 提示词缓存**：`text_encoder.rs:34-119, 335-396` 对齐 `qwen21_weight_definition.py:32-33`（`skip_quantization=True`, BF16）与 `qwen21_prompt_encoder.py:22-33`。且我方 TextEncoder 注意力用 `fast::rope` + 原生 GQA FP32 causal `fast::scaled_dot_product_attention`（`text_encoder.rs:258-270`），比 `mflux` `qwen3_vl_attention.py:119-142` 的显式 `_repeat_kv` + 4D mask 更省内存。
- **DiT 文本前缀 K/V 步间复用（2-entry）**：`transformer.rs:500-506, 618-642, 687-757` 对齐 `qwen21_transformer.py:70-71, 103-112, 198-230`（`causal_condition` 下 text 以 `t=0` 算一次 post-RoPE K/V，去噪步仅跑 image tokens）。
- **DiT 逐层原地量化与敏感层保护**：`transformer.rs:547-571, 762-823` 边读边 `ops::quantize` + 立即 `eval` + `drop` BF16 + 每 4 块 `clear_cache`，且保持 `time_text_embed`/`img_in`/`modulation`/`norm_out_linear`/`proj_out` 为 BF16（优于 `qwen21_weight_definition.py:65-68`，对齐 `qwen_image21_weight_definition.py:80-85`）。已支持加载预量化 `.scales`/`.biases` 权重（`transformer.rs:767`, `crates/rumlx-mlx/src/quant.rs:332-370`）。
- **基础融合原语**：DiT 使用 `fast::scaled_dot_product_attention`（`transformer.rs:362, 380`）、`fast::layer_norm`（`transformer.rs:462, 468, 485, 492, 681`）、`fast::rms_norm`（`nn/norm.rs:133`）、`ops::gelu_approx`（`transformer.rs:255`），缓存 `Qwen21TimeTextEmbed.freqs`（`transformer.rs:177-182`），对齐 `OminiX-MLX` `qwen_full_precision.rs:79, 110, 243, 443`。
- **VAE 2-pass 行条带（Row-Strip）低显存解码**：`vae.rs:506-654` 精确移植 `qwen21_vae/vae.py:70-138`（`STRIP_FROM=2`, `LOW_ROWS=16`, `STRIP_BUDGET=16384`, `strip_geometry`, `run_in_strips` 裁剪后 `contiguous().eval()` 释放 halo），且 `AvgDownShortcut`/`DupUpShortcut`（`vae.rs:240-312`）与 `qwen21_avg_down.py`/`qwen21_dup_up.py`、`AttentionBlock` SDPA（`vae.rs:176-178`）与 `blocks.py:77-78` 一致。
- **Turbo 8 节点 `sample_sigmas` 插值与 FP32 Euler 更新**：`scheduler.rs:10-12, 163-196, 201-227` 对齐 `qwen21_scheduler.py:94-106, 169-172`。

---

## 二、缺失或实现不完整的具体性能优化

### 1. `mx.compile` 图编译完全缺失
- **参考**：`3rd/mflux/src/mflux/models/qwen21/model/qwen21_transformer/qwen21_transformer.py:76, 97-101, 113-116`（`mx.compile(self._image_forward)` 与 `mx.compile(self._forward)` 按 `(img_tokens, text_len)` 形状编译单步）；`qwen21_transformer_block.py:124-127`（`@mx.compile` 融合 `gated_residual = x + tanh(gate) * y`）；`common/schedulers/flow_match_euler_discrete_scheduler.py:13-17`（`@partial(mx.compile, shapeless=True)` 编译 Euler `_step`）。
- **我方**：`crates/rumlx-mlx/mlx-sys/csrc/mlx-c/mlx/c/compile.h:36-48` 已存在 `mlx_compile` / `mlx_detail_compile`，但 `crates/rumlx-mlx/src/` **完全未封装**；`crates/rumlx-image/src/transformer.rs:605-684` 全程未编译逐 op 构图。
- **收益**：融合 32 层全部 elementwise（LayerNorm+scale、tanh+gate+残差、SiLU*up、concat、Euler step），减少 Metal kernel launch 次数与中间张量读写，预期单步提速 **15%–30%**。
- **补齐方案**：在 `rumlx-mlx` 新增 `compile.rs` 封装 `mlx_closure_new_func_payload` + `mlx_compile`（含 `shapeless` 与 `fun_id` 缓存清理）；将 `QwenImage21Transformer::image_forward` 封装为固定输入签名 `(latents, timestep, rope_cos_img, rope_sin_img, text_kvs...)` 的编译闭包，并在 `scheduler::step` 与 `gated_residual` 启用 `shapeless=true` 编译。

### 2. 融合注意力前导自定义 Metal 内核 `fused_qk_norm_rope` 缺失
- **参考**：`3rd/mflux/src/mflux/models/qwen21/model/qwen21_transformer/qwen21_fused_kernels.py:16-152` & `qwen21_attention.py:31, 89-108, 150-167`。单个 SIMD-group Metal kernel（每行 32 线程处理 `D=128`）一次读写完成 `Q/K RMSNorm + FP32 复数对 RoPE + [B,L,H*D] -> [B,H,L,D]` 转置，且支持非连续步长视图（直接读取 QKV 合并输出切片）。
- **我方**：`crates/rumlx-image/src/transformer.rs:140-165, 332-337` 拆为 2×`fast::rms_norm` + 2×14 个独立 op 的 `apply_qwen21_rope` + 2×`transpose_axes`，每步 32 层合计 **~900 个小算子**与大量中间显存写回。而 `crates/rumlx-mlx/src/fast.rs:242-436` **已完整封装 `fast::MetalKernel`**（含 `ensure_row_contiguous: false` 和 `TemplateArg`）却未在 `rumlx-image` 中使用。
- **收益**：消除每层 4 次整张量显存往返和 ~28 个小 kernel dispatch，预期 DiT 步时降低 **8%–15%**（高分辨率 1024²/2048² 收益更大）。
- **补齐方案**：直接将 `qwen21_fused_kernels.py:16-72` 的 Metal 源码移入 `crates/rumlx-image/src/kernels/`，通过 `rumlx_mlx::fast::MetalKernel` 静态懒编译一次，在 `Qwen21Attention::project_qkv`（`eps == 1e-6 && head_dim % 64 == 0 && head_dim <= 512`）直接调用，返回 head-major `[B, H, L, D]`（需同步给 `MetalKernel` 补齐 `compile_options` 或验证默认 math mode 精度）。

### 3. QKV 与 SwiGLU Gate/Up 权重融合打包（Packed Projections）缺失
- **参考**：`3rd/mflux/src/mflux/models/qwen21/model/qwen21_transformer/qwen21_transformer.py:74, 150-196`（`inference_projections()` 将 BF16 `(to_q, to_k, to_v)` 沿 axis=0 合并为单一 `[3*4096, 4096]` `_qkv_weight`，`(gate_layer, proj)` 合并为 `[2*12288, 4096]` `_gate_proj_weight`，释放旧缓冲且原层指向切片视图避免翻倍内存）；`qwen21_attention.py:221-228`；`qwen21_feed_forward.py:21-26`；W8A8 版本见 `qwen21_w8a8.py:181-184` & `common/quantization/w8a8.py:168-187`。
- **我方**：`crates/rumlx-image/src/transformer.rs:319-330, 408-412` 每块独立调用 3 次 `to_q/to_k/to_v` + 2 次 `gate_layer/proj`（32 层共 160 次独立 GEMM/步，合并后仅 64 次 GEMM/步，同一输入 `hidden_states` 只需从显存读 1 次而非 3/2 次）。
- **收益**：BF16 与 Q4/Q8 均可受益（**我方可超越 mflux**：对同 `group_size`/`bits`/`mode` 的 `QuantizedLinear`，直接沿 axis=0 拼接 `weight`/`scales`/`biases` 跑 1 次 `ops::quantized_matmul` 再 `split`！），单步减少 96 次 GEMM launch 与输入激活重复读带宽，预期提速 **8%–18%**。
- **补齐方案**：在 `Qwen21Attention::load` 与 `Qwen21SwiGluMlp::load`（加载期原地打包，无需额外内存峰值）分别构建 `qkv_proj: MaybeQuantizedLinear`（合并 `to_q/k/v`）与 `gate_up_proj: MaybeQuantizedLinear`（合并 `gate_layer/proj`），`forward` 中单次 matmul 后 `ops::split(..., 3/2, -1)`。

### 4. VAE 实锤热路径重转型 Bug（每条带每层重复 BF16→F32 cast）+ PNG GPU 量化缺失 + 无编码瓦片
- **参考**：
  - 权重加载期升精：`3rd/mflux/src/mflux/models/qwen21/weights/qwen_image21_weight_definition.py:16`（`precision=mx.float32`）+ `qwen21_initializer.py:85-89, 200-207`（`_widen_floats` 在加载期一次性把 BF16 VAE 权重转为 Float32）。
  - 编码瓦片：`common/vae/vae_util.py:11-27`、`common/vae/vae_tiler.py:11-104`（512×512 瓦片 + 64px 余弦窗重叠）。
  - GPU 端转 `Uint8`：`3rd/OminiX-MLX/qwen-image-mlx/examples/generate_qwen_image.rs:889-910`（GPU `clip -> +1 -> *127.5 -> astype(Uint8)` 后仅拷回 3 MiB）。
- **我方**：
  - `crates/rumlx-image/src/vae.rs:25-57`（`Conv2dLayer`）与 `vae.rs:67-94`（`ChannelNorm`）：本地 `Qwen-Image-2.1-Turbo/vae/diffusion_pytorch_model.safetensors` 238 个张量实测全为 **BF16**；我方加载后原样保留 BF16，而 `decode_packed`（`vae.rs:719`）与 `encode_to_packed`（`vae.rs:741`）将输入转为 `Float32`，导致 **每个 strip 的每一次 `Conv2dLayer::forward`（`vae.rs:48, 53`）和 `ChannelNorm::forward`（`vae.rs:88`）都在运行时重复 `astype(Float32)` 分配临时全尺寸 F32 卷积核副本**！
  - `vae.rs:485-494` `VaeEncoder::forward` 无瓦片编码，高分辨率 img2img/edit 易显存飙升。
  - `vae.rs:765-775` `encode_rgb_tensor_to_png` 将 `[1, H, W, 3]` F32（1024² 为 12 MiB，2048² 为 48 MiB）拷回 CPU 后逐元素浮点循环转 `u8`。
- **收益**：修复权重加载期一次性升精 F32（仅增 ~0.63 GiB，可配低显存 BF16 模式）可显著缩短 VAE 解码时间与显存抖动；GPU 端转 `Uint8` 减少 75% GPU→CPU 拷贝并消除 CPU 循环；补齐编码瓦片防 2048² img2img OOM。
- **补齐方案**：① `Conv2dLayer::load` / `ChannelNorm::load` 直接按目标计算精度（默认 `Float32`）`astype` 后 `eval`，消除前向分支与重复 cast；② `encode_rgb_tensor_to_png` 改为 GPU 计算 `ops::round(ops::clip(rgb * 127.5 + 127.5, 0, 255)).astype(Uint8)`，并在 `rumlx-mlx` 暴露 `to_vec_u8()` 零循环读出；③ 为 `VaeEncoder` 增加 512×512 余弦融合瓦片编码。

### 5. `async_eval` 异步流水与 SSD 流式预取重叠完全缺失
- **参考**：
  - SSD 流式异步重叠：`3rd/mflux/src/mflux/models/common/ssd_stream/streamer.py:64-83, 156-173`（`mx.async_eval(out)` 提交当前层 GPU 计算 -> 同步调用 `streamer.prefetch(next_layer)` 触发下一层 `mx.load` + `mx.async_eval(weights)` -> `mx.eval(out)`，完美重叠磁盘/页缓存 I/O 与 GPU 计算）；且 `qwen21_initializer.py:164-182` 同时流式化 **DiT 32 块（`cycle=True`）**与 **TextEnc 36 层（`cycle=False`）**（`qwen21/README.md:202-209` 实测 M5 Ultra 上 1024² 峰值 wired 从 26.1 GB 降到 **6.1 GB** 且步速仅 0.79s→0.80s 几乎无损）。
  - 去噪步间延迟评估：`3rd/OminiX-MLX/qwen-image-mlx/docs/OPTIMIZATION_FINDINGS.md:75-99`（每步同步 `eval` 使 20 步从 80s 慢至 110s）与 `docs/MLX_OPTIMIZATION_TECHNIQUES_REPORT.md:186-200`（`async_eval` 双缓冲重叠）。
- **我方**：全 `crates/rumlx-image/` **0 处调用 `async_eval`**（尽管 `crates/rumlx-mlx/src/array.rs:755` 已封装）：
  - `text_encoder.rs:508-553` `forward_ssd_stream` 完全同步串行：`load_tensor -> forward -> out.eval()? -> clear_cache()`，GPU 算完才读下一层权重，且 `UnloadAfterEncode`（32–36 GB）也退化为同等逐层流式（`text_encoder.rs:481-483`）。
  - `pipeline.rs:268` 去噪环每步同步 `latents.eval()?`，CPU 构图下一轮不能与 GPU 执行当前步重叠。
  - 无 DiT SSD 流式（≤24 GB 机器若跑 BF16/Q8 DiT 无法享受 `Streamer(cycle=True)`）。
- **收益**：TextEnc 流式编码提速 **30%–50%**（I/O 与计算重叠）；去噪环步间双缓冲隐藏 Rust/FFI 构图延迟（约 **5%–10%**，短步 Turbo 比例更明显）。
- **补齐方案**：① `forward_ssd_stream` 用后台加载线程或双缓冲预取第 `i+1` 层权重：对第 `i` 层调用 `async_eval(&[&out])` 后立即从 mmap 加载第 `i+1` 层权重并 `async_eval`，再 `eval(&[&out])` 释放第 `i` 层；② 去噪循环中对上一步 `prev_latents` 延迟同步：当前步提交 `async_eval(&[&latents])`，仅在步数推进且存在上一步挂起或最后一步时 `eval`（保持最多 1–2 步在途，兼顾取消响应与显存稳定）。

### 6. AdaLN 调制 32 块重复计算、废弃双行计算与全步预计算缺失
- **参考**：`3rd/mflux/src/mflux/models/qwen21/model/qwen21_transformer/qwen21_transformer.py:242-248`、`qwen21_transformer_block.py:124-127`；`OminiX-MLX` `docs/OPTIMIZATION_TECHNIQUES.md:54-122`。
- **我方**：`crates/rumlx-image/src/transformer.rs:475-496, 644-683` 存在 4 处低效：
  1. 共享调制 `mods` 在 32 块循环的 `image_forward` 内部每块重复执行 `1 + scale1`、`tanh(gate1)`、`1 + scale2`、`tanh(gate2)` 及常量创建（**每步浪费 124+ 个 op**）；
  2. `forward_step` 构造 2 行 `[sigma, 0.0]`（`transformer.rs:645`）跑 `time_text_embed`、`modulation`、`norm_out_linear` 后全部丢弃第 1 行（白算 50%）；`build_text_prefix_cache`（`711`）同理构造 `[0.0, 0.0]`；
  3. `ops::silu(&temb)` 在 `647` 和 `678` 重复计算两次；
  4. `sigma` 序列在循环开始前完全确定，未在循环外批量一次算完所有步的 `[S, 4*4096]` 调制与 `[S, 4096]` `norm_out` scale。
- **收益**：零精度损失，单步减少 ~130 个 op 与 3 个大线性层的 50% 无用计算，在短步/未编译路径尤为明显（**2%–5%**）。
- **补齐方案**：进入去噪循环前将全部 `sigmas[init_step..steps]` 拼成 `[active_steps]` 一次过 `time_text_embed -> silu -> modulation / norm_out_linear`，并预先算好 `1+scale1`、`tanh(gate1)`、`1+scale2`、`tanh(gate2)` 与 `1+norm_scale`；每步直接切片取第 `i` 行传入 32 块。

### 7. RoPE 查表预计算与独立几何缓存缺失
- **参考**：`3rd/mflux/src/mflux/models/qwen21/model/qwen21_transformer/qwen21_rope.py:18-26, 35-65`（初始化时一次性预计算 GPU `_cos_tables`/`_sin_tables` 覆盖 `0..8192` 与 `-1024..-1`，调用时仅做索引查表）+ `qwen21_transformer.py:73, 369-400`（`_geometry_cache[(text_len, lh, lw)]` 跨 prompt 复用）；`OminiX-MLX` `docs/OPTIMIZATION_TECHNIQUES.md:17-51`。
- **我方**：`crates/rumlx-image/src/transformer.rs:23-133, 701-708` 仅缓存 `omegas`，每次新 prompt 都在 CPU 上跑双重循环算 `cos/sin` 并从 CPU 拷到 GPU，且缓存绑定在 `prompt_gen_id` 上导致不同 prompt 同长度也反复重算。
- **收益**：消除新 prompt 首次构图与 CPU→GPU 拷贝开销（低成本工程整洁优化，且是支持 `encoder_hidden_states_mask` 与多图 `QwenImage21Layout` 的基础）。
- **补齐方案**：`Qwen21Rope::new` 预建 GPU 查表 `[9216, axis_dim/2]`，并在 `QwenImage21Transformer` 增设独立 `geometry_cache: LruCache<(usize, usize, usize), (MlxArray, MlxArray)>`。

### 8. CFG 批合并（`batch=2`）、TextEnc 双提示词批流式、与 `CfgEnd` 截断缺失
- **参考**：
  - `3rd/OminiX-MLX/qwen-image-mlx/src/pipeline.rs:166-248` & `qwen_quantized.rs:221-237`（P0 优化：将 cond/uncond 文本补齐为 `[2, T_max, D]` + `encoder_hidden_states_mask` 以 `batch=2` 单次过 DiT，**权重读取带宽减半**）。
  - `3rd/mflux/src/mflux/models/common/cfg_end/cfg_end.py:1-32`（`--cfg-end` 仅在前 `cfg_end` 比例步数跑 CFG，后段跳过 uncond）。
- **我方**：
  - `crates/rumlx-image/src/pipeline.rs:240-265` 对 pos 和 neg 串行调用两次 `forward_step`（权重读 2 遍）。
  - **更严重**：`pipeline.rs:151-170` + `text_encoder.rs:481-483, 508-553` 在 `UnloadAfterEncode`/`SsdLayerStream` 模式下，当 pos 和 neg 同时未命中缓存时，会**分两次独立流式扫描全部 36 层（2 × 14.1 GiB = 28.2 GiB 读盘！）**。
- **收益**：开启 True CFG 时，DiT `batch=2` 合并可提速 **35%–45%**（记忆体带宽受限模型）；`cfg_end=0.5` 可额外省 25% DiT 耗时；TextEnc 合并 `[pos, neg]` 带 padding mask 流式一次过可省 **50% 编码耗时与 14.1 GiB I/O**。
- **补齐方案**：① 扩展 `Qwen21TextEncoder::encode_prompts_batch(&[&str])` 在流式模式下将 `[pos, neg]` pad + 构造 `[2, 1, L, L]` causal+padding mask 单次流式穿过 36 层；② 扩展 `QwenImage21Transformer::forward_step_cfg_batched` 将缓存的 `pos_kv` / `neg_kv` pad 到 `T_max` 拼成 `[2, H, T_max, D]` + `[2, 1, 1, T_max + N_img]` mask，以 `batch=2` 单次跑完 32 层；③ 可选暴露 `cfg_end: Option<f32>` 参数。

### 9. 缓存生命周期：DiT `text_kv_cache` 在 VAE 解码前从未释放
- **参考**：`3rd/mflux/src/mflux/models/qwen21/variants/txt2img/qwen_image_21.py:126` + `qwen21_transformer.py:163, 177`（离开 `with inference_projections():` 立即 `clear_text_cache()`）；`qwen_image_21_edit.py:247`（`del cache, negative_cache` 后再跑 VAE 解码）；`callbacks/instances/memory_saver.py:64-79`（环后 `clear_cache`）。
- **我方**：`crates/rumlx-image/src/transformer.rs:594-596` 定义了 `clear_text_cache()` 但全仓 **0 处调用**；`pipeline.rs:272-295` 进入 VAE 解码时 2 组 32 层文本 K/V 仍驻留显存（长 prompt 可占 ~320 MiB，与 VAE 峰值叠加）。
- **补齐方案**：若需跨同 prompt 多图复用，至少在低显存策略（`!= Resident`）进入 VAE 解码前调用 `self.transformer.clear_text_cache()` + `clear_cache()`。

### 10. 步间跳过缓存 `StepCache`（TeaCache / FBCache）缺失
- **参考**：
  - T2I TeaCache：`3rd/mflux/src/mflux/models/common/step_cache/step_cache.py:11-131` + `qwen_image_21.py:120-149`（用 `time_text_embed(sigmas)` 相邻 L2 变化量预选可跳过步，首尾 10% 保护，`<10` 步自动禁用；`qwen21/README.md:257-265` 实测 40 步 `ratio=0.25` 提速 **1.40×** / PSNR 27.5 dB，`ratio=0.4` **1.77×**）。
  - Edit FBCache：`3rd/mflux/src/mflux/models/qwen21/model/qwen21_transformer/qwen_image21_transformer.py:7-50` + `qwen21_transformer.py:318-326`（仅跑第 0 块，相对 L1 变化小于阈值 0.12 时线性外推残差跳过第 1–31 块，仍重跑 `norm_out`/`proj_out`）。
- **我方**：完全缺失（Turbo 4–8 步不适用，但 Base 28–40 步收益极大）。
- **补齐方案**：在 `GenerateImageParams` 增设可选 `step_cache_ratio: Option<f32>`，按 `step_cache.py:76-108` 移植（~50 行 Rust，零风险默认关闭）。

### 11. 量化与计算精度选项不完整（W8A8 INT8 TensorOps / FP16 ComputePrecision / 多档位 & 自动选档 / MXFP4）
- **参考**：
  - **W8A8 INT8 `int8_convrot`**：`qwen21/weights/qwen21_w8a8.py:1-184` + `common/quantization/w8a8.py:1-197` + `w8a8_kernels/*.metal`（Apple M5+ 上用 Metal TensorOps INT8×INT8 GEMM + 256-wide Hadamard 融合旋转量化内核，QKV/gate_up 融合为单 GEMM）。
  - **`ComputePrecision(float16)`**：`common/compute_precision/compute_precision.py:6-79` + `qwen21_attention.py:44-46, 200-219` + `qwen21_feed_forward.py:19-28`（仅将 Attention/FFN 权重与激活降为 FP16、出口 clip 到 ±65504 防残差溢出，保留残差流/AdaLN/Norm 为 BF16；`common/README.md:646-664` 实测 M1 Max/M2 Ultra 提速 **12%–27%**，PSNR 36–48 dB）。
  - **多档位量化与按 RAM 自动选档**：`common/README.md:35-39` & `weight_applier.py:13-14` 支持 3/4/5/6/8-bit affine，按 RAM 自动选档（16G→q4、24G→q6、36G→q8、64G+→BF16）；`qwen21/README.md:28-33` 明确指出在 Apple Silicon 上 BF16 是最快且最高精度路径。
  - **Small Text Encoder**：`qwen21_small_text_encoder/qwen21_small_text_encoder.py:21-204` 用 Qwen3.5-0.8B + 158M `text_fusion` 替代 17.5 GB Qwen3-VL-8B（仅 2.1 GB）。
- **我方**：
  - `crates/rumlx-image/src/config.rs:50-122` 仅支持 `Q4`/`Q8`/`None`（`group_size=64`, `Affine`），且无论机器内存多大（哪怕 128 GB）都硬编码默认 `Q4`（`config.rs:51, 61`），既损失质量又在 NAX/BF16 快的芯片上未必最快。
  - `crates/rumlx-mlx/src/quant.rs:23` 已有 `QuantMode::Mxfp4`、`ops.rs:1401` 已有 `hadamard_transform`、`mlx-c/mlx/c/ops.h:784` 已有 `mlx_qqmm`，均未向 `rumlx-image` 开放。
- **补齐方案**：① 扩展 `QuantizeOption` 支持 `Q6`/`Mxfp4`/`Auto`（按 `HardwareProfile.total_ram_bytes` 与 `has_metal4_nax` 自动选档，如 64G+ 默认 Q8/BF16）；② 为 M1/M2 提供 `compute_precision: Option<Float16>`；③ 面向 M5+ 封装 `mlx_qqmm` 或移植 `w8a8.py` Metal kernel 支持 `int8_convrot` checkpoint。

---

## 三、缺失的推理步骤、数值差异与边界逻辑

1. **TextEncoder 最终 `RMSNorm` 与官方 Diffusers / ComfyUI / Edit 不一致（重要质量差异）**
   - 参考：`3rd/mflux/src/mflux/models/common_models/qwen3_vl/qwen3_vl_language_model.py:12-22, 61-62`（`return self.norm(hidden) if self.text_mode else hidden`）、`qwen21/weights/qwen_image21_weight_definition.py:57-65`、`qwen21/reference/VALIDATION.md:74`（明确验证官方 Diffusers 与 ComfyUI 使用 **pre-final-norm** 特征，而 `qwen21_text_encoder.py:39` `text_mode=True` 是为保留旧 txt2img golden 兼容性才加了最终 `norm`）。另外官方层内 `Qwen3VLTextRMSNorm`（`qwen3_vl_language_model.py:18-22`）在乘 `weight` 前先把归一化值舍入回 BF16，而我方 `text_encoder.rs:156-161` 与 `nn/norm.rs:126-130` 全程 F32 乘完再转 BF16。
   - 我方：`crates/rumlx-image/src/text_encoder.rs:331, 541-550` 始终应用了最终 `self.norm`。建议核验本地 `Qwen-Image-2.1-Turbo` 与 Diffusers 对照图质量，并提供 `apply_final_norm` 开关（或直接对齐官方 pre-final-norm）。

2. **原生多图参考编辑管线（`QwenImage21Edit`）与 Inpaint 完整缺失**
   - 参考：`qwen_image_21_edit.py:114-255`、`qwen21_layout.py:10-85`、`qwen21_transformer.py:259-329`、`qwen21_attention.py:74-140`、`qwen21_text_encoder/text_encoder.py:12-43`、`qwen21_text_encoder/prompt_encoder.py:8-32`、`qwen21_text_encoder/grounding.py:1-242`。
   - 缺失步骤：① `Qwen3VLVisionModel` 视觉编码器 + `deepstack`（第 8/16/24 层注入 `hidden[:, image_indices]`）；② 多图提示词前缀 `<image{i}><|vision_start|><|image_pad|><|vision_end|>` 与 3D M-RoPE `position_ids`；③ 参考图 RGBA 进 VAE 编码为 `condition_latents`、白底合成 RGB 进视觉塔；④ `QwenImage21Layout` 4× 视觉槽展开替换、多图 3 轴 RoPE、分段 block-causal 注意力 `forward_reference` 与前缀 K/V 缓存；⑤ `mask_image` 步间 latent trajectory 混合 + 最终 F32 像素合成；⑥ 基于 `lm_head` 贪心解码的 `auto_mask` / `enhance_prompt` / `verify`。
   - 我方：`crates/rumlx-image/src/pipeline.rs:197-216` 仅有传统单图 SDEdit 噪声插值 img2img，不具备 Qwen-Image-2.1 原生指令编辑能力。

3. **Turbo 默认步数与 CFG 约束偏离上游**
   - 参考：`qwen21_scheduler.py:119-135, 147-160` & `qwen21/README.md:91-93`（Turbo 默认 **8 步**直接使用 8 个 `sample_sigmas` 节点，且 `guidance != 1` 明确报错禁止）。
   - 我方：`crates/rumlx-image/src/config.rs:572` & `server.rs:121` 默认 Turbo 为 **4 步**（对 8 节点降采样插值）；`pipeline.rs:156` 未在 Turbo 上拒绝/警告 `guidance > 1.0`。

4. **Base 模型动态时间偏移 `mu` 额外 clamp 偏离上游**
   - 参考：`common/schedulers/linear_scheduler.py:47-52` & `OminiX-MLX` `generate_qwen_image.rs:747-752` 对 `mu = m * seq + b` **不做 clamp**（`seq > 8192` 如 2048² 或 `< 256` 线性外推）。
   - 我方：`crates/rumlx-image/src/scheduler.rs:82` 执行 `.clamp(config.base_shift, config.max_shift)`，导致分辨率 >1448²（如 2048²，16384 tokens）时 sigma 曲线与 `mflux`/Diffusers 不一致。

5. **空负向提示词 (`negative_prompt: Some("")` / `" "`) 静默关闭 CFG**
   - 参考：`qwen_image_21_edit.py:132-133, 166` 允许 `guidance > 1` 配合 `negative_prompt=""`（`prompt_encoder.py:13` 转为 `" "` 编码）启用无条件引导。
   - 我方：`crates/rumlx-image/src/pipeline.rs:156-160` 用 `is_some_and(|s| !s.trim().is_empty())`，导致传入空串做无条件 CFG 时被静默忽略。

6. **DiT 缺失 `encoder_hidden_states_mask`（Padding Mask）路径**
   - 参考：`qwen21_transformer.py:84, 94-101, 379-399`（检测存在 padding token 时回退到带 `[1, 1, S, S]` block-causal + valid mask 的联合路径）。
   - 我方：`crates/rumlx-image/src/transformer.rs:605-684` 不支持 padding mask，是后续做 CFG `batch=2` 合并与批处理推理的前置阻塞项。

7. **图像 I/O 与分辨率边界细节**
   - **RGBA 透明输出缺失**：`qwen21_vae/vae.py:192` + `qwen_image_21_edit.py:248-255` 支持 4 通道 RGBA 透明 PNG 输出；我方 `vae.rs:724` 硬切 `[.., 0..3]` 丢弃 alpha 且 `encode_rgb_tensor_to_png` 仅支持 RGB。
   - **输入图预处理缺失 EXIF 方向校正与 Alpha 白底合成**：`3rd/mflux/src/mflux/utils/image_util.py:161-180` 执行 `open_oriented` + 透明像素合成白底；我方 `vae.rs:787-809` 直接 `load_from_memory -> resize_exact -> to_rgb8()`，手机竖拍图会旋转、透明 PNG 底色会暴露垃圾 RGB。
   - **宽高对齐 16 vs 32**：`qwen_image21_latent_creator.py:25-26` & `qwen21_layout.py:24-26` 要求宽高为 32 倍数（edit 布局要求 `target_tokens % 4 == 0`）；我方 `config.rs:702` & `pipeline.rs:111-113` 对齐到 16。
   - **`image_strength` 定义与取整差异**：我方 `scheduler.rs:140-154` 采用重绘强度语义（`round(steps * (1 - strength))`，对齐 `qwen_image_21_edit.py:143` 的 `strength`，但与 `mflux` txt2img `config.py:119-133` 的保留强度语义相反；且 `round` vs `int(floor)` 与 `max(1, ...)` 在边界步数有 1 步差异）。
   - **Edit timestep 精度对齐**：`qwen_image_21_edit.py:218` 复现 diffusers `(sigmas[t] * 1000).astype(bf16) / 1000`；我方 `transformer.rs:645` 直接传 F32 `sigma`（与 `qwen_image_21.py` 一致）。
   - **LoRA 与 ControlNet 未接入**：`mflux` 在 `qwen21` 完整支持 LoRA 烘焙/运行时叠加（`qwen21_lora_mapping.py`）与 `Fun-Controlnet-Union`（`variants/controlnet/`），我方尚未实现。

---

# 第三部分：Audio — TTS / ASR / Audio-IO（`rumlx-tts` + `rumlx-asr` + `rumlx-audio-io` vs `3rd/mlx-audio` & `3rd/OminiX-MLX`）

完成音频（TTS + ASR + Audio-IO + 共享 MLX 层）逐行性能与推理步骤对标审计（只读，未改任何文件）。对照对象：`3rd/mlx-audio`（`fish_drama3/`、`fish_s1_dac/`、`cohere_asr_v2/`、`cohere_asr/`、`lm/models/`、`dsp.py`）与 `3rd/OminiX-MLX`（`qwen3-tts-mlx/`、`qwen3-asr-mlx/`、`gpt-sovits-mlx/`、`mlx-rs-core/`），并核验实盘模型配置 `fish-audio-drama-3-4bit/config.json` 与 `cohere-transcribe-2.0-8bit/{config,processor_config,model.safetensors.index}.json`。

---

### 一、TTS（`crates/rumlx-tts/` + 共享 `rumlx-mlx`）对标审计

**已齐平项**：`reference-bracket-v1` 逐段分词与 `(pinned, latest)` 跨块历史（`drama3.py:271-336,514-541` ↔ `model.rs:547-645,999-1142`）；`chunking.py` 300B/3-speaker/不可切跨度（`chunking.rs:8-393`）；GPU 侧全链 Top-K/Top-P + RAS 16 帧采样（`sampling.rs:17-112`）；64 帧因果 DAC `streaming_step` 与加载期 WeightNorm 折叠（`codec.rs:24-51,209-326,765-803`）；4/8-bit 混合 `QuantizedLinear` / `SwitchLinear(gather_qmm)` 与 `SORT_THRESHOLD=64` 专家排序（`moe.rs:11,104-227`）。

**缺失优化与 Bug/缺失步骤（按优先级）**：

1. **[P0 正确性 Bug] EOS 静音尾帧 `<|semantic:0|>` 爆音抑制失效**
   - 对照：`drama3.py:454-464` 遇 `eos_id` 直接 `return` 丢弃 `held` 尾帧（仅跑满 `max_frames` 未遇 EOS 时才 `yield held`）；我方 `crates/rumlx-tts/src/model.rs:1085-1087,1126-1128` 遇 EOS `break` 后落入 `1126` 行重新将 `held` 推入 `codes`。
   - 方案：遇 EOS 时先置 `held = None;` 再 `break`。

2. **[P0 内存/性能 Bug] DAC 流式状态切片锁死上一块 64 帧全部激活（峰值翻倍 ~8 GiB）**
   - 位置：`crates/rumlx-tts/src/codec.rs:225`（`CausalConv1d::buffer`）、`321`（`CausalConvTranspose1d::overlap`）、`796-797`（`WindowLimitedTransformer::cache`）均为指向整块大张量 `[1, 96..768, 16384..131072]` 的未物化 `Slice`，且 `codec.rs:1499-1500` 仅 `flat.eval()?`，导致上一块 ~4 GiB 激活在下一块计算期间无法释放；另 `eval_folded_weights`（`codec.rs:1424-1433`）漏掉了自建 `freqs_cis`（`codec.rs:714`）。
   - 方案：三处状态切片均加 `.contiguous()?`，并在 `decode_frames_chunked`（`codec.rs:1500`）与 `flat` 合并单次 `eval()`；加载期同时 `eval` `freqs_cis`。

3. **[P0 内存/性能 Bug] VoicePrefixSnapshot 与 Prefill 用 `fetch()` 漏物化底层 KV 缓冲 + 首次 Miss 双倍深拷贝**
   - 位置：`crates/rumlx-tts/src/backbone.rs:62-66`、`voice_cache.rs:95-98,133-136`、`model.rs:716-721` 调 `c.fetch()?`（每块多建 23 个 `Slice` 且不直接物化 `KvCache::keys/values`，而 `crates/rumlx-mlx/src/nn/cache.rs:57-64` 已有 `KvCache::collect_eval_arrays`）；`model.rs:802-816` 首次 miss 时 `capture()` 深拷贝+`eval` 53 层后又立刻 `snapshot.restore()` 二次深拷贝+`eval` 53 层并丢弃已 prefill 好的 live cache，且 `813` 行 `get_mut` 多计 1 次假 hit。
   - 方案：全部改用 `KvCache::collect_eval_arrays`；miss 时 `capture` 存缓存后直接返回已有 `(backbone_caches, tower_caches)`，写入时用 `peek_mut` 不污染统计。

4. **[P1 核心吞吐] 缺失 `mlx_compile` 绑定与关键融合 Metal 核（SwiGLU / Snake1d / Residual-RMSNorm / 采样图）**
   - 参考：`mlx-c` 已有 `mlx_compile`（`crates/rumlx-mlx/mlx-sys/csrc/mlx-c/mlx/c/compile.h:36`），`mlx-audio` 在 `lm/models/activations.py:10-12`（`swiglu`）、`qwen3_next.py:59-63`（`_precise_swiglu`）、`gated_delta.py:10-12`（`compute_g`）、`fish_qwen3_omni/fish_speech.py:362` & `lm/sample_utils.py:130-279`（编译采样）大量使用 `@partial(mx.compile, shapeless=True)`；`OminiX-MLX` 在 `mlx-rs-core/src/metal_kernels.rs:11-18,268` 实现 `fused_swiglu`（10-12× 提速）、在 `qwen3-tts-mlx/src/metal_kernels.rs:16-24,30-73,141-323` 实现 `fused_snake_beta` 与 `fused_residual_rmsnorm`（`speech_tokenizer.rs:85,244,249`）。
   - 我方：`crates/rumlx-mlx/src/` 完全未封装 `mlx_compile`；`ops.rs:890-905` `silu` 2 核、`gelu` 6 核；每帧 40×2+13=**93 处**未融合 SwiGLU（`moe.rs:45,210,218`, `tower.rs:185`）；`codec.rs:355-360` `Snake1d` 5 核未融合（64 帧末两级 15 次调用产生 ~3.75 GiB 额外 DRAM 读写）；`sampling.rs:17-112` 每帧 11 次采样（主+RAS+9 码本）发 ~220 个未编译小核；`deltanet.rs:317-323` `compute_decay` 8 核且每步重算常量 `-exp(a_log)`/`dt_bias.f32`（30 层 = 240 核/帧）。
   - 方案：(a) `rumlx-mlx` 暴露 `mlx_compile`（含 `shapeless` 与 random state 传递）编译 `compute_g`、采样、`_precise_swiglu`；(b) 在 `crates/rumlx-mlx/src/kernels/` 新增 `fused_swiglu`、`fused_snake1d`、`fused_residual_rmsnorm` 三个 `MetalKernel`；(c) `GatedDeltaNetLayer::from_parts` 加载期预计算 `-exp(a_log.f32)` 与 `dt_bias.f32`。

5. **[P1 核心吞吐] `GatedDeltaNetLayer` 4 处低效偏离 `qwen3_5.py`（每帧多 ~450 核 & 2× 带宽）**
   - 对照：`qwen3_5.py:148-181` & `gated_delta.py:202-203` 原生 NLC `conv1d`、`mx.contiguous` 存 `conv_state`、`mx.fast.rms_norm` 单核 L2 归一化、保持 `q/k/v/y` 为 BF16（`InT=bfloat16, StT=float32`）。
   - 我方：`crates/rumlx-mlx/src/nn/deltanet.rs:59-64,198-199,214-217,266,286-313` + `kernels/mod.rs:89-99`：(1) `causal_conv1d` 两次 `transpose_axes([0,2,1])`，`L>1` 预填手写 4-tap 切片循环而非原生 `ops::conv1d(groups=conv_dim)`，`conv_state`（`294` 行）未 `contiguous()` 且未随 `model.rs:923-932` `async_eval` 刷新；(2) `l2_norm_f32` 用 6 个未融合 F32 算子代替 `fast::rms_norm`；(3) 强转 `q/k/v` 为 F32 使 Metal 核以 `InT=float32` 跑（带宽翻倍）；(4) `kernels/mod.rs:99` 在 `ensure_row_contiguous=true` 下仍对 6 输入冗余调 `.contiguous()?` 且每步堆建 `t_arr`。
   - 方案：改为原生 NLC `conv_state: [B, K-1, conv_dim]` + `ops::conv1d` + `contiguous()`；`q/k` 改 `fast::rms_norm(x, None, 1e-6 * inv_scale^2)` 保留 BF16 `InT`；去掉 `kernels/mod.rs:99` 冗余 `.contiguous()`。

6. **[P1 核心吞吐] `FishS1Dac` 全程 NCL↔NLC 60+ 次无谓转置 + `PointwiseConv1d` 未走 GEMM + RoPE 12-op 手写**
   - 对照：`3rd/OminiX-MLX/qwen3-tts-mlx/src/speech_tokenizer.rs:33-188` 全程 MLX 原生 NLC `[B, T, C]` 零转置，ConvNeXt pwconv 直走 `matmul`。
   - 我方：`crates/rumlx-tts/src/codec.rs:130-138,185-193,276-292,355-360,404-415,453-477,750-762` 每个 conv/transconv/ConvNeXt/Transformer 均来回 `swapaxes(1,2)`（单次 64 帧解码 ~60 次大张量转置）；`PointwiseConv1d`（`133` 行）走 `conv1d(k=1)` 而非 `matmul`；`apply_rotary_emb`（`453-477` 行）12 个独立 op 而非 `fast::rope(traditional=true, base=10000.0)`（或加载期预拆 `f_cos/f_sin`）；`VectorQuantize::encode`（`864-872` 行）每次重算常量 `cb_norm`。
   - 方案：DAC 统一 NLC 布局（`Snake1d` 改 `[1,1,C]` 配 `fused_snake1d`），`PointwiseConv1d` 改 `matmul`，`DacAttention` 改 `fast::rope`（若 checkpoint `freqs_cis` 为 BF16 则加载期预拆 `cos`/`sin`），编码期预归一化 `cb_norm`。

7. **[P1 核心吞吐] `MoeLayer` 路由强转 F32 & QKV/Gate-Up 投影未合并（每帧省 123 次 matmul 调度）**
   - 对照：`qwen3_next.py:335-346`（router 与加权和均保持 BF16，仅 softmax `precise=True`）；`3rd/OminiX-MLX/qwen3-tts-mlx/src/talker.rs:37-65`（合并 `qkv_proj` 单次 `quantized_matmul`）。
   - 我方：`crates/rumlx-mlx/src/nn/moe.rs:333-341` 对 BF16 dense router 每步把 `[256, 2048]` 权重与 `x` 转 F32 再转置 matmul，`366-370` 把 `[B, L, 8, 2048]` `expert_out` 全转 F32 加权再转回 BF16；且实测 `fish-audio-drama-3-4bit/config.json` 中每组同量化：`BackboneFullAttention` `q/k/v`（`backbone.rs:158-175`，10×3→10）、`GatedDeltaNet` `in_proj_qkv+in_proj_z` & `in_proj_a+in_proj_b`（`deltanet.rs:192-195`，30×4→60）、`SharedMlp` `gate+up`（`moe.rs:43-44`，40×2→40）、`TowerMlp` `w1+w3`（`tower.rs:185`，13×2→13）均未在加载期沿 axis 0 合并。
   - 方案：`moe.rs` 路由 matmul 与专家加权和保持输入精度（仅 top-k softmax `precise=true`）；`QuantizedLinear`/`Linear` 新增 `concat_out_features` 加载期融合同组 QKV / Gate-Up 投影。

8. **[P1 延迟/内存] TTS 杂项：参考音频双重解码、流式 DAC 串行停顿、`speaker_tag` 击穿缓存、加载无 `F_NOCACHE`、长生成无周期 `clear_cache`**
   - `crates/rumlx-tts/src/server.rs:937-946` + `model.rs:766-768`：有 `ref_audio` 时请求层 `validate_reference_audio_limits` 先全量 symphonia 解码一次，即便命中 `voice_cache` 仍每次重复解码，miss 时又解码第二次！应优先查字节哈希缓存，miss 时一次解码同时完成限长与 PCM 输出。
   - `crates/rumlx-tts/src/model.rs:1064-1117`：流式模式在 `next_pending` 已 `async_eval` 后同流同步 `decode_codes_chunked` 打断流水线（参考 `fish_qwen3_omni/fish_speech.py:969,1048` 异步 `async_eval(audio)`），且 `1147-1153` 双层 `.chunks(decode_chunk_size)` 冗余；长 1024 帧循环内缺类似 `lm/generate.py:358-359` / `OminiX-MLX/mlx-rs-core/src/memory.rs:133-187` 的周期 `clear_cache()`（如每 256 帧）。
   - `crates/rumlx-tts/src/server.rs:851` + `model.rs:982-983`：`speaker_tag`/`voice` 哈希进缓存 key 却从未注入 `build_frames`，造成无意义缓存失效；另缺 `drama3.py:496-499` 对 `instruct` 参数的显式 400 拒绝。
   - `crates/rumlx-mlx/src/quant.rs:153-155,535-544` + `model.rs:413`：`SafetensorsLoader::open` mmap 22.5 GiB 分片未设 `fcntl(fd, F_NOCACHE, 1)`，且因无 `model.safetensors.index.json` 会连带 mmap `codec.safetensors` 后又在 `424` 行二次打开，导致 36 GB 机器加载期 UBC 与 MLX Wired 双倍驻留。

---

### 二、ASR（`crates/rumlx-asr/` + `crates/rumlx-audio-io/`）对标审计

**已齐平项**：8× 深度可分离 Conv2D Subsampler + 48 层 Macaron Conformer/RoPE/QK-Norm/GLU-Depthwise-BN（`conformer.rs:341-1009`）；8 层 Decoder 8Q/4KV Self-Attn + 8Q/8KV 无 RoPE 一次性预计算缓存 Cross-KV（`decoder.rs:20-299,509-523`）；GPU `argmax_axis` 避免拷回 16384 logits（`model.rs:544-545`）；35s 能量静音窗口切块（我方 CPU 扫描优于 `cohere_asr_v2.py:505-508` 循环 `.item()`！）与 CJK 无空格拼接（`model.rs:153-223`）；Prompt 构造 `[13764, <|startofcontext|><|startoftranscript|><|pnc|><|{mode}|><|{lang}|>]`（`model.rs:119-148`）；L8 CTC + L24 膨胀 Conv1D `[1,2,4,8]` 对齐（我方 `model.rs:304-308` 缓存 `WordAligner` 优于 `cohere_asr_v2.py:534` 每块重建，且 `alignment.rs:362-366` 提前裁剪有效帧）。

**缺失优化与 Bug/缺失步骤（按优先级）**：

1. **[P0 正确性/内存 Bug] `max_raw_samples` 写死 16k 上限误杀 48 kHz 音频 + 长音频循环漏 `clear_cache()` + 默认模式偏移**
   - 位置：`crates/rumlx-asr/src/model.rs:235-241,253-259` 将 `max_raw_samples` 传成 `max_mono_samples`（28.8M），48 kHz 源音频 10 分钟即触发 `413`（设计上限为 30 分钟）；
   - 位置：`crates/rumlx-asr/src/model.rs:473-607` 多块循环内从未调用 `rumlx_mlx::clear_cache()`（对比 `cohere_asr.py:970` 每 batch 清理），30 分钟 50+ 块不同长度缓冲在 MLX cache 累积；
   - 位置：`crates/rumlx-asr/src/model.rs:49` & `server.rs:42` 默认 `transcript_mode = "clean"`，而 `cohere_asr_v2.py:459` 与 `processor_config.json:56` 默认均为 `"verbatim"`。
   - 方案：`max_raw_samples = max_mono_samples.saturating_mul(3)`；每块（或每 batch）末调 `clear_cache()`；确认并统一默认 `transcript_mode`。

2. **[P1 核心吞吐 — 解码 1.5–2×] Decoder 缺 `async_eval` 双缓冲/多步异步同步 + Prefill 算了 6 倍冗余 LM Head**
   - 对照：`lm/generate.py:349-361`（`async_eval` 双缓冲）、`cohere_asr.py:880,893-910`（prefill 仅对末行 `hidden[:, -1:, :]` 算 `lm_head`，且每 `sync_interval=16` 步才同步一次 EOS 标志，消除逐 token 同步停顿）。
   - 我方：`crates/rumlx-asr/src/model.rs:529-551` 每步同步 `next_tok_arr.item_u32()?`；`crates/rumlx-asr/src/decoder.rs:549-561` prefill 对全部 6 个 prompt token 乘 `[16384, 1024]` 词表矩阵再在 `model.rs:540-543` 丢弃前 5 行。
   - 方案：`decoder.rs:549` 改为仅对末行 `hidden[:, -1:, :]` 执行 `embed_tokens.as_linear`；贪心循环改为 `async_eval` 双缓冲或 `K=8/16` 步异步推进（`token_steps` 在 GPU 累积，每 `K` 步一次性检查 EOS 并截断）。

3. **[P1 核心吞吐 — 长音频 3–5×] 缺失长音频多块 Batched Decode**
   - 对照：`3rd/mlx-audio/mlx_audio/stt/models/cohere_asr/cohere_asr.py:828-973`（按长度排序 + `max_safe_bytes` 自适应 `batch_size` + 批解码 + `sync_interval=16`）、`3rd/OminiX-MLX/qwen3-asr-mlx/src/model.rs:701-890`（`transcribe_batch` 摊薄 B=1 权重带宽瓶颈）。
   - 我方：`crates/rumlx-asr/src/model.rs:473-607` 对多块音频严格 `B=1` 顺序解码，每块重复扫描 8 层解码器权重。
   - 方案：长音频切块后按 `B=4..8`（受 `ASR_RUNTIME_WORKSPACE_BYTES` 约束）收集编码 `memory` + `attn_mask`（右填充），批量进入 `CohereDecoder` 配合 `finished` mask 与 `sync_interval=16` 并行贪心解码（`word_timestamps=true` 时同步保留各块 L8/L24 捕获态逐块对齐）。

4. **[P1 编码器/解码器核优化] QKV/Gate-Up 合并、Pointwise Conv1D→GEMM、BatchNorm 折叠、融合核与 Encoder 异步物化**
   - `crates/rumlx-asr/src/conformer.rs:631-642,326-327` & `decoder.rs:188-202,219-236`：核实 `cohere-transcribe-2.0-8bit/model.safetensors.index.json` 全部线性层均为 `8-bit affine gs=64`，加载期可合并 Encoder `q/k/v`（48×3→48）、`ff1/ff2` `gate/up`（96×2→96）与 Decoder self `q/k/v` + cross `k/v` + mlp `gate/up`（每块少 144 次 QMM，每 token 少 24 次 QMM）；
   - `crates/rumlx-asr/src/conformer.rs:693-726,777,791`：`pointwise_conv1`/`pointwise_conv2` 为 `k=1` 稠密 BF16，改为直走 `matmul`（48×2=96 次 GEMM 替代通用 `conv1d`）；
   - `crates/rumlx-asr/src/conformer.rs:238-280,788-790`：`BatchNorm1dInference` 可加载期预融合 `fused_bias = bias - running_mean * inv_std_weight`（或直接折叠进前驱 `depthwise_conv` weight/bias，消除 48 层 BN + 96 次 BF16↔F32 转换）；且 `conformer.rs:46-48,153-155,251-252` 加载期应 `eval()` 转置/派生权重；
   - `crates/rumlx-asr/src/conformer.rs:996-998`：每 8 层同步 `x.eval()?` 改为 `async_eval(&[&x])` 实现构图与执行重叠；并接入 `fused_swiglu` / `fused_residual_rmsnorm`（覆盖 104 处 SwiGLU 与 216 处 Residual+RMSNorm）。

5. **[P1 对齐头 150× 减算/减拷贝] L8 CTC `WordTimestampHead` 投影并拷回全量 14,965 类（26.2 MiB）**
   - 位置：`crates/rumlx-asr/src/alignment.rs:146-173,368` + `model.rs:568-578` 对全部 14,965 类跑 `conv1d(k=1)` 并整张 `to_vec_f32()`（438×14965×4 ≈ 26.2 MiB）拷回 CPU，但 `ctc_spans`（`alignment.rs:643-661`）仅索引文本中 ~50–150 个唯一 label + `blank`；另 `alignment.rs:91-109,214-244` 懒转 F32 权重加载期未 `eval()`，`681-694` 扫描为 $O(L \cdot T)$。
   - 方案：先在 CPU 完成文本→`unique_labels + blank` 映射，在 GPU 侧对 `timestamp_head` 权重 `[14965, 1280]` 按 `unique_labels` `take_axis` 后用 `matmul` 仅投影 ~100 类，仅拷回 ~175 KiB（**150× 降算 + 150× 降传输**）；尾段 span 提取改单趟 $O(T)$；加载期 `eval()` 全部 F32 对齐权重。

6. **[P2 音频前端与重采样（`crates/rumlx-audio-io/`）] 逐块重建 FFT/滤波器组、未走 GPU rFFT、重采样高频堆分配**
   - 对照：`cohere_asr/audio.py:17-25,107-149` + `dsp.py:39-50,438-441`（缓存 `window`/`fb` + GPU `as_strided` + `mx.fft.rfft` + `matmul`）；`OminiX-MLX/qwen3-asr-mlx/src/audio.rs:32-66,205`（缓存 `MelFrontend`、`FftFixedInOut`）；`gpt-sovits-mlx/src/audio/stft_gpu.rs:76`（GPU `rfft`）。
   - 我方：`crates/rumlx-audio-io/src/mel.rs:282-290` 每 35s 块重复构造 Hann 窗、Slaney 滤波器组与 `FftPlanner::plan_fft_forward(512)` 且单线程 CPU 复数 FFT（而 `crates/rumlx-mlx/src/ops.rs:1884` 已有 `fft_rfft`，`mlx-c/ops.h:151` 已有 `mlx_as_strided`）；`crates/rumlx-audio-io/src/resample.rs:81,88-96` 每次新建 256×128 sinc 表且每 1024 采样用 `resampler.process` 堆分配 `Vec<Vec<f32>>`（30 分钟 48k 音频触发 ~8.4 万次堆分配）。
   - 方案：(a) `mel.rs` 抽 `MelExtractor` 缓存 `window`/`filterbank`/`fft`，或在 `rumlx-asr` 增加基于 `ops::fft_rfft` + `as_strided` + GPU `matmul` 的零拷 GPU Mel 前端；(b) `resample.rs` 改 `process_into_buffer` 复用输出缓冲（并支持 `FftFixedInOut` 理性采样比快路径）；(c) 顺序编码时可把下一块 Mel 预处理与当前块 GPU 解码重叠。

---

### 三、建议落地实施排序（ROI 从高到低）

- **Phase 1（P0 立即止血，改动极小）**：修 TTS EOS `held` 爆音（`tts/model.rs:1085,1126`）；DAC 状态 `.contiguous()` + 合并 `eval`（`tts/codec.rs:225,321,796,1500`）；TTS KV 用 `collect_eval_arrays` + 去 miss 二次拷贝（`tts/{backbone,voice_cache,model}.rs`）；ASR `max_raw_samples * 3` + 块尾 `clear_cache()`（`asr/model.rs:240,258,607`）；`SafetensorsLoader` 加 `F_NOCACHE`（`mlx/quant.rs:153`）。
- **Phase 2（P1 最大吞吐跃升，2–5×）**：(1) `rumlx-mlx` 补 `fused_swiglu`、`fused_snake1d`、`fused_residual_rmsnorm` + `mlx_compile` 绑定；(2) `GatedDeltaNetLayer` 改原生 NLC `conv1d` + `fast::rms_norm` + BF16 `InT` + 常量预计算；(3) `FishS1Dac` 全链路原生 NLC + `PointwiseConv1d→matmul`；(4) `CohereAsr` 解码加 `async_eval`/16 步异步同步 + Prefill 末行 LM Head + 长音频 Batched Decode + L8 CTC 唯一标签稀疏投影。
- **Phase 3（P1/P2 深度精调）**：加载期 QKV/Gate-Up 权重合并（TTS & ASR）；Conformer `pointwise_conv→matmul` & BN 折叠；`rumlx-audio-io` 缓存 FFT/GPU rFFT Mel + `resample` 零分配缓冲；TTS `ref_audio` 去双重解码 & `speaker_tag` 语义闭环。

---

# 第四部分：Video（`rumlx-video` + `rumlx-metal` vs `3rd/h3metal` & `inf/h3-metal` & `3rd/mmh3`）

已完成 `crates/rumlx-video/` 与 `crates/rumlx-metal/` 对标全部 3 个参考项目（`3rd/h3metal`、`inf/h3-metal` ~18.2s 热跑 / ~40GB、`3rd/mmh3`）的逐行源码只读深度性能优化审计（严禁改文件，所有路径、行号、函数名与参数均逐一核验）。

## 基准现状与架构澄清
- **已数学对齐的核心路径**：FastH3 4-step sigma shift（`modulation.rs:56-65` 对齐 `h3_host.c:168-169`）、3D RoPE 与立体声 1D 坐标映射（`dit.rs:87-173` 对齐 `h3_host.c:242-322`）、SwiGLU `[up, gate]` 半区顺序（`ops_vae.metal:170,528`）、VSA 线性 coarse gate（`vsa_attn.metal:494` 对齐 `mmh3-core/src/dit/vsa.rs:258`）、Video/Audio VAE `latents_mean/std` 反归一化与 AudioVAE WeightNorm 折叠（`audio_vae.rs:514-548`）。
- **三方源码一致证实的架构事实**：
  1. **VideoVAE Decoder** 为 **36 层 ViT**（`H=32, D=64, hidden=2048, FFN=8192, patch 4×16×16`），仅 Encoder 为 6-level Causal 3D CNN；仓内 `ops_vae.metal:632-784` 的 `bf16_vae_ops`（Conv2d/Conv3d/GroupNorm）**生产零调用**。
  2. **AudioVAE** 为 BigVGAN 32kHz 立体声 800× 上采样解码器（`rates=[5,5,2,2,2,2,2]`, 12-tap anti-alias SnakeBeta）。
  3. **TextEncoder** 三方均仅用单一 **Qwen3-VL-32B 前 50 层 (`hidden_states[50]`)**，**无** ByT5/Gemma3/CLIP/LLaMA 双编码器，无 chat/system template 或 `crop_start`，跳过 final RMSNorm，接 DiT 内置 2-layer TokenRefiner（`dit.rs:895` 已实现）。

---

## P0（显著速度瓶颈 / 缺失关键优化或正确性缺陷，预估节省数秒至数十秒或决定画质/OOM）

### P0-1. [维度1: Metal GEMM & NAX] 固定单一 `64×128` NAX Tile、缺失 Split-K、寄存器分片 NAX、Morton 扫描与跨算子核融合
- **参考源码**：
  - `3rd/h3metal/kernels/gemm.metal:42-261` + `h3metal/ops.py:124-174` + `h3metal/dit.py:301-315`（8 种权重格式含 `H8/H4/H4G`、编译期宏特化、`FAST_LAYOUT` 16B `float4` 缩放加载、长 K Split-K：`fc2 K=14336` 用 `(32,256,4)+ksplit=4/2`、`out K=7168` 用 `(32,256,4)+ksplit=2`、`qkv/fc1` 用 `(64,256,8)+swz=2`）
  - `inf/h3-metal/h3_shaders.metal:1049-1097,1938-2120,2322-2527,2582-2773,3587-3699` + `h3_gpu.m:3207-3515,4151-4290`（`h3_morton_decode_compact` 紧致 Morton 4×4 扫描、`128×128/128×256` + 静态 `full_k5376/full_k14336` + `local_scales` TG 缓存、单核融合 `QKV+Split+QK-Norm+3D RoPE`、`FC1+SwiGLU` 寄存器驻留融合、`gate_residual + next_AdaLN + INT8 quant` 跨子层融合，M5 Max 实测 119.3 TOPS）
  - `3rd/mmh3/crates/mmh3-metal/kernels/matmul.metal:152-232,584-770` + `ops.metal:656-665,761-960`（`mpp_int8_inside` 寄存器分片 16×32×16 NAX、128×128/8 SG/K=256 `unroll_count(4)` 零越界检查、交错 `SWIGLU` epilogue、`add_norm_pack` 三合一 + Radix-4 Hadamard、**`FRAGMENT_PAIRS` 探针让 M1–M4 on macOS 26 也跑 `mpp::tensor_ops`**）
- **rumlx 现状**：
  - `crates/rumlx-metal/kernels/gemm_nax.metal:25-28,43-76,104-128,350-436` 硬编码单一 `NAX_TM=64, NAX_TN=128, NAX_NSG=4, NAX_SWZ=4`，**零 Split-K**，epilogue 每元素做 4 次运行时分支（`has_bias/has_lora/has_residual/has_gate`）且 LoRA 退化为逐元素标量 `for (r=0..rank)` 循环（L56-64），无 `local_scales` TG 缓存，无 `H8/H4/F16` NAX 格式。
  - `crates/rumlx-metal/kernels/nax.h:1-102` 已实现 16×32×16 寄存器分片 `rumlx_nax::mma`，但**全仓 0 处调用（死代码）**。
  - `crates/rumlx-video/src/dit.rs:2205-2392`（`run_nax_int8_dit_block`）把 `to_q/to_k/to_v/to_gate_compress` 拆 **4 次独立 GEMM**（4 次读 `act_i8`）+ **2 次独立 `rope_f16`**；`fc1` 物化整块 `[S, 28672]` BF16 再由 `hadamard_rotate_quant_i8(SwiGlu)` 回读；`o_proj` 写回 F32 残差后紧接着重读做 `hadamard_rotate_quant_i8(RmsNormMod)`；`ops_vae.metal:37-46,174` 每元素现场跑 6 条整数哈希算 `hadamard_sign` 而非像 `h3metal/convert.py:14-16` 折叠进调制表/上游权重。
  - `crates/rumlx-metal/objc/metal_bridge.m:44` 硬锁 `arch_gen >= 10`，将 M1–M4（macOS 26）完全挡在 `mpp::tensor_ops` 之外。
- **改造方案**：
  1) 对齐 `dit.py:301-315` 与 `matmul.metal:584-770`，为 NAX GEMM 增加按形状特化 tile（`32×256`, `64×256`, `128×128`, `128×256`）、`K=14336/7168` Split-K、`mpp_int8_inside` 寄存器分片与 `local_scales` 缓存；
  2) 加载期拼接 QKV(+Gate) 并实现 3 大融合核：① `qkv_int8_split_qknorm_rope`（head-major 输出）② `fc1_swiglu_int8`（交错 16-row 或寄存器驻留消掉 `[S, 28672]` 写回）③ `gate_residual_adaln_hadamard_q8`（折叠随机符号 + Radix-4 WHT）；
  3) LoRA epilogue 改用 NAX 矩阵单元（`gemm.metal:211-229` / `matmul.metal:632-648`）；
  4) 移植 `runtime.swift:75-117` 的 `FragmentLayout` 探针解锁 M1–M4 on macOS 26。
- **预期收益**：NAX DiT 单步耗时再降 **35%–55%**（向 `inf/h3-metal` ~18.2s 热跑靠拢）；M1–M4（macOS 26）获得 **2–3×** 线性层提速。

### P0-2. [维度2: Attention & VSA] VSA 与 Dense FlashAttention 停留在 Metal 3.1 `simdgroup_half8x8`（无 NAX / 无 INT8 QK）、存在 8×8 对角矩阵乘缩放缺陷与 $O(T^2)$ 粗选
- **参考源码**：
  - `inf/h3-metal/h3_shaders.metal:57-86,4521-4684` + `h3_gpu.m:1746-1832`（`h3_vsa_fine_bf16` 使用 Metal 4 NAX `mpp::tensor_ops::matmul2d(RQ=16, BK=64, D=128)` + `reduce_rows` + `exp2(scale_log2)` + 寄存器标量 `oct[e]*=alpha`；`h3_vsa_pool_bf16`/`broadcast` 用 `ushort4/float4` 向量化；head-major 布局）
  - `3rd/h3metal/kernels/attention.metal:70-394` + `ops.metal:365-468` + `docs/design.md:108-207`（寄存器分片 NAX + **INT8 Q/K 128-pt Hadamard 旋转量化评分 `QK8=1`** + **TG 双缓冲 `DB=1`** + `PVORDER=1` + **`VX=1` 惰性重缩放 softmax (`SLACK=8.0`)** + 10 SG，实测 2048px 注意力 **37.5ms→24.8ms (-34%)**，达硬件峰值 81%–85%）
  - `3rd/mmh3/crates/mmh3-metal/kernels/matmul.metal:237-571` + `ops.metal:1277-1351`（`mpp_sparse_attention_int8_128`/`mpp_sparse_attention_128` 支持 VSA + Sol-Attn + VEDA，零 TG 内存全寄存器驻留；`vsa_select` 用 **32-bit 逐位基数阈值筛选 $O(32\cdot T/256)$**）
- **rumlx 现状**：
  - `crates/rumlx-metal/kernels/vsa_attn.metal:279-664` 编译在 `rumlx_base.metallib`（`-std=metal3.1`），在 M5/M6 上仍走旧 **`simdgroup_half8x8`**（仅为 NAX 峰值一半），无 INT8 QK、无双缓冲 KV、无 `exp2(scale_log2)` 与惰性 rescale，token-major 跨头非合并访存；
  - **严重微架构缺陷**（`vsa_attn.metal:416-441`）：每当 chunk 出现 `!all_zero_alpha && !all_one` 时，竟在 TG 内存构造 8×8 对角阵并执行 `D/8=16` 次 FP32 `simdgroup_multiply_accumulate` 来给 `o_frag` 做标量行缩放！
  - **`vsa_coarse_select` 复杂度退化**（`vsa_attn.metal:220-232`）：使用 **$O(T_{\text{video}}^2)$ 两重循环**算每块 rank（768p 124f $T=528$ 单层约 8.3M 次比较/头），且 `vsa_pool_qkv_*`（L83-113）为标量逐元素读取。
- **改造方案**：将 NAX 版 `vsa_fine_nax` 与 `flash_attn_dense_nax`（基于 `nax.h` 或 `matmul2d(16,64,128)`）编入 `rumlx_nax.metallib`，支持 **INT8 Q/K (+128-pt QK-WHT)** + `exp2(scale_log2)` + 寄存器直乘缩放 + `VX` 惰性重缩放；将 `vsa_coarse_select` 改为 `mmh3` 32-bit 逐位基数 top-k（`ops.metal:1298-1331`）与 `ushort4/float4` 向量化 pooling；在 Metal 3.1 fallback 路径消除 8×8 对角矩阵乘缩放。
- **预期收益**：M5/M6 注意力阶段提速 **2–3.5×**（单步省数秒）；长视频高分辨率 VSA 路由阶段降时 **5–10×**。

### P0-3. [维度3: 流式双缓冲 IO+Compute] 全局锁死锁后台 IO 线程 + 2 槽块尾同步排空 + 强制回落 BF16 流式
- **参考源码**：
  - `3rd/mmh3/crates/mmh3-metal/src/streaming.rs:29-31,220-273,392-442` + `mmh3-core/src/streaming.rs:25-29`（**3-region 无锁异步环** + **8 线程 × 16 MiB 分片并发 `pread` + 4 MiB 区间合并** + `newBufferWithBytesNoCopy` Deallocator 回调自动归还槽位，零块尾 `sync`）
  - `inf/h3-metal/h3_dit.c:748-763,793-913,2864-2942` + `h3_text_encoder.c:124-143`（`compare_stream_sources` 按 `(file, offset)` 排序顺序读、8 线程并发 pread、3 槽深度、1D norm 全常驻、步尾 block 49 wrap-around 预取 block 0）
- **rumlx 现状**：
  - **严重锁竞争缺陷**：`crates/rumlx-metal/src/streaming.rs:734-742`（`StreamedBlockGuard::with_slot`）在整个闭包执行期间持有全局 `StreamerShared` `Mutex`，而 `crates/rumlx-video/src/dit.rs:2613,2687,2753,2808,2832` 在锁内执行 `streamed_dit_linear`（MPS 路径更在锁内跑 `stream.sync()` L2938 和 150–308 MiB CPU BF16→F16 转换！），直接卡死后台唯一 IO 线程（`streaming.rs:486,514,688,704`），**IO 与计算实质串行**！
  - `streaming.rs:448-453,651-683` 仅 **1 个 IO 线程 + 2 槽 ring**；`dit.rs:1940-1961` 未按文件偏移排序；`dit.rs:2830,2854` 每块末尾强制 `stream.sync()` 排空 GPU；`dit.rs:811-815,1649` 在 `TwoBlockStream`/`NaxInt8Hybrid` 尾部强制流式读 **BF16**（每块 ~808 MiB，2× INT8 带宽）；每块每步重新分配 2 个 `norm_q/norm_k` buffer（L2576-2585）；无步尾折返预取 block 0。
- **改造方案**：拆出槽位指针/元数据脱离全局 `Mutex`（仅状态位加锁）；升级为 **3 槽 + 8 线程并发分片 `pread` + 偏移排序区间合并**；用 Metal completion handler 释放槽位消除块尾 `sync()`；支持 INT8 块流式与 1D norm 预常驻、步尾折返预取。
- **预期收益**：DiT 流式与 Hybrid 路径单步耗时降 **2–4×**，SSD 读取量减半。

### P0-4. [维度3: CommandBuffer 批编码 & Sync] MPS/流式路径每块 2–10 次 GPU-CPU 停顿 + CPU 标量 SwiGLU/Residual + 无缓存 `MPSMatrixMultiplication`
- **参考源码**：
  - `inf/h3-metal/h3_dit.c:221-232,2700-2741,2963-2978,3330-3502` + `h3_gpu.m:2617-2694`（全步零主机往返：GPU `fused_patch_pack`/final slice/`h3_gpu_euler_bf16`；M1–M4 用缓存 **MPSGraph** 原生支持 **BF16 Linear & SDPA**）
  - `3rd/mmh3/crates/mmh3-metal/native/runtime.swift:35,138-178,653-706`（`inFlightLimit=2` 异步双缓冲提交；`ctx.products[key]` 缓存 `MPSMatrixMultiplication` 且支持 FP16 输入→**FP32 输出**）
- **rumlx 现状**：
  - `crates/rumlx-video/src/dit.rs:2395-2525`（`run_mps_fp16_dit_block`）：每块 **3 次 `stream.sync()`**（L2489, 2508, 2523 = **150 sync/step, 600/clip**），竟在 Rust 单线程 CPU 跑 `exp()` SwiGLU（L2509-2520，明明 `ops_vae.metal:520-542` 已有 GPU `swiglu_*`！）与 `gated_residual_add_cpu`（L3014-3034）！
  - `dit.rs:2528-2857`（`run_streamed_dit_block`）：NAX BF16 每块 **2 次 sync**（L2775 CPU SwiGLU + L2830），MPS 路径每块 **10 次 sync**（`streamed_dit_linear` L2938 ×7 + L2732, 2775, 2854 = **500 sync/step**）！
  - 最快驻留 `run_nax_int8_dit_block` 每步仍有 3 次主机同步（L1532 输入拼接、L1836 输出切片、L1889 CPU VSA restore/unpatchify/Euler）。
  - `crates/rumlx-metal/objc/metal_bridge.m:445-497`（`rumlx_metal_stream_mps_gemm`）每次调用关闭 compute encoder、重建 `MPSMatrixMultiplication` + 6 个 descriptor/matrix 对象，且仅支持 FP16→FP16 / F32→F32（无 FP16→F32、无原生 BF16 MPSGraph）；`device.rs:499-521` + `metal_bridge.m:230-260` 每次 dispatch 堆分配 `CString`+`Vec`+`NSString` 并加 `@synchronized`。
- **改造方案**：新增 GPU `gated_residual_add_f32`、`swiglu_f32_to_{f16,bf16}`、GPU `patch_pack/vsa_reorder/euler_step`；缓存 `MPSMatrixMultiplication` 并支持 FP16→FP32（或缓存 BF16 `MPSGraph` 供 M1–M4 使用）；预解析 `PipelineHandle` 消除每次 dispatch 字符串查表与堆分配。
- **预期收益**：M1–M4 MPS 驻留提速 **2–3×**，流式路径提速 **1.5–2×**，NAX 驻留省 ~150–300ms/clip。

### P0-5. [维度3: AudioVAE] 全链路主机往返：127 次 CPU SnakeBeta + 136 次 CPU im2col/col2im + 136 次 `stream.sync()` & 临时 Buffer 分配
- **参考源码**：
  - `inf/h3-metal/h3_audio_vae.c:493-638` + `h3_gpu.m:1985-2091,2347-2375` + `h3_shaders.metal:836-875`（缓存 MPSGraph Conv1d/ConvTranspose1d + GPU `h3_alias_free_snake_f32`/`h3_add_scaled_f32`/`h3_clip_f32`，每 stage 仅 1 次 submit，全程驻留 GPU）
  - `3rd/mmh3/crates/mmh3-metal/src/audio_vae.rs:25-145` + `kernels/ops.metal:432-503`（GPU `audio_columns` + MPS GEMM + GPU `audio_transpose` + GPU `audio_snake`，零 CPU 往返；`audio_encoder.rs:25,276-303` 还做 64 MiB 分片 im2col 防 OOM；实测解码 **0.3s**）
- **rumlx 现状**：`crates/rumlx-video/src/audio_vae.rs:345,371,416,553-729` 在 CPU 执行全部 127 次抗混叠 SnakeBeta（`alias_free_snake_cpu`）；`conv1d_gpu`（L553-599）与 `conv_transpose1d_gpu`（L604-652）每次卷积在 CPU 单线程构建 im2col / scatter-add col2im，并新建 `MetalBuffer` + `stream.sync()` + `.to_vec()` 拷回主机（stage 6 单次 `col` ~67 MiB，共 **136 次全管线同步**）。
- **改造方案**：将 `audio_alias_free_snake_f32`、`audio_im2col_f32`、`audio_col2im_f32`、`audio_add_scaled_f32`、`audio_clip_f32` 移入 `ops_vae.metal`，配合 ping-pong GPU scratch buffer（64 MiB 分片 im2col）每 stage 单 CommandBuffer 批编码。
- **预期收益**：AudioVAE 解码提速 **5–15×**（从数秒压至 **<0.3s**）。

### P0-6. [维度3: TextEncoder] 单线程串行流式 45.4 GiB + 每层 3–10 次同步 + CPU GQA/SwiGLU + M1–M4 CPU 转换全权重
- **参考源码**：
  - `inf/h3-metal/h3_text_encoder.c:124-143,324-359,409-465` + `h3_shaders.metal:4007-4212`（8 线程并行 pread + 3 槽，全链路纯 BF16 单 CB：`h3_text_qk_rope_bf16` + `h3_gqa_causal_bf16` + `h3_silu_mul_bf16`）
  - `3rd/mmh3/crates/mmh3-metal/src/text_encoder.rs:29-35,403-433` + `mmh3-core/src/streaming.rs:25-29`（8 线程 × 16 MiB 分片并发 pread + 3 region ring + 拼接 `qkv_proj`/`gate_up_proj` + GPU causal GQA）
- **rumlx 现状**：
  - `crates/rumlx-video/src/text_encoder.rs:157,176-185,290-313,409-469,624-697`：仅 **1 IO 线程 + 2 槽**流式 50 层 45.4 GiB；每层 `stream.sync()` 退回单线程 CPU 跑 `causal_gqa_f32`（因 `vsa_attn.metal:585` 的 `flash_attn_dense_*` 不支持 causal/GQA）、再 `stream.sync()` 退回 CPU 跑 SwiGLU（L409-426）、再 `stream.sync()`（L448）；每层新建 4 个 norm buffer（200 次分配）；未融合 QKV/Gate+Up；**非 NAX 路径**（L624-636）更是每个矩阵在 CPU 逐元素 `bytes_to_f16` 转换全权重 45.4 GiB + **500 次 `stream.sync()`**！
- **改造方案**：接入 8 线程 3 槽并发 `SsdBlockStreamer`；给 `flash_attn_dense` 增加 `causal` + `kv_heads` GQA 参数并接 GPU `swiglu`；M1–M4 改 GPU 侧 BF16→F16 cast 或 BF16 MPSGraph；复用 norm buffer 并合并 `qkv`/`gate_up` 投影。
- **预期收益**：TextEncoder 新 prompt 冷跑降时 **2.5–3.5×**（~25–35s → ~7–10s）；M1–M4 降时 **>5×**。

### P0-7. [维度3: VideoVAE] FP16 路径 1,728 次 GPU-CPU 同步、NAX 路径每层 4 次冗余 Cast + 3 独立 QKV GEMM，且非 Resident 真流式未实现（低配 OOM 风险）
- **参考源码**：
  - `inf/h3-metal/h3_video_vae.c:163-195,640-807`（融合 `qkv_w` + `h3_video_qkv_rope_f32` + GPU `h3_scale_add_f32`/`h3_layer_norm_f32`；`run_resident_tile` 整 tile 单 CB 零中途 sync；`run_decoder` 真正逐层流式释放；README 实测全链路 BF16 消除 F32↔BF16 往返将热跑从 30s 压至 17–18.2s）
  - `3rd/mmh3/crates/mmh3-metal/src/vae.rs:284-446,728-746,817-862` + `ops.metal:545-598`（GPU `video_unpatch`/`video_blend_tile`/`video_write_frames` 流式出帧，零全视频主机 F32 帧缓冲）
  - `3rd/h3metal/h3metal/vae.py:45-65,171-225`（离线折叠 `post_quant_conv` 到 `proj_in` + 多 tile batching）
- **rumlx 现状**：
  - `crates/rumlx-video/src/video_vae.rs:279-294` 注释声称 16–24 GiB 逐层流式，**实则一次性加载全部 36 层 `temp_blocks`（~4.8 GiB 峰值）**；
  - `video_vae.rs:525-541,590-620,943-960`（FP16/MPS 路径）：每层 2 次 `stream.sync()` + CPU `scale_add_cpu`（36L×2×24 tiles = **1,728 次停顿**）+ `ff1` 118 MB `cast_f16_to_f32 → swiglu_f32 → cast_f32_to_f16`；
  - `video_vae.rs:413-589`（NAX BF16 路径）：Q/K/V 拆 3 次独立 GEMM + 2 次 `rope_f16`；每层 4 次独立 `cast_*`（144 次/tile）并往返 F32 `norm_buf/ff1_buf/act_f32`；每 tile 3 次 sync（L399, 624, 644）+ CPU 串行 `layer_norm_cpu`/`unpack_tile_frames`/`stitch_tiles`/temporal crossfade/RGB24 打包。
- **改造方案**：补齐 GPU `scale_add_f32`、`layer_norm_f32`、`rms_norm_to_{bf16,f16}`、`swiglu_to_{bf16,f16}`、融合 QKV+RoPE、`video_unpatch/blend/crossfade` 核，单 tile 全程零中途 sync；低配模式真正逐层加载释放；将 `post_quant_conv` 离线折叠进 `proj_in`。
- **预期收益**：NAX VideoVAE 提速 **1.5–2.2×**，M1–M4 FP16 提速 **3–5×**，消除 16 GB 低配 OOM 风险并省 ~230 MiB–1.5 GiB 主机帧缓冲。

### P0-8. [维度3: 内存池 / 零拷贝 / 冷启动] 无 Buffer Pool、无 `mmap` 零拷贝、无 `setPurgeableState`，且冷启动 CPU Hadamard+INT8 量化 40 GB 权重
- **参考源码**：
  - `3rd/mmh3/crates/mmh3-metal/native/runtime.swift:36-53,138-203,453-547` + `model.rs:259-277`（`reusable/retired/inFlight` 按尺寸复用池上限 `min(workingSet/2, 8GB)` + `mmh3_metal_wrap` `bytesNoCopy` 零拷贝 + GPU 量化）
  - `inf/h3-metal/h3_gpu.m:628-685,812,3198-3205`（`mmap` + `newBufferWithBytesNoCopy` + `setPurgeableState:MTLPurgeableStateEmpty` + GPU `h3_gpu_quantize_weight_int8` + 激活缓冲区别名复用 `h3_dit.c:1780-1784`）
  - `3rd/h3metal/src/capi.mm:115-177`（1 GiB `mmap` 分块 + `MADV_WILLNEED/MADV_DONTNEED` + 离线 `.h3m` 预量化文件直映）
- **rumlx 现状**：
  - `crates/rumlx-metal/src/buffer.rs:49-53` + `metal_bridge.m:181-204`：每次 `alloc_shared` 新建 `MTLBuffer` 并 **CPU `fill(0)`** 触发全页缺页；零 buffer pool、零 `bytesNoCopy`、零 `setPurgeableState`；
  - `crates/rumlx-video/src/dit.rs:1996-2056` + `kernels.rs:342-391`：虽每块 7 矩阵 `thread::scope` 并发，但单矩阵 `for r in 0..n` 单核串行（最大矩阵 `fc1 [28672, 5376]` 独占单核瓶颈），冷启动把 50 块 ~40 GB BF16 在 CPU 做 Hadamard+INT8 量化，耗数十秒；
  - `crates/rumlx-video/src/modulation.rs:246-253` 冗余存 4 份全 F32 调制表（`*_folded` 与 `*_rmsnorm` 仅差 `-1.0`，占 2× 内存）；`dit.rs:1355-1445` 的 `q_raw/k_raw/q_rot/k_rot/attn_out/ff1` 全部独立分配无别名复用。
- **改造方案**：在 `metal_bridge.m` 新增 `reusable/retired/inFlight` buffer 池、`bytesNoCopy` 包装与 `setPurgeableState`；将权重 Hadamard-256 + INT8 量化迁至 GPU（或支持磁盘缓存预量化 `.h3m`/INT8 文件直映）；去重调制表并对非重叠激活做 buffer 别名复用。
- **预期收益**：DiT 冷加载从 **~20–40s 压至 ~2–4s**；峰值显存降 **2–4 GiB**；消除新分配页缺页抖动。

### P0-9. [维度4: LoRA 正确性与性能] 流式静默丢多 LoRA、遗漏 `token_refiner`、离线标量三重循环融合 + 双量化损精度且调 `scale` 触发全模型重载
- **参考源码**：
  - `3rd/h3metal/h3metal/lora.py:1-19,93-168,260-310` + `kernels/gemm.metal:211-229` + `docs/few-step.md:24`（在线 NAX 低秩 epilogue，切 LoRA/改强度 <0.5s 零重载，含 `token_refiner` 与未知键拒绝）
  - `3rd/mmh3/crates/mmh3-metal/src/model.rs:23-94,653-690` + `kernels/matmul.metal:41-61,113-139,631-648`（FP32/BF16 安全防溢出低秩 epilogue）
  - `inf/h3-metal/h3_lora.c:69-276,776,805`（`cblas_sgemm` 合并、覆盖 `token_refiner`）
- **rumlx 现状**：
  - **Bug 1**：`crates/rumlx-video/src/dit.rs:2885-2898`（`streamed_dit_linear`）仅取 `patches.first()` 静默丢弃多 LoRA，且每层每步重新分配 3 个 GPU buffer（`a_gpu/b_gpu/t_gpu`）；
  - **Bug 2**：`dit.rs:472-570`（`map_lora_module`）未映射 `token_refiner.refiner_blocks.*`（pDMD/蒸馏补丁依赖）；未知键静默跳过；
  - **性能/精度缺陷**：Resident NAX INT8 不用在线 `epilogue.lora`，改由 `fuse_into_f32`（`dit.rs:373-406`，朴素三重标量循环）离线融进 F32 再重做 INT8 量化（双重精度损失）；改 `lora_scale` 触发 `DitReloadKey`（`pipeline.rs:68-92,312-336`，且未校验文件 mtime/size）重载全量 50 块模型。
- **改造方案**：修复 `token_refiner` 映射、多 LoRA 遍历与未知键校验；Resident INT8/BF16 启用预上传在线 NAX 低秩 epilogue（矩阵单元算 `T*B^T`）；离线融合路径改用 Accelerate `cblas_sgemm`。
- **预期收益**：修复蒸馏/多 LoRA 正确性，切 LoRA/调强度从 **10–30s 降至 <0.5s** 并消除二次量化误差。

### P0-10. [维度4: AVAssetWriter 媒体输出] 缺失 BT.709 色彩属性（偏色/灰阶偏差）、1.5 Mbps 低码率 ABR、CPU RGB24→BGRA 拷贝与整文件读入 RAM
- **参考源码**：
  - `3rd/mmh3/crates/mmh3-output-videotoolbox/native/runtime.swift:50,89-91,150-182,257-343`（Metal `rgb_to_nv12` 直写 IOSurface `CVPixelBufferPool` 零 CPU 拷贝 + **NV12 Limited Range** + 完整 **BT.709** Primaries/Transfer/YCbCrMatrix + **VBR `Quality: 0.8`** + `AllowFrameReordering: false`）
  - `inf/h3-metal/h3_ffmpeg.c:675-676`（H.264 `crf 18`, AAC `192k`）
- **rumlx 现状**：`crates/rumlx-metal/objc/media_bridge.m:129-138,294-343` 使用 `32BGRA` 且**完全未设 `AVVideoColorPropertiesKey`**（无 BT.709 与 pixel range，跨播放器偏色）；码率公式 `W*H*fps*0.15` 在 768×448×24 仅触达 `1.5 Mbps` 下限（压缩块效应明显），AAC 仅 `128 kbps`；CPU 标量循环转 BGRA 且背压时把未压缩帧拷贝为 `NSData` 堆在 `pendingVideo`；`pipeline.rs:475` 将完整 MP4 `fs::read` 读入 RAM。
- **改造方案**：补齐 `AVVideoColorPropertiesKey`（`ITU_R_709_2` Primaries/Transfer/YCbCrMatrix），切 VBR `AVVideoQualityKey: 0.8`（或提高码率上限至 `crf 18` 等效）+ AAC `192k`，增写 Metal `rgb_to_nv12` 核直写 NV12 IOSurface `CVPixelBufferPool`。
- **预期收益**：彻底消除色彩/灰阶偏差与压缩糊块，编码期零 CPU 帧拷贝。

---

## P1（中等优化 / 架构级加速与关键能力缺口）

### P1-1. [维度1/3: W4A8 与混合 INT8-Attn + INT4-MLP] `rumlx-metal` 核已就绪但 `rumlx-video` 零接线
- **参考**：`3rd/h3metal/h3metal/dit.py:309-315` + `docs/design.md:252-267` + `h3metal/calib.py`（W4A8 全模型 **10.8 GB**，混合 INT8-Attn + INT4-MLP **14.9 GB**，带 GPTQ 与 `FAST_LAYOUT`）。
- **rumlx 现状**：`crates/rumlx-metal/src/kernels.rs:396-469,744-871` + `gemm_nax.metal:183-348` 已实现 `gemm_w4a8_nax`，但 `crates/rumlx-video/` 零处调用，导致 24–32 GiB Mac 被迫落入慢速流式（`config.rs:475-788`）。
- **方案与收益**：在 `config.rs`/`dit.rs` 为 16–32 GiB 机型接入 W4A8/混合 INT4-MLP 常驻档位，补全 `FAST_LAYOUT` `float4` 缩放加载，24–32 GiB Mac 显存降 **28%–48%**、端到端提速 **2–4×**。

### P1-2. [维度2: 缺失 Sol-Attn 与 VEDA 稀疏注意力]
- **参考**：`3rd/mmh3/crates/mmh3-metal/src/{sparse.rs:52-218, veda.rs:1-470}` + `ops.metal:1140-1266,1447-1662`（Sol-Attn 均值中心化键 + 自适应阈值 + 合并池化尾项；VEDA 128-token 头分组预测路由）。
- **rumlx 现状**：仅实现固定 top-k VSA，无 Sol-Attn 与 VEDA，无法兼容非 VSA 蒸馏权重（Turbo/Base H3）的低损稀疏加速。
- **方案与收益**：补齐 `sparse_center_keys`/`sol_route` 与 VEDA 核，在 20-step/Turbo 模型上实现 **2–2.5×** 注意力提速且保持高画质。

### P1-3. [维度3: VideoVAE 缺失 W8A8 INT8 ConvRot（2.4 GiB）与 pi-H3 DWD（8L Pixel Refiner）]
- **参考**：`3rd/mmh3/tools/models/video_vae_int8.py:145-178,362-446` + `mmh3-metal/src/vae.rs:248-254,353-399`（Smooth+GPTQ+ConvRot INT8 VAE，PSNR >45 dB，实测 30.9s→20.2s）；`mmh3-metal/src/vae/dwd.rs:84-236` + `mmh3-core/src/dwd.rs:6-182`（8 层 Sol Transformer 直出像素）。
- **rumlx 现状**：`video_vae.rs:158-220` 仅 BF16/FP16（~4.8 GiB）。
- **方案与收益**：支持 INT8 ConvRot（显存减半 4.8→2.4 GiB、解码再提速 **1.6–2×**）与 pi-H3 DWD（解码降时 **4–6×**）。

### P1-4. [维度3: TextEncoder 缺失量化加载、磁盘持久化 Prompt 缓存，且 `TextEncoderPolicy::Resident` 为空壳]
- **参考**：`3rd/h3metal/h3metal/te.py:32-79,116-140`（`h8/q8` ~24 GiB、`h4/q4` ~12 GiB）；`pipeline.py:85-113`（`~/.h3metal/cache` 磁盘缓存）；`inf/h3-metal/h3.c:1054-1073,1513-1554`。
- **rumlx 现状**：`config.rs:483-485,643` 定义 `TextEncoderPolicy::Resident` 并预留 46 GiB 预算，但 `pipeline.rs:173` 与 `text_encoder.rs:50-98` **完全忽略该字段**仍强制流式；`text_encoder.rs:53,95,487` 仅进程内 `LruCache`，重启失效；无量化路径。
- **方案与收益**：落地持久化磁盘 prompt 缓存（跨进程热跑 TextEncoder 归零）、真正接入 Resident 分支与 `H8`（FP16 激活 × INT8 权重）流式（冷跑 IO 减半、误差 0.37%）。

### P1-5. [维度3: 实时 Metal 空闲显存探测、多模型 LRU 驱逐与空闲卸载]
- **参考**：`3rd/mmh3/crates/mmh3-metal/native/runtime.swift:426-440` + `streaming.rs:278-313`（`Stream::settle` 按实时 `workingSet - allocated` 动态定常驻块数）；`3rd/mmh3/src/resident.rs:146-437,513-547,896-928`（多模型 LRU、`with_room` OOM 驱逐重试、`release_when_idle`）。
- **rumlx 现状**：`config.rs:475-788` 纯静态估算公式，无 `--vram-budget`、无多模型 LRU 驱逐、无空闲自动释放。
- **方案与收益**：杜绝多模型并发 OOM，并在大内存空闲场景避免误降级到流式。

### P1-6. [维度4: 缺失推理裁剪加速（Draft Steps + Latent Upscaler、CoreReuse、DenoiseReuse、TokenReduction）]
- **参考**：`3rd/mmh3/src/generation.rs:541-574,904-950,1071-1091,1168-1209` + `mmh3-metal/src/latent_upscaler.rs:165-314` + `docs/draft-steps.md:60-72`（前 2 步 1/2 分辨率 + 3D CNN Latent Upscaler 2× 上采样，768p 端到端降时 **20%–26%**）；`inf/h3-metal/h3_dit.c:595-717,1567-1600,2388-2473,3229-3272` + `h3_shaders.metal:4243-4490`（`token_pool/expand_adaln_bf16`、`core_reuse_interval`、`denoise_reuse`）。
- **rumlx 现状**：全部 4 步全分辨率完整跑满 50 层。
- **方案与收益**：补齐 Draft Steps + Latent Upscaler 及可选 TokenReduction，高分视频端到端再省 **20%–35%**。

### P1-7. [维度4: 求解器与调度缺口（仅 1 阶 Euler / `guidance_scale` 悬空 / MPS AdaLN FP16 溢出风险）]
- **参考**：`3rd/mmh3/crates/mmh3-core/src/dit/sampler.rs:15-112`（Renoise、`taomate`/`pi-H3` 调度表）；`mmh3-metal/src/dit.rs:209-284`（PDD 多头输出）；`inf/h3-metal/h3_dit.c:3504-3576` + `h3_host.c:616-648`（2 阶 RES 求解器 + 音频斜率修正 + CFG 双 batch）。
- **rumlx 现状**：`dit.rs:260-265` 仅 1 阶 Euler；`config.rs:174` `guidance_scale` 解析后零处消费；`modulation.rs:365-384` MPS 路径用 FP16 算 `adaln_proj`（高值易溢出/丢精度）。
- **方案与收益**：MPS `adaln_proj` 改走 `gemm_f32_mps`；补齐 CFG、2 阶 RES、Renoise 与多蒸馏调度表，完整兼容 Turbo/DMAD/TaoMate/pi-H3/20-step Base。

### P1-8. [维度3/4: 缺失全套多模态条件推理（I2V / FL2VA / Ref2VA）且未启用 3D Conv 核为朴素标量实现]
- **参考**：Qwen3-VL 27L Vision Tower + `[8,16,24]` DeepStack + 3D mRoPE（`inf/h3-metal/{h3_vision_encoder.c,h3_multimodal.c}`、`mmh3-metal/src/{vision.rs,text_encoder.rs:268-340}`、`h3metal/h3metal/vision.py`）；VideoVAE Causal 3D CNN Encoder（`h3_video_encoder.c`、`mmh3-metal/src/video_encoder.rs`、`mmh3-metal/kernels/matmul.metal:789-912` `mpp_video_convolution` 隐式 im2col 128×128 NAX 3D Conv、`h3metal/kernels/conv.metal:50-98` NAX `conv3x3`）；AudioVAE DAC Encoder（`h3_audio_vae.c:713-1337`、`mmh3-metal/src/audio_encoder.rs`）；条件 token 段编排（`mmh3/src/generation.rs:445-531,640-672,1244-1382`）。
- **rumlx 现状**：`server.rs:273-286` 对图/音/视频条件请求直接返回 HTTP 400；仓内未启用的 `ops_vae.metal:679-768`（`vae_conv2d_bf16`/`vae_conv3d_bf16`）为 **1-thread-1-pixel 朴素标量嵌套循环**且仅支持对称零填充（缺因果时间前补零与空间 reflect pad），比 NAX 隐式 GEMM 慢 **10–50×**。
- **方案与收益**：补齐 Vision/Video/Audio Encoder 与条件 token 布局，并用 NAX 隐式 GEMM 重写 2D/3D Conv。

---

## P2（边界 Bug、兼容性与低收益微优化）

### P2-1. [维度3: VideoVAE Tiling Overlap 与多格式权重兼容]
- **参考**：`3rd/mmh3/crates/mmh3-core/src/vae.rs:39-47`（默认 `tile=256, overlap_min=32`）；`inf/h3-metal/h3_video_vae.c:156-218,313-361,1191-1213`（兼容 ComfyUI/原生键名、单帧预览）；`mmh3/kernels/ops.metal:597`（时空 blend 后再 clamp）。
- **rumlx 现状**：`video_vae.rs:47,100-113` 硬编码 `TILE_OVERLAP_MIN=64`（480p 多跑 33% tile、768p 多跑 14% tile）；`video_vae.rs:702-769` 仅认 Diffusers 键名；无单帧预览。
- **收益**：`overlap_min=32` 降时 **14%–33%**，同时兼容 ComfyUI/原生 checkpoint。

### P2-2. [维度4: 非 24fps 音画时长错配与 ~14% 冗余音频解码]
- **参考**：`inf/h3-metal/h3.c` / `mmh3` 按实际目标帧与采样率对齐。
- **rumlx 现状**：`config.rs:333-342` `audio_latent_frames` 硬编码 `24.0 fps`，`pipeline.rs:257,433-442` 按 `aligned_frames`（如 49→56）多解码 ~14% 音频并按 `params.fps` 硬截断 PCM（无 fade-out）；若 `params.fps != 24` 将导致音画不同步。
- **收益**：修复非 24fps 音画漂移与尾部咔嗒声，减少 ~14% 音频解码冗余。

### P2-3. [维度3: TextEncoder Tokenizer 静默降级与缺长度截断]
- **参考**：`3rd/h3metal/h3metal/pipeline.py:83`（`MAX_TOKENS` 截断）；`inf/h3-metal/h3_tokenizer.m`。
- **rumlx 现状**：`text_encoder.rs:492-513` 缺少最大 token 截断；当 `tokenizer.json` 缺失时 L503-511 静默回落到原始 UTF-8 字节 `+1` 推理产生垃圾视频，应显式报错。

### P2-4. [维度4: 非驻留 Refiner 逐层同步 & VSA 首步/小序列密算回退]
- **参考**：`3rd/mmh3/src/generation.rs:944-950,1006`、`inf/h3-metal/h3_dit.c:2537-2560`。
- **rumlx 现状**：`dit.rs:1113-1315,2989,3000` 非驻留 Refiner 每线性层 `stream.sync()`；VSA 缺 `min_tokens` / 首步 `sparse_start` 密算回退。

### P2-5. [维度4: RNG 跨实现复现性 & 256×256 低分 RoPE 缩放]
- **参考**：`inf/h3-metal/h3.c:1595-1596,1737-1743`（两模态同 seed 独立 RNG + 256×256 `spatial_rope_scale=0.5`）；`3rd/h3metal/h3metal/pipeline.py:56-59`（PyTorch MT19937 复现）。
- **rumlx 现状**：`pipeline.rs:523-549` 单 `StdRng`（ChaCha12）顺次采样；`dit.rs:87-173` 缺 256×256 `0.5×` 空间 RoPE 缩放。

### P2-6. [维度3: AudioVAE 逐层 12-tap 滤波器复用校验]
- **参考**：`3rd/mmh3/crates/mmh3-metal/src/audio_vae.rs:123-124` 逐激活加载各自抗混叠滤波器。
- **rumlx 现状**：`audio_vae.rs:100-102` 仅读 `decoder.activation_post` 滤波器复用于全部 127 层，建议校验或按层加载以兼容微调权重。

---

## 推荐落地波次（面向最快追平 `inf/h3-metal` ~18.2s 热跑与全机型可用性）
1. **第一波（消除同步/锁/CPU 回落与冷启动痛点，立竿见影 3–10× 收益）**：P0-3（解除 `with_slot` 全局锁 + 8 线程 3 槽并发 `pread`）→ P0-4（补全 GPU `swiglu`/`gated_residual`/MPS 缓存）→ P0-5（AudioVAE 全 GPU 化压至 <0.3s）→ P0-6（TextEncoder GPU causal GQA + 并发流式）→ P0-8（GPU 权重定量化 + Buffer Pool）→ P0-9（修多 LoRA/`token_refiner` + 在线 epilogue）→ P0-10（AVAssetWriter BT.709 + VBR 0.8 + NV12）。
2. **第二波（M5/M6 极致 NAX 压榨，冲刺 ~18s 热跑）**：P0-2（NAX 寄存器分片 VSA/FlashAttention + INT8 QK + Radix top-k，消除 8×8 对角矩阵乘缩放）→ P0-1（NAX 自适应 Tile + Split-K + 融合 `QKV+RoPE` / `FC1+SwiGLU` / `Gate+AdaLN+Quant` + `FragmentLayout` 探针解锁 M1–M4）→ P0-7（VideoVAE 全低精度融合 + 真单层流式 + `overlap_min=32`）。
3. **第三波（低显存/多蒸馏生态与多模态扩展）**：P1-1（W4A8 / 混合 INT4-MLP 接线）→ P1-3/P1-4（INT8 ConvRot VAE / DWD / 磁盘 Prompt 缓存）→ P1-2/P1-6/P1-7（Sol-Attn / VEDA / Draft Steps + Latent Upscaler / CFG+RES+Renoise）→ P1-5/P1-8（动态显存 LRU 与 I2V/FL2VA/Ref2VA 全链路）。
