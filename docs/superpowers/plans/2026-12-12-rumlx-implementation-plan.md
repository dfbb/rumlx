# `rumlx` Implementation Plan

> **For agentic workers:** Execute via native Swarm parallel workers following the Wave dependency DAG below, with strict interface adherence per each Task's `Interfaces` block and real compilation/verification on `mac-host` (MCP `mac-host` Shell primary, `ssh dfbb@mac-host` fallback). Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `rumlx`, a pure-Rust single-binary All-in-One macOS Apple Silicon local inference engine (`:9000` Web control plane / multimodal playground / zero-overhead static-graph activation & MoE expert visualizer; `:9001`–`:9005` OS-isolated OpenAI-compatible workers for LLM, Image, TTS, ASR, and Video) verified end-to-end against all 5 real benchmark models under `/Volumes/DFBBDISK/ai/local/models`.

**Architecture:** Single native Rust executable `rumlx` (`rumlx serve` on `:9000` self-execing `rumlx worker --kind <modality> --port 900x` child processes for OS crash isolation) backed by a modular Cargo workspace: `rumlx-core` (zero-GPU contracts, discovery, Mach/Wired memory admission ledger, `AtomicU64` trace counters), `rumlx-mlx` (`mlx-c` FFI + C++ `rumlx_mlx_set_metallib_path` shim + parameterized `RmsNorm`/`RmsNormGated`/`GatedDeltaNet`/MoE + custom Metal kernels for LLM/Image/TTS/ASR), `rumlx-metal` (native Metal 4 NAX + M1–M4 MPS streaming + `AVAssetWriter` MP4 muxer for Video), `rumlx-audio-io`, `rumlx-server`, 5 decoupled modality crates, and `rumlx-ctl` with embedded Web SPA.

**Tech Stack:** Rust 1.100.1 (edition 2024), Cargo workspace, `axum` 0.8 + `tokio` 1, `clap` 4, `serde` / `serde_json`, `safetensors`, `memmap2`, `rust-embed`, `tokenizers` / `tiktoken-rs`, `symphonia` + `rubato` + `rustfft`, `image`, MLX (`mlx-c` v0.4.1 / `mlx` v0.32.0 with Metal 4 NAX enabled + C++ shim), native macOS Metal 4 / MPS / `AVFoundation` (`AVAssetWriter`) / `VideoToolbox` / `AudioToolbox` / Mach `host_statistics64` / `kqueue`.

**Spec:** [docs/superpowers/specs/2026-12-12-rumlx-architecture-design.md](../specs/2026-12-12-rumlx-architecture-design.md) (v1.2 审计定稿版)

---

## Global Constraints

- Pure Rust single installable macOS binary: zero runtime Python, zero venv, zero `ffmpeg` subprocesses, zero Swift toolchain dependency.
- Target repo `https://github.com/dfbb/rumlx`: `.gitignore` MUST exclude `3rd/` and `target/`; never push remotely without user confirmation.
- Compile, unit-test, and benchmark on `mac-host` (Apple M5 Max, 128 GB, macOS 27.2.1, Xcode 27.2) via MCP `mac-host` Shell (fallback `ssh dfbb@mac-host`).
- Parallel Swarm discipline: Task 1 creates ALL 13 workspace crate skeletons and enables all 13 in root `Cargo.toml`; Wave 2/3 parallel Swarm workers run with `workspace: "inherit"` (so `mac-host` sees changes over VirtioFS immediately), edit ONLY their own crate directory, NEVER touch root `Cargo.toml` or run `git commit` concurrently, and run ONLY non-`--ignored` unit tests; coordinator commits serially per Wave, and ALL `--ignored` real-model GPU benchmarks run strictly serially (1 large model resident at a time) after Wave 3 converges.
- Embedded `mlx.metallib`: `crates/rumlx-mlx/mlx-sys/src/lib.rs` MUST embed `MLX_METALLIB_BYTES` via `include_bytes!(env!("RUMLX_MLX_METALLIB_PATH"))` (because `cargo:rustc-env` is package-local); every MLX worker MUST extract `mlx.metallib` by SHA-256 to `~/Library/Caches/rumlx/metallib/<sha256>/mlx.metallib` and call `rumlx_mlx_set_metallib_path(...)` BEFORE calling any MLX device/stream/tensor API.
- Keep MLX Metal 4 + NAX enabled on macOS 27.2 / Xcode 27.2 (do NOT apply `OminiX-MLX`'s legacy Xcode-beta patch that disables NAX), and explicitly link `clang_rt.osx` (`xcrun clang --print-runtime-dir`) so `__builtin_available(macOS 26.2, *)` links cleanly at `deployment_target=15.0`.
- `axum` 0.8 contract: ALL route captures MUST use `{param}` and `{*wildcard}` (NEVER `:param` / `*wildcard`), and BOTH `rumlx-server` and `rumlx-ctl` MUST configure `DefaultBodyLimit::max(128 * 1024 * 1024)` with streaming `axum::body::Body` proxying.
- Port offset contract: Worker ports MUST be computed as `serve_port + kind.port_offset()` (`1..=5`, so `--port 9000 -> 9001..=9005`, `--port 19000 -> 19001..=19005`), avoiding collisions with existing host services during E2E testing.
- Effective params contract: `rumlx-ctl` MUST freeze `effective_params: serde_json::Value` ONCE per start, pass that identical JSON into `ModelFactory::estimate_budget(...)`, and pass it verbatim to the spawned worker via `--params-json <json>` (plus `--data-dir <path>`).
- Memory guard MUST NEVER use raw directory `.safetensors` size as runtime RAM, MUST NEVER add `speculative_count` on top of `free_count`, MUST account for `unspent_running` peak deltas of running workers, and MUST enforce both unified RAM and `0.90 * recommendedMaxWorkingSetSize` Metal Wired caps plus application-level hard caps (`mlx_set_memory_limit` is advisory only).
- Same-modality mutual exclusion: at most 1 `Starting | Running` worker per `ModelKind` (`Llm | Image | Tts | Asr | Video`).
- Zero-overhead trace visualizer: static architecture DAG + CPU `AtomicU64` layer counts + MoE expert histogram counts ONLY; strictly NO per-layer GPU timing and NO inter-layer `eval()` sync barriers.
- Shared `rumlx-mlx/nn`: MUST keep `RmsNorm` (`zero_centered_unshifted`, `group_size`, `compute_f32`) separate from 1-centered `RmsNormGated` (`OutputGateAct::Sigmoid | Silu`) — never `+1` on `linear_attn.norm` or pre-shifted Fish Drama 3 weights.
- Real test models under `/Volumes/DFBBDISK/ai/local/models`: `Qwen4-35B-A3B-Uncensored-oQ6e-mtp` (`9001`), `Qwen-Image-2.1-Turbo` (`9002`), `fish-audio-drama-3-4bit` (`9003`), `cohere-transcribe-2.0-8bit` (`9004`), `FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree` (`9005`).

## Review Focus

- **Over-committed concurrent startup under unmaterialized running-worker peaks**: When Worker A is running at 12 GiB RSS against a 32 GiB cap and other apps use 29 GiB on a 64 GiB host, requesting a 10 GiB Worker B MUST be rejected because `unspent_running (20 GiB) + candidate (10 GiB) + margin (8 GiB) > available (23 GiB)` (pinned in Task 1).
- **Relocated standalone single-binary MLX startup**: Copying the compiled `rumlx` binary to `/tmp/rumlx-reloc-test/rumlx` with NO adjacent `mlx.metallib` and invoking an MLX worker MUST still initialize MLX Metal cleanly via SHA-256 extraction + `rumlx_mlx_set_metallib_path` (pinned in Task 2 & Task 12).
- **Qwen4 MTP partial draft acceptance across `compress_ratio = 4` boundary**: Accepting 1 of 3 draft tokens crossing a 4-token QSA indexer boundary MUST roll back 10 Full-Attn KV caches, 10 `QsaIndexerCache`s, 30 `DeltaNetCache`s, Layer-1 `PleCache`, and replay exact target `hc_hidden[:, 0..1]` into MTP KV so subsequent logits match un-speculated forward pass (pinned in Task 7).
- **Fish Drama 3 voice cloning missing `ref_text` & cached Tower KV alignment**: `POST :9003/v1/audio/speech` with `ref_audio` and empty `ref_text` MUST return `400`; `POST :9000/proxy/tts/v1/audio/speech` with `:9004` running MUST auto-transcribe `ref_text` and succeed; a voice-cache hit MUST restore both Backbone AND all 13 Tower blocks' non-zero RoPE offsets (pinned in Task 6 & Task 9).
- **FastH3 `t2av`-only capability gating & VSA pooled-QKV coarse math**: Submitting `reference_image` to `:9005` when `transformer_ref` is absent MUST return `400 Unsupported`; VSA forward on non-120 tile grids MUST compute `K = ceil((1 - sparsity) * num_video_tiles)` and add `gate * broadcast(softmax(Q_pool K_pool^T / sqrt(d)) V_pool)` matching the CPU reference in `3rd/mmh3/crates/mmh3-core/src/dit/vsa.rs` (pinned in Task 11).

---

## File Structure & Parallel Execution Wave Map

```text
Wave 1: Task 1 (Workspace + rumlx-core)
           │
Wave 2:    ├── Task 2 (rumlx-mlx + mlx-sys C++ shim)
           ├── Task 3 (rumlx-server)
           ├── Task 4 (rumlx-audio-io)
           └── Task 5 (rumlx-metal + AVAssetWriter bridge + .metal kernels)
           │
Wave 3:    ├── Task 6 (rumlx-ctl + Web SPA + rumlx-cli skeleton w/ mock worker)
           ├── Task 7 (rumlx-llm: Qwen4-35B-A3B-oQ6e-mtp)
           ├── Task 8 (rumlx-asr: cohere-transcribe-2.0-8bit)
           ├── Task 9 (rumlx-tts: fish-audio-drama-3-4bit)
           ├── Task 10 (rumlx-image: Qwen-Image-2.1-Turbo)
           └── Task 11 (rumlx-video: FastVideo-FastH3-4-step)
           │
Wave 4: Task 12 (Wire all 5 engines in rumlx-cli, relocated binary test, 5-model Mac benchmarks & packaging)
```

---

### Task 1: Workspace Bootstrap & `rumlx-core` Contracts

**Files:**
- Create: `.gitignore`
- Create: `Cargo.toml`
- Create: `crates/rumlx-core/Cargo.toml`
- Create: `crates/rumlx-core/src/lib.rs`
- Create: `crates/rumlx-core/src/model_kind.rs`
- Create: `crates/rumlx-core/src/discovery.rs`
- Create: `crates/rumlx-core/src/memory.rs`
- Create: `crates/rumlx-core/src/trace.rs`
- Create: `crates/rumlx-core/src/config.rs`
- Create: `crates/rumlx-core/src/engine.rs`
- Test: `crates/rumlx-core/tests/core_tests.rs`

**Interfaces:**
- Consumes: none (root crate; zero MLX/Metal link dependencies).
- Produces:
  - `ModelKind`: `enum { Llm, Image, Tts, Asr, Video }` with `port_offset(&self) -> u16` (`1..=5`), `default_port(&self) -> u16` (`9000 + self.port_offset()`), `port_for_serve(&self, serve_port: u16) -> u16` (`serve_port + self.port_offset()`), `as_str(&self) -> &'static str`, `FromStr`.
  - `ArchitectureId`: `enum { Qwen4Moe, QwenImage21, FishDrama3, CohereAsrV2, MiniMaxH3Fast, Unknown(String) }`.
  - `ModelCapabilities`: `{ chat: bool, vision_input: bool, txt2img: bool, img2img: bool, tts: bool, voice_clone_requires_ref_text: bool, asr: bool, word_timestamps: bool, t2av: bool, fl2va: bool, ref2va: bool }`.
  - `ModelEntry`: `{ id: String, name: String, path: PathBuf, kind: ModelKind, arch: ArchitectureId, capabilities: ModelCapabilities, disk_bytes: u64, default_params: serde_json::Value }`.
  - `discover_models(dirs: &[PathBuf]) -> Result<Vec<ModelEntry>, CoreError>`: scans 1-level subdirs (`config.json`, `model_index.json`, `modular_model_index.json`, `transformer_ref/`).
  - `HardwareProfile`: `{ chip_name: String, total_ram_bytes: u64, metal_wired_limit_bytes: u64, has_metal4_nax: bool }`.
  - `MemorySnapshot`: `{ total_ram_bytes: u64, effective_available_bytes: u64, metal_wired_limit_bytes: u64 }`.
  - `MemoryBudget`: `{ resident_weights_bytes: u64, runtime_workspace_bytes: u64, metal_wired_bytes: u64, hard_ram_cap_bytes: u64 }`.
  - `ActiveAllocation`: `{ kind: ModelKind, is_starting: bool, budget: MemoryBudget, current_rss_bytes: u64 }`.
  - `check_admission(candidate: &MemoryBudget, active: &[ActiveAllocation], snap: &MemorySnapshot) -> Result<(), AdmissionError>` and `read_memory_snapshot(metal_wired_limit_bytes: u64) -> Result<MemorySnapshot, CoreError>` (macOS `HOST_VM_INFO64` without double-counting `speculative_count`) and `read_process_rss_bytes(pid: u32) -> Option<u64>` (`proc_pid_rusage`).
  - `ModelGraphSpec`, `GraphNode { id: usize, label: String, stage: String, layer_idx: Option<usize>, layer_type: String, num_experts: Option<usize>, top_k: Option<usize> }`, `GraphEdge { from: usize, to: usize, label: Option<String> }`.
  - `TraceRegistry`: `new(spec: ModelGraphSpec) -> Self`, `inc_node(&self, node_id: usize)` (`Ordering::Relaxed`), `record_experts(&self, node_id: usize, expert_ids: &[u32])`, `set_expert_tracing(&self, enabled: bool)`, `expert_tracing_enabled(&self) -> bool`, `snapshot(&self) -> TraceSnapshot`, `reset(&self)`.
  - `WorkerEngine` async trait, `ModelFactory` trait (`estimate_budget(&self, entry: &ModelEntry, params: &Value, hw: &HardwareProfile) -> Result<MemoryBudget, CoreError>`), `EngineStats`, `ProgressSnapshot`, `StateStore` (`load` / `save` `~/.config/rumlx/state.json`).

- [ ] **Step 1: Initialize `.gitignore`, workspace `Cargo.toml`, ALL 13 minimal crate skeletons, and `rumlx-core` crate manifest**
  Exclude `3rd/`, `target/`, `.agy-memory/`, `*.metallib`, `.DS_Store`. Set workspace `edition = "2024"`, `resolver = "3"`, `[profile.release] lto = "thin"`, `codegen-units = 1`, `opt-level = 3`. Declare and enable ALL 13 workspace members upfront (`crates/rumlx-core`, `crates/rumlx-mlx/mlx-sys`, `crates/rumlx-mlx`, `crates/rumlx-server`, `crates/rumlx-audio-io`, `crates/rumlx-metal`, `crates/rumlx-llm`, `crates/rumlx-asr`, `crates/rumlx-tts`, `crates/rumlx-image`, `crates/rumlx-video`, `crates/rumlx-ctl`, `crates/rumlx-cli`) with minimal valid `Cargo.toml` + stub `src/lib.rs` (or `src/main.rs` for `rumlx-cli`) so Wave 2/3 parallel Swarm workers never modify root `Cargo.toml`.

- [ ] **Step 2: Write failing unit tests in `crates/rumlx-core/tests/core_tests.rs`**
  Pin these exact assertions:
  - `test_mach_vm_stats_no_double_count_speculative`: given synthetic `vm_statistics64` (`free=1000`, `speculative=400`, `inactive=500`, `purgeable=100`, `page_size=16384`), verify available excludes double-counting `speculative` (`(1000 + 500 + 100) * 16384`, NOT `2000 * 16384`).
  - `test_admission_rejects_unmaterialized_running_peak`: **Review Focus #1** — 64 GiB host, `effective_available = 23 GiB`, running Worker A (`hard_ram_cap = 32 GiB`, `current_rss = 12 GiB`, `unspent = 20 GiB`), candidate Worker B (`hard_ram_cap = 10 GiB`), margin `8 GiB` -> `check_admission` MUST return `Err(AdmissionError::InsufficientAvailableRam { .. })`.
  - `test_admission_rejects_metal_wired_overflow`: 64 GiB host (`metal_wired_limit = 48 GiB`), active wired `36 GiB` + candidate `10 GiB` > `0.90 * 48 GiB` -> `Err(AdmissionError::MetalWiredLimitExceeded { .. })`.
  - `test_discovery_real_five_models`: run `discover_models(&[PathBuf::from("/Volumes/DFBBDISK/ai/local/models")])` and assert all 5 benchmark models are detected with exact `ModelKind`, `ArchitectureId`, `FastH3.capabilities.ref2va == false`, `FastH3.capabilities.t2av == true`, `FishDrama3.capabilities.voice_clone_requires_ref_text == true`.
  - `test_trace_registry_counts_and_reset`: increment node 0 ten times and experts `[42, 117, 42]`, assert snapshot counts match (`node[0] == 10`, `expert[42] == 2`, `expert[117] == 1`), call `reset()`, assert all zeros.

- [ ] **Step 3: Run tests on `mac-host` to verify initial failure**
  Run on `mac-host`: `cargo test -p rumlx-core`
  Expected: FAIL (unimplemented symbols).

- [ ] **Step 4: Implement `rumlx-core` modules (`model_kind.rs`, `discovery.rs`, `memory.rs`, `trace.rs`, `config.rs`, `engine.rs`)**
  Implement exact signatures from `Interfaces`. Use Mach `libc::host_statistics64` + `libc::sysctlbyname("hw.memsize")` + `libc::proc_pid_rusage` under `#[cfg(target_os = "macos")]` with pure calculation helper `compute_effective_available_bytes(stats, total_ram)` for deterministic unit testing.

- [ ] **Step 5: Verify on `mac-host` and initialize local git commit**
  Run on `mac-host`: `cargo test -p rumlx-core -- --nocapture`
  Expected: All 5+ tests PASS (including real 5-model discovery test). Initialize local git repo (`git init`, set remote `origin https://github.com/dfbb/rumlx.git` without pushing) and commit Task 1.

---

### Task 2: `rumlx-mlx` Foundation (`mlx-sys` + C++ Metallib Shim + Parameterized `nn/` + Custom Metal Kernels)

**Files:**
- Create: `crates/rumlx-mlx/mlx-sys/Cargo.toml`
- Create: `crates/rumlx-mlx/mlx-sys/build.rs`
- Create: `crates/rumlx-mlx/mlx-sys/csrc/metallib_shim.cpp`
- Create: `crates/rumlx-mlx/mlx-sys/src/lib.rs`
- Create: `crates/rumlx-mlx/Cargo.toml`
- Create: `crates/rumlx-mlx/src/lib.rs`
- Create: `crates/rumlx-mlx/src/metallib.rs`
- Create: `crates/rumlx-mlx/src/array.rs`
- Create: `crates/rumlx-mlx/src/ops.rs`
- Create: `crates/rumlx-mlx/src/fast.rs`
- Create: `crates/rumlx-mlx/src/runtime.rs`
- Create: `crates/rumlx-mlx/src/quant.rs`
- Create: `crates/rumlx-mlx/src/kernels/mod.rs`
- Create: `crates/rumlx-mlx/src/nn/mod.rs`
- Create: `crates/rumlx-mlx/src/nn/norm.rs`
- Create: `crates/rumlx-mlx/src/nn/linear.rs`
- Create: `crates/rumlx-mlx/src/nn/deltanet.rs`
- Create: `crates/rumlx-mlx/src/nn/moe.rs`
- Create: `crates/rumlx-mlx/src/nn/cache.rs`
- Test: `crates/rumlx-mlx/tests/mlx_foundation_tests.rs`

**Interfaces:**
- Consumes: `rumlx-core::{CoreError, HardwareProfile}`
- Produces:
  - `mlx-sys` exports `pub const MLX_METALLIB_BYTES: &[u8] = include_bytes!(env!("RUMLX_MLX_METALLIB_PATH"));` and `unsafe extern "C" { pub fn rumlx_mlx_set_metallib_path(path: *const c_char) -> c_int; }` (Rust 2024 edition requires `unsafe extern`).
  - `init_embedded_mlx_runtime(memory_cap_bytes: Option<u64>, cache_cap_bytes: Option<u64>) -> Result<PathBuf, MlxError>`: atomically extracts `mlx_sys::MLX_METALLIB_BYTES` by SHA-256 to `~/Library/Caches/rumlx/metallib/<sha256>/mlx.metallib`, calls `rumlx_mlx_set_metallib_path(c_path)` BEFORE any MLX call, then optionally sets advisory `mlx_set_memory_limit` / `mlx_set_cache_limit`.
  - `MlxArray` (RAII `mlx_array` wrapper), `Dtype`, `Stream`, `eval(&[&MlxArray])`, `async_eval(&[&MlxArray])`, `clear_cache()`, `device_recommended_max_working_set_size() -> u64`.
  - `MlxGpuExecutor`: dedicated single-thread Metal GPU command runner (`spawn() -> Self`, `run<F, R>(&self, f: F) -> Result<R, MlxError>`).
  - `SafetensorsLoader`: mmap-backed multi-shard loader inspecting per-key `.scales`/`.biases` to construct either `QuantizedLinear` (`bits`, `group_size`, `mode`) or dense `Linear` (`bf16`/`f16`/`f32`) accurately.
  - `RmsNormConfig { eps: f32, zero_centered_unshifted: bool, group_size: Option<usize>, compute_f32: bool }` and `RmsNorm::from_weight(weight: MlxArray, cfg: RmsNormConfig)` (folds `1.0 + weight` ONLY when `zero_centered_unshifted == true`).
  - `OutputGateAct { Sigmoid, Silu }` and independent `RmsNormGated::from_weight(weight: MlxArray, eps: f32, gate_act: OutputGateAct)` (weight is ALWAYS 1-centered, NEVER `+1`).
  - `GatedDeltaNetLayer`, `DeltaNetCache`, `DeltaNetSpeculativeSnapshot`, `MoeLayer` (with optional `TraceRegistry` expert histogram hook reading top-k indices only on caller-provided post-eval slice), `KvCache`, `QuantizedKvCache`, `ArraysCache`.
  - Custom MLX Metal kernel helper (`fast::metal_kernel`) + fused GatedDeltaNet recurrence kernel (`kernels/deltanet_step.metal` source string).

- [ ] **Step 1: Set up `mlx-sys` CMake build (using vendored `mlx-c` copied from `3rd/OminiX-MLX/mlx-rs/mlx-sys/src/mlx-c` into `crates/rumlx-mlx/mlx-sys/csrc/mlx-c` + `csrc/metallib_shim.cpp`)**
  - Add `csrc/metallib_shim.cpp` exporting `extern "C" int rumlx_mlx_set_metallib_path(const char* path)` calling `mlx::core::metal::set_metallib_path(std::string(path))` inside the `mlxc` CMake target, and pass `-DMLX_C_BUILD_EXAMPLES=OFF` to CMake.
  - Do **NOT** disable Metal 4 or NAX in `build.rs` (preserve full M5 Max NAX). Resolve `xcrun clang --print-runtime-dir` in `build.rs` and emit `cargo:rustc-link-search=native=<rt_dir>` + `cargo:rustc-link-lib=static=clang_rt.osx` so `__builtin_available(macOS 26.2, *)` (`___isPlatformVersionAtLeast`) links cleanly with `deployment_target=15.0`.
  - Emit `cargo:rustc-env=RUMLX_MLX_METALLIB_PATH=...` in `mlx-sys/build.rs` and embed it inside **`mlx-sys/src/lib.rs`** (`pub const MLX_METALLIB_BYTES: &[u8] = include_bytes!(env!("RUMLX_MLX_METALLIB_PATH"));`) for `rumlx-mlx/src/metallib.rs` to consume.

- [ ] **Step 2: Write failing tests in `crates/rumlx-mlx/tests/mlx_foundation_tests.rs`**
  - `test_embedded_metallib_injection_runs_matmul`: call `init_embedded_mlx_runtime(None, None)`, run `matmul` on GPU, assert exact numerical result AND extracted `mlx.metallib` exists under `~/Library/Caches/rumlx/metallib/`.
  - `test_rmsnorm_vs_rmsnorm_gated_no_double_plus_one`: verify `RmsNorm(zero_centered_unshifted=true)` with raw `0.0` produces scale `1.0`, `RmsNorm(zero_centered_unshifted=false, compute_f32=true)` with `1.0` produces scale `1.0` (NOT `2.0`), and `RmsNormGated` with weight `1.0` produces `rms_norm(x, 1.0) * act(z)` for both `Sigmoid` and `Silu`.
  - `test_deltanet_speculative_rollback_matches_clean_prefix`: run 4 tokens cleanly vs 2+3 tokens rolled back to `accepted = 1`, assert `state` and `conv_state` match within `1e-4`.
  - `test_quant_loader_inspects_real_cohere_mixed_dtypes`: open `/Volumes/DFBBDISK/ai/local/models/cohere-transcribe-2.0-8bit/model.safetensors`, assert encoder conv weight is detected as dense `BF16` while attention proj is detected as `8-bit affine group_size=64`.

- [ ] **Step 3: Implement `rumlx-mlx` modules and custom Metal kernels**
  Implement safe RAII `MlxArray`, ops/fast wrappers (`fast::rms_norm`, `fast::rope`, `fast::scaled_dot_product_attention`, `quantized_matmul`, `gather_qmm`, `metal_kernel`), single-thread `MlxGpuExecutor`, `SafetensorsLoader`, parameterized `nn/`, and fused GatedDeltaNet step kernel.

- [ ] **Step 4: Compile and test on `mac-host`**
  Run on `mac-host`: `cargo test -p rumlx-mlx -- --nocapture`
  Expected: All 4+ tests PASS on M5 Max GPU. Verify `test_embedded_metallib_injection_runs_matmul` binary also passes when copied alone to `/tmp/rumlx-mlx-reloc-test/` (**Review Focus #2**). Commit Task 2.

---

### Task 3: `rumlx-server` Shared Worker HTTP Base & Watchdog

**Files:**
- Create: `crates/rumlx-server/Cargo.toml`
- Create: `crates/rumlx-server/src/lib.rs`
- Create: `crates/rumlx-server/src/routes.rs`
- Create: `crates/rumlx-server/src/watchdog.rs`
- Create: `crates/rumlx-server/src/sse.rs`
- Test: `crates/rumlx-server/tests/server_tests.rs`

**Interfaces:**
- Consumes: `rumlx-core::{ModelEntry, EngineStats, ProgressSnapshot, TraceRegistry, ModelGraphSpec}`
- Produces:
  - `WorkerServerState`: `{ entry: ModelEntry, stats: Arc<RwLock<EngineStats>>, progress: Arc<RwLock<ProgressSnapshot>>, cancel_flag: Arc<AtomicBool>, trace: Arc<TraceRegistry> }`.
  - `build_base_router(state: Arc<WorkerServerState>) -> axum::Router`: mounts `GET /health`, `GET /v1/models` (including `capabilities`), `GET /api/stats`, `GET /api/progress`, `POST /api/cancel`, `GET /api/graph`, `GET /api/trace`, `GET /api/trace/stream` (4 Hz SSE activating expert tracing only while `subscribers > 0`), `POST /api/trace/reset`.
  - `spawn_parent_watchdog(parent_pid: u32, pipe_fd: Option<i32>, shutdown_tx: tokio::sync::watch::Sender<bool>)`: watches parent exit via `kqueue` `EVFILT_PROC` (`NOTE_EXIT`) and/or pipe EOF, triggering graceful shutdown within 100 ms.
  - `serve_worker(host: &str, port: u16, router: axum::Router, shutdown_rx: watch::Receiver<bool>) -> Result<(), ServerError>`: applies `axum::extract::DefaultBodyLimit::max(128 * 1024 * 1024)` onto the **final merged** `router` (covering all modality inference routes such as `/v1/audio/transcriptions` and `/v1/images/generations`) before binding.

- [ ] **Step 1: Write failing tests in `crates/rumlx-server/tests/server_tests.rs`**
  - `test_base_endpoints_and_capabilities`: verify `/health`, `/v1/models` (capabilities JSON), `/api/graph`, `/api/trace`, `/api/trace/reset`, `/api/cancel` set cancel flag.
  - `test_trace_stream_sse_toggles_expert_tracing`: assert `trace.expert_tracing_enabled() == false` with 0 SSE clients, flips `true` when connecting to `/api/trace/stream`, emits incremental JSON events, flips back to `false` on disconnect.
  - `test_parent_watchdog_triggers_on_pipe_eof`: create OS pipe, close write end, assert `shutdown_rx` fires within 100 ms.

- [ ] **Step 2: Implement `rumlx-server` modules**
  Implement `axum` 0.8 router, 4 Hz SSE stream with atomic subscriber counter (`Arc<AtomicUsize>`), graceful SIGTERM + watchdog shutdown.

- [ ] **Step 3: Compile & test on `mac-host`**
  Run on `mac-host`: `cargo test -p rumlx-server`
  Expected: PASS. Commit Task 3.

---

### Task 4: `rumlx-audio-io` Pure-Rust Audio Codec, Resampler & Mel Frontend

**Files:**
- Create: `crates/rumlx-audio-io/Cargo.toml`
- Create: `crates/rumlx-audio-io/src/lib.rs`
- Create: `crates/rumlx-audio-io/src/decode.rs`
- Create: `crates/rumlx-audio-io/src/resample.rs`
- Create: `crates/rumlx-audio-io/src/mel.rs`
- Create: `crates/rumlx-audio-io/src/encode.rs`
- Test: `crates/rumlx-audio-io/tests/audio_io_tests.rs`

**Interfaces:**
- Consumes: none (zero MLX/ffmpeg dependencies).
- Produces:
  - `AudioBuffer { samples: Vec<f32>, sample_rate: u32, channels: u16 }`.
  - `decode_audio_bytes(bytes: &[u8], hint_ext: Option<&str>) -> Result<AudioBuffer, AudioIoError>` (WAV/MP3/FLAC/M4A/OGG via `symphonia`, mixed to mono if requested).
  - `resample_mono(samples: &[f32], from_hz: u32, to_hz: u32) -> Result<Vec<f32>, AudioIoError>` (`rubato`).
  - `MelConfig { sample_rate: u32, n_fft: usize, hop_length: usize, win_length: usize, n_mels: usize, fmin: f32, fmax: f32, dither: f32, preemph: f32 }` and `compute_log_mel_spectrogram(mono_16k: &[f32], cfg: &MelConfig) -> Vec<f32>` (shape `[frames, n_mels]` matching `cohere_asr_v2` preprocessor).
  - `encode_wav_pcm16(samples: &[f32], sample_rate: u32) -> Vec<u8>` and `WavStreamHeader::new(sample_rate: u32, channels: u16) -> [u8; 44]` + `encode_pcm16_chunk(samples: &[f32]) -> Vec<u8>` for HTTP chunked TTS streaming.

- [ ] **Step 1: Write failing tests in `crates/rumlx-audio-io/tests/audio_io_tests.rs`**
  - `test_wav_roundtrip_and_resample_48k_to_16k`: generate 1s 440 Hz sine wave at 48 kHz, encode WAV, decode, resample to 16 kHz, assert length ≈ 16000 and peak frequency ≈ 440 Hz.
  - `test_log_mel_128_bins_matches_cohere_shape`: verify 1.0s 16 kHz audio yields exact frame count and 128 finite log-mel bins matching `/Volumes/DFBBDISK/ai/local/models/cohere-transcribe-2.0-8bit/processor_config.json`.

- [ ] **Step 2: Implement `rumlx-audio-io` (`decode.rs`, `resample.rs`, `mel.rs`, `encode.rs`)**
  Inspect `cohere-transcribe-2.0-8bit/processor_config.json` and `3rd/mlx-audio/mlx_audio/stt/models/cohere_asr_v2/` to match exact FFT window, Slaney/HTK mel filterbank, preemphasis, and per-feature normalization.

- [ ] **Step 3: Compile & test on `mac-host`**
  Run on `mac-host`: `cargo test -p rumlx-audio-io`
  Expected: PASS. Commit Task 4.

---

### Task 5: `rumlx-metal` Native Metal 4 NAX + M1–M4 MPS Runtime & `AVAssetWriter` Media Bridge

**Files:**
- Create: `crates/rumlx-metal/Cargo.toml`
- Create: `crates/rumlx-metal/build.rs`
- Create: `crates/rumlx-metal/objc/metal_bridge.h`
- Create: `crates/rumlx-metal/objc/metal_bridge.m`
- Create: `crates/rumlx-metal/objc/media_bridge.h`
- Create: `crates/rumlx-metal/objc/media_bridge.m`
- Create: `crates/rumlx-metal/kernels/nax.h`
- Create: `crates/rumlx-metal/kernels/gemm_nax.metal`
- Create: `crates/rumlx-metal/kernels/vsa_attn.metal`
- Create: `crates/rumlx-metal/kernels/ops_vae.metal`
- Create: `crates/rumlx-metal/src/lib.rs`
- Create: `crates/rumlx-metal/src/device.rs`
- Create: `crates/rumlx-metal/src/buffer.rs`
- Create: `crates/rumlx-metal/src/kernels.rs`
- Create: `crates/rumlx-metal/src/streaming.rs`
- Create: `crates/rumlx-metal/src/media.rs`
- Test: `crates/rumlx-metal/tests/metal_tests.rs`

**Interfaces:**
- Consumes: `rumlx-core::CoreError`
- Produces:
  - `MetalDeviceInfo { name: String, recommended_max_working_set_size: u64, has_metal4_nax: bool, architecture_gen: u32 }` via `probe_metal_device() -> Result<MetalDeviceInfo, MetalError>`.
  - `MetalContext` + `MetalBuffer` + `MetalCommandStream` (single-stream batched encoder submitting per-stage command buffers).
  - Native kernel launchers:
    - `hadamard_rotate_weights_i8` (input-dimension 256-block randomized Hadamard rotation applied to weights at load/conversion time) & `hadamard_rotate_quant_i8` (input-dimension 256-block Hadamard rotation applied to activations inside the producing kernel immediately BEFORE per-row INT8 quantization).
    - `gemm_w8a8_nax` (M5/M6 Metal 4 `mpp::tensor_ops::matmul2d` dynamic row-wise INT8 GEMM whose epilogue applies ONLY dequant scales + optional gated residual / LoRA accumulation, loaded from `rumlx_nax.metallib`) & `gemm_fp16_mps` (M1–M4 fallback via MPS / `rumlx_base.metallib`).
    - `vsa_attention_forward`: executes full 64-token tile pooling of $Q, K, V$, coarse block score $S_{\text{coarse}}$, dynamic $K = \lceil (1 - \text{sparsity}) \cdot N_{\text{video\_tiles}} \rceil$ selection preserving prefix full-attention rules, fine sparse attention, and `fine + gate * broadcast(softmax(S_coarse) V_pool)`.
    - `bf16_vae_ops` kernels.
  - `SsdBlockStreamer`: double-buffered async background-IO ring prefetcher reading safetensors layer/block ranges into reusable `MetalBuffer`s (supports both single-layer Qwen3-VL TextEnc and 2-block FastH3 DiT including `attn.to_gate_compress` & dynamic LoRA).
  - `AvMp4Writer`: Rust wrapper over `objc/media_bridge.m` (`AVFoundation` `AVAssetWriter` + `AVAssetWriterInput` using VideoToolbox H.264 hardware video encoding + AudioToolbox AAC audio encoding) with `new(path, width, height, fps, sample_rate, channels)`, `push_video_frame_rgb24(pts_idx, rgb)`, `push_audio_pcm_f32(samples)`, `finish()`.

- [ ] **Step 1: Write `build.rs` compiling ObjC bridges, `clang_rt.osx`, and TWO split embedded metallibs (`rumlx_base.metallib` + `rumlx_nax.metallib`)**
  - Compile ObjC bridges via `cc` linking frameworks: `Foundation`, `Metal`, `MetalPerformanceShaders`, `MetalPerformanceShadersGraph`, `Accelerate`, `AVFoundation`, `CoreMedia`, `CoreVideo`, `VideoToolbox`, `AudioToolbox`, plus `clang_rt.osx` (`xcrun clang --print-runtime-dir`). Zero Swift dependencies.
  - Compile **`rumlx_base.metallib`** (`-std=metal3.1 -mmacosx-version-min=15.0`) containing general VSA/VAE/rotation kernels loadable on all M1–M6 Macs, AND **`rumlx_nax.metallib`** (`-std=metal4.0 -mmacosx-version-min=26.0`) containing NAX `mpp::tensor_ops::matmul2d` kernels loaded ONLY when `has_metal4_nax == true`. Embed both via `include_bytes!` inside `rumlx-metal`.

- [ ] **Step 2: Write failing tests in `crates/rumlx-metal/tests/metal_tests.rs`**
  - `test_probe_m5_max_detects_metal4_nax`: assert `has_metal4_nax == true` and `recommended_max_working_set_size >= 64 GiB` on `mac-host`.
  - `test_w8a8_nax_and_fp16_gemm_accuracy`: compare GPU `gemm_w8a8_nax` and `gemm_fp16_mps` against f64 CPU reference on `[64, 5376] x [5376, 5376]` (`rel_err < 2e-2` for INT8, `< 2e-3` for FP16).
  - `test_vsa_kernel_matches_cpu_reference_with_coarse_gate`: compare GPU `vsa_attention_forward` against CPU reference (copied formula from `3rd/mmh3/crates/mmh3-core/src/dit/vsa.rs:204-265`) on non-120 tile grid (e.g. `num_video_tiles = 20`, `prefix_tiles = 2`, `sparsity = 0.9` -> `K = 2`), assert `max_abs_err < 5e-3`.
  - `test_av_asset_writer_produces_playable_mp4_with_h264_and_aac`: write 12 synthetic RGB frames + 0.5s sine audio to `/tmp/rumlx_test.mp4`, assert file exists, non-empty, starts with `ftyp` MP4 box, and `av_probe` / `ffprobe` (test-only check on host) reports both H.264 video and AAC audio streams.

- [ ] **Step 3: Implement ObjC bridges, `.metal` kernels (referencing `3rd/h3metal/kernels/` and `inf/h3-metal/h3_shaders.metal`), `streaming.rs`, and `media.rs`**

- [ ] **Step 4: Compile & test on `mac-host`**
  Run on `mac-host`: `cargo test -p rumlx-metal -- --nocapture`
  Expected: All 4+ tests PASS on M5 Max Metal 4. Commit Task 5.

---

### Task 6: `rumlx-ctl` Control Plane, Embedded Web UI & `rumlx-cli` Binary Entrypoint

**Files:**
- Create: `web/index.html`
- Create: `web/app.js`
- Create: `web/visualizer.js`
- Create: `web/styles.css`
- Create: `crates/rumlx-ctl/Cargo.toml`
- Create: `crates/rumlx-ctl/src/lib.rs`
- Create: `crates/rumlx-ctl/src/supervisor.rs`
- Create: `crates/rumlx-ctl/src/proxy.rs`
- Create: `crates/rumlx-ctl/src/api.rs`
- Create: `crates/rumlx-ctl/src/assets.rs`
- Create: `crates/rumlx-cli/Cargo.toml`
- Create: `crates/rumlx-cli/src/main.rs`
- Create: `crates/rumlx-cli/src/mock_worker.rs`
- Test: `crates/rumlx-cli/tests/ctl_integration_tests.rs`

**Interfaces:**
- Consumes: `rumlx-core::*`, `rumlx-server::*`, `rumlx-metal::probe_metal_device`
- Produces:
  - CLI binary `rumlx`:
    - `rumlx serve [--host 0.0.0.0] [--port 9000] [--models-dir /Volumes/DFBBDISK/ai/local/models] [--data-dir ~/.config/rumlx] [--mock-workers]` (when `--mock-workers` is set, forwards `--mock` to spawned child workers)
    - `rumlx worker --kind <llm|image|tts|asr|video> --model-dir <path> --host <host> --port <u16> --memory-cap-bytes <u64> --metal-wired-cap-bytes <u64> --params-json <json> [--data-dir <path>] [--parent-pid <u32>] [--mock]`
    - `rumlx models [--models-dir ...]` (prints discovered models, capabilities, hardware min-RAM status)
    - `rumlx doctor` (prints chip, Metal 4 NAX, Mach memory, Metal wired limit, embedded metallib SHA-256)
  - `Supervisor`: accepts `worker_bin: PathBuf` (default `std::env::current_exe()` in `rumlx serve`) and `serve_port: u16` (worker ports computed as `serve_port + kind.port_offset()`), manages `HashMap<ModelKind, WorkerSlot>`, enforces per-kind mutual exclusion, freezes `effective_params` ONCE per start for both `ModelFactory::estimate_budget` and `--params-json` worker spawn, calls `check_admission` with live `proc_pid_rusage` RSS (`unspent_running`), inherits parent-death pipe, captures ring-buffered logs, updates state to `Crashed { exit_code, stderr_tail }` on unexpected exit without touching other kinds.
  - Control HTTP API on `serve_port` (default `:9000`, `axum 0.8` brace syntax + `DefaultBodyLimit::max(128 * 1024 * 1024)` + streaming `Body` proxy): `GET /`, `GET /api/system`, `GET /api/models`, `POST /api/models/{id}/start`, `POST /api/models/{id}/stop`, `PUT /api/models/{id}/params`, `GET /api/models/{id}/logs`, `/proxy/{kind}/{*path}` (including TTS `ref_text` auto-fill via running ASR worker when `ref_audio` is uploaded without `ref_text`).
  - Embedded Web SPA (`rust-embed` from `web/`): Control Dashboard, 5 modality playgrounds (LLM Chat + optional vision attachment; Image txt2img/img2img; TTS text + `ref_audio` + `ref_text` + auto-ASR button; ASR audio upload/mic + timestamps; Video prompt + capability-gated frame/ref inputs), real-time speed stats panel, and interactive SVG/Canvas static architecture DAG visualizer with live layer activation counts, expandable 256-expert MoE bar/heatmap chart, and Reset Counters button.

- [ ] **Step 1: Write failing integration tests in `crates/rumlx-cli/tests/ctl_integration_tests.rs` (spawning real `env!("CARGO_BIN_EXE_rumlx")` on non-conflicting ephemeral test ports)**
  - `test_same_kind_mutex_rejects_second_start`: launch `rumlx serve --port 19100 --mock-workers` (workers on `19101..=19105`), start mock LLM, attempt starting a second LLM -> `409 Conflict`.
  - `test_crash_isolation_kill_one_worker_others_survive`: start mock LLM + mock Video via self-exec, `SIGKILL` mock Video PID, verify control plane marks Video `crashed` with exit signal while mock LLM `/health` stays `200 OK`.
  - `test_parent_death_terminates_child_workers`: kill supervisor process, verify mock worker exits within 500 ms.
  - `test_tts_proxy_auto_fills_ref_text_from_asr`: **Review Focus #4 (proxy half)** — run mock ASR returning `"hello world"` + mock TTS asserting `ref_text == "hello world"`, submit `POST /proxy/tts/v1/audio/speech` with `ref_audio` and empty `ref_text`, verify `200 OK`; stop mock ASR and repeat, verify `400 Bad Request` with clear message.

- [ ] **Step 2: Implement `rumlx-ctl`, embedded `web/` UI + static DAG/expert heatmap visualizer, and `rumlx-cli` entrypoint (with `--mock` worker mode)**
  Use zero-build-step clean ES modules in `web/` (`index.html`, `styles.css`, `app.js`, `visualizer.js`) embedded directly via `rust-embed` so `cargo build` needs zero Node/npm toolchain on end-user Macs!

- [ ] **Step 3: Compile & test on `mac-host`**
  Run on `mac-host`: `cargo test -p rumlx-ctl -p rumlx-cli -- --nocapture` and `cargo run -p rumlx-cli -- doctor`.
  Expected: All integration tests PASS, and `rumlx doctor` prints M5 Max + Metal 4 NAX + 128 GB Mach memory accurately. Commit Task 6.

---

### Task 7: `rumlx-llm` Text Engine (`9001` — `Qwen4-35B-A3B-Uncensored-oQ6e-mtp`)

**Files:**
- Create: `crates/rumlx-llm/Cargo.toml`
- Create: `crates/rumlx-llm/src/lib.rs`
- Create: `crates/rumlx-llm/src/config.rs`
- Create: `crates/rumlx-llm/src/tokenizer.rs`
- Create: `crates/rumlx-llm/src/qwen4/mod.rs`
- Create: `crates/rumlx-llm/src/qwen4/hc.rs`
- Create: `crates/rumlx-llm/src/qwen4/qsa.rs`
- Create: `crates/rumlx-llm/src/qwen4/ple.rs`
- Create: `crates/rumlx-llm/src/qwen4/mtp.rs`
- Create: `crates/rumlx-llm/src/qwen4/model.rs`
- Create: `crates/rumlx-llm/src/cache.rs`
- Create: `crates/rumlx-llm/src/scheduler.rs`
- Create: `crates/rumlx-llm/src/server.rs`
- Test: `crates/rumlx-llm/tests/qwen4_tests.rs`

**Interfaces:**
- Consumes: `rumlx-core::*`, `rumlx-mlx::*`, `rumlx-server::*`
- Produces:
  - `LlmFactory` implementing `ModelFactory`: computes accurate `MemoryBudget` for `Qwen4-35B-A3B-Uncensored-oQ6e-mtp` (45.37 GiB total; dynamic `PleMode::InRam` only when `non_ple + ple + kv_reserve <= 0.85 * metal_wired_limit` -> 96 GB+, `PleMode::Ssd` on 48–64 GB, clear min-RAM rejection on `<=32 GB`).
  - `Qwen4BoundarySnapshot { token_pos, full_attn_kv_len, qsa_indexer[10], deltanet[30], ple_cache, mtp_state }` with Paged prefix block size fixed to `16` (multiple of `indexer_compress_ratio = 4`).
  - `Qwen4SpeculativeWindow` rollback covering ALL 5 states: (1) 10 Full-Attn `kv.trim(rejected)`, (2) 10 `QsaIndexerSpeculativeSnapshot`, (3) 30 `DeltaNetSpeculativeSnapshot`, (4) Layer-1 `PleSpeculativeSnapshot`, (5) MTP cache rolled back to `mtp_offset_before + 1` + single-batch MTP replay of exact `(verify_out.hc_hidden[:, 0..accepted], embed(draft_tokens[0..accepted]))`.
  - `build_llm_router(...) -> axum::Router`: OpenAI `POST /v1/chat/completions` (SSE streaming, reasoning/thinking support, optional vision input governed by `effective_params["language_only"]`) + shared base routes.
  - Static `ModelGraphSpec`: Embed → PLE → 40 layers (tagged `gated_deltanet` / `full_attn_qsa`, `num_experts: 256, top_k: 8`) → LM Head → MTP Head; updates CPU `AtomicU64` layer counts per forward and post-eval MoE expert histograms when SSE viewer attached.

- [ ] **Step 1: Write failing tests in `crates/rumlx-llm/tests/qwen4_tests.rs`**
  - `test_qwen4_ple_mode_auto_selection_by_wired_limit`: assert 128 GB (108 GiB wired) picks `InRam`, 64 GB (48 GiB wired) picks `Ssd` (~27.83 GiB resident), 32 GB (24 GiB wired) rejects `oQ6e` cleanly.
  - `test_qwen4_mtp_partial_accept_rollback_exact_equivalence`: **Review Focus #3** — synthetic tiny Qwen4 model (`4 layers`: 3 DeltaNet + 1 QSA FullAttn, PLE on layer 1, 1-layer MTP, `indexer_compress_ratio = 4`): advance to token 3, run verify window of length 4 (crossing block boundary at 4), accept `accepted = 1` draft token (`rejected = 2`), run rollback + MTP target-hidden replay, generate 3 more tokens and assert logits match un-speculated baseline within `1e-4`.
  - `test_qwen4_prefix_cache_boundary_snapshot_equivalence`: prefill 32 tokens, snapshot `Qwen4BoundarySnapshot`, restore on fresh request sharing 32-token prefix + 8 new tokens, assert logits match fresh 40-token prefill within `1e-4`.

- [ ] **Step 2: Implement `rumlx-llm` referencing `3rd/OminiX-MLX/qwen4-mlx`, `3rd/OminiX-MLX/qwen4-ple-mtp`, and `3rd/omlx` (`cache/`, `speculative/`, `turboquant_kv.py`, `scheduler.py`)**
  Use `RmsNorm(zero_centered_unshifted=true)` for standard/grouped norms and 1-centered `RmsNormGated(OutputGateAct::Sigmoid)` for all 30 `linear_attn.norm` layers. Enforce bounded Paged KV block pool & prefix cache LRU strictly inside `--memory-cap-bytes`.

- [ ] **Step 3: Compile & run unit tests on `mac-host` (defer `--ignored` real-model test to Wave 4 serial GPU verification)**
  Run on `mac-host`: `cargo test -p rumlx-llm -- --nocapture`.
  Define `#[ignore]` real-model integration test `test_qwen4_real_model_e2e` (run serially in Task 12): loads `/Volumes/DFBBDISK/ai/local/models/Qwen4-35B-A3B-Uncensored-oQ6e-mtp`, opens and holds an active `/api/trace/stream` SSE subscription first (confirming `expert_tracing_enabled() == true`), generates 64 tokens via `/v1/chat/completions` SSE, and verifies coherent output, `tok/s`, MTP stats, `/api/graph` (40 layers), and non-zero `/api/trace` layer & 256-expert counts.

---

### Task 8: `rumlx-asr` ASR Engine (`9004` — `cohere-transcribe-2.0-8bit`)

**Files:**
- Create: `crates/rumlx-asr/Cargo.toml`
- Create: `crates/rumlx-asr/src/lib.rs`
- Create: `crates/rumlx-asr/src/config.rs`
- Create: `crates/rumlx-asr/src/conformer.rs`
- Create: `crates/rumlx-asr/src/decoder.rs`
- Create: `crates/rumlx-asr/src/alignment.rs`
- Create: `crates/rumlx-asr/src/model.rs`
- Create: `crates/rumlx-asr/src/server.rs`
- Test: `crates/rumlx-asr/tests/cohere_asr_tests.rs`

**Interfaces:**
- Consumes: `rumlx-core::*`, `rumlx-mlx::*`, `rumlx-audio-io::*`, `rumlx-server::*`
- Produces:
  - `AsrFactory` implementing `ModelFactory` (~2.6 GiB budget for `cohere-transcribe-2.0-8bit`, runs on all 16 GB+ Macs).
  - `build_asr_router(...) -> axum::Router`: OpenAI `POST /v1/audio/transcriptions` (multipart file upload, `language`, `transcript_mode: verbatim|clean`, `timestamp_granularities`) + shared base routes.
  - Static `ModelGraphSpec`: Mel Frontend → 8× Subsampling Conv → 48 Conformer Encoder Layers → Shared `1280→1024` Proj → 8 Decoder Layers (`8Q/4KV GQA Self-Attn` + `8Q/8KV MHA Cross-Attn`) → Alignment Head (L8/L24).

- [ ] **Step 1: Write failing tests in `crates/rumlx-asr/tests/cohere_asr_tests.rs`**
  - `test_cohere_decoder_distinguishes_self_gqa_and_cross_mha`: construct synthetic decoder matching `cohere-transcribe-2.0-8bit` dims (`hidden=1024`, Self-Attn KV proj out `512` = 4 KV heads, Cross-Attn KV proj out `1024` = 8 KV heads, shared `1280→1024` encoder proj), verify forward pass & cross-KV caching succeed without shape error.
  - `test_cohere_8bit_real_weights_load_and_transcribe`: (`#[ignore]` run serially in Task 12) load `/Volumes/DFBBDISK/ai/local/models/cohere-transcribe-2.0-8bit`, verify BF16 conv weights + 8-bit affine linears load cleanly, transcribe real English speech sample `/Volumes/DFBBDISK/ai/local/rumlx/3rd/mlx-audio/examples/voice_prompts/en_woman.wav` (verified present), assert non-empty text, RTF stats, and `/api/trace` counts on all 48 encoder + 8 decoder layers.

- [ ] **Step 2: Implement `rumlx-asr` referencing `3rd/mlx-audio/mlx_audio/stt/models/cohere_asr_v2/`**
  Include long-audio sliding window chunking + overlap merging and optional alignment head.

- [ ] **Step 3: Compile & run unit tests on `mac-host` (real-model `--ignored` runs serially in Task 12)**
  Run on `mac-host`: `cargo test -p rumlx-asr`.
  Expected: PASS.

---

### Task 9: `rumlx-tts` TTS Engine (`9003` — `fish-audio-drama-3-4bit`)

**Files:**
- Create: `crates/rumlx-tts/Cargo.toml`
- Create: `crates/rumlx-tts/src/lib.rs`
- Create: `crates/rumlx-tts/src/config.rs`
- Create: `crates/rumlx-tts/src/backbone.rs`
- Create: `crates/rumlx-tts/src/tower.rs`
- Create: `crates/rumlx-tts/src/codec.rs`
- Create: `crates/rumlx-tts/src/sampling.rs`
- Create: `crates/rumlx-tts/src/voice_cache.rs`
- Create: `crates/rumlx-tts/src/model.rs`
- Create: `crates/rumlx-tts/src/server.rs`
- Test: `crates/rumlx-tts/tests/fish_drama3_tests.rs`

**Interfaces:**
- Consumes: `rumlx-core::*`, `rumlx-mlx::*`, `rumlx-audio-io::*`, `rumlx-server::*`
- Produces:
  - `TtsFactory` implementing `ModelFactory` (22.13 GiB resident weights + ~4 GiB 64-frame DAC workspace = ~26.5 GiB peak; enforces minimum ≥36 GB Mac).
  - `VoicePrefixSnapshot { backbone_caches, tower_kv_caches: [KvCache; 13], backbone_offset: usize, tower_offset: usize }` keyed by `sha256(ref_audio || ref_text || speaker_tag)` in bounded LRU=4 cache.
  - `build_tts_router(...) -> axum::Router`: OpenAI `POST /v1/audio/speech` accepting text, optional streaming WAV/PCM, and paired `ref_audio` + `ref_text` (returning `400 Bad Request` if `ref_audio` provided without non-empty `ref_text`).
  - Static `ModelGraphSpec`: Text Tokenizer → Qwen3.5-MoE Backbone (GatedDeltaNet + FullAttn + MoE layers with expert histogram) → 13-Layer Codebook Tower → Fish S1 Causal DAC (`DECODE_FRAMES=64`).

- [ ] **Step 1: Write failing tests in `crates/rumlx-tts/tests/fish_drama3_tests.rs`**
  - `test_clone_without_ref_text_returns_400`: **Review Focus #4 (worker half)** — `POST /v1/audio/speech` with `ref_audio` and empty/missing `ref_text` -> HTTP `400`.
  - `test_voice_cache_restores_backbone_and_all_13_tower_kv_offsets`: **Review Focus #4 (cache half)** — prefill a full reference prompt (system template + `ref_text` + 12 reference audio frames -> `expected_system_rows` backbone rows and `expected_tower_frames = min(stop, T - 1)` tower steps per `drama3.py:271-382`), snapshot, mutate live caches, restore snapshot, assert Backbone offsets equal `expected_system_rows`, ALL 13 Tower `KVCache` offsets equal `expected_tower_frames`, and tensors are deep-copied independently.
  - `test_fish_drama3_uses_preshifted_f32_norm_and_silu_gate`: assert backbone builder instantiates `RmsNorm(zero_centered_unshifted=false, compute_f32=true)` and `RmsNormGated(OutputGateAct::Silu)`.
  - `test_fish_drama3_real_model_synthesizes_wav`: (`#[ignore]` run serially in Task 12) load `/Volumes/DFBBDISK/ai/local/models/fish-audio-drama-3-4bit`, open and hold `/api/trace/stream` SSE first (confirming `expert_tracing_enabled() == true`), synthesize a short sentence in 64-frame streaming DAC chunks, assert valid WAV PCM output (>0.5s, non-silent RMS > `1e-3`), RTF stats, and non-zero `/api/trace` layer & MoE expert counts.

- [ ] **Step 2: Implement `rumlx-tts` referencing `3rd/mlx-audio/mlx_audio/tts/models/fish_drama3/` (`backbone.py`, `tower.py`, `drama3.py`, `chunking.py`) and Fish S1 DAC codec**
  Reuse `rumlx-mlx/nn` GatedDeltaNet + MoE + mixed-precision affine loader (`4/8-bit` per-module config).

- [ ] **Step 3: Compile & run unit tests on `mac-host` (real-model `--ignored` runs serially in Task 12)**
  Run on `mac-host`: `cargo test -p rumlx-tts`.
  Expected: PASS.

---

### Task 10: `rumlx-image` Image Engine (`9002` — `Qwen-Image-2.1-Turbo`)

**Files:**
- Create: `crates/rumlx-image/Cargo.toml`
- Create: `crates/rumlx-image/src/lib.rs`
- Create: `crates/rumlx-image/src/config.rs`
- Create: `crates/rumlx-image/src/text_encoder.rs`
- Create: `crates/rumlx-image/src/transformer.rs`
- Create: `crates/rumlx-image/src/vae.rs`
- Create: `crates/rumlx-image/src/scheduler.rs`
- Create: `crates/rumlx-image/src/pipeline.rs`
- Create: `crates/rumlx-image/src/server.rs`
- Test: `crates/rumlx-image/tests/qwen_image21_tests.rs`

**Interfaces:**
- Consumes: `rumlx-core::*`, `rumlx-mlx::*`, `rumlx-server::*`
- Produces:
  - `ImageFactory` implementing `ModelFactory`: computes runtime `MemoryBudget` based on `quantize` (`4 | 8 | none`) and `TextEncoderPolicy` (`Resident` on ≥48 GB, `UnloadAfterEncode` on 32–36 GB, `SsdLayerStream` on ≤24 GB for the 15.8 GiB unquantized BF16 Qwen3-VL-8B TextEnc).
  - `build_image_router(...) -> axum::Router`: OpenAI `POST /v1/images/generations` (txt2img + `image_b64` & `image_strength` img2img, `width`/`height`/`steps`/`seed`/`guidance`/`negative_prompt`) + `/api/progress` + `/api/cancel` + shared base routes.
  - Static `ModelGraphSpec`: Qwen3-VL-8B TextEnc → 32 `QwenImage21TransformerBlock`s (per denoising step) → `AutoencoderKLQwenImage21` VAE.

- [ ] **Step 1: Write failing tests in `crates/rumlx-image/tests/qwen_image21_tests.rs`**
  - `test_image_budget_selects_text_enc_policy_by_ram`: assert 128 GB picks `Resident`, 32 GB picks `UnloadAfterEncode`, 16 GB picks `SsdLayerStream` (`skip_quantization=true` for TextEnc, `-q 4` lazy per-shard quantization for DiT).
  - `test_qwen21_flow_match_4step_sigmas_and_3axis_rope`: load the 8-node `sample_sigmas` from `/Volumes/DFBBDISK/ai/local/models/Qwen-Image-2.1-Turbo/model_index.json`, append terminal `0.0` (9 nodes), linearly interpolate `steps + 1 = 5` nodes, and assert exact schedule `[1.0, 0.95418, 0.89508, 0.704534, 0.0]` (`shift = 1.0`, `guidance = 1.0`, matching `3rd/mflux/src/mflux/models/qwen21/model/qwen21_scheduler.py:94-106`) plus 3-axis RoPE `[16, 56, 56]` output shapes.
  - `test_qwen_image21_turbo_real_generation`: (`#[ignore]` run serially in Task 12) load `/Volumes/DFBBDISK/ai/local/models/Qwen-Image-2.1-Turbo` with `quantize=4`, generate `512x512` 4-step PNG, assert valid non-blank PNG (pixel stddev > 5.0), prompt LRU cache speedup on second run, and `/api/trace` counts (`32 layers × 4 steps`).

- [ ] **Step 2: Implement `rumlx-image` referencing `3rd/mflux/src/mflux/models/qwen21/`**
  Implement lazy shard-by-shard DiT quantization during load (never materializing full 31 GB BF16 first), unquantized Qwen3-VL-8B TextEnc with per-layer SSD streaming fallback for ≤24 GB Macs, prompt LRU cache, tiled VAE option, and inter-step cancel check.

- [ ] **Step 3: Compile & run unit tests on `mac-host` (real-model `--ignored` runs serially in Task 12)**
  Run on `mac-host`: `cargo test -p rumlx-image`.
  Expected: PASS.

---

### Task 11: `rumlx-video` Video Engine (`9005` — `FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree`)

**Files:**
- Create: `crates/rumlx-video/Cargo.toml`
- Create: `crates/rumlx-video/src/lib.rs`
- Create: `crates/rumlx-video/src/config.rs`
- Create: `crates/rumlx-video/src/text_encoder.rs`
- Create: `crates/rumlx-video/src/modulation.rs`
- Create: `crates/rumlx-video/src/dit.rs`
- Create: `crates/rumlx-video/src/video_vae.rs`
- Create: `crates/rumlx-video/src/audio_vae.rs`
- Create: `crates/rumlx-video/src/pipeline.rs`
- Create: `crates/rumlx-video/src/server.rs`
- Test: `crates/rumlx-video/tests/fasth3_tests.rs`

**Interfaces:**
- Consumes: `rumlx-core::*`, `rumlx-metal::*`, `rumlx-server::*`
- Produces:
  - `VideoFactory` implementing `ModelFactory`: decouples compute precision (`Metal4NaxInt8` ~20.5 GiB DiT vs `MpsFp16` ~41.05 GiB DiT) from residency (`Resident`, `Staged`, `AdaptiveBlockStream`), ALWAYS streaming Qwen3-VL-32B TextEnc (50/64 layers, 45.4–49.5 GiB BF16) layer-by-layer on `<96 GB` (and by default on 128 GB to keep video peak at ~35–40 GiB with prompt embedding cache!).
  - `build_video_router(...) -> axum::Router`: OpenAI-style `POST /v1/videos/generations` (strictly gating `ref2va`/`fl2va` on `entry.capabilities`; returning `400 Unsupported for current checkpoint` when `transformer_ref` absent) + `/api/progress` + `/api/cancel` + shared base routes.
  - Static `ModelGraphSpec`: Streamed Qwen3-VL-32B TextEnc (50 layers) → 2 Refiner Blocks → 50 MiniMaxH3 DiT Blocks (VSA + `to_gate_compress`) → Video VAE + Audio VAE → `AVAssetWriter` MP4.

- [ ] **Step 1: Write failing tests in `crates/rumlx-video/tests/fasth3_tests.rs`**
  - `test_video_ref2va_rejected_when_transformer_ref_absent`: **Review Focus #5 (capability half)** — pass `reference_image` to `/v1/videos/generations` with `capabilities.ref2va == false` -> HTTP `400`.
  - `test_video_tier_selection_decouples_nax_and_residency`: assert (a) 128 GB M5 NAX -> `StreamedTextEnc + ResidentInt8DiT + Bf16Vae` (~38 GiB budget), (b) 32 GB M5 NAX -> `StreamedTextEnc + StagedInt8DiT` (~24 GiB), (c) 36 GB M4 no-NAX -> `StreamedTextEnc + AdaptiveBlockStreamFp16DiT` (~20 GiB), (d) 16 GB any chip (with `safety_margin = 2.4 GiB`, `metal_wired_limit = 11.5 GiB`) -> `StreamedTextEnc + TwoBlockStreamDiT + Fp16Vae` with `hard_ram_cap_bytes <= 13.6 GiB` (target `~12.0 GiB` matching `inf/h3-metal` 10.6–10.8 GiB peak) and `metal_wired_bytes <= 0.90 * 11.5 GiB` so `check_admission` succeeds at low-res preset (`640x384, 33 frames`) and rejects cleanly if params exceed cap.
  - `test_fasth3_vsa_dynamic_k_calculation`: assert `tile_size = 64, sparsity = 0.9` gives `K = ceil(0.1 * N)` for `N = 12, 120, 528` (`2, 12, 53`).
  - `test_fasth3_real_t2av_generation_under_42gib`: (`#[ignore]` run serially in Task 12) load `/Volumes/DFBBDISK/ai/local/models/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree`, generate a `768x448, 49 frames, 4 steps` MP4 with audio, assert valid MP4 (H.264 + AAC), peak RSS ≤ 44 GiB, warm run latency logged, and `/api/trace` counts (`50 DiT layers × 4 steps`).

- [ ] **Step 2: Implement `rumlx-video` referencing `3rd/mmh3`, `3rd/h3metal/docs/design.md`, and `inf/h3-metal/`**
  Implement precomputed 4-step `[999, 749, 500, 250]` modulation tables, dynamic-K VSA with pooled-QKV broadcast coarse branch via `attn.to_gate_compress`, Hadamard-256 rotated W8A8 NAX DiT + LoRA fusion, single-layer SSD TextEnc streamer, FastH3-aware DiT block streamer for low-RAM / M1–M4 Macs, BF16 Video VAE, Audio VAE, and `AVAssetWriter` MP4 muxing.

- [ ] **Step 3: Compile & run unit tests on `mac-host` (real-model `--ignored` runs serially in Task 12)**
  Run on `mac-host`: `cargo test -p rumlx-video`.
  Expected: PASS.

---

### Task 12: Wire All 5 Engines in `rumlx-cli`, Full Integration & Relocated Single-Binary Packaging

**Files:**
- Modify: `crates/rumlx-cli/Cargo.toml`
- Modify: `crates/rumlx-cli/src/main.rs` (dispatch real `rumlx-llm`, `rumlx-image`, `rumlx-tts`, `rumlx-asr`, `rumlx-video` workers & register all 5 `ModelFactory`s in `rumlx-ctl`)
- Create: `scripts/install-macos.sh`
- Create: `README.md`
- Test: `crates/rumlx-cli/tests/e2e_relocated_binary_tests.rs`

**Interfaces:**
- Consumes: all 12 library workspace crates (13 workspace crates total).
- Produces: single standalone release Mach-O binary `target/release/rumlx` (with embedded Web UI + embedded `mlx.metallib` + embedded `rumlx_base.metallib` + embedded `rumlx_nax.metallib`).

- [ ] **Step 1: Wire all 5 `ModelFactory` implementations into `rumlx-ctl` and all 5 worker entrypoints into `rumlx-cli/src/main.rs`**
  Ensure `rumlx worker --kind <k>` for MLX kinds (`llm|image|tts|asr`) ALWAYS invokes `rumlx_mlx::init_embedded_mlx_runtime(...)` as the very first call before touching any MLX symbol.

- [ ] **Step 2: Build release binary on `mac-host`, run serial real-model `--ignored` verifications (1 model at a time!), and run relocated standalone binary E2E test**
  Run on `mac-host`:
  1. `cargo build --release` and `target/release/rumlx doctor`.
  2. Run the 5 real-model `--ignored` tests **strictly serially** (one crate at a time so total GPU wired memory stays safely within `mac-host` limits): `rumlx-asr` → `rumlx-image` → `rumlx-tts` → `rumlx-llm` → `rumlx-video`.
  3. Copy ONLY `target/release/rumlx` into an empty dir `/tmp/rumlx-standalone-verify/rumlx` (NO sibling `.metallib`, NO `target/`, NO Python, NO `ffmpeg` in `PATH`) (**Review Focus #2**).
  4. Launch `/tmp/rumlx-standalone-verify/rumlx serve --port 19000 --models-dir /Volumes/DFBBDISK/ai/local/models` (workers automatically bind `19001..=19005`, avoiding any existing host service on `:9000`/`:9001`), verify `GET /`, `GET /api/system`, `GET /api/models` (all 5 models), start/verify/stop modalities + verify simultaneous crash-isolation (kill one worker while another serves requests) and clean parent shutdown leaving 0 orphan workers!

- [ ] **Step 3: Write `scripts/install-macos.sh` & concise `README.md`, run full workspace unit test suite on `mac-host`, and commit**
  Run on `mac-host`: `cargo test --workspace`
  Expected: 100% PASS, zero warnings in release build. Commit Task 12.
