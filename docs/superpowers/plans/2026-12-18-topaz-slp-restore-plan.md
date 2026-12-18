# Topaz-StarLightPrecise (`rumlx-restore`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` (or swarm coordinated execution per user directive) to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement pure-Rust, zero-Python-runtime inference for `Topaz-StarLightPrecise` (SLP26: 3B NaDiT + 3D Causal VAE) inside `rumlx` as a dedicated 6th modality (`ModelKind::Restore`, `:9006`), complete with loopback-locked local Web UI (`修复·9006`), CLI (`rumlx restore`), macOS `ffmpeg` streaming media I/O, faithful BF16 50-step baseline verification on `mac-host`, and incremental Tier 1 (lossless) + Tier 2 (near-lossless cache & sensitive-layer Q8) optimization A/B validation.

**Architecture:** Add a new workspace crate `crates/rumlx-restore` built on `rumlx-mlx` (MLX v0.32.5 native `NDHWC` `conv3d`, `fast::scaled_dot_product_attention`, `fast::metal_kernel`, `ops::quantize` / `ops::quantized_matmul`, `MlxGpuExecutor`) while leaving `crates/rumlx-video` (`MiniMaxH3Fast`, `:9005`) untouched. Extend `rumlx-core` with `ModelKind::Restore` (`port_offset = 6`, default `:9006`), `ArchitectureId::TopazStarLightPrecise`, and `ModelCapabilities::video_restore`; extend `rumlx-ctl` with loopback-only + same-origin `/api/fs/{pick-video,list,video}` and `/proxy/restore*` guards plus `:9006` loopback worker binding; extend `rumlx-cli` and `web/` with `rumlx restore`, mock worker support, and the `#studio-restore` UI panel.

**Tech Stack:** Rust 2024 (`1.100.1`), `rumlx-mlx` (MLX v0.32.5 + custom MSL via `fast::metal_kernel`), `rumlx-core`, `rumlx-server`, `rumlx-ctl` (`axum 0.8`, `tower-http`), `safetensors`, `memmap2`, `half`, `bytemuck`, `tokio`, macOS `ffmpeg`/`ffprobe` + `osascript`, embedded vanilla HTML/JS Web UI.

**Spec:** `docs/superpowers/specs/2026-12-18-topaz-slp-restore-design.md` (approved at commit `3986469`; upstream reference pinned to `https://github.com/dfbb/videomod@a8d541a`).

---

## Global Constraints

- **Build & verification host**: All builds, `cargo test --workspace`, inference benchmarks, and visual QA MUST run on `mac-host` (Apple M5 Max 128 GB, macOS 27.2.1, Rust 1.100.1, Xcode 27.2) via `mac-host` MCP (preferred) or `ssh dfbb@mac-host`.
- **Pure Rust inference**: Zero Python runtime, zero Topaz `.so`/encrypted blob dependencies, zero third-party ZIP/pickle crates; `ffmpeg` / `ffprobe` CLI allowed exclusively inside `crates/rumlx-restore` for video decode/encode.
- **Zero intrusion on `:9005`**: `crates/rumlx-video` (`MiniMaxH3Fast`) MUST NOT be modified.
- **Global compute dtype**: Strictly **BF16** (FP32 only inside GroupNorm/RMSNorm variance reductions, RoPE angle generation before BF16 cast prior to `cos`/`sin`, and timestep/schedule scalars); never switch diffusion to FP16 (NaN at ~step 39).
- **Model assets & manifest rule**: Target model `/Volumes/DFBBDISK/ai/local/models/Topaz-StarLightPrecise`; **never** read stale absolute paths from `nadit_blocks_3b/block_manifest.json` — resolve all files relative to `model_dir` and never mutate files inside `model_dir`.
- **Upstream reference rule**: Upstream anchor is `dfbb/videomod@a8d541a` (inline formulas in spec Sections 5–6); local `/Volumes/DFBBDISK/ai/topaz/videomod` is at older `8c1a103` and MUST NOT be mutated.
- **Security boundary (User Decision `1B`)**: `/api/fs/*`, `/proxy/restore*` (including alias `/proxy/video_restore*`), and `:9006` worker itself (NO `CorsLayer::permissive()`) are strictly loopback-only (`127.0.0.1` / `::1`) with `Host` (DNS-rebinding guard matching loopback + bound port), `Origin` (reject `"null"` / cross-origin / port mismatch against validated `Host`), and `Sec-Fetch-Site` (`same-origin` / `none`) enforcement; non-loopback or missing `ConnectInfo` fails closed with `403 local_only`, cross-origin/bad-Host returns `403 forbidden_origin`. `:9000` strips `Origin` and `Sec-Fetch-Site` only after verifying them before forwarding to `:9006`.
- **Concurrency & HTTP output boundary (User Decision `2A`)**: `:9006` uses single-slot mutual exclusion returning `429 restore_worker_busy` when busy (no multi-job queue); HTTP `POST /v1/restore/jobs` strictly outputs same-directory non-overwriting `<stem>_slp[_N].mp4` and rejects/disallows custom `output_path` or `overwrite`.
- **Optimization red line**: Reducing `steps` (e.g. `50 -> 20`) or reducing/skipping CFG (`cfg_scale`, `--cfg-cache`) MUST ONLY appear as clearly labeled user parameter suggestions and MUST NEVER be counted as optimization speedup. Every optimization A/B benchmark runs at locked `steps=50, cfg_scale=7.5` (full dual-branch CFG) with 3 alternating runs (median wall-time) and immediate revert if quality drops or runtime regresses:
  - Tier 1 (lossless): `PSNR >= 45 dB`, `SSIM >= 0.998` vs previous kept version, zero visual regression, strictly faster.
  - Tier 2 (near-lossless caches): `PSNR >= 38 dB`, `SSIM >= 0.985` vs Rust 50-step BF16 baseline, `ΔPSNR >= -0.15 dB` and `ΔSSIM >= -0.002` vs `test_slp.mp4` scaled (`lanczos`) to `960x720`, `f00/f22/f45` visual QA pass, significantly faster; cross-verified on `test.mp4` `480p` before default enable.
  - Tier 2 (`T2-5` Q8): `PSNR >= 40 dB`, `SSIM >= 0.99` vs Rust baseline, same `test_slp.mp4` guard & visual QA, strictly faster; load-time in-memory `ops::quantize(w, Some(64), Some(8), "affine")` in `resident` mode only (`streaming` mode stays BF16).

## Review Focus

1. **Non-loopback & cross-origin probing on `/api/fs/*` and `/proxy/restore*`**: A LAN client (`192.168.x.x`) or cross-site browser page (`Origin: https://evil.example`) calling `/api/fs/list`, `/api/fs/video`, `/api/fs/pick-video`, or `/proxy/restore/v1/restore/jobs` MUST receive `403` (`local_only` / `forbidden_origin`) without reading disk, invoking `osascript`, or launching a worker job. *(Pinned in Task 8.)*
2. **Path traversal, non-video extensions, output collision & HTTP field injection**: `..` path segments or non-video extensions on `/api/fs/{list,video}` MUST return `400`; existing `<stem>_slp.mp4` MUST auto-number to `<stem>_slp_1.mp4` without overwriting source or prior outputs; HTTP `POST /v1/restore/jobs` MUST reject unknown fields (`output_path`, `overwrite`) via `#[serde(deny_unknown_fields)]`. *(Pinned in Tasks 2, 7, 8.)*
3. **Edge video geometries & lengths (`N=1`, `N=46`, odd `orig_w`, non-16-multiple `scaled_w`, audio-less clip, ultra-wide `2160x720`)**: Temporal reflection MUST handle `N=1 -> [0]` and `N=46 -> 49` (`..., 45, 44, 43, 42`); width scaling MUST produce even `>= 2`, reflect-pad right to multiple of 16, and crop back; audio-less inputs MUST omit `-map 1:a:0`; `2160x720` MUST cap `decode_latent_step = 1` to avoid 2 GiB int32 overflow. *(Pinned in Tasks 2, 4, 5.)*
4. **Malformed `.pt` archives, missing safetensors keys & stale `block_manifest.json`**: Compressed (`compress_type != 0`), big-endian, or non-`BFloat16Storage` `.pt` files and missing/unexpected tensor keys in VAE/IO/NaDiT blocks MUST fail fast with explicit errors; stale absolute paths in `block_manifest.json` MUST be completely ignored. *(Pinned in Tasks 3, 5, 6.)*
5. **Mid-job cancellation, `ffmpeg` child-process cleanup & single-slot busy recovery**: Cancelling a running job during encode/diffusion/decode MUST abort promptly, terminate active `ffmpeg` child processes, delete incomplete `.tmp` output files, release the single-slot lock, and allow the next job to succeed cleanly while concurrent submits during execution get `429 restore_worker_busy`. *(Pinned in Tasks 4, 7.)*

---

## File Structure Map

**Modified existing files:**
- `Cargo.toml` — add `crates/rumlx-restore` workspace member and workspace dependency.
- `crates/rumlx-core/src/model_kind.rs` — add `ModelKind::Restore`, `ArchitectureId::TopazStarLightPrecise`, `ModelCapabilities::video_restore`.
- `crates/rumlx-core/src/discovery.rs` — detect `Topaz-StarLightPrecise` directory at level 1 without recursing into `nadit_blocks_3b/`.
- `crates/rumlx-core/src/config.rs` — add hardware-adaptive default params for `TopazStarLightPrecise`.
- `crates/rumlx-core/tests/core_tests.rs` — add unit tests for `ModelKind::Restore`, discovery, and defaults.
- `crates/rumlx-server/src/lib.rs` — add `serve_worker_loopback_strict` / `serve_worker_loopback_strict_on_listener` (NO `CorsLayer::permissive()`, `ConnectInfo<SocketAddr>` injection, loopback + `Host` + `Origin`/`Sec-Fetch-Site` guard across the entire `:9006` router including `/api/cancel`).
- `crates/rumlx-ctl/Cargo.toml` — add `tower.workspace = true` to `[dev-dependencies]` for `oneshot` `ConnectInfo` security tests.
- `crates/rumlx-ctl/src/supervisor.rs` — stop `ModelKind::Restore` on shutdown, add `TopazStarLightPrecise` budgets (BF16 resident, Q8 resident, BF16 streaming), unify `worker_bind_host(kind)` / `local_connect_host_for_kind(kind)` across spawn, `/health` readiness poller, `running_worker_endpoint`, and `build_openai_example`.
- `crates/rumlx-ctl/src/api.rs` — enable `ConnectInfo<SocketAddr>`, split `/api/fs/{pick-video,list,video}` outside `CorsLayer::permissive()`, mount outer `axum::middleware::from_fn` loopback+`Host`+same-origin guard outside `CorsLayer::permissive()` for `/api/fs*`, `/proxy/restore*`, and `/proxy/video_restore*` (intercepting `OPTIONS` preflight without breaking existing `/proxy/llm/*` tests).
- `crates/rumlx-ctl/src/proxy.rs` — strip verified `Origin` and `Sec-Fetch-Site` headers when forwarding `/proxy/restore*` to `:9006`.
- `crates/rumlx-cli/Cargo.toml` — add `rumlx-restore` dependency.
- `crates/rumlx-cli/src/main.rs` — register `RestoreFactory`, handle `ModelKind::Restore` in `cmd_worker` and `load_or_synthesize_entry`, add `Commands::Restore(RestoreArgs)`.
- `crates/rumlx-cli/src/mock_worker.rs` — add `ModelKind::Restore` mock routes and 5-node DAG.
- `web/index.html`, `web/app.js`, `web/visualizer.js` — add `修复·9006` nav tab, `#studio-restore` workspace, local picker + directory browser modal, side-by-side Range video comparison, `403 local_only` banner, and DAG layout.

**Created files (`crates/rumlx-restore`):**
- `crates/rumlx-restore/Cargo.toml`
- `crates/rumlx-restore/src/lib.rs` — crate exports, `RestoreFactory`, `run_worker` re-export.
- `crates/rumlx-restore/src/config.rs` — config enums/structs, resolution/padding geometry, `padded_frame_indices`, `effective_decode_latent_step`, safe same-dir output path resolver, `RestoreFactory` (`ModelFactory`), 5-node graph spec.
- `crates/rumlx-restore/src/pt_loader.rs` — zero-dep pure-Rust `ZIP_STORED` + minimal pickle BF16 `.pt` tensor loader.
- `crates/rumlx-restore/src/media.rs` — macOS `ffmpeg` / `ffprobe` binary discovery, probe, streaming `FrameReader` (`-fps_mode passthrough` + reflection ring buffer + width reflect-pad), streaming `FrameWriter` (`-frames:v N`, atomic `.tmp` rename, child kill on drop/cancel).
- `crates/rumlx-restore/src/vae.rs` — native `NDHWC` `VideoAutoencoder3D` (`Encoder3D`, `Decoder3D`, `UNetMidBlock3D`, `SelfAttention3D`, `InflatedCausalConv3d` with `spatial_same`, `framewise_norm`, `ResnetBlock3D`, `Downsample3D` bottom/right asymmetric pad, `Upsample3D`, streaming encode/decode, lazy 288 MB decoder hot-swap).
- `crates/rumlx-restore/src/schedule.rs` — flow-matching `uniform_trailing_timesteps`, `timestep_transform`, `latent_condition_noise(cond, base_noise, aug_noise, noise_scale)`, `cfg_combine`, `euler_v_lerp_step`, `temporal_chunks`, `temporal_weights`, `blend_temporal_chunks`, per-chunk `(base_noise, aug_noise)` dump/load, `--cfg-cache` user-suggestion schedule.
- `crates/rumlx-restore/src/dit.rs` — `NaDiT3B` (`IoComponents`, 32 `NaMMSRTransformerBlock`s, `BlockResidency::{Resident, Streaming}`, `PrecisionMode::{Bf16, Q8Mixed}`, `window_slices`, 3D `mm_rope` & `text_rope` with BF16 angle rounding and separate pos/neg cache keys, Block 0 shared `qkv_v`, batched CFG GEMMs, fused `mlp_gu`).
- `crates/rumlx-restore/src/kernels.rs` — `fast::metal_kernel` fused BF16 MSL kernels (6 NaDiT + 3 native-NDHWC VAE, all `int64_t` indexing, 100% full-buffer functional writes) + compiled-graph comparison helper.
- `crates/rumlx-restore/src/step_cache.rs` — Tier 2 algorithmic caches (`FBCache`, `TaylorSeer` 1st/2nd-order, `TeaCache` / `MagCache`, error-guarded smooth velocity cache `T2-4`).
- `crates/rumlx-restore/src/pipeline.rs` — end-to-end streaming orchestration, single-scalar per-step finite guard, stage timing metrics, cancellation propagation.
- `crates/rumlx-restore/src/server.rs` — `:9006` single-slot async job Axum router + `MlxGpuExecutor` worker runtime.
- `crates/rumlx-restore/tests/restore_tests.rs` — integration & contract test suite.
- `docs/superpowers/plans/2026-12-18-topaz-slp-restore-bench-ledger.md` — `mac-host` baseline + Tier 1 / Tier 2 A/B decision ledger.

---

## Phase A: Full-Stack Pure-Rust Faithful Baseline (Tasks 1–10)

### Task 1: `rumlx-core` 6th Modality Contract (`ModelKind::Restore`, Discovery & Hardware Defaults)

**Files:**
- Modify: `crates/rumlx-core/src/model_kind.rs:9-171`
- Modify: `crates/rumlx-core/src/discovery.rs:515-596`
- Modify: `crates/rumlx-core/src/config.rs:200-248`
- Modify (compile-continuity stubs for exhaustive `match` arms): `crates/rumlx-ctl/src/supervisor.rs:1281,1655`, `crates/rumlx-cli/src/main.rs:405,524`, `crates/rumlx-cli/src/mock_worker.rs:64,133`
- Test: `crates/rumlx-core/tests/core_tests.rs`

**Interfaces:**
- Consumes: Existing `ModelKind`, `ArchitectureId`, `ModelCapabilities`, `HardwareProfile`, `inspect_model_dir_shallow`, `hardware_default_params`.
- Produces:
  - `ModelKind::Restore` (`ModelKind::ALL` len = 6, `port_offset() -> 6`, `default_port() -> 9006`, `as_str() -> "restore"`, `FromStr` accepts `"restore"` and `"video_restore"`).
  - `ArchitectureId::TopazStarLightPrecise` (`as_str() -> "topaz_starlight_precise"`).
  - `ModelCapabilities { pub video_restore: bool, .. }` (with `#[serde(default)]` so existing serialized state remains backwards-compatible).
  - Discovery recognition of `Topaz-StarLightPrecise` directory when all 6 anchor files exist: `nadit_blocks_3b/blocks/block_0000.safetensors`, `nadit_blocks_3b/io_components/vid_in.safetensors`, `vae_encoder_bf16.safetensors`, `vae_decoder_bf16.safetensors`, `pos_emb.pt`, `neg_emb.pt`.

- [ ] **Step 1: Write failing tests in `crates/rumlx-core/tests/core_tests.rs`**

Add tests:
- `test_model_kind_restore_contract`: asserts `ModelKind::ALL.len() == 6`, `ModelKind::Restore.port_offset() == 6`, `default_port() == 9006`, `port_for_serve(19000) == 19006`, `as_str() == "restore"`, `"restore".parse() == Ok(ModelKind::Restore)`, `"video_restore".parse() == Ok(ModelKind::Restore)`, `ArchitectureId::TopazStarLightPrecise.as_str() == "topaz_starlight_precise"`.
- `test_discover_topaz_starlight_precise_shallow_no_recurse`: creates tempdir with the 6 required anchor files (plus a dummy `nadit_blocks_3b/config.json` that would falsely look like a child model if recursed), runs `discover_models`, asserts exactly 1 entry with `kind == ModelKind::Restore`, `arch == ArchitectureId::TopazStarLightPrecise`, `capabilities.video_restore == true`, and `nadit_blocks_3b` is NOT discovered as a nested model.
- `test_hardware_default_params_topaz_slp`: asserts `total_ram_bytes = 128 * GIB` gives `block_residency == "resident"`, `precision == "bf16"`, `resolution_mode == "auto"`, `steps == 50`, `cfg_scale == 7.5`, `cfg_cache == false`, `decoder == "vae_decoder_bf16.safetensors"`; and `total_ram_bytes = 16 * GIB` gives `block_residency == "streaming"`, `precision == "bf16"`.

- [ ] **Step 2: Run targeted tests on `mac-host` to verify they fail**

Run on `mac-host`: `cargo test -p rumlx-core -- test_model_kind_restore_contract test_discover_topaz_starlight_precise_shallow_no_recurse test_hardware_default_params_topaz_slp`
Expected: FAIL to compile (`ModelKind::Restore` / `ArchitectureId::TopazStarLightPrecise` / `video_restore` undefined).

- [ ] **Step 3: Implement `ModelKind::Restore`, `ArchitectureId::TopazStarLightPrecise`, discovery, hardware defaults & workspace match stubs**

- `crates/rumlx-core/src/model_kind.rs`: add `ModelKind::Restore` (offset `6`, `"restore"`, `FromStr` `"restore" | "video_restore"`), update `ModelKind::ALL` to `[ModelKind; 6]`, add `ArchitectureId::TopazStarLightPrecise` (`"topaz_starlight_precise"`), add `#[serde(default)] pub video_restore: bool` to `ModelCapabilities`.
- `crates/rumlx-core/src/discovery.rs`: inside `inspect_model_dir_shallow` (right after `modular_model_index.json` / `model_index.json` and before `config.json`), check `is_topaz_slp_dir(dir)` verifying all 6 anchor files exist; return `ModelInspection::Recognized` with `ModelKind::Restore`, `ArchitectureId::TopazStarLightPrecise`, `ModelCapabilities { video_restore: true, ..Default::default() }`, `compute_dir_disk_bytes(dir)`, and baseline `default_params` JSON. Because `inspect_model_dir_shallow` succeeds at level 1, `discover_models` never recurses into `nadit_blocks_3b/`.
- `crates/rumlx-core/src/config.rs`: add `ArchitectureId::TopazStarLightPrecise` match arm in `hardware_default_params`: `block_residency = if hw.total_ram_bytes >= 24 * GIB { "resident" } else { "streaming" }`, `precision = "bf16"`, `resolution_mode = "auto"`, `decoder = "vae_decoder_bf16.safetensors"`, `step_cache_mode = "off"` (updated only after Task 13/14 acceptance), `steps = 50`, `cfg_scale = 7.5`, `cfg_cache = false`, `noise_scale = 0.25`, `seed = 42`, `shared_noise = false`, `chunk_size = 9`, `overlap = 3`, `vae_split_size = 4`.
- **Workspace compile-continuity stubs (so every single commit from Task 1 onward passes `cargo check --workspace --all-targets`)**:
  - `crates/rumlx-ctl/src/supervisor.rs:1281` (`fallback_architecture_budget`): add `ArchitectureId::TopazStarLightPrecise` budget arm.
  - `crates/rumlx-ctl/src/supervisor.rs:1655` (`build_openai_example`): add `ModelKind::Restore` arm returning `/v1/restore/jobs` loopback curl example.
  - `crates/rumlx-cli/src/main.rs:405` (`cmd_worker`): add temporary `ModelKind::Restore => anyhow::bail!("restore worker not yet wired")` (replaced with `rumlx_restore::run_worker` in Task 9).
  - `crates/rumlx-cli/src/main.rs:524` (`load_or_synthesize_entry`): add `ModelKind::Restore => (ArchitectureId::TopazStarLightPrecise, ModelCapabilities { video_restore: true, ..Default::default() })`.
  - `crates/rumlx-cli/src/mock_worker.rs:64,133`: add minimal `ModelKind::Restore` arm in `run_mock_worker` and `build_mock_graph` (expanded in Task 9).

- [ ] **Step 4: Run `cargo test -p rumlx-core` & `cargo check --workspace --all-targets` on `mac-host`**

Run on `mac-host`: `cargo test -p rumlx-core && cargo check --workspace --all-targets`
Expected: PASS (all existing + 3 new core tests pass AND full workspace compiles cleanly).

- [ ] **Step 5: Commit**

```bash
git add crates/rumlx-core crates/rumlx-ctl/src/supervisor.rs crates/rumlx-cli/src/main.rs crates/rumlx-cli/src/mock_worker.rs
git commit -m "feat(core): add ModelKind::Restore and TopazStarLightPrecise discovery contract"
```

---

### Task 2: Scaffold `crates/rumlx-restore` + Geometry, Reflection Padding, Step Guard & Safe Output Path

**Files:**
- Modify: `Cargo.toml:3-39`
- Create: `crates/rumlx-restore/Cargo.toml`
- Create: `crates/rumlx-restore/src/lib.rs`
- Create: `crates/rumlx-restore/src/config.rs`
- Create: `crates/rumlx-restore/tests/restore_tests.rs`

**Interfaces:**
- Consumes: `rumlx_core::{ArchitectureId, HardwareProfile, MemoryBudget, ModelCapabilities, ModelEntry, ModelFactory, ModelKind, ModelGraphSpec, GraphNode, GraphEdge, GIB}`.
- Produces (`crates/rumlx-restore/src/config.rs`):
  - `pub enum ResolutionMode { Auto, P480, P720 }`
  - `pub enum BlockResidency { Resident, Streaming }`
  - `pub enum PrecisionMode { Bf16, Q8Mixed }`
  - `pub enum OptProfile { Baseline, Tier1, Tier2 }`
  - `pub enum StepCacheMode { Off, FbCache, TaylorSeer, TeaCache, MagCache, VelocityGuard }`
  - `pub struct GeometryPlan { pub orig_w: usize, pub orig_h: usize, pub target_h: usize, pub scaled_w: usize, pub padded_w: usize, pub pad_right: usize, pub orig_frames: usize, pub padded_frames: usize }`
  - `pub fn compute_geometry(orig_w: usize, orig_h: usize, orig_frames: usize, mode: ResolutionMode) -> Result<GeometryPlan, RestoreConfigError>`
  - `pub fn padded_frame_indices(orig_frames: usize) -> Vec<usize>`
  - `pub fn effective_decode_latent_step(split_size: usize, z_h: usize, z_w: usize, allow_step2: bool) -> (usize, usize)` (returns `(latent_step, first_step)`)
  - `pub fn resolve_same_dir_output_path(input: &Path) -> Result<PathBuf, RestoreConfigError>` (strictly `<parent>/<stem>_slp.mp4`, auto-numbering `_slp_1.mp4`, `_slp_2.mp4`, ... on collision; never returns `input`)
  - `pub fn resolve_cli_output_path(input: &Path, explicit_output: Option<&Path>, overwrite: bool) -> Result<PathBuf, RestoreConfigError>` (rejects `output == input` even if `overwrite == true`)
  - `pub struct RestoreEffectiveParams` (parsed from `effective_params` JSON)
  - `pub struct RestoreFactory;` implementing `ModelFactory` (`kind() == ModelKind::Restore`, `estimate_budget` matching spec 4.2 exact BF16 resident / Q8 resident / BF16 streaming numbers)
  - `pub fn build_restore_graph_spec(model_id: &str) -> ModelGraphSpec` (5 nodes: `ffmpeg_decode` -> `vae_encode` -> `nadit_3b` -> `vae_decode` -> `ffmpeg_encode`).

- [ ] **Step 1: Scaffold crate and write failing unit tests in `crates/rumlx-restore/tests/restore_tests.rs`**

Add workspace member/dependency in `Cargo.toml`, create `crates/rumlx-restore/Cargo.toml` (deps: `rumlx-core`, `rumlx-mlx`, `rumlx-server`, `safetensors`, `memmap2`, `half`, `bytemuck`, `serde`, `serde_json`, `tokio`, `axum`, `anyhow`, `thiserror`, `tracing`, `rand`, `uuid`, `libc`, `parking_lot`, `async-trait`; dev-deps: `tempfile`, `tower`, `http-body-util`), stub `src/lib.rs` and `src/config.rs`.

Write failing tests in `restore_tests.rs`:
- `test_geometry_auto_480_720_and_odd_dims`:
  - `384x288`, `Auto` -> `target_h=480, scaled_w=640, padded_w=640, pad_right=0`.
  - `384x288`, `P720` -> `target_h=720, scaled_w=960, padded_w=960, pad_right=0`.
  - `854x480`, `Auto` -> `target_h=480, scaled_w=854, padded_w=864, pad_right=10`.
  - `854x481`, `Auto` -> `target_h=720, scaled_w=1278, padded_w=1280, pad_right=2`.
  - `1x1000`, `P480` -> `scaled_w=2` (clamped to `max(2, even)`), `padded_w=16, pad_right=14`.
- `test_padded_frame_indices_edge_cases` *(Review Focus #3)*:
  - Exact `dfbb/videomod@a8d541a` (`slp26.py:1896-1910`) semantics: `missing == 0` -> `0..N`; `N <= 2` -> append `N - 1` `missing` times (`N=1 -> [0]`, `N=2 -> [0, 1, 1, 1, 1]`); `N >= 3` -> reflect `tail = [N-2, N-3, ..., 0]` tiled as needed (`N=5 -> [0,1,2,3,4]`, `N=46 -> len 49 ending [..., 44, 45, 44, 43, 42]`, `N=92 -> len 93 ending [..., 90, 91, 90]`).
- `test_effective_decode_latent_step_2gib_guard` *(Review Focus #3)*:
  - `split_size=4, z_h=90, z_w=120 (960x720)`: `allow_step2=false -> (1, 2)`; `allow_step2=true -> (2, 3)` (`11*128*720*960*2 = 1_946_419_200 < 2^31 - 64 MiB`).
  - `split_size=4, z_h=90, z_w=270 (2160x720)`: `allow_step2=true -> (1, 2)` (guard blocks overflow).
- `test_safe_output_path_collision_and_never_overwrite_input` *(Review Focus #2)*:
  - `/tmp/dir/test.mp4` -> `/tmp/dir/test_slp.mp4`; if `test_slp.mp4` exists -> `test_slp_1.mp4`; if `_1` exists -> `_2.mp4`.
  - `resolve_cli_output_path(input, Some(input), true)` -> returns `Err` (never overwrites source).
- `test_restore_factory_budget_tiers`: asserts BF16 resident (`7.0 / 12.0 GiB`), Q8 resident (`4.3 / 9.5 GiB`), BF16 streaming (`1.2 / 6.0 GiB`).

- [ ] **Step 2: Run test on `mac-host` to verify failure**

Run on `mac-host`: `cargo test -p rumlx-restore`
Expected: FAIL (`unimplemented!()`).

- [ ] **Step 3: Implement `crates/rumlx-restore/src/config.rs` and `src/lib.rs`**

Verify `padded_frame_indices` verbatim against `videomod_mac_slp26.py` (using mirrored reflection without repeating boundary index `N-1`, safely handling `N=1` and `N=2`), then implement all geometry, safe output path, `RestoreEffectiveParams`, `RestoreFactory`, and `build_restore_graph_spec`.

- [ ] **Step 4: Run `cargo test -p rumlx-restore` on `mac-host`**

Run on `mac-host`: `cargo test -p rumlx-restore`
Expected: PASS (5/5 tests pass).

- [ ] **Step 5: Commit**

```bash
git add Cargo.toml crates/rumlx-restore
git commit -m "feat(restore): scaffold rumlx-restore crate with geometry, step guard, and factory"
```

---

### Task 3: Zero-Dependency Pure-Rust `.pt` (`ZIP_STORED` + Pickle) BF16 Loader

**Files:**
- Create: `crates/rumlx-restore/src/pt_loader.rs`
- Modify: `crates/rumlx-restore/src/lib.rs`
- Test: `crates/rumlx-restore/tests/restore_tests.rs`

**Interfaces:**
- Consumes: `rumlx_mlx::{Dtype, MlxArray}`.
- Produces (`crates/rumlx-restore/src/pt_loader.rs`):
  - `pub struct PtTensorMetadata { pub rows: usize, pub cols: usize, pub storage_type: String, pub byte_order: String }`
  - `pub fn load_pt_bf16_tensor(path: &Path) -> Result<MlxArray, PtLoadError>`
  - `pub fn parse_pt_bf16_bytes(bytes: &[u8]) -> Result<(Vec<u8>, PtTensorMetadata), PtLoadError>` (pure CPU parser for unit testing without GPU)

- [ ] **Step 1: Write failing tests in `crates/rumlx-restore/tests/restore_tests.rs`**

Add tests *(Review Focus #4)*:
- `test_pt_loader_synthetic_valid_bf16`: builds an in-memory `ZIP_STORED` archive with `archive/byteorder` (`"little"`), `archive/data.pkl` (protocol 2 pickle referencing `torch.BFloat16Storage`, shape `(3, 4)`), and 24-byte `archive/data/0`; asserts `parse_pt_bf16_bytes` returns exact 24 bytes and `(rows=3, cols=4)`.
- `test_pt_loader_rejects_compressed_and_wrong_dtype_and_big_endian`: asserts `compress_type = 8` (deflate) returns `Err(PtLoadError::UnsupportedCompression(8))`; `byteorder = "big"` returns `Err`; `torch.FloatStorage` returns `Err`; truncated `data/0` returns `Err`.
- `test_pt_loader_real_model_embeddings`: if `/Volumes/DFBBDISK/ai/local/models/Topaz-StarLightPrecise/pos_emb.pt` exists, calls `load_pt_bf16_tensor` on both `pos_emb.pt` and `neg_emb.pt`, asserts shapes `[58, 5120]` and `[64, 5120]`, `Dtype::BFloat16`, and all values finite.

- [ ] **Step 2: Run test on `mac-host` to verify failure**

Run on `mac-host`: `cargo test -p rumlx-restore test_pt_loader`
Expected: FAIL.

- [ ] **Step 3: Implement `crates/rumlx-restore/src/pt_loader.rs`**

Implement:
- Reverse EOCD (`0x06054b50`) scan and Central Directory (`0x02014b50`) + Local File Header (`0x04034b50`) parser; require `compress_type == 0` for `*/data.pkl`, `*/byteorder`, `*/data/0`.
- Minimal stack-based pickle interpreter supporting opcodes actually emitted by PyTorch protocol 2–4 (`PROTO`, `FRAME`, `GLOBAL`, `STACK_GLOBAL`, `SHORT_BINUNICODE`, `BINUNICODE`, `BININT`, `BININT1`, `BININT2`, `BINPERSID`, `MARK`, `TUPLE`, `TUPLE1`, `TUPLE2`, `TUPLE3`, `EMPTY_TUPLE`, `REDUCE`, `NEWTRUE`, `NEWFALSE`, `NONE`, `PUT`/`BINPUT`/`LONG_BINPUT`/`MEMOIZE`, `STOP`): extracts storage class (`torch.BFloat16Storage`), storage element count, and 2D tensor size `(rows, cols)`.
- Verify `raw.len() == rows * cols * 2`, construct `MlxArray::from_raw_bytes(&raw, &[rows as i32, cols as i32], Dtype::BFloat16)`.

- [ ] **Step 4: Run `cargo test -p rumlx-restore test_pt_loader` on `mac-host`**

Run on `mac-host`: `cargo test -p rumlx-restore test_pt_loader`
Expected: PASS (including real `pos_emb.pt` `[58, 5120]` and `neg_emb.pt` `[64, 5120]` on `mac-host`).

- [ ] **Step 5: Commit**

```bash
git add crates/rumlx-restore/src/pt_loader.rs crates/rumlx-restore/src/lib.rs crates/rumlx-restore/tests/restore_tests.rs
git commit -m "feat(restore): add zero-dependency pure-Rust ZIP_STORED BF16 .pt loader"
```

---

### Task 4: macOS `ffmpeg` / `ffprobe` Streaming Media Pipeline (`media.rs`)

**Files:**
- Create: `crates/rumlx-restore/src/media.rs`
- Modify: `crates/rumlx-restore/src/lib.rs`
- Test: `crates/rumlx-restore/tests/restore_tests.rs`

**Interfaces:**
- Consumes: `config::{GeometryPlan, padded_frame_indices}`.
- Produces (`crates/rumlx-restore/src/media.rs`):
  - `pub struct FfmpegBins { pub ffmpeg: PathBuf, pub ffprobe: PathBuf }`
  - `pub fn discover_ffmpeg_bins() -> Result<FfmpegBins, MediaError>` (env `RUMLX_FFMPEG`/`RUMLX_FFPROBE` -> `PATH` -> `/opt/homebrew/bin` -> `/usr/local/bin`)
  - `pub struct VideoProbe { pub width: usize, pub height: usize, pub fps_expr: String, pub fps_f64: f64, pub frame_count: usize, pub has_audio: bool }`
  - `pub fn probe_video(bins: &FfmpegBins, input: &Path) -> Result<VideoProbe, MediaError>` (counts exact frames if container `nb_frames` is missing/`N/A`)
  - `pub struct StreamingVideoReader` with `pub fn open(bins: &FfmpegBins, input: &Path, geom: &GeometryPlan) -> Result<Self, MediaError>`, `pub fn next_slice_rgb_bf16(&mut self, count: usize) -> Result<Option<(Vec<u8>, usize)>, MediaError>` (reads `rgb24` via `-fps_mode passthrough -vf scale=<scaled_w>:<target_h>:flags=lanczos`, reflects tail frames from short ring buffer up to `padded_frames`, applies right-edge NumPy `mode="symmetric"` width padding — edge-pixel repeating — to `padded_w`), `pub fn abort(&mut self)` (kills child cleanly)
  - `pub struct StreamingVideoWriter` with `pub fn open(bins: &FfmpegBins, input: &Path, final_output: &Path, geom: &GeometryPlan, probe: &VideoProbe, allow_overwrite: bool) -> Result<Self, MediaError>`, `pub fn write_frames_rgb24(&mut self, padded_rgb: &[u8], frame_count: usize) -> Result<(), MediaError>` (crops `padded_w -> scaled_w` and stops after `orig_frames`), `pub fn finish(self) -> Result<PathBuf, MediaError>` (waits for `ffmpeg`, commits `<tmp>` to `final_output` via non-overwriting `std::fs::hard_link` + `remove_file` with `_slp_N` collision retry when `allow_overwrite == false`, or atomic `rename` when CLI `--overwrite` is explicitly requested), `pub fn abort(self)` (kills child & removes `<tmp>`).

- [ ] **Step 1: Write failing tests in `crates/rumlx-restore/tests/restore_tests.rs`**

Add tests *(Review Focus #3 & #5)*:
- `test_width_symmetric_pad_and_crop_roundtrip`: verifies right-edge NumPy `mode="symmetric"` padding (repeating boundary pixel, matching `videomod_mac_slp26.py:2647`): for `scaled_w=6` (`[0, 1, 2, 3, 4, 5]`) padded to `padded_w=16` (`pad_right=10`), output columns are exact `[0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0, 0, 1, 2, 3]`; also verifies `scaled_w=2 -> padded_w=16` (`[0, 1, 1, 0, 0, 1, ...]`) and exact crop-back round-trip. (Temporal frame padding remains non-repeating-last-frame reflection for `N >= 3`.)
- `test_probe_real_test_mp4`: on `mac-host` (when `/Volumes/DFBBDISK/ai/topaz/videomod/test/test.mp4` exists), probes `test.mp4`, asserts `width=384, height=288, frame_count=46, has_audio=true, (fps_f64 - 25.0).abs() < 1e-3`.
- `test_streaming_reader_writer_roundtrip_and_audioless_and_abort`:
  - Streams `test.mp4` (`Auto` -> `640x480`) through `StreamingVideoReader` (in `5 + 4n` slices totaling `49` padded frames) into `StreamingVideoWriter` (`-frames:v 46`), re-probes output asserting exact `640x480`, `frame_count=46`, `has_audio=true`.
  - Creates a synthetic 2-frame audio-less MP4 via `ffmpeg -f lavfi`, streams through reader/writer asserting `has_audio=false` succeeds cleanly without `-map 1:a:0` error.
  - Opens a writer, writes 1 frame, calls `abort()`, asserts `.tmp` file is deleted and `final_output` does not exist.
  - Verifies non-overwriting finish (`allow_overwrite == false`) auto-numbers to `_slp_1.mp4` if `final_output` was created concurrently before `finish()`.

- [ ] **Step 2: Run test on `mac-host` to verify failure**

Run on `mac-host`: `cargo test -p rumlx-restore -- test_probe_real_test_mp4 test_width_symmetric_pad test_streaming_reader_writer`
Expected: FAIL.

- [ ] **Step 3: Implement `crates/rumlx-restore/src/media.rs`**

Implement exact `ffmpeg` invocations from spec 5.3:
- Reader: `-v error -i <input> -fps_mode passthrough -vf scale=<scaled_w>:<target_h>:flags=lanczos -f rawvideo -pix_fmt rgb24 pipe:1`.
- Writer: `-y -v error -f rawvideo -pix_fmt rgb24 -s <scaled_w>x<target_h> -r <fps_expr> -i pipe:0` + (if `probe.has_audio`: `-i <input> -map 0:v:0 -map 1:a:0 -c:a copy`) + `-frames:v <orig_frames> -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -movflags +faststart <tmp_out>` (NEVER `-shortest`).
- Write to same-directory temp file `.<stem>.rumlx_tmp.<uuid>.mp4` so atomic `std::fs::rename` is guaranteed same-filesystem. Implement `Drop` cleanup so panicked or cancelled tasks never leak `ffmpeg` children or `.tmp` files.

- [ ] **Step 4: Run `cargo test -p rumlx-restore` on `mac-host`**

Run on `mac-host`: `cargo test -p rumlx-restore`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/rumlx-restore/src/media.rs crates/rumlx-restore/src/lib.rs crates/rumlx-restore/tests/restore_tests.rs
git commit -m "feat(restore): add macOS ffmpeg/ffprobe streaming reader and writer with reflection padding"
```

---

### Task 5: Full Native `NDHWC` 3D Causal VAE (`vae.rs`)

**Files:**
- Create: `crates/rumlx-restore/src/vae.rs`
- Modify: `crates/rumlx-restore/src/lib.rs`
- Test: `crates/rumlx-restore/tests/restore_tests.rs`

**Interfaces:**
- Consumes: `rumlx_mlx::{Dtype, MlxArray, ops, fast, array::eval, runtime::safe_clear_cache}`, `config::effective_decode_latent_step`.
- Produces (`crates/rumlx-restore/src/vae.rs`):
  - `pub const VAE_SCALING_FACTOR: f32 = 0.9152;`
  - `pub const VAE_SHIFTING_FACTOR: f32 = 0.0;`
  - `pub struct InflatedCausalConv3d` (native `NDHWC` weight `[C_out, kT, kH, kW, C_in]`, optional bias `[C_out]`, `spatial_same: bool`, streaming causal cache `Option<MlxArray>`)
  - `pub struct SelfAttention3D` (`group_norm(min(32, C), C, eps=1e-6)`, `to_q`, `to_k`, `to_v`, `to_out.0`; framewise spatial SDPA via `fast::scaled_dot_product_attention` on `[B*T, 1, H*W, 512]` with `scale = 512f32.powf(-0.5)`) and `pub struct UNetMidBlock3D` (`resnets[0] -> attentions[0] -> resnets[1]`)
  - `pub struct Encoder3D` (`load(path: &Path) -> Result<Self, VaeError>`, strictly verifies 106 safetensors keys loaded including 10 `mid_block.attentions.0.*` keys, no `quant_conv`; `conv_out` outputs 32 ch, slices first 16 mean channels before `* 0.9152`)
  - `pub struct Decoder3D` (`load(path: &Path) -> Result<Self, VaeError>`, strictly verifies 144 safetensors keys loaded including 10 `mid_block.attentions.0.*` keys, no `post_quant_conv`, tracks loaded filename for lazy variant hot-swap)
  - `pub struct VideoAutoencoder3D` with:
    - `pub fn encode_sliced<F>(&mut self, total_frames: usize, split_size: usize, slice_loader: F) -> Result<MlxArray, VaeError>` where `F: FnMut(usize, usize) -> Result<MlxArray, VaeError>` (loads `[1, chunk_t, H, W, 3]` BF16 in `[-1, 1]`, runs `5 + 4n`, takes first 16 mean channels of `conv_out`, returns `[1, T_lat, H/8, W/8, 16]` scaled by `0.9152`, calls `eval + safe_clear_cache()` per slice)
    - `pub fn decode_sliced<F>(&mut self, z: &MlxArray, split_size: usize, allow_step2: bool, on_chunk_rgb: F) -> Result<(), VaeError>` where `F: FnMut(MlxArray) -> Result<(), VaeError>` (divides by `0.9152`, runs `first_step = latent_step + 1` then `latent_step`, calls `eval + safe_clear_cache()` per slice)
    - `pub fn ensure_decoder_variant(&mut self, model_dir: &Path, decoder_name: &str) -> Result<(), VaeError>` (drops old `Decoder3D` + `safe_clear_cache()` before loading new 288 MB file).

- [ ] **Step 1: Write failing tests in `crates/rumlx-restore/tests/restore_tests.rs`**

Add tests *(Review Focus #3 & #4)*:
- `test_causal_conv3d_streaming_equals_full`: constructs a synthetic `InflatedCausalConv3d(C_in=4, C_out=4, k=(3,3,3), stride=(1,1,1), spatial_same=true)` in `NDHWC`, runs full `[1, 9, 8, 8, 4]` vs streaming chunks `[5, 4]`, asserts max abs diff `< 1e-3`.
- `test_downsample3d_asymmetric_bottom_right_pad`: verifies `Downsample3D` pads ONLY bottom/right by 1 (`low=[0,0], high=[1,1]`) with `spatial_same=false`, matching `slp26.py:850-853` (`F.pad(x, (0,1,0,1))`) rather than symmetric `(1,1)` spatial pad (asserts exact output values on an asymmetric ramp tensor).
- `test_upsample3d_pixel_shuffle_and_first_chunk_frame_drop`: verifies `Upsample3D(temporal=true)` on `[1, 2, 4, 4, 8]` produces `[1, 3, 8, 8, 8]` (drops reshaped frame 1 on first chunk) and subsequent streaming chunk `[1, 1, 4, 4, 8]` produces `[1, 2, 8, 8, 8]`, matching `slp26.py:879` `(2,2,z,c)` channel order.
- `test_vae_rejects_missing_safetensors_key`: creates minimal invalid safetensors file and asserts `Encoder3D::load` / `Decoder3D::load` fails fast with missing-key error.
- `test_vae_real_weights_roundtrip_psnr`: on `mac-host` (when model dir exists), loads real `vae_encoder_bf16.safetensors` (106 tensors) and `vae_decoder_bf16.safetensors` (144 tensors), runs `encode_sliced` + `decode_sliced` on a synthetic 9-frame `128x128` ramp/checkerboard clip, asserts output shape `[1, 9, 128, 128, 3]`, all finite, and `PSNR >= 28 dB` (plus exact streaming vs non-streaming consistency).

- [ ] **Step 2: Run test on `mac-host` to verify failure**

Run on `mac-host`: `cargo test -p rumlx-restore -- test_causal_conv3d test_downsample3d test_upsample3d test_vae_`
Expected: FAIL.

- [ ] **Step 3: Implement `crates/rumlx-restore/src/vae.rs`**

Match exact layer structure and key naming of `vae_encoder_bf16.safetensors` (106 tensors) and `vae_decoder_bf16.safetensors` (144 tensors) verified against `videomod_mac_slp26.py:843-933`:
- At load time, transpose all 5D conv weights from PyTorch `(O, I, kT, kH, kW)` to MLX native `NDHWC` `(O, kT, kH, kW, I)` once, keeping BF16.
- `framewise_norm`: reshape `[N, T, H, W, C]` -> `[N*T, H*W, G, C/G]`, compute mean/var in FP32 with `eps = 1e-6`, apply affine `weight`/`bias`, cast back to BF16.
- `InflatedCausalConv3d`: replicate frame 0 (`ops::concatenate` of frame 0 repeated `temporal_context` times) on first/non-streaming chunk; slice & `.eval()` compact `cache_size = max(0, temporal_context - stride_t + 1)` tail frames in streaming mode to detach graph history; if `spatial_same == true`, pad H/W symmetrically by `(kh/2, kw/2)`; if `spatial_same == false`, do NOT add symmetric spatial padding; run `ops::conv3d`.
- `SelfAttention3D` & `UNetMidBlock3D`: in `mid_block`, run `resnets[0] -> attentions[0] -> resnets[1]`. Inside `SelfAttention3D`: GroupNorm (`min(32, C)`, `eps=1e-6`) -> linear `to_q`/`to_k`/`to_v` -> reshape `[B*T, 1, H*W, C]` -> `fast::scaled_dot_product_attention(scale = (C as f32).powf(-0.5))` -> linear `to_out.0` -> residual add.
- `Downsample3D`: explicitly pad H/W ONLY on high side `(low=0, high=1)` (`NDHWC` pad `[(0,0),(0,0),(0,1),(0,1),(0,0)]`), then call `InflatedCausalConv3d(..., spatial_same=false)`: `down_blocks[0]` uses `temporal=false` (`k=(1,3,3), stride=(1,2,2)`), `down_blocks[1..=2]` use `temporal=true` (`k=(3,3,3), stride=(2,2,2)`), `down_blocks[3]` has no downsampler.
- `Upsample3D`: `up_blocks[0..=1]` have `temporal=true` (`z=2, factor=8`), `up_blocks[2]` has `temporal=false` (`z=1, factor=4`), `up_blocks[3]` has no upsampler. After `upscale_conv` (`1x1x1`), apply exact `NDHWC` pixel shuffle `reshape([b, t, h, w, 2, 2, z, c]) -> transpose([0, 1, 6, 2, 4, 3, 5, 7]) -> reshape([b, t*z, h*2, w*2, c])`, drop frame index 1 on first/non-streaming temporal chunk, then pass through causal `conv(3x3x3, spatial_same=true)`.
- `Encoder3D` channels `(128, 256, 512, 512)` (2 resnets per down_block); after `conv_out` (`512 -> 32`), slice first 16 channels `slice_axis(..., -1, 0, 16) * 0.9152`. `Decoder3D` channels `(512, 512, 256, 128)` (3 resnets per up_block); input divided by `0.9152`.
- Reset streaming state via RAII guard even on error/cancellation.

- [ ] **Step 4: Run `cargo test -p rumlx-restore` on `mac-host`**

Run on `mac-host`: `cargo test -p rumlx-restore`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/rumlx-restore/src/vae.rs crates/rumlx-restore/src/lib.rs crates/rumlx-restore/tests/restore_tests.rs
git commit -m "feat(restore): implement native NDHWC 3D Causal VAE with streaming encode/decode"
```

---

### Task 6: 3B NaDiT Backbone, 3D/Text RoPE, Windowed Joint Attention & Flow-Matching Schedule (`schedule.rs`, `dit.rs`)

**Files:**
- Create: `crates/rumlx-restore/src/schedule.rs`
- Create: `crates/rumlx-restore/src/dit.rs`
- Modify: `crates/rumlx-restore/src/lib.rs`
- Test: `crates/rumlx-restore/tests/restore_tests.rs`

**Interfaces:**
- Consumes: `rumlx_mlx::{Dtype, MlxArray, ops, fast, array::eval, runtime::safe_clear_cache}`, `config::{BlockResidency, PrecisionMode}`.
- Produces (`crates/rumlx-restore/src/schedule.rs`):
  - `pub fn uniform_trailing_timesteps(num_train_timesteps: usize, steps: usize) -> Vec<f32>`
  - `pub fn timestep_transform(t: f32, shape: (usize, usize, usize), num_train_timesteps: f32) -> f32` (exact `slp26.py:1465-1470`: `frames=(t-1)*4+1`, `hp=h*8`, `wp=w*8`, `image_shift = hp*wp*2.2379557291666667e-6 + 0.8533333333333333`, `video_shift = frames*hp*wp*3.048613929385321e-8 + 0.9260762338838073`, `shift = if frames > 1 { video_shift } else { image_shift }`, `u = t / T`, returns `T * shift * u / (1.0 + (shift - 1.0) * u)`)
  - `pub fn latent_condition_noise(cond: &MlxArray, base_noise: &MlxArray, aug_noise: &MlxArray, noise_scale: f32) -> Result<MlxArray, ScheduleError>` (exact `slp26.py:1472-1477`: passes `(H, W, 16)` to `timestep_transform`, `strength = timestep_transform(noise_scale * 1000.0, (H, W, 16), 1000.0) / 1000.0`, returns `(1.0 - strength) * cond + strength * (0.1 * base_noise + 0.05 * aug_noise)`)
  - `pub fn cfg_combine(v_neg: &MlxArray, v_pos: &MlxArray, cfg_scale: f32) -> Result<MlxArray, ScheduleError>`
  - `pub fn euler_v_lerp_step(x_t: &MlxArray, v: &MlxArray, t: f32, next_t: f32) -> Result<MlxArray, ScheduleError>`
  - `pub fn temporal_chunks(total_t: usize, chunk_size: usize, overlap: usize) -> Vec<(usize, usize)>`
  - `pub fn blend_temporal_chunks(chunks: &[(usize, usize, MlxArray)], total_t: usize) -> Result<MlxArray, ScheduleError>`
  - `pub fn cfg_cache_skip_steps(steps: usize, skip_both: &HashSet<usize>) -> HashSet<usize>` (user parameter suggestion ONLY, exact `slp26.py:1988-2047` formula)
  - `pub fn dump_noise_safetensors(path: &Path, tensors: &[(&str, &MlxArray)]) -> Result<(), ScheduleError>` and `load_noise_safetensors(path: &Path) -> Result<HashMap<String, MlxArray>, ScheduleError>` (stores per-chunk `"chunk_{i}_base"` and `"chunk_{i}_aug"`; each temporal chunk resets PRNG to `seed` matching `slp26.py:2087,2256`)
- Produces (`crates/rumlx-restore/src/dit.rs`):
  - `pub const NADIT_DIM: usize = 2560; pub const NADIT_HEADS: usize = 20; pub const NADIT_HEAD_DIM: usize = 128; pub const NADIT_MLP_HIDDEN: usize = 6912; pub const NADIT_NUM_BLOCKS: usize = 32;`
  - `pub enum WindowMethod { Win720p, Swin720p }`
  - `pub struct WindowSlice { pub indices: Vec<i32> }`
  - `pub fn window_slices(shape: (usize, usize, usize), method: WindowMethod) -> Vec<WindowSlice>` (exact `scale = sqrt(45*80/(h*w))`, `W -> H -> T` traversal order)
  - `pub struct NaDiT3B` with `load(model_dir: &Path, residency: BlockResidency, precision: PrecisionMode) -> Result<Self, DitError>` (resolves relative to `model_dir`, ignores `block_manifest.json`, verifies 100% of expected keys except `attn.rope.rope.freqs`), `forward_cfg_step(&mut self, model_input: &MlxArray, t_transformed: f32, shape: (usize, usize, usize), pos_txt: &MlxArray, neg_txt: &MlxArray, compute_negative: bool, opt_flags: &DitOptFlags) -> Result<(MlxArray, Option<MlxArray>), DitError>` (no `StepCacheController` param yet; Task 13 adds the cached entry point when creating `step_cache.rs`).

- [ ] **Step 1: Write failing tests in `crates/rumlx-restore/tests/restore_tests.rs`**

Add tests *(Review Focus #4)*:
- `test_schedule_timesteps_transform_and_chunk_blending`: verifies `uniform_trailing_timesteps(1000, 50)` starts at `1000.0` with len 50, `timestep_transform` matches known `slp26.py` outputs for `(9, 90, 120)` and `(90, 120, 16)`, `latent_condition_noise` matches `(1-s)*cond + s*(0.1*base + 0.05*aug)`, `temporal_chunks(13, 9, 3)` produces `[(0, 9), (6, 13)]`, and `blend_temporal_chunks` of identical constant tensors returns exact same constant with cosine ramps.
- `test_window_slices_exact_partition_720p_and_480p`: verifies both `Win720p` and `Swin720p` on `(9, 45, 60)` (720p patched `H/2, W/2`) and `(9, 30, 40)` (480p patched) cover every token `0..(T*H*W)` **exactly once** with zero duplicates and zero missing tokens, and follow `W -> H -> T` ordering.
- `test_mm_rope_bf16_angle_rounding_and_preserves_last_two_channels`: verifies 3D `mm_rope` computes angles in FP32, rounds angles to BF16 BEFORE `cos`/`sin` (matching `slp26.py:1030,1047-1055` exact numerical reference values), keeps separate cache entries for `txt_len=58` (pos) vs `txt_len=64` (neg), and leaves dims `126..128` bit-identical.
- `test_dit_rejects_missing_key_and_ignores_stale_manifest`: creates a temp model dir with a corrupted `block_manifest.json` pointing to `/nonexistent/stale/path` and missing tensor key in `io_components/vid_in.safetensors`; asserts loader resolves relative to `model_dir` and returns `MissingKey` error (NOT `FileNotFound` on `/nonexistent/stale/path`).

- [ ] **Step 2: Run test on `mac-host` to verify failure**

Run on `mac-host`: `cargo test -p rumlx-restore -- test_schedule test_window_slices test_mm_rope test_dit_`
Expected: FAIL.

- [ ] **Step 3: Implement `crates/rumlx-restore/src/schedule.rs` and `crates/rumlx-restore/src/dit.rs`**

Implement baseline-clean BF16 NaDiT + schedule strictly faithful to `videomod_mac_slp26.py`:
- Patchify `[T, H, W, 33]` (`z:16 + cond_noisy:16 + mask:1`) with `2x2` spatial patch (`33 * 4 = 132`) -> `vid_in(132 -> 2560)`; unpatchify `vid_out(2560 -> 64)` -> `[T, H, W, 16]`.
- `emb_in`: sinusoidal `256` -> `Linear(256->2560)` -> `SiLU` -> `Linear(2560->2560)` -> `SiLU` -> `Linear(2560->15360)` -> reshape `[2560, 6]` (matching exact safetensors key layout of `emb_in.safetensors`).
- 32 `NaMMSRTransformerBlock`s: `0..=9` dual `vid`/`txt`, `10..=31` shared `all`; `RMSNorm(eps=1e-5)` in FP32 -> BF16; AdaLN `norm(x) * scale + shift`; `proj_qkv` -> 20 heads × 128 -> QK-RMSNorm (`eps=1e-5`) -> 3D `mm_rope` / `text_rope` (FP32 angle -> cast to BF16 -> `cos`/`sin`, cached separately by `(vid_shape, txt_len, head_dim)`) -> alternating even `Win720p` / odd `Swin720p` windowed joint SDPA (`fast::scaled_dot_product_attention`, `scale = 1.0 / sqrt(128.0)`) -> `proj_out` + gate -> residual -> RMSNorm + AdaLN -> SwiGLU (`silu(proj_in_gate) * proj_in` -> `proj_out`, hidden 6912) -> gate + residual.
- Support both `BlockResidency::Resident` (preloaded 32 blocks) and `BlockResidency::Streaming` (block-by-block load & drop).
- Expose `DitOptFlags` struct (baseline defaults all `false`, cleanly toggled in Tasks 11–14 for A/B benchmarking without breaking baseline path).

- [ ] **Step 4: Run `cargo test -p rumlx-restore` on `mac-host`**

Run on `mac-host`: `cargo test -p rumlx-restore`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/rumlx-restore/src/schedule.rs crates/rumlx-restore/src/dit.rs crates/rumlx-restore/src/lib.rs crates/rumlx-restore/tests/restore_tests.rs
git commit -m "feat(restore): implement 3B NaDiT backbone, windowed joint SDPA, and flow-matching schedule"
```

---

### Task 7: End-to-End Pipeline & `:9006` Single-Slot Async Worker Server (`pipeline.rs`, `server.rs`)

**Files:**
- Modify: `crates/rumlx-server/src/lib.rs` (add `serve_worker_loopback_strict` / `serve_worker_loopback_strict_on_listener` without `CorsLayer::permissive()`, injecting `ConnectInfo<SocketAddr>` and applying loopback + `Host` + `Origin`/`Sec-Fetch-Site` guard on the full merged `:9006` router including `/api/cancel`)
- Create: `crates/rumlx-restore/src/pipeline.rs`
- Create: `crates/rumlx-restore/src/server.rs`
- Modify: `crates/rumlx-restore/src/lib.rs`
- Test: `crates/rumlx-restore/tests/restore_tests.rs`

**Interfaces:**
- Consumes: `media::{FfmpegBins, StreamingVideoReader, StreamingVideoWriter, probe_video}`, `vae::VideoAutoencoder3D`, `dit::NaDiT3B`, `pt_loader::load_pt_bf16_tensor`, `schedule::*`, `rumlx_mlx::MlxGpuExecutor`, `rumlx_server::{WorkerServerState, build_base_router, serve_worker_loopback_strict}`.
- Produces (`crates/rumlx-restore/src/pipeline.rs`):
  - `pub struct RestoreJobParams` (resolution_mode, decoder, steps, cfg_scale, cfg_cache, noise_scale, seed, shared_noise, chunk_size, overlap, vae_split_size, opt_profile, step_cache_mode, noise_dump, noise_load)
  - `pub struct StageTimings { pub decode_ms: f64, pub vae_encode_ms: f64, pub dit_ms: f64, pub vae_decode_ms: f64, pub encode_ms: f64, pub total_ms: f64, pub peak_memory_bytes: u64, pub cache_hit_steps: usize, pub total_diffusion_steps: usize }`
  - `pub struct RestoreRunResult { pub input_path: PathBuf, pub output_path: PathBuf, pub geometry: GeometryPlan, pub timings: StageTimings }`
  - `pub struct RestorePipeline` with `new(model_dir, effective_params) -> Result<Self, PipelineError>` and `run_file(&mut self, input: &Path, output: &Path, allow_overwrite: bool, params: &RestoreJobParams, cancel: &AtomicBool, on_progress: impl FnMut(RestoreProgress)) -> Result<RestoreRunResult, PipelineError>`.
- Produces (`crates/rumlx-restore/src/server.rs`):
  - `#[derive(Deserialize)] #[serde(deny_unknown_fields)] pub struct HttpRestoreJobRequest` (ONLY `input_path`, `resolution_mode`, `decoder`, `step_cache_mode`, `steps`, `cfg_scale`, `cfg_cache`, `seed`, `noise_scale`, `shared_noise`, `chunk_size`, `overlap`, `vae_split_size` — strictly NO `output_path` and NO `overwrite`)
  - `pub fn build_restore_router(state: Arc<RestoreRouterState>, base_state: Arc<WorkerServerState>) -> Router`
    - `POST /v1/restore/jobs`: acquires single-slot mutex; if busy returns `429 Too Many Requests` (`{"error":"restore_worker_busy"}`); resolves safe same-dir output path (`resolve_same_dir_output_path`), returns `202 Accepted` with `job_id`, `status: "running"`, `output_path`.
    - `GET /v1/restore/jobs/{id}`: returns current job state (`running | completed | cancelled | failed`), stage, progress `0.0..=1.0`, `output_path`, `timings`, `error`.
    - `POST /v1/restore/jobs/{id}/cancel`: triggers cancel flag + `base_state.request_cancel()`.
    - Retains active job + up to 16 completed summaries in memory.
  - `pub async fn run_worker(entry: ModelEntry, effective_params: Value, host: String, port: u16, memory_cap_bytes: u64, metal_wired_cap_bytes: u64, data_dir: PathBuf, shutdown_rx: watch::Receiver<bool>) -> anyhow::Result<()>` (initializes `MlxGpuExecutor::spawn_with_init`, enforces loopback bind address fallback to `127.0.0.1` if non-loopback host passed, serves via `rumlx_server::serve_worker_loopback_strict` — NO `CorsLayer::permissive()`, blocking direct browser cross-site calls to `:9006` including `/v1/restore/jobs` and `/api/cancel`).

- [ ] **Step 1: Write failing tests in `crates/rumlx-restore/tests/restore_tests.rs`**

Add tests *(Review Focus #1, #2 & #5)*:
- `test_http_restore_request_rejects_output_path_and_overwrite`: deserializing JSON containing `"output_path": "/etc/evil.mp4"` or `"overwrite": true` into `HttpRestoreJobRequest` returns `Err`.
- `test_server_single_slot_returns_429_when_busy`: injects a mock `RestoreBackend` that blocks on a `tokio::sync::Notify`, submits job 1 (`POST /v1/restore/jobs` -> `202`), immediately submits job 2 -> asserts HTTP `429` with `"error": "restore_worker_busy"`.
- `test_server_cancel_releases_slot_and_allows_next_job`: submits blocking job 1, calls `POST /v1/restore/jobs/{id}/cancel`, asserts job 1 transitions to `cancelled`, then submits job 2 -> asserts `202` and `completed`.
- `test_direct_9006_rejects_cross_origin_and_bad_host`: binds `:9006` router via `serve_worker_loopback_strict_on_listener` on `127.0.0.1:0`, verifies direct cross-site `POST /v1/restore/jobs` and `POST /api/cancel` with `Origin: https://evil.example` or `Sec-Fetch-Site: cross-site` or DNS-rebinding `Host: evil.example:<port>` return `403 forbidden_origin` with zero `Access-Control-Allow-Origin` header, while clean loopback requests with valid `Host: 127.0.0.1:<port>` succeed.

- [ ] **Step 2: Run test on `mac-host` to verify failure**

Run on `mac-host`: `cargo test -p rumlx-restore -- test_http_restore_request test_server_single_slot test_server_cancel test_direct_9006`
Expected: FAIL.

- [ ] **Step 3: Implement `rumlx-server` strict loopback helper, `crates/rumlx-restore/src/pipeline.rs`, and `crates/rumlx-restore/src/server.rs`**

- `crates/rumlx-server/src/lib.rs`: add `serve_worker_loopback_strict` / `serve_worker_loopback_strict_on_listener` that binds loopback only, omits `CorsLayer::permissive()`, attaches `DefaultBodyLimit` + `Extension(ShutdownToken)` + loopback/`Host`/`Origin`/`Sec-Fetch-Site` middleware, and serves with `into_make_service_with_connect_info::<SocketAddr>()`.
- `pipeline.rs`: orchestrate `probe_video` -> `compute_geometry` -> `StreamingVideoReader` -> `encode_sliced` -> per-chunk diffusion (re-seeding PRNG with `seed` per chunk to sample `base_noise` & `aug_noise`, calling `latent_condition_noise(cond, base_noise, aug_noise, noise_scale)`) with single-scalar finite guard (`isfinite(pred_pos).all() & isfinite(pred_neg).all() & isfinite(velocity).all() & isfinite(z).all()`) + `cancel.load(Ordering::Relaxed)` checks every step -> `blend_temporal_chunks` -> `ensure_decoder_variant` -> `decode_sliced` directly streaming RGB24 chunks into `StreamingVideoWriter` -> `finish()` non-overwriting atomic commit (or overwrite when CLI `--overwrite` explicitly passed). On cancel/error, abort reader/writer to kill `ffmpeg` children and unlink `.tmp`.
- `server.rs`: define `RestoreBackend` trait (real `MlxGpuExecutor`-backed pipeline + mockable backend for tests), wire single-slot `AtomicBool`/mutex, sync progress into `WorkerServerState::set_progress` and register cancel hook into `WorkerServerState::register_cancel_hook`.

- [ ] **Step 4: Run `cargo test -p rumlx-server -p rumlx-restore` on `mac-host`**

Run on `mac-host`: `cargo test -p rumlx-server -p rumlx-restore`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/rumlx-server/src/lib.rs crates/rumlx-restore/src/pipeline.rs crates/rumlx-restore/src/server.rs crates/rumlx-restore/src/lib.rs crates/rumlx-restore/tests/restore_tests.rs
git commit -m "feat(restore): implement streaming restore pipeline and loopback-locked :9006 async server"
```

---

### Task 8: `rumlx-ctl` Integration + `1B` Loopback-Only & Same-Origin `/api/fs/*` Bridge

**Files:**
- Modify: `crates/rumlx-ctl/Cargo.toml` (add `tower.workspace = true` to `[dev-dependencies]`)
- Modify: `crates/rumlx-ctl/src/supervisor.rs`
- Modify: `crates/rumlx-ctl/src/api.rs` (plus new `/api/fs/*` handlers & outer loopback/`Host`/same-origin guard middleware)
- Modify: `crates/rumlx-ctl/src/proxy.rs` (strip verified `Origin`/`Sec-Fetch-Site` headers when forwarding `ModelKind::Restore` to `:9006`)
- Test: `crates/rumlx-ctl/tests/ctl_unit_tests.rs` (or dedicated `crates/rumlx-ctl/tests/restore_security_tests.rs`)

**Interfaces:**
- Consumes: `rumlx_core::{ModelKind::Restore, ArchitectureId::TopazStarLightPrecise}`.
- Produces:
  - `Supervisor`:
    - `shutdown_all` stops `ModelKind::Restore`.
    - `fallback_architecture_budget` for `TopazStarLightPrecise` handles BF16 resident (`7.0 / 5.0 / 10.5 / 12.0 GiB`), Q8 resident (`4.3 / 5.0 / 8.0 / 9.5 GiB` when `precision == "q8_mixed"` and `resident`), and BF16 streaming (`1.2 / 4.8 / 5.0 / 6.0 GiB`).
    - Unified `worker_bind_host(kind)` & `local_connect_host_for_kind(kind)`: for `ModelKind::Restore`, returns `"::1"` if control host is `"::"` or `"::1"`, otherwise `"127.0.0.1"` (even when control host is `"0.0.0.0"` or an explicit LAN IP like `"192.168.x.x"`). Used consistently in spawn `--host`, `/health` readiness poller (`supervisor.rs:980`), `running_worker_endpoint` (`:673`), and `build_openai_example` (`:1653`).
  - `rumlx-ctl` HTTP routes (`serve_control_plane_on_listener` uses `app.into_make_service_with_connect_info::<SocketAddr>()` and stores actual bound listener port for `Host` validation):
    - Outer `axum::middleware::from_fn_with_state` guard mounted **outside** `CorsLayer::permissive()`, intercepting BOTH `/api/fs` (percent-decoded segment check: `seg0 == "api" && seg1 == "fs"`, failing closed on malformed `%` encoding) AND any `/proxy/<seg>` / `/proxy/<seg>/*` where percent-decoding `<seg>` yields `ModelKind::from_str(&decoded) == Ok(ModelKind::Restore)` (or invalid percent-encoding, failing closed — blocking `/proxy/RESTORE/...`, `/proxy/%72estore/...`, `/proxy/%20video_restore/...`, AND `OPTIONS` preflight BEFORE `CorsLayer::permissive()` can add `Access-Control-Allow-Origin: *`, while leaving `/proxy/llm/*` etc. untouched so existing `ctl_unit_tests.rs` without `ConnectInfo` keep passing!):
      - Reads peer IP via `req.extensions().get::<ConnectInfo<SocketAddr>>()` (Axum 0.8.9 has no `OptionalFromRequestParts` for `ConnectInfo`); missing or `!peer.ip().is_loopback()` fails closed with `403 {"error":"local_only"}`.
      - Validates `Host` header (DNS-rebinding defense): hostname MUST be `127.0.0.1`, `localhost`, or `[::1]`, and port MUST match the listener's bound port (or configured `serve_port` when built standalone without a listener); missing/non-loopback/wrong-port `Host` returns `403 {"error":"forbidden_origin"}`. **Never** compare against `peer.port()` (which is the client ephemeral port!).
      - Validates `Origin` (if present): rejects `"null"`, requires `http://` + loopback host + port matching the validated `Host` port; else `403 {"error":"forbidden_origin"}`.
      - Validates `Sec-Fetch-Site` (if present): allows ONLY `same-origin` or `none`; else `403 {"error":"forbidden_origin"}`.
      - On success, inserts `pub(crate) struct VerifiedLoopbackRestore;` into `req.extensions_mut()`.
    - Separate `/api/fs/*` router merged **outside** `CorsLayer::permissive()` (handlers also assert `VerifiedLoopbackRestore` extension is present):
      - `POST /api/fs/pick-video`: runs `osascript` Finder picker (`POSIX path of (choose file of type {"public.movie"} with prompt "选择要修复的本地视频")`); returns `200 {"path": ...}`, `200 {"cancelled": true}` on `-128` / exit 1, or `409 {"error": "gui_unavailable"}` if headless/non-GUI.
      - `GET /api/fs/list?dir=<path>`: returns `{ "dir", "parent", "entries": [{ "name", "path", "is_dir", "size_bytes" }] }` for allowed video extensions (`.mp4/.mov/.mkv/.avi/.webm/.m4v/.ts`), skipping dotfiles, rejecting `..` segments or non-directory paths with `400`.
      - `GET /api/fs/video?path=<abs_path>`: streams existing regular video file with HTTP `Range: bytes=start-end` (`206 Partial Content`, `Accept-Ranges: bytes`, `Content-Range`, `Content-Type`), rejecting `..` or non-video extensions with `400`.
    - `proxy.rs`: in `proxy_dispatch`, whenever `kind == ModelKind::Restore`, MUST fail closed with `403 {"error":"local_only"}` if `req.extensions().get::<VerifiedLoopbackRestore>().is_none()` (defense-in-depth eliminating any path-normalization mismatch); ONLY when verified, strip `Origin` and `Sec-Fetch-Site` headers before forwarding to `:9006`.

- [ ] **Step 1: Write failing tests for `1B` security & `/api/fs/*` endpoints**

Add tests in `crates/rumlx-ctl` *(Review Focus #1 & #2)*:
- `test_fs_and_restore_proxy_reject_non_loopback_and_missing_connect_info`: sends requests with `ConnectInfo(SocketAddr::from(([192, 168, 1, 50], 54321)))` AND without `ConnectInfo` to `GET /api/fs/list`, `GET /api/fs/video`, `POST /api/fs/pick-video`, `POST /proxy/restore/v1/restore/jobs`, `POST /proxy/video_restore/v1/restore/jobs`, `POST /proxy/RESTORE/v1/restore/jobs`, `POST /proxy/%72estore/v1/restore/jobs`, and `OPTIONS /proxy/restore/v1/restore/jobs`; asserts ALL return `403` with `"error": "local_only"` and ZERO `Access-Control-Allow-Origin` header.
- `test_fs_and_restore_proxy_reject_cross_origin_and_dns_rebinding_host`: sends loopback requests with `Origin: https://evil.example`, `Origin: null`, `Sec-Fetch-Site: cross-site`, `OPTIONS /proxy/restore/v1/restore/jobs` with `Origin: https://evil.example`, `POST /proxy/RESTORE/v1/restore/jobs` with `Origin: https://evil.example`, `POST /proxy/%72estore/v1/restore/jobs` with `Origin: https://evil.example`, and `Host: evil.example:9000` (DNS rebinding) to `/api/fs/list` and `/proxy/restore/v1/restore/jobs`; asserts ALL return `403` with `"error": "forbidden_origin"` and zero `Access-Control-Allow-Origin` header; also verifies valid loopback `Host: 127.0.0.1:9000` + `Origin: http://127.0.0.1:9000` with arbitrary client `peer.port() == 54321` is ACCEPTED!
- `test_fs_list_and_video_reject_traversal_and_non_video`: sends `dir=/tmp/../etc` and `path=/tmp/secret.rs` over loopback with valid `Host: 127.0.0.1:9000`; asserts `400`.
- `test_fs_list_and_video_range_206_success`: creates tempdir with `clip.mp4` (1024 bytes), `.hidden.mp4`, `notes.txt`, and `subdir/`; asserts `GET /api/fs/list` returns ONLY `subdir` and `clip.mp4`; asserts `GET /api/fs/video?path=...` with `Range: bytes=0-99` returns `206 Partial Content`, `Content-Range: bytes 0-99/1024`, and 100 exact bytes.
- `test_supervisor_restore_worker_forces_loopback_bind_and_connect_host`: asserts for control host `"0.0.0.0"`, `"192.168.1.10"`, and `"::"` that `worker_bind_host(ModelKind::Restore)` and `local_connect_host_for_kind(ModelKind::Restore)` match identically (`"127.0.0.1"`, `"127.0.0.1"`, `"::1"`), while `ModelKind::Llm` preserves existing behavior.

- [ ] **Step 2: Run `cargo test -p rumlx-ctl` on `mac-host` to verify failure**

Run on `mac-host`: `cargo test -p rumlx-ctl`
Expected: FAIL.

- [ ] **Step 3: Implement `Cargo.toml`, `supervisor.rs`, `api.rs`, and `proxy.rs` changes**

Ensure `build_ctl_router(sup)` wraps `/api/fs/*` outside `CorsLayer::permissive()`, applies the outer `axum::middleware::from_fn_with_state` guard outside `CorsLayer::permissive()` for `/api/fs*`, `/proxy/restore*`, and `/proxy/video_restore*`, reads peer address from `req.extensions().get::<ConnectInfo<SocketAddr>>()` (failing closed with `403 local_only` when absent), and preserves 100% compatibility with existing `ctl_unit_tests.rs` (`GET /proxy/llm/health == 503` without `ConnectInfo`).

- [ ] **Step 4: Run `cargo test -p rumlx-ctl` on `mac-host`**

Run on `mac-host`: `cargo test -p rumlx-ctl`
Expected: PASS (all existing + 5 new tests pass).

- [ ] **Step 5: Commit**

```bash
git add crates/rumlx-ctl/Cargo.toml crates/rumlx-ctl/src/supervisor.rs crates/rumlx-ctl/src/api.rs crates/rumlx-ctl/src/proxy.rs crates/rumlx-ctl/tests
git commit -m "feat(ctl): add loopback-only /api/fs/* bridge and ModelKind::Restore supervision"
```

---

### Task 9: `rumlx-cli` (`worker`, `restore`, `mock_worker`) & `web/` (`修复·9006` Studio Tab)

**Files:**
- Modify: `crates/rumlx-cli/Cargo.toml`
- Modify: `crates/rumlx-cli/src/main.rs`
- Modify: `crates/rumlx-cli/src/mock_worker.rs`
- Modify: `web/index.html`
- Modify: `web/app.js`
- Modify: `web/visualizer.js`

**Interfaces:**
- Consumes: `rumlx_restore::{RestoreFactory, RestoreJobParams, RestorePipeline, run_worker, resolve_cli_output_path}`, `rumlx_ctl` `/api/fs/*` and `/proxy/restore/*`.
- Produces:
  - `rumlx worker --kind restore ...` -> `rumlx_restore::run_worker(...)`.
  - `rumlx restore -i <PATH> [-o <PATH>] [--overwrite] [--model <DIR>] [--resolution auto|480|720] [--decoder ...] [--steps 50] [--cfg-scale 7.5] [--cfg-cache] [--seed 42] [--noise-scale 0.25] [--shared-noise] [--chunk-size 9] [--overlap 3] [--vae-split-size 4] [--opt-profile baseline|tier1|tier2] [--step-cache off|fb|taylor|tea|mag|vel] [--precision bf16|q8_mixed] [--block-residency resident|streaming] [--noise-dump <PATH>] [--noise-load <PATH>] [--stage-metrics <JSON_PATH>]`
  - `mock_worker.rs`: `:9006` mock `POST /v1/restore/jobs`, `GET /v1/restore/jobs/{id}`, `POST /v1/restore/jobs/{id}/cancel`, and 5-node `ModelKind::Restore` graph spec.
  - Web UI `#studio-restore`: 6th tab `修复·9006`, local path input + Finder button + fallback directory browser modal, live same-dir `<stem>_slp.mp4` preview, resolution (`auto/480/720`) + decoder (`default/m05/m10`) hot-switch, clearly separated "已验收运行期优化" vs "速度/画质权衡参数建议（非无损优化）", progress bar + cancel button + side-by-side Range `<video>` comparison via `/api/fs/video`, and clear `403 local_only` hint when opened over LAN.

- [ ] **Step 1: Write failing CLI & mock-worker tests in `crates/rumlx-cli/src/main.rs`**

Add unit tests:
- `test_cli_parses_restore_subcommand_defaults_and_flags`: parses `rumlx restore -i /tmp/a.mp4 --resolution 720 --opt-profile baseline --stage-metrics /tmp/m.json`, asserts `steps == 50`, `cfg_scale == 7.5`, `cfg_cache == false`, `resolution == 720`.
- `test_cli_parses_worker_kind_restore`: parses `rumlx worker --kind restore ...`, asserts `ModelKind::Restore`.
- Verify `mock_worker` compiles & handles `ModelKind::Restore` (`POST /v1/restore/jobs` -> `202`, `GET /v1/restore/jobs/{id}` -> `completed`).

- [ ] **Step 2: Run `cargo test -p rumlx-cli` on `mac-host` to verify failure**

Run on `mac-host`: `cargo test -p rumlx-cli`
Expected: FAIL.

- [ ] **Step 3: Implement `rumlx-cli` (`Cargo.toml`, `main.rs`, `mock_worker.rs`) and `web/` (`index.html`, `app.js`, `visualizer.js`)**

- Register `Arc::new(rumlx_restore::RestoreFactory)` in `build_real_factories()` (matching `Vec<Arc<dyn ModelFactory>>` in `crates/rumlx-cli/src/main.rs:271`).
- Implement `cmd_restore(args: RestoreArgs)`: auto-discovers `Topaz-StarLightPrecise` under default models dirs if `--model` omitted; initializes `MlxGpuExecutor::spawn_with_init`; runs `RestorePipeline::run_file`; prints stage breakdown and writes `--stage-metrics` JSON when passed.
- Update `web/index.html`, `web/app.js`, `web/visualizer.js` matching existing CSS tokens and patterns; ensure `buildCapabilityBadges` renders `视频修复` badge and `studio` tab switcher handles `restore`.

- [ ] **Step 4: Run full workspace tests on `mac-host`**

Run on `mac-host`: `cargo test --workspace`
Expected: PASS (0 failures across all crates including `rumlx-core`, `rumlx-restore`, `rumlx-ctl`, `rumlx-cli`, `rumlx-video`).

- [ ] **Step 5: Commit**

```bash
git add crates/rumlx-cli web
git commit -m "feat(cli,web): add rumlx restore CLI, :9006 mock worker, and Restore Web Studio UI"
```

---

### Task 10: `mac-host` Baseline Build, Model Discovery & Numerical/Visual Alignment Verification

**Files:**
- Create: `docs/superpowers/plans/2026-12-18-topaz-slp-restore-bench-ledger.md`

**Interfaces:**
- Consumes: Release binary `target/release/rumlx` built on `mac-host`, `/Volumes/DFBBDISK/ai/local/models/Topaz-StarLightPrecise`, `/Volumes/DFBBDISK/ai/topaz/videomod/test/test.mp4`, `/Volumes/DFBBDISK/ai/topaz/videomod/test/test_slp.mp4`.
- Produces: Verified faithful BF16 50-step full-CFG baseline metrics (3-run median timings, peak RAM, PSNR/SSIM vs `slp26.py` matched-noise & vs `test_slp.mp4` 720p, visual QA of `f00/f22/f45`) recorded in the Optimization Decision Ledger.

- [ ] **Step 1: Build release binary & verify model discovery on `mac-host`**

Run on `mac-host`:
```bash
cargo build --release -p rumlx-cli
./target/release/rumlx models --models-dir /Volumes/DFBBDISK/ai/local/models
```
Expected: `Topaz-StarLightPrecise` appears as `restore` (`:9006`, `topaz_starlight_precise`, `video_restore=true`).

- [ ] **Step 2: Verify `auto` mode (`640x480`) on `test.mp4`**

Run on `mac-host` (copy `test.mp4` to a temp work dir so test repo stays clean, or verify same-dir output behavior on a copy):
```bash
./target/release/rumlx restore -i /tmp/slp_test/test.mp4 --resolution auto --opt-profile baseline --steps 50 --cfg-scale 7.5 --stage-metrics /tmp/slp_test/baseline_480.json
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,nb_frames -of json /tmp/slp_test/test_slp.mp4
```
Expected: `/tmp/slp_test/test_slp.mp4` exists in same dir, `640x480`, `25/1`, `46` frames, AAC audio stream preserved, input untouched.

- [ ] **Step 3: Run matched-noise numerical alignment vs Python `slp26.py` AND `720p` (`960x720`) comparison vs `test_slp.mp4`**

On `mac-host`:
1. Generate scaled ground truth once: `ffmpeg -y -v error -i /Volumes/DFBBDISK/ai/topaz/videomod/test/test_slp.mp4 -vf scale=960:720:flags=lanczos -c:v libx264 -crf 0 -pix_fmt yuv420p /tmp/slp_test/ref_slp_720p.mp4` (or lossless PNG frames for exact PSNR/SSIM measurement).
2. Run Rust baseline (`--resolution 720 --opt-profile baseline --steps 50 --cfg-scale 7.5 --seed 42`) for 3 timed runs, recording median `Decode / VAE-Enc / NaDiT / VAE-Dec / Encode / Total` and peak RSS/Metal memory (explicitly checking whether 720p first-slice VAE decode peak exceeds the 5 GiB `runtime_workspace_bytes` estimate and adjusting `RestoreFactory` / `fallback_architecture_budget` if needed).
3. Run matched-noise numerical comparison against `videomod_mac_slp26.py` strictly with `--steps 50 --no-cfg-cache --no-step-cache --dtype bfloat16` (via a thin wrapper script in `<artifact_dir>/scratch/` that exports/injects per-chunk `chunk_{i}_base` and `chunk_{i}_aug` safetensors without mutating upstream `videomod`), passing `--noise-load` to `rumlx restore`, confirming VAE round-trip `PSNR >= 45 dB` and 50-step diffusion `PSNR >= 35 dB, SSIM >= 0.98`.
4. Measure PSNR/SSIM of Rust 720p baseline vs `test_slp.mp4` scaled `960x720`, extract `f00 / f22 / f45` frames, inspect via delegated image-audit subagent (text-only report per image hygiene rule) confirming crisp restoration, zero NaN/gray bars/flicker.
5. Record all baseline measurements in `docs/superpowers/plans/2026-12-18-topaz-slp-restore-bench-ledger.md`.

- [ ] **Step 4: Commit baseline bench ledger**

```bash
git add docs/superpowers/plans/2026-12-18-topaz-slp-restore-bench-ledger.md
git commit -m "docs(restore): record verified mac-host 50-step BF16 baseline metrics"
```

---

## Phase B: Tier 1 Strictly-Lossless Optimizations (Tasks 11–12)

> **Discipline for every item `T1-1..T1-5`**: Implement 1 item -> run unit tests -> run 3 alternating `720p` `steps=50, cfg_scale=7.5` runs on `mac-host` -> compute PSNR/SSIM vs previous kept version -> keep ONLY if `PSNR >= 45 dB`, `SSIM >= 0.998`, zero visual regression, AND median wall-time strictly decreases; otherwise `git checkout`/disable and log `REVERTED` with exact numbers in `bench-ledger.md`.

### Task 11: `T1-1` (32-Block Resident + Zero-Init Load), `T1-2` (Safe `latent_step=2` + Streaming Pipe), `T1-3` (Block 0 Shared QKV + Batched CFG Video GEMMs + Fused `mlp_gu`)

**Files:**
- Modify: `crates/rumlx-restore/src/dit.rs`
- Modify: `crates/rumlx-restore/src/vae.rs`
- Modify: `crates/rumlx-restore/src/pipeline.rs`
- Modify: `docs/superpowers/plans/2026-12-18-topaz-slp-restore-bench-ledger.md`
- Test: `crates/rumlx-restore/tests/restore_tests.rs`

**Interfaces:**
- Consumes: Faithful baseline `NaDiT3B`, `VideoAutoencoder3D`, `RestorePipeline`, `DitOptFlags`.
- Produces: Independently toggleable `T1-1` (`zero_init_resident`), `T1-2` (`safe_decode_step2`), `T1-3` (`block0_shared_qkv`, `batched_cfg_vid_gemm`, `fused_mlp_gu`) flags validated one by one on `mac-host`.

- [ ] **Step 1: Write numerical-equivalence tests for `T1-3` (`block0_shared_qkv`, `batched_cfg_vid_gemm`, `fused_mlp_gu`) and `T1-2` (`latent_step=2`)**

Add tests in `restore_tests.rs` asserting exact/BF16-lossless equivalence (`max_abs <= 1e-2` / `PSNR >= 50 dB`) between baseline and optimized paths on synthetic tensors.

- [ ] **Step 2: Implement & A/B-verify `T1-1` (zero-init direct safetensors mmap resident load) on `mac-host`**

Verify `T1-1` load time + end-to-end 3-run median vs streaming baseline, check `PSNR >= 45 dB, SSIM >= 0.998`, keep or revert, record in ledger.

- [ ] **Step 3: Implement & A/B-verify `T1-2` (safe `decode_latent_step=2` + per-slice `eval + safe_clear_cache` streaming pipe) on `mac-host`**

Verify VAE decode speedup + `PSNR >= 45 dB, SSIM >= 0.998` vs `T1-1`, keep or revert, record in ledger.

- [ ] **Step 4: Implement & A/B-verify `T1-3` (Block 0 shared `qkv_v` + Blocks 1..31 `[2*N_vid, 2560]` batched CFG video GEMMs + fused `2560 -> 13824` `mlp_gu` GEMM) on `mac-host`**

Verify NaDiT speedup + `PSNR >= 45 dB, SSIM >= 0.998` vs previous kept version, keep or revert each sub-optimization independently if helpful, record in ledger.

- [ ] **Step 5: Run `cargo test -p rumlx-restore` on `mac-host` and commit kept `T1-1..T1-3` optimizations**

```bash
git add crates/rumlx-restore docs/superpowers/plans/2026-12-18-topaz-slp-restore-bench-ledger.md
git commit -m "perf(restore): add verified Tier 1 lossless optimizations T1-1..T1-3"
```

---

### Task 12: `T1-4` (Static Caches + 6 NaDiT Functional Metal Kernels & Bucketed Window SDPA vs `CompiledFn`) & `T1-5` (3 Native `NDHWC` VAE Metal Kernels)

**Files:**
- Create: `crates/rumlx-restore/src/kernels.rs`
- Modify: `crates/rumlx-restore/src/dit.rs`
- Modify: `crates/rumlx-restore/src/vae.rs`
- Modify: `crates/rumlx-restore/src/lib.rs`
- Modify: `docs/superpowers/plans/2026-12-18-topaz-slp-restore-bench-ledger.md`
- Test: `crates/rumlx-restore/tests/restore_tests.rs`

**Interfaces:**
- Consumes: `rumlx_mlx::fast::{MetalKernel, TemplateArg, scaled_dot_product_attention}`, `rumlx_mlx::compile::CompiledFn`.
- Produces (`crates/rumlx-restore/src/kernels.rs`, all MSL indexing strictly `int64_t`, 100% full-buffer functional writes — NEVER partial-write into freshly allocated MLX buffers):
  - NaDiT static caches (`CachedTxtIn`, `CachedRopeHalf` keyed separately by `(vid_shape, txt_len, head_dim)`, `WindowPackPlan` bucketed by `(n_tok, seq_len)` plus compact inverse permutation `inv_tok_perm`).
  - 6 NaDiT `MetalKernel` wrappers:
    1. `fused_rmsnorm_ada_2560_bf16(x, scale, shift) -> MlxArray`
    2. `fused_qkv_qknorm_rope_pack_joint_sdpa_bf16(qkv_v, norm_q, norm_k, cos_h, sin_h, qt, kt, vt, row_plan...) -> (MlxArray, MlxArray, MlxArray)` (combines video QKV+QKNorm+RoPE+pack AND text scatter into ONE single kernel launch writing 100% of every row in the freshly allocated output buffers — zero uninitialized rows and zero redundant buffer copies)
    3. Bucketed `fast::scaled_dot_product_attention([b_win, 20, seq_len, 128])` -> per-bucket slice video part `ab[:, :, :n_tok, :]` and reduce text part `ab[:, :, n_tok:, :].sum(axis=0)` onto `outs_t` -> concatenate all buckets into compact `[n_vid, 20, 128]` -> single full-buffer gather kernel `unpack_sdpa_all_vid_bf16(packed_vid, inv_tok_perm, n_vid) -> MlxArray` (shape `[n_vid, 2560]`, 100% written in one pass; or `take_axis(inv_tok_perm)` + reshape if faster)
    4. `fused_res_gate_rmsnorm_ada_2560_bf16(vid, yv_proj, attn_gate, mlp_scale, mlp_shift) -> (MlxArray, MlxArray)`
    5. `fused_swiglu_gu_bf16(gu_13824) -> MlxArray`
    6. `fused_res_gate_bf16(yv, mlp_v, mlp_gate) -> MlxArray`
  - 3 Native `NDHWC` VAE `MetalKernel` wrappers (all `int64_t`):
    1. `ndhwc_groupnorm_silu_causal_pad_bf16(...) -> MlxArray`
    2. `ndhwc_upsample3d_shuffle_causal_pad_bf16(...) -> MlxArray`
    3. `ndhwc_to_rgb24_finite_bf16(...) -> (MlxArray /* u8 */, MlxArray /* bool */)`

- [ ] **Step 1: Write failing kernel-vs-eager equivalence tests in `crates/rumlx-restore/tests/restore_tests.rs`**

Add unit tests for every NaDiT and VAE kernel comparing its output against the eager MLX reference on realistic BF16 shapes (including `dim=2560`, `20x128`, non-multiple-of-4 window counts, and `int64_t` stride validation), asserting `PSNR >= 50 dB` and exact bit match for RGB24 + finite flag.

- [ ] **Step 2: Run kernel tests on `mac-host` to verify failure**

Run on `mac-host`: `cargo test -p rumlx-restore test_kernel_`
Expected: FAIL.

- [ ] **Step 3: Implement & A/B-verify `T1-4` (static caches + NaDiT Metal kernels + bucketed window SDPA, plus A/B against `CompiledFn::compile_shapeless`) on `mac-host`**

Keep the strictly faster lossless path (`PSNR >= 45 dB, SSIM >= 0.998`); revert any sub-kernel that slows down or degrades accuracy; record in ledger.

- [ ] **Step 4: Implement & A/B-verify `T1-5` (3 native `NDHWC` VAE Metal kernels) on `mac-host`**

Verify VAE encode/decode speedup + `PSNR >= 45 dB, SSIM >= 0.998` vs `T1-4`; revert any non-beneficial kernel; record in ledger.

- [ ] **Step 5: Run `cargo test -p rumlx-restore` on `mac-host` and commit kept Tier 1 optimizations**

```bash
git add crates/rumlx-restore docs/superpowers/plans/2026-12-18-topaz-slp-restore-bench-ledger.md
git commit -m "perf(restore): add verified Tier 1 Metal fused kernels T1-4 and T1-5"
```

---

## Phase C: Tier 2 Near-Lossless Caches & Sensitive-Layer Q8 (Tasks 13–14)

> **Discipline for every item `T2-1..T2-5`**: Locked at `steps=50, cfg_scale=7.5` (full dual-branch CFG, `cfg_cache=false`). Measure 3-run median on `mac-host` (`test.mp4` `720p`) against Rust 50-step BF16 baseline AND `test_slp.mp4` scaled `960x720` (`ΔPSNR >= -0.15 dB, ΔSSIM >= -0.002`) + visual QA on `f00/f22/f45`. Revert any item that fails quality OR speed; cross-verify winning Tier 2 cache on `test.mp4` `480p` before enabling by default.

### Task 13: Tier 2 Algorithmic Step Caches (`T2-1` FBCache, `T2-2` TaylorSeer, `T2-3` TeaCache/MagCache, `T2-4` Error-Guarded Smooth Velocity Cache)

**Files:**
- Create: `crates/rumlx-restore/src/step_cache.rs`
- Modify: `crates/rumlx-restore/src/dit.rs`
- Modify: `crates/rumlx-restore/src/pipeline.rs`
- Modify: `crates/rumlx-restore/src/lib.rs`
- Modify: `docs/superpowers/plans/2026-12-18-topaz-slp-restore-bench-ledger.md`
- Test: `crates/rumlx-restore/tests/restore_tests.rs`

**Interfaces:**
- Consumes: `dit::NaDiT3B`, `schedule::euler_v_lerp_step`.
- Produces (`crates/rumlx-restore/src/step_cache.rs`):
  - `pub trait StepCacheController`: lifecycle hooks `on_chunk_start(chunk_idx)`, `decide_step(step_idx, total_steps, branch, probe_residual) -> CacheDecision` (`Compute` vs `ReuseResidual(MlxArray)` vs `ReuseVelocity`), `record_computed(step_idx, branch, residual, velocity)`, `stats() -> StepCacheStats`.
  - Concrete implementations:
    - `FirstBlockCache` (`T2-1`): independent `(chunk, branch)` state, protected early `0..=10` & late `42..=49` steps, `rel_l1 < thresh`, `max_consec <= 2`.
    - `TaylorSeerCache` (`T2-2`): 1st/2nd-order finite-difference Taylor residual extrapolation over last 2–3 computed steps on cache hits.
    - `TeaMagCache` (`T2-3`): calibrated timestep-embedding / residual-magnitude decay ratio gate per `(chunk, branch)`.
    - `ErrorGuardedVelocityCache` (`T2-4`): `dfbb/videomod@a8d541a` protected-zone schedule (`warmup=max(3, steps/5)`, `early_end=warmup+1`, `tail_start=max(early_end+2, steps-max(3, round(steps*0.15)))`) gated by runtime second-order velocity difference / Block 0 probe error, `max_consec <= 2`, strictly full CFG on every computed step (`cfg_cache = false`).

- [ ] **Step 1: Write failing unit tests for `step_cache.rs`**

Add tests in `restore_tests.rs`:
- `test_step_cache_enforces_protection_windows_and_max_consec`: verifies steps `0..=10` and `42..=49` (for `steps=50`) NEVER skip, consecutive skips NEVER exceed 2, and `(chunk, branch)` states never cross-contaminate.
- `test_taylor_seer_exact_quadratic_extrapolation`: verifies 2nd-order Taylor forecast recovers a quadratic sequence `f(t) = a*t^2 + b*t + c` within floating-point precision.

- [ ] **Step 2: Run test on `mac-host` to verify failure**

Run on `mac-host`: `cargo test -p rumlx-restore -- test_step_cache test_taylor_seer`
Expected: FAIL.

- [ ] **Step 3: Implement `crates/rumlx-restore/src/step_cache.rs` and wire `Option<&mut dyn StepCacheController>` into `dit.rs` (`forward_cfg_step_cached` / `forward_cfg_step`) & `pipeline.rs`**

Ensure `--step-cache off` bypasses cache cleanly with zero overhead.

- [ ] **Step 4: Calibrate & A/B-benchmark `T2-1`, `T2-2`, `T2-3`, `T2-4` individually on `mac-host` (`test.mp4` `720p`, `steps=50, cfg_scale=7.5`)**

For each candidate:
1. Run 3 timed iterations on `mac-host`, record stage timings, cache hit rate, PSNR/SSIM vs Rust 50-step baseline (`>= 38 dB / >= 0.985`), ΔPSNR/ΔSSIM vs `test_slp.mp4` 720p (`>= -0.15 dB / >= -0.002`), and visual QA (`f00/f22/f45`).
2. Compare all passing candidates (plus orthogonal combination like FBCache+TaylorSeer if warranted); keep ONLY the best verified winner, remove or keep disabled any failed/dominated variants, and log every decision in `bench-ledger.md`.
3. Cross-verify the winning config on `test.mp4` `480p` (`auto` mode) against the Rust `480p` 50-step baseline before promoting it to default.

- [ ] **Step 5: Run `cargo test -p rumlx-restore` on `mac-host` and commit**

```bash
git add crates/rumlx-restore docs/superpowers/plans/2026-12-18-topaz-slp-restore-bench-ledger.md
git commit -m "perf(restore): add and benchmark Tier 2 step-cache optimizations T2-1..T2-4"
```

---

### Task 14: `T2-5` (Sensitive-Layer-Protected MLX Q8 `quantized_matmul`) + Final Defaults & End-to-End Acceptance

**Files:**
- Modify: `crates/rumlx-restore/src/dit.rs`
- Modify: `crates/rumlx-core/src/config.rs` (promote accepted Tier 1 / Tier 2 defaults only)
- Modify: `docs/superpowers/plans/2026-12-18-topaz-slp-restore-bench-ledger.md`
- Test: `crates/rumlx-restore/tests/restore_tests.rs`

**Interfaces:**
- Consumes: `rumlx_mlx::ops::{quantize, quantized_matmul}`.
- Produces: `LinearWeight::{Bf16(MlxArray), AffineQ8 { w, scales, biases }}` with load-time in-memory quantization (`group_size=Some(64), bits=Some(8), mode="affine"`) strictly in `BlockResidency::Resident` mode on sensitive-layer-protected blocks (testing Blocks `2..=31` vs `10..=31`; strictly keeping VAE, all norms/RoPE/AdaLN, `io_components`, and Blocks `0..=1` in BF16; `Streaming` mode stays BF16).

- [ ] **Step 1: Write failing unit test for `LinearWeight::AffineQ8` accuracy & sensitive-layer protection**

Add test `test_q8_linear_weight_accuracy_and_block01_protected` in `restore_tests.rs`: verifies `quantize(w, Some(64), Some(8), "affine")` + `quantized_matmul` matches BF16 matmul with `PSNR >= 42 dB`, and verifies `NaDiT3B::should_quantize_block(idx, PrecisionMode::Q8Mixed, BlockResidency::Resident)` returns `false` for `idx < 2` and `false` for all blocks under `BlockResidency::Streaming`.

- [ ] **Step 2: Run test on `mac-host` to verify failure**

Run on `mac-host`: `cargo test -p rumlx-restore test_q8_linear_weight`
Expected: FAIL.

- [ ] **Step 3: Implement `T2-5` and A/B-benchmark on `mac-host` (`test.mp4` `720p`, `steps=50, cfg_scale=7.5`)**

Test `Blocks 2..=31` and `Blocks 10..=31` on `mac-host` (3 runs, median time, peak memory, PSNR/SSIM vs Rust BF16 baseline `>= 40 dB / >= 0.99`, ΔPSNR/ΔSSIM vs `test_slp.mp4` 720p `>= -0.15 dB / >= -0.002`, visual QA on `f00/f22/f45`):
- If it passes ALL quality gates AND is strictly faster than BF16: keep and enable `q8_mixed` option (and default if strictly superior on M5 Max); update `bench-ledger.md`.
- If it degrades quality OR is slower on M5 Max NAX than BF16 GEMM: immediately revert default to `"bf16"` and log `REVERTED` with measured numbers in `bench-ledger.md`.

- [ ] **Step 4: Lock winning defaults & run full end-to-end acceptance on `mac-host`**

Run on `mac-host`:
1. `cargo test --workspace` (all green).
2. `cargo build --release -p rumlx-cli`.
3. Verify `rumlx serve` starts cleanly, Web UI serves `修复·9006` tab, `/api/fs/list` works on `127.0.0.1:9000` and rejects non-loopback / cross-origin, `:9006` worker starts and completes a real `test.mp4` restoration via `/proxy/restore/v1/restore/jobs` writing `<stem>_slp.mp4` in the same directory without touching `test.mp4`, and `:9005` `rumlx-video` remains completely unaffected.
4. Finalize `docs/superpowers/plans/2026-12-18-topaz-slp-restore-bench-ledger.md` with complete before/after summary (explicitly excluding `steps` / `cfg_scale` / `--cfg-cache` from optimization speedup totals).

- [ ] **Step 5: Commit final defaults and acceptance ledger**

```bash
git add crates/rumlx-core/src/config.rs crates/rumlx-restore docs/superpowers/plans/2026-12-18-topaz-slp-restore-bench-ledger.md
git commit -m "perf(restore): finalize verified Tier 2 defaults and mac-host acceptance ledger"
```
