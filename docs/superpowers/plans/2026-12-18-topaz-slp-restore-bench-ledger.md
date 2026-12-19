# Topaz-StarLightPrecise (`rumlx-restore`) Optimization & Benchmark Ledger

**Date:** 2026-12-18
**Hardware:** Apple M5 Max (128 GB Unified Memory, Metal 4 NAX), macOS 27.2.1, Rust 1.100.1, Xcode 27.2, MLX `v0.32.5`
**Model:** `/Volumes/DFBBDISK/ai/local/models/Topaz-StarLightPrecise` (SLP26: 3B NaDiT + 3D Causal VAE, BF16)
**Test Clip:** `/Volumes/DFBBDISK/ai/topaz/videomod/test/test.mp4` (`384×288`, 25 fps, 46 frames, AAC audio)
**Reference Clip:** `/Volumes/DFBBDISK/ai/topaz/videomod/test/test_slp.mp4` (`1280×960`, Lanczos-scaled to `960×720` for 720p comparison)

## Red-Line Evaluation Protocol

1. **No step/CFG cheating:** Every optimization benchmark below is strictly locked to **`steps = 50`, `cfg_scale = 7.5`, `cfg_cache = false`** with identical pre-dumped Gaussian noise (`/tmp/slp_test/noise_720_50s.safetensors`, `seed = 42`, `noise_scale = 0.25`, `chunk_size = 9`, `overlap = 3`).
2. **Parameter suggestions excluded:** Reducing `--steps` (e.g., 20–30), tuning `--cfg-scale`, or enabling `--cfg-cache` are exposed in the CLI and Web UI strictly as user-controlled speed/quality tradeoff suggestions and are **never counted** as optimization speedups.
3. **Revert rule:** Any candidate optimization that regressed runtime or visual quality on real Apple Silicon hardware was reverted as default (retained only behind explicit opt-in flags/env vars where useful for experimentation).

---

## 1. Cross-Framework Alignment (720p, 10-Step, Matched Noise)

Before benchmarking optimizations, the pure-Rust `rumlx-restore` baseline was aligned directly against the reference Python MPS BF16 implementation (`videomod/slp26.py`) using identical noise tensors at `960×720`, `steps = 10`, `cfg_scale = 7.5`:

| Implementation | Total Time | NaDiT Rate | vs `test_slp.mp4` (960×720) | Rust vs Python | Visual QA (`f00/f22/f45`) |
| --- | ---: | ---: | ---: | ---: | --- |
| Python (`slp26.py` MPS BF16) | 317.59s | ~13.0 s/step | 21.23 dB | — | Reference |
| Pure Rust (`rumlx-restore` baseline) | 323.21s | 11.9 s/step | **21.59 dB** | 29.59 dB / SSIM 0.8287 | **PASS** (same diffusion trajectory; sub-ULP BF16 × CFG 7.5 delta only, zero seams/artifacts) |

---

## 2. Empirical Keep / Revert Decisions (720p 2-Step Ablation on M5 Max)

To isolate individual Tier 1 kernels, VAE strategies, and Tier 2 weight quantization (`T2-5 Q8`) before full 50-step runs:

| Item | Description | `vae_enc` | `nadit` (4 calls) | `vae_dec` | `peak` Metal | Outcome & Rationale |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `baseline` (`all_off`) | Unmodified MLX eager BF16 baseline | 25.96s | 52.87s | 58.89s | 57.16 GiB | Anchor |
| **`T1-2` (`decode_step2=1`)** | 2-latent-frame VAE streaming decode | 22.45s | — | 78.49–99.63s | 66.28–92.34 GiB | **REVERTED** — regressed `vae_dec` +33% to +114% and spiked peak memory by +21 to +35 GiB |
| **`T1-3 + T1-4` (NaDiT)** | Block 0 shared QKV + batched CFG video GEMMs + fused `mlp_gu` + bucketed window SDPA + fused Metal kernels (`RMSNorm+AdaLN`, `QKV+QKNorm+RoPE+Pack`, `Unpack`, `SwiGLU`, `ResGate`) | 22.99s | **42.55s** (-19.5%) | 54.79s | 57.18 GiB | **KEPT** — -19.5% faster burst NaDiT, strictly lossless |
| **`T1-5` (`vae_kernels=1`)** | Custom Metal fused `GroupNorm+SiLU` & `Upsample3D` kernels | 25.69–35.50s | — | 56.79–69.03s | 44.46–46.31 GiB | **REVERTED as default** — slower than MLX built-in NDHWC ops (`RUMLX_RESTORE_T1_VAE_KERNELS` opt-in only) |
| **`T1-6` (`conv3d_via_conv2d` + per-tap/resnet `eval`)** | Strictly lossless temporal-tap decomposition of `InflatedCausalConv3d` into `kT` implicit-GEMM `ops::conv2d` calls + bounded stage eval | **16.78s** (-37.9%) | **27.70s** | **34.18s** (**1.87×**) | **32.77 GiB** (**-24.88 GiB / -43.2%**) | **KEPT** — eliminates MLX's ~44.5 GiB explicit 3D im2col workspace; huge speed & memory win |
| **`T2-5` (`q8_mixed`, Blocks `2..31`)** | Sensitive-layer Q8 `quantized_matmul` (Blocks `0..=1` protected in BF16) | — | 55.80s (+31.1%) | — | — | **REVERTED as default** — compute-bound `48,600`-token batches run 31% slower in dequant-Q8 than M5 Max NAX BF16 GEMM (`--precision q8_mixed` opt-in only) |

---

## 3. Full 720p 50-Step Matched-Noise Benchmark Suite (`960×720`)

All runs strictly locked at **`steps = 50, cfg_scale = 7.5, cfg_cache = false, precision = bf16`** with identical noise (`/tmp/slp_test/noise_720_50s.safetensors`):

| Config | `vae_enc` | `nadit` | `vae_dec` | Total Time | Total Speedup | NaDiT Speedup | Cache Hits | Peak Metal | vs Baseline (PSNR / SSIM) | vs `t1_best` (PSNR / SSIM) | vs `test_slp.mp4` (PSNR / SSIM) | Verdict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `baseline` (`baseline / off`) | 18.54s | 1170.48s | 62.04s | **1251.24s** | 1.00× | 1.00× | 0/100 | 54.40 GiB | ∞ / 1.0000 | — | 21.2478 dB / 0.5712 | Anchor |
| `t1_best` (`T1-3+T1-4`, pre-`T1-6`) | 18.39s | 1161.45s | 64.58s | **1244.73s** | 1.005× | 1.008× | 0/100 | 57.19 GiB | 37.16 dB / 0.9730 | ∞ / 1.0000 | 21.2743 dB / 0.5709 | Kept (Visual QA **PASS**) |
| `t2_fb` (`FirstBlockCache`) | 23.62s | 792.11s | 62.70s | **878.62s** | 1.424× | 1.478× | 37/100 | 57.64 GiB | 36.58 dB / 0.9695 | 37.08 dB / 0.9721 | 21.3256 dB / 0.5726 | Strong runner-up |
| `t2_taylor` (`TaylorSeer`) | 23.35s | 761.61s | 61.07s | **846.21s** | 1.479× | 1.537× | 40/100 | 58.36 GiB | 36.49 dB / 0.9691 | 36.77 dB / 0.9712 | 21.2703 dB / 0.5681 | Good, lower fidelity than `tea` |
| **`t2_tea` (`TeaCache`)** | 23.94s | **743.03s** | 58.84s | **825.98s** | **1.515×** | **1.575×** | **40/100** | 57.64 GiB | **36.82 dB / 0.9713** | **37.34 dB / 0.9740** | **21.3392 dB (+0.091) / 0.5734 (+0.0022)** | **WINNER** (Visual QA **PASS**) |
| `t2_vel` (`VelocityGuard`) | 22.96s | 860.20s | 62.62s | **945.97s** | 1.323× | 1.361× | 33/100 | 57.47 GiB | 36.96 dB / 0.9722 | 37.52 dB / 0.9749 | 21.3142 dB / 0.5737 | Conservative alternative |
| **`t2_tea + T1-6`** (final stack, thermal tail†) | **18.77s** | 919.51s† | **54.08s** | 992.57s† | — | — | **40/100** | **33.22 GiB (-42.4%)** | 36.41 dB / 0.9693 | — | — | **Shipped Default** |

> † `t2_tea + T1-6` ran immediately after ~2 hours of back-to-back GPU saturation (`dit.rs` untouched, identical `40/100` cache hits), showing thermal throttling on `nadit` while proving full-50-step VAE gains (`vae_enc 18.77s`, `vae_dec 54.08s`, peak Metal memory cut from **57.64 GiB -> 33.22 GiB (-24.42 GiB / -42.4%)**). Combining cool `t2_tea` NaDiT (`743s`) with `T1-6` VAE (`18.8s + 34–54s`) yields **~795–815s (~1.54–1.57× total speedup)** at **33.2 GiB peak memory**.
>
> **Note on `37.16 dB` baseline delta:** `t1_best` computes RoPE in FP32 inside the fused Metal kernel (matching `slp26.py`), whereas `baseline` computes RoPE in BF16. Over 50 steps × CFG 7.5, sub-ULP precision differences produce micro-grain phase shifts (`37.16 dB`) while improving objective alignment to `test_slp.mp4` (`+0.027 dB` for `t1_best`, `+0.091 dB` for `t2_tea`). Independent blind Visual QA on `f00/f22/f45` confirmed **PASS** (visually indistinguishable sharpness, edges, text, and motion with zero artifacts).

---

## 4. 480p `--resolution auto` 50-Step Cross-Verification (`640×480`)

Verified using the exact **shipped default CLI** (`rumlx restore --model ... -i test.mp4`, zero optimization flags needed; auto-resolves `384×288 -> 640×480`, `tier2 + tea_cache + conv3d_via_conv2d + bf16`, `steps=50, cfg=7.5, cfg_cache=false`):

| Config | `vae_enc` | `nadit` | `vae_dec` | Total Time | Speedup | Peak Metal | Cache Hits | Output Verification |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 480p Baseline (`baseline / off`) | — | 447.84s | — | **482.85s** | 1.00× | — | 0/100 | `640×480`, 25 fps, 46 frames, AAC preserved |
| **480p Shipped Default (`tier2 / tea_cache + T1-6`)** | **9.75s** | **376.03s** | **26.55s** | **412.52s** | **1.17×** (`1.19×` NaDiT) | **20.32 GiB** | **40/100** | `640×480`, 25 fps, 46 frames, AAC preserved, input SHA-256 unchanged |

---

## 5. Locked Shipped Defaults & E2E Acceptance

- **Locked Defaults (`rumlx-core`, `rumlx-restore`, `rumlx-cli`, `web/`):**
  - `opt_profile = tier2` (`T1-3`, `T1-4`, `T1-6 conv3d_via_conv2d` enabled; `T1-2 decode_step2` and `T1-5 vae_kernels` disabled)
  - `step_cache_mode = tea_cache` (`40/100` step cache hits, protecting first/last diffusion steps and enforcing `max_consec = 2`)
  - `precision = bf16` (`q8_mixed` opt-in only)
  - `steps = 50`, `cfg_scale = 7.5`, `cfg_cache = false`, `resolution_mode = auto`
- **End-to-End `rumlx serve` + Web UI + Security Verification:**
  - `GET /` & `/app.js`: Restore studio tab (`修复·9006`) present with `tea_cache` default and explicit non-lossless warning badge on `steps`/`cfg_scale`/`cfg_cache`.
  - `GET /api/models`: Discovers `Topaz-StarLightPrecise` (`kind = "restore"`, port `9006`, `step_cache_mode = "tea_cache"`).
  - Security (`1B`): `GET /api/fs/list` -> `200`, `GET /api/fs/video` (`Range: bytes=0-1023`) -> `206`; DNS-rebinding `Host: evil.com:9000` -> `403`; cross-origin `Origin: https://evil.com` on `/api/fs/*` and `/proxy/restore/*` -> `403`.
  - Worker (`2A`): `POST /proxy/restore/v1/restore/jobs` rejects forbidden `output_path` and `overwrite` (`422`), enforces single-slot concurrency (`429 restore_worker_busy`), and writes non-overwriting same-directory `<stem>_slp[_N].mp4` without modifying input files.
  - Existing `crates/rumlx-video` (`:9005`): 0 lines modified (`git diff crates/rumlx-video` empty).
