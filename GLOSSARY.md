# rumlx

Pure-Rust local AI inference engine for Apple Silicon Macs, coordinating multi-modality model workers (language, image, video, speech, and video restoration) behind a unified control plane.

## Language

### Control Plane & Security

**Control Plane**:
The single local supervisor that discovers checkpoints, schedules worker processes within Apple Silicon memory limits, and routes requests to each **Modality Worker**.
_Avoid_: Coordinator service, API gateway, backend manager

**Modality Worker**:
An isolated OS process hosting one loaded model for a single inference modality (LLM, Image, Video, TTS, ASR, or Video Restore).
_Avoid_: Inference service, backend component, worker pod

**Worker Bootstrap**:
The unified startup lifecycle of a **Modality Worker**, responsible for host hardware probing and **Memory Budget** / Metal limit enforcement before inference begins.
_Avoid_: Startup boilerplate, init helper, worker prologue

**Loopback Guard**:
The security policy requiring local-only requests (such as filesystem browsing and video restoration) to originate from a loopback peer with matching loopback host, same-origin, and fetch-site headers.
_Avoid_: CORS filter, local middleware wrapper

**Model Factory**:
The modality-specific contract that recognizes a discovered checkpoint and computes its **Memory Budget** and runtime launch plan.
_Avoid_: Model builder, engine handler, budget helper

**Memory Budget**:
The estimated resident weights, Metal wired memory, runtime workspace, and hard RAM cap required to run a checkpoint safely on a specific Mac.
_Avoid_: RAM estimate, sizing metadata

**Architecture Defaults**:
The canonical baseline inference parameters for a recognized model architecture before hardware scaling or user overrides are applied.
_Avoid_: Fallback JSON, default config map

### Video Restoration

**Restore Backend**:
The execution contract invoked by the video restoration server to run a single restoration job and observe cooperative job cancellation.
_Avoid_: Restore service, pipeline wrapper

**Job Cancel State**:
The per-job cancellation handle that distinguishes cancelling an active restoration job from stale cancel requests targeting completed jobs.
_Avoid_: Cancel flag, abort token

**Restore Policy**:
The single validated set of restoration parameters and optimization selections resolved once per job before any media decoding or diffusion begins.
_Avoid_: Job params copy, env override bag, config wrapper

**Rolling Temporal Blender**:
The streaming temporal accumulator that overlaps, cosine-weights, and evicts restored frame chunks across sliding windows.
_Avoid_: Inline chunk blend, overlap loop

### Language Model Inference

**Decode Scheduler**:
The continuous batching loop that orchestrates prefill, single-token decode, speculative verification, and request fairness across active **Language Model** instances.
_Avoid_: Inference loop, batching service

**Speculative Round**:
A single-request cycle inside the **Decode Scheduler** that gates prompt-copy proposals, verifies candidate tokens against the target model, rolls back rejected cache positions, and adapts draft depth.
_Avoid_: Spec loop, verify helper, draft runner

**Family Descriptor**:
The single registration entry describing a **Language Model** architecture's geometry defaults, capability hooks, and checkpoint loader.
_Avoid_: Arch switch, model registry helper

**Prefix Snapshot**:
A reusable capture of cached attention or recurrent state for a prompt prefix that can be restored into a subsequent request.
_Avoid_: KV dump, cache state blob

### Metal & MLX Execution

**Kernel Catalog**:
The single public catalog of custom Metal/MLX compute kernels exposed to inference engines, hiding low-level FFI dispatch and dispatch telemetry.
_Avoid_: Primitive wrapper layer, Metal API

### Speech & Audio

**Audio Ingestion**:
The bounded audio decoding, resampling, and spectral filterbank preparation contract that feeds speech recognition and synthesis models.
_Avoid_: Audio decode helper, mel wrapper
