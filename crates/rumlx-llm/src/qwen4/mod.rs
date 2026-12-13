//! Qwen4-MoE model architecture: Hyper-Connections, Gated DeltaNet, QSA Full Attention
//! and Lightning Indexer, Layer-1 PLE N-gram Embeddings, 1-Layer Hybrid MTP, optional
//! Vision Tower + 3D M-RoPE, and optional DFlash2 drafter.

pub mod dflash;
pub mod hc;
pub mod model;
pub mod mtp;
pub mod ple;
pub mod qsa;
pub mod vision;
