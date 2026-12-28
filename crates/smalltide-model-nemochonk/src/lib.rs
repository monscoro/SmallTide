//! Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) model implementation for SmallTide:
//! - 72-sublayer (`hybrid_layer_pattern`) -> 40-fused-block Wide Residual + GDP + NoPE Sparse MQA (DSA)
//! - 28 trunk + 1 MTP Latent Shortcut MoE layers (`512` MXFP4 experts/layer, `top_k = 10`, `768 -> 4096 -> 768`)
//! - 3-Tier TideLM Adaptive Expert Paging, Mapped Doorbell 768-dim CPU overlap, Elastic Paged KV+IK,
//!   Built-in 1-Layer MTP (`depth = 1..3`), Multi-Lane Concurrency, and OS VRAM-Pressure Resistance.

pub mod config;
pub mod engine;
pub mod forward;
pub mod mtp;
pub mod packer;
pub mod state;
pub mod suffix_spec;
pub mod vision;
pub mod weights;

pub use config::{is_nemochonk_model_dir, NemoChonkConfig};
pub use engine::{NemoChonkEngine, NemoChonkEngineConfig, NC_STOP_EOS};
pub use packer::{pack_nemochonk_model, NemoChonkPackStats, NEMOCHONK_STIDE_FILENAME};
pub use state::{NemoChonkImageSpan, NemoChonkKvSnapshot, NemoChonkPrefixCheckpoint};
pub use vision::{NemoChonkVisionEncodeStats, NemoChonkVisionTower};
pub use weights::DensePrecision;
