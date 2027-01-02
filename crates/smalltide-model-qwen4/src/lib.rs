//! Native Qwen4-35B-A3B (`Qwen4MoeForConditionalGeneration`) model graph for SmallTide:
//! - 40 text layers (30 Gated DeltaNet linear-attention + 10 Qwen Sparse Attention with KPool-4)
//! - 4-stream Hyper-Connections (`GatedResidual`: down/silu/up/sigmoid mix + 2*sigmoid inject)
//! - Layer-1 PLE (Per-Layer N-gram Embedding) stored 100% on NVMe (0 VRAM, configurable small RAM LRU)
//! - 40 sparse MoE layers (256 NVFP4 routed experts + 1 shared expert, top-8 softmax router)
//! - 3-tier TideLM Adaptive Expert Loading (`VRAM -> RAM -> NVMe`) tuned for 16 GB VRAM / 16 GB RAM
//!   cards (RX 9070 XT, RTX 5060 Ti / 5070 Ti) AND 100%-resident high-VRAM GPUs (RTX PRO 6000)
//! - Optional `DFlash2` block-diffusion speculative drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`)
//! - 100% backend-agnostic over `B: ComputeBackend` (runs on both CUDA and ROCm HIP!).

pub mod config;
pub mod cpu_moe;
pub mod dflash2;
pub mod dream_tap;
pub mod engine;
pub mod forward;
pub mod kv_pager;
pub mod mtp;
pub mod packer;
pub mod pager;
pub mod ple;
pub mod state;
pub mod suffix_spec;
pub mod vision;
pub mod weights;

pub use config::Qwen4Config;
pub use dflash2::{DFlash2KvSnapshot, Qwen4DFlash2Drafter, QWEN4_DFLASH_BLOCK};
pub use engine::{
    argmax_logits, sample_from_logits, sample_from_logits_penalized,
    verify_speculative_window_with_phase, BatchDecodeReq, PhaseTempConfig, Qwen4Engine,
    Qwen4EngineConfig, Qwen4SpecStats, Qwen4VramPressureStats,
};
pub use kv_pager::{Qwen4KvPagesSnapshot, Qwen4KvPool, QWEN4_KV_PAGE_POS};
pub use mtp::Qwen4MtpDrafter;
pub use packer::{pack_qwen4_model, Qwen4PackStats};
pub use pager::{
    ExpertTier, Qwen4BulkRebalanceReport, Qwen4ExpertDatabase, Qwen4PagerStats, Qwen4RescueMode,
    Qwen4TidePager, Qwen4TidePagerConfig,
};
pub use ple::{PleNgramMeta, PleNgramStore};
pub use state::{
    Qwen4GdnLayerState, Qwen4KvSnapshot, Qwen4PleState, Qwen4PrefixCheckpoint, Qwen4QsaLayerState,
    Qwen4Scratch, Qwen4SeqState, Qwen4VerifyScratch,
};
pub use suffix_spec::{LaneSuffixIndex, NumericTokenMap};
pub use vision::{
    build_mrope_chunk, Qwen4ImageSpan, Qwen4VisionEncodeStats, Qwen4VisionTower, QWEN4_IMAGE_PAD,
    QWEN4_VIDEO_PAD, QWEN4_VISION_END, QWEN4_VISION_START,
};
pub use weights::{DensePrecision, Qwen4DenseWeights, Qwen4LayerWeights, Qwen4LinearWeight};
