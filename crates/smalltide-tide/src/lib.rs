//! 3-Tier TideLM Cache (VRAM <-> RAM <-> NVMe) and 4-mode adaptive expert scheduler:
//! 1. Pre-prefill warm-up (Loop-Core priority + persisted `TidePriors`)
//! 2. Prefill -> Decode boundary tide rebalance
//! 3. Paced async background promotion (Stage 1 RAM->VRAM + Stage 2 background `Stage2IoWorker`)
//! 4. Configurable sync rescue (Exact / Threshold / Disabled) with transient Scratch Rescue Ring.

pub mod batch;
pub mod cache;
pub mod cpu_moe;
pub mod expert_map;
pub mod fp8_kv_pool;
pub mod io_worker;
pub mod moe_pager;
pub mod paged_kv;
pub mod priors;
pub mod runtime;
pub mod sampling;
pub mod scheduler;
pub mod vram_pressure;

pub use batch::{BatchTokenItem, ContinuousBatchScheduler, SeqStatus, SequenceRequest, StepBatch};
pub use cache::{ExpertClass, ExpertResidency, TideCache, TransferOp};
pub use cpu_moe::{CpuExpertJob, CpuMoePool, CpuSimdTier, DoorbellCoordinator, DoorbellGeometry, Q8Row16};
pub use fp8_kv_pool::{
    bf16_kv_bytes_per_page, d2h_via_pinned, fp8_kv_bytes_per_page, h2d_via_pinned,
    Fp8KvPagesSnapshot, Fp8KvPool, FP8_KV_PAGE_POS,
};
pub use io_worker::{CompletedDiskRead, Stage2IoWorker};
pub use moe_pager::{
    ExpertTier, MappedRingState, MoePagerGeometry, StagedRescues, StideExpertDatabase,
    TideBulkRebalanceReport, TideExpertPager, TidePagerConfig, TidePagerStats, TideRescueMode,
    MISSING_SLOT,
};
pub use paged_kv::{PagedKvManager, PhysicalPageId, KV_PAGE_TOKENS};
pub use priors::TidePriors;
pub use runtime::{TideExecutor, DEFAULT_SCRATCH_RING_SLOTS};
pub use sampling::{
    argmax_logits, finalize_scaled_probs, finalize_scaled_probs_min_p, next_uniform_f32,
    resolve_kv_pool_tokens, sample_from_logits, sample_from_logits_min_p,
    sample_from_logits_penalized, sample_from_logits_penalized_min_p, sample_from_probs,
    truncated_target_probs, truncated_target_probs_min_p, verify_speculative_window_with_phase,
    BatchDecodeReq, PhaseTempConfig, SpecStats,
};
pub use scheduler::{ActiveExpertSlot, LayerDispatchPlan, PriorsStore, TideScheduler};
pub use smalltide_core::{ExpertId, RescuePolicy, SlotIndex, TideConfig, TideTelemetry};
pub use vram_pressure::{
    VramPoolSnapshot, VramPressureAction, VramPressureController, VramPressureStats,
};
