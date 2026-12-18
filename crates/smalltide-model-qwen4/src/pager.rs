//! Qwen4-35B-A3B bindings onto the shared 3-Tier TideLM Expert Pager (`smalltide_tide::moe_pager`).

use crate::config::Qwen4Config;
use smalltide_core::{ComputeBackend, DType, Result, Stream};
use smalltide_tide::cpu_moe::DoorbellGeometry;
use smalltide_tide::moe_pager::MoePagerGeometry;
use std::path::Path;
use std::sync::Arc;

pub use smalltide_tide::moe_pager::{
    ExpertTier, MappedRingState, StagedRescues, StideExpertDatabase as Qwen4ExpertDatabase,
    TideBulkRebalanceReport as Qwen4BulkRebalanceReport, TideExpertPager as Qwen4TidePager,
    TidePagerConfig as Qwen4TidePagerConfig, TidePagerStats as Qwen4PagerStats,
    TideRescueMode as Qwen4RescueMode, MAPPED_FINAL_BYTES, MAPPED_FINAL_READY_OFF,
    MAPPED_LAYER_STRIDE, MAPPED_READY_OFF, MAPPED_RING_STEPS, MISSING_SLOT,
};

pub fn qwen4_pager_geometry(cfg: &Qwen4Config, expert_dtype: DType) -> MoePagerGeometry {
    MoePagerGeometry {
        num_layers: cfg.num_hidden_layers,
        num_experts: cfg.num_experts,
        top_k: cfg.num_experts_per_tok,
        expert_in_dim: cfg.hidden_size,
        expert_inter_dim: cfg.moe_intermediate_size,
        layout: crate::packer::qwen4_slab_layout(cfg, expert_dtype),
        doorbell_geom: DoorbellGeometry::qwen4(),
        seed_priors_path: "profiles/qwen4-35b-a3b-priors.json",
        log_tag: "qwen4-tide",
    }
}

pub fn init_qwen4_pager<B: ComputeBackend>(
    backend: Arc<B>,
    cfg: &Qwen4Config,
    stide_path: &Path,
    expert_dtype: DType,
    pager_cfg: &Qwen4TidePagerConfig,
    copy_stream: Stream,
) -> Result<Qwen4TidePager<B>> {
    Qwen4TidePager::initialize_with_geom(
        backend,
        qwen4_pager_geometry(cfg, expert_dtype),
        stide_path,
        expert_dtype,
        pager_cfg,
        copy_stream,
    )
}
