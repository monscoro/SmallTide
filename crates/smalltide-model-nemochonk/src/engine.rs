//! Complete end-to-end Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) inference engine:
//! - 3-Tier TideLM MXFP4 Adaptive Expert Paging (`VRAM -> Pinned/Pageable RAM -> NVMe Direct I/O`)
//!   with self-warming NVMe -> Tier-1 RAM LRU admission & Mapped Doorbell 768-dim CPU overlap
//! - Elastic Paged FP8 KV + FP16 DSA Indexer Pool (`6.82 KiB/token` across all 9 DSA layers)
//! - Built-in 1-Layer Multi-Token Prediction (`mtp_layers.0`, `depth = 0..=3`) lossless Leviathan
//!   speculative decoding (greedy fused `qwen4_lmhead_argmax` + phase-aware `min_p` stochastic)
//! - True `c=2..8` hardware-batched multi-lane concurrent decode + Host-RAM prefix/KV snapshots
//! - Live OS VRAM-pressure hysteresis (`DXGI` on Windows WDDM / `amdgpu` sysfs on Linux)

use crate::config::{NemoChonkConfig, NemoChonkDsaSharing};
use crate::forward::{
    nc_batch_short_prefill_enabled, nemochonk_commit_or_rollback_verify_batch,
    nemochonk_commit_or_rollback_verify_with_mtp_copy, nemochonk_commit_tree_verify,
    nemochonk_forward_decode_batch, nemochonk_forward_prefill_short_batch, nemochonk_forward_rows,
    nemochonk_forward_rows_preloaded_emb, nemochonk_forward_super_chunk,
    nemochonk_forward_tree_verify, nemochonk_forward_verify_batch,
    nemochonk_forward_verify_batch_preloaded_emb, SuperPrefillWorkspace,
    NC_SHORT_PREFILL_MAX_LANE_ROWS, NC_SHORT_PREFILL_MAX_TOTAL_ROWS,
};
use crate::mtp::{
    batch_draft_id_slot, mtp_confidence, nemochonk_mtp_draft_batch,
    nemochonk_mtp_draft_batch_greedy_zero_sync, nemochonk_mtp_draft_greedy,
    nemochonk_mtp_draft_greedy_zero_sync, nemochonk_mtp_draft_sampled,
    nemochonk_mtp_draft_sampled_zero_sync, nemochonk_mtp_draft_tree_greedy_zero_sync,
    nemochonk_mtp_kv_sync_rows, resolve_mtp_draft_vocab, NC_BATCH_DRAFT_IDS_WORDS,
};
use crate::packer::NEMOCHONK_STIDE_FILENAME;
use crate::state::{
    build_two_branch_tree_mask, NemoChonkIkPool, NemoChonkKvSnapshot, NemoChonkPrefixCheckpoint,
    NemoChonkScratch, NemoChonkSeqState, NemoChonkVerifyScratch, NC_BATCH_MAX_LANES,
    NC_BATCH_SPEC_MAX_ROWS, NC_BATCH_VERIFY_LANE_ROWS, NC_VERIFY_MAX_ROWS,
};
use crate::weights::{DensePrecision, LmHeadQ4Cert, NemoChonkDenseWeights, NemoChonkLinearWeight};
use smalltide_core::{ComputeBackend, DType, QueueKind, Result, SmallTideError, Stream};
use smalltide_io::stide_pack::ExpertSlabLayout;
use smalltide_tide::cpu_moe::DoorbellGeometry;
use smalltide_tide::expert_map::ExpertMap;
use smalltide_tide::fp8_kv_pool::{Fp8KvPool, FP8_KV_PAGE_POS};
use smalltide_tide::moe_pager::{
    MoePagerGeometry, TideBulkRebalanceReport, TideExpertPager, TidePagerConfig,
};
use smalltide_tide::sampling::{
    argmax_logits, finalize_scaled_probs_min_p, sample_from_logits_min_p,
    sample_from_logits_penalized_min_p, sample_from_probs, truncated_target_probs_min_p,
    verify_speculative_window_with_phase, BatchDecodeReq, PhaseTempConfig, SpecStats,
};
use smalltide_tide::vram_pressure::{
    VramPoolSnapshot, VramPressureAction, VramPressureController, VramPressureStats,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Mistral v15 stop token IDs (`</s> = 2`).
pub const NC_STOP_EOS: u32 = 2;

#[derive(Debug, Clone)]
pub struct NemoChonkEngineConfig {
    pub max_seq: usize,
    /// Shared paged KV pool capacity in tokens (`0` = `max_seq`).
    pub kv_pool_tokens: usize,
    /// Enable zero-spike Elastic KV expansion between `kv_pool_tokens` and `max_seq * num_lanes`.
    pub kv_elastic: bool,
    pub prefill_chunk: usize,
    pub num_lanes: usize,
    pub dense_precision: DensePrecision,
    /// Built-in MTP speculative draft depth (`0` = disabled, `1..=3` = active; default `3`).
    pub mtp_depth: usize,
    pub pager: TidePagerConfig,
}

impl Default for NemoChonkEngineConfig {
    fn default() -> Self {
        Self {
            max_seq: 32768,
            kv_pool_tokens: 0,
            kv_elastic: false,
            prefill_chunk: 512,
            num_lanes: 1,
            dense_precision: DensePrecision::Fp8,
            mtp_depth: 3,
            pager: TidePagerConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ElasticKvConfig {
    init_pages: usize,
    max_pages: usize,
    max_pool_slots: usize,
    vram_headroom_bytes: usize,
}

/// Env gate for 0-ULP lossless CPU Structural Template Suffix drafter
/// (`SMALLTIDE_SUFFIX_TEMPLATE`, default ON = `1`; set `0|false|off|no` to disable).
#[inline]
pub fn suffix_template_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SMALLTIDE_SUFFIX_TEMPLATE")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
            .unwrap_or(true)
    })
}

/// Env gate for 0-ULP lossless CPU Suffix Big-Jump speculative decoding (`SMALLTIDE_SUFFIX_SPEC`,
/// default ON = `1` for greedy `C=1` decode; set `0|false|off|no` to disable).
#[inline]
pub fn suffix_spec_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SMALLTIDE_SUFFIX_SPEC")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
            .unwrap_or(true)
    })
}

/// Minimum n-gram key length for CPU suffix lookup (`SMALLTIDE_SUFFIX_MIN_KEY`, default `6`, clamped `3..=6`).
#[inline]
pub fn suffix_min_key() -> usize {
    static MIN_KEY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_KEY.get_or_init(|| {
        std::env::var("SMALLTIDE_SUFFIX_MIN_KEY")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(6)
            .clamp(crate::suffix_spec::SUFFIX_MIN_KEY_LIMIT, crate::suffix_spec::SUFFIX_MAX_KEY)
    })
}

/// Maximum continuation draft length for exact n-gram suffix jumps (`SMALLTIDE_SUFFIX_EXACT_MAX_DRAFT`,
/// default `15`, keeping unconfirmed exact n-gram jumps inside the fast `rows <= 16` decode verify path
/// while confirmed structural templates still jump up to `suffix_max_draft()` = `143`).
#[inline]
pub fn suffix_exact_max_draft() -> usize {
    static EXACT_MAX: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *EXACT_MAX.get_or_init(|| {
        std::env::var("SMALLTIDE_SUFFIX_EXACT_MAX_DRAFT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(15)
            .clamp(1, NC_VERIFY_MAX_ROWS - 1)
    })
}

/// Minimum continuation draft length required to trigger a CPU suffix big-jump
/// (`SMALLTIDE_SUFFIX_MIN_DRAFT`, default `4`, clamped `1..=15`).
#[inline]
pub fn suffix_min_draft() -> usize {
    static MIN_DRAFT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MIN_DRAFT.get_or_init(|| {
        std::env::var("SMALLTIDE_SUFFIX_MIN_DRAFT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, NC_VERIFY_MAX_ROWS - 1)
    })
}

/// Maximum continuation draft length for a CPU suffix big-jump
/// (`SMALLTIDE_SUFFIX_MAX_DRAFT`, default `15`, clamped `1..=15`).
#[inline]
pub fn suffix_max_draft() -> usize {
    static MAX_DRAFT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_DRAFT.get_or_init(|| {
        std::env::var("SMALLTIDE_SUFFIX_MAX_DRAFT")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(NC_VERIFY_MAX_ROWS - 1)
            .clamp(1, NC_VERIFY_MAX_ROWS - 1)
    })
}

/// Minimum suffix jump length still allowed when MTP accept EMA is high (`>= threshold`),
/// since accepting 8..15 tokens in a single `m <= 16` verify pass beats even `depth = 5` MTP.
pub const NC_SUFFIX_LONG_JUMP_MIN_DRAFT: usize = 8;

/// Default initial per-lane EMA of accepted MTP drafts (`0..=eff_mtp_depth`).
pub const MTP_ACCEPT_EMA_INIT: f32 = 1.5;

/// Env gate for adaptive per-lane `MTP_DEPTH` (`3 ↔ 5`, `SMALLTIDE_MTP_ADAPTIVE_DEPTH`, default OFF = `0`
/// so `MTP_DEPTH=3` stays fixed without over-drafting into low-accept depth 4-5 on C4/structured; set `=1` to enable).
#[inline]
pub fn adaptive_mtp_depth_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SMALLTIDE_MTP_ADAPTIVE_DEPTH")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
            .unwrap_or(false)
    })
}

/// Maximum adaptive per-lane MTP draft depth (`SMALLTIDE_MTP_MAX_ADAPTIVE_DEPTH`, default `5`,
/// clamped to `base_depth..=NC_VERIFY_MAX_ROWS - 1`).
#[inline]
pub fn mtp_max_adaptive_depth() -> usize {
    static MAX_D: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_D.get_or_init(|| {
        std::env::var("SMALLTIDE_MTP_MAX_ADAPTIVE_DEPTH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(5)
            .clamp(1, NC_VERIFY_MAX_ROWS - 1)
    })
}

/// Hysteresis thresholds for adaptive per-lane `MTP_DEPTH` (`3 ↔ 5`).
pub const MTP_ADAPTIVE_UP_EMA: f32 = 2.35;
pub const MTP_ADAPTIVE_DOWN_EMA: f32 = 2.15;

/// Selects the per-lane effective MTP draft depth (`base_depth` ↔ `max_adaptive_depth`) using
/// hysteresis on `mtp_ema` so only 2 distinct verify shapes (`m = 1 + base` and `m = 1 + max`)
/// ever exist per lane (protecting `AutoGraph` from shape flapping).
#[inline]
pub fn select_adaptive_mtp_depth(
    base_depth: usize,
    max_adaptive_depth: usize,
    prev_eff_depth: usize,
    mtp_ema: f32,
) -> usize {
    let max_d = max_adaptive_depth.min(NC_VERIFY_MAX_ROWS - 1).max(base_depth);
    if base_depth < 3 || max_d <= base_depth {
        return base_depth;
    }
    if prev_eff_depth > base_depth {
        if mtp_ema <= MTP_ADAPTIVE_DOWN_EMA {
            base_depth
        } else {
            max_d
        }
    } else if mtp_ema >= MTP_ADAPTIVE_UP_EMA {
        max_d
    } else {
        base_depth
    }
}

/// Env gate for adaptive MTP-accept threshold above which short CPU suffix jumps (`4..=7`) are skipped
/// (`SMALLTIDE_SUFFIX_MTP_EMA_SKIP`, default `2.20`). Long suffix jumps (`k >= 8`) remain eligible
/// because accepting 8..15 tokens in one `m <= 16` pass beats even `depth = 5` MTP.
#[inline]
pub fn suffix_mtp_ema_skip_threshold() -> f32 {
    static THRESH: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *THRESH.get_or_init(|| {
        std::env::var("SMALLTIDE_SUFFIX_MTP_EMA_SKIP")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(2.20)
    })
}

/// Updates the per-lane EMA of accepted MTP draft tokens (`0..=eff_mtp_depth`).
#[inline]
pub fn update_mtp_accept_ema(prev_ema: f32, accepted_drafts: usize) -> f32 {
    0.70 * prev_ema + 0.30 * (accepted_drafts as f32)
}

/// Returns the effective minimum suffix draft length given the lane's recent MTP accept EMA:
/// - `ema < threshold`: returns `Some(base_min_draft)` (preserving the `prose` `+27%` win).
/// - `ema >= threshold`: returns `Some(base_min_draft.max(8))` (skips short `k = 4..7` jumps that
///   regress `structured`, while keeping `k = 8..15` big-jumps that beat even `depth = 5` MTP).
#[inline]
pub fn effective_suffix_min_draft(
    base_min_draft: usize,
    mtp_ema: f32,
    threshold: f32,
) -> Option<usize> {
    if mtp_ema >= threshold {
        Some(base_min_draft.max(NC_SUFFIX_LONG_JUMP_MIN_DRAFT))
    } else {
        Some(base_min_draft)
    }
}

/// Env gate for batched MTP speculative decoding (`SMALLTIDE_BATCH_MTP`, default ON = `1`
/// when `num_lanes > 1 && mtp_depth > 0 && pager.all_resident`; set `=0` for A/B).
#[inline]
pub fn batch_mtp_env_enabled() -> bool {
    std::env::var("SMALLTIDE_BATCH_MTP")
        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
        .unwrap_or(true)
}

/// Optional draft-depth overrides for `C=2` (`SMALLTIDE_BATCH_MTP_C2_DEPTH`, default `1` in FP8 /
/// `2` in Strict BF16), `C=4` (`SMALLTIDE_BATCH_MTP_C4_DEPTH`, default `1` in Strict BF16 / `2` in FP8),
/// and `C=8` (`SMALLTIDE_BATCH_MTP_C8_DEPTH`, default `1`) A/B tuning.
#[inline]
pub fn select_batch_mtp_depth_with_c2(
    batch_len: usize,
    mtp_depth: usize,
    c2_cap: usize,
    c4_cap: usize,
    c8_cap: usize,
) -> usize {
    if !(2..=8).contains(&batch_len) || mtp_depth == 0 {
        return 0;
    }
    let max_fit = (NC_BATCH_SPEC_MAX_ROWS / batch_len)
        .saturating_sub(1)
        .min(NC_BATCH_VERIFY_LANE_ROWS.saturating_sub(1));
    let cap = match batch_len {
        2 => c2_cap,
        3 => 2,
        4 => c4_cap,
        5..=7 => 1,
        8 => c8_cap,
        _ => 0,
    };
    mtp_depth.min(cap).min(max_fit)
}

#[inline]
pub fn select_batch_mtp_depth_with(
    batch_len: usize,
    mtp_depth: usize,
    c4_cap: usize,
    c8_cap: usize,
) -> usize {
    select_batch_mtp_depth_with_c2(batch_len, mtp_depth, 2, c4_cap, c8_cap)
}

/// Selects uniform draft depth for a batched MTP step (`C=2`: `min(mtp_depth, 2 if is_bf16 else 1)`,
/// `C=3`: `min(mtp_depth, 2)`, `C=4`: `min(mtp_depth, 1 if is_bf16 else 2)`,
/// `C=5..8`: `min(mtp_depth, 1)`, else `0`), honoring `SMALLTIDE_BATCH_MTP_C2_DEPTH`,
/// `SMALLTIDE_BATCH_MTP_C4_DEPTH`, and `SMALLTIDE_BATCH_MTP_C8_DEPTH` overrides while
/// keeping `batch_len * (depth + 1) <= 16`.
#[inline]
pub fn select_batch_mtp_depth(batch_len: usize, mtp_depth: usize, is_bf16: bool) -> usize {
    static C2_CAP_OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    static C4_CAP_OVERRIDE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    static C8_CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let c2_cap = C2_CAP_OVERRIDE
        .get_or_init(|| {
            std::env::var("SMALLTIDE_BATCH_MTP_C2_DEPTH")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
        })
        .unwrap_or(if is_bf16 { 2 } else { 1 });
    let c4_cap = C4_CAP_OVERRIDE
        .get_or_init(|| {
            std::env::var("SMALLTIDE_BATCH_MTP_C4_DEPTH")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
        })
        .unwrap_or(1);
    let c8_cap = *C8_CAP.get_or_init(|| {
        std::env::var("SMALLTIDE_BATCH_MTP_C8_DEPTH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1)
    });
    select_batch_mtp_depth_with_c2(batch_len, mtp_depth, c2_cap, c4_cap, c8_cap)
}

/// Exact greedy speculative verification acceptance helper.
/// Returns `(emitted_tokens, accepted_draft_count)` where `emitted_tokens.len() == 1 + accepted_draft_count`.
pub fn accept_greedy_drafts(drafts: &[u32], target_preds: &[u32]) -> (Vec<u32>, usize) {
    let n_draft = drafts.len();
    debug_assert!(target_preds.len() > n_draft);
    let mut accepted_drafts = 0usize;
    let mut emitted = Vec::with_capacity(n_draft + 1);
    for i in 0..n_draft {
        let pred = target_preds[i];
        emitted.push(pred);
        if pred == drafts[i] {
            accepted_drafts += 1;
        } else {
            break;
        }
    }
    if accepted_drafts == n_draft {
        emitted.push(target_preds[n_draft]);
    }
    (emitted, accepted_drafts)
}

/// Env gate for Wave 15B-2 lossless 0-ULP 2-branch beam Tree-MTP (`SMALLTIDE_NC_TREE_MTP`,
/// default OFF = `0`; set `1|true|on|yes` to enable).
#[inline]
pub fn tree_mtp_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SMALLTIDE_NC_TREE_MTP")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
            .unwrap_or(false)
    })
}

/// Configured `(k_a, k_b)` lengths for 2-branch Tree-MTP (`SMALLTIDE_TREE_MTP_KA` default `4`,
/// `SMALLTIDE_TREE_MTP_KB` default `3`), clamped so `k_a >= 2`, `k_b >= 1`, `1 + k_a + k_b <= 8`.
#[inline]
pub fn tree_mtp_ka_kb() -> (usize, usize) {
    static SHAPE: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *SHAPE.get_or_init(|| {
        let raw_a = std::env::var("SMALLTIDE_TREE_MTP_KA")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(4);
        let raw_b = std::env::var("SMALLTIDE_TREE_MTP_KB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(3);
        let k_a = raw_a.clamp(2, 6);
        let k_b = raw_b.clamp(1, 7 - k_a);
        (k_a, k_b)
    })
}

/// EMA threshold above which high-predictability lanes stay on linear adaptive `depth = 5`
/// (`SMALLTIDE_TREE_MTP_LINEAR_EMA`, default `2.55`).
#[inline]
pub fn tree_mtp_linear_ema_threshold() -> f32 {
    static THRESH: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *THRESH.get_or_init(|| {
        std::env::var("SMALLTIDE_TREE_MTP_LINEAR_EMA")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(2.55)
    })
}

/// Exact 0-ULP 2-branch greedy tree verification acceptance helper.
/// Layout of `target_preds`: `[pred_a0, pred_A1..pred_A_kA, pred_B1..pred_B_kB]` (`branch_split = 1 + branch_a.len()`).
/// Returns `(emitted_tokens, win_branch [0=A, 1=B], accepted_drafts)`.
pub fn accept_greedy_tree_drafts(
    branch_a: &[u32],
    branch_b: &[u32],
    target_preds: &[u32],
) -> (Vec<u32>, usize, usize) {
    let k_a = branch_a.len();
    let k_b = branch_b.len();
    let branch_split = 1 + k_a;
    debug_assert!(target_preds.len() >= branch_split + k_b);

    if k_a > 0 && target_preds[0] == branch_a[0] {
        let mut emitted = Vec::with_capacity(k_a + 1);
        let mut acc = 0usize;
        for i in 0..k_a {
            let pred = target_preds[i];
            emitted.push(pred);
            if pred == branch_a[i] {
                acc += 1;
            } else {
                break;
            }
        }
        if acc == k_a {
            emitted.push(target_preds[acc]);
        }
        (emitted, 0, acc)
    } else if k_b > 0 && target_preds[0] == branch_b[0] {
        let mut emitted = Vec::with_capacity(k_b + 1);
        emitted.push(target_preds[0]);
        let mut acc = 1usize;
        for j in 1..k_b {
            let pred = target_preds[branch_split + j - 1];
            emitted.push(pred);
            if pred == branch_b[j] {
                acc += 1;
            } else {
                break;
            }
        }
        if acc == k_b {
            emitted.push(target_preds[branch_split + acc - 1]);
        }
        (emitted, 1, acc)
    } else {
        (vec![target_preds[0]], 0, 0)
    }
}

pub struct NemoChonkEngine<B: ComputeBackend> {
    pub backend: Arc<B>,
    pub model_dir: PathBuf,
    pub cfg: NemoChonkConfig,
    pub weights: NemoChonkDenseWeights<B>,
    pub pager: TideExpertPager<B>,
    pub kv_pool: Fp8KvPool<B>,
    pub ik_pool: NemoChonkIkPool<B>,
    pub lanes: Vec<NemoChonkSeqState<B>>,
    /// Per-lane verify/rollback snapshots (`max_verify_rows = 3`) for batched MTP (`C=2..8`).
    /// Empty when disabled, single-lane, non-resident, or allocation failed gracefully.
    pub batch_verify: Vec<NemoChonkVerifyScratch<B>>,
    pub sc: NemoChonkScratch<B>,
    pub prefill_chunk: usize,
    pub mtp_depth: usize,
    pub spec_stats: SpecStats,
    pub suffix_steps: u64,
    pub suffix_template_steps: u64,
    pub suffix_drafted: u64,
    pub suffix_accepted: u64,
    pub tree_steps: u64,
    pub tree_branch_b_wins: u64,
    pub tree_accepted: u64,
    /// Optional vocabulary integer map for structural template suffix extrapolation.
    numeric_token_map: Option<Arc<crate::suffix_spec::NumericTokenMap>>,
    /// Per-lane EMA of accepted MTP drafts (`0..=eff_mtp_depth`), used by the adaptive `suffix_spec`
    /// and adaptive `MTP_DEPTH` (`3 ↔ 5`) gates.
    recent_mtp_accept_ema: Vec<f32>,
    /// Per-lane adaptive effective MTP draft depth (`base_depth` ↔ `max_adaptive_depth`).
    lane_mtp_depth: Vec<usize>,
    /// Per-lane cooldown steps after a low-yield suffix jump (`accepted_drafts < 4`) so MTP runs
    /// and updates `recent_mtp_accept_ema` instead of repeatedly firing on structural mismatches.
    suffix_cooldown: Vec<u8>,
    /// Short per-lane cooldown steps after a low-yield structural template jump (`accepted_drafts < 3`).
    suffix_template_cooldown: Vec<u8>,
    pub compute_stream: Stream,
    pub copy_stream: Stream,
    elastic_kv: Option<ElasticKvConfig>,
    vram_pressure: VramPressureController,
    fused_lmhead_supported: bool,
    lm_head_q4_cert: Option<LmHeadQ4Cert<B>>,
    /// Test-only override for `tree_mtp_enabled()` so unit tests exercise Tree-MTP even when
    /// the production default (`SMALLTIDE_NC_TREE_MTP`) is OFF.
    force_tree_mtp: Option<bool>,
}

impl<B: ComputeBackend> NemoChonkEngine<B> {
    pub fn load(
        backend: Arc<B>,
        model_dir: &Path,
        ecfg: NemoChonkEngineConfig,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let cfg = NemoChonkConfig::from_model_dir(model_dir)?;
        let stide_path = model_dir.join(NEMOCHONK_STIDE_FILENAME);
        if !stide_path.exists() {
            return Err(SmallTideError::InvalidModel(format!(
                "missing packed MXFP4 experts file '{}' — run `smalltide pack-nemochonk --model-dir \"{}\"` first",
                stide_path.display(),
                model_dir.display()
            )));
        }

        let compute_stream = backend.create_stream(QueueKind::Compute)?;
        let copy_stream = backend.create_stream(QueueKind::AsyncCopyH2D)?;

        // 1. Load dense projections + Wide Residual coefficients + optional MTP dense weights first
        // so `free_vram` reflects exact remaining capacity before sizing `TideExpertPager`!
        let load_mtp = cfg.has_mtp && ecfg.mtp_depth > 0;
        let mut weights = NemoChonkDenseWeights::load(
            Arc::clone(&backend),
            &cfg,
            model_dir,
            ecfg.dense_precision,
            load_mtp,
            compute_stream,
        )?;

        // 2. Allocate shared paged FP8 KV pool + FP16 DSA Indexer pool (`8` trunk + `1` MTP = `9` layers).
        let num_lanes = ecfg.num_lanes.clamp(1, 8);
        let max_seq = ecfg.max_seq.max(512);
        let total_dsa = cfg.total_dsa_layers();
        let init_kv_tokens = if ecfg.kv_pool_tokens > 0 {
            ecfg.kv_pool_tokens.max(512)
        } else {
            max_seq
        };
        let bf16_kv = std::env::var("SMALLTIDE_NC_KV_BF16")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
            .unwrap_or(false)
            && backend.supports_nemochonk_kv_bf16();
        let mut kv_pool = Fp8KvPool::allocate_with_mode(
            Arc::clone(&backend),
            total_dsa,
            cfg.n_kv_heads,
            cfg.head_dim,
            init_kv_tokens,
            bf16_kv,
        )?;
        let mut fp8_ik = std::env::var("SMALLTIDE_NC_FP8_IK")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
            && backend.supports_nemochonk_fp8_ik();
        if bf16_kv && fp8_ik {
            eprintln!("[nemochonk-engine] SMALLTIDE_NC_KV_BF16=1 requires FP16 ik_cache; forcing ik_dtype=fp16");
            fp8_ik = false;
        }
        let ik_pool = NemoChonkIkPool::allocate(
            Arc::clone(&backend),
            total_dsa,
            cfg.dsa_head_dim,
            kv_pool.total_pages,
            fp8_ik,
        )?;

        // 3. Allocate per-lane GDP recurrent/conv state (`30.2 MiB`/lane) + shared activation scratch.
        let mut lanes = Vec::with_capacity(num_lanes);
        let mut lanes_vram = 0usize;
        for _ in 0..num_lanes {
            let l = NemoChonkSeqState::allocate(Arc::clone(&backend), &cfg, max_seq)?;
            lanes_vram += l.vram_bytes;
            lanes.push(l);
        }

        let mtp_depth = if cfg.has_mtp && weights.mtp.is_some() {
            ecfg.mtp_depth.min(NC_VERIFY_MAX_ROWS - 1)
        } else {
            0
        };
        let mut max_rows = ecfg.prefill_chunk.max(16);
        // On DGX Spark GB10 unified-memory systems (`total_vram >= 100 GiB`, free >= 60 GiB),
        // default to `max_rows = 8192` when `SMALLTIDE_PREFILL_CHUNK` is unset so long prompts
        // avoid re-streaming ~48 GB of MXFP4 experts from LPDDR5X DRAM every 1024 tokens.
        if std::env::var_os("SMALLTIDE_PREFILL_CHUNK").is_none() && max_rows < 16384 {
            if let Ok(info) = backend.device_info() {
                let name = info.device_name.to_ascii_lowercase();
                let is_gb10 = name.contains("gb10") || name.contains("dgx spark");
                let free_bytes = backend
                    .resident_vram_info()
                    .map(|(used, cap)| cap.saturating_sub(used) as usize)
                    .unwrap_or(info.free_vram_bytes);
                if is_gb10
                    && info.total_vram_bytes >= (100usize << 30)
                    && free_bytes >= (60usize << 30)
                {
                    eprintln!(
                        "[nemochonk-engine] GB10 unified RAM detected ({:.1} GiB free); raising default prefill_chunk {max_rows} -> 16384",
                        free_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                    );
                    max_rows = 16384;
                } else if backend.is_wide_discrete_gpu()
                    && max_rows < 4096
                    && info.total_vram_bytes >= (80usize << 30)
                    && free_bytes >= (24usize << 30)
                {
                    eprintln!(
                        "[nemochonk-engine] Wide high-VRAM GPU detected ({:.1} GiB free); raising default prefill_chunk {max_rows} -> 4096",
                        free_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                    );
                    max_rows = 4096;
                }
            }
        }
        let sc = NemoChonkScratch::allocate(
            Arc::clone(&backend),
            &cfg,
            max_rows,
            max_seq,
            mtp_depth > 0,
        )?;
        for l in &mut lanes {
            l.reset(&cfg, &mut kv_pool, compute_stream)?;
        }
        backend.sync_stream(compute_stream)?;

        // 4. Initialize 3-Tier MXFP4 TideExpertPager across `29 x 512 = 14,848` experts (`46.30 GiB`).
        let geom = MoePagerGeometry {
            num_layers: cfg.total_packed_moe_layers(),
            num_experts: cfg.num_experts,
            top_k: cfg.num_experts_per_tok,
            expert_in_dim: cfg.moe_latent_dim,
            expert_inter_dim: cfg.moe_intermediate_size,
            layout: ExpertSlabLayout::for_mxfp4_two_mat(
                cfg.moe_latent_dim,
                cfg.moe_intermediate_size,
            ),
            doorbell_geom: DoorbellGeometry::nemochonk(),
            seed_priors_path: "profiles/nemochonk-nano-priors.json",
            log_tag: "nemochonk-tide",
        };
        let pager = TideExpertPager::initialize_with_geom(
            Arc::clone(&backend),
            geom,
            &stide_path,
            DType::MXFP4,
            &ecfg.pager,
            copy_stream,
        )?;

        let mut bv_vram = 0usize;
        let batch_verify = if num_lanes > 1
            && mtp_depth > 0
            && pager.all_resident
            && batch_mtp_env_enabled()
        {
            let mut bv = Vec::with_capacity(num_lanes);
            let mut ok = true;
            for _ in 0..num_lanes {
                match NemoChonkVerifyScratch::allocate_with_rows(
                    Arc::clone(&backend),
                    &cfg,
                    NC_BATCH_VERIFY_LANE_ROWS,
                ) {
                    Ok(v) => {
                        bv_vram += v.vram_bytes;
                        bv.push(v);
                    }
                    Err(e) => {
                        eprintln!(
                            "[nemochonk-engine] batch_verify allocation skipped ({e}); falling back to non-speculative batched decode"
                        );
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                eprintln!(
                    "[nemochonk-engine] Batched MTP enabled (lanes={num_lanes}, lane_verify_rows={NC_BATCH_VERIFY_LANE_ROWS}, vram={:.0} MiB)",
                    bv_vram as f64 / (1024.0 * 1024.0),
                );
                bv
            } else {
                bv_vram = 0;
                Vec::new()
            }
        } else {
            Vec::new()
        };

        let init_pages = kv_pool.total_pages;
        let max_elastic_tokens = max_seq.saturating_mul(num_lanes).max(init_kv_tokens);
        let max_pages = max_elastic_tokens.div_ceil(FP8_KV_PAGE_POS).max(init_pages);
        let baseline_pool_slots = pager.vram_cap + pager.ring_cap;
        let elastic_kv = if ecfg.kv_elastic && max_pages > init_pages {
            Some(ElasticKvConfig {
                init_pages,
                max_pages,
                max_pool_slots: baseline_pool_slots,
                vram_headroom_bytes: ecfg.pager.vram_headroom_mb * 1024 * 1024,
            })
        } else {
            None
        };

        let (has_res_info, total_vram_bytes) = match (
            backend.resident_vram_info().is_some(),
            backend.device_info().ok(),
        ) {
            (ok, Some(info)) => (ok, info.total_vram_bytes),
            (ok, None) => (ok, 0),
        };
        let vram_pressure = VramPressureController::from_env(
            has_res_info,
            total_vram_bytes,
            baseline_pool_slots,
            pager.vram_cap,
            cfg.total_packed_moe_layers(),
        );

        // Probe whether `qwen4_lmhead_argmax` (`k_cols = 3072`) is supported on this backend.
        let fused_lmhead_supported = matches!(weights.lm_head, NemoChonkLinearWeight::Fp8 { k_cols, .. } if k_cols <= 4096 && k_cols % 16 == 0)
            && std::env::var("SMALLTIDE_FUSED_LMHEAD")
                .map(|v| !matches!(v.trim(), "0" | "false" | "off"))
                .unwrap_or(true);
        let lm_head_q4_cert = LmHeadQ4Cert::try_build(
            Arc::clone(&backend),
            &weights.lm_head,
            pager.all_resident,
            compute_stream,
        );
        weights.maybe_build_bf16_pico12(pager.all_resident, compute_stream);
        let q4_cert_vram = lm_head_q4_cert.as_ref().map_or(0, |c| c.vram_bytes);

        let total_vram_mib = (weights.vram_bytes
            + kv_pool.vram_bytes
            + ik_pool.vram_bytes
            + lanes_vram
            + bv_vram
            + sc.vram_bytes
            + q4_cert_vram
            + pager.vram_bytes) as f64
            / (1024.0 * 1024.0);
        eprintln!(
            "[nemochonk-engine] Ready in {:.2}s | total VRAM = {:.0} MiB (dense={:.0}, kv+ik={:.0}, lanes={}x{:.0}, batch_mtp={:.0}, scratch={:.0}, q4_cert={:.0}, experts={:.0}) | kv_dtype={} | ik_dtype={} | mtp_depth={} | fused_lmhead={} | lm_head_q4_cert={}",
            t0.elapsed().as_secs_f64(),
            total_vram_mib,
            weights.vram_bytes as f64 / (1024.0 * 1024.0),
            (kv_pool.vram_bytes + ik_pool.vram_bytes) as f64 / (1024.0 * 1024.0),
            num_lanes,
            (lanes_vram / num_lanes) as f64 / (1024.0 * 1024.0),
            bv_vram as f64 / (1024.0 * 1024.0),
            sc.vram_bytes as f64 / (1024.0 * 1024.0),
            q4_cert_vram as f64 / (1024.0 * 1024.0),
            pager.vram_bytes as f64 / (1024.0 * 1024.0),
            if kv_pool.bf16_mode { "bf16" } else { "fp8" },
            if ik_pool.fp8_mode { "fp8" } else { "fp16" },
            mtp_depth,
            fused_lmhead_supported,
            lm_head_q4_cert.is_some(),
        );

        Ok(Self {
            backend,
            model_dir: model_dir.to_path_buf(),
            cfg,
            weights,
            pager,
            kv_pool,
            ik_pool,
            lanes,
            batch_verify,
            sc,
            prefill_chunk: max_rows,
            mtp_depth,
            spec_stats: SpecStats::default(),
            suffix_steps: 0,
            suffix_template_steps: 0,
            suffix_drafted: 0,
            suffix_accepted: 0,
            tree_steps: 0,
            tree_branch_b_wins: 0,
            tree_accepted: 0,
            numeric_token_map: None,
            recent_mtp_accept_ema: vec![MTP_ACCEPT_EMA_INIT; num_lanes],
            lane_mtp_depth: vec![mtp_depth; num_lanes],
            suffix_cooldown: vec![0; num_lanes],
            suffix_template_cooldown: vec![0; num_lanes],
            compute_stream,
            copy_stream,
            elastic_kv,
            vram_pressure,
            fused_lmhead_supported,
            lm_head_q4_cert,
            force_tree_mtp: None,
        })
    }

    /// Initializes a **zero-file, low-DRAM synthetic Mistral 5 Nano engine** for GPU kernel &
    /// architecture benchmarking on 16 GB VRAM + 16 GB DRAM PCs (e.g. RX 9070 XT).
    /// Output tokens are meaningless, while every dense projection, GDP/DSA attention, Wide-Residual,
    /// MXFP4 MoE slab read, and LM-head executes at exact production shapes with 100% VRAM hit.
    pub fn load_synthetic(backend: Arc<B>, ecfg: NemoChonkEngineConfig) -> Result<Self> {
        let t0 = Instant::now();
        let cfg = NemoChonkConfig::nemochonk_nano_default();
        let compute_stream = backend.create_stream(QueueKind::Compute)?;
        let copy_stream = backend.create_stream(QueueKind::AsyncCopyH2D)?;

        let load_mtp = cfg.has_mtp && ecfg.mtp_depth > 0;
        let mut weights = NemoChonkDenseWeights::load_synthetic(
            Arc::clone(&backend),
            &cfg,
            ecfg.dense_precision,
            load_mtp,
            compute_stream,
        )?;

        let num_lanes = ecfg.num_lanes.clamp(1, 8);
        let max_seq = ecfg.max_seq.max(512);
        let total_dsa = cfg.total_dsa_layers();
        let init_kv_tokens = if ecfg.kv_pool_tokens > 0 {
            ecfg.kv_pool_tokens.max(512)
        } else {
            max_seq
        };
        let bf16_kv = std::env::var("SMALLTIDE_NC_KV_BF16")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
            .unwrap_or(false)
            && backend.supports_nemochonk_kv_bf16();
        let mut kv_pool = Fp8KvPool::allocate_with_mode(
            Arc::clone(&backend),
            total_dsa,
            cfg.n_kv_heads,
            cfg.head_dim,
            init_kv_tokens,
            bf16_kv,
        )?;
        let mut fp8_ik = std::env::var("SMALLTIDE_NC_FP8_IK")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
            && backend.supports_nemochonk_fp8_ik();
        if bf16_kv && fp8_ik {
            eprintln!("[nemochonk-engine] SMALLTIDE_NC_KV_BF16=1 requires FP16 ik_cache; forcing ik_dtype=fp16");
            fp8_ik = false;
        }
        let ik_pool = NemoChonkIkPool::allocate(
            Arc::clone(&backend),
            total_dsa,
            cfg.dsa_head_dim,
            kv_pool.total_pages,
            fp8_ik,
        )?;

        let mut lanes = Vec::with_capacity(num_lanes);
        let mut lanes_vram = 0usize;
        for _ in 0..num_lanes {
            let l = NemoChonkSeqState::allocate(Arc::clone(&backend), &cfg, max_seq)?;
            lanes_vram += l.vram_bytes;
            lanes.push(l);
        }

        let mtp_depth = if cfg.has_mtp && weights.mtp.is_some() {
            ecfg.mtp_depth.min(NC_VERIFY_MAX_ROWS - 1)
        } else {
            0
        };
        let mut max_rows = ecfg.prefill_chunk.max(16);
        // On DGX Spark GB10 unified-memory systems (`total_vram >= 100 GiB`, free >= 60 GiB),
        // default to `max_rows = 8192` when `SMALLTIDE_PREFILL_CHUNK` is unset so long prompts
        // avoid re-streaming ~48 GB of MXFP4 experts from LPDDR5X DRAM every 1024 tokens.
        if std::env::var_os("SMALLTIDE_PREFILL_CHUNK").is_none() && max_rows < 16384 {
            if let Ok(info) = backend.device_info() {
                let name = info.device_name.to_ascii_lowercase();
                let is_gb10 = name.contains("gb10") || name.contains("dgx spark");
                let free_bytes = backend
                    .resident_vram_info()
                    .map(|(used, cap)| cap.saturating_sub(used) as usize)
                    .unwrap_or(info.free_vram_bytes);
                if is_gb10
                    && info.total_vram_bytes >= (100usize << 30)
                    && free_bytes >= (60usize << 30)
                {
                    eprintln!(
                        "[nemochonk-engine] GB10 unified RAM detected ({:.1} GiB free); raising default prefill_chunk {max_rows} -> 16384",
                        free_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                    );
                    max_rows = 16384;
                } else if backend.is_wide_discrete_gpu()
                    && max_rows < 4096
                    && info.total_vram_bytes >= (80usize << 30)
                    && free_bytes >= (24usize << 30)
                {
                    eprintln!(
                        "[nemochonk-engine] Wide high-VRAM GPU detected ({:.1} GiB free); raising default prefill_chunk {max_rows} -> 4096",
                        free_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                    );
                    max_rows = 4096;
                }
            }
        }
        let sc = NemoChonkScratch::allocate(
            Arc::clone(&backend),
            &cfg,
            max_rows,
            max_seq,
            mtp_depth > 0,
        )?;
        for l in &mut lanes {
            l.reset(&cfg, &mut kv_pool, compute_stream)?;
        }
        backend.sync_stream(compute_stream)?;

        let geom = MoePagerGeometry {
            num_layers: cfg.total_packed_moe_layers(),
            num_experts: cfg.num_experts,
            top_k: cfg.num_experts_per_tok,
            expert_in_dim: cfg.moe_latent_dim,
            expert_inter_dim: cfg.moe_intermediate_size,
            layout: ExpertSlabLayout::for_mxfp4_two_mat(
                cfg.moe_latent_dim,
                cfg.moe_intermediate_size,
            ),
            doorbell_geom: DoorbellGeometry::nemochonk(),
            seed_priors_path: "profiles/nemochonk-nano-priors.json",
            log_tag: "nemochonk-synth",
        };
        let pager = TideExpertPager::initialize_synthetic(
            Arc::clone(&backend),
            geom,
            DType::MXFP4,
            ecfg.pager.vram_budget_mb,
            copy_stream,
        )?;

        let vram_pressure = VramPressureController::from_env(
            false,
            0,
            pager.vram_cap,
            pager.vram_cap,
            cfg.total_packed_moe_layers(),
        );
        let fused_lmhead_supported = matches!(weights.lm_head, NemoChonkLinearWeight::Fp8 { k_cols, .. } if k_cols <= 4096 && k_cols % 16 == 0)
            && std::env::var("SMALLTIDE_FUSED_LMHEAD")
                .map(|v| !matches!(v.trim(), "0" | "false" | "off"))
                .unwrap_or(true);
        let lm_head_q4_cert = LmHeadQ4Cert::try_build(
            Arc::clone(&backend),
            &weights.lm_head,
            pager.all_resident,
            compute_stream,
        );
        weights.maybe_build_bf16_pico12(pager.all_resident, compute_stream);
        let q4_cert_vram = lm_head_q4_cert.as_ref().map_or(0, |c| c.vram_bytes);

        let total_vram_mib = (weights.vram_bytes
            + kv_pool.vram_bytes
            + ik_pool.vram_bytes
            + lanes_vram
            + sc.vram_bytes
            + q4_cert_vram
            + pager.vram_bytes) as f64
            / (1024.0 * 1024.0);
        eprintln!(
            "[nemochonk-synth] Ready in {:.2}s | total VRAM = {:.0} MiB (dense={:.0}, kv+ik={:.0}, lanes={}x{:.0}, scratch={:.0}, q4_cert={:.0}, experts={:.0}) | kv_dtype={} | ik_dtype={} | mtp_depth={} | fused_lmhead={} | lm_head_q4_cert={}",
            t0.elapsed().as_secs_f64(),
            total_vram_mib,
            weights.vram_bytes as f64 / (1024.0 * 1024.0),
            (kv_pool.vram_bytes + ik_pool.vram_bytes) as f64 / (1024.0 * 1024.0),
            num_lanes,
            (lanes_vram / num_lanes) as f64 / (1024.0 * 1024.0),
            sc.vram_bytes as f64 / (1024.0 * 1024.0),
            q4_cert_vram as f64 / (1024.0 * 1024.0),
            pager.vram_bytes as f64 / (1024.0 * 1024.0),
            if kv_pool.bf16_mode { "bf16" } else { "fp8" },
            if ik_pool.fp8_mode { "fp8" } else { "fp16" },
            mtp_depth,
            fused_lmhead_supported,
            lm_head_q4_cert.is_some(),
        );

        Ok(Self {
            backend,
            model_dir: PathBuf::from("<synthetic-nemochonk-nano>"),
            cfg,
            weights,
            pager,
            kv_pool,
            ik_pool,
            lanes,
            batch_verify: Vec::new(),
            sc,
            prefill_chunk: ecfg.prefill_chunk.max(16),
            mtp_depth,
            spec_stats: SpecStats::default(),
            suffix_steps: 0,
            suffix_template_steps: 0,
            suffix_drafted: 0,
            suffix_accepted: 0,
            tree_steps: 0,
            tree_branch_b_wins: 0,
            tree_accepted: 0,
            numeric_token_map: None,
            recent_mtp_accept_ema: vec![MTP_ACCEPT_EMA_INIT; num_lanes],
            lane_mtp_depth: vec![mtp_depth; num_lanes],
            suffix_cooldown: vec![0; num_lanes],
            suffix_template_cooldown: vec![0; num_lanes],
            compute_stream,
            copy_stream,
            elastic_kv: None,
            vram_pressure,
            fused_lmhead_supported,
            lm_head_q4_cert,
            force_tree_mtp: None,
        })
    }

    #[inline]
    pub fn num_lanes(&self) -> usize {
        self.lanes.len()
    }

    #[inline]
    pub fn lane_pos(&self, lane: usize) -> usize {
        self.lanes[lane].pos
    }

    #[inline]
    pub fn is_stop_token(&self, id: u32) -> bool {
        id == NC_STOP_EOS
    }

    #[inline]
    pub fn combined_kv_bytes_per_page(&self) -> usize {
        self.kv_pool.bytes_per_page() + self.ik_pool.bytes_per_page()
    }

    #[inline]
    pub fn is_kv_elastic(&self) -> bool {
        self.elastic_kv.is_some()
    }

    #[inline]
    pub fn kv_is_expanded(&self) -> bool {
        self.elastic_kv
            .map_or(false, |e| self.kv_pool.total_pages > e.init_pages)
    }

    pub fn elastic_kv_growable_pages(&self) -> usize {
        let Some(e) = self.elastic_kv else {
            return 0;
        };
        e.max_pages.saturating_sub(self.kv_pool.total_pages)
    }

    pub fn kv_lanes_blocking_shrink(&self) -> Vec<usize> {
        let Some(e) = self.elastic_kv else {
            return Vec::new();
        };
        let limit = e.init_pages as u32;
        self.lanes
            .iter()
            .enumerate()
            .filter_map(|(idx, l)| {
                if l.pages.iter().any(|&p| p >= limit) {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect()
    }

    pub fn maybe_shrink_kv_pool(&mut self) -> Result<bool> {
        let Some(e) = self.elastic_kv else {
            return Ok(false);
        };
        if self.kv_pool.total_pages <= e.init_pages || !self.kv_lanes_blocking_shrink().is_empty() {
            return Ok(false);
        }
        self.resize_kv_pool(e.init_pages)
    }

    pub fn reserve_kv_for_prompt(&mut self, lane: usize, target_len: usize) -> Result<bool> {
        let clamped = target_len.min(self.lanes[lane].max_seq);
        let need_total = clamped.div_ceil(FP8_KV_PAGE_POS);
        let additional = need_total.saturating_sub(self.lanes[lane].pages.len());
        if additional <= self.kv_pool.free_page_count() {
            return Ok(true);
        }
        let deficit = additional - self.kv_pool.free_page_count();
        self.try_grow_elastic_kv(deficit)
    }

    fn ensure_kv_pages_for(&mut self, lane: usize, target_len: usize) -> Result<()> {
        let need_total = target_len.div_ceil(FP8_KV_PAGE_POS);
        let additional = need_total.saturating_sub(self.lanes[lane].pages.len());
        if additional > self.kv_pool.free_page_count() {
            let deficit = additional - self.kv_pool.free_page_count();
            let _ = self.try_grow_elastic_kv(deficit)?;
        }
        Ok(())
    }

    fn try_grow_elastic_kv(&mut self, deficit_pages: usize) -> Result<bool> {
        let Some(e) = self.elastic_kv else {
            return Ok(false);
        };
        let old_pages = self.kv_pool.total_pages;
        if old_pages >= e.max_pages || deficit_pages == 0 {
            return Ok(false);
        }
        let step = if old_pages >= 2048 { 1024 } else { 512 };
        let new_pages = ((old_pages + deficit_pages).div_ceil(step) * step).min(e.max_pages);
        self.resize_kv_pool(new_pages)
    }

    fn resize_kv_pool(&mut self, new_pages: usize) -> Result<bool> {
        let Some(e) = self.elastic_kv else {
            return Ok(false);
        };
        let old_pages = self.kv_pool.total_pages;
        let new_pages = new_pages.clamp(e.init_pages, e.max_pages);
        if new_pages == old_pages {
            return Ok(true);
        }
        if new_pages < old_pages {
            let limit = new_pages as u32;
            if self.lanes.iter().any(|l| l.pages.iter().any(|&p| p >= limit)) {
                return Ok(false);
            }
        }

        let total_experts = self.cfg.total_packed_moe_layers() * self.cfg.num_experts;
        let bpp = self.combined_kv_bytes_per_page();
        let slab_bytes = self.pager.slab_bytes;
        let cur_vram_cap = self.pager.vram_cap;
        let cur_pool_slots = cur_vram_cap + self.pager.ring_cap;
        let ring_when_paged = self.pager.cfg_rescue_ring_slots.max(16);
        let min_vram_cap = self.cfg.total_packed_moe_layers() * 8;

        let new_vram_cap = if new_pages > old_pages {
            let delta_bytes = (new_pages - old_pages) * bpp;
            let spare_vram = if cur_vram_cap >= total_experts {
                self.backend
                    .device_info()
                    .map_or(0, |i| i.free_vram_bytes.saturating_sub(e.vram_headroom_bytes))
            } else {
                0
            };
            let need_from_experts = delta_bytes.saturating_sub(spare_vram);
            if need_from_experts == 0 {
                cur_vram_cap
            } else {
                let shrink_slots = need_from_experts.div_ceil(slab_bytes);
                let target_pool_slots = cur_pool_slots.saturating_sub(shrink_slots);
                if target_pool_slots >= total_experts {
                    total_experts
                } else {
                    let cap = target_pool_slots.saturating_sub(ring_when_paged);
                    if cap < min_vram_cap {
                        return Ok(false);
                    }
                    cap
                }
            }
        } else if new_pages == e.init_pages {
            if e.max_pool_slots >= total_experts {
                total_experts
            } else {
                e.max_pool_slots.saturating_sub(ring_when_paged).max(min_vram_cap)
            }
        } else {
            let delta_bytes = (old_pages - new_pages) * bpp;
            let grow_slots = delta_bytes / slab_bytes;
            let target_pool_slots = (cur_pool_slots + grow_slots).min(e.max_pool_slots);
            if target_pool_slots >= total_experts {
                total_experts
            } else {
                target_pool_slots.saturating_sub(ring_when_paged).max(min_vram_cap)
            }
        };

        let new_vram_cap = if new_pages < old_pages && new_vram_cap > cur_vram_cap {
            if let Some((used, cap)) = self.query_pressure_vram() {
                if (cap as i64) - (used as i64) < self.vram_pressure.target_margin_bytes {
                    cur_vram_cap
                } else {
                    new_vram_cap
                }
            } else {
                new_vram_cap
            }
        } else {
            new_vram_cap
        };

        let live_pages_bound = self
            .lanes
            .iter()
            .flat_map(|l| l.pages.iter().copied())
            .map(|p| p as usize + 1)
            .max()
            .unwrap_or(0);

        let t0 = Instant::now();
        if self.pager.supports_fast_vmm_resize() {
            if new_vram_cap < cur_vram_cap {
                self.pager.resize_pool_fast(self.compute_stream, new_vram_cap)?;
                self.kv_pool
                    .resize_buffers(new_pages, live_pages_bound, self.compute_stream)?;
                self.ik_pool
                    .resize_buffers(new_pages, live_pages_bound, self.compute_stream)?;
            } else {
                self.kv_pool
                    .resize_buffers(new_pages, live_pages_bound, self.compute_stream)?;
                self.ik_pool
                    .resize_buffers(new_pages, live_pages_bound, self.compute_stream)?;
                self.pager.resize_pool_fast(self.compute_stream, new_vram_cap)?;
            }
        } else {
            let ranked = self.pager.release_pool_for_resize(self.compute_stream)?;
            self.kv_pool
                .resize_buffers(new_pages, live_pages_bound, self.compute_stream)?;
            self.ik_pool
                .resize_buffers(new_pages, live_pages_bound, self.compute_stream)?;
            self.pager.restore_pool_after_resize(new_vram_cap, &ranked)?;
        }

        eprintln!(
            "[nemochonk-kv-elastic] {} KV+IK pool: {} -> {} pages ({} -> {} tok, {:.0} -> {:.0} MiB), experts {} -> {} ({:.0} ms)",
            if new_pages > old_pages { "grew" } else { "shrank" },
            old_pages,
            new_pages,
            old_pages * FP8_KV_PAGE_POS,
            new_pages * FP8_KV_PAGE_POS,
            (old_pages * bpp) as f64 / (1024.0 * 1024.0),
            (new_pages * bpp) as f64 / (1024.0 * 1024.0),
            cur_vram_cap,
            self.pager.vram_cap,
            t0.elapsed().as_secs_f64() * 1000.0,
        );
        Ok(true)
    }

    pub fn vram_pressure_enabled(&self) -> bool {
        self.vram_pressure.enabled
    }

    fn query_pressure_vram(&self) -> Option<(u64, u64)> {
        let (used, cap) = self.backend.resident_vram_info()?;
        Some((used, self.vram_pressure.effective_budget(cap)))
    }

    fn configured_max_pool_slots(&self) -> usize {
        let kv_extra_bytes = self
            .elastic_kv
            .map(|e| {
                self.kv_pool
                    .total_pages
                    .saturating_sub(e.init_pages)
                    * self.combined_kv_bytes_per_page()
            })
            .unwrap_or(0);
        let kv_borrowed_slots = kv_extra_bytes.div_ceil(self.pager.slab_bytes.max(1));
        self.vram_pressure
            .baseline_pool_slots
            .saturating_sub(kv_borrowed_slots)
    }

    pub fn vram_pressure_stats(&self) -> VramPressureStats {
        let cur_pool_slots = self.pager.vram_cap + self.pager.ring_cap;
        let max_allowed = self.configured_max_pool_slots();
        self.vram_pressure.stats(cur_pool_slots, max_allowed)
    }

    pub fn maybe_adapt_vram_pressure(&mut self, is_idle: bool) -> Result<bool> {
        let now = Instant::now();
        if !self.vram_pressure.should_poll(now) {
            return Ok(false);
        }
        let Some((used, cap)) = self.query_pressure_vram() else {
            return Ok(false);
        };
        let slab_bytes = self.pager.slab_bytes.max(1);
        let cur_vram_cap = self.pager.vram_cap;
        let cur_pool_slots = cur_vram_cap + self.pager.ring_cap;
        let snap = VramPoolSnapshot {
            total_experts: self.cfg.total_packed_moe_layers() * self.cfg.num_experts,
            slab_bytes,
            cur_vram_cap,
            cur_ring_cap: self.pager.ring_cap,
            ring_when_paged: self.pager.cfg_rescue_ring_slots.max(16),
            max_allowed_pool_slots: self.configured_max_pool_slots(),
        };
        match self.vram_pressure.evaluate(now, used, cap, is_idle, snap) {
            VramPressureAction::None => Ok(false),
            VramPressureAction::Shrink { new_vram_cap } => {
                let t0 = Instant::now();
                self.pager.resize_pool_fast(self.compute_stream, new_vram_cap)?;
                self.vram_pressure.record_shrink();
                eprintln!(
                    "[nemochonk-pressure] OS VRAM pressure (usage={:.2} GiB > budget={:.2} GiB): yielded experts {} -> {} ({:.2} -> {:.2} GiB pool, {:.0} ms)",
                    used as f64 / (1024.0 * 1024.0 * 1024.0),
                    cap as f64 / (1024.0 * 1024.0 * 1024.0),
                    cur_vram_cap,
                    self.pager.vram_cap,
                    (cur_pool_slots * slab_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
                    ((self.pager.vram_cap + self.pager.ring_cap) * slab_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
                    t0.elapsed().as_secs_f64() * 1000.0,
                );
                Ok(true)
            }
            VramPressureAction::Regrow { new_vram_cap } => {
                let t0 = Instant::now();
                self.pager.resize_pool_fast(self.compute_stream, new_vram_cap)?;
                self.vram_pressure.record_regrow();
                eprintln!(
                    "[nemochonk-pressure] OS VRAM pressure cleared (usage={:.2} GiB / budget={:.2} GiB): regrew experts {} -> {} ({:.2} -> {:.2} GiB pool, {:.0} ms)",
                    used as f64 / (1024.0 * 1024.0 * 1024.0),
                    cap as f64 / (1024.0 * 1024.0 * 1024.0),
                    cur_vram_cap,
                    self.pager.vram_cap,
                    (cur_pool_slots * slab_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
                    ((self.pager.vram_cap + self.pager.ring_cap) * slab_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
                    t0.elapsed().as_secs_f64() * 1000.0,
                );
                Ok(true)
            }
        }
    }

    pub fn set_numeric_token_map(&mut self, map: crate::suffix_spec::NumericTokenMap) {
        self.numeric_token_map = Some(Arc::new(map));
    }

    pub fn reset_lane(&mut self, lane: usize) -> Result<()> {
        self.recent_mtp_accept_ema[lane] = MTP_ACCEPT_EMA_INIT;
        self.lane_mtp_depth[lane] = self.mtp_depth;
        self.suffix_cooldown[lane] = 0;
        self.suffix_template_cooldown[lane] = 0;
        self.lanes[lane].reset(&self.cfg, &mut self.kv_pool, self.compute_stream)
    }

    /// Runs the RAM/file-offloaded Pixtral tower on the compute stream (0 VRAM at rest; every
    /// transient device / pinned buffer is freed before returning). Refuses to start when free VRAM
    /// would not cover the transient buffers, so experts and KV pages are never evicted for vision.
    pub fn vision_encode(
        &self,
        tower: &crate::vision::NemoChonkVisionTower,
        patches: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<(Vec<f32>, crate::vision::NemoChonkVisionEncodeStats)> {
        self.backend.sync_stream(self.compute_stream)?;
        let need = tower.device_bytes(rows * cols);
        if let Ok(info) = self.backend.device_info() {
            // Keep a 64 MiB margin for the driver and other transient allocations.
            let margin = 64usize << 20;
            if info.free_vram_bytes > 0 && info.free_vram_bytes < need + margin {
                return Err(SmallTideError::Unsupported(format!(
                    "not enough free VRAM for the vision encode ({:.0} MiB needed, {:.0} MiB free); \
                     send a smaller image or lower SMALLTIDE_VISION_MAX_TOKENS",
                    (need + margin) as f64 / (1u64 << 20) as f64,
                    info.free_vram_bytes as f64 / (1u64 << 20) as f64,
                )));
            }
        }
        tower.encode(&*self.backend, self.compute_stream, patches, rows, cols)
    }

    /// Installs prefill image embeddings for `lane` (sorted by start position).
    pub fn set_lane_images(&mut self, lane: usize, mut images: Vec<crate::state::NemoChonkImageSpan>) {
        images.sort_by_key(|s| s.start);
        self.lanes[lane].images = images;
    }

    /// Drops `lane`'s prefill image embeddings (Host RAM) once its prompt is prefilled.
    pub fn clear_lane_images(&mut self, lane: usize) {
        self.lanes[lane].images.clear();
    }

    pub fn capture_checkpoint_lane(
        &self,
        lane: usize,
        tokens: Vec<u32>,
        logits: Option<Vec<f32>>,
    ) -> Result<NemoChonkPrefixCheckpoint> {
        self.lanes[lane].capture_checkpoint(
            tokens,
            logits,
            self.sc.pinned_kv_stage,
            self.compute_stream,
        )
    }

    pub fn restore_checkpoint_lane(
        &mut self,
        lane: usize,
        cp: &NemoChonkPrefixCheckpoint,
    ) -> Result<()> {
        self.lanes[lane].restore_checkpoint(
            cp,
            &mut self.kv_pool,
            self.sc.pinned_kv_stage,
            self.compute_stream,
        )
    }

    pub fn capture_kv_snapshot_lane(&self, lane: usize) -> Result<NemoChonkKvSnapshot> {
        self.lanes[lane].capture_kv_snapshot(
            &self.kv_pool,
            &self.ik_pool,
            self.sc.pinned_kv_stage,
            self.compute_stream,
        )
    }

    pub fn restore_kv_snapshot_lane(
        &mut self,
        lane: usize,
        snap: &NemoChonkKvSnapshot,
    ) -> Result<()> {
        self.lanes[lane].restore_kv_snapshot(
            snap,
            &mut self.kv_pool,
            &self.ik_pool,
            self.sc.pinned_kv_stage,
            self.compute_stream,
        )
    }

    #[inline]
    fn lmhead_fused_usable(&self, rows: usize) -> bool {
        // For `rows == 1` (single-token decode and each MTP draft step), fused `qwen4_lmhead_argmax`
        // avoids writing/reading 1 MiB of FP32 logits. For `rows >= 2` (speculative verify),
        // `gemm_fp8_rows_decode` + `argmax_rows_fast` streams `lm_head` (`805 MiB`) ONCE across all
        // `rows` instead of `rows` separate GEMV passes!
        self.fused_lmhead_supported && rows == 1
    }

    #[inline]
    fn cert_margin_for_row(max_temp: f32, _top_p: f32, _min_p: f32, rep_pen: f32) -> Option<f32> {
        if (rep_pen - 1.0).abs() > 1e-4 {
            return None;
        }
        // Wave 10L-2: Restrict Q4_CERT v2 verify certification strictly to greedy (`margin == 0.0`).
        // Sampled verify (`temp > 0`, `min_p`) stays directly on full FP8 `lm_head`.
        if max_temp <= 1e-4 {
            return Some(0.0);
        }
        None
    }

    fn run_lm_head_verify(
        &self,
        h_src: smalltide_core::DeviceBuf,
        rows: usize,
        cert_margin: Option<f32>,
    ) -> Result<()> {
        if let (Some(margin), Some(ref cert)) = (cert_margin, &self.lm_head_q4_cert) {
            match self.weights.lm_head {
                NemoChonkLinearWeight::Fp8 { w, scales, n_rows, k_cols } => {
                    self.backend.lmhead_q4_cert_rows(
                        self.sc.logits,
                        h_src,
                        w,
                        scales,
                        cert.q4_w,
                        cert.q4_meta,
                        cert.q4_row_norms,
                        cert.cand_ids,
                        cert.cand_count,
                        cert.best_lb_bits,
                        rows,
                        n_rows,
                        k_cols,
                        cert.max_cand,
                        margin,
                        self.compute_stream,
                    )?;
                    cert.record_stats(rows, self.compute_stream);
                    return Ok(());
                }
                NemoChonkLinearWeight::Bf16 { w, n_rows, k_cols, .. } => {
                    self.backend.lmhead_q4_cert_rows_bf16(
                        self.sc.logits,
                        h_src,
                        w,
                        cert.q4_w,
                        cert.q4_meta,
                        cert.q4_row_norms,
                        cert.cand_ids,
                        cert.cand_count,
                        cert.best_lb_bits,
                        rows,
                        n_rows,
                        k_cols,
                        cert.max_cand,
                        margin,
                        self.compute_stream,
                    )?;
                    cert.record_stats(rows, self.compute_stream);
                    return Ok(());
                }
                _ => {}
            }
        }
        self.weights
            .lm_head
            .matmul_rows(&*self.backend, self.sc.logits, h_src, rows, self.compute_stream)
    }

    /// Wave 3E: Direct 0-ULP Q4-cert greedy argmax (`lmhead_q4_cert_greedy_argmax`).
    /// Eliminates `collect_cands` `-INFINITY` masking across `rows * 262144` floats and
    /// skips `argmax_rows_part` completely (~-1.4ms/step on C8, ~-0.1ms/step on B=1, 0-ULP bit-exact!).
    fn run_lm_head_verify_argmax(
        &self,
        h_src: smalltide_core::DeviceBuf,
        out_ids: smalltide_core::DeviceBuf,
        rows: usize,
    ) -> Result<()> {
        let h_dim = self.cfg.hidden_size;
        let max_chunk = crate::weights::NC_LM_HEAD_Q4_CERT_MAX_ROWS.min(NC_BATCH_SPEC_MAX_ROWS);
        let mut r0 = 0usize;
        while r0 < rows {
            let take = (rows - r0).min(max_chunk);
            let h_sub = h_src.slice(r0 * h_dim * 4, take * h_dim * 4);
            let out_sub = out_ids.slice(r0 * 4, take * 4);
            let mut done = false;
            if let Some(ref cert) = self.lm_head_q4_cert {
                if let NemoChonkLinearWeight::Fp8 { w, scales, n_rows, k_cols } = self.weights.lm_head {
                    if self.backend.lmhead_q4_cert_greedy_argmax(
                        out_sub,
                        self.sc.argmax_scratch,
                        self.sc.logits,
                        h_sub,
                        w,
                        scales,
                        cert.q4_w,
                        cert.q4_meta,
                        cert.q4_row_norms,
                        cert.cand_ids,
                        cert.cand_count,
                        cert.best_lb_bits,
                        take,
                        n_rows,
                        k_cols,
                        cert.max_cand,
                        self.compute_stream,
                    )? {
                        cert.record_stats(take, self.compute_stream);
                        done = true;
                    }
                }
            }
            if !done {
                self.run_lm_head_verify(h_sub, take, Some(0.0))?;
                self.backend.argmax_rows_fast(
                    out_sub,
                    self.sc.argmax_scratch,
                    self.sc.logits,
                    take,
                    self.cfg.vocab_size,
                    self.compute_stream,
                )?;
            }
            r0 += take;
        }
        Ok(())
    }

    fn run_fused_lmhead_argmax(&self, h_src: smalltide_core::DeviceBuf, rows: usize) -> Result<()> {
        if let NemoChonkLinearWeight::Fp8 {
            w,
            scales,
            k_cols,
            ..
        } = self.weights.lm_head
        {
            let vocab = self.cfg.vocab_size;
            let n_chunks = vocab.div_ceil(128);
            let part_bytes = rows * n_chunks * 4;
            let part_val = self.sc.logits.slice(0, part_bytes);
            let part_idx = self.sc.logits.slice(part_bytes, part_bytes);
            let out_val = self.sc.logits.slice(part_bytes * 2, rows * 4);
            self.backend.qwen4_lmhead_argmax(
                self.sc.argmax_ids,
                out_val,
                part_val,
                part_idx,
                h_src,
                w,
                scales,
                rows,
                vocab,
                k_cols,
                128,
                self.compute_stream,
            )
        } else {
            Err(SmallTideError::Unsupported("lm_head is not FP8".into()))
        }
    }

    fn download_logits_row(&self, row: usize) -> Result<Vec<f32>> {
        let vocab = self.cfg.vocab_size;
        let mut out = vec![0.0f32; vocab];
        let dst =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, vocab * 4) };
        self.backend.memcpy_d2h_sync(
            dst,
            self.sc.logits.slice(row * vocab * 4, vocab * 4),
            0,
            self.compute_stream,
        )?;
        Ok(out)
    }

    /// Effective prefill chunk size exposed to the server scheduler: on non-resident GPUs,
    /// returns the Wave 9B-v2 layer-wise super-chunk limit (up to `16384`, bounded by free VRAM)
    /// so long prompts stream each missing expert over PCIe ONCE instead of once per `1024` tokens!
    pub fn effective_prefill_chunk(&self) -> usize {
        let base = self.prefill_chunk.max(self.sc.max_rows);
        if self.pager.all_resident
            || self
                .cfg
                .blocks
                .iter()
                .any(|b| b.dsa_sharing == NemoChonkDsaSharing::Shared)
        {
            return base;
        }
        let super_wanted = std::env::var("SMALLTIDE_SUPER_PREFILL")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
            .unwrap_or(true);
        if !super_wanted {
            return base;
        }
        let max_super_env = std::env::var("SMALLTIDE_SUPER_PREFILL_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(18432);
        max_super_env.max(base)
    }

    /// Prefills one chunk of tokens (`1 <= chunk.len() <= effective_prefill_chunk()`) on `lane`, automatically
    /// syncing `mtp_layers.0`'s paged KV cache (`mtp_pos == pos - 1`) when MTP is enabled!
    pub fn prefill_chunk_lane(
        &mut self,
        lane: usize,
        chunk: &[u32],
        return_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        // Even a one-token prompt tail and its MTP sync stay on the original path.
        self.pager.set_decode_rescue_enabled(false);
        let result = self.prefill_chunk_inner(lane, chunk, return_logits);
        self.pager.set_decode_rescue_enabled(true);
        result
    }

    fn prefill_chunk_inner(
        &mut self,
        lane: usize,
        chunk: &[u32],
        return_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        if chunk.is_empty() {
            return Ok(None);
        }
        self.flush_pending_mtp_sync_lane(lane)?;
        let ktiming = chunk.len() >= 128
            && std::env::var("SMALLTIDE_PREFILL_KTIMING").is_ok_and(|v| v.trim() != "0");
        if ktiming {
            let _ = self.backend.set_kernel_timing(true);
            let _ = self.backend.take_kernel_times();
        }
        let h = self.cfg.hidden_size;
        let mut out_logits = None;
        let step_cap = self.sc.max_rows;
        let mut offset = 0usize;

        // Wave 9B-v2: On non-resident GPUs, when the prompt spans multiple chunks (`chunk.len() > step_cap`),
        // allocate a bounded transient `SuperPrefillWorkspace` (freed on drop, 0 persistent VRAM) and run
        // 1-Pass Layer-Wise Super-Chunk Prefill so each MoE layer streams missing experts ONCE per super-chunk!
        let super_wanted = std::env::var("SMALLTIDE_SUPER_PREFILL")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
            .unwrap_or(true);
        let super_ws: Option<SuperPrefillWorkspace<B>> = if super_wanted
            && !self.pager.all_resident
            && chunk.len() > step_cap
            && !self.cfg.blocks.iter().any(|b| b.dsa_sharing == NemoChonkDsaSharing::Shared)
        {
            let latent = self.cfg.moe_latent_dim;
            let top_k = self.cfg.num_experts_per_tok;
            let per_tok_bytes = (self.cfg.num_residuals * h + latent + top_k * latent + 2 * top_k) * 4;
            let max_super_env = std::env::var("SMALLTIDE_SUPER_PREFILL_TOKENS")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(18432);
            let free_bytes = self
                .backend
                .resident_vram_info()
                .map(|(used, cap)| cap.saturating_sub(used) as usize)
                .unwrap_or_else(|| {
                    self.backend
                        .device_info()
                        .map(|d| d.free_vram_bytes)
                        .unwrap_or(0)
                });
            let avail_bytes = free_bytes.saturating_sub(512usize << 20);
            let max_by_vram = avail_bytes / per_tok_bytes;
            let super_cap = max_super_env.min(max_by_vram).min(chunk.len());
            if super_cap > step_cap {
                SuperPrefillWorkspace::allocate(Arc::clone(&self.backend), &self.cfg, super_cap).ok()
            } else {
                None
            }
        } else {
            None
        };

        while offset < chunk.len() {
            let rem = chunk.len() - offset;
            if let Some(ref ws) = super_ws {
                if rem > step_cap {
                    let take = rem.min(ws.max_rows);
                    let sub = &chunk[offset..offset + take];
                    let is_last = offset + take == chunk.len();
                    let pos0 = self.lanes[lane].pos;
                    self.ensure_kv_pages_for(lane, pos0 + take)?;
                    let can_sync_mtp = self.mtp_depth > 0
                        && self.weights.mtp.is_some()
                        && ((pos0 == 0 && self.lanes[lane].mtp_pos == 0)
                            || (pos0 > 0
                                && self.lanes[lane].has_last_trunk_h
                                && self.lanes[lane].mtp_pos + 1 == pos0));
                    let compute_lr = usize::from(is_last && return_logits);
                    nemochonk_forward_super_chunk(
                        &*self.backend,
                        &self.cfg,
                        &self.weights,
                        &mut self.pager,
                        &mut self.kv_pool,
                        &self.ik_pool,
                        &mut self.lanes[lane],
                        &self.sc,
                        ws,
                        sub,
                        compute_lr,
                        can_sync_mtp,
                        self.compute_stream,
                    )?;
                    if self.lanes[lane].suffix.len() == pos0 {
                        self.lanes[lane].suffix.extend(sub);
                    }
                    if is_last && return_logits {
                        out_logits = Some(self.download_logits_row(0)?);
                    }
                    offset += take;
                    continue;
                }
            }

            let take = rem.min(step_cap);
            let sub = &chunk[offset..offset + take];
            let is_last = offset + take == chunk.len();

            let pos0 = self.lanes[lane].pos;
            self.ensure_kv_pages_for(lane, pos0 + take)?;

            let can_sync_mtp = self.mtp_depth > 0
                && self.weights.mtp.is_some()
                && ((pos0 == 0 && self.lanes[lane].mtp_pos == 0)
                    || (pos0 > 0
                        && self.lanes[lane].has_last_trunk_h
                        && self.lanes[lane].mtp_pos + 1 == pos0));

            // Save `prev_last_trunk_h` into `sc.mtp_h_in[0]` BEFORE trunk overwrites `last_trunk_h`!
            if can_sync_mtp && pos0 > 0 {
                self.backend.vec_copy(
                    self.sc.mtp_h_in.slice(0, h * 4),
                    self.lanes[lane].last_trunk_h,
                    h,
                    self.compute_stream,
                )?;
            }

            let compute_lr = usize::from(is_last && return_logits);
            nemochonk_forward_rows(
                &*self.backend,
                &self.cfg,
                &self.weights,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                sub,
                compute_lr,
                false,
                self.compute_stream,
            )?;
            if self.lanes[lane].suffix.len() == pos0 {
                self.lanes[lane].suffix.extend(sub);
            }

            if can_sync_mtp {
                let mtp_w = self.weights.mtp.as_ref().unwrap();
                if pos0 == 0 {
                    if take > 1 {
                        let n_mtp = take - 1;
                        self.backend.vec_copy(
                            self.sc.mtp_h_in.slice(0, n_mtp * h * 4),
                            self.sc.final_h.slice(0, n_mtp * h * 4),
                            n_mtp * h,
                            self.compute_stream,
                        )?;
                        nemochonk_mtp_kv_sync_rows(
                            &*self.backend,
                            &self.cfg,
                            &self.weights,
                            mtp_w,
                            &mut self.kv_pool,
                            &self.ik_pool,
                            &mut self.lanes[lane],
                            &self.sc,
                            &sub[1..],
                            self.sc.mtp_h_in,
                            0,
                            self.compute_stream,
                        )?;
                    }
                } else {
                    if take > 1 {
                        self.backend.vec_copy(
                            self.sc.mtp_h_in.slice(h * 4, (take - 1) * h * 4),
                            self.sc.final_h.slice(0, (take - 1) * h * 4),
                            (take - 1) * h,
                            self.compute_stream,
                        )?;
                    }
                    let mtp_pos0 = self.lanes[lane].mtp_pos;
                    nemochonk_mtp_kv_sync_rows(
                        &*self.backend,
                        &self.cfg,
                        &self.weights,
                        mtp_w,
                        &mut self.kv_pool,
                        &self.ik_pool,
                        &mut self.lanes[lane],
                        &self.sc,
                        sub,
                        self.sc.mtp_h_in,
                        mtp_pos0,
                        self.compute_stream,
                    )?;
                }
            }

            if is_last && return_logits {
                out_logits = Some(self.download_logits_row(0)?);
            }
            offset += take;
        }
        drop(super_ws);
        if ktiming {
            let _ = self.backend.sync_stream(self.compute_stream);
            let kt = self.backend.take_kernel_times();
            let _ = self.backend.set_kernel_timing(false);
            let tot: f64 = kt.iter().map(|k| k.2).sum();
            eprintln!("[prefill-ktiming] chunk={} total={tot:.1} ms:", chunk.len());
            for (nm, c, ms) in kt.iter().take(24) {
                eprintln!("  {nm:<38} {c:>5}x  {ms:>7.2} ms  ({:>6.1} us avg)", ms * 1000.0 / (*c).max(1) as f64);
            }
        }
        Ok(out_logits)
    }

    /// Prefills a full prompt on lane `0` and returns the final position's logits (`[vocab_size]` f32).
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        self.reset_lane(0)?;
        let _ = self.reserve_kv_for_prompt(0, prompt.len())?;
        self.prefill_chunk_lane(0, prompt, true)?
            .ok_or_else(|| SmallTideError::InvalidModel("empty prompt passed to prefill".into()))
    }

    /// Maximum combined rows (`sum(len)`) accepted by one [`Self::prefill_short_batch`] call
    /// (`0` when `SMALLTIDE_NC_BATCH_SHORT_PREFILL=0`).
    #[inline]
    pub fn short_prefill_batch_max_rows(&self) -> usize {
        if nc_batch_short_prefill_enabled() && self.lanes.len() >= 2 {
            self.sc.max_rows.min(NC_SHORT_PREFILL_MAX_TOTAL_ROWS)
        } else {
            0
        }
    }

    /// Returns `true` if `lane` with pending chunk length `chunk_len` satisfies every precondition
    /// for Wave 15A batched short-prompt prefill (dense causal DSA, no images, `1..=512` tokens).
    #[inline]
    pub fn can_batch_short_prefill(&self, lane: usize, chunk_len: usize) -> bool {
        if !nc_batch_short_prefill_enabled() || lane >= self.lanes.len() {
            return false;
        }
        let st = &self.lanes[lane];
        (1..=NC_SHORT_PREFILL_MAX_LANE_ROWS).contains(&chunk_len)
            && st.pos + chunk_len <= self.cfg.dsa_topk
            && st.images.is_empty()
            && st.pending_mtp_tokens.is_empty()
            && self.sc.max_rows >= chunk_len
    }

    /// Wave 15A: Prefills `B = 2..=8` simultaneous short prompts (`1 <= len <= 512`,
    /// `pos + len <= dsa_topk`, `sum(len) <= short_prefill_batch_max_rows()`) in ONE batched
    /// trunk forward pass + ONE batched `B`-row `lm_head`, then syncs each lane's `mtp_layers.0`
    /// KV cache so subsequent `speculative_step_batch` / `speculative_step_greedy_lane` runs
    /// identically to serial prefill.
    pub fn prefill_short_batch(&mut self, items: &[(usize, &[u32])]) -> Result<Vec<Vec<f32>>> {
        if items.is_empty() {
            return Ok(Vec::new());
        }
        if items.len() == 1 || !nc_batch_short_prefill_enabled() {
            let mut out = Vec::with_capacity(items.len());
            for &(lane, toks) in items {
                let lg = self.prefill_chunk_lane(lane, toks, true)?.ok_or_else(|| {
                    SmallTideError::InvalidModel("empty prompt passed to prefill_short_batch".into())
                })?;
                out.push(lg);
            }
            return Ok(out);
        }

        let b_len = items.len();
        let max_total = self.sc.max_rows.min(NC_SHORT_PREFILL_MAX_TOTAL_ROWS);
        let mut total_rows = 0usize;
        let mut eligible = (2..=NC_BATCH_MAX_LANES).contains(&b_len);
        for (b, &(lane, toks)) in items.iter().enumerate() {
            if !self.can_batch_short_prefill(lane, toks.len()) {
                eligible = false;
                break;
            }
            if items[..b].iter().any(|&(prev, _)| prev == lane) {
                eligible = false;
                break;
            }
            total_rows += toks.len();
            if total_rows > max_total {
                eligible = false;
                break;
            }
        }
        if !eligible {
            let mut out = Vec::with_capacity(b_len);
            for &(lane, toks) in items {
                let lg = self.prefill_chunk_lane(lane, toks, true)?.ok_or_else(|| {
                    SmallTideError::InvalidModel("empty prompt passed to prefill_short_batch".into())
                })?;
                out.push(lg);
            }
            return Ok(out);
        }

        self.pager.set_decode_rescue_enabled(false);
        let result = self.prefill_short_batch_inner(items);
        self.pager.set_decode_rescue_enabled(true);
        result
    }

    fn prefill_short_batch_inner(&mut self, items: &[(usize, &[u32])]) -> Result<Vec<Vec<f32>>> {
        let b_len = items.len();
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;

        let mut lane_indices = [0usize; NC_BATCH_MAX_LANES];
        let mut tok_slices: [&[u32]; NC_BATCH_MAX_LANES] = [&[]; NC_BATCH_MAX_LANES];
        let mut pos_list = [0usize; NC_BATCH_MAX_LANES];
        let mut row_offsets = [0usize; NC_BATCH_MAX_LANES];
        let mut can_sync_mtp = [false; NC_BATCH_MAX_LANES];
        let mut prev_h_copies: Vec<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf, usize)> =
            Vec::new();

        let mut cursor = 0usize;
        for (b, &(lane, toks)) in items.iter().enumerate() {
            self.flush_pending_mtp_sync_lane(lane)?;
            let pos0 = self.lanes[lane].pos;
            self.ensure_kv_pages_for(lane, pos0 + toks.len())?;
            let sync = self.mtp_depth > 0
                && self.weights.mtp.is_some()
                && ((pos0 == 0 && self.lanes[lane].mtp_pos == 0)
                    || (pos0 > 0
                        && self.lanes[lane].has_last_trunk_h
                        && self.lanes[lane].mtp_pos + 1 == pos0));
            if sync && pos0 > 0 {
                prev_h_copies.push((
                    self.sc.mtp_h_in.slice(cursor * h * 4, h * 4),
                    self.lanes[lane].last_trunk_h,
                    h,
                ));
            }
            lane_indices[b] = lane;
            tok_slices[b] = toks;
            pos_list[b] = pos0;
            row_offsets[b] = cursor;
            can_sync_mtp[b] = sync;
            cursor += toks.len();
        }
        if !prev_h_copies.is_empty() {
            self.backend
                .vec_copy_batch(&prev_h_copies, self.compute_stream)?;
        }

        nemochonk_forward_prefill_short_batch(
            &*self.backend,
            &self.cfg,
            &self.weights,
            &mut self.pager,
            &mut self.kv_pool,
            &self.ik_pool,
            &mut self.lanes,
            &self.sc,
            &lane_indices[..b_len],
            &tok_slices[..b_len],
            true,
            self.compute_stream,
        )?;

        for b in 0..b_len {
            let lane = lane_indices[b];
            let pos0 = pos_list[b];
            if self.lanes[lane].suffix.len() == pos0 {
                self.lanes[lane].suffix.extend(tok_slices[b]);
            }
        }

        if let Some(ref mtp_w) = self.weights.mtp {
            for b in 0..b_len {
                if !can_sync_mtp[b] {
                    continue;
                }
                let lane = lane_indices[b];
                let pos0 = pos_list[b];
                let r0 = row_offsets[b];
                let toks = tok_slices[b];
                let take = toks.len();
                if pos0 == 0 {
                    if take > 1 {
                        let n_mtp = take - 1;
                        let h_in = self.sc.final_h.slice(r0 * h * 4, n_mtp * h * 4);
                        nemochonk_mtp_kv_sync_rows(
                            &*self.backend,
                            &self.cfg,
                            &self.weights,
                            mtp_w,
                            &mut self.kv_pool,
                            &self.ik_pool,
                            &mut self.lanes[lane],
                            &self.sc,
                            &toks[1..],
                            h_in,
                            0,
                            self.compute_stream,
                        )?;
                    }
                } else {
                    if take > 1 {
                        self.backend.vec_copy(
                            self.sc.mtp_h_in.slice((r0 + 1) * h * 4, (take - 1) * h * 4),
                            self.sc.final_h.slice(r0 * h * 4, (take - 1) * h * 4),
                            (take - 1) * h,
                            self.compute_stream,
                        )?;
                    }
                    let mtp_pos0 = self.lanes[lane].mtp_pos;
                    let h_in = self.sc.mtp_h_in.slice(r0 * h * 4, take * h * 4);
                    nemochonk_mtp_kv_sync_rows(
                        &*self.backend,
                        &self.cfg,
                        &self.weights,
                        mtp_w,
                        &mut self.kv_pool,
                        &self.ik_pool,
                        &mut self.lanes[lane],
                        &self.sc,
                        toks,
                        h_in,
                        mtp_pos0,
                        self.compute_stream,
                    )?;
                }
            }
        }

        // Single D2H readback for all `B` lanes' final-position logits.
        let mut flat = vec![0.0f32; b_len * vocab];
        let byte_len = b_len * vocab * 4;
        let dst = unsafe { std::slice::from_raw_parts_mut(flat.as_mut_ptr() as *mut u8, byte_len) };
        self.backend.memcpy_d2h_sync(
            dst,
            self.sc.logits.slice(0, byte_len),
            0,
            self.compute_stream,
        )?;
        let mut out = Vec::with_capacity(b_len);
        for b in 0..b_len {
            out.push(flat[b * vocab..(b + 1) * vocab].to_vec());
        }
        Ok(out)
    }

    /// Prefills `tokens` on `lane` WITHOUT using `super_ws` and computes exact teacher-forced
    /// `log_softmax` logprobs for every position `1..tokens.len()` plus final-position logits
    /// (`[vocab_size]` f32), using only the existing `sc.logits` buffer (0 B extra VRAM).
    ///
    /// Returns `(prompt_lps, last_logits)` where `prompt_lps.len() == tokens.len()`,
    /// `prompt_lps[0] == None`, and every `prompt_lps[1..]` is `Some(finite_f32)`.
    pub fn prefill_prompt_logprobs_lane(
        &mut self,
        lane: usize,
        tokens: &[u32],
    ) -> Result<(Vec<Option<f32>>, Vec<f32>)> {
        self.pager.set_decode_rescue_enabled(false);
        let result = self.prefill_prompt_logprobs_inner(lane, tokens);
        self.pager.set_decode_rescue_enabled(true);
        result
    }

    fn prefill_prompt_logprobs_inner(
        &mut self,
        lane: usize,
        tokens: &[u32],
    ) -> Result<(Vec<Option<f32>>, Vec<f32>)> {
        if tokens.is_empty() {
            return Err(SmallTideError::InvalidModel(
                "empty prompt passed to prefill_prompt_logprobs_lane".into(),
            ));
        }
        self.flush_pending_mtp_sync_lane(lane)?;
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let step_cap = self.sc.max_rows;
        let mut prompt_lps: Vec<Option<f32>> = vec![None; tokens.len()];
        let mut last_logits: Vec<f32> = Vec::new();
        let mut logits_host: Vec<f32> = vec![0.0f32; NC_BATCH_SPEC_MAX_ROWS * vocab];
        let mut offset = 0usize;

        while offset < tokens.len() {
            let take = (tokens.len() - offset).min(step_cap);
            let sub = &tokens[offset..offset + take];
            let pos0 = self.lanes[lane].pos;
            self.ensure_kv_pages_for(lane, pos0 + take)?;

            let can_sync_mtp = self.mtp_depth > 0
                && self.weights.mtp.is_some()
                && ((pos0 == 0 && self.lanes[lane].mtp_pos == 0)
                    || (pos0 > 0
                        && self.lanes[lane].has_last_trunk_h
                        && self.lanes[lane].mtp_pos + 1 == pos0));

            if can_sync_mtp && pos0 > 0 {
                self.backend.vec_copy(
                    self.sc.mtp_h_in.slice(0, h * 4),
                    self.lanes[lane].last_trunk_h,
                    h,
                    self.compute_stream,
                )?;
            }

            nemochonk_forward_rows(
                &*self.backend,
                &self.cfg,
                &self.weights,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                sub,
                0,
                false,
                self.compute_stream,
            )?;
            if self.lanes[lane].suffix.len() == pos0 {
                self.lanes[lane].suffix.extend(sub);
            }

            for r0 in (0..take).step_by(NC_BATCH_SPEC_MAX_ROWS) {
                let lr = (take - r0).min(NC_BATCH_SPEC_MAX_ROWS);
                let h_slice = self.sc.final_h.slice(r0 * h * 4, lr * h * 4);
                self.weights.lm_head.matmul_rows(
                    &*self.backend,
                    self.sc.logits,
                    h_slice,
                    lr,
                    self.compute_stream,
                )?;
                let byte_len = lr * vocab * 4;
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(logits_host.as_mut_ptr() as *mut u8, byte_len)
                };
                self.backend.memcpy_d2h_sync(
                    dst,
                    self.sc.logits.slice(0, byte_len),
                    0,
                    self.compute_stream,
                )?;
                for j in 0..lr {
                    let t = offset + r0 + j;
                    let row = &logits_host[j * vocab..(j + 1) * vocab];
                    if t + 1 < tokens.len() {
                        let target = tokens[t + 1] as usize;
                        if target >= vocab {
                            return Err(SmallTideError::InvalidModel(format!(
                                "prompt token {target} out of range for vocab_size {vocab}"
                            )));
                        }
                        prompt_lps[t + 1] = Some(log_softmax_at(row, target));
                    } else {
                        last_logits = row.to_vec();
                    }
                }
            }

            if can_sync_mtp {
                let mtp_w = self.weights.mtp.as_ref().unwrap();
                if pos0 == 0 {
                    if take > 1 {
                        let n_mtp = take - 1;
                        self.backend.vec_copy(
                            self.sc.mtp_h_in.slice(0, n_mtp * h * 4),
                            self.sc.final_h.slice(0, n_mtp * h * 4),
                            n_mtp * h,
                            self.compute_stream,
                        )?;
                        nemochonk_mtp_kv_sync_rows(
                            &*self.backend,
                            &self.cfg,
                            &self.weights,
                            mtp_w,
                            &mut self.kv_pool,
                            &self.ik_pool,
                            &mut self.lanes[lane],
                            &self.sc,
                            &sub[1..],
                            self.sc.mtp_h_in,
                            0,
                            self.compute_stream,
                        )?;
                    }
                } else {
                    if take > 1 {
                        self.backend.vec_copy(
                            self.sc.mtp_h_in.slice(h * 4, (take - 1) * h * 4),
                            self.sc.final_h.slice(0, (take - 1) * h * 4),
                            (take - 1) * h,
                            self.compute_stream,
                        )?;
                    }
                    let mtp_pos0 = self.lanes[lane].mtp_pos;
                    nemochonk_mtp_kv_sync_rows(
                        &*self.backend,
                        &self.cfg,
                        &self.weights,
                        mtp_w,
                        &mut self.kv_pool,
                        &self.ik_pool,
                        &mut self.lanes[lane],
                        &self.sc,
                        sub,
                        self.sc.mtp_h_in,
                        mtp_pos0,
                        self.compute_stream,
                    )?;
                }
            }
            offset += take;
        }
        Ok((prompt_lps, last_logits))
    }

    /// Single-token decode step returning full `[vocab_size]` f32 logits on `lane`.
    pub fn decode_step_lane(&mut self, lane: usize, token: u32) -> Result<Vec<f32>> {
        self.flush_pending_mtp_sync_lane(lane)?;
        let pos0 = self.lanes[lane].pos;
        let h = self.cfg.hidden_size;
        self.ensure_kv_pages_for(lane, pos0 + 1)?;

        let sync_mtp = self.mtp_depth > 0
            && self.weights.mtp.is_some()
            && pos0 > 0
            && self.lanes[lane].has_last_trunk_h
            && self.lanes[lane].mtp_pos + 1 == pos0;
        if sync_mtp {
            self.backend.vec_copy(
                self.sc.mtp_h_in.slice(0, h * 4),
                self.lanes[lane].last_trunk_h,
                h,
                self.compute_stream,
            )?;
        }

        nemochonk_forward_rows(
            &*self.backend,
            &self.cfg,
            &self.weights,
            &mut self.pager,
            &mut self.kv_pool,
            &self.ik_pool,
            &mut self.lanes[lane],
            &self.sc,
            &[token],
            1,
            false,
            self.compute_stream,
        )?;
        if self.lanes[lane].suffix.len() == pos0 {
            self.lanes[lane].suffix.push(token);
        }
        self.pager.commit_watched_route(lane, pos0, token);

        if sync_mtp {
            let mtp_w = self.weights.mtp.as_ref().unwrap();
            let mtp_pos0 = self.lanes[lane].mtp_pos;
            nemochonk_mtp_kv_sync_rows(
                &*self.backend,
                &self.cfg,
                &self.weights,
                mtp_w,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                &[token],
                self.sc.mtp_h_in,
                mtp_pos0,
                self.compute_stream,
            )?;
        }
        let out = self.download_logits_row(0)?;
        self.pager.sync_direct_pcie_hits_and_adapt(self.compute_stream, 1)?;
        Ok(out)
    }

    /// Fast GPU-side greedy argmax decode step on `lane` (`4`-byte D2H readback!).
    pub fn decode_step_greedy_lane(&mut self, lane: usize, token: u32) -> Result<u32> {
        self.flush_pending_mtp_sync_lane(lane)?;
        let pos0 = self.lanes[lane].pos;
        let h = self.cfg.hidden_size;
        self.ensure_kv_pages_for(lane, pos0 + 1)?;

        let sync_mtp = self.mtp_depth > 0
            && self.weights.mtp.is_some()
            && pos0 > 0
            && self.lanes[lane].has_last_trunk_h
            && self.lanes[lane].mtp_pos + 1 == pos0;
        if sync_mtp {
            self.backend.vec_copy(
                self.sc.mtp_h_in.slice(0, h * 4),
                self.lanes[lane].last_trunk_h,
                h,
                self.compute_stream,
            )?;
        }

        let use_q4_cert = self.lm_head_q4_cert.is_some();
        let use_fused = !use_q4_cert && self.lmhead_fused_usable(1);
        nemochonk_forward_rows(
            &*self.backend,
            &self.cfg,
            &self.weights,
            &mut self.pager,
            &mut self.kv_pool,
            &self.ik_pool,
            &mut self.lanes[lane],
            &self.sc,
            &[token],
            usize::from(!use_q4_cert && !use_fused),
            false,
            self.compute_stream,
        )?;
        if self.lanes[lane].suffix.len() == pos0 {
            self.lanes[lane].suffix.push(token);
        }
        self.pager.commit_watched_route(lane, pos0, token);

        if use_q4_cert {
            self.run_lm_head_verify_argmax(self.sc.final_h, self.sc.argmax_ids, 1)?;
        } else if use_fused {
            self.run_fused_lmhead_argmax(self.sc.final_h, 1)?;
        } else {
            self.backend.argmax_rows_fast(
                self.sc.argmax_ids,
                self.sc.argmax_scratch,
                self.sc.logits,
                1,
                self.cfg.vocab_size,
                self.compute_stream,
            )?;
        }

        if sync_mtp {
            let mtp_w = self.weights.mtp.as_ref().unwrap();
            let mtp_pos0 = self.lanes[lane].mtp_pos;
            nemochonk_mtp_kv_sync_rows(
                &*self.backend,
                &self.cfg,
                &self.weights,
                mtp_w,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                &[token],
                self.sc.mtp_h_in,
                mtp_pos0,
                self.compute_stream,
            )?;
        }

        let mut raw = [0u8; 4];
        self.backend
            .memcpy_d2h_sync(&mut raw, self.sc.argmax_ids.slice(0, 4), 0, self.compute_stream)?;
        self.pager.sync_direct_pcie_hits_and_adapt(self.compute_stream, 1)?;
        Ok(u32::from_le_bytes(raw))
    }

    #[inline]
    fn mtp_ready_for_lane(&self, lane: usize) -> bool {
        let st = &self.lanes[lane];
        self.mtp_depth > 0
            && self.weights.mtp.is_some()
            && self.sc.verify.is_some()
            && st.pos > 0
            && st.has_last_trunk_h
            && st.mtp_pos + st.pending_mtp_tokens.len() + 1 == st.pos
            && st.pos + self.mtp_depth + 1 < st.max_seq
    }

    /// Flushes any deferred accepted-draft MTP KV refresh on `lane` before a non-speculative step.
    fn flush_pending_mtp_sync_lane(&mut self, lane: usize) -> Result<()> {
        let n = self.lanes[lane].pending_mtp_tokens.len();
        if n == 0 {
            return Ok(());
        }
        let toks = std::mem::take(&mut self.lanes[lane].pending_mtp_tokens);
        if let Some(ref mtp_w) = self.weights.mtp {
            let mtp_pos0 = self.lanes[lane].mtp_pos;
            let h_in = self.lanes[lane]
                .pending_mtp_h
                .slice(0, n * self.cfg.hidden_size * 4);
            nemochonk_mtp_kv_sync_rows(
                &*self.backend,
                &self.cfg,
                &self.weights,
                mtp_w,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                &toks,
                h_in,
                mtp_pos0,
                self.compute_stream,
            )?;
        }
        Ok(())
    }

    /// Defers MTP KV refresh for `[pos0 .. pos0 + accepted_drafts)` into `state.pending_mtp_*`
    /// so it fuses directly with the next step's `draft d = 0` (`accepted_drafts + 1` batched rows),
    /// eliminating an entire redundant `mtp_layers.0` weight pass per accepted speculative step!
    fn finalize_speculative_verify_lane(
        &mut self,
        lane: usize,
        pos0: usize,
        anchor: u32,
        drafts: &[u32],
        verify_rows: usize,
        accepted_drafts: usize,
    ) -> Result<()> {
        let keep_rows = 1 + accepted_drafts;
        let has_mtp = self.weights.mtp.is_some();
        let v = self.sc.verify.as_mut().expect("verify scratch");
        nemochonk_commit_or_rollback_verify_with_mtp_copy(
            &*self.backend,
            &self.cfg,
            &self.weights,
            &mut self.kv_pool,
            &mut self.lanes[lane],
            v,
            pos0,
            verify_rows,
            keep_rows,
            has_mtp,
            self.compute_stream,
        )?;
        if self.lanes[lane].suffix.len() == pos0 {
            self.lanes[lane].suffix.push(anchor);
            if accepted_drafts > 0 {
                self.lanes[lane].suffix.extend(&drafts[..accepted_drafts]);
            }
        }

        if accepted_drafts > 0 && has_mtp {
            self.lanes[lane].pending_mtp_tokens.clear();
            self.lanes[lane]
                .pending_mtp_tokens
                .extend_from_slice(&drafts[..accepted_drafts]);
        } else {
            self.lanes[lane].pending_mtp_tokens.clear();
        }
        self.lanes[lane].mtp_pos = pos0;
        self.pager.sync_direct_pcie_hits_and_adapt(self.compute_stream, keep_rows)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize_tree_verify_lane(
        &mut self,
        lane: usize,
        pos0: usize,
        anchor: u32,
        branch_a: &[u32],
        branch_b: &[u32],
        k_a: usize,
        branch_split: usize,
        win_branch: usize,
        accepted_drafts: usize,
    ) -> Result<()> {
        let keep_rows = 1 + accepted_drafts;
        let win_drafts = if win_branch == 0 { branch_a } else { branch_b };
        nemochonk_commit_tree_verify(
            &*self.backend,
            &self.cfg,
            &self.weights,
            &mut self.kv_pool,
            &self.ik_pool,
            &mut self.lanes[lane],
            &mut self.sc,
            pos0,
            k_a,
            branch_split,
            win_branch,
            accepted_drafts,
            self.compute_stream,
        )?;
        if self.lanes[lane].suffix.len() == pos0 {
            self.lanes[lane].suffix.push(anchor);
            if accepted_drafts > 0 {
                self.lanes[lane]
                    .suffix
                    .extend(&win_drafts[..accepted_drafts]);
            }
        }

        if accepted_drafts > 0 && self.weights.mtp.is_some() {
            let verify_trunk_h = self.sc.verify.as_ref().unwrap().verify_trunk_h;
            let h = self.cfg.hidden_size;
            if win_branch == 0 {
                self.backend.vec_copy(
                    self.lanes[lane].pending_mtp_h,
                    verify_trunk_h,
                    keep_rows * h,
                    self.compute_stream,
                )?;
            } else {
                self.backend.vec_copy_batch(
                    &[
                        (self.lanes[lane].pending_mtp_h, verify_trunk_h, h),
                        (
                            self.lanes[lane].pending_mtp_h.slice(h * 4, accepted_drafts * h * 4),
                            verify_trunk_h.slice(branch_split * h * 4, accepted_drafts * h * 4),
                            accepted_drafts * h,
                        ),
                    ],
                    self.compute_stream,
                )?;
            }
            self.lanes[lane].pending_mtp_tokens.clear();
            self.lanes[lane]
                .pending_mtp_tokens
                .extend_from_slice(&win_drafts[..accepted_drafts]);
        } else {
            self.lanes[lane].pending_mtp_tokens.clear();
        }
        self.lanes[lane].mtp_pos = pos0;
        self.pager.sync_direct_pcie_hits_and_adapt(self.compute_stream, keep_rows)?;
        Ok(())
    }

    /// Lossless greedy MTP speculative step (`depth = 1..=3`) on `lane`, emitting `1..=depth+1` tokens.
    pub fn speculative_step_greedy_lane(&mut self, lane: usize, anchor: u32) -> Result<Vec<u32>> {
        if !self.mtp_ready_for_lane(lane) {
            return Ok(vec![self.decode_step_greedy_lane(lane, anchor)?]);
        }

        let pos0 = self.lanes[lane].pos;
        let depth = if self.mtp_depth >= 3 && adaptive_mtp_depth_enabled() {
            let eff = select_adaptive_mtp_depth(
                self.mtp_depth,
                mtp_max_adaptive_depth(),
                self.lane_mtp_depth[lane],
                self.recent_mtp_accept_ema[lane],
            );
            self.lane_mtp_depth[lane] = eff;
            eff
        } else {
            self.mtp_depth
        }
        .min(self.lanes[lane].max_seq.saturating_sub(pos0 + 2))
        .max(1);

        // Wave 18A / 11B / 14B: 0-ULP lossless CPU Structural Template Suffix + Exact Suffix Big-Jump.
        // Template matching fires FIRST when a confirmed repeating template predicts >= 5 tokens
        // (including linear integer slots), bypassing `suffix_cooldown` and MTP EMA gating with its
        // own short cooldown (`2` steps when `accepted_drafts < 3`). Exact n-gram matching follows.
        if (suffix_template_enabled() || suffix_spec_enabled())
            && self.force_tree_mtp != Some(true)
            && self.sc.verify.is_some()
            && self.lanes[lane].images.is_empty()
            && self.lanes[lane].suffix.len() == pos0
        {
            let alloc_cap = self.lanes[lane].pages.len() * FP8_KV_PAGE_POS;
            let free_cap = (self.kv_pool.free_page_count() + self.elastic_kv_growable_pages())
                * FP8_KV_PAGE_POS;
            let avail_kv = (alloc_cap + free_cap).saturating_sub(pos0 + 1);
            let avail_seq = self.lanes[lane].max_seq.saturating_sub(pos0 + 2);
            let max_k = suffix_max_draft()
                .min(NC_VERIFY_MAX_ROWS - 1)
                .min(self.sc.max_rows.saturating_sub(1))
                .min(avail_seq)
                .min(avail_kv);

            let mut suffix_drafts = [0u32; NC_VERIFY_MAX_ROWS - 1];
            let mut matched_k = 0usize;
            let mut is_template_match = false;

            if suffix_template_enabled() && self.suffix_template_cooldown[lane] == 0 && max_k >= 4 {
                let kt = self.lanes[lane].suffix.match_template_drafts(
                    anchor,
                    self.numeric_token_map.as_deref(),
                    4,
                    max_k,
                    &mut suffix_drafts,
                );
                if kt >= 4 {
                    matched_k = kt;
                    is_template_match = true;
                }
            }

            if matched_k == 0 && suffix_spec_enabled() && self.suffix_cooldown[lane] == 0 {
                if let Some(min_draft) = effective_suffix_min_draft(
                    suffix_min_draft(),
                    self.recent_mtp_accept_ema[lane],
                    suffix_mtp_ema_skip_threshold(),
                ) {
                    let exact_max_k = max_k.min(suffix_exact_max_draft());
                    if exact_max_k >= min_draft {
                        let min_key = suffix_min_key();
                        let ke = self.lanes[lane].suffix.match_drafts(
                            anchor,
                            min_key,
                            min_draft,
                            exact_max_k,
                            &mut suffix_drafts,
                        );
                        if ke >= min_draft {
                            matched_k = ke;
                        }
                    }
                }
            }

            if matched_k > 0 {
                let k = matched_k;
                self.ensure_kv_pages_for(lane, pos0 + 1 + k)?;
                // CRITICAL MTP KV COHERENCE: Flush deferred accepted-draft MTP KV refresh
                // before jumping so consecutive suffix jumps never leave a hole in mtp_layers.0 KV!
                if !self.lanes[lane].pending_mtp_tokens.is_empty() {
                    self.flush_pending_mtp_sync_lane(lane)?;
                }

                let m = 1 + k;
                let mut block = [0u32; NC_VERIFY_MAX_ROWS];
                block[0] = anchor;
                block[1..m].copy_from_slice(&suffix_drafts[..k]);

                let t_ver = Instant::now();
                self.pager.defer_doorbell_finish = true;
                let fwd_res = nemochonk_forward_rows(
                    &*self.backend,
                    &self.cfg,
                    &self.weights,
                    &mut self.pager,
                    &mut self.kv_pool,
                    &self.ik_pool,
                    &mut self.lanes[lane],
                    &self.sc,
                    &block[..m],
                    0,
                    true,
                    self.compute_stream,
                );
                self.pager.defer_doorbell_finish = false;
                fwd_res?;

                self.run_lm_head_verify_argmax(self.sc.final_h, self.sc.argmax_ids, m)?;
                self.pager.flush_pending_doorbell(self.compute_stream)?;

                let mut raw_ids = [0u8; NC_VERIFY_MAX_ROWS * 4];
                self.backend.memcpy_d2h_sync(
                    &mut raw_ids[..m * 4],
                    self.sc.argmax_ids.slice(0, m * 4),
                    0,
                    self.compute_stream,
                )?;
                self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;

                let mut target_preds = [0u32; NC_VERIFY_MAX_ROWS];
                for i in 0..m {
                    target_preds[i] =
                        u32::from_le_bytes(raw_ids[i * 4..(i + 1) * 4].try_into().unwrap());
                }

                let (emitted, accepted_drafts) =
                    accept_greedy_drafts(&suffix_drafts[..k], &target_preds[..m]);

                self.spec_stats.steps += 1;
                self.spec_stats.drafted += k as u64;
                self.spec_stats.accepted += accepted_drafts as u64;
                self.suffix_steps += 1;
                if is_template_match {
                    self.suffix_template_steps += 1;
                }
                self.suffix_drafted += k as u64;
                self.suffix_accepted += accepted_drafts as u64;
                if is_template_match {
                    if accepted_drafts < 3 {
                        self.suffix_template_cooldown[lane] = 4;
                    }
                } else if accepted_drafts < 4 {
                    self.suffix_cooldown[lane] = 8;
                }

                let t_rb = Instant::now();
                self.finalize_speculative_verify_lane(
                    lane,
                    pos0,
                    anchor,
                    &suffix_drafts[..k],
                    m,
                    accepted_drafts,
                )?;
                self.spec_stats.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
                return Ok(emitted);
            }
        }

        let use_zero_sync = (self.pager.all_resident || self.pager.direct_pcie_mtp_draft_enabled())
            && self.weights.draft_emb_dev.is_some()
            && self.lanes[lane].images.is_empty()
            && self.backend.supports_nemochonk_zero_sync_draft();

        let (tree_ka, tree_kb) = tree_mtp_ka_kb();
        let tree_m = 1 + tree_ka + tree_kb;
        let use_tree_mtp = self.force_tree_mtp.unwrap_or_else(tree_mtp_enabled)
            && self.mtp_depth >= 3
            && use_zero_sync
            && self.backend.supports_nemochonk_tree_mtp()
            && (self.kv_pool.bf16_mode || self.ik_pool.fp8_mode)
            && self.sc.verify.as_ref().map_or(false, |v| {
                v.gdp_state_anchor.len() == self.cfg.num_gdp_blocks
            })
            && self.recent_mtp_accept_ema[lane] < tree_mtp_linear_ema_threshold()
            // Above `cfg.dsa_topk` (2048), `dsa_indexer_topk` is causal without `tree_mask`, so
            // Branch B rows could spend up to `k_a` top-k slots on masked Branch A siblings.
            // Keep Tree-MTP strictly within the dense-DSA regime for 100% 0-ULP bit-exactness
            // at all context lengths (including long-context needles and quality tasks).
            && pos0 + tree_m <= self.cfg.dsa_topk
            && pos0 + tree_m < self.lanes[lane].max_seq;

        let need_len = if use_tree_mtp {
            pos0 + tree_m.max(depth + 1)
        } else {
            pos0 + depth + 1
        };
        self.ensure_kv_pages_for(lane, need_len)?;
        // Pre-ensure this lane's page table before drafting so a 64-token page boundary never
        // triggers a mid-step `upload_page_table` H2D copy between draft and verify!
        self.lanes[lane].ensure_pages(need_len, &mut self.kv_pool, self.compute_stream)?;

        if use_tree_mtp {
            let branch_split = 1 + tree_ka;
            let tree_mask = build_two_branch_tree_mask(tree_m, branch_split);
            let n_draft = tree_ka + tree_kb;

            let t_draft = Instant::now();
            let mtp_w = self.weights.mtp.as_ref().unwrap();
            nemochonk_mtp_draft_tree_greedy_zero_sync(
                &*self.backend,
                &self.cfg,
                &self.weights,
                mtp_w,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                anchor,
                tree_ka,
                tree_kb,
                self.fused_lmhead_supported,
                self.lm_head_q4_cert.as_ref(),
                self.compute_stream,
            )?;
            self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

            let t_ver = Instant::now();
            self.pager.defer_doorbell_finish = true;
            let fwd_res = nemochonk_forward_tree_verify(
                &*self.backend,
                &self.cfg,
                &self.weights,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                tree_m,
                branch_split,
                tree_mask,
                self.compute_stream,
            );
            self.pager.defer_doorbell_finish = false;
            fwd_res?;

            let preds_off = NC_VERIFY_MAX_ROWS * 4;
            let d2h_bytes = preds_off + tree_m * 4;
            self.run_lm_head_verify_argmax(
                self.sc.final_h,
                self.sc.spec_d2h_buf.slice(preds_off, tree_m * 4),
                tree_m,
            )?;
            self.pager.flush_pending_doorbell(self.compute_stream)?;

            let mut raw = [0u8; NC_VERIFY_MAX_ROWS * 8];
            self.backend.memcpy_d2h_sync(
                &mut raw[..d2h_bytes],
                self.sc.spec_d2h_buf.slice(0, d2h_bytes),
                0,
                self.compute_stream,
            )?;
            self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;

            let mut drafts = [0u32; 8];
            for i in 0..n_draft {
                drafts[i] = u32::from_le_bytes(raw[i * 4..(i + 1) * 4].try_into().unwrap());
            }
            let mut target_preds = [0u32; 8];
            for i in 0..tree_m {
                target_preds[i] = u32::from_le_bytes(
                    raw[preds_off + i * 4..preds_off + (i + 1) * 4].try_into().unwrap(),
                );
            }
            let branch_a = &drafts[..tree_ka];
            let branch_b = &drafts[tree_ka..n_draft];
            let (emitted, win_branch, accepted_drafts) =
                accept_greedy_tree_drafts(branch_a, branch_b, &target_preds[..tree_m]);

            self.spec_stats.steps += 1;
            self.spec_stats.drafted += n_draft as u64;
            self.spec_stats.accepted += accepted_drafts as u64;
            self.tree_steps += 1;
            if win_branch == 1 {
                self.tree_branch_b_wins += 1;
            }
            self.tree_accepted += accepted_drafts as u64;
            self.recent_mtp_accept_ema[lane] =
                update_mtp_accept_ema(self.recent_mtp_accept_ema[lane], accepted_drafts);
            self.suffix_cooldown[lane] = self.suffix_cooldown[lane].saturating_sub(1);
            self.suffix_template_cooldown[lane] = self.suffix_template_cooldown[lane].saturating_sub(1);

            let t_rb = Instant::now();
            self.finalize_tree_verify_lane(
                lane,
                pos0,
                anchor,
                branch_a,
                branch_b,
                tree_ka,
                branch_split,
                win_branch,
                accepted_drafts,
            )?;
            self.spec_stats.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
            return Ok(emitted);
        }

        let (drafts, target_preds, m) = if use_zero_sync {
            let t_draft = Instant::now();
            let mtp_w = self.weights.mtp.as_ref().unwrap();
            nemochonk_mtp_draft_greedy_zero_sync(
                &*self.backend,
                &self.cfg,
                &self.weights,
                mtp_w,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                anchor,
                depth,
                self.fused_lmhead_supported,
                self.lm_head_q4_cert.as_ref(),
                self.compute_stream,
            )?;
            self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

            let m = 1 + depth;
            let t_ver = Instant::now();
            self.pager.defer_doorbell_finish = true;
            let fwd_res = nemochonk_forward_rows_preloaded_emb(
                &*self.backend,
                &self.cfg,
                &self.weights,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                m,
                0,
                true,
                self.compute_stream,
            );
            self.pager.defer_doorbell_finish = false;
            fwd_res?;
            let preds_off = NC_VERIFY_MAX_ROWS * 4;
            let d2h_bytes = preds_off + m * 4;
            self.run_lm_head_verify_argmax(
                self.sc.final_h,
                self.sc.spec_d2h_buf.slice(preds_off, m * 4),
                m,
            )?;
            self.pager.flush_pending_doorbell(self.compute_stream)?;
            let mut raw = [0u8; NC_VERIFY_MAX_ROWS * 8];
            self.backend.memcpy_d2h_sync(
                &mut raw[..d2h_bytes],
                self.sc.spec_d2h_buf.slice(0, d2h_bytes),
                0,
                self.compute_stream,
            )?;
            self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;

            let mut drafts = Vec::with_capacity(depth);
            for i in 0..depth {
                drafts.push(u32::from_le_bytes(raw[i * 4..(i + 1) * 4].try_into().unwrap()));
            }
            let mut target_preds = [0u32; NC_VERIFY_MAX_ROWS];
            for i in 0..m {
                target_preds[i] = u32::from_le_bytes(
                    raw[preds_off + i * 4..preds_off + (i + 1) * 4].try_into().unwrap(),
                );
            }
            (drafts, target_preds, m)
        } else {
            let t_draft = Instant::now();
            let mtp_w = self.weights.mtp.as_ref().unwrap();
            let drafts = nemochonk_mtp_draft_greedy(
                &*self.backend,
                &self.cfg,
                &self.weights,
                mtp_w,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                anchor,
                depth,
                self.fused_lmhead_supported,
                self.compute_stream,
            )?;
            self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

            let n_draft = drafts.len();
            let m = 1 + n_draft;
            let mut block = Vec::with_capacity(m);
            block.push(anchor);
            block.extend_from_slice(&drafts);

            let t_ver = Instant::now();
            let use_fused = self.lmhead_fused_usable(m);
            self.pager.defer_doorbell_finish = true;
            let fwd_res = nemochonk_forward_rows(
                &*self.backend,
                &self.cfg,
                &self.weights,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                &block,
                0,
                true,
                self.compute_stream,
            );
            self.pager.defer_doorbell_finish = false;
            fwd_res?;

            if use_fused {
                self.run_fused_lmhead_argmax(self.sc.final_h, m)?;
            } else {
                self.run_lm_head_verify_argmax(self.sc.final_h, self.sc.argmax_ids, m)?;
            }
            self.pager.flush_pending_doorbell(self.compute_stream)?;

            let mut raw_ids = [0u8; NC_VERIFY_MAX_ROWS * 4];
            self.backend.memcpy_d2h_sync(
                &mut raw_ids[..m * 4],
                self.sc.argmax_ids.slice(0, m * 4),
                0,
                self.compute_stream,
            )?;
            self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;

            let mut target_preds = [0u32; NC_VERIFY_MAX_ROWS];
            for i in 0..m {
                target_preds[i] = u32::from_le_bytes(raw_ids[i * 4..(i + 1) * 4].try_into().unwrap());
            }
            (drafts, target_preds, m)
        };
        let n_draft = drafts.len();

        let mut accepted_drafts = 0usize;
        let mut emitted = Vec::with_capacity(m);
        for i in 0..n_draft {
            let pred = target_preds[i];
            emitted.push(pred);
            if pred == drafts[i] {
                accepted_drafts += 1;
            } else {
                break;
            }
        }
        if accepted_drafts == n_draft {
            emitted.push(target_preds[n_draft]);
        }

        self.spec_stats.steps += 1;
        self.spec_stats.drafted += n_draft as u64;
        self.spec_stats.accepted += accepted_drafts as u64;
        self.recent_mtp_accept_ema[lane] =
            update_mtp_accept_ema(self.recent_mtp_accept_ema[lane], accepted_drafts);
        self.suffix_cooldown[lane] = self.suffix_cooldown[lane].saturating_sub(1);
        self.suffix_template_cooldown[lane] = self.suffix_template_cooldown[lane].saturating_sub(1);

        let t_rb = Instant::now();
        self.finalize_speculative_verify_lane(lane, pos0, anchor, &drafts, m, accepted_drafts)?;
        self.spec_stats.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
        Ok(emitted)
    }

    /// Lossless phase-aware stochastic MTP speculative step (`temperature, top_p, top_k, min_p`) on `lane`.
    #[allow(clippy::too_many_arguments)]
    pub fn speculative_step_phase_lane(
        &mut self,
        lane: usize,
        anchor: u32,
        mut phase: PhaseTempConfig,
        top_p: f32,
        top_k: usize,
        min_p: f32,
        rng_state: &mut u64,
    ) -> Result<Vec<u32>> {
        let draft_temp = phase.effective_temp();
        if phase.max_temp() <= 1e-4 || (!phase.has_phase_split() && draft_temp <= 1e-4) {
            return self.speculative_step_greedy_lane(lane, anchor);
        }
        if !self.mtp_ready_for_lane(lane) {
            if draft_temp <= 1e-4 {
                return Ok(vec![self.decode_step_greedy_lane(lane, anchor)?]);
            }
            let lg = self.decode_step_lane(lane, anchor)?;
            return Ok(vec![sample_from_logits_min_p(
                &lg, draft_temp, top_p, top_k, min_p, rng_state,
            )]);
        }

        let pos0 = self.lanes[lane].pos;
        let depth = self.mtp_depth;
        self.ensure_kv_pages_for(lane, pos0 + depth + 1)?;
        // Pre-ensure this lane's page table before drafting so a 64-token page boundary never
        // triggers a mid-step `upload_page_table` H2D copy between draft and verify!
        self.lanes[lane].ensure_pages(pos0 + depth + 1, &mut self.kv_pool, self.compute_stream)?;

        const FILTER_CAP: usize = 256;
        const Q_SLOT_WORDS: usize = 1 + 2 * FILTER_CAP;
        const Q_SLOT_BYTES: usize = Q_SLOT_WORDS * 4;
        let use_zero_sync = (self.pager.all_resident || self.pager.direct_pcie_mtp_draft_enabled())
            && self.weights.draft_emb_dev.is_some()
            && self.lanes[lane].images.is_empty()
            && self.backend.supports_nemochonk_zero_sync_draft()
            && draft_temp > 1e-4
            && mtp_confidence() == 0.0
            && depth <= 4;

        let mut raw_buf = [0u8; 24 * 1024];
        let (drafts, q_dists, m, ver_off) = if use_zero_sync {
            let t_draft = Instant::now();
            let mtp_w = self.weights.mtp.as_ref().unwrap();
            nemochonk_mtp_draft_sampled_zero_sync(
                &*self.backend,
                &self.cfg,
                &self.weights,
                mtp_w,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                anchor,
                depth,
                draft_temp,
                top_p,
                top_k,
                min_p,
                rng_state,
                self.compute_stream,
            )?;
            self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

            let m = 1 + depth;
            let t_ver = Instant::now();
            self.pager.defer_doorbell_finish = true;
            let fwd_res = nemochonk_forward_rows_preloaded_emb(
                &*self.backend,
                &self.cfg,
                &self.weights,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                m,
                0,
                true,
                self.compute_stream,
            );
            self.pager.defer_doorbell_finish = false;
            fwd_res?;
            let cert_margin = Self::cert_margin_for_row(phase.max_temp(), top_p, min_p, 1.0);
            self.run_lm_head_verify(self.sc.final_h, m, cert_margin)?;

            let vocab = self.cfg.vocab_size;
            let fbuf = self.sc.logits_filter_buf;
            let row_max = fbuf.slice(0, m * 4);
            let scratch = fbuf.slice(m * 4, m * 32 * 4);
            let ver_off = 32 + depth * Q_SLOT_BYTES;
            let counts = self.sc.spec_d2h_buf.slice(ver_off, m * 4);
            let out_idx = self.sc.spec_d2h_buf.slice(ver_off + m * 4, m * FILTER_CAP * 4);
            let out_val = self
                .sc
                .spec_d2h_buf
                .slice(ver_off + m * 4 + m * FILTER_CAP * 4, m * FILTER_CAP * 4);
            let margin = (20.0 * phase.max_temp().max(0.05)).max(1.0);
            self.backend.logits_filter_rows(
                out_idx,
                out_val,
                counts,
                row_max,
                scratch,
                self.sc.logits,
                m,
                vocab,
                margin,
                FILTER_CAP,
                self.compute_stream,
            )?;
            let t_rec_ms = t_ver.elapsed().as_secs_f64() * 1000.0;
            self.pager.flush_pending_doorbell(self.compute_stream)?;
            let t_fl_ms = t_ver.elapsed().as_secs_f64() * 1000.0;

            let total_d2h = ver_off + (m + 2 * m * FILTER_CAP) * 4;
            self.backend.memcpy_d2h_sync(
                &mut raw_buf[..total_d2h],
                self.sc.spec_d2h_buf.slice(0, total_d2h),
                0,
                self.compute_stream,
            )?;
            let t_tot_ms = t_ver.elapsed().as_secs_f64() * 1000.0;
            self.spec_stats.verify_ms += t_tot_ms;
            if std::env::var("SMALLTIDE_DOORBELL_PROF").is_ok_and(|v| v.trim() == "1")
                && (self.spec_stats.steps < 5 || self.spec_stats.steps % 16 == 0)
            {
                eprintln!(
                    "[ver-prof] step={} rec={:.2}ms flush_db={:.2}ms d2h={:.2}ms tot={:.2}ms",
                    self.spec_stats.steps,
                    t_rec_ms,
                    t_fl_ms - t_rec_ms,
                    t_tot_ms - t_fl_ms,
                    t_tot_ms
                );
            }

            let mut drafts = Vec::with_capacity(depth);
            let mut q_dists = Vec::with_capacity(depth);
            for d in 0..depth {
                drafts.push(u32::from_le_bytes(raw_buf[d * 4..(d + 1) * 4].try_into().unwrap()));
                let qb = 32 + d * Q_SLOT_BYTES;
                let qw = |w: usize| {
                    u32::from_le_bytes(raw_buf[qb + w * 4..qb + (w + 1) * 4].try_into().unwrap())
                };
                let cnt = (qw(0) as usize).min(FILTER_CAP);
                let mut q = Vec::with_capacity(cnt.max(1));
                for j in 0..cnt {
                    q.push((qw(1 + j), f32::from_bits(qw(1 + FILTER_CAP + j))));
                }
                if q.is_empty() {
                    q.push((drafts[d], 1.0));
                }
                q_dists.push(q);
            }
            (drafts, q_dists, m, ver_off)
        } else {
            let t_draft = Instant::now();
            let mtp_w = self.weights.mtp.as_ref().unwrap();
            let (drafts, q_dists) = nemochonk_mtp_draft_sampled(
                &*self.backend,
                &self.cfg,
                &self.weights,
                mtp_w,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                anchor,
                depth,
                draft_temp,
                top_p,
                top_k,
                min_p,
                self.fused_lmhead_supported,
                rng_state,
                self.compute_stream,
            )?;
            self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

            let n_draft = drafts.len();
            let m = 1 + n_draft;
            let mut block = Vec::with_capacity(m);
            block.push(anchor);
            block.extend_from_slice(&drafts);

            let t_ver = Instant::now();
            self.pager.defer_doorbell_finish = true;
            let fwd_res = nemochonk_forward_rows(
                &*self.backend,
                &self.cfg,
                &self.weights,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                &block,
                0,
                true,
                self.compute_stream,
            );
            self.pager.defer_doorbell_finish = false;
            fwd_res?;
            let cert_margin = Self::cert_margin_for_row(phase.max_temp(), top_p, min_p, 1.0);
            self.run_lm_head_verify(self.sc.final_h, m, cert_margin)?;

            let vocab = self.cfg.vocab_size;
            let fbuf = self.sc.logits_filter_buf;
            let row_max = fbuf.slice(0, m * 4);
            let scratch = fbuf.slice(m * 4, m * 32 * 4);
            let d2h_base = (m + m * 32) * 4;
            let counts = fbuf.slice(d2h_base, m * 4);
            let out_idx = fbuf.slice(d2h_base + m * 4, m * FILTER_CAP * 4);
            let out_val = fbuf.slice(d2h_base + m * 4 + m * FILTER_CAP * 4, m * FILTER_CAP * 4);
            let margin = (20.0 * phase.max_temp().max(0.05)).max(1.0);
            self.backend.logits_filter_rows(
                out_idx,
                out_val,
                counts,
                row_max,
                scratch,
                self.sc.logits,
                m,
                vocab,
                margin,
                FILTER_CAP,
                self.compute_stream,
            )?;
            self.pager.flush_pending_doorbell(self.compute_stream)?;

            let d2h_bytes = (m + 2 * m * FILTER_CAP) * 4;
            self.backend.memcpy_d2h_sync(
                &mut raw_buf[..d2h_bytes],
                fbuf.slice(d2h_base, d2h_bytes),
                0,
                self.compute_stream,
            )?;
            self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;
            (drafts, q_dists, m, 0usize)
        };
        let n_draft = drafts.len();
        let raw = &raw_buf[ver_off..];

        let word = |w: usize| u32::from_le_bytes(raw[w * 4..(w + 1) * 4].try_into().unwrap());
        let idx_base = m;
        let val_base = m + m * FILTER_CAP;
        let row_p_dist = |row: usize, row_temp: f32| -> Result<Vec<(u32, f32)>> {
            let cnt = word(row) as usize;
            if cnt > 0 && cnt <= FILTER_CAP {
                if row_temp <= 1e-4 {
                    let mut best_id = word(idx_base + row * FILTER_CAP);
                    let mut best_v = f32::from_bits(word(val_base + row * FILTER_CAP));
                    for j in 1..cnt {
                        let v = f32::from_bits(word(val_base + row * FILTER_CAP + j));
                        if v > best_v {
                            best_v = v;
                            best_id = word(idx_base + row * FILTER_CAP + j);
                        }
                    }
                    return Ok(vec![(best_id, 1.0)]);
                }
                let inv_t = 1.0 / row_temp;
                let mut cands = Vec::with_capacity(cnt);
                for j in 0..cnt {
                    let id = word(idx_base + row * FILTER_CAP + j);
                    let v = f32::from_bits(word(val_base + row * FILTER_CAP + j));
                    cands.push((id, v * inv_t));
                }
                Ok(finalize_scaled_probs_min_p(cands, top_p, top_k, min_p))
            } else {
                let full = self.download_logits_row(row)?;
                if row_temp <= 1e-4 {
                    Ok(vec![(argmax_logits(&full), 1.0)])
                } else {
                    Ok(truncated_target_probs_min_p(
                        &full, row_temp, top_p, top_k, min_p,
                    ))
                }
            }
        };

        let (emitted, accepted_drafts) = verify_speculative_window_with_phase(
            &drafts,
            &q_dists,
            &mut phase,
            row_p_dist,
            rng_state,
        )?;

        self.spec_stats.steps += 1;
        self.spec_stats.drafted += n_draft as u64;
        self.spec_stats.accepted += accepted_drafts as u64;
        self.recent_mtp_accept_ema[lane] =
            update_mtp_accept_ema(self.recent_mtp_accept_ema[lane], accepted_drafts);
        self.suffix_cooldown[lane] = self.suffix_cooldown[lane].saturating_sub(1);
        self.suffix_template_cooldown[lane] = self.suffix_template_cooldown[lane].saturating_sub(1);

        let t_rb = Instant::now();
        self.finalize_speculative_verify_lane(lane, pos0, anchor, &drafts, m, accepted_drafts)?;
        self.spec_stats.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
        Ok(emitted)
    }

    #[inline]
    pub fn supports_batched_speculative(&self) -> bool {
        self.mtp_depth > 0
            && self.weights.mtp.is_some()
            && self.batch_verify.len() == self.lanes.len()
            && self.lanes.len() > 1
    }

    #[inline]
    pub fn batched_spec_depth(&self, batch_len: usize) -> usize {
        if !self.supports_batched_speculative() {
            return 0;
        }
        select_batch_mtp_depth(
            batch_len,
            self.mtp_depth,
            self.weights.precision == DensePrecision::Bf16,
        )
    }

    #[inline]
    fn mtp_ready_for_batch_lane(&self, lane: usize, depth: usize) -> bool {
        let st = &self.lanes[lane];
        self.supports_batched_speculative()
            && depth > 0
            && st.pos > 0
            && st.has_last_trunk_h
            && st.mtp_pos + st.pending_mtp_tokens.len() + 1 == st.pos
            && st.pos + depth + 1 < st.max_seq
    }

    /// Batched MTP speculative decode step across `2..=8` concurrent lanes:
    /// - `C=2`: `depth = min(mtp_depth, 3)` -> `4` verify rows/lane (`8` rows total <= `8`).
    /// - `C=3..4`: `depth = min(mtp_depth, 2)` (`C=4` BF16 defaults to `1`) -> `2..3` verify rows/lane (`6..12` rows total).
    /// - `C=5..8`: `depth = min(mtp_depth, 1)` -> `2` verify rows/lane (`10..16` rows total).
    /// Uses fast `argmax_rows_fast` (`<= 64` B D2H) when all lanes are greedy, or `logits_filter_rows`
    /// lossless Leviathan rejection sampling when any lane is stochastic.
    pub fn decode_speculative_batch(
        &mut self,
        reqs: &mut [BatchDecodeReq<'_>],
        phases: &[PhaseTempConfig],
        min_ps: &[f32],
    ) -> Result<Vec<Vec<u32>>> {
        let b_len = reqs.len();
        if b_len == 0 {
            return Ok(Vec::new());
        }
        let d = self.batched_spec_depth(b_len);
        if d == 0
            || phases.len() != b_len
            || !reqs.iter().all(|r| self.mtp_ready_for_batch_lane(r.lane, d))
        {
            return self
                .decode_step_batch(reqs, min_ps)
                .map(|toks| toks.into_iter().map(|t| vec![t]).collect());
        }

        // Flush any lane whose deferred pending count exceeds this batch depth (e.g. c=1 D=3 -> c=2 D=2,
        // or c=4 D=2 -> c=5 D=1) so `sum(rows0) <= NC_BATCH_SPEC_MAX_ROWS (16)` always holds!
        for r in reqs.iter() {
            if self.lanes[r.lane].pending_mtp_tokens.len() > d {
                self.flush_pending_mtp_sync_lane(r.lane)?;
            }
        }

        let w_rows = 1 + d;
        let total_rows = b_len * w_rows;
        debug_assert!(total_rows <= NC_BATCH_SPEC_MAX_ROWS);

        let mut batch_anchors = [(0usize, 0u32); NC_BATCH_MAX_LANES];
        let mut pos0 = [0usize; NC_BATCH_MAX_LANES];
        let mut draft_temps = [0.0f32; NC_BATCH_MAX_LANES];
        let mut top_ps = [1.0f32; NC_BATCH_MAX_LANES];
        let mut top_ks = [0usize; NC_BATCH_MAX_LANES];
        let mut lane_min_ps = [0.0f32; NC_BATCH_MAX_LANES];
        let mut rng_states = [0u64; NC_BATCH_MAX_LANES];
        let mut total_additional_pages = 0usize;

        for (b, r) in reqs.iter().enumerate() {
            let l = r.lane;
            batch_anchors[b] = (l, r.token);
            pos0[b] = self.lanes[l].pos;
            draft_temps[b] = phases[b].effective_temp();
            top_ps[b] = r.top_p;
            top_ks[b] = r.top_k;
            lane_min_ps[b] = min_ps.get(b).copied().unwrap_or(0.0);
            rng_states[b] = r.rng_state;
            let need = (pos0[b] + w_rows).div_ceil(FP8_KV_PAGE_POS);
            total_additional_pages += need.saturating_sub(self.lanes[l].pages.len());
        }

        if total_additional_pages > self.kv_pool.free_page_count() {
            let deficit = total_additional_pages - self.kv_pool.free_page_count();
            let _ = self.try_grow_elastic_kv(deficit)?;
        }
        // Pre-ensure every lane's page table for the full verify window BEFORE drafting so
        // `ensure_pages` inside `mtp_forward_batch` and `verify_batch` never triggers a
        // mid-step `upload_page_table` H2D copy that would break the fused AutoGraph run!
        for b in 0..b_len {
            let l = batch_anchors[b].0;
            self.lanes[l].ensure_pages(pos0[b] + w_rows, &mut self.kv_pool, self.compute_stream)?;
        }

        let vocab = self.cfg.vocab_size;
        let all_verify_greedy = phases.iter().all(|p| p.max_temp() <= 1e-4);
        let use_zero_sync_batch = all_verify_greedy
            && (self.pager.all_resident || self.pager.direct_pcie_mtp_draft_enabled())
            && self.weights.draft_emb_dev.is_some()
            && self.backend.supports_nemochonk_zero_sync_draft()
            && resolve_mtp_draft_vocab(vocab) <= self.weights.draft_emb_vocab
            && b_len * d <= NC_BATCH_DRAFT_IDS_WORDS
            && reqs.iter().all(|r| self.lanes[r.lane].images.is_empty());

        let mut emitted_all: Vec<Vec<u32>> = Vec::with_capacity(b_len);
        let mut accepted_all = [0usize; NC_BATCH_MAX_LANES];
        let drafts: Vec<Vec<u32>>;

        if use_zero_sync_batch {
            // 1. Zero-sync batched MTP drafting: ALL `d` depths + verify `sc.emb_in` on GPU!
            let t_draft = Instant::now();
            let mtp_w = self.weights.mtp.as_ref().unwrap();
            nemochonk_mtp_draft_batch_greedy_zero_sync(
                &*self.backend,
                &self.cfg,
                &self.weights,
                mtp_w,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes,
                &self.sc,
                &batch_anchors[..b_len],
                d,
                self.fused_lmhead_supported,
                self.lm_head_q4_cert.as_ref(),
                self.compute_stream,
            )?;
            self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

            // 2. Chained zero-H2D batched trunk verify forward (`B * (d + 1)` rows).
            let mut lane_indices = [0usize; NC_BATCH_MAX_LANES];
            for b in 0..b_len {
                lane_indices[b] = batch_anchors[b].0;
            }
            let cert_margin = (0..b_len).try_fold(0.0f32, |acc, b| {
                Self::cert_margin_for_row(phases[b].max_temp(), top_ps[b], lane_min_ps[b], 1.0)
                    .map(|m| acc.max(m))
            });
            let t_ver = Instant::now();
            nemochonk_forward_verify_batch_preloaded_emb(
                &*self.backend,
                &self.cfg,
                &self.weights,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes,
                &mut self.batch_verify,
                &self.sc,
                &lane_indices[..b_len],
                w_rows,
                false,
                self.compute_stream,
            )?;
            let preds_off = NC_BATCH_DRAFT_IDS_WORDS * 4;
            if cert_margin == Some(0.0) {
                self.run_lm_head_verify_argmax(
                    self.sc.final_h,
                    self.sc.spec_d2h_buf.slice(preds_off, total_rows * 4),
                    total_rows,
                )?;
            } else {
                self.run_lm_head_verify(self.sc.final_h, total_rows, cert_margin)?;
                self.backend.argmax_rows_fast(
                    self.sc.spec_d2h_buf.slice(preds_off, total_rows * 4),
                    self.sc.argmax_scratch,
                    self.sc.logits,
                    total_rows,
                    vocab,
                    self.compute_stream,
                )?;
            }

            // SINGLE D2H transfer + SINGLE `cuStreamSynchronize` for ALL draft IDs + verify preds!
            let d2h_bytes = preds_off + total_rows * 4;
            let mut raw = [0u8; NC_BATCH_DRAFT_IDS_WORDS * 4 + NC_BATCH_SPEC_MAX_ROWS * 4];
            self.backend.memcpy_d2h_sync(
                &mut raw[..d2h_bytes],
                self.sc.spec_d2h_buf.slice(0, d2h_bytes),
                0,
                self.compute_stream,
            )?;
            self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;

            let mut drafts_tmp: Vec<Vec<u32>> =
                (0..b_len).map(|_| Vec::with_capacity(d)).collect();
            for step in 0..d {
                for b in 0..b_len {
                    let s = batch_draft_id_slot(step, b_len, b);
                    let id = u32::from_le_bytes(raw[s * 4..(s + 1) * 4].try_into().unwrap());
                    drafts_tmp[b].push(id);
                }
            }
            drafts = drafts_tmp;

            let mut all_preds = [0u32; NC_BATCH_SPEC_MAX_ROWS];
            for i in 0..total_rows {
                all_preds[i] = u32::from_le_bytes(
                    raw[preds_off + i * 4..preds_off + (i + 1) * 4]
                        .try_into()
                        .unwrap(),
                );
            }
            for b in 0..b_len {
                let preds = &all_preds[b * w_rows..(b + 1) * w_rows];
                let (emitted, acc) = accept_greedy_drafts(&drafts[b], preds);
                emitted_all.push(emitted);
                accepted_all[b] = acc;
            }
        } else {
            // 1. Batched MTP drafting (`d` shared passes over `mtp_layers.0`).
            let t_draft = Instant::now();
            let mtp_w = self.weights.mtp.as_ref().unwrap();
            let (drafts_tmp, q_dists) = nemochonk_mtp_draft_batch(
                &*self.backend,
                &self.cfg,
                &self.weights,
                mtp_w,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes,
                &self.sc,
                &batch_anchors[..b_len],
                d,
                &draft_temps[..b_len],
                &top_ps[..b_len],
                &top_ks[..b_len],
                &lane_min_ps[..b_len],
                &mut rng_states[..b_len],
                self.lm_head_q4_cert.as_ref(),
                self.compute_stream,
            )?;
            drafts = drafts_tmp;
            self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

            // 2. Shared batched trunk verify forward (`B * (d + 1)` rows).
            let mut blocks: [[u32; NC_BATCH_VERIFY_LANE_ROWS]; NC_BATCH_MAX_LANES] =
                [[0u32; NC_BATCH_VERIFY_LANE_ROWS]; NC_BATCH_MAX_LANES];
            for b in 0..b_len {
                blocks[b][0] = batch_anchors[b].1;
                blocks[b][1..w_rows].copy_from_slice(&drafts[b]);
            }
            let verify_batch: Vec<(usize, &[u32])> = (0..b_len)
                .map(|b| (batch_anchors[b].0, &blocks[b][..w_rows]))
                .collect();

            let cert_margin = (0..b_len).try_fold(0.0f32, |acc, b| {
                Self::cert_margin_for_row(phases[b].max_temp(), top_ps[b], lane_min_ps[b], 1.0)
                    .map(|m| acc.max(m))
            });
            let t_ver = Instant::now();
            nemochonk_forward_verify_batch(
                &*self.backend,
                &self.cfg,
                &self.weights,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes,
                &mut self.batch_verify,
                &self.sc,
                &verify_batch,
                false,
                self.compute_stream,
            )?;
            if all_verify_greedy && cert_margin == Some(0.0) {
                self.run_lm_head_verify_argmax(self.sc.final_h, self.sc.argmax_ids, total_rows)?;
            } else {
                self.run_lm_head_verify(self.sc.final_h, total_rows, cert_margin)?;
            }

            if all_verify_greedy {
                if cert_margin != Some(0.0) {
                    self.backend.argmax_rows_fast(
                        self.sc.argmax_ids,
                        self.sc.argmax_scratch,
                        self.sc.logits,
                        total_rows,
                        vocab,
                        self.compute_stream,
                    )?;
                }
                let mut raw = [0u8; NC_BATCH_SPEC_MAX_ROWS * 4];
                self.backend.memcpy_d2h_sync(
                    &mut raw[..total_rows * 4],
                    self.sc.argmax_ids.slice(0, total_rows * 4),
                    0,
                    self.compute_stream,
                )?;
                self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;

                let mut all_preds = [0u32; NC_BATCH_SPEC_MAX_ROWS];
                for i in 0..total_rows {
                    all_preds[i] = u32::from_le_bytes(raw[i * 4..(i + 1) * 4].try_into().unwrap());
                }
                for b in 0..b_len {
                    let preds = &all_preds[b * w_rows..(b + 1) * w_rows];
                    let (emitted, acc) = accept_greedy_drafts(&drafts[b], preds);
                    emitted_all.push(emitted);
                    accepted_all[b] = acc;
                }
            } else {
                const FILTER_CAP: usize = 256;
                let max_temp = phases.iter().map(|p| p.max_temp()).fold(0.0f32, f32::max);
                let fbuf = self.sc.logits_filter_buf;
                let row_max = fbuf.slice(0, total_rows * 4);
                let scratch = fbuf.slice(total_rows * 4, total_rows * 32 * 4);
                let d2h_base = (total_rows + total_rows * 32) * 4;
                let counts = fbuf.slice(d2h_base, total_rows * 4);
                let out_idx = fbuf.slice(d2h_base + total_rows * 4, total_rows * FILTER_CAP * 4);
                let out_val = fbuf.slice(
                    d2h_base + total_rows * 4 + total_rows * FILTER_CAP * 4,
                    total_rows * FILTER_CAP * 4,
                );
                let margin = (20.0 * max_temp.max(0.05)).max(1.0);
                self.backend.logits_filter_rows(
                    out_idx,
                    out_val,
                    counts,
                    row_max,
                    scratch,
                    self.sc.logits,
                    total_rows,
                    vocab,
                    margin,
                    FILTER_CAP,
                    self.compute_stream,
                )?;
                let d2h_bytes = (total_rows + 2 * total_rows * FILTER_CAP) * 4;
                let mut raw = vec![0u8; d2h_bytes];
                self.backend.memcpy_d2h_sync(
                    &mut raw,
                    fbuf.slice(d2h_base, d2h_bytes),
                    0,
                    self.compute_stream,
                )?;
                self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;

                let word = |w: usize| u32::from_le_bytes(raw[w * 4..(w + 1) * 4].try_into().unwrap());
                let idx_base = total_rows;
                let val_base = total_rows + total_rows * FILTER_CAP;
                for b in 0..b_len {
                    let mut phase = phases[b];
                    let tp = top_ps[b];
                    let tk = top_ks[b];
                    let mp = lane_min_ps[b];
                    let row_off = b * w_rows;
                    let row_p_dist = |local_row: usize, row_temp: f32| -> Result<Vec<(u32, f32)>> {
                        let row = row_off + local_row;
                        let cnt = word(row) as usize;
                        if cnt > 0 && cnt <= FILTER_CAP {
                            if row_temp <= 1e-4 {
                                let mut best_id = word(idx_base + row * FILTER_CAP);
                                let mut best_v = f32::from_bits(word(val_base + row * FILTER_CAP));
                                for j in 1..cnt {
                                    let v = f32::from_bits(word(val_base + row * FILTER_CAP + j));
                                    if v > best_v {
                                        best_v = v;
                                        best_id = word(idx_base + row * FILTER_CAP + j);
                                    }
                                }
                                return Ok(vec![(best_id, 1.0)]);
                            }
                            let inv_t = 1.0 / row_temp;
                            let mut cands = Vec::with_capacity(cnt);
                            for j in 0..cnt {
                                let id = word(idx_base + row * FILTER_CAP + j);
                                let v = f32::from_bits(word(val_base + row * FILTER_CAP + j));
                                cands.push((id, v * inv_t));
                            }
                            Ok(finalize_scaled_probs_min_p(cands, tp, tk, mp))
                        } else {
                            let full = self.download_logits_row(row)?;
                            if row_temp <= 1e-4 {
                                Ok(vec![(argmax_logits(&full), 1.0)])
                            } else {
                                Ok(truncated_target_probs_min_p(&full, row_temp, tp, tk, mp))
                            }
                        }
                    };
                    let (emitted, acc) = verify_speculative_window_with_phase(
                        &drafts[b],
                        &q_dists[b],
                        &mut phase,
                        row_p_dist,
                        &mut rng_states[b],
                    )?;
                    emitted_all.push(emitted);
                    accepted_all[b] = acc;
                }
            }
        }

        for b in 0..b_len {
            reqs[b].rng_state = rng_states[b];
        }

        // 3. Batched commit/rollback across all lanes + stash deferred MTP hidden states for next d=0.
        let t_rb = Instant::now();
        let has_mtp = self.weights.mtp.is_some();
        let mut total_accepted = 0u64;
        let mut commit_items: [(usize, usize, usize, usize); NC_BATCH_MAX_LANES] =
            [(0, 0, 0, 0); NC_BATCH_MAX_LANES];
        for b in 0..b_len {
            let lane = batch_anchors[b].0;
            let acc = accepted_all[b];
            let keep_rows = 1 + acc;
            total_accepted += acc as u64;
            commit_items[b] = (lane, pos0[b], w_rows, keep_rows);
        }
        nemochonk_commit_or_rollback_verify_batch(
            &*self.backend,
            &self.cfg,
            &self.weights,
            &mut self.kv_pool,
            &mut self.lanes,
            &mut self.batch_verify,
            &commit_items[..b_len],
            has_mtp,
            self.compute_stream,
        )?;
        for b in 0..b_len {
            let lane = batch_anchors[b].0;
            let acc = accepted_all[b];
            if self.lanes[lane].suffix.len() == pos0[b] {
                self.lanes[lane].suffix.push(batch_anchors[b].1);
                if acc > 0 {
                    self.lanes[lane].suffix.extend(&drafts[b][..acc]);
                }
            }
            if acc > 0 && has_mtp {
                self.lanes[lane].pending_mtp_tokens.clear();
                self.lanes[lane]
                    .pending_mtp_tokens
                    .extend_from_slice(&drafts[b][..acc]);
            } else {
                self.lanes[lane].pending_mtp_tokens.clear();
            }
            self.lanes[lane].mtp_pos = pos0[b];
        }
        self.spec_stats.steps += 1;
        self.spec_stats.drafted += (b_len * d) as u64;
        self.spec_stats.accepted += total_accepted;
        self.spec_stats.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;

        Ok(emitted_all)
    }

    /// True hardware-batched multi-lane decode step (`1 <= reqs.len() <= 8`), keeping MTP KV synced
    /// across all lanes so dropping back to `c = 1` resumes speculative decoding immediately!
    pub fn decode_step_batch(
        &mut self,
        reqs: &mut [BatchDecodeReq<'_>],
        min_ps: &[f32],
    ) -> Result<Vec<u32>> {
        let n = reqs.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        assert!(n <= NC_BATCH_MAX_LANES, "decode_step_batch supports <= 8 lanes");

        for r in reqs.iter() {
            self.flush_pending_mtp_sync_lane(r.lane)?;
        }

        let h = self.cfg.hidden_size;
        let mut batch = [(0usize, 0u32); NC_BATCH_MAX_LANES];
        let mut pos0 = [0usize; NC_BATCH_MAX_LANES];
        let mut mtp_was_synced = [false; NC_BATCH_MAX_LANES];
        let mut total_additional_pages = 0usize;

        for (i, r) in reqs.iter().enumerate() {
            let l = r.lane;
            batch[i] = (l, r.token);
            pos0[i] = self.lanes[l].pos;
            let need = (pos0[i] + 1).div_ceil(FP8_KV_PAGE_POS);
            total_additional_pages += need.saturating_sub(self.lanes[l].pages.len());

            if self.mtp_depth > 0
                && self.weights.mtp.is_some()
                && pos0[i] > 0
                && self.lanes[l].has_last_trunk_h
                && self.lanes[l].mtp_pos + 1 == pos0[i]
            {
                mtp_was_synced[i] = true;
                self.backend.vec_copy(
                    self.sc.mtp_h_in.slice(i * h * 4, h * 4),
                    self.lanes[l].last_trunk_h,
                    h,
                    self.compute_stream,
                )?;
            }
        }

        if total_additional_pages > self.kv_pool.free_page_count() {
            let deficit = total_additional_pages - self.kv_pool.free_page_count();
            let _ = self.try_grow_elastic_kv(deficit)?;
        }

        let cert_margin = reqs.iter().enumerate().try_fold(0.0f32, |acc, (i, r)| {
            let mp = min_ps.get(i).copied().unwrap_or(0.0);
            Self::cert_margin_for_row(r.temperature, r.top_p, mp, r.repetition_penalty)
                .map(|m| acc.max(m))
        });
        nemochonk_forward_decode_batch(
            &*self.backend,
            &self.cfg,
            &self.weights,
            &mut self.pager,
            &mut self.kv_pool,
            &self.ik_pool,
            &mut self.lanes,
            &self.sc,
            &batch[..n],
            false,
            self.compute_stream,
        )?;
        for i in 0..n {
            let (lane_idx, tok) = batch[i];
            if self.lanes[lane_idx].suffix.len() == pos0[i] {
                self.lanes[lane_idx].suffix.push(tok);
            }
        }
        self.run_lm_head_verify(self.sc.final_h, n, cert_margin)?;

        if let Some(ref mtp_w) = self.weights.mtp {
            for i in 0..n {
                if mtp_was_synced[i] {
                    let (lane_idx, tok) = batch[i];
                    let mtp_pos0 = self.lanes[lane_idx].mtp_pos;
                    nemochonk_mtp_kv_sync_rows(
                        &*self.backend,
                        &self.cfg,
                        &self.weights,
                        mtp_w,
                        &mut self.kv_pool,
                        &self.ik_pool,
                        &mut self.lanes[lane_idx],
                        &self.sc,
                        &[tok],
                        self.sc.mtp_h_in.slice(i * h * 4, h * 4),
                        mtp_pos0,
                        self.compute_stream,
                    )?;
                }
            }
        }

        let vocab = self.cfg.vocab_size;
        let all_greedy_unpen = reqs
            .iter()
            .all(|r| r.temperature <= 1e-4 && (r.repetition_penalty - 1.0).abs() <= 1e-4);
        if all_greedy_unpen {
            self.backend.argmax_rows_fast(
                self.sc.argmax_ids,
                self.sc.argmax_scratch,
                self.sc.logits,
                n,
                vocab,
                self.compute_stream,
            )?;
            let mut raw = [0u8; NC_BATCH_MAX_LANES * 4];
            self.backend.memcpy_d2h_sync(
                &mut raw[..n * 4],
                self.sc.argmax_ids.slice(0, n * 4),
                0,
                self.compute_stream,
            )?;
            return Ok((0..n)
                .map(|i| u32::from_le_bytes(raw[i * 4..(i + 1) * 4].try_into().unwrap()))
                .collect());
        }

        const FILTER_CAP: usize = 256;
        let mut max_temp = 0.0f32;
        let mut any_fast = false;
        for r in reqs.iter() {
            if (r.repetition_penalty - 1.0).abs() <= 1e-4 {
                any_fast = true;
                if r.temperature > max_temp {
                    max_temp = r.temperature;
                }
            }
        }
        let mut raw_filter = vec![0u8; (n + 2 * n * FILTER_CAP) * 4];
        if any_fast {
            let fbuf = self.sc.logits_filter_buf;
            let row_max = fbuf.slice(0, n * 4);
            let scratch = fbuf.slice(n * 4, n * 32 * 4);
            let d2h_base = (n + n * 32) * 4;
            let counts = fbuf.slice(d2h_base, n * 4);
            let out_idx = fbuf.slice(d2h_base + n * 4, n * FILTER_CAP * 4);
            let out_val = fbuf.slice(d2h_base + n * 4 + n * FILTER_CAP * 4, n * FILTER_CAP * 4);
            let margin = (20.0 * max_temp.max(0.05)).max(1.0);
            self.backend.logits_filter_rows(
                out_idx,
                out_val,
                counts,
                row_max,
                scratch,
                self.sc.logits,
                n,
                vocab,
                margin,
                FILTER_CAP,
                self.compute_stream,
            )?;
            let d2h_bytes = raw_filter.len();
            self.backend.memcpy_d2h_sync(
                &mut raw_filter,
                fbuf.slice(d2h_base, d2h_bytes),
                0,
                self.compute_stream,
            )?;
        }

        let word = |w: usize| u32::from_le_bytes(raw_filter[w * 4..(w + 1) * 4].try_into().unwrap());
        let idx_base = n;
        let val_base = n + n * FILTER_CAP;
        let mut out = Vec::with_capacity(n);

        for (i, r) in reqs.iter_mut().enumerate() {
            let mp = min_ps.get(i).copied().unwrap_or(0.0);
            let has_rep = (r.repetition_penalty - 1.0).abs() > 1e-4 && !r.recent_tokens.is_empty();
            if !has_rep {
                let cnt = word(i) as usize;
                if cnt > 0 && cnt <= FILTER_CAP {
                    if r.temperature <= 1e-4 {
                        let mut best_id = word(idx_base + i * FILTER_CAP);
                        let mut best_v = f32::from_bits(word(val_base + i * FILTER_CAP));
                        for j in 1..cnt {
                            let v = f32::from_bits(word(val_base + i * FILTER_CAP + j));
                            if v > best_v {
                                best_v = v;
                                best_id = word(idx_base + i * FILTER_CAP + j);
                            }
                        }
                        out.push(best_id);
                        continue;
                    }
                    let inv_t = 1.0 / r.temperature;
                    let mut cands = Vec::with_capacity(cnt);
                    for j in 0..cnt {
                        let id = word(idx_base + i * FILTER_CAP + j);
                        let v = f32::from_bits(word(val_base + i * FILTER_CAP + j));
                        cands.push((id, v * inv_t));
                    }
                    let probs = finalize_scaled_probs_min_p(cands, r.top_p, r.top_k, mp);
                    out.push(sample_from_probs(&probs, &mut r.rng_state));
                    continue;
                }
            }
            let row_logits = self.download_logits_row(i)?;
            out.push(sample_from_logits_penalized_min_p(
                &row_logits,
                r.temperature,
                r.top_p,
                r.top_k,
                mp,
                r.repetition_penalty,
                r.recent_tokens,
                &mut r.rng_state,
            ));
        }
        Ok(out)
    }

    pub fn adaptive_rebalance(&mut self, max_swaps: usize) -> Result<TideBulkRebalanceReport> {
        self.pager
            .adaptive_bulk_rebalance(max_swaps, 1.35, 0.75, self.compute_stream)
    }

    pub fn expert_map(&self, busy: bool, since: u64, events_since: u64) -> ExpertMap {
        let mut extra = vec![
            ("kv_pages", self.kv_pool.used_page_count() as f64),
            ("kv_cap", self.kv_pool.total_pages as f64),
            ("mtp_depth", self.mtp_depth as f64),
            ("mtp_confidence", crate::mtp::mtp_confidence() as f64),
            ("suffix_steps", self.suffix_steps as f64),
            ("suffix_drafted", self.suffix_drafted as f64),
            ("suffix_accepted", self.suffix_accepted as f64),
        ];
        if self.vram_pressure.enabled {
            let ps = self.vram_pressure_stats();
            extra.push(("vram_yielded_slots", ps.yielded_slots as f64));
            extra.push(("vram_shrinks", ps.shrinks as f64));
            extra.push(("vram_regrows", ps.regrows as f64));
        }
        self.pager
            .snapshot_expert_map(busy, since, events_since, extra)
    }
}

/// Computes `log_softmax(logits)[target_idx]` accurately using f64 max-subtraction.
pub fn log_softmax_at(logits: &[f32], target_idx: usize) -> f32 {
    let mut max_v = f64::NEG_INFINITY;
    for &x in logits {
        let xd = x as f64;
        if xd > max_v {
            max_v = xd;
        }
    }
    let mut sum_exp = 0.0f64;
    for &x in logits {
        sum_exp += ((x as f64) - max_v).exp();
    }
    let lse = max_v + sum_exp.ln();
    ((logits[target_idx] as f64) - lse) as f32
}

#[cfg(test)]
mod tests {
    use super::{
        accept_greedy_drafts, accept_greedy_tree_drafts, effective_suffix_min_draft,
        log_softmax_at, select_adaptive_mtp_depth, select_batch_mtp_depth,
        select_batch_mtp_depth_with, select_batch_mtp_depth_with_c2, update_mtp_accept_ema,
        MTP_ACCEPT_EMA_INIT,
        NC_SUFFIX_LONG_JUMP_MIN_DRAFT,
    };

    #[test]
    fn suffix_spec_adaptive_mtp_ema_gate() {
        let base = 4usize;
        let thresh = 2.20f32;

        // Initial neutral EMA fires freely at base_min_draft = 4.
        assert_eq!(
            effective_suffix_min_draft(base, MTP_ACCEPT_EMA_INIT, thresh),
            Some(4)
        );

        // Prose-like accept lengths (1..2 drafts/step) stay well below 2.20 -> keep k >= 4.
        let mut prose_ema = MTP_ACCEPT_EMA_INIT;
        for &acc in &[1usize, 2, 1, 2, 1, 2, 2, 1] {
            prose_ema = update_mtp_accept_ema(prose_ema, acc);
        }
        assert!(prose_ema < thresh, "expected prose EMA < {thresh}, got {prose_ema}");
        assert_eq!(effective_suffix_min_draft(base, prose_ema, thresh), Some(4));

        // Structured JSON (~2.85/3.0 accepted drafts/step) crosses >= 2.20 -> skips short k=4..7,
        // but still allows long k >= 8 jumps.
        let mut json_ema = MTP_ACCEPT_EMA_INIT;
        for &acc in &[3usize, 3, 3, 2, 3, 3, 3, 3] {
            json_ema = update_mtp_accept_ema(json_ema, acc);
        }
        assert!(json_ema >= thresh, "expected json EMA >= {thresh}, got {json_ema}");
        assert_eq!(
            effective_suffix_min_draft(base, json_ema, thresh),
            Some(NC_SUFFIX_LONG_JUMP_MIN_DRAFT)
        );
        assert_eq!(effective_suffix_min_draft(base, 2.20, thresh), Some(8));
        assert_eq!(effective_suffix_min_draft(base, 3.00, thresh), Some(8));

        // Base floor respected both below and above threshold.
        assert_eq!(effective_suffix_min_draft(5, 1.5, thresh), Some(5));
        assert_eq!(effective_suffix_min_draft(10, 2.8, thresh), Some(10));

        // Exact EMA recurrence check.
        assert!((update_mtp_accept_ema(1.5, 3) - 1.95).abs() < 1e-6);
        assert!((update_mtp_accept_ema(2.0, 0) - 1.40).abs() < 1e-6);
    }

    #[test]
    fn suffix_spec_allows_k8_plus_even_at_high_mtp_ema() {
        assert_eq!(effective_suffix_min_draft(4, 2.95, 2.20), Some(8));
        assert_eq!(effective_suffix_min_draft(4, 4.50, 2.20), Some(8));
        assert_eq!(effective_suffix_min_draft(4, 2.19, 2.20), Some(4));
        assert_eq!(effective_suffix_min_draft(12, 3.00, 2.20), Some(12));
    }

    #[test]
    fn adaptive_mtp_depth_hysteresis() {
        // Stays at base 3 until EMA >= 2.35
        assert_eq!(select_adaptive_mtp_depth(3, 5, 3, 1.50), 3);
        assert_eq!(select_adaptive_mtp_depth(3, 5, 3, 2.20), 3);
        assert_eq!(select_adaptive_mtp_depth(3, 5, 3, 2.34), 3);

        // Steps up 3 -> 5 at EMA >= 2.35
        assert_eq!(select_adaptive_mtp_depth(3, 5, 3, 2.35), 5);
        assert_eq!(select_adaptive_mtp_depth(3, 5, 3, 2.80), 5);

        // Stays 5 through hysteresis band (2.15 < ema < 2.35) and high accept (3..5)
        assert_eq!(select_adaptive_mtp_depth(3, 5, 5, 5.00), 5);
        assert_eq!(select_adaptive_mtp_depth(3, 5, 5, 3.20), 5);
        assert_eq!(select_adaptive_mtp_depth(3, 5, 5, 2.25), 5);
        assert_eq!(select_adaptive_mtp_depth(3, 5, 5, 2.16), 5);

        // Drops 5 -> 3 on low accept (EMA <= 2.15)
        assert_eq!(select_adaptive_mtp_depth(3, 5, 5, 2.15), 3);
        assert_eq!(select_adaptive_mtp_depth(3, 5, 5, 1.60), 3);

        // Disabled when base < 3 or max <= base
        assert_eq!(select_adaptive_mtp_depth(2, 5, 2, 3.00), 2);
        assert_eq!(select_adaptive_mtp_depth(5, 5, 5, 1.00), 5);
        assert_eq!(select_adaptive_mtp_depth(3, 3, 3, 3.00), 3);
        // Clamped cleanly to NC_VERIFY_MAX_ROWS - 1 (31)
        assert_eq!(select_adaptive_mtp_depth(3, super::NC_VERIFY_MAX_ROWS + 10, 3, 3.00), super::NC_VERIFY_MAX_ROWS - 1);
    }

    #[test]
    fn batch_mtp_depth_selection() {
        // Disabled or invalid batch sizes -> 0
        assert_eq!(select_batch_mtp_depth(0, 3, false), 0);
        assert_eq!(select_batch_mtp_depth(1, 3, false), 0);
        assert_eq!(select_batch_mtp_depth(9, 3, false), 0);
        assert_eq!(select_batch_mtp_depth(4, 0, false), 0);

        // FP8: C=2 -> min(mtp_depth, 1) (Wave 20 GB10 bench: d=1 97.82 vs d=2 93.79 tok/s = +4.3%)
        assert_eq!(select_batch_mtp_depth(2, 5, false), 1);
        assert_eq!(select_batch_mtp_depth(2, 3, false), 1);
        assert_eq!(select_batch_mtp_depth(2, 2, false), 1);
        assert_eq!(select_batch_mtp_depth(2, 1, false), 1);
        assert_eq!(2 * (select_batch_mtp_depth(2, 3, false) + 1), 4);

        // FP8: C=3 -> min(mtp_depth, 2); C=4 -> min(mtp_depth, 1) (Wave 4D GB10 bench: +5.6% Conc C4, -0.70s Staggered C4)
        assert_eq!(select_batch_mtp_depth(3, 3, false), 2);
        assert_eq!(select_batch_mtp_depth(3, 2, false), 2);
        assert_eq!(select_batch_mtp_depth(3, 1, false), 1);
        assert_eq!(select_batch_mtp_depth(4, 3, false), 1);
        assert_eq!(select_batch_mtp_depth(4, 2, false), 1);
        assert_eq!(select_batch_mtp_depth(4, 1, false), 1);

        // C=5..8 -> min(mtp_depth, 1)
        for c in 5..=8 {
            assert_eq!(select_batch_mtp_depth(c, 3, false), 1);
            assert_eq!(select_batch_mtp_depth(c, 2, false), 1);
            assert_eq!(select_batch_mtp_depth(c, 1, false), 1);
            // Total rows <= 16
            assert!(c * (select_batch_mtp_depth(c, 3, false) + 1) <= 16);
        }

        // Explicit C2 / C4 / C8 depth overrides clamp cleanly to NC_BATCH_VERIFY_LANE_ROWS - 1
        // and batch_len * (d + 1) <= 16.
        assert_eq!(select_batch_mtp_depth_with_c2(2, 3, 2, 2, 1), 2);
        assert_eq!(select_batch_mtp_depth_with_c2(2, 3, 0, 2, 1), 0);
        assert_eq!(select_batch_mtp_depth_with_c2(2, 5, 5, 2, 1), 3);
        assert_eq!(select_batch_mtp_depth_with_c2(3, 3, 3, 2, 1), 2);
        assert_eq!(select_batch_mtp_depth_with(4, 3, 1, 1), 1);
        assert_eq!(select_batch_mtp_depth_with(4, 3, 3, 1), 3);
        assert_eq!(select_batch_mtp_depth_with(4, 3, 5, 1), 3);
        assert_eq!(select_batch_mtp_depth_with(8, 3, 2, 0), 0);
        assert_eq!(select_batch_mtp_depth_with(8, 3, 2, 2), 2);
    }

    #[test]
    fn batch_mtp_depth_bf16_defaults_c4_to_1() {
        assert_eq!(select_batch_mtp_depth(2, 3, true), 2);
        assert_eq!(select_batch_mtp_depth(2, 3, false), 1);
        assert_eq!(select_batch_mtp_depth(3, 3, true), 2);
        assert_eq!(select_batch_mtp_depth(4, 3, true), 1);
        assert_eq!(select_batch_mtp_depth(4, 5, true), 1);
        assert_eq!(select_batch_mtp_depth(4, 3, false), 1);
        assert_eq!(select_batch_mtp_depth(8, 3, true), 1);
    }

    #[test]
    fn greedy_verify_acceptance_all_cases() {
        // Full accept (d=2) -> emits [d0, d1, bonus]
        let (em, acc) = accept_greedy_drafts(&[10, 20], &[10, 20, 30]);
        assert_eq!(em, vec![10, 20, 30]);
        assert_eq!(acc, 2);

        // Partial accept (d=2, mismatch at 1) -> emits [d0, target1]
        let (em, acc) = accept_greedy_drafts(&[10, 20], &[10, 99, 30]);
        assert_eq!(em, vec![10, 99]);
        assert_eq!(acc, 1);

        // Zero accept (d=2, mismatch at 0) -> emits [target0]
        let (em, acc) = accept_greedy_drafts(&[10, 20], &[77, 20, 30]);
        assert_eq!(em, vec![77]);
        assert_eq!(acc, 0);

        // Full accept (d=1) -> emits [d0, bonus]
        let (em, acc) = accept_greedy_drafts(&[5], &[5, 6]);
        assert_eq!(em, vec![5, 6]);
        assert_eq!(acc, 1);

        // Zero accept (d=1) -> emits [target0]
        let (em, acc) = accept_greedy_drafts(&[5], &[9, 6]);
        assert_eq!(em, vec![9]);
        assert_eq!(acc, 0);
    }

    #[test]
    fn log_softmax_at_is_numerically_stable_and_exact() {
        // Uniform logits -> log(1/4)
        let u = [0.0f32, 0.0, 0.0, 0.0];
        let lp = log_softmax_at(&u, 2);
        assert!(lp.is_finite());
        assert!((lp - (0.25f32).ln()).abs() < 1e-6);

        // Large magnitude shift invariance: adding +1000 or -1000 must not overflow/underflow.
        let base = [1.0f32, 2.0, 3.0, 0.5];
        let hi: Vec<f32> = base.iter().map(|v| v + 1000.0).collect();
        let lo: Vec<f32> = base.iter().map(|v| v - 1000.0).collect();
        for idx in 0..base.len() {
            let b = log_softmax_at(&base, idx);
            let h = log_softmax_at(&hi, idx);
            let l = log_softmax_at(&lo, idx);
            assert!(b.is_finite() && h.is_finite() && l.is_finite());
            assert!((b - h).abs() < 1e-5);
            assert!((b - l).abs() < 1e-5);
        }

        // Probabilities sum to 1.
        let sum_p: f64 = (0..base.len()).map(|i| (log_softmax_at(&base, i) as f64).exp()).sum();
        assert!((sum_p - 1.0).abs() < 1e-6);

        // Extreme gap stays finite and negative.
        let extreme = [1000.0f32, 0.0, -1000.0];
        assert!(log_softmax_at(&extreme, 0).is_finite());
        assert!(log_softmax_at(&extreme, 1).is_finite());
        assert!(log_softmax_at(&extreme, 2).is_finite());
        assert!((log_softmax_at(&extreme, 0)).abs() < 1e-6);
    }

    #[test]
    fn short_prefill_batch_constants_and_gate() {
        assert_eq!(super::NC_SHORT_PREFILL_MAX_LANE_ROWS, 512);
        assert!(super::NC_SHORT_PREFILL_MAX_TOTAL_ROWS >= 8 * 130);
        assert!(super::NC_SHORT_PREFILL_MAX_TOTAL_ROWS <= 2048);
        // Default env gate is ON when unset (never panics).
        let _ = super::nc_batch_short_prefill_enabled();
    }

    #[test]
    fn build_two_branch_tree_mask_exact() {
        let mask = crate::state::build_two_branch_tree_mask(8, 5);
        let expected: [u64; 8] = [
            0b0000_0001, // row 0 (anchor): {0}
            0b0000_0011, // row 1 (A1): {0,1}
            0b0000_0111, // row 2 (A2): {0,1,2}
            0b0000_1111, // row 3 (A3): {0,1,2,3}
            0b0001_1111, // row 4 (A4): {0,1,2,3,4}
            0b0010_0001, // row 5 (B1): {0,5}
            0b0110_0001, // row 6 (B2): {0,5,6}
            0b1110_0001, // row 7 (B3): {0,5,6,7}
        ];
        for (r, &exp) in expected.iter().enumerate() {
            let got = (mask >> (r * 8)) & 0xFF;
            assert_eq!(got, exp, "row {r} mask mismatch: got={got:#010b} exp={exp:#010b}");
        }

        // Smaller tree: kA=2, kB=1 -> m=4, branch_split=3
        let mask4 = crate::state::build_two_branch_tree_mask(4, 3);
        assert_eq!((mask4 >> 0) & 0xFF, 0b0001);
        assert_eq!((mask4 >> 8) & 0xFF, 0b0011);
        assert_eq!((mask4 >> 16) & 0xFF, 0b0111);
        assert_eq!((mask4 >> 24) & 0xFF, 0b1001);
    }

    #[test]
    fn accept_greedy_tree_drafts_all_cases() {
        let a = [10u32, 20, 30, 40];
        let b = [50u32, 60, 70];
        // m=8, branch_split=5: preds layout [a0, A1, A2, A3, A4, B1, B2, B3]

        // 1. Branch A full accept (4 drafts + bonus)
        let preds = [10, 20, 30, 40, 99, 60, 70, 88];
        let (em, wb, acc) = accept_greedy_tree_drafts(&a, &b, &preds);
        assert_eq!((em, wb, acc), (vec![10, 20, 30, 40, 99], 0, 4));

        // 2. Branch A partial accept (2 drafts + correction)
        let preds = [10, 20, 77, 40, 99, 60, 70, 88];
        let (em, wb, acc) = accept_greedy_tree_drafts(&a, &b, &preds);
        assert_eq!((em, wb, acc), (vec![10, 20, 77], 0, 2));

        // 3. Branch A accept 1 + correction
        let preds = [10, 77, 30, 40, 99, 60, 70, 88];
        let (em, wb, acc) = accept_greedy_tree_drafts(&a, &b, &preds);
        assert_eq!((em, wb, acc), (vec![10, 77], 0, 1));

        // 4. Branch B full accept (3 drafts + bonus from row 7)
        let preds = [50, 20, 30, 40, 99, 60, 70, 88];
        let (em, wb, acc) = accept_greedy_tree_drafts(&a, &b, &preds);
        assert_eq!((em, wb, acc), (vec![50, 60, 70, 88], 1, 3));

        // 5. Branch B partial accept (2 drafts + correction from row 6)
        let preds = [50, 20, 30, 40, 99, 60, 42, 88];
        let (em, wb, acc) = accept_greedy_tree_drafts(&a, &b, &preds);
        assert_eq!((em, wb, acc), (vec![50, 60, 42], 1, 2));

        // 6. Branch B accept 1 (only B1 matches, mismatch at row 5)
        let preds = [50, 20, 30, 40, 99, 123, 70, 88];
        let (em, wb, acc) = accept_greedy_tree_drafts(&a, &b, &preds);
        assert_eq!((em, wb, acc), (vec![50, 123], 1, 1));

        // 7. Zero accept (neither A1 nor B1 matches)
        let preds = [999, 20, 30, 40, 99, 60, 70, 88];
        let (em, wb, acc) = accept_greedy_tree_drafts(&a, &b, &preds);
        assert_eq!((em, wb, acc), (vec![999], 0, 0));
    }

    #[test]
    fn wave15b_tree_mtp_matches_greedy_decode_fp8_and_bf16() {
        use super::*;
        use smalltide_backend_cuda::CudaBackend;
        use smalltide_core::{ComputeBackend, DType, QueueKind};
        use smalltide_io::stide_pack::ExpertSlabLayout;
        use smalltide_tide::cpu_moe::DoorbellGeometry;
        use smalltide_tide::fp8_kv_pool::Fp8KvPool;
        use smalltide_tide::moe_pager::{MoePagerGeometry, TideExpertPager};
        use smalltide_tide::vram_pressure::VramPressureController;
        use std::sync::Arc;

        fn make_tiny_engine(
            backend: Arc<CudaBackend>,
            bf16_kv: bool,
            mtp_depth: usize,
        ) -> NemoChonkEngine<CudaBackend> {
            const TINY_JSON: &str = r#"{
                "dim": 256,
                "n_layers": 9,
                "head_dim": 256,
                "hidden_dim": 512,
                "n_heads": 16,
                "n_kv_heads": 1,
                "norm_eps": 1e-05,
                "vocab_size": 2048,
                "max_position_embeddings": 512,
                "hybrid_layer_pattern": "M-M*EMEM-",
                "squared_relu_tanh_clamp_scale": 16.0,
                "dsa": {
                    "topk": 2048,
                    "n_heads": 4,
                    "head_dim": 128,
                    "norm_eps": 1e-06,
                    "sharing": "off,off,off,off,off,off,off,off,off"
                },
                "moe": {
                    "num_experts": 16,
                    "num_experts_per_tok": 10,
                    "routed_scale": 3.16,
                    "expert_hidden_dim": 256,
                    "expert_latent_dim": 128,
                    "shortcut_moe_pos1": true,
                    "router_bias_space": "score"
                },
                "gdp": {
                    "n_qk_heads": 24,
                    "n_v_heads": 24,
                    "qk_head_dim": 128,
                    "v_head_dim": 64,
                    "conv_kernel_size": 4,
                    "num_householder": 3
                },
                "residual": {
                    "wide_residual": {
                        "num_residuals": 3,
                        "retention": { "max_forget": 0.1 }
                    }
                },
                "mtp": {
                    "n_layers": 1,
                    "depth": 3,
                    "is_moe": true,
                    "shortcut_moe": true,
                    "dsa": {
                        "topk": 2048,
                        "n_heads": 4,
                        "head_dim": 128,
                        "norm_eps": 1e-06
                    }
                }
            }"#;
            let cfg = NemoChonkConfig::from_params_json_str(TINY_JSON).unwrap();
            let compute_stream = backend.create_stream(QueueKind::Compute).unwrap();
            let copy_stream = backend.create_stream(QueueKind::AsyncCopyH2D).unwrap();
            let weights = NemoChonkDenseWeights::load_synthetic(
                Arc::clone(&backend),
                &cfg,
                DensePrecision::Fp8,
                mtp_depth > 0,
                compute_stream,
            )
            .unwrap();
            let max_seq = 256usize;
            let total_dsa = cfg.total_dsa_layers();
            let mut kv_pool = Fp8KvPool::allocate_with_mode(
                Arc::clone(&backend),
                total_dsa,
                cfg.n_kv_heads,
                cfg.head_dim,
                max_seq,
                bf16_kv,
            )
            .unwrap();
            let fp8_ik = !bf16_kv && backend.supports_nemochonk_fp8_ik();
            let ik_pool = NemoChonkIkPool::allocate(
                Arc::clone(&backend),
                total_dsa,
                cfg.dsa_head_dim,
                kv_pool.total_pages,
                fp8_ik,
            )
            .unwrap();
            let mut lane0 = NemoChonkSeqState::allocate(Arc::clone(&backend), &cfg, max_seq).unwrap();
            lane0.reset(&cfg, &mut kv_pool, compute_stream).unwrap();
            let sc = NemoChonkScratch::allocate(
                Arc::clone(&backend),
                &cfg,
                32,
                max_seq,
                mtp_depth > 0,
            )
            .unwrap();
            backend.sync_stream(compute_stream).unwrap();
            let geom = MoePagerGeometry {
                num_layers: cfg.total_packed_moe_layers(),
                num_experts: cfg.num_experts,
                top_k: cfg.num_experts_per_tok,
                expert_in_dim: cfg.moe_latent_dim,
                expert_inter_dim: cfg.moe_intermediate_size,
                layout: ExpertSlabLayout::for_mxfp4_two_mat(
                    cfg.moe_latent_dim,
                    cfg.moe_intermediate_size,
                ),
                doorbell_geom: DoorbellGeometry::nemochonk(),
                seed_priors_path: "profiles/nemochonk-nano-priors.json",
                log_tag: "nemochonk-tree-test",
            };
            let pager = TideExpertPager::initialize_synthetic(
                Arc::clone(&backend),
                geom,
                DType::MXFP4,
                512,
                copy_stream,
            )
            .unwrap();
            let vram_pressure = VramPressureController::from_env(
                false,
                0,
                pager.vram_cap,
                pager.vram_cap,
                cfg.total_packed_moe_layers(),
            );
            NemoChonkEngine {
                backend,
                model_dir: PathBuf::from("<tiny-tree-test>"),
                cfg,
                weights,
                pager,
                kv_pool,
                ik_pool,
                lanes: vec![lane0],
                batch_verify: Vec::new(),
                sc,
                prefill_chunk: 32,
                mtp_depth,
                spec_stats: SpecStats::default(),
                suffix_steps: 0,
                suffix_template_steps: 0,
                suffix_drafted: 0,
                suffix_accepted: 0,
                tree_steps: 0,
                tree_branch_b_wins: 0,
                tree_accepted: 0,
                numeric_token_map: None,
                recent_mtp_accept_ema: vec![MTP_ACCEPT_EMA_INIT],
                lane_mtp_depth: vec![mtp_depth],
                suffix_cooldown: vec![0],
                suffix_template_cooldown: vec![0],
                compute_stream,
                copy_stream,
                elastic_kv: None,
                vram_pressure,
                fused_lmhead_supported: false,
                lm_head_q4_cert: None,
                force_tree_mtp: None,
            }
        }

        fn upload_tree_embs(eng: &mut NemoChonkEngine<CudaBackend>, toks: &[u32]) {
            let h = eng.cfg.hidden_size;
            eng.sc.wait_pinned_uploads().unwrap();
            unsafe {
                let sl = eng.backend.pinned_as_mut_slice(eng.sc.pinned_in).unwrap();
                let dst = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, toks.len() * h);
                eng.weights.embed_tokens_into_f32(toks, dst);
            }
            eng.backend
                .memcpy_h2d_async(
                    eng.sc.emb_in,
                    0,
                    eng.sc.pinned_in,
                    0,
                    toks.len() * h * 4,
                    eng.compute_stream,
                )
                .unwrap();
            eng.sc.mark_pinned_uploads(eng.compute_stream).unwrap();
        }

        let backend = Arc::new(CudaBackend::new(0).expect("CUDA device 0 required"));
        assert!(backend.supports_nemochonk_tree_mtp(), "Wave 15B-1 kernels missing");
        let prompt = [1u32, 17, 42, 73, 105, 211, 307, 419, 521, 633];

        for bf16_kv in [false, true] {
            // A) 10 consecutive steps of 2-Branch Tree-MTP vs single-token greedy decode (mtp_depth=0)
            let mut ref_eng = make_tiny_engine(Arc::clone(&backend), bf16_kv, 0);
            let mut tree_eng = make_tiny_engine(Arc::clone(&backend), bf16_kv, 3);
            tree_eng.force_tree_mtp = Some(true);
            let ref_logits = ref_eng.prefill(&prompt).unwrap();
            let tree_logits = tree_eng.prefill(&prompt).unwrap();
            let first_ref = smalltide_tide::sampling::argmax_logits(&ref_logits);
            let first_tree = smalltide_tide::sampling::argmax_logits(&tree_logits);
            assert_eq!(first_ref, first_tree, "prefill argmax mismatch bf16_kv={bf16_kv}");

            // Force EMA below threshold so every step takes the Tree-MTP path!
            tree_eng.recent_mtp_accept_ema[0] = 0.5;
            let mut tree_emitted = vec![first_tree];
            let mut anchor = first_tree;
            for _step in 0..10 {
                tree_eng.recent_mtp_accept_ema[0] = 0.5;
                let em = tree_eng.speculative_step_greedy_lane(0, anchor).unwrap();
                anchor = *em.last().unwrap();
                tree_emitted.extend(em);
            }
            assert_eq!(
                tree_eng.tree_steps, 10,
                "expected 10 tree steps (bf16_kv={bf16_kv}), got {}",
                tree_eng.tree_steps
            );

            let mut ref_emitted = vec![first_ref];
            let mut r_tok = first_ref;
            while ref_emitted.len() < tree_emitted.len() {
                let nxt = ref_eng.decode_step_greedy_lane(0, r_tok).unwrap();
                ref_emitted.push(nxt);
                r_tok = nxt;
            }
            assert_eq!(
                tree_emitted, ref_emitted,
                "Tree-MTP token sequence diverged from greedy decode (bf16_kv={bf16_kv})"
            );

            // B) Explicitly exercise ALL 4 commit paths (A-full, A-partial, B-accept+KV-compact, 0-accept)
            //    and verify post-commit logits + next greedy tokens match linear decode bit-for-bit!
            let cases: &[(usize, usize)] = &[
                (0, 4), // Branch A full accept (ping-pong swap!)
                (0, 2), // Branch A partial accept
                (1, 3), // Branch B full accept (+ KV compact!)
                (1, 1), // Branch B 1-token accept (+ KV compact!)
                (0, 0), // 0-accept rollback
            ];
            let tree_toks = [11u32, 23, 37, 53, 71, 89, 101, 127]; // a0, A1..A4, B1..B3
            let k_a = 4usize;
            let branch_split = 5usize;
            let tree_mask = crate::state::build_two_branch_tree_mask(8, branch_split);
            for &(win_branch, acc_drafts) in cases {
                ref_eng.reset_lane(0).unwrap();
                tree_eng.reset_lane(0).unwrap();
                let _ = ref_eng.prefill(&prompt).unwrap();
                let _ = tree_eng.prefill(&prompt).unwrap();
                let pos0 = tree_eng.lanes[0].pos;
                tree_eng
                    .lanes[0]
                    .ensure_pages(pos0 + 8, &mut tree_eng.kv_pool, tree_eng.compute_stream)
                    .unwrap();
                upload_tree_embs(&mut tree_eng, &tree_toks);
                crate::forward::nemochonk_forward_tree_verify(
                    &*tree_eng.backend,
                    &tree_eng.cfg,
                    &tree_eng.weights,
                    &mut tree_eng.pager,
                    &mut tree_eng.kv_pool,
                    &tree_eng.ik_pool,
                    &mut tree_eng.lanes[0],
                    &tree_eng.sc,
                    8,
                    branch_split,
                    tree_mask,
                    tree_eng.compute_stream,
                )
                .unwrap();
                let win_drafts = if win_branch == 0 {
                    &tree_toks[1..5]
                } else {
                    &tree_toks[5..8]
                };
                tree_eng
                    .finalize_tree_verify_lane(
                        0,
                        pos0,
                        tree_toks[0],
                        &tree_toks[1..5],
                        &tree_toks[5..8],
                        k_a,
                        branch_split,
                        win_branch,
                        acc_drafts,
                    )
                    .unwrap();

                // Replay the exact winning sequence on `ref_eng` token-by-token.
                let mut seq = vec![tree_toks[0]];
                seq.extend_from_slice(&win_drafts[..acc_drafts]);
                let mut ref_last_tok = 0u32;
                for &t in &seq {
                    ref_last_tok = ref_eng.decode_step_greedy_lane(0, t).unwrap();
                }
                assert_eq!(tree_eng.lanes[0].pos, ref_eng.lanes[0].pos);

                // Next 3 tokens after commit MUST match bit-for-bit!
                let follow_toks = [131u32, 149, 163];
                let mut r_toks = Vec::new();
                let mut t_toks = Vec::new();
                for &ft in &follow_toks {
                    r_toks.push(ref_eng.decode_step_greedy_lane(0, ft).unwrap());
                    t_toks.push(tree_eng.decode_step_greedy_lane(0, ft).unwrap());
                }
                let _ = ref_last_tok;
                assert_eq!(
                    t_toks, r_toks,
                    "post-commit mismatch bf16_kv={bf16_kv} win_branch={win_branch} acc={acc_drafts}"
                );
            }
            eprintln!(
                "[wave15b-e2e] bf16_kv={bf16_kv} PASSED: 10 tree steps ({} tokens, b_wins={}, acc={}) + all 5 commit paths bit-exact!",
                tree_emitted.len(),
                tree_eng.tree_branch_b_wins,
                tree_eng.tree_accepted,
            );
        }
    }

    #[cfg(test)]
    fn make_tiny_engine_for_tests(
        backend: std::sync::Arc<smalltide_backend_cuda::CudaBackend>,
        bf16_kv: bool,
        mtp_depth: usize,
    ) -> super::NemoChonkEngine<smalltide_backend_cuda::CudaBackend> {
        use super::*;
        use smalltide_core::{ComputeBackend, DType, QueueKind};
        use smalltide_io::stide_pack::ExpertSlabLayout;
        use smalltide_tide::cpu_moe::DoorbellGeometry;
        use smalltide_tide::fp8_kv_pool::Fp8KvPool;
        use smalltide_tide::moe_pager::{MoePagerGeometry, TideExpertPager};
        use smalltide_tide::vram_pressure::VramPressureController;
        use std::sync::Arc;

        const TINY_JSON: &str = r#"{
            "dim": 256,
            "n_layers": 9,
            "head_dim": 256,
            "hidden_dim": 512,
            "n_heads": 16,
            "n_kv_heads": 1,
            "norm_eps": 1e-05,
            "vocab_size": 2048,
            "max_position_embeddings": 512,
            "hybrid_layer_pattern": "M-M*EMEM-",
            "squared_relu_tanh_clamp_scale": 16.0,
            "dsa": {
                "topk": 2048,
                "n_heads": 4,
                "head_dim": 128,
                "norm_eps": 1e-06,
                "sharing": "off,off,off,off,off,off,off,off,off"
            },
            "moe": {
                "num_experts": 16,
                "num_experts_per_tok": 10,
                "routed_scale": 3.16,
                "expert_hidden_dim": 256,
                "expert_latent_dim": 128,
                "shortcut_moe_pos1": true,
                "router_bias_space": "score"
            },
            "gdp": {
                "n_qk_heads": 24,
                "n_v_heads": 24,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "num_householder": 3
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "retention": { "max_forget": 0.1 }
                }
            },
            "mtp": {
                "n_layers": 1,
                "depth": 3,
                "is_moe": true,
                "shortcut_moe": true,
                "dsa": {
                    "topk": 2048,
                    "n_heads": 4,
                    "head_dim": 128,
                    "norm_eps": 1e-06
                }
            }
        }"#;
        let cfg = NemoChonkConfig::from_params_json_str(TINY_JSON).unwrap();
        let compute_stream = backend.create_stream(QueueKind::Compute).unwrap();
        let copy_stream = backend.create_stream(QueueKind::AsyncCopyH2D).unwrap();
        let weights = NemoChonkDenseWeights::load_synthetic(
            Arc::clone(&backend),
            &cfg,
            DensePrecision::Fp8,
            mtp_depth > 0,
            compute_stream,
        )
        .unwrap();
        let max_seq = 256usize;
        let total_dsa = cfg.total_dsa_layers();
        let mut kv_pool = Fp8KvPool::allocate_with_mode(
            Arc::clone(&backend),
            total_dsa,
            cfg.n_kv_heads,
            cfg.head_dim,
            max_seq,
            bf16_kv,
        )
        .unwrap();
        let fp8_ik = !bf16_kv && backend.supports_nemochonk_fp8_ik();
        let ik_pool = NemoChonkIkPool::allocate(
            Arc::clone(&backend),
            total_dsa,
            cfg.dsa_head_dim,
            kv_pool.total_pages,
            fp8_ik,
        )
        .unwrap();
        let mut lane0 = NemoChonkSeqState::allocate(Arc::clone(&backend), &cfg, max_seq).unwrap();
        lane0.reset(&cfg, &mut kv_pool, compute_stream).unwrap();
        let sc = NemoChonkScratch::allocate(
            Arc::clone(&backend),
            &cfg,
            NC_VERIFY_MAX_ROWS,
            max_seq,
            mtp_depth > 0,
        )
        .unwrap();
        backend.sync_stream(compute_stream).unwrap();
        let geom = MoePagerGeometry {
            num_layers: cfg.total_packed_moe_layers(),
            num_experts: cfg.num_experts,
            top_k: cfg.num_experts_per_tok,
            expert_in_dim: cfg.moe_latent_dim,
            expert_inter_dim: cfg.moe_intermediate_size,
            layout: ExpertSlabLayout::for_mxfp4_two_mat(
                cfg.moe_latent_dim,
                cfg.moe_intermediate_size,
            ),
            doorbell_geom: DoorbellGeometry::nemochonk(),
            seed_priors_path: "profiles/nemochonk-nano-priors.json",
            log_tag: "nemochonk-wave18a-test",
        };
        let pager = TideExpertPager::initialize_synthetic(
            Arc::clone(&backend),
            geom,
            DType::MXFP4,
            512,
            copy_stream,
        )
        .unwrap();
        let vram_pressure = VramPressureController::from_env(
            false,
            0,
            pager.vram_cap,
            pager.vram_cap,
            cfg.total_packed_moe_layers(),
        );
        NemoChonkEngine {
            backend,
            model_dir: PathBuf::from("<tiny-test>"),
            cfg,
            weights,
            pager,
            kv_pool,
            ik_pool,
            lanes: vec![lane0],
            batch_verify: Vec::new(),
            sc,
            prefill_chunk: NC_VERIFY_MAX_ROWS,
            mtp_depth,
            spec_stats: SpecStats::default(),
            suffix_steps: 0,
            suffix_template_steps: 0,
            suffix_drafted: 0,
            suffix_accepted: 0,
            tree_steps: 0,
            tree_branch_b_wins: 0,
            tree_accepted: 0,
            numeric_token_map: None,
            recent_mtp_accept_ema: vec![MTP_ACCEPT_EMA_INIT],
            lane_mtp_depth: vec![mtp_depth],
            suffix_cooldown: vec![0],
            suffix_template_cooldown: vec![0],
            compute_stream,
            copy_stream,
            elastic_kv: None,
            vram_pressure,
            fused_lmhead_supported: false,
            lm_head_q4_cert: None,
            force_tree_mtp: None,
        }
    }

    #[test]
    fn wave18a_template_suffix_matches_greedy_decode_exact() {
        use smalltide_backend_cuda::CudaBackend;
        use std::sync::Arc;

        let backend = Arc::new(CudaBackend::new(0).expect("CUDA device 0 required"));

        // Build a NumericTokenMap assigning token IDs 200..220 to "1".."20".
        let mut pieces: Vec<(u32, String)> = Vec::new();
        for n in 1..=20u32 {
            pieces.push((200 + n, n.to_string()));
        }
        let nm = crate::suffix_spec::NumericTokenMap::from_vocab_pieces(
            pieces.iter().map(|(id, s)| (*id, s.as_str())),
        );

        // Prompt containing 3 repeating structured records where the index steps 1, 2, 3
        // so the very next token triggers a structural template draft (k >= 5) with a
        // linear integer slot (`4`), mixed with regular MTP steps afterwards!
        let rec = |n: u32| -> [u32; 10] { [10, 11, 200 + n, 12, 13, 14, 15, 16, 17, 18] };
        let mut prompt = Vec::new();
        prompt.extend_from_slice(&rec(1));
        prompt.extend_from_slice(&rec(2));
        prompt.extend_from_slice(&rec(3));

        for bf16_kv in [false, true] {
            let mut ref_eng = make_tiny_engine_for_tests(Arc::clone(&backend), bf16_kv, 0);
            let mut spec_eng = make_tiny_engine_for_tests(Arc::clone(&backend), bf16_kv, 3);
            spec_eng.set_numeric_token_map(nm.clone());

            let ref_logits = ref_eng.prefill(&prompt).unwrap();
            let spec_logits = spec_eng.prefill(&prompt).unwrap();
            assert_eq!(
                smalltide_tide::sampling::argmax_logits(&ref_logits),
                smalltide_tide::sampling::argmax_logits(&spec_logits)
            );

            // First step with anchor = 10 MUST trigger template suffix (9 drafted tokens)!
            let mut spec_emitted = Vec::new();
            let mut anchor = 10u32;
            for step in 0..8 {
                let em = spec_eng.speculative_step_greedy_lane(0, anchor).unwrap();
                if step == 0 {
                    assert_eq!(
                        spec_eng.suffix_template_steps, 1,
                        "expected template suffix to fire on repeating structured record (bf16_kv={bf16_kv})"
                    );
                }
                anchor = *em.last().unwrap();
                spec_emitted.extend(em);
            }

            let mut ref_emitted = Vec::new();
            let mut r_tok = 10u32;
            while ref_emitted.len() < spec_emitted.len() {
                let nxt = ref_eng.decode_step_greedy_lane(0, r_tok).unwrap();
                ref_emitted.push(nxt);
                r_tok = nxt;
            }
            assert_eq!(
                spec_emitted, ref_emitted,
                "Wave 18A template suffix + MTP sequence diverged from greedy decode (bf16_kv={bf16_kv})!"
            );
            eprintln!(
                "[wave18a-e2e] bf16_kv={bf16_kv} PASSED: template_steps={} total_suffix_steps={} tokens={} (100% bit-exact)",
                spec_eng.suffix_template_steps,
                spec_eng.suffix_steps,
                spec_emitted.len(),
            );
        }
    }
}
