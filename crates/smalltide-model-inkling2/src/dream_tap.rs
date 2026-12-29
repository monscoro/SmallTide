//! Pure-GPU streaming activation taps, on-GPU LogP/Entropy/Top-64 unembed,
//! and F32 Additive LoRA Side-Branch for Dreaming RL (`tsuki`).
//!
//! When `engine.dream_tap` and `engine.dream_lora` are `None` (all normal SmallTide inference),
//! every hook is a single `Option::is_some()` branch with zero allocations and zero runtime overhead.

use crate::engine::Inkling2Engine;
use smalltide_core::{ComputeBackend, DeviceBuf, Result};
use smalltide_io::dense_loader::{read_f32_vec, read_raw_bytes, DenseOverlay};
use smalltide_io::quant::quantize_bf16_bytes_to_fp8_rows;
use smalltide_io::safetensors::inspect_safetensors_header;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::time::Instant;

/// Saved `L17` boundary activations (`cur` + `blocks`) for one prefill chunk so Stage 3 & Stage 4
/// skip all 42 upstream Prelude + 3-pass Loop Core layers (87.5% of forward FLOPs -> 8x faster!).
#[derive(Debug, Clone)]
pub struct CodaBoundaryChunk {
    pub nb: usize,
    pub m: usize,
    pub cur: Vec<f32>,    // [m * H]
    pub blocks: Vec<f32>, // [nb * m * H]
}

#[derive(Debug, Clone, Default)]
pub struct CodaBoundarySnapshot {
    pub chunks: Vec<CodaBoundaryChunk>,
}

/// Top-8 expert ids of one whole sequence at every logical layer, recorded during a reference
/// pass and replayed by the frozen-selection forward (`set_dream_route_replay`).
///
/// One byte per id (`n_routed_experts <= 255`), so a 1,500-token sequence costs
/// `48 layers * 1,500 * 8 = 576 KB` of host RAM and zero VRAM. `UNSET` marks layers/positions the
/// recording pass never ran (e.g. upstream layers of a Coda-boundary resume); those are left to
/// the live Top-8 on replay.
#[derive(Debug, Clone)]
pub struct RouteTrace {
    pub n_logical: usize,
    pub seq_len: usize,
    pub ids: Vec<u8>, // [n_logical, seq_len, 8]
}

impl RouteTrace {
    pub const UNSET: u8 = 255;

    pub fn new(n_logical: usize, seq_len: usize) -> Self {
        Self {
            n_logical,
            seq_len,
            ids: vec![Self::UNSET; n_logical * seq_len * 8],
        }
    }

    /// Fraction of `(layer, position)` cells whose Top-8 *set* differs from `other` (both recorded).
    pub fn set_flip_fraction(&self, other: &RouteTrace) -> f64 {
        if self.ids.len() != other.ids.len() {
            return f64::NAN;
        }
        let mut n = 0usize;
        let mut flips = 0usize;
        for (a, b) in self.ids.chunks_exact(8).zip(other.ids.chunks_exact(8)) {
            if a[0] == Self::UNSET || b[0] == Self::UNSET {
                continue;
            }
            n += 1;
            let mut sa = [0u8; 8];
            let mut sb = [0u8; 8];
            sa.copy_from_slice(a);
            sb.copy_from_slice(b);
            sa.sort_unstable();
            sb.sort_unstable();
            if sa != sb {
                flips += 1;
            }
        }
        if n == 0 { 0.0 } else { flips as f64 / n as f64 }
    }
}

/// Reusable GPU scratch for `unembed_logp_ent_top64` (eliminates 250+ WDDM alloc/free stalls!).
pub struct UnembedGpuScratch {
    pub chunk: usize,
    pub d_in: DeviceBuf,
    pub d_logits: DeviceBuf,
    pub d_tgts: DeviceBuf,
    pub d_logp: DeviceBuf,
    pub d_ent: DeviceBuf,
    pub d_top_i: DeviceBuf,
    pub d_top_p: DeviceBuf,
    pub d_top_l: DeviceBuf,
    pub p_in: smalltide_core::PinnedBuf,
    pub p_tgts: smalltide_core::PinnedBuf,
}

/// Optional pass-selective weight patch for Loop Core physical layer `ip` (6..18).
#[derive(Debug, Clone)]
pub struct PassPatchSpec {
    pub ip: usize,
    pub pass_mask: u8,
    pub base_wo: Vec<u8>,
    pub patched_wo: Vec<u8>,
    pub base_gate: Vec<u8>,
    pub patched_gate: Vec<u8>,
    pub base_router: Vec<f32>,
    pub patched_router: Vec<f32>,
}

/// F32 Additive LoRA side-branch matrices on GPU for one physical layer.
#[derive(Debug, Clone, Copy)]
pub struct GpuLoraMatrix {
    pub a: DeviceBuf, // [rank, in_f] f32 row-major
    pub b: DeviceBuf, // [out_f, rank] f32 row-major
    pub rank: usize,
}

/// Complete F32 Additive LoRA side-branch attached to `Inkling2Engine` during Stage 3/4 & probes.
/// Computes `y += scale * (x @ A^T) @ B^T` in pure FP32 (eliminates BF16 1-ULP quantization cliff!).
pub struct GpuLoraSideBranch {
    pub wo: Vec<Option<GpuLoraMatrix>>,
    pub gate: Vec<Option<GpuLoraMatrix>>,
    pub query: Vec<Option<GpuLoraMatrix>>,
    pub router: Vec<Option<GpuLoraMatrix>>,
    pub ctrl_mlp_down: Vec<Option<GpuLoraMatrix>>,
    pub ctrl_mlp_gain: Vec<Option<GpuLoraMatrix>>,
    pub ctrl_mlp_forget: Vec<Option<GpuLoraMatrix>>,
    pub scales: Vec<f32>,
    pub router_scales: Vec<f32>,
    pub ctrl_mlp_scales: Vec<f32>,
    pub query_scales: Vec<f32>,
    pub pass_masks: Vec<u8>,
    pub d_z: DeviceBuf, // [max_chunk, max_rank] f32 scratch (~256 KB)
}

/// One GPU target slot for on-GPU streaming Phase 0 / Stage 1 / Stage 2B accumulation.
#[derive(Debug, Clone, Copy)]
pub struct GpuTargetSlot {
    pub role: u8, // 0 = wo_ud, 1 = gate_attn, 2 = router, 3 = ctrl_mlp_down, 4 = ctrl_mlp_gain, 5 = ctrl_mlp_forget, 6 = wq_du
    pub out_f: usize,
    pub in_f: usize,
    pub r0: usize,
    pub rank: usize,
    pub d_u0: Option<DeviceBuf>, // [in_f, r0] f32 (for Stage 1 nullspace proj)
    pub d_q: Option<DeviceBuf>,  // [in_f, rank] f32 (for Stage 2B Z = X @ Q)
    pub d_sk: Option<DeviceBuf>, // [in_f, k_sk] f32 (Phase 0 U0_sk or Stage 1 Q_sk)
    pub k_sk: usize,
    pub d_g: Option<DeviceBuf>, // [rank, rank] f32 (Stage 2B G += Z^T Z)
    pub d_r: Option<DeviceBuf>, // [rank, out_f] f32 (Stage 2B R += Z^T dY)
}

/// Which on-GPU streaming op runs inside `dream_tap_capture_attn` / `dream_tap_capture_moe`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuStreamOp {
    /// Phase 0: accumulate Canary range sketch `U0_sk += X^T @ G` on GPU.
    Phase0U0Sketch,
    /// Stage 1: accumulate `Q_sk += (X - (X U0) U0^T)^T @ G` (weighted by `sqrt_w`) on GPU.
    Stage1QSketch,
    /// Stage 1 Fused: accumulate `Q_sk += (X - (X U0) U0^T)^T @ G` unweighted IN THE SAME PASS as Pullback!
    Stage1QSketchFused,
    /// Stage 2B: accumulate Woodbury `G += Z^T Z, R += Z^T dY` + GPU `dh @ W_o` + GPU `moe_router_dy`.
    Stage2BWoodbury,
    /// Stage 2B with Method-B relayed per-layer targets: the forward taps accumulate `G` and stash
    /// `Z` per logical layer; the chunk-end relay (`dream_relay_run`) walks the layers backwards
    /// and accumulates `R += Z^T dY` with each layer's own `dh`. Needs `GpuStreamContext::relay`.
    Stage2BRelay,
    /// Relay only (no target accumulation): per-layer `dh` for `RelayCtx::capture_layers` is
    /// copied to the host (finite-difference check).
    RelayOnly,
}

/// Block-state slots of the relay stash: 0 embed, 1 prelude out, `2 + 2p` = state after the first
/// half of loop pass `p`, `3 + 2p` = loop pass `p` output.
pub const RELAY_SLOTS: usize = 8;
/// Columns of the per-pair alignment partials (`TSUKI_ALIGN_STRIDE` in tsuki_ops.cuh).
pub const RELAY_ALIGN_STRIDE: usize = 16;

/// `Z` stash slots per logical layer: 0 wo, 1 gate, 2 router, 3 query.
pub const RELAY_Z: usize = 4;

/// Method-B relay buffers (`Inkling2Engine::alloc_dream_relay`). The stash holds ONE prefill
/// chunk (`rows_cap` rows) of per-logical-layer state: O(layers x chunk), independent of the
/// sequence length and of the number of sequences.
#[derive(Debug, Clone)]
pub struct RelayCtx {
    pub rows_cap: usize,
    pub rank_max: usize,
    pub n_logical: usize,
    pub hidden: usize,
    pub q_dim: usize,
    /// Coda targets keep the raw `dh_coda` (accumulated by the forward taps exactly as in
    /// `Stage2BWoodbury`); only the layers upstream of the Coda take relayed targets.
    pub coda_raw: bool,
    /// Logical layers whose relayed `dh` (gradient at the layer's post-attention hidden state)
    /// is copied to the host into `DreamTapCapture::relay_dh`.
    pub capture_layers: Vec<usize>,
    /// Per-sequence upload: dL/d(final mix output) `[max_seq_rows, H]`.
    pub d_dh_fin: DeviceBuf,
    pub st_ffn: DeviceBuf,        // [n_logical, rows_cap, H]
    pub st_state: DeviceBuf,      // [RELAY_SLOTS, rows_cap, H]
    pub g_slot: DeviceBuf,        // [RELAY_SLOTS, rows_cap, H]
    pub st_route: DeviceBuf,      // [n_logical, rows_cap, 16] u32
    pub st_z: Option<DeviceBuf>,  // [n_logical * RELAY_Z, rows_cap, rank_max]
    pub st_cg: Option<DeviceBuf>, // [n_logical, rows_cap, q_dim]
    /// Normed attention input per logical layer, only with query targets: the relay recomputes the
    /// raw query, gate, sinks and relative bias from it instead of stashing each of them.
    pub st_nq: Option<DeviceBuf>, // [n_logical, rows_cap, H]
    pub carry: DeviceBuf,         // [rows_cap, H]
    pub g_mid: DeviceBuf,         // [rows_cap, H]
    pub gy: DeviceBuf,            // [rows_cap, H]
    pub t1: DeviceBuf,            // [rows_cap, H]
    pub t2: DeviceBuf,            // [rows_cap, H]
    pub gu: DeviceBuf,            // [rows_cap * 8, 2 * inter]
    pub align: DeviceBuf,         // [rows_cap * 8, RELAY_ALIGN_STRIDE]
    /// Device bytes held by this context.
    pub bytes: usize,
}

impl RelayCtx {
    pub fn ffn(&self, il: usize, n: usize) -> DeviceBuf {
        self.st_ffn.slice(il * self.rows_cap * self.hidden * 4, n * self.hidden * 4)
    }
    pub fn state(&self, slot: usize, n: usize) -> DeviceBuf {
        self.st_state.slice(slot * self.rows_cap * self.hidden * 4, n * self.hidden * 4)
    }
    pub fn grad(&self, slot: usize, n: usize) -> DeviceBuf {
        self.g_slot.slice(slot * self.rows_cap * self.hidden * 4, n * self.hidden * 4)
    }
    pub fn route(&self, il: usize, n: usize) -> DeviceBuf {
        self.st_route.slice(il * self.rows_cap * 64, n * 64)
    }
    pub fn z(&self, il: usize, role: usize, n: usize, rank: usize) -> DeviceBuf {
        self.st_z.expect("relay Z stash").slice((il * RELAY_Z + role) * self.rows_cap * self.rank_max * 4, n * rank * 4)
    }
    pub fn cg(&self, il: usize, n: usize) -> DeviceBuf {
        self.st_cg.expect("relay gate stash").slice(il * self.rows_cap * self.q_dim * 4, n * self.q_dim * 4)
    }
    pub fn nq(&self, il: usize, n: usize) -> DeviceBuf {
        self.st_nq.expect("relay query stash").slice(il * self.rows_cap * self.hidden * 4, n * self.hidden * 4)
    }
    pub fn buffers(&self) -> Vec<DeviceBuf> {
        let mut v = vec![
            self.d_dh_fin, self.st_ffn, self.st_state, self.g_slot, self.st_route, self.carry, self.g_mid,
            self.gy, self.t1, self.t2, self.gu, self.align,
        ];
        v.extend(self.st_z);
        v.extend(self.st_cg);
        v.extend(self.st_nq);
        v
    }
}

/// Finite-difference probe: adds `eps * delta[seq_row]` to the post-attention branch output of
/// logical layer `il` (the point the relayed `dh` of that layer is the gradient of).
#[derive(Debug, Clone, Copy)]
pub struct DreamInject {
    pub il: usize,
    pub delta: DeviceBuf, // [max_seq_rows, H]
    pub eps: f32,
}

/// Reusable O(1)-depth GPU scratch + per-layer target bindings for zero-D2H streaming!
pub struct GpuStreamContext {
    pub op: GpuStreamOp,
    pub max_chunk: usize,
    pub max_seq_rows: usize,
    pub max_g_cols: usize,
    pub writer_scale: f32,
    /// Map `ip -> Vec<GpuTargetSlot>` (up to 3 slots: wo, gate, router)
    pub phys_targets: Vec<Vec<GpuTargetSlot>>,
    /// Per-physical-layer lag-0 sconv effective scale `[H]` on GPU
    pub d_sconv_a: Vec<DeviceBuf>,
    pub d_sconv_m: Vec<DeviceBuf>,
    /// Reusable O(1) GPU scratch buffers (~75 MiB total regardless of model depth!)
    pub d_x_buf: DeviceBuf,    // [max_chunk, q_dim] f32
    pub d_y_buf: DeviceBuf,    // [max_chunk, q_dim] f32
    pub d_dh_att: DeviceBuf,   // [max_chunk, H] f32
    pub d_dy_wo: DeviceBuf,    // [max_chunk, H] f32
    pub d_tmp_proj: DeviceBuf, // [max_chunk, max_g_cols] f32
    pub d_g_rand: DeviceBuf,   // [max_chunk, max_g_cols] f32
    pub d_wo_f32: DeviceBuf,   // [H, q_dim] f32 (1 layer at a time!)
    /// Per-sequence uploaded buffers (uploaded once per sequence: 10 KB + 12 MB)
    pub d_row_sw: DeviceBuf,  // [max_seq_rows] f32 (`sqrt(w_t)`)
    pub d_dh_coda: DeviceBuf, // [max_seq_rows, H] f32
    /// Method-B relay buffers (required by `Stage2BRelay` / `RelayOnly`).
    pub relay: Option<RelayCtx>,
    /// `--attn-query-check`: logical layers whose query VJP is compared with finite differences of
    /// the real attention kernel inside a `RelayOnly` pass.
    pub query_check: Vec<usize>,
}

impl GpuStreamContext {
    /// The op the forward taps run for physical layer `ip`: with `RelayCtx::coda_raw` the Coda
    /// targets of a relay pass are accumulated immediately from the raw `dh_coda`.
    pub fn op_for(&self, is_coda: bool) -> GpuStreamOp {
        match (self.op, self.relay.as_ref()) {
            (GpuStreamOp::Stage2BRelay, Some(rl)) if rl.coda_raw && is_coda => GpuStreamOp::Stage2BWoodbury,
            (op, _) => op,
        }
    }
    /// Query targets (or the query check) need this layer's K/V pages until the chunk's relay is done.
    pub fn needs_kv(&self) -> bool {
        !self.query_check.is_empty() || self.phys_targets.iter().flatten().any(|t| t.role == 6)
    }
    pub fn is_relay(&self) -> bool {
        self.relay.is_some() && matches!(self.op, GpuStreamOp::Stage2BRelay | GpuStreamOp::RelayOnly)
    }
}

/// Configuration for a single `prefill_with_dream_tap` run.
#[derive(Debug, Clone)]
pub struct DreamTapConfig {
    pub pos_start: usize,
    pub pos_end: usize,
    pub min_layer: usize,
    pub logical_layers: Vec<usize>,
    pub capture_layers: bool,
    pub capture_moe_tmp: bool,
    pub moe_tmp_min_logical: usize,
    pub pass_patch: Option<PassPatchSpec>,
}

/// Captured host activations for one logical layer (used only when `capture_layers == true` without GPU streaming).
#[derive(Debug, Clone, Default)]
pub struct LayerTapData {
    pub logical_idx: usize,
    pub layer_idx: usize,
    pub rows: usize,
    pub nq: Vec<f32>,
    pub attn_raw: Vec<f32>,
    pub gate_raw: Vec<f32>,
    pub moe_norm: Vec<f32>,
    pub route_ids: Vec<u32>,
    pub route_w: Vec<f32>,
    pub moe_tmp: Vec<f32>,
}

/// Complete captured output of `prefill_with_dream_tap`.
#[derive(Debug, Clone, Default)]
pub struct DreamTapCapture {
    pub rows: usize,
    pub num_blocks: usize,
    pub final_blocks: Vec<f32>,
    pub final_cur: Vec<f32>,
    pub final_pre_norm: Vec<f32>,
    pub final_normed: Vec<f32>,
    pub layers: Vec<LayerTapData>,
    pub coda_boundary: Option<CodaBoundarySnapshot>,
    /// Relayed per-layer `dh` rows for `RelayCtx::capture_layers` (`(logical layer, [rows, H])`).
    pub relay_dh: Vec<(usize, Vec<f32>)>,
    /// Sum of squares of the stashed post-attention hidden state of each captured layer.
    pub relay_ffn_sq: Vec<(usize, f64)>,
    /// Routed (row, expert) pairs the relay walked / had to skip (expert not resident in VRAM).
    pub relay_pairs: u64,
    pub relay_skipped_pairs: u64,
    /// Wall-clock seconds spent in the chunk-end relay (stream synced before and after).
    pub relay_secs: f64,
}

/// Compact output of on-GPU `unembed_logp_ent_top64` (zero 1.2 GB logits D2H!).
#[derive(Debug, Clone)]
pub struct GpuLogpOut {
    pub logps: Vec<f32>,      // [rows]
    pub entropies: Vec<f32>,  // [rows]
    pub top_ids: Vec<u32>,    // [rows * 64] (empty when !need_top64)
    pub top_probs: Vec<f32>,  // [rows * 64] (empty when !need_top64)
    pub top_logits: Vec<f32>, // [rows * 64] (empty when !need_top64)
}

pub(crate) struct DreamTapState {
    pub cfg: DreamTapConfig,
    pub out: DreamTapCapture,
    pub logical_to_slot: HashMap<usize, usize>,
    pub pass_patched_active: bool,
    pub chunk_pos0: usize,
    pub chunk_m: usize,
    pub gpu_stream: Option<*const GpuStreamContext>,
    pub save_coda_boundary: bool,
    pub resume_coda: Option<*const CodaBoundarySnapshot>,
    pub resume_chunk_idx: usize,
    /// Relay: this chunk's routed expert ids per logical layer (`[tapped rows * 8]`).
    pub relay_ids: Vec<Vec<u32>>,
    /// Relay: which target roles stashed a `Z` for this chunk, per logical layer.
    pub relay_z: Vec<[bool; RELAY_Z]>,
}

// SAFETY: GpuStreamContext is only accessed synchronously during `prefill_with_dream_tap_stream` on the owning thread.
unsafe impl Send for DreamTapState {}

impl DreamTapState {
    pub fn new(
        cfg: DreamTapConfig,
        num_physical_layers: usize,
        loop_start: usize,
        loop_end: usize,
        loop_passes: usize,
        gpu_stream: Option<*const GpuStreamContext>,
        save_coda_boundary: bool,
        resume_coda: Option<*const CodaBoundarySnapshot>,
    ) -> Self {
        let mut layers = Vec::new();
        let mut logical_to_slot = HashMap::new();
        if cfg.capture_layers || gpu_stream.is_some() {
            let core_len = loop_end - loop_start;
            let coda_base = loop_start + loop_passes * core_len;
            let targets: Vec<usize> = if !cfg.logical_layers.is_empty() {
                cfg.logical_layers.clone()
            } else if cfg.min_layer >= loop_end && cfg.min_layer < num_physical_layers {
                (cfg.min_layer..num_physical_layers)
                    .map(|ip| coda_base + (ip - loop_end))
                    .collect()
            } else {
                Vec::new()
            };

            for (slot, il) in targets.into_iter().enumerate() {
                let ip = if il < loop_start {
                    il
                } else if il < coda_base {
                    loop_start + ((il - loop_start) % core_len)
                } else {
                    loop_end + (il - coda_base)
                };
                logical_to_slot.insert(il, slot);
                if cfg.capture_layers && gpu_stream.is_none() {
                    layers.push(LayerTapData {
                        logical_idx: il,
                        layer_idx: ip,
                        ..Default::default()
                    });
                }
            }
        }
        Self {
            cfg,
            out: DreamTapCapture {
                layers,
                ..Default::default()
            },
            logical_to_slot,
            pass_patched_active: false,
            chunk_pos0: 0,
            chunk_m: 0,
            gpu_stream,
            save_coda_boundary,
            resume_coda,
            resume_chunk_idx: 0,
            relay_ids: Vec::new(),
            relay_z: Vec::new(),
        }
    }

    #[inline]
    pub fn chunk_overlap(&self) -> Option<(usize, usize)> {
        let c0 = self.chunk_pos0;
        let c1 = c0 + self.chunk_m;
        let lo = self.cfg.pos_start.max(c0);
        let hi = self.cfg.pos_end.min(c1);
        if lo < hi {
            Some((lo - c0, hi - c0))
        } else {
            None
        }
    }
}

fn d2h_f32<B: ComputeBackend>(
    b: &B,
    buf: DeviceBuf,
    byte_off: usize,
    n_f32: usize,
    stream: smalltide_core::Stream,
) -> Result<Vec<f32>> {
    let mut raw = vec![0u8; n_f32 * 4];
    b.memcpy_d2h_sync(&mut raw, buf.slice(byte_off, n_f32 * 4), 0, stream)?;
    let mut out = Vec::with_capacity(n_f32);
    for ch in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

fn d2h_u32<B: ComputeBackend>(
    b: &B,
    buf: DeviceBuf,
    byte_off: usize,
    n_u32: usize,
    stream: smalltide_core::Stream,
) -> Result<Vec<u32>> {
    let mut raw = vec![0u8; n_u32 * 4];
    b.memcpy_d2h_sync(&mut raw, buf.slice(byte_off, n_u32 * 4), 0, stream)?;
    let mut out = Vec::with_capacity(n_u32);
    for ch in raw.chunks_exact(4) {
        out.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

pub fn upload_f32_to_device<B: ComputeBackend>(
    b: &B,
    dst: DeviceBuf,
    src: &[f32],
    stream: smalltide_core::Stream,
) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let bytes = src.len() * 4;
    let p = b.alloc_pinned(bytes)?;
    let res = (|| -> Result<()> {
        unsafe {
            let sl = b.pinned_as_mut_slice(p)?;
            let raw = std::slice::from_raw_parts(src.as_ptr() as *const u8, bytes);
            sl[..bytes].copy_from_slice(raw);
        }
        b.memcpy_h2d_async(dst, 0, p, 0, bytes, stream)?;
        b.sync_stream(stream)
    })();
    let _ = b.free_pinned(p);
    res
}

pub fn alloc_and_upload_f32<B: ComputeBackend>(
    b: &B,
    src: &[f32],
    stream: smalltide_core::Stream,
) -> Result<DeviceBuf> {
    let buf = b.alloc_device((src.len() * 4).max(4))?;
    upload_f32_to_device(b, buf, src, stream)?;
    Ok(buf)
}

pub fn download_f32_from_device<B: ComputeBackend>(
    b: &B,
    src: DeviceBuf,
    n_f32: usize,
    stream: smalltide_core::Stream,
) -> Result<Vec<f32>> {
    d2h_f32(b, src, 0, n_f32, stream)
}

impl<B: ComputeBackend> Inkling2Engine<B> {
    // -----------------------------------------------------------------------
    // F32 Additive LoRA Side-Branch Management (`y += scale * (x @ A^T) @ B^T`)
    // -----------------------------------------------------------------------

    pub fn set_dream_lora(&mut self, lora: Option<GpuLoraSideBranch>) {
        self.dream_lora = lora;
    }

    /// Finite-difference probe for the relay check (see `DreamInject`); `None` clears it.
    pub fn set_dream_inject(&mut self, inject: Option<DreamInject>) {
        self.dream_inject = inject;
    }

    /// Allocates the Method-B relay stash for chunks of up to `rows_cap` tapped rows.
    /// `with_targets` adds the per-layer `Z` / gate-coefficient stash that `Stage2BRelay` needs.
    pub fn alloc_dream_relay(
        &self,
        rows_cap: usize,
        rank_max: usize,
        max_seq_rows: usize,
        with_targets: bool,
        coda_raw: bool,
        with_query: bool,
    ) -> Result<RelayCtx> {
        let cfg = &self.cfg;
        let (start, end) = (cfg.loop_start_layer, cfg.loop_end_exclusive);
        let blk = cfg.n_layers_per_attn_res_block;
        if start != blk || end != 3 * blk || cfg.num_physical_layers != 4 * blk || cfg.loop_passes * 2 + 2 > RELAY_SLOTS {
            return Err(smalltide_core::SmallTideError::Unsupported(
                "dream relay: expects prelude = 1 block, loop core = 2 blocks, coda = 1 block".into(),
            ));
        }
        let h = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        if inter.div_ceil(128) > RELAY_ALIGN_STRIDE {
            return Err(smalltide_core::SmallTideError::Unsupported("dream relay: intermediate size too large".into()));
        }
        let n_logical = self.layer_states.len();
        let b = &*self.backend;
        let mut bytes = 0usize;
        let mut alloc = |n: usize| -> Result<DeviceBuf> {
            let sz = n.max(1) * 4;
            bytes += sz;
            b.alloc_device(sz)
        };
        let rows_seq = max_seq_rows.max(1);
        let d_dh_fin = alloc(rows_seq * h)?;
        let st_ffn = alloc(n_logical * rows_cap * h)?;
        let st_state = alloc(RELAY_SLOTS * rows_cap * h)?;
        let g_slot = alloc(RELAY_SLOTS * rows_cap * h)?;
        let st_route = alloc(n_logical * rows_cap * 16)?;
        let (st_z, st_cg) = if with_targets {
            (Some(alloc(n_logical * RELAY_Z * rows_cap * rank_max.max(1))?), Some(alloc(n_logical * rows_cap * q_dim)?))
        } else {
            (None, None)
        };
        let st_nq = if with_query { Some(alloc(n_logical * rows_cap * h)?) } else { None };
        let carry = alloc(rows_cap * h)?;
        let g_mid = alloc(rows_cap * h)?;
        let gy = alloc(rows_cap * h)?;
        let t1 = alloc(rows_cap * h)?;
        let t2 = alloc(rows_cap * h)?;
        let gu = alloc(rows_cap * 8 * 2 * inter)?;
        let align = alloc(rows_cap * 8 * RELAY_ALIGN_STRIDE)?;
        Ok(RelayCtx {
            rows_cap,
            rank_max: rank_max.max(1),
            n_logical,
            hidden: h,
            q_dim,
            coda_raw,
            capture_layers: Vec::new(),
            d_dh_fin,
            st_ffn,
            st_state,
            g_slot,
            st_route,
            st_z,
            st_cg,
            st_nq,
            carry,
            g_mid,
            gy,
            t1,
            t2,
            gu,
            align,
            bytes,
        })
    }

    pub fn free_dream_relay(&self, rl: RelayCtx) {
        for buf in rl.buffers() {
            let _ = self.backend.free_device(buf);
        }
    }

    pub fn dream_lora_mut(&mut self) -> Option<&mut GpuLoraSideBranch> {
        self.dream_lora.as_mut()
    }

    #[inline]
    fn loop_pass_of(&self, il: usize, ip: usize) -> usize {
        if self.cfg.is_loop_core_layer(ip) {
            let core_len = self.cfg.loop_end_exclusive - self.cfg.loop_start_layer;
            (il - self.cfg.loop_start_layer) / core_len
        } else {
            0
        }
    }

    pub(crate) fn dream_lora_apply_gate(
        &mut self,
        il: usize,
        ip: usize,
        x: DeviceBuf,
        y: DeviceBuf,
        m: usize,
        in_f: usize,
        out_f: usize,
    ) -> Result<()> {
        let pass = self.loop_pass_of(il, ip);
        let Some(ref lr) = self.dream_lora else {
            return Ok(());
        };
        let sc = lr.scales[ip];
        if sc == 0.0 || (lr.pass_masks[ip] & (1u8 << pass)) == 0 {
            return Ok(());
        }
        let Some(mat) = lr.gate[ip] else {
            return Ok(());
        };
        let s = self.tide.compute_stream;
        self.backend
            .tsuki_gemm_abt_scale_add(lr.d_z, x, mat.a, m, in_f, mat.rank, 1.0, 0.0, s)?;
        self.backend
            .tsuki_gemm_abt_scale_add(y, lr.d_z, mat.b, m, mat.rank, out_f, sc, 1.0, s)
    }

    /// `wq_du` side branch: adds to the raw query, before its scale / clip / tau.
    pub(crate) fn dream_lora_apply_query(&self, il: usize, ip: usize, x: DeviceBuf, y: DeviceBuf, m: usize, in_f: usize, out_f: usize) -> Result<()> {
        let pass = self.loop_pass_of(il, ip);
        let Some(ref lr) = self.dream_lora else {
            return Ok(());
        };
        let sc = lr.query_scales[ip];
        if sc == 0.0 || (lr.pass_masks[ip] & (1u8 << pass)) == 0 {
            return Ok(());
        }
        let Some(mat) = lr.query[ip] else {
            return Ok(());
        };
        let s = self.tide.compute_stream;
        self.backend.tsuki_gemm_abt_scale_add(lr.d_z, x, mat.a, m, in_f, mat.rank, 1.0, 0.0, s)?;
        self.backend.tsuki_gemm_abt_scale_add(y, lr.d_z, mat.b, m, mat.rank, out_f, sc, 1.0, s)
    }

    pub(crate) fn dream_lora_apply_wo(
        &mut self,
        il: usize,
        ip: usize,
        x: DeviceBuf,
        y: DeviceBuf,
        m: usize,
        in_f: usize,
        out_f: usize,
    ) -> Result<()> {
        let pass = self.loop_pass_of(il, ip);
        let Some(ref lr) = self.dream_lora else {
            return Ok(());
        };
        let sc = lr.scales[ip];
        if sc == 0.0 || (lr.pass_masks[ip] & (1u8 << pass)) == 0 {
            return Ok(());
        }
        let Some(mat) = lr.wo[ip] else {
            return Ok(());
        };
        let s = self.tide.compute_stream;
        self.backend
            .tsuki_gemm_abt_scale_add(lr.d_z, x, mat.a, m, in_f, mat.rank, 1.0, 0.0, s)?;
        self.backend
            .tsuki_gemm_abt_scale_add(y, lr.d_z, mat.b, m, mat.rank, out_f, sc, 1.0, s)
    }

    pub(crate) fn dream_lora_apply_router(
        &mut self,
        il: usize,
        ip: usize,
        x: DeviceBuf,
        y: DeviceBuf,
        m: usize,
        in_f: usize,
        out_f: usize,
    ) -> Result<()> {
        let pass = self.loop_pass_of(il, ip);
        let Some(ref lr) = self.dream_lora else {
            return Ok(());
        };
        let sc = lr.router_scales[ip];
        if sc == 0.0 || (lr.pass_masks[ip] & (1u8 << pass)) == 0 {
            return Ok(());
        }
        let Some(mat) = lr.router[ip] else {
            return Ok(());
        };
        let s = self.tide.compute_stream;
        self.backend
            .tsuki_gemm_abt_scale_add(lr.d_z, x, mat.a, m, in_f, mat.rank, 1.0, 0.0, s)?;
        self.backend
            .tsuki_gemm_abt_scale_add(y, lr.d_z, mat.b, m, mat.rank, out_f, sc, 1.0, s)
    }

    pub(crate) fn dream_lora_apply_ctrl_mlp(
        &self,
        il: usize,
        ip: usize,
        which: u8, // 0 = down, 1 = gain, 2 = forget
        x: DeviceBuf,
        y: DeviceBuf,
        m: usize,
        in_f: usize,
        out_f: usize,
        s: smalltide_core::Stream,
    ) -> Result<()> {
        let pass = self.loop_pass_of(il, ip);
        let Some(ref lr) = self.dream_lora else {
            return Ok(());
        };
        let sc = lr.ctrl_mlp_scales[ip];
        if sc == 0.0 || (lr.pass_masks[ip] & (1u8 << pass)) == 0 {
            return Ok(());
        }
        let mat_opt = match which {
            0 => lr.ctrl_mlp_down[ip],
            1 => lr.ctrl_mlp_gain[ip],
            _ => lr.ctrl_mlp_forget[ip],
        };
        let Some(mat) = mat_opt else {
            return Ok(());
        };
        self.backend
            .tsuki_gemm_abt_scale_add(lr.d_z, x, mat.a, m, in_f, mat.rank, 1.0, 0.0, s)?;
        self.backend
            .tsuki_gemm_abt_scale_add(y, lr.d_z, mat.b, m, mat.rank, out_f, sc, 1.0, s)
    }

    // -----------------------------------------------------------------------
    // Frozen-Selection Forward: record the Top-8 expert ids of a reference pass, replay them later
    // -----------------------------------------------------------------------

    /// When on, every following dream-tap prefill records its Top-8 ids into a fresh `RouteTrace`
    /// (collect it with `take_dream_route_trace` right after the prefill).
    pub fn set_dream_route_record(&mut self, on: bool) {
        self.dream_route_rec_on = on;
        if !on {
            self.dream_route_rec = None;
        }
    }

    pub fn take_dream_route_trace(&mut self) -> Option<RouteTrace> {
        self.dream_route_rec.take()
    }

    /// `Some(trace)`: following dream-tap prefills keep the recorded expert sets and only recompute
    /// their weights (smooth in any weight perturbation). `None`: live Top-8 routing again.
    pub fn set_dream_route_replay(&mut self, trace: Option<std::sync::Arc<RouteTrace>>) {
        self.dream_route_replay = trace;
    }

    pub(crate) fn dream_route_record_hook(&mut self, il: usize, ids: &[u32], m: usize) {
        let Some(pos0) = self.dream_tap.as_ref().map(|t| t.chunk_pos0) else {
            return;
        };
        let Some(tr) = self.dream_route_rec.as_mut() else {
            return;
        };
        if il >= tr.n_logical {
            return;
        }
        for r in 0..m {
            let pos = pos0 + r;
            if pos >= tr.seq_len {
                break;
            }
            let dst = &mut tr.ids[(il * tr.seq_len + pos) * 8..(il * tr.seq_len + pos + 1) * 8];
            for k in 0..8 {
                dst[k] = ids[r * 8 + k].min(254) as u8;
            }
        }
    }

    pub(crate) fn dream_route_replay_hook(
        &mut self,
        il: usize,
        route: DeviceBuf,
        logits: DeviceBuf,
        m: usize,
    ) -> Result<()> {
        let Some(pos0) = self.dream_tap.as_ref().map(|t| t.chunk_pos0) else {
            return Ok(());
        };
        let Some(tr) = self.dream_route_replay.clone() else {
            return Ok(());
        };
        if il >= tr.n_logical || pos0 + m > tr.seq_len {
            return Ok(());
        }
        let base = (il * tr.seq_len + pos0) * 8;
        let src = &tr.ids[base..base + m * 8];
        // A layer the trace never saw (or only partly saw) keeps its live routing.
        if src.iter().any(|&v| v == RouteTrace::UNSET) {
            return Ok(());
        }
        let words: Vec<u32> = src.iter().map(|&v| v as u32).collect();
        let bytes = words.len() * 4;
        let need_alloc = match self.dream_route_dev {
            Some(d) => d.size_bytes < bytes,
            None => true,
        };
        if need_alloc {
            if let Some(old) = self.dream_route_dev.take() {
                let _ = self.backend.free_device(old);
            }
            self.dream_route_dev = Some(self.backend.alloc_device(bytes.max(1024 * 8 * 4))?);
        }
        let d_ids = self.dream_route_dev.unwrap();
        let as_f32: &[f32] = unsafe { std::slice::from_raw_parts(words.as_ptr() as *const f32, words.len()) };
        self.upload_f32_staged(d_ids, as_f32)?;
        let s = self.tide.compute_stream;
        self.backend.tsuki_router_fixed8_rows(
            route,
            logits,
            d_ids,
            self.cfg.route_scale,
            m,
            self.cfg.n_routed_experts,
            16,
            s,
        )
    }

    // -----------------------------------------------------------------------
    // Pass-Selective Legacy Weight Patching (for BF16 vs F32 A/B comparison!)
    // -----------------------------------------------------------------------

    pub(crate) fn dream_tap_enter_loop_pass(&mut self, pass: usize) -> Result<()> {
        let action = {
            let Some(tap) = self.dream_tap.as_ref() else {
                return Ok(());
            };
            let Some(pp) = tap.cfg.pass_patch.as_ref() else {
                return Ok(());
            };
            let want = (pp.pass_mask & (1u8 << pass)) != 0;
            if want == tap.pass_patched_active {
                None
            } else {
                Some((pp.ip, want))
            }
        };
        if let Some((ip, want)) = action {
            let pp = self
                .dream_tap
                .as_mut()
                .unwrap()
                .cfg
                .pass_patch
                .take()
                .unwrap();
            let res = if want {
                self.patch_layer_weights(
                    ip,
                    Some(&pp.patched_wo),
                    Some(&pp.patched_gate),
                    Some(&pp.patched_router),
                )
            } else {
                self.patch_layer_weights(
                    ip,
                    Some(&pp.base_wo),
                    Some(&pp.base_gate),
                    Some(&pp.base_router),
                )
            };
            let tap = self.dream_tap.as_mut().unwrap();
            tap.cfg.pass_patch = Some(pp);
            res?;
            tap.pass_patched_active = want;
        }
        Ok(())
    }

    pub(crate) fn dream_tap_exit_loop(&mut self) -> Result<()> {
        let need_restore = self
            .dream_tap
            .as_ref()
            .is_some_and(|t| t.pass_patched_active && t.cfg.pass_patch.is_some());
        if need_restore {
            let pp = self
                .dream_tap
                .as_mut()
                .unwrap()
                .cfg
                .pass_patch
                .take()
                .unwrap();
            let res = self.patch_layer_weights(
                pp.ip,
                Some(&pp.base_wo),
                Some(&pp.base_gate),
                Some(&pp.base_router),
            );
            let tap = self.dream_tap.as_mut().unwrap();
            tap.cfg.pass_patch = Some(pp);
            res?;
            tap.pass_patched_active = false;
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Activation Capture + Zero-D2H On-GPU Streaming (Phase 0, Stage 1, Stage 2B)
    // -----------------------------------------------------------------------

    pub(crate) fn dream_tap_capture_attn(
        &mut self,
        il: usize,
        ip: usize,
        nq: DeviceBuf,
        attn_out: DeviceBuf,
        gate_out: DeviceBuf,
        h: usize,
        q_dim: usize,
    ) -> Result<()> {
        let (lo, n_rows, seq_row_off, gpu_ptr, slot_opt) = {
            let Some(tap) = self.dream_tap.as_ref() else {
                return Ok(());
            };
            let Some(&slot) = tap.logical_to_slot.get(&il) else {
                return Ok(());
            };
            let Some((lo, hi)) = tap.chunk_overlap() else {
                return Ok(());
            };
            let seq_row_off = (tap.chunk_pos0 + lo) - tap.cfg.pos_start;
            (lo, hi - lo, seq_row_off, tap.gpu_stream, Some(slot))
        };

        // Fast Path: 100% On-GPU Streaming (ZERO activation PCIe D2H!)
        if let Some(ptr) = gpu_ptr {
            let ctx = unsafe { &*ptr };
            let targets = &ctx.phys_targets[ip];
            if ctx.op == GpuStreamOp::RelayOnly && ctx.is_relay() && ctx.query_check.contains(&il) {
                let pos0 = self.dream_tap.as_ref().unwrap().chunk_pos0 + lo;
                let (s, rl) = (self.tide.compute_stream, ctx.relay.as_ref().unwrap());
                let (nq_sl, att_sl) = (nq.slice(lo * h * 4, n_rows * h * 4), attn_out.slice(lo * q_dim * 4, n_rows * q_dim * 4));
                // Stashed for the same check at the end of the chunk, when the relay reads the K/V pages.
                self.backend.vec_copy(rl.nq(il, n_rows), nq_sl, n_rows * h, s)?;
                self.backend.vec_copy(rl.cg(il, n_rows), att_sl, n_rows * q_dim, s)?;
                return self.dream_query_check(il, ip, nq_sl, att_sl, n_rows, pos0, "forward");
            }
            if targets.is_empty() {
                return Ok(());
            }
            let s = self.tide.compute_stream;
            let b = &*self.backend;
            let nq_sl = nq.slice(lo * h * 4, n_rows * h * 4);
            let att_sl = attn_out.slice(lo * q_dim * 4, n_rows * q_dim * 4);
            let gate_sl = gate_out.slice(lo * q_dim * 4, n_rows * q_dim * 4);
            let sw_sl = ctx.d_row_sw.slice(seq_row_off * 4, n_rows * 4);
            let dh_sl = ctx.d_dh_coda.slice(seq_row_off * h * 4, n_rows * h * 4);

            // Helper: project `d_x_buf [n_rows, in_f]` out of Canary null-space `d_u0 [in_f, r0]` in-place on GPU!
            let gpu_proj_null = |x_buf: DeviceBuf, u0: DeviceBuf, in_f: usize, r0: usize| -> Result<()> {
                b.tsuki_gemm_ab(ctx.d_tmp_proj, x_buf, u0, n_rows, in_f, r0, 0.0, s)?;
                b.tsuki_gemm_abt_scale_add(x_buf, ctx.d_tmp_proj, u0, n_rows, r0, in_f, -1.0, 1.0, s)
            };

            let op_eff = ctx.op_for(ip >= self.cfg.loop_end_exclusive);
            let mut z_done = [false; RELAY_Z];
            let pos0 = self.dream_tap.as_ref().map(|t| t.chunk_pos0).unwrap_or(0) + lo;
            match op_eff {
                GpuStreamOp::RelayOnly => {}
                GpuStreamOp::Stage2BRelay => {
                    // Deferred targets: G now, Z (and the gate coefficient) stashed for the relay.
                    let rl = ctx.relay.as_ref().expect("Stage2BRelay needs a relay context");
                    for ts in targets {
                        if ts.role == 0 {
                            b.tsuki_elem_prep(ctx.d_x_buf, att_sl, Some(gate_sl), None, Some(sw_sl), n_rows, q_dim, 1.0, 0, s)?;
                            b.tsuki_gemm_ab(ctx.d_tmp_proj, ctx.d_x_buf, ts.d_q.unwrap(), n_rows, q_dim, ts.rank, 0.0, s)?;
                            b.tsuki_gemm_atb_add(ts.d_g.unwrap(), ctx.d_tmp_proj, ctx.d_tmp_proj, n_rows, ts.rank, ts.rank, s)?;
                            b.vec_copy(rl.z(il, 0, n_rows, ts.rank), ctx.d_tmp_proj.slice(0, n_rows * ts.rank * 4), n_rows * ts.rank, s)?;
                            z_done[0] = true;
                        } else if ts.role == 1 {
                            b.tsuki_elem_prep(rl.cg(il, n_rows), att_sl, Some(gate_sl), None, Some(sw_sl), n_rows, q_dim, 1.0, 6, s)?;
                            b.tsuki_elem_prep(ctx.d_x_buf, nq_sl, None, None, Some(sw_sl), n_rows, h, 1.0, 1, s)?;
                            b.tsuki_gemm_ab(ctx.d_tmp_proj, ctx.d_x_buf, ts.d_q.unwrap(), n_rows, h, ts.rank, 0.0, s)?;
                            b.tsuki_gemm_atb_add(ts.d_g.unwrap(), ctx.d_tmp_proj, ctx.d_tmp_proj, n_rows, ts.rank, ts.rank, s)?;
                            b.vec_copy(rl.z(il, 1, n_rows, ts.rank), ctx.d_tmp_proj.slice(0, n_rows * ts.rank * 4), n_rows * ts.rank, s)?;
                            z_done[1] = true;
                        } else if ts.role == 6 {
                            b.tsuki_elem_prep(ctx.d_x_buf, nq_sl, None, None, Some(sw_sl), n_rows, h, 1.0, 1, s)?;
                            b.tsuki_gemm_ab(ctx.d_tmp_proj, ctx.d_x_buf, ts.d_q.unwrap(), n_rows, h, ts.rank, 0.0, s)?;
                            b.tsuki_gemm_atb_add(ts.d_g.unwrap(), ctx.d_tmp_proj, ctx.d_tmp_proj, n_rows, ts.rank, ts.rank, s)?;
                            b.vec_copy(rl.z(il, 3, n_rows, ts.rank), ctx.d_tmp_proj.slice(0, n_rows * ts.rank * 4), n_rows * ts.rank, s)?;
                            b.vec_copy(rl.nq(il, n_rows), nq_sl, n_rows * h, s)?;
                            z_done[3] = true;
                        }
                    }
                }
                GpuStreamOp::Phase0U0Sketch => {
                    for ts in targets {
                        let g_sl = ctx.d_g_rand.slice(seq_row_off * ts.k_sk * 4, n_rows * ts.k_sk * 4);
                        if ts.role == 0 {
                            // wo_ud: x_wo = attn * sig(gate)
                            b.tsuki_elem_prep(ctx.d_x_buf, att_sl, Some(gate_sl), None, None, n_rows, q_dim, 1.0, 0, s)?;
                            b.tsuki_gemm_atb_add(ts.d_sk.unwrap(), ctx.d_x_buf, g_sl, n_rows, q_dim, ts.k_sk, s)?;
                        } else if ts.role == 1 || ts.role == 6 {
                            // gate_attn / wq_du: x = nq
                            b.tsuki_gemm_atb_add(ts.d_sk.unwrap(), nq_sl, g_sl, n_rows, h, ts.k_sk, s)?;
                        }
                    }
                }
                GpuStreamOp::Stage1QSketch | GpuStreamOp::Stage1QSketchFused => {
                    let row_sw_opt = if ctx.op == GpuStreamOp::Stage1QSketch {
                        Some(sw_sl)
                    } else {
                        None
                    };
                    for ts in targets {
                        let g_sl = ctx.d_g_rand.slice(seq_row_off * ts.k_sk * 4, n_rows * ts.k_sk * 4);
                        if ts.role == 0 {
                            b.tsuki_elem_prep(ctx.d_x_buf, att_sl, Some(gate_sl), None, row_sw_opt, n_rows, q_dim, 1.0, 0, s)?;
                            gpu_proj_null(ctx.d_x_buf, ts.d_u0.unwrap(), q_dim, ts.r0)?;
                            b.tsuki_gemm_atb_add(ts.d_sk.unwrap(), ctx.d_x_buf, g_sl, n_rows, q_dim, ts.k_sk, s)?;
                        } else if ts.role == 1 || ts.role == 6 {
                            b.tsuki_elem_prep(ctx.d_x_buf, nq_sl, None, None, row_sw_opt, n_rows, h, 1.0, 1, s)?;
                            gpu_proj_null(ctx.d_x_buf, ts.d_u0.unwrap(), h, ts.r0)?;
                            b.tsuki_gemm_atb_add(ts.d_sk.unwrap(), ctx.d_x_buf, g_sl, n_rows, h, ts.k_sk, s)?;
                        }
                    }
                }
                GpuStreamOp::Stage2BWoodbury => {
                    // Prepare `dh_att_raw = dh_coda * attn_sconv_lag0 * writer_scale` and `dy_wo = dh_att_raw * sw`
                    b.tsuki_elem_prep(ctx.d_dh_att, dh_sl, Some(ctx.d_sconv_a[ip]), None, None, n_rows, h, ctx.writer_scale, 3, s)?;
                    b.tsuki_elem_prep(ctx.d_dy_wo, dh_sl, Some(ctx.d_sconv_a[ip]), None, Some(sw_sl), n_rows, h, ctx.writer_scale, 3, s)?;

                    for ts in targets {
                        if ts.role == 0 {
                            // wo_ud: x_wo -> Z = x_wo @ Q -> G += Z^T Z, R += Z^T dy_wo
                            b.tsuki_elem_prep(ctx.d_x_buf, att_sl, Some(gate_sl), None, Some(sw_sl), n_rows, q_dim, 1.0, 0, s)?;
                            b.tsuki_gemm_ab(ctx.d_tmp_proj, ctx.d_x_buf, ts.d_q.unwrap(), n_rows, q_dim, ts.rank, 0.0, s)?;
                            b.tsuki_gemm_atb_add(ts.d_g.unwrap(), ctx.d_tmp_proj, ctx.d_tmp_proj, n_rows, ts.rank, ts.rank, s)?;
                            b.tsuki_gemm_atb_add(ts.d_r.unwrap(), ctx.d_tmp_proj, ctx.d_dy_wo, n_rows, ts.rank, h, s)?;
                        } else if ts.role == 1 {
                            // gate_attn: unpack layer.wo BF16->F32 on GPU, g_attn = dh_att_raw @ W_o (0.3 ms ON GPU!)
                            let wo_buf = self.dense.layers[ip].wo.data;
                            b.tsuki_bf16_to_f32(ctx.d_wo_f32, wo_buf, h * q_dim, s)?;
                            b.tsuki_gemm_ab(ctx.d_y_buf, ctx.d_dh_att, ctx.d_wo_f32, n_rows, h, q_dim, 0.0, s)?;
                            // dy_ga = g_attn * attn * sig * (1 - sig) * sw (written into d_y_buf in-place!)
                            b.tsuki_elem_prep(ctx.d_y_buf, ctx.d_y_buf, Some(att_sl), Some(gate_sl), Some(sw_sl), n_rows, q_dim, 1.0, 2, s)?;
                            // x_ga = nq * sw -> Z = x_ga @ Q -> G += Z^T Z, R += Z^T dy_ga
                            b.tsuki_elem_prep(ctx.d_x_buf, nq_sl, None, None, Some(sw_sl), n_rows, h, 1.0, 1, s)?;
                            b.tsuki_gemm_ab(ctx.d_tmp_proj, ctx.d_x_buf, ts.d_q.unwrap(), n_rows, h, ts.rank, 0.0, s)?;
                            b.tsuki_gemm_atb_add(ts.d_g.unwrap(), ctx.d_tmp_proj, ctx.d_tmp_proj, n_rows, ts.rank, ts.rank, s)?;
                            b.tsuki_gemm_atb_add(ts.d_r.unwrap(), ctx.d_tmp_proj, ctx.d_y_buf, n_rows, ts.rank, q_dim, s)?;
                        } else if ts.role == 6 {
                            // wq_du: u = (dh_att_raw @ W_o) * sig(gate) * sw, pulled back through the attention.
                            let wo_buf = self.dense.layers[ip].wo.data;
                            b.tsuki_bf16_to_f32(ctx.d_wo_f32, wo_buf, h * q_dim, s)?;
                            b.tsuki_gemm_ab(ctx.d_y_buf, ctx.d_dh_att, ctx.d_wo_f32, n_rows, h, q_dim, 0.0, s)?;
                            b.tsuki_elem_prep(ctx.d_x_buf, ctx.d_y_buf, Some(gate_sl), None, Some(sw_sl), n_rows, q_dim, 1.0, 0, s)?;
                            self.dream_query_prep(ip, nq_sl, n_rows, pos0)?;
                            self.dream_query_vjp(il, ip, ctx.d_y_buf, ctx.d_x_buf, n_rows, pos0)?;
                            b.tsuki_elem_prep(ctx.d_x_buf, nq_sl, None, None, Some(sw_sl), n_rows, h, 1.0, 1, s)?;
                            b.tsuki_gemm_ab(ctx.d_tmp_proj, ctx.d_x_buf, ts.d_q.unwrap(), n_rows, h, ts.rank, 0.0, s)?;
                            b.tsuki_gemm_atb_add(ts.d_g.unwrap(), ctx.d_tmp_proj, ctx.d_tmp_proj, n_rows, ts.rank, ts.rank, s)?;
                            b.tsuki_gemm_atb_add(ts.d_r.unwrap(), ctx.d_tmp_proj, ctx.d_y_buf, n_rows, ts.rank, q_dim, s)?;
                        }
                    }
                }
            }
            if z_done[0] || z_done[1] || z_done[3] {
                let tap = self.dream_tap.as_mut().unwrap();
                if tap.relay_z.len() <= il {
                    tap.relay_z.resize(il + 1, [false; RELAY_Z]);
                }
                tap.relay_z[il][0] |= z_done[0];
                tap.relay_z[il][1] |= z_done[1];
                tap.relay_z[il][3] |= z_done[3];
            }
            return Ok(());
        }

        // Legacy CPU capture path (used by `probe-loop`)
        let Some(slot) = slot_opt else {
            return Ok(());
        };
        let s = self.tide.compute_stream;
        let nq_v = d2h_f32(&*self.backend, nq, lo * h * 4, n_rows * h, s)?;
        let att_v = d2h_f32(&*self.backend, attn_out, lo * q_dim * 4, n_rows * q_dim, s)?;
        let gate_v = d2h_f32(&*self.backend, gate_out, lo * q_dim * 4, n_rows * q_dim, s)?;

        let tap = self.dream_tap.as_mut().unwrap();
        let dst = &mut tap.out.layers[slot];
        dst.rows += n_rows;
        dst.nq.extend_from_slice(&nq_v);
        dst.attn_raw.extend_from_slice(&att_v);
        dst.gate_raw.extend_from_slice(&gate_v);
        Ok(())
    }

    pub(crate) fn dream_tap_capture_moe(
        &mut self,
        il: usize,
        ip: usize,
        moe_norm: DeviceBuf,
        route: DeviceBuf,
        moe_tmp: DeviceBuf,
        h: usize,
    ) -> Result<()> {
        let (lo, n_rows, seq_row_off, gpu_ptr, slot_opt, want_tmp) = {
            let Some(tap) = self.dream_tap.as_ref() else {
                return Ok(());
            };
            let Some(&slot) = tap.logical_to_slot.get(&il) else {
                return Ok(());
            };
            let Some((lo, hi)) = tap.chunk_overlap() else {
                return Ok(());
            };
            let seq_row_off = (tap.chunk_pos0 + lo) - tap.cfg.pos_start;
            let want_tmp = tap.cfg.capture_moe_tmp && il >= tap.cfg.moe_tmp_min_logical;
            (lo, hi - lo, seq_row_off, tap.gpu_stream, Some(slot), want_tmp)
        };

        // Fast Path: 100% On-GPU Streaming for Coda MoE Router (ZERO `moe_tmp` PCIe D2H!)
        if let Some(ptr) = gpu_ptr {
            let ctx = unsafe { &*ptr };
            let Some(ts) = ctx.phys_targets[ip].iter().find(|t| t.role == 2) else {
                return Ok(());
            };
            let s = self.tide.compute_stream;
            let b = &*self.backend;
            let mn_sl = moe_norm.slice(lo * h * 4, n_rows * h * 4);
            let sw_sl = ctx.d_row_sw.slice(seq_row_off * 4, n_rows * 4);
            let dh_sl = ctx.d_dh_coda.slice(seq_row_off * h * 4, n_rows * h * 4);

            let mut z_done = false;
            match ctx.op_for(ip >= self.cfg.loop_end_exclusive) {
                GpuStreamOp::RelayOnly => {}
                GpuStreamOp::Stage2BRelay => {
                    let rl = ctx.relay.as_ref().expect("Stage2BRelay needs a relay context");
                    b.tsuki_elem_prep(ctx.d_x_buf, mn_sl, None, None, Some(sw_sl), n_rows, h, 1.0, 1, s)?;
                    b.tsuki_gemm_ab(ctx.d_tmp_proj, ctx.d_x_buf, ts.d_q.unwrap(), n_rows, h, ts.rank, 0.0, s)?;
                    b.tsuki_gemm_atb_add(ts.d_g.unwrap(), ctx.d_tmp_proj, ctx.d_tmp_proj, n_rows, ts.rank, ts.rank, s)?;
                    b.vec_copy(rl.z(il, 2, n_rows, ts.rank), ctx.d_tmp_proj.slice(0, n_rows * ts.rank * 4), n_rows * ts.rank, s)?;
                    z_done = true;
                }
                GpuStreamOp::Phase0U0Sketch => {
                    let g_sl = ctx.d_g_rand.slice(seq_row_off * ts.k_sk * 4, n_rows * ts.k_sk * 4);
                    b.tsuki_gemm_atb_add(ts.d_sk.unwrap(), mn_sl, g_sl, n_rows, h, ts.k_sk, s)?;
                }
                GpuStreamOp::Stage1QSketch | GpuStreamOp::Stage1QSketchFused => {
                    let g_sl = ctx.d_g_rand.slice(seq_row_off * ts.k_sk * 4, n_rows * ts.k_sk * 4);
                    let row_sw_opt = if ctx.op == GpuStreamOp::Stage1QSketch {
                        Some(sw_sl)
                    } else {
                        None
                    };
                    b.tsuki_elem_prep(ctx.d_x_buf, mn_sl, None, None, row_sw_opt, n_rows, h, 1.0, 1, s)?;
                    b.tsuki_gemm_ab(ctx.d_tmp_proj, ctx.d_x_buf, ts.d_u0.unwrap(), n_rows, h, ts.r0, 0.0, s)?;
                    b.tsuki_gemm_abt_scale_add(ctx.d_x_buf, ctx.d_tmp_proj, ts.d_u0.unwrap(), n_rows, ts.r0, h, -1.0, 1.0, s)?;
                    b.tsuki_gemm_atb_add(ts.d_sk.unwrap(), ctx.d_x_buf, g_sl, n_rows, h, ts.k_sk, s)?;
                }
                GpuStreamOp::Stage2BWoodbury => {
                    let rt_sl = route.slice(lo * 16 * 4, n_rows * 16 * 4);
                    let tmp_sl = moe_tmp.slice(lo * 8 * h * 4, n_rows * 8 * h * 4);
                    let n_exp = ts.out_f;
                    // Compute dy_rt [n_rows, n_exp] directly on GPU from moe_tmp!
                    b.tsuki_moe_router_dy(ctx.d_y_buf, tmp_sl, rt_sl, dh_sl, ctx.d_sconv_m[ip], Some(sw_sl), n_rows, h, n_exp, s)?;
                    // x_rt = moe_norm * sw -> Z = x_rt @ Q -> G += Z^T Z, R += Z^T dy_rt
                    b.tsuki_elem_prep(ctx.d_x_buf, mn_sl, None, None, Some(sw_sl), n_rows, h, 1.0, 1, s)?;
                    b.tsuki_gemm_ab(ctx.d_tmp_proj, ctx.d_x_buf, ts.d_q.unwrap(), n_rows, h, ts.rank, 0.0, s)?;
                    b.tsuki_gemm_atb_add(ts.d_g.unwrap(), ctx.d_tmp_proj, ctx.d_tmp_proj, n_rows, ts.rank, ts.rank, s)?;
                    b.tsuki_gemm_atb_add(ts.d_r.unwrap(), ctx.d_tmp_proj, ctx.d_y_buf, n_rows, ts.rank, n_exp, s)?;
                }
            }
            if z_done {
                let tap = self.dream_tap.as_mut().unwrap();
                if tap.relay_z.len() <= il {
                    tap.relay_z.resize(il + 1, [false; RELAY_Z]);
                }
                tap.relay_z[il][2] = true;
            }
            return Ok(());
        }

        // Legacy CPU capture path
        let Some(slot) = slot_opt else {
            return Ok(());
        };
        let s = self.tide.compute_stream;
        let mn_v = d2h_f32(&*self.backend, moe_norm, lo * h * 4, n_rows * h, s)?;
        let rt_raw = d2h_u32(&*self.backend, route, lo * 16 * 4, n_rows * 16, s)?;
        let tmp_v = if want_tmp {
            Some(d2h_f32(&*self.backend, moe_tmp, lo * 8 * h * 4, n_rows * 8 * h, s)?)
        } else {
            None
        };

        let tap = self.dream_tap.as_mut().unwrap();
        let dst = &mut tap.out.layers[slot];
        dst.moe_norm.extend_from_slice(&mn_v);
        for r in 0..n_rows {
            for k in 0..8 {
                dst.route_ids.push(rt_raw[r * 16 + k]);
                dst.route_w.push(f32::from_bits(rt_raw[r * 16 + 8 + k]));
            }
        }
        if let Some(tv) = tmp_v {
            dst.moe_tmp.extend_from_slice(&tv);
        }
        Ok(())
    }

    /// On-GPU Phase 0 (`U0`) and Stage 1 (`Q`) sketching for Loop Core MLP controllers
    /// (`role == 3`: `controllers.mlp.down_weight`, `4`: `gain_weight`, `5`: `forget_weight`).
    /// Stage 2B `(G, R)` accumulation runs directly inside `dream_relay_run` with zero stash VRAM.
    pub(crate) fn dream_tap_capture_mlp_ctrl(
        &self,
        il: usize,
        ip: usize,
        ctrl_prep: DeviceBuf, // [m, 2*H]
        ctrl_gate: DeviceBuf, // [m, R]
        h: usize,
        r: usize,
    ) -> Result<()> {
        let (lo, n_rows, seq_row_off, gpu_ptr) = {
            let Some(tap) = self.dream_tap.as_ref() else {
                return Ok(());
            };
            if !tap.logical_to_slot.contains_key(&il) {
                return Ok(());
            }
            let Some((lo, hi)) = tap.chunk_overlap() else {
                return Ok(());
            };
            let seq_row_off = (tap.chunk_pos0 + lo) - tap.cfg.pos_start;
            (lo, hi - lo, seq_row_off, tap.gpu_stream)
        };
        let Some(ptr) = gpu_ptr else {
            return Ok(());
        };
        let ctx = unsafe { &*ptr };
        let targets = &ctx.phys_targets[ip];
        if !targets.iter().any(|t| matches!(t.role, 3..=5)) {
            return Ok(());
        }
        let s = self.tide.compute_stream;
        let b = &*self.backend;
        let prep_sl = ctrl_prep.slice(lo * (2 * h) * 4, n_rows * (2 * h) * 4);
        let gate_sl = ctrl_gate.slice(lo * r * 4, n_rows * r * 4);
        let sw_sl = ctx.d_row_sw.slice(seq_row_off * 4, n_rows * 4);

        let gpu_proj_null = |x_buf: DeviceBuf, u0: DeviceBuf, in_f: usize, r0: usize| -> Result<()> {
            if r0 == 0 {
                return Ok(());
            }
            b.tsuki_gemm_ab(ctx.d_tmp_proj, x_buf, u0, n_rows, in_f, r0, 0.0, s)?;
            b.tsuki_gemm_abt_scale_add(x_buf, ctx.d_tmp_proj, u0, n_rows, r0, in_f, -1.0, 1.0, s)
        };

        match ctx.op_for(ip >= self.cfg.loop_end_exclusive) {
            GpuStreamOp::Phase0U0Sketch => {
                for ts in targets {
                    if !matches!(ts.role, 3..=5) {
                        continue;
                    }
                    let g_sl = ctx.d_g_rand.slice(seq_row_off * ts.k_sk * 4, n_rows * ts.k_sk * 4);
                    let (x_in, in_f) = if ts.role == 3 {
                        (prep_sl, 2 * h)
                    } else {
                        (gate_sl, r)
                    };
                    b.tsuki_gemm_atb_add(ts.d_sk.unwrap(), x_in, g_sl, n_rows, in_f, ts.k_sk, s)?;
                }
            }
            GpuStreamOp::Stage1QSketch | GpuStreamOp::Stage1QSketchFused => {
                let row_sw_opt = if ctx.op == GpuStreamOp::Stage1QSketch {
                    Some(sw_sl)
                } else {
                    None
                };
                for ts in targets {
                    if !matches!(ts.role, 3..=5) {
                        continue;
                    }
                    let g_sl = ctx.d_g_rand.slice(seq_row_off * ts.k_sk * 4, n_rows * ts.k_sk * 4);
                    let (x_in, in_f) = if ts.role == 3 {
                        (prep_sl, 2 * h)
                    } else {
                        (gate_sl, r)
                    };
                    b.tsuki_elem_prep(ctx.d_x_buf, x_in, None, None, row_sw_opt, n_rows, in_f, 1.0, 1, s)?;
                    if let Some(u0) = ts.d_u0 {
                        gpu_proj_null(ctx.d_x_buf, u0, in_f, ts.r0)?;
                    }
                    b.tsuki_gemm_atb_add(ts.d_sk.unwrap(), ctx.d_x_buf, g_sl, n_rows, in_f, ts.k_sk, s)?;
                }
            }
            GpuStreamOp::Stage2BRelay | GpuStreamOp::Stage2BWoodbury | GpuStreamOp::RelayOnly => {}
        }
        Ok(())
    }

    pub(crate) fn dream_tap_capture_final(
        &mut self,
        blocks: DeviceBuf,
        cur: DeviceBuf,
        pre_norm: DeviceBuf,
        normed: DeviceBuf,
        nb: usize,
        m: usize,
        h: usize,
    ) -> Result<()> {
        let Some(tap) = self.dream_tap.as_mut() else {
            return Ok(());
        };
        let Some((lo, hi)) = tap.chunk_overlap() else {
            return Ok(());
        };
        let n_rows = hi - lo;
        let s = self.tide.compute_stream;

        let cur_v = d2h_f32(&*self.backend, cur, lo * h * 4, n_rows * h, s)?;
        let pre_v = d2h_f32(&*self.backend, pre_norm, lo * h * 4, n_rows * h, s)?;
        let nrm_v = d2h_f32(&*self.backend, normed, lo * h * 4, n_rows * h, s)?;

        let mut blk_slices = Vec::with_capacity(nb);
        for b_i in 0..nb {
            let off = (b_i * m + lo) * h * 4;
            blk_slices.push(d2h_f32(&*self.backend, blocks, off, n_rows * h, s)?);
        }

        tap.out.num_blocks = nb;
        tap.out.rows += n_rows;
        tap.out.final_cur.extend_from_slice(&cur_v);
        tap.out.final_pre_norm.extend_from_slice(&pre_v);
        tap.out.final_normed.extend_from_slice(&nrm_v);
        for r in 0..n_rows {
            for b_i in 0..nb {
                tap.out
                    .final_blocks
                    .extend_from_slice(&blk_slices[b_i][r * h..(r + 1) * h]);
            }
        }
        Ok(())
    }

    fn upload_f32_staged(&mut self, dst: DeviceBuf, src: &[f32]) -> Result<()> {
        if src.is_empty() {
            return Ok(());
        }
        let bytes = src.len() * 4;
        let need_alloc = match self.dream_pinned_stage {
            Some(p) => p.size_bytes < bytes,
            None => true,
        };
        if need_alloc {
            if let Some(old) = self.dream_pinned_stage.take() {
                let _ = self.backend.free_pinned(old);
            }
            // Round up slightly so the single reusable buffer never reallocates across chunks!
            let alloc_bytes = bytes.max(64 * 1024 * 1024);
            self.dream_pinned_stage = Some(self.backend.alloc_pinned(alloc_bytes)?);
        }
        let p = self.dream_pinned_stage.unwrap();
        let s = self.tide.compute_stream;
        unsafe {
            let sl = self.backend.pinned_as_mut_slice(p)?;
            let raw = std::slice::from_raw_parts(src.as_ptr() as *const u8, bytes);
            sl[..bytes].copy_from_slice(raw);
        }
        self.backend.memcpy_h2d_async(dst, 0, p, 0, bytes, s)?;
        self.backend.sync_stream(s)
    }

    /// If resuming from a saved `L17` boundary snapshot, uploads `cur` and `blocks` for the current chunk
    /// using the single reusable pinned buffer (zero WDDM alloc/free storm!) so `prefill_rows` skips
    /// ALL 42 upstream Prelude + 3-pass Loop Core layers!
    pub(crate) fn dream_tap_try_resume_coda(
        &mut self,
        cur: DeviceBuf,
        blocks: DeviceBuf,
        m: usize,
        h: usize,
    ) -> Result<Option<usize>> {
        let ptr_and_idx = {
            let Some(tap) = self.dream_tap.as_mut() else {
                return Ok(None);
            };
            let Some(ptr) = tap.resume_coda else {
                return Ok(None);
            };
            let idx = tap.resume_chunk_idx;
            tap.resume_chunk_idx += 1;
            (ptr, idx)
        };
        let snap = unsafe { &*ptr_and_idx.0 };
        let ch = &snap.chunks[ptr_and_idx.1];
        debug_assert_eq!(ch.m, m);
        self.upload_f32_staged(cur, &ch.cur)?;
        if ch.nb > 0 {
            self.upload_f32_staged(blocks, &ch.blocks)?;
        }
        let _ = h;
        Ok(Some(ch.nb))
    }

    /// Saves `cur` and `blocks[0..nb]` right after `L17` (before Coda `L18..L23`) if requested.
    pub(crate) fn dream_tap_maybe_save_coda_boundary(
        &mut self,
        cur: DeviceBuf,
        blocks: DeviceBuf,
        nb: usize,
        m: usize,
        h: usize,
    ) -> Result<()> {
        let want = self.dream_tap.as_ref().is_some_and(|t| t.save_coda_boundary);
        if !want {
            return Ok(());
        }
        let s = self.tide.compute_stream;
        let cur_v = d2h_f32(&*self.backend, cur, 0, m * h, s)?;
        let blk_v = if nb > 0 {
            d2h_f32(&*self.backend, blocks, 0, nb * m * h, s)?
        } else {
            Vec::new()
        };
        let tap = self.dream_tap.as_mut().unwrap();
        let snap = tap
            .out
            .coda_boundary
            .get_or_insert_with(CodaBoundarySnapshot::default);
        snap.chunks.push(CodaBoundaryChunk {
            nb,
            m,
            cur: cur_v,
            blocks: blk_v,
        });
        Ok(())
    }

    /// Runs a full sequence prefill while capturing decision-row activations.
    pub fn prefill_with_dream_tap(
        &mut self,
        tokens: &[u32],
        cfg: DreamTapConfig,
    ) -> Result<DreamTapCapture>
    where
        B: 'static,
    {
        self.prefill_with_dream_tap_inner(tokens, cfg, None, false, None)
    }

    /// Runs a full sequence prefill with 100% On-GPU Streaming (zero activation D2H!).
    pub fn prefill_with_gpu_stream(
        &mut self,
        tokens: &[u32],
        cfg: DreamTapConfig,
        stream_ctx: &GpuStreamContext,
    ) -> Result<DreamTapCapture>
    where
        B: 'static,
    {
        self.prefill_with_dream_tap_inner(tokens, cfg, Some(stream_ctx as *const GpuStreamContext), false, None)
    }

    /// Runs a full sequence prefill with On-GPU Streaming AND captures the `L17` boundary snapshot!
    pub fn prefill_with_gpu_stream_and_boundary(
        &mut self,
        tokens: &[u32],
        cfg: DreamTapConfig,
        stream_ctx: &GpuStreamContext,
        save_boundary: bool,
    ) -> Result<DreamTapCapture>
    where
        B: 'static,
    {
        self.prefill_with_dream_tap_inner(
            tokens,
            cfg,
            Some(stream_ctx as *const GpuStreamContext),
            save_boundary,
            None,
        )
    }

    /// Resumes directly from a saved `L17` boundary snapshot, executing ONLY Coda `L18..L23` (6 layers = 8x faster!).
    pub fn prefill_from_coda_boundary(
        &mut self,
        tokens: &[u32],
        cfg: DreamTapConfig,
        boundary: &CodaBoundarySnapshot,
    ) -> Result<DreamTapCapture>
    where
        B: 'static,
    {
        self.prefill_with_dream_tap_inner(
            tokens,
            cfg,
            None,
            false,
            Some(boundary as *const CodaBoundarySnapshot),
        )
    }

    /// Resumes from a saved `L17` boundary snapshot WITH 100% On-GPU Streaming (8x faster Stage 2B for Coda!).
    pub fn prefill_from_coda_boundary_with_gpu_stream(
        &mut self,
        tokens: &[u32],
        cfg: DreamTapConfig,
        stream_ctx: &GpuStreamContext,
        boundary: &CodaBoundarySnapshot,
    ) -> Result<DreamTapCapture>
    where
        B: 'static,
    {
        self.prefill_with_dream_tap_inner(
            tokens,
            cfg,
            Some(stream_ctx as *const GpuStreamContext),
            false,
            Some(boundary as *const CodaBoundarySnapshot),
        )
    }

    fn prefill_with_dream_tap_inner(
        &mut self,
        tokens: &[u32],
        cfg: DreamTapConfig,
        gpu_stream: Option<*const GpuStreamContext>,
        save_coda_boundary: bool,
        resume_coda: Option<*const CodaBoundarySnapshot>,
    ) -> Result<DreamTapCapture>
    where
        B: 'static,
    {
        self.reset_sequence()?;
        if self.dream_route_rec_on {
            self.dream_route_rec = Some(RouteTrace::new(self.layer_states.len(), tokens.len()));
        }
        self.dream_tap = Some(DreamTapState::new(
            cfg,
            self.cfg.num_physical_layers,
            self.cfg.loop_start_layer,
            self.cfg.loop_end_exclusive,
            self.cfg.loop_passes,
            gpu_stream,
            save_coda_boundary,
            resume_coda,
        ));
        let res = self.prefill(tokens, 0, true);
        let _ = self.dream_tap_exit_loop();
        let state = self.dream_tap.take().unwrap();
        res?;
        Ok(state.out)
    }

    pub fn alloc_unembed_scratch(&self, chunk: usize) -> Result<UnembedGpuScratch> {
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.unpadded_vocab_size;
        let b = &*self.backend;
        Ok(UnembedGpuScratch {
            chunk,
            d_in: b.alloc_device(chunk * h * 4)?,
            d_logits: b.alloc_device(chunk * vocab * 4)?,
            d_tgts: b.alloc_device(chunk * 4)?,
            d_logp: b.alloc_device(chunk * 4)?,
            d_ent: b.alloc_device(chunk * 4)?,
            d_top_i: b.alloc_device(chunk * 64 * 4)?,
            d_top_p: b.alloc_device(chunk * 64 * 4)?,
            d_top_l: b.alloc_device(chunk * 64 * 4)?,
            p_in: b.alloc_pinned(chunk * h * 4)?,
            p_tgts: b.alloc_pinned(chunk * 4)?,
        })
    }

    pub fn free_unembed_scratch(&self, sc: UnembedGpuScratch) {
        let b = &*self.backend;
        let _ = b.free_pinned(sc.p_tgts);
        let _ = b.free_pinned(sc.p_in);
        let _ = b.free_device(sc.d_top_l);
        let _ = b.free_device(sc.d_top_p);
        let _ = b.free_device(sc.d_top_i);
        let _ = b.free_device(sc.d_ent);
        let _ = b.free_device(sc.d_logp);
        let _ = b.free_device(sc.d_tgts);
        let _ = b.free_device(sc.d_logits);
        let _ = b.free_device(sc.d_in);
    }

    /// **On-GPU Unembed + Softcap + LogP + Entropy + Optional Top-64** using reusable scratch (ZERO WDDM allocs!).
    pub fn unembed_logp_ent_top64_with_scratch(
        &mut self,
        sc: &UnembedGpuScratch,
        h_normed: &[f32],
        targets: &[u32],
        need_top64: bool,
    ) -> Result<GpuLogpOut> {
        let rows = targets.len();
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.unpadded_vocab_size;
        let s = self.tide.compute_stream;
        let b = self.backend.clone();

        let mut all_logp = Vec::with_capacity(rows);
        let mut all_ent = Vec::with_capacity(rows);
        let mut all_top_i = if need_top64 { Vec::with_capacity(rows * 64) } else { Vec::new() };
        let mut all_top_p = if need_top64 { Vec::with_capacity(rows * 64) } else { Vec::new() };
        let mut all_top_l = if need_top64 { Vec::with_capacity(rows * 64) } else { Vec::new() };

        let mut off = 0usize;
        while off < rows {
            let c = (rows - off).min(sc.chunk);
            let in_sl = &h_normed[off * h..(off + c) * h];
            let tgt_sl = &targets[off..off + c];
            unsafe {
                let dst = b.pinned_as_mut_slice(sc.p_in)?;
                let src = std::slice::from_raw_parts(in_sl.as_ptr() as *const u8, in_sl.len() * 4);
                dst[..src.len()].copy_from_slice(src);
                let tdst = b.pinned_as_mut_slice(sc.p_tgts)?;
                let tsrc = std::slice::from_raw_parts(tgt_sl.as_ptr() as *const u8, tgt_sl.len() * 4);
                tdst[..tsrc.len()].copy_from_slice(tsrc);
            }
            b.memcpy_h2d_async(sc.d_in, 0, sc.p_in, 0, c * h * 4, s)?;
            b.memcpy_h2d_async(sc.d_tgts, 0, sc.p_tgts, 0, c * 4, s)?;
            self.dense
                .unembed_fp8
                .gemm_rows_decode(&*b, sc.d_logits, sc.d_in, c, vocab, s)?;
            if self.cfg.final_logit_softcapping > 0.0 {
                b.final_logit_softcap(sc.d_logits, c * vocab, self.cfg.final_logit_softcapping, s)?;
            }
            b.tsuki_logits_logp_ent_top64(
                sc.d_logits,
                sc.d_tgts,
                sc.d_logp,
                Some(sc.d_ent),
                need_top64.then_some(sc.d_top_i),
                need_top64.then_some(sc.d_top_p),
                need_top64.then_some(sc.d_top_l),
                c,
                vocab,
                need_top64,
                s,
            )?;
            all_logp.extend_from_slice(&d2h_f32(&*b, sc.d_logp, 0, c, s)?);
            all_ent.extend_from_slice(&d2h_f32(&*b, sc.d_ent, 0, c, s)?);
            if need_top64 {
                all_top_i.extend_from_slice(&d2h_u32(&*b, sc.d_top_i, 0, c * 64, s)?);
                all_top_p.extend_from_slice(&d2h_f32(&*b, sc.d_top_p, 0, c * 64, s)?);
                all_top_l.extend_from_slice(&d2h_f32(&*b, sc.d_top_l, 0, c * 64, s)?);
            }
            off += c;
        }

        Ok(GpuLogpOut {
            logps: all_logp,
            entropies: all_ent,
            top_ids: all_top_i,
            top_probs: all_top_p,
            top_logits: all_top_l,
        })
    }

    /// **On-GPU Unembed + Softcap + LogP + Entropy + Optional Top-64**!
    /// Eliminates 1.2 GB/seq logits PCIe D2H and CPU 201K-vocab softmax completely!
    pub fn unembed_logp_ent_top64(
        &mut self,
        h_normed: &[f32],
        targets: &[u32],
        need_top64: bool,
    ) -> Result<GpuLogpOut> {
        let rows = targets.len();
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.unpadded_vocab_size;
        let chunk = 64usize.min(rows.max(1));
        let s = self.tide.compute_stream;
        let b = self.backend.clone();

        let d_in = b.alloc_device(chunk * h * 4)?;
        let d_logits = b.alloc_device(chunk * vocab * 4)?;
        let d_tgts = b.alloc_device(chunk * 4)?;
        let d_logp = b.alloc_device(chunk * 4)?;
        let d_ent = b.alloc_device(chunk * 4)?;
        let d_top_i = if need_top64 { Some(b.alloc_device(chunk * 64 * 4)?) } else { None };
        let d_top_p = if need_top64 { Some(b.alloc_device(chunk * 64 * 4)?) } else { None };
        let d_top_l = if need_top64 { Some(b.alloc_device(chunk * 64 * 4)?) } else { None };
        let p_in = b.alloc_pinned(chunk * h * 4)?;
        let p_tgts = b.alloc_pinned(chunk * 4)?;

        let mut all_logp = Vec::with_capacity(rows);
        let mut all_ent = Vec::with_capacity(rows);
        let mut all_top_i = if need_top64 { Vec::with_capacity(rows * 64) } else { Vec::new() };
        let mut all_top_p = if need_top64 { Vec::with_capacity(rows * 64) } else { Vec::new() };
        let mut all_top_l = if need_top64 { Vec::with_capacity(rows * 64) } else { Vec::new() };

        let run_res = (|| -> Result<()> {
            let mut off = 0usize;
            while off < rows {
                let c = (rows - off).min(chunk);
                let in_sl = &h_normed[off * h..(off + c) * h];
                let tgt_sl = &targets[off..off + c];
                unsafe {
                    let dst = b.pinned_as_mut_slice(p_in)?;
                    let src = std::slice::from_raw_parts(in_sl.as_ptr() as *const u8, in_sl.len() * 4);
                    dst[..src.len()].copy_from_slice(src);
                    let tdst = b.pinned_as_mut_slice(p_tgts)?;
                    let tsrc = std::slice::from_raw_parts(tgt_sl.as_ptr() as *const u8, tgt_sl.len() * 4);
                    tdst[..tsrc.len()].copy_from_slice(tsrc);
                }
                b.memcpy_h2d_async(d_in, 0, p_in, 0, c * h * 4, s)?;
                b.memcpy_h2d_async(d_tgts, 0, p_tgts, 0, c * 4, s)?;
                self.dense
                    .unembed_fp8
                    .gemm_rows_decode(&*b, d_logits, d_in, c, vocab, s)?;
                if self.cfg.final_logit_softcapping > 0.0 {
                    b.final_logit_softcap(d_logits, c * vocab, self.cfg.final_logit_softcapping, s)?;
                }
                b.tsuki_logits_logp_ent_top64(
                    d_logits,
                    d_tgts,
                    d_logp,
                    Some(d_ent),
                    d_top_i,
                    d_top_p,
                    d_top_l,
                    c,
                    vocab,
                    need_top64,
                    s,
                )?;
                all_logp.extend_from_slice(&d2h_f32(&*b, d_logp, 0, c, s)?);
                all_ent.extend_from_slice(&d2h_f32(&*b, d_ent, 0, c, s)?);
                if need_top64 {
                    all_top_i.extend_from_slice(&d2h_u32(&*b, d_top_i.unwrap(), 0, c * 64, s)?);
                    all_top_p.extend_from_slice(&d2h_f32(&*b, d_top_p.unwrap(), 0, c * 64, s)?);
                    all_top_l.extend_from_slice(&d2h_f32(&*b, d_top_l.unwrap(), 0, c * 64, s)?);
                }
                off += c;
            }
            Ok(())
        })();

        let _ = b.free_pinned(p_tgts);
        let _ = b.free_pinned(p_in);
        if let Some(buf) = d_top_l { let _ = b.free_device(buf); }
        if let Some(buf) = d_top_p { let _ = b.free_device(buf); }
        if let Some(buf) = d_top_i { let _ = b.free_device(buf); }
        let _ = b.free_device(d_ent);
        let _ = b.free_device(d_logp);
        let _ = b.free_device(d_tgts);
        let _ = b.free_device(d_logits);
        let _ = b.free_device(d_in);
        run_res?;

        Ok(GpuLogpOut {
            logps: all_logp,
            entropies: all_ent,
            top_ids: all_top_i,
            top_probs: all_top_p,
            top_logits: all_top_l,
        })
    }

    /// Legacy host-logits unembed (kept for compatibility with `probe_loop`).
    pub fn unembed_rows_softcap(&mut self, h_normed: &[f32], rows: usize) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.unpadded_vocab_size;
        let chunk = 64usize.min(rows.max(1));
        let s = self.tide.compute_stream;
        let b = self.backend.clone();

        let d_in = b.alloc_device(chunk * h * 4)?;
        let d_out = b.alloc_device(chunk * vocab * 4)?;
        let p_in = b.alloc_pinned(chunk * h * 4)?;
        let mut raw_out = vec![0u8; chunk * vocab * 4];
        let mut all_logits = vec![0.0f32; rows * vocab];

        let run_res = (|| -> Result<()> {
            let mut off = 0usize;
            while off < rows {
                let c = (rows - off).min(chunk);
                let in_slice = &h_normed[off * h..(off + c) * h];
                let in_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(in_slice.as_ptr() as *const u8, in_slice.len() * 4)
                };
                unsafe {
                    let dst = b.pinned_as_mut_slice(p_in)?;
                    dst[..in_bytes.len()].copy_from_slice(in_bytes);
                }
                b.memcpy_h2d_async(d_in, 0, p_in, 0, in_bytes.len(), s)?;
                self.dense
                    .unembed_fp8
                    .gemm_rows_decode(&*b, d_out, d_in, c, vocab, s)?;
                if self.cfg.final_logit_softcapping > 0.0 {
                    b.final_logit_softcap(d_out, c * vocab, self.cfg.final_logit_softcapping, s)?;
                }
                let out_bytes = c * vocab * 4;
                b.memcpy_d2h_sync(&mut raw_out[..out_bytes], d_out.slice(0, out_bytes), 0, s)?;
                let dst = &mut all_logits[off * vocab..(off + c) * vocab];
                for (i, ch) in raw_out[..out_bytes].chunks_exact(4).enumerate() {
                    dst[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                }
                off += c;
            }
            Ok(())
        })();

        let _ = b.free_pinned(p_in);
        let _ = b.free_device(d_out);
        let _ = b.free_device(d_in);
        run_res?;
        Ok(all_logits)
    }

    /// Updates `wo`, `gate_attn`, and/or `router_weight` of physical layer `ip` in-place on GPU.
    pub fn patch_layer_weights(
        &mut self,
        ip: usize,
        wo_bf16: Option<&[u8]>,
        gate_bf16: Option<&[u8]>,
        router_f32: Option<&[f32]>,
    ) -> Result<()> {
        let s = self.tide.compute_stream;
        let b = self.backend.clone();

        let upload_bytes_into = |dst: DeviceBuf, bytes: &[u8]| -> Result<()> {
            let p = b.alloc_pinned(bytes.len().max(4))?;
            let r = (|| -> Result<()> {
                unsafe {
                    let sl = b.pinned_as_mut_slice(p)?;
                    sl[..bytes.len()].copy_from_slice(bytes);
                }
                b.memcpy_h2d_async(dst, 0, p, 0, bytes.len(), s)?;
                b.sync_stream(s)
            })();
            let _ = b.free_pinned(p);
            r
        };

        let layer = &self.dense.layers[ip];
        if let Some(raw) = wo_bf16 {
            if layer.wo.is_bf16 {
                upload_bytes_into(layer.wo.data, raw)?;
            } else {
                let (fp8, scales) =
                    quantize_bf16_bytes_to_fp8_rows(raw, layer.wo.n_rows, layer.wo.k_cols);
                upload_bytes_into(layer.wo.data, &fp8)?;
                let sb: &[u8] = unsafe {
                    std::slice::from_raw_parts(scales.as_ptr() as *const u8, scales.len() * 4)
                };
                upload_bytes_into(layer.wo.row_scales, sb)?;
            }
        }
        if let Some(raw) = gate_bf16 {
            if layer.gate_attn.is_bf16 {
                upload_bytes_into(layer.gate_attn.data, raw)?;
            } else {
                let (fp8, scales) = quantize_bf16_bytes_to_fp8_rows(
                    raw,
                    layer.gate_attn.n_rows,
                    layer.gate_attn.k_cols,
                );
                upload_bytes_into(layer.gate_attn.data, &fp8)?;
                let sb: &[u8] = unsafe {
                    std::slice::from_raw_parts(scales.as_ptr() as *const u8, scales.len() * 4)
                };
                upload_bytes_into(layer.gate_attn.row_scales, sb)?;
            }
        }
        if let Some(rf) = router_f32 {
            let rb: &[u8] =
                unsafe { std::slice::from_raw_parts(rf.as_ptr() as *const u8, rf.len() * 4) };
            upload_bytes_into(layer.router_weight, rb)?;
        }
        Ok(())
    }

    /// Updates `attn.wq_du` of physical layer `ip` in-place on GPU.
    pub fn patch_layer_query_weights(&mut self, ip: usize, wq_bf16: &[u8]) -> Result<()> {
        let s = self.tide.compute_stream;
        let b = self.backend.clone();
        let upload = |dst: DeviceBuf, bytes: &[u8]| -> Result<()> {
            let p = b.alloc_pinned(bytes.len().max(4))?;
            let r = (|| -> Result<()> {
                unsafe { b.pinned_as_mut_slice(p)?[..bytes.len()].copy_from_slice(bytes) };
                b.memcpy_h2d_async(dst, 0, p, 0, bytes.len(), s)?;
                b.sync_stream(s)
            })();
            let _ = b.free_pinned(p);
            r
        };
        let wq = &self.dense.layers[ip].wq;
        if wq.is_bf16 {
            return upload(wq.data, wq_bf16);
        }
        let (fp8, scales) = quantize_bf16_bytes_to_fp8_rows(wq_bf16, wq.n_rows, wq.k_cols);
        upload(wq.data, &fp8)?;
        let sb: &[u8] = unsafe { std::slice::from_raw_parts(scales.as_ptr() as *const u8, scales.len() * 4) };
        upload(wq.row_scales, sb)
    }

    /// Updates `controllers.mlp.{down,gain,forget}` of Loop Core physical layer `ip` in-place on GPU.
    pub fn patch_layer_ctrl_mlp_weights(
        &mut self,
        ip: usize,
        down_bf16: Option<&[u8]>,
        gain_bf16: Option<&[u8]>,
        forget_bf16: Option<&[u8]>,
    ) -> Result<()> {
        let Some(ref ctrls) = self.dense.layers[ip].controllers else {
            return Ok(());
        };
        let ctrl = &ctrls[3];
        let s = self.tide.compute_stream;
        let b = self.backend.clone();

        let upload_mat = |mat: &crate::weights::Fp8MatrixGpu, raw: &[u8]| -> Result<()> {
            let upload_bytes_into = |dst: DeviceBuf, bytes: &[u8]| -> Result<()> {
                let p = b.alloc_pinned(bytes.len().max(4))?;
                let r = (|| -> Result<()> {
                    unsafe {
                        let sl = b.pinned_as_mut_slice(p)?;
                        sl[..bytes.len()].copy_from_slice(bytes);
                    }
                    b.memcpy_h2d_async(dst, 0, p, 0, bytes.len(), s)?;
                    b.sync_stream(s)
                })();
                let _ = b.free_pinned(p);
                r
            };
            if mat.is_bf16 {
                upload_bytes_into(mat.data, raw)
            } else {
                let (fp8, scales) = quantize_bf16_bytes_to_fp8_rows(raw, mat.n_rows, mat.k_cols);
                upload_bytes_into(mat.data, &fp8)?;
                let sb: &[u8] = unsafe {
                    std::slice::from_raw_parts(scales.as_ptr() as *const u8, scales.len() * 4)
                };
                upload_bytes_into(mat.row_scales, sb)
            }
        };

        if let Some(raw) = down_bf16 {
            upload_mat(&ctrl.down, raw)?;
        }
        if let Some(raw) = gain_bf16 {
            upload_mat(&ctrl.gain, raw)?;
        }
        if let Some(raw) = forget_bf16 {
            upload_mat(&ctrl.forget, raw)?;
        }
        Ok(())
    }

    /// Hot-reloads all Inkling-2-Mini Tsuki target projections (`wo_ud`, `gate_attn`, and `mlp.gate`
    /// router across all 24 physical layers) directly in-place on GPU from the base checkpoint plus
    /// an optional LoRA overlay (`None` / `"none"` restores clean base weights).
    /// Zero VRAM reallocation, zero MoE expert cache eviction, flushes all lane KV states.
    pub fn reload_overlay(
        &mut self,
        model_dir: &Path,
        overlay_spec: Option<&str>,
    ) -> Result<Inkling2OverlayReloadReport> {
        let t0 = Instant::now();
        let sf_path = model_dir.join("model-00001-of-00001.safetensors");
        let hdr = inspect_safetensors_header(&sf_path)?;
        let data_base = 8u64 + hdr.header_len;
        let mut file = File::open(&sf_path)?;
        let overlay = DenseOverlay::from_spec(overlay_spec)?;

        let s = self.tide.compute_stream;
        let b = self.backend.clone();
        let staging = b.alloc_pinned(32 * 1024 * 1024)?;

        let mut applied = 0usize;
        let mut reloaded_targets = 0usize;

        let upload_res = (|| -> Result<()> {
            let upload_bytes_into = |dst: DeviceBuf, bytes: &[u8]| -> Result<()> {
                let chunk_cap = staging.size_bytes;
                let mut off = 0usize;
                while off < bytes.len() {
                    let take = (bytes.len() - off).min(chunk_cap);
                    unsafe {
                        let sl = b.pinned_as_mut_slice(staging)?;
                        sl[..take].copy_from_slice(&bytes[off..off + take]);
                    }
                    b.memcpy_h2d_async(dst, off, staging, 0, take, s)?;
                    b.sync_stream(s)?;
                    off += take;
                }
                Ok(())
            };

            for ip in 0..self.dense.layers.len() {
                let layer = &self.dense.layers[ip];

                // 1. `attn.wo_ud.weight`
                let wo_key = format!("model.llm.layers.{ip}.attn.wo_ud.weight");
                let mut wo_raw = read_raw_bytes(&mut file, &hdr, data_base, &wo_key)?;
                if let Some(ref ov) = overlay {
                    if ov.apply_bf16(&wo_key, &mut wo_raw, layer.wo.n_rows, layer.wo.k_cols) {
                        applied += 1;
                    }
                }
                if layer.wo.is_bf16 {
                    upload_bytes_into(layer.wo.data, &wo_raw)?;
                } else {
                    let (fp8, scales) =
                        quantize_bf16_bytes_to_fp8_rows(&wo_raw, layer.wo.n_rows, layer.wo.k_cols);
                    upload_bytes_into(layer.wo.data, &fp8)?;
                    let sb: &[u8] = unsafe {
                        std::slice::from_raw_parts(scales.as_ptr() as *const u8, scales.len() * 4)
                    };
                    upload_bytes_into(layer.wo.row_scales, sb)?;
                }
                reloaded_targets += 1;

                // 2. `attn.gate_attn.weight`
                let ga_key = format!("model.llm.layers.{ip}.attn.gate_attn.weight");
                let mut ga_raw = read_raw_bytes(&mut file, &hdr, data_base, &ga_key)?;
                if let Some(ref ov) = overlay {
                    if ov.apply_bf16(
                        &ga_key,
                        &mut ga_raw,
                        layer.gate_attn.n_rows,
                        layer.gate_attn.k_cols,
                    ) {
                        applied += 1;
                    }
                }
                if layer.gate_attn.is_bf16 {
                    upload_bytes_into(layer.gate_attn.data, &ga_raw)?;
                } else {
                    let (fp8, scales) = quantize_bf16_bytes_to_fp8_rows(
                        &ga_raw,
                        layer.gate_attn.n_rows,
                        layer.gate_attn.k_cols,
                    );
                    upload_bytes_into(layer.gate_attn.data, &fp8)?;
                    let sb: &[u8] = unsafe {
                        std::slice::from_raw_parts(scales.as_ptr() as *const u8, scales.len() * 4)
                    };
                    upload_bytes_into(layer.gate_attn.row_scales, sb)?;
                }
                reloaded_targets += 1;

                // 2b. `attn.wq_du.weight` (`tsuki dream --attn-query-targets`)
                let wq_key = format!("model.llm.layers.{ip}.attn.wq_du.weight");
                let mut wq_raw = read_raw_bytes(&mut file, &hdr, data_base, &wq_key)?;
                if let Some(ref ov) = overlay {
                    if ov.apply_bf16(&wq_key, &mut wq_raw, layer.wq.n_rows, layer.wq.k_cols) {
                        applied += 1;
                    }
                }
                if layer.wq.is_bf16 {
                    upload_bytes_into(layer.wq.data, &wq_raw)?;
                } else {
                    let (fp8, scales) =
                        quantize_bf16_bytes_to_fp8_rows(&wq_raw, layer.wq.n_rows, layer.wq.k_cols);
                    upload_bytes_into(layer.wq.data, &fp8)?;
                    let sb: &[u8] = unsafe {
                        std::slice::from_raw_parts(scales.as_ptr() as *const u8, scales.len() * 4)
                    };
                    upload_bytes_into(layer.wq.row_scales, sb)?;
                }
                reloaded_targets += 1;

                // 3. `mlp.gate.weight` (F32 router weight)
                let rt_key = format!("model.llm.layers.{ip}.mlp.gate.weight");
                let mut rt_f32 = read_f32_vec(&mut file, &hdr, data_base, &rt_key)?;
                if let Some(ref ov) = overlay {
                    if ov.apply_f32(&rt_key, &mut rt_f32) {
                        applied += 1;
                    }
                }
                let rb: &[u8] = unsafe {
                    std::slice::from_raw_parts(rt_f32.as_ptr() as *const u8, rt_f32.len() * 4)
                };
                upload_bytes_into(layer.router_weight, rb)?;
                reloaded_targets += 1;

                // 4. Loop Core `controllers.mlp.{down,gain,forget}_weight` (physical layers 6..17)
                if let Some(ref ctrls) = layer.controllers {
                    let ctrl = &ctrls[3];
                    for (suffix, mat) in [
                        ("down_weight", &ctrl.down),
                        ("gain_weight", &ctrl.gain),
                        ("forget_weight", &ctrl.forget),
                    ] {
                        let key = format!("model.llm.layers.{ip}.controllers.mlp.{suffix}");
                        let mut raw = read_raw_bytes(&mut file, &hdr, data_base, &key)?;
                        if let Some(ref ov) = overlay {
                            if ov.apply_bf16(&key, &mut raw, mat.n_rows, mat.k_cols) {
                                applied += 1;
                            }
                        }
                        if mat.is_bf16 {
                            upload_bytes_into(mat.data, &raw)?;
                        } else {
                            let (fp8, scales) =
                                quantize_bf16_bytes_to_fp8_rows(&raw, mat.n_rows, mat.k_cols);
                            upload_bytes_into(mat.data, &fp8)?;
                            let sb: &[u8] = unsafe {
                                std::slice::from_raw_parts(
                                    scales.as_ptr() as *const u8,
                                    scales.len() * 4,
                                )
                            };
                            upload_bytes_into(mat.row_scales, sb)?;
                        }
                        reloaded_targets += 1;
                    }
                }
            }
            Ok(())
        })();

        let _ = b.free_pinned(staging);
        upload_res?;

        // Flush every lane's live KV state so no stale pre-reload activations remain.
        let prev_lane = self.active_lane();
        for l in 0..self.num_lanes() {
            self.select_lane(l);
            self.reset_sequence()?;
        }
        self.select_lane(prev_lane);

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (overlay_path, total_keys) = match &overlay {
            Some(ov) => (Some(ov.path.display().to_string()), ov.len()),
            None => (None, 0),
        };
        if let Some(ref p) = overlay_path {
            eprintln!(
                "[inkling2-overlay] Hot-reloaded {applied}/{total_keys} LoRA deltas ({reloaded_targets} dense targets) from {p} in {elapsed_ms:.0} ms"
            );
        } else {
            eprintln!(
                "[inkling2-overlay] Hot-reloaded clean base weights ({reloaded_targets} dense targets, overlay cleared) in {elapsed_ms:.0} ms"
            );
        }

        Ok(Inkling2OverlayReloadReport {
            overlay_path,
            applied,
            total_keys,
            reloaded_targets,
            elapsed_ms,
        })
    }
}

/// Summary returned by [`Inkling2Engine::reload_overlay`].
#[derive(Debug, Clone)]
pub struct Inkling2OverlayReloadReport {
    pub overlay_path: Option<String>,
    pub applied: usize,
    pub total_keys: usize,
    pub reloaded_targets: usize,
    pub elapsed_ms: f64,
}
