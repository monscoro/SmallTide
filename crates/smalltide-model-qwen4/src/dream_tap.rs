//! Pure-GPU Streaming Dreaming & Method-B Full-40L Token-Local VJP hooks for Qwen4-35B-A3B.
//!
//! Zero overhead during normal serving (`hooks: None`).
//! Zero new CUDA kernels required — reuses SmallTide's existing `ComputeBackend` (`tsuki_*`,
//! `gemm_bf16_rows`, `qwen4_*`, `moe_vjp_*`) ops for O(1)-VRAM continual RL & OPSD!
//!
//! Targets across all 40 layers (80 symmetric BF16/FP8 dense targets, zero Coda bias):
//!   - Role 0 (`AttnOut`): `linear_attn.out_proj.weight` (GDN) or `self_attn.o_proj.weight` (QSA) `[2048, 4096]`
//!   - Role 1 (`SharedDown`): `mlp.shared_expert.down_proj.weight` `[2048, 512]`

use crate::config::Qwen4LayerKind;
use crate::engine::Qwen4Engine;
use crate::forward::qwen4_forward_rows_inner;
use crate::weights::Qwen4LinearWeight;
use smalltide_core::backend::GroupedMoeParams;
use smalltide_core::{ComputeBackend, DeviceBuf, PinnedBuf, Result, SmallTideError, Stream};

pub const QWEN4_ROLE_ATTN_OUT: u8 = 0;
pub const QWEN4_ROLE_SHARED_DOWN: u8 = 1;

pub fn upload_f32_pinned<B: ComputeBackend>(
    b: &B,
    pin: PinnedBuf,
    dst: DeviceBuf,
    data: &[f32],
    stream: Stream,
) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    if bytes.len() <= pin.size_bytes {
        unsafe {
            b.pinned_as_mut_slice(pin)?[..bytes.len()].copy_from_slice(bytes);
        }
        b.memcpy_h2d_async(dst, 0, pin, 0, bytes.len(), stream)?;
        b.sync_stream(stream)
    } else {
        upload_f32(b, dst, data, stream)
    }
}

pub fn upload_u32_pinned<B: ComputeBackend>(
    b: &B,
    pin: PinnedBuf,
    dst: DeviceBuf,
    data: &[u32],
    stream: Stream,
) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    if bytes.len() <= pin.size_bytes {
        unsafe {
            b.pinned_as_mut_slice(pin)?[..bytes.len()].copy_from_slice(bytes);
        }
        b.memcpy_h2d_async(dst, 0, pin, 0, bytes.len(), stream)?;
        b.sync_stream(stream)
    } else {
        upload_u32(b, dst, data, stream)
    }
}

pub fn upload_f32<B: ComputeBackend>(b: &B, dst: DeviceBuf, data: &[f32], stream: Stream) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    let pin = b.alloc_pinned(bytes.len())?;
    unsafe {
        b.pinned_as_mut_slice(pin)?[..bytes.len()].copy_from_slice(bytes);
    }
    let res = b.memcpy_h2d_async(dst, 0, pin, 0, bytes.len(), stream).and_then(|_| b.sync_stream(stream));
    let _ = b.free_pinned(pin);
    res
}

pub fn alloc_upload_f32<B: ComputeBackend>(b: &B, data: &[f32], stream: Stream) -> Result<DeviceBuf> {
    let bytes = (data.len() * 4).max(16);
    let buf = b.alloc_device(bytes)?;
    if !data.is_empty() {
        upload_f32(b, buf, data, stream)?;
    }
    Ok(buf)
}

pub fn download_f32<B: ComputeBackend>(b: &B, src: DeviceBuf, len: usize, stream: Stream) -> Result<Vec<f32>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![0.0f32; len];
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, len * 4) };
    b.memcpy_d2h_sync(bytes, src, 0, stream)?;
    Ok(out)
}

pub fn upload_u32<B: ComputeBackend>(b: &B, dst: DeviceBuf, data: &[u32], stream: Stream) -> Result<()> {
    if data.is_empty() {
        return Ok(());
    }
    let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4) };
    let pin = b.alloc_pinned(bytes.len())?;
    unsafe {
        b.pinned_as_mut_slice(pin)?[..bytes.len()].copy_from_slice(bytes);
    }
    let res = b.memcpy_h2d_async(dst, 0, pin, 0, bytes.len(), stream).and_then(|_| b.sync_stream(stream));
    let _ = b.free_pinned(pin);
    res
}

pub fn download_u32<B: ComputeBackend>(b: &B, src: DeviceBuf, len: usize, stream: Stream) -> Result<Vec<u32>> {
    if len == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![0u32; len];
    let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, len * 4) };
    b.memcpy_d2h_sync(bytes, src, 0, stream)?;
    Ok(out)
}

/// F32 Additive LoRA side-branch applied during Stage 3/4 probes (`y += scale * B(A x)`).
#[derive(Clone)]
pub struct Qwen4LoraMat {
    pub d_a: DeviceBuf, // [rank, in_f]
    pub d_b: DeviceBuf, // [out_f, rank]
    pub rank: usize,
    pub in_f: usize,
    pub out_f: usize,
}

pub struct Qwen4DreamLora {
    pub attn_out: Vec<Option<Qwen4LoraMat>>,    // [n_layers]
    pub shared_down: Vec<Option<Qwen4LoraMat>>, // [n_layers]
    pub scales: Vec<f32>,                       // [n_layers]
    pub d_tmp: DeviceBuf,                       // [max_rows * max_rank]
    pub d_b_t: DeviceBuf,                       // [max_out * max_rank] (scratch for B^T if needed)
    pub max_rank: usize,
}

/// Recorded Top-8 MoE routes per layer for frozen-route KL guard & calibration probes.
#[derive(Clone, Default)]
pub struct Qwen4RouteTrace {
    pub num_layers: usize,
    pub seq_len: usize,
    /// `routes[layer]` has `seq_len * 16` u32s (`[8 expert_ids, 8 f32 weights]` per token).
    pub routes: Vec<Vec<u32>>,
}

impl Qwen4RouteTrace {
    pub fn new(num_layers: usize, seq_len: usize) -> Self {
        Self {
            num_layers,
            seq_len,
            routes: (0..num_layers).map(|_| Vec::with_capacity(seq_len * 16)).collect(),
        }
    }

    /// Fraction of `(layer, token)` cells whose unordered Top-8 expert set changed.
    pub fn set_flip_fraction(&self, other: &Self) -> f64 {
        let mut cells = 0usize;
        let mut flips = 0usize;
        let nl = self.routes.len().min(other.routes.len());
        for l in 0..nl {
            let n_tok = (self.routes[l].len() / 16).min(other.routes[l].len() / 16);
            for t in 0..n_tok {
                let a = &self.routes[l][t * 16..t * 16 + 8];
                let b = &other.routes[l][t * 16..t * 16 + 8];
                let mut sa = [0u32; 8];
                let mut sb = [0u32; 8];
                sa.copy_from_slice(a);
                sb.copy_from_slice(b);
                sa.sort_unstable();
                sb.sort_unstable();
                if sa != sb {
                    flips += 1;
                }
                cells += 1;
            }
        }
        if cells == 0 {
            0.0
        } else {
            flips as f64 / cells as f64
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Qwen4StreamOp {
    None,
    Phase0U0Sketch,
    Stage1QSketchFused,
    Stage2BWoodbury,
}

#[derive(Clone)]
pub struct Qwen4TargetSlot {
    pub role: u8, // 0 = AttnOut, 1 = SharedDown
    pub out_f: usize,
    pub in_f: usize,
    pub r0: usize,
    pub rank: usize,
    pub d_u0: Option<DeviceBuf>, // [in_f, r0]
    pub d_q: Option<DeviceBuf>,  // [in_f, rank]
    pub d_sk: Option<DeviceBuf>, // [in_f, k_sk]
    pub k_sk: usize,
    pub d_g: Option<DeviceBuf>,  // [rank, rank]
    pub d_r: Option<DeviceBuf>,  // [out_f, rank]
}

/// Per-layer stashed host/GPU tensors for a single Stage 2B chunk (`nr <= chunk_cap` active response rows).
pub struct Qwen4LayerStash {
    pub x_attn: Vec<f32>,      // [nr * 4096]
    pub inj_a: Vec<f32>,       // [nr * 4]
    pub x_sh_act: Vec<f32>,    // [nr * 512]
    pub sh_g: Vec<f32>,        // [nr * 512]
    pub sh_u: Vec<f32>,        // [nr * 512]
    pub sh_gate: Vec<f32>,     // [nr]
    pub inj_m: Vec<f32>,       // [nr * 4]
    pub x_mixed_m: Vec<f32>,   // [nr * 2048]
    pub hyper_mid: Vec<f32>,   // [nr * 8192]
    pub mlp_hc_up: Vec<f32>,   // [nr * 8192]
    pub route: Vec<u32>,       // [nr * 16]
}

/// Host copies of tiny per-layer Qwen4 weights needed for exact hyper-connection & shared-expert VJP.
pub struct Qwen4LayerVjpMeta {
    pub mlp_hc_norm: Vec<f32>,   // [8192] (1 + w already or raw w -> we store raw w and use 1+w)
    pub router_w_f32: Vec<f32>,  // [256 * 2048] (uploaded on demand or kept on GPU)
    pub sh_down_f32: DeviceBuf,  // [2048 * 512] F32 on GPU (4 MB/layer -> or temp converted!)
    pub sh_gate_f32: DeviceBuf,  // [512 * 2048] F32 on GPU
    pub sh_up_f32: DeviceBuf,    // [512 * 2048] F32 on GPU
    pub d_router_f32: DeviceBuf, // [256 * 2048] F32 on GPU (2 MB/layer)
}

/// Reusable on-GPU streaming & Method-B relay context for Qwen4-35B-A3B (`O(1)` extra VRAM!).
pub struct Qwen4GpuStreamCtx {
    pub op: Qwen4StreamOp,
    pub max_chunk: usize,
    pub max_seq_rows: usize,
    pub max_g_cols: usize,
    pub layer_targets: Vec<Vec<Qwen4TargetSlot>>, // [n_layers]
    // Reusable GPU scratch buffers
    pub d_x_buf: DeviceBuf,    // [max_chunk * 4096]
    pub d_tmp_proj: DeviceBuf, // [max_chunk * max_g_cols]
    pub d_g_rand: DeviceBuf,   // [max_seq_rows * max_g_cols]
    pub d_dy_buf: DeviceBuf,   // [max_chunk * 2048]
    pub d_sh_act: DeviceBuf,   // [max_chunk * 512]
    pub d_sh_mid: DeviceBuf,   // [max_chunk * 512]
    pub d_sh_dx: DeviceBuf,    // [max_chunk * 2048]
    pub d_w_tmp: DeviceBuf,    // [max(2048*512, 256*2048)] F32 temp weight
    // MoE VJP GPU scratch (reusing exact SmallTide `tsuki_moe_vjp_*` kernels!)
    pub d_moe_gu: DeviceBuf,       // [max_chunk * 8 * 2 * 512]
    pub d_moe_align: DeviceBuf,    // [max_chunk * 8 * 8]
    pub d_moe_gx_pair: DeviceBuf,  // [max_chunk * 8 * 2048]
    pub d_moe_neg_logits: DeviceBuf, // [max_chunk * 256] filled with -20.0f32 -> exact softmax top-8 VJP!
    pub d_moe_dx: DeviceBuf,       // [max_chunk * 2048]
    pub d_moe_x: DeviceBuf,        // [max_chunk * 2048]
    pub d_moe_route: DeviceBuf,    // [max_chunk * 16] u32
    /// Reusable host pinned staging buffer (eliminates 100K+ alloc_pinned/free_pinned calls in Stage 2B!)
    pub pinned_stage: PinnedBuf,
    // Method-B active flags & chunk stash
    pub use_moe_vjp: bool,
    pub relay_active: bool,
    pub relay_skipped_pairs: u64,
    pub stashes: Vec<Qwen4LayerStash>, // [n_layers]
    pub mlp_hc_norms: Vec<Vec<f32>>,   // [n_layers][8192] raw `hc_norm.weight`
    pub router_f32_host: Vec<Vec<f32>>, // [n_layers][256*2048] for MoE router VJP
    // Seed gradient `dH_top` for current sequence's active response rows `[seq_rows * 8192]`
    pub seq_dh_top: Vec<f32>,
    /// Per-row `sqrt(w_t * seq_norm)` applied to BOTH `X` (for `G`) and `dy` (for `R`) -> exact WLS Woodbury!
    pub seq_row_sqrt_w: Vec<f32>,
    /// Per-row `adv_t * sqrt(w_t * seq_norm)` applied to `dy` (for `R`)!
    pub seq_row_weights: Vec<f32>,
    // Optional finite-difference probe capture for `--relay-check`
    pub capture_probe_dy: bool,
    pub probe_dy_attn: Vec<Vec<f32>>,    // [n_layers][seq_rows * 2048]
    pub probe_dy_sh_down: Vec<Vec<f32>>, // [n_layers][seq_rows * 2048]
}

/// Finite-difference probe: adds `eps * delta[resp_row]` to `block_out` (AttnOut) or `shared_out` (SharedDown).
#[derive(Clone, Copy)]
pub struct Qwen4DreamInject {
    pub layer_idx: usize,
    pub role: u8,
    pub d_delta: DeviceBuf, // [resp_rows * H]
    pub eps: f32,
}

/// Hooks passed optionally into `qwen4_forward_rows_inner`.
pub struct Qwen4DreamHooks<'a> {
    pub pos_start: usize, // global token position where response window starts (`p_len - 1`)
    pub pos_end: usize,   // global token position where response window ends (`ids.len() - 1`)
    pub want_final_vjp: bool,
    pub lora: Option<&'a Qwen4DreamLora>,
    pub inject: Option<Qwen4DreamInject>,
    pub route_record: Option<&'a mut Qwen4RouteTrace>,
    pub route_replay: Option<&'a Qwen4RouteTrace>,
    pub stream_ctx: Option<&'a mut Qwen4GpuStreamCtx>,
    /// Collected across chunks for `pos_start..pos_end`:
    pub cap_final_mixed: Vec<f32>,
    pub cap_final_hyper: Vec<f32>,
    pub cap_final_h_norm: Vec<f32>,
    pub cap_final_hc_up: Vec<f32>,
    /// Active slice within the current chunk: `(chunk_local_r0, global_resp_r0, nr)`.
    pub cur_slice: (usize, usize, usize),
}

impl<'a> Qwen4DreamHooks<'a> {
    pub fn set_chunk(&mut self, pos0: usize, rows: usize) {
        let ov_s = pos0.max(self.pos_start);
        let ov_e = (pos0 + rows).min(self.pos_end);
        if ov_s < ov_e {
            self.cur_slice = (ov_s - pos0, ov_s - self.pos_start, ov_e - ov_s);
        } else {
            self.cur_slice = (0, 0, 0);
        }
    }
}

pub struct Qwen4DreamCapture {
    pub rows: usize,
    pub final_mixed: Vec<f32>,
    pub final_hyper: Vec<f32>,
    pub final_h_norm: Vec<f32>,
    pub final_hc_up: Vec<f32>,
}

pub struct Qwen4UnembedScratch {
    pub max_chunk: usize,
    pub vocab: usize,
    pub d_x: DeviceBuf,      // [max_chunk * H]
    pub d_logits: DeviceBuf, // [max_chunk * vocab]
    pub d_tgts: DeviceBuf,   // [max_chunk] u32
    pub d_logp: DeviceBuf,   // [max_chunk]
    pub d_ent: DeviceBuf,    // [max_chunk]
    pub d_top_ids: DeviceBuf,    // [max_chunk * 64] u32
    pub d_top_probs: DeviceBuf,  // [max_chunk * 64]
    pub d_top_logits: DeviceBuf, // [max_chunk * 64]
}

pub struct Qwen4Top64Out {
    pub logps: Vec<f32>,
    pub entropies: Vec<f32>,
    pub top_ids: Vec<u32>,
    pub top_probs: Vec<f32>,
    pub top_logits: Vec<f32>,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// On-GPU Phase 0 (`U0`) or Stage 1 (`Q_l` null-space) sketch step for one target slot.
pub(crate) fn stream_target_sketch<B: ComputeBackend>(
    b: &B,
    ctx: &Qwen4GpuStreamCtx,
    slot: &Qwen4TargetSlot,
    x_full: DeviceBuf, // [chunk_rows, in_f]
    local_r0: usize,
    resp_r0: usize,
    nr: usize,
    stream: Stream,
) -> Result<()> {
    if nr == 0 {
        return Ok(());
    }
    let x_act = x_full.slice(local_r0 * slot.in_f * 4, nr * slot.in_f * 4);
    let g_off = resp_r0 * ctx.max_g_cols * 4;
    let g_sl = ctx.d_g_rand.slice(g_off, nr * ctx.max_g_cols * 4);
    match ctx.op {
        Qwen4StreamOp::Phase0U0Sketch => {
            if let Some(d_sk) = slot.d_sk {
                // d_sk [in_f, k_sk] += x_act^T [in_f, nr] @ g_sl [nr, k_sk] (using stride max_g_cols if k_sk == max_g_cols, else pack)
                if slot.k_sk == ctx.max_g_cols {
                    b.tsuki_gemm_atb_add(d_sk, x_act, g_sl, nr, slot.in_f, slot.k_sk, stream)?;
                } else {
                    // Use exact slice of d_g_rand packed at k_sk columns
                    let g_packed = ctx.d_g_rand.slice(resp_r0 * slot.k_sk * 4, nr * slot.k_sk * 4);
                    b.tsuki_gemm_atb_add(d_sk, x_act, g_packed, nr, slot.in_f, slot.k_sk, stream)?;
                }
            }
        }
        Qwen4StreamOp::Stage1QSketchFused => {
            if let Some(d_sk) = slot.d_sk {
                // Project out Canary null-space U0: x_null = x - (x @ U0) @ U0^T
                let x_use = if let (Some(d_u0), true) = (slot.d_u0, slot.r0 > 0) {
                    b.vec_copy(ctx.d_x_buf, x_act, nr * slot.in_f, stream)?;
                    b.tsuki_gemm_ab(ctx.d_tmp_proj, x_act, d_u0, nr, slot.in_f, slot.r0, 0.0, stream)?;
                    b.tsuki_gemm_abt_scale_add(
                        ctx.d_x_buf,
                        ctx.d_tmp_proj,
                        d_u0,
                        nr,
                        slot.r0,
                        slot.in_f,
                        -1.0,
                        1.0,
                        stream,
                    )?;
                    ctx.d_x_buf
                } else {
                    x_act
                };
                let g_packed = ctx.d_g_rand.slice(resp_r0 * slot.k_sk * 4, nr * slot.k_sk * 4);
                b.tsuki_gemm_atb_add(d_sk, x_use, g_packed, nr, slot.in_f, slot.k_sk, stream)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Applies F32 additive LoRA side-branch `y += scale * B(A x)` in place on GPU.
pub(crate) fn apply_lora_branch<B: ComputeBackend>(
    b: &B,
    lora: &Qwen4DreamLora,
    mat: &Qwen4LoraMat,
    scale: f32,
    x: DeviceBuf,
    y: DeviceBuf,
    rows: usize,
    stream: Stream,
) -> Result<()> {
    if scale.abs() < 1e-8 || mat.rank == 0 || rows == 0 {
        return Ok(());
    }
    // tmp [rows, rank] = 1.0 * x [rows, in_f] @ A^T [in_f, rank]
    b.tsuki_gemm_abt_scale_add(lora.d_tmp, x, mat.d_a, rows, mat.in_f, mat.rank, 1.0, 0.0, stream)?;
    // y [rows, out_f] += scale * tmp [rows, rank] @ B^T [rank, out_f]
    b.tsuki_gemm_abt_scale_add(y, lora.d_tmp, mat.d_b, rows, mat.rank, mat.out_f, scale, 1.0, stream)?;
    Ok(())
}

/// Accumulates Woodbury `G [r, r] += X_q^T @ X_q` and `R [out_f, r] += dy^T @ X_q` on GPU
/// where `X_q [nr, r] = x [nr, in_f] @ Q [in_f, r]` (`Q` already lies in Canary null-space!).
fn accumulate_woodbury_gpu<B: ComputeBackend>(
    b: &B,
    ctx: &Qwen4GpuStreamCtx,
    slot: &Qwen4TargetSlot,
    x_host: &[f32],  // [nr * in_f]
    dy_host: &[f32], // [nr * out_f] (already scaled by row weights!)
    nr: usize,
    stream: Stream,
) -> Result<()> {
    let (Some(d_q), Some(d_g), Some(d_r)) = (slot.d_q, slot.d_g, slot.d_r) else {
        return Ok(());
    };
    if nr == 0 || slot.rank == 0 {
        return Ok(());
    }
    upload_f32_pinned(b, ctx.pinned_stage, ctx.d_x_buf, x_host, stream)?;
    upload_f32_pinned(b, ctx.pinned_stage, ctx.d_dy_buf, dy_host, stream)?;
    // tmp_proj [nr, rank] = x [nr, in_f] @ Q [in_f, rank]
    b.tsuki_gemm_ab(ctx.d_tmp_proj, ctx.d_x_buf, d_q, nr, slot.in_f, slot.rank, 0.0, stream)?;
    // G [rank, rank] += tmp_proj^T @ tmp_proj
    b.tsuki_gemm_atb_add(d_g, ctx.d_tmp_proj, ctx.d_tmp_proj, nr, slot.rank, slot.rank, stream)?;
    // R [out_f, rank] += dy^T @ tmp_proj
    b.tsuki_gemm_atb_add(d_r, ctx.d_dy_buf, ctx.d_tmp_proj, nr, slot.out_f, slot.rank, stream)?;
    Ok(())
}

/// Converts a `Qwen4LinearWeight` (BF16 or F32) to F32 inside `dst_f32` (`[n_rows, k_cols]`) on GPU.
fn ensure_linear_f32<B: ComputeBackend>(
    b: &B,
    w: &Qwen4LinearWeight,
    dst_f32: DeviceBuf,
    stream: Stream,
) -> Result<DeviceBuf> {
    match *w {
        Qwen4LinearWeight::F32 { w: buf, .. } => Ok(buf),
        Qwen4LinearWeight::Bf16 { w: buf, n_rows, k_cols } => {
            b.tsuki_bf16_to_f32(dst_f32, buf, n_rows * k_cols, stream)?;
            Ok(dst_f32)
        }
        Qwen4LinearWeight::Fp8 { .. } => Err(SmallTideError::Unsupported(
            "Qwen4 Method-B Stage 2B requires DensePrecision::Bf16 (set dense_precision = Bf16 during dream)".into(),
        )),
    }
}

/// Runs **Exact Method-B Full-40L Token-Local VJP** backwards (`L = 39 down to 0`) for one chunk of
/// `nr` active response rows (`resp_r0..resp_r0 + nr`), accumulating Woodbury `(G, R)` on GPU for
/// all 80 targets (`40 x [AttnOut, SharedDown]`)!
///
/// Exact backward equations per layer `l`:
///   1. MLP inject VJP:
///        `w_m[r, s] = 2 * sigmoid(inj_m[r, s] / 4)`
///        `dy_mlp[r, d] = sum_s w_m[r, s] * dH[r, s, d]`
///        `dy_sh_down[r, d] = sigmoid(sh_gate[r]) * dy_mlp[r, d]`  --> Target `SharedDown`!
///   2. Exact `shared_expert` VJP (`W_down^T -> SwiGLU' -> W_gate^T / W_up^T`) + Exact `NVFP4 MoE_top8` VJP
///      (reusing existing `tsuki_moe_vjp_*` CUDA kernels!) --> `dx_mixed_m [nr, 2048]`
///   3. Exact `mlp_hc` VJP (`hc_mix_reduce` + per-stream `RMSNorm(1+w)`) --> `dH += dH_mlp_hc`
///   4. Attention inject VJP:
///        `w_a[r, s] = 2 * sigmoid(inj_a[r, s] / 4)`
///        `dy_attn[r, d] = sum_s w_a[r, s] * dH[r, s, d]`           --> Target `AttnOut`!
///   5. Method-B cut: token-mixing GDN/QSA backward cut cleanly; `dH` flows to `l - 1`!
pub(crate) fn run_qwen4_method_b_chunk<B: ComputeBackend>(
    engine: &mut Qwen4Engine<B>,
    ctx: &mut Qwen4GpuStreamCtx,
    resp_r0: usize,
    nr: usize,
) -> Result<()> {
    if nr == 0 {
        return Ok(());
    }
    let b = &*engine.backend;
    let stream = engine.compute_stream;
    let cfg = &engine.cfg;
    let h = cfg.hidden_size; // 2048
    let c = cfg.hc_count;    // 4
    let hc_h = c * h;        // 8192
    let inter = cfg.moe_intermediate_size; // 512
    let n_layers = cfg.num_hidden_layers;  // 40
    let eps = cfg.rms_norm_eps;

    // Seed `dH [nr, 4, 2048]` from precomputed top-level `final_hc_mixer` VJP!
    let mut dh = ctx.seq_dh_top[resp_r0 * hc_h..(resp_r0 + nr) * hc_h].to_vec();
    let row_sw = &ctx.seq_row_weights[resp_r0..resp_r0 + nr];
    let row_sqw = &ctx.seq_row_sqrt_w[resp_r0..resp_r0 + nr];

    let mut dy_mlp = vec![0.0f32; nr * h];
    let mut dy_sh_down = vec![0.0f32; nr * h];
    let mut dy_sh_down_w = vec![0.0f32; nr * h];
    let mut x_sh_w = vec![0.0f32; nr * inter];
    let mut dy_attn = vec![0.0f32; nr * h];
    let mut dy_attn_w = vec![0.0f32; nr * h];
    let mut x_attn_w = Vec::new();
    let mut dx_mixed = vec![0.0f32; nr * h];
    let mut d_g_host = vec![0.0f32; nr * inter];
    let mut d_u_host = vec![0.0f32; nr * inter];

    for l in (0..n_layers).rev() {
        let lw = &engine.weights.layers[l];
        let st = &ctx.stashes[l];

        // ---- 1. MLP inject VJP -> `dy_mlp` & `dy_sh_down` ----
        for r in 0..nr {
            let sw = row_sw[r];
            let sqw = row_sqw[r];
            let sh_g = sigmoid(st.sh_gate[r]);
            let mut wm = [0.0f32; 4];
            for s in 0..c {
                wm[s] = 2.0 * sigmoid(st.inj_m[r * c + s] * 0.25);
            }
            let dh_r = &dh[r * hc_h..(r + 1) * hc_h];
            let dym = &mut dy_mlp[r * h..(r + 1) * h];
            let dys = &mut dy_sh_down[r * h..(r + 1) * h];
            let dysw = &mut dy_sh_down_w[r * h..(r + 1) * h];
            for d in 0..h {
                let mut acc = 0.0f32;
                for s in 0..c {
                    acc += wm[s] * dh_r[s * h + d];
                }
                dym[d] = acc;
                let gsh = sh_g * acc;
                dys[d] = gsh;
                dysw[d] = gsh * sw;
            }
            let xsrc = &st.x_sh_act[r * inter..(r + 1) * inter];
            let xdst = &mut x_sh_w[r * inter..(r + 1) * inter];
            for d in 0..inter {
                xdst[d] = xsrc[d] * sqw;
            }
        }

        // Accumulate Exact Weighted-Least-Squares Woodbury `(G, R)` for `SharedDown` target on layer `l`!
        if ctx.capture_probe_dy {
            ctx.probe_dy_sh_down[l].extend_from_slice(&dy_sh_down);
        }
        for slot in &ctx.layer_targets[l] {
            if slot.role == QWEN4_ROLE_SHARED_DOWN {
                accumulate_woodbury_gpu(b, ctx, slot, &x_sh_w, &dy_sh_down_w, nr, stream)?;
            }
        }

        if ctx.relay_active {
            // ---- 2a. Exact Shared-Expert VJP: `dy_sh_down -> d_act -> (d_g, d_u) -> dx_mixed` ----
            upload_f32_pinned(b, ctx.pinned_stage, ctx.d_dy_buf, &dy_sh_down, stream)?;
            let w_down = ensure_linear_f32(b, &lw.shared_down_proj, ctx.d_w_tmp, stream)?;
            // d_act [nr, 512] = dy_sh_down [nr, 2048] @ W_down [2048, 512]
            b.tsuki_gemm_ab(ctx.d_sh_mid, ctx.d_dy_buf, w_down, nr, h, inter, 0.0, stream)?;
            let d_act = download_f32(b, ctx.d_sh_mid, nr * inter, stream)?;

            // Exact plain SwiGLU VJP: `y = silu(g) * u`
            for idx in 0..(nr * inter) {
                let g = st.sh_g[idx];
                let u = st.sh_u[idx];
                let da = d_act[idx];
                let sg = sigmoid(g);
                let silu_g = g * sg;
                let dsilu_g = sg * (1.0 + g * (1.0 - sg));
                d_g_host[idx] = da * u * dsilu_g;
                d_u_host[idx] = da * silu_g;
            }
            // dx_mixed [nr, 2048] = d_g @ W_gate [512, 2048] + d_u @ W_up [512, 2048]
            upload_f32_pinned(b, ctx.pinned_stage, ctx.d_sh_mid, &d_g_host, stream)?;
            let w_gate = ensure_linear_f32(b, &lw.shared_gate_proj, ctx.d_w_tmp, stream)?;
            b.tsuki_gemm_ab(ctx.d_sh_dx, ctx.d_sh_mid, w_gate, nr, inter, h, 0.0, stream)?;

            upload_f32_pinned(b, ctx.pinned_stage, ctx.d_sh_mid, &d_u_host, stream)?;
            let w_up = ensure_linear_f32(b, &lw.shared_up_proj, ctx.d_w_tmp, stream)?;
            b.tsuki_gemm_ab(ctx.d_dy_buf, ctx.d_sh_mid, w_up, nr, inter, h, 0.0, stream)?;
            b.tsuki_axpy(ctx.d_sh_dx, ctx.d_dy_buf, 1.0, nr * h, stream)?;

            // ---- 2b. Exact NVFP4 Top-8 MoE VJP (reuses existing `tsuki_moe_vjp_*` CUDA kernels!) ----
            if ctx.use_moe_vjp {
                upload_f32_pinned(b, ctx.pinned_stage, ctx.d_moe_x, &st.x_mixed_m, stream)?;
                upload_f32_pinned(b, ctx.pinned_stage, ctx.d_dy_buf, &dy_mlp, stream)?;
                upload_u32_pinned(b, ctx.pinned_stage, ctx.d_moe_route, &st.route, stream)?;
                b.zero_f32(ctx.d_moe_gx_pair, nr * 8 * h, stream)?;
                b.zero_f32(ctx.d_moe_align, nr * 8 * 8, stream)?;

                let expert_dtype = engine.pager.expert_dtype;
                let pool = engine.pager.expert_pool;
                let stride = engine.pager.slab_bytes;
                let d_moe_gu = ctx.d_moe_gu;
                let d_moe_x = ctx.d_moe_x;
                let d_moe_align = ctx.d_moe_align;
                let d_dy_buf = ctx.d_dy_buf;
                let d_moe_route = ctx.d_moe_route;
                let d_moe_gx_pair = ctx.d_moe_gx_pair;

                if engine.pager.all_resident {
                    let st_gpu = engine.pager.layer_slot_table(l);
                    let item_pairs = 16usize; // Exact ST_MOE_PAIRS = 16 for tsuki_moe_vjp_*!
                    let pairs_off = 16384usize;
                    let max_work = (cfg.num_experts + (nr * 8) / item_pairs).min(pairs_off / 16);
                    b.qwen4_moe_group_prefill_256(
                        engine.sc.moe_desc,
                        d_moe_route,
                        st_gpu,
                        nr,
                        item_pairs,
                        pairs_off,
                        max_work,
                        stream,
                    )?;
                    let gp = GroupedMoeParams {
                        rows: nr,
                        n_work: max_work,
                        hidden_size: h,
                        intermediate_size: inter,
                        expert_stride_bytes: stride,
                        pairs_offset_bytes: pairs_off,
                        weight_dtype: expert_dtype,
                    };
                    b.tsuki_moe_vjp_w13_fwd(d_moe_gu, d_moe_x, pool, engine.sc.moe_desc, gp, stream)?;
                    b.tsuki_moe_vjp_w2t(
                        d_moe_gu,
                        d_moe_align,
                        d_dy_buf,
                        d_moe_route,
                        pool,
                        engine.sc.moe_desc,
                        gp,
                        stream,
                    )?;
                    b.tsuki_moe_vjp_w13t(
                        d_moe_gx_pair,
                        d_moe_gu,
                        pool,
                        engine.sc.moe_desc,
                        gp,
                        stream,
                    )?;
                } else {
                    engine.pager.run_prefill_moe_grouped_with_item_pairs(
                        l,
                        &st.route,
                        d_moe_route,
                        nr,
                        engine.sc.moe_desc,
                        engine.sc.pinned_desc,
                        16, // Exact ST_MOE_PAIRS = 16 for tsuki_moe_vjp_*!
                        stream,
                        |n_work, pairs_off| {
                            let gp = GroupedMoeParams {
                                rows: nr,
                                n_work,
                                hidden_size: h,
                                intermediate_size: inter,
                                expert_stride_bytes: stride,
                                pairs_offset_bytes: pairs_off,
                                weight_dtype: expert_dtype,
                            };
                            b.tsuki_moe_vjp_w13_fwd(d_moe_gu, d_moe_x, pool, engine.sc.moe_desc, gp, stream)?;
                            b.tsuki_moe_vjp_w2t(
                                d_moe_gu,
                                d_moe_align,
                                d_dy_buf,
                                d_moe_route,
                                pool,
                                engine.sc.moe_desc,
                                gp,
                                stream,
                            )?;
                            b.tsuki_moe_vjp_w13t(
                                d_moe_gx_pair,
                                d_moe_gu,
                                pool,
                                engine.sc.moe_desc,
                                gp,
                                stream,
                            )?;
                            Ok(())
                        },
                    )?;
                }
                // Finish MoE VJP with exact softmax top-8 router derivative (on-GPU router_w conversion: ZERO PCIe transfer!)
                let w_router = ensure_linear_f32(b, &lw.router_w, ctx.d_w_tmp, stream)?;
                let n_strips = inter.div_ceil(128);
                b.tsuki_moe_vjp_finish(
                    Some(ctx.d_moe_dx),
                    None,
                    ctx.d_moe_gx_pair,
                    ctx.d_moe_align,
                    ctx.d_moe_route,
                    ctx.d_moe_neg_logits,
                    w_router,
                    None,
                    nr,
                    h,
                    cfg.num_experts,
                    n_strips,
                    stream,
                )?;
                b.tsuki_axpy(ctx.d_sh_dx, ctx.d_moe_dx, 1.0, nr * h, stream)?;
            }

            let dx_dl = download_f32(b, ctx.d_sh_dx, nr * h, stream)?;
            dx_mixed.copy_from_slice(&dx_dl);

            // ---- 3. Exact `mlp_hc` VJP (`hc_mix_reduce` + per-stream `RMSNorm(1+w)`) -> `dH += ...` (multithreaded!) ----
            let hc_norm_w = &ctx.mlp_hc_norms[l];
            let n_thr = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8).min(nr.max(1));
            let rows_per = nr.div_ceil(n_thr).max(1);
            let dx_sl = dx_mixed.as_slice();
            let hyp_sl = st.hyper_mid.as_slice();
            let up_sl = st.mlp_hc_up.as_slice();
            std::thread::scope(|scope| {
                for (ti, dh_chunk) in dh.chunks_mut(rows_per * hc_h).enumerate() {
                    let r0 = ti * rows_per;
                    let cnt = dh_chunk.len() / hc_h;
                    scope.spawn(move || {
                        for lr in 0..cnt {
                            let r = r0 + lr;
                            let dx_r = &dx_sl[r * h..(r + 1) * h];
                            let hyp_r = &hyp_sl[r * hc_h..(r + 1) * hc_h];
                            let up_r = &up_sl[r * hc_h..(r + 1) * hc_h];
                            let dh_r = &mut dh_chunk[lr * hc_h..(lr + 1) * hc_h];
                            for s in 0..c {
                                let hs = &hyp_r[s * h..(s + 1) * h];
                                let us = &up_r[s * h..(s + 1) * h];
                                let nw = &hc_norm_w[s * h..(s + 1) * h];
                                let dhs = &mut dh_r[s * h..(s + 1) * h];

                                let mut msq = 0.0f64;
                                for d in 0..h {
                                    msq += (hs[d] as f64) * (hs[d] as f64);
                                }
                                let inv_rms = 1.0 / ((msq / h as f64) + eps as f64).sqrt() as f32;

                                let mut dot_gh = 0.0f64;
                                for d in 0..h {
                                    let gn = 0.25 * sigmoid(us[d]) * dx_r[d] * (1.0 + nw[d]);
                                    dot_gh += (gn as f64) * ((hs[d] * inv_rms) as f64);
                                }
                                let mean_gh = (dot_gh / h as f64) as f32;
                                for d in 0..h {
                                    let gn = 0.25 * sigmoid(us[d]) * dx_r[d] * (1.0 + nw[d]);
                                    let h_hat = hs[d] * inv_rms;
                                    dhs[d] += (gn - mean_gh * h_hat) * inv_rms;
                                }
                            }
                        }
                    });
                }
            });
        }

        // ---- 4. Attention inject VJP -> `dy_attn` -> Target `AttnOut`! ----
        let attn_in = if nr > 0 { st.x_attn.len() / nr } else { 0 };
        x_attn_w.resize(st.x_attn.len(), 0.0);
        for r in 0..nr {
            let sw = row_sw[r];
            let sqw = row_sqw[r];
            let mut wa = [0.0f32; 4];
            for s in 0..c {
                wa[s] = 2.0 * sigmoid(st.inj_a[r * c + s] * 0.25);
            }
            let dh_r = &dh[r * hc_h..(r + 1) * hc_h];
            let dya = &mut dy_attn[r * h..(r + 1) * h];
            let dyaw = &mut dy_attn_w[r * h..(r + 1) * h];
            for d in 0..h {
                let mut acc = 0.0f32;
                for s in 0..c {
                    acc += wa[s] * dh_r[s * h + d];
                }
                dya[d] = acc;
                dyaw[d] = acc * sw;
            }
            let xsrc = &st.x_attn[r * attn_in..(r + 1) * attn_in];
            let xdst = &mut x_attn_w[r * attn_in..(r + 1) * attn_in];
            for d in 0..attn_in {
                xdst[d] = xsrc[d] * sqw;
            }
        }

        if ctx.capture_probe_dy {
            ctx.probe_dy_attn[l].extend_from_slice(&dy_attn);
        }
        for slot in &ctx.layer_targets[l] {
            if slot.role == QWEN4_ROLE_ATTN_OUT {
                accumulate_woodbury_gpu(b, ctx, slot, &x_attn_w, &dy_attn_w, nr, stream)?;
            }
        }
        // ---- 5. Method-B cut: GDN/QSA token-mixing backward is cut; `dH` flows straight to `l - 1`! ----
    }
    Ok(())
}

impl<B: ComputeBackend> Qwen4Engine<B> {
    /// Allocates compact reusable GPU scratch for exact on-GPU `lm_head` Top-64 logp & entropy (~65 MiB!).
    pub fn alloc_dream_unembed_scratch(&self, max_chunk: usize) -> Result<Qwen4UnembedScratch> {
        let b = &*self.backend;
        let mc = max_chunk.max(1);
        let v = self.cfg.vocab_size;
        let h = self.cfg.hidden_size;
        Ok(Qwen4UnembedScratch {
            max_chunk: mc,
            vocab: v,
            d_x: b.alloc_device(mc * h * 4)?,
            d_logits: b.alloc_device(mc * v * 4)?,
            d_tgts: b.alloc_device(mc * 4)?,
            d_logp: b.alloc_device(mc * 4)?,
            d_ent: b.alloc_device(mc * 4)?,
            d_top_ids: b.alloc_device(mc * 64 * 4)?,
            d_top_probs: b.alloc_device(mc * 64 * 4)?,
            d_top_logits: b.alloc_device(mc * 64 * 4)?,
        })
    }

    pub fn free_dream_unembed_scratch(&self, sc: Qwen4UnembedScratch) {
        let b = &*self.backend;
        let _ = b.free_device(sc.d_x);
        let _ = b.free_device(sc.d_logits);
        let _ = b.free_device(sc.d_tgts);
        let _ = b.free_device(sc.d_logp);
        let _ = b.free_device(sc.d_ent);
        let _ = b.free_device(sc.d_top_ids);
        let _ = b.free_device(sc.d_top_probs);
        let _ = b.free_device(sc.d_top_logits);
    }

    /// Computes exact `(logps, entropies, top64_ids, top64_probs, top64_logits)` on GPU from `final_mixed [rows, H]`
    /// in compact chunks (zero 1.5 GB logits D2H!).
    pub fn dream_unembed_top64(
        &self,
        usc: &Qwen4UnembedScratch,
        final_mixed: &[f32],
        targets: &[u32],
        want_top64: bool,
    ) -> Result<Qwen4Top64Out> {
        let b = &*self.backend;
        let stream = self.compute_stream;
        let h = self.cfg.hidden_size;
        let v = self.cfg.vocab_size;
        let rows = targets.len();
        let mut logps = Vec::with_capacity(rows);
        let mut entropies = Vec::with_capacity(rows);
        let mut top_ids = Vec::with_capacity(if want_top64 { rows * 64 } else { 0 });
        let mut top_probs = Vec::with_capacity(if want_top64 { rows * 64 } else { 0 });
        let mut top_logits = Vec::with_capacity(if want_top64 { rows * 64 } else { 0 });

        let mut r0 = 0usize;
        while r0 < rows {
            let take = (rows - r0).min(usc.max_chunk);
            upload_f32(b, usc.d_x, &final_mixed[r0 * h..(r0 + take) * h], stream)?;
            upload_u32(b, usc.d_tgts, &targets[r0..r0 + take], stream)?;
            self.weights.lm_head.matmul_rows(b, usc.d_logits, usc.d_x, take, stream)?;
            b.tsuki_logits_logp_ent_top64(
                usc.d_logits,
                usc.d_tgts,
                usc.d_logp,
                Some(usc.d_ent),
                if want_top64 { Some(usc.d_top_ids) } else { None },
                if want_top64 { Some(usc.d_top_probs) } else { None },
                if want_top64 { Some(usc.d_top_logits) } else { None },
                take,
                v,
                want_top64,
                stream,
            )?;
            logps.extend_from_slice(&download_f32(b, usc.d_logp, take, stream)?);
            entropies.extend_from_slice(&download_f32(b, usc.d_ent, take, stream)?);
            if want_top64 {
                top_ids.extend_from_slice(&download_u32(b, usc.d_top_ids, take * 64, stream)?);
                top_probs.extend_from_slice(&download_f32(b, usc.d_top_probs, take * 64, stream)?);
                top_logits.extend_from_slice(&download_f32(b, usc.d_top_logits, take * 64, stream)?);
            }
            r0 += take;
        }
        Ok(Qwen4Top64Out {
            logps,
            entropies,
            top_ids,
            top_probs,
            top_logits,
        })
    }

    /// Runs a full sequence prefill (`ids`) on lane 0 with optional Dream hooks (`lora`, `route_record`,
    /// `route_replay`, `stream_ctx`), returning captured `final_mixed` (and optional `final_hc_mixer` state)
    /// for token positions `pos_start..pos_end`!
    pub fn prefill_for_dream(
        &mut self,
        ids: &[u32],
        pos_start: usize,
        pos_end: usize,
        want_final_vjp: bool,
        lora: Option<&Qwen4DreamLora>,
        inject: Option<Qwen4DreamInject>,
        mut route_record: Option<&mut Qwen4RouteTrace>,
        route_replay: Option<&Qwen4RouteTrace>,
        mut stream_ctx: Option<&mut Qwen4GpuStreamCtx>,
        chunk_override: Option<usize>,
    ) -> Result<Qwen4DreamCapture> {
        self.reset_lane(0)?;
        let resp_rows = pos_end.saturating_sub(pos_start);
        let cap_chunk = chunk_override.unwrap_or(self.prefill_chunk).min(self.sc.max_rows).max(1);
        let h = self.cfg.hidden_size;
        let hc_h = self.cfg.hc_hidden_size();

        let mut cap_final_mixed = Vec::with_capacity(resp_rows * h);
        let mut cap_final_hyper = Vec::with_capacity(if want_final_vjp { resp_rows * hc_h } else { 0 });
        let mut cap_final_h_norm = Vec::with_capacity(if want_final_vjp { resp_rows * hc_h } else { 0 });
        let mut cap_final_hc_up = Vec::with_capacity(if want_final_vjp { resp_rows * hc_h } else { 0 });

        let mut pos = 0usize;
        while pos < ids.len() {
            let take = (ids.len() - pos).min(cap_chunk);
            let mut hooks = Qwen4DreamHooks {
                pos_start,
                pos_end,
                want_final_vjp,
                lora,
                inject,
                route_record: route_record.as_deref_mut(),
                route_replay,
                stream_ctx: stream_ctx.as_deref_mut(),
                cap_final_mixed: Vec::new(),
                cap_final_hyper: Vec::new(),
                cap_final_h_norm: Vec::new(),
                cap_final_hc_up: Vec::new(),
                cur_slice: (0, 0, 0),
            };
            hooks.set_chunk(pos, take);
            let (_local_r0, resp_r0, nr) = hooks.cur_slice;

            qwen4_forward_rows_inner(
                &*self.backend,
                &self.cfg,
                &self.weights,
                self.ple.as_ref(),
                &mut self.pager,
                &mut self.kv_pool,
                &mut self.lanes[0],
                &self.sc,
                &ids[pos..pos + take],
                0,
                None,
                crate::forward::DFlashTapMode::NextAttnMix,
                false,
                Some(&mut hooks),
                self.compute_stream,
            )?;

            cap_final_mixed.extend_from_slice(&hooks.cap_final_mixed);
            if want_final_vjp {
                cap_final_hyper.extend_from_slice(&hooks.cap_final_hyper);
                cap_final_h_norm.extend_from_slice(&hooks.cap_final_h_norm);
                cap_final_hc_up.extend_from_slice(&hooks.cap_final_hc_up);
            }

            // Drop `hooks` borrow before running Method-B backward relay on this chunk!
            drop(hooks);
            if nr > 0 {
                if let Some(ref mut ctx) = stream_ctx {
                    if ctx.op == Qwen4StreamOp::Stage2BWoodbury {
                        run_qwen4_method_b_chunk(self, ctx, resp_r0, nr)?;
                    }
                }
            }
            pos += take;
        }

        Ok(Qwen4DreamCapture {
            rows: resp_rows,
            final_mixed: cap_final_mixed,
            final_hyper: cap_final_hyper,
            final_h_norm: cap_final_h_norm,
            final_hc_up: cap_final_hc_up,
        })
    }

    /// Patches one layer's BF16 `AttnOut` or `SharedDown` GPU tensor in-place (for Stage 4 BF16 serve-time audit).
    pub fn patch_layer_bf16(&self, layer_idx: usize, role: u8, bf16_bytes: &[u8]) -> Result<()> {
        let lw = &self.weights.layers[layer_idx];
        let w = match role {
            QWEN4_ROLE_ATTN_OUT => match &lw.attn {
                crate::weights::Qwen4AttnWeights::Gdn(g) => &g.out_proj,
                crate::weights::Qwen4AttnWeights::Qsa(q) => &q.o_proj,
            },
            QWEN4_ROLE_SHARED_DOWN => &lw.shared_down_proj,
            _ => return Err(SmallTideError::Unsupported("invalid Qwen4 role".into())),
        };
        match *w {
            Qwen4LinearWeight::Bf16 { w: dst, n_rows, k_cols } => {
                let want = n_rows * k_cols * 2;
                if bf16_bytes.len() != want {
                    return Err(SmallTideError::InvalidModel(format!(
                        "patch_layer_bf16 size mismatch: got {} want {}",
                        bf16_bytes.len(),
                        want
                    )));
                }
                let pin = self.backend.alloc_pinned(want)?;
                unsafe {
                    self.backend.pinned_as_mut_slice(pin)?[..want].copy_from_slice(bf16_bytes);
                }
                let res = self
                    .backend
                    .memcpy_h2d_async(dst, 0, pin, 0, want, self.compute_stream)
                    .and_then(|_| self.backend.sync_stream(self.compute_stream));
                let _ = self.backend.free_pinned(pin);
                res
            }
            _ => Err(SmallTideError::Unsupported(
                "patch_layer_bf16 requires DensePrecision::Bf16".into(),
            )),
        }
    }

    /// Exact tensor key name for `(layer_idx, role)` matching HuggingFace / SmallTide safetensors.
    pub fn dream_target_key(&self, layer_idx: usize, role: u8) -> String {
        match role {
            QWEN4_ROLE_ATTN_OUT => match self.cfg.layer_kinds[layer_idx] {
                Qwen4LayerKind::LinearAttention => {
                    format!("model.language_model.layers.{layer_idx}.linear_attn.out_proj.weight")
                }
                Qwen4LayerKind::FullAttention => {
                    format!("model.language_model.layers.{layer_idx}.self_attn.o_proj.weight")
                }
            },
            _ => format!("model.language_model.layers.{layer_idx}.mlp.shared_expert.down_proj.weight"),
        }
    }
}
