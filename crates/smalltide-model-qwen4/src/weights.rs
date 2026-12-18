//! Dense weight loader for Qwen4-35B-A3B (`RadixArk/Qwen4-35B-A3B-NVFP4` or BF16 checkpoints).
//!
//! Memory layout optimized for BOTH 16 GB cards (RX 9070 XT / RTX 5060 Ti / 5070 Ti) and 96 GB cards:
//! - `embed_tokens [248320, 2048]` stays in **Host RAM (BF16 = 970 MiB, 0 GiB VRAM)** — single row
//!   lookup is 4 KB (< 1 us) and saves nearly 1 GiB of precious VRAM on 16 GB cards!
//! - All 40 layers' dense weights (`hyper_connections`, `linear_attn`, `self_attn`, `shared_expert`,
//!   `ple.key_proj/value_proj`, `lm_head`) can be loaded as **FP8 E4M3FN row-scaled** (`2.21 GiB` VRAM)
//!   or **native BF16** (`4.49 GiB` VRAM), selectable via `DensePrecision`!
//! - All 40 MoE routers (`mlp.gate.weight [256, 2048]`) + `shared_expert_gate [1, 2048]` + norms +
//!   `A_log` + `dt_bias` + conv1d weights stay in exact **FP32** (~85 MiB total)!

use crate::config::{Qwen4Config, Qwen4LayerKind};
use crate::packer::ShardedSafetensors;
use smalltide_core::backend::GemvSegment;
use smalltide_core::{ComputeBackend, DeviceBuf, PinnedBuf, Result, SmallTideError, Stream};
use smalltide_io::quant::{bf16_to_f32, f32_to_bf16, f32_to_fp8_e4m3fn};
use smalltide_io::safetensors::inspect_safetensors_header;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensePrecision {
    /// Per-row FP8 E4M3FN (~2.21 GiB VRAM total — ideal for 16 GB cards & fast bandwidth!).
    Fp8,
    /// Native BF16 (~4.49 GiB VRAM total — zero quantization error on dense projections).
    Bf16,
}

/// Linear weight stored in GPU VRAM (either FP8 E4M3FN + f32 row scales, or BF16, or F32).
pub enum Qwen4LinearWeight {
    Fp8 {
        w: DeviceBuf,
        scales: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
    Bf16 {
        w: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
    F32 {
        w: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
}

impl Qwen4LinearWeight {
    #[inline]
    pub fn dims(&self) -> (usize, usize) {
        match *self {
            Self::Fp8 { n_rows, k_cols, .. }
            | Self::Bf16 { n_rows, k_cols, .. }
            | Self::F32 { n_rows, k_cols, .. } => (n_rows, k_cols),
        }
    }

    #[inline]
    pub fn seg(&self, x: DeviceBuf, y: DeviceBuf) -> GemvSegment {
        match *self {
            Self::Fp8 { w, scales, n_rows, k_cols } => GemvSegment {
                w,
                row_scales: Some(scales),
                x,
                y,
                n_rows,
                k_cols,
                is_bf16: false,
            },
            Self::Bf16 { w, n_rows, k_cols } => GemvSegment {
                w,
                row_scales: None,
                x,
                y,
                n_rows,
                k_cols,
                is_bf16: true,
            },
            Self::F32 { w, n_rows, k_cols } => GemvSegment {
                w,
                row_scales: None,
                x,
                y,
                n_rows,
                k_cols,
                is_bf16: false,
            },
        }
    }

    pub fn n_rows(&self) -> usize {
        match *self {
            Self::Fp8 { n_rows, .. } | Self::Bf16 { n_rows, .. } | Self::F32 { n_rows, .. } => n_rows,
        }
    }

    pub fn k_cols(&self) -> usize {
        match *self {
            Self::Fp8 { k_cols, .. } | Self::Bf16 { k_cols, .. } | Self::F32 { k_cols, .. } => k_cols,
        }
    }

    pub fn matmul_rows<B: ComputeBackend>(
        &self,
        backend: &B,
        y: DeviceBuf,
        x: DeviceBuf,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        self.matmul_rows_prefix(backend, y, x, rows, self.n_rows(), stream)
    }

    /// Computes `y = W[0..nv, :] @ x^T` for a contiguous row prefix `nv <= n_rows` (zero copy!).
    /// Used by DFlash2's lossless `draft_vocab` optimization to score only the leading BPE rows
    /// while target verification still scores the full vocabulary!
    pub fn matmul_rows_prefix<B: ComputeBackend>(
        &self,
        backend: &B,
        y: DeviceBuf,
        x: DeviceBuf,
        rows: usize,
        prefix_n_rows: usize,
        stream: Stream,
    ) -> Result<()> {
        match *self {
            Self::Fp8 { w, scales, n_rows, k_cols } => {
                let nv = prefix_n_rows.min(n_rows);
                let w_sub = w.slice(0, nv * k_cols);
                let s_sub = scales.slice(0, nv * 4);
                if rows == 1 {
                    backend.gemv_fp8(y, x, w_sub, s_sub, nv, k_cols, stream)
                } else if rows <= 8 {
                    backend.gemm_fp8_rows_decode(y, x, w_sub, s_sub, rows, nv, k_cols, stream)
                } else {
                    backend.gemm_fp8_rows(y, x, w_sub, s_sub, rows, nv, k_cols, stream)
                }
            }
            Self::Bf16 { w, n_rows, k_cols } => {
                let nv = prefix_n_rows.min(n_rows);
                let w_sub = w.slice(0, nv * k_cols * 2);
                if rows == 1 {
                    backend.gemv_bf16(y, x, w_sub, nv, k_cols, stream)
                } else {
                    backend.gemm_bf16_rows(y, x, w_sub, rows, nv, k_cols, stream)
                }
            }
            Self::F32 { w, n_rows, k_cols } => {
                let nv = prefix_n_rows.min(n_rows);
                let w_sub = w.slice(0, nv * k_cols * 4);
                if rows == 1 {
                    backend.gemv_f32(y, x, w_sub, nv, k_cols, stream)
                } else {
                    backend.gemm_f32_rows(y, x, w_sub, rows, nv, k_cols, stream)
                }
            }
        }
    }

    /// Fused `y = W @ (silu(g) * u)`: uses fused `gemm_fp8_swiglu_rows` on FP8 weights (`rows <= 8`)
    /// to eliminate standalone `silu_mul` launches + DRAM round-trips!
    pub fn matmul_swiglu_rows<B: ComputeBackend>(
        &self,
        backend: &B,
        y: DeviceBuf,
        g: DeviceBuf,
        u: DeviceBuf,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        match *self {
            Self::Fp8 { w, scales, n_rows, k_cols } => {
                backend.gemm_fp8_swiglu_rows(y, g, u, w, scales, rows, n_rows, k_cols, stream)
            }
            Self::Bf16 { k_cols, .. } | Self::F32 { k_cols, .. } => {
                backend.silu_mul(g, g, u, rows * k_cols, stream)?;
                self.matmul_rows(backend, y, g, rows, stream)
            }
        }
    }

    fn free<B: ComputeBackend>(&self, backend: &B) {
        match *self {
            Self::Fp8 { w, scales, .. } => {
                let _ = backend.free_device(w);
                let _ = backend.free_device(scales);
            }
            Self::Bf16 { w, .. } | Self::F32 { w, .. } => {
                let _ = backend.free_device(w);
            }
        }
    }
}

/// Batched multi-projection helper:
/// - For `rows == 1`: fuses ALL segments (FP8/BF16 + F32) into 1 `gemv_multi` launch.
/// - For `rows >= 2`: groups tensor-core-eligible FP8/BF16 segments (`n_rows % 16 == 0 && k_cols % 32 == 0`)
///   into a dedicated `gemv_multi_rows` call so DFlash2 verify (`rows = 8`) & prefill hit full WMMA
///   Tensor Cores on both Blackwell and RDNA 4, while tiny F32 segments (`in_proj_a/b`, `hc.inject`,
///   `router_w`, `shared_expert_gate`) run together without disabling WMMA for the big matrices!
pub fn matmul_multi_rows<B: ComputeBackend>(
    backend: &B,
    items: &[(&Qwen4LinearWeight, DeviceBuf, DeviceBuf)], // (weight, x, y)
    rows: usize,
    stream: Stream,
) -> Result<()> {
    if rows == 1 {
        let mut segs = Vec::with_capacity(items.len());
        for &(w, x, y) in items {
            segs.push(w.seg(x, y));
        }
        return backend.gemv_multi(&segs, stream);
    }

    if rows > 64 {
        // Group FP8 projections sharing the exact same `x` input into ONE `gemm_fp8_multi_rows` call
        // so `x -> FP16` conversion runs ONCE instead of 2-4x per subblock!
        let mut fp8_groups: Vec<(DeviceBuf, usize, Vec<(DeviceBuf, DeviceBuf, DeviceBuf, usize)>)> = Vec::new();
        let mut others: Vec<(&Qwen4LinearWeight, DeviceBuf, DeviceBuf)> = Vec::new();
        for &(w, x, y) in items {
            if let Qwen4LinearWeight::Fp8 { w: wbuf, scales, n_rows, k_cols } = *w {
                if let Some(grp) = fp8_groups.iter_mut().find(|g| g.0 == x && g.1 == k_cols) {
                    grp.2.push((y, wbuf, scales, n_rows));
                } else {
                    fp8_groups.push((x, k_cols, vec![(y, wbuf, scales, n_rows)]));
                }
            } else {
                others.push((w, x, y));
            }
        }
        for (x, k_cols, outs) in fp8_groups {
            backend.gemm_fp8_multi_rows(x, &outs, rows, k_cols, stream)?;
        }
        for (w, x, y) in others {
            w.matmul_rows(backend, y, x, rows, stream)?;
        }
        return Ok(());
    }

    let mut fp8_wmma = Vec::new();
    let mut bf16_wmma = Vec::new();
    let mut rest_segs = Vec::new();
    let mut rest_items = Vec::new();

    for &(w, x, y) in items {
        let sg = w.seg(x, y);
        let aligned = sg.n_rows % 16 == 0 && sg.k_cols % 32 == 0;
        if aligned && !sg.is_bf16 && sg.row_scales.is_some() {
            fp8_wmma.push(sg);
        } else if aligned && sg.is_bf16 {
            bf16_wmma.push(sg);
        } else {
            rest_segs.push(sg);
            rest_items.push((w, x, y));
        }
    }

    if !fp8_wmma.is_empty() {
        backend.gemv_multi_rows(&fp8_wmma, rows, stream)?;
    }
    if !bf16_wmma.is_empty() {
        backend.gemv_multi_rows(&bf16_wmma, rows, stream)?;
    }
    if !rest_items.is_empty() {
        if rest_segs.len() > 1 && rows <= 8 && rest_segs.iter().all(|sg| !sg.is_bf16 && sg.row_scales.is_none() && sg.k_cols % 4 == 0) {
            // Fuses F32 pairs (`in_proj_a + in_proj_b`, `shared_expert_gate + router_w`) into 1 zero-SMEM launch!
            backend.gemv_multi_rows(&rest_segs, rows, stream)?;
        } else {
            for (w, x, y) in rest_items {
                w.matmul_rows(backend, y, x, rows, stream)?;
            }
        }
    }
    Ok(())
}

/// Hyper-Connection GatedResidual weights (`attn_hyper_connection`, `mlp_hyper_connection`, final mixer).
pub struct Qwen4HcWeights {
    pub hc_norm: DeviceBuf,              // [hc_hidden=8192] f32 (1+w)
    pub down: Qwen4LinearWeight,         // [256, 8192]
    pub up: Qwen4LinearWeight,           // [8192, 256]
    pub inject: Option<Qwen4LinearWeight>, // [4, 8192] f32 (None for final hyper_connection_mixer)
}

/// Layer-1 PLE dense projection & dilated conv weights (the 19.1 GiB n-gram table stays on NVMe!).
pub struct Qwen4PleWeights {
    pub key_proj: Qwen4LinearWeight,   // [8192, 2048]
    pub value_proj: Qwen4LinearWeight, // [2048, 2048]
    pub norm_key: DeviceBuf,           // [8192] f32 (1+w)
    pub norm_query: DeviceBuf,         // [8192] f32 (1+w)
    pub norm_conv: DeviceBuf,          // [8192] f32 (1+w)
    pub conv1d_w: DeviceBuf,           // [8192, 4] f32
}

/// Gated DeltaNet (`linear_attention`) layer dense weights.
pub struct Qwen4GdnWeights {
    pub in_proj_qkv: Qwen4LinearWeight, // [8192, 2048]
    pub in_proj_z: Qwen4LinearWeight,   // [4096, 2048]
    pub in_proj_a: Qwen4LinearWeight,   // [32, 2048] f32
    pub in_proj_b: Qwen4LinearWeight,   // [32, 2048] f32
    pub conv1d_w: DeviceBuf,            // [8192, 4] f32
    pub a_log: DeviceBuf,               // [32] f32
    pub dt_bias: DeviceBuf,             // [32] f32
    pub norm_w: DeviceBuf,              // [128] f32 (1-centered!)
    pub out_proj: Qwen4LinearWeight,    // [2048, 4096]
}

/// Qwen Sparse Attention (`full_attention`) layer dense weights.
pub struct Qwen4QsaWeights {
    pub q_proj: Qwen4LinearWeight,        // [8192, 2048] (16 heads x 512 = q+gate)
    pub k_proj: Qwen4LinearWeight,        // [512, 2048]
    pub v_proj: Qwen4LinearWeight,        // [512, 2048]
    pub o_proj: Qwen4LinearWeight,        // [2048, 4096]
    pub q_norm: DeviceBuf,                // [256] f32 (1+w)
    pub k_norm: DeviceBuf,                // [256] f32 (1+w)
    pub index_qk_proj: Qwen4LinearWeight, // [640, 2048]
    pub index_q_ln: DeviceBuf,            // [128] f32 (1+w)
    pub index_k_ln: DeviceBuf,            // [128] f32 (1+w)
}

pub enum Qwen4AttnWeights {
    Gdn(Qwen4GdnWeights),
    Qsa(Qwen4QsaWeights),
}

pub struct Qwen4LayerWeights {
    pub ple: Option<Qwen4PleWeights>,
    pub attn_hc: Qwen4HcWeights,
    pub attn: Qwen4AttnWeights,
    pub mlp_hc: Qwen4HcWeights,
    pub router_w: Qwen4LinearWeight,      // [256, 2048] f32
    pub shared_gate_proj: Qwen4LinearWeight, // [512, 2048]
    pub shared_up_proj: Qwen4LinearWeight,   // [512, 2048]
    pub shared_down_proj: Qwen4LinearWeight, // [2048, 512]
    pub shared_expert_gate: Qwen4LinearWeight, // [1, 2048] f32
}

/// Complete dense weights of Qwen4-35B-A3B (`embed_tokens` in Host RAM, everything else in VRAM).
pub struct Qwen4DenseWeights<B: ComputeBackend> {
    backend: Arc<B>,
    /// Host RAM BF16 `embed_tokens [vocab_size, hidden_size]` (`970 MiB` RAM, **0 VRAM**!).
    pub embed_tokens_bf16: Vec<u16>,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub layers: Vec<Qwen4LayerWeights>,
    pub final_hc_mixer: Qwen4HcWeights,
    pub lm_head: Qwen4LinearWeight,
    pub vram_bytes: usize,
    /// Resolved path of the Tsuki overlay currently merged into the dense weights (`None` = clean base).
    pub overlay_path: Option<String>,
    /// The merged overlay carries experimental Tsuki gate / query deltas (`in_proj_z`, `q_proj`), so the
    /// next hot reload must restore those matrices too.
    pub overlay_has_pre: bool,
}

/// Report returned by [`Qwen4DenseWeights::reload_overlay`] for hot-reloading Tsuki overlays
/// into a live SmallTide server with zero downtime and zero MoE expert cache eviction.
#[derive(Debug, Clone)]
pub struct Qwen4OverlayReloadReport {
    pub overlay_path: Option<String>,
    pub applied: usize,
    pub total_keys: usize,
    pub reloaded_targets: usize,
    pub elapsed_ms: f64,
}

/// Optional LoRA overlay loaded from `SMALLTIDE_OVERLAY` (`{key}.lora_A` + `{key}.lora_B`).
/// Merged directly into host weights BEFORE BF16 upload or FP8 row quantization -> 0% runtime overhead!
struct Qwen4OverlayDeltas {
    path: PathBuf,
    deltas: HashMap<String, (usize, usize, usize, Vec<f32>, Vec<f32>)>, // key -> (rank, n_rows, k_cols, A, B)
    applied: usize,
}

impl Qwen4OverlayDeltas {
    /// Any experimental Tsuki gate / query delta (`--attn-gate-targets` / `--attn-query-targets`)?
    fn has_pre(&self) -> bool {
        self.deltas
            .keys()
            .any(|k| k.ends_with(".linear_attn.in_proj_z.weight") || k.ends_with(".self_attn.q_proj.weight"))
    }

    fn from_env() -> Result<Option<Self>> {
        let raw_env = std::env::var("SMALLTIDE_OVERLAY").ok();
        Self::from_spec(raw_env.as_deref())
    }

    fn from_spec(spec: Option<&str>) -> Result<Option<Self>> {
        let raw_env = match spec {
            Some(v) if !v.trim().is_empty() => v.trim().to_string(),
            _ => return Ok(None),
        };
        let lc = raw_env.to_ascii_lowercase();
        if matches!(lc.as_str(), "0" | "false" | "off" | "none") {
            return Ok(None);
        }
        let mut path = if matches!(lc.as_str(), "auto" | "tsuki") {
            let mut candidates: Vec<PathBuf> = Vec::new();
            if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
                let h = PathBuf::from(home);
                candidates.push(h.join(".tsuki").join("overlays").join("current").join("overlay.safetensors"));
                candidates.push(h.join("git").join("tsuki").join("overlays").join("current").join("overlay.safetensors"));
            }
            candidates.push(PathBuf::from("tsuki/overlays/current/overlay.safetensors"));
            candidates.push(PathBuf::from("../tsuki/overlays/current/overlay.safetensors"));
            match candidates.into_iter().find(|p| p.exists()) {
                Some(found) => found,
                None => {
                    eprintln!("[qwen4-overlay] SMALLTIDE_OVERLAY=auto: no active Tsuki overlay found yet; running base weights.");
                    return Ok(None);
                }
            }
        } else {
            PathBuf::from(&raw_env)
        };
        if path.is_dir() {
            path = path.join("overlay.safetensors");
        }
        if !path.exists() {
            eprintln!(
                "[qwen4-overlay] SMALLTIDE_OVERLAY file not found yet ({}); running base weights until first dream completes.",
                path.display()
            );
            return Ok(None);
        }
        let hdr = inspect_safetensors_header(&path)?;
        let data_base = 8u64 + hdr.header_len;
        let mut f = File::open(&path)
            .map_err(|e| SmallTideError::InvalidModel(format!("open overlay {}: {e}", path.display())))?;
        let read_f32 = |f: &mut File, offsets: [usize; 2], dtype: &str| -> Result<Vec<f32>> {
            let len = offsets[1].saturating_sub(offsets[0]);
            f.seek(SeekFrom::Start(data_base + offsets[0] as u64))
                .map_err(|e| SmallTideError::InvalidModel(format!("seek overlay: {e}")))?;
            let mut buf = vec![0u8; len];
            f.read_exact(&mut buf)
                .map_err(|e| SmallTideError::InvalidModel(format!("read overlay: {e}")))?;
            if dtype == "F32" {
                Ok(buf
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            } else {
                Ok(buf
                    .chunks_exact(2)
                    .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect())
            }
        };
        let mut deltas = HashMap::new();
        for (k, ea) in &hdr.tensors {
            let Some(base_k) = k.strip_suffix(".lora_A") else { continue };
            let b_k = format!("{base_k}.lora_B");
            let Some(eb) = hdr.tensors.get(&b_k) else { continue };
            if ea.shape.len() != 2 || eb.shape.len() != 2 {
                continue;
            }
            let rank = ea.shape[0];
            let k_cols = ea.shape[1];
            let n_rows = eb.shape[0];
            if eb.shape[1] != rank {
                continue;
            }
            let a = read_f32(&mut f, ea.data_offsets, &ea.dtype)?;
            let b = read_f32(&mut f, eb.data_offsets, &eb.dtype)?;
            deltas.insert(base_k.to_string(), (rank, n_rows, k_cols, a, b));
        }
        Ok(Some(Self {
            path,
            deltas,
            applied: 0,
        }))
    }

    fn apply_in_place(&mut self, name: &str, dtype: &str, orig_rows: usize, k_cols: usize, raw: &mut [u8]) {
        let Some((rank, nr, kc, a, b)) = self.deltas.get(name) else { return };
        if *nr != orig_rows || *kc != k_cols || *rank == 0 {
            return;
        }
        let rk = *rank;
        let is_bf16 = dtype == "BF16";
        let is_f32 = dtype == "F32";
        if !is_bf16 && !is_f32 {
            return;
        }
        let elem_bytes = if is_bf16 { 2 } else { 4 };
        let row_bytes = k_cols * elem_bytes;
        let n_threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
        let rows_per = orig_rows.div_ceil(n_threads).max(1);
        let a_sl = a.as_slice();
        let b_sl = b.as_slice();
        std::thread::scope(|s| {
            let mut rem = &mut raw[..orig_rows * row_bytes];
            let mut r0 = 0usize;
            while r0 < orig_rows {
                let take = (orig_rows - r0).min(rows_per);
                let (blk, rest) = rem.split_at_mut(take * row_bytes);
                rem = rest;
                let start_r = r0;
                s.spawn(move || {
                    let mut delta = vec![0.0f32; k_cols];
                    for lr in 0..take {
                        let r = start_r + lr;
                        delta.fill(0.0);
                        let b_row = &b_sl[r * rk..(r + 1) * rk];
                        for j in 0..rk {
                            let bv = b_row[j];
                            if bv == 0.0 {
                                continue;
                            }
                            let a_row = &a_sl[j * k_cols..(j + 1) * k_cols];
                            for c in 0..k_cols {
                                delta[c] += bv * a_row[c];
                            }
                        }
                        let dst = &mut blk[lr * row_bytes..(lr + 1) * row_bytes];
                        if is_bf16 {
                            for c in 0..k_cols {
                                let w = bf16_to_f32(u16::from_le_bytes([dst[2 * c], dst[2 * c + 1]])) + delta[c];
                                let bits = f32_to_bf16(w).to_le_bytes();
                                dst[2 * c] = bits[0];
                                dst[2 * c + 1] = bits[1];
                            }
                        } else {
                            for c in 0..k_cols {
                                let w = f32::from_le_bytes(dst[4 * c..4 * c + 4].try_into().unwrap()) + delta[c];
                                dst[4 * c..4 * c + 4].copy_from_slice(&w.to_le_bytes());
                            }
                        }
                    }
                });
                r0 += take;
            }
        });
        self.applied += 1;
    }
}

pub(crate) struct Uploader<'a, B: ComputeBackend> {
    backend: &'a B,
    pinned: PinnedBuf,
    stream: Stream,
    pub(crate) vram_bytes: usize,
    overlay: Option<Qwen4OverlayDeltas>,
}

impl<'a, B: ComputeBackend> Uploader<'a, B> {
    pub(crate) fn new(backend: &'a B, stream: Stream) -> Result<Self> {
        let pinned = backend.alloc_pinned(64 * 1024 * 1024)?;
        let overlay = Qwen4OverlayDeltas::from_env()?;
        Ok(Self {
            backend,
            pinned,
            stream,
            vram_bytes: 0,
            overlay,
        })
    }

    pub(crate) fn upload_bytes(&mut self, data: &[u8]) -> Result<DeviceBuf> {
        let dev = self.backend.alloc_device(data.len().max(16))?;
        self.vram_bytes += data.len().max(16);
        self.overwrite_bytes(dev, data)?;
        Ok(dev)
    }

    pub(crate) fn overwrite_bytes(&mut self, dev: DeviceBuf, data: &[u8]) -> Result<()> {
        let chunk_max = self.pinned.size_bytes;
        let mut off = 0usize;
        while off < data.len() {
            let take = (data.len() - off).min(chunk_max);
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(self.pinned)?;
                dst[..take].copy_from_slice(&data[off..off + take]);
            }
            self.backend
                .memcpy_h2d_async(dev, off, self.pinned, 0, take, self.stream)?;
            self.backend.sync_stream(self.stream)?;
            off += take;
        }
        Ok(())
    }

    fn overwrite_f32(&mut self, dev: DeviceBuf, vals: &[f32]) -> Result<()> {
        let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
        self.overwrite_bytes(dev, bytes)
    }

    fn overwrite_linear_in_place(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        dst: &Qwen4LinearWeight,
    ) -> Result<()> {
        let (dtype, shape, mut raw) = st.read_tensor_bytes(name)?;
        if shape.len() != 2 {
            return Err(SmallTideError::InvalidModel(format!(
                "expected 2D matrix for '{name}', got {shape:?}"
            )));
        }
        let n_rows = shape[0];
        let k_cols = shape[1];
        if (n_rows, k_cols) != dst.dims() {
            return Err(SmallTideError::InvalidModel(format!(
                "reload_overlay dim mismatch for '{name}': {:?} != {:?}",
                (n_rows, k_cols),
                dst.dims()
            )));
        }
        if let Some(ref mut ov) = self.overlay {
            ov.apply_in_place(name, &dtype, n_rows, k_cols, &mut raw);
        }
        match *dst {
            Qwen4LinearWeight::F32 { w, .. } => {
                let vals: Vec<f32> = match dtype.as_str() {
                    "F32" => raw
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                    "BF16" => raw
                        .chunks_exact(2)
                        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                        .collect(),
                    other => {
                        return Err(SmallTideError::InvalidModel(format!(
                            "unsupported matrix dtype '{other}' for '{name}'"
                        )));
                    }
                };
                self.overwrite_f32(w, &vals)?;
            }
            Qwen4LinearWeight::Bf16 { w, .. } => {
                let bf16_bytes: Vec<u8> = match dtype.as_str() {
                    "BF16" => raw,
                    "F32" => {
                        let mut out = Vec::with_capacity(n_rows * k_cols * 2);
                        for c in raw.chunks_exact(4) {
                            let f = f32::from_le_bytes(c.try_into().unwrap());
                            let b = ((f.to_bits() + 0x7FFF + ((f.to_bits() >> 16) & 1)) >> 16) as u16;
                            out.extend_from_slice(&b.to_le_bytes());
                        }
                        out
                    }
                    other => {
                        return Err(SmallTideError::InvalidModel(format!(
                            "unsupported matrix dtype '{other}' for '{name}'"
                        )));
                    }
                };
                self.overwrite_bytes(w, &bf16_bytes)?;
            }
            Qwen4LinearWeight::Fp8 { w, scales: sc_dev, .. } => {
                let is_bf16 = dtype == "BF16";
                if !is_bf16 && dtype != "F32" {
                    return Err(SmallTideError::InvalidModel(format!(
                        "unsupported matrix dtype '{dtype}' for '{name}'"
                    )));
                }
                let mut fp8 = vec![0u8; n_rows * k_cols];
                let mut scales = vec![0.0f32; n_rows];
                let row_in_bytes = k_cols * if is_bf16 { 2 } else { 4 };
                let n_threads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(16);
                let rows_per = n_rows.div_ceil(n_threads).max(1);
                let raw_slice = raw.as_slice();
                std::thread::scope(|s| {
                    let mut fp8_rem = fp8.as_mut_slice();
                    let mut sc_rem = scales.as_mut_slice();
                    let mut r0 = 0usize;
                    while r0 < n_rows {
                        let take = (n_rows - r0).min(rows_per);
                        let (fp8_blk, fp8_rest) = fp8_rem.split_at_mut(take * k_cols);
                        let (sc_blk, sc_rest) = sc_rem.split_at_mut(take);
                        fp8_rem = fp8_rest;
                        sc_rem = sc_rest;
                        let start_r = r0;
                        s.spawn(move || {
                            for local_r in 0..take {
                                let r = start_r + local_r;
                                let src_row = &raw_slice[r * row_in_bytes..(r + 1) * row_in_bytes];
                                let dst_row = &mut fp8_blk[local_r * k_cols..(local_r + 1) * k_cols];
                                let mut amax = 0.0f32;
                                if is_bf16 {
                                    for c in 0..k_cols {
                                        let v = bf16_to_f32(u16::from_le_bytes([src_row[2 * c], src_row[2 * c + 1]]));
                                        amax = amax.max(v.abs());
                                    }
                                    let sc = (amax / 448.0).max(1e-12);
                                    let inv = 1.0 / sc;
                                    sc_blk[local_r] = sc;
                                    for c in 0..k_cols {
                                        let v = bf16_to_f32(u16::from_le_bytes([src_row[2 * c], src_row[2 * c + 1]]));
                                        dst_row[c] = f32_to_fp8_e4m3fn(v * inv);
                                    }
                                } else {
                                    for c in 0..k_cols {
                                        let v = f32::from_le_bytes(src_row[4 * c..4 * c + 4].try_into().unwrap());
                                        amax = amax.max(v.abs());
                                    }
                                    let sc = (amax / 448.0).max(1e-12);
                                    let inv = 1.0 / sc;
                                    sc_blk[local_r] = sc;
                                    for c in 0..k_cols {
                                        let v = f32::from_le_bytes(src_row[4 * c..4 * c + 4].try_into().unwrap());
                                        dst_row[c] = f32_to_fp8_e4m3fn(v * inv);
                                    }
                                }
                            }
                        });
                        r0 += take;
                    }
                });
                self.overwrite_bytes(w, &fp8)?;
                self.overwrite_f32(sc_dev, &scales)?;
            }
        }
        Ok(())
    }

    fn upload_f32(&mut self, vals: &[f32]) -> Result<DeviceBuf> {
        let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
        self.upload_bytes(bytes)
    }

    fn load_f32_vec(st: &mut ShardedSafetensors, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (dtype, shape, raw) = st.read_tensor_bytes(name)?;
        let vals = match dtype.as_str() {
            "F32" => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            "BF16" => raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            other => {
                return Err(SmallTideError::InvalidModel(format!(
                    "unsupported dense dtype '{other}' for '{name}'"
                )));
            }
        };
        Ok((shape, vals))
    }

    pub(crate) fn upload_tensor_f32(&mut self, st: &mut ShardedSafetensors, name: &str) -> Result<DeviceBuf> {
        let (_shape, vals) = Self::load_f32_vec(st, name)?;
        self.upload_f32(&vals)
    }

    pub(crate) fn upload_linear(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        prec: DensePrecision,
        force_f32: bool,
    ) -> Result<Qwen4LinearWeight> {
        self.upload_linear_opts(st, name, prec, force_f32, false)
    }

    pub(crate) fn upload_linear_padded16(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        prec: DensePrecision,
    ) -> Result<Qwen4LinearWeight> {
        self.upload_linear_opts(st, name, prec, false, true)
    }

    fn upload_linear_opts(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        prec: DensePrecision,
        force_f32: bool,
        pad_rows_to_16: bool,
    ) -> Result<Qwen4LinearWeight> {
        let (dtype, shape, mut raw) = st.read_tensor_bytes(name)?;
        if shape.len() != 2 {
            return Err(SmallTideError::InvalidModel(format!(
                "expected 2D matrix for '{name}', got {shape:?}"
            )));
        }
        let orig_rows = shape[0];
        let k_cols = shape[1];
        if let Some(ref mut ov) = self.overlay {
            ov.apply_in_place(name, &dtype, orig_rows, k_cols, &mut raw);
        }
        let n_rows = if pad_rows_to_16 && orig_rows % 16 != 0 {
            let padded = orig_rows.div_ceil(16) * 16;
            let elem_bytes = if dtype == "F32" { 4 } else { 2 };
            raw.resize(padded * k_cols * elem_bytes, 0);
            padded
        } else {
            orig_rows
        };

        if force_f32 || (k_cols % 16 != 0) {
            let vals: Vec<f32> = match dtype.as_str() {
                "F32" => raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
                "BF16" => raw
                    .chunks_exact(2)
                    .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect(),
                other => {
                    return Err(SmallTideError::InvalidModel(format!(
                        "unsupported matrix dtype '{other}' for '{name}'"
                    )));
                }
            };
            let w = self.upload_f32(&vals)?;
            return Ok(Qwen4LinearWeight::F32 { w, n_rows, k_cols });
        }

        match prec {
            DensePrecision::Bf16 => {
                let bf16_bytes: Vec<u8> = match dtype.as_str() {
                    "BF16" => raw,
                    "F32" => {
                        let mut out = Vec::with_capacity(n_rows * k_cols * 2);
                        for c in raw.chunks_exact(4) {
                            let f = f32::from_le_bytes(c.try_into().unwrap());
                            let b = ((f.to_bits() + 0x7FFF + ((f.to_bits() >> 16) & 1)) >> 16) as u16;
                            out.extend_from_slice(&b.to_le_bytes());
                        }
                        out
                    }
                    other => {
                        return Err(SmallTideError::InvalidModel(format!(
                            "unsupported matrix dtype '{other}' for '{name}'"
                        )));
                    }
                };
                let w = self.upload_bytes(&bf16_bytes)?;
                Ok(Qwen4LinearWeight::Bf16 { w, n_rows, k_cols })
            }
            DensePrecision::Fp8 => {
                // Per-row FP8 E4M3FN quantization (parallelized via std::thread::scope for fast load!).
                let is_bf16 = dtype == "BF16";
                if !is_bf16 && dtype != "F32" {
                    return Err(SmallTideError::InvalidModel(format!(
                        "unsupported matrix dtype '{dtype}' for '{name}'"
                    )));
                }
                let mut fp8 = vec![0u8; n_rows * k_cols];
                let mut scales = vec![0.0f32; n_rows];
                let row_in_bytes = k_cols * if is_bf16 { 2 } else { 4 };
                let n_threads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(16);
                let rows_per = n_rows.div_ceil(n_threads).max(1);
                let raw_slice = raw.as_slice();
                std::thread::scope(|s| {
                    let mut fp8_rem = fp8.as_mut_slice();
                    let mut sc_rem = scales.as_mut_slice();
                    let mut r0 = 0usize;
                    while r0 < n_rows {
                        let take = (n_rows - r0).min(rows_per);
                        let (fp8_blk, fp8_rest) = fp8_rem.split_at_mut(take * k_cols);
                        let (sc_blk, sc_rest) = sc_rem.split_at_mut(take);
                        fp8_rem = fp8_rest;
                        sc_rem = sc_rest;
                        let start_r = r0;
                        s.spawn(move || {
                            for local_r in 0..take {
                                let r = start_r + local_r;
                                let src_row = &raw_slice[r * row_in_bytes..(r + 1) * row_in_bytes];
                                let dst_row = &mut fp8_blk[local_r * k_cols..(local_r + 1) * k_cols];
                                let mut amax = 0.0f32;
                                if is_bf16 {
                                    for c in 0..k_cols {
                                        let v = bf16_to_f32(u16::from_le_bytes([src_row[2 * c], src_row[2 * c + 1]]));
                                        amax = amax.max(v.abs());
                                    }
                                    let sc = (amax / 448.0).max(1e-12);
                                    let inv = 1.0 / sc;
                                    sc_blk[local_r] = sc;
                                    for c in 0..k_cols {
                                        let v = bf16_to_f32(u16::from_le_bytes([src_row[2 * c], src_row[2 * c + 1]]));
                                        dst_row[c] = f32_to_fp8_e4m3fn(v * inv);
                                    }
                                } else {
                                    for c in 0..k_cols {
                                        let v = f32::from_le_bytes(src_row[4 * c..4 * c + 4].try_into().unwrap());
                                        amax = amax.max(v.abs());
                                    }
                                    let sc = (amax / 448.0).max(1e-12);
                                    let inv = 1.0 / sc;
                                    sc_blk[local_r] = sc;
                                    for c in 0..k_cols {
                                        let v = f32::from_le_bytes(src_row[4 * c..4 * c + 4].try_into().unwrap());
                                        dst_row[c] = f32_to_fp8_e4m3fn(v * inv);
                                    }
                                }
                            }
                        });
                        r0 += take;
                    }
                });
                let w = self.upload_bytes(&fp8)?;
                let sc_dev = self.upload_f32(&scales)?;
                Ok(Qwen4LinearWeight::Fp8 {
                    w,
                    scales: sc_dev,
                    n_rows,
                    k_cols,
                })
            }
        }
    }
}

impl<'a, B: ComputeBackend> Drop for Uploader<'a, B> {
    fn drop(&mut self) {
        let _ = self.backend.free_pinned(self.pinned);
    }
}

impl<B: ComputeBackend> Qwen4DenseWeights<B> {
    pub fn load(
        backend: Arc<B>,
        cfg: &Qwen4Config,
        model_dir: &Path,
        dense_prec: DensePrecision,
        lm_head_prec: DensePrecision,
        stream: Stream,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let mut st = ShardedSafetensors::open(model_dir)?;
        let mut up = Uploader::new(&*backend, stream)?;

        // 1. Host RAM embed_tokens [vocab_size, hidden_size] BF16 (0 VRAM!).
        let (et_dtype, et_shape, et_raw) = st.read_tensor_bytes("model.language_model.embed_tokens.weight")?;
        if et_shape != [cfg.vocab_size, cfg.hidden_size] {
            return Err(SmallTideError::InvalidModel(format!(
                "embed_tokens shape mismatch: {:?} != [{}, {}]",
                et_shape, cfg.vocab_size, cfg.hidden_size
            )));
        }
        let embed_tokens_bf16: Vec<u16> = match et_dtype.as_str() {
            "BF16" => et_raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect(),
            "F32" => et_raw
                .chunks_exact(4)
                .map(|c| {
                    let f = f32::from_le_bytes(c.try_into().unwrap());
                    ((f.to_bits() + 0x7FFF + ((f.to_bits() >> 16) & 1)) >> 16) as u16
                })
                .collect(),
            other => {
                return Err(SmallTideError::InvalidModel(format!(
                    "unsupported embed_tokens dtype '{other}'"
                )));
            }
        };

        let load_hc = |up: &mut Uploader<'_, B>, st: &mut ShardedSafetensors, pfx: &str, has_inj: bool| -> Result<Qwen4HcWeights> {
            let hc_norm = up.upload_tensor_f32(st, &format!("{pfx}.hc_norm.weight"))?;
            let down = up.upload_linear(st, &format!("{pfx}.input_mix_weight_down.weight"), dense_prec, false)?;
            let up_w = up.upload_linear(st, &format!("{pfx}.input_mix_weight_up.weight"), dense_prec, false)?;
            let inject = if has_inj {
                // Pad [4, 8192] -> [16, 8192] FP8/BF16 so it fuses into `hc.down` WMMA launch (0 extra launch!)
                Some(up.upload_linear_padded16(st, &format!("{pfx}.block_inject_weight.weight"), dense_prec)?)
            } else {
                None
            };
            Ok(Qwen4HcWeights {
                hc_norm,
                down,
                up: up_w,
                inject,
            })
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("model.language_model.layers.{l}");
            let ple = if cfg.has_ple(l) {
                let pp = format!("{lp}.ple");
                let key_proj = up.upload_linear(&mut st, &format!("{pp}.key_proj.weight"), dense_prec, false)?;
                let value_proj = up.upload_linear(&mut st, &format!("{pp}.value_proj.weight"), dense_prec, false)?;
                let norm_key = up.upload_tensor_f32(&mut st, &format!("{pp}.norm_key.weight"))?;
                let norm_query = up.upload_tensor_f32(&mut st, &format!("{pp}.norm_query.weight"))?;
                let norm_conv = up.upload_tensor_f32(&mut st, &format!("{pp}.norm_conv.weight"))?;
                let conv1d_w = up.upload_tensor_f32(&mut st, &format!("{pp}.conv1d.weight"))?;
                Some(Qwen4PleWeights {
                    key_proj,
                    value_proj,
                    norm_key,
                    norm_query,
                    norm_conv,
                    conv1d_w,
                })
            } else {
                None
            };

            let attn_hc = load_hc(&mut up, &mut st, &format!("{lp}.attn_hyper_connection"), true)?;
            let attn = match cfg.layer_kinds[l] {
                Qwen4LayerKind::LinearAttention => {
                    let ap = format!("{lp}.linear_attn");
                    Qwen4AttnWeights::Gdn(Qwen4GdnWeights {
                        in_proj_qkv: up.upload_linear(&mut st, &format!("{ap}.in_proj_qkv.weight"), dense_prec, false)?,
                        in_proj_z: up.upload_linear(&mut st, &format!("{ap}.in_proj_z.weight"), dense_prec, false)?,
                        in_proj_a: up.upload_linear(&mut st, &format!("{ap}.in_proj_a.weight"), dense_prec, false)?,
                        in_proj_b: up.upload_linear(&mut st, &format!("{ap}.in_proj_b.weight"), dense_prec, false)?,
                        conv1d_w: up.upload_tensor_f32(&mut st, &format!("{ap}.conv1d.weight"))?,
                        a_log: up.upload_tensor_f32(&mut st, &format!("{ap}.A_log"))?,
                        dt_bias: up.upload_tensor_f32(&mut st, &format!("{ap}.dt_bias"))?,
                        norm_w: up.upload_tensor_f32(&mut st, &format!("{ap}.norm.weight"))?,
                        out_proj: up.upload_linear(&mut st, &format!("{ap}.out_proj.weight"), dense_prec, false)?,
                    })
                }
                Qwen4LayerKind::FullAttention => {
                    let ap = format!("{lp}.self_attn");
                    Qwen4AttnWeights::Qsa(Qwen4QsaWeights {
                        q_proj: up.upload_linear(&mut st, &format!("{ap}.q_proj.weight"), dense_prec, false)?,
                        k_proj: up.upload_linear(&mut st, &format!("{ap}.k_proj.weight"), dense_prec, false)?,
                        v_proj: up.upload_linear(&mut st, &format!("{ap}.v_proj.weight"), dense_prec, false)?,
                        o_proj: up.upload_linear(&mut st, &format!("{ap}.o_proj.weight"), dense_prec, false)?,
                        q_norm: up.upload_tensor_f32(&mut st, &format!("{ap}.q_norm.weight"))?,
                        k_norm: up.upload_tensor_f32(&mut st, &format!("{ap}.k_norm.weight"))?,
                        index_qk_proj: up.upload_linear(&mut st, &format!("{ap}.indexer.index_qk_proj.weight"), dense_prec, false)?,
                        index_q_ln: up.upload_tensor_f32(&mut st, &format!("{ap}.indexer.q_layernorm.weight"))?,
                        index_k_ln: up.upload_tensor_f32(&mut st, &format!("{ap}.indexer.k_layernorm.weight"))?,
                    })
                }
            };
            let mlp_hc = load_hc(&mut up, &mut st, &format!("{lp}.mlp_hyper_connection"), true)?;
            let mp = format!("{lp}.mlp");
            let router_f32 = std::env::var("SMALLTIDE_QWEN4_ROUTER_F32")
                .map_or(false, |v| v.trim() == "1");
            let router_w = up.upload_linear(&mut st, &format!("{mp}.gate.weight"), dense_prec, router_f32)?;
            let shared_gate_proj = up.upload_linear(&mut st, &format!("{mp}.shared_expert.gate_proj.weight"), dense_prec, false)?;
            let shared_up_proj = up.upload_linear(&mut st, &format!("{mp}.shared_expert.up_proj.weight"), dense_prec, false)?;
            let shared_down_proj = up.upload_linear(&mut st, &format!("{mp}.shared_expert.down_proj.weight"), dense_prec, false)?;
            // Pad [1, 2048] -> [16, 2048] FP8/BF16 so it fuses with shared_gate + shared_up in 1 WMMA launch!
            let shared_expert_gate = up.upload_linear_padded16(&mut st, &format!("{mp}.shared_expert_gate.weight"), dense_prec)?;

            layers.push(Qwen4LayerWeights {
                ple,
                attn_hc,
                attn,
                mlp_hc,
                router_w,
                shared_gate_proj,
                shared_up_proj,
                shared_down_proj,
                shared_expert_gate,
            });
        }

        let final_hc_mixer = load_hc(&mut up, &mut st, "model.language_model.hyper_connection_mixer", false)?;
        let lm_head = up.upload_linear(&mut st, "lm_head.weight", lm_head_prec, false)?;
        let vram_bytes = up.vram_bytes;
        if let Some(ref ov) = up.overlay {
            eprintln!(
                "[qwen4-overlay] Applied {}/{} LoRA deltas from {} in {:.0} ms",
                ov.applied,
                ov.deltas.len(),
                ov.path.display(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        let overlay_path = up.overlay.as_ref().map(|ov| ov.path.display().to_string());
        let overlay_has_pre = up.overlay.as_ref().is_some_and(|ov| ov.has_pre());
        drop(up);

        eprintln!(
            "[qwen4-weights] Loaded 40 dense layers ({:?}) + lm_head ({:?}) in {:.2}s: {:.2} GiB VRAM (+ {:.0} MiB RAM embed_tokens)",
            dense_prec,
            lm_head_prec,
            t0.elapsed().as_secs_f64(),
            vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            (embed_tokens_bf16.len() * 2) as f64 / (1024.0 * 1024.0),
        );

        Ok(Self {
            backend,
            embed_tokens_bf16,
            hidden_size: cfg.hidden_size,
            vocab_size: cfg.vocab_size,
            layers,
            final_hc_mixer,
            lm_head,
            vram_bytes,
            overlay_path,
            overlay_has_pre,
        })
    }

    /// Hot-reloads all Tsuki target projections (`AttnOut` + `SharedDown` across all 40 layers)
    /// directly in-place on GPU from the base checkpoint + optional overlay (`None` / `"none"` = base).
    /// Zero VRAM reallocation, zero MoE expert cache eviction, ~4–5s total!
    pub fn reload_overlay(
        &mut self,
        cfg: &Qwen4Config,
        model_dir: &Path,
        stream: Stream,
        overlay_spec: Option<&str>,
    ) -> Result<Qwen4OverlayReloadReport> {
        let t0 = Instant::now();
        let mut st = ShardedSafetensors::open(model_dir)?;
        let pinned = self.backend.alloc_pinned(32 * 1024 * 1024)?;
        let overlay = Qwen4OverlayDeltas::from_spec(overlay_spec)?;
        let mut up = Uploader {
            backend: &*self.backend,
            pinned,
            stream,
            vram_bytes: 0,
            overlay,
        };
        // Gate / query matrices are only re-read when the old or the new overlay touches them.
        let new_has_pre = up.overlay.as_ref().is_some_and(|ov| ov.has_pre());
        let reload_pre = new_has_pre || self.overlay_has_pre;
        let mut reloaded_targets = 0usize;
        for l in 0..self.layers.len().min(cfg.num_hidden_layers) {
            let lp = format!("model.language_model.layers.{l}");
            match &self.layers[l].attn {
                Qwen4AttnWeights::Gdn(g) => {
                    let key = format!("{lp}.linear_attn.out_proj.weight");
                    up.overwrite_linear_in_place(&mut st, &key, &g.out_proj)?;
                    if reload_pre {
                        let z_key = format!("{lp}.linear_attn.in_proj_z.weight");
                        up.overwrite_linear_in_place(&mut st, &z_key, &g.in_proj_z)?;
                    }
                }
                Qwen4AttnWeights::Qsa(q) => {
                    let key = format!("{lp}.self_attn.o_proj.weight");
                    up.overwrite_linear_in_place(&mut st, &key, &q.o_proj)?;
                    // Experimental Tsuki `v_proj` targets: always restore/apply so a reload to base clears them.
                    let v_key = format!("{lp}.self_attn.v_proj.weight");
                    up.overwrite_linear_in_place(&mut st, &v_key, &q.v_proj)?;
                    if reload_pre {
                        let q_key = format!("{lp}.self_attn.q_proj.weight");
                        up.overwrite_linear_in_place(&mut st, &q_key, &q.q_proj)?;
                    }
                }
            }
            reloaded_targets += 1;
            let sh_key = format!("{lp}.mlp.shared_expert.down_proj.weight");
            up.overwrite_linear_in_place(&mut st, &sh_key, &self.layers[l].shared_down_proj)?;
            reloaded_targets += 1;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (overlay_path, applied, total_keys) = match &up.overlay {
            Some(ov) => (
                Some(ov.path.display().to_string()),
                ov.applied,
                ov.deltas.len(),
            ),
            None => (None, 0, 0),
        };
        drop(up);
        self.overlay_path = overlay_path.clone();
        self.overlay_has_pre = new_has_pre;
        if let Some(ref p) = overlay_path {
            eprintln!(
                "[qwen4-overlay] Hot-reloaded {applied}/{total_keys} LoRA deltas ({reloaded_targets} dense targets) from {p} in {elapsed_ms:.0} ms"
            );
        } else {
            eprintln!(
                "[qwen4-overlay] Hot-reloaded clean base weights ({reloaded_targets} dense targets, overlay cleared) in {elapsed_ms:.0} ms"
            );
        }
        Ok(Qwen4OverlayReloadReport {
            overlay_path,
            applied,
            total_keys,
            reloaded_targets,
            elapsed_ms,
        })
    }

    /// Fills `out [tokens.len() * hidden_size]` f32 from Host RAM BF16 `embed_tokens`.
    pub fn lookup_embeddings(&self, tokens: &[u32], out: &mut [f32]) {
        let h = self.hidden_size;
        for (r, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(self.vocab_size - 1);
            let src = &self.embed_tokens_bf16[tid * h..(tid + 1) * h];
            let dst = &mut out[r * h..(r + 1) * h];
            for (d, &b) in dst.iter_mut().zip(src.iter()) {
                *d = bf16_to_f32(b);
            }
        }
    }
}

impl<B: ComputeBackend> Drop for Qwen4DenseWeights<B> {
    fn drop(&mut self) {
        let b = &*self.backend;
        let free_hc = |hc: &Qwen4HcWeights| {
            let _ = b.free_device(hc.hc_norm);
            hc.down.free(b);
            hc.up.free(b);
            if let Some(ref inj) = hc.inject {
                inj.free(b);
            }
        };
        for l in &self.layers {
            if let Some(ref ple) = l.ple {
                ple.key_proj.free(b);
                ple.value_proj.free(b);
                let _ = b.free_device(ple.norm_key);
                let _ = b.free_device(ple.norm_query);
                let _ = b.free_device(ple.norm_conv);
                let _ = b.free_device(ple.conv1d_w);
            }
            free_hc(&l.attn_hc);
            match &l.attn {
                Qwen4AttnWeights::Gdn(g) => {
                    g.in_proj_qkv.free(b);
                    g.in_proj_z.free(b);
                    g.in_proj_a.free(b);
                    g.in_proj_b.free(b);
                    let _ = b.free_device(g.conv1d_w);
                    let _ = b.free_device(g.a_log);
                    let _ = b.free_device(g.dt_bias);
                    let _ = b.free_device(g.norm_w);
                    g.out_proj.free(b);
                }
                Qwen4AttnWeights::Qsa(q) => {
                    q.q_proj.free(b);
                    q.k_proj.free(b);
                    q.v_proj.free(b);
                    q.o_proj.free(b);
                    let _ = b.free_device(q.q_norm);
                    let _ = b.free_device(q.k_norm);
                    q.index_qk_proj.free(b);
                    let _ = b.free_device(q.index_q_ln);
                    let _ = b.free_device(q.index_k_ln);
                }
            }
            free_hc(&l.mlp_hc);
            l.router_w.free(b);
            l.shared_gate_proj.free(b);
            l.shared_up_proj.free(b);
            l.shared_down_proj.free(b);
            l.shared_expert_gate.free(b);
        }
        free_hc(&self.final_hc_mixer);
        self.lm_head.free(b);
    }
}
