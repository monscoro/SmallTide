//! DFlash 2 block-diffusion drafter for Qwen4-35B-A3B (`RadixArk/Qwen4-35B-A3B-Dflash2`):
//! - 5 sliding-window (2048) GQA layers (`D=2048, HQ=16, HK=2, HD=128, FF=6144, theta=1e7`)
//! - 5 target taps (`target_layer_ids = [19, 23, 27, 31, 35]`) projected via `fc [2048, 5*2048]`
//! - 2-tap grouped dynamic causal conv (`conv_group_size=16`, `proj_out=512`) around attn & MLP
//! - Rank-256 pairwise candidate selector over target `lm_head`'s exact Top-16 candidates
//! - Memory optimized for 16 GB cards: FP8 backbone (`~256 MiB` VRAM) + 2064-slot FP8 KV ring
//!   (`~10 MiB` VRAM); both BF16 codebooks (`242 MiB`) stay in ordinary Host RAM (0 VRAM)!

use crate::kv_pager::{d2h_via_pinned, h2d_via_pinned};
use crate::weights::{quantize_raw_to_nvfp4_rowmajor, Nvfp4DenseConfig, Qwen4DenseWeights};
use smalltide_core::backend::{GemvSegment, Nvfp4GemvSegment};
use smalltide_core::{ComputeBackend, DeviceBuf, PinnedBuf, Result, SmallTideError, Stream};
use smalltide_io::dense_loader::{read_f32_vec, read_fp8_matrix, read_raw_bytes};
use smalltide_io::quant::bf16_to_f32;
use smalltide_io::safetensors::inspect_safetensors_header;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

pub const QWEN4_DFLASH_BLOCK: usize = 8;
pub const QWEN4_DFLASH_TAP_LAYERS: [usize; 5] = [19, 23, 27, 31, 35];

const NUM_LAYERS: usize = 5;
const D: usize = 2048;
const HQ: usize = 16;
const HK: usize = 2;
const HD: usize = 128;
const FF: usize = 6144;
const CONV_G: usize = 16;
const CONV_GROUPS: usize = D / CONV_G; // 128
const CONV_PROJ_OUT: usize = 2 * 2 * CONV_GROUPS; // 512
const WINDOW: usize = 2048;
const RING: usize = WINDOW + 16;
const MAX_ATTN_SPLITS: usize = 64;
const THETA: f32 = 10_000_000.0;
const EPS: f32 = 1e-6;
const MASK_TOKEN_ID: usize = 248_077;
const R: usize = 256;
const TOP_K: usize = 16;

struct Fp8Mat {
    data: DeviceBuf,
    row_scales: DeviceBuf,
    n_rows: usize,
    k_cols: usize,
}

impl Fp8Mat {
    #[inline]
    fn seg(&self, x: DeviceBuf, y: DeviceBuf) -> GemvSegment {
        GemvSegment {
            w: self.data,
            row_scales: Some(self.row_scales),
            x,
            y,
            n_rows: self.n_rows,
            k_cols: self.k_cols,
            is_bf16: false,
        }
    }

    fn free<B: ComputeBackend>(&self, b: &B) {
        let _ = b.free_device(self.data);
        let _ = b.free_device(self.row_scales);
    }
}

enum DFlash2Mat {
    Fp8(Fp8Mat),
    Nvfp4 {
        w: DeviceBuf,
        scales: DeviceBuf,
        row_outer: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
}

impl DFlash2Mat {
    #[inline]
    fn is_nvfp4(&self) -> bool {
        matches!(self, Self::Nvfp4 { .. })
    }

    #[inline]
    fn dims(&self) -> (usize, usize) {
        match *self {
            Self::Fp8(ref m) => (m.n_rows, m.k_cols),
            Self::Nvfp4 { n_rows, k_cols, .. } => (n_rows, k_cols),
        }
    }

    #[inline]
    fn free<B: ComputeBackend>(&self, b: &B) {
        match *self {
            Self::Fp8(ref m) => m.free(b),
            Self::Nvfp4 { w, scales, row_outer, .. } => {
                let _ = b.free_device(w);
                let _ = b.free_device(scales);
                let _ = b.free_device(row_outer);
            }
        }
    }

    fn matmul_multi<B: ComputeBackend>(
        b: &B,
        items: &[(&DFlash2Mat, DeviceBuf, DeviceBuf)],
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if items.iter().all(|(m, _, _)| m.is_nvfp4()) {
            let x0 = items[0].1;
            let k0 = items[0].0.dims().1;
            let same_x = items.len() <= 4 && items.iter().all(|(m, x, _)| *x == x0 && m.dims().1 == k0);
            if same_x {
                let mut segs = Vec::with_capacity(items.len());
                for &(m, x, y) in items {
                    if let DFlash2Mat::Nvfp4 { w, scales, row_outer, n_rows, k_cols } = *m {
                        segs.push(Nvfp4GemvSegment {
                            w, scales, row_outer, x, y, n_rows, k_cols, y_stride: n_rows, y_bf16: false,
                        });
                    }
                }
                let ok = b.nvfp4_dense_multi_rows(&segs, rows, false, stream)?;
                if ok { return Ok(()); }
            }
            for &(m, x, y) in items {
                if let DFlash2Mat::Nvfp4 { w, scales, row_outer, n_rows, k_cols } = *m {
                    let sg = Nvfp4GemvSegment {
                        w, scales, row_outer, x, y, n_rows, k_cols, y_stride: n_rows, y_bf16: false,
                    };
                    let ok = b.nvfp4_dense_multi_rows(&[sg], rows, false, stream)?;
                    if !ok {
                        return Err(SmallTideError::InvalidModel(format!("DFlash2 NVFP4 failed rows={rows} n={n_rows} k={k_cols}")));
                    }
                }
            }
            return Ok(());
        }
        if rows > 32 && !items.is_empty() {
            let x0 = items[0].1;
            let k0 = items[0].0.dims().1;
            let same_x = items.len() >= 2 && items.iter().all(|(m, x, _)| *x == x0 && m.dims().1 == k0);
            if same_x {
                let mut outs = Vec::with_capacity(items.len());
                for &(m, _, y) in items {
                    if let DFlash2Mat::Fp8(ref fm) = *m {
                        outs.push((y, fm.data, fm.row_scales, fm.n_rows));
                    }
                }
                return b.gemm_fp8_multi_rows(x0, &outs, rows, k0, stream);
            }
            for &(m, x, y) in items {
                if let DFlash2Mat::Fp8(ref fm) = *m {
                    b.gemm_fp8_rows(y, x, fm.data, fm.row_scales, rows, fm.n_rows, fm.k_cols, stream)?;
                }
            }
            return Ok(());
        }
        let mut segs = Vec::with_capacity(items.len());
        for &(m, x, y) in items {
            if let DFlash2Mat::Fp8(ref fm) = *m {
                segs.push(fm.seg(x, y));
            }
        }
        b.gemv_multi_rows(&segs, rows, stream)
    }

    fn matmul_swiglu<B: ComputeBackend>(
        &self,
        b: &B,
        y: DeviceBuf,
        g: DeviceBuf,
        u: DeviceBuf,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        match *self {
            Self::Fp8(ref fm) => b.gemm_fp8_swiglu_rows(y, g, u, fm.data, fm.row_scales, rows, fm.n_rows, fm.k_cols, stream),
            Self::Nvfp4 { w, scales, row_outer, n_rows, k_cols } => {
                b.silu_mul(g, g, u, rows * k_cols, stream)?;
                let sg = Nvfp4GemvSegment {
                    w, scales, row_outer, x: g, y, n_rows, k_cols, y_stride: n_rows, y_bf16: false,
                };
                let ok = b.nvfp4_dense_multi_rows(&[sg], rows, false, stream)?;
                if !ok {
                    return Err(SmallTideError::InvalidModel(format!("DFlash2 NVFP4 down failed rows={rows} n={n_rows} k={k_cols}")));
                }
                Ok(())
            }
        }
    }
}

struct DFlash2LayerKv {
    kc: DeviceBuf,
    ks: DeviceBuf,
    vc: DeviceBuf,
    vs: DeviceBuf,
}

/// Host-RAM snapshot of one lane's 5-layer DFlash2 sliding-window FP8 KV ring (`~5.3 MiB`).
pub struct DFlash2KvSnapshot {
    pub data: Vec<u8>,
}

impl DFlash2KvSnapshot {
    pub fn host_bytes(&self) -> usize {
        self.data.len()
    }
}

struct DFlash2Layer {
    in_ln: DeviceBuf,
    post_ln: DeviceBuf,
    attn_conv_base: DeviceBuf,
    attn_conv_proj: Fp8Mat,
    mlp_conv_base: DeviceBuf,
    mlp_conv_proj: Fp8Mat,
    q: DFlash2Mat,
    k: DFlash2Mat,
    v: DFlash2Mat,
    o: DFlash2Mat,
    gate: DFlash2Mat,
    up: DFlash2Mat,
    down: DFlash2Mat,
    q_norm: DeviceBuf,
    k_norm: DeviceBuf,
    /// Per-lane sliding-window FP8 KV rings (`len == num_lanes`).
    kv_lanes: Vec<DFlash2LayerKv>,
}

struct Scratch {
    anchor_in: DeviceBuf,
    res: DeviceBuf,
    xn: DeviceBuf,
    xn_conv: DeviceBuf,
    tmp: DeviceBuf,
    conv_coeff: DeviceBuf,
    q: DeviceBuf,
    kb: DeviceBuf,
    vb: DeviceBuf,
    att: DeviceBuf,
    part_o: DeviceBuf,
    part_m: DeviceBuf,
    part_l: DeviceBuf,
    g: DeviceBuf,
    u: DeviceBuf,
    ctx_c: DeviceBuf,
    ctx_tmp: DeviceBuf,
    ctx_k: DeviceBuf,
    ctx_v: DeviceBuf,
    base: DeviceBuf,
    part_val: DeviceBuf,
    part_idx: DeviceBuf,
    sel_out: DeviceBuf,
    topk_val: DeviceBuf,
    topk_idx: DeviceBuf,
    h_proj: DeviceBuf,
    // Wave 5B batched scratch (`B * m_width <= 32`, `B * (m_width - 1) <= 28`)
    batch_hb: DeviceBuf,
    batch_sel_out: DeviceBuf,
    batch_topk_val: DeviceBuf,
    batch_topk_idx: DeviceBuf,
    batch_h_proj: DeviceBuf,
    sel_gpu_out: DeviceBuf,
    sel_gpu_ids: DeviceBuf,
    sel_gpu_confs: DeviceBuf,
    sel_samp_out: DeviceBuf,
    sel_anchors_dev: DeviceBuf,
    sel_anchors_pinned: PinnedBuf,
    pos_ring: std::sync::atomic::AtomicUsize,
    pinned: PinnedBuf,
}

pub struct Qwen4DFlash2Drafter<B: ComputeBackend> {
    backend: Arc<B>,
    fc: [DFlash2Mat; 5],
    hidden_norm: DeviceBuf,
    layers: Vec<DFlash2Layer>,
    norm_w: DeviceBuf,
    mask_embed_gpu: DeviceBuf,
    sel_hidden_proj: Fp8Mat,
    pred_cb: Vec<u8>,
    succ_cb: Vec<u8>,
    pred_cb_dev: Option<DeviceBuf>,
    succ_cb_dev: Option<DeviceBuf>,
    vocab: usize,
    chunk: usize,
    sc: Scratch,
    pub vram_bytes: usize,
}

impl<B: ComputeBackend> Qwen4DFlash2Drafter<B> {
    pub fn load(
        backend: Arc<B>,
        dir: &Path,
        dense: &Qwen4DenseWeights<B>,
        vocab: usize,
        chunk: usize,
        num_lanes: usize,
        stream: Stream,
    ) -> Result<Self> {
        let num_lanes = num_lanes.max(1);
        let st_path = if dir.is_file() {
            dir.to_path_buf()
        } else {
            dir.join("model.safetensors")
        };
        let hdr = inspect_safetensors_header(&st_path)?;
        let base = 8u64 + hdr.header_len;
        let mut f = File::open(&st_path)?;
        let pinned_up = backend.alloc_pinned(32 * 1024 * 1024)?;
        let mut vram = 0usize;

        let upload_bytes = |bytes: &[u8], vram: &mut usize| -> Result<DeviceBuf> {
            let dev = backend.alloc_device(bytes.len().max(16))?;
            *vram += bytes.len().max(16);
            let mut off = 0usize;
            while off < bytes.len() {
                let take = (bytes.len() - off).min(pinned_up.size_bytes);
                unsafe {
                    let dst = backend.pinned_as_mut_slice(pinned_up)?;
                    dst[..take].copy_from_slice(&bytes[off..off + take]);
                }
                backend.memcpy_h2d_async(dev, off, pinned_up, 0, take, stream)?;
                backend.sync_stream(stream)?;
                off += take;
            }
            Ok(dev)
        };
        let upload_f32 = |vals: &[f32], vram: &mut usize| -> Result<DeviceBuf> {
            let raw = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
            upload_bytes(raw, vram)
        };
        let load_vec = |f: &mut File, name: &str, vram: &mut usize| -> Result<DeviceBuf> {
            let v = read_f32_vec(f, &hdr, base, name)?;
            upload_f32(&v, vram)
        };
        let use_nvfp4 = Nvfp4DenseConfig::from_env_for_backend(&*backend).dflash2 && backend.supports_nvfp4_dense();
        if use_nvfp4 {
            eprintln!("[qwen4-dflash2] loading fc + 5L (q,k,v,o,gate,up,down) in zero-duplication NVFP4");
        }
        let load_fp8 = |f: &mut File, name: &str, vram: &mut usize| -> Result<Fp8Mat> {
            let m = read_fp8_matrix(f, &hdr, base, name)?;
            let data = upload_bytes(&m.data, vram)?;
            let row_scales = upload_f32(&m.row_scales, vram)?;
            Ok(Fp8Mat {
                data,
                row_scales,
                n_rows: m.n_rows,
                k_cols: m.k_cols,
            })
        };

        let load_mat = |f: &mut File, name: &str, vram: &mut usize| -> Result<DFlash2Mat> {
            if use_nvfp4 {
                let info = hdr.tensors.get(name).ok_or_else(|| SmallTideError::InvalidModel(format!("missing tensor '{name}'")))?;
                if info.shape.len() == 2 && info.shape[1] % 64 == 0 && info.shape[0] % 32 == 0 && (info.dtype == "BF16" || info.dtype == "F32") {
                    let raw = read_raw_bytes(f, &hdr, base, name)?;
                    let (n_rows, k_cols) = (info.shape[0], info.shape[1]);
                    let (w_q, w_s, row_outer) = quantize_raw_to_nvfp4_rowmajor(&raw, info.dtype == "BF16", n_rows, k_cols);
                    let w = upload_bytes(&w_q, vram)?;
                    let scales = upload_bytes(&w_s, vram)?;
                    let row_outer = upload_f32(&row_outer, vram)?;
                    return Ok(DFlash2Mat::Nvfp4 { w, scales, row_outer, n_rows, k_cols });
                }
            }
            Ok(DFlash2Mat::Fp8(load_fp8(f, name, vram)?))
        };

        // Split `fc.weight [D, 5*D]` into 5 `[D, D]` blocks (NVFP4 or FP8).
        let fc: [DFlash2Mat; 5] = if use_nvfp4 {
            let info = hdr.tensors.get("fc.weight").ok_or_else(|| SmallTideError::InvalidModel("missing fc.weight".into()))?;
            let is_bf16 = info.dtype == "BF16";
            let eb = if is_bf16 { 2 } else { 4 };
            let raw = read_raw_bytes(&mut f, &hdr, base, "fc.weight")?;
            let mut fc_vec = Vec::with_capacity(5);
            for t in 0..5 {
                let mut sub = vec![0u8; D * D * eb];
                for r in 0..D {
                    let s0 = (r * (5 * D) + t * D) * eb;
                    sub[r * D * eb..(r + 1) * D * eb].copy_from_slice(&raw[s0..s0 + D * eb]);
                }
                let (w_q, w_s, row_outer) = quantize_raw_to_nvfp4_rowmajor(&sub, is_bf16, D, D);
                let w = upload_bytes(&w_q, &mut vram)?;
                let scales = upload_bytes(&w_s, &mut vram)?;
                let row_outer = upload_f32(&row_outer, &mut vram)?;
                fc_vec.push(DFlash2Mat::Nvfp4 { w, scales, row_outer, n_rows: D, k_cols: D });
            }
            fc_vec.try_into().ok().unwrap()
        } else {
            let fc_full = read_fp8_matrix(&mut f, &hdr, base, "fc.weight")?;
            if fc_full.n_rows != D || fc_full.k_cols != 5 * D {
                return Err(SmallTideError::InvalidModel(format!(
                    "Qwen4 DFlash2 fc.weight shape [{}, {}] != [{}, {}]",
                    fc_full.n_rows, fc_full.k_cols, D, 5 * D
                )));
            }
            let mut fc_vec = Vec::with_capacity(5);
            for t in 0..5 {
                let mut sub = vec![0u8; D * D];
                for r in 0..D {
                    let src = &fc_full.data[r * (5 * D) + t * D..r * (5 * D) + (t + 1) * D];
                    sub[r * D..(r + 1) * D].copy_from_slice(src);
                }
                let data = upload_bytes(&sub, &mut vram)?;
                let row_scales = upload_f32(&fc_full.row_scales, &mut vram)?;
                fc_vec.push(DFlash2Mat::Fp8(Fp8Mat { data, row_scales, n_rows: D, k_cols: D }));
            }
            fc_vec.try_into().ok().unwrap()
        };

        let hidden_norm = load_vec(&mut f, "hidden_norm.weight", &mut vram)?;
        let norm_w = load_vec(&mut f, "norm.weight", &mut vram)?;

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for l in 0..NUM_LAYERS {
            let p = format!("layers.{l}");
            let in_ln = load_vec(&mut f, &format!("{p}.input_layernorm.weight"), &mut vram)?;
            let post_ln = load_vec(&mut f, &format!("{p}.post_attention_layernorm.weight"), &mut vram)?;
            let attn_conv_base = load_vec(&mut f, &format!("{p}.attention_conv.base_kernel"), &mut vram)?;
            let attn_conv_proj = load_fp8(&mut f, &format!("{p}.attention_conv.kernel_projection.weight"), &mut vram)?;
            let mlp_conv_base = load_vec(&mut f, &format!("{p}.mlp_conv.base_kernel"), &mut vram)?;
            let mlp_conv_proj = load_fp8(&mut f, &format!("{p}.mlp_conv.kernel_projection.weight"), &mut vram)?;
            let q = load_mat(&mut f, &format!("{p}.self_attn.q_proj.weight"), &mut vram)?;
            let k = load_mat(&mut f, &format!("{p}.self_attn.k_proj.weight"), &mut vram)?;
            let v = load_mat(&mut f, &format!("{p}.self_attn.v_proj.weight"), &mut vram)?;
            let o = load_mat(&mut f, &format!("{p}.self_attn.o_proj.weight"), &mut vram)?;
            let gate = load_mat(&mut f, &format!("{p}.mlp.gate_proj.weight"), &mut vram)?;
            let up = load_mat(&mut f, &format!("{p}.mlp.up_proj.weight"), &mut vram)?;
            let down = load_mat(&mut f, &format!("{p}.mlp.down_proj.weight"), &mut vram)?;
            let q_norm = load_vec(&mut f, &format!("{p}.self_attn.q_norm.weight"), &mut vram)?;
            let k_norm = load_vec(&mut f, &format!("{p}.self_attn.k_norm.weight"), &mut vram)?;

            let mut kv_lanes = Vec::with_capacity(num_lanes);
            for _ in 0..num_lanes {
                let kc = backend.alloc_device(RING * HK * HD)?;
                let ks = backend.alloc_device(RING * HK * 4)?;
                let vc = backend.alloc_device(RING * HK * HD)?;
                let vs = backend.alloc_device(RING * HK * 4)?;
                vram += RING * HK * (2 * HD + 8);
                kv_lanes.push(DFlash2LayerKv { kc, ks, vc, vs });
            }

            layers.push(DFlash2Layer {
                in_ln,
                post_ln,
                attn_conv_base,
                attn_conv_proj,
                mlp_conv_base,
                mlp_conv_proj,
                q,
                k,
                v,
                o,
                gate,
                up,
                down,
                q_norm,
                k_norm,
                kv_lanes,
            });
        }

        let sel_hidden_proj = load_fp8(&mut f, "candidate_selector.hidden_projection.weight", &mut vram)?;
        let pred_cb = read_raw_bytes(&mut f, &hdr, base, "candidate_selector.predecessor_codebook")?;
        let succ_cb = read_raw_bytes(&mut f, &hdr, base, "candidate_selector.successor_codebook")?;

        // Upload 7 repeated mask embeddings from target `embed_tokens[MASK_TOKEN_ID]` -> 1 D2D copy per draft!
        let mut mask_f32 = vec![0.0f32; D];
        dense.lookup_embeddings(&[MASK_TOKEN_ID as u32], &mut mask_f32);
        let mut mask_7x = Vec::with_capacity((QWEN4_DFLASH_BLOCK - 1) * D);
        for _ in 1..QWEN4_DFLASH_BLOCK {
            mask_7x.extend_from_slice(&mask_f32);
        }
        let mask_embed_gpu = upload_f32(&mask_7x, &mut vram)?;

        let _ = backend.free_pinned(pinned_up);

        let num_topk_blocks = vocab.div_ceil(4096).max(1);
        let topk_val_bytes = (QWEN4_DFLASH_BLOCK - 1) * TOP_K * 4;
        let topk_idx_bytes = (QWEN4_DFLASH_BLOCK - 1) * TOP_K * 4;
        let h_proj_bytes = (QWEN4_DFLASH_BLOCK - 1) * R * 4;
        let sel_out = backend.alloc_device(topk_val_bytes + topk_idx_bytes + h_proj_bytes)?;
        vram += topk_val_bytes + topk_idx_bytes + h_proj_bytes;
        let topk_val = sel_out.slice(0, topk_val_bytes);
        let topk_idx = sel_out.slice(topk_val_bytes, topk_idx_bytes);
        let h_proj = sel_out.slice(topk_val_bytes + topk_idx_bytes, h_proj_bytes);

        let b_max_rows = 64usize;
        let b_max_draft = 56usize;
        let b_ctx = chunk.max(b_max_rows);
        let b_tv_bytes = b_max_draft * TOP_K * 4;
        let b_ti_bytes = b_max_draft * TOP_K * 4;
        let b_hp_bytes = b_max_draft * R * 4;
        let batch_sel_out = backend.alloc_device(b_tv_bytes + b_ti_bytes + b_hp_bytes)?;
        vram += b_tv_bytes + b_ti_bytes + b_hp_bytes;
        let batch_topk_val = batch_sel_out.slice(0, b_tv_bytes);
        let batch_topk_idx = batch_sel_out.slice(b_tv_bytes, b_ti_bytes);
        let batch_h_proj = batch_sel_out.slice(b_tv_bytes + b_ti_bytes, b_hp_bytes);

        let sel_gpu_out = backend.alloc_device(2 * b_max_draft * 4)?;
        vram += 2 * b_max_draft * 4;
        let sel_gpu_ids = sel_gpu_out.slice(0, b_max_draft * 4);
        let sel_gpu_confs = sel_gpu_out.slice(b_max_draft * 4, b_max_draft * 4);
        let sel_samp_bytes = (2 * (QWEN4_DFLASH_BLOCK - 1) + 2 * (QWEN4_DFLASH_BLOCK - 1) * TOP_K) * 4;
        let sel_samp_out = backend.alloc_device(sel_samp_bytes)?;
        vram += sel_samp_bytes;
        let mut a = |n: usize| -> Result<DeviceBuf> {
            let b = backend.alloc_device(n * 4)?;
            vram += n * 4;
            Ok(b)
        };

        let sc = Scratch {
            anchor_in: a(8 * D)?,
            res: a(b_max_rows * D)?,
            xn: a(b_max_rows * D)?,
            xn_conv: a(b_max_rows * D)?,
            tmp: a(b_max_rows * D)?,
            conv_coeff: a(b_max_rows * CONV_PROJ_OUT)?,
            q: a(b_max_rows * HQ * HD)?,
            kb: a(b_max_rows * HK * HD)?,
            vb: a(b_max_rows * HK * HD)?,
            att: a(b_max_rows * HQ * HD)?,
            part_o: a((QWEN4_DFLASH_BLOCK * MAX_ATTN_SPLITS).max(b_max_rows * 16) * HQ * HD)?,
            part_m: a((QWEN4_DFLASH_BLOCK * MAX_ATTN_SPLITS).max(b_max_rows * 16) * HQ)?,
            part_l: a((QWEN4_DFLASH_BLOCK * MAX_ATTN_SPLITS).max(b_max_rows * 16) * HQ)?,
            g: a(b_max_rows * FF)?,
            u: a(b_max_rows * FF)?,
            ctx_c: a(b_ctx * D)?,
            ctx_tmp: a(b_ctx * D)?,
            ctx_k: a(b_ctx * HK * HD)?,
            ctx_v: a(b_ctx * HK * HD)?,
            base: a((QWEN4_DFLASH_BLOCK - 1) * vocab)?,
            part_val: a((QWEN4_DFLASH_BLOCK - 1) * num_topk_blocks * TOP_K)?,
            part_idx: a((QWEN4_DFLASH_BLOCK - 1) * num_topk_blocks * TOP_K)?,
            sel_out,
            topk_val,
            topk_idx,
            h_proj,
            batch_hb: a(b_max_draft * D)?,
            batch_sel_out,
            batch_topk_val,
            batch_topk_idx,
            batch_h_proj,
            sel_gpu_out,
            sel_gpu_ids,
            sel_gpu_confs,
            sel_samp_out,
            sel_anchors_dev: a(32)?,
            sel_anchors_pinned: backend.alloc_pinned(128 + 64 * 64)?,
            pos_ring: std::sync::atomic::AtomicUsize::new(0),
            pinned: backend.alloc_pinned(8 * D * 4)?,
        };

        let gpu_sel_env = std::env::var("SMALLTIDE_DFLASH_GPU_SEL").map_or(true, |v| v.trim() != "0");
        let vram_total = backend.device_info().map(|d| d.total_vram_bytes).unwrap_or(0);
        let (pred_cb_dev, succ_cb_dev) = if gpu_sel_env
            && backend.supports_dflash2_gpu_select_chain()
            && vram_total >= 32 * 1024 * 1024 * 1024
        {
            let p_dev = backend.alloc_device(pred_cb.len())?;
            let s_dev = backend.alloc_device(succ_cb.len())?;
            h2d_via_pinned(&*backend, p_dev, 0, &pred_cb, sc.pinned, stream)?;
            h2d_via_pinned(&*backend, s_dev, 0, &succ_cb, sc.pinned, stream)?;
            vram += pred_cb.len() + succ_cb.len();
            eprintln!(
                "[qwen4-dflash2] Loaded 5L {} drafter: {:.1} MiB VRAM (GPU codebook selector ON: +{:.0} MiB VRAM)",
                if use_nvfp4 { "NVFP4" } else { "FP8" },
                vram as f64 / (1024.0 * 1024.0),
                (pred_cb.len() + succ_cb.len()) as f64 / (1024.0 * 1024.0),
            );
            (Some(p_dev), Some(s_dev))
        } else {
            eprintln!(
                "[qwen4-dflash2] Loaded 5L {} drafter: {:.1} MiB VRAM (+ {:.0} MiB RAM codebooks)",
                if use_nvfp4 { "NVFP4" } else { "FP8" },
                vram as f64 / (1024.0 * 1024.0),
                (pred_cb.len() + succ_cb.len()) as f64 / (1024.0 * 1024.0),
            );
            (None, None)
        };

        Ok(Self {
            backend,
            fc,
            hidden_norm,
            layers,
            norm_w,
            mask_embed_gpu,
            sel_hidden_proj,
            pred_cb,
            succ_cb,
            pred_cb_dev,
            succ_cb_dev,
            vocab,
            chunk,
            sc,
            vram_bytes: vram,
        })
    }

    #[inline]
    fn effective_draft_vocab(full_vocab: usize) -> usize {
        static DRAFT_VOCAB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let req = *DRAFT_VOCAB.get_or_init(|| {
            std::env::var("SMALLTIDE_DFLASH_DRAFT_VOCAB")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(98_304)
        });
        if req == 0 || req >= full_vocab {
            full_vocab
        } else {
            (req.max(16_384) & !63).min(full_vocab)
        }
    }

    /// Commits `m` newly accepted target hidden taps `[5][m, D]` at positions `pos0..pos0+m`
    /// into lane `0`'s DFlash2 2048-slot sliding-window FP8 KV cache.
    pub fn commit_context(
        &mut self,
        taps: &[DeviceBuf; 5],
        pos0: usize,
        m: usize,
        stream: Stream,
    ) -> Result<()> {
        self.commit_context_lane(0, taps, pos0, m, stream)
    }

    /// Commits `m` newly accepted target hidden taps `[5][m, D]` at positions `pos0..pos0+m`
    /// into `lane`'s DFlash2 2048-slot sliding-window FP8 KV cache.
    pub fn commit_context_lane(
        &mut self,
        lane: usize,
        taps: &[DeviceBuf; 5],
        pos0: usize,
        m: usize,
        stream: Stream,
    ) -> Result<()> {
        if m == 0 {
            return Ok(());
        }
        let b = &*self.backend;
        let sc = &self.sc;
        struct DfPosDevGuard<'a, B: ComputeBackend>(&'a B, bool);
        impl<'a, B: ComputeBackend> Drop for DfPosDevGuard<'a, B> {
            fn drop(&mut self) {
                if self.1 { self.0.dflash2_set_pos_dev(None); }
            }
        }
        let use_pos_dev = m <= self.chunk && m <= 32;
        if use_pos_dev {
            let slot = sc.pos_ring.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 63;
            let poff = 128 + slot * 64;
            unsafe {
                let dst = b.pinned_as_mut_slice(sc.sel_anchors_pinned)?;
                dst[poff..poff + 4].copy_from_slice(&(pos0 as u32).to_le_bytes());
            }
            b.memcpy_h2d_async(sc.sel_anchors_dev, 64, sc.sel_anchors_pinned, poff, 4, stream)?;
            b.dflash2_set_pos_dev(Some(sc.sel_anchors_dev.slice(64, 4)));
        }
        let _pos_guard = DfPosDevGuard(b, use_pos_dev);
        let mut off = 0usize;
        while off < m {
            let take = (m - off).min(self.chunk);
            if take <= 32 {
                // Fuse all 5 `fc[0..5]` projections into ONE `gemv_multi_rows` launch (5x better SM
                // saturation + 4 fewer kernel launches/step!), staging `t = 1..5` in unused `sc.base`.
                let row_b = take * D * 4;
                let s0 = taps[0].slice(off * D * 4, row_b);
                let s1 = taps[1].slice(off * D * 4, row_b);
                let s2 = taps[2].slice(off * D * 4, row_b);
                let s3 = taps[3].slice(off * D * 4, row_b);
                let s4 = taps[4].slice(off * D * 4, row_b);
                let y1 = sc.base.slice(0, row_b);
                let y2 = sc.base.slice(row_b, row_b);
                let y3 = sc.base.slice(2 * row_b, row_b);
                let y4 = sc.base.slice(3 * row_b, row_b);
                DFlash2Mat::matmul_multi(
                    b,
                    &[
                        (&self.fc[0], s0, sc.ctx_c),
                        (&self.fc[1], s1, y1),
                        (&self.fc[2], s2, y2),
                        (&self.fc[3], s3, y3),
                        (&self.fc[4], s4, y4),
                    ],
                    take,
                    stream,
                )?;
                b.vec_add(sc.ctx_c, sc.ctx_c, y1, take * D, stream)?;
                b.vec_add(sc.ctx_c, sc.ctx_c, y2, take * D, stream)?;
                b.vec_add(sc.ctx_c, sc.ctx_c, y3, take * D, stream)?;
                b.vec_add(sc.ctx_c, sc.ctx_c, y4, take * D, stream)?;
            } else {
                for t in 0..5 {
                    let src = taps[t].slice(off * D * 4, take * D * 4);
                    let dst = if t == 0 { sc.ctx_c } else { sc.ctx_tmp };
                    DFlash2Mat::matmul_multi(b, &[(&self.fc[t], src, dst)], take, stream)?;
                    if t > 0 {
                        b.vec_add(sc.ctx_c, sc.ctx_c, sc.ctx_tmp, take * D, stream)?;
                    }
                }
            }
            b.rms_norm(sc.ctx_c, sc.ctx_c, self.hidden_norm, take, D, EPS, stream)?;

            let _kvd = HK * HD;
            for ly in &self.layers {
                let kv = &ly.kv_lanes[lane];
                if take <= 32 {
                    DFlash2Mat::matmul_multi(b, &[(&ly.k, sc.ctx_c, sc.ctx_k), (&ly.v, sc.ctx_c, sc.ctx_v)], take, stream)?;
                } else {
                    DFlash2Mat::matmul_multi(b, &[(&ly.k, sc.ctx_c, sc.ctx_k), (&ly.v, sc.ctx_c, sc.ctx_v)], take, stream)?;
                }
                b.dspark_head_norm_rope(sc.ctx_k, ly.k_norm, HK, take, pos0 + off, THETA, EPS, stream)?;
                b.dspark_ctx_store_fp8(
                    kv.kc,
                    kv.ks,
                    kv.vc,
                    kv.vs,
                    sc.ctx_k,
                    sc.ctx_v,
                    pos0 + off,
                    take,
                    RING,
                    HK,
                    false,
                    None,
                    stream,
                )?;
            }
            off += take;
        }
        Ok(())
    }

    /// Drafts `n` (`1..=7`) candidate tokens following `anchor` at position `p` on lane `0`.
    pub fn draft_tokens(
        &mut self,
        dense: &Qwen4DenseWeights<B>,
        anchor: u32,
        p: usize,
        n: usize,
        stream: Stream,
    ) -> Result<Vec<u32>> {
        self.draft_tokens_lane(0, dense, anchor, p, n, stream)
            .map(|(ids, _)| ids)
    }

    /// Drafts `n` (`1..=7`) candidate tokens following `anchor` at position `p` on `lane`.
    pub fn draft_tokens_lane(
        &mut self,
        lane: usize,
        dense: &Qwen4DenseWeights<B>,
        anchor: u32,
        p: usize,
        n: usize,
        stream: Stream,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        let n = n.clamp(1, QWEN4_DFLASH_BLOCK - 1);
        let b = &*self.backend;
        let sc = &self.sc;

        // Upload anchor embedding row -> res[0]; copy mask_embed_gpu -> res[1..8]; rms_norm -> xn.
        unsafe {
            let dst = b.pinned_as_mut_slice(sc.pinned)?;
            let f32_sl = std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut f32, D);
            dense.lookup_embeddings(&[anchor], f32_sl);
        }
        b.memcpy_h2d_async(sc.res, 0, sc.pinned, 0, D * 4, stream)?;
        let slot = sc.pos_ring.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 63;
        let poff = 128 + slot * 64;
        if self.pred_cb_dev.is_some() && self.succ_cb_dev.is_some() {
            unsafe {
                let dst = b.pinned_as_mut_slice(sc.sel_anchors_pinned)?;
                dst[poff..poff + 4].copy_from_slice(&anchor.to_le_bytes());
            }
            b.memcpy_h2d_async(sc.sel_anchors_dev, 0, sc.sel_anchors_pinned, poff, 4, stream)?;
        }
        unsafe {
            let dst = b.pinned_as_mut_slice(sc.sel_anchors_pinned)?;
            dst[poff + 32..poff + 36].copy_from_slice(&(p as u32).to_le_bytes());
        }
        b.memcpy_h2d_async(sc.sel_anchors_dev, 32, sc.sel_anchors_pinned, poff + 32, 4, stream)?;
        struct DfDraftPosGuard<'a, B: ComputeBackend>(&'a B);
        impl<'a, B: ComputeBackend> Drop for DfDraftPosGuard<'a, B> {
            fn drop(&mut self) { self.0.dflash2_set_pos_dev(None); }
        }
        b.dflash2_set_pos_dev(Some(sc.sel_anchors_dev.slice(32, 4)));
        let _pos_guard = DfDraftPosGuard(b);
        b.tag_auto_graph(stream, 0x4446_3200_0000_0000u64 | (n as u64));
        b.vec_copy(
            sc.res.slice(D * 4, (QWEN4_DFLASH_BLOCK - 1) * D * 4),
            self.mask_embed_gpu,
            (QWEN4_DFLASH_BLOCK - 1) * D,
            stream,
        )?;
        b.rms_norm(sc.xn, sc.res, self.layers[0].in_ln, QWEN4_DFLASH_BLOCK, D, EPS, stream)?;

        let scale = 1.0 / (HD as f32).sqrt();
        for (l, ly) in self.layers.iter().enumerate() {
            b.gemv_multi_rows(&[ly.attn_conv_proj.seg(sc.xn, sc.conv_coeff)], QWEN4_DFLASH_BLOCK, stream)?;
            b.dflash2_conv_prepare(sc.xn_conv, sc.xn, sc.conv_coeff, ly.attn_conv_base, QWEN4_DFLASH_BLOCK, D, CONV_G, stream)?;
            DFlash2Mat::matmul_multi(
                b,
                &[(&ly.q, sc.xn_conv, sc.q), (&ly.k, sc.xn_conv, sc.kb), (&ly.v, sc.xn_conv, sc.vb)],
                QWEN4_DFLASH_BLOCK,
                stream,
            )?;
            b.dspark_qk_norm_rope(sc.q, sc.kb, ly.q_norm, ly.k_norm, HQ, HK, QWEN4_DFLASH_BLOCK, p, THETA, EPS, stream)?;
            let kv = &ly.kv_lanes[lane];
            b.dflash2_attn_fp8(
                sc.att,
                sc.part_o,
                sc.part_m,
                sc.part_l,
                sc.q,
                sc.kb,
                sc.vb,
                kv.kc,
                kv.ks,
                kv.vc,
                kv.vs,
                QWEN4_DFLASH_BLOCK,
                p,
                WINDOW,
                RING,
                HQ,
                HK,
                QWEN4_DFLASH_BLOCK,
                scale,
                false,
                None,
                stream,
            )?;
            DFlash2Mat::matmul_multi(b, &[(&ly.o, sc.att, sc.tmp)], QWEN4_DFLASH_BLOCK, stream)?;
            b.dflash2_conv_finish_add_rmsnorm(
                sc.res,
                sc.xn,
                sc.tmp,
                sc.conv_coeff,
                ly.attn_conv_base,
                ly.post_ln,
                QWEN4_DFLASH_BLOCK,
                D,
                CONV_G,
                EPS,
                stream,
            )?;

            b.gemv_multi_rows(&[ly.mlp_conv_proj.seg(sc.xn, sc.conv_coeff)], QWEN4_DFLASH_BLOCK, stream)?;
            b.dflash2_conv_prepare(sc.xn_conv, sc.xn, sc.conv_coeff, ly.mlp_conv_base, QWEN4_DFLASH_BLOCK, D, CONV_G, stream)?;
            DFlash2Mat::matmul_multi(b, &[(&ly.gate, sc.xn_conv, sc.g), (&ly.up, sc.xn_conv, sc.u)], QWEN4_DFLASH_BLOCK, stream)?;
            ly.down.matmul_swiglu(b, sc.tmp, sc.g, sc.u, QWEN4_DFLASH_BLOCK, stream)?;
            let next_ln = if l + 1 < self.layers.len() {
                self.layers[l + 1].in_ln
            } else {
                self.norm_w
            };
            b.dflash2_conv_finish_add_rmsnorm(
                sc.res,
                sc.xn,
                sc.tmp,
                sc.conv_coeff,
                ly.mlp_conv_base,
                next_ln,
                QWEN4_DFLASH_BLOCK,
                D,
                CONV_G,
                EPS,
                stream,
            )?;
        }

        // Unary logits via target `lm_head` on rows 1..=n, exact Top-16, and selector projection.
        // Lossless `draft_vocab`: BPE IDs are roughly frequency-ordered, so scoring the leading
        // `nv` rows inside the drafter cuts `lm_head` + `topk16` bandwidth by 2-3.8x while target
        // verification still scores the full 248,320 vocab (100% lossless under Leviathan Thm 1!).
        let nv = Self::effective_draft_vocab(self.vocab);
        let hb = sc.xn.slice(D * 4, n * D * 4);
        let use_q4_draft = std::env::var("SMALLTIDE_DFLASH_Q4_HEAD").map_or(true, |v| v.trim() != "0");
        let mut did_q4_draft = false;
        if use_q4_draft {
            if let Some(ref cert) = dense.lm_head_q4_cert {
                match dense.lm_head {
                    crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } => {
                        let eff_nv = nv.min(n_rows).min(cert.n_rows);
                        let (spec_s, spec_e) = if n_rows >= 248_104 && eff_nv < 248_040 {
                            (248_040usize, 248_104usize)
                        } else {
                            (0usize, 0usize)
                        };
                        b.gemv_multi_rows(&[self.sel_hidden_proj.seg(hb, sc.h_proj)], n, stream)?;
                        if b.lmhead_q4_draft_topk16(
                            sc.topk_val, sc.topk_idx, sc.base, hb, w, scales,
                            cert.q4_w, cert.q4_meta, cert.best_lb_bits,
                            n, eff_nv, spec_s, spec_e, k_cols, stream,
                        ).is_ok() {
                            did_q4_draft = true;
                        }
                    }
                    crate::weights::Qwen4LinearWeight::Bf16 { w, n_rows, k_cols } => {
                        let eff_nv = nv.min(n_rows).min(cert.n_rows);
                        let (spec_s, spec_e) = if n_rows >= 248_104 && eff_nv < 248_040 {
                            (248_040usize, 248_104usize)
                        } else {
                            (0usize, 0usize)
                        };
                        b.gemv_multi_rows(&[self.sel_hidden_proj.seg(hb, sc.h_proj)], n, stream)?;
                        if b.lmhead_q4_draft_topk16_bf16(
                            sc.topk_val, sc.topk_idx, sc.base, hb, w,
                            cert.q4_w, cert.q4_meta, cert.best_lb_bits,
                            n, eff_nv, spec_s, spec_e, k_cols, stream,
                        ).is_ok() {
                            did_q4_draft = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !did_q4_draft {
            match dense.lm_head {
                crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } => {
                    let eff_nv = nv.min(n_rows);
                    let lm_seg = GemvSegment {
                        w: w.slice(0, eff_nv * k_cols),
                        row_scales: Some(scales.slice(0, eff_nv * 4)),
                        x: hb,
                        y: sc.base,
                        n_rows: eff_nv,
                        k_cols,
                        is_bf16: false,
                    };
                    b.gemv_multi_rows(&[lm_seg, self.sel_hidden_proj.seg(hb, sc.h_proj)], n, stream)?;
                }
                _ => {
                    dense.lm_head.matmul_rows_prefix(b, sc.base, hb, n, nv, stream)?;
                    b.gemv_multi_rows(&[self.sel_hidden_proj.seg(hb, sc.h_proj)], n, stream)?;
                }
            }
            b.topk16_rows(sc.topk_val, sc.topk_idx, sc.part_val, sc.part_idx, sc.base, n, nv, stream)?;
        }

        if let (Some(p_cb), Some(s_cb)) = (self.pred_cb_dev, self.succ_cb_dev) {
            b.dflash2_select_chain_gpu(
                sc.sel_gpu_ids, sc.sel_gpu_confs, sc.sel_anchors_dev,
                sc.topk_val, sc.topk_idx, sc.h_proj,
                p_cb, s_cb, 1, n, R, TOP_K, stream,
            )?;
            let mut out_bytes = [0u8; 2 * 56 * 4];
            b.memcpy_d2h_sync(&mut out_bytes, sc.sel_gpu_out, 0, stream)?;
            let id_bytes = &out_bytes[..56 * 4];
            let cf_bytes = &out_bytes[56 * 4..];
            let mut out = Vec::with_capacity(n);
            let mut confs = Vec::with_capacity(n);
            for pos in 0..n {
                out.push(u32::from_le_bytes(id_bytes[pos * 4..pos * 4 + 4].try_into().unwrap()));
                confs.push(f32::from_le_bytes(cf_bytes[pos * 4..pos * 4 + 4].try_into().unwrap()));
            }
            return Ok((out, confs));
        }

        let mut raw = [0u8; ((QWEN4_DFLASH_BLOCK - 1) * TOP_K * 2 + (QWEN4_DFLASH_BLOCK - 1) * R) * 4];
        b.memcpy_d2h_sync(&mut raw, sc.sel_out, 0, stream)?;

        let val_off = 0usize;
        let idx_off = (QWEN4_DFLASH_BLOCK - 1) * TOP_K * 4;
        let hp_off = idx_off + (QWEN4_DFLASH_BLOCK - 1) * TOP_K * 4;

        let rd_f32 = |off: usize| f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
        let rd_u32 = |off: usize| u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());

        let mut out = Vec::with_capacity(n);
        let mut confs = Vec::with_capacity(n);
        let mut pred = anchor as usize;
        let mut q_vec = [0.0f32; R];
        for pos in 0..n {
            let pred_base = pred * R * 2;
            let hp_row = hp_off + pos * R * 4;
            for r in 0..R {
                let p_bits = u16::from_le_bytes([self.pred_cb[pred_base + 2 * r], self.pred_cb[pred_base + 2 * r + 1]]);
                q_vec[r] = bf16_to_f32(p_bits) * rd_f32(hp_row + r * 4);
            }
            let mut best_id = 0u32;
            let mut best_score = f32::NEG_INFINITY;
            let mut scores = [f32::NEG_INFINITY; TOP_K];
            for c in 0..TOP_K {
                let slot = pos * TOP_K + c;
                let cid = rd_u32(idx_off + slot * 4);
                let unary = rd_f32(val_off + slot * 4);
                let succ_base = cid as usize * R * 2;
                let mut acc = 0.0f32;
                for r in 0..R {
                    let s_bits = u16::from_le_bytes([self.succ_cb[succ_base + 2 * r], self.succ_cb[succ_base + 2 * r + 1]]);
                    acc += q_vec[r] * bf16_to_f32(s_bits);
                }
                let sc_tot = unary + acc;
                scores[c] = sc_tot;
                if sc_tot > best_score {
                    best_score = sc_tot;
                    best_id = cid;
                }
            }
            let mut z = 0.0f32;
            for &s in &scores {
                if s.is_finite() {
                    z += (s - best_score).exp();
                }
            }
            out.push(best_id);
            confs.push(if z > 0.0 { 1.0 / z } else { 0.0 });
            pred = best_id as usize;
        }
        Ok((out, confs))
    }

    /// Runs the 5-layer DFlash2 drafter and samples `n` draft tokens from the calibrated top-16
    /// Markov selector distribution `q` (using `draw_temp = 0.4 * target_temp`, adapted from Basalt,
    /// 100% lossless under Leviathan Theorem 1 exact `min(1, p(d)/q(d))` verification!).
    /// Returns `(draft_ids, q_dists, confs)`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tokens_sampled_lane(
        &mut self,
        lane: usize,
        dense: &Qwen4DenseWeights<B>,
        anchor: u32,
        p: usize,
        n: usize,
        temperature: f32,
        _top_p: f32,
        _top_k: usize,
        rng_state: &mut u64,
        stream: Stream,
    ) -> Result<(Vec<u32>, Vec<Vec<(u32, f32)>>, Vec<f32>)> {
        let n = n.clamp(1, QWEN4_DFLASH_BLOCK - 1);
        let b = &*self.backend;
        let sc = &self.sc;

        static DRAW_SCALE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let draw_scale = *DRAW_SCALE.get_or_init(|| {
            std::env::var("SMALLTIDE_DFLASH_DRAW_SCALE")
                .ok()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(0.40)
                .clamp(0.0, 2.0)
        });
        let eff_temp = temperature * draw_scale;
        let use_gpu_samp = self.pred_cb_dev.is_some()
            && self.succ_cb_dev.is_some()
            && std::env::var("SMALLTIDE_DFLASH_GPU_SAMP_SEL").map_or(true, |v| v.trim() != "0");
        let seed_snapshot = *rng_state;
        let slot = sc.pos_ring.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 63;
        let poff = 128 + slot * 64;
        unsafe {
            let dst = b.pinned_as_mut_slice(sc.pinned)?;
            let f32_sl = std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut f32, D);
            dense.lookup_embeddings(&[anchor], f32_sl);
            let adst = b.pinned_as_mut_slice(sc.sel_anchors_pinned)?;
            if use_gpu_samp {
                adst[poff..poff + 4].copy_from_slice(&anchor.to_le_bytes());
                adst[poff + 4..poff + 8].copy_from_slice(&eff_temp.to_bits().to_le_bytes());
                adst[poff + 8..poff + 12].copy_from_slice(&(seed_snapshot as u32).to_le_bytes());
                adst[poff + 12..poff + 16].copy_from_slice(&((seed_snapshot >> 32) as u32).to_le_bytes());
            }
            adst[poff + 32..poff + 36].copy_from_slice(&(p as u32).to_le_bytes());
        }
        b.memcpy_h2d_async(sc.res, 0, sc.pinned, 0, D * 4, stream)?;
        if use_gpu_samp {
            b.memcpy_h2d_async(sc.sel_anchors_dev, 0, sc.sel_anchors_pinned, poff, 36, stream)?;
        } else {
            b.memcpy_h2d_async(sc.sel_anchors_dev, 32, sc.sel_anchors_pinned, poff + 32, 4, stream)?;
        }
        struct DfSampPosGuard<'a, B: ComputeBackend>(&'a B);
        impl<'a, B: ComputeBackend> Drop for DfSampPosGuard<'a, B> {
            fn drop(&mut self) { self.0.dflash2_set_pos_dev(None); }
        }
        b.dflash2_set_pos_dev(Some(sc.sel_anchors_dev.slice(32, 4)));
        let _pos_guard = DfSampPosGuard(b);

        let nv = Self::effective_draft_vocab(self.vocab);
        let use_q4_draft = std::env::var("SMALLTIDE_DFLASH_Q4_HEAD").map_or(true, |v| v.trim() != "0");
        let nctx = p.saturating_sub(p.saturating_sub(WINDOW.saturating_sub(1)));
        let df_splits = nctx.div_ceil(16).next_power_of_two().clamp(4, MAX_ATTN_SPLITS) as u64;
        let df_fast_key = 0x4446_5346_0000_0000u64
            ^ ((lane as u64) << 40)
            ^ ((n as u64) << 32)
            ^ ((df_splits) << 24)
            ^ (((use_q4_draft && dense.lm_head_q4_cert.is_some()) as u64) << 20)
            ^ (nv as u64);
        let can_df_fast = use_gpu_samp && self.pred_cb_dev.is_some() && self.succ_cb_dev.is_some();
        let df_fast_hit = if can_df_fast {
            b.try_replay_fast_graph(stream, df_fast_key)?
        } else {
            false
        };
        if !df_fast_hit {
        b.tag_auto_graph(stream, 0x4446_3210_0000_0000u64 | (n as u64) | ((lane as u64) << 16) | (df_splits << 24));
        b.vec_copy(
            sc.res.slice(D * 4, (QWEN4_DFLASH_BLOCK - 1) * D * 4),
            self.mask_embed_gpu,
            (QWEN4_DFLASH_BLOCK - 1) * D,
            stream,
        )?;
        b.rms_norm(sc.xn, sc.res, self.layers[0].in_ln, QWEN4_DFLASH_BLOCK, D, EPS, stream)?;

        let scale = 1.0 / (HD as f32).sqrt();
        for (l, ly) in self.layers.iter().enumerate() {
            b.gemv_multi_rows(&[ly.attn_conv_proj.seg(sc.xn, sc.conv_coeff)], QWEN4_DFLASH_BLOCK, stream)?;
            b.dflash2_conv_prepare(sc.xn_conv, sc.xn, sc.conv_coeff, ly.attn_conv_base, QWEN4_DFLASH_BLOCK, D, CONV_G, stream)?;
            DFlash2Mat::matmul_multi(
                b,
                &[(&ly.q, sc.xn_conv, sc.q), (&ly.k, sc.xn_conv, sc.kb), (&ly.v, sc.xn_conv, sc.vb)],
                QWEN4_DFLASH_BLOCK,
                stream,
            )?;
            b.dspark_qk_norm_rope(sc.q, sc.kb, ly.q_norm, ly.k_norm, HQ, HK, QWEN4_DFLASH_BLOCK, p, THETA, EPS, stream)?;
            let kv = &ly.kv_lanes[lane];
            b.dflash2_attn_fp8(
                sc.att, sc.part_o, sc.part_m, sc.part_l,
                sc.q, sc.kb, sc.vb,
                kv.kc, kv.ks, kv.vc, kv.vs,
                QWEN4_DFLASH_BLOCK, p, WINDOW, RING, HQ, HK, QWEN4_DFLASH_BLOCK,
                scale, false, None, stream,
            )?;
            DFlash2Mat::matmul_multi(b, &[(&ly.o, sc.att, sc.tmp)], QWEN4_DFLASH_BLOCK, stream)?;
            b.dflash2_conv_finish_add_rmsnorm(
                sc.res, sc.xn, sc.tmp, sc.conv_coeff, ly.attn_conv_base, ly.post_ln,
                QWEN4_DFLASH_BLOCK, D, CONV_G, EPS, stream,
            )?;

            b.gemv_multi_rows(&[ly.mlp_conv_proj.seg(sc.xn, sc.conv_coeff)], QWEN4_DFLASH_BLOCK, stream)?;
            b.dflash2_conv_prepare(sc.xn_conv, sc.xn, sc.conv_coeff, ly.mlp_conv_base, QWEN4_DFLASH_BLOCK, D, CONV_G, stream)?;
            DFlash2Mat::matmul_multi(b, &[(&ly.gate, sc.xn_conv, sc.g), (&ly.up, sc.xn_conv, sc.u)], QWEN4_DFLASH_BLOCK, stream)?;
            ly.down.matmul_swiglu(b, sc.tmp, sc.g, sc.u, QWEN4_DFLASH_BLOCK, stream)?;
            let next_ln = if l + 1 < self.layers.len() {
                self.layers[l + 1].in_ln
            } else {
                self.norm_w
            };
            b.dflash2_conv_finish_add_rmsnorm(
                sc.res, sc.xn, sc.tmp, sc.conv_coeff, ly.mlp_conv_base, next_ln,
                QWEN4_DFLASH_BLOCK, D, CONV_G, EPS, stream,
            )?;
        }

        let hb = sc.xn.slice(D * 4, n * D * 4);
        let mut did_q4_draft = false;
        if use_q4_draft {
            if let Some(ref cert) = dense.lm_head_q4_cert {
                match dense.lm_head {
                    crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } => {
                        let eff_nv = nv.min(n_rows).min(cert.n_rows);
                        let (spec_s, spec_e) = if n_rows >= 248_104 && eff_nv < 248_040 {
                            (248_040usize, 248_104usize)
                        } else {
                            (0usize, 0usize)
                        };
                        b.gemv_multi_rows(&[self.sel_hidden_proj.seg(hb, sc.h_proj)], n, stream)?;
                        if b.lmhead_q4_draft_topk16(
                            sc.topk_val, sc.topk_idx, sc.base, hb, w, scales,
                            cert.q4_w, cert.q4_meta, cert.best_lb_bits,
                            n, eff_nv, spec_s, spec_e, k_cols, stream,
                        ).is_ok() {
                            did_q4_draft = true;
                        }
                    }
                    crate::weights::Qwen4LinearWeight::Bf16 { w, n_rows, k_cols } => {
                        let eff_nv = nv.min(n_rows).min(cert.n_rows);
                        let (spec_s, spec_e) = if n_rows >= 248_104 && eff_nv < 248_040 {
                            (248_040usize, 248_104usize)
                        } else {
                            (0usize, 0usize)
                        };
                        b.gemv_multi_rows(&[self.sel_hidden_proj.seg(hb, sc.h_proj)], n, stream)?;
                        if b.lmhead_q4_draft_topk16_bf16(
                            sc.topk_val, sc.topk_idx, sc.base, hb, w,
                            cert.q4_w, cert.q4_meta, cert.best_lb_bits,
                            n, eff_nv, spec_s, spec_e, k_cols, stream,
                        ).is_ok() {
                            did_q4_draft = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !did_q4_draft {
            match dense.lm_head {
                crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } => {
                    let eff_nv = nv.min(n_rows);
                    let lm_seg = GemvSegment {
                        w: w.slice(0, eff_nv * k_cols),
                        row_scales: Some(scales.slice(0, eff_nv * 4)),
                        x: hb,
                        y: sc.base,
                        n_rows: eff_nv,
                        k_cols,
                        is_bf16: false,
                    };
                    b.gemv_multi_rows(&[lm_seg, self.sel_hidden_proj.seg(hb, sc.h_proj)], n, stream)?;
                }
                _ => {
                    dense.lm_head.matmul_rows_prefix(b, sc.base, hb, n, nv, stream)?;
                    b.gemv_multi_rows(&[self.sel_hidden_proj.seg(hb, sc.h_proj)], n, stream)?;
                }
            }
            b.topk16_rows(sc.topk_val, sc.topk_idx, sc.part_val, sc.part_idx, sc.base, n, nv, stream)?;
        }
        } // end if !df_fast_hit

        if use_gpu_samp {
            if let (Some(p_cb), Some(s_cb)) = (self.pred_cb_dev, self.succ_cb_dev) {
                let max_n = QWEN4_DFLASH_BLOCK - 1;
                let ids_bytes = max_n * 4;
                let cfs_bytes = max_n * 4;
                let qids_bytes = max_n * TOP_K * 4;
                let qp_bytes = max_n * TOP_K * 4;
                let out_ids = sc.sel_samp_out.slice(0, ids_bytes);
                let out_cfs = sc.sel_samp_out.slice(ids_bytes, cfs_bytes);
                let out_qids = sc.sel_samp_out.slice(ids_bytes + cfs_bytes, qids_bytes);
                let out_qp = sc.sel_samp_out.slice(ids_bytes + cfs_bytes + qids_bytes, qp_bytes);
                let ok_sel = if df_fast_hit {
                    true
                } else {
                    let ok = b.dflash2_select_chain_sampled_gpu(
                        out_ids, out_cfs, out_qids, out_qp, sc.sel_anchors_dev,
                        sc.topk_val, sc.topk_idx, sc.h_proj,
                        p_cb, s_cb, n, R, TOP_K, stream,
                    ).is_ok();
                    if ok && can_df_fast {
                        b.bind_fast_graph_key(stream, df_fast_key);
                    }
                    ok
                };
                if ok_sel {
                    let mut out_bytes = [0u8; (2 * (QWEN4_DFLASH_BLOCK - 1) + 2 * (QWEN4_DFLASH_BLOCK - 1) * TOP_K) * 4];
                    b.memcpy_d2h_sync(&mut out_bytes, sc.sel_samp_out, 0, stream)?;
                    let rd_u32_s = |off: usize| u32::from_le_bytes(out_bytes[off..off + 4].try_into().unwrap());
                    let rd_f32_s = |off: usize| f32::from_le_bytes(out_bytes[off..off + 4].try_into().unwrap());
                    let mut out = Vec::with_capacity(n);
                    let mut q_dists = Vec::with_capacity(n);
                    let mut confs = Vec::with_capacity(n);
                    let cf_off = ids_bytes;
                    let qi_off = ids_bytes + cfs_bytes;
                    let qp_off = qi_off + qids_bytes;
                    for pos in 0..n {
                        let chosen = rd_u32_s(pos * 4);
                        out.push(chosen);
                        confs.push(rd_f32_s(cf_off + pos * 4));
                        if eff_temp <= 1e-4 {
                            q_dists.push(vec![(chosen, 1.0)]);
                        } else {
                            let mut cands = Vec::with_capacity(TOP_K);
                            for c in 0..TOP_K {
                                let slot = pos * TOP_K + c;
                                cands.push((rd_u32_s(qi_off + slot * 4), rd_f32_s(qp_off + slot * 4)));
                            }
                            q_dists.push(cands);
                        }
                    }
                    if eff_temp > 1e-4 {
                        let mut x = *rng_state;
                        for _ in 0..n {
                            if x == 0 { x = 0x9E37_79B9_7F4A_7C15; }
                            x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
                        }
                        *rng_state = x;
                    }
                    return Ok((out, q_dists, confs));
                }
            }
        }

        let mut raw = [0u8; ((QWEN4_DFLASH_BLOCK - 1) * TOP_K * 2 + (QWEN4_DFLASH_BLOCK - 1) * R) * 4];
        b.memcpy_d2h_sync(&mut raw, sc.sel_out, 0, stream)?;

        let val_off = 0usize;
        let idx_off = (QWEN4_DFLASH_BLOCK - 1) * TOP_K * 4;
        let hp_off = idx_off + (QWEN4_DFLASH_BLOCK - 1) * TOP_K * 4;
        let rd_f32 = |off: usize| f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
        let rd_u32 = |off: usize| u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());

        // eff_temp already computed before tag_auto_graph!
        let mut out = Vec::with_capacity(n);
        let mut q_dists = Vec::with_capacity(n);
        let mut confs = Vec::with_capacity(n);
        let mut pred = anchor as usize;
        let mut q_vec = [0.0f32; R];

        let next_u = |st: &mut u64| -> f32 {
            let mut x = *st;
            if x == 0 { x = 0x9E37_79B9_7F4A_7C15; }
            x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
            *st = x;
            ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u64 << 24) as f32)
        };

        for pos in 0..n {
            let pred_base = pred * R * 2;
            let hp_row = hp_off + pos * R * 4;
            for r in 0..R {
                let p_bits = u16::from_le_bytes([self.pred_cb[pred_base + 2 * r], self.pred_cb[pred_base + 2 * r + 1]]);
                q_vec[r] = bf16_to_f32(p_bits) * rd_f32(hp_row + r * 4);
            }
            let mut cands: Vec<(u32, f32)> = Vec::with_capacity(TOP_K);
            let mut max_s = f32::NEG_INFINITY;
            let mut best_id = 0u32;
            for c in 0..TOP_K {
                let slot = pos * TOP_K + c;
                let cid = rd_u32(idx_off + slot * 4);
                let unary = rd_f32(val_off + slot * 4);
                let succ_base = cid as usize * R * 2;
                let mut acc = 0.0f32;
                for r in 0..R {
                    let s_bits = u16::from_le_bytes([self.succ_cb[succ_base + 2 * r], self.succ_cb[succ_base + 2 * r + 1]]);
                    acc += q_vec[r] * bf16_to_f32(s_bits);
                }
                let sc_tot = unary + acc;
                if sc_tot > max_s {
                    max_s = sc_tot;
                    best_id = cid;
                }
                cands.push((cid, sc_tot));
            }
            // Natural T=1.0 top-1 confidence (`1 / Z`) for calibrated `draft_cum` window pruning.
            let mut z1 = 0.0f32;
            for &(_, sc) in &cands {
                if sc.is_finite() {
                    z1 += (sc - max_s).exp();
                }
            }
            confs.push(if z1 > 0.0 { 1.0 / z1 } else { 0.0 });

            if eff_temp <= 1e-4 {
                out.push(best_id);
                q_dists.push(vec![(best_id, 1.0)]);
                pred = best_id as usize;
            } else {
                let inv_t = 1.0 / eff_temp;
                let mut zt = 0.0f32;
                for (_, v) in &mut cands {
                    *v = if *v == max_s { 1.0 } else { ((*v - max_s) * inv_t).exp() };
                    zt += *v;
                }
                let inv_zt = 1.0 / zt.max(1e-12);
                for (_, pr) in &mut cands {
                    *pr *= inv_zt;
                }
                let u = next_u(rng_state);
                let mut acc_p = 0.0f32;
                let mut chosen = best_id;
                for &(cid, pr) in &cands {
                    acc_p += pr;
                    chosen = cid;
                    if acc_p >= u {
                        break;
                    }
                }
                out.push(chosen);
                q_dists.push(cands);
                pred = chosen as usize;
            }
        }
        Ok((out, q_dists, confs))
    }

    /// Wave 5B: commits accepted tap rows `[B * m_width, D]` across `B <= 8` lanes in ONE shared
    /// `fc[0..5]` + `k/v` backbone pass, scattering only `r < keeps[b]` into each lane's KV ring!
    #[allow(clippy::too_many_arguments)]
    pub fn commit_context_batch(
        &mut self,
        lanes: &[usize],
        taps: &[DeviceBuf; 5],
        pos0s: &[usize],
        keeps: &[usize],
        m_width: usize,
        stream: Stream,
    ) -> Result<()> {
        let bs = lanes.len();
        if bs == 0 || m_width == 0 {
            return Ok(());
        }
        let total_rows = bs * m_width;
        self.commit_context_batch_inner(lanes, taps, pos0s, keeps, m_width, total_rows, None, stream)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn commit_context_batch_ragged(
        &mut self,
        lanes: &[usize],
        taps: &[DeviceBuf; 5],
        pos0s: &[usize],
        keeps: &[usize],
        max_m: usize,
        total_rows: usize,
        layout_buf: DeviceBuf,
        stream: Stream,
    ) -> Result<()> {
        self.commit_context_batch_inner(lanes, taps, pos0s, keeps, max_m, total_rows, Some(layout_buf), stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn commit_context_batch_inner(
        &mut self,
        lanes: &[usize],
        taps: &[DeviceBuf; 5],
        pos0s: &[usize],
        keeps: &[usize],
        m_width: usize,
        total_rows: usize,
        layout_buf: Option<DeviceBuf>,
        stream: Stream,
    ) -> Result<()> {
        let bs = lanes.len();
        if bs == 0 || m_width == 0 || total_rows == 0 {
            return Ok(());
        }
        debug_assert!(bs <= 8 && total_rows <= 64);
        let b = &*self.backend;
        let sc = &self.sc;
        struct DfBatchCommitGuard<'a, B: ComputeBackend>(&'a B);
        impl<'a, B: ComputeBackend> Drop for DfBatchCommitGuard<'a, B> {
            fn drop(&mut self) {
                self.0.dflash2_set_pos_dev(None);
            }
        }
        let slot = sc.pos_ring.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 63;
        let poff = 128 + slot * 64;
        unsafe {
            let dst = b.pinned_as_mut_slice(sc.sel_anchors_pinned)?;
            let u32_dst = std::slice::from_raw_parts_mut(dst.as_mut_ptr().add(poff) as *mut u32, 16);
            u32_dst.fill(0);
            for i in 0..bs {
                u32_dst[i] = pos0s[i] as u32;
                u32_dst[8 + i] = keeps[i] as u32;
            }
        }
        b.memcpy_h2d_async(sc.sel_anchors_dev, 64, sc.sel_anchors_pinned, poff, 64, stream)?;
        b.dflash2_set_pos_dev(Some(sc.sel_anchors_dev.slice(64, 64)));
        let _commit_pos_guard = DfBatchCommitGuard(b);
        b.qwen4_set_verify_layout(layout_buf);

        let row_b = total_rows * D * 4;
        let s0 = taps[0].slice(0, row_b);
        let s1 = taps[1].slice(0, row_b);
        let s2 = taps[2].slice(0, row_b);
        let s3 = taps[3].slice(0, row_b);
        let s4 = taps[4].slice(0, row_b);
        let y1 = sc.base.slice(0, row_b);
        let y2 = sc.base.slice(row_b, row_b);
        let y3 = sc.base.slice(2 * row_b, row_b);
        let y4 = sc.base.slice(3 * row_b, row_b);
        DFlash2Mat::matmul_multi(
            b,
            &[
                (&self.fc[0], s0, sc.ctx_c),
                (&self.fc[1], s1, y1),
                (&self.fc[2], s2, y2),
                (&self.fc[3], s3, y3),
                (&self.fc[4], s4, y4),
            ],
            total_rows,
            stream,
        )?;
        b.vec_add(sc.ctx_c, sc.ctx_c, y1, total_rows * D, stream)?;
        b.vec_add(sc.ctx_c, sc.ctx_c, y2, total_rows * D, stream)?;
        b.vec_add(sc.ctx_c, sc.ctx_c, y3, total_rows * D, stream)?;
        b.vec_add(sc.ctx_c, sc.ctx_c, y4, total_rows * D, stream)?;
        b.rms_norm(sc.ctx_c, sc.ctx_c, self.hidden_norm, total_rows, D, EPS, stream)?;

        let mut kc_ptrs = [sc.ctx_k; 8];
        let mut ks_ptrs = [sc.ctx_k; 8];
        let mut vc_ptrs = [sc.ctx_v; 8];
        let mut vs_ptrs = [sc.ctx_v; 8];
        for ly in &self.layers {
            DFlash2Mat::matmul_multi(b, &[(&ly.k, sc.ctx_c, sc.ctx_k), (&ly.v, sc.ctx_c, sc.ctx_v)], total_rows, stream)?;
            for (bi, &lane) in lanes.iter().enumerate() {
                let kv = &ly.kv_lanes[lane];
                kc_ptrs[bi] = kv.kc;
                ks_ptrs[bi] = kv.ks;
                vc_ptrs[bi] = kv.vc;
                vs_ptrs[bi] = kv.vs;
            }
            b.dspark_head_norm_rope_ctx_store_fp8_batch(
                &kc_ptrs[..bs],
                &ks_ptrs[..bs],
                &vc_ptrs[..bs],
                &vs_ptrs[..bs],
                sc.ctx_k,
                sc.ctx_v,
                ly.k_norm,
                HK,
                pos0s,
                keeps,
                m_width,
                RING,
                THETA,
                EPS,
                stream,
            )?;
        }
        b.qwen4_set_verify_layout(None);
        Ok(())
    }

    /// Wave 5B: drafts `n_draft = m_width - 1` greedy candidate tokens per lane across `B <= 8` lanes
    /// in ONE shared 5-layer FP8 DFlash2 backbone pass (`B * m_width <= 32`)!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_tokens_batch(
        &mut self,
        lanes: &[usize],
        dense: &Qwen4DenseWeights<B>,
        anchors: &[u32],
        pos0s: &[usize],
        m_width: usize,
        stream: Stream,
    ) -> Result<(Vec<Vec<u32>>, Vec<Vec<f32>>)> {
        let bs = lanes.len();
        let n_draft = m_width.saturating_sub(1);
        static FULL_BLOCK_ENV: std::sync::OnceLock<Option<bool>> = std::sync::OnceLock::new();
        let full_block_env = *FULL_BLOCK_ENV.get_or_init(|| {
            std::env::var("SMALLTIDE_DFLASH_BATCH_FULL_BLOCK")
                .ok()
                .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
        });
        let max_pos = pos0s.iter().copied().max().unwrap_or(0);
        let full_block = full_block_env.unwrap_or(bs >= 4 && max_pos <= 2048);
        // Wave 9.1 FIX: DFlash2 is a bidirectional 8-token block-diffusion model (1 anchor + 7 [MASK]).
        // Always run the 5-layer backbone at full `block_w = QWEN4_DFLASH_BLOCK = 8`, then slice `1..m_width`!
        let block_w = if full_block { QWEN4_DFLASH_BLOCK } else { m_width };
        let total_rows = bs * block_w;
        let n_draft_rows = bs * n_draft;
        debug_assert!(bs >= 1 && bs <= 8 && m_width >= 2 && m_width <= QWEN4_DFLASH_BLOCK && total_rows <= 64 && n_draft_rows <= 56);

        let b = &*self.backend;
        let sc = &self.sc;

        // 1. Upload all `B` anchor embeddings in 1 async H2D DMA.
        unsafe {
            let dst = b.pinned_as_mut_slice(sc.pinned)?;
            let f32_sl = std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut f32, bs * D);
            dense.lookup_embeddings(anchors, f32_sl);
        }
        b.memcpy_h2d_async(sc.anchor_in, 0, sc.pinned, 0, bs * D * 4, stream)?;
        let slot = sc.pos_ring.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 63;
        let poff = 128 + slot * 64;
        if self.pred_cb_dev.is_some() && self.succ_cb_dev.is_some() {
            unsafe {
                let dst = b.pinned_as_mut_slice(sc.sel_anchors_pinned)?;
                for (bi, &aid) in anchors.iter().enumerate() {
                    dst[poff + bi * 4..poff + bi * 4 + 4].copy_from_slice(&aid.to_le_bytes());
                }
            }
            b.memcpy_h2d_async(sc.sel_anchors_dev, 0, sc.sel_anchors_pinned, poff, bs * 4, stream)?;
        }
        unsafe {
            let dst = b.pinned_as_mut_slice(sc.sel_anchors_pinned)?;
            let u32_pos = std::slice::from_raw_parts_mut(dst.as_mut_ptr().add(poff + 32) as *mut u32, 8);
            u32_pos.fill(0);
            for bi in 0..bs {
                u32_pos[bi] = pos0s[bi] as u32;
            }
        }
        b.memcpy_h2d_async(sc.sel_anchors_dev, 32, sc.sel_anchors_pinned, poff + 32, 32, stream)?;
        struct DfBatchDraftPosGuard<'a, B: ComputeBackend>(&'a B);
        impl<'a, B: ComputeBackend> Drop for DfBatchDraftPosGuard<'a, B> {
            fn drop(&mut self) { self.0.dflash2_set_pos_dev(None); }
        }
        b.dflash2_set_pos_dev(Some(sc.sel_anchors_dev.slice(32, 32)));
        let _pos_guard = DfBatchDraftPosGuard(b);
        b.tag_auto_graph(
            stream,
            0x4446_32B0_0000_0000u64 ^ ((bs as u64) << 40) ^ ((block_w as u64) << 36) ^ ((m_width as u64) << 32),
        );
        b.auto_graph_no_pdl(stream, true);
        b.dflash2_fill_input_batch(sc.res, sc.anchor_in, self.mask_embed_gpu, bs, block_w, D, stream)?;
        b.rms_norm(sc.xn, sc.res, self.layers[0].in_ln, total_rows, D, EPS, stream)?;

        let scale = 1.0 / (HD as f32).sqrt();
        let mut kc_ptrs = [sc.ctx_k; 8];
        let mut ks_ptrs = [sc.ctx_k; 8];
        let mut vc_ptrs = [sc.ctx_v; 8];
        let mut vs_ptrs = [sc.ctx_v; 8];

        for (l, ly) in self.layers.iter().enumerate() {
            b.gemv_multi_rows(&[ly.attn_conv_proj.seg(sc.xn, sc.conv_coeff)], total_rows, stream)?;
            b.dflash2_conv_prepare_batch(sc.xn_conv, sc.xn, sc.conv_coeff, ly.attn_conv_base, bs, block_w, D, CONV_G, stream)?;
            DFlash2Mat::matmul_multi(
                b,
                &[(&ly.q, sc.xn_conv, sc.q), (&ly.k, sc.xn_conv, sc.kb), (&ly.v, sc.xn_conv, sc.vb)],
                total_rows,
                stream,
            )?;
            b.dspark_qk_norm_rope_batch(sc.q, sc.kb, ly.q_norm, ly.k_norm, HQ, HK, pos0s, block_w, THETA, EPS, stream)?;
            for (bi, &lane) in lanes.iter().enumerate() {
                let kv = &ly.kv_lanes[lane];
                kc_ptrs[bi] = kv.kc;
                ks_ptrs[bi] = kv.ks;
                vc_ptrs[bi] = kv.vc;
                vs_ptrs[bi] = kv.vs;
            }
            b.dflash2_attn_fp8_batch(
                sc.att,
                sc.part_o,
                sc.part_m,
                sc.part_l,
                sc.q,
                sc.kb,
                sc.vb,
                &kc_ptrs[..bs],
                &ks_ptrs[..bs],
                &vc_ptrs[..bs],
                &vs_ptrs[..bs],
                pos0s,
                block_w,
                WINDOW,
                RING,
                HQ,
                HK,
                scale,
                stream,
            )?;
            DFlash2Mat::matmul_multi(b, &[(&ly.o, sc.att, sc.tmp)], total_rows, stream)?;
            b.dflash2_conv_finish_add_rmsnorm_batch(
                sc.res,
                sc.xn,
                sc.tmp,
                sc.conv_coeff,
                ly.attn_conv_base,
                ly.post_ln,
                bs,
                block_w,
                D,
                CONV_G,
                EPS,
                stream,
            )?;

            b.gemv_multi_rows(&[ly.mlp_conv_proj.seg(sc.xn, sc.conv_coeff)], total_rows, stream)?;
            b.dflash2_conv_prepare_batch(sc.xn_conv, sc.xn, sc.conv_coeff, ly.mlp_conv_base, bs, block_w, D, CONV_G, stream)?;
            DFlash2Mat::matmul_multi(b, &[(&ly.gate, sc.xn_conv, sc.g), (&ly.up, sc.xn_conv, sc.u)], total_rows, stream)?;
            ly.down.matmul_swiglu(b, sc.tmp, sc.g, sc.u, total_rows, stream)?;
            let next_ln = if l + 1 < self.layers.len() {
                self.layers[l + 1].in_ln
            } else {
                self.norm_w
            };
            b.dflash2_conv_finish_add_rmsnorm_batch(
                sc.res,
                sc.xn,
                sc.tmp,
                sc.conv_coeff,
                ly.mlp_conv_base,
                next_ln,
                bs,
                block_w,
                D,
                CONV_G,
                EPS,
                stream,
            )?;
        }

        // Pack only the leading `n_draft = m_width - 1` draft rows (excluding anchor row 0 and tail masks) into `batch_hb`.
        let mut copies = Vec::with_capacity(bs);
        for bi in 0..bs {
            let src_off = (bi * block_w + 1) * D * 4;
            let dst_off = bi * n_draft * D * 4;
            let bytes = n_draft * D * 4;
            copies.push((sc.batch_hb.slice(dst_off, bytes), sc.xn.slice(src_off, bytes), n_draft * D));
        }
        b.vec_copy_batch(&copies, stream)?;

        // Project `sel_hidden_proj` for all `n_draft_rows` in 1 call!
        b.gemv_multi_rows(&[self.sel_hidden_proj.seg(sc.batch_hb, sc.batch_h_proj)], n_draft_rows, stream)?;

        // Score unary logits + exact Top-16 in chunks of <= 7 rows (Q4 draft head fast path!).
        let nv = Self::effective_draft_vocab(self.vocab);
        let use_q4_draft = std::env::var("SMALLTIDE_DFLASH_Q4_HEAD").map_or(true, |v| v.trim() != "0");
        let mut off = 0usize;
        while off < n_draft_rows {
            let take = (n_draft_rows - off).min(if use_q4_draft { 48 } else { QWEN4_DFLASH_BLOCK - 1 });
            let hb_c = sc.batch_hb.slice(off * D * 4, take * D * 4);
            let tv_c = sc.batch_topk_val.slice(off * TOP_K * 4, take * TOP_K * 4);
            let ti_c = sc.batch_topk_idx.slice(off * TOP_K * 4, take * TOP_K * 4);
            let mut did_q4 = false;
            if use_q4_draft {
                if let Some(ref cert) = dense.lm_head_q4_cert {
                    match dense.lm_head {
                        crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } => {
                            let eff_nv = nv.min(n_rows).min(cert.n_rows);
                            let (spec_s, spec_e) = if n_rows >= 248_104 && eff_nv < 248_040 {
                                (248_040usize, 248_104usize)
                            } else {
                                (0usize, 0usize)
                            };
                            if b.lmhead_q4_draft_topk16(
                                tv_c, ti_c, sc.base, hb_c, w, scales,
                                cert.q4_w, cert.q4_meta, cert.best_lb_bits,
                                take, eff_nv, spec_s, spec_e, k_cols, stream,
                            ).is_ok() {
                                did_q4 = true;
                            }
                        }
                        crate::weights::Qwen4LinearWeight::Bf16 { w, n_rows, k_cols } => {
                            let eff_nv = nv.min(n_rows).min(cert.n_rows);
                            let (spec_s, spec_e) = if n_rows >= 248_104 && eff_nv < 248_040 {
                                (248_040usize, 248_104usize)
                            } else {
                                (0usize, 0usize)
                            };
                            if b.lmhead_q4_draft_topk16_bf16(
                                tv_c, ti_c, sc.base, hb_c, w,
                                cert.q4_w, cert.q4_meta, cert.best_lb_bits,
                                take, eff_nv, spec_s, spec_e, k_cols, stream,
                            ).is_ok() {
                                did_q4 = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if !did_q4 {
                match dense.lm_head {
                    crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } => {
                        let eff_nv = nv.min(n_rows);
                        let lm_seg = GemvSegment {
                            w: w.slice(0, eff_nv * k_cols),
                            row_scales: Some(scales.slice(0, eff_nv * 4)),
                            x: hb_c,
                            y: sc.base,
                            n_rows: eff_nv,
                            k_cols,
                            is_bf16: false,
                        };
                        b.gemv_multi_rows(&[lm_seg], take, stream)?;
                    }
                    _ => {
                        dense.lm_head.matmul_rows_prefix(b, sc.base, hb_c, take, nv, stream)?;
                    }
                }
                b.topk16_rows(tv_c, ti_c, sc.part_val, sc.part_idx, sc.base, take, nv, stream)?;
            }
            off += take;
        }

        if let (Some(p_cb), Some(s_cb)) = (self.pred_cb_dev, self.succ_cb_dev) {
            let t_gpu = std::time::Instant::now();
            b.dflash2_select_chain_gpu(
                sc.sel_gpu_ids, sc.sel_gpu_confs, sc.sel_anchors_dev,
                sc.batch_topk_val, sc.batch_topk_idx, sc.batch_h_proj,
                p_cb, s_cb, bs, n_draft, R, TOP_K, stream,
            )?;
            let mut out_bytes = [0u8; 2 * 56 * 4];
            b.memcpy_d2h_sync(&mut out_bytes, sc.sel_gpu_out, 0, stream)?;
            let id_bytes = &out_bytes[..56 * 4];
            let cf_bytes = &out_bytes[56 * 4..];
            let mut all_ids = Vec::with_capacity(bs);
            let mut all_confs = Vec::with_capacity(bs);
            for bi in 0..bs {
                let mut out = Vec::with_capacity(n_draft);
                let mut confs = Vec::with_capacity(n_draft);
                for pos in 0..n_draft {
                    let row = bi * n_draft + pos;
                    out.push(u32::from_le_bytes(id_bytes[row * 4..row * 4 + 4].try_into().unwrap()));
                    confs.push(f32::from_le_bytes(cf_bytes[row * 4..row * 4 + 4].try_into().unwrap()));
                }
                all_ids.push(out);
                all_confs.push(confs);
            }
            static W6A_PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *W6A_PROF.get_or_init(|| std::env::var("SMALLTIDE_W6A_PROF").map_or(false, |v| v.trim() == "1")) {
                eprintln!("[w10-draft] B={bs} m={m_width} n_draft={n_draft_rows} gpu_sel+d2h={}us", t_gpu.elapsed().as_micros());
            }
            return Ok((all_ids, all_confs));
        }

        // Wave 6A.4: Single contiguous D2H readback of `batch_sel_out` (1 sync instead of 3!)
        // + fast 4-wide BF16 pairwise codebook dot loop.
        let t_d2h = std::time::Instant::now();
        let mut raw_all = [0u8; 56 * (TOP_K * 2 + R) * 4];
        let tv_off = 0usize;
        let ti_off = 56 * TOP_K * 4;
        let hp_off = 2 * 56 * TOP_K * 4;
        let total_d2h = hp_off + n_draft_rows * R * 4;
        b.memcpy_d2h_sync(&mut raw_all[..total_d2h], sc.batch_sel_out.slice(0, total_d2h), 0, stream)?;
        let d2h_us = t_d2h.elapsed().as_micros();

        let t_sel = std::time::Instant::now();
        let rd_f32 = |off: usize| f32::from_le_bytes(raw_all[off..off + 4].try_into().unwrap());
        let rd_u32 = |off: usize| u32::from_le_bytes(raw_all[off..off + 4].try_into().unwrap());

        let pred_u16: &[u16] = unsafe {
            std::slice::from_raw_parts(self.pred_cb.as_ptr() as *const u16, self.pred_cb.len() / 2)
        };
        let succ_u16: &[u16] = unsafe {
            std::slice::from_raw_parts(self.succ_cb.as_ptr() as *const u16, self.succ_cb.len() / 2)
        };

        let mut all_ids = Vec::with_capacity(bs);
        let mut all_confs = Vec::with_capacity(bs);
        for bi in 0..bs {
            let mut out = Vec::with_capacity(n_draft);
            let mut confs = Vec::with_capacity(n_draft);
            let mut pred = anchors[bi] as usize;
            let mut q_vec = [0.0f32; R];
            for pos in 0..n_draft {
                let row = bi * n_draft + pos;
                let pred_row = &pred_u16[pred * R..(pred + 1) * R];
                let hp_row = hp_off + row * R * 4;
                for r in 0..R {
                    q_vec[r] = f32::from_bits((pred_row[r] as u32) << 16) * rd_f32(hp_row + r * 4);
                }
                let mut best_id = 0u32;
                let mut best_score = f32::NEG_INFINITY;
                let mut scores = [f32::NEG_INFINITY; TOP_K];
                for c in 0..TOP_K {
                    let slot = row * TOP_K + c;
                    let cid = rd_u32(ti_off + slot * 4);
                    let unary = rd_f32(tv_off + slot * 4);
                    let succ_row = &succ_u16[cid as usize * R..(cid as usize + 1) * R];
                    let (mut a0, mut a1, mut a2, mut a3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    let mut r = 0usize;
                    while r < R {
                        a0 += q_vec[r] * f32::from_bits((succ_row[r] as u32) << 16);
                        a1 += q_vec[r + 1] * f32::from_bits((succ_row[r + 1] as u32) << 16);
                        a2 += q_vec[r + 2] * f32::from_bits((succ_row[r + 2] as u32) << 16);
                        a3 += q_vec[r + 3] * f32::from_bits((succ_row[r + 3] as u32) << 16);
                        r += 4;
                    }
                    let sc_tot = unary + (a0 + a1) + (a2 + a3);
                    scores[c] = sc_tot;
                    if sc_tot > best_score {
                        best_score = sc_tot;
                        best_id = cid;
                    }
                }
                let mut z = 0.0f32;
                for &s in &scores {
                    if s.is_finite() {
                        z += (s - best_score).exp();
                    }
                }
                out.push(best_id);
                confs.push(if z > 0.0 { 1.0 / z } else { 0.0 });
                pred = best_id as usize;
            }
            all_ids.push(out);
            all_confs.push(confs);
        }
        static W6A_PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *W6A_PROF.get_or_init(|| std::env::var("SMALLTIDE_W6A_PROF").map_or(false, |v| v.trim() == "1")) {
            let sel_us = t_sel.elapsed().as_micros();
            eprintln!("[w6a-draft] B={bs} m={m_width} n_draft={n_draft_rows} d2h={d2h_us}us sel={sel_us}us");
        }
        Ok((all_ids, all_confs))
    }

    /// Captures one lane's 5-layer DFlash2 sliding-window FP8 KV ring (`~5.3 MiB`) to Host RAM.
    pub fn capture_kv_lane(
        &self,
        lane: usize,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<DFlash2KvSnapshot> {
        let kc_b = RING * HK * HD;
        let ks_b = RING * HK * 4;
        let per_layer = 2 * (kc_b + ks_b);
        let mut data = vec![0u8; self.layers.len() * per_layer];
        let mut off = 0usize;
        for ly in &self.layers {
            let kv = &ly.kv_lanes[lane];
            d2h_via_pinned(&*self.backend, &mut data[off..off + kc_b], kv.kc, 0, pinned, stream)?;
            off += kc_b;
            d2h_via_pinned(&*self.backend, &mut data[off..off + ks_b], kv.ks, 0, pinned, stream)?;
            off += ks_b;
            d2h_via_pinned(&*self.backend, &mut data[off..off + kc_b], kv.vc, 0, pinned, stream)?;
            off += kc_b;
            d2h_via_pinned(&*self.backend, &mut data[off..off + ks_b], kv.vs, 0, pinned, stream)?;
            off += ks_b;
        }
        Ok(DFlash2KvSnapshot { data })
    }

    /// Restores one lane's 5-layer DFlash2 sliding-window FP8 KV ring from Host RAM.
    pub fn restore_kv_lane(
        &self,
        lane: usize,
        snap: &DFlash2KvSnapshot,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<()> {
        let kc_b = RING * HK * HD;
        let ks_b = RING * HK * 4;
        let mut off = 0usize;
        for ly in &self.layers {
            let kv = &ly.kv_lanes[lane];
            h2d_via_pinned(&*self.backend, kv.kc, 0, &snap.data[off..off + kc_b], pinned, stream)?;
            off += kc_b;
            h2d_via_pinned(&*self.backend, kv.ks, 0, &snap.data[off..off + ks_b], pinned, stream)?;
            off += ks_b;
            h2d_via_pinned(&*self.backend, kv.vc, 0, &snap.data[off..off + kc_b], pinned, stream)?;
            off += kc_b;
            h2d_via_pinned(&*self.backend, kv.vs, 0, &snap.data[off..off + ks_b], pinned, stream)?;
            off += ks_b;
        }
        Ok(())
    }
}

impl<B: ComputeBackend> Drop for Qwen4DFlash2Drafter<B> {
    fn drop(&mut self) {
        let b = &*self.backend;
        for m in &self.fc {
            m.free(b);
        }
        let _ = b.free_device(self.hidden_norm);
        let _ = b.free_device(self.norm_w);
        let _ = b.free_device(self.mask_embed_gpu);
        self.sel_hidden_proj.free(b);
        for ly in &self.layers {
            let _ = b.free_device(ly.in_ln);
            let _ = b.free_device(ly.post_ln);
            let _ = b.free_device(ly.attn_conv_base);
            ly.attn_conv_proj.free(b);
            let _ = b.free_device(ly.mlp_conv_base);
            ly.mlp_conv_proj.free(b);
            ly.q.free(b);
            ly.k.free(b);
            ly.v.free(b);
            ly.o.free(b);
            ly.gate.free(b);
            ly.up.free(b);
            ly.down.free(b);
            let _ = b.free_device(ly.q_norm);
            let _ = b.free_device(ly.k_norm);
            for kv in &ly.kv_lanes {
                let _ = b.free_device(kv.kc);
                let _ = b.free_device(kv.ks);
                let _ = b.free_device(kv.vc);
                let _ = b.free_device(kv.vs);
            }
        }
        let bufs = [
            self.sc.anchor_in, self.sc.res, self.sc.xn, self.sc.xn_conv, self.sc.tmp,
            self.sc.conv_coeff, self.sc.q, self.sc.kb, self.sc.vb, self.sc.att,
            self.sc.part_o, self.sc.part_m, self.sc.part_l, self.sc.g, self.sc.u,
            self.sc.ctx_c, self.sc.ctx_tmp, self.sc.ctx_k, self.sc.ctx_v, self.sc.base,
            self.sc.part_val, self.sc.part_idx, self.sc.sel_out,
            self.sc.batch_hb, self.sc.batch_sel_out,
            self.sc.sel_gpu_out, self.sc.sel_samp_out, self.sc.sel_anchors_dev,
        ];
        for buf in bufs {
            let _ = b.free_device(buf);
        }
        if let Some(p) = self.pred_cb_dev { let _ = b.free_device(p); }
        if let Some(p) = self.succ_cb_dev { let _ = b.free_device(p); }
        let _ = b.free_pinned(self.sc.sel_anchors_pinned);
        let _ = b.free_pinned(self.sc.pinned);
    }
}
