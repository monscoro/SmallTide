//! DFlash 2 block-diffusion drafter for Qwen4-35B-A3B (`RadixArk/Qwen4-35B-A3B-Dflash2`):
//! - 5 sliding-window (2048) GQA layers (`D=2048, HQ=16, HK=2, HD=128, FF=6144, theta=1e7`)
//! - 5 target taps (`target_layer_ids = [19, 23, 27, 31, 35]`) projected via `fc [2048, 5*2048]`
//! - 2-tap grouped dynamic causal conv (`conv_group_size=16`, `proj_out=512`) around attn & MLP
//! - Rank-256 pairwise candidate selector over target `lm_head`'s exact Top-16 candidates
//! - Memory optimized for 16 GB cards: FP8 backbone (`~256 MiB` VRAM) + 2064-slot FP8 KV ring
//!   (`~10 MiB` VRAM); both BF16 codebooks (`242 MiB`) stay in ordinary Host RAM (0 VRAM)!

use crate::kv_pager::{d2h_via_pinned, h2d_via_pinned};
use crate::weights::Qwen4DenseWeights;
use smalltide_core::backend::GemvSegment;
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
const MAX_ATTN_SPLITS: usize = 16;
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
    q: Fp8Mat,
    k: Fp8Mat,
    v: Fp8Mat,
    o: Fp8Mat,
    gate: Fp8Mat,
    up: Fp8Mat,
    down: Fp8Mat,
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
    pinned: PinnedBuf,
}

pub struct Qwen4DFlash2Drafter<B: ComputeBackend> {
    backend: Arc<B>,
    fc: [Fp8Mat; 5],
    hidden_norm: DeviceBuf,
    layers: Vec<DFlash2Layer>,
    norm_w: DeviceBuf,
    mask_embed_gpu: DeviceBuf,
    sel_hidden_proj: Fp8Mat,
    pred_cb: Vec<u8>,
    succ_cb: Vec<u8>,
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

        // Split `fc.weight [D, 5*D]` into 5 `[D, D]` FP8 blocks.
        let fc_full = read_fp8_matrix(&mut f, &hdr, base, "fc.weight")?;
        if fc_full.n_rows != D || fc_full.k_cols != 5 * D {
            return Err(SmallTideError::InvalidModel(format!(
                "Qwen4 DFlash2 fc.weight shape [{}, {}] != [{}, {}]",
                fc_full.n_rows,
                fc_full.k_cols,
                D,
                5 * D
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
            fc_vec.push(Fp8Mat {
                data,
                row_scales,
                n_rows: D,
                k_cols: D,
            });
        }
        let fc: [Fp8Mat; 5] = fc_vec.try_into().ok().unwrap();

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
            let q = load_fp8(&mut f, &format!("{p}.self_attn.q_proj.weight"), &mut vram)?;
            let k = load_fp8(&mut f, &format!("{p}.self_attn.k_proj.weight"), &mut vram)?;
            let v = load_fp8(&mut f, &format!("{p}.self_attn.v_proj.weight"), &mut vram)?;
            let o = load_fp8(&mut f, &format!("{p}.self_attn.o_proj.weight"), &mut vram)?;
            let gate = load_fp8(&mut f, &format!("{p}.mlp.gate_proj.weight"), &mut vram)?;
            let up = load_fp8(&mut f, &format!("{p}.mlp.up_proj.weight"), &mut vram)?;
            let down = load_fp8(&mut f, &format!("{p}.mlp.down_proj.weight"), &mut vram)?;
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

        let mut a = |n: usize| -> Result<DeviceBuf> {
            let b = backend.alloc_device(n * 4)?;
            vram += n * 4;
            Ok(b)
        };

        let sc = Scratch {
            anchor_in: a(D)?,
            res: a(QWEN4_DFLASH_BLOCK * D)?,
            xn: a(QWEN4_DFLASH_BLOCK * D)?,
            xn_conv: a(QWEN4_DFLASH_BLOCK * D)?,
            tmp: a(QWEN4_DFLASH_BLOCK * D)?,
            conv_coeff: a(QWEN4_DFLASH_BLOCK * CONV_PROJ_OUT)?,
            q: a(QWEN4_DFLASH_BLOCK * HQ * HD)?,
            kb: a(QWEN4_DFLASH_BLOCK * HK * HD)?,
            vb: a(QWEN4_DFLASH_BLOCK * HK * HD)?,
            att: a(QWEN4_DFLASH_BLOCK * HQ * HD)?,
            part_o: a(QWEN4_DFLASH_BLOCK * HQ * MAX_ATTN_SPLITS * HD)?,
            part_m: a(QWEN4_DFLASH_BLOCK * HQ * MAX_ATTN_SPLITS)?,
            part_l: a(QWEN4_DFLASH_BLOCK * HQ * MAX_ATTN_SPLITS)?,
            g: a(QWEN4_DFLASH_BLOCK * FF)?,
            u: a(QWEN4_DFLASH_BLOCK * FF)?,
            ctx_c: a(chunk * D)?,
            ctx_tmp: a(chunk * D)?,
            ctx_k: a(chunk * HK * HD)?,
            ctx_v: a(chunk * HK * HD)?,
            base: a((QWEN4_DFLASH_BLOCK - 1) * vocab)?,
            part_val: a((QWEN4_DFLASH_BLOCK - 1) * num_topk_blocks * TOP_K)?,
            part_idx: a((QWEN4_DFLASH_BLOCK - 1) * num_topk_blocks * TOP_K)?,
            sel_out,
            topk_val,
            topk_idx,
            h_proj,
            pinned: backend.alloc_pinned(8 * D * 4)?,
        };

        eprintln!(
            "[qwen4-dflash2] Loaded 5L FP8 drafter: {:.1} MiB VRAM (+ {:.0} MiB RAM codebooks)",
            vram as f64 / (1024.0 * 1024.0),
            (pred_cb.len() + succ_cb.len()) as f64 / (1024.0 * 1024.0),
        );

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
                .unwrap_or(131_072)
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
        let mut off = 0usize;
        while off < m {
            let take = (m - off).min(self.chunk);
            if take <= 8 {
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
                b.gemv_multi_rows(
                    &[
                        self.fc[0].seg(s0, sc.ctx_c),
                        self.fc[1].seg(s1, y1),
                        self.fc[2].seg(s2, y2),
                        self.fc[3].seg(s3, y3),
                        self.fc[4].seg(s4, y4),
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
                    b.gemm_fp8_rows(dst, src, self.fc[t].data, self.fc[t].row_scales, take, D, D, stream)?;
                    if t > 0 {
                        b.vec_add(sc.ctx_c, sc.ctx_c, sc.ctx_tmp, take * D, stream)?;
                    }
                }
            }
            b.rms_norm(sc.ctx_c, sc.ctx_c, self.hidden_norm, take, D, EPS, stream)?;

            let kvd = HK * HD;
            for ly in &self.layers {
                let kv = &ly.kv_lanes[lane];
                if take <= 8 {
                    let segs = [ly.k.seg(sc.ctx_c, sc.ctx_k), ly.v.seg(sc.ctx_c, sc.ctx_v)];
                    b.gemv_multi_rows(&segs, take, stream)?;
                } else {
                    b.gemm_fp8_rows(sc.ctx_k, sc.ctx_c, ly.k.data, ly.k.row_scales, take, kvd, D, stream)?;
                    b.gemm_fp8_rows(sc.ctx_v, sc.ctx_c, ly.v.data, ly.v.row_scales, take, kvd, D, stream)?;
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
        b.tag_auto_graph(stream, 0x4446_3200_0000_0000u64 | ((lane as u64) << 8) | (n as u64));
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
            b.gemv_multi_rows(
                &[
                    ly.q.seg(sc.xn_conv, sc.q),
                    ly.k.seg(sc.xn_conv, sc.kb),
                    ly.v.seg(sc.xn_conv, sc.vb),
                ],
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
            b.gemv_multi_rows(&[ly.o.seg(sc.att, sc.tmp)], QWEN4_DFLASH_BLOCK, stream)?;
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
            b.gemv_multi_rows(&[ly.gate.seg(sc.xn_conv, sc.g), ly.up.seg(sc.xn_conv, sc.u)], QWEN4_DFLASH_BLOCK, stream)?;
            b.gemm_fp8_swiglu_rows(sc.tmp, sc.g, sc.u, ly.down.data, ly.down.row_scales, QWEN4_DFLASH_BLOCK, D, FF, stream)?;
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

        unsafe {
            let dst = b.pinned_as_mut_slice(sc.pinned)?;
            let f32_sl = std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut f32, D);
            dense.lookup_embeddings(&[anchor], f32_sl);
        }
        b.memcpy_h2d_async(sc.res, 0, sc.pinned, 0, D * 4, stream)?;
        b.tag_auto_graph(stream, 0x4446_3200_0000_0000u64 | ((lane as u64) << 8) | (n as u64));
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
            b.gemv_multi_rows(
                &[
                    ly.q.seg(sc.xn_conv, sc.q),
                    ly.k.seg(sc.xn_conv, sc.kb),
                    ly.v.seg(sc.xn_conv, sc.vb),
                ],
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
            b.gemv_multi_rows(&[ly.o.seg(sc.att, sc.tmp)], QWEN4_DFLASH_BLOCK, stream)?;
            b.dflash2_conv_finish_add_rmsnorm(
                sc.res, sc.xn, sc.tmp, sc.conv_coeff, ly.attn_conv_base, ly.post_ln,
                QWEN4_DFLASH_BLOCK, D, CONV_G, EPS, stream,
            )?;

            b.gemv_multi_rows(&[ly.mlp_conv_proj.seg(sc.xn, sc.conv_coeff)], QWEN4_DFLASH_BLOCK, stream)?;
            b.dflash2_conv_prepare(sc.xn_conv, sc.xn, sc.conv_coeff, ly.mlp_conv_base, QWEN4_DFLASH_BLOCK, D, CONV_G, stream)?;
            b.gemv_multi_rows(&[ly.gate.seg(sc.xn_conv, sc.g), ly.up.seg(sc.xn_conv, sc.u)], QWEN4_DFLASH_BLOCK, stream)?;
            b.gemm_fp8_swiglu_rows(sc.tmp, sc.g, sc.u, ly.down.data, ly.down.row_scales, QWEN4_DFLASH_BLOCK, D, FF, stream)?;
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

        let nv = Self::effective_draft_vocab(self.vocab);
        let hb = sc.xn.slice(D * 4, n * D * 4);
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

        let mut raw = [0u8; ((QWEN4_DFLASH_BLOCK - 1) * TOP_K * 2 + (QWEN4_DFLASH_BLOCK - 1) * R) * 4];
        b.memcpy_d2h_sync(&mut raw, sc.sel_out, 0, stream)?;

        let val_off = 0usize;
        let idx_off = (QWEN4_DFLASH_BLOCK - 1) * TOP_K * 4;
        let hp_off = idx_off + (QWEN4_DFLASH_BLOCK - 1) * TOP_K * 4;
        let rd_f32 = |off: usize| f32::from_le_bytes(raw[off..off + 4].try_into().unwrap());
        let rd_u32 = |off: usize| u32::from_le_bytes(raw[off..off + 4].try_into().unwrap());

        // Calibrated proposal temperature (`draw_scale = 0.4`, adapted from Basalt): sharpening the
        // 5-layer drafter's softmax aligns its entropy with the 40-layer target model, maximizing
        // Leviathan acceptance `sum min(p, q)` while remaining 100% mathematically lossless!
        static DRAW_SCALE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let draw_scale = *DRAW_SCALE.get_or_init(|| {
            std::env::var("SMALLTIDE_DFLASH_DRAW_SCALE")
                .ok()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(0.40)
                .clamp(0.0, 2.0)
        });
        let eff_temp = temperature * draw_scale;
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
        ];
        for buf in bufs {
            let _ = b.free_device(buf);
        }
        let _ = b.free_pinned(self.sc.pinned);
    }
}
