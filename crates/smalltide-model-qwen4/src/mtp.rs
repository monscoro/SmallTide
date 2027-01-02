//! Native Qwen4-35B-A3B Multi-Token Prediction (MTP) drafter (`mtp.layers.0` QSA + 256-expert MoE).
//!
//! Ships right inside the base `Qwen4-35B-A3B` checkpoint (`model-00010` + `model-00011`, no
//! separate drafter download needed!). Packs MTP's 256 BF16 experts once into an NVFP4 cache file
//! (`mtp_experts_nvfp4.stide`, ~433 MiB) and runs through the exact same CUDA & ROCm HIP QSA,
//! Hyper-Connection, and NVFP4 MoE kernels as the target model.

use crate::config::Qwen4Config;
use crate::forward::run_hc_pre;
use crate::kv_pager::{Qwen4KvPool, QWEN4_KV_PAGE_POS};
use crate::packer::ShardedSafetensors;
use crate::state::{Qwen4QsaLayerState, Qwen4Scratch};
use crate::weights::{
    matmul_multi_rows, DensePrecision, Qwen4DenseWeights, Qwen4HcWeights, Qwen4LinearWeight,
    Qwen4QsaWeights, Uploader,
};
use smalltide_core::backend::{GroupedMoeParams, MoeDispatchParams};
use smalltide_core::{
    ComputeBackend, DType, DeviceBuf, PinnedBuf, Result, SmallTideError, Stream,
};
use smalltide_io::quant::{bf16_to_f32, decode_fp8_e4m3fn, f32_to_fp8_e4m3fn};
use smalltide_io::stide_pack::{ExpertSlabHeader, ExpertSlabLayout};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const MTP_STIDE_MAGIC: &[u8; 8] = b"STMTP001";

/// Quantizes a BF16 `[rows, cols]` (`cols % 16 == 0`) matrix into NVFP4 packed weights
/// (`[rows, cols/2]`), FP8 E4M3 16-elem scales (`[rows, cols/16]`), and tensor `outer_scale`.
fn quantize_bf16_to_nvfp4(
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<u8>, f32) {
    debug_assert_eq!(bf16_bytes.len(), rows * cols * 2);
    debug_assert_eq!(cols % 16, 0);

    let n = rows * cols;
    let mut vals = vec![0.0f32; n];
    let mut tensor_amax = 0.0f32;
    for i in 0..n {
        let bits = u16::from_le_bytes([bf16_bytes[2 * i], bf16_bytes[2 * i + 1]]);
        let v = bf16_to_f32(bits);
        vals[i] = v;
        let a = v.abs();
        if a > tensor_amax {
            tensor_amax = a;
        }
    }
    let outer_scale = if tensor_amax > 0.0 {
        (tensor_amax / (6.0 * 448.0)).max(1e-30)
    } else {
        1.0
    };
    let inv_outer_6 = 1.0 / (6.0 * outer_scale);

    let blocks_per_row = cols / 16;
    let mut w_out = vec![0u8; rows * (cols / 2)];
    let mut s_out = vec![0u8; rows * blocks_per_row];

    #[inline(always)]
    fn quant_e2m1(v: f32) -> u8 {
        let sign = if v < 0.0 { 8u8 } else { 0u8 };
        let a = v.abs();
        let mag = if a < 0.25 {
            0u8
        } else if a < 0.75 {
            1u8
        } else if a < 1.25 {
            2u8
        } else if a < 1.75 {
            3u8
        } else if a < 2.50 {
            4u8
        } else if a < 3.50 {
            5u8
        } else if a < 5.00 {
            6u8
        } else {
            7u8
        };
        sign | mag
    }

    for r in 0..rows {
        let row_v = &vals[r * cols..(r + 1) * cols];
        let row_w = &mut w_out[r * (cols / 2)..(r + 1) * (cols / 2)];
        let row_s = &mut s_out[r * blocks_per_row..(r + 1) * blocks_per_row];
        for b in 0..blocks_per_row {
            let base = b * 16;
            let mut blk_amax = 0.0f32;
            for j in 0..16 {
                let a = row_v[base + j].abs();
                if a > blk_amax {
                    blk_amax = a;
                }
            }
            let s_u8 = f32_to_fp8_e4m3fn(blk_amax * inv_outer_6);
            row_s[b] = s_u8;
            let eff_s = decode_fp8_e4m3fn(s_u8) * outer_scale;
            let inv_s = if eff_s > 0.0 { 1.0 / eff_s } else { 0.0 };
            for k in 0..8 {
                let lo = quant_e2m1(row_v[base + 2 * k] * inv_s);
                let hi = quant_e2m1(row_v[base + 2 * k + 1] * inv_s);
                row_w[b * 8 + k] = lo | (hi << 4);
            }
        }
    }
    (w_out, s_out, outer_scale)
}

/// Loads or packs the 256 MTP experts into contiguous NVFP4 slabs (`256 * slab_bytes` = 433 MiB).
fn load_or_pack_mtp_experts(
    cfg: &Qwen4Config,
    st: &mut ShardedSafetensors,
    model_dir: &Path,
) -> Result<(Vec<u8>, usize)> {
    let layout = ExpertSlabLayout::for_nvfp4(cfg.hidden_size, cfg.moe_intermediate_size);
    let n_exp = cfg.num_experts;
    let total_bytes = n_exp * layout.aligned_slab_bytes;
    let cache_path = model_dir.join("mtp_experts_nvfp4.stide");

    if cache_path.exists() {
        let mut f = File::open(&cache_path)?;
        let mut hdr = [0u8; 16];
        if f.read_exact(&mut hdr).is_ok() && &hdr[0..8] == MTP_STIDE_MAGIC {
            let stored_n = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
            let stored_slab = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
            if stored_n == n_exp && stored_slab == layout.aligned_slab_bytes {
                let mut raw = vec![0u8; total_bytes];
                if f.read_exact(&mut raw).is_ok() {
                    return Ok((raw, layout.aligned_slab_bytes));
                }
            }
        }
    }

    let t0 = Instant::now();
    eprintln!("[qwen4-mtp] Quantizing {n_exp} BF16 MTP experts -> NVFP4 cache ({:.1} MiB)...", total_bytes as f64 / (1024.0 * 1024.0));
    let (gu_dt, gu_sh, gu_raw) = st.read_tensor_bytes("mtp.layers.0.mlp.experts.gate_up_proj")?;
    let (dn_dt, dn_sh, dn_raw) = st.read_tensor_bytes("mtp.layers.0.mlp.experts.down_proj")?;
    let h = cfg.hidden_size;
    let inter = cfg.moe_intermediate_size;
    if gu_dt != "BF16" || dn_dt != "BF16" || gu_sh != [n_exp, 2 * inter, h] || dn_sh != [n_exp, h, inter] {
        return Err(SmallTideError::InvalidModel(format!(
            "unexpected MTP expert tensor formats: gate_up={gu_dt}{gu_sh:?}, down={dn_dt}{dn_sh:?}"
        )));
    }

    let mut out = vec![0u8; total_bytes];
    let slab_b = layout.aligned_slab_bytes;
    let w13_w_row = h / 2;
    let w13_s_row = h / 16;
    let gu_exp_bytes = 2 * inter * h * 2;
    let dn_exp_bytes = h * inter * 2;

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().min(16))
        .unwrap_or(4);
    let chunk_exps = n_exp.div_ceil(n_threads);
    std::thread::scope(|s| {
        let mut rem = out.as_mut_slice();
        let mut e0 = 0usize;
        while e0 < n_exp {
            let take = (n_exp - e0).min(chunk_exps);
            let (chunk_out, rest) = rem.split_at_mut(take * slab_b);
            rem = rest;
            let gu_ref = &gu_raw;
            let dn_ref = &dn_raw;
            let start_e = e0;
            s.spawn(move || {
                for local in 0..take {
                    let e = start_e + local;
                    let slab = &mut chunk_out[local * slab_b..(local + 1) * slab_b];
                    let gu_slice = &gu_ref[e * gu_exp_bytes..(e + 1) * gu_exp_bytes];
                    let gate_bf16 = &gu_slice[..inter * h * 2];
                    let up_bf16 = &gu_slice[inter * h * 2..];
                    let dn_bf16 = &dn_ref[e * dn_exp_bytes..(e + 1) * dn_exp_bytes];

                    let (gate_w, gate_s, gate_s2) = quantize_bf16_to_nvfp4(gate_bf16, inter, h);
                    let (up_w, up_s, up_s2) = quantize_bf16_to_nvfp4(up_bf16, inter, h);
                    let (down_w, down_s, down_s2) = quantize_bf16_to_nvfp4(dn_bf16, h, inter);

                    let mut reserved = [0u32; 9];
                    reserved[0] = up_s2.to_bits();
                    reserved[1] = 1u32; // plain SwiGLU
                    let hdr = ExpertSlabHeader {
                        w13_outer_scale: gate_s2,
                        w2_outer_scale: down_s2,
                        w13_weight_offset: layout.w13_weight_offset as u32,
                        w13_scale_offset: layout.w13_scale_offset as u32,
                        w2_weight_offset: layout.w2_weight_offset as u32,
                        w2_scale_offset: layout.w2_scale_offset as u32,
                        dtype_tag: 0,
                        _reserved: reserved,
                    };
                    let hdr_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(
                            (&hdr as *const ExpertSlabHeader) as *const u8,
                            std::mem::size_of::<ExpertSlabHeader>(),
                        )
                    };
                    slab[..64].copy_from_slice(hdr_bytes);
                    {
                        let dst = &mut slab[layout.w13_weight_offset..layout.w13_weight_offset + layout.w13_weight_bytes];
                        for r in 0..inter {
                            dst[(2 * r) * w13_w_row..(2 * r + 1) * w13_w_row]
                                .copy_from_slice(&gate_w[r * w13_w_row..(r + 1) * w13_w_row]);
                            dst[(2 * r + 1) * w13_w_row..(2 * r + 2) * w13_w_row]
                                .copy_from_slice(&up_w[r * w13_w_row..(r + 1) * w13_w_row]);
                        }
                    }
                    {
                        let dst = &mut slab[layout.w13_scale_offset..layout.w13_scale_offset + layout.w13_scale_bytes];
                        for r in 0..inter {
                            dst[(2 * r) * w13_s_row..(2 * r + 1) * w13_s_row]
                                .copy_from_slice(&gate_s[r * w13_s_row..(r + 1) * w13_s_row]);
                            dst[(2 * r + 1) * w13_s_row..(2 * r + 2) * w13_s_row]
                                .copy_from_slice(&up_s[r * w13_s_row..(r + 1) * w13_s_row]);
                        }
                    }
                    slab[layout.w2_weight_offset..layout.w2_weight_offset + layout.w2_weight_bytes]
                        .copy_from_slice(&down_w);
                    slab[layout.w2_scale_offset..layout.w2_scale_offset + layout.w2_scale_bytes]
                        .copy_from_slice(&down_s);
                }
            });
            e0 += take;
        }
    });

    if let Ok(file) = OpenOptions::new().create(true).write(true).truncate(true).open(&cache_path) {
        let mut bw = BufWriter::with_capacity(8 * 1024 * 1024, file);
        let _ = bw.write_all(MTP_STIDE_MAGIC);
        let _ = bw.write_all(&(n_exp as u32).to_le_bytes());
        let _ = bw.write_all(&(slab_b as u32).to_le_bytes());
        let _ = bw.write_all(&out);
        let _ = bw.flush();
    }
    eprintln!(
        "[qwen4-mtp] Packed {n_exp} MTP experts ({:.1} MiB) in {:.2}s",
        total_bytes as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok((out, slab_b))
}

struct MtpLaneState<B: ComputeBackend> {
    backend: Arc<B>,
    pub pos: usize,
    pub rope_delta: i32,
    pub pages: Vec<u32>,
    pub page_table_gpu: DeviceBuf,
    pub page_table_pinned: PinnedBuf,
    pub qsa: Qwen4QsaLayerState,
    /// Post-layer-39 4-stream widened hidden state `[8192]` waiting for the next token.
    pub pending_widened: DeviceBuf,
    pub has_pending: bool,
    /// True when MTP KV cache is aligned with target lane `pos - 1`.
    pub synced: bool,
}

impl<B: ComputeBackend> MtpLaneState<B> {
    fn allocate(backend: Arc<B>, cfg: &Qwen4Config, max_seq: usize) -> Result<(Self, usize)> {
        let max_groups = max_seq.div_ceil(cfg.indexer_compress_ratio).max(64);
        let ik_comp_bytes = max_groups * cfg.indexer_head_dim * 2;
        let ik_tail_bytes = cfg.indexer_compress_ratio * cfg.indexer_head_dim * 4;
        let max_pages = max_seq.div_ceil(QWEN4_KV_PAGE_POS).max(16);
        let wid_bytes = cfg.hc_hidden_size() * 4;

        let page_table_gpu = backend.alloc_device(max_pages * 4)?;
        let page_table_pinned = backend.alloc_pinned(max_pages * 4)?;
        let ik_comp = backend.alloc_device(ik_comp_bytes)?;
        let ik_tail = backend.alloc_device(ik_tail_bytes)?;
        let pending_widened = backend.alloc_device(wid_bytes)?;
        let vram = max_pages * 4 + ik_comp_bytes + ik_tail_bytes + wid_bytes;

        Ok((
            Self {
                backend,
                pos: 0,
                rope_delta: 0,
                pages: Vec::new(),
                page_table_gpu,
                page_table_pinned,
                qsa: Qwen4QsaLayerState { ik_comp, ik_tail },
                pending_widened,
                has_pending: false,
                synced: true,
            },
            vram,
        ))
    }

    fn ensure_pages(&mut self, target_len: usize, kv_pool: &mut Qwen4KvPool<B>, stream: Stream) -> Result<()> {
        let need = target_len.div_ceil(QWEN4_KV_PAGE_POS);
        if need <= self.pages.len() {
            return Ok(());
        }
        while self.pages.len() < need {
            self.pages.push(kv_pool.alloc_page()?);
        }
        kv_pool.upload_page_table(self.page_table_gpu, self.page_table_pinned, &self.pages, stream)
    }

    fn truncate_pages_to(&mut self, target_len: usize, kv_pool: &mut Qwen4KvPool<B>, stream: Stream) -> Result<()> {
        let keep = target_len.div_ceil(QWEN4_KV_PAGE_POS);
        if self.pages.len() > keep {
            let excess = self.pages.split_off(keep);
            kv_pool.free_pages(&excess);
            if !self.pages.is_empty() {
                kv_pool.upload_page_table(self.page_table_gpu, self.page_table_pinned, &self.pages, stream)?;
            }
        }
        Ok(())
    }

    fn reset(&mut self, cfg: &Qwen4Config, kv_pool: &mut Qwen4KvPool<B>, stream: Stream) -> Result<()> {
        if !self.pages.is_empty() {
            kv_pool.free_pages(&self.pages);
            self.pages.clear();
        }
        self.pos = 0;
        self.rope_delta = 0;
        self.has_pending = false;
        self.synced = true;
        let tail_elems = cfg.indexer_compress_ratio * cfg.indexer_head_dim;
        self.backend.zero_f32(self.qsa.ik_tail, tail_elems, stream)?;
        Ok(())
    }
}

impl<B: ComputeBackend> Drop for MtpLaneState<B> {
    fn drop(&mut self) {
        let _ = self.backend.free_device(self.page_table_gpu);
        let _ = self.backend.free_pinned(self.page_table_pinned);
        let _ = self.backend.free_device(self.qsa.ik_comp);
        let _ = self.backend.free_device(self.qsa.ik_tail);
        let _ = self.backend.free_device(self.pending_widened);
    }
}

/// Native Qwen4 1-layer QSA+MoE Multi-Token Prediction drafter.
pub struct Qwen4MtpDrafter<B: ComputeBackend> {
    backend: Arc<B>,
    pre_fc_norm_embedding: DeviceBuf, // [H] f32 (1+w)
    pre_fc_norm_hidden: DeviceBuf,    // [4*H] f32 (1+w)
    fc_embedding: Qwen4LinearWeight,  // [H, H]
    fc_hidden: Qwen4LinearWeight,     // [H, H]
    attn_hc: Qwen4HcWeights,
    qsa: Qwen4QsaWeights,
    mlp_hc: Qwen4HcWeights,
    router_w: Qwen4LinearWeight,
    shared_gate_proj: Qwen4LinearWeight,
    shared_up_proj: Qwen4LinearWeight,
    shared_down_proj: Qwen4LinearWeight,
    shared_expert_gate: Qwen4LinearWeight,
    final_hc_mixer: Qwen4HcWeights,
    expert_pool: DeviceBuf,    // [256 * slab_bytes] NVFP4
    slot_table_gpu: DeviceBuf, // [256] u32 = 0..256
    slab_bytes: usize,
    kv_pool: Qwen4KvPool<B>,
    lanes: Vec<MtpLaneState<B>>,
    /// Scratch: `verify_widened [8, 8192]` saves target post-layer-39 `sc.hyper` during verify!
    pub verify_widened: DeviceBuf,
    /// Scratch: `tmp_emb [max_rows, 2048]` & `tmp_wid [max_rows, 8192]` for `prepare_inputs`.
    tmp_emb: DeviceBuf,
    tmp_wid: DeviceBuf,
    /// Snapshot of MTP `ik_tail` right after draft step `k = 0` for exact rollback after `k >= 1`.
    ik_tail_snap: DeviceBuf,
    pub draft_k: usize,
    /// Cumulative draft confidence floor (`0.0` = fixed `draft_k`, `> 0.0` = Adaptive-K early stop).
    pub min_cum_prob: f32,
    pub vram_bytes: usize,
}

impl<B: ComputeBackend> Qwen4MtpDrafter<B> {
    pub fn has_mtp_weights(model_dir: &Path) -> bool {
        ShardedSafetensors::open(model_dir)
            .map(|st| st.has_tensor("mtp.fc_embedding.weight"))
            .unwrap_or(false)
    }

    pub fn load(
        backend: Arc<B>,
        cfg: &Qwen4Config,
        model_dir: &Path,
        num_lanes: usize,
        max_seq: usize,
        max_rows: usize,
        dense_prec: DensePrecision,
        draft_k: usize,
        min_cum_prob: f32,
        stream: Stream,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let mut st = ShardedSafetensors::open(model_dir)?;
        let mut up = Uploader::new(&*backend, stream)?;

        let pre_fc_norm_embedding = up.upload_tensor_f32(&mut st, "mtp.pre_fc_norm_embedding.weight")?;
        let pre_fc_norm_hidden = up.upload_tensor_f32(&mut st, "mtp.pre_fc_norm_hidden.weight")?;
        let fc_embedding = up.upload_linear(&mut st, "mtp.fc_embedding.weight", dense_prec, false)?;
        let fc_hidden = up.upload_linear(&mut st, "mtp.fc_hidden.weight", dense_prec, false)?;

        let load_hc = |up: &mut Uploader<'_, B>, st: &mut ShardedSafetensors, pfx: &str, has_inj: bool| -> Result<Qwen4HcWeights> {
            let hc_norm = up.upload_tensor_f32(st, &format!("{pfx}.hc_norm.weight"))?;
            let down = up.upload_linear(st, &format!("{pfx}.input_mix_weight_down.weight"), dense_prec, false)?;
            let up_w = up.upload_linear(st, &format!("{pfx}.input_mix_weight_up.weight"), dense_prec, false)?;
            let inject = if has_inj {
                Some(up.upload_linear_padded16(st, &format!("{pfx}.block_inject_weight.weight"), dense_prec)?)
            } else {
                None
            };
            Ok(Qwen4HcWeights { hc_norm, down, up: up_w, inject })
        };

        let lp = "mtp.layers.0";
        let attn_hc = load_hc(&mut up, &mut st, &format!("{lp}.attn_hyper_connection"), true)?;
        let ap = format!("{lp}.self_attn");
        let qsa = Qwen4QsaWeights {
            q_proj: up.upload_linear(&mut st, &format!("{ap}.q_proj.weight"), dense_prec, false)?,
            k_proj: up.upload_linear(&mut st, &format!("{ap}.k_proj.weight"), dense_prec, false)?,
            v_proj: up.upload_linear(&mut st, &format!("{ap}.v_proj.weight"), dense_prec, false)?,
            o_proj: up.upload_linear(&mut st, &format!("{ap}.o_proj.weight"), dense_prec, false)?,
            q_norm: up.upload_tensor_f32(&mut st, &format!("{ap}.q_norm.weight"))?,
            k_norm: up.upload_tensor_f32(&mut st, &format!("{ap}.k_norm.weight"))?,
            index_qk_proj: up.upload_linear(&mut st, &format!("{ap}.indexer.index_qk_proj.weight"), dense_prec, false)?,
            index_q_ln: up.upload_tensor_f32(&mut st, &format!("{ap}.indexer.q_layernorm.weight"))?,
            index_k_ln: up.upload_tensor_f32(&mut st, &format!("{ap}.indexer.k_layernorm.weight"))?,
            q_proj_mx: None,
            o_proj_mx: None,
        };
        let mlp_hc = load_hc(&mut up, &mut st, &format!("{lp}.mlp_hyper_connection"), true)?;
        let router_w = up.upload_linear(&mut st, &format!("{lp}.mlp.gate.weight"), dense_prec, false)?;
        let shared_gate_proj = up.upload_linear(&mut st, &format!("{lp}.mlp.shared_expert.gate_proj.weight"), dense_prec, false)?;
        let shared_up_proj = up.upload_linear(&mut st, &format!("{lp}.mlp.shared_expert.up_proj.weight"), dense_prec, false)?;
        let shared_down_proj = up.upload_linear(&mut st, &format!("{lp}.mlp.shared_expert.down_proj.weight"), dense_prec, false)?;
        let shared_expert_gate = up.upload_linear_padded16(&mut st, &format!("{lp}.mlp.shared_expert_gate.weight"), dense_prec)?;
        let final_hc_mixer = load_hc(&mut up, &mut st, "mtp.hyper_connection_mixer", false)?;

        let (experts_raw, slab_bytes) = load_or_pack_mtp_experts(cfg, &mut st, model_dir)?;
        let expert_pool = up.upload_bytes(&experts_raw)?;
        let slot_ids: Vec<u32> = (0..cfg.num_experts as u32).collect();
        let slot_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(slot_ids.as_ptr() as *const u8, slot_ids.len() * 4)
        };
        let slot_table_gpu = up.upload_bytes(slot_bytes)?;

        let mut vram_bytes = up.vram_bytes;
        drop(up);

        let kv_pool = Qwen4KvPool::allocate(
            Arc::clone(&backend),
            1, // MTP has 1 QSA layer
            cfg.num_key_value_heads,
            cfg.head_dim,
            max_seq,
        )?;
        vram_bytes += kv_pool.vram_bytes;

        let mut lanes = Vec::with_capacity(num_lanes);
        for _ in 0..num_lanes {
            let (ls, b) = MtpLaneState::allocate(Arc::clone(&backend), cfg, max_seq)?;
            vram_bytes += b;
            lanes.push(ls);
        }

        let hc_h = cfg.hc_hidden_size();
        let verify_widened = backend.alloc_device(8 * hc_h * 4)?;
        let tmp_emb = backend.alloc_device(max_rows * cfg.hidden_size * 4)?;
        let tmp_wid = backend.alloc_device(max_rows * hc_h * 4)?;
        let ik_tail_snap = backend.alloc_device(cfg.indexer_compress_ratio * cfg.indexer_head_dim * 4)?;
        vram_bytes += 8 * hc_h * 4
            + max_rows * (cfg.hidden_size + hc_h) * 4
            + cfg.indexer_compress_ratio * cfg.indexer_head_dim * 4;

        let k_clamped = draft_k.clamp(1, 7);
        let conf_clamped = if min_cum_prob.is_finite() {
            min_cum_prob.clamp(0.0, 0.999)
        } else {
            0.0
        };
        if conf_clamped > 0.0 && k_clamped > 1 {
            eprintln!(
                "[qwen4-mtp] Loaded native MTP head (K=1..={k_clamped} adaptive conf={conf_clamped:.2}, 1x QSA + 256 NVFP4 experts) in {:.2}s ({:.2} GiB VRAM)",
                t0.elapsed().as_secs_f64(),
                vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        } else {
            eprintln!(
                "[qwen4-mtp] Loaded native MTP head (K={k_clamped}, 1x QSA + 256 NVFP4 experts) in {:.2}s ({:.2} GiB VRAM)",
                t0.elapsed().as_secs_f64(),
                vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }

        Ok(Self {
            backend,
            pre_fc_norm_embedding,
            pre_fc_norm_hidden,
            fc_embedding,
            fc_hidden,
            attn_hc,
            qsa,
            mlp_hc,
            router_w,
            shared_gate_proj,
            shared_up_proj,
            shared_down_proj,
            shared_expert_gate,
            final_hc_mixer,
            expert_pool,
            slot_table_gpu,
            slab_bytes,
            kv_pool,
            lanes,
            verify_widened,
            tmp_emb,
            tmp_wid,
            ik_tail_snap,
            draft_k: k_clamped,
            min_cum_prob: conf_clamped,
            vram_bytes,
        })
    }

    pub fn reset_lane(&mut self, cfg: &Qwen4Config, lane: usize, stream: Stream) -> Result<()> {
        self.lanes[lane].reset(cfg, &mut self.kv_pool, stream)
    }

    pub fn invalidate_lane(&mut self, lane: usize) {
        self.lanes[lane].synced = false;
        self.lanes[lane].has_pending = false;
    }

    pub fn is_lane_synced(&self, lane: usize, target_pos: usize) -> bool {
        let ls = &self.lanes[lane];
        ls.synced && ls.has_pending && target_pos > 0 && ls.pos + 1 == target_pos
    }

    /// Runs `rows` MTP tokens (`widened_in [rows, 8192]` paired with `tokens [rows]`) at `mtp_pos`,
    /// writing output post-layer-0 widened state into `sc.hyper [rows, 8192]` and (if `compute_logits`)
    /// `lm_head` logits for the last row into `sc.logits [vocab]`.
    #[allow(clippy::too_many_arguments)]
    fn forward_mtp_rows(
        &mut self,
        cfg: &Qwen4Config,
        weights: &Qwen4DenseWeights<B>,
        sc: &Qwen4Scratch<B>,
        lane: usize,
        widened_in: DeviceBuf,
        tokens: &[u32],
        compute_logits_last: bool,
        stream: Stream,
    ) -> Result<()> {
        let rows = tokens.len();
        if rows == 0 {
            return Ok(());
        }
        let h = cfg.hidden_size;
        let c = cfg.hc_count;
        let hc_h = cfg.hc_hidden_size();
        let pos0 = self.lanes[lane].pos;
        self.lanes[lane].ensure_pages(pos0 + rows, &mut self.kv_pool, stream)?;

        // 1. Upload token embeddings (`[rows, H]`)
        let real_tokens: std::borrow::Cow<'_, [u32]> = if tokens.iter().any(|&t| (t & 0x8000_0000) != 0) {
            std::borrow::Cow::Owned(
                tokens
                    .iter()
                    .map(|&t| {
                        if (t & 0xC000_0000) == 0xC000_0000 {
                            crate::vision::QWEN4_VIDEO_PAD
                        } else if (t & 0x8000_0000) != 0 {
                            crate::vision::QWEN4_IMAGE_PAD
                        } else {
                            t
                        }
                    })
                    .collect(),
            )
        } else {
            std::borrow::Cow::Borrowed(tokens)
        };
        sc.wait_pinned_uploads()?;
        let emb_bytes = rows * h * 4;
        unsafe {
            let sl = self.backend.pinned_as_mut_slice(sc.pinned_in)?;
            let f32_sl = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, rows * h);
            weights.lookup_embeddings(&real_tokens, f32_sl);
        }
        self.backend
            .memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb_bytes, stream)?;
        sc.mark_pinned_uploads(stream)?;
        self.backend.tag_auto_graph(
            stream,
            0x4D54_5034_0000_0000u64 | (rows as u64) | ((compute_logits_last as u64) << 8),
        );

        // 2. `prepare_inputs`:
        //    hn = rmsnorm_1plus(widened_in, pre_fc_norm_hidden [8192]) -> [rows * 4, H]
        //    en = fc_embedding(rmsnorm_1plus(emb_in, pre_fc_norm_embedding [2048])) -> [rows, H]
        //    hyper[r, s] = fc_hidden(hn[r, s]) + en[r]
        self.backend.qwen4_rmsnorm_1plus(
            self.tmp_wid,
            widened_in,
            self.pre_fc_norm_hidden,
            rows,
            1,
            hc_h,
            false,
            cfg.rms_norm_eps,
            stream,
        )?;
        self.backend.qwen4_rmsnorm_1plus(
            self.tmp_emb,
            sc.emb_in,
            self.pre_fc_norm_embedding,
            rows,
            1,
            h,
            true,
            cfg.rms_norm_eps,
            stream,
        )?;
        self.fc_embedding
            .matmul_rows(&*self.backend, sc.x_mixed, self.tmp_emb, rows, stream)?;
        self.fc_hidden
            .matmul_rows(&*self.backend, sc.hyper, self.tmp_wid, rows * c, stream)?;
        // Broadcast `en [rows, H]` -> `sc.hc_up [rows, 4*H]` and add into `sc.hyper [rows, 4*H]` (2 launches even for 2048 rows!)
        self.backend
            .qwen4_repeat_hc(sc.hc_up, sc.x_mixed, rows, c, h, stream)?;
        self.backend
            .vec_add(sc.hyper, sc.hyper, sc.hc_up, rows * hc_h, stream)?;

        // 3. `mtp.layers.0`: Attn HC + QSA + HC inject + MLP HC + Shared/MoE + HC inject
        let _ = run_hc_pre(&*self.backend, cfg, &self.attn_hc, sc, rows, false, None, stream)?;

        let ls = &self.lanes[lane];
        let kc = self.kv_pool.k_cache[0];
        let ks = self.kv_pool.k_scales[0];
        let vc = self.kv_pool.v_cache[0];
        let vs = self.kv_pool.v_scales[0];

        matmul_multi_rows(
            &*self.backend,
            &[
                (&self.qsa.q_proj, sc.x_mixed, sc.qsa_qg),
                (&self.qsa.k_proj, sc.x_mixed, sc.qsa_k),
                (&self.qsa.v_proj, sc.x_mixed, sc.qsa_v),
                (&self.qsa.index_qk_proj, sc.x_mixed, sc.qsa_idx_qk),
            ],
            rows,
            stream,
        )?;
        self.backend.qwen4_qsa_prep(
            sc.qsa_q,
            sc.qsa_gate,
            kc,
            ks,
            vc,
            vs,
            sc.qsa_qg,
            sc.qsa_k,
            sc.qsa_v,
            self.qsa.q_norm,
            self.qsa.k_norm,
            ls.page_table_gpu,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            pos0,
            rows,
            cfg.rope_theta,
            cfg.rms_norm_eps,
            None,
            ls.rope_delta,
            stream,
        )?;
        let budget_groups = cfg.budget_groups();
        self.backend.qwen4_qsa_indexer(
            sc.qsa_iq,
            sc.qsa_scores,
            sc.qsa_topk,
            ls.qsa.ik_comp,
            ls.qsa.ik_tail,
            sc.qsa_idx_qk,
            self.qsa.index_q_ln,
            self.qsa.index_k_ln,
            pos0,
            rows,
            sc.max_groups,
            budget_groups,
            cfg.rope_theta,
            cfg.rms_norm_eps,
            None,
            ls.rope_delta,
            stream,
        )?;
        let max_complete_groups = (pos0 + rows) / cfg.indexer_compress_ratio;
        let topk_opt = if max_complete_groups > budget_groups {
            Some(sc.qsa_topk)
        } else {
            None
        };
        let n_eff_keys = if topk_opt.is_some() {
            cfg.indexer_budget + 3
        } else {
            pos0 + rows
        };
        let num_splits = if rows <= 16 && n_eff_keys >= 64 {
            (n_eff_keys / 32).clamp(2, sc.max_splits)
        } else {
            1
        };
        self.backend.qwen4_qsa_attn(
            sc.qsa_out,
            sc.qsa_part_o,
            sc.qsa_part_m,
            sc.qsa_part_l,
            sc.qsa_q,
            sc.qsa_gate,
            kc,
            ks,
            vc,
            vs,
            ls.page_table_gpu,
            topk_opt,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            pos0,
            rows,
            budget_groups,
            num_splits,
            stream,
        )?;
        self.qsa.o_proj.matmul_rows(&*self.backend, sc.block_out, sc.qsa_out, rows, stream)?;

        self.backend.qwen4_hc_inject(
            sc.hyper,
            sc.block_out,
            sc.hc_inj,
            Some((sc.h_norm, self.mlp_hc.hc_norm, cfg.rms_norm_eps)),
            None,
            rows,
            c,
            h,
            stream,
        )?;

        // Sub-block 2: MLP HC + Shared Expert + 256-expert NVFP4 MoE
        let moe_x16_opt = if rows >= 2 && rows <= 8 { Some(sc.moe_x16) } else { None };
        let moe_x16_ready = run_hc_pre(&*self.backend, cfg, &self.mlp_hc, sc, rows, true, moe_x16_opt, stream)?;
        matmul_multi_rows(
            &*self.backend,
            &[
                (&self.shared_gate_proj, sc.x_mixed, sc.shared_g),
                (&self.shared_up_proj, sc.x_mixed, sc.shared_u),
                (&self.shared_expert_gate, sc.x_mixed, sc.shared_gate),
                (&self.router_w, sc.x_mixed, sc.router_logits),
            ],
            rows,
            stream,
        )?;
        self.shared_down_proj
            .matmul_swiglu_rows(&*self.backend, sc.shared_out, sc.shared_g, sc.shared_u, rows, stream)?;
        let moe_params = MoeDispatchParams {
            batch_size: rows,
            hidden_size: h,
            intermediate_size: cfg.moe_intermediate_size,
            top_k: cfg.num_experts_per_tok,
            weight_dtype: DType::NVFP4,
            expert_stride_bytes: self.slab_bytes,
        };
        let mut fused_moe_inject = false;
        if rows == 1 {
            self.backend.qwen4_router_softmax_topk8(
                sc.route,
                sc.router_logits,
                cfg.num_experts,
                rows,
                16,
                cfg.norm_topk_prob,
                stream,
            )?;
            let ids_buf = sc.route.slice(0, 32);
            self.backend.moe_decode_experts(
                sc.moe_mid,
                sc.moe_tmp,
                sc.x_mixed,
                self.expert_pool,
                self.slot_table_gpu,
                ids_buf,
                moe_params,
                stream,
            )?;
            fused_moe_inject = true;
        } else if rows <= 16 {
            self.backend.qwen4_router_moe_rows_grouped_256(
                sc.moe_mid,
                sc.moe_tmp,
                sc.x_mixed,
                sc.moe_x16,
                sc.route,
                sc.router_logits,
                self.slot_table_gpu,
                self.expert_pool,
                sc.moe_desc,
                cfg.num_experts,
                rows,
                cfg.norm_topk_prob,
                moe_x16_ready,
                moe_params,
                stream,
            )?;
            fused_moe_inject = true;
        } else {
            self.backend.qwen4_router_softmax_topk8(
                sc.route,
                sc.router_logits,
                cfg.num_experts,
                rows,
                16,
                cfg.norm_topk_prob,
                stream,
            )?;
            let item_pairs = self
                .backend
                .moe_grouped_item_pairs(DType::NVFP4)
                .unwrap_or(64);
            let pairs_off = 16384usize;
            let max_work = (cfg.num_experts + (rows * 8) / item_pairs).min(pairs_off / 16);
            self.backend.qwen4_moe_group_prefill_256(
                sc.moe_desc,
                sc.route,
                self.slot_table_gpu,
                rows,
                item_pairs,
                pairs_off,
                max_work,
                stream,
            )?;
            let gp = GroupedMoeParams {
                rows,
                n_work: max_work,
                hidden_size: h,
                intermediate_size: cfg.moe_intermediate_size,
                expert_stride_bytes: self.slab_bytes,
                pairs_offset_bytes: pairs_off,
                weight_dtype: DType::NVFP4,
            };
            self.backend.moe_grouped(
                sc.block_out,
                sc.moe_mid,
                sc.moe_tmp,
                sc.x_mixed,
                sc.route,
                self.expert_pool,
                sc.moe_desc,
                gp,
                true,
                stream,
            )?;
        }

        let next_norm = if compute_logits_last {
            Some((sc.h_norm, self.final_hc_mixer.hc_norm, cfg.rms_norm_eps))
        } else {
            None
        };
        if fused_moe_inject {
            self.backend.qwen4_hc_inject_moe(
                sc.hyper,
                sc.moe_tmp,
                self.slot_table_gpu,
                sc.route,
                sc.hc_inj,
                next_norm,
                Some((sc.shared_out, sc.shared_gate)),
                sc.block_out,
                rows,
                c,
                h,
                stream,
            )?;
        } else {
            self.backend.qwen4_hc_inject(
                sc.hyper,
                sc.block_out,
                sc.hc_inj,
                next_norm,
                Some((sc.shared_out, sc.shared_gate)),
                rows,
                c,
                h,
                stream,
            )?;
        }

        if compute_logits_last {
            let _ = run_hc_pre(&*self.backend, cfg, &self.final_hc_mixer, sc, rows, true, None, stream)?;
            let x_last = sc.x_mixed.slice((rows - 1) * h * 4, h * 4);
            weights
                .lm_head
                .matmul_rows(&*self.backend, sc.logits, x_last, 1, stream)?;
        }

        self.lanes[lane].pos = pos0 + rows;
        Ok(())
    }

    /// Syncs MTP KV cache right after a target prefill or single-token decode chunk (`tokens[0..rows]`)
    /// whose post-layer-39 widened states currently live in `sc.hyper[0..rows]`.
    pub fn on_target_chunk(
        &mut self,
        cfg: &Qwen4Config,
        weights: &Qwen4DenseWeights<B>,
        sc: &Qwen4Scratch<B>,
        lane: usize,
        tokens: &[u32],
        target_pos_after: usize,
        stream: Stream,
    ) -> Result<()> {
        let rows = tokens.len();
        if rows == 0 {
            return Ok(());
        }
        let hc_h = cfg.hc_hidden_size();
        let row_bytes = hc_h * 4;
        if !self.lanes[lane].synced {
            return Ok(());
        }
        // Save target's widened states `[rows, 8192]` into `tmp_wid`? Wait: `forward_mtp_rows` uses
        // `tmp_wid` internally AND overwrites `sc.hyper`, so stash the last row into `verify_widened`
        // and any prefix rows (`0..rows-1`) into `sc.dflash_taps`? No: `sc.hyper` has `rows * 8192`
        // floats, which fits in `sc.h_norm`? Wait: `forward_mtp_rows` overwrites `sc.h_norm` too!
        // Look at `sc.dflash_taps[0..4]`: 4 * max_rows * 2048 * 4 = `max_rows * 8192 * 4`!
        // Even cleaner: copy `sc.hyper[rows-1]` -> `verify_widened[0]` FIRST, and for `rows > 1`,
        // copy `sc.hyper[0..rows-1]` into `sc.hc_up` (which is `max_rows * 8192 * 4` — wait: `run_hc_pre`
        // writes `sc.hc_up`!). What about `sc.ple_gv` (`max_rows * 8192 * 4`)?! MTP has NO PLE layers,
        // so `sc.ple_gv` is 100% UNUSED during MTP forward!!
        let last_row_src = sc.hyper.slice((rows - 1) * row_bytes, row_bytes);
        self.backend
            .vec_copy(self.verify_widened.slice(0, row_bytes), last_row_src, hc_h, stream)?;
        if rows > 1 {
            self.backend
                .vec_copy(sc.ple_gv, sc.hyper, (rows - 1) * hc_h, stream)?;
        }

        if self.lanes[lane].has_pending {
            let pend = self.lanes[lane].pending_widened;
            self.forward_mtp_rows(cfg, weights, sc, lane, pend, &tokens[0..1], false, stream)?;
        }
        if rows > 1 {
            self.forward_mtp_rows(
                cfg,
                weights,
                sc,
                lane,
                sc.ple_gv,
                &tokens[1..rows],
                false,
                stream,
            )?;
        }

        // Store the saved last row of target `sc.hyper` as the new `pending_widened`.
        let pend = self.lanes[lane].pending_widened;
        self.backend
            .vec_copy(pend, self.verify_widened.slice(0, row_bytes), hc_h, stream)?;
        self.lanes[lane].has_pending = true;
        debug_assert_eq!(self.lanes[lane].pos + 1, target_pos_after);
        let _ = target_pos_after;
        Ok(())
    }

    /// Drafts `K` tokens autoregressively using greedy argmax (zero-overhead GPU `argmax_rows_fast`).
    /// Leaves MTP KV exact at `pos0` (slot `pos0 - 1` committed with exact `pending_widened + anchor`,
    /// `ik_tail_snap` captured right after `k = 0`).
    pub fn draft_greedy_lane(
        &mut self,
        cfg: &Qwen4Config,
        weights: &Qwen4DenseWeights<B>,
        sc: &Qwen4Scratch<B>,
        lane: usize,
        anchor: u32,
        n_draft: usize,
        stream: Stream,
    ) -> Result<Vec<u32>> {
        let hc_h = cfg.hc_hidden_size();
        let row_bytes = hc_h * 4;
        let vocab = cfg.vocab_size;
        let adaptive = self.min_cum_prob > 0.0 && n_draft > 1;
        let mut drafts = Vec::with_capacity(n_draft);

        let greedy_one_row = |backend: &B, sc: &Qwen4Scratch<B>| -> Result<(u32, f32)> {
            if !adaptive {
                backend.argmax_rows_fast(sc.argmax_ids, sc.argmax_scratch, sc.logits, 1, vocab, stream)?;
                let mut raw = [0u8; 4];
                backend.memcpy_d2h_sync(&mut raw, sc.argmax_ids.slice(0, 4), 0, stream)?;
                return Ok((u32::from_le_bytes(raw), 1.0));
            }
            const FILTER_CAP: usize = 256;
            let fbuf = sc.logits_filter_buf;
            let row_max = fbuf.slice(0, 4);
            let scratch = fbuf.slice(4, 32 * 4);
            let d2h_base = 33 * 4;
            let counts = fbuf.slice(d2h_base, 4);
            let out_idx = fbuf.slice(d2h_base + 4, FILTER_CAP * 4);
            let out_val = fbuf.slice(d2h_base + 4 + FILTER_CAP * 4, FILTER_CAP * 4);
            backend.logits_filter_rows(
                out_idx,
                out_val,
                counts,
                row_max,
                scratch,
                sc.logits,
                1,
                vocab,
                12.0,
                FILTER_CAP,
                stream,
            )?;
            let d2h_bytes = (1 + 2 * FILTER_CAP) * 4;
            let mut raw = [0u8; (1 + 2 * FILTER_CAP) * 4];
            backend.memcpy_d2h_sync(&mut raw, fbuf.slice(d2h_base, d2h_bytes), 0, stream)?;
            let word = |w: usize| u32::from_le_bytes(raw[w * 4..(w + 1) * 4].try_into().unwrap());
            let cnt = word(0) as usize;
            if cnt > 0 && cnt <= FILTER_CAP {
                let mut best_id = word(1);
                let mut best_v = f32::from_bits(word(1 + FILTER_CAP));
                for j in 1..cnt {
                    let v = f32::from_bits(word(1 + FILTER_CAP + j));
                    if v > best_v {
                        best_v = v;
                        best_id = word(1 + j);
                    }
                }
                let mut sum_exp = 0.0f32;
                for j in 0..cnt {
                    let v = f32::from_bits(word(1 + FILTER_CAP + j));
                    sum_exp += (v - best_v).exp();
                }
                let p_max = if sum_exp > 0.0 { 1.0 / sum_exp } else { 0.0 };
                Ok((best_id, p_max))
            } else {
                // >256 tokens within 12 nats of max => very flat/uncertain distribution, stop after this draft.
                backend.argmax_rows_fast(sc.argmax_ids, sc.argmax_scratch, sc.logits, 1, vocab, stream)?;
                let mut id_raw = [0u8; 4];
                backend.memcpy_d2h_sync(&mut id_raw, sc.argmax_ids.slice(0, 4), 0, stream)?;
                Ok((u32::from_le_bytes(id_raw), 0.0))
            }
        };

        // k = 0: exact target `pending_widened` + `anchor` -> commits exact MTP slot `pos0 - 1`!
        let pend = self.lanes[lane].pending_widened;
        self.forward_mtp_rows(cfg, weights, sc, lane, pend, &[anchor], true, stream)?;
        // Snapshot `ik_tail` right after exact `k = 0` so rollback after `k >= 1` is exact!
        self.backend.vec_copy(
            self.ik_tail_snap,
            self.lanes[lane].qsa.ik_tail,
            self.ik_tail_snap.size_bytes / 4,
            stream,
        )?;
        let (mut cur_tok, mut cum_p) = greedy_one_row(&*self.backend, sc)?;
        drafts.push(cur_tok);

        // k = 1..n_draft: chain MTP's own post-layer-0 `sc.hyper` -> `sc.ple_gv`
        for _k in 1..n_draft {
            if adaptive && cum_p < self.min_cum_prob {
                break;
            }
            self.backend
                .vec_copy(sc.ple_gv.slice(0, row_bytes), sc.hyper.slice(0, row_bytes), hc_h, stream)?;
            self.forward_mtp_rows(cfg, weights, sc, lane, sc.ple_gv, &[cur_tok], true, stream)?;
            let (tok_k, p_k) = greedy_one_row(&*self.backend, sc)?;
            cur_tok = tok_k;
            cum_p *= p_k;
            drafts.push(cur_tok);
        }

        Ok(drafts)
    }

    /// Drafts `K` tokens with exact truncated `(temperature, top_p, top_k)` distributions via GPU
    /// `logits_filter_rows` (~2 KiB D2H/step) for lossless Leviathan rejection sampling!
    #[allow(clippy::too_many_arguments)]
    pub fn draft_sampled_lane(
        &mut self,
        cfg: &Qwen4Config,
        weights: &Qwen4DenseWeights<B>,
        sc: &Qwen4Scratch<B>,
        lane: usize,
        anchor: u32,
        n_draft: usize,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        rng_state: &mut u64,
        stream: Stream,
    ) -> Result<(Vec<u32>, Vec<Vec<(u32, f32)>>)> {
        let hc_h = cfg.hc_hidden_size();
        let row_bytes = hc_h * 4;
        let vocab = cfg.vocab_size;
        let mut drafts = Vec::with_capacity(n_draft);
        let mut q_dists = Vec::with_capacity(n_draft);

        let sample_one_row = |backend: &B,
                              sc: &Qwen4Scratch<B>,
                              rng_state: &mut u64|
         -> Result<(u32, Vec<(u32, f32)>)> {
            const FILTER_CAP: usize = 256;
            let fbuf = sc.logits_filter_buf;
            let row_max = fbuf.slice(0, 4);
            let scratch = fbuf.slice(4, 32 * 4);
            let d2h_base = 33 * 4;
            let counts = fbuf.slice(d2h_base, 4);
            let out_idx = fbuf.slice(d2h_base + 4, FILTER_CAP * 4);
            let out_val = fbuf.slice(d2h_base + 4 + FILTER_CAP * 4, FILTER_CAP * 4);
            let margin = 20.0 * temperature;
            backend.logits_filter_rows(
                out_idx,
                out_val,
                counts,
                row_max,
                scratch,
                sc.logits,
                1,
                vocab,
                margin,
                FILTER_CAP,
                stream,
            )?;
            let d2h_bytes = (1 + 2 * FILTER_CAP) * 4;
            let mut raw = [0u8; (1 + 2 * FILTER_CAP) * 4];
            backend.memcpy_d2h_sync(&mut raw, fbuf.slice(d2h_base, d2h_bytes), 0, stream)?;
            let word = |w: usize| u32::from_le_bytes(raw[w * 4..(w + 1) * 4].try_into().unwrap());
            let cnt = word(0) as usize;
            let inv_t = 1.0 / temperature;
            let probs = if cnt > 0 && cnt <= FILTER_CAP {
                let mut cands = Vec::with_capacity(cnt);
                for j in 0..cnt {
                    let id = word(1 + j);
                    let v = f32::from_bits(word(1 + FILTER_CAP + j));
                    cands.push((id, v * inv_t));
                }
                crate::engine::finalize_scaled_probs_pub(cands, top_p, top_k)
            } else {
                let mut row = vec![0.0f32; vocab];
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(row.as_mut_ptr() as *mut u8, vocab * 4)
                };
                backend.memcpy_d2h_sync(bytes, sc.logits.slice(0, vocab * 4), 0, stream)?;
                crate::engine::truncated_target_probs_pub(&row, temperature, top_p, top_k)
            };
            let picked = crate::engine::sample_from_probs_pub(&probs, rng_state);
            Ok((picked, probs))
        };

        // k = 0: exact target `pending_widened` + `anchor`
        let pend = self.lanes[lane].pending_widened;
        self.forward_mtp_rows(cfg, weights, sc, lane, pend, &[anchor], true, stream)?;
        self.backend.vec_copy(
            self.ik_tail_snap,
            self.lanes[lane].qsa.ik_tail,
            self.ik_tail_snap.size_bytes / 4,
            stream,
        )?;
        let (mut cur_tok, q0) = sample_one_row(&*self.backend, sc, rng_state)?;
        let mut cum_p = q0
            .iter()
            .find(|&&(id, _)| id == cur_tok)
            .map(|&(_, p)| p)
            .unwrap_or(0.0);
        drafts.push(cur_tok);
        q_dists.push(q0);

        for _k in 1..n_draft {
            if self.min_cum_prob > 0.0 && cum_p < self.min_cum_prob {
                break;
            }
            self.backend
                .vec_copy(sc.ple_gv.slice(0, row_bytes), sc.hyper.slice(0, row_bytes), hc_h, stream)?;
            self.forward_mtp_rows(cfg, weights, sc, lane, sc.ple_gv, &[cur_tok], true, stream)?;
            let (tok_k, qk) = sample_one_row(&*self.backend, sc, rng_state)?;
            let p_k = qk
                .iter()
                .find(|&&(id, _)| id == tok_k)
                .map(|&(_, p)| p)
                .unwrap_or(0.0);
            cur_tok = tok_k;
            cum_p *= p_k;
            drafts.push(cur_tok);
            q_dists.push(qk);
        }

        Ok((drafts, q_dists))
    }

    /// Rewinds MTP's speculative `k >= 1` slots back to `pos0`, commits exact target
    /// `verify_widened[0..accepted_drafts]` paired with `block[1..1+accepted_drafts]`,
    /// and sets `pending_widened = verify_widened[accepted_drafts]`.
    #[allow(clippy::too_many_arguments)]
    pub fn finalize_after_verify(
        &mut self,
        cfg: &Qwen4Config,
        weights: &Qwen4DenseWeights<B>,
        sc: &Qwen4Scratch<B>,
        lane: usize,
        pos0: usize,
        block: &[u32],
        accepted_drafts: usize,
        stream: Stream,
    ) -> Result<()> {
        let hc_h = cfg.hc_hidden_size();
        let row_bytes = hc_h * 4;
        // Rewind to `pos0` (exact slot `pos0 - 1` from `k = 0` is already valid!).
        self.lanes[lane].pos = pos0;
        self.lanes[lane].truncate_pages_to(pos0, &mut self.kv_pool, stream)?;
        self.backend.vec_copy(
            self.lanes[lane].qsa.ik_tail,
            self.ik_tail_snap,
            self.ik_tail_snap.size_bytes / 4,
            stream,
        )?;
        if accepted_drafts > 0 {
            self.forward_mtp_rows(
                cfg,
                weights,
                sc,
                lane,
                self.verify_widened.slice(0, accepted_drafts * row_bytes),
                &block[1..1 + accepted_drafts],
                false,
                stream,
            )?;
        }
        let pend = self.lanes[lane].pending_widened;
        self.backend.vec_copy(
            pend,
            self.verify_widened.slice(accepted_drafts * row_bytes, row_bytes),
            hc_h,
            stream,
        )?;
        self.lanes[lane].has_pending = true;
        Ok(())
    }
}

impl<B: ComputeBackend> Drop for Qwen4MtpDrafter<B> {
    fn drop(&mut self) {
        let free_lin = |l: &Qwen4LinearWeight| match *l {
            Qwen4LinearWeight::Fp8 { w, scales, .. } => {
                let _ = self.backend.free_device(w);
                let _ = self.backend.free_device(scales);
            }
            Qwen4LinearWeight::Bf16 { w, .. } | Qwen4LinearWeight::F32 { w, .. } => {
                let _ = self.backend.free_device(w);
            }
            Qwen4LinearWeight::Nvfp4 { w, scales, row_outer, .. } => {
                let _ = self.backend.free_device(w);
                let _ = self.backend.free_device(scales);
                let _ = self.backend.free_device(row_outer);
            }
        };
        let free_hc = |hc: &Qwen4HcWeights| {
            let _ = self.backend.free_device(hc.hc_norm);
            free_lin(&hc.down);
            free_lin(&hc.up);
            if let Some(ref inj) = hc.inject {
                free_lin(inj);
            }
        };
        let _ = self.backend.free_device(self.pre_fc_norm_embedding);
        let _ = self.backend.free_device(self.pre_fc_norm_hidden);
        free_lin(&self.fc_embedding);
        free_lin(&self.fc_hidden);
        free_hc(&self.attn_hc);
        free_lin(&self.qsa.q_proj);
        free_lin(&self.qsa.k_proj);
        free_lin(&self.qsa.v_proj);
        free_lin(&self.qsa.o_proj);
        let _ = self.backend.free_device(self.qsa.q_norm);
        let _ = self.backend.free_device(self.qsa.k_norm);
        free_lin(&self.qsa.index_qk_proj);
        let _ = self.backend.free_device(self.qsa.index_q_ln);
        let _ = self.backend.free_device(self.qsa.index_k_ln);
        free_hc(&self.mlp_hc);
        free_lin(&self.router_w);
        free_lin(&self.shared_gate_proj);
        free_lin(&self.shared_up_proj);
        free_lin(&self.shared_down_proj);
        free_lin(&self.shared_expert_gate);
        free_hc(&self.final_hc_mixer);
        let _ = self.backend.free_device(self.expert_pool);
        let _ = self.backend.free_device(self.slot_table_gpu);
        let _ = self.backend.free_device(self.verify_widened);
        let _ = self.backend.free_device(self.tmp_emb);
        let _ = self.backend.free_device(self.tmp_wid);
        let _ = self.backend.free_device(self.ik_tail_snap);
    }
}
