//! Dense text weight loader for `thinkingmachines/Inkling-2-Mini` (`--fp8-dense`).
//!
//! Reads all non-expert `model.llm.*` tensors from `model-00001-of-00001.safetensors`:
//! - Keeps `model.llm.embed.weight` in host RAM (BF16, ~883 MiB) to save VRAM
//! - Quantizes all BF16 linear projections + `model.llm.unembed.weight` (`lm_head`) to
//!   FP8 E4M3FN + per-row F32 scales (~1.5 GiB total vs ~3.0 GiB BF16!)
//! - Loads small F32/BF16 vectors (norms, `attn_res`, `sconv`, `rel_logits_proj`, `clip`, routers) as F32.

use crate::quant::{bf16_to_f32, f32_to_bf16, quantize_bf16_bytes_to_fp8_rows};
use crate::safetensors::{inspect_safetensors_header, SafetensorsHeader};
use smalltide_core::{Inkling2Config, Result, SmallTideError};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Optional in-memory BF16 LoRA / dense weight overlay loaded via `SMALLTIDE_OVERLAY`.
///
/// Accepts:
/// - a direct `.safetensors` path containing `{tensor_name}.lora_A` `[rank, in]` +
///   `{tensor_name}.lora_B` `[out, rank]` (pre-scaled by `alpha / rank`), or
/// - a directory containing `overlay.safetensors`, or
/// - a Tsuki `overlays/` root directory containing `active.json` (`{"active": "<run_id>"}`).
pub struct DenseOverlay {
    pub path: PathBuf,
    lora: HashMap<String, (usize, usize, usize, Vec<f32>, Vec<f32>)>, // key -> (n_rows, k_cols, rank, B, A)
}

impl DenseOverlay {
    pub fn from_env() -> Result<Option<Self>> {
        let raw = std::env::var("SMALLTIDE_OVERLAY").ok();
        Self::from_spec(raw.as_deref())
    }

    /// Loads an Inkling-2-Mini LoRA overlay from an explicit spec (`None` / `"none"` / `"off"` = base,
    /// `"auto"` / `"tsuki"` = discover `overlays/inkling2/current/overlay.safetensors`, or a path to
    /// a `.safetensors` file or Tsuki overlay store directory). Missing files gracefully fall back
    /// to base weights with a warning (matching Qwen4).
    pub fn from_spec(spec: Option<&str>) -> Result<Option<Self>> {
        let raw = match spec {
            Some(v) if !v.trim().is_empty() => v.trim(),
            _ => return Ok(None),
        };
        let lc = raw.to_ascii_lowercase();
        if matches!(lc.as_str(), "0" | "false" | "off" | "none") {
            return Ok(None);
        }
        if matches!(lc.as_str(), "auto" | "tsuki") {
            let mut candidates: Vec<PathBuf> = Vec::new();
            if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
                let h = PathBuf::from(home);
                candidates.push(h.join(".tsuki").join("overlays").join("inkling2").join("current").join("overlay.safetensors"));
                candidates.push(h.join("git").join("tsuki").join("overlays").join("inkling2").join("current").join("overlay.safetensors"));
            }
            candidates.push(PathBuf::from("tsuki/overlays/inkling2/current/overlay.safetensors"));
            candidates.push(PathBuf::from("../tsuki/overlays/inkling2/current/overlay.safetensors"));
            return match candidates.into_iter().find(|p| p.is_file()) {
                Some(found) => Self::load(&found).map(Some),
                None => {
                    eprintln!("[inkling2-overlay] SMALLTIDE_OVERLAY=auto: no active Tsuki Inkling-2-Mini overlay found yet; running base weights.");
                    Ok(None)
                }
            };
        }
        let Some(resolved) = Self::resolve_path(Path::new(raw))? else {
            return Ok(None);
        };
        Self::load(&resolved).map(Some)
    }

    fn resolve_path(p: &Path) -> Result<Option<PathBuf>> {
        if p.is_file() {
            return Ok(Some(p.to_path_buf()));
        }
        if p.is_dir() {
            let direct = p.join("overlay.safetensors");
            if direct.is_file() {
                return Ok(Some(direct));
            }
            let current = p.join("current").join("overlay.safetensors");
            if current.is_file() {
                return Ok(Some(current));
            }
            let active_json = p.join("active.json");
            if active_json.is_file() {
                let text = std::fs::read_to_string(&active_json)?;
                let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| {
                    SmallTideError::InvalidModel(format!("invalid overlay active.json: {e}"))
                })?;
                if let Some(cur_ov) = v.get("current_overlay").and_then(|x| x.as_str()).filter(|s| !s.is_empty()) {
                    let cand = PathBuf::from(cur_ov);
                    if cand.is_file() {
                        return Ok(Some(cand));
                    }
                }
                if let Some(id) = v
                    .get("current_version")
                    .or_else(|| v.get("active"))
                    .and_then(|x| x.as_str())
                    .filter(|s| !s.is_empty())
                {
                    let cand = p.join(id).join("overlay.safetensors");
                    if cand.is_file() {
                        return Ok(Some(cand));
                    }
                    return Err(SmallTideError::InvalidModel(format!(
                        "active overlay '{}' missing {}",
                        id,
                        cand.display()
                    )));
                }
                // `active: null` / `current_version: null` -> cleanly fall back to base weights!
                return Ok(None);
            }
        }
        eprintln!(
            "[inkling2-overlay] SMALLTIDE_OVERLAY path not found yet ({}); running base weights until first dream completes.",
            p.display()
        );
        Ok(None)
    }

    pub fn load(path: &Path) -> Result<Self> {
        let hdr = inspect_safetensors_header(path)?;
        let data_base = 8u64 + hdr.header_len;
        let mut file = File::open(path)?;
        let mut base_keys: Vec<String> = hdr
            .tensors
            .keys()
            .filter_map(|k| k.strip_suffix(".lora_A").map(ToString::to_string))
            .collect();
        base_keys.sort();

        let mut lora = HashMap::with_capacity(base_keys.len());
        for key in base_keys {
            let ka = format!("{key}.lora_A");
            let kb = format!("{key}.lora_B");
            let Some(ea) = hdr.tensors.get(&ka) else { continue };
            let Some(eb) = hdr.tensors.get(&kb) else { continue };
            if ea.shape.len() != 2 || eb.shape.len() != 2 {
                continue;
            }
            let (rank_a, k_cols) = (ea.shape[0], ea.shape[1]);
            let (n_rows, rank_b) = (eb.shape[0], eb.shape[1]);
            if rank_a != rank_b || rank_a == 0 {
                return Err(SmallTideError::InvalidModel(format!(
                    "overlay rank mismatch for '{key}': A={:?} B={:?}",
                    ea.shape, eb.shape
                )));
            }
            let a = read_f32_vec(&mut file, &hdr, data_base, &ka)?;
            let b = read_f32_vec(&mut file, &hdr, data_base, &kb)?;
            lora.insert(key, (n_rows, k_cols, rank_a, b, a));
        }
        Ok(Self {
            path: path.to_path_buf(),
            lora,
        })
    }

    pub fn len(&self) -> usize {
        self.lora.len()
    }

    /// Applies `W_bf16 += B @ A` in-place (exact f32 accumulate + BF16 RNE rounding).
    pub fn apply_bf16(&self, name: &str, raw_bf16: &mut [u8], n_rows: usize, k_cols: usize) -> bool {
        let Some((nr, kc, rank, b, a)) = self.lora.get(name) else {
            return false;
        };
        if *nr != n_rows || *kc != k_cols {
            eprintln!(
                "[overlay] WARNING: shape mismatch for '{name}': base=[{n_rows},{k_cols}] overlay=[{nr},{kc}]; skipping"
            );
            return false;
        }
        let rank = *rank;
        let mut row_delta = vec![0.0f32; k_cols];
        for r in 0..n_rows {
            row_delta.fill(0.0);
            let b_row = &b[r * rank..(r + 1) * rank];
            for k in 0..rank {
                let bv = b_row[k];
                if bv == 0.0 {
                    continue;
                }
                let a_row = &a[k * k_cols..(k + 1) * k_cols];
                for c in 0..k_cols {
                    row_delta[c] += bv * a_row[c];
                }
            }
            let w_off = r * k_cols * 2;
            for c in 0..k_cols {
                let idx = w_off + c * 2;
                let w = bf16_to_f32(u16::from_le_bytes([raw_bf16[idx], raw_bf16[idx + 1]]));
                let out = f32_to_bf16(w + row_delta[c]).to_le_bytes();
                raw_bf16[idx] = out[0];
                raw_bf16[idx + 1] = out[1];
            }
        }
        true
    }

    /// Applies `W_f32 += B @ A` in-place for 2D F32 tensors (e.g. `attn_sink_proj`, `router_weight`).
    pub fn apply_f32(&self, name: &str, dst: &mut [f32]) -> bool {
        let Some((nr, kc, rank, b, a)) = self.lora.get(name) else {
            return false;
        };
        if nr * kc != dst.len() {
            eprintln!(
                "[overlay] WARNING: size mismatch for '{name}': base={} overlay={}x{}; skipping",
                dst.len(),
                nr,
                kc
            );
            return false;
        }
        let (n_rows, k_cols, rank) = (*nr, *kc, *rank);
        for r in 0..n_rows {
            let b_row = &b[r * rank..(r + 1) * rank];
            let d_row = &mut dst[r * k_cols..(r + 1) * k_cols];
            for k in 0..rank {
                let bv = b_row[k];
                if bv == 0.0 {
                    continue;
                }
                let a_row = &a[k * k_cols..(k + 1) * k_cols];
                for c in 0..k_cols {
                    d_row[c] += bv * a_row[c];
                }
            }
        }
        true
    }
}

/// A row-major `[n_rows, k_cols]` dense matrix: either FP8 E4M3FN + per-row F32 scales
/// (`is_bf16 = false`) or exact native BF16 (`is_bf16 = true`, `row_scales` empty).
#[derive(Debug, Clone)]
pub struct Fp8MatrixHost {
    pub n_rows: usize,
    pub k_cols: usize,
    pub data: Vec<u8>,
    pub row_scales: Vec<f32>,
    pub is_bf16: bool,
}

impl Fp8MatrixHost {
    pub fn byte_size(&self) -> usize {
        self.data.len() + self.row_scales.len() * 4
    }
}

/// Loop Core rank-64 controller weights for one control channel (`attn`, `k`, `v`, or `mlp`).
#[derive(Debug, Clone)]
pub struct LoopControllerHost {
    pub down: Fp8MatrixHost,   // [64, 4608]
    pub forget: Fp8MatrixHost, // [2304, 64]
    pub gain: Fp8MatrixHost,   // [2304, 64]
}

/// All always-resident dense weights for one physical layer (0..23).
#[derive(Debug, Clone)]
pub struct DenseLayerHost {
    pub physical_layer: usize,
    pub is_local: bool,

    // Attention linear projections (FP8 E4M3FN + row scales)
    pub wq: Fp8MatrixHost,        // [3072, 2304]
    pub wk: Fp8MatrixHost,        // [1024, 2304]
    pub wv: Fp8MatrixHost,        // [1024, 2304]
    pub wo: Fp8MatrixHost,        // [2304, 3072]
    pub gate_attn: Fp8MatrixHost, // [3072, 2304]
    pub wr: Fp8MatrixHost,        // [384, 2304]
    pub attn_sink: Vec<f32>,      // [24, 2304] F32 (tiny 216 KB)

    // Clipping & relative position bias table (F32)
    pub q_l2_clip_scale: Vec<f32>,   // [24 * 128]
    pub rel_l2_clip_scale: Vec<f32>, // [24 * 16]
    pub rel_logits_proj: Vec<f32>,   // [16 * 1024]

    // Short convolutions (k = 4)
    pub k_sconv_static: Vec<f32>,              // [1024 * 4]
    pub v_sconv_static: Vec<f32>,              // [1024 * 4]
    pub k_sconv_dyn_proj: Option<Vec<f32>>,    // global only: [32, 2304]
    pub v_sconv_dyn_proj: Option<Vec<f32>>,    // global only: [32, 2304]
    pub attn_sconv: Vec<f32>,                  // [2304 * 4]
    pub mlp_sconv: Vec<f32>,                   // [2304 * 4]

    // Norms (F32)
    pub attn_norm: Option<Vec<f32>>,    // local layers
    pub q_input_norm: Option<Vec<f32>>, // global layers
    pub k_input_norm: Option<Vec<f32>>, // global layers
    pub v_input_norm: Option<Vec<f32>>, // global layers
    pub mlp_norm: Vec<f32>,

    // MoE Router (F32 for high-precision Top-8 gating!)
    pub router_weight: Vec<f32>, // [128, 2304]
    pub router_bias: Vec<f32>,   // [128]

    // Attention residual queries (F32)
    pub attn_res_query: Option<Vec<f32>>, // None for layer 0; [2304] local, [3*2304] global
    pub mlp_res_query: Vec<f32>,          // [2304]

    // Loop Core controllers & per-layer [4, 2304] cross-pass message queries (`Some` only for physical layers 6..17)
    pub controllers: Option<[LoopControllerHost; 4]>, // [attn, k, v, mlp]
    pub loop_msg_queries: Option<Vec<f32>>,           // [4 * 2304]: [Q/attn, K, V, FFN/mlp]
}

/// Complete always-resident dense text weights of Inkling-2-Mini (ready to upload to VRAM,
/// except `embed_bf16` which stays in Host RAM).
pub struct Inkling2DenseHost {
    /// Kept in Host RAM (`[201024, 2304]` raw BF16 bytes = 883 MiB).
    pub embed_bf16: Vec<u8>,
    pub embed_norm: Vec<f32>,
    pub final_norm: Vec<f32>,
    pub output_res_query: Vec<f32>,
    pub middle_cycle_cross_pass_queries: Vec<f32>,    // [24, 2304]
    pub middle_cycle_cross_pass_kv_queries: Vec<f32>, // [24, 2304]
    /// `lm_head` quantized to FP8 E4M3FN + row scales (`~442 MiB` vs `883 MiB` BF16!).
    pub unembed_fp8: Fp8MatrixHost,
    pub layers: Vec<DenseLayerHost>,
}

impl Inkling2DenseHost {
    /// Total bytes required in VRAM for all always-resident FP8 dense + F32 small weights
    /// (excluding `embed_bf16` which stays in Host RAM).
    pub fn total_vram_bytes(&self) -> usize {
        let mut b = self.unembed_fp8.byte_size()
            + (self.embed_norm.len()
                + self.final_norm.len()
                + self.output_res_query.len()
                + self.middle_cycle_cross_pass_queries.len()
                + self.middle_cycle_cross_pass_kv_queries.len())
                * 4;
        for l in &self.layers {
            b += l.wq.byte_size()
                + l.wk.byte_size()
                + l.wv.byte_size()
                + l.wo.byte_size()
                + l.gate_attn.byte_size()
                + l.wr.byte_size();
            b += (l.attn_sink.len()
                + l.q_l2_clip_scale.len()
                + l.rel_l2_clip_scale.len()
                + l.rel_logits_proj.len()
                + l.k_sconv_static.len()
                + l.v_sconv_static.len()
                + l.attn_sconv.len()
                + l.mlp_sconv.len()
                + l.mlp_norm.len()
                + l.router_weight.len()
                + l.router_bias.len()
                + l.mlp_res_query.len())
                * 4;
            if let Some(v) = &l.k_sconv_dyn_proj { b += v.len() * 4; }
            if let Some(v) = &l.v_sconv_dyn_proj { b += v.len() * 4; }
            if let Some(v) = &l.attn_norm { b += v.len() * 4; }
            if let Some(v) = &l.q_input_norm { b += v.len() * 4; }
            if let Some(v) = &l.k_input_norm { b += v.len() * 4; }
            if let Some(v) = &l.v_input_norm { b += v.len() * 4; }
            if let Some(v) = &l.attn_res_query { b += v.len() * 4; }
            if let Some(ctrls) = &l.controllers {
                for c in ctrls {
                    b += c.down.byte_size() + c.forget.byte_size() + c.gain.byte_size();
                }
            }
            if let Some(q) = &l.loop_msg_queries {
                b += q.len() * 4;
            }
        }
        b
    }

    /// Loads all Inkling-2-Mini dense text tensors from `safetensors_path`, casting BF16 linears -> FP8.
    pub fn load_from_safetensors(cfg: &Inkling2Config, safetensors_path: &Path) -> Result<Self> {
        Self::load_from_safetensors_with_bf16(cfg, safetensors_path, false)
    }

    /// Loads all Inkling-2-Mini dense text tensors from `safetensors_path`.
    /// When `dense_bf16` is true, linear projections and `unembed` stay in native BF16 (~2.20 GiB)
    /// instead of quantizing to per-row FP8 E4M3FN (~1.10 GiB).
    pub fn load_from_safetensors_with_bf16(
        cfg: &Inkling2Config,
        safetensors_path: &Path,
        dense_bf16: bool,
    ) -> Result<Self> {
        let overlay = DenseOverlay::from_env()?;
        let overlay_t0 = Instant::now();
        let mut overlay_applied = 0usize;

        let hdr = inspect_safetensors_header(safetensors_path)?;
        let data_base = 8u64 + hdr.header_len;
        let mut file = File::open(safetensors_path)?;

        let embed_bf16 = read_raw_bytes(&mut file, &hdr, data_base, "model.llm.embed.weight")?;
        let embed_norm = read_f32_vec(&mut file, &hdr, data_base, "model.llm.embed_norm.weight")?;
        let final_norm = read_f32_vec(&mut file, &hdr, data_base, "model.llm.norm.weight")?;
        let output_res_query =
            read_f32_vec(&mut file, &hdr, data_base, "model.llm.attn_res.output_query")?;
        let middle_cycle_cross_pass_queries = read_f32_vec(
            &mut file,
            &hdr,
            data_base,
            "model.llm.middle_cycle_cross_pass_queries",
        )?;
        let middle_cycle_cross_pass_kv_queries = read_f32_vec(
            &mut file,
            &hdr,
            data_base,
            "model.llm.middle_cycle_cross_pass_kv_queries",
        )?;
        let unembed_fp8 = read_dense_matrix_overlay(
            &mut file,
            &hdr,
            data_base,
            "model.llm.unembed.weight",
            dense_bf16,
            overlay.as_ref(),
            &mut overlay_applied,
        )?;

        let mut layers = Vec::with_capacity(cfg.num_physical_layers);
        for l in 0..cfg.num_physical_layers {
            let p = format!("model.llm.layers.{l}");
            let is_local = cfg.is_local_layer(l);

            let wq = read_dense_matrix_overlay(&mut file, &hdr, data_base, &format!("{p}.attn.wq_du.weight"), dense_bf16, overlay.as_ref(), &mut overlay_applied)?;
            let wk = read_dense_matrix_overlay(&mut file, &hdr, data_base, &format!("{p}.attn.wk_dv.weight"), dense_bf16, overlay.as_ref(), &mut overlay_applied)?;
            let wv = read_dense_matrix_overlay(&mut file, &hdr, data_base, &format!("{p}.attn.wv_dv.weight"), dense_bf16, overlay.as_ref(), &mut overlay_applied)?;
            let wo = read_dense_matrix_overlay(&mut file, &hdr, data_base, &format!("{p}.attn.wo_ud.weight"), dense_bf16, overlay.as_ref(), &mut overlay_applied)?;
            let gate_attn = read_dense_matrix_overlay(&mut file, &hdr, data_base, &format!("{p}.attn.gate_attn.weight"), dense_bf16, overlay.as_ref(), &mut overlay_applied)?;
            let wr = read_dense_matrix_overlay(&mut file, &hdr, data_base, &format!("{p}.attn.wr_du.weight"), dense_bf16, overlay.as_ref(), &mut overlay_applied)?;
            let mut attn_sink = read_f32_vec(
                &mut file,
                &hdr,
                data_base,
                &format!("{p}.attn.attn_sink_proj.weight"),
            )?;
            if let Some(ov) = overlay.as_ref() {
                if ov.apply_f32(&format!("{p}.attn.attn_sink_proj.weight"), &mut attn_sink) {
                    overlay_applied += 1;
                }
            }

            let q_l2_clip_scale =
                read_f32_vec(&mut file, &hdr, data_base, &format!("{p}.attn.q_l2_clip.scale"))?;
            let rel_l2_clip_scale =
                read_f32_vec(&mut file, &hdr, data_base, &format!("{p}.attn.rel_l2_clip.scale"))?;
            let rel_logits_proj_raw = read_f32_vec(
                &mut file,
                &hdr,
                data_base,
                &format!("{p}.attn.rel_logits_proj.proj"),
            )?;
            // Transpose [d_rel=16, rel_extent=1024] -> [rel_extent=1024, d_rel=16] for coalesced dot(R, proj[dist])
            let d_rel = cfg.d_rel;
            let rel_extent = cfg.rel_extent;
            let mut rel_logits_proj = vec![0.0f32; rel_extent * d_rel];
            for r in 0..d_rel {
                for dist in 0..rel_extent {
                    rel_logits_proj[dist * d_rel + r] = rel_logits_proj_raw[r * rel_extent + dist];
                }
            }

            let (k_sconv_static, v_sconv_static, k_sconv_dyn_proj, v_sconv_dyn_proj) = if is_local
            {
                (
                    read_f32_vec(&mut file, &hdr, data_base, &format!("{p}.attn.k_sconv.weight"))?,
                    read_f32_vec(&mut file, &hdr, data_base, &format!("{p}.attn.v_sconv.weight"))?,
                    None,
                    None,
                )
            } else {
                // Global `static_w` is stored as [4, 1024] with lag 0 = current t.
                // Flip axis 0 and transpose to [1024, 4] ([t-3, t-2, t-1, t]) to match `k_sconv.weight`!
                let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
                let k_raw = read_f32_vec(&mut file, &hdr, data_base, &format!("{p}.attn.k_sconv.static_w"))?;
                let v_raw = read_f32_vec(&mut file, &hdr, data_base, &format!("{p}.attn.v_sconv.static_w"))?;
                let flip_transpose = |raw: &[f32]| -> Vec<f32> {
                    let mut out = vec![0.0f32; kv_dim * 4];
                    for c in 0..kv_dim {
                        for k in 0..4 {
                            out[c * 4 + k] = raw[(3 - k) * kv_dim + c];
                        }
                    }
                    out
                };
                (
                    flip_transpose(&k_raw),
                    flip_transpose(&v_raw),
                    Some(read_f32_vec(
                        &mut file,
                        &hdr,
                        data_base,
                        &format!("{p}.attn.k_sconv.weight_proj"),
                    )?),
                    Some(read_f32_vec(
                        &mut file,
                        &hdr,
                        data_base,
                        &format!("{p}.attn.v_sconv.weight_proj"),
                    )?),
                )
            };

            let attn_sconv =
                read_f32_vec(&mut file, &hdr, data_base, &format!("{p}.attn_sconv.weight"))?;
            let mlp_sconv =
                read_f32_vec(&mut file, &hdr, data_base, &format!("{p}.mlp_sconv.weight"))?;

            let (attn_norm, q_input_norm, k_input_norm, v_input_norm) = if is_local {
                (
                    Some(read_f32_vec(&mut file, &hdr, data_base, &format!("{p}.attn_norm.weight"))?),
                    None,
                    None,
                    None,
                )
            } else {
                (
                    None,
                    Some(read_f32_vec(&mut file, &hdr, data_base, &format!("{p}.q_input_norm.weight"))?),
                    Some(read_f32_vec(&mut file, &hdr, data_base, &format!("{p}.k_input_norm.weight"))?),
                    Some(read_f32_vec(&mut file, &hdr, data_base, &format!("{p}.v_input_norm.weight"))?),
                )
            };

            let mlp_norm = read_f32_vec(&mut file, &hdr, data_base, &format!("{p}.mlp_norm.weight"))?;
            let mut router_weight =
                read_f32_vec(&mut file, &hdr, data_base, &format!("{p}.mlp.gate.weight"))?;
            if let Some(ov) = overlay.as_ref() {
                if ov.apply_f32(&format!("{p}.mlp.gate.weight"), &mut router_weight) {
                    overlay_applied += 1;
                }
            }
            let router_bias =
                read_f32_vec(&mut file, &hdr, data_base, &format!("{p}.mlp.gate.bias"))?;

            let attn_res_query = if l > 0 {
                Some(read_f32_vec(
                    &mut file,
                    &hdr,
                    data_base,
                    &format!("model.llm.attn_res.attn_queries.{}", l - 1),
                )?)
            } else {
                None
            };
            let mlp_res_query = read_f32_vec(
                &mut file,
                &hdr,
                data_base,
                &format!("model.llm.attn_res.mlp_queries.{l}"),
            )?;

            let (controllers, loop_msg_queries) = if cfg.is_loop_core_layer(l) {
                let mut load_ctrl = |name: &str| -> Result<LoopControllerHost> {
                    Ok(LoopControllerHost {
                        down: read_dense_matrix_overlay(
                            &mut file,
                            &hdr,
                            data_base,
                            &format!("{p}.controllers.{name}.down_weight"),
                            dense_bf16,
                            overlay.as_ref(),
                            &mut overlay_applied,
                        )?,
                        forget: read_dense_matrix_overlay(
                            &mut file,
                            &hdr,
                            data_base,
                            &format!("{p}.controllers.{name}.forget_weight"),
                            dense_bf16,
                            overlay.as_ref(),
                            &mut overlay_applied,
                        )?,
                        gain: read_dense_matrix_overlay(
                            &mut file,
                            &hdr,
                            data_base,
                            &format!("{p}.controllers.{name}.gain_weight"),
                            dense_bf16,
                            overlay.as_ref(),
                            &mut overlay_applied,
                        )?,
                    })
                };
                // Per-layer [4, hidden] cross-pass message queries: [Q/attn, K, V, FFN/mlp]
                let i = l - cfg.loop_start_layer;
                let h = cfg.hidden_size;
                let mut mq = Vec::with_capacity(4 * h);
                mq.extend_from_slice(&middle_cycle_cross_pass_queries[(2 * i) * h..(2 * i + 1) * h]);
                mq.extend_from_slice(&middle_cycle_cross_pass_kv_queries[(2 * i) * h..(2 * i + 1) * h]);
                mq.extend_from_slice(&middle_cycle_cross_pass_kv_queries[(2 * i + 1) * h..(2 * i + 2) * h]);
                mq.extend_from_slice(&middle_cycle_cross_pass_queries[(2 * i + 1) * h..(2 * i + 2) * h]);
                (
                    Some([
                        load_ctrl("attn")?,
                        load_ctrl("k")?,
                        load_ctrl("v")?,
                        load_ctrl("mlp")?,
                    ]),
                    Some(mq),
                )
            } else {
                (None, None)
            };

            layers.push(DenseLayerHost {
                physical_layer: l,
                is_local,
                wq,
                wk,
                wv,
                wo,
                gate_attn,
                wr,
                attn_sink,
                q_l2_clip_scale,
                rel_l2_clip_scale,
                rel_logits_proj,
                k_sconv_static,
                v_sconv_static,
                k_sconv_dyn_proj,
                v_sconv_dyn_proj,
                attn_sconv,
                mlp_sconv,
                attn_norm,
                q_input_norm,
                k_input_norm,
                v_input_norm,
                mlp_norm,
                router_weight,
                router_bias,
                attn_res_query,
                mlp_res_query,
                controllers,
                loop_msg_queries,
            });
        }

        if let Some(ov) = overlay.as_ref() {
            eprintln!(
                "[overlay] Applied {}/{} BF16 LoRA deltas from {} in {:.0} ms",
                overlay_applied,
                ov.len(),
                ov.path.display(),
                overlay_t0.elapsed().as_secs_f64() * 1000.0,
            );
        }

        Ok(Self {
            embed_bf16,
            embed_norm,
            final_norm,
            output_res_query,
            middle_cycle_cross_pass_queries,
            middle_cycle_cross_pass_kv_queries,
            unembed_fp8,
            layers,
        })
    }
}

pub fn read_raw_bytes(
    file: &mut File,
    hdr: &SafetensorsHeader,
    data_base: u64,
    name: &str,
) -> Result<Vec<u8>> {
    let entry = hdr
        .tensors
        .get(name)
        .ok_or_else(|| SmallTideError::InvalidModel(format!("missing tensor '{name}'")))?;
    let len = entry.data_offsets[1] - entry.data_offsets[0];
    let mut buf = vec![0u8; len];
    file.seek(SeekFrom::Start(data_base + entry.data_offsets[0] as u64))?;
    file.read_exact(&mut buf)?;
    Ok(buf)
}

pub fn read_f32_vec(
    file: &mut File,
    hdr: &SafetensorsHeader,
    data_base: u64,
    name: &str,
) -> Result<Vec<f32>> {
    let entry = hdr
        .tensors
        .get(name)
        .ok_or_else(|| SmallTideError::InvalidModel(format!("missing tensor '{name}'")))?;
    let raw = read_raw_bytes(file, hdr, data_base, name)?;
    match entry.dtype.as_str() {
        "F32" => Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()),
        "BF16" => Ok(raw
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
            .collect()),
        other => Err(SmallTideError::InvalidModel(format!(
            "unsupported dtype '{other}' for F32 vector '{name}'"
        ))),
    }
}

pub fn read_fp8_matrix(
    file: &mut File,
    hdr: &SafetensorsHeader,
    data_base: u64,
    name: &str,
) -> Result<Fp8MatrixHost> {
    read_dense_matrix(file, hdr, data_base, name, false)
}

pub fn read_dense_matrix(
    file: &mut File,
    hdr: &SafetensorsHeader,
    data_base: u64,
    name: &str,
    keep_bf16: bool,
) -> Result<Fp8MatrixHost> {
    let mut ignored = 0usize;
    read_dense_matrix_overlay(file, hdr, data_base, name, keep_bf16, None, &mut ignored)
}

fn read_dense_matrix_overlay(
    file: &mut File,
    hdr: &SafetensorsHeader,
    data_base: u64,
    name: &str,
    keep_bf16: bool,
    overlay: Option<&DenseOverlay>,
    applied: &mut usize,
) -> Result<Fp8MatrixHost> {
    let entry = hdr
        .tensors
        .get(name)
        .ok_or_else(|| SmallTideError::InvalidModel(format!("missing tensor '{name}'")))?;
    if entry.shape.len() != 2 {
        return Err(SmallTideError::InvalidModel(format!(
            "expected 2D matrix for '{name}', got {:?}",
            entry.shape
        )));
    }
    let (n_rows, k_cols) = (entry.shape[0], entry.shape[1]);
    let mut raw = read_raw_bytes(file, hdr, data_base, name)?;
    match entry.dtype.as_str() {
        "BF16" => {
            if let Some(ov) = overlay {
                if ov.apply_bf16(name, &mut raw, n_rows, k_cols) {
                    *applied += 1;
                }
            }
            if keep_bf16 {
                Ok(Fp8MatrixHost {
                    n_rows,
                    k_cols,
                    data: raw,
                    row_scales: Vec::new(),
                    is_bf16: true,
                })
            } else {
                let (data, row_scales) = quantize_bf16_bytes_to_fp8_rows(&raw, n_rows, k_cols);
                Ok(Fp8MatrixHost {
                    n_rows,
                    k_cols,
                    data,
                    row_scales,
                    is_bf16: false,
                })
            }
        }
        other => Err(SmallTideError::InvalidModel(format!(
            "expected BF16 for dense matrix '{name}', got '{other}'"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlay_merges_bf16_lora_exact() {
        let mut ov = DenseOverlay {
            path: PathBuf::from("mem"),
            lora: HashMap::new(),
        };
        // W = [[1, 2, 3], [4, 5, 6]], B = [[1, 0], [0, 2]], A = [[0.5, 1.0, 0.0], [0.0, -0.5, 1.0]]
        // B @ A = [[0.5, 1.0, 0.0], [0.0, -1.0, 2.0]] -> W + B@A = [[1.5, 3.0, 3.0], [4.0, 4.0, 8.0]]
        ov.lora.insert(
            "test.w".to_string(),
            (
                2,
                3,
                2,
                vec![1.0, 0.0, 0.0, 2.0],
                vec![0.5, 1.0, 0.0, 0.0, -0.5, 1.0],
            ),
        );
        let base = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut raw = Vec::new();
        for &v in &base {
            raw.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        assert!(ov.apply_bf16("test.w", &mut raw, 2, 3));
        let got: Vec<f32> = raw
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect();
        assert_eq!(got, vec![1.5, 3.0, 3.0, 4.0, 4.0, 8.0]);

        let mut f32_w = base.to_vec();
        assert!(ov.apply_f32("test.w", &mut f32_w));
        assert_eq!(f32_w, vec![1.5, 3.0, 3.0, 4.0, 4.0, 8.0]);
    }
}
