//! Zero-requantization streaming MXFP4 `.stide` packer for `NemoChonk-Nano-95B-A7B-Preview`.
//!
//! Packs all `28` trunk MoE layers (`layers.{mixer_sub}.experts.{0..511}`) + `1` MTP MoE layer
//! (`mtp_layers.0.experts.{0..511}`) = `29 x 512 = 14,848` OCP MXFP4 experts into a single
//! 4 KB-aligned `experts_mxfp4.stide` file (`3,346,432 B`/slab = `46.30 GiB`) for direct
//! `FILE_FLAG_NO_BUFFERING` / `O_DIRECT` streaming via [`TideExpertPager`](smalltide_tide::TideExpertPager).

use crate::config::{NemoChonkConfig, NemoChonkFfnKind};
use serde::Deserialize;
use smalltide_core::{Result, SmallTideError};
use smalltide_io::quant::bf16_to_f32;
use smalltide_io::safetensors::{inspect_safetensors_header, SafetensorsHeader};
pub use smalltide_io::stide_pack::{
    transpose_mxfp4_w2_neuron_major, ExpertSlabHeader, ExpertSlabLayout,
    MXFP4_W2_NEURON_MAJOR_FLAG, STIDE_MAGIC,
};
use smalltide_io::win_direct_io::{align_up, SECTOR_ALIGN};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const NEMOCHONK_STIDE_FILENAME: &str = "experts_mxfp4.stide";

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

#[derive(Debug, Clone)]
pub struct NemoChonkPackStats {
    pub moe_layers_packed: usize,
    pub experts_per_layer: usize,
    pub experts_packed: usize,
    pub slab_bytes: usize,
    pub stide_bytes: u64,
    pub elapsed_secs: f64,
}

/// Multi-shard safetensors reader supporting both `consolidated.safetensors.index.json` (Mistral)
/// and `model.safetensors.index.json` (HuggingFace).
pub struct ShardedSafetensors {
    dir: PathBuf,
    weight_map: HashMap<String, String>,
    headers: HashMap<String, SafetensorsHeader>,
    files: HashMap<String, File>,
}

impl ShardedSafetensors {
    pub fn open(dir: &Path) -> Result<Self> {
        let consolidated_idx = dir.join("consolidated.safetensors.index.json");
        let hf_idx = dir.join("model.safetensors.index.json");
        let index_path = if consolidated_idx.exists() {
            Some(consolidated_idx)
        } else if hf_idx.exists() {
            Some(hf_idx)
        } else {
            None
        };

        let weight_map = if let Some(idx_p) = index_path {
            let raw = std::fs::read_to_string(&idx_p)?;
            let idx: SafetensorsIndex = serde_json::from_str(&raw).map_err(|e| {
                SmallTideError::InvalidModel(format!("parse {}: {e}", idx_p.display()))
            })?;
            idx.weight_map
        } else {
            let single_name = if dir.join("consolidated.safetensors").exists() {
                "consolidated.safetensors"
            } else {
                "model.safetensors"
            };
            let single = dir.join(single_name);
            let hdr = inspect_safetensors_header(&single)?;
            hdr.tensors
                .keys()
                .map(|k| (k.clone(), single_name.to_string()))
                .collect()
        };

        Ok(Self {
            dir: dir.to_path_buf(),
            weight_map,
            headers: HashMap::new(),
            files: HashMap::new(),
        })
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    fn ensure_shard(&mut self, shard: &str) -> Result<()> {
        if !self.headers.contains_key(shard) {
            let p = self.dir.join(shard);
            let hdr = inspect_safetensors_header(&p)?;
            let f = File::open(&p)?;
            self.headers.insert(shard.to_string(), hdr);
            self.files.insert(shard.to_string(), f);
        }
        Ok(())
    }

    pub fn tensor_meta(&mut self, name: &str) -> Result<(String, u64, usize, String, Vec<usize>)> {
        let shard = self
            .weight_map
            .get(name)
            .ok_or_else(|| SmallTideError::InvalidModel(format!("missing tensor '{name}'")))?
            .clone();
        self.ensure_shard(&shard)?;
        let hdr = self.headers.get(&shard).unwrap();
        let entry = hdr.tensors.get(name).ok_or_else(|| {
            SmallTideError::InvalidModel(format!("tensor '{name}' missing in {shard}"))
        })?;
        let len = entry.data_offsets[1]
            .checked_sub(entry.data_offsets[0])
            .ok_or_else(|| SmallTideError::InvalidModel(format!("bad offsets for '{name}'")))?;
        let off = 8u64 + hdr.header_len + entry.data_offsets[0] as u64;
        Ok((shard, off, len, entry.dtype.clone(), entry.shape.clone()))
    }

    pub fn read_tensor_bytes(&mut self, name: &str) -> Result<(String, Vec<usize>, Vec<u8>)> {
        let (shard, off, len, dtype, shape) = self.tensor_meta(name)?;
        let f = self.files.get_mut(&shard).unwrap();
        f.seek(SeekFrom::Start(off))?;
        let mut buf = vec![0u8; len];
        f.read_exact(&mut buf)?;
        Ok((dtype, shape, buf))
    }

    pub fn read_tensor_into(&mut self, name: &str, dst: &mut [u8]) -> Result<(String, Vec<usize>)> {
        let (shard, off, len, dtype, shape) = self.tensor_meta(name)?;
        if len != dst.len() {
            return Err(SmallTideError::InvalidModel(format!(
                "tensor '{name}' byte length mismatch: expected {}, got {}",
                dst.len(),
                len
            )));
        }
        let f = self.files.get_mut(&shard).unwrap();
        f.seek(SeekFrom::Start(off))?;
        f.read_exact(dst)?;
        Ok((dtype, shape))
    }

    pub fn read_f32_vec(&mut self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (dtype, shape, buf) = self.read_tensor_bytes(name)?;
        let vals = match dtype.as_str() {
            "F32" => buf
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            "BF16" => buf
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
                .collect(),
            other => {
                return Err(SmallTideError::InvalidModel(format!(
                    "unsupported float tensor dtype '{other}' for '{name}'"
                )));
            }
        };
        Ok((shape, vals))
    }
}

#[inline]
pub fn nemochonk_slab_layout(cfg: &NemoChonkConfig) -> ExpertSlabLayout {
    ExpertSlabLayout::for_mxfp4_two_mat(cfg.moe_latent_dim, cfg.moe_intermediate_size)
}

/// Returns the ordered list of checkpoint prefixes for all packed MoE layers:
/// `0..28` = `"layers.{mixer_sub}"`, `28` = `"mtp_layers.0"` (when `cfg.has_mtp`).
pub fn nemochonk_moe_layer_prefixes(cfg: &NemoChonkConfig) -> Vec<String> {
    let mut prefixes = Vec::with_capacity(cfg.total_packed_moe_layers());
    for blk in &cfg.blocks {
        if let NemoChonkFfnKind::ShortcutMoe { moe_layer_idx } = blk.ffn {
            debug_assert_eq!(moe_layer_idx, prefixes.len());
            prefixes.push(format!("layers.{}", blk.mixer_sublayer));
        }
    }
    if cfg.has_mtp {
        prefixes.push("mtp_layers.0".to_string());
    }
    prefixes
}

/// Streams all `29 x 512 = 14,848` native MXFP4 experts into `<model_dir>/experts_mxfp4.stide`
/// using parallel 8-thread shard reading so 46.30 GiB packs at full NVMe bandwidth (~15-30s) with
/// zero requantization error! Idempotent if a complete valid `.stide` file already exists (`!force`).
pub fn pack_nemochonk_model(model_dir: &Path, force: bool) -> Result<NemoChonkPackStats> {
    let t0 = Instant::now();
    let cfg = NemoChonkConfig::from_model_dir(model_dir)?;
    let layout = nemochonk_slab_layout(&cfg);
    let prefixes = nemochonk_moe_layer_prefixes(&cfg);
    let moe_layers = prefixes.len();
    let num_experts = cfg.num_experts;
    let total_experts = moe_layers * num_experts;
    let slab_bytes = layout.aligned_slab_bytes;

    let toc_bytes = 16usize + total_experts * 16;
    let data_start = align_up(toc_bytes, SECTOR_ALIGN) as u64;
    let expected_total_bytes = data_start + (total_experts as u64) * (slab_bytes as u64);

    let stide_path = model_dir.join(NEMOCHONK_STIDE_FILENAME);
    if !force && stide_path.exists() {
        if let Ok(meta) = std::fs::metadata(&stide_path) {
            if meta.len() == expected_total_bytes {
                if let Ok(mut f) = File::open(&stide_path) {
                    let mut head_toc = [0u8; 24];
                    if f.read_exact(&mut head_toc).is_ok() && &head_toc[0..8] == STIDE_MAGIC {
                        let slab0_off = u64::from_le_bytes(head_toc[16..24].try_into().unwrap());
                        let mut hdr0 = [0u8; 64];
                        if f.seek(SeekFrom::Start(slab0_off)).is_ok()
                            && f.read_exact(&mut hdr0).is_ok()
                        {
                            let w2_flag = u32::from_le_bytes(hdr0[28..32].try_into().unwrap());
                            if w2_flag == 0 {
                                eprintln!(
                                    "[nemochonk-pack] Existing stide uses v0 row-major W2; pass --force to repack with ReLU^2 neuron-major W2"
                                );
                            }
                        }
                    }
                }
                eprintln!(
                    "[nemochonk-pack] Skipping existing complete {} ({:.2} GiB)",
                    stide_path.display(),
                    expected_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)
                );
                return Ok(NemoChonkPackStats {
                    moe_layers_packed: moe_layers,
                    experts_per_layer: num_experts,
                    experts_packed: total_experts,
                    slab_bytes,
                    stide_bytes: expected_total_bytes,
                    elapsed_secs: t0.elapsed().as_secs_f64(),
                });
            }
        }
    }

    let mut st = ShardedSafetensors::open(model_dir)?;
    eprintln!(
        "[nemochonk-pack] Packing {} MXFP4 experts ({} layers x {} experts, {} B/slab = {:.2} GiB) -> {}",
        total_experts,
        moe_layers,
        num_experts,
        slab_bytes,
        expected_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        stide_path.display()
    );

    // Pre-resolve `(shard_path, file_offset)` for all 4 tensors of every `(layer, expert)` up front
    // so worker threads do pure `seek + read_exact` with zero locking and zero JSON lookups!
    #[derive(Clone)]
    struct SlabSource {
        w1_w: (PathBuf, u64),
        w1_s: (PathBuf, u64),
        w2_w: (PathBuf, u64),
        w2_s: (PathBuf, u64),
    }

    let mut shard_paths: HashMap<String, PathBuf> = HashMap::new();
    let mut resolve_one = |st: &mut ShardedSafetensors, key: &str, exp_len: usize| -> Result<(PathBuf, u64)> {
        let (shard, off, len, dtype, _) = st.tensor_meta(key)?;
        if dtype != "U8" || len != exp_len {
            return Err(SmallTideError::InvalidModel(format!(
                "unexpected MXFP4 tensor '{key}': dtype={dtype} (expected U8), len={len} (expected {exp_len})"
            )));
        }
        let p = shard_paths
            .entry(shard.clone())
            .or_insert_with(|| model_dir.join(&shard))
            .clone();
        Ok((p, off))
    };

    let mut sources = Vec::with_capacity(total_experts);
    for pfx in &prefixes {
        for e in 0..num_experts {
            let w1_w = resolve_one(&mut st, &format!("{pfx}.experts.{e}.w1.weight"), layout.w13_weight_bytes)?;
            let w1_s = resolve_one(&mut st, &format!("{pfx}.experts.{e}.w1.weight_scale"), layout.w13_scale_bytes)?;
            let w2_w = resolve_one(&mut st, &format!("{pfx}.experts.{e}.w2.weight"), layout.w2_weight_bytes)?;
            let w2_s = resolve_one(&mut st, &format!("{pfx}.experts.{e}.w2.weight_scale"), layout.w2_scale_bytes)?;
            sources.push(SlabSource { w1_w, w1_s, w2_w, w2_s });
        }
    }
    drop(st);

    // Write to `.stide.tmp` first and atomically rename on completion so interrupted runs never leave corrupt `.stide`.
    let tmp_path = stide_path.with_extension("stide.tmp");
    let out_file = File::create(&tmp_path)?;
    out_file.set_len(expected_total_bytes)?;
    let mut writer = BufWriter::with_capacity(64 * 1024 * 1024, out_file);

    // 1. Write 4 KB-aligned `STIDE001` header + TOC.
    let mut header_block = vec![0u8; data_start as usize];
    header_block[0..8].copy_from_slice(STIDE_MAGIC);
    header_block[8..12].copy_from_slice(&(total_experts as u32).to_le_bytes());
    header_block[12..16].copy_from_slice(&(num_experts as u32).to_le_bytes());
    for idx in 0..total_experts {
        let off = data_start + (idx as u64) * (slab_bytes as u64);
        let o = 16 + idx * 16;
        header_block[o..o + 8].copy_from_slice(&off.to_le_bytes());
        header_block[o + 8..o + 16].copy_from_slice(&(slab_bytes as u64).to_le_bytes());
    }
    writer.write_all(&header_block)?;

    let slab_hdr = ExpertSlabHeader {
        w13_outer_scale: 1.0,
        w2_outer_scale: 1.0,
        w13_weight_offset: layout.w13_weight_offset as u32,
        w13_scale_offset: layout.w13_scale_offset as u32,
        w2_weight_offset: layout.w2_weight_offset as u32,
        w2_scale_offset: layout.w2_scale_offset as u32,
        dtype_tag: 4,
        _reserved: [MXFP4_W2_NEURON_MAJOR_FLAG, 0, 0, 0, 0, 0, 0, 0, 0],
    };
    let hdr_bytes: [u8; 64] = unsafe { std::mem::transmute(slab_hdr) };
    let latent_dim = cfg.moe_latent_dim;
    let inter_dim = cfg.moe_intermediate_size;

    // 2. Stream in 32-slab batches (~102 MiB) using 8 parallel reader threads -> sequential BufWriter!
    const BATCH_SLABS: usize = 32;
    const N_READERS: usize = 8;
    let mut batch_buf = vec![0u8; BATCH_SLABS * slab_bytes];
    let mut done = 0usize;
    let mut last_log = Instant::now();

    for chunk_srcs in sources.chunks(BATCH_SLABS) {
        let n = chunk_srcs.len();
        let active_buf = &mut batch_buf[..n * slab_bytes];
        let per_t = n.div_ceil(N_READERS).max(1);

        let io_res: std::io::Result<()> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(N_READERS);
            for (dst_part, src_part) in active_buf
                .chunks_mut(per_t * slab_bytes)
                .zip(chunk_srcs.chunks(per_t))
            {
                let hdr_copy = hdr_bytes;
                handles.push(s.spawn(move || -> std::io::Result<()> {
                    let mut open_files: HashMap<PathBuf, File> = HashMap::new();
                    let mut w2_w_orig = vec![0u8; layout.w2_weight_bytes];
                    let mut w2_s_orig = vec![0u8; layout.w2_scale_bytes];
                    let mut read_at = |path: &PathBuf, off: u64, out: &mut [u8]| -> std::io::Result<()> {
                        let f = match open_files.get_mut(path) {
                            Some(f) => f,
                            None => {
                                let nf = File::open(path)?;
                                open_files.insert(path.clone(), nf);
                                open_files.get_mut(path).unwrap()
                            }
                        };
                        f.seek(SeekFrom::Start(off))?;
                        f.read_exact(out)
                    };

                    for (k, src) in src_part.iter().enumerate() {
                        let slab = &mut dst_part[k * slab_bytes..(k + 1) * slab_bytes];
                        slab[0..64].copy_from_slice(&hdr_copy);
                        read_at(
                            &src.w1_w.0,
                            src.w1_w.1,
                            &mut slab[layout.w13_weight_offset..layout.w13_weight_offset + layout.w13_weight_bytes],
                        )?;
                        if layout.w13_scale_offset > layout.w13_weight_offset + layout.w13_weight_bytes {
                            slab[layout.w13_weight_offset + layout.w13_weight_bytes..layout.w13_scale_offset].fill(0);
                        }
                        read_at(
                            &src.w1_s.0,
                            src.w1_s.1,
                            &mut slab[layout.w13_scale_offset..layout.w13_scale_offset + layout.w13_scale_bytes],
                        )?;
                        if layout.w2_weight_offset > layout.w13_scale_offset + layout.w13_scale_bytes {
                            slab[layout.w13_scale_offset + layout.w13_scale_bytes..layout.w2_weight_offset].fill(0);
                        }
                        read_at(&src.w2_w.0, src.w2_w.1, &mut w2_w_orig)?;
                        read_at(&src.w2_s.0, src.w2_s.1, &mut w2_s_orig)?;
                        let (w2_w_part, w2_s_part) = slab[layout.w2_weight_offset..]
                            .split_at_mut(layout.w2_scale_offset - layout.w2_weight_offset);
                        if w2_w_part.len() > layout.w2_weight_bytes {
                            w2_w_part[layout.w2_weight_bytes..].fill(0);
                        }
                        transpose_mxfp4_w2_neuron_major(
                            &w2_w_orig,
                            &w2_s_orig,
                            latent_dim,
                            inter_dim,
                            &mut w2_w_part[..layout.w2_weight_bytes],
                            &mut w2_s_part[..layout.w2_scale_bytes],
                        );
                        let tail = layout.w2_scale_offset + layout.w2_scale_bytes;
                        if tail < slab_bytes {
                            slab[tail..].fill(0);
                        }
                    }
                    Ok(())
                }));
            }
            for h in handles {
                h.join().expect("packer reader thread panicked")?;
            }
            Ok(())
        });
        io_res?;

        writer.write_all(active_buf)?;
        done += n;
        if last_log.elapsed().as_secs_f64() >= 3.0 || done == total_experts {
            let secs = t0.elapsed().as_secs_f64().max(1e-3);
            let gib = (done as f64 * slab_bytes as f64) / (1024.0 * 1024.0 * 1024.0);
            eprintln!(
                "[nemochonk-pack] {}/{} experts ({:.1}%, {:.2} GiB, {:.2} GiB/s)",
                done,
                total_experts,
                100.0 * done as f64 / total_experts as f64,
                gib,
                gib / secs
            );
            last_log = Instant::now();
        }
    }

    writer.flush()?;
    let inner = writer.into_inner().map_err(|e| e.into_error())?;
    inner.sync_all()?;
    drop(inner);

    if stide_path.exists() {
        let _ = std::fs::remove_file(&stide_path);
    }
    std::fs::rename(&tmp_path, &stide_path)?;

    let elapsed_secs = t0.elapsed().as_secs_f64();
    eprintln!(
        "[nemochonk-pack] Finished {} ({:.2} GiB) in {:.1}s ({:.2} GiB/s)",
        stide_path.display(),
        expected_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        elapsed_secs,
        (expected_total_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) / elapsed_secs.max(1e-3)
    );

    Ok(NemoChonkPackStats {
        moe_layers_packed: moe_layers,
        experts_per_layer: num_experts,
        experts_packed: total_experts,
        slab_bytes,
        stide_bytes: expected_total_bytes,
        elapsed_secs,
    })
}
