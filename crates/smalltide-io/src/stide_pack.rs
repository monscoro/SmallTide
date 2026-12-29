//! 4 KB-aligned contiguous single-expert layout (`.stide`) & Inkling-2-Mini safetensors slicer.
//!
//! In upstream `model-00001-of-00001.safetensors`, each layer's 128 experts are stacked into
//! separate tensors (`w13_weight`, `w13_weight_scale`, `w13_weight_outer_scale_denominator`,
//! `w2_weight`, `w2_weight_scale`, `w2_weight_outer_scale_denominator`).
//!
//! Packing each `(layer, expert_id)` contiguously into a 4 KB-aligned slab enables:
//! - Stage 2 (NVMe -> RAM): ONE single `FILE_FLAG_NO_BUFFERING` aligned read per expert (~0.96 ms)
//! - Stage 1 (RAM -> VRAM): ONE single `hipMemcpyAsync` DMA transfer per expert (~0.158 ms)
//! - GPU Kernel: Fixed compile-time byte offsets from `expert_pool_base + slot * expert_stride`!

use crate::safetensors::{inspect_safetensors_header, SafetensorsHeader};
use crate::win_direct_io::{align_up, DirectFile, AlignedBuffer, SECTOR_ALIGN};
use smalltide_core::{DType, ExpertId, Inkling2Config, PhysicalLayerId, Result, SmallTideError};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

/// `ExpertSlabHeader._reserved[0]` flag (at byte offset 28, `u32` index 7) indicating that an
/// OCP MXFP4 (`dtype_tag == 4`) routed expert slab stores `W2` in **Neuron-Major (`K`-outer)**
/// layout (`W2_T.weight [inter, hidden/2]` + `W2_T.scale [inter/32, hidden]`) for zero-skip
/// `ClampedReLU²` execution (`0` = v0 Row-Major `[hidden, inter/2]` + `[hidden, inter/32]`).
pub const MXFP4_W2_NEURON_MAJOR_FLAG: u32 = 1;

/// Fixed 64-byte header at the start of every contiguous expert slab (both in RAM and VRAM).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ExpertSlabHeader {
    pub w13_outer_scale: f32,
    pub w2_outer_scale: f32,
    pub w13_weight_offset: u32,
    pub w13_scale_offset: u32,
    pub w2_weight_offset: u32,
    pub w2_scale_offset: u32,
    pub dtype_tag: u32, // 0 = NVFP4, 1 = MXFP8, 2 = EXL3, 3 = FP8B128, 4 = MXFP4
    pub _reserved: [u32; 9],
}

const _: () = assert!(std::mem::size_of::<ExpertSlabHeader>() == 64);
const _: () = assert!(std::mem::offset_of!(ExpertSlabHeader, _reserved) == 28);

/// Losslessly transposes an OCP MXFP4 `W2` matrix from HuggingFace Row-Major layout
/// (`w2_orig [hidden, inter/2]`, `s2_orig [hidden, inter/32]`) into Neuron-Major (`K`-outer)
/// layout (`w2_dst [inter, hidden/2]`, `s2_dst [inter/32, hidden]`):
/// - Each neuron `k in 0..inter` owns `hidden / 2` contiguous E2M1 bytes (`384 B = 3 x 128 B`
///   GPU cache lines for `hidden = 768`), where byte `p` packs output `2*p` in its low nibble
///   and output `2*p + 1` in its high nibble.
/// - Each 32-neuron scale group `g in 0..(inter / 32)` owns `hidden` contiguous UE8M0 bytes.
pub fn transpose_mxfp4_w2_neuron_major(
    w2_orig: &[u8],
    s2_orig: &[u8],
    hidden: usize,
    inter: usize,
    w2_dst: &mut [u8],
    s2_dst: &mut [u8],
) {
    assert_eq!(hidden % 2, 0, "MXFP4 W2 hidden must be even");
    assert_eq!(inter % 32, 0, "MXFP4 W2 inter must be multiple of 32");
    let half_hidden = hidden / 2;
    let half_inter = inter / 2;
    let n_groups = inter / 32;
    assert_eq!(w2_orig.len(), hidden * half_inter);
    assert_eq!(w2_dst.len(), inter * half_hidden);
    assert_eq!(s2_orig.len(), hidden * n_groups);
    assert_eq!(s2_dst.len(), n_groups * hidden);

    // Cache-tiled 2-neuron-per-byte x 32-pair transpose so L1d stays hot across 1.5 MiB matrices.
    const P_TILE: usize = 32;
    const KB_TILE: usize = 64;
    for p0 in (0..half_hidden).step_by(P_TILE) {
        let p_end = (p0 + P_TILE).min(half_hidden);
        for kb0 in (0..half_inter).step_by(KB_TILE) {
            let kb_end = (kb0 + KB_TILE).min(half_inter);
            for p in p0..p_end {
                let row0 = &w2_orig[(2 * p) * half_inter..];
                let row1 = &w2_orig[(2 * p + 1) * half_inter..];
                for kb in kb0..kb_end {
                    let b0 = row0[kb];
                    let b1 = row1[kb];
                    w2_dst[(2 * kb) * half_hidden + p] = (b0 & 0x0F) | ((b1 & 0x0F) << 4);
                    w2_dst[(2 * kb + 1) * half_hidden + p] = (b0 >> 4) | (b1 & 0xF0);
                }
            }
        }
    }

    for n in 0..hidden {
        let s_row = &s2_orig[n * n_groups..(n + 1) * n_groups];
        for g in 0..n_groups {
            s2_dst[g * hidden + n] = s_row[g];
        }
    }
}

/// Exact byte layout of a single packed expert slab for a given quantization class.
#[derive(Debug, Clone, Copy)]
pub struct ExpertSlabLayout {
    pub dtype: DType,
    pub header_bytes: usize,
    pub w13_weight_offset: usize,
    pub w13_weight_bytes: usize,
    pub w13_scale_offset: usize,
    pub w13_scale_bytes: usize,
    pub w2_weight_offset: usize,
    pub w2_weight_bytes: usize,
    pub w2_scale_offset: usize,
    pub w2_scale_bytes: usize,
    /// Total 4 KB-aligned stride of one expert slab on disk, in RAM, and in VRAM.
    pub aligned_slab_bytes: usize,
}

impl ExpertSlabLayout {
    /// Generic NVFP4 (`group_size=16`, FP8 E4M3FN block scales) contiguous expert slab layout
    /// for any `(hidden_size, intermediate_size)` (e.g., Qwen4-35B-A3B: `2048, 512` -> `1,773,568 B`).
    pub fn for_nvfp4(hidden_size: usize, intermediate_size: usize) -> Self {
        assert_eq!(hidden_size % 16, 0, "NVFP4 hidden_size must be multiple of 16");
        assert_eq!(intermediate_size % 16, 0, "NVFP4 intermediate_size must be multiple of 16");
        let w13_params = (2 * intermediate_size) * hidden_size;
        let w2_params = hidden_size * intermediate_size;
        let w13_w = w13_params / 2;
        let w13_s = w13_params / 16;
        let w2_w = w2_params / 2;
        let w2_s = w2_params / 16;

        let header_bytes = 64;
        let w13_weight_offset = align_up(header_bytes, 64);
        let w13_scale_offset = align_up(w13_weight_offset + w13_w, 64);
        let w2_weight_offset = align_up(w13_scale_offset + w13_s, 64);
        let w2_scale_offset = align_up(w2_weight_offset + w2_w, 64);
        let aligned_slab_bytes = align_up(w2_scale_offset + w2_s, SECTOR_ALIGN);

        Self {
            dtype: DType::NVFP4,
            header_bytes,
            w13_weight_offset,
            w13_weight_bytes: w13_w,
            w13_scale_offset,
            w13_scale_bytes: w13_s,
            w2_weight_offset,
            w2_weight_bytes: w2_w,
            w2_scale_offset,
            w2_scale_bytes: w2_s,
            aligned_slab_bytes,
        }
    }

    /// Generic `[128, 128]` f32 block-scaled FP8 E4M3FN contiguous expert slab layout
    /// (e.g. `Qwen/Qwen4-35B-A3B-FP8`: `2048, 512` -> `3,248,128 B` = `3.098 MiB`/slab).
    ///
    /// Per-row replicated `[K / 128]` f32 scales have byte stride `(K / 128) * 4 == K / 32`,
    /// matching MXFP8's exact row/scale byte strides across all CUDA and HIP MoE kernels!
    pub fn for_fp8_b128(hidden_size: usize, intermediate_size: usize) -> Self {
        assert_eq!(hidden_size % 128, 0, "FP8B128 hidden_size must be multiple of 128");
        assert_eq!(intermediate_size % 128, 0, "FP8B128 intermediate_size must be multiple of 128");
        let w13_params = (2 * intermediate_size) * hidden_size;
        let w2_params = hidden_size * intermediate_size;
        let w13_w = w13_params;
        let w13_s = w13_params / 32; // (K / 128) * 4 B per row
        let w2_w = w2_params;
        let w2_s = w2_params / 32; // (inter / 128) * 4 B per row

        let header_bytes = 64;
        let w13_weight_offset = align_up(header_bytes, 64);
        let w13_scale_offset = align_up(w13_weight_offset + w13_w, 64);
        let w2_weight_offset = align_up(w13_scale_offset + w13_s, 64);
        let w2_scale_offset = align_up(w2_weight_offset + w2_w, 64);
        let aligned_slab_bytes = align_up(w2_scale_offset + w2_s, SECTOR_ALIGN);

        Self {
            dtype: DType::FP8B128,
            header_bytes,
            w13_weight_offset,
            w13_weight_bytes: w13_w,
            w13_scale_offset,
            w13_scale_bytes: w13_s,
            w2_weight_offset,
            w2_weight_bytes: w2_w,
            w2_scale_offset,
            w2_scale_bytes: w2_s,
            aligned_slab_bytes,
        }
    }

    /// Generic 2-matrix (`w1 [inter, in_dim]` + `w2 [out_dim, inter]`, no gate `w3`) MXFP4
    /// (`group_size=32`, `UE8M0` block scales) contiguous expert slab layout (e.g., Mistral 5 Nano /
    /// NemoChonk Latent MoE: `in_dim=768, inter=4096` -> `3,346,432 B` = `3.191 MiB`/slab).
    ///
    /// Note: `w1` is stored in the `w13_*` fields (`dtype_tag = 4` in `ExpertSlabHeader`).
    pub fn for_mxfp4_two_mat(in_out_dim: usize, intermediate_size: usize) -> Self {
        assert_eq!(in_out_dim % 32, 0, "MXFP4 in_out_dim must be multiple of 32");
        assert_eq!(intermediate_size % 32, 0, "MXFP4 intermediate_size must be multiple of 32");
        let w1_params = intermediate_size * in_out_dim;
        let w2_params = in_out_dim * intermediate_size;
        let w1_w = w1_params / 2;
        let w1_s = w1_params / 32;
        let w2_w = w2_params / 2;
        let w2_s = w2_params / 32;

        let header_bytes = 64;
        let w13_weight_offset = align_up(header_bytes, 64);
        let w13_scale_offset = align_up(w13_weight_offset + w1_w, 64);
        let w2_weight_offset = align_up(w13_scale_offset + w1_s, 64);
        let w2_scale_offset = align_up(w2_weight_offset + w2_w, 64);
        let aligned_slab_bytes = align_up(w2_scale_offset + w2_s, SECTOR_ALIGN);

        Self {
            dtype: DType::MXFP4,
            header_bytes,
            w13_weight_offset,
            w13_weight_bytes: w1_w,
            w13_scale_offset,
            w13_scale_bytes: w1_s,
            w2_weight_offset,
            w2_weight_bytes: w2_w,
            w2_scale_offset,
            w2_scale_bytes: w2_s,
            aligned_slab_bytes,
        }
    }

    pub fn for_inkling2(cfg: &Inkling2Config, dtype: DType) -> Self {
        let d = cfg.hidden_size; // 2304
        let ff = cfg.intermediate_size; // 1152
        // w13: [2 * ff, d] = [2304, 2304] (5,308,416 params)
        // w2:  [d, ff]     = [2304, 1152] (2,654,208 params)
        let w13_params = (2 * ff) * d;
        let w2_params = d * ff;

        let (w13_w, w13_s, w2_w, w2_s) = match dtype {
            // NVFP4: [1, 16] FP8 E4M3 block scales (verified [128, 2304, 144] & [128, 2304, 72])
            DType::NVFP4 => (w13_params / 2, w13_params / 16, w2_params / 2, w2_params / 16),
            // MXFP8: on-disk safetensors stores [128, N, K/32] UE8M0 scales ([128, 2304, 72] & [128, 2304, 36])!
            DType::MXFP8 => (w13_params, w13_params / 32, w2_params, w2_params / 32),
            _ => panic!("ExpertSlabLayout only supports NVFP4 and MXFP8"),
        };

        let header_bytes = 64;
        let w13_weight_offset = align_up(header_bytes, 64);
        let w13_scale_offset = align_up(w13_weight_offset + w13_w, 64);
        let w2_weight_offset = align_up(w13_scale_offset + w13_s, 64);
        let w2_scale_offset = align_up(w2_weight_offset + w2_w, 64);
        let aligned_slab_bytes = align_up(w2_scale_offset + w2_s, SECTOR_ALIGN);

        Self {
            dtype,
            header_bytes,
            w13_weight_offset,
            w13_weight_bytes: w13_w,
            w13_scale_offset,
            w13_scale_bytes: w13_s,
            w2_weight_offset,
            w2_weight_bytes: w2_w,
            w2_scale_offset,
            w2_scale_bytes: w2_s,
            aligned_slab_bytes,
        }
    }

    /// Packed EXL3 `bpw`-bit (`bpw in 1..=8`) routed expert slab layout for MoE models with
    /// separate `gate`, `up`, `down` trellis matrices (e.g. GLM-5.3-Flash: `hidden_size=4096`,
    /// `intermediate_size=2048` -> `6.04 / 9.04 / 12.04 / 15.04 / 18.04 MiB` for `2/3/4/5/6` bpw).
    ///
    /// Slab field mapping in `ExpertSlabHeader` (`dtype_tag = 2`):
    ///   - `w13_weight_offset`: `gate.trellis` (`H * I * bpw / 8` bytes)
    ///   - `w13_scale_offset`:  `up.trellis`   (`H * I * bpw / 8` bytes)
    ///   - `w2_weight_offset`:  `down.trellis` (`I * H * bpw / 8` bytes)
    ///   - `w2_scale_offset`:   packed FP16 Hadamard scales table:
    ///       `[gate.suh (2*H), gate.svh (2*I), up.suh (2*H), up.svh (2*I), down.suh (2*I), down.svh (2*H)]`
    ///       (each 64-byte aligned; exact offsets stored in `_reserved[1..7]`, codebook ID in `_reserved[0]`,
    ///       bitwidth `bpw` in `_reserved[7]` where `0` means `4` for backward compatibility).
    pub fn for_exl3_bpw(hidden_size: usize, intermediate_size: usize, bpw: u32) -> Self {
        assert!((1..=8).contains(&bpw), "unsupported EXL3 bpw={bpw}");
        assert_eq!(hidden_size % 128, 0, "EXL3 hidden_size must be multiple of 128");
        assert_eq!(intermediate_size % 128, 0, "EXL3 intermediate_size must be multiple of 128");
        let proj_bytes = (hidden_size * intermediate_size * bpw as usize) / 8;
        let suh_h = align_up(hidden_size * 2, 64);
        let svh_i = align_up(intermediate_size * 2, 64);
        let scales_bytes = 3 * (suh_h + svh_i);

        let header_bytes = 64;
        let w13_weight_offset = align_up(header_bytes, 64); // gate.trellis
        let w13_scale_offset = align_up(w13_weight_offset + proj_bytes, 64); // up.trellis
        let w2_weight_offset = align_up(w13_scale_offset + proj_bytes, 64); // down.trellis
        let w2_scale_offset = align_up(w2_weight_offset + proj_bytes, 64); // fp16 suh/svh table
        let aligned_slab_bytes = align_up(w2_scale_offset + scales_bytes, SECTOR_ALIGN);

        Self {
            dtype: DType::EXL3_4BPW,
            header_bytes,
            w13_weight_offset,
            w13_weight_bytes: proj_bytes,
            w13_scale_offset,
            w13_scale_bytes: proj_bytes,
            w2_weight_offset,
            w2_weight_bytes: proj_bytes,
            w2_scale_offset,
            w2_scale_bytes: scales_bytes,
            aligned_slab_bytes,
        }
    }

    /// Packed EXL3 4bpw routed expert slab layout (convenience wrapper over `for_exl3_bpw(..., 4)`).
    pub fn for_exl3_4bpw(hidden_size: usize, intermediate_size: usize) -> Self {
        Self::for_exl3_bpw(hidden_size, intermediate_size, 4)
    }

    /// Exact 64-byte-aligned byte offsets (relative to slab base) for the 6 FP16 Hadamard scale
    /// vectors inside an EXL3 4bpw slab (`[gate.suh, gate.svh, up.suh, up.svh, down.suh, down.svh]`).
    pub fn exl3_scale_offsets(&self, hidden_size: usize, intermediate_size: usize) -> [usize; 6] {
        let suh_h = align_up(hidden_size * 2, 64);
        let svh_i = align_up(intermediate_size * 2, 64);
        let base = self.w2_scale_offset;
        let gate_suh = base;
        let gate_svh = gate_suh + suh_h;
        let up_suh = gate_svh + svh_i;
        let up_svh = up_suh + suh_h;
        let down_suh = up_svh + svh_i;
        let down_svh = down_suh + svh_i;
        [gate_suh, gate_svh, up_suh, up_svh, down_suh, down_svh]
    }
}

/// Byte offsets within `model-00001-of-00001.safetensors` for one `(layer, expert)` slice.
#[derive(Debug, Clone, Copy)]
pub struct SafetensorsExpertSlice {
    pub expert: ExpertId,
    pub dtype: DType,
    pub w13_weight_file_offset: u64,
    pub w13_weight_bytes: usize,
    pub w13_scale_file_offset: u64,
    pub w13_scale_bytes: usize,
    pub w13_amax_file_offset: Option<u64>,
    pub w13_outer_scale_file_offset: Option<u64>,
    pub w2_weight_file_offset: u64,
    pub w2_weight_bytes: usize,
    pub w2_scale_file_offset: u64,
    pub w2_scale_bytes: usize,
    pub w2_amax_file_offset: Option<u64>,
    pub w2_outer_scale_file_offset: Option<u64>,
}

/// Builds a complete index of all 3,072 routed experts from an Inkling-2-Mini safetensors header.
pub fn index_inkling2_experts(
    cfg: &Inkling2Config,
    hdr: &SafetensorsHeader,
) -> Result<Vec<SafetensorsExpertSlice>> {
    let data_base = 8u64 + hdr.header_len;
    let n_exp = cfg.n_routed_experts;
    let mut out = Vec::with_capacity(cfg.num_physical_layers * n_exp);

    for layer in 0..cfg.num_physical_layers {
        let dtype = if cfg.is_mxfp8_layer(layer) {
            DType::MXFP8
        } else {
            DType::NVFP4
        };
        let prefix = format!("model.llm.layers.{layer}.mlp.experts");
        let get = |suffix: &str| -> Result<(u64, usize)> {
            let key = format!("{prefix}.{suffix}");
            let e = hdr.tensors.get(&key).ok_or_else(|| {
                SmallTideError::InvalidModel(format!("missing tensor '{key}' in safetensors"))
            })?;
            let len = e.data_offsets[1]
                .checked_sub(e.data_offsets[0])
                .ok_or_else(|| SmallTideError::InvalidModel(format!("bad offsets for '{key}'")))?;
            Ok((data_base + e.data_offsets[0] as u64, len))
        };

        let (w13_w_off, w13_w_tot) = get("w13_weight")?;
        let (w13_s_off, w13_s_tot) = get("w13_weight_scale")?;
        let (w2_w_off, w2_w_tot) = get("w2_weight")?;
        let (w2_s_off, w2_s_tot) = get("w2_weight_scale")?;

        let w13_amax = get("w13_weight_amax").ok();
        let w13_outer = get("w13_weight_outer_scale_denominator").ok();
        let w2_amax = get("w2_weight_amax").ok();
        let w2_outer = get("w2_weight_outer_scale_denominator").ok();

        let w13_w_per = w13_w_tot / n_exp;
        let w13_s_per = w13_s_tot / n_exp;
        let w2_w_per = w2_w_tot / n_exp;
        let w2_s_per = w2_s_tot / n_exp;

        for e in 0..n_exp {
            let scalar_stride = |opt: Option<(u64, usize)>| -> Option<u64> {
                opt.map(|(base, tot)| {
                    if tot >= n_exp * 4 {
                        base + (e * (tot / n_exp)) as u64
                    } else {
                        base
                    }
                })
            };

            out.push(SafetensorsExpertSlice {
                expert: ExpertId {
                    layer: PhysicalLayerId(layer as u16),
                    expert: e as u16,
                },
                dtype,
                w13_weight_file_offset: w13_w_off + (e * w13_w_per) as u64,
                w13_weight_bytes: w13_w_per,
                w13_scale_file_offset: w13_s_off + (e * w13_s_per) as u64,
                w13_scale_bytes: w13_s_per,
                w13_amax_file_offset: scalar_stride(w13_amax),
                w13_outer_scale_file_offset: scalar_stride(w13_outer),
                w2_weight_file_offset: w2_w_off + (e * w2_w_per) as u64,
                w2_weight_bytes: w2_w_per,
                w2_scale_file_offset: w2_s_off + (e * w2_s_per) as u64,
                w2_scale_bytes: w2_s_per,
                w2_amax_file_offset: scalar_stride(w2_amax),
                w2_outer_scale_file_offset: scalar_stride(w2_outer),
            });
        }
    }

    Ok(out)
}

fn read_f32_at(file: &mut File, offset: u64) -> Result<f32> {
    let mut b = [0u8; 4];
    file.seek(SeekFrom::Start(offset))?;
    file.read_exact(&mut b)?;
    Ok(f32::from_le_bytes(b))
}

/// Reads one expert's scattered slices from `model-00001-of-00001.safetensors` and packs them
/// into a single contiguous 4 KB-aligned slab buffer ready for Tier 1 RAM, Tier 0 VRAM, or `.stide`.
pub fn pack_single_expert_from_safetensors(
    file: &mut File,
    slice: &SafetensorsExpertSlice,
    layout: &ExpertSlabLayout,
    dst: &mut [u8],
) -> Result<()> {
    if dst.len() < layout.aligned_slab_bytes {
        return Err(SmallTideError::InvalidModel(format!(
            "destination slab too small: {} < {}",
            dst.len(),
            layout.aligned_slab_bytes
        )));
    }
    dst[..layout.aligned_slab_bytes].fill(0);

    // ModelOpt NVFP4 scale format verified in hf_quant_config.json: "amax_denominator"
    // => outer_scale = amax / outer_scale_denominator
    let w13_outer_scale = match (slice.w13_amax_file_offset, slice.w13_outer_scale_file_offset) {
        (Some(a_off), Some(d_off)) => {
            let amax = read_f32_at(file, a_off)?;
            let denom = read_f32_at(file, d_off)?;
            if denom.abs() > 1e-12 { amax / denom } else { 1.0 }
        }
        _ => 1.0,
    };
    let w2_outer_scale = match (slice.w2_amax_file_offset, slice.w2_outer_scale_file_offset) {
        (Some(a_off), Some(d_off)) => {
            let amax = read_f32_at(file, a_off)?;
            let denom = read_f32_at(file, d_off)?;
            if denom.abs() > 1e-12 { amax / denom } else { 1.0 }
        }
        _ => 1.0,
    };

    let hdr = ExpertSlabHeader {
        w13_outer_scale,
        w2_outer_scale,
        w13_weight_offset: layout.w13_weight_offset as u32,
        w13_scale_offset: layout.w13_scale_offset as u32,
        w2_weight_offset: layout.w2_weight_offset as u32,
        w2_scale_offset: layout.w2_scale_offset as u32,
        dtype_tag: if slice.dtype == DType::NVFP4 { 0 } else { 1 },
        _reserved: [0; 9],
    };
    let hdr_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            (&hdr as *const ExpertSlabHeader) as *const u8,
            std::mem::size_of::<ExpertSlabHeader>(),
        )
    };
    dst[..64].copy_from_slice(hdr_bytes);

    let read_exact_at = |f: &mut File, off: u64, out: &mut [u8]| -> Result<()> {
        f.seek(SeekFrom::Start(off))?;
        f.read_exact(out)?;
        Ok(())
    };

    read_exact_at(
        file,
        slice.w13_weight_file_offset,
        &mut dst[layout.w13_weight_offset..layout.w13_weight_offset + slice.w13_weight_bytes],
    )?;
    read_exact_at(
        file,
        slice.w13_scale_file_offset,
        &mut dst[layout.w13_scale_offset..layout.w13_scale_offset + slice.w13_scale_bytes],
    )?;
    read_exact_at(
        file,
        slice.w2_weight_file_offset,
        &mut dst[layout.w2_weight_offset..layout.w2_weight_offset + slice.w2_weight_bytes],
    )?;
    read_exact_at(
        file,
        slice.w2_scale_file_offset,
        &mut dst[layout.w2_scale_offset..layout.w2_scale_offset + slice.w2_scale_bytes],
    )?;

    Ok(())
}

pub const STIDE_MAGIC: &[u8; 8] = b"STIDE001";

/// 4 KB-aligned on-disk `.stide` expert pack for 1-op Stage 2 NVMe `NO_BUFFERING` reads.
pub struct StidePackReader {
    direct: DirectFile,
    offsets: Vec<u64>,
    lengths: Vec<usize>,
    n_routed_experts: usize,
}

impl StidePackReader {
    /// One-time repacker: converts Inkling-2-Mini's stacked safetensors into a 4 KB-aligned `.stide` file.
    pub fn build_from_safetensors(
        cfg: &Inkling2Config,
        safetensors_path: &Path,
        out_path: &Path,
    ) -> Result<()> {
        let hdr = crate::safetensors::inspect_safetensors_header(safetensors_path)?;
        let slices = index_inkling2_experts(cfg, &hdr)?;
        let nvfp4_layout = ExpertSlabLayout::for_inkling2(cfg, DType::NVFP4);
        let mxfp8_layout = ExpertSlabLayout::for_inkling2(cfg, DType::MXFP8);

        let mut src = File::open(safetensors_path)?;
        let mut dst = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(out_path)?;

        // File header (4 KB aligned): magic (8) + count (u32) + n_experts_per_layer (u32)
        // + table of (offset: u64, len: u64) per expert, padded to 4 KB.
        let count = slices.len();
        let toc_bytes = align_up(16 + count * 16, SECTOR_ALIGN);
        let mut toc = vec![0u8; toc_bytes];
        toc[0..8].copy_from_slice(STIDE_MAGIC);
        toc[8..12].copy_from_slice(&(count as u32).to_le_bytes());
        toc[12..16].copy_from_slice(&(cfg.n_routed_experts as u32).to_le_bytes());

        let mut cursor = toc_bytes as u64;
        for (i, s) in slices.iter().enumerate() {
            let layout = if s.dtype == DType::NVFP4 { &nvfp4_layout } else { &mxfp8_layout };
            let entry_off = 16 + i * 16;
            toc[entry_off..entry_off + 8].copy_from_slice(&cursor.to_le_bytes());
            toc[entry_off + 8..entry_off + 16]
                .copy_from_slice(&(layout.aligned_slab_bytes as u64).to_le_bytes());
            cursor += layout.aligned_slab_bytes as u64;
        }
        dst.write_all(&toc)?;

        let max_slab = nvfp4_layout.aligned_slab_bytes.max(mxfp8_layout.aligned_slab_bytes);
        let mut scratch = vec![0u8; max_slab];
        for s in &slices {
            let layout = if s.dtype == DType::NVFP4 { &nvfp4_layout } else { &mxfp8_layout };
            pack_single_expert_from_safetensors(
                &mut src,
                s,
                layout,
                &mut scratch[..layout.aligned_slab_bytes],
            )?;
            dst.write_all(&scratch[..layout.aligned_slab_bytes])?;
        }
        dst.sync_all()?;
        Ok(())
    }

    pub fn open(path: &Path) -> Result<Self> {
        let mut f = File::open(path)?;
        let mut head = [0u8; 16];
        f.read_exact(&mut head)?;
        if &head[0..8] != STIDE_MAGIC {
            return Err(SmallTideError::InvalidModel("invalid .stide magic".into()));
        }
        let count = u32::from_le_bytes(head[8..12].try_into().unwrap()) as usize;
        let n_routed_experts = u32::from_le_bytes(head[12..16].try_into().unwrap()) as usize;
        let mut toc = vec![0u8; count * 16];
        f.read_exact(&mut toc)?;
        drop(f);

        let mut offsets = Vec::with_capacity(count);
        let mut lengths = Vec::with_capacity(count);
        for i in 0..count {
            let off = u64::from_le_bytes(toc[i * 16..i * 16 + 8].try_into().unwrap());
            let len = u64::from_le_bytes(toc[i * 16 + 8..i * 16 + 16].try_into().unwrap()) as usize;
            offsets.push(off);
            lengths.push(len);
        }

        let direct = DirectFile::open_read(path)?;
        Ok(Self {
            direct,
            offsets,
            lengths,
            n_routed_experts,
        })
    }

    /// Reads an entire 4 KB-aligned expert slab directly from NVMe bypassing Windows OS file cache.
    pub fn read_expert_direct(&self, id: ExpertId, dst: &mut AlignedBuffer) -> Result<usize> {
        let idx = (id.layer.0 as usize) * self.n_routed_experts + (id.expert as usize);
        let off = self.offsets[idx];
        let len = self.lengths[idx];
        self.direct.read_aligned_at(off, dst, len)
    }

    /// Number of packed expert slabs in this `.stide` file.
    pub fn num_experts(&self) -> usize {
        self.offsets.len()
    }

    /// Exact 4 KB-aligned byte length of expert `id` in this `.stide` file.
    #[inline]
    pub fn expert_len(&self, id: ExpertId) -> usize {
        let idx = (id.layer.0 as usize) * self.n_routed_experts + (id.expert as usize);
        self.lengths[idx]
    }

    /// Exact 4 KB-aligned byte length by flat index `gidx = moe_layer * n_routed_experts + exp`.
    #[inline]
    pub fn expert_len_by_idx(&self, gidx: usize) -> usize {
        self.lengths[gidx]
    }

    /// Maximum aligned slab length across all experts in this `.stide` file.
    pub fn max_expert_len(&self) -> usize {
        self.lengths.iter().copied().max().unwrap_or(0)
    }

    /// Returns true if all experts share the same slab length (uniform quantization).
    pub fn is_uniform_slab_len(&self) -> bool {
        match self.lengths.first() {
            Some(&first) => self.lengths.iter().all(|&l| l == first),
            None => true,
        }
    }

    /// Infers per-expert EXL3 bitwidth (`1..=8`) from slab lengths for a `(hidden_size, intermediate_size)` model.
    pub fn infer_exl3_bpw_map(&self, hidden_size: usize, intermediate_size: usize) -> Vec<u8> {
        let mut size_to_bpw = [0usize; 9];
        for bpw in 1u32..=8 {
            size_to_bpw[bpw as usize] =
                ExpertSlabLayout::for_exl3_bpw(hidden_size, intermediate_size, bpw).aligned_slab_bytes;
        }
        self.lengths
            .iter()
            .map(|&len| {
                (1usize..=8)
                    .find(|&b| size_to_bpw[b] == len)
                    .unwrap_or(4) as u8
            })
            .collect()
    }

    /// One-time repacker for multi-shard EXL3 4bpw MoE models (e.g. `Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold`).
    ///
    /// Reads `model.safetensors.index.json` in `model_dir` and packs layers
    /// `first_moe_layer .. first_moe_layer + num_moe_layers` (each with `n_routed_experts` experts)
    /// into a single 4 KB-aligned `.stide` file ordered by `(moe_layer_idx * n_routed_experts + expert_id)`.
    /// Also supports an optional `mtp_layer` (e.g. `Some(45)` appended as the final layer index).
    #[allow(clippy::too_many_arguments)]
    pub fn build_glm5_exl3_from_dir(
        model_dir: &Path,
        out_path: &Path,
        tensor_prefix: &str, // e.g. "model.language_model.layers"
        layer_ids: &[usize],
        n_routed_experts: usize,
        hidden_size: usize,
        intermediate_size: usize,
    ) -> Result<()> {
        let index_path = model_dir.join("model.safetensors.index.json");
        let index_bytes = std::fs::read(&index_path)?;
        let index_val: serde_json::Value = serde_json::from_slice(&index_bytes)
            .map_err(|e| SmallTideError::InvalidModel(format!("invalid index.json: {e}")))?;
        let weight_map = index_val
            .get("weight_map")
            .and_then(|v| v.as_object())
            .ok_or_else(|| SmallTideError::InvalidModel("missing weight_map in index.json".into()))?;

        let count = layer_ids.len() * n_routed_experts;
        let max_layout = ExpertSlabLayout::for_exl3_bpw(hidden_size, intermediate_size, 8);

        let mut dst = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(out_path)?;

        let toc_bytes = align_up(16 + count * 16, SECTOR_ALIGN);
        let mut toc = vec![0u8; toc_bytes];
        toc[0..8].copy_from_slice(STIDE_MAGIC);
        toc[8..12].copy_from_slice(&(count as u32).to_le_bytes());
        toc[12..16].copy_from_slice(&(n_routed_experts as u32).to_le_bytes());
        // Write placeholder TOC; filled with exact variable-bpw (offset, len) once all slabs are written!
        dst.write_all(&toc)?;

        // Small LRU-like cache of open shard files + parsed headers (cap 8 open files on Windows).
        struct OpenShard {
            file: File,
            hdr: SafetensorsHeader,
        }
        fn get_shard<'a>(
            shards: &'a mut HashMap<String, OpenShard>,
            model_dir: &Path,
            name: &str,
        ) -> Result<&'a mut OpenShard> {
            if !shards.contains_key(name) {
                if shards.len() >= 8 {
                    shards.clear();
                }
                let p = model_dir.join(name);
                let hdr = inspect_safetensors_header(&p)?;
                let file = File::open(&p)?;
                shards.insert(name.to_string(), OpenShard { file, hdr });
            }
            Ok(shards.get_mut(name).unwrap())
        }
        let mut shards: HashMap<String, OpenShard> = HashMap::new();

        let mut scratch = vec![0u8; max_layout.aligned_slab_bytes];
        let t_pack = std::time::Instant::now();
        let mut packed_slabs = 0usize;
        let mut cursor = toc_bytes as u64;
        let mut total_written_bytes = 0u64;
        let mut bpw_hist = [0usize; 9];

        for (li, &layer) in layer_ids.iter().enumerate() {
            for exp in 0..n_routed_experts {
                let eprefix = format!("{tensor_prefix}.{layer}.mlp.experts.{exp}");

                // Auto-detect expert bitwidth from gate_proj.trellis byte length!
                let gate_key = format!("{eprefix}.gate_proj.trellis");
                let gate_shard_name = weight_map
                    .get(&gate_key)
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| {
                        SmallTideError::InvalidModel(format!("missing key '{gate_key}' in index.json"))
                    })?;
                let gate_len = {
                    let shard = get_shard(&mut shards, model_dir, gate_shard_name)?;
                    let entry = shard.hdr.tensors.get(&gate_key).ok_or_else(|| {
                        SmallTideError::InvalidModel(format!(
                            "missing tensor '{gate_key}' in shard '{gate_shard_name}'"
                        ))
                    })?;
                    entry.data_offsets[1] - entry.data_offsets[0]
                };
                let bpw_usize = (gate_len * 8) / (hidden_size * intermediate_size);
                if !(1..=8).contains(&bpw_usize)
                    || (hidden_size * intermediate_size * bpw_usize) / 8 != gate_len
                {
                    return Err(SmallTideError::InvalidModel(format!(
                        "unsupported EXL3 trellis size {gate_len} bytes for '{gate_key}' (H={hidden_size}, I={intermediate_size})"
                    )));
                }
                let bpw = bpw_usize as u32;
                bpw_hist[bpw_usize] += 1;
                let layout = ExpertSlabLayout::for_exl3_bpw(hidden_size, intermediate_size, bpw);

                let read_tensor = |suffix: &str, out: &mut [u8]| -> Result<()> {
                    let key = format!("{eprefix}.{suffix}");
                    let shard_name = weight_map
                        .get(&key)
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| {
                            SmallTideError::InvalidModel(format!("missing key '{key}' in index.json"))
                        })?;
                    let shard = get_shard(&mut shards, model_dir, shard_name)?;
                    let entry = shard.hdr.tensors.get(&key).ok_or_else(|| {
                        SmallTideError::InvalidModel(format!(
                            "missing tensor '{key}' in shard '{shard_name}'"
                        ))
                    })?;
                    let len = entry.data_offsets[1] - entry.data_offsets[0];
                    if len != out.len() {
                        return Err(SmallTideError::InvalidModel(format!(
                            "tensor '{key}' byte length mismatch: file={len} expected={}",
                            out.len()
                        )));
                    }
                    let off = 8u64 + shard.hdr.header_len + entry.data_offsets[0] as u64;
                    shard.file.seek(SeekFrom::Start(off))?;
                    shard.file.read_exact(out)?;
                    Ok(())
                };

                // Detect codebook from optional marker key (.mcg -> 1, .mul1 -> 2, else 0)
                let cb: u32 = if weight_map.contains_key(&format!("{eprefix}.gate_proj.mcg")) {
                    1
                } else if weight_map.contains_key(&format!("{eprefix}.gate_proj.mul1")) {
                    2
                } else {
                    0
                };

                pack_exl3_expert_slab_with_reader_bpw(
                    &layout,
                    hidden_size,
                    intermediate_size,
                    cb,
                    bpw,
                    read_tensor,
                    &mut scratch[..layout.aligned_slab_bytes],
                )?;

                let entry_off = 16 + packed_slabs * 16;
                toc[entry_off..entry_off + 8].copy_from_slice(&cursor.to_le_bytes());
                toc[entry_off + 8..entry_off + 16]
                    .copy_from_slice(&(layout.aligned_slab_bytes as u64).to_le_bytes());
                cursor += layout.aligned_slab_bytes as u64;
                total_written_bytes += layout.aligned_slab_bytes as u64;

                dst.write_all(&scratch[..layout.aligned_slab_bytes])?;
                packed_slabs += 1;
            }
            let elapsed = t_pack.elapsed().as_secs_f64().max(1e-6);
            let done_gib = total_written_bytes as f64 / (1u64 << 30) as f64;
            let mbps = total_written_bytes as f64 / elapsed / 1e6;
            eprintln!(
                "[pack-glm5] layer {}/{} (L{}) | {:.1} GiB written ({:.0} MB/s)",
                li + 1,
                layer_ids.len(),
                layer,
                done_gib,
                mbps
            );
        }
        // Rewrite finalized TOC at offset 0
        dst.seek(SeekFrom::Start(0))?;
        dst.write_all(&toc)?;
        dst.sync_all()?;
        let hist_str: Vec<String> = (1..=8)
            .filter(|&b| bpw_hist[b] > 0)
            .map(|b| format!("{b}bpw={}", bpw_hist[b]))
            .collect();
        eprintln!(
            "[pack-glm5] DONE: {} slabs, {:.2} GiB total | bitwidths: {}",
            packed_slabs,
            total_written_bytes as f64 / (1u64 << 30) as f64,
            hist_str.join(", ")
        );
        Ok(())
    }
}

/// Helper that packs one EXL3 `bpw`-bit (`bpw in 1..=8`) expert slab (`dtype_tag = 2`)
/// using any tensor reader callback. Stores `bpw` in `ExpertSlabHeader._reserved[7]`.
pub fn pack_exl3_expert_slab_with_reader_bpw<F>(
    layout: &ExpertSlabLayout,
    hidden_size: usize,
    intermediate_size: usize,
    codebook_id: u32,
    bpw: u32,
    mut read_tensor: F,
    dst: &mut [u8],
) -> Result<()>
where
    F: FnMut(&str, &mut [u8]) -> Result<()>,
{
    if dst.len() < layout.aligned_slab_bytes {
        return Err(SmallTideError::InvalidModel(format!(
            "destination EXL3 slab too small: {} < {}",
            dst.len(),
            layout.aligned_slab_bytes
        )));
    }
    dst[..layout.aligned_slab_bytes].fill(0);

    let scale_offs = layout.exl3_scale_offsets(hidden_size, intermediate_size);
    let mut reserved = [0u32; 9];
    reserved[0] = codebook_id;
    for i in 0..6 {
        reserved[1 + i] = scale_offs[i] as u32;
    }
    reserved[7] = bpw;

    let hdr = ExpertSlabHeader {
        w13_outer_scale: 1.0,
        w2_outer_scale: 1.0,
        w13_weight_offset: layout.w13_weight_offset as u32,
        w13_scale_offset: layout.w13_scale_offset as u32,
        w2_weight_offset: layout.w2_weight_offset as u32,
        w2_scale_offset: layout.w2_scale_offset as u32,
        dtype_tag: 2, // EXL3
        _reserved: reserved,
    };
    let hdr_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            (&hdr as *const ExpertSlabHeader) as *const u8,
            std::mem::size_of::<ExpertSlabHeader>(),
        )
    };
    dst[..64].copy_from_slice(hdr_bytes);

    let proj_bytes = layout.w13_weight_bytes;
    read_tensor(
        "gate_proj.trellis",
        &mut dst[layout.w13_weight_offset..layout.w13_weight_offset + proj_bytes],
    )?;
    read_tensor(
        "up_proj.trellis",
        &mut dst[layout.w13_scale_offset..layout.w13_scale_offset + proj_bytes],
    )?;
    read_tensor(
        "down_proj.trellis",
        &mut dst[layout.w2_weight_offset..layout.w2_weight_offset + proj_bytes],
    )?;

    let h_bytes = hidden_size * 2;
    let i_bytes = intermediate_size * 2;
    read_tensor("gate_proj.suh", &mut dst[scale_offs[0]..scale_offs[0] + h_bytes])?;
    read_tensor("gate_proj.svh", &mut dst[scale_offs[1]..scale_offs[1] + i_bytes])?;
    read_tensor("up_proj.suh", &mut dst[scale_offs[2]..scale_offs[2] + h_bytes])?;
    read_tensor("up_proj.svh", &mut dst[scale_offs[3]..scale_offs[3] + i_bytes])?;
    read_tensor("down_proj.suh", &mut dst[scale_offs[4]..scale_offs[4] + i_bytes])?;
    read_tensor("down_proj.svh", &mut dst[scale_offs[5]..scale_offs[5] + h_bytes])?;

    Ok(())
}

/// Helper that packs one EXL3 4bpw expert slab (`dtype_tag = 2`) using any tensor reader callback.
pub fn pack_exl3_expert_slab_with_reader<F>(
    layout: &ExpertSlabLayout,
    hidden_size: usize,
    intermediate_size: usize,
    codebook_id: u32,
    read_tensor: F,
    dst: &mut [u8],
) -> Result<()>
where
    F: FnMut(&str, &mut [u8]) -> Result<()>,
{
    let bpw = ((layout.w13_weight_bytes * 8) / (hidden_size * intermediate_size).max(1)) as u32;
    pack_exl3_expert_slab_with_reader_bpw(
        layout,
        hidden_size,
        intermediate_size,
        codebook_id,
        if (1..=8).contains(&bpw) { bpw } else { 4 },
        read_tensor,
        dst,
    )
}

/// Packs a single EXL3 4bpw routed expert whose tensors all reside in `shard_path`
/// (e.g. `layers.3.mlp.experts.0` in `model-00003-of-00083.safetensors`).
pub fn pack_single_exl3_expert_from_shard(
    shard_path: &Path,
    expert_prefix: &str, // e.g. "model.language_model.layers.3.mlp.experts.0"
    hidden_size: usize,
    intermediate_size: usize,
) -> Result<(ExpertSlabLayout, Vec<u8>)> {
    let hdr = inspect_safetensors_header(shard_path)?;
    let mut file = File::open(shard_path)?;
    let layout = ExpertSlabLayout::for_exl3_4bpw(hidden_size, intermediate_size);
    let cb: u32 = if hdr.tensors.contains_key(&format!("{expert_prefix}.gate_proj.mcg")) {
        1
    } else if hdr.tensors.contains_key(&format!("{expert_prefix}.gate_proj.mul1")) {
        2
    } else {
        0
    };
    let mut slab = vec![0u8; layout.aligned_slab_bytes];
    pack_exl3_expert_slab_with_reader(
        &layout,
        hidden_size,
        intermediate_size,
        cb,
        |suffix, out| {
            let key = format!("{expert_prefix}.{suffix}");
            let entry = hdr.tensors.get(&key).ok_or_else(|| {
                SmallTideError::InvalidModel(format!("missing tensor '{key}' in shard"))
            })?;
            let len = entry.data_offsets[1] - entry.data_offsets[0];
            if len != out.len() {
                return Err(SmallTideError::InvalidModel(format!(
                    "tensor '{key}' byte length mismatch: file={len} expected={}",
                    out.len()
                )));
            }
            let off = 8u64 + hdr.header_len + entry.data_offsets[0] as u64;
            file.seek(SeekFrom::Start(off))?;
            file.read_exact(out)?;
            Ok(())
        },
        &mut slab,
    )?;
    Ok((layout, slab))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_inkling2_slab_layouts_4kb_aligned() {
        let cfg = Inkling2Config::default();
        let nvfp4 = ExpertSlabLayout::for_inkling2(&cfg, DType::NVFP4);
        let mxfp8 = ExpertSlabLayout::for_inkling2(&cfg, DType::MXFP8);

        assert_eq!(nvfp4.aligned_slab_bytes % SECTOR_ALIGN, 0);
        assert_eq!(mxfp8.aligned_slab_bytes % SECTOR_ALIGN, 0);
        // NVFP4 payload ~4,478,976 B -> aligned slab = 4,481,024 B (~4.273 MiB)
        assert!(nvfp4.aligned_slab_bytes >= 4_478_976 && nvfp4.aligned_slab_bytes < 4_490_000);
        // MXFP8 payload ~8,211,456 B ([N, K/32] scales) -> aligned slab = 8,212,480 B (~7.832 MiB)
        assert!(mxfp8.aligned_slab_bytes >= 8_211_456 && mxfp8.aligned_slab_bytes < 8_225_000);
    }

    #[test]
    fn test_qwen4_fp8_b128_slab_layout_4kb_aligned() {
        let fp8 = ExpertSlabLayout::for_fp8_b128(2048, 512);
        assert_eq!(fp8.dtype, DType::FP8B128);
        assert_eq!(fp8.w13_weight_bytes, 1024 * 2048);
        assert_eq!(fp8.w13_scale_bytes, 1024 * (2048 / 128) * 4);
        assert_eq!(fp8.w2_weight_bytes, 2048 * 512);
        assert_eq!(fp8.w2_scale_bytes, 2048 * (512 / 128) * 4);
        assert_eq!(fp8.aligned_slab_bytes % SECTOR_ALIGN, 0);
        assert_eq!(fp8.aligned_slab_bytes, 3_248_128);
    }

    #[test]
    fn test_transpose_mxfp4_w2_neuron_major_bit_exact() {
        let hidden = 768usize;
        let inter = 4096usize;
        let layout = ExpertSlabLayout::for_mxfp4_two_mat(hidden, inter);
        assert_eq!(layout.aligned_slab_bytes, 3_346_432);

        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u8 = || -> u8 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 32) ^ (rng >> 56)) as u8
        };
        let w2_orig: Vec<u8> = (0..layout.w2_weight_bytes).map(|_| next_u8()).collect();
        let s2_orig: Vec<u8> = (0..layout.w2_scale_bytes).map(|_| next_u8()).collect();
        let mut w2_dst = vec![0u8; layout.w2_weight_bytes];
        let mut s2_dst = vec![0u8; layout.w2_scale_bytes];

        transpose_mxfp4_w2_neuron_major(&w2_orig, &s2_orig, hidden, inter, &mut w2_dst, &mut s2_dst);

        for k in 0..inter {
            for p in 0..(hidden / 2) {
                let n0 = 2 * p;
                let n1 = 2 * p + 1;
                let nib0 = (w2_orig[n0 * (inter / 2) + (k >> 1)] >> ((k & 1) * 4)) & 0x0F;
                let nib1 = (w2_orig[n1 * (inter / 2) + (k >> 1)] >> ((k & 1) * 4)) & 0x0F;
                assert_eq!(w2_dst[k * (hidden / 2) + p], nib0 | (nib1 << 4));
            }
        }
        for g in 0..(inter / 32) {
            for n in 0..hidden {
                assert_eq!(s2_dst[g * hidden + n], s2_orig[n * (inter / 32) + g]);
            }
        }
    }
}
