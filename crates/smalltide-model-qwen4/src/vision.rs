//! Offloaded Qwen4-35B-A3B Vision Tower (`Qwen3-VL` / `qwen4_moe_vision` 27-layer BF16 ViT).
//!
//! Zero VRAM at rest: all 333 BF16 weights (`851.8 MiB` in `model-00006-of-00011.safetensors`)
//! stay offloaded out of VRAM (streamed through double-buffered pinned staging buffers from Host RAM
//! / OS page cache into one reused `~43 MiB` device weight buffer, one layer at a time). All
//! transient device buffers, pinned buffers, and events are freed before `encode` returns, so the
//! text engine's KV pool and TideLM expert pool are never touched.
//!
//! Architecture (`Qwen4-35B-A3B` `vision_config`):
//! - Patch embed: `Conv3d(3 -> 1152, k=(2,16,16))` (`PATCH_K = 1536`, `depth = 27`, `D = 1152`,
//!   `heads = 16`, `hd = 72`, `inter = 4304`, `spatial_merge_size = 2`, `out = 2048`, no deepstack).
//! - Position embed: `48 x 48` learned 2D table, bilinearly interpolated with `align_corners = true`
//!   (`linspace(0, 47, gh/gw)`) in token-major `(tok_r, tok_c, in_r, in_c)` order.
//! - 2D NeoX half-split RoPE (`theta = 10000`, `half = 36`: 18 row freqs + 18 col freqs).
//! - 27 blocks: `LayerNorm(1e-6)` -> `qkv [3456, 1152]` + bias -> NeoX 2D RoPE -> full attention
//!   (`hd = 72`) -> `proj [1152, 1152]` + bias + residual -> `LayerNorm(1e-6)` -> `fc1 [4304, 1152]`
//!   + bias + `gelu_pytorch_tanh` -> `fc2 [1152, 4304]` + bias + residual.
//! - Merger: pre-shuffle `LayerNorm(1e-6)` on `[n, 1152]` -> reshape `[t, 4608]` ->
//!   `fc1 [4608, 4608]` + bias + `gelu_erf` -> `fc2 [2048, 4608]` + bias.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use smalltide_core::{ComputeBackend, DeviceBuf, Event, PinnedBuf, Result, SmallTideError, Stream};
use smalltide_io::safetensors::inspect_safetensors_header;

pub const QWEN4_VISION_START: u32 = 248053;
pub const QWEN4_VISION_END: u32 = 248054;
pub const QWEN4_IMAGE_PAD: u32 = 248056;
pub const QWEN4_VIDEO_PAD: u32 = 248057;

const D: usize = 1152;
const HEADS: usize = 16;
const HD: usize = 72;
const HALF_HD: usize = HD / 2; // 36
const INTER: usize = 4304;
const DEPTH: usize = 27;
/// `3 * 2 * 16 * 16` = 1536 (already a multiple of 32 for BF16 Tensor Core GEMM).
pub const PATCH_K: usize = 1536;
/// 2 x 2 patches per merged LM image token.
pub const PER_TOKEN: usize = 4;
const MERGE_IN: usize = PER_TOKEN * D; // 4608
const SIDE: usize = 48; // 48 * 48 = 2304
const EPS: f32 = 1e-6;
const THETA: f32 = 10000.0;
const MLP_ROWS: usize = 1024;
const PREFIX: &str = "model.visual.";

fn err(m: String) -> SmallTideError {
    SmallTideError::InvalidModel(m)
}

#[inline]
fn bf(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

#[inline]
fn to_bf(f: f32) -> u16 {
    let b = f.to_bits();
    if f.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// Bilinear interpolation taps for `Qwen3-VL` `fast_pos_embed_interpolate` (`align_corners = True`):
/// `linspace(0, SIDE - 1, size)`.
fn linspace_taps(i: usize, size: usize) -> ([usize; 2], [f32; 2]) {
    let src = if size <= 1 {
        0.0f32
    } else {
        (i as f32) * ((SIDE - 1) as f32) / ((size - 1) as f32)
    };
    let fl = (src.floor() as usize).min(SIDE - 1);
    let cl = (fl + 1).min(SIDE - 1);
    let d = (src - fl as f32).clamp(0.0, 1.0);
    ([fl, cl], [1.0 - d, d])
}

/// A single image's placement in a sequence (for 3D interleaved M-RoPE).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Qwen4ImageSpan {
    /// Start token index in the sequence (first `<|image_pad|>` token).
    pub start: usize,
    /// Merged token grid height (`nh / 32`).
    pub rows: usize,
    /// Merged token grid width (`nw / 32`).
    pub cols: usize,
}

impl Qwen4ImageSpan {
    #[inline]
    pub fn tokens(&self) -> usize {
        self.rows * self.cols
    }
    #[inline]
    pub fn end(&self) -> usize {
        self.start + self.tokens()
    }
}

/// Computes `(pos_thw [rows * 3], final_rope_delta)` for a chunk `[pos0 .. pos0 + rows)` given
/// sorted, non-overlapping `spans` of images in the sequence.
///
/// Exact Qwen3-VL / Qwen4-VL 3D M-RoPE rule:
/// - Before any image: text token `p` has `(p, p, p)`.
/// - Inside an image starting at logical rope pos `p0` with merged grid `(R, C)`:
///   token `k = r * C + c` has `(t = p0, h = p0 + r, w = p0 + c)`.
///   After the image (`R * C` tokens), logical rope pos advances by `max(R, C)` (not `R * C`!),
///   shifting subsequent tokens by `delta = max(R, C) - R * C` (<= 0).
pub fn build_mrope_chunk(
    spans: &[Qwen4ImageSpan],
    pos0: usize,
    rows: usize,
) -> (Vec<u32>, i32) {
    let mut out = Vec::with_capacity(rows * 3);
    // Track cumulative delta = (logical_rope_pos - seq_pos) before each image span.
    let mut cum_delta_at_end = 0i32;
    let mut span_starts: Vec<(usize, usize, usize, usize, i32)> = Vec::with_capacity(spans.len());
    for sp in spans {
        let len = sp.tokens();
        let max_dim = sp.rows.max(sp.cols);
        let p0_rope = (sp.start as i32 + cum_delta_at_end).max(0) as usize;
        span_starts.push((sp.start, sp.end(), sp.cols, p0_rope, cum_delta_at_end));
        cum_delta_at_end += max_dim as i32 - len as i32;
    }

    let mut si = 0usize;
    let mut running_delta = 0i32;
    for r in 0..rows {
        let seq_pos = pos0 + r;
        while si < span_starts.len() && seq_pos >= span_starts[si].1 {
            let sp = &spans[si];
            running_delta += sp.rows.max(sp.cols) as i32 - sp.tokens() as i32;
            si += 1;
        }
        if si < span_starts.len() && seq_pos >= span_starts[si].0 && seq_pos < span_starts[si].1 {
            let (st, _, cols, p0_rope, _) = span_starts[si];
            let k = seq_pos - st;
            let gr = k / cols;
            let gc = k % cols;
            out.push(p0_rope as u32);
            out.push((p0_rope + gr) as u32);
            out.push((p0_rope + gc) as u32);
        } else {
            let p = (seq_pos as i32 + running_delta).max(0) as u32;
            out.push(p);
            out.push(p);
            out.push(p);
        }
    }
    // Recompute rope_delta valid at seq_pos == pos0 + rows.
    let end_pos = pos0 + rows;
    let mut end_delta = 0i32;
    for sp in spans {
        if sp.end() <= end_pos {
            end_delta += sp.rows.max(sp.cols) as i32 - sp.tokens() as i32;
        }
    }
    (out, end_delta)
}

/// Statistics for one image encode.
#[derive(Debug, Clone, Copy, Default)]
pub struct Qwen4VisionEncodeStats {
    pub tokens: usize,
    pub ms: f64,
    pub device_bytes: usize,
}

struct Bundle {
    names: Vec<(String, usize, usize)>,
    bytes: usize,
}

fn bundle(pieces: &[(String, usize)]) -> Bundle {
    let mut off = 0usize;
    let mut names = Vec::with_capacity(pieces.len());
    for (n, b) in pieces {
        names.push((n.clone(), off, *b));
        off += b.div_ceil(256) * 256;
    }
    Bundle { names, bytes: off }
}

fn block_pieces(i: usize) -> Vec<(String, usize)> {
    let p = format!("blocks.{i}.");
    vec![
        (format!("{p}norm1.weight"), 2 * D),
        (format!("{p}norm1.bias"), 2 * D),
        (format!("{p}attn.qkv.weight"), 2 * 3 * D * D),
        (format!("{p}attn.qkv.bias"), 2 * 3 * D),
        (format!("{p}attn.proj.weight"), 2 * D * D),
        (format!("{p}attn.proj.bias"), 2 * D),
        (format!("{p}norm2.weight"), 2 * D),
        (format!("{p}norm2.bias"), 2 * D),
        (format!("{p}mlp.linear_fc1.weight"), 2 * INTER * D),
        (format!("{p}mlp.linear_fc1.bias"), 2 * INTER),
        (format!("{p}mlp.linear_fc2.weight"), 2 * D * INTER),
        (format!("{p}mlp.linear_fc2.bias"), 2 * D),
    ]
}

/// RAM/file-offloaded Qwen4 Vision Tower (0 bytes VRAM at rest).
pub struct Qwen4VisionTower {
    /// Shard files referenced by `model.visual.*`.
    shards: Vec<PathBuf>,
    /// Optional Host-RAM copy of each shard (when `SMALLTIDE_VISION_RAM_CACHE=1`).
    ram_shards: Option<Vec<Vec<u8>>>,
    /// Tensor name (without `model.visual.`) -> `(shard_idx, file_offset, byte_len)`.
    at: BTreeMap<String, (usize, u64, usize)>,
    /// Output hidden width (matches `text_config.hidden_size = 2048`).
    pub out: usize,
}

impl Qwen4VisionTower {
    /// Opens the vision tower from a Qwen4 model directory (reads only safetensors headers;
    /// optionally pins the `~852 MiB` shard into Host RAM if `SMALLTIDE_VISION_RAM_CACHE=1`).
    pub fn open(model_dir: &Path, text_hidden: usize) -> Result<Self> {
        let index_path = model_dir.join("model.safetensors.index.json");
        let shard_files: Vec<PathBuf> = if index_path.is_file() {
            let txt = std::fs::read_to_string(&index_path)?;
            let v: serde_json::Value = serde_json::from_str(&txt)
                .map_err(|e| err(format!("parse index.json: {e}")))?;
            let wm = v
                .get("weight_map")
                .and_then(|w| w.as_object())
                .ok_or_else(|| err("index.json missing weight_map".into()))?;
            let mut uniq = BTreeMap::<String, ()>::new();
            for (k, f) in wm {
                if k.starts_with(PREFIX) {
                    if let Some(fname) = f.as_str() {
                        uniq.insert(fname.to_string(), ());
                    }
                }
            }
            if uniq.is_empty() {
                return Err(err("no model.visual.* tensors found in index.json".into()));
            }
            uniq.into_keys().map(|f| model_dir.join(f)).collect()
        } else {
            let single = model_dir.join("model.safetensors");
            if !single.is_file() {
                return Err(err("missing model.safetensors.index.json and model.safetensors".into()));
            }
            vec![single]
        };

        let mut at = BTreeMap::new();
        for (si, path) in shard_files.iter().enumerate() {
            let hdr = inspect_safetensors_header(path)?;
            let base = 8 + hdr.header_len;
            for (name, e) in &hdr.tensors {
                if let Some(short) = name.strip_prefix(PREFIX) {
                    if e.dtype != "BF16" {
                        return Err(err(format!("{name}: {} (BF16 expected)", e.dtype)));
                    }
                    at.insert(
                        short.to_string(),
                        (si, base + e.data_offsets[0] as u64, e.data_offsets[1] - e.data_offsets[0]),
                    );
                }
            }
        }

        let mut want: Vec<(String, usize)> = vec![
            ("patch_embed.proj.weight".into(), 2 * D * PATCH_K),
            ("patch_embed.proj.bias".into(), 2 * D),
            ("pos_embed.weight".into(), 2 * SIDE * SIDE * D),
            ("merger.norm.weight".into(), 2 * D),
            ("merger.norm.bias".into(), 2 * D),
            ("merger.linear_fc1.weight".into(), 2 * MERGE_IN * MERGE_IN),
            ("merger.linear_fc1.bias".into(), 2 * MERGE_IN),
            ("merger.linear_fc2.weight".into(), 2 * text_hidden * MERGE_IN),
            ("merger.linear_fc2.bias".into(), 2 * text_hidden),
        ];
        for i in 0..DEPTH {
            want.extend(block_pieces(i));
        }
        for (n, b) in &want {
            match at.get(n) {
                Some(&(_, _, len)) if len == *b => {}
                Some(&(_, _, len)) => return Err(err(format!("{PREFIX}{n}: {len} bytes ({b} expected)"))),
                None => return Err(err(format!("{PREFIX}{n}: missing from checkpoint"))),
            }
        }

        let ram_cache = std::env::var("SMALLTIDE_VISION_RAM_CACHE")
            .map(|v| matches!(v.trim(), "1" | "true" | "yes"))
            .unwrap_or(false);
        let ram_shards = if ram_cache {
            let mut bufs = Vec::with_capacity(shard_files.len());
            for p in &shard_files {
                bufs.push(std::fs::read(p)?);
            }
            Some(bufs)
        } else {
            None
        };

        Ok(Self {
            shards: shard_files,
            ram_shards,
            at,
            out: text_hidden,
        })
    }

    fn read_into(&self, files: &mut [File], name: &str, dst: &mut [u8]) -> Result<()> {
        let &(si, off, len) = self
            .at
            .get(name)
            .ok_or_else(|| err(format!("{PREFIX}{name}: missing from checkpoint")))?;
        if len != dst.len() {
            return Err(err(format!("{PREFIX}{name}: {len} bytes ({} expected)", dst.len())));
        }
        if let Some(ref ram) = self.ram_shards {
            let start = off as usize;
            dst.copy_from_slice(&ram[si][start..start + len]);
            return Ok(());
        }
        let f = &mut files[si];
        f.seek(SeekFrom::Start(off))?;
        f.read_exact(dst)?;
        Ok(())
    }

    fn read_u16(&self, files: &mut [File], name: &str, elems: usize) -> Result<Vec<u16>> {
        let mut b = vec![0u8; elems * 2];
        self.read_into(files, name, &mut b)?;
        Ok(b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect())
    }

    fn weight_buf_bytes(&self) -> usize {
        let blk = bundle(&block_pieces(0)).bytes;
        let m1 = bundle(&[
            ("merger.norm.weight".into(), 2 * D),
            ("merger.norm.bias".into(), 2 * D),
            ("merger.linear_fc1.weight".into(), 2 * MERGE_IN * MERGE_IN),
            ("merger.linear_fc1.bias".into(), 2 * MERGE_IN),
        ])
        .bytes;
        let m2 = bundle(&[
            ("merger.linear_fc2.weight".into(), 2 * self.out * MERGE_IN),
            ("merger.linear_fc2.bias".into(), 2 * self.out),
        ])
        .bytes;
        let pe = bundle(&[
            ("patch_embed.proj.weight".into(), 2 * D * PATCH_K),
            ("patch_embed.proj.bias".into(), 2 * D),
        ])
        .bytes;
        blk.max(m1).max(m2).max(pe)
    }

    /// Transient VRAM footprint for encoding `tokens` merged image tokens (`4 * tokens` patches).
    pub fn device_bytes(&self, tokens: usize) -> usize {
        let n = PER_TOKEN * tokens;
        let w = self.weight_buf_bytes();
        w + 4 * (n * PATCH_K + 3 * n * D + n * 3 * D + 2 * n * HALF_HD + n.min(MLP_ROWS) * INTER + tokens * MERGE_IN + tokens * self.out)
    }

    /// Encodes one image of `rows x cols` merged LM tokens (`patches` BF16 `[rows*cols*4][1536]`,
    /// token-major `(tok_r, tok_c, in_r, in_c)`, each patch `(c=3, t=2, py=16, px=16)`) into
    /// `[rows*cols][out]` f32 embeddings. Every transient GPU/pinned buffer is freed before return.
    pub fn encode<B: ComputeBackend>(
        &self,
        b: &B,
        st: Stream,
        patches: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<(Vec<f32>, Qwen4VisionEncodeStats)> {
        let t = rows.checked_mul(cols).unwrap_or(0);
        if t == 0 || patches.len() != t * PER_TOKEN * PATCH_K {
            return Err(err(format!(
                "qwen4-vision: invalid input {rows}x{cols} tokens with {} patch values (expected {})",
                patches.len(),
                t * PER_TOKEN * PATCH_K
            )));
        }
        let t0 = std::time::Instant::now();
        let mut dev: Vec<DeviceBuf> = Vec::new();
        let mut pin: Vec<PinnedBuf> = Vec::new();
        let mut evs: Vec<Event> = Vec::new();
        let res = self.encode_inner(b, st, patches, rows, cols, &mut dev, &mut pin, &mut evs);
        let _ = b.sync_stream(st);
        let bytes: usize = dev.iter().map(|d| d.size_bytes).sum();
        for d in dev {
            let _ = b.free_device(d);
        }
        for p in pin {
            let _ = b.free_pinned(p);
        }
        for e in evs {
            let _ = b.destroy_event(e);
        }
        res.map(|v| {
            (
                v,
                Qwen4VisionEncodeStats {
                    tokens: t,
                    ms: t0.elapsed().as_secs_f64() * 1e3,
                    device_bytes: bytes,
                },
            )
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_inner<B: ComputeBackend>(
        &self,
        b: &B,
        st: Stream,
        patches: &[u16],
        rows: usize,
        cols: usize,
        dev: &mut Vec<DeviceBuf>,
        pin: &mut Vec<PinnedBuf>,
        evs: &mut Vec<Event>,
    ) -> Result<Vec<f32>> {
        let t = rows * cols;
        let (n, gh, gw) = (PER_TOKEN * t, 2 * rows, 2 * cols);
        let out_w = self.out;

        let mut files: Vec<File> = if self.ram_shards.is_some() {
            Vec::new()
        } else {
            let mut fs = Vec::with_capacity(self.shards.len());
            for p in &self.shards {
                fs.push(File::open(p)?);
            }
            fs
        };

        let mut dalloc = |bytes: usize| -> Result<DeviceBuf> {
            let d = b.alloc_device(bytes)?;
            dev.push(d);
            Ok(d)
        };
        let wbytes = self.weight_buf_bytes();
        let wbuf = dalloc(wbytes)?;
        let d_patch = dalloc(4 * n * PATCH_K)?;
        let x = dalloc(4 * n * D)?;
        let h = dalloc(4 * n * D)?;
        let att = dalloc(4 * n * D)?;
        let qkv = dalloc(4 * n * 3 * D)?;
        let cs = dalloc(4 * n * HALF_HD)?;
        let sn = dalloc(4 * n * HALF_HD)?;
        let mo = dalloc(4 * n.min(MLP_ROWS) * INTER)?;
        let y = dalloc(4 * t * MERGE_IN)?;
        let outb = dalloc(4 * t * out_w)?;

        let stage_bytes = wbytes.max(4 * n * PATCH_K).max(4 * n * D);
        let mut stage = Vec::with_capacity(2);
        for _ in 0..2 {
            let pb = b.alloc_pinned(stage_bytes)?;
            pin.push(pb);
            let ev = b.create_event()?;
            evs.push(ev);
            stage.push((pb, ev, false));
        }

        let put = |dst: DeviceBuf, v: &[f32]| -> Result<()> {
            let bytes = v.len() * 4;
            unsafe {
                let p = b.pinned_as_mut_slice(stage[0].0)?;
                std::ptr::copy_nonoverlapping(v.as_ptr() as *const u8, p.as_mut_ptr(), bytes);
            }
            b.memcpy_h2d_async(dst, 0, stage[0].0, 0, bytes, st)?;
            b.sync_stream(st)
        };

        // Patch `p` -> `(grid_r, grid_c)` in block-major `(tok_r, tok_c, in_r, in_c)` order.
        let place = |p: usize| -> (usize, usize) {
            let (tok, inb) = (p / PER_TOKEN, p % PER_TOKEN);
            (2 * (tok / cols) + inb / 2, 2 * (tok % cols) + inb % 2)
        };

        // 1. Upload f32 patches [n, 1536]
        {
            let pp: Vec<f32> = patches.iter().map(|&v| bf(v)).collect();
            put(d_patch, &pp)?;
        }

        // 2. Interpolated 48x48 2D pos_embed (`align_corners = True`) -> `h [n, 1152]`
        {
            let pos: Vec<f32> = self
                .read_u16(&mut files, "pos_embed.weight", SIDE * SIDE * D)?
                .iter()
                .map(|&v| bf(v))
                .collect();
            let th: Vec<_> = (0..gh).map(|i| linspace_taps(i, gh)).collect();
            let tw: Vec<_> = (0..gw).map(|i| linspace_taps(i, gw)).collect();
            let mut e = vec![0f32; n * D];
            for p in 0..n {
                let (r, c) = place(p);
                let ((hi, hw), (wi, ww)) = (th[r], tw[c]);
                let row = |a: usize, bb: usize| &pos[(hi[a] * SIDE + wi[bb]) * D..][..D];
                let (t00, t01, t10, t11) = (row(0, 0), row(0, 1), row(1, 0), row(1, 1));
                let (w00, w01, w10, w11) = (hw[0] * ww[0], hw[0] * ww[1], hw[1] * ww[0], hw[1] * ww[1]);
                for (d, o) in e[p * D..(p + 1) * D].iter_mut().enumerate() {
                    *o = bf(to_bf(t00[d] * w00 + t01[d] * w01 + t10[d] * w10 + t11[d] * w11));
                }
            }
            put(h, &e)?;
        }

        // 3. 2D NeoX RoPE cos/sin table [n, 36]: [row_freqs (18), col_freqs (18)]
        {
            let inv: Vec<f32> = (0..HALF_HD / 2)
                .map(|j| 1.0f32 / THETA.powf((2 * j) as f32 / (HALF_HD as f32)))
                .collect();
            let mut c_vec = Vec::with_capacity(n * HALF_HD);
            let mut s_vec = Vec::with_capacity(n * HALF_HD);
            for p in 0..n {
                let (r, cc) = place(p);
                let (ph, pw) = (r as f32, cc as f32);
                for &f in &inv {
                    let a = ph * f;
                    c_vec.push(a.cos());
                    s_vec.push(a.sin());
                }
                for &f in &inv {
                    let a = pw * f;
                    c_vec.push(a.cos());
                    s_vec.push(a.sin());
                }
            }
            put(cs, &c_vec)?;
            put(sn, &s_vec)?;
        }

        // Double-buffered H2D weight streamer (1 layer at a time into `wbuf`).
        let mut turn = 0usize;
        let mut upload = |files: &mut [File], bd: &Bundle| -> Result<()> {
            let k = turn % 2;
            turn += 1;
            let (pb, ev, used) = stage[k];
            if used {
                b.sync_event(ev)?;
            }
            unsafe {
                let p = b.pinned_as_mut_slice(pb)?;
                for (name, off, bytes) in &bd.names {
                    self.read_into(files, name, &mut p[*off..*off + *bytes])?;
                }
            }
            b.memcpy_h2d_async(wbuf, 0, pb, 0, bd.bytes, st)?;
            b.record_event(ev, st)?;
            stage[k].2 = true;
            Ok(())
        };
        let piece = |bd: &Bundle, suffix: &str| -> DeviceBuf {
            let (_, off, bytes) = bd
                .names
                .iter()
                .find(|(n, _, _)| n.ends_with(suffix))
                .expect("vision bundle piece");
            wbuf.slice(*off, *bytes)
        };

        // 4. Patch projection + bias + interpolated pos_embed -> `x [n, 1152]`
        {
            let pe = bundle(&[
                ("patch_embed.proj.weight".into(), 2 * D * PATCH_K),
                ("patch_embed.proj.bias".into(), 2 * D),
            ]);
            upload(&mut files, &pe)?;
            b.vit_gemm_bf16(x, d_patch, piece(&pe, "proj.weight"), n, D, PATCH_K, st)?;
            b.vit_epilogue_mode(x, x, Some(piece(&pe, "proj.bias")), None, Some(h), n, D, 0, st)?;
        }

        // 5. 27 Vision Transformer Blocks
        for li in 0..DEPTH {
            let bd = bundle(&block_pieces(li));
            upload(&mut files, &bd)?;
            let w = |nm: &str| piece(&bd, nm);

            b.vit_ln(h, x, w("norm1.weight"), w("norm1.bias"), n, D, EPS, st)?;
            b.vit_gemm_bf16(qkv, h, w("attn.qkv.weight"), n, 3 * D, D, st)?;
            b.vit_epilogue_mode(qkv, qkv, Some(w("attn.qkv.bias")), None, None, n, 3 * D, 0, st)?;
            b.vit_rope_neox(qkv, n, HEADS, HD, cs, sn, st)?;
            b.vit_attn_hd72(att, qkv, n, HEADS, st)?;
            b.vit_gemm_bf16(h, att, w("attn.proj.weight"), n, D, D, st)?;
            b.vit_epilogue_mode(x, h, Some(w("attn.proj.bias")), None, Some(x), n, D, 0, st)?;

            b.vit_ln(h, x, w("norm2.weight"), w("norm2.bias"), n, D, EPS, st)?;
            for r0 in (0..n).step_by(MLP_ROWS) {
                let m = MLP_ROWS.min(n - r0);
                let hr = h.slice(4 * r0 * D, 4 * m * D);
                let xr = x.slice(4 * r0 * D, 4 * m * D);
                let ar = att.slice(4 * r0 * D, 4 * m * D);
                let mob = mo.slice(0, 4 * m * INTER);
                b.vit_gemm_bf16(mob, hr, w("mlp.linear_fc1.weight"), m, INTER, D, st)?;
                // `gelu_pytorch_tanh` (mode = 2)
                b.vit_epilogue_mode(mob, mob, Some(w("mlp.linear_fc1.bias")), None, None, m, INTER, 2, st)?;
                b.vit_gemm_bf16(ar, mob, w("mlp.linear_fc2.weight"), m, D, INTER, st)?;
                b.vit_epilogue_mode(xr, ar, Some(w("mlp.linear_fc2.bias")), None, Some(xr), m, D, 0, st)?;
            }
        }

        // 6. Pre-shuffle Patch Merger: LN([n, 1152]) -> reshape [t, 4608] -> fc1 + GELU(erf) -> fc2
        {
            let m1 = bundle(&[
                ("merger.norm.weight".into(), 2 * D),
                ("merger.norm.bias".into(), 2 * D),
                ("merger.linear_fc1.weight".into(), 2 * MERGE_IN * MERGE_IN),
                ("merger.linear_fc1.bias".into(), 2 * MERGE_IN),
            ]);
            upload(&mut files, &m1)?;
            b.vit_ln(x, x, piece(&m1, "merger.norm.weight"), piece(&m1, "merger.norm.bias"), n, D, EPS, st)?;
            b.vit_gemm_bf16(y, x, piece(&m1, "linear_fc1.weight"), t, MERGE_IN, MERGE_IN, st)?;
            // Merger uses standard `nn.GELU()` (erf, mode = 1)
            b.vit_epilogue_mode(y, y, Some(piece(&m1, "linear_fc1.bias")), None, None, t, MERGE_IN, 1, st)?;

            let m2 = bundle(&[
                ("merger.linear_fc2.weight".into(), 2 * out_w * MERGE_IN),
                ("merger.linear_fc2.bias".into(), 2 * out_w),
            ]);
            upload(&mut files, &m2)?;
            b.vit_gemm_bf16(outb, y, piece(&m2, "linear_fc2.weight"), t, out_w, MERGE_IN, st)?;
            b.vit_epilogue_mode(outb, outb, Some(piece(&m2, "linear_fc2.bias")), None, None, t, out_w, 0, st)?;
        }

        let mut bytes = vec![0u8; 4 * t * out_w];
        b.memcpy_d2h_sync(&mut bytes, outb, 0, st)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mrope_chunk_matches_qwen3_vl_rule() {
        // 3 text tokens, then 2x3 image (6 tokens -> max(2,3)=3 rope advance, delta=-3), then 2 text tokens
        let spans = [Qwen4ImageSpan { start: 3, rows: 2, cols: 3 }];
        let (pos, delta) = build_mrope_chunk(&spans, 0, 11);
        assert_eq!(delta, -3);
        // text 0,1,2 -> (0,0,0), (1,1,1), (2,2,2)
        assert_eq!(&pos[0..9], &[0, 0, 0, 1, 1, 1, 2, 2, 2]);
        // image (2x3) at p0=3: (3,3,3),(3,3,4),(3,3,5),(3,4,3),(3,4,4),(3,4,5)
        assert_eq!(&pos[9..27], &[3, 3, 3, 3, 3, 4, 3, 3, 5, 3, 4, 3, 3, 4, 4, 3, 4, 5]);
        // text after image resumes at 3 + max(2,3) = 6 -> (6,6,6), (7,7,7)
        assert_eq!(&pos[27..33], &[6, 6, 6, 7, 7, 7]);
    }
}
