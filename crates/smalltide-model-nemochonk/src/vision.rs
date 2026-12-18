//! Offloaded Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) Pixtral vision tower.
//!
//! Zero VRAM at rest, the same design as Qwen4's tower: the 276 BF16 tensors (`~3.1 GiB`, all in
//! `consolidated-00003-of-00004.safetensors`) stay out of VRAM. They are read from the OS page cache
//! (or from a Host-RAM copy of just the vision tensors with `SMALLTIDE_VISION_RAM_CACHE=1`) and
//! streamed through double-buffered pinned staging buffers into one reused `~76 MiB` device weight
//! buffer, one piece at a time. Every transient device buffer, pinned buffer and event is freed
//! before `encode` returns, so the text engine's KV pool and TideLM expert pool are never touched.
//!
//! Architecture (`params.json` `vision_encoder`, mistral_inference `VisionTransformer`):
//! - `patch_conv`: `Conv2d(3 -> 2048, k = 14, s = 14)`, no bias (a GEMM over `3*14*14 = 588`
//!   inputs, zero-padded to `608` for the BF16 Tensor Core GEMM).
//! - `ln_pre`: RMSNorm(`1e-5`).
//! - 30 blocks: RMSNorm -> `wq/wk/wv [2048, 2048]` (one `[6144, 2048]` GEMM) -> interleaved-pair
//!   2D RoPE (`theta = 10000`, `hd = 128`: 32 row freqs `f[0::2]` + 32 col freqs `f[1::2]`) -> full
//!   attention -> `wo` + residual -> RMSNorm -> SwiGLU (`w2(silu(w1 x) * w3 x)`, `inter = 6144`) +
//!   residual. No biases anywhere.
//! - `pre_mm_projector_norm` RMSNorm -> `patch_merger`: 2x2 unfold (channel-major `c * 4 + s`) ->
//!   `merging_layer [2048, 8192]` -> `vision_language_adapter`: `w_in [3072, 2048]` ->
//!   `gelu_pytorch_tanh` -> `w_out [3072, 3072]`.
//!
//! Patches are ordered token-major `(tok_r, tok_c, in_r, in_c)` (attention is order-free and RoPE
//! uses explicit grid positions), so a merged token's four patches are contiguous rows and the
//! merger is a plain `[t, 4 * 2048]` GEMM once `merging_layer`'s columns are permuted to `s * 2048 + c`.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use smalltide_core::{ComputeBackend, DeviceBuf, Event, PinnedBuf, Result, SmallTideError, Stream};
use smalltide_io::safetensors::inspect_safetensors_header;

const D: usize = 2048;
const HEADS: usize = 16;
const HD: usize = 128;
const HALF_HD: usize = HD / 2; // 64 rotary pairs
const INTER: usize = 6144;
const DEPTH: usize = 30;
pub const PATCH: usize = 14;
/// `3 * 14 * 14`
pub const PATCH_K_RAW: usize = 3 * PATCH * PATCH;
/// [`PATCH_K_RAW`] zero-padded to a multiple of 32 for the BF16 GEMM.
pub const PATCH_K: usize = 608;
/// 2 x 2 patches per merged LM image token.
pub const PER_TOKEN: usize = 4;
const MERGE_IN: usize = PER_TOKEN * D; // 8192
const EPS: f32 = 1e-5;
const THETA: f32 = 10000.0;
const MLP_ROWS: usize = 1024;

const ROOTS: [&str; 4] = ["vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter."];
const PATCH_CONV: &str = "vision_encoder.patch_conv.weight";
const LN_PRE: &str = "vision_encoder.ln_pre.weight";
const PRE_MM_NORM: &str = "pre_mm_projector_norm.weight";
const MERGING: &str = "patch_merger.merging_layer.weight";
const W_IN: &str = "vision_language_adapter.w_in.weight";
const W_OUT: &str = "vision_language_adapter.w_out.weight";

fn err(m: String) -> SmallTideError {
    SmallTideError::InvalidModel(m)
}

#[inline]
fn bf(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Statistics for one image encode.
#[derive(Debug, Clone, Copy, Default)]
pub struct NemoChonkVisionEncodeStats {
    pub tokens: usize,
    pub ms: f64,
    pub device_bytes: usize,
}

struct Bundle {
    names: Vec<(String, usize, usize)>,
    bytes: usize,
}

impl Bundle {
    fn new(pieces: &[(String, usize)]) -> Self {
        let mut off = 0usize;
        let mut names = Vec::with_capacity(pieces.len());
        for (n, b) in pieces {
            names.push((n.clone(), off, *b));
            off += b.div_ceil(256) * 256;
        }
        Self { names, bytes: off }
    }

    fn offset(&self, name: &str) -> (usize, usize) {
        let (_, off, bytes) = self.names.iter().find(|(n, _, _)| n == name).expect("vision bundle piece");
        (*off, *bytes)
    }
}

fn layer(i: usize, leaf: &str) -> String {
    format!("vision_encoder.transformer.layers.{i}.{leaf}")
}

/// RMSNorm + q/k/v/o of block `i` (`wq`, `wk`, `wv` contiguous: one `[6144, 2048]` matrix).
fn attn_pieces(i: usize) -> Vec<(String, usize)> {
    vec![
        (layer(i, "attention_norm.weight"), 2 * D),
        (layer(i, "attention.wq.weight"), 2 * D * D),
        (layer(i, "attention.wk.weight"), 2 * D * D),
        (layer(i, "attention.wv.weight"), 2 * D * D),
        (layer(i, "attention.wo.weight"), 2 * D * D),
    ]
}

fn ffn_pieces(i: usize) -> Vec<(String, usize)> {
    vec![
        (layer(i, "ffn_norm.weight"), 2 * D),
        (layer(i, "feed_forward.w1.weight"), 2 * INTER * D),
        (layer(i, "feed_forward.w3.weight"), 2 * INTER * D),
        (layer(i, "feed_forward.w2.weight"), 2 * D * INTER),
    ]
}

fn head_pieces() -> Vec<(String, usize)> {
    // `patch_conv` lands in the device buffer padded to `[2048][608]`.
    vec![(PATCH_CONV.into(), 2 * D * PATCH_K), (LN_PRE.into(), 2 * D)]
}

fn merge_pieces() -> Vec<(String, usize)> {
    vec![(PRE_MM_NORM.into(), 2 * D), (MERGING.into(), 2 * D * MERGE_IN)]
}

fn adapter_pieces(out: usize) -> Vec<(String, usize)> {
    vec![(W_IN.into(), 2 * out * D), (W_OUT.into(), 2 * out * out)]
}

/// RAM/file-offloaded Pixtral tower (0 bytes VRAM at rest).
pub struct NemoChonkVisionTower {
    shards: Vec<PathBuf>,
    /// Optional Host-RAM copy of the vision tensors only (`SMALLTIDE_VISION_RAM_CACHE=1`).
    ram: Option<BTreeMap<String, Vec<u8>>>,
    /// Tensor name -> `(shard_idx, file_offset, byte_len)`.
    at: BTreeMap<String, (usize, u64, usize)>,
    /// Output width (text `dim`, `3072`).
    pub out: usize,
}

impl NemoChonkVisionTower {
    /// Opens the tower from a NemoChonk model directory (reads only safetensors headers; with
    /// `SMALLTIDE_VISION_RAM_CACHE=1` also copies the `~3.1 GiB` of vision tensors into Host RAM).
    pub fn open(model_dir: &Path, text_hidden: usize) -> Result<Self> {
        let index_path = model_dir.join("consolidated.safetensors.index.json");
        let txt = std::fs::read_to_string(&index_path)?;
        let v: serde_json::Value =
            serde_json::from_str(&txt).map_err(|e| err(format!("parse {}: {e}", index_path.display())))?;
        let wm = v
            .get("weight_map")
            .and_then(|w| w.as_object())
            .ok_or_else(|| err("index.json missing weight_map".into()))?;
        let is_vision = |k: &str| ROOTS.iter().any(|r| k.starts_with(r));
        let mut uniq = BTreeMap::<String, ()>::new();
        for (k, f) in wm {
            if is_vision(k) {
                if let Some(fname) = f.as_str() {
                    uniq.insert(fname.to_string(), ());
                }
            }
        }
        if uniq.is_empty() {
            return Err(err("no vision_encoder.* tensors in consolidated.safetensors.index.json".into()));
        }
        let shards: Vec<PathBuf> = uniq.into_keys().map(|f| model_dir.join(f)).collect();

        let mut at = BTreeMap::new();
        for (si, path) in shards.iter().enumerate() {
            let hdr = inspect_safetensors_header(path)?;
            let base = 8 + hdr.header_len;
            for (name, e) in &hdr.tensors {
                if is_vision(name) {
                    if e.dtype != "BF16" {
                        return Err(err(format!("{name}: {} (BF16 expected)", e.dtype)));
                    }
                    at.insert(
                        name.clone(),
                        (si, base + e.data_offsets[0] as u64, e.data_offsets[1] - e.data_offsets[0]),
                    );
                }
            }
        }

        // Checkpoint byte sizes (patch_conv is stored unpadded).
        let mut want: Vec<(String, usize)> = vec![
            (PATCH_CONV.into(), 2 * D * PATCH_K_RAW),
            (LN_PRE.into(), 2 * D),
        ];
        want.extend(merge_pieces());
        want.extend(adapter_pieces(text_hidden));
        for i in 0..DEPTH {
            want.extend(attn_pieces(i));
            want.extend(ffn_pieces(i));
        }
        for (n, b) in &want {
            match at.get(n) {
                Some(&(_, _, len)) if len == *b => {}
                Some(&(_, _, len)) => return Err(err(format!("{n}: {len} bytes ({b} expected)"))),
                None => return Err(err(format!("{n}: missing from checkpoint"))),
            }
        }

        let mut tower = Self { shards, ram: None, at, out: text_hidden };
        let ram_cache = std::env::var("SMALLTIDE_VISION_RAM_CACHE")
            .map(|v| matches!(v.trim(), "1" | "true" | "yes"))
            .unwrap_or(false);
        if ram_cache {
            let mut pool = tower.open_files()?;
            let mut ram = BTreeMap::new();
            for (n, b) in &want {
                let mut buf = vec![0u8; *b];
                tower.par_read(&mut pool, vec![(n.as_str(), &mut buf[..])])?;
                ram.insert(n.clone(), buf);
            }
            tower.ram = Some(ram);
        }
        Ok(tower)
    }

    /// Host-RAM bytes held at rest (`0` unless `SMALLTIDE_VISION_RAM_CACHE=1`).
    pub fn ram_bytes(&self) -> usize {
        self.ram.as_ref().map_or(0, |m| m.values().map(|v| v.len()).sum())
    }

    /// Reader threads for streaming the weights (`SMALLTIDE_VISION_IO_THREADS`, default up to 8):
    /// one thread reads the page cache at only ~6 GB/s, which starved the GPU.
    fn io_threads() -> usize {
        std::env::var("SMALLTIDE_VISION_IO_THREADS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&v: &usize| v > 0)
            .unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get()).min(8))
    }

    /// One set of shard handles per reader thread (a synchronous Windows handle serializes reads).
    fn open_files(&self) -> Result<Vec<Vec<File>>> {
        let mut pool = Vec::new();
        for _ in 0..Self::io_threads() {
            let mut fs = Vec::with_capacity(self.shards.len());
            for p in &self.shards {
                fs.push(File::open(p)?);
            }
            pool.push(fs);
        }
        Ok(pool)
    }

    /// Reads the named tensors' raw checkpoint bytes into their `dst` slices, split into 4 MiB
    /// chunks spread over the reader threads (from the Host-RAM copy when cached, else the files).
    fn par_read(&self, pool: &mut [Vec<File>], jobs: Vec<(&str, &mut [u8])>) -> Result<()> {
        const CH: usize = 4 << 20;
        enum Src<'a> {
            File(usize, u64),
            Ram(&'a [u8]),
        }
        let mut chunks: Vec<(Src<'_>, &mut [u8])> = Vec::new();
        for (name, dst) in jobs {
            let src_ram = match self.ram {
                Some(ref ram) => Some(ram.get(name).ok_or_else(|| err(format!("{name}: missing from RAM cache")))?),
                None => None,
            };
            let &(si, off, len) = self.at.get(name).ok_or_else(|| err(format!("{name}: missing from checkpoint")))?;
            if len != dst.len() || src_ram.is_some_and(|r| r.len() != len) {
                return Err(err(format!("{name}: {len} bytes ({} expected)", dst.len())));
            }
            for (i, d) in dst.chunks_mut(CH).enumerate() {
                let src = match src_ram {
                    Some(r) => Src::Ram(&r[i * CH..i * CH + d.len()]),
                    None => Src::File(si, off + (i * CH) as u64),
                };
                chunks.push((src, d));
            }
        }
        let run = |files: &mut Vec<File>, work: Vec<(Src<'_>, &mut [u8])>| -> std::io::Result<()> {
            for (src, d) in work {
                match src {
                    Src::Ram(r) => d.copy_from_slice(r),
                    Src::File(si, off) => {
                        let f = &mut files[si];
                        f.seek(SeekFrom::Start(off))?;
                        f.read_exact(d)?;
                    }
                }
            }
            Ok(())
        };
        if chunks.len() <= 1 || pool.len() <= 1 {
            return run(&mut pool[0], chunks).map_err(Into::into);
        }
        let t = pool.len().min(chunks.len());
        let mut buckets: Vec<Vec<(Src<'_>, &mut [u8])>> = (0..t).map(|_| Vec::new()).collect();
        for (i, c) in chunks.into_iter().enumerate() {
            buckets[i % t].push(c);
        }
        let res: Vec<std::io::Result<()>> = std::thread::scope(|sc| {
            let hs: Vec<_> = buckets
                .into_iter()
                .zip(pool.iter_mut())
                .map(|(work, files)| sc.spawn(move || run(files, work)))
                .collect();
            hs.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(std::io::Error::other("reader panicked")))).collect()
        });
        for r in res {
            r?;
        }
        Ok(())
    }

    /// Fills one bundle's pinned bytes, repacking `patch_conv` (pad to 608 columns) and permuting
    /// `merging_layer` columns from unfold order `c * 4 + s` to token-major `s * 2048 + c`.
    fn fill_bundle(&self, pool: &mut [Vec<File>], bd: &Bundle, dst: &mut [u8]) -> Result<()> {
        let mut jobs: Vec<(&str, &mut [u8])> = Vec::new();
        let mut special: Vec<(&str, &mut [u8])> = Vec::new();
        let mut rest = &mut dst[..bd.bytes];
        let mut cursor = 0usize;
        for (name, off, bytes) in &bd.names {
            let (_, r) = std::mem::take(&mut rest).split_at_mut(off - cursor);
            let (piece, r2) = r.split_at_mut(*bytes);
            rest = r2;
            cursor = off + bytes;
            match name.as_str() {
                PATCH_CONV | MERGING => special.push((name.as_str(), piece)),
                _ => jobs.push((name.as_str(), piece)),
            }
        }
        self.par_read(pool, jobs)?;
        for (name, out) in special {
            if name == PATCH_CONV {
                let mut raw = vec![0u8; 2 * D * PATCH_K_RAW];
                self.par_read(pool, vec![(name, &mut raw[..])])?;
                out.fill(0);
                for o in 0..D {
                    out[o * 2 * PATCH_K..o * 2 * PATCH_K + 2 * PATCH_K_RAW]
                        .copy_from_slice(&raw[o * 2 * PATCH_K_RAW..(o + 1) * 2 * PATCH_K_RAW]);
                }
            } else {
                let mut raw = vec![0u8; 2 * D * MERGE_IN];
                self.par_read(pool, vec![(name, &mut raw[..])])?;
                let rows_per = D.div_ceil(pool.len().max(1));
                let raw = &raw;
                std::thread::scope(|sc| {
                    for (ci, rows) in out.chunks_mut(rows_per * 2 * MERGE_IN).enumerate() {
                        sc.spawn(move || {
                            for (ri, row) in rows.chunks_mut(2 * MERGE_IN).enumerate() {
                                let o = ci * rows_per + ri;
                                let src = &raw[o * 2 * MERGE_IN..(o + 1) * 2 * MERGE_IN];
                                for c in 0..D {
                                    for s in 0..PER_TOKEN {
                                        let j_old = c * PER_TOKEN + s;
                                        let j_new = s * D + c;
                                        row[2 * j_new..2 * j_new + 2].copy_from_slice(&src[2 * j_old..2 * j_old + 2]);
                                    }
                                }
                            }
                        });
                    }
                });
            }
        }
        Ok(())
    }

    fn weight_buf_bytes(&self) -> usize {
        [
            Bundle::new(&head_pieces()).bytes,
            Bundle::new(&attn_pieces(0)).bytes,
            Bundle::new(&ffn_pieces(0)).bytes,
            Bundle::new(&merge_pieces()).bytes,
            Bundle::new(&adapter_pieces(self.out)).bytes,
        ]
        .into_iter()
        .max()
        .unwrap_or(0)
    }

    /// Transient VRAM for encoding `tokens` merged image tokens (`4 * tokens` patches).
    pub fn device_bytes(&self, tokens: usize) -> usize {
        let n = PER_TOKEN * tokens;
        self.weight_buf_bytes()
            + 4 * (n * PATCH_K + 3 * n * D + n * 3 * D + 2 * n * HALF_HD + 2 * n.min(MLP_ROWS) * INTER)
    }

    /// Encodes one image of `rows x cols` merged LM tokens (`patches` BF16 `[rows*cols*4][608]`,
    /// token-major `(tok_r, tok_c, in_r, in_c)`, each patch `(c, py, px)` then 20 zeros) into
    /// `[rows*cols][out]` f32 embeddings. Every transient GPU/pinned buffer is freed before return.
    pub fn encode<B: ComputeBackend>(
        &self,
        b: &B,
        st: Stream,
        patches: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<(Vec<f32>, NemoChonkVisionEncodeStats)> {
        let t = rows.checked_mul(cols).unwrap_or(0);
        if t == 0 || patches.len() != t * PER_TOKEN * PATCH_K {
            return Err(err(format!(
                "nemochonk-vision: invalid input {rows}x{cols} tokens with {} patch values (expected {})",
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
            (v, NemoChonkVisionEncodeStats { tokens: t, ms: t0.elapsed().as_secs_f64() * 1e3, device_bytes: bytes })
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
        let n = PER_TOKEN * t;
        let out_w = self.out;
        let mut files: Vec<Vec<File>> = if self.ram.is_some() { (0..Self::io_threads()).map(|_| Vec::new()).collect() } else { self.open_files()? };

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
        let mlp = n.min(MLP_ROWS);
        let g = dalloc(4 * mlp * INTER)?;
        let u = dalloc(4 * mlp * INTER)?;

        let stage_bytes = wbytes.max(4 * n * PATCH_K).max(4 * n * HALF_HD);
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

        // Patch `p` -> `(grid_r, grid_c)` in token-major `(tok_r, tok_c, in_r, in_c)` order.
        let place = |p: usize| -> (usize, usize) {
            let (tok, inb) = (p / PER_TOKEN, p % PER_TOKEN);
            (2 * (tok / cols) + inb / 2, 2 * (tok % cols) + inb % 2)
        };

        // 1. f32 patches [n, 608]
        {
            let pp: Vec<f32> = patches.iter().map(|&v| bf(v)).collect();
            put(d_patch, &pp)?;
        }

        // 2. Pixtral 2D RoPE table [n, 64]: freqs f_k = theta^(-2k/128) (k < 64); pairs 0..32 rotate
        //    by row * f[0::2], pairs 32..64 by col * f[1::2].
        {
            let f: Vec<f32> = (0..HALF_HD).map(|k| 1.0f32 / THETA.powf((2 * k) as f32 / HD as f32)).collect();
            let mut c_vec = Vec::with_capacity(n * HALF_HD);
            let mut s_vec = Vec::with_capacity(n * HALF_HD);
            for p in 0..n {
                let (r, c) = place(p);
                for j in 0..HALF_HD / 2 {
                    let a = r as f32 * f[2 * j];
                    c_vec.push(a.cos());
                    s_vec.push(a.sin());
                }
                for j in 0..HALF_HD / 2 {
                    let a = c as f32 * f[2 * j + 1];
                    c_vec.push(a.cos());
                    s_vec.push(a.sin());
                }
            }
            put(cs, &c_vec)?;
            put(sn, &s_vec)?;
        }

        // Double-buffered H2D weight streamer (one bundle at a time into `wbuf`).
        let mut turn = 0usize;
        let mut fill_s = 0.0f64;
        let t_start = std::time::Instant::now();
        let mut upload = |files: &mut [Vec<File>], bd: &Bundle| -> Result<()> {
            let k = turn % 2;
            turn += 1;
            let (pb, ev, used) = stage[k];
            if used {
                b.sync_event(ev)?;
            }
            let tf = std::time::Instant::now();
            unsafe {
                let p = b.pinned_as_mut_slice(pb)?;
                self.fill_bundle(files, bd, &mut p[..bd.bytes])?;
            }
            fill_s += tf.elapsed().as_secs_f64();
            b.memcpy_h2d_async(wbuf, 0, pb, 0, bd.bytes, st)?;
            b.record_event(ev, st)?;
            stage[k].2 = true;
            Ok(())
        };
        let piece = |bd: &Bundle, name: &str| -> DeviceBuf {
            let (off, bytes) = bd.offset(name);
            wbuf.slice(off, bytes)
        };

        // 3. patch_conv (GEMM over padded 608 inputs) -> ln_pre -> `x [n, 2048]`
        {
            let bd = Bundle::new(&head_pieces());
            upload(&mut files, &bd)?;
            b.vit_gemm_bf16(x, d_patch, piece(&bd, PATCH_CONV), n, D, PATCH_K, st)?;
            b.vit_rms(x, x, piece(&bd, LN_PRE), n, D, EPS, st)?;
        }

        // 4. 30 transformer blocks
        for li in 0..DEPTH {
            let ba = Bundle::new(&attn_pieces(li));
            upload(&mut files, &ba)?;
            let (wq_off, _) = ba.offset(&layer(li, "attention.wq.weight"));
            let wqkv = wbuf.slice(wq_off, 3 * 2 * D * D);
            b.vit_rms(h, x, piece(&ba, &layer(li, "attention_norm.weight")), n, D, EPS, st)?;
            b.vit_gemm_bf16(qkv, h, wqkv, n, 3 * D, D, st)?;
            b.vit_rope_il(qkv, n, HEADS, HD, cs, sn, st)?;
            b.vit_attn_hd128(att, qkv, n, HEADS, st)?;
            b.vit_gemm_bf16(h, att, piece(&ba, &layer(li, "attention.wo.weight")), n, D, D, st)?;
            b.vit_epilogue_mode(x, h, None, None, Some(x), n, D, 0, st)?;

            let bf_ = Bundle::new(&ffn_pieces(li));
            upload(&mut files, &bf_)?;
            let (w1, w3, w2) = (
                piece(&bf_, &layer(li, "feed_forward.w1.weight")),
                piece(&bf_, &layer(li, "feed_forward.w3.weight")),
                piece(&bf_, &layer(li, "feed_forward.w2.weight")),
            );
            b.vit_rms(h, x, piece(&bf_, &layer(li, "ffn_norm.weight")), n, D, EPS, st)?;
            for r0 in (0..n).step_by(MLP_ROWS) {
                let m = MLP_ROWS.min(n - r0);
                let hr = h.slice(4 * r0 * D, 4 * m * D);
                let xr = x.slice(4 * r0 * D, 4 * m * D);
                let ar = att.slice(4 * r0 * D, 4 * m * D);
                let gr = g.slice(0, 4 * m * INTER);
                let ur = u.slice(0, 4 * m * INTER);
                b.vit_gemm_bf16(gr, hr, w1, m, INTER, D, st)?;
                b.vit_gemm_bf16(ur, hr, w3, m, INTER, D, st)?;
                b.silu_mul(gr, gr, ur, m * INTER, st)?;
                b.vit_gemm_bf16(ar, gr, w2, m, D, INTER, st)?;
                b.vit_epilogue_mode(xr, ar, None, None, Some(xr), m, D, 0, st)?;
            }
        }

        // 5. pre_mm_projector_norm -> 2x2 patch merger: `x` viewed as [t, 8192] -> `h [t, 2048]`
        {
            let bd = Bundle::new(&merge_pieces());
            upload(&mut files, &bd)?;
            b.vit_rms(x, x, piece(&bd, PRE_MM_NORM), n, D, EPS, st)?;
            b.vit_gemm_bf16(h, x, piece(&bd, MERGING), t, D, MERGE_IN, st)?;
        }

        // 6. vision_language_adapter: w_in -> gelu_pytorch_tanh -> w_out (`att` / `qkv` reused)
        let outb = qkv.slice(0, 4 * t * out_w);
        {
            let bd = Bundle::new(&adapter_pieces(out_w));
            upload(&mut files, &bd)?;
            let mid = att.slice(0, 4 * t * out_w);
            b.vit_gemm_bf16(mid, h, piece(&bd, W_IN), t, out_w, D, st)?;
            b.vit_epilogue_mode(mid, mid, None, None, None, t, out_w, 2, st)?;
            b.vit_gemm_bf16(outb, mid, piece(&bd, W_OUT), t, out_w, out_w, st)?;
        }

        drop(upload);
        if std::env::var("SMALLTIDE_VISION_PROFILE").is_ok() {
            eprintln!(
                "[nemochonk-vision] host fill {:.1} ms of {:.1} ms enqueue",
                fill_s * 1e3,
                t_start.elapsed().as_secs_f64() * 1e3
            );
        }
        let mut bytes = vec![0u8; 4 * t * out_w];
        b.memcpy_d2h_sync(&mut bytes, outb, 0, st)?;
        Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
}

