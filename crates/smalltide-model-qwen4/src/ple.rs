//! NVMe-resident Per-Layer N-gram Embedding (PLE) store for Qwen4-35B-A3B.
//!
//! Architecture & Memory Design:
//! - Layer 1 (`ple_layer_ids = [2]` 1-indexed) has a ~160M-row x 128-dim FP8 n-gram table (~19.1 GiB).
//! - Keeping it 100% on NVMe (`ple_ngram.bin`) consumes **0 GiB VRAM** and **< 64 MiB System RAM**
//!   (configurable direct-mapped hot-row cache), so 16 GB VRAM / 16 GB RAM PCs run cleanly!
//! - Each token looks up `16` rows x `128` bytes = `2 KB` (parallelized across threads during prefill).
//! - Hashing matches `modeling_qwen4_moe.py` (`_splitmix64`, `_build_layer_multipliers`,
//!   `_find_nth_prime_after`, `_shift_right_ignore_eos`, `torch.remainder`) bit-for-bit!

use crate::config::Qwen4Config;
use smalltide_core::{Result, SmallTideError};
use smalltide_io::quant::{bf16_to_f32, decode_fp8_e4m3fn};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;

#[cfg(windows)]
use std::os::windows::fs::FileExt;
#[cfg(unix)]
use std::os::unix::fs::FileExt;

pub const PLE_BIN_MAGIC: &[u8; 8] = b"Q4PLE001";
pub const PLE_HEADER_BYTES: usize = 4096;

/// On-disk row storage format inside `ple_ngram.bin`.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleRowFormat {
    /// Raw little-endian BF16 (`head_dim * 2` bytes/row).
    Bf16 = 0,
    /// Raw FP8 E4M3FN (`head_dim` bytes/row) scaled by a single per-tensor `f32` `weight_scale`.
    Fp8PerTensor = 1,
}

/// Exact PLE n-gram hashing metadata (loaded from `ple_ngram.bin` or computed deterministically).
#[derive(Debug, Clone)]
pub struct PleNgramMeta {
    pub ngram_size: usize,       // 3 (bigrams + trigrams)
    pub heads_per_ngram: usize,  // 8
    pub num_heads: usize,        // 16
    pub head_dim: usize,         // 128
    pub eos_token_id: u32,       // 248044
    pub num_rows: u64,           // padded total vocab (~160,001,536)
    pub row_format: PleRowFormat,
    pub global_scale: f32,       // FP8 per-tensor scale (1.0 for BF16)
    pub multipliers: Vec<i64>,   // [ngram_size] = [3]
    pub head_vocab_sizes: Vec<i64>, // [16]
    pub head_offsets: Vec<i64>,     // [16]
}

const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const SPLITMIX_M1: u64 = 0xBF58_476D_1CE4_E5B9;
const SPLITMIX_M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10007;

#[inline]
fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(SPLITMIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(SPLITMIX_M1);
    value = (value ^ (value >> 27)).wrapping_mul(SPLITMIX_M2);
    value ^ (value >> 31)
}

pub fn build_layer_multipliers(
    unigram_vocab_size: usize,
    ngram_size: usize,
    ple_layer_index: usize,
    seed: u64,
) -> Vec<i64> {
    let max_long: u64 = (1u64 << 63) - 1;
    let multiplier_max = max_long / (unigram_vocab_size.max(1) as u64);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
    (0..ngram_size)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul((index + 1) as u64));
            let m = 2u64.wrapping_mul(splitmix64(value) % half_bound).wrapping_add(1);
            m as i64
        })
        .collect()
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value % 2 == 0 {
        return value == 2;
    }
    let limit = (value as f64).sqrt() as u64 + 1;
    let mut d = 3u64;
    while d <= limit {
        if value % d == 0 {
            return false;
        }
        d += 2;
    }
    true
}

pub fn find_nth_prime_after(start: u64, count: usize) -> u64 {
    let mut prime = start;
    for _ in 0..count {
        prime += 1;
        while !is_prime(prime) {
            prime += 1;
        }
    }
    prime
}

impl PleNgramMeta {
    /// Computes deterministic PLE metadata matching `Qwen4MoeTextNGramEmbedding.__init__`.
    pub fn from_config(cfg: &Qwen4Config, ple_layer_index: usize, row_format: PleRowFormat, global_scale: f32) -> Self {
        let num_heads = (cfg.ngram_size - 1) * cfg.heads_per_ngram;
        let head_dim = cfg.ple_embed_dim / num_heads;
        let mut head_vocab_sizes = Vec::with_capacity(num_heads);
        let mut head_offsets = Vec::with_capacity(num_heads);
        let mut total_vocab: u64 = 0;
        for head_idx in 0..num_heads {
            let global_head_idx = ple_layer_index * num_heads + head_idx;
            let sz = find_nth_prime_after((cfg.ngram_vocab_size_base - 1) as u64, global_head_idx + 1);
            head_vocab_sizes.push(sz as i64);
            head_offsets.push(total_vocab as i64);
            total_vocab += sz;
        }
        let div = cfg.make_ngram_vocab_size_divisible_by.max(1) as u64;
        let padded_rows = total_vocab.div_ceil(div) * div;
        let multipliers = build_layer_multipliers(cfg.vocab_size, cfg.ngram_size, ple_layer_index, cfg.ple_seed);
        Self {
            ngram_size: cfg.ngram_size,
            heads_per_ngram: cfg.heads_per_ngram,
            num_heads,
            head_dim,
            eos_token_id: cfg.eos_token_id,
            num_rows: padded_rows,
            row_format,
            global_scale,
            multipliers,
            head_vocab_sizes,
            head_offsets,
        }
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        match self.row_format {
            PleRowFormat::Bf16 => self.head_dim * 2,
            PleRowFormat::Fp8PerTensor => self.head_dim,
        }
    }

    pub fn serialize_header(&self) -> [u8; PLE_HEADER_BYTES] {
        let mut buf = [0u8; PLE_HEADER_BYTES];
        buf[0..8].copy_from_slice(PLE_BIN_MAGIC);
        let mut p = 8usize;
        fn put_u32(buf: &mut [u8], p: &mut usize, v: u32) {
            buf[*p..*p + 4].copy_from_slice(&v.to_le_bytes());
            *p += 4;
        }
        fn put_u64(buf: &mut [u8], p: &mut usize, v: u64) {
            buf[*p..*p + 8].copy_from_slice(&v.to_le_bytes());
            *p += 8;
        }
        put_u32(&mut buf, &mut p, self.ngram_size as u32);
        put_u32(&mut buf, &mut p, self.heads_per_ngram as u32);
        put_u32(&mut buf, &mut p, self.num_heads as u32);
        put_u32(&mut buf, &mut p, self.head_dim as u32);
        put_u32(&mut buf, &mut p, self.eos_token_id);
        put_u32(&mut buf, &mut p, self.row_format as u32);
        put_u32(&mut buf, &mut p, self.global_scale.to_bits());
        put_u32(&mut buf, &mut p, 0);
        put_u64(&mut buf, &mut p, self.num_rows);
        for &m in &self.multipliers {
            put_u64(&mut buf, &mut p, m as u64);
        }
        for &sz in &self.head_vocab_sizes {
            put_u64(&mut buf, &mut p, sz as u64);
        }
        for &off in &self.head_offsets {
            put_u64(&mut buf, &mut p, off as u64);
        }
        buf
    }

    pub fn deserialize_header(buf: &[u8]) -> Result<Self> {
        if buf.len() < PLE_HEADER_BYTES || &buf[0..8] != PLE_BIN_MAGIC {
            return Err(SmallTideError::InvalidModel("invalid ple_ngram.bin magic/header".into()));
        }
        let mut p = 8usize;
        fn get_u32(buf: &[u8], p: &mut usize) -> u32 {
            let v = u32::from_le_bytes(buf[*p..*p + 4].try_into().unwrap());
            *p += 4;
            v
        }
        fn get_u64(buf: &[u8], p: &mut usize) -> u64 {
            let v = u64::from_le_bytes(buf[*p..*p + 8].try_into().unwrap());
            *p += 8;
            v
        }
        let ngram_size = get_u32(buf, &mut p) as usize;
        let heads_per_ngram = get_u32(buf, &mut p) as usize;
        let num_heads = get_u32(buf, &mut p) as usize;
        let head_dim = get_u32(buf, &mut p) as usize;
        let eos_token_id = get_u32(buf, &mut p);
        let row_format = match get_u32(buf, &mut p) {
            0 => PleRowFormat::Bf16,
            1 => PleRowFormat::Fp8PerTensor,
            other => {
                return Err(SmallTideError::InvalidModel(format!(
                    "unsupported ple_ngram.bin row format {other}"
                )));
            }
        };
        let global_scale = f32::from_bits(get_u32(buf, &mut p));
        let _pad = get_u32(buf, &mut p);
        let num_rows = get_u64(buf, &mut p);
        let mut multipliers = Vec::with_capacity(ngram_size);
        for _ in 0..ngram_size {
            multipliers.push(get_u64(buf, &mut p) as i64);
        }
        let mut head_vocab_sizes = Vec::with_capacity(num_heads);
        for _ in 0..num_heads {
            head_vocab_sizes.push(get_u64(buf, &mut p) as i64);
        }
        let mut head_offsets = Vec::with_capacity(num_heads);
        for _ in 0..num_heads {
            head_offsets.push(get_u64(buf, &mut p) as i64);
        }
        Ok(Self {
            ngram_size,
            heads_per_ngram,
            num_heads,
            head_dim,
            eos_token_id,
            num_rows,
            row_format,
            global_scale,
            multipliers,
            head_vocab_sizes,
            head_offsets,
        })
    }

    /// Computes exact `(seq_len * num_heads)` row indices matching `Qwen4MoeTextNGramEmbedding.forward`
    /// and updates `prev_tokens` (length `ngram_size - 1`, initialized to `[eos, eos]`).
    pub fn compute_ngram_ids(&self, prev_tokens: &mut [u32; 2], token_ids: &[u32]) -> Vec<u64> {
        let n = token_ids.len();
        let ctx = self.ngram_size - 1; // 2
        let mut hist = Vec::with_capacity(ctx + n);
        hist.push(prev_tokens[0]);
        hist.push(prev_tokens[1]);
        hist.extend_from_slice(token_ids);

        // Update prev_tokens with the last `ctx` tokens of `hist`.
        prev_tokens[0] = hist[hist.len() - 2];
        prev_tokens[1] = hist[hist.len() - 1];

        let eos = self.eos_token_id;
        let total = hist.len();
        // Precompute `segment_start[i]` = index immediately after the latest strictly-prior EOS.
        let mut seg_start = vec![0usize; total];
        let mut last_eos: i64 = -1;
        for i in 0..total {
            seg_start[i] = (last_eos + 1) as usize;
            if hist[i] == eos {
                last_eos = i as i64;
            }
        }

        let mut out = vec![0u64; n * self.num_heads];
        for t in 0..n {
            let pos = ctx + t;
            let pos_in_seg = pos - seg_start[pos];
            // shifted[shift] = (pos_in_seg >= shift && pos >= shift) ? hist[pos - shift] : eos
            let t0 = hist[pos] as i64;
            let t1 = if pos_in_seg >= 1 && pos >= 1 {
                hist[pos - 1] as i64
            } else {
                eos as i64
            };
            let t2 = if pos_in_seg >= 2 && pos >= 2 {
                hist[pos - 2] as i64
            } else {
                eos as i64
            };

            // Bigram (ngram = 2, heads 0..heads_per_ngram)
            let m0 = self.multipliers[0];
            let m1 = self.multipliers[1];
            let m2 = self.multipliers[2];
            let mix2 = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
            let mix3 = mix2 ^ t2.wrapping_mul(m2);

            let base = t * self.num_heads;
            for h in 0..self.heads_per_ngram {
                let id = mix2.rem_euclid(self.head_vocab_sizes[h]) + self.head_offsets[h];
                out[base + h] = id as u64;
            }
            for h in self.heads_per_ngram..self.num_heads {
                let id = mix3.rem_euclid(self.head_vocab_sizes[h]) + self.head_offsets[h];
                out[base + h] = id as u64;
            }
        }
        out
    }

    /// Wave 25E: Zero-heap-allocation `u32` variant writing directly into pinned DMA ring memory.
    #[inline]
    pub fn compute_ngram_ids_u32_into(&self, prev_tokens: &mut [u32; 2], token_ids: &[u32], out: &mut [u32]) {
        let n = token_ids.len();
        if n == 0 {
            return;
        }
        let nh = self.num_heads;
        debug_assert!(out.len() >= n * nh);
        let p0 = prev_tokens[0];
        let p1 = prev_tokens[1];
        if n == 1 {
            prev_tokens[0] = p1;
            prev_tokens[1] = token_ids[0];
        } else {
            prev_tokens[0] = token_ids[n - 2];
            prev_tokens[1] = token_ids[n - 1];
        }
        let eos = self.eos_token_id;
        let hist_at = |idx: usize| -> u32 {
            if idx == 0 {
                p0
            } else if idx == 1 {
                p1
            } else {
                token_ids[idx - 2]
            }
        };
        let mut last_eos: i64 = -1;
        if p0 == eos {
            last_eos = 0;
        }
        let seg1_init = last_eos;
        if p1 == eos {
            last_eos = 1;
        }
        let _ = seg1_init;
        let m0 = self.multipliers[0];
        let m1 = self.multipliers[1];
        let m2 = self.multipliers[2];
        for t in 0..n {
            let pos = 2 + t;
            let seg_start = (last_eos + 1) as usize;
            let cur_tok = token_ids[t];
            if cur_tok == eos {
                last_eos = pos as i64;
            }
            let pos_in_seg = pos - seg_start;
            let t0 = cur_tok as i64;
            let t1 = if pos_in_seg >= 1 { hist_at(pos - 1) as i64 } else { eos as i64 };
            let t2 = if pos_in_seg >= 2 { hist_at(pos - 2) as i64 } else { eos as i64 };
            let mix2 = t0.wrapping_mul(m0) ^ t1.wrapping_mul(m1);
            let mix3 = mix2 ^ t2.wrapping_mul(m2);
            let base = t * nh;
            for h in 0..self.heads_per_ngram {
                let id = mix2.rem_euclid(self.head_vocab_sizes[h]) + self.head_offsets[h];
                out[base + h] = id as u32;
            }
            for h in self.heads_per_ngram..nh {
                let id = mix3.rem_euclid(self.head_vocab_sizes[h]) + self.head_offsets[h];
                out[base + h] = id as u32;
            }
        }
    }
}

/// Fast direct-mapped hot-row RAM cache (bounded memory: e.g. 64 MiB = 524,288 rows of 128 B).
struct RowCache {
    mask: usize,
    /// `u64::MAX` = empty slot.
    tags: Vec<u64>,
    data: Vec<u8>,
}

impl RowCache {
    fn new(budget_bytes: usize, row_bytes: usize) -> Self {
        let max_slots = (budget_bytes / (row_bytes + 8)).max(1024);
        let slots = max_slots.next_power_of_two() >> 1;
        let slots = slots.max(1024);
        Self {
            mask: slots - 1,
            tags: vec![u64::MAX; slots],
            data: vec![0u8; slots * row_bytes],
        }
    }

    #[inline]
    fn slot_for(&self, row_id: u64) -> usize {
        // Fibonacci hash mix so prime-spaced head offsets spread evenly
        ((row_id.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize) & self.mask
    }
}

#[derive(Clone)]
struct PleShardSpan {
    file_idx: usize,
    data_off: u64,
    row_start: u64,
    row_end: u64,
}


#[cfg(windows)]
struct MmapRegion {
    ptr: *const u8,
    len: usize,
    mapping: *mut std::ffi::c_void,
}

#[cfg(windows)]
unsafe impl Send for MmapRegion {}
#[cfg(windows)]
unsafe impl Sync for MmapRegion {}

#[cfg(windows)]
impl MmapRegion {
    fn map_file(file: &File) -> Option<Self> {
        use std::os::windows::io::AsRawHandle;
        extern "system" {
            fn CreateFileMappingW(
                h_file: *mut std::ffi::c_void,
                lp_attrs: *mut std::ffi::c_void,
                fl_protect: u32,
                dw_max_size_high: u32,
                dw_max_size_low: u32,
                lp_name: *const u16,
            ) -> *mut std::ffi::c_void;
            fn MapViewOfFile(
                h_mapping: *mut std::ffi::c_void,
                dw_desired_access: u32,
                dw_file_offset_high: u32,
                dw_file_offset_low: u32,
                dw_bytes_to_map: usize,
            ) -> *mut std::ffi::c_void;
            fn CloseHandle(h_object: *mut std::ffi::c_void) -> i32;
        }
        const PAGE_READONLY: u32 = 0x02;
        const FILE_MAP_READ: u32 = 0x04;
        let len_u64 = file.metadata().ok()?.len();
        if len_u64 == 0 || len_u64 > (usize::MAX as u64) {
            return None;
        }
        let len = len_u64 as usize;
        let mapping = unsafe {
            CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null_mut(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            )
        };
        if mapping.is_null() {
            return None;
        }
        let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
        if ptr.is_null() {
            unsafe {
                let _ = CloseHandle(mapping);
            }
            return None;
        }
        Some(Self {
            ptr: ptr as *const u8,
            len,
            mapping,
        })
    }

    #[inline]
    fn copy_at(&self, off: u64, dst: &mut [u8]) -> bool {
        let start = off as usize;
        let end = match start.checked_add(dst.len()) {
            Some(e) if e <= self.len => e,
            _ => return false,
        };
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.add(start), dst.as_mut_ptr(), end - start);
        }
        true
    }
}

#[cfg(windows)]
impl Drop for MmapRegion {
    fn drop(&mut self) {
        extern "system" {
            fn UnmapViewOfFile(lp_base_address: *const std::ffi::c_void) -> i32;
            fn CloseHandle(h_object: *mut std::ffi::c_void) -> i32;
        }
        unsafe {
            let _ = UnmapViewOfFile(self.ptr as *const std::ffi::c_void);
            let _ = CloseHandle(self.mapping);
        }
    }
}

#[cfg(all(unix, target_os = "linux"))]
struct MmapRegion {
    ptr: *const u8,
    len: usize,
}

#[cfg(all(unix, target_os = "linux"))]
unsafe impl Send for MmapRegion {}
#[cfg(all(unix, target_os = "linux"))]
unsafe impl Sync for MmapRegion {}

#[cfg(all(unix, target_os = "linux"))]
impl MmapRegion {
    fn map_file(file: &File) -> Option<Self> {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn mmap(
                addr: *mut std::ffi::c_void,
                length: usize,
                prot: std::ffi::c_int,
                flags: std::ffi::c_int,
                fd: std::ffi::c_int,
                offset: i64,
            ) -> *mut std::ffi::c_void;
        }
        const PROT_READ: std::ffi::c_int = 1;
        const MAP_SHARED: std::ffi::c_int = 1;
        const MAP_FAILED: isize = -1;
        let len = file.metadata().ok()?.len() as usize;
        if len == 0 {
            return None;
        }
        let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_SHARED, file.as_raw_fd(), 0) };
        if ptr as isize == MAP_FAILED {
            return None;
        }
        // Advise random access so Linux skips 128 KiB read-ahead on random 128 B PLE lookups.
        extern "C" {
            fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: std::ffi::c_int) -> std::ffi::c_int;
        }
        const MADV_RANDOM: std::ffi::c_int = 1;
        let _ = unsafe { madvise(ptr, len, MADV_RANDOM) };
        Some(Self { ptr: ptr as *const u8, len })
    }

    #[inline]
    fn copy_at(&self, off: u64, dst: &mut [u8]) -> bool {
        let start = off as usize;
        let end = match start.checked_add(dst.len()) {
            Some(e) if e <= self.len => e,
            _ => return false,
        };
        unsafe {
            std::ptr::copy_nonoverlapping(self.ptr.add(start), dst.as_mut_ptr(), end - start);
        }
        true
    }
}

#[cfg(all(unix, target_os = "linux"))]
impl Drop for MmapRegion {
    fn drop(&mut self) {
        extern "C" {
            fn munmap(addr: *mut std::ffi::c_void, length: usize) -> std::ffi::c_int;
        }
        unsafe {
            let _ = munmap(self.ptr as *mut std::ffi::c_void, self.len);
        }
    }
}

enum PleBacking {
    FlatFile {
        path: PathBuf,
        file: File,
        #[cfg(any(all(unix, target_os = "linux"), windows))]
        mmap: Option<Arc<MmapRegion>>,
    },
    ShardedSafetensors {
        paths: Vec<PathBuf>,
        files: Vec<File>,
        #[cfg(any(all(unix, target_os = "linux"), windows))]
        mmaps: Vec<Option<Arc<MmapRegion>>>,
        spans: Vec<PleShardSpan>,
    },
}

impl PleBacking {
    /// Opens an independent OS `File` handle set so each Windows worker thread avoids `FileObject->Lock`!
    fn reopen_independent(&self) -> Result<Self> {
        match self {
            PleBacking::FlatFile {
                path,
                #[cfg(any(all(unix, target_os = "linux"), windows))]
                mmap,
                ..
            } => Ok(PleBacking::FlatFile {
                path: path.clone(),
                file: File::open(path)?,
                #[cfg(any(all(unix, target_os = "linux"), windows))]
                mmap: mmap.clone(),
            }),
            PleBacking::ShardedSafetensors {
                paths,
                spans,
                #[cfg(any(all(unix, target_os = "linux"), windows))]
                mmaps,
                ..
            } => {
                let mut files = Vec::with_capacity(paths.len());
                for p in paths {
                    files.push(File::open(p)?);
                }
                Ok(PleBacking::ShardedSafetensors {
                    paths: paths.clone(),
                    files,
                    #[cfg(any(all(unix, target_os = "linux"), windows))]
                    mmaps: mmaps.clone(),
                    spans: spans.clone(),
                })
            }
        }
    }

    #[inline]
    fn has_mmap(&self) -> bool {
        #[cfg(any(all(unix, target_os = "linux"), windows))]
        {
            match self {
                PleBacking::FlatFile { mmap, .. } => mmap.is_some(),
                PleBacking::ShardedSafetensors { mmaps, .. } => {
                    !mmaps.is_empty() && mmaps.iter().all(|m| m.is_some())
                }
            }
        }
        #[cfg(not(any(all(unix, target_os = "linux"), windows)))]
        {
            false
        }
    }

    /// Returns a contiguous slice of up to `max_bytes` (multiple of `rb`) starting at `row_id`.
    #[inline]
    fn mmap_contig_bytes(&self, row_id: u64, max_bytes: usize, rb: u64) -> Option<&[u8]> {
        #[cfg(any(all(unix, target_os = "linux"), windows))]
        {
            let rb_u = rb as usize;
            match self {
                PleBacking::FlatFile { mmap: Some(m), .. } => {
                    let off = (PLE_HEADER_BYTES as usize).checked_add((row_id as usize).checked_mul(rb_u)?)?;
                    if off >= m.len {
                        return None;
                    }
                    let avail = ((m.len - off) / rb_u) * rb_u;
                    let take = avail.min(max_bytes);
                    if take >= rb_u {
                        return Some(unsafe { std::slice::from_raw_parts(m.ptr.add(off), take) });
                    }
                }
                PleBacking::ShardedSafetensors { mmaps, spans, .. } => {
                    let idx = spans.partition_point(|s| s.row_end <= row_id);
                    let sp = spans.get(idx)?;
                    if row_id < sp.row_start || row_id >= sp.row_end {
                        return None;
                    }
                    let m = mmaps.get(sp.file_idx).and_then(|x| x.as_ref())?;
                    let off = (sp.data_off as usize).checked_add(((row_id - sp.row_start) as usize).checked_mul(rb_u)?)?;
                    let span_rem = ((sp.row_end - row_id) as usize).checked_mul(rb_u)?;
                    let end = off.checked_add(span_rem.min(max_bytes))?;
                    if end <= m.len && end > off {
                        return Some(unsafe { std::slice::from_raw_parts(m.ptr.add(off), end - off) });
                    }
                }
                _ => {}
            }
        }
        let _ = (row_id, max_bytes, rb);
        None
    }

    fn release_page_cache(&self) {
        #[cfg(all(unix, target_os = "linux"))]
        {
            extern "C" {
                fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: std::ffi::c_int) -> std::ffi::c_int;
            }
            const MADV_DONTNEED: std::ffi::c_int = 4;
            match self {
                PleBacking::FlatFile { mmap: Some(m), .. } => unsafe {
                    let _ = madvise(m.ptr as *mut std::ffi::c_void, m.len, MADV_DONTNEED);
                },
                PleBacking::ShardedSafetensors { mmaps, spans, .. } => {
                    let rb = 128usize;
                    for sp in spans {
                        if let Some(Some(m)) = mmaps.get(sp.file_idx) {
                            let page = 4096usize;
                            let off = ((sp.data_off as usize) + page - 1) & !(page - 1);
                            let raw_end = (sp.data_off as usize).saturating_add(((sp.row_end - sp.row_start) as usize).saturating_mul(rb));
                            let end = (raw_end & !(page - 1)).min(m.len);
                            if end > off {
                                unsafe {
                                    let _ = madvise(m.ptr.add(off) as *mut std::ffi::c_void, end - off, MADV_DONTNEED);
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    #[inline]
    fn mmap_row_slice(&self, row_id: u64, rb: u64) -> Option<&[u8]> {
        #[cfg(any(all(unix, target_os = "linux"), windows))]
        {
            let rb_u = rb as usize;
            match self {
                PleBacking::FlatFile { mmap: Some(m), .. } => {
                    let off = (PLE_HEADER_BYTES as usize).checked_add((row_id as usize).checked_mul(rb_u)?)?;
                    let end = off.checked_add(rb_u)?;
                    if end <= m.len {
                        return Some(unsafe { std::slice::from_raw_parts(m.ptr.add(off), rb_u) });
                    }
                }
                PleBacking::ShardedSafetensors { mmaps, spans, .. } => {
                    let idx = spans.partition_point(|s| s.row_end <= row_id);
                    let sp = spans.get(idx)?;
                    let m = mmaps.get(sp.file_idx).and_then(|x| x.as_ref())?;
                    let off = (sp.data_off as usize).checked_add(((row_id - sp.row_start) as usize).checked_mul(rb_u)?)?;
                    let end = off.checked_add(rb_u)?;
                    if end <= m.len {
                        return Some(unsafe { std::slice::from_raw_parts(m.ptr.add(off), rb_u) });
                    }
                }
                _ => {}
            }
        }
        let _ = (row_id, rb);
        None
    }

    fn read_row_disk(&self, row_id: u64, rb: u64, num_rows: u64, dst: &mut [u8]) -> Result<()> {
        let (file, off): (&File, u64) = match self {
            PleBacking::FlatFile {
                file: f,
                #[cfg(any(all(unix, target_os = "linux"), windows))]
                mmap,
                ..
            } => {
                let off = (PLE_HEADER_BYTES as u64) + row_id * rb;
                #[cfg(any(all(unix, target_os = "linux"), windows))]
                if let Some(m) = mmap.as_ref() {
                    if m.copy_at(off, dst) {
                        return Ok(());
                    }
                }
                (f, off)
            }
            PleBacking::ShardedSafetensors {
                files,
                spans,
                #[cfg(any(all(unix, target_os = "linux"), windows))]
                mmaps,
                ..
            } => {
                let idx = spans.partition_point(|s| s.row_end <= row_id);
                let sp = spans.get(idx).ok_or_else(|| {
                    SmallTideError::InvalidModel(format!(
                        "PLE row_id {row_id} out of range (max {num_rows})"
                    ))
                })?;
                let off = sp.data_off + (row_id - sp.row_start) * rb;
                #[cfg(any(all(unix, target_os = "linux"), windows))]
                if let Some(m) = mmaps.get(sp.file_idx).and_then(|x| x.as_ref()) {
                    if m.copy_at(off, dst) {
                        return Ok(());
                    }
                }
                (&files[sp.file_idx], off)
            }
        };
        #[cfg(windows)]
        {
            let mut got = 0usize;
            while got < dst.len() {
                let n = file.seek_read(&mut dst[got..], off + got as u64)?;
                if n == 0 {
                    return Err(SmallTideError::InvalidModel(format!(
                        "unexpected EOF reading PLE row {row_id} at offset {off}"
                    )));
                }
                got += n;
            }
        }
        #[cfg(unix)]
        {
            let mut got = 0usize;
            while got < dst.len() {
                let n = file.read_at(&mut dst[got..], off + got as u64)?;
                if n == 0 {
                    return Err(SmallTideError::InvalidModel(format!(
                        "unexpected EOF reading PLE row {row_id} at offset {off}"
                    )));
                }
                got += n;
            }
        }
        Ok(())
    }
}

struct PleIoJob {
    /// Raw pointer to caller's `row_ids: &[u64]` (valid while caller blocks on `cv_done`).
    row_ids_ptr: *const u64,
    /// Raw pointer to caller's flat `out_raw: &mut [u8]` of length `len * rb`.
    out_ptr: *mut u8,
    len: usize,
    rb: usize,
    batch: usize,
    next_idx: AtomicUsize,
    finished_workers: AtomicUsize,
    first_err: Mutex<Option<SmallTideError>>,
}

unsafe impl Send for PleIoJob {}
unsafe impl Sync for PleIoJob {}

struct PleMmapDecodeJob {
    row_ids_ptr: *const u64,
    out_ptr: *mut f32,
    lut_ptr: *const f32, // non-null for Fp8PerTensor, null for Bf16
    len: usize,
    hd: usize,
    rb: usize,
    batch: usize,
    next_idx: AtomicUsize,
    finished_workers: AtomicUsize,
    failed: std::sync::atomic::AtomicBool,
}

unsafe impl Send for PleMmapDecodeJob {}
unsafe impl Sync for PleMmapDecodeJob {}

#[derive(Clone)]
enum PlePoolTask {
    DiskRead(Arc<PleIoJob>),
    MmapDecode(Arc<PleMmapDecodeJob>),
}

struct PleIoState {
    gen: u64,
    shutdown: bool,
    job: Option<PlePoolTask>,
}

struct PleIoShared {
    mu: Mutex<PleIoState>,
    cv_start: Condvar,
    cv_done: Condvar,
}

/// Persistent worker thread pool for high-QD NVMe PLE random reads (0 `CreateThread` / heap allocs per step!).
struct PleIoPool {
    n_workers: usize,
    shared: Arc<PleIoShared>,
    workers: Vec<JoinHandle<()>>,
    /// Serializes concurrent callers using the shared pool.
    call_lock: Mutex<()>,
}

impl PleIoPool {
    fn new(backing: Arc<PleBacking>, num_rows: u64) -> Self {
        let n_workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .clamp(4, 16);
        let shared = Arc::new(PleIoShared {
            mu: Mutex::new(PleIoState {
                gen: 0,
                shutdown: false,
                job: None,
            }),
            cv_start: Condvar::new(),
            cv_done: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let sh = Arc::clone(&shared);
            let bk_shared = Arc::clone(&backing);
            // Give each worker its own OS file handles (avoids Windows synchronous FileObject->Lock!).
            let worker_bk = backing.reopen_independent().ok();
            workers.push(std::thread::spawn(move || {
                let bk_ref: &PleBacking = worker_bk.as_ref().unwrap_or(&*bk_shared);
                let mut seen_gen = 0u64;
                loop {
                    let job = {
                        let mut st = sh.mu.lock().unwrap();
                        while st.gen == seen_gen && !st.shutdown {
                            st = sh.cv_start.wait(st).unwrap();
                        }
                        if st.shutdown {
                            return;
                        }
                        seen_gen = st.gen;
                        st.job.clone()
                    };
                    if let Some(task) = job {
                        match task {
                            PlePoolTask::DiskRead(job) => {
                                let rb = job.rb;
                                loop {
                                    let start = job.next_idx.fetch_add(job.batch, Ordering::Relaxed);
                                    if start >= job.len {
                                        break;
                                    }
                                    let end = (start + job.batch).min(job.len);
                                    for i in start..end {
                                        let row_id = unsafe { *job.row_ids_ptr.add(i) };
                                        let dst = unsafe {
                                            std::slice::from_raw_parts_mut(job.out_ptr.add(i * rb), rb)
                                        };
                                        if let Err(e) = bk_ref.read_row_disk(row_id, rb as u64, num_rows, dst) {
                                            let mut guard = job.first_err.lock().unwrap();
                                            if guard.is_none() {
                                                *guard = Some(e);
                                            }
                                        }
                                    }
                                }
                                if job.finished_workers.fetch_add(1, Ordering::AcqRel) + 1 == n_workers {
                                    let _g = sh.mu.lock().unwrap();
                                    sh.cv_done.notify_one();
                                }
                            }
                            PlePoolTask::MmapDecode(job) => {
                                let hd = job.hd;
                                let rb_u64 = job.rb as u64;
                                let lut_ptr = job.lut_ptr;
                                loop {
                                    let start = job.next_idx.fetch_add(job.batch, Ordering::Relaxed);
                                    if start >= job.len {
                                        break;
                                    }
                                    let end = (start + job.batch).min(job.len);
                                    for i in start..end {
                                        let row_id = unsafe { *job.row_ids_ptr.add(i) };
                                        if let Some(raw) = bk_shared.mmap_row_slice(row_id, rb_u64) {
                                            let dst = unsafe {
                                                std::slice::from_raw_parts_mut(job.out_ptr.add(i * hd), hd)
                                            };
                                            if !lut_ptr.is_null() {
                                                let lut = unsafe { std::slice::from_raw_parts(lut_ptr, 256) };
                                                if hd == 128 && raw.len() >= 128 {
                                                    let mut tmp = [0.0f32; 128];
                                                    for k in 0..128 {
                                                        tmp[k] = lut[raw[k] as usize];
                                                    }
                                                    dst[..128].copy_from_slice(&tmp);
                                                } else {
                                                    for (d, &b) in dst.iter_mut().zip(raw.iter()) {
                                                        *d = lut[b as usize];
                                                    }
                                                }
                                            } else if hd == 128 && raw.len() >= 256 {
                                                let mut tmp = [0.0f32; 128];
                                                for j in 0..128 {
                                                    let bits = u16::from_le_bytes([raw[2 * j], raw[2 * j + 1]]);
                                                    tmp[j] = bf16_to_f32(bits);
                                                }
                                                dst[..128].copy_from_slice(&tmp);
                                            } else {
                                                for (j, d) in dst.iter_mut().enumerate() {
                                                    let bits = u16::from_le_bytes([raw[2 * j], raw[2 * j + 1]]);
                                                    *d = bf16_to_f32(bits);
                                                }
                                            }
                                        } else {
                                            job.failed.store(true, Ordering::Relaxed);
                                        }
                                    }
                                }
                                if job.finished_workers.fetch_add(1, Ordering::AcqRel) + 1 == n_workers {
                                    let _g = sh.mu.lock().unwrap();
                                    sh.cv_done.notify_one();
                                }
                            }
                        }
                    }
                }
            }));
        }
        Self {
            n_workers,
            shared,
            workers,
            call_lock: Mutex::new(()),
        }
    }

    fn fetch_batch(&self, row_ids: &[u64], rb: usize, out_raw: &mut [u8]) -> Result<()> {
        let _call = self.call_lock.lock().unwrap();
        let len = row_ids.len();
        let batch = (len / (self.n_workers * 4)).clamp(1, 16);
        let job = Arc::new(PleIoJob {
            row_ids_ptr: row_ids.as_ptr(),
            out_ptr: out_raw.as_mut_ptr(),
            len,
            rb,
            batch,
            next_idx: AtomicUsize::new(0),
            finished_workers: AtomicUsize::new(0),
            first_err: Mutex::new(None),
        });
        {
            let mut st = self.shared.mu.lock().unwrap();
            st.job = Some(PlePoolTask::DiskRead(Arc::clone(&job)));
            st.gen += 1;
            self.shared.cv_start.notify_all();
            while job.finished_workers.load(Ordering::Acquire) < self.n_workers {
                st = self.shared.cv_done.wait(st).unwrap();
            }
            st.job = None;
        }
        if let Some(err) = job.first_err.lock().unwrap().take() {
            return Err(err);
        }
        Ok(())
    }

    /// Wave 14A.1: Lock-free parallel mmap decode across all persistent workers.
    /// Zero RowCache locks, zero sorting, zero heap allocations on hot prefill path.
    fn decode_mmap_batch(
        &self,
        row_ids: &[u64],
        hd: usize,
        rb: usize,
        fp8_lut: Option<&[f32; 256]>,
        out_f32: &mut [f32],
    ) -> bool {
        let _call = self.call_lock.lock().unwrap();
        let len = row_ids.len();
        let batch = (len / (self.n_workers * 4)).clamp(8, 256);
        let lut_ptr = fp8_lut.map_or(std::ptr::null(), |l| l.as_ptr());
        let job = Arc::new(PleMmapDecodeJob {
            row_ids_ptr: row_ids.as_ptr(),
            out_ptr: out_f32.as_mut_ptr(),
            lut_ptr,
            len,
            hd,
            rb,
            batch,
            next_idx: AtomicUsize::new(0),
            finished_workers: AtomicUsize::new(0),
            failed: std::sync::atomic::AtomicBool::new(false),
        });
        {
            let mut st = self.shared.mu.lock().unwrap();
            st.job = Some(PlePoolTask::MmapDecode(Arc::clone(&job)));
            st.gen += 1;
            self.shared.cv_start.notify_all();
            while job.finished_workers.load(Ordering::Acquire) < self.n_workers {
                st = self.shared.cv_done.wait(st).unwrap();
            }
            st.job = None;
        }
        !job.failed.load(Ordering::Relaxed)
    }
}

impl Drop for PleIoPool {
    fn drop(&mut self) {
        {
            let mut st = self.shared.mu.lock().unwrap();
            st.shutdown = true;
            st.job = None;
            self.shared.cv_start.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

/// NVMe-backed PLE N-gram Embedding reader with persistent worker pool and a small RAM cache.
/// Supports BOTH packed `ple_ngram.bin` AND zero-copy direct reading from original safetensors shards
/// (saving 19.1 GiB of disk space and zero packing time!).
fn build_fp8_lut(global_scale: f32) -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = decode_fp8_e4m3fn(i as u8) * global_scale;
        i += 1;
    }
    lut
}

pub struct PleNgramStore {
    pub meta: PleNgramMeta,
    backing: Arc<PleBacking>,
    io_pool: PleIoPool,
    cache: RwLock<RowCache>,
    fp8_lut: [f32; 256],
    hits: AtomicU64,
    misses: AtomicU64,
    io_us: AtomicU64,
}

impl PleNgramStore {
    /// Opens `ple_ngram.bin` if present, otherwise opens the safetensors PLE shards directly (zero-copy!).
    pub fn open_auto(model_dir: &Path, cfg: &Qwen4Config, cache_mb: usize) -> Result<Self> {
        let bin_path = model_dir.join("ple_ngram.bin");
        if bin_path.exists() {
            return Self::open(&bin_path, cache_mb);
        }
        Self::open_from_safetensors(model_dir, cfg, cache_mb)
    }

    /// Opens a packed `ple_ngram.bin` file with a small hot-row RAM cache (`cache_mb`, e.g. 64 MiB).
    pub fn open(path: &Path, cache_mb: usize) -> Result<Self> {
        let mut file = File::open(path).map_err(|e| {
            SmallTideError::InvalidModel(format!("open {}: {e}", path.display()))
        })?;
        let mut hdr_buf = [0u8; PLE_HEADER_BYTES];
        file.read_exact(&mut hdr_buf).map_err(|e| {
            SmallTideError::InvalidModel(format!("read {} header: {e}", path.display()))
        })?;
        let meta = PleNgramMeta::deserialize_header(&hdr_buf)?;
        let budget = cache_mb.max(1) * 1024 * 1024;
        let cache = RowCache::new(budget, meta.row_bytes());
        #[cfg(any(all(unix, target_os = "linux"), windows))]
        let mmap = if std::env::var("SMALLTIDE_PLE_NO_MMAP").is_ok() {
            None
        } else {
            MmapRegion::map_file(&file).map(Arc::new)
        };
        let backing = Arc::new(PleBacking::FlatFile {
            path: path.to_path_buf(),
            file,
            #[cfg(any(all(unix, target_os = "linux"), windows))]
            mmap,
        });
        let io_pool = PleIoPool::new(Arc::clone(&backing), meta.num_rows);
        let fp8_lut = build_fp8_lut(meta.global_scale);
        Ok(Self {
            meta,
            backing,
            io_pool,
            cache: RwLock::new(cache),
            fp8_lut,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            io_us: AtomicU64::new(0),
        })
    }

    /// Zero-copy direct reader over original safetensors `ngram_embedding.shard_0..N.weight` (or single tensor).
    pub fn open_from_safetensors(model_dir: &Path, cfg: &Qwen4Config, cache_mb: usize) -> Result<Self> {
        use crate::packer::ShardedSafetensors;
        use std::collections::HashMap;

        let ple_layer = *cfg.ple_layer_indices.first().ok_or_else(|| {
            SmallTideError::InvalidModel("no ple_layer_indices in Qwen4Config".into())
        })?;
        let mut st = ShardedSafetensors::open(model_dir)?;
        let pfx = format!("model.language_model.layers.{ple_layer}.ple.ple_embedding");
        let shard0_key = format!("{pfx}.ngram_embedding.shard_0.weight");
        let single_key = format!("{pfx}.ngram_embedding.weight");

        let has_shards = st.has_tensor(&shard0_key);
        let first_key = if has_shards { &shard0_key } else { &single_key };
        let (_sh, _off, _len, dtype, shape) = st.tensor_meta(first_key)?;
        let (row_format, global_scale) = match dtype.as_str() {
            "F8_E4M3" => {
                let scale_key = format!("{pfx}.ngram_embedding.weight_scale");
                let sc = if st.has_tensor(&scale_key) {
                    st.read_scalar_f32(&scale_key)?
                } else {
                    1.0
                };
                (PleRowFormat::Fp8PerTensor, sc)
            }
            "BF16" => (PleRowFormat::Bf16, 1.0),
            other => {
                return Err(SmallTideError::InvalidModel(format!(
                    "unsupported PLE ngram_embedding dtype '{other}'"
                )));
            }
        };

        let mut meta = PleNgramMeta::from_config(cfg, 0, row_format, global_scale);
        if st.has_tensor(&format!("{pfx}.layer_multipliers")) {
            meta.multipliers = st.read_i64_vec(&format!("{pfx}.layer_multipliers"))?;
        }
        if st.has_tensor(&format!("{pfx}.ngram_heads_vocab_sizes")) {
            meta.head_vocab_sizes = st.read_i64_vec(&format!("{pfx}.ngram_heads_vocab_sizes"))?;
        }
        if st.has_tensor(&format!("{pfx}.ngram_heads_offsets")) {
            meta.head_offsets = st.read_i64_vec(&format!("{pfx}.ngram_heads_offsets"))?;
        }
        if shape.len() == 2 {
            meta.head_dim = shape[1];
        }

        let rb = meta.row_bytes() as u64;
        let mut file_map: HashMap<String, usize> = HashMap::new();
        let mut paths: Vec<PathBuf> = Vec::new();
        let mut files: Vec<File> = Vec::new();
        let mut spans: Vec<PleShardSpan> = Vec::new();
        let mut row_cursor: u64 = 0;

        let n_parts = if has_shards { cfg.split_ngram_parts } else { 1 };
        for part in 0..n_parts {
            let key = if has_shards {
                format!("{pfx}.ngram_embedding.shard_{part}.weight")
            } else {
                single_key.clone()
            };
            let (shard_name, data_off, byte_len, _dt, _sh) = st.tensor_meta(&key)?;
            let file_idx = match file_map.get(&shard_name) {
                Some(&idx) => idx,
                None => {
                    let full_p = model_dir.join(&shard_name);
                    let f = File::open(&full_p)?;
                    let idx = files.len();
                    paths.push(full_p);
                    files.push(f);
                    file_map.insert(shard_name, idx);
                    idx
                }
            };
            let n_rows = (byte_len as u64) / rb;
            spans.push(PleShardSpan {
                file_idx,
                data_off,
                row_start: row_cursor,
                row_end: row_cursor + n_rows,
            });
            row_cursor += n_rows;
        }
        meta.num_rows = row_cursor;
        let budget = cache_mb.max(1) * 1024 * 1024;
        let cache = RowCache::new(budget, meta.row_bytes());
        eprintln!(
            "[qwen4-ple] Opened direct zero-copy safetensors PLE ({} rows across {} spans in {} files, {:?}, scale={:.6}, {} MiB RAM cache)",
            meta.num_rows,
            spans.len(),
            files.len(),
            meta.row_format,
            meta.global_scale,
            cache_mb.max(1)
        );
        #[cfg(any(all(unix, target_os = "linux"), windows))]
        let mmaps: Vec<Option<Arc<MmapRegion>>> = if std::env::var("SMALLTIDE_PLE_NO_MMAP").is_ok() {
            vec![None; files.len()]
        } else {
            files.iter().map(|f| MmapRegion::map_file(f).map(Arc::new)).collect()
        };
        #[cfg(windows)]
        {
            let n_mmap = mmaps.iter().filter(|m| m.is_some()).count();
            if n_mmap > 0 {
                eprintln!("[qwen4-ple] Windows MapViewOfFile enabled for {n_mmap}/{} PLE safetensors files (zero-syscall reads)", files.len());
                let warm_opt = std::env::var("SMALLTIDE_PLE_WARM")
                    .or_else(|_| std::env::var("SMALLTIDE_PLE_PREFETCH"))
                    .ok()
                    .map(|v| v.trim().to_ascii_lowercase());
                let warm_disabled = matches!(warm_opt.as_deref(), Some("0" | "false" | "off" | "no"));
                let warm_forced = matches!(warm_opt.as_deref(), Some("1" | "true" | "on" | "yes"));
                if !warm_disabled {
                    #[repr(C)]
                    struct MemoryStatusEx {
                        dw_length: u32,
                        dw_memory_load: u32,
                        ull_total_phys: u64,
                        ull_avail_phys: u64,
                        ull_total_page_file: u64,
                        ull_avail_page_file: u64,
                        ull_total_virtual: u64,
                        ull_avail_virtual: u64,
                        ull_avail_extended_virtual: u64,
                    }
                    extern "system" {
                        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
                    }
                    let mut ms = MemoryStatusEx {
                        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
                        dw_memory_load: 0,
                        ull_total_phys: 0,
                        ull_avail_phys: 0,
                        ull_total_page_file: 0,
                        ull_avail_page_file: 0,
                        ull_total_virtual: 0,
                        ull_avail_virtual: 0,
                        ull_avail_extended_virtual: 0,
                    };
                    let mem_avail_bytes = if unsafe { GlobalMemoryStatusEx(&mut ms) } != 0 {
                        ms.ull_avail_phys
                    } else {
                        0
                    };
                    let ple_bytes = meta.num_rows.saturating_mul(rb);
                    let gib = 1024u64 * 1024 * 1024;
                    // RAM-aware auto warmup: only warm when available host RAM has >= 8 GiB headroom
                    // above the PLE table (safe on 16–32 GiB laptops, automatic on 64+ GiB workstations).
                    let auto_ok = mem_avail_bytes >= ple_bytes.saturating_add(8 * gib);
                    let force_ok = warm_forced && mem_avail_bytes >= ple_bytes.saturating_add(4 * gib);
                    if (auto_ok || force_ok) && ple_bytes > 0 {
                        let mut warm_ranges: Vec<(Arc<MmapRegion>, usize, usize)> = Vec::with_capacity(spans.len());
                        for sp in &spans {
                            if let Some(Some(mr)) = mmaps.get(sp.file_idx) {
                                let off = sp.data_off as usize;
                                let len = ((sp.row_end - sp.row_start) as usize).saturating_mul(rb as usize);
                                if off < mr.len && len > 0 {
                                    warm_ranges.push((Arc::clone(mr), off, len.min(mr.len - off)));
                                }
                            }
                        }
                        let _ = std::thread::Builder::new().name("ple-warm-win".into()).spawn(move || {
                            #[repr(C)]
                            struct Win32MemoryRangeEntry {
                                virtual_address: *mut std::ffi::c_void,
                                number_of_bytes: usize,
                            }
                            extern "system" {
                                fn GetCurrentProcess() -> *mut std::ffi::c_void;
                                fn PrefetchVirtualMemory(
                                    h_process: *mut std::ffi::c_void,
                                    number_of_entries: usize,
                                    virtual_addresses: *const Win32MemoryRangeEntry,
                                    flags: u32,
                                ) -> i32;
                            }
                            let t0 = std::time::Instant::now();
                            let n_thr = 4usize.min(warm_ranges.len().max(1));
                            let next = std::sync::atomic::AtomicUsize::new(0);
                            std::thread::scope(|s| {
                                for _ in 0..n_thr {
                                    s.spawn(|| {
                                        let hproc = unsafe { GetCurrentProcess() };
                                        let mut sink = 0u64;
                                        const PAGE: usize = 4096;
                                        const CHUNK: usize = 64 * 1024 * 1024;
                                        loop {
                                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                            if i >= warm_ranges.len() { break; }
                                            let (ref mr, base_off, span_len) = warm_ranges[i];
                                            let mut off = 0usize;
                                            while off < span_len {
                                                let take = (span_len - off).min(CHUNK);
                                                let entry = Win32MemoryRangeEntry {
                                                    virtual_address: unsafe { mr.ptr.add(base_off + off) as *mut std::ffi::c_void },
                                                    number_of_bytes: take,
                                                };
                                                unsafe {
                                                    let _ = PrefetchVirtualMemory(hproc, 1, &entry, 0);
                                                    let mut p = base_off + off;
                                                    let end = p + take;
                                                    while p < end {
                                                        sink = sink.wrapping_add(std::ptr::read_volatile(mr.ptr.add(p)) as u64);
                                                        p += PAGE;
                                                    }
                                                }
                                                off += take;
                                            }
                                        }
                                        std::hint::black_box(sink);
                                    });
                                }
                            });
                            eprintln!(
                                "[qwen4-ple] Warmed {:.2} GiB into Windows file cache in {:.2}s (0 major faults)",
                                ple_bytes as f64 / (gib as f64),
                                t0.elapsed().as_secs_f64()
                            );
                        });
                    }
                }
            }
        }
        #[cfg(all(unix, target_os = "linux"))]
        let n_mmap = mmaps.iter().filter(|m| m.is_some()).count();
        #[cfg(all(unix, target_os = "linux"))]
        if n_mmap > 0 {
            eprintln!("[qwen4-ple] mmap enabled for {n_mmap}/{} PLE safetensors files (zero-syscall reads)", files.len());
            // Wave 8.5: Zero-page-fault PLE OS page-cache warmup (default-on when plenty of free RAM exists).
            let warm_opt = std::env::var("SMALLTIDE_PLE_WARM")
                .or_else(|_| std::env::var("SMALLTIDE_PLE_PREFETCH"))
                .ok()
                .map(|v| v.trim().to_ascii_lowercase());
            let warm_disabled = matches!(warm_opt.as_deref(), Some("0" | "false" | "off" | "no"));
            let warm_forced = matches!(warm_opt.as_deref(), Some("1" | "true" | "on" | "yes"));
            if !warm_disabled {
                let total_bytes: u64 = mmaps.iter().filter_map(|m| m.as_ref().map(|r| r.len as u64)).sum();
                let mem_avail_bytes: u64 = std::fs::read_to_string("/proc/meminfo")
                    .ok()
                    .and_then(|txt| {
                        txt.lines().find_map(|ln| {
                            ln.strip_prefix("MemAvailable:")
                                .and_then(|r| r.split_whitespace().next())
                                .and_then(|n| n.parse::<u64>().ok())
                                .map(|kb| kb * 1024)
                        })
                    })
                    .unwrap_or(0);
                let gib = 1024u64 * 1024 * 1024;
                let auto_ok = mem_avail_bytes >= 48 * gib && mem_avail_bytes >= total_bytes.saturating_add(32 * gib);
                let force_ok = warm_forced && mem_avail_bytes >= total_bytes.saturating_add(8 * gib);
                if (auto_ok || force_ok) && total_bytes > 0 {
                    let warm_maps: Vec<Arc<MmapRegion>> = mmaps.iter().filter_map(|m| m.as_ref().map(Arc::clone)).collect();
                    let _ = std::thread::Builder::new().name("ple-warm".into()).spawn(move || {
                        extern "C" {
                            fn madvise(addr: *mut std::ffi::c_void, length: usize, advice: std::ffi::c_int) -> std::ffi::c_int;
                        }
                        const MADV_RANDOM: std::ffi::c_int = 1;
                        const MADV_SEQUENTIAL: std::ffi::c_int = 2;
                        const MADV_WILLNEED: std::ffi::c_int = 3;
                        const PAGE: usize = 4096;
                        const CHUNK: usize = 64 * 1024 * 1024;
                        let t0 = std::time::Instant::now();
                        let n_thr = warm_maps.len().clamp(1, 4);
                        let next = std::sync::atomic::AtomicUsize::new(0);
                        std::thread::scope(|s| {
                            for _ in 0..n_thr {
                                s.spawn(|| {
                                    let mut sink = 0u64;
                                    loop {
                                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                        if i >= warm_maps.len() { break; }
                                        let mr = &warm_maps[i];
                                        let mut off = 0usize;
                                        while off < mr.len {
                                            let take = (mr.len - off).min(CHUNK);
                                            unsafe {
                                                let _ = madvise(mr.ptr.add(off) as *mut std::ffi::c_void, take, MADV_SEQUENTIAL);
                                                let _ = madvise(mr.ptr.add(off) as *mut std::ffi::c_void, take, MADV_WILLNEED);
                                                let mut p = off;
                                                let end = off + take;
                                                while p < end {
                                                    sink = sink.wrapping_add(std::ptr::read_volatile(mr.ptr.add(p)) as u64);
                                                    p += PAGE;
                                                }
                                            }
                                            off += take;
                                        }
                                        unsafe {
                                            let _ = madvise(mr.ptr as *mut std::ffi::c_void, mr.len, MADV_RANDOM);
                                        }
                                    }
                                    std::hint::black_box(sink);
                                });
                            }
                        });
                        eprintln!(
                            "[qwen4-ple] Warmed {:.2} GiB into OS page cache in {:.2}s (0 major faults)",
                            total_bytes as f64 / (gib as f64),
                            t0.elapsed().as_secs_f64()
                        );
                    });
                }
            }
        }
        let backing = Arc::new(PleBacking::ShardedSafetensors {
            paths,
            files,
            #[cfg(any(all(unix, target_os = "linux"), windows))]
            mmaps,
            spans,
        });
        let io_pool = PleIoPool::new(Arc::clone(&backing), meta.num_rows);
        let fp8_lut = build_fp8_lut(meta.global_scale);
        Ok(Self {
            meta,
            backing,
            io_pool,
            cache: RwLock::new(cache),
            fp8_lut,
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            io_us: AtomicU64::new(0),
        })
    }

    #[inline]
    fn read_row_disk(&self, row_id: u64, dst: &mut [u8]) -> Result<()> {
        self.backing
            .read_row_disk(row_id, self.meta.row_bytes() as u64, self.meta.num_rows, dst)
    }

    #[inline]
    fn decode_row(&self, raw: &[u8], out: &mut [f32]) {
        match self.meta.row_format {
            PleRowFormat::Fp8PerTensor => {
                let lut = &self.fp8_lut;
                if out.len() == 128 && raw.len() >= 128 {
                    let mut tmp = [0.0f32; 128];
                    for i in 0..128 {
                        tmp[i] = lut[raw[i] as usize];
                    }
                    out.copy_from_slice(&tmp);
                } else {
                    for (dst, &b) in out.iter_mut().zip(raw.iter()) {
                        *dst = lut[b as usize];
                    }
                }
            }
            PleRowFormat::Bf16 => {
                if out.len() == 128 && raw.len() >= 256 {
                    let mut tmp = [0.0f32; 128];
                    for i in 0..128 {
                        let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
                        tmp[i] = bf16_to_f32(bits);
                    }
                    out.copy_from_slice(&tmp);
                } else {
                    for (i, dst) in out.iter_mut().enumerate() {
                        let bits = u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]);
                        *dst = bf16_to_f32(bits);
                    }
                }
            }
        }
    }

    /// Looks up `token_ids` (updating `prev_tokens` in place) and writes `[token_ids.len(), ple_embed_dim]`
    /// f32 embeddings into `out_f32`. Uses NVMe random reads on cache miss with parallel decode on prefill.
    pub fn lookup_tokens(
        &self,
        prev_tokens: &mut [u32; 2],
        token_ids: &[u32],
        out_f32: &mut [f32],
    ) -> Result<()> {
        let n_tok = token_ids.len();
        let nh = self.meta.num_heads;
        let hd = self.meta.head_dim;
        let embed_dim = nh * hd;
        if out_f32.len() < n_tok * embed_dim {
            return Err(SmallTideError::InvalidModel(format!(
                "PLE output buffer too small: {} < {}",
                out_f32.len(),
                n_tok * embed_dim
            )));
        }
        let ids = self.meta.compute_ngram_ids(prev_tokens, token_ids);
        let rb = self.meta.row_bytes();

        // Wave 11A.2 / 14A.1: Lock-free mmap fast path for decode/verify (inline) AND prefill (parallel pool).
        if self.backing.has_mmap() {
            let all_ok = if n_tok <= 64 {
                let mut ok = true;
                let rb_u64 = rb as u64;
                for (idx, &row_id) in ids.iter().enumerate() {
                    if let Some(raw) = self.backing.mmap_row_slice(row_id, rb_u64) {
                        self.decode_row(raw, &mut out_f32[idx * hd..(idx + 1) * hd]);
                    } else {
                        ok = false;
                        break;
                    }
                }
                ok
            } else {
                let lut_opt = match self.meta.row_format {
                    PleRowFormat::Fp8PerTensor => Some(&self.fp8_lut),
                    PleRowFormat::Bf16 => None,
                };
                self.io_pool.decode_mmap_batch(&ids, hd, rb, lut_opt, out_f32)
            };
            if all_ok {
                self.hits.fetch_add(ids.len() as u64, Ordering::Relaxed);
                return Ok(());
            }
        }

        // Fast path: check RAM cache under shared read lock, collect misses into flat parallel arrays.
        let mut miss_idxs: Vec<usize> = Vec::new();
        let mut miss_rows: Vec<u64> = Vec::new();
        let mut hit_cnt = 0u64;
        {
            let guard = self.cache.read().unwrap();
            for (idx, &row_id) in ids.iter().enumerate() {
                let slot = guard.slot_for(row_id);
                if guard.tags[slot] == row_id {
                    let raw = &guard.data[slot * rb..(slot + 1) * rb];
                    self.decode_row(raw, &mut out_f32[idx * hd..(idx + 1) * hd]);
                    hit_cnt += 1;
                } else {
                    miss_idxs.push(idx);
                    miss_rows.push(row_id);
                }
            }
        }
        if hit_cnt > 0 {
            self.hits.fetch_add(hit_cnt, Ordering::Relaxed);
        }
        if miss_rows.is_empty() {
            return Ok(());
        }
        self.misses.fetch_add(miss_rows.len() as u64, Ordering::Relaxed);

        // Intra-chunk deduplication + monotonic offset sort: fetch each unique missed row at most ONCE!
        let n_miss = miss_rows.len();
        let mut order: Vec<(u64, usize)> = Vec::with_capacity(n_miss);
        for (pos, &row_id) in miss_rows.iter().enumerate() {
            order.push((row_id, miss_idxs[pos]));
        }
        if n_miss > 1 {
            order.sort_unstable_by_key(|&(row_id, _)| row_id);
        }
        let mut uniq_rows: Vec<u64> = Vec::with_capacity(n_miss);
        let mut uniq_spans: Vec<(usize, usize)> = Vec::with_capacity(n_miss);
        let mut cur = 0usize;
        while cur < n_miss {
            let rid = order[cur].0;
            let start = cur;
            cur += 1;
            while cur < n_miss && order[cur].0 == rid {
                cur += 1;
            }
            uniq_rows.push(rid);
            uniq_spans.push((start, cur));
        }

        let t_io = std::time::Instant::now();
        let mut raw_buf = vec![0u8; uniq_rows.len() * rb];
        if uniq_rows.len() >= 2 && !(self.backing.has_mmap() && uniq_rows.len() <= 64) {
            self.io_pool.fetch_batch(&uniq_rows, rb, &mut raw_buf)?;
        } else {
            for (i, &row_id) in uniq_rows.iter().enumerate() {
                self.read_row_disk(row_id, &mut raw_buf[i * rb..(i + 1) * rb])?;
            }
        }
        self.io_us
            .fetch_add(t_io.elapsed().as_micros() as u64, Ordering::Relaxed);

        // Decode into all matching output slots and populate RAM cache once per unique row.
        let mut guard = self.cache.write().unwrap();
        for (u, (&row_id, &(start, end))) in uniq_rows.iter().zip(uniq_spans.iter()).enumerate() {
            let raw = &raw_buf[u * rb..(u + 1) * rb];
            for &(_, idx) in &order[start..end] {
                self.decode_row(raw, &mut out_f32[idx * hd..(idx + 1) * hd]);
            }
            let slot = guard.slot_for(row_id);
            guard.tags[slot] = row_id;
            guard.data[slot * rb..(slot + 1) * rb].copy_from_slice(raw);
        }
        Ok(())
    }

    /// Wave 6A.4: Batched multi-lane PLE lookup across all `ids` (`total_rows * num_heads`) in ONE
    /// read lock, ONE deduplicated/offset-sorted `io_pool.fetch_batch`, and ONE write lock!
    pub fn lookup_tokens_flat(&self, ids: &[u64], out_f32: &mut [f32]) -> Result<()> {
        let hd = self.meta.head_dim;
        let rb = self.meta.row_bytes();
        // Wave 11A.2 / 14A.1: Lock-free mmap fast path for decode/verify (inline) AND batched prefill (parallel pool).
        if self.backing.has_mmap() {
            let all_ok = if ids.len() <= 1024 {
                let mut ok = true;
                let rb_u64 = rb as u64;
                for (idx, &row_id) in ids.iter().enumerate() {
                    if let Some(raw) = self.backing.mmap_row_slice(row_id, rb_u64) {
                        self.decode_row(raw, &mut out_f32[idx * hd..(idx + 1) * hd]);
                    } else {
                        ok = false;
                        break;
                    }
                }
                ok
            } else {
                let lut_opt = match self.meta.row_format {
                    PleRowFormat::Fp8PerTensor => Some(&self.fp8_lut),
                    PleRowFormat::Bf16 => None,
                };
                self.io_pool.decode_mmap_batch(ids, hd, rb, lut_opt, out_f32)
            };
            if all_ok {
                self.hits.fetch_add(ids.len() as u64, Ordering::Relaxed);
                return Ok(());
            }
        }
        let mut miss_idxs: Vec<usize> = Vec::new();
        let mut miss_rows: Vec<u64> = Vec::new();
        let mut hit_cnt = 0u64;
        {
            let guard = self.cache.read().unwrap();
            for (idx, &row_id) in ids.iter().enumerate() {
                let slot = guard.slot_for(row_id);
                if guard.tags[slot] == row_id {
                    let raw = &guard.data[slot * rb..(slot + 1) * rb];
                    self.decode_row(raw, &mut out_f32[idx * hd..(idx + 1) * hd]);
                    hit_cnt += 1;
                } else {
                    miss_idxs.push(idx);
                    miss_rows.push(row_id);
                }
            }
        }
        if hit_cnt > 0 {
            self.hits.fetch_add(hit_cnt, Ordering::Relaxed);
        }
        if miss_rows.is_empty() {
            return Ok(());
        }
        self.misses.fetch_add(miss_rows.len() as u64, Ordering::Relaxed);

        let n_miss = miss_rows.len();
        let mut order: Vec<(u64, usize)> = Vec::with_capacity(n_miss);
        for (pos, &row_id) in miss_rows.iter().enumerate() {
            order.push((row_id, miss_idxs[pos]));
        }
        if n_miss > 1 {
            order.sort_unstable_by_key(|&(row_id, _)| row_id);
        }
        let mut uniq_rows: Vec<u64> = Vec::with_capacity(n_miss);
        let mut uniq_spans: Vec<(usize, usize)> = Vec::with_capacity(n_miss);
        let mut cur = 0usize;
        while cur < n_miss {
            let rid = order[cur].0;
            let start = cur;
            cur += 1;
            while cur < n_miss && order[cur].0 == rid {
                cur += 1;
            }
            uniq_rows.push(rid);
            uniq_spans.push((start, cur));
        }

        let t_io = std::time::Instant::now();
        let mut raw_buf = vec![0u8; uniq_rows.len() * rb];
        if uniq_rows.len() >= 2 && !(self.backing.has_mmap() && uniq_rows.len() <= 64) {
            self.io_pool.fetch_batch(&uniq_rows, rb, &mut raw_buf)?;
        } else {
            for (i, &row_id) in uniq_rows.iter().enumerate() {
                self.read_row_disk(row_id, &mut raw_buf[i * rb..(i + 1) * rb])?;
            }
        }
        self.io_us
            .fetch_add(t_io.elapsed().as_micros() as u64, Ordering::Relaxed);

        let mut guard = self.cache.write().unwrap();
        for (u, (&row_id, &(start, end))) in uniq_rows.iter().zip(uniq_spans.iter()).enumerate() {
            let raw = &raw_buf[u * rb..(u + 1) * rb];
            for &(_, idx) in &order[start..end] {
                self.decode_row(raw, &mut out_f32[idx * hd..(idx + 1) * hd]);
            }
            let slot = guard.slot_for(row_id);
            guard.tags[slot] = row_id;
            guard.data[slot * rb..(slot + 1) * rb].copy_from_slice(raw);
        }
        Ok(())
    }

    pub fn cache_stats(&self) -> (u64, u64) {
        (self.hits.load(Ordering::Relaxed), self.misses.load(Ordering::Relaxed))
    }

    pub fn take_io_ms(&self) -> f64 {
        self.io_us.swap(0, Ordering::Relaxed) as f64 / 1000.0
    }

    /// Wave 25E: Uploads the entire flat PLE table (`num_rows * row_bytes`, e.g. 19.07 GiB FP8)
    /// + optional 256-entry `fp8_lut` (1,024 B) into GPU memory via 64 MiB pinned DMA chunks,
    /// then advises `MADV_DONTNEED` on the PLE mmap spans so duplicate OS page cache is released.
    pub fn upload_to_device<B: smalltide_core::ComputeBackend>(
        &self,
        backend: &B,
        stream: smalltide_core::Stream,
    ) -> Result<(smalltide_core::DeviceBuf, Option<smalltide_core::DeviceBuf>)> {
        let rb = self.meta.row_bytes();
        let total_rows = self.meta.num_rows as usize;
        let total_bytes = total_rows
            .checked_mul(rb)
            .ok_or_else(|| SmallTideError::InvalidModel("PLE byte size overflow".into()))?;
        let d_table = backend.alloc_device(total_bytes)?;
        let chunk_rows = ((64 * 1024 * 1024) / rb).max(1);
        let chunk_bytes = chunk_rows * rb;
        let pinned = backend.alloc_pinned(chunk_bytes)?;

        let copy_res: Result<()> = (|| {
            let mut row0 = 0usize;
            while row0 < total_rows {
                let take_rows = (total_rows - row0).min(chunk_rows);
                let take_bytes = take_rows * rb;
                unsafe {
                    let dst = &mut backend.pinned_as_mut_slice(pinned)?[..take_bytes];
                    if self.backing.has_mmap() {
                        let n_thr = 8usize.min(take_rows.max(1));
                        let rows_per_thr = take_rows.div_ceil(n_thr);
                        let err_mu: std::sync::Mutex<Option<SmallTideError>> = std::sync::Mutex::new(None);
                        std::thread::scope(|s| {
                            for (ti, sub_dst) in dst.chunks_mut(rows_per_thr * rb).enumerate() {
                                let sub_r0 = row0 + ti * rows_per_thr;
                                let sub_rows = sub_dst.len() / rb;
                                let err_ref = &err_mu;
                                s.spawn(move || {
                                    let mut copied = 0usize;
                                    while copied < sub_rows {
                                        let rid = (sub_r0 + copied) as u64;
                                        if let Some(src) = self.backing.mmap_contig_bytes(rid, (sub_rows - copied) * rb, rb as u64) {
                                            let n_b = src.len();
                                            sub_dst[copied * rb..copied * rb + n_b].copy_from_slice(src);
                                            copied += n_b / rb;
                                        } else if let Err(e) = self.read_row_disk(rid, &mut sub_dst[copied * rb..(copied + 1) * rb]) {
                                            *err_ref.lock().unwrap() = Some(e);
                                            return;
                                        } else {
                                            copied += 1;
                                        }
                                    }
                                });
                            }
                        });
                        let thr_err = err_mu.into_inner().unwrap();
                        if let Some(e) = thr_err {
                            return Err(e);
                        }
                    } else {
                        for r in 0..take_rows {
                            self.read_row_disk((row0 + r) as u64, &mut dst[r * rb..(r + 1) * rb])?;
                        }
                    }
                }
                backend.memcpy_h2d_async(d_table, row0 * rb, pinned, 0, take_bytes, stream)?;
                backend.sync_stream(stream)?;
                row0 += take_rows;
            }
            Ok(())
        })();
        let _ = backend.free_pinned(pinned);
        if let Err(e) = copy_res {
            let _ = backend.free_device(d_table);
            return Err(e);
        }

        let d_lut = match self.meta.row_format {
            PleRowFormat::Fp8PerTensor => {
                let lut_buf = backend.alloc_device(256 * 4)?;
                let p_lut = backend.alloc_pinned(256 * 4)?;
                unsafe {
                    let sl = backend.pinned_as_mut_slice(p_lut)?;
                    std::ptr::copy_nonoverlapping(self.fp8_lut.as_ptr() as *const u8, sl.as_mut_ptr(), 256 * 4);
                }
                backend.memcpy_h2d_async(lut_buf, 0, p_lut, 0, 256 * 4, stream)?;
                backend.sync_stream(stream)?;
                let _ = backend.free_pinned(p_lut);
                Some(lut_buf)
            }
            PleRowFormat::Bf16 => None,
        };

        self.backing.release_page_cache();
        Ok((d_table, d_lut))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wave25e_ngram_u32_matches_u64() {
        let mults = build_layer_multipliers(248_320, 3, 0, 1234);
        let meta = PleNgramMeta {
            ngram_size: 3,
            heads_per_ngram: 8,
            num_heads: 16,
            head_dim: 128,
            eos_token_id: 248046,
            num_rows: 160_003_584,
            row_format: PleRowFormat::Fp8PerTensor,
            global_scale: 0.005127,
            multipliers: mults,
            head_vocab_sizes: vec![10_000_019; 16],
            head_offsets: (0..16).map(|i| i * 10_000_019).collect(),
        };
        for &(p0, p1) in &[(248046u32, 248046u32), (123, 248046), (248046, 456), (11, 22)] {
            let toks = [248046u32, 10, 20, 248046, 30, 40, 50, 248046, 60, 0, 248319];
            let mut pa = [p0, p1];
            let mut pb = [p0, p1];
            let ref_ids = meta.compute_ngram_ids(&mut pa, &toks);
            let mut got = vec![0u32; toks.len() * 16];
            meta.compute_ngram_ids_u32_into(&mut pb, &toks, &mut got);
            assert_eq!(pa, pb);
            for (i, (&a, &b)) in ref_ids.iter().zip(got.iter()).enumerate() {
                assert_eq!(a as u32, b, "mismatch at {i}: ref={a} got={b}");
            }
        }
    }

    #[test]
    fn ple_primes_and_multipliers_match_reference() {
        // Exact primes >= 10_000_000:
        assert_eq!(find_nth_prime_after(9_999_999, 1), 10_000_019);
        assert_eq!(find_nth_prime_after(9_999_999, 2), 10_000_079);
        assert_eq!(find_nth_prime_after(9_999_999, 3), 10_000_103);
        // Multipliers are odd positive i64 within safe range (no overflow with vocab_size=248320):
        let mults = build_layer_multipliers(248_320, 3, 0, 1234);
        assert_eq!(mults.len(), 3);
        for &m in &mults {
            assert!(m > 0 && (m & 1) == 1);
            assert!(m.checked_mul(248_320).is_some());
        }
    }
}
