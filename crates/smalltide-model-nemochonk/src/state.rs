//! Shared paged FP16 DSA Indexer pool, per-lane recurrent/KV sequence state, prefix checkpoints,
//! host-RAM KV snapshots, and reusable GPU scratch workspace for Mistral 5 Nano (`NemoChonk`).

use crate::config::NemoChonkConfig;
use smalltide_core::{ComputeBackend, DeviceBuf, Event, PinnedBuf, Result, Stream};
use smalltide_tide::fp8_kv_pool::{
    d2h_via_pinned, h2d_via_pinned, Fp8KvPagesSnapshot, Fp8KvPool, FP8_KV_PAGE_POS,
};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const NC_VERIFY_MAX_ROWS: usize = 144;
/// Max concurrent lanes in batched decode / batched speculative MTP (`NcPtrBatch8`).
pub const NC_BATCH_MAX_LANES: usize = 8;
/// Max total rows (`B * (D + 1)`) in a batched MTP draft/verify step (`C=2..4: D=2 -> 6..12`, `C=5..8: D=1 -> 10..16`).
pub const NC_BATCH_SPEC_MAX_ROWS: usize = 48;
/// Max verify window rows per lane in batched MTP (`D <= 3` -> `W <= 4`).
pub const NC_BATCH_VERIFY_LANE_ROWS: usize = 4;

/// Shared paged DSA Lightning Indexer key cache (`8` trunk + `1` MTP = `9` layers).
///
/// When `fp8_mode == true` (`SMALLTIDE_NC_FP8_IK=1`, default on CUDA `sm_89+`), stores:
/// - `ik_cache`: `[total_pages * 64, dsa_head_dim]` FP8 E4M3FN (`8,192 B/page/layer`)
/// - `ik_scales`: `[total_pages * 64]` `f32` (`256 B/page/layer`)
/// When `fp8_mode == false`, keeps FP16 `ik_cache` (`16,384 B/page/layer`) with empty `ik_scales`.
///
/// Indexed by the **exact same** physical page IDs and `page_table_gpu` allocated from [`Fp8KvPool`].
pub struct NemoChonkIkPool<B: ComputeBackend> {
    backend: Arc<B>,
    pub num_dsa_layers: usize,
    pub dsa_head_dim: usize,
    pub total_pages: usize,
    pub fp8_mode: bool,
    /// Per DSA layer (`0..num_dsa_layers`): FP8 E4M3FN (`1` B/elem) or FP16 (`2` B/elem).
    pub ik_cache: Vec<DeviceBuf>,
    /// Per DSA layer (`0..num_dsa_layers`) when `fp8_mode == true`: `[total_pages * 64]` `f32`.
    pub ik_scales: Vec<DeviceBuf>,
    pub vram_bytes: usize,
}

impl<B: ComputeBackend> NemoChonkIkPool<B> {
    #[inline]
    pub fn bytes_per_page_for(num_dsa_layers: usize, dsa_head_dim: usize, fp8_mode: bool) -> usize {
        let per_layer = if fp8_mode {
            FP8_KV_PAGE_POS * (dsa_head_dim + 4)
        } else {
            FP8_KV_PAGE_POS * dsa_head_dim * 2
        };
        num_dsa_layers * per_layer
    }

    #[inline]
    pub fn layer_ik_page_bytes(&self) -> usize {
        FP8_KV_PAGE_POS * self.dsa_head_dim * if self.fp8_mode { 1 } else { 2 }
    }

    #[inline]
    pub fn layer_scale_page_bytes(&self) -> usize {
        if self.fp8_mode {
            FP8_KV_PAGE_POS * 4
        } else {
            0
        }
    }

    #[inline]
    pub fn layer_page_bytes(&self) -> usize {
        self.layer_ik_page_bytes() + self.layer_scale_page_bytes()
    }

    #[inline]
    pub fn bytes_per_page(&self) -> usize {
        self.num_dsa_layers * self.layer_page_bytes()
    }

    pub fn allocate(
        backend: Arc<B>,
        num_dsa_layers: usize,
        dsa_head_dim: usize,
        total_pages: usize,
        fp8_mode: bool,
    ) -> Result<Self> {
        let total_pages = total_pages.max(16);
        let ik_bytes = total_pages * FP8_KV_PAGE_POS * dsa_head_dim * if fp8_mode { 1 } else { 2 };
        let sc_bytes = total_pages * FP8_KV_PAGE_POS * 4;
        let mut ik_cache = Vec::with_capacity(num_dsa_layers);
        let mut ik_scales = Vec::with_capacity(if fp8_mode { num_dsa_layers } else { 0 });
        let mut vram_bytes = 0usize;
        for _ in 0..num_dsa_layers {
            ik_cache.push(backend.alloc_device(ik_bytes)?);
            vram_bytes += ik_bytes;
            if fp8_mode {
                ik_scales.push(backend.alloc_device(sc_bytes)?);
                vram_bytes += sc_bytes;
            }
        }
        Ok(Self {
            backend,
            num_dsa_layers,
            dsa_head_dim,
            total_pages,
            fp8_mode,
            ik_cache,
            ik_scales,
            vram_bytes,
        })
    }

    /// Zero-peak-spike elastic resize matching [`Fp8KvPool::resize_buffers`]:
    /// stages `0..live_pages_bound` to Host RAM and frees all old GPU buffers before allocating new ones.
    pub fn resize_buffers(
        &mut self,
        new_total_pages: usize,
        live_pages_bound: usize,
        stream: Stream,
    ) -> Result<()> {
        let new_total_pages = new_total_pages.max(16);
        if new_total_pages == self.total_pages {
            return Ok(());
        }
        let copy_pages = live_pages_bound.min(self.total_pages).min(new_total_pages);
        let ik_page_bytes = self.layer_ik_page_bytes();
        let sc_page_bytes = self.layer_scale_page_bytes();
        let copy_ik_bytes = copy_pages * ik_page_bytes;
        let copy_sc_bytes = copy_pages * sc_page_bytes;

        let mut saved_ik: Vec<Vec<u8>> = Vec::with_capacity(self.num_dsa_layers);
        let mut saved_sc: Vec<Vec<u8>> = Vec::with_capacity(if self.fp8_mode { self.num_dsa_layers } else { 0 });
        if copy_pages > 0 {
            self.backend.sync_stream(stream)?;
            for l in 0..self.num_dsa_layers {
                let mut buf = vec![0u8; copy_ik_bytes];
                self.backend.memcpy_d2h_sync(
                    &mut buf,
                    self.ik_cache[l].slice(0, copy_ik_bytes),
                    0,
                    stream,
                )?;
                saved_ik.push(buf);
                if self.fp8_mode {
                    let mut sbuf = vec![0u8; copy_sc_bytes];
                    self.backend.memcpy_d2h_sync(
                        &mut sbuf,
                        self.ik_scales[l].slice(0, copy_sc_bytes),
                        0,
                        stream,
                    )?;
                    saved_sc.push(sbuf);
                }
            }
        }

        for b in self.ik_cache.drain(..) {
            self.backend.free_device(b)?;
        }
        for b in self.ik_scales.drain(..) {
            self.backend.free_device(b)?;
        }

        let new_ik_bytes = new_total_pages * ik_page_bytes;
        let new_sc_bytes = new_total_pages * sc_page_bytes;
        let mut vram_bytes = 0usize;
        for _ in 0..self.num_dsa_layers {
            self.ik_cache.push(self.backend.alloc_device(new_ik_bytes)?);
            vram_bytes += new_ik_bytes;
            if self.fp8_mode {
                self.ik_scales.push(self.backend.alloc_device(new_sc_bytes)?);
                vram_bytes += new_sc_bytes;
            }
        }

        if copy_pages > 0 {
            let chunk_bytes = copy_ik_bytes.max(copy_sc_bytes).min(16usize << 20).max(4096);
            let stage = self.backend.alloc_pinned(chunk_bytes)?;
            let copy_res: Result<()> = (|| {
                for l in 0..self.num_dsa_layers {
                    h2d_via_pinned(&*self.backend, self.ik_cache[l], 0, &saved_ik[l], stage, stream)?;
                    if self.fp8_mode {
                        h2d_via_pinned(&*self.backend, self.ik_scales[l], 0, &saved_sc[l], stage, stream)?;
                    }
                }
                Ok(())
            })();
            let _ = self.backend.free_pinned(stage);
            copy_res?;
        }

        self.total_pages = new_total_pages;
        self.vram_bytes = vram_bytes;
        Ok(())
    }

    fn capture_bufs_pages(
        &self,
        bufs: &[DeviceBuf],
        pages: &[u32],
        page_bytes: usize,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<Vec<u8>> {
        let total_bytes = self.num_dsa_layers * pages.len() * page_bytes;
        let mut data = vec![0u8; total_bytes];
        if pages.is_empty() || page_bytes == 0 {
            return Ok(data);
        }
        let max_batch = (pinned.size_bytes / page_bytes).max(1);
        let mut cursor = 0usize;
        for l in 0..self.num_dsa_layers {
            let mut p_off = 0usize;
            while p_off < pages.len() {
                let take = (pages.len() - p_off).min(max_batch);
                for j in 0..take {
                    let phys = pages[p_off + j] as usize;
                    self.backend.memcpy_d2h_async(
                        pinned,
                        j * page_bytes,
                        bufs[l],
                        phys * page_bytes,
                        page_bytes,
                        stream,
                    )?;
                }
                self.backend.sync_stream(stream)?;
                let nbytes = take * page_bytes;
                unsafe {
                    let sl = self.backend.pinned_as_mut_slice(pinned)?;
                    data[cursor..cursor + nbytes].copy_from_slice(&sl[..nbytes]);
                }
                cursor += nbytes;
                p_off += take;
            }
        }
        Ok(data)
    }

    fn restore_bufs_pages(
        &self,
        bufs: &[DeviceBuf],
        pages: &[u32],
        data: &[u8],
        page_bytes: usize,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<()> {
        if pages.is_empty() || page_bytes == 0 {
            return Ok(());
        }
        let max_batch = (pinned.size_bytes / page_bytes).max(1);
        let mut cursor = 0usize;
        for l in 0..self.num_dsa_layers {
            let mut p_off = 0usize;
            while p_off < pages.len() {
                let take = (pages.len() - p_off).min(max_batch);
                let nbytes = take * page_bytes;
                unsafe {
                    let sl = self.backend.pinned_as_mut_slice(pinned)?;
                    sl[..nbytes].copy_from_slice(&data[cursor..cursor + nbytes]);
                }
                for j in 0..take {
                    let phys = pages[p_off + j] as usize;
                    self.backend.memcpy_h2d_async(
                        bufs[l],
                        phys * page_bytes,
                        pinned,
                        j * page_bytes,
                        page_bytes,
                        stream,
                    )?;
                }
                self.backend.sync_stream(stream)?;
                cursor += nbytes;
                p_off += take;
            }
        }
        Ok(())
    }

    pub fn capture_pages_snapshot(
        &self,
        pages: &[u32],
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<(Vec<u8>, Option<Vec<u8>>)> {
        let ik_data = self.capture_bufs_pages(
            &self.ik_cache,
            pages,
            self.layer_ik_page_bytes(),
            pinned,
            stream,
        )?;
        let ik_scales_data = if self.fp8_mode {
            Some(self.capture_bufs_pages(
                &self.ik_scales,
                pages,
                self.layer_scale_page_bytes(),
                pinned,
                stream,
            )?)
        } else {
            None
        };
        Ok((ik_data, ik_scales_data))
    }

    pub fn restore_pages_snapshot(
        &self,
        pages: &[u32],
        ik_data: &[u8],
        ik_scales_data: Option<&[u8]>,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<()> {
        self.restore_bufs_pages(
            &self.ik_cache,
            pages,
            ik_data,
            self.layer_ik_page_bytes(),
            pinned,
            stream,
        )?;
        if self.fp8_mode {
            if let Some(sc_data) = ik_scales_data {
                self.restore_bufs_pages(
                    &self.ik_scales,
                    pages,
                    sc_data,
                    self.layer_scale_page_bytes(),
                    pinned,
                    stream,
                )?;
            }
        }
        Ok(())
    }
}

impl<B: ComputeBackend> Drop for NemoChonkIkPool<B> {
    fn drop(&mut self) {
        for b in &self.ik_cache {
            let _ = self.backend.free_device(*b);
        }
        for b in &self.ik_scales {
            let _ = self.backend.free_device(*b);
        }
    }
}

/// Per-lane Gated DeltaProduct (`M` mixer) recurrent & short-conv state.
/// Size per layer: `[24, 64, 128]` f32 (`768 KiB`) + `[3, 16896]` f32 (`198 KiB`) = `966 KiB`/layer (`30.2 MiB` across 32 layers).
pub struct NemoChonkGdpLayerState {
    pub recur: DeviceBuf,
    pub conv: DeviceBuf,
}

/// Packs an 8-row 2-branch tree causal visibility mask into a `u64` (8 bits per query row).
/// - Row `0` (anchor): sees `{0}`.
/// - Row `r in 1..branch_split` (Branch A): sees `{0..=r}`.
/// - Row `r in branch_split..m_rows` (Branch B): sees `{0} U {branch_split..=r}`.
#[inline]
pub fn build_two_branch_tree_mask(m_rows: usize, branch_split: usize) -> u64 {
    debug_assert!(m_rows <= 8);
    debug_assert!(branch_split >= 1 && branch_split <= m_rows);
    let mut packed = 0u64;
    for r in 0..m_rows.min(8) {
        let mask_r: u64 = if r == 0 {
            1u64
        } else if r < branch_split {
            (1u64 << (r + 1)) - 1
        } else {
            1u64 | (((1u64 << (r - branch_split + 1)) - 1) << branch_split)
        };
        packed |= (mask_r & 0xFF) << (r * 8);
    }
    packed
}

/// Shared speculative verification / rollback buffers (allocated ONCE on [`NemoChonkScratch`], shared across all lanes!).
pub struct NemoChonkVerifyScratch<B: ComputeBackend> {
    backend: Arc<B>,
    /// Ping-pong GDP output state buffers (`32 x [24, 64, 128]` f32 = `24 MiB`) for zero-copy full-accept verify!
    pub gdp_recur_snap: Vec<DeviceBuf>,
    /// Anchor GDP recurrent state snapshots (`32 x [24, 64, 128]` f32 = `24 MiB`) for 2-branch tree-MTP.
    /// Allocated ONLY when `max_verify_rows >= 8` (single-lane `sc.verify`, NOT `batch_verify` where `max_verify_rows == 4`).
    pub gdp_state_anchor: Vec<DeviceBuf>,
    /// Pre-verify causal conv history (`32 x [3 + NC_VERIFY_MAX_ROWS, 16896]` f32).
    pub gdp_conv_hist: Vec<DeviceBuf>,
    /// Saved post-conv+SiLU `qkv_conv` (`32 x [NC_VERIFY_MAX_ROWS, 16896]` f32) for 1-launch `nemochonk_gdp_recurrent_rollback_batch`!
    pub gdp_verify_qkv: Vec<DeviceBuf>,
    /// Saved `a_raw` (`32 x [NC_VERIFY_MAX_ROWS, 24]` f32) and `b_raw` (`32 x [NC_VERIFY_MAX_ROWS, 72]` f32).
    pub gdp_verify_a: Vec<DeviceBuf>,
    pub gdp_verify_b: Vec<DeviceBuf>,
    /// Saved trunk `final_h` (`[NC_VERIFY_MAX_ROWS, 3072]` f32) across the verify window so MTP `prefill_sync` consumes exact accepted hidden states!
    pub verify_trunk_h: DeviceBuf,
    pub vram_bytes: usize,
}

impl<B: ComputeBackend> NemoChonkVerifyScratch<B> {
    pub fn allocate(backend: Arc<B>, cfg: &NemoChonkConfig) -> Result<Self> {
        Self::allocate_with_rows(backend, cfg, NC_VERIFY_MAX_ROWS)
    }

    pub fn allocate_with_rows(
        backend: Arc<B>,
        cfg: &NemoChonkConfig,
        max_verify_rows: usize,
    ) -> Result<Self> {
        let max_verify_rows = max_verify_rows.max(1);
        let n_gdp = cfg.num_gdp_blocks;
        let recur_bytes = cfg.gdp_heads * cfg.gdp_v_dim * cfg.gdp_qk_dim * 4;
        let conv_dim = cfg.gdp_conv_dim();
        let ch_bytes = (cfg.gdp_conv_kernel - 1 + max_verify_rows) * conv_dim * 4;
        let vq_bytes = max_verify_rows * conv_dim * 4;
        let va_bytes = max_verify_rows * cfg.gdp_heads * 4;
        let vb_bytes = max_verify_rows * cfg.gdp_beta_dim() * 4;

        let mut vram_bytes = 0usize;
        let mut gdp_recur_snap = Vec::with_capacity(n_gdp);
        let alloc_tree_anchor = max_verify_rows >= 8;
        let mut gdp_state_anchor = Vec::with_capacity(if alloc_tree_anchor { n_gdp } else { 0 });
        let mut gdp_conv_hist = Vec::with_capacity(n_gdp);
        let mut gdp_verify_qkv = Vec::with_capacity(n_gdp);
        let mut gdp_verify_a = Vec::with_capacity(n_gdp);
        let mut gdp_verify_b = Vec::with_capacity(n_gdp);
        for _ in 0..n_gdp {
            gdp_recur_snap.push(backend.alloc_device(recur_bytes)?);
            if alloc_tree_anchor {
                gdp_state_anchor.push(backend.alloc_device(recur_bytes)?);
                vram_bytes += recur_bytes;
            }
            gdp_conv_hist.push(backend.alloc_device(ch_bytes)?);
            gdp_verify_qkv.push(backend.alloc_device(vq_bytes)?);
            gdp_verify_a.push(backend.alloc_device(va_bytes)?);
            gdp_verify_b.push(backend.alloc_device(vb_bytes)?);
            vram_bytes += recur_bytes + ch_bytes + vq_bytes + va_bytes + vb_bytes;
        }
        let th_bytes = max_verify_rows * cfg.hidden_size * 4;
        let verify_trunk_h = backend.alloc_device(th_bytes)?;
        vram_bytes += th_bytes;

        Ok(Self {
            backend,
            gdp_recur_snap,
            gdp_state_anchor,
            gdp_conv_hist,
            gdp_verify_qkv,
            gdp_verify_a,
            gdp_verify_b,
            verify_trunk_h,
            vram_bytes,
        })
    }
}

impl<B: ComputeBackend> Drop for NemoChonkVerifyScratch<B> {
    fn drop(&mut self) {
        for b in self
            .gdp_recur_snap
            .iter()
            .chain(self.gdp_state_anchor.iter())
            .chain(self.gdp_conv_hist.iter())
            .chain(self.gdp_verify_qkv.iter())
            .chain(self.gdp_verify_a.iter())
            .chain(self.gdp_verify_b.iter())
        {
            let _ = self.backend.free_device(*b);
        }
        let _ = self.backend.free_device(self.verify_trunk_h);
    }
}

/// Host-RAM recurrent GDP + MTP-context prefix checkpoint (`~30.2 MiB` fixed size).
#[derive(Clone)]
pub struct NemoChonkPrefixCheckpoint {
    pub pos: usize,
    pub mtp_pos: usize,
    pub has_last_trunk_h: bool,
    pub tokens: Vec<u32>,
    pub gdp_recur: Vec<u8>,
    pub gdp_conv: Vec<u8>,
    pub last_trunk_h: Vec<u8>,
    pub pending_mtp_tokens: Vec<u32>,
    pub pending_mtp_h: Vec<u8>,
    pub logits: Option<Vec<f32>>,
}

impl NemoChonkPrefixCheckpoint {
    pub fn host_bytes(&self) -> usize {
        self.tokens.len() * 4
            + self.gdp_recur.len()
            + self.gdp_conv.len()
            + self.last_trunk_h.len()
            + self.pending_mtp_tokens.len() * 4
            + self.pending_mtp_h.len()
            + self.logits.as_ref().map_or(0, |l| l.len() * 4)
    }
}

/// Host-RAM snapshot of a lane's active paged FP8 KV cache + DSA Indexer keys (`~5.7..6.8 KiB/tok`).
pub struct NemoChonkKvSnapshot {
    pub pos: usize,
    pub pages_snap: Fp8KvPagesSnapshot,
    pub ik_data: Vec<u8>,
    pub ik_scales_data: Option<Vec<u8>>,
}

impl NemoChonkKvSnapshot {
    pub fn host_bytes(&self) -> usize {
        self.pages_snap.host_bytes()
            + self.ik_data.len()
            + self.ik_scales_data.as_ref().map_or(0, Vec::len)
    }
}

/// Per-sequence (per-lane) KV + GDP recurrent + MTP hidden state.
pub struct NemoChonkSeqState<B: ComputeBackend> {
    backend: Arc<B>,
    pub pos: usize,
    pub mtp_pos: usize,
    pub has_last_trunk_h: bool,
    pub max_seq: usize,
    pub pages: Vec<u32>,
    pub page_table_gpu: DeviceBuf,
    pub page_table_pinned: PinnedBuf,
    pub gdp: Vec<NemoChonkGdpLayerState>,
    /// Post-`final_norm` hidden state `[3072]` f32 of token `pos - 1` (paired with token `pos` in MTP!).
    pub last_trunk_h: DeviceBuf,
    /// Deferred teacher-forced trunk hidden states `[NC_VERIFY_MAX_ROWS, 3072]` f32 (`0..accepted_drafts+1`)
    /// so `finalize_speculative_verify_lane` fuses its MTP KV refresh directly into the next step's `draft d=0`!
    pub pending_mtp_h: DeviceBuf,
    /// Deferred accepted draft tokens awaiting fused MTP KV refresh (`mtp_pos + pending_mtp_tokens.len() + 1 == pos`).
    pub pending_mtp_tokens: Vec<u32>,
    pub vram_bytes: usize,
    /// Per-lane CPU suffix n-gram index (`k = 3..=6`) for 0-ULP lossless greedy `C=1` big-jumps.
    pub suffix: crate::suffix_spec::LaneSuffixIndex,
    /// Prefill-only image embeddings for this lane (Host RAM; cleared once the prompt is prefilled).
    pub images: Vec<NemoChonkImageSpan>,
}

/// One image in a lane's prompt: `rows * (cols + 1)` positions from `start` (each row's `cols`
/// placeholders, then `[IMG_BREAK]` / `[IMG_END]`), with `[rows * cols][hidden]` f32 embeddings.
#[derive(Debug, Clone)]
pub struct NemoChonkImageSpan {
    pub start: usize,
    pub rows: usize,
    pub cols: usize,
    pub emb: Vec<f32>,
}

impl NemoChonkImageSpan {
    #[inline]
    pub fn len(&self) -> usize {
        self.rows * (self.cols + 1)
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }
}

impl<B: ComputeBackend> NemoChonkSeqState<B> {
    pub fn allocate(backend: Arc<B>, cfg: &NemoChonkConfig, max_seq: usize) -> Result<Self> {
        let n_gdp = cfg.num_gdp_blocks;
        let recur_bytes = cfg.gdp_heads * cfg.gdp_v_dim * cfg.gdp_qk_dim * 4;
        let conv_bytes = (cfg.gdp_conv_kernel - 1) * cfg.gdp_conv_dim() * 4;
        let max_pages = max_seq.div_ceil(FP8_KV_PAGE_POS).max(16);

        let mut vram_bytes = 0usize;
        let page_table_gpu = backend.alloc_device(max_pages * 4)?;
        let page_table_pinned = backend.alloc_pinned(max_pages * 4)?;
        vram_bytes += max_pages * 4;

        let mut gdp = Vec::with_capacity(n_gdp);
        for _ in 0..n_gdp {
            let recur = backend.alloc_device(recur_bytes)?;
            let conv = backend.alloc_device(conv_bytes)?;
            vram_bytes += recur_bytes + conv_bytes;
            gdp.push(NemoChonkGdpLayerState { recur, conv });
        }

        let last_trunk_h = backend.alloc_device(cfg.hidden_size * 4)?;
        let pending_mtp_h = backend.alloc_device(NC_VERIFY_MAX_ROWS * cfg.hidden_size * 4)?;
        vram_bytes += (1 + NC_VERIFY_MAX_ROWS) * cfg.hidden_size * 4;

        Ok(Self {
            backend,
            pos: 0,
            mtp_pos: 0,
            has_last_trunk_h: false,
            max_seq,
            pages: Vec::new(),
            page_table_gpu,
            page_table_pinned,
            gdp,
            last_trunk_h,
            pending_mtp_h,
            pending_mtp_tokens: Vec::with_capacity(NC_VERIFY_MAX_ROWS),
            vram_bytes,
            suffix: crate::suffix_spec::LaneSuffixIndex::new(),
            images: Vec::new(),
        })
    }

    /// Overwrites the embeddings of image placeholder tokens (high bit set) in `dst [tokens, hidden]`,
    /// whose first row sits at sequence position `pos0`, with this lane's image embeddings.
    pub fn overlay_image_rows(&self, pos0: usize, tokens: &[u32], hidden: usize, dst: &mut [f32]) {
        if self.images.is_empty() {
            return;
        }
        let end = pos0 + tokens.len();
        for sp in &self.images {
            let lo = sp.start.max(pos0);
            let hi = (sp.start + sp.len()).min(end);
            for p in lo..hi {
                if tokens[p - pos0] & 0x8000_0000 == 0 {
                    continue;
                }
                let k = p - sp.start;
                let (r, c) = (k / (sp.cols + 1), k % (sp.cols + 1));
                if c == sp.cols {
                    continue;
                }
                let src = (r * sp.cols + c) * hidden;
                let row = p - pos0;
                dst[row * hidden..(row + 1) * hidden].copy_from_slice(&sp.emb[src..src + hidden]);
            }
        }
    }

    pub fn reset(
        &mut self,
        cfg: &NemoChonkConfig,
        kv_pool: &mut Fp8KvPool<B>,
        stream: Stream,
    ) -> Result<()> {
        if !self.pages.is_empty() {
            kv_pool.free_pages(&self.pages);
            self.pages.clear();
        }
        self.pos = 0;
        self.mtp_pos = 0;
        self.has_last_trunk_h = false;
        self.pending_mtp_tokens.clear();
        self.suffix.clear();
        let recur_elems = cfg.gdp_heads * cfg.gdp_v_dim * cfg.gdp_qk_dim;
        let conv_elems = (cfg.gdp_conv_kernel - 1) * cfg.gdp_conv_dim();
        for g in &self.gdp {
            self.backend.zero_f32(g.recur, recur_elems, stream)?;
            self.backend.zero_f32(g.conv, conv_elems, stream)?;
        }
        self.backend
            .zero_f32(self.last_trunk_h, cfg.hidden_size, stream)?;
        Ok(())
    }

    pub fn ensure_pages(
        &mut self,
        target_len: usize,
        kv_pool: &mut Fp8KvPool<B>,
        stream: Stream,
    ) -> Result<()> {
        let need = target_len.div_ceil(FP8_KV_PAGE_POS);
        if need <= self.pages.len() {
            return Ok(());
        }
        while self.pages.len() < need {
            self.pages.push(kv_pool.alloc_page()?);
        }
        kv_pool.upload_page_table(
            self.page_table_gpu,
            self.page_table_pinned,
            &self.pages,
            stream,
        )
    }

    pub fn truncate_pages_to(
        &mut self,
        target_len: usize,
        kv_pool: &mut Fp8KvPool<B>,
        stream: Stream,
    ) -> Result<()> {
        let keep_pages = target_len.div_ceil(FP8_KV_PAGE_POS);
        if self.pages.len() > keep_pages {
            let excess = self.pages.split_off(keep_pages);
            kv_pool.free_pages(&excess);
            if !self.pages.is_empty() {
                kv_pool.upload_page_table(
                    self.page_table_gpu,
                    self.page_table_pinned,
                    &self.pages,
                    stream,
                )?;
            }
        }
        Ok(())
    }

    pub fn capture_checkpoint(
        &self,
        tokens: Vec<u32>,
        logits: Option<Vec<f32>>,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<NemoChonkPrefixCheckpoint> {
        let rec_b = self.gdp.first().map_or(0, |g| g.recur.size_bytes);
        let conv_b = self.gdp.first().map_or(0, |g| g.conv.size_bytes);
        let mut gdp_recur = vec![0u8; self.gdp.len() * rec_b];
        let mut gdp_conv = vec![0u8; self.gdp.len() * conv_b];
        for (i, g) in self.gdp.iter().enumerate() {
            d2h_via_pinned(
                &*self.backend,
                &mut gdp_recur[i * rec_b..(i + 1) * rec_b],
                g.recur,
                0,
                pinned,
                stream,
            )?;
            d2h_via_pinned(
                &*self.backend,
                &mut gdp_conv[i * conv_b..(i + 1) * conv_b],
                g.conv,
                0,
                pinned,
                stream,
            )?;
        }
        let mut last_trunk_h = vec![0u8; self.last_trunk_h.size_bytes];
        d2h_via_pinned(
            &*self.backend,
            &mut last_trunk_h,
            self.last_trunk_h,
            0,
            pinned,
            stream,
        )?;
        let pending_mtp_tokens = self.pending_mtp_tokens.clone();
        let pending_mtp_h = if !pending_mtp_tokens.is_empty() {
            let bytes = (pending_mtp_tokens.len() + 1) * self.last_trunk_h.size_bytes;
            let mut buf = vec![0u8; bytes];
            d2h_via_pinned(
                &*self.backend,
                &mut buf,
                self.pending_mtp_h,
                0,
                pinned,
                stream,
            )?;
            buf
        } else {
            Vec::new()
        };
        Ok(NemoChonkPrefixCheckpoint {
            pos: self.pos,
            mtp_pos: self.mtp_pos,
            has_last_trunk_h: self.has_last_trunk_h,
            tokens,
            gdp_recur,
            gdp_conv,
            last_trunk_h,
            pending_mtp_tokens,
            pending_mtp_h,
            logits,
        })
    }

    pub fn restore_checkpoint(
        &mut self,
        cp: &NemoChonkPrefixCheckpoint,
        kv_pool: &mut Fp8KvPool<B>,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<()> {
        let rec_b = self.gdp.first().map_or(0, |g| g.recur.size_bytes);
        let conv_b = self.gdp.first().map_or(0, |g| g.conv.size_bytes);
        for (i, g) in self.gdp.iter().enumerate() {
            h2d_via_pinned(
                &*self.backend,
                g.recur,
                0,
                &cp.gdp_recur[i * rec_b..(i + 1) * rec_b],
                pinned,
                stream,
            )?;
            h2d_via_pinned(
                &*self.backend,
                g.conv,
                0,
                &cp.gdp_conv[i * conv_b..(i + 1) * conv_b],
                pinned,
                stream,
            )?;
        }
        h2d_via_pinned(
            &*self.backend,
            self.last_trunk_h,
            0,
            &cp.last_trunk_h,
            pinned,
            stream,
        )?;
        self.pos = cp.pos;
        self.mtp_pos = cp.mtp_pos;
        self.has_last_trunk_h = cp.has_last_trunk_h;
        self.pending_mtp_tokens = cp.pending_mtp_tokens.clone();
        if !cp.pending_mtp_h.is_empty() {
            h2d_via_pinned(
                &*self.backend,
                self.pending_mtp_h,
                0,
                &cp.pending_mtp_h,
                pinned,
                stream,
            )?;
        }
        self.truncate_pages_to(cp.pos.max(cp.mtp_pos), kv_pool, stream)?;
        if cp.tokens.len() == cp.pos {
            if self.suffix.len() >= cp.pos && self.suffix.as_slice()[..cp.pos] == cp.tokens[..] {
                self.suffix.truncate(cp.pos);
            } else {
                self.suffix.clear();
                self.suffix.extend(&cp.tokens);
            }
        } else if self.suffix.len() >= cp.pos {
            self.suffix.truncate(cp.pos);
        } else {
            self.suffix.clear();
        }
        Ok(())
    }

    pub fn capture_kv_snapshot(
        &self,
        kv_pool: &Fp8KvPool<B>,
        ik_pool: &NemoChonkIkPool<B>,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<NemoChonkKvSnapshot> {
        let pages_snap = kv_pool.capture_pages_snapshot(&self.pages, pinned, stream)?;
        let (ik_data, ik_scales_data) =
            ik_pool.capture_pages_snapshot(&self.pages, pinned, stream)?;
        Ok(NemoChonkKvSnapshot {
            pos: self.pos,
            pages_snap,
            ik_data,
            ik_scales_data,
        })
    }

    pub fn restore_kv_snapshot(
        &mut self,
        snap: &NemoChonkKvSnapshot,
        kv_pool: &mut Fp8KvPool<B>,
        ik_pool: &NemoChonkIkPool<B>,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<()> {
        if !self.pages.is_empty() {
            kv_pool.free_pages(&self.pages);
            self.pages.clear();
        }
        for _ in 0..snap.pages_snap.num_pages {
            self.pages.push(kv_pool.alloc_page()?);
        }
        if !self.pages.is_empty() {
            kv_pool.upload_page_table(
                self.page_table_gpu,
                self.page_table_pinned,
                &self.pages,
                stream,
            )?;
            kv_pool.restore_pages_snapshot(&self.pages, &snap.pages_snap, pinned, stream)?;
            ik_pool.restore_pages_snapshot(
                &self.pages,
                &snap.ik_data,
                snap.ik_scales_data.as_deref(),
                pinned,
                stream,
            )?;
        }
        Ok(())
    }
}

impl<B: ComputeBackend> Drop for NemoChonkSeqState<B> {
    fn drop(&mut self) {
        let _ = self.backend.free_device(self.page_table_gpu);
        let _ = self.backend.free_pinned(self.page_table_pinned);
        for g in &self.gdp {
            let _ = self.backend.free_device(g.recur);
            let _ = self.backend.free_device(g.conv);
        }
        let _ = self.backend.free_device(self.last_trunk_h);
        let _ = self.backend.free_device(self.pending_mtp_h);
    }
}

/// Reusable GPU activation & staging workspace sized for `max_rows`.
pub struct NemoChonkScratch<B: ComputeBackend> {
    backend: Arc<B>,
    pub max_rows: usize,
    pub indexer_max_rows: usize,
    pub score_stride: usize,
    pub max_splits: usize,

    // 3-Stream Wide Residual & sublayer buffers
    pub emb_in: DeviceBuf,    // [max_rows, 3072] f32
    pub streams: DeviceBuf,   // [max_rows, 3, 3072] f32
    pub x_mix: DeviceBuf,     // [max_rows, 3072] f32
    pub x_sc: DeviceBuf,      // [max_rows, 3072] f32
    pub x_ffn: DeviceBuf,     // [max_rows, 3072] f32
    pub u_mix: DeviceBuf,     // [max_rows, 3072] f32
    pub u_routed: DeviceBuf,  // [max_rows, 3072] f32
    pub u_ffn: DeviceBuf,     // [max_rows, 3072] f32
    pub final_h: DeviceBuf,   // [max_rows, 3072] f32

    // GDP scratch
    pub gdp_qkv: DeviceBuf,   // [max_rows, 16896] f32
    pub gdp_z: DeviceBuf,     // [max_rows, 1536] f32
    pub gdp_a: DeviceBuf,     // [max_rows, 24] f32
    pub gdp_b: DeviceBuf,     // [max_rows, 72] f32
    pub gdp_out: DeviceBuf,   // [max_rows, 1536] f32

    // DSA + NoPE Sparse MQA scratch
    pub dsa_q: DeviceBuf,      // [max_rows, 4096] f32
    pub dsa_k: DeviceBuf,      // [max_rows, 256] f32
    pub dsa_v: DeviceBuf,      // [max_rows, 256] f32
    pub dsa_q_ln: DeviceBuf,   // [max_rows, 3072] f32
    pub dsa_q_idx: DeviceBuf,  // [max_rows, 512] f32
    pub dsa_k_idx: DeviceBuf,  // [max_rows, 128] f32
    pub dsa_w_idx: DeviceBuf,  // [max_rows, 4] f32
    pub dsa_scores: DeviceBuf, // [indexer_max_rows, score_stride] f32
    pub dsa_topk: DeviceBuf,   // [max_rows, dsa_topk] u32
    pub dsa_part_o: DeviceBuf, // [16, n_q_heads, max_splits, 256] f32
    pub dsa_part_m: DeviceBuf, // [16, n_q_heads, max_splits] f32
    pub dsa_part_l: DeviceBuf, // [16, n_q_heads, max_splits] f32
    pub dsa_out: DeviceBuf,    // [max_rows, 4096] f32

    // Dense FFN (12288) & Shared Expert (4096) intermediate buffer + sparse W2 active-neuron indices
    pub ffn_inter: DeviceBuf,       // [max_rows, 12288] f32
    pub ffn_nz_meta: [DeviceBuf; 2], // 2x [1 + 12288] u32 ping-pong active-neuron lists for trunk
    pub mtp_nz_meta: DeviceBuf,     // [1 + 4096] u32 active-neuron list for MTP draft/verify

    // Latent Shortcut MoE (512 experts, top-10, latent=768, inter=4096)
    pub moe_z_in: DeviceBuf,      // [max_rows, 768] f32
    pub moe_z_norm: DeviceBuf,    // [max_rows, 768] f32
    pub router_logits: DeviceBuf, // [max_rows, 512] f32
    pub route: DeviceBuf,         // [max_rows, 20] u32 (10 IDs + 10 weights)
    pub moe_x16: DeviceBuf,       // [max_rows, 768] f16
    pub moe_mid: DeviceBuf,       // [max_rows * 10, 4096] f16
    pub moe_tmp: DeviceBuf,       // [max_rows * 10, 768] f32
    pub moe_desc: DeviceBuf,      // [moe_desc_stride] B
    pub moe_desc_stride: usize,
    pub d_mc_vram: DeviceBuf,     // [32] u32

    // MTP scratch
    pub mtp_h_in: DeviceBuf,  // [max_rows, 3072] f32
    pub mtp_cat: DeviceBuf,   // [max_rows, 6144] f32
    pub mtp_res: DeviceBuf,   // [max_rows, 3072] f32
    pub verify_emb0: DeviceBuf, // [3072] f32 saved anchor embedding for zero-sync draft->verify
    pub spec_d2h_buf: DeviceBuf, // [32 KiB] unified single-D2H payload (draft_ids + draft_q + verify_out)

    // LM Head & sampling
    pub logits: DeviceBuf,            // [16, vocab_size] f32
    pub argmax_scratch: DeviceBuf,    // [16 * 64] f32
    pub argmax_ids: DeviceBuf,        // [16] u32
    pub logits_filter_buf: DeviceBuf, // ~36 KiB

    // Shared verify scratch
    pub verify: Option<NemoChonkVerifyScratch<B>>,

    // Host pinned staging
    pub pinned_in: PinnedBuf,
    pub pinned_h_in: PinnedBuf,
    pub pinned_route: PinnedBuf,
    pub pinned_kv_stage: PinnedBuf,
    pub pinned_upload_done: Event,
    pinned_upload_pending: AtomicBool,
    pub vram_bytes: usize,
}

impl<B: ComputeBackend> NemoChonkScratch<B> {
    pub fn allocate(
        backend: Arc<B>,
        cfg: &NemoChonkConfig,
        max_rows: usize,
        max_seq: usize,
        enable_verify: bool,
    ) -> Result<Self> {
        let max_rows = max_rows.max(16);
        let h = cfg.hidden_size;
        let indexer_max_rows = max_rows.min(64).max(16);
        let score_stride = max_seq.next_multiple_of(64).max(2048);
        let max_splits = 16usize;
        let top_k = cfg.num_experts_per_tok;
        let latent = cfg.moe_latent_dim;
        let max_pairs = max_rows * top_k;
        let max_work = max_pairs.min(max_pairs / 16 + 528).max(32);
        // Reserve extra 80 * 512 B for decode MoE W1->W2 active-neuron bitmask (`rows <= 8`, `inter == 4096`).
        let moe_desc_stride = (max_work * 16 + max_pairs * 4 + 80 * 512 + 1024).next_multiple_of(256);

        let mut vram = 0usize;
        let mut alloc = |bytes: usize| -> Result<DeviceBuf> {
            let sz = bytes.max(64);
            let b = backend.alloc_device(sz)?;
            vram += sz;
            Ok(b)
        };

        let emb_in = alloc(max_rows * h * 4)?;
        let streams = alloc(max_rows * cfg.num_residuals * h * 4)?;
        let x_mix = alloc(max_rows * h * 4)?;
        let x_sc = alloc(max_rows * h * 4)?;
        let x_ffn = alloc(max_rows * h * 4)?;
        let u_mix = alloc(max_rows * h * 4)?;
        let u_routed = alloc(max_rows * h * 4)?;
        let u_ffn = alloc(max_rows * h * 4)?;
        let final_h = alloc(max_rows * h * 4)?;

        let gdp_qkv = alloc(max_rows * cfg.gdp_conv_dim() * 4)?;
        let gdp_z = alloc(max_rows * cfg.gdp_out_dim() * 4)?;
        let gdp_a = alloc(max_rows * cfg.gdp_heads * 4)?;
        let gdp_b = alloc(max_rows * cfg.gdp_beta_dim() * 4)?;
        let gdp_out = alloc(max_rows * cfg.gdp_out_dim() * 4)?;

        let q_dim = cfg.n_q_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let iq_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        let topk_cap = cfg.dsa_topk.max(cfg.mtp_dsa_topk).max(64);

        let dsa_q = alloc(max_rows * q_dim * 4)?;
        let dsa_k = alloc(max_rows * kv_dim * 4)?;
        let dsa_v = alloc(max_rows * kv_dim * 4)?;
        let dsa_q_ln = alloc(max_rows * h * 4)?;
        let dsa_q_idx = alloc(max_rows * iq_dim * 4)?;
        let dsa_k_idx = alloc(max_rows * cfg.dsa_head_dim * 4)?;
        let dsa_w_idx = alloc(max_rows * cfg.dsa_n_heads * 4)?;
        let dsa_scores = alloc(indexer_max_rows * score_stride * 4)?;
        let dsa_topk = alloc(max_rows * topk_cap * 4)?;
        let dsa_part_o = alloc(16 * cfg.n_q_heads * max_splits * cfg.head_dim * 4)?;
        let dsa_part_m = alloc(16 * cfg.n_q_heads * max_splits * 4)?;
        let dsa_part_l = alloc(16 * cfg.n_q_heads * max_splits * 4)?;
        let dsa_out = alloc(max_rows * q_dim * 4)?;

        let max_inter = cfg.dense_inter_size.max(cfg.moe_intermediate_size);
        let ffn_inter = alloc(max_rows * max_inter * 4)?;
        let ffn_nz_meta = [alloc((1 + max_inter) * 4)?, alloc((1 + max_inter) * 4)?];
        let mtp_nz_meta = alloc((1 + cfg.moe_intermediate_size) * 4)?;
        {
            let init_stream = backend.create_stream(smalltide_core::backend::QueueKind::Compute)?;
            backend.zero_f32(ffn_nz_meta[0], 1, init_stream)?;
            backend.zero_f32(ffn_nz_meta[1], 1, init_stream)?;
            backend.zero_f32(mtp_nz_meta, 1, init_stream)?;
            backend.sync_stream(init_stream)?;
            backend.destroy_stream(init_stream)?;
        }

        let moe_z_in = alloc(max_rows * latent * 4)?;
        let moe_z_norm = alloc(max_rows * latent * 4)?;
        let router_logits = alloc(max_rows * cfg.num_experts * 4)?;
        let route = alloc(max_rows * (2 * top_k) * 4)?;
        let moe_x16 = alloc(max_rows * latent * 2)?;
        let moe_mid = alloc(max_pairs * cfg.moe_intermediate_size * 2)?;
        let moe_tmp = alloc(max_pairs * latent * 4)?;
        let moe_desc = alloc(moe_desc_stride)?;
        let d_mc_vram = alloc(32 * 4)?;

        let mtp_h_in = alloc(max_rows * h * 4)?;
        let mtp_cat = alloc(max_rows * 2 * h * 4)?;
        let mtp_res = alloc(max_rows * h * 4)?;
        let verify_emb0 = alloc(h * 4)?;
        let spec_d2h_buf = alloc(32 * 1024)?;

        let logits = alloc(NC_BATCH_SPEC_MAX_ROWS * cfg.vocab_size * 4)?;
        let argmax_rows = NC_VERIFY_MAX_ROWS.max(NC_BATCH_SPEC_MAX_ROWS);
        let argmax_scratch = alloc(argmax_rows * 64 * 4)?;
        let argmax_ids = alloc(argmax_rows * 4)?;
        let logits_filter_buf =
            alloc((NC_BATCH_SPEC_MAX_ROWS * (1 + 32 + 1 + 2 * 256)) * 4 + 256)?;

        let verify = if enable_verify {
            let v = NemoChonkVerifyScratch::allocate(Arc::clone(&backend), cfg)?;
            vram += v.vram_bytes;
            Some(v)
        } else {
            None
        };

        let pinned_in = backend.alloc_pinned(max_rows * h * 4)?;
        let pinned_h_in = backend.alloc_pinned(NC_VERIFY_MAX_ROWS * h * 4)?;
        let pinned_route = backend.alloc_pinned(max_rows * (2 * top_k) * 4)?;
        let pinned_kv_stage = backend.alloc_pinned(4usize << 20)?;
        let pinned_upload_done = backend.create_event()?;

        Ok(Self {
            backend,
            max_rows,
            indexer_max_rows,
            score_stride,
            max_splits,
            emb_in,
            streams,
            x_mix,
            x_sc,
            x_ffn,
            u_mix,
            u_routed,
            u_ffn,
            final_h,
            gdp_qkv,
            gdp_z,
            gdp_a,
            gdp_b,
            gdp_out,
            dsa_q,
            dsa_k,
            dsa_v,
            dsa_q_ln,
            dsa_q_idx,
            dsa_k_idx,
            dsa_w_idx,
            dsa_scores,
            dsa_topk,
            dsa_part_o,
            dsa_part_m,
            dsa_part_l,
            dsa_out,
            ffn_inter,
            ffn_nz_meta,
            mtp_nz_meta,
            moe_z_in,
            moe_z_norm,
            router_logits,
            route,
            moe_x16,
            moe_mid,
            moe_tmp,
            moe_desc,
            moe_desc_stride,
            d_mc_vram,
            mtp_h_in,
            mtp_cat,
            mtp_res,
            verify_emb0,
            spec_d2h_buf,
            logits,
            argmax_scratch,
            argmax_ids,
            logits_filter_buf,
            verify,
            pinned_in,
            pinned_h_in,
            pinned_route,
            pinned_kv_stage,
            pinned_upload_done,
            pinned_upload_pending: AtomicBool::new(false),
            vram_bytes: vram,
        })
    }

    pub fn wait_pinned_uploads(&self) -> Result<()> {
        if self.pinned_upload_pending.swap(false, Ordering::AcqRel) {
            self.backend.sync_event(self.pinned_upload_done)?;
        }
        Ok(())
    }

    pub fn mark_pinned_uploads(&self, stream: Stream) -> Result<()> {
        self.backend.record_event(self.pinned_upload_done, stream)?;
        self.pinned_upload_pending.store(true, Ordering::Release);
        Ok(())
    }
}

impl<B: ComputeBackend> Drop for NemoChonkScratch<B> {
    fn drop(&mut self) {
        let _ = self.wait_pinned_uploads();
        let _ = self.backend.destroy_event(self.pinned_upload_done);
        let bufs = [
            self.emb_in,
            self.streams,
            self.x_mix,
            self.x_sc,
            self.x_ffn,
            self.u_mix,
            self.u_routed,
            self.u_ffn,
            self.final_h,
            self.gdp_qkv,
            self.gdp_z,
            self.gdp_a,
            self.gdp_b,
            self.gdp_out,
            self.dsa_q,
            self.dsa_k,
            self.dsa_v,
            self.dsa_q_ln,
            self.dsa_q_idx,
            self.dsa_k_idx,
            self.dsa_w_idx,
            self.dsa_scores,
            self.dsa_topk,
            self.dsa_part_o,
            self.dsa_part_m,
            self.dsa_part_l,
            self.dsa_out,
            self.ffn_inter,
            self.ffn_nz_meta[0],
            self.ffn_nz_meta[1],
            self.mtp_nz_meta,
            self.moe_z_in,
            self.moe_z_norm,
            self.router_logits,
            self.route,
            self.moe_x16,
            self.moe_mid,
            self.moe_tmp,
            self.moe_desc,
            self.d_mc_vram,
            self.mtp_h_in,
            self.mtp_cat,
            self.mtp_res,
            self.verify_emb0,
            self.spec_d2h_buf,
            self.logits,
            self.argmax_scratch,
            self.argmax_ids,
            self.logits_filter_buf,
        ];
        for b in bufs {
            let _ = self.backend.free_device(b);
        }
        let _ = self.backend.free_pinned(self.pinned_in);
        let _ = self.backend.free_pinned(self.pinned_h_in);
        let _ = self.backend.free_pinned(self.pinned_route);
        let _ = self.backend.free_pinned(self.pinned_kv_stage);
    }
}
