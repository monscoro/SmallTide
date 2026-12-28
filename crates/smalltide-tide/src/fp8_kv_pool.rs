//! Model-agnostic Unified Paged FP8 KV Cache Pool (64 tokens/page) for sparse/full attention
//! layers (e.g. Qwen4 QSA `10L x 2KV x 256`, NemoChonk DSA `8L x 1KV x 256`, GLM-5 DSA).
//!
//! Features:
//! - Min-heap free page allocator (`BinaryHeap<Reverse<u32>>`) so active allocations always pack
//!   into the lowest physical page IDs, enabling fragmentation-free elastic KV shrinking.
//! - Zero-peak-spike `resize_buffers` (stages live pages to host RAM and frees ALL old GPU buffers
//!   before allocating new ones so Windows WDDM never spills to shared system memory).
//! - Batched pinned-DMA `capture_pages_snapshot` / `restore_pages_snapshot` for lane parking &
//!   idle long-context host-RAM offload.

use smalltide_core::{ComputeBackend, DeviceBuf, Event, PinnedBuf, Result, SmallTideError, Stream};
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const FP8_KV_PAGE_POS: usize = 64;

/// Host-RAM snapshot of a sequence's active FP8 KV pages (only active `pages.len() * 64` positions).
pub struct Fp8KvPagesSnapshot {
    pub num_pages: usize,
    pub num_attn_layers: usize,
    pub page_kv_bytes: usize,
    pub page_sc_bytes: usize,
    /// Flat per-layer packed bytes: for each layer `0..num_attn_layers`,
    /// `num_pages * (2 * page_kv_bytes + 2 * page_sc_bytes)` ordered `[k_data, k_scales, v_data, v_scales]`.
    pub data: Vec<u8>,
}

impl Fp8KvPagesSnapshot {
    pub fn host_bytes(&self) -> usize {
        self.data.len()
    }
}

/// Copies `src` (host bytes) to `dst` at `dst_offset` using `pinned` in chunks.
pub fn h2d_via_pinned<B: ComputeBackend>(
    backend: &B,
    dst: DeviceBuf,
    dst_offset: usize,
    src: &[u8],
    pinned: PinnedBuf,
    stream: Stream,
) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    let chunk = pinned.size_bytes.max(4096);
    let mut off = 0usize;
    while off < src.len() {
        let take = (src.len() - off).min(chunk);
        unsafe {
            let sl = backend.pinned_as_mut_slice(pinned)?;
            sl[..take].copy_from_slice(&src[off..off + take]);
        }
        backend.memcpy_h2d_async(dst, dst_offset + off, pinned, 0, take, stream)?;
        backend.sync_stream(stream)?;
        off += take;
    }
    Ok(())
}

/// Copies `dst.len()` bytes from `src` at `src_offset` into `dst` (host bytes) via `pinned`.
pub fn d2h_via_pinned<B: ComputeBackend>(
    backend: &B,
    dst: &mut [u8],
    src: DeviceBuf,
    src_offset: usize,
    pinned: PinnedBuf,
    stream: Stream,
) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    let chunk = pinned.size_bytes.max(4096);
    let mut off = 0usize;
    while off < dst.len() {
        let take = (dst.len() - off).min(chunk);
        backend.memcpy_d2h_async(pinned, 0, src, src_offset + off, take, stream)?;
        backend.sync_stream(stream)?;
        unsafe {
            let sl = backend.pinned_as_mut_slice(pinned)?;
            dst[off..off + take].copy_from_slice(&sl[..take]);
        }
        off += take;
    }
    Ok(())
}

/// Total VRAM bytes per physical 64-token page across all `num_attn_layers` (FP8 E4M3 + f32 scale).
pub fn fp8_kv_bytes_per_page(num_attn_layers: usize, n_kv_heads: usize, head_dim: usize) -> usize {
    let kv_page = FP8_KV_PAGE_POS * n_kv_heads * head_dim;
    let sc_page = FP8_KV_PAGE_POS * n_kv_heads * 4;
    num_attn_layers * 2 * (kv_page + sc_page)
}

/// Total VRAM bytes per physical 64-token page across all `num_attn_layers` (native BF16, zero scales).
pub fn bf16_kv_bytes_per_page(num_attn_layers: usize, n_kv_heads: usize, head_dim: usize) -> usize {
    let kv_page = FP8_KV_PAGE_POS * n_kv_heads * head_dim * 2;
    num_attn_layers * 2 * kv_page
}

/// Physical FP8 or native BF16 KV pool shared across all sequences/lanes for `num_attn_layers`.
pub struct Fp8KvPool<B: ComputeBackend> {
    backend: Arc<B>,
    pub num_attn_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub total_pages: usize,
    /// When `true`, stores native BF16 (`2 B/elem`, zero scale buffers); when `false`, stores FP8 E4M3 + `f32` scales.
    pub bf16_mode: bool,
    /// Per attention layer: `k_cache [total_pages * 64, n_kv_heads, head_dim]` (`u8` FP8 or `u16` BF16)
    pub k_cache: Vec<DeviceBuf>,
    /// Per attention layer: `k_scales [total_pages * 64, n_kv_heads]` `f32` (empty when `bf16_mode == true`)
    pub k_scales: Vec<DeviceBuf>,
    /// Per attention layer: `v_cache [total_pages * 64, n_kv_heads, head_dim]` (`u8` FP8 or `u16` BF16)
    pub v_cache: Vec<DeviceBuf>,
    /// Per attention layer: `v_scales [total_pages * 64, n_kv_heads]` `f32` (empty when `bf16_mode == true`)
    pub v_scales: Vec<DeviceBuf>,
    /// Min-heap of free physical page indices so allocations always pack into the lowest IDs.
    free_pages: BinaryHeap<Reverse<u32>>,
    page_table_upload_done: Event,
    page_table_upload_pending: AtomicBool,
    pub vram_bytes: usize,
}

impl<B: ComputeBackend> Fp8KvPool<B> {
    /// Total VRAM bytes per physical page across all `num_attn_layers` (FP8 mode).
    pub fn bytes_per_page_for(num_attn_layers: usize, n_kv_heads: usize, head_dim: usize) -> usize {
        fp8_kv_bytes_per_page(num_attn_layers, n_kv_heads, head_dim)
    }

    /// Total VRAM bytes per physical page across all `num_attn_layers` for the specified mode.
    pub fn bytes_per_page_for_mode(
        num_attn_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        bf16_mode: bool,
    ) -> usize {
        if bf16_mode {
            bf16_kv_bytes_per_page(num_attn_layers, n_kv_heads, head_dim)
        } else {
            fp8_kv_bytes_per_page(num_attn_layers, n_kv_heads, head_dim)
        }
    }

    pub fn bytes_per_page(&self) -> usize {
        Self::bytes_per_page_for_mode(
            self.num_attn_layers,
            self.n_kv_heads,
            self.head_dim,
            self.bf16_mode,
        )
    }

    pub fn allocate(
        backend: Arc<B>,
        num_attn_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_total_tokens: usize,
    ) -> Result<Self> {
        Self::allocate_with_mode(
            backend,
            num_attn_layers,
            n_kv_heads,
            head_dim,
            max_total_tokens,
            false,
        )
    }

    pub fn allocate_with_mode(
        backend: Arc<B>,
        num_attn_layers: usize,
        n_kv_heads: usize,
        head_dim: usize,
        max_total_tokens: usize,
        bf16_mode: bool,
    ) -> Result<Self> {
        let total_pages = max_total_tokens.div_ceil(FP8_KV_PAGE_POS).max(16);
        let total_slots = total_pages * FP8_KV_PAGE_POS;
        let elem_bytes = if bf16_mode { 2 } else { 1 };
        let kv_bytes = total_slots * n_kv_heads * head_dim * elem_bytes;
        let sc_bytes = if bf16_mode {
            0
        } else {
            total_slots * n_kv_heads * 4
        };

        let mut k_cache = Vec::with_capacity(num_attn_layers);
        let mut k_scales = Vec::with_capacity(if bf16_mode { 0 } else { num_attn_layers });
        let mut v_cache = Vec::with_capacity(num_attn_layers);
        let mut v_scales = Vec::with_capacity(if bf16_mode { 0 } else { num_attn_layers });
        let mut vram_bytes = 0usize;

        for _ in 0..num_attn_layers {
            k_cache.push(backend.alloc_device(kv_bytes)?);
            v_cache.push(backend.alloc_device(kv_bytes)?);
            if !bf16_mode {
                k_scales.push(backend.alloc_device(sc_bytes)?);
                v_scales.push(backend.alloc_device(sc_bytes)?);
            }
            vram_bytes += 2 * (kv_bytes + sc_bytes);
        }

        let free_pages: BinaryHeap<Reverse<u32>> = (0..total_pages as u32).map(Reverse).collect();
        let page_table_upload_done = backend.create_event()?;
        Ok(Self {
            backend,
            num_attn_layers,
            n_kv_heads,
            head_dim,
            total_pages,
            bf16_mode,
            k_cache,
            k_scales,
            v_cache,
            v_scales,
            free_pages,
            page_table_upload_done,
            page_table_upload_pending: AtomicBool::new(false),
            vram_bytes,
        })
    }

    pub fn free_page_count(&self) -> usize {
        self.free_pages.len()
    }

    pub fn used_page_count(&self) -> usize {
        self.total_pages.saturating_sub(self.free_pages.len())
    }

    pub fn alloc_page(&mut self) -> Result<u32> {
        self.free_pages.pop().map(|Reverse(p)| p).ok_or_else(|| {
            SmallTideError::Backend {
                backend: "fp8-kv",
                message: format!(
                    "Fp8KvPool exhausted (all {} pages = {} tokens in use)",
                    self.total_pages,
                    self.total_pages * FP8_KV_PAGE_POS
                ),
            }
        })
    }

    pub fn free_pages(&mut self, pages: &[u32]) {
        for &p in pages {
            self.free_pages.push(Reverse(p));
        }
    }

    /// Resizes the shared FP8 KV pool to `new_total_pages`, preserving pages `0..live_pages_bound.min(new_total_pages)`.
    ///
    /// Stages live data into temporary host RAM and frees ALL old device buffers BEFORE allocating
    /// the new buffers so old + new KV buffers never coexist in VRAM (prevents Windows WDDM spills).
    pub fn resize_buffers(
        &mut self,
        new_total_pages: usize,
        live_pages_bound: usize,
        stream: Stream,
    ) -> Result<()> {
        let new_total_pages = new_total_pages.max(16);
        let old_pages = self.total_pages;
        if new_total_pages == old_pages {
            return Ok(());
        }
        let copy_pages = live_pages_bound.min(old_pages).min(new_total_pages);
        let elem_bytes = if self.bf16_mode { 2 } else { 1 };
        let page_kv_bytes = FP8_KV_PAGE_POS * self.n_kv_heads * self.head_dim * elem_bytes;
        let page_sc_bytes = if self.bf16_mode {
            0
        } else {
            FP8_KV_PAGE_POS * self.n_kv_heads * 4
        };
        let copy_kv_bytes = copy_pages * page_kv_bytes;
        let copy_sc_bytes = copy_pages * page_sc_bytes;

        let mut saved_k: Vec<Vec<u8>> = Vec::with_capacity(self.num_attn_layers);
        let mut saved_ks: Vec<Vec<u8>> = Vec::with_capacity(if self.bf16_mode { 0 } else { self.num_attn_layers });
        let mut saved_v: Vec<Vec<u8>> = Vec::with_capacity(self.num_attn_layers);
        let mut saved_vs: Vec<Vec<u8>> = Vec::with_capacity(if self.bf16_mode { 0 } else { self.num_attn_layers });
        if copy_pages > 0 {
            self.backend.sync_stream(stream)?;
            for l in 0..self.num_attn_layers {
                let mut bk = vec![0u8; copy_kv_bytes];
                let mut bv = vec![0u8; copy_kv_bytes];
                self.backend.memcpy_d2h_sync(&mut bk, self.k_cache[l].slice(0, copy_kv_bytes), 0, stream)?;
                self.backend.memcpy_d2h_sync(&mut bv, self.v_cache[l].slice(0, copy_kv_bytes), 0, stream)?;
                saved_k.push(bk);
                saved_v.push(bv);
                if !self.bf16_mode {
                    let mut bks = vec![0u8; copy_sc_bytes];
                    let mut bvs = vec![0u8; copy_sc_bytes];
                    self.backend.memcpy_d2h_sync(&mut bks, self.k_scales[l].slice(0, copy_sc_bytes), 0, stream)?;
                    self.backend.memcpy_d2h_sync(&mut bvs, self.v_scales[l].slice(0, copy_sc_bytes), 0, stream)?;
                    saved_ks.push(bks);
                    saved_vs.push(bvs);
                }
            }
        }

        // Free ALL old device buffers BEFORE allocating new ones (0 peak VRAM spike!).
        for b in self.k_cache.drain(..) {
            self.backend.free_device(b)?;
        }
        for b in self.k_scales.drain(..) {
            self.backend.free_device(b)?;
        }
        for b in self.v_cache.drain(..) {
            self.backend.free_device(b)?;
        }
        for b in self.v_scales.drain(..) {
            self.backend.free_device(b)?;
        }

        let new_kv_bytes = new_total_pages * page_kv_bytes;
        let new_sc_bytes = new_total_pages * page_sc_bytes;
        let mut vram_bytes = 0usize;
        for _ in 0..self.num_attn_layers {
            self.k_cache.push(self.backend.alloc_device(new_kv_bytes)?);
            self.v_cache.push(self.backend.alloc_device(new_kv_bytes)?);
            if !self.bf16_mode {
                self.k_scales.push(self.backend.alloc_device(new_sc_bytes)?);
                self.v_scales.push(self.backend.alloc_device(new_sc_bytes)?);
            }
            vram_bytes += 2 * (new_kv_bytes + new_sc_bytes);
        }

        if copy_pages > 0 {
            let chunk_bytes = copy_kv_bytes.max(copy_sc_bytes).min(16usize << 20).max(4096);
            let stage = self.backend.alloc_pinned(chunk_bytes)?;
            let copy_res: Result<()> = (|| {
                for l in 0..self.num_attn_layers {
                    h2d_via_pinned(&*self.backend, self.k_cache[l], 0, &saved_k[l], stage, stream)?;
                    h2d_via_pinned(&*self.backend, self.v_cache[l], 0, &saved_v[l], stage, stream)?;
                    if !self.bf16_mode {
                        h2d_via_pinned(&*self.backend, self.k_scales[l], 0, &saved_ks[l], stage, stream)?;
                        h2d_via_pinned(&*self.backend, self.v_scales[l], 0, &saved_vs[l], stage, stream)?;
                    }
                }
                Ok(())
            })();
            let _ = self.backend.free_pinned(stage);
            copy_res?;
        }

        if new_total_pages > old_pages {
            for p in old_pages as u32..new_total_pages as u32 {
                self.free_pages.push(Reverse(p));
            }
        } else {
            let limit = new_total_pages as u32;
            let kept: Vec<Reverse<u32>> = self
                .free_pages
                .drain()
                .filter(|&Reverse(p)| p < limit)
                .collect();
            self.free_pages = BinaryHeap::from(kept);
        }
        self.total_pages = new_total_pages;
        self.vram_bytes = vram_bytes;
        Ok(())
    }

    /// Uploads a sequence's page table (`&[u32]`) into `dst_gpu` via `pinned`.
    pub fn upload_page_table(
        &self,
        dst_gpu: DeviceBuf,
        pinned: PinnedBuf,
        pages: &[u32],
        stream: Stream,
    ) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        if self.page_table_upload_pending.swap(false, Ordering::AcqRel) {
            self.backend.sync_event(self.page_table_upload_done)?;
        }
        let nbytes = pages.len() * 4;
        unsafe {
            let sl = self.backend.pinned_as_mut_slice(pinned)?;
            let src = std::slice::from_raw_parts(pages.as_ptr() as *const u8, nbytes);
            sl[..nbytes].copy_from_slice(src);
        }
        self.backend
            .memcpy_h2d_async(dst_gpu, 0, pinned, 0, nbytes, stream)?;
        self.backend.record_event(self.page_table_upload_done, stream)?;
        self.page_table_upload_pending.store(true, Ordering::Release);
        Ok(())
    }

    /// Captures all active FP8 KV pages (`pages`) across all attention layers into Host RAM.
    pub fn capture_pages_snapshot(
        &self,
        pages: &[u32],
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<Fp8KvPagesSnapshot> {
        let elem_bytes = if self.bf16_mode { 2 } else { 1 };
        let page_kv_bytes = FP8_KV_PAGE_POS * self.n_kv_heads * self.head_dim * elem_bytes;
        let page_sc_bytes = if self.bf16_mode {
            0
        } else {
            FP8_KV_PAGE_POS * self.n_kv_heads * 4
        };
        let per_page_bytes = 2 * (page_kv_bytes + page_sc_bytes);
        let total_bytes = self.num_attn_layers * pages.len() * per_page_bytes;
        let mut data = vec![0u8; total_bytes];
        if pages.is_empty() {
            return Ok(Fp8KvPagesSnapshot {
                num_pages: 0,
                num_attn_layers: self.num_attn_layers,
                page_kv_bytes,
                page_sc_bytes,
                data,
            });
        }
        let max_pages_per_batch = (pinned.size_bytes / per_page_bytes).max(1);
        let mut cursor = 0usize;
        for l in 0..self.num_attn_layers {
            let mut p_off = 0usize;
            while p_off < pages.len() {
                let take = (pages.len() - p_off).min(max_pages_per_batch);
                for j in 0..take {
                    let phys = pages[p_off + j] as usize;
                    let base = j * per_page_bytes;
                    self.backend.memcpy_d2h_async(
                        pinned,
                        base,
                        self.k_cache[l],
                        phys * page_kv_bytes,
                        page_kv_bytes,
                        stream,
                    )?;
                    if page_sc_bytes > 0 {
                        self.backend.memcpy_d2h_async(
                            pinned,
                            base + page_kv_bytes,
                            self.k_scales[l],
                            phys * page_sc_bytes,
                            page_sc_bytes,
                            stream,
                        )?;
                    }
                    self.backend.memcpy_d2h_async(
                        pinned,
                        base + page_kv_bytes + page_sc_bytes,
                        self.v_cache[l],
                        phys * page_kv_bytes,
                        page_kv_bytes,
                        stream,
                    )?;
                    if page_sc_bytes > 0 {
                        self.backend.memcpy_d2h_async(
                            pinned,
                            base + 2 * page_kv_bytes + page_sc_bytes,
                            self.v_scales[l],
                            phys * page_sc_bytes,
                            page_sc_bytes,
                            stream,
                        )?;
                    }
                }
                self.backend.sync_stream(stream)?;
                let nbytes = take * per_page_bytes;
                unsafe {
                    let sl = self.backend.pinned_as_mut_slice(pinned)?;
                    data[cursor..cursor + nbytes].copy_from_slice(&sl[..nbytes]);
                }
                cursor += nbytes;
                p_off += take;
            }
        }
        Ok(Fp8KvPagesSnapshot {
            num_pages: pages.len(),
            num_attn_layers: self.num_attn_layers,
            page_kv_bytes,
            page_sc_bytes,
            data,
        })
    }

    /// Restores a host-RAM FP8 KV snapshot into newly allocated physical `pages`.
    pub fn restore_pages_snapshot(
        &self,
        pages: &[u32],
        snap: &Fp8KvPagesSnapshot,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<()> {
        if snap.num_pages == 0 {
            return Ok(());
        }
        if pages.len() < snap.num_pages || snap.num_attn_layers != self.num_attn_layers {
            return Err(SmallTideError::InvalidModel(format!(
                "KV snapshot mismatch: pages {} < {} or layers {} != {}",
                pages.len(),
                snap.num_pages,
                snap.num_attn_layers,
                self.num_attn_layers
            )));
        }
        let page_kv_bytes = snap.page_kv_bytes;
        let page_sc_bytes = snap.page_sc_bytes;
        let expected_sc = if self.bf16_mode {
            0
        } else {
            FP8_KV_PAGE_POS * self.n_kv_heads * 4
        };
        if page_sc_bytes != expected_sc {
            return Err(SmallTideError::InvalidModel(format!(
                "KV snapshot mode mismatch: page_sc_bytes {} != expected {}",
                page_sc_bytes, expected_sc
            )));
        }
        let per_page_bytes = 2 * (page_kv_bytes + page_sc_bytes);
        let max_pages_per_batch = (pinned.size_bytes / per_page_bytes).max(1);
        let mut cursor = 0usize;
        for l in 0..self.num_attn_layers {
            let mut p_off = 0usize;
            while p_off < snap.num_pages {
                let take = (snap.num_pages - p_off).min(max_pages_per_batch);
                let nbytes = take * per_page_bytes;
                unsafe {
                    let sl = self.backend.pinned_as_mut_slice(pinned)?;
                    sl[..nbytes].copy_from_slice(&snap.data[cursor..cursor + nbytes]);
                }
                for j in 0..take {
                    let phys = pages[p_off + j] as usize;
                    let base = j * per_page_bytes;
                    self.backend.memcpy_h2d_async(
                        self.k_cache[l],
                        phys * page_kv_bytes,
                        pinned,
                        base,
                        page_kv_bytes,
                        stream,
                    )?;
                    if page_sc_bytes > 0 {
                        self.backend.memcpy_h2d_async(
                            self.k_scales[l],
                            phys * page_sc_bytes,
                            pinned,
                            base + page_kv_bytes,
                            page_sc_bytes,
                            stream,
                        )?;
                    }
                    self.backend.memcpy_h2d_async(
                        self.v_cache[l],
                        phys * page_kv_bytes,
                        pinned,
                        base + page_kv_bytes + page_sc_bytes,
                        page_kv_bytes,
                        stream,
                    )?;
                    if page_sc_bytes > 0 {
                        self.backend.memcpy_h2d_async(
                            self.v_scales[l],
                            phys * page_sc_bytes,
                            pinned,
                            base + 2 * page_kv_bytes + page_sc_bytes,
                            page_sc_bytes,
                            stream,
                        )?;
                    }
                }
                self.backend.sync_stream(stream)?;
                cursor += nbytes;
                p_off += take;
            }
        }
        Ok(())
    }
}

impl<B: ComputeBackend> Drop for Fp8KvPool<B> {
    fn drop(&mut self) {
        if self.page_table_upload_pending.swap(false, Ordering::AcqRel) {
            let _ = self.backend.sync_event(self.page_table_upload_done);
        }
        let _ = self.backend.destroy_event(self.page_table_upload_done);
        for b in self.k_cache.drain(..) {
            let _ = self.backend.free_device(b);
        }
        for b in self.k_scales.drain(..) {
            let _ = self.backend.free_device(b);
        }
        for b in self.v_cache.drain(..) {
            let _ = self.backend.free_device(b);
        }
        for b in self.v_scales.drain(..) {
            let _ = self.backend.free_device(b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bytes_per_page_matches_qwen4_and_nemochonk_geometries() {
        // Qwen4 QSA: 10 layers, 2 KV heads, 256 head_dim -> 665,600 B/page (~325 MiB @ 32K)
        let qwen4_bpp = fp8_kv_bytes_per_page(10, 2, 256);
        assert_eq!(qwen4_bpp, 665_600);
        assert_eq!(512 * qwen4_bpp, 340_787_200);

        // NemoChonk DSA: 8 layers, 1 KV head, 256 head_dim -> 266,240 B/page (~4.06 GiB @ 1M!)
        let nano_bpp = fp8_kv_bytes_per_page(8, 1, 256);
        assert_eq!(nano_bpp, 266_240);
        assert_eq!(16_384 * nano_bpp, 4_362_076_160);

        // NemoChonk DSA Strict BF16: 8 layers, 1 KV head, 256 head_dim, 2 B/elem, zero scales -> 524,288 B/page (1,024 B/tok/layer)
        let nano_bf16_bpp = bf16_kv_bytes_per_page(8, 1, 256);
        assert_eq!(nano_bf16_bpp, 524_288);
        assert_eq!(nano_bf16_bpp / 64 / 8, 1_024);
    }

    #[test]
    fn min_heap_free_pages_packs_lowest_ids_first() {
        let mut heap: BinaryHeap<Reverse<u32>> = (0..16u32).map(Reverse).collect();
        let p0 = heap.pop().unwrap().0;
        let p1 = heap.pop().unwrap().0;
        let p2 = heap.pop().unwrap().0;
        assert_eq!((p0, p1, p2), (0, 1, 2));
        heap.push(Reverse(2));
        heap.push(Reverse(0));
        heap.push(Reverse(1));
        for p in 16..24u32 {
            heap.push(Reverse(p));
        }
        let next: Vec<u32> = (0..4).map(|_| heap.pop().unwrap().0).collect();
        assert_eq!(next, vec![0, 1, 2, 3]);
    }
}
