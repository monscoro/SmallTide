//! Per-sequence runtime state (GDN recurrent states, QSA indexer states, PLE dilated-conv state)
//! and reusable GPU scratch buffers for Qwen4-35B-A3B.

use crate::config::Qwen4Config;
use crate::dflash2::DFlash2KvSnapshot;
use crate::kv_pager::{
    d2h_via_pinned, h2d_via_pinned, Qwen4KvPagesSnapshot, Qwen4KvPool, QWEN4_KV_PAGE_POS,
};
use crate::vision::Qwen4ImageSpan;
use smalltide_core::{ComputeBackend, DeviceBuf, Event, PinnedBuf, Result, Stream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Runtime state of one Gated DeltaNet (`linear_attention`) layer for one sequence.
/// Total size: `32 * 128 * 128 * 4` (2.0 MiB) + `3 * 8192 * 4` (96 KiB) = `2.09 MiB` / layer.
pub struct Qwen4GdnLayerState {
    /// `[num_v_heads=32, head_v_dim=128, head_k_dim=128]` f32 recurrent state (v-major).
    pub ssm: DeviceBuf,
    /// `[3, conv_dim=8192]` f32 causal conv1d ring state.
    pub conv: DeviceBuf,
}

/// Runtime state of Layer-1 PLE dilated conv (`k=4, dilation=3`, `state_len=9`) + token history.
pub struct Qwen4PleState {
    /// `[9, hc_hidden=8192]` f32 dilated conv1d state (`288 KiB`).
    pub conv: DeviceBuf,
    /// Previous 2 tokens `[t-2, t-1]` (initialized to `[eos_token_id, eos_token_id]`).
    pub prev_tokens: [u32; 2],
    pub prev_tokens_snap: [u32; 2],
}

/// Runtime state of one QSA (`full_attention`) layer's KPool-4 indexer for one sequence.
pub struct Qwen4QsaLayerState {
    /// Compressed keys `[max_groups, 128]` FP16 (`max_groups = max_seq / 4`).
    pub ik_comp: DeviceBuf,
    /// Incomplete group raw tail `[4, 128]` f32 (for `pos % 4` tokens).
    pub ik_tail: DeviceBuf,
}

/// Per-lane snapshot buffers for Wave 5B multi-lane batched verify (`B <= 8`).
pub struct Qwen4VerifyLaneSnap {
    pub gdn_ssm_snap: Vec<DeviceBuf>,
    pub gdn_conv_hist: Vec<DeviceBuf>,
    pub qsa_ik_tail_snap: Vec<DeviceBuf>,
    pub ple_conv_hist: DeviceBuf,
}

/// Shared DFlash2 verify/rollback buffers (allocated ONCE on `Qwen4Scratch`).
/// Lane 0 uses the top-level fields directly (0 overhead on 16 GB cards & B=1);
/// Wave 5B multi-lane batched verify (`B = 2..8`) uses `extra_lanes[0..num_verify_lanes - 1]`
/// and flat `gdn_verify_*` / `qsa_verify_idx_qk` sized for up to `32` verify rows!
pub struct Qwen4VerifyScratch<B: ComputeBackend> {
    backend: Arc<B>,
    /// Ping-pong GDN SSM output buffers (`30 x 2.0 MiB = 60 MiB`) for zero-copy verify (lane 0).
    pub gdn_ssm_snap: Vec<DeviceBuf>,
    /// Pre-verify GDN conv history (`30 x [3+8, 8192] f32`, lane 0).
    pub gdn_conv_hist: Vec<DeviceBuf>,
    /// Saved verify inputs (`30 x [max_verify_rows, 8192]` qkv, `[max_verify_rows, 32]` beta/g).
    pub gdn_verify_qkv: Vec<DeviceBuf>,
    pub gdn_verify_beta: Vec<DeviceBuf>,
    pub gdn_verify_g: Vec<DeviceBuf>,
    /// Ping-pong alternate verify inputs (Wave 13A.1 lazy-commit GDN).
    pub gdn_verify_qkv_prev: Vec<DeviceBuf>,
    pub gdn_verify_beta_prev: Vec<DeviceBuf>,
    pub gdn_verify_g_prev: Vec<DeviceBuf>,
    /// Saved QSA indexer tail (lane 0) & verify `index_qk` (`10 x [max_verify_rows, 640]`).
    pub qsa_ik_tail_snap: Vec<DeviceBuf>,
    pub qsa_verify_idx_qk: Vec<DeviceBuf>,
    /// Pre-verify PLE dilated conv history `[9 + 8, 8192] f32` (lane 0).
    pub ple_conv_hist: DeviceBuf,
    /// Additional per-lane snapshot sets for `b = 1..num_verify_lanes` (Wave 5B).
    pub extra_lanes: Vec<Qwen4VerifyLaneSnap>,
    pub max_verify_lanes: usize,
    pub max_verify_rows: usize,
    pub vram_bytes: usize,
}

impl<B: ComputeBackend> Qwen4VerifyScratch<B> {
    pub fn allocate(backend: Arc<B>, cfg: &Qwen4Config, num_verify_lanes: usize) -> Result<Self> {
        let max_verify_lanes = num_verify_lanes.clamp(1, 8);
        let max_verify_rows = if max_verify_lanes > 1 { 64usize } else { 32usize };
        let n_lin = cfg.num_linear_layers();
        let n_full = cfg.num_full_layers();
        let ssm_elem_bytes = if backend.qwen4_gdn_ssm_fp16() { 2usize } else { 4usize };
        let ssm_bytes =
            cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_key_head_dim * ssm_elem_bytes;
        let ch_b = (cfg.linear_conv_kernel_dim - 1 + 32) * cfg.gdn_conv_dim() * 4;
        let vq_b = max_verify_rows * cfg.gdn_conv_dim() * 4;
        let vg_b = max_verify_rows * cfg.linear_num_value_heads * 4;
        let ik_tail_bytes = cfg.indexer_compress_ratio * cfg.indexer_head_dim * 4;
        let idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
        let ple_conv_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        let ple_hb = (ple_conv_len + 32) * cfg.hc_hidden_size() * 4;

        let mut vram_bytes = 0usize;
        let mut gdn_ssm_snap = Vec::with_capacity(n_lin);
        let mut gdn_conv_hist = Vec::with_capacity(n_lin);
        let mut gdn_verify_qkv = Vec::with_capacity(n_lin);
        let mut gdn_verify_beta = Vec::with_capacity(n_lin);
        let mut gdn_verify_g = Vec::with_capacity(n_lin);
        let mut gdn_verify_qkv_prev = Vec::with_capacity(if max_verify_lanes > 1 { n_lin } else { 0 });
        let mut gdn_verify_beta_prev = Vec::with_capacity(if max_verify_lanes > 1 { n_lin } else { 0 });
        let mut gdn_verify_g_prev = Vec::with_capacity(if max_verify_lanes > 1 { n_lin } else { 0 });
        for _ in 0..n_lin {
            gdn_ssm_snap.push(backend.alloc_device(ssm_bytes)?);
            gdn_conv_hist.push(backend.alloc_device(ch_b)?);
            gdn_verify_qkv.push(backend.alloc_device(vq_b)?);
            gdn_verify_beta.push(backend.alloc_device(vg_b)?);
            gdn_verify_g.push(backend.alloc_device(vg_b)?);
            vram_bytes += ssm_bytes + ch_b + vq_b + 2 * vg_b;
            if max_verify_lanes > 1 {
                gdn_verify_qkv_prev.push(backend.alloc_device(vq_b)?);
                gdn_verify_beta_prev.push(backend.alloc_device(vg_b)?);
                gdn_verify_g_prev.push(backend.alloc_device(vg_b)?);
                vram_bytes += vq_b + 2 * vg_b;
            }
        }
        let mut qsa_ik_tail_snap = Vec::with_capacity(n_full);
        let mut qsa_verify_idx_qk = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            qsa_ik_tail_snap.push(backend.alloc_device(ik_tail_bytes)?);
            qsa_verify_idx_qk.push(backend.alloc_device(max_verify_rows * idx_qk_dim * 4)?);
            vram_bytes += ik_tail_bytes + max_verify_rows * idx_qk_dim * 4;
        }
        let ple_conv_hist = backend.alloc_device(ple_hb)?;
        vram_bytes += ple_hb;

        let mut extra_lanes = Vec::with_capacity(max_verify_lanes.saturating_sub(1));
        for _ in 1..max_verify_lanes {
            // Wave 11B-2.1: extra_lanes gdn_ssm_snap is unused (verify_batch skips out_states write).
            let ssm = Vec::new();
            let mut ch = Vec::with_capacity(n_lin);
            for _ in 0..n_lin {
                ch.push(backend.alloc_device(ch_b)?);
                vram_bytes += ch_b;
            }
            let mut ikt = Vec::with_capacity(n_full);
            for _ in 0..n_full {
                ikt.push(backend.alloc_device(ik_tail_bytes)?);
                vram_bytes += ik_tail_bytes;
            }
            let ph = backend.alloc_device(ple_hb)?;
            vram_bytes += ple_hb;
            extra_lanes.push(Qwen4VerifyLaneSnap {
                gdn_ssm_snap: ssm,
                gdn_conv_hist: ch,
                qsa_ik_tail_snap: ikt,
                ple_conv_hist: ph,
            });
        }

        Ok(Self {
            backend,
            gdn_ssm_snap,
            gdn_conv_hist,
            gdn_verify_qkv,
            gdn_verify_beta,
            gdn_verify_g,
            gdn_verify_qkv_prev,
            gdn_verify_beta_prev,
            gdn_verify_g_prev,
            qsa_ik_tail_snap,
            qsa_verify_idx_qk,
            ple_conv_hist,
            extra_lanes,
            max_verify_lanes,
            max_verify_rows,
            vram_bytes,
        })
    }

    #[inline]
    pub fn ssm_snap(&self, _b: usize, gi: usize) -> DeviceBuf {
        self.gdn_ssm_snap[gi]
    }

    #[inline]
    pub fn ssm_snap_mut(&mut self, b: usize, gi: usize) -> &mut DeviceBuf {
        if b == 0 { &mut self.gdn_ssm_snap[gi] } else { &mut self.extra_lanes[b - 1].gdn_ssm_snap[gi] }
    }

    #[inline]
    pub fn conv_hist(&self, b: usize, gi: usize) -> DeviceBuf {
        if b == 0 { self.gdn_conv_hist[gi] } else { self.extra_lanes[b - 1].gdn_conv_hist[gi] }
    }

    #[inline]
    pub fn ik_tail_snap(&self, b: usize, qi: usize) -> DeviceBuf {
        if b == 0 { self.qsa_ik_tail_snap[qi] } else { self.extra_lanes[b - 1].qsa_ik_tail_snap[qi] }
    }

    #[inline]
    pub fn ple_hist(&self, b: usize) -> DeviceBuf {
        if b == 0 { self.ple_conv_hist } else { self.extra_lanes[b - 1].ple_conv_hist }
    }
}

impl<B: ComputeBackend> Drop for Qwen4VerifyScratch<B> {
    fn drop(&mut self) {
        for b in self
            .gdn_ssm_snap
            .iter()
            .chain(self.gdn_conv_hist.iter())
            .chain(self.gdn_verify_qkv.iter())
            .chain(self.gdn_verify_beta.iter())
            .chain(self.gdn_verify_g.iter())
            .chain(self.gdn_verify_qkv_prev.iter())
            .chain(self.gdn_verify_beta_prev.iter())
            .chain(self.gdn_verify_g_prev.iter())
            .chain(self.qsa_ik_tail_snap.iter())
            .chain(self.qsa_verify_idx_qk.iter())
        {
            let _ = self.backend.free_device(*b);
        }
        let _ = self.backend.free_device(self.ple_conv_hist);
        for el in &self.extra_lanes {
            for b in el.gdn_ssm_snap.iter().chain(el.gdn_conv_hist.iter()).chain(el.qsa_ik_tail_snap.iter()) {
                let _ = self.backend.free_device(*b);
            }
            let _ = self.backend.free_device(el.ple_conv_hist);
        }
    }
}

/// Host-RAM recurrent + PLE + QSA-tail + DFlash2 prefix checkpoint at `pos` (`~69 MiB` fixed size).
/// Allows instant mid-turn rewind on a live lane OR cross-lane restore when paired with `Qwen4KvSnapshot`.
pub struct Qwen4PrefixCheckpoint {
    pub pos: usize,
    pub rope_delta: i32,
    pub tokens: Vec<u32>,
    pub gdn_ssm: Vec<u8>,
    pub gdn_conv: Vec<u8>,
    pub ple_conv: Vec<u8>,
    pub ple_prev: [u32; 2],
    pub qsa_ik_tail: Vec<u8>,
    pub dflash_kv: Option<DFlash2KvSnapshot>,
    pub logits: Option<Vec<f32>>,
}

impl Qwen4PrefixCheckpoint {
    pub fn host_bytes(&self) -> usize {
        self.tokens.len() * 4
            + self.gdn_ssm.len()
            + self.gdn_conv.len()
            + self.ple_conv.len()
            + self.qsa_ik_tail.len()
            + self.dflash_kv.as_ref().map_or(0, |d| d.host_bytes())
            + self.logits.as_ref().map_or(0, |l| l.len() * 4)
    }
}

/// Host-RAM snapshot of a lane's active paged FP8 KV cache + QSA compressed indexer keys (`~11 KiB/tok`).
pub struct Qwen4KvSnapshot {
    pub pos: usize,
    pub pages_snap: Qwen4KvPagesSnapshot,
    pub ik_comp_groups: usize,
    pub ik_comp_row_bytes: usize,
    /// Flat per-QSA-layer `[ik_comp_groups * ik_comp_row_bytes]` FP16 bytes.
    pub ik_comp_data: Vec<u8>,
}

impl Qwen4KvSnapshot {
    pub fn host_bytes(&self) -> usize {
        self.pages_snap.host_bytes() + self.ik_comp_data.len()
    }
}

/// Complete per-sequence (per-lane) KV + recurrent + PLE state.
pub struct Qwen4SeqState<B: ComputeBackend> {
    backend: Arc<B>,
    pub pos: usize,
    pub rope_delta: i32,
    pub max_seq: usize,
    pub pages: Vec<u32>,
    pub page_table_gpu: DeviceBuf,
    pub page_table_pinned: PinnedBuf,
    pub gdn: Vec<Qwen4GdnLayerState>,
    pub qsa: Vec<Qwen4QsaLayerState>,
    pub ple: Qwen4PleState,
    /// Temporary per-lane vision embeddings `(start_token_pos, flat [tokens * H] f32)` during prefill.
    pub image_rows: Vec<(usize, Vec<f32>)>,
    /// Sorted image grid spans in the current prompt (for 3D interleaved M-RoPE).
    pub image_spans: Vec<Qwen4ImageSpan>,
    /// Zero-VRAM CPU suffix n-gram & template drafter index for this lane.
    pub suffix: crate::suffix_spec::LaneSuffixIndex,
    pub vram_bytes: usize,
}

impl<B: ComputeBackend> Qwen4SeqState<B> {
    pub fn allocate(backend: Arc<B>, cfg: &Qwen4Config, max_seq: usize) -> Result<Self> {
        let n_lin = cfg.num_linear_layers();
        let n_full = cfg.num_full_layers();
        let ssm_elem_bytes = if backend.qwen4_gdn_ssm_fp16() { 2usize } else { 4usize };
        let ssm_bytes =
            cfg.linear_num_value_heads * cfg.linear_value_head_dim * cfg.linear_key_head_dim * ssm_elem_bytes;
        let gdn_conv_bytes = (cfg.linear_conv_kernel_dim - 1) * cfg.gdn_conv_dim() * 4;
        let ple_conv_len = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size; // 9
        let ple_conv_bytes = ple_conv_len * cfg.hc_hidden_size() * 4;
        let max_groups = max_seq.div_ceil(cfg.indexer_compress_ratio).max(64);
        let ik_comp_bytes = max_groups * cfg.indexer_head_dim * 2; // FP16
        let ik_tail_bytes = cfg.indexer_compress_ratio * cfg.indexer_head_dim * 4;
        let max_pages = max_seq.div_ceil(QWEN4_KV_PAGE_POS).max(16);

        let mut vram_bytes = 0usize;
        let page_table_gpu = backend.alloc_device(max_pages * 4)?;
        let page_table_pinned = backend.alloc_pinned(max_pages * 4)?;
        vram_bytes += max_pages * 4;

        let mut gdn = Vec::with_capacity(n_lin);
        for _ in 0..n_lin {
            let ssm = backend.alloc_device(ssm_bytes)?;
            let conv = backend.alloc_device(gdn_conv_bytes)?;
            vram_bytes += ssm_bytes + gdn_conv_bytes;
            gdn.push(Qwen4GdnLayerState { ssm, conv });
        }

        let mut qsa = Vec::with_capacity(n_full);
        for _ in 0..n_full {
            let ik_comp = backend.alloc_device(ik_comp_bytes)?;
            let ik_tail = backend.alloc_device(ik_tail_bytes)?;
            vram_bytes += ik_comp_bytes + ik_tail_bytes;
            qsa.push(Qwen4QsaLayerState { ik_comp, ik_tail });
        }

        let ple_conv = backend.alloc_device(ple_conv_bytes)?;
        vram_bytes += ple_conv_bytes;
        let ple = Qwen4PleState {
            conv: ple_conv,
            prev_tokens: [cfg.eos_token_id; 2],
            prev_tokens_snap: [cfg.eos_token_id; 2],
        };

        Ok(Self {
            backend,
            pos: 0,
            rope_delta: 0,
            max_seq,
            pages: Vec::new(),
            page_table_gpu,
            page_table_pinned,
            gdn,
            qsa,
            ple,
            image_rows: Vec::new(),
            image_spans: Vec::new(),
            suffix: crate::suffix_spec::LaneSuffixIndex::new(),
            vram_bytes,
        })
    }

    pub fn reset(&mut self, cfg: &Qwen4Config, kv_pool: &mut Qwen4KvPool<B>, stream: Stream) -> Result<()> {
        if !self.pages.is_empty() {
            kv_pool.free_pages(&self.pages);
            self.pages.clear();
        }
        self.pos = 0;
        self.rope_delta = 0;
        self.image_rows.clear();
        self.image_spans.clear();
        self.suffix.clear();
        self.ple.prev_tokens = [cfg.eos_token_id; 2];
        self.ple.prev_tokens_snap = [cfg.eos_token_id; 2];
        let conv_elems = (cfg.linear_conv_kernel_dim - 1) * cfg.gdn_conv_dim();
        for g in &self.gdn {
            self.backend.zero_f32(g.ssm, g.ssm.size_bytes / 4, stream)?;
            self.backend.zero_f32(g.conv, conv_elems, stream)?;
        }
        let tail_elems = cfg.indexer_compress_ratio * cfg.indexer_head_dim;
        for q in &self.qsa {
            self.backend.zero_f32(q.ik_tail, tail_elems, stream)?;
        }
        let ple_elems = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size * cfg.hc_hidden_size();
        self.backend.zero_f32(self.ple.conv, ple_elems, stream)?;
        Ok(())
    }

    /// Ensures enough KV pages are allocated for `[0, target_len)` and uploads the page table.
    pub fn ensure_pages(
        &mut self,
        target_len: usize,
        kv_pool: &mut Qwen4KvPool<B>,
        stream: Stream,
    ) -> Result<()> {
        let need = target_len.div_ceil(QWEN4_KV_PAGE_POS);
        if need <= self.pages.len() {
            return Ok(());
        }
        while self.pages.len() < need {
            self.pages.push(kv_pool.alloc_page()?);
        }
        kv_pool.upload_page_table(self.page_table_gpu, self.page_table_pinned, &self.pages, stream)
    }

    /// Frees any KV pages beyond `target_len.div_ceil(64)` back to the shared pool.
    pub fn truncate_pages_to(
        &mut self,
        target_len: usize,
        kv_pool: &mut Qwen4KvPool<B>,
        stream: Stream,
    ) -> Result<()> {
        let keep_pages = target_len.div_ceil(QWEN4_KV_PAGE_POS);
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

    /// Snapshots QSA-tail & PLE prev_tokens into shared `verify` scratch before speculative verify (`rows <= 8`).
    /// GDN `ssm` uses zero-copy ping-pong (`state_in = ssm`, `state_out = verify.gdn_ssm_snap`) so ZERO 60 MiB copy!
    pub fn snapshot_for_verify(
        &mut self,
        verify: &Qwen4VerifyScratch<B>,
        stream: Stream,
    ) -> Result<()> {
        self.ple.prev_tokens_snap = self.ple.prev_tokens;
        for (q, &snap) in self.qsa.iter().zip(verify.qsa_ik_tail_snap.iter()) {
            self.backend
                .vec_copy(snap, q.ik_tail, q.ik_tail.size_bytes / 4, stream)?;
        }
        Ok(())
    }

    /// Captures recurrent GDN + PLE + QSA-tail states into a Host-RAM prefix checkpoint (`~63 MiB + DFlash2`).
    pub fn capture_checkpoint(
        &self,
        tokens: Vec<u32>,
        dflash_kv: Option<DFlash2KvSnapshot>,
        logits: Option<Vec<f32>>,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<Qwen4PrefixCheckpoint> {
        let ssm_b = self.gdn.first().map_or(0, |g| g.ssm.size_bytes);
        let conv_b = self.gdn.first().map_or(0, |g| g.conv.size_bytes);
        let mut gdn_ssm = vec![0u8; self.gdn.len() * ssm_b];
        let mut gdn_conv = vec![0u8; self.gdn.len() * conv_b];
        for (i, g) in self.gdn.iter().enumerate() {
            d2h_via_pinned(
                &*self.backend,
                &mut gdn_ssm[i * ssm_b..(i + 1) * ssm_b],
                g.ssm,
                0,
                pinned,
                stream,
            )?;
            d2h_via_pinned(
                &*self.backend,
                &mut gdn_conv[i * conv_b..(i + 1) * conv_b],
                g.conv,
                0,
                pinned,
                stream,
            )?;
        }
        let mut ple_conv = vec![0u8; self.ple.conv.size_bytes];
        d2h_via_pinned(&*self.backend, &mut ple_conv, self.ple.conv, 0, pinned, stream)?;

        let tail_b = self.qsa.first().map_or(0, |q| q.ik_tail.size_bytes);
        let mut qsa_ik_tail = vec![0u8; self.qsa.len() * tail_b];
        for (i, q) in self.qsa.iter().enumerate() {
            d2h_via_pinned(
                &*self.backend,
                &mut qsa_ik_tail[i * tail_b..(i + 1) * tail_b],
                q.ik_tail,
                0,
                pinned,
                stream,
            )?;
        }

        Ok(Qwen4PrefixCheckpoint {
            pos: self.pos,
            rope_delta: self.rope_delta,
            tokens,
            gdn_ssm,
            gdn_conv,
            ple_conv,
            ple_prev: self.ple.prev_tokens,
            qsa_ik_tail,
            dflash_kv,
            logits,
        })
    }

    /// Restores recurrent GDN + PLE + QSA-tail states from a prefix checkpoint and rewinds `pos` & excess KV pages.
    pub fn restore_checkpoint(
        &mut self,
        cp: &Qwen4PrefixCheckpoint,
        kv_pool: &mut Qwen4KvPool<B>,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<()> {
        let ssm_b = self.gdn.first().map_or(0, |g| g.ssm.size_bytes);
        let conv_b = self.gdn.first().map_or(0, |g| g.conv.size_bytes);
        for (i, g) in self.gdn.iter().enumerate() {
            h2d_via_pinned(
                &*self.backend,
                g.ssm,
                0,
                &cp.gdn_ssm[i * ssm_b..(i + 1) * ssm_b],
                pinned,
                stream,
            )?;
            h2d_via_pinned(
                &*self.backend,
                g.conv,
                0,
                &cp.gdn_conv[i * conv_b..(i + 1) * conv_b],
                pinned,
                stream,
            )?;
        }
        h2d_via_pinned(&*self.backend, self.ple.conv, 0, &cp.ple_conv, pinned, stream)?;
        self.ple.prev_tokens = cp.ple_prev;
        self.ple.prev_tokens_snap = cp.ple_prev;

        let tail_b = self.qsa.first().map_or(0, |q| q.ik_tail.size_bytes);
        for (i, q) in self.qsa.iter().enumerate() {
            h2d_via_pinned(
                &*self.backend,
                q.ik_tail,
                0,
                &cp.qsa_ik_tail[i * tail_b..(i + 1) * tail_b],
                pinned,
                stream,
            )?;
        }
        self.pos = cp.pos;
        self.rope_delta = cp.rope_delta;
        self.image_rows.clear();
        self.image_spans.clear();
        if cp.tokens.len() >= cp.pos
            && (self.suffix.len() != cp.pos || self.suffix.as_slice() != &cp.tokens[..cp.pos])
        {
            self.suffix.clear();
            self.suffix.extend(&cp.tokens[..cp.pos]);
        } else {
            self.suffix.truncate(cp.pos);
        }
        self.truncate_pages_to(cp.pos, kv_pool, stream)?;
        Ok(())
    }

    /// Captures all active QSA FP8 KV pages + QSA compressed indexer keys into Host RAM (for parking a lane).
    pub fn capture_kv_snapshot(
        &self,
        cfg: &Qwen4Config,
        kv_pool: &Qwen4KvPool<B>,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<Qwen4KvSnapshot> {
        let pages_snap = kv_pool.capture_pages_snapshot(&self.pages, pinned, stream)?;
        let ik_comp_groups = self.pos / cfg.indexer_compress_ratio;
        let ik_comp_row_bytes = cfg.indexer_head_dim * 2; // FP16
        let layer_bytes = ik_comp_groups * ik_comp_row_bytes;
        let mut ik_comp_data = vec![0u8; self.qsa.len() * layer_bytes];
        if layer_bytes > 0 {
            for (i, q) in self.qsa.iter().enumerate() {
                d2h_via_pinned(
                    &*self.backend,
                    &mut ik_comp_data[i * layer_bytes..(i + 1) * layer_bytes],
                    q.ik_comp,
                    0,
                    pinned,
                    stream,
                )?;
            }
        }
        Ok(Qwen4KvSnapshot {
            pos: self.pos,
            pages_snap,
            ik_comp_groups,
            ik_comp_row_bytes,
            ik_comp_data,
        })
    }

    /// Restores active QSA FP8 KV pages + QSA compressed indexer keys from Host RAM onto this lane.
    pub fn restore_kv_snapshot(
        &mut self,
        snap: &Qwen4KvSnapshot,
        kv_pool: &mut Qwen4KvPool<B>,
        pinned: PinnedBuf,
        stream: Stream,
    ) -> Result<()> {
        let target_len = snap.pages_snap.num_pages * QWEN4_KV_PAGE_POS;
        self.truncate_pages_to(target_len, kv_pool, stream)?;
        self.ensure_pages(target_len, kv_pool, stream)?;
        kv_pool.restore_pages_snapshot(&self.pages, &snap.pages_snap, pinned, stream)?;
        let layer_bytes = snap.ik_comp_groups * snap.ik_comp_row_bytes;
        if layer_bytes > 0 {
            for (i, q) in self.qsa.iter().enumerate() {
                h2d_via_pinned(
                    &*self.backend,
                    q.ik_comp,
                    0,
                    &snap.ik_comp_data[i * layer_bytes..(i + 1) * layer_bytes],
                    pinned,
                    stream,
                )?;
            }
        }
        self.pos = snap.pos;
        self.suffix.truncate(snap.pos);
        Ok(())
    }
}

impl<B: ComputeBackend> Drop for Qwen4SeqState<B> {
    fn drop(&mut self) {
        let _ = self.backend.free_device(self.page_table_gpu);
        let _ = self.backend.free_pinned(self.page_table_pinned);
        for g in &self.gdn {
            let _ = self.backend.free_device(g.ssm);
            let _ = self.backend.free_device(g.conv);
        }
        for q in &self.qsa {
            let _ = self.backend.free_device(q.ik_comp);
            let _ = self.backend.free_device(q.ik_tail);
        }
        let _ = self.backend.free_device(self.ple.conv);
    }
}

/// Reusable GPU scratch workspace sized for up to `max_rows` (chunked prefill, e.g. 256 or 512).
pub struct Qwen4Scratch<B: ComputeBackend> {
    backend: Arc<B>,
    pub max_rows: usize,
    pub sub_rows: usize,
    pub max_groups: usize,
    pub max_splits: usize,
    // Main residual stream & hyper-connections
    pub emb_in: DeviceBuf,     // [max_rows, H]
    pub hyper: DeviceBuf,      // [max_rows, 4*H]
    pub h_norm: DeviceBuf,     // [max_rows, 4*H]
    pub hc_down: DeviceBuf,    // [max_rows, 256]
    pub hc_up: DeviceBuf,      // [max_rows, 4*H]
    pub hc_inj: DeviceBuf,     // [max_rows, 4]
    pub x_mixed: DeviceBuf,    // [max_rows, H]
    pub block_out: DeviceBuf,  // [max_rows, H]
    // PLE scratch
    pub ple_emb: DeviceBuf,    // [max_rows, 2048]
    pub ple_key: DeviceBuf,    // [max_rows, 4*H]
    pub ple_val: DeviceBuf,    // [max_rows, H]
    pub ple_gv: DeviceBuf,     // [max_rows, 4*H]
    pub ple_gv_norm: DeviceBuf,// [max_rows, 4*H]
    // GDN scratch
    pub gdn_qkv: DeviceBuf,    // [max_rows, 8192]
    pub gdn_z: DeviceBuf,      // [max_rows, 4096]
    pub gdn_a: DeviceBuf,      // [max_rows, 32]
    pub gdn_b: DeviceBuf,      // [max_rows, 32]
    pub gdn_beta: DeviceBuf,   // [max_rows, 32]
    pub gdn_g: DeviceBuf,      // [max_rows, 32]
    pub gdn_out: DeviceBuf,    // [max_rows, 4096]
    // QSA scratch
    pub qsa_qg: DeviceBuf,     // [max_rows, 8192]
    pub qsa_q: DeviceBuf,      // [max_rows, 4096]
    pub qsa_gate: DeviceBuf,   // [max_rows, 4096]
    pub qsa_k: DeviceBuf,      // [max_rows, 512]
    pub qsa_v: DeviceBuf,      // [max_rows, 512]
    pub qsa_idx_qk: DeviceBuf, // [max_rows, 640]
    pub qsa_iq: DeviceBuf,     // [max_rows, 512]
    pub qsa_scores: DeviceBuf, // [max_rows, max_groups]
    pub qsa_topk: DeviceBuf,   // [max_rows, budget_groups] u32
    pub qsa_part_o: DeviceBuf, // [16, 16, max_splits, 256] f32 (for decode/verify <= 16 rows)
    pub qsa_part_m: DeviceBuf, // [16, 16, max_splits] f32
    pub qsa_part_l: DeviceBuf, // [16, 16, max_splits] f32
    pub qsa_out: DeviceBuf,    // [max_rows, 4096]
    // MoE scratch
    pub router_logits: DeviceBuf, // [max_rows, 256] f32
    pub route: DeviceBuf,         // [max_rows, 16] u32 (8 ids + 8 weights)
    pub moe_mid: DeviceBuf,       // [max_rows * 8, 512] f32 (or f16)
    pub moe_tmp: DeviceBuf,       // [max_rows * 8, 2048] f32
    pub moe_x16: DeviceBuf,       // [max_rows, 2048] f16 (4 B/elem safe)
    pub moe_desc: DeviceBuf,      // [PREFILL_DESC_SLOTS * moe_desc_stride] bytes (work + pairs)
    pub moe_desc_stride: usize,   // Single descriptor slot stride in bytes (aligned to 256 B)
    pub shared_g: DeviceBuf,      // [max_rows, 512]
    pub shared_u: DeviceBuf,      // [max_rows, 512]
    pub shared_out: DeviceBuf,    // [max_rows, 2048]
    pub shared_gate: DeviceBuf,   // [max_rows]
    // LM head & argmax / sampling
    pub logits: DeviceBuf,        // [verify_rows, vocab_size] f32 (verify_rows = 8)
    pub argmax_scratch: DeviceBuf,// [8 * 32 * 4]
    pub argmax_ids: DeviceBuf,    // [8] u32
    /// GPU `logits_filter_rows` buffer for 16 KiB stochastic verify D2H (`[8]` row_max + `[8*32]` scratch + `[8]` counts + `2*[8*256]` idx/val).
    pub logits_filter_buf: DeviceBuf,
    // DFlash2 taps: 5 tapped layers x [max_rows, H] f32 (mean of 4 hyper streams or mixed)
    pub dflash_taps: [DeviceBuf; 5],
    /// Optional shared DFlash2 verify/rollback buffers (1 copy shared across all lanes!).
    pub verify: Option<Qwen4VerifyScratch<B>>,
    /// 3D M-RoPE `[max_rows, 3]` u32 positions (only uploaded for chunks overlapping an image).
    pub mrope_pos: DeviceBuf,
    /// Per-lane positions `[8] u32` for batched decode CUDA Graphs.
    pub d_batch_pos: DeviceBuf,
    /// Wave 25E: Device buffer `[max_rows]` u32 tok_ids + `[max_rows * 64]` u32 PLE row_ids for GPU gather.
    pub d_tok_ple_ids: DeviceBuf,
    pub tok_ple_ring: std::sync::atomic::AtomicUsize,
    // Host pinned staging
    pub pinned_in: PinnedBuf,     // [max_rows * H * 4] bytes
    pub pinned_ple: PinnedBuf,    // [max_rows * ple_embed_dim * 4] bytes (separate from pinned_in -> 0 sync stalls!)
    pub pinned_route: PinnedBuf,  // [max_rows * 16 * 4] bytes
    pub pinned_desc: PinnedBuf,   // [4096 + max_rows * 8 * 4] bytes
    pub pinned_mrope: PinnedBuf,  // [max_rows * 3 * 4] bytes
    pub pinned_batch_pos: PinnedBuf, // [8 * 4] bytes
    /// Event signaled once the previous step/chunk's async H2D reads from `pinned_in`,
    /// `pinned_ple`, and `pinned_mrope` have completed on the GPU. Without waiting on this event,
    /// consecutive non-final prefill chunks on 100%-resident GPUs overwrite `pinned_in` /
    /// `pinned_ple` on the CPU while earlier chunks' `memcpy_h2d_async` transfers are still queued!
    pub pinned_upload_done: Event,
    pinned_upload_pending: AtomicBool,
    pub vram_bytes: usize,
}

impl<B: ComputeBackend> Qwen4Scratch<B> {
    pub fn allocate(
        backend: Arc<B>,
        cfg: &Qwen4Config,
        max_rows: usize,
        max_seq: usize,
        enable_verify: bool,
        num_verify_lanes: usize,
        can_subchunk: bool,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let hc_h = cfg.hc_hidden_size();
        let max_groups = max_seq.div_ceil(cfg.indexer_compress_ratio).max(64);
        let max_splits = 24usize;
        let verify_rows = if enable_verify && num_verify_lanes > 1 { 64usize } else { 32usize };
        const PREFILL_DESC_SLOTS: usize = 8;
        let moe_desc_stride = (65536 + (max_rows * 8 * 4).max(4096)).next_multiple_of(256);
        let desc_bytes = moe_desc_stride * PREFILL_DESC_SLOTS;

        let mut vram = 0usize;
        let mut alloc = |bytes: usize| -> Result<DeviceBuf> {
            let b = backend.alloc_device(bytes.max(64))?;
            vram += bytes.max(64);
            Ok(b)
        };

        let sub_rows = if !can_subchunk
            || std::env::var("SMALLTIDE_HC_NO_BF16").is_ok()
            || std::env::var("SMALLTIDE_MOE_NATIVE").map_or(false, |v| v.trim() == "0")
        { max_rows } else { max_rows.min(4096) };
        let emb_in = alloc(max_rows * h * 4)?;
        let hyper = alloc(max_rows * hc_h * 4)?;
        let h_norm = alloc(sub_rows * hc_h * 4)?;
        let hc_down = alloc(sub_rows * cfg.hc_lowrank * 4)?;
        let hc_up = alloc(sub_rows * hc_h * 4)?;
        let hc_inj = alloc(max_rows * 16 * 4)?;
        let x_mixed = alloc(max_rows * h * 4)?;
        let block_out = alloc(max_rows * h * 4)?;

        let ple_emb = alloc(max_rows * cfg.ple_embed_dim * 4)?;
        let ple_key = alloc(sub_rows * hc_h * 4)?;
        let ple_val = alloc(sub_rows * h * 4)?;
        let ple_gv = alloc(sub_rows * hc_h * 4)?;
        let ple_gv_norm = alloc(sub_rows * hc_h * 4)?;

        let gdn_qkv = alloc(sub_rows * cfg.gdn_conv_dim() * 4)?;
        let gdn_z = alloc(sub_rows * cfg.gdn_val_dim() * 4)?;
        let gdn_a = alloc(sub_rows * cfg.linear_num_value_heads * 2 * 4)?;
        let gdn_b = alloc(sub_rows * cfg.linear_num_value_heads * 4)?;
        let gdn_beta = alloc(sub_rows * cfg.linear_num_value_heads * 4)?;
        let gdn_g = alloc(sub_rows * cfg.linear_num_value_heads * 4)?;
        let gdn_out = alloc(sub_rows * cfg.gdn_val_dim() * 4)?;

        let qsa_qg = alloc(sub_rows * cfg.num_attention_heads * cfg.head_dim * 2 * 4)?;
        let qsa_q = alloc(sub_rows * cfg.num_attention_heads * cfg.head_dim * 4)?;
        let qsa_gate = alloc(sub_rows * cfg.num_attention_heads * cfg.head_dim * 4)?;
        let qsa_k = alloc(sub_rows * cfg.num_key_value_heads * cfg.head_dim * 4)?;
        let qsa_v = alloc(sub_rows * cfg.num_key_value_heads * cfg.head_dim * 4)?;
        let qsa_idx_qk = alloc(sub_rows * (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim * 4)?;
        let qsa_iq = alloc(sub_rows * cfg.indexer_n_heads * cfg.indexer_head_dim * 4)?;
        let qsa_scores = alloc(sub_rows * max_groups * 4)?;
        let qsa_topk = alloc(sub_rows * cfg.budget_groups() * 4)?;
        let qsa_part_rows = if enable_verify && num_verify_lanes > 1 { 64usize } else { 16usize };
        let qsa_part_o = alloc(qsa_part_rows * cfg.num_attention_heads * max_splits * cfg.head_dim * 4)?;
        let qsa_part_m = alloc(qsa_part_rows * cfg.num_attention_heads * max_splits * 4)?;
        let qsa_part_l = alloc(qsa_part_rows * cfg.num_attention_heads * max_splits * 4)?;
        let qsa_out = alloc(sub_rows * cfg.num_attention_heads * cfg.head_dim * 4)?;

        let router_logits = alloc(max_rows * cfg.num_experts * 4)?;
        let route = alloc(max_rows * 16 * 4)?;
        let moe_mid = alloc(max_rows * cfg.num_experts_per_tok * cfg.moe_intermediate_size * 4)?;
        let moe_tmp = alloc(max_rows * cfg.num_experts_per_tok * h * 4)?;
        let moe_x16 = alloc(max_rows * h * 2)?;
        let moe_desc = alloc(desc_bytes)?;
        let shared_g = alloc(max_rows * cfg.shared_expert_intermediate_size * 4)?;
        let shared_u = alloc(max_rows * cfg.shared_expert_intermediate_size * 4)?;
        let shared_out = alloc(max_rows * h * 4)?;
        let shared_gate = alloc(max_rows * 16 * 4)?;

        let logits = alloc(verify_rows * cfg.vocab_size * 4)?;
        let argmax_scratch = alloc(verify_rows * 32 * 4)?;
        let argmax_ids = alloc(verify_rows * 4)?;
        // Layout: row_max[8] (32B) + scratch[8*32] (1024B) + counts[8] (32B) + idx[8*256] (8192B) + val[8*256] (8192B) = 17,472 B
        let logits_filter_buf = alloc((verify_rows * (1 + 32 + 1 + 2 * 256)) * 4 + 256)?;

        let dflash_taps = [
            alloc(max_rows * h * 4)?,
            alloc(max_rows * h * 4)?,
            alloc(max_rows * h * 4)?,
            alloc(max_rows * h * 4)?,
            alloc(max_rows * h * 4)?,
        ];

        let mrope_pos = alloc(max_rows * 3 * 4)?;
        let d_batch_pos = alloc(128)?;

        let verify = if enable_verify {
            let v = Qwen4VerifyScratch::allocate(Arc::clone(&backend), cfg, num_verify_lanes)?;
            vram += v.vram_bytes;
            Some(v)
        } else {
            None
        };

        let pinned_in = backend.alloc_pinned(max_rows * h * 4)?;
        let pinned_ple = backend.alloc_pinned(max_rows * cfg.ple_embed_dim * 4)?;
        let pinned_route = backend.alloc_pinned(max_rows * 16 * 4)?;
        let pinned_desc = backend.alloc_pinned(desc_bytes)?;
        let pinned_mrope = backend.alloc_pinned(max_rows * 3 * 4)?;
        let tok_ple_slot_bytes = ((max_rows * 4).next_multiple_of(16) + max_rows * 64 * 4).next_multiple_of(256);
        let d_tok_ple_ids = backend.alloc_device(tok_ple_slot_bytes.max(64))?; vram += tok_ple_slot_bytes.max(64);
        let pinned_batch_pos = backend.alloc_pinned(128 * 8)?;
        let pinned_upload_done = backend.create_event()?;

        Ok(Self {
            backend,
            max_rows,
            sub_rows,
            max_groups,
            max_splits,
            emb_in,
            hyper,
            h_norm,
            hc_down,
            hc_up,
            hc_inj,
            x_mixed,
            block_out,
            ple_emb,
            ple_key,
            ple_val,
            ple_gv,
            ple_gv_norm,
            gdn_qkv,
            gdn_z,
            gdn_a,
            gdn_b,
            gdn_beta,
            gdn_g,
            gdn_out,
            qsa_qg,
            qsa_q,
            qsa_gate,
            qsa_k,
            qsa_v,
            qsa_idx_qk,
            qsa_iq,
            qsa_scores,
            qsa_topk,
            qsa_part_o,
            qsa_part_m,
            qsa_part_l,
            qsa_out,
            router_logits,
            route,
            moe_mid,
            moe_tmp,
            moe_x16,
            moe_desc,
            moe_desc_stride,
            shared_g,
            shared_u,
            shared_out,
            shared_gate,
            logits,
            argmax_scratch,
            argmax_ids,
            logits_filter_buf,
            dflash_taps,
            verify,
            mrope_pos,
            d_batch_pos,
            d_tok_ple_ids,
            tok_ple_ring: std::sync::atomic::AtomicUsize::new(0),
            pinned_in,
            pinned_ple,
            pinned_route,
            pinned_desc,
            pinned_mrope,
            pinned_batch_pos,
            pinned_upload_done,
            pinned_upload_pending: AtomicBool::new(false),
            vram_bytes: vram,
        })
    }

    /// Waits for any in-flight GPU H2D DMA reading from `pinned_in`, `pinned_ple`, or `pinned_mrope`
    /// before the CPU writes new data into those host-pinned staging buffers.
    pub fn wait_pinned_uploads(&self) -> Result<()> {
        if self.pinned_upload_pending.swap(false, Ordering::AcqRel) {
            self.backend.sync_event(self.pinned_upload_done)?;
        }
        Ok(())
    }

    /// Records `pinned_upload_done` on `stream` right after queuing async H2D copies from
    /// `pinned_in` / `pinned_ple` / `pinned_mrope`.
    pub fn mark_pinned_uploads(&self, stream: Stream) -> Result<()> {
        self.backend.record_event(self.pinned_upload_done, stream)?;
        self.pinned_upload_pending.store(true, Ordering::Release);
        Ok(())
    }
}

impl<B: ComputeBackend> Drop for Qwen4Scratch<B> {
    fn drop(&mut self) {
        let _ = self.wait_pinned_uploads();
        let _ = self.backend.destroy_event(self.pinned_upload_done);
        let bufs = [
            self.emb_in, self.hyper, self.h_norm, self.hc_down, self.hc_up, self.hc_inj,
            self.x_mixed, self.block_out, self.ple_emb, self.ple_key, self.ple_val,
            self.ple_gv, self.ple_gv_norm, self.gdn_qkv, self.gdn_z, self.gdn_a, self.gdn_b,
            self.gdn_beta, self.gdn_g, self.gdn_out, self.qsa_qg, self.qsa_q, self.qsa_gate,
            self.qsa_k, self.qsa_v, self.qsa_idx_qk, self.qsa_iq, self.qsa_scores, self.qsa_topk,
            self.qsa_part_o, self.qsa_part_m, self.qsa_part_l, self.qsa_out, self.router_logits,
            self.route, self.moe_mid, self.moe_tmp, self.moe_x16, self.moe_desc, self.shared_g,
            self.shared_u, self.shared_out, self.shared_gate, self.logits, self.argmax_scratch,
            self.argmax_ids, self.logits_filter_buf, self.dflash_taps[0], self.dflash_taps[1], self.dflash_taps[2],
            self.dflash_taps[3], self.dflash_taps[4], self.mrope_pos, self.d_batch_pos, self.d_tok_ple_ids,
        ];
        for b in bufs {
            let _ = self.backend.free_device(b);
        }
        let _ = self.backend.free_pinned(self.pinned_in);
        let _ = self.backend.free_pinned(self.pinned_ple);
        let _ = self.backend.free_pinned(self.pinned_route);
        let _ = self.backend.free_pinned(self.pinned_desc);
        let _ = self.backend.free_pinned(self.pinned_mrope);
        let _ = self.backend.free_pinned(self.pinned_batch_pos);
    }
}
