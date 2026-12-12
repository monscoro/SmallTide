# PR: RDNA 4 (`gfx1200`) performance series — mapped coherent ring, fused LM-head argmax, launch fusions

## Summary

Improves Qwen4-35B-A3B decode throughput and host synchronization overhead on
**AMD RDNA 4 (`gfx1200`) under Windows 11 WDDM (`amdhip64_7.dll`)**, keeping
CUDA/CPU backends untouched via trait defaults. Validated on the RX 9060 XT
16 GB (32 CUs, 128-bit GDDR6, 32 MB Infinity Cache) + Ryzen 9 3900XT
(PCIe 3.0 x16 measured at ~14 GB/s); kernels are arch-generic `gfx12`
(`gfx1201` builds, not re-measured here).

Parity is deterministic per configuration; matched-flag A/B toggles measured
byte-identical greedy output (see Verification for the paged-mode caveat).

## Benchmarks (RX 9060 XT 16 GB `gfx1200`, timer-free, median of 3 after warm-up)

Config: `PLE_RAM_MB=20000`, `EXPERT_VRAM_MB=8700`, 12 GiB pressure cap.
Host-stats rows are single spec runs each (`SMALLTIDE_PERF_STATS=host`).

| Metric | Baseline (flags `0`) | RDNA4-Suite (defaults) | Delta |
|---|---:|---:|---:|
| **Plain-Decode (warm)** | `42.6 tok/s` | **`50.4 tok/s`** | **`+18.3 %`** |
| **Speculative-Decode Winner (warm)** | `68.3 tok/s` | **`68.5 tok/s`** | `+0.3 %` |
| **DFlash-2 Verify Step** | `37.97 ms` | **`36.77 ms`** | **`−3.2 %`** |
| **Prose Spec-Decode (miss-heavy)** | `48.6 tok/s` (`64.2` rescues/step) | **`49.7 tok/s`** (`64.1`) | **`+2.3 %`** |
| **Prefill 8192 tok (warm)** | `1062 tok/s` | `1057 tok/s` | `−0.5 %` (within noise) |
| **Host Syncs / Token (Spec)** | `14.3` | **`0.34`** | **`−97.6 %`** |
| **Host Sync-Wait (Spec run)** | `3752 ms` | **`466 ms`** | **`−87.6 %`** |
| **Launch CPU Overhead (Spec run)** | `181.6 ms` | **`145.6 ms`** | **`−19.8 %`** |

Dead-ends evaluated and rejected (FP8-WMMA at M≤16, HIP Graphs 0.99× on WDDM,
tiled QSA prefill, 4-bit KV geometry) are documented in
`docs/RDNA4_GFX1200_FINDINGS.md`.

## Key Changes

1. **Mapped coherent ring** — `SMALLTIDE_MAPPED_RING` (on for HIP, `=0` off)
   - GPU `route_publish`/`token_publish` kernels copy per-layer routes and final
     token IDs into an 8-slot coherent mapped ring (`hipHostMallocMapped |
     hipHostMallocCoherent`); host polls `hipEventQuery` (recorded after publish).
   - Replaces 40 `memcpy_d2h_sync` route readbacks + final token D2H per step;
     Shared/Pass-1 now overlap the host wait. 500 ms timeout → classic D2H fallback.
   - Measured finding: flag-spinning alone never observes writes on WDDM
     (L2 write-back flushes only at sync points); event completion is reliable.

2. **Fused LM-head chunked argmax + Gumbel-Max** — `SMALLTIDE_LMHEAD_ARGMAX`
   (on for HIP + FP8 lm_head, `=0` off; `SMALLTIDE_LMHEAD_GUMBEL` opt-in)
   - Streams the 248,320×2,048 FP8 lm_head once per 128-row vocab chunk, shared
     across ≤8 rows; no `[rows, vocab]` logits buffer (~8 MiB/step saved,
     less Infinity-Cache thrash).
   - Greedy mode wired into verify + plain decode; Gumbel-Max (Philox4x32-10)
     for pure-temperature sampling. Top-p/top-k/repetition-penalty unchanged
     on `logits_filter_rows`.

3. **Cache-aware DFlash-2 verify width** — `SMALLTIDE_CACHE_AWARE_DFLASH`
   (on, `=0` off)
   - Tier-0 hit-rate EMA + PCIe rescue-DMA budget can only shrink the verify
     window (lossless). Neutral at the default budget on warm-cache workloads;
     rescue guard for cold/paged situations.

4. **Decode micro-fusions**
   - `hc_up_mix_reduce_fp8_f32` rows=1 register fast path (no LDS staging):
     −15 % kernel time (timer A/B; `-ffast-math` reassociation may flip
     near-tie tokens vs the generic kernel — in-binary parity unchanged).
   - `gemv_fp8_swiglu_f32` rows=1 (−40 launches/token,
     `SMALLTIDE_NO_SWIGLU_FUSE=1` opts out) and GDN conv+gate fusion (−30/token):
     tok/s-neutral on this GPU-bound card, frees CPU submit budget.

Parked behind flags, not in defaults: tiled GQA-WMMA prefill attention
(`SMALLTIDE_QSA_TILED=1`; measured slower, 857 vs 1059 tok/s prefill).

## Verification & Safety

- **Parity:** Matched-flag A/B toggles byte-identical (plain 944 chars, spec
  911 chars); bench-suite DIFF pattern unchanged (`DIFF@58`, pre-existing).
  Cross-config identity is not guaranteed in paged mode — the faster suite
  shifts async promotion timing and can flip near-tie tokens (documented).
- **Stress:** 6,000+ forward passes / >200k mapped polls (incl. continuous
  4,688-token spec run to EOS at 50.3 tok/s, 2,069-token plain at 42.7 tok/s)
  with no hangs or stale routes; tok/s stayed in the normal band throughout.
- **Fallbacks:** every feature has an explicit `=0` opt-out; publish/argmax
  trait methods default to `Unsupported` on CUDA/CPU, so non-HIP paths execute
  the original code unchanged. `cargo test -p smalltide-model-qwen4 -p
  smalltide-core` passes; release build clean.
