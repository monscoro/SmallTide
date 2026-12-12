# PR: RDNA 4 (`gfx1200`) performance series — mapped coherent ring, fused LM-head argmax, launch fusions

## Summary

Improves Qwen4-35B-A3B decode throughput, host synchronization overhead, and
multi-token memory traffic on **AMD RDNA 4 (`gfx1200`) under Windows 11 WDDM
(`amdhip64_7.dll`)**, keeping non-HIP backends (`CUDA` / `CPU`) untouched via
clean trait defaults. Validated on the RX 9060 XT 16 GB (`gfx1200`, 32 CUs,
128-bit GDDR6, 32 MB Infinity Cache) + Ryzen 9 3900XT (64 GB DDR4, PCIe 3.0 x16,
Windows 11 WDDM); the kernels are arch-generic `gfx12` and build for `gfx1201`
as well, but `gfx1201` hardware was not re-measured in this series.

Parity is deterministic per configuration, and the matched-flag A/B toggles used
for verification below (ring on/off, LM-head fused/unfused) measured
byte-identical greedy outputs. Cross-configuration token identity is *not*
guaranteed in paged mode: the faster suite shifts async expert-promotion timing,
which can flip near-tie tokens (documented in Verification).

## Benchmarks (RX 9060 XT 16 GB `gfx1200`, Windows 11 WDDM, PCIe 3.0 x16)

*Timer-free (`SMALLTIDE_SEGTIME_KERNELS` off), 1 warm-up + median of 3 runs
(`PLE_RAM_MB=20000`, `EXPERT_VRAM_MB=8700`, 12 GiB WDDM pressure cap). Host-stats
rows are single spec runs per configuration (`SMALLTIDE_PERF_STATS=host`).*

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

*(Detailed hardware/WDDM analysis, including evaluated dead-ends such as FP8-WMMA
at `M<=16`, HIP Graphs `0.99x` under WDDM, and LDS-heavy tiled QSA, is documented
in `docs/RDNA4_GFX1200_FINDINGS.md`.)*

## Key Changes

1. **Zero-Copy Mapped Coherent Ring for Per-Layer Routing & Final Token ID
   (`SMALLTIDE_MAPPED_RING`, default on for HIP, `=0` disables)**
   - Allocates a cache-line-aligned 8-slot ring buffer
     (`hipHostMallocMapped | hipHostMallocCoherent`) in `pager.rs` for the 40
     per-layer routing tables (`rows <= 8`) and final token IDs.
   - Adds lightweight HIP-only `route_publish` and `token_publish` kernels
     (`__threadfence_system()` + sequence flag) paired with `hipEventRecord` /
     `hipEventQuery` polling on the host. Note: raw flag-spinning alone never
     observes the writes on WDDM (measured — L2 write-back flushes only at sync
     points); event completion is the reliable signal.
   - Eliminates 40 copy-stream D2H roundtrips per forward step while letting
     Shared MLP + Pass-1 resident experts execute asynchronously. Includes a
     500 ms timeout and automatic fallback to `memcpy_d2h_sync`
     (`Unsupported` default on CUDA/CPU).

2. **Fused Chunked FP8 LM-Head Argmax + Gumbel-Max
   (`SMALLTIDE_LMHEAD_ARGMAX`, default on for HIP; `SMALLTIDE_LMHEAD_GUMBEL` opt-in)**
   - Streams the `248,320 × 2,048` FP8 `lm_head` once per 128-row vocabulary
     chunk, shared across `M <= 8` rows (`smalltide_qwen4_lmhead_argmax_f32`),
     reducing logits directly in registers without materializing
     `M × 248,320 × f32` (~8 MiB at M=8) in VRAM or thrashing the 32 MB
     Infinity Cache.
   - Supports deterministic greedy reduction (for DFlash-2 verification and
     greedy decode) as well as Philox4x32-10 Gumbel-Max sampling
     (`SMALLTIDE_LMHEAD_GUMBEL=1`, pure temperature only); Top-P / Top-K /
     Repetition-Penalty continue using `logits_filter_rows`.

3. **Cache-Aware Adaptive DFlash-2 Verify Width
   (`SMALLTIDE_CACHE_AWARE_DFLASH`, default on, `=0` disables)**
   - Uses the observed Tier-0 expert hit-rate EMA and a PCIe DMA rescue budget
     to dynamically cap speculative verification width, preventing PCIe 3.0
     rescue-DMA stalls on 16 GB cards. Measured neutral at the default
     15 ms budget on warm-cache workloads (prose rescues/step 64.2 → 64.1);
     at aggressive budgets it cuts rescues ~13 % at flat tok/s — a stall guard
     for cold/paged situations, not a speed feature.

4. **Hyper-Connection & Decode Micro-Fusions**
   - Register-staged `rows=1` fast path for `hc_up_mix_reduce_fp8_f32`
     (−15 % kernel time in timer A/B, avoiding LDS staging; note `-ffast-math`
     reassociation can flip near-tie tokens vs the generic kernel).
   - Scalar `rows=1` SwiGLU fusion (`gemv_fp8_swiglu_f32`) and GDN Conv/Gate
     fusion in the decode batch (−40 to −70 launches/token). Tok/s-neutral on
     this GPU-bound card; frees CPU submit budget on the 3900XT.

## Verification & Safety

- **Parity:** Matched-flag A/B toggles measured byte-identical greedy outputs
  (plain 944 chars, spec 911 chars; ring on/off and LM-head fused/unfused);
  same-config runs are deterministic. Cross-config token identity is *not*
  guaranteed in paged mode: the faster suite shifts async expert-promotion
  landing points, which can flip near-tie tokens (the baseline already shows
  plain-vs-spec divergence at `DIFF@58` in bench-suite). Bench-suite DIFF
  pattern is unchanged by this PR.
- **WDDM Stability Stress Test:** Validated across 6,000+ forward passes /
  >200,000 per-layer mapped polls (including continuous 4,688-token spec and
  2,069-token plain runs to EOS at 50.3 / 42.7 tok/s) with no hangs or stale
  routes observed and tok/s in the normal band throughout (no timeout
  fallback storms).
- **Safe Opt-Out & Cross-Backend Isolation:** Every feature has an explicit
  `=0` opt-out env var. Publish/argmax trait methods default to `Unsupported`
  on CUDA/CPU, so non-HIP paths execute the original code path unchanged;
  LM-head fusion additionally requires an FP8 `lm_head`.
