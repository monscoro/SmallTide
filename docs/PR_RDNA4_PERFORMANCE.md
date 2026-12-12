# PR: RDNA 4 (`gfx1200`) performance series — mapped coherent ring, fused LM-head argmax, launch fusions

## Summary

Improves Qwen4-35B-A3B decode throughput and host synchronization overhead on
**AMD RDNA 4 (`gfx1200`) under Windows 11 WDDM (`amdhip64_7.dll`)**, keeping
CUDA/CPU backends untouched via trait defaults. Validated on the RX 9060 XT
16 GB (32 CUs, 128-bit GDDR6, 32 MB Infinity Cache) + Ryzen 9 3900XT
(PCIe 3.0 x16 measured at ~14 GB/s); kernels are arch-generic `gfx12`
(`gfx1201` builds, not re-measured here). Headline result: plain decode
**42.6 → 50.4 tok/s (+18.3 %)** and host syncs **14.3 → 0.34/token** at
unchanged acceptance length (see Benchmarks).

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
     across ≤8 rows; no `[rows, vocab]` logits buffer (~8 MiB/step saved at
     M=8, less Infinity-Cache thrash).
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
     `SMALLTIDE_NO_SWIGLU_FUSE=1` opts out) and GDN conv+gate fusion
     (−30/token): tok/s-neutral on this GPU-bound card, frees CPU submit budget.

Parked behind flags, not in defaults: tiled GQA-WMMA prefill attention
(`SMALLTIDE_QSA_TILED=1`; measured slower, 857 vs 1059 tok/s prefill).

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
tiled QSA prefill, 4-bit KV geometry, `hc_down_inj` redesign) are documented in
`docs/RDNA4_GFX1200_FINDINGS.md`.

Architecture detail per subsystem (mechanisms, not repeated above):

- **Ring:** 8 step slots × (40 layer slots × 512 B + final slot), monotonic
  `ready_seq`; publish = payload stores → `__threadfence_system()` → flag store;
  host waits on the event recorded after publish, then verifies the seq flag
  before reading. Slot reuse is safe because host consumption of step *N*
  completes before step *N+8* can publish (sequential host loop) and seq is
  monotonic (stale flags compare unequal by construction).
- **LM-head kernel:** grid `(n_chunks, 1)` × 128 threads; each warp owns
  `chunk_cols/4` vocab rows, loads each weight row once and dots it against all
  ≤8 token rows (activations stay L1-resident); partials reduce in a second
  small kernel. Greedy summation order matches the rows=1 GEMV path.
- **Cache-aware width:** attempts to exceed the EMA width are never made —
  the mechanism only ever shrinks (`effective_dflash_draft_len`); acceptance
  sampling itself is untouched, so verification stays lossless regardless of
  the predicted-DMA estimate quality.

## Verification & Safety

### Parity evidence

- **Matched-flag A/B (same binary):** plain greedy and spec greedy outputs are
  byte-identical with the ring on vs off and with the fused LM-head on vs off
  (944 / 911 generated chars compared) when all other flags are held equal.
- **Same-config determinism:** repeated runs of either configuration are
  byte-identical (verified defaults-vs-defaults and off-vs-off).
- **Known limitation (by design of the paged runtime):** cross-configuration
  token identity is *not* guaranteed. The faster suite shifts async
  expert-promotion landing points, which changes the resident set mid-run and
  can flip near-tie tokens — the same mechanism behind the pre-existing
  bench-suite `DIFF@58` (plain vs speculative) in the baseline. This PR does
  not change that pattern; spec-vs-plain consistency *within* a binary is
  unchanged.
- **2a note:** the `hc_up_mix_reduce` rows=1 fast path reassociates FMAs under
  `-ffast-math`; expect ulp-level differences vs the generic kernel (token
  flips at near-ties possible, as with any kernel restructuring). The spec
  verifier compares against this binary's own plain decode either way.

### Stress evidence

- Continuous runs with the ring enabled: spec to EOS (4,688 tok at
  50.3 tok/s, ~2,500 steps) + plain (2,069 tok at 42.7 tok/s) + parity/bench
  runs — >200,000 per-layer mapped polls, no hangs, no stale routes, and no
  timeout-fallback storms (tok/s stayed in the normal band throughout; the
  fallback counter is internal).
- The 500 ms poll timeout bounds worst-case host behavior on any GPU/driver
  anomaly: expiry falls back to the classic sync transport for that layer.

### Fallback matrix (per feature × backend)

| Feature | HIP | CUDA | CPU / other |
|---|---|---|---|
| Mapped ring | on by default (`=0` off) | publish = `Unsupported` → D2H sync path | same (D2H path) |
| Fused LM-head argmax | on by default if FP8 lm_head (`=0` off) | trait default `Unsupported`, gated by HIP check at engine load | same |
| Gumbel sampling | opt-in (`=1`) | falls back to logits sampling | same |
| Cache-aware width | on by default (`=0` off) | on (host-only logic) | on (host-only logic) |
| SwiGLU rows=1 fusion | HIP kernel; `SMALLTIDE_NO_SWIGLU_FUSE=1` opts out | existing path unchanged | existing path unchanged |
| Tiled QSA prefill | off by default (`=1` opts in, slower) | unchanged | unchanged |

Opt-out summary: `SMALLTIDE_MAPPED_RING=0`, `SMALLTIDE_LMHEAD_ARGMAX=0`,
`SMALLTIDE_CACHE_AWARE_DFLASH=0`, `SMALLTIDE_NO_SWIGLU_FUSE=1` each restore the
exact pre-series code path for their subsystem.

### Reproduction

```powershell
.\smalltide.cmd build
# Baseline:
$env:SMALLTIDE_MAPPED_RING="0"; $env:SMALLTIDE_LMHEAD_ARGMAX="0"; $env:SMALLTIDE_CACHE_AWARE_DFLASH="0"
.\smalltide-cli.exe run --env .env.qwen4 -p "<prompt>" -n 256 --bench-suite
# RDNA4 suite: unset the three vars above (defaults on for HIP) and repeat.
# Prefill: --bench-prefill 8192 ; host counters: $env:SMALLTIDE_PERF_STATS="host"
```

Recommended local config for 16 GB cards (also used for the numbers above):
`SMALLTIDE_PLE_RAM_MB=20000`, `SMALLTIDE_EXPERT_VRAM_MB=8700`,
`SMALLTIDE_VRAM_PRESSURE_BUDGET_MB=12288` (keeps the working set below the
~12.0–12.5 GiB WDDM spill cliff measured with `vram-probe`).

### Residual risks

- **WDDM coherency assumption:** the ring relies on payload visibility after
  event completion (measured on ROCm 7.2 / Adrenalin on this machine, and
  additionally guarded by the seq-flag check + timeout fallback). A driver
  change breaking visibility would degrade to the sync path via timeouts,
  not corrupt output — worst case is the 500 ms × per-layer stall before
  fallback engages on the first affected step.
- **`gfx1201` not re-measured:** same `gfx12` HSACO targets are built
  (`gfx1201,gfx1200`); expect equal or better behavior (2× CUs/bandwidth),
  but the numbers in this PR are `gfx1200`-only.
- **Prefill is unchanged** (−0.5 %, within noise): all gains are decode-path.
