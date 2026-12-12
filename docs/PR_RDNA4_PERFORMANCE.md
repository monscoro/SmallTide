# PR: RDNA 4 (`gfx1200`) performance series — mapped coherent ring, fused LM-head argmax, launch fusions

**Target:** `main` · **Branch:** `pr/rdna4-gfx1200-performance`
**Hardware validated:** RX 9060 XT 16 GB (`gfx1200`, 32 CUs, 128-bit GDDR6,
32 MiB Infinity Cache), Windows 11 WDDM (`amdhip64_7.dll`, ROCm 7.2),
Ryzen 9 3900XT, PCIe 3.0 x16 (~14 GB/s measured H2D).
Full measurements and rejected-hypothesis log: `docs/RDNA4_GFX1200_FINDINGS.md`.

## Benchmarks (`gfx1200`, timer-free, median of 3 after warm-up)

Config: `PLE_RAM_MB=20000`, `EXPERT_VRAM_MB=8700`, pressure budget 12288 MiB.

| Metric | Baseline (all flags 0) | RDNA4 suite | Δ |
|---|---:|---:|---:|
| Bench-suite plain decode (warm) | 42.6 tok/s | **50.4 tok/s** | **+18.3 %** |
| Bench-suite spec winner (warm) | 68.3 tok/s | 68.5 tok/s | +0.3 % |
| Spec verify step | 37.97 ms | 36.77 ms | −3.2 % |
| Prose spec (miss-heavy) | 48.6 tok/s | 49.7 tok/s | +2.3 % |
| Prefill 8192 (warm) | 1062 tok/s | 1057 tok/s | −0.5 % |
| Host syncs/token (spec) | 14.3 | 0.34 | −97.6 % |
| Host sync wait (spec run) | 3752 ms | 466 ms | −87.6 % |
| Host launches/token (spec) | 302 | 320 | +5.9 % (publish kernels) |

Known non-wins (documented in `docs/RDNA4_GFX1200_FINDINGS.md` §3): FP8-WMMA at
M≤16, HIP graphs on WDDM (0.99×), 4-bit KV on Qwen4 geometry, `hc_down_inj`
redesign (isolated bench: already at DRAM limit; engine figure was a timer
artifact), tiled GQA-WMMA prefill (occupancy), GDN-recurrent rewrite (≤2 %).

## Motivation

On 16 GB RDNA4 under WDDM, Qwen4 decode was host-bound in a specific way: every
forward pass paid ~40 synchronous route readbacks (one per layer) to plan expert
rescues on the host, plus a final token-id sync per step — 41 syncs/token plain
decode (14/token under speculation), ~90 % of wall time spent waiting. The GPU
itself is bandwidth-saturated (292 GB/s FP8 GEMV measured); the wins below come
from removing host round-trips and redundant DRAM traffic, not from new math.

## Architecture changes per subsystem

- **Mapped coherent ring (HIP backend + Qwen4 pager/forward/engine).**
  GPU publish kernels copy per-layer routes and final token ids into an 8-slot
  coherent mapped ring (`hipHostMallocMapped|Coherent`), fence system-scope, and
  the host polls the recorded event (`hipEventQuery`) before reading payloads
  zero-copy. Isolation probes showed flag-only polling never observes writes on
  WDDM (L2 write-back flushes only at sync points); event completion does.
  `try_stage_rescues_split`, slot tables, and both decode paths are otherwise
  unchanged; any failure (unsupported backend, 500 ms poll timeout, seq mismatch)
  falls back to the existing `memcpy_d2h_sync` transport byte-for-byte.
- **Fused LM-head chunked argmax + Gumbel-Max (HIP, Qwen4).** 128-wide vocab
  chunks, lm_head FP8 weights streamed once and shared across ≤8 rows, argmax
  tracked in registers — no `[rows, 248320]` logits buffer (saves ~10–16 MiB
  GDDR6 traffic/step and Infinity-Cache thrash). Greedy mode wired into
  speculative verify and plain greedy decode; Gumbel-Max mode (Philox4x32-10)
  for pure-temperature sampling. Top-p/top-k/repetition-penalty keep using
  `logits_filter_rows` (they need the distribution).
- **Launch fusions (3a).** Scalar fused `gemv_fp8_swiglu_f32` for rows=1 shared
  expert (−40 launches/token) and GDN conv+gate fusion in the decode batch
  (−30/token). Tok/s-neutral on this GPU-bound card; frees CPU submit budget.
- **HC register fast path (2a).** `hc_up_mix_reduce_fp8_f32` rows=1 keeps the
  activation segment in registers instead of LDS staging (−15 % kernel time,
  timer A/B). Note: under `-ffast-math` this reassociates FMAs (ulp-level
  differences; in-binary spec-vs-plain parity unchanged).
- **Cache-aware DFlash width (AP1).** Tier-0 hit-rate EMA + predicted rescue-DMA
  budget can only shrink the verify window (lossless either way). Neutral at
  default budget on warm-cache workloads; at aggressive budgets it cuts
  rescues ~13 % on prose at flat tok/s — a DMA-stall guard, off by default
  behavior change only via smaller windows when misses are predicted.
- **Bench scaffolding.** `take_host_stats` / kernel-time trait exposure and
  bucketed prints behind `SMALLTIDE_PERF_STATS` (`=host` for undistorted
  counters); 35 missing kernel names in `kernel_name`.

## Feature flags & safe fallbacks

All new behavior is env-gated and falls back cleanly:

| Flag | Default (this PR) | Fallback |
|---|---|---|
| `SMALLTIDE_MAPPED_RING` | on for HIP, `=0` disables | classic D2H sync transport |
| `SMALLTIDE_LMHEAD_ARGMAX` | on for HIP + FP8 lm_head, `=0` disables | `matmul_rows` + `argmax_rows_fast` |
| `SMALLTIDE_LMHEAD_GUMBEL` | off (opt-in) | `sample_from_logits(_penalized)` |
| `SMALLTIDE_CACHE_AWARE_DFLASH` | on, `=0` disables | EMA acceptance width only |
| `SMALLTIDE_QSA_TILED` | off (measured slower, parked) | scalar split-K attention |
| `SMALLTIDE_NO_SWIGLU_FUSE` | unset (fuse on) | `silu_mul` + GEMV |

CUDA/CPU backends: publish/argmax trait methods default to `Unsupported` or
no-op, so ring/LM-head paths automatically stay on the classic transport;
non-Qwen4 engines are untouched.

## Parity & stress evidence

- Plain greedy and spec greedy outputs **byte-identical** ring-on vs ring-off
  (same binary, LM-head flag on in both, measured pre-merge and re-verified
  same-config determinism post-merge: defaults-vs-defaults and off-vs-off runs
  are each byte-identical; cross-config token identity is *not* guaranteed in
  paged mode because the faster ring path shifts async promotion landing
  points — rescue counts and tokens then legitimately diverge, as they already
  do between plain and speculative decoding in the baseline suite);
  bench-suite DIFF pattern unchanged (`DIFF@58`, pre-existing).
- Fused LM-head plain greedy byte-identical to unfused; Gumbel smoke run at
  T=0.7 produces coherent sampled text.
- Stress: spec run to EOS (4,688 tok) + plain run (2,069 tok) + parity/bench
  runs — >200k layer polls, no hang, no stale-route symptoms, no timeout
  collapse in tok/s.
- `cargo test -p smalltide-model-qwen4 -p smalltide-core`: passing.
