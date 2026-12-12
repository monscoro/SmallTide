# RDNA 4 (`gfx1200`) Findings — RX 9060 XT 16 GB under Windows 11 WDDM

Measured on: AMD Radeon RX 9060 XT 16 GB (Navi 44, `gfx1200`, 32 CUs, Wave32,
128-bit GDDR6, 32 MiB Infinity Cache), Ryzen 9 3900XT, 64 GB DDR4, PCIe 3.0 x16,
Windows 11 WDDM (`amdhip64_7.dll`, ROCm 7.2). Model: Qwen4-35B-A3B NVFP4
(10,240 experts, 40 layers = 30 Gated DeltaNet + 10 QSA), FP8 dense + FP8 lm_head,
elastic FP8 KV (32K → 256K), DFlash2 speculative decoding.

## 1. Hardware & driver characteristics (measured)

| Quantity | Value | Source |
|---|---:|---|
| FP8 E4M3 GEMV bandwidth (`lm_head` 201024×2304) | 292.8 GB/s | `bench-gpu` |
| MXFP8 GEMV bandwidth | 312.2 GB/s | `bench-gpu` |
| NVFP4 GEMV bandwidth (192 MB working set) | 159.7 GB/s | `bench-gpu` |
| PCIe 3.0 x16 H2D DMA (pinned, per expert) | 14.0 GB/s | `probe` |
| VRAM read bandwidth, resident range | ~152 GB/s (probe shape) | `vram-probe` |

### The 12.0–12.5 GiB WDDM spill cliff

`vram-probe` (DXGI budget 15.06 GiB, reservation 7.65 GiB granted): read bandwidth
stays ~152 GB/s up to 12.0 GiB allocated, then collapses to ~13 GB/s from 12.5 GiB —
the WDDM driver silently backs the excess with system memory over PCIe while
`hipMemGetInfo` still reports it as VRAM. Consequences baked into the validated
configuration:

- `SMALLTIDE_EXPERT_VRAM_MB=8700` (Tier-0 ≈ 5095/10240 experts, 8.5 GiB),
- `SMALLTIDE_VRAM_PRESSURE_BUDGET_MB=12288` (12 GiB ceiling for the half-aware
  pressure shrinker; note the startup snapshot still shows ~13.0–13.4 GiB *before*
  the shrink loop engages — the cap acts through `query_pressure_vram`, `engine.rs`),
- `SMALLTIDE_PLE_RAM_MB=20000`: the 19.1 GiB Layer-1 PLE n-gram table
  (160,003,584 rows) is served from a 20 GiB host RAM row cache. Honest caveat:
  first-touch rows of a cold process still come from NVMe (zero-copy safetensors
  reads, `ple.rs`); measured `ple_io = 0.0 ms` applies to warm passes within a
  long-running server process.

### WDDM memory ordering: flags alone never arrive (the "variant K" finding)

Coherent mapped host memory (`hipHostMallocMapped | hipHostMallocCoherent`,
values `0x2 | 0x4000_0000`, verified against ROCm 7.2 headers) allocates and maps
fine on this machine, and GPU writes **do** land in host RAM — but only at stream
sync points. Isolation probes (single-thread scalar payload, 128-thread uint4
striped payload, system-scope atomic flag, resident-spin rendezvous) all timed
out when the host polled the sequence flag alone: dirty L2 lines are not flushed
to host memory by `__threadfence_system()` under WDDM without eviction pressure
(plasm's Linux/KFD ping-pong only works because its 200 in-kernel iterations
constantly evict). What works reliably: write payload + flag, record an event
after the publish kernel, poll `hipEventQuery` — at event completion the payload
is visible without any stream sync (measured 32.9 µs coherent ping-pong round
trip on this machine). The mapped ring (below) is built on exactly this
mechanism, with the seq flag kept as an integrity check after the event.

## 2. Verified optimizations (final 3-run medians, timer-free)

Configuration: `PLE_RAM_MB=20000`, `EXPERT_VRAM_MB=8700`, pressure budget 12288 MiB,
`SEGTIME_KERNELS` off. Baseline = all opt-in flags 0; Suite = all winners on.

| Metric (median of 3) | Baseline | RDNA4 suite | Δ |
|---|---:|---:|---:|
| Bench-suite plain decode (warm) | 42.6 tok/s | **50.4 tok/s** | **+18.3 %** |
| Bench-suite spec winner (warm) | 68.3 tok/s | 68.5 tok/s | +0.3 % |
| Spec verify step | 37.97 ms | 36.77 ms | −3.2 % |
| Acceptance length (AL) | 2.99 | 2.95 | — |
| Prose prompt (miss-heavy, spec) | 48.6 tok/s | 49.7 tok/s | +2.3 % |
| Prose rescues/step | 64.2 | 64.1 | −0.1 % |
| Prefill 8192 tok (warm) | 1062.2 tok/s | 1057.1 tok/s | −0.5 % |
| Host: launches/token (spec) | 302 | 320 | +5.9 % (publish kernels) |
| Host: syncs/token (spec) | 14.3 | **0.34** | −97.6 % |
| Host: sync wait (spec run) | 3752 ms | 466 ms | −87.6 % |
| Host: launch CPU (spec run) | 181.6 ms | 145.6 ms | −19.8 % |

Bench-suite DIFF pattern unchanged (`DIFF@58`, pre-existing cold/warm PLE effect);
plain and spec greedy outputs byte-identical ring-on vs ring-off (same binary).

### What shipped

- **Mapped coherent ring (step 4)** — the big decode win. Per forward step the GPU
  publishes each layer's route (and finally the token ids) into an 8-slot coherent
  mapped ring; the host polls the recorded event and reads payloads zero-copy,
  eliminating the 40 per-layer `memcpy_d2h_sync` route readbacks and the final
  token D2H. This is what removes ~41 host syncs/token from plain decode.
  Stress-validated: one spec run to EOS (4,688 tok) + one plain run (2,069 tok)
  plus parity/bench runs — >200k layer polls, no hang, no stale route.
- **AP2/3a launch-fusion scaffolding + kernels** — `take_host_stats` trait exposure,
  scalar fused `gemv_fp8_swiglu_f32` for rows=1 (−40 launches/token), GDN
  conv+gate fusion in the decode batch (−30/token). Tok/s-neutral on this
  GPU-bound config; keeps CPU submit budget for the ring publish kernels.
- **2a-up HC register fast path** — `hc_up_mix_reduce_fp8_f32` rows=1 keeps the
  activation segment in registers (no LDS staging, no 16-row loop):
  −15 % kernel time in timer A/B (433.8 → 370.1 ms/127 tok). Caveat: under
  `-ffast-math` the restructured kernel reassociates FMAs (ulp differences,
  token flip at a near-tie); in-binary spec-vs-plain parity pattern unchanged.
- **2b fused LM-head chunked argmax + Gumbel-Max** — 128-wide vocab chunks,
  weights streamed once and shared across ≤8 rows, no `[rows, vocab]` logits
  buffer (saves ~10–16 MiB GDDR6 traffic/step and Infinity-Cache thrash at
  248,320 vocab). Greedy wired into verify + plain decode
  (`SMALLTIDE_LMHEAD_ARGMAX`), Gumbel-Max (Philox4x32-10) for pure-temperature
  sampling (`SMALLTIDE_LMHEAD_GUMBEL`); top-p/top-k/repetition-penalty stay on
  `logits_filter_rows` (that path needs the distribution). Plain greedy output
  is byte-identical to the unfused path.
- **AP1 cache-aware DFlash width** — Tier-0 hit-rate EMA + predicted rescue-DMA
  budget shrinks the verify window only (lossless). Neutral at the default
  15 ms budget on warm-cache workloads (rescue counts unchanged); at a 3 ms
  budget it cuts rescues ~13 % on prose at flat tok/s — a DMA-stall guard for
  cold/paged situations, not a speed feature on this machine.

## 3. Rejected hypotheses (so nobody re-investigates them)

- **NVFP4 → FP8 WMMA for decode/verify (M ≤ 16).** The builtin
  (`__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12`, int2 fragments)
  exists and compiles for `gfx1200`, but at M≤16 the workload is pure weight
  streaming: plasm's own bench measures 3.14 TFLOPS / 61 GB/s effective on this
  GPU (latency/occupancy-bound), our twin-kernel probe shows parity with the F16
  path. At prefill shapes (M≥64, weights Infinity-Cache-resident) FP8-WMMA is
  1.4–1.5× the F16 twin in the plasm layout — worth revisiting only inside the
  dense prefill GEMMs, and only with a layout-verified port.
- **HIP Graphs under WDDM.** `bench-gpu`: graph launch = 0.99× raw launch.
  The remaining ~800 launches/token cost ~2 µs CPU each (~4 % of decode time);
  the 40 *syncs* were the real problem, and the ring removes those directly.
- **4-bit KV cache (`k8v4`) on Qwen4.** Qwen4 has only 10 QSA layers × 2 KV
  heads × 256 dims (10.4 KiB/token total) and the indexer caps reads at ~2,051
  keys. Even full Q4 K+V saves only 500–1,160 MiB at 256K context
  (+296…686 expert slots) — not worth the numerics risk on top of sparse
  indexer attention. Dropped.
- **`hc_down_inj` "40 µs" bottleneck.** Timer artifact: isolated microbench
  measures 4.25 µs hot / 6.11 µs cold weights (365 GB/s, at the DRAM limit);
  warp-per-row and persistent-grid variants land in the same band. Separate
  R1-kernel VGPR reduction (101 → 45) changed nothing. Kernel is fine.
- **GDN-recurrent rewrite.** Measured 2.0 % (plain) / 1.3 % (spec) of kernel
  time (timer-inflated; true share lower). Parked.
- **Tiled GQA-WMMA prefill attention.** Built, measured **slower**
  (857 vs 1059 tok/s bench-prefill): 64-thread blocks at ~52 KiB LDS give only
  ~2 resident waves/CU. Parked behind `SMALLTIDE_QSA_TILED=1`.
- **VGPR occupancy trap (>128 VGPR) in decode/spec hot kernels.** Audit of the
  shipped HSACO: every decode/spec hot kernel is ≤101 VGPR
  (`hc_down_inj` 101, `moe_*_grouped_wmma2` 83, `gemv_multi_wmma` 70,
  `gdn_recurrent` 59, `qsa_attn_split` 45, `lmhead_argmax` 75). Only prefill
  WMMA kernels exceed it (`gemm_fp8_rows_wmma_x16` 168, `gemv_multi_rows` 192,
  `moe_*_grouped_wmma_m64` 156–158) where they are compute-bound anyway.

## 4. Environment notes for reproducers

- Build: `.\smalltide.cmd build` (sources MSVC env for `hipcc` automatically;
  plain `cargo build` fails on missing C++ headers under ROCm clang).
- Validated flags: `SMALLTIDE_MAPPED_RING=1`, `SMALLTIDE_LMHEAD_ARGMAX=1`,
  `SMALLTIDE_CACHE_AWARE_DFLASH=1` (all opt-in on this branch; HIP defaults are
  evaluated for the PR branch), `SMALLTIDE_PLE_RAM_MB=20000`,
  `SMALLTIDE_EXPERT_VRAM_MB=8700`, `SMALLTIDE_VRAM_PRESSURE_BUDGET_MB=12288`.
- Measurement caveat: per-kernel event timing inflates short kernels when the
  timer drops CPU submit rate below GPU consumption; use isolated microbenches
  for absolute µs/launch of small kernels, and timer-free wall-clock medians
  (≥3 runs) for tok/s claims. Spec tok/s varies ±10 % run-to-run on this setup.
