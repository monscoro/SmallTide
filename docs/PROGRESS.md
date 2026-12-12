# SmallTide Progress & Multi-LLM Handoff Log

> **Handoff Rule for Every LLM Session:** Read `PLAN.md` and this file first. Before ending a session or switching tools, update **Current Status**, **Environment & Build Commands**, **Locked Invariants**, **Benchmarks**, and **Next Actionable Steps**.

---

## Current Status
* **RDNA4 (`gfx1200`) performance series merged (2026-12-12, RX 9060 XT 16 GB, Windows 11 WDDM, `performance/plasma_research` → `main` → `pr/rdna4-gfx1200-performance`). Final timer-free 3-run medians, `PLE_RAM_MB=20000` / `EXPERT_VRAM_MB=8700` / pressure budget 12 GiB: plain decode **42.6 → 50.4 tok/s (+18.3 %)**, spec winner 68.3 → 68.5 tok/s (verify 37.97 → 36.77 ms), prose spec 48.6 → 49.7 tok/s, prefill 8192 neutral (~1060 tok/s); host syncs **14.3 → 0.34/token**, sync wait 3752 → 466 ms. Shipped (all opt-in env flags, safe fallbacks): mapped coherent route/token ring via publish kernels + `hipEventQuery` (flag-only polling never observes writes on WDDM — measured), fused LM-head chunked argmax + Gumbel-Max, rows=1 HC register fast path, 3a launch fusions (SwiGLU rows=1, GDN conv/gate), cache-aware DFlash width guard. Parked after measurement: FP8-WMMA decode (bandwidth-bound), tiled GQA-WMMA prefill (857 vs 1059 tok/s, occupancy), `hc_down_inj` redesign (isolated bench 6.11 µs cold = DRAM limit; engine 40 µs was a timer artifact), HIP graphs (0.99×). Full analysis: `docs/RDNA4_GFX1200_FINDINGS.md`, port plan `docs/plasma-port-plan.md`, PR draft `docs/PR_RDNA4_PERFORMANCE.md`.
* **Thinking-loop investigation (2026-11-29, RTX PRO 6000, `.env.rtx6000`, nothing committed). The loops come from the weights, not from the engine; `Inkling-2-Mini-Unbound` loops about three times as often as the original checkpoint.**
  Test: one hard prompt (a lock-free MPSC queue bug, effort 0.9, temp 0.6 / top-k 40 / top-p 0.95, 8,000 tokens, 12 salted
  copies through `run`), counting tight loops (last 4 KB of output compresses below 15%). No checkpoint ever
  left thinking on this prompt within 8,000 tokens.
  - Original 3/12, Unbound 9/12. Unbound on the token-by-token f32 path (`SMALLTIDE_PREFILL=token SMALLTIDE_SPEC=0`
    through `run`) 4/4, and with only `SMALLTIDE_SPEC=0` on the server 3/4: speculation, batched prefill and the fast
    kernels are not the cause.
  - Engine against transformers PR #51050 (fp32, exact KV; `tools/inkling2_loop_ref.py`): with `--emulate-fp8-kv` the
    token path matches at layer 0 to 2e-5 with identical routing, so the FP8 KV cache is the only systematic
    deviation. Against the exact reference: next token the same at 148/150 positions, KL median 1e-4, mean 5e-3 (4e-3
    against the FP8-KV-emulated one: most of it is the model's sensitivity to rounding through router near-ties).
    At the loop site itself (3,300-token context, batched prefill, 160 decoded tokens that repeat one paragraph):
    158/160, KL mean 2.6e-3, and the reference gives the looping tokens p = 0.951 against the engine's 0.954.
  - What Unbound changes (all 192 attention and expert tensors differ): (a) in layers 4-23 the attention output
    projection `wo_ud` has its component along one shared direction multiplied by about -2 (a rank-1 term, 96% of
    that delta); (b) roughly rank-16 deltas on `wq_du / wk_dv / wv_dv / wr_du / gate_attn` and the rest of `wo_ud`;
    (c) a few percent of expert bytes. Hybrids: Unbound without (a) 8/12; original dense + Unbound experts 1/12;
    Unbound dense + original experts 6/12; original + (a) only 3/12; Unbound with `wq/wk/wr` reverted 5/12; Unbound
    with `wv_dv`, `gate_attn` reverted and `wo_ud` = original + (a) **3/12**.
  - `models/Inkling-2-Mini-Unbound-fix` is that last recipe (Unbound's experts, hard-linked). On the server: 1/3 on
    the prompt above (Unbound 4/4), and the same thinking length as the original on two easier prompts (about 20-23K
    characters on a logic puzzle, where Unbound thinks 14-16K). Not checked: whether it keeps what Unbound was made for.
  - Fixed: a request with `top_k: 0` decoded greedily (`clamp(1, vocab)`); it now means no top-k limit
    (`request_top_k` in server.rs, unit test). The previous binary is `target/release/smalltide-cli.before-topk.exe`.
  - Found, not changed: `serve` ignores `SMALLTIDE_PREFILL=token`; `SMALLTIDE_ATTN_SCALAR=1` runs the rows attention
    without the relative bias (61% of routes differ from the token path, the model calls the prompt "scrambled"), so
    it is not a reference; `SMALLTIDE_ROWS_CMP` fails in `restore_state` after a token prefill; the request `seed` is
    never used; the server's sampling defaults (0.6 / 40 / 0.95) differ from the checkpoint's `generation_config.json`
    (temperature 1.0, no truncation) - Unbound at 1.0 without truncation still looped 2/4;
    `.env.rtx6000` switches the thinking-loop detector off for Unbound, which is the checkpoint that needs it most.
* **Decode pass + `.env.rtx6000` (2026-11-28, RTX PRO 6000 Max-Q, `.env.rtx6000`: exact BF16 dense + full FP8 KV, nothing committed). Single-stream decode now beats the competitor's 300 W ×1 figures on both prose and code while running exact BF16 dense.**
  Server `bench/bench.py` (`osl=1024`, `.env.rtx6000`, adaptive width, DFlash2):
  - `prose --thinking` (temp 0.7): **161.6 tok/s** (draft 1.7 + verify **11.7 ms**; competitor 150.7 tok/s)
  - `code --thinking` (temp 0.7): **272.0 tok/s** (255.4 warmup; draft 1.7 + verify 14.4 ms, 4.36 tok/step; competitor 231.1 tok/s)
  - `prose` greedy (temp 0): **165.6 tok/s** (draft 1.7 + verify **11.3 ms**, was 157)
  - `code` greedy (temp 0): **188.2–200.7 tok/s** (draft 1.6–1.7 + verify 12.2–12.3 ms, was 185)
  - `edit` (`isl=1425`, temp 0.6): **173.8–249.7 tok/s** (TTFT 152 ms)
  - Multi-stream aggregate (`tools/bench_concurrency.py`, `SMALLTIDE_LANES=8`, 256 tok/req, temp 0):
    **×2 253.4** (was 223.7), **×4 331.4** (was 277.7), **×8 461.9 tok/s** (was 346.1; **+33.5%**; competitor prose 471.6).
  - **×8 code + thinking** (temp 0.7, 512 tok/req, 4096 total): **500.4 tok/s** (`62.6 tok/s` per stream, was 350.7; **+42.7%**; 8-stream verify step dropped `~39 ms → 28.7 ms`).
  Fixed-width `run` (`SMALLTIDE_SPEC_WIDTH=4`, greedy): step dropped `1.69 + 13.30 ms` → `1.56 + 11.76–12.07 ms` (`-1.4 to -1.7 ms/step`).
  What changed for decode & multi-stream:
  - *Multi-lane batched `vbatch` kernels* (`smalltide_attn_prep_rows_multi`, `smalltide_attn_prefill_wmma_split_multi` + `smalltide_attn_prefill_wmma_reduce_multi`, `smalltide_sconv_k4_rows_multi`, `smalltide_moe_post_sconv_rows_multi`, default fallback on `ComputeBackend` keeps HIP/CPU untouched): eliminates ~1,680 sequential per-lane launches/step at ×8 and runs all 8 lanes in parallel across 188 SMs.
  - *`hstream` (`9..64` rows) pipelining + Split-K (`SK=8`)* (`smalltide_gemv_multi_bf16_hstream_sk` + `smalltide_splitk_reduce_f32`): replaces 18-way conditional mux with unrolled `GH_SPANS=8` double-buffered weight prefetch and splits `ctrl_down` across 192 blocks instead of 24.
  - *Fused `smalltide_router_topk8_group_rows` extended to `1..=64` rows*: converts all 32 rows (`295 KB`) of `x → x16` in parallel across `rows` blocks instead of 1 SM in `moe_group_rows3`.
  - *Double-buffered weight pipelining (`GM_PIPE=8`)* in `smalltide_gemv_multi_bf16_xstream` and *cross-block Split-K (`SK=8`)* (`smalltide_gemv_multi_bf16_xstream_sk` + deterministic `smalltide_splitk_reduce_f32`) for tiny-N, large-K projections (`ctrl_down`: 192 × 4608, 192 blocks across all 188 SMs instead of 24; `-1.23 ms/step` isolated A/B), plus inline `f32 -> bf16` (`smalltide_gemv_multi_bf16_xstream_f32`) for tiny-K (`max_k <= 256`, saves 48 `f32_to_bf16_multi` launches/step on `ctrl_gf`).
  - *`cp.async` + wider SM grid* in `gemm_f32_rows_few` (64 blocks vs 8 on 128-expert router) & `gemv_multi_f32_few`.
  - *Fused `smalltide_router_topk8_group_rows`* (`ComputeBackend::router_topk8_and_moe_rows_grouped`, default fallback keeps HIP clean): 512-thread single-pass top-8 + `uint64_t` bitmask + 4-warp parallel prefix scan + parallel per-row `x -> x16` across `rows` blocks (saves 48 graph nodes/step and `route` global round-trip on resident layers).
  - *6-warp `float4` vectorization* of `smalltide_mix_rows` (192 threads vs 1024 scalar), `smalltide_ctrl_prep_multi` (single-pass register cache), `smalltide_ctrl_apply_norm_multi`, `smalltide_sconv_k4_rows_f32`, and `smalltide_gate_attn_sigmoid_mul_f32`; `#pragma unroll` on `mma_dot_k_mg` NVFP4 sub-blocks.
  - *Expanded thinking-loop detector* in `crates/smalltide-cli/src/server.rs` (exact up to 1024 tok in thinking, 4096-tok fuzzy 8-gram window (`>=55%`, `>=24` distinct), conservative 5th-pass 6-gram spiral check (`>=55%`, `min_prior=4`, `>=48` distinct — avoids false-positives on structured code/Three.js arrays in thinking), conservative 5th-pass ToolJson loop guard (`n >= 1536`, `min_prior=4`, `>=75%`, `>=32` distinct — stops runaway malformed tool-call loops without hitting 2-copy diffs), tool-call-safe thinking-exit bridge, client-visible `[SmallTide: loop detected ...]` notice on Thinking/Text channels (`SMALLTIDE_LOOP_NOTICE=0` to disable), optional `SMALLTIDE_MAX_THINKING_TOKENS`, clean thinking→text window reset).
  - *CUDA & ROCm/HIP precision parity fixes (vs official Transformers reference):*
    - Flipped CUDA `SMALLTIDE_MOE_NATIVE` default from on to **opt-in** (`== "1"`) in `crates/smalltide-backend-cuda/src/backend.rs` (matching ROCm/HIP and official Transformers FP32/BF16 expert dequantization; cuts Layer 0 prefill error `10.6% → 0.03%` with zero decode speed loss).
    - Added missing `__syncwarp()` after warp-private `rel_scr` shared-memory writes in `crates/smalltide-backend-cuda/kernels/attn_staged_ops.cuh` (Blackwell `sm_120a` independent thread scheduling).
    - Fixed FP8 KV (`SMALLTIDE_KV_FMT=fp8`) WMMA prefill/verify attention underflow in **both** CUDA (`attn_staged_ops.cuh`, `prefill_ops.cuh`) and ROCm/HIP (`prefill_ops.hip`): folded `v_scales` (`~5e-3`) into the FP16 `V` tiles (`[-4, 4]`) instead of into FP16 softmax weights `P`, keeping `P` in `[0, 1]` without FP16 subnormal flushing on long contexts (`4,506`-tok prompt vs FP32 scalar attention: `pos 10 L23` `9.16% → 5.03%`, `pos 512 L23` `18.1% → 10.8%`, `pos 4096 L23` `80.5% → 51.8%`, `6/6` top-1 match; **`20,496`-tok `SMALLTIDE_VERIFY_SELFTEST=24`: `22/22` (`100%`) identical to FP32 plain decode, `first divergence at None`**).
  - *Tried and not kept:* folding `f32 -> bf16` into `xstream` for large `K` (`+0.66 ms`), 256-K ping-pong inside `mma_dot_k_mg` (`+0.48 ms` register pressure), `SK=16` (`+0.26 ms` vs `SK=8`), `OPROJ_SK=2` (`+0.10 ms`), `SMALLTIDE_MOE_NATIVE_ROWS_MIN=16` at ×8 (`403.8` vs `461.9 tok/s` prose, `440.4` vs `500.4 tok/s` code+thinking — `wmma2` is faster and keeps FP16 inputs).
  - *Checks:* `cargo test --offline --release --workspace` **68/68 passed** (0 warnings across all 8 crates incl. HIP/CPU/CUDA).
* **BF16 goal, second stretch (2026-11-28, RTX PRO 6000 Max-Q, `.env.rtx-pro-6000`, nothing
  committed). Prefill is within 5-13% of the competitor's 300 W figures, decode at ~70%.**
  Steady-state prefill through the server (2nd request of a size; the first pays allocations and
  graph builds): 5K tok **13.1K tok/s** (was 10.5K), 9.9K 12.7-12.9K (11.0K), 20K 12.1-12.4K
  (10.8K), 38K 11.4-11.6K (9.75K), 77K 9.7-10.0K (8.35K), 153K 7.5-8.0K (6.6K). Their README:
  ~14.7K / 13.6K / 12.9K / 12.1K / 10.6K / 8.6K at those sizes (interpolated; FP8 dense).
  Decode, server, adaptive width: prose 157 tok/s greedy / 166 at temp 0.7, code 185 / 170 (was
  153 / 161 / 179 / 168 the same day; theirs ~230). Aggregate 1-8 streams: 221 at 2, 278 at 4,
  **346 at 8** (was 205 / 259 / 327).
  Absolute numbers drift ~4% with GPU temperature over a session: compare with interleaved runs
  (same binary, an env switch), which repeat to +-0.02 ms per verify step.
  What changed, prefill:
  - *Staged BF16 GEMM, tile per call* (`gemm_staged_ops.cuh`, `gemm_staged_tile` in backend.rs).
    An SM holds one block (the accumulators fill its 65536-register file: 512 threads x 128), so
    blocks run in waves of 188 and a part-filled wave idles SMs: 4096 x 3072 in 128 x 256 tiles is
    384 blocks = 3 waves, 136 x 256 is 372 = 2. Rows / outputs per block are fitted per call, two
    spans per stage. Bit-identical outputs at every chunk size; 436 -> 345 ms on a 20K prompt.
  - *Relative bias inside the staged attention kernel* (`attn_staged_ops.cuh`). The table
    [row-head][distance] was 403 MB per chunk and layer, written once (89 ms per 20K prefill) and
    read once (109 ms). Now 3 mma per key tile from the rows' 16 coefficients and `rel_proj` as f16
    (`rel16`, cached per layer), each row reading its distance columns through a warp-private
    scratch. `PrefillAttnParams::rel_factors`, `prefill_attn_inline_rel`. Top-1 agreement with the
    f32 scalar attention: 84.03% for both the old table kernels and this one.
  - *Score warp + output warp per 16 query rows* (113 registers instead of 165, 16 warps per SM),
    longest blocks first, and *key tiles pre-decoded in fragment order* (`smalltide_kv_tiles_frag`,
    520 units of 16 bytes per tile and head: K and V as f16 plus scales; a lane reads one unit per
    chunk, a block copies a tile with one cp.async per thread; `attn_tile_bytes_per_key`).
    Attention 351 -> ~230 ms on a 20K prompt, more at long contexts.
  - *Equal prefill chunks* (rounded up to 256 rows) and `SMALLTIDE_PREFILL_CHUNK=6144` in the
    profile: 5019 tokens as one chunk 13.1K tok/s against 12.4K as 4096 + 923.
  What changed, decode: attention splits of 2 key tiles instead of 8 (`SMALLTIDE_ATTN_SPLIT_TILES`,
  verify step 13.74 -> 12.77 ms), the few-row projection kernel takes BF16 activations by cp.async
  with one conversion launch per projection launch (13.69 -> 13.56 ms), mix kernel with one
  reduction round (neutral).
  Measured facts worth keeping: an mma costs ~1.7 ns of SM time (7 ns per sub-partition, 13 ns
  latency per chain), a shared load ~0.45 ns, exp2 ~0.65 ns, simple ops 0.15-0.2 ns; the GPU runs
  decode in P1 at 2287 MHz and ~206 W; a verify step at width 4 is ~13 ms = dense projections
  ~4.5 + MoE ~3.5 + attention ~1.5 + a dozen small kernels ~3.5, against a memory floor of ~4.6 ms
  (2.7 GB of BF16 dense + ~3.7 GB of experts per step); cost is ~9.1 ms + 0.9 ms per row.
  `SMALLTIDE_GRAPH_KTIMING=1` times each kernel inside the replayed graph (event nodes, ~4.5 us
  bias each); `SMALLTIDE_PREFILL_WARMUP=N` warms a profiled prefill.
  Tried and not kept: 256 x 256 and larger GEMM tiles (register file), 24 / 32-warp GEMM blocks,
  spreading an accumulator's two mma apart, a graph side branch prefetching the next layer's
  projection weights (`SMALLTIDE_PREFETCH=1`, opt-in: 13.3 / 15.3 ms against 12.8 / 13.6), native
  NVFP4 MoE for verify rows (+1.1 ms), unsplit verify attention (+3.3 ms), unconditional history
  loads in the mix kernel. Duplicating a kernel's launches (`SMALLTIDE_DUP`) overstates small
  kernels; use the graph timing or a standalone harness.
  Next for decode, each a few percent: router logits + top-8 + grouping as two kernels (~47 us per
  layer now), the mix kernel on fewer warps with 4-element loads, more than 16 attention splits
  (bigger partial buffers), pipelined weight loads in the few-row projection kernel.
  Checks at this state: workspace unit tests pass; `tools/test_prefix_cache.py` (exact rescue,
  `SMALLTIDE_SPEC=0`) 5/5 identical; greedy output of a 5K-token prompt identical for chunk
  6144 / 1024 / 64.
* **Goal in progress, first stretch (2026-11-28, same card): exact BF16 dense (`SMALLTIDE_DENSE_FMT=bf16`, now the
  profile's setting) and single-stream speed past a competitor's published 300 W figures (prefill
  ~13K tok/s at 16K, decode ~230 tok/s prose; theirs use FP8 dense). Not there yet.**
  Where BF16 stands (profile, greedy unless noted; later state of the same day): prefill 20K tok
  **10,352 tok/s** (BF16 started at 8,324), 5K 8,194, 9.9K 9,649, 38K 9,588, 77K 8,378, 153K
  6,631; decode prose **145 tok/s** / code **191 tok/s** (temp 0.7: 138 / 148; the drafts accepted
  per step vary run to run), verify step 36.7 -> **12.9 ms** at width 4 (BF16 decode started at
  60-78 tok/s); aggregate at 1 / 2 / 4 / 8 streams **163 / 205 / 259 / 327 tok/s** (started at
  150 / 173 / 193 / 217).
  - **Since the first write-up of this entry:** (a) 9..64 rows (several streams in one pass) had
    fallen onto the old BF16 kernels: `gemv_multi_bf16_hstream` streams the weights per warp and
    stages the rows' BF16 activations 8 spans at a time. An 8-stream pass (32 rows, 39 ms) is
    expert MoE ~15 ms (near the memory floor: nearly every expert of a layer is read), dense
    ~7-12 ms, attention ~4 ms. A 64 x 4608 loop-controller matrix cannot go below ~40 us there
    without splitting K across SMs (each warp has to read all the activations; an SM reads
    8.7 GB/s), which would change the sums. (b) The draft-width planner assumed 2.3 ms per extra
    row and a 10..30 ms base (16 GB card numbers): `spec_cost.rs` fits base and per-draft cost
    to the measured passes; a shared pass caps each stream at `SMALLTIDE_BATCH_SPEC_WIDTH` (4;
    widths 2 / 3 / 4 / 5 / 6 / 8 gave 272 / 311 / 328 / 315 / 319 / 277 tok/s at 8 streams).
    (c) Auto graphs key a run on its kernel sequence only; grids and block sizes are node
    parameters. (d) f16 expert kernels for rows load a 512-input block's weights before decoding
    the first sub-block (13.5 -> 12.9 ms; keeping a block in flight ahead was slower).
    (e) `gemm_f32_rows_wide` (4 outputs per warp for chunked prefill: 105 -> 68 ms),
    `gemm_f32_rows_few` / `gemv_multi_f32_few` (activations in shared memory).
    Tried and not kept: several attention key tiles per barrier (2: 10.1K, 4: 9.8K against
    10.3K tok/s), the fused mix kernel for prefill (`SMALLTIDE_PREFILL_FUSE_MIX=1`, 10.0K), the
    native expert kernel for rows, a 64 x 64 staged GEMM tile for small batches.
  - **Measured facts about this card that drive every kernel here** (standalone tests, see the
    kernels' headers):
    1. DRAM reads: a warp load whose lanes read <= 8 separate runs of >= 64 contiguous bytes gets
       ~1.6 TB/s; 16+ runs (one 16-byte load per lane from 16 or 32 rows) gets ~0.5 TB/s. An SM
       pulls about 8.7 GB/s, so a streaming kernel needs a block on every SM (188).
    2. Loads do not block the warp until their value is used: issuing the next N loads first
       hides a cold round trip (cold dense weights: 2 loads ahead 0.49, 8 ahead 1.04, 18 ahead
       1.13 TB/s). A loop that loads and uses one chunk at a time pays a round trip per chunk.
    3. Small kernels: 4-6 us each launched one by one (the launch call), 0.9 us replayed from a
       CUDA graph, 0.2 us to update a node's arguments. Kernel variety, block shapes and shared
       memory make no difference. A verify step has ~1,000 launches.
    4. Tensor cores: every mma kind ~108 G mma/s (f16/bf16 k16 = 440, FP8 k32 = 890, NVFP4 k64 =
       1,780 TFLOPS peak). Nothing here is bound by that; everything is bound by bytes moved.
  - **Auto graphs** (`backend.rs`, "Auto graphs"; `SMALLTIDE_CUDA_GRAPH=0` off): launches are
    collected per stream and issued when anything else touches the stream; a run whose shape was
    seen before replays a cached graph after updating changed arguments (argument sizes are
    looked up by pointer from `arg()`). ~290 kernels per replay, launch CPU time ~0. It removed
    the launch cost but the step stayed GPU-bound (the kernels' own memory round trips).
  - **BF16 dense, few rows** (`kernels/stream_ops.cuh`): `gemv_multi_bf16_xstream` (activations
    rounded to BF16 into dynamic shared memory once per block, 8 weight rows x 64 contiguous
    bytes per load, 18 loads in flight, two mma per load with permuted slots; block size chosen
    so the grid covers every SM): q,k,v,r,gate 5-segment launch 19 us, at the memory floor.
    `gemm_f32_rows_few` / `gemv_multi_f32_few`: same sums as the f32 kernels, activations in
    shared memory, weight chunks 18 ahead.
  - **BF16 dense, prefill** (`kernels/gemm_staged_ops.cuh`): staged 256 x 128 tiles with the
    xstream's mma slots, so a row gets the same sums in a 4-row or a 4096-row chunk
    (`test_prefix_cache.py`, exact, `SMALLTIDE_SPEC=0`: 5/5 identical with BF16). 919 -> 467 ms on
    the 20K prompt. It is bound by operand traffic (2.6 GB per 4096-row layer pass).
  - **Native MoE core v2** (`native_moe_ops.cuh`): stages two steps at a time (64 contiguous bytes
    per row per copy) and weight scales 16 steps at a time: w13 0.90 -> 0.78 ms per 4096-row pass.
    Decode / verify rows can use it (`SMALLTIDE_MOE_NATIVE_ROWS=1`) but it is slower there
    (14.2 vs 13.5 ms): the f16 row kernels stay the default, so generated tokens still see
    full-precision expert inputs and prompt tokens NVFP4 ones.
  - **Verify step now (ablation at width 4, 13.5 ms):** BF16 dense ~4.3 ms (3.5 GB per step:
    2.6 GB projections at 1.1 TB/s, lm_head 0.6 ms, loop controllers ~1 ms), expert MoE ~4.1 ms
    (~930 experts x 4.5 MB at ~1 TB/s), attention ~1.3 ms, verify mixes ~1 ms, the rest ~3 ms.
    Memory floor for the step at 1.6 TB/s: ~5 ms. Dev switches that gave these numbers:
    `SMALLTIDE_SKIP=kernel,..` (drop kernels: true cost when results do not matter),
    `SMALLTIDE_DUP=kernel,..` (launch twice: cost of a pure kernel with warm caches),
    `SMALLTIDE_SPEC_WIDTH=4` (fixed width, comparable steps), `[CUDA graphs]` line in `run`.
    KTIMING numbers for small kernels are the CPU's launch gap, not GPU time.
  - **Next:** decode: loop-controller `down` matrices (64 x 4608, a serial chain: split K across
    warps), a few-row NVFP4 expert kernel with contiguous weight loads, the dense stream at
    4 rows x 128 bytes per load, fewer / fused verify mixes, drafter acceptance (1.1-1.6 drafts
    per step). Prefill: MXFP8 layers native, the f32 router / sink / tap GEMMs (105 ms: 54 passes
    over the activations), attention K / V bytes at long context, `attn_res_mix_rows` (110 ms).
    Aggregate (multi-stream) throughput has not been measured on this card yet.
* **CUDA prefill on the RTX PRO 6000 Blackwell (2026-11-28; Max-Q, 300 W, 96 GB, sm_120a, WDDM,
  CUDA 13.5):** prefill of a 20K-token prompt 4,985 -> **9,716 tok/s**; 9.9K tok 9,468, 38K 9,323,
  77K 8,420, 153K 6,547 tok/s (`.env.rtx-pro-6000.example`, `run --prompt-file`, greedy, DFlash 2).
  What changed, in the order of what it bought:
  - **Profile for a 96 GB card** (`.env.rtx-pro-6000.example`): `SMALLTIDE_PREFILL_CHUNK=4096`
    (limit raised to 8192 on CUDA; HIP stays at 1024), V tiles for global layers too
    (`SMALLTIDE_ATTN_VTILES=all`, cap `SMALLTIDE_ATTN_VTILES_MAX`), the whole KV pool allocated at
    start. The 16 GB profile's elastic KV cost 5.3 s per growth step on a 77K prompt and evicted
    experts. 20K prompt: chunk 1024 -> 5.1K, 2048 -> 6.1K, 4096 -> 6.7K tok/s.
  - **Native NVFP4 MoE** (`kernels/native_moe_ops.cuh`, `CudaBackend::moe_grouped_nvf4`,
    `SMALLTIDE_MOE_NATIVE=0` to turn off): `mma.sync ... m16n8k64 kind::mxf4nvf4 block_scale
    scale_vec::4X` multiplies packed FP4 weights by NVFP4-quantized activations. Measured on the
    card (operands in registers): every mma kind runs ~108 G mma/s, so f16 k16 = 440, FP8 k32 =
    890, NVFP4 k64 = 1,780 TFLOPS peak. The checkpoint's `hf_quant_config.json` asks for these
    activations (`required_activation_quantization`: nvfp4_e2m1, block 16, E4M3 scales, per-token
    amax, four-over-six by MAE; MXFP8 layers: mxfp8_e4m3, block 32) and the engine had ignored it.
    The quantizer (`smalltide_nvfp4_quant_rows`) is written from the public NVFP4 definition
    (outer scale amax / 2688 as the weights' `outer_scale_denominator`), not from a reference
    implementation. MoE per 4096-row layer pass 4.7 -> 1.7 ms. Top-1 agreement with the
    f16-activation prefill, teacher-forced, 768 positions: 95.8% single steps (same config: 100%),
    94.7% verify passes (same config: 97.3%). MXFP8 layers (20-23) still use the f16 kernels.
  - **Staged attention** (`kernels/attn_staged_ops.cuh`, `SMALLTIDE_ATTN_STAGED=0` to turn off):
    128 query rows share each key / value tile, staged in shared memory with cp.async, and the
    relative-bias values are loaded one tile ahead. The second part is what paid: attention
    559 -> 356 ms on the 20K prompt. `smalltide_rel_table_f32` restructured (154 -> 85 ms).
  - Kernel lessons from this card: (1) a load inside the hot loop from a buffer too big for the
    cache stalls the warp for a DRAM round trip (~1.5 us); issue it a step ahead or stage it.
    (2) DRAM reads top out near 0.7 TB/s, L2-resident traffic near 2 TB/s: the native MoE and the
    global attention at long context are bound by bytes moved, not by tensor-core rate.
    (3) E4M3 scale code 0x7F is NaN to the block-scale mma. (4) More prefetch depth or
    software-prefetching the dense FP8 GEMM did not help (it already hides latency with many
    small warps).
  - **Checks:** workspace unit tests 65/65; `tools/test_prefix_cache.py` (exact rescue,
    `SMALLTIDE_SPEC=0`): 5/5 warm == cold with the new kernels; with the new kernels off the
    ported f16 CUDA kernels fail 1 of 5 (q3), and with `SMALLTIDE_SPEC=1` the test fails either
    way (verify passes and single steps do not round the same, and the drafter state differs
    between a warm and a cold request). Neither is fixed.
  - **Next (prefill):** dense FP8 GEMMs in a staged kernel (now the largest part, ~555 of
    1,900 ms on the 20K prompt), MXFP8 layers on `kind::mxf8f6f4`, f16 `mid` / `tmp` for the MoE,
    fewer K / V bytes per query row for global attention past 64K. **Decode is untouched** (the
    rows path still uses f32 activations; the 1-token prefill fast path therefore reads the last
    prompt token with different expert-input precision than a cold prefill).
* **Active Phase (2026-11-21, end of review follow-up session):** R1-R4c done (Tide race fixes +
  transformers reference harness, prefix cache, exact tokenizer, tool calls, batched prefill,
  decode profiling/fixes, host-mapped MXFP8 pool). Decode **~27 tok/s exact** (37 ms/tok), prefill
  **~168 tok/s** on long prompts. See "Session 2026-11-21" below and the benchmark table.
* **Read first - VRAM residency:** on this desktop the process only gets ~7.6 GiB of *resident*
  VRAM (DXGI AvailableForReservation; other apps hold ~5 GiB). Device allocations beyond that are
  silently system memory read over PCIe (~28 GB/s) although hipMemGetInfo counts them as VRAM.
  Earlier "100% VRAM-resident" figures (e.g. coda/prelude experts) were mostly this zero-copy
  tier. `smalltide-cli vram-probe` and `tools/dxgi_budget.py` measure it; run/serve warn.
* **Decode time budget now (GPU, per token):** prelude/coda/MXFP8 experts over PCIe ~20 ms
  (hardware floor until more VRAM is resident), loop-core MoE ~6 ms, everything else ~11 ms.
  CPU launch cost is only ~1.5 ms/token and an injected no-op costs ~1.7 us of GPU time, so
  hipGraph / device-side pos would save at most ~3 ms here; they were deliberately not done yet.
* **Date:** 2026-11-21
* **Reference Repos & Model Weights On Disk:**
  * **Inkling-2-Mini (`models/Inkling-2-Mini/`):** **100% DOWNLOADED & PACKED** (`model-00001-of-00001.safetensors` = `18.18 GiB`; **`experts.stide` = all 3,072 experts 4 KB-aligned packed in 19.03s**; `mtp.safetensors` = `635.8 MB` `dspark`; `tokenizer.json`; `config.json`; `hf_quant_config.json`; `chat_template.jinja`).
  * **TideLM Reference:** Cloned to `c:\Users\raspb\git\tideLM`.
  * **Inkling-2-Mini Math & Tensor Layout Verified (Bit-Exact against `llama.cpp` `inkling2.cpp`, `inkling2-loop.cpp`, `conversion/inkling2.py`):**
    - `w13_weight` on disk is **interleaved** (`row 2*r = gate[r]`, `row 2*r+1 = up[r]`).
    - Global `k_sconv.static_w` / `v_sconv.static_w` (`[4, 1024]`) are flipped & transposed to `[1024, 4]` on load in `dense_loader.rs`; `rel_logits_proj.proj` (`[16, 1024]`) is transposed to `[1024, 16]` on load.
    - `middle_cycle_cross_pass_queries` + `middle_cycle_cross_pass_kv_queries` are packed per core layer into `[4, 2304] = [q[2i], kv[2i], kv[2i+1], q[2i+1]]` (`[Q, K, V, FFN]`).
    - No RoPE: positions via `wr_du` + `rel_logits_proj` + per-query `attn_sink_proj`, plus global `tau = 1 + 0.1*ln(max(1, (pos+1)/8192))` on Q & R.
    - Exact **SiTU** MoE activation (`4.0*tanh(g/4.0)*sigmoid(g) * 25.0*tanh(u/25.0)`), **Sigmoid + bias-aided Top-8** router (`route_scale = 8.0`), residual `convolve` (`1/sqrt(5)` static, `1/3` dynamic), `q/rel_l2_clip` (per-channel `[n_heads, head_dim]` scale applied BEFORE L2 norm + `1e-6`), parameter-free Value RMSNorm, multi-query `attn_res` (`1/sqrt(2304)` scaled), and rank-64 Loop Core `control` (`(1-tanh(forget))*cur + tanh(gain)*msg`).
* **Completed:**
  - [x] **Step 3 — Live 48-Layer Inkling-2-Mini Engine (`crates/smalltide-model-inkling2/src/engine.rs`):**
    - 100% backend-agnostic `Inkling2Engine<B: ComputeBackend>` (zero HIP types outside `smalltide-backend-hip`).
    - Coherent, verified English + Inkling-2-Mini `<|content_thinking|>` / `<|content_text|>` generation on RX 9070 XT!
    - Zero-sync routing fast path for 100%-VRAM-resident layers (all 20 NVFP4 layers `0..19` = 44/48 logical layers on RX 9070 XT!).
    - Tunable Rescue Knob (`--rescue-mode disabled|threshold|exact`, `--rescue-threshold <0..1>` evaluated on normalized routing share `[0..1]`, default `Threshold(0.25)`).
  - [x] **Step 4b — OpenAI-Compatible HTTP/1.1 + SSE Server (`crates/smalltide-cli/src/server.rs`):**
    - `smalltide-cli serve --port 8000` serving model **`inkling-2-mini`**:
      - `GET  /v1/models` (`inkling-2-mini`)
      - `POST /v1/completions` (streaming SSE + non-streaming)
      - `POST /v1/chat/completions` (streaming SSE + non-streaming, exact `chat_template.jinja`, `reasoning_effort`, splits `<|content_thinking|>` -> `reasoning_content` & `<|content_text|>` -> `content`)
      - `GET  /v1/tide/stats` (live hit rates, Stage 1/2 counters, VRAM, tok/s)
      - `POST /v1/tide/config` (runtime rescue knob tuning without reloading weights!)
      - Exact multi-turn KV/sconv prefix reuse when follow-up requests extend the cached sequence.
  - [x] **Step 1 & Step 2 (`smalltide-io`, `smalltide-tide`, `smalltide-backend-hip`):**
    - `BpeTokenizer` (`200,058` tokens, `0.26s` load, exact round-trip).
    - `Inkling2DenseHost` -> `Inkling2DenseGpu`: all 24 layers + loop controllers + FP8 `lm_head` = **`1.10 GiB` VRAM** (`embed` in RAM = `883 MiB`).
    - Full TideLM 2-stage adaptive loader (`TideCache`, `TideScheduler`, `Stage2IoWorker`, `TidePriors`, `TideExecutor`, `PagedKvManager`, `ContinuousBatchScheduler`).
    - Complete `gfx1201` `.hsaco` kernel library (`core_ops.hip`, `moe_ops.hip`, `attn_ops.hip`, `inkling2_ops.hip`, `batched_ops.hip`) loaded dynamically via `C:\Windows\System32\amdhip64_7.dll`.
* **See `REVIEW_2026-11-21.md` for reference-checked findings, Tide runtime bugs and the fix plan.**

### Session 2026-11-21 (Claude, local RX 9070 XT) — review follow-up
* **R1 — Tide runtime fixes (review bugs 1–6) + transformers reference harness: DONE**
  - Bug 1 (async race): GPU slot table is now written only on the compute stream (dedicated pinned
    upload ring); copy stream waits on a compute fence before overwriting any slot; new experts stay
    `vram_pending` (unpublished, never a CPU hit) until their DMA event completes (`poll_pending` at
    token start) or the compute stream GPU-waits on it (sync rescue / `wait_pending`).
  - Bug 2: current top-k is `protected` from eviction during `plan_layer_dispatch`.
  - Bug 3: `promote_to_vram(.., allow_disk_direct)`; periodic rebalance + Mode 3 queue async Disk->RAM
    instead of blocking NVMe reads.
  - Bug 4: RAM slabs are tagged with their owning `ExpertId`; mismatch -> blocking re-read + counter
    `stage1_ram_fallback_reads` (never stale bytes).
  - Bug 5: router writes into a per-logical-layer routing log; one async D2H per token feeds heat /
    prefill scores for fully-resident layers too.
  - Bug 6: one 64 B D2H per partial layer (ids+weights), one 512 B D2H for argmax.
  - New unit tests: `test_sync_rescue_never_evicts_current_topk`, `test_pending_promotion_is_not_published`,
    `test_async_paths_never_block_on_disk`.
  - **Reference harness** `tools/inkling2_loop_ref.py`: runs the engine's dumped tokens
    (`SMALLTIDE_DUMP_DIR=...`) through transformers PR #51050's own `Inkling2LoopTextModel`
    (head 430050f, fp32 eager, real checkpoint, experts lazily dequantized by the PR's
    `Inkling2LoopDequantizeExperts`) and compares all 48 logical layer outputs + logits.
    Flags: `--emulate-fp8-dense`, `--emulate-fp8-kv`, `--force-engine-routes` (uses the engine's
    expert choice incl. skipped-expert mask, isolating arithmetic from near-tie router flips).
    Setup: `python -m venv refenv; pip install torch --index-url https://download.pytorch.org/whl/cpu;
    pip install safetensors numpy "transformers @ https://github.com/huggingface/transformers/archive/430050f6f71195b76004b5d61bbb446ec0508fb3.zip"`.
* **R2b — Tokenizer now matches HF `tokenizers` exactly: DONE** (found while porting the chat template)
  - Old pre-tokenizer split only on spaces/newlines and ignored `ignore_merges`: digits, whitespace
    runs and code tokenized non-canonically (Rust source: 28,457 vs 15,538 reference tokens).
  - New: hand-implemented o200k `Split` regex (same alternation/backtracking semantics) over a
    generated Unicode general-category table (`tools/gen_unicode_cats.py` -> `unicode_cats.rs`),
    id-based BPE merges, `ignore_merges`, `Utf8Stream` incremental decoding for streaming.
  - `tools/test_tokenizer.py` (HF tokenizers 0.23.3): 20/20 adversarial cases + 59 repo files
    (268K tokens) identical.
* **Config moved to `.env`** (`crates/smalltide-cli/src/settings.rs`, `.env.example`): model dir,
  context, pool sizes, MXFP8 host pool, RAM tier, rescue policy, prefill mode, host/port and the
  diagnostic toggles. Process env overrides `.env`; invalid values exit with a message; old
  config flags are rejected with the variable to set. `run`/`serve` share one engine builder.
* **R4c — Host-mapped MXFP8 pool: every expert resident, exact routing, sync-free decode: DONE**
  - `--mxfp8-host auto|on|off` (auto: on when the device pool cannot hold all 512 MXFP8
    experts). The MXFP8 pool is pinned, device-mapped host memory (`alloc_host_mapped`,
    kernels read it at 26.6 GB/s - the same as the driver's silently spilled "VRAM" at
    28.6 GB/s), filled by CPU copies. All 3072 experts now have a slot: VRAM hit 100%,
    0 sync rescues, 0 skipped experts (exact even in threshold mode), no per-layer host
    syncs (2 syncs/token: routing log + argmax).
  - Decode 27 tok/s exact (previous exact config 23.8 tok/s); long-prompt prefill 1668 tok
    121 -> 168 tok/s (no scratch-wave staging). Reference: identical per-layer errors,
    argmax 6/6, 0 skipped; prefix E2E 5/5 identical (default server mode), tool E2E 16/16.
* **R4b — Decode profiling + fixes; VRAM residency finding** (decode 41.3 -> ~37 ms/tok default config)
  - **Finding (dominant):** on this desktop the process gets only ~7.6 GiB of *resident* VRAM
    (DXGI `AvailableForReservation`; other apps hold ~5 GiB). The driver silently backs every
    device allocation beyond that with system memory, which the GPU then reads over PCIe at
    ~28.6 GB/s, while `hipMemGetInfo` still reports it as VRAM. `smalltide-cli vram-probe`
    (512 MiB chunks: 290 GB/s for the first ~4-7 GiB, then 28.6 GB/s) and
    `tools/dxgi_budget.py` show it; `run`/`serve` now print a `[VRAM residency]` warning.
    With the default auto-sized pools, loop-core experts (slots 0..1535) are resident and
    prelude/coda/MXFP8 experts are effectively a zero-copy host tier: per-layer MoE 0.18 ms
    (loop core) vs 1.3 ms (NVFP4 outer) / 2.2 ms (MXFP8) -> ~16 ms/token of PCIe reads.
    That layout is still the best exact-quality one here (fast-only pools: exact 9.3 tok/s,
    threshold 32 tok/s at 59.6% hit rate vs over-committed exact 23.8 tok/s).
  - Router: single-workgroup kernel (one thread per expert, serial top-8; ~430 us) replaced by
    multi-workgroup f32 logits GEMV + block-parallel top-8 (shared with prefill): -8 ms/tok.
  - FP8 decode via gfx12 `v_cvt_f32_fp8` / `v_cvt_pk_f32_fp8`; FP4 E2M1 via a packed-register
    LUT (an indexed local array compiled to per-lane memory loads): -2.3 ms/tok.
  - Decode MoE v2 (`moe_w13_decode` / `moe_w2_decode` / `moe_post_decode`): 16 B loads, 8
    experts in parallel, renorm + post-MLP sconv + residual fused (-48 launches/token).
  - Engine buffers (activations, KV, prefill scratch) allocated before the expert pools;
    post-decode Tide CPU work deferred to overlap the next token's prelude; routing log read
    back synchronously when the stream is idle (an async D2H + event completed ~30 ms late).
  - Profiling: `SMALLTIDE_SEGTIME=1` coarse GPU timeline segments (reliable),
    `SMALLTIDE_KTIMING=1` per-kernel events (WDDM inflates each by ~40 us), `[Host/tok]` line,
    `SMALLTIDE_BENCH_MOE=1` per-pool-region MoE timing. Kernel *ablation* was misleading
    (skipping kernels changes routing/data and hides latency); use segment timing.
* **R4a — Rows-batched chunked prefill: DONE** (`crates/smalltide-model-inkling2/src/prefill.rs`,
  `kernels/prefill_ops.hip`)
  - Chunks of <= 128 tokens: FP8 rows GEMMs (BM=8), rows attn-res mix / clips (+tau) / sconv scan /
    KV store, multi-row causal attention over the FP8 KV cache (rel bias + sinks), rows router
    top-8, expert-grouped MoE (host-planned pair lists, w13+SiTU / w2 / fixed-order reduce).
    Missing experts are staged into the Scratch Rescue slots in waves: prefill is always exact.
  - Local KV rings grew to window + chunk = 1152 slots (decode attention takes `window`).
  - Verified: reference harness 25 pos (forced routes) layer err 1.7e-3 -> 1.2e-2, argmax 6/6;
    1668-token prompt batched vs token prefill: layers 0-2 <= 1.5e-4 at every position (window,
    ring and chunk boundaries), global layer 5 past 1024 median 6.9e-4; remaining divergence is
    router near-tie flips (first flip at 1.4e-4 upstream diff). Server + prefix cache use it
    (prefix E2E 5/5 identical, tool-call E2E 16/16).
  - `[Host/tok]` decode line: launches, CPU launch time, sync-blocked time (`SMALLTIDE_KTIMING=1`
    adds per-kernel event timing; event overhead on WDDM inflates small kernels ~40 us).
* **R3 — OpenAI tool calling: DONE**
  - `crates/smalltide-cli/src/chat_format.rs`: byte-exact port of `chat_template.jinja`
    (tool_declare with recursively sorted specs, assistant `tool_calls` as
    `<|message_model|>NAME<|content_invoke_tool_json|>{"name":..,"args":{..}}<|end_message|>`,
    tool-role headers incl. `tool_call_id` lookup, one block per content part, effort default
    **0.9** when unspecified, template refusals -> HTTP 400). Order-preserving JSON with Python
    `json.dumps` output (float repr, escapes, separators, sort_keys). String `arguments` from
    OpenAI clients are parsed first ("canonicalize upstream").
  - `AnswerParser`: streams reasoning/content, parses tool-call bodies; `StopMatcher` holds back
    partial stop strings; incremental UTF-8 (fixes `Bras�lia`).
  - Server: `tools`, `tool_choice` (`auto`/`required`=auto, `none`, named function forced by
    ending the prompt with `<|message_model|>NAME<|content_invoke_tool_json|>`),
    `parallel_tool_calls:false`, `tool_calls` in non-streaming + streaming deltas,
    `finish_reason:"tool_calls"`. `SMALLTIDE_PREFIX_DEBUG=1` logs prefix-cache decisions.
  - `tools/test_chat_template.py`: **27/27** cases byte-identical to transformers'
    `apply_chat_template` environment (incl. refusals). `tools/test_tool_calls.py` (real model,
    threshold mode): **16/16** pass — auto call, tool-result turn (prefix cache extends the
    re-templated history fully: 305/343 cached), streaming call, forced call, none, utf-8.
* **R2 — Server prompt prefix cache: DONE**
  - `Inkling2Engine::{snapshot_state, restore_state}`: rewindable state = 40 local KV rings + scales
    and all 48x4 short-conv histories (86 MiB), copied stream-ordered to pinned host RAM. Global KV
    is append-only and needs no snapshot.
  - `crates/smalltide-cli/src/prefix_cache.rs` (unit-tested planner): Extend live sequence /
    Restore latest snapshot <= LCP / Reset. Snapshots at the first `<|message_user|>` (shared system
    + tool prefix) and at every prompt end; LRU of 4. Always re-processes >= 1 prompt token.
  - Usage reports `prompt_tokens_details.cached_tokens`; `/v1/tide/stats` -> `prefix_cache`.
  - E2E `tools/test_prefix_cache.py` (server `--rescue-mode exact`): boundary restore, prompt-end
    restore (client drops reasoning) and identical-repeat rewind all produce byte-identical
    reasoning+content vs cold runs.
* **Next Actionable Steps (ordered by expected decode gain on this machine):**
  - [ ] **More resident VRAM** (environment): close other GPU-heavy apps (Edge, ChatGPT, Discord,
    VS Code, ... held ~5 GiB) and re-check `vram-probe` / the `[VRAM residency]` line. If the
    resident budget covers the NVFP4 pool, prelude/coda MoE drops from ~1.3 to ~0.2 ms/layer
    (~10 ms/token). Optionally make Tide residency-aware (fast vs zero-copy slots; promote hot
    outer experts into fast slots, demote cold loop-core ones).
  - [ ] **`dspark` speculative decoding** (`mtp.safetensors`): verifying k drafted tokens reuses
    the rows-batched prefill path (weights + PCIe-backed experts read once for k tokens) - the
    only lever that amortizes the ~20 ms/token PCIe expert floor. Expected 2-3x.
  - [ ] **Kernel fusion of the ~11 ms non-MoE part**: multi-segment FP8 GEMV (q,k,v,r,gate +
    f32 sinks/dyn taps in one launch; controller down/gain/forget), fused post-projection
    (sconv+clip+vnorm+tau+kv store), rel-bias inside attention, gate inside the attention
    reduce, fused post-attention (sconv+residual+mix+norm).
  - [ ] **WMMA FP8 prefill GEMMs / grouped MoE** (prefill is compute-bound at ~168 tok/s).
  - [ ] hipGraph + device-side pos: decode is now sync-free (2 syncs/token) so a static graph is
    possible, but measured upside is <= ~3 ms/token on WDDM.
  - [ ] **Step 5 (Multi-sequence continuous batching in server)** - unchanged.
---

## Locked Architecture Invariants
1. **Swappable Backend Trait:** ZERO ROCm/HIP types, pointers, or DLL calls outside `crates/smalltide-backend-hip`. All engine/tide/server code depends solely on `smalltide_core::ComputeBackend`.
2. **Precision Policy:** Native experts (`NVFP4` layers `0..19`, `MXFP8` layers `20..23`) + **FP8 E4M3FN** dense layers & `lm_head` (`--fp8-dense` default ON) + **FP8 KV Cache** (default up to 256K).
3. **API Contract:** OpenAI Completion & Chat Completion API on **port `8000`**, served model name **`inkling-2-mini`**.
4. **Rescue Tuning Policy:** Start with minimal Stage 1 RAM→VRAM sync rescue (`Threshold(0.25)`), tunable via `.env` (`SMALLTIDE_RESCUE_MODE`, `SMALLTIDE_RESCUE_THRESHOLD`) or live HTTP (`POST /v1/tide/config`).

---

## Verified Host Environment & Build Commands (Windows)
* **GPU:** `AMD Radeon RX 9070 XT` (`gfx1201`, RDNA 4, `15.77 GiB free / 15.92 GiB total`, 640 GB/s peak)
* **HIP Runtime:** `C:\Windows\System32\amdhip64_7.dll` (`70051384`)
* **HIP Compiler:** `C:\Program Files\AMD\ROCm\7.2\bin\hipcc.exe` (`HIP 7.2.60201`, `clang 21.0.0git`)
* **Rust:** `rustc 1.100.0`, `cargo 1.100.0` (`C:\Users\raspb\.cargo\bin\cargo.exe`)
* **Working Commands:**
  ```powershell
  # Build & unit-test entire workspace (offline)
  C:\Users\raspb\.cargo\bin\cargo.exe test --offline --release --workspace
  C:\Users\raspb\.cargo\bin\cargo.exe build --offline --release -p smalltide-cli

  # Configuration lives in .env (copy .env.example); only per-request inputs are flags
  .\target\release\smalltide-cli.exe run -p "Your prompt" -n 128 --temp 0

  # OpenAI API server (host/port/rescue/pools from .env; model: inkling-2-mini)
  .\target\release\smalltide-cli.exe serve
  .\target\release\smalltide-cli.exe vram-probe   # resident vs system-memory-backed VRAM

  # Benchmarks & diagnostics
  .\target\release\smalltide-cli.exe probe
  .\target\release\smalltide-cli.exe bench-gpu
  .\target\release\smalltide-cli.exe bench-nvme
  .\target\release\smalltide-cli.exe load-test models\Inkling-2-Mini
  ```

---

## Benchmark & Verification Log

| Benchmark / Check | Measured Result | Parity / Notes |
| :--- | :--- | :--- |
| **R1 baseline (before fixes)**, `run -p "What is the capital of France?" -n 64 --temp 0` | Prefill 20.5 tok/s, decode **21.99 tok/s** | Coherent ("Paris."), 22 sync rescues, 254 skipped |
| **R1 after Tide fixes**, same command | Prefill 22.4 tok/s, decode **23.76 tok/s** | Byte-identical output, 22 sync, 250 skipped |
| **Reference check, exact rescue, 25 pos** (fp8 dense+KV emulated, engine routes) | layer rel-err 1.7e-3 (L0) -> 1.4e-2 (L47), cos >= 0.9986, argmax **6/6**, KL <= 4e-5 | Smooth growth, no jump at loop-pass/coda boundaries |
| Reference check, no emulation, free routing | argmax **6/6**, KL <= 3e-3 | Per-layer 1-7% (FP8 KV/weights + router near-tie flips) |
| **R2 prefix cache E2E** (5 chat turns, 60-98 tok prompts, greedy, exact) | cached 50/60, 60/79, 79/98 tok; warm 3.0-4.8 s vs cold 5.1-7.4 s | 5/5 byte-identical to cold; snapshot 86 MiB pinned |
| **R4a prefill 1668 tok** (exact) | batched **120.9 tok/s** (13.8 s) vs token **12.2 tok/s** (137.3 s) | 9.9x; 20-tok prompt 52.6 vs 22.4 tok/s |
| Decode host profile (64 tok) | 41.3 ms/tok: 2051 launches (1.36 ms CPU), 5 syncs **35.9 ms blocked** | GPU-bound: kernel count/shape, not CPU launch cost |
| **R4b decode** (default auto pools, threshold 0.25, 56-64 tok) | **26.5-27.1 tok/s** (~37 ms/tok, was 41.3) | GPU segments: MoE outer 16.0 ms (PCIe-backed experts), loop MoE 6.4, router 3.6, out/mix 3.4, pre-attn 2.0, proj 1.6, lm_head 1.5, attn 1.2 |
| **R4c decode** (default: auto pools + host-mapped MXFP8, threshold policy but nothing skipped) | **26.9-27.4 tok/s exact** (37 ms/tok), 0 rescues/skips, 2 syncs/tok | prefill 1668 tok **167.6 tok/s** |
| **Speed profile** (`SMALLTIDE_POOL_BUDGET=resident`, `MXFP8_HOST=off`, `RESCUE_MODE=disabled`; 128 tok) | 68 -> **72 tok/s** (13.8 ms/tok) at 64.8% expert hit rate, 2 syncs/tok | perm-LUT FP4 decode halves MoE (8 experts in-stream 150 -> 83 us); FP8 GEMV 2 loads in flight: lm_head 399 -> 619 GB/s |
| HIP graph replay of one decode token (speed profile) | eager 14.95 ms vs graph 14.22 ms (-5%) | per-kernel cost is GPU drain/refill between dependent kernels, not launch: fusion is the lever |
| **Speed profile, Radeon 26.10.44** (resident budget now = dedicated VRAM - other processes' resident bytes; margin 768 MiB) | **76-85 tok/s at 91.8% expert hit rate** (prelude 99%, loop core 100%, coda 35%) vs 82 tok/s at 64.9% on 26.6.2 | driver 26.6.2 capped adapter-wide residency at ~10.4 of 15.8 GiB (KMD segment bug, ROCm/TheRock#7221); 26.10.44 keeps ~12 GiB resident for one process. 256 MiB margin overshot by 70 MB -> 57 tok/s |
| Fusion after multi-segment GEMV (speed profile, 26.6.2) | attention prep fused 78 -> 80.4 tok/s; residual/mix/norm fused -> 81.9 tok/s (launches/tok 2068 -> 1037) | flash decode measured by duplication: ~1.15 ms/tok (24 us/layer) |
| **Adaptive expert placement** (speed profile, held-out eval of `tools/routing_workload.py`, 16 requests x 160 tok, priors from 37 bootstrap requests, frozen) | decode **88.4 tok/s**, prefill **319 tok/s**, skipped routing weight **2.60%** decode / 5.35% prefill vs old policy 90.3 tok/s, 182 tok/s, **8.03%** / 0% | priors (per-layer routing share, request votes) -> value-per-byte pool split (nvfp4 2445 -> 2138, mxfp8 1 -> 163), warm-up by value, eviction value = (heat + prior) / MiB with hysteresis; MXFP8 pool allocated first + measured fast prefix (it had landed in system memory: 2.5 ms per 8 experts); prefill follows the rescue policy; eviction floor computed once per pass (was ~10 ms CPU/token) |
| **Prefix cache: many conversations** (`tools/test_prefix_cache.py`, exact rescue) | 5/5 identical to cold (`cache_prompt: false`); reuse 50/60 (system prefix), 59/79 (next turn, reasoning dropped), **78/98 after an unrelated side request** (was 0: any miss recycled every snapshot), 97/98 exact repeat (was a miss without a long system prompt) | snapshots carry the global KV of their prefix (16.9 KB/token + 96 MiB rings), restore copies it only for another sequence's snapshot; end snapshot at prompt end - 1; LRU by count / tokens (`SMALLTIDE_PREFIX_SNAPSHOTS=12`, `SMALLTIDE_PREFIX_TOKENS=65536`) |
| Prefill profile (`SMALLTIDE_SEGTIME_PREFILL=1`, speed profile, 2197 tok, 277 tok/s) | per 128-row chunk and layer: MoE 4.25 ms (46%), attention 3.04 ms (33%), projections + router 1.56 ms, mixes 0.29 ms | compute-bound on scalar kernels (MoE ~2.6 TFLOPS / 135 GB/s, GEMM ~4 TFLOPS): WMMA (matrix core) kernels are the lever, not expert loading |
| **Concurrency phase 1: lanes** (`tools/test_concurrency.py`, exact rescue, 4 requests x 96 tok) | 4/4 concurrent outputs identical to sequential, streams overlap (first tokens 0.5-1.3 s), total 10.06 s vs 10.25 s sequential; prefix cache 5/5 and tool calls pass on lanes | per-lane KV + short-conv state (`select_lane` swaps host handles), scheduler: admit one queued request per round into the free lane with the best prefix reuse, then one token per active lane. Throughput gain needs phase 2 (batched decode) |
| **Concurrency phase 2: batched decode** (`tools/bench_concurrency.py`, 192 tok each, distinct prompts) | aggregate at 1 / 2 / 3 / 4 concurrent: speed profile 68 / 83 / 99 / **105 tok/s** (interleaved: 68 / 79 / 81 / 82), default profile 40 / 45 / 50 / **52.5 tok/s** (interleaved 40 flat) | `forward_batch`: prefill rows path in decode mode (per-lane sconv / KV / flash decode, per-row tau), multi-row MoE with GPU-side expert dedup, rows lm_head; `SMALLTIDE_BATCH_SELFTEST`: 128/128 argmax vs single path (2 different prompts). `SMALLTIDE_BATCH_BENCH`: 1 row 19.6 ms/round vs 12 ms single path (rows kernels slow at small M: next), 4 identical rows 25.6 ms (156 tok/s) |
| **Prefill on matrix cores (WMMA)** (speed profile, 2197-token prompt) | **277 -> 684 tok/s**; per 128-row chunk x layer: attention 2.79 -> 0.56 ms, dense FP8 GEMM ~2.15 -> ~1.56 ms, grouped MoE ~3.5 -> ~2.2-3.4 ms | gfx12 `v_wmma_f32_16x16x16_f16` (fragment layout verified vs CPU), f16 operands / f32 accumulate; flash attention (S = QK^T, online softmax, PV) with FP8 K/V exact in f16; reference (460 tok, exact): argmax 6/6, mean layer rel_err 1.30e-2 (scalar kernels 1.35e-2). Fallbacks: SMALLTIDE_ATTN_SCALAR / MOE_SCALAR / GEMM_SCALAR |
| WMMA operand loads: k permuted per half-wave (consecutive 32 k in MoE, 16 k in GEMM) | prefill 684 -> **953 tok/s** (2197 tok, speed profile; 3.4x the scalar 277) | one 16-byte weight load per 4 (MoE) / 2 (GEMM) WMMA steps; reference argmax 6/6, mean layer rel_err 1.46e-2 |
| Prefill chunk 128 -> 256 rows + segmentation-invariant kernels | prefill **953 -> 1311 tok/s** (2197 tok, speed profile; **4.7x** the scalar 277); chunk 512 reached 1480 tok/s but pushed part of the NVFP4 pool out of VRAM | expert weights stream once per chunk (MoE at the ~600 GB/s floor), so a bigger chunk amortizes them. Attention key tiles aligned to absolute positions + small-M WMMA GEMM with identical per-element arithmetic: prefix-cache warm == cold again (5/5); batched decode keeps a GEMV-style rows kernel (1 row 19.3 ms, 4 rows 24.7 ms/round) |
| **Prompt-aware expert loading** (`tools/multiturn_workload.py`, 6 conversations x 3 turns, speed profile) | decode skipped routing weight on turns 2 / 3: **2.17 -> 1.72%, 2.04 -> 1.54%**, prefill unchanged (follow-up prefills are short), speed unchanged (~89 tok/s) | conversation memory (routing demand of the previous turn kept with its prefix snapshot / lane) -> async swaps before prefill; async swaps between prefill chunks; boundary rebalance async (was 0.4-0.6 s sync). Waiting for the anticipated swaps does not help prefill. Single-turn eval (fresh priors): 1 lane 2.68% / 5.28%, 4 lanes 4.07% / 7.52% (lanes' KV costs ~190 expert slots) |
| **DSpark drafter, offline acceptance** (`tools/inkling2_draft_ref.py` on engine dumps, exact mode, CSV-parsing prompt, 150 anchors) | mean **2.85 of 7 drafts accepted -> 3.85 tokens per verify step** (distribution 0:34 1:31 2:19 3:15 4:8 5:7 6:6 7:30) | PyTorch transcription of the DSpark spec for Mini (3 layers, local {0, 2}, 24/8 heads, taps = logical layers 5/23/41 entries + final normed hidden, `tok{pos}.final.bin` dumps); our FP8/FP4 target's taps work |
| **Speculative verify pass** (`SMALLTIDE_VERIFY_SELFTEST`, forced rejection + rewind every step) | default profile 91/91 tokens identical to plain decode; speed profile: verify width 2 / 4 / 6 / 8 rows = 24.5 / 31.7 / 37.2 / 44.0 ms vs 13.3 ms decode step -> with the offline acceptance, best ~10.9 ms/token at width 6 (only ~13% gain after the drafter) | rows path has a ~18 ms fixed cost (~42 launches/layer, the decode fusions are missing) + ~3.2 ms/row; MoE for <= 8 rows now WMMA with GPU-built grouping (also batched decode). Next: fuse the rows path like decode, then the GPU drafter |
| Verify path: WMMA MoE with 2 blocks of loads in flight, fused rows projections / controllers | verify width 6 / 8: 37.2 / 44.0 -> **26.7 / 33.0 ms** (2.0x / 2.6x a 13 ms decode step); MoE per layer ~0.26 ms (at the expert-bandwidth floor); prefill 1311 -> 1358 tok/s | smalltide_gemv_multi_rows (Q/K/V/R/gate + sinks + dyn taps in one launch for <= 8 rows; controllers batched); default profile verify self-test 91/91 identical |
| DSpark drafter on the GPU + greedy speculative loop in `run` (`SMALLTIDE_SPEC=1`, `SMALLTIDE_SPEC_WIDTH`) | lossless: default-profile output identical to plain greedy (CSV prompt, 120 tok); acceptance 1.80 vs offline reference 1.91 on the same text; draft 2.7 ms (width 4) - 4.4 ms (width 8); 543 MiB VRAM | drafter.rs: FP8 projections, f16 context K/V (rings for local layers), Markov head with fold = U @ hidden_out (f16) + logits/argmax per step on GPU, one readback; context ingested after every prefill chunk / verify |
| Fused verify attention prep + MoE epilogue | verify width 4 / 8: ~27 / 33 -> **21.6 / 29.9 ms** | smalltide_attn_prep_rows (K/V convs row by row + histories, clips, v-norm, rel tables, KV store), smalltide_moe_post_sconv_rows; still 91/91 identical |
| Residency: touch every allocation at load, re-measure before the pools | with the drafter loaded, verify 28.8 -> **21.4 ms** (an engine buffer had been demoted to system memory) | `HipBackend::set_touch_on_alloc`; pools shrink if the measured usage leaves no room |
| Speculative decoding, speed profile (status) | plain 80-82 tok/s; spec 55-90 tok/s depending on prompt / width: **not a win yet** | acceptance drops to 0.8-1.6 / step (target with skipped experts diverges from what the drafter predicts); rows path still ~4.5 ms above the fused decode step at 1 row |
| Verify fusions: rows mix (residual / boundary / copy / attention-residual mix / norms), multi-item controllers with fused apply + norm, router writes the routing log directly, f16 MoE input in the grouping launch | launches per width-4 verify step 1829 -> ~1000; verify width 2 / 4 / 8: **15.7 / 20.0 / 28.7 ms** (decode step 13.0 ms) | smalltide_mix_rows, ctrl_prep_multi, ctrl_apply_norm_multi, moe_group_rows3; 91/91 identical, batch self-test 48/48 |
| Speculative decoding end to end, speed profile, adaptive width (default; `SMALLTIDE_SPEC_WIDTH=n` fixes it) | primes list + C: plain 85 -> **146 tok/s**; CSV function: 81 -> **93** (fixed width 6: 102); prose explanation: 84 -> 84 | width per step maximizes expected tokens per ms from the decayed per-draft acceptance (geometric model, cost ~17 + 2.5 (w - 1) ms); `run` only so far (server: TODO) |
| **Rescue GPU wait fix (`0a09d24`, `SMALLTIDE_RESCUE_WAIT=spin`)** | Eliminated intermittent `hipError_t=719` (`hipErrorLaunchFailure`) under `hipStreamWaitValue32`; real-model 80K-ctx `threshold=0.2` decode: `63.39 ->` **68.86 tok/s** (+8.6%) | Fused 1-block HIP spin-wait + slot-table patch kernel `smalltide_rescue_wait_and_patch` (default for `SMALLTIDE_RESCUE_WAIT=1`), slab-header validation, GPU breadcrumb probe, and 0.2s-boot `smalltide-cli stress-rescue` |
| **DSpark drafter + verify + server overhaul (Batch 1 & 2)** | Drafter VRAM `543 -> 352 MiB` @ 16K ctx (**`835 -> 484 MiB` @ 80K ctx = -351 MiB**); draft @ `P=10K, n=7`: **`4.99 -> 3.12 ms` (-38%)** (`P=128 -> 10K` delta only `+0.09 ms`); 80K-ctx `threshold=0.2` `run`: CSV thinking prose `68.9 ->` **87.0 tok/s** (+26%), primes+C greedy `68.9 ->` **143.0 tok/s** (2.08x, 4.05 tok/step), primes+C `temp=0.6` **132.8 tok/s** (1.93x, 3.59 tok/step, `logits_filter_rows 0.061 ms`) | Host-mapped `markov_w1` (-103 MiB), per-`r` FP8 fold + vectorized coalesced `dspark_logits_argmax_fp8` with top-2 margins (-51 MiB), split `rnn_proj` + precomputed `W_frnn`/`W_h` + fused `dspark_rnn_step` (-11.4 MiB), FP8 drafter KV + Split-K grouped attention (-163 MiB @ 80K), WMMA `gemv_multi_wmma` & `gemm_fp8_rows_wmma_small` (2 N-tiles/warp), Split-K WMMA verify attention (`1.16 ms` / 48 layers), parallel `argmax_rows_fast`, GPU `logits_filter_rows` (~16 KB D2H vs 6.4 MB for stochastic rejection sampling), confidence-gated adaptive width (`w2..w8`), full `server.rs` speculative decoding (greedy + `temp > 0` exact rejection sampling + drafter KV in `SeqSnapshot` for multi-turn restores), and 4s standalone `bench_drafter` |
| **Inline TideLM rescue during `verify` + client-disconnect heartbeat** | 80K-ctx `threshold=0.2` `temp=0.6` `run`: primes+C **`132.8 -> 149.9 tok/s`** (`3.59 -> 5.45 tok/step`, skipped weight **`9.23% -> 3.28%`**); open-ended prose **`76.8 tok/s`** (`2.08 tok/step`, **`2.25%`** skipped weight, `96.5%` VRAM hit) | Extended `smalltide_rescue_write_route` to `m * 16` words (reusing `smalltide_rescue_wait_and_patch` spin-wait); `TideScheduler::plan_verify_layer_dispatch` protects all rows' routed experts and rescues up to 1–2 shared high-weight misses/layer (`SMALLTIDE_VERIFY_NO_RESCUE=1` fallback); `StreamEvent::Heartbeat` aborts disconnected SSE and non-streaming clients even inside unterminated tool calls |
| VRAM residency probe (`vram-probe`) | first ~4 GiB (512 MiB chunks) / ~6.5 GiB (one 12 GiB alloc) at ~290 GB/s copy, rest **28.6 GB/s** | DXGI: budget 15.06 GiB, AvailableForReservation 7.65 GiB; other apps ~5 GiB |
| R4b verification | reference (forced routes) identical: layer err 1.7e-3 -> 1.2e-2, argmax 6/6; stress (8.7% skipped) argmax 40/40; bench-gpu parity unchanged | |
| **Tide stress** (`--nvfp4-slots 1600 --mxfp8-slots 96`, threshold 0.25, 68 pos) | 15.3% experts skipped, 267 sync rescues, async churn every token; layer rel-err <= 4.0e-2, cos >= 0.9995, argmax 46/48 (2 near-ties) | GPU computed exactly the CPU-published expert set (no stale-slot reads) |
| **Live 48-Layer Decode (`exact`, RX 9070 XT)** | **18.74 tok/s** (`99.5%` VRAM hit: Pre 100%, Core 100%, Coda 95.8%) | Coherent English + thinking format, `253` Stage 1 sync rescues |
| **Live 48-Layer Decode (`threshold=0.25`, RX 9070 XT)** | **19.80 tok/s** (`99.4%` VRAM hit: Pre 100%, Core 100%, Coda 95.1%) | Coherent 2-sentence answer, clean EOS, only `26` Stage 1 sync rescues (10× fewer!) |
| **Live Prefill (`threshold=0.25`, single-token)** | **20.02 tok/s** (Mode 2 boundary rebalance: 95 swaps in `120.2 ms`) | Will jump to 200+ tok/s once batched GEMM prefill is wired |
| **Startup (Load FP8 Dense + Mode 1 Pre-Prefill)** | **18.42s** (`2560/2560` NVFP4 + `326/512` MXFP8 in VRAM, `1536` RAM warm) | `0.95 GiB` VRAM free with `16K` KV (`0.34 GiB`) |
| HIP Async H2D DMA — NVFP4 (`4.27 MiB`) | **0.158 ms/expert (28.30 GB/s)** | PCIe 4.0 x16 saturated (`amdhip64_7.dll`) |
| HIP Async H2D DMA — MXFP8 (`7.83 MiB`) | **0.289 ms/expert (28.41 GB/s)** | 6×–10× cheaper than NVMe rescue |
| NVMe Direct Read — NVFP4 (`4.27 MiB` aligned) | **0.960 ms/expert (4.67 GB/s)** | Win32 `NO_BUFFERING \| OVERLAPPED`, QD=1 |
| WDDM Kernel Launch (240 ops = 48 layers × 5) | **0.504 ms raw / 0.496 ms HIP Graph** | ROCm 7.2 WDDM overhead ≈ 2.1 µs/kernel |
| FP8 E4M3 `lm_head` `[201024×2304]` | **1.119 ms — 415.4 GB/s (64.9%)** | `max_abs_diff = 2.67e-5` vs CPU |
| NVFP4 GEMV `[147456×2304]` (192 MB L3-bypass) | **0.521 ms — 368.3 GB/s (57.5%)** | `max_abs_diff = 1.19e-6` vs CPU |
| MXFP8 GEMV `[73728×2304]` (`[N, K/32]` scales) | **0.466 ms — 365.2 GB/s (57.1%)** | `max_abs_diff = 3.91e-3` (~1e-6 rel) vs CPU |
| **Indirect Top-8 MoE NVFP4 (8/8 hits)** | **0.134–0.151 ms/layer** | `max_abs_diff = 1.79e-7` vs CPU |
| **Indirect Top-8 MoE NVFP4 (6/8, 2 skipped+renorm)** | **0.107–0.111 ms/layer** | `max_abs_diff = 2.68e-7` vs CPU |
| **Indirect Top-8 MoE MXFP8 (8/8 hits)** | **0.271–0.277 ms/layer** | `max_abs_diff = 2.44e-4` vs CPU |
| FP8 Attn — Local 1K / Global 32K / Global 256K | **0.140 ms / 0.588 ms / 3.055 ms** | GQA-fused `exp2f` Split-K FlashDecoding |
| Workspace unit tests (`smalltide-io`, `smalltide-tide`) | **8/8 PASS (0.01s)** | Concurrent prefix-sharing Paged KV, Elastic 327K KV, Loop Core 100%, Stage 2 spillover, Scratch Rescue Ring, Periodic Rebalance, TidePriors, BF16->FP8, `.stide` alignment |
