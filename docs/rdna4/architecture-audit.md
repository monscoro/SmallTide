# SmallTide RDNA4/HIP Architecture Audit (gfx1200)

Stand: Branch `research/rdna4-native-hip-optimization`, Basis `origin/main`
(post-v0.3.9, `b6699a8`). Alle Zeilenangaben beziehen sich auf diesen Stand,
sofern nicht anders markiert.

## 1. Zielsystem (verifiziert auf diesem Rechner, 2026-12-16)

| Merkmal | Wert | Quelle |
|---|---|---|
| GPU | AMD Radeon RX 9060 XT, 15.92 GiB gesamt (14.02 GiB HIP-nutzbar lt. auto-profile) | hipInfo, `.env.qwen4` |
| Architektur | RDNA4, `gfx1200`, Wave32, major=12.0 | hipInfo (`warpSize=32`) |
| Compute Units | **32 CU** (16 WGP); HIP meldet `multiProcessorCount=16` (WGP-Zählung), `maxThreadsPerMultiProcessor=2048` | AMD-Produktspezifikation / ROCm-GPU-Tabelle; hipInfo |
| LDS | 128 KiB pro WGP → effektiv 64 KiB/CU (CU-Modus), max. 64 KiB pro Workgroup | RDNA4-ISA (GPUOpen); ROCm-Tabelle nennt 128 KiB ohne Scope |
| Speicherbus / Takt | 128 bit, GDDR6, memClock 1259 MHz, GPU-Clock lt. hipInfo 2700 MHz (Boost) | hipInfo |
| L2 | 4 MiB | hipInfo |
| CPU | Ryzen 9 3900X (Zen2, AVX2, **kein AVX-512**) 12C/24T | Win32_Processor; Doorbell-Log: `simd=avx2` |
| RAM | 63.9 GiB gesamt, ~50.9 GiB verfügbar | `Get-CimInstance`, auto-profile |
| HIP/Compiler | ROCm 7.2.60201, clang 21 (Windows-Install unter `C:\Program Files\AMD\ROCm\7.2`) | hipcc --version |
| Treiber | 32.0.32029.2010 (WDDM) | Win32_VideoController |
| Werkzeuge | `hipInfo.exe` vorhanden; **kein** `rocminfo`/`rocprofv3` in der Windows-ROCm-Installation; `llvm-objdump.exe` vorhanden, erkennt die Windows-`.hsaco` (1.12 MB) jedoch nicht als Objektdatei | PATH-Prüfung |

Nicht bestimmt (Windows-Tooling-Lücke, siehe Roadmap): PCIe-Generation/Linkbreite,
echte Speicherbandbreite, Leistungsaufnahme. Boot-Rechnung als Plausibilitätsgrenze:
128 bit × 1259 MHz × 2 (DDR) ≈ 322 GB/s theoretisch.

Modell/Profil dieses Rechners (`.env.qwen4`, generiert): Qwen4-35B-A3B-NVFP4,
FP8 Dense/LM-Head, `EXPERT_VRAM_MB=8700`, `EXPERT_RAM_MB=18432`, PLE 20 GiB RAM,
KV-Pool 256K (elastic 32K→256K), DFlash2 an, Prefill-Chunk 256, Vision an,
`RAM_PINNED_GB=0`.

## 2. Kritischer Ausführungspfad eines Tokens (Qwen4, rows=1)

40 Layer (30 GDN + 10 QSA; `config.rs:325-333`). Pro Layer, eager HIP (s. §4):

- `run_hc_pre`: `hc_down_inj_fp8` (1) + `hc_up_mix_reduce_fp8` (1)
  (`forward.rs:88-136`)
- GDN-Subblock: 5 Launches (multi-proj, conv1d_silu_gate, recurrent,
  rmsnorm_gated, out_proj) · QSA-Subblock: 5–9 (multi-proj, prep, indexer 1–4,
  attn split [+reduce], o_proj)
- `qwen4_hc_inject` (attn-out): 1
- MLP `run_hc_pre`: 2; shared gate/up + router fusioniert: 1
- Router (nur wenn weder fused-router-moe noch fused-doorbell): 1
- Doorbell: publish 1 + routed MoE 2 (`moe_decode_experts`) + wait_scatter 1
  — oder fused: `router_doorbell_group_256` 1 + grouped dispatch 2
  (W13+W2 `grouped_wmma2`) + wait_scatter 1
- Shared-Down SwiGLU: 1
- `qwen4_hc_inject_moe` (moe-post + shared-add + next-norm fusioniert): 1

Summe: **GDN-Layer 18 Launches, QSA-Layer 18–22 → ≈720–760 Launches/Token**,
plus `repeat_hc` 1, finaler `run_hc_pre` 2 und LM-Head 1 (matmul) oder 2
(fused argmax, nur FP8-LM-Head, rows≤8, Chunk 128; `engine.rs:1227-1262`).

Grid-/Stream-Struktur: alles auf einem Compute-Stream in Layer-Reihenfolge;
Host-Sequenzen nur für Prefill-Gruppierung (D2H-Route + Sync, `forward.rs:1508-1519`),
Rescue-Pässe und Doorbell-Koordination (CPU-Threadpool, s. §5). Temporäre:
`moe_mid`, `moe_tmp`, `moe_x16`, `moe_desc` (Zeile 1023 = MC-Spiegelwort),
`route`, `x_mixed` (alle Scratch, einmalig alloziert, `state.rs`).

## 3. HIP- vs. CUDA-Inventar (verifiziert per Kernelzählung)

- CUDA: 290 distinkte `__global__`-Körper; HIP: 170. **122 CUDA-only, 2 HIP-only**
  (`hc_up_mix_reduce_fp8_wmma`, `gemv_fp8_swiglu_wmma`). Großteil der CUDA-only
  Körper gehört zu anderen Modellen (glm5/tsuki/exl3/staged) — für Qwen4 relevant:

| CUDA-only (qwen4-relevant) | HIP-Status |
|---|---|
| `qwen4_gdn_chunk_wy_f32`, `qwen4_gdn_chunk_recur_f32` | HIP: immer skalarer rekurrenter Pfad (`backend.rs:3906`) — Prefill-GDN sequentiell |
| `qwen4_qsa_attn_prefill_wmma` | HIP: split+reduce |
| `qwen4_qsa_attn_probs_f32` | HIP: nur Trait-Default `Unsupported`; einziger Caller ist ein Tsuki-Diagnostikkernel → auf HIP defekt |
| NVFP4-native MoE (`nvfp4_quant_rows`, `moe_w13_nvf4`, `moe_w2_nvf4`) | HIP: `f32_to_f16` + WMMA-m64 W13/W2 |
| Batched-multi Prefill-Helfer (5) | HIP: Fallback pro Lane (~×8 Launches bei 8 Lanes) |

Divergenzen in gemeinsamen Kerneln:

- **`hc_down_inj_fp8`**: CUDA hat Tensor-Core-Pfad für rows 4–8
  (`st_mma_m16n8k16_f16`, Host-Grid `((nd+ni)/8, gy, kw*32)`,
  `backend-cuda/src/backend.rs:5793-5810`). HIP: rein skalarer FP32-Row-Block,
  Host immer `(nd+ni,1,1)`×256. Templates am HEAD: rows 1,2,3,4,5,8;
  rows 6/7 fielen in den generischen `acc[8]`-Pfad.
- **`hc_up_mix_reduce`**: CUDA ein Kernel mit 3 internen Pfaden; HIP zweigeteilt
  (skalar + HIP-only WMMA `qwen4_ops.hip:1740`, builtin
  `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`). HIP-WMMA ist hier gut.
- **Grouped WMMA W13/W2**: alle 6 Varianten vorhanden; `wmma2` unterschiedlich
  implementiert (HIP 256 Threads, `grid.y=div_ceil(128)` vs. CUDA 128 Threads,
  `div_ceil(64)` mit m64-Body). Neu abstimmen (Roadmap P2).
- **LM-Head-Argmax**: nahezu identisch (2 Launches beidseitig).
- **DFlash2**: alle 3 Kernel vorhanden (HIP in `prefill_ops.hip`); attn-split
  divergiert (CUDA pre-dekodiert FP8→FP16 in Shared, HIP dekodiert in der Warp-Schleife).
- **Doorbell-Trio**: Körper nahezu identisch (Seq-Ratios 0.83–0.96); nur
  Atomics/Sleep-Primitiven differieren.

## 4. Größter Befund: HIP hat kein AutoGraph

CUDA besitzt einen deferred AutoGraph im Launcher (Run-Shape-Hash, Build beim
2. Sehen, Replay mit Per-Node-Parameterupdates, `backend-cuda:1795-1852,2498-2729`).
**HIP hat keinerlei AutoGraph**: `launch()` geht direkt in `launch_raw`
(`backend-hip/src/backend.rs:470-486`); `tag_auto_graph` ist auf HIP ein
No-Op (Trait-Default). Kommentare wie „AutoGraph captures ALL 40 layers into
ONE CUDA/HIP Graph" (`forward.rs:986`) gelten nur für CUDA.
Folge: ~720–760 eager Host-Launches/Token auf HIP — bei ~3–8 µs Host-Launchkosten
0,5–2 ms/Token reine CPU-Seite im ungünstigsten Fall. Das ist mutmaßlich der
größte einzelne HIP-Overhead (vor jeder Kerneloptimierung zu adressieren,
Roadmap P1b).

Vorhanden, aber ungenutzt: explizites `hipStreamBeginCapture/EndCapture`
(`backend-hip/src/backend.rs:1204-1232`); einziger Caller ist ein CLI-Bench.
Achtung: AMD dokumentiert Stream-Capture als **nicht unterstützt unter Windows**
(HIP-Tutorial); manuelle Graphen haben einen Windows-„Classic"-Pfad. Ob Capture
auf diesem Stack (ROCm 7.2 Windows, gfx1200) funktioniert, ist **zu verifizieren**
(Experiment in der Roadmap) — nicht anzunehmen.

## 5. Doorbell-Protokoll und D1-Befund

Route (`forward.rs:852-858`): `fuse_router_doorbell = doorbell && rows∈[2,8] &&
!scalar_rows && experts≤256 && !watch && !dream`. rows=1 ist **immer** unfused.

- Fused Pfad: Router-Kernel schreibt `mc` nach `desc+4092` (`work[1023]`);
  wait_scatter mit `Some(desc+4092)` beendet bei `mc==0` vor jedem
  `__syncthreads` — **0 PCIe-Reads** (HIP `qwen4_ops.hip:2957`).
- Unfused Pfad (HEAD): publish-Kernel schrieb `mc` **nur** ins Host-Ring-Slot
  (`slot+16`); wait_scatter wurde mit `d_mc_vram=None` aufgerufen und las
  **pro Layer einen volatile PCIe-Read** auf `slot+16`, auch bei 0 Misses.

**Fix auf diesem Branch (P1a)**: traitweit `d_mc_vram: Option<DeviceBuf>` am
`qwen4_doorbell_publish` (core, HIP, CUDA-Parität, `gpu.rs`-Wrapper); beide
Publish-Kernel spiegeln `mc` unbedingt in VRAM (gleiche `desc+4092`-Konvention);
`forward.rs` übergibt den Slice an Publish **und** Wait. Gating:
`SMALLTIDE_DOORBELL_VRAM_MC=0` stellt HEAD-Verhalten wieder her (Default an,
nach E2E-Validierung, s. benchmark-results.md). Kein zusätzlicher Launch,
kein Readback, Sequenznummern unverändert, CPU-Protokoll unverändert
(Publikationen werden weiterhin immer gesendet — der CPU-Koordinator
verarbeitet auch Layer ohne Misses).

## 6. MoE-Dispatch (Phase C, Befund)

Fused Pfad kennt die exakte Work-Anzahl (`s_tot_nw`) im Router-Kernel; der
Dispatch startet trotzdem `n_work = rows*8` Workgroups und leere steigen per
`if (np == 0u) return;` aus. Work-Descriptors für Gruppen ≥ `tot_nw` werden
explizit genullt (`qwen4_ops.hip:2934-2939`). Verhältnis aktive/leere
Workgroups hängt von der Expert-Diversität der 8×rows Pairs ab (bei rows=8:
bis 64 Pairs, typischerweise ~20–35 distinkte Resident-Experten → gut die
Hälfte der Workgroups leer, aber jeder leere Block kostet nur Dispatch-Overhead
(~1–2 µs GPU-Zeit bei kleinen Grids), kein volles Kernel-Launch). Wirtschaftlichkeit
eines kompakten Work-Counts erst mit `hipGraphExecKernelNodeSetParams`
(Host-gelesen = Sync) oder persistentem Kernel messbar — Roadmap P2, nicht P1.

## 7. Was seit v0.3.8 schon da ist (keineregresion erwarten)

- Mapped coherent Doorbell + fused Router/Doorbell/Group (beide Backends)
- FP8 LM-Head fused argmax; `hc_inject_moe`-Fusion; `vec_copy_batch`
- GDN-Rollback-Batch; 2-Pass Hit/Rescue-Overlap (Nicht-Doorbell-Pfad)
- Adaptive Expert-Residency (TideLM In-Place-LRU + Post-Prefill-Hotset,
  `adapt_every`/`adapt_swaps`), VRAM-Pressure-Budget, Elastic-KV

## 8. Auffälliges inventory

Unbenutzte/halbtote HIP-Aufsammelpunkte: `qwen4_qsa_attn_probs_f32` (s. §3),
explizite Graph-Capture-API ohne Qwen4-Caller, Kommentare, die HIP-Graph-Replay
behaupten, wo eager ausgeführt wird.
