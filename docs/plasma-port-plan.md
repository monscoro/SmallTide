# Plasm-Portierungsplan für SmallTide (`gfx1200`)

**Branch:** `performance/plasma_research` (Analyse-/Planungs-Branch, kein Engine-Code bisher geändert)
**Quelle:** `powderluv/plasm` @ `df9c5b3` (lokal geklont nach `C:\Users\krone\git\plasm`), Bare-Metal/KFD-Assembly-Runtime für `gfx1201` (R9700/9070 XT, 64 CU, 32 GiB, ~640 GB/s), GGUF-Quants (Q4_K/Q5_K/Q6_K/IQ4_XS-Aktivierungen Q8_1, DP4A), alles resident.
**Ziel:** RX 9060 XT (`gfx1200`, 32 CU laut `hipGetDeviceProperties` sogar nur 16 ausgewiesene MPs, 128-Bit GDDR6 ~320 GB/s peak / gemessen 292 GB/s FP8-GEMV, 32 MiB Infinity Cache), Windows 11 WDDM, NVFP4-Checkpoint (`.stide`), Host-Paging (Tier-0 5095 Experts + Tier-1 RAM + Rescue-Ring).

## Korrigierte Einordnung vorab

1. **„L=2048" im plasm-Bench ist keine Prefill-Zeilenzahl.** Der Bench (`kernels/gfx1201/dflash-fp4/bench_gfx1201_fp4_wmma.hip`) verdrahtet **M=16 fix** (A-Buffer 16×10240, Z. 400-404; Stack-Zeiten Z. 457-469). Die README-Angabe „1,55 ms (L=2048)" bezieht sich auf Kontextlänge im Drafter-Eval, nicht auf 2048 GEMM-Zeilen. Physikalisch bleibt die Aussage richtig (M=1..8 speicherlimitiert, M≥64 compute-limitiert), aber der plasm-Bench als solcher belegt **keinen** Prefill-Vorteil – dafür muss die Zeilenzahl erst hochgefahren werden.
2. Plasm fährt mit **1 PM4-Ring-Dispatch-Batch, 1 Fence-Sync/Token, 0 Driver-Ioctls pro Kernel** (`kfd.asm:857-1013,1030-1035`, `main.asm:1214`). Unter WDDM/HIP nicht replizierbar (kein Ring-Zugriff); HIP-Graphs maßen hier 0,99×. Dispatch-*Zahl* ist ähnlich (~912–1137/Schritt vs. ~880 SmallTide/Spec-Step), der Dispatch-*Preis* ist es nicht.
3. Plasm braucht 21,7 GiB (GGUF) bzw. 16,65 GiB (EXL3-INT8) VRAM und 2048-Token-FP32-KV (44+44 MiB, `qwen4_consts.inc:110-111`). Für 16 GB ist das kein Direktport, sondern nur Technik-Import.

## Messergebnisse Schritt 0 + Schritt 1 (2026-12-11, RX 9060 XT, Kernel-Timer an)

Timer-Verdrahtung: `ComputeBackend::{set,take}_kernel_times` (Trait, HIP/CUDA-Delegation) +
Bucket-Print hinter `SMALLTIDE_PERF_STATS=1` in `run_qwen4_generate_with` (inkl. `--bench-prefill`).
Achtung: Kernel-Timer (2 Events/Launch) verdoppelt die Launch-Kosten (Plain-Decode 19,7 statt
~38 tok/s) – absolute tok/s mit Timer sind verzerrt, die Kernel-*Anteile* sind es nicht.
Außerdem wurden 35 fehlende Feldnamen in `HipBackend::kernel_name` ergänzt (v. a. `qwen4_*`).

**Plain-Decode** (127 tok, Kernel-Zeit gesamt 3,47 s): other (dichte FP8-GEMV) 48,5 % ·
**HC 25,4 %** (`hc_down_inj_fp8` 414 ms + `hc_up_mix_reduce_fp8` 400 ms, je ~40 µs/Launch –
skalare F32-Kernel trotz nur 2 MiB Gewichte) · MoE 16,3 % · Router 4,9 % · **QSA 2,8 %** ·
**GDN-Recurrent 2,0 %** (62,6 ms). Syncs 41/tok.

**Spec-Decode** (255 tok, 3,57 s): other 50,0 % (`gemv_multi_wmma` 1 626 ms = dichte Projektionen) ·
MoE 35,5 % (`moe_w13_grouped_wmma2` 912 ms) · HC 9,5 % · Drafter 1,6 % · GDN 1,3 % · QSA 0,9 %.
Syncs 14/tok, Launches 302/tok.

**Prefill** (8192 tok, 2 Pässe, 11,41 s Kernel): dichte FP8-GEMMs (`gemm_fp8_rows_wmma_x16` +
`_x16_m64`) 41 % · QSA 25,9 % (`qwen4_qsa_attn_split` 2 732 ms, nur Decode geparkt – Prefill ist
anders) · GDN 8,7 % · MoE 7,7 % · HC 7,3 % · `f32_to_f16` 6,6 %.

**Konsequenz für die Reihenfolge:** GDN-Recurrent (Schritt 3 alt) fällt wegen 0,5–2 % Decode-Anteil
hinter den HC-Kerneln zurück – neuer Kandidat: `hc_down_inj_fp8_f32`/`hc_up_mix_reduce_fp8_f32`
sind im rows=1-Pfad skalare F32-Kernel (~40 µs für 2 MiB); Vektorisierung/WMMA-Variante prüfen.

### Korrektur (2026-12-11, hc_down_inj-Mikrobench): Die 40 µs waren ein Timer-Artefakt

Isolierter Mikrobench des `hc_down_inj`-Kernels (gleiche Shapes 256+16×8192, hipcc gfx1200):
Block-pro-Zeile (Ist) **4,25 µs heiß / 6,11 µs mit kalten Gewichten (35 MiB Rotation > 32-MiB-IC,
365 GB/s)**; Warp-pro-Zeile 4,19–4,74 µs; persistent 64 Blöcke 5,3–5,6 µs; persistent 32 Blöcke
8,2 µs. Alle Varianten liegen am DRAM-Limit – es gibt keinen 5–6×-Hebel. Die Engine-Messung
(40 µs/Launch) entsteht durch Event-Recording bei einbrechender CPU-Submit-Rate (Timer an →
GPU-Queue leer → Event-Elapsed enthält Submit-Latenz). **Folge:** Die Schritt-0-Anteile kurzer
Kernel (HC, Router, GDN, QSA im Plain-Decode) sind untereinander mit gleichem Phantom-Offset
belastet; HC-Anteil real eher ~3–6 % statt 25 %. Lange Kernel (Spec-MoE, Prefill) sind davon
prozentual kaum betroffen. `hc_down_inj`-Redesign daher **nicht gerechtfertigt** (kein Code
geändert); der rows=1-Fast-Path in `hc_up_mix_reduce` (2a, −15 % im Timer-Vergleich bei
identischen Bedingungen) bleibt bestehen. RMSNorm-Fusion scheidet aus: `qwen4_rmsnorm_1plus`
läuft *vor* `hc_down_inj` (auf `hyper`), meist aus dem vorigen Inject bereits ready
(`forward.rs:74-86`).
QSA bleibt für Decode geparkt, ist aber im Prefill 26 % (eigener, späterer Punkt).

**Schritt-1-Bench (`tools/plasma_prefill_wmma_bench.hip`, plasm-Layout + F16-Zwilling, gfx1200):**
FP8 schlägt F16 im identischen Layout bei IC-residenten Gewichten um 1,4–1,5× (N=2048: M=256
180,8 µs/11,9 TFLOPS vs. 268,4 µs/8,0 TFLOPS; N=1024: bis 2,8× bei M=64), bei N=12288
(12 MiB, Row-Tiles verdrammen die Gewichte) Parität (1,42 TFLOPS beide). Absolute Werte sind
durch das naive Bench-Layout (A-Tile-Reload pro N-Block) gedrückt – für eine Integration in
`gemm_fp8_rows_wmma_x16` (dichte Prefill-GEMMs, 41 % der Prefill-Zeit) ist ein Layout-Vergleich
gegen den echten SmallTide-Kernel nötig, nicht gegen diesen Bench-Zwilling. Gate (≥1,5×) damit
**nicht pauschal erfüllt**, aber die Richtung (dichte GEMMs statt MoE) bestätigt.

### VGPR-Audit (2026-12-11, aus HSACO-Symbolen `.num_vgpr`, Schwelle 128 VGPR ≈ ≤8 Waves/SIMD32)

| Kernel | VGPR | Pfad |
|---|---:|---|
| `qwen4_hc_down_inj_fp8_f32` (R1-only-Variante: 45) | 101 | Plain-Decode HC |
| `qwen4_hc_up_mix_reduce_fp8_f32` / `_wmma` | 49 / 49 | HC (68 SGPR im F32-Fall) |
| `moe_w13_grouped_wmma2`, `moe_w2_grouped_wmma2` | 83 / 83 | Spec-MoE (35 %) |
| `gemv_multi_wmma` / `gemv_fp8_e4m3_f32` / `gemv_multi` | 70 / 73 / 84 | Dense-GEMV |
| `qwen4_gdn_recurrent_f32` | 59 | GDN |
| `qwen4_qsa_attn_split_f32` / `qwen4_qsa_prep_f32` | 45 / 27 | QSA |
| `qwen4_lmhead_argmax_f32` (neu, 2b) | 75 | LM-Head |
| `gemm_fp8_rows_wmma_x16` | **168** | Prefill dense (41 %) |
| `gemv_multi_rows` | **192** | Prefill dense (rows>16) |
| `moe_w13_grouped_wmma_m64`, `moe_w2_..._m64` | **156 / 158** | Prefill-MoE |
| `attn_prefill_wmma` | **185** | Inkling-Pfad (nicht Qwen4) |

Fazit: Sämtliche Decode-/Spec-Hot-Kernel liegen unter 128 VGPR – die Occupancy-Falle ist dort
nicht der Engpass (empirisch bestätigt: R1-Sonderkernel mit 45 statt 101 VGPR brachten `hc_down_inj`
keinen Gewinn, s. Korrektur oben). Die >128-Kernel sind ausschließlich Prefill-WMMA-Kernels
(unrolled m64/m32-Tiles), die compute-limitiert laufen; ein `__launch_bounds__`-A/B (≤128 VGPR
erzwingen, ggf. Spills) ist dort ein offener, separater Versuch – Priorität niedrig, da Prefill
nicht im Decode-Pfad wirkt. LDS-Bankkonflikte: Die verbliebenen LDS-Zugriffe in heißen Kerneln
(`qsa_prep` s_buf, `moe_group_rows` Pair-Listen) sind uint32-skalar/koalesziert ohne
Stride-Muster, die 4-Wege-Konflikte erzeugen; das frühere `s_x`-float4-Staging in
`hc_up_mix_reduce` (Stride 8 Floats) ist durch den 2a-Registerpfad für rows=1 ersetzt.
VOPD: Serielle FMA-Ketten (z. B. `accum_w` in `hc_down_inj`) verhindern Dual-Issue; die
4-Akkumulator-Strukturen (GEMV/down_inj-Warp-Variante) erlauben sie, brachten isoliert aber
keinen Vorsprung, weil DRAM-limitiert.

### Tiled-QSA-Prefill-Kernel: gebaut, gemessen, geparkt (2026-12-11)

`smalltide_qwen4_qsa_attn_tiled_f32` (Block = 1 Query-Zeile × 8 GQA-Heads, 2 Warps splitten
Key-Tiles, FP16-K/V-Tiles im LDS mit +8-Half-Padding, Online-Softmax in FP32, Sparse-Indexer
identisch zum Split-Kernel) ist implementiert und registriert, aber **langsamer als der
skalare Split-Kernel**: `--bench-prefill` 8192 tok 857 vs. 1059 tok/s (−19 %). Ursache:
64-Thread-Blöcke bei ~52 KiB LDS ⇒ nur ~2 residenten Waves/CU; die LDS-Staging-Latenz wird
nicht versteckt. Zusätzlich F16-Q/K-Rundung (_textdivergenz ab Zeichen 63 vs. Scalar-Pfad;
Paritäts-Gate <1e-4 mit F16-WMMA prinzipiell nicht haltbar). Der Pfad ist jetzt per Default
aus (`SMALLTIDE_QSA_TILED=1` zum Aktivieren). Für einen echten Gewinn bräuchte es
AW=4-Warps mit FP8-V-Tiles + dim-gesplittetem Epilog (LDS ≤64 KiB) – separater Versuch,
nicht Teil dieser Stufe. Der skalare Split-Kernel bleibt für Prefill der produktive Pfad;
seine 34 ms/Chunk-Layer sind Latenz- (wave32_sum + expf seriell pro Key), nicht
Bandbreiten-limitiert (K/V-Arbeitsmenge ~2 MiB im L2).

## Schritt 0 (Voraussetzung, klein): Kernel-/Segmentzeiten im Qwen4-Pfad sichtbar machen

`SMALLTIDE_SEGTIME_KERNELS` bzw. Kernel-Timer existieren im HIP-Backend (`take_segment_times`/`take_kernel_times`, `crates/smalltide-backend-hip/src/backend.rs:405-467`), werden im Qwen4-Generate-Pfad aber nicht gedruckt (nur GLM5/Inkling nutzen sie).
**Arbeit:** Print hinter `SMALLTIDE_PERF_STATS=1` in `run_qwen4_generate_with` ergänzen (analog zum vorhandenen `[perf]`-Host-Stats-Print).
**Gate:** Erst wenn `qwen4_gdn_recurrent_f32` vs. `qwen4_qsa_attn_split_f32` Zeiten vorliegen, wird über Schritt 3/„QSA parken" entschieden. Erwartung: GDN-Recurrent dominiert (30/40 Layer), QSA ≤ wenige % (sparse, ≤2048 Keys).

## Schritt 1: FP4→FP8-WMMA auf `gfx1200` – Bench (ERSTER LAUF ERLEDIGT) + Prefill-Variante

**Ergebnis des ersten Laufs (2026-12-11, RX 9060 XT, plasm-Bench unverändert mit `--offload-arch=gfx1200` kompiliert):**

```
[Verify] max_abs_err = 0.000000 (EXACT PASS)
Full 5-Layer DFlash2 Stack (256.90 M params, 153.1 MiB FP4-g16):
  FP4->FP8 WMMA (M=8..16):  2614.3 us  (M=16: 3.14 TFLOPS | 61.4 GB/s eff)
  SIMT FP4      (M=8)    :  9292.0 us  (M=8 : 0.44 TFLOPS | 17.3 GB/s)  [WMMA 3.55x]
  SIMT FP4      (M=16)   : 13020.5 us  (M=16: 0.63 TFLOPS | 12.3 GB/s)  [WMMA 4.98x]
Hot Single Layer (gate_up 2048x12288, 15.7 MiB):
  FP4->FP8 WMMA (M=16)   :   405.6 us  (1.99 TFLOPS)
  SIMT FP4      (M=16)   :  1698.6 us  (0.47 TFLOPS)  [WMMA 4.19x]
[PCIe Coherent Ping-Pong] 160 KB + 32 KB: 32.85 us / round-trip  (s. Schritt 4)
```

Einordnung: Die 3,5–5× sind gegen eine schwache SIMT-Baseline erzielt; absolut ist der WMMA-Kernel mit 61 GB/s effektiv **nicht** bandbreitenlimitiert, sondern Latenz/Occupancy-limitiert (Grid nur über N, M=16 fix). Unsere AP4-Probe (naives Layout, M=16) lag bei 4,4–4,7 TFLOPS – gleiche Größenordnung. Kein Beleg für einen Prefill-Vorteil aus diesem Bench.

**Nächster konkreter Schritt:** Eigenständige Prefill-Variante des Bench (Kopier-Edit in `tools/`, nicht plasm anfassen): Row-Tiles über M stapeln (M = 64 / 256 / 1024 / 2048, Kernel pro 16er-Zeilenblock), WMMA-Layout aus plasm (L=64-WG, K-Step 64, Smem-Tiling, `bench_gfx1201_fp4_wmma.hip:100-180`) gegen SmallTides `moe_w13_grouped_wmma2`/`gemm_fp8_rows_wmma_x16_m64` (`prefill_ops.hip`) auf denselben Shapes (K=2048, N=1024/12288) messen.
**Gate:** Integration in `prefill_ops.hip` nur, wenn FP8-WMMA bei M≥256 ≥1,5× schneller ist als der F16-Pfad *und* die Aktivierungs-FP8-Quantisierung (pro Zeile/16er-Block) in der Paritätsmessung gegen F32-Referenz besteht. Decode/Verify (M≤8) bleiben in jedem Fall unverändert – dort ist AP4 abgeschlossen (speicherlimitiert, paritätisch neutral).

## Schritt 2: Fused LM-Head Chunked-Argmax (+ Gumbel-Max-Variante)

**Ist:** `lm_head` materialisiert `[rows × 248320]` F32-Logits (Verify rows≈5: ~4,9 MiB Write + Read; rows=8: ~16 MiB Round-Trip) und verdrängt dabei den nur 32 MiB großen Infinity Cache der 9060 XT. Danach `argmax_rows_fast`.
**Plan:**
1. Neuer HIP-Kernel (Chunk über Vocab, z. B. 128 Zeilen/WG analog plasm `k_lmhead_q4_0_b4_r128`, hier FP8-Gewichte + F32-x): schreibt nur `(val, idx)`-Partials pro Chunk, kein Logits-Buffer. Epilog: vorhandene 2-stufige Argmax-Reduktion (`argmax_rows_part/reduce` existieren im Backend).
2. Greedy zuerst: `speculative_step_greedy_lane` + `decode_step_greedy` (temperature=0) – dort ist der Logits-Buffer reine Verschwendung.
3. Gumbel-Max-Modus (gleicher Kernel, `mode`-Flag + `temperature` + Seed/Konter): `score_i = logit_i / T + (-ln(-ln(u_i)))`, `u_i` aus Philox-CTR-PRNG pro (row, col). Damit entfallen für Sampling auch `logits_filter_rows` + CPU-Probs. **Achtung Phasen-Temperatur:** SmallTides Phase-Aware-Sampling nutzt verschiedene Temperaturen pro Position (think/answer) – der Kernel bekommt `T` pro Zeile als Argument-Array; der Verify-Pfad mit per-Position-Rejection-Sampling bleibt davon unberührt (dort werden Verteilungen gebraucht, kein reiner Sample).
**Gate:** Parität: Argmax-Identität vs. Ist-Pfad über Bench-Suite + Plain-Decode-Text-Hash; Gumbel-Modus: Verteilungs-Check (Chi²-artig über Stichprobe) + deterministische Reproduzierbarkeit bei fixem Seed. Einsparung: ~10–16 MiB GDDR6-Traffic + Infinity-Cache-Schonung pro Verify-Step.

## Schritt 3: GDN-Recurrent ohne LDS (erst nach Schritt 0)

**Ist:** `smalltide_qwen4_gdn_recurrent_f32` (`qwen4_ops.hip:516`) – trifft 30/40 Layer, also 75 % aller Token-Schritte.
**Plasm-Vorbild:** `k_delta128_b4_fast` – 0 B LDS, 0 Barriers, DPP-Quad-Broadcast + Cross-Lane-Summe, VOPD-Dual-Issue, b128-Loads/Stores, 96 VGPR (statt 168).
**Plan:** Recurrent-Kernel in HIP neu schreiben: State `S[32,128,128]` pro Head-Warp im Register/LDS-frei halten, Q/K/V-Loads b128, Reduktionen per `__shfl_xor`/DPP-Äquivalent. Grid: plasm fährt 256 WG für 64 CU (4 WG/CU) – für 32 CU auf **128 WG** (2 WG/CU) bzw. 64 WG (1 WG/CU, single-wave pro Head) skalieren und per Kernel-Timer wählen.
**Gate:** Zahlenidentität der Zustandsfortschreibung (Text-Hash über ≥256 Plain-Decode-Tokens + Bench-Suite-DIFF), danach Zeit aus Schritt 0 vorher/nachher. QSA-Attention (`qwen4_qsa_attn_split_f32`) wird **nicht** angefasst, solange Schritt 0 ihren Anteil nicht >3–5 % zeigt (nur 10 Layer, sparse ≤2048 Keys).

## Schritt 4: Mapped Host Buffer für Route + Final-Token (WDDM-Probe bereits positiv)

**Probe-Ergebnis (plasm-Bench, diese Maschine):** `hipHostMallocMapped | hipHostMallocCoherent` funktioniert unter `amdhip64_7.dll`/WDDM; PCIe-Coherent-Ping-Pong 160 KB→Host + 32 KB→GPU in **32,9 µs Round-Trip**. Damit ist das Hauptrisiko dieses Schritts ausgeräumt.
**Plan:** Ein coherent mapped Ring (pro Layer ein Slot à `rows×64 B` Route + Flag; finale Slots für Token-ID aus Schritt 2). Router-Kernel schreibt Route + `__threadfence_system()` + Sequence-Flag; Host pollt das Flag (mit Timeout-Fallback auf den heutigen `memcpy_d2h_sync`-Pfad) statt Copy-Stream-Sync pro Layer. `try_stage_rescues_split` (Host-Entscheidung) bleibt unverändert – nur der Transport wechselt. Backend-seitig: neue `alloc_mapped_coherent`-Variante neben `alloc_pinned` (`backend.rs:930-945`, FFI-Symbole `hipHostMalloc`/`hipHostGetDevicePointer` sind bereits geladen, `ffi.rs:42-44`).
**Gate:** Mikro-Probe als Engine-interner Test (Flag-Sichtbarkeit über 10 000 Iterationen, kein stale read), dann A/B per `take_host_stats`: Syncs/Token von 41 → ~2 (Step-Anfang/Ende) erwartet, tok/s-Gewinn ~1–2 % (Rest GPU-limitiert).

## Geparkt / verworfen

- VGPR-QSA-Attention (s. Schritt 3, Gate über Schritt 0)
- Batch-Dedup (im gruppierten WMMA-Pfad bereits vorhanden)
- PM4-Ring-Dispatch / Bare-Metal (unter WDDM nicht verfügbar)
- DP4A/Q8_1-Pfad (fremdes Quant-Format; hieße Checkpoint-Konvertierung – außerhalb des Ziels „ORIGINAL HF weights")
- EXL3/2-Bit-Head (fremdes Format)

## Messprotokoll pro Schritt

Parität: Plain-Decode-Text-Hash (greedy, ≥128 tok) + Bench-Suite (`--bench-suite`, DIFF-Position unverändert). Durchsatz: 3 Läufe, Median (Spec-Schwankung auf dieser Maschine ±10 %). Host-Kosten: `SMALLTIDE_PERF_STATS=1` (`launches`, `launch_ms`, `syncs`, `sync_wait_ms`). Prefill/TTFT: vorhandener `--bench-prefill`-Modus in `run_qwen4_generate_with`. Build: `.\smalltide.cmd build`.
