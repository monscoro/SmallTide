# RDNA4 Benchmark-Ergebnisse (gfx1200, RX 9060 XT)

System: RX 9060 XT 16 GB (gfx1200, 32 CU), Ryzen 9 3900X, 64 GiB RAM,
ROCm 7.2.60201 (Windows/WDDM), Treiber 32.0.32029.2010.
Modell: Qwen4-35B-A3B-NVFP4 (lokal unter `D:\strata-models\...`), Profil `.env.qwen4`.
Alle Läufe greedy (`--temp 0`), Prompt „Die Hauptstadt von Frankreich ist" (27 tok Prefill),
sofern nicht anders angegeben. Keine Werte erfunden; nicht gemessene Punkte sind markiert.

> **Basishinweis:** Die Abschnitte 1–4 und die Suite-Abschnitte in Kapitel 5 wurden
> gegen die alte Basis `b6699a8` (pre-v0.4.0) gemessen. Der Branch wurde inzwischen
> auf `origin/main` (v0.4.2, `9019b91`) rebased; die für den PR maßgeblichen
> Messungen stehen in Kapitel 0. `origin/main` hat den HC-Kernel zwischenzeitlich
> nicht verändert, die LM-Head-Messung wurde nach dem Rebase neu erhoben (siehe 0.1).

## 0. Stand nach Rebase auf `origin/main` (v0.4.2) — maßgeblich für den PR

### 0.1 LM-Head-Argmax nach Anpassung an den `k_cols ≤ 4096`-Vertrag

`origin/main` hat den LM-Head-Vertrag von `k_cols ≤ 2048` (4 Gewichts-Chunks je Lane)
auf `≤ 4096` (8 Chunks) erweitert. Das Interleave-Template des Branches wurde
daraufhin umgebaut (Gewichte werden pro Chunk innerhalb der Schleife geladen,
statt V×4 `uint4` vorzuhalten) und die V-Wahl k_cols-abhängig gemacht
(V=2 für rows≤4, V=4 für rows≥5 bei k_cols≤2048, sonst V=2) — ohne diesen Umbau
wäre der Kernel ab 2049 Spalten still falsch gewesen.

`bench/rdna4/lmhead_bench.hip` (jetzt mit `k_cols`-Parameter), beide Binaries in
derselben Sitzung, Median aus 7 Bursts à 200 Launches, CPU-Referenzcheck:

| k_cols | rows | `origin/main` | Branch | Δ |
|---|---|---|---|---|
| 2048 | 1 | 2315,5 µs (134 GB/s) | **1011,9 µs (307 GB/s)** | −56,3 % |
| 2048 | 4 | 2217,5 µs | **1031,9 µs** | −53,5 % |
| 2048 | 8 | 2708,6 µs | **1696,0 µs** | −37,4 % |
| 4096 | 1 | 4113,7 µs (151 GB/s) | **2095,8 µs (297 GB/s)** | −49,1 % |
| 4096 | 4 | 4191,4 µs | **2274,1 µs** | −45,7 % |
| 4096 | 8 | 5660,5 µs | **4834,0 µs** | −14,6 % |

`check=OK` in allen sechs Shapes (Token-Index identisch zur CPU-Referenz).
Zwischenstand mit reinem V=4 bei k_cols=4096/rows=8 war **langsamer** als main
(6611 µs) — daher die k_cols-abhängige V-Wahl.

### 0.2 Suite-Statistik gegen `origin/main` (7 gepaarte Läufe, greedy, 2026-12-20)

Methodik wie in Kapitel 5 (Statistik-Läufe), aber Baseline = `origin/main`-Binary
aus Worktree, Rohdaten `results/abm_<workload>_<tag>.json`, Auswertung
`bench/rdna4/ab_stats.py abm`.

| Workload | Metrik | Median base → cand | Median-Diff | Zeichen | sign_p | perm_p |
|---|---|---|---|---|---|---|
| edit | decode tok/s | 147,3 → 152,9 | +2,5 % | 6/7 | 0,125 | 0,078 |
| edit | verify ms | 44,9 → 43,5 | −3,1 % | 1/7 | 0,125 | 0,094 |
| prose | decode tok/s | 57,4 → 61,3 | **+7,9 %** | **7/7** | **0,016** | **0,016** |
| prose | verify ms | 26,0 → 24,0 | **−6,8 %** | **0/7** | **0,016** | **0,016** |
| mario | decode tok/s | 113,7 → 118,9 | +7,5 % | 6/7 | 0,125 | 0,078 |
| mario | verify ms | 35,3 → 32,4 | **−7,3 %** | **0/7** | **0,016** | **0,016** |

Gepoolt über alle 21 Paare (exakter zweiseitiger Vorzeichentest):

- Verify-Schritt: **20/21 Paare schneller, p = 0,00002**
- Decode: **19/21 Paare schneller, p = 0,0002**
- TPOT: **19/21 Paare schneller, p = 0,0002**
- TTFT: 3/7 · 2/7 · 3/7 schneller — neutral, kein Trend.
- Keine Metrik und kein Workload mit signifikantem Nachteil.

Acceptance in dieser Reihe nahezu identisch auf beiden Seiten (edit 7,41 vs. 7,36;
prose 1,73 vs. 1,73; mario 4,54 vs. 4,36 tok/step) — deutlich besser kontrolliert
als in den Reihen gegen `b6699a8`.

### 0.3 Rebase-Befunde

- Konflikte in `qwen4_ops.hip`/`.cuh` (LM-Head, Doorbell), HIP-`backend.rs`
  (Kernel-Namensliste) und `forward.rs` (Dream-Hook vs. `seg_mark`).
- `origin/main` nutzt im Doorbell-Publish jetzt relaxte System-Scope-Atomics;
  der Branch behält diese bei und ergänzt nur den VRAM-Mirror.
- Die verworfenen MoE-Experimente (v3/v4) sind im PR-Branch **nicht** enthalten
  (Kernel, FFI-Feld und Launch-Code entfernt); die Messbelege bleiben hier.
- Jeder der drei Code-Commits baut einzeln (`cargo check --workspace --all-targets`).

## 1. HC Down+Injection (`smalltide_qwen4_hc_down_inj_fp8_f32`)

Mikrobenchmark `bench/rdna4/hc_down_bench.hip` (echte Kernel-Shapes:
`hc.down [256×8192]`, `hc.inject [16×8192]`, FP8; Burst-Timing: 300 Launches
zwischen zwei Events, Median aus 7 Bursts; CPU-Referenz-Check pro Row-Breite).

### Korrektheit

`maxdiff` gegen CPU-FP64-Referenz für rows=1..8: **1,49e-8 bzw. 1,86e-8**
(reine Akkumulationsrundung) — bitnah, keine Numerikänderung durch die
Pfadwahl. Gilt für generischen wie Template-Pfad.

### Generisch (`acc[8]`) vs. Template-Spezialisierung (Median µs, 3 interleaved Läufe)

| rows | generisch | Template | Verhältnis |
|---|---|---|---|
| 5 | 19,7–20,0 | 55,0–57,6 | generisch **2,8× schneller** |
| 6 | 23,4–23,9 | (= generisch, HEAD-Fallback) | — |
| 7 | 27,4–27,8 | (= generisch, HEAD-Fallback) | — |
| 8 | 51,4–57,5 | 83,6–84,0 | generisch **1,6× schneller** |

Frühere Einzelmessungen mit Per-Launch-Event-Timing (inkl. Host-Launch-Latenz
bei leerem Stream) streuten stark (15–129 µs) und sind **verworfen**; die
Burst-Methodik ist stabil repliziert.

**Entscheidung (P1, umgesetzt):** HIP-Templates für rows≥5 entfernt; alle
rows≥5 laufen über den generischen `acc[8]`-Pfad mit erklärendem Kommentar im
Kernel. rows=1–4 Templates bleiben (dort gemessen gleichauf/günstig).
Hypothese: Registerdruck-Klippe in `accum_w` bei ≥5 Akkumulatoren auf gfx1200
(VGPR-Spills). Direkte Spill-Zahlen aus der ISA-Metadaten-Sektion stehen aus
(`llvm-objdump` erkennt die Windows-`.hsaco` nicht als Objektdatei — Tooling-Lücke).

Hinweis: Absolute Kernelzeiten skalieren mit GPU-Taktzustand; nur die
interleaved A/B-Verhältnisse sind belastbar.

Offen (P2): CUDA-artiger WMMA-Pfad für rows 4–8 (`st_mma_m16n8k16_f16`,
grid.y-Split) als eigenständiger gfx1200-Kernel — wurde hier **nicht**
implementiert, weil der generische Pfad bereits deutlich schneller als die
vorhandenen Templates ist und ein WMMA-HC-Down eigene Numerik-/Layoutarbeit
(fp8→f16 A-Fragmente aus FP32-x) braucht. Als Hypothese in der Roadmap geführt.

## 2. P1a: Single-Row VRAM Miss Counter (`SMALLTIDE_DOORBELL_VRAM_MC`)

Befund (HEAD): unfused Doorbell-Pfad (rows=1, bzw. rows 2–8 ohne Fusion)
überließ `wait_scatter` einen volatile PCIe-Read auf `slot+16` pro Layer;
fused Pfad spiegelte `mc` nach `desc+4092`.

Messung E2E (greedy, DFlash aus, 48 tok, alternierend MC=1/0/1/0):
Ausgaben der Läufe 1–3 bitidentisch; Lauf 4 wich ab. Zwei weitere MC=1-Läufe
waren textidentisch zueinander, Residency-Zähler (`ram_res`) variierten
laufzeitabhängig (5751 vs. 5753) — d. h. die Engine ist auch ohne diese
Änderung inhärent leicht nichtdeterministisch (Expert-Adapt-Timing).
Die Abweichung ist damit nicht der Änderung zuzuordnen; MC=1 selbst zeigte
in allen Läufen keine Auffälligkeit (keine Hänger, keine falschen Tokens
im Vergleichs-Text). Decode-Raten lagen bei 45,6–65,4 tok/s (streuend,
Residency-abhängig) — ein isolierter MC-Effekt ist aus E2E-Daten **nicht**
belegbar und wird auch nicht behauptet. Der Effekt ist per Konstruktion
klein (ein PCIe-Read/Layer weniger auf dem Null-Miss-Pfad) und numerisch
neutral (gleicher Zähler, gleiche Sequenzen). Default an, per
`SMALLTIDE_DOORBELL_VRAM_MC=0` abschaltbar. CUDA-Parität hergestellt.

## 3. P1b: HIP AutoGraph (`SMALLTIDE_HIP_GRAPH=1`, opt-in)

Vorbefund: HIP hatte **kein** AutoGraph (alle ~720–790 Launches/Token eager),
obwohl `tag_auto_graph` von der Modellebene aufgerufen wird. AMD-Doku sagt
Stream-Capture unter Windows sei nicht unterstützt — **empirisch falsch auf
diesem Stack**: `bench/rdna4/graph_capture_smoke.hip` (capture → instantiate →
launch → replay) läuft auf ROCm 7.2/Windows/gfx1200 fehlerfrei.

Implementiert (CUDA-Muster übertragen): `ARG_SIZES`-Registry in `p()`,
deferred Launches mit kopierten Argumentwerten, `raw_stream` als
Flush-Grenze, manuelle Graphen via `hipGraphAddKernelNode`,
Replay-Updates via `hipGraphExecKernelNodeSetParams`.
FFI-Symbole optional geladen; ohne sie läuft der Collector eager.
Timer-Betrieb und explizite Captures schließen Deferral aus.

 greed E2E A/B (192 tok, DFlash aus, alternierend):

| Lauf | Graph | tok/s | Anmerkung |
|---|---|---|---|
| c1 | aus | 53,2 | |
| d1 | an | 54,8 | 9550 Replays, 69420 Arg-Updates, 8 Builds |
| c2 | aus | 53,8 | |
| d2 | an | 51,8 | 8270 Replays, 60140 Arg-Updates |

Generierter Text graph-an vs. -aus: **identisch**.
Host-Launch-Zeit (Perf-Stats, bedingt vergleichbar, da deferred nicht
mitgezählt wird): ~1,9 µs/Launch eager vs. Collector+SetParams ≈ gleiche
Größenordnung (~580 Node-Updates/Token, überwiegend `pos`-Argumente).

DFlash2 an (96 tok): graph-an 56,1 tok/s, graph-aus 54,8 tok/s — innerhalb
der Run-zu-Run-Streuung (Residency/PLE-Hits variieren).

**Entscheidung:** Infrastruktur behalten, **Default aus** (`SMALLTIDE_HIP_GRAPH=1`
opt-in). Grund: Auf dieser Konfiguration ist der Gewinn innerhalb des
Rauschens; `hipGraphExecKernelNodeSetParams` kostet hier ähnlich viel wie
der gesparte Launch. Hebel für später: per-Layer-Tags (weniger Updates),
`pos` als Device-Argument, oder Capture des ganzen Forwards mit wenigen
Updates. Inkling2-Validierung steht aus (Gewichte lokal nicht gepackt).

## 4. Nicht gemessen (ausstehend, keine Zahlen behauptet)

- MoE-Dispatch-Varianten (Phase C), Doorbell-Sleep-Strategien (D2),
  NVFP4-Software-Pipelining (Phase F), kostenbasierte Residency (Phase H),
  VRAM-Bilanz-Messungen (Phase I), gfx1200- vs. gfx1201-Autotuning (Phase K).
- ISA-/VGPR-Daten der Kernel (Windows-`llvm-objdump` lehnt `.hsaco` ab;
  Linux-Toolchain oder `amd-llvm` nötig).
- PCIe-Gen/Bandbreite, Leistungsaufnahme (keine Windows-Messmöglichkeit im Stack).

## 6. Schritt 0: Profiling (2026-12-18, greedy, 384 tok Decode, .env.qwen4)

Methodik-Messeinrichtungen auf diesem Branch: `seg_mark`-Grenzen in
`qwen4_forward_rows_inner` (hc_pre_attn, attn_block, hc_inject_attn,
hc_pre_mlp, shared_router, moe_doorbell, moe_post_inject, final_hc_lmhead,
tail_end) + `engine_lmhead`/`engine_tail` in `decode_step_greedy_lane`,
aktiviert per `SMALLTIDE_QWEN4_SEGPROF=1` (In-Stream-Events, kein Sync).
HIP-Segment-Eventpool auf 65536 erhöht (Flush-Syncs verzerren sonst).

### Baselines (rows=1, DFlash aus)

| Lauf | tok/s | ms/tok | Hit | Bemerkung |
|---|---|---|---|---|
| clean | 56,5 | 17,7 | 88,2 % | |
| PERF=host | 54,6 | 18,3 | 88,7 % | 783 Launches/tok, 1,9 µs/Launch = 1,47 ms/tok Host (8 %), 40 Syncs gesamt |
| SEGPROF | 55,0 | 18,2 | 86,7 % | Segment-Summe = Wall |
| PERF=1 (Kernel-Timer) | 20,3 | 49,3 | 87,3 % | **stark verzerrt** (s.u.) |

### Segmentanteile (SEGPROF, ms/tok, % der Segment-Summe)

| Segment | ms/tok | % |
|---|---|---|
| attn_block (GDN/QSA inkl. Projektionen) | 5,47 | 30,1 |
| moe_doorbell (Publish + W13/W2 decode + Wait/Spin) | 4,01 | 22,1 |
| engine_lmhead (fused FP8-Argmax) | 2,80 | 15,4 |
| engine_tail + tail_end (Host/Syncs/Inter-Token-Lücken) | 1,96 | 10,8 |
| HC-Segmente gesamt (pre_attn .32, inject_attn .96, pre_mlp .80, post_inject .89) | 2,97 | 16,3 |
| shared_router | 0,94 | 5,2 |
| final_hc_lmhead | 0,01 | 0,1 |

### Kernel-Timer-Verzerrung (wichtig)

Per-Kernel-Timing (`PERF=1`) läuft bei **20,3 statt ~56 tok/s**: 2 Events je
Launch + Flush-Syncs alle 4096 Launches (8192er-Pool) → Host bei
10 µs/Launch, GPU-Takt-/Queue-Hunger, GPU-Summe 32,8 ms/tok statt real
~16 ms. Relative Buckets (other/GEMV-dense 45 %, HC 23 %, MoE 15 %,
Argmax 8,6 %) sind nur qualitativ brauchbar; absolute µs nicht. Für
Kernel-Einzelzeiten Mikrobenchmarks (Burst-Timing) oder Segment-Timing
verwenden. `SMALLTIDE_QWEN4_PROFILE=1` (Sync pro Segment) ist aus
demselben Grund nicht für quantitative Aussagen geeignet.

### Doorbell (clean, `SMALLTIDE_DOORBELL_PROF=1`, 59,2 tok/s Lauf)

Gesampte Schritte (alle 16 seq): Coordinator-Gesamtzeit 10,8–13,7 ms/Token,
davon `cpu_moe` typ. 0,3–1,7 ms (Ausreißer 4,4 ms bei 82 Pairs),
`wait_gpu` 9–12 ms (CPU wartet auf GPU-Publikation). Pairs/Token 2–82,
CPU-Kosten ~55–70 µs pro uniquem Miss-Experiment. Bei 87–89 % Hit-Rate ist
der Decoder GPU-gebunden; die sichtbare Stallzeit steckt im
`moe_doorbell`-Segment (Publish-Quantisierung + kurze Overlap-Fenster +
Wait-Spin), nicht in der reinen CPU-Rechenzeit. Overlap-Fenster zwischen
Publish und Wait ist bei rows=1 nur der Shared-Down-Kernel (D3-Adresse).

### LM-Head (eigenständiger Mikrobenchmark, `bench/rdna4/lmhead_bench.hip`)

Echte Shapes (vocab 151936 × 2048 FP8 = 311 MB), Burst-Timing, CPU-Check OK:
**1,69 ms = 184 GB/s effektiv** (rows=1), rows=4 praktisch gleich (1,55 ms).
In der Engine gemessen 2,80 ms (Takt-/Queue-Zustand, kalte Caches).
Chunk-Geometrie 64/128/256 ändert ±3 % — der Kernel ist latenzgebunden
(serielle Zeilen-Schleife pro Warp + `wave32_sum` je Zeile), nicht
grid-gebunden. Zielgröße für eine Neufassung: ≥250 GB/s ≈ 1,24 ms →
~9 % End-to-End bei rows=1.

### DFlash2

Clean (384 tok): 57,6 tok/s, AL=1,90 (126 Steps, 114/203 Drafts) — auf
diesem Prompt nur marginal über rows=1 clean (56,5). Segment-Profil mit
DFlash ist nur eingeschränkt interpretierbar (Drafter-Forwards ohne Marks
landen im tail_end-Segment); für D2/D3-Messungen Drafter-Marks nachrüsten.

### Prefill (`--bench-prefill 4096`, Kernel-Timer an)

Cold 501 tok/s, warm 582 tok/s. GPU-Kernel-Summe (cold+warm) 7,74 s vs.
Wall 15,21 s → **nur ~51 % GPU-Busy**; Host-Syncs pro Chunk (Route-D2H +
TideLM-Planung im nicht-residenten Pfad) dominieren. Größte GPU-Kernel:
`moe_w2_grouped_wmma_m64` 1,95 s, `gemm_fp8_rows_wmma_x16` 1,43 s,
`qwen4_qsa_attn_split` 1,10 s (skalarer HIP-Pfad; CUDA hat WMMA-Prefill),
`gemm_fp8_rows_wmma_x16_m64` 1,08 s, `moe_w13_grouped_wmma_m64` 0,89 s,
`qwen4_gdn_recurrent` 0,46 s (skalar seriell; CUDA: Chunked-WY).

### Schritt-0-Fazit (Prioritäten danach)

1. **LM-Head-Argmax-Kernel** (15 % eines Tokens, Standalone-Messlatte da).
2. **Attn-Block dichte GEMVs** (30 %; `gemv_multi`/`gemv_fp8` rows=1-Pfade je Projektion aufschlüsseln).
3. **moe_doorbell-Segment zerlegen** (Seg-Marks um Publish/Wait oder D2/D3-Experimente).
4. **Prefill-Host-Syncs** (GPU 51 % busy).
5. Inter-Token-Hostlücken (~11 %) — AutoGraph mit reduzierten Updates oder Async-Readback.

### LM-Head-Optimierung (P1 #0, umgesetzt 2026-12-19)

Varianten-Mikrobench `bench/rdna4/lmhead_variants.hip` (Burst-Timing,
rows=1/4/8, Token-Vergleich gegen Baseline-Kernel):

| Variante | rows=1 | rows=4 | rows=8 |
|---|---|---|---|
| Baseline (seriell) | 1674 µs / 186 GB/s | 1544 µs | 2439 µs |
| Prefetch nächste Zeile | 1609 µs | 1462 µs | 2338 µs |
| **Interleave V=2** | **1051 µs / 296 GB/s** | **1076 µs** | 1663 µs |
| Interleave V=4 | 1232 µs | 1267 µs | **1417 µs** |
| Interleave V=8 | 1592 µs | 1652 µs | 1963 µs |

Tokens in allen Varianten identisch zur Baseline; Wertdifferenz rows=1:
0 (bitidentisch), rows≥4: ≤7,5e-9 (Fast-Math-Umordnung). Umgesetzt:
`lmhead_argmax_rows_impl<V>` (HIP + CUDA-Parität), Dispatch V=2 für
rows≤4, V=4 für rows≥5. X wird einmal geladen und V-mal wiederverwendet;
FMA-Akkumulationsreihenfolge pro Zeile unverändert.

Verifikation im portierten Kernel (`lmhead_bench.hip`, CPU-Check):
rows=1: 1060 µs OK, rows=4: 1071 µs OK, rows=8: 1505 µs OK.

E2E (SegProf, gleiche Instrumentierung, greedy 384 tok, DFlash aus):
`engine_lmhead` 2,80 → 1,72 ms/tok (−39 %), Decode 55,0 → 58,6 tok/s.
Clean-Lauf danach: 62,2 tok/s (Run-Varianz bei Residency 49–62 tok/s
beachten). Textgleichheit E2E ist wegen inhärenter Engine-
Nichtdeterministik (Expert-Adapt-Timing; auch gleiche Binary divergiert
lauf-zu-lauf) kein geeigneter Paritätsbeleg — der Mikrobench-Vergleich
gegen CPU-Referenz bzw. Baseline-Kernel ist es.

### Segment-Zerlegung Schritt 0b (2026-12-19, SEGPROF rows=1, 384 tok)

Feinere Marks: `attn_core` (nach In-Projektionen bzw. nach QSA-Indexer),
`qsa_idx`, `moe_overlap` (nach Publish, vor Dispatch), `moe_wait` (vor
Wait-Scatter). Zwei Läufe (Pinning an/aus & Variantenrauschen), ms/tok:

| Segment | Lauf K (Pin) | Lauf L (kein Pin) |
|---|---|---|
| attn_block (= Projektionen) | 4,31 (21,5 %) | — |
| attn_core (GDN conv/recurrent bzw. QSA attn+out) | 1,62 (8,1 %) | — |
| qsa_idx | 0,26 (1,3 %) | — |
| moe_doorbell (Publish-Kernel) | 1,03 (5,1 %) | 0,68 |
| moe_overlap (Shared-Down + Hit-MoE-Dispatch) | 3,69 (18,4 %) | 2,44 |
| moe_wait (Spin + Scatter) | 1,86 (9,2 %) | 1,73 |
| engine_lmhead (nach Interleave) | 1,70 | — |
| HC gesamt / shared_router | ~2,9 / 0,62 | — |
| Inter-Token (tail_end+engine_tail) | ~1,77 | — |

Befunde:

- **Attn-Projektionen (21,5 %) dominieren den Attn-Block**, Kern nur 8,1 %.
  Nächster Kandidat: dense FP8-GEMV rows=1 (`gemv_multi`/`gemv_fp8_e4m3`)
  — gleiches Latenzmuster wie LM-Head (x-Wiederverwendung über Zeilen).
- **Publish-Kernel ~17–26 µs/Layer** für ~2,5 KB PCIe-Stores + Release —
  Latenz der System-Atomics/PCIe-Schreibsichtbarkeit, kein Durchsatz.
- **moe_wait ~43–46 µs/Layer** ist miss-getrieben: bei 98,9 % Hit-Rate
  (Konfiguration mit 14,5-GB-Expert-Pool, allerdings durch VRAM-Spilling
  konfundiert: 39 tok/s) fällt er auf ~17 µs/Layer. CPU-Pinning
  (`SMALLTIDE_CPU_PIN`) ist ohne messbaren Effekt (43,1 vs. 46,4 µs).
  Das Overlap-Fenster (Hit-MoE) beträgt nur ~61–92 µs/Layer; CPU-Missjobs
  (~55–70 µs/Expert) passen bei ≥2 Experten/Layer nicht mehr hinein.
  D2 (Sleep-Strategien) adressiert davon nur die Detektionslatenz;
  größerer Hebel wäre längeres Overlap-Fenster oder schnellere
  Coordinator-Jobs — beides P2.

### GEMV-Varianten (Attn-Projektionen, geprüft und verworfen)

Mikrobench `bench/rdna4/gemv_variants.hip` (FP8, k=2048, Burst-Timing,
CPU-Check über alle Zeilen, maxdiff ≤8,4e-9):

| Rows | Baseline | U4 (4 Chunks upfront) | Interleave2 | Interleave4 |
|---|---|---|---|---|
| 10288 | 33,7 µs | 31,4 µs | 44,0 µs | 53,9 µs |
| 4096 | 17,0 µs | 17,8 µs | 20,5 µs | 28,5 µs |
| 2048 | 14,9 µs | 7,0 µs | 7,2 µs | 7,8 µs |

Befund: Die Produktions-Baseline ist standalone bereits stark
(wiederholte Läufe profitieren von Cache/Takt); Interleaving (x-Reuse)
ist hier **langsamer** (Registerdruck), U4 nur bei kleinen Row-Zahlen
besser, bei 4096 schlechter. Keine Portierung. Die Differenz zur
In-Engine-Segmentzeit (Attn-Projektionen ~108 µs/Layer) ist damit
Umgebung (Cache-Verdrängung durch Expert-Streaming, Taktzustand,
Host-Gaps), nicht Kernel-Basisgeschwindigkeit — weiterer Hebel dort
wäre Queue-Sättigung (AutoGraph mit weniger Updates), kein neuer GEMV.

### D2: Doorbell-Wait-Sleep-Strategien (geprüft, Ist-Wert optimal)

SegProf-Vergleich (`moe_wait` µs/Layer, gleiche Konfiguration sonst):

| Variante | moe_wait µs/Layer |
|---|---|
| Busy-Poll (kein s_sleep) | 57,2 |
| **`s_sleep(2)` (Ist)** | **43–46** |
| `s_sleep(16)` | 62,6 |

Busy-Poll verschlechtert durch PCIe-Polling-Last (konkurriert mit
Ring-Traffic), größere Sleeps durch Detektionslatenz (~1 µs/Einheit).
`SMALLTIDE_CPU_PIN=0/1` ohne Effekt (43,1 vs. 46,4 µs). D2 damit
abgeschlossen; verbleibender Wait ist echte CPU-Miss-Arbeitszeit
innerhalb des Overlap-Fensters (s. Zerlegung oben).

### MoE-Decode-Varianten rows=1 (geprüft, keine Portierung)

SegProf `moe_overlap` µs/Layer (geteilte x-Loads für Gate+Up):

| Variante | µs/Layer | Anmerkung |
|---|---|---|
| v2 (Ist, `moe_w13_decode`) | 61–92 (Streuung über Läufe) | Default |
| v3 (`decode3`, LDS-Staging, 4 Rows/Warp) | 112,8 | langsamer, verworfen |
| v4 (`decode4`, dot2-Paar wie v2-Grid) | 94,3 | neutral, kein Gewinn |

Beide Varianten bleiben env-gated im Code (`SMALLTIDE_MOE_V3`/`_V4`,
Default aus = v2). Die Compiler-CSE der x-Loads im dot2-Paar bringt
offenbar nichts Neues; v3s LDS-Staging kostet mehr als es spart.

### HC Down+Inject Interleave-2 (umgesetzt 2026-12-19, HIP + CUDA-Fallback)

Varianten-Bench `bench/rdna4/hc_down_variants.hip` (Burst-Timing, unter
`-ffast-math` gemessen bitidentisch zur Produktion, maxdiff=0; die
Quell-Gruppierung der Warp-Partialsummation weicht bei rows 2–4 von den
Templates ab): Interleave-2 (Block rechnet 2 Output-Zeilen,
x einmal geladen) schlägt Produktion bei rows≥2:

| rows | Produktion (µs) | Interleave-2 (µs) |
|---|---|---|
| 2 | 7,6 | 6,7 |
| 3 | 12,9 | 8,8 |
| 4 | 19,4 | 11,6 |
| 5 | 18,4 | 13,3 |
| 6 | 21,7 | 15,5 |
| 7 | 26,5 | 17,4 |
| 8 | 50,7 | 18,8 |

rows=1 bleibt beim Template-Pfad (Interleave dort minimal langsamer).
Portiert als `hc_down_inj_pair_hip` / `hc_down_inj_pair` mit Guard
(rows≥2, gerade n_down/n_inj; CUDA nur im Nicht-WMMA-Fallbackpfad).
Verifiziert: `hc_down_bench` CPU-Check rows=1..8 OK (rows=4: 12,7 µs,
rows=8: 23,3 µs im Produktions-Kernel); E2E DFlash2- und rows=1-Läufe OK.

Nebenbefund: `hc_inject_f32` standalone nur 0,5 µs (norm+shared) — das
~22-µs/engine-Segment ist Submission-/Queue-Latenz, keine Kernelarbeit.
Keine Optimierung möglich/sinnvoll auf Kernel-Ebene.

### Publish-Mikrobench + Inter-Token-Sync-Audit (2026-12-20)

`bench/rdna4/publish_bench.hip` (generiert via `gen_publish_bench.py` aus
dem Produktions-Kernel; gemapptes coherent Ring-Layout wie Backend,
Burst-Timing):

| Fall | Produktion | Relaxed | Plain | ohne Quantize |
|---|---|---|---|---|
| rows1_nomiss | 3,13 µs | 1,84 | 1,79 | 1,74 |
| rows1_miss1 | 3,38 | 3,14 | 3,14 | 1,80 |
| rows1_miss8 | 3,24 | 3,00 | 2,90 | 1,65 |
| rows8_nomiss | 3,54 | 3,22 | 3,14 | 2,18 |
| rows8_mixed | 5,09 | 4,73 | 4,59 | 1,95 |

Der Publish-Kernel selbst kostet 3–5 µs (Quantize-Anteil ~1,6–3,1 µs,
Release-Flush nomiss ~1,3 µs) — sein Engine-Segment (17–26 µs) ist
überwiegend Queue-/Event-Latenz. Eine gelockerte Release-Semantik
würde ≤1,3 µs/Layer (<0,5 %/Token) bringen, gefährdet aber die
CPU-Sichtbarkeit der Quantize-Stores — **nicht umgesetzt**.

Sync-Audit (greedy rows=1, PERF=host, 384 tok):

| Konfiguration | tok/s | Syncs/tok |
|---|---|---|
| Basis (Ring+Doorbell) | 54,6 | 0,1 |
| `MAPPED_RING=0` (D2H-Fallback) | 44,3 (−19 %) | 1,1 |
| `DOORBELL=0` (2-Pass-Rescue) | 38,8 (−29 %) | 0,0* |

*Rescue-Pfad synchronisiert über Events/Kopierpfade außerhalb des
`sync_stream`-Zählers; tok/s ist der Beleg.

Statische Karte des Greedy-Decodes: genau ein GPU-Wartepunkt pro
Token (`ring_poll_tokens`: Event-Query-Spin auf `route_ready_event`,
kein Stream-Sync) plus Koordinator-Finish (`wait_step_done`, spin auf
gemappter Sequenznummer). Restlücke (`engine_tail` ~0,8–1,0 ms) ist
Host-Turnaround (Detokenize/Stream-Print/Next-Launch) nach dem
LM-Head-Readback — strukturell nötig, da das nächste Token vom
gelesenen Token abhängt. Kein weiterer Niedrigaufwand-Hebel; AutoGraph
würde den Turnaround nur bei <150 Updates/Token schlagen (gemessen
neutral bei ~580).

### Review-Fixwelle (2026-12-20, nach Code-Review der Branch-Commits)

Behoben: unbegrenztes Wachstum der `ARG_SIZES`-Registry (Drain jetzt in
`p()` selbst, wie in der CUDA-Vorlage); HIP-`set_segment_timing(false)`
baut den Timer jetzt ab (vorher blieb `has_timers` für den Prozess wahr
und deaktivierte AutoGraph-Deferral dauerhaft); `seg_mark`-Lock wird vor
dem Flush freigegeben (kein Selbst-Deadlock mit `SMALLTIDE_SEGTIME_KERNELS`)
und `refresh_has_timers` lockt sequentiell statt verschränkt; Exec-Updates
und -Evictions synchronisieren jetzt per Event (recordet direkt nach dem
Launch; Stream-Sync-Fallback) statt gar nicht — ein reiner Stream-Sync
kostete messbar ~15 % tok/s im Graph-Betrieb, das Event steht bei
54,9/51,9 tok/s (Graph-on, 192 tok, im historischen Band 47,7–54,8);
Flush an `destroy_stream`/`free_pinned`/`vmm_map`/`vmm_unmap`;
Eager-Flush propagiert `launch_raw`-Fehler statt sie zu schlucken;
Capture-Refcount statt Store(0/1) und `flush_all` vor GLOBAL-Capture;
Drop flusht und synct vor dem Zerstören; Hash-Kollision-Ersatz zerstört
das alte Exec; Launch-Statistiken werden einmalig am Issue-Punkt gezählt;
CUDA-HC-Pair-Guard um Launch-Geometrie (`gridDim.y==1 && blockDim.x==256`)
ergänzt; CUDA-Segmentpool 4096→65536; Env-Parsing für
`SMALLTIDE_DOORBELL_VRAM_MC`/`SMALLTIDE_MOE_V4` akzeptiert
0/false/off/no. Publish-Bench-Fall `rows1_miss1` korrigiert (echter
1-Miss-Fall: 3,32 µs Produktion, Quantize ≈1,5 µs — Schlussfolgerung
unverändert).

**Fix-Welle 2 (2026-12-20):** übrige Review-Restpunkte #1–#5 — Doku-Wortlaut
zur HC-Parität präzisiert (gemessen bitidentisch unter `-ffast-math`,
Quell-Gruppierung differiert bei rows 2–4); Drop synct alle Streams vor
Destroy expliziter Graphen; CUDA-HC-Hostwahl nutzt den WMMA-Launch nur,
wenn dessen Kernel-Guard (`gridDim.x < n_down`) auch greift; Segment-Pool
bucht nur das fertige Präfix (Binary-Search über Event-Query, Sync nur
noch als Fallback) statt bei jedem Poolzyklus den Stream zu drainieren —
SegProf über 384 Token (Pool ~2× durchlaufen) mit korrekten Zählungen
(x15320 = 383×40) und unveränderten Segmentwerten; Exec-Sync trackt alle
Launch-Streams (Event deckt nur den letzten ab; >5 Streams → alle
Backend-Streams synchen). Graph-on nach der Welle: 55,3 tok/s (384 tok).

### Bench-Suite A/B (2026-12-20, Server-Modus, Qwen4/DFlash2)

Baseline-Binary aus `b6699a8` vs. Branch-HEAD, je Workload Server-Restart,
alternierende Reihenfolge (AB/BA), festes `--seed-salt ab1`,
`bench/bench.py` Defaults (temp 0,6; prose/code/edit/random: Warmup+3×1024 tok;
mario/angry-birds: 1×8192 One-Shot). Skript: `bench/rdna4/run_ab.ps1`,
Rohdaten: `results/ab_<workload>_<base|cand>.json` (gitignored).

| Workload | Decode base | cand | Δ% | TTFT Δ% | Verify ms (base→cand, Median der Runs) |
|---|---|---|---|---|---|
| prose | 60,3 | 60,3 | −0,0 | +1,1 | 25,0 → 24,1 |
| code | 96,6 | 98,7 | +2,2 | +4,8 | 31,5 → 32,2 |
| edit | 148,6 | 155,6 | **+4,7** | −2,6 | 42,7 → 42,0 |
| random | 73,8 | 62,9 | −14,7 | −0,4 | 29,8 → 30,4 |
| mario (1 Run) | 117,2 | 103,7 | −11,5 | −4,0 | 35,7 → 37,7 |
| angry-birds (1 Run) | 122,6 | 116,1 | −5,3 | +3,5 | 39,4 → 40,2 |

Ehrliche Einordnung: Die Suite ist sampled (temp 0,6, serverseitig
unseeded) — Inhalte, Stop-Längen und DFlash-Acceptance divergieren
zwischen den Binaries (tok/step z. B. random: 1,9–3,1 base vs. 2,1–2,2
cand; mario: 5149 vs. 6974 Output-Tokens). Negative Ausreißer bei
random/mario/angry-birds sind damit **kein** Regressionsbeleg:
`verify_ms` (der inhaltunabhängigere Wert) liegt überall im ±6 %-Band.
Der stabilste Workload (edit, Acceptance ~7 tok/step auf beiden Seiten)
zeigt +4,7 % Median und −2,6 % TTFT. Für eine engere Messung wäre ein
Greedy-Lauf (`--temperature 0`) nötig. Primärbeleg für die einzelnen
Optimierungen bleiben die Kernel-/Segmentmessungen oben.

**Greedy-Nachtrag (temp 0, Seed 42, `ab0_*.json`, gleiche Methodik):**

| Workload | Decode base | cand | Δ% | TTFT Δ% | Verify ms base→cand |
|---|---|---|---|---|---|
| edit | 145,0 | 147,1 | +1,4 | +0,7 | 43,3 → 40,7–44,2 (Median ~42) |
| prose | 59,9 | 63,2 | +5,6* | −6,0 | 24,0 → 23,9 |
| mario (1 Run) | 134,2 | 115,9 | −13,6* | −3,4 | 36,8 → **33,0** |

*prose/mario: Acceptance-/Inhaltsdivergenz dominiert die tok/s-Differenz
(prose-Kandidat-Run2: 220 tok/s bei 7,61 tok/step Ausreißer; mario:
5,58 vs. 4,37 tok/step bei divergenten Inhalten trotz Greedy —
Residency-Nichtdeterministik). Pro Verify-Schritt ist der Kandidat
überall gleichauf oder schneller; edit (stabilste Acceptance) bestätigt
den positiven Trend (+1,4 % Median, TPOT −1,4 %). Kein Regressionsbeleg
in irgendeinem Workload; die Suite kann Effekte <5 % weiterhin nicht
sauber auflösen.

### Statistik-Läufe (7 gepaarte Runs, greedy, 2026-12-20)

Methodik: je Workload 7 gemessene Runs + 1 Warmup je Binary
(`run_ab.ps1 -Greedy -Runs 7`, Auswertung `bench/rdna4/ab_stats.py`).
Gepaart über den Run-Index (gleiche Prompts/Seeds). Pro Metrik:
Median der Paardifferenzen, Vorzeichentest (exakt, binomisch, zweiseitig)
und exakter Sign-Flip-Permutationstest auf die mittlere Differenz
(2⁷=128, kleinstmöglicher p-Wert 0,016).

| Workload | Metrik | Median base→cand | Median-Diff | Zeichen +/7 | sign_p | perm_p |
|---|---|---|---|---|---|---|
| edit | decode tok/s | 147,2→154,1 (+4,7 %) | +1,7 % | 7/7 | 0,016 | 0,016 |
| edit | verify ms | 43,0→39,6 (−7,8 %) | −7,8 % | 0/7 | 0,016 | 0,016 |
| edit | ttft ms | 3123→3158 | +1,1 % | 5/7 | 0,453 | 0,375 |
| prose | decode tok/s | 62,2→65,1 | +6,5 % | 4/7 | 1,000 | 0,594 |
| prose | verify ms | 24,1→24,2 | −1,0 % | 3/7 | 1,000 | 0,828 |
| mario | decode tok/s | 105,0→117,7 | +5,9 % | 4/7 | 1,000 | 0,781 |
| mario | verify ms | 33,0→32,5 | −4,1 % | 3/7 | 1,000 | 0,375 |

Befund:

- **edit: signifikant.** Alle 7 Paare schneller im Decode *und* alle 7
  mit kürzerem Verify (keine Überlappung der Ranges: base verify
  42,6–44,6 ms vs. cand 39,0–40,9 ms). Beide Tests am Signifikanzminimum
  für n=7. TTFT neutral.
- **prose/mario: keine signifikante Differenz** (alle p ≥ 0,375),
  Punktschätzer durchweg zugunsten des Kandidaten, aber
  Acceptance-Streuung (Ausreißer bis 170 bzw. 154 tok/s) dominiert.
- **Keine Regression irgendwo**: kein Workload/Metrik-Kollektiv mit
  signifikant negativem Vorzeichen; gepoolt `verify_ms` 15/21 Paare
  zugunsten Kandidat (zweiseitig p≈0,08 über alle Workloads).

Damit ist der Suite-Level-Claim „schneller ohne Regression" für edit
statistisch belegt; für prose/mario bleibt er Punktschätzung ohne
Signifikanz — konsistent mit den Kernelmessungen (Verify-Pfad profitiert
von LM-Head/HC-Interleave, Acceptance-Rauschen überdeckt es dort).

## 5. Verworfene Hypothesen

- „Template-Spezialisierung rows 5–8 ist schneller" — widerlegt (§1).
- „HIP-AutoGraph gibt automatisch die 720 Launch-Kosten zurück" — ohne
  Update-Reduktion neutral (§3); SetParams ist hier kein Gratis-Ersatz.
- „Per-Launch-Event-Timing misst Kernelzeit" — misst Host-Launch-Latenz
  mit; Burst-Timing verwenden.
