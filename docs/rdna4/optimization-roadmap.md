# RDNA4 Optimierungs-Roadmap (SmallTide HIP, gfx1200)

Priorisierung nach Messdaten dieser Studie (siehe `benchmark-results.md`).
Jeder Punkt ist eine Hypothese, bis er isoliert gemessen ist. Reihenfolge
darf durch neue Profiling-Daten kippen.

## Erledigt auf diesem Branch

- **Schritt 0 Profiling** (2026-12-18): `seg_mark`-Segmentierung in Qwen4
  (`SMALLTIDE_QWEN4_SEGPROF=1`) + Doorbell-/Host-/Prefill-Messungen.
  Ergebnis und Prioritäten s. `benchmark-results.md` §6. Wichtigster
  Methodenbefund: Per-Kernel-Timer verzerrt auf HIP/WDDM massiv
  (20 statt 56 tok/s) — Segment-Timing + Burst-Mikrobenchmarks verwenden.

- **P1a Doorbell VRAM-Miss-Counter** (`SMALLTIDE_DOORBELL_VRAM_MC`, Default an):
  unfused Pfad spiegelt `mc` nach `desc+4092`; CUDA-Parität. Kein zusätzlicher
  Launch/Readback. E2E neutral-validiert.
- **P1 HC rows≥5**: Template-Spezialisierungen entfernt (2,8×/1,6× langsamer
  als generisch gemessen). Kommentar im Kernel verweist auf die Messung.
- **P1b HIP-AutoGraph** (`SMALLTIDE_HIP_GRAPH=1`, Default aus): funktioniert
  technisch (Capture/Replay auf Windows-HIP verifiziert), E2E-ergebnisneutral.
  Trait-Stats (`auto_graph_stats`) verdrahtet, Qwen4- und CLI-Ausgabe ergänzt.

## P1 (nächste Schritte, kleiner Hebel, klar messbar)

0. **LM-Head-Argmax-Kernel** (neu nach Schritt 0, ~15 % der Tokenzeit):
   Standalone 1,69 ms bei 184 GB/s, in Engine 2,80 ms. Ansatz:
   Software-Pipelining (nächste Zeile laden, während gerechnet wird) und/
   oder 2 Zeilen/Warp interleaved; Chunk-Geometrie ist egal (±3 % gemessen).
   Messlatte `bench/rdna4/lmhead_bench.hip`; Ziel ≥250 GB/s eff. im
   Mikrobench, danach E2E A/B. Numerik: Reihenfolge der FMA-Akkumulation
   pro Zeile unverändert lassen (bitnahe Parität bleibt prüfbar).

1. **Doorbell-Instrumentierung D2**: `s_sleep(2)`-Varianten (konstant/adaptiv)
   als env-Wahl im `wait_scatter` (HIP+CUDA), Messung über getrennte
   GPU-Wartezeit (Scatter-Latenz), nicht `wait_gpu` des CPU-Profillers.
   Metrik-Hygiene zuerst: Doorbell-Prof auf beiden Seiten getrennt ausweisen.
2. **HC WMMA Down+Inject (gfx1200)**: eigener Kernel nach dem Muster des
   vorhandenen `hc_up_mix_reduce_fp8_wmma` (16×16-WMMA, f16-A-Fragmente aus
   FP32-x on the fly, rows 4–8, grid.y-Split wie CUDA). Erfolgskriterium:
   schlägt generischen Pfad bei rows 5–8 in `hc_down_bench` um >20 %.
   Numerik: FP32-Akkumulation bleibt; A-Seite wird fp16-gerundet — daher
   Fehlerverteilung + Greedy-Sequenzvergleich gegen Baseline Pflicht.
3. **AutoGraph-Updates senken**: per-Layer-Tags in Qwen4-Forward (nur HIP
   zunächst, CUDA unverändert lassen bis eigener A/B) oder `pos`-Argumente
   in Device-Parameterblock auslagern. Ziel: <150 Updates/Token. Danach
   Default-an-Entscheidung erneut messen.

## P2 (größere Eingriffe, eigener Branch-Abschnitt je Punkt)

4. **MoE Work Counts (Phase C)**: gestartete vs. aktive Workgroups im
   grouped Dispatch zählen (GPU-Counter), dann Varianten B (kompakte Liste +
   exakter Count über `work[1023]`, Dispatch-Grid aus Host-Sync nur für
   Verify-Schritte außerhalb des Doorbell-Pfads messen) und C (Grid-Stride)
   gegeneinander. Persistente Queue (D) nur mit WDDM-TDR-Absicherung.
5. **NVFP4-Pipelining (Phase F)**: Prefetch-Tiefe 0–3 in
   `smalltide_moe_w13_grouped_wmma2`/`w2` als Template-Parameter; Auswahl per
   E2E, nicht per Occupancy. VGPR/Spills aus Compiler-Reports (Linux oder
   clang-Remarks) statt aus `llvm-objdump` auf Windows-`.hsaco`.
6. **Fehlende HIP-Kernel aus dem CUDA-Inventar**: GDN-Chunked-Prefill
   (`qwen4_gdn_chunk_wy/recur`), QSA-Prefill-WMMA, NVFP4-nativer MoE-Pfad.
   Vorher Prefill-Profiling: erst messen, ob Prefill auf gfx1200 überhaupt
   ein relevanter Anteil der Anwendungszeit ist.
7. **Doorbell-Overlap (D3)**: Abhängigkeitsgraph Publish→Wait; unabhängige
   Arbeit (shared down läuft bereits dazwischen) vollständig ausschöpfen.

## P3 (strategisch)

8. **Kostenbasierte Expert-Residency (Phase H)**: sichtbare Stallzeit
   `max(0, cpu_miss_time − overlap)` als Score; Vergleich gegen
   Frequenz-/LRU-Strategie bei gleicher Hit-Rate und bei gleicher Latenz.
   Stichproben-Messung, keine Pro-Layer-Syncs.
9. **VRAM-Bilanz (Phase I)**: Pool-/Scratch-Größen aus `state.rs` gegen
   tatsächliche Peaks; eingesparte MiB in zusätzliche residente Experten
   umrechnen. Pinned-Memory-Limits nicht ohne Stabilitätstest anheben.
10. **gfx1200-Autotuning (Phase K)**: nur für Kernel mit >15 % Varianten-
    Streuung; Offline-Profilschlüssel (Arch, Device, Treiber, HIP, Kernel-
    version, Modellformat); Fallback = heutige Konfiguration.
11. **Graph-Strategie festlegen**: Entweder AutoGraph mit reduzierten
    Updates zum Default machen oder explizite Capture um `forward_rows`
    als Alternative mit gemessenen Kosten (Capture funktioniert!).

## Messmethodik (verbindlich, Kurzfassung)

Vollversion: `benchmark-methodology.md`. Kernregeln: Burst-Timing statt
Per-Launch-Events; alternierende Baseline/Kandidat-Läufe; Median aus
mindestens 3 Läufen; greedy-Parität für alle Pfade ohne mathematische
Umordnung; Residency-/Hit-Raten der Läufe mitberichten (sonst ist tok/s
nicht vergleichbar).

## Bekannte offene Punkte / Risiken

- ISA-Evidenz (VGPR/Spills/WMMA-Nutzung) auf Windows nicht verfügbar —
  Linux-ROCm-Container oder Compiler-Resource-Reports beschaffen.
- `hipGraphExecKernelNodeSetParams`-Semantik (Werte kopiert?) empirisch
  nur über E2E-Parität abgesichert; Mikrotest mit wechselnden Argumenten
  in `bench/rdna4/` ergänzen, bevor Default-an diskutiert wird.
- AutoGraph-Collector kopiert Argumente: Kernel mit unbekannten
  Argumentgrößen (direkte `launch_raw`-Aufrufer ohne `p()`) fallen auf
  eager+flush zurück — korrekt, aber Run-Shape ändert sich; bei neuen
  Kerneln `p()` verwenden.
- Inkling2/GLM5-Pfade unter AutoGraph unverifiziert (lokal keine Gewichte).
