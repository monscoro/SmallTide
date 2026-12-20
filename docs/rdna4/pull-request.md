# PR draft: RDNA4/HIP runtime optimizations for the Qwen4 path (RX 9060 XT)

> Entwurf — vor dem tatsächlichen PR noch Rebase auf den dann aktuellen
> `origin/main` (Stand dieser Dokumentation: v0.4.2) und Fokus-Commits
> nach Wahl. Messmethodik/Reproduktion: [`README.md`](README.md),
> alle Messwerte inkl. verworfener Hypothesen: [`benchmark-results.md`](benchmark-results.md).

## Summary

Native HIP-Optimierungen für den Qwen4-Inferenzpfad, gemessen auf einer
Radeon RX 9060 XT 16 GB (`gfx1200`, RDNA4). Ziel des Branches: höherer
Decode-Durchsatz und niedrigere Verify-Latenz ohne Funktions- oder
Numerikänderung, plus Instrumentierung, die künftige Optimierungen
messbar macht.

### Optimierte Kernel

- **LM-Head-Argmax Interleave** (V=2 bei rows≤4, V=4 bei rows≥5; HIP + CUDA):
  x wird einmal geladen und über mehrere Vocab-Zeilen wiederverwendet.
  Standalone 1674→1051 µs (186→296 GB/s effektiv), Engine-Segment
  2,80→1,72 ms/Token. Tokens identisch zum bisherigen Kernel
  (CPU-referenzgeprüft; FMA-Gruppierung je Zeile unverändert).
- **HC Down+Inject Interleave-2** (rows≥2, HIP + CUDA-Fallback):
  zwei Output-Zeilen je Block, x-Reuse. rows=4: 19,4→11,6 µs,
  rows=8: 50,7→18,8 µs, gemessen bitidentisch unter `-ffast-math`.
- **HC rows≥5 generisch statt Template-Spezialisierungen** — die Templates
  waren auf gfx1200 2–5× langsamer (gemessen), jetzt entfernt mit
  Verweis auf die Messdaten.
- **Doorbell-VRAM-Miss-Counter**: `qwen4_doorbell_publish` spiegelt
  `miss_count` nach `desc+4092` (gleiche Konvention wie der fused Router-
  Pfad); `wait_scatter` beendet Null-Miss-Layer jetzt mit 0 PCIe-Reads auf
  *allen* Pfaden (vorher 1 volatile Read/Layer im unfused/rows=1-Pfad).
  Kein zusätzlicher Launch/Readback, Sequenzprotokoll unverändert;
  abschaltbar per `SMALLTIDE_DOORBELL_VRAM_MC=0`.

### HIP-AutoGraph (neu, opt-in: `SMALLTIDE_HIP_GRAPH=1`, Default aus)

Das HIP-Backend hatte kein AutoGraph; ~780 Kernel-Launches/Token liefen
eager. Der Branch bringt das CUDA-Muster als HIP-Implementierung
(deferred Launches mit kopierten Argumentwerten, manuelle HIP-Graphen,
Replay via `hipGraphExecKernelNodeSetParams`). Stream-Capture funktioniert
auf ROCm 7.2/Windows — entgegen der AMD-Tutorial-Aussage (Beleg:
`bench/rdna4/graph_capture_smoke.hip`). E2E ist bisher neutral
(~580 SetParams/Token), daher bewusst opt-in, mit AutoGraph-Statistiken in
Trait und CLI als Kontrollinstrument.

### Instrumentierung & Härtung

- `seg_mark`-Segmentierung im Qwen4-Forward (`SMALLTIDE_QWEN4_SEGPROF=1`):
  Tokenzeit zerlegbar (Attn-Projektionen, MoE/Doorbell, LM-Head, Host-Gaps).
  Methodenbefund: Per-Kernel-Timer verzerrt auf HIP/WDDM massiv
  (20 statt 56 tok/s) — dokumentiert.
- Doorbell-/MoE-Experimente env-gate hinterlegt und verworfen dokumentiert
  (Sleep-Varianten, MoE-Decode v3/v4).
- Nach zwei Code-Review-Wellen behoben u. a.: unbegrenztes Wachstum der
  Argumentgrößen-Registry (Leak im Default-Pfad), Exec-Updates ohne
  Sync (jetzt Event-basiert, mit Multi-Stream-Tracking), fehlender
  Timer-Teardown (deaktivierte dauerhaft AutoGraph-Deferral), Flush-Bypässe
  bei Stream-/Buffer-Teardown, geschluckte Launch-Fehler, CUDA-
  Launchgeometrie-Guard (exotische `n_down`/`n_inj`-Shapes).
- 6 reproduzierbare Mikrobenchmarks + A/B-/Statistik-Skripte unter
  `bench/rdna4/`.

## Benchmark results (RX 9060 XT, Qwen4-35B-A3B-NVFP4)

Server-Modus (`bench/bench.py`), Baseline = Basis-Commit `b6699a8`,
gepaart über Run-Index, alternierende Reihenfolge, feste Seeds.
**Statistik-Setup: 7 gemessene Läufe + 1 Warmup je Binary und Workload,
greedy** (temp 0, seed 42); exakter Vorzeichentest + exakter Sign-Flip-
Permutationstest auf Paardifferenzen (`bench/rdna4/ab_stats.py`).

| Workload | Decode base → cand | Verify-Schritt base → cand | Signifikanz |
|---|---|---|---|
| **edit** | 147,2 → 154,1 tok/s (**+4,7 %**) | 43,0 → 39,6 ms (**−7,8 %**) | **p = 0,016** (beide Metriken, 7/7 Paare positiv, Verify-Ranges disjunkt) |
| prose | 62,2 → 65,1 tok/s | 24,1 → 24,2 ms | n. s. (Acceptance-Streuung) |
| mario | 105,0 → 117,7 tok/s | 33,0 → 32,5 ms | n. s. (Acceptance-Streuung) |

**Keine signifikante Regression** in irgendeinem Workload/Metrik-Kollektiv;
gepoolt `verify_ms`: 15/21 Paare zugunsten des Kandidaten.
Eine zusätzlich gefahrene sampled Suite (6 Workloads, temp 0,6) bestätigt
die Richtung (edit +4,7 %, code +2,2 %, prose ±0 %); ihre negativen
Ausreißer (random, mario One-Shot) sind Acceptance-/Inhaltsdivergenz,
kein Speed-Beleg (Einordnung in `benchmark-results.md`).

Primärbeleg für die Einzeloptimierungen sind die Kernel-/Segmentmessungen
(Suite kann Effekte <5 % nicht auflösen).

## Numerics / behavior

- LM-Head und HC-Interleave: Token-Ausgaben gegen CPU-Referenz bzw.
  Baseline-Kernel identisch; FMA-Reihenfolge je Ausgabeelement unverändert
  (LM-Head rows≥4 unter `-ffast-math` ≤7,5e-9 Wertabweichung bei
  identischem Token-Index, HC rows≥2 im Bench bitidentisch).
- Doorbell-Pfade: gleiche Sequenznummern, gleiche CPU-Protokollabfolge;
  der VRAM-Spiegel wird von jedem Publish unbedingt geschrieben
  (keine Wiederverwendung alter Counts).
- E2E-Suite auf beiden Binaries durchgängig lauffähig (inkl. DFlash2,
  Greedy und Sampled); Engine ist auch ohne diese Änderungen leicht
  nichtdeterministisch (Residency-Adaptation) — Parität daher
  kernel-seitig geprüft, siehe Methodik.

## Testing done

- 6 Mikrobenchmarks mit CPU-Referenzchecks (HC rows 1–8, LM-Head rows 1/4/8,
  GEMV, Publish, HC-Inject, Capture-Smoke).
- E2E: greedy/samplede Suite über 6 Workloads × 2 Binaries + 7-Run-
  Statistikserie, jeweils serverbasiert, Ergebnisse in `results/ab*.json`
  (gitignored) und `docs/rdna4/benchmark-results.md`.
- `cargo check`/`cargo test -p smalltide-backend-hip -p smalltide-core`
  grün; Release-Builds beider Binaries über den Branch-Verlauf mehrfach.

## Follow-ups (bewusst nicht enthalten)

- AutoGraph-Update-Reduktion (`pos` in Device-Parameterblock), danach
  Default-an-Entscheidung neu bewerten.
- Prefill-Host-Syncs (GPU nur ~51 % busy bei 4096-Tok-Prefill).
- Kostenbasierte Expert-Residency (Phase H).
- ISA-/VGPR-Evidenz über Linux-ROCm (`rocprofv3`).
