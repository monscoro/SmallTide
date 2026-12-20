# RDNA4/HIP-Optimierung — Ergebnisüberblick

Branch: `research/rdna4-native-hip-optimization` (Basis `b6699a8`, post-v0.3.9)
Zielhardware: AMD Radeon RX 9060 XT 16 GB (RDNA4, `gfx1200`, 32 CU, Wave32),
Ryzen 9 3900X (AVX2), 64 GB RAM, ROCm 7.2.60201 unter Windows/WDDM,
Treiber 32.0.32029.2010. Workload: Qwen4-35B-A3B-NVFP4, Profil `.env.qwen4`
(FP8-Dense/LM-Head, Expert-VRAM 8700 MB, DFlash2 an, elastischer KV-Pool).

Diese Datei ist der Einstieg. Details: [`benchmark-results.md`](benchmark-results.md)
(alle Messungen inkl. verworfener Hypothesen), [`architecture-audit.md`](architecture-audit.md),
[`hrx-loom-transfer-analysis.md`](hrx-loom-transfer-analysis.md),
[`optimization-roadmap.md`](optimization-roadmap.md),
[`benchmark-methodology.md`](benchmark-methodology.md).
Eine kopierfertige PR-Beschreibung liegt in [`pull-request.md`](pull-request.md).

## Kernergebnisse

### Kernel-Ebene (Mikrobenchmarks, Burst-Timing, CPU-referenzgeprüft)

| Optimierung | Vorher | Nachher |
|---|---|---|
| LM-Head-Argmax Interleave (V=2/V=4) | 1674 µs @ 186 GB/s | **1051 µs @ 296 GB/s** (rows=1), Token identisch |
| HC Down+Inject Interleave-2 (rows≥2) | rows=4: 19,4 µs · rows=8: 50,7 µs | **rows=4: 11,6 µs · rows=8: 18,8 µs**, bitidentisch gemessen |
| HC rows≥5: Templates entfernt | Templates 32–119 µs | generischer Pfad 12–57 µs (Templates waren 2–5× langsamer) |
| Doorbell-VRAM-Miss-Counter | 1 PCIe-Read/Layer (unfused, Null-Miss) | 0 PCIe-Reads auf allen Doorbell-Pfaden |

### Suite-Ebene (Server-Modus, `bench.py`, gepaart, s. Methodik unten)

- **edit (7 Läufe, greedy): signifikant schneller.** Decode-Median
  147,2 → 154,1 tok/s; Verify-Schritt 43,0 → 39,6 ms (−7,8 %), alle 7 Paare
  in beiden Metriken positiv, Verify-Bereiche disjunkt
  (42,6–44,6 vs. 39,0–40,9 ms), exakter Vorzeichen- und
  Permutationstest p = 0,016 (Minimum bei n=7).
- **prose/mario (7 Läufe, greedy):** Punktschätzungen +5,9 %/−4,1 %
  (Median-Differenzen), nicht signifikant (Acceptance-Streuung);
  **keine signifikante Regression in irgendeinem Workload oder Metrik**
  (gepoolt `verify_ms`: 15/21 Paare zugunsten des Kandidaten).
- Sampled Suite (temp 0,6, 6 Workloads): edit +4,7 %, code +2,2 %,
  prose ±0 %; negative Ausreißer (random/mario) sind
  Acceptance-/Inhaltsdivergenz, kein Speed-Beleg (s. Methodik).

### Was sonst noch im Branch steckt

- **HIP-AutoGraph** (`SMALLTIDE_HIP_GRAPH=1`, Default aus): AutoGraph existierte
  auf HIP nicht (783 CPU-Launches/Token). Stream-Capture funktioniert auf
  ROCm 7.2/Windows entgegen der AMD-Doku (Smoke-Test in `bench/rdna4/`).
  E2E bisher neutral (~580 `hipGraphExecKernelNodeSetParams`/Token), daher opt-in.
- **Profiling-Instrumentierung:** `seg_mark`-Segmentierung im Qwen4-Forward
  (`SMALLTIDE_QWEN4_SEGPROF=1`), AutoGraph-Statistiken in Trait/CLI/log.
  Wichtigster Methodenbefund: Per-Kernel-Timer verzerrt auf HIP/WDDM massiv
  (20 statt 56 tok/s) — Segment-Timing + Burst-Mikrobenchmarks verwenden.
- **Code-Review-Fixes (2 Wellen):** u. a. Registry-Leak im Default-Pfad,
  Exec-Sync vor Graph-Updates (Event-basiert), Timer-Teardown, Flush an allen
  Bypass-Ops, CUDA-Lauchgeometrie-Guard. Details im Commit-Verlauf und in
  `benchmark-results.md` (§ Review-Fixwelle).

## Methodik

### Binaries (A/B)

- **Baseline:** separater detached Worktree auf Basis-Commit `b6699a8`,
  Release-Build nur `gfx1200` (`SMALLTIDE_HIP_ARCH=gfx1200`, MSVC-Env geladen).
- **Kandidat:** Branch-HEAD, identisches Bau-Setup.
- Beide fahren denselben Server (`serve -e .env.qwen4`, 127.0.0.1:7606);
  Server-Neustart pro Binary×Workload, Ready-Poll auf `/v1/models`.

### Harness

- `bench/bench.py` (via `smalltide.cmd bench`) gegen den laufenden Server —
  `--base http://127.0.0.1:7606`, festes `--seed-salt ab1`
  (gleiche Prompts/Seeds pro Run-Index auf beiden Seiten), alternierende
  Reihenfolge AB/BA pro Workload gegen Thermik-/Zeitdrift.
- Sampled Suite: Defaults (temp 0,6; prose/code/edit/random Warmup 1 + 3×1024 tok;
  random isl 8192; mario/angry-birds One-Shot 8192 tok ×1).
- Greedy Suite: `--temperature 0 --seed 42` (edit/prose/mario).
- **Statistik Suite: 7 gemessene Läufe + 1 Warmup je Binary** (edit/prose/mario, greedy).

### Statistik

Aus den Rohdaten (`results/ab7_<workload>_<tag>.json`) werden Paardifferenzen
über den Run-Index gebildet (Kandidat − Baseline). Pro Metrik berichtet die
Auswertung (`bench/rdna4/ab_stats.py`):

- Median der Paardifferenzen und Verhältnis der Mediane,
- exakter Vorzeichentest (binomisch, zweiseitig),
- exakter Sign-Flip-Permutationstest auf die mittlere Differenz
  (alle 2⁷ Vorzeichenkombinationen; kleinster erreichbarer p bei n=7: 0,016).

### Bekannte Störgrößen (bewusst dokumentiert)

- Sampling ist serverseitig unseeded (sampled Suite): Inhalte und
  Stop-Längen divergieren → Acceptance-Rauschen. Deshalb sind
  `verify_ms` und `tok/step` die interpretierbareren Metriken.
- Residency-Adaptation ist zeitabhängig → gleiche Binary divergiert
  Lauf-zu-Lauf leicht (auch bei Greedy). Gleiche Binary ≠ bitidentische
  Generierung; Parität wird daher kernel-seitig (CPU-Referenz) geprüft.
- n=7 erlaubt pro Workload nur p ≥ 0,016; Nicht-Signifikanz bei
  prose/mario heißt „Effekt kleiner als Nachweisgrenze", nicht „kein Effekt".

### Reproduktion

```powershell
# Baseline-Binary (einmalig)
git worktree add --detach ..\SmallTide-baseline-wt b6699a8
# (MSVC-Env laden, dann:)
cmd /c "`"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>&1 && set SMALLTIDE_HIP_ARCH=gfx1200 && cargo build --release -p smalltide-cli --manifest-path ..\SmallTide-baseline-wt\Cargo.toml"
cmd /c "`"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>&1 && set SMALLTIDE_HIP_ARCH=gfx1200 && cargo build --release -p smalltide-cli"

# Suite (alternierend, je Workload Server-Neustarts inklusive)
foreach ($w in "prose","code","edit","random","mario","angry-birds") {
    .\smalltide.cmd bench --workload $w --out "results\$w.json"   # nur gegen laufenden Server!
}
# Gepart/statistisch (dieses Branch-Skript kapselt Server-Lifecycle):
.\bench\rdna4\run_ab.ps1 -Workload edit -First base -Greedy -Runs 7
.\bench\rdna4\run_ab.ps1 -Workload prose -First cand -Greedy -Runs 7
.\bench\rdna4\run_ab.ps1 -Workload mario -Greedy -Runs 7 -Warmup 1 -Only base
.\bench\rdna4\run_ab.ps1 -Workload mario -Greedy -Runs 7 -Warmup 1 -Only cand
python bench\rdna4\ab_stats.py ab7
```

Hinweis: Der nackte `smalltide.cmd bench`-Aufruf misst nur einen bereits
laufenden Server (Default: Inkling2 auf Port 8000) — für Qwen4 muss der
Server mit `-e .env.qwen4` auf Port 7606 laufen und `--base` gesetzt sein,
wie im Skript oben.

## Geprüft und verworfen (Auswahl)

- GEMV-Interleave/U4 für dichte Projektionen: langsamer/gemischt.
- MoE-Decode v3 (LDS) und v4 (Gate/Up-Interleave): langsamer bzw. neutral.
- Doorbell-Sleep-Varianten: Ist-Wert `s_sleep(2)` optimal von {Busy-Poll, 2, 16}.
- Relaxed Release im Doorbell-Publish: <0,5 % Gewinn, Protokollrisiko.
- HC-Template-Spezialisierungen rows≥5: 2–5× langsamer als generisch.
- HIP-AutoGraph als Default: E2E neutral → opt-in gelassen.

## Offen / Risiken

- AutoGraph-Updates senken (Ziel <150/Token), dann Default-an neu bewerten.
- Prefill-Host-Syncs (GPU nur ~51 % busy bei 4096-Token-Prefill) — größter
  verbleibender Strukturposten, bewusst nicht angefasst (Aufwand).
- ISA-/VGPR-Daten fehlen (Windows-`llvm-objdump` lehnt `.hsaco` ab);
  Linux-ROCm für `rocprofv3`/Metadaten nötig.
- CUDA-Pfade sind paritätisch portiert, aber mangels NVIDIA-Hardware hier
  ungemessen.
- `origin/main` ist inzwischen v0.4.2; Rebase/Konflikte stehen vor einem PR noch aus.
