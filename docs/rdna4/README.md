# RDNA4/HIP-Optimierung — Ergebnisüberblick

Branch: `pr/rdna4-hip-optimizations` (Basis `origin/main`, v0.4.2 / `9019b91`)
Zielhardware: AMD Radeon RX 9060 XT 16 GB (RDNA4, `gfx1200`, 32 CU, Wave32),
Ryzen 9 3900X (AVX2), 64 GB RAM, ROCm 7.2.60201 unter Windows/WDDM,
Treiber 32.0.32029.2010. Workload: Qwen4-35B-A3B-NVFP4, Profil `.env.qwen4`
(FP8-Dense/LM-Head, Expert-VRAM 8700 MB, DFlash2 an, elastischer KV-Pool).

Diese Datei ist der Einstieg. Details: [`benchmark-results.md`](benchmark-results.md)
(alle Messungen inkl. verworfener Hypothesen und der älteren, gegen `b6699a8`
gemessenen Reihen), [`benchmark-methodology.md`](benchmark-methodology.md).
Der Forschungs-Branch `research/rdna4-native-hip-optimization` enthält zusätzlich
Architektur-Audit, HRX/Loom-Transferanalyse, Roadmap und den PR-Entwurf.

## Kernergebnisse

### Kernel-Ebene (Mikrobenchmarks, Burst-Timing, CPU-referenzgeprüft)

| Optimierung | `origin/main` | Branch |
|---|---|---|
| LM-Head-Argmax Interleave, k=2048, rows=1 | 2316 µs (134 GB/s) | **1012 µs (307 GB/s)** |
| LM-Head-Argmax Interleave, k=2048, rows=4 | 2218 µs | **1031 µs** |
| LM-Head-Argmax Interleave, k=2048, rows=8 | 2709 µs | **1696 µs** |
| LM-Head-Argmax Interleave, k=4096, rows=1 / 4 / 8 | 4114 / 4191 / 5661 µs | **2096 / 2274 / 4834 µs** |
| HC Down+Inject Interleave-2 (rows≥2) | rows=4: 19,4 µs · rows=8: 50,7 µs | **rows=4: 11,6 µs · rows=8: 18,8 µs**, bitidentisch gemessen |
| HC rows≥5: Templates entfernt | Templates 32–119 µs | generischer Pfad 12–57 µs (Templates 2–5× langsamer) |
| Doorbell-VRAM-Miss-Counter | 1 PCIe-Read/Layer auf dem unfused-Pfad | 0 PCIe-Reads auf allen Doorbell-Pfaden |

LM-Head: alle sechs gemessenen Shapes sind schneller (−15 % bis −56 %), Token
gegen CPU-Referenz identisch bei `k_cols` 2048 **und** 4096. Die HC-Zahlen
stammen aus der Messung gegen `b6699a8`; `origin/main` hat den HC-Kernel
zwischenzeitlich nicht verändert.

### Suite-Ebene (Server-Modus, `bench.py`, 7 gepaarte Läufe, greedy)

Baseline = `origin/main` (v0.4.2), Kandidat = Branch-HEAD. Details zur Methodik unten.

| Workload | Decode base → cand | Verify-Schritt base → cand | Zeichen | sign_p / perm_p |
|---|---|---|---|---|
| edit | 147,3 → 152,9 tok/s (+2,5 %) | 44,9 → 43,5 ms (−3,1 %) | 6/7 bzw. 7/7 | 0,125 / 0,078 |
| **prose** | 57,4 → 61,3 tok/s (**+7,9 %**) | 26,0 → 24,0 ms (**−6,8 %**) | **7/7** | **0,016 / 0,016** |
| **mario** | 113,7 → 118,9 tok/s (+7,5 %) | 35,3 → 32,4 ms (**−7,3 %**) | 6/7 bzw. **7/7** | 0,125 / 0,016 |

Gepoolt über alle 21 Paare (exakter zweiseitiger Vorzeichentest):

- **Verify-Schritt: 20/21 Paare schneller, p = 0,00002**
- **Decode: 19/21 Paare schneller, p = 0,0002**
- **TPOT: 19/21 Paare schneller, p = 0,0002**
- Keine Metrik und kein Workload zeigt eine signifikante Verschlechterung.

Die Acceptance (`tok/step`) liegt in dieser Reihe fast identisch auf beiden
Seiten (edit 7,41 vs. 7,36; prose 1,73 vs. 1,73; mario 4,54 vs. 4,36) — die
früheren Reihen gegen `b6699a8` waren stärker durch Acceptance-Divergenz
verrauscht (siehe `benchmark-results.md`).

### Was sonst noch im Branch steckt

- **HIP-AutoGraph** (`SMALLTIDE_HIP_GRAPH=1`, Default aus): AutoGraph existierte
  auf HIP nicht (783 CPU-Launches/Token). Stream-Capture funktioniert auf
  ROCm 7.2/Windows entgegen der AMD-Doku (Smoke-Test in `bench/rdna4/`).
  E2E bisher neutral (~580 `hipGraphExecKernelNodeSetParams`/Token), daher opt-in.
- **Profiling-Instrumentierung:** `seg_mark`-Segmentierung im Qwen4-Forward
  (`SMALLTIDE_QWEN4_SEGPROF=1`), AutoGraph-Statistiken in Trait/CLI/log.
  Wichtigster Methodenbefund: Per-Kernel-Timer verzerrt auf HIP/WDDM massiv
  (20 statt 56 tok/s) — Segment-Timing + Burst-Mikrobenchmarks verwenden.
- **Härtung:** Event-basierter Exec-Sync vor Graph-Updates (Multi-Stream-Tracking),
  begrenzte Argumentgrößen-Registry, Timer-Teardown, Flush an allen Bypass-Ops,
  sichtbare Launch-Fehler, CUDA-Launchgeometrie-Guard. Details im Commit-Verlauf.

## Methodik

### Binaries (A/B)

- **Baseline:** separater detached Worktree auf `origin/main`
  (`git worktree add --detach ..\SmallTide-main-wt origin/main`),
  Release-Build nur `gfx1200` (`SMALLTIDE_HIP_ARCH=gfx1200`, MSVC-Env geladen).
- **Kandidat:** Branch-HEAD, identisches Bau-Setup.
- Beide fahren denselben Server (`serve -e .env.qwen4`, 127.0.0.1:7606);
  Server-Neustart pro Binary×Workload, Ready-Poll auf `/v1/models`.

### Harness

- `bench/bench.py` (via `smalltide.cmd bench`) gegen den laufenden Server —
  `--base http://127.0.0.1:7606`, festes `--seed-salt ab1`
  (gleiche Prompts/Seeds pro Run-Index auf beiden Seiten), alternierende
  Reihenfolge AB/BA pro Workload gegen Thermik-/Zeitdrift.
- Greedy: `--temperature 0 --seed 42`.
- **Statistik-Serie: 7 gemessene Läufe + 1 Warmup je Binary** (edit/prose/mario).

### Statistik

Aus den Rohdaten (`results/abm_<workload>_<tag>.json`) werden Paardifferenzen
über den Run-Index gebildet (Kandidat − Baseline). Pro Metrik berichtet die
Auswertung (`bench/rdna4/ab_stats.py`):

- Median der Paardifferenzen und Verhältnis der Mediane,
- exakter Vorzeichentest (binomisch, zweiseitig),
- exakter Sign-Flip-Permutationstest auf die mittlere Differenz
  (alle 2⁷ Vorzeichenkombinationen; kleinster erreichbarer p bei n=7: 0,016).
- Gepoolt über Workloads: exakter Vorzeichentest über alle 21 Paare.

### Bekannte Störgrößen (bewusst dokumentiert)

- Sampling ist serverseitig unseeded (sampled Suite): Inhalte und
  Stop-Längen divergieren → Acceptance-Rauschen. Deshalb sind
  `verify_ms` und `tok/step` die interpretierbareren Metriken.
- Residency-Adaptation ist zeitabhängig → gleiche Binary divergiert
  Lauf-zu-Lauf leicht (auch bei Greedy). Gleiche Binary ≠ bitidentische
  Generierung; Parität wird daher kernel-seitig (CPU-Referenz) geprüft.
- n=7 erlaubt pro Workload nur p ≥ 0,016; Nicht-Signifikanz (z. B. edit)
  heißt „Effekt kleiner als Nachweisgrenze", nicht „kein Effekt" — dafür
  gibt es die gepoolte Auswertung über alle 21 Paare.

### Reproduktion

```powershell
# Baseline-Binary (einmalig)
git worktree add --detach ..\SmallTide-main-wt origin/main
cmd /c "`"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>&1 && set SMALLTIDE_HIP_ARCH=gfx1200 && cargo build --release -p smalltide-cli --manifest-path ..\SmallTide-main-wt\Cargo.toml"
cmd /c "`"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat`" >nul 2>&1 && set SMALLTIDE_HIP_ARCH=gfx1200 && cargo build --release -p smalltide-cli"

# Gepaart/statistisch (kapselt Server-Lifecycle, Baseline = origin/main)
.\bench\rdna4\run_ab.ps1 -Workload edit  -First base -Greedy -Runs 7 -Prefix abm
.\bench\rdna4\run_ab.ps1 -Workload prose -First cand -Greedy -Runs 7 -Prefix abm
.\bench\rdna4\run_ab.ps1 -Workload mario -Greedy -Runs 7 -Warmup 1 -Only base -Prefix abm
.\bench\rdna4\run_ab.ps1 -Workload mario -Greedy -Runs 7 -Warmup 1 -Only cand -Prefix abm
python bench\rdna4\ab_stats.py abm

# Kernel-Mikrobenchmark (LM-Head, CPU-Referenzcheck, k_cols wählbar)
hipcc --offload-arch=gfx1200 -O3 -ffast-math bench/rdna4/lmhead_bench.hip -o lmhead_bench.exe
.\lmhead_bench.exe 1 128 2048     # rows chunk_cols k_cols
.\lmhead_bench.exe 8 128 4096
```

Hinweis: Der nackte `smalltide.cmd bench`-Aufruf misst nur einen bereits
laufenden Server (Default: Inkling2 auf Port 8000) — für Qwen4 muss der
Server mit `-e .env.qwen4` auf Port 7606 laufen und `--base` gesetzt sein,
wie im Skript oben.

## Geprüft und verworfen (Auswahl)

- GEMV-Interleave/U4 für dichte Projektionen: langsamer/gemischt.
- MoE-Decode v3 (LDS) und v4 (Gate/Up-Interleave): langsamer bzw. neutral —
  **nicht** Teil dieses Branches (die Messbelege stehen in `benchmark-results.md`).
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
  ungemessen (der CUDA-Kernelteil wird ohne nvcc nicht kompiliert).
