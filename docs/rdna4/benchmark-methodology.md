# Benchmark-Methodik (RDNA4/gfx1200)

## Umgebung (Pflichtangaben pro Messreihe)

GPU-Modell/Arch/CU-Zahl, Treiber, HIP-/Compiler-Version, CPU/RAM, OS,
Modell + Revision, Sampling-Parameter, Tokenbudget, Expert-/VRAM-Budgets,
aktive Env-Flags. Für diese Studie siehe `benchmark-results.md` Kopf.

## E2E-Protokoll

- Binary: Release-Build, nur Zielarchitektur (`SMALLTIDE_HIP_ARCH=gfx1200`),
  MSVC-Umgebung geladen (sonst findet hipcc die C++-Standardbibliothek nicht).
- Start: `smalltide-cli run -e .env.qwen4 -p <prompt> -n <tok> --temp 0`.
- Baseline und Kandidat **alternierend** laufen lassen (mind. 2×2), Median
  berichten; Warm-up ist der Modellladevorgang selbst (Decode-Fenster misst
  erst ab Generierung).
- Residency ist laufzeitabhängig (Adapt-Swaps): Hit-Rate, `ram_res` und
  PLE-Hits der Läufe mit dem tok/s-Wert ausweisen. Läufe mit >5 %
  Hit-Raten-Abweichung nicht paarweise vergleichen.
- Generierte Texte auf Gleichheit prüfen (bei Pfaden ohne mathematische
  Umordnung bitgenau; Engine ist durch Adapt-Timing leicht
  nichtdeterministisch, daher Textvergleich gegen Läufe mit gleicher
  Konfiguration, nicht gegen einen einzelnen historischen Lauf).

## Kernel-Mikrobenchmarks

- **Burst-Timing**: N Launches back-to-back zwischen zwei Events
  (`hipEventRecord` … N×launch … `hipEventRecord`), Median aus ≥7 Bursts.
  Per-Launch-Event-Timing misst bei kurzen Kerneln (<10 µs) die
  Host-Launch-Latenz mit und streut stark — verworfen.
- Absolute µs-Werte hängen am GPU-Taktzustand; nur interleaved A/B aus
  demselben Prozesslauf vergleichen.
- Jeder Mikrobenchmark enthält einen CPU-Referenz-Check (`maxdiff`);
  Timing ohne Check gilt nicht.

## Flags (Semantik verifiziert im Quellcode)

| Env | Wirkung | Default |
|---|---|---|
| `SMALLTIDE_DOORBELL` | Mapped-Doorbell-CPU-Miss-Pfad (sofern Ring+Koordinator bereit) | an (HIP) |
| `SMALLTIDE_DOORBELL_VRAM_MC=0` | P1a aus: kein VRAM-Miss-Counter im unfused Pfad | an |
| `SMALLTIDE_DOORBELL_PROF=1` | CPU-seitiges Doorbell-Profiling (`wait_gpu` = CPU wartet auf GPU — **nicht** GPU-Wartezeit auf CPU-Misses) | aus |
| `SMALLTIDE_HIP_GRAPH=1` | HIP-AutoGraph (deferred Launches, Graph-Replay) | aus |
| `SMALLTIDE_LMHEAD_ARGMAX` | Fused FP8-LM-Head-Argmax (HIP: Default an; `=0` aus) | backendabhängig |
| `SMALLTIDE_MAPPED_RING=0` | Mapped Route-Ring aus | an (HIP) |
| `SMALLTIDE_CPU_PIN` | CPU-Thread-Pinning im MoE-Koordinator | siehe `cpu_moe.rs` |
| `SMALLTIDE_PERF_STATS=host` | Host-Launch-/Sync-Zähler ohne Kernel-Timer | aus |

Achtung bei Perf-Stats unter AutoGraph: `launch_ms` zählt nur tatsächliche
`hipModuleLaunchKernel`-Aufrufe; deferred Collector-Arbeit und
SetParams-Kosten erscheinen nicht darin. Für Host-Kosten AutoGraph an/aus
im E2E vergleichen, nicht im Zähler.

## Werkzeuge (Verfügbarkeit auf diesem System geprüft)

Vorhanden: `hipcc` 7.2.60201, `hipInfo.exe`, `llvm-objdump.exe` (lehnt
Windows-`.hsaco` als Objektdatei ab), eingebautes Perf-Stats-System,
Doorbell-Profiler. **Nicht** vorhanden: `rocminfo`, `rocprofv3`.
Linux-ROCm-Container empfohlen, sobald ISA-/Counter-Daten nötig werden.

## Erfolgsdefinition pro Optimierung

1. Korrektheit (Text-/Logit-Parität bzw. Fehlerverteilung),
2. E2E-Durchsatz über alternierende Läufe (Median, Streuung),
3. Mikrobenchmark nur unterstützend,
4. Stabilität (keine Hänger, kein TDR, VRAM-Peak unverändert oder besser).
