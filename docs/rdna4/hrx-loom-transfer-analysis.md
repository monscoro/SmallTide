# HRX / Loom → SmallTide HIP: Transferanalyse

Quellen: github.com/ROCm/hrx-system, rocm.github.io/hrx-system/loom
(Command Programs, Tune Loop, Compile Reports, Targets), RDNA4-ISA (GPUOpen),
ROCm-GPU-Spezifikationstabelle, HIP-Dokumentation (Graph-API, Dynamic
Parallelism). HRX/Loom ist **Tech Preview**, kein offizieller ROCm-Bestandteil;
keine Runtime-Integration in SmallTide (Auftrag §3). Alle Aussagen unten sind
als verifiziert markiert, wenn sie auf AMD-Doku/Upstream-Code beruhen;
Widerspiegelung auf dem Windows-HIP-Stack ist gesondert gekennzeichnet.

## 1. Verifizierte Loom-Konzepte

1. **Command Programs**: Source-Signatur trennt Spezialisierung (vor `launch`)
   von Buffer-Roots (nach `launch`); Planner schließt den Schedule
   („closed schedule"), inlined Subprogramme, faltet Launch-Arithmetik.
   Rekursion wird abgelehnt. Portable Kodierung enthält Fill/Copy/Direct/
   Static-Indirect/Dynamic-Indirect/Barrier/Timestamp.
2. **Indirect Dispatch**: exakte Counts → direct; Device-Counts aus
   immutable Views → static indirect; aus transientem Storage → dynamic
   indirect. Producer-Kernel schreibt XYZ-Tuple, Consumer-Dispatch folgt
   geordnet — **kein Host-Readback**. HRX Runtime hat native AMD-Pfade
   (AQL indirect gfx12.0 `indirect.c`, PM4-Paketemission). Das ist **nicht**
   HIP-Graph-API (s. §3).
3. **Rebindable Parameters**: Buffer-Roots sind Issue-Time-rebindable;
   `command.parameter`-Inhalte sind fixed materialization resources.
   Skalare Spezialisierung ist nicht still rebindable — Variable müssen in
   device-sichtbarem Storage liegen.
4. **Software Pipelining**: explizites `pipeline(depth) unroll(...)` auf
   `scf.for`; Depth 1 = seriell; Akkumulationsreihenfolge inkl. FP bleibt;
   Compiler warnt selbst: Registerkopien/Waits können Overlap zerstören —
   native Instruktionen (`vmcnt`/`loadcnt`) prüfen.
5. **Tune Loop**: expliziter Workflow (prüfen → parametrisieren → testen →
   Compile-Reports → native Einsicht → Benchmark). Kein Auto-Optimizer;
   `loom-compile-report suggest` schlägt nur Experimente vor.
6. **Compile Reports**: Codegröße, Registerdruck, Spills, Residency, Waits,
   Pipeline-Zeilen, Command-Dispatch-Reihenfolge. **Lücke**: LDS-Bank-Service
   für gfx1200/gfx1201 als „unmodeled" dokumentiert.

## 2. gfx1200-Fakten (verifiziert)

- RX 9060 XT: **32 CU**, 2048 SP, RDNA4, gfx1200 (AMD-Spezifikation + ROCm-Tabelle).
- Wave32 ist der HIP/WMMA-Modus (RDNA4-ISA unterstützt beide; HIP-Doku:
  wave64-Generierung experimentell/nicht von der Runtime unterstützt;
  alle RDNA4-WMMA-Builtins erfordern `wavefrontsize32`).
- Dense WMMA: **16×16×16** (F16/BF16/F32 out; FP8/BF8-Mixe; IU8/IU4),
  IU4 zusätzlich 16×16×32. **Fragmentlayout ≠ RDNA3**: zwei 16-Lane-Gruppen
  splitten K (interleaved 4er), lanes 0–15 = Zeilen 0–7, 16–31 = Zeilen 8–15,
  8 Akku-Elemente/Lane. Portieren aus gfx11 nur per Suffixwechsel ist unsicher.
- Sparse SWMMAC: K=32 (F16/BF16/FP8), IU4 K=64 — für NVFP4-MAD ggf. relevant,
  Qualitätsexperiment (Auftrag §10).
- LDS: 128 KiB/WGP → **64 KiB/CU effektiv** (CU-Modus), max. 64 KiB/Workgroup.
  Die ROCm-Summary-Tabelle („128 KiB") ist scope-ambig.
- Register: VGPR-File 768 KiB, SGPR 32 KiB (ROCm-Tabelle); HIP-Limits
  256 VGPR / 106 SGPR pro Thread (RDNA-Spalte). Granularität nicht verifiziert —
  Occupancy-Modelle nur aus Compiler-Metadaten, nicht aus Annahmen.
- Loom-Target-Katalog enthält exaktes `gfx1200`-Profil
  (`descriptor_set_rdna4_core, gfx12, wmma_gfx12`); die Targets-Tabelle bewertet
  aber nur den Repräsentanten gfx1201 als „supported/tuned". gfx1200-Reife
  aus der Tabelle allein **unbelegt**.

## 3. HIP-Graphen auf Windows: was geht, was nicht (kritisch)

| Fähigkeit | Status |
|---|---|
| `hipGraphExecKernelNodeSetParams` (Host-seitig, Grid/Args ändern) | API dokumentiert + in ROCclr implementiert; Windows-„Classic"-Pfad vorhanden; **Ausführung auf installiertem Windows-SDK/gfx1200 unbelegt** → Smoke-Test nötig |
| Stream-Capture unter Windows | Laut AMD-HIP-Tutorial **nicht unterstützt** |
| Device-seitiger Kernel-Launch (Dynamic Parallelism) | **Explizit nicht unterstützt** („kernels have to be launched from the host") |
| Conditional Graph Nodes / device-seitiges `hipGraphSetConditional` | **Fehlt** (offene Feature-Requests 2026, ROCm 7.2/develop) |
| Device-Pointer als `gridDim` eines Kernel-Nodes | Nicht gefunden — `gridDim` ist Host-`dim3` |
| libhrx HIP-Shim | Linux-ELF-Preload; **kein** Windows-HIP — HRX-Indirect-Dispatch beweist nichts für unseren Stack |

Konsequenz: Loom-„dynamic indirect dispatch" ist im HIP-Graph-Modell
**nicht** direkt nachbaubar. HIP-Äquivalente: (a) Host-Readback +
ExecNodeSetParams (Sync im kritischen Pfad — i.d.R. zu teuer pro Layer),
(b) vorgebauter Graph-Varianten-Satz + `hipGraphNodeSetEnabled` (Host wählt),
(c) Arbeitsverteilung **innerhalb** eines Kernels (persistent/grid-stride),
(d) gar keine Änderung am Dispatch, nur Work-Descriptor-Kompaktierung.

## 4. Transfermatrix

| AMD-Konzept | Prinzip | SmallTide-Äquivalent (HEAD) | Verbleibende Ineffizienz | Eigenständige HIP-Umsetzung | Realisierbarkeit | Messmethode | Risiko | Prio |
|---|---|---|---|---|---|---|---|---|
| Command Programs (closed plan) | Statischer Ausführungsplan, minimale Host-Interaktion | CUDA: AutoGraph; **HIP: kein Graph** | ~720 eagerly Launches/Token | HIP-Capture-Wrapper um `forward_rows` (falls Capture auf Windows geht) oder manueller Graph; mind. Host-Launch-Bündelung | Mittel (Capture-Smoke-Test zuerst) | E2E tok/s rows=1/2–8, Host-CPU-Zeit | Capture inkompatibel mit Doorbell-Spin? (Stream-Reihenfolge bleibt, Sequenzen aus Ring-Header) | **P1b** |
| Indirect Dispatch (device counts) | Grid aus Device-Daten | Statischer Upper-Bound `rows*8`, leere WG exitieren | Leere WG-Dispatch-Kosten, Descriptor-Nullung | Varianten B/C/D aus Auftrag §8 (kompakte Liste, Grid-Stride, atomare Queue) | B: leicht; C/D: mittel | Mikrobench Dispatch-Kernel aktiv/leer; E2E Verify rows 2–8 | Persistent: TDR/Fairness (Windows WDDM!) | P2 |
| Rebindable Parameters | Buffer-Roots zur Issue-Zeit | Statische Scratch-Pointer, `step_seq=0` liest Ring-Header | Gering (bereits ring-basiert) | Beibehalten; Layer-Descriptors als Device-Parameterblöcke prüfen | Leicht | Code-Audit + Graph-Replay-Zähler | Gering | P3 |
| Explizite Abhängigkeiten / Barrier-Eliminierung | DAG statt globaler Barrieren | Stream-Oordnung + wenige Events | Copy-Stream-Syncs im Rescue-Pfad | Abhängigkeitsgraph §9/D3; Events nur wo nötig | Mittel | Doorbell-Prof + Event-Timing | Mittel (Deadlock-Gefahr) | P2 |
| Software-Pipelining (pipeline depth) | Loads vorziehen, Startup/Drain | `accum_w`-Lambda lädt sequentiell; CUDA `cp.async`-Design in `wmma2` | VMEM-Wartezeiten in W13/W2, HC | Prefetch-Depth 0–3 Varianten in grouped W13/W2 + HC; `__builtin_amdgcn_sched_barrier`-Disziplin | Mittel | Mikrobench mit VGPR/Spill-Metadaten + E2E | Registerdruck (s. HC-Befund: Templates ≥5 Spill-Klippe) | P2 |
| Occupancy-Spezialisierung | Pro Target/Row-Breite Kernelvarianten | Templates rows 1–5,8 (HC); WMMA-Varianten fix | Falsche Varianten für gfx1200 (gemessen!) | Launch-Bounds/Varianten strikt nach Messung; HC: generisch ≥5 (diese Studie) | Leicht–mittel | `hc_down_bench` A/B + Metadaten | Niedrig wenn gemessen | P1/P2 |
| Async Speicherzugriffe | Überlappung DMA/Compute | 2-Pass Rescue-Overlap; Doorbell-CPU-Overlap | Shared-Down ist einzige Überlappung im Doorbell-Pfad | D3-Abhängigkeitsgraph: unabhängige GPU-Arbeit zwischen Publish und Wait ziehen | Mittel | Profiler-Zeiten; sichtbare Stallzeit | Numerik darf sich nicht ändern (D3) | P1/P2 |
| Queue-/Signal-Sync | Feine Synchronisation | Doorbell (system-scope Atomics, `s_sleep(2)`) | PCIe-Reads im Wait (Nullfall) | **P1a umgesetzt**: VRAM-MC-Spiegel; adaptive Sleep-Strategie D2 offen | Leicht (P1a), D2 mittel | Doorbell-Prof `wait_gpu` ≠ GPU-Wartezeit beachten; separater Scatter-Messpunkt | Mittel (Protokoll!) | P1a/P2 |
| Target-spezifische Varianten | gfx1200 ≠ gfx1201 | Ein `.hsaco` pro Arch, gleiche Launch-Configs | 9060 XT (32 CU) vs 9070 XT (64 CU): Grid-Sättigung falsch skaliert | Kommentare hardcoden „RX 9070 XT = 100% CU" (272 Blocks) — für 32 CU falsch kalibriert; Tuning-Tabelle pro Arch | Leicht | Mikrobench gfx1200 (diese Studie) | Niedrig | P1 |
| Routed MoE Combine | Combine im Grouping-Kernel | `moe_post` + `hc_inject_moe` fusioniert | — | Geringes Restpotenzial | Leicht | Kernel-Zeit | Niedrig | P3 |
| Compile-Reports / Tune Loop | Evidenzbasierte Auswahl | Keine Metadaten-Auswertung im Repo | Entscheidungen nach FLOPS/Occupancy-Theorie | Clang-Resource-Remarks + objdump in Bench-Skript einhängen; Entscheidungsregel „gemessen schlägt theoretisch" | Leicht | Prozess | Niedrig | P1 |

## 5. Nicht sinnvoll im bestehenden Runtime-Modell

- HRX/Loom-Integration jeder Art (Auftrag §3) — auch der libhrx-HIP-Shim ist Linux-only.
- Echte Device-Indirect-Dispatch über HIP-Graphen (API existiert nicht, §3).
- Persistente Mega-Kernel über Layer-Grenzen hinweg mit Doorbell-Spin in
  *einem* Dispatch: ein hängender Spin-Kernel blockiert auf WDDM die
  Warteschlange; TDR-Risiko (GPU-Reset ~2 s) bei CPU-MoE-Stalls > TDR-Schwelle.
  Spin bleibt pro Layer-Kernel (kurze kritische Abschnitte), wie heute.
