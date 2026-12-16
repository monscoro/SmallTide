# RDNA4 Benchmark-Ergebnisse (gfx1200, RX 9060 XT)

System: RX 9060 XT 16 GB (gfx1200, 32 CU), Ryzen 9 3900X, 64 GiB RAM,
ROCm 7.2.60201 (Windows/WDDM), Treiber 32.0.32029.2010.
Modell: Qwen4-35B-A3B-NVFP4 (lokal unter `D:\strata-models\...`), Profil `.env.qwen4`.
Alle Läufe greedy (`--temp 0`), Prompt „Die Hauptstadt von Frankreich ist" (27 tok Prefill),
sofern nicht anders angegeben. Keine Werte erfunden; nicht gemessene Punkte sind markiert.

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

## 5. Verworfene Hypothesen

- „Template-Spezialisierung rows 5–8 ist schneller" — widerlegt (§1).
- „HIP-AutoGraph gibt automatisch die 720 Launch-Kosten zurück" — ohne
  Update-Reduktion neutral (§3); SetParams ist hier kein Gratis-Ersatz.
- „Per-Launch-Event-Timing misst Kernelzeit" — misst Host-Launch-Latenz
  mit; Burst-Timing verwenden.
