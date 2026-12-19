# SmallTide

**Adaptive native-weight MoE inference for [Qwen4-35B-A3B-Unbound-NVFP4](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4) (35B total / 3B active, native 1M context, text + vision), [Inkling-2-Mini](https://huggingface.co/raspy135/Inkling-2-Mini-Unbound-noloop) (30B total / 3.8B active, text + vision) and [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (95B total / 7B active, MXFP4 experts) on GPUs smaller than the model: 12–16 GB+ NVIDIA CUDA (RTX 50 / 40 / 30 & RTX PRO) and AMD Radeon RDNA 4 (RX 9070 XT / RX 9060 XT 16 GB), on Windows and Linux. Mistral 5 Nano runs on NVIDIA only for now.**

![The live expert map while the server decodes at 66 tokens a second: token routes climbing through the 48 layers, resident experts, rescues and background loads](docs/expert-map.png)

*The live expert map (`http://127.0.0.1:8000/expert-map`) during a decode: each token's route through the 48 layers, the experts that are on the card, and the ones rescued or loaded in the background.*

### What SmallTide does differently

- **It gives VRAM back while it is generating.** SmallTide watches the OS's free VRAM (DXGI on Windows, `amdgpu` sysfs on Linux). When a browser, a game or another model takes memory, it shrinks its expert pool in place, mid-decode, and grows it again once the memory is free: no restart, no reload. On Qwen4-35B-A3B (RTX PRO 6000) it released **~4 GiB in 0.44 s** with **0 NVMe reads** and no pause between tokens longer than **0.5 s**. Measured on `qwen4` and `inkling2` (CUDA and AMD HIP); `nemochonk` (Mistral 5 Nano) has the same logic on by default, not measured yet. `SMALLTIDE_VRAM_PRESSURE=0` turns it off.
- **You can watch the experts move.** The expert map above is served by the engine itself at `/expert-map`: routes, residency, rescues and background loads as they happen.
- **Windows and AMD are first-class.** The same engine and its own kernels run on NVIDIA CUDA and AMD RDNA 4, on Windows and Linux. Releases embed the compiled kernels and load only the GPU driver: no CUDA Toolkit, ROCm SDK, Rust or Python to install.
- **Inkling-2-Mini ships with anti-loop weights.** The default checkpoint, [`Inkling-2-Mini-Unbound-noloop`](https://huggingface.co/raspy135/Inkling-2-Mini-Unbound-noloop), removes repetition loops in the weights rather than with a runtime detector (0/50 loops on our stress suite).
- **Original weights, bigger than the card.** The Hugging Face checkpoints run as published (NVFP4 / MXFP8 / MXFP4, no GGUF re-quantization). The experts that fit stay in VRAM and the rest come from RAM, then NVMe. Mistral 5 Nano (~46 GiB of experts) runs with 52% of its experts on a 32 GB RTX 5090 (`0.00%` skipped routing weight), 36% on a 24 GB RTX 4090 (≤`0.04%`) and 21% on a 16 GB RTX 5070 Ti (≤`0.51%`).

## Quick Start

### One-Line Install & Serve (Recommended — All GPUs, No SDKs Needed)

SmallTide automatically detects your GPU (NVIDIA CUDA or AMD RDNA 4), probes **remaining resident VRAM** (distinguishing monitor-attached vs headless cards automatically) and **available system RAM**, generates an optimal `.env`, downloads the checkpoint + DFlash 2 drafter if not already present, packs the expert store, and starts the server.

#### Option A: Qwen4-35B-A3B-Unbound-NVFP4 (Text + Vision + XML Tools + 1M Context)

Downloads [`nokeepai/Qwen4-35B-A3B-Unbound-NVFP4`](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4) (~46.9 GB, resumable; pass `--stock` for stock [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (~790 MB), auto-generates `.env.qwen4` (and `.env` on fresh installs), auto-packs `experts_nvfp4.stide` on first launch, and reads the 19.1 GB PLE n-gram table zero-copy from NVMe (**0 GiB VRAM**):

**Windows (PowerShell):**

```powershell
irm https://raw.githubusercontent.com/raspy135/SmallTide/main/scripts/install-qwen4.ps1 | iex
```

**Linux:**

```bash
curl -fsSL https://raw.githubusercontent.com/raspy135/SmallTide/main/scripts/install-qwen4.sh | bash
```

*(Or inside an existing SmallTide folder: `.\smalltide.cmd setup-qwen4 --serve` on Windows / `./smalltide.sh setup-qwen4 --serve` on Linux. Set `SMALLTIDE_SKIP_DFLASH2=1` or pass `--skip-dflash2` to use Qwen4's built-in MTP drafter with zero extra download. Qwen4 uses phase-aware sampling by default: `temperature=0.93` inside `<think>` and `temperature=0.6` after `</think>` for clean multilingual/Japanese output, `top_p=0.95`, `top_k=20`, overrideable via client request `"thinking_temperature"` / `"temperature"` or `SMALLTIDE_THINKING_TEMPERATURE` / `SMALLTIDE_TEMPERATURE` — also supported on Inkling-2-Mini. Optional `SMALLTIDE_THERMAL_KICK=1` enables adaptive loop-escape bursts up to `0.98` for low-temperature setups.)*

#### Option B: Inkling-2-Mini (Text + Vision, Anti-Loop Default)

Downloads [`raspy135/Inkling-2-Mini-Unbound-noloop`](https://huggingface.co/raspy135/Inkling-2-Mini-Unbound-noloop) (~20.2 GB, resumable) + [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (~944 MB), packs `experts.stide`, and starts the server:

**Windows (PowerShell):**

```powershell
irm https://raw.githubusercontent.com/raspy135/SmallTide/main/scripts/install.ps1 | iex
```

**Linux:**

```bash
curl -fsSL https://raw.githubusercontent.com/raspy135/SmallTide/main/scripts/install.sh | bash
```

#### Option C: Mistral 5 Nano (NemoChonk-Nano-95B-A7B, Native MXFP4 MoE + MTP)

Downloads [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (~63 GB, 4 shards, resumable), auto-generates `.env.nemochonk` (and `.env` on fresh installs), packs `experts_mxfp4.stide` (~46 GiB) once, and starts the server. **Plan ~115 GB of free disk** (the shards stay: the dense weights load from them). The auto-profile also has 16/24/32 GB tiers, where the routed experts that miss VRAM come from RAM (all of them with ~48 GB free) and then NVMe; measured on RTX PRO 6000, DGX Spark, RTX 5090, RTX 4090 and RTX 5070 Ti (see [Measured Performance](#measured-performance)).

**Windows (PowerShell):**

```powershell
irm https://raw.githubusercontent.com/raspy135/SmallTide/main/scripts/install-nano.ps1 | iex
```

**Linux:**

```bash
curl -fsSL https://raw.githubusercontent.com/raspy135/SmallTide/main/scripts/install-nano.sh | bash
```

*(Or inside an existing SmallTide folder: `.\smalltide.cmd setup-nano --serve` on Windows / `./smalltide.sh setup-nano --serve` on Linux. Keep the checkpoint on another disk with `--model-dir <path>` (or `SMALLTIDE_NANO_MODEL_DIR` for the one-line installer). An existing SmallTide folder from before Nano support is updated in place.)*

Once running:
- **OpenAI API:** `http://127.0.0.1:8000/v1` (model name: `qwen4-35b-a3b`, `inkling-2-mini`, or `mistral-nano`) — works with Open WebUI, Continue, Cline, OpenCode, and any OpenAI-compatible client.
- **Live Expert Map:** open **`http://127.0.0.1:8000/expert-map`** in your browser to watch routed experts, VRAM residency, inline rescues, and async promotions live.
- **Next time you want to start it:** run `.\smalltide.cmd serve` (or `.\smalltide.cmd serve .env.qwen4` / `.env.nemochonk`) on Windows, or `./smalltide.sh serve` (or `./smalltide.sh serve .env.qwen4` / `.env.nemochonk`) on Linux inside the `SmallTide` folder.

*(Installer options: set `SMALLTIDE_DIR` to change the install directory, `SMALLTIDE_NO_SERVE=1` to stop after setup without starting the server, or `HF_TOKEN` for higher Hugging Face download limits. Prefer the stock Inkling-2 checkpoint? Pass `--stock` to `setup` / `auto-profile` or `install.sh`.)*

<details>
<summary><strong>Manual Setup (Release Zip / Source Checkout / Docker)</strong></summary>

If you prefer to download a release archive manually from [GitHub Releases](../../releases) (`smalltide-v0.4.2-windows-x64-cuda.zip` for Windows NVIDIA, `smalltide-v0.4.2-windows-x64-gfx1201.zip` for Windows AMD RDNA 4, or the Linux `.tar.gz` bundles) — or clone this repo — setup and launch is still one command inside the folder:

```powershell
# Windows (PowerShell or Command Prompt):
.\smalltide.cmd setup-qwen4 --serve   # Qwen4-35B-A3B-NVFP4 + DFlash 2
.\smalltide.cmd setup --serve         # Inkling-2-Mini + DFlash 2
```

```bash
# Linux (native):
./smalltide.sh setup-qwen4 --serve    # Qwen4-35B-A3B-NVFP4 + DFlash 2
./smalltide.sh setup --serve          # Inkling-2-Mini + DFlash 2
```

Inspect or regenerate your `.env` anytime without re-downloading weights (add `--qwen4` for Qwen4):

```powershell
.\smalltide.cmd auto-profile --qwen4 --dry-run   # preview the auto-generated .env.qwen4 for your GPU/VRAM/RAM
.\smalltide.cmd auto-profile --force             # overwrite .env after changing display setup or upgrading hardware
```

**Manual profile templates:** all `.env.<engine>.<profile>.example` templates (`<engine>` = `inkling2` or `qwen4`; `<profile>` = `cuda-16gb-monitor`, `cuda-16gb-headless`, `cuda-24gb`, `rtx-5090`, `rtx-pro-6000`, `dgx-spark`, `monitor`, `headless`) remain available if you want to customize settings by hand and run `.\smalltide.cmd serve <path-to-env>`. The engine is chosen via `SMALLTIDE_ENGINE` in `.env` (`inkling2` by default, `qwen4`, or `auto`), so `serve` and `run` work identically across engines. For 16 GB cards, plugging your monitor into the motherboard / CPU iGPU frees 2–5 GB of VRAM for extra resident experts — see [Monitor on the card or on the motherboard](#monitor-on-the-card-or-on-the-motherboard).

**One-shot CLI test:**

```powershell
.\smalltide.cmd run -p "Write a concise explanation of speculative decoding." -n 256
```

*(`smalltide.cmd` invokes `smalltide.ps1` with `-ExecutionPolicy Bypass`, so it works out of the box on stock Windows 11 without changing PowerShell execution policies.)*

#### Linux — Turnkey Container (Docker / Podman)

On Linux with AMD RDNA 4, the turnkey container ships the ROCm HIP runtime alongside `smalltide-cli`, so the host only needs the kernel `amdgpu` driver and `/dev/kfd` + `/dev/dri` access:

```bash
git clone https://github.com/raspy135/SmallTide.git
cd SmallTide
cp docker/.env.example docker/.env   # optional: set SMALLTIDE_CONFIG=monitor or engine knobs
docker compose -f docker/compose.yaml up -d
```

On first start the container creates `/data/.env`, probes the GPU, downloads Inkling-2-Mini + DFlash 2 (~22 GB), packs `experts.stide`, and starts listening on `http://127.0.0.1:8000`. See [docker/README.md](docker/README.md) for Podman Quadlet (`systemd`), GPU selection (`SMALLTIDE_HIP_DEVICE`), and building the image locally.

See [Linux Notes](#linux-notes) below for native Linux build details (`./smalltide.sh build`), `amdgpu` sysfs VRAM sizing, `btrfs` compression, `SMALLTIDE_HOST`, and Linux release tarballs.

</details>

---

Modern sparse MoE checkpoints — **Qwen4-35B-A3B-NVFP4** (10,240 NVFP4 experts across 40 hybrid Gated DeltaNet + Qwen Sparse Attention layers, 16.9 GiB experts + 19.1 GiB PLE n-gram table), **Inkling-2-Mini** (3,072 native NVFP4 & MXFP8 experts, ~14.7 GiB + ~7+ GiB dense/KV/vision/drafter) and **Mistral 5 Nano** (native MXFP4 experts, ~46 GiB packed, built-in MTP drafter) — exceed a 16 GB consumer GPU. SmallTide runs the **original Hugging Face checkpoint weights with zero GGUF re-quantization** using [TideLM](https://github.com/raspy135/tideLM)-style adaptive expert residency and custom native **NVIDIA CUDA** (`sm_120`, `sm_89`, `sm_86`, `sm_80`) and **AMD RDNA 4 HIP** (`gfx1201`, `gfx1200`) kernels on Windows and Linux:

- **VRAM-Fluctuation-Resistant Live Adaptation (`v0.4.0`):** continuously monitors OS free VRAM (`DXGI` on Windows WDDM, `amdgpu` sysfs on Linux) and automatically shrinks its **64 MiB segmented VMM expert pool** in-place when another app (browser, 3D tab, TTS, game) claims VRAM — even in the middle of an active generation — then regrows smoothly once VRAM clears (`qwen4` & `inkling2`, CUDA & AMD HIP; also on by default in `nemochonk`, not yet measured there). Measured on **Qwen4-35B-A3B** (RTX PRO 6000): yielding **~4 GiB** mid-decode completes in **`0.44 s`** (`0` NVMe reads) with **`≤ 0.5 s`** max inter-token pause.
- **Qwen4-35B-A3B-NVFP4 Full Engine (Text + Vision + XML Tools + 1M Context):** native 40-layer hybrid Gated DeltaNet + Qwen Sparse Attention (`QSA` indexer + paged FP8 KV up to **1,048,576 tokens**), 4-stream hyper-connections (2D-grid FP16 Tensor Core MMA), zero-copy NVMe PLE n-gram store (`0 GiB VRAM`, configurable RAM LRU), official `<tool_call>` XML parser, **0-idle-VRAM** 27L BF16 vision tower, true multi-lane batched decode (`c=2..8`), **Graph-Captured Mapped Doorbell + Overlapped AVX2/AVX-512-VNNI CPU Miss Execution** on 12–16 GB GPUs (`0.00%` skipped experts, `0` NVMe waits), and lossless speculative decoding via **DFlash 2** (default, **235–834 tok/s** on RTX PRO 6000; **179–414 tok/s** on a 16 GB RTX 5070 Ti even over PCIe Gen3; **140–464 tok/s** on RTX 3090; **100–254 tok/s** on a 16 GB RX 9070 XT; **110–215 tok/s** on a 12 GB RTX 4070 Ti) or built-in **MTP** (`SMALLTIDE_DRAFTER=mtp`). Both `fp8` (`2.18 GiB`, ideal for 12–16 GB cards) and exact native `bf16` (`4.49 GiB`) dense/`lm_head` modes are selectable via `.env`.

- **Native precision on 16 GB GPUs — zero quality loss:** whether on a **16 GB NVIDIA RTX 5080 / 5070 Ti / 5060 Ti / 4080 / 4070 Ti SUPER / 4060 Ti 16 GB** or an **AMD RX 9070 XT / 9060 XT 16 GB**, SmallTide keeps the highest-value native NVFP4/MXFP8 experts resident in dedicated VRAM and services misses inside a single continuous CUDA/HIP graph via its **Mapped Coherent Doorbell** (AVX2 CPU miss overlap on `qwen4`; overlapped In-Place LRU pinned DMA on `inkling2`) with **`0.00%` skipped experts** and **100% bit-exact parity** vs full-resident inference (no 3-bit GGUF degradation). On 24–96 GB cards (RTX 4090 / 3090 / 5090 / RTX PRO 6000 / R9700), all experts fit 100% resident in VRAM.
- **Anti-Loop Default Checkpoint (`Inkling-2-Mini-Unbound-noloop`):** `setup` now downloads [`raspy135/Inkling-2-Mini-Unbound-noloop`](https://huggingface.co/raspy135/Inkling-2-Mini-Unbound-noloop) by default — a weight-level anti-loop checkpoint on top of Unbound v3 (**0/50 loops** on our held-out stress suite with `SMALLTIDE_LOOP_DETECT=0`, **18× higher hard-prompt completion** vs stock base, and **`155/198` (`78.3%`) on GPQA Diamond**). You can switch to stock [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) anytime via `-Repo` / `--repo`.
- **Built-in Vision (0 MB idle VRAM):** full multimodal [image input](#image-input) (PNG/JPEG, OpenAI & Anthropic formats) — the 636 MB vision tower streams layer-by-layer from disk on demand and frees everything immediately after encoding, so vision costs **zero permanent VRAM or RAM**.
- **Lossless Speculative Decoding & Multi-Lane Batching:** accelerates both greedy and sampled generation with [DFlash 2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) or built-in DSpark (**87–126 tok/s** single-stream / up to **195 tok/s** aggregate on RX 9070 XT 16 GB; **173–343 tok/s** single-stream FP8 dense / **156–317 tok/s** BF16 dense, **440 tok/s** aggregate at `c=8`, and up to **528 tok/s** at `c=16` on RTX PRO 6000 Blackwell).
- **Elastic 32K → 192K/256K Unified Paged KV:** starts compact at 32K in VRAM (0 lost expert slots on normal turns), grows dynamically up to **192K** by default on headless 16 GB GPUs (configurable up to Inkling-2-Mini's full native **256K**, or **128K** on 16 GB display GPUs), and offloads idle long-context lanes to pinned host RAM before shrinking back when the server goes idle.

Pre-built releases embed the compiled GPU kernels directly inside a single `smalltide-cli` binary (`.cubin` for NVIDIA `sm_120,sm_89,sm_86,sm_80` or `.hsaco` for AMD `gfx1201,gfx1200`) and dynamically load only the system GPU driver (`nvcuda.dll` / `libcuda.so.1` on NVIDIA, `amdhip64_7.dll` / `libamdhip64.so` on AMD) — **no Rust toolchain, no CUDA Toolkit, no ROCm SDK, and no Python environment required** to install and serve.

## Measured Performance

All numbers below are median decode speeds (**tok/s**, DFlash 2 speculative decoding — built-in MTP for `nemochonk` — `temp=0.6`) measured with `bench/bench.py` (`prose` / `code` / `edit` / `code --thinking` / `random` 8K: 1,024 output tokens, median of 3 runs; `angry-birds` / `mario`: one-shot HTML games, 1 run). Rows marked ***community*** are community-submitted measurements.

| Engine (ver) | GPU / Setup | `prose` | `code` | `edit` | `thinking` | `random` (8K) | `angry-birds` | `mario` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ⚡ `qwen4` (`v0.3.9`) | **RTX PRO 6000** (96 GB, CUDA, Resident, 1M ctx) | **235.1** | **471.1** | **833.9** | **452.7** | **271.3** | **495.7** | **553.0** |
| ⚡ `qwen4` (`v0.3.9`) | **RTX 3090** (24 GB, CUDA `sm_86`, PCIe 4.0 x16, 1M ctx) | **140.1** | **262.5** | **464.0** | **274.9** | **181.4** | **343.7** | **333.3** |
| ⚡ `qwen4` (`v0.3.9`) | **RTX 5070 Ti** (16 GB, CUDA `sm_120`, PCIe 3.0 x16, 32 GB RAM, 256K ctx, `0.00%` skip) | **178.6** | **266.1** | **413.8** | **279.7** | **257.1** | **321.0** | **320.3** |
| ⚡ `qwen4` (`v0.3.9`) | **RTX 5060 Ti** (16 GB, CUDA `sm_120`, PCIe 2.0 x4) *community* | **119** | **147** | **187** | — | — | — | — |
| `qwen4` (`v0.3.4`) | **RTX 4070 Ti** (12 GB, CUDA `sm_89`, PCIe 4.0 x16, 32 GB RAM, 128K ctx) | **109.6** | **138.4** | **214.9** | **147.3** | **126.4** | **176.6** | **182.7** |
| `qwen4` (`v0.3.4`) | **DGX Spark / GB10** (128 GB unified, CUDA `sm_121`, 1M ctx) | **60.6** | **120.1** | **219.1** | **101.6** | **79.8** | **161.7** | **228.8** |
| ⚡ `qwen4` (`v0.3.9`) | **RX 9070 XT** (16 GB, HIP `gfx1201`, Ryzen 5 5600X, 48 GB RAM, Windows, `0.00%` skip) *community* | **99.7** | **146.9** | **254.0** | — | — | — | — |
| ⚡ `qwen4` (`v0.3.9`) | **RX 9060 XT** (16 GB, HIP `gfx1200`, 32 GB RAM, Win 11, monitor, `0.00%` skip) *community* | **62.5** | **105.8** | **165.2** | **91.8** | **72.0** | **95.7** | **106.7** |
| ⚡ `inkling2` (`v0.3.9`) | **RTX PRO 6000** (96 GB, CUDA, FP8 dense) | **173.0** | **218.3** | **330.8** | — | — | — | **342.6** |
| ⚡ `inkling2` (`v0.3.9`) | **RTX PRO 6000** (96 GB, CUDA, BF16 dense) | **155.9** | **207.0** | **317.4** | **266.1** | **136.6** | **290.5** | **281.2** |
| ⚡ `inkling2` (`v0.3.9`) | **RTX 3090** (24 GB, CUDA `sm_86`, PCIe 4.0 x16, BF16 dense) | **96.0** | **117.0** | **193.0** | **153.1** | **107.3** | **168.1** | **178.7** |
| ⚡ `inkling2` (`v0.3.9`) | **RTX 5070 Ti** (16 GB, CUDA `sm_120`, PCIe 3.0 x16, 32 GB RAM, `0.00%` skip) | **111.2** | **117.0** | **165.5** | **131.2** | **108.0** | **144.7** | **141.4** |
| `inkling2` (`v0.3.3`) | **DGX Spark / GB10** (128 GB unified, CUDA `sm_121`, BF16 dense) *community* | **45.8** | **59.7** | **91.5** | **72.4** | **45.9** | **78.5** | **79.0** |
| `inkling2` (`v0.3.0`) | **RX 9070 XT** (16 GB, HIP, headless) | **87.0** | **91.0** | **109.1** | **115.2** | 68.8 / **95.0**† | **114.4** | **126.2** |
| ⚡ `inkling2` (`v0.3.9`) | **RX 9060 XT** (16 GB, HIP `gfx1200`, 32 GB RAM, Win 11, monitor, `threshold`) *community* | **50.1** | **56.7** | **72.4** | **64.6** | **36.3** | **62.8** | **70.4** |
| ⚡ `nemochonk` (`dev`) | **RTX PRO 6000** (96 GB, CUDA, Resident, FP8 dense, MTP depth 3, 128K ctx) — Mistral 5 Nano | **181.3**‡ | **227.4** | **333.0** | — | — | — | — |
| ⚡ `nemochonk` (`dev`) | **DGX Spark / GB10** (128 GB unified, CUDA `sm_121`, Resident, FP8 dense, MTP depth 3, 256K ctx) — Mistral 5 Nano | **42.4**‡ | **56.7** | **77.9** | — | — | — | — |
| ⚡ `nemochonk` (`dev`) | **RTX 5090** (32 GB, CUDA `sm_120`, PCIe 5.0 x16, 52% of experts in VRAM + pinned RAM, FP8 dense, MTP depth 2, 2 lanes, 128K ctx, `0.00%` skip) — Mistral 5 Nano | **167.3**‡ | **199.7** | **264.2** | **199.1** | **126.8** | **169.6** | **200.5** |
| ⚡ `nemochonk` (`dev`) | **RTX 4090** (24 GB, CUDA `sm_89`, PCIe 4.0 x16, 36% of experts in VRAM + pinned RAM, FP8 dense, MTP depth 2, 128K ctx, ≤`0.04%` skip) — Mistral 5 Nano | **110.2**‡ | **128.9** | **167.4** | **121.0** | **106.1** | **145.8** | **153.0** |
| ⚡ `nemochonk` (`dev`) | **RTX 5070 Ti** (16 GB, CUDA `sm_120`, PCIe 4.0 x16, 21% of experts in VRAM + pinned RAM, FP8 dense, MTP depth 1, 64K ctx, ≤`0.51%` skip) — Mistral 5 Nano | **48.5**‡ | **52.3** | **61.8** | **54.0** | **48.7** | **50.7** | **59.4** |

‡ *Mistral 5 Nano `prose` replies end on their own before the 1,024-token cap (291–653 tokens on RTX PRO 6000, 781–963 on DGX Spark, 334–1,024 on RTX 5090, 524–976 on RTX 4090, 183–604 on RTX 5070 Ti), so the `prose` figures are not like-for-like.*

- **Prefill & TTFT:** `qwen4` reaches **10,500–11,800 tok/s** HTTP TTFT on RTX PRO 6000 (`49–130 ms` short, `0.79 s` 8K `random`, `12,969 tok/s` warm CLI), **`3.59 s` 8K** on RTX 3090 24 GB (`21.09 GiB` VRAM, 100% resident), **`201–242 ms` short / `5.53 s` 8K** on RTX 5070 Ti 16 GB (`11.45 GiB` VRAM delta, PCIe 3.0 x16, 32 GB RAM, `0.00%` skipped weight, `0` NVMe reads), **`218–242 ms` short / `9.10 s` 8K** on RTX 4070 Ti 12 GB (`10.31 GiB` VRAM, 32 GB RAM, `0.00%` skipped weight), and **`215–631 ms` short / `6.78–7.66 s` 8K (`~1.2K tok/s`)** on RX 9070 XT 16 GB (Windows 10, 16 GB RAM, monitor on GPU). `inkling2` reaches `74–199 ms` / `0.93 s` (8K) on RTX PRO 6000, **`2.88 s` (8K)** on RTX 3090 24 GB, **`302–406 ms` / `3.25 s` (8K)** on RTX 5070 Ti 16 GB, and **~1,900 tok/s** (`~1,450+` at 58K) on RX 9070 XT. `nemochonk` (Mistral 5 Nano) reaches `41–130 ms` short / `0.30 s` for the 1.1K-token `edit` prompt on RTX PRO 6000, and `132–151 ms` short / `1.08 s` `edit` on DGX Spark; with experts split between VRAM and RAM it is `140–185 ms` short / `0.99 s` `edit` / `15.6 s` 8K on RTX 5090, `405–597 ms` / `4.51 s` / `23.0 s` on RTX 4090, and `477–787 ms` / `8.16 s` / `30.5 s` on RTX 5070 Ti.
- **Drafters & concurrency:** `qwen4` built-in MTP (`SMALLTIDE_DRAFTER=mtp`, 0 extra download) runs `188–295 tok/s` and batched `c=4` reaches **351.4 tok/s** aggregate at 1M context on RTX PRO 6000. On `inkling2`, †DSpark (`SMALLTIDE_DRAFTER=dspark`) wins on synthetic 8K `random` (`95.0 tok/s` on RX 9070 XT); RTX PRO 6000 multi-lane throughput scales from **160.8 tok/s** (`c=1`) to **527.7 tok/s** (`c=16`).
- **12–16 GB adaptive fidelity & community credits:** 12–16 GB GPUs (NVIDIA RTX 50/40/30 12–16 GB & AMD RX 9070 XT / 9060 XT) use TideLM In-Place Per-Layer LRU + Graph-Captured Mapped Doorbell streaming (`qwen4`: Elastic 16K→128K / 32K→256K KV — **`92.3%` Top-1 / `99.6%` Top-5 / `0.046` KL / `+0.002` PPL** vs official `36.9 GiB` **FP8 + BF16 dense** reference across `15.1 GiB` headless, `14.3 GiB` monitor, `11.7 / 10.2 GiB` / 12 GB, and `7.4 GiB` / 8 GB via Tier-1 Pinned DRAM with `0.00%` skipped weight, matching `23.1 GiB` 100%-resident NVFP4 bit-for-bit; verified on real hardware — **RTX 5070 Ti 16 GB** at `11.45 GiB` VRAM / **`179–414 tok/s`** even on PCIe 3.0 x16 and **RTX 4070 Ti 12 GB** at `10.31 GiB` VRAM / **`110–215 tok/s`**, both `0.00%` skip & `0` NVMe — see [Qwen4 Quality & VRAM Scaling Study](docs/qwen4-vram-quality-scaling.md) and [Qwen4 Reasoning Benchmarks](docs/qwen4-benchmarks.md); also supports native 3D BF16 Qwen4 checkpoints such as `Qwen/Qwen4-35B-A3B` and `nokeepai/Qwen4-35B-A3B-Unbound` with automatic NVFP4 packing, or `[1, 128]` FP8 via `SMALLTIDE_QWEN4_BF16_EXPERTS=fp8`; `inkling2`: elastic 32K→192K/128K, **100% bit-exact greedy parity** with `0.00%` skipped experts on `v0.3.9`). DGX Spark / GB10 (`inkling2`) *community* run courtesy of [@limegreenpeper1](https://x.com/limegreenpeper1) (100% resident; GB10 port via PR #6); RTX 5060 Ti 16 GB (`qwen4` `v0.3.9`) *community* run courtesy of GROVR ([@grovr23](https://x.com/grovr23)) (`Unbound NVFP4` + DFlash 2, median of 3, thinking off, PCIe 2.0 x4 slot — **`119 / 147 / 187` tok/s**; also independently verified RTX 5070 Ti at `184 / 290 / 382` tok/s on the same rig); RX 9070 XT 16 GB (`qwen4` `v0.3.9`) *community* run courtesy of [@LOREbeginning](https://x.com/LOREbeginning) on Windows (`Ryzen 5 5600X`, `48 GB` RAM, `Qwen4-35B-A3B-NVFP4`, `0.00%` skip — **`99.7 / 146.9 / 254.0` tok/s**, **+70% to +100%** / up to `2.00×` over same-day `v0.3.2` `58.5 / 76.7 / 127.0` tok/s on the same machine & config; `inkling2` flat at `78.3 / 85.9 / 89.2` vs `83.9 / 86.7 / 88.2` tok/s); RX 9060 XT 16 GB (`qwen4` & `inkling2` `v0.3.9`) *community* full 7-workload suites courtesy of Eoghan Hanley ([@XByteBard](https://x.com/XByteBard), issues #16 & #17) on Windows 11 (`i5-13400F`, `32 GB` RAM, monitor on GPU — `qwen4` `Unbound v1.3`, `9400 MB` VRAM / `9216 MB` RAM, `0.00%` skip, `0` disk reads: **`62.5 / 105.8 / 165.2 / 91.8 / 72.0 / 95.7 / 106.7` tok/s**, **+52% to +95%** / up to `1.95×` over `v0.3.3` on the same machine & seeds, short TTFT `357–399 ms`, WDDM Shared GPU memory dropping from `8.30 GiB` to `0.45 GiB` (`-95%`); stock `RadixArk/Qwen4-35B-A3B-NVFP4`: `57.8 / 87.6 / 122.1` tok/s, `+47% to +56%`, `0.48 GiB` shared GPU memory; `inkling2` `Unbound-noloop`, `128K` elastic `k8v4`, `threshold` `0.10`/`0.08`, `0` disk: **`50.1 / 56.7 / 72.4 / 64.6 / 36.3 / 62.8 / 70.4` tok/s**, `0.68 GiB` shared GPU memory).

<details>
<summary><strong>Details: Multi-Lane Scaling &amp; 16 GB Top-1 Agreement</strong></summary>

**Multi-lane aggregate throughput (`inkling2`, RTX PRO 6000 Blackwell, 512 tokens/req, `temp=0.6`, native BF16 dense + FP8 KV):**

| Concurrent lanes (`c`) | `c = 1` *(DFlash 2)* | `c = 2` | `c = 4` | `c = 8` | `c = 12` | `c = 16` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Aggregate decode** | **160.8 tok/s** | **239.1 tok/s** | **312.0 tok/s** | **440.1 tok/s** | **512.8 tok/s** | **527.7 tok/s** |
| **Per-request decode** | 160.8 tok/s | 119.5 tok/s | 78.0 tok/s | 55.0 tok/s | 42.7 tok/s | 33.0 tok/s |

**Top-1 agreement with the full model (`inkling2`, RX 9070 XT 16 GB headless, `bench/agreement.py`, 12,086 positions — [how to run](#top-1-agreement-with-the-full-model)):**

| Workload | Positions | Draft-verify passes | Single-token steps | Skipped routing weight (verify / single) |
| --- | ---: | ---: | ---: | ---: |
| `prose` | 3,072 | 96.1% | 95.8% | 0.5% / 0.6% |
| `code` | 3,072 | 96.5% | 96.3% | 1.0% / 0.9% |
| `edit` | 2,870 | 95.4% | 96.2% | 1.1% / 0.6% |
| `long` (9K-token repo prompt) | 3,072 | 95.4% | 96.6% | 1.7% / 0.9% |
| **all** | **12,086** | **95.9%** | **96.2%** | |

*Against a lossless native BF16 dense reference (`SMALLTIDE_DENSE_FMT=bf16`, `exact` rescue, 0% skipped experts), default `fp8` dense + adaptive residency achieves **95.12%** verify / **94.92%** single-step top-1 agreement (512 positions), and **93.75%** verify agreement at **60.5 tok/s** even with the entire 256K KV pool allocated in VRAM.*

</details>

---

## Requirements

- **GPU (12–16 GB+ VRAM; 24–32 GB+ system RAM recommended for 12 GB GPUs):**
  - **NVIDIA CUDA:** RTX 50-series / RTX PRO Blackwell (`sm_120`: RTX 5070 12 GB, 5060 Ti 16 GB, 5070 Ti, 5080, 5090, RTX PRO 4000/4500/6000), **DGX Spark / GB10** (`sm_121`, `aarch64` Linux, 128 GB unified memory), RTX 40-series Ada (`sm_89`: RTX 4070 / 4070 SUPER / 4070 Ti 12 GB, 4060 Ti 16 GB, 4070 Ti SUPER, 4080, 4080 SUPER, 4090), or RTX 30-series / Ampere (`sm_86` / `sm_80`: RTX 3060 12 GB, 3090, 3090 Ti, RTX A4000, A5000, A100).
  - **AMD Radeon RDNA 4:** **RX 9070 XT** (developed & measured here), **RX 9060 XT 16 GB** (verified by community), or **RX 9070 / Radeon AI PRO R9700 32 GB**. See [Supported cards](#supported-cards).
- **OS:** Windows 11 (64-bit) or Linux (`x86-64` / `aarch64`)
- **Driver / Runtime:**
  - **NVIDIA (Windows & Linux):** standard GeForce / NVIDIA driver (`nvcuda.dll` / `libcuda.so.1` — **no CUDA Toolkit install needed at runtime**).
  - **AMD Windows:** **AMD Software: Adrenalin Edition 26.10.44 (ROCm / AI preview, `32.0.31044.16`)** (ships `amdhip64_7.dll` and fixes the `ROCm/TheRock#7221` WDDM ~9–10 GB residency cap bug — no ROCm SDK needed). Note: mainstream gaming Adrenalin branches such as `26.11.2` may still hit that ~9–10 GB cap; if staying on a gaming branch, set `SMALLTIDE_RESIDENT_CAP=reservation` in `.env` (see [LIMITATIONS.md](LIMITATIONS.md)).
  - **AMD Linux:** kernel `amdgpu` driver with `/dev/kfd` and `/dev/dri` access (`video` / `render` groups), plus either the turnkey Docker/Podman container ([docker/README.md](docker/README.md)) or a host **ROCm HIP runtime** (6.x / 7.x / 10.x with RDNA 4 support, `libamdhip64.so`).
- **System RAM:** 32 GB recommended on 16 GB GPUs (10–16 GB holds the warm RAM expert tier so misses rescue over PCIe instead of NVMe)
- **Disk:** ~36 GB free on NVMe for Inkling-2-Mini (~20.2 GB checkpoint + ~14.7 GB `experts.stide`), or ~66 GB for Qwen4-35B-A3B-NVFP4 (~46.9 GB checkpoint + ~16.9 GB `experts_nvfp4.stide` + ~1 GB optional DFlash 2), or ~115 GB for Mistral 5 Nano (~63 GB checkpoint + ~46 GiB `experts_mxfp4.stide`)

### Supported cards

The CUDA release embeds multi-arch `.cubin` kernels (`sm_120`, `sm_89`, `sm_86`, `sm_80`); the AMD release embeds `.hsaco` kernels (`gfx1201`, `gfx1200`). SmallTide automatically selects the matching kernel build for the card it finds.

| Card | Backend / Kernel | Recommended `.env` Profile | Status |
| --- | --- | --- | --- |
| **RTX 5070 / 4070 Ti / 4070 S / 4070 / 3060 (12 GB)** | CUDA `sm_120` / `sm_89` / `sm_86` | `auto-profile --qwen4` | **Measured on RTX 4070 Ti 12 GB (PCIe 4.0 x16, 32 GB RAM):** Qwen4 **110–215 tok/s** at **128K** ctx (`10.31 GiB` VRAM, In-Place LRU, `0.00%` skipped weight, `0` NVMe reads). |
| **RTX 5080 / 5070 Ti / 5060 Ti (16 GB)** | CUDA `sm_120` | `.env.{inkling2,qwen4}.cuda-16gb-{monitor,headless}` | **Measured on RTX 5070 Ti 16 GB:** Qwen4 `v0.3.9` **179–414 tok/s** at **256K** ctx (`11.45 GiB` VRAM, PCIe 3.0 x16, `0.00%` skipped weight, `0` NVMe reads). **Verified on RTX 5060 Ti 16 GB (community):** Qwen4 `v0.3.9` **119–187 tok/s** median (`Unbound NVFP4`, PCIe 2.0 x4 slot, courtesy of [@grovr23](https://x.com/grovr23)). Mistral 5 Nano on RTX 5070 Ti: **49–62 tok/s** (21% of experts in VRAM, 64K ctx, ≤`0.51%` skipped weight). |
| **RTX 4080 / 4070 Ti SUPER / 4060 Ti (16 GB)** | CUDA `sm_89` | `.env.{inkling2,qwen4}.cuda-16gb-{monitor,headless}` | Target 16 GB Ada Lovelace profile (native FP8 unpack + Tensor Core MMA; Qwen4: **256K** ctx). |
| **RTX 4090 / 3090 / 3090 Ti / RTX PRO 4000 (24 GB)** | CUDA `sm_89` / `sm_86` / `sm_120` | `.env.{inkling2,qwen4}.cuda-24gb` | **Measured on RTX 3090 24 GB (`sm_86`):** Qwen4 **123–386 tok/s** (100% resident, `21.09 GiB` VRAM, elastic **1M** ctx); Inkling-2: 100% resident, elastic 32K→192K. **Measured on RTX 4090 24 GB:** Mistral 5 Nano **106–167 tok/s** (36% of experts in VRAM, 128K ctx, ≤`0.04%` skipped weight, `0` NVMe reads). |
| **RTX 5090 (32 GB)** | CUDA `sm_120` | `.env.{inkling2,qwen4}.rtx-5090` | Inkling-2: 100% resident, 256K BF16 dense; Qwen4: **1M** ctx, 2 lanes (TideLM VRAM + pinned RAM, or 256K 100% VRAM). **Measured:** Mistral 5 Nano **127–264 tok/s** (52% of experts in VRAM, 2 lanes, 128K ctx, `0.00%` skipped weight). |
| **RTX PRO 6000 Blackwell (96 GB)** | CUDA `sm_120` | `.env.{inkling2,qwen4}.rtx-pro-6000` | **Developed & measured on this card** (Inkling-2: 156–303 tok/s; Qwen4: **192–789 tok/s**; Mistral 5 Nano: **181–333 tok/s**, 100% resident). |
| **DGX Spark / NVIDIA GB10 (128 GB unified)** | CUDA `sm_121` | `.env.{inkling2,qwen4}.dgx-spark` | **Verified on GB10** (100% resident; Qwen4: **61–229 tok/s** at **1M** ctx; Inkling-2: 46–92 tok/s; Mistral 5 Nano: **42–78 tok/s** via `.env.nemochonk.dgx-spark`). |
| **Radeon RX 9070 XT (16 GB)** | HIP `gfx1201` | `.env.{inkling2,qwen4}.{headless,monitor}` | **Developed & measured on this card** (Qwen4 `v0.3.9`: **100–254 tok/s** median, `0.00%` skip, courtesy of [@LOREbeginning](https://x.com/LOREbeginning); Inkling-2: 87–126 tok/s). |
| **Radeon RX 9060 XT 16 GB** | HIP `gfx1200` | `.env.{inkling2,qwen4}.{monitor,headless}` | **Verified (community full 7-workload suites on Windows 11, monitor on GPU, courtesy of [@XByteBard](https://x.com/XByteBard)):** Qwen4 `v0.3.9` **62.5–165.2 tok/s** (`Unbound v1.3`, `0.00%` skip, `0` disk, `0.45 GiB` shared GPU memory); Inkling-2 `v0.3.9` **50.1–72.4 tok/s** (`threshold`, `0` disk). |
| **Radeon RX 9070 / AI PRO R9700 (32 GB)** | HIP `gfx1201` | `.env.{inkling2,qwen4}.headless` | Same `gfx1201` kernels (R9700 fits 100% experts + BF16 dense). |

`.\smalltide.cmd probe` on Windows (or `./smalltide.sh probe` on Linux — the first step of `setup`, before the model download) prints the card, its architecture and the kernel build chosen, and runs a test kernel on the card. If you run an RX 9070 or an R9700, please open an issue with your `probe` output and numbers!

The RX 9070 GRE is `gfx1201` as well and loads the same kernels as the RX 9070 XT. The 8 GB RX 9060 XT and RX 9060 are not a target: the dense weights, KV cache and drafter take about 6 GB before the first expert. RDNA 3 and older cards are not supported. Details in [LIMITATIONS.md](LIMITATIONS.md).

---

## API Endpoints

| Method & Path | Description |
| --- | --- |
| `POST /v1/chat/completions` | OpenAI Chat Completions (streaming SSE & non-streaming, `reasoning_content`, `reasoning_effort`, tool calls, image input, `cache_prompt`) |
| `POST /v1/completions` | OpenAI Legacy Completions (streaming & non-streaming) |
| `GET  /v1/models` | Lists the active served model (`inkling-2-mini`, `qwen4-35b-a3b` or `mistral-nano`) |
| `GET  /expert-map` | Live WebGL/Grid expert residency & routing visualizer |
| `GET  /v1/tide/stats` | Live TideLM telemetry (tok/s, hit rates by zone, rescues, skipped weight, VRAM) |
| `POST /v1/tide/config` | Live runtime tuning of `rescue_mode`, `rescue_threshold` and `rescue_auto_gate` |
| `GET  /health` | Health check |

Quick `curl` smoke test (`curl.exe` on Windows PowerShell, `curl` on Linux):

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Say hello in 10 words."}],"max_tokens":64}'
```

---

## Image Input

Both **Qwen4-35B-A3B** (27-layer BF16 ViT, 32×32 merged patches, ~0.2 s/image on RTX PRO 6000) and **Inkling-2-Mini** (23-layer BF16 ViT, 636 MB, 40×40 patches) read images on demand: the vision tower stays on disk and streams through the GPU one layer at a time while an image is encoded, then all temporary buffers are freed immediately. Nothing stays resident in RAM or VRAM, so text-only use is unaffected.

Send images as content parts of a user (or tool) message, in the OpenAI format with a base64 `data:` URL:

```json
{"role": "user", "content": [
  {"type": "text", "text": "What is in this picture?"},
  {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo..."}}
]}
```

- **Formats:** PNG and JPEG. Anthropic-style parts (`{"type": "image", "source": {"type": "base64", "data": "..."}}`) are accepted too. `http(s)` image URLs are not fetched; send the image data.
- **Cost:** an image is used at its own resolution, one token per 40 × 40 pixel cell: 1024 × 1024 is 676 tokens, 1920 × 1080 is 1,296. Larger images are scaled down to `SMALLTIDE_VISION_MAX_TOKENS`.
- **Time:** encoding takes about 0.3 s for 1024 × 1024 and 0.8 s for 1920 × 1080 (RX 9070 XT), plus the prefill of the image's tokens. It uses 40–240 MB of VRAM for the duration of the encode.
- **Caching:** the prefix cache keys image positions by the image's content, so a follow-up turn or a repeated request does not encode or prefill the image again.

---

## How SmallTide Works

1. **Loop-aware adaptive residency (TideLM).** Inkling-2-Mini runs 24 physical MoE layers as 48 logical layers: 6 Prelude layers, 12 Loop Core layers executed **3 times per token**, and 6 Coda layers. SmallTide tracks every router pick into persistent routing priors (`<MODEL_DIR>/tide_priors.json`), automatically seeded on first boot from `profiles/inkling2-mini-priors.json` (aggregate routing shares only, zero user text). Value-per-byte placement prioritizes the 3× Loop Core first (~98%+ hit rate in VRAM), filling the rest of dedicated VRAM with the hottest Prelude NVFP4 and Coda MXFP8 experts.
2. **Residency-aware VRAM sizing (DXGI on Windows, amdgpu sysfs on Linux).** On Windows WDDM, `hipMemGetInfo` reports shared system RAM as free VRAM, causing oversized allocations to silently drop ~10× in bandwidth over PCIe; on Linux, HIP's free-memory figure omits desktop VRAM usage. With `SMALLTIDE_POOL_BUDGET=resident` (default), SmallTide queries DXGI's local residency budget on Windows (or `amdgpu` sysfs `mem_info_vram_{used,total}` on Linux) and probes copy bandwidth across every 256 MiB window at startup (`fit_pools_to_resident`) so 100% of active expert slots stay on dedicated GDDR6.
3. **2-Stage Miss Handling + Fused GPU Spin-Wait Rescue.** Non-VRAM experts live warm in host RAM (`SMALLTIDE_RAM_GB=16`: every expert that is not on the card plus the ones most likely to leave it; a stray one is read back in the background) backed by 4 KB-aligned direct NVMe reads (`FILE_FLAG_NO_BUFFERING` on Windows, `O_DIRECT` on Linux) from `experts.stide`. Misses above each zone's gate, up to per-zone budgets of `33/30/35` per step, are copied over PCIe on a dedicated DMA stream and synchronized on-GPU by a fused HIP spin-wait + route-patch kernel (`SMALLTIDE_RESCUE_WAIT=spin`), while the rest are skipped and renormalized. The gates start at `0.07` and are adjusted while decoding so each zone spends about 80% of its budget (`SMALLTIDE_RESCUE_AUTO_GATE=1`). Hot misses promote asynchronously in the background.
4. **Lossless DFlash 2 & DSpark Speculative Decoding.** SmallTide supports both [`incoai/Inkling-2-Mini-DFlash2`](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) (5 sliding-window layers with 2-tap grouped dynamic convolutions and a pairwise candidate path selector, ~428 MiB VRAM in FP8 with zero global KV and host-RAM codebooks) and Inkling-2-Mini's built-in 3-layer DSpark drafter (`mtp.safetensors`). Both draft up to 7 tokens per step with confidence-gated adaptive depth. Verification uses GPU-side top-k/top-p filtering (`smalltide_logits_filter_rows`) and exact lossless rejection sampling (including sparse top-16 proposal distributions `q` for DFlash 2 at `temperature > 0`), accelerating both greedy and stochastic sampling without altering the target distribution.
5. **Unified Elastic Paged K8/V4 KV & Prefix Caching.** All 40 local sliding-window layers, 8 global layers, and 5 DFlash 2 drafter layers share one unified paged KV pool (`SMALLTIDE_KV_INITIAL_TOKENS=32768` → `SMALLTIDE_KV_TOKENS=196608` headless / `131072` monitor, extendable up to `262144`) with asymmetric **`k8v4`** global quantization (`SMALLTIDE_KV_FMT=k8v4`: FP8 E4M3 keys + per-32-group asymmetric INT4 values, saving ~708 MiB at 192K / ~944 MiB at 256K). Extra serving lanes cost only **~3.7 MiB VRAM and 0 extra host RAM**. On long prompts, the pool grows dynamically by borrowing tail NVFP4 expert slots; after `SMALLTIDE_KV_IDLE_SHRINK_SECS` (default 5 min) of server idleness, blocking lanes are snapshotted into the pinned host-RAM prefix cache first and the pool shrinks back to 32K, returning all borrowed expert slots to VRAM.
6. **Zero-Idle-VRAM Streaming Vision.** Unlike static `mmproj` loaders that permanently occupy ~640 MB of VRAM, SmallTide streams Inkling-2-Mini's 636 MB vision tower directly from the checkpoint file one layer at a time during image encoding (~0.3 s for 1024×1024, ~0.8 s for 1920×1080) and immediately frees all temporary buffers (40–240 MB peak). Encoded image tokens are content-hashed into the prefix cache so follow-up turns reuse them without re-encoding.

---

## Tuning `.env`

Edit `.env` and restart `.\smalltide.cmd serve` (Windows) or `./smalltide.sh serve` (Linux). Key knobs:

| Setting | Default | What it controls |
| --- | --- | --- |
| `SMALLTIDE_ENGINE` | `inkling2` | Engine selection: `inkling2` (default), `qwen4`, or `auto` (detects model type from `SMALLTIDE_MODEL_DIR/config.json`). |
| `SMALLTIDE_MAX_CTX` / `SMALLTIDE_KV_TOKENS` | `196608` *(headless)* / `131072` *(monitor)* | *(Inkling-2)* Context length & unified paged KV pool ceiling across all lanes (`192K` headless default, up to `262144` / 256K; `128K` on display GPU). *(Qwen4 uses `SMALLTIDE_MAX_SEQ` up to `1048576` / 1M, plus optional `SMALLTIDE_KV_POOL_TOKENS` >= `SMALLTIDE_MAX_SEQ` — e.g. `2097152` on 96–128 GB GPUs — for shared multi-lane KV capacity; unset/`0` matches `SMALLTIDE_MAX_SEQ`.)* |
| `SMALLTIDE_QWEN4_DENSE` / `SMALLTIDE_QWEN4_LM_HEAD` | `fp8` / `fp8` | *(Qwen4)* Dense & `lm_head` precision: `fp8` (`2.18 GiB`, recommended on 16 GB cards) or `bf16` (`4.49 GiB`, exact native checkpoint weights). |
| `SMALLTIDE_EXPERT_VRAM_MB` / `SMALLTIDE_EXPERT_RAM_MB` / `SMALLTIDE_PLE_RAM_MB` | `0` / `4096` / `64` | *(Qwen4)* TideLM Tier-0 VRAM expert cap (`0` = auto-fill remaining VRAM), Tier-1 warm RAM expert cap (`0` = off when 100% VRAM resident), and hot-row RAM LRU for the zero-copy NVMe PLE n-gram table. |
| `SMALLTIDE_TEMPERATURE` | `0.6` *(Qwen4 & Inkling-2)* | Default sampling temperature for answers when a request omits `temperature`. |
| `SMALLTIDE_THINKING_TEMPERATURE` | `0.93` *(Qwen4)* | Default sampling temperature inside `<think>` blocks (Qwen4 & Inkling-2-Mini; breaks repetition ruts while keeping final answers clean at `0.6`). |
| `SMALLTIDE_THERMAL_KICK` | `0` *(opt-in)* | Optional Adaptive Thermal-Kick inside `<think>` (Qwen4): when enabled (`1`), transiently boosts temperature (`+0.22` for `12` tokens, capped safely at `0.98` below the `1.0` cliff) if a repetition loop is detected, then cools back cleanly (`0` = off by default to avoid false positives on math/LaTeX; also `SMALLTIDE_THERMAL_KICK_TOKENS`, `SMALLTIDE_THERMAL_KICK_DELTA`). |
| `SMALLTIDE_KV_INITIAL_TOKENS` / `SMALLTIDE_KV_IDLE_SHRINK_SECS` | `32768` / `300` | Elastic KV starting size in VRAM and idle timeout (seconds, `0` = off) before offloading expanded lanes to RAM prefix cache and shrinking back to baseline. |
| `SMALLTIDE_KV_FMT` | `k8v4` | Global KV format: `k8v4` (FP8 keys + Q4 values, saves ~708 MiB @ 192K / ~944 MiB @ 256K) or `fp8` (full FP8 K/V). |
| `SMALLTIDE_DENSE_FMT` | `fp8` | Dense weight precision (attention projections, loop controllers, `unembed`): `fp8` (~1.10 GiB VRAM; recommended on 16 GB) or `bf16` (~2.15 GiB, exact native checkpoint weights for 32 GB R9700 / parity evals). |
| `SMALLTIDE_LANES` | `4` | Concurrent serving lanes (all lanes share the unified paged KV pool; each extra lane costs only ~3.7 MiB VRAM and 0 extra host RAM). |
| `SMALLTIDE_RESCUE_MODE` | `threshold` | `threshold` (balanced), `exact` (copy every miss, bit-exact MoE), or `disabled` (fastest, skip inline misses). |
| `SMALLTIDE_RESCUE_THRESHOLD` / `..._CORE` | `0.07` / `0.07` | Routing-weight gate for inline rescues (Prelude & Coda / Loop Core). Lower gates rescue more: better fidelity, slower decode (a rescue costs about 0.7 ms). |
| `SMALLTIDE_RESCUE_MUST_THRESHOLD` | `0.25` | Missing experts at or above this routing share **always** rescue regardless of zone budgets or auto-gate (`0` = off), preventing sudden domain/language switches from dropping dominant specialist experts. |
| `SMALLTIDE_BACKEND` | `auto` | GPU backend selection: `auto` (prefers the initialized discrete GPU), `cuda` (NVIDIA), or `hip` (AMD RDNA 4). |
| `SMALLTIDE_LOOP_DETECT` | `0` | Runtime repetition loop detector (`0` = off by default since `Inkling-2-Mini-Unbound-noloop` eliminates loops in weights; set `1` if running stock `thinkingmachines/Inkling-2-Mini`). |
| `SMALLTIDE_RESCUE_BUDGET_PRELUDE` / `_CORE` / `_CODA` | `33` / `30` / `35` | Per-token inline rescue caps per architectural zone. |
| `SMALLTIDE_RESCUE_AUTO_GATE` | `1` | `1` adjusts each zone's gate while decoding so the zone uses about 80% of its rescue budget (`SMALLTIDE_RESCUE_AUTO_TARGET`): it starts at the threshold above, falls while budget is left over and rises when the zone goes over. The gate stays within `SMALLTIDE_RESCUE_AUTO_MIN`..`_MAX` (`0.03`..`0.5`). A zone with fewer misses than its budget ends at the lower bound. |
| `SMALLTIDE_PREFILL_CHUNK` | `1024` | Tokens per prefill chunk (64 to 1024). Larger chunks read a prompt faster for more scratch VRAM: 1024 costs about 80 resident experts against 256 and is almost twice as fast. |
| `SMALLTIDE_ATTN_VTILES` | `all` | Prefill attention reads value vectors decoded once per layer pass. `all` spends 256 MiB of VRAM (capped at 128K positions, ~55 resident experts; prompts past 128K fall back to on-the-fly V decode) and reads a 58K-token prompt a third faster; `local` spends 4 MiB; `0` is off. |
| `SMALLTIDE_BATCH_RESCUE` | `1` | Two requests at once are decoded as one batch; `1` rescues missing experts for the batch like a draft-verify pass, `0` skips them (faster, lower fidelity). |
| `SMALLTIDE_IDLE_HEARTBEAT_MS` | `1000` | Idle GPU heartbeat; keep it on when no monitor is plugged into the card (see below). `0` turns it off. |
| `SMALLTIDE_SPEC` | `1` | Enable (`1`) or disable (`0`) speculative decoding. |
| `SMALLTIDE_DRAFTER` | `auto` *(Inkling-2)* / `dflash2` *(Qwen4)* | Drafter backend: `dflash2`, `dspark` *(Inkling-2)*, `mtp` *(Qwen4 built-in, depth `SMALLTIDE_MTP_K`, default `3`)*, `auto`, or `none`. Set `SMALLTIDE_DFLASH2_DIR` for a custom DFlash 2 path. |
| `SMALLTIDE_VISION` / `SMALLTIDE_VISION_MAX_TOKENS` | `1` / `1536` | Image input on (`1`) or off (`0`), and the most tokens one image takes (larger images are scaled down). |
| `SMALLTIDE_RAM_PINNED_GB` | `0` | Experimental. This much of the RAM tier in page-locked memory: those experts upload to the card without a copy into the staging buffer (`2`: about 3% faster decode on a 12K-token prompt). Capped at 3; with 5 the server lost the GPU context, see [LIMITATIONS.md](LIMITATIONS.md). |
| `SMALLTIDE_RAM_GB` | `16` | Host RAM tier for non-VRAM experts. It has to hold every expert that is not on the card (about 4.8 MiB each) with room to spare; `16` holds all 3,072. Set `10` when the monitor is on the motherboard (see below). |
| `SMALLTIDE_HOST` / `SMALLTIDE_PORT` | `127.0.0.1` / `8000` | Server bind address (`0.0.0.0` to listen on all interfaces) and port. |

> **Getting maximum resident experts:** Closing VRAM-heavy desktop apps (browsers with many tabs, Creative Cloud, games, hardware-accelerated Electron apps) before launching `serve` directly increases the number of experts SmallTide can keep resident on the card. Run `.\smalltide.cmd vram-probe` (Windows) or `./smalltide.sh vram-probe` (Linux) anytime to inspect your card's current resident headroom.

To reset learned routing priors back to the bundled seed, delete `models/Inkling-2-Mini-Unbound-noloop/tide_priors.json` and restart the server.

---

## Monitor on the card or on the motherboard

Where the monitor cable goes decides how much of the 16 GB the model gets. A 4K desktop, a browser and a few Electron apps hold 3 to 5 GB of the card when the monitor is plugged into it; with the cable on the motherboard (the Ryzen's integrated graphics draws the desktop) the card holds nothing but the model.

| | Monitor on the RX 9070 XT | Monitor on the motherboard |
| --- | --- | --- |
| Resident experts (4 lanes, elastic KV from 32K, drafter on) | about 1,750–1,900 of 3,072 *(up to 128K)* | about 2,350–2,550 of 3,072 *(up to 192K, max 256K)* |
| Routing weight they cover | about 91–94% | about 98–99% |
| Desktop apps and the model | compete for VRAM: when the desktop's share grows, Windows moves part of the model to system RAM and decode drops to a quarter of its speed until the server is restarted | separate: the desktop uses system RAM through the integrated graphics |
| A rescue that stalls for more than about 2 s | Windows resets the graphics driver (`hipError_t=719`), the server exits | no driver reset was seen (nothing else asks for the card) |
| An idle card | stays awake (it draws the desktop) | is put to sleep by the driver unless the heartbeat runs: see below |
| System RAM | the desktop's graphics memory is on the card | the desktop's graphics memory comes out of system RAM (1 to 4 GB) |

**Setting it up with the monitor on the motherboard**

1. Move the cable to the motherboard's video output and **reboot**: programs keep using the graphics card they started on, so until then the desktop still sits on the 9070 XT.
2. Copy `.env.inkling2.headless.example` to `.env.headless` (`copy` on Windows / `cp` on Linux) and set `SMALLTIDE_RAM_GB=10`: the desktop now lives in system RAM too.
3. Start the server (`.\smalltide.cmd serve .env.headless` on Windows, `./smalltide.sh serve .env.headless` on Linux). The startup line should show `VRAM free: … /15.92 GiB` (the engine picks the discrete card by itself; `SMALLTIDE_HIP_DEVICE` overrides it) and a resident count well above 2,000.
4. *(Windows)* Leave `SMALLTIDE_IDLE_HEARTBEAT_MS=1000` at its default. Radeon drivers 26.5.1 and later put a card with no display to sleep about 10 seconds after its last GPU work, and Windows first moves everything in the card's memory - the whole model - into system RAM, which exhausts a 32 GB machine within seconds ([ROCm/TheRock#7221](https://github.com/ROCm/TheRock/issues/7221)). The heartbeat is a few milliseconds of GPU work once a second from the moment the server starts, loading included, and keeps the card awake. AMD reports the driver bug fixed in Adrenalin 26.9.2; that was not verified here, and 26.10.44 (build 32.0.31044.16) still has it.
5. Run one server at a time. A second one would load a second copy of the model next to the first; it now stops at once with `cannot listen on …`.

**Keeping the monitor on the RX 9070 XT (avoiding glitches and interference)**

1. Copy `.env.inkling2.monitor.example` to `.env.monitor` and launch with `.\smalltide.cmd serve .env.monitor` (Windows) or `./smalltide.sh serve .env.monitor` (Linux). It uses elastic 128K KV starting at 32K (`SMALLTIDE_KV_INITIAL_TOKENS=32768`), `SMALLTIDE_PREFILL_CHUNK=512`, and `SMALLTIDE_ATTN_VTILES=local` to reclaim VRAM for resident experts while leaving headroom for the desktop. (Use `.env.inkling2.headless.example` → `.env.headless` for elastic 192K — extendable up to 256K — when the monitor is on the motherboard.)
2. *(Windows)* **Move your browser / chat client to integrated graphics** if your CPU has an iGPU. Running Edge/Chromium on the 9070 XT alongside HIP compute can cause AMD D3D11/MPO speckled tile glitches inside browser windows and lowers decode tok/s because every streamed token repaints on the same GPU:
   - Open **Windows Settings → System → Display → Graphics**.
   - Select your browser or chat app. If it is not in the list, click **Add desktop app** (or **Browse**) and pick its `.exe` — for Microsoft Edge, `C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe`.
   - Set **GPU preference** to **Power saving** (integrated graphics).
   - Fully close the app (for Edge, close background `msedge.exe` processes in Task Manager or turn off *Startup boost*) and reopen it. Verify in `edge://gpu` that `GL_RENDERER` shows your integrated GPU instead of the RX 9070 XT.
   - *(Without an iGPU, turn off **Use graphics acceleration when available** in browser settings, or switch `edge://flags/#use-angle` from `Default` to `OpenGL` / `D3D9`.)*
3. Closing other VRAM-heavy apps before starting the server buys additional resident experts.

---

## Benchmarking

With the server running in another terminal (`.\smalltide.cmd serve` on Windows, `./smalltide.sh serve` on Linux; requires Python 3, standard library only):

```powershell
# Windows (PowerShell):
.\smalltide.cmd bench --workload prose --runs 3 --out results\prose.json
# every workload: prose, code, edit, random (--isl 8192), angry-birds, mario
foreach ($w in "prose","code","edit","random","angry-birds","mario") { .\smalltide.cmd bench --workload $w --out "results\$w.json" }
```

```bash
# Linux:
./smalltide.sh bench --workload prose --runs 3 --out results/prose.json
```

Each run prints decode speed, TTFT, skipped routing weight, inline rescues/token, VRAM hit rates by zone and disk reads; `--out` writes the summary JSON, and the one-shot games are saved to `results/oneshots/`.

### Top-1 agreement with the full model

Adaptive expert loading skips low-weight experts that are not on the card (see [LIMITATIONS.md](LIMITATIONS.md)). `bench/agreement.py` measures how often that changes the most likely next token. A reference pass runs every routed expert (`SMALLTIDE_RESCUE_MODE=exact`, `SMALLTIDE_SPEC=0`) and saves its greedy tokens. A second pass with your settings is fed those tokens one position at a time, and its own top choice is compared with the reference's at each position, once through draft-verify passes (the path speculative decoding uses) and once through single-token steps.

Stop the server first (the test needs the card to itself):

```bash
python3 bench/agreement.py                                            # 4 workloads x 3 prompts x 1,024 tokens, about 12 minutes
python3 bench/agreement.py --workloads prose code --runs 1 --tokens 256   # about 2 minutes
```

The results are in [Measured Performance](#measured-performance).

---

## Building from Source

Only needed if you want to modify the Rust engine or CUDA/HIP kernels, or choose specific GPU kernel targets (`SMALLTIDE_CUDA_ARCH`, default `sm_120,sm_89,sm_86,sm_80`; `SMALLTIDE_HIP_ARCH`, default `gfx1201,gfx1200`):

- **NVIDIA CUDA prerequisites (Windows & Linux):** [Rust](https://rustup.rs/) + **NVIDIA CUDA Toolkit 12.8+** (`nvcc`, auto-detected via `SMALLTIDE_NVCC`, `CUDA_PATH`, or standard install paths; on Windows, MSVC Build Tools `cl.exe` is auto-detected via `vswhere.exe`).
- **AMD ROCm HIP prerequisites:** [Rust](https://rustup.rs/) + **AMD ROCm HIP SDK** (`hipcc`, auto-detected via `SMALLTIDE_HIPCC`, `ROCM_PATH` / `HIP_PATH`, or standard install paths).

```powershell
# Windows:
git clone https://github.com/raspy135/SmallTide.git
cd SmallTide
.\smalltide.cmd build
.\smalltide.cmd setup-qwen4           # or .\smalltide.cmd setup (for Inkling-2-Mini)
.\smalltide.cmd serve .env.qwen4      # or .env.inkling2.cuda-16gb-monitor / .env.qwen4.rtx-pro-6000

# Standalone Windows release zip (for GitHub Releases):
powershell -ExecutionPolicy Bypass -File .\scripts\package-release.ps1 -Backend cuda
powershell -ExecutionPolicy Bypass -File .\scripts\package-release.ps1 -Backend hip
```

```bash
# Linux:
git clone https://github.com/raspy135/SmallTide.git
cd SmallTide
./smalltide.sh build      # or: scripts/build.sh --test
./smalltide.sh setup-qwen4 # or ./smalltide.sh setup (for Inkling-2-Mini)
./smalltide.sh serve .env.qwen4

# Standalone Linux release tarball (still requires libamdhip64.so on the target host):
scripts/package-release.sh
```

---

## Linux Notes

Windows and Linux share the same engine and HIP kernels; only the platform layer differs (expert reads use `O_DIRECT`, the HIP runtime is `libamdhip64.so`), and `smalltide.sh` replaces `smalltide.cmd` / `smalltide.ps1` with the same commands and `.env` files.

**Status:** tested on an RX 9070 XT (Fedora, ROCm HIP runtime 7.1, monitor on the card). GitHub Actions workflows build both the Linux release bundle (`.github/workflows/linux-build.yml`) and the turnkey ROCm container (`.github/workflows/container.yml`, see [docker/README.md](docker/README.md)).

**Differences from Windows:**

- **VRAM budget:** there is no DXGI on Linux, so `SMALLTIDE_POOL_BUDGET=resident` reads the `amdgpu` driver's device-wide VRAM counters (`/sys/class/drm/card*/device/mem_info_vram_used` / `_total`). They include the desktop's share, which HIP's own free-memory figure leaves out (about 1.2 GiB on the test machine), so the pools are sized to what is really free and shrunk again once the engine buffers exist. With the monitor on the card, the RX 9070 XT kept about 2,450 of 3,072 experts resident with `.env.monitor`, all at VRAM speed. The templates' `SMALLTIDE_RESIDENT_MARGIN_MB` / `SMALLTIDE_RESIDENT_TAIL_MB` are tuned for Windows; on Linux, `256` / `128` kept image input working and gave about 2,490 experts.
- **btrfs:** reads of compressed btrfs files go through the page cache even with `O_DIRECT`. `scripts/download_inkling2.sh` turns compression off on the model directories before downloading; for a directory you create yourself, run `btrfs property set <dir> compression none` before copying the model into it.
- **Server address:** all `.env` templates and `auto-profile` default to `SMALLTIDE_HOST=127.0.0.1` (local-only; the Docker/Podman setup likewise publishes `127.0.0.1:8000` by default). Set `SMALLTIDE_HOST=0.0.0.0` (or `SMALLTIDE_BIND=0.0.0.0` for Docker) only if you intend to expose the server on your LAN.
- **Release bundle & container:** `scripts/package-release.sh` builds `dist/smalltide-v<version>-linux-x64-<arch>.tar.gz` (needs the host ROCm HIP runtime). For a zero-ROCm-install setup, see [docker/README.md](docker/README.md).

See [LIMITATIONS.md](LIMITATIONS.md) for known constraints, [CREDITS.md](CREDITS.md) for attributions, and [docs/PROGRESS.md](docs/PROGRESS.md) for engineering notes.

## License

Repository code is [MIT-licensed](LICENSE). Inkling-2-Mini model weights are governed by [Thinking Machines' license](https://huggingface.co/thinkingmachines/Inkling-2-Mini); Qwen4-35B-A3B, [nokeepai/Qwen4-35B-A3B-Unbound-NVFP4](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-NVFP4), and [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) are Apache-2.0 licensed.
