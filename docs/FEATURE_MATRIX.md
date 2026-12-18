# SmallTide Engine Feature Matrix & Shared-Core Checklist

全エンジンで「これはできた？／どこまで検証済み？」を毎回確認しなくて済むようにするための基準表です。  
**基準水準は `qwen4` (v0.4.1)** とし、実コード監査で洗い出した本番機能（`1E/1F`, `3E/3F`, `4D`, `5D/5E`, `6D/6E`, `8A/8B`）および **Mistral 5 Nano (`nemochonk`, `mistralai/NemoChonk-Nano-95B-A7B-Preview`)** の実機検証結果まで網羅しています。

> **凡例:**  
> `✅` 実装＆実機検証済み / `🟡` 部分対応・検証未完 / `⬜` 未着手 / `➖` 対象外（設計上スコープ外）  
> **共通化列:** `🟢` 共通クレートへ集約（`smalltide-tide` / `serving_core`） / `🟡` 骨格共通・末端のみモデル固有 / `🔵` モデル固有

---

## 1. コア 5 本柱（必須水準）

| # | カテゴリ | 細目（検証すべき項目） | 共通化 | `qwen4` | `inkling2` | `glm5` | `nemochonk` | 完了条件（DoD）・実測備考 |
|---|---|---|---|---|---|---|---|---|
| **1A** | **3階層 Expert Loading** | ネイティブ重みパック（無再量子化 `.stide` + `v1` Neuron-Major Sparse `W2`） | 🟡 `smalltide-io::stide_pack` | ✅ | ✅ | ✅ | ✅ | `pack-nemochonk`: `29 × 512 = 14,848` スラブ（`46.28 GiB`, `_reserved[0]=1` ニューロン優先転置 `W2`, `v0` 後方互換） |
| **1B** | | 3階層ページング（VRAM → Pinned RAM → NVMe Direct I/O） | 🟢 `smalltide-tide::moe_pager` | ✅ | ✅ | ✅ | ✅ | `NO_BUFFERING` / `O_DIRECT` + 自己ウォームアップ RAM LRU（`admit_bytes_to_ram_lru`、吸収率 `94.9%`） |
| **1C** | | Graph-Captured Mapped Doorbell ＋ ミス演算オーバーラップ（CPU Sparse `W2` AVX-512/AVX2/NEON + `shortcut_moe_pos1`） | 🟢 `smalltide-tide::cpu_moe` | ✅ | ✅ | ✅ | ✅ | `768` 次元 `3 KiB` Latent 往復（AVX-512 Sparse `W2` `30.2 us/expert` = `110.6 GB/s` 相当 / ARM NEON `39.4 GB/s`） |
| **1D** | | `0.00%` skip & Golden / Parity 検証 | 🟢 `serving_core::run_kl_eval` | ✅ | ✅ | 🟡 | ✅ | PyTorch BF16/MXFP8 Golden Top-10 & MTP `depth=3` `[1073, 2731, 14852]` 完全一致 |
| **1E** | | **Seed Priors & 学習済み Priors 永続化**（`profiles/*-priors.json` / `tide_priors.json`） | 🟢 `smalltide-tide::priors` | ✅ | ✅ | ✅ | ✅ | `profiles/nemochonk-nano-priors.json` 同梱・実行時自動更新対応 |
| **1F** | | **適応的 Bulk Rebalance & Rescue Policy 制御**（`threshold`/`exact`/`disabled`, `MUST_THRESHOLD`, `AUTO_GATE`, `POST /v1/tide/config`） | 🟢 `smalltide-tide::moe_pager` | ✅ | ✅ | 🟡 | ✅ | 32GB 限定 DRAM 環境でもカスケード昇格＆実行中ライブ閾値変更可 |
| **2A** | **True Concurrency** | 真のマルチレーン Batched Decode（逐次実行ではない） | 🟡 スケジューラ共通 / `decode_step_batch` | ✅ (`c=2..8`) | ✅ (`c=2..16`) | ✅ | ✅ (`c=2..8`) | `c=4` 並列 HTTP/SSE 実測 **aggregate `263.02 tok/s`**（単一 `162–184 tok/s` から大幅スケール） |
| **2B** | | マルチレーン MTP KV 同期 & Speculative Verify | 🟢 `serving_core` / `sampling` | ✅ | ✅ | ✅ | ✅ | 全レーンで `mtp_layers.0` 教師強制 KV をドリフトなしで維持 |
| **2C** | | レーン独立ステート＆ `ParkedConvPool` による Park/Unpark | 🟢 `lane_prefix_cache` | ✅ | ✅ | ✅ | ✅ | レーン別 GDP 状態（`30.2 MiB`/lane）＋ Paged KV/IK 完全分離・即時退避/復帰 |
| **3A** | **Elastic Paged KV Cache** | Paged KV プール（Min-Heap 物理ページ割当・断片化ゼロ） | 🟢 `smalltide-tide::fp8_kv_pool` | ✅ (1M) | ✅ (256K) | ✅ (327K+) | ✅ (1M 対応) | 64-token ページ単位で常に低番地へ充填、縮小阻害ゼロ |
| **3B** | | Elastic 拡張・縮小（初期省メモリ → 必要時拡張 → アイドル時縮小・ピーク0スパイク再確保） | 🟢 `fp8_kv_pool` + `NemoChonkIkPool` | ✅ | ✅ | ⬜ | ✅ | `4,096 -> 32,768` トークン自動拡張＆旧バッファ先行解放による 0-spike リサイズ検証済 |
| **3C** | | アイドル長文レーンの Host RAM スナップショット退避・復元 | 🟢 `fp8_kv_pool` + `NemoChonkKvSnapshot` | ✅ | ✅ | 🟡 | ✅ | Paged FP8 KV + FP16 DSA Indexer Keys + GDP 状態を一括退避・復元 |
| **3D** | | Multi-Turn Prefix Cache（LCP マッチ＆均等間引きチェックポイント管理） | 🟢 `lane_prefix_cache` | ✅ | ✅ | ✅ | ✅ | 428-token 共有システムプロンプト再送時 **TTFT `26.6 ms`** |
| **3E** | | **量子化 KV フォーマット**（Per-token Scaled `FP8` MQA + `FP16` Indexer K） | 🟢 `Fp8KvPool` + `NemoChonkIkPool` | ✅ (`fp8`) | ✅ (`k8v4`/`fp8`) | ✅ | ✅ (`6.82 KiB/tok`) | 9 DSA 層（Trunk 8 + MTP 1）合計わずか **`6.82 KiB/token`**（64K コンテキストでも `436 MiB`） |
| **3F** | | **ハイブリッド線形 Attention / Recurrent 状態のスナップショット＆Spec ロールバック** | 🟡 `NemoChonkVerifyScratch` | ✅ (GDN+PLE) | ➖ | ✅ (KDA) | ✅ (GDP+WideRes) | 全受容時 `0.000 ms` ポインタスワップ、部分受容時 1-launch 32層一括ロールバック（`< 0.04 ms`） |
| **4A** | **Fast Prefill & Decode** | Chunked Batched Prefill（GDP `wqkv` 事前結合 + FP8/BF16 GEMM + 64行サブバッチ DSA Indexer） | 🔵 モデル固有カーネル | ✅ (~11K tok/s) | ✅ (~13K tok/s) | ✅ | ✅ (`4,149.2 tok/s`) | 95B (A7B) にて 512-tok **`4,097.6 tok/s`** (`125.0 ms`) / 2048-tok **`4,149.2 tok/s`** (`493.6 ms`) |
| **4B** | | ネイティブ量子化 Tensor Core（FP8 Dense + 無再量子化 MXFP4 Neuron-Major `ReLU²` Sparse `W2` + Host-RAM Embedding） | 🔵 モデル固有カーネル | ✅ | ✅ | ✅ | ✅ | `W2` メモリ読込を ~86% 削減（`W1+W2` 全体 `1.70×` 高速化）、`d=0` 単体 **`182.34 tok/s`** |
| **4C** | | Lossless Speculative Decoding（内蔵 1層 MTP `depth=1..3` + `SMALLTIDE_MTP_DRAFT_VOCAB` 頻度順語彙スライス） | 🟢 `sampling` + `nemochonk::mtp` | ✅ | ✅ | ✅ | ✅ (`230.47 tok/s`) | 128-tok Greedy 不一致 `0`、ピーク **`230.47 tok/s`**（`bench-spec d=3`）/ **`229.60 tok/s`** (`d=2`) |
| **4D** | | **Zero-Copy Mapped Coherent Doorbell Ring** | 🟢 `smalltide-tide::cpu_moe` | ✅ | ✅ | 🟡 | ✅ | システムスコープ Acquire/Release フェンスで per-layer `memcpy_d2h_sync` を完全排除 |
| **5A** | **VRAM Pressure Resistance** | OS 空き VRAM 常時監視（Windows `DXGI` / Linux `amdgpu` sysfs） | 🟢 `smalltide-tide::vram_pressure` | ✅ | ✅ | ⬜ | ✅ | 外部 CUDA プロセスの `39 GiB` 確保による DXGI バジェット低下をリアルタイム検知 |
| **5B** | | 64 MiB 分割 VMM エキスパートプールの生成中インプレース縮小 | 🟢 `smalltide-tide::moe_pager` | ✅ | ✅ | ⬜ | ✅ | リクエスト処理中に `1,020 MiB`（`261` スロット）を無停止 VMM アンマップ縮小（`shrinks=1`） |
| **5C** | | 空き回復時のヒステリシス付き自動再拡張 ＋ Elastic KV 借用枠連携 | 🟢 `smalltide-tide::vram_pressure` | ✅ | ✅ | ⬜ | ✅ | 外部負荷解放後に Elastic KV 借用分（`60` スロット）を除いた上限 `14,788` へ自動復帰（`regrows=1, yielded=0`） |
| **5D** | | **起動時 Residency 実効帯域プローブ**（`fit_pools_to_resident` / `vram-probe`） | 🟢 `backend` 共通済 | ✅ | ✅ | ✅ | ✅ | WDDM 共有メモリへの無言スピルを起動時に防止 |
| **5E** | | **Headless アイドル GPU Heartbeat ＆ Lost-Context Watchdog** | 🟢 `serving_core` 共通済 | ✅ | ✅ | 🟡 | ✅ | `serving_core` 統合により全エンジン共通で保護 |

---

## 2. サービング・運用・品質検証

| # | カテゴリ | 細目 | 共通化 | `qwen4` | `inkling2` | `glm5` | `nemochonk` | 備考 |
|---|---|---|---|---|---|---|---|---|
| **6A** | **Serving / API** | OpenAI `/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health` + SSE | 🟢 `serving_core` 共通済 | ✅ | ✅ | ✅ | ✅ | `NemoChonkServingAdapter` で `serving_core` に完全統合 |
| **6B** | | **Mid-Window Phase-Aware Sampling**（`[/THINK]` / `[TOOL_CALLS]` 境界温度切替）＋ `min_p` ＋ `ThermalKick` | 🟢 `sampling` + `serving_core` | ✅ | 🟡 | 🟡 | ✅ | Mistral 推奨 `min_p` フィルタ＆思考終了境界での即時温度切替に対応 |
| **6C** | | Telemetry (`/v1/tide/stats`, `/expert-map`, `/v1/expert-map`) & `auto-profile --nemochonk` | 🟢 `serving_core` + `auto_profile` | ✅ | ✅ | ⬜ | ✅ | `29 × 512` ライブ Expert Map 描画（`113.6 KB` HTML）＆ GPU/RAM 別プロファイル自動生成 |
| **6D** | | **クライアント切断の即時検知＆生成中断**（SSE Heartbeat / `peer_disconnected`） | 🟢 `serving_core` 共通済 | ✅ | ✅ | 🟡 | ✅ | 切断即時にレーン解放 |
| **6E** | | **Tekken v15 (`262,144` vocab) + Mistral v15 `reasoning_effort` (`none`/`low`/`medium`/`high`/`max`) + `[TOOL_CALLS]` 構造化ストリーミング** | 🟡 `nemochonk_chat` + `tokenizer` | ✅ | ✅ | 🟡 | ✅ | `tekken.json` 直接ロード、HF `tokenizer.json` 完全一致、`[THINK]` / `[TOOL_CALLS][CALL_ID][ARGS]` 完全分離 |
| **7A** | **Extensions** | Vision（30層 Pixtral ViT ストリーミング） | 🟡 Phase 2 | ✅ | ✅ | ➖ | ⬜ (Phase 2) | トークン展開準備済、GPU ViT 実行は Phase 2 スコープ |
| **7B** | | Tsuki (`dream_tap` + `POST /v1/overlay/reload`) | 🟡 Phase 2 | ✅ | ✅ | ⬜ | ⬜ (Phase 2) | Phase 2 スコープ |
| **7C** | **Backends** | NVIDIA CUDA (`sm_120`, `sm_121` DGX Spark, `sm_89`, `sm_86`, `sm_80`) | — | ✅ | ✅ | ✅ | ✅ | RTX PRO 6000 (`sm_120`) + DGX Spark `NVIDIA GB10` (`sm_121`, `aarch64`) 両実機で検証済 |
| **7D** | | AMD ROCm 7.2 HIP (`gfx1201`, `gfx1200`) | — | ✅ | ✅ | ⬜ | ✅ | Wave32 RDNA4 全17カーネル移植、`smalltide_gfx1201.hsaco` / `gfx1200.hsaco` 警告ゼロでビルド検証済 |
| **8A** | **DX / Eval** | `pack-nemochonk` / `run-nemochonk` / `serve-nemochonk` / デフォルトモデル名 `mistral-nano` (`SMALLTIDE_MODEL_ID`) / 専用 Docker CI (`Container (CUDA, Mistral)`) | 🟢 `smalltide-cli` | ✅ | ✅ | ⬜ | ✅ | `.env.nemochonk.rtx6000` / `.32gb.example` / `.full.example` + `docker/Dockerfile.cuda.mistral` 同梱 |
| **8B** | | **内蔵 KL / Top-1 / Top-5 / ΔPPL 品質評価 & Speculative ベンチ**（`--kl-dump` / `--kl-eval` / `--bench-spec`） | 🟢 `serving_core` | ✅ | ✅ | 🟡 | ✅ | Full-Resident 基準と 32GB ストリーミング両モードで実測済 |

---

## 3. Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) 実機ベンチマーク結果サマリ

### A. 推論速度比較（RTX PRO 6000 Blackwell Max-Q 300W — 他実装との比較）

| エンジン / 構成 | Dense + Expert 精度 | 総使用 VRAM | Prefill (2048 tok) | Decode (`MTP off`) | Decode (`MTP on`) | 備考 |
|---|---|---:|---:|---:|---:|---|
| Strata (`strata-nemochonk` PR #10138) | `BF16 + MXFP4` | ~56 GiB | — | `66.3 tok/s` | `109.1 tok/s` | Strata 公式ベンチマーク値 |
| Strata (`strata-nemochonk` PR #10138) | `Q4_K_M` (Dense 再量子化) | ~51 GiB | — | `131.6 tok/s` | `145.6 tok/s` | Dense 4-bit 再量子化 |
| `shisa-ai/Mistral5-NemoChonk-Preview` (vLLM Humming) | `FP8 + MXFP4` | Full (~60+ GiB) | — | — | `219.4 tok/s` (`d=3`) | RTX PRO 6000 600W・全常駐専用 |
| SmallTide (`v0` 行優先 `W2` 初期ベースライン) | `FP8 + 無再量子化 MXFP4` | `51.27 GiB` | `2,495.8 tok/s` | `162.37 tok/s` | `184.66 tok/s` (`d=1`) | 300W Max-Q |
| **SmallTide (`v1` Neuron-Major Sparse `W2` + `wqkv` + `32K` Draft Head)** | **`FP8 + 無再量子化 MXFP4`** | **`51.27 GiB`** | **`4,149.2 tok/s`** (512t: `4,097.6`) | **`182.34 tok/s`** | **`230.47 tok/s`** (`bench-spec d=3`) / **`229.60 tok/s`** (`d=2`) | **300W Max-Q で 600W vLLM Humming (`219.4`) をも上回る、128-tok 不一致 `0`** |
| **SmallTide (`c=4` 並列 HTTP/SSE, `v0` 時点実測)** | **`FP8 + 無再量子化 MXFP4`** | **`51.90 GiB`** | Prefix TTFT **`26.6 ms`** | — | **Aggregate `263.02 tok/s`+** | 4レーン同時推論（推論・日本語・数学・Tool Call 混在） |

### B. 32GB GPU 想定ストリーミング性能 & 品質

| 32GB ストリーミングモード | VRAM 常駐 Expert | Host RAM Tier-1 | Disk Tier-2 (Direct I/O) | 実測 Decode | Top-5 一致率 | Top-1 一致率 | KL Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Mode A (`v1` Sparse `W2`, `--vram-mb 26624`, 総 VRAM `30.96 GiB`)** | `8,548 / 14,848` (`~57.6%`, `26.0 GiB`) | `6,300` (`20.3 GiB` Pinned) | `0` | **`97.28 tok/s`** (`d=2`, `al=1.92`) | **`100.00%`** | `94.90%` | **`0.0115`** |
| Mode A (`v0` 初期, `--vram-mb 22528`, 総 VRAM `26.96 GiB`) | `7,010 / 14,848` (`~47.2%`, `22.0 GiB`) | `7,838` (`24.4 GiB` Pinned) | `0` | `83.81 tok/s` (`d=3`, `al=2.45`) | `100.00%` | `94.90%` | `0.0115` |
| **Mode B: 32GB GPU + 限定 DRAM** (真の3階層※外付け USB 3.0 SSD `400 MB/s`) | `7,010 / 14,848` (`22.0 GiB`) | `3,208` (`10.0 GiB` Pinned) | `4,630` (`14.4 GiB` Cold) | **`26.78 tok/s`** (`d=3`, `al=2.28`) | **`99.49%`** | `90.31%` | **`0.0288`** |

*(※ Mode B は帯域 `~400 MB/s` の外付け USB SSD 上での実測値でも自己ウォームアップ RAM LRU が非 VRAM 救済の `94.9%`（`22,451 / 23,658` 回）を吸収。内蔵 PCIe Gen4/5 NVMe SSD 環境ではさらに高速に動作します。)*

### C. DGX Spark (`NVIDIA GB10`, `sm_121`, `aarch64` 128GB Unified Memory) 実機検証

- `smalltide-cli probe` & `auto-profile --nemochonk`: `NVIDIA GB10 (sm_121, 48 SMs, 121.69 GiB, VMM=true)` を自動検出し `100% Unified-Memory Resident (MTP d=3, 4 Lanes)` プロファイルを生成。
- 全ユニットテスト（`105/105`）＋ CUDA 実機カーネル数値テスト（`nemochonk_kernels` `6/6`、`smalltide-backend-cuda` `12/12`）が警告ゼロで全パス。
- `GB10` 実機カーネル帯域：`nemochonk_moe_mxfp4_grouped` (`rows=1, top_k=10`) **`222.5 us/layer` (`150.2 GB/s`、28層合計 `6.23 ms`)**、`gdp_recurrent` (`rows=1`) **`6.5 us/layer` (32層合計 `0.21 ms`)**。
- Grace ARMv9 `aarch64` NEON `CpuMoePool` (`MXFP4 ClampedReLU²` + ゼロブロックスキップ): **`84.8 us/expert` (`39.4 GB/s`)**。

### D. `ClampedReLU²` 活性化スパース性実測データ ＆ `v1` Neuron-Major Sparse `W2` 実装効果

- **Routed Experts (`768 -> 4096`, `top_k=10`)**: 素子単位の厳密ゼロ率が平均 **`86.14%`**（最小 `72.69%` L01 〜 最大 **`92.72%`** L25、平均有効ニューロン数 `~568 / 4,096`）。
- **Dense FFN (`3072 -> 12288`)**: 平均ゼロ率 **`71.13%`** / **Shared Experts (`3072 -> 4096`)**: 平均ゼロ率 **`51.68%`**。
- **`v1` Neuron-Major Sparse `W2` パッキング（`_reserved[0] = 1`）＆ CUDA / AMD HIP / CPU カーネル実装済**:
  - `.stide` パッカーで `W2` をニューロン優先 `[K=4096, N=768]`（`384 B/neuron` = 128B キャッシュライン×3本 + 転置 E8M0 スケール）に転置格納（従来の `v0` `.stide` も自動判定し後方互換フォールバック維持）。
  - CUDA (`nc_moe_w2_neuron_major_sparse`, AutoGraph 対応) / AMD ROCm 7.2 HIP (`gfx1201`/`gfx1200` Wave32) / CPU (`AVX-512` / `AVX2` / `aarch64 NEON`) 全バックエンドで非ゼロニューロンのみを昇順コンパクト走査（`v0` と bit-exact 一致 `max_abs_diff = 0.0`）。
  - **カーネル単体実測（`rows=4`, 28層 AutoGraph）**: `78.6 -> 46.3 us/layer`（**`W1+W2` 全体 `1.70×` 高速化**、実効換算 `2,240.2 GB/s`）、CPU `AVX-512` 7スレッドでも `49.7 -> 30.2 us/expert`（**`1.51×` 高速化**、`110.6 GB/s` 相当）。
