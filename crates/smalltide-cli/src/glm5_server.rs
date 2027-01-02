//! GLM-5.3-Flash CLI runner, `.stide` packer, and OpenAI-compatible HTTP server (`/v1/chat/completions`).

use crate::glm5_chat::{
    is_glm5_stop_token, render_glm5_chat, tool_call_to_openai_json, Glm5AnswerParser, Glm5Delta,
    ParsedToolCall, GLM5_TOK_USER,
};
use serde_json::{json, Value};
use smalltide_io::stide_pack::StidePackReader;
use smalltide_io::tokenizer::BpeTokenizer;
use smalltide_model_glm5::{
    DensePrecision, Glm5BatchDecodeReq, Glm5BatchSpecReq, Glm5Config, Glm5DrafterChoice,
    Glm5Engine, Glm5EngineConfig, Glm5ExpertDatabase, Glm5KvFormat, Glm5KvSnapshot,
    Glm5PrefixCheckpoint, Glm5RescueMaxTier, Glm5RescueMode, Glm5TidePagerConfig,
    MAX_BATCH_VERIFY_ROWS, MAX_CONCURRENT_LANES,
};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub const GLM5_SERVED_MODEL_NAME: &str = "glm-5.3-flash";

/// Returns `true` if `model_dir/config.json` declares `Glm5NextForConditionalGeneration` or `glm5_next`.
pub fn is_glm5_model_dir(model_dir: &Path) -> bool {
    let cfg_path = model_dir.join("config.json");
    let Ok(raw) = std::fs::read_to_string(&cfg_path) else {
        return false;
    };
    raw.contains("Glm5NextForConditionalGeneration") || raw.contains("\"glm5_next\"")
}

fn env_str(key: &str) -> Option<String> {
    std::env::var(key).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn env_usize(key: &str, default: usize) -> usize {
    env_str(key).and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn env_u32(key: &str, default: u32) -> u32 {
    env_str(key).and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn env_f32(key: &str, default: f32) -> f32 {
    env_str(key).and_then(|s| s.parse().ok()).unwrap_or(default)
}

fn env_bool(key: &str, default: bool) -> bool {
    env_str(key)
        .map(|s| matches!(s.to_ascii_lowercase().as_str(), "1" | "true" | "yes" | "on"))
        .unwrap_or(default)
}

fn glm5_engine_config_from_env() -> Glm5EngineConfig {
    let dense_precision = match env_str("SMALLTIDE_DENSE_PRECISION")
        .or_else(|| env_str("SMALLTIDE_DENSE_DTYPE"))
        .as_deref()
        .unwrap_or("fp8")
        .to_ascii_lowercase()
        .as_str()
    {
        "bf16" | "fp16" => DensePrecision::Bf16,
        _ => DensePrecision::Fp8,
    };
    let kv_format = match env_str("SMALLTIDE_KV_FMT")
        .as_deref()
        .unwrap_or("fp8")
        .to_ascii_lowercase()
        .as_str()
    {
        "fp16" | "bf16" => Glm5KvFormat::Fp16,
        _ => Glm5KvFormat::Fp8,
    };
    let max_ctx = env_usize("SMALLTIDE_MAX_CTX", 327_680);
    let prefill_chunk = env_usize("SMALLTIDE_PREFILL_CHUNK", 512).max(1);
    let vram_gib = env_usize("SMALLTIDE_GLM5_VRAM_GIB", 80);
    let ram_gib = env_usize("SMALLTIDE_GLM5_RAM_GIB", env_usize("SMALLTIDE_RAM_GB", 48));
    let cpu_threads = env_usize("SMALLTIDE_GLM5_CPU_THREADS", 0);
    let promote_threshold = env_u32("SMALLTIDE_GLM5_PROMOTE_THRESHOLD", 12);
    let stide_path = env_str("SMALLTIDE_GLM5_STIDE_PATH").map(PathBuf::from);
    let mtp_stide_path = env_str("SMALLTIDE_GLM5_MTP_STIDE_PATH").map(PathBuf::from);
    let spec_enabled = env_bool("SMALLTIDE_SPEC", true);
    let spec_draft_k = env_usize("SMALLTIDE_SPEC_DRAFT_K", 3).clamp(1, 7);
    // `auto`: the DFlash 2 block drafter when its checkpoint is found, else the Layer 45 MTP head.
    let drafter = match env_str("SMALLTIDE_DRAFTER").as_deref().unwrap_or("auto").to_ascii_lowercase().as_str() {
        "auto" => Glm5DrafterChoice::Auto,
        "mtp" => Glm5DrafterChoice::Mtp,
        "dflash2" | "dflash" => Glm5DrafterChoice::DFlash2,
        other => {
            eprintln!("[fatal] SMALLTIDE_DRAFTER={other}: expected auto | mtp | dflash2");
            std::process::exit(1);
        }
    };
    let dflash2_dir = env_str("SMALLTIDE_DFLASH2_DIR").map(PathBuf::from);
    let spec_min_conf = env_f32("SMALLTIDE_SPEC_MIN_CONF", 0.0).clamp(0.0, 1.0);

    let rescue_threshold = env_f32("SMALLTIDE_RESCUE_THRESHOLD", 0.13);
    let rescue_mode = match env_str("SMALLTIDE_RESCUE_MODE")
        .as_deref()
        .unwrap_or("exact")
        .to_ascii_lowercase()
        .as_str()
    {
        "threshold" => Glm5RescueMode::Threshold(rescue_threshold),
        "disabled" | "none" | "off" => Glm5RescueMode::Disabled,
        _ => Glm5RescueMode::Exact,
    };
    let rescue_budget = env_usize("SMALLTIDE_RESCUE_BUDGET", 12);
    let rescue_must_threshold = env_f32("SMALLTIDE_RESCUE_MUST_THRESHOLD", 0.20);
    let rescue_ring_slots = env_str("SMALLTIDE_GLM5_RESCUE_RING").and_then(|s| s.parse().ok());
    let uva_enabled = env_bool("SMALLTIDE_GLM5_UVA", true);
    let renorm_skipped = env_bool("SMALLTIDE_GLM5_RENORM_SKIPPED", true);
    let prefill_nvme_budget = match env_str("SMALLTIDE_PREFILL_NVME_BUDGET")
        .as_deref()
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("unlimited") | Some("none") | Some("exact") => None,
        Some(s) => s.parse::<usize>().ok().or(Some(42)),
        None => Some(42),
    };
    // Hard limit on what one request's whole prefill may read from NVMe, in MiB. A value that
    // does not parse stops the launch: a limit must not fall back to "no limit" silently.
    let prefill_nvme_max_bytes = match env_str("SMALLTIDE_PREFILL_NVME_MAX_MIB")
        .as_deref()
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        None | Some("unlimited") | Some("none") | Some("off") => None,
        Some(s) => match s.parse::<u64>() {
            Ok(mib) => Some(mib << 20),
            Err(_) => {
                eprintln!("[fatal] SMALLTIDE_PREFILL_NVME_MAX_MIB={s}: expected a MiB count or `unlimited`");
                std::process::exit(1);
            }
        },
    };

    let rescue_max_tier = match env_str("SMALLTIDE_RESCUE_MAX_TIER")
        .as_deref()
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("pinned") | Some("uva") | Some("tier1a") => Glm5RescueMaxTier::Pinned,
        Some("ram") | Some("tier1") | Some("no-nvme") => Glm5RescueMaxTier::Ram,
        Some("nvme") | Some("all") | Some("tier2") => Glm5RescueMaxTier::Nvme,
        _ => {
            if env_bool("SMALLTIDE_RESCUE_NVME", true) {
                Glm5RescueMaxTier::Nvme
            } else {
                Glm5RescueMaxTier::Pinned
            }
        }
    };
    let prefill_ram_budget = match env_str("SMALLTIDE_PREFILL_RAM_BUDGET")
        .as_deref()
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("unlimited") | Some("none") | Some("exact") => None,
        Some(s) => s.parse::<usize>().ok(),
        None => None,
    };
    let prefill_ram_min_mass = env_str("SMALLTIDE_PREFILL_LOAD_MIN_MASS")
        .or_else(|| env_str("SMALLTIDE_PREFILL_RAM_MIN_MASS"))
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|&v| v > 0.0);
    let prefill_nvme_min_mass = env_str("SMALLTIDE_PREFILL_NVME_MIN_MASS")
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|&v| v > 0.0);
    let rescue_nvme_must_threshold = env_f32("SMALLTIDE_RESCUE_NVME_THRESHOLD", 0.30);

    let kv_tokens = env_usize("SMALLTIDE_KV_TOKENS", 0);

    Glm5EngineConfig {
        dense_precision,
        kv_format,
        max_ctx,
        kv_tokens,
        lanes: 1,
        prefill_chunk,
        stide_path,
        mtp_stide_path,
        spec_enabled,
        spec_draft_k,
        drafter,
        dflash2_dir,
        spec_min_conf,
        pager: Glm5TidePagerConfig {
            vram_budget_bytes: vram_gib << 30,
            ram_budget_bytes: ram_gib << 30,
            cpu_threads,
            promote_threshold,
            rescue_mode,
            rescue_budget,
            rescue_must_threshold,
            rescue_ring_slots,
            uva_enabled,
            renorm_skipped,
            prefill_nvme_budget,
            prefill_nvme_max_bytes,
            prefill_ram_budget,
            prefill_ram_min_mass,
            prefill_nvme_min_mass,
            rescue_max_tier,
            rescue_nvme_must_threshold,
        },
    }
}

#[derive(Debug, Clone, Copy)]
struct AdaptiveBulkConfig {
    enabled: bool,
    post_prefill_vram: usize,
    post_prefill_nvme: usize,
    post_prefill_pinned: usize,
    post_prefill_min_tokens: usize,
    post_prefill_cooldown_secs: usize,
    post_prefill_interval_tokens: usize,
    mid_decode_interval: usize,
    mid_decode_vram: usize,
    mid_decode_pinned: usize,
    mid_decode_disk_only: bool,
    post_decode_vram: usize,
    post_decode_pinned: usize,
    min_demand: f32,
}

impl AdaptiveBulkConfig {
    fn from_env() -> Self {
        Self {
            enabled: env_bool("SMALLTIDE_ADAPTIVE_BULK", true),
            post_prefill_vram: env_usize("SMALLTIDE_ADAPTIVE_POST_PREFILL_VRAM", 384),
            post_prefill_nvme: env_usize("SMALLTIDE_ADAPTIVE_POST_PREFILL_NVME", 96),
            post_prefill_pinned: env_usize("SMALLTIDE_ADAPTIVE_POST_PREFILL_PINNED", 192),
            post_prefill_min_tokens: env_usize("SMALLTIDE_ADAPTIVE_POST_PREFILL_MIN_TOKENS", 1024),
            post_prefill_cooldown_secs: env_usize("SMALLTIDE_ADAPTIVE_POST_PREFILL_COOLDOWN_SECS", 60),
            post_prefill_interval_tokens: env_usize("SMALLTIDE_ADAPTIVE_POST_PREFILL_INTERVAL_TOKENS", 4096),
            mid_decode_interval: env_usize("SMALLTIDE_ADAPTIVE_MID_DECODE_INTERVAL", 600),
            mid_decode_vram: env_usize("SMALLTIDE_ADAPTIVE_MID_DECODE_VRAM", 32),
            mid_decode_pinned: env_usize("SMALLTIDE_ADAPTIVE_MID_DECODE_PINNED", 32),
            mid_decode_disk_only: env_bool("SMALLTIDE_ADAPTIVE_MID_DECODE_DISK_ONLY", true),
            post_decode_vram: env_usize("SMALLTIDE_ADAPTIVE_POST_DECODE_VRAM", 256),
            post_decode_pinned: env_usize("SMALLTIDE_ADAPTIVE_POST_DECODE_PINNED", 256),
            min_demand: env_f32("SMALLTIDE_ADAPTIVE_MIN_DEMAND", 0.50),
        }
    }
}

/// One line for the launch banner: the prefill disk/RAM limits in effect.
fn prefill_limits_banner(ecfg: &Glm5EngineConfig) -> String {
    let budget = match ecfg.pager.prefill_nvme_budget {
        Some(n) => format!("{n} slabs/chunk"),
        None => "unlimited/chunk".to_string(),
    };
    let hard = match ecfg.pager.prefill_nvme_max_bytes {
        Some(b) => format!("{} MiB/request", b >> 20),
        None => "none".to_string(),
    };
    let ram = match ecfg.pager.prefill_ram_budget {
        Some(0) => "0 (VRAM+Ring only)".to_string(),
        Some(n) => format!("{n} slabs/chunk"),
        None => "unlimited/chunk".to_string(),
    };
    let pf_mass = match (ecfg.pager.prefill_ram_min_mass, ecfg.pager.prefill_nvme_min_mass) {
        (Some(r), Some(n)) => format!(" | PF_LOAD mass>={r:.1}(RAM)/{n:.1}(NVMe)"),
        (Some(r), None) => format!(" | PF_LOAD mass>={r:.1}(RAM)"),
        (None, Some(n)) => format!(" | PF_LOAD mass>={n:.1}(NVMe)"),
        (None, None) => String::new(),
    };
    format!(
        "Prefill limits: NVMe={budget} (hard={hard}) | RAM={ram}{pf_mass} | Decode rescue max_tier={:?} (hot_nvme>={:.2})",
        ecfg.pager.rescue_max_tier,
        ecfg.pager.rescue_nvme_must_threshold,
    )
}

/// Standalone `smalltide-cli pack-glm5-mtp <src_model_dir> [out_mtp.stide]` repacker for Layer 45 MTP!
pub fn run_glm5_pack_mtp(model_dir: &Path, out_override: Option<&Path>) {
    let cfg = match Glm5Config::from_model_dir(model_dir) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[fatal] failed to read GLM-5 config.json: {e}");
            std::process::exit(1);
        }
    };
    let out_path = out_override
        .map(PathBuf::from)
        .unwrap_or_else(|| model_dir.join("mtp_experts.stide"));
    let mtp_layer = cfg.num_hidden_layers; // Layer 45
    println!(
        "Packing GLM-5.3-Flash Layer {mtp_layer} MTP EXL3 4bpw experts (1 layer x {} experts = {} slabs) -> {} ...",
        cfg.n_routed_experts,
        cfg.n_routed_experts,
        out_path.display()
    );
    let t0 = Instant::now();
    if let Err(e) = StidePackReader::build_glm5_exl3_from_dir(
        model_dir,
        &out_path,
        "model.language_model.layers",
        &[mtp_layer],
        cfg.n_routed_experts,
        cfg.hidden_size,
        cfg.moe_intermediate_size,
    ) {
        eprintln!("[fatal] pack-glm5-mtp failed: {e}");
        std::process::exit(1);
    }
    let gb = std::fs::metadata(&out_path).map(|m| m.len() as f64 / (1u64 << 30) as f64).unwrap_or(0.0);
    println!("Done in {:.1}s! Wrote {:.2} GiB to {}", t0.elapsed().as_secs_f64(), gb, out_path.display());
}

/// Standalone `smalltide-cli pack-glm5 <model_dir> [out.stide]` repacker.
pub fn run_glm5_pack(model_dir: &Path, out_override: Option<&Path>) {
    let cfg = match Glm5Config::from_model_dir(model_dir) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[fatal] failed to read GLM-5 config.json: {e}");
            std::process::exit(1);
        }
    };
    let out_path = out_override
        .map(PathBuf::from)
        .unwrap_or_else(|| model_dir.join("experts.stide"));
    let moe_layers: Vec<usize> = (0..cfg.num_hidden_layers)
        .filter(|&l| cfg.is_moe_layer(l))
        .collect();
    println!(
        "Packing GLM-5.3-Flash EXL3 4bpw experts ({} layers x {} experts = {} slabs) -> {} ...",
        moe_layers.len(),
        cfg.n_routed_experts,
        moe_layers.len() * cfg.n_routed_experts,
        out_path.display()
    );
    let t0 = Instant::now();
    if let Err(e) = StidePackReader::build_glm5_exl3_from_dir(
        model_dir,
        &out_path,
        "model.language_model.layers",
        &moe_layers,
        cfg.n_routed_experts,
        cfg.hidden_size,
        cfg.moe_intermediate_size,
    ) {
        eprintln!("[fatal] pack-glm5 failed: {e}");
        std::process::exit(1);
    }
    let gb = std::fs::metadata(&out_path).map(|m| m.len() as f64 / (1u64 << 30) as f64).unwrap_or(0.0);
    println!("Done in {:.1}s! Wrote {:.2} GiB to {}", t0.elapsed().as_secs_f64(), gb, out_path.display());
}

/// Builds a comprehensive multi-domain GLM-5.3-Flash expert activation database (`tide_priors.json`)
/// combining fast batched prefill across diverse domains (Rust/CUDA/Python/SQL/math/tool-calling/
/// architecture/multilingual) + live autoregressive decode rollouts.
pub fn run_glm5_calibrate(model_dir_override: Option<&Path>, args: &[String]) {
    let model_dir = model_dir_override
        .map(PathBuf::from)
        .or_else(|| env_str("SMALLTIDE_MODEL_DIR").map(PathBuf::from))
        .unwrap_or_else(|| PathBuf::from("models/GLM-5.3-Flash-EXL3-4bpw"));
    let mut out_path = model_dir.join("tide_priors.json");
    let mut merge_existing = false;
    let mut prefill_target_tokens: usize = 12_000;
    let mut decode_tokens_per_prompt: usize = 192;
    let mut extra_corpus: Vec<PathBuf> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "-o" if i + 1 < args.len() => {
                out_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--merge" => {
                merge_existing = true;
                i += 1;
            }
            "--fresh" => {
                merge_existing = false;
                i += 1;
            }
            "--prefill-tokens" if i + 1 < args.len() => {
                prefill_target_tokens = args[i + 1].parse().unwrap_or(prefill_target_tokens);
                i += 2;
            }
            "--decode-tokens" if i + 1 < args.len() => {
                decode_tokens_per_prompt = args[i + 1].parse().unwrap_or(decode_tokens_per_prompt);
                i += 2;
            }
            "--corpus" if i + 1 < args.len() => {
                extra_corpus.push(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }

    let device_id = env_usize("SMALLTIDE_CUDA_DEVICE", 0);
    let mut ecfg = glm5_engine_config_from_env();
    ecfg.spec_enabled = false;
    ecfg.pager.prefill_nvme_budget = None;
    ecfg.pager.prefill_nvme_max_bytes = None;
    println!(
        "=== SmallTide GLM-5.3-Flash Expert Database Calibration ===\nModel: {}\nOutput: {} (merge={})\nTargets: ~{} prefill tokens + 8 live decode rollouts x {} tok",
        model_dir.display(),
        out_path.display(),
        merge_existing,
        prefill_target_tokens,
        decode_tokens_per_prompt
    );

    let tok = BpeTokenizer::from_file(&model_dir.join("tokenizer.json")).expect("load tokenizer.json");
    let mut engine = Glm5Engine::load(&model_dir, device_id, ecfg).expect("load Glm5Engine");
    engine.reset_session_db();

    // Build diverse multi-domain prefill corpus (real workspace source code + curated multi-domain dialogues)
    let mut prefill_docs: Vec<(&str, String)> = Vec::new();

    // 1. Curated multi-domain structured dialogues (coding, Python, SQL, math, tool-calling, systems, multilingual)
    let curated: &[(&str, &str)] = &[
        ("python_ml_async", r#"<|user|>Write a production Python async ETL pipeline with asyncio, aiohttp connection pooling, exponential backoff retries, Pydantic v2 schema validation, and SQLAlchemy async bulk upserts into PostgreSQL. Explain edge cases.<|assistant|><think>Design a clean async ETL service: bounded Semaphore for concurrency, aiohttp ClientSession with TCPConnector(limit=64), tenacity-style jittered backoff on 429/5xx, Pydantic BaseModel validation collecting dead-letter records, and chunked INSERT ... ON CONFLICT DO UPDATE via SQLAlchemy 2.0 asyncpg.</think>```python
import asyncio
import random
from datetime import datetime, timezone
from typing import Any
import aiohttp
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

class EventRecord(BaseModel):
    event_id: str = Field(min_length=8, max_length=64)
    tenant_id: str
    occurred_at: datetime
    amount_cents: int = Field(ge=0)
    metadata: dict[str, Any] = Field(default_factory=dict)

async def fetch_page(session: aiohttp.ClientSession, url: str, sem: asyncio.Semaphore, max_retries: int = 5) -> list[dict[str, Any]]:
    async with sem:
        for attempt in range(max_retries):
            try:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
                    if resp.status == 200:
                        payload = await resp.json()
                        return payload.get("items", [])
                    if resp.status not in (429, 500, 502, 503, 504):
                        resp.raise_for_status()
            except (aiohttp.ClientError, asyncio.TimeoutError):
                if attempt == max_retries - 1:
                    raise
            await asyncio.sleep(min(30.0, (2 ** attempt) * 0.5) + random.uniform(0, 0.25))
    return []
```
Key production edge cases include idempotent upsert ordering (sorting batch keys before `ON CONFLICT` to prevent PostgreSQL deadlocks across concurrent workers), bounded queue backpressure (`asyncio.Queue(maxsize=16)`), graceful SIGTERM draining, and schema-versioned dead-letter queues.<|user|>Now write a PostgreSQL query with window functions and a partial covering index to compute 7-day rolling revenue per tenant excluding refunded transactions.<|assistant|><think>Use a CTE filtering non-refunded rows, aggregate daily revenue per tenant, then apply SUM(...) OVER (PARTITION BY tenant_id ORDER BY day RANGE BETWEEN INTERVAL '6 days' PRECEDING AND CURRENT ROW). Add a partial index WHERE status <> 'refunded' INCLUDE (amount_cents).</think>```sql
CREATE INDEX CONCURRENTLY idx_events_tenant_day_active
ON billing_events (tenant_id, occurred_at)
INCLUDE (amount_cents)
WHERE status <> 'refunded';

WITH daily AS (
    SELECT
        tenant_id,
        date_trunc('day', occurred_at) AS day,
        SUM(amount_cents) AS daily_cents
    FROM billing_events
    WHERE status <> 'refunded'
      AND occurred_at >= now() - INTERVAL '90 days'
    GROUP BY 1, 2
)
SELECT
    tenant_id,
    day,
    daily_cents,
    SUM(daily_cents) OVER (
        PARTITION BY tenant_id
        ORDER BY day
        RANGE BETWEEN INTERVAL '6 days' PRECEDING AND CURRENT ROW
    ) AS rolling_7d_cents
FROM daily
ORDER BY tenant_id, day DESC;
```"#),
        ("math_proofs_algo", r#"<|user|>Prove that for any connected undirected graph G = (V, E) with distinct positive edge weights, the minimum spanning tree (MST) is unique. Then derive the amortized time complexity of Union-Find with path compression and union by rank, and implement Kruskal's algorithm in C++20.<|assistant|><think>For uniqueness: assume two distinct MSTs T1 and T2. Let e be the minimum-weight edge in the symmetric difference (T1 \ T2) U (T2 \ T1). WLOG e in T1 \ T2. Adding e to T2 creates a unique fundamental cycle C. Since T1 is acyclic, C must contain some edge f in T2 \ T1. Because edge weights are distinct and e is the minimum edge in the symmetric difference, w(e) < w(f). Replacing f with e in T2 yields a spanning tree T2' with strictly smaller total weight, contradicting optimality of T2. For Union-Find: Tarjan's 1975 analysis gives O(m alpha(n)) where alpha is the inverse Ackermann function, growing slower than log*(n).</think>### Proof of MST Uniqueness

Suppose for contradiction that a connected graph $G = (V, E)$ with strictly distinct edge weights has two distinct minimum spanning trees $T_1 \neq T_2$. Let $e$ be the edge of minimum weight in the symmetric difference $(T_1 \setminus T_2) \cup (T_2 \setminus T_1)$. Without loss of generality, assume $e \in T_1 \setminus T_2$.

Adding $e$ to $T_2$ introduces a unique cycle $C$. Because $T_1$ contains no cycles, at least one edge $f \in C$ must belong to $T_2 \setminus T_1$. By our choice of $e$ and the distinctness of weights, $w(e) < w(f)$. Define $T_2' = (T_2 \setminus \{f\}) \cup \{e\}$. Then $T_2'$ is still a spanning tree of $G$, yet
$$w(T_2') = w(T_2) - w(f) + w(e) < w(T_2),$$
contradicting the minimality of $T_2$. Hence the MST is unique. $\square$

### C++20 Kruskal Implementation
```cpp
#include <algorithm>
#include <numeric>
#include <vector>

struct Edge { int u, v; double w; };

struct Dsu {
    std::vector<int> parent, rank;
    explicit Dsu(int n) : parent(n), rank(n, 0) { std::iota(parent.begin(), parent.end(), 0); }
    int find(int x) { return parent[x] == x ? x : parent[x] = find(parent[x]); }
    bool unite(int a, int b) {
        a = find(a); b = find(b);
        if (a == b) return false;
        if (rank[a] < rank[b]) std::swap(a, b);
        parent[b] = a;
        if (rank[a] == rank[b]) ++rank[a];
        return true;
    }
};
```
With $m$ operations on $n$ elements, path halving/compression paired with union by rank runs in $O(m \, \alpha(n))$ amortized time, where $\alpha(n) \le 4$ for all practical $n < 2^{65536}$."#),
        ("agentic_tool_calls", r#"<|system|>You are an autonomous software engineering assistant with access to read_file, run_command, and edit_file tools.<|user|>Our Rust HTTP server is returning 502 Bad Gateway under concurrent SSE streams. Please inspect the server logs, check the socket keep-alive settings, and identify the root cause.<|assistant|><think>Let's inspect the server code and recent error logs first using read_file and run_command.</think><tool_call>read_file<arg_key>path</arg_key><arg_value>src/http_server.rs</arg_value><arg_key>start_line</arg_key><arg_value>1</arg_value><arg_key>end_line</arg_key><arg_value>120</arg_value></tool_call><tool_call>run_command<arg_key>cmd</arg_key><arg_value>tail -n 50 /var/log/api/error.log</arg_value></tool_call><|user|><|observation|>{"status":"ok","lines":"fn handle_conn(mut stream: TcpStream) { stream.set_read_timeout(Some(Duration::from_secs(5))); ... let mut buf = [0u8; 4096]; let n = stream.read(&mut buf)?; ... }"}<|/observation|><|observation|>{"stderr":"upstream prematurely closed connection while reading response header from upstream; Broken pipe (os error 32)"}<|/observation|><|assistant|><think>Found two issues: (1) a fixed 4096-byte single `stream.read` truncates POST bodies larger than 4 KiB when headers + JSON exceed 4 KiB or split across TCP segments; (2) there is no `Content-Length` loop and no `TCP_NODELAY`, causing nginx to see a premature close when the handler drops the socket before draining the request body. Let's patch `read_http_request` with `edit_file` and verify with a test.</think><tool_call>edit_file<arg_key>path</arg_key><arg_value>src/http_server.rs</arg_value><arg_key>target</arg_key><arg_value>let mut buf = [0u8; 4096]; let n = stream.read(&mut buf)?;</arg_value><arg_key>replacement</arg_key><arg_value>let req = read_full_http_request(&mut stream, 16 * 1024 * 1024)?;</arg_value></tool_call><|user|><|observation|>{"ok":true,"bytes_changed":64}<|/observation|><|assistant|><think>Patch applied cleanly. Summarize root cause and fix clearly.</think>Root cause: `handle_conn` performed a single 4 KiB `stream.read()` without parsing `Content-Length`, so requests larger than 4 KiB (or fragmented across TCP packets) were truncated and the socket closed early, triggering nginx `502 Bad Gateway`. Replaced it with `read_full_http_request` up to 16 MiB and enabled `TCP_NODELAY` for SSE flushing."#),
        ("typescript_web_systems", r#"<|user|>Build a strongly-typed React + TypeScript virtualized log viewer that handles 500,000 streaming lines at 60 FPS with regex filtering, sticky bottom auto-scroll, and zero layout thrashing.<|assistant|><think>To render 500k lines at 60fps: store log entries in a ring buffer or chunked array outside React state, coalesce incoming WebSocket/SSE frames inside requestAnimationFrame, compute visible window [startIdx, endIdx] purely from scrollTop / rowHeight + overscan, and avoid per-row DOM measurement by enforcing fixed line height with CSS `contain: strict`.</think>```tsx
import React, { useEffect, useMemo, useRef, useState } from "react";

interface LogRow {
  seq: number;
  ts: number;
  level: "INFO" | "WARN" | "ERROR";
  text: string;
}

export function VirtualLogViewer({ rows, filter }: { rows: readonly LogRow[]; filter: string }) {
  const viewportRef = useRef<HTMLDivElement>(null);
  const [scrollTop, setScrollTop] = useState(0);
  const [sticky, setSticky] = useState(true);
  const rowHeight = 20;
  const viewportHeight = 600;
  const overscan = 15;

  const filtered = useMemo(() => {
    if (!filter) return rows;
    try {
      const re = new RegExp(filter, "i");
      return rows.filter((r) => re.test(r.text));
    } catch {
      return rows;
    }
  }, [rows, filter]);

  useEffect(() => {
    const el = viewportRef.current;
    if (el && sticky) el.scrollTop = el.scrollHeight;
  }, [filtered.length, sticky]);

  const start = Math.max(0, Math.floor(scrollTop / rowHeight) - overscan);
  const end = Math.min(filtered.length, Math.ceil((scrollTop + viewportHeight) / rowHeight) + overscan);
  const slice = filtered.slice(start, end);

  return (
    <div
      ref={viewportRef}
      style={{ height: viewportHeight, overflowY: "auto", contain: "strict", fontFamily: "monospace" }}
      onScroll={(e) => {
        const el = e.currentTarget;
        setScrollTop(el.scrollTop);
        setSticky(el.scrollHeight - el.scrollTop - el.clientHeight < rowHeight * 2);
      }}
    >
      <div style={{ height: filtered.length * rowHeight, position: "relative" }}>
        {slice.map((row, idx) => (
          <div key={row.seq} style={{ position: "absolute", top: (start + idx) * rowHeight, height: rowHeight, whiteSpace: "pre" }}>
            [{row.level}] {row.text}
          </div>
        ))}
      </div>
    </div>
  );
}
```"#),
        ("systems_gpu_architecture", r#"<|user|>Explain how modern Mixture-of-Experts (MoE) inference interacts with GPU HBM bandwidth, PCIe Gen5 DMA, page-locked host memory, and KV cache compression (MLA + sparse indexing). How do you design a 3-tier VRAM/RAM/NVMe paging system without thrashing?<|assistant|><think>Break down the memory hierarchy bottleneck: single-token decode is strictly memory-bandwidth bound (arithmetic intensity ~1 FLOP/byte). At 1.8 TB/s HBM3/GDDR7, active 18B params at 4bpw (~9 GB) take ~5 ms/token = 200 tok/s upper bound if resident. When experts overflow VRAM into host RAM, pinned host memory avoids an extra CPU memcpy staging bounce and saturates PCIe Gen4/5 (~25-50 GB/s -> 0.25-0.5 ms per 12 MB slab). Thrashing occurs when LRU/FIFO promotes one-off experts and evicts globally hot ones; solving it requires a global frequency prior floor + LFU margin hysteresis.</think>### Memory Hierarchy & MoE Decode Arithmetic

During single-token autoregressive decode (`batch = 1`), every routed expert weight matrix is read once per token, giving an arithmetic intensity of roughly 1–2 FLOPs per byte—squarely in the memory-bandwidth-bound regime.

1. **Tier 0 (VRAM):** Keeping the globally hottest experts across all layers in VRAM maximizes the fraction of tokens served at full GDDR7/HBM bandwidth (~1.8 TB/s). Because expert skew differs dramatically across layers, global greedy placement strictly outperforms equal slots per layer.
2. **Tier 1a (Page-Locked Pinned RAM):** Pinning the next hottest working set lets the GPU DMA engine stream missed 12 MiB slabs directly over PCIe without a CPU-side memcpy into a staging buffer.
3. **Tier 1b (Pageable RAM) & Tier 2 (NVMe Direct I/O):** Catching the remaining warm tail in pageable RAM eliminates 98–99% of NVMe reads, while 4 KiB-aligned `FILE_FLAG_NO_BUFFERING` direct reads prevent OS page-cache bloat on cold tail misses.
4. **Anti-Thrash Hysteresis:** Combining a static multi-domain frequency prior floor with an LFU promotion margin prevents transient topic spikes from evicting universally hot experts (such as punctuation, syntax, and reasoning experts)."#),
        ("multilingual_ja_zh_en", r#"<|user|>Rustの所有権システムと借用チェッカーが、データ競合（data race）をコンパイル時に完全に防げる理由を、具体例を交えてわかりやすく解説してください。<|assistant|><think>日本語でわかりやすく、所有権・不変借用(&T)と可変借用(&mut T)の排他ルール、Send/Syncトレイトによるスレッド間の安全性保証を具体例とともに説明する。</think>Rustがコンパイル時にデータ競合（data race）を防げる理由は、**「エイリアシングと可変性の排他原則（Aliasing XOR Mutability）」**と **`Send` / `Sync` トレイト** の組み合わせにあります。

1. **借用ルール:** 任意の時点で、あるデータに対して存在できるのは「複数の不変参照（`&T`）」または「たった1つの可変参照（`&mut T`）」のどちらか一方だけです。データ競合の必要条件（複数スレッドからの同時アクセス＋少なくとも1つが書き込み＋同期なし）を型システムレベルで断ち切ります。
2. **`Send` と `Sync`:** スレッド間での所有権移動（`Send`）や参照共有（`Sync`）が安全な型だけをコンパイラが許可します。たとえば非スレッドセーフな `Rc<T>` を別スレッドに渡そうとするとコンパイルエラーになり、`Arc<Mutex<T>>` の利用を促されます。

<|user|>请简要比较 Transformer 中的 Multi-Head Attention (MHA)、Grouped-Query Attention (GQA) 和 Multi-Head Latent Attention (MLA) 在长上下文推理中的 KV Cache 显存占用与计算特点。<|assistant|><think>用中文清晰对比 MHA、GQA 和 MLA 的 KV Cache 压缩机制，特别是 MLA 通过低秩联合压缩 latent vector 并在推理时进行权重吸收（weight absorption）来大幅降低显存占用。</think>在长上下文推理中，三者的核心区别在于 KV Cache 的压缩方式：
- **MHA**：每个注意力头维护独立的 K 和 V，显存占用最大，长上下文下极易成为带宽瓶颈。
- **GQA**：多个 Query 头共享同一组 K/V 头，显存按分组比例线性下降，实现简单且推理高效。
- **MLA（Multi-Head Latent Attention）**：将 K/V 联合投影到一个低秩隐向量（如 512 维）中缓存，并通过矩阵吸收（Weight Absorption）直接在隐空间计算注意力分数，在保持多头表达能力的同时将 KV Cache 压缩一个数量级，结合 KPool 稀疏索引可轻松支持 327K+ 上下文。"#),
        ("general_reasoning_qa", r#"<|user|>Compare Raft and Paxos consensus algorithms for a distributed key-value store. When would you choose Raft over Multi-Paxos, how do you handle read linearization without going through the Raft log on every read, and what causes split-vote livelocks?<|assistant|><think>Cover Raft vs Multi-Paxos (strong leader, log continuity, understandability vs flexible out-of-order log commits), ReadIndex / Leader Leases for linearizable reads without disk fsync, and randomized election timeouts + Pre-Vote extension to prevent split votes and disruptive partitioned nodes.</think>### Raft vs. Multi-Paxos

Both achieve fault-tolerant state-machine replication tolerating $f$ crash faults among $2f+1$ nodes. **Raft** enforces a strong leader whose log must be at least as up-to-date as any majority and appends entries strictly sequentially, simplifying membership changes (joint consensus / single-server changes) and snapshots. **Multi-Paxos** permits out-of-order slot commits and leaderless or flexible quorum variants (EPaxos, Flexible Paxos), which can reduce cross-region latency at the cost of significantly more complex log-gap recovery.

### Fast Linearizable Reads
- **ReadIndex:** The leader records its current `commitIndex`, confirms leadership via a lightweight heartbeat round to a quorum (no log append or `fsync`), waits until `appliedIndex >= readIndex`, and serves the read locally.
- **Leader Leases:** If bounded clock drift is guaranteed, the leader serves reads locally during its lease window with zero network round-trips—risking stale reads if a VM pause or NTP jump violates the drift bound.

### Split Votes & Pre-Vote
Simultaneous election timeouts split votes across candidates; randomized timeouts break symmetry in expectation. Adding the **Pre-Vote** phase stops a network-partitioned node from incrementing its term repeatedly and disrupting a healthy leader when connectivity returns."#),
    ];
    for &(name, text) in curated {
        prefill_docs.push((name, text.to_string()));
    }

    // 2. Real Rust & CUDA codebase slices (high-entropy real engineering code!)
    let repo_files = [
        ("rust_forward", "crates/smalltide-model-glm5/src/forward.rs"),
        ("rust_pager", "crates/smalltide-model-glm5/src/pager.rs"),
        ("cuda_glm5_ops", "crates/smalltide-backend-cuda/kernels/glm5_ops.cuh"),
        ("cuda_exl3_ops", "crates/smalltide-backend-cuda/kernels/exl3_ops.cuh"),
        ("rust_tokenizer", "crates/smalltide-io/src/tokenizer.rs"),
        ("rust_server", "crates/smalltide-cli/src/server.rs"),
        ("rust_chat", "crates/smalltide-cli/src/glm5_chat.rs"),
        ("rust_stide_pack", "crates/smalltide-io/src/stide_pack.rs"),
    ];
    for (tag, rel_path) in repo_files {
        if let Ok(content) = std::fs::read_to_string(rel_path) {
            // Take up to ~6,000 chars per file wrapped in a realistic code-review prompt
            let snippet: String = content.chars().take(6000).collect();
            let wrapped = format!(
                "<|user|>Review the following source file (`{rel_path}`) for correctness, memory safety, and performance bottlenecks:\n```\n{snippet}\n```<|assistant|><think>Analyze the key hot paths, synchronization barriers, and buffer lifetimes in `{rel_path}`.</think>"
            );
            prefill_docs.push((tag, wrapped));
        }
    }
    for path in &extra_corpus {
        if let Ok(content) = std::fs::read_to_string(path) {
            prefill_docs.push(("user_corpus", content));
        }
    }

    // Phase 1: Batched prefill calibration across all domains (up to `prefill_target_tokens`)
    let t_cal = Instant::now();
    let mut total_pre_tokens = 0usize;
    let max_doc_tokens = 1536usize;
    println!("\n[Phase 1/2] Running multi-domain batched prefill calibration...");
    for (tag, text) in &prefill_docs {
        if total_pre_tokens >= prefill_target_tokens {
            break;
        }
        let mut ids = tok.encode(text);
        let rem = prefill_target_tokens - total_pre_tokens;
        let take = ids.len().min(max_doc_tokens).min(rem);
        if take == 0 {
            continue;
        }
        ids.truncate(take);
        engine.reset().expect("reset before doc");
        engine.reset_pager_stats();
        let t0 = Instant::now();
        engine.prefill_no_logits(&ids).expect("prefill_no_logits");
        let dt = t0.elapsed().as_secs_f64();
        let st = engine.pager_stats();
        total_pre_tokens += ids.len();
        println!(
            "  [{tag:<22}] {:>4} tok in {:>5.2}s ({:>5.1} tok/s) | VRAM={:>5.1}% RAM={:>5.1}% NVMe={:>4.1}% | total={}",
            ids.len(),
            dt,
            ids.len() as f64 / dt.max(1e-6),
            st.vram_hit_rate() * 100.0,
            100.0 * st.ram_hits as f64 / st.total_lookups().max(1) as f64,
            100.0 * st.nvme_hits as f64 / st.total_lookups().max(1) as f64,
            total_pre_tokens
        );
    }

    // Phase 2: Live autoregressive decode rollouts across 8 diverse domains
    let decode_prompts: &[(&str, &str)] = &[
        ("dec_rust_concurrency", "Implement a bounded MPMC work-stealing ring buffer in safe Rust with clear invariants."),
        ("dec_python_algo", "Write a Python implementation of A* pathfinding on a weighted 2D grid with diagonal movement and unit tests."),
        ("dec_math_reasoning", "Find all positive integers n such that n^2 + 3n + 11 is divisible by 5, and prove your answer rigorously."),
        ("dec_sql_systems", "Explain MVCC snapshot isolation vs Serializable Snapshot Isolation (SSI) in PostgreSQL with a write-skew example."),
        ("dec_debug_linux", "A Linux service shows high system CPU% and thousands of futex wakes per second under load. Give a step-by-step perf/bpftrace triage plan."),
        ("dec_json_extract", "Return a compact JSON schema and example payload for a CI/CD build pipeline DAG with matrix builds, caching, and artifact outputs."),
        ("dec_writing_summary", "Write a clear technical design RFC summarizing pros, cons, and migration risks of moving from REST polling to Server-Sent Events."),
        ("dec_japanese_qa", "GPUのTensor Coreとメモリ帯域幅（Memory Bandwidth）の違い、および大規模言語モデルの推論（PrefillとDecode）でのボトルネックの違いを日本語で簡潔に説明してください。"),
    ];

    let mut total_dec_tokens = 0usize;
    if decode_tokens_per_prompt > 0 {
        println!("\n[Phase 2/2] Running {} live decode rollouts ({} tok each)...", decode_prompts.len(), decode_tokens_per_prompt);
        let mut rng = XorShift64::new(1337);
        for (tag, prompt) in decode_prompts {
            engine.reset().expect("reset before decode rollout");
            let msgs = vec![json!({"role": "user", "content": prompt})];
            let rendered = render_glm5_chat(&msgs, None, Some("low"), true, true);
            let prompt_ids = tok.encode(&rendered);
            let mut logits = engine.prefill(&prompt_ids).expect("prefill decode prompt");
            engine.reset_pager_stats();
            let t0 = Instant::now();
            let mut n_gen = 0usize;
            for _ in 0..decode_tokens_per_prompt {
                let next_id = sample_logits(&logits, 0.6, 0.95, &mut rng);
                n_gen += 1;
                if is_glm5_stop_token(next_id) {
                    break;
                }
                logits = engine.decode_one(next_id).expect("decode_one");
            }
            let dt = t0.elapsed().as_secs_f64();
            let st = engine.pager_stats();
            total_dec_tokens += n_gen;
            println!(
                "  [{tag:<22}] {:>3} tok in {:>5.2}s ({:>4.1} tok/s) | VRAM={:>5.1}% RAM={:>5.1}% NVMe={:>4.1}% promo={}",
                n_gen,
                dt,
                n_gen as f64 / dt.max(1e-6),
                st.vram_hit_rate() * 100.0,
                100.0 * st.ram_hits as f64 / st.total_lookups().max(1) as f64,
                100.0 * st.nvme_hits as f64 / st.total_lookups().max(1) as f64,
                st.promotions
            );
        }
    }

    // Export, optionally merge with existing DB, print full coverage diagnostics, and save!
    let session_db = engine.export_session_db();
    let final_db = if merge_existing {
        let mut db = Glm5ExpertDatabase::load_from_file(
            &out_path,
            session_db.num_moe_layers,
            session_db.n_routed_experts,
        )
        .unwrap_or_else(|| Glm5ExpertDatabase::new(session_db.num_moe_layers, session_db.n_routed_experts));
        db.merge_session(&session_db.counts, &session_db.weight_mass, session_db.total_tokens);
        db
    } else {
        session_db
    };

    let vram_slots = engine.pager.vram_slots;
    let pinned_slots = engine.pager.pinned_ram_slots();
    let ram_slots = engine.pager.ram_slots;
    println!("\n=== GLM-5.3-Flash Expert Database Summary ===");
    println!(
        "Elapsed: {:.1}s | Prefill: {} tok | Decode: {} tok | Total DB tokens: {}",
        t_cal.elapsed().as_secs_f64(),
        total_pre_tokens,
        total_dec_tokens,
        final_db.total_tokens
    );
    println!("Current config ({vram_slots} VRAM / {pinned_slots} pinned / {ram_slots} RAM):");
    println!("  {}", final_db.coverage_report(vram_slots, pinned_slots, ram_slots));
    let pinned_32g = ((32usize << 30) / engine.pager.layout.aligned_slab_bytes).min(ram_slots);
    println!("With 32 GiB pinned RAM ({pinned_32g} pinned slots):");
    println!("  {}", final_db.coverage_report(vram_slots, pinned_32g, ram_slots));

    final_db.save_to_file(&out_path).expect("save expert db");
    println!("Saved expert database to {}", out_path.display());
}

#[derive(Clone, Copy)]
struct XorShift64(u64);
impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        ((x >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

fn sample_logits(logits: &[f32], temp: f32, top_p: f32, rng: &mut XorShift64) -> u32 {
    if temp <= 1e-5 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }
    let inv_t = 1.0 / temp;
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    // Keep top-256 candidates by logit before softmax for fast O(V) top-p sampling
    let mut top: Vec<(u32, f32)> = Vec::with_capacity(256);
    let thresh = max_v - 20.0 * temp;
    for (i, &v) in logits.iter().enumerate() {
        if v >= thresh {
            top.push((i as u32, ((v - max_v) * inv_t).exp()));
        }
    }
    if top.is_empty() {
        return 0;
    }
    top.sort_by(|a, b| b.1.total_cmp(&a.1));
    let sum: f32 = top.iter().map(|x| x.1).sum();
    let cutoff = top_p.clamp(0.01, 1.0) * sum;
    let mut cum = 0.0f32;
    let mut keep = top.len();
    for (idx, &(_, p)) in top.iter().enumerate() {
        cum += p;
        if cum >= cutoff {
            keep = idx + 1;
            break;
        }
    }
    let kept_sum: f32 = top[..keep].iter().map(|x| x.1).sum();
    let r = rng.next_f32() * kept_sum;
    let mut acc = 0.0f32;
    for &(id, p) in &top[..keep] {
        acc += p;
        if acc >= r {
            return id;
        }
    }
    top[keep - 1].0
}

/// CLI single-prompt runner: `smalltide-cli run --model D:\models\GLM-5.3-Flash-EXL3-4bpw -p "..."`.
pub fn run_glm5_generate(model_dir: &Path, args: &[String]) {
    let mut prompt_text = String::from("Write a fast Rust function to check if a number is prime.");
    let mut max_tokens: usize = 512;
    let mut temp: f32 = 0.6;
    let mut top_p: f32 = 0.95;
    let mut effort = String::from("max");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-p" | "--prompt" if i + 1 < args.len() => {
                prompt_text = args[i + 1].clone();
                i += 2;
            }
            "--max-tokens" | "-n" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().unwrap_or(max_tokens);
                i += 2;
            }
            "--temp" | "--temperature" if i + 1 < args.len() => {
                temp = args[i + 1].parse().unwrap_or(temp);
                i += 2;
            }
            "--top-p" if i + 1 < args.len() => {
                top_p = args[i + 1].parse().unwrap_or(top_p);
                i += 2;
            }
            "--effort" if i + 1 < args.len() => {
                effort = args[i + 1].clone();
                i += 2;
            }
            _ => i += 1,
        }
    }

    let device_id = env_usize("SMALLTIDE_CUDA_DEVICE", 0);
    let ecfg = glm5_engine_config_from_env();
    println!(
        "=== SmallTide GLM-5.3-Flash EXL3 4bpw Runner ===\nModel: {}\nDense: {:?} | KV: {:?} (max_ctx={}) | VRAM pool: {} GiB | RAM pool: {} GiB | Spec: {} (K={})",
        model_dir.display(),
        ecfg.dense_precision,
        ecfg.kv_format,
        ecfg.max_ctx,
        ecfg.pager.vram_budget_bytes >> 30,
        ecfg.pager.ram_budget_bytes >> 30,
        if ecfg.spec_enabled { "ON" } else { "OFF" },
        ecfg.spec_draft_k,
    );

    println!("{}", prefill_limits_banner(&ecfg));

    let tok = BpeTokenizer::from_file(&model_dir.join("tokenizer.json")).expect("load tokenizer.json");
    let mut engine = Glm5Engine::load(model_dir, device_id, ecfg).expect("load Glm5Engine");

    let msgs = vec![json!({"role": "user", "content": prompt_text})];
    let rendered = render_glm5_chat(&msgs, None, Some(&effort), true, true);
    let prompt_ids = tok.encode(&rendered);

    let do_pre_prof = env_bool("SMALLTIDE_PREFILL_PROFILE", false);
    if do_pre_prof {
        let _ = engine.backend.set_kernel_timing(true);
    }
    let t_pre = Instant::now();
    let logits = engine.prefill(&prompt_ids).expect("prefill");
    let pre_s = t_pre.elapsed().as_secs_f64();
    if do_pre_prof {
        let mut sorted = engine.backend.take_kernel_times();
        let _ = engine.backend.set_kernel_timing(false);
        sorted.sort_by(|a, b| b.2.total_cmp(&a.2));
        let total_ms: f64 = sorted.iter().map(|x| x.2).sum();
        eprintln!("[prefill-profile] total GPU kernel time = {:.1} ms (wall = {:.1} ms)", total_ms, pre_s * 1e3);
        for (name, cnt, ms) in sorted.iter().take(20) {
            eprintln!(
                "  {:40} {:6} calls  {:8.1} ms  ({:5.1}%)",
                name,
                cnt,
                ms,
                100.0 * *ms / total_ms.max(1e-6),
            );
        }
    }
    let pre_st = engine.pager_stats();
    let (pre_slabs, pre_bytes) = engine.prefill_nvme_reads();
    eprintln!(
        "[glm5] prefill {} tokens in {:.2}s ({:.1} tok/s) | VRAM={:.1}% (vram={} ram={} nvme={} skipped={} nvme_t={:.2}s) | disk: {} slabs ({} MiB)",
        prompt_ids.len(),
        pre_s,
        prompt_ids.len() as f64 / pre_s.max(1e-6),
        pre_st.vram_hit_rate() * 100.0,
        pre_st.vram_hits,
        pre_st.ram_hits,
        pre_st.nvme_hits,
        pre_st.skipped_hits,
        pre_st.nvme_us as f64 * 1e-6,
        pre_slabs,
        pre_bytes >> 20,
    );
    let adapt_cfg = AdaptiveBulkConfig::from_env();
    if adapt_cfg.enabled && (adapt_cfg.post_prefill_vram > 0 || adapt_cfg.post_prefill_pinned > 0) {
        if let Ok(rep) = engine.rebalance_from_demand(
            true,
            adapt_cfg.post_prefill_vram,
            adapt_cfg.post_prefill_nvme,
            adapt_cfg.post_prefill_pinned,
            adapt_cfg.min_demand,
            false,
        ) {
            if rep.total_swaps() > 0 {
                eprintln!(
                    "[glm5-adapt] post-prefill bulk load: +{}->VRAM (pin={} page={} nvme={}), +{}->Pinned (page={} nvme={}) in {:.0} ms",
                    rep.total_vram(),
                    rep.to_vram_from_pinned,
                    rep.to_vram_from_pageable,
                    rep.to_vram_from_nvme,
                    rep.total_pinned(),
                    rep.to_pinned_from_pageable,
                    rep.to_pinned_from_nvme,
                    rep.elapsed_ms,
                );
            }
        }
    }
    engine.reset_pager_stats();
    engine.reset_spec_stats();
    let _ = engine.backend.take_host_stats();
    let graph0 = engine.backend.auto_graph_stats();
    let do_kprof = env_bool("SMALLTIDE_KERNEL_PROFILE", false);
    if do_kprof {
        let _ = engine.backend.set_kernel_timing(true);
    }

    let mut rng = XorShift64::new(42);
    let mut parser = Glm5AnswerParser::new(true);
    let mut printed_think_hdr = false;
    let mut printed_ans_hdr = false;
    let t_dec = Instant::now();
    let mut gen_count = 0usize;

    let mut emit_token = |next_id: u32,
                          gen_count: &mut usize,
                          printed_think_hdr: &mut bool,
                          printed_ans_hdr: &mut bool|
     -> bool {
        *gen_count += 1;
        for delta in parser.push_token(next_id, &tok) {
            match delta {
                Glm5Delta::Reasoning(s) => {
                    if !*printed_think_hdr {
                        print!("<think>");
                        *printed_think_hdr = true;
                    }
                    print!("{s}");
                    let _ = std::io::stdout().flush();
                }
                Glm5Delta::Content(s) => {
                    if *printed_think_hdr && !*printed_ans_hdr {
                        print!("</think>\n");
                        *printed_ans_hdr = true;
                    }
                    print!("{s}");
                    let _ = std::io::stdout().flush();
                }
                Glm5Delta::ToolCall(tc) => {
                    println!("\n[tool_call] {}({})", tc.name, tc.arguments_json);
                }
            }
        }
        is_glm5_stop_token(next_id)
    };

    if max_tokens > 0 {
        let mut cur_tok = sample_logits(&logits, temp, top_p, &mut rng);
        if !emit_token(cur_tok, &mut gen_count, &mut printed_think_hdr, &mut printed_ans_hdr) {
            let draft_k = engine.spec_draft_k;
            let use_spec = engine.has_spec();
            let mut next_mid_adapt = adapt_cfg.mid_decode_interval;
            while gen_count < max_tokens {
                if use_spec {
                    let rem = max_tokens - gen_count;
                    let step_k = draft_k.min(rem.saturating_sub(1));
                    let (emitted, _committed) = engine
                        .spec_decode_step(cur_tok, step_k, temp, top_p, &mut || rng.next_f32())
                        .expect("spec_decode_step");
                    let mut stopped = false;
                    for &t in &emitted {
                        if gen_count >= max_tokens {
                            stopped = true;
                            break;
                        }
                        if emit_token(t, &mut gen_count, &mut printed_think_hdr, &mut printed_ans_hdr) {
                            stopped = true;
                            break;
                        }
                        cur_tok = t;
                    }
                    if stopped {
                        break;
                    }
                } else {
                    let next_logits = engine.decode_one(cur_tok).expect("decode_one");
                    cur_tok = sample_logits(&next_logits, temp, top_p, &mut rng);
                    if emit_token(cur_tok, &mut gen_count, &mut printed_think_hdr, &mut printed_ans_hdr) {
                        break;
                    }
                }
                if adapt_cfg.enabled
                    && adapt_cfg.mid_decode_interval > 0
                    && gen_count >= next_mid_adapt
                    && (adapt_cfg.mid_decode_vram > 0 || adapt_cfg.mid_decode_pinned > 0)
                {
                    next_mid_adapt = gen_count + adapt_cfg.mid_decode_interval;
                    if let Ok(rep) = engine.rebalance_from_demand(
                        false,
                        adapt_cfg.mid_decode_vram,
                        adapt_cfg.mid_decode_vram,
                        adapt_cfg.mid_decode_pinned,
                        adapt_cfg.min_demand,
                        adapt_cfg.mid_decode_disk_only,
                    ) {
                        if rep.total_swaps() > 0 {
                            eprintln!(
                                "\n[glm5-adapt] mid-decode@{gen_count} bulk load ({}): +{}->VRAM (nvme={}), +{}->Pinned (nvme={}) in {:.0} ms",
                                if adapt_cfg.mid_decode_disk_only { "disk-only" } else { "all-tiers" },
                                rep.total_vram(),
                                rep.to_vram_from_nvme,
                                rep.total_pinned(),
                                rep.to_pinned_from_nvme,
                                rep.elapsed_ms,
                            );
                        }
                    }
                }
            }
        }
    }
    for delta in parser.finish() {
        match delta {
            Glm5Delta::Reasoning(s) | Glm5Delta::Content(s) => print!("{s}"),
            Glm5Delta::ToolCall(tc) => println!("\n[tool_call] {}({})", tc.name, tc.arguments_json),
        }
    }
    println!();
    let dec_s = t_dec.elapsed().as_secs_f64();
    if do_kprof {
        let times = engine.backend.take_kernel_times();
        let _ = engine.backend.set_kernel_timing(false);
        let tot_ms: f64 = times.iter().map(|t| t.2).sum();
        eprintln!("[glm5-prof] total GPU kernel time = {:.1} ms:", tot_ms);
        for (name, cnt, ms) in times.iter().take(18) {
            eprintln!("  {:36} {:6} calls  {:8.2} ms ({:5.1}%, {:6.1} us/call)", name, cnt, ms, 100.0 * ms / tot_ms.max(1e-6), 1000.0 * ms / (*cnt).max(1) as f64);
        }
    }
    let st = engine.pager_stats();
    // Where a step's host time goes (per speculative step, or per token without a drafter).
    if let Some((used, resident_cap)) = engine.backend.resident_vram_info() {
        eprintln!(
            "[glm5-host] process video memory {:.2} GiB, resident cap {:.2} GiB ({})",
            used as f64 / (1u64 << 30) as f64,
            resident_cap as f64 / (1u64 << 30) as f64,
            if used > resident_cap { "OVER: the excess is served from system memory" } else { "all resident" },
        );
    }
    {
        let (launches, launch_ms, syncs, sync_ms) = engine.backend.take_host_stats();
        let g1 = engine.backend.auto_graph_stats();
        let steps = engine.spec_stats().map(|s| s.steps).filter(|&n| n > 0).unwrap_or(gen_count.max(1) as u64) as f64;
        eprintln!(
            "[glm5-host] per step: {:.2} ms wall | {:.0} kernels ({:.1} graph replays, {:.0} eager, {:.0} arg updates) | launch {:.2} ms | {:.1} syncs {:.2} ms | route: {:.1} reads, flush {:.2} ms, wait {:.2} ms",
            dec_s * 1e3 / steps,
            launches as f64 / steps,
            (g1.0 - graph0.0) as f64 / steps,
            (g1.3 - graph0.3) as f64 / steps,
            (g1.2 - graph0.2) as f64 / steps,
            launch_ms / steps,
            syncs as f64 / steps,
            sync_ms / steps,
            st.route_reads as f64 / steps,
            st.route_flush_us as f64 * 1e-3 / steps,
            st.route_wait_us as f64 * 1e-3 / steps,
        );
    }
    let spec_str = if let Some(sp) = engine.spec_stats() {
        if sp.steps > 0 {
            format!(
                " | spec[{}]: acc={:.1}% ({:.2} tok/step, {}/{}) draft={:.2}s verify={:.2}s rb={:.2}s | steps by drafts verified {:?}, by drafts accepted {:?}",
                engine.drafter_name(),
                sp.acceptance_rate() * 100.0,
                sp.avg_tokens_per_step(),
                sp.accepted,
                sp.drafted,
                sp.draft_us as f64 * 1e-6,
                sp.verify_us as f64 * 1e-6,
                sp.rollback_us as f64 * 1e-6,
                sp.len_hist,
                sp.acc_hist,
            )
        } else {
            String::new()
        }
    } else {
        String::new()
    };
    eprintln!(
        "[glm5] decoded {} tokens in {:.2}s ({:.1} tok/s) | VRAM+Ring={:.1}% (vram={} ring={} uva={} ram={} nvme={} skip={}) wt_kept={:.2}% | time: nvme={:.2}s miss_exec={:.2}s promo={:.2}s{}",
        gen_count,
        dec_s,
        gen_count as f64 / dec_s.max(1e-6),
        st.vram_hit_rate() * 100.0,
        st.vram_hits,
        st.ring_hits,
        st.uva_hits,
        st.ram_hits,
        st.nvme_hits,
        st.skipped_hits,
        st.weight_kept_rate() * 100.0,
        st.nvme_us as f64 * 1e-6,
        st.miss_exec_us as f64 * 1e-6,
        st.promo_us as f64 * 1e-6,
        spec_str,
    );
    let _ = engine.save_priors(model_dir);
}

/// Per-lane live prefix cache state (mirrors Inkling's per-lane live sequence + checkpoints).
#[derive(Default)]
struct LanePrefixState {
    cached_tokens: Vec<u32>,
    checkpoints: Vec<Glm5PrefixCheckpoint>,
    last_logits: Vec<f32>,
    live_prompt_end: usize,
    live_resumes: u32,
    cacheable: bool,
}

impl LanePrefixState {
    fn clear(&mut self) {
        self.cached_tokens.clear();
        self.checkpoints.clear();
        self.last_logits.clear();
        self.live_prompt_end = 0;
        self.live_resumes = 0;
        self.cacheable = false;
    }
}

/// Shared worker state owned exclusively by the single GPU engine-worker thread.
struct Glm5WorkerState {
    engine: Glm5Engine,
    lanes: Vec<LanePrefixState>,
    model_dir: PathBuf,
    prefix_cache: bool,
    parked: Vec<ParkedConv>,
    park_budget_bytes: usize,
    park_max_convs: usize,
    park_verify: bool,
    park_tick: u64,
    adapt_cfg: AdaptiveBulkConfig,
    last_post_prefill_adapt: Option<Instant>,
    prefill_tokens_since_adapt: usize,
    batch_decode: bool,
    batch_spec: bool,
    batch_spec_width: usize,
    active_count: Arc<AtomicUsize>,
}

/// A conversation that is not in the engine any more: its tokens, the device KV of all its
/// positions and the checkpoints to resume from (the last one is at `tokens.len()`).
struct ParkedConv {
    tokens: Vec<u32>,
    checkpoints: Vec<Glm5PrefixCheckpoint>,
    kv: Glm5KvSnapshot,
    prompt_end: usize,
    resumes: u32,
    tick: u64,
    bytes: usize,
}

/// Shorter sequences are not worth a checkpoint's host RAM: prefilling them again is quick.
const PARK_MIN_TOKENS: usize = 256;

fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

fn best_checkpoint(prompt: &[u32], lcp: usize, checkpoints: &[Glm5PrefixCheckpoint]) -> Option<usize> {
    checkpoints
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            c.pos > 0
                && c.pos <= lcp
                && (c.pos < prompt.len() || c.logits.is_some())
                && c.tokens[..] == prompt[..c.pos]
        })
        .max_by_key(|(_, c)| c.pos)
        .map(|(idx, _)| idx)
}

fn reusable_tokens(prompt: &[u32], tokens: &[u32], checkpoints: &[Glm5PrefixCheckpoint], extendable: bool) -> usize {
    let lcp = common_prefix_len(prompt, tokens);
    if extendable && !tokens.is_empty() && lcp == tokens.len() {
        return lcp;
    }
    best_checkpoint(prompt, lcp, checkpoints).map_or(0, |i| checkpoints[i].pos)
}

/// Copies the live conversation on `lane` to host RAM before another request overwrites it.
fn park_lane(st: &mut Glm5WorkerState, lane: usize) {
    let len = st.lanes[lane].cached_tokens.len();
    if !st.prefix_cache
        || !st.lanes[lane].cacheable
        || st.park_budget_bytes == 0
        || len < PARK_MIN_TOKENS
        || st.engine.lane_pos(lane) != len
    {
        return;
    }
    let t0 = Instant::now();
    let mut end_cp = match st.engine.capture_checkpoint_lane(lane, st.lanes[lane].cached_tokens.clone()) {
        Ok(cp) => cp,
        Err(e) => {
            eprintln!("[glm5-srv] prefix cache: could not checkpoint lane {lane}: {e}");
            return;
        }
    };
    if !st.lanes[lane].last_logits.is_empty() {
        end_cp.logits = Some(st.lanes[lane].last_logits.clone());
    }
    let kv = match st.engine.capture_kv_snapshot_lane(lane) {
        Ok(kv) => kv,
        Err(e) => {
            eprintln!("[glm5-srv] prefix cache: could not copy lane {lane} KV: {e}");
            return;
        }
    };
    let live_prompt_end = st.lanes[lane].live_prompt_end;
    let first_cp = st.lanes[lane]
        .checkpoints
        .iter()
        .filter(|c| c.pos < live_prompt_end)
        .map(|c| c.pos)
        .min();
    let before_end = st.lanes[lane]
        .checkpoints
        .iter()
        .filter(|c| c.pos < live_prompt_end)
        .map(|c| c.pos)
        .max();
    let mut checkpoints: Vec<Glm5PrefixCheckpoint> = st.lanes[lane]
        .checkpoints
        .iter()
        .filter(|c| {
            c.pos < len
                && (c.pos == live_prompt_end || Some(c.pos) == before_end || Some(c.pos) == first_cp)
        })
        .cloned()
        .collect();
    checkpoints.sort_by_key(|c| c.pos);
    checkpoints.dedup_by_key(|c| c.pos);
    checkpoints.push(end_cp);
    let bytes = kv.host_bytes() + checkpoints.iter().map(|c| c.host_bytes()).sum::<usize>() + len * 4;

    let tokens = st.lanes[lane].cached_tokens.clone();
    st.parked.retain(|p| !tokens.starts_with(&p.tokens));
    st.park_tick += 1;
    st.parked.push(ParkedConv {
        tokens,
        checkpoints,
        kv,
        prompt_end: live_prompt_end,
        resumes: st.lanes[lane].live_resumes,
        tick: st.park_tick,
        bytes,
    });
    let mut evicted = 0usize;
    while st.parked.len() > st.park_max_convs
        || st.parked.iter().map(|p| p.bytes).sum::<usize>() > st.park_budget_bytes
    {
        let victim = (0..st.parked.len())
            .min_by_key(|&i| (st.parked[i].resumes > 0, st.parked[i].tick))
            .unwrap();
        st.parked.remove(victim);
        evicted += 1;
    }
    let kept = st.parked.last().map_or(false, |p| p.tick == st.park_tick);
    eprintln!(
        "[glm5-srv] prefix cache: parked lane {lane} ({len} tok, {} MiB) in {:.2}s{} | holding {} convs, {} of {} MiB{}",
        bytes >> 20,
        t0.elapsed().as_secs_f64(),
        if kept { "" } else { " (over budget: dropped)" },
        st.parked.len(),
        st.parked.iter().map(|p| p.bytes).sum::<usize>() >> 20,
        st.park_budget_bytes >> 20,
        if evicted > 0 { format!(" ({evicted} evicted)") } else { String::new() },
    );
}

fn best_parked(parked: &[ParkedConv], prompt: &[u32], more_than: usize) -> Option<usize> {
    parked
        .iter()
        .enumerate()
        .map(|(i, p)| (i, reusable_tokens(prompt, &p.tokens, &p.checkpoints, false)))
        .filter(|&(_, r)| r > more_than)
        .max_by_key(|&(_, r)| r)
        .map(|(i, _)| i)
}

fn unpark_into_lane(st: &mut Glm5WorkerState, lane: usize, p: ParkedConv) {
    let t0 = Instant::now();
    let end = p.checkpoints.last().expect("a parked conversation has its end checkpoint");
    let res = st
        .engine
        .restore_kv_snapshot_lane(lane, &p.kv)
        .and_then(|_| st.engine.restore_checkpoint_lane(lane, end));
    if st.park_verify && res.is_ok() {
        match st.engine.capture_kv_snapshot_lane(lane) {
            Ok(back) if back.same_bytes(&p.kv) => {
                eprintln!("[glm5-srv] prefix cache: verify OK (lane {lane} KV matches parked copy)")
            }
            Ok(_) => eprintln!("[glm5-srv] prefix cache: VERIFY FAILED (lane {lane} KV differs)"),
            Err(e) => eprintln!("[glm5-srv] prefix cache: verify error: {e}"),
        }
    }
    match res {
        Ok(()) => {
            eprintln!(
                "[glm5-srv] prefix cache: resumed parked conv into lane {lane} ({} tok, {} MiB) in {:.2}s",
                p.tokens.len(),
                p.bytes >> 20,
                t0.elapsed().as_secs_f64()
            );
            let lm = &mut st.lanes[lane];
            lm.last_logits = end.logits.clone().unwrap_or_default();
            lm.cached_tokens = p.tokens;
            lm.checkpoints = p.checkpoints;
            lm.live_prompt_end = p.prompt_end;
            lm.live_resumes = p.resumes + 1;
            lm.cacheable = true;
        }
        Err(e) => {
            eprintln!("[glm5-srv] prefix cache: unpark into lane {lane} failed ({e}); resetting");
            let _ = st.engine.reset_lane(lane);
            st.lanes[lane].clear();
        }
    }
}

fn store_checkpoint(checkpoints: &mut Vec<Glm5PrefixCheckpoint>, cp: Glm5PrefixCheckpoint) {
    if let Some(slot) = checkpoints.iter_mut().find(|c| c.pos == cp.pos) {
        *slot = cp;
        return;
    }
    checkpoints.push(cp);
    checkpoints.sort_by_key(|c| c.pos);
    const MAX_LANE_CHECKPOINTS: usize = 8;
    while checkpoints.len() > MAX_LANE_CHECKPOINTS {
        // Keep checkpoints[0] (system/early prefix) and the latest 2 turn checkpoints;
        // evict the tightest-spaced interior checkpoint so coverage stays evenly spread.
        let mut victim = 1usize;
        let mut best_span = usize::MAX;
        for i in 1..checkpoints.len().saturating_sub(2) {
            let span = checkpoints[i + 1].pos.saturating_sub(checkpoints[i - 1].pos);
            if span < best_span {
                best_span = span;
                victim = i;
            }
        }
        checkpoints.remove(victim);
    }
}

enum Glm5ReqEvent {
    Token(u32),
    Done {
        finish_reason: &'static str,
        prompt_ms: f64,
        predicted_ms: f64,
    },
    Error(String),
}

struct Glm5SubmittedReq {
    req_id: u64,
    created: u64,
    prompt_ids: Vec<u32>,
    max_tokens: usize,
    temp: f32,
    top_p: f32,
    use_cache: bool,
    ev_tx: mpsc::Sender<Glm5ReqEvent>,
}

struct ActiveGlm5Req {
    req_id: u64,
    prompt_len: usize,
    reused_tokens: usize,
    pre_s: f64,
    prefill_log: String,
    t_dec: Instant,
    max_tokens: usize,
    temp: f32,
    top_p: f32,
    rng: XorShift64,
    pending_tok: u32,
    completion_tokens: usize,
    ev_tx: mpsc::Sender<Glm5ReqEvent>,
}

struct ServerHandle {
    tx: mpsc::Sender<Glm5SubmittedReq>,
    req_counter: AtomicU64,
    active_count: Arc<AtomicUsize>,
    n_lanes: usize,
}

/// OpenAI-compatible concurrent multi-lane HTTP server for GLM-5.3-Flash (`/health`, `/v1/models`, `/v1/chat/completions`).
pub fn run_glm5_serve(model_dir: &Path) {
    let host = env_str("SMALLTIDE_HOST").unwrap_or_else(|| "0.0.0.0".into());
    let port = env_usize("SMALLTIDE_PORT", 8000);
    let device_id = env_usize("SMALLTIDE_CUDA_DEVICE", 0);
    let bind_addr = format!("{host}:{port}");

    let listener = match TcpListener::bind(&bind_addr) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[fatal] cannot listen on {bind_addr}: {e}");
            std::process::exit(1);
        }
    };

    let mut ecfg = glm5_engine_config_from_env();
    let n_lanes = env_usize("SMALLTIDE_LANES", 4).clamp(1, MAX_CONCURRENT_LANES);
    ecfg.lanes = n_lanes;
    let batch_decode = env_bool("SMALLTIDE_BATCH_DECODE", true);
    let batch_spec = env_bool("SMALLTIDE_BATCH_SPEC", true);
    let batch_spec_width = env_usize("SMALLTIDE_BATCH_SPEC_WIDTH", 4).clamp(2, 8);

    println!("=== SmallTide GLM-5.3-Flash OpenAI API Server (model: {GLM5_SERVED_MODEL_NAME}) ===");
    println!(
        "Loading {} | dense={:?} kv={:?} max_ctx={} lanes={} (batch_decode={}, batch_spec={}, width={}) vram={}GiB ram={}GiB ...",
        model_dir.display(),
        ecfg.dense_precision,
        ecfg.kv_format,
        ecfg.max_ctx,
        n_lanes,
        batch_decode,
        batch_spec,
        batch_spec_width,
        ecfg.pager.vram_budget_bytes >> 30,
        ecfg.pager.ram_budget_bytes >> 30
    );
    let prefix_cache = env_bool("SMALLTIDE_GLM5_PREFIX_CACHE", true);
    let park_budget_bytes = env_usize("SMALLTIDE_GLM5_PREFIX_CACHE_MIB", 2048) << 20;
    let park_max_convs = env_usize("SMALLTIDE_GLM5_PREFIX_CACHE_CONVS", 8).max(1);
    let park_verify = env_bool("SMALLTIDE_GLM5_PREFIX_VERIFY", false);
    println!(
        "{} | prefix cache: {}",
        prefill_limits_banner(&ecfg),
        if !prefix_cache {
            "off".to_string()
        } else if park_budget_bytes == 0 {
            "on (live lanes only)".to_string()
        } else {
            format!("on (+ up to {} MiB of parked conversations)", park_budget_bytes >> 20)
        }
    );

    let adapt_cfg = AdaptiveBulkConfig::from_env();
    println!(
        "Adaptive bulk load: {}",
        if adapt_cfg.enabled {
            format!(
                "ON (post-prefill<={} VRAM [nvme<={}] + <={} Pinned [min>={} tok, every >={}s & >={} tok] | mid-decode every {} tok <={} VRAM + <={} Pinned [{}] | post-decode<={} VRAM + <={} Pinned)",
                adapt_cfg.post_prefill_vram,
                adapt_cfg.post_prefill_nvme,
                adapt_cfg.post_prefill_pinned,
                adapt_cfg.post_prefill_min_tokens,
                adapt_cfg.post_prefill_cooldown_secs,
                adapt_cfg.post_prefill_interval_tokens,
                adapt_cfg.mid_decode_interval,
                adapt_cfg.mid_decode_vram,
                adapt_cfg.mid_decode_pinned,
                if adapt_cfg.mid_decode_disk_only { "disk-only" } else { "all-tiers" },
                adapt_cfg.post_decode_vram,
                adapt_cfg.post_decode_pinned,
            )
        } else {
            "OFF".to_string()
        }
    );

    let tok = Arc::new(
        BpeTokenizer::from_file(&model_dir.join("tokenizer.json")).expect("load tokenizer.json"),
    );
    let engine = Glm5Engine::load(model_dir, device_id, ecfg).expect("load Glm5Engine");
    let active_count = Arc::new(AtomicUsize::new(0));
    let (tx, rx) = mpsc::channel::<Glm5SubmittedReq>();

    let worker_state = Glm5WorkerState {
        lanes: (0..n_lanes).map(|_| LanePrefixState::default()).collect(),
        engine,
        model_dir: model_dir.to_path_buf(),
        prefix_cache,
        parked: Vec::new(),
        park_budget_bytes,
        park_max_convs,
        park_verify,
        park_tick: 0,
        adapt_cfg,
        last_post_prefill_adapt: None,
        prefill_tokens_since_adapt: 0,
        batch_decode,
        batch_spec,
        batch_spec_width,
        active_count: Arc::clone(&active_count),
    };
    std::thread::Builder::new()
        .name("glm5-engine".into())
        .spawn(move || glm5_worker_loop(worker_state, rx))
        .expect("spawn glm5-engine worker");

    let handle = Arc::new(ServerHandle {
        tx,
        req_counter: AtomicU64::new(0),
        active_count,
        n_lanes,
    });

    println!("Listening on http://{bind_addr}");
    println!("  GET  http://127.0.0.1:{port}/chat");
    for incoming in listener.incoming() {
        let Ok(stream) = incoming else { continue };
        let h = Arc::clone(&handle);
        let tk = Arc::clone(&tok);
        std::thread::spawn(move || handle_http_conn(stream, h, tk));
    }
}

fn write_http_json(stream: &mut TcpStream, status: &str, body: &Value) {
    let payload = body.to_string();
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn write_http_html(stream: &mut TcpStream, html: &str) {
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{html}",
        html.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn finish_active_req(
    st: &mut Glm5WorkerState,
    lane: usize,
    req: ActiveGlm5Req,
    finish_reason: &'static str,
    conc_peak: usize,
) {
    let dec_s = req.t_dec.elapsed().as_secs_f64();
    let dec_pg = st.engine.pager_stats();
    let spec_log = if let Some(sp) = st.engine.spec_stats() {
        if sp.steps > 0 {
            format!(
                " | spec={:.1}% ({:.2} tok/step, d={:.1}s v={:.1}s rb={:.2}s rw={:.1}s miss={:.2}s)",
                sp.acceptance_rate() * 100.0,
                sp.avg_tokens_per_step(),
                sp.draft_us as f64 * 1e-6,
                sp.verify_us as f64 * 1e-6,
                sp.rollback_us as f64 * 1e-6,
                dec_pg.route_wait_us as f64 * 1e-6,
                dec_pg.miss_exec_us as f64 * 1e-6,
            )
        } else {
            format!(
                " | rw={:.1}s miss={:.2}s",
                dec_pg.route_wait_us as f64 * 1e-6,
                dec_pg.miss_exec_us as f64 * 1e-6,
            )
        }
    } else {
        String::new()
    };
    eprintln!(
        "[glm5-srv] req #{} (lane {lane}, conc={conc_peak}): prompt={} (reused={}, prefill={:.2}s{}) | decode={} tok in {dec_s:.2}s ({:.1} tok/s){spec_log} | vram={:.1}% ram={} nvme={} skip={:.1}% | finish={finish_reason}",
        req.req_id,
        req.prompt_len,
        req.reused_tokens,
        req.pre_s,
        req.prefill_log,
        req.completion_tokens,
        req.completion_tokens as f64 / dec_s.max(1e-6),
        dec_pg.vram_hit_rate() * 100.0,
        dec_pg.ram_hits,
        dec_pg.nvme_hits,
        100.0 * dec_pg.skipped_hits as f64 / dec_pg.total_lookups().max(1) as f64,
    );
    let _ = req.ev_tx.send(Glm5ReqEvent::Done {
        finish_reason,
        prompt_ms: req.pre_s * 1000.0,
        predicted_ms: dec_s * 1000.0,
    });
    st.engine.set_lane_pinned(lane, false);
    if st.engine.save_priors(&st.model_dir).is_ok() {
        st.engine.reset_session_db();
    }
}

fn admit_req(
    st: &mut Glm5WorkerState,
    active: &mut [Option<ActiveGlm5Req>],
    sub: Glm5SubmittedReq,
) {
    let free_lanes: Vec<usize> = (0..active.len()).filter(|&l| active[l].is_none()).collect();
    if free_lanes.is_empty() {
        return;
    }
    let use_cache = st.prefix_cache && sub.use_cache;
    let prompt_ids = &sub.prompt_ids;

    // Pick best free lane by reusable prefix tokens (tie-break: shortest cached_tokens so empty lanes are preferred).
    let mut best_lane = free_lanes[0];
    let mut best_reuse = 0usize;
    let mut best_len = usize::MAX;
    let mut max_lcp_seen = 0usize;
    for &l in &free_lanes {
        let lm = &st.lanes[l];
        if use_cache && !lm.cached_tokens.is_empty() {
            max_lcp_seen = max_lcp_seen.max(common_prefix_len(prompt_ids, &lm.cached_tokens));
        }
        let r = if use_cache {
            reusable_tokens(
                prompt_ids,
                &lm.cached_tokens,
                &lm.checkpoints,
                prompt_ids.len() > lm.cached_tokens.len() || !lm.last_logits.is_empty(),
            )
        } else {
            0
        };
        if r > best_reuse || (r == best_reuse && lm.cached_tokens.len() < best_len) {
            best_reuse = r;
            best_lane = l;
            best_len = lm.cached_tokens.len();
        }
    }
    if use_cache {
        for p in &st.parked {
            max_lcp_seen = max_lcp_seen.max(common_prefix_len(prompt_ids, &p.tokens));
        }
    }

    let t_pre = Instant::now();
    let better_parked = if use_cache {
        best_parked(&st.parked, prompt_ids, best_reuse)
    } else {
        None
    };
    let lane = if let Some(pidx) = better_parked {
        let dst_lane = *free_lanes
            .iter()
            .min_by_key(|&&l| st.lanes[l].cached_tokens.len())
            .unwrap();
        let conv = st.parked.remove(pidx);
        park_lane(st, dst_lane);
        unpark_into_lane(st, dst_lane, conv);
        dst_lane
    } else {
        if best_reuse < st.lanes[best_lane].live_prompt_end {
            park_lane(st, best_lane);
            st.lanes[best_lane].live_resumes = 0;
        }
        best_lane
    };

    let mut reused_tokens = 0usize;
    let mut prefilled = false;
    let lcp = if use_cache {
        common_prefix_len(prompt_ids, &st.lanes[lane].cached_tokens)
    } else {
        0
    };
    let exact_ext = use_cache
        && !st.lanes[lane].cached_tokens.is_empty()
        && lcp == st.lanes[lane].cached_tokens.len()
        && (prompt_ids.len() > lcp || !st.lanes[lane].last_logits.is_empty());

    let mut logits = if exact_ext {
        reused_tokens = st.lanes[lane].cached_tokens.len();
        if prompt_ids.len() == reused_tokens {
            st.lanes[lane].last_logits.clone()
        } else {
            Vec::new()
        }
    } else if let Some(cp_idx) = best_checkpoint(prompt_ids, lcp, &st.lanes[lane].checkpoints) {
        let cp_pos = st.lanes[lane].checkpoints[cp_idx].pos;
        let cp_tokens = st.lanes[lane].checkpoints[cp_idx].tokens.clone();
        let cp_logits = if cp_pos == prompt_ids.len() {
            st.lanes[lane].checkpoints[cp_idx].logits.clone()
        } else {
            None
        };
        let cp_clone = st.lanes[lane].checkpoints[cp_idx].clone();
        if let Err(e) = st.engine.restore_checkpoint_lane(lane, &cp_clone) {
            let _ = sub.ev_tx.send(Glm5ReqEvent::Error(format!("{e}")));
            return;
        }
        let lm = &mut st.lanes[lane];
        lm.checkpoints.retain(|c| c.pos <= cp_pos);
        lm.cached_tokens = cp_tokens;
        lm.last_logits.clear();
        reused_tokens = cp_pos;
        cp_logits.unwrap_or_default()
    } else {
        if let Err(e) = st.engine.reset_lane(lane) {
            let _ = sub.ev_tx.send(Glm5ReqEvent::Error(format!("{e}")));
            return;
        }
        st.lanes[lane].clear();
        Vec::new()
    };

    if logits.is_empty() {
        if st.lanes[lane].cached_tokens.len() >= prompt_ids.len() {
            if let Err(e) = st.engine.reset_lane(lane) {
                let _ = sub.ev_tx.send(Glm5ReqEvent::Error(format!("{e}")));
                return;
            }
            st.lanes[lane].clear();
            reused_tokens = 0;
        }
        let suffix_start = st.lanes[lane].cached_tokens.len();
        let suffix = &prompt_ids[suffix_start..];
        let pchunk = st.engine.prefill_chunk;
        let keep_checkpoints = use_cache;
        // Pin an exact checkpoint at the end of system+tools (first `<|user|>` token) when >= 256 tok.
        let sys_end = prompt_ids
            .iter()
            .position(|&id| id == GLM5_TOK_USER)
            .unwrap_or(0);
        let pin_sys_cp = keep_checkpoints && sys_end >= 256 && suffix_start < sys_end && sys_end < prompt_ids.len();
        let mut chunks: Vec<&[u32]> = Vec::new();
        if pin_sys_cp {
            let split = sys_end - suffix_start;
            chunks.extend(suffix[..split].chunks(pchunk));
            chunks.extend(suffix[split..].chunks(pchunk));
        } else {
            chunks.extend(suffix.chunks(pchunk));
        }
        let total_chunks = chunks.len();
        let mut done_in_suffix = 0usize;
        let mut last_cp_pos = st.lanes[lane].cached_tokens.len();
        let any_other_active = active.iter().any(Option::is_some);
        if !any_other_active {
            st.engine.reset_pager_stats();
        }
        st.engine.begin_prefill();
        prefilled = true;
        for (ci, chunk) in chunks.into_iter().enumerate() {
            let t_c = Instant::now();
            let is_last = ci + 1 == total_chunks;
            match st.engine.forward_chunk_lane_opts(lane, chunk, is_last) {
                Ok(l) => {
                    st.lanes[lane].cached_tokens.extend_from_slice(chunk);
                    done_in_suffix += chunk.len();
                    if total_chunks > 1 {
                        let cs = t_c.elapsed().as_secs_f64();
                        eprintln!(
                            "[glm5-srv] req #{} (lane {lane}) prefill chunk {}/{} ({}/{} tok, {:.1} tok/s)",
                            sub.req_id,
                            ci + 1,
                            total_chunks,
                            done_in_suffix,
                            suffix.len(),
                            chunk.len() as f64 / cs.max(1e-6),
                        );
                    }
                    let cur_len = st.lanes[lane].cached_tokens.len();
                    let at_sys_boundary = pin_sys_cp && cur_len == sys_end;
                    if keep_checkpoints && !is_last && (at_sys_boundary || cur_len >= last_cp_pos + 1024) {
                        if let Ok(cp) = st
                            .engine
                            .capture_checkpoint_lane(lane, st.lanes[lane].cached_tokens.clone())
                        {
                            last_cp_pos = cp.pos;
                            store_checkpoint(&mut st.lanes[lane].checkpoints, cp);
                        }
                    }
                    if is_last {
                        logits = l;
                    }
                }
                Err(e) => {
                    st.engine.end_prefill();
                    st.lanes[lane].live_prompt_end = 0;
                    let _ = sub.ev_tx.send(Glm5ReqEvent::Error(format!("{e}")));
                    return;
                }
            }
        }
        st.engine.end_prefill();

        let adapt_cfg = st.adapt_cfg;
        st.prefill_tokens_since_adapt = st.prefill_tokens_since_adapt.saturating_add(suffix.len());
        let cooldown_ok = match st.last_post_prefill_adapt {
            None => true,
            Some(prev) => {
                prev.elapsed().as_secs() >= adapt_cfg.post_prefill_cooldown_secs as u64
                    && st.prefill_tokens_since_adapt >= adapt_cfg.post_prefill_interval_tokens
            }
        };
        if !any_other_active
            && cooldown_ok
            && suffix.len() >= adapt_cfg.post_prefill_min_tokens
            && adapt_cfg.enabled
            && (adapt_cfg.post_prefill_vram > 0 || adapt_cfg.post_prefill_pinned > 0)
        {
            st.last_post_prefill_adapt = Some(Instant::now());
            st.prefill_tokens_since_adapt = 0;
            if let Ok(rep) = st.engine.rebalance_from_demand(
                true,
                adapt_cfg.post_prefill_vram,
                adapt_cfg.post_prefill_nvme,
                adapt_cfg.post_prefill_pinned,
                adapt_cfg.min_demand,
                false,
            ) {
                if rep.total_swaps() > 0 {
                    eprintln!(
                        "[glm5-adapt] req #{} post-prefill bulk load: +{}->VRAM (pin={} page={} nvme={}), +{}->Pinned (page={} nvme={}) in {:.0} ms",
                        sub.req_id,
                        rep.total_vram(),
                        rep.to_vram_from_pinned,
                        rep.to_vram_from_pageable,
                        rep.to_vram_from_nvme,
                        rep.total_pinned(),
                        rep.to_pinned_from_pageable,
                        rep.to_pinned_from_nvme,
                        rep.elapsed_ms,
                    );
                }
            }
        }
        if keep_checkpoints && st.lanes[lane].cached_tokens.len() >= 16 {
            if let Ok(mut cp) = st
                .engine
                .capture_checkpoint_lane(lane, st.lanes[lane].cached_tokens.clone())
            {
                cp.logits = Some(logits.clone());
                store_checkpoint(&mut st.lanes[lane].checkpoints, cp);
            }
        }
    }

    st.lanes[lane].live_prompt_end = prompt_ids.len();
    st.lanes[lane].last_logits.clear();
    st.lanes[lane].cacheable = use_cache;
    let pre_s = t_pre.elapsed().as_secs_f64();
    let prefill_log = if prefilled {
        let pst = st.engine.pager_stats();
        let (slabs, bytes) = st.engine.prefill_nvme_reads();
        let lcp_note = if max_lcp_seen > reused_tokens {
            format!(", lcp={max_lcp_seen}")
        } else {
            String::new()
        };
        format!(
            "{lcp_note}, disk={slabs} slabs/{} MiB, skipped={:.2}%",
            bytes >> 20,
            100.0 * pst.skipped_hits as f64 / pst.total_lookups().max(1) as f64
        )
    } else {
        String::new()
    };

    if active.iter().all(Option::is_none) {
        st.engine.reset_pager_stats();
        st.engine.reset_spec_stats();
    }

    let mut rng = XorShift64::new(sub.created ^ sub.req_id);
    let first_tok = sample_logits(&logits, sub.temp, sub.top_p, &mut rng);
    let t_dec = Instant::now();
    if sub.ev_tx.send(Glm5ReqEvent::Token(first_tok)).is_err() {
        return;
    }
    let stopped_first = is_glm5_stop_token(first_tok) || sub.max_tokens <= 1;
    let req = ActiveGlm5Req {
        req_id: sub.req_id,
        prompt_len: prompt_ids.len(),
        reused_tokens,
        pre_s,
        prefill_log,
        t_dec,
        max_tokens: sub.max_tokens,
        temp: sub.temp,
        top_p: sub.top_p,
        rng,
        pending_tok: first_tok,
        completion_tokens: 1,
        ev_tx: sub.ev_tx,
    };
    if stopped_first {
        let reason = if is_glm5_stop_token(first_tok) { "stop" } else { "length" };
        st.lanes[lane].last_logits = logits;
        finish_active_req(st, lane, req, reason, 1);
    } else {
        st.engine.set_lane_pinned(lane, true);
        active[lane] = Some(req);
        let cnt = active.iter().filter(|x| x.is_some()).count();
        st.active_count.store(cnt, Ordering::Relaxed);
    }
}

fn glm5_worker_loop(mut st: Glm5WorkerState, rx: mpsc::Receiver<Glm5SubmittedReq>) {
    let n_lanes = st.engine.num_lanes();
    let mut active: Vec<Option<ActiveGlm5Req>> = (0..n_lanes).map(|_| None).collect();
    let mut queue: VecDeque<Glm5SubmittedReq> = VecDeque::new();
    let mut total_decoded_steps: usize = 0;
    let mut next_mid_adapt: usize = st.adapt_cfg.mid_decode_interval;
    let mut had_active = false;
    let mut conc_peak = 1usize;

    loop {
        let n_active = active.iter().filter(|x| x.is_some()).count();
        if n_active == 0 && queue.is_empty() {
            if had_active {
                conc_peak = 1;
                // Wait briefly before running post-decode bulk load so back-to-back requests start
                // with 0 ms delay; only rebalance when genuinely idle!
                match rx.recv_timeout(std::time::Duration::from_secs(2)) {
                    Ok(req) => {
                        queue.push_back(req);
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        had_active = false;
                        let adapt_cfg = st.adapt_cfg;
                        if adapt_cfg.enabled && (adapt_cfg.post_decode_vram > 0 || adapt_cfg.post_decode_pinned > 0) {
                            if let Ok(rep) = st.engine.rebalance_from_demand(
                                false,
                                adapt_cfg.post_decode_vram,
                                adapt_cfg.post_decode_vram,
                                adapt_cfg.post_decode_pinned,
                                adapt_cfg.min_demand,
                                false,
                            ) {
                                if rep.total_swaps() > 0 {
                                    eprintln!(
                                        "[glm5-adapt] post-decode bulk load: +{}->VRAM (pin={} page={} nvme={}), +{}->Pinned (page={} nvme={}) in {:.0} ms",
                                        rep.total_vram(),
                                        rep.to_vram_from_pinned,
                                        rep.to_vram_from_pageable,
                                        rep.to_vram_from_nvme,
                                        rep.total_pinned(),
                                        rep.to_pinned_from_pageable,
                                        rep.to_pinned_from_nvme,
                                        rep.elapsed_ms,
                                    );
                                }
                            }
                        }
                        match rx.recv() {
                            Ok(req) => queue.push_back(req),
                            Err(_) => return,
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => return,
                }
            } else {
                match rx.recv() {
                    Ok(req) => queue.push_back(req),
                    Err(_) => return,
                }
            }
        }
        while let Ok(req) = rx.try_recv() {
            queue.push_back(req);
        }

        for lost in st.engine.take_lost_lanes() {
            st.lanes[lost].clear();
        }

        while !queue.is_empty() && active.iter().any(Option::is_none) {
            let sub = queue.pop_front().unwrap();
            admit_req(&mut st, &mut active, sub);
            while let Ok(more) = rx.try_recv() {
                queue.push_back(more);
            }
        }

        let act: Vec<usize> = active
            .iter()
            .enumerate()
            .filter_map(|(i, x)| x.as_ref().map(|_| i))
            .collect();
        if act.is_empty() {
            st.active_count.store(0, Ordering::Relaxed);
            continue;
        }
        had_active = true;
        conc_peak = conc_peak.max(act.len());
        st.active_count.store(act.len(), Ordering::Relaxed);

        let mut step_emitted: Vec<(usize, smalltide_core::Result<(Vec<u32>, Vec<u32>)>)> = Vec::with_capacity(act.len());
        if act.len() == 1 {
            let l = act[0];
            let req = active[l].as_mut().unwrap();
            let draft_k = st.engine.spec_draft_k;
            let use_spec = st.engine.has_spec();
            let rem = req.max_tokens.saturating_sub(req.completion_tokens);
            let res = if use_spec && rem > 1 {
                let step_k = draft_k.min(rem.saturating_sub(1));
                let mut rng = req.rng;
                let r = st.engine.spec_decode_step_lane(
                    l,
                    req.pending_tok,
                    step_k,
                    req.temp,
                    req.top_p,
                    &mut || rng.next_f32(),
                );
                req.rng = rng;
                r
            } else {
                let tok = req.pending_tok;
                match st.engine.decode_one_lane(l, tok) {
                    Ok(logits) => {
                        let next_tok = sample_logits(&logits, req.temp, req.top_p, &mut req.rng);
                        Ok((vec![next_tok], vec![tok]))
                    }
                    Err(e) => Err(e),
                }
            };
            step_emitted.push((l, res));
        // Adaptive per-lane verify width: keep total batch rows compact so 12 MiB expert slabs
        // and the 512-slot Rescue Ring aren't thrashed at high concurrency!
        //   - 2..3 lanes: up to `batch_spec_width` (default 4)
        //   - 4..5 lanes: up to `min(batch_spec_width, 3)`
        //   - 6..8 lanes: up to `min(batch_spec_width, 2)` (keeps `total_rows <= 16` -> 8-warp FP8 WMMA + minimal rescues!)
        } else if st.batch_decode
            && st.batch_spec
            && st.engine.has_dflash2()
            && act.len() <= {
                static MAX_SPEC_LANES: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                *MAX_SPEC_LANES.get_or_init(|| {
                    std::env::var("SMALLTIDE_BATCH_SPEC_MAX_LANES")
                        .ok()
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .unwrap_or(5usize)
                })
            }
        {
            let conc_cap = if act.len() >= 6 {
                2
            } else if act.len() >= 4 {
                3
            } else {
                st.batch_spec_width
            };
            let per_lane_cap = (MAX_BATCH_VERIFY_ROWS / act.len())
                .min(st.batch_spec_width)
                .min(conc_cap)
                .max(2);
            let mut reqs = Vec::with_capacity(act.len());
            let mut step_rngs: Vec<XorShift64> = Vec::with_capacity(act.len());
            for &l in &act {
                let r = active[l].as_ref().unwrap();
                let rem = r.max_tokens.saturating_sub(r.completion_tokens);
                let dk = (per_lane_cap - 1).min(st.engine.spec_draft_k).min(rem.saturating_sub(1));
                reqs.push(Glm5BatchSpecReq {
                    lane: l,
                    first_tok: r.pending_tok,
                    draft_k: dk,
                    temp: r.temp,
                    top_p: r.top_p,
                });
                step_rngs.push(r.rng);
            }
            let batch_res = {
                let mut closures: Vec<_> = step_rngs
                    .iter_mut()
                    .map(|rng| move || rng.next_f32())
                    .collect();
                let mut rng_refs: Vec<&mut dyn FnMut() -> f32> = closures
                    .iter_mut()
                    .map(|f| f as &mut dyn FnMut() -> f32)
                    .collect();
                st.engine.spec_decode_step_batch(&reqs, &mut rng_refs)
            };
            for (idx, &l) in act.iter().enumerate() {
                if let Some(r) = active[l].as_mut() {
                    r.rng = step_rngs[idx];
                }
            }
            match batch_res {
                Ok(vec_res) => {
                    for (&l, pair) in act.iter().zip(vec_res) {
                        step_emitted.push((l, Ok(pair)));
                    }
                }
                Err(e) => {
                    let msg = format!("{e}");
                    for &l in &act {
                        step_emitted.push((l, Err(smalltide_core::SmallTideError::InvalidModel(msg.clone()))));
                    }
                }
            }
        } else if st.batch_decode {
            let mut dreqs = Vec::with_capacity(act.len());
            let mut step_rngs: Vec<XorShift64> = Vec::with_capacity(act.len());
            for &l in &act {
                let r = active[l].as_ref().unwrap();
                dreqs.push(Glm5BatchDecodeReq {
                    lane: l,
                    tok: r.pending_tok,
                    temp: r.temp,
                    top_p: r.top_p,
                });
                step_rngs.push(r.rng);
            }
            let batch_res = {
                let mut closures: Vec<_> = step_rngs
                    .iter_mut()
                    .map(|rng| move || rng.next_f32())
                    .collect();
                let mut rng_refs: Vec<&mut dyn FnMut() -> f32> = closures
                    .iter_mut()
                    .map(|f| f as &mut dyn FnMut() -> f32)
                    .collect();
                st.engine.decode_batch(&dreqs, &mut rng_refs)
            };
            for (idx, &l) in act.iter().enumerate() {
                if let Some(r) = active[l].as_mut() {
                    r.rng = step_rngs[idx];
                }
            }
            match batch_res {
                Ok(toks) => {
                    for ((&l, &dreq), next_tok) in act.iter().zip(&dreqs).zip(toks) {
                        step_emitted.push((l, Ok((vec![next_tok], vec![dreq.tok]))));
                    }
                }
                Err(e) => {
                    let msg = format!("{e}");
                    for &l in &act {
                        step_emitted.push((l, Err(smalltide_core::SmallTideError::InvalidModel(msg.clone()))));
                    }
                }
            }
        } else {
            for &l in &act {
                let req = active[l].as_mut().unwrap();
                let tok = req.pending_tok;
                let res = match st.engine.decode_one_lane(l, tok) {
                    Ok(logits) => {
                        let next_tok = sample_logits(&logits, req.temp, req.top_p, &mut req.rng);
                        Ok((vec![next_tok], vec![tok]))
                    }
                    Err(e) => Err(e),
                };
                step_emitted.push((l, res));
            }
        }

        for (l, res) in step_emitted {
            let mut done_reason: Option<&'static str> = None;
            match res {
                Ok((emitted, committed)) => {
                    st.lanes[l].cached_tokens.extend_from_slice(&committed);
                    st.lanes[l].last_logits.clear();
                    let req = active[l].as_mut().unwrap();
                    for &t in &emitted {
                        if req.completion_tokens >= req.max_tokens {
                            done_reason = Some("length");
                            break;
                        }
                        req.completion_tokens += 1;
                        if req.ev_tx.send(Glm5ReqEvent::Token(t)).is_err() {
                            done_reason = Some("abort");
                            break;
                        }
                        req.pending_tok = t;
                        if is_glm5_stop_token(t) {
                            done_reason = Some("stop");
                            break;
                        }
                        if req.completion_tokens >= req.max_tokens {
                            done_reason = Some("length");
                            break;
                        }
                    }
                    if done_reason.is_none() && st.engine.lane_pos(l) + 2 >= st.engine.max_ctx {
                        done_reason = Some("length");
                    }
                }
                Err(_) => {
                    done_reason = Some("length");
                }
            }
            if let Some(reason) = done_reason {
                let req = active[l].take().unwrap();
                finish_active_req(&mut st, l, req, reason, conc_peak);
                let cnt = active.iter().filter(|x| x.is_some()).count();
                st.active_count.store(cnt, Ordering::Relaxed);
            }
        }

        total_decoded_steps += 1;
        let adapt_cfg = st.adapt_cfg;
        if adapt_cfg.enabled
            && adapt_cfg.mid_decode_interval > 0
            && total_decoded_steps >= next_mid_adapt
            && (adapt_cfg.mid_decode_vram > 0 || adapt_cfg.mid_decode_pinned > 0)
        {
            next_mid_adapt = total_decoded_steps + adapt_cfg.mid_decode_interval;
            if let Ok(rep) = st.engine.rebalance_from_demand(
                false,
                adapt_cfg.mid_decode_vram,
                adapt_cfg.mid_decode_vram,
                adapt_cfg.mid_decode_pinned,
                adapt_cfg.min_demand,
                adapt_cfg.mid_decode_disk_only,
            ) {
                if rep.total_swaps() > 0 {
                    eprintln!(
                        "[glm5-adapt] mid-decode@step{total_decoded_steps} bulk load ({}): +{}->VRAM (pin={} page={} nvme={}), +{}->Pinned (page={} nvme={}) in {:.0} ms",
                        if adapt_cfg.mid_decode_disk_only { "disk-only" } else { "all-tiers" },
                        rep.total_vram(),
                        rep.to_vram_from_pinned,
                        rep.to_vram_from_pageable,
                        rep.to_vram_from_nvme,
                        rep.total_pinned(),
                        rep.to_pinned_from_pageable,
                        rep.to_pinned_from_nvme,
                        rep.elapsed_ms,
                    );
                }
            }
        }
    }
}

fn handle_http_conn(
    mut stream: TcpStream,
    handle: Arc<ServerHandle>,
    tok: Arc<BpeTokenizer>,
) {
    let mut reader = BufReader::new(match stream.try_clone() {
        Ok(s) => s,
        Err(_) => return,
    });
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let parts: Vec<&str> = req_line.split_whitespace().collect();
    if parts.len() < 2 {
        return;
    }
    let (method, path) = (parts[0], parts[1]);

    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                content_len = v.trim().parse().unwrap_or(0);
            }
        }
    }

    if method == "OPTIONS" {
        let _ = stream.write_all(
            b"HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n",
        );
        return;
    }
    if method == "GET" && (path == "/chat" || path == "/") {
        write_http_html(&mut stream, crate::expert_map::CHAT_PAGE);
        return;
    }
    if path == "/health" {
        write_http_json(
            &mut stream,
            "200 OK",
            &json!({
                "status": "ok",
                "model": GLM5_SERVED_MODEL_NAME,
                "lanes": handle.n_lanes,
                "active": handle.active_count.load(Ordering::Relaxed)
            }),
        );
        return;
    }
    if path == "/v1/models" {
        write_http_json(
            &mut stream,
            "200 OK",
            &json!({
                "object": "list",
                "data": [{"id": GLM5_SERVED_MODEL_NAME, "object": "model", "owned_by": "smalltide"}]
            }),
        );
        return;
    }
    if method != "POST" || !path.starts_with("/v1/chat/completions") {
        write_http_json(&mut stream, "404 Not Found", &json!({"error": {"message": "not found"}}));
        return;
    }

    let mut body_bytes = vec![0u8; content_len];
    if content_len > 0 && reader.read_exact(&mut body_bytes).is_err() {
        return;
    }
    let req: Value = match serde_json::from_slice(&body_bytes) {
        Ok(v) => v,
        Err(e) => {
            write_http_json(&mut stream, "400 Bad Request", &json!({"error": {"message": format!("invalid json: {e}")}}));
            return;
        }
    };

    let messages = req.get("messages").and_then(Value::as_array).cloned().unwrap_or_default();
    let tools = req.get("tools").and_then(Value::as_array).cloned();
    let stream_sse = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let default_max_tokens = env_usize("SMALLTIDE_MAX_TOKENS", 48 * 1024).max(1);
    let max_tokens = req
        .get("max_completion_tokens")
        .or_else(|| req.get("max_tokens"))
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .filter(|&v| v > 0)
        .unwrap_or(default_max_tokens);
    let temp = req.get("temperature").and_then(Value::as_f64).unwrap_or(0.6) as f32;
    let top_p = req.get("top_p").and_then(Value::as_f64).unwrap_or(0.95) as f32;
    let effort_owned: Option<String> = match req.get("reasoning_effort") {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Number(n)) if n.as_f64().unwrap_or(1.0) <= 0.0 => Some("low".to_string()),
        _ => None,
    };
    let use_cache = req.get("cache_prompt").and_then(Value::as_bool).unwrap_or(true);
    let default_clear_thinking = env_bool("SMALLTIDE_GLM5_CLEAR_THINKING", false);
    let clear_thinking = req
        .get("chat_template_kwargs")
        .and_then(|v| v.get("clear_thinking"))
        .and_then(Value::as_bool)
        .or_else(|| req.get("clear_thinking").and_then(Value::as_bool))
        .unwrap_or(default_clear_thinking);

    let prompt_str = render_glm5_chat(
        &messages,
        tools.as_deref(),
        effort_owned.as_deref(),
        clear_thinking,
        true,
    );
    let prompt_ids = tok.encode(&prompt_str);
    let prompt_len = prompt_ids.len();
    let created = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    let req_id = handle.req_counter.fetch_add(1, Ordering::Relaxed) + 1;
    let cmpl_id = format!("chatcmpl-glm5-{req_id}");

    let (ev_tx, ev_rx) = mpsc::channel::<Glm5ReqEvent>();
    let sub = Glm5SubmittedReq {
        req_id,
        created,
        prompt_ids,
        max_tokens,
        temp,
        top_p,
        use_cache,
        ev_tx,
    };
    if handle.tx.send(sub).is_err() {
        write_http_json(&mut stream, "503 Service Unavailable", &json!({"error": {"message": "engine worker stopped"}}));
        return;
    }

    let mut sse_started = false;
    let mut parser = Glm5AnswerParser::new(true);
    let mut full_reasoning = String::new();
    let mut full_content = String::new();
    let mut full_tools: Vec<ParsedToolCall> = Vec::new();
    let mut completion_tokens = 0usize;
    let mut finish_reason = "length";
    let mut prompt_ms = 0.0f64;
    let mut predicted_ms = 0.0f64;

    while let Ok(ev) = ev_rx.recv() {
        match ev {
            Glm5ReqEvent::Error(msg) => {
                if !sse_started {
                    write_http_json(&mut stream, "500 Internal Server Error", &json!({"error": {"message": msg}}));
                }
                return;
            }
            Glm5ReqEvent::Token(tok_id) => {
                if stream_sse && !sse_started {
                    let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
                    if stream.write_all(hdr.as_bytes()).is_err() {
                        return;
                    }
                    sse_started = true;
                }
                completion_tokens += 1;
                for d in parser.push_token(tok_id, &tok) {
                    match d {
                        Glm5Delta::Reasoning(s) => {
                            full_reasoning.push_str(&s);
                            if stream_sse {
                                let chunk = json!({
                                    "id": cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": GLM5_SERVED_MODEL_NAME,
                                    "choices": [{"index": 0, "delta": {"reasoning_content": s}, "finish_reason": null}]
                                });
                                if write!(stream, "data: {chunk}\n\n").is_err() || stream.flush().is_err() {
                                    return;
                                }
                            }
                        }
                        Glm5Delta::Content(s) => {
                            full_content.push_str(&s);
                            if stream_sse {
                                let chunk = json!({
                                    "id": cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": GLM5_SERVED_MODEL_NAME,
                                    "choices": [{"index": 0, "delta": {"content": s}, "finish_reason": null}]
                                });
                                if write!(stream, "data: {chunk}\n\n").is_err() || stream.flush().is_err() {
                                    return;
                                }
                            }
                        }
                        Glm5Delta::ToolCall(tc) => {
                            let idx = full_tools.len();
                            if stream_sse {
                                let chunk = json!({
                                    "id": cmpl_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": GLM5_SERVED_MODEL_NAME,
                                    "choices": [{"index": 0, "delta": {"tool_calls": [tool_call_to_openai_json(&tc, idx)]}, "finish_reason": null}]
                                });
                                if write!(stream, "data: {chunk}\n\n").is_err() || stream.flush().is_err() {
                                    return;
                                }
                            }
                            full_tools.push(tc);
                        }
                    }
                }
            }
            Glm5ReqEvent::Done { finish_reason: fr, prompt_ms: pm, predicted_ms: dm } => {
                finish_reason = if fr == "stop" && !full_tools.is_empty() {
                    "tool_calls"
                } else {
                    fr
                };
                prompt_ms = pm;
                predicted_ms = dm;
                break;
            }
        }
    }

    for d in parser.finish() {
        match d {
            Glm5Delta::Reasoning(s) => {
                full_reasoning.push_str(&s);
                if stream_sse && sse_started {
                    let chunk = json!({
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": GLM5_SERVED_MODEL_NAME,
                        "choices": [{"index": 0, "delta": {"reasoning_content": s}, "finish_reason": null}]
                    });
                    let _ = write!(stream, "data: {chunk}\n\n");
                    let _ = stream.flush();
                }
            }
            Glm5Delta::Content(s) => {
                full_content.push_str(&s);
                if stream_sse && sse_started {
                    let chunk = json!({
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": GLM5_SERVED_MODEL_NAME,
                        "choices": [{"index": 0, "delta": {"content": s}, "finish_reason": null}]
                    });
                    let _ = write!(stream, "data: {chunk}\n\n");
                    let _ = stream.flush();
                }
            }
            Glm5Delta::ToolCall(tc) => {
                let idx = full_tools.len();
                if stream_sse && sse_started {
                    let chunk = json!({
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": GLM5_SERVED_MODEL_NAME,
                        "choices": [{"index": 0, "delta": {"tool_calls": [tool_call_to_openai_json(&tc, idx)]}, "finish_reason": null}]
                    });
                    let _ = write!(stream, "data: {chunk}\n\n");
                    let _ = stream.flush();
                }
                full_tools.push(tc);
            }
        }
    }

    if stream_sse {
        if !sse_started {
            let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n";
            let _ = stream.write_all(hdr.as_bytes());
        }
        let done_chunk = json!({
            "id": cmpl_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": GLM5_SERVED_MODEL_NAME,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_len + completion_tokens
            },
            "timings": {
                "prompt_ms": prompt_ms,
                "predicted_ms": predicted_ms
            }
        });
        let _ = write!(stream, "data: {done_chunk}\n\ndata: [DONE]\n\n");
        let _ = stream.flush();
    } else {
        let mut msg = json!({
            "role": "assistant",
            "content": if full_content.is_empty() && !full_tools.is_empty() { Value::Null } else { Value::String(full_content) }
        });
        if !full_reasoning.is_empty() {
            msg["reasoning_content"] = Value::String(full_reasoning);
        }
        if !full_tools.is_empty() {
            msg["tool_calls"] = Value::Array(
                full_tools
                    .iter()
                    .enumerate()
                    .map(|(i, tc)| tool_call_to_openai_json(tc, i))
                    .collect(),
            );
        }
        let body = json!({
            "id": cmpl_id,
            "object": "chat.completion",
            "created": created,
            "model": GLM5_SERVED_MODEL_NAME,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_len,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_len + completion_tokens
            },
            "timings": {
                "prompt_ms": prompt_ms,
                "predicted_ms": predicted_ms
            }
        });
        write_http_json(&mut stream, "200 OK", &body);
    }
}
