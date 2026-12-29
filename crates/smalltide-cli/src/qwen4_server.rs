//! CLI runner, benchmark harness, and OpenAI-compatible HTTP server for Qwen4-35B-A3B
//! (`RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`), supporting both
//! CUDA (`sm_120`) and ROCm HIP (`gfx1201`) backends via `ComputeBackend`!

use crate::chat_format::StopMatcher;
use crate::gpu::GpuBackend;
use crate::image::{load_url as load_image_url, prepare_qwen4, Prepared as PreparedImage};
use crate::lane_prefix_cache::{
    best_checkpoint_in, common_prefix_len, select_idle_lane, KvSnapshotLike, LanePrefixState,
    ParkedConv, ParkedConvPool, PrefixCheckpointLike,
};
use crate::qwen4_chat::{
    encode_qwen4_chat, encode_qwen4_chat_full, load_qwen4_tokenizer, Qwen4ChatMessage,
    Qwen4ContentPart, Qwen4EncodeOptions, Qwen4ParseEvent, Qwen4ResponseParser, Qwen4ToolCall,
    QWEN4_IMAGE_PAD,
};
use smalltide_core::ComputeBackend;
use smalltide_io::tokenizer::Utf8Stream;
use smalltide_model_qwen4::{
    argmax_logits, pack_qwen4_model, sample_from_logits, sample_from_logits_penalized,
    BatchDecodeReq, DensePrecision, PhaseTempConfig, Qwen4Engine, Qwen4EngineConfig,
    Qwen4ImageSpan, Qwen4KvSnapshot, Qwen4PrefixCheckpoint, Qwen4RescueMode, Qwen4TidePagerConfig,
    Qwen4VisionTower, QWEN4_DFLASH_BLOCK,
};
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

impl PrefixCheckpointLike for Qwen4PrefixCheckpoint {
    fn pos(&self) -> usize {
        self.pos
    }
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    fn has_logits(&self) -> bool {
        self.logits.is_some()
    }
    fn host_bytes(&self) -> usize {
        Qwen4PrefixCheckpoint::host_bytes(self)
    }
}

impl KvSnapshotLike for Qwen4KvSnapshot {
    fn host_bytes(&self) -> usize {
        Qwen4KvSnapshot::host_bytes(self)
    }
}

pub fn is_qwen4_model_dir(dir: &Path) -> bool {
    let p = dir.join("config.json");
    let Ok(raw) = std::fs::read_to_string(p) else {
        return false;
    };
    raw.contains("\"qwen4_moe\"") || raw.contains("\"qwen4_moe_text\"")
}

/// Detects sticky lost GPU context errors (HIP `719`/`700`/`999`, CUDA `719`/`700`), where
/// every subsequent kernel launch, copy, and free on the context will fail until process restart.
/// Exits cleanly with code 2 (matching Inkling-2's `server.rs`) instead of staying wedged forever.
fn is_gpu_context_lost(msg: &str) -> bool {
    [
        "hipError_t=719",
        "hipError_t=700",
        "hipError_t=999",
        "CUDA_ERROR_LAUNCH_FAILED",
        "CUDA_ERROR_ILLEGAL_ADDRESS",
        "CUresult=719",
        "CUresult=700",
    ]
    .iter()
    .any(|c| msg.contains(c))
}

/// Seconds since the server started, appended to request, finish and error lines (`up=...s`)
/// so a report shows how far apart a rebalance, a request and a failure were (#18).
static SERVER_T0: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

fn uptime_s() -> f64 {
    SERVER_T0.get_or_init(Instant::now).elapsed().as_secs_f64()
}

fn exit_if_gpu_context_lost(msg: &str) {
    if is_gpu_context_lost(msg) {
        eprintln!(
            "[qwen4-server] [fatal] GPU context is lost ({msg}); exiting so the server does not remain wedged up={:.1}s",
            uptime_s()
        );
        // Brief grace window so any in-flight SSE/HTTP error frame can flush to the client.
        std::thread::sleep(std::time::Duration::from_millis(50));
        std::process::exit(2);
    }
}

pub fn run_qwen4_pack(model_dir: &Path, force: bool) {
    match pack_qwen4_model(model_dir, force) {
        Ok(stats) => {
            println!(
                "Packed Qwen4-35B-A3B in {:.2}s:\n  experts .stide: {} experts x {} B = {:.2} GiB\n  ple_ngram.bin:  {} rows = {:.2} GiB",
                stats.elapsed_secs,
                stats.experts_packed,
                stats.slab_bytes,
                stats.stide_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                stats.ple_rows,
                stats.ple_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        Err(e) => {
            eprintln!("error: pack-qwen4 failed: {e}");
            std::process::exit(1);
        }
    }
}

fn build_qwen4_config_from_args(args: &[String]) -> (Qwen4EngineConfig, String, usize, f32, bool) {
    let mut model_dir = std::env::var("SMALLTIDE_MODEL_DIR")
        .unwrap_or_else(|_| r"D:\models\Qwen4-35B-A3B-NVFP4".to_string());
    let mut dflash2_dir = std::env::var("SMALLTIDE_DFLASH2_DIR").ok().filter(|s| !s.is_empty());
    let mut drafter_mode = std::env::var("SMALLTIDE_DRAFTER")
        .unwrap_or_else(|_| "auto".to_string())
        .trim()
        .to_ascii_lowercase();
    let mut mtp_k: usize = std::env::var("SMALLTIDE_MTP_K")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let mut mtp_conf: f32 = std::env::var("SMALLTIDE_MTP_CONF")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.35);
    let mut max_seq: usize = std::env::var("SMALLTIDE_MAX_SEQ")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32_768);
    let mut kv_pool_tokens: usize = std::env::var("SMALLTIDE_KV_POOL_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let mut kv_initial_tokens: usize = std::env::var("SMALLTIDE_KV_INITIAL_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32_768);
    let mut lanes: usize = std::env::var("SMALLTIDE_LANES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let mut vram_budget_mb: usize = std::env::var("SMALLTIDE_EXPERT_VRAM_MB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let mut ram_budget_mb: usize = std::env::var("SMALLTIDE_EXPERT_RAM_MB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let mut ple_ram_mb: usize = std::env::var("SMALLTIDE_PLE_RAM_MB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(64);
    let mut prefill_chunk: usize = std::env::var("SMALLTIDE_PREFILL_CHUNK")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let mut dense_prec = match std::env::var("SMALLTIDE_QWEN4_DENSE")
        .unwrap_or_else(|_| "fp8".to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "bf16" => DensePrecision::Bf16,
        _ => DensePrecision::Fp8,
    };
    let mut lm_head_prec = match std::env::var("SMALLTIDE_QWEN4_LM_HEAD")
        .unwrap_or_else(|_| "fp8".to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "bf16" => DensePrecision::Bf16,
        _ => DensePrecision::Fp8,
    };
    let mut prompt = "Write a concise Rust function that computes the Fibonacci sequence iteratively.".to_string();
    let mut max_tokens: usize = 256;
    let mut temperature: f32 = 0.0;
    let mut thinking = true;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" if i + 1 < args.len() => {
                model_dir = args[i + 1].clone();
                i += 2;
            }
            "--dflash2" if i + 1 < args.len() => {
                let v = args[i + 1].clone();
                dflash2_dir = if v == "none" || v == "off" { None } else { Some(v) };
                i += 2;
            }
            "--drafter" if i + 1 < args.len() => {
                let v = args[i + 1].clone();
                let vl = v.trim().to_ascii_lowercase();
                if matches!(vl.as_str(), "auto" | "dflash2" | "mtp" | "none" | "off") {
                    drafter_mode = vl;
                } else {
                    dflash2_dir = Some(v);
                    drafter_mode = "dflash2".to_string();
                }
                i += 2;
            }
            "--mtp-k" if i + 1 < args.len() => {
                mtp_k = args[i + 1].parse().unwrap_or(mtp_k);
                i += 2;
            }
            "--mtp-conf" if i + 1 < args.len() => {
                mtp_conf = args[i + 1].parse().unwrap_or(mtp_conf);
                i += 2;
            }
            "--max-seq" if i + 1 < args.len() => {
                max_seq = args[i + 1].parse().unwrap_or(max_seq);
                i += 2;
            }
            "--kv-pool-tokens" if i + 1 < args.len() => {
                kv_pool_tokens = args[i + 1].parse().unwrap_or(kv_pool_tokens);
                i += 2;
            }
            "--kv-initial-tokens" if i + 1 < args.len() => {
                kv_initial_tokens = args[i + 1].parse().unwrap_or(kv_initial_tokens);
                i += 2;
            }
            "--lanes" if i + 1 < args.len() => {
                lanes = args[i + 1].parse().unwrap_or(lanes);
                i += 2;
            }
            "--vram-mb" if i + 1 < args.len() => {
                vram_budget_mb = args[i + 1].parse().unwrap_or(vram_budget_mb);
                i += 2;
            }
            "--ram-mb" if i + 1 < args.len() => {
                ram_budget_mb = args[i + 1].parse().unwrap_or(ram_budget_mb);
                i += 2;
            }
            "--ple-ram-mb" if i + 1 < args.len() => {
                ple_ram_mb = args[i + 1].parse().unwrap_or(ple_ram_mb);
                i += 2;
            }
            "--prefill-chunk" if i + 1 < args.len() => {
                prefill_chunk = args[i + 1].parse().unwrap_or(prefill_chunk);
                i += 2;
            }
            "--dense" if i + 1 < args.len() => {
                dense_prec = if args[i + 1].eq_ignore_ascii_case("bf16") {
                    DensePrecision::Bf16
                } else {
                    DensePrecision::Fp8
                };
                i += 2;
            }
            "--lm-head" if i + 1 < args.len() => {
                lm_head_prec = if args[i + 1].eq_ignore_ascii_case("bf16") {
                    DensePrecision::Bf16
                } else {
                    DensePrecision::Fp8
                };
                i += 2;
            }
            "-p" | "--prompt" if i + 1 < args.len() => {
                prompt = args[i + 1].clone();
                i += 2;
            }
            "-n" | "--max-tokens" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().unwrap_or(max_tokens);
                i += 2;
            }
            "--temp" | "--temperature" if i + 1 < args.len() => {
                temperature = args[i + 1].parse().unwrap_or(temperature);
                i += 2;
            }
            "--no-think" => {
                thinking = false;
                i += 1;
            }
            other if !other.starts_with('-') && i == 0 => {
                model_dir = other.to_string();
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    let mut cfg = Qwen4EngineConfig::new(PathBuf::from(model_dir));
    let dflash_path = dflash2_dir.map(PathBuf::from);
    match drafter_mode.as_str() {
        "mtp" => {
            cfg.dflash2_dir = None;
            cfg.enable_mtp = true;
        }
        "dflash2" => {
            cfg.dflash2_dir = dflash_path;
            cfg.enable_mtp = false;
        }
        "none" | "off" => {
            cfg.dflash2_dir = None;
            cfg.enable_mtp = false;
        }
        _ => {
            if dflash_path.as_ref().is_some_and(|p| p.exists()) {
                cfg.dflash2_dir = dflash_path;
                cfg.enable_mtp = false;
            } else {
                cfg.dflash2_dir = None;
                cfg.enable_mtp = true;
            }
        }
    }
    cfg.mtp_k = mtp_k.clamp(1, 7);
    cfg.mtp_conf = if mtp_conf.is_finite() { mtp_conf.clamp(0.0, 0.999) } else { 0.0 };
    if kv_pool_tokens > 0 && kv_pool_tokens < max_seq {
        eprintln!(
            "error: SMALLTIDE_KV_POOL_TOKENS ({kv_pool_tokens}) must be >= SMALLTIDE_MAX_SEQ ({max_seq}) (or 0/unset to match SMALLTIDE_MAX_SEQ)"
        );
        std::process::exit(2);
    }
    cfg.max_seq = max_seq;
    cfg.kv_pool_tokens = kv_pool_tokens;
    cfg.kv_initial_tokens = kv_initial_tokens;
    cfg.lanes = lanes.max(1);
    cfg.prefill_chunk = prefill_chunk;
    cfg.dense_precision = dense_prec;
    cfg.lm_head_precision = lm_head_prec;
    cfg.ple_ram_cache_mb = ple_ram_mb;
    let rescue_mode = match std::env::var("SMALLTIDE_RESCUE_MODE")
        .unwrap_or_else(|_| "threshold".to_string())
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "exact" => Qwen4RescueMode::Exact,
        "disabled" | "off" | "none" => Qwen4RescueMode::Disabled,
        _ => Qwen4RescueMode::Threshold,
    };
    let rescue_threshold: f32 = std::env::var("SMALLTIDE_RESCUE_THRESHOLD")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.10);
    let rescue_must_threshold: f32 = std::env::var("SMALLTIDE_RESCUE_MUST_THRESHOLD")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.25);
    let rescue_budget: usize = std::env::var("SMALLTIDE_RESCUE_BUDGET")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(160);
    let priors_update = std::env::var("SMALLTIDE_PRIORS_UPDATE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(false);
    cfg.pager = Qwen4TidePagerConfig {
        vram_budget_mb,
        ram_budget_mb,
        rescue_ring_slots: 48,
        vram_headroom_mb: 1024,
        rescue_mode,
        rescue_threshold,
        rescue_must_threshold,
        rescue_budget,
        priors_update,
    };
    (cfg, prompt, max_tokens, temperature, thinking)
}

/// Runs a single prompt generation + full speed/residency/DFlash2 benchmark.
pub fn run_qwen4_generate(args: &[String]) {
    let (ecfg, prompt, max_tokens, temperature, thinking) = build_qwen4_config_from_args(args);
    let tok = match load_qwen4_tokenizer(&ecfg.model_dir) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: load Qwen4 tokenizer: {e}");
            std::process::exit(1);
        }
    };

    let backend = Arc::new(GpuBackend::new_auto().unwrap_or_else(|e| {
        eprintln!("error: init GPU backend: {e}");
        std::process::exit(1);
    }));
    let bench_suite = args.iter().any(|a| a == "--bench-suite");
    let bench_prefill: Option<usize> = args
        .windows(2)
        .find(|w| w[0] == "--bench-prefill")
        .and_then(|w| w[1].parse().ok());
    let kl_dump: Option<String> = args
        .windows(2)
        .find(|w| w[0] == "--kl-dump")
        .map(|w| w[1].clone());
    let kl_eval: Option<String> = args
        .windows(2)
        .find(|w| w[0] == "--kl-eval")
        .map(|w| w[1].clone());
    let kl_corpus: Option<String> = args
        .windows(2)
        .find(|w| w[0] == "--kl-corpus")
        .map(|w| w[1].clone());
    run_qwen4_generate_with(
        backend,
        ecfg,
        &tok,
        &prompt,
        max_tokens,
        temperature,
        thinking,
        bench_suite,
        bench_prefill,
        kl_dump.as_deref(),
        kl_eval.as_deref(),
        kl_corpus.as_deref(),
    );
}

/// Parses `SMALLTIDE_PERF_STATS`: returns `(host_stats_enabled, kernel_timing_enabled)`.
/// `SMALLTIDE_PERF_STATS=host` enables host counters only (no GPU event-timer overhead);
/// any other truthy value enables both host counters and per-kernel GPU timing.
fn parse_perf_stats_env() -> (bool, bool) {
    match std::env::var("SMALLTIDE_PERF_STATS") {
        Ok(v) => {
            let s = v.trim().to_ascii_lowercase();
            if s.is_empty() || matches!(s.as_str(), "0" | "false" | "off" | "no") {
                (false, false)
            } else if s == "host" {
                (true, false)
            } else {
                (true, true)
            }
        }
        Err(_) => (false, false),
    }
}

/// Prints per-kernel GPU times collected since the last drain, bucketed by subsystem.
fn print_qwen4_kernel_buckets<B: ComputeBackend>(backend: &B) {
    let times = backend.take_kernel_times();
    let _ = backend.set_kernel_timing(false);
    if times.is_empty() {
        eprintln!("[perf-kernels] (none collected - backend without kernel timer?)");
        return;
    }
    let total: f64 = times.iter().map(|t| t.2).sum();
    let bucket_of = |name: &str| -> &'static str {
        let n = name.to_ascii_lowercase();
        if n.contains("gdn") {
            "GDN"
        } else if n.contains("qsa") {
            "QSA"
        } else if n.contains("moe") {
            "MoE"
        } else if n.contains("router") || n.contains("route") {
            "Router"
        } else if n.contains("dflash") || n.contains("dspark") || n.contains("topk16") {
            "Drafter"
        } else if n.contains("argmax") || n.contains("logits") {
            "Argmax/Logits"
        } else if n.contains("ple") {
            "PLE"
        } else if n.contains("hc") || n.contains("hyper") {
            "HC"
        } else {
            "other"
        }
    };
    let mut buckets: Vec<(&'static str, f64)> = Vec::new();
    for (name, _, ms) in &times {
        let b = bucket_of(name);
        match buckets.iter_mut().find(|(k, _)| *k == b) {
            Some(e) => e.1 += ms,
            None => buckets.push((b, *ms)),
        }
    }
    buckets.sort_by(|a, b| b.1.total_cmp(&a.1));
    eprintln!("[perf-kernels] total GPU kernel time {:.1} ms:", total);
    for (b, ms) in &buckets {
        eprintln!(
            "[perf-kernels]   {:<14} {:>8.1} ms ({:4.1}%)",
            b,
            ms,
            100.0 * ms / total.max(1e-9)
        );
    }
    eprintln!("[perf-kernels] top kernels:");
    for (name, count, ms) in times.iter().take(20) {
        eprintln!(
            "[perf-kernels]   {:>10.1} ms x{:<7} {}",
            ms, count, name
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn run_qwen4_generate_with<B: ComputeBackend>(
    backend: Arc<B>,
    ecfg: Qwen4EngineConfig,
    tok: &smalltide_io::tokenizer::BpeTokenizer,
    prompt: &str,
    max_tokens: usize,
    temperature: f32,
    thinking: bool,
    bench_suite: bool,
    bench_prefill: Option<usize>,
    kl_dump: Option<&str>,
    kl_eval: Option<&str>,
    kl_corpus: Option<&str>,
) {
    let info = backend.device_info().unwrap();
    eprintln!(
        "[qwen4] Backend: {} ({}, {:.2} GiB total, {:.2} GiB free)",
        info.backend_name,
        info.device_name,
        info.total_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        info.free_vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );
    let mut engine = match Qwen4Engine::load(backend, ecfg) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("error: load Qwen4Engine: {e}");
            std::process::exit(1);
        }
    };

    let msgs = vec![Qwen4ChatMessage::simple("user", prompt)];
    let prompt_ids = encode_qwen4_chat(tok, &msgs, thinking, None);
    eprintln!("[qwen4] Prompt: {} tokens", prompt_ids.len());

    if kl_dump.is_some() || kl_eval.is_some() {
        run_qwen4_kl_eval(&mut engine, tok, kl_dump, kl_eval, kl_corpus);
        return;
    }

    if let Some(target_len) = bench_prefill {
        let mut long_ids = Vec::with_capacity(target_len);
        while long_ids.len() < target_len {
            let take = (target_len - long_ids.len()).min(prompt_ids.len());
            long_ids.extend_from_slice(&prompt_ids[..take]);
        }
        let (_, pf_perf) = parse_perf_stats_env();
        if pf_perf {
            let _ = engine.backend.set_kernel_timing(true);
            let _ = engine.backend.take_kernel_times();
        }
        for pass in ["cold", "warm"] {
            engine.reset().expect("reset pf");
            if let Some(ref p) = engine.ple {
                let _ = p.take_io_ms();
            }
            let t0 = Instant::now();
            let _ = engine.prefill(&long_ids).expect("prefill bench");
            let sec = t0.elapsed().as_secs_f64();
            let ple_ms = engine.ple.as_ref().map(|p| p.take_io_ms()).unwrap_or(0.0);
            eprintln!(
                "[bench-prefill] {} ({} tok, chunk={}): {:.1} ms = {:.1} tok/s (ple_io={:.1}ms)",
                pass,
                long_ids.len(),
                engine.prefill_chunk,
                sec * 1000.0,
                long_ids.len() as f64 / sec.max(1e-6),
                ple_ms,
            );
            if pf_perf && pass == "warm" {
                eprintln!("[perf-kernels] prefill window (cold+warm passes):");
                print_qwen4_kernel_buckets(&*engine.backend);
            }
        }
        return;
    }

    if bench_suite {
        use smalltide_model_qwen4::forward::DFlashTapMode;
        let run_len = max_tokens.min(128);
        // 1. Baseline greedy without DFlash2 (records exact reference token sequence + warm PLE pass!)
        let saved_df = engine.dflash2.take();
        engine.reset().expect("reset base");
        if let Some(ref p) = engine.ple {
            let _ = p.take_io_ms();
        }
        let first_tok = argmax_logits(engine.prefill(&prompt_ids).expect("prefill"));
        let mut base_toks = vec![first_tok];
        let mut cur = first_tok;
        let t0 = Instant::now();
        while base_toks.len() < run_len && !engine.is_stop_token(cur) {
            cur = engine.decode_step_greedy(cur).expect("decode");
            base_toks.push(cur);
        }
        let dt_base = t0.elapsed().as_secs_f64();
        let ple_cold = engine.ple.as_ref().map(|p| p.take_io_ms()).unwrap_or(0.0);
        eprintln!(
            "[bench] Baseline (no DFlash2, cold PLE): {} tok in {:.3}s = {:.1} tok/s (ple_io={:.1}ms)",
            base_toks.len() - 1,
            dt_base,
            (base_toks.len() - 1) as f64 / dt_base.max(1e-6),
            ple_cold
        );
        // Repeat baseline with warm PLE cache so we see pure GPU single-token decode tok/s!
        engine.reset().expect("reset base2");
        if let Some(ref p) = engine.ple {
            let _ = p.take_io_ms();
        }
        let first_tok2 = argmax_logits(engine.prefill(&prompt_ids).expect("prefill2"));
        let mut cur2 = first_tok2;
        let mut cnt2 = 1usize;
        let t1 = Instant::now();
        while cnt2 < run_len && !engine.is_stop_token(cur2) {
            cur2 = engine.decode_step_greedy(cur2).expect("decode2");
            cnt2 += 1;
        }
        let dt_base2 = t1.elapsed().as_secs_f64();
        let ple_warm = engine.ple.as_ref().map(|p| p.take_io_ms()).unwrap_or(0.0);
        eprintln!(
            "[bench] Baseline (no DFlash2, warm PLE): {} tok in {:.3}s = {:.1} tok/s (ple_io={:.1}ms)",
            cnt2 - 1,
            dt_base2,
            (cnt2 - 1) as f64 / dt_base2.max(1e-6),
            ple_warm
        );
        engine.dflash2 = saved_df;

        if engine.dflash2.is_some() {
            let modes = [
                ("next_attn", DFlashTapMode::NextAttnMix),
                ("mlp_mix", DFlashTapMode::MlpMix),
                ("final_mix", DFlashTapMode::FinalMixer),
                ("mlp_out", DFlashTapMode::MlpOut),
                ("sum", DFlashTapMode::SumStreams),
                ("mean", DFlashTapMode::MeanStreams),
                ("stream0", DFlashTapMode::Stream0),
            ];
            let mut best_mode = DFlashTapMode::MlpMix;
            let mut best_al = 0.0f64;
            for (name, mode) in modes {
                engine.reset().expect("reset df");
                engine.tap_mode = mode;
                engine.spec_stats = Default::default();
                if let Some(ref p) = engine.ple {
                    let _ = p.take_io_ms();
                }
                let f0 = argmax_logits(engine.prefill(&prompt_ids).expect("prefill df"));
                let mut toks = vec![f0];
                let mut cur = f0;
                let td = Instant::now();
                while toks.len() < run_len && !engine.is_stop_token(cur) {
                    let em = engine.speculative_step_greedy(cur).expect("spec");
                    for &t in &em {
                        if toks.len() >= run_len {
                            break;
                        }
                        toks.push(t);
                        cur = t;
                        if engine.is_stop_token(t) {
                            break;
                        }
                    }
                }
                let sec = td.elapsed().as_secs_f64();
                let ple_ms = engine.ple.as_ref().map(|p| p.take_io_ms()).unwrap_or(0.0);
                let st = &engine.spec_stats;
                let al = st.avg_accept_len();
                let tps = (toks.len() - 1) as f64 / sec.max(1e-6);
                let first_diff = toks
                    .iter()
                    .zip(base_toks.iter())
                    .position(|(a, b)| a != b);
                let parity = match first_diff {
                    None if toks.len() == base_toks.len() => "EXACT MATCH".to_string(),
                    Some(p) => format!("DIFF@{p} (df={} vs base={})", toks[p], base_toks[p]),
                    None => format!("LEN {} vs {}", toks.len(), base_toks.len()),
                };
                let steps = st.steps.max(1) as f64;
                eprintln!(
                    "[bench] DFlash2 tap={:<9} | AL={:.2} | {:>5.1} tok/s | draft={:.2}ms ver={:.2}ms (ple={:.2}ms) rb={:.2}ms/step | {}",
                    name,
                    al,
                    tps,
                    st.draft_ms / steps,
                    st.verify_ms / steps,
                    ple_ms / steps,
                    st.rollback_ms / steps,
                    parity,
                );
                if al > best_al {
                    best_al = al;
                    best_mode = mode;
                }
            }
            // Run longer 256-token pass on winning tap mode (twice: cold PLE + warm PLE!)
            for pass in ["cold", "warm"] {
                engine.reset().expect("reset best");
                engine.tap_mode = best_mode;
                engine.spec_stats = Default::default();
                if let Some(ref p) = engine.ple {
                    let _ = p.take_io_ms();
                }
                let f0 = argmax_logits(engine.prefill(&prompt_ids).expect("prefill best"));
                let mut toks = vec![f0];
                let mut cur = f0;
                let td = Instant::now();
                while toks.len() < max_tokens && !engine.is_stop_token(cur) {
                    let em = engine.speculative_step_greedy(cur).expect("spec best");
                    for &t in &em {
                        if toks.len() >= max_tokens {
                            break;
                        }
                        toks.push(t);
                        cur = t;
                        if engine.is_stop_token(t) {
                            break;
                        }
                    }
                }
                let sec = td.elapsed().as_secs_f64();
                let ple_ms = engine.ple.as_ref().map(|p| p.take_io_ms()).unwrap_or(0.0);
                let st = &engine.spec_stats;
                let steps = st.steps.max(1) as f64;
                eprintln!(
                    "[bench] WINNER ({:?}, {}, {} tok): AL={:.2} | {:.1} tok/s ({:.3}s) | draft={:.2}ms ver={:.2}ms (ple={:.2}ms) rb={:.2}ms/step",
                    best_mode,
                    pass,
                    toks.len() - 1,
                    st.avg_accept_len(),
                    (toks.len() - 1) as f64 / sec.max(1e-6),
                    sec,
                    st.draft_ms / steps,
                    st.verify_ms / steps,
                    ple_ms / steps,
                    st.rollback_ms / steps,
                );
                if pass == "warm" {
                    println!("{}", tok.decode(&toks));
                }
            }
        }
        return;
    }

    let t_pf = Instant::now();
    let first_logits = engine.prefill(&prompt_ids).expect("prefill failed");
    let pf_secs = t_pf.elapsed().as_secs_f64();
    let mut rng = 0x1234_5678_9ABC_DEF0u64;
    let first_tok = if temperature <= 1e-4 {
        argmax_logits(first_logits)
    } else {
        sample_from_logits(first_logits, temperature, 0.95, 20, &mut rng)
    };
    eprintln!(
        "[qwen4] Prefill: {} tok in {:.1} ms ({:.1} tok/s)",
        prompt_ids.len(),
        pf_secs * 1000.0,
        prompt_ids.len() as f64 / pf_secs.max(1e-6),
    );

    let mut generated = vec![first_tok];
    let mut utf8 = Utf8Stream::default();
    let s0 = utf8.push(tok.token_bytes(first_tok));
    if !s0.is_empty() {
        print!("{s0}");
        let _ = std::io::stdout().flush();
    }

    let (perf_stats, perf_kernels) = parse_perf_stats_env();
    if perf_stats {
        let _ = engine.backend.take_host_stats();
        if perf_kernels {
            let _ = engine.backend.set_kernel_timing(true);
            let _ = engine.backend.take_kernel_times();
        }
    }
    // Coarse in-stream segment timing (SMALLTIDE_QWEN4_SEGPROF=1): seg_marks at
    // subsystem boundaries in forward.rs; events are recorded in-stream, so the
    // queue stays saturated (unlike per-kernel timers / sync-based profiling).
    let segprof = std::env::var("SMALLTIDE_QWEN4_SEGPROF").map(|v| v.trim() == "1").unwrap_or(false);
    if segprof {
        let _ = engine.backend.set_segment_timing(true);
        let _ = engine.backend.take_segment_times();
    }
    let t_dec = Instant::now();
    let mut cur = first_tok;
    let use_dflash = engine.dflash2.is_some() || engine.mtp.is_some();
    while generated.len() < max_tokens && !engine.is_stop_token(cur) {
        if use_dflash {
            let emitted = if temperature <= 1e-4 {
                engine
                    .speculative_step_greedy(cur)
                    .expect("speculative_step_greedy failed")
            } else {
                engine
                    .speculative_step_sampled(cur, temperature, 0.95, 20, &mut rng)
                    .expect("speculative_step_sampled failed")
            };
            for &tid in &emitted {
                if generated.len() >= max_tokens {
                    break;
                }
                generated.push(tid);
                cur = tid;
                if engine.is_stop_token(tid) {
                    break;
                }
                let s = utf8.push(tok.token_bytes(tid));
                if !s.is_empty() {
                    print!("{s}");
                    let _ = std::io::stdout().flush();
                }
            }
        } else {
            let next = if temperature <= 1e-4 {
                engine.decode_step_greedy(cur).expect("decode_step_greedy failed")
            } else {
                let lg = engine.decode_step(cur).expect("decode_step failed");
                sample_from_logits(lg, temperature, 0.95, 20, &mut rng)
            };
            generated.push(next);
            cur = next;
            if engine.is_stop_token(next) {
                break;
            }
            let s = utf8.push(tok.token_bytes(next));
            if !s.is_empty() {
                print!("{s}");
                let _ = std::io::stdout().flush();
            }
        }
    }
    let tail = utf8.finish();
    if !tail.is_empty() {
        print!("{tail}");
    }
    println!();
    let dec_secs = t_dec.elapsed().as_secs_f64();
    let gen_dec = generated.len().saturating_sub(1);
    let ps = &engine.pager.stats;
    let total_acc = ps.vram_hits + ps.ram_rescues + ps.nvme_rescues;
    let hit_pct = if total_acc > 0 {
        100.0 * ps.vram_hits as f64 / total_acc as f64
    } else {
        100.0
    };
    let ple_info = engine
        .ple
        .as_ref()
        .map(|p| {
            let (h, m) = p.cache_stats();
            format!(" | PLE cache: {h} hits / {m} nvme")
        })
        .unwrap_or_default();
    let spec_info = if use_dflash {
        format!(
            " | DFlash2: AL={:.2} ({} steps, {}/{} drafts)",
            engine.spec_stats.avg_accept_len(),
            engine.spec_stats.steps,
            engine.spec_stats.accepted,
            engine.spec_stats.drafted,
        )
    } else {
        String::new()
    };
    eprintln!(
        "[qwen4] Decode: {} tok in {:.2}s ({:.1} tok/s) | VRAM hit: {:.1}% (res={}/{}, ram_res={}, nvme_res={}){}{}",
        gen_dec,
        dec_secs,
        gen_dec as f64 / dec_secs.max(1e-6),
        hit_pct,
        ps.vram_resident,
        ps.total_experts,
        ps.ram_rescues,
        ps.nvme_rescues,
        spec_info,
        ple_info,
    );
    if let Some((runs, nodes, upd, eager, built)) = engine.backend.auto_graph_stats() {
        eprintln!("[auto graphs] {runs} replays of {nodes} kernels ({upd} argument updates), {eager} kernels launched eagerly, {built} graphs built");
    }
    if segprof {
        let segs = engine.backend.take_segment_times();
        let total: f64 = segs.iter().map(|s| s.2).sum();
        let n_tok = gen_dec.max(1) as f64;
        eprintln!("[segprof] GPU segment time total {total:.1} ms over {gen_dec} tok ({:.2} ms/tok):", total / n_tok);
        for (name, count, ms) in &segs {
            eprintln!(
                "[segprof]   {:<16} {:>8.1} ms ({:4.1}%, {:.2} ms/tok, x{} = {:.1} us/seg)",
                name,
                ms,
                100.0 * ms / total.max(1e-9),
                ms / n_tok,
                count,
                1000.0 * ms / (*count as f64)
            );
        }
        let _ = engine.backend.set_segment_timing(false);
    }
    if perf_stats {
        let (launches, launch_ms, syncs, sync_wait_ms) = engine.backend.take_host_stats();
        let n = gen_dec.max(1) as f64;
        eprintln!(
            "[perf] decode window: {} tok | launches={} ({:.0}/tok, {:.1} ms, {:.1} us/launch) | syncs={} ({:.1}/tok, {:.1} ms wait)",
            gen_dec,
            launches,
            launches as f64 / n,
            launch_ms,
            launch_ms * 1e3 / (launches.max(1) as f64),
            syncs,
            syncs as f64 / n,
            sync_wait_ms,
        );
        if perf_kernels {
            print_qwen4_kernel_buckets(&*engine.backend);
        }
    }
}

/// Teacher-forced exact full-vocabulary KL divergence, Top-1/Top-5 agreement, Perplexity, and
/// real DFlash 2 decode throughput benchmark across multi-domain passages.
fn run_qwen4_kl_eval<B: ComputeBackend>(
    engine: &mut Qwen4Engine<B>,
    tok: &smalltide_io::tokenizer::BpeTokenizer,
    kl_dump: Option<&str>,
    kl_eval: Option<&str>,
    kl_corpus: Option<&str>,
) {
    let raw_corpus = if let Some(path) = kl_corpus {
        std::fs::read_to_string(path).expect("read --kl-corpus file")
    } else {
        "Explain how a lock-free single-producer single-consumer ring buffer works in Rust with Acquire/Release memory ordering, cache-line padding to prevent false sharing, and power-of-two masking.".to_string()
    };
    let passages: Vec<Vec<u32>> = raw_corpus
        .split("\n===PASSAGE===\n")
        .map(|p| tok.encode(p.trim()))
        .filter(|ids| ids.len() >= 48)
        .collect();
    assert!(!passages.is_empty(), "kl corpus must contain at least one passage >= 48 tokens");

    let vocab = engine.cfg.vocab_size;
    let total_eval_tokens: usize = passages.iter().map(|ids| ids.len() - 32).sum();
    eprintln!(
        "[kl-eval] Corpus: {} passages, {} teacher-forced decode tokens (vocab={vocab})",
        passages.len(),
        total_eval_tokens
    );

    let log_softmax_stats = |logits: &[f32]| -> (f64, u32, [u32; 5]) {
        let mut max_v = f32::NEG_INFINITY;
        let mut top5 = [(f32::NEG_INFINITY, 0u32); 5];
        for (i, &v) in logits.iter().enumerate() {
            if v > max_v {
                max_v = v;
            }
            if v > top5[4].0 {
                top5[4] = (v, i as u32);
                let mut j = 4usize;
                while j > 0 && top5[j].0 > top5[j - 1].0 {
                    top5.swap(j, j - 1);
                    j -= 1;
                }
            }
        }
        let m = max_v as f64;
        let mut sum = 0.0f64;
        for &v in logits {
            sum += ((v as f64) - m).exp();
        }
        let lse = m + sum.ln();
        let top5_ids = [top5[0].1, top5[1].1, top5[2].1, top5[3].1, top5[4].1];
        (lse, top5_ids[0], top5_ids)
    };

    if let Some(dump_path) = kl_dump {
        let file = std::fs::File::create(dump_path).expect("create --kl-dump file");
        let mut w = std::io::BufWriter::with_capacity(8 * 1024 * 1024, file);
        w.write_all(&(total_eval_tokens as u32).to_le_bytes()).unwrap();
        w.write_all(&(vocab as u32).to_le_bytes()).unwrap();

        let mut nll_sum = 0.0f64;
        let mut n_tok = 0usize;
        let t0 = Instant::now();
        for (pi, ids) in passages.iter().enumerate() {
            engine.reset().expect("reset kl dump");
            let mut logits = engine.prefill(&ids[..32]).expect("prefill kl").to_vec();
            for pos in 32..ids.len() {
                let target = ids[pos];
                let (lse, top1, _) = log_softmax_stats(&logits);
                let lp_target = (logits[target as usize] as f64) - lse;
                nll_sum -= lp_target;
                n_tok += 1;

                w.write_all(&target.to_le_bytes()).unwrap();
                w.write_all(&top1.to_le_bytes()).unwrap();
                let raw_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(logits.as_ptr() as *const u8, vocab * 4)
                };
                w.write_all(raw_bytes).unwrap();

                if pos + 1 < ids.len() {
                    logits = engine.decode_step(target).expect("decode kl").to_vec();
                }
            }
            eprintln!(
                "[kl-dump] passage {}/{} ({} tok) done ({:.2}s)",
                pi + 1,
                passages.len(),
                ids.len() - 32,
                t0.elapsed().as_secs_f64()
            );
        }
        w.flush().unwrap();
        let ref_ppl = (nll_sum / (n_tok.max(1) as f64)).exp();

        let (speed_tps, spec_al) = bench_qwen4_dflash_speed(engine, tok);
        let j = serde_json::json!({
            "mode": "reference",
            "vram_experts": engine.pager.vram_cap,
            "total_experts": engine.pager.stats.total_experts,
            "eval_tokens": n_tok,
            "ref_ppl": ref_ppl,
            "cand_ppl": ref_ppl,
            "kl_mean": 0.0,
            "kl_median": 0.0,
            "kl_p95": 0.0,
            "top1_pct": 100.0,
            "top5_pct": 100.0,
            "vram_hit_pct": 100.0,
            "skipped_weight_pct": 0.0,
            "ram_rescues": 0,
            "nvme_rescues": 0,
            "dflash_tok_s": speed_tps,
            "dflash_al": spec_al,
        });
        println!("[kl-eval-json] {j}");
        return;
    }

    if let Some(eval_path) = kl_eval {
        let file = std::fs::File::open(eval_path).expect("open --kl-eval file");
        let mut r = std::io::BufReader::with_capacity(8 * 1024 * 1024, file);
        let mut hdr = [0u8; 8];
        r.read_exact(&mut hdr).unwrap();
        let ref_n = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
        let ref_vocab = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        assert_eq!(ref_n, total_eval_tokens, "corpus token count mismatch vs ref dump");
        assert_eq!(ref_vocab, vocab, "vocab mismatch vs ref dump");

        let mut ref_logits = vec![0.0f32; vocab];
        let mut kl_vals: Vec<f64> = Vec::with_capacity(ref_n);
        let mut ref_nll_sum = 0.0f64;
        let mut cand_nll_sum = 0.0f64;
        let mut top1_hits = 0usize;
        let mut top5_hits = 0usize;
        let mut n_tok = 0usize;
        let mut steps_since_reb = 0usize;

        engine.pager.stats.vram_hits = 0;
        engine.pager.stats.ram_rescues = 0;
        engine.pager.stats.nvme_rescues = 0;
        engine.pager.stats.rescues_skipped = 0;
        engine.pager.stats.routed_weight_total = 0.0;
        engine.pager.stats.routed_weight_skipped = 0.0;

        let t0 = Instant::now();
        for (pi, ids) in passages.iter().enumerate() {
            engine.reset().expect("reset kl eval");
            let mut logits = engine.prefill(&ids[..32]).expect("prefill kl").to_vec();
            for pos in 32..ids.len() {
                let target = ids[pos];
                let mut rec_hdr = [0u8; 8];
                r.read_exact(&mut rec_hdr).unwrap();
                let ref_target = u32::from_le_bytes(rec_hdr[0..4].try_into().unwrap());
                let ref_top1 = u32::from_le_bytes(rec_hdr[4..8].try_into().unwrap());
                assert_eq!(ref_target, target);
                let ref_bytes: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(ref_logits.as_mut_ptr() as *mut u8, vocab * 4)
                };
                r.read_exact(ref_bytes).unwrap();

                let (lse_r, _, _) = log_softmax_stats(&ref_logits);
                let (lse_c, cand_top1, cand_top5) = log_softmax_stats(&logits);
                if cand_top1 == ref_top1 {
                    top1_hits += 1;
                }
                if cand_top5.contains(&ref_top1) {
                    top5_hits += 1;
                }
                ref_nll_sum -= (ref_logits[target as usize] as f64) - lse_r;
                cand_nll_sum -= (logits[target as usize] as f64) - lse_c;

                let mut kl = 0.0f64;
                for v in 0..vocab {
                    let lpr = (ref_logits[v] as f64) - lse_r;
                    let pr = lpr.exp();
                    if pr > 1e-12 {
                        let lpc = (logits[v] as f64) - lse_c;
                        kl += pr * (lpr - lpc);
                    }
                }
                kl_vals.push(kl.max(0.0));
                n_tok += 1;

                if pos + 1 < ids.len() {
                    logits = engine.decode_step(target).expect("decode kl").to_vec();
                    steps_since_reb += 1;
                    if !engine.pager.all_resident && steps_since_reb >= 64 {
                        steps_since_reb = 0;
                        let _ = engine.adaptive_rebalance(32);
                    }
                }
            }
            if !engine.pager.all_resident {
                let _ = engine.adaptive_rebalance(128);
            }
            eprintln!(
                "[kl-eval] passage {}/{} ({} tok) done ({:.2}s)",
                pi + 1,
                passages.len(),
                ids.len() - 32,
                t0.elapsed().as_secs_f64()
            );
        }

        let ps = &engine.pager.stats;
        let tot_routes = ps.vram_hits + ps.ram_rescues + ps.nvme_rescues + ps.rescues_skipped;
        let vram_hit_pct = if tot_routes > 0 {
            100.0 * (ps.vram_hits as f64) / (tot_routes as f64)
        } else {
            100.0
        };
        let skipped_wt_pct = if ps.routed_weight_total > 0.0 {
            100.0 * ps.routed_weight_skipped / ps.routed_weight_total
        } else {
            0.0
        };
        let ram_rescues = ps.ram_rescues;
        let nvme_rescues = ps.nvme_rescues;

        kl_vals.sort_by(|a, b| a.total_cmp(b));
        let kl_mean = kl_vals.iter().sum::<f64>() / (kl_vals.len().max(1) as f64);
        let kl_median = kl_vals[kl_vals.len() / 2];
        let kl_p95 = kl_vals[(kl_vals.len() * 95 / 100).min(kl_vals.len() - 1)];
        let ref_ppl = (ref_nll_sum / (n_tok as f64)).exp();
        let cand_ppl = (cand_nll_sum / (n_tok as f64)).exp();

        let (speed_tps, spec_al) = bench_qwen4_dflash_speed(engine, tok);
        let j = serde_json::json!({
            "mode": "paged",
            "vram_experts": engine.pager.vram_cap,
            "total_experts": engine.pager.stats.total_experts,
            "eval_tokens": n_tok,
            "ref_ppl": ref_ppl,
            "cand_ppl": cand_ppl,
            "kl_mean": kl_mean,
            "kl_median": kl_median,
            "kl_p95": kl_p95,
            "top1_pct": 100.0 * (top1_hits as f64) / (n_tok as f64),
            "top5_pct": 100.0 * (top5_hits as f64) / (n_tok as f64),
            "vram_hit_pct": vram_hit_pct,
            "skipped_weight_pct": skipped_wt_pct,
            "ram_rescues": ram_rescues,
            "nvme_rescues": nvme_rescues,
            "dflash_tok_s": speed_tps,
            "dflash_al": spec_al,
        });
        println!("[kl-eval-json] {j}");
    }
}

/// Runs 2 realistic 256-token greedy DFlash2 generations (code + prose) and returns `(tok/s, AL)`.
fn bench_qwen4_dflash_speed<B: ComputeBackend>(
    engine: &mut Qwen4Engine<B>,
    tok: &smalltide_io::tokenizer::BpeTokenizer,
) -> (f64, f64) {
    let prompts = [
        "Write a concise Rust function implementing Dijkstra's shortest path algorithm with BinaryHeap, including a brief usage example.",
        "Explain how modern NVMe SSDs manage wear leveling, garbage collection, and write amplification in clear technical prose.",
    ];
    engine.spec_stats = Default::default();
    let mut total_gen = 0usize;
    let mut total_secs = 0.0f64;
    for p in prompts {
        let msgs = vec![Qwen4ChatMessage::simple("user", p)];
        let ids = encode_qwen4_chat(tok, &msgs, false, None);
        engine.reset().expect("reset speed bench");
        let f0 = argmax_logits(engine.prefill(&ids).expect("prefill speed"));
        let mut cur = f0;
        let mut gen = 1usize;
        let t0 = Instant::now();
        while gen < 256 && !engine.is_stop_token(cur) {
            let em = if engine.dflash2.is_some() || engine.mtp.is_some() {
                engine.speculative_step_greedy(cur).expect("spec speed")
            } else {
                vec![engine.decode_step_greedy(cur).expect("dec speed")]
            };
            for &t in &em {
                if gen >= 256 {
                    break;
                }
                gen += 1;
                cur = t;
                if engine.is_stop_token(t) {
                    break;
                }
            }
        }
        total_secs += t0.elapsed().as_secs_f64();
        total_gen += gen.saturating_sub(1);
    }
    (total_gen as f64 / total_secs.max(1e-6), engine.spec_stats.avg_accept_len())
}

/// Multi-lane concurrent OpenAI-compatible HTTP server with common paged prefix cache for Qwen4.
/// Exclusive job run on the live serving engine once every lane has drained (`POST /v1/host/job`):
/// takes the request body and returns the JSON reply. Installed by `run_qwen4_serve_hosted`.
pub type Qwen4HostJob<B> = Box<dyn FnMut(&mut Qwen4Engine<B>, &str) -> String>;

pub fn run_qwen4_serve(args: &[String]) {
    let (mut ecfg, tok, host, port, explicit_lanes) = qwen4_serve_params(args);
    let backend = Arc::new(GpuBackend::new_auto().unwrap_or_else(|e| {
        eprintln!("error: init GPU backend: {e}");
        std::process::exit(1);
    }));
    if !explicit_lanes {
        let total_vram = backend.device_info().map(|d| d.total_vram_bytes).unwrap_or(0);
        ecfg.lanes = if total_vram >= 40 * 1024 * 1024 * 1024 { 4 } else { 2 };
    }
    run_qwen4_serve_with(backend, ecfg, tok, &host, port, None);
}

/// Same server as `run_qwen4_serve`, on the CUDA backend, with `job` behind `POST /v1/host/job`.
/// Used by `tsuki serve` so a dream runs on this engine (its expert pool and RAM/NVMe pager)
/// instead of loading a second copy of the model.
pub fn run_qwen4_serve_hosted(
    args: &[String],
    job: Qwen4HostJob<smalltide_backend_cuda::CudaBackend>,
) {
    let (mut ecfg, tok, host, port, explicit_lanes) = qwen4_serve_params(args);
    let backend = Arc::new(smalltide_backend_cuda::CudaBackend::new_auto().unwrap_or_else(|e| {
        eprintln!("error: init CUDA backend: {e}");
        std::process::exit(1);
    }));
    if !explicit_lanes {
        let total_vram = backend.device_info().map(|d| d.total_vram_bytes).unwrap_or(0);
        ecfg.lanes = if total_vram >= 40 * 1024 * 1024 * 1024 { 4 } else { 2 };
    }
    run_qwen4_serve_with(backend, ecfg, tok, &host, port, Some(job));
}

fn qwen4_serve_params(
    args: &[String],
) -> (Qwen4EngineConfig, smalltide_io::tokenizer::BpeTokenizer, String, u16, bool) {
    let (ecfg, _prompt, _max_tokens, _temp, _thinking) = build_qwen4_config_from_args(args);
    let mut host = std::env::var("SMALLTIDE_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let mut port: u16 = std::env::var("SMALLTIDE_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8080);
    let explicit_lanes = std::env::var("SMALLTIDE_LANES").is_ok()
        || args.iter().any(|a| a == "--lanes");
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--host" if i + 1 < args.len() => {
                host = args[i + 1].clone();
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(port);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let tok = load_qwen4_tokenizer(&ecfg.model_dir).expect("load Qwen4 tokenizer");
    (ecfg, tok, host, port, explicit_lanes)
}

fn parse_thinking_controls(
    json: &serde_json::Value,
) -> (Option<bool>, Option<String>, bool) {
    let kwargs = json.get("chat_template_kwargs");
    let enable_thinking = json
        .get("enable_thinking")
        .and_then(|v| v.as_bool())
        .or_else(|| {
            kwargs
                .and_then(|k| k.get("enable_thinking"))
                .and_then(|v| v.as_bool())
        });
    let reasoning_effort = json
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .or_else(|| {
            kwargs
                .and_then(|k| k.get("reasoning_effort"))
                .and_then(|v| v.as_str())
        })
        .map(|s| s.to_string());
    let preserve_thinking = json
        .get("preserve_thinking")
        .and_then(|v| v.as_bool())
        .or_else(|| {
            kwargs
                .and_then(|k| k.get("preserve_thinking"))
                .and_then(|v| v.as_bool())
        })
        .unwrap_or(true);
    (enable_thinking, reasoning_effort, preserve_thinking)
}

fn parse_stop_strings(json: &serde_json::Value) -> Vec<String> {
    match json.get("stop") {
        Some(serde_json::Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().filter(|s| !s.is_empty()).map(str::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

/// Parses OpenAI `tools` + `tool_choice` + `parallel_tool_calls`.
/// Returns `(effective_tools, forced_tool, require_tool, single_tool_call)`.
fn parse_tools_and_choice(
    json: &serde_json::Value,
) -> (Vec<serde_json::Value>, Option<String>, bool, bool) {
    let raw_tools: Vec<serde_json::Value> = json
        .get("tools")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    if raw_tools.is_empty() {
        return (Vec::new(), None, false, false);
    }
    let parallel = json
        .get("parallel_tool_calls")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    match json.get("tool_choice") {
        Some(serde_json::Value::String(s)) if s.eq_ignore_ascii_case("none") => {
            (Vec::new(), None, false, false)
        }
        Some(serde_json::Value::String(s)) if s.eq_ignore_ascii_case("required") => {
            (raw_tools, None, true, !parallel)
        }
        Some(serde_json::Value::Object(obj)) => {
            let name = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .or_else(|| obj.get("name").and_then(|v| v.as_str()))
                .map(str::to_string);
            if let Some(fname) = name {
                let filtered: Vec<serde_json::Value> = raw_tools
                    .iter()
                    .filter(|t| {
                        t.get("function")
                            .and_then(|f| f.get("name"))
                            .or_else(|| t.get("name"))
                            .and_then(|v| v.as_str())
                            == Some(fname.as_str())
                    })
                    .cloned()
                    .collect();
                let eff = if filtered.is_empty() { raw_tools } else { filtered };
                (eff, Some(fname), true, true)
            } else {
                (raw_tools, None, false, !parallel)
            }
        }
        _ => (raw_tools, None, false, !parallel),
    }
}

fn default_qwen4_max_tokens() -> usize {
    std::env::var("SMALLTIDE_MAX_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(131_072)
}

fn default_qwen4_temperature() -> f32 {
    std::env::var("SMALLTIDE_TEMPERATURE")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.6)
}

fn default_qwen4_thinking_temperature() -> f32 {
    std::env::var("SMALLTIDE_THINKING_TEMPERATURE")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(0.93)
}

fn default_qwen4_reasoning_budget() -> Option<usize> {
    std::env::var("SMALLTIDE_REASONING_BUDGET")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
}

/// Parses an optional nullable temperature field (`[0.0, 2.0]`).
/// Missing or `null` returns `Ok(None)`; non-numeric or out-of-range values return `Err`.
fn parse_optional_temperature(
    json: &serde_json::Value,
    key: &str,
) -> std::result::Result<Option<f32>, String> {
    match json.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => match v.as_f64() {
            Some(f) if f.is_finite() && (0.0..=2.0).contains(&f) => Ok(Some(f as f32)),
            _ => Err(format!(
                "invalid `{key}`: expected a number in [0.0, 2.0] or null"
            )),
        },
    }
}

/// Parses optional `reasoning_budget` / `thinking_budget` (top-level or in `chat_template_kwargs`),
/// falling back to `SMALLTIDE_REASONING_BUDGET`.
fn parse_reasoning_budget(json: &serde_json::Value) -> Option<usize> {
    let kwargs = json.get("chat_template_kwargs");
    let extract = |obj: &serde_json::Value| {
        obj.get("reasoning_budget")
            .or_else(|| obj.get("thinking_budget"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
    };
    extract(json)
        .or_else(|| kwargs.and_then(extract))
        .or_else(default_qwen4_reasoning_budget)
}

/// Infers whether a raw `/v1/completions` prompt ends inside an open `<think>` block.
fn detect_prompt_in_think(prompt_ids: &[u32]) -> bool {
    let mut in_think = false;
    for &id in prompt_ids {
        if id == crate::qwen4_chat::QWEN4_THINK_START {
            in_think = true;
        } else if id == crate::qwen4_chat::QWEN4_THINK_END
            || id == crate::qwen4_chat::QWEN4_TOOL_CALL_START
            || id == crate::qwen4_chat::QWEN4_IM_END
        {
            in_think = false;
        }
    }
    in_think
}

fn thermal_kick_enabled() -> bool {
    std::env::var("SMALLTIDE_THERMAL_KICK")
        .map(|v| {
            let s = v.trim();
            s != "0" && !s.eq_ignore_ascii_case("false") && !s.eq_ignore_ascii_case("off")
        })
        .unwrap_or(false)
}

fn thermal_kick_tokens() -> usize {
    std::env::var("SMALLTIDE_THERMAL_KICK_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(12)
}

fn thermal_kick_delta() -> f32 {
    std::env::var("SMALLTIDE_THERMAL_KICK_DELTA")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.22)
}

/// Per-lane Adaptive Thermal-Kick state inside `<think>`.
///
/// When a genuine repetition loop or paraphrased 8-gram spiral is detected inside `<think>`,
/// instead of aborting generation or applying destructive `repetition_penalty`, this transiently
/// spikes sampling temperature for a short burst (default 12 tokens) to kick the trajectory out
/// of the local attractor, then smoothly returns to `thinking_temperature` (and immediately
/// cancels on `</think>` so final answers stay clean low-pass).
#[derive(Default)]
struct ThermalKickState {
    think_window: Vec<u32>,
    kick_left: usize,
    kick_temp: f32,
    cooldown: usize,
    kick_count: u32,
}

impl ThermalKickState {
    fn reset_think(&mut self) {
        self.think_window.clear();
        self.kick_left = 0;
        self.cooldown = 0;
    }

    fn effective_temp(&self, in_think: bool, base_think_temp: f32, answer_temp: f32) -> f32 {
        if !in_think {
            return answer_temp;
        }
        if self.kick_left > 0 && base_think_temp > 1e-4 {
            self.kick_temp
        } else {
            base_think_temp
        }
    }

    /// Detects an exact 3x periodic motif (`p in 4..=128`) or a fuzzy 8-gram spiral inside `<think>`.
    fn detect_think_loop(window: &[u32]) -> Option<&'static str> {
        let n = window.len();
        let max_p = (n / 3).min(128);
        for p in 4..=max_p {
            let a = &window[n - p..n];
            let b = &window[n - 2 * p..n - p];
            if a == b && a == &window[n - 3 * p..n - 2 * p] {
                return Some("periodic");
            }
        }
        if n >= 256 {
            let tail_len = 48usize;
            let tail = &window[n - tail_len..n];
            let prior_start = n.saturating_sub(tail_len + 768);
            let prior = &window[prior_start..n - tail_len];
            if prior.len() >= 16 {
                let mut counts: std::collections::HashMap<[u32; 8], u16> =
                    std::collections::HashMap::with_capacity(prior.len().min(512));
                for gram in prior.windows(8) {
                    let key: [u32; 8] = gram.try_into().unwrap();
                    *counts.entry(key).or_insert(0) += 1;
                }
                let total = tail.len() - 7;
                let hits = tail
                    .windows(8)
                    .filter(|g| {
                        let key: [u32; 8] = (*g).try_into().unwrap();
                        counts.get(&key).copied().unwrap_or(0) >= 2
                    })
                    .count();
                if hits * 100 >= total * 65 {
                    return Some("8gram-spiral");
                }
            }
        }
        None
    }

    /// Advances state by one emitted token inside `<think>`. Returns `Some((reason, kick_temp, count))`
    /// when a new Thermal Kick is triggered.
    fn on_think_token(
        &mut self,
        tid: u32,
        base_think_temp: f32,
        enabled: bool,
        kick_len: usize,
        kick_delta: f32,
    ) -> Option<(&'static str, f32, u32)> {
        if self.think_window.len() >= 1024 {
            self.think_window.remove(0);
        }
        self.think_window.push(tid);
        if self.kick_left > 0 {
            self.kick_left -= 1;
            if self.kick_left == 0 {
                self.cooldown = 48;
            }
            return None;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return None;
        }
        if !enabled || base_think_temp <= 1e-4 || self.think_window.len() < 12 {
            return None;
        }
        if self.think_window.len() % 8 != 0 {
            return None;
        }
        if let Some(reason) = Self::detect_think_loop(&self.think_window) {
            self.kick_count += 1;
            let escal = 0.05 * self.kick_count.saturating_sub(1).min(3) as f32;
            // Stay below the 1.00 diffusive cliff (1,188-trial GPQA sweep showed a sharp drop at T>=1.0).
            self.kick_temp = (base_think_temp + kick_delta + escal).clamp(base_think_temp, 0.98);
            self.kick_left = kick_len;
            return Some((reason, self.kick_temp, self.kick_count));
        }
        None
    }
}

#[derive(Debug)]
enum TokEvent {
    PrefillDone {
        prompt_tokens: usize,
        cached_tokens: usize,
        prompt_ms: f64,
    },
    Token(u32),
    Done {
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        prompt_ms: f64,
        predicted_ms: f64,
        draft_n: u64,
        draft_n_accepted: u64,
        finish_reason: &'static str,
    },
    Error(String),
}

enum ServerMsg {
    Job(ChatJob),
    ExpertMap {
        ask: crate::expert_map::Ask,
        include_text: bool,
        reply: mpsc::Sender<String>,
    },
    TideConfig {
        req: serde_json::Value,
        reply: mpsc::Sender<String>,
    },
    ReloadOverlay {
        overlay: Option<String>,
        reply: mpsc::Sender<String>,
    },
    /// Exclusive host job (`POST /v1/host/job`); `body` is passed to the installed `Qwen4HostJob`.
    HostJob {
        body: String,
        reply: mpsc::Sender<String>,
    },
}

struct ChatJob {
    prompt_ids: Vec<u32>,
    /// Decoded & preprocessed images as `(start_token_pos, PreparedImage)` in sorted prompt order.
    images: Vec<(usize, PreparedImage)>,
    /// Sorted token positions strictly inside `(0, prompt_ids.len())` where prefill should pause
    /// and capture a prefix checkpoint (e.g. end of system prompt, right before `<think>`).
    checkpoint_cuts: Vec<usize>,
    max_tokens: usize,
    max_tokens_from_client: bool,
    temperature: f32,
    thinking_temperature: f32,
    reasoning_budget: Option<usize>,
    started_in_think: bool,
    top_p: f32,
    top_k: usize,
    repetition_penalty: f32,
    cache_prompt: bool,
    rng: u64,
    tx: mpsc::Sender<TokEvent>,
    submitted_at: Instant,
}

enum LanePhase {
    Prefill {
        off: usize,
        cached_tokens: usize,
        exact_logits: Option<Vec<f32>>,
    },
    Decode {
        cur: u32,
        generated: usize,
        cached_tokens: usize,
        pf_ms: f64,
        t_dec: Instant,
        spec_drafted0: u64,
        spec_accepted0: u64,
        recent_tokens: Vec<u32>,
        in_think: bool,
        think_tokens: usize,
        thermal: ThermalKickState,
    },
}

struct ActiveJob {
    job: ChatJob,
    phase: LanePhase,
}

#[derive(Default)]
struct PrefixStats {
    live_hits: u64,
    park_hits: u64,
    misses: u64,
    cached_tokens_total: u64,
}

const CORS_HEADERS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n";

fn write_http_json(stream: &mut TcpStream, status: &str, payload: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\n{CORS_HEADERS}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
    let _ = stream.shutdown(Shutdown::Both);
}

fn write_http_html(stream: &mut TcpStream, html: &str) {
    let resp = format!(
        "HTTP/1.1 200 OK\r\n{CORS_HEADERS}Content-Type: text/html; charset=utf-8\r\nCache-Control: no-store\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        html.len(),
        html
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
    let _ = stream.shutdown(Shutdown::Both);
}

fn handle_http_client(
    mut stream: TcpStream,
    tok: Arc<smalltide_io::tokenizer::BpeTokenizer>,
    msg_tx: mpsc::Sender<ServerMsg>,
    stats_json: Arc<Mutex<String>>,
    vision_enabled: bool,
    vision_max_tokens: usize,
    max_seq: usize,
) {
    let is_loopback = stream
        .peer_addr()
        .map(|a| a.ip().is_loopback())
        .unwrap_or(false);
    let Ok(cloned) = stream.try_clone() else { return };
    let mut reader = BufReader::new(cloned);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 && reader.read_exact(&mut body).is_err() {
        return;
    }

    let mut req_parts = req_line.split_whitespace();
    let method = req_parts.next().unwrap_or("");
    let raw_target = req_parts.next().unwrap_or("");
    let (path, query) = raw_target.split_once('?').unwrap_or((raw_target, ""));

    if method == "OPTIONS" {
        let resp = format!(
            "HTTP/1.1 204 No Content\r\n{CORS_HEADERS}Access-Control-Max-Age: 86400\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
        let _ = stream.shutdown(Shutdown::Both);
        return;
    }

    if method == "GET" && path == "/health" {
        write_http_json(&mut stream, "200 OK", r#"{"status":"ok","model":"qwen4-35b-a3b"}"#);
        return;
    }
    if method == "GET" && path == "/v1/models" {
        let payload = serde_json::json!({
            "object": "list",
            "data": [{
                "id": "qwen4-35b-a3b",
                "object": "model",
                "max_model_len": max_seq,
                "context_length": max_seq,
            }]
        })
        .to_string();
        write_http_json(&mut stream, "200 OK", &payload);
        return;
    }
    if method == "GET" && (path == "/chat" || path == "/") {
        write_http_html(&mut stream, crate::expert_map::CHAT_PAGE);
        return;
    }
    if method == "GET" && path == "/expert-map" {
        write_http_html(&mut stream, crate::expert_map::PAGE);
        return;
    }
    if method == "GET" && path == "/v1/expert-map" {
        let ask = crate::expert_map::Ask::parse(query);
        let (tx, rx) = mpsc::channel::<String>();
        if msg_tx
            .send(ServerMsg::ExpertMap {
                ask,
                include_text: is_loopback,
                reply: tx,
            })
            .is_err()
        {
            write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"worker stopped"}"#);
            return;
        }
        match rx.recv_timeout(std::time::Duration::from_secs(10)) {
            Ok(payload) => write_http_json(&mut stream, "200 OK", &payload),
            Err(_) => write_http_json(&mut stream, "504 Gateway Timeout", r#"{"error":"expert-map timeout"}"#),
        }
        return;
    }
    if method == "GET" && path == "/v1/tide/stats" {
        let payload = stats_json.lock().unwrap().clone();
        write_http_json(&mut stream, "200 OK", &payload);
        return;
    }
    if method == "POST" && path == "/v1/tide/config" {
        let Ok(json) = serde_json::from_slice::<serde_json::Value>(&body) else {
            write_http_json(&mut stream, "400 Bad Request", r#"{"error":"invalid json"}"#);
            return;
        };
        let (tx, rx) = mpsc::channel::<String>();
        if msg_tx
            .send(ServerMsg::TideConfig { req: json, reply: tx })
            .is_err()
        {
            write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"worker stopped"}"#);
            return;
        }
        match rx.recv_timeout(std::time::Duration::from_secs(30)) {
            Ok(payload) => write_http_json(&mut stream, "200 OK", &payload),
            Err(_) => write_http_json(&mut stream, "504 Gateway Timeout", r#"{"error":"config timeout"}"#),
        }
        return;
    }
    if method == "POST" && path == "/v1/overlay/reload" {
        let overlay = if body.is_empty() {
            Some("auto".to_string())
        } else {
            let Ok(json) = serde_json::from_slice::<serde_json::Value>(&body) else {
                write_http_json(&mut stream, "400 Bad Request", r#"{"error":"invalid json"}"#);
                return;
            };
            match json.get("overlay_path").or_else(|| json.get("overlay")) {
                None => Some("auto".to_string()),
                Some(serde_json::Value::Null) => None,
                Some(v) => v.as_str().map(|s| s.to_string()),
            }
        };
        let (tx, rx) = mpsc::channel::<String>();
        if msg_tx
            .send(ServerMsg::ReloadOverlay { overlay, reply: tx })
            .is_err()
        {
            write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"worker stopped"}"#);
            return;
        }
        match rx.recv_timeout(std::time::Duration::from_secs(120)) {
            Ok(payload) => write_http_json(&mut stream, "200 OK", &payload),
            Err(_) => write_http_json(&mut stream, "504 Gateway Timeout", r#"{"error":"overlay reload timeout"}"#),
        }
        return;
    }
    if path == "/v1/host/job" && (method == "POST" || method == "GET") {
        // GET = capability probe (answered at once); POST = run the installed host job on the live
        // engine once all lanes are idle. A job can take minutes, so there is no reply timeout.
        let body_s = if method == "GET" {
            r#"{"probe":true}"#.to_string()
        } else {
            String::from_utf8_lossy(&body).into_owned()
        };
        let (tx, rx) = mpsc::channel::<String>();
        if msg_tx
            .send(ServerMsg::HostJob { body: body_s, reply: tx })
            .is_err()
        {
            write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"worker stopped"}"#);
            return;
        }
        match rx.recv() {
            Ok(payload) => write_http_json(&mut stream, "200 OK", &payload),
            Err(_) => write_http_json(&mut stream, "500 Internal Server Error", r#"{"ok":false,"error":"host job aborted"}"#),
        }
        return;
    }
    if method == "POST" && path == "/v1/debug/prompt" {
        let Ok(json) = serde_json::from_slice::<serde_json::Value>(&body) else {
            write_http_json(&mut stream, "400 Bad Request", r#"{"error":"invalid json"}"#);
            return;
        };
        let (messages, raw_images) =
            match parse_messages_and_images(&json, vision_enabled, vision_max_tokens) {
                Ok(v) => v,
                Err(e) => {
                    let payload = serde_json::json!({"error": e}).to_string();
                    write_http_json(&mut stream, "400 Bad Request", &payload);
                    return;
                }
            };
        let (enable_thinking, reasoning_effort, preserve_thinking) =
            parse_thinking_controls(&json);
        let (tools, forced_tool, require_tool, _) = parse_tools_and_choice(&json);
        let opts = Qwen4EncodeOptions {
            enable_thinking,
            reasoning_effort: reasoning_effort.as_deref(),
            preserve_thinking,
            tools: &tools,
            forced_tool: forced_tool.as_deref(),
            require_tool,
        };
        let enc = encode_qwen4_chat_full(&tok, &messages, &opts);
        let (prompt_ids, _) = expand_qwen4_images(enc.token_ids, raw_images);
        let payload = serde_json::json!({"prompt_tokens": prompt_ids.len()}).to_string();
        write_http_json(&mut stream, "200 OK", &payload);
        return;
    }

    // ---- POST /v1/completions (raw non-chat completions, e.g. FIM) ----
    if method == "POST" && path == "/v1/completions" {
        let Ok(json) = serde_json::from_slice::<serde_json::Value>(&body) else {
            write_http_json(&mut stream, "400 Bad Request", r#"{"error":"invalid json"}"#);
            return;
        };
        let prompt_str = match json.get("prompt") {
            Some(serde_json::Value::String(s)) => s.clone(),
            Some(serde_json::Value::Array(arr)) => arr
                .first()
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_string(),
            _ => String::new(),
        };
        let prompt_ids = tok.encode(&prompt_str);
        let client_max_tokens = json
            .get("max_tokens")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .filter(|&v| v > 0);
        let max_tokens = client_max_tokens.unwrap_or_else(default_qwen4_max_tokens);
        let max_tokens_from_client = client_max_tokens.is_some();
        let client_temp = match parse_optional_temperature(&json, "temperature") {
            Ok(v) => v,
            Err(msg) => {
                let payload = serde_json::json!({
                    "error": { "message": msg, "type": "invalid_request_error", "param": "temperature" }
                })
                .to_string();
                write_http_json(&mut stream, "400 Bad Request", &payload);
                return;
            }
        };
        let client_think_temp = match parse_optional_temperature(&json, "thinking_temperature") {
            Ok(v) => v,
            Err(msg) => {
                let payload = serde_json::json!({
                    "error": { "message": msg, "type": "invalid_request_error", "param": "thinking_temperature" }
                })
                .to_string();
                write_http_json(&mut stream, "400 Bad Request", &payload);
                return;
            }
        };
        let temperature = client_temp.unwrap_or_else(default_qwen4_temperature);
        let thinking_temperature = client_think_temp.unwrap_or(temperature);
        let reasoning_budget = parse_reasoning_budget(&json);
        let started_in_think = if client_think_temp.is_some() || reasoning_budget.is_some() {
            detect_prompt_in_think(&prompt_ids)
        } else {
            false
        };
        let top_p = json.get("top_p").and_then(|v| v.as_f64()).unwrap_or(0.95) as f32;
        let top_k = json.get("top_k").and_then(|v| v.as_u64()).unwrap_or(20) as usize;
        let repetition_penalty = json
            .get("repetition_penalty")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        let cache_prompt = json
            .get("cache_prompt")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let stop_strings = parse_stop_strings(&json);
        let is_stream = json.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
        let created = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let rng = json
            .get("seed")
            .and_then(|v| v.as_u64())
            .unwrap_or_else(|| {
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0xCAFE_BABE)
            })
            ^ 0x9E37_79B9_7F4A_7C15;

        if prompt_ids.is_empty() {
            let payload = serde_json::json!({
                "error": {
                    "message": "empty prompt",
                    "type": "invalid_request_error",
                    "param": "prompt",
                    "code": "invalid_request_error"
                }
            })
            .to_string();
            write_http_json(&mut stream, "400 Bad Request", &payload);
            return;
        }
        if prompt_ids.len() + 2 > max_seq {
            let msg = format!(
                "This model's maximum context length is {max_seq} tokens. However, your prompt resulted in {} tokens. Please reduce the length of the prompt.",
                prompt_ids.len()
            );
            eprintln!("[qwen4-server] rejected (400 context_length_exceeded): prompt={} > max_seq={max_seq}", prompt_ids.len());
            let payload = serde_json::json!({
                "error": {
                    "message": msg,
                    "type": "invalid_request_error",
                    "param": "prompt",
                    "code": "context_length_exceeded"
                }
            })
            .to_string();
            write_http_json(&mut stream, "400 Bad Request", &payload);
            return;
        }

        let (ev_tx, ev_rx) = mpsc::channel::<TokEvent>();
        let job = ChatJob {
            prompt_ids,
            images: Vec::new(),
            checkpoint_cuts: Vec::new(),
            max_tokens: max_tokens.max(1),
            max_tokens_from_client,
            temperature,
            thinking_temperature,
            reasoning_budget,
            started_in_think,
            top_p,
            top_k,
            repetition_penalty,
            cache_prompt,
            rng,
            tx: ev_tx,
            submitted_at: Instant::now(),
        };
        if msg_tx.send(ServerMsg::Job(job)).is_err() {
            write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"worker stopped"}"#);
            return;
        }
        let mut utf8 = Utf8Stream::default();
        let mut stopper = StopMatcher::new(stop_strings);
        if is_stream {
            let hdr = format!(
                "HTTP/1.1 200 OK\r\n{CORS_HEADERS}Content-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
            );
            if stream.write_all(hdr.as_bytes()).is_err() {
                return;
            }
            let mut prompt_tokens = 0usize;
            let mut cached_tokens = 0usize;
            let mut completion_tokens = 0usize;
            let mut prompt_ms = 0.0f64;
            let mut predicted_ms = 0.0f64;
            let mut draft_n = 0u64;
            let mut draft_n_accepted = 0u64;
            let mut t_first_tok: Option<Instant> = None;
            let mut finish_reason = "stop";
            while let Ok(ev) = ev_rx.recv() {
                match ev {
                    TokEvent::PrefillDone {
                        prompt_tokens: pt,
                        cached_tokens: ct,
                        prompt_ms: pm,
                    } => {
                        prompt_tokens = pt;
                        cached_tokens = ct;
                        prompt_ms = pm;
                    }
                    TokEvent::Token(tid) => {
                        if t_first_tok.is_none() {
                            t_first_tok = Some(Instant::now());
                        }
                        completion_tokens += 1;
                        let piece = utf8.push(tok.token_bytes(tid));
                        if !piece.is_empty() {
                            let (out, stopped) = stopper.push(&piece);
                            if !out.is_empty() {
                                let chunk = serde_json::json!({
                                    "id": "cmpl-q4",
                                    "object": "text_completion",
                                    "created": created,
                                    "model": "qwen4-35b-a3b",
                                    "choices": [{"index": 0, "text": out, "finish_reason": null}]
                                });
                                if write!(stream, "data: {}\n\n", chunk).is_err()
                                    || stream.flush().is_err()
                                {
                                    return;
                                }
                            }
                            if stopped {
                                if let Some(t0) = t_first_tok {
                                    predicted_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                }
                                finish_reason = "stop";
                                break;
                            }
                        }
                    }
                    TokEvent::Done {
                        prompt_tokens: pt,
                        cached_tokens: ct,
                        completion_tokens: comp,
                        prompt_ms: pm,
                        predicted_ms: dm,
                        draft_n: dn,
                        draft_n_accepted: da,
                        finish_reason: fr,
                    } => {
                        prompt_tokens = pt;
                        cached_tokens = ct;
                        completion_tokens = comp;
                        prompt_ms = pm;
                        predicted_ms = dm;
                        draft_n = dn;
                        draft_n_accepted = da;
                        finish_reason = fr;
                        let tail = utf8.finish();
                        let (out1, stopped) = stopper.push(&tail);
                        let mut rem = out1;
                        if !stopped {
                            rem.push_str(&stopper.finish());
                        }
                        if !rem.is_empty() {
                            let chunk = serde_json::json!({
                                "id": "cmpl-q4",
                                "object": "text_completion",
                                "created": created,
                                "model": "qwen4-35b-a3b",
                                "choices": [{"index": 0, "text": rem, "finish_reason": null}]
                            });
                            let _ = write!(stream, "data: {}\n\n", chunk);
                        }
                        break;
                    }
                    TokEvent::Error(_) => {
                        let _ = stream.shutdown(Shutdown::Both);
                        return;
                    }
                }
            }
            let timings = crate::server::build_timings_json(
                prompt_tokens,
                cached_tokens,
                prompt_ms,
                completion_tokens,
                completion_tokens.saturating_sub(1),
                predicted_ms,
                draft_n,
                draft_n_accepted,
                None,
            );
            let done = serde_json::json!({
                "id": "cmpl-q4",
                "object": "text_completion",
                "created": created,
                "model": "qwen4-35b-a3b",
                "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "timings": timings,
            });
            let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", done);
            let _ = stream.flush();
            let _ = stream.shutdown(Shutdown::Both);
        } else {
            let mut text = String::new();
            let mut prompt_tokens = 0usize;
            let mut cached_tokens = 0usize;
            let mut completion_tokens = 0usize;
            let mut prompt_ms = 0.0f64;
            let mut predicted_ms = 0.0f64;
            let mut draft_n = 0u64;
            let mut draft_n_accepted = 0u64;
            let mut t_first_tok: Option<Instant> = None;
            let mut finish_reason = "stop";
            while let Ok(ev) = ev_rx.recv() {
                match ev {
                    TokEvent::PrefillDone {
                        prompt_tokens: pt,
                        cached_tokens: ct,
                        prompt_ms: pm,
                    } => {
                        prompt_tokens = pt;
                        cached_tokens = ct;
                        prompt_ms = pm;
                    }
                    TokEvent::Token(tid) => {
                        if t_first_tok.is_none() {
                            t_first_tok = Some(Instant::now());
                        }
                        completion_tokens += 1;
                        let piece = utf8.push(tok.token_bytes(tid));
                        if !piece.is_empty() {
                            let (out, stopped) = stopper.push(&piece);
                            text.push_str(&out);
                            if stopped {
                                if let Some(t0) = t_first_tok {
                                    predicted_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                }
                                finish_reason = "stop";
                                break;
                            }
                        }
                    }
                    TokEvent::Done {
                        prompt_tokens: pt,
                        cached_tokens: ct,
                        completion_tokens: comp,
                        prompt_ms: pm,
                        predicted_ms: dm,
                        draft_n: dn,
                        draft_n_accepted: da,
                        finish_reason: fr,
                    } => {
                        prompt_tokens = pt;
                        cached_tokens = ct;
                        completion_tokens = comp;
                        prompt_ms = pm;
                        predicted_ms = dm;
                        draft_n = dn;
                        draft_n_accepted = da;
                        finish_reason = fr;
                        let tail = utf8.finish();
                        let (out1, stopped) = stopper.push(&tail);
                        text.push_str(&out1);
                        if !stopped {
                            text.push_str(&stopper.finish());
                        }
                        break;
                    }
                    TokEvent::Error(e) => {
                        let payload = serde_json::json!({"error": e}).to_string();
                        write_http_json(&mut stream, "500 Internal Server Error", &payload);
                        return;
                    }
                }
            }
            let timings = crate::server::build_timings_json(
                prompt_tokens,
                cached_tokens,
                prompt_ms,
                completion_tokens,
                completion_tokens.saturating_sub(1),
                predicted_ms,
                draft_n,
                draft_n_accepted,
                None,
            );
            let payload = serde_json::json!({
                "id": "cmpl-q4",
                "object": "text_completion",
                "created": created,
                "model": "qwen4-35b-a3b",
                "choices": [{"index": 0, "text": text, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "timings": timings,
            })
            .to_string();
            write_http_json(&mut stream, "200 OK", &payload);
        }
        return;
    }

    if !(method == "POST" && path == "/v1/chat/completions") {
        write_http_json(&mut stream, "404 Not Found", r#"{"error":"not found"}"#);
        return;
    }

    let Ok(json) = serde_json::from_slice::<serde_json::Value>(&body) else {
        write_http_json(&mut stream, "400 Bad Request", r#"{"error":"invalid json"}"#);
        return;
    };
    let (messages, raw_images) =
        match parse_messages_and_images(&json, vision_enabled, vision_max_tokens) {
            Ok(v) => v,
            Err(e) => {
                let payload = serde_json::json!({"error": e}).to_string();
                write_http_json(&mut stream, "400 Bad Request", &payload);
                return;
            }
        };
    let client_max_tokens = json
        .get("max_completion_tokens")
        .or_else(|| json.get("max_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize)
        .filter(|&v| v > 0);
    let max_tokens = client_max_tokens.unwrap_or_else(default_qwen4_max_tokens);
    let max_tokens_from_client = client_max_tokens.is_some();
    let client_temp = match parse_optional_temperature(&json, "temperature") {
        Ok(v) => v,
        Err(msg) => {
            let payload = serde_json::json!({
                "error": { "message": msg, "type": "invalid_request_error", "param": "temperature" }
            })
            .to_string();
            write_http_json(&mut stream, "400 Bad Request", &payload);
            return;
        }
    };
    let client_think_temp = match parse_optional_temperature(&json, "thinking_temperature") {
        Ok(v) => v,
        Err(msg) => {
            let payload = serde_json::json!({
                "error": { "message": msg, "type": "invalid_request_error", "param": "thinking_temperature" }
            })
            .to_string();
            write_http_json(&mut stream, "400 Bad Request", &payload);
            return;
        }
    };
    let temperature = client_temp.unwrap_or_else(default_qwen4_temperature);
    let thinking_temperature = client_think_temp
        .unwrap_or_else(|| client_temp.unwrap_or_else(default_qwen4_thinking_temperature));
    let reasoning_budget = parse_reasoning_budget(&json);
    let top_p = json.get("top_p").and_then(|v| v.as_f64()).unwrap_or(0.95) as f32;
    let top_k = json.get("top_k").and_then(|v| v.as_u64()).unwrap_or(20) as usize;
    let repetition_penalty = json
        .get("repetition_penalty")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0) as f32;
    let cache_prompt = json
        .get("cache_prompt")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let stop_strings = parse_stop_strings(&json);
    let is_stream = json.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let (mut enable_thinking, reasoning_effort, preserve_thinking) = parse_thinking_controls(&json);
    if reasoning_budget == Some(0) && enable_thinking.is_none() {
        enable_thinking = Some(false);
    }
    let (tools, forced_tool, require_tool, single_tool_call) = parse_tools_and_choice(&json);
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let rng = json
        .get("seed")
        .and_then(|v| v.as_u64())
        .map(|s| s ^ 0x9E37_79B9_7F4A_7C15)
        .unwrap_or_else(|| {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0xCAFE_BABE);
            nanos ^ 0x9E37_79B9_7F4A_7C15
        });

    let opts = Qwen4EncodeOptions {
        enable_thinking,
        reasoning_effort: reasoning_effort.as_deref(),
        preserve_thinking,
        tools: &tools,
        forced_tool: forced_tool.as_deref(),
        require_tool,
    };
    let enc = encode_qwen4_chat_full(&tok, &messages, &opts);
    let (prompt_ids, images) = expand_qwen4_images(enc.token_ids, raw_images);
    let mut checkpoint_cuts: Vec<usize> = Vec::new();
    // 1. Shared system/tools boundaries (leading effort+tools turn and optional user system turn).
    let mut sys_cuts = 0usize;
    for (idx, &id) in prompt_ids.iter().enumerate() {
        if id == crate::qwen4_chat::QWEN4_IM_END {
            let cut = (idx + 2).min(prompt_ids.len());
            if cut >= 64 && cut < prompt_ids.len() {
                checkpoint_cuts.push(cut);
            }
            sys_cuts += 1;
            if sys_cuts >= 2 {
                break;
            }
        }
    }
    // 2. Pre-`<think>` assistant-turn boundary so multi-turn follow-ups reuse 100% of the prompt!
    if let Some(think_idx) = prompt_ids
        .iter()
        .rposition(|&id| id == crate::qwen4_chat::QWEN4_THINK_START)
    {
        if think_idx >= 64 && think_idx < prompt_ids.len() {
            checkpoint_cuts.push(think_idx);
        }
    }
    checkpoint_cuts.sort_unstable();
    checkpoint_cuts.dedup();

    let (ev_tx, ev_rx) = mpsc::channel::<TokEvent>();
    let trace_file_path = std::env::var("SMALLTIDE_TRACE_FILE").ok().filter(|s| !s.trim().is_empty());
    let mut trace_f: Option<std::fs::File> = trace_file_path.as_ref().and_then(|p| {
        std::fs::OpenOptions::new().create(true).append(true).open(p).ok()
    });
    if let Some(ref mut f) = trace_f {
        let tool_names: Vec<&str> = tools
            .iter()
            .filter_map(|t| {
                t.get("function")
                    .and_then(|fn_obj| fn_obj.get("name"))
                    .or_else(|| t.get("name"))
                    .and_then(|v| v.as_str())
            })
            .collect();
        let _ = writeln!(
            f,
            "\n==================== REQ created={created} stream={is_stream} prompt_tok={} max_tokens={} ({}) temp={temperature:.2} top_p={top_p:.2} top_k={top_k} tools={} ({tool_names:?}) ====================",
            prompt_ids.len(),
            max_tokens.max(1),
            if max_tokens_from_client { "client" } else { "default" },
            tools.len(),
        );
        let _ = f.flush();
    }
    let budget_str = match reasoning_budget {
        Some(b) => format!(" budget={b}"),
        None => String::new(),
    };
    eprintln!(
        "[qwen4-server] req stream={is_stream} prompt_tok={} max_tokens={} ({}) temp={temperature:.2} think_temp={thinking_temperature:.2}{budget_str} top_p={top_p:.2} top_k={top_k} stop={} up={:.1}s",
        prompt_ids.len(),
        max_tokens.max(1),
        if max_tokens_from_client { "client" } else { "default" },
        stop_strings.len(),
        uptime_s(),
    );
    if prompt_ids.is_empty() {
        let payload = serde_json::json!({
            "error": {
                "message": "empty prompt",
                "type": "invalid_request_error",
                "param": "messages",
                "code": "invalid_request_error"
            }
        })
        .to_string();
        write_http_json(&mut stream, "400 Bad Request", &payload);
        return;
    }
    if prompt_ids.len() + 2 > max_seq {
        let msg = format!(
            "This model's maximum context length is {max_seq} tokens. However, your messages resulted in {} tokens. Please reduce the length of the messages.",
            prompt_ids.len()
        );
        eprintln!(
            "[qwen4-server] rejected (400 context_length_exceeded): prompt={} > max_seq={max_seq}",
            prompt_ids.len()
        );
        let payload = serde_json::json!({
            "error": {
                "message": msg,
                "type": "invalid_request_error",
                "param": "messages",
                "code": "context_length_exceeded"
            }
        })
        .to_string();
        write_http_json(&mut stream, "400 Bad Request", &payload);
        return;
    }
    let job = ChatJob {
        prompt_ids,
        images,
        checkpoint_cuts,
        max_tokens: max_tokens.max(1),
        max_tokens_from_client,
        temperature,
        thinking_temperature,
        reasoning_budget,
        started_in_think: enc.started_in_think,
        top_p,
        top_k,
        repetition_penalty,
        cache_prompt,
        rng,
        tx: ev_tx,
        submitted_at: Instant::now(),
    };
    if msg_tx.send(ServerMsg::Job(job)).is_err() {
        write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"worker stopped"}"#);
        return;
    }

    let mut parser =
        Qwen4ResponseParser::new(enc.started_in_think, tools, enc.prefilled_tool_prefix);
    let mut stopper = StopMatcher::new(stop_strings);

    if is_stream {
        let hdr = format!(
            "HTTP/1.1 200 OK\r\n{CORS_HEADERS}Content-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
        );
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
        let emit_events = |stream: &mut TcpStream,
                           evs: Vec<Qwen4ParseEvent>,
                           stopper: &mut StopMatcher,
                           single_tool: bool|
         -> Result<bool, ()> {
            let mut should_stop = false;
            for ev in evs {
                match ev {
                    Qwen4ParseEvent::Reasoning(r) => {
                        let chunk = serde_json::json!({
                            "id": "chatcmpl-q4",
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": "qwen4-35b-a3b",
                            "choices": [{"index": 0, "delta": {"reasoning_content": r}, "finish_reason": null}]
                        });
                        if write!(stream, "data: {}\n\n", chunk).is_err() {
                            return Err(());
                        }
                    }
                    Qwen4ParseEvent::Content(c) => {
                        let (safe, stopped) = stopper.push(&c);
                        if !safe.is_empty() {
                            let chunk = serde_json::json!({
                                "id": "chatcmpl-q4",
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": "qwen4-35b-a3b",
                                "choices": [{"index": 0, "delta": {"content": safe}, "finish_reason": null}]
                            });
                            if write!(stream, "data: {}\n\n", chunk).is_err() {
                                return Err(());
                            }
                        }
                        if stopped {
                            should_stop = true;
                            break;
                        }
                    }
                    Qwen4ParseEvent::ToolCall {
                        index,
                        id,
                        name,
                        arguments,
                    } => {
                        let rem = stopper.finish();
                        if !rem.is_empty() {
                            let chunk = serde_json::json!({
                                "id": "chatcmpl-q4",
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": "qwen4-35b-a3b",
                                "choices": [{"index": 0, "delta": {"content": rem}, "finish_reason": null}]
                            });
                            if write!(stream, "data: {}\n\n", chunk).is_err() {
                                return Err(());
                            }
                        }
                        let chunk = serde_json::json!({
                            "id": "chatcmpl-q4",
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": "qwen4-35b-a3b",
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": index,
                                        "id": id,
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": arguments
                                        }
                                    }]
                                },
                                "finish_reason": null
                            }]
                        });
                        if write!(stream, "data: {}\n\n", chunk).is_err() {
                            return Err(());
                        }
                        if single_tool {
                            should_stop = true;
                            break;
                        }
                    }
                }
            }
            if stream.flush().is_err() {
                return Err(());
            }
            Ok(should_stop)
        };

        let mut prompt_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut prompt_ms = 0.0f64;
        let mut predicted_ms = 0.0f64;
        let mut draft_n = 0u64;
        let mut draft_n_accepted = 0u64;
        let mut t_first_tok: Option<Instant> = None;
        let mut finish_reason = "stop";
        let mut trace_utf8 = Utf8Stream::default();

        while let Ok(ev) = ev_rx.recv() {
            match ev {
                TokEvent::PrefillDone {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    prompt_ms: pm,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    prompt_ms = pm;
                }
                TokEvent::Token(tid) => {
                    if t_first_tok.is_none() {
                        t_first_tok = Some(Instant::now());
                    }
                    completion_tokens += 1;
                    if let Some(ref mut f) = trace_f {
                        if tid >= 248044 {
                            let rem = trace_utf8.finish();
                            if !rem.is_empty() {
                                let _ = f.write_all(rem.as_bytes());
                            }
                            let _ = write!(f, "<<TOK:{tid}>>");
                            let _ = f.flush();
                        } else {
                            let piece = trace_utf8.push(tok.token_bytes(tid));
                            if !piece.is_empty() {
                                let _ = f.write_all(piece.as_bytes());
                            }
                            if completion_tokens % 64 == 0 {
                                let _ = f.flush();
                            }
                        }
                    }
                    let evs = parser.feed(tid, tok.token_bytes(tid));
                    if let Some(ref mut f) = trace_f {
                        for e in &evs {
                            if let Qwen4ParseEvent::ToolCall { index, name, arguments, .. } = e {
                                let _ = writeln!(
                                    f,
                                    "\n[PARSED_TOOL_CALL idx={index} name={name} args_len={}]",
                                    arguments.len()
                                );
                                let _ = f.flush();
                            }
                        }
                    }
                    if !evs.is_empty() {
                        match emit_events(&mut stream, evs, &mut stopper, single_tool_call) {
                            Ok(true) => {
                                if let Some(t0) = t_first_tok {
                                    predicted_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                }
                                finish_reason = if parser.emitted_tool_calls > 0 {
                                    "tool_calls"
                                } else {
                                    "stop"
                                };
                                eprintln!(
                                    "[qwen4-server] sse early stop: reason={finish_reason} gen={completion_tokens}"
                                );
                                break;
                            }
                            Ok(false) => {}
                            Err(()) => {
                                eprintln!(
                                    "[qwen4-server] sse write failed (client closed) at gen={completion_tokens}"
                                );
                                if let Some(ref mut f) = trace_f {
                                    let _ = writeln!(f, "\n[END: sse write failed at gen={completion_tokens}]");
                                    let _ = f.flush();
                                }
                                return;
                            }
                        }
                    }
                }
                TokEvent::Done {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    completion_tokens: comp,
                    prompt_ms: pm,
                    predicted_ms: dm,
                    draft_n: dn,
                    draft_n_accepted: da,
                    finish_reason: fr,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    completion_tokens = comp;
                    prompt_ms = pm;
                    predicted_ms = dm;
                    draft_n = dn;
                    draft_n_accepted = da;
                    let tail = parser.finish();
                    if let Some(ref mut f) = trace_f {
                        let rem = trace_utf8.finish();
                        if !rem.is_empty() {
                            let _ = f.write_all(rem.as_bytes());
                        }
                        for e in &tail {
                            if let Qwen4ParseEvent::ToolCall { index, name, arguments, .. } = e {
                                let _ = writeln!(
                                    f,
                                    "\n[PARSED_TOOL_CALL_ON_FINISH idx={index} name={name} args_len={}]",
                                    arguments.len()
                                );
                            }
                        }
                        let _ = writeln!(
                            f,
                            "\n[END: finish_reason={fr} prompt={pt} cached={ct} gen={comp} emitted_tool_calls={}]",
                            parser.emitted_tool_calls
                        );
                        let _ = f.flush();
                    }
                    if !tail.is_empty() {
                        let _ = emit_events(&mut stream, tail, &mut stopper, false);
                    }
                    let rem = stopper.finish();
                    if !rem.is_empty() {
                        let chunk = serde_json::json!({
                            "id": "chatcmpl-q4",
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": "qwen4-35b-a3b",
                            "choices": [{"index": 0, "delta": {"content": rem}, "finish_reason": null}]
                        });
                        let _ = write!(stream, "data: {}\n\n", chunk);
                    }
                    finish_reason = if parser.emitted_tool_calls > 0 && fr != "length" {
                        "tool_calls"
                    } else {
                        fr
                    };
                    break;
                }
                TokEvent::Error(_) => {
                    let _ = stream.shutdown(Shutdown::Both);
                    return;
                }
            }
        }
        let timings = crate::server::build_timings_json(
            prompt_tokens,
            cached_tokens,
            prompt_ms,
            completion_tokens,
            completion_tokens.saturating_sub(1),
            predicted_ms,
            draft_n,
            draft_n_accepted,
            None,
        );
        let done = serde_json::json!({
            "id": "chatcmpl-q4",
            "object": "chat.completion.chunk",
            "created": created,
            "model": "qwen4-35b-a3b",
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "timings": timings,
        });
        let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", done);
        let _ = stream.flush();
        let _ = stream.shutdown(Shutdown::Both);
    } else {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls: Vec<serde_json::Value> = Vec::new();
        let mut prompt_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut prompt_ms = 0.0f64;
        let mut predicted_ms = 0.0f64;
        let mut draft_n = 0u64;
        let mut draft_n_accepted = 0u64;
        let mut t_first_tok: Option<Instant> = None;
        let mut finish_reason = "stop";

        let mut apply_events = |evs: Vec<Qwen4ParseEvent>, stopper: &mut StopMatcher| -> bool {
            for ev in evs {
                match ev {
                    Qwen4ParseEvent::Reasoning(r) => reasoning.push_str(&r),
                    Qwen4ParseEvent::Content(c) => {
                        let (safe, stopped) = stopper.push(&c);
                        content.push_str(&safe);
                        if stopped {
                            return true;
                        }
                    }
                    Qwen4ParseEvent::ToolCall {
                        id,
                        name,
                        arguments,
                        ..
                    } => {
                        content.push_str(&stopper.finish());
                        tool_calls.push(serde_json::json!({
                            "id": id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": arguments,
                            }
                        }));
                        if single_tool_call {
                            return true;
                        }
                    }
                }
            }
            false
        };

        while let Ok(ev) = ev_rx.recv() {
            match ev {
                TokEvent::PrefillDone {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    prompt_ms: pm,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    prompt_ms = pm;
                }
                TokEvent::Token(tid) => {
                    if t_first_tok.is_none() {
                        t_first_tok = Some(Instant::now());
                    }
                    completion_tokens += 1;
                    let evs = parser.feed(tid, tok.token_bytes(tid));
                    if !evs.is_empty() && apply_events(evs, &mut stopper) {
                        if let Some(t0) = t_first_tok {
                            predicted_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        }
                        finish_reason = if !tool_calls.is_empty() {
                            "tool_calls"
                        } else {
                            "stop"
                        };
                        break;
                    }
                }
                TokEvent::Done {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    completion_tokens: comp,
                    prompt_ms: pm,
                    predicted_ms: dm,
                    draft_n: dn,
                    draft_n_accepted: da,
                    finish_reason: fr,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    completion_tokens = comp;
                    prompt_ms = pm;
                    predicted_ms = dm;
                    draft_n = dn;
                    draft_n_accepted = da;
                    let tail = parser.finish();
                    if !tail.is_empty() {
                        apply_events(tail, &mut stopper);
                    }
                    content.push_str(&stopper.finish());
                    finish_reason = if !tool_calls.is_empty() && fr != "length" {
                        "tool_calls"
                    } else {
                        fr
                    };
                    break;
                }
                TokEvent::Error(e) => {
                    let payload = serde_json::json!({"error": e}).to_string();
                    write_http_json(&mut stream, "500 Internal Server Error", &payload);
                    return;
                }
            }
        }
        let mut msg = serde_json::json!({
            "role": "assistant",
            "content": if content.is_empty() && !tool_calls.is_empty() {
                serde_json::Value::Null
            } else {
                serde_json::Value::String(content)
            }
        });
        if !reasoning.is_empty() {
            msg["reasoning_content"] = serde_json::Value::String(reasoning);
        }
        if !tool_calls.is_empty() {
            msg["tool_calls"] = serde_json::Value::Array(tool_calls);
        }
        let timings = crate::server::build_timings_json(
            prompt_tokens,
            cached_tokens,
            prompt_ms,
            completion_tokens,
            completion_tokens.saturating_sub(1),
            predicted_ms,
            draft_n,
            draft_n_accepted,
            None,
        );
        let payload = serde_json::json!({
            "id": "chatcmpl-q4",
            "object": "chat.completion",
            "created": created,
            "model": "qwen4-35b-a3b",
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "timings": timings,
        })
        .to_string();
        write_http_json(&mut stream, "200 OK", &payload);
    }
}

fn extract_image_bytes(part: &serde_json::Value) -> Result<Vec<u8>, String> {
    if let Some(u) = part.get("image_url").and_then(|v| {
        v.as_str()
            .or_else(|| v.get("url").and_then(|x| x.as_str()))
    }) {
        return load_image_url(u);
    }
    if let Some(u) = part
        .get("url")
        .or_else(|| part.get("image"))
        .and_then(|v| v.as_str())
    {
        return load_image_url(u);
    }
    if let Some(src) = part.get("source") {
        if let Some(data) = src.get("data").and_then(|v| v.as_str()) {
            return crate::image::b64(data);
        }
        if let Some(u) = src.get("url").and_then(|v| v.as_str()) {
            return load_image_url(u);
        }
    }
    Err("image part missing image_url / data".into())
}

fn extract_reasoning_text(val: &serde_json::Value) -> Option<String> {
    match val {
        serde_json::Value::Null => None,
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                if let Some(s) = item.as_str() {
                    out.push_str(s);
                } else if let Some(s) = item.get("text").and_then(|v| v.as_str()) {
                    out.push_str(s);
                } else {
                    out.push_str(&item.to_string());
                }
            }
            Some(out)
        }
        other => Some(other.to_string()),
    }
}

fn parse_messages_and_images(
    json: &serde_json::Value,
    vision_enabled: bool,
    vision_max_tokens: usize,
) -> Result<(Vec<Qwen4ChatMessage>, Vec<PreparedImage>), String> {
    let mut messages = Vec::new();
    let mut images = Vec::new();
    let Some(arr) = json.get("messages").and_then(|v| v.as_array()) else {
        return Ok((messages, images));
    };
    for m in arr {
        let role = m
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("user")
            .to_string();
        let reasoning_content = m
            .get("reasoning_content")
            .or_else(|| m.get("reasoning"))
            .and_then(extract_reasoning_text);
        let tool_call_id = m
            .get("tool_call_id")
            .or_else(|| m.get("id"))
            .and_then(|v| match v {
                serde_json::Value::String(s) => Some(s.clone()),
                serde_json::Value::Null => None,
                other => Some(other.to_string()),
            });
        let mut tool_calls = Vec::new();
        if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
            for tc in tcs {
                let id = tc.get("id").and_then(|v| match v {
                    serde_json::Value::String(s) => Some(s.clone()),
                    serde_json::Value::Null => None,
                    other => Some(other.to_string()),
                });
                let (name, arguments) = if let Some(f) = tc.get("function") {
                    (
                        f.get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                        f.get("arguments")
                            .cloned()
                            .unwrap_or(serde_json::Value::Null),
                    )
                } else {
                    (
                        tc.get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                        tc.get("arguments")
                            .cloned()
                            .unwrap_or(serde_json::Value::Null),
                    )
                };
                if !name.is_empty() {
                    tool_calls.push(Qwen4ToolCall {
                        id,
                        name,
                        arguments,
                    });
                }
            }
        }
        match m.get("content") {
            Some(serde_json::Value::String(s)) => {
                messages.push(Qwen4ChatMessage {
                    role,
                    content: s.clone(),
                    parts: Vec::new(),
                    reasoning_content,
                    tool_calls,
                    tool_call_id,
                });
            }
            Some(serde_json::Value::Array(items)) => {
                let mut parts = Vec::with_capacity(items.len());
                for item in items {
                    if let Some(s) = item.as_str() {
                        parts.push(Qwen4ContentPart::Text(s.to_string()));
                        continue;
                    }
                    let ty = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    match ty {
                        "text" | "input_text" => {
                            let s = item
                                .get("text")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            parts.push(Qwen4ContentPart::Text(s));
                        }
                        "image_url" | "image" | "input_image" => {
                            if !vision_enabled {
                                return Err("vision is disabled on this server".into());
                            }
                            let bytes = extract_image_bytes(item)?;
                            let prep = prepare_qwen4(&bytes, vision_max_tokens)?;
                            images.push(prep);
                            parts.push(Qwen4ContentPart::Image);
                        }
                        _ => {
                            if let Some(s) = item.get("text").and_then(|v| v.as_str()) {
                                parts.push(Qwen4ContentPart::Text(s.to_string()));
                            }
                        }
                    }
                }
                messages.push(Qwen4ChatMessage {
                    role,
                    content: String::new(),
                    parts,
                    reasoning_content,
                    tool_calls,
                    tool_call_id,
                });
            }
            Some(serde_json::Value::Null) | None => {
                messages.push(Qwen4ChatMessage {
                    role,
                    content: String::new(),
                    parts: Vec::new(),
                    reasoning_content,
                    tool_calls,
                    tool_call_id,
                });
            }
            Some(other) => {
                messages.push(Qwen4ChatMessage {
                    role,
                    content: other.to_string(),
                    parts: Vec::new(),
                    reasoning_content,
                    tool_calls,
                    tool_call_id,
                });
            }
        }
    }
    Ok((messages, images))
}

/// Expands each `QWEN4_IMAGE_PAD` placeholder into `im.tokens()` synthetic digest-keyed IDs
/// (`bit 31 = 1`) so live & parked prefix caches hit on repeated images and miss on distinct
/// same-size images; returns `(expanded_prompt_ids, [(start_pos, PreparedImage)])`.
fn expand_qwen4_images(
    raw_ids: Vec<u32>,
    images: Vec<PreparedImage>,
) -> (Vec<u32>, Vec<(usize, PreparedImage)>) {
    if images.is_empty() {
        return (raw_ids, Vec::new());
    }
    let extra: usize = images.iter().map(|im| im.tokens()).sum();
    let mut out = Vec::with_capacity(raw_ids.len() + extra);
    let mut placed = Vec::with_capacity(images.len());
    let mut it = images.into_iter();
    for id in raw_ids {
        if id == QWEN4_IMAGE_PAD {
            if let Some(im) = it.next() {
                let start = out.len();
                let n = im.tokens();
                let lo = im.digest as u64;
                let hi = (im.digest >> 64) as u64;
                for j in 0..n {
                    let mut h = lo
                        ^ hi.rotate_left(17)
                        ^ (j as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                    h ^= h >> 30;
                    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    out.push(0x8000_0000u32 | ((h as u32) & 0x7FFF_FFFFu32));
                }
                placed.push((start, im));
                continue;
            }
        }
        out.push(id);
    }
    (out, placed)
}

fn format_tide_stats<B: ComputeBackend>(
    engine: &Qwen4Engine<B>,
    pstats: &PrefixStats,
    parked: &ParkedConvPool<Qwen4PrefixCheckpoint, Qwen4KvSnapshot>,
) -> String {
    let ps = &engine.pager.stats;
    let tot = ps.vram_hits + ps.ram_rescues + ps.nvme_rescues + ps.rescues_skipped;
    let hit_pct = if tot > 0 {
        100.0 * ps.vram_hits as f64 / tot as f64
    } else {
        100.0
    };
    let rescues = ps.ram_rescues + ps.nvme_rescues;
    let bytes_xferred = rescues * engine.pager.slab_bytes as u64;
    let st = &engine.spec_stats;
    let steps = st.steps.max(1) as f64;
    let wt_total = if ps.routed_weight_total > 0.0 {
        ps.routed_weight_total
    } else {
        tot as f64
    };
    let vp = engine.vram_pressure_stats();
    serde_json::json!({
        "vram_hit_rate_pct": hit_pct,
        "prelude_hit_rate_pct": hit_pct,
        "loop_core_hit_rate_pct": hit_pct,
        "coda_hit_rate_pct": hit_pct,
        "routed_weight_total": wt_total,
        "routed_weight_skipped": ps.routed_weight_skipped,
        "rescues_skipped": ps.rescues_skipped,
        "stage1_sync_rescues": rescues,
        "stage1_bytes_transferred": bytes_xferred,
        "stage2_disk_reads": ps.nvme_rescues,
        "rescue_disk_reads": ps.nvme_rescues,
        "lanes": engine.num_lanes(),
        "max_seq": engine.max_seq(),
        "kv_pool_tokens": engine.kv_pool_tokens(),
        "kv_elastic": engine.is_kv_elastic(),
        "kv_expanded": engine.kv_is_expanded(),
        "vram_resident_experts": engine.pager.vram_cap,
        "total_experts": ps.total_experts,
        "vram_pressure": {
            "enabled": vp.enabled,
            "baseline_pool_slots": vp.baseline_pool_slots,
            "current_pool_slots": vp.current_pool_slots,
            "yielded_slots": vp.yielded_slots,
            "shrinks": vp.shrinks,
            "regrows": vp.regrows,
            "usage_mib": vp.last_usage_mib,
            "budget_mib": vp.last_budget_mib,
        },
        "prefix_cache": {
            "live_hits": pstats.live_hits,
            "park_hits": pstats.park_hits,
            "misses": pstats.misses,
            "cached_tokens_total": pstats.cached_tokens_total,
            "parked_convs": parked.entries.len(),
            "parked_mib": parked.total_bytes() as f64 / (1024.0 * 1024.0),
        },
        "last_req": {
            "spec_steps": st.steps,
            "tokens_per_step": st.avg_accept_len(),
            "draft_ms": st.draft_ms / steps,
            "verify_ms": st.verify_ms / steps,
        }
    })
    .to_string()
}

fn park_lane_if_eligible<B: ComputeBackend>(
    engine: &Qwen4Engine<B>,
    lane: usize,
    lm: &mut LanePrefixState<Qwen4PrefixCheckpoint>,
    parked: &mut ParkedConvPool<Qwen4PrefixCheckpoint, Qwen4KvSnapshot>,
    max_checkpoints: usize,
) {
    if !lm.cacheable || lm.cached_tokens.len() < parked.min_tokens || parked.budget_bytes == 0 {
        return;
    }
    let pos = engine.lane_pos(lane);
    if pos == 0 || pos != lm.cached_tokens.len() {
        return;
    }
    if lm.checkpoints.last().map_or(0, |c| c.pos) < pos {
        if let Ok(cp) = engine.capture_checkpoint_lane(lane, lm.cached_tokens.clone(), None) {
            lm.store_checkpoint(cp, max_checkpoints);
        }
    }
    if lm.checkpoints.is_empty() {
        return;
    }
    if let Ok(kv) = engine.capture_kv_snapshot_lane(lane) {
        let cp_bytes: usize = lm.checkpoints.iter().map(|c| c.host_bytes()).sum();
        let bytes = kv.host_bytes() + cp_bytes + lm.cached_tokens.len() * 4;
        let conv = ParkedConv {
            tokens: std::mem::take(&mut lm.cached_tokens),
            checkpoints: std::mem::take(&mut lm.checkpoints),
            kv,
            prompt_end: lm.live_prompt_end,
            resumes: lm.live_resumes,
            cache_salt: None,
            tick: 0,
            bytes,
        };
        let (kept, evicted) = parked.insert(conv);
        if kept {
            eprintln!(
                "[qwen4-prefix] Parked lane {lane} ({pos} tok, {:.1} MiB; pool={}/{} convs, {:.1} MiB, evicted={evicted})",
                bytes as f64 / (1024.0 * 1024.0),
                parked.entries.len(),
                parked.max_convs,
                parked.total_bytes() as f64 / (1024.0 * 1024.0),
            );
        }
    }
}

const KV_DECODE_HEADROOM_PAGES: usize = 32; // 2,048 tokens of decode headroom per concurrent active lane

/// Returns `true` if a queued request requiring `job_prompt_pages` KV pages fits alongside already-active
/// lanes inside `kv_pool_max_pages`. Always returns `true` when `active_count == 0` so a single request
/// up to `max_seq` can never deadlock waiting for KV capacity.
fn kv_admission_fits(
    active_count: usize,
    active_committed_pages: usize,
    job_prompt_pages: usize,
    decode_headroom_pages: usize,
    kv_pool_max_pages: usize,
) -> bool {
    if active_count == 0 {
        return true;
    }
    active_committed_pages
        .saturating_add(job_prompt_pages)
        .saturating_add(decode_headroom_pages)
        <= kv_pool_max_pages
}

/// Evicts (and parks to host RAM if prefix caching is enabled) idle sibling lanes LRU-first until
/// `needed_additional` KV pages are available in `engine.kv_pool` (including elastic KV growth).
#[allow(clippy::too_many_arguments)]
fn reclaim_idle_kv_pages<B: ComputeBackend>(
    engine: &mut Qwen4Engine<B>,
    active: &[Option<ActiveJob>],
    lane_meta: &mut [LanePrefixState<Qwen4PrefixCheckpoint>],
    parked: &mut ParkedConvPool<Qwen4PrefixCheckpoint, Qwen4KvSnapshot>,
    prefix_cache_enabled: bool,
    max_checkpoints: usize,
    protected_lane: Option<usize>,
    needed_additional: usize,
) {
    if needed_additional <= engine.kv_pool.free_page_count() + engine.elastic_kv_growable_pages() {
        return;
    }
    let mut idle_others: Vec<usize> = (0..engine.lanes.len())
        .filter(|&l| {
            Some(l) != protected_lane && active[l].is_none() && !engine.lanes[l].pages.is_empty()
        })
        .collect();
    idle_others.sort_by_key(|&l| lane_meta[l].last_used_tick);
    for other in idle_others {
        if needed_additional
            <= engine.kv_pool.free_page_count() + engine.elastic_kv_growable_pages()
        {
            break;
        }
        let freed_tok = engine.lane_pos(other);
        if prefix_cache_enabled {
            park_lane_if_eligible(
                engine,
                other,
                &mut lane_meta[other],
                parked,
                max_checkpoints,
            );
        }
        let _ = engine.reset_lane(other);
        lane_meta[other].clear();
        if freed_tok > 0 {
            eprintln!(
                "[qwen4-kv] Reclaimed idle lane {other} ({freed_tok} tok) for KV page demand (free={} pages)",
                engine.kv_pool.free_page_count()
            );
        }
    }
}

fn run_qwen4_serve_with<B: ComputeBackend>(
    backend: Arc<B>,
    ecfg: Qwen4EngineConfig,
    tok: smalltide_io::tokenizer::BpeTokenizer,
    host: &str,
    port: u16,
    mut host_job: Option<Qwen4HostJob<B>>,
) {
    let _ = uptime_s(); // `up=` counts from here (before the model load)
    let model_dir = ecfg.model_dir.clone();
    let mut ecfg = ecfg;
    // `serve` learns & persists routing priors (`tide_priors.json`) by default unless SMALLTIDE_PRIORS_UPDATE=0.
    if std::env::var_os("SMALLTIDE_PRIORS_UPDATE").is_none() {
        ecfg.pager.priors_update = true;
    }
    let mut engine = Qwen4Engine::load(backend, ecfg).expect("load Qwen4Engine");
    let periodic_rebalance_swaps: usize = std::env::var("SMALLTIDE_PERIODIC_REBALANCE_SWAPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let mut decode_steps_since_rebalance: usize = 0;
    let n_lanes = engine.num_lanes();
    let max_seq = engine.max_seq();

    let vision_on = std::env::var("SMALLTIDE_VISION")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    let vision_max_tokens: usize = std::env::var("SMALLTIDE_VISION_MAX_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1536);
    let vision_tower: Option<Qwen4VisionTower> = if vision_on {
        match Qwen4VisionTower::open(&model_dir, engine.cfg.hidden_size) {
            Ok(vt) => {
                eprintln!(
                    "[qwen4-vision] Offloaded 27L BF16 ViT ready (0 MiB VRAM at rest, max_tokens={vision_max_tokens})"
                );
                Some(vt)
            }
            Err(e) => {
                eprintln!("[qwen4-vision] Vision tower unavailable ({e}); text-only mode");
                None
            }
        }
    } else {
        None
    };
    let vision_enabled = vision_tower.is_some();

    let prefix_cache_on = std::env::var("SMALLTIDE_PREFIX_CACHE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    let cache_mib: usize = std::env::var("SMALLTIDE_PREFIX_CACHE_MIB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let cache_convs: usize = std::env::var("SMALLTIDE_PREFIX_CACHE_CONVS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let park_min_tok: usize = std::env::var("SMALLTIDE_PREFIX_CACHE_MIN_TOK")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(256);
    let max_checkpoints: usize = std::env::var("SMALLTIDE_PREFIX_CHECKPOINTS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);

    let mut parked: ParkedConvPool<Qwen4PrefixCheckpoint, Qwen4KvSnapshot> =
        ParkedConvPool::new(cache_mib * 1024 * 1024, cache_convs, park_min_tok);
    let mut pstats = PrefixStats::default();
    let stats_json = Arc::new(Mutex::new(format_tide_stats(&engine, &pstats, &parked)));

    let listener = TcpListener::bind((host, port)).expect("bind HTTP listener");
    eprintln!(
        "[qwen4-server] Listening on http://{host}:{port} (lanes={n_lanes}, max_seq={max_seq}, kv_pool={}, vision={vision_enabled}, prefix_cache={prefix_cache_on} [{cache_mib} MiB / {cache_convs} convs])",
        engine.kv_pool_tokens(),
    );
    eprintln!("  GET  http://127.0.0.1:{port}/chat");
    eprintln!("  GET  http://127.0.0.1:{port}/expert-map");
    eprintln!("  GET  http://127.0.0.1:{port}/health");
    eprintln!("  GET  http://127.0.0.1:{port}/v1/models");
    eprintln!("  POST http://127.0.0.1:{port}/v1/completions");
    eprintln!("  POST http://127.0.0.1:{port}/v1/chat/completions");
    eprintln!("  GET  http://127.0.0.1:{port}/v1/tide/stats");
    eprintln!("  POST http://127.0.0.1:{port}/v1/tide/config");
    eprintln!("  POST http://127.0.0.1:{port}/v1/overlay/reload");

    let (msg_tx, msg_rx) = mpsc::channel::<ServerMsg>();
    let tok_arc = Arc::new(tok);
    let tok_worker = Arc::clone(&tok_arc);
    let stats_clone = Arc::clone(&stats_json);
    std::thread::spawn(move || {
        for incoming in listener.incoming() {
            let Ok(stream) = incoming else { continue };
            let t = Arc::clone(&tok_arc);
            let tx = msg_tx.clone();
            let st = Arc::clone(&stats_clone);
            std::thread::spawn(move || {
                handle_http_client(stream, t, tx, st, vision_enabled, vision_max_tokens, max_seq)
            });
        }
    });

    let mut pending: VecDeque<ChatJob> = VecDeque::new();
    let mut active: Vec<Option<ActiveJob>> = (0..n_lanes).map(|_| None).collect();
    let mut lane_meta: Vec<LanePrefixState<Qwen4PrefixCheckpoint>> =
        (0..n_lanes).map(|_| LanePrefixState::default()).collect();
    let mut tick: u64 = 0;
    let mut rebalanced_since_work = true;
    let mut use_dflash = engine.dflash2.is_some() || engine.mtp.is_some();
    let mut prefix_cache_enabled = prefix_cache_on;
    let mut last_map_poll: Option<Instant> = None;
    let mut last_prefill_info: Option<(usize, f64, f64)> = None;
    let mut decoded_tokens_total: u64 = 0;
    let idle_shrink_secs: u64 = std::env::var("SMALLTIDE_KV_IDLE_SHRINK_SECS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(300);
    let mut idle_since: Option<Instant> = None;
    let mut last_kv_defer_log: Option<Instant> = None;
    let mut pending_reload: Option<(Option<String>, mpsc::Sender<String>)> = None;
    // Host job waiting for all lanes to drain (held in a `RefCell` so `handle_admin` can queue it).
    let pending_host_job: std::cell::RefCell<Option<(String, mpsc::Sender<String>)>> =
        std::cell::RefCell::new(None);
    let host_job_enabled = host_job.is_some();
    if host_job_enabled {
        eprintln!("  POST http://127.0.0.1:{port}/v1/host/job   (host job on the live engine, e.g. `tsuki dream --server`)");
    }

    let handle_admin = |msg: ServerMsg,
                            engine: &mut Qwen4Engine<B>,
                            pending: &mut VecDeque<ChatJob>,
                            active: &[Option<ActiveJob>],
                            use_dflash: &mut bool,
                            prefix_cache_enabled: &mut bool,
                            last_map_poll: &mut Option<Instant>,
                            last_prefill_info: Option<(usize, f64, f64)>,
                            decoded_tokens_total: u64,
                            pending_reload: &mut Option<(Option<String>, mpsc::Sender<String>)>| {
        match msg {
            ServerMsg::Job(j) => pending.push_back(j),
            ServerMsg::ExpertMap {
                ask,
                include_text,
                reply,
            } => {
                *last_map_poll = Some(Instant::now());
                engine.set_watch_routes(true);
                let busy = !pending.is_empty() || active.iter().any(|a| a.is_some());
                let m = engine.expert_map(busy, ask.since, ask.events_since);
                let text = |id: u32| tok_worker.decode(&[id]);
                let mut v = crate::expert_map::json(
                    &m,
                    "qwen4-35b-a3b",
                    "qwen4",
                    &ask,
                    include_text.then_some(&text as &dyn Fn(u32) -> String),
                );
                v["decoded_tokens"] = serde_json::json!(decoded_tokens_total);
                if let Some((toks, tps, pure_tps)) = last_prefill_info {
                    v["prefill"] = serde_json::json!({
                        "tokens": toks,
                        "tok_s": tps,
                        "pure_tok_s": pure_tps
                    });
                }
                let _ = reply.send(v.to_string());
            }
            ServerMsg::TideConfig { req, reply } => {
                if let Some(b) = req.get("dflash2").and_then(|v| v.as_bool()) {
                    *use_dflash = b && (engine.dflash2.is_some() || engine.mtp.is_some());
                }
                if let Some(b) = req.get("prefix_cache").and_then(|v| v.as_bool()) {
                    *prefix_cache_enabled = b;
                }
                let mut rebalanced = 0usize;
                if req.get("rebalance").and_then(|v| v.as_bool()).unwrap_or(false)
                    && !engine.pager.all_resident
                {
                    let swaps = req
                        .get("max_swaps")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(64) as usize;
                    if let Ok(rep) = engine.adaptive_rebalance(swaps) {
                        rebalanced = rep.promoted;
                    }
                }
                let resp = serde_json::json!({
                    "ok": true,
                    "dflash2": *use_dflash,
                    "prefix_cache": *prefix_cache_enabled,
                    "rebalanced": rebalanced,
                    "lanes": n_lanes,
                    "max_seq": max_seq,
                })
                .to_string();
                let _ = reply.send(resp);
            }
            ServerMsg::ReloadOverlay { overlay, reply } => {
                if let Some((_, old_reply)) = pending_reload.replace((overlay, reply)) {
                    let _ = old_reply.send(r#"{"ok":false,"error":"superseded by newer reload request"}"#.to_string());
                }
            }
            ServerMsg::HostJob { body, reply } => {
                let is_probe = serde_json::from_str::<serde_json::Value>(&body)
                    .ok()
                    .and_then(|v| v.get("probe").and_then(|p| p.as_bool()))
                    .unwrap_or(false);
                if !host_job_enabled {
                    let _ = reply.send(
                        r#"{"ok":false,"host_job":false,"error":"this server has no host job handler (start it with `tsuki serve`)"}"#
                            .to_string(),
                    );
                } else if is_probe {
                    let _ = reply.send(
                        serde_json::json!({
                            "ok": true,
                            "host_job": true,
                            "busy": pending_host_job.borrow().is_some(),
                            "model_dir": std::fs::canonicalize(&model_dir).unwrap_or_else(|_| model_dir.clone()).to_string_lossy(),
                            "lanes": n_lanes,
                            "max_seq": max_seq,
                        })
                        .to_string(),
                    );
                } else if pending_host_job.borrow().is_some() {
                    let _ = reply.send(r#"{"ok":false,"error":"another host job is already queued"}"#.to_string());
                } else {
                    *pending_host_job.borrow_mut() = Some((body, reply));
                }
            }
        }
    };

    loop {
        // Auto-disable live route capture when `/expert-map` hasn't polled in 10s (0 overhead!).
        if let Some(t_poll) = last_map_poll {
            if t_poll.elapsed() > std::time::Duration::from_secs(10) {
                engine.set_watch_routes(false);
                last_map_poll = None;
            }
        }

        // 1. Drain newly arrived HTTP requests & admin queries (blocking when completely idle).
        let any_active = active.iter().any(|a| a.is_some());
        if !any_active && pending.is_empty() && pending_reload.is_none() && pending_host_job.borrow().is_none() {
            if !rebalanced_since_work && !engine.pager.all_resident {
                match engine.adaptive_rebalance(256) {
                    Ok(rep) if rep.promoted > 0 => {
                        eprintln!(
                            "[qwen4-tide] Rebalanced +{} experts ({} ram, {} nvme) in {:.1} ms up={:.1}s",
                            rep.promoted, rep.from_ram, rep.from_nvme, rep.elapsed_ms, uptime_s()
                        );
                    }
                    Ok(_) => {}
                    Err(e) => {
                        eprintln!("[qwen4-tide] idle rebalance failed: {e} up={:.1}s", uptime_s());
                        exit_if_gpu_context_lost(&e.to_string());
                    }
                }
                rebalanced_since_work = true;
            }
            match engine.maybe_adapt_vram_pressure(true) {
                Ok(_) => {
                    *stats_json.lock().unwrap() = format_tide_stats(&engine, &pstats, &parked);
                }
                Err(e) => {
                    eprintln!("[qwen4-pressure] idle adapt failed: {e}");
                    exit_if_gpu_context_lost(&e.to_string());
                }
            }
            if idle_shrink_secs > 0 && engine.kv_is_expanded() {
                let since = *idle_since.get_or_insert_with(Instant::now);
                let full_wait = std::time::Duration::from_secs(idle_shrink_secs)
                    .saturating_sub(since.elapsed());
                let wait = if engine.vram_pressure_enabled() {
                    full_wait.min(std::time::Duration::from_secs(2))
                } else {
                    full_wait
                };
                let timed_out = if full_wait.is_zero() {
                    true
                } else {
                    match msg_rx.recv_timeout(wait) {
                        Ok(m) => {
                            handle_admin(
                                m,
                                &mut engine,
                                &mut pending,
                                &active,
                                &mut use_dflash,
                                &mut prefix_cache_enabled,
                                &mut last_map_poll,
                                last_prefill_info,
                                decoded_tokens_total,
                                &mut pending_reload,
                            );
                            false
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            since.elapsed() >= std::time::Duration::from_secs(idle_shrink_secs)
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                };
                if timed_out {
                    while let Ok(m) = msg_rx.try_recv() {
                        handle_admin(
                            m,
                            &mut engine,
                            &mut pending,
                            &active,
                            &mut use_dflash,
                            &mut prefix_cache_enabled,
                            &mut last_map_poll,
                            last_prefill_info,
                            decoded_tokens_total,
                            &mut pending_reload,
                        );
                    }
                    if pending.is_empty() {
                        let mut blocking = engine.kv_lanes_blocking_shrink();
                        blocking.sort_by_key(|&l| lane_meta[l].last_used_tick);
                        for l in blocking {
                            let pos = engine.lane_pos(l);
                            if prefix_cache_enabled {
                                park_lane_if_eligible(
                                    &engine,
                                    l,
                                    &mut lane_meta[l],
                                    &mut parked,
                                    max_checkpoints,
                                );
                            }
                            let _ = engine.reset_lane(l);
                            lane_meta[l].clear();
                            if pos > 0 {
                                eprintln!(
                                    "[qwen4-kv-elastic] idle shrink: released lane {l} ({pos} tokens)"
                                );
                            }
                        }
                        match engine.maybe_shrink_kv_pool() {
                            Ok(true) => {
                                *stats_json.lock().unwrap() =
                                    format_tide_stats(&engine, &pstats, &parked);
                            }
                            Ok(false) => {}
                            Err(e) => {
                                eprintln!("[qwen4-kv-elastic] idle shrink failed: {e}");
                                exit_if_gpu_context_lost(&e.to_string());
                            }
                        }
                        idle_since = Some(Instant::now());
                        continue;
                    }
                } else if pending.is_empty() {
                    continue;
                }
            } else {
                idle_since = None;
                let recv_res = if engine.vram_pressure_enabled() {
                    match msg_rx.recv_timeout(std::time::Duration::from_secs(2)) {
                        Ok(m) => Some(m),
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                } else {
                    match msg_rx.recv() {
                        Ok(m) => Some(m),
                        Err(_) => break,
                    }
                };
                if let Some(m) = recv_res {
                    handle_admin(
                        m,
                        &mut engine,
                        &mut pending,
                        &active,
                        &mut use_dflash,
                        &mut prefix_cache_enabled,
                        &mut last_map_poll,
                        last_prefill_info,
                        decoded_tokens_total,
                        &mut pending_reload,
                    );
                }
            }
        } else {
            idle_since = None;
            match engine.maybe_adapt_vram_pressure(false) {
                Ok(true) => {
                    *stats_json.lock().unwrap() = format_tide_stats(&engine, &pstats, &parked);
                }
                Ok(false) => {}
                Err(e) => {
                    eprintln!("[qwen4-pressure] active adapt failed: {e}");
                    exit_if_gpu_context_lost(&e.to_string());
                }
            }
        }
        while let Ok(m) = msg_rx.try_recv() {
            handle_admin(
                m,
                &mut engine,
                &mut pending,
                &active,
                &mut use_dflash,
                &mut prefix_cache_enabled,
                &mut last_map_poll,
                last_prefill_info,
                decoded_tokens_total,
                &mut pending_reload,
            );
        }

        // 1.5. Execute pending hot overlay reload atomically once all active lanes finish (0% downtime!)
        if pending_reload.is_some() && active.iter().all(|a| a.is_none()) {
            let (overlay_spec, reply) = pending_reload.take().unwrap();
            let resp = match engine.reload_overlay(overlay_spec.as_deref()) {
                Ok(rep) => {
                    for lm in &mut lane_meta {
                        lm.clear();
                    }
                    parked = ParkedConvPool::new(cache_mib * 1024 * 1024, cache_convs, park_min_tok);
                    serde_json::json!({
                        "ok": true,
                        "overlay_path": rep.overlay_path,
                        "applied": rep.applied,
                        "total_keys": rep.total_keys,
                        "reloaded_targets": rep.reloaded_targets,
                        "elapsed_ms": rep.elapsed_ms.round(),
                    })
                    .to_string()
                }
                Err(e) => serde_json::json!({
                    "ok": false,
                    "error": format!("{e}"),
                })
                .to_string(),
            };
            let _ = reply.send(resp);
        }

        // 1.6. Run a queued host job (e.g. a Tsuki dream) with exclusive use of the live engine once
        //      all active lanes finish. It borrows the server's dense weights, expert pool, pager and
        //      KV pool, so it needs no second copy of the model. Requests arriving meanwhile queue.
        if pending_reload.is_none()
            && pending_host_job.borrow().is_some()
            && active.iter().all(|a| a.is_none())
        {
            let (body, reply) = pending_host_job.borrow_mut().take().unwrap();
            // The job reuses the lanes' KV state: drop parked prefix caches like an overlay reload does.
            for lm in &mut lane_meta {
                lm.clear();
            }
            parked = ParkedConvPool::new(cache_mib * 1024 * 1024, cache_convs, park_min_tok);
            let t_job = Instant::now();
            eprintln!("[qwen4-host] Host job started on the live engine (new requests queue until it finishes)");
            let resp = match host_job.as_mut() {
                Some(job) => job(&mut engine, &body),
                None => r#"{"ok":false,"error":"no host job handler"}"#.to_string(),
            };
            for lm in &mut lane_meta {
                lm.clear();
            }
            eprintln!(
                "[qwen4-host] Host job finished in {:.1}s; serving resumes ({} queued request(s))",
                t_job.elapsed().as_secs_f64(),
                pending.len()
            );
            let _ = reply.send(resp);
        }

        // 2. Admit pending requests into idle lanes using common paged prefix cache!
        while pending_reload.is_none() && pending_host_job.borrow().is_none() && !pending.is_empty() {
            let lane_busy: Vec<bool> = active.iter().map(|a| a.is_some()).collect();
            if lane_busy.iter().all(|&b| b) {
                break;
            }
            // KV pool admission backpressure: if another lane is already active and admitting the
            // next queued prompt would exceed the shared KV pool capacity (even after reclaiming all
            // idle lanes), defer cleanly in FIFO order instead of exhausting KV mid-prefill/decode!
            {
                let active_count = lane_busy.iter().filter(|&&b| b).count();
                if active_count > 0 {
                    let mut active_committed_pages = 0usize;
                    for (l, slot) in active.iter().enumerate() {
                        if let Some(ref act) = slot {
                            let cur_pages = engine.lanes[l].pages.len();
                            let need_pages = match act.phase {
                                LanePhase::Prefill { .. } => cur_pages
                                    .max(act.job.prompt_ids.len().min(max_seq).div_ceil(64)),
                                LanePhase::Decode { .. } => cur_pages,
                            };
                            active_committed_pages = active_committed_pages
                                .saturating_add(need_pages)
                                .saturating_add(KV_DECODE_HEADROOM_PAGES);
                        }
                    }
                    let front_len = pending.front().unwrap().prompt_ids.len();
                    if front_len > 0 && front_len + 2 <= max_seq {
                        let job_prompt_pages = front_len.div_ceil(64);
                        let pool_max_pages = engine.kv_pool_max_pages();
                        if !kv_admission_fits(
                            active_count,
                            active_committed_pages,
                            job_prompt_pages,
                            KV_DECODE_HEADROOM_PAGES,
                            pool_max_pages,
                        ) {
                            let should_log = last_kv_defer_log.map_or(true, |t| {
                                t.elapsed() >= std::time::Duration::from_secs(10)
                            });
                            if should_log {
                                eprintln!(
                                    "[qwen4-kv] Deferring queued prompt ({front_len} tok = {job_prompt_pages} pages): active lanes hold {active_committed_pages}/{pool_max_pages} pages (pool={} tok)",
                                    pool_max_pages * 64,
                                );
                                last_kv_defer_log = Some(Instant::now());
                            }
                            break;
                        }
                    }
                }
            }
            let job = pending.pop_front().unwrap();
            if job.prompt_ids.is_empty() {
                let _ = job.tx.send(TokEvent::Error("empty prompt".into()));
                continue;
            }
            if job.prompt_ids.len() + 2 > max_seq {
                let _ = job.tx.send(TokEvent::Error(format!(
                    "prompt {} exceeds max_seq {}",
                    job.prompt_ids.len(),
                    max_seq
                )));
                continue;
            }
            tick += 1;
            rebalanced_since_work = false;
            let use_pc = prefix_cache_enabled && job.cache_prompt;

            let Some((lane, live_reuse)) =
                select_idle_lane(&lane_meta, &lane_busy, &job.prompt_ids, use_pc, None)
            else {
                pending.push_front(job);
                break;
            };

            let park_hit = if use_pc {
                parked.find_best(&job.prompt_ids, live_reuse, None)
            } else {
                None
            };

            let mut start_off = 0usize;
            let mut cached_tokens = 0usize;
            let mut exact_logits: Option<Vec<f32>> = None;

            if let Some((park_idx, park_reuse)) = park_hit {
                // Take the hit out of the pool BEFORE parking this lane: parking inserts into the
                // same pool, whose superseded-prefix drop and LRU/budget eviction can shift or
                // remove `park_idx` (issue #9: a lane bigger than the whole budget evicted every
                // entry, then `take(0)` panicked on an empty pool).
                let mut conv = parked.take(park_idx);
                park_lane_if_eligible(
                    &engine,
                    lane,
                    &mut lane_meta[lane],
                    &mut parked,
                    max_checkpoints,
                );
                let _ = engine.reset_lane(lane);
                lane_meta[lane].clear();

                let lcp = common_prefix_len(&job.prompt_ids, &conv.tokens);
                if let Some(cp_idx) = best_checkpoint_in(&job.prompt_ids, lcp, &conv.checkpoints) {
                    let cp_pos = conv.checkpoints[cp_idx].pos;
                    reclaim_idle_kv_pages(
                        &mut engine,
                        &active,
                        &mut lane_meta,
                        &mut parked,
                        prefix_cache_enabled,
                        max_checkpoints,
                        Some(lane),
                        conv.kv.pages_snap.num_pages,
                    );
                    let ok_kv = engine.restore_kv_snapshot_lane(lane, &conv.kv).is_ok();
                    let ok_cp = ok_kv
                        && engine
                            .restore_checkpoint_lane(lane, &conv.checkpoints[cp_idx])
                            .is_ok();
                    if ok_cp {
                        if cp_pos == job.prompt_ids.len() {
                            exact_logits = conv.checkpoints[cp_idx].logits.clone();
                        }
                        conv.tokens.truncate(cp_pos);
                        conv.checkpoints.retain(|c| c.pos <= cp_pos);
                        lane_meta[lane].cached_tokens = conv.tokens;
                        lane_meta[lane].checkpoints = conv.checkpoints;
                        lane_meta[lane].live_prompt_end = conv.prompt_end.min(cp_pos);
                        lane_meta[lane].live_resumes = conv.resumes + 1;
                        lane_meta[lane].cacheable = true;
                        start_off = cp_pos;
                        cached_tokens = cp_pos;
                        pstats.park_hits += 1;
                        pstats.cached_tokens_total += cached_tokens as u64;
                        eprintln!(
                            "[qwen4-prefix] Unparked onto lane {lane}: reused {park_reuse}/{} tok",
                            job.prompt_ids.len()
                        );
                    } else {
                        let _ = engine.reset_lane(lane);
                        lane_meta[lane].clear();
                        pstats.misses += 1;
                    }
                } else {
                    pstats.misses += 1;
                }
            } else if live_reuse > 0 {
                let lm = &mut lane_meta[lane];
                let lcp = common_prefix_len(&job.prompt_ids, &lm.cached_tokens);
                if lcp == lm.cached_tokens.len()
                    && lcp < job.prompt_ids.len()
                    && engine.lane_pos(lane) == lcp
                {
                    start_off = lcp;
                    cached_tokens = lcp;
                    lm.live_resumes += 1;
                    pstats.live_hits += 1;
                    pstats.cached_tokens_total += cached_tokens as u64;
                } else if let Some(cp_idx) = lm.best_checkpoint(&job.prompt_ids, lcp) {
                    let cp_pos = lm.checkpoints[cp_idx].pos;
                    if engine.restore_checkpoint_lane(lane, &lm.checkpoints[cp_idx]).is_ok() {
                        if cp_pos == job.prompt_ids.len() {
                            exact_logits = lm.checkpoints[cp_idx].logits.clone();
                        }
                        lm.cached_tokens.truncate(cp_pos);
                        lm.checkpoints.retain(|c| c.pos <= cp_pos);
                        lm.live_resumes += 1;
                        start_off = cp_pos;
                        cached_tokens = cp_pos;
                        pstats.live_hits += 1;
                        pstats.cached_tokens_total += cached_tokens as u64;
                    } else {
                        let _ = engine.reset_lane(lane);
                        lm.clear();
                        pstats.misses += 1;
                    }
                } else {
                    if prefix_cache_enabled {
                        park_lane_if_eligible(
                            &engine,
                            lane,
                            lm,
                            &mut parked,
                            max_checkpoints,
                        );
                    }
                    let _ = engine.reset_lane(lane);
                    lm.clear();
                    pstats.misses += 1;
                }
            } else {
                if prefix_cache_enabled {
                    park_lane_if_eligible(
                        &engine,
                        lane,
                        &mut lane_meta[lane],
                        &mut parked,
                        max_checkpoints,
                    );
                }
                let _ = engine.reset_lane(lane);
                lane_meta[lane].clear();
                pstats.misses += 1;
            }

            lane_meta[lane].last_used_tick = tick;
            lane_meta[lane].cacheable = use_pc;
            // Reclaim KV pages from idle sibling lanes if needed, then reserve elastic KV upfront
            // so long prompts resize the KV pool ONCE instead of repeatedly across chunks.
            {
                let target_len = (job.prompt_ids.len() + 2048).min(max_seq);
                let need_total_pages = target_len.div_ceil(64);
                let additional = need_total_pages.saturating_sub(engine.lanes[lane].pages.len());
                reclaim_idle_kv_pages(
                    &mut engine,
                    &active,
                    &mut lane_meta,
                    &mut parked,
                    prefix_cache_enabled,
                    max_checkpoints,
                    Some(lane),
                    additional,
                );
                if let Err(e) = engine.reserve_kv_for_prompt(lane, target_len) {
                    eprintln!("[qwen4-kv-elastic] upfront reserve failed: {e}");
                    exit_if_gpu_context_lost(&e.to_string());
                }
            }
            if !job.images.is_empty() {
                let spans: Vec<Qwen4ImageSpan> = job
                    .images
                    .iter()
                    .map(|(st, im)| Qwen4ImageSpan {
                        start: *st,
                        rows: im.rows,
                        cols: im.cols,
                    })
                    .collect();
                let mut img_rows: Vec<(usize, Vec<f32>)> = Vec::new();
                let mut enc_err: Option<String> = None;
                for (img_start, im) in &job.images {
                    if img_start + im.tokens() <= start_off {
                        continue;
                    }
                    let Some(ref vt) = vision_tower else {
                        enc_err = Some("vision tower is unavailable".into());
                        break;
                    };
                    match engine.vision_encode(vt, &im.patches, im.rows, im.cols) {
                        Ok((emb, st)) => {
                            eprintln!(
                                "[qwen4-vision] lane={lane} encoded {}x{} ({} tok) in {:.1} ms ({:.1} MiB transient VRAM)",
                                im.rows,
                                im.cols,
                                st.tokens,
                                st.ms,
                                st.device_bytes as f64 / (1024.0 * 1024.0),
                            );
                            img_rows.push((*img_start, emb));
                        }
                        Err(e) => {
                            enc_err = Some(format!("vision encode failed: {e}"));
                            break;
                        }
                    }
                }
                if let Some(msg) = enc_err {
                    let _ = job.tx.send(TokEvent::Error(msg));
                    continue;
                }
                engine.set_lane_images(lane, img_rows, spans);
            } else {
                engine.clear_lane_image_rows(lane);
            }
            if active.iter().all(|a| a.is_none()) {
                engine.spec_stats = Default::default();
            }

            active[lane] = Some(ActiveJob {
                job,
                phase: LanePhase::Prefill {
                    off: start_off,
                    cached_tokens,
                    exact_logits,
                },
            });
        }

        // 3a. Step all lanes currently in Prefill (1 chunk per lane for responsive interleaving).
        for lane in 0..n_lanes {
            if !matches!(active[lane], Some(ActiveJob { phase: LanePhase::Prefill { .. }, .. })) {
                continue;
            }
            let Some(mut act) = active[lane].take() else { continue };
            let mut keep_active = true;
            let use_pc = prefix_cache_enabled && act.job.cache_prompt;

            if let LanePhase::Prefill {
                off,
                cached_tokens,
                ref mut exact_logits,
            } = act.phase
            {
                let n = act.job.prompt_ids.len();
                let finish_prefill =
                    |logits: &[f32],
                     job: &mut ChatJob,
                     engine: &Qwen4Engine<B>,
                     lm: &mut LanePrefixState<Qwen4PrefixCheckpoint>,
                     last_pf: &mut Option<(usize, f64, f64)>|
                     -> Option<LanePhase> {
                        let pf_ms = job.submitted_at.elapsed().as_secs_f64() * 1000.0;
                        let computed = n.saturating_sub(cached_tokens);
                        if computed > 0 && pf_ms > 0.0 {
                            let tps = computed as f64 / (pf_ms / 1000.0);
                            *last_pf = Some((computed, tps, tps));
                        }
                        lm.live_prompt_end = n;
                        if use_pc && n >= 64 {
                            if let Ok(cp) = engine.capture_checkpoint_lane(
                                lane,
                                lm.cached_tokens.clone(),
                                Some(logits.to_vec()),
                            ) {
                                lm.store_checkpoint(cp, max_checkpoints);
                            }
                        }
                        let first_temp = if job.started_in_think {
                            job.thinking_temperature
                        } else {
                            job.temperature
                        };
                        let _ = job.tx.send(TokEvent::PrefillDone {
                            prompt_tokens: n,
                            cached_tokens,
                            prompt_ms: pf_ms,
                        });
                        let first_tok = if job.started_in_think && job.reasoning_budget == Some(0) {
                            crate::qwen4_chat::QWEN4_THINK_END
                        } else {
                            sample_from_logits_penalized(
                                logits,
                                first_temp,
                                job.top_p,
                                job.top_k,
                                job.repetition_penalty,
                                &[],
                                &mut job.rng,
                            )
                        };
                        let is_stop = engine.is_stop_token(first_tok);
                        if !is_stop && job.tx.send(TokEvent::Token(first_tok)).is_err() {
                            return None;
                        }
                        if is_stop || job.max_tokens <= 1 {
                            let pf_eval = n.saturating_sub(cached_tokens);
                            let pf_tps = if pf_eval > 0 && pf_ms > 0.0 {
                                pf_eval as f64 * 1000.0 / pf_ms
                            } else {
                                0.0
                            };
                            let _ = job.tx.send(TokEvent::Done {
                                prompt_tokens: n,
                                cached_tokens,
                                completion_tokens: usize::from(!is_stop),
                                prompt_ms: pf_ms,
                                predicted_ms: 0.0,
                                draft_n: 0,
                                draft_n_accepted: 0,
                                finish_reason: if is_stop { "stop" } else { "length" },
                            });
                            eprintln!(
                                "[qwen4-server] lane={lane} prompt={n} (cached={cached_tokens}, {pf_ms:.0} ms, {pf_tps:.1} tok/s) gen={}",
                                usize::from(!is_stop)
                            );
                            return None;
                        }
                        let mut in_think = job.started_in_think;
                        if first_tok == crate::qwen4_chat::QWEN4_THINK_START {
                            in_think = true;
                        } else if first_tok == crate::qwen4_chat::QWEN4_THINK_END
                            || first_tok == crate::qwen4_chat::QWEN4_TOOL_CALL_START
                        {
                            in_think = false;
                        }
                        let think_tokens = usize::from(
                            in_think && first_tok != crate::qwen4_chat::QWEN4_THINK_START,
                        );
                        let mut thermal = ThermalKickState::default();
                        if in_think && first_tok != crate::qwen4_chat::QWEN4_THINK_START {
                            thermal.think_window.push(first_tok);
                        }
                        Some(LanePhase::Decode {
                            cur: first_tok,
                            generated: 1,
                            cached_tokens,
                            pf_ms,
                            t_dec: Instant::now(),
                            spec_drafted0: engine.spec_stats.drafted,
                            spec_accepted0: engine.spec_stats.accepted,
                            recent_tokens: vec![first_tok],
                            in_think,
                            think_tokens,
                            thermal,
                        })
                    };

                if let Some(lg) = exact_logits.take() {
                    engine.clear_lane_image_rows(lane);
                    match finish_prefill(
                        &lg,
                        &mut act.job,
                        &engine,
                        &mut lane_meta[lane],
                        &mut last_prefill_info,
                    ) {
                        Some(next_phase) => act.phase = next_phase,
                        None => keep_active = false,
                    }
                } else {
                    let mut take = (n - off).min(engine.prefill_chunk);
                    let mut hit_cut = false;
                    if use_pc {
                        if let Some(&next_cut) =
                            act.job.checkpoint_cuts.iter().find(|&&c| c > off && c < n)
                        {
                            if off + take >= next_cut {
                                take = next_cut - off;
                                hit_cut = true;
                            }
                        }
                    }
                    let is_last = off + take == n;
                    let chunk = &act.job.prompt_ids[off..off + take];
                    {
                        let target_len = (engine.lane_pos(lane) + chunk.len() + 64).min(max_seq);
                        let need_add = target_len
                            .div_ceil(64)
                            .saturating_sub(engine.lanes[lane].pages.len());
                        reclaim_idle_kv_pages(
                            &mut engine,
                            &active,
                            &mut lane_meta,
                            &mut parked,
                            prefix_cache_enabled,
                            max_checkpoints,
                            Some(lane),
                            need_add,
                        );
                    }
                    match engine
                        .prefill_chunk_lane(lane, chunk, is_last)
                        .map(|o| o.map(|s| s.to_vec()))
                    {
                        Ok(opt_logits) => {
                            lane_meta[lane].cached_tokens.extend_from_slice(chunk);
                            if hit_cut && !is_last {
                                if let Ok(cp) = engine.capture_checkpoint_lane(
                                    lane,
                                    lane_meta[lane].cached_tokens.clone(),
                                    None,
                                ) {
                                    lane_meta[lane].store_checkpoint(cp, max_checkpoints);
                                }
                            }
                            if is_last {
                                engine.clear_lane_image_rows(lane);
                                let lg = opt_logits.unwrap();
                                match finish_prefill(
                                    &lg,
                                    &mut act.job,
                                    &engine,
                                    &mut lane_meta[lane],
                                    &mut last_prefill_info,
                                ) {
                                    Some(next_phase) => act.phase = next_phase,
                                    None => keep_active = false,
                                }
                            } else {
                                act.phase = LanePhase::Prefill {
                                    off: off + take,
                                    cached_tokens,
                                    exact_logits: None,
                                };
                            }
                        }
                        Err(e) => {
                            let msg = format!("{e}");
                            eprintln!("[qwen4-server] lane={lane} prefill error: {msg} up={:.1}s", uptime_s());
                            let _ = act.job.tx.send(TokEvent::Error(msg.clone()));
                            exit_if_gpu_context_lost(&msg);
                            let _ = engine.reset_lane(lane);
                            lane_meta[lane].clear();
                            keep_active = false;
                        }
                    }
                }
            }
            if keep_active {
                active[lane] = Some(act);
            } else {
                lane_meta[lane].last_used_tick = tick;
            }
        }

        // 3b. Step all Decode lanes:
        //   - Single active decode lane -> DFlash2 speculative decoding (337-645 tok/s)!
        //   - 2+ active decode lanes   -> True hardware-batched multi-lane decode (`decode_step_batch`)
        //                                 sharing 100% of dense + MoE + lm_head weight reads!
        let decode_lanes: Vec<usize> = (0..n_lanes)
            .filter(|&l| matches!(active[l], Some(ActiveJob { phase: LanePhase::Decode { .. }, .. })))
            .collect();

        let mut finalize_emitted_lane = |lane: usize,
                                     mut act: ActiveJob,
                                     emitted: &[u32],
                                     engine: &Qwen4Engine<B>,
                                     lm: &mut LanePrefixState<Qwen4PrefixCheckpoint>|
         -> Option<ActiveJob> {
            decoded_tokens_total += emitted.len() as u64;
            let LanePhase::Decode {
                mut cur,
                mut generated,
                cached_tokens,
                pf_ms,
                t_dec,
                spec_drafted0,
                spec_accepted0,
                mut recent_tokens,
                mut in_think,
                mut think_tokens,
                mut thermal,
            } = act.phase
            else {
                return Some(act);
            };
            let tk_enabled = thermal_kick_enabled();
            let tk_tokens = thermal_kick_tokens();
            let tk_delta = thermal_kick_delta();
            lm.cached_tokens.push(cur);
            if emitted.len() > 1 {
                lm.cached_tokens.extend_from_slice(&emitted[..emitted.len() - 1]);
            }
            debug_assert_eq!(lm.cached_tokens.len(), engine.lane_pos(lane));

            let mut finished = false;
            let mut finish_reason = "length";
            let mut finish_detail = "max_tokens";
            let mut disconnected = false;

            for &tid in emitted {
                if generated >= act.job.max_tokens {
                    finished = true;
                    finish_reason = "length";
                    finish_detail = "max_tokens";
                    break;
                }
                cur = tid;
                if tid == crate::qwen4_chat::QWEN4_THINK_START {
                    in_think = true;
                    think_tokens = 0;
                    thermal.reset_think();
                } else if tid == crate::qwen4_chat::QWEN4_THINK_END
                    || tid == crate::qwen4_chat::QWEN4_TOOL_CALL_START
                {
                    in_think = false;
                    thermal.reset_think();
                } else if in_think {
                    think_tokens += 1;
                    if let Some((reason, ktemp, kcnt)) = thermal.on_think_token(
                        tid,
                        act.job.thinking_temperature,
                        tk_enabled,
                        tk_tokens,
                        tk_delta,
                    ) {
                        eprintln!(
                            "[qwen4-server] lane={lane} thermal-kick #{kcnt} ({reason}): temp {:.2} -> {ktemp:.2} for {tk_tokens} tok",
                            act.job.thinking_temperature
                        );
                    }
                }
                if engine.is_stop_token(tid) {
                    finished = true;
                    finish_reason = "stop";
                    finish_detail = "eos_token";
                    break;
                }
                generated += 1;
                if recent_tokens.len() >= 256 {
                    recent_tokens.remove(0);
                }
                recent_tokens.push(tid);
                if act.job.tx.send(TokEvent::Token(tid)).is_err() {
                    disconnected = true;
                    break;
                }
                if generated >= act.job.max_tokens {
                    finished = true;
                    finish_reason = "length";
                    finish_detail = "max_tokens";
                    break;
                }
            }

            if !finished && engine.lane_pos(lane) + 2 >= max_seq {
                finished = true;
                finish_reason = "length";
                finish_detail = "max_seq";
            }

            if disconnected {
                let dec_s = t_dec.elapsed().as_secs_f64();
                let dec_n = generated.saturating_sub(1);
                let pf_eval = act.job.prompt_ids.len().saturating_sub(cached_tokens);
                let pf_tps = if pf_eval > 0 && pf_ms > 0.0 {
                    pf_eval as f64 * 1000.0 / pf_ms
                } else {
                    0.0
                };
                eprintln!(
                    "[qwen4-server] lane={lane} prompt={} (cached={cached_tokens}, {pf_ms:.0} ms, {pf_tps:.1} tok/s) gen={generated} ({:.1} tok/s) finish=disconnected pos={}/{max_seq} max_tokens={} ({}) up={:.1}s",
                    act.job.prompt_ids.len(),
                    dec_n as f64 / dec_s.max(1e-6),
                    engine.lane_pos(lane),
                    act.job.max_tokens,
                    if act.job.max_tokens_from_client { "client" } else { "default" },
                    uptime_s(),
                );
                None
            } else if finished {
                let use_pc = prefix_cache_enabled && act.job.cache_prompt;
                if use_pc
                    && engine.lane_pos(lane) > lm.live_prompt_end
                    && engine.lane_pos(lane) == lm.cached_tokens.len()
                {
                    if let Ok(cp) =
                        engine.capture_checkpoint_lane(lane, lm.cached_tokens.clone(), None)
                    {
                        lm.store_checkpoint(cp, max_checkpoints);
                    }
                }
                let dec_s = t_dec.elapsed().as_secs_f64();
                let dec_n = generated.saturating_sub(1);
                let pf_eval = act.job.prompt_ids.len().saturating_sub(cached_tokens);
                let pf_tps = if pf_eval > 0 && pf_ms > 0.0 {
                    pf_eval as f64 * 1000.0 / pf_ms
                } else {
                    0.0
                };
                let draft_n = engine.spec_stats.drafted.saturating_sub(spec_drafted0);
                let draft_n_accepted = engine.spec_stats.accepted.saturating_sub(spec_accepted0);
                let _ = act.job.tx.send(TokEvent::Done {
                    prompt_tokens: act.job.prompt_ids.len(),
                    cached_tokens,
                    completion_tokens: generated,
                    prompt_ms: pf_ms,
                    predicted_ms: dec_s * 1000.0,
                    draft_n,
                    draft_n_accepted,
                    finish_reason,
                });
                eprintln!(
                    "[qwen4-server] lane={lane} prompt={} (cached={cached_tokens}, {pf_ms:.0} ms, {pf_tps:.1} tok/s) gen={generated} ({:.1} tok/s) finish={finish_reason}({finish_detail}, last_tok={cur}) pos={}/{max_seq} max_tokens={} ({}) up={:.1}s",
                    act.job.prompt_ids.len(),
                    dec_n as f64 / dec_s.max(1e-6),
                    engine.lane_pos(lane),
                    act.job.max_tokens,
                    if act.job.max_tokens_from_client { "client" } else { "default" },
                    uptime_s(),
                );
                if cur == crate::qwen4_chat::QWEN4_ENDOFTEXT {
                    let tail_n = recent_tokens.len().min(24);
                    let tail_ids = &recent_tokens[recent_tokens.len() - tail_n..];
                    let mut tail_bytes = Vec::new();
                    for &t in tail_ids {
                        tail_bytes.extend_from_slice(tok_worker.token_bytes(t));
                    }
                    eprintln!(
                        "[qwen4-server] WARNING: unexpected <|endoftext|> (248044) after gen={generated}: last_{tail_n}_ids={tail_ids:?} text={:?}",
                        String::from_utf8_lossy(&tail_bytes),
                    );
                }
                None
            } else {
                act.phase = LanePhase::Decode {
                    cur,
                    generated,
                    cached_tokens,
                    pf_ms,
                    t_dec,
                    spec_drafted0,
                    spec_accepted0,
                    recent_tokens,
                    in_think,
                    think_tokens,
                    thermal,
                };
                Some(act)
            }
        };

        if decode_lanes.len() == 1 {
            let lane = decode_lanes[0];
            if let Some(mut act) = active[lane].take() {
                {
                    let target_len = (engine.lane_pos(lane) + 8).min(max_seq);
                    let need_add = target_len
                        .div_ceil(64)
                        .saturating_sub(engine.lanes[lane].pages.len());
                    reclaim_idle_kv_pages(
                        &mut engine,
                        &active,
                        &mut lane_meta,
                        &mut parked,
                        prefix_cache_enabled,
                        max_checkpoints,
                        Some(lane),
                        need_add,
                    );
                }
                let step_res = if let LanePhase::Decode {
                    cur,
                    ref recent_tokens,
                    in_think,
                    think_tokens,
                    ref thermal,
                    ..
                } = act.phase
                {
                    let force_close_think = in_think
                        && act.job.reasoning_budget.is_some_and(|b| think_tokens >= b);
                    let near_budget = in_think
                        && act
                            .job
                            .reasoning_budget
                            .is_some_and(|b| think_tokens + QWEN4_DFLASH_BLOCK >= b);
                    let active_think_temp = thermal.effective_temp(
                        true,
                        act.job.thinking_temperature,
                        act.job.temperature,
                    );
                    let step_temp = thermal.effective_temp(
                        in_think,
                        act.job.thinking_temperature,
                        act.job.temperature,
                    );
                    let has_rep = (act.job.repetition_penalty - 1.0).abs() > 1e-4;
                    if force_close_think {
                        engine
                            .decode_step_greedy_lane(lane, cur)
                            .map(|_| vec![crate::qwen4_chat::QWEN4_THINK_END])
                    } else if use_dflash && !has_rep && !near_budget {
                        let phase = PhaseTempConfig {
                            in_think,
                            think_temp: active_think_temp,
                            answer_temp: act.job.temperature,
                            think_start_id: crate::qwen4_chat::QWEN4_THINK_START,
                            think_end_id: crate::qwen4_chat::QWEN4_THINK_END,
                            early_close_id: Some(crate::qwen4_chat::QWEN4_TOOL_CALL_START),
                        };
                        engine.speculative_step_phase_lane(
                            lane,
                            cur,
                            phase,
                            act.job.top_p,
                            act.job.top_k,
                            &mut act.job.rng,
                        )
                    } else if step_temp <= 1e-4 && !has_rep {
                        engine.decode_step_greedy_lane(lane, cur).map(|t| vec![t])
                    } else {
                        let recent = recent_tokens.clone();
                        engine.decode_step_lane(lane, cur).map(|lg| {
                            vec![sample_from_logits_penalized(
                                lg,
                                step_temp,
                                act.job.top_p,
                                act.job.top_k,
                                act.job.repetition_penalty,
                                &recent,
                                &mut act.job.rng,
                            )]
                        })
                    }
                } else {
                    Ok(Vec::new())
                };
                match step_res {
                    Ok(emitted) => {
                        if let Some(next_act) =
                            finalize_emitted_lane(lane, act, &emitted, &engine, &mut lane_meta[lane])
                        {
                            active[lane] = Some(next_act);
                        } else {
                            lane_meta[lane].last_used_tick = tick;
                        }
                    }
                    Err(e) => {
                        let msg = format!("{e}");
                        eprintln!("[qwen4-server] lane={lane} decode error: {msg} up={:.1}s", uptime_s());
                        let _ = act.job.tx.send(TokEvent::Error(msg.clone()));
                        exit_if_gpu_context_lost(&msg);
                        let _ = engine.reset_lane(lane);
                        lane_meta[lane].clear();
                        lane_meta[lane].last_used_tick = tick;
                    }
                }
            }
        } else if decode_lanes.len() >= 2 {
            // True batched multi-lane concurrency (up to 8 lanes per GPU pass)!
            for chunk_lanes in decode_lanes.chunks(8) {
                let mut taken: Vec<(usize, ActiveJob)> = Vec::with_capacity(chunk_lanes.len());
                for &lane in chunk_lanes {
                    if let Some(act) = active[lane].take() {
                        taken.push((lane, act));
                    }
                }
                if taken.is_empty() {
                    continue;
                }
                // Reclaim idle sibling lanes before batched decode so active lanes never exhaust
                // the shared KV pool while idle cached lanes hold unused pages.
                let total_need_pages: usize = taken
                    .iter()
                    .map(|(l, _)| {
                        (engine.lane_pos(*l) + 1)
                            .min(max_seq)
                            .div_ceil(64)
                            .saturating_sub(engine.lanes[*l].pages.len())
                    })
                    .sum();
                reclaim_idle_kv_pages(
                    &mut engine,
                    &active,
                    &mut lane_meta,
                    &mut parked,
                    prefix_cache_enabled,
                    max_checkpoints,
                    None,
                    total_need_pages,
                );
                // If ALL lanes are active and even after reclaiming every idle lane the shared KV
                // pool has no free/growable pages left, gracefully finish only the lane(s) needing
                // a new page (`finish_reason = "length"`) instead of crashing the entire batch!
                if total_need_pages
                    > engine.kv_pool.free_page_count() + engine.elastic_kv_growable_pages()
                {
                    let mut avail =
                        engine.kv_pool.free_page_count() + engine.elastic_kv_growable_pages();
                    let mut kept: Vec<(usize, ActiveJob)> = Vec::with_capacity(taken.len());
                    for (lane, act) in taken {
                        let need = (engine.lane_pos(lane) + 1)
                            .min(max_seq)
                            .div_ceil(64)
                            .saturating_sub(engine.lanes[lane].pages.len());
                        if need <= avail {
                            avail -= need;
                            kept.push((lane, act));
                        } else {
                            let (generated, cached_tokens, pf_ms, t_dec, spec_d0, spec_a0) =
                                match act.phase {
                                    LanePhase::Decode {
                                        generated,
                                        cached_tokens,
                                        pf_ms,
                                        t_dec,
                                        spec_drafted0,
                                        spec_accepted0,
                                        ..
                                    } => (
                                        generated,
                                        cached_tokens,
                                        pf_ms,
                                        t_dec,
                                        spec_drafted0,
                                        spec_accepted0,
                                    ),
                                    LanePhase::Prefill { .. } => {
                                        (0, 0, 0.0, Instant::now(), 0, 0)
                                    }
                                };
                            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                            let draft_n = engine.spec_stats.drafted.saturating_sub(spec_d0);
                            let draft_n_accepted =
                                engine.spec_stats.accepted.saturating_sub(spec_a0);
                            eprintln!(
                                "[qwen4-kv] lane={lane} reached shared KV pool limit ({} tok); finishing gracefully with finish_reason=length (gen={generated})",
                                engine.kv_pool_tokens()
                            );
                            let _ = act.job.tx.send(TokEvent::Done {
                                prompt_tokens: act.job.prompt_ids.len(),
                                cached_tokens,
                                completion_tokens: generated,
                                prompt_ms: pf_ms,
                                predicted_ms: dec_ms,
                                draft_n,
                                draft_n_accepted,
                                finish_reason: "length",
                            });
                            let _ = engine.reset_lane(lane);
                            lane_meta[lane].clear();
                            lane_meta[lane].last_used_tick = tick;
                            avail = engine.kv_pool.free_page_count()
                                + engine.elastic_kv_growable_pages();
                        }
                    }
                    taken = kept;
                    if taken.is_empty() {
                        continue;
                    }
                }
                let mut reqs: Vec<BatchDecodeReq<'_>> = taken
                    .iter()
                    .map(|(lane, act)| {
                        let LanePhase::Decode {
                            cur,
                            ref recent_tokens,
                            in_think,
                            ref thermal,
                            ..
                        } = act.phase
                        else {
                            unreachable!()
                        };
                        let step_temp = thermal.effective_temp(
                            in_think,
                            act.job.thinking_temperature,
                            act.job.temperature,
                        );
                        BatchDecodeReq {
                            lane: *lane,
                            token: cur,
                            temperature: step_temp,
                            top_p: act.job.top_p,
                            top_k: act.job.top_k,
                            repetition_penalty: act.job.repetition_penalty,
                            recent_tokens: recent_tokens.as_slice(),
                            rng_state: act.job.rng,
                        }
                    })
                    .collect();
                let batch_res = engine.decode_step_batch(&mut reqs);
                let updated_rngs: Vec<u64> = reqs.iter().map(|r| r.rng_state).collect();
                drop(reqs);

                match batch_res {
                    Ok(next_toks) => {
                        for ((lane, mut act), (tok_id, new_rng)) in
                            taken.into_iter().zip(next_toks.into_iter().zip(updated_rngs))
                        {
                            act.job.rng = new_rng;
                            let force_close_think = matches!(
                                act.phase,
                                LanePhase::Decode { in_think: true, think_tokens, .. }
                                    if act.job.reasoning_budget.is_some_and(|b| think_tokens >= b)
                            );
                            let out_tok = if force_close_think {
                                crate::qwen4_chat::QWEN4_THINK_END
                            } else {
                                tok_id
                            };
                            if let Some(next_act) = finalize_emitted_lane(
                                lane,
                                act,
                                &[out_tok],
                                &engine,
                                &mut lane_meta[lane],
                            ) {
                                active[lane] = Some(next_act);
                            } else {
                                lane_meta[lane].last_used_tick = tick;
                            }
                        }
                    }
                    Err(e) => {
                        let msg = format!("{e}");
                        eprintln!("[qwen4-server] batched decode error: {msg} up={:.1}s", uptime_s());
                        for (lane, act) in taken {
                            let _ = act.job.tx.send(TokEvent::Error(msg.clone()));
                            if !is_gpu_context_lost(&msg) {
                                let _ = engine.reset_lane(lane);
                            }
                            lane_meta[lane].clear();
                            lane_meta[lane].last_used_tick = tick;
                        }
                        exit_if_gpu_context_lost(&msg);
                    }
                }
            }
        }

        // Lightweight periodic mid-stream rebalance on paged 16 GB GPUs so even a single long turn
        // adapts VRAM residency in real time when switching topics/domains!
        // (Skipped when mapped doorbell / CPU-miss adaptive windowing is active, as `pager` already
        // rebalances every `adapt_every` tokens synchronized with `compute_stream`.)
        if !engine.pager.all_resident
            && !(engine.pager.doorbell_enabled() || engine.pager.cpu_miss_enabled())
            && periodic_rebalance_swaps > 0
            && !decode_lanes.is_empty()
        {
            decode_steps_since_rebalance += 1;
            if decode_steps_since_rebalance >= 64 {
                decode_steps_since_rebalance = 0;
                if let Err(e) = engine.adaptive_rebalance(periodic_rebalance_swaps) {
                    eprintln!("[qwen4-server] periodic rebalance error: {e}");
                    exit_if_gpu_context_lost(&e.to_string());
                }
            }
        }

        // Refresh lock-free `/v1/tide/stats` JSON snapshot.
        *stats_json.lock().unwrap() = format_tide_stats(&engine, &pstats, &parked);
    }
}

#[cfg(test)]
mod thermal_kick_tests {
    use super::{
        detect_prompt_in_think, kv_admission_fits, parse_optional_temperature,
        parse_reasoning_budget, ThermalKickState, KV_DECODE_HEADROOM_PAGES,
    };

    #[test]
    fn normal_varied_tokens_never_kick() {
        let mut st = ThermalKickState::default();
        for tid in 100u32..600 {
            assert!(
                st.on_think_token(tid, 0.93, true, 12, 0.22).is_none(),
                "false positive kick on varied token {tid}"
            );
        }
        assert_eq!(st.kick_count, 0);
        assert!((st.effective_temp(true, 0.93, 0.6) - 0.93).abs() < 1e-6);
        assert!((st.effective_temp(false, 0.93, 0.6) - 0.6).abs() < 1e-6);
    }

    #[test]
    fn exact_periodic_loop_triggers_and_recovers() {
        let mut st = ThermalKickState::default();
        let motif = [11u32, 22, 33, 44, 55, 66];
        let mut fired = None;
        for step in 0..32 {
            let tid = motif[step % motif.len()];
            if let Some(ev) = st.on_think_token(tid, 0.60, true, 12, 0.22) {
                fired = Some(ev);
                break;
            }
        }
        let (reason, ktemp, kcnt) = fired.expect("periodic loop should trigger thermal kick");
        assert_eq!(reason, "periodic");
        assert_eq!(kcnt, 1);
        assert!((ktemp - 0.82).abs() < 1e-4);
        assert!((st.effective_temp(true, 0.60, 0.6) - 0.82).abs() < 1e-4);
        // Immediately cancels after </think> so final output is untouched low-pass 0.6!
        assert!((st.effective_temp(false, 0.60, 0.6) - 0.6).abs() < 1e-6);
        // After 12 tokens, returns smoothly to 0.60
        for tid in 1000u32..1012 {
            assert!(st.on_think_token(tid, 0.60, true, 12, 0.22).is_none());
        }
        assert!((st.effective_temp(true, 0.60, 0.6) - 0.60).abs() < 1e-6);
        // Cap stays safely below the 1.00 diffusive cliff even from 0.93
        let mut hi = ThermalKickState::default();
        let mut hi_temp = None;
        for step in 0..32 {
            if let Some((_, t, _)) = hi.on_think_token(motif[step % motif.len()], 0.93, true, 12, 0.22) {
                hi_temp = Some(t);
                break;
            }
        }
        assert!((hi_temp.unwrap() - 0.98).abs() < 1e-4);
    }

    #[test]
    fn greedy_and_disabled_never_kick() {
        let mut st = ThermalKickState::default();
        let motif = [1u32, 2, 3, 4, 5, 6];
        for step in 0..48 {
            assert!(st.on_think_token(motif[step % 6], 0.0, true, 12, 0.22).is_none());
            assert!(st.on_think_token(motif[step % 6], 0.93, false, 12, 0.22).is_none());
        }
        assert_eq!(st.kick_count, 0);
    }

    #[test]
    fn kv_admission_backpressure_never_deadlocks_and_defers_overflow() {
        let pool_1m = 1_048_576 / 64; // 16,384 pages
        let pool_2m = 2_097_152 / 64; // 32,768 pages
        let p_514k = 514_320usize.div_ceil(64);
        let p_369k = 369_000usize.div_ceil(64);
        let p_600k = 600_000usize.div_ceil(64);

        // Single request up to full max_seq is always admitted when active_count == 0
        assert!(kv_admission_fits(0, 0, pool_1m, KV_DECODE_HEADROOM_PAGES, pool_1m));
        // 514K + 369K fits concurrently inside 1M pool (with decode headroom)
        assert!(kv_admission_fits(
            1,
            p_369k + KV_DECODE_HEADROOM_PAGES,
            p_514k,
            KV_DECODE_HEADROOM_PAGES,
            pool_1m,
        ));
        // 514K + 600K exceeds 1M pool -> deferred until active finishes
        assert!(!kv_admission_fits(
            1,
            p_514k + KV_DECODE_HEADROOM_PAGES,
            p_600k,
            KV_DECODE_HEADROOM_PAGES,
            pool_1m,
        ));
        // 514K + 600K fits concurrently inside 2M shared KV pool!
        assert!(kv_admission_fits(
            1,
            p_514k + KV_DECODE_HEADROOM_PAGES,
            p_600k,
            KV_DECODE_HEADROOM_PAGES,
            pool_2m,
        ));
    }

    #[test]
    fn parse_optional_temperature_and_reasoning_budget() {
        let j_null = serde_json::json!({"temperature": null, "thinking_temperature": null});
        assert_eq!(parse_optional_temperature(&j_null, "temperature").unwrap(), None);
        assert_eq!(
            parse_optional_temperature(&j_null, "thinking_temperature").unwrap(),
            None
        );

        let j_ok = serde_json::json!({"temperature": 0.6, "thinking_temperature": 0.93});
        assert!((parse_optional_temperature(&j_ok, "temperature").unwrap().unwrap() - 0.6).abs() < 1e-6);
        assert!(
            (parse_optional_temperature(&j_ok, "thinking_temperature").unwrap().unwrap() - 0.93).abs()
                < 1e-6
        );

        let j_bad_neg = serde_json::json!({"thinking_temperature": -0.1});
        assert!(parse_optional_temperature(&j_bad_neg, "thinking_temperature").is_err());
        let j_bad_hi = serde_json::json!({"thinking_temperature": 2.5});
        assert!(parse_optional_temperature(&j_bad_hi, "thinking_temperature").is_err());
        let j_bad_str = serde_json::json!({"thinking_temperature": "warm"});
        assert!(parse_optional_temperature(&j_bad_str, "thinking_temperature").is_err());

        let j_b1 = serde_json::json!({"reasoning_budget": 1024});
        assert_eq!(parse_reasoning_budget(&j_b1), Some(1024));
        let j_b2 = serde_json::json!({"chat_template_kwargs": {"thinking_budget": 256}});
        assert_eq!(parse_reasoning_budget(&j_b2), Some(256));
        let j_b0 = serde_json::json!({"reasoning_budget": 0});
        assert_eq!(parse_reasoning_budget(&j_b0), Some(0));
    }

    #[test]
    fn detect_prompt_in_think_tracks_tags_and_early_close() {
        use crate::qwen4_chat::{
            QWEN4_IM_END, QWEN4_THINK_END, QWEN4_THINK_START, QWEN4_TOOL_CALL_START,
        };
        assert!(!detect_prompt_in_think(&[]));
        assert!(detect_prompt_in_think(&[100, QWEN4_THINK_START, 200]));
        assert!(!detect_prompt_in_think(&[
            100,
            QWEN4_THINK_START,
            200,
            QWEN4_THINK_END,
            300
        ]));
        assert!(!detect_prompt_in_think(&[
            100,
            QWEN4_THINK_START,
            200,
            QWEN4_TOOL_CALL_START,
            300
        ]));
        assert!(!detect_prompt_in_think(&[
            100,
            QWEN4_THINK_START,
            200,
            QWEN4_IM_END
        ]));
    }
}
