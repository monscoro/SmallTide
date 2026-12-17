//! Configuration from `.env` (+ process environment) and the shared engine builder for `run`
//! and `serve`.
//!
//! `.env` is read from the path in `SMALLTIDE_ENV`, else `./.env`. Variables already present in
//! the process environment win over `.env` (standard dotenv semantics), so a one-off override is
//! `SMALLTIDE_MAX_CTX=4096 smalltide-cli run ...`. See `.env.headless.example` / `.env.monitor.example` for every key.

use crate::gpu::GpuBackend;
use smalltide_core::{ComputeBackend, DType, Inkling2Config, RescuePolicy, TideConfig};
use smalltide_io::dense_loader::Inkling2DenseHost;
use smalltide_io::stide_pack::{ExpertSlabLayout, StidePackReader};
use smalltide_io::tokenizer::BpeTokenizer;
use smalltide_model_inkling2::engine::Inkling2Engine;
use smalltide_model_inkling2::weights::Inkling2DenseGpu;
use smalltide_tide::{PriorsStore, TideExecutor, TidePriors};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Loads `.env` into the process environment (existing variables are kept). Returns the file
/// that was loaded, if any. Call first thing in `main`.
/// When `explicit` is `Some(path)` (from `--env <path>`), exits with an error if the file cannot
/// be read instead of silently falling back to defaults.
pub fn load_dotenv(explicit: Option<&std::path::Path>) -> Option<PathBuf> {
    let path = if let Some(p) = explicit {
        p.to_path_buf()
    } else if let Some(p) = std::env::var_os("SMALLTIDE_ENV") {
        PathBuf::from(p)
    } else {
        let cwd_env = PathBuf::from(".env");
        if cwd_env.exists() {
            cwd_env
        } else if let Some(exe_env) = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join(".env"))).filter(|p| p.exists()) {
            exe_env
        } else {
            cwd_env
        }
    };
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if explicit.is_some() => {
            eprintln!("error: could not read env file {}: {e}", path.display());
            std::process::exit(2);
        }
        Err(_) => return None,
    };
    for (n, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").unwrap_or(line);
        let Some((k, v)) = line.split_once('=') else {
            eprintln!("[.env] {}:{}: ignoring line without '='", path.display(), n + 1);
            continue;
        };
        let k = k.trim();
        let mut v = v.trim();
        if (v.starts_with('"') && v.ends_with('"') && v.len() >= 2) || (v.starts_with('\'') && v.ends_with('\'') && v.len() >= 2) {
            v = &v[1..v.len() - 1];
        } else if let Some(i) = v.find(" #") {
            v = v[..i].trim_end(); // inline comment
        }
        if std::env::var_os(k).is_none() {
            std::env::set_var(k, v);
        }
    }
    Some(path)
}

/// Keeps the GPU awake for the life of the process: a little real work on a stream of its own,
/// once a second (`SMALLTIDE_IDLE_HEARTBEAT_MS`, 0 = off), from a background thread.
///
/// With no display on the card, Radeon drivers 26.5.1 and later put an idle card to sleep after
/// about 10 s, and Windows first moves everything in the card's memory into system RAM - the
/// whole model, which exhausts a 32 GB machine in seconds (ROCm/TheRock#7221). The GPU is idle
/// that long while the server waits for a request, and also while the model loads from a cold
/// disk, so the beat cannot live in the request loop.
fn spawn_gpu_heartbeat(backend: Arc<GpuBackend>) {
    if !backend.needs_idle_heartbeat() {
        return;
    }
    let ms = parse("SMALLTIDE_IDLE_HEARTBEAT_MS", 1000usize, "milliseconds (0 = off)");
    if ms == 0 {
        return;
    }
    const WORDS: usize = 4 << 20; // 16 MiB of f32
    let (stream, buf) = match (backend.create_stream(smalltide_core::backend::QueueKind::Compute), backend.alloc_device(WORDS * 4)) {
        (Ok(s), Ok(b)) => (s, b),
        _ => {
            eprintln!("[heartbeat] could not set up the idle GPU heartbeat");
            return;
        }
    };
    std::thread::spawn(move || {
        let mut seen = backend.launch_epoch();
        loop {
            std::thread::sleep(std::time::Duration::from_millis(ms as u64));
            // The engine queued GPU work since the last look: the card is awake, and a beat now
            // would only get in the way (waiting for it stalls the engine's own launches, which
            // tripled the time of a 58K-token prefill).
            let now = backend.launch_epoch();
            if now != seen {
                seen = now;
                continue;
            }
            // A few milliseconds of real work: 16 passes over the buffer.
            let beat = (0..16).try_for_each(|_| backend.zero_f32(buf, WORDS, stream)).and_then(|_| backend.sync_stream(stream));
            if let Err(e) = beat {
                // A lost GPU context fails every later launch too: say it once and stop.
                eprintln!("[heartbeat] stopped: {e}");
                return;
            }
            seen = backend.launch_epoch();
        }
    });
}

fn var(key: &str) -> Option<String> {
    std::env::var(key).ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
}

fn bad(key: &str, value: &str, expected: &str) -> ! {
    eprintln!("config error: {key}={value:?} (expected {expected})");
    std::process::exit(2);
}

fn parse<T: std::str::FromStr>(key: &str, default: T, expected: &str) -> T {
    match var(key) {
        None => default,
        Some(v) => v.parse().unwrap_or_else(|_| bad(key, &v, expected)),
    }
}

/// `auto` / unset -> None, else a number.
fn parse_auto(key: &str) -> Option<usize> {
    match var(key) {
        None => None,
        Some(v) if v.eq_ignore_ascii_case("auto") => None,
        Some(v) => Some(v.parse().unwrap_or_else(|_| bad(key, &v, "`auto` or a slot count"))),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tri {
    Auto,
    On,
    Off,
}

/// How the auto-sized device expert pools are bounded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolBudget {
    /// Free device memory as reported by HIP (on Windows this includes memory the driver
    /// silently backs with system RAM).
    Device,
    /// The OS resident budget (DXGI): only memory that really stays on the card.
    Resident,
}

#[derive(Debug, Clone)]
pub struct Settings {
    pub model_dir: PathBuf,
    pub max_ctx: usize,
    pub rescue_policy: RescuePolicy,
    pub nvfp4_slots: Option<usize>,
    pub mxfp8_slots: Option<usize>,
    pub mxfp8_host: Tri,
    pub pool_budget: PoolBudget,
    pub ram_gb: f64,
    pub batched_prefill: bool,
    pub profile: bool,
    pub host: String,
    pub port: u16,
    /// Routing priors file (`None` = priors disabled).
    pub priors_path: Option<PathBuf>,
    pub priors_update: bool,
    pub prior_weight: f32,
    pub priors_newest_share: f32,
    /// Load the speculative drafter (`dspark` or `dflash2`).
    pub spec: bool,
    /// Drafter backend selection: `auto` (DFlash 2 if present, else DSpark), `dspark`, or `dflash2`.
    pub drafter_kind: String,
    /// Optional explicit directory containing `incoai/Inkling-2-Mini-DFlash2` (`model.safetensors`).
    pub dflash2_dir: Option<PathBuf>,
    /// Concurrent sequences served by `serve` (lane 0 has `max_ctx`, the others `lane_ctx`).
    pub lanes: usize,
    pub lane_ctx: usize,
    /// Global KV format: false = FP8 K + FP8 V (`fp8`), true = FP8 K + Q4_asym32 V (`k8v4`).
    pub kv_v_q4: bool,
}

impl Settings {
    pub fn from_env() -> Self {
        let rescue_threshold: f32 = parse("SMALLTIDE_RESCUE_THRESHOLD", 0.25, "a number in [0, 1]");
        let rescue_policy = match var("SMALLTIDE_RESCUE_MODE").as_deref().unwrap_or("threshold") {
            "exact" => RescuePolicy::Exact,
            "disabled" | "none" => RescuePolicy::Disabled,
            "threshold" => RescuePolicy::Threshold(rescue_threshold),
            other => bad("SMALLTIDE_RESCUE_MODE", other, "exact | threshold | disabled"),
        };
        let mxfp8_host = match var("SMALLTIDE_MXFP8_HOST").as_deref().unwrap_or("auto") {
            "auto" => Tri::Auto,
            "on" | "1" | "true" => Tri::On,
            "off" | "0" | "false" => Tri::Off,
            other => bad("SMALLTIDE_MXFP8_HOST", other, "auto | on | off"),
        };
        let pool_budget = match var("SMALLTIDE_POOL_BUDGET").as_deref().unwrap_or("device") {
            "device" => PoolBudget::Device,
            "resident" => PoolBudget::Resident,
            other => bad("SMALLTIDE_POOL_BUDGET", other, "device | resident"),
        };
        let batched_prefill = match var("SMALLTIDE_PREFILL").as_deref().unwrap_or("batched") {
            "batched" => true,
            "token" => false,
            other => bad("SMALLTIDE_PREFILL", other, "batched | token"),
        };
        let kv_v_q4 = match var("SMALLTIDE_KV_FMT").as_deref().unwrap_or("fp8") {
            "fp8" | "k8v8" => false,
            "k8v4" | "v4" => true,
            other => bad("SMALLTIDE_KV_FMT", other, "fp8 | k8v4"),
        };
        let model_dir = PathBuf::from(
            var("SMALLTIDE_MODEL_DIR").unwrap_or_else(|| "models/Inkling-2-Mini-Unbound-noloop".into()),
        );
        let priors_path = match var("SMALLTIDE_PRIORS").as_deref() {
            Some("off") | Some("0") => None,
            Some(path) => Some(PathBuf::from(path)),
            None => Some(model_dir.join("tide_priors.json")),
        };
        Self {
            lanes: parse("SMALLTIDE_LANES", 4usize, "a lane count >= 1").max(1),
            lane_ctx: parse("SMALLTIDE_LANE_CTX", 8192usize, "a token count"),
            kv_v_q4,
            priors_path,
            priors_update: parse::<u8>("SMALLTIDE_PRIORS_UPDATE", 1, "0 or 1") != 0,
            prior_weight: parse("SMALLTIDE_PRIOR_WEIGHT", 0.35f32, "a number >= 0"),
            priors_newest_share: parse("SMALLTIDE_PRIORS_NEWEST", 0.1f32, "a number in [0, 0.5)"),
            spec: parse::<u8>("SMALLTIDE_SPEC", 0, "0 or 1") != 0,
            drafter_kind: match var("SMALLTIDE_DRAFTER").as_deref().unwrap_or("auto") {
                "auto" => "auto".to_string(),
                "dspark" => "dspark".to_string(),
                "dflash2" | "dflash" => "dflash2".to_string(),
                other => bad("SMALLTIDE_DRAFTER", other, "auto | dspark | dflash2"),
            },
            dflash2_dir: var("SMALLTIDE_DFLASH2_DIR").map(PathBuf::from),
            model_dir,
            max_ctx: parse("SMALLTIDE_MAX_CTX", 16_384, "a token count"),
            rescue_policy,
            nvfp4_slots: parse_auto("SMALLTIDE_NVFP4_SLOTS"),
            mxfp8_slots: parse_auto("SMALLTIDE_MXFP8_SLOTS"),
            mxfp8_host,
            pool_budget,
            ram_gb: parse("SMALLTIDE_RAM_GB", 10.0, "GiB"),
            batched_prefill,
            profile: parse::<u8>("SMALLTIDE_PROFILE", 0, "0 or 1") != 0,
            host: var("SMALLTIDE_HOST").unwrap_or_else(|| "127.0.0.1".into()),
            port: parse("SMALLTIDE_PORT", 8000, "a port number"),
        }
    }
}

/// Everything `run` / `serve` need after startup.
pub struct Loaded {
    pub engine: Inkling2Engine<GpuBackend>,
    pub tok: BpeTokenizer,
    pub backend: Arc<GpuBackend>,
    pub nvfp4_slots: usize,
    pub mxfp8_slots: usize,
}

/// Loads tokenizer + dense weights, sizes and fills the expert pools, and prints the ready line.
pub fn build_engine(s: &Settings, lanes: usize) -> Loaded {
    let cfg = Inkling2Config::default();
    let dir = s.model_dir.as_path();
    let t_start = Instant::now();

    let tok_path = dir.join("tokenizer.json");
    let dense_path = dir.join("model-00001-of-00001.safetensors");
    let pack_path = dir.join("experts.stide");
    if !tok_path.exists() || !dense_path.exists() {
        eprintln!(
            "error: Inkling-2-Mini weights not found in '{}'.\n\
             Run `.\\smalltide.cmd setup` to download and pack the model,\n\
             or set SMALLTIDE_MODEL_DIR in .env to your checkpoint directory.",
            dir.display()
        );
        std::process::exit(1);
    }
    if !pack_path.exists() {
        eprintln!(
            "error: packed expert store '{}' not found.\n\
             Build it once (~15s) with:\n  smalltide-cli pack \"{}\" \"{}\"\n\
             or run `.\\smalltide.cmd setup`.",
            pack_path.display(),
            dense_path.display(),
            pack_path.display()
        );
        std::process::exit(1);
    }

    let dense_bf16 = match std::env::var("SMALLTIDE_DENSE_FMT")
        .unwrap_or_else(|_| "fp8".into())
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "fp8" | "" => false,
        "bf16" => true,
        other => {
            eprintln!("error: SMALLTIDE_DENSE_FMT={other:?} is invalid (expected fp8 or bf16)");
            std::process::exit(2);
        }
    };
    let tok = BpeTokenizer::from_file(&tok_path).expect("load tokenizer.json");
    let dense_host = Inkling2DenseHost::load_from_safetensors_with_bf16(&cfg, &dense_path, dense_bf16)
        .expect("load dense weights");
    if dense_bf16 {
        println!(
            "[dense] native BF16 dense weights ({:.2} GiB VRAM; set SMALLTIDE_DENSE_FMT=fp8 for compact ~1.10 GiB)",
            dense_host.total_vram_bytes() as f64 / (1u64 << 30) as f64
        );
    }
    let pack = StidePackReader::open(&pack_path).expect("open experts.stide");
    let backend = Arc::new(GpuBackend::new_auto().expect("init GPU backend"));
    spawn_gpu_heartbeat(backend.clone());
    let dense_gpu = Inkling2DenseGpu::upload(backend.clone(), dense_host).expect("upload dense GPU");
    // Chunks past 1024 rows need the CUDA kernels (grid sizes, staged tiles); HIP stays at 1024.
    smalltide_model_inkling2::engine::set_prefill_chunk(
        parse("SMALLTIDE_PREFILL_CHUNK", 1024usize, "a token count (64 to 1024; up to 8192 on the CUDA backend)").min(backend.max_prefill_chunk()),
    );

    // Auto-size expert pools from free device memory after dense + KV + headroom.
    let nvfp4_slab = ExpertSlabLayout::for_inkling2(&cfg, DType::NVFP4).aligned_slab_bytes;
    let mxfp8_slab = ExpertSlabLayout::for_inkling2(&cfg, DType::MXFP8).aligned_slab_bytes;
    let global_head_bytes = if s.kv_v_q4 { (128 + 4) + (64 + 16) } else { 2 * (128 + 4) };
    let global_per_pos = 8 * 8 * global_head_bytes;
    let est_kv_bytes = 40 * (2 * 8 * cfg.local_window_size * 132)
        + s.max_ctx * global_per_pos
        + 64 * 1024 * 1024;
    // Extra lanes: their own KV (local rings + global KV of `lane_ctx`), allocated before the pools.
    let extra_lanes = lanes.max(1) - 1;
    let lane_ctx = s.lane_ctx.min(s.max_ctx).max(cfg.local_window_size);
    // Unified hybrid paged KV pool (default on, even for lanes=1): one shared physical pool of
    // single-layer pages (256 positions each) backing all 40 local sliding-window layers, 8 global
    // layers, and 5 DFlash 2 layers across all lanes. Idle lanes hold 0 pages (0 VRAM).
    let page = smalltide_model_inkling2::kv_pager::PAGE_POS;
    let n_glob = smalltide_model_inkling2::kv_pager::NUM_GLOBAL_LAYERS;
    let single_page_bytes = page * cfg.num_key_value_heads * global_head_bytes;
    let kv_tokens = parse("SMALLTIDE_KV_TOKENS", s.max_ctx + extra_lanes * lane_ctx, "a token count");
    let kv_paged = std::env::var("SMALLTIDE_KV_PAGED").map_or(true, |v| v.trim() != "0");
    // Reserve 256 single-layer pages for 1 active lane's local (40x5=200) + DFlash 2 (5x9=45)
    // sliding windows + prefill chunk slack; max_pages allows all lanes active simultaneously.
    let kv_max_pages = kv_paged.then(|| n_glob * kv_tokens.div_ceil(page) + 256 * lanes.max(1));
    let kv_initial_tokens = parse("SMALLTIDE_KV_INITIAL_TOKENS", kv_tokens, "a token count");
    let kv_pool_pages = kv_max_pages.map(|max_p| {
        let init_p = (n_glob * kv_initial_tokens.div_ceil(page) + 256).max(320);
        init_p.min(max_p)
    });
    let est_kv_bytes = match kv_pool_pages {
        Some(p) => p * single_page_bytes + lanes.max(1) * 4 * 1024 * 1024 + 64 * 1024 * 1024,
        None => est_kv_bytes
            + extra_lanes * (40 * (2 * 8 * (cfg.local_window_size + 128) * 132) + lane_ctx * global_per_pos),
    };
    // The drafter goes before the VRAM measurement so the pool budget accounts for it.
    let drafter = if s.spec {
        let find_dflash2 = || -> Option<PathBuf> {
            let mut candidates = Vec::new();
            if let Some(d) = s.dflash2_dir.as_ref() {
                candidates.push(d.join("model.safetensors"));
                candidates.push(d.clone());
            } else {
                candidates.push(dir.join("dflash2").join("model.safetensors"));
                if let Some(parent) = dir.parent() {
                    candidates.push(parent.join("Inkling-2-Mini-DFlash2").join("model.safetensors"));
                }
            }
            candidates.into_iter().find(|p| p.is_file())
        };
        let t = Instant::now();
        let dflash2_path = if s.drafter_kind == "dspark" { None } else { find_dflash2() };
        if s.drafter_kind == "dflash2" && dflash2_path.is_none() {
            eprintln!(
                "error: SMALLTIDE_DRAFTER=dflash2 requested, but model.safetensors was not found.\n\
                 Download incoai/Inkling-2-Mini-DFlash2 to models/Inkling-2-Mini-DFlash2 or set SMALLTIDE_DFLASH2_DIR."
            );
            std::process::exit(1);
        }
        let d = if let Some(path) = dflash2_path {
            let paged = kv_pool_pages.is_some();
            let d = smalltide_model_inkling2::drafter::Drafter::load_dflash2(
                backend.clone(),
                &path,
                &dense_gpu,
                cfg.unpadded_vocab_size,
                s.max_ctx,
                smalltide_model_inkling2::engine::prefill_chunk(),
                lanes.max(1),
                paged,
            )
            .expect("load DFlash2 drafter (model.safetensors)");
            println!(
                "[spec] DFlash2 drafter loaded ({:.0} MiB VRAM, window=2048, {}, {:.1}s) from {}",
                d.vram_bytes() as f64 / (1u64 << 20) as f64,
                if paged { "shared paged KV" } else { "private KV rings" },
                t.elapsed().as_secs_f64(),
                path.display()
            );
            d
        } else {
            let path = dir.join("mtp.safetensors");
            let d = smalltide_model_inkling2::drafter::Drafter::load(
                backend.clone(),
                &path,
                &dense_gpu,
                cfg.unpadded_vocab_size,
                s.max_ctx,
                smalltide_model_inkling2::engine::prefill_chunk(),
                s.kv_v_q4,
                lanes.max(1),
                s.max_ctx,
            )
            .expect("load drafter (mtp.safetensors)");
            println!(
                "[spec] DSpark drafter loaded ({:.0} MiB VRAM, kv={}, {:.1}s)",
                d.vram_bytes() as f64 / (1u64 << 20) as f64,
                if s.kv_v_q4 { "k8v4" } else { "fp8" },
                t.elapsed().as_secs_f64()
            );
            d
        };
        Some(d)
    } else {
        None
    };
    let info_after_dense = backend.device_info().expect("device_info");
    let headroom_bytes = 900 * 1024 * 1024usize;
    let (ring4, ring8) = smalltide_tide::runtime::rescue_ring_slots();
    let scratch_ring_bytes = ring4 * nvfp4_slab + ring8 * mxfp8_slab;
    if (ring4, ring8) != (8, 8) {
        println!(
            "[pools] rescue rings: {ring4} NVFP4 + {ring8} MXFP8 slots ({:.0} MiB that would otherwise hold resident experts)",
            (scratch_ring_bytes - 8 * (nvfp4_slab + mxfp8_slab)) as f64 / (1u64 << 20) as f64
        );
    }
    let mut avail = info_after_dense
        .free_vram_bytes
        .saturating_sub(est_kv_bytes + headroom_bytes + scratch_ring_bytes);
    let resident_fit = s.pool_budget == PoolBudget::Resident;
    if resident_fit {
        match backend.resident_vram_info() {
            Some((usage, resident)) => {
                // Engine buffers (~KV + scratch + 256 MiB margin) still have to fit after this.
                let margin = std::env::var("SMALLTIDE_RESIDENT_MARGIN_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(768) << 20;
                let left = (resident as usize).saturating_sub(usage as usize + est_kv_bytes + scratch_ring_bytes + margin);
                avail = avail.min(left);
                println!("[pools] resident budget: {:.2} GiB left for expert pools", avail as f64 / (1u64 << 30) as f64);
            }
            None => eprintln!("[pools] SMALLTIDE_POOL_BUDGET=resident but no DXGI budget is available; using device free memory"),
        }
    }
    let priors = s.priors_path.as_ref().map(|path| match TidePriors::load_from_file(path) {
        Ok(p) => {
            println!("[priors] loaded {} ({} requests)", path.display(), p.sessions_recorded);
            p
        }
        Err(e) => {
            if path.exists() {
                eprintln!("[priors] ignoring {}: {e}", path.display());
            } else if let Some((seed_path, seeded)) = load_seed_priors() {
                println!(
                    "[priors] seeded from {} ({} requests); live updates will save to {}",
                    seed_path.display(),
                    seeded.sessions_recorded,
                    path.display()
                );
                return seeded;
            } else {
                println!("[priors] none yet at {}; collecting from this session", path.display());
            }
            TidePriors::new("Inkling-2-Mini", cfg.num_physical_layers, cfg.n_routed_experts)
        }
    });
    let have_priors = priors.as_ref().is_some_and(|p| !p.is_empty());
    let total_nvfp4 = cfg.mxfp8_start_layer * cfg.n_routed_experts;
    let total_mxfp8 = (cfg.num_physical_layers - cfg.mxfp8_start_layer) * cfg.n_routed_experts;
    // Resident-budget split of `bytes` between the pools: value per byte with priors, otherwise
    // NVFP4 first (loop core is placed first), then MXFP8. No floors: missing experts are misses.
    let split_cfg = cfg.clone();
    let resident_split = |bytes: usize| -> (usize, usize) {
        if let Some(p) = priors.as_ref().filter(|p| !p.is_empty()) {
            let (n4, m8) = p.plan_pool_split(&split_cfg, bytes, nvfp4_slab, mxfp8_slab);
            (n4.max(1), m8.max(1))
        } else {
            let n4 = (bytes / nvfp4_slab).min(total_nvfp4).max(1);
            let m8 = (bytes.saturating_sub(n4 * nvfp4_slab) / mxfp8_slab).min(total_mxfp8).max(1);
            (n4, m8)
        }
    };
    let (nvfp4_slots, mxfp8_slots) = match (s.nvfp4_slots, s.mxfp8_slots) {
        (Some(n4), Some(m8)) => (n4.min(total_nvfp4), m8.min(total_mxfp8)),
        (Some(n4), None) => {
            let n4 = n4.min(total_nvfp4);
            (n4, (avail.saturating_sub(n4 * nvfp4_slab) / mxfp8_slab).min(total_mxfp8).max(16))
        }
        (None, Some(m8)) => {
            let m8 = m8.min(total_mxfp8);
            ((avail.saturating_sub(m8 * mxfp8_slab) / nvfp4_slab).min(total_nvfp4).max(1536), m8)
        }
        (None, None) if resident_fit => resident_split(avail),
        (None, None) => {
            // Loop core first (1536), then the rest of NVFP4, then MXFP8 with what is left.
            let n4 = (avail.saturating_sub(128 * mxfp8_slab) / nvfp4_slab).min(total_nvfp4).max(1536);
            let m8 = (avail.saturating_sub(n4 * nvfp4_slab) / mxfp8_slab).min(total_mxfp8).max(16);
            (n4, m8)
        }
    };
    // MXFP8 pool in pinned host memory holding every MXFP8 expert ("auto": when the device pool
    // could not hold them all). Device memory past the resident budget is system memory anyway.
    let mxfp8_host_mapped = match s.mxfp8_host {
        Tri::On => true,
        Tri::Off => false,
        Tri::Auto => mxfp8_slots < total_mxfp8 && !resident_fit,
    };
    let mxfp8_slots = if mxfp8_host_mapped { total_mxfp8 } else { mxfp8_slots };

    let mut tide_cfg = TideConfig::default();
    tide_cfg.pinned_staging_mib = 256;
    tide_cfg.rescue_policy = s.rescue_policy;
    tide_cfg.max_async_vram_promotions_per_token = parse("SMALLTIDE_ASYNC_PER_TOKEN", 0usize, "a count per token");
    let ram_budget_bytes = (s.ram_gb * (1u64 << 30) as f64) as usize;
    let mut tide = TideExecutor::new(backend.clone(), cfg.clone(), tide_cfg, nvfp4_slots, mxfp8_slots, ram_budget_bytes, Some(pack))
        .expect("create TideExecutor");
    tide.set_mxfp8_host_mapped(mxfp8_host_mapped);
    // SMALLTIDE_RAM_PINNED_GB: how much of the RAM tier (SMALLTIDE_RAM_GB) to allocate in chunked
    // page-locked host memory for zero-copy direct PCIe DMA (eliminating ~0.25 ms/expert CPU
    // staging copies).
    // - On CUDA (Windows & Linux) and Linux HIP: defaults to the full `SMALLTIDE_RAM_GB` budget
    //   so all RAM-backed experts stream via zero-copy PCIe DMA (falling back cleanly to pageable
    //   RAM if the OS pinned-memory cap is ever hit).
    // - On Windows HIP: off by default and capped at 3 GiB because AMD Windows Adrenalin loses the
    //   GPU context (`hipError_t=719`) above ~6 GiB total pinned memory (shared with prefix cache).
    let is_windows_hip = cfg!(windows) && matches!(backend.as_ref(), GpuBackend::Hip(_));
    let pinned_default = if is_windows_hip { 0.0 } else { s.ram_gb };
    let mut pinned_gb: f64 = parse("SMALLTIDE_RAM_PINNED_GB", pinned_default, "GiB");
    if is_windows_hip && pinned_gb > 3.0 {
        eprintln!("[settings] SMALLTIDE_RAM_PINNED_GB={pinned_gb} is above the 3 GiB Windows HIP cap; using 3");
        pinned_gb = 3.0;
    }
    tide.set_ram_pinned_budget((pinned_gb.clamp(0.0, s.ram_gb.max(16.0)) * (1u64 << 30) as f64) as usize);

    // Engine buffers (activations, KV, prefill scratch) before the expert pools: on Windows the
    // driver backs allocations beyond the resident budget with system memory, in order.
    let mut engine = Inkling2Engine::new(cfg, dense_gpu, tide, s.max_ctx, kv_pool_pages, s.kv_v_q4).expect("create Inkling2Engine");
    if extra_lanes > 0 {
        engine.add_lanes(extra_lanes, lane_ctx).expect("allocate lanes");
    }
    if let Some(d) = drafter {
        engine.attach_drafter(d).expect("attach drafter");
    }
    let kv_fmt = if s.kv_v_q4 { "k8v4" } else { "fp8" };
    match engine.kv_pool_info() {
        Some((pages, _, per, bytes)) => {
            println!(
                "[kv] unified paged ({kv_fmt}): {} lane(s) share {} single-layer pages x {} pos ({:.2} GiB, all 40 local + 8 global + DFlash2); any seq up to {} ctx",
                lanes.max(1),
                pages,
                per,
                (pages * bytes) as f64 / (1u64 << 30) as f64,
                s.max_ctx
            );
        }
        None if extra_lanes > 0 => println!("[lanes] ({kv_fmt}) {} concurrent sequences (lane 0: {} ctx, lanes 1..: {} ctx)", lanes, s.max_ctx, lane_ctx),
        None => {}
    }
    engine.preallocate_rows_buffers().expect("allocate rows buffers");
    // Re-measure now that every engine buffer exists (lanes, rows scratch, drafter): pools that
    // would push the process past the resident budget make Windows demote *some* allocation
    // (dense weights, KV, scratch) to system memory - shrink them before they are allocated.
    if resident_fit && s.nvfp4_slots.is_none() && s.mxfp8_slots.is_none() {
        if let Some((usage, resident)) = backend.resident_vram_info() {
            let tail = std::env::var("SMALLTIDE_RESIDENT_TAIL_MB").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(384) << 20;
            // The rings are part of the pool allocations made below, so their bytes come out of
            // what is left for resident slots. (Crediting the placeholder pools' rings back here
            // was tried and put the process over the budget by exactly the rings' size.)
            let left = (resident as usize).saturating_sub(usage as usize + scratch_ring_bytes + tail);
            let planned = nvfp4_slots * nvfp4_slab + mxfp8_slots * mxfp8_slab;
            if planned > left {
                let (n4, m8) = resident_split(left);
                engine.tide.resize_pools(n4, m8).expect("shrink expert pools");
                println!("[pools] re-measured after engine buffers: {:.2} GiB left -> slots nvfp4 {} -> {}, mxfp8 {} -> {}",
                    left as f64 / (1u64 << 30) as f64, nvfp4_slots, n4, mxfp8_slots, m8);
            }
        }
    }
    engine.tide.allocate_pools().expect("allocate expert pools");
    backend.set_touch_on_alloc(false);
    // Measure instead of trusting the budget estimate: only the part of each pool that the OS
    // keeps in VRAM is used (Windows silently backs the excess with system memory).
    let (nvfp4_slots, mxfp8_slots) = if resident_fit || std::env::var_os("SMALLTIDE_POOL_CHECK").is_some() {
        let (n4, m8, line) = engine.tide.fit_pools_to_resident().expect("pool residency check");
        println!("{line}");
        (n4, m8)
    } else {
        (nvfp4_slots, mxfp8_slots)
    };
    if let (Some(init_p), Some(max_p)) = (kv_pool_pages, kv_max_pages) {
        if max_p > init_p {
            engine.configure_elastic_kv(init_p, max_p);
            println!(
                "[kv-elastic] enabled: starts at {} pages ({:.0} MiB), grows on demand up to {} pages ({:.0} MiB) by borrowing NVFP4 slots",
                init_p,
                (init_p * single_page_bytes) as f64 / (1u64 << 20) as f64,
                max_p,
                (max_p * single_page_bytes) as f64 / (1u64 << 20) as f64
            );
        }
    }
    engine.init_vram_pressure();
    let _ = &resident_split;
    if let Some(p) = priors {
        engine.tide.scheduler.install_priors(PriorsStore {
            priors: p,
            path: s.priors_path.clone(),
            newest_share: s.priors_newest_share,
            prior_weight: s.prior_weight,
            update: s.priors_update,
        });
    }
    // A missing expert is copied in for a prefill chunk when its routing share summed over the
    // chunk reaches this many tokens' worth; below it the expert is skipped and the rest
    // renormalized. The default grows with the chunk (1.0 up to 512 rows, 2.0 at 1024): a larger
    // chunk sums more rows, and at 1024 rows a threshold of 2.0 skips less routing weight than
    // 1.0 did with 256-row chunks while copying fewer experts.
    let min_share_default = (smalltide_model_inkling2::engine::prefill_chunk() as f32 / 512.0).max(1.0);
    engine.prefill_min_share = parse("SMALLTIDE_PREFILL_MIN_SHARE", min_share_default, "tokens of routing share");
    engine.tide.scheduler.rescue_budget = parse("SMALLTIDE_RESCUE_BUDGET", 4usize, "rescues per token");
    let opt_u = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<usize>().ok());
    let (bp, bc, bd) = (
        opt_u("SMALLTIDE_RESCUE_BUDGET_PRELUDE"),
        opt_u("SMALLTIDE_RESCUE_BUDGET_CORE"),
        opt_u("SMALLTIDE_RESCUE_BUDGET_CODA"),
    );
    if bp.is_some() || bc.is_some() || bd.is_some() {
        let def = engine.tide.scheduler.effective_zone_budgets(1);
        engine.tide.scheduler.rescue_zone_budgets = Some([
            bp.unwrap_or(def[0]),
            bc.unwrap_or(def[1]),
            bd.unwrap_or(def[2]),
        ]);
    }
    engine.tide.scheduler.loop_core_gate = std::env::var("SMALLTIDE_RESCUE_THRESHOLD_CORE").ok().and_then(|v| v.trim().parse::<f32>().ok());
    {
        let must_tau: f32 = parse("SMALLTIDE_RESCUE_MUST_THRESHOLD", 0.25f32, "a routing share in [0, 1] (0 = off)");
        engine.tide.scheduler.rescue_must_threshold = (must_tau > 0.0 && must_tau <= 1.0).then_some(must_tau);
        if let Some(m) = engine.tide.scheduler.rescue_must_threshold {
            if matches!(s.rescue_policy, RescuePolicy::Threshold(_)) {
                println!(
                    "[rescue] must-rescue threshold: {:.2} (missing experts >= {:.0}% routing weight always rescue regardless of budget/auto-gate)",
                    m,
                    m * 100.0
                );
            }
        }
    }
    // Auto gate: each block's gate starts at the value above and is steered so the block spends
    // about SMALLTIDE_RESCUE_AUTO_TARGET of its rescue budget.
    {
        let mut auto = smalltide_tide::scheduler::AutoGate::default();
        auto.enabled = parse::<u8>("SMALLTIDE_RESCUE_AUTO_GATE", 0, "0 or 1") != 0;
        auto.target = parse("SMALLTIDE_RESCUE_AUTO_TARGET", auto.target, "a share of the budget in (0, 1]");
        auto.min_gate = parse("SMALLTIDE_RESCUE_AUTO_MIN", auto.min_gate, "a routing share in [0, 1]");
        auto.max_gate = parse("SMALLTIDE_RESCUE_AUTO_MAX", auto.max_gate, "a routing share in [0, 1]");
        engine.tide.scheduler.set_auto_gate(auto);
        let auto = engine.tide.scheduler.auto_gate();
        if auto.enabled && matches!(s.rescue_policy, RescuePolicy::Threshold(_)) {
            println!(
                "[rescue] auto gate: each block's gate is steered to use {:.0}% of its rescue budget (gate kept within {:.2}..{:.2})",
                auto.target * 100.0,
                auto.min_gate,
                auto.max_gate
            );
        }
    }
    engine.prefill_chunk_swaps = parse("SMALLTIDE_PREFILL_CHUNK_SWAPS", 96usize, "a swap count");
    engine.anticipate_swaps = parse("SMALLTIDE_ANTICIPATE_SWAPS", 256usize, "a swap count");
    engine.periodic_rebalance_swaps = parse("SMALLTIDE_PERIODIC_REBALANCE_SWAPS", 0usize, "a swap count");
    engine.anticipate_wait = parse::<u8>("SMALLTIDE_ANTICIPATE_WAIT", 0, "0 or 1") != 0;
    engine.tide.scheduler.cache.swap_hysteresis =
        parse("SMALLTIDE_SWAP_HYSTERESIS", smalltide_tide::cache::SWAP_HYSTERESIS, "a factor >= 1").max(1.0);
    engine.tide.scheduler.async_hysteresis = parse("SMALLTIDE_ASYNC_HYSTERESIS", 1.10f64, "a factor >= 1");
    let preload_ops = engine.tide.scheduler.plan_pre_prefill(None);
    engine.tide.execute_transfers(&preload_ops, true, false).expect("Mode 1 pre-prefill");
    backend.sync_stream(engine.tide.copy_stream).expect("sync prefill DMA");

    let gib = (1u64 << 30) as f64;
    if let Some((usage, resident)) = backend.resident_vram_info() {
        println!(
            "[VRAM residency] process usage {:.2} GiB vs resident budget {:.2} GiB (DXGI){}",
            usage as f64 / gib,
            resident as f64 / gib,
            if usage > resident {
                format!(
                    " -> ~{:.2} GiB of 'VRAM' is backed by system memory (read over PCIe); close other GPU apps or lower SMALLTIDE_NVFP4_SLOTS",
                    (usage - resident) as f64 / gib
                )
            } else {
                String::new()
            }
        );
    }
    let info = backend.device_info().expect("device_info ready");
    if have_priors {
        let sched = &engine.tide.scheduler;
        let p = &sched.priors_store.as_ref().unwrap().priors;
        let cov = p.coverage(&cfg_for_log(), |i| {
            let id = sched.cache.expert_from_flat(i);
            !sched.cache.entry(id).vram_slot.is_missing()
        });
        println!("[priors] resident set covers {:.1}% of the expected routing mass per token", cov * 100.0);
    }
    let (pre, core, coda) = engine.tide.scheduler.cache.count_vram_resident();
    let (pinned_cnt, pinned_bytes) = engine.tide.ram_pinned_stats();
    let inplace_on = std::env::var("SMALLTIDE_INPLACE_LRU")
        .map(|v| v.trim() != "0" && !v.trim().eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    let lru_tag = if inplace_on && engine.tide.is_all_ram_backed() {
        format!(" [In-Place LRU + 2-Pass Overlap, pinned {pinned_cnt} ({:.2} GiB)]", pinned_bytes as f64 / gib)
    } else if pinned_cnt > 0 {
        format!(" [pinned {pinned_cnt} ({:.2} GiB)]", pinned_bytes as f64 / gib)
    } else {
        String::new()
    };
    println!(
        "[Ready in {:.2}s] VRAM free: {:.2}/{:.2} GiB | KV({} ctx): {:.2} GiB | Experts resident: pre={}, core={}/1536, coda={} (slots nvfp4={}, mxfp8={}{}) | RAM warm: {}{} | Rescue: {:?}",
        t_start.elapsed().as_secs_f64(),
        info.free_vram_bytes as f64 / gib,
        info.total_vram_bytes as f64 / gib,
        s.max_ctx,
        engine.kv_vram_bytes() as f64 / gib,
        pre,
        core,
        coda,
        nvfp4_slots,
        mxfp8_slots,
        if mxfp8_host_mapped { " host-mapped" } else { "" },
        engine.tide.scheduler.cache.count_ram_resident(),
        lru_tag,
        s.rescue_policy,
    );
    Loaded { engine, tok, backend, nvfp4_slots, mxfp8_slots }
}

fn cfg_for_log() -> Inkling2Config {
    Inkling2Config::default()
}

/// Finds a bundled seed priors file on fresh installs (`profiles/inkling2-mini-priors.json`).
fn load_seed_priors() -> Option<(PathBuf, TidePriors)> {
    let mut candidates = Vec::new();
    match var("SMALLTIDE_PRIORS_SEED").as_deref() {
        Some("off") | Some("0") => return None,
        Some(p) => candidates.push(PathBuf::from(p)),
        None => {
            candidates.push(PathBuf::from("profiles").join("inkling2-mini-priors.json"));
            if let Ok(exe) = std::env::current_exe() {
                if let Some(dir) = exe.parent() {
                    candidates.push(dir.join("profiles").join("inkling2-mini-priors.json"));
                }
            }
        }
    }
    for cand in candidates {
        if cand.exists() {
            match TidePriors::load_from_file(&cand) {
                Ok(p) if !p.is_empty() => return Some((cand, p)),
                Ok(_) => {}
                Err(e) => eprintln!("[priors] ignoring seed {}: {e}", cand.display()),
            }
        }
    }
    None
}

/// Prints where configuration came from (once, at startup).
pub fn describe_source(loaded: &Option<PathBuf>) {
    match loaded {
        Some(p) => println!("[config] loaded {}", p.display()),
        None => println!("[config] no .env found (using defaults / process environment; see .env.headless.example & .env.monitor.example)"),
    }
}
