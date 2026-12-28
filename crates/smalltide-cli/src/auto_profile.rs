//! Hardware-aware `.env` profile generator for Inkling-2-Mini (`smalltide-cli auto-profile`).
//!
//! Probes the active GPU (NVIDIA CUDA or AMD HIP), total & remaining resident VRAM (via DXGI
//! WDDM budget on Windows or runtime/sysfs free VRAM on Linux — automatically distinguishing
//! headless vs monitor-attached GPUs), and available host RAM, then emits an optimal `.env`.

use crate::gpu::GpuBackend;
use smalltide_core::ComputeBackend;
use std::fmt::Write as _;
use std::io::{BufRead, IsTerminal, Write as _};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    Cuda,
    Hip,
}

impl BackendKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cuda => "cuda",
            Self::Hip => "hip",
        }
    }
}

#[derive(Debug, Clone)]
pub struct HardwareSpec {
    pub backend: BackendKind,
    pub gpu_name: String,
    pub total_vram_bytes: u64,
    pub usable_vram_bytes: u64,
    pub total_ram_bytes: u64,
    pub avail_ram_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct InklingProfile {
    pub tier_label: &'static str,
    pub backend: BackendKind,
    pub model_dir: String,
    pub loop_detect: bool,
    pub max_ctx: usize,
    pub kv_initial_tokens: usize,
    pub kv_fmt: &'static str,
    pub dense_fmt: &'static str,
    pub lanes: usize,
    pub ram_gb: usize,
    pub prefill_chunk: usize,
    pub attn_vtiles: &'static str,
    pub attn_vtiles_max: Option<usize>,
    pub prefix_snapshots: usize,
    pub prefix_tokens: usize,
    pub rescue_threshold: &'static str,
    pub rescue_threshold_core: &'static str,
    pub rescue_auto_min: &'static str,
    pub rescue_budgets: (usize, usize, usize),
    pub swap_hysteresis: Option<&'static str>,
    pub resident_margin_mb: usize,
    pub resident_tail_mb: usize,
    pub vram_headroom_mb: Option<usize>,
    pub vram_pressure_budget_mb: Option<usize>,
}

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const MIB: f64 = 1024.0 * 1024.0;
const QWEN4_ALL_EXPERTS_PLUS_SLACK_MB: usize = 17_400;
const QWEN4_MIN_EXPERT_VRAM_MB: usize = 2_048;
const NEMOCHONK_MIN_EXPERT_VRAM_MB: usize = 4_096;

/// Reads `(total_ram_bytes, available_ram_bytes)` from the OS without external crates.
pub fn query_system_ram() -> (u64, u64) {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct MemoryStatusEx {
            dw_length: u32,
            dw_memory_load: u32,
            ull_total_phys: u64,
            ull_avail_phys: u64,
            ull_total_page_file: u64,
            ull_avail_page_file: u64,
            ull_total_virtual: u64,
            ull_avail_virtual: u64,
            ull_avail_extended_virtual: u64,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
        }
        let mut st = MemoryStatusEx {
            dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
            dw_memory_load: 0,
            ull_total_phys: 0,
            ull_avail_phys: 0,
            ull_total_page_file: 0,
            ull_avail_page_file: 0,
            ull_total_virtual: 0,
            ull_avail_virtual: 0,
            ull_avail_extended_virtual: 0,
        };
        let ok = unsafe { GlobalMemoryStatusEx(&mut st) };
        if ok != 0 && st.ull_total_phys > 0 {
            return (st.ull_total_phys, st.ull_avail_phys);
        }
        (32 * 1024 * 1024 * 1024, 16 * 1024 * 1024 * 1024)
    }

    #[cfg(not(windows))]
    {
        let mut total = 0u64;
        let mut avail = 0u64;
        if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                        total = kb * 1024;
                    }
                } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
                    if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                        avail = kb * 1024;
                    }
                }
            }
        }
        if total == 0 {
            total = 32 * 1024 * 1024 * 1024;
        }
        if avail == 0 {
            avail = total / 2;
        }
        (total, avail)
    }
}

/// Resolves Qwen4 model/drafter directories: explicit `--model-dir` /
/// `--dflash2-dir` win, then pre-set `SMALLTIDE_MODEL_DIR` /
/// `SMALLTIDE_DFLASH2_DIR` environment variables (ignoring Inkling-2 paths that
/// `main` may have loaded from `./.env`), then the repo-relative defaults.
/// The drafter defaults to a sibling of the model dir so models living outside
/// the repo (e.g. on a second SSD) keep their drafter next to them.
fn resolve_qwen4_dirs(
    model_arg: Option<String>,
    env_model: Option<String>,
    dflash_arg: Option<String>,
    env_dflash: Option<String>,
    stock: bool,
) -> (String, String) {
    let is_other_engine = |s: &String| {
        let lower = s.to_ascii_lowercase();
        lower.contains("inkling") || lower.contains("glm5") || lower.contains("glm-5")
    };
    let env_model = env_model.filter(|s| !is_other_engine(s));
    let env_dflash = env_dflash.filter(|s| !is_other_engine(s));
    let model_dir = model_arg.or(env_model).unwrap_or_else(|| {
        if stock {
            "models/Qwen4-35B-A3B-NVFP4".to_string()
        } else {
            "models/Qwen4-35B-A3B-Unbound-NVFP4".to_string()
        }
    });
    let dflash2_dir = dflash_arg.or(env_dflash).unwrap_or_else(|| {
        match Path::new(&model_dir).parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent
                .join("Qwen4-35B-A3B-Dflash2")
                .to_string_lossy()
                .into_owned(),
            _ => "models/Qwen4-35B-A3B-Dflash2".to_string(),
        }
    });
    (model_dir, dflash2_dir)
}

/// Detects NVIDIA GB10 / DGX Spark unified-memory systems (`sm_121`, 128 GB LPDDR5X).
pub fn is_dgx_spark(hw: &HardwareSpec) -> bool {
    if hw.backend != BackendKind::Cuda {
        return false;
    }
    let name = hw.gpu_name.to_ascii_lowercase();
    name.contains("gb10") || name.contains("dgx spark")
}

/// Probes the active GPU and host memory to build a `HardwareSpec`.
pub fn probe_hardware() -> smalltide_core::Result<HardwareSpec> {
    let gpu = GpuBackend::new_auto()?;
    let backend = match &gpu {
        GpuBackend::Cuda(_) => BackendKind::Cuda,
        GpuBackend::Hip(_) => BackendKind::Hip,
    };
    let info = gpu.device_info()?;
    let total_vram_bytes = info.total_vram_bytes as u64;
    let raw_usable_vram = gpu
        .resident_vram_info()
        .map(|(used, cap)| cap.saturating_sub(used))
        .unwrap_or(info.free_vram_bytes as u64)
        .min(total_vram_bytes);
    let (total_ram_bytes, avail_ram_bytes) = query_system_ram();
    let mut hw = HardwareSpec {
        backend,
        gpu_name: info.device_name,
        total_vram_bytes,
        usable_vram_bytes: raw_usable_vram,
        total_ram_bytes,
        avail_ram_bytes,
    };
    // On unified-memory GB10 (DGX Spark), `cuMemGetInfo` free excludes reclaimable Linux page
    // cache (`buff/cache`), which can temporarily under-report free memory after model downloads.
    // Reclaimable `MemAvailable` minus a 6 GiB OS reserve reflects true usable unified memory.
    if is_dgx_spark(&hw) {
        let reserve = 6u64 * 1024 * 1024 * 1024;
        let unified_avail = avail_ram_bytes.saturating_sub(reserve).min(total_vram_bytes);
        hw.usable_vram_bytes = hw.usable_vram_bytes.max(unified_avail);
    }
    Ok(hw)
}

/// Default VRAM headroom displayed in the interactive prompt (pressing Enter keeps the built-in
/// auto-profile defaults untouched).
fn default_headroom_display_gib(hw: &HardwareSpec) -> f64 {
    let total_gib = hw.total_vram_bytes as f64 / GIB;
    if total_gib >= 25.0 {
        2.0
    } else if total_gib >= 18.5 {
        1.5
    } else {
        1.0
    }
}

/// Parses user input from the interactive VRAM headroom prompt.
/// Empty/whitespace input returns `None` (keep built-in defaults).
/// Non-negative finite floats return `Some(gb)`. Invalid input logs a warning and returns `None`.
fn parse_headroom_input(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    match trimmed.parse::<f64>() {
        Ok(v) if v.is_finite() && v >= 0.0 => Some(v),
        _ => {
            eprintln!(
                "[auto-profile] WARNING: invalid VRAM headroom {trimmed:?}; using default."
            );
            None
        }
    }
}

/// Reads an optional VRAM headroom override interactively from the terminal.
/// On Unix, opens `/dev/tty` directly so `curl ... | bash` installers can still prompt cleanly.
/// Returns `None` if no interactive TTY is available or if the user presses Enter.
fn prompt_vram_headroom_gib(hw: &HardwareSpec) -> Option<f64> {
    let default_gib = default_headroom_display_gib(hw);
    let total_gib = hw.total_vram_bytes as f64 / GIB;
    let usable_gib = hw.usable_vram_bytes as f64 / GIB;

    #[cfg(unix)]
    {
        if let Ok(tty) = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open("/dev/tty")
        {
            let mut writer = match tty.try_clone() {
                Ok(w) => w,
                Err(_) => return None,
            };
            let mut reader = std::io::BufReader::new(tty);
            let _ = writeln!(
                writer,
                "[auto-profile] Detected GPU: {} ({total_gib:.1} GiB total, {usable_gib:.1} GiB free)",
                hw.gpu_name
            );
            let _ = write!(
                writer,
                "[auto-profile] VRAM headroom to keep free for OS/apps/games in GiB [Enter = default ({default_gib:.1} GiB)]: "
            );
            let _ = writer.flush();
            let mut line = String::new();
            return match reader.read_line(&mut line) {
                Ok(n) if n > 0 => parse_headroom_input(&line),
                _ => None,
            };
        }
    }

    if !std::io::stdin().is_terminal() {
        return None;
    }

    println!(
        "[auto-profile] Detected GPU: {} ({total_gib:.1} GiB total, {usable_gib:.1} GiB free)",
        hw.gpu_name
    );
    print!(
        "[auto-profile] VRAM headroom to keep free for OS/apps/games in GiB [Enter = default ({default_gib:.1} GiB)]: "
    );
    let _ = std::io::stdout().flush();

    let mut line = String::new();
    match std::io::stdin().lock().read_line(&mut line) {
        Ok(n) if n > 0 => parse_headroom_input(&line),
        _ => None,
    }
}

/// Applies an explicit user-requested VRAM headroom (in GiB) to a `HardwareSpec`.
///
/// Returns `(effective_hw, headroom_mb, pressure_budget_mb)`:
/// - `effective_hw.usable_vram_bytes` is capped at `min(hw.usable_vram_bytes, hw.total_vram_bytes - headroom)`
///   when `headroom_mb > 0` (leaving `hw.usable_vram_bytes` unchanged when `headroom_gb == 0`).
/// - `headroom_mb` is `Some((headroom_gb.max(0.0) * 1024.0).round() as usize)`.
/// - `pressure_budget_mb` is `Some(total_vram_mb.saturating_sub(headroom_mb))` when `headroom_mb > 0`
///   and the GPU is not DGX Spark unified memory, else `None`.
pub fn apply_vram_headroom(
    hw: &HardwareSpec,
    headroom_gb: f64,
) -> (HardwareSpec, Option<usize>, Option<usize>) {
    let clamped_gb = if headroom_gb.is_finite() {
        headroom_gb.max(0.0)
    } else {
        0.0
    };
    let headroom_mb = (clamped_gb * 1024.0).round() as usize;
    let total_vram_mb = (hw.total_vram_bytes as f64 / MIB).floor() as usize;
    let mut effective_hw = hw.clone();
    if headroom_mb > 0 {
        let target_headroom_bytes = (headroom_mb as u64) * 1024 * 1024;
        effective_hw.usable_vram_bytes = hw
            .total_vram_bytes
            .saturating_sub(target_headroom_bytes)
            .min(hw.usable_vram_bytes);
    }
    let pressure_budget_mb = if headroom_mb > 0 && !is_dgx_spark(hw) {
        Some(total_vram_mb.saturating_sub(headroom_mb))
    } else {
        None
    };
    (effective_hw, Some(headroom_mb), pressure_budget_mb)
}

fn write_headroom_env(
    s: &mut String,
    headroom_mb: Option<usize>,
    pressure_budget_mb: Option<usize>,
) {
    if let Some(mb) = headroom_mb {
        if let Some(budget_mb) = pressure_budget_mb {
            let gb = mb as f64 / 1024.0;
            let _ = writeln!(
                s,
                "# Reserve ~{gb:.1} GiB VRAM free for OS/apps/games via Elastic VRAM."
            );
            let _ = writeln!(s, "SMALLTIDE_VRAM_HEADROOM_MB={mb}");
            let _ = writeln!(s, "SMALLTIDE_VRAM_PRESSURE_BUDGET_MB={budget_mb}");
        } else {
            let _ = writeln!(s, "SMALLTIDE_VRAM_HEADROOM_MB={mb}");
        }
    }
}

fn safe_ram_gb(avail_ram_gib: f64, reserve_gib: f64, min_gb: usize, max_gb: usize) -> usize {
    let budget = (avail_ram_gib - reserve_gib).floor();
    if budget <= min_gb as f64 {
        min_gb
    } else {
        (budget as usize).min(max_gb)
    }
}

/// Pure profile planner: maps detected GPU/VRAM/RAM to the best Inkling-2-Mini settings.
pub fn plan_inkling_profile(hw: &HardwareSpec, model_dir: String, stock: bool) -> InklingProfile {
    let usable_gib = hw.usable_vram_bytes as f64 / GIB;
    let avail_ram_gib = hw.avail_ram_bytes as f64 / GIB;
    let is_cuda = hw.backend == BackendKind::Cuda;
    let loop_detect = stock || !model_dir.to_ascii_lowercase().contains("noloop");

    if is_dgx_spark(hw) {
        let max_ctx = 524_288;
        InklingProfile {
            tier_label: "NVIDIA GB10 / DGX Spark (128 GB unified memory, 100% resident, BF16 dense, upfront 512K FP8 KV)",
            backend: hw.backend,
            model_dir,
            loop_detect,
            max_ctx,
            kv_initial_tokens: max_ctx,
            kv_fmt: "fp8",
            dense_fmt: "bf16",
            lanes: 8,
            ram_gb: 2,
            prefill_chunk: 6144,
            attn_vtiles: "all",
            attn_vtiles_max: Some(max_ctx),
            prefix_snapshots: 4,
            prefix_tokens: 262_144,
            rescue_threshold: "0.10",
            rescue_threshold_core: "0.10",
            rescue_auto_min: "0.10",
            rescue_budgets: (25, 24, 30),
            swap_hysteresis: None,
            resident_margin_mb: 768,
            resident_tail_mb: 512,
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    } else if usable_gib >= 40.0 {
        let max_ctx = if usable_gib >= 64.0 { 524_288 } else { 262_144 };
        let lanes = if usable_gib >= 64.0 { 8 } else { 4 };
        InklingProfile {
            tier_label: "48-96 GB workstation (100% resident, BF16 dense, upfront FP8 KV)",
            backend: hw.backend,
            model_dir,
            loop_detect,
            max_ctx,
            kv_initial_tokens: max_ctx,
            kv_fmt: "fp8",
            dense_fmt: "bf16",
            lanes,
            ram_gb: safe_ram_gb(avail_ram_gib, 6.0, 2, 4),
            prefill_chunk: if is_cuda { 6144 } else { 1024 },
            attn_vtiles: "all",
            attn_vtiles_max: Some(max_ctx),
            prefix_snapshots: if avail_ram_gib < 16.0 { 2 } else { 4 },
            prefix_tokens: max_ctx.min(262_144),
            rescue_threshold: "0.10",
            rescue_threshold_core: "0.10",
            rescue_auto_min: "0.10",
            rescue_budgets: (25, 24, 30),
            swap_hysteresis: None,
            resident_margin_mb: 768,
            resident_tail_mb: 512,
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    } else if usable_gib >= 25.0 {
        let prefill_chunk = if is_cuda {
            if usable_gib >= 29.0 { 4096 } else { 2048 }
        } else {
            1024
        };
        InklingProfile {
            tier_label: "32 GB class (100% resident, BF16 dense, elastic 64K->256K FP8 KV)",
            backend: hw.backend,
            model_dir,
            loop_detect,
            max_ctx: 262_144,
            kv_initial_tokens: 65_536,
            kv_fmt: "fp8",
            dense_fmt: "bf16",
            lanes: 4,
            ram_gb: safe_ram_gb(avail_ram_gib, 6.0, 2, 6),
            prefill_chunk,
            attn_vtiles: "all",
            attn_vtiles_max: Some(131_072),
            prefix_snapshots: if avail_ram_gib < 16.0 { 2 } else { 4 },
            prefix_tokens: 131_072,
            rescue_threshold: "0.08",
            rescue_threshold_core: "0.07",
            rescue_auto_min: "0.09",
            rescue_budgets: (25, 24, 30),
            swap_hysteresis: None,
            resident_margin_mb: 768,
            resident_tail_mb: 512,
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    } else if usable_gib >= 18.5 {
        let dense_fmt = if usable_gib >= 21.5 { "bf16" } else { "fp8" };
        InklingProfile {
            tier_label: if dense_fmt == "bf16" {
                "24 GB headless class (~100% resident, BF16 dense, elastic 32K->192K FP8 KV)"
            } else {
                "24 GB display class (~98-100% resident, FP8 dense, elastic 32K->192K FP8 KV)"
            },
            backend: hw.backend,
            model_dir,
            loop_detect,
            max_ctx: 196_608,
            kv_initial_tokens: 32_768,
            kv_fmt: "fp8",
            dense_fmt,
            lanes: 4,
            ram_gb: safe_ram_gb(avail_ram_gib, 6.0, 2, 10),
            prefill_chunk: 1024,
            attn_vtiles: "local",
            attn_vtiles_max: None,
            prefix_snapshots: if avail_ram_gib < 14.0 { 2 } else { 4 },
            prefix_tokens: 196_608,
            rescue_threshold: "0.07",
            rescue_threshold_core: "0.07",
            rescue_auto_min: "0.09",
            rescue_budgets: (25, 24, 30),
            swap_hysteresis: None,
            resident_margin_mb: 768,
            resident_tail_mb: 512,
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    } else if usable_gib >= 13.7 {
        let prefill_chunk = if !is_cuda && usable_gib >= 14.3 { 1024 } else { 512 };
        // On 24-32 GB+ DRAM hosts (avail >= 20 GiB), allocate 16 GiB Tier-1 RAM so all 3,072
        // experts (~14.6 GiB) stay RAM-backed for In-Place Per-Layer LRU + 2-Pass Hit/Rescue overlap.
        let ram_gb = if avail_ram_gib >= 20.0 {
            16
        } else {
            safe_ram_gb(avail_ram_gib, 5.0, 2, 12)
        };
        InklingProfile {
            tier_label: if avail_ram_gib >= 20.0 {
                "16 GB headless class (TideLM In-Place LRU + 2-pass DMA overlap, FP8 dense, elastic 32K->192K k8v4 KV)"
            } else {
                "16 GB headless class (TideLM adaptive residency, FP8 dense, elastic 32K->192K k8v4 KV)"
            },
            backend: hw.backend,
            model_dir,
            loop_detect,
            max_ctx: 196_608,
            kv_initial_tokens: 32_768,
            kv_fmt: "k8v4",
            dense_fmt: "fp8",
            lanes: 4,
            ram_gb,
            prefill_chunk,
            attn_vtiles: "local",
            attn_vtiles_max: None,
            prefix_snapshots: if avail_ram_gib < 14.0 { 2 } else { 4 },
            prefix_tokens: 196_608,
            rescue_threshold: "0.07",
            rescue_threshold_core: "0.07",
            rescue_auto_min: "0.09",
            rescue_budgets: (25, 24, 30),
            swap_hysteresis: None,
            resident_margin_mb: 768,
            resident_tail_mb: 512,
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    } else if usable_gib >= 11.5 {
        let lanes = if usable_gib >= 12.5 { 4 } else { 2 };
        let ram_gb = if avail_ram_gib >= 20.0 {
            16
        } else {
            safe_ram_gb(avail_ram_gib, 5.0, 2, 12)
        };
        InklingProfile {
            tier_label: if avail_ram_gib >= 20.0 {
                "16 GB display-attached class (TideLM In-Place LRU + 2-pass DMA overlap, FP8 dense, elastic 32K->128K k8v4 KV)"
            } else {
                "16 GB display-attached class (TideLM adaptive residency, FP8 dense, elastic 32K->128K k8v4 KV)"
            },
            backend: hw.backend,
            model_dir,
            loop_detect,
            max_ctx: 131_072,
            kv_initial_tokens: 32_768,
            kv_fmt: "k8v4",
            dense_fmt: "fp8",
            lanes,
            ram_gb,
            prefill_chunk: 512,
            attn_vtiles: "local",
            attn_vtiles_max: None,
            prefix_snapshots: if avail_ram_gib < 14.0 { 2 } else { 4 },
            prefix_tokens: 131_072,
            rescue_threshold: "0.10",
            rescue_threshold_core: "0.08",
            rescue_auto_min: "0.10",
            rescue_budgets: (18, 18, 22),
            swap_hysteresis: Some("1.05"),
            resident_margin_mb: 768,
            resident_tail_mb: 512,
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    } else {
        // 10-12 GB GPU class (~8.5-11.4 GiB usable VRAM): lean 1-lane + 16K->128K elastic k8v4 KV
        // + 256 prefill chunk + tighter WDDM margins to maximize Loop Core NVFP4 residency, with
        // 16 GiB Tier-1 Pinned RAM shadow on 24-32 GB+ RAM hosts for lossless In-Place Per-Layer LRU!
        let ram_gb = if avail_ram_gib >= 20.0 {
            16
        } else {
            safe_ram_gb(avail_ram_gib, 4.5, 4, 12)
        };
        InklingProfile {
            tier_label: if avail_ram_gib >= 20.0 {
                "10-12 GB class (TideLM In-Place LRU + 2-pass DMA overlap, FP8 dense + Pinned RAM, elastic 16K->128K k8v4 KV)"
            } else {
                "10-12 GB / constrained VRAM class (TideLM adaptive residency, FP8 dense, elastic 16K->64K k8v4 KV)"
            },
            backend: hw.backend,
            model_dir,
            loop_detect,
            max_ctx: if avail_ram_gib >= 20.0 { 131_072 } else { 65_536 },
            kv_initial_tokens: 16_384,
            kv_fmt: "k8v4",
            dense_fmt: "fp8",
            lanes: 1,
            ram_gb,
            prefill_chunk: 256,
            attn_vtiles: "local",
            attn_vtiles_max: None,
            prefix_snapshots: 2,
            prefix_tokens: 65_536,
            rescue_threshold: "0.10",
            rescue_threshold_core: "0.08",
            rescue_auto_min: "0.10",
            rescue_budgets: (18, 18, 22),
            swap_hysteresis: Some("1.05"),
            resident_margin_mb: 512,
            resident_tail_mb: 256,
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    }
}

pub fn plan_inkling_profile_with_headroom(
    hw: &HardwareSpec,
    model_dir: String,
    stock: bool,
    headroom_gb: Option<f64>,
) -> InklingProfile {
    let Some(gb) = headroom_gb else {
        return plan_inkling_profile(hw, model_dir, stock);
    };
    let (effective_hw, headroom_mb, pressure_budget_mb) = apply_vram_headroom(hw, gb);
    let mut profile = plan_inkling_profile(&effective_hw, model_dir, stock);
    if let Some(mb) = headroom_mb.filter(|&m| m > 0) {
        profile.resident_margin_mb = profile.resident_margin_mb.max(mb);
    }
    profile.vram_headroom_mb = headroom_mb;
    profile.vram_pressure_budget_mb = pressure_budget_mb;
    profile
}

pub fn render_dotenv(hw: &HardwareSpec, p: &InklingProfile) -> String {
    let mut s = String::with_capacity(2048);
    let _ = writeln!(s, "# SmallTide auto-generated configuration for Inkling-2-Mini");
    let _ = writeln!(s, "# Detected GPU  : {} ({})", hw.gpu_name, p.backend.as_str());
    let _ = writeln!(
        s,
        "# Detected VRAM : {:.2} GiB usable / {:.2} GiB total",
        hw.usable_vram_bytes as f64 / GIB,
        hw.total_vram_bytes as f64 / GIB
    );
    let _ = writeln!(
        s,
        "# Detected RAM  : {:.1} GiB available / {:.1} GiB total",
        hw.avail_ram_bytes as f64 / GIB,
        hw.total_ram_bytes as f64 / GIB
    );
    let _ = writeln!(s, "# Profile tier  : {}", p.tier_label);
    let _ = writeln!(s, "# Re-run `smalltide-cli auto-profile --force` anytime to regenerate.");
    let _ = writeln!(s);
    let _ = writeln!(s, "# --- Backend ----------------------------------------------------------------------------------");
    let _ = writeln!(s, "SMALLTIDE_BACKEND={}", p.backend.as_str());
    let _ = writeln!(s);
    let _ = writeln!(s, "# --- Model & context --------------------------------------------------------------------------");
    let _ = writeln!(s, "SMALLTIDE_MODEL_DIR={}", p.model_dir);
    let _ = writeln!(s, "SMALLTIDE_MAX_CTX={}", p.max_ctx);
    let _ = writeln!(s, "SMALLTIDE_MAX_TOKENS={}", p.max_ctx);
    let _ = writeln!(s, "SMALLTIDE_KV_TOKENS={}", p.max_ctx);
    let _ = writeln!(s, "SMALLTIDE_KV_INITIAL_TOKENS={}", p.kv_initial_tokens);
    let _ = writeln!(s, "SMALLTIDE_KV_FMT={}", p.kv_fmt);
    let _ = writeln!(s, "SMALLTIDE_DENSE_FMT={}", p.dense_fmt);
    let _ = writeln!(s, "SMALLTIDE_LANES={}", p.lanes);
    let _ = writeln!(s);
    let _ = writeln!(s, "# --- Expert residency (TideLM) ----------------------------------------------------------------");
    if is_dgx_spark(hw) {
        let _ = writeln!(s, "SMALLTIDE_NVFP4_SLOTS=2560");
        let _ = writeln!(s, "SMALLTIDE_MXFP8_SLOTS=512");
        let _ = writeln!(s, "SMALLTIDE_MXFP8_HOST=off");
        let _ = writeln!(s, "SMALLTIDE_POOL_BUDGET=device");
    } else {
        let _ = writeln!(s, "SMALLTIDE_NVFP4_SLOTS=auto");
        let _ = writeln!(s, "SMALLTIDE_MXFP8_SLOTS=auto");
        let _ = writeln!(s, "SMALLTIDE_MXFP8_HOST=off");
        let _ = writeln!(s, "SMALLTIDE_POOL_BUDGET=resident");
    }
    let _ = writeln!(s, "SMALLTIDE_RESIDENT_MARGIN_MB={}", p.resident_margin_mb);
    let _ = writeln!(s, "SMALLTIDE_RESIDENT_TAIL_MB={}", p.resident_tail_mb);
    let _ = writeln!(s, "SMALLTIDE_RAM_GB={}", p.ram_gb);
    write_headroom_env(&mut s, p.vram_headroom_mb, p.vram_pressure_budget_mb);
    let _ = writeln!(s);
    let _ = writeln!(s, "# --- Inline miss rescue & swap tuning ---------------------------------------------------------");
    let _ = writeln!(s, "SMALLTIDE_RESCUE_MODE=threshold");
    let _ = writeln!(s, "SMALLTIDE_RESCUE_THRESHOLD={}", p.rescue_threshold);
    let _ = writeln!(s, "SMALLTIDE_RESCUE_THRESHOLD_CORE={}", p.rescue_threshold_core);
    let _ = writeln!(s, "SMALLTIDE_RESCUE_MUST_THRESHOLD=0.25");
    let _ = writeln!(s, "SMALLTIDE_RESCUE_WAIT=spin");
    let _ = writeln!(s, "SMALLTIDE_RESCUE_AUTO_GATE=1");
    let _ = writeln!(s, "SMALLTIDE_RESCUE_AUTO_MIN={}", p.rescue_auto_min);
    let _ = writeln!(s, "SMALLTIDE_RESCUE_BUDGET_PRELUDE={}", p.rescue_budgets.0);
    let _ = writeln!(s, "SMALLTIDE_RESCUE_BUDGET_CORE={}", p.rescue_budgets.1);
    let _ = writeln!(s, "SMALLTIDE_RESCUE_BUDGET_CODA={}", p.rescue_budgets.2);
    let _ = writeln!(s, "SMALLTIDE_RESCUE_RING_MXFP8=8");
    let _ = writeln!(s, "SMALLTIDE_RESCUE_RING_NVFP4=8");
    if let Some(hyst) = p.swap_hysteresis {
        let _ = writeln!(s, "SMALLTIDE_SWAP_HYSTERESIS={hyst}");
        let _ = writeln!(s, "SMALLTIDE_SPEC_ROW_DECAY=0");
        let _ = writeln!(s, "SMALLTIDE_ASYNC_PER_TOKEN=0");
        let _ = writeln!(s, "SMALLTIDE_PERIODIC_REBALANCE_SWAPS=0");
    }
    let _ = writeln!(s);
    let _ = writeln!(s, "# --- Prefill ----------------------------------------------------------------------------------");
    let _ = writeln!(s, "SMALLTIDE_PREFILL=batched");
    let _ = writeln!(s, "SMALLTIDE_PREFILL_CHUNK={}", p.prefill_chunk);
    let _ = writeln!(s, "SMALLTIDE_ATTN_VTILES={}", p.attn_vtiles);
    if let Some(v_max) = p.attn_vtiles_max {
        let _ = writeln!(s, "SMALLTIDE_ATTN_VTILES_MAX={v_max}");
    }
    let _ = writeln!(s, "SMALLTIDE_MOE_NATIVE=0");
    let _ = writeln!(s);
    let _ = writeln!(s, "# --- Speculative decoding & prefix cache ------------------------------------------------------");
    let _ = writeln!(s, "SMALLTIDE_SPEC=1");
    let _ = writeln!(s, "SMALLTIDE_DRAFTER=auto");
    let _ = writeln!(s, "SMALLTIDE_PREFIX_SNAPSHOTS={}", p.prefix_snapshots);
    let _ = writeln!(s, "SMALLTIDE_PREFIX_TOKENS={}", p.prefix_tokens);
    let _ = writeln!(s);
    let _ = writeln!(s, "# --- Server -----------------------------------------------------------------------------------");
    let _ = writeln!(s, "SMALLTIDE_HOST=127.0.0.1");
    let _ = writeln!(s, "SMALLTIDE_PORT=8000");
    let _ = writeln!(s, "SMALLTIDE_LOOP_DETECT={}", if p.loop_detect { 1 } else { 0 });
    s
}

#[derive(Debug, Clone)]
pub struct Qwen4Profile {
    pub tier_label: &'static str,
    pub backend: BackendKind,
    pub model_dir: String,
    pub dflash2_dir: String,
    pub drafter: &'static str,
    pub max_seq: usize,
    pub kv_pool_tokens: usize,
    pub kv_initial_tokens: usize,
    pub max_tokens: usize,
    pub lanes: usize,
    pub prefill_chunk: usize,
    pub moe_native: bool,
    pub vision_max_tokens: usize,
    pub prefix_cache_mib: usize,
    pub prefix_cache_convs: usize,
    pub dense_prec: &'static str,
    pub lm_head_prec: &'static str,
    pub expert_vram_mb: usize,
    pub expert_ram_mb: usize,
    pub ple_ram_mb: usize,
    pub vram_headroom_mb: Option<usize>,
    pub vram_pressure_budget_mb: Option<usize>,
}

/// Pure profile planner: maps detected GPU/VRAM/RAM to the best Qwen4-35B-A3B-NVFP4 settings.
pub fn plan_qwen4_profile(
    hw: &HardwareSpec,
    model_dir: String,
    dflash2_dir: String,
    skip_dflash2: bool,
) -> Qwen4Profile {
    let usable_gib = hw.usable_vram_bytes as f64 / GIB;
    let avail_ram_gib = hw.avail_ram_bytes as f64 / GIB;
    let is_cuda = hw.backend == BackendKind::Cuda;
    let drafter = if skip_dflash2 { "mtp" } else { "auto" };

    if is_dgx_spark(hw) {
        Qwen4Profile {
            tier_label: "NVIDIA GB10 / DGX Spark (128 GB unified memory, 100% resident, 1M ctx, 2M shared KV pool, 8 lanes)",
            backend: hw.backend,
            model_dir,
            dflash2_dir,
            drafter,
            max_seq: 1_048_576,
            kv_pool_tokens: 2_097_152,
            kv_initial_tokens: 0,
            max_tokens: 131_072,
            lanes: 8,
            prefill_chunk: 2048,
            moe_native: true,
            vision_max_tokens: 1536,
            prefix_cache_mib: 4096,
            prefix_cache_convs: 8,
            dense_prec: "fp8",
            lm_head_prec: "fp8",
            expert_vram_mb: 0,
            expert_ram_mb: 0,
            ple_ram_mb: 1024,
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    } else if usable_gib >= 40.0 {
        let max_seq = if usable_gib >= 56.0 { 1_048_576 } else { 524_288 };
        let kv_pool_tokens = if usable_gib >= 80.0 { 2_097_152 } else { max_seq };
        let lanes = if usable_gib >= 56.0 { 4 } else { 2 };
        let pc_mib = if avail_ram_gib >= 16.0 { 4096 } else { 2048 };
        Qwen4Profile {
            tier_label: if usable_gib >= 80.0 {
                "96 GB workstation (100% resident, 1M ctx, 2M shared KV pool, 4 lanes)"
            } else {
                "48-80 GB workstation (100% resident, up to 1M ctx, 2-4 lanes)"
            },
            backend: hw.backend,
            model_dir,
            dflash2_dir,
            drafter,
            max_seq,
            kv_pool_tokens,
            kv_initial_tokens: 0,
            max_tokens: 131_072,
            lanes,
            prefill_chunk: if is_cuda { 2048 } else { 1024 },
            moe_native: is_cuda,
            vision_max_tokens: 1536,
            prefix_cache_mib: pc_mib,
            prefix_cache_convs: 8,
            dense_prec: "fp8",
            lm_head_prec: "fp8",
            expert_vram_mb: 0,
            expert_ram_mb: 0,
            ple_ram_mb: 1024,
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    } else if usable_gib >= 25.0 {
        let ram_mb = safe_ram_gb(avail_ram_gib, 4.0, 2, 4) * 1024;
        let pc_mib = if avail_ram_gib >= 12.0 { 2048 } else { 1024 };
        Qwen4Profile {
            tier_label: "32 GB GPU (100% resident to ~512K, elastic 32K->1M KV)",
            backend: hw.backend,
            model_dir,
            dflash2_dir,
            drafter,
            max_seq: 1_048_576,
            kv_pool_tokens: 1_048_576,
            kv_initial_tokens: 32_768,
            max_tokens: 131_072,
            lanes: 2,
            prefill_chunk: 512,
            moe_native: is_cuda,
            vision_max_tokens: 1536,
            prefix_cache_mib: pc_mib,
            prefix_cache_convs: 6,
            dense_prec: "fp8",
            lm_head_prec: "fp8",
            expert_vram_mb: 0,
            expert_ram_mb: ram_mb,
            ple_ram_mb: 512,
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    } else if usable_gib >= 19.0 {
        // When 100% of experts fit in VRAM (`overflow == 0`), Tier-1 RAM allocates 0 bytes.
        // If a display-attached / WSL2 24 GB GPU steps down slightly below 100% VRAM via
        // OOM backoff or elastic KV growth on a 32 GB+ RAM host, 18 GiB budget engages
        // zero-D2H In-Place Per-Layer LRU (>99% VRAM hit rate, 0 NVMe I/O).
        let ram_mb = if avail_ram_gib >= 22.0 {
            18_432
        } else {
            safe_ram_gb(avail_ram_gib, 4.0, 6, 10) * 1024
        };
        let pc_mib = if avail_ram_gib >= 12.0 { 2048 } else { 1024 };
        Qwen4Profile {
            tier_label: "24 GB GPU (~100% resident at 32K, elastic 32K->1M KV)",
            backend: hw.backend,
            model_dir,
            dflash2_dir,
            drafter,
            max_seq: 1_048_576,
            kv_pool_tokens: 1_048_576,
            kv_initial_tokens: 32_768,
            max_tokens: 131_072,
            lanes: 1,
            prefill_chunk: 256,
            moe_native: false,
            vision_max_tokens: 1536,
            prefix_cache_mib: pc_mib,
            prefix_cache_convs: 6,
            dense_prec: "fp8",
            lm_head_prec: "fp8",
            expert_vram_mb: 0,
            expert_ram_mb: ram_mb,
            ple_ram_mb: 256,
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    } else if usable_gib >= 13.8 {
        // 16 GB headless: ~14.0 GiB real VRAM with elastic 32K->256K QSA KV + 10400 MB expert pool (~60% VRAM!).
        // On 32 GB+ DRAM hosts (avail >= 22 GiB), allocate 18 GiB Tier-1 RAM budget so all 16.91 GiB of NVFP4
        // experts stay RAM-backed for In-Place Per-Layer LRU (0 D2H eviction, >95% VRAM hit rate!).
        let expert_ram_mb = if avail_ram_gib >= 22.0 {
            18_432
        } else {
            safe_ram_gb(avail_ram_gib, 4.0, 3, 8) * 1024
        };
        let pc_mib = if avail_ram_gib >= 10.0 { 512 } else { 256 };
        Qwen4Profile {
            tier_label: if avail_ram_gib >= 22.0 {
                "16 GB headless (TideLM In-Place LRU + 2-pass DMA overlap, elastic 32K->256K KV)"
            } else {
                "16 GB headless (TideLM 3-tier paging, elastic 32K->256K KV)"
            },
            backend: hw.backend,
            model_dir,
            dflash2_dir,
            drafter,
            max_seq: 262_144,
            kv_pool_tokens: 262_144,
            kv_initial_tokens: 32_768,
            max_tokens: 262_144,
            lanes: 2,
            prefill_chunk: 256,
            moe_native: false,
            vision_max_tokens: 1024,
            prefix_cache_mib: pc_mib,
            prefix_cache_convs: 4,
            dense_prec: "fp8",
            lm_head_prec: "fp8",
            expert_vram_mb: 10_400,
            expert_ram_mb,
            ple_ram_mb: if avail_ram_gib >= 16.0 { 512 } else { 64 },
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    } else if usable_gib >= 12.0 && hw.total_vram_bytes > (13.0 * GIB) as u64 {
        // 16 GB monitor-attached: ~12.9 GiB real VRAM with elastic 32K->256K QSA KV (1 lane) + 9400 MB expert pool.
        // On 32 GB+ DRAM hosts (avail >= 22 GiB), allocate 18 GiB Tier-1 RAM budget for In-Place Per-Layer LRU!
        let est_pool_mb = ((usable_gib - 3.9).max(7.5) * 1024.0) as usize;
        let expert_vram_mb = (est_pool_mb / 100 * 100).clamp(7_600, 9_400);
        let expert_ram_mb = if avail_ram_gib >= 22.0 {
            18_432
        } else {
            safe_ram_gb(avail_ram_gib, 4.5, 3, 10) * 1024
        };
        let pc_mib = if avail_ram_gib >= 10.0 { 512 } else { 256 };
        Qwen4Profile {
            tier_label: if avail_ram_gib >= 22.0 {
                "16 GB monitor-attached (TideLM In-Place LRU + display headroom, elastic 32K->256K KV)"
            } else {
                "16 GB monitor-attached (display VRAM headroom, elastic 32K->256K KV)"
            },
            backend: hw.backend,
            model_dir,
            dflash2_dir,
            drafter,
            max_seq: 262_144,
            kv_pool_tokens: 262_144,
            kv_initial_tokens: 32_768,
            max_tokens: 262_144,
            lanes: 1,
            prefill_chunk: 256,
            moe_native: false,
            vision_max_tokens: 1024,
            prefix_cache_mib: pc_mib,
            prefix_cache_convs: 4,
            dense_prec: "fp8",
            lm_head_prec: "fp8",
            expert_vram_mb,
            expert_ram_mb,
            ple_ram_mb: if avail_ram_gib >= 16.0 { 512 } else { 64 },
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    } else {
        // 12 GB GPU class (RTX 3060 12GB / 4070 / 4070 Ti / 5070 / RX 6700 XT, ~10-11.5 GiB usable VRAM):
        // ~3.4 GiB fixed (FP8 dense + lm_head + DFlash2 + elastic 16K->128K KV + 1 lane) + 5.4-8.0 GiB NVFP4
        // expert pool (~32-46% VRAM). On 32 GB+ DRAM hosts (avail >= 22 GiB), allocate 18 GiB Tier-1 RAM
        // budget so all 16.91 GiB of NVFP4 experts are RAM-backed for In-Place Per-Layer LRU (>92% hit rate!).
        let est_pool_mb = ((usable_gib - 3.6).max(5.4) * 1024.0) as usize;
        let expert_vram_mb = (est_pool_mb / 100 * 100).clamp(5_400, 8_000);
        let expert_ram_mb = if avail_ram_gib >= 22.0 {
            18_432
        } else {
            safe_ram_gb(avail_ram_gib, 4.5, 4, 12) * 1024
        };
        Qwen4Profile {
            tier_label: if avail_ram_gib >= 22.0 {
                "12 GB class (TideLM In-Place LRU + 2-pass DMA overlap, NVFP4 + Pinned RAM, elastic 16K->128K KV)"
            } else {
                "12 GB class (TideLM 2-pass DMA overlap, NVFP4 + Pinned RAM, elastic 16K->128K KV)"
            },
            backend: hw.backend,
            model_dir,
            dflash2_dir,
            drafter,
            max_seq: 131_072,
            kv_pool_tokens: 131_072,
            kv_initial_tokens: 16_384,
            max_tokens: 131_072,
            lanes: 1,
            prefill_chunk: 256,
            moe_native: false,
            vision_max_tokens: 768,
            prefix_cache_mib: 256,
            prefix_cache_convs: 2,
            dense_prec: "fp8",
            lm_head_prec: "fp8",
            expert_vram_mb,
            expert_ram_mb,
            ple_ram_mb: if avail_ram_gib >= 16.0 { 256 } else { 64 },
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    }
}

pub fn plan_qwen4_profile_with_headroom(
    hw: &HardwareSpec,
    model_dir: String,
    dflash2_dir: String,
    skip_dflash2: bool,
    headroom_gb: Option<f64>,
) -> Qwen4Profile {
    let Some(gb) = headroom_gb else {
        return plan_qwen4_profile(hw, model_dir, dflash2_dir, skip_dflash2);
    };
    let (effective_hw, headroom_mb, pressure_budget_mb) = apply_vram_headroom(hw, gb);
    let mut profile = plan_qwen4_profile(&effective_hw, model_dir, dflash2_dir, skip_dflash2);
    if !is_dgx_spark(hw) && headroom_mb.is_some_and(|m| m > 0) {
        let eff_usable_gib = effective_hw.usable_vram_bytes as f64 / GIB;
        let max_expert_mb = (((eff_usable_gib - 3.9).max(0.0) * 1024.0) as usize / 100 * 100)
            .max(QWEN4_MIN_EXPERT_VRAM_MB);
        if profile.expert_vram_mb > 0 {
            profile.expert_vram_mb = profile
                .expert_vram_mb
                .min(max_expert_mb)
                .max(QWEN4_MIN_EXPERT_VRAM_MB);
        } else if max_expert_mb < QWEN4_ALL_EXPERTS_PLUS_SLACK_MB {
            profile.expert_vram_mb = max_expert_mb;
        }
        if profile.expert_vram_mb > 0 {
            let avail_ram_gib = hw.avail_ram_bytes as f64 / GIB;
            let target_ram_mb = if avail_ram_gib >= 22.0 {
                18_432
            } else {
                safe_ram_gb(avail_ram_gib, 4.0, 4, 18) * 1024
            };
            profile.expert_ram_mb = profile.expert_ram_mb.max(target_ram_mb);
        }
    }
    profile.vram_headroom_mb = headroom_mb;
    profile.vram_pressure_budget_mb = pressure_budget_mb;
    profile
}

pub fn render_qwen4_dotenv(hw: &HardwareSpec, p: &Qwen4Profile) -> String {
    let mut s = String::with_capacity(1800);
    let _ = writeln!(s, "# SmallTide auto-generated configuration for Qwen4-35B-A3B-NVFP4");
    let _ = writeln!(s, "# Detected GPU  : {} ({})", hw.gpu_name, p.backend.as_str());
    let _ = writeln!(
        s,
        "# Detected VRAM : {:.2} GiB usable / {:.2} GiB total",
        hw.usable_vram_bytes as f64 / GIB,
        hw.total_vram_bytes as f64 / GIB
    );
    let _ = writeln!(
        s,
        "# Detected RAM  : {:.1} GiB available / {:.1} GiB total",
        hw.avail_ram_bytes as f64 / GIB,
        hw.total_ram_bytes as f64 / GIB
    );
    let _ = writeln!(s, "# Profile tier  : {}", p.tier_label);
    let _ = writeln!(s, "# Re-run `smalltide-cli auto-profile --qwen4 --out .env.qwen4 --force` anytime to regenerate.");
    let _ = writeln!(s);
    let _ = writeln!(s, "SMALLTIDE_ENGINE=qwen4");
    let _ = writeln!(s, "SMALLTIDE_BACKEND={}", p.backend.as_str());
    let _ = writeln!(s, "SMALLTIDE_MODEL_DIR={}", p.model_dir);
    let _ = writeln!(s, "SMALLTIDE_DFLASH2_DIR={}", p.dflash2_dir);
    let _ = writeln!(s, "# Drafter: auto (DFlash 2 if present, else built-in MTP) | dflash2 | mtp | none");
    let _ = writeln!(s, "SMALLTIDE_DRAFTER={}", p.drafter);
    let _ = writeln!(s, "SMALLTIDE_MAX_SEQ={}", p.max_seq);
    let _ = writeln!(s, "SMALLTIDE_KV_POOL_TOKENS={}", p.kv_pool_tokens);
    let _ = writeln!(s, "SMALLTIDE_KV_INITIAL_TOKENS={}", p.kv_initial_tokens);
    let _ = writeln!(s, "SMALLTIDE_MAX_TOKENS={}", p.max_tokens);
    let _ = writeln!(s, "SMALLTIDE_LANES={}", p.lanes);
    let _ = writeln!(s, "SMALLTIDE_PREFILL_CHUNK={}", p.prefill_chunk);
    if p.moe_native {
        let _ = writeln!(s, "SMALLTIDE_MOE_NATIVE=1");
    }
    let _ = writeln!(s, "SMALLTIDE_VISION=1");
    let _ = writeln!(s, "SMALLTIDE_VISION_MAX_TOKENS={}", p.vision_max_tokens);
    let _ = writeln!(s, "SMALLTIDE_PREFIX_CACHE=1");
    let _ = writeln!(s, "SMALLTIDE_PREFIX_CACHE_MIB={}", p.prefix_cache_mib);
    let _ = writeln!(s, "SMALLTIDE_PREFIX_CACHE_CONVS={}", p.prefix_cache_convs);
    let _ = writeln!(s, "# Switch both to `bf16` (+2.3 GiB VRAM) on 32 GB+ cards for exact native dense weights.");
    let _ = writeln!(s, "SMALLTIDE_QWEN4_DENSE={}", p.dense_prec);
    let _ = writeln!(s, "SMALLTIDE_QWEN4_LM_HEAD={}", p.lm_head_prec);
    let _ = writeln!(s, "SMALLTIDE_EXPERT_VRAM_MB={}", p.expert_vram_mb);
    let _ = writeln!(s, "SMALLTIDE_EXPERT_RAM_MB={}", p.expert_ram_mb);
    let _ = writeln!(s, "SMALLTIDE_PLE_RAM_MB={}", p.ple_ram_mb);
    write_headroom_env(&mut s, p.vram_headroom_mb, p.vram_pressure_budget_mb);
    if is_dgx_spark(hw) {
        let _ = writeln!(s, "# Avoid false OS pressure evictions from Linux reclaimable page cache on GB10 unified memory.");
        let _ = writeln!(s, "SMALLTIDE_VRAM_PRESSURE=0");
    }
    if p.expert_vram_mb > 0 || p.expert_ram_mb > 0 {
        let _ = writeln!(s, "# TideLM adaptive inline rescue: threshold (recommended) | exact | disabled");
        let _ = writeln!(s, "SMALLTIDE_RESCUE_MODE=threshold");
        let _ = writeln!(s, "SMALLTIDE_RESCUE_THRESHOLD=0.10");
        let _ = writeln!(s, "SMALLTIDE_RESCUE_MUST_THRESHOLD=0.25");
        let _ = writeln!(s, "SMALLTIDE_RESCUE_BUDGET=160");
        let _ = writeln!(s, "SMALLTIDE_PERIODIC_REBALANCE_SWAPS=32");
    }
    let _ = writeln!(s, "SMALLTIDE_HOST=127.0.0.1");
    let _ = writeln!(s, "SMALLTIDE_PORT=8000");
    s
}

#[derive(Debug, Clone)]
pub struct NemoChonkProfile {
    pub tier_label: &'static str,
    pub backend: BackendKind,
    pub model_dir: String,
    pub mtp_depth: usize,
    pub mtp_draft_vocab: usize,
    pub dense_prec: &'static str,
    pub max_seq: usize,
    pub kv_initial_tokens: usize,
    pub kv_elastic: bool,
    pub lanes: usize,
    pub prefill_chunk: usize,
    pub expert_vram_mb: usize,
    pub expert_ram_mb: usize,
    pub prefix_cache_mib: usize,
    pub prefix_cache_convs: usize,
    pub vram_headroom_mb: Option<usize>,
    pub vram_pressure_budget_mb: Option<usize>,
}

/// All 14,848 MXFP4 routed-expert slots (`29 x 512`, ~3.19 MiB each = 47,390 MiB) plus ~1.7 GiB
/// RAM-tier slack so Tier-1 never spills a few hundred experts to Tier-2 NVMe (which would disable
/// the graph-captured mapped doorbell).
const NEMOCHONK_ALL_EXPERTS_PLUS_SLACK_MB: usize = 49_152;
/// Explicit non-expert VRAM reserve for 32 GB cards (4.16 GiB dense + 0.22 GiB 32K KV + 0.59 GiB
/// 1024-chunk scratch + ~2.2 GiB CUDA context/driver + ~2.0+ GiB WDDM/WSL2 headroom so 32 GB cards
/// stay safely below ~30 GiB and never hit 97%+ VRAM crashes during 8K super-chunk prefill).
const NEMOCHONK_32GB_RESERVE_MB: usize = 8_192;
/// Explicit non-expert VRAM reserve for 24 GB cards (4.16 GiB dense + 0.11 GiB 16K KV + 0.35 GiB
/// scratch + ~1.9 GiB CUDA context/driver + safe WDDM/WSL2 headroom).
const NEMOCHONK_24GB_RESERVE_MB: usize = 6_656;
/// Fixed non-expert VRAM for the 16 GB tiers (FP8 trunk + 4-8K KV + 256-chunk scratch ~4.55 GiB).
const NEMOCHONK_TIGHT_RESERVE_MB: usize = 4_864;

pub fn plan_nemochonk_profile(hw: &HardwareSpec, model_dir: String) -> NemoChonkProfile {
    let usable_vram_gib = hw.usable_vram_bytes as f64 / GIB;
    let avail_ram_gib = hw.avail_ram_bytes as f64 / GIB;
    let usable_vram_mb = (usable_vram_gib * 1024.0) as usize;
    // NemoChonk-Nano-95B-A7B:
    // - FP8 dense + shared experts + lm_head + MTP: ~4.16 GiB VRAM (`tok_embeddings` 1.50 GiB stays in Host RAM)
    // - BF16 dense: ~4 GiB more (opt-in via SMALLTIDE_NEMOCHONK_DENSE=bf16 on 96 GB / Spark)
    // - MXFP4 routed experts (`29 x 512`): 46.28 GiB (`~47,390 MiB`)
    // - Paged FP8 KV + FP16 DSA indexer keys: 6.82 KiB/token (`4K = 27 MiB`, `128K = 873 MiB`, `1M = 6.82 GiB`)
    // - GDP recurrent + WideRes state: ~30.2 MiB/lane
    //
    // Host-RAM tier for the experts that miss VRAM: the whole overflow when RAM allows (no NVMe reads
    // during decode), otherwise whatever is safe and the pager streams the rest from NVMe (3-tier).
    let max_safe_ram_mb = ((avail_ram_gib - 4.5).max(4.0) * 1024.0) as usize;
    let plan_ram = |est_vram_experts_mb: usize| -> (usize, bool) {
        let need_ram_mb = NEMOCHONK_ALL_EXPERTS_PLUS_SLACK_MB.saturating_sub(est_vram_experts_mb);
        let expert_ram_mb = need_ram_mb.min(max_safe_ram_mb);
        (expert_ram_mb, expert_ram_mb >= need_ram_mb)
    };

    if is_dgx_spark(hw) {
        // 128 GB unified LPDDR5X: everything resident, no separate VRAM to defend.
        NemoChonkProfile {
            tier_label: "100% Unified-Memory Resident (DGX Spark GB10, MTP d=3, 4 Lanes, 256K ctx)",
            backend: hw.backend,
            model_dir,
            mtp_depth: 3,
            mtp_draft_vocab: 65_536,
            dense_prec: "fp8",
            max_seq: 262_144,
            kv_initial_tokens: 65_536,
            kv_elastic: true,
            lanes: 4,
            prefill_chunk: 8192,
            expert_vram_mb: 0,
            expert_ram_mb: 0,
            prefix_cache_mib: 4096,
            prefix_cache_convs: 8,
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    } else if usable_vram_gib >= 60.0 {
        // ~51.3 GiB at start (FP8 trunk + all experts + 64K KV + scratch). Native 1M context per lane
        // needs ~27.3 GiB more KV when 4 lanes fully grow, so only 80+ GiB cards get 1M.
        let (tier_label, max_seq) = if usable_vram_gib >= 80.0 {
            ("100% VRAM Resident (80+ GiB GPU, MTP d=3, 4 Lanes, 1M ctx)", 1_048_576)
        } else {
            ("100% VRAM Resident (60-80 GiB GPU, MTP d=3, 4 Lanes, 256K ctx)", 262_144)
        };
        NemoChonkProfile {
            tier_label,
            backend: hw.backend,
            model_dir,
            mtp_depth: 3,
            mtp_draft_vocab: 65_536,
            dense_prec: "fp8",
            max_seq,
            kv_initial_tokens: 65_536,
            kv_elastic: true,
            lanes: 4,
            prefill_chunk: if hw.backend == BackendKind::Hip { 512 } else { 1024 },
            expert_vram_mb: 0,
            expert_ram_mb: 0,
            prefix_cache_mib: 4096,
            prefix_cache_convs: 8,
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    } else if usable_vram_gib >= 25.0 {
        // 32 GB tier (RTX 5090 / RTX PRO 5000 / Radeon AI PRO R9700): cap expert VRAM to leave
        // ~2 GiB OS/WDDM headroom (avoiding 97%+ VRAM crashes on Windows/WSL2) and start at 32K KV
        // so 2-lane 8K workloads don't trigger elastic VMM resizes mid-run.
        let expert_vram_mb = usable_vram_mb
            .saturating_sub(NEMOCHONK_32GB_RESERVE_MB)
            .clamp(18_432, 22_784);
        let (expert_ram_mb, full_ram) = plan_ram(expert_vram_mb);
        NemoChonkProfile {
            tier_label: if full_ram {
                "32 GB GPU (~50% VRAM Resident) + Full Tier-1 RAM"
            } else {
                "32 GB GPU (~50% VRAM Resident) + Limited DRAM 3-Tier NVMe Streaming"
            },
            backend: hw.backend,
            model_dir,
            mtp_depth: if full_ram {
                if hw.backend == BackendKind::Cuda { 3 } else { 2 }
            } else {
                1
            },
            mtp_draft_vocab: 32_768,
            dense_prec: "fp8",
            max_seq: 131_072,
            kv_initial_tokens: 32_768,
            kv_elastic: true,
            lanes: 2,
            prefill_chunk: if hw.backend == BackendKind::Cuda { 1024 } else { 512 },
            expert_vram_mb,
            expert_ram_mb,
            prefix_cache_mib: if avail_ram_gib >= 32.0 { 1024 } else { 256 },
            prefix_cache_convs: 4,
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    } else if usable_vram_gib >= 18.5 {
        // 24 GB tier (RTX 4090 / 3090 / 3090 Ti / RTX PRO 4000 / RX 7900 XTX): explicit cap
        // (~35-36% VRAM resident) keeps ~1.5+ GiB WDDM/WSL2 headroom and matches Tier-1 RAM
        // exactly so all remaining experts stay pinned in RAM (Tier-2 NVMe = 0).
        let expert_vram_mb = usable_vram_mb
            .saturating_sub(NEMOCHONK_24GB_RESERVE_MB)
            .clamp(12_288, 17_408);
        let (expert_ram_mb, full_ram) = plan_ram(expert_vram_mb);
        NemoChonkProfile {
            tier_label: if full_ram {
                "24 GB GPU (~36% VRAM Resident) + Full Tier-1 RAM"
            } else {
                "24 GB GPU (~36% VRAM Resident) + Limited DRAM 3-Tier NVMe Streaming"
            },
            backend: hw.backend,
            model_dir,
            mtp_depth: if full_ram {
                if hw.backend == BackendKind::Cuda { 3 } else { 2 }
            } else {
                1
            },
            mtp_draft_vocab: 32_768,
            dense_prec: "fp8",
            max_seq: 131_072,
            kv_initial_tokens: 16_384,
            kv_elastic: true,
            lanes: 1,
            prefill_chunk: 512,
            expert_vram_mb,
            expert_ram_mb,
            prefix_cache_mib: if avail_ram_gib >= 32.0 { 512 } else { 256 },
            prefix_cache_convs: 2,
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    } else if usable_vram_gib >= 13.8 {
        // 16 GB headless / secondary GPU: ~10.25 GiB (~22%) of experts in VRAM. The explicit pager
        // budget is not clamped to free VRAM, so never ask for more than fits after the fixed ~4.75 GiB.
        let expert_vram_mb = 10_496usize.min(usable_vram_mb.saturating_sub(NEMOCHONK_TIGHT_RESERVE_MB));
        let (expert_ram_mb, full_ram) = plan_ram(expert_vram_mb);
        NemoChonkProfile {
            tier_label: if full_ram {
                "16 GB Headless GPU (~22% VRAM Resident) + Full Tier-1 RAM"
            } else {
                "16 GB Headless GPU (~22% VRAM Resident) + Limited DRAM 3-Tier NVMe Streaming"
            },
            backend: hw.backend,
            model_dir,
            mtp_depth: 1,
            mtp_draft_vocab: 65_536,
            dense_prec: "fp8",
            max_seq: 65_536,
            kv_initial_tokens: 8_192,
            kv_elastic: true,
            lanes: 1,
            prefill_chunk: 256,
            expert_vram_mb,
            expert_ram_mb,
            prefix_cache_mib: 256,
            prefix_cache_convs: 2,
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    } else {
        // 16 GB monitor-attached / tight VRAM: fixed ~4.55 GiB + 5-8.5 GiB of prior-pinned experts,
        // leaving the rest for Windows DWM; the VRAM-pressure controller handles desktop spikes.
        let expert_vram_mb = usable_vram_mb
            .saturating_sub(NEMOCHONK_TIGHT_RESERVE_MB)
            .clamp(5_120, 8_704);
        let (expert_ram_mb, full_ram) = plan_ram(expert_vram_mb);
        NemoChonkProfile {
            tier_label: if full_ram {
                "16 GB Monitor-Attached / Tight VRAM (~16% VRAM Resident) + Full Tier-1 RAM"
            } else {
                "16 GB Monitor-Attached / Tight VRAM (~16% VRAM Resident) + Limited DRAM 3-Tier NVMe Streaming"
            },
            backend: hw.backend,
            model_dir,
            mtp_depth: 1,
            mtp_draft_vocab: 32_768,
            dense_prec: "fp8",
            max_seq: 32_768,
            kv_initial_tokens: 4_096,
            kv_elastic: true,
            lanes: 1,
            prefill_chunk: 256,
            expert_vram_mb,
            expert_ram_mb,
            prefix_cache_mib: 128,
            prefix_cache_convs: 1,
            vram_headroom_mb: None,
            vram_pressure_budget_mb: None,
        }
    }
}

pub fn plan_nemochonk_profile_with_headroom(
    hw: &HardwareSpec,
    model_dir: String,
    headroom_gb: Option<f64>,
) -> NemoChonkProfile {
    let Some(gb) = headroom_gb else {
        return plan_nemochonk_profile(hw, model_dir);
    };
    let (effective_hw, headroom_mb, pressure_budget_mb) = apply_vram_headroom(hw, gb);
    let mut profile = plan_nemochonk_profile(&effective_hw, model_dir);
    if !is_dgx_spark(hw) && headroom_mb.is_some_and(|m| m > 0) && profile.expert_vram_mb > 0 {
        let eff_usable_gib = effective_hw.usable_vram_bytes as f64 / GIB;
        let eff_usable_mb = (eff_usable_gib * 1024.0) as usize;
        let reserve_mb = if eff_usable_gib >= 25.0 {
            NEMOCHONK_32GB_RESERVE_MB
        } else if eff_usable_gib >= 18.5 {
            NEMOCHONK_24GB_RESERVE_MB
        } else {
            NEMOCHONK_TIGHT_RESERVE_MB
        };
        let cap_mb = eff_usable_mb
            .saturating_sub(reserve_mb)
            .max(NEMOCHONK_MIN_EXPERT_VRAM_MB);
        profile.expert_vram_mb = profile
            .expert_vram_mb
            .min(cap_mb)
            .max(NEMOCHONK_MIN_EXPERT_VRAM_MB);
        // Re-run Tier-1 RAM sizing so displaced experts automatically shift into RAM.
        let max_safe_ram_mb = ((hw.avail_ram_bytes as f64 / GIB - 4.5).max(4.0) * 1024.0) as usize;
        let need_ram_mb = NEMOCHONK_ALL_EXPERTS_PLUS_SLACK_MB.saturating_sub(profile.expert_vram_mb);
        profile.expert_ram_mb = need_ram_mb.min(max_safe_ram_mb);
    }
    profile.vram_headroom_mb = headroom_mb;
    profile.vram_pressure_budget_mb = pressure_budget_mb;
    profile
}

pub fn render_nemochonk_dotenv(hw: &HardwareSpec, p: &NemoChonkProfile) -> String {
    let mut s = String::with_capacity(1600);
    let _ = writeln!(s, "# SmallTide auto-generated configuration for Mistral 5 Nano (NemoChonk-Nano-95B-A7B)");
    let _ = writeln!(s, "# Detected GPU  : {} ({})", hw.gpu_name, p.backend.as_str());
    let _ = writeln!(
        s,
        "# Detected VRAM : {:.2} GiB usable / {:.2} GiB total",
        hw.usable_vram_bytes as f64 / GIB,
        hw.total_vram_bytes as f64 / GIB
    );
    let _ = writeln!(
        s,
        "# Detected RAM  : {:.1} GiB available / {:.1} GiB total",
        hw.avail_ram_bytes as f64 / GIB,
        hw.total_ram_bytes as f64 / GIB
    );
    let _ = writeln!(s, "# Profile tier  : {}", p.tier_label);
    let _ = writeln!(s);
    let _ = writeln!(s, "SMALLTIDE_ENGINE=nemochonk");
    let _ = writeln!(s, "SMALLTIDE_MODEL_ID=mistral-nano");
    let _ = writeln!(s, "SMALLTIDE_BACKEND={}", p.backend.as_str());
    let _ = writeln!(s, "SMALLTIDE_MODEL_DIR={}", p.model_dir);
    let _ = writeln!(s, "SMALLTIDE_NEMOCHONK_DENSE={}", p.dense_prec);
    let _ = writeln!(s, "SMALLTIDE_MTP_DEPTH={}", p.mtp_depth);
    let _ = writeln!(s, "SMALLTIDE_MTP_DRAFT_VOCAB={}", p.mtp_draft_vocab);
    let _ = writeln!(s, "SMALLTIDE_MAX_SEQ={}", p.max_seq);
    let _ = writeln!(s, "SMALLTIDE_KV_INITIAL_TOKENS={}", p.kv_initial_tokens);
    let _ = writeln!(s, "SMALLTIDE_KV_ELASTIC={}", u8::from(p.kv_elastic));
    let _ = writeln!(s, "SMALLTIDE_LANES={}", p.lanes);
    let _ = writeln!(s, "SMALLTIDE_PREFILL_CHUNK={}", p.prefill_chunk);
    let _ = writeln!(s, "SMALLTIDE_EXPERT_VRAM_MB={}", p.expert_vram_mb);
    let _ = writeln!(s, "SMALLTIDE_EXPERT_RAM_MB={}", p.expert_ram_mb);
    let _ = writeln!(s, "SMALLTIDE_PREFIX_CACHE=1");
    let _ = writeln!(s, "SMALLTIDE_PREFIX_CACHE_MIB={}", p.prefix_cache_mib);
    let _ = writeln!(s, "SMALLTIDE_PREFIX_CACHE_CONVS={}", p.prefix_cache_convs);
    write_headroom_env(&mut s, p.vram_headroom_mb, p.vram_pressure_budget_mb);
    if is_dgx_spark(hw) {
        let _ = writeln!(s, "SMALLTIDE_VRAM_PRESSURE=0");
    }
    if p.expert_vram_mb > 0 || p.expert_ram_mb > 0 {
        let _ = writeln!(s, "SMALLTIDE_RESCUE_MODE=threshold");
        let _ = writeln!(s, "SMALLTIDE_RESCUE_THRESHOLD=0.10");
        let _ = writeln!(s, "SMALLTIDE_RESCUE_MUST_THRESHOLD=0.25");
        let _ = writeln!(s, "SMALLTIDE_RESCUE_BUDGET=160");
    }
    let _ = writeln!(s, "SMALLTIDE_HOST=127.0.0.1");
    let _ = writeln!(s, "SMALLTIDE_PORT=8000");
    s
}

pub fn run_auto_profile(args: &[String]) {
    let mut out_path: Option<PathBuf> = None;
    let mut force = false;
    let mut dry_run = false;
    let mut stock = false;
    let mut qwen4 = false;
    let mut nemochonk = false;
    let mut skip_dflash2 = false;
    let mut model_dir: Option<String> = None;
    let mut dflash2_dir: Option<String> = None;
    let mut vram_headroom_gb: Option<f64> = None;
    let mut prompt_headroom = false;
    let mut non_interactive = false;

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        if let Some(val) = arg.strip_prefix("--vram-headroom-gb=") {
            match val.trim().parse::<f64>() {
                Ok(v) if v.is_finite() && v >= 0.0 => vram_headroom_gb = Some(v),
                _ => {
                    eprintln!("error: --vram-headroom-gb requires a non-negative number (got {val:?})");
                    std::process::exit(2);
                }
            }
            i += 1;
            continue;
        }
        if let Some(val) = arg.strip_prefix("--vram-headroom-mb=") {
            match val.trim().parse::<usize>() {
                Ok(mb) => vram_headroom_gb = Some(mb as f64 / 1024.0),
                Err(_) => {
                    eprintln!("error: --vram-headroom-mb requires a non-negative integer (got {val:?})");
                    std::process::exit(2);
                }
            }
            i += 1;
            continue;
        }
        match arg {
            "--out" | "-o" => {
                i += 1;
                let Some(p) = args.get(i) else {
                    eprintln!("error: --out requires a file path");
                    std::process::exit(2);
                };
                out_path = Some(PathBuf::from(p));
            }
            "--force" | "-f" => force = true,
            "--dry-run" => dry_run = true,
            "--stock" => stock = true,
            "--prompt-headroom" => prompt_headroom = true,
            "--non-interactive" | "--no-prompt" | "-y" | "--yes" => non_interactive = true,
            "--vram-headroom-gb" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --vram-headroom-gb requires a value in GiB");
                    std::process::exit(2);
                };
                match val.trim().parse::<f64>() {
                    Ok(v) if v.is_finite() && v >= 0.0 => vram_headroom_gb = Some(v),
                    _ => {
                        eprintln!("error: --vram-headroom-gb requires a non-negative number (got {val:?})");
                        std::process::exit(2);
                    }
                }
            }
            "--vram-headroom-mb" => {
                i += 1;
                let Some(val) = args.get(i) else {
                    eprintln!("error: --vram-headroom-mb requires a value in MiB");
                    std::process::exit(2);
                };
                match val.trim().parse::<usize>() {
                    Ok(mb) => vram_headroom_gb = Some(mb as f64 / 1024.0),
                    Err(_) => {
                        eprintln!("error: --vram-headroom-mb requires a non-negative integer (got {val:?})");
                        std::process::exit(2);
                    }
                }
            }
            "--qwen4" => {
                qwen4 = true;
                nemochonk = false;
            }
            "--nemochonk" | "--mistral5" => {
                nemochonk = true;
                qwen4 = false;
            }
            "--skip-dflash2" => skip_dflash2 = true,
            "--engine" => {
                i += 1;
                let Some(e) = args.get(i) else {
                    eprintln!("error: --engine requires inkling2, qwen4, or nemochonk");
                    std::process::exit(2);
                };
                match e.trim().to_ascii_lowercase().as_str() {
                    "qwen4" | "qwen" => {
                        qwen4 = true;
                        nemochonk = false;
                    }
                    "nemochonk" | "mistral5" | "mistral5-nano" => {
                        nemochonk = true;
                        qwen4 = false;
                    }
                    "inkling2" | "inkling" => {
                        qwen4 = false;
                        nemochonk = false;
                    }
                    other => {
                        eprintln!("error: unsupported --engine {other:?} (expected inkling2, qwen4, or nemochonk)");
                        std::process::exit(2);
                    }
                }
            }
            "--model-dir" => {
                i += 1;
                let Some(d) = args.get(i) else {
                    eprintln!("error: --model-dir requires a path");
                    std::process::exit(2);
                };
                model_dir = Some(d.clone());
            }
            "--dflash2-dir" => {
                i += 1;
                let Some(d) = args.get(i) else {
                    eprintln!("error: --dflash2-dir requires a path");
                    std::process::exit(2);
                };
                dflash2_dir = Some(d.clone());
            }
            "--help" | "-h" => {
                println!("Usage: smalltide-cli auto-profile [--qwen4 | --nemochonk | --engine inkling2|qwen4|nemochonk] [--out <path>] [--force] [--dry-run] [--stock] [--skip-dflash2] [--model-dir <dir>] [--dflash2-dir <dir>] [--vram-headroom-gb <float> | --vram-headroom-mb <mb>] [--prompt-headroom] [--non-interactive | -y]");
                println!("Probes the GPU, remaining resident VRAM, and available host RAM, then generates an optimal .env for Inkling-2-Mini, Qwen4-35B-A3B-NVFP4, or Mistral 5 Nano (--nemochonk, writes .env.nemochonk).");
                return;
            }
            other => {
                eprintln!("error: unknown option {other:?} for auto-profile");
                std::process::exit(2);
            }
        }
        i += 1;
    }
    let out_path = out_path.unwrap_or_else(|| {
        if nemochonk {
            PathBuf::from(".env.nemochonk")
        } else if qwen4 {
            PathBuf::from(".env.qwen4")
        } else {
            PathBuf::from(".env")
        }
    });

    let hw = match probe_hardware() {
        Ok(h) => h,
        Err(e) => {
            eprintln!("[auto-profile] GPU probe failed: {e}");
            eprintln!("SmallTide requires a supported 16 GB+ NVIDIA CUDA GPU (RTX 30/40/50 or RTX PRO) or AMD Radeon RDNA 4 GPU.");
            std::process::exit(1);
        }
    };

    if vram_headroom_gb.is_none() {
        if let Ok(raw) = std::env::var("SMALLTIDE_VRAM_HEADROOM_GB") {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                vram_headroom_gb = parse_headroom_input(trimmed);
            }
        }
    }

    let usable_gib = hw.usable_vram_bytes as f64 / GIB;
    if usable_gib < 10.0 {
        eprintln!(
            "[auto-profile] WARNING: only {:.2} GiB of usable resident VRAM detected on {} ({:.2} GiB total). Inkling-2-Mini requires ~12-16 GB+ VRAM.",
            usable_gib,
            hw.gpu_name,
            hw.total_vram_bytes as f64 / GIB
        );
    }

    let will_write = !dry_run && (!Path::new(&out_path).exists() || force);
    if prompt_headroom
        && !non_interactive
        && vram_headroom_gb.is_none()
        && will_write
        && !is_dgx_spark(&hw)
    {
        vram_headroom_gb = prompt_vram_headroom_gib(&hw);
    }

    let (backend_str, tier_label, content) = if nemochonk {
        let resolved_model_dir = model_dir.unwrap_or_else(|| {
            std::env::var("SMALLTIDE_MODEL_DIR")
                .ok()
                .filter(|s| s.to_ascii_lowercase().contains("nemochonk") || s.to_ascii_lowercase().contains("mistral"))
                .unwrap_or_else(|| "models/NemoChonk-Nano-95B-A7B-Preview".to_string())
        });
        let profile = plan_nemochonk_profile_with_headroom(&hw, resolved_model_dir, vram_headroom_gb);
        let content = render_nemochonk_dotenv(&hw, &profile);
        (profile.backend.as_str(), profile.tier_label, content)
    } else if qwen4 {
        let (resolved_model_dir, resolved_dflash2_dir) = resolve_qwen4_dirs(
            model_dir,
            std::env::var("SMALLTIDE_MODEL_DIR")
                .ok()
                .filter(|s| !s.trim().is_empty()),
            dflash2_dir,
            std::env::var("SMALLTIDE_DFLASH2_DIR")
                .ok()
                .filter(|s| !s.trim().is_empty()),
            stock,
        );
        let profile = plan_qwen4_profile_with_headroom(
            &hw,
            resolved_model_dir,
            resolved_dflash2_dir,
            skip_dflash2,
            vram_headroom_gb,
        );
        let content = render_qwen4_dotenv(&hw, &profile);
        (profile.backend.as_str(), profile.tier_label, content)
    } else {
        let resolved_model_dir = model_dir.unwrap_or_else(|| {
            if stock {
                "models/Inkling-2-Mini".to_string()
            } else {
                "models/Inkling-2-Mini-Unbound-noloop".to_string()
            }
        });
        let profile = plan_inkling_profile_with_headroom(&hw, resolved_model_dir, stock, vram_headroom_gb);
        let content = render_dotenv(&hw, &profile);
        (profile.backend.as_str(), profile.tier_label, content)
    };

    println!(
        "[auto-profile] GPU: {} ({}) | VRAM: {:.2} GiB usable / {:.2} GiB total | RAM: {:.1} GiB avail / {:.1} GiB total",
        hw.gpu_name,
        backend_str,
        hw.usable_vram_bytes as f64 / GIB,
        hw.total_vram_bytes as f64 / GIB,
        hw.avail_ram_bytes as f64 / GIB,
        hw.total_ram_bytes as f64 / GIB,
    );
    if let Some(gb) = vram_headroom_gb {
        if !is_dgx_spark(&hw) {
            println!("[auto-profile] VRAM headroom target: {gb:.1} GiB free for OS/apps/games");
        }
    }
    println!("[auto-profile] Selected tier: {}", tier_label);

    if dry_run {
        println!();
        print!("{content}");
        return;
    }

    if Path::new(&out_path).exists() && !force {
        println!(
            "[auto-profile] Keeping existing {} (pass --force to overwrite)",
            out_path.display()
        );
        return;
    }

    if let Err(e) = std::fs::write(&out_path, &content) {
        eprintln!("[auto-profile] failed to write {}: {e}", out_path.display());
        std::process::exit(1);
    }
    println!("[auto-profile] Wrote {}", out_path.display());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gb(n: f64) -> u64 {
        (n * GIB) as u64
    }

    #[test]
    fn plans_expected_tiers_across_gpus_and_ram() {
        let model = "models/Inkling-2-Mini-Unbound-noloop".to_string();

        // 96 GB RTX PRO 6000
        let p96 = plan_inkling_profile(
            &HardwareSpec {
                backend: BackendKind::Cuda,
                gpu_name: "RTX PRO 6000".into(),
                total_vram_bytes: gb(96.0),
                usable_vram_bytes: gb(90.0),
                total_ram_bytes: gb(64.0),
                avail_ram_bytes: gb(48.0),
            },
            model.clone(),
            false,
        );
        assert_eq!(p96.dense_fmt, "bf16");
        assert_eq!(p96.kv_fmt, "fp8");
        assert_eq!(p96.max_ctx, 524_288);
        assert_eq!(p96.kv_initial_tokens, 524_288);
        assert_eq!(p96.prefill_chunk, 6144);
        assert_eq!(p96.lanes, 8);
        assert_eq!(p96.ram_gb, 4);

        // 32 GB RTX 5090 (monitor attached ~27.5 GiB usable)
        let p32 = plan_inkling_profile(
            &HardwareSpec {
                backend: BackendKind::Cuda,
                gpu_name: "RTX 5090".into(),
                total_vram_bytes: gb(32.0),
                usable_vram_bytes: gb(27.5),
                total_ram_bytes: gb(64.0),
                avail_ram_bytes: gb(40.0),
            },
            model.clone(),
            false,
        );
        assert_eq!(p32.dense_fmt, "bf16");
        assert_eq!(p32.kv_fmt, "fp8");
        assert_eq!(p32.max_ctx, 262_144);
        assert_eq!(p32.kv_initial_tokens, 65_536);
        assert_eq!(p32.prefill_chunk, 2048);

        // 24 GB RTX 4090 (display attached ~20.5 GiB usable)
        let p24 = plan_inkling_profile(
            &HardwareSpec {
                backend: BackendKind::Cuda,
                gpu_name: "RTX 4090".into(),
                total_vram_bytes: gb(24.0),
                usable_vram_bytes: gb(20.5),
                total_ram_bytes: gb(32.0),
                avail_ram_bytes: gb(20.0),
            },
            model.clone(),
            false,
        );
        assert_eq!(p24.dense_fmt, "fp8");
        assert_eq!(p24.kv_fmt, "fp8");
        assert_eq!(p24.max_ctx, 196_608);
        assert_eq!(p24.ram_gb, 10);

        // 16 GB RTX 5080 headless (~14.5 GiB usable)
        let p16h = plan_inkling_profile(
            &HardwareSpec {
                backend: BackendKind::Cuda,
                gpu_name: "RTX 5080".into(),
                total_vram_bytes: gb(16.0),
                usable_vram_bytes: gb(14.5),
                total_ram_bytes: gb(32.0),
                avail_ram_bytes: gb(22.0),
            },
            model.clone(),
            false,
        );
        assert_eq!(p16h.dense_fmt, "fp8");
        assert_eq!(p16h.kv_fmt, "k8v4");
        assert_eq!(p16h.max_ctx, 196_608);
        assert_eq!(p16h.rescue_threshold, "0.07");
        assert_eq!(p16h.ram_gb, 16);

        // 10-12 GB RTX 3080 10GB / 4070 Ti 12GB (~9.5 GiB usable VRAM, 32 GB RAM)
        let p10 = plan_inkling_profile(
            &HardwareSpec {
                backend: BackendKind::Cuda,
                gpu_name: "RTX 3080".into(),
                total_vram_bytes: gb(10.0),
                usable_vram_bytes: gb(9.5),
                total_ram_bytes: gb(32.0),
                avail_ram_bytes: gb(22.0),
            },
            model.clone(),
            false,
        );
        assert_eq!(p10.dense_fmt, "fp8");
        assert_eq!(p10.kv_fmt, "k8v4");
        assert_eq!(p10.lanes, 1);
        assert_eq!(p10.kv_initial_tokens, 16_384);
        assert_eq!(p10.max_ctx, 131_072);
        assert_eq!(p10.prefill_chunk, 256);
        assert_eq!(p10.ram_gb, 16);
        assert_eq!(p10.resident_margin_mb, 512);
        assert_eq!(p10.resident_tail_mb, 256);

        // 16 GB RX 9070 XT monitor-attached on a 16 GB RAM PC (~12.8 GiB VRAM, 9.5 GiB RAM free)
        let p16m = plan_inkling_profile(
            &HardwareSpec {
                backend: BackendKind::Hip,
                gpu_name: "RX 9070 XT".into(),
                total_vram_bytes: gb(16.0),
                usable_vram_bytes: gb(12.8),
                total_ram_bytes: gb(16.0),
                avail_ram_bytes: gb(9.5),
            },
            "models/Inkling-2-Mini".to_string(),
            true,
        );
        assert_eq!(p16m.backend, BackendKind::Hip);
        assert_eq!(p16m.max_ctx, 131_072);
        assert_eq!(p16m.rescue_threshold, "0.10");
        assert_eq!(p16m.ram_gb, 4);
        assert_eq!(p16m.prefix_snapshots, 2);
        assert!(p16m.loop_detect);
    }

    #[test]
    fn plans_expected_qwen4_tiers_across_gpus_and_ram() {
        let model = "models/Qwen4-35B-A3B-NVFP4".to_string();
        let df2 = "models/Qwen4-35B-A3B-Dflash2".to_string();

        let p96 = plan_qwen4_profile(
            &HardwareSpec {
                backend: BackendKind::Cuda,
                gpu_name: "RTX PRO 6000".into(),
                total_vram_bytes: gb(96.0),
                usable_vram_bytes: gb(90.0),
                total_ram_bytes: gb(64.0),
                avail_ram_bytes: gb(40.0),
            },
            model.clone(),
            df2.clone(),
            false,
        );
        assert_eq!(p96.max_seq, 1_048_576);
        assert_eq!(p96.kv_initial_tokens, 0);
        assert_eq!(p96.lanes, 4);
        assert_eq!(p96.expert_vram_mb, 0);
        assert_eq!(p96.drafter, "auto");

        let p16h = plan_qwen4_profile(
            &HardwareSpec {
                backend: BackendKind::Cuda,
                gpu_name: "RTX 5080".into(),
                total_vram_bytes: gb(16.0),
                usable_vram_bytes: gb(14.5),
                total_ram_bytes: gb(32.0),
                avail_ram_bytes: gb(20.0),
            },
            model.clone(),
            df2.clone(),
            false,
        );
        assert_eq!(p16h.max_seq, 262_144);
        assert_eq!(p16h.kv_initial_tokens, 32_768);
        assert_eq!(p16h.expert_vram_mb, 10_400);
        assert_eq!(p16h.expert_ram_mb, 8_192);
        assert_eq!(p16h.dense_prec, "fp8");

        let p16m = plan_qwen4_profile(
            &HardwareSpec {
                backend: BackendKind::Hip,
                gpu_name: "RX 9070 XT".into(),
                total_vram_bytes: gb(16.0),
                usable_vram_bytes: gb(13.0),
                total_ram_bytes: gb(16.0),
                avail_ram_bytes: gb(9.5),
            },
            model,
            df2,
            true,
        );
        assert_eq!(p16m.backend, BackendKind::Hip);
        assert_eq!(p16m.max_seq, 262_144);
        assert_eq!(p16m.kv_initial_tokens, 32_768);
        assert_eq!(p16m.lanes, 1);
        assert!(p16m.expert_vram_mb <= 9_400 && p16m.expert_vram_mb >= 7_600);
        assert_eq!(p16m.expert_ram_mb, 5_120);
        assert_eq!(p16m.drafter, "mtp");

        // 16 GB RDNA 4 + 32 GB DDR4 RAM (headless, 24 GiB avail): full 18 GiB In-Place LRU RAM tier + 512 MiB PLE LRU
        let p_rdna4_32g = plan_qwen4_profile(
            &HardwareSpec {
                backend: BackendKind::Hip,
                gpu_name: "AMD Radeon RX 9070 XT".into(),
                total_vram_bytes: gb(16.0),
                usable_vram_bytes: gb(14.5),
                total_ram_bytes: gb(32.0),
                avail_ram_bytes: gb(24.0),
            },
            "models/Qwen4-35B-A3B-NVFP4".to_string(),
            "models/Qwen4-35B-A3B-Dflash2".to_string(),
            false,
        );
        assert_eq!(p_rdna4_32g.backend, BackendKind::Hip);
        assert_eq!(p_rdna4_32g.expert_vram_mb, 10_400);
        assert_eq!(p_rdna4_32g.expert_ram_mb, 18_432);
        assert_eq!(p_rdna4_32g.ple_ram_mb, 512);

        // NVIDIA GB10 / DGX Spark (128 GB unified memory, even if cuMemGetInfo free is low due to page cache)
        let spark_hw = HardwareSpec {
            backend: BackendKind::Cuda,
            gpu_name: "NVIDIA GB10".into(),
            total_vram_bytes: gb(121.7),
            usable_vram_bytes: gb(48.0),
            total_ram_bytes: gb(121.7),
            avail_ram_bytes: gb(112.0),
        };
        assert!(is_dgx_spark(&spark_hw));
        let ps_qwen = plan_qwen4_profile(
            &spark_hw,
            "models/Qwen4-35B-A3B-NVFP4".to_string(),
            "models/Qwen4-35B-A3B-Dflash2".to_string(),
            false,
        );
        assert!(ps_qwen.tier_label.contains("DGX Spark"));
        assert_eq!(ps_qwen.max_seq, 1_048_576);
        assert_eq!(ps_qwen.lanes, 8);
        assert_eq!(ps_qwen.expert_vram_mb, 0);
        assert_eq!(ps_qwen.expert_ram_mb, 0);
        assert!(ps_qwen.moe_native);

        let ps_ink = plan_inkling_profile(
            &spark_hw,
            "models/Inkling-2-Mini-Unbound-noloop".to_string(),
            false,
        );
        assert!(ps_ink.tier_label.contains("DGX Spark"));
        assert_eq!(ps_ink.max_ctx, 524_288);
        assert_eq!(ps_ink.kv_initial_tokens, 524_288);
        assert_eq!(ps_ink.lanes, 8);
        assert_eq!(ps_ink.ram_gb, 2);

        let ink_env = render_dotenv(&spark_hw, &ps_ink);
        assert!(ink_env.contains("SMALLTIDE_NVFP4_SLOTS=2560"));
        assert!(ink_env.contains("SMALLTIDE_MXFP8_SLOTS=512"));
        assert!(ink_env.contains("SMALLTIDE_POOL_BUDGET=device"));

        let qwen_env = render_qwen4_dotenv(&spark_hw, &ps_qwen);
        assert!(qwen_env.contains("SMALLTIDE_VRAM_PRESSURE=0"));

        // 12 GB display-attached GPU (e.g. RTX 4070 / 5070 12GB + 32 GB RAM): ~7.0 GB VRAM + 18 GB In-Place LRU RAM
        let p_12g = plan_qwen4_profile(
            &HardwareSpec {
                backend: BackendKind::Cuda,
                gpu_name: "NVIDIA GeForce RTX 5070".into(),
                total_vram_bytes: gb(12.0),
                usable_vram_bytes: gb(10.5),
                total_ram_bytes: gb(32.0),
                avail_ram_bytes: gb(24.0),
            },
            "models/Qwen4-35B-A3B-NVFP4".to_string(),
            "models/Qwen4-35B-A3B-Dflash2".to_string(),
            false,
        );
        assert!(p_12g.tier_label.contains("12 GB"));
        assert!(p_12g.tier_label.contains("In-Place LRU"));
        assert_eq!(p_12g.lanes, 1);
        assert_eq!(p_12g.max_seq, 131_072);
        assert_eq!(p_12g.kv_initial_tokens, 16_384);
        assert!(p_12g.expert_vram_mb >= 6_000 && p_12g.expert_vram_mb <= 7_200);
        assert_eq!(p_12g.expert_ram_mb, 18_432);
        assert_eq!(p_12g.ple_ram_mb, 256);

        // 12 GB headless Linux GPU (e.g. SaladCloud RTX 4070 Ti 12GB + 32 GB RAM): ~7.9 GB VRAM + 18 GB In-Place LRU RAM
        let p_4070ti = plan_qwen4_profile(
            &HardwareSpec {
                backend: BackendKind::Cuda,
                gpu_name: "NVIDIA GeForce RTX 4070 Ti".into(),
                total_vram_bytes: gb(12.0),
                usable_vram_bytes: gb(11.4),
                total_ram_bytes: gb(32.0),
                avail_ram_bytes: gb(28.0),
            },
            "models/Qwen4-35B-A3B-NVFP4".to_string(),
            "models/Qwen4-35B-A3B-Dflash2".to_string(),
            false,
        );
        assert!(p_4070ti.tier_label.contains("In-Place LRU"));
        assert!(p_4070ti.expert_vram_mb >= 7_600 && p_4070ti.expert_vram_mb <= 8_000);
        assert_eq!(p_4070ti.expert_ram_mb, 18_432);

        // 12 GB + tight 16 GB RAM: stays safely capped (no host OOM!)
        let p_12g_16ram = plan_qwen4_profile(
            &HardwareSpec {
                backend: BackendKind::Cuda,
                gpu_name: "NVIDIA GeForce RTX 3060".into(),
                total_vram_bytes: gb(12.0),
                usable_vram_bytes: gb(10.5),
                total_ram_bytes: gb(16.0),
                avail_ram_bytes: gb(10.5),
            },
            "models/Qwen4-35B-A3B-NVFP4".to_string(),
            "models/Qwen4-35B-A3B-Dflash2".to_string(),
            false,
        );
        assert_eq!(p_12g_16ram.expert_ram_mb, 6_144);

        // 24 GB GPU + 32+ GB RAM: 18 GiB In-Place LRU safety net if OOM backoff or elastic KV spills from 100% VRAM
        let p_24g = plan_qwen4_profile(
            &HardwareSpec {
                backend: BackendKind::Cuda,
                gpu_name: "NVIDIA GeForce RTX 3090".into(),
                total_vram_bytes: gb(24.0),
                usable_vram_bytes: gb(22.75),
                total_ram_bytes: gb(64.0),
                avail_ram_bytes: gb(55.0),
            },
            "models/Qwen4-35B-A3B-NVFP4".to_string(),
            "models/Qwen4-35B-A3B-Dflash2".to_string(),
            false,
        );
        assert_eq!(p_24g.expert_vram_mb, 0);
        assert_eq!(p_24g.expert_ram_mb, 18_432);
        assert_eq!(p_24g.max_seq, 1_048_576);
    }

    #[test]
    fn qwen4_dirs_follow_custom_model_location() {
        #[cfg(windows)]
        let custom_dir = r"D:\strata-models\smalltide-models\Qwen4-35B-A3B-Unbound-NVFP4";
        #[cfg(not(windows))]
        let custom_dir = "/mnt/strata-models/smalltide-models/Qwen4-35B-A3B-Unbound-NVFP4";
        let (model, df) = resolve_qwen4_dirs(
            None,
            Some(custom_dir.to_string()),
            None,
            None,
            false,
        );
        #[cfg(windows)]
        {
            assert!(model.starts_with(r"D:\strata-models"));
            assert!(df.starts_with(r"D:\strata-models\smalltide-models"));
        }
        #[cfg(not(windows))]
        {
            assert!(model.starts_with("/mnt/strata-models"));
            assert!(df.starts_with("/mnt/strata-models/smalltide-models"));
        }
        assert!(df.ends_with("Qwen4-35B-A3B-Dflash2"));

        // Another engine's .env (loaded into the process env by main) must not
        // leak its model dir into a Qwen4 profile.
        let (model2, df2) = resolve_qwen4_dirs(
            None,
            Some("models/Inkling-2-Mini-Unbound-noloop".to_string()),
            None,
            Some("models/Inkling-2-Mini-DFlash2".to_string()),
            false,
        );
        assert_eq!(model2, "models/Qwen4-35B-A3B-Unbound-NVFP4");
        assert!(df2.starts_with("models"));
        assert!(df2.ends_with("Qwen4-35B-A3B-Dflash2"));

        // Explicit CLI args win over env; custom non-"qwen" folder names still work.
        let (model3, df3) = resolve_qwen4_dirs(
            Some("E:/models/custom-35b".to_string()),
            Some("D:/ignored".to_string()),
            None,
            Some("F:/custom-dflash2".to_string()),
            true,
        );
        assert_eq!(model3, "E:/models/custom-35b");
        assert_eq!(df3, "F:/custom-dflash2");
    }

    fn nemo_hw(name: &str, total_vram: f64, usable_vram: f64, total_ram: f64, avail_ram: f64) -> HardwareSpec {
        HardwareSpec {
            backend: BackendKind::Cuda,
            gpu_name: name.into(),
            total_vram_bytes: gb(total_vram),
            usable_vram_bytes: gb(usable_vram),
            total_ram_bytes: gb(total_ram),
            avail_ram_bytes: gb(avail_ram),
        }
    }

    #[test]
    fn plans_expected_nemochonk_tiers_across_gpus_and_ram() {
        let model = "models/NemoChonk-Nano-95B-A7B-Preview".to_string();

        // 96 GB RTX PRO 6000: 100% resident, native 1M context, no RAM tier, no rescue.
        let hw96 = nemo_hw("NVIDIA RTX PRO 6000 Blackwell", 96.0, 93.0, 128.0, 100.0);
        let p96 = plan_nemochonk_profile(&hw96, model.clone());
        assert!(p96.tier_label.contains("1M ctx"), "{}", p96.tier_label);
        assert_eq!(p96.dense_prec, "fp8");
        assert_eq!(p96.max_seq, 1_048_576);
        assert_eq!(p96.kv_initial_tokens, 65_536);
        assert_eq!(p96.lanes, 4);
        assert_eq!(p96.mtp_depth, 3);
        assert_eq!(p96.prefill_chunk, 1024);
        assert_eq!((p96.expert_vram_mb, p96.expert_ram_mb), (0, 0));
        let env96 = render_nemochonk_dotenv(&hw96, &p96);
        assert!(env96.contains("SMALLTIDE_MAX_SEQ=1048576\n"));
        assert!(env96.contains("SMALLTIDE_MTP_DRAFT_VOCAB=65536\n"));
        assert!(!env96.contains("SMALLTIDE_VRAM_PRESSURE"));
        assert!(!env96.contains("SMALLTIDE_RESCUE_MODE"));

        // DGX Spark GB10 (128 GB unified): resident, 256K context, VRAM pressure off.
        let hw_spark = nemo_hw("NVIDIA GB10", 128.0, 110.0, 128.0, 110.0);
        let spark = plan_nemochonk_profile(&hw_spark, model.clone());
        assert!(spark.tier_label.contains("DGX Spark"), "{}", spark.tier_label);
        assert_eq!(spark.max_seq, 262_144);
        assert_eq!(spark.lanes, 4);
        assert_eq!(spark.mtp_depth, 3);
        assert_eq!(spark.prefill_chunk, 8192);
        assert_eq!((spark.expert_vram_mb, spark.expert_ram_mb), (0, 0));
        assert!(render_nemochonk_dotenv(&hw_spark, &spark).contains("SMALLTIDE_VRAM_PRESSURE=0\n"));

        // 32 GB RTX 5090 headless + 64 GB RAM: safe VRAM cap (~2.5 GiB headroom), 32K initial KV, full RAM tier.
        let p32 = plan_nemochonk_profile(&nemo_hw("NVIDIA GeForce RTX 5090", 32.0, 30.5, 64.0, 48.0), model.clone());
        assert!(p32.tier_label.starts_with("32 GB"), "{}", p32.tier_label);
        assert_eq!(p32.expert_vram_mb, (31_232 - NEMOCHONK_32GB_RESERVE_MB).min(22_784));
        assert_eq!(p32.expert_ram_mb, 49_152 - p32.expert_vram_mb);
        assert_eq!(p32.max_seq, 131_072);
        assert_eq!(p32.kv_initial_tokens, 32_768);
        assert_eq!(p32.lanes, 2);
        assert_eq!(p32.prefill_chunk, 1024);
        assert_eq!(p32.mtp_depth, 3);
        assert_eq!(p32.mtp_draft_vocab, 32_768);

        // 24 GB RTX 4090 + 64 GB RAM.
        let p24 = plan_nemochonk_profile(&nemo_hw("NVIDIA GeForce RTX 4090", 24.0, 22.75, 64.0, 50.0), model.clone());
        assert!(p24.tier_label.starts_with("24 GB"), "{}", p24.tier_label);
        assert!(p24.tier_label.contains("Full Tier-1 RAM"), "{}", p24.tier_label);
        assert_eq!(p24.expert_vram_mb, 23_296 - 6_656);
        assert_eq!(p24.expert_ram_mb, 49_152 - (23_296 - 6_656));
        assert_eq!(p24.max_seq, 131_072);
        assert_eq!(p24.kv_initial_tokens, 16_384);
        assert_eq!(p24.lanes, 1);
        assert_eq!(p24.prefill_chunk, 512);
        assert_eq!(p24.mtp_depth, 3);
        assert_eq!(p24.mtp_draft_vocab, 32_768);

        // 24 GB with 32 GB RAM: limited DRAM drops MTP depth to 1.
        let p24l = plan_nemochonk_profile(&nemo_hw("NVIDIA GeForce RTX 3090", 24.0, 22.75, 32.0, 20.0), model.clone());
        assert!(p24l.tier_label.contains("3-Tier NVMe"), "{}", p24l.tier_label);
        assert_eq!(p24l.expert_ram_mb, 15_872);
        assert_eq!(p24l.mtp_depth, 1);

        // 16 GB RTX 5080 headless + 64 GB RAM.
        let p16h = plan_nemochonk_profile(&nemo_hw("NVIDIA GeForce RTX 5080", 16.0, 15.25, 64.0, 50.0), model.clone());
        assert!(p16h.tier_label.starts_with("16 GB Headless"), "{}", p16h.tier_label);
        assert!(p16h.tier_label.contains("Full Tier-1 RAM"), "{}", p16h.tier_label);
        assert_eq!(p16h.expert_vram_mb, 10_496);
        assert_eq!(p16h.expert_ram_mb, 49_152 - 10_496);
        assert_eq!(p16h.max_seq, 65_536);
        assert_eq!(p16h.kv_initial_tokens, 8_192);
        assert_eq!(p16h.lanes, 1);
        assert_eq!(p16h.prefill_chunk, 256);
        assert_eq!(p16h.mtp_depth, 1);
        assert_eq!(p16h.mtp_draft_vocab, 65_536);

        // Low end of the headless tier: the explicit budget never exceeds usable minus the fixed trunk.
        let p16e = plan_nemochonk_profile(&nemo_hw("AMD Radeon RX 9070 XT", 16.0, 14.0, 64.0, 50.0), model.clone());
        assert!(p16e.tier_label.starts_with("16 GB Headless"), "{}", p16e.tier_label);
        assert_eq!(p16e.expert_vram_mb, 14_336 - 4_864);

        // 16 GB monitor-attached + 32 GB RAM: tight explicit cap, limited RAM 3-tier NVMe.
        let hw16m = nemo_hw("NVIDIA GeForce RTX 5070 Ti", 16.0, 12.5, 32.0, 20.0);
        let p16m = plan_nemochonk_profile(&hw16m, model.clone());
        assert!(p16m.tier_label.starts_with("16 GB Monitor"), "{}", p16m.tier_label);
        assert!(p16m.tier_label.contains("3-Tier NVMe"), "{}", p16m.tier_label);
        assert_eq!(p16m.expert_vram_mb, 12_800 - 4_864);
        assert_eq!(p16m.expert_ram_mb, 15_872);
        assert_eq!(p16m.max_seq, 32_768);
        assert_eq!(p16m.kv_initial_tokens, 4_096);
        assert_eq!(p16m.lanes, 1);
        assert_eq!(p16m.prefill_chunk, 256);
        assert_eq!(p16m.mtp_depth, 1);
        assert_eq!(p16m.mtp_draft_vocab, 32_768);
        assert_eq!(p16m.prefix_cache_mib, 128);
        let env16m = render_nemochonk_dotenv(&hw16m, &p16m);
        assert!(env16m.contains("SMALLTIDE_EXPERT_VRAM_MB=7936\n"));
        assert!(env16m.contains("SMALLTIDE_RESCUE_MODE=threshold\n"));

        // Very tight VRAM clamps to the 5 GiB expert floor.
        let p_tiny = plan_nemochonk_profile(&nemo_hw("NVIDIA GeForce RTX 4060 Ti", 16.0, 9.0, 32.0, 20.0), model);
        assert_eq!(p_tiny.expert_vram_mb, 5_120);
    }

    #[test]
    fn parses_vram_headroom_user_input() {
        assert_eq!(parse_headroom_input(""), None);
        assert_eq!(parse_headroom_input("   \r\n"), None);
        assert_eq!(parse_headroom_input("4"), Some(4.0));
        assert_eq!(parse_headroom_input("3.5\n"), Some(3.5));
        assert_eq!(parse_headroom_input("0"), Some(0.0));
        assert_eq!(parse_headroom_input("-2"), None);
        assert_eq!(parse_headroom_input("NaN"), None);
        assert_eq!(parse_headroom_input("inf"), None);
        assert_eq!(parse_headroom_input("abc"), None);
    }

    #[test]
    fn default_headroom_display_matches_gpu_tiers() {
        assert_eq!(
            default_headroom_display_gib(&nemo_hw("RTX 5090", 32.0, 30.0, 64.0, 48.0)),
            2.0
        );
        assert_eq!(
            default_headroom_display_gib(&nemo_hw("RTX PRO 6000", 96.0, 90.0, 128.0, 100.0)),
            2.0
        );
        assert_eq!(
            default_headroom_display_gib(&nemo_hw("RTX 4090", 24.0, 22.0, 64.0, 48.0)),
            1.5
        );
        assert_eq!(
            default_headroom_display_gib(&nemo_hw("RTX 5080", 16.0, 14.5, 32.0, 22.0)),
            1.0
        );
    }

    #[test]
    fn apply_vram_headroom_respects_bounds_and_spark() {
        let hw32 = nemo_hw("NVIDIA GeForce RTX 5090", 32.0, 30.5, 64.0, 48.0);
        let (eff, mb, budget) = apply_vram_headroom(&hw32, 6.0);
        assert_eq!(mb, Some(6_144));
        assert_eq!(budget, Some(26_624));
        assert_eq!(eff.usable_vram_bytes, gb(26.0));

        // Zero headroom leaves usable VRAM untouched and omits pressure budget override.
        let (eff0, mb0, budget0) = apply_vram_headroom(&hw32, 0.0);
        assert_eq!(mb0, Some(0));
        assert_eq!(budget0, None);
        assert_eq!(eff0.usable_vram_bytes, hw32.usable_vram_bytes);

        // DGX Spark unified memory never emits a pressure budget override.
        let spark = nemo_hw("NVIDIA GB10", 128.0, 110.0, 128.0, 110.0);
        let (_, mb_s, budget_s) = apply_vram_headroom(&spark, 4.0);
        assert_eq!(mb_s, Some(4_096));
        assert_eq!(budget_s, None);
    }

    #[test]
    fn vram_headroom_shifts_experts_and_renders_dotenv() {
        let nemo_model = "models/NemoChonk-Nano-95B-A7B-Preview".to_string();
        let hw32 = nemo_hw("NVIDIA GeForce RTX 5090", 32.0, 30.5, 64.0, 48.0);

        // Default (None) matches legacy plan verbatim and omits headroom overrides.
        let base_nemo = plan_nemochonk_profile(&hw32, nemo_model.clone());
        let none_nemo = plan_nemochonk_profile_with_headroom(&hw32, nemo_model.clone(), None);
        assert_eq!(none_nemo.expert_vram_mb, base_nemo.expert_vram_mb);
        assert_eq!(none_nemo.expert_ram_mb, base_nemo.expert_ram_mb);
        assert_eq!(none_nemo.vram_headroom_mb, None);
        let none_env = render_nemochonk_dotenv(&hw32, &none_nemo);
        assert!(!none_env.contains("SMALLTIDE_VRAM_HEADROOM_MB="));
        assert!(!none_env.contains("SMALLTIDE_VRAM_PRESSURE_BUDGET_MB="));

        // 6.0 GiB headroom on 32 GB GPU reduces expert_vram_mb and shifts displaced experts to RAM.
        let p32_hr = plan_nemochonk_profile_with_headroom(&hw32, nemo_model.clone(), Some(6.0));
        assert!(
            p32_hr.expert_vram_mb < base_nemo.expert_vram_mb,
            "expected {} < {}",
            p32_hr.expert_vram_mb,
            base_nemo.expert_vram_mb
        );
        assert!(
            p32_hr.expert_ram_mb > base_nemo.expert_ram_mb,
            "expected {} > {}",
            p32_hr.expert_ram_mb,
            base_nemo.expert_ram_mb
        );
        assert_eq!(p32_hr.expert_vram_mb, 26_624 - NEMOCHONK_32GB_RESERVE_MB);
        assert_eq!(
            p32_hr.expert_ram_mb,
            NEMOCHONK_ALL_EXPERTS_PLUS_SLACK_MB - p32_hr.expert_vram_mb
        );
        let env32_hr = render_nemochonk_dotenv(&hw32, &p32_hr);
        assert!(env32_hr.contains("SMALLTIDE_VRAM_HEADROOM_MB=6144\n"));
        assert!(env32_hr.contains("SMALLTIDE_VRAM_PRESSURE_BUDGET_MB=26624\n"));
        assert!(env32_hr.contains("Elastic VRAM"));

        // 4.0 GiB headroom on 24 GB GPU and 2.0 GiB on 16 GB GPU stay above safe minimums.
        let hw24 = nemo_hw("NVIDIA GeForce RTX 4090", 24.0, 22.75, 64.0, 50.0);
        let p24_base = plan_nemochonk_profile(&hw24, nemo_model.clone());
        let p24_hr = plan_nemochonk_profile_with_headroom(&hw24, nemo_model.clone(), Some(4.0));
        assert!(p24_hr.expert_vram_mb < p24_base.expert_vram_mb);
        assert!(p24_hr.expert_ram_mb > p24_base.expert_ram_mb);
        assert!(p24_hr.expert_vram_mb >= NEMOCHONK_MIN_EXPERT_VRAM_MB);
        let env24_hr = render_nemochonk_dotenv(&hw24, &p24_hr);
        assert!(env24_hr.contains("SMALLTIDE_VRAM_HEADROOM_MB=4096\n"));
        assert!(env24_hr.contains("SMALLTIDE_VRAM_PRESSURE_BUDGET_MB=20480\n"));

        let hw16 = nemo_hw("NVIDIA GeForce RTX 5080", 16.0, 15.25, 64.0, 50.0);
        let p16_base = plan_nemochonk_profile(&hw16, nemo_model.clone());
        let p16_hr = plan_nemochonk_profile_with_headroom(&hw16, nemo_model.clone(), Some(2.0));
        assert!(p16_hr.expert_vram_mb < p16_base.expert_vram_mb);
        assert!(p16_hr.expert_ram_mb > p16_base.expert_ram_mb);
        assert!(p16_hr.expert_vram_mb >= NEMOCHONK_MIN_EXPERT_VRAM_MB);
        let env16_hr = render_nemochonk_dotenv(&hw16, &p16_hr);
        assert!(env16_hr.contains("SMALLTIDE_VRAM_HEADROOM_MB=2048\n"));
        assert!(env16_hr.contains("SMALLTIDE_VRAM_PRESSURE_BUDGET_MB=14336\n"));

        // Extreme headroom on 16 GB GPU clamps safely at 4096 MiB floor.
        let p16_extreme = plan_nemochonk_profile_with_headroom(&hw16, nemo_model, Some(8.0));
        assert_eq!(p16_extreme.expert_vram_mb, NEMOCHONK_MIN_EXPERT_VRAM_MB);

        // Qwen4: 4.0 GiB headroom on 24 GB GPU caps expert pool and keeps Tier-1 RAM spill active.
        let q_model = "models/Qwen4-35B-A3B-NVFP4".to_string();
        let q_df = "models/Qwen4-35B-A3B-Dflash2".to_string();
        let pq24 = plan_qwen4_profile_with_headroom(&hw24, q_model.clone(), q_df.clone(), false, Some(4.0));
        assert!(pq24.expert_vram_mb >= QWEN4_MIN_EXPERT_VRAM_MB && pq24.expert_vram_mb <= 16_500);
        assert_eq!(pq24.expert_ram_mb, 18_432);
        let qenv24 = render_qwen4_dotenv(&hw24, &pq24);
        assert!(qenv24.contains("SMALLTIDE_VRAM_HEADROOM_MB=4096\n"));
        assert!(qenv24.contains("SMALLTIDE_VRAM_PRESSURE_BUDGET_MB=20480\n"));

        let pq16 = plan_qwen4_profile_with_headroom(&hw16, q_model, q_df, false, Some(2.0));
        assert!(pq16.expert_vram_mb >= QWEN4_MIN_EXPERT_VRAM_MB && pq16.expert_vram_mb < 10_400);
        let qenv16 = render_qwen4_dotenv(&hw16, &pq16);
        assert!(qenv16.contains("SMALLTIDE_VRAM_HEADROOM_MB=2048\n"));
        assert!(qenv16.contains("SMALLTIDE_VRAM_PRESSURE_BUDGET_MB=14336\n"));

        // Inkling: resident_margin_mb grows to requested headroom and emits pressure budget override.
        let ink_model = "models/Inkling-2-Mini-Unbound-noloop".to_string();
        let pi24 = plan_inkling_profile_with_headroom(&hw24, ink_model, false, Some(4.0));
        assert_eq!(pi24.resident_margin_mb, 4_096);
        let ienv24 = render_dotenv(&hw24, &pi24);
        assert!(ienv24.contains("SMALLTIDE_RESIDENT_MARGIN_MB=4096\n"));
        assert!(ienv24.contains("SMALLTIDE_VRAM_HEADROOM_MB=4096\n"));
        assert!(ienv24.contains("SMALLTIDE_VRAM_PRESSURE_BUDGET_MB=20480\n"));
    }
}
