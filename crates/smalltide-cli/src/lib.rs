//! Library face of `smalltide-cli`.
//!
//! The binary (`main.rs`) is a thin dispatcher over these modules. Exposing them as a library lets
//! another program host the very same server in its own process: Tsuki's `tsuki serve` does that to
//! run its dream on the live engine (same expert pool, same RAM/NVMe pager) instead of loading a
//! second copy of the model next to the server.

pub mod auto_profile;
pub mod chat_format;
pub mod expert_map;
pub mod glm5_chat;
pub mod glm5_server;
pub mod gpu;
pub mod image;
pub mod lane_prefix_cache;
pub mod nemochonk_chat;
pub mod nemochonk_server;
pub mod prefix_cache;
pub mod prefix_disk;
pub mod qwen4_chat;
pub mod qwen4_server;
pub mod server;
pub mod serving_core;
pub mod settings;
pub mod smoke;
pub mod spec_cost;
pub mod video;

pub use qwen4_server::Qwen4HostJob;

/// Splits `--env` / `--overlay` (and the positional `serve <env-file>` form) out of the raw argv.
pub fn extract_env_flag(raw: Vec<String>) -> (Option<std::path::PathBuf>, Option<String>, Vec<String>) {
    let mut env_path: Option<std::path::PathBuf> = None;
    let mut overlay_override: Option<String> = None;
    let mut out = Vec::with_capacity(raw.len());
    let mut it = raw.into_iter();
    if let Some(prog) = it.next() {
        out.push(prog);
    }
    let mut after_dd = false;
    while let Some(arg) = it.next() {
        if after_dd {
            out.push(arg);
            continue;
        }
        if arg == "--" {
            after_dd = true;
            out.push(arg);
            continue;
        }
        // Never interpret the prompt value following -p/--prompt as a flag.
        if arg == "-p" || arg == "--prompt" {
            out.push(arg);
            if let Some(v) = it.next() {
                out.push(v);
            }
            continue;
        }
        if arg == "--env" || arg == "-e" {
            let Some(p) = it.next() else {
                eprintln!("error: {arg} requires a file path");
                std::process::exit(2);
            };
            env_path = Some(std::path::PathBuf::from(p));
            continue;
        }
        if let Some(p) = arg.strip_prefix("--env=") {
            if p.is_empty() {
                eprintln!("error: --env= requires a file path");
                std::process::exit(2);
            }
            env_path = Some(std::path::PathBuf::from(p));
            continue;
        }
        if arg == "--overlay" {
            let Some(p) = it.next() else {
                eprintln!("error: --overlay requires a file path or 'auto'");
                std::process::exit(2);
            };
            overlay_override = Some(p);
            continue;
        }
        if let Some(p) = arg.strip_prefix("--overlay=") {
            if p.is_empty() {
                eprintln!("error: --overlay= requires a file path or 'auto'");
                std::process::exit(2);
            }
            overlay_override = Some(p.to_string());
            continue;
        }
        out.push(arg);
    }
    // Convenience positional form for `serve`: `smalltide-cli serve .env.monitor`
    if env_path.is_none()
        && out.get(1).map(String::as_str) == Some("serve")
        && out.get(2).is_some_and(|a| !a.starts_with('-'))
    {
        env_path = Some(std::path::PathBuf::from(out.remove(2)));
    }
    (env_path, overlay_override, out)
}

/// Engine/server configuration lives in `.env` (see `.env.headless.example` / `.env.monitor.example`); only per-request inputs
/// are flags. Old configuration flags are rejected with a pointer to the variable.
fn moved_to_env(flag: &str) -> Option<&'static str> {
    Some(match flag {
        "--model" => "SMALLTIDE_MODEL_DIR",
        "--max-ctx" => "SMALLTIDE_MAX_CTX",
        "--rescue-mode" => "SMALLTIDE_RESCUE_MODE",
        "--rescue-threshold" => "SMALLTIDE_RESCUE_THRESHOLD",
        "--nvfp4-slots" => "SMALLTIDE_NVFP4_SLOTS",
        "--mxfp8-slots" => "SMALLTIDE_MXFP8_SLOTS",
        "--mxfp8-host" => "SMALLTIDE_MXFP8_HOST",
        "--ram-gb" => "SMALLTIDE_RAM_GB",
        "--prefill" => "SMALLTIDE_PREFILL",
        "--profile" => "SMALLTIDE_PROFILE",
        "--host" => "SMALLTIDE_HOST",
        "--port" => "SMALLTIDE_PORT",
        _ => return None,
    })
}

pub fn reject_config_flag(flag: &str) -> ! {
    match moved_to_env(flag) {
        Some(var) => eprintln!("{flag} is configured in your .env file now: set {var}=... (see .env.headless.example / .env.monitor.example)"),
        None => eprintln!("unknown flag: {flag}"),
    }
    std::process::exit(2);
}

/// Runs the Qwen4 server exactly like `smalltide-cli serve ...` (same `.env` handling and flags) on
/// the CUDA backend, with `job` installed as the host-job handler behind `POST /v1/host/job`.
///
/// `raw_args` is a full argv (`[program, "serve", ...]`). The job runs on the scheduler thread with
/// exclusive access to the live engine once every lane has drained; requests arriving meanwhile queue.
pub fn serve_qwen4_hosted(
    raw_args: Vec<String>,
    job: Qwen4HostJob<smalltide_backend_cuda::CudaBackend>,
) {
    let (env_override, overlay_override, args) = extract_env_flag(raw_args);
    let env_file = settings::load_dotenv(env_override.as_deref());
    if let Some(ov) = overlay_override {
        std::env::set_var("SMALLTIDE_OVERLAY", ov);
    }
    settings::describe_source(&env_file);
    let rest: &[String] = if args.len() > 2 { &args[2..] } else { &[] };
    qwen4_server::run_qwen4_serve_hosted(rest, job);
}
