use std::env;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

/// Default CUDA targets:
///   - `sm_120`: Blackwell (RTX 5060 Ti 16 GB / 5070 Ti / 5080 / 5090 / RTX PRO Blackwell)
///   - `sm_121`: Blackwell GB10 (DGX Spark / GB10 Grace Blackwell Superchip; needs CUDA 12.9+)
///   - `sm_89`:  Ada Lovelace (RTX 4060 Ti 16 GB / 4070 Ti SUPER / 4080 / 4080 SUPER / 4090)
///   - `sm_86`:  Ampere consumer/workstation (RTX 3090 / 3090 Ti / RTX A4000 / A5000)
///   - `sm_80`:  Ampere datacenter (A100)
/// Override with `SMALLTIDE_CUDA_ARCH=sm_120` for faster single-arch local rebuilds.
const DEFAULT_ARCHS: &str = "sm_120,sm_121,sm_89,sm_86,sm_80";

const KERNEL_FILES: &[&str] = &[
    "kernels/cuda_compat.cuh",
    "kernels/moe_ops.cuh",
    "kernels/native_moe_ops.cuh",
    "kernels/attn_ops.cuh",
    "kernels/inkling2_ops.cuh",
    "kernels/batched_ops.cuh",
    "kernels/prefill_ops.cuh",
    "kernels/stream_ops.cuh",
    "kernels/attn_staged_ops.cuh",
    "kernels/gemm_staged_ops.cuh",
    "kernels/gemm_tma_ops.cuh",
    "kernels/drafter_ops.cuh",
    "kernels/vision_ops.cuh",
    "kernels/exl3_ops.cuh",
    "kernels/glm5_ops.cuh",
    "kernels/qwen4_ops.cuh",
    "kernels/nemochonk_ops.cuh",
    "kernels/tsuki_ops.cuh",
    "kernels/smalltide_cuda.cu",
];

fn find_nvcc() -> Option<PathBuf> {
    if let Ok(p) = env::var("SMALLTIDE_NVCC") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    if let Ok(cuda) = env::var("CUDA_PATH") {
        let candidate = Path::new(&cuda)
            .join("bin")
            .join(if cfg!(windows) { "nvcc.exe" } else { "nvcc" });
        if candidate.exists() {
            return Some(candidate);
        }
    }
    if cfg!(windows) {
        let mut cuda_roots = vec![PathBuf::from(
            r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA",
        )];
        if let Ok(local_app_data) = env::var("LOCALAPPDATA") {
            cuda_roots.push(PathBuf::from(local_app_data).join("CUDA"));
        }
        for cuda_root in cuda_roots {
            if let Ok(entries) = std::fs::read_dir(&cuda_root) {
                let mut versions: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| p.is_dir())
                    .collect();
                versions.sort();
                versions.reverse();
                for dir in versions {
                    let candidate = dir.join("bin").join("nvcc.exe");
                    if candidate.exists() {
                        return Some(candidate);
                    }
                }
            }
        }
    } else {
        let candidate = PathBuf::from("/usr/local/cuda/bin/nvcc");
        if candidate.exists() {
            return Some(candidate);
        }
    }
    None
}

/// On Windows, `nvcc.exe` requires MSVC `cl.exe` (via `-ccbin`) even for `-cubin` builds.
/// Auto-discover the latest VS 2022/2026 BuildTools/Community/Enterprise `Hostx64\x64` dir
/// so `cargo build` works from any plain PowerShell / terminal without running `vcvars64.bat`.
#[cfg(windows)]
fn find_msvc_cl_dir() -> Option<PathBuf> {
    if let Ok(p) = env::var("SMALLTIDE_NVCC_CCBIN") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    let vswhere = Path::new(r"C:\Program Files (x86)\Microsoft Visual Studio\Installer\vswhere.exe");
    let mut roots: Vec<PathBuf> = Vec::new();
    if vswhere.exists() {
        if let Ok(out) = Command::new(vswhere)
            .args([
                "-latest",
                "-products",
                "*",
                "-requires",
                "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                "-property",
                "installationPath",
            ])
            .output()
        {
            if out.status.success() {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if !s.is_empty() {
                    roots.push(PathBuf::from(s));
                }
            }
        }
    }
    for fallback in [
        r"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools",
        r"C:\Program Files\Microsoft Visual Studio\2022\Community",
        r"C:\Program Files\Microsoft Visual Studio\2022\Professional",
        r"C:\Program Files\Microsoft Visual Studio\2022\Enterprise",
    ] {
        roots.push(PathBuf::from(fallback));
    }
    for root in roots {
        let msvc = root.join("VC").join("Tools").join("MSVC");
        if let Ok(entries) = std::fs::read_dir(&msvc) {
            let mut vers: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_dir())
                .collect();
            vers.sort();
            vers.reverse();
            for v in vers {
                let bin = v.join("bin").join("Hostx64").join("x64");
                if bin.join("cl.exe").exists() {
                    return Some(bin);
                }
            }
        }
    }
    None
}

/// `sm_*` targets this `nvcc` can emit, from `nvcc --list-gpu-code`.
/// Empty when the query fails, which the caller treats as "compile everything and let nvcc complain".
fn nvcc_supported_archs(nvcc: &Path) -> Vec<String> {
    let Ok(out) = Command::new(nvcc).arg("--list-gpu-code").output() else {
        return Vec::new();
    };
    if !out.status.success() {
        return Vec::new();
    }
    String::from_utf8_lossy(&out.stdout)
        .split_whitespace()
        .filter(|s| s.starts_with("sm_"))
        .map(str::to_string)
        .collect()
}

fn main() {
    for f in KERNEL_FILES {
        println!("cargo:rerun-if-changed={f}");
    }
    println!("cargo:rerun-if-env-changed=SMALLTIDE_NVCC");
    println!("cargo:rerun-if-env-changed=SMALLTIDE_NVCC_CCBIN");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=SMALLTIDE_CUDA_ARCH");

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    let arch_list = env::var("SMALLTIDE_CUDA_ARCH")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .unwrap_or_else(|| DEFAULT_ARCHS.to_string());
    let mut archs: Vec<String> = Vec::new();
    for a in arch_list.split(',').map(str::trim).filter(|a| !a.is_empty()) {
        if !a.starts_with("sm_") || !a[3..].chars().all(|c| c.is_ascii_alphanumeric()) {
            panic!("SMALLTIDE_CUDA_ARCH: {a:?} is not a CUDA sm_* arch (expected e.g. sm_120)");
        }
        if !archs.iter().any(|x| x == a) {
            archs.push(a.to_string());
        }
    }
    if archs.is_empty() {
        panic!("SMALLTIDE_CUDA_ARCH lists no architecture");
    }

    let mut table = String::from("pub static EMBEDDED_CUBINS: &[(&str, &[u8])] = &[\n");
    for a in &archs {
        writeln!(
            table,
            "    (\"{a}\", include_bytes!(concat!(env!(\"OUT_DIR\"), \"/smalltide_{a}.cubin\"))),"
        )
        .unwrap();
    }
    table.push_str("];\n");
    std::fs::write(out_dir.join("cubin_table.rs"), table).expect("write cubin_table.rs");

    let Some(nvcc) = find_nvcc() else {
        println!("cargo:warning=nvcc not found; building smalltide-backend-cuda without compiled .cubin kernels (install CUDA Toolkit 12.8+ for sm_120)");
        for a in &archs {
            std::fs::write(out_dir.join(format!("smalltide_{a}.cubin")), [])
                .expect("write empty cubin placeholder");
        }
        return;
    };

    #[cfg(windows)]
    let cl_dir = find_msvc_cl_dir();

    let supported = nvcc_supported_archs(&nvcc);

    for arch in &archs {
        let cubin_out = out_dir.join(format!("smalltide_{arch}.cubin"));
        // Older toolkits (e.g. CUDA 12.8, which predates GB10's sm_121) cannot emit every default
        // arch. Emit an empty placeholder instead of failing the build; `select_cubin_for_arch`
        // skips empty images, so the other archs still work.
        if !supported.is_empty() && !supported.iter().any(|s| s == arch) {
            println!(
                "cargo:warning={} does not support -arch={arch}; skipping that cubin (upgrade the CUDA Toolkit to target it)",
                nvcc.display()
            );
            std::fs::write(&cubin_out, []).expect("write empty cubin placeholder");
            continue;
        }
        let mut cmd = Command::new(&nvcc);
        #[cfg(windows)]
        if let Some(ref ccbin) = cl_dir {
            cmd.arg("-ccbin").arg(ccbin);
            // CUDA 13.x + latest MSVC 19.44 occasionally needs -allow-unsupported-compiler.
            cmd.arg("-allow-unsupported-compiler");
        }
        // Blackwell consumer/GB10 need the arch-specific `a` variant for FP8/NVFP4 MMA instructions.
        let nvcc_arch = if arch == "sm_120" || arch == "sm_121" {
            format!("{arch}a")
        } else {
            arch.clone()
        };
        cmd.args([
            "-cubin",
            "-O3",
            "--use_fast_math",
            "-std=c++17",
            &format!("-arch={nvcc_arch}"),
            "-I",
            "kernels",
            "kernels/smalltide_cuda.cu",
            "-o",
        ])
        .arg(&cubin_out);
        let status = cmd
            .status()
            .unwrap_or_else(|e| panic!("failed to execute {}: {e}", nvcc.display()));
        if !status.success() {
            panic!("nvcc failed with status {status} compiling kernels/smalltide_cuda.cu for {arch}");
        }
    }
}
