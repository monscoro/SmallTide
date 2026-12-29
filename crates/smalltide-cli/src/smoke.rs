//! `smalltide-cli smoke-kernels`: a quick, model-free GPU check of the vision-tower kernels against
//! CPU references, through the generic `ComputeBackend` trait (so the same check runs on HIP and
//! CUDA). Used by the AMD smoke-test container before it spends time downloading a model.
//! Exit code 0 = every check passed, 1 = a mismatch, 2 = no GPU / launch error.

use crate::gpu::GpuBackend;
use smalltide_core::{ComputeBackend, DeviceBuf, QueueKind, Stream};

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}
fn bf16_val(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}
fn round_bf16(v: f32) -> f32 {
    bf16_val(bf16_bits(v))
}

fn cosine(a: &[f64], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| x * y).sum();
    let na: f64 = a.iter().map(|x| x * x).sum::<f64>().sqrt();
    let nb: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    if na == 0.0 || nb == 0.0 {
        return if na == nb { 1.0 } else { 0.0 };
    }
    dot / (na * nb)
}

struct Ctx<'a> {
    b: &'a GpuBackend,
    st: Stream,
    bufs: Vec<DeviceBuf>,
}

impl Ctx<'_> {
    fn up_bytes(&mut self, bytes: &[u8]) -> smalltide_core::Result<DeviceBuf> {
        let d = self.b.alloc_device(bytes.len().max(16))?;
        self.bufs.push(d);
        let pin = self.b.alloc_pinned(bytes.len().max(16))?;
        unsafe { self.b.pinned_as_mut_slice(pin)?[..bytes.len()].copy_from_slice(bytes) };
        self.b.memcpy_h2d_async(d, 0, pin, 0, bytes.len(), self.st)?;
        self.b.sync_stream(self.st)?;
        self.b.free_pinned(pin)?;
        Ok(d)
    }
    fn up_f32(&mut self, v: &[f32]) -> smalltide_core::Result<DeviceBuf> {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.up_bytes(&bytes)
    }
    fn up_bf16(&mut self, v: &[u16]) -> smalltide_core::Result<DeviceBuf> {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        self.up_bytes(&bytes)
    }
    fn zeros(&mut self, n_f32: usize) -> smalltide_core::Result<DeviceBuf> {
        self.up_f32(&vec![0.0; n_f32])
    }
    fn down_f32(&self, d: DeviceBuf, n: usize) -> smalltide_core::Result<Vec<f32>> {
        self.b.sync_stream(self.st)?;
        let mut bytes = vec![0u8; n * 4];
        self.b.memcpy_d2h_sync(&mut bytes, d, 0, self.st)?;
        Ok(bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
    }
    fn free_all(&mut self) {
        for d in self.bufs.drain(..) {
            let _ = self.b.free_device(d);
        }
    }
}

/// One check: name, worst cosine vs the CPU reference, and the pass threshold.
type Check = (String, f64, f64);

fn check_gemm(c: &mut Ctx, r: &mut Rng) -> smalltide_core::Result<Check> {
    let (m, n, k) = (77usize, 96usize, 608usize);
    let x: Vec<f32> = (0..m * k).map(|_| r.f()).collect();
    let w: Vec<u16> = (0..n * k).map(|_| bf16_bits(r.f() * 0.1)).collect();
    let (dx, dw, dy) = (c.up_f32(&x)?, c.up_bf16(&w)?, c.zeros(m * n)?);
    c.b.vit_gemm_bf16(dy, dx, dw, m, n, k, c.st)?;
    let got = c.down_f32(dy, m * n)?;
    let mut worst = 1.0f64;
    for i in 0..m {
        let want: Vec<f64> = (0..n)
            .map(|j| (0..k).map(|t| round_bf16(x[i * k + t]) as f64 * bf16_val(w[j * k + t]) as f64).sum())
            .collect();
        let g: Vec<f64> = got[i * n..(i + 1) * n].iter().map(|&v| v as f64).collect();
        worst = worst.min(cosine(&want, &g));
    }
    Ok((format!("vit_gemm_bf16 {m}x{n}x{k}"), worst, 0.9999))
}

fn check_rms(c: &mut Ctx, r: &mut Rng) -> smalltide_core::Result<Check> {
    let (rows, n, eps) = (5usize, 2048usize, 1e-5f32);
    let x: Vec<f32> = (0..rows * n).map(|_| r.f() * 3.0).collect();
    let w: Vec<u16> = (0..n).map(|_| bf16_bits(1.0 + r.f() * 0.5)).collect();
    let (dx, dw, dy) = (c.up_f32(&x)?, c.up_bf16(&w)?, c.zeros(rows * n)?);
    c.b.vit_rms(dy, dx, dw, rows, n, eps, c.st)?;
    let got = c.down_f32(dy, rows * n)?;
    let mut worst = 1.0f64;
    for i in 0..rows {
        let row = &x[i * n..(i + 1) * n];
        let ms: f64 = row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n as f64;
        let inv = 1.0 / (ms + eps as f64).sqrt();
        let want: Vec<f64> = (0..n).map(|j| row[j] as f64 * inv * bf16_val(w[j]) as f64).collect();
        let g: Vec<f64> = got[i * n..(i + 1) * n].iter().map(|&v| v as f64).collect();
        worst = worst.min(cosine(&want, &g));
    }
    Ok((format!("vit_rms {rows}x{n}"), worst, 0.99999))
}

fn check_rope(c: &mut Ctx, r: &mut Rng) -> smalltide_core::Result<Check> {
    let (rows, heads, hd) = (7usize, 16usize, 128usize);
    let half = hd / 2;
    let qkv: Vec<f32> = (0..rows * 3 * heads * hd).map(|_| r.f()).collect();
    let ang: Vec<f32> = (0..rows * half).map(|_| r.f() * 3.0).collect();
    let cs: Vec<f32> = ang.iter().map(|a| a.cos()).collect();
    let sn: Vec<f32> = ang.iter().map(|a| a.sin()).collect();
    let (dq, dc, ds) = (c.up_f32(&qkv)?, c.up_f32(&cs)?, c.up_f32(&sn)?);
    c.b.vit_rope_il(dq, rows, heads, hd, dc, ds, c.st)?;
    let got = c.down_f32(dq, qkv.len())?;
    let mut want = qkv.clone();
    for row in 0..rows {
        for which in 0..2 {
            for h in 0..heads {
                for j in 0..half {
                    let i = ((row * 3 + which) * heads + h) * hd + 2 * j;
                    let (x1, x2) = (qkv[i], qkv[i + 1]);
                    let (co, si) = (cs[row * half + j], sn[row * half + j]);
                    want[i] = x1 * co - x2 * si;
                    want[i + 1] = x2 * co + x1 * si;
                }
            }
        }
    }
    let w64: Vec<f64> = want.iter().map(|&v| v as f64).collect();
    let g64: Vec<f64> = got.iter().map(|&v| v as f64).collect();
    let max_err = w64.iter().zip(&g64).map(|(a, b)| (a - b).abs()).fold(0.0f64, f64::max);
    // V must be untouched; folded into the cosine (a changed V lowers it).
    Ok((format!("vit_rope_il {rows}x{heads}x{hd} (max abs err {max_err:.1e})"), cosine(&w64, &g64), 0.999999))
}

fn check_attn(c: &mut Ctx, r: &mut Rng, n: usize) -> smalltide_core::Result<Check> {
    let (heads, hd) = (16usize, 128usize);
    let qkv: Vec<f32> = (0..n * 3 * heads * hd).map(|_| r.f() * 1.5).collect();
    let (dq, dout) = (c.up_f32(&qkv)?, c.zeros(n * heads * hd)?);
    c.b.vit_attn_hd128(dout, dq, n, heads, c.st)?;
    let got = c.down_f32(dout, n * heads * hd)?;
    let at = |row: usize, w: usize, h: usize, d: usize| qkv[(row * 3 + w) * heads * hd + h * hd + d] as f64;
    let scale = 1.0 / (hd as f64).sqrt();
    let mut worst = 1.0f64;
    for &(qi, h) in &[(0usize, 0usize), (n / 2, 7), (n - 1, 15), (n / 3, 3), (n / 5, 11)] {
        let sc: Vec<f64> = (0..n).map(|k| (0..hd).map(|d| at(qi, 0, h, d) * at(k, 1, h, d)).sum::<f64>() * scale).collect();
        let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = sc.iter().map(|v| (v - mx).exp()).collect();
        let z: f64 = e.iter().sum();
        let want: Vec<f64> = (0..hd).map(|d| (0..n).map(|k| e[k] * at(k, 2, h, d)).sum::<f64>() / z).collect();
        let g: Vec<f64> = (0..hd).map(|d| got[qi * heads * hd + h * hd + d] as f64).collect();
        worst = worst.min(cosine(&want, &g));
    }
    Ok((format!("vit_attn_hd128 n={n}"), worst, 0.999))
}

/// Runs every check, prints one line each and a summary; returns the process exit code.
pub fn run_smoke_kernels() -> i32 {
    let b = match GpuBackend::new_auto() {
        Ok(b) => b,
        Err(e) => {
            eprintln!("[smoke] FAIL: no GPU backend: {e}");
            return 2;
        }
    };
    match b.device_info() {
        Ok(i) => println!(
            "[smoke] GPU: {} ({} {}, {:.1} GiB)",
            i.device_name,
            i.backend_name,
            i.arch_name,
            i.total_vram_bytes as f64 / (1u64 << 30) as f64
        ),
        Err(e) => {
            eprintln!("[smoke] FAIL: device_info: {e}");
            return 2;
        }
    }
    let st = match b.create_stream(QueueKind::Compute) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[smoke] FAIL: create_stream: {e}");
            return 2;
        }
    };
    let mut c = Ctx { b: &b, st, bufs: Vec::new() };
    let mut r = Rng(0x5eed_1234_abcd_9876);
    let mut failed = 0usize;
    let mut errors = 0usize;
    let checks: Vec<Box<dyn Fn(&mut Ctx, &mut Rng) -> smalltide_core::Result<Check>>> = vec![
        Box::new(check_gemm),
        Box::new(check_rms),
        Box::new(check_rope),
        Box::new(|c, r| check_attn(c, r, 77)),
        Box::new(|c, r| check_attn(c, r, 1100)),
    ];
    for f in &checks {
        let t = std::time::Instant::now();
        match f(&mut c, &mut r) {
            Ok((name, cos, min)) => {
                let ok = cos.is_finite() && cos >= min;
                if !ok {
                    failed += 1;
                }
                println!(
                    "[smoke] {} {name}: cosine {cos:.7} (need >= {min}) in {:.0} ms",
                    if ok { "PASS" } else { "FAIL" },
                    t.elapsed().as_secs_f64() * 1e3
                );
            }
            Err(e) => {
                errors += 1;
                println!("[smoke] FAIL launch error: {e}");
            }
        }
        c.free_all();
    }
    let total = checks.len();
    println!(
        "[smoke] kernels: {}/{} passed{}",
        total - failed - errors,
        total,
        if errors > 0 { format!(", {errors} launch errors") } else { String::new() }
    );
    if errors > 0 {
        2
    } else if failed > 0 {
        1
    } else {
        0
    }
}
