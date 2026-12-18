//! Times the Pixtral tower on the real checkpoint (synthetic patches) and the hd128 attention
//! kernel alone. Runs beside a live server (~0.5 GiB VRAM).
//! `cargo test --release -p smalltide-model-nemochonk --test vision_bench -- --ignored --nocapture`
//! Env: `SMALLTIDE_NC_MODEL_DIR` (default `D:\models\NemoChonk-Nano-95B-A7B-Preview`),
//! `SMALLTIDE_NC_GRID` (`RxC` merged tokens, default `32x32`), `SMALLTIDE_NC_DUMP` (folder: write
//! `patches.bin` / `emb.bin` for an external reference).

use smalltide_backend_cuda::CudaBackend;
use smalltide_core::{ComputeBackend, QueueKind};
use smalltide_model_nemochonk::vision::{NemoChonkVisionTower, PATCH_K, PATCH_K_RAW, PER_TOKEN};

fn grid() -> (usize, usize) {
    std::env::var("SMALLTIDE_NC_GRID")
        .ok()
        .and_then(|g| g.split_once('x').and_then(|(r, c)| Some((r.parse().ok()?, c.parse().ok()?))))
        .unwrap_or((32, 32))
}

fn rnd(s: &mut u64) -> f32 {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    ((*s >> 40) as f32 / (1u64 << 24) as f32) * 3.6 - 1.8
}

#[test]
#[ignore]
fn encode_timing() {
    let dir = std::env::var("SMALLTIDE_NC_MODEL_DIR").unwrap_or_else(|_| r"D:\models\NemoChonk-Nano-95B-A7B-Preview".into());
    let b = CudaBackend::new(0).unwrap();
    let st = b.create_stream(QueueKind::Compute).unwrap();
    let tower = NemoChonkVisionTower::open(std::path::Path::new(&dir), 3072).unwrap();
    let (rows, cols) = grid();
    let n = rows * cols * PER_TOKEN;
    let mut s = 0x1234_5678_9abc_def0u64;
    let mut patches = vec![0u16; n * PATCH_K];
    for p in 0..n {
        for k in 0..PATCH_K_RAW {
            patches[p * PATCH_K + k] = (rnd(&mut s).to_bits() >> 16) as u16;
        }
    }
    let mut emb = Vec::new();
    for i in 0..3 {
        let (e, stats) = tower.encode(&b, st, &patches, rows, cols).unwrap();
        eprintln!("run {i}: encoded {rows}x{cols} ({} tok) in {:.1} ms, {:.1} MiB", stats.tokens, stats.ms, stats.device_bytes as f64 / 1048576.0);
        emb = e;
    }
    assert!(emb.iter().all(|v| v.is_finite()));
    if let Ok(out) = std::env::var("SMALLTIDE_NC_DUMP") {
        let pb: Vec<u8> = patches.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(format!("{out}/patches.bin"), pb).unwrap();
        let eb: Vec<u8> = emb.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(format!("{out}/emb.bin"), eb).unwrap();
        eprintln!("wrote {out}/patches.bin, emb.bin ({rows}x{cols})");
    }
}

/// Attention alone vs an f64 CPU reference on a few query rows, then 30 timed calls at N = 4 * 1024.
#[test]
#[ignore]
fn attn_hd128_check_and_timing() {
    let b = CudaBackend::new(0).unwrap();
    let st = b.create_stream(QueueKind::Compute).unwrap();
    let (heads, hd) = (16usize, 128usize);
    for &n in &[77usize, 4096] {
        let mut s = 0xfeed_beef_1234_5678u64;
        let qkv: Vec<f32> = (0..n * 3 * heads * hd).map(|_| rnd(&mut s)).collect();
        let d_qkv = b.alloc_device(qkv.len() * 4).unwrap();
        let d_out = b.alloc_device(n * heads * hd * 4).unwrap();
        let bytes: Vec<u8> = qkv.iter().flat_map(|v| v.to_le_bytes()).collect();
        let pin = b.alloc_pinned(bytes.len()).unwrap();
        unsafe { b.pinned_as_mut_slice(pin).unwrap()[..bytes.len()].copy_from_slice(&bytes) };
        b.memcpy_h2d_async(d_qkv, 0, pin, 0, bytes.len(), st).unwrap();
        b.sync_stream(st).unwrap();
        b.free_pinned(pin).unwrap();
        b.vit_attn_hd128(d_out, d_qkv, n, heads, st).unwrap();
        b.sync_stream(st).unwrap();
        let mut ob = vec![0u8; n * heads * hd * 4];
        b.memcpy_d2h_sync(&mut ob, d_out, 0, st).unwrap();
        let out: Vec<f32> = ob.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        let scale = 1.0 / (hd as f64).sqrt();
        let at = |r: usize, w: usize, h: usize, d: usize| qkv[(r * 3 + w) * heads * hd + h * hd + d] as f64;
        let mut worst = 1.0f64;
        for &(qi, h) in &[(0usize, 0usize), (n / 2, 7), (n - 1, 15), (n / 3, 3)] {
            let sc: Vec<f64> = (0..n).map(|k| (0..hd).map(|d| at(qi, 0, h, d) * at(k, 1, h, d)).sum::<f64>() * scale).collect();
            let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = sc.iter().map(|v| (v - mx).exp()).collect();
            let z: f64 = e.iter().sum();
            let r: Vec<f64> = (0..hd).map(|d| (0..n).map(|k| e[k] * at(k, 2, h, d)).sum::<f64>() / z).collect();
            let g: Vec<f64> = (0..hd).map(|d| out[qi * heads * hd + h * hd + d] as f64).collect();
            let dot: f64 = r.iter().zip(&g).map(|(a, b)| a * b).sum();
            let na: f64 = r.iter().map(|a| a * a).sum::<f64>().sqrt();
            let nb: f64 = g.iter().map(|a| a * a).sum::<f64>().sqrt();
            worst = worst.min(dot / (na * nb));
        }
        eprintln!("attn n={n}: worst cosine vs f64 reference = {worst:.7}");
        assert!(worst > 0.999, "attention mismatch: {worst}");
        if n == 4096 {
            let t = std::time::Instant::now();
            for _ in 0..30 {
                b.vit_attn_hd128(d_out, d_qkv, n, heads, st).unwrap();
            }
            b.sync_stream(st).unwrap();
            eprintln!("attn n={n}: {:.2} ms/call (x30 = one encode's attention: {:.1} ms)", t.elapsed().as_secs_f64() * 1e3 / 30.0, t.elapsed().as_secs_f64() * 1e3);
        }
        b.free_device(d_qkv).unwrap();
        b.free_device(d_out).unwrap();
    }
}
