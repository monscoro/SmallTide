//! RDNA 4 (gfx1200 / gfx1201) HIP NemoChonk (Mistral 5 Nano) kernel parity & microbench suite.
//!
//! Designed for low-RAM / 16 GB VRAM systems (`< 96 MiB` VRAM, `< 64 MiB` host RAM).
//! Run on an AMD RDNA 4 GPU via:
//!   `cargo test -p smalltide-backend-hip --test nemochonk_kernels -- --nocapture`

use smalltide_backend_hip::HipBackend;
use smalltide_core::backend::MoeDispatchParams;
use smalltide_core::{ComputeBackend, DType, DeviceBuf, QueueKind, Stream};
use smalltide_io::stide_pack::ExpertSlabHeader;

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

fn as_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn as_bytes_mut<T>(s: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

fn upload(b: &HipBackend, dst: DeviceBuf, bytes: &[u8], stream: Stream) {
    let p = b.alloc_pinned(bytes.len().max(16)).unwrap();
    unsafe {
        b.pinned_as_mut_slice(p).unwrap()[..bytes.len()].copy_from_slice(bytes);
    }
    b.memcpy_h2d_async(dst, 0, p, 0, bytes.len(), stream).unwrap();
    b.sync_stream(stream).unwrap();
    b.free_pinned(p).unwrap();
}

fn upload_f32(b: &HipBackend, dst: DeviceBuf, data: &[f32], stream: Stream) {
    upload(b, dst, as_bytes(data), stream);
}

fn download_f32(b: &HipBackend, src: DeviceBuf, n: usize, stream: Stream) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    b.memcpy_d2h_sync(as_bytes_mut(&mut out), src, 0, stream).unwrap();
    out
}

fn download_u32(b: &HipBackend, src: DeviceBuf, n: usize, stream: Stream) -> Vec<u32> {
    let mut out = vec![0u32; n];
    b.memcpy_d2h_sync(as_bytes_mut(&mut out), src, 0, stream).unwrap();
    out
}

fn metrics(name: &str, got: &[f32], expected: &[f32]) -> (f32, f64) {
    assert_eq!(got.len(), expected.len(), "{name}: len mismatch");
    let mut max_diff = 0.0f32;
    let mut dot = 0.0f64;
    let mut ng = 0.0f64;
    let mut ne = 0.0f64;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        assert!(g.is_finite(), "{name}: non-finite GPU output {g}");
        max_diff = max_diff.max((g - e).abs());
        dot += g as f64 * e as f64;
        ng += g as f64 * g as f64;
        ne += e as f64 * e as f64;
    }
    let cos = if ng == 0.0 && ne == 0.0 {
        1.0
    } else {
        dot / (ng.sqrt() * ne.sqrt()).max(1e-30)
    };
    eprintln!("[hip-nc-test] {name:42} max_diff={max_diff:.3e} cos={cos:.7}");
    (max_diff, cos)
}

fn decode_e2m1(nibble: u8) -> f32 {
    const MAG: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = MAG[(nibble & 7) as usize];
    if (nibble & 8) != 0 { -v } else { v }
}

fn decode_ue8m0(e: u8) -> f32 {
    if e == 0 || e == 255 {
        0.0
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

fn try_hip_rdna4() -> Option<HipBackend> {
    match HipBackend::new_auto() {
        Ok(b) => {
            if let Ok(info) = b.device_info() {
                eprintln!("[hip-nc-test] Using HIP GPU: {} ({} MiB)", info.device_name, info.total_vram_bytes / (1024 * 1024));
            }
            Some(b)
        }
        Err(e) => {
            eprintln!("[hip-nc-test] Skipping (no supported HIP GPU): {e}");
            None
        }
    }
}

#[test]
fn nemochonk_wide_write_read_rmsnorm_and_dual_parity() {
    let Some(b) = try_hip_rdna4() else { return; };
    let stream = b.create_stream(QueueKind::Compute).unwrap();

    let rows = 4usize;
    let h = 3072usize;
    let streams_init: Vec<f32> = (0..rows * 3 * h).map(|i| ((i * 17 % 101) as f32 - 50.0) * 0.03).collect();
    let u1: Vec<f32> = (0..rows * h).map(|i| ((i * 31 % 89) as f32 - 44.0) * 0.02).collect();
    let u2: Vec<f32> = (0..rows * h).map(|i| ((i * 23 % 97) as f32 - 48.0) * 0.015).collect();
    let nw_a: Vec<f32> = (0..h).map(|i| 0.8 + (i % 13) as f32 * 0.03).collect();
    let nw_b: Vec<f32> = (0..h).map(|i| 1.1 - (i % 11) as f32 * 0.02).collect();
    let gamma = [0.95f32, 0.92, 0.98];
    let ww = [0.4f32, -0.25, 0.6];
    let aa = [0.5f32, 0.3, 0.2];
    let ab = [0.2f32, 0.5, 0.3];

    let d_s_ref = b.alloc_device(streams_init.len() * 4).unwrap();
    let d_s_fus = b.alloc_device(streams_init.len() * 4).unwrap();
    let d_u1 = b.alloc_device(u1.len() * 4).unwrap();
    let d_u2 = b.alloc_device(u2.len() * 4).unwrap();
    let d_nwa = b.alloc_device(h * 4).unwrap();
    let d_nwb = b.alloc_device(h * 4).unwrap();
    let d_oa_ref = b.alloc_device(rows * h * 4).unwrap();
    let d_ob_ref = b.alloc_device(rows * h * 4).unwrap();
    let d_oa_fus = b.alloc_device(rows * h * 4).unwrap();
    let d_ob_fus = b.alloc_device(rows * h * 4).unwrap();
    upload_f32(&b, d_u1, &u1, stream);
    upload_f32(&b, d_u2, &u2, stream);
    upload_f32(&b, d_nwa, &nw_a, stream);
    upload_f32(&b, d_nwb, &nw_b, stream);

    // 1. Single read + add_update2=Some + norm_w=Some
    upload_f32(&b, d_s_ref, &streams_init, stream);
    upload_f32(&b, d_s_fus, &streams_init, stream);
    b.nemochonk_wide_write(d_s_ref, d_u1, Some(d_u2), gamma, ww, rows, h, stream).unwrap();
    b.nemochonk_wide_read_rmsnorm(d_oa_ref, d_s_ref, aa, Some(d_nwa), rows, h, 1e-5, stream).unwrap();
    b.nemochonk_wide_write_read_rmsnorm(d_oa_fus, d_s_fus, d_u1, Some(d_u2), gamma, ww, aa, Some(d_nwa), rows, h, 1e-5, stream).unwrap();
    b.sync_stream(stream).unwrap();
    let (md, cos) = metrics("wide_write_read_rmsnorm(out)", &download_f32(&b, d_oa_fus, rows * h, stream), &download_f32(&b, d_oa_ref, rows * h, stream));
    assert!(md < 1e-5 && cos > 0.999999);
    let (md, cos) = metrics("wide_write_read_rmsnorm(streams)", &download_f32(&b, d_s_fus, rows * 3 * h, stream), &download_f32(&b, d_s_ref, rows * 3 * h, stream));
    assert!(md < 1e-5 && cos > 0.999999);

    // 2. Single read + norm_w=None
    upload_f32(&b, d_s_ref, &streams_init, stream);
    upload_f32(&b, d_s_fus, &streams_init, stream);
    b.nemochonk_wide_write(d_s_ref, d_u1, None, gamma, ww, rows, h, stream).unwrap();
    b.nemochonk_wide_read_rmsnorm(d_oa_ref, d_s_ref, aa, None, rows, h, 1e-5, stream).unwrap();
    b.nemochonk_wide_write_read_rmsnorm(d_oa_fus, d_s_fus, d_u1, None, gamma, ww, aa, None, rows, h, 1e-5, stream).unwrap();
    b.sync_stream(stream).unwrap();
    let (md, cos) = metrics("wide_write_read_nonorm(out)", &download_f32(&b, d_oa_fus, rows * h, stream), &download_f32(&b, d_oa_ref, rows * h, stream));
    assert!(md < 1e-5 && cos > 0.999999);

    // 3. Dual read + add_update2=Some
    upload_f32(&b, d_s_ref, &streams_init, stream);
    upload_f32(&b, d_s_fus, &streams_init, stream);
    b.nemochonk_wide_write(d_s_ref, d_u1, Some(d_u2), gamma, ww, rows, h, stream).unwrap();
    b.nemochonk_wide_read_dual_rmsnorm(d_oa_ref, d_ob_ref, d_s_ref, aa, d_nwa, ab, d_nwb, rows, h, 1e-5, stream).unwrap();
    b.nemochonk_wide_write_read_dual_rmsnorm(d_oa_fus, d_ob_fus, d_s_fus, d_u1, Some(d_u2), gamma, ww, aa, d_nwa, ab, d_nwb, rows, h, 1e-5, stream).unwrap();
    b.sync_stream(stream).unwrap();
    let (md, cos) = metrics("wide_write_read_dual(out_a)", &download_f32(&b, d_oa_fus, rows * h, stream), &download_f32(&b, d_oa_ref, rows * h, stream));
    assert!(md < 1e-5 && cos > 0.999999);
    let (md, cos) = metrics("wide_write_read_dual(out_b)", &download_f32(&b, d_ob_fus, rows * h, stream), &download_f32(&b, d_ob_ref, rows * h, stream));
    assert!(md < 1e-5 && cos > 0.999999);

    for buf in [d_s_ref, d_s_fus, d_u1, d_u2, d_nwa, d_nwb, d_oa_ref, d_ob_ref, d_oa_fus, d_ob_fus] {
        b.free_device(buf).unwrap();
    }
    b.destroy_stream(stream).unwrap();
}

fn bf16_rne(v: f32) -> f32 {
    let b = v.to_bits().wrapping_add(0x7FFF + ((v.to_bits() >> 16) & 1));
    f32::from_bits(b & 0xFFFF_0000)
}

fn download_u16(b: &HipBackend, src: DeviceBuf, n: usize, stream: Stream) -> Vec<u16> {
    let mut out = vec![0u16; n];
    b.memcpy_d2h_sync(as_bytes_mut(&mut out), src, 0, stream).unwrap();
    out
}

#[test]
fn nemochonk_wide_bf16s_parity_vs_f32() {
    let Some(b) = try_hip_rdna4() else { return; };
    let stream = b.create_stream(QueueKind::Compute).unwrap();

    let rows = 4usize;
    let h = 3072usize;
    // BF16-rounded stream values: the f32 reference kernels run on exactly these
    // values, so their arithmetic matches the bf16s kernels bit-for-bit; only the
    // stored streams differ (by the RNE rounding). Mirrors nemochonk_ops.cuh semantics
    // (mixed value taken from pre-rounding FP32 registers).
    let streams_raw: Vec<f32> = (0..rows * 3 * h).map(|i| ((i * 17 % 101) as f32 - 50.0) * 0.03).collect();
    let streams_r: Vec<f32> = streams_raw.iter().map(|&v| bf16_rne(v)).collect();
    let streams_bf16: Vec<u16> = streams_r.iter().map(|&v| (v.to_bits() >> 16) as u16).collect();
    let u1: Vec<f32> = (0..rows * h).map(|i| ((i * 31 % 89) as f32 - 44.0) * 0.02).collect();
    let u2: Vec<f32> = (0..rows * h).map(|i| ((i * 23 % 97) as f32 - 48.0) * 0.015).collect();
    let nw_a: Vec<f32> = (0..h).map(|i| 0.8 + (i % 13) as f32 * 0.03).collect();
    let nw_b: Vec<f32> = (0..h).map(|i| 1.1 - (i % 11) as f32 * 0.02).collect();
    let gamma = [0.95f32, 0.92, 0.98];
    let ww = [0.4f32, -0.25, 0.6];
    let aa = [0.5f32, 0.3, 0.2];
    let ab = [0.2f32, 0.5, 0.3];

    let d_s_ref = b.alloc_device(rows * 3 * h * 4).unwrap();
    let d_s_bf = b.alloc_device(rows * 3 * h * 2).unwrap();
    let d_u1 = b.alloc_device(rows * h * 4).unwrap();
    let d_u2 = b.alloc_device(rows * h * 4).unwrap();
    let d_nwa = b.alloc_device(h * 4).unwrap();
    let d_nwb = b.alloc_device(h * 4).unwrap();
    let d_oa_ref = b.alloc_device(rows * h * 4).unwrap();
    let d_ob_ref = b.alloc_device(rows * h * 4).unwrap();
    let d_oa_bf = b.alloc_device(rows * h * 4).unwrap();
    let d_ob_bf = b.alloc_device(rows * h * 4).unwrap();
    upload_f32(&b, d_u1, &u1, stream);
    upload_f32(&b, d_u2, &u2, stream);
    upload_f32(&b, d_nwa, &nw_a, stream);
    upload_f32(&b, d_nwb, &nw_b, stream);
    assert!(b.supports_nemochonk_bf16_streams(), "HIP must report BF16 streams support");

    // 0. repeat_hc_bf16: FP32 embedding -> 3 BF16 copies, exact bits.
    let d_rep = b.alloc_device(rows * 3 * h * 2).unwrap();
    b.nemochonk_repeat_hc_bf16(d_rep, d_u1, rows, 3, h, stream).unwrap();
    b.sync_stream(stream).unwrap();
    let rep = download_u16(&b, d_rep, rows * 3 * h, stream);
    let mut rep_exp = vec![0u16; rows * 3 * h];
    for r in 0..rows {
        for s in 0..3 {
            for d in 0..h {
                rep_exp[((r * 3) + s) * h + d] = (bf16_rne(u1[r * h + d]).to_bits() >> 16) as u16;
            }
        }
    }
    let rep_mismatch = rep.iter().zip(&rep_exp).filter(|(g, e)| g != e).count();
    assert_eq!(rep_mismatch, 0, "repeat_hc_bf16 bits mismatch count={rep_mismatch}");
    b.free_device(d_rep).unwrap();

    // 1. Fused write+read (single): outputs identical, stored streams = RNE(f32 streams).
    upload_f32(&b, d_s_ref, &streams_r, stream);
    upload(&b, d_s_bf, as_bytes(&streams_bf16), stream);
    b.nemochonk_wide_write_read_rmsnorm(d_oa_ref, d_s_ref, d_u1, Some(d_u2), gamma, ww, aa, Some(d_nwa), rows, h, 1e-5, stream).unwrap();
    b.nemochonk_wide_write_read_rmsnorm_bf16s(d_oa_bf, d_s_bf, d_u1, Some(d_u2), gamma, ww, aa, Some(d_nwa), rows, h, 1e-5, stream).unwrap();
    b.sync_stream(stream).unwrap();
    let (md, cos) = metrics("bf16s_write_read(out)", &download_f32(&b, d_oa_bf, rows * h, stream), &download_f32(&b, d_oa_ref, rows * h, stream));
    assert!(md < 1e-5 && cos > 0.999999, "bf16s write_read out mismatch md={md} cos={cos}");
    let s_ref = download_f32(&b, d_s_ref, rows * 3 * h, stream);
    let s_exp: Vec<f32> = s_ref.iter().map(|&v| bf16_rne(v)).collect();
    let s_got = download_u16(&b, d_s_bf, rows * 3 * h, stream);
    let s_got_f: Vec<f32> = s_got.iter().map(|&w| f32::from_bits((w as u32) << 16)).collect();
    let (md, cos) = metrics("bf16s_write_read(streams_rne)", &s_got_f, &s_exp);
    assert!(md == 0.0 && cos > 0.999999, "bf16s streams must equal RNE(f32 streams) exactly md={md}");

    // 2. Fused write+read (dual) + plain dual read on the rounded streams.
    upload_f32(&b, d_s_ref, &streams_r, stream);
    upload(&b, d_s_bf, as_bytes(&streams_bf16), stream);
    b.nemochonk_wide_write_read_dual_rmsnorm(d_oa_ref, d_ob_ref, d_s_ref, d_u1, Some(d_u2), gamma, ww, aa, d_nwa, ab, d_nwb, rows, h, 1e-5, stream).unwrap();
    b.nemochonk_wide_write_read_dual_rmsnorm_bf16s(d_oa_bf, d_ob_bf, d_s_bf, d_u1, Some(d_u2), gamma, ww, aa, d_nwa, ab, d_nwb, rows, h, 1e-5, stream).unwrap();
    b.sync_stream(stream).unwrap();
    let (md, cos) = metrics("bf16s_write_read_dual(out_a)", &download_f32(&b, d_oa_bf, rows * h, stream), &download_f32(&b, d_oa_ref, rows * h, stream));
    assert!(md < 1e-5 && cos > 0.999999, "bf16s dual out_a mismatch md={md} cos={cos}");
    let (md, cos) = metrics("bf16s_write_read_dual(out_b)", &download_f32(&b, d_ob_bf, rows * h, stream), &download_f32(&b, d_ob_ref, rows * h, stream));
    assert!(md < 1e-5 && cos > 0.999999, "bf16s dual out_b mismatch md={md} cos={cos}");

    // 3. Plain single read (no write) on the bf16 streams from step 2 vs f32 read.
    let s_now = download_u16(&b, d_s_bf, rows * 3 * h, stream);
    let s_now_f: Vec<f32> = s_now.iter().map(|&w| f32::from_bits((w as u32) << 16)).collect();
    upload_f32(&b, d_s_ref, &s_now_f, stream);
    b.nemochonk_wide_read_rmsnorm(d_oa_ref, d_s_ref, aa, Some(d_nwa), rows, h, 1e-5, stream).unwrap();
    b.nemochonk_wide_read_rmsnorm_bf16s(d_oa_bf, d_s_bf, aa, Some(d_nwa), rows, h, 1e-5, stream).unwrap();
    b.nemochonk_wide_read_dual_rmsnorm(d_oa_ref, d_ob_ref, d_s_ref, aa, d_nwa, ab, d_nwb, rows, h, 1e-5, stream).unwrap();
    b.nemochonk_wide_read_dual_rmsnorm_bf16s(d_oa_bf, d_ob_bf, d_s_bf, aa, d_nwa, ab, d_nwb, rows, h, 1e-5, stream).unwrap();
    b.sync_stream(stream).unwrap();
    let (md, cos) = metrics("bf16s_read_single(out)", &download_f32(&b, d_oa_bf, rows * h, stream), &download_f32(&b, d_oa_ref, rows * h, stream));
    assert!(md < 1e-5 && cos > 0.999999, "bf16s single read mismatch md={md} cos={cos}");
    let (md, cos) = metrics("bf16s_read_dual(out_b)", &download_f32(&b, d_ob_bf, rows * h, stream), &download_f32(&b, d_ob_ref, rows * h, stream));
    assert!(md < 1e-5 && cos > 0.999999, "bf16s dual read mismatch md={md} cos={cos}");

    for buf in [d_s_ref, d_s_bf, d_u1, d_u2, d_nwa, d_nwb, d_oa_ref, d_ob_ref, d_oa_bf, d_ob_bf] {
        b.free_device(buf).unwrap();
    }
    b.destroy_stream(stream).unwrap();
}

/// Numerical class B (bounded rounding change) for the BF16 wide-residual streams.
///
/// The existing `nemochonk_wide_bf16s_parity_vs_f32` compares the two kernel families on
/// *pre-rounded* inputs, which is why it can assert `md == 0` on the stored streams. Production
/// does not look like that: there the residual stream keeps getting re-rounded to BF16 on every
/// write, so the BF16 path and the former f32 path drift apart. This test measures that drift
/// over a production-shaped chain (one write+read per layer, streams carried across layers,
/// unrounded f32 inputs) and asserts an explicit bound instead of claiming bit-exactness.
///
/// The bound is deliberately two-sided: it fails if the drift grows (a regression in the BF16
/// path) and it fails if the drift vanishes (which would mean the test no longer measures the
/// production situation, e.g. because someone pre-rounded the inputs again).
#[test]
fn nemochonk_wide_bf16s_production_drift_bound() {
    let Some(b) = try_hip_rdna4() else { return; };
    if !b.supports_nemochonk_bf16_streams() {
        // Capability rule: without the loaded kernels the BF16 path must be off, and then
        // there is no drift to bound. Report instead of failing so a partial code object
        // does not turn this into a false alarm.
        eprintln!("[bf16s-drift] BF16-stream kernels not loaded on this code object - skipped");
        return;
    }
    let stream = b.create_stream(QueueKind::Compute).unwrap();

    // Production-shaped shapes: one decode row, real hidden size, several layers in a chain.
    let rows = 1usize;
    let h = 3072usize;
    let layers = 8usize;
    let streams_init: Vec<f32> = (0..rows * 3 * h)
        .map(|i| ((i * 17 % 101) as f32 - 50.0) * 0.03)
        .collect();
    let u1: Vec<f32> = (0..rows * h).map(|i| ((i * 31 % 89) as f32 - 44.0) * 0.02).collect();
    let u2: Vec<f32> = (0..rows * h).map(|i| ((i * 23 % 97) as f32 - 48.0) * 0.015).collect();
    let nw_a: Vec<f32> = (0..h).map(|i| 0.8 + (i % 13) as f32 * 0.03).collect();
    let gamma = [0.95f32, 0.92, 0.98];
    let ww = [0.4f32, -0.25, 0.6];
    let aa = [0.5f32, 0.3, 0.2];

    let d_s_f32 = b.alloc_device(rows * 3 * h * 4).unwrap();
    let d_s_bf16 = b.alloc_device(rows * 3 * h * 2).unwrap();
    let d_u1 = b.alloc_device(rows * h * 4).unwrap();
    let d_u2 = b.alloc_device(rows * h * 4).unwrap();
    let d_nwa = b.alloc_device(h * 4).unwrap();
    let d_o_f32 = b.alloc_device(rows * h * 4).unwrap();
    let d_o_bf16 = b.alloc_device(rows * h * 4).unwrap();
    upload_f32(&b, d_u1, &u1, stream);
    upload_f32(&b, d_u2, &u2, stream);
    upload_f32(&b, d_nwa, &nw_a, stream);
    upload_f32(&b, d_s_f32, &streams_init, stream);
    // Same starting values, but stored as BF16 (exactly what `repeat_hc_bf16` does in production).
    let streams_bf16: Vec<u16> = streams_init.iter().map(|&v| (bf16_rne(v).to_bits() >> 16) as u16).collect();
    upload(&b, d_s_bf16, as_bytes(&streams_bf16), stream);

    let mut max_md = 0.0f32;
    let mut min_cos = 1.0f64;
    for layer in 0..layers {
        // f32 reference chain: streams stay f32 across layers.
        b.nemochonk_wide_write_read_rmsnorm(d_o_f32, d_s_f32, d_u1, Some(d_u2), gamma, ww, aa, Some(d_nwa), rows, h, 1e-5, stream).unwrap();
        // BF16 production chain: streams are re-rounded to BF16 on every write.
        b.nemochonk_wide_write_read_rmsnorm_bf16s(d_o_bf16, d_s_bf16, d_u1, Some(d_u2), gamma, ww, aa, Some(d_nwa), rows, h, 1e-5, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let (md, cos) = metrics(
            "bf16s_production_chain(out)",
            &download_f32(&b, d_o_bf16, rows * h, stream),
            &download_f32(&b, d_o_f32, rows * h, stream),
        );
        max_md = max_md.max(md);
        min_cos = min_cos.min(cos);
        if layer == 0 || layer + 1 == layers {
            eprintln!("[bf16s-drift] layer {layer}: md={md:.3e} cos={cos:.9}");
        }
    }

    // Documented bound for class B, derived from measurement, not from taste.
    // Measured 2026-12-29 on RX 9060 XT (gfx1200): max_md = 1.54e-2, min_cos = 0.9999971 over the
    // 8-layer chain, i.e. ~1% relative drift on stream values of order 1.5 -- exactly what
    // per-store BF16 rounding (relative eps 2^-8 ~ 0.4%) accumulates to over 8 layers. The
    // asserted bound keeps ~3x headroom over the measurement and still trips if the drift grows
    // by an order of magnitude.
    const MAX_MD_BOUND: f32 = 5e-2;
    const MIN_COS_BOUND: f64 = 0.9999;
    eprintln!("[bf16s-drift] over {layers} layers: max_md={max_md:.3e} min_cos={min_cos:.9}");
    assert!(max_md < MAX_MD_BOUND, "BF16-stream drift grew beyond the documented bound: max_md={max_md} (bound {MAX_MD_BOUND})");
    assert!(min_cos > MIN_COS_BOUND, "BF16-stream cosine below the documented bound: min_cos={min_cos} (bound {MIN_COS_BOUND})");
    assert!(max_md > 0.0, "BF16 path is bit-identical to the f32 path - inputs look pre-rounded, the test no longer measures production drift");

    for buf in [d_s_f32, d_s_bf16, d_u1, d_u2, d_nwa, d_o_f32, d_o_bf16] {
        b.free_device(buf).unwrap();
    }
    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_gdp_prefill_wy_parity_and_bench() {
    let Some(b) = try_hip_rdna4() else { return; };
    let stream = b.create_stream(QueueKind::Compute).unwrap();

    let n_heads = 24usize;
    let qkv_dim = n_heads * 128 + 3 * n_heads * (128 + 64);

    // 1. Parity at non-multiple-of-16 rows (70) and multi-subchunk rows (580 > sub_cap=512).
    for &wy_rows in &[70usize, 580usize] {
        let wy_qkv: Vec<f32> = (0..wy_rows * qkv_dim).map(|i| ((i * 29 % 97) as f32 - 48.0) * 0.03).collect();
        let wy_a: Vec<f32> = (0..wy_rows * n_heads).map(|i| ((i * 17 % 41) as f32 - 20.0) * 0.1).collect();
        let wy_b: Vec<f32> = (0..wy_rows * 3 * n_heads).map(|i| ((i * 13 % 37) as f32 - 18.0) * 0.15).collect();
        let wy_al: Vec<f32> = (0..n_heads).map(|i| -2.0 + (i as f32) * 0.05).collect();
        let wy_dt: Vec<f32> = (0..n_heads).map(|i| -0.5 + (i as f32) * 0.02).collect();
        let wy_s0: Vec<f32> = (0..n_heads * 128 * 64).map(|i| ((i * 11 % 67) as f32 - 33.0) * 0.01).collect();

        let d_wqkv = b.alloc_device(wy_qkv.len() * 4).unwrap();
        let d_wa = b.alloc_device(wy_a.len() * 4).unwrap();
        let d_wb = b.alloc_device(wy_b.len() * 4).unwrap();
        let d_wal = b.alloc_device(wy_al.len() * 4).unwrap();
        let d_wdt = b.alloc_device(wy_dt.len() * 4).unwrap();
        let d_ws_in = b.alloc_device(wy_s0.len() * 4).unwrap();
        let d_ws_ref = b.alloc_device(wy_s0.len() * 4).unwrap();
        let d_ws_wy = b.alloc_device(wy_s0.len() * 4).unwrap();
        let d_wo_ref = b.alloc_device(wy_rows * n_heads * 64 * 4).unwrap();
        let d_wo_wy = b.alloc_device(wy_rows * n_heads * 64 * 4).unwrap();
        let d_wscr = b.alloc_device(512 * 67_584).unwrap();
        upload_f32(&b, d_wqkv, &wy_qkv, stream);
        upload_f32(&b, d_wa, &wy_a, stream);
        upload_f32(&b, d_wb, &wy_b, stream);
        upload_f32(&b, d_wal, &wy_al, stream);
        upload_f32(&b, d_wdt, &wy_dt, stream);
        upload_f32(&b, d_ws_in, &wy_s0, stream);

        b.nemochonk_gdp_recurrent(d_wo_ref, d_ws_ref, d_ws_in, d_wqkv, d_wa, d_wb, d_wal, d_wdt, n_heads, 3, -1e30, wy_rows, stream).unwrap();
        b.nemochonk_gdp_prefill_wy(d_wo_wy, d_ws_wy, d_ws_in, d_wqkv, d_wa, d_wb, d_wal, d_wdt, d_wscr, n_heads, 3, -1e30, wy_rows, stream).unwrap();
        b.sync_stream(stream).unwrap();

        let (md_o, cos_o) = metrics(
            &format!("gdp_prefill_wy(rows={wy_rows},out)"),
            &download_f32(&b, d_wo_wy, wy_rows * n_heads * 64, stream),
            &download_f32(&b, d_wo_ref, wy_rows * n_heads * 64, stream),
        );
        let (md_s, cos_s) = metrics(
            &format!("gdp_prefill_wy(rows={wy_rows},state)"),
            &download_f32(&b, d_ws_wy, wy_s0.len(), stream),
            &download_f32(&b, d_ws_ref, wy_s0.len(), stream),
        );
        assert!(md_o < 1e-2 && cos_o > 0.9998, "gdp_wy out mismatch rows={wy_rows}: md={md_o} cos={cos_o}");
        assert!(md_s < 1e-2 && cos_s > 0.9998, "gdp_wy state mismatch rows={wy_rows}: md={md_s} cos={cos_s}");

        for buf in [d_wqkv, d_wa, d_wb, d_wal, d_wdt, d_ws_in, d_ws_ref, d_ws_wy, d_wo_ref, d_wo_wy, d_wscr] {
            b.free_device(buf).unwrap();
        }
    }

    // 2. Microbench at rows=512 (serial vs RDNA 4 WMMA WY)
    let pre_rows = 512usize;
    let d_gout = b.alloc_device(pre_rows * n_heads * 64 * 4).unwrap();
    let d_gs = b.alloc_device(n_heads * 128 * 64 * 4).unwrap();
    let d_gqkv = b.alloc_device(pre_rows * qkv_dim * 4).unwrap();
    let d_gar = b.alloc_device(pre_rows * n_heads * 4).unwrap();
    let d_gbr = b.alloc_device(pre_rows * 3 * n_heads * 4).unwrap();
    let d_gal = b.alloc_device(n_heads * 4).unwrap();
    let d_gdt = b.alloc_device(n_heads * 4).unwrap();
    let d_wscr = b.alloc_device(pre_rows * 67_584).unwrap();
    for (buf, n) in [
        (d_gs, n_heads * 128 * 64),
        (d_gqkv, pre_rows * qkv_dim),
        (d_gar, pre_rows * n_heads),
        (d_gbr, pre_rows * 3 * n_heads),
        (d_gal, n_heads),
        (d_gdt, n_heads),
    ] {
        b.zero_f32(buf, n, stream).unwrap();
    }
    b.sync_stream(stream).unwrap();

    for _ in 0..2 {
        b.nemochonk_gdp_recurrent(d_gout, d_gs, d_gs, d_gqkv, d_gar, d_gbr, d_gal, d_gdt, n_heads, 3, -1e30, pre_rows, stream).unwrap();
    }
    b.sync_stream(stream).unwrap();
    let t0 = std::time::Instant::now();
    for _ in 0..5 {
        b.nemochonk_gdp_recurrent(d_gout, d_gs, d_gs, d_gqkv, d_gar, d_gbr, d_gal, d_gdt, n_heads, 3, -1e30, pre_rows, stream).unwrap();
    }
    b.sync_stream(stream).unwrap();
    let ser_ms = t0.elapsed().as_secs_f64() * 1e3 / 5.0;

    for _ in 0..2 {
        b.nemochonk_gdp_prefill_wy(d_gout, d_gs, d_gs, d_gqkv, d_gar, d_gbr, d_gal, d_gdt, d_wscr, n_heads, 3, -1e30, pre_rows, stream).unwrap();
    }
    b.sync_stream(stream).unwrap();
    let t1 = std::time::Instant::now();
    for _ in 0..10 {
        b.nemochonk_gdp_prefill_wy(d_gout, d_gs, d_gs, d_gqkv, d_gar, d_gbr, d_gal, d_gdt, d_wscr, n_heads, 3, -1e30, pre_rows, stream).unwrap();
    }
    b.sync_stream(stream).unwrap();
    let wy_ms = t1.elapsed().as_secs_f64() * 1e3 / 10.0;
    eprintln!(
        "[hip-nc-bench] gdp(rows=512): serial={ser_ms:.2} ms/L -> WY_WMMA={wy_ms:.2} ms/L ({:.2}x faster, 32L={:.1} ms)",
        ser_ms / wy_ms.max(1e-6),
        wy_ms * 32.0
    );

    for buf in [d_gout, d_gs, d_gqkv, d_gar, d_gbr, d_gal, d_gdt, d_wscr] {
        b.free_device(buf).unwrap();
    }
    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_router_moe_bitmask_and_reduce_norm_parity() {
    let Some(b) = try_hip_rdna4() else { return; };
    let stream = b.create_stream(QueueKind::Compute).unwrap();

    // 1. Router + MoE MXFP4 with Neuron-Major W2 (`_reserved[0] = 1`) at production shape (H=768, I=4096)
    //    comparing fused router+group+bitmask W1->W2 against CPU FP32 reference for rows=1 (np=1) and rows=4 (np=1..4)!
    let num_exp = 512usize;
    let top_k = 10usize;
    let latent = 768usize;
    let inter = 4096usize;
    let n_slots = 4usize;

    let w1_w_bytes = inter * (latent / 2);
    let w1_s_bytes = inter * (latent / 32);
    let w2_w_bytes = inter * (latent / 2); // neuron-major: [inter, latent/2]
    let w2_s_bytes = (inter / 32) * latent; // neuron-major: [inter/32, latent]
    let w1_w_off = 64usize;
    let w1_s_off = align_up(w1_w_off + w1_w_bytes, 64);
    let w2_w_off = align_up(w1_s_off + w1_s_bytes, 64);
    let w2_s_off = align_up(w2_w_off + w2_w_bytes, 64);
    let slab_bytes = align_up(w2_s_off + w2_s_bytes, 4096);

    let mut pool = vec![0u8; n_slots * slab_bytes];
    for s in 0..n_slots {
        let base = s * slab_bytes;
        let mut hdr = ExpertSlabHeader {
            w13_outer_scale: 1.0,
            w2_outer_scale: 1.0,
            w13_weight_offset: w1_w_off as u32,
            w13_scale_offset: w1_s_off as u32,
            w2_weight_offset: w2_w_off as u32,
            w2_scale_offset: w2_s_off as u32,
            dtype_tag: 4,
            _reserved: [0; 9],
        };
        hdr._reserved[0] = 1; // Neuron-major W2!
        pool[base..base + 64].copy_from_slice(as_bytes(&[hdr]));
        // Negative-biased W1 so ~80% of ReLU^2 neurons are zero (exercises sparse bitmask!).
        for n in 0..inter {
            let pos = (n + s) % 5 == 0;
            for j in 0..(latent / 2) {
                let lo = (((s * 37 + n * 7 + j * 13) % 5) as u8) | if pos { 0 } else { 8 };
                let hi = (((s * 19 + n * 11 + j * 5) % 5) as u8) | if pos { 0 } else { 8 };
                pool[base + w1_w_off + n * (latent / 2) + j] = lo | (hi << 4);
            }
            for g in 0..(latent / 32) {
                pool[base + w1_s_off + n * (latent / 32) + g] = 121 + ((n + g) % 3) as u8;
            }
        }
        for i in 0..w2_w_bytes {
            let lo = ((s * 29 + i * 17) % 15) as u8;
            let hi = ((s * 13 + i * 23) % 15) as u8;
            pool[base + w2_w_off + i] = lo | (hi << 4);
        }
        for i in 0..w2_s_bytes {
            pool[base + w2_s_off + i] = 121 + (i % 4) as u8;
        }
    }

    let d_pool = b.alloc_device(pool.len()).unwrap();
    upload(&b, d_pool, &pool, stream);
    let slot_table: Vec<u32> = (0..num_exp).map(|e| (e % n_slots) as u32).collect();
    let d_slot = b.alloc_device(num_exp * 4).unwrap();
    upload(&b, d_slot, as_bytes(&slot_table), stream);
    let biases: Vec<f32> = (0..num_exp).map(|i| ((i * 11 % 31) as f32 - 15.0) * 0.01).collect();
    let d_biases = b.alloc_device(biases.len() * 4).unwrap();
    upload_f32(&b, d_biases, &biases, stream);

    for &rows in &[1usize, 4usize] {
        let logits: Vec<f32> = (0..rows * num_exp)
            .map(|i| ((i * 19 % 127) as f32 - 63.0) * 0.05)
            .collect();
        let zin: Vec<f32> = (0..rows * latent)
            .map(|i| 0.15 + (((i * 23 % 71) as f32 - 35.0) * 0.005))
            .collect();
        let d_logits = b.alloc_device(logits.len() * 4).unwrap();
        let d_zin = b.alloc_device(zin.len() * 4).unwrap();
        let d_x16 = b.alloc_device(rows * latent * 2).unwrap();
        let d_mid = b.alloc_device(rows * top_k * inter * 2).unwrap();
        let d_tmp_fus = b.alloc_device(rows * top_k * latent * 4).unwrap();
        let d_tmp_ref = b.alloc_device(rows * top_k * latent * 4).unwrap();
        let d_rt_fus = b.alloc_device(rows * 20 * 4).unwrap();
        let d_rt_ref = b.alloc_device(rows * 20 * 4).unwrap();
        // Big desc so bitmask path (`use_bm`) is enabled, plus small desc so non-bm path is used as reference!
        let d_desc_bm = b.alloc_device(rows * top_k * 20 + rows * top_k * 512 + 8192).unwrap();
        let d_desc_nobm = b.alloc_device(rows * top_k * 20 + 16).unwrap();

        upload_f32(&b, d_logits, &logits, stream);
        upload_f32(&b, d_zin, &zin, stream);

        let mp = MoeDispatchParams {
            batch_size: rows,
            hidden_size: latent,
            intermediate_size: inter,
            top_k,
            weight_dtype: DType::MXFP4,
            expert_stride_bytes: slab_bytes,
        };
        // Unfused + non-bitmask reference
        b.nemochonk_router_topk10(d_rt_ref, d_logits, d_biases, 3.16, false, num_exp, rows, stream).unwrap();
        b.nemochonk_moe_mxfp4_grouped(d_mid, d_tmp_ref, d_zin, d_x16, d_rt_ref, d_slot, d_pool, d_desc_nobm, rows, mp, stream).unwrap();
        // Fused router + group + bitmask W1 -> W2
        b.nemochonk_router_moe_mxfp4_grouped(
            d_mid, d_tmp_fus, d_zin, d_x16, d_rt_fus, d_logits, d_biases,
            3.16, false, num_exp, d_slot, d_pool, d_desc_bm, rows, mp, stream,
        ).unwrap();
        b.sync_stream(stream).unwrap();

        assert_eq!(download_u32(&b, d_rt_fus, rows * 20, stream), download_u32(&b, d_rt_ref, rows * 20, stream));
        let got_tmp = download_f32(&b, d_tmp_fus, rows * top_k * latent, stream);
        let ref_tmp = download_f32(&b, d_tmp_ref, rows * top_k * latent, stream);
        let (md, cos) = metrics(&format!("router_moe_bm_vs_nobm(rows={rows})"), &got_tmp, &ref_tmp);
        assert!(md < 1e-3 && cos > 0.999999, "bm vs nobm mismatch rows={rows}: md={md} cos={cos}");

        // Spot-check pair 0 against exact CPU MXFP4 reference!
        let rt0 = download_u32(&b, d_rt_fus, 20, stream);
        let exp0 = rt0[0] as usize;
        let sl0 = slot_table[exp0] as usize;
        let base = sl0 * slab_bytes;
        let mut mid_cpu = vec![0.0f32; inter];
        for n in 0..inter {
            let mut acc = 0.0f64;
            for g in 0..(latent / 32) {
                let sc = decode_ue8m0(pool[base + w1_s_off + n * (latent / 32) + g]) as f64;
                let mut dot = 0.0f64;
                for j in 0..16 {
                    let byte = pool[base + w1_w_off + n * (latent / 2) + g * 16 + j];
                    dot += decode_e2m1(byte & 0xF) as f64 * zin[g * 32 + j * 2] as f64;
                    dot += decode_e2m1(byte >> 4) as f64 * zin[g * 32 + j * 2 + 1] as f64;
                }
                acc += dot * sc;
            }
            let v = acc as f32;
            mid_cpu[n] = if v <= 0.0 { 0.0 } else { let c = 16.0 * (v / 16.0).tanh(); c * c };
        }
        let mut out_cpu = vec![0.0f32; latent];
        for k in 0..inter {
            let m = mid_cpu[k] as f64;
            if m == 0.0 { continue; }
            let g = k / 32;
            for c2 in 0..(latent / 2) {
                let byte = pool[base + w2_w_off + k * (latent / 2) + c2];
                let s0 = decode_ue8m0(pool[base + w2_s_off + g * latent + c2 * 2]) as f64;
                let s1 = decode_ue8m0(pool[base + w2_s_off + g * latent + c2 * 2 + 1]) as f64;
                out_cpu[c2 * 2] += (m * decode_e2m1(byte & 0xF) as f64 * s0) as f32;
                out_cpu[c2 * 2 + 1] += (m * decode_e2m1(byte >> 4) as f64 * s1) as f32;
            }
        }
        let (md_c, cos_c) = metrics(&format!("router_moe_bm_vs_cpu(rows={rows},pair0)"), &got_tmp[..latent], &out_cpu);
        assert!(cos_c > 0.9999 && md_c < 0.05, "bm vs cpu mismatch: md={md_c} cos={cos_c}");

        for buf in [d_logits, d_zin, d_x16, d_mid, d_tmp_fus, d_tmp_ref, d_rt_fus, d_rt_ref, d_desc_bm, d_desc_nobm] {
            b.free_device(buf).unwrap();
        }
    }

    // 2. Vectorized `moe_reduce_norm` at hidden=768 and hidden=3072 (with and without renorm_slot_table)
    for &hid in &[768usize, 3072usize] {
        let rows = 3usize;
        let tmp_h: Vec<f32> = (0..rows * top_k * hid).map(|i| ((i * 29 % 83) as f32 - 41.0) * 0.02).collect();
        let nw_h: Vec<f32> = (0..hid).map(|i| 0.7 + (i % 19) as f32 * 0.03).collect();
        let mut route_u32 = vec![0u32; rows * 2 * top_k];
        for r in 0..rows {
            for k in 0..top_k {
                route_u32[r * 2 * top_k + k] = (r * 17 + k * 3) as u32;
                route_u32[r * 2 * top_k + top_k + k] = (0.1 + 0.05 * k as f32).to_bits();
            }
        }
        let mut renorm_st = vec![0xFFFF_FFFFu32; num_exp];
        for e in (0..num_exp).step_by(2) {
            renorm_st[e] = e as u32;
        }
        let d_tmp = b.alloc_device(tmp_h.len() * 4).unwrap();
        let d_nw = b.alloc_device(hid * 4).unwrap();
        let d_rt = b.alloc_device(route_u32.len() * 4).unwrap();
        let d_rst = b.alloc_device(num_exp * 4).unwrap();
        let d_out = b.alloc_device(rows * hid * 4).unwrap();
        upload_f32(&b, d_tmp, &tmp_h, stream);
        upload_f32(&b, d_nw, &nw_h, stream);
        upload(&b, d_rt, as_bytes(&route_u32), stream);
        upload(&b, d_rst, as_bytes(&renorm_st), stream);

        for use_renorm in [false, true] {
            b.nemochonk_moe_reduce_norm(
                d_out, d_tmp, d_rt, if use_renorm { Some(d_rst) } else { None }, d_nw, rows, hid, top_k, 1e-5, stream,
            ).unwrap();
            b.sync_stream(stream).unwrap();
            let got = download_f32(&b, d_out, rows * hid, stream);

            let mut expected = vec![0.0f32; rows * hid];
            for r in 0..rows {
                let ids = &route_u32[r * 2 * top_k..r * 2 * top_k + top_k];
                let wts: Vec<f32> = (0..top_k).map(|k| f32::from_bits(route_u32[r * 2 * top_k + top_k + k])).collect();
                let mut ew = wts.clone();
                if use_renorm {
                    let tot: f32 = wts.iter().sum();
                    let ex: f32 = (0..top_k).filter(|&k| renorm_st[ids[k] as usize] != 0xFFFF_FFFF).map(|k| wts[k]).sum();
                    let rn = if ex > 1e-12 { tot / ex } else { 0.0 };
                    for k in 0..top_k {
                        ew[k] = if renorm_st[ids[k] as usize] != 0xFFFF_FFFF { wts[k] * rn } else { 0.0 };
                    }
                }
                let mut sq = 0.0f64;
                let mut acc = vec![0.0f32; hid];
                for d in 0..hid {
                    let mut s = 0.0f64;
                    for k in 0..top_k {
                        if ew[k] != 0.0 {
                            s += ew[k] as f64 * tmp_h[(r * top_k + k) * hid + d] as f64;
                        }
                    }
                    acc[d] = s as f32;
                    sq += s * s;
                }
                let inv = (sq / hid as f64 + 1e-5).sqrt().recip() as f32;
                for d in 0..hid {
                    expected[r * hid + d] = acc[d] * inv * nw_h[d];
                }
            }
            let (md, cos) = metrics(&format!("moe_reduce_norm(H={hid},renorm={use_renorm})"), &got, &expected);
            assert!(md < 1e-5 && cos > 0.999999);
        }

        for buf in [d_tmp, d_nw, d_rt, d_rst, d_out] {
            b.free_device(buf).unwrap();
        }
    }

    for buf in [d_pool, d_slot, d_biases] {
        b.free_device(buf).unwrap();
    }
    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_zero_sync_embed_and_sampler_parity() {
    let Some(b) = try_hip_rdna4() else { return; };
    assert!(b.supports_nemochonk_zero_sync_draft(), "HIP must support zero-sync draft kernels");
    let stream = b.create_stream(QueueKind::Compute).unwrap();

    // 1. Zero-copy Host-Pinned BF16 embedding gather
    let vocab = 1024usize;
    let hidden = 3072usize;
    let (emb_dev, emb_pin) = b.alloc_host_mapped(vocab * hidden * 2).unwrap();
    let mut emb_bf16 = vec![0u16; vocab * hidden];
    for v in 0..vocab {
        for d in 0..hidden {
            let f = (((v * 131 + d * 17) % 1009) as f32 - 504.0) * 0.005;
            emb_bf16[v * hidden + d] = (f.to_bits() >> 16) as u16;
        }
    }
    unsafe {
        let sl = b.pinned_as_mut_slice(emb_pin).unwrap();
        let src = as_bytes(&emb_bf16);
        sl[..src.len()].copy_from_slice(src);
    }
    let ids = [0u32, 7, 513, 1023];
    let d_ids = b.alloc_device(ids.len() * 4).unwrap();
    let d_out = b.alloc_device(ids.len() * hidden * 4).unwrap();
    upload(&b, d_ids, as_bytes(&ids), stream);
    b.nemochonk_embed_from_dev_id_bf16(d_out, emb_dev, d_ids, ids.len(), hidden, vocab, stream).unwrap();
    let got_emb = download_f32(&b, d_out, ids.len() * hidden, stream);
    for (r, &tok) in ids.iter().enumerate() {
        for d in 0..hidden {
            let expected = f32::from_bits((emb_bf16[tok as usize * hidden + d] as u32) << 16);
            assert_eq!(got_emb[r * hidden + d].to_bits(), expected.to_bits(), "embed mismatch r={r} d={d}");
        }
    }
    eprintln!("[hip-nc-test] embed_from_dev_id_bf16(rows=4, H=3072): bit-exact!");

    // 2. GPU filtered top-p / top-k / min-p sampler parity
    const CAP: usize = 256;
    let d_cnt = b.alloc_device(4).unwrap();
    let d_in_ids = b.alloc_device(CAP * 4).unwrap();
    let d_in_vals = b.alloc_device(CAP * 4).unwrap();
    let d_logits = b.alloc_device(vocab * 4).unwrap();
    let d_out_tok = b.alloc_device(4).unwrap();
    let d_out_q = b.alloc_device((1 + 2 * CAP) * 4).unwrap();

    let mut logits_h = vec![-10.0f32; vocab];
    logits_h[42] = 12.5;
    upload_f32(&b, d_logits, &logits_h, stream);

    let cases: &[(usize, f32, f32, usize, f32, f32)] = &[
        (37, 0.6, 0.95, 0, 0.05, 0.42),
        (120, 0.8, 0.90, 20, 0.0, 0.77),
        (25, 0.5, 1.0, 0, 0.01, 0.03),
        (12, 0.7, 0.95, 0, 1.0, 0.5),
        (0, 0.6, 0.95, 0, 0.05, 0.5),
    ];
    for &(cnt, temp, top_p, top_k, min_p, u_draw) in cases {
        let inv_t = 1.0 / temp;
        let mut h_ids = vec![0u32; CAP];
        let mut h_vals = vec![0.0f32; CAP];
        for i in 0..cnt {
            h_ids[i] = ((i * 29 + 11) % vocab) as u32;
            h_vals[i] = 8.0 + (((i * 73 + 5) % 41) as f32 - 20.0) * 0.15;
        }
        upload(&b, d_cnt, as_bytes(&[cnt as u32]), stream);
        upload(&b, d_in_ids, as_bytes(&h_ids), stream);
        upload_f32(&b, d_in_vals, &h_vals, stream);

        b.nemochonk_sample_filtered_topp_minp(
            d_out_tok, d_out_q, d_cnt, d_in_ids, d_in_vals, d_logits,
            vocab, CAP, inv_t, top_p, top_k, min_p, u_draw, stream,
        ).unwrap();
        let got_tok = download_u32(&b, d_out_tok, 1, stream)[0];
        let got_q = download_u32(&b, d_out_q, 1 + 2 * CAP, stream);
        let got_cnt = got_q[0] as usize;

        if cnt == 0 {
            assert_eq!(got_tok, 42);
            assert_eq!(got_cnt, 1);
            assert_eq!(got_q[1], 42);
            assert!((f32::from_bits(got_q[1 + CAP]) - 1.0).abs() < 1e-6);
            continue;
        }

        let mut pairs: Vec<(u32, f32)> = (0..cnt).map(|i| (h_ids[i], h_vals[i] * inv_t)).collect();
        let mut max_s = f32::NEG_INFINITY;
        let mut best_id = pairs[0].0;
        for &(id, v) in &pairs {
            if v > max_s || (v == max_s && id < best_id) { max_s = v; best_id = id; }
        }
        let ref_q: Vec<(u32, f32)> = if min_p >= 1.0 {
            vec![(best_id, 1.0)]
        } else {
            if min_p > 0.0 {
                let min_s = max_s + min_p.ln();
                pairs.retain(|&(id, v)| v >= min_s || id == best_id);
            }
            pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let k = if top_k > 0 && top_k < pairs.len() { top_k } else { pairs.len() };
            pairs.truncate(k);
            let mut sum = 0.0f32;
            for (_, v) in &mut pairs { *v = (*v - max_s).exp(); sum += *v; }
            let inv_sum = 1.0 / sum.max(1e-12);
            let mut cdf = 0.0f32;
            let mut cut = pairs.len();
            for (i, (_, p)) in pairs.iter_mut().enumerate() {
                *p *= inv_sum;
                cdf += *p;
                if top_p < 1.0 && cdf >= top_p { cut = i + 1; break; }
            }
            pairs.truncate(cut.max(1));
            let renorm: f32 = pairs.iter().map(|(_, p)| *p).sum();
            let inv_r = 1.0 / renorm.max(1e-12);
            for (_, p) in &mut pairs { *p *= inv_r; }
            pairs
        };
        let mut acc = 0.0f32;
        let mut ref_tok = ref_q.last().unwrap().0;
        for &(id, p) in &ref_q {
            acc += p;
            if acc >= u_draw { ref_tok = id; break; }
        }
        assert_eq!(got_cnt, ref_q.len());
        let mut max_p_diff = 0.0f32;
        for j in 0..got_cnt {
            assert_eq!(got_q[1 + j], ref_q[j].0);
            max_p_diff = max_p_diff.max((f32::from_bits(got_q[1 + CAP + j]) - ref_q[j].1).abs());
        }
        assert!(max_p_diff < 1e-5, "q prob diff {max_p_diff}");
        assert_eq!(got_tok, ref_tok);
        eprintln!("[hip-nc-test] sample_filtered(cnt={cnt:3}, min_p={min_p}): cut={got_cnt:3}, max_p_diff={max_p_diff:.2e}, tok={got_tok} (EXACT!)");
    }

    for buf in [d_ids, d_out, d_cnt, d_in_ids, d_in_vals, d_logits, d_out_tok, d_out_q, emb_dev] {
        b.free_device(buf).unwrap();
    }
    b.free_pinned(emb_pin).unwrap();
    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_lmhead_argmax_k3072_parity() {
    let Some(b) = try_hip_rdna4() else { return; };
    let stream = b.create_stream(QueueKind::Compute).unwrap();

    let vocab = 16_384usize;
    let k_cols = 3072usize;
    let x: Vec<f32> = (0..k_cols).map(|i| ((i * 23 % 97) as f32 - 48.0) * 0.015).collect();
    let mut w_fp8 = vec![0u8; vocab * k_cols];
    let mut scales = vec![0.0f32; vocab];
    for r in 0..vocab {
        scales[r] = 0.01 + ((r * 7 % 29) as f32) * 0.002;
        let base_v = if r == 11_111 { 1.5f32 } else { 0.0f32 };
        for c in 0..k_cols {
            let v = if base_v > 0.0 {
                if x[c] >= 0.0 { 1.5 } else { -1.5 }
            } else {
                (((r * 13 + c * 7) % 41) as f32 - 20.0) * 0.05
            };
            w_fp8[r * k_cols + c] = smalltide_io::quant::f32_to_fp8_e4m3fn(v);
        }
    }

    let d_x = b.alloc_device(k_cols * 4).unwrap();
    let d_w = b.alloc_device(vocab * k_cols).unwrap();
    let d_sc = b.alloc_device(vocab * 4).unwrap();
    let chunk_cols = 256usize;
    let n_chunks = vocab.div_ceil(chunk_cols);
    let d_part_val = b.alloc_device(n_chunks * 4).unwrap();
    let d_part_idx = b.alloc_device(n_chunks * 4).unwrap();
    let d_out_tok = b.alloc_device(4).unwrap();
    let d_out_val = b.alloc_device(4).unwrap();
    upload_f32(&b, d_x, &x, stream);
    upload(&b, d_w, &w_fp8, stream);
    upload_f32(&b, d_sc, &scales, stream);

    b.qwen4_lmhead_argmax(
        d_out_tok, d_out_val, d_part_val, d_part_idx, d_x, d_w, d_sc,
        1, vocab, k_cols, chunk_cols, stream,
    ).unwrap();
    b.sync_stream(stream).unwrap();
    let got = download_u32(&b, d_out_tok, 1, stream);
    assert_eq!(got[0], 11_111, "expected argmax=11111, got {}", got[0]);
    eprintln!("[hip-nc-test] qwen4_lmhead_argmax(vocab={vocab}, K=3072): argmax={} (EXACT!)", got[0]);

    for buf in [d_x, d_w, d_sc, d_part_val, d_part_idx, d_out_tok, d_out_val] {
        b.free_device(buf).unwrap();
    }
    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_lmhead_q4_cert_matches_fp8_exact() {
    let Some(b) = try_hip_rdna4() else { return; };
    if !b.supports_lmhead_q4_cert() {
        eprintln!("[hip-nc-test] Q4-cert FP8 kernels not loaded on this code object - skipped");
        return;
    }
    let stream = b.create_stream(QueueKind::Compute).unwrap();

    let vocab = 16_384usize;
    let k_cols = 1024usize;
    let max_rows = 9usize;
    let max_cand = 8_192usize;
    let mut x = vec![0.0f32; max_rows * k_cols];
    for r in 0..max_rows {
        for k in 0..k_cols {
            x[r * k_cols + k] = (((r * 131 + k * 17) % 101) as f32 - 50.0) * 0.02;
        }
    }
    let mut w_fp8 = vec![0u8; vocab * k_cols];
    let mut scales = vec![0.0f32; vocab];
    for v in 0..vocab {
        scales[v] = 0.01 + ((v * 7 % 29) as f32) * 0.002;
        for k in 0..k_cols {
            let val = (((v * 13 + k * 7) % 41) as f32 - 20.0) * 0.05;
            w_fp8[v * k_cols + k] = smalltide_io::quant::f32_to_fp8_e4m3fn(val);
        }
    }
    // Plant one strongly aligned winner per activation row.
    let winners: Vec<usize> = (0..max_rows).map(|r| 1000 + r * 977).collect();
    for r in 0..max_rows {
        let win = winners[r];
        for k in 0..k_cols {
            let val = if x[r * k_cols + k] >= 0.0 { 1.5 } else { -1.5 };
            w_fp8[win * k_cols + k] = smalltide_io::quant::f32_to_fp8_e4m3fn(val);
        }
        scales[win] = 0.05;
    }

    let d_x = b.alloc_device(x.len() * 4).unwrap();
    let d_w = b.alloc_device(w_fp8.len()).unwrap();
    let d_sc = b.alloc_device(vocab * 4).unwrap();
    let d_ref = b.alloc_device(max_rows * vocab * 4).unwrap();
    let d_got = b.alloc_device(max_rows * vocab * 4).unwrap();
    let d_q4_w = b.alloc_device(vocab * (k_cols / 2)).unwrap();
    let d_q4_meta = b.alloc_device(vocab * (k_cols / 64) * 4).unwrap();
    let d_q4_row_norms = b.alloc_device(vocab * 8).unwrap();
    let d_cand_ids = b.alloc_device(16 * max_cand * 4).unwrap();
    let d_cand_count = b.alloc_device(16 * 4).unwrap();
    let d_best_lb = b.alloc_device(256 + 16 * 64 * 16 + 16 * 8192 * 2).unwrap();
    let d_draft_ids = b.alloc_device(4).unwrap();
    upload_f32(&b, d_x, &x, stream);
    upload(&b, d_w, &w_fp8, stream);
    upload_f32(&b, d_sc, &scales, stream);

    b.lmhead_q4_cert_pack(d_q4_w, d_q4_meta, d_q4_row_norms, d_w, d_sc, vocab, k_cols, stream).unwrap();
    b.sync_stream(stream).unwrap();
    for &rows in &[1usize, 4, 9] {
        if rows == 1 {
            b.gemv_fp8(d_ref, d_x.slice(0, k_cols * 4), d_w, d_sc, vocab, k_cols, stream).unwrap();
        } else {
            b.gemm_fp8_rows_decode(d_ref, d_x, d_w, d_sc, rows, vocab, k_cols, stream).unwrap();
        }
        b.sync_stream(stream).unwrap();
        let h_ref = download_f32(&b, d_ref, rows * vocab, stream);

        for &margin in &[0.0f32, 1.0] {
            b.lmhead_q4_cert_rows(
                d_got, d_x, d_w, d_sc, d_q4_w, d_q4_meta, d_q4_row_norms,
                d_cand_ids, d_cand_count, d_best_lb, rows, vocab, k_cols, max_cand, margin, stream,
            ).unwrap();
            b.sync_stream(stream).unwrap();
            let h_got = download_f32(&b, d_got, rows * vocab, stream);
            let counts = download_u32(&b, d_cand_count, rows, stream);

            let mut max_err = 0.0f32;
            for r in 0..rows {
                let row_ref = &h_ref[r * vocab..(r + 1) * vocab];
                let row_got = &h_got[r * vocab..(r + 1) * vocab];
                let ref_id = row_ref.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
                let got_id = row_got.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
                assert_eq!(got_id, ref_id, "argmax mismatch r={r} rows={rows} margin={margin}");
                assert!(counts[r] > 0 && counts[r] as usize <= max_cand, "cand_count r={r}: {}", counts[r]);

                let z_max = row_ref[ref_id];
                let cutoff = z_max - margin;
                for v in 0..vocab {
                    if row_ref[v] >= cutoff {
                        let err = (row_got[v] - row_ref[v]).abs();
                        assert!(
                            row_got[v].is_finite() && err <= 2e-3,
                            "missing/mismatch r={r} v={v} rows={rows} margin={margin}: ref={} got={} err={err}",
                            row_ref[v], row_got[v]
                        );
                        max_err = max_err.max(err);
                    }
                    if row_got[v].is_finite() {
                        assert!(
                            row_ref[v] >= cutoff - 2.0,
                            "unexpected finite logit r={r} v={v}: ref={} got={} cutoff={cutoff}",
                            row_ref[v], row_got[v]
                        );
                    }
                }
            }
            eprintln!("[hip-nc-test] lmhead_q4_cert(rows={rows}, margin={margin}) argmax EXACT max_err={max_err:.2e} cands={counts:?}");
        }
    }

    b.lmhead_q4_draft_argmax(d_draft_ids, d_x.slice(0, k_cols * 4), d_q4_w, d_q4_meta, d_best_lb, 1, vocab, k_cols, stream).unwrap();
    b.sync_stream(stream).unwrap();
    let draft = download_u32(&b, d_draft_ids, 1, stream);
    assert_eq!(draft[0] as usize, winners[0], "draft argmax mismatch: got {} want {}", draft[0], winners[0]);

    for buf in [d_x, d_w, d_sc, d_ref, d_got, d_q4_w, d_q4_meta, d_q4_row_norms, d_cand_ids, d_cand_count, d_best_lb, d_draft_ids] {
        b.free_device(buf).unwrap();
    }
    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_wave6_sparse_fp8_w2_and_nt_wmma_parity() {
    let Some(b) = try_hip_rdna4() else { return; };
    assert!(b.supports_fp8_sparse_w2(), "HIP must support Wave 6 FP8 sparse W2");
    let stream = b.create_stream(QueueKind::Compute).unwrap();

    let h = 1024usize;
    let inter = 2048usize;
    let w1_fp8: Vec<u8> = (0..inter * h)
        .map(|i| {
            let n = i / h;
            let bias = if n % 7 == 0 { 0.08f32 } else { -0.10f32 };
            let v = ((((i * 17 + 7) % 101) as f32 - 50.0) * 0.01) + bias;
            smalltide_io::quant::f32_to_fp8_e4m3fn(v)
        })
        .collect();
    let s1_h: Vec<f32> = (0..inter).map(|n| 0.03 + ((n * 11 % 19) as f32) * 0.002).collect();
    let w2_nk: Vec<u8> = (0..h * inter)
        .map(|i| smalltide_io::quant::f32_to_fp8_e4m3fn((((i * 23 + 3) % 97) as f32 - 48.0) * 0.05))
        .collect();
    let mut w2_kn = vec![0u8; inter * h];
    for n in 0..h {
        for k in 0..inter {
            w2_kn[k * h + n] = w2_nk[n * inter + k];
        }
    }
    let s2_h: Vec<f32> = (0..h).map(|n| 0.02 + ((n * 7 % 17) as f32) * 0.003).collect();

    let d_w1 = b.alloc_device(w1_fp8.len()).unwrap();
    let d_s1 = b.alloc_device(s1_h.len() * 4).unwrap();
    let d_w2_nk = b.alloc_device(w2_nk.len()).unwrap();
    let d_w2_kn = b.alloc_device(w2_kn.len()).unwrap();
    let d_s2 = b.alloc_device(s2_h.len() * 4).unwrap();
    let d_nz0 = b.alloc_device((1 + inter) * 4).unwrap();
    let d_nz1 = b.alloc_device((1 + inter) * 4).unwrap();
    upload(&b, d_w1, &w1_fp8, stream);
    upload_f32(&b, d_s1, &s1_h, stream);
    upload(&b, d_w2_nk, &w2_nk, stream);
    upload(&b, d_w2_kn, &w2_kn, stream);
    upload_f32(&b, d_s2, &s2_h, stream);
    b.zero_f32(d_nz0, 1, stream).unwrap();
    b.zero_f32(d_nz1, 1, stream).unwrap();

    // 1. Decode/verify parity: rows = 1, 4, 8, 4 (exercises r1, r4, r8 + ping-pong nz_meta reset!)
    for (step_idx, &rows) in [1usize, 4, 8, 4].iter().enumerate() {
        let x_h: Vec<f32> = (0..rows * h)
            .map(|i| 0.25 + (((i * 29 + step_idx * 13) % 89) as f32 - 44.0) * 0.01)
            .collect();
        let d_x = b.alloc_device(x_h.len() * 4).unwrap();
        let d_mid_ref = b.alloc_device(rows * inter * 4).unwrap();
        let d_mid_sp = b.alloc_device(rows * inter * 4).unwrap();
        let d_y_ref = b.alloc_device(rows * h * 4).unwrap();
        let d_y_sp = b.alloc_device(rows * h * 4).unwrap();
        upload_f32(&b, d_x, &x_h, stream);

        if rows == 1 {
            b.gemv_fp8(d_mid_ref, d_x, d_w1, d_s1, inter, h, stream).unwrap();
            b.nemochonk_clamped_relu2(d_mid_ref, d_mid_ref, inter, 16.0, stream).unwrap();
            b.gemv_fp8(d_y_ref, d_mid_ref, d_w2_nk, d_s2, h, inter, stream).unwrap();
        } else {
            b.gemm_fp8_rows_decode(d_mid_ref, d_x, d_w1, d_s1, rows, inter, h, stream).unwrap();
            b.nemochonk_clamped_relu2(d_mid_ref, d_mid_ref, rows * inter, 16.0, stream).unwrap();
            b.gemm_fp8_rows_decode(d_y_ref, d_mid_ref, d_w2_nk, d_s2, rows, h, inter, stream).unwrap();
        }

        let (cur_nz, nxt_nz) = if step_idx % 2 == 0 { (d_nz0, d_nz1) } else { (d_nz1, d_nz0) };
        b.gemm_fp8_rows_decode_relu2_idx(
            d_mid_sp, d_x, d_w1, d_s1, cur_nz, Some(nxt_nz), Some(d_y_sp), h, rows, inter, h, 16.0, stream,
        ).unwrap();
        b.gemm_fp8_w2_sparse(d_y_sp, d_mid_sp, d_w2_kn, d_s2, cur_nz, rows, h, inter, stream).unwrap();
        b.sync_stream(stream).unwrap();

        let nnz = download_u32(&b, cur_nz, 1, stream)[0] as usize;
        assert!(nnz > 0 && nnz < inter, "expected nontrivial sparsity, got nnz={nnz}");
        let got = download_f32(&b, d_y_sp, rows * h, stream);
        let exp = download_f32(&b, d_y_ref, rows * h, stream);
        let (md, cos) = metrics(&format!("wave6_sparse_w2(r={rows},nnz={nnz}/{inter})"), &got, &exp);
        assert!(cos > 0.9999 && md < 0.15, "sparse w2 mismatch r={rows}: md={md} cos={cos}");
        for buf in [d_x, d_mid_ref, d_mid_sp, d_y_ref, d_y_sp] {
            b.free_device(buf).unwrap();
        }
    }

    // 2. Prefill NT WMMA parity: gemm_fp8_nt_rows vs gemm_fp8_rows at rows=130
    {
        let pr = 130usize;
        let px_h: Vec<f32> = (0..pr * inter)
            .map(|i| (((i * 31 + 5) % 97) as f32 - 48.0) * 0.03)
            .collect();
        let d_px = b.alloc_device(px_h.len() * 4).unwrap();
        let d_py_ref = b.alloc_device(pr * h * 4).unwrap();
        let d_py_nt = b.alloc_device(pr * h * 4).unwrap();
        upload_f32(&b, d_px, &px_h, stream);
        b.gemm_fp8_rows(d_py_ref, d_px, d_w2_nk, d_s2, pr, h, inter, stream).unwrap();
        b.gemm_fp8_nt_rows(d_py_nt, d_px, d_w2_kn, d_s2, pr, h, inter, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let got = download_f32(&b, d_py_nt, pr * h, stream);
        let exp = download_f32(&b, d_py_ref, pr * h, stream);
        let (md, cos) = metrics("wave6_fp8_nt_wmma(130x1024x2048)", &got, &exp);
        assert!(md < 1e-2 && cos > 0.99999, "fp8_nt mismatch: md={md} cos={cos}");
        for buf in [d_px, d_py_ref, d_py_nt] {
            b.free_device(buf).unwrap();
        }
    }

    for buf in [d_w1, d_s1, d_w2_nk, d_w2_kn, d_s2, d_nz0, d_nz1] {
        b.free_device(buf).unwrap();
    }
    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_prefill_moe_p32_wmma_parity() {
    let Some(b) = try_hip_rdna4() else { return; };
    let stream = b.create_stream(QueueKind::Compute).unwrap();

    // Test rows=130 (hits p32 WMMA path!) on neuron-major (`v1`) MXFP4 slabs where several
    // experts receive > 16 pairs (testing both c0 and c1 tiles of p32 W1 & p32 W2!).
    let rows = 130usize;
    let num_exp = 512usize;
    let top_k = 10usize;
    let latent = 256usize;
    let inter = 256usize;
    let n_slots = 8usize;

    let w1_w_bytes = inter * (latent / 2);
    let w1_s_bytes = inter * (latent / 32);
    let w2_w_bytes = inter * (latent / 2);
    let w2_s_bytes = (inter / 32) * latent;
    let w1_w_off = 64usize;
    let w1_s_off = align_up(w1_w_off + w1_w_bytes, 64);
    let w2_w_off = align_up(w1_s_off + w1_s_bytes, 64);
    let w2_s_off = align_up(w2_w_off + w2_w_bytes, 64);
    let slab_bytes = align_up(w2_s_off + w2_s_bytes, 4096);

    let mut pool = vec![0u8; n_slots * slab_bytes];
    for s in 0..n_slots {
        let base = s * slab_bytes;
        let mut hdr = ExpertSlabHeader {
            w13_outer_scale: 1.0,
            w2_outer_scale: 1.0,
            w13_weight_offset: w1_w_off as u32,
            w13_scale_offset: w1_s_off as u32,
            w2_weight_offset: w2_w_off as u32,
            w2_scale_offset: w2_s_off as u32,
            dtype_tag: 4,
            _reserved: [0; 9],
        };
        hdr._reserved[0] = 1;
        pool[base..base + 64].copy_from_slice(as_bytes(&[hdr]));
        for n in 0..inter {
            let pos = (n + s) % 3 == 0;
            for j in 0..(latent / 2) {
                let lo = (((s * 17 + n * 7 + j * 11) % 5) as u8) | if pos { 0 } else { 8 };
                let hi = (((s * 13 + n * 5 + j * 19) % 5) as u8) | if pos { 0 } else { 8 };
                pool[base + w1_w_off + n * (latent / 2) + j] = lo | (hi << 4);
            }
            for g in 0..(latent / 32) {
                pool[base + w1_s_off + n * (latent / 32) + g] = 122 + ((n + g) % 3) as u8;
            }
        }
        for i in 0..w2_w_bytes {
            let lo = ((s * 29 + i * 17) % 15) as u8;
            let hi = ((s * 13 + i * 23) % 15) as u8;
            pool[base + w2_w_off + i] = lo | (hi << 4);
        }
        for i in 0..w2_s_bytes {
            pool[base + w2_s_off + i] = 122 + (i % 3) as u8;
        }
    }

    // Route heavily into experts 0..24 so multiple experts get 20-32+ pairs (exercises both p1 and >32 splits!)
    let mut route_u32 = vec![0u32; rows * 2 * top_k];
    for r in 0..rows {
        for k in 0..top_k {
            let e = ((r * 3 + k * 7) % 24) as u32;
            route_u32[r * 2 * top_k + k] = e;
            route_u32[r * 2 * top_k + top_k + k] = (0.316f32).to_bits();
        }
    }
    let slot_table: Vec<u32> = (0..num_exp).map(|e| (e % n_slots) as u32).collect();
    let zin: Vec<f32> = (0..rows * latent)
        .map(|i| 0.2 + (((i * 23 % 71) as f32 - 35.0) * 0.008))
        .collect();

    let d_pool = b.alloc_device(pool.len()).unwrap();
    let d_slot = b.alloc_device(num_exp * 4).unwrap();
    let d_rt = b.alloc_device(route_u32.len() * 4).unwrap();
    let d_zin = b.alloc_device(zin.len() * 4).unwrap();
    let d_x16 = b.alloc_device(rows * latent * 2).unwrap();
    let d_mid = b.alloc_device(rows * top_k * inter * 2).unwrap();
    let d_tmp = b.alloc_device(rows * top_k * latent * 4).unwrap();
    let d_desc = b.alloc_device(rows * top_k * 20 + 65536).unwrap();
    upload(&b, d_pool, &pool, stream);
    upload(&b, d_slot, as_bytes(&slot_table), stream);
    upload(&b, d_rt, as_bytes(&route_u32), stream);
    upload_f32(&b, d_zin, &zin, stream);

    let mp = MoeDispatchParams {
        batch_size: rows,
        hidden_size: latent,
        intermediate_size: inter,
        top_k,
        weight_dtype: DType::MXFP4,
        expert_stride_bytes: slab_bytes,
    };
    b.nemochonk_moe_mxfp4_grouped(d_mid, d_tmp, d_zin, d_x16, d_rt, d_slot, d_pool, d_desc, rows, mp, stream).unwrap();
    b.sync_stream(stream).unwrap();
    let got_tmp = download_f32(&b, d_tmp, rows * top_k * latent, stream);

    // Verify 4 sample pairs spanning different rows & experts against exact CPU FP32 reference!
    for &(r, k) in &[(0usize, 0usize), (17, 4), (77, 8), (129, 9)] {
        let q = r * top_k + k;
        let exp = route_u32[r * 2 * top_k + k] as usize;
        let base = slot_table[exp] as usize * slab_bytes;
        let xr = &zin[r * latent..(r + 1) * latent];
        let mut mid_cpu = vec![0.0f32; inter];
        for n in 0..inter {
            let mut acc = 0.0f64;
            for g in 0..(latent / 32) {
                let sc = decode_ue8m0(pool[base + w1_s_off + n * (latent / 32) + g]) as f64;
                let mut dot = 0.0f64;
                for j in 0..16 {
                    let byte = pool[base + w1_w_off + n * (latent / 2) + g * 16 + j];
                    dot += decode_e2m1(byte & 0xF) as f64 * xr[g * 32 + j * 2] as f64;
                    dot += decode_e2m1(byte >> 4) as f64 * xr[g * 32 + j * 2 + 1] as f64;
                }
                acc += dot * sc;
            }
            let v = acc as f32;
            mid_cpu[n] = if v <= 0.0 { 0.0 } else { let c = 16.0 * (v / 16.0).tanh(); c * c };
        }
        let mut out_cpu = vec![0.0f32; latent];
        for kk in 0..inter {
            let m = mid_cpu[kk] as f64;
            if m == 0.0 { continue; }
            let g = kk / 32;
            for c2 in 0..(latent / 2) {
                let byte = pool[base + w2_w_off + kk * (latent / 2) + c2];
                let s0 = decode_ue8m0(pool[base + w2_s_off + g * latent + c2 * 2]) as f64;
                let s1 = decode_ue8m0(pool[base + w2_s_off + g * latent + c2 * 2 + 1]) as f64;
                out_cpu[c2 * 2] += (m * decode_e2m1(byte & 0xF) as f64 * s0) as f32;
                out_cpu[c2 * 2 + 1] += (m * decode_e2m1(byte >> 4) as f64 * s1) as f32;
            }
        }
        let (md, cos) = metrics(
            &format!("prefill_moe_p32(r={r},k={k},e={exp})"),
            &got_tmp[q * latent..(q + 1) * latent],
            &out_cpu,
        );
        assert!(cos > 0.9995 && md < 0.05, "p32 moe mismatch r={r} k={k}: md={md} cos={cos}");
    }

    for buf in [d_pool, d_slot, d_rt, d_zin, d_x16, d_mid, d_tmp, d_desc] {
        b.free_device(buf).unwrap();
    }
    b.destroy_stream(stream).unwrap();
}

/// Meilenstein 2 / B2a (measurement kept, experiment rolled back): bandwidth of the
/// scalar FP8 decode GEMV at production shapes. The no-cvt isolation variant measured
/// a 0% conversion share (2026-12-29: 342 GB/s with and without cvt at 12288x3072),
/// i.e. the packed hardware cvt is fully overlapped - the kernel is load-bound.
/// This bench therefore only records the achieved weight bandwidth as a regression
/// guard for future GEMV work.
#[test]
fn nemochonk_gemv_fp8_bandwidth_bench() {
    let Some(b) = try_hip_rdna4() else { return; };
    let stream = b.create_stream(QueueKind::Compute).unwrap();
    let k_cols = 3072usize;
    let x: Vec<f32> = (0..k_cols).map(|i| (((i * 23) % 97) as f32 - 48.0) * 0.015).collect();
    let d_x = b.alloc_device(k_cols * 4).unwrap();
    upload_f32(&b, d_x, &x, stream);

    for &n_rows in &[12_288usize, 4096] {
        let mut w_fp8 = vec![0u8; n_rows * k_cols];
        for i in 0..w_fp8.len() {
            let v = (((i * 7) % 41) as f32 - 20.0) * 0.05;
            w_fp8[i] = smalltide_io::quant::f32_to_fp8_e4m3fn(v);
        }
        let scales: Vec<f32> = (0..n_rows).map(|r| 0.01 + ((r * 7 % 29) as f32) * 0.002).collect();
        let d_w = b.alloc_device(w_fp8.len()).unwrap();
        let d_sc = b.alloc_device(n_rows * 4).unwrap();
        let d_y = b.alloc_device(n_rows * 4).unwrap();
        upload(&b, d_w, &w_fp8, stream);
        upload_f32(&b, d_sc, &scales, stream);

        b.gemv_fp8(d_y, d_x, d_w, d_sc, n_rows, k_cols, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let y = download_f32(&b, d_y, n_rows, stream);
        assert!(y.iter().all(|v| v.is_finite()), "gemv_fp8 output not finite");

        let iters = 20u32;
        for _ in 0..5 {
            b.gemv_fp8(d_y, d_x, d_w, d_sc, n_rows, k_cols, stream).unwrap();
        }
        b.sync_stream(stream).unwrap();
        let mut best = f32::INFINITY;
        for _round in 0..3 {
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                b.gemv_fp8(d_y, d_x, d_w, d_sc, n_rows, k_cols, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let ms = (t0.elapsed().as_secs_f64() * 1e3 / iters as f64) as f32;
            best = best.min(ms);
        }
        let gbs = (n_rows * k_cols) as f64 / (best as f64 * 1e-3) / 1e9;
        eprintln!("[hip-nc-bench] gemv_fp8 N={n_rows} K={k_cols}: {best:.3} ms/call ({gbs:.1} GB/s weight bandwidth)");

        for buf in [d_w, d_sc, d_y] {
            b.free_device(buf).unwrap();
        }
    }
    b.free_device(d_x).unwrap();
    b.destroy_stream(stream).unwrap();
}

/// Meilenstein 4 / A2: register-tiled F32 rows GEMM must match the scalar kernel's
/// per-element arithmetic (same K order) - verified against a CPU f64 reference at
/// edge shapes (rows/n not multiples of the tile).
#[test]
fn nemochonk_gemm_f32_tiled_parity() {
    let Some(b) = try_hip_rdna4() else { return; };
    let stream = b.create_stream(QueueKind::Compute).unwrap();
    for &(rows, n_rows, k_cols) in &[(37usize, 130usize, 1024usize), (16, 512, 3072), (512, 24, 3072)] {
        let x: Vec<f32> = (0..rows * k_cols).map(|i| (((i * 17) % 89) as f32 - 44.0) * 0.02).collect();
        let w: Vec<f32> = (0..n_rows * k_cols).map(|i| (((i * 11) % 73) as f32 - 36.0) * 0.01).collect();
        let mut exp = vec![0.0f32; rows * n_rows];
        for m in 0..rows {
            for n in 0..n_rows {
                let mut acc = 0.0f64;
                for k in 0..k_cols {
                    acc += x[m * k_cols + k] as f64 * w[n * k_cols + k] as f64;
                }
                exp[m * n_rows + n] = acc as f32;
            }
        }
        let d_x = b.alloc_device(x.len() * 4).unwrap();
        let d_w = b.alloc_device(w.len() * 4).unwrap();
        let d_y = b.alloc_device(rows * n_rows * 4).unwrap();
        upload_f32(&b, d_x, &x, stream);
        upload_f32(&b, d_w, &w, stream);
        b.gemm_f32_rows(d_y, d_x, d_w, rows, n_rows, k_cols, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let got = download_f32(&b, d_y, rows * n_rows, stream);
        let (md, cos) = metrics(&format!("gemm_f32_tiled({rows}x{n_rows}x{k_cols})"), &got, &exp);
        assert!(md < 2e-3 && cos > 0.99999, "gemm_f32 tiled mismatch: md={md} cos={cos}");
        for buf in [d_x, d_w, d_y] {
            b.free_device(buf).unwrap();
        }
    }
    b.destroy_stream(stream).unwrap();
}
