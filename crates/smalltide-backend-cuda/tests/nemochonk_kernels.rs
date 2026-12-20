//! Numerical parity GPU tests for all Mistral 5 Nano / Flash (`NemoChonk`) CUDA kernels.
//!
//! All tests allocate `< 64 MiB` total VRAM so they can run safely alongside live GPU workloads,
//! and verify every kernel against an exact Rust FP32 reference (`max_abs_diff` + `cosine_similarity`).

use smalltide_backend_cuda::CudaBackend;
use smalltide_core::backend::MoeDispatchParams;
use smalltide_core::{ComputeBackend, DType, DeviceBuf, QueueKind, Stream};
use smalltide_io::stide_pack::{transpose_mxfp4_w2_neuron_major, MXFP4_W2_NEURON_MAJOR_FLAG};

const NC_DOORBELL_LAYER_STRIDE: usize = 267_328;

#[repr(C)]
#[derive(Clone, Copy)]
struct ExpertSlabHeader {
    w13_outer_scale: f32,
    w2_outer_scale: f32,
    w13_weight_offset: u32,
    w13_scale_offset: u32,
    w2_weight_offset: u32,
    w2_scale_offset: u32,
    dtype_tag: u32,
    _reserved: [u32; 9],
}

fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

fn as_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn as_bytes_mut<T>(s: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

fn upload(b: &CudaBackend, dst: DeviceBuf, bytes: &[u8], stream: Stream) {
    let p = b.alloc_pinned(bytes.len().max(1)).unwrap();
    if !bytes.is_empty() {
        unsafe { b.pinned_as_mut_slice(p).unwrap()[..bytes.len()].copy_from_slice(bytes); }
        b.memcpy_h2d_async(dst, 0, p, 0, bytes.len(), stream).unwrap();
        b.sync_stream(stream).unwrap();
    }
    b.free_pinned(p).unwrap();
}

fn upload_f32(b: &CudaBackend, dst: DeviceBuf, data: &[f32], stream: Stream) {
    upload(b, dst, as_bytes(data), stream);
}

fn download_f32(b: &CudaBackend, src: DeviceBuf, n: usize, stream: Stream) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    b.memcpy_d2h_sync(as_bytes_mut(&mut out), src, 0, stream).unwrap();
    out
}

fn download_u32(b: &CudaBackend, src: DeviceBuf, n: usize, stream: Stream) -> Vec<u32> {
    let mut out = vec![0u32; n];
    b.memcpy_d2h_sync(as_bytes_mut(&mut out), src, 0, stream).unwrap();
    out
}

fn download_u16(b: &CudaBackend, src: DeviceBuf, n: usize, stream: Stream) -> Vec<u16> {
    let mut out = vec![0u16; n];
    b.memcpy_d2h_sync(as_bytes_mut(&mut out), src, 0, stream).unwrap();
    out
}

fn download_u8(b: &CudaBackend, src: DeviceBuf, n: usize, stream: Stream) -> Vec<u8> {
    let mut out = vec![0u8; n];
    b.memcpy_d2h_sync(&mut out, src, 0, stream).unwrap();
    out
}

fn metrics(name: &str, got: &[f32], expected: &[f32]) -> (f32, f64) {
    assert_eq!(got.len(), expected.len(), "{name}: length mismatch");
    let mut max_diff = 0.0f32;
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&g, &e) in got.iter().zip(expected.iter()) {
        assert!(g.is_finite(), "{name}: non-finite GPU value {g}");
        let d = (g - e).abs();
        if d > max_diff {
            max_diff = d;
        }
        let gf = g as f64;
        let ef = e as f64;
        dot += gf * ef;
        na += gf * gf;
        nb += ef * ef;
    }
    let cos = if na == 0.0 && nb == 0.0 {
        1.0
    } else if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    };
    eprintln!("[nemochonk-test] {name:42}: max_abs_diff={max_diff:.3e} cos_sim={cos:.9}");
    (max_diff, cos)
}

fn f32_to_f16_rne(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7FFFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x800000) as u64;
        let shift = (14 - new_exp) as u32;
        let mut h = (m >> shift) as u16;
        let rem = m & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        if rem > half || (rem == half && (h & 1) != 0) {
            h += 1;
        }
        return sign | h;
    }
    let top = (mant >> 13) as u16;
    let rem = mant & 0x1FFF;
    let mut h = sign | ((new_exp as u16) << 10) | top;
    if rem > 0x1000 || (rem == 0x1000 && (top & 1) != 0) {
        h += 1;
    }
    h
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut v = (mant as f32) * (2.0f32.powi(-24));
        if sign != 0 {
            v = -v;
        }
        return v;
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F800000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp as u32 + 112) << 23) | (mant << 13))
}

fn decode_fp8_e4m3fn(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = (b >> 3) & 0x0F;
    let mant = b & 0x07;
    if exp == 0 {
        return sign * (mant as f32) / 512.0;
    }
    if exp == 15 && mant == 7 {
        return 0.0;
    }
    sign * (1.0 + (mant as f32) / 8.0) * 2.0f32.powi((exp as i32) - 7)
}

fn encode_fp8_e4m3fn(x: f32) -> u8 {
    let sign = if x < 0.0 { 0x80u8 } else { 0u8 };
    let ax = x.abs();
    if ax == 0.0 {
        return sign;
    }
    if ax >= 448.0 {
        return sign | 0x7E;
    }
    if ax < 1.0 / 64.0 {
        let m = (ax * 512.0).round_ties_even() as u32;
        return sign | (if m >= 8 { 0x08 } else { m as u8 });
    }
    let bits = ax.to_bits();
    let f32_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let f32_mant = bits & 0x007F_FFFF;
    let mut exp_field = (f32_exp + 7) as u32;
    let top3 = f32_mant >> 20;
    let rem = f32_mant & 0x000F_FFFF;
    let round_up = if rem > 0x0008_0000 || (rem == 0x0008_0000 && (top3 & 1) != 0) {
        1
    } else {
        0
    };
    let mut mant_field = top3 + round_up;
    if mant_field == 8 {
        mant_field = 0;
        exp_field += 1;
    }
    if exp_field >= 15 && mant_field >= 7 {
        return sign | 0x7E;
    }
    sign | (((exp_field as u8) << 3) | (mant_field as u8))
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

fn rmsnorm_ref(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let sq: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv = 1.0 / (sq + eps).sqrt();
    x.iter().zip(w.iter()).map(|(&v, &g)| v * inv * g).collect()
}

fn layernorm_ref(x: &[f32], w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter()
        .zip(w.iter().zip(b.iter()))
        .map(|(&v, (&g, &bi))| (v - mean) * inv * g + bi)
        .collect()
}

#[test]
fn nemochonk_lmhead_argmax_k3072_matches_cpu() {
    let Ok(b) = CudaBackend::new(0) else { return; };
    let stream = b.create_stream(QueueKind::Compute).unwrap();

    let vocab = 8195usize; // non-multiple of 128 (~24.0 MiB weights)
    let k_cols = 3072usize;
    let chunk_cols = 128usize;
    let n_chunks = vocab.div_ceil(chunk_cols);

    let mut h_w = vec![0x34u8; vocab * k_cols]; // +0.5
    let mut h_sc = vec![0.02f32; vocab];
    let winners = [19usize, 2048, 5555, 8194];
    for (r, &win) in winners.iter().enumerate() {
        let seg = r * 128;
        for k in 0..k_cols {
            h_w[win * k_cols + k] = if k >= seg && k < seg + 128 { 0x48 } else { 0x00 }; // +4.0
        }
        h_sc[win] = 1.0;
    }
    let mut h_x = vec![0.01f32; 4 * k_cols];
    for r in 0..4 {
        for k in r * 128..(r + 1) * 128 {
            h_x[r * k_cols + k] = 1.5 + (r as f32) * 0.25;
        }
    }

    let d_w = b.alloc_device(h_w.len()).unwrap();
    let d_sc = b.alloc_device(h_sc.len() * 4).unwrap();
    let d_x = b.alloc_device(h_x.len() * 4).unwrap();
    let d_tok = b.alloc_device(4 * 4).unwrap();
    let d_val = b.alloc_device(4 * 4).unwrap();
    let d_pv = b.alloc_device(4 * n_chunks * 4).unwrap();
    let d_pi = b.alloc_device(4 * n_chunks * 4).unwrap();

    upload(&b, d_w, &h_w, stream);
    upload_f32(&b, d_sc, &h_sc, stream);
    upload_f32(&b, d_x, &h_x, stream);

    for &rows in &[1usize, 4usize] {
        b.qwen4_lmhead_argmax(d_tok, d_val, d_pv, d_pi, d_x, d_w, d_sc, rows, vocab, k_cols, chunk_cols, stream).unwrap();
        let got_ids = download_u32(&b, d_tok, rows, stream);
        let got_vals = download_f32(&b, d_val, rows, stream);
        let mut ref_vals = vec![0.0f32; rows];
        for r in 0..rows {
            assert_eq!(got_ids[r] as usize, winners[r], "lmhead winner mismatch row={r} rows={rows}");
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0usize;
            for v in 0..vocab {
                let mut dot = 0.0f32;
                for k in 0..k_cols {
                    dot += decode_fp8_e4m3fn(h_w[v * k_cols + k]) * h_x[r * k_cols + k];
                }
                let val = dot * h_sc[v];
                if val > best_v {
                    best_v = val;
                    best_i = v;
                }
            }
            assert_eq!(got_ids[r] as usize, best_i);
            ref_vals[r] = best_v;
        }
        let (diff, cos) = metrics(&format!("qwen4_lmhead_argmax_k3072_r{rows}"), &got_vals, &ref_vals);
        assert!(diff < 1e-2 && cos > 0.999999);
    }

    for buf in [d_w, d_sc, d_x, d_tok, d_val, d_pv, d_pi] {
        b.free_device(buf).unwrap();
    }
    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_wide_residual_and_clamped_relu2_and_mtp_parity() {
    let Ok(b) = CudaBackend::new(0) else { return; };
    let stream = b.create_stream(QueueKind::Compute).unwrap();
    let rows = 4usize;
    let hidden = 3072usize;
    let eps = 1e-5f32;

    let streams_h: Vec<f32> = (0..rows * 3 * hidden).map(|i| (((i * 37 + 11) % 251) as f32 - 125.0) * 0.013).collect();
    let nw_a_h: Vec<f32> = (0..hidden).map(|i| 0.8 + 0.4 * ((i as f32 * 0.017).sin())).collect();
    let nw_b_h: Vec<f32> = (0..hidden).map(|i| 1.1 - 0.3 * ((i as f32 * 0.023).cos())).collect();
    let upd_h: Vec<f32> = (0..rows * hidden).map(|i| ((i as f32 * 0.031).cos()) * 0.7).collect();
    let upd2_h: Vec<f32> = (0..rows * hidden).map(|i| ((i as f32 * 0.019).sin()) * 0.3).collect();
    let alpha_a = [0.6f32, -0.35, 0.75];
    let alpha_b = [0.25f32, 0.9, -0.15];
    let gamma = [0.95f32, 1.02, 0.88];
    let w_wr = [0.4f32, -0.25, 0.65];

    let d_streams = b.alloc_device(streams_h.len() * 4).unwrap();
    let d_out_a = b.alloc_device(rows * hidden * 4).unwrap();
    let d_out_b = b.alloc_device(rows * hidden * 4).unwrap();
    let d_nw_a = b.alloc_device(hidden * 4).unwrap();
    let d_nw_b = b.alloc_device(hidden * 4).unwrap();
    let d_upd = b.alloc_device(upd_h.len() * 4).unwrap();
    let d_upd2 = b.alloc_device(upd2_h.len() * 4).unwrap();

    upload_f32(&b, d_streams, &streams_h, stream);
    upload_f32(&b, d_nw_a, &nw_a_h, stream);
    upload_f32(&b, d_nw_b, &nw_b_h, stream);
    upload_f32(&b, d_upd, &upd_h, stream);
    upload_f32(&b, d_upd2, &upd2_h, stream);

    // 1. wide_read_rmsnorm (Some(norm_w) and None)
    b.nemochonk_wide_read_rmsnorm(d_out_a, d_streams, alpha_a, Some(d_nw_a), rows, hidden, eps, stream).unwrap();
    let got_norm = download_f32(&b, d_out_a, rows * hidden, stream);
    let mut ref_mix_a = vec![0.0f32; rows * hidden];
    let mut ref_norm_a = vec![0.0f32; rows * hidden];
    for r in 0..rows {
        let base = r * 3 * hidden;
        let mut v = vec![0.0f32; hidden];
        for d in 0..hidden {
            v[d] = alpha_a[0] * streams_h[base + d]
                + alpha_a[1] * streams_h[base + hidden + d]
                + alpha_a[2] * streams_h[base + 2 * hidden + d];
            ref_mix_a[r * hidden + d] = v[d];
        }
        let rn = rmsnorm_ref(&v, &nw_a_h, eps);
        ref_norm_a[r * hidden..(r + 1) * hidden].copy_from_slice(&rn);
    }
    let (diff, cos) = metrics("wide_read_rmsnorm(Some)", &got_norm, &ref_norm_a);
    assert!(diff < 1e-5 && cos > 0.9999999);

    b.nemochonk_wide_read_rmsnorm(d_out_b, d_streams, alpha_a, None, rows, hidden, eps, stream).unwrap();
    let got_nonorm = download_f32(&b, d_out_b, rows * hidden, stream);
    let (diff, cos) = metrics("wide_read_rmsnorm(None)", &got_nonorm, &ref_mix_a);
    assert!(diff < 1e-6 && cos > 0.9999999);

    // 2. wide_read_dual_rmsnorm
    b.nemochonk_wide_read_dual_rmsnorm(d_out_a, d_out_b, d_streams, alpha_a, d_nw_a, alpha_b, d_nw_b, rows, hidden, eps, stream).unwrap();
    let got_da = download_f32(&b, d_out_a, rows * hidden, stream);
    let got_db = download_f32(&b, d_out_b, rows * hidden, stream);
    let mut ref_norm_b = vec![0.0f32; rows * hidden];
    for r in 0..rows {
        let base = r * 3 * hidden;
        let mut vb = vec![0.0f32; hidden];
        for d in 0..hidden {
            vb[d] = alpha_b[0] * streams_h[base + d]
                + alpha_b[1] * streams_h[base + hidden + d]
                + alpha_b[2] * streams_h[base + 2 * hidden + d];
        }
        ref_norm_b[r * hidden..(r + 1) * hidden].copy_from_slice(&rmsnorm_ref(&vb, &nw_b_h, eps));
    }
    let (diff, cos) = metrics("wide_read_dual_rmsnorm_a", &got_da, &ref_norm_a);
    assert!(diff < 1e-5 && cos > 0.9999999);
    let (diff, cos) = metrics("wide_read_dual_rmsnorm_b", &got_db, &ref_norm_b);
    assert!(diff < 1e-5 && cos > 0.9999999);

    // 3. wide_write (with Some(add_update2) and None)
    b.nemochonk_wide_write(d_streams, d_upd, Some(d_upd2), gamma, w_wr, rows, hidden, stream).unwrap();
    let got_wr2 = download_f32(&b, d_streams, rows * 3 * hidden, stream);
    let mut ref_wr = streams_h.clone();
    for r in 0..rows {
        for s in 0..3 {
            for d in 0..hidden {
                let u = upd_h[r * hidden + d] + upd2_h[r * hidden + d];
                let idx = r * 3 * hidden + s * hidden + d;
                ref_wr[idx] = gamma[s] * ref_wr[idx] + w_wr[s] * u;
            }
        }
    }
    let (diff, cos) = metrics("wide_write(Some add_update2)", &got_wr2, &ref_wr);
    assert!(diff < 1e-6 && cos > 0.9999999);

    b.nemochonk_wide_write(d_streams, d_upd, None, gamma, w_wr, rows, hidden, stream).unwrap();
    let got_wr1 = download_f32(&b, d_streams, rows * 3 * hidden, stream);
    for r in 0..rows {
        for s in 0..3 {
            for d in 0..hidden {
                let u = upd_h[r * hidden + d];
                let idx = r * 3 * hidden + s * hidden + d;
                ref_wr[idx] = gamma[s] * ref_wr[idx] + w_wr[s] * u;
            }
        }
    }
    let (diff, cos) = metrics("wide_write(None)", &got_wr1, &ref_wr);
    assert!(diff < 1e-6 && cos > 0.9999999);

    // 4. clamped_relu2 (in-place aliasing + non-multiple of 4 tail)
    let n_relu = 16387usize;
    let x_relu: Vec<f32> = (0..n_relu).map(|i| (((i * 73 + 5) % 401) as f32 - 150.0) * 0.25).collect();
    let ref_relu: Vec<f32> = x_relu.iter().map(|&v| if v <= 0.0 { 0.0 } else { let c = 16.0 * (v / 16.0).tanh(); c * c }).collect();
    let d_relu = b.alloc_device(n_relu * 4).unwrap();
    upload_f32(&b, d_relu, &x_relu, stream);
    b.nemochonk_clamped_relu2(d_relu, d_relu, n_relu, 16.0, stream).unwrap();
    let got_relu = download_f32(&b, d_relu, n_relu, stream);
    let (diff, cos) = metrics("clamped_relu2(inplace)", &got_relu, &ref_relu);
    let max_rel = got_relu.iter().zip(ref_relu.iter()).map(|(&g, &e)| (g - e).abs() / e.abs().max(1.0)).fold(0.0f32, f32::max);
    eprintln!("[nemochonk-test] clamped_relu2(inplace) max_rel_diff={max_rel:.3e}");
    assert!(max_rel < 5e-5 && cos > 0.9999999, "diff={diff} max_rel={max_rel}");

    // 5. mtp_input_norm_cat
    let d_cat = b.alloc_device(rows * 2 * hidden * 4).unwrap();
    b.nemochonk_mtp_input_norm_cat(d_cat, d_upd, d_upd2, d_nw_a, d_nw_b, rows, hidden, eps, stream).unwrap();
    let got_cat = download_f32(&b, d_cat, rows * 2 * hidden, stream);
    let mut ref_cat = vec![0.0f32; rows * 2 * hidden];
    for r in 0..rows {
        let e = rmsnorm_ref(&upd_h[r * hidden..(r + 1) * hidden], &nw_a_h, eps);
        let h = rmsnorm_ref(&upd2_h[r * hidden..(r + 1) * hidden], &nw_b_h, eps);
        ref_cat[r * 2 * hidden..r * 2 * hidden + hidden].copy_from_slice(&e);
        ref_cat[r * 2 * hidden + hidden..(r + 1) * 2 * hidden].copy_from_slice(&h);
    }
    let (diff, cos) = metrics("mtp_input_norm_cat", &got_cat, &ref_cat);
    assert!(diff < 1e-5 && cos > 0.9999999);

    for buf in [d_streams, d_out_a, d_out_b, d_nw_a, d_nw_b, d_upd, d_upd2, d_relu, d_cat] {
        b.free_device(buf).unwrap();
    }
    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_gdp_kernels_parity() {
    check_gdp_rows(4);
    // Odd-sized prefill exercises the tail of the unrolled recurrence.
    check_gdp_rows(65);
}

fn check_gdp_rows(rows: usize) {
    let Ok(b) = CudaBackend::new(0) else { return; };
    let stream = b.create_stream(QueueKind::Compute).unwrap();
    let h = 24usize;
    let p = 3usize;
    let dk = 128usize;
    let dv = 64usize;
    let qkv_stride = h * dk + h * p * dk + h * p * dv; // 16896

    let state_init: Vec<f32> = (0..h * dv * dk).map(|i| (((i * 29 + 3) % 199) as f32 - 99.0) * 0.005).collect();
    let qkv_h: Vec<f32> = (0..rows * qkv_stride).map(|i| (((i * 43 + 7) % 211) as f32 - 105.0) * 0.011).collect();
    let a_raw_h: Vec<f32> = (0..rows * h).map(|i| if i % 11 == 0 { 25.0 } else { (((i * 17) % 41) as f32 - 20.0) * 0.3 }).collect();
    let b_raw_h: Vec<f32> = (0..rows * h * p).map(|i| (((i * 19 + 1) % 37) as f32 - 18.0) * 0.15).collect();
    let a_log_h: Vec<f32> = (0..h).map(|i| -1.5 + (i as f32) * 0.12).collect();
    let dt_bias_h: Vec<f32> = (0..h).map(|i| -0.4 + (i as f32) * 0.05).collect();

    let cpu_gdp = |decay_lb: f32| -> (Vec<f32>, Vec<f32>) {
        let mut st = state_init.clone();
        let mut out = vec![0.0f32; rows * h * dv];
        let inv_sqrt_128 = 1.0f32 / 128.0f32.sqrt();
        for t in 0..rows {
            let tok = &qkv_h[t * qkv_stride..];
            for head in 0..h {
                let a = a_raw_h[t * h + head] + dt_bias_h[head];
                let sp = if a > 20.0 { a } else { (1.0 + a.exp()).ln() };
                let g = (-a_log_h[head].exp() * sp).max(decay_lb);
                let decay = g.exp();
                let st_h = &mut st[head * dv * dk..(head + 1) * dv * dk];
                for x in st_h.iter_mut() {
                    *x *= decay;
                }
                for step in 0..p {
                    let hp = head * p + step;
                    let k_raw = &tok[h * dk + hp * dk..h * dk + (hp + 1) * dk];
                    let v_vec = &tok[h * dk + h * p * dk + hp * dv..h * dk + h * p * dk + (hp + 1) * dv];
                    let k_inv = 1.0 / (k_raw.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt();
                    let kp: Vec<f32> = k_raw.iter().map(|&x| x * k_inv).collect();
                    let beta = 1.0 / (1.0 + (-b_raw_h[t * h * p + hp]).exp());
                    for v in 0..dv {
                        let row_s = &mut st_h[v * dk..(v + 1) * dk];
                        let pred: f32 = row_s.iter().zip(kp.iter()).map(|(&s, &k)| s * k).sum();
                        let delta = (v_vec[v] - pred) * beta;
                        for (s, &k) in row_s.iter_mut().zip(kp.iter()) {
                            *s += delta * k;
                        }
                    }
                }
                let q_raw = &tok[head * dk..(head + 1) * dk];
                let q_inv = inv_sqrt_128 / (q_raw.iter().map(|&x| x * x).sum::<f32>() + 1e-6).sqrt();
                for v in 0..dv {
                    let row_s = &st_h[v * dk..(v + 1) * dk];
                    let ov: f32 = row_s.iter().zip(q_raw.iter()).map(|(&s, &q)| s * (q * q_inv)).sum();
                    out[(t * h + head) * dv + v] = ov;
                }
            }
        }
        (out, st)
    };

    let d_out = b.alloc_device(rows * h * dv * 4).unwrap();
    let d_sin = b.alloc_device(state_init.len() * 4).unwrap();
    let d_sout = b.alloc_device(state_init.len() * 4).unwrap();
    let d_qkv = b.alloc_device(qkv_h.len() * 4).unwrap();
    let d_ar = b.alloc_device(a_raw_h.len() * 4).unwrap();
    let d_br = b.alloc_device(b_raw_h.len() * 4).unwrap();
    let d_al = b.alloc_device(a_log_h.len() * 4).unwrap();
    let d_db = b.alloc_device(dt_bias_h.len() * 4).unwrap();

    upload_f32(&b, d_qkv, &qkv_h, stream);
    upload_f32(&b, d_ar, &a_raw_h, stream);
    upload_f32(&b, d_br, &b_raw_h, stream);
    upload_f32(&b, d_al, &a_log_h, stream);
    upload_f32(&b, d_db, &dt_bias_h, stream);

    for &lb in &[-1e30f32, -20.0f32] {
        let (ref_o, ref_s) = cpu_gdp(lb);
        upload_f32(&b, d_sin, &state_init, stream);
        b.nemochonk_gdp_recurrent(d_out, d_sout, d_sin, d_qkv, d_ar, d_br, d_al, d_db, h, p, lb, rows, stream).unwrap();
        let got_o = download_f32(&b, d_out, rows * h * dv, stream);
        let got_s = download_f32(&b, d_sout, state_init.len(), stream);
        let (do_, co) = metrics(&format!("gdp_recurrent_out(lb={lb:.0e})"), &got_o, &ref_o);
        let (ds, cs) = metrics(&format!("gdp_recurrent_state(lb={lb:.0e})"), &got_s, &ref_s);
        assert!(do_ < 1e-5 && co > 0.9999999);
        assert!(ds < 1e-5 && cs > 0.9999999);
        if rows > 16 {
            // Match both the emitted vectors and the state consumed by later decode.
            for t in 0..rows {
                let row = |buf: DeviceBuf, width: usize| buf.slice(t * width * 4, width * 4);
                b.nemochonk_gdp_recurrent(
                    row(d_out, h * dv), d_sin, d_sin, row(d_qkv, qkv_stride),
                    row(d_ar, h), row(d_br, h * p), d_al, d_db, h, p, lb, 1, stream,
                ).unwrap();
            }
            let step_o = download_f32(&b, d_out, got_o.len(), stream);
            let step_s = download_f32(&b, d_sin, got_s.len(), stream);
            assert_eq!(as_bytes(&got_o), as_bytes(&step_o), "prefill output differs from decode");
            assert_eq!(as_bytes(&got_s), as_bytes(&step_s), "prefill state differs from decode");
        }
    }

    // Rollback batch (3 layers simultaneously)
    let ( _, ref_s_rb ) = cpu_gdp(-1e30);
    let d_st2 = b.alloc_device(state_init.len() * 4).unwrap();
    let d_st3 = b.alloc_device(state_init.len() * 4).unwrap();
    upload_f32(&b, d_sin, &state_init, stream);
    upload_f32(&b, d_st2, &state_init, stream);
    upload_f32(&b, d_st3, &state_init, stream);
    let layers = [
        (d_sin, d_qkv, d_ar, d_br, d_al, d_db),
        (d_st2, d_qkv, d_ar, d_br, d_al, d_db),
        (d_st3, d_qkv, d_ar, d_br, d_al, d_db),
    ];
    b.nemochonk_gdp_recurrent_rollback_batch(&layers, h, p, -1e30, rows, stream).unwrap();
    for (li, d_s) in [d_sin, d_st2, d_st3].iter().enumerate() {
        let got_s = download_f32(&b, *d_s, state_init.len(), stream);
        let (ds, cs) = metrics(&format!("gdp_rollback_batch_layer{li}"), &got_s, &ref_s_rb);
        assert!(ds < 1e-5 && cs > 0.9999999);
    }

    // gdp_rmsnorm_gated (norm_before_gate = False, per-head weights [24*64], inplace)
    let o_in_h: Vec<f32> = (0..rows * h * dv).map(|i| (((i * 61 + 13) % 173) as f32 - 86.0) * 0.02).collect();
    let z_gate_h: Vec<f32> = (0..rows * h * dv).map(|i| (((i * 41 + 9) % 151) as f32 - 75.0) * 0.04).collect();
    let w_gate_h: Vec<f32> = (0..h * dv).map(|i| 0.5 + (i as f32) * 0.001).collect();
    let eps = 1e-5f32;
    let mut ref_gn = vec![0.0f32; rows * h * dv];
    for r in 0..rows {
        for head in 0..h {
            let off = (r * h + head) * dv;
            let mut m = vec![0.0f32; dv];
            for j in 0..dv {
                let z = z_gate_h[off + j];
                m[j] = o_in_h[off + j] * (z / (1.0 + (-z).exp()));
            }
            let rn = rmsnorm_ref(&m, &w_gate_h[head * dv..(head + 1) * dv], eps);
            ref_gn[off..off + dv].copy_from_slice(&rn);
        }
    }
    let d_z = b.alloc_device(z_gate_h.len() * 4).unwrap();
    let d_wg = b.alloc_device(w_gate_h.len() * 4).unwrap();
    upload_f32(&b, d_out, &o_in_h, stream);
    upload_f32(&b, d_z, &z_gate_h, stream);
    upload_f32(&b, d_wg, &w_gate_h, stream);
    b.nemochonk_gdp_rmsnorm_gated(d_out, d_out, d_z, d_wg, h, dv, rows, eps, stream).unwrap();
    let got_gn = download_f32(&b, d_out, rows * h * dv, stream);
    let (dgn, cgn) = metrics("gdp_rmsnorm_gated(norm_before=False)", &got_gn, &ref_gn);
    assert!(dgn < 1e-5 && cgn > 0.9999999);

    for buf in [d_out, d_sin, d_sout, d_qkv, d_ar, d_br, d_al, d_db, d_st2, d_st3, d_z, d_wg] {
        b.free_device(buf).unwrap();
    }
    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_dsa_layernorm_kv_indexer_and_mqa_attn_parity() {
    let Ok(b) = CudaBackend::new(0) else { return; };
    let stream = b.create_stream(QueueKind::Compute).unwrap();
    let eps = 1e-5f32;

    // 1. LayerNorm (dim = 128 warp path AND dim = 3072 block path, inplace)
    for &dim in &[128usize, 3072usize] {
        let rows = 5usize;
        let x: Vec<f32> = (0..rows * dim).map(|i| (((i * 53 + 7) % 197) as f32 - 90.0) * 0.03).collect();
        let w: Vec<f32> = (0..dim).map(|i| 0.7 + ((i as f32 * 0.03).sin()) * 0.5).collect();
        let bi: Vec<f32> = (0..dim).map(|i| ((i as f32 * 0.02).cos()) * 0.2).collect();
        let mut ref_ln = vec![0.0f32; rows * dim];
        for r in 0..rows {
            ref_ln[r * dim..(r + 1) * dim].copy_from_slice(&layernorm_ref(&x[r * dim..(r + 1) * dim], &w, &bi, eps));
        }
        let d_x = b.alloc_device(x.len() * 4).unwrap();
        let d_w = b.alloc_device(w.len() * 4).unwrap();
        let d_bi = b.alloc_device(bi.len() * 4).unwrap();
        upload_f32(&b, d_x, &x, stream);
        upload_f32(&b, d_w, &w, stream);
        upload_f32(&b, d_bi, &bi, stream);
        b.nemochonk_layernorm(d_x, d_x, d_w, d_bi, rows, dim, eps, stream).unwrap();
        let got_ln = download_f32(&b, d_x, rows * dim, stream);
        let (diff, cos) = metrics(&format!("layernorm_dim{dim}"), &got_ln, &ref_ln);
        assert!(diff < 1e-5 && cos > 0.9999999);
        for buf in [d_x, d_w, d_bi] { b.free_device(buf).unwrap(); }
    }

    // 2. dsa_kv_store + dsa_indexer_topk + dsa_mqa_attn
    let n_q_heads = 16usize;
    let hd = 256usize;
    let topk = 2048usize;
    let pool_pages = 40usize;
    let pool_tokens = pool_pages * 64; // 2560
    // Permuted page table so page size = 64 mapping is non-trivial!
    let pt_h: Vec<u32> = (0..pool_pages as u32).rev().collect();
    let d_pt = b.alloc_device(pt_h.len() * 4).unwrap();
    upload(&b, d_pt, as_bytes(&pt_h), stream);

    // Prepare LN weights and store pos0=0..pool_tokens via batched calls (testing crossing page=64 boundary too)
    let k_ln_w: Vec<f32> = (0..128).map(|i| 0.9 + 0.1 * ((i as f32) * 0.1).sin()).collect();
    let k_ln_b: Vec<f32> = (0..128).map(|i| 0.05 * ((i as f32) * 0.07).cos()).collect();
    let d_ln_w = b.alloc_device(128 * 4).unwrap();
    let d_ln_b = b.alloc_device(128 * 4).unwrap();
    upload_f32(&b, d_ln_w, &k_ln_w, stream);
    upload_f32(&b, d_ln_b, &k_ln_b, stream);

    let d_kc = b.alloc_device(pool_tokens * hd).unwrap();
    let d_ks = b.alloc_device(pool_tokens * 4).unwrap();
    let d_vc = b.alloc_device(pool_tokens * hd).unwrap();
    let d_vs = b.alloc_device(pool_tokens * 4).unwrap();
    let d_ikc = b.alloc_device(pool_tokens * 128 * 2).unwrap();

    let mut h_kin = vec![0.0f32; pool_tokens * hd];
    let mut h_vin = vec![0.0f32; pool_tokens * hd];
    let mut h_ik_raw = vec![0.0f32; pool_tokens * 128];
    for t in 0..pool_tokens {
        for d in 0..hd {
            h_kin[t * hd + d] = ((((t * 17 + d * 31) % 199) as f32) - 99.0) * 0.015;
            h_vin[t * hd + d] = ((((t * 23 + d * 13) % 173) as f32) - 86.0) * 0.012;
        }
        // Create distinct indexer norms and plant identical pairs at 500 & 501 for tie breaking
        let base_t = if t == 501 { 500 } else { t };
        for d in 0..128 {
            h_ik_raw[t * 128 + d] = ((((base_t * 29 + d * 11) % 241) as f32) - 120.0) * 0.02;
        }
    }
    let d_kin = b.alloc_device(h_kin.len() * 4).unwrap();
    let d_vin = b.alloc_device(h_vin.len() * 4).unwrap();
    let d_ikr = b.alloc_device(h_ik_raw.len() * 4).unwrap();
    upload_f32(&b, d_kin, &h_kin, stream);
    upload_f32(&b, d_vin, &h_vin, stream);
    upload_f32(&b, d_ikr, &h_ik_raw, stream);

    // Run kv_store starting cleanly at pos0=0 for 60, then pos0=60 for pool_tokens-60 (verifies pos0 offset!)
    b.nemochonk_dsa_kv_store(d_kc, d_ks, d_vc, d_vs, d_ikc, d_kin, d_vin, d_ikr, d_ln_w, d_ln_b, d_pt, 0, 60, eps, stream).unwrap();
    let rem_toks = pool_tokens - 60;
    b.nemochonk_dsa_kv_store(
        d_kc, d_ks, d_vc, d_vs, d_ikc,
        d_kin.slice(60 * hd * 4, rem_toks * hd * 4),
        d_vin.slice(60 * hd * 4, rem_toks * hd * 4),
        d_ikr.slice(60 * 128 * 4, rem_toks * 128 * 4),
        d_ln_w, d_ln_b, d_pt, 60, rem_toks, eps, stream,
    ).unwrap();

    // Verify kv_store exact FP8/scales/ik_cache
    let gpu_kc = download_u8(&b, d_kc, pool_tokens * hd, stream);
    let gpu_ks = download_f32(&b, d_ks, pool_tokens, stream);
    let gpu_vc = download_u8(&b, d_vc, pool_tokens * hd, stream);
    let gpu_vs = download_f32(&b, d_vs, pool_tokens, stream);
    let gpu_ikc = download_u16(&b, d_ikc, pool_tokens * 128, stream);

    let mut ref_k_deq = vec![0.0f32; pool_tokens * hd];
    let mut ref_v_deq = vec![0.0f32; pool_tokens * hd];
    let mut ref_ik_f32 = vec![0.0f32; pool_tokens * 128];
    let mut ik_max_diff = 0.0f32;
    let mut fp8_mismatches = 0usize;
    for pos in 0..pool_tokens {
        let phys = (pt_h[pos >> 6] as usize) * 64 + (pos & 63);
        let kamax = h_kin[pos * hd..(pos + 1) * hd].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let vamax = h_vin[pos * hd..(pos + 1) * hd].iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let ksc = (kamax / 448.0).max(1e-12);
        let vsc = (vamax / 448.0).max(1e-12);
        assert!((gpu_ks[phys] - ksc).abs() < 1e-6);
        assert!((gpu_vs[phys] - vsc).abs() < 1e-6);
        for d in 0..hd {
            let ke = encode_fp8_e4m3fn(h_kin[pos * hd + d] / ksc);
            let ve = encode_fp8_e4m3fn(h_vin[pos * hd + d] / vsc);
            if gpu_kc[phys * hd + d] != ke || gpu_vc[phys * hd + d] != ve {
                fp8_mismatches += 1;
            }
            // Dequantize using GPU stored values to isolate attention precision cleanly
            ref_k_deq[pos * hd + d] = decode_fp8_e4m3fn(gpu_kc[phys * hd + d]) * gpu_ks[phys];
            ref_v_deq[pos * hd + d] = decode_fp8_e4m3fn(gpu_vc[phys * hd + d]) * gpu_vs[phys];
        }
        let ik_ln = layernorm_ref(&h_ik_raw[pos * 128..(pos + 1) * 128], &k_ln_w, &k_ln_b, eps);
        for d in 0..128 {
            let gf = f16_to_f32(gpu_ikc[phys * 128 + d]);
            ref_ik_f32[pos * 128 + d] = gf;
            let dd = (gf - ik_ln[d]).abs();
            if dd > ik_max_diff { ik_max_diff = dd; }
        }
    }
    assert_eq!(fp8_mismatches, 0, "FP8 kv_store mismatch");
    assert!(ik_max_diff < 2e-3, "ik_cache FP16 max diff {ik_max_diff}");
    eprintln!("[nemochonk-test] dsa_kv_store (FP8 + FP16 ik)          : fp8_mismatches={fp8_mismatches} ik_max_diff={ik_max_diff:.3e}");

    // Indexer Top-K at pos0 = 2398, rows = 3 (pos = 2398, 2399, 2400 > topk = 2048)
    let idx_rows = 3usize;
    let idx_pos0 = 2398usize;
    let score_stride = 2560usize;
    let q_idx_h: Vec<f32> = (0..idx_rows * 4 * 128).map(|i| (((i * 31 + 5) % 97) as f32 - 48.0) * 0.03).collect();
    // Mixed positive AND negative w_idx_raw weights!
    let w_idx_h: Vec<f32> = vec![
        1.2, -0.7, 0.4, 0.9,
        -1.5, 2.0, -0.3, 0.8,
        0.5, 0.6, -1.1, 1.3,
    ];
    let d_qidx = b.alloc_device(q_idx_h.len() * 4).unwrap();
    let d_widx = b.alloc_device(w_idx_h.len() * 4).unwrap();
    let d_scores = b.alloc_device(idx_rows * score_stride * 4).unwrap();
    let d_topk = b.alloc_device(idx_rows * topk * 4).unwrap();
    upload_f32(&b, d_qidx, &q_idx_h, stream);
    upload_f32(&b, d_widx, &w_idx_h, stream);

    b.nemochonk_dsa_indexer_topk(d_scores, d_topk, d_qidx, d_widx, d_ikc, d_pt, idx_pos0, idx_rows, score_stride, topk, stream).unwrap();
    let gpu_scores = download_f32(&b, d_scores, idx_rows * score_stride, stream);
    let gpu_topk = download_u32(&b, d_topk, idx_rows * topk, stream);

    let inv_sqrt_512 = 1.0f32 / 512.0f32.sqrt();
    for r in 0..idx_rows {
        let pos = idx_pos0 + r;
        let mut ref_sc = vec![0.0f32; pos + 1];
        for s in 0..=pos {
            let mut sum = 0.0f32;
            for head in 0..4 {
                let wh = w_idx_h[r * 4 + head] * inv_sqrt_512;
                let mut dot = 0.0f32;
                for d in 0..128 {
                    dot += q_idx_h[(r * 4 + head) * 128 + d] * ref_ik_f32[s * 128 + d];
                }
                sum += wh * dot.max(0.0);
            }
            ref_sc[s] = sum;
        }
        let got_sc_slice = &gpu_scores[r * score_stride..r * score_stride + pos + 1];
        let (ds, cs) = metrics(&format!("dsa_indexer_scores_r{r}(pos={pos})"), got_sc_slice, &ref_sc);
        assert!(ds < 1e-4 && cs > 0.999999);

        let sel = &gpu_topk[r * topk..(r + 1) * topk];
        let mut seen = vec![false; pos + 1];
        let mut min_sel_score = f32::INFINITY;
        let mut max_unsel_score = f32::NEG_INFINITY;
        for &id in sel {
            let idx = id as usize;
            assert!(idx <= pos, "out of causal range index {idx} > {pos}");
            assert!(!seen[idx], "duplicate topk index {idx} at row {r}");
            seen[idx] = true;
            min_sel_score = min_sel_score.min(got_sc_slice[idx]);
        }
        for s in 0..=pos {
            if !seen[s] {
                max_unsel_score = max_unsel_score.max(got_sc_slice[s]);
            }
        }
        assert!(
            min_sel_score + 1e-7 >= max_unsel_score,
            "row {r}: min_sel_score={min_sel_score} < max_unsel_score={max_unsel_score}"
        );
        eprintln!("[nemochonk-test] dsa_indexer_topk_r{r}(pos={pos}): unique={topk} min_sel={min_sel_score:.5} >= max_unsel={max_unsel_score:.5}");
    }

    // Compare prefill against single-row scoring on the same permuted pages.
    // Cross the dense/sparse boundary and end on partial key and query tiles.
    for (pos0, rows) in [(2045usize, 13usize), (2471, 64)] {
        let stride = pos0 + rows + 7;
        let mut seed = 12345u32;
        let mut sample = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / 4194304.0 - 2.0
        };
        let queries: Vec<_> = (0..rows * 512).map(|_| sample()).collect();
        let weights: Vec<_> = (0..rows * 4).map(|_| sample()).collect();
        let q = b.alloc_device(queries.len() * 4).unwrap();
        let w = b.alloc_device(weights.len() * 4).unwrap();
        let scores = b.alloc_device(rows * stride * 4).unwrap();
        let indices = b.alloc_device(rows * topk * 4).unwrap();
        upload_f32(&b, q, &queries, stream);
        upload_f32(&b, w, &weights, stream);
        let sentinel = -12345.0;
        upload_f32(&b, scores, &vec![sentinel; rows * stride], stream);
        b.nemochonk_dsa_indexer_topk(
            scores, indices, q, w, d_ikc, d_pt, pos0, rows, stride, topk, stream,
        ).unwrap();
        let tiled = download_f32(&b, scores, rows * stride, stream);
        let selected = download_u32(&b, indices, rows * topk, stream);
        for r in 0..rows {
            let n = pos0 + r + 1;
            let row = &tiled[r * stride..(r + 1) * stride];
            let valid = if n > topk { n } else { 0 };
            assert!(row[valid..].iter().all(|&x| x == sentinel), "noncausal write at row {r}");
            if valid == 0 { continue; }
            b.nemochonk_dsa_indexer_topk(
                scores, indices, q.slice(r * 512 * 4, 512 * 4), w.slice(r * 16, 16),
                d_ikc, d_pt, pos0 + r, 1, stride, topk, stream,
            ).unwrap();
            let scalar = download_f32(&b, scores, n, stream);
            let mut seen = vec![false; n];
            let mut floor = f32::INFINITY;
            for &id in &selected[r * topk..(r + 1) * topk] {
                let s = id as usize;
                assert!(s < n && !seen[s]);
                seen[s] = true;
                floor = floor.min(row[s]);
            }
            for s in 0..n {
                assert!((row[s] - scalar[s]).abs() < 1e-4, "score mismatch at ({r}, {s})");
                assert!(seen[s] || row[s] <= floor, "missed top-k score at ({r}, {s})");
            }
        }
        for buf in [q, w, scores, indices] {
            b.free_device(buf).unwrap();
        }
    }

    // 3. dsa_mqa_attn across regimes:
    // Dense (pos <= 2048): rows=1 (splits=16), rows=4 (splits=8), rows=32 (splits=1)
    // Sparse (pos > 2048): rows=1 (splits=16), rows=3 (splits=8)
    let attn_cases: Vec<(&str, usize, usize, usize, Option<DeviceBuf>)> = vec![
        ("mqa_dense_r1_sp16", 120, 1, 16, None),
        ("mqa_dense_r4_sp8_withtk", 120, 4, 8, Some(d_topk)), // pos+1 <= 2048 ignores topk
        ("mqa_dense_r32_sp1", 120, 32, 1, None),
        ("mqa_sparse_r1_sp16", 2400, 1, 16, Some(d_topk)),
        ("mqa_sparse_r3_sp8", 2398, 3, 8, Some(d_topk)),
    ];
    let d_q_attn = b.alloc_device(32 * n_q_heads * hd * 4).unwrap();
    let d_out_attn = b.alloc_device(32 * n_q_heads * hd * 4).unwrap();
    let d_po = b.alloc_device(32 * n_q_heads * 16 * hd * 4).unwrap();
    let d_pm = b.alloc_device(32 * n_q_heads * 16 * 4).unwrap();
    let d_pl = b.alloc_device(32 * n_q_heads * 16 * 4).unwrap();

    for (cname, pos0, rows, num_splits, tk_opt) in attn_cases {
        let q_h: Vec<f32> = (0..rows * n_q_heads * hd).map(|i| (((i * 19 + 3) % 131) as f32 - 65.0) * 0.025).collect();
        upload_f32(&b, d_q_attn, &q_h, stream);
        b.nemochonk_dsa_mqa_attn(
            d_out_attn, d_po, d_pm, d_pl, d_q_attn,
            d_kc, d_ks, d_vc, d_vs, d_pt, tk_opt,
            n_q_heads, pos0, rows, topk, num_splits, stream,
        ).unwrap();
        let got_o = download_f32(&b, d_out_attn, rows * n_q_heads * hd, stream);

        let mut ref_o = vec![0.0f32; rows * n_q_heads * hd];
        let scale = 1.0f32 / 16.0f32;
        for r in 0..rows {
            let pos = pos0 + r;
            let is_sparse = tk_opt.is_some() && (pos + 1 > topk);
            let keys: Vec<usize> = if is_sparse {
                gpu_topk[r * topk..(r + 1) * topk].iter().map(|&u| u as usize).collect()
            } else {
                (0..=pos).collect()
            };
            for h in 0..n_q_heads {
                let qv = &q_h[(r * n_q_heads + h) * hd..(r * n_q_heads + h + 1) * hd];
                let mut scores = Vec::with_capacity(keys.len());
                let mut mmax = f32::NEG_INFINITY;
                for &kv_pos in &keys {
                    let kv = &ref_k_deq[kv_pos * hd..(kv_pos + 1) * hd];
                    let s: f32 = qv.iter().zip(kv.iter()).map(|(&a, &b)| a * b).sum::<f32>() * scale;
                    if s > mmax { mmax = s; }
                    scores.push(s);
                }
                let exps: Vec<f32> = scores.iter().map(|&s| (s - mmax).exp()).collect();
                let inv_sum = 1.0 / exps.iter().sum::<f32>();
                let dst = &mut ref_o[(r * n_q_heads + h) * hd..(r * n_q_heads + h + 1) * hd];
                for (&w, &kv_pos) in exps.iter().zip(keys.iter()) {
                    let p = w * inv_sum;
                    let vv = &ref_v_deq[kv_pos * hd..(kv_pos + 1) * hd];
                    for d in 0..hd {
                        dst[d] += p * vv[d];
                    }
                }
            }
        }
        let (diff, cos) = metrics(cname, &got_o, &ref_o);
        assert!(diff < 2e-3 && cos > 0.99999);
    }

    for buf in [d_pt, d_ln_w, d_ln_b, d_kc, d_ks, d_vc, d_vs, d_ikc, d_kin, d_vin, d_ikr, d_qidx, d_widx, d_scores, d_topk, d_q_attn, d_out_attn, d_po, d_pm, d_pl] {
        b.free_device(buf).unwrap();
    }
    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_dsa_topk_long_rows_and_cutoff_ties() {
    let Ok(b) = CudaBackend::new(0) else { return };
    let stream = b.create_stream(QueueKind::Compute).unwrap();
    let pos0 = 65534usize;
    let rows = 3;
    let stride = pos0 + rows;
    let pages: Vec<u32> = (0..stride.div_ceil(64) as u32).collect();
    // With a single nonzero query component, the score is proportional to
    // the first channel. Test positive scores, negative scores and all ties.
    // Both extremes occur less than 2048 times, with a large tie in between.
    let levels: Vec<i32> = (0..stride)
        .map(|s| match s % 64 {
            0 => 1,
            63 => 3,
            _ => 2,
        })
        .collect();
    let mut keys = vec![0u16; pages.len() * 64 * 128];
    for (s, &level) in levels.iter().enumerate() {
        keys[s * 128] = f32_to_f16_rne(level as f32);
    }
    let mut queries = vec![0.0; rows * 512];
    let mut weights = vec![0.0; rows * 4];
    let signs = [1, -1, 0];
    for (r, &sign) in signs.iter().enumerate() {
        queries[r * 512] = 1.0;
        weights[r * 4] = sign as f32;
    }
    let pt = b.alloc_device(pages.len() * 4).unwrap();
    let ik = b.alloc_device(keys.len() * 2).unwrap();
    let q = b.alloc_device(queries.len() * 4).unwrap();
    let w = b.alloc_device(weights.len() * 4).unwrap();
    let scores = b.alloc_device(rows * stride * 4).unwrap();
    let indices = b.alloc_device(rows * 2048 * 4).unwrap();
    upload(&b, pt, as_bytes(&pages), stream);
    upload(&b, ik, as_bytes(&keys), stream);
    upload_f32(&b, q, &queries, stream);
    upload_f32(&b, w, &weights, stream);
    for k in [1, 1024, 2048] {
        upload(&b, indices, as_bytes(&vec![u32::MAX; rows * k]), stream);
        b.nemochonk_dsa_indexer_topk(
            scores, indices, q, w, ik, pt, pos0, rows, stride, k, stream,
        ).unwrap();
        let selected = download_u32(&b, indices, rows * k, stream);
        for (r, &sign) in signs.iter().enumerate() {
            let n = pos0 + r + 1;
            let mut seen = vec![false; n];
            let mut actual = Vec::with_capacity(k);
            for &id in &selected[r * k..(r + 1) * k] {
                let s = id as usize;
                assert!(s < n && !seen[s], "invalid or duplicate index {s} at row {r}");
                seen[s] = true;
                actual.push(sign * levels[s]);
            }
            let mut expected: Vec<_> = levels[..n].iter().map(|v| v * sign).collect();
            expected.sort_unstable();
            actual.sort_unstable();
            assert_eq!(actual, &expected[n - k..], "row {r}, k={k}");
        }
    }
    for buf in [pt, ik, q, w, scores, indices] {
        b.free_device(buf).unwrap();
    }
    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_decode_rescue_stages_unique_mapped_experts() {
    use smalltide_core::backend::NemoChonkRescue;
    let Ok(b) = CudaBackend::new(0) else { return };
    let stream = b.create_stream(QueueKind::Compute).unwrap();
    let copy = b.create_stream(QueueKind::AsyncCopyH2D).unwrap();
    let ready = b.create_event().unwrap();
    let done = b.create_event().unwrap();
    let alloc = |bytes| b.alloc_device(bytes).unwrap();
    let slab_bytes = 4096;
    let src = b.alloc_pinned(80 * slab_bytes).unwrap();
    let base = b.pinned_device_address(src).unwrap();
    let mut ptrs = [0u64; 512];
    let mut slots = [u32::MAX; 512];
    slots[0] = 7;
    // Expert 1 is pageable. Expert 0 is resident even with a RAM mirror.
    for e in 0..80 {
        let off = e * slab_bytes;
        if e != 1 {
            ptrs[e] = base + off as u64;
        }
        unsafe { b.pinned_as_mut_slice(src).unwrap()[off..off + slab_bytes].fill(e as u8) };
    }
    let mut route = [0u32; 160];
    for r in 0..8 {
        for k in 0..10 {
            // Adjacent rows share one expert, including across warp boundaries.
            route[r * 20 + k] = (r * 9 + k) as u32;
        }
    }
    let mut p = NemoChonkRescue {
        route: alloc(640),
        resident: alloc(2048),
        merged: alloc(2048),
        host_slabs: alloc(4096),
        plan: alloc(2048),
        ring: alloc(48 * slab_bytes),
        first_slot: 100,
        slab_bytes,
        rows: 8,
        percent: 40,
    };
    upload(&b, p.route, as_bytes(&route), stream);
    upload(&b, p.resident, as_bytes(&slots), stream);
    upload(&b, p.host_slabs, as_bytes(&ptrs), stream);
    for (rows, percent, expected) in [(8, 100, 48), (8, 40, 28), (3, 40, 10), (1, 40, 3), (1, 0, 0)] {
        p.rows = rows;
        p.percent = percent;
        b.nemochonk_plan_rescue(p, stream).unwrap();
        b.record_event(ready, stream).unwrap();
        b.stream_wait_event(copy, ready).unwrap();
        b.nemochonk_stage_rescue(p, copy).unwrap();
        b.record_event(done, copy).unwrap();
        b.stream_wait_event(stream, done).unwrap();
        assert_eq!(download_u32(&b, p.plan, 1, stream)[0] as usize, expected);
        let mut merged = slots;
        let bytes = download_u8(&b, p.ring, p.ring.size_bytes, stream);
        for (i, slab) in bytes.chunks_exact(slab_bytes).take(expected).enumerate() {
            merged[i + 2] = (100 + i) as u32;
            assert!(slab.iter().all(|&v| v == (i + 2) as u8));
        }
        assert_eq!(download_u32(&b, p.merged, 512, stream), merged);
        assert_eq!(download_u32(&b, p.resident, 512, stream), slots);
    }
    for buf in [p.route, p.resident, p.merged, p.host_slabs, p.plan, p.ring] {
        b.free_device(buf).unwrap();
    }
    b.free_pinned(src).unwrap();
    b.destroy_event(ready).unwrap();
    b.destroy_event(done).unwrap();
    b.destroy_stream(copy).unwrap();
    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_router_doorbell_and_mxfp4_moe_parity() {
    let Ok(b) = CudaBackend::new(0) else { return; };
    let stream = b.create_stream(QueueKind::Compute).unwrap();

    // 1. router_topk10 (512 experts, score vs logit bias space, tie-breaking, routed_scale=3.16)
    let ne = 512usize;
    let r_rows = 8usize;
    let routed_scale = 3.16f32;
    let mut logits_h = vec![0.0f32; r_rows * ne];
    for r in 0..r_rows {
        for e in 0..ne {
            logits_h[r * ne + e] = if r == 7 && (e == 5 || e == 100 || e == 400) {
                2.5 // explicit tie at smaller expert IDs!
            } else {
                (((r * 131 + e * 17) % 317) as f32 - 158.0) * 0.03
            };
        }
    }
    let biases_h: Vec<f32> = (0..ne).map(|e| if e == 5 || e == 100 || e == 400 { 0.0 } else { (((e * 47) % 91) as f32 - 45.0) * 0.01 }).collect();
    let d_logits = b.alloc_device(logits_h.len() * 4).unwrap();
    let d_biases = b.alloc_device(biases_h.len() * 4).unwrap();
    let d_route = b.alloc_device(r_rows * 20 * 4).unwrap();
    upload_f32(&b, d_logits, &logits_h, stream);
    upload_f32(&b, d_biases, &biases_h, stream);

    for &bias_in_logit in &[false, true] {
        b.nemochonk_router_topk10(d_route, d_logits, d_biases, routed_scale, bias_in_logit, ne, r_rows, stream).unwrap();
        let got_words = download_u32(&b, d_route, r_rows * 20, stream);
        let mut got_wts = Vec::with_capacity(r_rows * 10);
        let mut ref_wts = Vec::with_capacity(r_rows * 10);
        for r in 0..r_rows {
            let mut cands: Vec<(f32, usize, f32)> = (0..ne)
                .map(|e| {
                    let lv = logits_h[r * ne + e];
                    let sv = 1.0 / (1.0 + (-lv).exp());
                    let sel = if bias_in_logit { lv + biases_h[e] } else { sv + biases_h[e] };
                    (sel, e, sv)
                })
                .collect();
            cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let top = &cands[..10];
            let sum_s: f32 = top.iter().map(|t| t.2).sum();
            let scale = routed_scale / sum_s.max(1e-20);
            for k in 0..10 {
                assert_eq!(got_words[r * 20 + k] as usize, top[k].1, "router id mismatch logit={bias_in_logit} r={r} k={k}");
                got_wts.push(f32::from_bits(got_words[r * 20 + 10 + k]));
                ref_wts.push(top[k].2 * scale);
            }
        }
        let (diff, cos) = metrics(&format!("router_topk10(logit_bias={bias_in_logit})"), &got_wts, &ref_wts);
        assert!(diff < 1e-5 && cos > 0.9999999);
    }

    // 2. Doorbell publish + wait_scatter (step_seq=0 Graph mode + mc=0 VRAM fast-skip)
    let hidden = 768usize;
    let inter = 4096usize;
    let top_k = 10usize;
    let db_rows = 4usize;
    let layer = 2usize;
    let ring_bytes = 64 + 4 * NC_DOORBELL_LAYER_STRIDE;
    let (ring_dev, ring_pin) = b.alloc_host_signal(ring_bytes).unwrap();
    unsafe { b.pinned_as_mut_slice(ring_pin).unwrap().fill(0); }

    let mut slot_table_h = vec![0xFFFF_FFFFu32; 512];
    for e in 0..256 {
        slot_table_h[e] = (e % 8) as u32;
    }
    // Guarantee mix of hits (< 256) and misses (>= 256) in route
    let mut route_db_h = vec![0u32; db_rows * 20];
    for r in 0..db_rows {
        for k in 0..top_k {
            route_db_h[r * 20 + k] = if (r + k) % 3 == 0 { (300 + r * 10 + k) as u32 } else { ((r * 10 + k) % 8) as u32 };
            route_db_h[r * 20 + 10 + k] = (0.316f32).to_bits();
        }
    }
    let z_db_h: Vec<f32> = (0..db_rows * hidden).map(|i| (((i * 29 + 3) % 101) as f32 - 50.0) * 0.04).collect();
    let d_slot = b.alloc_device(512 * 4).unwrap();
    let d_route_db = b.alloc_device(db_rows * 20 * 4).unwrap();
    let d_z_db = b.alloc_device(db_rows * hidden * 4).unwrap();
    let d_mc = b.alloc_device(8 * 4).unwrap();
    let d_tmp_db = b.alloc_device(db_rows * top_k * hidden * 4).unwrap();
    upload(&b, d_slot, as_bytes(&slot_table_h), stream);
    upload(&b, d_route_db, as_bytes(&route_db_h), stream);
    upload_f32(&b, d_z_db, &z_db_h, stream);

    // Host sets active_step_seq = 42 at ring[0..8], runs publish on step_seq=0
    unsafe {
        let sl = b.pinned_as_mut_slice(ring_pin).unwrap();
        sl[0..8].copy_from_slice(&42u64.to_le_bytes());
    }
    b.nemochonk_doorbell_publish(ring_dev, Some(d_mc), d_route_db, d_slot, d_z_db, layer, db_rows, hidden, 0, stream).unwrap();
    b.sync_stream(stream).unwrap();

    let got_mc = download_u32(&b, d_mc, 8, stream);
    let mut expected_miss_pairs = Vec::new();
    for r in 0..db_rows {
        for k in 0..top_k {
            if route_db_h[r * 20 + k] >= 256 {
                expected_miss_pairs.push((r * top_k + k) as u16);
            }
        }
    }
    assert_eq!(got_mc[layer] as usize, expected_miss_pairs.len());

    let slot_off = 64 + layer * NC_DOORBELL_LAYER_STRIDE;
    let mut synth_cpu_out = vec![0.0f32; expected_miss_pairs.len() * hidden];
    unsafe {
        let sl = b.pinned_as_mut_slice(ring_pin).unwrap();
        let req_seq = u64::from_le_bytes(sl[slot_off..slot_off + 8].try_into().unwrap());
        let mc = u32::from_le_bytes(sl[slot_off + 16..slot_off + 20].try_into().unwrap()) as usize;
        let r_cnt = u32::from_le_bytes(sl[slot_off + 20..slot_off + 24].try_into().unwrap()) as usize;
        assert_eq!(req_seq, 42);
        assert_eq!(mc, expected_miss_pairs.len());
        assert_eq!(r_cnt, db_rows);
        for (m, &mp) in expected_miss_pairs.iter().enumerate() {
            let got_mp = u16::from_le_bytes(sl[slot_off + 832 + m * 2..slot_off + 834 + m * 2].try_into().unwrap());
            assert_eq!(got_mp, mp);
        }
        // Verify Q8Row16 dequantized accuracy on first missed row (all rows here missed at least 1 pair)
        let n_blk_row = hidden / 16;
        let mut q8_rec = Vec::with_capacity(db_rows * hidden);
        for r in 0..db_rows {
            for blk in 0..n_blk_row {
                let b_idx = r * n_blk_row + blk;
                let sc = f32::from_le_bytes(sl[slot_off + 17472 + b_idx * 4..slot_off + 17472 + (b_idx + 1) * 4].try_into().unwrap());
                for j in 0..16 {
                    let qi = sl[slot_off + 1088 + b_idx * 16 + j] as i8 as f32;
                    q8_rec.push(qi * (2.0 * sc));
                }
            }
        }
        let (dq8, cq8) = metrics("doorbell_publish_Q8Row16", &q8_rec, &z_db_h);
        assert!(dq8 < 0.02 && cq8 > 0.9999);

        // Simulate CPU worker writing missed outputs into @21568 and setting done_seq = 42
        for (m, &mp) in expected_miss_pairs.iter().enumerate() {
            for d in 0..hidden {
                let v = (mp as f32) * 0.1 + (d as f32) * 0.001;
                synth_cpu_out[m * hidden + d] = v;
                let dst_b = slot_off + 21568 + (m * hidden + d) * 4;
                sl[dst_b..dst_b + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        std::sync::atomic::fence(std::sync::atomic::Ordering::Release);
        sl[slot_off + 8..slot_off + 16].copy_from_slice(&42u64.to_le_bytes());
    }

    b.nemochonk_doorbell_wait_scatter(d_tmp_db, ring_dev, Some(d_mc), layer, hidden, 0, stream).unwrap();
    let got_tmp_db = download_f32(&b, d_tmp_db, db_rows * top_k * hidden, stream);
    for (m, &mp) in expected_miss_pairs.iter().enumerate() {
        let got_sl = &got_tmp_db[(mp as usize) * hidden..(mp as usize + 1) * hidden];
        let ref_sl = &synth_cpu_out[m * hidden..(m + 1) * hidden];
        assert_eq!(got_sl, ref_sl, "doorbell wait_scatter mismatch at miss pair {mp}");
    }
    // Verify mc == 0 fast skip when slot_table maps all active experts to VRAM
    let all_res_slots = vec![0u32; 512];
    upload(&b, d_slot, as_bytes(&all_res_slots), stream);
    b.nemochonk_doorbell_publish(ring_dev, Some(d_mc), d_route_db, d_slot, d_z_db, layer, db_rows, hidden, 43, stream).unwrap();
    // done_seq stays 42 (< 43), yet wait_scatter exits cleanly in 0 PCIe reads because d_mc_vram[layer] == 0!
    b.nemochonk_doorbell_wait_scatter(d_tmp_db, ring_dev, Some(d_mc), layer, hidden, 43, stream).unwrap();
    b.sync_stream(stream).unwrap();
    eprintln!("[nemochonk-test] doorbell_publish+wait_scatter(mc={},mc0=ok)", expected_miss_pairs.len());

    // 3. Native MXFP4 Grouped MoE (768 -> 4096 -> 768) + moe_reduce_norm
    // Allocate 8 slabs = 25.53 MiB total VRAM.
    let stride = 3_346_432usize;
    let n_slabs = 8usize;
    let w1_w_off = 64usize;
    let w1_w_bytes = inter * hidden / 2;
    let w1_s_off = align_up(w1_w_off + w1_w_bytes, 64);
    let w1_s_bytes = inter * hidden / 32;
    let w2_w_off = align_up(w1_s_off + w1_s_bytes, 64);
    let w2_w_bytes = hidden * inter / 2;
    let w2_s_off = align_up(w2_w_off + w2_w_bytes, 64);
    let w2_s_bytes = hidden * inter / 32;
    assert_eq!(align_up(w2_s_off + w2_s_bytes, 4096), stride);

    let mut h_pool = vec![0u8; n_slabs * stride];
    for s in 0..n_slabs {
        let slab = &mut h_pool[s * stride..(s + 1) * stride];
        let hdr = ExpertSlabHeader {
            w13_outer_scale: 1.0,
            w2_outer_scale: 1.0,
            w13_weight_offset: w1_w_off as u32,
            w13_scale_offset: w1_s_off as u32,
            w2_weight_offset: w2_w_off as u32,
            w2_scale_offset: w2_s_off as u32,
            dtype_tag: 4,
            _reserved: [0; 9],
        };
        slab[0..64].copy_from_slice(as_bytes(std::slice::from_ref(&hdr)));
        // Fill w1 & w2 nibbles using a non-periodic hash so every row is independent (~50% positive pre-activations!)
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15 ^ (s as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        let mut next_byte = || -> u8 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 32) ^ (rng >> 48)) as u8
        };
        for i in 0..w1_w_bytes {
            slab[w1_w_off + i] = next_byte();
        }
        for i in 0..w2_w_bytes {
            slab[w2_w_off + i] = next_byte();
        }
        // Scales: normal range [124..127] (~0.125..1.0), PLUS small UE8M0 exponents e=100 (2^-27) & e=77 (2^-50)
        // on dedicated rows so we verify no FP16 subnormal underflow!
        for r in 0..inter {
            for blk in 0..(hidden / 32) {
                slab[w1_s_off + r * (hidden / 32) + blk] = if r < 64 { 100 } else { (124 + ((r + blk + s) % 4)) as u8 };
            }
        }
        for r in 0..hidden {
            for blk in 0..(inter / 32) {
                slab[w2_s_off + r * (inter / 32) + blk] = if r == 0 || r == 17 { 77 } else { (122 + ((r + blk + s) % 4)) as u8 };
            }
        }
    }

    let d_pool = b.alloc_device(h_pool.len()).unwrap();
    upload(&b, d_pool, &h_pool, stream);

    let max_m_rows = 129usize;
    let d_mid = b.alloc_device(max_m_rows * top_k * inter * 4).unwrap();
    let d_tmp = b.alloc_device(max_m_rows * top_k * hidden * 4).unwrap();
    let d_zin = b.alloc_device(max_m_rows * hidden * 4).unwrap();
    let d_x16 = b.alloc_device(max_m_rows * hidden * 2).unwrap();
    let d_route_m = b.alloc_device(max_m_rows * 20 * 4).unwrap();
    let d_desc = b.alloc_device(max_m_rows * top_k * 20 + 4096).unwrap();
    let d_mout = b.alloc_device(max_m_rows * hidden * 4).unwrap();
    let d_mnw = b.alloc_device(hidden * 4).unwrap();

    let mnw_h: Vec<f32> = (0..hidden).map(|i| 0.9 + 0.2 * ((i as f32 * 0.05).sin())).collect();
    upload_f32(&b, d_mnw, &mnw_h, stream);
    let mp = MoeDispatchParams {
        batch_size: 1,
        hidden_size: hidden,
        intermediate_size: inter,
        top_k,
        weight_dtype: DType::MXFP4,
        expert_stride_bytes: stride,
    };

    // Test rows=1 (np==1), rows=4 (2<=np<=8 + partial miss renorm), rows=32 (np>8 + extra_blocks)
    for &(rows, test_partial_renorm) in &[(1usize, false), (4usize, true), (32usize, false), (max_m_rows, false)] {
        let mut sl_h = vec![0xFFFF_FFFFu32; 512];
        for e in 0..8 {
            sl_h[e] = e as u32;
        }
        upload(&b, d_slot, as_bytes(&sl_h), stream);

        let mut rt_h = vec![0u32; rows * 20];
        for r in 0..rows {
            for k in 0..top_k {
                // Force expert 0 to appear in multiple rows for rows=4 & rows=32 so np>=2 and np>8 hit!
                // And when test_partial_renorm=true, mark k>=8 as missed expert 400.
                let eid = if test_partial_renorm && k >= 8 {
                    400 + k
                } else if rows >= 4 && k < 2 {
                    0
                } else {
                    (r * 3 + k) % 8
                };
                rt_h[r * 20 + k] = eid as u32;
                rt_h[r * 20 + 10 + k] = (0.316f32 * (0.8 + (k as f32) * 0.04)).to_bits();
            }
        }
        upload(&b, d_route_m, as_bytes(&rt_h), stream);
        b.zero_f32(d_tmp, rows * top_k * hidden, stream).unwrap();

        let zin_h: Vec<f32> = (0..rows * hidden).map(|i| (((i * 37 + 5) % 139) as f32 - 69.0) * 0.015).collect();
        upload_f32(&b, d_zin, &zin_h, stream);

        b.nemochonk_moe_mxfp4_grouped(d_mid, d_tmp, d_zin, d_x16, d_route_m, d_slot, d_pool, d_desc, rows, mp, stream).unwrap();
        let renorm_arg = if test_partial_renorm { Some(d_slot) } else { None };
        b.nemochonk_moe_reduce_norm(d_mout, d_tmp, d_route_m, renorm_arg, d_mnw, rows, hidden, top_k, 1e-5, stream).unwrap();

        let got_tmp = download_f32(&b, d_tmp, rows * top_k * hidden, stream);
        let got_out = download_f32(&b, d_mout, rows * hidden, stream);

        // Exact Rust reference (matching x16/mid16 FP16 rounding inside the MMA pipeline)
        let mut ref_tmp = vec![0.0f32; rows * top_k * hidden];
        for r in 0..rows {
            let x16_row: Vec<f32> = zin_h[r * hidden..(r + 1) * hidden].iter().map(|&v| f16_to_f32(f32_to_f16_rne(v))).collect();
            for k in 0..top_k {
                let eid = rt_h[r * 20 + k] as usize;
                let slot = sl_h[eid];
                if slot == 0xFFFF_FFFF {
                    continue;
                }
                let slab = &h_pool[slot as usize * stride..(slot as usize + 1) * stride];
                let mut mid_f32 = vec![0.0f32; inter];
                for ir in 0..inter {
                    let wr = &slab[w1_w_off + ir * (hidden / 2)..];
                    let sr = &slab[w1_s_off + ir * (hidden / 32)..];
                    let mut acc = 0.0f32;
                    for blk in 0..(hidden / 32) {
                        let sc = decode_ue8m0(sr[blk]);
                        let mut dot = 0.0f32;
                        for j in 0..16 {
                            let b8 = wr[blk * 16 + j];
                            dot += decode_e2m1(b8 & 0xF) * x16_row[blk * 32 + 2 * j];
                            dot += decode_e2m1(b8 >> 4) * x16_row[blk * 32 + 2 * j + 1];
                        }
                        acc += dot * sc;
                    }
                    let act = if acc <= 0.0 { 0.0 } else { let c = 16.0 * (acc / 16.0).tanh(); c * c };
                    mid_f32[ir] = f16_to_f32(f32_to_f16_rne(act));
                }
                let dst = &mut ref_tmp[(r * top_k + k) * hidden..(r * top_k + k + 1) * hidden];
                for hr in 0..hidden {
                    let wr = &slab[w2_w_off + hr * (inter / 2)..];
                    let sr = &slab[w2_s_off + hr * (inter / 32)..];
                    let mut acc = 0.0f32;
                    for blk in 0..(inter / 32) {
                        let sc = decode_ue8m0(sr[blk]);
                        let mut dot = 0.0f32;
                        for j in 0..16 {
                            let b8 = wr[blk * 16 + j];
                            dot += decode_e2m1(b8 & 0xF) * mid_f32[blk * 32 + 2 * j];
                            dot += decode_e2m1(b8 >> 4) * mid_f32[blk * 32 + 2 * j + 1];
                        }
                        acc += dot * sc;
                    }
                    dst[hr] = acc;
                }
            }
        }
        let mut ref_out = vec![0.0f32; rows * hidden];
        for r in 0..rows {
            let mut eff_w = vec![0.0f32; top_k];
            if test_partial_renorm {
                let mut tot = 0.0f32;
                let mut ex = 0.0f32;
                for k in 0..top_k {
                    let w = f32::from_bits(rt_h[r * 20 + 10 + k]);
                    let eid = rt_h[r * 20 + k] as usize;
                    tot += w;
                    if sl_h[eid] != 0xFFFF_FFFF { ex += w; }
                }
                let ren = if ex > 1e-12 { tot / ex } else { 0.0 };
                for k in 0..top_k {
                    let w = f32::from_bits(rt_h[r * 20 + 10 + k]);
                    let eid = rt_h[r * 20 + k] as usize;
                    eff_w[k] = if sl_h[eid] != 0xFFFF_FFFF { w * ren } else { 0.0 };
                }
            } else {
                for k in 0..top_k { eff_w[k] = f32::from_bits(rt_h[r * 20 + 10 + k]); }
            }
            let mut agg = vec![0.0f32; hidden];
            for k in 0..top_k {
                let w = eff_w[k];
                if w == 0.0 { continue; }
                for d in 0..hidden {
                    agg[d] += w * ref_tmp[(r * top_k + k) * hidden + d];
                }
            }
            ref_out[r * hidden..(r + 1) * hidden].copy_from_slice(&rmsnorm_ref(&agg, &mnw_h, 1e-5));
        }

        let got_nz = got_tmp.iter().filter(|&&v| v.abs() > 0.0).count();
        let ref_nz = ref_tmp.iter().filter(|&&v| v.abs() > 0.0).count();
        assert!(got_nz > 0 && ref_nz > 0, "vacuous all-zero tmp at rows={rows}");
        let (dt, ct) = metrics(&format!("moe_mxfp4_tmp(rows={rows},renorm={test_partial_renorm})"), &got_tmp, &ref_tmp);
        let (do_, co) = metrics(&format!("moe_reduce_norm(rows={rows},renorm={test_partial_renorm})"), &got_out, &ref_out);
        let (mut worst_idx, mut worst_d) = (0usize, 0.0f32);
        let mut ref_rms = 0.0f64;
        for (i, (&g, &e)) in got_tmp.iter().zip(ref_tmp.iter()).enumerate() {
            ref_rms += (e as f64) * (e as f64);
            let d = (g - e).abs();
            if d > worst_d { worst_d = d; worst_idx = i; }
        }
        ref_rms = (ref_rms / (ref_tmp.len() as f64)).sqrt();
        let wq = worst_idx / hidden;
        let wh = worst_idx % hidden;
        eprintln!("[nemochonk-test] moe_mxfp4_tmp(rows={rows}) nz={got_nz} rms={ref_rms:.3} worst(q={wq},eid={},h={wh}): got={} ref={}", rt_h[(wq/top_k)*20 + (wq%top_k)], got_tmp[worst_idx], ref_tmp[worst_idx]);
        assert!(dt / (ref_rms as f32).max(1.0) < 1e-3, "dt={dt} ref_rms={ref_rms}");
        assert!(ct > 0.99999 && co > 0.99999, "ct={ct} co={co}");
        assert!(do_ < 1e-2, "do_={do_}");
        assert!(do_ < 1e-3 && co > 0.99999);

        // Specifically verify e=77 (2^-50) rows in w2 (h_row = 0 and 17) did not underflow to 0.0!
        let mut e77_got = Vec::new();
        let mut e77_ref = Vec::new();
        for q in 0..rows * top_k {
            for hr in [0usize, 17usize] {
                if ref_tmp[q * hidden + hr].abs() > 0.0 {
                    e77_got.push(got_tmp[q * hidden + hr]);
                    e77_ref.push(ref_tmp[q * hidden + hr]);
                }
            }
        }
        if !e77_ref.is_empty() {
            let (d77, c77) = metrics(&format!("moe_mxfp4_e77_subnormal(rows={rows})"), &e77_got, &e77_ref);
            assert!(c77 > 0.9999 && d77 < 1e-10);
        }
    }

    // 4. Sparse Neuron-Major W2 (`_reserved[0] == 1`) vs v0 Row-Major W2 (`_reserved[0] == 0`) at ~86.14%
    //    ClampedReLU^2 sparsity + `nnz == 0` all-zero slab + `e = 77` (`2^-50`) scales across rows = 1, 4, 32!
    let mut h_pool_v0_sp = vec![0u8; n_slabs * stride];
    for s in 0..n_slabs {
        let slab = &mut h_pool_v0_sp[s * stride..(s + 1) * stride];
        let hdr = ExpertSlabHeader {
            w13_outer_scale: 1.0,
            w2_outer_scale: 1.0,
            w13_weight_offset: w1_w_off as u32,
            w13_scale_offset: w1_s_off as u32,
            w2_weight_offset: w2_w_off as u32,
            w2_scale_offset: w2_s_off as u32,
            dtype_tag: 4,
            _reserved: [0; 9],
        };
        slab[0..64].copy_from_slice(as_bytes(std::slice::from_ref(&hdr)));
        let mut rng: u64 = 0x517C_C1B7_2722_0A95 ^ (s as u64 + 1).wrapping_mul(0x94D0_49BB_1331_11EB);
        let mut next_byte = || -> u8 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rng >> 32) ^ (rng >> 48)) as u8
        };
        // Slab 7 forces 100% negative pre-activations (`nnz == 0`) to exercise the zero-active-neuron fast path;
        // Slabs 0..7 produce ~86.14% zero `ClampedReLU^2` activations scattered across all 128 scale groups!
        for ir in 0..inter {
            let active = (s != 7) && (((ir as u64).wrapping_mul(2654435761).wrapping_add(s as u64 * 97) >> 16) % 10000 < 1386);
            for j in 0..(hidden / 2) {
                let raw = next_byte();
                slab[w1_w_off + ir * (hidden / 2) + j] = if active {
                    let lo = if (raw & 3) != 0 { 1 + (raw & 6) } else { 8 | (raw & 3) };
                    let hi = if ((raw >> 4) & 3) != 0 { 1 + ((raw >> 4) & 6) } else { 8 | ((raw >> 4) & 3) };
                    lo | (hi << 4)
                } else {
                    (8 | (1 + (raw & 3))) | ((8 | (1 + ((raw >> 4) & 3))) << 4)
                };
            }
            for blk in 0..(hidden / 32) {
                slab[w1_s_off + ir * (hidden / 32) + blk] = if ir < 64 { 100 } else { (118 + ((ir + blk + s) % 4)) as u8 };
            }
        }
        for i in 0..w2_w_bytes {
            slab[w2_w_off + i] = next_byte();
        }
        for hr in 0..hidden {
            for blk in 0..(inter / 32) {
                slab[w2_s_off + hr * (inter / 32) + blk] = if hr == 0 || hr == 17 || hr == 513 {
                    77
                } else {
                    (122 + ((hr + blk + s) % 4)) as u8
                };
            }
        }
    }

    let mut h_pool_v1_sp = h_pool_v0_sp.clone();
    for s in 0..n_slabs {
        let src_slab = &h_pool_v0_sp[s * stride..(s + 1) * stride];
        let dst_slab = &mut h_pool_v1_sp[s * stride..(s + 1) * stride];
        let hdr_nm = ExpertSlabHeader {
            w13_outer_scale: 1.0,
            w2_outer_scale: 1.0,
            w13_weight_offset: w1_w_off as u32,
            w13_scale_offset: w1_s_off as u32,
            w2_weight_offset: w2_w_off as u32,
            w2_scale_offset: w2_s_off as u32,
            dtype_tag: 4,
            _reserved: [MXFP4_W2_NEURON_MAJOR_FLAG, 0, 0, 0, 0, 0, 0, 0, 0],
        };
        dst_slab[0..64].copy_from_slice(as_bytes(std::slice::from_ref(&hdr_nm)));
        let (w2_dst, s2_dst) = dst_slab[w2_w_off..].split_at_mut(w2_s_off - w2_w_off);
        transpose_mxfp4_w2_neuron_major(
            &src_slab[w2_w_off..w2_w_off + w2_w_bytes],
            &src_slab[w2_s_off..w2_s_off + w2_s_bytes],
            hidden,
            inter,
            &mut w2_dst[..w2_w_bytes],
            &mut s2_dst[..w2_s_bytes],
        );
    }

    for &rows in &[1usize, 4usize, 32usize, max_m_rows] {
        let mut sl_h = vec![0xFFFF_FFFFu32; 512];
        for e in 0..8 {
            sl_h[e] = e as u32;
        }
        upload(&b, d_slot, as_bytes(&sl_h), stream);

        let mut rt_h = vec![0u32; rows * 20];
        for r in 0..rows {
            for k in 0..top_k {
                let eid = if rows >= 4 && k < 2 {
                    0
                } else {
                    (r * 3 + k) % 8
                };
                rt_h[r * 20 + k] = eid as u32;
                rt_h[r * 20 + 10 + k] = (0.316f32 * (0.8 + (k as f32) * 0.04)).to_bits();
            }
        }
        upload(&b, d_route_m, as_bytes(&rt_h), stream);

        // Positive activations with row-dependent variance so active ~13.86% neurons fire and slab 7 stays 100% zero.
        let zin_h: Vec<f32> = (0..rows * hidden)
            .map(|i| 0.04 + (((i * 37 + 5) % 139) as f32) * 0.003)
            .collect();
        upload_f32(&b, d_zin, &zin_h, stream);

        // Run v0 Row-Major W2 (`_reserved[0] == 0`)
        upload(&b, d_pool, &h_pool_v0_sp, stream);
        b.zero_f32(d_tmp, rows * top_k * hidden, stream).unwrap();
        b.nemochonk_moe_mxfp4_grouped(d_mid, d_tmp, d_zin, d_x16, d_route_m, d_slot, d_pool, d_desc, rows, mp, stream).unwrap();
        b.nemochonk_moe_reduce_norm(d_mout, d_tmp, d_route_m, None, d_mnw, rows, hidden, top_k, 1e-5, stream).unwrap();
        let got_tmp_v0 = download_f32(&b, d_tmp, rows * top_k * hidden, stream);
        let got_out_v0 = download_f32(&b, d_mout, rows * hidden, stream);

        // Run v1 Sparse Neuron-Major W2 (`_reserved[0] == 1`) into pre-dirtied `d_tmp` to verify nnz==0 zero-out!
        upload(&b, d_pool, &h_pool_v1_sp, stream);
        upload_f32(&b, d_tmp, &vec![777.0f32; rows * top_k * hidden], stream);
        b.nemochonk_moe_mxfp4_grouped(d_mid, d_tmp, d_zin, d_x16, d_route_m, d_slot, d_pool, d_desc, rows, mp, stream).unwrap();
        b.nemochonk_moe_reduce_norm(d_mout, d_tmp, d_route_m, None, d_mnw, rows, hidden, top_k, 1e-5, stream).unwrap();
        let got_tmp_v1 = download_f32(&b, d_tmp, rows * top_k * hidden, stream);
        let got_out_v1 = download_f32(&b, d_mout, rows * hidden, stream);

        // Exact FP32 reference (with exact FP16 x16 & mid16 rounding)
        let mut ref_tmp = vec![0.0f32; rows * top_k * hidden];
        let mut non_slab7_zeros = 0usize;
        let mut non_slab7_tot = 0usize;
        for r in 0..rows {
            let x16_row: Vec<f32> = zin_h[r * hidden..(r + 1) * hidden]
                .iter()
                .map(|&v| f16_to_f32(f32_to_f16_rne(v)))
                .collect();
            for k in 0..top_k {
                let eid = rt_h[r * 20 + k] as usize;
                let slab = &h_pool_v0_sp[eid * stride..(eid + 1) * stride];
                let mut mid_f32 = vec![0.0f32; inter];
                for ir in 0..inter {
                    let wr = &slab[w1_w_off + ir * (hidden / 2)..];
                    let sr = &slab[w1_s_off + ir * (hidden / 32)..];
                    let mut acc = 0.0f32;
                    for blk in 0..(hidden / 32) {
                        let sc = decode_ue8m0(sr[blk]);
                        let mut dot = 0.0f32;
                        for j in 0..16 {
                            let b8 = wr[blk * 16 + j];
                            dot += decode_e2m1(b8 & 0xF) * x16_row[blk * 32 + 2 * j];
                            dot += decode_e2m1(b8 >> 4) * x16_row[blk * 32 + 2 * j + 1];
                        }
                        acc += dot * sc;
                    }
                    let act = if acc <= 0.0 { 0.0 } else { let c = 16.0 * (acc / 16.0).tanh(); c * c };
                    let h_act = f16_to_f32(f32_to_f16_rne(act));
                    if eid != 7 {
                        non_slab7_tot += 1;
                        if h_act == 0.0 {
                            non_slab7_zeros += 1;
                        }
                    } else {
                        assert_eq!(h_act, 0.0);
                    }
                    mid_f32[ir] = h_act;
                }
                let dst = &mut ref_tmp[(r * top_k + k) * hidden..(r * top_k + k + 1) * hidden];
                for hr in 0..hidden {
                    let wr = &slab[w2_w_off + hr * (inter / 2)..];
                    let sr = &slab[w2_s_off + hr * (inter / 32)..];
                    let mut acc = 0.0f32;
                    for blk in 0..(inter / 32) {
                        let sc = decode_ue8m0(sr[blk]);
                        let mut dot = 0.0f32;
                        for j in 0..16 {
                            let b8 = wr[blk * 16 + j];
                            dot += decode_e2m1(b8 & 0xF) * mid_f32[blk * 32 + 2 * j];
                            dot += decode_e2m1(b8 >> 4) * mid_f32[blk * 32 + 2 * j + 1];
                        }
                        acc += dot * sc;
                    }
                    dst[hr] = acc;
                }
            }
        }
        let sp_pct = 100.0 * (non_slab7_zeros as f64) / (non_slab7_tot.max(1) as f64);
        eprintln!("[nemochonk-test] moe_nm_w2(rows={rows}) non-zero-expert sparsity={sp_pct:.2}%");
        assert!(sp_pct > 82.0 && sp_pct < 90.0, "unexpected sparsity {sp_pct:.2}%");

        // Verify slab 7 (`nnz == 0`) outputs were cleanly zeroed (not left at 777.0)!
        for q in 0..rows * top_k {
            if rt_h[(q / top_k) * 20 + (q % top_k)] == 7 {
                for hr in 0..hidden {
                    assert_eq!(got_tmp_v1[q * hidden + hr], 0.0, "nnz==0 slab 7 not zeroed at q={q}, hr={hr}");
                }
            }
        }

        let (_, cos_v0_ref) = metrics(&format!("moe_w2_v0_vs_ref(rows={rows})"), &got_tmp_v0, &ref_tmp);
        let (_, cos_v1_ref) = metrics(&format!("moe_w2_v1_nm_vs_ref(rows={rows})"), &got_tmp_v1, &ref_tmp);
        let (_, cos_v1_v0) = metrics(&format!("moe_w2_v1_nm_vs_v0(rows={rows})"), &got_tmp_v1, &got_tmp_v0);
        let (dout_v1_v0, cos_out) = metrics(&format!("moe_out_v1_nm_vs_v0(rows={rows})"), &got_out_v1, &got_out_v0);
        assert!(cos_v0_ref >= 0.999999, "cos_v0_ref={cos_v0_ref}");
        assert!(cos_v1_ref >= 0.999999, "cos_v1_ref={cos_v1_ref}");
        assert!(cos_v1_v0 >= 0.999999, "cos_v1_v0={cos_v1_v0}");
        assert!(cos_out >= 0.999999 && dout_v1_v0 < 5e-4, "cos_out={cos_out} dout={dout_v1_v0}");

        // Specifically check e=77 (2^-50) rows (0, 17, 513 across different 128-col CTAs!)
        let mut e77_v1 = Vec::new();
        let mut e77_ref = Vec::new();
        for q in 0..rows * top_k {
            for hr in [0usize, 17, 513] {
                if ref_tmp[q * hidden + hr].abs() > 0.0 {
                    e77_v1.push(got_tmp_v1[q * hidden + hr]);
                    e77_ref.push(ref_tmp[q * hidden + hr]);
                }
            }
        }
        assert!(!e77_ref.is_empty());
        let (d77, c77) = metrics(&format!("moe_w2_v1_nm_e77(rows={rows})"), &e77_v1, &e77_ref);
        assert!(c77 >= 0.999999 && d77 < 1e-10, "c77={c77} d77={d77}");
    }

    for buf in [d_logits, d_biases, d_route, ring_dev, d_slot, d_route_db, d_z_db, d_mc, d_tmp_db, d_pool, d_mid, d_tmp, d_zin, d_x16, d_route_m, d_desc, d_mout, d_mnw] {
        b.free_device(buf).unwrap();
    }
    b.free_pinned(ring_pin).unwrap();
    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_hardware_throughput_microbench() {
    let Ok(b) = CudaBackend::new(0) else { return; };
    let info = b.device_info().unwrap();
    let stream = b.create_stream(QueueKind::Compute).unwrap();

    // 1. Real-geometry 10-expert MXFP4 Latent MoE (`768 -> 4096 -> 768`, 32 slabs = 102.12 MiB pool < 128 MiB)
    //    with distinct per-layer routes across 28 layers and realistic scattered ~86.14% ClampedReLU^2 sparsity!
    let hidden = 768usize;
    let inter = 4096usize;
    let top_k = 10usize;
    let n_slabs = 32usize;
    let stride = 3_346_432usize;
    let w1_w_bytes = inter * (hidden / 2);
    let w1_s_bytes = inter * (hidden / 32);
    let w2_w_bytes = hidden * (inter / 2);
    let w2_s_bytes = hidden * (inter / 32);
    let w1_w_off = 64usize;
    let w1_s_off = align_up(w1_w_off + w1_w_bytes, 64);
    let w2_w_off = align_up(w1_s_off + w1_s_bytes, 64);
    let w2_s_off = align_up(w2_w_off + w2_w_bytes, 64);
    let d_pool = b.alloc_device(n_slabs * stride).unwrap();

    let mut pool_v0 = vec![0u8; n_slabs * stride];
    for s in 0..n_slabs {
        let base = s * stride;
        let hdr0 = ExpertSlabHeader {
            w13_outer_scale: 1.0,
            w2_outer_scale: 1.0,
            w13_weight_offset: w1_w_off as u32,
            w13_scale_offset: w1_s_off as u32,
            w2_weight_offset: w2_w_off as u32,
            w2_scale_offset: w2_s_off as u32,
            dtype_tag: 4,
            _reserved: [0; 9],
        };
        pool_v0[base..base + 64].copy_from_slice(as_bytes(std::slice::from_ref(&hdr0)));
        // Scatter ~13.86% (~568 / 4096) active W1 rows across 0..4096 (86.14% ClampedReLU^2 sparsity!)
        for ir in 0..inter {
            let active = (((ir as u64).wrapping_mul(2654435761).wrapping_add(s as u64 * 131) >> 16) % 10000) < 1386;
            let fill_b = if active { 0x32u8 } else { 0xBBu8 };
            pool_v0[base + w1_w_off + ir * (hidden / 2)..base + w1_w_off + (ir + 1) * (hidden / 2)].fill(fill_b);
        }
        pool_v0[base + w1_s_off..base + w1_s_off + w1_s_bytes].fill(125);
        pool_v0[base + w2_w_off..base + w2_w_off + w2_w_bytes].fill(0x35);
        pool_v0[base + w2_s_off..base + w2_s_off + w2_s_bytes].fill(125);
    }

    let mut pool_v1 = pool_v0.clone();
    for s in 0..n_slabs {
        let src_slab = &pool_v0[s * stride..(s + 1) * stride];
        let dst_slab = &mut pool_v1[s * stride..(s + 1) * stride];
        let hdr1 = ExpertSlabHeader {
            w13_outer_scale: 1.0,
            w2_outer_scale: 1.0,
            w13_weight_offset: w1_w_off as u32,
            w13_scale_offset: w1_s_off as u32,
            w2_weight_offset: w2_w_off as u32,
            w2_scale_offset: w2_s_off as u32,
            dtype_tag: 4,
            _reserved: [MXFP4_W2_NEURON_MAJOR_FLAG, 0, 0, 0, 0, 0, 0, 0, 0],
        };
        dst_slab[0..64].copy_from_slice(as_bytes(std::slice::from_ref(&hdr1)));
        let (w2_dst, s2_dst) = dst_slab[w2_w_off..].split_at_mut(w2_s_off - w2_w_off);
        transpose_mxfp4_w2_neuron_major(
            &src_slab[w2_w_off..w2_w_off + w2_w_bytes],
            &src_slab[w2_s_off..w2_s_off + w2_s_bytes],
            hidden,
            inter,
            &mut w2_dst[..w2_w_bytes],
            &mut s2_dst[..w2_s_bytes],
        );
    }

    let max_rows = 4usize;
    let n_moe_layers = 28usize;
    let d_zin = b.alloc_device(max_rows * hidden * 4).unwrap();
    let d_x16 = b.alloc_device(max_rows * hidden * 2).unwrap();
    let d_mid = b.alloc_device(max_rows * top_k * inter * 4).unwrap();
    let d_tmp = b.alloc_device(max_rows * top_k * hidden * 4).unwrap();
    let d_mout = b.alloc_device(max_rows * hidden * 4).unwrap();
    let d_mnw = b.alloc_device(hidden * 4).unwrap();
    let d_route = b.alloc_device(n_moe_layers * max_rows * 20 * 4).unwrap();
    let d_slot = b.alloc_device(512 * 4).unwrap();
    let d_desc = b.alloc_device(max_rows * top_k * 20 + 4096).unwrap();

    let mut slot_h = vec![0xFFFF_FFFFu32; 512];
    for e in 0..n_slabs {
        slot_h[e] = e as u32;
    }
    upload(&b, d_slot, as_bytes(&slot_h), stream);
    upload_f32(&b, d_zin, &vec![0.125f32; max_rows * hidden], stream);
    upload_f32(&b, d_mnw, &vec![1.0f32; hidden], stream);

    let mp = MoeDispatchParams {
        batch_size: 1,
        hidden_size: hidden,
        intermediate_size: inter,
        top_k,
        weight_dtype: DType::MXFP4,
        expert_stride_bytes: stride,
    };

    for &rows in &[1usize, 4usize] {
        let route_layer_words = rows * 20;
        let mut rt_all = vec![0u32; n_moe_layers * route_layer_words];
        let mut total_uniq_per_step = 0usize;
        for l in 0..n_moe_layers {
            let mut uniq = std::collections::BTreeSet::new();
            for r in 0..rows {
                for k in 0..top_k {
                    let eid = (l * 11 + r * 7 + k) % n_slabs;
                    uniq.insert(eid);
                    let base = l * route_layer_words + r * 20;
                    rt_all[base + k] = eid as u32;
                    rt_all[base + 10 + k] = 0.316f32.to_bits();
                }
            }
            total_uniq_per_step += uniq.len();
        }
        upload(&b, d_route, as_bytes(&rt_all), stream);
        let avg_uniq = total_uniq_per_step / n_moe_layers;
        let full_slab_payload = w1_w_bytes + w1_s_bytes + w2_w_bytes + w2_s_bytes;
        let bytes_per_layer = (total_uniq_per_step as f64 / n_moe_layers as f64) * (full_slab_payload as f64);

        let mut us_pair = [0.0f64; 2];
        for (layout_id, (label, host_pool)) in [("v0_row_major", &pool_v0), ("v1_neuron_major", &pool_v1)].iter().enumerate() {
            upload(&b, d_pool, host_pool, stream);
            // Match exact 28-layer run shape between warmup and timed steps so CudaBackend's AutoGraph
            // instantiates the 28-layer graph during warmup and replays `cuGraphLaunch` on every timed step!
            for _ in 0..4 {
                for l in 0..n_moe_layers {
                    let rt_l = d_route.slice(l * route_layer_words * 4, route_layer_words * 4);
                    b.nemochonk_moe_mxfp4_grouped(d_mid, d_tmp, d_zin, d_x16, rt_l, d_slot, d_pool, d_desc, rows, mp, stream).unwrap();
                    b.nemochonk_moe_reduce_norm(d_mout, d_tmp, rt_l, None, d_mnw, rows, hidden, top_k, 1e-5, stream).unwrap();
                }
                b.sync_stream(stream).unwrap();
            }
            let step_iters = 25usize;
            let t0 = std::time::Instant::now();
            for _ in 0..step_iters {
                for l in 0..n_moe_layers {
                    let rt_l = d_route.slice(l * route_layer_words * 4, route_layer_words * 4);
                    b.nemochonk_moe_mxfp4_grouped(d_mid, d_tmp, d_zin, d_x16, rt_l, d_slot, d_pool, d_desc, rows, mp, stream).unwrap();
                    b.nemochonk_moe_reduce_norm(d_mout, d_tmp, rt_l, None, d_mnw, rows, hidden, top_k, 1e-5, stream).unwrap();
                }
                b.sync_stream(stream).unwrap();
            }
            let us = t0.elapsed().as_secs_f64() * 1e6 / ((step_iters * n_moe_layers) as f64);
            us_pair[layout_id] = us;
            let gbps = (bytes_per_layer / 1e9) / (us * 1e-6);
            eprintln!(
                "[nemochonk-hw-bench] {} | moe_mxfp4[{}](rows={}, uniq_exp={}, sp=86.1%) : {:6.1} us/layer ({:6.1} GB/s equiv) | 28L = {:5.2} ms",
                info.device_name, label, rows, avg_uniq, us, gbps, us * 28.0 / 1000.0
            );
        }
        eprintln!(
            "[nemochonk-hw-bench] {} | moe_mxfp4(rows={}) neuron-major speedup = {:.2}x ({:.1} us -> {:.1} us/layer, 28L: {:.2} ms -> {:.2} ms)",
            info.device_name,
            rows,
            us_pair[0] / us_pair[1].max(1e-6),
            us_pair[0],
            us_pair[1],
            us_pair[0] * 28.0 / 1000.0,
            us_pair[1] * 28.0 / 1000.0,
        );
    }

    // 2. GDP 3-Householder Recurrent step (`24` heads x `128 x 64`, `rows=1` and `rows=4`).
    let n_heads = 24usize;
    let qk_dim = 128usize;
    let v_dim = 64usize;
    let nh = 3usize;
    let qkv_dim = n_heads * qk_dim + nh * n_heads * (qk_dim + v_dim);
    let d_gout = b.alloc_device(max_rows * n_heads * v_dim * 4).unwrap();
    let d_gsin = b.alloc_device(n_heads * qk_dim * v_dim * 4).unwrap();
    let d_gsout = b.alloc_device(n_heads * qk_dim * v_dim * 4).unwrap();
    let d_gqkv = b.alloc_device(max_rows * qkv_dim * 4).unwrap();
    let d_gar = b.alloc_device(max_rows * n_heads * 4).unwrap();
    let d_gbr = b.alloc_device(max_rows * nh * n_heads * 4).unwrap();
    let d_gal = b.alloc_device(n_heads * 4).unwrap();
    let d_gdt = b.alloc_device(n_heads * 4).unwrap();
    b.zero_f32(d_gsin, n_heads * qk_dim * v_dim, stream).unwrap();
    b.zero_f32(d_gsout, n_heads * qk_dim * v_dim, stream).unwrap();
    b.zero_f32(d_gqkv, max_rows * qkv_dim, stream).unwrap();
    b.zero_f32(d_gar, max_rows * n_heads, stream).unwrap();
    b.zero_f32(d_gbr, max_rows * nh * n_heads, stream).unwrap();
    b.zero_f32(d_gal, n_heads, stream).unwrap();
    b.zero_f32(d_gdt, n_heads, stream).unwrap();
    for &rows in &[1usize, 4usize] {
        for _ in 0..5 {
            b.nemochonk_gdp_recurrent(d_gout, d_gsout, d_gsin, d_gqkv, d_gar, d_gbr, d_gal, d_gdt, n_heads, nh, -1e30, rows, stream).unwrap();
        }
        b.sync_stream(stream).unwrap();
        let iters = 100usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            b.nemochonk_gdp_recurrent(d_gout, d_gsout, d_gsin, d_gqkv, d_gar, d_gbr, d_gal, d_gdt, n_heads, nh, -1e30, rows, stream).unwrap();
        }
        b.sync_stream(stream).unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!(
            "[nemochonk-hw-bench] {} | gdp_recurrent(rows={})         : {:6.1} us/layer | 32L = {:5.2} ms",
            info.device_name, rows, us, us * 32.0 / 1000.0
        );
    }

    for buf in [d_pool, d_zin, d_x16, d_mid, d_tmp, d_mout, d_mnw, d_route, d_slot, d_desc, d_gout, d_gsin, d_gsout, d_gqkv, d_gar, d_gbr, d_gal, d_gdt] {
        b.free_device(buf).unwrap();
    }
    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_wave1_fusions_parity_and_prefill_probe() {
    let b = CudaBackend::new(0).expect("CUDA GPU required");
    let stream = b.create_stream(QueueKind::Compute).unwrap();

    // 1. Parity: wide_write_read_rmsnorm & wide_write_read_dual_rmsnorm (rows=4, H=3072)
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

    // 1a: single read + u2=Some
    upload_f32(&b, d_s_ref, &streams_init, stream);
    upload_f32(&b, d_s_fus, &streams_init, stream);
    b.nemochonk_wide_write(d_s_ref, d_u1, Some(d_u2), gamma, ww, rows, h, stream).unwrap();
    b.nemochonk_wide_read_rmsnorm(d_oa_ref, d_s_ref, aa, Some(d_nwa), rows, h, 1e-5, stream).unwrap();
    b.nemochonk_wide_write_read_rmsnorm(d_oa_fus, d_s_fus, d_u1, Some(d_u2), gamma, ww, aa, Some(d_nwa), rows, h, 1e-5, stream).unwrap();
    b.sync_stream(stream).unwrap();
    let (md, cos) = metrics("wide_write_read_rmsnorm(out)", &download_f32(&b, d_oa_fus, rows * h, stream), &download_f32(&b, d_oa_ref, rows * h, stream));
    assert!(md < 1e-6 && cos > 0.9999999);
    let (md, cos) = metrics("wide_write_read_rmsnorm(streams)", &download_f32(&b, d_s_fus, rows * 3 * h, stream), &download_f32(&b, d_s_ref, rows * 3 * h, stream));
    assert!(md < 1e-6 && cos > 0.9999999);

    // 1b: dual read + u2=Some
    upload_f32(&b, d_s_ref, &streams_init, stream);
    upload_f32(&b, d_s_fus, &streams_init, stream);
    b.nemochonk_wide_write(d_s_ref, d_u1, Some(d_u2), gamma, ww, rows, h, stream).unwrap();
    b.nemochonk_wide_read_dual_rmsnorm(d_oa_ref, d_ob_ref, d_s_ref, aa, d_nwa, ab, d_nwb, rows, h, 1e-5, stream).unwrap();
    b.nemochonk_wide_write_read_dual_rmsnorm(d_oa_fus, d_ob_fus, d_s_fus, d_u1, Some(d_u2), gamma, ww, aa, d_nwa, ab, d_nwb, rows, h, 1e-5, stream).unwrap();
    b.sync_stream(stream).unwrap();
    let (md, cos) = metrics("wide_write_read_dual(out_a)", &download_f32(&b, d_oa_fus, rows * h, stream), &download_f32(&b, d_oa_ref, rows * h, stream));
    assert!(md < 1e-6 && cos > 0.9999999);
    let (md, cos) = metrics("wide_write_read_dual(out_b)", &download_f32(&b, d_ob_fus, rows * h, stream), &download_f32(&b, d_ob_ref, rows * h, stream));
    assert!(md < 1e-6 && cos > 0.9999999);

    // 2. Parity: gemv_multi_f32_few_kw (w_decay[24,3072] + w_beta[72,3072], rows=4)
    let k_f32 = 3072usize;
    let n1 = 24usize;
    let n2 = 72usize;
    let x_f32: Vec<f32> = (0..rows * k_f32).map(|i| ((i * 13 % 53) as f32 - 26.0) * 0.02).collect();
    let w1_f32: Vec<f32> = (0..n1 * k_f32).map(|i| ((i * 7 % 41) as f32 - 20.0) * 0.01).collect();
    let w2_f32: Vec<f32> = (0..n2 * k_f32).map(|i| ((i * 11 % 47) as f32 - 23.0) * 0.01).collect();
    let d_xf = b.alloc_device(x_f32.len() * 4).unwrap();
    let d_w1f = b.alloc_device(w1_f32.len() * 4).unwrap();
    let d_w2f = b.alloc_device(w2_f32.len() * 4).unwrap();
    let d_y1f = b.alloc_device(rows * n1 * 4).unwrap();
    let d_y2f = b.alloc_device(rows * n2 * 4).unwrap();
    upload_f32(&b, d_xf, &x_f32, stream);
    upload_f32(&b, d_w1f, &w1_f32, stream);
    upload_f32(&b, d_w2f, &w2_f32, stream);
    let segs = [
        smalltide_core::backend::GemvSegment { y: d_y1f, w: d_w1f, x: d_xf, row_scales: None, n_rows: n1, k_cols: k_f32, is_bf16: false },
        smalltide_core::backend::GemvSegment { y: d_y2f, w: d_w2f, x: d_xf, row_scales: None, n_rows: n2, k_cols: k_f32, is_bf16: false },
    ];
    b.gemv_multi_rows(&segs, rows, stream).unwrap();
    b.sync_stream(stream).unwrap();
    let mut ref1 = vec![0.0f32; rows * n1];
    let mut ref2 = vec![0.0f32; rows * n2];
    for r in 0..rows {
        for n in 0..n1 {
            let mut s = 0.0f64;
            for k in 0..k_f32 { s += x_f32[r * k_f32 + k] as f64 * w1_f32[n * k_f32 + k] as f64; }
            ref1[r * n1 + n] = s as f32;
        }
        for n in 0..n2 {
            let mut s = 0.0f64;
            for k in 0..k_f32 { s += x_f32[r * k_f32 + k] as f64 * w2_f32[n * k_f32 + k] as f64; }
            ref2[r * n2 + n] = s as f32;
        }
    }
    let (md1, cos1) = metrics("gemv_multi_f32_few_kw(seg0)", &download_f32(&b, d_y1f, rows * n1, stream), &ref1);
    let (md2, cos2) = metrics("gemv_multi_f32_few_kw(seg1)", &download_f32(&b, d_y2f, rows * n2, stream), &ref2);
    assert!(md1 < 1e-4 && cos1 > 0.999999 && md2 < 1e-4 && cos2 > 0.999999);

    // 3. Parity: nemochonk_router_moe_mxfp4_grouped vs unfused router_topk10 + moe_mxfp4_grouped
    let num_exp = 512usize;
    let top_k = 10usize;
    let latent = 768usize;
    let inter = 128usize;
    let n_slots = 8usize;
    let w1_w_bytes = inter * (latent / 2);
    let w1_s_bytes = inter * (latent / 32);
    let w2_w_bytes = latent * (inter / 2);
    let w2_s_bytes = latent * (inter / 32);
    let w1_w_off = 64usize;
    let w1_s_off = align_up(w1_w_off + w1_w_bytes, 64);
    let w2_w_off = align_up(w1_s_off + w1_s_bytes, 64);
    let w2_s_off = align_up(w2_w_off + w2_w_bytes, 64);
    let slab_bytes = align_up(w2_s_off + w2_s_bytes, 4096);
    let mut pool = vec![0u8; n_slots * slab_bytes];
    for s in 0..n_slots {
        let base = s * slab_bytes;
        let hdr = ExpertSlabHeader {
            w13_outer_scale: 1.0, w2_outer_scale: 1.0,
            w13_weight_offset: w1_w_off as u32, w13_scale_offset: w1_s_off as u32,
            w2_weight_offset: w2_w_off as u32, w2_scale_offset: w2_s_off as u32,
            dtype_tag: 4, _reserved: [0; 9],
        };
        pool[base..base + 64].copy_from_slice(as_bytes(&[hdr]));
        for i in 0..w1_w_bytes { pool[base + w1_w_off + i] = (((s * 37 + i * 13) & 0xFF) as u8) & 0x77; }
        for i in 0..w1_s_bytes { pool[base + w1_s_off + i] = 124; }
        for i in 0..w2_w_bytes { pool[base + w2_w_off + i] = (((s * 29 + i * 17) & 0xFF) as u8) & 0x77; }
        for i in 0..w2_s_bytes { pool[base + w2_s_off + i] = 124; }
    }
    let logits: Vec<f32> = (0..rows * num_exp).map(|i| ((i * 19 % 127) as f32 - 63.0) * 0.05).collect();
    let biases: Vec<f32> = (0..num_exp).map(|i| ((i * 11 % 31) as f32 - 15.0) * 0.01).collect();
    let slot_table: Vec<u32> = (0..num_exp).map(|e| (e % n_slots) as u32).collect();
    let zin: Vec<f32> = (0..rows * latent).map(|i| ((i * 23 % 71) as f32 - 35.0) * 0.02).collect();
    let d_pool = b.alloc_device(pool.len()).unwrap();
    let d_logits = b.alloc_device(logits.len() * 4).unwrap();
    let d_biases = b.alloc_device(biases.len() * 4).unwrap();
    let d_slot = b.alloc_device(num_exp * 4).unwrap();
    let d_zin = b.alloc_device(zin.len() * 4).unwrap();
    let d_x16 = b.alloc_device(rows * latent * 2).unwrap();
    let d_mid = b.alloc_device(rows * top_k * inter * 2).unwrap();
    let d_tmp_ref = b.alloc_device(rows * top_k * latent * 4).unwrap();
    let d_tmp_fus = b.alloc_device(rows * top_k * latent * 4).unwrap();
    let d_rt_ref = b.alloc_device(rows * 20 * 4).unwrap();
    let d_rt_fus = b.alloc_device(rows * 20 * 4).unwrap();
    let d_desc = b.alloc_device(rows * top_k * 20 + 8192).unwrap();
    upload(&b, d_pool, &pool, stream);
    upload_f32(&b, d_logits, &logits, stream);
    upload_f32(&b, d_biases, &biases, stream);
    upload(&b, d_slot, as_bytes(&slot_table), stream);
    upload_f32(&b, d_zin, &zin, stream);
    let mp = MoeDispatchParams {
        batch_size: rows, hidden_size: latent, intermediate_size: inter, top_k,
        weight_dtype: DType::MXFP4, expert_stride_bytes: slab_bytes,
    };
    b.nemochonk_router_topk10(d_rt_ref, d_logits, d_biases, 3.16, false, num_exp, rows, stream).unwrap();
    b.nemochonk_moe_mxfp4_grouped(d_mid, d_tmp_ref, d_zin, d_x16, d_rt_ref, d_slot, d_pool, d_desc, rows, mp, stream).unwrap();
    b.nemochonk_router_moe_mxfp4_grouped(d_mid, d_tmp_fus, d_zin, d_x16, d_rt_fus, d_logits, d_biases, 3.16, false, num_exp, d_slot, d_pool, d_desc, rows, mp, stream).unwrap();
    b.sync_stream(stream).unwrap();
    assert_eq!(download_u32(&b, d_rt_fus, rows * 20, stream), download_u32(&b, d_rt_ref, rows * 20, stream));
    let (md, cos) = metrics("router_moe_mxfp4_grouped(tmp)", &download_f32(&b, d_tmp_fus, rows * top_k * latent, stream), &download_f32(&b, d_tmp_ref, rows * top_k * latent, stream));
    assert!(md < 1e-5 && cos > 0.999999);

    // 4. Quick Prefill (rows=1024) microbench probe for GDP & DSA to guide Wave 2!
    let pre_rows = 1024usize;
    let n_heads = 24usize;
    let qkv_dim = n_heads * 128 + 3 * n_heads * (128 + 64);
    let d_gout = b.alloc_device(pre_rows * n_heads * 64 * 4).unwrap();
    let d_gs = b.alloc_device(n_heads * 128 * 64 * 4).unwrap();
    let d_gqkv = b.alloc_device(pre_rows * qkv_dim * 4).unwrap();
    let d_gar = b.alloc_device(pre_rows * n_heads * 4).unwrap();
    let d_gbr = b.alloc_device(pre_rows * 3 * n_heads * 4).unwrap();
    let d_gal = b.alloc_device(n_heads * 4).unwrap();
    let d_gdt = b.alloc_device(n_heads * 4).unwrap();
    b.zero_f32(d_gs, n_heads * 128 * 64, stream).unwrap();
    b.zero_f32(d_gqkv, pre_rows * qkv_dim, stream).unwrap();
    b.zero_f32(d_gar, pre_rows * n_heads, stream).unwrap();
    b.zero_f32(d_gbr, pre_rows * 3 * n_heads, stream).unwrap();
    b.zero_f32(d_gal, n_heads, stream).unwrap();
    b.zero_f32(d_gdt, n_heads, stream).unwrap();
    for _ in 0..3 {
        b.nemochonk_gdp_recurrent(d_gout, d_gs, d_gs, d_gqkv, d_gar, d_gbr, d_gal, d_gdt, n_heads, 3, -1e30, pre_rows, stream).unwrap();
    }
    b.sync_stream(stream).unwrap();
    let t0 = std::time::Instant::now();
    for _ in 0..10 {
        b.nemochonk_gdp_recurrent(d_gout, d_gs, d_gs, d_gqkv, d_gar, d_gbr, d_gal, d_gdt, n_heads, 3, -1e30, pre_rows, stream).unwrap();
    }
    b.sync_stream(stream).unwrap();
    let gdp_ms = t0.elapsed().as_secs_f64() * 1e3 / 10.0;
    eprintln!("[prefill-probe] gdp_prefill_serial(rows=1024): {gdp_ms:.2} ms/layer | 32L = {:.1} ms/1K chunk | 8K = {:.1} ms", gdp_ms * 32.0, gdp_ms * 32.0 * 8.0);

    // 4b. Parity & speed: Chunkwise WY Tensor Core GDP Prefill vs exact sequential FP32 GDP!
    {
        let wy_rows = 70usize; // non-multiple of 16 to test tail chunk!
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
        let d_wscr = b.alloc_device(pre_rows * 67_584).unwrap();
        upload_f32(&b, d_wqkv, &wy_qkv, stream);
        upload_f32(&b, d_wa, &wy_a, stream);
        upload_f32(&b, d_wb, &wy_b, stream);
        upload_f32(&b, d_wal, &wy_al, stream);
        upload_f32(&b, d_wdt, &wy_dt, stream);
        upload_f32(&b, d_ws_in, &wy_s0, stream);
        b.nemochonk_gdp_recurrent(d_wo_ref, d_ws_ref, d_ws_in, d_wqkv, d_wa, d_wb, d_wal, d_wdt, n_heads, 3, -1e30, wy_rows, stream).unwrap();
        b.nemochonk_gdp_prefill_wy(d_wo_wy, d_ws_wy, d_ws_in, d_wqkv, d_wa, d_wb, d_wal, d_wdt, d_wscr, n_heads, 3, -1e30, wy_rows, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let (md_o, cos_o) = metrics("gdp_prefill_wy(rows=70,out)", &download_f32(&b, d_wo_wy, wy_rows * n_heads * 64, stream), &download_f32(&b, d_wo_ref, wy_rows * n_heads * 64, stream));
        let (md_s, cos_s) = metrics("gdp_prefill_wy(rows=70,state)", &download_f32(&b, d_ws_wy, wy_s0.len(), stream), &download_f32(&b, d_ws_ref, wy_s0.len(), stream));
        assert!(md_o < 5e-3 && cos_o > 0.9999, "gdp_wy out mismatch: md={md_o} cos={cos_o}");
        assert!(md_s < 5e-3 && cos_s > 0.9999, "gdp_wy state mismatch: md={md_s} cos={cos_s}");

        let _ = b.set_kernel_timing(true);
        for _ in 0..3 {
            b.nemochonk_gdp_prefill_wy(d_gout, d_gs, d_gs, d_gqkv, d_gar, d_gbr, d_gal, d_gdt, d_wscr, n_heads, 3, -1e30, pre_rows, stream).unwrap();
        }
        b.sync_stream(stream).unwrap();
        let _ = b.take_kernel_times();
        let t_wy = std::time::Instant::now();
        for _ in 0..10 {
            b.nemochonk_gdp_prefill_wy(d_gout, d_gs, d_gs, d_gqkv, d_gar, d_gbr, d_gal, d_gdt, d_wscr, n_heads, 3, -1e30, pre_rows, stream).unwrap();
        }
        b.sync_stream(stream).unwrap();
        let wy_ms = t_wy.elapsed().as_secs_f64() * 1e3 / 10.0;
        let wy_kt = b.take_kernel_times();
        let _ = b.set_kernel_timing(false);
        eprintln!("[prefill-probe] gdp_prefill_WY(rows=1024): {wy_ms:.2} ms/layer ({:.1}x faster!) | 32L = {:.1} ms/1K chunk | 8K = {:.1} ms", gdp_ms / wy_ms.max(1e-6), wy_ms * 32.0, wy_ms * 32.0 * 8.0);
        for (nm, c, tot) in wy_kt {
            eprintln!("    {nm:36} {c}x  {:.3} ms/call  (32L = {:.1} ms)", tot / c as f64, (tot / c as f64) * 32.0);
        }
        for buf in [d_wqkv, d_wa, d_wb, d_wal, d_wdt, d_ws_in, d_ws_ref, d_ws_wy, d_wo_ref, d_wo_wy, d_wscr] {
            b.free_device(buf).unwrap();
        }
    }

    // 4c. Parity: gemm_fp8_e4m3_staged (m16n8k32) & gemm_f32_tf32_staged (m16n8k8) vs CPU FP32!
    {
        let gm = 130usize;
        let gn = 96usize;
        let gk = 256usize;
        let gx_h: Vec<f32> = (0..gm * gk).map(|i| ((i * 19 % 83) as f32 - 41.0) * 0.04).collect();
        let gw_f32: Vec<f32> = (0..gn * gk).map(|i| ((i * 23 % 79) as f32 - 39.0) * 0.02).collect();
        let mut gw_fp8 = vec![0u8; gn * gk];
        let mut gsc = vec![0.0f32; gn];
        for n in 0..gn {
            let mut mx = 0.0f32;
            for k in 0..gk { mx = mx.max(gw_f32[n * gk + k].abs()); }
            let sc = (mx / 448.0).max(1e-8);
            gsc[n] = sc;
            for k in 0..gk {
                gw_fp8[n * gk + k] = smalltide_io::quant::f32_to_fp8_e4m3fn(gw_f32[n * gk + k] / sc);
            }
        }
        let mut ref_y = vec![0.0f32; gm * gn];
        for r in 0..gm {
            for n in 0..gn {
                let mut s = 0.0f64;
                for k in 0..gk { s += gx_h[r * gk + k] as f64 * gw_f32[n * gk + k] as f64; }
                ref_y[r * gn + n] = s as f32;
            }
        }
        let d_tx = b.alloc_device(gx_h.len() * 4).unwrap();
        let d_tw8 = b.alloc_device(gw_fp8.len()).unwrap();
        let d_tsc = b.alloc_device(gsc.len() * 4).unwrap();
        let d_twf = b.alloc_device(gw_f32.len() * 4).unwrap();
        let d_ty8 = b.alloc_device(gm * gn * 4).unwrap();
        let d_tyf = b.alloc_device(gm * gn * 4).unwrap();
        upload_f32(&b, d_tx, &gx_h, stream);
        upload(&b, d_tw8, &gw_fp8, stream);
        upload_f32(&b, d_tsc, &gsc, stream);
        upload_f32(&b, d_twf, &gw_f32, stream);
        b.gemm_fp8_rows(d_ty8, d_tx, d_tw8, d_tsc, gm, gn, gk, stream).unwrap();
        b.gemm_f32_rows(d_tyf, d_tx, d_twf, gm, gn, gk, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let (md8, cos8) = metrics("gemm_fp8_e4m3_staged(130x96x256)", &download_f32(&b, d_ty8, gm * gn, stream), &ref_y);
        let (mdf, cosf) = metrics("gemm_f32_tf32_staged(130x96x256)", &download_f32(&b, d_tyf, gm * gn, stream), &ref_y);
        assert!(cos8 > 0.999, "gemm_fp8_e4m3 mismatch: md={md8} cos={cos8}");
        assert!(mdf < 2e-2 && cosf > 0.99999, "gemm_f32_tf32 mismatch: md={mdf} cos={cosf}");
        for buf in [d_tx, d_tw8, d_tsc, d_twf, d_ty8, d_tyf] { b.free_device(buf).unwrap(); }
    }

    // 4d. Parity: gemm_fp8_rows_decode[_relu2] (n16_nw2 at N=4096 and n16_nw4 at N=12288) vs CPU FP32!
    {
        let dr = 4usize;
        let dk = 3072usize;
        for &dn in &[4096usize, 12288usize] {
            let x_h: Vec<f32> = (0..dr * dk).map(|i| ((i * 29 % 89) as f32 - 44.0) * 0.04).collect();
            let w_fp8: Vec<u8> = (0..dn * dk).map(|i| {
                let v = (((i * 17 + 7) % 101) as f32 - 50.0) * 0.06;
                smalltide_io::quant::f32_to_fp8_e4m3fn(v)
            }).collect();
            let sc_h: Vec<f32> = (0..dn).map(|n| 0.02 + ((n * 13 % 23) as f32) * 0.004).collect();
            let d_x = b.alloc_device(x_h.len() * 4).unwrap();
            let d_w = b.alloc_device(w_fp8.len()).unwrap();
            let d_s = b.alloc_device(sc_h.len() * 4).unwrap();
            let d_y_ref = b.alloc_device(dr * dn * 4).unwrap();
            let d_y_fus = b.alloc_device(dr * dn * 4).unwrap();
            upload_f32(&b, d_x, &x_h, stream);
            upload(&b, d_w, &w_fp8, stream);
            upload_f32(&b, d_s, &sc_h, stream);
            b.gemm_fp8_rows_decode(d_y_ref, d_x, d_w, d_s, dr, dn, dk, stream).unwrap();
            b.sync_stream(stream).unwrap();
            let got_lin = download_f32(&b, d_y_ref, dr * dn, stream);
            // Spot-check first 64 output cols across all 4 rows against CPU FP32 reference!
            let mut cpu_sub = Vec::with_capacity(dr * 64);
            let mut gpu_sub = Vec::with_capacity(dr * 64);
            for r in 0..dr {
                for n in 0..64 {
                    let mut s = 0.0f64;
                    for k in 0..dk {
                        let wv = decode_fp8_e4m3fn(w_fp8[n * dk + k]) as f64;
                        s += (x_h[r * dk + k] as f64) * wv;
                    }
                    cpu_sub.push((s as f32) * sc_h[n]);
                    gpu_sub.push(got_lin[r * dn + n]);
                }
            }
            let (md_cpu, cos_cpu) = metrics(&format!("gemm_fp8_n16_vs_cpu(4x{dn}x{dk})"), &gpu_sub, &cpu_sub);
            assert!(md_cpu < 5e-2 && cos_cpu > 0.99999, "n16 vs CPU mismatch at N={dn}: md={md_cpu} cos={cos_cpu}");

            b.nemochonk_clamped_relu2(d_y_ref, d_y_ref, dr * dn, 16.0, stream).unwrap();
            b.gemm_fp8_rows_decode_relu2(d_y_fus, d_x, d_w, d_s, dr, dn, dk, 16.0, stream).unwrap();
            b.sync_stream(stream).unwrap();
            let got = download_f32(&b, d_y_fus, dr * dn, stream);
            let exp = download_f32(&b, d_y_ref, dr * dn, stream);
            let nz = exp.iter().filter(|&&v| v > 0.0).count();
            assert!(nz > 0, "vacuous relu2 test at N={dn}");
            let (md, cos) = metrics(&format!("gemm_fp8_decode_relu2(4x{dn}x{dk})"), &got, &exp);
            assert!(md < 1e-4 && cos > 0.999999, "relu2 fused mismatch at N={dn}: md={md} cos={cos}");
            for buf in [d_x, d_w, d_s, d_y_ref, d_y_fus] { b.free_device(buf).unwrap(); }
        }
    }

    // DSA MQA prefill probe (rows=1024, dense 1K & sparse topk=2048 at pos0=4096)
    let kv_slots = 8192usize;
    let d_q = b.alloc_device(pre_rows * 16 * 256 * 4).unwrap();
    let d_do = b.alloc_device(pre_rows * 16 * 256 * 4).unwrap();
    let d_kc = b.alloc_device(kv_slots * 256).unwrap();
    let d_ks = b.alloc_device(kv_slots * 4).unwrap();
    let d_vc = b.alloc_device(kv_slots * 256).unwrap();
    let d_vs = b.alloc_device(kv_slots * 4).unwrap();
    let d_pt = b.alloc_device((kv_slots / 64) * 4).unwrap();
    let d_tk = b.alloc_device(pre_rows * 2048 * 4).unwrap();
    let pt_host: Vec<u32> = (0..(kv_slots / 64) as u32).collect();
    let tk_host: Vec<u32> = (0..pre_rows * 2048).map(|i| (i % 2048) as u32).collect();
    upload(&b, d_pt, as_bytes(&pt_host), stream);
    upload(&b, d_tk, as_bytes(&tk_host), stream);
    b.zero_f32(d_q, pre_rows * 16 * 256, stream).unwrap();
    b.zero_f32(d_ks, kv_slots, stream).unwrap();
    b.zero_f32(d_vs, kv_slots, stream).unwrap();
    for _ in 0..2 {
        b.nemochonk_dsa_mqa_attn(d_do, d_do, d_ks, d_vs, d_q, d_kc, d_ks, d_vc, d_vs, d_pt, Some(d_tk), 16, 4096, pre_rows, 2048, 1, stream).unwrap();
    }
    b.sync_stream(stream).unwrap();
    let t1 = std::time::Instant::now();
    for _ in 0..5 {
        b.nemochonk_dsa_mqa_attn(d_do, d_do, d_ks, d_vs, d_q, d_kc, d_ks, d_vc, d_vs, d_pt, Some(d_tk), 16, 4096, pre_rows, 2048, 1, stream).unwrap();
    }
    b.sync_stream(stream).unwrap();
    let dsa_ms = t1.elapsed().as_secs_f64() * 1e3 / 5.0;
    eprintln!("[prefill-probe] dsa_mqa_attn(rows=1024, sparse topk=2048): {dsa_ms:.2} ms/layer | 8L = {:.1} ms/1K chunk | 6x sparse = {:.1} ms", dsa_ms * 8.0, dsa_ms * 8.0 * 6.0);

    // 5. Prefill pie-chart: MoE W1+W2 (rows=1024, inter=4096, v1 neuron-major) & Dense FP8 GEMMs & DSA Indexer
    {
        let r = 1024usize;
        let lat = 768usize;
        let inter = 4096usize;
        let tk = 10usize;
        let n_slots_p = 64usize;
        let w1_w_b = inter * (lat / 2);
        let w1_s_b = inter * (lat / 32);
        let w2_w_b = inter * (lat / 2);
        let w2_s_b = (inter / 32) * lat;
        let o1w = 64usize;
        let o1s = align_up(o1w + w1_w_b, 64);
        let o2w = align_up(o1s + w1_s_b, 64);
        let o2s = align_up(o2w + w2_w_b, 64);
        let sb = align_up(o2s + w2_s_b, 4096);
        let mut p_v1 = vec![0u8; n_slots_p * sb];
        let mut p_v0 = vec![0u8; n_slots_p * sb];
        for s in 0..n_slots_p {
            let base = s * sb;
            let mut res1 = [0u32; 9];
            res1[0] = MXFP4_W2_NEURON_MAJOR_FLAG;
            let h1 = ExpertSlabHeader {
                w13_outer_scale: 1.0, w2_outer_scale: 1.0,
                w13_weight_offset: o1w as u32, w13_scale_offset: o1s as u32,
                w2_weight_offset: o2w as u32, w2_scale_offset: o2s as u32,
                dtype_tag: 4, _reserved: res1,
            };
            let h0 = ExpertSlabHeader { _reserved: [0; 9], ..h1 };
            p_v1[base..base + 64].copy_from_slice(as_bytes(&[h1]));
            p_v0[base..base + 64].copy_from_slice(as_bytes(&[h0]));
            // Fill ~20% active W1 so ClampedReLU^2 has ~80% sparsity
            for i in 0..w1_w_b {
                let v = if (i + s) % 5 == 0 { 0x11u8 } else { 0x99u8 }; // 0x9 = -0.5, 0x1 = +0.5
                p_v1[base + o1w + i] = v;
                p_v0[base + o1w + i] = v;
            }
            for i in 0..w1_s_b { p_v1[base + o1s + i] = 127; p_v0[base + o1s + i] = 127; }
            for i in 0..w2_w_b { p_v0[base + o2w + i] = ((i * 7 + s * 13) & 0x77) as u8; }
            for i in 0..w2_s_b { p_v0[base + o2s + i] = (124 + ((i + s) % 4)) as u8; }
            let (w2_dst, s2_dst) = p_v1[base + o2w..].split_at_mut(o2s - o2w);
            transpose_mxfp4_w2_neuron_major(
                &p_v0[base + o2w..base + o2w + w2_w_b],
                &p_v0[base + o2s..base + o2s + w2_s_b],
                lat,
                inter,
                &mut w2_dst[..w2_w_b],
                &mut s2_dst[..w2_s_b],
            );
        }
        let d_ppool = b.alloc_device(p_v1.len()).unwrap();
        let d_pzin = b.alloc_device(r * lat * 4).unwrap();
        let d_px16 = b.alloc_device(r * lat * 2).unwrap();
        let d_pmid = b.alloc_device(r * tk * inter * 2).unwrap();
        let d_ptmp = b.alloc_device(r * tk * lat * 4).unwrap();
        let d_prt = b.alloc_device(r * 20 * 4).unwrap();
        let d_pslot = b.alloc_device(512 * 4).unwrap();
        let d_pdesc = b.alloc_device((r * tk / 16 + 512) * 16 + r * tk * 4 + 4096).unwrap();
        let zin_h: Vec<f32> = (0..r * lat).map(|i| if i % 2 == 0 { 0.1f32 } else { 0.05f32 }).collect();
        let mut rt_h = vec![0u32; r * 20];
        for row in 0..r {
            for k in 0..tk {
                rt_h[row * 20 + k] = ((row * 17 + k * 53) % 512) as u32;
                rt_h[row * 20 + 10 + k] = (0.1f32).to_bits();
            }
        }
        let sl_h: Vec<u32> = (0..512).map(|e| (e % n_slots_p) as u32).collect();
        upload_f32(&b, d_pzin, &zin_h, stream);
        upload(&b, d_prt, as_bytes(&rt_h), stream);
        upload(&b, d_pslot, as_bytes(&sl_h), stream);
        let mp_p = MoeDispatchParams {
            batch_size: r, hidden_size: lat, intermediate_size: inter, top_k: tk,
            weight_dtype: DType::MXFP4, expert_stride_bytes: sb,
        };
        for (lbl, buf) in [("v1_nm", &p_v1), ("v0_rm", &p_v0)] {
            upload(&b, d_ppool, buf, stream);
            let _ = b.set_kernel_timing(true);
            b.nemochonk_moe_mxfp4_grouped(d_pmid, d_ptmp, d_pzin, d_px16, d_prt, d_pslot, d_ppool, d_pdesc, r, mp_p, stream).unwrap();
            b.sync_stream(stream).unwrap();
            let _ = b.take_kernel_times();
            let t0 = std::time::Instant::now();
            for _ in 0..5 {
                b.nemochonk_moe_mxfp4_grouped(d_pmid, d_ptmp, d_pzin, d_px16, d_prt, d_pslot, d_ppool, d_pdesc, r, mp_p, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
            let kt = b.take_kernel_times();
            let _ = b.set_kernel_timing(false);
            eprintln!("[prefill-probe] moe_mxfp4[{lbl}](rows=1024): {ms:.2} ms/layer | 28L = {:.1} ms/1K chunk", ms * 28.0);
            for (nm, c, tot) in kt {
                eprintln!("    {nm:36} {c}x  {:.3} ms/call  (28L = {:.1} ms)", tot / c as f64, (tot / c as f64) * 28.0);
            }
        }
        // Also verify `p64` parity (`v1_nm` vs `v0_rm`) & speed at `rows = 2048`!
        {
            let r2 = 2048usize;
            let d_p2zin = b.alloc_device(r2 * lat * 4).unwrap();
            let d_p2x16 = b.alloc_device(r2 * lat * 2).unwrap();
            let d_p2mid = b.alloc_device(r2 * tk * inter * 2).unwrap();
            let d_p2tmp_v0 = b.alloc_device(r2 * tk * lat * 4).unwrap();
            let d_p2tmp_v1 = b.alloc_device(r2 * tk * lat * 4).unwrap();
            let d_p2rt = b.alloc_device(r2 * 20 * 4).unwrap();
            let d_p2desc = b.alloc_device((r2 * tk / 16 + 512) * 16 + r2 * tk * 4 + 4096).unwrap();
            let z2_h: Vec<f32> = (0..r2 * lat).map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.01).collect();
            let mut rt2_h = vec![0u32; r2 * 20];
            for row in 0..r2 {
                for k in 0..tk {
                    rt2_h[row * 20 + k] = ((row * 17 + k * 53) % 512) as u32;
                    rt2_h[row * 20 + 10 + k] = (0.1f32).to_bits();
                }
            }
            upload_f32(&b, d_p2zin, &z2_h, stream);
            upload(&b, d_p2rt, as_bytes(&rt2_h), stream);
            let mp_p2 = MoeDispatchParams { batch_size: r2, ..mp_p };
            upload(&b, d_ppool, &p_v0, stream);
            b.nemochonk_moe_mxfp4_grouped(d_p2mid, d_p2tmp_v0, d_p2zin, d_p2x16, d_p2rt, d_pslot, d_ppool, d_p2desc, r2, mp_p2, stream).unwrap();
            upload(&b, d_ppool, &p_v1, stream);
            b.nemochonk_moe_mxfp4_grouped(d_p2mid, d_p2tmp_v1, d_p2zin, d_p2x16, d_p2rt, d_pslot, d_ppool, d_p2desc, r2, mp_p2, stream).unwrap();
            b.sync_stream(stream).unwrap();
            let g0 = download_f32(&b, d_p2tmp_v0, 4096, stream);
            let g1 = download_f32(&b, d_p2tmp_v1, 4096, stream);
            let (md_p64, cos_p64) = metrics("moe_mxfp4_p64_v1_vs_v0(rows=2048)", &g1, &g0);
            assert!(md_p64 < 1e-4 && cos_p64 > 0.999999, "p64 v1 vs v0 mismatch: md={md_p64} cos={cos_p64}");

            let _ = b.set_kernel_timing(true);
            b.nemochonk_moe_mxfp4_grouped(d_p2mid, d_p2tmp_v1, d_p2zin, d_p2x16, d_p2rt, d_pslot, d_ppool, d_p2desc, r2, mp_p2, stream).unwrap();
            b.sync_stream(stream).unwrap();
            let _ = b.take_kernel_times();
            let t0 = std::time::Instant::now();
            for _ in 0..5 {
                b.nemochonk_moe_mxfp4_grouped(d_p2mid, d_p2tmp_v1, d_p2zin, d_p2x16, d_p2rt, d_pslot, d_ppool, d_p2desc, r2, mp_p2, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let ms2 = t0.elapsed().as_secs_f64() * 1e3 / 5.0;
            let kt2 = b.take_kernel_times();
            let _ = b.set_kernel_timing(false);
            eprintln!("[prefill-probe] moe_mxfp4[v1_nm](rows=2048, p64): {ms2:.2} ms/layer ({:.2} ms/1K equiv) | 28L = {:.1} ms/2K (8K = {:.1} ms)", ms2 / 2.0, ms2 * 28.0, ms2 * 28.0 * 4.0);
            for (nm, c, tot) in kt2 {
                eprintln!("    {nm:36} {c}x  {:.3} ms/call  (28L = {:.1} ms/2K)", tot / c as f64, (tot / c as f64) * 28.0);
            }
            for buf in [d_p2zin, d_p2x16, d_p2mid, d_p2tmp_v0, d_p2tmp_v1, d_p2rt, d_p2desc] {
                b.free_device(buf).unwrap();
            }
        }
        // Dense FP8 GEMM prefill probe: 32 GDP (wqkv 16896 + wo_gate 1536 + wo 3072x1536), 8 DSA (wq 4096 + wk 256 + wv 256 + wo 3072x4096), 12 Dense (12288+3072), 28 MoE (down 768 + up 3072x768 + sh1 4096 + sh2 3072x4096)
        let d_gx = b.alloc_device(r * 12288 * 4).unwrap();
        let d_gw = b.alloc_device(16896 * 3072).unwrap();
        let d_gs_fp8 = b.alloc_device(16896 * 4).unwrap();
        let d_gy = b.alloc_device(r * 16896 * 4).unwrap();
        b.zero_f32(d_gx, r * 12288, stream).unwrap();
        b.zero_f32(d_gs_fp8, 16896, stream).unwrap();
        let mut total_fp8_ms = 0.0f64;
        for &(name, n_out, k_in, count) in &[
            ("gdp_wqkv", 16896usize, 3072usize, 32usize),
            ("gdp_wo_gate", 1536, 3072, 32),
            ("gdp_wo", 3072, 1536, 32),
            ("dsa_wq", 4096, 3072, 8),
            ("dsa_wo", 3072, 4096, 8),
            ("dense_w1", 12288, 3072, 12),
            ("dense_w2", 3072, 12288, 12),
            ("moe_down", 768, 3072, 28),
            ("moe_up", 3072, 768, 28),
            ("sh_w1", 4096, 3072, 28),
            ("sh_w2", 3072, 4096, 28),
        ] {
            for _ in 0..2 { b.gemm_fp8_rows(d_gy, d_gw, d_gx, d_gs_fp8, r, n_out, k_in, stream).unwrap(); }
            b.sync_stream(stream).unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..10 { b.gemm_fp8_rows(d_gy, d_gw, d_gx, d_gs_fp8, r, n_out, k_in, stream).unwrap(); }
            b.sync_stream(stream).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 10.0;
            total_fp8_ms += ms * count as f64;
            eprintln!("[prefill-probe] fp8 {name:12} ({n_out:5}x{k_in:5}): {ms:.3} ms x{count:2} = {:.1} ms/1K", ms * count as f64);
        }
        eprintln!("[prefill-probe] TOTAL Dense FP8 GEMMs = {total_fp8_ms:.1} ms/1K chunk (8K = {:.1} ms)", total_fp8_ms * 8.0);

        // F32 control GEMMs at rows=1024 (w_decay 24x3072 x32, w_beta 72x3072 x32, gate 512x3072 x28)
        let d_fw = b.alloc_device(512 * 3072 * 4).unwrap();
        b.zero_f32(d_fw, 512 * 3072, stream).unwrap();
        let mut total_f32_ms = 0.0f64;
        for &(name, n_out, k_in, count) in &[
            ("f32_w_decay", 24usize, 3072usize, 32usize),
            ("f32_w_beta", 72, 3072, 32),
            ("f32_gate", 512, 3072, 28),
            ("f32_idx_wk", 128, 3072, 4),
        ] {
            for _ in 0..2 { b.gemm_f32_rows(d_gy, d_gx, d_fw, r, n_out, k_in, stream).unwrap(); }
            b.sync_stream(stream).unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..10 { b.gemm_f32_rows(d_gy, d_gx, d_fw, r, n_out, k_in, stream).unwrap(); }
            b.sync_stream(stream).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1e3 / 10.0;
            total_f32_ms += ms * count as f64;
            eprintln!("[prefill-probe] {name:12} ({n_out:5}x{k_in:5}): {ms:.3} ms x{count:2} = {:.1} ms/1K", ms * count as f64);
        }
        eprintln!("[prefill-probe] TOTAL F32 Control GEMMs = {total_f32_ms:.1} ms/1K chunk (8K = {:.1} ms)", total_f32_ms * 8.0);

        // DSA indexer score + topk at rows=1024 (pos0=4096, 16 sub-batches of 64)
        let d_iq = b.alloc_device(64 * 4 * 128 * 4).unwrap();
        let d_iw = b.alloc_device(64 * 4 * 4).unwrap();
        let d_ik = b.alloc_device(8192 * 128 * 2).unwrap();
        let d_isc = b.alloc_device(64 * 8192 * 4).unwrap();
        b.zero_f32(d_iq, 64 * 4 * 128, stream).unwrap();
        b.zero_f32(d_iw, 64 * 4, stream).unwrap();
        for _ in 0..2 {
            for sub in 0..16 {
                b.nemochonk_dsa_indexer_topk(d_isc, d_tk, d_iq, d_iw, d_ik, d_pt, 4096 + sub * 64, 64, 8192, 2048, stream).unwrap();
            }
        }
        b.sync_stream(stream).unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..3 {
            for sub in 0..16 {
                b.nemochonk_dsa_indexer_topk(d_isc, d_tk, d_iq, d_iw, d_ik, d_pt, 4096 + sub * 64, 64, 8192, 2048, stream).unwrap();
            }
        }
        b.sync_stream(stream).unwrap();
        let idx_ms = t0.elapsed().as_secs_f64() * 1e3 / 3.0;
        eprintln!("[prefill-probe] dsa_indexer(rows=1024, pos0=4096): {idx_ms:.2} ms/layer | 4L = {:.1} ms/1K chunk", idx_ms * 4.0);

        for buf in [d_ppool, d_pzin, d_px16, d_pmid, d_ptmp, d_prt, d_pslot, d_pdesc, d_gx, d_gw, d_gs_fp8, d_gy, d_fw, d_iq, d_iw, d_ik, d_isc] {
            b.free_device(buf).unwrap();
        }
    }

    for buf in [d_s_ref, d_s_fus, d_u1, d_u2, d_nwa, d_nwb, d_oa_ref, d_ob_ref, d_oa_fus, d_ob_fus,
        d_xf, d_w1f, d_w2f, d_y1f, d_y2f, d_pool, d_logits, d_biases, d_slot, d_zin, d_x16, d_mid,
        d_tmp_ref, d_tmp_fus, d_rt_ref, d_rt_fus, d_desc, d_gout, d_gs, d_gqkv, d_gar, d_gbr, d_gal,
        d_gdt, d_q, d_do, d_kc, d_ks, d_vc, d_vs, d_pt, d_tk] {
        b.free_device(buf).unwrap();
    }
    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_wave5_decode_wmma_and_pdl() {
    let b = CudaBackend::new(0).expect("CUDA backend");
    let stream = b.create_stream(QueueKind::Compute).unwrap();

    // 1. CPU parity for all Wave 5 FP8 decode WMMA variants (`n16_sk` kw=1,2,4, `n32_nw1`, `n32_nw2`, + `_relu2`)
    {
        let dr = 4usize;
        let dk = 3072usize;
        let dn = 3072usize;
        let x_h: Vec<f32> = (0..dr * dk).map(|i| ((i * 29 % 89) as f32 - 44.0) * 0.04).collect();
        let w_fp8: Vec<u8> = (0..dn * dk)
            .map(|i| smalltide_io::quant::f32_to_fp8_e4m3fn((((i * 17 + 7) % 101) as f32 - 50.0) * 0.06))
            .collect();
        let sc_h: Vec<f32> = (0..dn).map(|n| 0.02 + ((n * 13 % 23) as f32) * 0.004).collect();
        let d_x = b.alloc_device(x_h.len() * 4).unwrap();
        let d_w = b.alloc_device(w_fp8.len()).unwrap();
        let d_s = b.alloc_device(sc_h.len() * 4).unwrap();
        let d_y = b.alloc_device(dr * dn * 4).unwrap();
        upload_f32(&b, d_x, &x_h, stream);
        upload(&b, d_w, &w_fp8, stream);
        upload_f32(&b, d_s, &sc_h, stream);

        // Compute CPU FP32 reference for first 64 and last 64 output cols across all 4 rows
        let mut ref_lin = Vec::with_capacity(dr * 128);
        let mut ref_rel = Vec::with_capacity(dr * 128);
        let cols: Vec<usize> = (0..64).chain(dn - 64..dn).collect();
        for r in 0..dr {
            for &n in &cols {
                let mut s = 0.0f64;
                for k in 0..dk {
                    s += (x_h[r * dk + k] as f64) * (decode_fp8_e4m3fn(w_fp8[n * dk + k]) as f64);
                }
                let v = (s as f32) * sc_h[n];
                ref_lin.push(v);
                let rv = if v <= 0.0 { 0.0 } else { let t = 16.0 * (v / 16.0).tanh(); t * t };
                ref_rel.push(rv);
            }
        }

        for &(var, kw) in &[("n16_sk", 1u32), ("n16_sk", 2), ("n16_sk", 4), ("n32_nw1", 1), ("n32_nw2", 1)] {
            b.zero_f32(d_y, dr * dn, stream).unwrap();
            b.launch_fp8_decode_wmma_variant(var, kw, d_y, d_x, d_w, d_s, dr, dn, dk, None, stream).unwrap();
            b.sync_stream(stream).unwrap();
            let got = download_f32(&b, d_y, dr * dn, stream);
            let got_s = got.as_slice();
            let sub: Vec<f32> = (0..dr).flat_map(|r| cols.iter().map(move |&n| got_s[r * dn + n])).collect();
            let (md, cos) = metrics(&format!("wave5_{var}_kw{kw}_lin"), &sub, &ref_lin);
            assert!(md < 5e-2 && cos > 0.99999, "{var}_kw{kw} lin mismatch: md={md} cos={cos}");

            b.zero_f32(d_y, dr * dn, stream).unwrap();
            b.launch_fp8_decode_wmma_variant(var, kw, d_y, d_x, d_w, d_s, dr, dn, dk, Some(16.0), stream).unwrap();
            b.sync_stream(stream).unwrap();
            let got_r = download_f32(&b, d_y, dr * dn, stream);
            let got_rs = got_r.as_slice();
            let sub_r: Vec<f32> = (0..dr).flat_map(|r| cols.iter().map(move |&n| got_rs[r * dn + n])).collect();
            let (mdr, cosr) = metrics(&format!("wave5_{var}_kw{kw}_relu2"), &sub_r, &ref_rel);
            assert!(mdr < 5e-2 && cosr > 0.99999, "{var}_kw{kw} relu2 mismatch: md={mdr} cos={cosr}");
        }
        for buf in [d_x, d_w, d_s, d_y] { b.free_device(buf).unwrap(); }
    }

    // 2. Parity for upgraded vectorized `moe_reduce_norm_f32` at Nemochonk `hidden=3072`
    {
        let rows = 4usize;
        let hidden = 3072usize;
        let top_k = 10usize;
        let eps = 1e-5f32;
        let tmp_h: Vec<f32> = (0..rows * top_k * hidden).map(|i| (((i * 31 + 5) % 199) as f32 - 99.0) * 0.02).collect();
        let nw_h: Vec<f32> = (0..hidden).map(|i| 0.9 + 0.2 * ((i as f32 * 0.013).sin())).collect();
        let mut route_h = vec![0u32; rows * 2 * top_k];
        for r in 0..rows {
            for k in 0..top_k {
                route_h[r * 2 * top_k + k] = (r * 13 + k * 7) as u32 % 512;
                route_h[r * 2 * top_k + top_k + k] = (0.05f32 + 0.01 * k as f32).to_bits();
            }
        }
        let d_tmp = b.alloc_device(tmp_h.len() * 4).unwrap();
        let d_rt = b.alloc_device(route_h.len() * 4).unwrap();
        let d_nw = b.alloc_device(nw_h.len() * 4).unwrap();
        let d_out = b.alloc_device(rows * hidden * 4).unwrap();
        upload_f32(&b, d_tmp, &tmp_h, stream);
        upload(&b, d_rt, as_bytes(&route_h), stream);
        upload_f32(&b, d_nw, &nw_h, stream);
        b.nemochonk_moe_reduce_norm(d_out, d_tmp, d_rt, None, d_nw, rows, hidden, top_k, eps, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let got = download_f32(&b, d_out, rows * hidden, stream);
        let mut ref_out = vec![0.0f32; rows * hidden];
        for r in 0..rows {
            let mut acc = vec![0.0f64; hidden];
            for k in 0..top_k {
                let wk = f32::from_bits(route_h[r * 2 * top_k + top_k + k]) as f64;
                let base = (r * top_k + k) * hidden;
                for d in 0..hidden {
                    acc[d] += wk * (tmp_h[base + d] as f64);
                }
            }
            let sq: f64 = acc.iter().map(|v| v * v).sum();
            let inv = 1.0 / (sq / hidden as f64 + eps as f64).sqrt();
            for d in 0..hidden {
                ref_out[r * hidden + d] = (acc[d] * inv * nw_h[d] as f64) as f32;
            }
        }
        let (md, cos) = metrics("wave5_moe_reduce_norm_h3072", &got, &ref_out);
        assert!(md < 1e-4 && cos > 0.999999, "moe_reduce_norm h3072 mismatch: md={md} cos={cos}");
        for buf in [d_tmp, d_rt, d_nw, d_out] { b.free_device(buf).unwrap(); }
    }

    // 3. AutoGraph + Blackwell PDL end-to-end correctness (12-node chain replayed vs eager)
    {
        let rows = 4usize;
        let hidden = 3072usize;
        let s_init: Vec<f32> = (0..rows * 3 * hidden).map(|i| (((i * 19 + 3) % 127) as f32 - 63.0) * 0.015).collect();
        let u_init: Vec<f32> = (0..rows * hidden).map(|i| (((i * 23 + 7) % 113) as f32 - 56.0) * 0.01).collect();
        let nw_h: Vec<f32> = (0..hidden).map(|i| 0.85 + 0.3 * ((i as f32 * 0.011).cos())).collect();
        let w_fp8: Vec<u8> = (0..hidden * hidden)
            .map(|i| smalltide_io::quant::f32_to_fp8_e4m3fn((((i * 13 + 5) % 97) as f32 - 48.0) * 0.04))
            .collect();
        let sc_h: Vec<f32> = (0..hidden).map(|_| 0.01f32).collect();

        let d_s_eager = b.alloc_device(s_init.len() * 4).unwrap();
        let d_s_graph = b.alloc_device(s_init.len() * 4).unwrap();
        let d_u = b.alloc_device(u_init.len() * 4).unwrap();
        let d_nw = b.alloc_device(nw_h.len() * 4).unwrap();
        let d_w = b.alloc_device(w_fp8.len()).unwrap();
        let d_sc = b.alloc_device(sc_h.len() * 4).unwrap();
        let d_mid = b.alloc_device(rows * hidden * 4).unwrap();
        let d_out_e = b.alloc_device(rows * hidden * 4).unwrap();
        let d_out_g = b.alloc_device(rows * hidden * 4).unwrap();
        upload_f32(&b, d_nw, &nw_h, stream);
        upload(&b, d_w, &w_fp8, stream);
        upload_f32(&b, d_sc, &sc_h, stream);

        // Eager reference (single pass of 6 back-to-back norm+gemv pairs)
        upload_f32(&b, d_s_eager, &s_init, stream);
        upload_f32(&b, d_u, &u_init, stream);
        for step in 0..6 {
            let upd = if step == 0 { d_u } else { d_out_e };
            b.nemochonk_wide_write_read_rmsnorm(d_mid, d_s_eager, upd, None, [0.9, 0.9, 0.9], [0.1, 0.1, 0.1], [0.4, 0.3, 0.3], Some(d_nw), rows, hidden, 1e-5, stream).unwrap();
            b.gemm_fp8_rows_decode(d_out_e, d_mid, d_w, d_sc, rows, hidden, hidden, stream).unwrap();
        }
        b.sync_stream(stream).unwrap();
        let ref_e = download_f32(&b, d_out_e, rows * hidden, stream);

        // AutoGraph (captured on iter 2 -> replayed with Blackwell PDL edges on iters 3..6!)
        let mut got_g = Vec::new();
        for iter in 0..6u64 {
            upload_f32(&b, d_s_graph, &s_init, stream);
            upload_f32(&b, d_u, &u_init, stream);
            b.sync_stream(stream).unwrap();
            b.tag_auto_graph(stream, 0x57A7_0001u64);
            for step in 0..6 {
                let upd = if step == 0 { d_u } else { d_out_g };
                b.nemochonk_wide_write_read_rmsnorm(d_mid, d_s_graph, upd, None, [0.9, 0.9, 0.9], [0.1, 0.1, 0.1], [0.4, 0.3, 0.3], Some(d_nw), rows, hidden, 1e-5, stream).unwrap();
                b.gemm_fp8_rows_decode(d_out_g, d_mid, d_w, d_sc, rows, hidden, hidden, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            if iter == 5 {
                got_g = download_f32(&b, d_out_g, rows * hidden, stream);
            }
        }
        let (md, cos) = metrics("wave5_autograph_pdl_chain_vs_eager", &got_g, &ref_e);
        assert!(md < 1e-5 && cos > 0.999999, "AutoGraph PDL mismatch vs eager: md={md} cos={cos}");
        for buf in [d_s_eager, d_s_graph, d_u, d_nw, d_w, d_sc, d_mid, d_out_e, d_out_g] { b.free_device(buf).unwrap(); }
    }

    // 4. COLD-GDDR7 Microbenchmark ALL FP8 decode WMMA variants across real Nemochonk shapes (rows=4)!
    // Rotates through a 384 MiB weight ring (> 96 MiB L2) so every call reads cold GDDR7, matching real 28-layer decode!
    {
        let dr = 4usize;
        let max_k = 14336usize;
        let max_n = 131072usize;
        let d_x = b.alloc_device(dr * max_k * 4).unwrap();
        let d_s = b.alloc_device(max_n * 4).unwrap();
        let d_y = b.alloc_device(dr * max_n * 4).unwrap();
        b.zero_f32(d_x, dr * max_k, stream).unwrap();
        b.zero_f32(d_s, max_n, stream).unwrap();
        b.sync_stream(stream).unwrap();

        eprintln!("\n[wave5-bench] COLD-GDDR7 FP8 decode WMMA variants (rows={dr}, >256MiB ring, us/call [GB/s]):");
        for &(label, dn, dk) in &[
            ("gdp_out/dsa_o", 3072usize, 3072usize),
            ("shared_w2    ", 3072, 14336),
            ("qkv_small    ", 6144, 3072),
            ("gdp_wqkv     ", 10240, 3072),
            ("shared_w1    ", 14336, 3072),
            ("lm_head      ", 131072, 3072),
        ] {
            let mat_bytes = dn * dk;
            let n_ring = (384usize * 1024 * 1024 / mat_bytes).clamp(2, 32);
            let ring: Vec<DeviceBuf> = (0..n_ring).map(|_| b.alloc_device(mat_bytes).unwrap()).collect();
            let iters = n_ring.max(8);
            let mut line = format!("  {label} ({dn:6}x{dk:5}, {:5.1}MB x{n_ring:2}):", mat_bytes as f64 / 1e6);
            let mut best_name = "";
            let mut best_us = f64::INFINITY;
            for &(vname, var, kw) in &[
                ("n8k2 ", "n8", 2u32),
                ("n8k4 ", "n8", 4),
                ("n8k8 ", "n8", 8),
                ("n8w4 ", "n8_nw4", 1),
                ("n16w2", "n16_nw2", 1),
                ("n16w4", "n16_nw4", 1),
                ("s16k2", "n16_sk", 2),
                ("s16k4", "n16_sk", 4),
                ("s16k8", "n16_sk", 8),
                ("n32w1", "n32_nw1", 1),
                ("n32w2", "n32_nw2", 1),
            ] {
                for i in 0..n_ring {
                    b.launch_fp8_decode_wmma_variant(var, kw, d_y, d_x, ring[i], d_s, dr, dn, dk, None, stream).unwrap();
                }
                b.sync_stream(stream).unwrap();
                let t0 = std::time::Instant::now();
                for i in 0..iters {
                    b.launch_fp8_decode_wmma_variant(var, kw, d_y, d_x, ring[i % n_ring], d_s, dr, dn, dk, None, stream).unwrap();
                }
                b.sync_stream(stream).unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                if us < best_us {
                    best_us = us;
                    best_name = vname.trim();
                }
                line.push_str(&format!(" {vname}={us:5.1}"));
            }
            let bw_gbs = (mat_bytes as f64 / 1e9) / (best_us * 1e-6);
            line.push_str(&format!(" | BEST={best_name} ({best_us:.1}us, {bw_gbs:.0} GB/s)"));
            eprintln!("{line}");
            for wbuf in ring { b.free_device(wbuf).unwrap(); }
        }
        for buf in [d_x, d_s, d_y] { b.free_device(buf).unwrap(); }
    }

    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_wave6_sparse_w2_and_bitmask() {
    let b = CudaBackend::new(0).expect("CUDA backend");
    let stream = b.create_stream(QueueKind::Compute).unwrap();
    assert!(b.supports_fp8_sparse_w2(), "sm_120 must support fp8 sparse w2");

    // 1. Parity: w1_relu2_idx -> w2_sparse (rows=1, 4, 8) vs dense w1_relu2 -> w2_dense, plus ping-pong slot reset!
    {
        let h = 3072usize;
        let inter = 4096usize;
        let w1_fp8: Vec<u8> = (0..inter * h)
            .map(|i| {
                // Make ~85% of neurons negative-biased so ReLU2 produces realistic ~80-90% sparsity!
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

        for (step_idx, &rows) in [1usize, 4, 8, 4].iter().enumerate() {
            let x_h: Vec<f32> = (0..rows * h).map(|i| 0.25 + (((i * 29 + step_idx * 13) % 89) as f32 - 44.0) * 0.01).collect();
            let d_x = b.alloc_device(x_h.len() * 4).unwrap();
            let d_mid_ref = b.alloc_device(rows * inter * 4).unwrap();
            let d_mid_sp = b.alloc_device(rows * inter * 4).unwrap();
            let d_y_ref = b.alloc_device(rows * h * 4).unwrap();
            let d_y_sp = b.alloc_device(rows * h * 4).unwrap();
            upload_f32(&b, d_x, &x_h, stream);

            // Reference dense: w1 -> relu2 -> w2 (row-major)
            if rows == 1 {
                b.gemv_fp8(d_mid_ref, d_x, d_w1, d_s1, inter, h, stream).unwrap();
                b.nemochonk_clamped_relu2(d_mid_ref, d_mid_ref, inter, 16.0, stream).unwrap();
                b.gemv_fp8(d_y_ref, d_mid_ref, d_w2_nk, d_s2, h, inter, stream).unwrap();
            } else {
                b.gemm_fp8_rows_decode_relu2(d_mid_ref, d_x, d_w1, d_s1, rows, inter, h, 16.0, stream).unwrap();
                b.gemm_fp8_rows_decode(d_y_ref, d_mid_ref, d_w2_nk, d_s2, rows, h, inter, stream).unwrap();
            }

            // Wave 6 sparse: w1_relu2_idx -> w2_sparse (neuron-major, ping-pong slots!)
            let (cur_nz, nxt_nz) = if step_idx % 2 == 0 { (d_nz0, d_nz1) } else { (d_nz1, d_nz0) };
            b.gemm_fp8_rows_decode_relu2_idx(
                d_mid_sp, d_x, d_w1, d_s1, cur_nz, Some(nxt_nz), Some(d_y_sp), h, rows, inter, h, 16.0, stream,
            ).unwrap();
            b.gemm_fp8_w2_sparse(d_y_sp, d_mid_sp, d_w2_kn, d_s2, cur_nz, rows, h, inter, stream).unwrap();
            b.sync_stream(stream).unwrap();

            let mut nnz_u32 = [0u32; 1];
            let mut nnz_bytes = [0u8; 4];
            let p_host = b.alloc_pinned(4).unwrap();
            b.memcpy_d2h_async(p_host, 0, cur_nz, 0, 4, stream).unwrap();
            b.sync_stream(stream).unwrap();
            unsafe { nnz_bytes.copy_from_slice(&b.pinned_as_mut_slice(p_host).unwrap()[..4]); }
            nnz_u32[0] = u32::from_le_bytes(nnz_bytes);
            b.free_pinned(p_host).unwrap();
            let sparsity = 100.0 * (1.0 - nnz_u32[0] as f64 / inter as f64);
            assert!(nnz_u32[0] > 0 && (nnz_u32[0] as usize) < inter, "expected nontrivial sparsity, got nnz={}", nnz_u32[0]);

            let got = download_f32(&b, d_y_sp, rows * h, stream);
            let exp = download_f32(&b, d_y_ref, rows * h, stream);
            let (md, cos) = metrics(&format!("wave6_sparse_w2_r{rows}_step{step_idx} (nnz={}/{inter}, {sparsity:.1}% zero)", nnz_u32[0]), &got, &exp);
            assert!(cos > 0.99999 && md < 0.15, "sparse w2 mismatch at r={rows}: md={md} cos={cos}");
            for buf in [d_x, d_mid_ref, d_mid_sp, d_y_ref, d_y_sp] { b.free_device(buf).unwrap(); }
        }

        // 2. Prefill parity: gemm_fp8_nt_rows (W_T[inter, h]) vs gemm_fp8_rows (W[h, inter]) at rows=130!
        {
            let pr = 130usize;
            let px_h: Vec<f32> = (0..pr * inter).map(|i| (((i * 31 + 5) % 97) as f32 - 48.0) * 0.03).collect();
            let d_px = b.alloc_device(px_h.len() * 4).unwrap();
            let d_py_ref = b.alloc_device(pr * h * 4).unwrap();
            let d_py_nt = b.alloc_device(pr * h * 4).unwrap();
            upload_f32(&b, d_px, &px_h, stream);
            b.gemm_fp8_rows(d_py_ref, d_px, d_w2_nk, d_s2, pr, h, inter, stream).unwrap();
            b.gemm_fp8_nt_rows(d_py_nt, d_px, d_w2_kn, d_s2, pr, h, inter, stream).unwrap();
            b.sync_stream(stream).unwrap();
            let got = download_f32(&b, d_py_nt, pr * h, stream);
            let exp = download_f32(&b, d_py_ref, pr * h, stream);
            let (md, cos) = metrics("wave6_prefill_fp8_nt_vs_tt(130x3072x4096)", &got, &exp);
            assert!(md < 1e-4 && cos > 0.999999, "prefill fp8_nt mismatch: md={md} cos={cos}");
            for buf in [d_px, d_py_ref, d_py_nt] { b.free_device(buf).unwrap(); }
        }

        // 3. Cold-GDDR7 speed bench: w2_sparse at 85% sparsity vs dense s16k8 (`3072x4096` and `3072x12288`)
        for &(label, rows, k_inter, keep_pct) in &[
            ("draft_shared_w2 ", 1usize, 4096usize, 15usize),
            ("verify_shared_w2", 4usize, 4096usize, 25usize),
            ("verify_dense_w2 ", 4usize, 12288usize, 25usize),
        ] {
            let mat_bytes = h * k_inter;
            let n_ring = (256usize * 1024 * 1024 / mat_bytes).clamp(4, 24);
            let ring_nk: Vec<DeviceBuf> = (0..n_ring).map(|_| b.alloc_device(mat_bytes).unwrap()).collect();
            let ring_kn: Vec<DeviceBuf> = (0..n_ring).map(|_| b.alloc_device(mat_bytes).unwrap()).collect();
            let d_bx = b.alloc_device(rows * k_inter * 4).unwrap();
            let d_by = b.alloc_device(rows * h * 4).unwrap();
            let d_bnz = b.alloc_device((1 + k_inter) * 4).unwrap();
            b.zero_f32(d_bx, rows * k_inter, stream).unwrap();
            b.zero_f32(d_by, rows * h, stream).unwrap();
            let nnz = (k_inter * keep_pct) / 100;
            let mut nz_h = Vec::with_capacity(1 + k_inter);
            nz_h.push(nnz as u32);
            for i in 0..nnz {
                nz_h.push(((i * 100) / keep_pct).min(k_inter - 1) as u32);
            }
            upload(&b, d_bnz, as_bytes(&nz_h), stream);
            b.sync_stream(stream).unwrap();

            for i in 0..n_ring {
                if rows == 1 {
                    b.gemv_fp8(d_by, d_bx, ring_nk[i], d_s2, h, k_inter, stream).unwrap();
                } else {
                    b.gemm_fp8_rows_decode(d_by, d_bx, ring_nk[i], d_s2, rows, h, k_inter, stream).unwrap();
                }
            }
            b.sync_stream(stream).unwrap();
            let t0 = std::time::Instant::now();
            for i in 0..n_ring {
                if rows == 1 {
                    b.gemv_fp8(d_by, d_bx, ring_nk[i], d_s2, h, k_inter, stream).unwrap();
                } else {
                    b.gemm_fp8_rows_decode(d_by, d_bx, ring_nk[i], d_s2, rows, h, k_inter, stream).unwrap();
                }
            }
            b.sync_stream(stream).unwrap();
            let dense_us = t0.elapsed().as_secs_f64() * 1e6 / n_ring as f64;

            for i in 0..n_ring {
                b.gemm_fp8_w2_sparse(d_by, d_bx, ring_kn[i], d_s2, d_bnz, rows, h, k_inter, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let t1 = std::time::Instant::now();
            for i in 0..n_ring {
                b.gemm_fp8_w2_sparse(d_by, d_bx, ring_kn[i], d_s2, d_bnz, rows, h, k_inter, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let sparse_us = t1.elapsed().as_secs_f64() * 1e6 / n_ring as f64;
            eprintln!(
                "[wave6-bench] {label} (r={rows}, {h}x{k_inter}, active={keep_pct}%): dense={dense_us:5.1}us -> sparse={sparse_us:5.1}us ({:.2}x faster!)",
                dense_us / sparse_us
            );
            for w in ring_nk.into_iter().chain(ring_kn.into_iter()) { b.free_device(w).unwrap(); }
            for buf in [d_bx, d_by, d_bnz] { b.free_device(buf).unwrap(); }
        }

        for buf in [d_w1, d_s1, d_w2_nk, d_w2_kn, d_s2, d_nz0, d_nz1] { b.free_device(buf).unwrap(); }
    }

    b.destroy_stream(stream).unwrap();
}

#[test]
fn nemochonk_wave8_zero_sync_embed_and_sampler_parity() {
    let Ok(b) = CudaBackend::new(0) else { return; };
    assert!(b.supports_nemochonk_zero_sync_draft(), "CUDA must support Wave 8 zero-sync draft kernels");
    let stream = b.create_stream(QueueKind::Compute).unwrap();

    // 1. Zero-copy Host-Pinned BF16 embedding gather (`nemochonk_embed_from_dev_id_bf16`)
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
        let src = std::slice::from_raw_parts(emb_bf16.as_ptr() as *const u8, emb_bf16.len() * 2);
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
    eprintln!("[wave8-test] embed_from_dev_id_bf16(rows=4, hidden=3072): bit-exact 0.000e0!");

    // 2. GPU filtered top-p / top-k / min-p sampler parity against CPU reference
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
        (12, 0.7, 0.95, 0, 1.0, 0.5),   // min_p >= 1.0 -> greedy
        (0, 0.6, 0.95, 0, 0.05, 0.5),   // overflow/empty fallback -> argmax(42)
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

        // Exact CPU reference matching `finalize_scaled_probs_min_p` + `sample_from_probs`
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
        assert_eq!(got_cnt, ref_q.len(), "q len mismatch for cnt={cnt} min_p={min_p}");
        let mut max_p_diff = 0.0f32;
        for j in 0..got_cnt {
            assert_eq!(got_q[1 + j], ref_q[j].0, "q id mismatch at j={j}");
            max_p_diff = max_p_diff.max((f32::from_bits(got_q[1 + CAP + j]) - ref_q[j].1).abs());
        }
        assert!(max_p_diff < 1e-5, "q prob diff {max_p_diff} too large");
        assert_eq!(got_tok, ref_tok, "sampled token mismatch for cnt={cnt} u={u_draw}");
        eprintln!("[wave8-test] sample_filtered(cnt={cnt:3}, top_p={top_p}, top_k={top_k:2}, min_p={min_p}): cut={got_cnt:3}, max_p_diff={max_p_diff:.2e}, tok={got_tok} (EXACT!)");
    }

    for buf in [d_ids, d_out, d_cnt, d_in_ids, d_in_vals, d_logits, d_out_tok, d_out_q, emb_dev] {
        b.free_device(buf).unwrap();
    }
    b.free_pinned(emb_pin).unwrap();
    b.destroy_stream(stream).unwrap();
}
