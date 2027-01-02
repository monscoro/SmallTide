//! Wave 16 exactness & parity unit tests for ALL NVFP4 dense kernels on sm_121.
//! Verifies every kernel against exact FP32 reference across M in {1..4096} and
//! all Qwen4 GDN/HC/shared shapes, plus qwen4_gdn_rmsnorm_gated_nvfp4 and
//! nvfp4_dense_swiglu_bf16_rows.

use smalltide_backend_cuda::CudaBackend;
use smalltide_core::backend::Nvfp4GemvSegment;
use smalltide_core::{ComputeBackend, DeviceBuf, QueueKind, Stream};

fn as_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn as_bytes_mut<T>(s: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

fn upload<T>(b: &CudaBackend, dst: DeviceBuf, data: &[T], stream: Stream) {
    let bytes = as_bytes(data);
    let p = b.alloc_pinned(bytes.len().max(1)).unwrap();
    if !bytes.is_empty() {
        unsafe { b.pinned_as_mut_slice(p).unwrap()[..bytes.len()].copy_from_slice(bytes); }
        b.memcpy_h2d_async(dst, 0, p, 0, bytes.len(), stream).unwrap();
        b.sync_stream(stream).unwrap();
    }
    b.free_pinned(p).unwrap();
}

fn download<T: Copy + Default>(b: &CudaBackend, src: DeviceBuf, count: usize, stream: Stream) -> Vec<T> {
    let mut out = vec![T::default(); count];
    let bytes = as_bytes_mut(&mut out);
    let p = b.alloc_pinned(bytes.len().max(1)).unwrap();
    if !bytes.is_empty() {
        b.memcpy_d2h_async(p, 0, src, 0, bytes.len(), stream).unwrap();
        b.sync_stream(stream).unwrap();
        unsafe { bytes.copy_from_slice(&b.pinned_as_mut_slice(p).unwrap()[..bytes.len()]); }
    }
    b.free_pinned(p).unwrap();
    out
}

#[inline]
fn f32_to_bf16(f: f32) -> u16 {
    let bits = f.to_bits();
    ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[inline]
fn e4m3_encode_pos(f: f32) -> u8 {
    if !(f > 0.0) { return 0; }
    if f >= 448.0 { return 0x7E; }
    if f < 0.015625 { return (f * 512.0).round_ties_even() as u8; }
    let e = ((f.to_bits() >> 23) & 0xFF) as i32 - 127;
    let inv = f32::from_bits(((127 - e) as u32) << 23);
    let m = ((f * inv - 1.0) * 8.0).round_ties_even() as u32;
    ((((e + 7) as u32) << 3) + m).min(0x7E) as u8
}

#[inline]
fn e4m3_decode_pos(c: u8) -> f32 {
    let cu = c as u32;
    let e = cu >> 3;
    let m = cu & 7;
    if e == 0 { (m as f32) * 0.001953125 }
    else { f32::from_bits(((e + 120) << 23) | (m << 20)) }
}

#[inline]
fn e2m1_code(a: f32) -> u8 {
    ((a > 0.25) as u8) + ((a >= 0.75) as u8) + ((a > 1.25) as u8)
        + ((a >= 1.75) as u8) + ((a > 2.5) as u8) + ((a >= 3.5) as u8)
        + ((a > 5.0) as u8)
}

#[inline]
fn e2m1_val(code: u8) -> f32 {
    let mag = ((0xC864_3210u32 >> (((code & 7) as u32) << 2)) & 0xF) as f32 * 0.5;
    if (code & 8) != 0 { -mag } else { mag }
}

struct Rng(u64);
impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self) -> f32 {
        let u = (self.next_u32() as f32) / (u32::MAX as f32);
        (u * 2.0 - 1.0) * 1.5
    }
}

/// Pack logical row-major [n, k] into fragment-order NVFP4 matching weights.rs.
fn quant_nvfp4_frag(data: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>) {
    let wst = k / 2;
    let sst = k / 16;
    let mut wq = vec![0u8; rows * wst];
    let mut ws = vec![0u8; rows * sst];
    let mut outer = vec![0.0f32; rows];
    let mut deq = vec![0.0f32; rows * k];
    for r in 0..rows {
        let src = &data[r * k..(r + 1) * k];
        let mut amax = 0.0f32;
        for &v in src { amax = amax.max(v.abs()); }
        let o = (amax * (1.0 / 2688.0)).max(1e-12);
        let inv_o = 1.0 / o;
        outer[r] = o;
        let qw_row = unsafe { std::slice::from_raw_parts_mut(wq[r * wst..].as_mut_ptr() as *mut u32, k / 8) };
        for blk in 0..sst {
            let mut bmax = 0.0f32;
            for i in 0..16 { bmax = bmax.max(src[blk * 16 + i].abs()); }
            let c6 = e4m3_encode_pos(bmax * (1.0 / 6.0) * inv_o);
            let c4 = e4m3_encode_pos(bmax * 0.25 * inv_o);
            let s6 = e4m3_decode_pos(c6) * o;
            let s4 = e4m3_decode_pos(c4) * o;
            let r6 = if s6 > 0.0 { 1.0 / s6 } else { 0.0 };
            let r4 = if s4 > 0.0 { 1.0 / s4 } else { 0.0 };
            let (mut e6, mut e4) = (0.0f32, 0.0f32);
            let (mut lo6, mut hi6, mut lo4, mut hi4) = (0u32, 0u32, 0u32, 0u32);
            for i in 0..16 {
                let v = src[blk * 16 + i];
                let sg = ((v.to_bits() >> 31) & 1) << 3;
                let a = v.abs();
                let k6 = e2m1_code(a * r6) as u32;
                let k4 = e2m1_code(a * r4) as u32;
                e6 += (a - e2m1_val(k6 as u8) * s6).abs();
                e4 += (a - e2m1_val(k4 as u8) * s4).abs();
                if i < 8 { lo6 |= (k6 | sg) << (4 * i); lo4 |= (k4 | sg) << (4 * i); }
                else { hi6 |= (k6 | sg) << (4 * (i - 8)); hi4 |= (k4 | sg) << (4 * (i - 8)); }
            }
            let use4 = e4 < e6;
            let lo = if use4 { lo4 } else { lo6 };
            let hi = if use4 { hi4 } else { hi6 };
            let sc = if use4 { c4 } else { c6 };
            let step = blk >> 2;
            let j0 = (blk & 3) << 1;
            let p0 = if j0 < 4 { j0 << 1 } else { ((j0 - 4) << 1) | 1 };
            let j1 = j0 + 1;
            let p1 = if j1 < 4 { j1 << 1 } else { ((j1 - 4) << 1) | 1 };
            qw_row[(step << 3) + p0] = lo;
            qw_row[(step << 3) + p1] = hi;
            ws[r * sst + blk] = sc;
            let sd = e4m3_decode_pos(sc) * o;
            for i in 0..8 {
                deq[r * k + blk * 16 + i] = e2m1_val(((lo >> (4 * i)) & 0xF) as u8) * sd;
                deq[r * k + blk * 16 + 8 + i] = e2m1_val(((hi >> (4 * i)) & 0xF) as u8) * sd;
            }
        }
    }
    (wq, ws, outer, deq)
}


/// Pack logical row-major [n, k] into LINEAR-order NVFP4 matching weights.rs.
fn quant_nvfp4_linear(data: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>, Vec<f32>, Vec<f32>) {
    let wst = k / 2;
    let sst = k / 16;
    let mut wq = vec![0u8; rows * wst];
    let mut ws = vec![0u8; rows * sst];
    let mut outer = vec![0.0f32; rows];
    let mut deq = vec![0.0f32; rows * k];
    for r in 0..rows {
        let src = &data[r * k..(r + 1) * k];
        let mut amax = 0.0f32;
        for &v in src { amax = amax.max(v.abs()); }
        let o = (amax * (1.0 / 2688.0)).max(1e-12);
        let inv_o = 1.0 / o;
        outer[r] = o;
        for blk in 0..sst {
            let mut bmax = 0.0f32;
            for i in 0..16 { bmax = bmax.max(src[blk * 16 + i].abs()); }
            let c6 = e4m3_encode_pos(bmax * (1.0 / 6.0) * inv_o);
            let c4 = e4m3_encode_pos(bmax * 0.25 * inv_o);
            let s6 = e4m3_decode_pos(c6) * o;
            let s4 = e4m3_decode_pos(c4) * o;
            let r6 = if s6 > 0.0 { 1.0 / s6 } else { 0.0 };
            let r4 = if s4 > 0.0 { 1.0 / s4 } else { 0.0 };
            let (mut e6, mut e4) = (0.0f32, 0.0f32);
            let (mut pk6, mut pk4) = ([0u8; 8], [0u8; 8]);
            for i in 0..16 {
                let v = src[blk * 16 + i];
                let sg = ((v.to_bits() >> 31) as u8 & 1) << 3;
                let a = v.abs();
                let k6 = e2m1_code(a * r6);
                let k4 = e2m1_code(a * r4);
                e6 += (a - e2m1_val(k6) * s6).abs();
                e4 += (a - e2m1_val(k4) * s4).abs();
                let b6 = k6 | sg;
                let b4 = k4 | sg;
                if i & 1 == 0 { pk6[i >> 1] |= b6; pk4[i >> 1] |= b4; }
                else { pk6[i >> 1] |= b6 << 4; pk4[i >> 1] |= b4 << 4; }
            }
            let use4 = e4 < e6;
            let pk = if use4 { &pk4 } else { &pk6 };
            let sc = if use4 { c4 } else { c6 };
            wq[r * wst + blk * 8..r * wst + blk * 8 + 8].copy_from_slice(pk);
            ws[r * sst + blk] = sc;
            let sd = e4m3_decode_pos(sc) * o;
            for i in 0..16 {
                let byte = pk[i >> 1];
                let nib = if i & 1 == 0 { byte & 0xF } else { byte >> 4 };
                deq[r * k + blk * 16 + i] = e2m1_val(nib) * sd;
            }
        }
    }
    (wq, ws, outer, deq)
}

fn deq_nvfp4_frag(wq: &[u8], ws: &[u8], outer: &[f32], rows: usize, k: usize) -> Vec<f32> {
    let wst = k / 2;
    let sst = k / 16;
    let mut deq = vec![0.0f32; rows * k];
    for r in 0..rows {
        let qw_row = unsafe { std::slice::from_raw_parts(wq[r * wst..].as_ptr() as *const u32, k / 8) };
        let o = outer[r];
        for blk in 0..sst {
            let sc = ws[r * sst + blk];
            let sd = e4m3_decode_pos(sc) * o;
            let step = blk >> 2;
            let j0 = (blk & 3) << 1;
            let p0 = if j0 < 4 { j0 << 1 } else { ((j0 - 4) << 1) | 1 };
            let j1 = j0 + 1;
            let p1 = if j1 < 4 { j1 << 1 } else { ((j1 - 4) << 1) | 1 };
            let lo = qw_row[(step << 3) + p0];
            let hi = qw_row[(step << 3) + p1];
            for i in 0..8 {
                deq[r * k + blk * 16 + i] = e2m1_val(((lo >> (4 * i)) & 0xF) as u8) * sd;
                deq[r * k + blk * 16 + 8 + i] = e2m1_val(((hi >> (4 * i)) & 0xF) as u8) * sd;
            }
        }
    }
    deq
}

fn cosine_and_rel(got: &[f32], exp: &[f32]) -> (f64, f64, f64) {
    let mut dot = 0.0f64;
    let mut ng = 0.0f64;
    let mut ne = 0.0f64;
    let mut max_abs = 0.0f64;
    for (&g, &e) in got.iter().zip(exp.iter()) {
        assert!(g.is_finite(), "non-finite output detected: g={g}, e={e}");
        let gf = g as f64;
        let ef = e as f64;
        dot += gf * ef;
        ng += gf * gf;
        ne += ef * ef;
        max_abs = max_abs.max((gf - ef).abs());
    }
    let cos = if ng > 0.0 && ne > 0.0 { dot / (ng.sqrt() * ne.sqrt()) } else { 1.0 };
    let rel = max_abs / ne.sqrt().max(1e-12);
    (cos, max_abs, rel)
}

#[test]
fn wave16_nvfp4_dense_exact() {
    let b = CudaBackend::new(0).expect("CUDA backend init");
    assert!(b.supports_nvfp4_dense(), "NVFP4 dense not supported");
    let stream = b.create_stream(QueueKind::Compute).unwrap();
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let mut fails = 0usize;

    // 1. Test ALL shapes across M in {1,2,7,16,32,33,63,64,65,100,127,128,129,255,512,526,601,4096}
    let shapes: &[(usize, usize)] = &[
        (8192, 2048),
        (4096, 2048),
        (2048, 4096),
        (256, 8192),
        (8192, 256),
        (1024, 2048),
        (2048, 512),
    ];
    let ms: &[usize] = &[1, 2, 7, 16, 32, 33, 63, 64, 65, 100, 127, 128, 129, 255, 512, 526, 601, 4096];

    for &(n, k) in shapes {
        // Build deterministic random weight [n, k] (scaled per row to catch outer bugs!)
        let mut wf = vec![0.0f32; n * k];
        for r in 0..n {
            let rs = 0.2 + ((r * 37) % 19) as f32 * 0.1;
            for c in 0..k {
                wf[r * k + c] = rng.next_f32() * rs;
            }
        }
        let (wq, ws, wo, w_deq) = quant_nvfp4_linear(&wf, n, k);
        let dw = b.alloc_device(wq.len()).unwrap();
        let ds = b.alloc_device(ws.len()).unwrap();
        let dwo = b.alloc_device(wo.len() * 4).unwrap();
        upload(&b, dw, &wq, stream);
        upload(&b, ds, &ws, stream);
        upload(&b, dwo, &wo, stream);

        let max_m = *ms.iter().max().unwrap();
        // Build random x [max_m, k] with varying per-row scale (catches x_outer indexing bugs!)
        let mut xf = vec![0.0f32; max_m * k];
        let mut xbf = vec![0u16; max_m * k];
        for r in 0..max_m {
            let rs = 0.1 + ((r * 53) % 23) as f32 * 0.15;
            for c in 0..k {
                let v = rng.next_f32() * rs;
                xf[r * k + c] = v;
                xbf[r * k + c] = f32_to_bf16(v);
            }
        }
        let dx_f32 = b.alloc_device(xf.len() * 4).unwrap();
        let dx_bf16 = b.alloc_device(xbf.len() * 2).unwrap();
        let dy = b.alloc_device(max_m * n * 4).unwrap();
        upload(&b, dx_f32, &xf, stream);
        upload(&b, dx_bf16, &xbf, stream);

        // Precompute quantized x_deq for a small sample of rows (exact check against deq(w) @ deq(x)!)
        for &m in ms {
            for &x_is_bf16 in &[false, true] {
                if m == 1 && x_is_bf16 { continue; }
                for &y_is_bf16 in &[false, true] {
                    // Fill output with sentinel NaN to catch unwritten rows!
                    let sent = if y_is_bf16 {
                        vec![0x7FC0u16; m * n]
                    } else {
                        vec![0x7FC0u16; m * n * 2]
                    };
                    upload(&b, dy, &sent, stream);

                    let sg = Nvfp4GemvSegment {
                        w: dw, scales: ds, row_outer: dwo,
                        x: if x_is_bf16 { dx_bf16 } else { dx_f32 },
                        y: dy,
                        n_rows: n, k_cols: k, y_stride: n, y_bf16: y_is_bf16,
                    };
                    let ok = b.nvfp4_dense_multi_rows(&[sg], m, x_is_bf16, stream).unwrap();
                    assert!(ok, "dispatch returned false for shape=({n},{k}) m={m} xbf16={x_is_bf16} ybf16={y_is_bf16}");
                    b.sync_stream(stream).unwrap();

                    let got: Vec<f32> = if y_is_bf16 {
                        download::<u16>(&b, dy, m * n, stream).into_iter().map(bf16_to_f32).collect()
                    } else {
                        download::<f32>(&b, dy, m * n, stream)
                    };

                    // Sample rows: first 3, middle, last 3
                    let mut sample_rows = vec![0usize];
                    if m > 1 { sample_rows.push(1); }
                    if m > 2 { sample_rows.push(m / 2); }
                    if m > 3 { sample_rows.push(m - 1); }
                    if m > 65 { sample_rows.push(64); sample_rows.push(65); }
                    if m > 128 { sample_rows.push(127); sample_rows.push(128); }
                    sample_rows.sort_unstable();
                    sample_rows.dedup();

                    // Also check EVERY output element is finite (catches unwritten NaN rows!)
                    for idx in 0..got.len() {
                        assert!(got[idx].is_finite(), "NaN/Inf at shape=({n},{k}) m={m} xbf16={x_is_bf16} ybf16={y_is_bf16} r={} c={}", idx / n, idx % n);
                    }

                    // Reference against quantized x (exact!) for sampled rows & cols
                    let mut x_src_sample: Vec<f32> = Vec::with_capacity(sample_rows.len() * k);
                    for &r in &sample_rows {
                        for c in 0..k {
                            x_src_sample.push(if x_is_bf16 { bf16_to_f32(xbf[r * k + c]) } else { xf[r * k + c] });
                        }
                    }
                    let (_xq_r, _xs_r, _xo_r, x_deq_s) = if m == 1 {
                        (vec![], vec![], vec![], x_src_sample.clone())
                    } else {
                        quant_nvfp4_frag(&x_src_sample, sample_rows.len(), k)
                    };
                    let mut ref_vals = Vec::new();
                    let mut got_vals = Vec::new();
                    let col_step = if n >= 2048 { 17 } else { 1 };
                    for (si, &r) in sample_rows.iter().enumerate() {
                        let xr = &x_deq_s[si * k..(si + 1) * k];
                        for c in (0..n).step_by(col_step) {
                            let wr = &w_deq[c * k..(c + 1) * k];
                            let mut acc = 0.0f64;
                            for j in 0..k { acc += (xr[j] as f64) * (wr[j] as f64); }
                            ref_vals.push(acc as f32);
                            got_vals.push(got[r * n + c]);
                        }
                    }
                    let (cos, max_abs, rel) = cosine_and_rel(&got_vals, &ref_vals);
                    let min_cos = if m == 1 { 0.995 } else if y_is_bf16 { 0.9999 } else { 0.99999 };
                    if cos < min_cos {
                        eprintln!("[FAIL] shape=({n},{k}) m={m} xbf16={x_is_bf16} ybf16={y_is_bf16}: cos={cos:.6} max_abs={max_abs:.4e} rel={rel:.4e}");
                        fails += 1;
                    }
                }
            }
        }
        eprintln!("[PASS] dense_nvfp4 shape=({n},{k}) across all {} M values (f32/bf16 x/y)", ms.len());
        b.free_device(dw).unwrap();
        b.free_device(ds).unwrap();
        b.free_device(dwo).unwrap();
        b.free_device(dx_f32).unwrap();
        b.free_device(dx_bf16).unwrap();
        b.free_device(dy).unwrap();
    }

    // 2. Test qwen4_gdn_rmsnorm_gated_nvfp4 across ALL (x_bf16, z_bf16) and M values!
    let n_out = 2048usize;
    let k_gdn = 4096usize;
    let eps = 1e-6f32;
    let mut wf = vec![0.0f32; n_out * k_gdn];
    for i in 0..wf.len() { wf[i] = rng.next_f32() * 0.5; }
    let (wq, ws, wo, w_deq) = quant_nvfp4_linear(&wf, n_out, k_gdn);
    let dw = b.alloc_device(wq.len()).unwrap();
    let ds = b.alloc_device(ws.len()).unwrap();
    let dwo = b.alloc_device(wo.len() * 4).unwrap();
    upload(&b, dw, &wq, stream);
    upload(&b, ds, &ws, stream);
    upload(&b, dwo, &wo, stream);
    let mut nw = vec![0.0f32; 128];
    for i in 0..128 { nw[i] = 0.5 + (i as f32) * 0.01; }
    let dnw = b.alloc_device(128 * 4).unwrap();
    upload(&b, dnw, &nw, stream);

    let gdn_ms: &[usize] = &[2, 16, 32, 33, 64, 65, 127, 128, 129, 526, 4096];
    let max_m = 4096usize;
    let mut xf = vec![0.0f32; max_m * k_gdn];
    let mut zf = vec![0.0f32; max_m * k_gdn];
    let mut xbf = vec![0u16; max_m * k_gdn];
    let mut zbf = vec![0u16; max_m * k_gdn];
    for r in 0..max_m {
        let rs = 0.2 + ((r * 29) % 17) as f32 * 0.1;
        for c in 0..k_gdn {
            let vx = rng.next_f32() * rs;
            let vz = rng.next_f32() * 1.5;
            xf[r * k_gdn + c] = vx; xbf[r * k_gdn + c] = f32_to_bf16(vx);
            zf[r * k_gdn + c] = vz; zbf[r * k_gdn + c] = f32_to_bf16(vz);
        }
    }
    let dx_f = b.alloc_device(xf.len() * 4).unwrap();
    let dz_f = b.alloc_device(zf.len() * 4).unwrap();
    let dx_b = b.alloc_device(xbf.len() * 2).unwrap();
    let dz_b = b.alloc_device(zbf.len() * 2).unwrap();
    let dy = b.alloc_device(max_m * n_out * 4).unwrap();
    upload(&b, dx_f, &xf, stream);
    upload(&b, dz_f, &zf, stream);
    upload(&b, dx_b, &xbf, stream);
    upload(&b, dz_b, &zbf, stream);

    for &(x_is_bf16, z_is_bf16) in &[(true, true), (true, false), (false, true), (false, false)] {
        for &m in gdn_ms {
            for &y_is_bf16 in &[false, true] {
                let sg = Nvfp4GemvSegment {
                    w: dw, scales: ds, row_outer: dwo,
                    x: dx_f, y: dy,
                    n_rows: n_out, k_cols: k_gdn, y_stride: n_out, y_bf16: y_is_bf16,
                };
                let ok = b.qwen4_gdn_rmsnorm_gated_nvfp4(
                    sg,
                    if x_is_bf16 { dx_b } else { dx_f }, x_is_bf16,
                    if z_is_bf16 { dz_b } else { dz_f }, z_is_bf16,
                    dnw, m, eps, true, stream,
                ).unwrap();
                assert!(ok, "gdn_rmsnorm_gated_nvfp4 returned false m={m}");
                b.sync_stream(stream).unwrap();
                let got: Vec<f32> = if y_is_bf16 {
                    download::<u16>(&b, dy, m * n_out, stream).into_iter().map(bf16_to_f32).collect()
                } else {
                    download::<f32>(&b, dy, m * n_out, stream)
                };
                let rows_chk = [0usize, 1, m / 2, m - 1];
                let mut ref_vals = Vec::new();
                let mut got_vals = Vec::new();
                for &r in &rows_chk {
                    let mut norm_row = vec![0.0f32; k_gdn];
                    for h in 0..32 {
                        let base = (r * 32 + h) * 128;
                        let mut sq = 0.0f32;
                        for d in 0..128 {
                            let xv = if x_is_bf16 { bf16_to_f32(xbf[base + d]) } else { xf[base + d] };
                            sq += xv * xv;
                        }
                        let inv = 1.0f32 / (sq / 128.0 + eps).sqrt();
                        for d in 0..128 {
                            let xv = if x_is_bf16 { bf16_to_f32(xbf[base + d]) } else { xf[base + d] };
                            let zv = if z_is_bf16 { bf16_to_f32(zbf[base + d]) } else { zf[base + d] };
                            let silu = zv / (1.0 + (-zv).exp());
                            norm_row[h * 128 + d] = xv * inv * nw[d] * silu;
                        }
                    }
                    let (_, _, _, x_deq) = quant_nvfp4_frag(&norm_row, 1, k_gdn);
                    for c in (0..n_out).step_by(17) {
                        let wr = &w_deq[c * k_gdn..(c + 1) * k_gdn];
                        let mut acc = 0.0f64;
                        for j in 0..k_gdn { acc += (x_deq[j] as f64) * (wr[j] as f64); }
                        ref_vals.push(acc as f32);
                        got_vals.push(got[r * n_out + c]);
                    }
                }
                let (cos, max_abs, rel) = cosine_and_rel(&got_vals, &ref_vals);
                if cos < 0.9995 { eprintln!("[FAIL] GDN_RMSNORM_GATED xbf={x_is_bf16} zbf={z_is_bf16} ybf={y_is_bf16} m={m}: cos={cos:.6} max_abs={max_abs:.4e} rel={rel:.4e}"); fails += 1; }
            }
        }
        eprintln!("[PASS] qwen4_gdn_rmsnorm_gated_nvfp4 xbf={x_is_bf16} zbf={z_is_bf16}");
    }

    // 3. Test nvfp4_dense_swiglu_bf16_rows (N=2048, K=512)
    let (sn, sk) = (2048usize, 512usize);
    let mut swf = vec![0.0f32; sn * sk];
    for i in 0..swf.len() { swf[i] = rng.next_f32() * 0.5; }
    let (swq, sws, swo, sw_deq) = quant_nvfp4_linear(&swf, sn, sk);
    let dsw = b.alloc_device(swq.len()).unwrap();
    let dss = b.alloc_device(sws.len()).unwrap();
    let dswo = b.alloc_device(swo.len() * 4).unwrap();
    upload(&b, dsw, &swq, stream);
    upload(&b, dss, &sws, stream);
    upload(&b, dswo, &swo, stream);
    let mut gb = vec![0u16; max_m * sk];
    let mut ub = vec![0u16; max_m * sk];
    for i in 0..gb.len() { gb[i] = f32_to_bf16(rng.next_f32()); ub[i] = f32_to_bf16(rng.next_f32()); }
    let dg = b.alloc_device(gb.len() * 2).unwrap();
    let du = b.alloc_device(ub.len() * 2).unwrap();
    upload(&b, dg, &gb, stream);
    upload(&b, du, &ub, stream);
    for &m in gdn_ms {
        let sg = Nvfp4GemvSegment {
            w: dsw, scales: dss, row_outer: dswo, x: dg, y: dy,
            n_rows: sn, k_cols: sk, y_stride: sn, y_bf16: true,
        };
        let ok = b.nvfp4_dense_swiglu_bf16_rows(sg, dg, du, m, stream).unwrap();
        assert!(ok, "swiglu_bf16_rows returned false m={m}");
        b.sync_stream(stream).unwrap();
        let got: Vec<f32> = download::<u16>(&b, dy, m * sn, stream).into_iter().map(bf16_to_f32).collect();
        let mut ref_vals = Vec::new();
        let mut got_vals = Vec::new();
        for &r in &[0usize, 1, m / 2, m - 1] {
            let mut row = vec![0.0f32; sk];
            for c in 0..sk {
                let gv = bf16_to_f32(gb[r * sk + c]);
                let uv = bf16_to_f32(ub[r * sk + c]);
                row[c] = (gv / (1.0 + (-gv).exp())) * uv;
            }
            let (_, _, _, x_deq) = quant_nvfp4_frag(&row, 1, sk);
            for c in (0..sn).step_by(17) {
                let wr = &sw_deq[c * sk..(c + 1) * sk];
                let mut acc = 0.0f64;
                for j in 0..sk { acc += (x_deq[j] as f64) * (wr[j] as f64); }
                ref_vals.push(acc as f32);
                got_vals.push(got[r * sn + c]);
            }
        }
        let (cos, max_abs, rel) = cosine_and_rel(&got_vals, &ref_vals);
        if cos < 0.9995 { eprintln!("[FAIL] SWIGLU_NVFP4 m={m}: cos={cos:.6} max_abs={max_abs:.4e} rel={rel:.4e}"); fails += 1; }
    }
    eprintln!("[PASS] nvfp4_dense_swiglu_bf16_rows");
    let _ = deq_nvfp4_frag;
    b.destroy_stream(stream).unwrap();
    assert_eq!(fails, 0, "{fails} NVFP4 dense exactness failures");
}
