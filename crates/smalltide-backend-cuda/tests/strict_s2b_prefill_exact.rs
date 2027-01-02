use smalltide_backend_cuda::CudaBackend;
use smalltide_core::{ComputeBackend, DeviceBuf, QueueKind, Stream};

fn as_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn upload<T>(b: &CudaBackend, dst: DeviceBuf, data: &[T], stream: Stream) {
    let bytes = as_bytes(data);
    let p = b.alloc_pinned(bytes.len().max(1)).unwrap();
    if !bytes.is_empty() {
        unsafe {
            b.pinned_as_mut_slice(p).unwrap()[..bytes.len()].copy_from_slice(bytes);
        }
        b.memcpy_h2d_async(dst, 0, p, 0, bytes.len(), stream).unwrap();
        b.sync_stream(stream).unwrap();
    }
    b.free_pinned(p).unwrap();
}

fn download<T: Clone + Default>(b: &CudaBackend, src: DeviceBuf, len: usize, stream: Stream) -> Vec<T> {
    let bytes = len * std::mem::size_of::<T>();
    let p = b.alloc_pinned(bytes.max(1)).unwrap();
    b.memcpy_d2h_async(p, 0, src, 0, bytes, stream).unwrap();
    b.sync_stream(stream).unwrap();
    let mut out = vec![T::default(); len];
    unsafe {
        let sl = b.pinned_as_mut_slice(p).unwrap();
        std::ptr::copy_nonoverlapping(sl.as_ptr(), out.as_mut_ptr() as *mut u8, bytes);
    }
    b.free_pinned(p).unwrap();
    out
}

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let round = bits.wrapping_add(0x7FFF + lsb);
    (round >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn strict_s2b_gdn_rmsnorm_gated_bf16_exact() {
    let b = match CudaBackend::new(0) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("skipping strict_s2b_gdn_rmsnorm_gated_bf16_exact: {e}");
            return;
        }
    };
    let stream = b.create_stream(QueueKind::Compute).unwrap();
    let rows = 5usize;
    let n_heads = 32usize;
    let head_dim = 128usize;
    let total = rows * n_heads * head_dim;
    let eps = 1e-6f32;

    let x_f32: Vec<f32> = (0..total).map(|i| 0.1f32 * (((i * 7) % 19) as f32 - 9.0)).collect();
    let z_f32: Vec<f32> = (0..total).map(|i| 0.15f32 * (((i * 11) % 17) as f32 - 8.0)).collect();
    let w_f32: Vec<f32> = (0..head_dim).map(|i| 0.5f32 + 0.01f32 * (i as f32)).collect();
    let x_bf16: Vec<u16> = x_f32.iter().copied().map(f32_to_bf16).collect();
    let z_bf16: Vec<u16> = z_f32.iter().copied().map(f32_to_bf16).collect();

    let d_out = b.alloc_device(total * 2).unwrap();
    let d_xf = b.alloc_device(total * 4).unwrap();
    let d_zf = b.alloc_device(total * 4).unwrap();
    let d_xb = b.alloc_device(total * 2).unwrap();
    let d_zb = b.alloc_device(total * 2).unwrap();
    let d_w = b.alloc_device(head_dim * 4).unwrap();
    upload(&b, d_xf, &x_f32, stream);
    upload(&b, d_zf, &z_f32, stream);
    upload(&b, d_xb, &x_bf16, stream);
    upload(&b, d_zb, &z_bf16, stream);
    upload(&b, d_w, &w_f32, stream);

    for (x_is_bf16, z_is_bf16) in [(true, true), (true, false), (false, true), (false, false)] {
        let ok = b
            .qwen4_gdn_rmsnorm_gated_bf16(
                d_out,
                if x_is_bf16 { d_xb } else { d_xf },
                x_is_bf16,
                if z_is_bf16 { d_zb } else { d_zf },
                z_is_bf16,
                d_w,
                rows,
                eps,
                true,
                stream,
            )
            .unwrap();
        assert!(ok, "gdn_rmsnorm_gated_bf16 should succeed");
        let got: Vec<u16> = download(&b, d_out, total, stream);
        let mut max_err = 0.0f32;
        for r in 0..rows {
            for h in 0..n_heads {
                let base = (r * n_heads + h) * head_dim;
                let mut sq = 0.0f32;
                for d in 0..head_dim {
                    let xv = if x_is_bf16 { bf16_to_f32(x_bf16[base + d]) } else { x_f32[base + d] };
                    sq += xv * xv;
                }
                let inv = 1.0f32 / (sq / head_dim as f32 + eps).sqrt();
                for d in 0..head_dim {
                    let xv = if x_is_bf16 { bf16_to_f32(x_bf16[base + d]) } else { x_f32[base + d] };
                    let zv = if z_is_bf16 { bf16_to_f32(z_bf16[base + d]) } else { z_f32[base + d] };
                    let ref_v = xv * inv * w_f32[d] * (zv * sigmoid(zv));
                    let err = (bf16_to_f32(got[base + d]) - ref_v).abs();
                    if err > max_err {
                        max_err = err;
                    }
                }
            }
        }
        assert!(max_err < 0.02, "gdn_rmsnorm_gated_bf16 ({x_is_bf16},{z_is_bf16}) max_err={max_err}");
    }
}

#[test]
fn strict_s2b_hc_invrms_and_up_prefill_bf16_exact() {
    let b = match CudaBackend::new(0) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("skipping strict_s2b_hc_invrms_and_up_prefill_bf16_exact: {e}");
            return;
        }
    };
    let stream = b.create_stream(QueueKind::Compute).unwrap();
    let rows = 67usize; // odd tail!
    let c = 4usize;
    let h = 2048usize;
    let hc = c * h;
    let lr = 256usize;
    let eps = 1e-6f32;

    let hyp: Vec<u16> = (0..rows * hc).map(|i| f32_to_bf16(0.1 * ((i % 19) as f32 - 9.0))).collect();
    let y: Vec<u16> = (0..rows * h).map(|i| f32_to_bf16(0.05 * ((i % 17) as f32 - 8.0))).collect();
    let inj: Vec<f32> = (0..rows * 16).map(|i| 0.2 * ((i % 9) as f32 - 4.0)).collect();
    let nw: Vec<f32> = (0..hc).map(|i| 0.05 * ((i % 15) as f32 - 7.0)).collect();
    let wd: Vec<u16> = (0..lr * hc).map(|i| f32_to_bf16(0.01 * ((i % 13) as f32 - 6.0))).collect();
    let wu: Vec<u16> = (0..hc * lr).map(|i| f32_to_bf16(0.02 * ((i % 11) as f32 - 5.0))).collect();
    let winj: Vec<u16> = (0..16 * hc).map(|i| f32_to_bf16(0.01 * ((i % 7) as f32 - 3.0))).collect();

    let d_hyp = b.alloc_device(hyp.len() * 2).unwrap();
    let d_y = b.alloc_device(y.len() * 2).unwrap();
    let d_inj = b.alloc_device(inj.len() * 4).unwrap();
    let d_inv = b.alloc_device(rows * 4 * 4).unwrap();
    let d_nw = b.alloc_device(nw.len() * 4).unwrap();
    let d_wd = b.alloc_device(wd.len() * 2).unwrap();
    let d_wu = b.alloc_device(wu.len() * 2).unwrap();
    let d_winj = b.alloc_device(winj.len() * 2).unwrap();
    let d_down = b.alloc_device(rows * lr * 4).unwrap();
    let d_xm = b.alloc_device(rows * h * 2).unwrap();
    let d_hn_bf16 = b.alloc_device(rows * hc * 2).unwrap();
    let d_xm2 = b.alloc_device(rows * h * 2).unwrap();

    upload(&b, d_hyp, &hyp, stream);
    upload(&b, d_y, &y, stream);
    upload(&b, d_inj, &inj, stream);
    upload(&b, d_nw, &nw, stream);
    upload(&b, d_wd, &wd, stream);
    upload(&b, d_wu, &wu, stream);
    upload(&b, d_winj, &winj, stream);

    // Run zero-h_norm invrms fused strip (in-place next_inj_out == d_inj!)
    assert!(b.qwen4_hc_inject_invrms_ninj_bf16(d_hyp, d_y, false, d_inj, d_inv, d_nw, Some((d_inj, d_winj)), rows, eps, stream).unwrap());
    assert!(b.qwen4_hc_down_invrms_bf16(d_down, d_hyp, d_inv, d_nw, d_wd, rows, stream).unwrap());
    assert!(b.qwen4_hc_up_invrms_bf16(d_xm, true, d_down, d_wu, d_hyp, d_inv, d_nw, rows, stream).unwrap());

    let got_ninj: Vec<f32> = download(&b, d_inj, rows * 16, stream);
    let got_down: Vec<f32> = download(&b, d_down, rows * lr, stream);
    let got_xm: Vec<u16> = download(&b, d_xm, rows * h, stream);

    // Also test qwen4_hc_up_mix_reduce_bf16_prefill using CPU-computed h_norm_bf16
    let mut hnorm_bf16 = vec![0u16; rows * hc];
    let mut max_err_ninj = 0.0f32;
    let mut max_err_down = 0.0f32;
    let mut max_err_xm = 0.0f32;
    for r in [0usize, 31, 66] {
        let mut hnorm = vec![0.0f32; hc];
        for s in 0..c {
            let ws = 2.0 * sigmoid(inj[r * 16 + s] * 0.25);
            let mut sq = 0.0f64;
            let mut hv = vec![0.0f32; h];
            for d in 0..h {
                hv[d] = bf16_to_f32(hyp[(r * c + s) * h + d]) + ws * bf16_to_f32(y[r * h + d]);
                sq += (hv[d] as f64) * (hv[d] as f64);
            }
            let inv = 1.0f32 / ((sq / h as f64) as f32 + eps).sqrt();
            for d in 0..h {
                let v = hv[d] * inv * (1.0 + nw[s * h + d]);
                hnorm[s * h + d] = v;
                hnorm_bf16[r * hc + s * h + d] = f32_to_bf16(v);
            }
        }
        for j in 0..4 {
            let mut rf = 0.0f32;
            for k in 0..hc {
                rf += hnorm[k] * bf16_to_f32(winj[j * hc + k]);
            }
            max_err_ninj = max_err_ninj.max((got_ninj[r * 16 + j] - rf).abs());
        }
        let mut down_s = vec![0.0f32; lr];
        for n in 0..lr {
            let mut rf = 0.0f32;
            for k in 0..hc {
                rf += hnorm[k] * bf16_to_f32(wd[n * hc + k]);
            }
            max_err_down = max_err_down.max((got_down[r * lr + n] - rf).abs());
            let v = rf * 0.25;
            down_s[n] = v * sigmoid(v);
        }
        for d in 0..h {
            let mut acc = 0.0f32;
            for s in 0..c {
                let mut u = 0.0f32;
                for k in 0..lr {
                    u += down_s[k] * bf16_to_f32(wu[(s * h + d) * lr + k]);
                }
                acc += sigmoid(u) * hnorm[s * h + d];
            }
            max_err_xm = max_err_xm.max((bf16_to_f32(got_xm[r * h + d]) - acc * 0.25).abs());
        }
    }
    assert!(max_err_ninj < 1e-2, "err_ninj={max_err_ninj}");
    assert!(max_err_down < 0.05, "err_down={max_err_down}");
    assert!(max_err_xm < 0.01, "err_xm={max_err_xm}");

    upload(&b, d_hn_bf16, &hnorm_bf16, stream);
    assert!(b.qwen4_hc_up_mix_reduce_bf16_prefill(d_xm2, true, d_down, d_wu, d_hn_bf16, rows, c, h, stream).unwrap());
    let got_xm2: Vec<u16> = download(&b, d_xm2, rows * h, stream);
    let mut diff_up = 0.0f32;
    for r in [0usize, 31, 66] {
        for d in 0..h {
            diff_up = diff_up.max((bf16_to_f32(got_xm[r * h + d]) - bf16_to_f32(got_xm2[r * h + d])).abs());
        }
    }
    assert!(diff_up < 0.01, "invrms vs h_norm hc_up diff={diff_up}");
}

#[test]
fn strict_s2b_qsa_attn_prefill_bq4_bf16_exact() {
    let b = match CudaBackend::new(0) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("skipping strict_s2b_qsa_attn_prefill_bq4_bf16_exact: {e}");
            return;
        }
    };
    let stream = b.create_stream(QueueKind::Compute).unwrap();
    let rows = 37usize;
    let pos0 = 64usize;
    let n_q_heads = 16usize;
    let n_kv_heads = 2usize;
    let head_dim = 256usize;
    let total_pos = pos0 + rows;
    let n_pages = total_pos.div_ceil(64);
    let page_table: Vec<u32> = (0..n_pages as u32).collect();

    let q: Vec<f32> = (0..rows * n_q_heads * head_dim).map(|i| 0.08 * (((i * 3) % 19) as f32 - 9.0)).collect();
    let gate: Vec<f32> = (0..rows * n_q_heads * head_dim).map(|i| 0.1 * (((i * 5) % 13) as f32 - 6.0)).collect();
    let k_bf16: Vec<u16> = (0..n_pages * 64 * n_kv_heads * head_dim).map(|i| f32_to_bf16(0.07 * (((i * 7) % 17) as f32 - 8.0))).collect();
    let v_bf16: Vec<u16> = (0..n_pages * 64 * n_kv_heads * head_dim).map(|i| f32_to_bf16(0.06 * (((i * 11) % 15) as f32 - 7.0))).collect();

    let d_q = b.alloc_device(q.len() * 4).unwrap();
    let d_g = b.alloc_device(gate.len() * 4).unwrap();
    let d_k = b.alloc_device(k_bf16.len() * 2).unwrap();
    let d_v = b.alloc_device(v_bf16.len() * 2).unwrap();
    let d_pt = b.alloc_device(page_table.len() * 4).unwrap();
    let d_out_bf16 = b.alloc_device(rows * n_q_heads * head_dim * 2).unwrap();
    upload(&b, d_q, &q, stream);
    upload(&b, d_g, &gate, stream);
    upload(&b, d_k, &k_bf16, stream);
    upload(&b, d_v, &v_bf16, stream);
    upload(&b, d_pt, &page_table, stream);

    // Dense mode (topk_groups = None)
    assert!(b.qwen4_qsa_attn_prefill_bq4_bf16_out(d_out_bf16, d_q, d_g, d_k, d_v, d_pt, None, n_q_heads, n_kv_heads, pos0, rows, 512, stream).unwrap());
    let got_dense: Vec<u16> = download(&b, d_out_bf16, rows * n_q_heads * head_dim, stream);

    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let mut max_err = 0.0f32;
    for r in [0usize, 15, 36] {
        let pos = pos0 + r;
        for qh in [0usize, 7, 8, 15] {
            let kvh = qh / 8;
            let q_off = (r * n_q_heads + qh) * head_dim;
            let mut scores = vec![0.0f32; pos + 1];
            let mut mx = f32::NEG_INFINITY;
            for kv_p in 0..=pos {
                let k_off = (kv_p * n_kv_heads + kvh) * head_dim;
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += q[q_off + d] * bf16_to_f32(k_bf16[k_off + d]);
                }
                let s = dot * scale;
                scores[kv_p] = s;
                mx = mx.max(s);
            }
            let mut denom = 0.0f32;
            for s in &mut scores {
                *s = (*s - mx).exp();
                denom += *s;
            }
            for d in 0..head_dim {
                let mut acc = 0.0f32;
                for kv_p in 0..=pos {
                    let v_off = (kv_p * n_kv_heads + kvh) * head_dim;
                    acc += scores[kv_p] * bf16_to_f32(v_bf16[v_off + d]);
                }
                let ref_v = (acc / denom) * sigmoid(gate[q_off + d]);
                max_err = max_err.max((bf16_to_f32(got_dense[q_off + d]) - ref_v).abs());
            }
        }
    }
    assert!(max_err < 0.005, "bq4_bf16 dense max_err={max_err}");
}

#[test]
fn strict_s2b_swiglu_and_shared_gate_bf16_exact() {
    let b = match CudaBackend::new(0) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("skipping strict_s2b_swiglu_and_shared_gate_bf16_exact: {e}");
            return;
        }
    };
    let stream = b.create_stream(QueueKind::Compute).unwrap();
    let rows = 13usize;
    let k = 2048usize;
    let g: Vec<u16> = (0..rows * k).map(|i| f32_to_bf16(0.1 * ((i % 19) as f32 - 9.0))).collect();
    let u: Vec<u16> = (0..rows * k).map(|i| f32_to_bf16(0.1 * ((i % 13) as f32 - 6.0))).collect();
    let w: Vec<u16> = (0..k).map(|i| f32_to_bf16(0.05 * ((i % 11) as f32 - 5.0))).collect();

    let d_g = b.alloc_device(g.len() * 2).unwrap();
    let d_u = b.alloc_device(u.len() * 2).unwrap();
    let d_w = b.alloc_device(w.len() * 2).unwrap();
    let d_sg = b.alloc_device(rows * 16 * 4).unwrap();
    upload(&b, d_g, &g, stream);
    upload(&b, d_u, &u, stream);
    upload(&b, d_w, &w, stream);

    // shared_gate_bf16_rows before in-place swiglu
    assert!(b.qwen4_shared_gate_bf16_rows(d_sg, d_g, d_w, rows, k, stream).unwrap());
    let got_sg: Vec<f32> = download(&b, d_sg, rows * 16, stream);
    let mut max_sg_err = 0.0f32;
    for r in 0..rows {
        let mut rf = 0.0f32;
        for c in 0..k {
            rf += bf16_to_f32(g[r * k + c]) * bf16_to_f32(w[c]);
        }
        max_sg_err = max_sg_err.max((got_sg[r * 16] - rf).abs());
    }
    assert!(max_sg_err < 1e-3, "shared_gate_bf16 max_err={max_sg_err}");

    // in-place swiglu_bf16_to_bf16_rows
    assert!(b.qwen4_swiglu_bf16_to_bf16_rows(d_g, d_g, d_u, rows * k, stream).unwrap());
    let got_sw: Vec<u16> = download(&b, d_g, rows * k, stream);
    let mut max_sw_err = 0.0f32;
    for i in 0..rows * k {
        let gv = bf16_to_f32(g[i]);
        let uv = bf16_to_f32(u[i]);
        let rf = gv * sigmoid(gv) * uv;
        max_sw_err = max_sw_err.max((bf16_to_f32(got_sw[i]) - rf).abs());
    }
    assert!(max_sw_err < 0.01, "swiglu_bf16 max_err={max_sw_err}");
}
