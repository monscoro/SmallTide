use smalltide_backend_cuda::CudaBackend;
use smalltide_core::backend::GemvSegment;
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

fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let round = bits.wrapping_add(0x7FFF + lsb);
    (round >> 16) as u16
}

fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[test]
fn strict_s2a_bf16_gemv_verify_exact() {
    let b = match CudaBackend::new(0) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("skipping strict_s2a_bf16_gemv_verify_exact: {e}");
            return;
        }
    };
    let stream = b.create_stream(QueueKind::Compute).unwrap();

    let shapes: &[(usize, &[usize], usize)] = &[
        (1, &[256], 2048),
        (5, &[256], 2048),
        (8, &[256], 2048),
        (5, &[512, 1, 256], 1024),
        (8, &[512, 1, 256], 1024),
        (16, &[512, 1, 256], 1024),
        (24, &[512, 1, 256], 1024),
        (32, &[512, 1, 256], 1024),
        (40, &[512, 1, 256], 1024),
        (48, &[512, 1, 256], 1024),
    ];

    for &(m, ns, k) in shapes {
        let mut x_host = vec![0.0f32; m * k];
        for r in 0..m {
            for c in 0..k {
                x_host[r * k + c] = (((r * 131 + c * 37) % 19) as f32 - 9.0) * 0.05;
            }
        }
        let d_x = b.alloc_device(m * k * 4).unwrap();
        upload(&b, d_x, &x_host, stream);

        let mut d_ws = Vec::new();
        let mut d_ys = Vec::new();
        let mut w_hosts = Vec::new();
        let mut segs = Vec::new();
        for (si, &n) in ns.iter().enumerate() {
            let mut w_u16 = vec![0u16; n * k];
            for row in 0..n {
                for c in 0..k {
                    let v = (((si * 97 + row * 53 + c * 17) % 23) as f32 - 11.0) * 0.04;
                    w_u16[row * k + c] = f32_to_bf16(v);
                }
            }
            let d_w = b.alloc_device((n * k * 2).next_multiple_of(32)).unwrap();
            upload(&b, d_w, &w_u16, stream);
            let d_y = b.alloc_device(m * n * 4).unwrap();
            segs.push(GemvSegment {
                w: d_w,
                row_scales: None,
                x: d_x,
                y: d_y,
                n_rows: n,
                k_cols: k,
                is_bf16: true,
            });
            d_ws.push(d_w);
            d_ys.push(d_y);
            w_hosts.push(w_u16);
        }

        if m == 1 {
            b.gemv_multi(&segs, stream).unwrap();
        } else {
            b.gemv_multi_rows(&segs, m, stream).unwrap();
        }
        b.sync_stream(stream).unwrap();

        for (si, &n) in ns.iter().enumerate() {
            let mut y_bytes = vec![0u8; m * n * 4];
            b.memcpy_d2h_sync(&mut y_bytes, d_ys[si], 0, stream).unwrap();
            let y_gpu: Vec<f32> = y_bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let mut max_diff = 0.0f32;
            for r in 0..m {
                for row in 0..n {
                    let mut acc = 0.0f32;
                    for c in 0..k {
                        let xv = bf16_to_f32(f32_to_bf16(x_host[r * k + c]));
                        let wv = bf16_to_f32(w_hosts[si][row * k + c]);
                        acc += xv * wv;
                    }
                    let d = (y_gpu[r * n + row] - acc).abs();
                    if d > max_diff {
                        max_diff = d;
                    }
                }
            }
            assert!(
                max_diff < 1e-3,
                "BF16 EFL2 mismatch m={m} seg={si} n={n} k={k}: max_diff={max_diff}"
            );
            b.free_device(d_ws[si]).unwrap();
            b.free_device(d_ys[si]).unwrap();
        }
        b.free_device(d_x).unwrap();
    }
}

#[test]
fn strict_s2a_lmhead_bf16_direct_argmax_and_draft_exact() {
    let b = match CudaBackend::new(0) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("skipping strict_s2a_lmhead_bf16_direct_argmax_and_draft_exact: {e}");
            return;
        }
    };
    let stream = b.create_stream(QueueKind::Compute).unwrap();
    let vocab = 4096usize;
    let k_cols = 2048usize;

    let mut w_u16 = vec![0u16; vocab * k_cols];
    for v in 0..vocab {
        for c in 0..k_cols {
            let val = (((v * 79 + c * 29) % 31) as f32 - 15.0) * 0.02;
            w_u16[v * k_cols + c] = f32_to_bf16(val);
        }
    }
    for r in 0..48usize {
        let target_v = (r * 83 + 17) % vocab;
        for c in 0..64 {
            w_u16[target_v * k_cols + c] = f32_to_bf16(0.5 + 0.005 * (r as f32));
        }
    }
    let d_w = b.alloc_device(vocab * k_cols * 2).unwrap();
    upload(&b, d_w, &w_u16, stream);

    let n_blk = k_cols / 64;
    let d_q4_w = b.alloc_device(vocab * (k_cols / 2)).unwrap();
    let d_q4_meta = b.alloc_device(vocab * n_blk * 4).unwrap();
    let d_q4_norms = b.alloc_device(vocab * 8).unwrap();
    b.lmhead_q4_cert_pack_bf16(d_q4_w, d_q4_meta, d_q4_norms, d_w, vocab, k_cols, stream).unwrap();

    let max_rows = 48usize;
    let max_cand = 256usize;
    let d_x = b.alloc_device(max_rows * k_cols * 4).unwrap();
    let d_logits = b.alloc_device(max_rows * vocab * 4).unwrap();
    let d_cands = b.alloc_device(max_rows * max_cand * 4).unwrap();
    let d_cnt = b.alloc_device(max_rows * 4).unwrap();
    let d_blb = b.alloc_device((6656 + max_rows * (k_cols / 2)) * 4).unwrap();
    let d_argmax_ref = b.alloc_device(max_rows * 4).unwrap();
    let d_argmax_dir = b.alloc_device(max_rows * 4).unwrap();
    let d_scratch = b.alloc_device(max_rows * 256 * 8).unwrap();

    let mut x_host = vec![0.0f32; max_rows * k_cols];
    for r in 0..max_rows {
        for c in 0..k_cols {
            x_host[r * k_cols + c] = (((r * 41 + c * 19) % 23) as f32 - 11.0) * 0.03;
        }
        for c in 0..64 {
            x_host[r * k_cols + c] = 0.8 + 0.01 * (r as f32);
        }
    }
    upload(&b, d_x, &x_host, stream);

    for &rows in &[1usize, 5, 16, 24, 32, 40, 48] {
        for &mc in &[256usize, 1] {
            b.lmhead_q4_cert_rows_bf16(
                d_logits, d_x, d_w, d_q4_w, d_q4_meta, d_q4_norms,
                d_cands, d_cnt, d_blb, rows, vocab, k_cols, mc, 0.0, stream,
            ).unwrap();
            b.argmax_rows_fast(d_argmax_ref, d_scratch, d_logits, rows, vocab, stream).unwrap();

            let ok = b.lmhead_q4_cert_greedy_argmax_bf16(
                d_argmax_dir, d_scratch, d_logits, d_x, d_w, d_q4_w, d_q4_meta, d_q4_norms,
                d_cands, d_cnt, d_blb, rows, vocab, k_cols, mc, stream,
            ).unwrap();
            assert!(ok, "lmhead_q4_cert_greedy_argmax_bf16 returned false for rows={rows}");
            b.sync_stream(stream).unwrap();

            let mut ref_b = vec![0u8; rows * 4];
            let mut dir_b = vec![0u8; rows * 4];
            b.memcpy_d2h_sync(&mut ref_b, d_argmax_ref.slice(0, rows * 4), 0, stream).unwrap();
            b.memcpy_d2h_sync(&mut dir_b, d_argmax_dir.slice(0, rows * 4), 0, stream).unwrap();
            if ref_b != dir_b {
                let mut cnt_b = vec![0u8; rows * 4];
                b.memcpy_d2h_sync(&mut cnt_b, d_cnt.slice(0, rows * 4), 0, stream).unwrap();
                let cnts: Vec<u32> = cnt_b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                let refs: Vec<u32> = ref_b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                let dirs: Vec<u32> = dir_b.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
                let mut lg_b = vec![0u8; rows * vocab * 4];
                b.memcpy_d2h_sync(&mut lg_b, d_logits.slice(0, rows * vocab * 4), 0, stream).unwrap();
                let lgs: Vec<f32> = lg_b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
                for r in 0..rows {
                    if refs[r] != dirs[r] {
                        let mut cpu_ref = 0.0f32;
                        let mut cpu_dir = 0.0f32;
                        for c in 0..k_cols {
                            cpu_ref += bf16_to_f32(w_u16[refs[r] as usize * k_cols + c]) * x_host[r * k_cols + c];
                            cpu_dir += bf16_to_f32(w_u16[dirs[r] as usize * k_cols + c]) * x_host[r * k_cols + c];
                        }
                        eprintln!("MISMATCH rows={rows} mc={mc} r={r} cnt={} ref={} (lg={} cpu={}) dir={} (lg={} cpu={})",
                            cnts[r], refs[r], lgs[r*vocab + refs[r] as usize], cpu_ref,
                            dirs[r], lgs[r*vocab + dirs[r] as usize], cpu_dir);
                    }
                }
                panic!("0-ULP BF16 argmax mismatch at rows={rows} max_cand={mc}");
            }
        }
    }

    let d_tv = b.alloc_device(48 * 16 * 4).unwrap();
    let d_ti = b.alloc_device(48 * 16 * 4).unwrap();
    let d_draft_sc = b.alloc_device(192 * 48 * 32 * 4 * 2).unwrap();
    for &rows in &[4usize, 24, 40] {
        b.lmhead_q4_draft_topk16_bf16(
            d_tv, d_ti, d_draft_sc, d_x, d_w, d_q4_w, d_q4_meta, d_blb,
            rows, vocab, 0, 0, k_cols, stream,
        ).unwrap();
        b.sync_stream(stream).unwrap();
        let mut tv_b = vec![0u8; rows * 16 * 4];
        let mut ti_b = vec![0u8; rows * 16 * 4];
        b.memcpy_d2h_sync(&mut tv_b, d_tv.slice(0, rows * 16 * 4), 0, stream).unwrap();
        b.memcpy_d2h_sync(&mut ti_b, d_ti.slice(0, rows * 16 * 4), 0, stream).unwrap();
        for r in 0..rows {
            let mut prev = f32::INFINITY;
            for j in 0..16 {
                let off = (r * 16 + j) * 4;
                let val = f32::from_le_bytes(tv_b[off..off + 4].try_into().unwrap());
                let idx = u32::from_le_bytes(ti_b[off..off + 4].try_into().unwrap()) as usize;
                assert!(idx < vocab, "invalid topk idx {idx}");
                assert!(val <= prev + 1e-6, "not sorted descending at r={r} j={j}");
                prev = val;
                let mut acc = 0.0f32;
                for c in 0..k_cols {
                    acc += bf16_to_f32(w_u16[idx * k_cols + c]) * x_host[r * k_cols + c];
                }
                assert!((val - acc).abs() < 1e-3, "draft top16 exact rescore mismatch r={r} j={j}: gpu={val} cpu={acc}");
            }
        }
    }

    for buf in [d_w, d_q4_w, d_q4_meta, d_q4_norms, d_x, d_logits, d_cands, d_cnt, d_blb, d_argmax_ref, d_argmax_dir, d_scratch, d_tv, d_ti, d_draft_sc] {
        b.free_device(buf).unwrap();
    }
}
