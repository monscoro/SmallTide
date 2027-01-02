//! Dynamic loader and cached plan runner for NVIDIA cuBLASLt (`libcublasLt.so.13` / `cublasLt64_13.dll`).
//!
//! Zero build-time link dependency on cuBLASLt: loaded dynamically via `libloading` at runtime
//! and gracefully disabled whenever unavailable (Windows without CUDA 13, older toolkits, non-Blackwell GPUs).

use crate::ffi::{check_cu, CuStream};
use libloading::{Library, Symbol};
use smalltide_core::{Result, SmallTideError};
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::sync::Mutex;

pub type CublasStatus = c_int;
pub type CublasLtHandleT = *mut c_void;
pub type CublasLtMatmulDescT = *mut c_void;
pub type CublasLtMatrixLayoutT = *mut c_void;
pub type CublasLtMatmulPreferenceT = *mut c_void;

pub const CUBLAS_STATUS_SUCCESS: CublasStatus = 0;

// Exact ABI constants from CUDA 13.0 cublasLt.h / cublas_api.h / library_types.h
const CUBLAS_COMPUTE_32F: c_int = 68;
const CUDA_R_32F: c_int = 0;
const CUDA_R_16BF: c_int = 14;
const CUDA_R_8F_E4M3: c_int = 28;

const CUBLAS_OP_N: c_int = 0;
const CUBLAS_OP_T: c_int = 1;

const CUBLASLT_MATMUL_DESC_TRANSA: c_int = 3;
const CUBLASLT_MATMUL_DESC_TRANSB: c_int = 4;
const CUBLASLT_MATMUL_DESC_A_SCALE_POINTER: c_int = 17;
const CUBLASLT_MATMUL_DESC_B_SCALE_POINTER: c_int = 18;
const CUBLASLT_MATMUL_DESC_FAST_ACCUM: c_int = 25;
const CUBLASLT_MATMUL_DESC_A_SCALE_MODE: c_int = 31;
const CUBLASLT_MATMUL_DESC_B_SCALE_MODE: c_int = 32;

const CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0: i32 = 2;
const CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES: c_int = 1;

pub const MXFP8_WORKSPACE_BYTES: usize = 64 * 1024 * 1024;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct CublasLtMatmulAlgo {
    pub data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CublasLtMatmulHeuristicResult {
    algo: CublasLtMatmulAlgo,
    workspace_size: usize,
    state: CublasStatus,
    waves_count: f32,
    reserved: [i32; 4],
}

struct CublasLtFns {
    lt_create: unsafe extern "C" fn(*mut CublasLtHandleT) -> CublasStatus,
    lt_destroy: unsafe extern "C" fn(CublasLtHandleT) -> CublasStatus,
    desc_create: unsafe extern "C" fn(*mut CublasLtMatmulDescT, c_int, c_int) -> CublasStatus,
    desc_destroy: unsafe extern "C" fn(CublasLtMatmulDescT) -> CublasStatus,
    desc_set_attr: unsafe extern "C" fn(CublasLtMatmulDescT, c_int, *const c_void, usize) -> CublasStatus,
    layout_create: unsafe extern "C" fn(*mut CublasLtMatrixLayoutT, c_int, u64, u64, i64) -> CublasStatus,
    layout_destroy: unsafe extern "C" fn(CublasLtMatrixLayoutT) -> CublasStatus,
    pref_create: unsafe extern "C" fn(*mut CublasLtMatmulPreferenceT) -> CublasStatus,
    pref_destroy: unsafe extern "C" fn(CublasLtMatmulPreferenceT) -> CublasStatus,
    pref_set_attr: unsafe extern "C" fn(CublasLtMatmulPreferenceT, c_int, *const c_void, usize) -> CublasStatus,
    get_heuristic: unsafe extern "C" fn(
        CublasLtHandleT,
        CublasLtMatmulDescT,
        CublasLtMatrixLayoutT,
        CublasLtMatrixLayoutT,
        CublasLtMatrixLayoutT,
        CublasLtMatrixLayoutT,
        CublasLtMatmulPreferenceT,
        c_int,
        *mut CublasLtMatmulHeuristicResult,
        *mut c_int,
    ) -> CublasStatus,
    matmul: unsafe extern "C" fn(
        CublasLtHandleT,
        CublasLtMatmulDescT,
        *const c_void,
        *const c_void,
        CublasLtMatrixLayoutT,
        *const c_void,
        CublasLtMatrixLayoutT,
        *const c_void,
        *const c_void,
        CublasLtMatrixLayoutT,
        *mut c_void,
        CublasLtMatrixLayoutT,
        *const CublasLtMatmulAlgo,
        *mut c_void,
        usize,
        CuStream,
    ) -> CublasStatus,
}

#[derive(Clone, Copy)]
struct CachedPlan {
    op_desc: CublasLtMatmulDescT,
    a_desc: CublasLtMatrixLayoutT,
    b_desc: CublasLtMatrixLayoutT,
    d_desc: CublasLtMatrixLayoutT,
    algo: CublasLtMatmulAlgo,
    ws_bytes: usize,
}

unsafe impl Send for CachedPlan {}

struct InnerState {
    handle: CublasLtHandleT,
    plans: HashMap<(u32, u32, u32), CachedPlan>,
}

unsafe impl Send for InnerState {}

pub struct CublasLtRunner {
    _lib: Library,
    fns: CublasLtFns,
    inner: Mutex<InnerState>,
}

unsafe impl Send for CublasLtRunner {}
unsafe impl Sync for CublasLtRunner {}

impl CublasLtRunner {
    /// Dynamically loads `libcublasLt.so.13` (fallback `libcublasLt.so`) on Linux, or `cublasLt64_13.dll` on Windows.
    pub fn try_load() -> Option<Self> {
        #[cfg(target_os = "linux")]
        let candidates = [
            "libcublasLt.so.13",
            "/usr/local/cuda/lib64/libcublasLt.so.13",
            "/usr/local/cuda/targets/sbsa-linux/lib/libcublasLt.so.13",
            "libcublasLt.so",
        ];
        #[cfg(windows)]
        let candidates = ["cublasLt64_13.dll"];
        #[cfg(not(any(target_os = "linux", windows)))]
        let candidates: [&str; 0] = [];

        let mut loaded = None;
        for name in candidates {
            if let Ok(lib) = unsafe { Library::new(name) } {
                loaded = Some(lib);
                break;
            }
        }
        let lib = loaded?;

        let fns = unsafe {
            macro_rules! sym {
                ($s:expr) => {{
                    let sym: Symbol<_> = lib.get($s).ok()?;
                    *sym
                }};
            }
            CublasLtFns {
                lt_create: sym!(b"cublasLtCreate\0"),
                lt_destroy: sym!(b"cublasLtDestroy\0"),
                desc_create: sym!(b"cublasLtMatmulDescCreate\0"),
                desc_destroy: sym!(b"cublasLtMatmulDescDestroy\0"),
                desc_set_attr: sym!(b"cublasLtMatmulDescSetAttribute\0"),
                layout_create: sym!(b"cublasLtMatrixLayoutCreate\0"),
                layout_destroy: sym!(b"cublasLtMatrixLayoutDestroy\0"),
                pref_create: sym!(b"cublasLtMatmulPreferenceCreate\0"),
                pref_destroy: sym!(b"cublasLtMatmulPreferenceDestroy\0"),
                pref_set_attr: sym!(b"cublasLtMatmulPreferenceSetAttribute\0"),
                get_heuristic: sym!(b"cublasLtMatmulAlgoGetHeuristic\0"),
                matmul: sym!(b"cublasLtMatmul\0"),
            }
        };

        let mut handle: CublasLtHandleT = std::ptr::null_mut();
        let st = unsafe { (fns.lt_create)(&mut handle) };
        if st != CUBLAS_STATUS_SUCCESS || handle.is_null() {
            return None;
        }
        Some(Self {
            _lib: lib,
            fns,
            inner: Mutex::new(InnerState {
                handle,
                plans: HashMap::new(),
            }),
        })
    }

    /// Computes row-major `D_bf16[m, n] = X_e4m3[m, k] @ W_e4m3[n, k]^T` with MXFP8 `VEC32_UE8M0`
    /// swizzled 128x4 block-32 scale factors (`w_sf`, `x_sf`).
    /// Automatically benchmarks up to 8 heuristic algos the first time `(m, n, k)` is seen and caches the fastest.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_mxfp8_bf16(
        &self,
        rt: &crate::ffi::CudaRuntime,
        d_ptr: u64,
        x_ptr: u64,
        x_sf_ptr: u64,
        w_ptr: u64,
        w_sf_ptr: u64,
        ws_ptr: u64,
        ws_max_bytes: usize,
        m: usize,
        n: usize,
        k: usize,
        stream: CuStream,
    ) -> Result<bool> {
        let key = (m as u32, n as u32, k as u32);
        let mut st = self.inner.lock().unwrap();
        let handle = st.handle;
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;

        let plan = if let Some(&p) = st.plans.get(&key) {
            p
        } else {
            let mut op_desc: CublasLtMatmulDescT = std::ptr::null_mut();
            let mut a_desc: CublasLtMatrixLayoutT = std::ptr::null_mut();
            let mut b_desc: CublasLtMatrixLayoutT = std::ptr::null_mut();
            let mut d_desc: CublasLtMatrixLayoutT = std::ptr::null_mut();
            let mut pref: CublasLtMatmulPreferenceT = std::ptr::null_mut();

            let ok = unsafe {
                let s0 = (self.fns.desc_create)(&mut op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
                if s0 != CUBLAS_STATUS_SUCCESS { return Ok(false); }
                let ta: i32 = CUBLAS_OP_T;
                let tb: i32 = CUBLAS_OP_N;
                let fast: i8 = 1;
                let smode: i32 = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
                let mut ok = true;
                ok &= (self.fns.desc_set_attr)(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &ta as *const _ as *const c_void, 4) == CUBLAS_STATUS_SUCCESS;
                ok &= (self.fns.desc_set_attr)(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &tb as *const _ as *const c_void, 4) == CUBLAS_STATUS_SUCCESS;
                ok &= (self.fns.desc_set_attr)(op_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast as *const _ as *const c_void, 1) == CUBLAS_STATUS_SUCCESS;
                ok &= (self.fns.desc_set_attr)(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode as *const _ as *const c_void, 4) == CUBLAS_STATUS_SUCCESS;
                ok &= (self.fns.desc_set_attr)(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode as *const _ as *const c_void, 4) == CUBLAS_STATUS_SUCCESS;
                // Set scale pointers before heuristic query (required by cuBLASLt MXFP8 validators).
                let pa = w_sf_ptr as *const c_void;
                let pb = x_sf_ptr as *const c_void;
                ok &= (self.fns.desc_set_attr)(op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pa as *const _ as *const c_void, 8) == CUBLAS_STATUS_SUCCESS;
                ok &= (self.fns.desc_set_attr)(op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pb as *const _ as *const c_void, 8) == CUBLAS_STATUS_SUCCESS;
                // Col-major D[n, m] = W[k, n]^T * X[k, m] == row-major D[m, n] = X[m, k] @ W[n, k]^T
                ok &= (self.fns.layout_create)(&mut a_desc, CUDA_R_8F_E4M3, k as u64, n as u64, k as i64) == CUBLAS_STATUS_SUCCESS;
                ok &= (self.fns.layout_create)(&mut b_desc, CUDA_R_8F_E4M3, k as u64, m as u64, k as i64) == CUBLAS_STATUS_SUCCESS;
                ok &= (self.fns.layout_create)(&mut d_desc, CUDA_R_16BF, n as u64, m as u64, n as i64) == CUBLAS_STATUS_SUCCESS;
                ok &= (self.fns.pref_create)(&mut pref) == CUBLAS_STATUS_SUCCESS;
                if ok {
                    let ws = ws_max_bytes;
                    ok &= (self.fns.pref_set_attr)(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws as *const _ as *const c_void, std::mem::size_of::<usize>()) == CUBLAS_STATUS_SUCCESS;
                }
                ok
            };
            if !ok {
                unsafe {
                    if !pref.is_null() { (self.fns.pref_destroy)(pref); }
                    if !d_desc.is_null() { (self.fns.layout_destroy)(d_desc); }
                    if !b_desc.is_null() { (self.fns.layout_destroy)(b_desc); }
                    if !a_desc.is_null() { (self.fns.layout_destroy)(a_desc); }
                    if !op_desc.is_null() { (self.fns.desc_destroy)(op_desc); }
                }
                return Ok(false);
            }

            let mut results = [CublasLtMatmulHeuristicResult::default(); 8];
            let mut nres: c_int = 0;
            let hst = unsafe {
                (self.fns.get_heuristic)(
                    handle, op_desc, a_desc, b_desc, d_desc, d_desc, pref, 8, results.as_mut_ptr(), &mut nres,
                )
            };
            unsafe { (self.fns.pref_destroy)(pref); }
            if hst != CUBLAS_STATUS_SUCCESS || nres <= 0 {
                unsafe {
                    (self.fns.layout_destroy)(d_desc);
                    (self.fns.layout_destroy)(b_desc);
                    (self.fns.layout_destroy)(a_desc);
                    (self.fns.desc_destroy)(op_desc);
                }
                return Ok(false);
            }

            // Pick fastest valid heuristic algo on real hardware (typically +10..20% over results[0]!).
            let mut best_idx: Option<usize> = None;
            let mut best_ms: f32 = f32::MAX;
            let (mut ev0, mut ev1): (crate::ffi::CuEvent, crate::ffi::CuEvent) = (std::ptr::null_mut(), std::ptr::null_mut());
            let have_events = unsafe { (rt.cu_event_create)(&mut ev0, 0) == 0 && (rt.cu_event_create)(&mut ev1, 0) == 0 };

            for i in 0..(nres as usize) {
                let r = &results[i];
                if r.state != CUBLAS_STATUS_SUCCESS || r.workspace_size > ws_max_bytes {
                    continue;
                }
                let s1 = unsafe {
                    (self.fns.matmul)(
                        handle, op_desc,
                        &alpha as *const _ as *const c_void,
                        w_ptr as *const c_void, a_desc,
                        x_ptr as *const c_void, b_desc,
                        &beta as *const _ as *const c_void,
                        d_ptr as *const c_void, d_desc,
                        d_ptr as *mut c_void, d_desc,
                        &r.algo, ws_ptr as *mut c_void, r.workspace_size, stream,
                    )
                };
                if s1 != CUBLAS_STATUS_SUCCESS {
                    continue;
                }
                if have_events {
                    let _ = check_cu(unsafe { (rt.cu_stream_synchronize)(stream) }, "mxfp8 tune warmup");
                    unsafe { let _ = (rt.cu_event_record)(ev0, stream); }
                    let mut ok_run = true;
                    for _ in 0..3 {
                        let sr = unsafe {
                            (self.fns.matmul)(
                                handle, op_desc,
                                &alpha as *const _ as *const c_void,
                                w_ptr as *const c_void, a_desc,
                                x_ptr as *const c_void, b_desc,
                                &beta as *const _ as *const c_void,
                                d_ptr as *const c_void, d_desc,
                                d_ptr as *mut c_void, d_desc,
                                &r.algo, ws_ptr as *mut c_void, r.workspace_size, stream,
                            )
                        };
                        if sr != CUBLAS_STATUS_SUCCESS { ok_run = false; break; }
                    }
                    unsafe {
                        let _ = (rt.cu_event_record)(ev1, stream);
                        let _ = (rt.cu_event_synchronize)(ev1);
                    }
                    if ok_run {
                        let mut ms = f32::MAX;
                        unsafe { let _ = (rt.cu_event_elapsed_time)(&mut ms, ev0, ev1); }
                        if ms < best_ms {
                            best_ms = ms;
                            best_idx = Some(i);
                        }
                    }
                } else {
                    best_idx = Some(i);
                    break;
                }
            }
            if have_events {
                unsafe {
                    if !ev0.is_null() { let _ = (rt.cu_event_destroy)(ev0); }
                    if !ev1.is_null() { let _ = (rt.cu_event_destroy)(ev1); }
                }
            }
            let Some(bi) = best_idx else {
                unsafe {
                    (self.fns.layout_destroy)(d_desc);
                    (self.fns.layout_destroy)(b_desc);
                    (self.fns.layout_destroy)(a_desc);
                    (self.fns.desc_destroy)(op_desc);
                }
                return Ok(false);
            };
            let p = CachedPlan {
                op_desc,
                a_desc,
                b_desc,
                d_desc,
                algo: results[bi].algo,
                ws_bytes: results[bi].workspace_size,
            };
            st.plans.insert(key, p);
            p
        };

        // Update scale pointers and launch cached plan.
        let pa = w_sf_ptr as *const c_void;
        let pb = x_sf_ptr as *const c_void;
        unsafe {
            let sa = (self.fns.desc_set_attr)(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pa as *const _ as *const c_void, 8);
            let sb = (self.fns.desc_set_attr)(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pb as *const _ as *const c_void, 8);
            if sa != CUBLAS_STATUS_SUCCESS || sb != CUBLAS_STATUS_SUCCESS {
                return Err(SmallTideError::Backend { backend: "cuda", message: format!("cublasLt scale pointer set failed: {sa}/{sb}") });
            }
            let s = (self.fns.matmul)(
                handle, plan.op_desc,
                &alpha as *const _ as *const c_void,
                w_ptr as *const c_void, plan.a_desc,
                x_ptr as *const c_void, plan.b_desc,
                &beta as *const _ as *const c_void,
                d_ptr as *const c_void, plan.d_desc,
                d_ptr as *mut c_void, plan.d_desc,
                &plan.algo, ws_ptr as *mut c_void, plan.ws_bytes, stream,
            );
            if s != CUBLAS_STATUS_SUCCESS {
                return Err(SmallTideError::Backend { backend: "cuda", message: format!("cublasLtMatmul MXFP8 failed: status={s} (m={m},n={n},k={k})") });
            }
        }
        Ok(true)
    }
}

impl Drop for CublasLtRunner {
    fn drop(&mut self) {
        if let Ok(mut st) = self.inner.lock() {
            for (_, p) in st.plans.drain() {
                unsafe {
                    (self.fns.layout_destroy)(p.d_desc);
                    (self.fns.layout_destroy)(p.b_desc);
                    (self.fns.layout_destroy)(p.a_desc);
                    (self.fns.desc_destroy)(p.op_desc);
                }
            }
            if !st.handle.is_null() {
                unsafe { (self.fns.lt_destroy)(st.handle); }
                st.handle = std::ptr::null_mut();
            }
        }
    }
}
