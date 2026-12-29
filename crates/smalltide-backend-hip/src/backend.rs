//! `HipBackend` implementing the backend-agnostic `smalltide_core::ComputeBackend` trait.
//!
//! All ROCm/HIP handles (`*mut c_void`, `HipStream`, `HipEvent`, `HipGraphExec`) remain strictly
//! internal to this crate behind opaque integer handles (`DeviceBuf`, `PinnedBuf`, `Stream`, `Event`, `Graph`).

use crate::ffi::{
    check_hip, CoreKernels, HipEvent, HipFunction, HipGraph, HipGraphExec, HipGraphNode, HipKernelNodeParams,
    HipRuntime, HipStream,
    HIP_ERROR_NOT_READY, HIP_EVENT_DISABLE_TIMING, HIP_HOST_MALLOC_DEFAULT,
    HIP_MEMCPY_DEVICE_TO_DEVICE, HIP_MEMCPY_DEVICE_TO_HOST,
    HIP_MEMCPY_HOST_TO_DEVICE, HIP_STREAM_CAPTURE_MODE_GLOBAL, HIP_STREAM_NON_BLOCKING,
};
use smalltide_core::backend::{AttnPrepParams, FlashDecodeParams, FusedMixParams, GemvSegment, GroupedMoeParams, MoeDispatchParams, PrefillAttnParams};
use smalltide_core::{
    ComputeBackend, DType, DeviceBuf, DeviceInfo, Event, Graph, PinnedBuf, QueueKind, Result,
    SmallTideError, Stream,
};
use std::collections::HashMap;
use std::ffi::c_void;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

fn env_cached(name: &'static str) -> Option<&'static str> {
    static CACHE: OnceLock<Mutex<HashMap<&'static str, Option<&'static str>>>> = OnceLock::new();
    let mut g = CACHE.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap();
    *g.entry(name)
        .or_insert_with(|| std::env::var(name).ok().map(|v| &*Box::leak(v.into_boxed_str())))
}

fn sparse_w2_eps() -> f32 {
    match env_cached("SMALLTIDE_SPARSE_W2_EPS").map(|v| v.trim()) {
        None | Some("") | Some("0") | Some("exact") => 0.0f32,
        Some("near") | Some("1") => 0.05f32,
        Some(s) => s.parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.0f32),
    }
}

struct DeviceAlloc {
    ptr: *mut c_void,
    size_bytes: usize,
    /// Device view of host-mapped pinned memory (owned by a PinnedBuf; never hipFree'd).
    borrowed: bool,
    /// Virtual address range reserved via `hipMemAddressReserve` (freed via `hipMemAddressFree`).
    vmm_reserved: bool,
}
unsafe impl Send for DeviceAlloc {}

struct PinnedAlloc {
    ptr: *mut c_void,
    size_bytes: usize,
}
unsafe impl Send for PinnedAlloc {}

/// Reusable pinned bounce buffer for `memcpy_d2h_sync` so small/medium readbacks do one
/// stream-ordered `hipMemcpyAsync` + `hipStreamSynchronize` instead of two GPU syncs.
struct D2hBounce {
    ptr: *mut c_void,
    cap: usize,
}
unsafe impl Send for D2hBounce {}

struct GraphEntry {
    graph: HipGraph,
    exec: HipGraphExec,
}
unsafe impl Send for GraphEntry {}

struct StreamEntry(HipStream);
unsafe impl Send for StreamEntry {}

struct EventEntry(HipEvent);
unsafe impl Send for EventEntry {}

// Argument sizes by pointee address, as recorded by `p()` (see the CUDA backend's
// identical registry): deferred (AutoGraph) launches copy argument *values*, so
// they must know each argument's size. Stack slots are reused across calls, so
// the most recent registration for an address wins (same assumption as CUDA).
/// Number of live `HipBackend` instances with `SMALLTIDE_HIP_GRAPH` enabled; avoids TLS work in `p()` when off.
static HIP_AUTO_GRAPH_ACTIVE: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

thread_local! {
    static ARG_SIZES: std::cell::RefCell<Vec<(usize, u32)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// One launch collected for a possible graph replay (arguments live in `PendingRun::blob`).
struct DeferredLaunch {
    func: crate::ffi::HipFunction,
    grid: (u32, u32, u32),
    block: u32,
    arg0: u32,
    n_args: u32,
}

#[derive(Default)]
struct PendingRun {
    items: Vec<DeferredLaunch>,
    /// (offset in `blob` in 8-byte words, size in bytes) per argument.
    arg_meta: Vec<(u32, u32)>,
    blob: Vec<u64>,
    hash: u64,
}

impl PendingRun {
    fn clear(&mut self) {
        self.items.clear();
        self.arg_meta.clear();
        self.blob.clear();
        self.hash = 0xcbf2_9ce4_8422_2325;
    }
}

struct AutoGraphEntry {
    graph: HipGraph,
    exec: HipGraphExec,
    nodes: Vec<HipGraphNode>,
    arg_meta: Vec<(u32, u32)>,
    blob: Vec<u64>,
    /// (grid x, y, z, block) per node at last issue.
    dims: Vec<[u32; 4]>,
    last_used: u64,
    /// Stream this exec was last launched on (null if never launched). Used to
    /// synchronize before SetParams updates / destruction so an in-flight
    /// execution is never mutated or freed underneath (review finding).
    last_stream: HipStream,
    /// Event recorded right after each launch of this exec (null if creation
    /// failed): synchronizing it waits only for this graph, not the whole
    /// stream queue. Falls back to a stream sync when null.
    done_event: HipEvent,
    /// Additional distinct launch streams seen for this exec (the done event
    /// only covers the most recent launch stream). Overflow past the array
    /// sets `multi_overflow`, which syncs every backend stream instead.
    alt_streams: [HipStream; 4],
    n_alt_streams: usize,
    multi_overflow: bool,
}
unsafe impl Send for AutoGraphEntry {}

#[derive(Default)]
struct AutoGraph {
    pending: HashMap<u64, PendingRun>,
    cache: HashMap<u64, AutoGraphEntry>,
    /// Sightings of a run shape that has no graph (u32::MAX: building one failed).
    seen: HashMap<u64, u32>,
    tick: u64,
    stat_graph_runs: u64,
    stat_graph_nodes: u64,
    stat_updates: u64,
    stat_eager: u64,
    stat_builds: u64,
}

/// Minimum collected launches before a run shape is worth graphing (CUDA parity).
const AUTO_GRAPH_MIN_RUN: usize = 5;
const AUTO_GRAPH_CACHE: usize = 64;

pub struct HipBackend {
    rt: HipRuntime,
    kernels: CoreKernels,
    device_id: i32,
    next_id: AtomicU64,
    dev_bufs: Mutex<HashMap<u64, DeviceAlloc>>,
    pinned_bufs: Mutex<HashMap<u64, PinnedAlloc>>,
    streams: Mutex<HashMap<u64, StreamEntry>>,
    events: Mutex<HashMap<u64, EventEntry>>,
    graphs: Mutex<HashMap<u64, GraphEntry>>,
    /// f16 copy of a many-row GEMM's activations (`gemm_fp8_rows`), grown on demand.
    gemm_x16: Mutex<Option<DeviceBuf>>,
    /// Reusable pinned bounce buffer for single-sync `memcpy_d2h_sync` (up to 1 MiB).
    d2h_bounce: Mutex<Option<D2hBounce>>,
    /// Host-side instrumentation (see `HipBackend::take_host_stats`).
    stat_launches: AtomicU64,
    /// Kernel launches since the backend was created (never reset: `launch_epoch`).
    launch_epoch: AtomicU64,
    seg_kernels: bool,
    stat_launch_ns: AtomicU64,
    stat_sync_ns: AtomicU64,
    stat_syncs: AtomicU64,
    kernel_timer: Mutex<Option<KernelTimer>>,
    seg_timer: Mutex<Option<SegTimer>>,
    /// HIP AutoGraph (deferred launches replayed as one HIP graph; env
    /// `SMALLTIDE_HIP_GRAPH=1`, see `docs/rdna4/`).
    auto_graph_on: bool,
    auto_graph: Mutex<AutoGraph>,
    /// A kernel/segment timer is active: counting events per launch is then
    /// required, so launches are never deferred.
    has_timers: std::sync::atomic::AtomicBool,
    /// >0 while an explicit `begin_graph_capture`..`end_graph_capture` span is
    /// open on any stream (GLOBAL capture mode): launches go straight through.
    capture_depth: std::sync::atomic::AtomicUsize,
    /// Zero (touch) every new device allocation so it is committed - and counted by the
    /// residency query - right away (load phase; see `set_touch_on_alloc`).
    touch_on_alloc: std::sync::atomic::AtomicBool,
    /// Physical allocations for paged memory: handle id -> (hip handle, bytes).
    vmm_handles: Mutex<HashMap<u64, (usize, usize)>>,
    #[cfg(windows)]
    wddm: Option<crate::wddm::Adapter>,
}

/// Coarse GPU timeline segments (timing events at `seg_mark` points); dev profiling only.
struct SegTimer {
    events: Vec<HipEvent>,
    marks: Vec<&'static str>,
    totals: HashMap<&'static str, (u64, f64)>,
}
unsafe impl Send for SegTimer {}

/// Per-kernel GPU timing (timing events around every launch); dev/profiling only.
struct KernelTimer {
    events: Vec<HipEvent>,
    cursor: usize,
    pending: Vec<(&'static str, usize)>,
    totals: HashMap<&'static str, (u64, f64)>,
}
unsafe impl Send for KernelTimer {}

/// Host-side cost counters since the last `take_host_stats`.
#[derive(Debug, Clone, Copy, Default)]
pub struct HostStats {
    pub launches: u64,
    pub launch_ms: f64,
    pub syncs: u64,
    pub sync_wait_ms: f64,
}

unsafe impl Send for HipBackend {}
unsafe impl Sync for HipBackend {}

#[repr(C)]
struct CtrlMultiC {
    out: [*mut c_void; 4],
    cur: [*mut c_void; 4],
    msg: [*mut c_void; 4],
    gain: [*mut c_void; 4],
    forget: [*mut c_void; 4],
    norm_w: [*mut c_void; 4],
    norm_out: [*mut c_void; 4],
    hidden: u32,
    eps: f32,
}

impl HipBackend {
    fn vmm_prop(&self) -> crate::ffi::HipMemAllocationProp {
        crate::ffi::HipMemAllocationProp {
            kind: 1, // hipMemAllocationTypePinned
            requested_handle_type: 0,
            location_type: 1, // hipMemLocationTypeDevice
            location_id: self.device_id,
            win32_handle_meta_data: ptr::null_mut(),
            compression_type: 0,
            gpu_direct_rdma_capable: 0,
            usage: 0,
        }
    }

    fn ctrl_args(&self, hidden: usize, eps: f32) -> CtrlMultiC {
        let z = [ptr::null_mut(); 4];
        CtrlMultiC { out: z, cur: z, msg: z, gain: z, forget: z, norm_w: z, norm_out: z, hidden: hidden as u32, eps }
    }

    /// Whether new device allocations are zeroed (committed) immediately. On during model load
    /// so residency measurements see every buffer; turn off once the engine is built.
    pub fn set_touch_on_alloc(&self, on: bool) {
        self.touch_on_alloc.store(on, Ordering::Relaxed);
    }

    fn gemv_multi_impl(&self, segs: &[GemvSegment], rows: Option<u32>, stream: Stream) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SegC {
            w: *const c_void,
            scale: *const c_void,
            x: *const c_void,
            y: *mut c_void,
            n_rows: u32,
            k_cols: u32,
            is_f32: u32,
            row_start: u32,
        }
        #[repr(C)]
        struct ArgsC {
            seg: [SegC; 8],
            n_seg: u32,
            total_rows: u32,
        }
        let empty = SegC { w: ptr::null(), scale: ptr::null(), x: ptr::null(), y: ptr::null_mut(), n_rows: 0, k_cols: 0, is_f32: 0, row_start: u32::MAX };
        for chunk in segs.chunks(8) {
            let mut a = ArgsC { seg: [empty; 8], n_seg: chunk.len() as u32, total_rows: 0 };
            for (i, sg) in chunk.iter().enumerate() {
                if sg.k_cols % 16 != 0 {
                    return Err(SmallTideError::Backend { backend: "hip", message: format!("gemv_multi: k_cols {} not a multiple of 16", sg.k_cols) });
                }
                a.seg[i] = SegC {
                    w: self.dev_ptr(sg.w)? as *const c_void,
                    scale: match sg.row_scales { Some(r) => self.dev_ptr(r)? as *const c_void, None => ptr::null() },
                    x: self.dev_ptr(sg.x)? as *const c_void,
                    y: self.dev_ptr(sg.y)?,
                    n_rows: sg.n_rows as u32,
                    k_cols: sg.k_cols as u32,
                    is_f32: if sg.is_bf16 { 2 } else { sg.row_scales.is_none() as u32 },
                    row_start: a.total_rows,
                };
                a.total_rows += sg.n_rows as u32;
            }
            match rows {
                None => {
                    let mut args = [p(&mut a)];
                    self.launch(self.kernels.gemv_multi, (a.total_rows.div_ceil(4), 1, 1), 128, &mut args, stream, "launch(gemv_multi)")?;
                }
                Some(r) => {
                    let mut rr = r;
                    let mut args = [p(&mut a), p(&mut rr)];
                    let no_wmma = std::env::var_os("SMALLTIDE_NO_WMMA_MULTI").is_some();
                    // Phase 2 A/B: opt-in WMMA at rows=1 (kernels mask m_rows==1).
                    let wmma1 = r == 1
                        && env_cached("SMALLTIDE_NC_WMMA1").map_or(false, |v| v.trim() != "0");
                    let can_wmma_fp8 = (r >= 2 || wmma1)
                        && !no_wmma
                        && chunk.iter().all(|sg| !sg.is_bf16 && sg.row_scales.is_some() && sg.n_rows % 16 == 0 && sg.k_cols % 32 == 0);
                    let can_wmma_bf16 = (r >= 2 || wmma1)
                        && !no_wmma
                        && chunk.iter().all(|sg| sg.is_bf16 && sg.n_rows % 16 == 0 && sg.k_cols % 32 == 0);
                    if can_wmma_fp8 {
                        let kfn = if r <= 16 {
                            self.kernels.gemv_multi_wmma
                        } else if r <= 32 {
                            self.kernels.gemv_multi_wmma_m32
                        } else {
                            self.kernels.gemv_multi_wmma_m64
                        };
                        self.launch(kfn, (a.total_rows.div_ceil(32), 1, 1), 64, &mut args, stream, "launch(gemv_multi_wmma)")?;
                    } else if can_wmma_bf16 {
                        let kfn = if r <= 16 {
                            self.kernels.gemv_multi_wmma_bf16
                        } else if r <= 32 {
                            self.kernels.gemv_multi_wmma_bf16_m32
                        } else {
                            self.kernels.gemv_multi_wmma_bf16_m64
                        };
                        self.launch(kfn, (a.total_rows.div_ceil(32), 1, 1), 64, &mut args, stream, "launch(gemv_multi_wmma_bf16)")?;
                    } else {
                        self.launch(self.kernels.gemv_multi_rows, (a.total_rows.div_ceil(4), 1, 1), 128, &mut args, stream, "launch(gemv_multi_rows)")?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Imports a shared D3D12 buffer (NT handle) as device memory. The returned buffer is
    /// borrowed: the D3D12 resource must outlive it.
    #[cfg(windows)]
    pub fn import_d3d12_buffer(&self, buf: &crate::d3d12::D3d12Buffer) -> Result<DeviceBuf> {
        #[repr(C)]
        struct HandleDesc {
            ty: i32,
            handle: *mut c_void,
            name: *const c_void,
            size: u64,
            flags: u32,
            reserved: [u32; 16],
        }
        #[repr(C)]
        struct BufferDesc {
            offset: u64,
            size: u64,
            flags: u32,
            reserved: [u32; 16],
        }
        type FnImport = unsafe extern "C" fn(*mut *mut c_void, *const HandleDesc) -> i32;
        type FnMap = unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const BufferDesc) -> i32;
        let lib = unsafe { libloading::Library::new("amdhip64_7.dll") }
            .map_err(|e| SmallTideError::Backend { backend: "hip", message: format!("reload amdhip64_7.dll: {e}") })?;
        let (import, map): (FnImport, FnMap) = unsafe {
            let a = lib.get::<FnImport>(b"hipImportExternalMemory\0").map_err(|e| SmallTideError::Backend { backend: "hip", message: format!("{e}") })?;
            let b = lib.get::<FnMap>(b"hipExternalMemoryGetMappedBuffer\0").map_err(|e| SmallTideError::Backend { backend: "hip", message: format!("{e}") })?;
            (*a, *b)
        };
        std::mem::forget(lib); // already loaded by the runtime; keep the symbols valid
        const D3D12_RESOURCE: i32 = 5;
        const DEDICATED: u32 = 1;
        let hd = HandleDesc { ty: D3D12_RESOURCE, handle: buf.handle, name: ptr::null(), size: buf.size, flags: DEDICATED, reserved: [0; 16] };
        let mut ext: *mut c_void = ptr::null_mut();
        unsafe { check_hip(import(&mut ext, &hd), "hipImportExternalMemory")? };
        let bd = BufferDesc { offset: 0, size: buf.size, flags: 0, reserved: [0; 16] };
        let mut dptr: *mut c_void = ptr::null_mut();
        unsafe { check_hip(map(&mut dptr, ext, &bd), "hipExternalMemoryGetMappedBuffer")? };
        let size_bytes = buf.size as usize;
        let did = self.next_handle();
        self.dev_bufs.lock().unwrap().insert(did, DeviceAlloc { ptr: dptr, size_bytes, borrowed: true, vmm_reserved: false });
        Ok(DeviceBuf { id: did, offset_bytes: 0, size_bytes })
    }

    /// Backend on the device chosen by `HipRuntime::select_device` (env `SMALLTIDE_HIP_DEVICE`).
    /// Kernel launches so far, from any thread: unchanged between two reads means the engine
    /// queued no GPU work in between.
    pub fn launch_epoch(&self) -> u64 {
        self.launch_epoch.load(Ordering::Relaxed)
    }

    pub fn new_auto() -> Result<Self> {
        let rt = HipRuntime::load()?;
        let d = rt.select_device()?;
        drop(rt);
        Self::new(d)
    }

    pub fn new(device_id: i32) -> Result<Self> {
        let rt = HipRuntime::load()?;
        let _ = rt.probe_device(device_id)?;
        let kernels = rt.load_core_kernels(device_id)?;
        Ok(Self {
            rt,
            kernels,
            device_id,
            next_id: AtomicU64::new(1),
            dev_bufs: Mutex::new(HashMap::new()),
            pinned_bufs: Mutex::new(HashMap::new()),
            streams: Mutex::new(HashMap::new()),
            events: Mutex::new(HashMap::new()),
            graphs: Mutex::new(HashMap::new()),
            gemm_x16: Mutex::new(None),
            d2h_bounce: Mutex::new(None),
            stat_launches: AtomicU64::new(0),
            launch_epoch: AtomicU64::new(0),
            seg_kernels: std::env::var_os("SMALLTIDE_SEGTIME_KERNELS").is_some(),
            stat_launch_ns: AtomicU64::new(0),
            stat_sync_ns: AtomicU64::new(0),
            stat_syncs: AtomicU64::new(0),
            kernel_timer: Mutex::new(None),
            seg_timer: Mutex::new(None),
            auto_graph_on: {
                let on = std::env::var("SMALLTIDE_HIP_GRAPH")
                    .map(|v| matches!(v.trim(), "1" | "true" | "on"))
                    .unwrap_or(false);
                if on {
                    HIP_AUTO_GRAPH_ACTIVE.fetch_add(1, Ordering::Relaxed);
                }
                on
            },
            auto_graph: Mutex::new(AutoGraph::default()),
            has_timers: std::sync::atomic::AtomicBool::new(false),
            capture_depth: std::sync::atomic::AtomicUsize::new(0),
            touch_on_alloc: std::sync::atomic::AtomicBool::new(true),
            vmm_handles: Mutex::new(HashMap::new()),
            #[cfg(windows)]
            wddm: {
                let a = crate::wddm::Adapter::open_amd();
                // Ask the OS to keep what it can of our working set resident (best effort).
                if let Some(a) = &a {
                    if let Some(i) = a.local_info() {
                        let _ = a.reserve_local(i.available_for_reservation);
                    }
                }
                a
            },
        })
    }

    /// Windows: `(process local usage, how much this process can keep resident)` in bytes.
    ///
    /// Allocations past the resident amount are silently backed by system memory (GPU reads over
    /// PCIe, ~28 GB/s) although `hipMemGetInfo` counts them as VRAM. The resident amount is the
    /// dedicated size minus what other processes hold resident (adapter-wide segment statistics),
    /// capped by the DXGI budget. Radeon drivers 26.5.1-26.9.1 had a KMD segment bug that capped
    /// residency near half the card (ROCm/TheRock#7221); there `SMALLTIDE_RESIDENT_CAP=reservation`
    /// restores the old DXGI-reservation estimate.
    pub fn resident_vram_info(&self) -> Option<(u64, u64)> {
        #[cfg(windows)]
        {
            let a = self.wddm.as_ref()?;
            let i = a.local_info()?;
            let reservation = i.current_reservation.max(i.available_for_reservation);
            if std::env::var("SMALLTIDE_RESIDENT_CAP").ok().as_deref() == Some("reservation") {
                return Some((i.current_usage, reservation));
            }
            let resident = match a.adapter_resident_bytes() {
                Some(all) => {
                    let others = all.saturating_sub(i.current_usage);
                    (a.dedicated_bytes as u64).saturating_sub(others).min(i.budget)
                }
                None => reservation,
            };
            Some((i.current_usage, resident))
        }
        // Linux: (device-wide VRAM used, total) from amdgpu sysfs, see `linux::amdgpu_vram_used_total`.
        #[cfg(not(windows))]
        {
            let total = self.device_info().ok()?.total_vram_bytes as u64;
            crate::linux::amdgpu_vram_used_total(total)
        }
    }

    /// Enables coarse segment timing (see `ComputeBackend::seg_mark`).
    pub fn set_segment_timing(&self, on: bool) -> Result<()> {
        self.flush_all_streams()?;
        let mut g = self.seg_timer.lock().unwrap();
        if on && g.is_none() {
            // Sized for long profiling runs (Qwen4 emits ~320 marks/token); the
            // flush-on-full path syncs the stream, which distorts the profile.
            let n_events = 65536usize;
            let mut events = Vec::with_capacity(n_events);
            for _ in 0..n_events {
                let mut e: HipEvent = ptr::null_mut();
                unsafe { check_hip((self.rt.hip_event_create_with_flags)(&mut e, 0), "hipEventCreateWithFlags")? };
                events.push(e);
            }
            *g = Some(SegTimer { events, marks: Vec::new(), totals: HashMap::new() });
        } else if !on {
            // Teardown (CUDA parity): without this, `set_segment_timing(false)`
            // left the timer recording forever and `has_timers` stuck at true,
            // permanently disabling AutoGraph deferral in this process.
            if let Some(t) = g.take() {
                for e in t.events {
                    unsafe { let _ = (self.rt.hip_event_destroy)(e); }
                }
            }
        }
        drop(g);
        self.refresh_has_timers();
        Ok(())
    }

    /// Books only the already-completed prefix of segments (binary search over
    /// event queries; events complete in stream order) without synchronizing
    /// the stream. Used when the pool fills mid-run so profiling does not drain
    /// the GPU queue every ~150 tokens; falls back to the syncing flush in
    /// `seg_mark` if not even one segment is complete yet.
    fn flush_segments_partial(&self, t: &mut SegTimer) {
        let n = t.marks.len();
        if n < 2 {
            return;
        }
        let (mut lo, mut hi) = (0usize, n);
        while lo < hi {
            let mid = (lo + hi) / 2;
            let code = unsafe { (self.rt.hip_event_query)(t.events[mid]) };
            if code == 0 {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        let done = lo;
        if done < 2 {
            return;
        }
        for i in 0..done - 1 {
            let mut ms = 0.0f32;
            unsafe { let _ = (self.rt.hip_event_elapsed_time)(&mut ms, t.events[i], t.events[i + 1]); }
            let e = t.totals.entry(t.marks[i]).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += ms as f64;
        }
        // Keep the last completed mark as the start of the next open segment without aliasing handles.
        let rem_start = done - 1;
        t.events.rotate_left(rem_start);
        t.marks.drain(..rem_start);
    }

    fn flush_segments(&self, t: &mut SegTimer) {
        let n = t.marks.len();
        if n >= 2 {
            unsafe { let _ = (self.rt.hip_event_synchronize)(t.events[n - 1]); }
            for i in 0..n - 1 {
                let mut ms = 0.0f32;
                unsafe { let _ = (self.rt.hip_event_elapsed_time)(&mut ms, t.events[i], t.events[i + 1]); }
                let e = t.totals.entry(t.marks[i]).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += ms as f64;
            }
        }
        // keep the last mark as the start of the next batch
        if n > 0 {
            let last = t.marks[n - 1];
            t.events.swap(0, n - 1);
            t.marks.clear();
            t.marks.push(last);
        }
    }

    /// Returns and resets `(segment, count, total GPU ms)` sorted by time (drops the open segment).
    pub fn take_segment_times(&self) -> Vec<(&'static str, u64, f64)> {
        let mut g = self.seg_timer.lock().unwrap();
        let Some(t) = g.as_mut() else { return Vec::new() };
        self.flush_segments(t);
        t.marks.clear();
        let mut v: Vec<_> = t.totals.drain().map(|(k, (n, ms))| (k, n, ms)).collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v
    }

    /// Resolves an optional kernel handle (see `CoreKernels`): the symbol may be absent
    /// from the loaded code object, in which case the caller gets a descriptive error instead
    /// of a null launch.
    #[inline]
    fn require_kernel(&self, f: Option<HipFunction>, symbol: &'static str) -> Result<HipFunction> {
        f.ok_or_else(|| SmallTideError::Backend {
            backend: "hip",
            message: format!("kernel symbol '{symbol}' is not loaded in this code object"),
        })
    }

    fn kernel_name(&self, f: crate::ffi::HipFunction) -> &'static str {
        let k = &self.kernels;
        // Plain handles compare directly. Additive kernels are stored as `Option<HipFunction>`
        // (see `CoreKernels`), so they are compared against their resolved value -- that keeps
        // the ktiming breakdown naming the BF16-stream kernels whenever they are loaded.
        macro_rules! names {
            ($($field:ident),*) => {{ $( if f == k.$field { return stringify!($field); } )* }};
        }
        macro_rules! names_opt {
            ($($field:ident),*) => {{ $( if k.$field == Some(f) { return stringify!($field); } )* }};
        }
        names!(noop, rmsnorm_f32, gemv_fp8_e4m3_f32, gemv_nvfp4_f32, gemv_mxfp8_f32, moe_w13_swiglu_indirect, moe_w2_accum_indirect, router_topk8_f32, sconv_k4_decode_f32, kv_store_fp8_decode, flash_decode_fp8_split, flash_decode_fp8_reduce, head_l2_clip_f32, value_norm_no_gamma_f32, gate_attn_sigmoid_mul_f32, attn_res_mix_f32, gemv_f32, rel_table_f32, loop_control_prep_f32, loop_control_apply_f32, vec_add_f32, vec_scale_f32, vec_copy_f32, zero_f32, rescue_write_route, rescue_apply_patch, rescue_wait_and_patch, final_logit_softcap_f32, argmax_partial_f32, gemm_fp8_e4m3_batched_f32, gemm_f32_rows, attn_res_mix_rows_f32, head_l2_clip_rows_f32, sconv_k4_rows_f32, kv_store_fp8_rows, attn_prefill_fp8, router_topk8_rows, loop_control_prep_rows_f32, moe_w13_grouped, moe_w2_grouped, moe_reduce_rows, moe_w13_decode, moe_w2_decode, moe_post_decode, moe_w13_decode3, moe_w2_decode3, gemv_multi, attn_prep_decode, fused_mix_decode, moe_w13_rows, moe_w13_grouped_wmma, moe_w2_grouped_wmma, moe_w13_grouped_wmma2, moe_w2_grouped_wmma2, moe_w13_grouped_wmma_m64, moe_w2_grouped_wmma_m64, f32_to_f16, attn_prefill_wmma, gemm_fp8_rows_wmma, gemm_fp8_rows_wmma_x16, gemm_fp8_rows_wmma_x16_m32, gemm_fp8_rows_wmma_x16_m64, gemm_fp8_rows_wmma_small, gemv_fp8_rows, sconv_rewind, argmax_rows, moe_group_rows, moe_post_rows, gemv_fp8_rows2, moe_group_rows2, gemv_multi_rows, gemv_multi_wmma, gemv_multi_wmma_m32, gemv_multi_wmma_m64, attn_prep_rows, moe_post_sconv_rows, mix_rows, ctrl_prep_multi, ctrl_apply_norm_multi, moe_group_rows3, dspark_mix_rms, dspark_head_norm_rope, dspark_ctx_store, dspark_attn, silu_mul, dspark_z, dspark_cell, dspark_logits_argmax, dspark_argmax_final, dspark_argmax_final_margin, argmax_rows_part, argmax_rows_reduce, attn_prefill_wmma_split, attn_prefill_wmma_reduce, attn_prefill_wmma_vt, kv_v_tiles_f16, dspark_quant_fold_fp8, dspark_logits_argmax_fp8, dspark_rnn_step, dspark_ctx_store_fp8, dspark_attn_fp8_split, dspark_attn_reduce, dspark_embed_prep, add_rmsnorm_rows, dspark_qk_norm_rope, moe_w2_rows, dflash2_attn_fp8_split, dflash2_conv_prepare, dflash2_conv_finish_add_rmsnorm, topk16_rows_part, topk16_rows_reduce, vit_gemm_bf16, vit_epilogue, vit_ln, vit_rope, vit_rope_neox, vit_attn, vit_attn_hd72, vit_rms, vit_rope_il, vit_attn_hd128, qwen4_hc_up_mix_reduce_fp8_wmma, gemv_fp8_swiglu_wmma, qwen4_gdn_conv1d_silu_gate_f32, qwen4_hc_inject_moe_f32, qwen4_router_topk8_group_256, vec_copy_batch_f32, qwen4_gdn_recurrent_rollback_batch_f32, argmax_rows_reduce_max, logits_filter_rows, gemv_bf16_f32, gemv_bf16_rows, gemm_bf16_rows_wmma_small, gemm_bf16_rows_wmma_m32, gemm_bf16_rows_wmma_m64, gemv_multi_wmma_bf16, gemv_multi_wmma_bf16_m32, gemv_multi_wmma_bf16_m64, qwen4_rmsnorm_1plus_f32, qwen4_repeat_hc_f32, qwen4_scale_silu_f32, qwen4_hc_mix_reduce_f32, qwen4_hc_inject_f32, qwen4_ple_gate_f32, qwen4_ple_conv_add_f32, qwen4_gdn_conv1d_silu_f32, qwen4_gdn_gate_f32, qwen4_gdn_recurrent_f32, qwen4_rmsnorm_gated_f32, qwen4_qsa_prep_f32, qwen4_qsa_indexer_q_f32, qwen4_qsa_indexer_k_f32, qwen4_qsa_indexer_score_f32, qwen4_qsa_topk_groups_f32, qwen4_qsa_attn_split_f32, qwen4_qsa_attn_reduce_f32, qwen4_router_softmax_topk8_f32, qwen4_moe_group_rows_256, qwen4_shared_gate_add_f32, qwen4_moe_group_prefill_256, qwen4_hc_up_mix_reduce_fp8_f32, qwen4_gdn_conv1d_silu_prefill_f32, qwen4_hc_down_inj_fp8_f32, qwen4_lmhead_argmax_f32, qwen4_argmax_reduce_f32, qwen4_route_publish_f32, qwen4_token_publish_f32, qwen4_doorbell_publish_f32, qwen4_router_doorbell_group_256, qwen4_doorbell_wait_scatter_f32, inkling2_router_doorbell_group_128, inkling2_doorbell_wait_group_128, nemochonk_wide_read_rmsnorm_f32, nemochonk_wide_read_dual_rmsnorm_f32, nemochonk_wide_write_f32, nemochonk_wide_write_read_rmsnorm_f32, nemochonk_wide_write_read_dual_rmsnorm_f32, nemochonk_clamped_relu2_f32, nemochonk_gdp_recurrent_f32, nemochonk_gdp_chunk_wy_f32, nemochonk_gdp_chunk_recur_f32, nemochonk_gdp_recurrent_rollback_batch_f32, nemochonk_gdp_rmsnorm_gated_f32, nemochonk_layernorm_warp_f32, nemochonk_layernorm_f32, nemochonk_dsa_kv_store_f32, nemochonk_dsa_indexer_score_f32, nemochonk_dsa_indexer_topk_f32, nemochonk_dsa_mqa_attn_wmma_f32, nemochonk_dsa_mqa_attn_reduce_f32, nemochonk_router_topk10_f32, nemochonk_doorbell_publish_f32, nemochonk_doorbell_wait_scatter_f32, nemochonk_moe_group_512, nemochonk_moe_group_512_p32, nemochonk_router_topk10_group_512_f32, nemochonk_moe_w1_mxfp4_grouped, nemochonk_moe_w1_mxfp4_grouped_bm, nemochonk_moe_w1_mxfp4_p32, nemochonk_moe_w2_mxfp4_grouped, nemochonk_moe_w2_mxfp4_grouped_bm, nemochonk_moe_w2_mxfp4_p32, nemochonk_moe_reduce_norm_f32, nemochonk_mtp_input_norm_cat_f32, nemochonk_embed_from_dev_id_bf16, nemochonk_sample_filtered_topp_minp, nemochonk_fp8_w1_relu2_idx, nemochonk_fp8_w2_sparse_r1, nemochonk_fp8_w2_sparse_r4, nemochonk_fp8_w2_sparse_r8, nemochonk_fp8_nt_rows_wmma);
        names_opt!(nemochonk_repeat_hc_bf16, nemochonk_wide_read_rmsnorm_bf16s, nemochonk_wide_read_dual_rmsnorm_bf16s, nemochonk_wide_write_read_rmsnorm_bf16s, nemochonk_wide_write_read_dual_rmsnorm_bf16s, lmhead_q4_pack, lmhead_q4_init, lmhead_q4_screen_r1, lmhead_q4_screen_r4, lmhead_q4_screen_r8, lmhead_q4_screen_r16, lmhead_fp8_rescore_top1, lmhead_q4_draft_argmax, lmhead_q4_collect_cands, lmhead_fp8_rescore_cands, lmhead_fp8_rescore_overflow_batch, gemm_f32_rows_tiled);
        "unknown"
    }

    /// Enables/disables per-kernel GPU timing (adds 2 timing events per launch).
    pub fn set_kernel_timing(&self, on: bool) -> Result<()> {
        self.flush_all_streams()?;
        let mut g = self.kernel_timer.lock().unwrap();
        if on && g.is_none() {
            let mut events = Vec::with_capacity(8192);
            for _ in 0..8192 {
                let mut e: HipEvent = ptr::null_mut();
                unsafe { check_hip((self.rt.hip_event_create_with_flags)(&mut e, 0), "hipEventCreateWithFlags")? };
                events.push(e);
            }
            *g = Some(KernelTimer { events, cursor: 0, pending: Vec::new(), totals: HashMap::new() });
        } else if !on {
            if let Some(t) = g.take() {
                for e in t.events {
                    unsafe { let _ = (self.rt.hip_event_destroy)(e); }
                }
            }
        }
        drop(g);
        self.refresh_has_timers();
        Ok(())
    }

    fn flush_timer(&self, t: &mut KernelTimer) {
        if let Some(&(_, last)) = t.pending.last() {
            unsafe { let _ = (self.rt.hip_event_synchronize)(t.events[last + 1]); }
        }
        for (name, i) in t.pending.drain(..) {
            let mut ms = 0.0f32;
            unsafe { let _ = (self.rt.hip_event_elapsed_time)(&mut ms, t.events[i], t.events[i + 1]); }
            let e = t.totals.entry(name).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += ms as f64;
        }
        t.cursor = 0;
    }

    /// Returns and resets accumulated `(kernel, launches, total GPU ms)`, sorted by time.
    pub fn take_kernel_times(&self) -> Vec<(&'static str, u64, f64)> {
        let mut g = self.kernel_timer.lock().unwrap();
        let Some(t) = g.as_mut() else { return Vec::new() };
        self.flush_timer(t);
        let mut v: Vec<_> = t.totals.drain().map(|(k, (n, ms))| (k, n, ms)).collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v
    }

    /// Launches `f` with the given argument pointers (each must point at the argument value).
    ///
    /// When AutoGraph is on (`SMALLTIDE_HIP_GRAPH=1`), the launch is *collected*
    /// (argument values copied) instead of issued; the collected run is issued
    /// (eagerly, or as one graph replay when its shape repeats) at the next
    /// non-launch operation on the stream — see `raw_stream`, the single flush
    /// boundary, mirroring the CUDA backend. Launches that bypass this helper
    /// (`launch_raw` direct callers) obtain their stream via `raw_stream` first,
    /// which flushes any pending run, preserving order.
    fn launch(
        &self,
        f: crate::ffi::HipFunction,
        grid: (u32, u32, u32),
        block: u32,
        args: &mut [*mut c_void],
        stream: Stream,
        what: &'static str,
    ) -> Result<()> {
        let timers = self.has_timers.load(Ordering::Relaxed);
        if self.auto_graph_on
            && !timers
            && stream.0 != 0
            && self.capture_depth.load(Ordering::Relaxed) == 0
            && args.len() <= 32
        {
            let deferred = ARG_SIZES.with(|sz| {
                let mut sz = sz.borrow_mut();
                let mut sizes = [0u32; 32];
                let mut ok = true;
                for (i, &ptr) in args.iter().enumerate() {
                    match sz.iter().rev().find(|(a, _)| *a == ptr as usize) {
                        Some(&(_, n)) => sizes[i] = n,
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
                if sz.len() > 512 {
                    sz.drain(..256);
                }
                if ok {
                    let mut g = self.auto_graph.lock().unwrap();
                    let run = g.pending.entry(stream.0).or_default();
                    if run.items.is_empty() && run.hash == 0 {
                        run.hash = 0xcbf2_9ce4_8422_2325;
                    }
                    let mut h = run.hash;
                    let mut mix = |v: u64| {
                        h ^= v;
                        h = h.wrapping_mul(0x0000_0100_0000_01b3);
                    };
                    mix(f as usize as u64);
                    mix(args.len() as u64);
                    let arg0 = run.arg_meta.len() as u32;
                    for (i, &ptr) in args.iter().enumerate() {
                        let bytes = sizes[i] as usize;
                        let off = run.blob.len().next_multiple_of(2); // 16-byte aligned
                        run.blob.resize(off + bytes.div_ceil(8).max(1), 0);
                        unsafe { ptr::copy_nonoverlapping(ptr as *const u8, run.blob.as_mut_ptr().add(off) as *mut u8, bytes) };
                        run.arg_meta.push((off as u32, bytes as u32));
                        mix(bytes as u64);
                    }
                    run.hash = h;
                    run.items.push(DeferredLaunch { func: f, grid, block, arg0, n_args: args.len() as u32 });
                }
                ok
            });
            if deferred {
                // Counted at flush/launch time instead (single counting site in
                // launch_raw / graph launch), so stats are not double-counted.
                return Ok(());
            }
            // Unknown argument size: fall through to an eager launch. `launch_raw`
            // is reached with a stream obtained via `raw_stream` below, which
            // flushes the pending run first — order is preserved.
        }
        let s = self.raw_stream(stream)?;
        unsafe {
            check_hip(
                self.launch_raw(f, grid.0, grid.1, grid.2, block, 1, 1, 0, s, args.as_mut_ptr(), ptr::null_mut()),
                what,
            )
        }
    }

    /// Returns and resets host-side launch / sync-wait counters.
    pub fn take_host_stats(&self) -> HostStats {
        HostStats {
            launches: self.stat_launches.swap(0, Ordering::Relaxed),
            launch_ms: self.stat_launch_ns.swap(0, Ordering::Relaxed) as f64 * 1e-6,
            syncs: self.stat_syncs.swap(0, Ordering::Relaxed),
            sync_wait_ms: self.stat_sync_ns.swap(0, Ordering::Relaxed) as f64 * 1e-6,
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    unsafe fn launch_raw(
        &self,
        f: crate::ffi::HipFunction,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        shmem: u32,
        s: HipStream,
        params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> crate::ffi::HipError {
        self.bind();
        if self.seg_kernels {
            // Dev (SMALLTIDE_SEGTIME_KERNELS): one timeline mark per kernel, so the segment
            // timer reports in-stream time per kernel with no sync per launch.
            let mut g = self.seg_timer.lock().unwrap();
            if let Some(t) = g.as_mut() {
                if t.marks.len() + 1 >= t.events.len() {
                    self.flush_segments(t);
                }
                let i = t.marks.len();
                let _ = (self.rt.hip_event_record)(t.events[i], s);
                t.marks.push(self.kernel_name(f));
            }
        }
        let t0 = std::time::Instant::now();
        let mut timer = self.kernel_timer.lock().unwrap();
        let slot = timer.as_mut().map(|t| {
            if t.cursor + 2 > t.events.len() {
                self.flush_timer(t);
            }
            let i = t.cursor;
            t.cursor += 2;
            let _ = (self.rt.hip_event_record)(t.events[i], s);
            i
        });
        let r = (self.rt.hip_module_launch_kernel)(f, gx, gy, gz, bx, by, bz, shmem, s, params, extra);
        if let (Some(t), Some(i)) = (timer.as_mut(), slot) {
            let _ = (self.rt.hip_event_record)(t.events[i + 1], s);
            t.pending.push((self.kernel_name(f), i));
        }
        drop(timer);
        self.stat_launch_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.stat_launches.fetch_add(1, Ordering::Relaxed);
        self.launch_epoch.fetch_add(1, Ordering::Relaxed);
        r
    }

    // ---------------------------------------------------------------------------------------------
    // HIP AutoGraph: collected launches replayed as one HIP graph (CUDA backend parity).
    // Enabled by `SMALLTIDE_HIP_GRAPH=1`. A run shape replays only when the manual-graph
    // symbols exist (`hipGraphCreate`/`hipGraphAddKernelNode`/
    // `hipGraphExecKernelNodeSetParams`); otherwise runs issue eagerly, still from the
    // deferred collector (same ordering, one host launch per kernel at flush time).
    // ---------------------------------------------------------------------------------------------

    fn flush_stream_id(&self, stream_id: u64) -> Result<()> {
        if !self.auto_graph_on {
            return Ok(());
        }
        let mut guard = self.auto_graph.lock().unwrap();
        let ag = &mut *guard;
        let Some(run) = ag.pending.get_mut(&stream_id) else { return Ok(()) };
        if run.items.is_empty() {
            return Ok(());
        }
        let mut run = std::mem::take(run);
        let res = self.issue_run(ag, &run, stream_id);
        run.clear();
        ag.pending.insert(stream_id, run); // keep the buffers
        res
    }

    fn flush_all_streams(&self) -> Result<()> {
        if !self.auto_graph_on {
            return Ok(());
        }
        let ids: Vec<u64> = {
            let g = self.auto_graph.lock().unwrap();
            g.pending.iter().filter(|(_, r)| !r.items.is_empty()).map(|(k, _)| *k).collect()
        };
        for id in ids {
            self.flush_stream_id(id)?;
        }
        Ok(())
    }

    /// Waits until a previously launched exec has finished.
    /// Must run before `hipGraphExecKernelNodeSetParams` on, or destruction of, that exec.
    fn ag_sync_entry(&self, e: &AutoGraphEntry) {
        unsafe {
            if e.multi_overflow {
                // Launched on more streams than tracked: sync them all.
                let handles: Vec<HipStream> = self.streams.lock().unwrap().values().map(|s| s.0).collect();
                for s in handles {
                    let _ = (self.rt.hip_stream_synchronize)(s);
                }
            } else if e.n_alt_streams > 0 {
                // The done event covers only the latest launch stream; sync each.
                if !e.last_stream.is_null() {
                    let _ = (self.rt.hip_stream_synchronize)(e.last_stream);
                }
                for i in 0..e.n_alt_streams {
                    let _ = (self.rt.hip_stream_synchronize)(e.alt_streams[i]);
                }
            } else if !e.done_event.is_null() {
                let _ = (self.rt.hip_event_synchronize)(e.done_event);
            } else if !e.last_stream.is_null() {
                let _ = (self.rt.hip_stream_synchronize)(e.last_stream);
            }
        }
    }

    fn ag_destroy_entry(&self, e: AutoGraphEntry) {
        self.ag_sync_entry(&e);
        unsafe {
            let _ = (self.rt.hip_graph_exec_destroy)(e.exec);
            let _ = (self.rt.hip_graph_destroy)(e.graph);
            if !e.done_event.is_null() {
                let _ = (self.rt.hip_event_destroy)(e.done_event);
            }
        }
    }

    fn ag_record_done(&self, e: &mut AutoGraphEntry, s: HipStream) {
        if e.last_stream.is_null() {
            e.last_stream = s;
        } else if s != e.last_stream && !e.alt_streams[..e.n_alt_streams].contains(&s) {
            if e.n_alt_streams < e.alt_streams.len() {
                e.alt_streams[e.n_alt_streams] = s;
                e.n_alt_streams += 1;
            } else {
                e.multi_overflow = true;
            }
        }
        if !e.done_event.is_null() {
            unsafe {
                let _ = (self.rt.hip_event_record)(e.done_event, s);
            }
        }
    }

    fn issue_run(&self, ag: &mut AutoGraph, run: &PendingRun, stream_id: u64) -> Result<()> {
        self.bind();
        let s = self.raw_stream_nf(Stream(stream_id))?;
        ag.tick += 1;
        let mut ptrs: Vec<*mut c_void> = Vec::with_capacity(32);
        let fill = |ptrs: &mut Vec<*mut c_void>, it: &DeferredLaunch, blob: &[u64], meta: &[(u32, u32)]| {
            ptrs.clear();
            for k in 0..it.n_args as usize {
                let (off, _) = meta[it.arg0 as usize + k];
                ptrs.push(unsafe { blob.as_ptr().add(off as usize) } as *mut c_void);
            }
        };
        let graphs_ok = run.items.len() >= AUTO_GRAPH_MIN_RUN
            && self.rt.hip_graph_create.is_some()
            && self.rt.hip_graph_add_kernel_node.is_some()
            && self.rt.hip_graph_exec_kernel_node_set_params.is_some();
        if graphs_ok {
            let set_params = self.rt.hip_graph_exec_kernel_node_set_params.unwrap();
            // Replay: same kernels, grids and argument sizes; update the arguments that changed.
            if let Some(e) = ag.cache.get_mut(&run.hash).filter(|e| e.nodes.len() == run.items.len() && e.arg_meta == run.arg_meta) {
                let mut updates = 0u64;
                let mut synced = false;
                for (i, it) in run.items.iter().enumerate() {
                    let (a0, n) = (it.arg0 as usize, it.n_args as usize);
                    let (w0, w1) = if n == 0 {
                        (0usize, 0usize)
                    } else {
                        let (last_off, last_sz) = run.arg_meta[a0 + n - 1];
                        (run.arg_meta[a0].0 as usize, last_off as usize + (last_sz as usize).div_ceil(8))
                    };
                    let dims = [it.grid.0, it.grid.1, it.grid.2, it.block];
                    if run.blob[w0..w1] != e.blob[w0..w1] || e.dims[i] != dims {
                        if !synced {
                            // Never mutate an exec that may still be executing.
                            self.ag_sync_entry(e);
                            synced = true;
                        }
                        e.dims[i] = dims;
                        fill(&mut ptrs, it, &run.blob, &run.arg_meta);
                        let p = HipKernelNodeParams {
                            block_dim: [it.block, 1, 1],
                            extra: ptr::null_mut(),
                            func: it.func,
                            grid_dim: [it.grid.0, it.grid.1, it.grid.2],
                            kernel_params: ptrs.as_mut_ptr(),
                            shared_mem_bytes: 0,
                        };
                        check_hip(unsafe { set_params(e.exec, e.nodes[i], &p) }, "hipGraphExecKernelNodeSetParams")?;
                        e.blob[w0..w1].copy_from_slice(&run.blob[w0..w1]);
                        updates += 1;
                    }
                }
                e.last_used = ag.tick;
                ag.stat_graph_runs += 1;
                ag.stat_graph_nodes += run.items.len() as u64;
                ag.stat_updates += updates;
                self.stat_launches.fetch_add(run.items.len() as u64, Ordering::Relaxed);
                self.launch_epoch.fetch_add(run.items.len() as u64, Ordering::Relaxed);
                let exec = e.exec;
                let res = check_hip(unsafe { (self.rt.hip_graph_launch)(exec, s) }, "hipGraphLaunch");
                if res.is_ok() {
                    self.ag_record_done(e, s);
                }
                return res;
            }
            // Second sighting of a shape: build its graph.
            let seen = ag.seen.entry(run.hash).or_insert(0);
            if *seen != u32::MAX {
                *seen += 1;
                if *seen >= 2 {
                    match self.build_graph(run, &mut ptrs) {
                        Some(mut e) => {
                            // Hash-collision replace: never leak the old exec.
                            if let Some(old) = ag.cache.remove(&run.hash) {
                                self.ag_destroy_entry(old);
                            }
                            if ag.cache.len() >= AUTO_GRAPH_CACHE {
                                if let Some((&old, _)) = ag.cache.iter().min_by_key(|(_, e)| e.last_used) {
                                    if let Some(o) = ag.cache.remove(&old) {
                                        self.ag_destroy_entry(o);
                                    }
                                }
                            }
                            e.last_used = ag.tick;
                            let exec = e.exec;
                            ag.cache.insert(run.hash, e);
                            ag.seen.remove(&run.hash);
                            ag.stat_builds += 1;
                            ag.stat_graph_runs += 1;
                            ag.stat_graph_nodes += run.items.len() as u64;
                            self.stat_launches.fetch_add(run.items.len() as u64, Ordering::Relaxed);
                            self.launch_epoch.fetch_add(run.items.len() as u64, Ordering::Relaxed);
                            let res = check_hip(unsafe { (self.rt.hip_graph_launch)(exec, s) }, "hipGraphLaunch");
                            if res.is_ok() {
                                if let Some(ce) = ag.cache.get_mut(&run.hash) {
                                    self.ag_record_done(ce, s);
                                }
                            }
                            return res;
                        }
                        None => {
                            ag.seen.insert(run.hash, u32::MAX);
                        }
                    }
                }
            }
        }
        ag.stat_eager += run.items.len() as u64;
        for it in &run.items {
            fill(&mut ptrs, it, &run.blob, &run.arg_meta);
            check_hip(
                unsafe { self.launch_raw(it.func, it.grid.0, it.grid.1, it.grid.2, it.block, 1, 1, 0, s, ptrs.as_mut_ptr(), ptr::null_mut()) },
                "autograph eager launch",
            )?;
        }
        Ok(())
    }

    /// A linear graph of the run's kernels (each node depends on the one before it).
    fn build_graph(&self, run: &PendingRun, ptrs: &mut Vec<*mut c_void>) -> Option<AutoGraphEntry> {
        let (create, add) = (self.rt.hip_graph_create?, self.rt.hip_graph_add_kernel_node?);
        let mut graph: HipGraph = ptr::null_mut();
        if unsafe { create(&mut graph, 0) } != 0 {
            return None;
        }
        let destroy = |g: HipGraph| unsafe {
            let _ = (self.rt.hip_graph_destroy)(g);
        };
        let mut nodes: Vec<HipGraphNode> = Vec::with_capacity(run.items.len());
        let mut last: Option<HipGraphNode> = None;
        for it in &run.items {
            ptrs.clear();
            for k in 0..it.n_args as usize {
                let (off, _) = run.arg_meta[it.arg0 as usize + k];
                ptrs.push(unsafe { run.blob.as_ptr().add(off as usize) } as *mut c_void);
            }
            let p = HipKernelNodeParams {
                block_dim: [it.block, 1, 1],
                extra: ptr::null_mut(),
                func: it.func,
                grid_dim: [it.grid.0, it.grid.1, it.grid.2],
                kernel_params: ptrs.as_mut_ptr(),
                shared_mem_bytes: 0,
            };
            let mut node: HipGraphNode = ptr::null_mut();
            let (dep, n_dep) = match last.as_ref() {
                Some(prev) => (prev as *const HipGraphNode, 1usize),
                None => (ptr::null(), 0usize),
            };
            if unsafe { add(&mut node, graph, dep, n_dep, &p) } != 0 {
                destroy(graph);
                return None;
            }
            nodes.push(node);
            last = Some(node);
        }
        let mut exec: HipGraphExec = ptr::null_mut();
        if unsafe { (self.rt.hip_graph_instantiate)(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0) } != 0 {
            destroy(graph);
            return None;
        }
        let dims = run.items.iter().map(|it| [it.grid.0, it.grid.1, it.grid.2, it.block]).collect();
        let mut done_event: HipEvent = ptr::null_mut();
        unsafe {
            let _ = (self.rt.hip_event_create_with_flags)(&mut done_event, HIP_EVENT_DISABLE_TIMING);
        }
        Some(AutoGraphEntry { graph, exec, nodes, arg_meta: run.arg_meta.clone(), blob: run.blob.clone(), dims, last_used: 0, last_stream: ptr::null_mut(), done_event, alt_streams: [ptr::null_mut(); 4], n_alt_streams: 0, multi_overflow: false })
    }

    /// Mixes an explicit caller tag into the current AutoGraph run hash so distinct
    /// shapes (e.g. layers with baked weight pointers) keep independent graphs.
    pub fn tag_auto_graph(&self, stream: Stream, tag: u64) {
        if !self.auto_graph_on || stream.0 == 0 {
            return;
        }
        let mut g = self.auto_graph.lock().unwrap();
        let run = g.pending.entry(stream.0).or_default();
        if run.items.is_empty() && run.hash == 0 {
            run.hash = 0xcbf2_9ce4_8422_2325;
        }
        run.hash ^= tag.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        run.hash = run.hash.wrapping_mul(0x0000_0100_0000_01b3);
    }

    pub fn auto_graph_enabled(&self) -> bool {
        self.auto_graph_on
    }

    /// (graph replays, kernels replayed, argument updates, kernels launched eagerly, graphs built).
    pub fn auto_graph_stats(&self) -> (u64, u64, u64, u64, u64) {
        let g = self.auto_graph.lock().unwrap();
        (g.stat_graph_runs, g.stat_graph_nodes, g.stat_updates, g.stat_eager, g.stat_builds)
    }

    fn refresh_has_timers(&self) {
        // Scope each lock separately: temporaries in a single expression would
        // hold both guards at once (ABBA against seg_mark's seg->kernel order).
        let k_on = { self.kernel_timer.lock().unwrap().is_some() };
        let s_on = { self.seg_timer.lock().unwrap().is_some() };
        self.has_timers.store(k_on || s_on, Ordering::Relaxed);
    }

    fn next_handle(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    /// HIP's current device is per thread: make sure this thread targets our device before any
    /// call that uses it implicitly (allocation, stream/event creation, launches).
    #[inline]
    fn bind(&self) {
        thread_local! {
            static CUR_DEVICE: std::cell::Cell<i32> = const { std::cell::Cell::new(-1) };
        }
        CUR_DEVICE.with(|c| {
            if c.get() != self.device_id {
                unsafe {
                    let _ = (self.rt.hip_set_device)(self.device_id);
                }
                c.set(self.device_id);
            }
        });
    }

    fn dev_ptr(&self, buf: DeviceBuf) -> Result<*mut c_void> {
        self.bind();
        let guard = self.dev_bufs.lock().unwrap();
        let a = guard.get(&buf.id).ok_or_else(|| SmallTideError::Backend {
            backend: "hip",
            message: format!("invalid DeviceBuf id={}", buf.id),
        })?;
        if buf.offset_bytes + buf.size_bytes > a.size_bytes {
            return Err(SmallTideError::Backend {
                backend: "hip",
                message: format!(
                    "DeviceBuf slice out of bounds: {} + {} > {}",
                    buf.offset_bytes, buf.size_bytes, a.size_bytes
                ),
            });
        }
        Ok(unsafe { (a.ptr as *mut u8).add(buf.offset_bytes) as *mut c_void })
    }

    fn opt_dev_ptr(&self, buf: Option<DeviceBuf>) -> Result<*mut c_void> {
        match buf {
            Some(b) => self.dev_ptr(b),
            None => Ok(ptr::null_mut()),
        }
    }

    fn pinned_entry(&self, buf: PinnedBuf) -> Result<(*mut c_void, usize)> {
        let guard = self.pinned_bufs.lock().unwrap();
        guard
            .get(&buf.id)
            .map(|a| (a.ptr, a.size_bytes))
            .ok_or_else(|| SmallTideError::Backend {
                backend: "hip",
                message: format!("invalid PinnedBuf id={}", buf.id),
            })
    }

    /// The stream's handle for anything but a deferred launch: the launches
    /// collected for it are issued first, so the caller's operation lands after
    /// them (the AutoGraph flush boundary; CUDA parity).
    fn raw_stream(&self, stream: Stream) -> Result<HipStream> {
        self.flush_stream_id(stream.0)?;
        self.raw_stream_nf(stream)
    }

    fn raw_stream_nf(&self, stream: Stream) -> Result<HipStream> {
        if stream.0 == 0 {
            return Ok(ptr::null_mut());
        }
        let guard = self.streams.lock().unwrap();
        guard
            .get(&stream.0)
            .map(|s| s.0)
            .ok_or_else(|| SmallTideError::Backend {
                backend: "hip",
                message: format!("invalid Stream id={}", stream.0),
            })
    }

    fn raw_event(&self, event: Event) -> Result<HipEvent> {
        let guard = self.events.lock().unwrap();
        guard
            .get(&event.0)
            .map(|e| e.0)
            .ok_or_else(|| SmallTideError::Backend {
                backend: "hip",
                message: format!("invalid Event id={}", event.0),
            })
    }
}

impl Drop for HipBackend {
    fn drop(&mut self) {
        // Issue any deferred runs, then wait for cached execs to finish before
        // destroying them (streams/buffers/module are torn down right after).
        let _ = self.flush_all_streams();
        let cached: Vec<AutoGraphEntry> = self.auto_graph.get_mut().unwrap().cache.drain().map(|(_, g)| g).collect();
        for g in cached {
            self.ag_destroy_entry(g);
        }
        // Explicit-graph execs too: wait for all streams before destroying any.
        let stream_handles: Vec<HipStream> = self.streams.get_mut().unwrap().values().map(|s| s.0).collect();
        for s in stream_handles {
            unsafe {
                let _ = (self.rt.hip_stream_synchronize)(s);
            }
        }
        for (_, g) in self.graphs.get_mut().unwrap().drain() {
            unsafe {
                let _ = (self.rt.hip_graph_exec_destroy)(g.exec);
                let _ = (self.rt.hip_graph_destroy)(g.graph);
            }
        }
        for (_, e) in self.events.get_mut().unwrap().drain() {
            unsafe { let _ = (self.rt.hip_event_destroy)(e.0); }
        }
        for (_, s) in self.streams.get_mut().unwrap().drain() {
            unsafe { let _ = (self.rt.hip_stream_destroy)(s.0); }
        }
        if let Some(b) = self.d2h_bounce.get_mut().unwrap().take() {
            unsafe { let _ = (self.rt.hip_host_free)(b.ptr); }
        }
        for (_, p) in self.pinned_bufs.get_mut().unwrap().drain() {
            unsafe { let _ = (self.rt.hip_host_free)(p.ptr); }
        }
        if let Some(rel) = self.rt.vmm.and_then(|v| v.release) {
            for (_, (h, _)) in self.vmm_handles.get_mut().unwrap().drain() {
                unsafe { let _ = rel(h as *mut c_void); }
            }
        }
        for (_, d) in self.dev_bufs.get_mut().unwrap().drain() {
            if d.vmm_reserved {
                if let Some(f) = self.rt.vmm.and_then(|v| v.address_free) {
                    unsafe { let _ = f(d.ptr, d.size_bytes); }
                }
            } else if !d.borrowed {
                unsafe { let _ = (self.rt.hip_free)(d.ptr); }
            }
        }
        if self.auto_graph_on {
            HIP_AUTO_GRAPH_ACTIVE.fetch_sub(1, Ordering::Relaxed);
        }
        unsafe {
            let _ = (self.rt.hip_module_unload)(self.kernels.module);
        }
    }
}

impl ComputeBackend for HipBackend {
    fn device_info(&self) -> Result<DeviceInfo> {
        self.bind();
        let r = self.rt.probe_device(self.device_id)?;
        Ok(DeviceInfo {
            backend_name: "hip",
            device_name: r.device_name,
            arch_name: r.kernel_arch,
            total_vram_bytes: r.total_vram_bytes,
            free_vram_bytes: r.free_vram_bytes,
            supports_fp8_wmma: true,
            supports_graphs: true,
        })
    }

    fn resident_vram_info(&self) -> Option<(u64, u64)> {
        HipBackend::resident_vram_info(self)
    }

    fn alloc_device(&self, size_bytes: usize) -> Result<DeviceBuf> {
        self.bind();
        let mut ptr: *mut c_void = ptr::null_mut();
        unsafe { check_hip((self.rt.hip_malloc)(&mut ptr, size_bytes), "hipMalloc")? };
        let id = self.next_handle();
        self.dev_bufs
            .lock()
            .unwrap()
            .insert(id, DeviceAlloc { ptr, size_bytes, borrowed: false, vmm_reserved: false });
        let buf = DeviceBuf { id, offset_bytes: 0, size_bytes };
        if size_bytes >= 4 && self.touch_on_alloc.load(Ordering::Relaxed) {
            self.zero_f32(buf, size_bytes / 4, Stream(0))?;
            unsafe { check_hip((self.rt.hip_stream_synchronize)(ptr::null_mut()), "hipStreamSynchronize(touch)")? };
        }
        Ok(buf)
    }

    fn free_device(&self, buf: DeviceBuf) -> Result<()> {
        self.flush_all_streams()?; // a collected launch may still use the buffer
        if buf.offset_bytes != 0 {
            return Err(SmallTideError::Backend {
                backend: "hip",
                message: "cannot free a DeviceBuf sub-slice".into(),
            });
        }
        if let Some(a) = self.dev_bufs.lock().unwrap().remove(&buf.id) {
            if a.vmm_reserved {
                if let Some(f) = self.rt.vmm.and_then(|v| v.address_free) {
                    unsafe { check_hip(f(a.ptr, a.size_bytes), "hipMemAddressFree")? };
                }
            } else if !a.borrowed {
                unsafe { check_hip((self.rt.hip_free)(a.ptr), "hipFree")? };
            }
        }
        Ok(())
    }

    fn vmm_granularity(&self) -> Option<usize> {
        let v = self.rt.vmm?;
        if std::env::var("SMALLTIDE_KV_PAGED").map_or(false, |x| x.trim() == "0") {
            return None;
        }
        self.bind();
        let prop = self.vmm_prop();
        let mut g = 0usize;
        let r = unsafe { (v.granularity)(&mut g, &prop, 0) };
        (r == 0 && g > 0).then_some(g)
    }

    fn vmm_reserve(&self, size: usize) -> Result<DeviceBuf> {
        let v = self.rt.vmm.ok_or_else(|| SmallTideError::Unsupported("hip vmm".into()))?;
        self.bind();
        let mut ptr: *mut c_void = ptr::null_mut();
        unsafe { check_hip((v.reserve)(&mut ptr, size, 0, ptr::null_mut(), 0), "hipMemAddressReserve")? };
        let id = self.next_handle();
        // Virtual address reservation: freed via `hipMemAddressFree` (never `hipFree`).
        self.dev_bufs.lock().unwrap().insert(id, DeviceAlloc { ptr, size_bytes: size, borrowed: false, vmm_reserved: true });
        Ok(DeviceBuf { id, offset_bytes: 0, size_bytes: size })
    }

    fn vmm_create(&self, size: usize) -> Result<u64> {
        let v = self.rt.vmm.ok_or_else(|| SmallTideError::Unsupported("hip vmm".into()))?;
        self.bind();
        let prop = self.vmm_prop();
        let mut h: *mut c_void = ptr::null_mut();
        unsafe { check_hip((v.create)(&mut h, size, &prop, 0), "hipMemCreate")? };
        let id = self.next_handle();
        self.vmm_handles.lock().unwrap().insert(id, (h as usize, size));
        Ok(id)
    }

    fn vmm_map(&self, va: DeviceBuf, offset: usize, handle: u64) -> Result<()> {
        self.flush_all_streams()?;
        let v = self.rt.vmm.ok_or_else(|| SmallTideError::Unsupported("hip vmm".into()))?;
        self.bind();
        let (h, size) = *self.vmm_handles.lock().unwrap().get(&handle).ok_or_else(|| SmallTideError::Backend {
            backend: "hip",
            message: format!("vmm_map: unknown handle {handle}"),
        })?;
        let base = self.dev_ptr(va)? as usize + offset;
        let desc = crate::ffi::HipMemAccessDesc { location_type: 1, location_id: self.device_id, flags: 3 };
        unsafe {
            check_hip((v.map)(base as *mut c_void, size, 0, h as *mut c_void, 0), "hipMemMap")?;
            check_hip((v.set_access)(base as *mut c_void, size, &desc, 1), "hipMemSetAccess")?;
        }
        Ok(())
    }

    fn vmm_unmap(&self, va: DeviceBuf, offset: usize, size: usize) -> Result<()> {
        self.flush_all_streams()?;
        let v = self.rt.vmm.ok_or_else(|| SmallTideError::Unsupported("hip vmm".into()))?;
        self.bind();
        let base = self.dev_ptr(va)? as usize + offset;
        unsafe { check_hip((v.unmap)(base as *mut c_void, size), "hipMemUnmap") }
    }

    fn vmm_release(&self, handle: u64) -> Result<()> {
        let f = self
            .rt
            .vmm
            .and_then(|v| v.release)
            .ok_or_else(|| SmallTideError::Unsupported("hip vmm release".into()))?;
        self.bind();
        if let Some((h, _size)) = self.vmm_handles.lock().unwrap().remove(&handle) {
            unsafe { check_hip(f(h as *mut c_void), "hipMemRelease")? };
        }
        Ok(())
    }

    fn stream_wait_value_ge(&self, stream: Stream, flag: DeviceBuf, value: u32) -> Result<()> {
        const HIP_STREAM_WAIT_VALUE_GTE: u32 = 0x0;
        let f = self.rt.hip_stream_wait_value32.ok_or_else(|| SmallTideError::Unsupported("hipStreamWaitValue32".into()))?;
        let s = self.raw_stream(stream)?;
        let ptr = self.dev_ptr(flag)?;
        unsafe { check_hip(f(s, ptr, value, HIP_STREAM_WAIT_VALUE_GTE, 0xFFFF_FFFF), "hipStreamWaitValue32") }
    }

    fn alloc_host_signal(&self, size_bytes: usize) -> Result<(DeviceBuf, PinnedBuf)> {
        self.bind();
        const HIP_HOST_MALLOC_PORTABLE: u32 = 0x1;
        const HIP_HOST_MALLOC_MAPPED: u32 = 0x2;
        const HIP_HOST_MALLOC_COHERENT: u32 = 0x4000_0000;
        let mut hptr: *mut c_void = ptr::null_mut();
        let r = unsafe {
            (self.rt.hip_host_malloc)(
                &mut hptr,
                size_bytes,
                HIP_HOST_MALLOC_PORTABLE | HIP_HOST_MALLOC_MAPPED | HIP_HOST_MALLOC_COHERENT,
            )
        };
        if r != 0 || hptr.is_null() {
            static LOGGED_FALLBACK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !LOGGED_FALLBACK.swap(true, Ordering::Relaxed) {
                eprintln!("[hip] alloc_host_signal: HIP_HOST_MALLOC_COHERENT failed (hipError_t={r}); falling back to non-coherent mapped host memory");
            }
            return self.alloc_host_mapped(size_bytes);
        }
        static LOGGED_COHERENT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
        if !LOGGED_COHERENT.swap(true, Ordering::Relaxed) {
            eprintln!("[hip] alloc_host_signal: coherent mapped host memory active");
        }
        let mut dptr: *mut c_void = ptr::null_mut();
        let r2 = unsafe { (self.rt.hip_host_get_device_pointer)(&mut dptr, hptr, 0) };
        if r2 != 0 || dptr.is_null() {
            unsafe { let _ = (self.rt.hip_host_free)(hptr); }
            check_hip(r2, "hipHostGetDevicePointer(signal)")?;
            return Err(SmallTideError::Backend { backend: "hip", message: "null device pointer for coherent signal memory".into() });
        }
        let pid = self.next_handle();
        self.pinned_bufs.lock().unwrap().insert(pid, PinnedAlloc { ptr: hptr, size_bytes });
        let did = self.next_handle();
        self.dev_bufs
            .lock()
            .unwrap()
            .insert(did, DeviceAlloc { ptr: dptr, size_bytes, borrowed: true, vmm_reserved: false });
        Ok((DeviceBuf { id: did, offset_bytes: 0, size_bytes }, PinnedBuf { id: pid, size_bytes }))
    }

    fn rescue_write_route(
        &self,
        dst: DeviceBuf,
        src: DeviceBuf,
        n_words: usize,
        sentinel_idx: usize,
        ticket: u32,
        stream: Stream,
    ) -> Result<()> {
        let mut d_dst = self.dev_ptr(dst)?;
        let mut d_src = self.dev_ptr(src)?;
        let mut n_arg = n_words as u32;
        let mut s_arg = sentinel_idx as u32;
        let mut t_arg = ticket;
        let mut args = [p(&mut d_dst), p(&mut d_src), p(&mut n_arg), p(&mut s_arg), p(&mut t_arg)];
        self.launch(self.kernels.rescue_write_route, (1, 1, 1), 32, &mut args, stream, "launch(rescue_write_route)")
    }

    fn rescue_apply_patch(
        &self,
        slot_table: DeviceBuf,
        patch_hdr: DeviceBuf,
        full_table: DeviceBuf,
        total_entries: usize,
        probe: Option<DeviceBuf>,
        layer_id: usize,
        ticket: u32,
        stream: Stream,
    ) -> Result<()> {
        let mut d_tbl = self.dev_ptr(slot_table)?;
        let mut d_pat = self.dev_ptr(patch_hdr)?;
        let mut d_full = self.dev_ptr(full_table)?;
        let mut tot = total_entries as u32;
        let mut d_probe = self.opt_dev_ptr(probe)?;
        let mut lid = layer_id as u32;
        let mut tkt = ticket;
        let mut args = [
            p(&mut d_tbl),
            p(&mut d_pat),
            p(&mut d_full),
            p(&mut tot),
            p(&mut d_probe),
            p(&mut lid),
            p(&mut tkt),
        ];
        self.launch(self.kernels.rescue_apply_patch, (1, 1, 1), 256, &mut args, stream, "launch(rescue_apply_patch)")
    }

    fn rescue_wait_and_patch(
        &self,
        slot_table: DeviceBuf,
        flag: DeviceBuf,
        ticket: u32,
        patch_hdr: DeviceBuf,
        full_table: DeviceBuf,
        total_entries: usize,
        probe: Option<DeviceBuf>,
        layer_id: usize,
        stream: Stream,
    ) -> Result<()> {
        let mut d_tbl = self.dev_ptr(slot_table)?;
        let mut d_flag = self.dev_ptr(flag)?;
        let mut tkt = ticket;
        let mut d_pat = self.dev_ptr(patch_hdr)?;
        let mut d_full = self.dev_ptr(full_table)?;
        let mut tot = total_entries as u32;
        let mut d_probe = self.opt_dev_ptr(probe)?;
        let mut lid = layer_id as u32;
        let mut args = [
            p(&mut d_tbl),
            p(&mut d_flag),
            p(&mut tkt),
            p(&mut d_pat),
            p(&mut d_full),
            p(&mut tot),
            p(&mut d_probe),
            p(&mut lid),
        ];
        self.launch(self.kernels.rescue_wait_and_patch, (1, 1, 1), 256, &mut args, stream, "launch(rescue_wait_and_patch)")
    }

    fn alloc_host_mapped(&self, size_bytes: usize) -> Result<(DeviceBuf, PinnedBuf)> {
        self.bind();
        const HIP_HOST_MALLOC_PORTABLE: u32 = 0x1;
        const HIP_HOST_MALLOC_MAPPED: u32 = 0x2;
        let mut hptr: *mut c_void = ptr::null_mut();
        unsafe {
            check_hip(
                (self.rt.hip_host_malloc)(&mut hptr, size_bytes, HIP_HOST_MALLOC_PORTABLE | HIP_HOST_MALLOC_MAPPED),
                "hipHostMalloc(mapped)",
            )?;
        }
        let mut dptr: *mut c_void = ptr::null_mut();
        let r = unsafe { (self.rt.hip_host_get_device_pointer)(&mut dptr, hptr, 0) };
        if r != 0 || dptr.is_null() {
            unsafe { let _ = (self.rt.hip_host_free)(hptr); }
            check_hip(r, "hipHostGetDevicePointer")?;
            return Err(SmallTideError::Backend { backend: "hip", message: "null device pointer for mapped host memory".into() });
        }
        let pid = self.next_handle();
        self.pinned_bufs.lock().unwrap().insert(pid, PinnedAlloc { ptr: hptr, size_bytes });
        let did = self.next_handle();
        self.dev_bufs
            .lock()
            .unwrap()
            .insert(did, DeviceAlloc { ptr: dptr, size_bytes, borrowed: true, vmm_reserved: false });
        Ok((DeviceBuf { id: did, offset_bytes: 0, size_bytes }, PinnedBuf { id: pid, size_bytes }))
    }

    fn alloc_pinned(&self, size_bytes: usize) -> Result<PinnedBuf> {
        self.bind();
        let mut ptr: *mut c_void = ptr::null_mut();
        unsafe {
            check_hip(
                (self.rt.hip_host_malloc)(&mut ptr, size_bytes, HIP_HOST_MALLOC_DEFAULT),
                "hipHostMalloc",
            )?;
        }
        let id = self.next_handle();
        self.pinned_bufs
            .lock()
            .unwrap()
            .insert(id, PinnedAlloc { ptr, size_bytes });
        Ok(PinnedBuf { id, size_bytes })
    }

    fn free_pinned(&self, buf: PinnedBuf) -> Result<()> {
        self.flush_all_streams()?; // a deferred kernel may still dereference it
        if let Some(a) = self.pinned_bufs.lock().unwrap().remove(&buf.id) {
            unsafe { check_hip((self.rt.hip_host_free)(a.ptr), "hipHostFree")? };
        }
        Ok(())
    }

    unsafe fn pinned_as_mut_slice(&self, buf: PinnedBuf) -> Result<&mut [u8]> {
        let (ptr, len) = self.pinned_entry(buf)?;
        Ok(std::slice::from_raw_parts_mut(ptr as *mut u8, len))
    }

    fn create_stream(&self, _kind: QueueKind) -> Result<Stream> {
        self.bind();
        let mut s: HipStream = ptr::null_mut();
        unsafe {
            check_hip(
                (self.rt.hip_stream_create_with_flags)(&mut s, HIP_STREAM_NON_BLOCKING),
                "hipStreamCreateWithFlags",
            )?;
        }
        let id = self.next_handle();
        self.streams.lock().unwrap().insert(id, StreamEntry(s));
        Ok(Stream(id))
    }

    fn destroy_stream(&self, stream: Stream) -> Result<()> {
        // Issue any deferred run first, then drop its (now empty) pending entry.
        self.flush_stream_id(stream.0)?;
        self.auto_graph.lock().unwrap().pending.remove(&stream.0);
        if let Some(s) = self.streams.lock().unwrap().remove(&stream.0) {
            unsafe { check_hip((self.rt.hip_stream_destroy)(s.0), "hipStreamDestroy")? };
        }
        Ok(())
    }

    fn create_event(&self) -> Result<Event> {
        self.bind();
        let mut e: HipEvent = ptr::null_mut();
        unsafe {
            check_hip(
                (self.rt.hip_event_create_with_flags)(&mut e, HIP_EVENT_DISABLE_TIMING),
                "hipEventCreateWithFlags",
            )?;
        }
        let id = self.next_handle();
        self.events.lock().unwrap().insert(id, EventEntry(e));
        Ok(Event(id))
    }

    fn destroy_event(&self, event: Event) -> Result<()> {
        if let Some(e) = self.events.lock().unwrap().remove(&event.0) {
            unsafe { check_hip((self.rt.hip_event_destroy)(e.0), "hipEventDestroy")? };
        }
        Ok(())
    }

    fn record_event(&self, event: Event, stream: Stream) -> Result<()> {
        let e = self.raw_event(event)?;
        let s = self.raw_stream(stream)?;
        unsafe { check_hip((self.rt.hip_event_record)(e, s), "hipEventRecord") }
    }

    fn stream_wait_event(&self, stream: Stream, event: Event) -> Result<()> {
        let e = self.raw_event(event)?;
        let s = self.raw_stream(stream)?;
        unsafe { check_hip((self.rt.hip_stream_wait_event)(s, e, 0), "hipStreamWaitEvent") }
    }

    fn sync_event(&self, event: Event) -> Result<()> {
        let e = self.raw_event(event)?;
        unsafe { check_hip((self.rt.hip_event_synchronize)(e), "hipEventSynchronize") }
    }

    fn query_event(&self, event: Event) -> Result<bool> {
        let e = self.raw_event(event)?;
        let code = unsafe { (self.rt.hip_event_query)(e) };
        match code {
            0 => Ok(true),
            HIP_ERROR_NOT_READY => Ok(false),
            other => check_hip(other, "hipEventQuery").map(|_| false),
        }
    }

    fn seg_mark(&self, label: &'static str, stream: Stream) {
        // Fast path when segment timing is off.
        {
            let g = self.seg_timer.lock().unwrap();
            if g.is_none() {
                return;
            }
        }
        // Flush any AutoGraph run BEFORE taking the seg lock: issue_run's eager
        // path goes through launch_raw, which re-locks seg_timer when
        // SMALLTIDE_SEGTIME_KERNELS is set (holding it here would self-deadlock).
        if let Ok(s) = self.raw_stream(stream) {
            let mut g = self.seg_timer.lock().unwrap();
            let Some(t) = g.as_mut() else { return };
            if t.marks.len() + 1 >= t.events.len() {
                self.flush_segments_partial(t);
                if t.marks.len() + 1 >= t.events.len() {
                    self.flush_segments(t);
                }
            }
            let i = t.marks.len();
            unsafe { let _ = (self.rt.hip_event_record)(t.events[i], s); }
            t.marks.push(label);
        }
    }

    fn sync_stream(&self, stream: Stream) -> Result<()> {
        self.bind();
        let s = self.raw_stream(stream)?;
        let t0 = std::time::Instant::now();
        let r = unsafe { check_hip((self.rt.hip_stream_synchronize)(s), "hipStreamSynchronize") };
        self.stat_sync_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.stat_syncs.fetch_add(1, Ordering::Relaxed);
        r
    }

    fn memcpy_d2h_async(
        &self,
        dst: PinnedBuf,
        dst_offset: usize,
        src: DeviceBuf,
        src_offset: usize,
        len: usize,
        stream: Stream,
    ) -> Result<()> {
        let d = self.dev_ptr(src)?;
        let (h, h_len) = self.pinned_entry(dst)?;
        if src_offset + len > src.size_bytes || dst_offset + len > h_len {
            return Err(SmallTideError::Backend {
                backend: "hip",
                message: "memcpy_d2h_async out of bounds".into(),
            });
        }
        let s = self.raw_stream(stream)?;
        unsafe {
            let src_p = (d as *const u8).add(src_offset) as *const c_void;
            let dst_p = (h as *mut u8).add(dst_offset) as *mut c_void;
            check_hip(
                (self.rt.hip_memcpy_async)(dst_p, src_p, len, HIP_MEMCPY_DEVICE_TO_HOST, s),
                "hipMemcpyAsync(D2H)",
            )
        }
    }

    fn memcpy_d2d_async(
        &self,
        dst: DeviceBuf,
        dst_offset: usize,
        src: DeviceBuf,
        src_offset: usize,
        len: usize,
        stream: Stream,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        let d = self.dev_ptr(dst)?;
        let sp = self.dev_ptr(src)?;
        if src_offset + len > src.size_bytes || dst_offset + len > dst.size_bytes {
            return Err(SmallTideError::Backend {
                backend: "hip",
                message: "memcpy_d2d_async out of bounds".into(),
            });
        }
        let s = self.raw_stream(stream)?;
        unsafe {
            let src_p = (sp as *const u8).add(src_offset) as *const c_void;
            let dst_p = (d as *mut u8).add(dst_offset) as *mut c_void;
            check_hip(
                (self.rt.hip_memcpy_async)(dst_p, src_p, len, HIP_MEMCPY_DEVICE_TO_DEVICE, s),
                "hipMemcpyAsync(D2D)",
            )
        }
    }

    fn memcpy_h2d_async(
        &self,
        dst: DeviceBuf,
        dst_offset: usize,
        src: PinnedBuf,
        src_offset: usize,
        len: usize,
        stream: Stream,
    ) -> Result<()> {
        let d = self.dev_ptr(dst)?;
        let (h, h_len) = self.pinned_entry(src)?;
        if dst_offset + len > dst.size_bytes || src_offset + len > h_len {
            return Err(SmallTideError::Backend {
                backend: "hip",
                message: "memcpy_h2d_async out of bounds".into(),
            });
        }
        let s = self.raw_stream(stream)?;
        unsafe {
            let dst_p = (d as *mut u8).add(dst_offset) as *mut c_void;
            let src_p = (h as *const u8).add(src_offset) as *const c_void;
            check_hip(
                (self.rt.hip_memcpy_async)(dst_p, src_p, len, HIP_MEMCPY_HOST_TO_DEVICE, s),
                "hipMemcpyAsync(H2D)",
            )
        }
    }

    fn memcpy_d2h_sync(
        &self,
        dst: &mut [u8],
        src: DeviceBuf,
        src_offset: usize,
        stream: Stream,
    ) -> Result<()> {
        if dst.is_empty() {
            return self.sync_stream(stream);
        }
        let d = self.dev_ptr(src)?;
        if src_offset + dst.len() > src.size_bytes {
            return Err(SmallTideError::Backend {
                backend: "hip",
                message: "memcpy_d2h_sync out of bounds".into(),
            });
        }
        let src_p = unsafe { (d as *const u8).add(src_offset) as *const c_void };
        // Single-sync path for decode-sized readbacks (drafts, argmax, filtered logits, route logs):
        // stream-ordered async D2H into a reusable pinned bounce buffer + one hipStreamSynchronize,
        // avoiding a second blocking default-stream hipMemcpy round-trip on WDDM.
        // Single-sync stream-ordered bounce for tiny readbacks (<= 4 KiB). Larger D2H copies
        // sync `stream` first so a queued SDMA D2H waiting on `compute_stream` cannot block
        // `copy_stream`'s concurrent H2D DMAs during mapped-doorbell execution on WDDM.
        const MAX_BOUNCE_BYTES: usize = 4096;
        if dst.len() <= MAX_BOUNCE_BYTES {
            let s = self.raw_stream(stream)?;
            let mut guard = self.d2h_bounce.lock().unwrap();
            let need = MAX_BOUNCE_BYTES;
            if guard.as_ref().map_or(true, |b| b.cap < dst.len()) {
                let mut hptr: *mut c_void = ptr::null_mut();
                let r = unsafe { (self.rt.hip_host_malloc)(&mut hptr, need, HIP_HOST_MALLOC_DEFAULT) };
                if r == 0 && !hptr.is_null() {
                    if let Some(old) = guard.replace(D2hBounce { ptr: hptr, cap: need }) {
                        unsafe { let _ = (self.rt.hip_host_free)(old.ptr); }
                    }
                }
            }
            if let Some(b) = guard.as_ref().filter(|b| b.cap >= dst.len()) {
                unsafe {
                    check_hip(
                        (self.rt.hip_memcpy_async)(b.ptr, src_p, dst.len(), HIP_MEMCPY_DEVICE_TO_HOST, s),
                        "hipMemcpyAsync(D2H sync)",
                    )?;
                }
                self.sync_stream(stream)?;
                unsafe {
                    ptr::copy_nonoverlapping(b.ptr as *const u8, dst.as_mut_ptr(), dst.len());
                }
                return Ok(());
            }
        }
        self.sync_stream(stream)?;
        unsafe {
            check_hip(
                (self.rt.hip_memcpy)(
                    dst.as_mut_ptr() as *mut c_void,
                    src_p,
                    dst.len(),
                    HIP_MEMCPY_DEVICE_TO_HOST,
                ),
                "hipMemcpy(D2H)",
            )
        }
    }

    fn begin_graph_capture(&self, stream: Stream) -> Result<()> {
        self.bind();
        // GLOBAL capture mode: flush every stream's collected run first, or a
        // later flush on another stream would issue work during capture.
        self.flush_all_streams()?;
        let s = self.raw_stream_nf(stream)?;
        unsafe {
            check_hip(
                (self.rt.hip_stream_begin_capture)(s, HIP_STREAM_CAPTURE_MODE_GLOBAL),
                "hipStreamBeginCapture",
            )?;
        }
        self.capture_depth.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn end_graph_capture(&self, stream: Stream) -> Result<Graph> {
        let s = self.raw_stream_nf(stream)?;
        let mut graph: HipGraph = ptr::null_mut();
        let mut exec: HipGraphExec = ptr::null_mut();
        let res = unsafe {
            (|| {
                check_hip((self.rt.hip_stream_end_capture)(s, &mut graph), "hipStreamEndCapture")?;
                check_hip(
                    (self.rt.hip_graph_instantiate)(&mut exec, graph, ptr::null_mut(), ptr::null_mut(), 0),
                    "hipGraphInstantiate",
                )
            })()
        };
        // Decrement only after capture actually ended (refcount, not a store):
        // launches between end-of-capture and here still go eager, never deferred
        // into a half-open capture.
        let _ = self.capture_depth.try_update(Ordering::Relaxed, Ordering::Relaxed, |v| Some(v.saturating_sub(1)));
        res?;
        let id = self.next_handle();
        self.graphs
            .lock()
            .unwrap()
            .insert(id, GraphEntry { graph, exec });
        Ok(Graph(id))
    }

    fn launch_graph(&self, graph: Graph, stream: Stream) -> Result<()> {
        let s = self.raw_stream(stream)?;
        let exec = {
            let guard = self.graphs.lock().unwrap();
            guard
                .get(&graph.0)
                .map(|g| g.exec)
                .ok_or_else(|| SmallTideError::Backend {
                    backend: "hip",
                    message: format!("invalid Graph id={}", graph.0),
                })?
        };
        unsafe { check_hip((self.rt.hip_graph_launch)(exec, s), "hipGraphLaunch") }
    }

    fn tag_auto_graph(&self, stream: Stream, tag: u64) {
        HipBackend::tag_auto_graph(self, stream, tag);
    }

    fn auto_graph_stats(&self) -> Option<(u64, u64, u64, u64, u64)> {
        self.auto_graph_on.then(|| HipBackend::auto_graph_stats(self))
    }

    fn take_host_stats(&self) -> (u64, f64, u64, f64) {
        let s = HipBackend::take_host_stats(self);
        (s.launches, s.launch_ms, s.syncs, s.sync_wait_ms)
    }

    fn set_kernel_timing(&self, on: bool) -> Result<()> {
        HipBackend::set_kernel_timing(self, on)
    }

    fn take_kernel_times(&self) -> Vec<(&'static str, u64, f64)> {
        HipBackend::take_kernel_times(self)
    }

    fn set_segment_timing(&self, on: bool) -> Result<()> {
        HipBackend::set_segment_timing(self, on)
    }

    fn take_segment_times(&self) -> Vec<(&'static str, u64, f64)> {
        HipBackend::take_segment_times(self)
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_lmhead_argmax(
        &self,
        out_token: DeviceBuf,
        out_val: DeviceBuf,
        part_val: DeviceBuf,
        part_idx: DeviceBuf,
        x: DeviceBuf,
        w_fp8: DeviceBuf,
        row_scales: DeviceBuf,
        rows: usize,
        vocab: usize,
        k_cols: usize,
        chunk_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0
            || rows > 8
            || vocab == 0
            || k_cols == 0
            || k_cols > 4096
            || k_cols % 16 != 0
            || chunk_cols < 4
            || chunk_cols % 4 != 0
        {
            return Err(SmallTideError::Unsupported(format!(
                "qwen4_lmhead_argmax contract violated (rows={rows}, vocab={vocab}, k_cols={k_cols}, chunk_cols={chunk_cols})"
            )));
        }
        let mut n_chunks = vocab.div_ceil(chunk_cols) as u32;
        let (mut pot, mut pov, mut ppv, mut ppi, mut px, mut pw, mut psc) = (
            self.dev_ptr(out_token)?,
            self.dev_ptr(out_val)?,
            self.dev_ptr(part_val)?,
            self.dev_ptr(part_idx)?,
            self.dev_ptr(x)?,
            self.dev_ptr(w_fp8)?,
            self.dev_ptr(row_scales)?,
        );
        let (mut nr, mut nv, mut nk, mut nc) = (
            rows as u32,
            vocab as u32,
            k_cols as u32,
            chunk_cols as u32,
        );
        let mut args = [
            p(&mut ppv), p(&mut ppi), p(&mut px), p(&mut pw), p(&mut psc),
            p(&mut nr), p(&mut nv), p(&mut nk), p(&mut nc),
        ];
        self.launch(
            self.kernels.qwen4_lmhead_argmax_f32,
            (n_chunks, 1, 1),
            128,
            &mut args,
            stream,
            "launch(qwen4_lmhead_argmax)",
        )?;
        let mut rargs = [p(&mut pot), p(&mut pov), p(&mut ppv), p(&mut ppi), p(&mut nr), p(&mut n_chunks)];
        self.launch(
            self.kernels.qwen4_argmax_reduce_f32,
            (rows as u32, 1, 1),
            32,
            &mut rargs,
            stream,
            "launch(qwen4_argmax_reduce)",
        )
    }

    /// Wave 10L-2 lm_head Q4 certified path (FP8 sidecar only on HIP for now; the BF16
    /// variant stays on the trait default `false` until its pack/rescore kernels are
    /// ported). Capability rule: every kernel of the FP8 path must be loaded.
    fn supports_lmhead_q4_cert(&self) -> bool {
        self.kernels.lmhead_q4_pack.is_some()
            && self.kernels.lmhead_q4_init.is_some()
            && self.kernels.lmhead_q4_screen_r1.is_some()
            && self.kernels.lmhead_q4_screen_r4.is_some()
            && self.kernels.lmhead_q4_screen_r8.is_some()
            && self.kernels.lmhead_q4_screen_r16.is_some()
            && self.kernels.lmhead_fp8_rescore_top1.is_some()
            && self.kernels.lmhead_q4_draft_argmax.is_some()
            && self.kernels.lmhead_q4_collect_cands.is_some()
            && self.kernels.lmhead_fp8_rescore_cands.is_some()
            && self.kernels.lmhead_fp8_rescore_overflow_batch.is_some()
    }

    #[allow(clippy::too_many_arguments)]
    fn lmhead_q4_cert_pack(
        &self,
        q4_w: DeviceBuf,
        q4_meta: DeviceBuf,
        q4_row_norms: DeviceBuf,
        w_fp8: DeviceBuf,
        row_scales: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        if n_rows == 0 || k_cols < 128 || k_cols % 128 != 0 {
            return Err(SmallTideError::Backend {
                backend: "hip",
                message: format!(
                    "lmhead_q4_cert_pack requires k_cols >= 128 and k_cols % 128 == 0 (got n_rows={n_rows}, k_cols={k_cols})"
                ),
            });
        }
        let (mut pq, mut pm, mut prn, mut pw, mut ps) = (
            self.dev_ptr(q4_w)?,
            self.dev_ptr(q4_meta)?,
            self.dev_ptr(q4_row_norms)?,
            self.dev_ptr(w_fp8)?,
            self.dev_ptr(row_scales)?,
        );
        let (mut nr, mut kc) = (n_rows as u32, k_cols as u32);
        let mut args = [p(&mut pq), p(&mut pm), p(&mut prn), p(&mut pw), p(&mut ps), p(&mut nr), p(&mut kc)];
        self.launch(
            self.require_kernel(self.kernels.lmhead_q4_pack, "smalltide_lmhead_q4_pack")?,
            (n_rows.div_ceil(8) as u32, 1, 1),
            256,
            &mut args,
            stream,
            "launch(lmhead_q4_pack)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lmhead_q4_cert_rows(
        &self,
        logits_out: DeviceBuf,
        x: DeviceBuf,
        w_fp8: DeviceBuf,
        row_scales: DeviceBuf,
        q4_w: DeviceBuf,
        q4_meta: DeviceBuf,
        q4_row_norms: DeviceBuf,
        cand_ids: DeviceBuf,
        cand_count: DeviceBuf,
        best_lb_bits: DeviceBuf,
        rows: usize,
        n_rows: usize,
        k_cols: usize,
        max_cand: usize,
        margin: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if rows > 16 || k_cols < 128 || k_cols % 128 != 0 || k_cols > 8192 || max_cand == 0 {
            return Err(SmallTideError::Backend {
                backend: "hip",
                message: format!(
                    "lmhead_q4_cert_rows unsupported dims: rows={rows}, n_rows={n_rows}, k_cols={k_cols}, max_cand={max_cand}"
                ),
            });
        }
        if !self.supports_lmhead_q4_cert() {
            return Err(SmallTideError::Unsupported("lmhead_q4_cert_rows".into()));
        }
        let (mut pl, mut px, mut pw, mut ps) = (
            self.dev_ptr(logits_out)?,
            self.dev_ptr(x)?,
            self.dev_ptr(w_fp8)?,
            self.dev_ptr(row_scales)?,
        );
        let (mut pq, mut pm, mut prn, mut pc, mut pcnt, mut pblb) = (
            self.dev_ptr(q4_w)?,
            self.dev_ptr(q4_meta)?,
            self.dev_ptr(q4_row_norms)?,
            self.dev_ptr(cand_ids)?,
            self.dev_ptr(cand_count)?,
            self.dev_ptr(best_lb_bits)?,
        );
        let (mut mr, mut nr, mut kc, mut mc, mut mg) = (rows as u32, n_rows as u32, k_cols as u32, max_cand as u32, margin);

        // Step 0: reset best/cand_count, pre-convert x -> BF16, block-64 sums and row norms.
        let mut args0 = [p(&mut pblb), p(&mut pcnt), p(&mut px), p(&mut mr), p(&mut kc)];
        self.launch(
            self.require_kernel(self.kernels.lmhead_q4_init, "smalltide_lmhead_q4_init")?,
            (1, mr, 1),
            256,
            &mut args0,
            stream,
            "launch(lmhead_q4_init)",
        )?;

        // Step 1: wave32 Q4 screener (one warp per vocab row; weights read once).
        let (screen_fn, screen_name) = if rows == 1 {
            (
                self.require_kernel(self.kernels.lmhead_q4_screen_r1, "smalltide_lmhead_q4_screen_r1")?,
                "launch(lmhead_q4_screen_r1)",
            )
        } else if rows <= 4 {
            (
                self.require_kernel(self.kernels.lmhead_q4_screen_r4, "smalltide_lmhead_q4_screen_r4")?,
                "launch(lmhead_q4_screen_r4)",
            )
        } else if rows <= 8 {
            (
                self.require_kernel(self.kernels.lmhead_q4_screen_r8, "smalltide_lmhead_q4_screen_r8")?,
                "launch(lmhead_q4_screen_r8)",
            )
        } else {
            (
                self.require_kernel(self.kernels.lmhead_q4_screen_r16, "smalltide_lmhead_q4_screen_r16")?,
                "launch(lmhead_q4_screen_r16)",
            )
        };
        let mut args1 = [p(&mut pl), p(&mut pblb), p(&mut pq), p(&mut pm), p(&mut prn), p(&mut mr), p(&mut nr), p(&mut kc)];
        self.launch(screen_fn, (n_rows.div_ceil(8) as u32, 1, 1), 256, &mut args1, stream, screen_name)?;

        // Step 1b: exact FP8 rescore of the single approximate winner per row.
        let mut args1b = [p(&mut pblb), p(&mut px), p(&mut pw), p(&mut ps), p(&mut nr), p(&mut kc)];
        self.launch(
            self.require_kernel(self.kernels.lmhead_fp8_rescore_top1, "smalltide_lmhead_fp8_rescore_top1")?,
            (mr, 1, 1),
            256,
            &mut args1b,
            stream,
            "launch(lmhead_fp8_rescore_top1)",
        )?;

        // Step 2: collect candidates above the certified threshold; mask the rest to -inf.
        let mut args2 = [p(&mut pl), p(&mut pc), p(&mut pcnt), p(&mut pblb), p(&mut nr), p(&mut mc), p(&mut mg)];
        self.launch(
            self.require_kernel(self.kernels.lmhead_q4_collect_cands, "smalltide_lmhead_q4_collect_cands")?,
            (n_rows.div_ceil(1024) as u32, mr, 1),
            256,
            &mut args2,
            stream,
            "launch(lmhead_q4_collect_cands)",
        )?;

        // Step 3: exact FP8 rescore of the surviving candidates.
        let rescore_grid_x = if rows >= 8 { 32u32 } else { 64u32 };
        let mut args3 = [p(&mut pl), p(&mut px), p(&mut pw), p(&mut ps), p(&mut pc), p(&mut pcnt), p(&mut nr), p(&mut kc), p(&mut mc)];
        self.launch(
            self.require_kernel(self.kernels.lmhead_fp8_rescore_cands, "smalltide_lmhead_fp8_rescore_cands")?,
            (rescore_grid_x, mr, 1),
            128,
            &mut args3,
            stream,
            "launch(lmhead_fp8_rescore_cands)",
        )?;

        // Step 3b: exact FP8 rescore for rows whose candidate count overflowed.
        let mut args3b = [p(&mut pl), p(&mut px), p(&mut pw), p(&mut ps), p(&mut pcnt), p(&mut mr), p(&mut nr), p(&mut kc), p(&mut mc)];
        self.launch(
            self.require_kernel(
                self.kernels.lmhead_fp8_rescore_overflow_batch,
                "smalltide_lmhead_fp8_rescore_overflow_batch",
            )?,
            (n_rows.div_ceil(4) as u32, 1, 1),
            128,
            &mut args3b,
            stream,
            "launch(lmhead_fp8_rescore_overflow_batch)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lmhead_q4_draft_argmax(
        &self,
        out_ids: DeviceBuf,
        x: DeviceBuf,
        q4_w: DeviceBuf,
        q4_meta: DeviceBuf,
        best_lb_bits: DeviceBuf,
        rows: usize,
        n_rows: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if rows > 8 || k_cols < 128 || k_cols % 128 != 0 || k_cols > 8192 || n_rows == 0 {
            return Err(SmallTideError::Backend {
                backend: "hip",
                message: format!(
                    "lmhead_q4_draft_argmax unsupported dims: rows={rows}, n_rows={n_rows}, k_cols={k_cols}"
                ),
            });
        }
        if !self.supports_lmhead_q4_cert() {
            return Err(SmallTideError::Unsupported("lmhead_q4_draft_argmax".into()));
        }
        let (mut po, mut px, mut pq, mut pm, mut pblb) = (
            self.dev_ptr(out_ids)?,
            self.dev_ptr(x)?,
            self.dev_ptr(q4_w)?,
            self.dev_ptr(q4_meta)?,
            self.dev_ptr(best_lb_bits)?,
        );
        let (mut mr, mut nr, mut kc) = (rows as u32, n_rows as u32, k_cols as u32);
        let mut args0 = [p(&mut pblb), p(&mut po), p(&mut px), p(&mut mr), p(&mut kc)];
        self.launch(
            self.require_kernel(self.kernels.lmhead_q4_init, "smalltide_lmhead_q4_init")?,
            (1, mr, 1),
            256,
            &mut args0,
            stream,
            "launch(lmhead_q4_init)",
        )?;
        let mut args1 = [p(&mut po), p(&mut pblb), p(&mut pq), p(&mut pm), p(&mut mr), p(&mut nr), p(&mut kc)];
        self.launch(
            self.require_kernel(self.kernels.lmhead_q4_draft_argmax, "smalltide_lmhead_q4_draft_argmax")?,
            (n_rows.div_ceil(8) as u32, 1, 1),
            256,
            &mut args1,
            stream,
            "launch(lmhead_q4_draft_argmax)",
        )
    }

    fn qwen4_publish_route_mapped(
        &self,
        route: DeviceBuf,
        mapped_step: DeviceBuf,
        layer: usize,
        rows: usize,
        seq: u64,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 8 {
            return Err(SmallTideError::Unsupported(format!(
                "qwen4_publish_route_mapped supports 1..=8 rows (got {rows})"
            )));
        }
        let (mut pm, mut pr) = (self.dev_ptr(mapped_step)?, self.dev_ptr(route)?);
        let (mut lay, mut nr, mut sq) = (layer as u32, rows as u32, seq);
        let mut args = [p(&mut pm), p(&mut pr), p(&mut lay), p(&mut nr), p(&mut sq)];
        self.launch(
            self.kernels.qwen4_route_publish_f32,
            (1, 1, 1),
            32,
            &mut args,
            stream,
            "launch(qwen4_route_publish)",
        )
    }

    fn qwen4_publish_tokens_mapped(
        &self,
        argmax_ids: DeviceBuf,
        argmax_vals: DeviceBuf,
        mapped_final: DeviceBuf,
        rows: usize,
        seq: u64,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 8 {
            return Err(SmallTideError::Unsupported(format!(
                "qwen4_publish_tokens_mapped supports 1..=8 rows (got {rows})"
            )));
        }
        let (mut pm, mut pa, mut pv) = (
            self.dev_ptr(mapped_final)?,
            self.dev_ptr(argmax_ids)?,
            self.dev_ptr(argmax_vals)?,
        );
        let (mut nr, mut sq) = (rows as u32, seq);
        let mut args = [p(&mut pm), p(&mut pa), p(&mut pv), p(&mut nr), p(&mut sq)];
        self.launch(
            self.kernels.qwen4_token_publish_f32,
            (1, 1, 1),
            32,
            &mut args,
            stream,
            "launch(qwen4_token_publish)",
        )
    }

    fn qwen4_doorbell_publish(
        &self,
        mapped_ring: DeviceBuf,
        route: DeviceBuf,
        slot_table: DeviceBuf,
        x_mixed: DeviceBuf,
        d_mc_vram: Option<DeviceBuf>,
        layer: usize,
        rows: usize,
        hidden: usize,
        step_seq: u64,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 8 || hidden > 2048 {
            return Err(SmallTideError::Unsupported(format!(
                "qwen4_doorbell_publish supports rows 1..=8, hidden <= 2048 (got {rows}, {hidden})"
            )));
        }
        let (mut pm, mut pr, mut ps, mut px, mut pmc) = (
            self.dev_ptr(mapped_ring)?,
            self.dev_ptr(route)?,
            self.dev_ptr(slot_table)?,
            self.dev_ptr(x_mixed)?,
            self.opt_dev_ptr(d_mc_vram)?,
        );
        let (mut lay, mut nr, mut h, mut sq) = (layer as u32, rows as u32, hidden as u32, step_seq);
        let mut args = [
            p(&mut pm),
            p(&mut pr),
            p(&mut ps),
            p(&mut px),
            p(&mut lay),
            p(&mut nr),
            p(&mut h),
            p(&mut sq),
            p(&mut pmc),
        ];
        self.launch(
            self.kernels.qwen4_doorbell_publish_f32,
            (1, 1, 1),
            256,
            &mut args,
            stream,
            "launch(qwen4_doorbell_publish)",
        )
    }

    fn qwen4_doorbell_wait_scatter(
        &self,
        moe_tmp: DeviceBuf,
        mapped_ring: DeviceBuf,
        d_mc_vram: Option<DeviceBuf>,
        layer: usize,
        hidden: usize,
        step_seq: u64,
        stream: Stream,
    ) -> Result<()> {
        if hidden > 2048 {
            return Err(SmallTideError::Unsupported(format!(
                "qwen4_doorbell_wait_scatter supports hidden <= 2048 (got {hidden})"
            )));
        }
        let (mut pt, mut pm, mut pmc) = (
            self.dev_ptr(moe_tmp)?,
            self.dev_ptr(mapped_ring)?,
            self.opt_dev_ptr(d_mc_vram)?,
        );
        let (mut lay, mut h, mut sq) = (layer as u32, hidden as u32, step_seq);
        let mut args = [p(&mut pt), p(&mut pm), p(&mut pmc), p(&mut lay), p(&mut h), p(&mut sq)];
        self.launch(
            self.kernels.qwen4_doorbell_wait_scatter_f32,
            (1, 1, 1),
            256,
            &mut args,
            stream,
            "launch(qwen4_doorbell_wait_scatter)",
        )
    }

    fn qwen4_router_doorbell_group_256(
        &self,
        desc: DeviceBuf,
        route: DeviceBuf,
        router_logits: DeviceBuf,
        slot_table: DeviceBuf,
        xscratch: DeviceBuf,
        x: DeviceBuf,
        mapped_ring: DeviceBuf,
        num_experts: usize,
        rows: usize,
        hidden: usize,
        norm_topk_prob: bool,
        skip_x16: bool,
        layer: usize,
        step_seq: u64,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 8 || hidden > 2048 || num_experts > 256 {
            return Err(SmallTideError::Unsupported(format!(
                "qwen4_router_doorbell_group_256 unsupported (rows={rows}, hidden={hidden}, ne={num_experts})"
            )));
        }
        let (mut w, mut pr, mut rt, mut rl, mut stb) = (
            self.dev_ptr(desc)?,
            self.dev_ptr(desc.slice(4096, desc.size_bytes - 4096))?,
            self.dev_ptr(route)?,
            self.dev_ptr(router_logits)?,
            self.dev_ptr(slot_table)?,
        );
        let (mut xo, mut xi, mut pm) = (
            self.dev_ptr(xscratch)?,
            self.dev_ptr(x)?,
            self.dev_ptr(mapped_ring)?,
        );
        let (mut ne, mut nr, mut h, mut ntp, mut lay, mut sq) = (
            num_experts as u32,
            rows as u32,
            hidden as u32,
            (if norm_topk_prob { 1u32 } else { 0u32 }) | (if skip_x16 { 2u32 } else { 0u32 }),
            layer as u32,
            step_seq,
        );
        let mut args = [
            p(&mut w), p(&mut pr), p(&mut rt), p(&mut rl), p(&mut stb),
            p(&mut xo), p(&mut xi), p(&mut pm),
            p(&mut ne), p(&mut nr), p(&mut h), p(&mut ntp), p(&mut lay), p(&mut sq),
        ];
        self.launch(
            self.kernels.qwen4_router_doorbell_group_256,
            (1, 1, 1),
            256,
            &mut args,
            stream,
            "launch(qwen4_router_doorbell_group_256)",
        )
    }

    fn qwen4_moe_dispatch_grouped_256(
        &self,
        mid: DeviceBuf,
        tmp: DeviceBuf,
        xscratch: DeviceBuf,
        pool: DeviceBuf,
        desc: DeviceBuf,
        rows: usize,
        mp: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 16 {
            return Err(SmallTideError::Backend { backend: "hip", message: format!("qwen4_moe_dispatch_grouped_256: {rows} rows") });
        }
        let w = self.dev_ptr(desc)?;
        let pr = self.dev_ptr(desc.slice(4096, desc.size_bytes - 4096))?;
        let n_work = (rows * 8) as u32;
        let (mut a, mut x16, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(xscratch)?, self.dev_ptr(pool)?, w, pr);
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 0.0f32, 0.0f32);
        let mut args = [p(&mut a), p(&mut x16), p(&mut c), p(&mut d), p(&mut e), p(&mut st), p(&mut h), p(&mut i), p(&mut gc), p(&mut uc)];
        self.launch(self.kernels.moe_w13_grouped_wmma2, (n_work, (2 * i).div_ceil(128), 1), 256, &mut args, stream, "launch(moe_w13_grouped_wmma2)")?;
        let (mut a2, mut bm, mut c2, mut d2, mut e2, mut f2) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?, self.dev_ptr(pool)?, w, pr, 0u64);
        let mut args2 = [p(&mut a2), p(&mut bm), p(&mut c2), p(&mut d2), p(&mut e2), p(&mut f2), p(&mut st), p(&mut h), p(&mut i)];
        self.launch(self.kernels.moe_w2_grouped_wmma2, (n_work, h.div_ceil(128), 1), 256, &mut args2, stream, "launch(moe_w2_grouped_wmma2)")
    }

    fn destroy_graph(&self, graph: Graph) -> Result<()> {
        if let Some(g) = self.graphs.lock().unwrap().remove(&graph.0) {
            unsafe {
                let _ = (self.rt.hip_graph_exec_destroy)(g.exec);
                let _ = (self.rt.hip_graph_destroy)(g.graph);
            }
        }
        Ok(())
    }

    fn rms_norm(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        weight: DeviceBuf,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        let mut d_o = self.dev_ptr(out)?;
        let mut d_x = self.dev_ptr(x)?;
        let mut d_w = self.dev_ptr(weight)?;
        let s = self.raw_stream(stream)?;
        let mut h_arg = hidden as u32;
        let mut eps_arg = eps;
        let mut params: [*mut c_void; 5] = [
            &mut d_o as *mut _ as *mut c_void,
            &mut d_x as *mut _ as *mut c_void,
            &mut d_w as *mut _ as *mut c_void,
            &mut h_arg as *mut _ as *mut c_void,
            &mut eps_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.rmsnorm_f32, rows as u32, 1, 1, if rows == 1 { 1024 } else { 256 }, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(rmsnorm_f32)",
            )
        }
    }

    fn matmul(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        weight: DeviceBuf,
        weight_dtype: DType,
        m: usize,
        n: usize,
        k: usize,
        stream: Stream,
    ) -> Result<()> {
        if m != 1 || weight_dtype != DType::FP8E4M3 {
            return Err(SmallTideError::Unsupported(format!(
                "HipBackend::matmul currently implements m=1 FP8E4M3 (got m={m}, dtype={weight_dtype:?})"
            )));
        }
        let mut d_y = self.dev_ptr(out)?;
        let mut d_x = self.dev_ptr(x)?;
        let mut d_w = self.dev_ptr(weight)?;
        let mut d_s: *mut c_void = ptr::null_mut();
        let s = self.raw_stream(stream)?;
        let mut n_arg = n as u32;
        let mut k_arg = k as u32;
        let mut params: [*mut c_void; 6] = [
            &mut d_y as *mut _ as *mut c_void,
            &mut d_x as *mut _ as *mut c_void,
            &mut d_w as *mut _ as *mut c_void,
            &mut d_s as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
            &mut k_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.gemv_fp8_e4m3_f32, n_arg.div_ceil(4), 1, 1, 128, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(gemv_fp8_e4m3_f32)",
            )
        }
    }

    fn gemv_fp8(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        w_fp8: DeviceBuf,
        row_scales: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        let mut d_y = self.dev_ptr(out)?;
        let mut d_x = self.dev_ptr(x)?;
        let mut d_w = self.dev_ptr(w_fp8)?;
        let mut d_s = self.dev_ptr(row_scales)?;
        let s = self.raw_stream(stream)?;
        let mut n_arg = n_rows as u32;
        let mut k_arg = k_cols as u32;
        let mut params: [*mut c_void; 6] = [
            &mut d_y as *mut _ as *mut c_void,
            &mut d_x as *mut _ as *mut c_void,
            &mut d_w as *mut _ as *mut c_void,
            &mut d_s as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
            &mut k_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.gemv_fp8_e4m3_f32, n_arg.div_ceil(4), 1, 1, 128, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(gemv_fp8_e4m3_f32)",
            )
        }
    }

    fn gemv_f32(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        w_f32: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        let mut d_y = self.dev_ptr(out)?;
        let mut d_x = self.dev_ptr(x)?;
        let mut d_w = self.dev_ptr(w_f32)?;
        let s = self.raw_stream(stream)?;
        let mut n_arg = n_rows as u32;
        let mut k_arg = k_cols as u32;
        let mut params: [*mut c_void; 5] = [
            &mut d_y as *mut _ as *mut c_void,
            &mut d_x as *mut _ as *mut c_void,
            &mut d_w as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
            &mut k_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.gemv_f32, n_arg.div_ceil(4), 1, 1, 128, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(gemv_f32)",
            )
        }
    }

    fn moe_swiglu_indirect(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        expert_pool: DeviceBuf,
        slot_table: DeviceBuf,
        topk_ids: DeviceBuf,
        topk_weights: DeviceBuf,
        params: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        let mid_buf = self.alloc_device(params.top_k * params.intermediate_size * 4)?;
        let res = self.moe_swiglu_indirect_with_scratch(
            out, mid_buf, x, expert_pool, slot_table, topk_ids, topk_weights, params, stream,
        );
        let _ = self.sync_stream(stream);
        let _ = self.free_device(mid_buf);
        res
    }

    fn moe_swiglu_indirect_with_scratch(
        &self,
        out: DeviceBuf,
        mid_scratch: DeviceBuf,
        x: DeviceBuf,
        expert_pool: DeviceBuf,
        slot_table: DeviceBuf,
        topk_ids: DeviceBuf,
        topk_weights: DeviceBuf,
        params: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        if params.batch_size != 1 {
            return Err(SmallTideError::Unsupported(
                "batched MoE GEMM (prefill/dspark) lands in Phase 2b".into(),
            ));
        }
        let mut d_mid = self.dev_ptr(mid_scratch)?;
        let mut d_out = self.dev_ptr(out)?;
        let mut d_x = self.dev_ptr(x)?;
        let mut d_pool = self.dev_ptr(expert_pool)?;
        let mut d_slots = self.dev_ptr(slot_table)?;
        let mut d_ids = self.dev_ptr(topk_ids)?;
        let mut d_w = self.dev_ptr(topk_weights)?;
        let s = self.raw_stream(stream)?;

        let mut stride_arg = params.expert_stride_bytes as u64;
        let mut h_arg = params.hidden_size as u32;
        let mut ff_arg = params.intermediate_size as u32;
        let mut gcap_arg: f32 = 4.0;
        let mut ucap_arg: f32 = 25.0;
        let mut k_arg = params.top_k as u32;

        let mut p1: [*mut c_void; 10] = [
            &mut d_mid as *mut _ as *mut c_void,
            &mut d_x as *mut _ as *mut c_void,
            &mut d_pool as *mut _ as *mut c_void,
            &mut d_slots as *mut _ as *mut c_void,
            &mut d_ids as *mut _ as *mut c_void,
            &mut stride_arg as *mut _ as *mut c_void,
            &mut h_arg as *mut _ as *mut c_void,
            &mut ff_arg as *mut _ as *mut c_void,
            &mut gcap_arg as *mut _ as *mut c_void,
            &mut ucap_arg as *mut _ as *mut c_void,
        ];
        let mut p2: [*mut c_void; 10] = [
            &mut d_out as *mut _ as *mut c_void,
            &mut d_mid as *mut _ as *mut c_void,
            &mut d_pool as *mut _ as *mut c_void,
            &mut d_slots as *mut _ as *mut c_void,
            &mut d_ids as *mut _ as *mut c_void,
            &mut d_w as *mut _ as *mut c_void,
            &mut stride_arg as *mut _ as *mut c_void,
            &mut h_arg as *mut _ as *mut c_void,
            &mut ff_arg as *mut _ as *mut c_void,
            &mut k_arg as *mut _ as *mut c_void,
        ];

        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.moe_w13_swiglu_indirect, ff_arg.div_ceil(4), k_arg, 1, 128, 1, 1, 0, s, p1.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(moe_w13_swiglu_indirect)",
            )?;
            check_hip(
                self.launch_raw(
                    self.kernels.moe_w2_accum_indirect, h_arg.div_ceil(4), 1, 1, 128, 1, 1, 0, s, p2.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(moe_w2_accum_indirect)",
            )
        }
    }

    fn router_topk8(
        &self,
        topk_ids: DeviceBuf,
        topk_weights: DeviceBuf,
        x: DeviceBuf,
        gate_w: DeviceBuf,
        gate_b: Option<DeviceBuf>,
        hidden_size: usize,
        route_scale: f32,
        stream: Stream,
    ) -> Result<()> {
        let mut d_ids = self.dev_ptr(topk_ids)?;
        let mut d_w = self.dev_ptr(topk_weights)?;
        let mut d_x = self.dev_ptr(x)?;
        let mut d_gw = self.dev_ptr(gate_w)?;
        let mut d_gb = self.opt_dev_ptr(gate_b)?;
        let s = self.raw_stream(stream)?;
        let mut h_arg = hidden_size as u32;
        let mut rs_arg = route_scale;
        let mut params: [*mut c_void; 7] = [
            &mut d_ids as *mut _ as *mut c_void,
            &mut d_w as *mut _ as *mut c_void,
            &mut d_x as *mut _ as *mut c_void,
            &mut d_gw as *mut _ as *mut c_void,
            &mut d_gb as *mut _ as *mut c_void,
            &mut h_arg as *mut _ as *mut c_void,
            &mut rs_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.router_topk8_f32, 1, 1, 1, 128, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(router_topk8_f32)",
            )
        }
    }

    fn sconv_k4_decode(
        &self,
        out: DeviceBuf,
        state: DeviceBuf,
        x: DeviceBuf,
        weight: DeviceBuf,
        dyn_taps: Option<DeviceBuf>,
        dim: usize,
        head_dim: usize,
        stream: Stream,
    ) -> Result<()> {
        let mut d_o = self.dev_ptr(out)?;
        let mut d_st = self.dev_ptr(state)?;
        let mut d_x = self.dev_ptr(x)?;
        let mut d_w = self.dev_ptr(weight)?;
        let mut d_dyn = self.opt_dev_ptr(dyn_taps)?;
        let s = self.raw_stream(stream)?;
        let mut dim_arg = dim as u32;
        let mut hd_arg = head_dim as u32;
        let mut params: [*mut c_void; 7] = [
            &mut d_o as *mut _ as *mut c_void,
            &mut d_st as *mut _ as *mut c_void,
            &mut d_x as *mut _ as *mut c_void,
            &mut d_w as *mut _ as *mut c_void,
            &mut d_dyn as *mut _ as *mut c_void,
            &mut dim_arg as *mut _ as *mut c_void,
            &mut hd_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.sconv_k4_decode_f32, dim_arg.div_ceil(256), 1, 1, 256, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(sconv_k4_decode_f32)",
            )
        }
    }

    fn head_l2_clip(
        &self,
        x: DeviceBuf,
        scale: Option<DeviceBuf>,
        n_heads: usize,
        head_dim: usize,
        threshold: f32,
        stream: Stream,
    ) -> Result<()> {
        let mut d_x = self.dev_ptr(x)?;
        let mut d_sc = self.opt_dev_ptr(scale)?;
        let s = self.raw_stream(stream)?;
        let mut nh_arg = n_heads as u32;
        let mut hd_arg = head_dim as u32;
        let mut thr_arg = threshold;
        let mut params: [*mut c_void; 5] = [
            &mut d_x as *mut _ as *mut c_void,
            &mut d_sc as *mut _ as *mut c_void,
            &mut nh_arg as *mut _ as *mut c_void,
            &mut hd_arg as *mut _ as *mut c_void,
            &mut thr_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.head_l2_clip_f32, nh_arg, 1, 1, 128, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(head_l2_clip_f32)",
            )
        }
    }

    fn value_norm_no_gamma(
        &self,
        v: DeviceBuf,
        n_kv_heads: usize,
        head_dim: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        let mut d_v = self.dev_ptr(v)?;
        let s = self.raw_stream(stream)?;
        let mut nh_arg = n_kv_heads as u32;
        let mut hd_arg = head_dim as u32;
        let mut eps_arg = eps;
        let mut params: [*mut c_void; 4] = [
            &mut d_v as *mut _ as *mut c_void,
            &mut nh_arg as *mut _ as *mut c_void,
            &mut hd_arg as *mut _ as *mut c_void,
            &mut eps_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.value_norm_no_gamma_f32, nh_arg, 1, 1, 128, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(value_norm_no_gamma_f32)",
            )
        }
    }

    fn rel_table(
        &self,
        table: DeviceBuf,
        r: DeviceBuf,
        rel_proj: DeviceBuf,
        n_heads: usize,
        rel_extent: usize,
        stream: Stream,
    ) -> Result<()> {
        let mut d_t = self.dev_ptr(table)?;
        let mut d_r = self.dev_ptr(r)?;
        let mut d_p = self.dev_ptr(rel_proj)?;
        let s = self.raw_stream(stream)?;
        let mut nh_arg = n_heads as u32;
        let mut ext_arg = rel_extent as u32;
        let mut params: [*mut c_void; 5] = [
            &mut d_t as *mut _ as *mut c_void,
            &mut d_r as *mut _ as *mut c_void,
            &mut d_p as *mut _ as *mut c_void,
            &mut nh_arg as *mut _ as *mut c_void,
            &mut ext_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.rel_table_f32, ext_arg.div_ceil(128), nh_arg, 1, 128, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(rel_table_f32)",
            )
        }
    }

    fn kv_store_fp8_decode(
        &self,
        k_cache: DeviceBuf,
        k_scales: DeviceBuf,
        v_cache: DeviceBuf,
        v_scales: DeviceBuf,
        k_in: DeviceBuf,
        v_in: DeviceBuf,
        n_kv_heads: usize,
        max_seq: usize,
        head_dim: usize,
        slot_pos: usize,
        stream: Stream,
    ) -> Result<()> {
        let mut d_kc = self.dev_ptr(k_cache)?;
        let mut d_ks = self.dev_ptr(k_scales)?;
        let mut d_vc = self.dev_ptr(v_cache)?;
        let mut d_vs = self.dev_ptr(v_scales)?;
        let mut d_ki = self.dev_ptr(k_in)?;
        let mut d_vi = self.dev_ptr(v_in)?;
        let s = self.raw_stream(stream)?;
        let mut nkv_arg = n_kv_heads as u32;
        let mut max_arg = max_seq as u32;
        let mut hd_arg = head_dim as u32;
        let mut slot_arg = slot_pos as u32;
        let mut params: [*mut c_void; 10] = [
            &mut d_kc as *mut _ as *mut c_void,
            &mut d_ks as *mut _ as *mut c_void,
            &mut d_vc as *mut _ as *mut c_void,
            &mut d_vs as *mut _ as *mut c_void,
            &mut d_ki as *mut _ as *mut c_void,
            &mut d_vi as *mut _ as *mut c_void,
            &mut nkv_arg as *mut _ as *mut c_void,
            &mut max_arg as *mut _ as *mut c_void,
            &mut hd_arg as *mut _ as *mut c_void,
            &mut slot_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.kv_store_fp8_decode, nkv_arg, 1, 1, hd_arg, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(kv_store_fp8_decode)",
            )
        }
    }

    fn flash_decode_fp8(
        &self,
        out: DeviceBuf,
        partial_out: DeviceBuf,
        partial_m: DeviceBuf,
        partial_l: DeviceBuf,
        q: DeviceBuf,
        k_cache: DeviceBuf,
        k_scales: DeviceBuf,
        v_cache: DeviceBuf,
        v_scales: DeviceBuf,
        rel_table: Option<DeviceBuf>,
        sink_logit: Option<DeviceBuf>,
        params: FlashDecodeParams,
        stream: Stream,
    ) -> Result<()> {
        let mut d_out = self.dev_ptr(out)?;
        let mut d_po = self.dev_ptr(partial_out)?;
        let mut d_pm = self.dev_ptr(partial_m)?;
        let mut d_pl = self.dev_ptr(partial_l)?;
        let mut d_q = self.dev_ptr(q)?;
        let mut d_kc = self.dev_ptr(k_cache)?;
        let mut d_ks = self.dev_ptr(k_scales)?;
        let mut d_vc = self.dev_ptr(v_cache)?;
        let mut d_vs = self.dev_ptr(v_scales)?;
        let mut d_rel = self.opt_dev_ptr(rel_table)?;
        let mut d_sink = self.opt_dev_ptr(sink_logit)?;
        let s = self.raw_stream(stream)?;

        let mut nq_arg = params.n_q_heads as u32;
        let mut nkv_arg = params.n_kv_heads as u32;
        let mut max_arg = params.max_seq as u32;
        let mut qpos_arg = params.q_pos as u32;
        let mut rext_arg = params.rel_extent as u32;
        let mut loc_arg: u32 = if params.is_local { 1 } else { 0 };
        let mut splits_arg = params.num_splits as u32;
        let mut inv_sqrt_d = params.inv_sqrt_d;
        let mut window_arg = params.window as u32;
        let mut d_pt = self.opt_dev_ptr(params.page_table)?;
        let mut vq4_arg: u32 = params.v_q4 as u32;

        let mut p1: [*mut c_void; 20] = [
            &mut d_po as *mut _ as *mut c_void,
            &mut d_pm as *mut _ as *mut c_void,
            &mut d_pl as *mut _ as *mut c_void,
            &mut d_q as *mut _ as *mut c_void,
            &mut d_kc as *mut _ as *mut c_void,
            &mut d_ks as *mut _ as *mut c_void,
            &mut d_vc as *mut _ as *mut c_void,
            &mut d_vs as *mut _ as *mut c_void,
            &mut d_rel as *mut _ as *mut c_void,
            &mut nq_arg as *mut _ as *mut c_void,
            &mut nkv_arg as *mut _ as *mut c_void,
            &mut max_arg as *mut _ as *mut c_void,
            &mut qpos_arg as *mut _ as *mut c_void,
            &mut rext_arg as *mut _ as *mut c_void,
            &mut loc_arg as *mut _ as *mut c_void,
            &mut splits_arg as *mut _ as *mut c_void,
            &mut inv_sqrt_d as *mut _ as *mut c_void,
            &mut window_arg as *mut _ as *mut c_void,
            &mut d_pt as *mut _ as *mut c_void,
            &mut vq4_arg as *mut _ as *mut c_void,
        ];
        let mut p2: [*mut c_void; 7] = [
            &mut d_out as *mut _ as *mut c_void,
            &mut d_po as *mut _ as *mut c_void,
            &mut d_pm as *mut _ as *mut c_void,
            &mut d_pl as *mut _ as *mut c_void,
            &mut d_sink as *mut _ as *mut c_void,
            &mut nq_arg as *mut _ as *mut c_void,
            &mut splits_arg as *mut _ as *mut c_void,
        ];

        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.flash_decode_fp8_split, nkv_arg, splits_arg, 1, 128, 1, 1, 0, s, p1.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(flash_decode_fp8_split)",
            )?;
            check_hip(
                self.launch_raw(
                    self.kernels.flash_decode_fp8_reduce, nq_arg, 1, 1, 32, 1, 1, 0, s, p2.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(flash_decode_fp8_reduce)",
            )
        }
    }

    fn gate_attn_sigmoid_mul(
        &self,
        out: DeviceBuf,
        attn: DeviceBuf,
        gate: DeviceBuf,
        n: usize,
        stream: Stream,
    ) -> Result<()> {
        let mut d_o = self.dev_ptr(out)?;
        let mut d_a = self.dev_ptr(attn)?;
        let mut d_g = self.dev_ptr(gate)?;
        let s = self.raw_stream(stream)?;
        let mut n_arg = n as u32;
        let mut params: [*mut c_void; 4] = [
            &mut d_o as *mut _ as *mut c_void,
            &mut d_a as *mut _ as *mut c_void,
            &mut d_g as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.gate_attn_sigmoid_mul_f32, n_arg.div_ceil(256), 1, 1, 256, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(gate_attn_sigmoid_mul_f32)",
            )
        }
    }

    fn attn_res_mix(
        &self,
        out: DeviceBuf,
        blocks: Option<DeviceBuf>,
        cur: DeviceBuf,
        queries: DeviceBuf,
        num_blocks: usize,
        num_queries: usize,
        hidden: usize,
        eps: f32,
        normalize_values: bool,
        stream: Stream,
    ) -> Result<()> {
        let mut d_o = self.dev_ptr(out)?;
        let mut d_b = self.opt_dev_ptr(blocks)?;
        let mut d_c = self.dev_ptr(cur)?;
        let mut d_q = self.dev_ptr(queries)?;
        let s = self.raw_stream(stream)?;
        let mut nb_arg = num_blocks as u32;
        let mut nq_arg = num_queries as u32;
        let mut h_arg = hidden as u32;
        let mut eps_arg = eps;
        let mut nv_arg: u32 = if normalize_values { 1 } else { 0 };
        let mut params: [*mut c_void; 9] = [
            &mut d_o as *mut _ as *mut c_void,
            &mut d_b as *mut _ as *mut c_void,
            &mut d_c as *mut _ as *mut c_void,
            &mut d_q as *mut _ as *mut c_void,
            &mut nb_arg as *mut _ as *mut c_void,
            &mut nq_arg as *mut _ as *mut c_void,
            &mut h_arg as *mut _ as *mut c_void,
            &mut eps_arg as *mut _ as *mut c_void,
            &mut nv_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.attn_res_mix_f32, nq_arg, 1, 1, 256, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(attn_res_mix_f32)",
            )
        }
    }

    fn loop_control_prep(
        &self,
        out: DeviceBuf,
        cur: DeviceBuf,
        msg: DeviceBuf,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        let mut d_o = self.dev_ptr(out)?;
        let mut d_c = self.dev_ptr(cur)?;
        let mut d_m = self.dev_ptr(msg)?;
        let s = self.raw_stream(stream)?;
        let mut h_arg = hidden as u32;
        let mut eps_arg = eps;
        let mut params: [*mut c_void; 5] = [
            &mut d_o as *mut _ as *mut c_void,
            &mut d_c as *mut _ as *mut c_void,
            &mut d_m as *mut _ as *mut c_void,
            &mut h_arg as *mut _ as *mut c_void,
            &mut eps_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.loop_control_prep_f32, 2, 1, 1, 256, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(loop_control_prep_f32)",
            )
        }
    }

    fn loop_control_apply(
        &self,
        out: DeviceBuf,
        cur: DeviceBuf,
        msg: DeviceBuf,
        gain_raw: DeviceBuf,
        forget_raw: DeviceBuf,
        n: usize,
        stream: Stream,
    ) -> Result<()> {
        let mut d_o = self.dev_ptr(out)?;
        let mut d_c = self.dev_ptr(cur)?;
        let mut d_m = self.dev_ptr(msg)?;
        let mut d_g = self.dev_ptr(gain_raw)?;
        let mut d_f = self.dev_ptr(forget_raw)?;
        let s = self.raw_stream(stream)?;
        let mut n_arg = n as u32;
        let mut params: [*mut c_void; 6] = [
            &mut d_o as *mut _ as *mut c_void,
            &mut d_c as *mut _ as *mut c_void,
            &mut d_m as *mut _ as *mut c_void,
            &mut d_g as *mut _ as *mut c_void,
            &mut d_f as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.loop_control_apply_f32, n_arg.div_ceil(256), 1, 1, 256, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(loop_control_apply_f32)",
            )
        }
    }

    fn vec_add(
        &self,
        out: DeviceBuf,
        a: DeviceBuf,
        b: DeviceBuf,
        n: usize,
        stream: Stream,
    ) -> Result<()> {
        let mut d_o = self.dev_ptr(out)?;
        let mut d_a = self.dev_ptr(a)?;
        let mut d_b = self.dev_ptr(b)?;
        let s = self.raw_stream(stream)?;
        let mut n_arg = n as u32;
        let mut params: [*mut c_void; 4] = [
            &mut d_o as *mut _ as *mut c_void,
            &mut d_a as *mut _ as *mut c_void,
            &mut d_b as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.vec_add_f32, n_arg.div_ceil(256), 1, 1, 256, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(vec_add_f32)",
            )
        }
    }

    fn vec_scale(&self, x: DeviceBuf, alpha: f32, n: usize, stream: Stream) -> Result<()> {
        let mut d_x = self.dev_ptr(x)?;
        let s = self.raw_stream(stream)?;
        let mut a_arg = alpha;
        let mut n_arg = n as u32;
        let mut params: [*mut c_void; 3] = [
            &mut d_x as *mut _ as *mut c_void,
            &mut a_arg as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.vec_scale_f32, n_arg.div_ceil(256), 1, 1, 256, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(vec_scale_f32)",
            )
        }
    }

    fn vec_copy(&self, dst: DeviceBuf, src: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let mut d_dst = self.dev_ptr(dst)?;
        let mut d_src = self.dev_ptr(src)?;
        let s = self.raw_stream(stream)?;
        let mut n_arg = n as u32;
        let mut params: [*mut c_void; 3] = [
            &mut d_dst as *mut _ as *mut c_void,
            &mut d_src as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.vec_copy_f32, n_arg.div_ceil(256), 1, 1, 256, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(vec_copy_f32)",
            )
        }
    }

    fn zero_f32(&self, dst: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let mut d_dst = self.dev_ptr(dst)?;
        let s = self.raw_stream(stream)?;
        let mut n_arg = n as u32;
        let mut params: [*mut c_void; 2] = [
            &mut d_dst as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.zero_f32, n_arg.div_ceil(256), 1, 1, 256, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(zero_f32)",
            )
        }
    }

    fn final_logit_softcap(
        &self,
        logits: DeviceBuf,
        vocab_size: usize,
        cap: f32,
        stream: Stream,
    ) -> Result<()> {
        let mut d_l = self.dev_ptr(logits)?;
        let s = self.raw_stream(stream)?;
        let mut v_arg = vocab_size as u32;
        let mut c_arg = cap;
        let mut params: [*mut c_void; 3] = [
            &mut d_l as *mut _ as *mut c_void,
            &mut v_arg as *mut _ as *mut c_void,
            &mut c_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.final_logit_softcap_f32, v_arg.div_ceil(256), 1, 1, 256, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(final_logit_softcap_f32)",
            )
        }
    }

    fn argmax_partial_f32(
        &self,
        out_vals: DeviceBuf,
        out_idx: DeviceBuf,
        x: DeviceBuf,
        n: usize,
        stream: Stream,
    ) -> Result<()> {
        let mut d_v = self.dev_ptr(out_vals)?;
        let mut d_i = self.dev_ptr(out_idx)?;
        let mut d_x = self.dev_ptr(x)?;
        let s = self.raw_stream(stream)?;
        let mut n_arg = n as u32;
        let mut params: [*mut c_void; 4] = [
            &mut d_v as *mut _ as *mut c_void,
            &mut d_i as *mut _ as *mut c_void,
            &mut d_x as *mut _ as *mut c_void,
            &mut n_arg as *mut _ as *mut c_void,
        ];
        unsafe {
            check_hip(
                self.launch_raw(
                    self.kernels.argmax_partial_f32, 64, 1, 1, 256, 1, 1, 0, s, params.as_mut_ptr(), ptr::null_mut(),
                ),
                "launch(argmax_partial_f32)",
            )
        }
    }
    fn gemm_fp8_rows(&self, y: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf,
        rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d) = (self.dev_ptr(y)?, self.dev_ptr(x)?, self.dev_ptr(w_fp8)?, self.dev_ptr(row_scales)?);
        let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
        let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut d), p(&mut m), p(&mut n), p(&mut k)];
        if k_cols % 32 == 0 && std::env::var_os("SMALLTIDE_GEMM_SCALAR").is_none() {
            // Both WMMA kernels compute every output element identically, so a row's result does
            // not depend on how many rows share the call (prefill segmentation invariance).
            if rows <= 16 {
                return self.launch(self.kernels.gemm_fp8_rows_wmma_small, (n.div_ceil(256), 1, 1), 256, &mut args, stream, "launch(gemm_fp8_rows_wmma_small)");
            }
            if std::env::var_os("SMALLTIDE_GEMM_NO_X16").is_none() {
                // The activations to f16 once, then the GEMM reads them as WMMA fragments.
                let need = rows * k_cols * 2;
                let x16 = {
                    let mut g = self.gemm_x16.lock().unwrap();
                    if g.map_or(true, |buf| buf.size_bytes < need) {
                        if let Some(old) = g.take() {
                            self.sync_stream(stream)?;
                            self.free_device(old)?;
                        }
                        *g = Some(self.alloc_device(need)?);
                    }
                    g.unwrap()
                };
                self.f32_to_f16(x16, x, rows * k_cols, stream)?;
                let mut xh = self.dev_ptr(x16)?;
                let mut args16 = [p(&mut a), p(&mut xh), p(&mut c), p(&mut d), p(&mut m), p(&mut n), p(&mut k)];
                if rows <= 32 {
                    return self.launch(self.kernels.gemm_fp8_rows_wmma_x16_m32, (n.div_ceil(32), 1, 1), 64, &mut args16, stream, "launch(gemm_fp8_rows_wmma_x16_m32)");
                }
                if rows <= 64 || n_rows <= 512 {
                    return self.launch(self.kernels.gemm_fp8_rows_wmma_x16_m64, (n.div_ceil(32), m.div_ceil(64), 1), 64, &mut args16, stream, "launch(gemm_fp8_rows_wmma_x16_m64)");
                }
                return self.launch(self.kernels.gemm_fp8_rows_wmma_x16, (n.div_ceil(64), m.div_ceil(64), 1), 64, &mut args16, stream, "launch(gemm_fp8_rows_wmma_x16)");
            }
            return self.launch(self.kernels.gemm_fp8_rows_wmma, (n.div_ceil(64), m.div_ceil(128), 1), 256, &mut args, stream, "launch(gemm_fp8_rows_wmma)");
        }
        self.launch(self.kernels.gemm_fp8_e4m3_batched_f32, (n.div_ceil(4), m.div_ceil(8), 1), 128, &mut args, stream, "launch(gemm_fp8_rows)")
    }

    fn gemm_fp8_rows_decode(&self, y: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf,
        rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        if rows > 8 || k_cols % 16 != 0 {
            return self.gemm_fp8_rows(y, x, w_fp8, row_scales, rows, n_rows, k_cols, stream);
        }
        if (rows >= 2
            || (rows == 1
                && env_cached("SMALLTIDE_NC_WMMA1").map_or(false, |v| v.trim() != "0")))
            && n_rows % 16 == 0
            && k_cols % 32 == 0
            && std::env::var_os("SMALLTIDE_NO_WMMA_DECODE").is_none()
        {
            // 2 warps/block (32 output rows/block -> 64 blocks on 64 CUs for n=2048!) beats 256-row
            // `gemm_fp8_rows_wmma_small` (only 8 blocks for n=2048) and enables WMMA at rows=2..3 (MTP K=1/2).
            let seg = [GemvSegment {
                w: w_fp8,
                row_scales: Some(row_scales),
                x,
                y,
                n_rows,
                k_cols,
                is_bf16: false,
            }];
            return self.gemv_multi_impl(&seg, Some(rows as u32), stream);
        }
        let (mut a, mut b, mut c, mut d) = (self.dev_ptr(y)?, self.dev_ptr(x)?, self.dev_ptr(w_fp8)?, self.dev_ptr(row_scales)?);
        let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
        let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut d), p(&mut m), p(&mut n), p(&mut k)];
        if rows >= 4 && k_cols % 32 == 0 && std::env::var_os("SMALLTIDE_NO_WMMA_DECODE").is_none() {
            return self.launch(self.kernels.gemm_fp8_rows_wmma_small, (n.div_ceil(256), 1, 1), 256, &mut args, stream, "launch(gemm_fp8_rows_wmma_small)");
        }
        // (The LDS-staged smalltide_gemv_fp8_rows2 measured slower for 1..8 rows.)
        self.launch(self.kernels.gemv_fp8_rows, (n.div_ceil(4), 1, 1), 128, &mut args, stream, "launch(gemv_fp8_rows)")
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_fp8_rows_decode_relu2(
        &self,
        y: DeviceBuf,
        x: DeviceBuf,
        w_fp8: DeviceBuf,
        row_scales: DeviceBuf,
        rows: usize,
        n_rows: usize,
        k_cols: usize,
        clamp_scale: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || n_rows == 0 {
            return Ok(());
        }
        if (1..=8).contains(&rows)
            && n_rows % 16 == 0
            && k_cols % 32 == 0
            && env_cached("SMALLTIDE_NO_WMMA_DECODE").is_none()
        {
            let (mut py, mut px, mut pw, mut psc) = (
                self.dev_ptr(y)?,
                self.dev_ptr(x)?,
                self.dev_ptr(w_fp8)?,
                self.dev_ptr(row_scales)?,
            );
            let mut pnz: *mut c_void = ptr::null_mut();
            let mut pnext: *mut c_void = ptr::null_mut();
            let mut pzy: *mut c_void = ptr::null_mut();
            let (mut zelems, mut m, mut n, mut k, mut cs, mut eps) = (
                0u32,
                rows as u32,
                n_rows as u32,
                k_cols as u32,
                clamp_scale,
                0.0f32,
            );
            let kw = 8u32.min((k / 32).max(1));
            let mut args = [
                p(&mut py), p(&mut px), p(&mut pw), p(&mut psc),
                p(&mut pnz), p(&mut pnext), p(&mut pzy), p(&mut zelems),
                p(&mut m), p(&mut n), p(&mut k), p(&mut cs), p(&mut eps),
            ];
            return self.launch(
                self.kernels.nemochonk_fp8_w1_relu2_idx,
                (n.div_ceil(16), 1, 1),
                kw * 32,
                &mut args,
                stream,
                "launch(nemochonk_fp8_w1_relu2_idx)",
            );
        }
        self.gemm_fp8_rows_decode(y, x, w_fp8, row_scales, rows, n_rows, k_cols, stream)?;
        self.nemochonk_clamped_relu2(y, y, rows * n_rows, clamp_scale, stream)
    }

    fn supports_fp8_sparse_w2(&self) -> bool {
        env_cached("SMALLTIDE_SPARSE_W2").map_or(true, |v| v.trim() != "0")
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_fp8_rows_decode_relu2_idx(
        &self,
        y: DeviceBuf,
        x: DeviceBuf,
        w_fp8: DeviceBuf,
        row_scales: DeviceBuf,
        nz_meta: DeviceBuf,
        next_nz_meta: Option<DeviceBuf>,
        zero_y: Option<DeviceBuf>,
        zero_n: usize,
        rows: usize,
        n_rows: usize,
        k_cols: usize,
        clamp_scale: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || n_rows == 0 {
            return Ok(());
        }
        if (1..=8).contains(&rows) && n_rows % 16 == 0 && k_cols % 32 == 0 {
            let (mut py, mut px, mut pw, mut psc, mut pnz, mut pnext, mut pzy) = (
                self.dev_ptr(y)?,
                self.dev_ptr(x)?,
                self.dev_ptr(w_fp8)?,
                self.dev_ptr(row_scales)?,
                self.dev_ptr(nz_meta)?,
                self.opt_dev_ptr(next_nz_meta)?,
                self.opt_dev_ptr(zero_y)?,
            );
            let (mut zelems, mut m, mut n, mut k, mut cs, mut eps) = (
                (rows * zero_n) as u32,
                rows as u32,
                n_rows as u32,
                k_cols as u32,
                clamp_scale,
                sparse_w2_eps(),
            );
            let kw = 8u32.min((k / 32).max(1));
            let mut args = [
                p(&mut py), p(&mut px), p(&mut pw), p(&mut psc),
                p(&mut pnz), p(&mut pnext), p(&mut pzy), p(&mut zelems),
                p(&mut m), p(&mut n), p(&mut k), p(&mut cs), p(&mut eps),
            ];
            return self.launch(
                self.kernels.nemochonk_fp8_w1_relu2_idx,
                (n.div_ceil(16), 1, 1),
                kw * 32,
                &mut args,
                stream,
                "launch(nemochonk_fp8_w1_relu2_idx)",
            );
        }
        self.gemm_fp8_rows_decode_relu2(y, x, w_fp8, row_scales, rows, n_rows, k_cols, clamp_scale, stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_fp8_w2_sparse(
        &self,
        y: DeviceBuf,
        x: DeviceBuf,
        w_fp8_nm: DeviceBuf,
        row_scales: DeviceBuf,
        nz_meta: DeviceBuf,
        rows: usize,
        n_rows: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || n_rows == 0 {
            return Ok(());
        }
        if rows > 8 || n_rows % 4 != 0 {
            return self.gemm_fp8_nt_rows(y, x, w_fp8_nm, row_scales, rows, n_rows, k_cols, stream);
        }
        let (mut py, mut px, mut pw, mut psc, mut pnz) = (
            self.dev_ptr(y)?,
            self.dev_ptr(x)?,
            self.dev_ptr(w_fp8_nm)?,
            self.dev_ptr(row_scales)?,
            self.dev_ptr(nz_meta)?,
        );
        let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
        let mut args = [
            p(&mut py), p(&mut px), p(&mut pw), p(&mut psc), p(&mut pnz),
            p(&mut m), p(&mut n), p(&mut k),
        ];
        let wide8 = rows <= 4 && n_rows % 8 == 0;
        let tile_n = if wide8 { 256u32 } else { 128u32 };
        let n_tiles = n.div_ceil(tile_n);
        let split_k = 64u32.div_ceil(n_tiles.max(1)).clamp(1, 8);
        let (kfn, kname) = if rows == 1 && wide8 {
            (self.kernels.nemochonk_fp8_w2_sparse_r1, "launch(nemochonk_fp8_w2_sparse_r1)")
        } else if rows <= 4 && wide8 {
            (self.kernels.nemochonk_fp8_w2_sparse_r4, "launch(nemochonk_fp8_w2_sparse_r4)")
        } else {
            (self.kernels.nemochonk_fp8_w2_sparse_r8, "launch(nemochonk_fp8_w2_sparse_r8)")
        };
        self.launch(kfn, (n_tiles, split_k, 1), 256, &mut args, stream, kname)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_fp8_nt_rows(
        &self,
        y: DeviceBuf,
        x: DeviceBuf,
        w_fp8_nm: DeviceBuf,
        row_scales: DeviceBuf,
        rows: usize,
        n_rows: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || n_rows == 0 {
            return Ok(());
        }
        if k_cols % 32 != 0 || n_rows % 16 != 0 {
            return Err(SmallTideError::Unsupported(format!(
                "gemm_fp8_nt_rows requires k_cols%32==0, n_rows%16==0 (got {rows}x{n_rows}x{k_cols})"
            )));
        }
        let need = rows * k_cols * 2;
        let x16 = {
            let mut g = self.gemm_x16.lock().unwrap();
            if g.map_or(true, |buf| buf.size_bytes < need) {
                if let Some(old) = g.take() {
                    self.sync_stream(stream)?;
                    self.free_device(old)?;
                }
                *g = Some(self.alloc_device(need.max(1 << 20))?);
            }
            g.unwrap()
        };
        self.f32_to_f16(x16, x, rows * k_cols, stream)?;
        let (mut py, mut px16, mut pw, mut psc) = (
            self.dev_ptr(y)?,
            self.dev_ptr(x16)?,
            self.dev_ptr(w_fp8_nm)?,
            self.dev_ptr(row_scales)?,
        );
        let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
        let mut args = [
            p(&mut py), p(&mut px16), p(&mut pw), p(&mut psc),
            p(&mut m), p(&mut n), p(&mut k),
        ];
        self.launch(
            self.kernels.nemochonk_fp8_nt_rows_wmma,
            (n.div_ceil(64), m.div_ceil(64), 1),
            128,
            &mut args,
            stream,
            "launch(nemochonk_fp8_nt_rows_wmma)",
        )
    }

    fn gemv_bf16(&self, out: DeviceBuf, x: DeviceBuf, w_bf16: DeviceBuf,
        n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(w_bf16)?);
        let (mut n, mut k) = (n_rows as u32, k_cols as u32);
        let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut n), p(&mut k)];
        self.launch(self.kernels.gemv_bf16_f32, (n.div_ceil(4), 1, 1), 128, &mut args, stream, "launch(gemv_bf16_f32)")
    }

    fn gemm_bf16_rows(&self, y: DeviceBuf, x: DeviceBuf, w_bf16: DeviceBuf,
        rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut a, mut b, mut c) = (self.dev_ptr(y)?, self.dev_ptr(x)?, self.dev_ptr(w_bf16)?);
        let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
        let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut m), p(&mut n), p(&mut k)];
        let wmma_ok = k_cols % 32 == 0 && std::env::var_os("SMALLTIDE_GEMM_SCALAR").is_none();
        if wmma_ok && rows >= 4 {
            if rows <= 16 {
                return self.launch(self.kernels.gemm_bf16_rows_wmma_small, (n.div_ceil(256), 1, 1), 256, &mut args, stream, "launch(gemm_bf16_rows_wmma_small)");
            }
            if rows <= 32 {
                return self.launch(self.kernels.gemm_bf16_rows_wmma_m32, (n.div_ceil(32), 1, 1), 64, &mut args, stream, "launch(gemm_bf16_rows_wmma_m32)");
            }
            if rows <= 64 {
                return self.launch(self.kernels.gemm_bf16_rows_wmma_m64, (n.div_ceil(32), 1, 1), 64, &mut args, stream, "launch(gemm_bf16_rows_wmma_m64)");
            }
            return self.launch(self.kernels.vit_gemm_bf16, (n.div_ceil(64), m.div_ceil(128), 1), 256, &mut args, stream, "launch(vit_gemm_bf16)");
        }
        let mut off = 0usize;
        while off < rows {
            let take = (rows - off).min(8);
            let ys = y.slice(off * n_rows * 4, take * n_rows * 4);
            let xs = x.slice(off * k_cols * 4, take * k_cols * 4);
            let (mut a, mut b, mut c) = (self.dev_ptr(ys)?, self.dev_ptr(xs)?, self.dev_ptr(w_bf16)?);
            let (mut m, mut n, mut k) = (take as u32, n_rows as u32, k_cols as u32);
            let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut m), p(&mut n), p(&mut k)];
            self.launch(self.kernels.gemv_bf16_rows, (n.div_ceil(4), 1, 1), 128, &mut args, stream, "launch(gemv_bf16_rows)")?;
            off += take;
        }
        Ok(())
    }

    fn gemm_f32_rows(&self, y: DeviceBuf, x: DeviceBuf, w: DeviceBuf, rows: usize, n_rows: usize,
        k_cols: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c) = (self.dev_ptr(y)?, self.dev_ptr(x)?, self.dev_ptr(w)?);
        let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
        let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut m), p(&mut n), p(&mut k)];
        // Meilenstein 4 / A2: register-tiled variant (8 activation rows x 32 cols per
        // block) when loaded and not opted out; per-element K order is identical to the
        // scalar kernel, so results are bit-identical. SMALLTIDE_NO_F32_TILED=1 forces
        // the scalar kernel for A/B.
        if n_rows >= 32 && std::env::var_os("SMALLTIDE_NO_F32_TILED").is_none() {
            if let Some(kfn) = self.kernels.gemm_f32_rows_tiled {
                return self.launch(kfn, (n.div_ceil(32), m.div_ceil(8), 1), 128, &mut args, stream, "launch(gemm_f32_rows_tiled)");
            }
        }
        self.launch(self.kernels.gemm_f32_rows, (n.div_ceil(4), m.div_ceil(8), 1), 128, &mut args, stream, "launch(gemm_f32_rows)")
    }

    fn attn_res_mix_rows(&self, out: DeviceBuf, blocks: Option<DeviceBuf>, cur: DeviceBuf,
        queries: DeviceBuf, num_blocks: usize, num_queries: usize, hidden: usize, eps: f32,
        rows: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d) = (self.dev_ptr(out)?, self.opt_dev_ptr(blocks)?, self.dev_ptr(cur)?, self.dev_ptr(queries)?);
        let (mut nb, mut nq, mut h, mut e, mut nv, mut m) = (num_blocks as u32, num_queries as u32, hidden as u32, eps, 1u32, rows as u32);
        let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut d), p(&mut nb), p(&mut nq), p(&mut h), p(&mut e), p(&mut nv), p(&mut m)];
        let threads = if m == 1 { 1024 } else { 256 };
        self.launch(self.kernels.attn_res_mix_rows_f32, (nq, m, 1), threads, &mut args, stream, "launch(attn_res_mix_rows)")
    }

    fn head_l2_clip_rows(&self, x: DeviceBuf, scale: Option<DeviceBuf>, total_heads: usize,
        head_dim: usize, heads_per_row: usize, threshold: f32, tau: Option<(usize, f32, f32)>,
        stream: Stream) -> Result<()> {
        let (mut a, mut b) = (self.dev_ptr(x)?, self.opt_dev_ptr(scale)?);
        let (pos0, alpha, floor) = tau.unwrap_or((0, 0.0, 1.0));
        let (mut th, mut hd, mut hpr, mut thr, mut p0, mut al, mut fl) =
            (total_heads as u32, head_dim as u32, heads_per_row as u32, threshold, pos0 as u32, alpha, floor);
        let mut args = [p(&mut a), p(&mut b), p(&mut th), p(&mut hd), p(&mut hpr), p(&mut thr), p(&mut p0), p(&mut al), p(&mut fl)];
        self.launch(self.kernels.head_l2_clip_rows_f32, (th, 1, 1), 128, &mut args, stream, "launch(head_l2_clip_rows)")
    }

    fn sconv_k4_rows(&self, out: DeviceBuf, state: DeviceBuf, x: DeviceBuf, weight: DeviceBuf,
        dyn_taps: Option<DeviceBuf>, dim: usize, head_dim: usize, rows: usize, dyn_stride: usize,
        stream: Stream) -> Result<()> {
        self.sconv_k4_rows_hist(out, state, x, weight, dyn_taps, dim, head_dim, rows, dyn_stride, None, stream)
    }

    fn sconv_rewind(&self, entries: DeviceBuf, n: usize, max_dim: usize, keep: usize, stream: Stream) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let (mut a, mut k) = (self.dev_ptr(entries)?, keep as u32);
        let mut args = [p(&mut a), p(&mut k)];
        self.launch(self.kernels.sconv_rewind, (n as u32, (max_dim as u32).div_ceil(256), 1), 256, &mut args, stream, "launch(sconv_rewind)")
    }

    fn moe_rows_grouped(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, xscratch: DeviceBuf, route: DeviceBuf,
        slot_table: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, rows: usize, mp: MoeDispatchParams,
        stream: Stream) -> Result<()> {
        if rows == 0 || rows > 64 {
            return Err(SmallTideError::Backend { backend: "hip", message: format!("moe_rows_grouped: {rows} rows") });
        }
        // 1. plan on the GPU (up to 64 rows -> <= 160 work items = 2560 B; pairs start at 4096 B)
        let (mut w, mut pr, mut rt, mut stb, mut nr) = (self.dev_ptr(desc)?, self.dev_ptr(desc.slice(4096, desc.size_bytes - 4096))?,
            self.dev_ptr(route)?, self.dev_ptr(slot_table)?, rows as u32);
        // 2. x -> f16 in the same launch
        let n = (rows * mp.hidden_size) as u32;
        let (mut xo, mut xi, mut nn) = (self.dev_ptr(xscratch)?, self.dev_ptr(x)?, n);
        let mut args = [p(&mut w), p(&mut pr), p(&mut rt), p(&mut stb), p(&mut nr), p(&mut xo), p(&mut xi), p(&mut nn)];
        self.launch(self.kernels.moe_group_rows3, (1, 1, 1), 256, &mut args, stream, "launch(moe_group_rows3)")?;
        // 3. WMMA grouped w13 / w2 over up to n_work items (unused ones exit immediately)
        let n_work = if rows <= 16 { (rows * 8) as u32 } else { 160u32 };
        let (mut a, mut x16, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(xscratch)?, self.dev_ptr(pool)?, w, pr);
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 4.0f32, 25.0f32);
        let mut args = [p(&mut a), p(&mut x16), p(&mut c), p(&mut d), p(&mut e), p(&mut st), p(&mut h), p(&mut i), p(&mut gc), p(&mut uc)];
        self.launch(self.kernels.moe_w13_grouped_wmma2, (n_work, (2 * i).div_ceil(128), 1), 256, &mut args, stream, "launch(moe_w13_grouped_wmma2)")?;
        let (mut a2, mut bm, mut c2, mut d2, mut e2) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?, self.dev_ptr(pool)?, w, pr);
        let mut f2: *mut c_void = ptr::null_mut();
        let mut args = [p(&mut a2), p(&mut bm), p(&mut c2), p(&mut d2), p(&mut e2), p(&mut f2), p(&mut st), p(&mut h), p(&mut i)];
        self.launch(self.kernels.moe_w2_grouped_wmma2, (n_work, h.div_ceil(128), 1), 256, &mut args, stream, "launch(moe_w2_grouped_wmma2)")
    }

    fn inkling2_router_doorbell_and_moe_pass1(
        &self,
        route: DeviceBuf,
        logits: DeviceBuf,
        bias: Option<DeviceBuf>,
        route_scale: f32,
        row_stride_words: usize,
        mid: DeviceBuf,
        tmp: DeviceBuf,
        x: DeviceBuf,
        xscratch: DeviceBuf,
        slot_table: DeviceBuf,
        pool: DeviceBuf,
        desc: DeviceBuf,
        rows: usize,
        mp: MoeDispatchParams,
        doorbell: DeviceBuf,
        d_mc_vram: DeviceBuf,
        d_seq_vram: DeviceBuf,
        logical_layer: usize,
        phys_layer: usize,
        stream: Stream,
    ) -> Result<()> {
        let (mut w, mut pr, mut rt, mut lg, mut bi) = (
            self.dev_ptr(desc)?,
            self.dev_ptr(desc.slice(4096, desc.size_bytes - 4096))?,
            self.dev_ptr(route)?,
            self.dev_ptr(logits)?,
            self.opt_dev_ptr(bias)?,
        );
        let (mut rs, mut rsw, mut stb, mut nr) = (route_scale, row_stride_words as u32, self.dev_ptr(slot_table)?, rows as u32);
        let (mut xo, mut xi, mut hh) = (self.dev_ptr(xscratch)?, self.dev_ptr(x)?, mp.hidden_size as u32);
        let (mut db, mut dmc, mut dsq, mut ll, mut pl) = (
            self.dev_ptr(doorbell)?,
            self.dev_ptr(d_mc_vram)?,
            self.dev_ptr(d_seq_vram)?,
            logical_layer as u32,
            phys_layer as u32,
        );
        let mut gargs = [
            p(&mut w), p(&mut pr), p(&mut rt), p(&mut lg), p(&mut bi),
            p(&mut rs), p(&mut rsw), p(&mut stb), p(&mut nr),
            p(&mut xo), p(&mut xi), p(&mut hh),
            p(&mut db), p(&mut dmc), p(&mut dsq), p(&mut ll), p(&mut pl),
        ];
        self.launch(
            self.kernels.inkling2_router_doorbell_group_128,
            (nr + 1, 1, 1),
            256,
            &mut gargs,
            stream,
            "launch(inkling2_router_doorbell_group_128)",
        )?;
        let n_work = (rows * 8) as u32;
        let (mut a, mut x16, mut c, mut d, mut e) = (self.dev_ptr(mid)?, xo, self.dev_ptr(pool)?, w, pr);
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 4.0f32, 25.0f32);
        let mut args13 = [p(&mut a), p(&mut x16), p(&mut c), p(&mut d), p(&mut e), p(&mut st), p(&mut h), p(&mut i), p(&mut gc), p(&mut uc)];
        self.launch(self.kernels.moe_w13_grouped_wmma2, (n_work, (2 * i).div_ceil(128), 1), 256, &mut args13, stream, "launch(moe_w13_grouped_wmma2)")?;
        let (mut a2, mut bm, mut c2, mut d2, mut e2) = (self.dev_ptr(tmp)?, a, c, w, pr);
        let mut f2: *mut c_void = ptr::null_mut();
        let mut args2 = [p(&mut a2), p(&mut bm), p(&mut c2), p(&mut d2), p(&mut e2), p(&mut f2), p(&mut st), p(&mut h), p(&mut i)];
        self.launch(self.kernels.moe_w2_grouped_wmma2, (n_work, h.div_ceil(128), 1), 256, &mut args2, stream, "launch(moe_w2_grouped_wmma2)")
    }

    fn inkling2_doorbell_wait_and_moe_pass2(
        &self,
        route: DeviceBuf,
        mid: DeviceBuf,
        tmp: DeviceBuf,
        xscratch: DeviceBuf,
        full_slot_table: DeviceBuf,
        merged_st: DeviceBuf,
        pool: DeviceBuf,
        desc2: DeviceBuf,
        rows: usize,
        mp: MoeDispatchParams,
        doorbell: DeviceBuf,
        d_mc_vram: DeviceBuf,
        d_seq_vram: DeviceBuf,
        logical_layer: usize,
        phys_layer: usize,
        stream: Stream,
    ) -> Result<()> {
        let mut max_work2 = (rows * 8).min(64) as u32;
        let (mut w2, mut pr2, mut rt, mut rsw) = (
            self.dev_ptr(desc2)?,
            self.dev_ptr(desc2.slice(4096, desc2.size_bytes - 4096))?,
            self.dev_ptr(route)?,
            16u32,
        );
        let (mut fst, mut mst, mut nr) = (self.dev_ptr(full_slot_table)?, self.dev_ptr(merged_st)?, rows as u32);
        let (mut db, mut dmc, mut dsq, mut ll, mut pl) = (
            self.dev_ptr(doorbell)?,
            self.dev_ptr(d_mc_vram)?,
            self.dev_ptr(d_seq_vram)?,
            logical_layer as u32,
            phys_layer as u32,
        );
        let mut wargs = [
            p(&mut w2), p(&mut pr2), p(&mut rt), p(&mut rsw),
            p(&mut fst), p(&mut mst), p(&mut nr),
            p(&mut db), p(&mut dmc), p(&mut dsq), p(&mut ll), p(&mut pl), p(&mut max_work2),
        ];
        self.launch(
            self.kernels.inkling2_doorbell_wait_group_128,
            (1, 1, 1),
            128,
            &mut wargs,
            stream,
            "launch(inkling2_doorbell_wait_group_128)",
        )?;
        let (mut a, mut x16, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(xscratch)?, self.dev_ptr(pool)?, w2, pr2);
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 4.0f32, 25.0f32);
        let mut args13 = [p(&mut a), p(&mut x16), p(&mut c), p(&mut d), p(&mut e), p(&mut st), p(&mut h), p(&mut i), p(&mut gc), p(&mut uc)];
        self.launch(self.kernels.moe_w13_grouped_wmma2, (max_work2, (2 * i).div_ceil(128), 1), 256, &mut args13, stream, "launch(moe_w13_grouped_wmma2)")?;
        let (mut a2, mut bm, mut c2, mut d2, mut e2) = (self.dev_ptr(tmp)?, a, c, w2, pr2);
        let mut f2: *mut c_void = ptr::null_mut();
        let mut args2 = [p(&mut a2), p(&mut bm), p(&mut c2), p(&mut d2), p(&mut e2), p(&mut f2), p(&mut st), p(&mut h), p(&mut i)];
        self.launch(self.kernels.moe_w2_grouped_wmma2, (max_work2, h.div_ceil(128), 1), 256, &mut args2, stream, "launch(moe_w2_grouped_wmma2)")
    }

    fn moe_post_rows(&self, out: DeviceBuf, tmp: DeviceBuf, slot_table: DeviceBuf, route: DeviceBuf,
        rows: usize, hidden: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut h) = (self.dev_ptr(out)?, self.dev_ptr(tmp)?, self.dev_ptr(slot_table)?, self.dev_ptr(route)?, hidden as u32);
        let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut d), p(&mut h)];
        self.launch(self.kernels.moe_post_rows, (h.div_ceil(256), rows as u32, 1), 256, &mut args, stream, "launch(moe_post_rows)")
    }

    fn dspark_mix_rms(&self, out: DeviceBuf, taps: DeviceBuf, tap_stride: usize, alpha: [f32; 4], w: DeviceBuf,
        rows: usize, d: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut o, mut t, mut ts, mut a0, mut a1, mut a2, mut a3, mut ww, mut dd, mut e) = (self.dev_ptr(out)?, self.dev_ptr(taps)?,
            tap_stride as u32, alpha[0], alpha[1], alpha[2], alpha[3], self.dev_ptr(w)?, d as u32, eps);
        let mut args = [p(&mut o), p(&mut t), p(&mut ts), p(&mut a0), p(&mut a1), p(&mut a2), p(&mut a3), p(&mut ww), p(&mut dd), p(&mut e)];
        self.launch(self.kernels.dspark_mix_rms, (rows as u32, 1, 1), 1024, &mut args, stream, "launch(dspark_mix_rms)")
    }

    fn dspark_head_norm_rope(&self, x: DeviceBuf, w: DeviceBuf, nh: usize, rows: usize, pos0: usize, theta: f32,
        eps: f32, stream: Stream) -> Result<()> {
        let (mut xx, mut ww, mut n, mut p0, mut lt, mut e) = (self.dev_ptr(x)?, self.dev_ptr(w)?, nh as u32, pos0 as u32, theta.log2(), eps);
        let mut args = [p(&mut xx), p(&mut ww), p(&mut n), p(&mut p0), p(&mut lt), p(&mut e)];
        self.launch(self.kernels.dspark_head_norm_rope, (nh as u32, rows as u32, 1), 64, &mut args, stream, "launch(dspark_head_norm_rope)")
    }

    fn dspark_ctx_store(&self, kc: DeviceBuf, vc: DeviceBuf, k: DeviceBuf, v: DeviceBuf, pos0: usize, rows: usize,
        ring: usize, dim: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut p0, mut rg, mut dm) = (self.dev_ptr(kc)?, self.dev_ptr(vc)?, self.dev_ptr(k)?,
            self.dev_ptr(v)?, pos0 as u32, ring as u32, dim as u32);
        let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut d), p(&mut p0), p(&mut rg), p(&mut dm)];
        self.launch(self.kernels.dspark_ctx_store, (rows as u32, 1, 1), 256, &mut args, stream, "launch(dspark_ctx_store)")
    }

    fn dspark_attn(&self, out: DeviceBuf, q: DeviceBuf, kb: DeviceBuf, vb: DeviceBuf, kc: DeviceBuf, vc: DeviceBuf,
        rows: usize, pp: usize, lo: usize, ring: usize, nh: usize, nkv: usize, nblk: usize, scale: f32,
        stream: Stream) -> Result<()> {
        let (mut o, mut qq, mut a, mut b, mut c, mut d) = (self.dev_ptr(out)?, self.dev_ptr(q)?, self.dev_ptr(kb)?, self.dev_ptr(vb)?,
            self.dev_ptr(kc)?, self.dev_ptr(vc)?);
        let (mut pv, mut lv, mut rg, mut n1, mut n2, mut nb, mut sc) = (pp as u32, lo as u32, ring as u32, nh as u32, nkv as u32, nblk as u32, scale);
        let mut args = [p(&mut o), p(&mut qq), p(&mut a), p(&mut b), p(&mut c), p(&mut d), p(&mut pv), p(&mut lv), p(&mut rg),
            p(&mut n1), p(&mut n2), p(&mut nb), p(&mut sc)];
        self.launch(self.kernels.dspark_attn, (nh as u32, rows as u32, 1), 256, &mut args, stream, "launch(dspark_attn)")
    }

    fn moe_post_sconv_rows(&self, cur: DeviceBuf, ffn_inp: DeviceBuf, tmp: DeviceBuf, slot_table: DeviceBuf, route: DeviceBuf,
        state: DeviceBuf, weight: DeviceBuf, hist: Option<DeviceBuf>, hidden: usize, rows: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut e) = (self.dev_ptr(cur)?, self.dev_ptr(ffn_inp)?, self.dev_ptr(tmp)?, self.dev_ptr(slot_table)?, self.dev_ptr(route)?);
        let (mut f, mut g, mut hh) = (self.dev_ptr(state)?, self.dev_ptr(weight)?, self.opt_dev_ptr(hist)?);
        let (mut hd, mut r) = (hidden as u32, rows as u32);
        let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut d), p(&mut e), p(&mut f), p(&mut g), p(&mut hh), p(&mut hd), p(&mut r)];
        self.launch(self.kernels.moe_post_sconv_rows, (hd.div_ceil(256), 1, 1), 256, &mut args, stream, "launch(moe_post_sconv_rows)")
    }

    fn mix_rows(&self, pp: smalltide_core::backend::MixRowsParams, stream: Stream) -> Result<()> {
        #[repr(C)]
        struct ArgsC {
            cur: *mut c_void,
            add_src: *mut c_void,
            residual: *mut c_void,
            blocks: *mut c_void,
            copy_out: *mut c_void,
            queries: *mut c_void,
            mix_out: *mut c_void,
            norm_w0: *mut c_void,
            norm_w1: *mut c_void,
            norm_w2: *mut c_void,
            norm_out: *mut c_void,
            nb: u32,
            boundary: u32,
            nq: u32,
            hidden: u32,
            rows: u32,
            eps: f32,
            sconv_x: *mut c_void,
            sconv_state: *mut c_void,
            sconv_w: *mut c_void,
            sconv_hist: *mut c_void,
        }
        if pp.hidden > 3072 || pp.nq == 0 || pp.nq > 3 || pp.nb + 1 > 15 || pp.rows == 0 {
            return Err(SmallTideError::Backend { backend: "hip", message: "mix_rows: unsupported shape".into() });
        }
        let (sx, sst, sw, sh) = match pp.sconv {
            Some((x, st, w, h)) => (self.dev_ptr(x)?, self.dev_ptr(st)?, self.dev_ptr(w)?, self.dev_ptr(h)?),
            None => (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut()),
        };
        let mut a = ArgsC {
            cur: self.dev_ptr(pp.cur)?,
            add_src: self.opt_dev_ptr(pp.add_src)?,
            residual: self.opt_dev_ptr(pp.residual)?,
            blocks: self.opt_dev_ptr(pp.blocks)?,
            copy_out: self.opt_dev_ptr(pp.copy_out)?,
            queries: self.opt_dev_ptr(pp.queries)?,
            mix_out: self.opt_dev_ptr(pp.mix_out)?,
            norm_w0: self.opt_dev_ptr(pp.norm_w[0])?,
            norm_w1: self.opt_dev_ptr(pp.norm_w[1])?,
            norm_w2: self.opt_dev_ptr(pp.norm_w[2])?,
            norm_out: self.opt_dev_ptr(pp.norm_out)?,
            nb: pp.nb as u32,
            boundary: pp.boundary as u32,
            nq: pp.nq as u32,
            hidden: pp.hidden as u32,
            rows: pp.rows as u32,
            eps: pp.eps,
            sconv_x: sx,
            sconv_state: sst,
            sconv_w: sw,
            sconv_hist: sh,
        };
        let mut args = [p(&mut a)];
        self.launch(self.kernels.mix_rows, (pp.rows as u32, 1, 1), 1024, &mut args, stream, "launch(mix_rows)")
    }

    fn ctrl_prep_multi(&self, items: &[(DeviceBuf, DeviceBuf, DeviceBuf)], hidden: usize, eps: f32, rows: usize, stream: Stream) -> Result<()> {
        let mut a = self.ctrl_args(hidden, eps);
        if items.is_empty() || items.len() > 4 {
            return Err(SmallTideError::Backend { backend: "hip", message: "ctrl_prep_multi: 1..=4 items".into() });
        }
        for (i, &(o, c, m)) in items.iter().enumerate() {
            a.out[i] = self.dev_ptr(o)?;
            a.cur[i] = self.dev_ptr(c)?;
            a.msg[i] = self.dev_ptr(m)?;
        }
        let mut args = [p(&mut a)];
        self.launch(self.kernels.ctrl_prep_multi, (2, rows as u32, items.len() as u32), 256, &mut args, stream, "launch(ctrl_prep_multi)")
    }

    fn ctrl_apply_norm_multi(&self, items: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, Option<(DeviceBuf, DeviceBuf)>)],
        hidden: usize, eps: f32, rows: usize, stream: Stream) -> Result<()> {
        let mut a = self.ctrl_args(hidden, eps);
        if items.is_empty() || items.len() > 4 || hidden > 3072 {
            return Err(SmallTideError::Backend { backend: "hip", message: "ctrl_apply_norm_multi: bad shape".into() });
        }
        for (i, &(o, c, m, g, f, n)) in items.iter().enumerate() {
            a.out[i] = self.dev_ptr(o)?;
            a.cur[i] = self.dev_ptr(c)?;
            a.msg[i] = self.dev_ptr(m)?;
            a.gain[i] = self.dev_ptr(g)?;
            a.forget[i] = self.dev_ptr(f)?;
            if let Some((w, no)) = n {
                a.norm_w[i] = self.dev_ptr(w)?;
                a.norm_out[i] = self.dev_ptr(no)?;
            }
        }
        let mut args = [p(&mut a)];
        self.launch(self.kernels.ctrl_apply_norm_multi, (rows as u32, items.len() as u32, 1), 1024, &mut args, stream, "launch(ctrl_apply_norm_multi)")
    }

    fn vit_gemm_bf16(&self, y: DeviceBuf, x: DeviceBuf, w: DeviceBuf, m: usize, n: usize, k: usize,
        stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c) = (self.dev_ptr(y)?, self.dev_ptr(x)?, self.dev_ptr(w)?);
        let (mut mm, mut nn, mut kk) = (m as u32, n as u32, k as u32);
        let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut mm), p(&mut nn), p(&mut kk)];
        self.launch(self.kernels.vit_gemm_bf16, (nn.div_ceil(64), mm.div_ceil(128), 1), 256, &mut args, stream, "launch(vit_gemm_bf16)")
    }

    fn vit_epilogue_mode(&self, out: DeviceBuf, y: DeviceBuf, bias: Option<DeviceBuf>, gamma: Option<DeviceBuf>,
        residual: Option<DeviceBuf>, m: usize, n: usize, gelu_mode: u32, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut e) = (self.dev_ptr(out)?, self.dev_ptr(y)?, self.opt_dev_ptr(bias)?,
            self.opt_dev_ptr(gamma)?, self.opt_dev_ptr(residual)?);
        let (mut mm, mut nn, mut g) = (m as u32, n as u32, gelu_mode);
        let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut d), p(&mut e), p(&mut mm), p(&mut nn), p(&mut g)];
        self.launch(self.kernels.vit_epilogue, (nn.div_ceil(256), mm, 1), 256, &mut args, stream, "launch(vit_epilogue)")
    }

    fn vit_ln(&self, out: DeviceBuf, x: DeviceBuf, w: DeviceBuf, b: DeviceBuf, rows: usize, n: usize, eps: f32,
        stream: Stream) -> Result<()> {
        let (mut a, mut bb, mut c, mut d) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(w)?, self.dev_ptr(b)?);
        let (mut r, mut nn, mut e) = (rows as u32, n as u32, eps);
        let mut args = [p(&mut a), p(&mut bb), p(&mut c), p(&mut d), p(&mut r), p(&mut nn), p(&mut e)];
        self.launch(self.kernels.vit_ln, (r, 1, 1), 256, &mut args, stream, "launch(vit_ln)")
    }

    fn vit_rope(&self, qkv: DeviceBuf, rows: usize, heads: usize, cs: DeviceBuf, sn: DeviceBuf,
        stream: Stream) -> Result<()> {
        let (mut a, mut c, mut d) = (self.dev_ptr(qkv)?, self.dev_ptr(cs)?, self.dev_ptr(sn)?);
        let (mut r, mut h) = (rows as u32, heads as u32);
        let mut args = [p(&mut a), p(&mut r), p(&mut h), p(&mut c), p(&mut d)];
        self.launch(self.kernels.vit_rope, (r, 1, 1), 256, &mut args, stream, "launch(vit_rope)")
    }

    fn vit_rope_neox(&self, qkv: DeviceBuf, rows: usize, heads: usize, head_dim: usize, cs: DeviceBuf, sn: DeviceBuf,
        stream: Stream) -> Result<()> {
        let (mut a, mut c, mut d) = (self.dev_ptr(qkv)?, self.dev_ptr(cs)?, self.dev_ptr(sn)?);
        let (mut r, mut h, mut hd) = (rows as u32, heads as u32, head_dim as u32);
        let mut args = [p(&mut a), p(&mut r), p(&mut h), p(&mut hd), p(&mut c), p(&mut d)];
        self.launch(self.kernels.vit_rope_neox, (r, 1, 1), 256, &mut args, stream, "launch(vit_rope_neox)")
    }

    fn vit_attn(&self, out: DeviceBuf, qkv: DeviceBuf, rows: usize, heads: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b) = (self.dev_ptr(out)?, self.dev_ptr(qkv)?);
        let (mut r, mut h) = (rows as u32, heads as u32);
        let mut args = [p(&mut a), p(&mut b), p(&mut r), p(&mut h)];
        self.launch(self.kernels.vit_attn, (r.div_ceil(64), h, 1), 64, &mut args, stream, "launch(vit_attn)")
    }

    fn vit_attn_hd72(&self, out: DeviceBuf, qkv: DeviceBuf, rows: usize, heads: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b) = (self.dev_ptr(out)?, self.dev_ptr(qkv)?);
        let (mut r, mut h) = (rows as u32, heads as u32);
        let mut args = [p(&mut a), p(&mut b), p(&mut r), p(&mut h)];
        self.launch(self.kernels.vit_attn_hd72, (r.div_ceil(64), h, 1), 64, &mut args, stream, "launch(vit_attn_hd72)")
    }

    fn vit_rms(&self, out: DeviceBuf, x: DeviceBuf, w: DeviceBuf, rows: usize, n: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut a, mut bb, mut c) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(w)?);
        let (mut r, mut nn, mut e) = (rows as u32, n as u32, eps);
        let mut args = [p(&mut a), p(&mut bb), p(&mut c), p(&mut r), p(&mut nn), p(&mut e)];
        self.launch(self.kernels.vit_rms, (r, 1, 1), 256, &mut args, stream, "launch(vit_rms)")
    }

    fn vit_rope_il(&self, qkv: DeviceBuf, rows: usize, heads: usize, head_dim: usize, cs: DeviceBuf, sn: DeviceBuf,
        stream: Stream) -> Result<()> {
        let (mut a, mut c, mut d) = (self.dev_ptr(qkv)?, self.dev_ptr(cs)?, self.dev_ptr(sn)?);
        let (mut r, mut h, mut hd) = (rows as u32, heads as u32, head_dim as u32);
        let mut args = [p(&mut a), p(&mut r), p(&mut h), p(&mut hd), p(&mut c), p(&mut d)];
        self.launch(self.kernels.vit_rope_il, (r, 1, 1), 256, &mut args, stream, "launch(vit_rope_il)")
    }

    fn vit_attn_hd128(&self, out: DeviceBuf, qkv: DeviceBuf, rows: usize, heads: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b) = (self.dev_ptr(out)?, self.dev_ptr(qkv)?);
        let (mut r, mut h) = (rows as u32, heads as u32);
        let mut args = [p(&mut a), p(&mut b), p(&mut r), p(&mut h)];
        self.launch(self.kernels.vit_attn_hd128, (r.div_ceil(64), h, 1), 128, &mut args, stream, "launch(vit_attn_hd128)")
    }

    fn f32_to_f16(&self, out: DeviceBuf, x: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut xo, mut xi, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(x)?, n as u32);
        let mut args = [p(&mut xo), p(&mut xi), p(&mut nn)];
        self.launch(self.kernels.f32_to_f16, (nn.div_ceil(1024), 1, 1), 256, &mut args, stream, "launch(f32_to_f16)")
    }

    fn silu_mul(&self, out: DeviceBuf, g: DeviceBuf, u: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut o, mut gg, mut uu, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(g)?, self.dev_ptr(u)?, n as u32);
        let mut args = [p(&mut o), p(&mut gg), p(&mut uu), p(&mut nn)];
        self.launch(self.kernels.silu_mul, (nn.div_ceil(256), 1, 1), 256, &mut args, stream, "launch(silu_mul)")
    }

    fn dspark_markov_step(&self, z: DeviceBuf, raw: DeviceBuf, state: DeviceBuf, latent: DeviceBuf, w1: DeviceBuf,
        drafts: DeviceBuf, step: usize, anchor: u32, h: DeviceBuf, frnn: DeviceBuf, rnn_w: DeviceBuf, rnn_b: DeviceBuf,
        base: DeviceBuf, fold_b: DeviceBuf, fold16: DeviceBuf, pmax: DeviceBuf, pidx: DeviceBuf, r: usize, d: usize,
        v: usize, cap: f32, stream: Stream) -> Result<()> {
        let (mut zz, mut st, mut w1p, mut dr, mut sp, mut an, mut hh, mut fr, mut rr, mut dd) = (self.dev_ptr(z)?, self.dev_ptr(state)?,
            self.dev_ptr(w1)?, self.dev_ptr(drafts)?, step as u32, anchor, self.dev_ptr(h)?, self.dev_ptr(frnn)?, r as u32, d as u32);
        let nz = (2 * r + 2 * d) as u32;
        let mut args = [p(&mut zz), p(&mut st), p(&mut w1p), p(&mut dr), p(&mut sp), p(&mut an), p(&mut hh), p(&mut fr), p(&mut rr), p(&mut dd)];
        self.launch(self.kernels.dspark_z, (nz.div_ceil(256), 1, 1), 256, &mut args, stream, "launch(dspark_z)")?;
        self.gemv_f32(raw, z, rnn_w, 3 * r, 2 * r + 2 * d, stream)?;
        let (mut st2, mut la, mut rw, mut rb, mut r2) = (self.dev_ptr(state)?, self.dev_ptr(latent)?, self.dev_ptr(raw)?, self.dev_ptr(rnn_b)?, r as u32);
        let mut args = [p(&mut st2), p(&mut la), p(&mut rw), p(&mut rb), p(&mut r2)];
        self.launch(self.kernels.dspark_cell, ((r as u32).div_ceil(256), 1, 1), 256, &mut args, stream, "launch(dspark_cell)")?;
        let nparts = (v as u32).div_ceil(256);
        let (mut pm, mut pi, mut bs, mut fb, mut f16p, mut la2, mut vv, mut r3, mut cp) = (self.dev_ptr(pmax)?, self.dev_ptr(pidx)?,
            self.dev_ptr(base)?, self.dev_ptr(fold_b)?, self.dev_ptr(fold16)?, self.dev_ptr(latent)?, v as u32, r as u32, cap);
        let mut args = [p(&mut pm), p(&mut pi), p(&mut bs), p(&mut fb), p(&mut f16p), p(&mut la2), p(&mut vv), p(&mut r3), p(&mut cp)];
        self.launch(self.kernels.dspark_logits_argmax, (nparts, 1, 1), 256, &mut args, stream, "launch(dspark_logits_argmax)")?;
        let (mut dr2, mut sp2, mut pm2, mut pi2, mut np) = (self.dev_ptr(drafts)?, step as u32, self.dev_ptr(pmax)?, self.dev_ptr(pidx)?, nparts);
        let mut args = [p(&mut dr2), p(&mut sp2), p(&mut pm2), p(&mut pi2), p(&mut np)];
        self.launch(self.kernels.dspark_argmax_final, (1, 1, 1), 1024, &mut args, stream, "launch(dspark_argmax_final)")
    }

    fn dspark_quant_fold_fp8(&self, dst: DeviceBuf, scales: DeviceBuf, src: DeviceBuf,
        r: usize, v: usize, v_pad: usize, stream: Stream) -> Result<()> {
        let (mut d, mut sc, mut s, mut vv, mut vp) = (self.dev_ptr(dst)?, self.dev_ptr(scales)?, self.dev_ptr(src)?, v as u32, v_pad as u32);
        let mut args = [p(&mut d), p(&mut sc), p(&mut s), p(&mut vv), p(&mut vp)];
        self.launch(self.kernels.dspark_quant_fold_fp8, (r as u32, 1, 1), 1024, &mut args, stream, "launch(dspark_quant_fold_fp8)")
    }

    fn dspark_markov_step_fast(&self, state: DeviceBuf, latent: DeviceBuf, w1: DeviceBuf,
        drafts: DeviceBuf, margins: DeviceBuf, step: usize, anchor: u32, w_dyn: DeviceBuf,
        frnn_proj: DeviceBuf, hb_proj: DeviceBuf, rnn_b: DeviceBuf, base: DeviceBuf,
        fold_b: DeviceBuf, fold_fp8: DeviceBuf, fold_scales: DeviceBuf,
        pmax: DeviceBuf, pidx: DeviceBuf, pmax2: DeviceBuf,
        r: usize, v: usize, v_pad: usize, stream: Stream) -> Result<()> {
        let (mut st, mut la, mut w1p, mut dr, mut sp, mut an) = (self.dev_ptr(state)?, self.dev_ptr(latent)?,
            self.dev_ptr(w1)?, self.dev_ptr(drafts)?, step as u32, anchor);
        let (mut wd, mut fp, mut hp, mut rb, mut rr) = (self.dev_ptr(w_dyn)?, self.dev_ptr(frnn_proj)?,
            self.dev_ptr(hb_proj)?, self.dev_ptr(rnn_b)?, r as u32);
        let mut args = [p(&mut st), p(&mut la), p(&mut w1p), p(&mut dr), p(&mut sp), p(&mut an),
            p(&mut wd), p(&mut fp), p(&mut hp), p(&mut rb), p(&mut rr)];
        self.launch(self.kernels.dspark_rnn_step, (rr.div_ceil(8), 1, 1), 256, &mut args, stream, "launch(dspark_rnn_step)")?;

        let nparts = (v as u32).div_ceil(1024);
        let (mut pm, mut pi, mut pm2, mut bs, mut fb, mut ff, mut fs, mut la2, mut vv, mut vp, mut r2) = (
            self.dev_ptr(pmax)?, self.dev_ptr(pidx)?, self.dev_ptr(pmax2)?, self.dev_ptr(base)?,
            self.dev_ptr(fold_b)?, self.dev_ptr(fold_fp8)?, self.dev_ptr(fold_scales)?,
            self.dev_ptr(latent)?, v as u32, v_pad as u32, r as u32);
        let mut args = [p(&mut pm), p(&mut pi), p(&mut pm2), p(&mut bs), p(&mut fb), p(&mut ff), p(&mut fs), p(&mut la2), p(&mut vv), p(&mut vp), p(&mut r2)];
        self.launch(self.kernels.dspark_logits_argmax_fp8, (nparts, 1, 1), 256, &mut args, stream, "launch(dspark_logits_argmax_fp8)")?;

        let (mut dr2, mut mg, mut sp2, mut pm_b, mut pi_b, mut pm2_b, mut np) = (
            self.dev_ptr(drafts)?, self.dev_ptr(margins)?, step as u32,
            self.dev_ptr(pmax)?, self.dev_ptr(pidx)?, self.dev_ptr(pmax2)?, nparts);
        let mut args = [p(&mut dr2), p(&mut mg), p(&mut sp2), p(&mut pm_b), p(&mut pi_b), p(&mut pm2_b), p(&mut np)];
        self.launch(self.kernels.dspark_argmax_final_margin, (1, 1, 1), 256, &mut args, stream, "launch(dspark_argmax_final_margin)")
    }

    fn argmax_rows_fast(&self, out: DeviceBuf, scratch: DeviceBuf, x: DeviceBuf, rows: usize, n: usize, stream: Stream) -> Result<()> {
        const PARTS: u32 = 16;
        let pbytes = rows * (PARTS as usize) * 4;
        let (mut pv, mut pi, mut xx, mut nn) = (
            self.dev_ptr(scratch.slice(0, pbytes))?,
            self.dev_ptr(scratch.slice(pbytes, pbytes))?,
            self.dev_ptr(x)?,
            n as u32,
        );
        let mut args1 = [p(&mut pv), p(&mut pi), p(&mut xx), p(&mut nn)];
        self.launch(self.kernels.argmax_rows_part, (PARTS, rows as u32, 1), 256, &mut args1, stream, "launch(argmax_rows_part)")?;
        let (mut oo, mut pv2, mut pi2, mut np) = (self.dev_ptr(out)?, pv, pi, PARTS);
        let mut args2 = [p(&mut oo), p(&mut pv2), p(&mut pi2), p(&mut np)];
        self.launch(self.kernels.argmax_rows_reduce, (rows as u32, 1, 1), 32, &mut args2, stream, "launch(argmax_rows_reduce)")
    }

    fn logits_filter_rows(
        &self,
        out_idx: DeviceBuf,
        out_val: DeviceBuf,
        counts: DeviceBuf,
        row_max: DeviceBuf,
        scratch: DeviceBuf,
        x: DeviceBuf,
        rows: usize,
        n: usize,
        margin: f32,
        cap: usize,
        stream: Stream,
    ) -> Result<()> {
        const PARTS: u32 = 16;
        let pbytes = rows * (PARTS as usize) * 4;
        let (mut pv, mut pi, mut xx, mut nn) = (
            self.dev_ptr(scratch.slice(0, pbytes))?,
            self.dev_ptr(scratch.slice(pbytes, pbytes))?,
            self.dev_ptr(x)?,
            n as u32,
        );
        let mut args1 = [p(&mut pv), p(&mut pi), p(&mut xx), p(&mut nn)];
        self.launch(self.kernels.argmax_rows_part, (PARTS, rows as u32, 1), 256, &mut args1, stream, "launch(argmax_rows_part)")?;
        let (mut rm, mut cnt, mut pv2, mut np) = (self.dev_ptr(row_max)?, self.dev_ptr(counts)?, pv, PARTS);
        let mut args2 = [p(&mut rm), p(&mut cnt), p(&mut pv2), p(&mut np)];
        self.launch(self.kernels.argmax_rows_reduce_max, (rows as u32, 1, 1), 32, &mut args2, stream, "launch(argmax_rows_reduce_max)")?;
        let (mut oi, mut ov, mut cnt2, mut rm2, mut xx2, mut nn2, mut mg, mut cp) = (
            self.dev_ptr(out_idx)?,
            self.dev_ptr(out_val)?,
            cnt,
            rm,
            xx,
            n as u32,
            margin,
            cap as u32,
        );
        let mut args3 = [p(&mut oi), p(&mut ov), p(&mut cnt2), p(&mut rm2), p(&mut xx2), p(&mut nn2), p(&mut mg), p(&mut cp)];
        self.launch(self.kernels.logits_filter_rows, ((n as u32).div_ceil(1024), rows as u32, 1), 256, &mut args3, stream, "launch(logits_filter_rows)")
    }

    fn attn_prefill_fp8_split(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf,
        q: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf,
        rel_table: Option<DeviceBuf>, sinks: Option<DeviceBuf>, pp: PrefillAttnParams, stream: Stream) -> Result<()> {
        let g = pp.n_q_heads / pp.n_kv_heads;
        let lo0 = if pp.window != 0 && pp.pos0 + 1 > pp.window { pp.pos0 + 1 - pp.window } else { 0 };
        let key_lo = lo0 & !15;
        let key_hi = pp.pos0 + pp.rows.saturating_sub(1);
        let n_tiles = (key_hi.saturating_sub(key_lo)) / 16 + 1;
        let q_blks = (pp.rows * g).div_ceil(16);
        let num_splits = (n_tiles / 8).clamp(1, 16);
        if pp.rows > 8 || num_splits <= 1 || std::env::var_os("SMALLTIDE_ATTN_NOSPLIT").is_some() {
            self.attn_prefill_fp8(out, q, k_cache, k_scales, v_cache, v_scales, rel_table, sinks, pp, stream)?;
            if let Some(g) = pp.gate_out {
                self.gate_attn_sigmoid_mul(out, out, g, pp.rows * pp.n_q_heads * 128, stream)?;
            }
            return Ok(());
        }
        let (mut po, mut pm, mut pl) = (self.dev_ptr(part_o)?, self.dev_ptr(part_m)?, self.dev_ptr(part_l)?);
        let (mut qq, mut kc, mut ks, mut vc, mut vs) = (self.dev_ptr(q)?, self.dev_ptr(k_cache)?, self.dev_ptr(k_scales)?,
            self.dev_ptr(v_cache)?, self.dev_ptr(v_scales)?);
        let (mut rt, mut pt) = (self.opt_dev_ptr(rel_table)?, self.opt_dev_ptr(pp.page_table)?);
        let (mut nqh, mut nkv, mut ms, mut win, mut p0, mut re, mut isd, mut rr, mut ns, mut vq4) = (
            pp.n_q_heads as u32, pp.n_kv_heads as u32, pp.max_seq as u32, pp.window as u32,
            pp.pos0 as u32, pp.rel_extent as u32, pp.inv_sqrt_d, pp.rows as u32, num_splits as u32, pp.v_q4 as u32);
        let mut args1 = [p(&mut po), p(&mut pm), p(&mut pl), p(&mut qq), p(&mut kc), p(&mut ks), p(&mut vc), p(&mut vs),
            p(&mut rt), p(&mut nqh), p(&mut nkv), p(&mut ms), p(&mut win), p(&mut p0), p(&mut re), p(&mut isd),
            p(&mut rr), p(&mut ns), p(&mut pt), p(&mut vq4)];
        self.launch(self.kernels.attn_prefill_wmma_split, (nkv, q_blks as u32, ns), 128, &mut args1, stream, "launch(attn_prefill_wmma_split)")?;
        let (mut oo, mut po2, mut pm2, mut pl2, mut sk, mut gt, mut nqh2, mut ns2) = (
            self.dev_ptr(out)?, po, pm, pl, self.opt_dev_ptr(sinks)?, self.opt_dev_ptr(pp.gate_out)?,
            pp.n_q_heads as u32, num_splits as u32);
        let mut args2 = [p(&mut oo), p(&mut po2), p(&mut pm2), p(&mut pl2), p(&mut sk), p(&mut gt), p(&mut nqh2), p(&mut ns2)];
        self.launch(self.kernels.attn_prefill_wmma_reduce, (nqh2, rr, 1), 32, &mut args2, stream, "launch(attn_prefill_wmma_reduce)")
    }

    fn dspark_ctx_store_fp8(&self, kc: DeviceBuf, ks: DeviceBuf, vc: DeviceBuf, vs: DeviceBuf,
        k: DeviceBuf, v: DeviceBuf, pos0: usize, rows: usize, ring: usize, nkv: usize,
        v_q4: bool, page_table: Option<DeviceBuf>, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut kk, mut vv) = (self.dev_ptr(kc)?, self.dev_ptr(ks)?,
            self.dev_ptr(vc)?, self.dev_ptr(vs)?, self.dev_ptr(k)?, self.dev_ptr(v)?);
        let (mut p0, mut rg, mut nk, mut vq4) = (pos0 as u32, ring as u32, nkv as u32, v_q4 as u32);
        let mut pt = self.opt_dev_ptr(page_table)?;
        let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut d), p(&mut kk), p(&mut vv), p(&mut p0), p(&mut rg), p(&mut nk), p(&mut vq4), p(&mut pt)];
        self.launch(self.kernels.dspark_ctx_store_fp8, (rows as u32, nk, 1), 128, &mut args, stream, "launch(dspark_ctx_store_fp8)")
    }

    fn dspark_attn_fp8(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf,
        q: DeviceBuf, kb: DeviceBuf, vb: DeviceBuf, kc: DeviceBuf, ks: DeviceBuf,
        vc: DeviceBuf, vs: DeviceBuf, rows: usize, pp: usize, lo: usize, ring: usize,
        nh: usize, nkv: usize, nblk: usize, scale: f32, v_q4: bool, page_table: Option<DeviceBuf>, stream: Stream) -> Result<()> {
        let nctx = pp.saturating_sub(lo);
        let mut pt = self.opt_dev_ptr(page_table)?;
        let num_splits = nctx.div_ceil(128).clamp(1, 16) as u32;
        let (mut o, mut po, mut pm, mut pl) = (self.dev_ptr(out)?, self.dev_ptr(part_o)?, self.dev_ptr(part_m)?, self.dev_ptr(part_l)?);
        let (mut qq, mut a, mut b, mut c, mut cs, mut d, mut ds) = (self.dev_ptr(q)?, self.dev_ptr(kb)?, self.dev_ptr(vb)?,
            self.dev_ptr(kc)?, self.dev_ptr(ks)?, self.dev_ptr(vc)?, self.dev_ptr(vs)?);
        let (mut pv, mut lv, mut rg, mut n1, mut n2, mut nb, mut ns, mut sc, mut vq4) =
            (pp as u32, lo as u32, ring as u32, nh as u32, nkv as u32, nblk as u32, num_splits, scale, v_q4 as u32);
        let mut args = [p(&mut o), p(&mut po), p(&mut pm), p(&mut pl), p(&mut qq), p(&mut a), p(&mut b),
            p(&mut c), p(&mut cs), p(&mut d), p(&mut ds), p(&mut pv), p(&mut lv), p(&mut rg),
            p(&mut n1), p(&mut n2), p(&mut nb), p(&mut ns), p(&mut sc), p(&mut vq4), p(&mut pt)];
        self.launch(self.kernels.dspark_attn_fp8_split, (n2, ns, 1), 256, &mut args, stream, "launch(dspark_attn_fp8_split)")?;
        if num_splits > 1 {
            let (mut o2, mut po2, mut pm2, mut pl2, mut n1b, mut ns2) = (o, po, pm, pl, nh as u32, num_splits);
            let mut rargs = [p(&mut o2), p(&mut po2), p(&mut pm2), p(&mut pl2), p(&mut n1b), p(&mut ns2)];
            self.launch(self.kernels.dspark_attn_reduce, (n1b, rows as u32, 1), 32, &mut rargs, stream, "launch(dspark_attn_reduce)")?;
        }
        Ok(())
    }

    fn dspark_embed_prep(&self, res: DeviceBuf, xn: DeviceBuf, anchor_in: DeviceBuf,
        embed_norm: DeviceBuf, mask_embed: DeviceBuf, in_ln: DeviceBuf, d: usize, eps: f32,
        stream: Stream) -> Result<()> {
        let (mut r, mut x, mut ai, mut en, mut me, mut ln) = (self.dev_ptr(res)?, self.dev_ptr(xn)?,
            self.dev_ptr(anchor_in)?, self.dev_ptr(embed_norm)?, self.dev_ptr(mask_embed)?, self.dev_ptr(in_ln)?);
        let (mut dd, mut e) = (d as u32, eps);
        let mut args = [p(&mut r), p(&mut x), p(&mut ai), p(&mut en), p(&mut me), p(&mut ln), p(&mut dd), p(&mut e)];
        self.launch(self.kernels.dspark_embed_prep, (8, 1, 1), 1024, &mut args, stream, "launch(dspark_embed_prep)")
    }

    fn add_rmsnorm_rows(&self, res: DeviceBuf, xn: DeviceBuf, tmp: DeviceBuf, w: DeviceBuf,
        rows: usize, d: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut r, mut x, mut t, mut ww, mut dd, mut e) = (self.dev_ptr(res)?, self.dev_ptr(xn)?,
            self.dev_ptr(tmp)?, self.dev_ptr(w)?, d as u32, eps);
        let mut args = [p(&mut r), p(&mut x), p(&mut t), p(&mut ww), p(&mut dd), p(&mut e)];
        self.launch(self.kernels.add_rmsnorm_rows, (rows as u32, 1, 1), 1024, &mut args, stream, "launch(add_rmsnorm_rows)")
    }

    fn dspark_qk_norm_rope(&self, q: DeviceBuf, k: DeviceBuf, qw: DeviceBuf, kw: DeviceBuf,
        hq: usize, hk: usize, rows: usize, pos0: usize, theta: f32, eps: f32,
        stream: Stream) -> Result<()> {
        let (mut qp, mut kp, mut qwp, mut kwp) = (self.dev_ptr(q)?, self.dev_ptr(k)?, self.dev_ptr(qw)?, self.dev_ptr(kw)?);
        let (mut nq, mut nk, mut p0, mut lt, mut e) = (hq as u32, hk as u32, pos0 as u32, theta.log2(), eps);
        let mut args = [p(&mut qp), p(&mut kp), p(&mut qwp), p(&mut kwp), p(&mut nq), p(&mut nk), p(&mut p0), p(&mut lt), p(&mut e)];
        self.launch(self.kernels.dspark_qk_norm_rope, (nq + nk, rows as u32, 1), 64, &mut args, stream, "launch(dspark_qk_norm_rope)")
    }

    fn dflash2_attn_fp8(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf,
        q: DeviceBuf, kb: DeviceBuf, vb: DeviceBuf, kc: DeviceBuf, ks: DeviceBuf,
        vc: DeviceBuf, vs: DeviceBuf, rows: usize, pp: usize, window: usize, ring: usize,
        nh: usize, nkv: usize, nblk: usize, scale: f32, v_q4: bool, page_table: Option<DeviceBuf>,
        stream: Stream) -> Result<()> {
        let lo = pp.saturating_sub(window.saturating_sub(1));
        let nctx = pp.saturating_sub(lo);
        let num_splits = nctx.div_ceil(128).clamp(1, 16) as u32;
        let (mut o, mut po, mut pm, mut pl) = (self.dev_ptr(out)?, self.dev_ptr(part_o)?, self.dev_ptr(part_m)?, self.dev_ptr(part_l)?);
        let (mut qq, mut a, mut b, mut c, mut cs, mut d, mut ds) = (self.dev_ptr(q)?, self.dev_ptr(kb)?, self.dev_ptr(vb)?,
            self.dev_ptr(kc)?, self.dev_ptr(ks)?, self.dev_ptr(vc)?, self.dev_ptr(vs)?);
        let (mut pv, mut lv, mut wv, mut rg, mut n1, mut n2, mut nb, mut ns, mut sc, mut vq4) =
            (pp as u32, lo as u32, window as u32, ring as u32, nh as u32, nkv as u32, nblk as u32, num_splits, scale, v_q4 as u32);
        let mut pt = self.opt_dev_ptr(page_table)?;
        let mut args = [p(&mut o), p(&mut po), p(&mut pm), p(&mut pl), p(&mut qq), p(&mut a), p(&mut b),
            p(&mut c), p(&mut cs), p(&mut d), p(&mut ds), p(&mut pv), p(&mut lv), p(&mut wv), p(&mut rg),
            p(&mut n1), p(&mut n2), p(&mut nb), p(&mut ns), p(&mut sc), p(&mut vq4), p(&mut pt)];
        self.launch(self.kernels.dflash2_attn_fp8_split, ((n1 / 4).max(1), ns, 1), 256, &mut args, stream, "launch(dflash2_attn_fp8_split)")?;
        if num_splits > 1 {
            let (mut o2, mut po2, mut pm2, mut pl2, mut n1b, mut ns2) = (o, po, pm, pl, nh as u32, num_splits);
            let mut rargs = [p(&mut o2), p(&mut po2), p(&mut pm2), p(&mut pl2), p(&mut n1b), p(&mut ns2)];
            self.launch(self.kernels.dspark_attn_reduce, (n1b, rows as u32, 1), 32, &mut rargs, stream, "launch(dspark_attn_reduce)")?;
        }
        Ok(())
    }

    fn dflash2_conv_prepare(&self, out: DeviceBuf, x: DeviceBuf, coeff: DeviceBuf, base: DeviceBuf,
        rows: usize, d: usize, group_size: usize, stream: Stream) -> Result<()> {
        let (mut o, mut xx, mut cc, mut bb) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(coeff)?, self.dev_ptr(base)?);
        let (mut dd, mut gs) = (d as u32, group_size as u32);
        let mut args = [p(&mut o), p(&mut xx), p(&mut cc), p(&mut bb), p(&mut dd), p(&mut gs)];
        self.launch(self.kernels.dflash2_conv_prepare, (rows as u32, 1, 1), 256, &mut args, stream, "launch(dflash2_conv_prepare)")
    }

    fn dflash2_conv_finish_add_rmsnorm(&self, res: DeviceBuf, xn: DeviceBuf, tmp: DeviceBuf,
        coeff: DeviceBuf, base: DeviceBuf, w: DeviceBuf, rows: usize, d: usize,
        group_size: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut r, mut x, mut t, mut cc, mut bb, mut ww) = (self.dev_ptr(res)?, self.dev_ptr(xn)?,
            self.dev_ptr(tmp)?, self.dev_ptr(coeff)?, self.dev_ptr(base)?, self.dev_ptr(w)?);
        let (mut dd, mut gs, mut e) = (d as u32, group_size as u32, eps);
        let mut args = [p(&mut r), p(&mut x), p(&mut t), p(&mut cc), p(&mut bb), p(&mut ww), p(&mut dd), p(&mut gs), p(&mut e)];
        self.launch(self.kernels.dflash2_conv_finish_add_rmsnorm, (rows as u32, 1, 1), 1024, &mut args, stream, "launch(dflash2_conv_finish_add_rmsnorm)")
    }

    fn topk16_rows(&self, out_val: DeviceBuf, out_idx: DeviceBuf,
        part_val: DeviceBuf, part_idx: DeviceBuf, x: DeviceBuf,
        rows: usize, n: usize, stream: Stream) -> Result<()> {
        let num_blocks = n.div_ceil(4096).max(1) as u32;
        let (mut pv, mut pi, mut xx) = (self.dev_ptr(part_val)?, self.dev_ptr(part_idx)?, self.dev_ptr(x)?);
        let (mut nn, mut nb) = (n as u32, num_blocks);
        let mut args1 = [p(&mut pv), p(&mut pi), p(&mut xx), p(&mut nn), p(&mut nb)];
        self.launch(self.kernels.topk16_rows_part, (num_blocks, rows as u32, 1), 256, &mut args1, stream, "launch(topk16_rows_part)")?;
        let (mut ov, mut oi, mut pv2, mut pi2, mut nb2) = (self.dev_ptr(out_val)?, self.dev_ptr(out_idx)?, pv, pi, num_blocks);
        let mut args2 = [p(&mut ov), p(&mut oi), p(&mut pv2), p(&mut pi2), p(&mut nb2)];
        self.launch(self.kernels.topk16_rows_reduce, (rows as u32, 1, 1), 256, &mut args2, stream, "launch(topk16_rows_reduce)")
    }

    fn device_address(&self, buf: DeviceBuf) -> Result<u64> {
        Ok(self.dev_ptr(buf)? as u64)
    }

    fn argmax_rows(&self, out: DeviceBuf, x: DeviceBuf, rows: usize, n: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(x)?, n as u32);
        let mut args = [p(&mut a), p(&mut b), p(&mut nn)];
        self.launch(self.kernels.argmax_rows, (rows as u32, 1, 1), 1024, &mut args, stream, "launch(argmax_rows)")
    }

    fn sconv_k4_rows_hist(&self, out: DeviceBuf, state: DeviceBuf, x: DeviceBuf, weight: DeviceBuf,
        dyn_taps: Option<DeviceBuf>, dim: usize, head_dim: usize, rows: usize, dyn_stride: usize,
        hist: Option<DeviceBuf>, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut e) =
            (self.dev_ptr(out)?, self.dev_ptr(state)?, self.dev_ptr(x)?, self.dev_ptr(weight)?, self.opt_dev_ptr(dyn_taps)?);
        let (mut di, mut hd, mut m, mut ds) = (dim as u32, head_dim as u32, rows as u32, dyn_stride as u32);
        let mut hi = self.opt_dev_ptr(hist)?;
        let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut d), p(&mut e), p(&mut di), p(&mut hd), p(&mut m), p(&mut ds), p(&mut hi)];
        // One block per 256 channels and 16 rows (ST_SCONV_ROWS in the kernel).
        self.launch(self.kernels.sconv_k4_rows_f32, (di.div_ceil(256), m.div_ceil(16), 1), 256, &mut args, stream, "launch(sconv_k4_rows)")
    }

    fn kv_store_fp8_rows(&self, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf,
        v_scales: DeviceBuf, k_in: DeviceBuf, v_in: DeviceBuf, n_kv_heads: usize, max_seq: usize,
        head_dim: usize, pos0: usize, rows: usize, is_local: bool, page_table: Option<DeviceBuf>,
        v_q4: bool, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut e, mut f) = (self.dev_ptr(k_cache)?, self.dev_ptr(k_scales)?,
            self.dev_ptr(v_cache)?, self.dev_ptr(v_scales)?, self.dev_ptr(k_in)?, self.dev_ptr(v_in)?);
        let (mut nkv, mut ms, mut hd, mut p0, mut loc, mut vq4) = (n_kv_heads as u32, max_seq as u32, head_dim as u32, pos0 as u32, is_local as u32, v_q4 as u32);
        let mut pt = self.opt_dev_ptr(page_table)?;
        let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut d), p(&mut e), p(&mut f), p(&mut nkv), p(&mut ms), p(&mut hd), p(&mut p0), p(&mut loc), p(&mut pt), p(&mut vq4)];
        self.launch(self.kernels.kv_store_fp8_rows, (nkv, rows as u32, 1), hd, &mut args, stream, "launch(kv_store_fp8_rows)")
    }

    fn attn_prefill_fp8(&self, out: DeviceBuf, q: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf,
        v_cache: DeviceBuf, v_scales: DeviceBuf, rel_table: Option<DeviceBuf>, sinks: Option<DeviceBuf>,
        pp: PrefillAttnParams, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h) = (self.dev_ptr(out)?, self.dev_ptr(q)?,
            self.dev_ptr(k_cache)?, self.dev_ptr(k_scales)?, self.dev_ptr(v_cache)?, self.dev_ptr(v_scales)?,
            self.opt_dev_ptr(rel_table)?, self.opt_dev_ptr(sinks)?);
        let (mut nq, mut nkv, mut ms, mut win, mut p0, mut re, mut isd, mut vq4) = (pp.n_q_heads as u32, pp.n_kv_heads as u32,
            pp.max_seq as u32, pp.window as u32, pp.pos0 as u32, pp.rel_extent as u32, pp.inv_sqrt_d, pp.v_q4 as u32);
        let mut pt = self.opt_dev_ptr(pp.page_table)?;
        if std::env::var_os("SMALLTIDE_ATTN_SCALAR").is_none() && pp.n_q_heads % pp.n_kv_heads == 0 {
            let mut rows = pp.rows as u32;
            let nqv = rows * (nq / nkv);
            if let Some(vt) = pp.v_tiles {
                // Pre-decode the V tiles of every key the rows can see, then attend reading them.
                let lo0 = if pp.window != 0 && pp.pos0 + 1 > pp.window { pp.pos0 + 1 - pp.window } else { 0 };
                let (mut key_lo, mut key_hi) = ((lo0 & !15) as u32, (pp.pos0 + pp.rows - 1) as u32);
                let n_tiles = (key_hi - key_lo) / 16 + 1;
                let mut vtp = self.dev_ptr(vt)?;
                let mut targs = [p(&mut vtp), p(&mut e), p(&mut f), p(&mut nkv), p(&mut ms), p(&mut win), p(&mut key_lo), p(&mut key_hi), p(&mut pt), p(&mut vq4)];
                self.launch(self.kernels.kv_v_tiles_f16, (nkv, n_tiles, 1), 128, &mut targs, stream, "launch(kv_v_tiles_f16)")?;
                let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut d), p(&mut e), p(&mut f), p(&mut g), p(&mut h),
                    p(&mut nq), p(&mut nkv), p(&mut ms), p(&mut win), p(&mut p0), p(&mut re), p(&mut isd), p(&mut rows), p(&mut pt), p(&mut vq4), p(&mut vtp)];
                return self.launch(self.kernels.attn_prefill_wmma_vt, (nkv, nqv.div_ceil(16), 1), 128, &mut args, stream, "launch(attn_prefill_wmma_vt)");
            }
            let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut d), p(&mut e), p(&mut f), p(&mut g), p(&mut h),
                p(&mut nq), p(&mut nkv), p(&mut ms), p(&mut win), p(&mut p0), p(&mut re), p(&mut isd), p(&mut rows), p(&mut pt), p(&mut vq4)];
            return self.launch(self.kernels.attn_prefill_wmma, (nkv, nqv.div_ceil(16), 1), 128, &mut args, stream, "launch(attn_prefill_wmma)");
        }
        let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut d), p(&mut e), p(&mut f), p(&mut g), p(&mut h),
            p(&mut nq), p(&mut nkv), p(&mut ms), p(&mut win), p(&mut p0), p(&mut re), p(&mut isd), p(&mut pt), p(&mut vq4)];
        self.launch(self.kernels.attn_prefill_fp8, (nkv, pp.rows as u32, 1), 128, &mut args, stream, "launch(attn_prefill_fp8)")
    }

    fn router_topk8_rows(&self, route: DeviceBuf, logits: DeviceBuf, bias: Option<DeviceBuf>,
        route_scale: f32, rows: usize, row_stride_words: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c) = (self.dev_ptr(route)?, self.dev_ptr(logits)?, self.opt_dev_ptr(bias)?);
        let (mut rs, mut st) = (route_scale, row_stride_words as u32);
        let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut rs), p(&mut st)];
        self.launch(self.kernels.router_topk8_rows, (rows as u32, 1, 1), 128, &mut args, stream, "launch(router_topk8_rows)")
    }

    fn loop_control_prep_rows(&self, out: DeviceBuf, cur: DeviceBuf, msg: DeviceBuf, hidden: usize,
        eps: f32, rows: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c) = (self.dev_ptr(out)?, self.dev_ptr(cur)?, self.dev_ptr(msg)?);
        let (mut h, mut e) = (hidden as u32, eps);
        let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut h), p(&mut e)];
        let threads = if rows == 1 { 1024 } else { 256 };
        self.launch(self.kernels.loop_control_prep_rows_f32, (2, rows as u32, 1), threads, &mut args, stream, "launch(loop_control_prep_rows)")
    }

    fn moe_grouped(&self, out: DeviceBuf, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, route: DeviceBuf,
        pool: DeviceBuf, desc: DeviceBuf, gp: GroupedMoeParams, reduce: bool, stream: Stream) -> Result<()> {
        if gp.n_work > 0 {
            let work = desc.slice(0, gp.n_work * 16);
            let pairs = desc.slice(gp.pairs_offset_bytes, desc.size_bytes - gp.pairs_offset_bytes);
            let (mut a, mut b, mut c, mut d, mut e) =
                (self.dev_ptr(mid)?, self.dev_ptr(x)?, self.dev_ptr(pool)?, self.dev_ptr(work)?, self.dev_ptr(pairs)?);
            let (mut st, mut h, mut i, mut gc, mut uc) = (gp.expert_stride_bytes as u64, gp.hidden_size as u32, gp.intermediate_size as u32, 4.0f32, 25.0f32);
            let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut d), p(&mut e), p(&mut st), p(&mut h), p(&mut i), p(&mut gc), p(&mut uc)];
            let wmma = std::env::var_os("SMALLTIDE_MOE_SCALAR").is_none();
            let v1 = std::env::var_os("SMALLTIDE_MOE_WMMA1").is_some();
            if wmma && !v1 {
                // x -> f16 once into `out` (free until the final reduce), f16 `mid`.
                let n = (gp.rows * gp.hidden_size) as u32;
                let (mut xo, mut xi, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(x)?, n);
                let mut cargs = [p(&mut xo), p(&mut xi), p(&mut nn)];
                self.launch(self.kernels.f32_to_f16, (n.div_ceil(1024), 1, 1), 256, &mut cargs, stream, "launch(f32_to_f16)")?;
                let mut x16 = self.dev_ptr(out)?;
                let mut args = [p(&mut a), p(&mut x16), p(&mut c), p(&mut d), p(&mut e), p(&mut st), p(&mut h), p(&mut i), p(&mut gc), p(&mut uc)];
                let use_m64 = std::env::var_os("SMALLTIDE_MOE_M16").is_none();
                let (k_w13, n_w13, k_w2, n_w2) = if use_m64 {
                    (self.kernels.moe_w13_grouped_wmma_m64, "launch(moe_w13_grouped_wmma_m64)", self.kernels.moe_w2_grouped_wmma_m64, "launch(moe_w2_grouped_wmma_m64)")
                } else {
                    (self.kernels.moe_w13_grouped_wmma2, "launch(moe_w13_grouped_wmma2)", self.kernels.moe_w2_grouped_wmma2, "launch(moe_w2_grouped_wmma2)")
                };
                self.launch(k_w13, (gp.n_work as u32, (2 * i).div_ceil(128), 1), 256, &mut args, stream, n_w13)?;
                let (mut a2, mut bm, mut c2, mut d2, mut e2, mut f2) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?, self.dev_ptr(pool)?,
                    self.dev_ptr(work)?, self.dev_ptr(pairs)?, self.dev_ptr(route)?);
                let mut args = [p(&mut a2), p(&mut bm), p(&mut c2), p(&mut d2), p(&mut e2), p(&mut f2), p(&mut st), p(&mut h), p(&mut i)];
                self.launch(k_w2, (gp.n_work as u32, h.div_ceil(128), 1), 256, &mut args, stream, n_w2)?;
                if reduce {
                    self.moe_reduce_rows(out, tmp, gp.hidden_size, gp.rows, stream)?;
                }
                return Ok(());
            }
            if wmma {
                self.launch(self.kernels.moe_w13_grouped_wmma, (gp.n_work as u32, (2 * i).div_ceil(128), 1), 256, &mut args, stream, "launch(moe_w13_grouped_wmma)")?;
            } else {
                self.launch(self.kernels.moe_w13_grouped, (gp.n_work as u32, i.div_ceil(64), 1), 256, &mut args, stream, "launch(moe_w13_grouped)")?;
            }
            let (mut a, mut b, mut c, mut d, mut e, mut f) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?, self.dev_ptr(pool)?,
                self.dev_ptr(work)?, self.dev_ptr(pairs)?, self.dev_ptr(route)?);
            let mut args = [p(&mut a), p(&mut b), p(&mut c), p(&mut d), p(&mut e), p(&mut f), p(&mut st), p(&mut h), p(&mut i)];
            if wmma {
                self.launch(self.kernels.moe_w2_grouped_wmma, (gp.n_work as u32, h.div_ceil(128), 1), 256, &mut args, stream, "launch(moe_w2_grouped_wmma)")?;
            } else {
                self.launch(self.kernels.moe_w2_grouped, (gp.n_work as u32, h.div_ceil(64), 1), 256, &mut args, stream, "launch(moe_w2_grouped)")?;
            }
        }
        if reduce {
            self.moe_reduce_rows(out, tmp, gp.hidden_size, gp.rows, stream)?;
        }
        Ok(())
    }

    fn moe_decode_experts(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, pool: DeviceBuf,
        slot_table: DeviceBuf, topk_ids: DeviceBuf, mp: MoeDispatchParams, stream: Stream) -> Result<()> {
        let (mut a, mut bx, mut c, mut d, mut e) =
            (self.dev_ptr(mid)?, self.dev_ptr(x)?, self.dev_ptr(pool)?, self.dev_ptr(slot_table)?, self.dev_ptr(topk_ids)?);
        let (mut st, mut h, mut i, mut gc, mut uc) =
            (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 4.0f32, 25.0f32);
        let k = mp.top_k as u32;
        let mut args = [p(&mut a), p(&mut bx), p(&mut c), p(&mut d), p(&mut e), p(&mut st), p(&mut h), p(&mut i), p(&mut gc), p(&mut uc)];
        let v2 = std::env::var_os("SMALLTIDE_MOE_V3").is_none();
        if v2 {
            self.launch(self.kernels.moe_w13_decode, (i.div_ceil(8), k, 1), 256, &mut args, stream, "launch(moe_w13_decode)")?;
        } else {
            self.launch(self.kernels.moe_w13_decode3, (i.div_ceil(32), k, 1), 256, &mut args, stream, "launch(moe_w13_decode3)")?;
        }
        let (mut a, mut bm) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?);
        let mut args = [p(&mut a), p(&mut bm), p(&mut c), p(&mut d), p(&mut e), p(&mut st), p(&mut h), p(&mut i)];
        if v2 {
            self.launch(self.kernels.moe_w2_decode, (h.div_ceil(8), k, 1), 256, &mut args, stream, "launch(moe_w2_decode)")
        } else {
            self.launch(self.kernels.moe_w2_decode3, (h.div_ceil(32), k, 1), 256, &mut args, stream, "launch(moe_w2_decode3)")
        }
    }

    fn moe_decode_rows(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, pool: DeviceBuf,
        slot_table: DeviceBuf, route: DeviceBuf, rows: usize, mp: MoeDispatchParams, stream: Stream) -> Result<()> {
        if rows == 0 || rows > 8 {
            return Err(SmallTideError::Backend { backend: "hip", message: format!("moe_decode_rows: {rows} rows (1..=8)") });
        }
        let (mut a, mut bx, mut c, mut d, mut e) =
            (self.dev_ptr(mid)?, self.dev_ptr(x)?, self.dev_ptr(pool)?, self.dev_ptr(slot_table)?, self.dev_ptr(route)?);
        let mut nr = rows as u32;
        let (mut st, mut h, mut i, mut gc, mut uc) =
            (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 4.0f32, 25.0f32);
        let pairs = nr * 8;
        let mut args = [p(&mut a), p(&mut bx), p(&mut c), p(&mut d), p(&mut e), p(&mut nr), p(&mut st), p(&mut h), p(&mut i), p(&mut gc), p(&mut uc)];
        self.launch(self.kernels.moe_w13_rows, (i.div_ceil(8), pairs, 1), 256, &mut args, stream, "launch(moe_w13_rows)")?;
        let (mut a, mut bm) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?);
        let mut args = [p(&mut a), p(&mut bm), p(&mut c), p(&mut d), p(&mut e), p(&mut nr), p(&mut st), p(&mut h), p(&mut i)];
        self.launch(self.kernels.moe_w2_rows, (h.div_ceil(8), pairs, 1), 256, &mut args, stream, "launch(moe_w2_rows)")
    }

    fn moe_decode_post(&self, out: DeviceBuf, tmp: DeviceBuf, slot_table: DeviceBuf, topk_ids: DeviceBuf,
        topk_weights: DeviceBuf, top_k: usize, sconv: Option<(DeviceBuf, DeviceBuf, DeviceBuf)>,
        hidden: usize, stream: Stream) -> Result<()> {
        let (mut a, mut bt, mut c, mut d, mut e) = (self.dev_ptr(out)?, self.dev_ptr(tmp)?, self.dev_ptr(slot_table)?,
            self.dev_ptr(topk_ids)?, self.dev_ptr(topk_weights)?);
        let (mut f, mut g, mut r) = match sconv {
            Some((state, w, residual)) => (self.dev_ptr(state)?, self.dev_ptr(w)?, self.dev_ptr(residual)?),
            None => (ptr::null_mut(), ptr::null_mut(), ptr::null_mut()),
        };
        let (mut k, mut h) = (top_k as u32, hidden as u32);
        let mut args = [p(&mut a), p(&mut bt), p(&mut c), p(&mut d), p(&mut e), p(&mut k), p(&mut f), p(&mut g), p(&mut r), p(&mut h)];
        self.launch(self.kernels.moe_post_decode, (h.div_ceil(256), 1, 1), 256, &mut args, stream, "launch(moe_post_decode)")
    }

    fn attn_prep_decode(&self, pp: AttnPrepParams, stream: Stream) -> Result<()> {
        #[repr(C)]
        struct ArgsC {
            q: *mut c_void,
            r: *mut c_void,
            k_raw: *mut c_void,
            v_raw: *mut c_void,
            k_dyn: *mut c_void,
            v_dyn: *mut c_void,
            sconv_k: *mut c_void,
            sconv_v: *mut c_void,
            k_w: *mut c_void,
            v_w: *mut c_void,
            q_scale: *mut c_void,
            r_scale: *mut c_void,
            rel_proj: *mut c_void,
            rel_table: *mut c_void,
            k_cache: *mut c_void,
            k_scales: *mut c_void,
            v_cache: *mut c_void,
            v_scales: *mut c_void,
            n_q: u32,
            n_kv: u32,
            max_seq: u32,
            slot: u32,
            rel_extent: u32,
            qk_thr: f32,
            rel_thr: f32,
            tau: f32,
            eps: f32,
            page_table: *mut c_void,
            v_q4: u32,
        }
        if pp.n_q_heads == 0 || pp.n_kv_heads == 0 {
            return Err(SmallTideError::Backend { backend: "hip", message: "attn_prep_decode: bad head counts".into() });
        }
        let mut a = ArgsC {
            q: self.dev_ptr(pp.q)?,
            r: self.dev_ptr(pp.r)?,
            k_raw: self.dev_ptr(pp.k_raw)?,
            v_raw: self.dev_ptr(pp.v_raw)?,
            k_dyn: self.opt_dev_ptr(pp.k_dyn)?,
            v_dyn: self.opt_dev_ptr(pp.v_dyn)?,
            sconv_k: self.dev_ptr(pp.sconv_k)?,
            sconv_v: self.dev_ptr(pp.sconv_v)?,
            k_w: self.dev_ptr(pp.k_w)?,
            v_w: self.dev_ptr(pp.v_w)?,
            q_scale: self.dev_ptr(pp.q_scale)?,
            r_scale: self.dev_ptr(pp.r_scale)?,
            rel_proj: self.dev_ptr(pp.rel_proj)?,
            rel_table: self.dev_ptr(pp.rel_table)?,
            k_cache: self.dev_ptr(pp.k_cache)?,
            k_scales: self.dev_ptr(pp.k_scales)?,
            v_cache: self.dev_ptr(pp.v_cache)?,
            v_scales: self.dev_ptr(pp.v_scales)?,
            n_q: pp.n_q_heads as u32,
            n_kv: pp.n_kv_heads as u32,
            max_seq: pp.max_seq as u32,
            slot: pp.slot as u32,
            rel_extent: pp.rel_extent as u32,
            qk_thr: pp.qk_threshold,
            rel_thr: pp.rel_threshold,
            tau: pp.tau,
            eps: pp.eps,
            page_table: self.opt_dev_ptr(pp.page_table)?,
            v_q4: pp.v_q4 as u32,
        };
        let blocks = (pp.n_kv_heads + 2 * pp.n_q_heads) as u32;
        let mut args = [p(&mut a)];
        self.launch(self.kernels.attn_prep_decode, (blocks, 1, 1), 128, &mut args, stream, "launch(attn_prep_decode)")
    }

    fn attn_prep_rows(&self, pp: AttnPrepParams, hist: Option<(DeviceBuf, DeviceBuf)>, pos0: usize, is_local: bool,
        rows: usize, tau: Option<(f32, f32)>, stream: Stream) -> Result<()> {
        #[repr(C)]
        struct ExtC {
            hist_k: *mut c_void,
            hist_v: *mut c_void,
            pos0: u32,
            is_local: u32,
            rows: u32,
            tau_alpha: f32,
            tau_floor: f32,
        }
        #[repr(C)]
        struct ArgsC {
            q: *mut c_void,
            r: *mut c_void,
            k_raw: *mut c_void,
            v_raw: *mut c_void,
            k_dyn: *mut c_void,
            v_dyn: *mut c_void,
            sconv_k: *mut c_void,
            sconv_v: *mut c_void,
            k_w: *mut c_void,
            v_w: *mut c_void,
            q_scale: *mut c_void,
            r_scale: *mut c_void,
            rel_proj: *mut c_void,
            rel_table: *mut c_void,
            k_cache: *mut c_void,
            k_scales: *mut c_void,
            v_cache: *mut c_void,
            v_scales: *mut c_void,
            n_q: u32,
            n_kv: u32,
            max_seq: u32,
            slot: u32,
            rel_extent: u32,
            qk_thr: f32,
            rel_thr: f32,
            tau: f32,
            eps: f32,
            page_table: *mut c_void,
            v_q4: u32,
        }
        if pp.n_q_heads == 0 || pp.n_kv_heads == 0 {
            return Err(SmallTideError::Backend { backend: "hip", message: "attn_prep_decode: bad head counts".into() });
        }
        let mut a = ArgsC {
            q: self.dev_ptr(pp.q)?,
            r: self.dev_ptr(pp.r)?,
            k_raw: self.dev_ptr(pp.k_raw)?,
            v_raw: self.dev_ptr(pp.v_raw)?,
            k_dyn: self.opt_dev_ptr(pp.k_dyn)?,
            v_dyn: self.opt_dev_ptr(pp.v_dyn)?,
            sconv_k: self.dev_ptr(pp.sconv_k)?,
            sconv_v: self.dev_ptr(pp.sconv_v)?,
            k_w: self.dev_ptr(pp.k_w)?,
            v_w: self.dev_ptr(pp.v_w)?,
            q_scale: self.dev_ptr(pp.q_scale)?,
            r_scale: self.dev_ptr(pp.r_scale)?,
            rel_proj: self.dev_ptr(pp.rel_proj)?,
            rel_table: self.dev_ptr(pp.rel_table)?,
            k_cache: self.dev_ptr(pp.k_cache)?,
            k_scales: self.dev_ptr(pp.k_scales)?,
            v_cache: self.dev_ptr(pp.v_cache)?,
            v_scales: self.dev_ptr(pp.v_scales)?,
            n_q: pp.n_q_heads as u32,
            n_kv: pp.n_kv_heads as u32,
            max_seq: pp.max_seq as u32,
            slot: pp.slot as u32,
            rel_extent: pp.rel_extent as u32,
            qk_thr: pp.qk_threshold,
            rel_thr: pp.rel_threshold,
            tau: pp.tau,
            eps: pp.eps,
            page_table: self.opt_dev_ptr(pp.page_table)?,
            v_q4: pp.v_q4 as u32,
        };
        let (ta, tf) = tau.unwrap_or((0.0, 1.0));
        let mut e = ExtC {
            hist_k: match hist { Some((k, _)) => self.dev_ptr(k)?, None => std::ptr::null_mut() },
            hist_v: match hist { Some((_, v)) => self.dev_ptr(v)?, None => std::ptr::null_mut() },
            pos0: pos0 as u32,
            is_local: is_local as u32,
            rows: rows as u32,
            tau_alpha: ta,
            tau_floor: tf,
        };
        let blocks = (pp.n_kv_heads + 2 * pp.n_q_heads * rows) as u32;
        let mut args = [p(&mut a), p(&mut e)];
        self.launch(self.kernels.attn_prep_rows, (blocks, 1, 1), 128, &mut args, stream, "launch(attn_prep_rows)")
    }

    fn fused_mix_decode(&self, pp: FusedMixParams, stream: Stream) -> Result<()> {
        #[repr(C)]
        struct ArgsC {
            cur: *mut c_void,
            o_raw: *mut c_void,
            sconv_state: *mut c_void,
            sconv_w: *mut c_void,
            residual: *mut c_void,
            blocks: *mut c_void,
            copy_out: *mut c_void,
            queries: *mut c_void,
            mix_out: *mut c_void,
            norm_w0: *mut c_void,
            norm_w1: *mut c_void,
            norm_w2: *mut c_void,
            norm_out: *mut c_void,
            nb: u32,
            boundary: u32,
            nq: u32,
            hidden: u32,
            eps: f32,
        }
        if pp.hidden > 3 * 1024 || pp.nq == 0 || pp.nq > 3 || pp.nb + 1 >= 16 {
            return Err(SmallTideError::Backend {
                backend: "hip",
                message: format!("fused_mix_decode: unsupported hidden={} nq={} nb={}", pp.hidden, pp.nq, pp.nb),
            });
        }
        let (o_raw, st, w) = match pp.sconv {
            Some((x, st, w)) => (Some(x), Some(st), Some(w)),
            None => (None, None, None),
        };
        let nw = if pp.norm_w[0].is_some() { pp.norm_w } else { [None; 3] };
        let mut a = ArgsC {
            cur: self.dev_ptr(pp.cur)?,
            o_raw: self.opt_dev_ptr(o_raw)?,
            sconv_state: self.opt_dev_ptr(st)?,
            sconv_w: self.opt_dev_ptr(w)?,
            residual: self.dev_ptr(pp.residual)?,
            blocks: self.dev_ptr(pp.blocks)?,
            copy_out: self.opt_dev_ptr(pp.copy_out)?,
            queries: self.opt_dev_ptr(pp.queries)?,
            mix_out: self.opt_dev_ptr(pp.mix_out)?,
            norm_w0: self.opt_dev_ptr(nw[0])?,
            norm_w1: self.opt_dev_ptr(nw[1])?,
            norm_w2: self.opt_dev_ptr(nw[2])?,
            norm_out: self.dev_ptr(pp.norm_out)?,
            nb: pp.nb as u32,
            boundary: pp.boundary as u32,
            nq: pp.nq as u32,
            hidden: pp.hidden as u32,
            eps: pp.eps,
        };
        let mut args = [p(&mut a)];
        self.launch(self.kernels.fused_mix_decode, (1, 1, 1), 1024, &mut args, stream, "launch(fused_mix_decode)")
    }

    fn gemv_multi_rows(&self, segs: &[GemvSegment], rows: usize, stream: Stream) -> Result<()> {
        if rows == 0 {
            return Err(SmallTideError::Backend { backend: "hip", message: format!("gemv_multi_rows: {rows} rows") });
        }
        let no_wmma = std::env::var_os("SMALLTIDE_NO_WMMA_MULTI").is_some();
        let all_wmma = rows >= 2
            && !no_wmma
            && (segs.iter().all(|sg| !sg.is_bf16 && sg.row_scales.is_some() && sg.n_rows % 16 == 0 && sg.k_cols % 32 == 0)
                || segs.iter().all(|sg| sg.is_bf16 && sg.n_rows % 16 == 0 && sg.k_cols % 32 == 0));
        let tile = if all_wmma { 64 } else { 8 };
        if rows <= tile {
            return self.gemv_multi_impl(segs, Some(rows as u32), stream);
        }
        let mut off = 0usize;
        while off < rows {
            let take = (rows - off).min(tile);
            let sliced: Vec<GemvSegment> = segs
                .iter()
                .map(|sg| GemvSegment {
                    w: sg.w,
                    row_scales: sg.row_scales,
                    x: sg.x.slice(off * sg.k_cols * 4, take * sg.k_cols * 4),
                    y: sg.y.slice(off * sg.n_rows * 4, take * sg.n_rows * 4),
                    n_rows: sg.n_rows,
                    k_cols: sg.k_cols,
                    is_bf16: sg.is_bf16,
                })
                .collect();
            self.gemv_multi_impl(&sliced, Some(take as u32), stream)?;
            off += take;
        }
        Ok(())
    }

    fn gemv_multi(&self, segs: &[GemvSegment], stream: Stream) -> Result<()> {
        self.gemv_multi_impl(segs, None, stream)
    }



    fn moe_reduce_rows(&self, out: DeviceBuf, tmp: DeviceBuf, hidden: usize, rows: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b) = (self.dev_ptr(out)?, self.dev_ptr(tmp)?);
        let mut h = hidden as u32;
        let mut args = [p(&mut a), p(&mut b), p(&mut h)];
        self.launch(self.kernels.moe_reduce_rows, (h.div_ceil(256), rows as u32, 1), 256, &mut args, stream, "launch(moe_reduce_rows)")
    }

    // ---- Qwen4-35B-A3B (`qwen4_ops.hip`) ----

    fn qwen4_rmsnorm_1plus(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        weight: DeviceBuf,
        rows: usize,
        groups: usize,
        group_size: usize,
        weight_per_group: bool,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || groups == 0 {
            return Ok(());
        }
        let (mut po, mut px, mut pw) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(weight)?);
        let (mut r, mut g, mut gs, mut wpg, mut ep) = (
            rows as u32,
            groups as u32,
            group_size as u32,
            if weight_per_group { 1u32 } else { 0u32 },
            eps,
        );
        let block = if group_size <= 256 { 64u32 } else { 256u32 };
        let mut args = [p(&mut po), p(&mut px), p(&mut pw), p(&mut r), p(&mut g), p(&mut gs), p(&mut wpg), p(&mut ep)];
        self.launch(self.kernels.qwen4_rmsnorm_1plus_f32, (g, r, 1), block, &mut args, stream, "launch(qwen4_rmsnorm_1plus)")
    }

    fn qwen4_repeat_hc(
        &self,
        out: DeviceBuf,
        emb: DeviceBuf,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut po, mut pe) = (self.dev_ptr(out)?, self.dev_ptr(emb)?);
        let (mut r, mut c, mut h) = (rows as u32, hc_count as u32, hidden as u32);
        let mut args = [p(&mut po), p(&mut pe), p(&mut r), p(&mut c), p(&mut h)];
        self.launch(self.kernels.qwen4_repeat_hc_f32, ((h >> 2).div_ceil(256), r, 1), 256, &mut args, stream, "launch(qwen4_repeat_hc)")
    }

    fn qwen4_scale_silu(&self, x: DeviceBuf, scale: f32, n: usize, stream: Stream) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let (mut px, mut sc, mut nn) = (self.dev_ptr(x)?, scale, n as u32);
        let mut args = [p(&mut px), p(&mut sc), p(&mut nn)];
        self.launch(self.kernels.qwen4_scale_silu_f32, (nn.div_ceil(256), 1, 1), 256, &mut args, stream, "launch(qwen4_scale_silu)")
    }

    fn qwen4_hc_mix_reduce(
        &self,
        out: DeviceBuf,
        w_up: DeviceBuf,
        h_norm: DeviceBuf,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut po, mut pwu, mut phn) = (self.dev_ptr(out)?, self.dev_ptr(w_up)?, self.dev_ptr(h_norm)?);
        let (mut r, mut c, mut h) = (rows as u32, hc_count as u32, hidden as u32);
        let mut args = [p(&mut po), p(&mut pwu), p(&mut phn), p(&mut r), p(&mut c), p(&mut h)];
        self.launch(self.kernels.qwen4_hc_mix_reduce_f32, ((h >> 2).div_ceil(256), r, 1), 256, &mut args, stream, "launch(qwen4_hc_mix_reduce)")
    }

    fn qwen4_hc_inject(
        &self,
        hyper: DeviceBuf,
        y: DeviceBuf,
        inj_raw: DeviceBuf,
        next_norm: Option<(DeviceBuf, DeviceBuf, f32)>,
        shared_add: Option<(DeviceBuf, DeviceBuf)>,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut ph, mut py, mut pi) = (self.dev_ptr(hyper)?, self.dev_ptr(y)?, self.dev_ptr(inj_raw)?);
        let (mut pno, mut pnw, mut ep) = match next_norm {
            Some((no, nw, eps)) => (self.dev_ptr(no)?, self.dev_ptr(nw)?, eps),
            None => (ptr::null_mut(), ptr::null_mut(), 1e-6f32),
        };
        let (mut psho, mut pshg) = match shared_add {
            Some((so, sg)) => (self.dev_ptr(so)?, self.dev_ptr(sg)?),
            None => (ptr::null_mut(), ptr::null_mut()),
        };
        let (mut r, mut c, mut h) = (rows as u32, hc_count as u32, hidden as u32);
        let mut args = [
            p(&mut ph),
            p(&mut py),
            p(&mut pi),
            p(&mut pno),
            p(&mut pnw),
            p(&mut psho),
            p(&mut pshg),
            p(&mut r),
            p(&mut c),
            p(&mut h),
            p(&mut ep),
        ];
        self.launch(self.kernels.qwen4_hc_inject_f32, (c, r, 1), 256, &mut args, stream, "launch(qwen4_hc_inject)")
    }

    fn qwen4_ple_gate(
        &self,
        gv_out: DeviceBuf,
        key_normed: DeviceBuf,
        query_normed: DeviceBuf,
        value: DeviceBuf,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pgv, mut pk, mut pq, mut pv) = (
            self.dev_ptr(gv_out)?,
            self.dev_ptr(key_normed)?,
            self.dev_ptr(query_normed)?,
            self.dev_ptr(value)?,
        );
        let (mut r, mut c, mut h) = (rows as u32, hc_count as u32, hidden as u32);
        let mut args = [p(&mut pgv), p(&mut pk), p(&mut pq), p(&mut pv), p(&mut r), p(&mut c), p(&mut h)];
        self.launch(self.kernels.qwen4_ple_gate_f32, (c, r, 1), 256, &mut args, stream, "launch(qwen4_ple_gate)")
    }

    fn qwen4_ple_conv_add(
        &self,
        hyper: DeviceBuf,
        state: DeviceBuf,
        gv: DeviceBuf,
        gv_norm: DeviceBuf,
        weight: DeviceBuf,
        hist: Option<DeviceBuf>,
        dim: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut ph, mut pst, mut pgv, mut pgvn, mut pw, mut phist) = (
            self.dev_ptr(hyper)?,
            self.dev_ptr(state)?,
            self.dev_ptr(gv)?,
            self.dev_ptr(gv_norm)?,
            self.dev_ptr(weight)?,
            self.opt_dev_ptr(hist)?,
        );
        let (mut d, mut r) = (dim as u32, rows as u32);
        let mut args = [p(&mut ph), p(&mut pst), p(&mut pgv), p(&mut pgvn), p(&mut pw), p(&mut phist), p(&mut d), p(&mut r)];
        self.launch(self.kernels.qwen4_ple_conv_add_f32, (d.div_ceil(256), 1, 1), 256, &mut args, stream, "launch(qwen4_ple_conv_add)")
    }

    fn qwen4_gdn_conv1d_silu(
        &self,
        out: DeviceBuf,
        state: DeviceBuf,
        x: DeviceBuf,
        weight: DeviceBuf,
        hist: Option<DeviceBuf>,
        dim: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut po, mut pst, mut px, mut pw, mut phist) = (
            self.dev_ptr(out)?,
            self.dev_ptr(state)?,
            self.dev_ptr(x)?,
            self.dev_ptr(weight)?,
            self.opt_dev_ptr(hist)?,
        );
        let (mut d, mut r) = (dim as u32, rows as u32);
        if po != px && rows >= 128 && hist.is_none() {
            let mut pargs = [p(&mut po), p(&mut pst), p(&mut px), p(&mut pw), p(&mut d), p(&mut r)];
            self.launch(
                self.kernels.qwen4_gdn_conv1d_silu_prefill_f32,
                (d.div_ceil(256), r.div_ceil(64), 1),
                256,
                &mut pargs,
                stream,
                "launch(qwen4_gdn_conv1d_silu_prefill)",
            )?;
            let tail_elems = 3 * dim;
            let tail_off = (rows - 3) * dim * 4;
            return self.vec_copy(state, x.slice(tail_off, tail_elems * 4), tail_elems, stream);
        }
        let mut args = [p(&mut po), p(&mut pst), p(&mut px), p(&mut pw), p(&mut phist), p(&mut d), p(&mut r)];
        self.launch(self.kernels.qwen4_gdn_conv1d_silu_f32, (d.div_ceil(256), 1, 1), 256, &mut args, stream, "launch(qwen4_gdn_conv1d_silu)")
    }

    fn qwen4_gdn_gate(
        &self,
        beta_out: DeviceBuf,
        g_out: DeviceBuf,
        a_raw: DeviceBuf,
        b_raw: DeviceBuf,
        a_log: DeviceBuf,
        dt_bias: DeviceBuf,
        num_v_heads: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pb, mut pg, mut pa, mut pbr, mut pal, mut pdt) = (
            self.dev_ptr(beta_out)?,
            self.dev_ptr(g_out)?,
            self.dev_ptr(a_raw)?,
            self.dev_ptr(b_raw)?,
            self.dev_ptr(a_log)?,
            self.dev_ptr(dt_bias)?,
        );
        let (mut nv, mut r) = (num_v_heads as u32, rows as u32);
        let mut args = [p(&mut pb), p(&mut pg), p(&mut pa), p(&mut pbr), p(&mut pal), p(&mut pdt), p(&mut nv), p(&mut r)];
        self.launch(self.kernels.qwen4_gdn_gate_f32, ((nv * r).div_ceil(256), 1, 1), 256, &mut args, stream, "launch(qwen4_gdn_gate)")
    }

    fn qwen4_gdn_recurrent(
        &self,
        out: DeviceBuf,
        state_out: DeviceBuf,
        state_in: DeviceBuf,
        qkv_conv: DeviceBuf,
        beta: DeviceBuf,
        g: DeviceBuf,
        num_k_heads: usize,
        num_v_heads: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut po, mut pso, mut psi, mut pqkv, mut pb, mut pg) = (
            self.dev_ptr(out)?,
            self.dev_ptr(state_out)?,
            self.dev_ptr(state_in)?,
            self.dev_ptr(qkv_conv)?,
            self.dev_ptr(beta)?,
            self.dev_ptr(g)?,
        );
        let (mut nk, mut nv, mut r) = (num_k_heads as u32, num_v_heads as u32, rows as u32);
        let mut args = [p(&mut po), p(&mut pso), p(&mut psi), p(&mut pqkv), p(&mut pb), p(&mut pg), p(&mut nk), p(&mut nv), p(&mut r)];
        self.launch(self.kernels.qwen4_gdn_recurrent_f32, (nv, 8, 1), 128, &mut args, stream, "launch(qwen4_gdn_recurrent)")
    }

    fn qwen4_rmsnorm_gated(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        z: DeviceBuf,
        weight: DeviceBuf,
        num_v_heads: usize,
        rows: usize,
        eps: f32,
        use_silu: bool,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut po, mut px, mut pz, mut pw) = (
            self.dev_ptr(out)?,
            self.dev_ptr(x)?,
            self.dev_ptr(z)?,
            self.dev_ptr(weight)?,
        );
        let (mut nv, mut r, mut ep, mut us) = (num_v_heads as u32, rows as u32, eps, if use_silu { 1u32 } else { 0u32 });
        let mut args = [p(&mut po), p(&mut px), p(&mut pz), p(&mut pw), p(&mut nv), p(&mut r), p(&mut ep), p(&mut us)];
        self.launch(self.kernels.qwen4_rmsnorm_gated_f32, (nv, r, 1), 32, &mut args, stream, "launch(qwen4_rmsnorm_gated)")
    }

    fn qwen4_qsa_prep(
        &self,
        q_out: DeviceBuf,
        gate_out: DeviceBuf,
        k_cache: DeviceBuf,
        k_scales: DeviceBuf,
        v_cache: DeviceBuf,
        v_scales: DeviceBuf,
        qg_in: DeviceBuf,
        k_in: DeviceBuf,
        v_in: DeviceBuf,
        q_norm_w: DeviceBuf,
        k_norm_w: DeviceBuf,
        page_table: DeviceBuf,
        n_q_heads: usize,
        n_kv_heads: usize,
        pos0: usize,
        rows: usize,
        rope_theta: f32,
        eps: f32,
        pos_thw: Option<DeviceBuf>,
        rope_delta: i32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pq, mut pg, mut pkc, mut pks, mut pvc, mut pvs) = (
            self.dev_ptr(q_out)?,
            self.dev_ptr(gate_out)?,
            self.dev_ptr(k_cache)?,
            self.dev_ptr(k_scales)?,
            self.dev_ptr(v_cache)?,
            self.dev_ptr(v_scales)?,
        );
        let (mut pqg, mut pki, mut pvi, mut pqnw, mut pknw, mut ppt) = (
            self.dev_ptr(qg_in)?,
            self.dev_ptr(k_in)?,
            self.dev_ptr(v_in)?,
            self.dev_ptr(q_norm_w)?,
            self.dev_ptr(k_norm_w)?,
            self.dev_ptr(page_table)?,
        );
        let (mut nq, mut nkv, mut p0, mut r, mut l2t, mut ep) = (
            n_q_heads as u32,
            n_kv_heads as u32,
            pos0 as u32,
            rows as u32,
            rope_theta.log2(),
            eps,
        );
        let mut pthw = self.opt_dev_ptr(pos_thw)?;
        let mut rdelta = rope_delta;
        let mut args = [
            p(&mut pq), p(&mut pg), p(&mut pkc), p(&mut pks), p(&mut pvc), p(&mut pvs),
            p(&mut pqg), p(&mut pki), p(&mut pvi), p(&mut pqnw), p(&mut pknw), p(&mut ppt),
            p(&mut nq), p(&mut nkv), p(&mut p0), p(&mut r), p(&mut l2t), p(&mut ep),
            p(&mut pthw), p(&mut rdelta),
        ];
        self.launch(self.kernels.qwen4_qsa_prep_f32, (nq + nkv, r, 1), 64, &mut args, stream, "launch(qwen4_qsa_prep)")
    }

    fn qwen4_qsa_indexer(
        &self,
        iq_scratch: DeviceBuf,
        scores_scratch: DeviceBuf,
        topk_groups_out: DeviceBuf,
        ik_comp: DeviceBuf,
        ik_tail: DeviceBuf,
        index_qk: DeviceBuf,
        q_ln_w: DeviceBuf,
        k_ln_w: DeviceBuf,
        pos0: usize,
        rows: usize,
        score_stride: usize,
        budget_groups: usize,
        rope_theta: f32,
        eps: f32,
        pos_thw: Option<DeviceBuf>,
        rope_delta: i32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut piq, mut psc, mut ptg, mut pikc, mut pikt, mut pqk, mut pqw, mut pkw) = (
            self.dev_ptr(iq_scratch)?,
            self.dev_ptr(scores_scratch)?,
            self.dev_ptr(topk_groups_out)?,
            self.dev_ptr(ik_comp)?,
            self.dev_ptr(ik_tail)?,
            self.dev_ptr(index_qk)?,
            self.dev_ptr(q_ln_w)?,
            self.dev_ptr(k_ln_w)?,
        );
        let (mut p0, mut r, mut ss, mut bg, mut l2t, mut ep) = (
            pos0 as u32,
            rows as u32,
            score_stride as u32,
            budget_groups as u32,
            rope_theta.log2(),
            eps,
        );
        let mut pthw = self.opt_dev_ptr(pos_thw)?;
        let mut rdelta = rope_delta;
        let mut ak = [p(&mut pikc), p(&mut pikt), p(&mut pqk), p(&mut pkw), p(&mut p0), p(&mut r), p(&mut l2t), p(&mut ep), p(&mut pthw), p(&mut rdelta)];
        self.launch(self.kernels.qwen4_qsa_indexer_k_f32, (1, 1, 1), 32, &mut ak, stream, "launch(qwen4_qsa_indexer_k)")?;

        let max_complete_groups = (pos0 + rows) / 4;
        if max_complete_groups <= budget_groups {
            return Ok(());
        }
        let mut aq = [p(&mut piq), p(&mut pqk), p(&mut pqw), p(&mut p0), p(&mut r), p(&mut l2t), p(&mut ep), p(&mut pthw), p(&mut rdelta)];
        self.launch(self.kernels.qwen4_qsa_indexer_q_f32, (4, r, 1), 32, &mut aq, stream, "launch(qwen4_qsa_indexer_q)")?;
        let mut asc = [p(&mut psc), p(&mut piq), p(&mut pikc), p(&mut p0), p(&mut r), p(&mut ss)];
        self.launch(self.kernels.qwen4_qsa_indexer_score_f32, ((max_complete_groups as u32).div_ceil(8), r, 1), 256, &mut asc, stream, "launch(qwen4_qsa_indexer_score)")?;
        let mut atk = [p(&mut ptg), p(&mut psc), p(&mut p0), p(&mut r), p(&mut ss), p(&mut bg)];
        self.launch(self.kernels.qwen4_qsa_topk_groups_f32, (r, 1, 1), 256, &mut atk, stream, "launch(qwen4_qsa_topk_groups)")
    }

    fn qwen4_qsa_attn(
        &self,
        out: DeviceBuf,
        part_o: DeviceBuf,
        part_m: DeviceBuf,
        part_l: DeviceBuf,
        q: DeviceBuf,
        gate: DeviceBuf,
        k_cache: DeviceBuf,
        k_scales: DeviceBuf,
        v_cache: DeviceBuf,
        v_scales: DeviceBuf,
        page_table: DeviceBuf,
        topk_groups: Option<DeviceBuf>,
        n_q_heads: usize,
        n_kv_heads: usize,
        pos0: usize,
        rows: usize,
        budget_groups: usize,
        num_splits: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let ns = num_splits.max(1) as u32;
        let (mut pout, mut ppo, mut ppm, mut ppl, mut pq, mut pg) = (
            self.dev_ptr(out)?,
            self.dev_ptr(part_o)?,
            self.dev_ptr(part_m)?,
            self.dev_ptr(part_l)?,
            self.dev_ptr(q)?,
            self.dev_ptr(gate)?,
        );
        let (mut pkc, mut pks, mut pvc, mut pvs, mut ppt, mut ptg) = (
            self.dev_ptr(k_cache)?,
            self.dev_ptr(k_scales)?,
            self.dev_ptr(v_cache)?,
            self.dev_ptr(v_scales)?,
            self.dev_ptr(page_table)?,
            self.opt_dev_ptr(topk_groups)?,
        );
        let (mut nq, mut nkv, mut p0, mut r, mut bg, mut nsp) = (
            n_q_heads as u32,
            n_kv_heads as u32,
            pos0 as u32,
            rows as u32,
            budget_groups as u32,
            ns,
        );
        let mut args = [
            p(&mut pout), p(&mut ppo), p(&mut ppm), p(&mut ppl), p(&mut pq), p(&mut pg),
            p(&mut pkc), p(&mut pks), p(&mut pvc), p(&mut pvs), p(&mut ppt), p(&mut ptg),
            p(&mut nq), p(&mut nkv), p(&mut p0), p(&mut r), p(&mut bg), p(&mut nsp),
        ];
        self.launch(self.kernels.qwen4_qsa_attn_split_f32, (nq.div_ceil(4), r, nsp), 128, &mut args, stream, "launch(qwen4_qsa_attn_split)")?;
        if nsp > 1 {
            let mut rargs = [p(&mut pout), p(&mut ppo), p(&mut ppm), p(&mut ppl), p(&mut pg), p(&mut nq), p(&mut r), p(&mut nsp)];
            self.launch(self.kernels.qwen4_qsa_attn_reduce_f32, (nq, r, 1), 64, &mut rargs, stream, "launch(qwen4_qsa_attn_reduce)")?;
        }
        Ok(())
    }

    fn qwen4_router_softmax_topk8(
        &self,
        route: DeviceBuf,
        logits: DeviceBuf,
        num_experts: usize,
        rows: usize,
        row_stride_words: usize,
        norm_topk_prob: bool,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pr, mut pl) = (self.dev_ptr(route)?, self.dev_ptr(logits)?);
        let (mut ne, mut nr, mut rsw, mut ntp) = (
            num_experts as u32,
            rows as u32,
            row_stride_words as u32,
            if norm_topk_prob { 1u32 } else { 0u32 },
        );
        let mut args = [p(&mut pr), p(&mut pl), p(&mut ne), p(&mut nr), p(&mut rsw), p(&mut ntp)];
        self.launch(self.kernels.qwen4_router_softmax_topk8_f32, (nr, 1, 1), 256, &mut args, stream, "launch(qwen4_router_softmax_topk8)")
    }

    fn qwen4_moe_rows_grouped_256(
        &self,
        mid: DeviceBuf,
        tmp: DeviceBuf,
        x: DeviceBuf,
        xscratch: DeviceBuf,
        route: DeviceBuf,
        slot_table: DeviceBuf,
        pool: DeviceBuf,
        desc: DeviceBuf,
        rows: usize,
        mp: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 64 {
            return Err(SmallTideError::Backend { backend: "hip", message: format!("qwen4_moe_rows_grouped_256: {rows} rows") });
        }
        let (mut w, mut pr, mut rt, mut stb, mut nr) = (
            self.dev_ptr(desc)?,
            self.dev_ptr(desc.slice(4096, desc.size_bytes - 4096))?,
            self.dev_ptr(route)?,
            self.dev_ptr(slot_table)?,
            rows as u32,
        );
        let (mut xo, mut xi, mut nn) = (self.dev_ptr(xscratch)?, self.dev_ptr(x)?, (rows * mp.hidden_size) as u32);
        let mut gargs = [p(&mut w), p(&mut pr), p(&mut rt), p(&mut stb), p(&mut nr), p(&mut xo), p(&mut xi), p(&mut nn)];
        self.launch(self.kernels.qwen4_moe_group_rows_256, (1, 1, 1), 256, &mut gargs, stream, "launch(qwen4_moe_group_rows_256)")?;
        let n_work = if rows <= 16 { (rows * 8) as u32 } else { 256u32 };
        let (mut a, mut x16, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(xscratch)?, self.dev_ptr(pool)?, w, pr);
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 0.0f32, 0.0f32);
        let mut args = [p(&mut a), p(&mut x16), p(&mut c), p(&mut d), p(&mut e), p(&mut st), p(&mut h), p(&mut i), p(&mut gc), p(&mut uc)];
        self.launch(self.kernels.moe_w13_grouped_wmma2, (n_work, (2 * i).div_ceil(128), 1), 256, &mut args, stream, "launch(moe_w13_grouped_wmma2)")?;
        let (mut a2, mut bm, mut c2, mut d2, mut e2, mut f2) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?, self.dev_ptr(pool)?, w, pr, 0u64);
        let mut args2 = [p(&mut a2), p(&mut bm), p(&mut c2), p(&mut d2), p(&mut e2), p(&mut f2), p(&mut st), p(&mut h), p(&mut i)];
        self.launch(self.kernels.moe_w2_grouped_wmma2, (n_work, h.div_ceil(128), 1), 256, &mut args2, stream, "launch(moe_w2_grouped_wmma2)")
    }

    fn qwen4_shared_gate_add(
        &self,
        out: DeviceBuf,
        routed: DeviceBuf,
        shared: DeviceBuf,
        gate_scalar: DeviceBuf,
        rows: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut po, mut pr, mut ps, mut pg) = (
            self.dev_ptr(out)?,
            self.dev_ptr(routed)?,
            self.dev_ptr(shared)?,
            self.dev_ptr(gate_scalar)?,
        );
        let (mut r, mut h) = (rows as u32, hidden as u32);
        let mut args = [p(&mut po), p(&mut pr), p(&mut ps), p(&mut pg), p(&mut r), p(&mut h)];
        self.launch(self.kernels.qwen4_shared_gate_add_f32, ((h >> 2).div_ceil(256), r, 1), 256, &mut args, stream, "launch(qwen4_shared_gate_add)")
    }

    fn qwen4_moe_group_prefill_256(
        &self,
        desc: DeviceBuf,
        route: DeviceBuf,
        slot_table: DeviceBuf,
        rows: usize,
        item_pairs: usize,
        pairs_off_bytes: usize,
        max_work: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pd, mut pr, mut ps) = (self.dev_ptr(desc)?, self.dev_ptr(route)?, self.dev_ptr(slot_table)?);
        let (mut r, mut ip, mut po, mut mw) = (rows as u32, item_pairs as u32, (pairs_off_bytes / 4) as u32, max_work as u32);
        let mut args = [p(&mut pd), p(&mut pr), p(&mut ps), p(&mut r), p(&mut ip), p(&mut po), p(&mut mw)];
        self.launch(self.kernels.qwen4_moe_group_prefill_256, (1, 1, 1), 256, &mut args, stream, "launch(qwen4_moe_group_prefill_256)")
    }

    fn qwen4_hc_up_mix_reduce_fp8(
        &self,
        x_mixed: DeviceBuf,
        x16_out: Option<DeviceBuf>,
        hc_down: DeviceBuf,
        w_fp8: DeviceBuf,
        row_scales: DeviceBuf,
        h_norm: DeviceBuf,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pxm, mut px16, mut phd, mut pw, mut psc, mut phn) = (
            self.dev_ptr(x_mixed)?,
            self.opt_dev_ptr(x16_out)?,
            self.dev_ptr(hc_down)?,
            self.dev_ptr(w_fp8)?,
            self.dev_ptr(row_scales)?,
            self.dev_ptr(h_norm)?,
        );
        let (mut r, mut c, mut h) = (rows as u32, hc_count as u32, hidden as u32);
        let mut args = [p(&mut pxm), p(&mut px16), p(&mut phd), p(&mut pw), p(&mut psc), p(&mut phn), p(&mut r), p(&mut c), p(&mut h)];
        if rows >= 2 && rows <= 16 && hc_count == 4 && hidden % 16 == 0 {
            return self.launch(
                self.kernels.qwen4_hc_up_mix_reduce_fp8_wmma,
                (h / 16, 1, 1),
                128,
                &mut args,
                stream,
                "launch(qwen4_hc_up_mix_reduce_fp8_wmma)",
            );
        }
        self.launch(self.kernels.qwen4_hc_up_mix_reduce_fp8_f32, (h.div_ceil(4), 1, 1), 128, &mut args, stream, "launch(qwen4_hc_up_mix_reduce_fp8)")
    }

    fn qwen4_hc_down_inj_fp8(
        &self,
        y_down: DeviceBuf,
        y_inj: DeviceBuf,
        x: DeviceBuf,
        w_down: DeviceBuf,
        sc_down: DeviceBuf,
        w_inj: DeviceBuf,
        sc_inj: DeviceBuf,
        rows: usize,
        n_down: usize,
        n_inj: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pyd, mut pyi, mut px, mut pwd, mut psd, mut pwi, mut psi) = (
            self.dev_ptr(y_down)?,
            self.dev_ptr(y_inj)?,
            self.dev_ptr(x)?,
            self.dev_ptr(w_down)?,
            self.dev_ptr(sc_down)?,
            self.dev_ptr(w_inj)?,
            self.dev_ptr(sc_inj)?,
        );
        let (mut r, mut nd, mut ni, mut k) = (rows as u32, n_down as u32, n_inj as u32, k_cols as u32);
        let mut args = [
            p(&mut pyd), p(&mut pyi), p(&mut px),
            p(&mut pwd), p(&mut psd), p(&mut pwi), p(&mut psi),
            p(&mut r), p(&mut nd), p(&mut ni), p(&mut k),
        ];
        self.launch(self.kernels.qwen4_hc_down_inj_fp8_f32, (nd + ni, 1, 1), 256, &mut args, stream, "launch(qwen4_hc_down_inj_fp8)")
    }

    fn qwen4_gdn_conv1d_silu_gate(
        &self,
        out: DeviceBuf,
        state: DeviceBuf,
        x: DeviceBuf,
        weight: DeviceBuf,
        hist: Option<DeviceBuf>,
        beta_out: DeviceBuf,
        g_out: DeviceBuf,
        a_raw: DeviceBuf,
        b_raw: DeviceBuf,
        a_log: DeviceBuf,
        dt_bias: DeviceBuf,
        dim: usize,
        num_v_heads: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if rows <= 16 {
            let (mut po, mut ps, mut px, mut pw) = (
                self.dev_ptr(out)?,
                self.dev_ptr(state)?,
                self.dev_ptr(x)?,
                self.dev_ptr(weight)?,
            );
            let mut ph = match hist {
                Some(h) => self.dev_ptr(h)?,
                None => ptr::null_mut(),
            };
            let (mut pbo, mut pgo, mut par, mut pbr, mut pal, mut pdb) = (
                self.dev_ptr(beta_out)?,
                self.dev_ptr(g_out)?,
                self.dev_ptr(a_raw)?,
                self.dev_ptr(b_raw)?,
                self.dev_ptr(a_log)?,
                self.dev_ptr(dt_bias)?,
            );
            let (mut d, mut nv, mut r) = (dim as u32, num_v_heads as u32, rows as u32);
            let mut args = [
                p(&mut po), p(&mut ps), p(&mut px), p(&mut pw), p(&mut ph),
                p(&mut pbo), p(&mut pgo), p(&mut par), p(&mut pbr), p(&mut pal), p(&mut pdb),
                p(&mut d), p(&mut nv), p(&mut r),
            ];
            return self.launch(
                self.kernels.qwen4_gdn_conv1d_silu_gate_f32,
                (d.div_ceil(256) + 1, 1, 1),
                256,
                &mut args,
                stream,
                "launch(qwen4_gdn_conv1d_silu_gate)",
            );
        }
        self.qwen4_gdn_conv1d_silu(out, state, x, weight, hist, dim, rows, stream)?;
        self.qwen4_gdn_gate(beta_out, g_out, a_raw, b_raw, a_log, dt_bias, num_v_heads, rows, stream)
    }

    fn gemm_fp8_swiglu_rows(
        &self,
        y: DeviceBuf,
        g: DeviceBuf,
        u: DeviceBuf,
        w_fp8: DeviceBuf,
        row_scales: DeviceBuf,
        rows: usize,
        n_rows: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if rows >= 2 && rows <= 16 && k_cols <= 512 && k_cols % 32 == 0 && n_rows % 16 == 0 {
            let (mut py, mut pg, mut pu, mut pw, mut psc) = (
                self.dev_ptr(y)?,
                self.dev_ptr(g)?,
                self.dev_ptr(u)?,
                self.dev_ptr(w_fp8)?,
                self.dev_ptr(row_scales)?,
            );
            let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
            let mut args = [
                p(&mut py), p(&mut pg), p(&mut pu), p(&mut pw), p(&mut psc),
                p(&mut m), p(&mut n), p(&mut k),
            ];
            return self.launch(
                self.kernels.gemv_fp8_swiglu_wmma,
                (n.div_ceil(32), 1, 1),
                64,
                &mut args,
                stream,
                "launch(gemv_fp8_swiglu_wmma)",
            );
        }
        self.silu_mul(g, g, u, rows * k_cols, stream)?;
        if rows == 1 {
            self.gemv_fp8(y, g, w_fp8, row_scales, n_rows, k_cols, stream)
        } else if rows <= 8 {
            self.gemm_fp8_rows_decode(y, g, w_fp8, row_scales, rows, n_rows, k_cols, stream)
        } else {
            self.gemm_fp8_rows(y, g, w_fp8, row_scales, rows, n_rows, k_cols, stream)
        }
    }

    fn qwen4_router_moe_rows_grouped_256(
        &self,
        mid: DeviceBuf,
        tmp: DeviceBuf,
        x: DeviceBuf,
        xscratch: DeviceBuf,
        route: DeviceBuf,
        router_logits: DeviceBuf,
        slot_table: DeviceBuf,
        pool: DeviceBuf,
        desc: DeviceBuf,
        num_experts: usize,
        rows: usize,
        norm_topk_prob: bool,
        skip_x16: bool,
        mp: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if rows <= 16 && num_experts <= 256 {
            let (mut w, mut pr, mut rt, mut rl, mut stb) = (
                self.dev_ptr(desc)?,
                self.dev_ptr(desc.slice(4096, desc.size_bytes - 4096))?,
                self.dev_ptr(route)?,
                self.dev_ptr(router_logits)?,
                self.dev_ptr(slot_table)?,
            );
            let (mut ne, mut nr, mut ntp) = (
                num_experts as u32,
                rows as u32,
                if norm_topk_prob { 1u32 } else { 0u32 },
            );
            let (mut xo, mut xi, mut nn) = (
                self.dev_ptr(xscratch)?,
                self.dev_ptr(x)?,
                if skip_x16 { 0u32 } else { (rows * mp.hidden_size) as u32 },
            );
            let mut gargs = [
                p(&mut w), p(&mut pr), p(&mut rt), p(&mut rl), p(&mut stb),
                p(&mut ne), p(&mut nr), p(&mut ntp),
                p(&mut xo), p(&mut xi), p(&mut nn),
            ];
            self.launch(
                self.kernels.qwen4_router_topk8_group_256,
                (1, 1, 1),
                256,
                &mut gargs,
                stream,
                "launch(qwen4_router_topk8_group_256)",
            )?;
            let n_work = (rows * 8) as u32;
            let (mut a, mut x16, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(xscratch)?, self.dev_ptr(pool)?, w, pr);
            let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 0.0f32, 0.0f32);
            let mut args = [p(&mut a), p(&mut x16), p(&mut c), p(&mut d), p(&mut e), p(&mut st), p(&mut h), p(&mut i), p(&mut gc), p(&mut uc)];
            self.launch(self.kernels.moe_w13_grouped_wmma2, (n_work, (2 * i).div_ceil(128), 1), 256, &mut args, stream, "launch(moe_w13_grouped_wmma2)")?;
            let (mut a2, mut bm, mut c2, mut d2, mut e2, mut f2) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?, self.dev_ptr(pool)?, w, pr, 0u64);
            let mut args2 = [p(&mut a2), p(&mut bm), p(&mut c2), p(&mut d2), p(&mut e2), p(&mut f2), p(&mut st), p(&mut h), p(&mut i)];
            return self.launch(self.kernels.moe_w2_grouped_wmma2, (n_work, h.div_ceil(128), 1), 256, &mut args2, stream, "launch(moe_w2_grouped_wmma2)");
        }
        self.qwen4_router_softmax_topk8(route, router_logits, num_experts, rows, 16, norm_topk_prob, stream)?;
        self.qwen4_moe_rows_grouped_256(mid, tmp, x, xscratch, route, slot_table, pool, desc, rows, mp, stream)
    }

    fn qwen4_hc_inject_moe(
        &self,
        hyper: DeviceBuf,
        moe_tmp: DeviceBuf,
        slot_table: DeviceBuf,
        route: DeviceBuf,
        inj_raw: DeviceBuf,
        next_norm: Option<(DeviceBuf, DeviceBuf, f32)>,
        shared_add: Option<(DeviceBuf, DeviceBuf)>,
        _scratch_block_out: DeviceBuf,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut ph, mut pmt, mut pst, mut prt, mut pi) = (
            self.dev_ptr(hyper)?,
            self.dev_ptr(moe_tmp)?,
            self.dev_ptr(slot_table)?,
            self.dev_ptr(route)?,
            self.dev_ptr(inj_raw)?,
        );
        let (mut pno, mut pnw, mut eps) = match next_norm {
            Some((out, w, e)) => (self.dev_ptr(out)?, self.dev_ptr(w)?, e),
            None => (ptr::null_mut(), ptr::null_mut(), 0.0f32),
        };
        let (mut pso, mut psg) = match shared_add {
            Some((so, sg)) => (self.dev_ptr(so)?, self.dev_ptr(sg)?),
            None => (ptr::null_mut(), ptr::null_mut()),
        };
        let (mut r, mut c, mut h) = (rows as u32, hc_count as u32, hidden as u32);
        let mut args = [
            p(&mut ph), p(&mut pmt), p(&mut pst), p(&mut prt), p(&mut pi),
            p(&mut pno), p(&mut pnw), p(&mut pso), p(&mut psg),
            p(&mut r), p(&mut c), p(&mut h), p(&mut eps),
        ];
        self.launch(
            self.kernels.qwen4_hc_inject_moe_f32,
            (c, r, 1),
            256,
            &mut args,
            stream,
            "launch(qwen4_hc_inject_moe)",
        )
    }

    fn vec_copy_batch(&self, items: &[(DeviceBuf, DeviceBuf, usize)], stream: Stream) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct BatchCopyItemC {
            dst: *mut c_void,
            src: *const c_void,
            n: u32,
            _pad: u32,
        }
        #[repr(C)]
        struct BatchCopyArgsC {
            items: [BatchCopyItemC; 48],
            count: u32,
        }
        for chunk in items.chunks(48) {
            let empty = BatchCopyItemC { dst: ptr::null_mut(), src: ptr::null(), n: 0, _pad: 0 };
            let mut a = BatchCopyArgsC { items: [empty; 48], count: 0 };
            for &(dst, src, n) in chunk {
                if n == 0 {
                    continue;
                }
                let idx = a.count as usize;
                a.items[idx] = BatchCopyItemC {
                    dst: self.dev_ptr(dst)?,
                    src: self.dev_ptr(src)? as *const c_void,
                    n: n as u32,
                    _pad: 0,
                };
                a.count += 1;
            }
            if a.count > 0 {
                let gx = a.count;
                let mut args = [p(&mut a)];
                self.launch(
                    self.kernels.vec_copy_batch_f32,
                    (gx, 1, 1),
                    256,
                    &mut args,
                    stream,
                    "launch(vec_copy_batch)",
                )?;
            }
        }
        Ok(())
    }

    fn qwen4_gdn_recurrent_rollback_batch(
        &self,
        _scratch_out: DeviceBuf,
        layers: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf)],
        num_k_heads: usize,
        num_v_heads: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || layers.is_empty() {
            return Ok(());
        }
        #[repr(C)]
        struct GdnRollbackArgsC {
            ssm: [*mut c_void; 32],
            qkv: [*const c_void; 32],
            beta: [*const c_void; 32],
            g: [*const c_void; 32],
            n_layers: u32,
        }
        for chunk in layers.chunks(32) {
            let mut a = GdnRollbackArgsC {
                ssm: [ptr::null_mut(); 32],
                qkv: [ptr::null(); 32],
                beta: [ptr::null(); 32],
                g: [ptr::null(); 32],
                n_layers: chunk.len() as u32,
            };
            for (i, &(ssm, qkv, beta, g)) in chunk.iter().enumerate() {
                a.ssm[i] = self.dev_ptr(ssm)?;
                a.qkv[i] = self.dev_ptr(qkv)? as *const c_void;
                a.beta[i] = self.dev_ptr(beta)? as *const c_void;
                a.g[i] = self.dev_ptr(g)? as *const c_void;
            }
            let (mut nk, mut nv, mut nr) = (num_k_heads as u32, num_v_heads as u32, rows as u32);
            let nl = a.n_layers;
            let mut args = [p(&mut a), p(&mut nk), p(&mut nv), p(&mut nr)];
            self.launch(
                self.kernels.qwen4_gdn_recurrent_rollback_batch_f32,
                (nv, 8, nl),
                128,
                &mut args,
                stream,
                "launch(qwen4_gdn_recurrent_rollback_batch)",
            )?;
        }
        Ok(())
    }

    // --- NemoChonk (Mistral 5 Nano / Flash) kernels ---

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_read_rmsnorm(
        &self,
        out: DeviceBuf,
        streams: DeviceBuf,
        alpha: [f32; 3],
        norm_w: Option<DeviceBuf>,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut po, mut ps, mut pnw) = (
            self.dev_ptr(out)?,
            self.dev_ptr(streams)?,
            self.opt_dev_ptr(norm_w)?,
        );
        let (mut a0, mut a1, mut a2, mut r, mut h, mut ep) = (
            alpha[0],
            alpha[1],
            alpha[2],
            rows as u32,
            hidden as u32,
            eps,
        );
        let mut args = [
            p(&mut po), p(&mut ps),
            p(&mut a0), p(&mut a1), p(&mut a2),
            p(&mut pnw), p(&mut r), p(&mut h), p(&mut ep),
        ];
        self.launch(
            self.kernels.nemochonk_wide_read_rmsnorm_f32,
            (r, 1, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_wide_read_rmsnorm)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_read_dual_rmsnorm(
        &self,
        out_a: DeviceBuf,
        out_b: DeviceBuf,
        streams: DeviceBuf,
        alpha_a: [f32; 3],
        norm_w_a: DeviceBuf,
        alpha_b: [f32; 3],
        norm_w_b: DeviceBuf,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut poa, mut pob, mut ps, mut pnwa, mut pnwb) = (
            self.dev_ptr(out_a)?,
            self.dev_ptr(out_b)?,
            self.dev_ptr(streams)?,
            self.dev_ptr(norm_w_a)?,
            self.dev_ptr(norm_w_b)?,
        );
        let (mut aa0, mut aa1, mut aa2, mut ab0, mut ab1, mut ab2, mut r, mut h, mut ep) = (
            alpha_a[0], alpha_a[1], alpha_a[2],
            alpha_b[0], alpha_b[1], alpha_b[2],
            rows as u32, hidden as u32, eps,
        );
        let mut args = [
            p(&mut poa), p(&mut pob), p(&mut ps),
            p(&mut aa0), p(&mut aa1), p(&mut aa2), p(&mut pnwa),
            p(&mut ab0), p(&mut ab1), p(&mut ab2), p(&mut pnwb),
            p(&mut r), p(&mut h), p(&mut ep),
        ];
        self.launch(
            self.kernels.nemochonk_wide_read_dual_rmsnorm_f32,
            (r, 1, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_wide_read_dual_rmsnorm)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_write(
        &self,
        streams: DeviceBuf,
        update: DeviceBuf,
        add_update2: Option<DeviceBuf>,
        gamma: [f32; 3],
        w: [f32; 3],
        rows: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut ps, mut pu, mut pu2) = (
            self.dev_ptr(streams)?,
            self.dev_ptr(update)?,
            self.opt_dev_ptr(add_update2)?,
        );
        let (mut g0, mut g1, mut g2, mut w0, mut w1, mut w2, mut r, mut h) = (
            gamma[0], gamma[1], gamma[2], w[0], w[1], w[2], rows as u32, hidden as u32,
        );
        let units = if hidden % 4 == 0 { hidden / 4 } else { hidden };
        let gx = (units.div_ceil(256) as u32).max(1);
        let mut args = [
            p(&mut ps), p(&mut pu), p(&mut pu2),
            p(&mut g0), p(&mut g1), p(&mut g2),
            p(&mut w0), p(&mut w1), p(&mut w2),
            p(&mut r), p(&mut h),
        ];
        self.launch(
            self.kernels.nemochonk_wide_write_f32,
            (gx, r, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_wide_write)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_write_read_rmsnorm(
        &self,
        out: DeviceBuf,
        streams: DeviceBuf,
        update: DeviceBuf,
        add_update2: Option<DeviceBuf>,
        gamma: [f32; 3],
        w: [f32; 3],
        alpha: [f32; 3],
        norm_w: Option<DeviceBuf>,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut po, mut ps, mut pu, mut pu2, mut pnw) = (
            self.dev_ptr(out)?,
            self.dev_ptr(streams)?,
            self.dev_ptr(update)?,
            self.opt_dev_ptr(add_update2)?,
            self.opt_dev_ptr(norm_w)?,
        );
        let (mut g0, mut g1, mut g2, mut w0, mut w1, mut w2) = (gamma[0], gamma[1], gamma[2], w[0], w[1], w[2]);
        let (mut a0, mut a1, mut a2) = (alpha[0], alpha[1], alpha[2]);
        let (mut r, mut h, mut ep) = (rows as u32, hidden as u32, eps);
        let mut args = [
            p(&mut po), p(&mut ps), p(&mut pu), p(&mut pu2),
            p(&mut g0), p(&mut g1), p(&mut g2),
            p(&mut w0), p(&mut w1), p(&mut w2),
            p(&mut a0), p(&mut a1), p(&mut a2),
            p(&mut pnw), p(&mut r), p(&mut h), p(&mut ep),
        ];
        self.launch(
            self.kernels.nemochonk_wide_write_read_rmsnorm_f32,
            (r, 1, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_wide_write_read_rmsnorm)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_write_read_dual_rmsnorm(
        &self,
        out_a: DeviceBuf,
        out_b: DeviceBuf,
        streams: DeviceBuf,
        update: DeviceBuf,
        add_update2: Option<DeviceBuf>,
        gamma: [f32; 3],
        w: [f32; 3],
        alpha_a: [f32; 3],
        norm_w_a: DeviceBuf,
        alpha_b: [f32; 3],
        norm_w_b: DeviceBuf,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut poa, mut pob, mut ps, mut pu, mut pu2, mut pnwa, mut pnwb) = (
            self.dev_ptr(out_a)?,
            self.dev_ptr(out_b)?,
            self.dev_ptr(streams)?,
            self.dev_ptr(update)?,
            self.opt_dev_ptr(add_update2)?,
            self.dev_ptr(norm_w_a)?,
            self.dev_ptr(norm_w_b)?,
        );
        let (mut g0, mut g1, mut g2, mut w0, mut w1, mut w2) = (gamma[0], gamma[1], gamma[2], w[0], w[1], w[2]);
        let (mut aa0, mut aa1, mut aa2) = (alpha_a[0], alpha_a[1], alpha_a[2]);
        let (mut ab0, mut ab1, mut ab2) = (alpha_b[0], alpha_b[1], alpha_b[2]);
        let (mut r, mut h, mut ep) = (rows as u32, hidden as u32, eps);
        let mut args = [
            p(&mut poa), p(&mut pob), p(&mut ps), p(&mut pu), p(&mut pu2),
            p(&mut g0), p(&mut g1), p(&mut g2),
            p(&mut w0), p(&mut w1), p(&mut w2),
            p(&mut aa0), p(&mut aa1), p(&mut aa2), p(&mut pnwa),
            p(&mut ab0), p(&mut ab1), p(&mut ab2), p(&mut pnwb),
            p(&mut r), p(&mut h), p(&mut ep),
        ];
        self.launch(
            self.kernels.nemochonk_wide_write_read_dual_rmsnorm_f32,
            (r, 1, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_wide_write_read_dual_rmsnorm)",
        )
    }

    fn supports_nemochonk_bf16_streams(&self) -> bool {
        // Capability rule (mirrors the CUDA backend): only report support when every kernel
        // of the BF16-stream path is actually loaded. A missing symbol therefore falls back
        // to the f32-stream path instead of failing at launch time.
        self.kernels.nemochonk_repeat_hc_bf16.is_some()
            && self.kernels.nemochonk_wide_read_rmsnorm_bf16s.is_some()
            && self.kernels.nemochonk_wide_read_dual_rmsnorm_bf16s.is_some()
            && self.kernels.nemochonk_wide_write_read_rmsnorm_bf16s.is_some()
            && self.kernels.nemochonk_wide_write_read_dual_rmsnorm_bf16s.is_some()
    }

    /// `SMALLTIDE_NC_WMMA1` (rows == 1 projections through the multi-row WMMA kernels) was
    /// measured here (RDNA4/HIP, synth A/B: 36.7 vs 27.6 ms/step = 33% slower) and is the only
    /// backend with a measurement. CUDA deliberately keeps the trait default `false` so the
    /// env gate cannot re-route dispatch there. The handles below are required kernels (a
    /// missing symbol already fails backend load), the explicit null-checks keep the capability
    /// honest if that ever changes.
    fn supports_nemochonk_wmma_rows1(&self) -> bool {
        !self.kernels.gemv_multi_wmma.is_null()
            && !self.kernels.gemv_multi_wmma_m32.is_null()
            && !self.kernels.gemv_multi_wmma_m64.is_null()
            && !self.kernels.gemm_fp8_rows_wmma_small.is_null()
            && !self.kernels.nemochonk_fp8_w1_relu2_idx.is_null()
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_repeat_hc_bf16(
        &self,
        out_bf16: DeviceBuf,
        emb: DeviceBuf,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut po, mut pe) = (self.dev_ptr(out_bf16)?, self.dev_ptr(emb)?);
        let (mut r, mut c, mut h) = (rows as u32, hc_count as u32, hidden as u32);
        let mut args = [p(&mut po), p(&mut pe), p(&mut r), p(&mut c), p(&mut h)];
        self.launch(
            self.require_kernel(self.kernels.nemochonk_repeat_hc_bf16, "smalltide_nemochonk_repeat_hc_bf16")?,
            ((h >> 2).div_ceil(256), r, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_repeat_hc_bf16)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_read_rmsnorm_bf16s(
        &self,
        out: DeviceBuf,
        streams_bf16: DeviceBuf,
        alpha: [f32; 3],
        norm_w: Option<DeviceBuf>,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut po, mut ps, mut pnw) = (
            self.dev_ptr(out)?,
            self.dev_ptr(streams_bf16)?,
            self.opt_dev_ptr(norm_w)?,
        );
        let (mut a0, mut a1, mut a2, mut r, mut h, mut ep) = (
            alpha[0],
            alpha[1],
            alpha[2],
            rows as u32,
            hidden as u32,
            eps,
        );
        let mut args = [
            p(&mut po), p(&mut ps),
            p(&mut a0), p(&mut a1), p(&mut a2),
            p(&mut pnw), p(&mut r), p(&mut h), p(&mut ep),
        ];
        self.launch(
            self.require_kernel(self.kernels.nemochonk_wide_read_rmsnorm_bf16s, "smalltide_nemochonk_wide_read_rmsnorm_bf16s")?,
            (r, 1, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_wide_read_rmsnorm_bf16s)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_read_dual_rmsnorm_bf16s(
        &self,
        out_a: DeviceBuf,
        out_b: DeviceBuf,
        streams_bf16: DeviceBuf,
        alpha_a: [f32; 3],
        norm_w_a: DeviceBuf,
        alpha_b: [f32; 3],
        norm_w_b: DeviceBuf,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut poa, mut pob, mut ps, mut pnwa, mut pnwb) = (
            self.dev_ptr(out_a)?,
            self.dev_ptr(out_b)?,
            self.dev_ptr(streams_bf16)?,
            self.dev_ptr(norm_w_a)?,
            self.dev_ptr(norm_w_b)?,
        );
        let (mut aa0, mut aa1, mut aa2, mut ab0, mut ab1, mut ab2, mut r, mut h, mut ep) = (
            alpha_a[0], alpha_a[1], alpha_a[2],
            alpha_b[0], alpha_b[1], alpha_b[2],
            rows as u32, hidden as u32, eps,
        );
        let mut args = [
            p(&mut poa), p(&mut pob), p(&mut ps),
            p(&mut aa0), p(&mut aa1), p(&mut aa2), p(&mut pnwa),
            p(&mut ab0), p(&mut ab1), p(&mut ab2), p(&mut pnwb),
            p(&mut r), p(&mut h), p(&mut ep),
        ];
        self.launch(
            self.require_kernel(self.kernels.nemochonk_wide_read_dual_rmsnorm_bf16s, "smalltide_nemochonk_wide_read_dual_rmsnorm_bf16s")?,
            (r, 1, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_wide_read_dual_rmsnorm_bf16s)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_write_read_rmsnorm_bf16s(
        &self,
        out: DeviceBuf,
        streams_bf16: DeviceBuf,
        update: DeviceBuf,
        add_update2: Option<DeviceBuf>,
        gamma: [f32; 3],
        w: [f32; 3],
        alpha: [f32; 3],
        norm_w: Option<DeviceBuf>,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut po, mut ps, mut pu, mut pu2, mut pnw) = (
            self.dev_ptr(out)?,
            self.dev_ptr(streams_bf16)?,
            self.dev_ptr(update)?,
            self.opt_dev_ptr(add_update2)?,
            self.opt_dev_ptr(norm_w)?,
        );
        let (mut g0, mut g1, mut g2, mut w0, mut w1, mut w2) = (gamma[0], gamma[1], gamma[2], w[0], w[1], w[2]);
        let (mut a0, mut a1, mut a2) = (alpha[0], alpha[1], alpha[2]);
        let (mut r, mut h, mut e) = (rows as u32, hidden as u32, eps);
        let mut args = [
            p(&mut po), p(&mut ps), p(&mut pu), p(&mut pu2),
            p(&mut g0), p(&mut g1), p(&mut g2),
            p(&mut w0), p(&mut w1), p(&mut w2),
            p(&mut a0), p(&mut a1), p(&mut a2),
            p(&mut pnw), p(&mut r), p(&mut h), p(&mut e),
        ];
        self.launch(
            self.require_kernel(self.kernels.nemochonk_wide_write_read_rmsnorm_bf16s, "smalltide_nemochonk_wide_write_read_rmsnorm_bf16s")?,
            (r, 1, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_wide_write_read_rmsnorm_bf16s)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_write_read_dual_rmsnorm_bf16s(
        &self,
        out_a: DeviceBuf,
        out_b: DeviceBuf,
        streams_bf16: DeviceBuf,
        update: DeviceBuf,
        add_update2: Option<DeviceBuf>,
        gamma: [f32; 3],
        w: [f32; 3],
        alpha_a: [f32; 3],
        norm_w_a: DeviceBuf,
        alpha_b: [f32; 3],
        norm_w_b: DeviceBuf,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut poa, mut pob, mut ps, mut pu, mut pu2, mut pnwa, mut pnwb) = (
            self.dev_ptr(out_a)?,
            self.dev_ptr(out_b)?,
            self.dev_ptr(streams_bf16)?,
            self.dev_ptr(update)?,
            self.opt_dev_ptr(add_update2)?,
            self.dev_ptr(norm_w_a)?,
            self.dev_ptr(norm_w_b)?,
        );
        let (mut g0, mut g1, mut g2, mut w0, mut w1, mut w2) = (gamma[0], gamma[1], gamma[2], w[0], w[1], w[2]);
        let (mut aa0, mut aa1, mut aa2) = (alpha_a[0], alpha_a[1], alpha_a[2]);
        let (mut ab0, mut ab1, mut ab2) = (alpha_b[0], alpha_b[1], alpha_b[2]);
        let (mut r, mut h, mut e) = (rows as u32, hidden as u32, eps);
        let mut args = [
            p(&mut poa), p(&mut pob), p(&mut ps), p(&mut pu), p(&mut pu2),
            p(&mut g0), p(&mut g1), p(&mut g2),
            p(&mut w0), p(&mut w1), p(&mut w2),
            p(&mut aa0), p(&mut aa1), p(&mut aa2), p(&mut pnwa),
            p(&mut ab0), p(&mut ab1), p(&mut ab2), p(&mut pnwb),
            p(&mut r), p(&mut h), p(&mut e),
        ];
        self.launch(
            self.require_kernel(self.kernels.nemochonk_wide_write_read_dual_rmsnorm_bf16s, "smalltide_nemochonk_wide_write_read_dual_rmsnorm_bf16s")?,
            (r, 1, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_wide_write_read_dual_rmsnorm_bf16s)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_clamped_relu2(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        n: usize,
        clamp_scale: f32,
        stream: Stream,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let (mut po, mut px) = (self.dev_ptr(out)?, self.dev_ptr(x)?);
        let (mut nn, mut cs) = (n as u32, clamp_scale);
        let mut args = [p(&mut po), p(&mut px), p(&mut nn), p(&mut cs)];
        self.launch(
            self.kernels.nemochonk_clamped_relu2_f32,
            (n.div_ceil(1024) as u32, 1, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_clamped_relu2)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_recurrent(
        &self,
        out: DeviceBuf,
        state_out: DeviceBuf,
        state_in: DeviceBuf,
        qkv_conv: DeviceBuf,
        a_raw: DeviceBuf,
        b_raw: DeviceBuf,
        a_log: DeviceBuf,
        dt_bias: DeviceBuf,
        num_heads: usize,
        num_householder: usize,
        decay_lower_bound: f32,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || num_heads == 0 {
            return Ok(());
        }
        let (mut po, mut pso, mut psi, mut pqkv, mut par, mut pbr, mut pal, mut pdb) = (
            self.dev_ptr(out)?,
            self.dev_ptr(state_out)?,
            self.dev_ptr(state_in)?,
            self.dev_ptr(qkv_conv)?,
            self.dev_ptr(a_raw)?,
            self.dev_ptr(b_raw)?,
            self.dev_ptr(a_log)?,
            self.dev_ptr(dt_bias)?,
        );
        let (mut nh, mut np, mut dlb, mut r) = (
            num_heads as u32,
            num_householder as u32,
            decay_lower_bound,
            rows as u32,
        );
        let mut args = [
            p(&mut po), p(&mut pso), p(&mut psi), p(&mut pqkv),
            p(&mut par), p(&mut pbr), p(&mut pal), p(&mut pdb),
            p(&mut nh), p(&mut np), p(&mut dlb), p(&mut r),
        ];
        self.launch(
            self.kernels.nemochonk_gdp_recurrent_f32,
            (nh, 4, 1),
            128,
            &mut args,
            stream,
            "launch(nemochonk_gdp_recurrent)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_prefill_wy(
        &self,
        out: DeviceBuf,
        state_out: DeviceBuf,
        state_in: DeviceBuf,
        qkv_conv: DeviceBuf,
        a_raw: DeviceBuf,
        b_raw: DeviceBuf,
        a_log: DeviceBuf,
        dt_bias: DeviceBuf,
        wy_scratch: DeviceBuf,
        num_heads: usize,
        num_householder: usize,
        decay_lower_bound: f32,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        // Tile into `<= 512`-row sub-chunks (~31 MB `wy_scratch`) so Stage 1 -> Stage 2 stays
        // resident in RDNA 4's 64 MB Infinity Cache (override via `SMALLTIDE_NC_GDP_WY_SUB`).
        let sub_cap = env_cached("SMALLTIDE_NC_GDP_WY_SUB")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(512)
            .clamp(64, 2048);
        let first_take = rows.min(sub_cap);
        let calc_need = |n: usize| {
            let w_b = (n * 3 * 24 * 128 * 2).next_multiple_of(256);
            let k_b = (n * 3 * 24 * 128 * 2).next_multiple_of(256);
            let u_b = (n * 3 * 24 * 64 * 4).next_multiple_of(256);
            let q_b = (n * 24 * 128 * 2).next_multiple_of(256);
            let qk_b = (n * 24 * 48 * 2).next_multiple_of(256);
            let gc_b = (n * 24 * 4).next_multiple_of(256);
            (w_b, k_b, u_b, q_b, qk_b, w_b + k_b + u_b + q_b + qk_b + gc_b)
        };
        let (_, _, _, _, _, total_need) = calc_need(first_take);
        if rows < 64
            || num_heads != 24
            || num_householder != 3
            || wy_scratch.size_bytes < total_need
            || env_cached("SMALLTIDE_NC_GDP_SCALAR").is_some()
        {
            return self.nemochonk_gdp_recurrent(
                out, state_out, state_in, qkv_conv, a_raw, b_raw, a_log, dt_bias,
                num_heads, num_householder, decay_lower_bound, rows, stream,
            );
        }
        let base = self.dev_ptr(wy_scratch)? as *mut u8;
        let (po_base, mut pso, psi_init, pqkv_base, par_base, pbr_base, mut pal, mut pdb) = (
            self.dev_ptr(out)? as *mut u8,
            self.dev_ptr(state_out)?,
            self.dev_ptr(state_in)?,
            self.dev_ptr(qkv_conv)? as *mut u8,
            self.dev_ptr(a_raw)? as *mut u8,
            self.dev_ptr(b_raw)? as *mut u8,
            self.dev_ptr(a_log)?,
            self.dev_ptr(dt_bias)?,
        );
        let qkv_row_bytes = (24 * 128 * 4 + 24 * 3 * 64) * 4;
        let out_row_bytes = 24 * 64 * 4;
        let a_row_bytes = 24 * 4;
        let b_row_bytes = 24 * 3 * 4;
        let mut dlb = decay_lower_bound;
        let mut r0 = 0usize;
        while r0 < rows {
            let take = (rows - r0).min(sub_cap);
            let (w_bytes, k_bytes, u_bytes, q_bytes, qk_bytes, _) = calc_need(take);
            let (mut pw16, mut pk16, mut pu32, mut pq16, mut pqk16, mut pgc) = unsafe {
                let w = base;
                let k = w.add(w_bytes);
                let u = k.add(k_bytes);
                let q = u.add(u_bytes);
                let qk = q.add(q_bytes);
                let gc = qk.add(qk_bytes);
                (
                    w as *mut c_void,
                    k as *mut c_void,
                    u as *mut c_void,
                    q as *mut c_void,
                    qk as *mut c_void,
                    gc as *mut c_void,
                )
            };
            let (mut po, mut pqkv, mut par, mut pbr) = unsafe {
                (
                    po_base.add(r0 * out_row_bytes) as *mut c_void,
                    pqkv_base.add(r0 * qkv_row_bytes) as *mut c_void,
                    par_base.add(r0 * a_row_bytes) as *mut c_void,
                    pbr_base.add(r0 * b_row_bytes) as *mut c_void,
                )
            };
            let mut psi = if r0 == 0 { psi_init } else { pso };
            let mut r = take as u32;
            let n_chunks = take.div_ceil(16) as u32;
            let mut wy_args = [
                p(&mut pw16), p(&mut pk16), p(&mut pu32), p(&mut pq16), p(&mut pqk16), p(&mut pgc),
                p(&mut pqkv), p(&mut par), p(&mut pbr), p(&mut pal), p(&mut pdb),
                p(&mut dlb), p(&mut r),
            ];
            self.launch(
                self.kernels.nemochonk_gdp_chunk_wy_f32,
                (24, n_chunks, 1),
                128,
                &mut wy_args,
                stream,
                "launch(nemochonk_gdp_chunk_wy)",
            )?;

            let mut rec_args = [
                p(&mut po), p(&mut pso), p(&mut psi),
                p(&mut pw16), p(&mut pk16), p(&mut pu32), p(&mut pq16), p(&mut pqk16), p(&mut pgc),
                p(&mut r),
            ];
            self.launch(
                self.kernels.nemochonk_gdp_chunk_recur_f32,
                (24, 4, 1),
                128,
                &mut rec_args,
                stream,
                "launch(nemochonk_gdp_chunk_recur)",
            )?;
            r0 += take;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_recurrent_rollback_batch(
        &self,
        layers: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf)],
        num_heads: usize,
        num_householder: usize,
        decay_lower_bound: f32,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || layers.is_empty() || num_heads == 0 {
            return Ok(());
        }
        #[repr(C)]
        struct GdpRollbackArgsC {
            state: [u64; 32],
            qkv: [u64; 32],
            a_raw: [u64; 32],
            b_raw: [u64; 32],
            a_log: [u64; 32],
            dt_bias: [u64; 32],
            n_layers: u32,
            _pad: u32,
        }
        for chunk in layers.chunks(32) {
            let mut a = GdpRollbackArgsC {
                state: [0; 32],
                qkv: [0; 32],
                a_raw: [0; 32],
                b_raw: [0; 32],
                a_log: [0; 32],
                dt_bias: [0; 32],
                n_layers: chunk.len() as u32,
                _pad: 0,
            };
            for (i, &(st, qkv, ar, br, al, db)) in chunk.iter().enumerate() {
                a.state[i] = self.dev_ptr(st)? as usize as u64;
                a.qkv[i] = self.dev_ptr(qkv)? as usize as u64;
                a.a_raw[i] = self.dev_ptr(ar)? as usize as u64;
                a.b_raw[i] = self.dev_ptr(br)? as usize as u64;
                a.a_log[i] = self.dev_ptr(al)? as usize as u64;
                a.dt_bias[i] = self.dev_ptr(db)? as usize as u64;
            }
            let (mut nh, mut np, mut dlb, mut r) = (
                num_heads as u32,
                num_householder as u32,
                decay_lower_bound,
                rows as u32,
            );
            let nl = a.n_layers;
            let mut args = [p(&mut a), p(&mut nh), p(&mut np), p(&mut dlb), p(&mut r)];
            self.launch(
                self.kernels.nemochonk_gdp_recurrent_rollback_batch_f32,
                (nh, 4, nl),
                128,
                &mut args,
                stream,
                "launch(nemochonk_gdp_recurrent_rollback_batch)",
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_rmsnorm_gated(
        &self,
        out: DeviceBuf,
        o_in: DeviceBuf,
        z_gate: DeviceBuf,
        weight: DeviceBuf,
        num_heads: usize,
        head_dim: usize,
        rows: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || num_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let (mut po, mut poi, mut pz, mut pw) = (
            self.dev_ptr(out)?,
            self.dev_ptr(o_in)?,
            self.dev_ptr(z_gate)?,
            self.dev_ptr(weight)?,
        );
        let (mut nh, mut hd, mut r, mut ep) = (num_heads as u32, head_dim as u32, rows as u32, eps);
        let mut args = [p(&mut po), p(&mut poi), p(&mut pz), p(&mut pw), p(&mut nh), p(&mut hd), p(&mut r), p(&mut ep)];
        let gx = ((rows * num_heads).div_ceil(4) as u32).max(1);
        self.launch(
            self.kernels.nemochonk_gdp_rmsnorm_gated_f32,
            (gx, 1, 1),
            128,
            &mut args,
            stream,
            "launch(nemochonk_gdp_rmsnorm_gated)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_layernorm(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        weight: DeviceBuf,
        bias: DeviceBuf,
        rows: usize,
        dim: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let (mut po, mut px, mut pw, mut pb) = (
            self.dev_ptr(out)?,
            self.dev_ptr(x)?,
            self.dev_ptr(weight)?,
            self.dev_ptr(bias)?,
        );
        let (mut r, mut d, mut ep) = (rows as u32, dim as u32, eps);
        let mut args = [p(&mut po), p(&mut px), p(&mut pw), p(&mut pb), p(&mut r), p(&mut d), p(&mut ep)];
        if dim <= 128 {
            self.launch(
                self.kernels.nemochonk_layernorm_warp_f32,
                (rows.div_ceil(4) as u32, 1, 1),
                128,
                &mut args,
                stream,
                "launch(nemochonk_layernorm_warp)",
            )
        } else {
            self.launch(
                self.kernels.nemochonk_layernorm_f32,
                (r, 1, 1),
                256,
                &mut args,
                stream,
                "launch(nemochonk_layernorm)",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_kv_store(
        &self,
        k_cache: DeviceBuf,
        k_scales: DeviceBuf,
        v_cache: DeviceBuf,
        v_scales: DeviceBuf,
        ik_cache: DeviceBuf,
        k_in: DeviceBuf,
        v_in: DeviceBuf,
        ik_raw: DeviceBuf,
        k_ln_w: DeviceBuf,
        k_ln_b: DeviceBuf,
        page_table: DeviceBuf,
        pos0: usize,
        rows: usize,
        ln_eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pkc, mut pks, mut pvc, mut pvs, mut pikc) = (
            self.dev_ptr(k_cache)?,
            self.dev_ptr(k_scales)?,
            self.dev_ptr(v_cache)?,
            self.dev_ptr(v_scales)?,
            self.dev_ptr(ik_cache)?,
        );
        let (mut pki, mut pvi, mut pikr, mut plw, mut plb, mut ppt) = (
            self.dev_ptr(k_in)?,
            self.dev_ptr(v_in)?,
            self.dev_ptr(ik_raw)?,
            self.dev_ptr(k_ln_w)?,
            self.dev_ptr(k_ln_b)?,
            self.dev_ptr(page_table)?,
        );
        let (mut p0, mut r, mut ep) = (pos0 as u32, rows as u32, ln_eps);
        let mut args = [
            p(&mut pkc), p(&mut pks), p(&mut pvc), p(&mut pvs), p(&mut pikc),
            p(&mut pki), p(&mut pvi), p(&mut pikr), p(&mut plw), p(&mut plb), p(&mut ppt),
            p(&mut p0), p(&mut r), p(&mut ep),
        ];
        self.launch(
            self.kernels.nemochonk_dsa_kv_store_f32,
            (r, 1, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_dsa_kv_store)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_indexer_topk(
        &self,
        scores_scratch: DeviceBuf,
        topk_indices_out: DeviceBuf,
        q_idx: DeviceBuf,
        w_idx_raw: DeviceBuf,
        ik_cache: DeviceBuf,
        page_table: DeviceBuf,
        pos0: usize,
        rows: usize,
        score_stride: usize,
        topk: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || topk == 0 || pos0 + rows <= topk {
            return Ok(());
        }
        let (mut psc, mut ptk, mut pq, mut pw, mut pik, mut ppt) = (
            self.dev_ptr(scores_scratch)?,
            self.dev_ptr(topk_indices_out)?,
            self.dev_ptr(q_idx)?,
            self.dev_ptr(w_idx_raw)?,
            self.dev_ptr(ik_cache)?,
            self.dev_ptr(page_table)?,
        );
        let (mut p0, mut r, mut ss, mut tk) = (pos0 as u32, rows as u32, score_stride as u32, topk as u32);
        let gx = ((pos0 + rows).div_ceil(32) as u32).max(1);
        let mut sargs = [
            p(&mut psc), p(&mut pq), p(&mut pw), p(&mut pik), p(&mut ppt),
            p(&mut p0), p(&mut r), p(&mut ss), p(&mut tk),
        ];
        self.launch(
            self.kernels.nemochonk_dsa_indexer_score_f32,
            (gx, r, 1),
            256,
            &mut sargs,
            stream,
            "launch(nemochonk_dsa_indexer_score)",
        )?;
        let mut targs = [p(&mut ptk), p(&mut psc), p(&mut p0), p(&mut r), p(&mut ss), p(&mut tk)];
        self.launch(
            self.kernels.nemochonk_dsa_indexer_topk_f32,
            (r, 1, 1),
            256,
            &mut targs,
            stream,
            "launch(nemochonk_dsa_indexer_topk)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_mqa_attn(
        &self,
        out: DeviceBuf,
        part_o: DeviceBuf,
        part_m: DeviceBuf,
        part_l: DeviceBuf,
        q: DeviceBuf,
        k_cache: DeviceBuf,
        k_scales: DeviceBuf,
        v_cache: DeviceBuf,
        v_scales: DeviceBuf,
        page_table: DeviceBuf,
        topk_indices: Option<DeviceBuf>,
        n_q_heads: usize,
        pos0: usize,
        rows: usize,
        topk: usize,
        num_splits: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || n_q_heads == 0 {
            return Ok(());
        }
        let mut ns = num_splits.clamp(1, 128) as u32;
        let (mut pout, mut ppo, mut ppm, mut ppl, mut pq) = (
            self.dev_ptr(out)?,
            self.dev_ptr(part_o)?,
            self.dev_ptr(part_m)?,
            self.dev_ptr(part_l)?,
            self.dev_ptr(q)?,
        );
        let (mut pkc, mut pks, mut pvc, mut pvs, mut ppt, mut ptk) = (
            self.dev_ptr(k_cache)?,
            self.dev_ptr(k_scales)?,
            self.dev_ptr(v_cache)?,
            self.dev_ptr(v_scales)?,
            self.dev_ptr(page_table)?,
            self.opt_dev_ptr(topk_indices)?,
        );
        let (mut nq, mut p0, mut r, mut tk) = (n_q_heads as u32, pos0 as u32, rows as u32, topk as u32);
        let mut args = [
            p(&mut pout), p(&mut ppo), p(&mut ppm), p(&mut ppl), p(&mut pq),
            p(&mut pkc), p(&mut pks), p(&mut pvc), p(&mut pvs), p(&mut ppt), p(&mut ptk),
            p(&mut nq), p(&mut p0), p(&mut r), p(&mut tk), p(&mut ns),
        ];
        let gy = (n_q_heads.div_ceil(16) as u32).max(1);
        self.launch(
            self.kernels.nemochonk_dsa_mqa_attn_wmma_f32,
            (r, gy, ns),
            128,
            &mut args,
            stream,
            "launch(nemochonk_dsa_mqa_attn_wmma)",
        )?;
        if ns > 1 {
            let mut rargs = [
                p(&mut pout), p(&mut ppo), p(&mut ppm), p(&mut ppl),
                p(&mut nq), p(&mut r), p(&mut ns),
            ];
            self.launch(
                self.kernels.nemochonk_dsa_mqa_attn_reduce_f32,
                (nq, r, 1),
                64,
                &mut rargs,
                stream,
                "launch(nemochonk_dsa_mqa_attn_reduce)",
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_router_topk10(
        &self,
        route: DeviceBuf,
        logits: DeviceBuf,
        router_biases: DeviceBuf,
        routed_scale: f32,
        bias_in_logit_space: bool,
        num_experts: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if num_experts < 10 || num_experts > 1024 {
            return Err(SmallTideError::Unsupported(format!(
                "nemochonk_router_topk10: unsupported num_experts={num_experts}"
            )));
        }
        let (mut pr, mut pl, mut pb) = (
            self.dev_ptr(route)?,
            self.dev_ptr(logits)?,
            self.dev_ptr(router_biases)?,
        );
        let (mut rs, mut bl, mut ne, mut r) = (
            routed_scale,
            u32::from(bias_in_logit_space),
            num_experts as u32,
            rows as u32,
        );
        let mut args = [p(&mut pr), p(&mut pl), p(&mut pb), p(&mut rs), p(&mut bl), p(&mut ne), p(&mut r)];
        self.launch(
            self.kernels.nemochonk_router_topk10_f32,
            (rows.div_ceil(4) as u32, 1, 1),
            128,
            &mut args,
            stream,
            "launch(nemochonk_router_topk10)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_doorbell_publish(
        &self,
        mapped_ring: DeviceBuf,
        d_mc_vram: Option<DeviceBuf>,
        route: DeviceBuf,
        slot_table: DeviceBuf,
        z_in: DeviceBuf,
        layer: usize,
        rows: usize,
        hidden: usize,
        step_seq: u64,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 8 || hidden > 2048 || hidden % 16 != 0 {
            return Err(SmallTideError::Unsupported(format!(
                "nemochonk_doorbell_publish unavailable (rows={rows}, hidden={hidden})"
            )));
        }
        let (mut pm, mut pmc, mut pr, mut ps, mut pz) = (
            self.dev_ptr(mapped_ring)?,
            self.opt_dev_ptr(d_mc_vram)?,
            self.dev_ptr(route)?,
            self.dev_ptr(slot_table)?,
            self.dev_ptr(z_in)?,
        );
        let (mut lay, mut nr, mut h, mut sq) = (layer as u32, rows as u32, hidden as u32, step_seq);
        let mut args = [
            p(&mut pm), p(&mut pmc), p(&mut pr), p(&mut ps), p(&mut pz),
            p(&mut lay), p(&mut nr), p(&mut h), p(&mut sq),
        ];
        self.launch(
            self.kernels.nemochonk_doorbell_publish_f32,
            (1, 1, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_doorbell_publish)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_doorbell_wait_scatter(
        &self,
        moe_tmp: DeviceBuf,
        mapped_ring: DeviceBuf,
        d_mc_vram: Option<DeviceBuf>,
        layer: usize,
        hidden: usize,
        step_seq: u64,
        stream: Stream,
    ) -> Result<()> {
        if hidden > 2048 || hidden % 4 != 0 {
            return Err(SmallTideError::Unsupported(format!(
                "nemochonk_doorbell_wait_scatter unavailable (hidden={hidden})"
            )));
        }
        let (mut pt, mut pm, mut pmc) = (
            self.dev_ptr(moe_tmp)?,
            self.dev_ptr(mapped_ring)?,
            self.opt_dev_ptr(d_mc_vram)?,
        );
        let (mut lay, mut h, mut sq) = (layer as u32, hidden as u32, step_seq);
        let mut args = [p(&mut pt), p(&mut pm), p(&mut pmc), p(&mut lay), p(&mut h), p(&mut sq)];
        self.launch(
            self.kernels.nemochonk_doorbell_wait_scatter_f32,
            (1, 1, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_doorbell_wait_scatter)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_moe_mxfp4_grouped(
        &self,
        mid: DeviceBuf,
        tmp: DeviceBuf,
        z_in: DeviceBuf,
        xscratch: DeviceBuf,
        route: DeviceBuf,
        slot_table: DeviceBuf,
        pool: DeviceBuf,
        desc: DeviceBuf,
        rows: usize,
        params: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || params.top_k == 0 {
            return Ok(());
        }
        if params.hidden_size % 32 != 0 || params.intermediate_size % 32 != 0 {
            return Err(SmallTideError::Unsupported(format!(
                "nemochonk_moe_mxfp4_grouped requires H & I multiples of 32 (H={}, I={})",
                params.hidden_size, params.intermediate_size
            )));
        }
        let total_pairs = rows * params.top_k;
        let pairs_bytes = total_pairs * 4;
        if desc.size_bytes < pairs_bytes + 16 {
            return Err(SmallTideError::Backend {
                backend: "hip",
                message: format!("nemochonk_moe_mxfp4_grouped: desc {}B too small for {total_pairs} pairs", desc.size_bytes),
            });
        }
        let use_p32 = rows >= 128 && env_cached("SMALLTIDE_MOE_NO_P32").is_none();
        let avail_work = (desc.size_bytes - pairs_bytes) / 16;
        let worst_work = if use_p32 {
            total_pairs.min(total_pairs / 32 + 512).max(1)
        } else {
            total_pairs.min(total_pairs / 16 + 512).max(1)
        };
        let max_work = worst_work.min(avail_work).max(1);
        let n_launch_work = max_work as u32;
        let pairs_off_bytes = max_work * 16;
        let (mut pdesc, mut proute, mut pslot, mut px16, mut pzin) = (
            self.dev_ptr(desc)?,
            self.dev_ptr(route)?,
            self.dev_ptr(slot_table)?,
            self.dev_ptr(xscratch)?,
            self.dev_ptr(z_in)?,
        );
        let (mut r, mut h, mut tk, mut po_u32, mut mw, mut nlw) = (
            rows as u32,
            params.hidden_size as u32,
            params.top_k as u32,
            (pairs_off_bytes / 4) as u32,
            max_work as u32,
            n_launch_work,
        );
        let n_elems = rows * params.hidden_size;
        let extra_blocks = if n_elems > 12288 { n_elems.div_ceil(2048) as u32 } else { 0 };
        let mut gargs = [
            p(&mut pdesc), p(&mut proute), p(&mut pslot), p(&mut px16), p(&mut pzin),
            p(&mut r), p(&mut h), p(&mut tk), p(&mut po_u32), p(&mut mw), p(&mut nlw),
        ];
        self.launch(
            if use_p32 { self.kernels.nemochonk_moe_group_512_p32 } else { self.kernels.nemochonk_moe_group_512 },
            (1 + extra_blocks, 1, 1),
            512,
            &mut gargs,
            stream,
            if use_p32 { "launch(nemochonk_moe_group_512_p32)" } else { "launch(nemochonk_moe_group_512)" },
        )?;

        let (mut pmid, mut ptmp, mut ppool) = (
            self.dev_ptr(mid)?,
            self.dev_ptr(tmp)?,
            self.dev_ptr(pool)?,
        );
        let mut ppairs = unsafe { (pdesc as *mut u8).add(pairs_off_bytes) as *mut c_void };
        let (mut stride, mut inter) = (params.expert_stride_bytes as u64, params.intermediate_size as u32);
        if use_p32 {
            let mut w1args = [
                p(&mut pmid), p(&mut px16), p(&mut ppool), p(&mut pdesc), p(&mut ppairs),
                p(&mut stride), p(&mut h), p(&mut inter), p(&mut tk),
            ];
            self.launch(
                self.kernels.nemochonk_moe_w1_mxfp4_p32,
                (n_launch_work, inter.div_ceil(64), 1),
                128,
                &mut w1args,
                stream,
                "launch(nemochonk_moe_w1_mxfp4_p32)",
            )?;
            let mut w2args = [
                p(&mut ptmp), p(&mut pmid), p(&mut ppool), p(&mut pdesc), p(&mut ppairs),
                p(&mut stride), p(&mut h), p(&mut inter), p(&mut tk),
            ];
            return self.launch(
                self.kernels.nemochonk_moe_w2_mxfp4_p32,
                (n_launch_work, h.div_ceil(128), 1),
                256,
                &mut w2args,
                stream,
                "launch(nemochonk_moe_w2_mxfp4_p32)",
            );
        }
        let bm_off = (pairs_off_bytes + pairs_bytes).next_multiple_of(64);
        let use_bm = rows <= 8
            && params.intermediate_size == 4096
            && desc.size_bytes >= bm_off + max_work * 512
            && env_cached("SMALLTIDE_MOE_W2_BM").map_or(true, |v| v.trim() != "0");
        if use_bm {
            let mut pbm = unsafe { (pdesc as *mut u8).add(bm_off) as *mut c_void };
            let mut eps = sparse_w2_eps();
            let mut w1args = [
                p(&mut pmid), p(&mut px16), p(&mut ppool), p(&mut pdesc), p(&mut ppairs),
                p(&mut pbm), p(&mut stride), p(&mut h), p(&mut inter), p(&mut tk), p(&mut eps),
            ];
            self.launch(
                self.kernels.nemochonk_moe_w1_mxfp4_grouped_bm,
                (n_launch_work, inter.div_ceil(64), 1),
                128,
                &mut w1args,
                stream,
                "launch(nemochonk_moe_w1_mxfp4_grouped_bm)",
            )?;
            let mut w2args = [
                p(&mut ptmp), p(&mut pmid), p(&mut ppool), p(&mut pdesc), p(&mut ppairs),
                p(&mut pbm), p(&mut stride), p(&mut h), p(&mut inter), p(&mut tk),
            ];
            return self.launch(
                self.kernels.nemochonk_moe_w2_mxfp4_grouped_bm,
                (n_launch_work, h.div_ceil(64), 1),
                256,
                &mut w2args,
                stream,
                "launch(nemochonk_moe_w2_mxfp4_grouped_bm)",
            );
        }
        let mut w1args = [
            p(&mut pmid), p(&mut px16), p(&mut ppool), p(&mut pdesc), p(&mut ppairs),
            p(&mut stride), p(&mut h), p(&mut inter), p(&mut tk),
        ];
        self.launch(
            self.kernels.nemochonk_moe_w1_mxfp4_grouped,
            (n_launch_work, inter.div_ceil(64), 1),
            128,
            &mut w1args,
            stream,
            "launch(nemochonk_moe_w1_mxfp4_grouped)",
        )?;

        let mut w2args = [
            p(&mut ptmp), p(&mut pmid), p(&mut ppool), p(&mut pdesc), p(&mut ppairs),
            p(&mut stride), p(&mut h), p(&mut inter), p(&mut tk),
        ];
        self.launch(
            self.kernels.nemochonk_moe_w2_mxfp4_grouped,
            (n_launch_work, h.div_ceil(64), 1),
            256,
            &mut w2args,
            stream,
            "launch(nemochonk_moe_w2_mxfp4_grouped)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_router_moe_mxfp4_grouped(
        &self,
        mid: DeviceBuf,
        tmp: DeviceBuf,
        z_in: DeviceBuf,
        xscratch: DeviceBuf,
        route: DeviceBuf,
        router_logits: DeviceBuf,
        router_biases: DeviceBuf,
        routed_scale: f32,
        bias_in_logit_space: bool,
        num_experts: usize,
        slot_table: DeviceBuf,
        pool: DeviceBuf,
        desc: DeviceBuf,
        rows: usize,
        params: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || params.top_k == 0 {
            return Ok(());
        }
        if rows > 16 || num_experts != 512 || params.top_k != 10 {
            self.nemochonk_router_topk10(
                route,
                router_logits,
                router_biases,
                routed_scale,
                bias_in_logit_space,
                num_experts,
                rows,
                stream,
            )?;
            return self.nemochonk_moe_mxfp4_grouped(
                mid, tmp, z_in, xscratch, route, slot_table, pool, desc, rows, params, stream,
            );
        }
        if params.hidden_size % 32 != 0 || params.intermediate_size % 32 != 0 {
            return Err(SmallTideError::Unsupported(format!(
                "nemochonk_router_moe_mxfp4_grouped requires H & I multiples of 32 (H={}, I={})",
                params.hidden_size, params.intermediate_size
            )));
        }
        let total_pairs = rows * params.top_k;
        let pairs_bytes = total_pairs * 4;
        if desc.size_bytes < pairs_bytes + 16 {
            return Err(SmallTideError::Backend {
                backend: "hip",
                message: format!("nemochonk_router_moe_mxfp4_grouped: desc {}B too small for {total_pairs} pairs", desc.size_bytes),
            });
        }
        let avail_work = (desc.size_bytes - pairs_bytes) / 16;
        let worst_work = total_pairs.min(total_pairs / 16 + 512).max(1);
        let max_work = worst_work.min(avail_work).max(1);
        let n_launch_work = max_work as u32;
        let pairs_off_bytes = max_work * 16;

        let (mut pdesc, mut proute, mut px16, mut plogits, mut pbiases, mut pslot, mut pzin) = (
            self.dev_ptr(desc)?,
            self.dev_ptr(route)?,
            self.dev_ptr(xscratch)?,
            self.dev_ptr(router_logits)?,
            self.dev_ptr(router_biases)?,
            self.dev_ptr(slot_table)?,
            self.dev_ptr(z_in)?,
        );
        let (mut sc_f, mut bls, mut r, mut h, mut po_u32, mut mw, mut nlw) = (
            routed_scale,
            u32::from(bias_in_logit_space),
            rows as u32,
            params.hidden_size as u32,
            (pairs_off_bytes / 4) as u32,
            max_work as u32,
            n_launch_work,
        );
        let mut gargs = [
            p(&mut pdesc), p(&mut proute), p(&mut px16), p(&mut plogits),
            p(&mut pbiases), p(&mut pslot), p(&mut pzin),
            p(&mut sc_f), p(&mut bls), p(&mut r), p(&mut h),
            p(&mut po_u32), p(&mut mw), p(&mut nlw),
        ];
        self.launch(
            self.kernels.nemochonk_router_topk10_group_512_f32,
            (1, 1, 1),
            512,
            &mut gargs,
            stream,
            "launch(nemochonk_router_topk10_group_512)",
        )?;

        let (mut pmid, mut ptmp, mut ppool) = (
            self.dev_ptr(mid)?,
            self.dev_ptr(tmp)?,
            self.dev_ptr(pool)?,
        );
        let mut ppairs = unsafe { (pdesc as *mut u8).add(pairs_off_bytes) as *mut c_void };
        let (mut stride, mut inter, mut tk) = (
            params.expert_stride_bytes as u64,
            params.intermediate_size as u32,
            params.top_k as u32,
        );
        let bm_off = (pairs_off_bytes + pairs_bytes).next_multiple_of(64);
        let use_bm = rows <= 8
            && params.intermediate_size == 4096
            && desc.size_bytes >= bm_off + max_work * 512
            && env_cached("SMALLTIDE_MOE_W2_BM").map_or(true, |v| v.trim() != "0");
        if use_bm {
            let mut pbm = unsafe { (pdesc as *mut u8).add(bm_off) as *mut c_void };
            let mut eps = sparse_w2_eps();
            let mut w1args = [
                p(&mut pmid), p(&mut px16), p(&mut ppool), p(&mut pdesc), p(&mut ppairs),
                p(&mut pbm), p(&mut stride), p(&mut h), p(&mut inter), p(&mut tk), p(&mut eps),
            ];
            self.launch(
                self.kernels.nemochonk_moe_w1_mxfp4_grouped_bm,
                (n_launch_work, inter.div_ceil(64), 1),
                128,
                &mut w1args,
                stream,
                "launch(nemochonk_moe_w1_mxfp4_grouped_bm)",
            )?;
            let mut w2args = [
                p(&mut ptmp), p(&mut pmid), p(&mut ppool), p(&mut pdesc), p(&mut ppairs),
                p(&mut pbm), p(&mut stride), p(&mut h), p(&mut inter), p(&mut tk),
            ];
            return self.launch(
                self.kernels.nemochonk_moe_w2_mxfp4_grouped_bm,
                (n_launch_work, h.div_ceil(64), 1),
                256,
                &mut w2args,
                stream,
                "launch(nemochonk_moe_w2_mxfp4_grouped_bm)",
            );
        }
        let mut w1args = [
            p(&mut pmid), p(&mut px16), p(&mut ppool), p(&mut pdesc), p(&mut ppairs),
            p(&mut stride), p(&mut h), p(&mut inter), p(&mut tk),
        ];
        self.launch(
            self.kernels.nemochonk_moe_w1_mxfp4_grouped,
            (n_launch_work, inter.div_ceil(64), 1),
            128,
            &mut w1args,
            stream,
            "launch(nemochonk_moe_w1_mxfp4_grouped)",
        )?;

        let mut w2args = [
            p(&mut ptmp), p(&mut pmid), p(&mut ppool), p(&mut pdesc), p(&mut ppairs),
            p(&mut stride), p(&mut h), p(&mut inter), p(&mut tk),
        ];
        self.launch(
            self.kernels.nemochonk_moe_w2_mxfp4_grouped,
            (n_launch_work, h.div_ceil(64), 1),
            256,
            &mut w2args,
            stream,
            "launch(nemochonk_moe_w2_mxfp4_grouped)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_moe_reduce_norm(
        &self,
        out: DeviceBuf,
        tmp: DeviceBuf,
        route: DeviceBuf,
        renorm_slot_table: Option<DeviceBuf>,
        norm_w: DeviceBuf,
        rows: usize,
        hidden: usize,
        top_k: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut po, mut pt, mut pr, mut prst, mut pnw) = (
            self.dev_ptr(out)?,
            self.dev_ptr(tmp)?,
            self.dev_ptr(route)?,
            self.opt_dev_ptr(renorm_slot_table)?,
            self.dev_ptr(norm_w)?,
        );
        let (mut r, mut h, mut tk, mut ep) = (rows as u32, hidden as u32, top_k as u32, eps);
        let mut args = [
            p(&mut po), p(&mut pt), p(&mut pr), p(&mut prst), p(&mut pnw),
            p(&mut r), p(&mut h), p(&mut tk), p(&mut ep),
        ];
        self.launch(
            self.kernels.nemochonk_moe_reduce_norm_f32,
            (r, 1, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_moe_reduce_norm)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_mtp_input_norm_cat(
        &self,
        out_cat: DeviceBuf,
        emb_in: DeviceBuf,
        h_in: DeviceBuf,
        norm_e_w: DeviceBuf,
        norm_h_w: DeviceBuf,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut poc, mut pe, mut ph, mut pnew, mut pnhw) = (
            self.dev_ptr(out_cat)?,
            self.dev_ptr(emb_in)?,
            self.dev_ptr(h_in)?,
            self.dev_ptr(norm_e_w)?,
            self.dev_ptr(norm_h_w)?,
        );
        let (mut r, mut h, mut ep) = (rows as u32, hidden as u32, eps);
        let mut args = [
            p(&mut poc), p(&mut pe), p(&mut ph), p(&mut pnew), p(&mut pnhw),
            p(&mut r), p(&mut h), p(&mut ep),
        ];
        self.launch(
            self.kernels.nemochonk_mtp_input_norm_cat_f32,
            (2, r, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_mtp_input_norm_cat)",
        )
    }

    fn supports_nemochonk_zero_sync_draft(&self) -> bool {
        env_cached("SMALLTIDE_ZERO_SYNC_DRAFT").map_or(true, |v| v.trim() != "0")
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_embed_from_dev_id_bf16(
        &self,
        out: DeviceBuf,
        emb_bf16: DeviceBuf,
        token_ids: DeviceBuf,
        count: usize,
        hidden: usize,
        vocab_cap: usize,
        stream: Stream,
    ) -> Result<()> {
        if count == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut po, mut pe, mut pt) = (
            self.dev_ptr(out)?,
            self.dev_ptr(emb_bf16)?,
            self.dev_ptr(token_ids)?,
        );
        let (mut c, mut h, mut vc) = (count as u32, hidden as u32, vocab_cap as u32);
        let mut args = [p(&mut po), p(&mut pe), p(&mut pt), p(&mut c), p(&mut h), p(&mut vc)];
        self.launch(
            self.kernels.nemochonk_embed_from_dev_id_bf16,
            (c, hidden.div_ceil(1024) as u32, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_embed_from_dev_id_bf16)",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_sample_filtered_topp_minp(
        &self,
        out_token: DeviceBuf,
        out_q_slot: DeviceBuf,
        in_cnt: DeviceBuf,
        in_ids: DeviceBuf,
        in_vals: DeviceBuf,
        logits_fallback: DeviceBuf,
        vocab: usize,
        cap: usize,
        inv_t: f32,
        top_p: f32,
        top_k: usize,
        min_p: f32,
        uniform_u: f32,
        stream: Stream,
    ) -> Result<()> {
        let (mut pt, mut pq, mut pc, mut pi, mut pv, mut pl) = (
            self.dev_ptr(out_token)?,
            self.dev_ptr(out_q_slot)?,
            self.dev_ptr(in_cnt)?,
            self.dev_ptr(in_ids)?,
            self.dev_ptr(in_vals)?,
            self.dev_ptr(logits_fallback)?,
        );
        let (mut vv, mut cc, mut it, mut tp, mut tk, mut mp, mut uu) = (
            vocab as u32,
            cap as u32,
            inv_t,
            top_p,
            top_k as u32,
            min_p,
            uniform_u,
        );
        let mut args = [
            p(&mut pt), p(&mut pq), p(&mut pc), p(&mut pi), p(&mut pv), p(&mut pl),
            p(&mut vv), p(&mut cc), p(&mut it), p(&mut tp), p(&mut tk), p(&mut mp), p(&mut uu),
        ];
        self.launch(
            self.kernels.nemochonk_sample_filtered_topp_minp,
            (1, 1, 1),
            256,
            &mut args,
            stream,
            "launch(nemochonk_sample_filtered_topp_minp)",
        )
    }
}

/// Kernel-argument pointer helper. Also registers the pointee size for the
/// deferred-launch (AutoGraph) collector, exactly like the CUDA backend's `arg()`.
#[inline]
fn p<T>(v: &mut T) -> *mut c_void {
    if HIP_AUTO_GRAPH_ACTIVE.load(Ordering::Relaxed) > 0 {
        ARG_SIZES.with(|s| {
            let mut s = s.borrow_mut();
            s.push((v as *mut T as usize, std::mem::size_of::<T>() as u32));
            // Bound the registry; launches copy at most 32 argument values, so keeping
            // the newest 2048 registrations is far more than any single collect can need.
            if s.len() > 4096 {
                s.drain(..2048);
            }
        });
    }
    v as *mut T as *mut c_void
}
