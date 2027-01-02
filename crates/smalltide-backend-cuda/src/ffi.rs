//! Dynamic loader for the NVIDIA CUDA Driver API (`nvcuda.dll` on Windows, `libcuda.so.1` on Linux).
//!
//! Zero build-time link dependency on CUDA SDK libraries: loads the GeForce display driver's
//! `nvcuda.dll` directly and binds the exact Driver API subset needed for memory, VMM paging,
//! streams, events, async DMA, CUDA Graphs, and embedded `.cubin` kernel launches.

use libloading::{Library, Symbol};
use smalltide_core::{Result, SmallTideError};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::Arc;

pub type CuResult = c_int;
pub type CuDevice = c_int;
pub type CuDevicePtr = u64;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuStream = *mut c_void;
pub type CuEvent = *mut c_void;
pub type CuGraph = *mut c_void;
pub type CuGraphExec = *mut c_void;
pub type CuGraphNode = *mut c_void;

/// `CUDA_KERNEL_NODE_PARAMS_v2`.
#[repr(C)]
pub struct CuKernelNodeParams {
    pub func: CuFunction,
    pub grid_x: c_uint,
    pub grid_y: c_uint,
    pub grid_z: c_uint,
    pub block_x: c_uint,
    pub block_y: c_uint,
    pub block_z: c_uint,
    pub shared_mem_bytes: c_uint,
    pub kernel_params: *mut *mut c_void,
    pub extra: *mut *mut c_void,
    pub kern: *mut c_void,
    pub ctx: CuContext,
}
pub type CuMemGenericAllocationHandle = u64;

pub const CUDA_SUCCESS: CuResult = 0;
pub const CUDA_ERROR_NOT_READY: CuResult = 600;

pub const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub const CU_DEVICE_ATTRIBUTE_INTEGRATED: c_int = 18;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;
pub const CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED: c_int = 102;
pub const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;

pub const CU_MEMHOSTALLOC_PORTABLE: c_uint = 0x01;
pub const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 0x02;
pub const CU_STREAM_NON_BLOCKING: c_uint = 0x01;
pub const CU_EVENT_DISABLE_TIMING: c_uint = 0x02;
pub const CU_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;

pub const CU_GRAPH_DEPENDENCY_TYPE_DEFAULT: u8 = 0;
pub const CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC: u8 = 1;
pub const CU_GRAPH_KERNEL_NODE_PORT_DEFAULT: u8 = 0;
pub const CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC: u8 = 1;
pub const CU_GRAPH_KERNEL_NODE_PORT_LAUNCH_ORDER: u8 = 2;

/// `CUtensorMap`: 128-byte, 64-byte aligned opaque TMA descriptor populated by `cuTensorMapEncodeTiled`.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct CuTensorMap(pub [u64; 16]);

pub const CU_TENSOR_MAP_DATA_TYPE_UINT8: c_int = 0;
pub const CU_TENSOR_MAP_DATA_TYPE_BFLOAT16: c_int = 9;
pub const CU_TENSOR_MAP_INTERLEAVE_NONE: c_int = 0;
pub const CU_TENSOR_MAP_SWIZZLE_64B: c_int = 2;
pub const CU_TENSOR_MAP_L2_PROMOTION_L2_256B: c_int = 3;
pub const CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE: c_int = 0;

pub const CU_LIMIT_PERSISTING_L2_CACHE_SIZE: c_int = 6;
pub const CU_STREAM_ATTRIBUTE_ACCESS_POLICY_WINDOW: c_int = 1;
pub const CU_ACCESS_PROPERTY_NORMAL: c_int = 0;
pub const CU_ACCESS_PROPERTY_STREAMING: c_int = 1;
pub const CU_ACCESS_PROPERTY_PERSISTING: c_int = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuAccessPolicyWindow {
    pub base_ptr: *mut c_void,
    pub num_bytes: usize,
    pub hit_ratio: f32,
    pub hit_prop: c_int,
    pub miss_prop: c_int,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuStreamAttrValue {
    pub access_policy_window: CuAccessPolicyWindow,
    pub _pad: [u64; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CuGraphEdgeData {
    pub from_port: u8,
    pub to_port: u8,
    pub dep_type: u8,
    pub reserved: [u8; 5],
}

// Embedded `.cubin` images compiled by `build.rs`, keyed by CUDA arch (`"sm_120"`, ...).
include!(concat!(env!("OUT_DIR"), "/cubin_table.rs"));

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuMemLocation {
    pub loc_type: c_int, // 1 = CU_MEM_LOCATION_TYPE_DEVICE
    pub id: c_int,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuMemAllocationProp {
    pub alloc_type: c_int,            // 1 = CU_MEM_ALLOCATION_TYPE_PINNED
    pub requested_handle_types: c_int, // 0 = CU_MEM_HANDLE_TYPE_NONE
    pub location: CuMemLocation,
    pub win32_handle_meta_data: *mut c_void,
    pub alloc_flags: CuMemAllocFlags,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct CuMemAllocFlags {
    pub compression_type: u8,
    pub gpu_direct_rdma_writes_ordering: u8,
    pub usage: u16,
    pub reserved: [u8; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CuMemAccessDesc {
    pub location: CuMemLocation,
    pub flags: c_int, // 3 = CU_MEM_ACCESS_FLAGS_PROT_READWRITE
}

#[derive(Debug, Clone)]
pub struct CudaDeviceSummary {
    pub index: i32,
    pub name: String,
    pub arch_name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub sm_count: i32,
    /// Shared memory a block may ask for after opting in (bytes); 0 when the driver does not say.
    pub max_shared_optin: i32,
    pub total_vram_bytes: usize,
    pub supports_vmm: bool,
    /// True on unified-memory / integrated GPUs (`CU_DEVICE_ATTRIBUTE_INTEGRATED != 0`, e.g. GB10 / Jetson).
    pub is_integrated: bool,
}

pub fn check_cu(code: CuResult, what: &str) -> Result<()> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        Err(SmallTideError::Backend {
            backend: "cuda",
            message: format!("{what} failed with CUresult={code}"),
        })
    }
}

pub fn select_cubin_for_arch(arch: &str) -> (&'static str, &'static [u8]) {
    for &(name, bytes) in EMBEDDED_CUBINS {
        if name == arch && !bytes.is_empty() {
            return (name, bytes);
        }
    }
    for &(name, bytes) in EMBEDDED_CUBINS {
        if !bytes.is_empty() {
            return (name, bytes);
        }
    }
    EMBEDDED_CUBINS.first().copied().unwrap_or(("sm_120", &[]))
}

#[allow(dead_code)]
pub struct CudaRuntime {
    _lib: Arc<Library>,
    pub cu_init: unsafe extern "C" fn(c_uint) -> CuResult,
    pub cu_driver_get_version: unsafe extern "C" fn(*mut c_int) -> CuResult,
    pub cu_device_get_count: unsafe extern "C" fn(*mut c_int) -> CuResult,
    pub cu_device_get: unsafe extern "C" fn(*mut CuDevice, c_int) -> CuResult,
    pub cu_device_get_name: unsafe extern "C" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    pub cu_device_get_attribute: unsafe extern "C" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    pub cu_device_total_mem: unsafe extern "C" fn(*mut usize, CuDevice) -> CuResult,

    pub cu_ctx_create: unsafe extern "C" fn(*mut CuContext, c_uint, CuDevice) -> CuResult,
    pub cu_ctx_set_current: unsafe extern "C" fn(CuContext) -> CuResult,
    pub cu_ctx_destroy: unsafe extern "C" fn(CuContext) -> CuResult,
    pub cu_mem_get_info: unsafe extern "C" fn(*mut usize, *mut usize) -> CuResult,

    pub cu_mem_alloc: unsafe extern "C" fn(*mut CuDevicePtr, usize) -> CuResult,
    pub cu_mem_free: unsafe extern "C" fn(CuDevicePtr) -> CuResult,
    pub cu_mem_host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> CuResult,
    pub cu_mem_host_get_device_pointer: unsafe extern "C" fn(*mut CuDevicePtr, *mut c_void, c_uint) -> CuResult,
    pub cu_mem_free_host: unsafe extern "C" fn(*mut c_void) -> CuResult,

    pub cu_stream_create: unsafe extern "C" fn(*mut CuStream, c_uint) -> CuResult,
    pub cu_stream_create_with_priority: Option<unsafe extern "C" fn(*mut CuStream, c_uint, c_int) -> CuResult>,
    pub cu_ctx_get_stream_priority_range: Option<unsafe extern "C" fn(*mut c_int, *mut c_int) -> CuResult>,
    pub cu_stream_destroy: unsafe extern "C" fn(CuStream) -> CuResult,
    pub cu_stream_synchronize: unsafe extern "C" fn(CuStream) -> CuResult,
    /// `cuStreamQuery`: non-blocking; under WDDM it also submits the queued launches.
    pub cu_stream_query: Option<unsafe extern "C" fn(CuStream) -> CuResult>,
    pub cu_stream_wait_event: unsafe extern "C" fn(CuStream, CuEvent, c_uint) -> CuResult,

    pub cu_event_create: unsafe extern "C" fn(*mut CuEvent, c_uint) -> CuResult,
    pub cu_event_destroy: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub cu_event_record: unsafe extern "C" fn(CuEvent, CuStream) -> CuResult,
    pub cu_event_synchronize: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub cu_event_query: unsafe extern "C" fn(CuEvent) -> CuResult,
    pub cu_event_elapsed_time: unsafe extern "C" fn(*mut f32, CuEvent, CuEvent) -> CuResult,

    pub cu_memcpy_h2d_async: unsafe extern "C" fn(CuDevicePtr, *const c_void, usize, CuStream) -> CuResult,
    pub cu_memcpy_d2h_async: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize, CuStream) -> CuResult,
    pub cu_memcpy_d2d_async: unsafe extern "C" fn(CuDevicePtr, CuDevicePtr, usize, CuStream) -> CuResult,
    pub cu_memcpy_d2h: unsafe extern "C" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,

    pub cu_module_load_data: unsafe extern "C" fn(*mut CuModule, *const c_void) -> CuResult,
    pub cu_module_get_function: unsafe extern "C" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    pub cu_module_unload: unsafe extern "C" fn(CuModule) -> CuResult,
    /// `cuFuncSetAttribute(func, attribute, value)`: raises a kernel's dynamic shared memory limit.
    pub cu_func_set_attribute: Option<unsafe extern "C" fn(CuFunction, c_int, c_int) -> CuResult>,
    pub cu_launch_kernel: unsafe extern "C" fn(
        CuFunction,
        c_uint, c_uint, c_uint,
        c_uint, c_uint, c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,

    // Optional VMM symbols (CUDA 10.2+, supported on all RTX 30/40/50 cards)
    pub cu_mem_get_alloc_granularity: Option<unsafe extern "C" fn(*mut usize, *const CuMemAllocationProp, c_int) -> CuResult>,
    pub cu_mem_address_reserve: Option<unsafe extern "C" fn(*mut CuDevicePtr, usize, usize, CuDevicePtr, u64) -> CuResult>,
    pub cu_mem_address_free: Option<unsafe extern "C" fn(CuDevicePtr, usize) -> CuResult>,
    pub cu_mem_create: Option<unsafe extern "C" fn(*mut CuMemGenericAllocationHandle, usize, *const CuMemAllocationProp, u64) -> CuResult>,
    pub cu_mem_release: Option<unsafe extern "C" fn(CuMemGenericAllocationHandle) -> CuResult>,
    pub cu_mem_map: Option<unsafe extern "C" fn(CuDevicePtr, usize, usize, CuMemGenericAllocationHandle, u64) -> CuResult>,
    pub cu_mem_unmap: Option<unsafe extern "C" fn(CuDevicePtr, usize) -> CuResult>,
    pub cu_mem_set_access: Option<unsafe extern "C" fn(CuDevicePtr, usize, *const CuMemAccessDesc, usize) -> CuResult>,

    // Optional CUDA Graph symbols
    pub cu_stream_begin_capture: Option<unsafe extern "C" fn(CuStream, c_int) -> CuResult>,
    pub cu_stream_end_capture: Option<unsafe extern "C" fn(CuStream, *mut CuGraph) -> CuResult>,
    pub cu_graph_instantiate: Option<unsafe extern "C" fn(*mut CuGraphExec, CuGraph, u64) -> CuResult>,
    pub cu_graph_launch: Option<unsafe extern "C" fn(CuGraphExec, CuStream) -> CuResult>,
    pub cu_graph_exec_destroy: Option<unsafe extern "C" fn(CuGraphExec) -> CuResult>,
    pub cu_ctx_set_limit: Option<unsafe extern "C" fn(c_int, usize) -> CuResult>,
    pub cu_stream_set_attribute: Option<unsafe extern "C" fn(CuStream, c_int, *const CuStreamAttrValue) -> CuResult>,
    pub cu_ctx_reset_persisting_l2_cache: Option<unsafe extern "C" fn() -> CuResult>,
    pub cu_graph_destroy: Option<unsafe extern "C" fn(CuGraph) -> CuResult>,
    pub cu_graph_create: Option<unsafe extern "C" fn(*mut CuGraph, c_uint) -> CuResult>,
    pub cu_graph_add_kernel_node: Option<unsafe extern "C" fn(*mut CuGraphNode, CuGraph, *const CuGraphNode, usize, *const CuKernelNodeParams) -> CuResult>,
    pub cu_graph_add_dependencies_v2: Option<unsafe extern "C" fn(CuGraph, *const CuGraphNode, *const CuGraphNode, *const CuGraphEdgeData, usize) -> CuResult>,
    pub cu_graph_add_event_record_node: Option<unsafe extern "C" fn(*mut CuGraphNode, CuGraph, *const CuGraphNode, usize, CuEvent) -> CuResult>,
    pub cu_graph_exec_kernel_node_set_params: Option<unsafe extern "C" fn(CuGraphExec, CuGraphNode, *const CuKernelNodeParams) -> CuResult>,

    // Optional GPU stream wait on mapped host flag
    pub cu_stream_wait_value32: Option<unsafe extern "C" fn(CuStream, CuDevicePtr, u32, c_uint) -> CuResult>,

    // Optional TMA tensor map encoder (CUDA 12.0+, Blackwell sm_120/sm_121)
    pub cu_tensor_map_encode_tiled: Option<
        unsafe extern "C" fn(
            *mut CuTensorMap,
            c_int,
            c_uint,
            *mut c_void,
            *const u64,
            *const u64,
            *const c_uint,
            *const c_uint,
            c_int,
            c_int,
            c_int,
            c_int,
        ) -> CuResult,
    >,
}

unsafe impl Send for CudaRuntime {}
unsafe impl Sync for CudaRuntime {}

impl CudaRuntime {
    pub fn load() -> Result<Self> {
        let lib_name = if cfg!(windows) { "nvcuda.dll" } else { "libcuda.so.1" };
        let lib = unsafe { Library::new(lib_name) }
            .or_else(|first_err| {
                #[cfg(target_os = "linux")]
                {
                    // WSL2 / SaladCloud containers mount the Windows host CUDA driver under /usr/lib/wsl/lib.
                    for fallback in [
                        "/usr/lib/wsl/lib/libcuda.so.1",
                        "/usr/lib/x86_64-linux-gnu/libcuda.so.1",
                        "/usr/lib64/libcuda.so.1",
                    ] {
                        if let Ok(l) = unsafe { Library::new(fallback) } {
                            return Ok(l);
                        }
                    }
                }
                Err(first_err)
            })
            .map_err(|e| SmallTideError::Backend {
                backend: "cuda",
                message: format!("failed to load {lib_name}: {e}"),
            })?;
        let lib = Arc::new(lib);
        macro_rules! sym {
            ($name:literal) => {{
                let s: Symbol<_> = unsafe { lib.get($name) }.map_err(|e| SmallTideError::Backend {
                    backend: "cuda",
                    message: format!("missing CUDA driver symbol {}: {e}", String::from_utf8_lossy($name)),
                })?;
                *s
            }};
        }
        macro_rules! opt_sym {
            ($name:literal) => {{
                unsafe { lib.get($name) }.ok().map(|s: Symbol<_>| *s)
            }};
        }

        let rt = Self {
            _lib: lib.clone(),
            cu_init: sym!(b"cuInit\0"),
            cu_driver_get_version: sym!(b"cuDriverGetVersion\0"),
            cu_device_get_count: sym!(b"cuDeviceGetCount\0"),
            cu_device_get: sym!(b"cuDeviceGet\0"),
            cu_device_get_name: sym!(b"cuDeviceGetName\0"),
            cu_device_get_attribute: sym!(b"cuDeviceGetAttribute\0"),
            cu_device_total_mem: sym!(b"cuDeviceTotalMem_v2\0"),
            cu_ctx_create: sym!(b"cuCtxCreate_v2\0"),
            cu_ctx_set_current: sym!(b"cuCtxSetCurrent\0"),
            cu_ctx_destroy: sym!(b"cuCtxDestroy_v2\0"),
            cu_mem_get_info: sym!(b"cuMemGetInfo_v2\0"),
            cu_mem_alloc: sym!(b"cuMemAlloc_v2\0"),
            cu_mem_free: sym!(b"cuMemFree_v2\0"),
            cu_mem_host_alloc: sym!(b"cuMemHostAlloc\0"),
            cu_mem_host_get_device_pointer: sym!(b"cuMemHostGetDevicePointer_v2\0"),
            cu_mem_free_host: sym!(b"cuMemFreeHost\0"),
            cu_stream_create: sym!(b"cuStreamCreate\0"),
            cu_stream_create_with_priority: opt_sym!(b"cuStreamCreateWithPriority\0"),
            cu_ctx_get_stream_priority_range: opt_sym!(b"cuCtxGetStreamPriorityRange\0"),
            cu_stream_destroy: sym!(b"cuStreamDestroy_v2\0"),
            cu_stream_synchronize: sym!(b"cuStreamSynchronize\0"),
            cu_stream_query: opt_sym!(b"cuStreamQuery\0"),
            cu_stream_wait_event: sym!(b"cuStreamWaitEvent\0"),
            cu_event_create: sym!(b"cuEventCreate\0"),
            cu_event_destroy: sym!(b"cuEventDestroy_v2\0"),
            cu_event_record: sym!(b"cuEventRecord\0"),
            cu_event_synchronize: sym!(b"cuEventSynchronize\0"),
            cu_event_query: sym!(b"cuEventQuery\0"),
            cu_event_elapsed_time: sym!(b"cuEventElapsedTime\0"),
            cu_memcpy_h2d_async: sym!(b"cuMemcpyHtoDAsync_v2\0"),
            cu_memcpy_d2h_async: sym!(b"cuMemcpyDtoHAsync_v2\0"),
            cu_memcpy_d2d_async: sym!(b"cuMemcpyDtoDAsync_v2\0"),
            cu_memcpy_d2h: sym!(b"cuMemcpyDtoH_v2\0"),
            cu_module_load_data: sym!(b"cuModuleLoadData\0"),
            cu_module_get_function: sym!(b"cuModuleGetFunction\0"),
            cu_module_unload: sym!(b"cuModuleUnload\0"),
            cu_func_set_attribute: opt_sym!(b"cuFuncSetAttribute\0"),
            cu_launch_kernel: sym!(b"cuLaunchKernel\0"),
            cu_mem_get_alloc_granularity: opt_sym!(b"cuMemGetAllocationGranularity\0"),
            cu_mem_address_reserve: opt_sym!(b"cuMemAddressReserve\0"),
            cu_mem_address_free: opt_sym!(b"cuMemAddressFree\0"),
            cu_mem_create: opt_sym!(b"cuMemCreate\0"),
            cu_mem_release: opt_sym!(b"cuMemRelease\0"),
            cu_mem_map: opt_sym!(b"cuMemMap\0"),
            cu_mem_unmap: opt_sym!(b"cuMemUnmap\0"),
            cu_mem_set_access: opt_sym!(b"cuMemSetAccess\0"),
            cu_graph_add_event_record_node: opt_sym!(b"cuGraphAddEventRecordNode\0"),
            cu_stream_begin_capture: opt_sym!(b"cuStreamBeginCapture_v2\0"),
            cu_stream_end_capture: opt_sym!(b"cuStreamEndCapture\0"),
            cu_graph_instantiate: opt_sym!(b"cuGraphInstantiateWithFlags\0"),
            cu_graph_launch: opt_sym!(b"cuGraphLaunch\0"),
            cu_ctx_set_limit: opt_sym!(b"cuCtxSetLimit\0"),
            cu_stream_set_attribute: opt_sym!(b"cuStreamSetAttribute\0"),
            cu_ctx_reset_persisting_l2_cache: opt_sym!(b"cuCtxResetPersistingL2Cache\0"),
            cu_graph_exec_destroy: opt_sym!(b"cuGraphExecDestroy\0"),
            cu_graph_destroy: opt_sym!(b"cuGraphDestroy\0"),
            cu_graph_create: opt_sym!(b"cuGraphCreate\0"),
            cu_graph_add_kernel_node: opt_sym!(b"cuGraphAddKernelNode_v2\0"),
            cu_graph_add_dependencies_v2: opt_sym!(b"cuGraphAddDependencies_v2\0"),
            cu_graph_exec_kernel_node_set_params: opt_sym!(b"cuGraphExecKernelNodeSetParams_v2\0"),
            cu_stream_wait_value32: opt_sym!(b"cuStreamWaitValue32_v2\0"),
            cu_tensor_map_encode_tiled: opt_sym!(b"cuTensorMapEncodeTiled\0"),
        };
        check_cu(unsafe { (rt.cu_init)(0) }, "cuInit")?;
        Ok(rt)
    }

    pub fn driver_version(&self) -> Result<i32> {
        let mut v = 0;
        check_cu(unsafe { (self.cu_driver_get_version)(&mut v) }, "cuDriverGetVersion")?;
        Ok(v)
    }

    pub fn device_count(&self) -> Result<i32> {
        let mut n = 0;
        check_cu(unsafe { (self.cu_device_get_count)(&mut n) }, "cuDeviceGetCount")?;
        Ok(n)
    }

    pub fn probe_devices(&self) -> Result<Vec<CudaDeviceSummary>> {
        let n = self.device_count()?;
        let mut out = Vec::with_capacity(n.max(0) as usize);
        for idx in 0..n {
            let mut dev: CuDevice = 0;
            check_cu(unsafe { (self.cu_device_get)(&mut dev, idx) }, "cuDeviceGet")?;
            let mut name_buf = [0 as c_char; 256];
            check_cu(
                unsafe { (self.cu_device_get_name)(name_buf.as_mut_ptr(), name_buf.len() as c_int, dev) },
                "cuDeviceGetName",
            )?;
            let name = unsafe { CStr::from_ptr(name_buf.as_ptr()) }.to_string_lossy().into_owned();
            let mut cc_major = 0;
            let mut cc_minor = 0;
            let mut sm_count = 0;
            let mut vmm = 0;
            let mut integrated = 0;
            let mut max_shared_optin = 0;
            unsafe {
                let _ = (self.cu_device_get_attribute)(&mut max_shared_optin, CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, dev);
                let _ = (self.cu_device_get_attribute)(&mut cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
                let _ = (self.cu_device_get_attribute)(&mut cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
                let _ = (self.cu_device_get_attribute)(&mut sm_count, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
                let _ = (self.cu_device_get_attribute)(&mut vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, dev);
                let _ = (self.cu_device_get_attribute)(&mut integrated, CU_DEVICE_ATTRIBUTE_INTEGRATED, dev);
            }
            let mut total_vram_bytes = 0usize;
            check_cu(unsafe { (self.cu_device_total_mem)(&mut total_vram_bytes, dev) }, "cuDeviceTotalMem")?;
            out.push(CudaDeviceSummary {
                index: idx,
                name,
                arch_name: format!("sm_{cc_major}{cc_minor}"),
                cc_major,
                cc_minor,
                sm_count,
                max_shared_optin,
                total_vram_bytes,
                supports_vmm: vmm != 0,
                is_integrated: integrated != 0,
            });
        }
        Ok(out)
    }

    pub fn get_function(&self, module: CuModule, name: &str) -> Result<CuFunction> {
        let cname = CString::new(name).map_err(|_| SmallTideError::Backend {
            backend: "cuda",
            message: format!("invalid kernel name {name:?}"),
        })?;
        let mut func: CuFunction = std::ptr::null_mut();
        check_cu(
            unsafe { (self.cu_module_get_function)(&mut func, module, cname.as_ptr()) },
            &format!("cuModuleGetFunction({name})"),
        )?;
        Ok(func)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubin_table_has_blackwell_entry() {
        assert!(!EMBEDDED_CUBINS.is_empty());
        assert!(EMBEDDED_CUBINS.iter().any(|&(name, _)| name == "sm_120"));
    }
}
