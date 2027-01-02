//! NVIDIA CUDA Driver API compute backend for SmallTide (targeting RTX 5070 Ti / Blackwell `sm_120`).
//!
//! Dynamically loads `nvcuda.dll` (Windows) or `libcuda.so.1` (Linux) via `libloading` so end-user
//! releases require only the standard NVIDIA GeForce driver (no CUDA Toolkit DLLs needed at runtime).

pub mod backend;
pub mod cublaslt_ffi;
pub mod ffi;
#[cfg(windows)]
pub mod wddm;

pub use backend::{CudaBackend, Glm5DsaPagedSlice, Glm5KdaMultiSlice};
pub use ffi::{CudaDeviceSummary, CudaRuntime};
