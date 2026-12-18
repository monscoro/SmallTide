//! Qwen4 QSA Paged FP8 KV Cache Pool — re-exported from the shared model-agnostic
//! `smalltide_tide::fp8_kv_pool` (`64` tokens/page, min-heap packing, zero-spike elastic resize,
//! batched pinned-DMA snapshots).

pub use smalltide_tide::fp8_kv_pool::{
    d2h_via_pinned, fp8_kv_bytes_per_page as qwen4_kv_bytes_per_page, h2d_via_pinned,
    Fp8KvPagesSnapshot as Qwen4KvPagesSnapshot, Fp8KvPool as Qwen4KvPool,
    FP8_KV_PAGE_POS as QWEN4_KV_PAGE_POS,
};
