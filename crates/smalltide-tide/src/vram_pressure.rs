//! Model-agnostic OS VRAM-Pressure Hysteresis Controller (Windows WDDM DXGI & Linux amdgpu sysfs).
//!
//! Encapsulates:
//! - Transient pressure slack & debounce (`shrink_trigger_bytes`, `urgent_trigger_bytes`, `shrink_delay`)
//! - Step-quantized shrink targets (`step_bytes`, default 512 MiB) so pool resizes never thrash
//! - Sustained-idle regrow hysteresis (`regrow_delay`, default 12s) capped strictly at
//!   `baseline_pool_slots - elastic_kv_borrowed_slots`.

use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, Default)]
pub struct VramPressureStats {
    pub enabled: bool,
    pub baseline_pool_slots: usize,
    pub current_pool_slots: usize,
    pub yielded_slots: usize,
    pub shrinks: u64,
    pub regrows: u64,
    pub last_usage_mib: u64,
    pub last_budget_mib: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VramPressureAction {
    None,
    Shrink { new_vram_cap: usize },
    Regrow { new_vram_cap: usize },
}

#[derive(Debug, Clone, Copy)]
pub struct VramPoolSnapshot {
    pub total_experts: usize,
    pub slab_bytes: usize,
    pub cur_vram_cap: usize,
    pub cur_ring_cap: usize,
    pub ring_when_paged: usize,
    pub max_allowed_pool_slots: usize,
}

pub struct VramPressureController {
    pub enabled: bool,
    pub baseline_pool_slots: usize,
    pub min_vram_cap: usize,
    pub step_bytes: usize,
    pub target_margin_bytes: i64,
    pub shrink_trigger_bytes: i64,
    pub urgent_trigger_bytes: i64,
    pub shrink_delay: Duration,
    pub regrow_delay: Duration,
    pub budget_override_bytes: u64,
    pub last_check: Option<Instant>,
    pub over_since: Option<Instant>,
    pub clear_since: Option<Instant>,
    pub shrinks: u64,
    pub regrows: u64,
    pub last_usage_bytes: u64,
    pub last_budget_bytes: u64,
}

impl VramPressureController {
    pub fn from_env(
        backend_has_info: bool,
        total_vram_bytes: usize,
        baseline_pool_slots: usize,
        baseline_vram_cap: usize,
        num_layers: usize,
    ) -> Self {
        let enabled_env = std::env::var("SMALLTIDE_VRAM_PRESSURE")
            .ok()
            .map(|v| {
                let s = v.trim().to_ascii_lowercase();
                !(s == "0" || s == "false" || s == "off" || s == "no")
            })
            .unwrap_or(true);
        // On Windows WDDM (CUDA/HIP) and Linux amdgpu, `D3DKMTQueryStatistics` / sysfs hits a
        // ~2% un-allocatable KMD reserve floor (`~350 MiB` on 16 GB, `~2 GiB` on 96 GB) right as
        // physical GDDR saturates and WDDM begins spilling to Shared System RAM.
        let default_trigger_mib: i64 = (((total_vram_bytes as f64) * 0.022) as i64 / (1024 * 1024))
            .clamp(256, 2048);
        let trigger_mib: i64 = std::env::var("SMALLTIDE_VRAM_PRESSURE_TRIGGER_MIB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(default_trigger_mib)
            .max(64);
        let step_mib: usize = std::env::var("SMALLTIDE_VRAM_PRESSURE_STEP_MIB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(512)
            .max(128);
        let regrow_secs: u64 = std::env::var("SMALLTIDE_VRAM_PRESSURE_REGROW_SECS")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(12)
            .max(1);
        let budget_override_mb: u64 = std::env::var("SMALLTIDE_VRAM_PRESSURE_BUDGET_MB")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0);
        let min_vram_cap = (num_layers * 8).max(baseline_vram_cap / 4);
        let shrink_trigger_bytes = trigger_mib * 1024 * 1024;
        let target_margin_bytes = shrink_trigger_bytes + 384i64 * 1024 * 1024;
        let urgent_trigger_bytes = if cfg!(windows) {
            0i64
        } else {
            (shrink_trigger_bytes / 2).max(64i64 * 1024 * 1024)
        };
        Self {
            enabled: enabled_env && backend_has_info,
            baseline_pool_slots,
            min_vram_cap,
            step_bytes: step_mib * 1024 * 1024,
            target_margin_bytes,
            shrink_trigger_bytes,
            urgent_trigger_bytes,
            shrink_delay: Duration::from_secs(2),
            regrow_delay: Duration::from_secs(regrow_secs),
            budget_override_bytes: budget_override_mb.saturating_mul(1024 * 1024),
            last_check: None,
            over_since: None,
            clear_since: None,
            shrinks: 0,
            regrows: 0,
            last_usage_bytes: 0,
            last_budget_bytes: 0,
        }
    }

    #[inline]
    pub fn effective_budget(&self, os_cap_bytes: u64) -> u64 {
        if self.budget_override_bytes > 0 {
            os_cap_bytes.min(self.budget_override_bytes)
        } else {
            os_cap_bytes
        }
    }

    pub fn stats(&self, cur_pool_slots: usize, max_allowed_pool_slots: usize) -> VramPressureStats {
        VramPressureStats {
            enabled: self.enabled,
            baseline_pool_slots: self.baseline_pool_slots,
            current_pool_slots: cur_pool_slots,
            yielded_slots: max_allowed_pool_slots.saturating_sub(cur_pool_slots),
            shrinks: self.shrinks,
            regrows: self.regrows,
            last_usage_mib: self.last_usage_bytes / (1024 * 1024),
            last_budget_mib: self.last_budget_bytes / (1024 * 1024),
        }
    }

    /// Returns `true` if at least 1 second has elapsed since the previous check (and updates `last_check`).
    pub fn should_poll(&mut self, now: Instant) -> bool {
        if !self.enabled {
            return false;
        }
        if let Some(prev) = self.last_check {
            if now.duration_since(prev) < Duration::from_secs(1) {
                return false;
            }
        }
        self.last_check = Some(now);
        true
    }

    /// Evaluates current `(used_bytes, effective_cap_bytes)` and returns whether the expert pool
    /// should shrink or regrow. Caller invokes `record_shrink()` / `record_regrow()` once applied.
    pub fn evaluate(
        &mut self,
        now: Instant,
        used_bytes: u64,
        eff_cap_bytes: u64,
        is_idle: bool,
        snap: VramPoolSnapshot,
    ) -> VramPressureAction {
        self.last_usage_bytes = used_bytes;
        self.last_budget_bytes = eff_cap_bytes;

        let headroom: i64 = (eff_cap_bytes as i64) - (used_bytes as i64);
        let slab_bytes = snap.slab_bytes.max(1);
        let ring_when_paged = snap.ring_when_paged.max(16);
        let cur_vram_cap = snap.cur_vram_cap;
        let cur_pool_slots = cur_vram_cap + snap.cur_ring_cap;
        let min_vram_cap = self.min_vram_cap;
        let step_bytes = self.step_bytes;

        // 1. Pressure SHRINK
        if headroom < self.shrink_trigger_bytes && cur_vram_cap > min_vram_cap {
            self.clear_since = None;
            let since = *self.over_since.get_or_insert(now);
            let urgent = headroom < self.urgent_trigger_bytes;
            if !urgent && now.duration_since(since) < self.shrink_delay {
                return VramPressureAction::None;
            }
            let raw_need = (self.target_margin_bytes - headroom).max(step_bytes as i64) as usize;
            let quantized = raw_need.div_ceil(step_bytes) * step_bytes;
            let shrink_slots = quantized.div_ceil(slab_bytes);
            let target_pool_slots = cur_pool_slots.saturating_sub(shrink_slots);
            let new_vram_cap = if target_pool_slots >= snap.total_experts {
                snap.total_experts
            } else {
                target_pool_slots
                    .saturating_sub(ring_when_paged)
                    .max(min_vram_cap)
            };
            if new_vram_cap >= cur_vram_cap {
                self.over_since = None;
                return VramPressureAction::None;
            }
            return VramPressureAction::Shrink { new_vram_cap };
        }

        self.over_since = None;

        // 2. Idle REGROW
        let max_allowed_vram_cap = if snap.max_allowed_pool_slots >= snap.total_experts {
            snap.total_experts
        } else {
            snap.max_allowed_pool_slots
                .saturating_sub(ring_when_paged)
                .max(min_vram_cap)
        };
        if !is_idle || cur_vram_cap >= max_allowed_vram_cap {
            self.clear_since = None;
            return VramPressureAction::None;
        }

        let avail_bytes = headroom - self.target_margin_bytes;
        let missing_slots = max_allowed_vram_cap - cur_vram_cap;
        let missing_bytes = missing_slots * slab_bytes;
        let min_trigger = (step_bytes.min(missing_bytes)) as i64;
        if avail_bytes < min_trigger {
            self.clear_since = None;
            return VramPressureAction::None;
        }

        let since = *self.clear_since.get_or_insert(now);
        if now.duration_since(since) < self.regrow_delay {
            return VramPressureAction::None;
        }

        let grow_slots = (avail_bytes as usize) / slab_bytes;
        let target_pool_slots = (cur_pool_slots + grow_slots).min(snap.max_allowed_pool_slots);
        let new_vram_cap = if target_pool_slots >= snap.total_experts {
            snap.total_experts
        } else {
            target_pool_slots
                .saturating_sub(ring_when_paged)
                .max(min_vram_cap)
                .min(max_allowed_vram_cap)
        };
        if new_vram_cap <= cur_vram_cap {
            self.clear_since = None;
            return VramPressureAction::None;
        }
        VramPressureAction::Regrow { new_vram_cap }
    }

    #[inline]
    pub fn record_shrink(&mut self) {
        self.over_since = None;
        self.shrinks += 1;
    }

    #[inline]
    pub fn record_regrow(&mut self) {
        self.clear_since = None;
        self.regrows += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn urgent_shrink_and_idle_regrow_respect_hysteresis_and_ceiling() {
        let mut ctrl = VramPressureController {
            enabled: true,
            baseline_pool_slots: 1000,
            min_vram_cap: 200,
            step_bytes: 512 << 20,
            target_margin_bytes: 640 << 20,
            shrink_trigger_bytes: 256 << 20,
            urgent_trigger_bytes: 0,
            shrink_delay: Duration::from_secs(2),
            regrow_delay: Duration::from_secs(12),
            budget_override_bytes: 0,
            last_check: None,
            over_since: None,
            clear_since: None,
            shrinks: 0,
            regrows: 0,
            last_usage_bytes: 0,
            last_budget_bytes: 0,
        };
        let t0 = Instant::now();
        let snap = VramPoolSnapshot {
            total_experts: 2000,
            slab_bytes: 2 << 20, // 2 MiB/expert
            cur_vram_cap: 952,
            cur_ring_cap: 48,
            ring_when_paged: 48,
            max_allowed_pool_slots: 1000,
        };

        // Non-urgent pressure (headroom = +128 MiB < 256 MiB trigger, > 0 urgent) waits for 2s debounce.
        let act0 = ctrl.evaluate(t0, (16_000 - 128) << 20, 16_000 << 20, false, snap);
        assert_eq!(act0, VramPressureAction::None);
        let act1 = ctrl.evaluate(t0 + Duration::from_secs(3), (16_000 - 128) << 20, 16_000 << 20, false, snap);
        let shrunk_cap = match act1 {
            VramPressureAction::Shrink { new_vram_cap } => new_vram_cap,
            other => panic!("expected Shrink, got {other:?}"),
        };
        assert!(shrunk_cap < 952);
        ctrl.record_shrink();

        // Once pressure clears (headroom = 2048 MiB), busy decode will NOT regrow; idle waits 12s and caps at 952.
        let snap_shrunk = VramPoolSnapshot {
            cur_vram_cap: shrunk_cap,
            ..snap
        };
        assert_eq!(
            ctrl.evaluate(t0 + Duration::from_secs(5), 14_000 << 20, 16_000 << 20, false, snap_shrunk),
            VramPressureAction::None
        );
        assert_eq!(
            ctrl.evaluate(t0 + Duration::from_secs(6), 14_000 << 20, 16_000 << 20, true, snap_shrunk),
            VramPressureAction::None
        );
        assert_eq!(
            ctrl.evaluate(t0 + Duration::from_secs(19), 14_000 << 20, 16_000 << 20, true, snap_shrunk),
            VramPressureAction::Regrow { new_vram_cap: 952 }
        );
    }
}
