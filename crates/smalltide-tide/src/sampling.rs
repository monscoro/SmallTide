//! Shared sampling, repetition penalty, phase-aware `<think>` temperature switching,
//! lossless Leviathan speculative verification, and KV pool sizing helpers across all engines.

use smalltide_core::{Result, SmallTideError};

#[derive(Debug, Clone, Default)]
pub struct SpecStats {
    pub steps: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub draft_ms: f64,
    pub verify_ms: f64,
    pub rollback_ms: f64,
}

impl SpecStats {
    pub fn avg_accept_len(&self) -> f64 {
        if self.steps == 0 {
            1.0
        } else {
            (self.accepted + self.steps) as f64 / self.steps as f64
        }
    }
}

/// One lane's request inside a batched single-step decode (`decode_step_batch`).
pub struct BatchDecodeReq<'a> {
    pub lane: usize,
    pub token: u32,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub recent_tokens: &'a [u32],
    pub rng_state: u64,
}

pub fn argmax_logits(logits: &[f32]) -> u32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

#[inline]
pub fn next_uniform_f32(rng_state: &mut u64) -> f32 {
    let mut x = *rng_state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *rng_state = x;
    ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / ((1u64 << 24) as f32)
}

/// Finalizes `(id, (logit - max) / T)` candidates into normalized `(id, prob)` with `top_k` & `top_p`.
pub fn finalize_scaled_probs(pairs: Vec<(u32, f32)>, top_p: f32, top_k: usize) -> Vec<(u32, f32)> {
    finalize_scaled_probs_min_p(pairs, top_p, top_k, 0.0)
}

/// Finalizes `(id, (logit - max) / T)` candidates into normalized `(id, prob)` with `min_p`, `top_k`, & `top_p`.
///
/// When `min_p > 0.0`, keeps only candidates with `p_i >= min_p * p_max`, which is mathematically
/// identical to `s_i - max_s >= ln(min_p)` prior to renormalization.
pub fn finalize_scaled_probs_min_p(
    mut pairs: Vec<(u32, f32)>,
    top_p: f32,
    top_k: usize,
    min_p: f32,
) -> Vec<(u32, f32)> {
    if pairs.is_empty() {
        return vec![(0, 1.0)];
    }
    let mut max_s = f32::NEG_INFINITY;
    let mut best_id = pairs[0].0;
    for &(id, v) in &pairs {
        if v > max_s {
            max_s = v;
            best_id = id;
        }
    }
    if min_p > 0.0 {
        if min_p >= 1.0 {
            return vec![(best_id, 1.0)];
        }
        let min_s = max_s + min_p.ln();
        pairs.retain(|&(_, v)| v >= min_s);
        if pairs.is_empty() {
            return vec![(best_id, 1.0)];
        }
    }
    let default_cap = if min_p > 0.0 { 4096 } else { 256 };
    let k = if top_k > 0 && top_k < pairs.len() {
        top_k
    } else {
        pairs.len().min(default_cap)
    };
    if pairs.len() > k {
        pairs.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
        pairs.truncate(k);
    }
    pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

    let mut sum = 0.0f32;
    for (_, v) in &mut pairs {
        *v = (*v - max_s).exp();
        sum += *v;
    }
    let inv_sum = 1.0 / sum.max(1e-12);
    let mut cdf = 0.0f32;
    let mut cut = pairs.len();
    for (i, (_, p)) in pairs.iter_mut().enumerate() {
        *p *= inv_sum;
        cdf += *p;
        if top_p < 1.0 && cdf >= top_p {
            cut = i + 1;
            break;
        }
    }
    pairs.truncate(cut.max(1));
    let renorm: f32 = pairs.iter().map(|(_, p)| *p).sum();
    let inv_r = 1.0 / renorm.max(1e-12);
    for (_, p) in &mut pairs {
        *p *= inv_r;
    }
    pairs
}

pub fn sample_from_probs(probs: &[(u32, f32)], rng_state: &mut u64) -> u32 {
    let target = next_uniform_f32(rng_state);
    let mut acc = 0.0f32;
    for &(id, p) in probs {
        acc += p;
        if acc >= target {
            return id;
        }
    }
    probs.last().map(|&(id, _)| id).unwrap_or(0)
}

/// Fast O(V) max-filtered truncated `(temperature, top_k, top_p)` probability table.
pub fn truncated_target_probs(logits: &[f32], temperature: f32, top_p: f32, top_k: usize) -> Vec<(u32, f32)> {
    truncated_target_probs_min_p(logits, temperature, top_p, top_k, 0.0)
}

/// Fast O(V) max-filtered truncated `(temperature, top_k, top_p, min_p)` probability table.
pub fn truncated_target_probs_min_p(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
) -> Vec<(u32, f32)> {
    let mut max_raw = f32::NEG_INFINITY;
    let mut best_i = 0u32;
    for (i, &v) in logits.iter().enumerate() {
        if v > max_raw {
            max_raw = v;
            best_i = i as u32;
        }
    }
    if min_p >= 1.0 {
        return vec![(best_i, 1.0)];
    }
    let inv_t = 1.0 / temperature;
    let cutoff = if min_p > 0.0 {
        (max_raw + min_p.ln() * temperature).max(max_raw - 18.0 * temperature)
    } else {
        max_raw - 18.0 * temperature
    };
    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(128);
    for (i, &v) in logits.iter().enumerate() {
        if v >= cutoff {
            pairs.push((i as u32, (v - max_raw) * inv_t));
        }
    }
    if pairs.is_empty() {
        return vec![(best_i, 1.0)];
    }
    finalize_scaled_probs_min_p(pairs, top_p, top_k, min_p)
}

pub fn sample_from_logits(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    rng_state: &mut u64,
) -> u32 {
    sample_from_logits_min_p(logits, temperature, top_p, top_k, 0.0, rng_state)
}

pub fn sample_from_logits_min_p(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    rng_state: &mut u64,
) -> u32 {
    if temperature <= 1e-4 {
        return argmax_logits(logits);
    }
    let probs = truncated_target_probs_min_p(logits, temperature, top_p, top_k, min_p);
    sample_from_probs(&probs, rng_state)
}

/// Samples from `logits` applying standard HuggingFace/llama.cpp `repetition_penalty` over
/// `recent_tokens` (0 overhead when `repetition_penalty == 1.0`).
pub fn sample_from_logits_penalized(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    repetition_penalty: f32,
    recent_tokens: &[u32],
    rng_state: &mut u64,
) -> u32 {
    sample_from_logits_penalized_min_p(
        logits,
        temperature,
        top_p,
        top_k,
        0.0,
        repetition_penalty,
        recent_tokens,
        rng_state,
    )
}

/// Samples from `logits` with `min_p` and `repetition_penalty`.
pub fn sample_from_logits_penalized_min_p(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    repetition_penalty: f32,
    recent_tokens: &[u32],
    rng_state: &mut u64,
) -> u32 {
    if (repetition_penalty - 1.0).abs() <= 1e-4 || recent_tokens.is_empty() {
        return sample_from_logits_min_p(logits, temperature, top_p, top_k, min_p, rng_state);
    }
    let mut adj = logits.to_vec();
    let p = repetition_penalty.max(1e-3);
    let win = if recent_tokens.len() > 256 {
        &recent_tokens[recent_tokens.len() - 256..]
    } else {
        recent_tokens
    };
    let mut seen: Vec<u32> = win.to_vec();
    seen.sort_unstable();
    seen.dedup();
    for id in seen {
        let idx = id as usize;
        if idx < adj.len() {
            let v = adj[idx];
            adj[idx] = if v > 0.0 { v / p } else { v * p };
        }
    }
    sample_from_logits_min_p(&adj, temperature, top_p, top_k, min_p, rng_state)
}

/// Phase-aware temperature configuration for lossless mid-window speculative verification.
///
/// Tracks `<think>` open/close transitions (plus optional early close on `<tool_call>`) inside a
/// single DFlash2 / MTP verification window so tokens immediately after `</think>` (or `<tool_call>`)
/// switch to `answer_temp` on the very next row — including `warm -> greedy` (`>0 -> 0`) and
/// `greedy -> warm` (`0 -> >0`) transitions.
#[derive(Debug, Clone, Copy)]
pub struct PhaseTempConfig {
    pub in_think: bool,
    pub think_temp: f32,
    pub answer_temp: f32,
    pub think_start_id: u32,
    pub think_end_id: u32,
    pub early_close_id: Option<u32>,
}

impl PhaseTempConfig {
    /// Constant single-temperature config (zero phase switching).
    pub fn constant(temperature: f32) -> Self {
        Self {
            in_think: false,
            think_temp: temperature,
            answer_temp: temperature,
            think_start_id: u32::MAX,
            think_end_id: u32::MAX,
            early_close_id: None,
        }
    }

    #[inline]
    pub fn effective_temp(&self) -> f32 {
        if self.in_think {
            self.think_temp
        } else {
            self.answer_temp
        }
    }

    #[inline]
    pub fn has_phase_split(&self) -> bool {
        (self.think_temp - self.answer_temp).abs() > 1e-4
    }

    #[inline]
    pub fn max_temp(&self) -> f32 {
        self.think_temp.max(self.answer_temp)
    }

    /// Updates `in_think` after emitting `tok`. Returns `true` if the phase flipped.
    #[inline]
    pub fn observe(&mut self, tok: u32) -> bool {
        let prev = self.in_think;
        if tok == self.think_start_id {
            self.in_think = true;
        } else if tok == self.think_end_id || self.early_close_id == Some(tok) {
            self.in_think = false;
        }
        self.in_think != prev
    }
}

/// Lossless Leviathan speculative rejection sampling across a verification window with mid-window
/// phase-aware temperature switching (`warm -> cool`, `warm -> greedy`, `greedy -> warm`).
pub fn verify_speculative_window_with_phase<F>(
    drafts: &[u32],
    q_dists: &[Vec<(u32, f32)>],
    phase: &mut PhaseTempConfig,
    mut row_probs_at: F,
    rng_state: &mut u64,
) -> Result<(Vec<u32>, usize)>
where
    F: FnMut(usize, f32) -> Result<Vec<(u32, f32)>>,
{
    let n_draft = drafts.len();
    let mut accepted_drafts = 0usize;
    let mut emitted = Vec::with_capacity(n_draft + 1);
    for i in 0..n_draft {
        let row_temp = phase.effective_temp();
        let mut probs = row_probs_at(i, row_temp)?;
        let d_tok = drafts[i];
        if row_temp <= 1e-4 {
            let target_id = probs.first().map(|&(id, _)| id).unwrap_or(0);
            emitted.push(target_id);
            phase.observe(target_id);
            if target_id == d_tok {
                accepted_drafts += 1;
            } else {
                break;
            }
            continue;
        }
        let p_d = probs
            .iter()
            .find(|&&(id, _)| id == d_tok)
            .map(|&(_, p)| p)
            .unwrap_or(0.0);
        let q_vec = &q_dists[i];
        let q_d = q_vec
            .iter()
            .find(|&&(id, _)| id == d_tok)
            .map(|&(_, q)| q)
            .unwrap_or(1.0);
        if next_uniform_f32(rng_state) * q_d < p_d {
            emitted.push(d_tok);
            phase.observe(d_tok);
            accepted_drafts += 1;
        } else {
            let mut res_sum = 0.0f32;
            for (id, p) in &mut probs {
                let q_i = q_vec
                    .iter()
                    .find(|&&(qid, _)| qid == *id)
                    .map(|&(_, q)| q)
                    .unwrap_or(0.0);
                *p = (*p - q_i).max(0.0);
                res_sum += *p;
            }
            let picked = if res_sum > 1e-12 {
                let target = next_uniform_f32(rng_state) * res_sum;
                let mut acc = 0.0f32;
                let mut out_id = probs[0].0;
                for &(id, p) in &probs {
                    if p <= 0.0 {
                        continue;
                    }
                    acc += p;
                    out_id = id;
                    if acc >= target {
                        break;
                    }
                }
                out_id
            } else {
                let fb = row_probs_at(i, row_temp)?;
                sample_from_probs(&fb, rng_state)
            };
            emitted.push(picked);
            phase.observe(picked);
            break;
        }
    }
    if accepted_drafts == n_draft {
        let bonus_temp = phase.effective_temp();
        let bonus_probs = row_probs_at(n_draft, bonus_temp)?;
        let bonus_tok = if bonus_temp <= 1e-4 {
            bonus_probs.first().map(|&(id, _)| id).unwrap_or(0)
        } else {
            sample_from_probs(&bonus_probs, rng_state)
        };
        emitted.push(bonus_tok);
        phase.observe(bonus_tok);
    }
    Ok((emitted, accepted_drafts))
}

/// Validates and resolves `SMALLTIDE_KV_POOL_TOKENS` against `SMALLTIDE_MAX_SEQ`.
pub fn resolve_kv_pool_tokens(kv_pool_tokens: usize, max_seq: usize) -> Result<usize> {
    if kv_pool_tokens == 0 {
        Ok(max_seq)
    } else if kv_pool_tokens < max_seq {
        Err(SmallTideError::InvalidModel(format!(
            "SMALLTIDE_KV_POOL_TOKENS ({kv_pool_tokens}) is smaller than SMALLTIDE_MAX_SEQ ({max_seq}); set SMALLTIDE_KV_POOL_TOKENS >= SMALLTIDE_MAX_SEQ (or 0 to match SMALLTIDE_MAX_SEQ)"
        )))
    } else {
        Ok(kv_pool_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_pool_defaults_to_max_seq_and_rejects_smaller() {
        assert_eq!(resolve_kv_pool_tokens(0, 1_048_576).unwrap(), 1_048_576);
        assert_eq!(resolve_kv_pool_tokens(1_048_576, 1_048_576).unwrap(), 1_048_576);
        assert_eq!(resolve_kv_pool_tokens(2_097_152, 1_048_576).unwrap(), 2_097_152);
        let err = resolve_kv_pool_tokens(524_288, 1_048_576).unwrap_err();
        assert!(err.to_string().contains("SMALLTIDE_KV_POOL_TOKENS"));
    }

    fn exact_softmax_row(logits: &[f32], temp: f32) -> Vec<(u32, f32)> {
        if temp <= 1e-4 {
            return vec![(argmax_logits(logits), 1.0)];
        }
        truncated_target_probs(logits, temp, 1.0, 0)
    }

    #[test]
    fn phase_temp_config_transitions_and_early_close() {
        let mut ph = PhaseTempConfig {
            in_think: true,
            think_temp: 0.93,
            answer_temp: 0.60,
            think_start_id: 10,
            think_end_id: 11,
            early_close_id: Some(12),
        };
        assert!(ph.has_phase_split());
        assert!((ph.effective_temp() - 0.93).abs() < 1e-6);
        assert!(!ph.observe(99));
        assert!(ph.in_think);
        assert!(ph.observe(11));
        assert!(!ph.in_think);
        assert!((ph.effective_temp() - 0.60).abs() < 1e-6);
        assert!(ph.observe(10));
        assert!(ph.in_think);
        assert!(ph.observe(12));
        assert!(!ph.in_think);
        assert!((ph.effective_temp() - 0.60).abs() < 1e-6);

        let constant = PhaseTempConfig::constant(0.7);
        assert!(!constant.has_phase_split());
        assert!((constant.effective_temp() - 0.7).abs() < 1e-6);
    }

    #[test]
    fn verify_window_warm_to_cool_across_think_end() {
        let row0 = [0.0f32, 30.0, 0.0];
        let row1 = [2.0f32, 1.4, 0.8];
        let expected_cool = exact_softmax_row(&row1, 0.3);
        let q1 = vec![(0u32, 0.30), (1, 0.40), (2, 0.30)];

        let mut counts = [0usize; 3];
        let trials = 40_000usize;
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for _ in 0..trials {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32);
            let d1 = if u < 0.30 {
                0
            } else if u < 0.70 {
                1
            } else {
                2
            };
            let drafts = [1u32, d1];
            let q_dists = vec![vec![(1u32, 1.0)], q1.clone()];
            let mut ph = PhaseTempConfig {
                in_think: true,
                think_temp: 1.2,
                answer_temp: 0.3,
                think_start_id: 99,
                think_end_id: 1,
                early_close_id: None,
            };
            let (emitted, _) = verify_speculative_window_with_phase(
                &drafts,
                &q_dists,
                &mut ph,
                |r, t| {
                    let logits = if r == 0 { &row0 } else { &row1 };
                    Ok(exact_softmax_row(logits, t))
                },
                &mut rng,
            )
            .unwrap();
            assert_eq!(emitted[0], 1);
            assert!(!ph.in_think);
            counts[emitted[1] as usize] += 1;
        }
        for &(id, p_exp) in &expected_cool {
            let emp = counts[id as usize] as f32 / trials as f32;
            assert!(
                (emp - p_exp).abs() < 0.015,
                "token {id}: empirical {emp:.4} vs expected cool {p_exp:.4}"
            );
        }
    }

    #[test]
    fn verify_window_warm_to_greedy_and_early_close() {
        let row0_think_end = [0.0f32, 30.0, 0.0];
        let row0_tool_call = [0.0f32, 0.0, 30.0];
        let row1 = [1.0f32, 1.8, 1.2];
        let q1 = vec![(0u32, 0.45), (1, 0.15), (2, 0.40)];
        let mut rng = 0xCAFE_BABE_DEAD_BEEFu64;

        for (boundary_tok, row0) in [(1u32, &row0_think_end), (2u32, &row0_tool_call)] {
            for step in 0..2000usize {
                let d1 = (step % 3) as u32;
                let drafts = [boundary_tok, d1];
                let q_dists = vec![vec![(boundary_tok, 1.0)], q1.clone()];
                let mut ph = PhaseTempConfig {
                    in_think: true,
                    think_temp: 1.2,
                    answer_temp: 0.0,
                    think_start_id: 99,
                    think_end_id: 1,
                    early_close_id: Some(2),
                };
                let (emitted, accepted) = verify_speculative_window_with_phase(
                    &drafts,
                    &q_dists,
                    &mut ph,
                    |r, t| {
                        let logits = if r == 0 { row0 } else { &row1 };
                        Ok(exact_softmax_row(logits, t))
                    },
                    &mut rng,
                )
                .unwrap();
                assert_eq!(emitted[0], boundary_tok);
                assert_eq!(emitted[1], 1);
                assert_eq!(accepted, if d1 == 1 { 2 } else { 1 });
                assert!(!ph.in_think);
            }
        }
    }

    #[test]
    fn verify_window_greedy_to_warm_across_think_end() {
        let row0 = [0.0f32, 10.0, 0.0];
        let row1 = [2.0f32, 1.5, 0.7];
        let expected_warm = exact_softmax_row(&row1, 0.9);
        let mut counts = [0usize; 3];
        let trials = 40_000usize;
        let mut rng = 0x0123_4567_89AB_CDEFu64;

        for _ in 0..trials {
            let drafts = [1u32, 0u32];
            let q_dists = vec![vec![(1u32, 1.0)], vec![(0u32, 1.0)]];
            let mut ph = PhaseTempConfig {
                in_think: true,
                think_temp: 0.0,
                answer_temp: 0.9,
                think_start_id: 99,
                think_end_id: 1,
                early_close_id: None,
            };
            let (emitted, _) = verify_speculative_window_with_phase(
                &drafts,
                &q_dists,
                &mut ph,
                |r, t| {
                    let logits = if r == 0 { &row0 } else { &row1 };
                    Ok(exact_softmax_row(logits, t))
                },
                &mut rng,
            )
            .unwrap();
            assert_eq!(emitted[0], 1);
            counts[emitted[1] as usize] += 1;
        }
        for &(id, p_exp) in &expected_warm {
            let emp = counts[id as usize] as f32 / trials as f32;
            assert!(
                (emp - p_exp).abs() < 0.015,
                "token {id}: empirical {emp:.4} vs expected warm {p_exp:.4}"
            );
        }
    }

    #[test]
    fn verify_window_bonus_token_uses_post_think_temp() {
        let row0 = [0.0f32, 30.0, 0.0];
        let row1 = [0.5f32, 0.9, 1.5];
        let drafts = [1u32];
        let q_dists = vec![vec![(1u32, 1.0)]];
        let mut rng = 42u64;
        for _ in 0..100 {
            let mut ph = PhaseTempConfig {
                in_think: true,
                think_temp: 1.5,
                answer_temp: 0.0,
                think_start_id: 99,
                think_end_id: 1,
                early_close_id: None,
            };
            let (emitted, accepted) = verify_speculative_window_with_phase(
                &drafts,
                &q_dists,
                &mut ph,
                |r, t| {
                    let logits = if r == 0 { &row0 } else { &row1 };
                    Ok(exact_softmax_row(logits, t))
                },
                &mut rng,
            )
            .unwrap();
            assert_eq!(accepted, 1);
            assert_eq!(emitted, vec![1, 2]);
            assert!(!ph.in_think);
        }
    }

    #[test]
    fn min_p_filters_relative_to_p_max_and_renormalizes() {
        // Logits: token 0 = 10.0, token 1 = 10.0 + ln(0.02), token 2 = 10.0 + ln(0.0049)
        // At T = 1.0, p1 / p0 = 0.02 >= 0.005, p2 / p0 = 0.0049 < 0.005.
        let logits = [10.0f32, 10.0 + 0.02f32.ln(), 10.0 + 0.0049f32.ln(), 2.0];
        let probs = truncated_target_probs_min_p(&logits, 1.0, 1.0, 0, 0.005);
        assert_eq!(probs.len(), 2);
        assert_eq!(probs[0].0, 0);
        assert_eq!(probs[1].0, 1);
        let sum: f32 = probs.iter().map(|&(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!((probs[0].1 - (1.0 / 1.02)).abs() < 1e-5);
        assert!((probs[1].1 - (0.02 / 1.02)).abs() < 1e-5);

        // min_p = 1.0 collapses to greedy top-1
        let greedy = truncated_target_probs_min_p(&logits, 1.0, 1.0, 0, 1.0);
        assert_eq!(greedy, vec![(0, 1.0)]);
    }
}
