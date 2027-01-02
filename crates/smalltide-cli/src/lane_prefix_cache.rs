//! Reusable, model-agnostic multi-lane paged prefix cache & host-RAM conversation parking pool.
//!
//! Designed so any hybrid or attention-only SmallTide engine (Qwen4, GLM-5.3-Flash, Inkling-2-Mini,
//! future models) can plug in its checkpoint (`CP`) and KV snapshot (`KV`) types via two tiny traits
//! without duplicating prefix matching, checkpoint spacing, lane selection, or LRU parking logic.

/// Metadata required from a model-specific recurrent/KV checkpoint (e.g. GDN+PLE+QSA-tail or KDA+DSA).
pub trait PrefixCheckpointLike {
    /// Logical token count covered by this checkpoint.
    fn pos(&self) -> usize;
    /// Exact token prefix `[0..pos]` covered by this checkpoint.
    fn tokens(&self) -> &[u32];
    /// Whether this checkpoint also caches final-position logits (allowing 100% cache hit with 0 prefill).
    fn has_logits(&self) -> bool;
    /// Approximate host RAM footprint in bytes.
    #[allow(dead_code)]
    fn host_bytes(&self) -> usize;
}

/// Metadata required from a model-specific host-RAM KV page snapshot for parked conversations.
pub trait KvSnapshotLike {
    /// Approximate host RAM footprint in bytes.
    #[allow(dead_code)]
    fn host_bytes(&self) -> usize;
}

/// Exact longest common prefix length between two token sequences.
#[inline]
pub fn common_prefix_len(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Live prefix-cache state tracked for one active/idle GPU execution lane.
#[derive(Debug)]
pub struct LanePrefixState<CP: PrefixCheckpointLike> {
    pub cached_tokens: Vec<u32>,
    pub checkpoints: Vec<CP>,
    pub last_logits: Vec<f32>,
    pub live_prompt_end: usize,
    pub live_resumes: u32,
    pub cacheable: bool,
    pub pre_parked: bool,
    pub cache_salt: Option<String>,
    pub last_used_tick: u64,
}

impl<CP: PrefixCheckpointLike> Default for LanePrefixState<CP> {
    fn default() -> Self {
        Self {
            cached_tokens: Vec::new(),
            checkpoints: Vec::new(),
            last_logits: Vec::new(),
            live_prompt_end: 0,
            live_resumes: 0,
            cacheable: false,
            pre_parked: false,
            cache_salt: None,
            last_used_tick: 0,
        }
    }
}

impl<CP: PrefixCheckpointLike> LanePrefixState<CP> {
    pub fn clear(&mut self) {
        self.cached_tokens.clear();
        self.checkpoints.clear();
        self.last_logits.clear();
        self.live_prompt_end = 0;
        self.live_resumes = 0;
        self.cacheable = false;
        self.pre_parked = false;
        self.cache_salt = None;
    }

    /// Returns the index of the deepest checkpoint `<= lcp` matching `prompt`.
    pub fn best_checkpoint(&self, prompt: &[u32], lcp: usize) -> Option<usize> {
        best_checkpoint_in(prompt, lcp, &self.checkpoints)
    }

    /// How many prompt tokens can be reused directly from this live lane.
    pub fn reusable_tokens(&self, prompt: &[u32], extendable: bool) -> usize {
        reusable_tokens_in(prompt, &self.cached_tokens, &self.checkpoints, extendable)
    }

    /// Inserts or replaces a checkpoint at `cp.pos()`, keeping at most `max_checkpoints`
    /// evenly spread checkpoints (always preserving the earliest system prefix and the latest 2 turns).
    pub fn store_checkpoint(&mut self, cp: CP, max_checkpoints: usize) {
        let pos = cp.pos();
        if let Some(slot) = self.checkpoints.iter_mut().find(|c| c.pos() == pos) {
            *slot = cp;
        } else {
            self.checkpoints.push(cp);
            self.checkpoints.sort_by_key(|c| c.pos());
        }
        let limit = max_checkpoints.max(3);
        while self.checkpoints.len() > limit {
            let mut victim = 1usize;
            let mut smallest_gap = usize::MAX;
            for i in 1..(self.checkpoints.len() - 2) {
                let gap = self.checkpoints[i + 1]
                    .pos()
                    .saturating_sub(self.checkpoints[i - 1].pos());
                if gap < smallest_gap {
                    smallest_gap = gap;
                    victim = i;
                }
            }
            self.checkpoints.remove(victim);
        }
    }
}

pub fn best_checkpoint_in<CP: PrefixCheckpointLike>(
    prompt: &[u32],
    lcp: usize,
    checkpoints: &[CP],
) -> Option<usize> {
    checkpoints
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            let p = c.pos();
            p > 0
                && p <= lcp
                && (p < prompt.len() || c.has_logits())
                && c.tokens() == &prompt[..p]
        })
        .max_by_key(|(_, c)| c.pos())
        .map(|(idx, _)| idx)
}

pub fn reusable_tokens_in<CP: PrefixCheckpointLike>(
    prompt: &[u32],
    tokens: &[u32],
    checkpoints: &[CP],
    extendable: bool,
) -> usize {
    let lcp = common_prefix_len(prompt, tokens);
    if extendable && !tokens.is_empty() && lcp == tokens.len() && lcp < prompt.len() {
        return lcp;
    }
    best_checkpoint_in(prompt, lcp, checkpoints).map_or(0, |i| checkpoints[i].pos())
}

/// A conversation parked in Host RAM when an idle lane is needed by another request.
pub struct ParkedConv<CP: PrefixCheckpointLike, KV: KvSnapshotLike> {
    pub tokens: Vec<u32>,
    pub checkpoints: Vec<CP>,
    pub kv: KV,
    pub prompt_end: usize,
    pub resumes: u32,
    pub cache_salt: Option<String>,
    pub tick: u64,
    pub bytes: usize,
}

/// Bounded Host-RAM LRU pool of parked conversations.
pub struct ParkedConvPool<CP: PrefixCheckpointLike, KV: KvSnapshotLike> {
    pub entries: Vec<ParkedConv<CP, KV>>,
    pub budget_bytes: usize,
    pub max_convs: usize,
    pub min_tokens: usize,
    pub tick: u64,
}

impl<CP: PrefixCheckpointLike, KV: KvSnapshotLike> ParkedConvPool<CP, KV> {
    pub fn new(budget_bytes: usize, max_convs: usize, min_tokens: usize) -> Self {
        Self {
            entries: Vec::new(),
            budget_bytes,
            max_convs: max_convs.max(1),
            min_tokens,
            tick: 0,
        }
    }

    pub fn total_bytes(&self) -> usize {
        self.entries.iter().map(|p| p.bytes).sum()
    }

    /// Returns `true` if inserting an entry of `est_bytes` with `resumes` would be retained
    /// (avoiding expensive D2H GPU->RAM snapshot copies that `insert()` would immediately discard).
    pub fn would_keep(&self, est_bytes: usize, resumes: u32) -> bool {
        if self.budget_bytes == 0 || est_bytes > self.budget_bytes {
            return false;
        }
        if resumes == 0 {
            let mut prot_bytes = 0usize;
            let mut prot_count = 0usize;
            for e in &self.entries {
                if e.resumes > 0 {
                    prot_bytes = prot_bytes.saturating_add(e.bytes);
                    prot_count += 1;
                }
            }
            if prot_count >= self.max_convs
                || prot_bytes.saturating_add(est_bytes) > self.budget_bytes
            {
                return false;
            }
        }
        true
    }

    /// Inserts a parked conversation and enforces `max_convs` & `budget_bytes` via LRU eviction
    /// (preferring to keep previously resumed multi-turn conversations). Returns `(kept, evicted_count)`.
    pub fn insert(&mut self, mut conv: ParkedConv<CP, KV>) -> (bool, usize) {
        if self.budget_bytes == 0 || conv.tokens.len() < self.min_tokens {
            return (false, 0);
        }
        // Drop any strictly shorter parked prefix superseded by this conversation (same salt only).
        self.entries
            .retain(|p| p.cache_salt != conv.cache_salt || !conv.tokens.starts_with(&p.tokens));
        self.tick += 1;
        let my_tick = self.tick;
        conv.tick = my_tick;
        self.entries.push(conv);

        let mut evicted = 0usize;
        while self.entries.len() > self.max_convs || self.total_bytes() > self.budget_bytes {
            let victim = (0..self.entries.len())
                .min_by_key(|&i| (self.entries[i].resumes > 0, self.entries[i].tick))
                .unwrap();
            self.entries.remove(victim);
            evicted += 1;
        }
        let kept = self.entries.last().map_or(false, |p| p.tick == my_tick);
        (kept, evicted)
    }

    /// Finds the parked conversation with the highest reusable prefix `> more_than` matching `cache_salt`.
    pub fn find_best(
        &self,
        prompt: &[u32],
        more_than: usize,
        cache_salt: Option<&str>,
    ) -> Option<(usize, usize)> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, p)| p.cache_salt.as_deref() == cache_salt)
            .map(|(i, p)| {
                (
                    i,
                    reusable_tokens_in(prompt, &p.tokens, &p.checkpoints, false),
                )
            })
            .filter(|&(_, r)| r > more_than)
            .max_by_key(|&(_, r)| r)
    }

    pub fn take(&mut self, idx: usize) -> ParkedConv<CP, KV> {
        self.entries.remove(idx)
    }
}

/// Selects the best idle lane for an incoming `prompt`:
/// 1. Idle lane with highest live prefix overlap (`> 0`) and matching `cache_salt`.
/// 2. Otherwise an empty idle lane (`cached_tokens.is_empty()`).
/// 3. Otherwise the least-recently-used idle lane (preferring unresumed lanes first).
pub fn select_idle_lane<CP: PrefixCheckpointLike>(
    lanes: &[LanePrefixState<CP>],
    lane_busy: &[bool],
    prompt: &[u32],
    prefix_cache_enabled: bool,
    cache_salt: Option<&str>,
) -> Option<(usize, usize)> {
    let mut best_hit: Option<(usize, usize)> = None;
    if prefix_cache_enabled {
        for (i, lm) in lanes.iter().enumerate() {
            if lane_busy[i] || lm.cache_salt.as_deref() != cache_salt {
                continue;
            }
            let r = lm.reusable_tokens(prompt, true);
            if r > 0 && best_hit.map_or(true, |(_, br)| r > br) {
                best_hit = Some((i, r));
            }
        }
        if let Some(hit) = best_hit {
            return Some(hit);
        }
    }
    // Empty or non-cacheable idle lane first (preserves live prefix caches on cacheable lanes
    // while immediately reusing warm lane-0 CUDA graphs for cache_prompt=false traffic!).
    for (i, lm) in lanes.iter().enumerate() {
        if !lane_busy[i] && (lm.cached_tokens.is_empty() || !lm.cacheable) {
            return Some((i, 0));
        }
    }
    // LRU idle lane (prefer already pre-parked lanes for 0 ms eviction stall, then unresumed)
    (0..lanes.len())
        .filter(|&i| !lane_busy[i])
        .min_by_key(|&i| (!lanes[i].pre_parked, lanes[i].live_resumes > 0, lanes[i].last_used_tick))
        .map(|i| (i, 0))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Cp(Vec<u32>);
    impl PrefixCheckpointLike for Cp {
        fn pos(&self) -> usize {
            self.0.len()
        }
        fn tokens(&self) -> &[u32] {
            &self.0
        }
        fn has_logits(&self) -> bool {
            false
        }
        fn host_bytes(&self) -> usize {
            0
        }
    }
    struct Kv;
    impl KvSnapshotLike for Kv {
        fn host_bytes(&self) -> usize {
            0
        }
    }

    fn conv(tokens: Vec<u32>, bytes: usize) -> ParkedConv<Cp, Kv> {
        conv_with_salt(tokens, bytes, None)
    }

    fn conv_with_salt(
        tokens: Vec<u32>,
        bytes: usize,
        cache_salt: Option<&str>,
    ) -> ParkedConv<Cp, Kv> {
        ParkedConv {
            checkpoints: vec![Cp(tokens.clone())],
            tokens,
            kv: Kv,
            prompt_end: 0,
            resumes: 0,
            cache_salt: cache_salt.map(str::to_string),
            tick: 0,
            bytes,
        }
    }

    /// Issue #9: an index from `find_best` is invalidated by a later `insert`. Parking a lane larger
    /// than the whole budget evicts every entry, so the hit must be taken out of the pool first.
    #[test]
    fn find_best_index_must_be_taken_before_insert() {
        let hit: Vec<u32> = (0..100).collect();
        let prompt: Vec<u32> = (0..120).collect();
        let lane_tokens: Vec<u32> = (1000..1300).collect();

        // Wrong order: insert first empties the pool, so the index no longer exists.
        let mut pool = ParkedConvPool::new(500, 4, 1);
        pool.insert(conv(hit.clone(), 400));
        let (idx, _) = pool.find_best(&prompt, 0, None).expect("parked hit");
        let (kept, evicted) = pool.insert(conv(lane_tokens.clone(), 900));
        assert!(!kept);
        assert_eq!(evicted, 2);
        assert!(idx >= pool.entries.len(), "stale index into an emptied pool");

        // Right order: take the hit first, then park the lane.
        let mut pool = ParkedConvPool::new(500, 4, 1);
        pool.insert(conv(hit.clone(), 400));
        let (idx, _) = pool.find_best(&prompt, 0, None).expect("parked hit");
        let taken = pool.take(idx);
        pool.insert(conv(lane_tokens, 900));
        assert_eq!(taken.tokens, hit);
    }

    #[test]
    fn cache_salt_isolates_parked_and_live_lanes() {
        let prefix: Vec<u32> = (1..=64).collect();
        let longer: Vec<u32> = (1..=96).collect();
        let query: Vec<u32> = (1..=100).collect();

        let mut pool = ParkedConvPool::new(4096, 8, 1);
        pool.insert(conv_with_salt(prefix.clone(), 100, Some("salt-a")));
        // Inserting a longer conversation under salt-b must NOT evict salt-a's shorter prefix.
        pool.insert(conv_with_salt(longer.clone(), 100, Some("salt-b")));
        assert_eq!(pool.entries.len(), 2);

        assert_eq!(pool.find_best(&query, 0, Some("salt-a")).map(|(_, r)| r), Some(64));
        assert_eq!(pool.find_best(&query, 0, Some("salt-b")).map(|(_, r)| r), Some(96));
        assert_eq!(pool.find_best(&query, 0, Some("salt-c")), None);
        assert_eq!(pool.find_best(&query, 0, None), None);

        // Live lanes also require matching cache_salt for reuse.
        let mut lane_a = LanePrefixState::default();
        lane_a.cached_tokens = prefix.clone();
        lane_a.checkpoints.push(Cp(prefix.clone()));
        lane_a.cache_salt = Some("salt-a".into());

        let mut lane_b = LanePrefixState::default();
        lane_b.cached_tokens = longer.clone();
        lane_b.checkpoints.push(Cp(longer));
        lane_b.cache_salt = Some("salt-b".into());

        let lanes = vec![lane_a, lane_b];
        let busy = vec![false, false];
        assert_eq!(select_idle_lane(&lanes, &busy, &query, true, Some("salt-a")), Some((0, 64)));
        assert_eq!(select_idle_lane(&lanes, &busy, &query, true, Some("salt-b")), Some((1, 96)));
        assert_eq!(select_idle_lane(&lanes, &busy, &query, true, Some("salt-c")), Some((0, 0)));
        assert_eq!(select_idle_lane(&lanes, &busy, &query, true, None), Some((0, 0)));

        // clear() resets cache_salt back to None.
        let mut cleared = LanePrefixState::<Cp>::default();
        cleared.cache_salt = Some("salt-x".into());
        cleared.clear();
        assert_eq!(cleared.cache_salt, None);
    }
}
