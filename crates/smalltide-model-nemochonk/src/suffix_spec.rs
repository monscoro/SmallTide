//! Zero-ULP lossless CPU Suffix Big-Jump drafter for greedy `C=1` decode.
//!
//! Maintains the exact lane token sequence `0..state.pos` together with fixed-size
//! last-2-occurrence hash tables for n-gram key lengths `k = 3..=6` (zero allocations
//! during decode). When the current context ending with `anchor` (not yet appended to
//! `history`) matches a prior exact slice in `history` with at least `min_draft`
//! continuation tokens, returns up to `max_draft` (`<= 15`) candidate tokens to verify
//! in a single trunk verify forward pass (`m = 1 + k <= 16`).

use std::collections::HashMap;

pub const SUFFIX_MIN_KEY_LIMIT: usize = 3;
pub const SUFFIX_MAX_KEY: usize = 6;
const NUM_TABLES: usize = SUFFIX_MAX_KEY - SUFFIX_MIN_KEY_LIMIT + 1;
const TABLE_BITS: usize = 16;
const TABLE_SIZE: usize = 1 << TABLE_BITS;
const TABLE_MASK: usize = TABLE_SIZE - 1;
const TEMPLATE_BUCKETS: usize = 1 << 16;
const TEMPLATE_MASK: usize = TEMPLATE_BUCKETS - 1;
const TEMPLATE_MIN_STRIDE: usize = 4;
const TEMPLATE_MAX_STRIDE: usize = 64;
const EMPTY: u32 = u32::MAX;

/// Parses pure ASCII decimal integer pieces:
/// - `kind = 0`: `"0"`, `"1"`, ..., `"999999"` (no leading zeros except `"0"`)
/// - `kind = 1`: `" 0"`, `" 1"`, ..., `" 999999"` (single leading space, no leading zeros except `" 0"`)
#[inline]
fn parse_numeric_piece(piece: &str) -> Option<(u8, i64)> {
    let (kind, digits) = if let Some(rest) = piece.strip_prefix(' ') {
        (1u8, rest)
    } else {
        (0u8, piece)
    };
    if digits.is_empty() || digits.len() > 6 {
        return None;
    }
    if digits.len() > 1 && digits.starts_with('0') {
        return None;
    }
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let val = digits.parse::<i64>().ok()?;
    Some((kind, val))
}

/// Optional vocabulary map for pure decimal integer tokens, enabling structural template
/// extrapolation of linear numeric slots (`1, 2, 3 -> 4`) with 0-ULP verification.
#[derive(Debug, Clone)]
pub struct NumericTokenMap {
    /// Indexed by token ID: `Some((kind, value))` where `kind = 0` is bare digits and `kind = 1`
    /// is a single leading space followed by digits.
    id_to_num: Vec<Option<(u8, i64)>>,
    /// Reverse lookup `(kind, value) -> token_id`.
    num_to_id: HashMap<(u8, i64), u32>,
}

impl NumericTokenMap {
    pub fn from_vocab_pieces<'a>(pieces: impl Iterator<Item = (u32, &'a str)>) -> Self {
        let mut id_to_num: Vec<Option<(u8, i64)>> = Vec::new();
        let mut num_to_id: HashMap<(u8, i64), u32> = HashMap::new();
        for (id, piece) in pieces {
            if let Some((kind, val)) = parse_numeric_piece(piece) {
                let idx = id as usize;
                if idx >= id_to_num.len() {
                    id_to_num.resize(idx + 1, None);
                }
                id_to_num[idx] = Some((kind, val));
                num_to_id.entry((kind, val)).or_insert(id);
            }
        }
        Self {
            id_to_num,
            num_to_id,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.num_to_id.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.num_to_id.is_empty()
    }

    #[inline]
    pub fn get_num(&self, id: u32) -> Option<(u8, i64)> {
        self.id_to_num.get(id as usize).copied().flatten()
    }

    #[inline]
    pub fn get_id(&self, kind: u8, val: i64) -> Option<u32> {
        self.num_to_id.get(&(kind, val)).copied()
    }
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn hash2(a: u32, b: u32) -> usize {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    h = (h ^ (a as u64)).wrapping_mul(0x0100_0000_01b3);
    h = (h ^ (b as u64)).wrapping_mul(0x0100_0000_01b3);
    (mix64(h) as usize) & TEMPLATE_MASK
}

#[inline]
fn hash_ngram(prefix: &[u32], last: u32) -> usize {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &t in prefix {
        h = (h ^ (t as u64)).wrapping_mul(0x0100_0000_01b3);
    }
    h = (h ^ (last as u64)).wrapping_mul(0x0100_0000_01b3);
    (mix64(h) as usize) & TABLE_MASK
}

/// Per-lane CPU suffix n-gram index (`k = 3..=6`, 2 occurrences/bucket = `2 MiB` host RAM/lane)
/// plus gapped `[t[-2], *, t[0]]` and pair `[t[-1], t[0]]` structural template tables
/// (4 occurrences/bucket = `2 MiB` host RAM/lane).
pub struct LaneSuffixIndex {
    history: Vec<u32>,
    /// Fixed-size tables indexed by `k - SUFFIX_MIN_KEY_LIMIT`; each bucket stores `[most_recent, second_recent]`.
    tables: Vec<Vec<[u32; 2]>>,
    /// Fixed-size table for gapped key `[history[idx - 2], *, history[idx]]` (4 most recent positions).
    gapped_tbl: Vec<[u32; 4]>,
    /// Fixed-size table for exact 2-token key `[history[idx - 1], history[idx]]` (4 most recent positions).
    pair_tbl: Vec<[u32; 4]>,
}

impl Default for LaneSuffixIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl LaneSuffixIndex {
    pub fn new() -> Self {
        let mut tables = Vec::with_capacity(NUM_TABLES);
        for _ in 0..NUM_TABLES {
            tables.push(vec![[EMPTY, EMPTY]; TABLE_SIZE]);
        }
        Self {
            history: Vec::new(),
            tables,
            gapped_tbl: vec![[EMPTY; 4]; TEMPLATE_BUCKETS],
            pair_tbl: vec![[EMPTY; 4]; TEMPLATE_BUCKETS],
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.history.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.history.is_empty()
    }

    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        &self.history
    }

    pub fn clear(&mut self) {
        self.history.clear();
        for tbl in &mut self.tables {
            tbl.fill([EMPTY, EMPTY]);
        }
        self.gapped_tbl.fill([EMPTY; 4]);
        self.pair_tbl.fill([EMPTY; 4]);
    }

    /// Truncates `history` to `new_len` and rebuilds the hash tables cleanly if shortened.
    pub fn truncate(&mut self, new_len: usize) {
        if new_len >= self.history.len() {
            return;
        }
        self.history.truncate(new_len);
        for tbl in &mut self.tables {
            tbl.fill([EMPTY, EMPTY]);
        }
        self.gapped_tbl.fill([EMPTY; 4]);
        self.pair_tbl.fill([EMPTY; 4]);
        self.rebuild_tables();
    }

    #[inline]
    fn insert_at(&mut self, idx: usize) {
        if idx >= u32::MAX as usize {
            return;
        }
        let pos = idx as u32;
        let last = self.history[idx];
        let max_k = SUFFIX_MAX_KEY.min(idx + 1);
        for k in SUFFIX_MIN_KEY_LIMIT..=max_k {
            let prefix = &self.history[idx + 1 - k..idx];
            let h = hash_ngram(prefix, last);
            let tbl = &mut self.tables[k - SUFFIX_MIN_KEY_LIMIT];
            let cur = tbl[h];
            if cur[0] != pos {
                tbl[h] = [pos, cur[0]];
            }
        }
        if idx >= 1 {
            let h_pair = hash2(self.history[idx - 1], last);
            let cur = self.pair_tbl[h_pair];
            if cur[0] != pos {
                self.pair_tbl[h_pair] = [pos, cur[0], cur[1], cur[2]];
            }
        }
        if idx >= 2 {
            let h_gap = hash2(self.history[idx - 2], last);
            let cur = self.gapped_tbl[h_gap];
            if cur[0] != pos {
                self.gapped_tbl[h_gap] = [pos, cur[0], cur[1], cur[2]];
            }
        }
    }

    fn rebuild_tables(&mut self) {
        let n = self.history.len();
        for idx in 0..n {
            self.insert_at(idx);
        }
    }

    #[inline]
    pub fn push(&mut self, tok: u32) {
        let idx = self.history.len();
        self.history.push(tok);
        self.insert_at(idx);
    }

    pub fn extend(&mut self, toks: &[u32]) {
        self.history.reserve(toks.len());
        for &tok in toks {
            self.push(tok);
        }
    }

    /// Looks for the most recent exact prior occurrence of `[history[len-(k-1)..len], anchor]`
    /// (trying `k` from `6` down to `min_key`, clamped to `3..=6`).
    ///
    /// Crucial alignment: `anchor` must NOT yet be pushed into `self.history` (`self.len() == pos0`).
    /// Copies up to `max_draft` continuation tokens following the matched occurrence into `out`
    /// and returns the count (0 if no match provides at least `min_draft` tokens).
    pub fn match_drafts(
        &self,
        anchor: u32,
        min_key: usize,
        min_draft: usize,
        max_draft: usize,
        out: &mut [u32],
    ) -> usize {
        let max_out = max_draft.min(out.len());
        if max_out == 0 || min_draft > max_out {
            return 0;
        }
        let len = self.history.len();
        let min_k = min_key.clamp(SUFFIX_MIN_KEY_LIMIT, SUFFIX_MAX_KEY);
        let max_k = SUFFIX_MAX_KEY.min(len + 1);
        if max_k < min_k {
            return 0;
        }

        for k in (min_k..=max_k).rev() {
            let prefix_len = k - 1;
            let q_start = len - prefix_len;
            let q_prefix = &self.history[q_start..len];
            let h = hash_ngram(q_prefix, anchor);
            let slots = self.tables[k - SUFFIX_MIN_KEY_LIMIT][h];
            for &raw_pos in &slots {
                if raw_pos == EMPTY {
                    continue;
                }
                let p = raw_pos as usize;
                // Require `p >= prefix_len` and at least 1 continuation token strictly inside `history`.
                if p < prefix_len || p + 1 >= len {
                    continue;
                }
                if self.history[p] != anchor {
                    continue;
                }
                if self.history[p - prefix_len..p] != *q_prefix {
                    continue;
                }
                let avail = (len - 1 - p).min(max_out);
                if avail >= min_draft {
                    out[..avail].copy_from_slice(&self.history[p + 1..p + 1 + avail]);
                    return avail;
                }
            }
        }
        0
    }

    /// Attempts to match a repeating structural template at the current context ending with
    /// `anchor` (NOT yet pushed into `self.history`, i.e. `self.len() == pos0`).
    ///
    /// Tries the gapped key `[history[len - 2], *, anchor]` first (catching repeating structures
    /// immediately after a variable slot such as `{"index": 2,` or `2. `), then falls back to the
    /// exact 2-token key `[history[len - 1], anchor]`. Requires two prior occurrences `p1 < p0`
    /// with `4 <= p0 - p1 <= 64`, confirmed as a genuine repeating template (`>= 3` identical
    /// tokens in the next `min(stride, 6)` positions, or a 3rd evenly-spaced key match `p2 = p1 - stride`).
    ///
    /// When confirmed, walks `j = 1..=max_draft` (`p0 + j < len`):
    /// - constant token (`t0 == t1`) -> emit `t0`
    /// - linear integer slot (both mapped by `num_map` with same kind, `v0 - v1 == v1 - v2` if `p2`
    ///   exists or `|v0 - v1| == 1` otherwise, and `v0 + delta` exists in `num_map`) -> emit `next_id`
    /// - otherwise -> stop cleanly before the unpredictable slot.
    pub fn match_template_drafts(
        &self,
        anchor: u32,
        num_map: Option<&NumericTokenMap>,
        min_draft: usize,
        max_draft: usize,
        out: &mut [u32],
    ) -> usize {
        let max_out = max_draft.min(out.len());
        if max_out == 0 || min_draft > max_out {
            return 0;
        }
        let len = self.history.len();
        if len >= 2 {
            let k = self.match_template_with_key(
                &self.gapped_tbl,
                2,
                self.history[len - 2],
                anchor,
                num_map,
                min_draft,
                max_out,
                out,
            );
            if k >= min_draft {
                return k;
            }
        }
        if len >= 1 {
            let k = self.match_template_with_key(
                &self.pair_tbl,
                1,
                self.history[len - 1],
                anchor,
                num_map,
                min_draft,
                max_out,
                out,
            );
            if k >= min_draft {
                return k;
            }
        }
        0
    }

    #[allow(clippy::too_many_arguments)]
    fn match_template_with_key(
        &self,
        tbl: &[[u32; 4]],
        key_back: usize,
        prev_tok: u32,
        anchor: u32,
        num_map: Option<&NumericTokenMap>,
        min_draft: usize,
        max_out: usize,
        out: &mut [u32],
    ) -> usize {
        let len = self.history.len();
        let h = hash2(prev_tok, anchor);
        let slots = tbl[h];

        let mut cands = [0usize; 4];
        let mut n_cands = 0usize;
        for &raw in &slots {
            if raw == EMPTY {
                continue;
            }
            let p = raw as usize;
            if p < key_back || p + 1 >= len {
                continue;
            }
            if self.history[p] == anchor && self.history[p - key_back] == prev_tok {
                cands[n_cands] = p;
                n_cands += 1;
            }
        }
        if n_cands < 2 {
            return 0;
        }

        for i in 0..n_cands {
            let p0 = cands[i];
            for j in (i + 1)..n_cands {
                let p1 = cands[j];
                if p1 >= p0 {
                    continue;
                }
                let stride = p0 - p1;
                if !(TEMPLATE_MIN_STRIDE..=TEMPLATE_MAX_STRIDE).contains(&stride) {
                    continue;
                }

                let has_p2 = p1 >= stride && {
                    let p2 = p1 - stride;
                    p2 >= key_back
                        && self.history[p2] == anchor
                        && self.history[p2 - key_back] == prev_tok
                };

                let check_len = stride.min(6).min(len - p0);
                let mut exact_matches = 0usize;
                for off in 1..=check_len {
                    let t0 = if p0 + off < len {
                        self.history[p0 + off]
                    } else {
                        anchor
                    };
                    if t0 == self.history[p1 + off] {
                        exact_matches += 1;
                    }
                }
                if exact_matches < 3 && !has_p2 {
                    continue;
                }

                let mut count = 0usize;
                let max_j = max_out.min(len - 1 - p0);
                for off in 1..=max_j {
                    let t0 = self.history[p0 + off];
                    let t1 = self.history[p1 + off];
                    if t0 == t1 {
                        out[count] = t0;
                        count += 1;
                    } else if let Some(nm) = num_map {
                        let (Some((k0, v0)), Some((k1, v1))) = (nm.get_num(t0), nm.get_num(t1))
                        else {
                            break;
                        };
                        if k0 != k1 {
                            break;
                        }
                        let delta = v0.wrapping_sub(v1);
                        if delta == 0 {
                            break;
                        }
                        if has_p2 {
                            let p2 = p1 - stride;
                            let Some((k2, v2)) = nm.get_num(self.history[p2 + off]) else {
                                break;
                            };
                            if k2 != k0 || delta != v1.wrapping_sub(v2) {
                                break;
                            }
                        } else if delta != 1 && delta != -1 {
                            break;
                        }
                        let next_v = v0.wrapping_add(delta);
                        let Some(next_id) = nm.get_id(k0, next_v) else {
                            break;
                        };
                        out[count] = next_id;
                        count += 1;
                    } else {
                        break;
                    }
                }
                if count >= min_draft {
                    return count;
                }
            }
        }
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_continuation_and_anchor_alignment() {
        let mut idx = LaneSuffixIndex::new();
        // Prior sequence: [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120]
        // Followed by repeated prefix [10, 20, 30]; anchor = 40 (not yet pushed!)
        idx.extend(&[10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 10, 20, 30]);
        assert_eq!(idx.len(), 15);

        let mut out = [0u32; 7];
        let k = idx.match_drafts(40, 4, 4, 7, &mut out);
        assert_eq!(k, 7);
        assert_eq!(out, [50, 60, 70, 80, 90, 100, 110]);
    }

    #[test]
    fn longest_key_preferred_over_shorter_recent_match() {
        let mut idx = LaneSuffixIndex::new();
        // Match A (k=6): [1, 2, 3, 4, 5, 6] -> [100, 101, 102, 103, 104, 105, 106]
        idx.extend(&[1, 2, 3, 4, 5, 6, 100, 101, 102, 103, 104, 105, 106]);
        // Match B (k=4, more recent): [99, 98, 3, 4, 5, 6] -> [200, 201, 202, 203, 204]
        idx.extend(&[99, 98, 3, 4, 5, 6, 200, 201, 202, 203, 204]);
        // Query ends with [1, 2, 3, 4, 5] + anchor=6 -> must prefer k=6 (Match A)!
        idx.extend(&[1, 2, 3, 4, 5]);

        let mut out = [0u32; 7];
        let k = idx.match_drafts(6, 4, 4, 7, &mut out);
        assert_eq!(k, 7);
        assert_eq!(out, [100, 101, 102, 103, 104, 105, 106]);

        // With a different token before 3..6, falls back to Match B (k=4, most recent).
        let mut idx2 = LaneSuffixIndex::new();
        idx2.extend(&[1, 2, 3, 4, 5, 6, 100, 101, 102, 103, 104, 105, 106]);
        idx2.extend(&[99, 98, 3, 4, 5, 6, 200, 201, 202, 203, 204]);
        idx2.extend(&[77, 88, 3, 4, 5]);
        let k2 = idx2.match_drafts(6, 4, 4, 7, &mut out);
        assert_eq!(k2, 7);
        assert_eq!(out, [200, 201, 202, 203, 204, 77, 88]);
    }

    #[test]
    fn min_key_3_4_5_6_and_min_draft_filtering() {
        let mut idx = LaneSuffixIndex::new();
        // Only 3 tokens before anchor=40 match, and only 3 continuation tokens follow.
        idx.extend(&[20, 30, 40, 50, 60, 70, 20, 30]);
        let mut out = [0u32; 7];

        // min_key=4 must fail to match a 3-gram.
        assert_eq!(idx.match_drafts(40, 4, 1, 7, &mut out), 0);
        // min_key=3 with min_draft=4 must fail (only 3 continuation tokens available? Wait: [50,60,70,20,30] = 5!).
        let k = idx.match_drafts(40, 3, 4, 7, &mut out);
        assert_eq!(k, 5);
        assert_eq!(&out[..k], &[50, 60, 70, 20, 30]);

        // Now enforce avail < min_draft cleanly.
        let mut idx2 = LaneSuffixIndex::new();
        idx2.extend(&[1, 2, 3, 4, 5, 6, 1, 2, 3]);
        // Only [5, 6, 1, 2, 3] = 5 tokens follow pos=3 (anchor=4).
        assert_eq!(idx2.match_drafts(4, 4, 6, 7, &mut out), 0);
        assert_eq!(idx2.match_drafts(4, 4, 5, 7, &mut out), 5);
        assert_eq!(&out[..5], &[5, 6, 1, 2, 3]);

        // Only 2 tokens follow pos=3 if anchor is at len-3.
        let mut idx3 = LaneSuffixIndex::new();
        idx3.extend(&[10, 20, 30, 40, 50, 60, 70]);
        // Empty / short context cannot underflow or panic.
        assert_eq!(idx3.match_drafts(40, 4, 1, 7, &mut out), 0);
        assert_eq!(LaneSuffixIndex::new().match_drafts(1, 3, 1, 7, &mut out), 0);
    }

    #[test]
    fn second_slot_handles_short_tail_occurrence() {
        let mut idx = LaneSuffixIndex::new();
        // First occurrence has >= 7 continuation tokens.
        idx.extend(&[1, 2, 3, 4, 11, 12, 13, 14, 15, 16, 17]);
        // Second (most recent) occurrence only has 3 tokens left before query ([1, 2, 3]).
        idx.extend(&[1, 2, 3, 4, 1, 2, 3]);
        let mut out = [0u32; 7];
        // slot[0] has avail = 3 (< min_draft 4), so slot[1] is selected with avail = 7!
        let k = idx.match_drafts(4, 4, 4, 7, &mut out);
        assert_eq!(k, 7);
        assert_eq!(out, [11, 12, 13, 14, 15, 16, 17]);
    }

    #[test]
    fn truncate_and_clear_drop_removed_matches() {
        let mut idx = LaneSuffixIndex::new();
        idx.extend(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 1, 2, 3]);
        let mut out = [0u32; 7];
        assert_eq!(idx.match_drafts(4, 4, 4, 7, &mut out), 7);

        // Truncate back to just [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3] is impossible by truncation alone,
        // so truncate to remove the later pattern and verify rebuilding matches prefix cleanly.
        idx.truncate(8);
        assert_eq!(idx.len(), 8);
        assert_eq!(idx.as_slice(), &[1, 2, 3, 4, 5, 6, 7, 8]);
        idx.extend(&[1, 2, 3]);
        assert_eq!(idx.match_drafts(4, 4, 4, 7, &mut out), 7);
        assert_eq!(out, [5, 6, 7, 8, 1, 2, 3]);

        // Truncate removing the earlier match entirely (leaving only [1, 2, 3]).
        idx.truncate(3);
        assert_eq!(idx.match_drafts(4, 4, 1, 7, &mut out), 0);

        // Truncate >= len is a no-op.
        idx.truncate(100);
        assert_eq!(idx.len(), 3);

        idx.clear();
        assert!(idx.is_empty());
        assert_eq!(idx.match_drafts(4, 3, 1, 7, &mut out), 0);
    }

    #[test]
    fn repeated_json_and_python_patterns_match_7() {
        // Synthetic JSON-like token stream with repeated keys/punctuation.
        let mut json = LaneSuffixIndex::new();
        let entry = [100u32, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111];
        json.extend(&entry);
        json.extend(&[900, 901, 902]);
        json.extend(&entry[..4]); // ends before entry[4]
        let mut out = [0u32; 7];
        let k = json.match_drafts(entry[4], 4, 4, 7, &mut out);
        assert_eq!(k, 7);
        assert_eq!(out, [105, 106, 107, 108, 109, 110, 111]);

        // Synthetic Python method boilerplate.
        let mut py = LaneSuffixIndex::new();
        let def_block = [
            200u32, 201, 202, 203, 204, 205, 206, 207, 208, 209, 210, 211, 212, 213, 214,
        ];
        py.extend(&def_block);
        py.extend(&[500, 501]);
        py.extend(&def_block[..5]);
        let kp = py.match_drafts(def_block[5], 4, 4, 7, &mut out);
        assert_eq!(kp, 7);
        assert_eq!(out, [206, 207, 208, 209, 210, 211, 212]);
    }

    #[test]
    fn numeric_token_map_parses_bare_and_spaced_integers() {
        let pieces: Vec<(u32, &str)> = vec![
            (0, "0"),
            (1, "1"),
            (2, "42"),
            (3, " 7"),
            (4, " 0"),
            (5, "01"),
            (6, " 01"),
            (7, "1.5"),
            (8, " 1 "),
            (9, "-1"),
            (10, "1000000"),
            (11, " "),
            (12, ""),
            (13, "999999"),
        ];
        let nm = NumericTokenMap::from_vocab_pieces(pieces.into_iter());
        assert_eq!(nm.len(), 6);
        assert_eq!(nm.get_num(0), Some((0, 0)));
        assert_eq!(nm.get_num(1), Some((0, 1)));
        assert_eq!(nm.get_num(2), Some((0, 42)));
        assert_eq!(nm.get_num(3), Some((1, 7)));
        assert_eq!(nm.get_num(4), Some((1, 0)));
        assert_eq!(nm.get_num(13), Some((0, 999999)));
        assert_eq!(nm.get_id(0, 0), Some(0));
        assert_eq!(nm.get_id(0, 42), Some(2));
        assert_eq!(nm.get_id(1, 7), Some(3));
        assert_eq!(nm.get_id(1, 0), Some(4));
        assert_eq!(nm.get_id(0, 999999), Some(13));
        for bad in [5u32, 6, 7, 8, 9, 10, 11, 12, 999] {
            assert_eq!(nm.get_num(bad), None, "expected token {bad} to be rejected");
        }
    }

    #[test]
    fn template_json_array_with_linear_index_and_nonlinear_square() {
        // Simple token vocab covering a realistic 10-record JSON array with:
        // - linear `"index": n` (1..=10)
        // - non-linear `"square": n*n` (1, 4, 9, ..., 100)
        let mut pieces: Vec<(u32, String)> = vec![
            (1, "{".into()),
            (2, "\"".into()),
            (3, "index".into()),
            (4, "\":".into()),
            (5, " ".into()),
            (6, ",".into()),
            (7, " \"".into()),
            (8, "square".into()),
            (9, "}".into()),
            (10, ",\n".into()),
            (11, "  ".into()),
        ];
        let mut next_id = 100u32;
        let mut num_to_tok = HashMap::new();
        for v in 1i64..=120 {
            let id = next_id;
            next_id += 1;
            pieces.push((id, v.to_string()));
            num_to_tok.insert(v, id);
        }
        let nm = NumericTokenMap::from_vocab_pieces(pieces.iter().map(|(id, s)| (*id, s.as_str())));

        // Record format (15 tokens):
        //   { " index ": ' ' <n> , ' "' square ": ' ' <n*n> } ,\n '  '
        let make_rec = |n: i64| -> Vec<u32> {
            vec![
                1, 2, 3, 4, 5, num_to_tok[&n], 6, 7, 8, 4, 5, num_to_tok[&(n * n)], 9, 10, 11,
            ]
        };

        let mut all = Vec::new();
        for n in 1..=10 {
            all.extend(make_rec(n));
        }
        let rec_len = 15usize;
        let mut idx = LaneSuffixIndex::new();
        let mut out = [0u32; 15];
        let mut total_matched = 0usize;
        let mut matched_recs = 0usize;

        for (pos, &tok) in all.iter().enumerate() {
            let rec_idx = pos / rec_len;
            let in_rec = pos % rec_len;
            // Right at `},\n` (in_rec == 13) of record 4..=9, template drafter predicts the entire
            // next record through `"square": ` (12 exact tokens!) and stops cleanly BEFORE `<n*n>`!
            if rec_idx >= 3 && rec_idx <= 8 && in_rec == 13 {
                let k = idx.match_template_drafts(tok, Some(&nm), 5, 15, &mut out);
                assert_eq!(
                    k, 12,
                    "record {} expected 12 exact draft tokens before nonlinear square, got {k}",
                    rec_idx + 1
                );
                let expected = make_rec((rec_idx + 2) as i64);
                // out[0] = "  " (11), out[1..12] = first 11 tokens of next record up to `"square": `
                let mut exp_slice = Vec::with_capacity(12);
                exp_slice.push(11);
                exp_slice.extend_from_slice(&expected[..11]);
                assert_eq!(
                    &out[..k],
                    exp_slice.as_slice(),
                    "mismatch predicting record {}",
                    rec_idx + 2
                );
                total_matched += k;
                matched_recs += 1;
            }
            idx.push(tok);
        }
        assert_eq!(matched_recs, 6);
        assert_eq!(total_matched / matched_recs, 12);

        // Verify exact average >= 6 across anchor positions on record 4..10 as well.
        assert!((total_matched as f64) / (matched_recs as f64) >= 6.0);
    }

    #[test]
    fn template_numbered_list_and_prose_no_false_positive() {
        // Numbered list: "1. item\n2. item\n3. item\n"
        // Tokens: [num, ".", " ", "item", "\n"] (stride = 5)
        let mut pieces: Vec<(u32, String)> = vec![
            (1, ".".into()),
            (2, " ".into()),
            (3, "item".into()),
            (4, "\n".into()),
        ];
        for n in 1..=10 {
            pieces.push((100 + n, n.to_string()));
        }
        let nm = NumericTokenMap::from_vocab_pieces(pieces.iter().map(|(id, s)| (*id, s.as_str())));

        let mut idx = LaneSuffixIndex::new();
        // Records 1, 2, and prefix of 3 ("3.")
        idx.extend(&[
            101, 1, 2, 3, 4, // 1. item\n
            102, 1, 2, 3, 4, // 2. item\n
            103, 1, // 3.
        ]);
        let mut out = [0u32; 15];
        // anchor = " " (2) -> predicts ["item", "\n", "4", "."]!
        let k = idx.match_template_drafts(2, Some(&nm), 1, 15, &mut out);
        assert_eq!(k, 4);
        assert_eq!(&out[..k], &[3, 4, 104, 1]);

        // Also check after pushing " ", "item", "\n", anchor = "4" would differ,
        // so push " ", "item" and test anchor = "\n" (4) -> predicts ["4", ".", " ", "item"]!
        idx.extend(&[2, 3]);
        let k2 = idx.match_template_drafts(4, Some(&nm), 1, 15, &mut out);
        assert_eq!(k2, 4);
        assert_eq!(&out[..k2], &[104, 1, 2, 3]);

        // Random prose / non-repeating code must return 0 (zero false positives!).
        let mut prose = LaneSuffixIndex::new();
        let prose_toks: Vec<u32> = vec![
            10, 11, 12, 13, 14, 15, 16, 17, 18, 19,
            20, 21, 11, 12, 24, 25, 26, 27, 28, 29,
            30, 31, 32, 33, 34, 35, 36, 37, 38, 39,
            40, 11, 12,
        ];
        prose.extend(&prose_toks[..prose_toks.len() - 1]);
        assert_eq!(
            prose.match_template_drafts(*prose_toks.last().unwrap(), Some(&nm), 1, 15, &mut out),
            0,
            "accidental 2-token repeat in prose must not trigger template match"
        );

        // Even with non-repeating tokens everywhere -> 0.
        let mut uniq = LaneSuffixIndex::new();
        for t in 1u32..=120 {
            assert_eq!(uniq.match_template_drafts(t, Some(&nm), 1, 15, &mut out), 0);
            uniq.push(t);
        }
    }
}
