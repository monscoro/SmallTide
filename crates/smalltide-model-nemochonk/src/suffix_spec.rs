//! Zero-ULP lossless CPU Suffix Big-Jump & General Structural Template drafter for greedy `C=1` decode.
//!
//! Maintains the exact lane token sequence `0..state.pos` together with fixed-size
//! last-2-occurrence hash tables for n-gram key lengths `k = 3..=6` (zero allocations
//! during decode), plus gapped `[t[-2], *, t[0]]` and pair `[t[-1], t[0]]` structural
//! template tables (6 recent occurrences/bucket).
//!
//! Wave 4C upgrades (100% general, 0-ULP exact trunk-verified):
//! - `TEMPLATE_MAX_STRIDE = 256` (catches multi-field JSON/YAML/table/code records up to 256 tokens)
//! - Wildcard-anchor probe `[history[len-2], history[len-1], *]` so templates fire immediately even
//!   when the newly emitted `anchor` is an unseen variable token (number, identifier, string).
//! - Multi-token integer spans (`1..=3` digit tokens, supporting zero-padded sub-chunks like
//!   Tekken's right-to-left 3-digit grouping `"1" + "024"` for `1024`) with general constant,
//!   linear (`v0 + d1`), and confirmed quadratic (`v0 + d1 + dd`) finite-difference extrapolation.
//! - Multi-record unrolling up to `max_draft` (`<= 31` tokens) in a single trunk verify pass!

use std::collections::HashMap;

pub const SUFFIX_MIN_KEY_LIMIT: usize = 3;
pub const SUFFIX_MAX_KEY: usize = 6;
const NUM_TABLES: usize = SUFFIX_MAX_KEY - SUFFIX_MIN_KEY_LIMIT + 1;
const TABLE_BITS: usize = 16;
const TABLE_SIZE: usize = 1 << TABLE_BITS;
const TABLE_MASK: usize = TABLE_SIZE - 1;
const TEMPLATE_BUCKETS: usize = 1 << 16;
const TEMPLATE_MASK: usize = TEMPLATE_BUCKETS - 1;
const TEMPLATE_SLOTS: usize = 24;
const TEMPLATE_MIN_STRIDE: usize = 4;
const TEMPLATE_MAX_STRIDE: usize = 256;
const EMPTY: u32 = u32::MAX;

/// Parses pure ASCII decimal digit pieces, including zero-padded digit chunks (`"00"`, `"024"`):
/// - `kind = 0`: bare digits (`"0"`, `"00"`, `"024"`, `"123"`, ...)
/// - `kind = 1`: single leading space + digits (`" 0"`, `" 123"`, ...)
#[inline]
fn parse_digit_piece(piece: &str) -> Option<(u8, &str)> {
    let (kind, digits) = if let Some(rest) = piece.strip_prefix(' ') {
        (1u8, rest)
    } else {
        (0u8, piece)
    };
    if digits.is_empty() || digits.len() > 6 {
        return None;
    }
    if !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((kind, digits))
}

/// Vocabulary map for pure decimal digit tokens (including zero-padded BPE sub-chunks like `"024"`),
/// enabling exact multi-token integer parsing and Tekken/tiktoken-compatible re-tokenization
/// for constant, linear, and quadratic structural template extrapolation.
#[derive(Debug, Clone)]
pub struct NumericTokenMap {
    /// Indexed by token ID: `Some((kind, digits_string))`.
    id_to_digits: Vec<Option<(u8, String)>>,
    /// Reverse lookup `(kind, exact_digits_string) -> token_id`.
    digits_to_id: HashMap<(u8, String), u32>,
    /// True when the vocabulary has 3-digit zero-padded chunks (`"000"`..`"099"`), indicating
    /// 3-digit BPE digit grouping (`\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`).
    has_3digit_padded: bool,
}

impl NumericTokenMap {
    pub fn from_vocab_pieces<'a>(pieces: impl Iterator<Item = (u32, &'a str)>) -> Self {
        let mut id_to_digits: Vec<Option<(u8, String)>> = Vec::new();
        let mut digits_to_id: HashMap<(u8, String), u32> = HashMap::new();
        for (id, piece) in pieces {
            if let Some((kind, digits)) = parse_digit_piece(piece) {
                let idx = id as usize;
                if idx >= id_to_digits.len() {
                    id_to_digits.resize(idx + 1, None);
                }
                let d_str = digits.to_string();
                id_to_digits[idx] = Some((kind, d_str.clone()));
                digits_to_id.entry((kind, d_str)).or_insert(id);
            }
        }
        let has_3digit_padded = digits_to_id.contains_key(&(0, "000".to_string()))
            && digits_to_id.contains_key(&(0, "001".to_string()));
        Self {
            id_to_digits,
            digits_to_id,
            has_3digit_padded,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.digits_to_id.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.digits_to_id.is_empty()
    }

    #[inline]
    pub fn get_digits(&self, id: u32) -> Option<(u8, &str)> {
        self.id_to_digits
            .get(id as usize)
            .and_then(|o| o.as_ref())
            .map(|(k, s)| (*k, s.as_str()))
    }

    /// Legacy single-token helper (non-zero-padded integers).
    #[inline]
    pub fn get_num(&self, id: u32) -> Option<(u8, i64)> {
        let (k, d) = self.get_digits(id)?;
        if d.len() > 1 && d.starts_with('0') {
            return None;
        }
        Some((k, d.parse::<i64>().ok()?))
    }

    #[inline]
    pub fn get_id(&self, kind: u8, val: i64) -> Option<u32> {
        if val < 0 {
            return None;
        }
        self.digits_to_id.get(&(kind, val.to_string())).copied()
    }

    /// Parses a contiguous `1..=3` token non-negative integer starting at `toks[0]`.
    /// Returns `Some((kind, value, n_tokens, min_width))`.
    /// Subsequent tokens in a multi-token integer must have `kind == 0` (no leading space).
    #[inline]
    pub fn parse_span(&self, toks: &[u32]) -> Option<(u8, i64, usize, usize)> {
        if toks.is_empty() {
            return None;
        }
        let (k0, d0) = self.get_digits(toks[0])?;
        let mut buf = String::with_capacity(12);
        buf.push_str(d0);
        let mut n_toks = 1usize;
        while n_toks < 3 && n_toks < toks.len() && buf.len() < 12 {
            if let Some((kn, dn)) = self.get_digits(toks[n_toks]) {
                if kn == 0 {
                    buf.push_str(dn);
                    n_toks += 1;
                    continue;
                }
            }
            break;
        }
        // Reject leading zeros on multi-digit integers unless zero-padded width is explicit (e.g. "01")
        let zero_padded = buf.len() > 1 && buf.starts_with('0');
        let min_width = if zero_padded { buf.len() } else { 0 };
        let val = buf.parse::<i64>().ok()?;
        Some((k0, val, n_toks, min_width))
    }

    /// Encodes non-negative integer `val` into `1..=4` exact vocab digit tokens.
    /// Uses right-to-left 3-digit grouping (`\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))`) when
    /// `self.has_3digit_padded` is true (matching Mistral Tekken v15), falling back to greedy
    /// left-to-right longest-chunk matching.
    pub fn encode_span(
        &self,
        kind: u8,
        val: i64,
        min_width: usize,
        out: &mut [u32],
    ) -> usize {
        if val < 0 || out.is_empty() {
            return 0;
        }
        let s = if min_width > 0 {
            format!("{val:0>width$}", width = min_width)
        } else {
            val.to_string()
        };
        // Fast path: exact single token
        if let Some(&id) = self.digits_to_id.get(&(kind, s.clone())) {
            out[0] = id;
            return 1;
        }
        // Multi-token right-to-left 3-digit grouping (Tekken v15 / Mistral / standard 3-digit BPE)
        if self.has_3digit_padded && s.len() > 3 {
            let rem = s.len() % 3;
            let first_len = if rem == 0 { 3 } else { rem };
            let n_chunks = (s.len() - first_len) / 3 + 1;
            if n_chunks <= out.len() {
                let mut ok = true;
                let mut pos = 0usize;
                for ci in 0..n_chunks {
                    let clen = if ci == 0 { first_len } else { 3 };
                    let ck = if ci == 0 { kind } else { 0 };
                    let chunk = &s[pos..pos + clen];
                    if let Some(&id) = self.digits_to_id.get(&(ck, chunk.to_string())) {
                        out[ci] = id;
                        pos += clen;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    return n_chunks;
                }
            }
        }
        // Fallback: greedy left-to-right longest digit chunk (up to 3 digits)
        let mut pos = 0usize;
        let mut cnt = 0usize;
        while pos < s.len() && cnt < out.len() {
            let ck = if pos == 0 { kind } else { 0 };
            let max_take = (s.len() - pos).min(3);
            let mut matched = false;
            for take in (1..=max_take).rev() {
                let chunk = &s[pos..pos + take];
                if let Some(&id) = self.digits_to_id.get(&(ck, chunk.to_string())) {
                    out[cnt] = id;
                    cnt += 1;
                    pos += take;
                    matched = true;
                    break;
                }
            }
            if !matched {
                return 0;
            }
        }
        if pos == s.len() { cnt } else { 0 }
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

#[derive(Clone, Debug)]
enum TemplateSlot {
    Const(u32),
    Cycle2 {
        a: u32,
        b: u32,
        idx: u8,
    },
    Cycle3 {
        vals: [u32; 3],
        idx: u8,
    },
    Num {
        kind: u8,
        min_width: usize,
        v_cur: i64,
        d1: i64,
        dd: i64,
    },
}

/// Per-lane CPU suffix n-gram index (`k = 3..=6`) plus gapped `[t[-2], *, t[0]]` and pair `[t[-1], t[0]]`
/// structural template tables (6 occurrences/bucket).
pub struct LaneSuffixIndex {
    history: Vec<u32>,
    tables: Vec<Vec<[u32; 2]>>,
    gapped_tbl: Vec<[u32; TEMPLATE_SLOTS]>,
    pair_tbl: Vec<[u32; TEMPLATE_SLOTS]>,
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
            gapped_tbl: vec![[EMPTY; TEMPLATE_SLOTS]; TEMPLATE_BUCKETS],
            pair_tbl: vec![[EMPTY; TEMPLATE_SLOTS]; TEMPLATE_BUCKETS],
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
        self.gapped_tbl.fill([EMPTY; TEMPLATE_SLOTS]);
        self.pair_tbl.fill([EMPTY; TEMPLATE_SLOTS]);
    }

    pub fn truncate(&mut self, new_len: usize) {
        if new_len >= self.history.len() {
            return;
        }
        self.history.truncate(new_len);
        for tbl in &mut self.tables {
            tbl.fill([EMPTY, EMPTY]);
        }
        self.gapped_tbl.fill([EMPTY; TEMPLATE_SLOTS]);
        self.pair_tbl.fill([EMPTY; TEMPLATE_SLOTS]);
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
            let cur = &mut self.pair_tbl[h_pair];
            if cur[0] != pos {
                for s in (1..TEMPLATE_SLOTS).rev() {
                    cur[s] = cur[s - 1];
                }
                cur[0] = pos;
            }
        }
        if idx >= 2 {
            let h_gap = hash2(self.history[idx - 2], last);
            let cur = &mut self.gapped_tbl[h_gap];
            if cur[0] != pos {
                for s in (1..TEMPLATE_SLOTS).rev() {
                    cur[s] = cur[s - 1];
                }
                cur[0] = pos;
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

    /// General structural template matcher (`anchor` NOT yet pushed into `self.history`):
    /// 1. Gapped key `[history[len-2], *, anchor]`
    /// 2. Pair key `[history[len-1], anchor]`
    /// 3. Wildcard-anchor key `[history[len-2], history[len-1], *]` (fires even when `anchor` is
    ///    a freshly-generated unseen value token right after a repeating 2-token key like `": "`!)
    ///
    /// Supports multi-token integers, constant/linear/quadratic finite-difference extrapolation,
    /// and multi-record unrolling up to `max_draft` (`<= 31` tokens).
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
                anchor,
                0,
                num_map,
                min_draft,
                max_out,
                out,
            );
            if k >= min_draft {
                return k;
            }
        }
        // 2-token integer followed by delimiter `anchor` (e.g. `": " + "1" + "024" + ","`):
        // probe `pair_tbl` at `[len-4, len-3]` and verify `anchor` matches right after the numeric span!
        if len >= 4 {
            if let Some(nm) = num_map {
                if nm.get_digits(anchor).is_none()
                    && nm.get_digits(self.history[len - 1]).is_some()
                    && nm.get_digits(self.history[len - 2]).is_some()
                {
                    let k = self.match_template_with_key(
                        &self.pair_tbl,
                        1,
                        self.history[len - 4],
                        self.history[len - 3],
                        anchor,
                        3,
                        num_map,
                        min_draft,
                        max_out,
                        out,
                    );
                    if k >= min_draft {
                        return k;
                    }
                }
            }
        }
        if len >= 1 {
            let k = self.match_template_with_key(
                &self.pair_tbl,
                1,
                self.history[len - 1],
                anchor,
                anchor,
                0,
                num_map,
                min_draft,
                max_out,
                out,
            );
            if k >= min_draft {
                return k;
            }
        }
        // Wildcard-anchor probe: `[..., history[len-2], history[len-1], *]` where `*` is `anchor`.
        if len >= 2 {
            let k = self.match_template_with_key(
                &self.pair_tbl,
                1,
                self.history[len - 2],
                self.history[len - 1],
                anchor,
                1,
                num_map,
                min_draft,
                max_out,
                out,
            );
            if k >= min_draft {
                return k;
            }
        }
        // 2-token integer wildcard-anchor: `anchor` is 2nd digit token (e.g. `"024"` after `"1"`).
        if len >= 3 {
            if let Some(nm) = num_map {
                if nm.get_digits(anchor).is_some() && nm.get_digits(self.history[len - 1]).is_some() {
                    let k = self.match_template_with_key(
                        &self.pair_tbl,
                        1,
                        self.history[len - 3],
                        self.history[len - 2],
                        anchor,
                        2,
                        num_map,
                        min_draft,
                        max_out,
                        out,
                    );
                    if k >= min_draft {
                        return k;
                    }
                }
            }
        }
        0
    }

    #[allow(clippy::too_many_arguments)]
    fn match_template_with_key(
        &self,
        tbl: &[[u32; TEMPLATE_SLOTS]],
        key_back: usize,
        prev_tok: u32,
        key_tok: u32,
        anchor_tok: u32,
        skip_var_after_key: usize,
        num_map: Option<&NumericTokenMap>,
        min_draft: usize,
        max_out: usize,
        out: &mut [u32],
    ) -> usize {
        let len = self.history.len();
        let h = hash2(prev_tok, key_tok);
        let slots = tbl[h];
        let is_wildcard = skip_var_after_key > 0;
        let is_num_delim = skip_var_after_key == 3;
        // Current key's own position in `history` (for wildcard/num-delim probe) so we exclude it from `cands`!
        let cur_key_pos = if is_wildcard {
            len.saturating_sub(skip_var_after_key)
        } else {
            len
        };
        let cur_prev_pos = cur_key_pos.saturating_sub(key_back);

        // Helper: advance past the variable token (or multi-token number [+ delimiter]) after `p`.
        let start_after = |p: usize| -> usize {
            if !is_wildcard {
                return p + 1;
            }
            let after_val = if let Some(nm) = num_map {
                if let Some((_, _, n_toks, _)) = nm.parse_span(&self.history[p + 1..]) {
                    (p + 1 + n_toks).min(len)
                } else {
                    (p + 2).min(len)
                }
            } else {
                (p + 2).min(len)
            };
            if is_num_delim {
                (after_val + 1).min(len)
            } else {
                after_val
            }
        };

        // Collect all valid recent occurrences of the key (newest first) and score their backward
        // context match up to 5 tokens (`history[p - key_back - d] == history[cur_prev_pos - d]`),
        // cleanly disambiguating repeated delimiters like `": "` / `", "` across distinct fields!
        let mut raw_cands = [0usize; TEMPLATE_SLOTS];
        let mut raw_scores = [0usize; TEMPLATE_SLOTS];
        let mut n_raw = 0usize;
        let max_ctx_d = cur_prev_pos.min(5);
        for &raw in &slots {
            if raw == EMPTY {
                continue;
            }
            let p = raw as usize;
            if p < key_back || p >= cur_key_pos || p + 1 >= len {
                continue;
            }
            if is_wildcard && p + 2 >= len {
                continue;
            }
            if self.history[p] == key_tok && self.history[p - key_back] == prev_tok {
                if is_num_delim {
                    // Verify delimiter `anchor_tok` actually follows the numeric span at `p + 1`.
                    let sa = start_after(p);
                    if sa == 0 || sa > len || self.history[sa - 1] != anchor_tok {
                        continue;
                    }
                }
                let p_prev = p - key_back;
                let mut sc = 0usize;
                for d in 1..=max_ctx_d {
                    if p_prev >= d && self.history[p_prev - d] == self.history[cur_prev_pos - d] {
                        sc = d;
                    } else {
                        break;
                    }
                }
                raw_cands[n_raw] = p;
                raw_scores[n_raw] = sc;
                n_raw += 1;
            }
        }
        if n_raw < 2 {
            return 0;
        }
        // Pick the deepest context depth `best_d` (5 down to 1) with >= 2 matching candidates.
        // For wildcard probes with available context (`max_ctx_d >= 1`), require `best_d >= 1`.
        let mut best_d = 0usize;
        for d in (1..=max_ctx_d).rev() {
            let cnt = (0..n_raw).filter(|&idx| raw_scores[idx] >= d).count();
            if cnt >= 2 {
                best_d = d;
                break;
            }
        }
        if is_wildcard && max_ctx_d >= 1 && best_d == 0 {
            return 0;
        }
        let mut cands_arr = [0usize; TEMPLATE_SLOTS];
        let mut n_cands = 0usize;
        for idx in 0..n_raw {
            if raw_scores[idx] >= best_d {
                cands_arr[n_cands] = raw_cands[idx];
                n_cands += 1;
            }
        }
        let cands = &cands_arr;

        for i in 0..n_cands {
            let p0 = cands[i];
            for j in (i + 1)..n_cands {
                let p1 = cands[j];
                if p1 >= p0 {
                    continue;
                }
                let stride01 = p0 - p1;
                if !(TEMPLATE_MIN_STRIDE..=TEMPLATE_MAX_STRIDE).contains(&stride01) {
                    continue;
                }

                // Locate p2 and p3 (next older matching key positions, allowing variable stride +/- 4).
                // Note: record #1 at the start of an array/list may have fewer preceding context tokens
                // than `best_d`, so fall back to `raw_cands` with `raw_scores >= min(best_d, 1)` for p2/p3!
                let mut p2_opt: Option<usize> = None;
                let mut p3_opt: Option<usize> = None;
                let min_p2_sc = best_d.min(1);
                for m in 0..n_raw {
                    let cand = raw_cands[m];
                    if cand < p1 && raw_scores[m] >= min_p2_sc {
                        let d = p1 - cand;
                        if d.abs_diff(stride01) <= 4 {
                            p2_opt = Some(cand);
                            for m2 in (m + 1)..n_raw {
                                let cand3 = raw_cands[m2];
                                if cand3 < cand && raw_scores[m2] >= min_p2_sc && (cand - cand3).abs_diff(d) <= 4 {
                                    p3_opt = Some(cand3);
                                    break;
                                }
                            }
                            break;
                        }
                    }
                }
                if p2_opt.is_none() && p1 >= stride01 {
                    let p2 = p1 - stride01;
                    let ctx_ok = if min_p2_sc > 0 {
                        p2 >= key_back + min_p2_sc
                            && (1..=min_p2_sc).all(|d| self.history[p2 - key_back - d] == self.history[cur_prev_pos - d])
                    } else {
                        true
                    };
                    if p2 >= key_back
                        && self.history[p2] == key_tok
                        && self.history[p2 - key_back] == prev_tok
                        && ctx_ok
                    {
                        p2_opt = Some(p2);
                    }
                }

                let s0 = start_after(p0);
                let s1 = start_after(p1);
                if s0 >= len || s1 >= p0 {
                    continue;
                }
                let s2_opt = p2_opt.map(&start_after);
                let s3_opt = p3_opt.map(&start_after);

                let check_len = 6usize.min(len - s0).min(p0 - s1);
                let mut exact_matches = 0usize;
                for off in 0..check_len {
                    if self.history[s0 + off] == self.history[s1 + off] {
                        exact_matches += 1;
                    }
                }
                if exact_matches < 3 && !(p2_opt.is_some() && exact_matches >= 2) {
                    continue;
                }

                // Walk one complete repeating cycle:
                // - Direct anchor: `c1` walks `p1 + 1 ..= p0` (`end1 = p0 + 1`).
                // - Wildcard anchor: `c1` walks `s1 .. s0` (`end1 = s0`), which includes the variable slot at `p0 + 1`!
                //   When `c0` reaches `cur_key_pos + 1` (the freshly-generated `anchor`!), `c1` is at `p0 + 1`
                //   (or `c0` reaches `len` while `c1 == p0 + 1`, where we extrapolate the variable slot using
                //   `v0` at `p0 + 1` vs `v1` at `p1 + 1` or stop cleanly if non-numeric!).
                // Guard: if wildcard `skip_var_after_key == 1` and `p0 + 1` was a multi-token number (>=2 tokens),
                // then a 1-token `anchor` might be only the FIRST token of a multi-token number (e.g. "1" of "1024")!
                // Wait for `skip_var_after_key == 2` once the 2nd digit token arrives instead of falsely predicting delimiter!
                let mut c0 = s0;
                let mut c1 = s1;
                let mut c2 = s2_opt.unwrap_or(0);
                let mut c3 = s3_opt.unwrap_or(0);
                let has_p2 = s2_opt.is_some();
                let has_p3 = s3_opt.is_some();

                let mut slots_rec: Vec<TemplateSlot> = Vec::with_capacity(32);
                let mut count = 0usize;
                let mut const_count = 0usize;
                let mut closed_record = false;

                // If `skip_var_after_key == 1` and `anchor_tok` is the FIRST digit token of a multi-token
                // extrapolated integer (e.g. `"1"` of `"1024"`), emit the remaining digit token(s) (`"024"`)
                // right away so we don't stall for an MTP step before continuing the full 47-token template!
                if skip_var_after_key == 1 {
                    if let Some(nm) = num_map {
                        if let (Some((k0, v0, n_toks0, w0)), Some((k1, v1, _, w1))) = (
                            nm.parse_span(&self.history[p0 + 1..len]),
                            nm.parse_span(&self.history[p1 + 1..p0]),
                        ) {
                            let d1 = v0.wrapping_sub(v1);
                            let mut dd = 0i64;
                            let mut ok_ext = false;
                            if k0 == k1 && d1 != 0 {
                                if let Some(p2) = p2_opt {
                                    if let Some((k2, v2, _, _)) = nm.parse_span(&self.history[p2 + 1..p1]) {
                                        if k2 == k0 {
                                            let d0 = v1.wrapping_sub(v2);
                                            if d1 == d0 {
                                                ok_ext = true;
                                            } else {
                                                let cand_dd = d1.wrapping_sub(d0);
                                                if cand_dd != 0 && cand_dd.abs() <= 100 {
                                                    if let Some(p3) = p3_opt {
                                                        if let Some((k3, v3, _, _)) = nm.parse_span(&self.history[p3 + 1..p2]) {
                                                            if k3 == k0 && d0.wrapping_sub(v2.wrapping_sub(v3)) == cand_dd {
                                                                dd = cand_dd;
                                                                ok_ext = true;
                                                            }
                                                        }
                                                    } else if cand_dd.abs() <= 8 {
                                                        dd = cand_dd;
                                                        ok_ext = true;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                } else if d1 == 1 || d1 == -1 {
                                    ok_ext = true;
                                }
                            }
                            if ok_ext {
                                let v_cur_exp = v0.wrapping_add(d1.wrapping_add(dd));
                                let min_w = if w0 == w1 { w0 } else { 0 };
                                let mut tmp = [0u32; 4];
                                let n_enc = nm.encode_span(k0, v_cur_exp, min_w, &mut tmp);
                                if n_enc >= 2 && tmp[0] == anchor_tok && count + (n_enc - 1) <= max_out {
                                    out[count..count + (n_enc - 1)].copy_from_slice(&tmp[1..n_enc]);
                                    count += n_enc - 1;
                                } else if n_toks0 >= 2 && nm.get_digits(self.history[len - 1]).is_none() {
                                    continue;
                                }
                            } else if n_toks0 >= 2 && nm.get_digits(self.history[len - 1]).is_none() {
                                continue;
                            }
                        }
                    }
                }

                let end1 = if is_wildcard { s0 } else { p0 + 1 };
                // Stop `c0` right at `cur_key_pos + 1` for wildcard probes so we don't try to parse
                // the current record's variable slot as a constant!
                let end0 = if is_wildcard { (cur_key_pos + 1).min(len) } else { len };

                while count < max_out && c0 < end0 && c1 < end1 {
                    let t0 = self.history[c0];
                    let t1 = self.history[c1];
                    if t0 == t1 {
                        out[count] = t0;
                        count += 1;
                        const_count += 1;
                        slots_rec.push(TemplateSlot::Const(t0));
                        c0 += 1;
                        c1 += 1;
                        if has_p2 && c2 < len { c2 += 1; }
                        if has_p3 && c3 < len { c3 += 1; }
                        if c1 == end1 {
                            closed_record = true;
                            break;
                        }
                        continue;
                    }

                    // Divergent token: first check general period-2 or period-3 cyclic token slot
                    // (e.g., alternating booleans/tags/categories confirmed across 3-4 consecutive records!).
                    if has_p2 && c2 < len && self.history[c2] == t0 {
                        // Confirmed period-2 alternation if `p3` also agrees (`t1 == t3`), or `const_count >= 4`:
                        let p3_ok = if has_p3 && c3 < len { self.history[c3] == t1 } else { const_count >= 4 };
                        if p3_ok {
                            out[count] = t1;
                            count += 1;
                            slots_rec.push(TemplateSlot::Cycle2 { a: t0, b: t1, idx: 0 });
                            c0 += 1;
                            c1 += 1;
                            c2 += 1;
                            if has_p3 && c3 < len { c3 += 1; }
                            if c1 == end1 {
                                closed_record = true;
                                break;
                            }
                            continue;
                        }
                    } else if has_p2 && has_p3 && c2 < len && c3 < len && self.history[c3] == t0 && self.history[c2] != t1 {
                        // Confirmed period-3 cycle (`t0, t1, t2, t0` -> next is `t2`!):
                        let t2 = self.history[c2];
                        out[count] = t2;
                        count += 1;
                        slots_rec.push(TemplateSlot::Cycle3 { vals: [t0, t1, t2], idx: 0 });
                        c0 += 1;
                        c1 += 1;
                        c2 += 1;
                        c3 += 1;
                        if c1 == end1 {
                            closed_record = true;
                            break;
                        }
                        continue;
                    }

                    // Divergent token: general multi-token integer span extrapolation (linear or quadratic!)
                    let Some(nm) = num_map else { break };
                    let (Some((k0, v0, l0, w0)), Some((k1, v1, l1, w1))) = (
                        nm.parse_span(&self.history[c0..len]),
                        nm.parse_span(&self.history[c1..end1]),
                    ) else {
                        break;
                    };
                    if k0 != k1 {
                        break;
                    }
                    let d1 = v0.wrapping_sub(v1);
                    if d1 == 0 {
                        break;
                    }
                    let mut dd = 0i64;
                    let mut ok_num = false;
                    let mut l2 = 0usize;
                    let mut l3 = 0usize;

                    if has_p2 && c2 < len {
                        if let Some((k2, v2, len2, _)) = nm.parse_span(&self.history[c2..len]) {
                            if k2 == k0 {
                                l2 = len2;
                                let d0 = v1.wrapping_sub(v2);
                                if d1 == d0 {
                                    dd = 0;
                                    ok_num = true;
                                } else {
                                    let cand_dd = d1.wrapping_sub(d0);
                                    if cand_dd != 0 && cand_dd.abs() <= 100 {
                                        if has_p3 && c3 < len {
                                            if let Some((k3, v3, len3, _)) = nm.parse_span(&self.history[c3..len]) {
                                                if k3 == k0 && d0.wrapping_sub(v2.wrapping_sub(v3)) == cand_dd {
                                                    l3 = len3;
                                                    dd = cand_dd;
                                                    ok_num = true;
                                                }
                                            }
                                        } else if cand_dd.abs() <= 8 && const_count >= 3 {
                                            dd = cand_dd;
                                            ok_num = true;
                                        }
                                    }
                                }
                            }
                        }
                    } else if d1 == 1 || d1 == -1 {
                        dd = 0;
                        ok_num = true;
                    }

                    if !ok_num {
                        break;
                    }
                    let next_d1 = d1.wrapping_add(dd);
                    let v_next = v0.wrapping_add(next_d1);
                    let min_w = if w0 == w1 { w0 } else { 0 };
                    let mut tmp = [0u32; 4];
                    let n_enc = nm.encode_span(k0, v_next, min_w, &mut tmp);
                    if n_enc == 0 || count + n_enc > max_out {
                        break;
                    }
                    out[count..count + n_enc].copy_from_slice(&tmp[..n_enc]);
                    count += n_enc;
                    slots_rec.push(TemplateSlot::Num {
                        kind: k0,
                        min_width: min_w,
                        v_cur: v_next,
                        d1: next_d1,
                        dd,
                    });
                    c0 += l0;
                    c1 += l1;
                    if has_p2 && l2 > 0 { c2 += l2; }
                    if has_p3 && l3 > 0 { c3 += l3; }
                    if c1 >= end1 {
                        closed_record = true;
                        break;
                    }
                }

                // Direct anchor closure right at virtual `history[len] == key_tok == anchor`:
                if !closed_record && !is_wildcard && c0 == len && c1 == p0 && count < max_out {
                    out[count] = key_tok;
                    count += 1;
                    slots_rec.push(TemplateSlot::Const(key_tok));
                    closed_record = true;
                }

                // Wildcard anchor closure: when `c1 == p0 + 1` (the variable slot right after `p0`),
                // `c0` has reached `cur_key_pos + 1` (the freshly-emitted `anchor`!). We can extrapolate
                // the NEXT variable slot from the previous 2..3 occurrences (`p0 + 1`, `p1 + 1`, `p2 + 1`)
                // and close the full cycle for 31-token multi-record unrolling!
                if !closed_record && is_wildcard && c1 == p0 + 1 && count < max_out {
                    if let Some(nm) = num_map {
                        // Build current anchor span (either `[anchor]` or `[history[len-1], anchor]` for 2-tok num)
                        let mut cur_span = [0u32; 2];
                        let cur_slice = if skip_var_after_key == 2 && len >= 1 {
                            cur_span[0] = self.history[len - 1];
                            // Note: we don't have `anchor` passed here? Wait: we have `p0+1`, `p1+1`, `p2+1`
                            // in `history`, so `v0` is at `p0+1` (prev record!), `v1` at `p1+1`, `v2` at `p2+1`!
                            // Therefore the value AFTER the current record (`cur = v0 + d1_next`) is `v_after = cur + d1_after`!
                            &cur_span[..0]
                        } else {
                            &cur_span[..0]
                        };
                        let _ = cur_slice;
                        if let (Some((k0, v0, _, w0)), Some((k1, v1, _, w1))) = (
                            nm.parse_span(&self.history[p0 + 1..len]),
                            nm.parse_span(&self.history[p1 + 1..p0]),
                        ) {
                            if k0 == k1 {
                                let d1 = v0.wrapping_sub(v1);
                                let mut dd = 0i64;
                                let mut ok_num = false;
                                if d1 != 0 {
                                    if let Some(p2) = p2_opt {
                                        if let Some((k2, v2, _, _)) = nm.parse_span(&self.history[p2 + 1..p1]) {
                                            if k2 == k0 {
                                                let d0 = v1.wrapping_sub(v2);
                                                if d1 == d0 {
                                                    dd = 0;
                                                    ok_num = true;
                                                } else {
                                                    let cand_dd = d1.wrapping_sub(d0);
                                                    if cand_dd != 0 && cand_dd.abs() <= 100 {
                                                        if let Some(p3) = p3_opt {
                                                            if let Some((k3, v3, _, _)) = nm.parse_span(&self.history[p3 + 1..p2]) {
                                                                if k3 == k0 && d0.wrapping_sub(v2.wrapping_sub(v3)) == cand_dd {
                                                                    dd = cand_dd;
                                                                    ok_num = true;
                                                                }
                                                            }
                                                        } else if cand_dd.abs() <= 8 && const_count >= 3 {
                                                            dd = cand_dd;
                                                            ok_num = true;
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    } else if d1 == 1 || d1 == -1 {
                                        dd = 0;
                                        ok_num = true;
                                    }
                                }
                                if ok_num {
                                    // `v0` was record `N-1`; current record `N` has `v0 + d1 + dd`;
                                    // so the NEXT occurrence we emit at end of record `N+1` is `N+1`!
                                    let d_cur = d1.wrapping_add(dd);
                                    let v_cur_rec = v0.wrapping_add(d_cur);
                                    let d_next = d_cur.wrapping_add(dd);
                                    let v_next = v_cur_rec.wrapping_add(d_next);
                                    let min_w = if w0 == w1 { w0 } else { 0 };
                                    let mut tmp = [0u32; 4];
                                    let n_enc = nm.encode_span(k0, v_next, min_w, &mut tmp);
                                    let need_extra = usize::from(is_num_delim);
                                    if n_enc > 0 && count + n_enc + need_extra <= max_out {
                                        out[count..count + n_enc].copy_from_slice(&tmp[..n_enc]);
                                        count += n_enc;
                                        slots_rec.push(TemplateSlot::Num {
                                            kind: k0,
                                            min_width: min_w,
                                            v_cur: v_next,
                                            d1: d_next,
                                            dd,
                                        });
                                        if is_num_delim {
                                            out[count] = anchor_tok;
                                            count += 1;
                                            slots_rec.push(TemplateSlot::Const(anchor_tok));
                                        }
                                        closed_record = true;
                                    }
                                }
                            }
                        }
                    }
                }

                // Multi-record unrolling! If the full record closed cleanly with ZERO unpredictable slots,
                // repeat `slots_rec` advancing every numeric slot until `count == max_out` (up to 31 tokens)!
                if closed_record && !slots_rec.is_empty() && count < max_out {
                    if let Some(nm) = num_map {
                        'unroll: while count < max_out {
                            for slot in &mut slots_rec {
                                if count >= max_out {
                                    break 'unroll;
                                }
                                match slot {
                                    TemplateSlot::Const(tok) => {
                                        out[count] = *tok;
                                        count += 1;
                                    }
                                    TemplateSlot::Cycle2 { a, b, idx } => {
                                        out[count] = if *idx == 0 { *a } else { *b };
                                        *idx ^= 1;
                                        count += 1;
                                    }
                                    TemplateSlot::Cycle3 { vals, idx } => {
                                        // After emitting `t2` (vals[2]), next cycle emits `t1`, then `t0`, then `t2` (wait: sequence was t2, t1, t0, t2? No: oldest->newest is t3=t0, t2, t1, t0, so next is t2, then t1, then t0!)
                                        let next_i = match *idx { 0 => 1, 1 => 0, _ => 2 };
                                        out[count] = vals[next_i];
                                        *idx = (*idx + 1) % 3;
                                        count += 1;
                                    }
                                    TemplateSlot::Num {
                                        kind,
                                        min_width,
                                        v_cur,
                                        d1,
                                        dd,
                                    } => {
                                        let next_d1 = d1.wrapping_add(*dd);
                                        let v_next = v_cur.wrapping_add(next_d1);
                                        let mut tmp = [0u32; 4];
                                        let n_enc = nm.encode_span(*kind, v_next, *min_width, &mut tmp);
                                        if n_enc == 0 || count + n_enc > max_out {
                                            break 'unroll;
                                        }
                                        out[count..count + n_enc].copy_from_slice(&tmp[..n_enc]);
                                        count += n_enc;
                                        *d1 = next_d1;
                                        *v_cur = v_next;
                                    }
                                }
                            }
                        }
                    }
                }

                let min_const = if is_wildcard {
                    if closed_record || p2_opt.is_some() { 4 } else { 99 }
                } else {
                    2
                };
                if count >= min_draft && const_count >= min_const {
                    return if closed_record { count } else { count.min(31) };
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
    fn exact_suffix_match_and_truncate() {
        let mut idx = LaneSuffixIndex::new();
        idx.extend(&[10, 20, 30, 40, 50, 60, 70, 80, 90, 10, 20, 30]);
        let mut out = [0u32; 15];
        let k = idx.match_drafts(40, 4, 4, 15, &mut out);
        assert_eq!(k, 8);
        assert_eq!(&out[..k], &[50, 60, 70, 80, 90, 10, 20, 30]);
        idx.truncate(9);
        assert_eq!(idx.len(), 9);
        assert_eq!(idx.match_drafts(40, 4, 4, 15, &mut out), 0);
    }

    #[test]
    fn template_quadratic_multirecord_and_tekken_4digit_crossover() {
        // Build full Tekken-like digit vocab: 0..9, 00..99, 000..999
        let mut pieces: Vec<(u32, String)> = vec![
            (1, "{".into()),
            (2, "\"a\"".into()),
            (3, ": ".into()),
            (4, ", ".into()),
            (5, "\"b\"".into()),
            (6, "},".into()),
            (7, "\n".into()),
            (8, "  ".into()),
        ];
        let mut next_id = 100u32;
        for n in 0..=9 {
            pieces.push((next_id, format!("{n}")));
            next_id += 1;
        }
        for n in 0..=99 {
            pieces.push((next_id, format!("{n:02}")));
            next_id += 1;
        }
        for n in 0..=999 {
            pieces.push((next_id, format!("{n:03}")));
            next_id += 1;
        }
        let nm = NumericTokenMap::from_vocab_pieces(pieces.iter().map(|(id, s)| (*id, s.as_str())));
        assert!(nm.has_3digit_padded);

        let enc_num = |v: i64| -> Vec<u32> {
            let mut tmp = [0u32; 4];
            let k = nm.encode_span(0, v, 0, &mut tmp);
            assert!(k > 0);
            tmp[..k].to_vec()
        };
        // Verify Tekken right-to-left 3-digit grouping: 1024 -> "1" + "024"
        let e1024 = enc_num(1024);
        assert_eq!(e1024.len(), 2);
        assert_eq!(nm.get_digits(e1024[0]), Some((0, "1")));
        assert_eq!(nm.get_digits(e1024[1]), Some((0, "024")));

        // Build records n = 28..=34 (crosses 961 -> 1024 -> 1089 -> 1156!)
        let make_rec = |n: i64| -> Vec<u32> {
            let mut r = vec![8, 1, 2, 3];
            r.extend(enc_num(n));
            r.extend([4, 5, 3]);
            r.extend(enc_num(n * n));
            r.extend([6, 7]);
            r
        };

        let mut idx = LaneSuffixIndex::new();
        for n in 28..=31 {
            idx.extend(&make_rec(n));
        }
        // Remove final '\n' (7) and use it as anchor -> should predict records 32, 33, 34 up to 31 exact tokens!
        let anchor = idx.history.pop().unwrap();
        idx.truncate(idx.history.len());
        // Actually rebuild cleanly without final token:
        let mut all = Vec::new();
        for n in 28..=31 {
            all.extend(make_rec(n));
        }
        let mut idx2 = LaneSuffixIndex::new();
        idx2.extend(&all[..all.len() - 1]);
        let mut out = [0u32; 47];
        let k = idx2.match_template_drafts(anchor, Some(&nm), 4, 31, &mut out);
        assert_eq!(k, 31, "expected full 31-token multi-record quadratic prediction across 1024 crossover");

        let mut expected = Vec::new();
        for n in 32..=35 {
            expected.extend(make_rec(n));
        }
        assert_eq!(&out[..31], &expected[..31]);
    }

    #[test]
    fn template_wildcard_anchor_and_prose_no_false_positive() {
        let mut pieces: Vec<(u32, String)> = vec![
            (1, ".".into()),
            (2, " ".into()),
            (3, "item".into()),
            (4, "\n".into()),
        ];
        for n in 1..=20 {
            pieces.push((100 + n, n.to_string()));
        }
        let nm = NumericTokenMap::from_vocab_pieces(pieces.iter().map(|(id, s)| (*id, s.as_str())));

        let mut idx = LaneSuffixIndex::new();
        idx.extend(&[
            101, 1, 2, 3, 4, // 1. item\n
            102, 1, 2, 3, 4, // 2. item\n
            103, 1,          // 3.
        ]);
        let mut out = [0u32; 15];
        let k = idx.match_template_drafts(2, Some(&nm), 1, 15, &mut out);
        assert!(k >= 4);
        assert_eq!(&out[..4], &[3, 4, 104, 1]);

        // Wildcard anchor test: unseen token 999 right after `[1, 2]` (". ")!
        let mut idx_wc = LaneSuffixIndex::new();
        idx_wc.extend(&[
            4, 1, 2, 501, 3, 4, 1, 2,
            502, 3, 4, 1, 2,
            503, 3, 4, 1, 2,
        ]);
        // anchor = 999 (unseen variable!) -> wildcard-anchor predicts `[3, 4, 1, 2]`!
        let kw = idx_wc.match_template_drafts(999, Some(&nm), 4, 15, &mut out);
        assert_eq!(kw, 4);
        assert_eq!(&out[..4], &[3, 4, 1, 2]);

        // Random prose must return 0 (zero false positives)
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
            0
        );
    }

    #[test]
    fn template_full_50_record_simulation_with_shared_colon_space() {
        let mut pieces: Vec<(u32, String)> = vec![
            (1, "[\n".into()),
            (2, "  ".into()),
            (3, "{\"".into()),
            (4, "side".into()),
            (5, "\":".into()),
            (6, " ".into()),
            (7, ",".into()),
            (8, " \"".into()),
            (9, "tiles".into()),
            (10, "},\n".into()),
        ];
        let mut next_id = 100u32;
        for n in 0..=9 { pieces.push((next_id, format!("{n}"))); next_id += 1; }
        for n in 0..=99 { pieces.push((next_id, format!("{n:02}"))); next_id += 1; }
        for n in 0..=999 { pieces.push((next_id, format!("{n:03}"))); next_id += 1; }
        let nm = NumericTokenMap::from_vocab_pieces(pieces.iter().map(|(id, s)| (*id, s.as_str())));

        let enc_num = |v: i64| -> Vec<u32> {
            let mut tmp = [0u32; 4];
            let k = nm.encode_span(0, v, 0, &mut tmp);
            tmp[..k].to_vec()
        };
        let mut seq = vec![1u32];
        for n in 4i64..=53 {
            seq.extend([2, 3, 4, 5, 6]);
            seq.extend(enc_num(n));
            seq.extend([7, 8, 9, 5, 6]);
            seq.extend(enc_num(n * n));
            seq.push(10);
        }

        let mut idx = LaneSuffixIndex::new();
        let mut pos = 0usize;
        let mut steps = 0usize;
        let mut tmpl_steps = 0usize;
        let mut tmpl_drafted = 0usize;
        let mut tmpl_accepted = 0usize;
        let mut out = [0u32; 47];

        while pos + 1 < seq.len() {
            let anchor = seq[pos];
            let k = idx.match_template_drafts(anchor, Some(&nm), 4, 47, &mut out);
            idx.push(anchor);
            pos += 1;
            steps += 1;
            if k >= 4 {
                tmpl_steps += 1;
                tmpl_drafted += k;
                let mut acc = 0usize;
                while acc < k && pos < seq.len() && out[acc] == seq[pos] {
                    idx.push(seq[pos]);
                    pos += 1;
                    acc += 1;
                }
                tmpl_accepted += acc;
            }
        }
        let avg_tok_per_step = (seq.len() as f64) / (steps as f64);
        eprintln!(
            "[sim-50] total_toks={} steps={} tmpl_steps={} drafted={} accepted={} avg_tok_per_step={:.2}",
            seq.len(), steps, tmpl_steps, tmpl_drafted, tmpl_accepted, avg_tok_per_step
        );
        assert!(avg_tok_per_step >= 10.0, "expected >= 10 tok/step, got {avg_tok_per_step:.2}");
        assert!(tmpl_accepted * 100 >= tmpl_drafted * 85, "low accept {tmpl_accepted}/{tmpl_drafted}");
    }
}
