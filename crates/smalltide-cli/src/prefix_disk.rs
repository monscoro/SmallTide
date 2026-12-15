//! Optional SSD-backed prefix snapshot store (off by default to avoid SSD wear).
//!
//! Opt in by setting `SMALLTIDE_PREFIX_DISK_DIR=<dir>`. Snapshots are stored as content-addressed
//! `.stsnap` files keyed by `(engine_layout_tag, fnv1a_tokens, pos)`:
//! - **Write-once deduplication:** if a prefix is already on disk, it is never rewritten.
//! - **Minimum token floor (`SMALLTIDE_PREFIX_DISK_MIN_TOKENS`, default `2048`):** short prompts
//!   stay purely in RAM so normal chat turns don't wear the SSD.
//! - **Wear policy (`SMALLTIDE_PREFIX_DISK_MODE`):**
//!   - `evict` (default): persists shared system prefixes once and spills evicted RAM snapshots.
//!   - `shared`: persists only `SnapKind::Shared` (system / tool prompt) prefixes once.
//!   - `all`: persists every snapshot >= `min_tokens` asynchronously.
//! - **LRU disk budget (`SMALLTIDE_PREFIX_DISK_GB`, default `16` GiB):** oldest files are unlinked
//!   automatically when total cached size exceeds the cap.

use crate::prefix_cache::SnapKind;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::{SystemTime, UNIX_EPOCH};

const MAGIC: &[u8; 8] = b"STSNAP01";
const HEADER_LEN: usize = 56;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiskCacheMode {
    /// Persist only `SnapKind::Shared` prefixes (lowest SSD wear; survives restarts).
    Shared,
    /// Persist `SnapKind::Shared` prefixes once + spill evicted RAM snapshots (default).
    Evict,
    /// Persist every snapshot >= `min_tokens` once by content hash.
    All,
}

impl DiskCacheMode {
    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "shared" => Self::Shared,
            "all" => Self::All,
            _ => Self::Evict,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Shared => "shared",
            Self::Evict => "evict",
            Self::All => "all",
        }
    }
}

#[derive(Debug, Clone)]
pub struct DiskEntry {
    pub path: PathBuf,
    pub tokens: Vec<u32>,
    pub hash: u64,
    pub kind: SnapKind,
    pub drafter_valid: bool,
    pub payload_bytes: usize,
    pub file_bytes: u64,
    pub last_used: u64,
}

#[derive(Debug, Default, Clone)]
pub struct DiskCacheStats {
    pub hits: u64,
    pub writes_queued: u64,
    pub writes_skipped_dup: u64,
    pub writes_dropped_busy: u64,
    pub evictions: u64,
    pub load_errors: u64,
}

struct WriteJob {
    path: PathBuf,
    layout_tag: u64,
    hash: u64,
    kind: SnapKind,
    drafter_valid: bool,
    tokens: Vec<u32>,
    payload: Vec<u8>,
    saved_secs: u64,
}

pub struct DiskPrefixStore {
    dir: PathBuf,
    layout_tag: u64,
    max_bytes: u64,
    min_tokens: usize,
    mode: DiskCacheMode,
    entries: Vec<DiskEntry>,
    total_bytes: u64,
    tick: u64,
    writer_tx: mpsc::SyncSender<WriteJob>,
    bytes_written: Arc<AtomicU64>,
    pub stats: DiskCacheStats,
}

pub fn hash_tokens(tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        h ^= t as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn encode_flags(drafter_valid: bool, kind: SnapKind) -> u32 {
    let k: u32 = match kind {
        SnapKind::Turn => 0,
        SnapKind::Anchor => 1,
        SnapKind::Shared => 2,
    };
    (drafter_valid as u32) | (k << 1)
}

fn decode_flags(flags: u32) -> (bool, SnapKind) {
    let drafter_valid = (flags & 1) != 0;
    let kind = match (flags >> 1) & 3 {
        1 => SnapKind::Anchor,
        2 => SnapKind::Shared,
        _ => SnapKind::Turn,
    };
    (drafter_valid, kind)
}

fn write_snapshot_file(job: &WriteJob) -> std::io::Result<u64> {
    let tmp = job.path.with_extension("stsnap.tmp");
    let mut f = File::create(&tmp)?;
    let mut hdr = [0u8; HEADER_LEN];
    hdr[0..8].copy_from_slice(MAGIC);
    hdr[8..16].copy_from_slice(&job.layout_tag.to_le_bytes());
    hdr[16..24].copy_from_slice(&job.hash.to_le_bytes());
    hdr[24..32].copy_from_slice(&(job.tokens.len() as u64).to_le_bytes());
    hdr[32..36].copy_from_slice(&encode_flags(job.drafter_valid, job.kind).to_le_bytes());
    hdr[36..40].copy_from_slice(&0u32.to_le_bytes());
    hdr[40..48].copy_from_slice(&(job.payload.len() as u64).to_le_bytes());
    hdr[48..56].copy_from_slice(&job.saved_secs.to_le_bytes());
    f.write_all(&hdr)?;
    let mut tok_bytes = Vec::with_capacity(job.tokens.len() * 4);
    for &t in &job.tokens {
        tok_bytes.extend_from_slice(&t.to_le_bytes());
    }
    f.write_all(&tok_bytes)?;
    f.write_all(&job.payload)?;
    f.flush()?;
    drop(f);
    // On Windows, rename fails if target already exists; remove first if racing.
    if job.path.exists() {
        let _ = fs::remove_file(&job.path);
    }
    fs::rename(&tmp, &job.path)?;
    Ok((HEADER_LEN + tok_bytes.len() + job.payload.len()) as u64)
}

fn read_header(path: &Path, expected_layout: u64) -> Option<DiskEntry> {
    let meta = fs::metadata(path).ok()?;
    let file_bytes = meta.len();
    if file_bytes < HEADER_LEN as u64 {
        return None;
    }
    let mut f = File::open(path).ok()?;
    let mut hdr = [0u8; HEADER_LEN];
    f.read_exact(&mut hdr).ok()?;
    if &hdr[0..8] != MAGIC {
        return None;
    }
    let layout_tag = u64::from_le_bytes(hdr[8..16].try_into().ok()?);
    if layout_tag != expected_layout {
        return None;
    }
    let hash = u64::from_le_bytes(hdr[16..24].try_into().ok()?);
    let pos = u64::from_le_bytes(hdr[24..32].try_into().ok()?) as usize;
    let flags = u32::from_le_bytes(hdr[32..36].try_into().ok()?);
    let payload_bytes = u64::from_le_bytes(hdr[40..48].try_into().ok()?) as usize;
    let saved_secs = u64::from_le_bytes(hdr[48..56].try_into().ok()?);
    let expected_len = (HEADER_LEN as u64)
        .checked_add((pos as u64).checked_mul(4)?)?
        .checked_add(payload_bytes as u64)?;
    if file_bytes != expected_len || pos == 0 {
        return None;
    }
    let mut tok_buf = vec![0u8; pos * 4];
    f.read_exact(&mut tok_buf).ok()?;
    let tokens: Vec<u32> = tok_buf
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if hash_tokens(&tokens) != hash {
        return None;
    }
    let (drafter_valid, kind) = decode_flags(flags);
    Some(DiskEntry {
        path: path.to_path_buf(),
        tokens,
        hash,
        kind,
        drafter_valid,
        payload_bytes,
        file_bytes,
        last_used: saved_secs,
    })
}

impl DiskPrefixStore {
    /// Opens (creating if needed) an optional disk prefix cache directory and indexes any
    /// compatible `.stsnap` files without loading their payloads into RAM.
    pub fn open(
        dir: PathBuf,
        layout_tag: u64,
        max_bytes: u64,
        min_tokens: usize,
        mode: DiskCacheMode,
    ) -> std::io::Result<Self> {
        fs::create_dir_all(&dir)?;
        let mut entries = Vec::new();
        let mut total_bytes = 0u64;
        if let Ok(rd) = fs::read_dir(&dir) {
            for ent in rd.flatten() {
                let path = ent.path();
                let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if name.ends_with(".stsnap.tmp") {
                    let _ = fs::remove_file(&path);
                    continue;
                }
                if !name.ends_with(".stsnap") {
                    continue;
                }
                if let Some(de) = read_header(&path, layout_tag) {
                    total_bytes = total_bytes.saturating_add(de.file_bytes);
                    entries.push(de);
                }
            }
        }
        // Preserve chronological LRU order from saved timestamps.
        entries.sort_by_key(|e| e.last_used);
        let tick = entries.iter().map(|e| e.last_used).max().unwrap_or(0);

        let bytes_written = Arc::new(AtomicU64::new(0));
        let bw_bg = bytes_written.clone();
        // Bounded channel (capacity 2) prevents unbounded host RAM spikes if NVMe lags.
        let (writer_tx, writer_rx) = mpsc::sync_channel::<WriteJob>(2);
        std::thread::Builder::new()
            .name("prefix-disk-writer".into())
            .spawn(move || {
                while let Ok(job) = writer_rx.recv() {
                    match write_snapshot_file(&job) {
                        Ok(n) => {
                            bw_bg.fetch_add(n, Ordering::Relaxed);
                        }
                        Err(e) => {
                            eprintln!("[prefix-disk] write {} failed: {e}", job.path.display());
                        }
                    }
                }
            })?;

        let mut store = Self {
            dir,
            layout_tag,
            max_bytes: max_bytes.max(1 << 20),
            min_tokens,
            mode,
            entries,
            total_bytes,
            tick,
            writer_tx,
            bytes_written,
            stats: DiskCacheStats::default(),
        };
        store.enforce_budget(0);
        Ok(store)
    }

    pub fn mode(&self) -> DiskCacheMode {
        self.mode
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn count(&self) -> usize {
        self.entries.len()
    }

    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    pub fn bytes_written_session(&self) -> u64 {
        self.bytes_written.load(Ordering::Relaxed)
    }

    /// Removes all cached disk snapshots (e.g. after a live weight overlay reload so stale KV from
    /// previous weights is never restored).
    pub fn clear(&mut self) {
        for e in self.entries.drain(..) {
            let _ = fs::remove_file(&e.path);
        }
        self.total_bytes = 0;
    }

    /// True if a snapshot taken with `kind` at `pos` tokens should be persisted immediately on
    /// capture (according to `self.mode` and `self.min_tokens`).
    pub fn should_save_on_capture(&self, kind: SnapKind, pos: usize) -> bool {
        if pos < self.min_tokens {
            return false;
        }
        match self.mode {
            DiskCacheMode::Shared | DiskCacheMode::Evict => kind == SnapKind::Shared,
            DiskCacheMode::All => true,
        }
    }

    /// True if an evicted RAM snapshot should spill to disk.
    pub fn should_save_on_evict(&self, pos: usize) -> bool {
        pos >= self.min_tokens && matches!(self.mode, DiskCacheMode::Evict | DiskCacheMode::All)
    }

    /// True if this exact prefix is already indexed on disk.
    pub fn has_prefix(&self, tokens: &[u32]) -> bool {
        let h = hash_tokens(tokens);
        self.entries.iter().any(|e| e.hash == h && e.tokens == tokens)
    }

    fn path_for(&self, hash: u64, pos: usize) -> PathBuf {
        self.dir.join(format!("{:016x}_{:016x}_{pos}.stsnap", self.layout_tag, hash))
    }

    /// Queues an asynchronous write-once save to disk. No-op if already saved or below floor.
    pub fn queue_save(
        &mut self,
        tokens: Vec<u32>,
        kind: SnapKind,
        drafter_valid: bool,
        payload: Vec<u8>,
    ) -> bool {
        if tokens.len() < self.min_tokens || payload.is_empty() {
            return false;
        }
        let h = hash_tokens(&tokens);
        if let Some(existing) = self.entries.iter_mut().find(|e| e.hash == h && e.tokens == tokens) {
            self.tick = self.tick.saturating_add(1).max(unix_secs());
            existing.last_used = self.tick;
            self.stats.writes_skipped_dup += 1;
            return false;
        }
        let file_bytes = (HEADER_LEN + tokens.len() * 4 + payload.len()) as u64;
        if file_bytes > self.max_bytes {
            return false;
        }
        self.enforce_budget(file_bytes);
        let path = self.path_for(h, tokens.len());
        self.tick = self.tick.saturating_add(1).max(unix_secs());
        let saved_secs = self.tick;
        let payload_bytes = payload.len();
        let job = WriteJob {
            path: path.clone(),
            layout_tag: self.layout_tag,
            hash: h,
            kind,
            drafter_valid,
            tokens: tokens.clone(),
            payload,
            saved_secs,
        };
        match self.writer_tx.try_send(job) {
            Ok(()) => {
                self.total_bytes = self.total_bytes.saturating_add(file_bytes);
                self.entries.push(DiskEntry {
                    path,
                    tokens,
                    hash: h,
                    kind,
                    drafter_valid,
                    payload_bytes,
                    file_bytes,
                    last_used: saved_secs,
                });
                self.stats.writes_queued += 1;
                true
            }
            Err(_) => {
                self.stats.writes_dropped_busy += 1;
                false
            }
        }
    }

    /// Finds the longest disk snapshot whose prefix strictly starts `prompt` and reuses strictly
    /// more than `min_reuse` tokens. Returns the entry index in `self.entries`.
    pub fn find_best_match(&self, prompt: &[u32], min_reuse: usize, require_drafter: bool) -> Option<usize> {
        let limit = prompt.len().checked_sub(1)?;
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.tokens.len() > min_reuse
                    && e.tokens.len() <= limit
                    && (!require_drafter || e.drafter_valid)
                    && prompt.starts_with(&e.tokens)
            })
            .max_by_key(|(_, e)| e.tokens.len())
            .map(|(i, _)| i)
    }

    /// Reads the raw snapshot payload of entry `idx` from disk and marks it recently used.
    /// Returns `(tokens, kind, drafter_valid, payload_bytes)`.
    pub fn load_entry(&mut self, idx: usize) -> std::io::Result<(Vec<u32>, SnapKind, bool, Vec<u8>)> {
        let (path, pos, payload_bytes, tokens, kind, drafter_valid) = {
            let e = &self.entries[idx];
            (e.path.clone(), e.tokens.len(), e.payload_bytes, e.tokens.clone(), e.kind, e.drafter_valid)
        };
        let mut f = File::open(&path)?;
        let data_off = (HEADER_LEN + pos * 4) as u64;
        f.seek(SeekFrom::Start(data_off))?;
        let mut payload = vec![0u8; payload_bytes];
        if let Err(err) = f.read_exact(&mut payload) {
            self.stats.load_errors += 1;
            return Err(err);
        }
        self.tick = self.tick.saturating_add(1).max(unix_secs());
        self.entries[idx].last_used = self.tick;
        self.stats.hits += 1;
        Ok((tokens, kind, drafter_valid, payload))
    }

    fn enforce_budget(&mut self, incoming: u64) {
        while !self.entries.is_empty() && self.total_bytes.saturating_add(incoming) > self.max_bytes {
            // Evict non-Shared entries before Shared system prefixes; LRU within class.
            let victim = (0..self.entries.len())
                .min_by_key(|&i| (self.entries[i].kind == SnapKind::Shared, self.entries[i].last_used))
                .unwrap();
            let e = self.entries.remove(victim);
            self.total_bytes = self.total_bytes.saturating_sub(e.file_bytes);
            let _ = fs::remove_file(&e.path);
            self.stats.evictions += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "smalltide_disk_prefix_{tag}_{}_{}",
            std::process::id(),
            unix_secs()
        ));
        let _ = fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn write_once_reload_and_lru_budget() {
        let dir = temp_dir("basic");
        let layout = 0x1234_5678_9abc_def0u64;
        let payload_a = vec![0xAAu8; 4096];
        let payload_b = vec![0xBBu8; 4096];
        let toks_a: Vec<u32> = (10..30).collect();
        let toks_b: Vec<u32> = (10..50).collect();

        {
            let mut store = DiskPrefixStore::open(dir.clone(), layout, 16 << 20, 16, DiskCacheMode::Evict).unwrap();
            assert!(store.should_save_on_capture(SnapKind::Shared, 20));
            assert!(!store.should_save_on_capture(SnapKind::Turn, 20));
            assert!(store.should_save_on_evict(20));
            assert!(!store.should_save_on_evict(8));

            assert!(store.queue_save(toks_a.clone(), SnapKind::Shared, true, payload_a.clone()));
            // Duplicate prefix must NOT be rewritten (write-once SSD wear protection).
            assert!(!store.queue_save(toks_a.clone(), SnapKind::Shared, true, payload_a.clone()));
            assert_eq!(store.stats.writes_skipped_dup, 1);

            assert!(store.queue_save(toks_b.clone(), SnapKind::Turn, false, payload_b.clone()));
            // Wait briefly for background writer thread by dropping sender? Wait: drop store to flush.
        }
        // Give writer thread a tiny moment to close files after channel disconnect.
        for _ in 0..50 {
            if fs::read_dir(&dir).unwrap().count() >= 2 {
                let any_tmp = fs::read_dir(&dir)
                    .unwrap()
                    .flatten()
                    .any(|e| e.file_name().to_string_lossy().ends_with(".tmp"));
                if !any_tmp {
                    break;
                }
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }

        // Reopen with same layout tag: both snapshots are indexed and readable.
        let mut reopened = DiskPrefixStore::open(dir.clone(), layout, 16 << 20, 16, DiskCacheMode::Evict).unwrap();
        assert_eq!(reopened.count(), 2);
        let mut prompt = toks_b.clone();
        prompt.push(999);
        let idx = reopened.find_best_match(&prompt, 0, false).expect("match longer prefix");
        let (t, kind, dv, bytes) = reopened.load_entry(idx).unwrap();
        assert_eq!(t, toks_b);
        assert_eq!(kind, SnapKind::Turn);
        assert!(!dv);
        assert_eq!(bytes, payload_b);
        // Requiring drafter skips toks_b (drafter_valid=false) and matches toks_a.
        let idx_d = reopened.find_best_match(&prompt, 0, true).expect("match drafter prefix");
        let (td, _, dvd, bytes_a) = reopened.load_entry(idx_d).unwrap();
        assert_eq!(td, toks_a);
        assert!(dvd);
        assert_eq!(bytes_a, payload_a);

        // Incompatible layout tag ignores existing files cleanly.
        let other = DiskPrefixStore::open(dir.clone(), layout ^ 1, 16 << 20, 16, DiskCacheMode::Evict).unwrap();
        assert_eq!(other.count(), 0);

        let _ = fs::remove_dir_all(&dir);
    }
}
