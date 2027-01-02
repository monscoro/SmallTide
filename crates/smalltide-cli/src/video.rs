//! Minimal video input support for Qwen4-35B-A3B (`Qwen2VLImageProcessorFast` temporal pairs).
//!
//! Uses `ffprobe` and `ffmpeg` subprocesses to decode raw `rgb24` frames over stdout with RAII
//! temp-file cleanup (zero new Rust dependencies, zero idle VRAM).

use std::io::ErrorKind;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::image::{prepare_qwen4_pair_rgb, Prepared};

const MAX_VIDEO_BYTES: usize = 256 * 1024 * 1024;
const MAX_FRAME_PIXELS: usize = 64_000_000;
const MAX_RAW_FRAMES_BYTES: usize = 1024 * 1024 * 1024;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(1);

/// A pair of adjacent video frames encoded into a single Qwen4 `T=2` vision patch tensor.
#[derive(Clone, Debug)]
pub struct PreparedVideoPair {
    pub timestamp_sec: f32,
    pub prepared: Prepared,
}

struct TempVideoFile {
    path: PathBuf,
}

impl TempVideoFile {
    fn create(bytes: &[u8]) -> Result<Self, String> {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("smalltide_vid_{pid}_{seq}.bin"));
        std::fs::write(&path, bytes)
            .map_err(|e| format!("failed to write temporary video file: {e}"))?;
        Ok(Self { path })
    }
}

impl Drop for TempVideoFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn format_spawn_err(tool: &str, err: std::io::Error) -> String {
    if err.kind() == ErrorKind::NotFound {
        format!("{tool} not found in PATH; install ffmpeg to enable video data URLs")
    } else {
        format!("failed to run {tool}: {err}")
    }
}

fn parse_ffprobe_dims(stdout: &[u8]) -> Result<(usize, usize), String> {
    let text = String::from_utf8_lossy(stdout);
    let line = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .ok_or_else(|| "ffprobe returned no video stream dimensions".to_string())?;
    let (ws, hs) = line
        .split_once('x')
        .ok_or_else(|| format!("unexpected ffprobe dimensions format: {line:?}"))?;
    let w: usize = ws
        .trim()
        .parse()
        .map_err(|_| format!("invalid ffprobe video width: {ws:?}"))?;
    let h: usize = hs
        .trim()
        .parse()
        .map_err(|_| format!("invalid ffprobe video height: {hs:?}"))?;
    if w == 0 || h == 0 {
        return Err("video stream has zero width or height".into());
    }
    if w.saturating_mul(h) > MAX_FRAME_PIXELS {
        return Err(format!("video frame {w}x{h} exceeds pixel limit"));
    }
    Ok((w, h))
}

/// Decodes up to `max_frames` RGB24 frames sampled at `fps` from encoded video bytes via
/// `ffprobe` + `ffmpeg`. Returns `(width, height, Vec<(timestamp_sec, rgb24_bytes)>)`.
pub fn decode_video_frames(
    bytes: &[u8],
    fps: f32,
    max_frames: usize,
) -> Result<(usize, usize, Vec<(f32, Vec<u8>)>), String> {
    if bytes.is_empty() {
        return Err("an empty video (no bytes)".into());
    }
    if bytes.len() > MAX_VIDEO_BYTES {
        return Err(format!(
            "video payload {} bytes exceeds limit ({MAX_VIDEO_BYTES} bytes)",
            bytes.len()
        ));
    }
    let fps = if fps.is_finite() {
        fps.clamp(0.1, 30.0)
    } else {
        2.0
    };
    let max_frames = max_frames.clamp(1, 256);

    let tmp = TempVideoFile::create(bytes)?;
    let probe_out = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height",
            "-of",
            "csv=p=0:s=x",
        ])
        .arg(&tmp.path)
        .output()
        .map_err(|e| format_spawn_err("ffprobe", e))?;
    if !probe_out.status.success() {
        let stderr = String::from_utf8_lossy(&probe_out.stderr);
        return Err(format!("ffprobe failed: {}", stderr.trim()));
    }
    let (w, h) = parse_ffprobe_dims(&probe_out.stdout)?;
    let frame_bytes = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(3))
        .ok_or_else(|| "video frame byte size overflow".to_string())?;
    let max_total = frame_bytes.saturating_mul(max_frames);
    if max_total > MAX_RAW_FRAMES_BYTES {
        return Err(format!(
            "decoded video buffer ({w}x{h} x {max_frames} frames = {} MiB) exceeds {} MiB limit",
            max_total / (1024 * 1024),
            MAX_RAW_FRAMES_BYTES / (1024 * 1024),
        ));
    }

    let fps_arg = format!("fps={fps:.4}");
    let max_frames_arg = max_frames.to_string();
    let ff_out = Command::new("ffmpeg")
        .args(["-nostdin", "-v", "error", "-i"])
        .arg(&tmp.path)
        .args([
            "-vf",
            &fps_arg,
            "-frames:v",
            &max_frames_arg,
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ])
        .output()
        .map_err(|e| format_spawn_err("ffmpeg", e))?;
    if !ff_out.status.success() {
        let stderr = String::from_utf8_lossy(&ff_out.stderr);
        return Err(format!("ffmpeg failed: {}", stderr.trim()));
    }
    if ff_out.stdout.len() < frame_bytes {
        return Err("ffmpeg produced no video frames".into());
    }
    let count = (ff_out.stdout.len() / frame_bytes).min(max_frames);
    let mut frames = Vec::with_capacity(count);
    for i in 0..count {
        let off = i * frame_bytes;
        let ts = (i as f32) / fps;
        frames.push((ts, ff_out.stdout[off..off + frame_bytes].to_vec()));
    }
    Ok((w, h, frames))
}

/// Pairs decoded RGB24 frames `(t0, rgb0)` + `(t1, rgb1)` into Qwen4 `T=2` temporal patch tensors:
/// - Duplicates the last frame if `frames.len()` is odd.
/// - Clamps per-pair `max_tokens` so the total token count fits `max_total_tokens` (when `> 0`).
/// - Sets each pair's timestamp to `(t0 + t1) * 0.5`.
pub fn prepare_qwen4_video_from_frames(
    width: usize,
    height: usize,
    frames: &[(f32, Vec<u8>)],
    max_tokens_per_frame: usize,
    max_total_tokens: usize,
) -> Result<Vec<PreparedVideoPair>, String> {
    if frames.is_empty() {
        return Err("video contains no frames".into());
    }
    let n_pairs = frames.len().div_ceil(2);
    let pair_max_tokens = if max_total_tokens > 0 {
        let budget_each = (max_total_tokens / n_pairs).max(1);
        if max_tokens_per_frame > 0 {
            max_tokens_per_frame.min(budget_each)
        } else {
            budget_each
        }
    } else {
        max_tokens_per_frame
    };

    let mut out = Vec::with_capacity(n_pairs);
    for chunk in frames.chunks(2) {
        let (t0, ref rgb0) = chunk[0];
        let (t1, ref rgb1) = if chunk.len() == 2 {
            (chunk[1].0, &chunk[1].1)
        } else {
            (chunk[0].0, &chunk[0].1)
        };
        let prepared = prepare_qwen4_pair_rgb(width, height, rgb0, rgb1, pair_max_tokens)?;
        out.push(PreparedVideoPair {
            timestamp_sec: (t0 + t1) * 0.5,
            prepared,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_frame(w: usize, h: usize, val: u8) -> Vec<u8> {
        vec![val; w * h * 3]
    }

    #[test]
    fn pairs_odd_frame_count_by_duplicating_last() {
        let (w, h) = (64, 64);
        let frames = vec![
            (0.0, solid_frame(w, h, 10)),
            (0.5, solid_frame(w, h, 200)),
            (1.0, solid_frame(w, h, 128)),
        ];
        let pairs = prepare_qwen4_video_from_frames(w, h, &frames, 512, 4096).unwrap();
        assert_eq!(pairs.len(), 2);
        assert!((pairs[0].timestamp_sec - 0.25).abs() < 1e-6);
        assert!((pairs[1].timestamp_sec - 1.0).abs() < 1e-6);

        // Pair 0 has distinct T=0 vs T=1 values; pair 1 duplicates frame 2 across T=0 and T=1.
        let plane = 16 * 16;
        assert_ne!(pairs[0].prepared.patches[0], pairs[0].prepared.patches[plane]);
        assert_eq!(pairs[1].prepared.patches[0], pairs[1].prepared.patches[plane]);
    }

    #[test]
    fn clamps_per_pair_budget_to_fit_total_tokens() {
        let (w, h) = (512, 512); // natural grid = 16x16 = 256 tokens per pair
        let frames = vec![
            (0.0, solid_frame(w, h, 0)),
            (0.5, solid_frame(w, h, 64)),
            (1.0, solid_frame(w, h, 128)),
            (1.5, solid_frame(w, h, 192)),
            (2.0, solid_frame(w, h, 255)),
        ];
        // 3 pairs with max_total_tokens = 192 -> <= 64 tokens per pair
        let pairs = prepare_qwen4_video_from_frames(w, h, &frames, 512, 192).unwrap();
        assert_eq!(pairs.len(), 3);
        let total: usize = pairs.iter().map(|p| p.prepared.tokens()).sum();
        assert!(total <= 192, "expected total <= 192, got {total}");
        for p in &pairs {
            assert!(p.prepared.tokens() <= 64);
        }
        assert!((pairs[0].timestamp_sec - 0.25).abs() < 1e-6);
        assert!((pairs[1].timestamp_sec - 1.25).abs() < 1e-6);
        assert!((pairs[2].timestamp_sec - 2.0).abs() < 1e-6);
    }

    #[test]
    fn rejects_empty_frames() {
        assert!(prepare_qwen4_video_from_frames(64, 64, &[], 512, 4096).is_err());
    }
}
