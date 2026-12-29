//! Configuration and 72-sublayer -> 40-decoder-block parser for Mistral 5 (`NemoChonk-Nano-95B-A7B-Preview`
//! and compatible Mistral Large 5 checkpoints).

use serde::Deserialize;
use smalltide_core::{Result, SmallTideError};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoChonkMixerKind {
    /// `'M'`: Gated DeltaProduct linear attention (`24H, P=3, Dk=128, Dv=64` on Nano).
    Gdp,
    /// `'*'`: NoPE Sparse MQA (`16Q / 1KV, D=256`) + DSA Lightning Indexer (`4H, D=128, topk=2048`).
    DsaMqa,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoChonkDsaSharing {
    Off,
    /// Owns independent `attention.indexer.*` weights and writes top-k indices.
    Full,
    /// Shares top-k indices computed by the preceding `Full` DSA block (`attention.indexer.*` absent).
    Shared,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoChonkFfnKind {
    /// Mixer-only block (`M` immediately followed by `*` or `M`).
    None,
    /// `'-'`: Dense `ClampedReLU²` FFN (`layers.{ffn_sub}.ffn.ffn.{w1,w2}`).
    Dense { ffn_sublayer: usize },
    /// `'E'`: Latent Shortcut MoE + Shared Expert stored under `layers.{mixer_sub}.*`!
    ShortcutMoe { moe_layer_idx: usize },
}

#[derive(Debug, Clone)]
pub struct NemoChonkBlockSpec {
    pub block_idx: usize,
    pub mixer_sublayer: usize,
    pub mixer: NemoChonkMixerKind,
    /// Sequential index among GDP blocks (`0..num_gdp_blocks`) or DSA blocks (`0..num_dsa_blocks`).
    pub mixer_type_idx: usize,
    pub dsa_sharing: NemoChonkDsaSharing,
    pub ffn: NemoChonkFfnKind,
}

#[derive(Debug, Clone, Deserialize)]
struct RawDsaConfig {
    #[serde(default = "default_dsa_topk")]
    topk: usize,
    #[serde(default = "default_dsa_heads")]
    n_heads: usize,
    #[serde(default = "default_dsa_head_dim")]
    head_dim: usize,
    #[serde(default = "default_dsa_eps")]
    norm_eps: f32,
    #[serde(default)]
    sharing: Option<String>,
}
fn default_dsa_topk() -> usize { 2048 }
fn default_dsa_heads() -> usize { 4 }
fn default_dsa_head_dim() -> usize { 128 }
fn default_dsa_eps() -> f32 { 1e-6 }

#[derive(Debug, Clone, Deserialize)]
struct RawMoeConfig {
    #[serde(default = "default_num_experts")]
    num_experts: usize,
    #[serde(default = "default_top_k")]
    num_experts_per_tok: usize,
    #[serde(default = "default_routed_scale")]
    routed_scale: f32,
    #[serde(default = "default_expert_inter")]
    expert_hidden_dim: usize,
    #[serde(default = "default_expert_latent")]
    expert_latent_dim: usize,
    #[serde(default = "default_true")]
    shortcut_moe_pos1: bool,
    #[serde(default = "default_bias_space")]
    router_bias_space: String,
}
fn default_num_experts() -> usize { 512 }
fn default_top_k() -> usize { 10 }
fn default_routed_scale() -> f32 { 3.16 }
fn default_expert_inter() -> usize { 4096 }
fn default_expert_latent() -> usize { 768 }
fn default_true() -> bool { true }
fn default_bias_space() -> String { "score".to_string() }

#[derive(Debug, Clone, Deserialize)]
struct RawGdpDecay {
    #[serde(default)]
    lower_bound: Option<f32>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawGdpConfig {
    #[serde(default = "default_gdp_heads")]
    n_qk_heads: usize,
    #[serde(default = "default_gdp_heads")]
    n_v_heads: usize,
    #[serde(default = "default_gdp_qk_dim")]
    qk_head_dim: usize,
    #[serde(default = "default_gdp_v_dim")]
    v_head_dim: usize,
    #[serde(default = "default_conv_w")]
    conv_kernel_size: usize,
    #[serde(default = "default_householder")]
    num_householder: usize,
    #[serde(default)]
    decay: Option<RawGdpDecay>,
}
fn default_gdp_heads() -> usize { 24 }
fn default_gdp_qk_dim() -> usize { 128 }
fn default_gdp_v_dim() -> usize { 64 }
fn default_conv_w() -> usize { 4 }
fn default_householder() -> usize { 3 }

#[derive(Debug, Clone, Deserialize)]
struct RawRetention {
    #[serde(default = "default_max_forget")]
    max_forget: f32,
}
fn default_max_forget() -> f32 { 0.1 }

#[derive(Debug, Clone, Deserialize)]
struct RawWideResidual {
    #[serde(default = "default_num_residuals")]
    num_residuals: usize,
    #[serde(default)]
    retention: Option<RawRetention>,
}
fn default_num_residuals() -> usize { 3 }

#[derive(Debug, Clone, Deserialize)]
struct RawResidual {
    #[serde(default)]
    wide_residual: Option<RawWideResidual>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawMtpConfig {
    #[serde(default)]
    n_layers: usize,
    #[serde(default)]
    depth: usize,
    #[serde(default = "default_true")]
    is_moe: bool,
    #[serde(default = "default_true")]
    shortcut_moe: bool,
    #[serde(default)]
    dsa: Option<RawDsaConfig>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawParamsJson {
    dim: usize,
    n_layers: usize,
    head_dim: usize,
    hidden_dim: usize,
    n_heads: usize,
    n_kv_heads: usize,
    #[serde(default = "default_norm_eps")]
    norm_eps: f32,
    vocab_size: usize,
    #[serde(default = "default_max_pos")]
    max_position_embeddings: usize,
    hybrid_layer_pattern: String,
    #[serde(default = "default_clamp_scale")]
    squared_relu_tanh_clamp_scale: f32,
    dsa: RawDsaConfig,
    moe: RawMoeConfig,
    gdp: RawGdpConfig,
    #[serde(default)]
    residual: Option<RawResidual>,
    #[serde(default)]
    mtp: Option<RawMtpConfig>,
}
fn default_norm_eps() -> f32 { 1e-5 }
fn default_max_pos() -> usize { 1_048_576 }
fn default_clamp_scale() -> f32 { 16.0 }

#[derive(Debug, Clone)]
pub struct NemoChonkConfig {
    pub hidden_size: usize,
    pub dense_inter_size: usize,
    pub vocab_size: usize,
    pub max_position_embeddings: usize,
    pub norm_eps: f32,
    pub clamp_scale: f32,
    pub num_sublayers: usize,
    pub hybrid_layer_pattern: String,

    // Attention / DSA
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub dsa_topk: usize,
    pub dsa_n_heads: usize,
    pub dsa_head_dim: usize,
    pub dsa_norm_eps: f32,

    // GDP
    pub gdp_heads: usize,
    pub gdp_qk_dim: usize,
    pub gdp_v_dim: usize,
    pub gdp_conv_kernel: usize,
    pub gdp_householder: usize,
    pub gdp_decay_lower_bound: Option<f32>,

    // Wide Residual
    pub num_residuals: usize,
    pub retention_max_forget: f32,

    // Latent Shortcut MoE
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub routed_scale: f32,
    pub moe_intermediate_size: usize,
    pub moe_latent_dim: usize,
    pub shortcut_moe_pos1: bool,
    pub bias_in_logit_space: bool,

    // MTP
    pub has_mtp: bool,
    pub mtp_depth: usize,
    pub mtp_dsa_topk: usize,
    pub mtp_dsa_norm_eps: f32,

    // Resolved 40 fused decoder blocks
    pub blocks: Vec<NemoChonkBlockSpec>,
    pub num_gdp_blocks: usize,
    pub num_dsa_blocks: usize,
    pub num_trunk_moe_blocks: usize,
}

impl NemoChonkConfig {
    /// Built-in exact architecture config for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`)
    /// used by zero-file synthetic benchmarking on low-DRAM machines.
    pub fn nemochonk_nano_default() -> Self {
        const NANO_PARAMS_JSON: &str = r#"{
            "dim": 3072,
            "n_layers": 72,
            "head_dim": 256,
            "hidden_dim": 12288,
            "n_heads": 16,
            "n_kv_heads": 1,
            "norm_eps": 1e-05,
            "vocab_size": 262144,
            "max_position_embeddings": 1048576,
            "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
            "squared_relu_tanh_clamp_scale": 16.0,
            "dsa": {
                "topk": 2048,
                "n_heads": 4,
                "head_dim": 128,
                "norm_eps": 1e-06,
                "sharing": "off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off"
            },
            "moe": {
                "num_experts": 512,
                "num_experts_per_tok": 10,
                "routed_scale": 3.16,
                "expert_hidden_dim": 4096,
                "expert_latent_dim": 768,
                "shortcut_moe_pos1": true,
                "router_bias_space": "score"
            },
            "gdp": {
                "n_qk_heads": 24,
                "n_v_heads": 24,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "conv_kernel_size": 4,
                "num_householder": 3
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3,
                    "retention": { "max_forget": 0.1 }
                }
            },
            "mtp": {
                "n_layers": 1,
                "depth": 3,
                "is_moe": true,
                "shortcut_moe": true,
                "dsa": {
                    "topk": 2048,
                    "n_heads": 4,
                    "head_dim": 128,
                    "norm_eps": 1e-06
                }
            }
        }"#;
        Self::from_params_json_str(NANO_PARAMS_JSON).expect("built-in NemoChonk-Nano params.json valid")
    }

    pub fn from_model_dir(dir: &Path) -> Result<Self> {
        let params_path = dir.join("params.json");
        if !params_path.exists() {
            return Err(SmallTideError::InvalidModel(format!(
                "missing params.json in {}",
                dir.display()
            )));
        }
        let raw_str = std::fs::read_to_string(&params_path)?;
        Self::from_params_json_str(&raw_str)
    }

    pub fn from_params_json_str(raw_str: &str) -> Result<Self> {
        let raw: RawParamsJson = serde_json::from_str(raw_str).map_err(|e| {
            SmallTideError::InvalidModel(format!("failed to parse NemoChonk params.json: {e}"))
        })?;

        let pat_chars: Vec<char> = raw.hybrid_layer_pattern.trim().chars().collect();
        if pat_chars.is_empty() || pat_chars.len() != raw.n_layers {
            return Err(SmallTideError::InvalidModel(format!(
                "hybrid_layer_pattern length ({}) != n_layers ({})",
                pat_chars.len(),
                raw.n_layers
            )));
        }

        let sharing_parts: Vec<&str> = raw
            .dsa
            .sharing
            .as_deref()
            .map(|s| s.split(',').map(str::trim).collect())
            .unwrap_or_default();

        let mut blocks = Vec::new();
        let mut num_gdp_blocks = 0usize;
        let mut num_dsa_blocks = 0usize;
        let mut num_trunk_moe_blocks = 0usize;

        let mut sub = 0usize;
        while sub < pat_chars.len() {
            let ch = pat_chars[sub];
            let (mixer, mixer_type_idx, dsa_sharing) = match ch {
                'M' => {
                    let idx = num_gdp_blocks;
                    num_gdp_blocks += 1;
                    (NemoChonkMixerKind::Gdp, idx, NemoChonkDsaSharing::Off)
                }
                '*' => {
                    let idx = num_dsa_blocks;
                    num_dsa_blocks += 1;
                    let sh = match sharing_parts.get(sub).copied().unwrap_or("full") {
                        "shared" => NemoChonkDsaSharing::Shared,
                        "off" => NemoChonkDsaSharing::Off,
                        _ => NemoChonkDsaSharing::Full,
                    };
                    (NemoChonkMixerKind::DsaMqa, idx, sh)
                }
                other => {
                    return Err(SmallTideError::InvalidModel(format!(
                        "unexpected mixer char '{other}' at sublayer {sub} in hybrid_layer_pattern"
                    )));
                }
            };

            let mixer_sublayer = sub;
            let ffn = match pat_chars.get(sub + 1).copied() {
                Some('-') => {
                    let ffn_sub = sub + 1;
                    sub += 2;
                    NemoChonkFfnKind::Dense {
                        ffn_sublayer: ffn_sub,
                    }
                }
                Some('E') => {
                    let moe_idx = num_trunk_moe_blocks;
                    num_trunk_moe_blocks += 1;
                    sub += 2;
                    NemoChonkFfnKind::ShortcutMoe {
                        moe_layer_idx: moe_idx,
                    }
                }
                _ => {
                    sub += 1;
                    NemoChonkFfnKind::None
                }
            };

            blocks.push(NemoChonkBlockSpec {
                block_idx: blocks.len(),
                mixer_sublayer,
                mixer,
                mixer_type_idx,
                dsa_sharing,
                ffn,
            });
        }

        if raw.gdp.n_qk_heads != raw.gdp.n_v_heads {
            return Err(SmallTideError::InvalidModel(format!(
                "unsupported asymmetric GDP heads: qk={} v={}",
                raw.gdp.n_qk_heads, raw.gdp.n_v_heads
            )));
        }

        let wide = raw.residual.and_then(|r| r.wide_residual);
        let num_residuals = wide.as_ref().map(|w| w.num_residuals).unwrap_or(3);
        let retention_max_forget = wide
            .and_then(|w| w.retention)
            .map(|r| r.max_forget)
            .unwrap_or(0.1);

        let (has_mtp, mtp_depth, mtp_dsa_topk, mtp_dsa_norm_eps) = match raw.mtp {
            Some(m) if m.n_layers >= 1 && m.depth >= 1 && m.is_moe && m.shortcut_moe => {
                let topk = m.dsa.as_ref().map(|d| d.topk).unwrap_or(raw.dsa.topk);
                let eps = m.dsa.as_ref().map(|d| d.norm_eps).unwrap_or(raw.dsa.norm_eps);
                (true, m.depth, topk, eps)
            }
            _ => (false, 0, raw.dsa.topk, raw.dsa.norm_eps),
        };

        Ok(Self {
            hidden_size: raw.dim,
            dense_inter_size: raw.hidden_dim,
            vocab_size: raw.vocab_size,
            max_position_embeddings: raw.max_position_embeddings,
            norm_eps: raw.norm_eps,
            clamp_scale: raw.squared_relu_tanh_clamp_scale,
            num_sublayers: raw.n_layers,
            hybrid_layer_pattern: raw.hybrid_layer_pattern,
            n_q_heads: raw.n_heads,
            n_kv_heads: raw.n_kv_heads,
            head_dim: raw.head_dim,
            dsa_topk: raw.dsa.topk,
            dsa_n_heads: raw.dsa.n_heads,
            dsa_head_dim: raw.dsa.head_dim,
            dsa_norm_eps: raw.dsa.norm_eps,
            gdp_heads: raw.gdp.n_qk_heads,
            gdp_qk_dim: raw.gdp.qk_head_dim,
            gdp_v_dim: raw.gdp.v_head_dim,
            gdp_conv_kernel: raw.gdp.conv_kernel_size,
            gdp_householder: raw.gdp.num_householder,
            gdp_decay_lower_bound: raw.gdp.decay.and_then(|d| d.lower_bound),
            num_residuals,
            retention_max_forget,
            num_experts: raw.moe.num_experts,
            num_experts_per_tok: raw.moe.num_experts_per_tok,
            routed_scale: raw.moe.routed_scale,
            moe_intermediate_size: raw.moe.expert_hidden_dim,
            moe_latent_dim: raw.moe.expert_latent_dim,
            shortcut_moe_pos1: raw.moe.shortcut_moe_pos1,
            bias_in_logit_space: raw.moe.router_bias_space.eq_ignore_ascii_case("logit"),
            has_mtp,
            mtp_depth,
            mtp_dsa_topk,
            mtp_dsa_norm_eps,
            blocks,
            num_gdp_blocks,
            num_dsa_blocks,
            num_trunk_moe_blocks,
        })
    }

    /// Total MoE layers packed into `experts_mxfp4.stide`: `28` trunk MoE blocks + `1` MTP layer = `29`.
    #[inline]
    pub fn total_packed_moe_layers(&self) -> usize {
        self.num_trunk_moe_blocks + usize::from(self.has_mtp)
    }

    /// Layer index of `mtp_layers.0.experts.*` inside `experts_mxfp4.stide` (`28` on Nano).
    #[inline]
    pub fn mtp_moe_layer_idx(&self) -> Option<usize> {
        self.has_mtp.then_some(self.num_trunk_moe_blocks)
    }

    #[inline]
    pub fn gdp_q_dim(&self) -> usize {
        self.gdp_heads * self.gdp_qk_dim
    }

    #[inline]
    pub fn gdp_k_dim(&self) -> usize {
        self.gdp_heads * self.gdp_householder * self.gdp_qk_dim
    }

    #[inline]
    pub fn gdp_v_dim_total(&self) -> usize {
        self.gdp_heads * self.gdp_householder * self.gdp_v_dim
    }

    #[inline]
    pub fn gdp_conv_dim(&self) -> usize {
        self.gdp_q_dim() + self.gdp_k_dim() + self.gdp_v_dim_total()
    }

    #[inline]
    pub fn gdp_out_dim(&self) -> usize {
        self.gdp_heads * self.gdp_v_dim
    }

    #[inline]
    pub fn gdp_beta_dim(&self) -> usize {
        self.gdp_heads * self.gdp_householder
    }

    /// Total DSA layers (`8` trunk `*` blocks + `1` MTP layer = `9`).
    #[inline]
    pub fn total_dsa_layers(&self) -> usize {
        self.num_dsa_blocks + usize::from(self.has_mtp)
    }
}

/// Quick directory check used by CLI engine auto-detection.
pub fn is_nemochonk_model_dir(dir: &Path) -> bool {
    let p = dir.join("params.json");
    if !p.exists() {
        return false;
    }
    if let Ok(raw) = std::fs::read_to_string(&p) {
        raw.contains("\"hybrid_layer_pattern\"") && raw.contains("\"gdp\"")
    } else {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_nemochonk_nano_72_sublayer_pattern_into_40_blocks() {
        let path = Path::new(r"D:\models\NemoChonk-Nano-95B-A7B-Preview");
        if !path.exists() {
            return;
        }
        assert!(is_nemochonk_model_dir(path));
        let cfg = NemoChonkConfig::from_model_dir(path).unwrap();
        assert_eq!(cfg.hidden_size, 3072);
        assert_eq!(cfg.dense_inter_size, 12288);
        assert_eq!(cfg.vocab_size, 262_144);
        assert_eq!(cfg.blocks.len(), 40);
        assert_eq!(cfg.num_gdp_blocks, 32);
        assert_eq!(cfg.num_dsa_blocks, 8);
        assert_eq!(cfg.num_trunk_moe_blocks, 28);
        assert_eq!(cfg.total_packed_moe_layers(), 29);
        assert_eq!(cfg.mtp_moe_layer_idx(), Some(28));
        assert_eq!(cfg.gdp_conv_dim(), 16_896);
        assert_eq!(cfg.gdp_out_dim(), 1_536);
        assert!(!cfg.bias_in_logit_space);
        assert_eq!(cfg.num_experts, 512);
        assert_eq!(cfg.num_experts_per_tok, 10);

        // Verify exact checkpoint key mapping of critical boundary blocks:
        // Block 0: GDP(0) + Dense(1)
        assert_eq!(cfg.blocks[0].mixer_sublayer, 0);
        assert_eq!(cfg.blocks[0].ffn, NemoChonkFfnKind::Dense { ffn_sublayer: 1 });
        // Block 2: GDP(4) + None
        assert_eq!(cfg.blocks[2].mixer_sublayer, 4);
        assert_eq!(cfg.blocks[2].ffn, NemoChonkFfnKind::None);
        // Block 3: DSA(5, Full) + ShortcutMoe(moe_layer_idx = 0, stored at layers.5.*)
        assert_eq!(cfg.blocks[3].mixer_sublayer, 5);
        assert_eq!(cfg.blocks[3].mixer, NemoChonkMixerKind::DsaMqa);
        assert_eq!(cfg.blocks[3].dsa_sharing, NemoChonkDsaSharing::Full);
        assert_eq!(cfg.blocks[3].ffn, NemoChonkFfnKind::ShortcutMoe { moe_layer_idx: 0 });
        // Block 39: GDP(70) + Dense(71)
        assert_eq!(cfg.blocks[39].mixer_sublayer, 70);
        assert_eq!(cfg.blocks[39].ffn, NemoChonkFfnKind::Dense { ffn_sublayer: 71 });
    }
}
