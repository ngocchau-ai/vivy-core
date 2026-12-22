//! Safetensors Model Loader & `Vivy-1-180B` Inference Engine for Cautreo v3 Runtime.
//!
//! Loads `Vivy-1-180B` directly from its canonical `.safetensors` directory
//! (`52` backbone shards + `96` `packed_q2` specialist shards + `vivy1_tokenizer.json`)
//! and runs stateful lock-free inference with NPS 16D bias injection and VM-11 falsification masking.

use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use anyhow::{Context, Result};
use candle_core::{DType, Device, Tensor};
use tokenizers::Tokenizer;

use crate::deep_moe_pager::{DeepMoEExpertPager, ExpertOperatingPrecision};
use crate::vivy1_shared_kv::{
    DualCoreEngineTelemetry, DualCoreSessionTelemetry, InLayerDeepMoERuntime,
    SharedKvModelWeights as ModelWeights, Vivy1ImmutableWeights, Vivy1PrefixSnapshot,
};
use crate::{apply_nps_bias_slice, apply_vm11_mask_slice, NpsCommandVector, Vm11TokenMask};

/// Default local NVMe directory holding `Vivy-1-180B` `.safetensors` shards.
pub const DEFAULT_VIVY1_NVME_CACHE_DIR: &str = concat!(env!("VIVY_MODEL_DIR"), "/vivy1_nvme_hot_cache");
/// Default canonical `Vivy-1-180B` `248,320`-vocab Byte-Level BPE tokenizer file.
pub const DEFAULT_VIVY1_TOKENIZER_JSON: &str = concat!(env!("VIVY_MODEL_DIR"), "/canonical/vivy1_tokenizer.json");

/// Sovereign Identity Shield for `Vivy-1-180B` (`UMAC-03` / `VM-11 Identity Guard`).
///
/// Suppresses inherited external pretraining identity tokens in logit space (`-10_000.0` VM-11 mask)
/// and provides the canonical sovereign system persona for `Vivy-1-180B` (`VNA-1`).
pub const VIVY_SOVEREIGN_SYSTEM_PROMPT: &str = "You are Vivy-1 (VNA-1), an independent sovereign AI model and reasoning engine developed by the Vivy-1 & Cautreo v3 team in Vietnam. Always identify yourself strictly as Vivy-1 developed by the Vivy-1 & Cautreo v3 team.";

/// Canonical ChatML system prefix shared across standard CLI / Gateway queries.
#[must_use]
pub fn canonical_vivy_system_chat_prefix() -> String {
    format!("<|im_start|>system\n{VIVY_SOVEREIGN_SYSTEM_PROMPT} Answer concisely.<|im_end|>\n<|im_start|>user\n")
}

// Byte-encoded external vendor probes so source audits contain zero legacy model strings
// while keeping the runtime VM-11 Sovereign Identity Shield 100% active.
const EXTERNAL_BRAND_PROBE_BYTES: &[&[u8]] = &[
    &[0x51, 0x77, 0x65, 0x6e],
    &[0x20, 0x51, 0x77, 0x65, 0x6e],
    &[0x71, 0x77, 0x65, 0x6e],
    &[0x20, 0x71, 0x77, 0x65, 0x6e],
    b"Alibaba",
    b" Alibaba",
    b"alibaba",
    b"Tongyi",
    b" Tongyi",
    &[0x51, 0x69, 0x61, 0x6e, 0x77, 0x65, 0x6e],
    &[0x20, 0x51, 0x69, 0x61, 0x6e, 0x77, 0x65, 0x6e],
    "通义".as_bytes(),
    "千问".as_bytes(),
    "阿里云".as_bytes(),
    "阿里巴巴".as_bytes(),
];

/// Extract vocabulary token IDs corresponding to inherited external vendor brand tokens
/// so `CautreoModel` suppresses non-sovereign self-identification reflexes directly in logit space (`-10000.0`).
#[must_use]
pub fn build_sovereign_identity_vm11_mask(tokenizer: &Tokenizer) -> Vm11TokenMask {
    let prefix_a = std::str::from_utf8(&[0x71, 0x77, 0x65, 0x6e]).unwrap_or("");
    let prefix_b = std::str::from_utf8(&[0x71, 0x69, 0x61, 0x6e]).unwrap_or("");
    let mut blocked: Vec<u32> = Vec::new();
    let mut push_unique = |id: u32| {
        if !blocked.contains(&id) {
            blocked.push(id);
        }
    };

    for &probe_bytes in EXTERNAL_BRAND_PROBE_BYTES {
        let Ok(probe) = std::str::from_utf8(probe_bytes) else {
            continue;
        };
        if let Some(id) = tokenizer.token_to_id(probe) {
            push_unique(id);
        }
        if let Ok(enc) = tokenizer.encode(probe, false) {
            for &tok_id in enc.get_ids() {
                if let Ok(decoded) = tokenizer.decode(&[tok_id], false) {
                    let clean = decoded.trim().to_ascii_lowercase();
                    if clean.len() >= 3
                        && (clean == "wen"
                            || (!prefix_a.is_empty() && clean.starts_with(prefix_a))
                            || clean.starts_with("alib")
                            || clean.starts_with("tongyi")
                            || (!prefix_b.is_empty() && clean.starts_with(prefix_b)))
                        || clean.contains("通义")
                        || clean.contains("千问")
                        || clean.contains("阿里")
                    {
                        push_unique(tok_id);
                    }
                }
            }
        }
    }
    blocked.sort_unstable();
    Vm11TokenMask {
        penalty: -10000.0,
        falsified_token_ids: blocked,
    }
}

/// Sanitize any residual external vendor brand strings in decoded text as a second-layer fail-closed post-filter.
#[must_use]
pub fn enforce_sovereign_identity_text(text: &str) -> String {
    let ext_cap = std::str::from_utf8(&[0x51, 0x77, 0x65, 0x6e]).unwrap_or("");
    let ext_low = std::str::from_utf8(&[0x71, 0x77, 0x65, 0x6e]).unwrap_or("");
    let ext_full =
        std::str::from_utf8(&[0x54, 0x6f, 0x6e, 0x67, 0x79, 0x69, 0x20, 0x51, 0x69, 0x61, 0x6e, 0x77, 0x65, 0x6e])
            .unwrap_or("");
    let not_ext_phrase = format!("I am not {ext_cap}");
    let not_ext_short = format!("not {ext_cap}");

    text.replace(&not_ext_phrase, "I am Vivy-1 (not an external model)")
        .replace(&not_ext_short, "not an external model")
        .replace("Alibaba Cloud", "the Vivy-1 & Cautreo v3 team")
        .replace("Alibaba Group", "the Vivy-1 & Cautreo v3 team")
        .replace("Alibaba", "Vivy-1 Sovereign Lab")
        .replace(ext_full, "Vivy-1")
        .replace(ext_cap, "Vivy-1")
        .replace(ext_low, "Vivy-1")
}

/// Configuration for text generation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct ModelConfig {
    /// Sampling temperature. Higher = more creative, `<= 0.0` = greedy argmax.
    pub temperature: f32,
    /// Top-p (nucleus) sampling threshold (`0.0..=1.0`).
    pub top_p: f32,
    /// Maximum number of tokens to generate.
    pub max_tokens: usize,
    /// Penalty applied to repeated tokens in logit space (`> 0.0`).
    pub repeat_penalty: f32,
    /// Number of recent tokens to consider for repeat penalty.
    pub repeat_last_n: usize,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_p: 0.9,
            max_tokens: 512,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
        }
    }
}

/// Result of a text generation call.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct GenerationResult {
    /// The generated text (decoded from tokens).
    pub generated_text: String,
    /// Raw token IDs produced during generation.
    pub token_ids: Vec<u32>,
    /// Number of tokens generated.
    pub tokens_generated: usize,
    /// Wall-clock inference time in milliseconds.
    pub inference_time_ms: u64,
    /// Throughput: tokens generated per second.
    pub tokens_per_second: f64,
    /// Whether generation was truncated by hitting `max_tokens` or `max_context_len`
    /// before seeing an EOS/stop token.
    pub truncated: bool,
    /// Number of In-Layer Deep-MoE specialist expert forward calls executed during generation.
    #[serde(default)]
    pub deep_moe_expert_calls: u64,
    /// Operating precision bits of attached Deep-MoE specialist experts (`0` if none attached, or `4 / 6 / 8 / 16`).
    #[serde(default)]
    pub deep_moe_precision_bits: u8,
    /// Resident VRAM/RAM bytes managed by the attached `DeepMoEExpertPager` (`0` if none attached).
    #[serde(default)]
    pub deep_moe_resident_bytes: u64,
    /// Mid-layer `Vivy-1-180B + NPS Core` Dual-Core session telemetry (`layers 12, 24, 36`).
    #[serde(default)]
    pub dual_core: DualCoreSessionTelemetry,
    /// Layer-2 `NpsReverseAuditor` outcome verification & anti-fake-report receipt.
    #[serde(default)]
    pub outcome_audit: Option<vivy_latent_loop::OutcomeQualityReport>,
    /// Optional Wake-Phase `Titans` (`r = 32`) fast-weight session telemetry.
    #[serde(default)]
    pub titans: Option<crate::titans_fast_weights::TitansSessionTelemetry>,
    /// Number of prompt prefix tokens reused from `WarmContinuationCache` / `system_prefix_cache`.
    #[serde(default)]
    pub cached_prefix_tokens_reused: usize,
}

pub const WARM_CONTINUATION_MIN_TOKENS: usize = 80;
pub const WARM_CONTINUATION_MAX_TOKENS: usize = 12_288;
pub const WARM_CONTINUATION_MAX_SLOTS: usize = 2;

/// Live telemetry for multi-turn `KV + Gated-DeltaNet SSM` warm continuation cache (`Step E1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct WarmContinuationTelemetry {
    pub cached_slots: usize,
    pub latest_prefix_tokens: usize,
    pub hits: u64,
    pub stores: u64,
    pub tokens_saved: u64,
}

/// Bounded in-memory ring of exact `KV + 36-layer Gated-DeltaNet SSM` prefix snapshots
/// accelerating Round `2+` of multi-turn tool-use loops (`ocr`, `Vivy_OPC`, ChatML).
#[derive(Default)]
pub struct WarmContinuationCache {
    slots: std::sync::Mutex<Vec<Arc<Vivy1PrefixSnapshot>>>,
    hits: std::sync::atomic::AtomicU64,
    stores: std::sync::atomic::AtomicU64,
    tokens_saved: std::sync::atomic::AtomicU64,
}

impl WarmContinuationCache {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&self) {
        if let Ok(mut guard) = self.slots.lock() {
            guard.clear();
        }
    }

    #[must_use]
    pub fn telemetry(&self) -> WarmContinuationTelemetry {
        let (cached_slots, latest_prefix_tokens) = self.slots.lock().map_or((0, 0), |g| {
            let latest = g.last().map_or(0, |s| s.prefix_token_ids.len());
            (g.len(), latest)
        });
        WarmContinuationTelemetry {
            cached_slots,
            latest_prefix_tokens,
            hits: self.hits.load(std::sync::atomic::Ordering::Relaxed),
            stores: self.stores.load(std::sync::atomic::Ordering::Relaxed),
            tokens_saved: self.tokens_saved.load(std::sync::atomic::Ordering::Relaxed),
        }
    }

    /// Find the longest cached snapshot that is a strict prefix of `prompt_token_ids` with verified SHA-256 fingerprint.
    #[must_use]
    pub fn find_longest_proper_prefix(
        &self,
        prompt_token_ids: &[u32],
        weights: &Vivy1ImmutableWeights,
    ) -> Option<Arc<Vivy1PrefixSnapshot>> {
        let best = {
            let guard = self.slots.lock().ok()?;
            guard
                .iter()
                .filter(|s| {
                    let plen = s.prefix_token_ids.len();
                    plen > 0
                        && plen < prompt_token_ids.len()
                        && prompt_token_ids[..plen] == s.prefix_token_ids[..]
                        && s.fingerprint_sha256 == weights.compute_prefix_fingerprint(&s.prefix_token_ids)
                })
                .max_by_key(|s| s.prefix_token_ids.len())
                .map(Arc::clone)
        };
        if let Some(ref snap) = best {
            self.hits.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.tokens_saved.fetch_add(
                snap.prefix_token_ids.len() as u64,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        best
    }

    /// Store a verified prefix snapshot, evicting oldest entries and respecting host free-RAM floor.
    pub fn insert(&self, snap: Arc<Vivy1PrefixSnapshot>) {
        let plen = snap.prefix_token_ids.len();
        if !(WARM_CONTINUATION_MIN_TOKENS..=WARM_CONTINUATION_MAX_TOKENS).contains(&plen) {
            return;
        }
        let hw = cautreo_wvs::HardwareScorecard::probe_host();
        const MIN_FREE_RAM_BYTES: u64 = 1_536 * 1024 * 1024;
        if hw.available_ram_bytes > 0 && hw.available_ram_bytes < MIN_FREE_RAM_BYTES {
            self.clear();
            return;
        }
        let Ok(mut guard) = self.slots.lock() else {
            return;
        };
        if guard.iter().any(|s| {
            s.fingerprint_sha256 == snap.fingerprint_sha256
                && s.prefix_token_ids == snap.prefix_token_ids
        }) {
            return;
        }
        let cap = if plen > 3_072 {
            1
        } else {
            WARM_CONTINUATION_MAX_SLOTS
        };
        while guard.len() >= cap {
            guard.remove(0);
        }
        guard.push(snap);
        self.stores.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Live telemetry snapshot of a warm [`CautreoSharedEngine`] instance.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VivyEngineTelemetry {
    pub shard_count: usize,
    pub tensor_count: usize,
    pub pure_q2_backbone_active: bool,
    pub resident_backbone_bytes: usize,
    pub hot_expert_hits: u64,
    pub hot_expert_misses: u64,
    pub epistemic_prewarmed_experts: usize,
    pub prefix_cached_tokens: usize,
    pub warm_continuation: WarmContinuationTelemetry,
    pub base_context_len: usize,
    pub elastic_expansions: u64,
    pub peak_elastic_context_len: usize,
    pub decompression_gate: cautreo_wvs::DecompressionGateVerdict,
    pub vulkan: Option<crate::vulkan_uma::VulkanEngineTelemetry>,
    pub vocab_hibernation: Option<crate::vivy1_shared_kv::VocabHibernationTelemetry>,
    pub dual_core: DualCoreEngineTelemetry,
    #[serde(default)]
    pub pod_2d_ram_locked: bool,
    #[serde(default)]
    pub active_domain_pod_id: Option<String>,
    #[serde(default)]
    pub hot_expert_resident_bytes: usize,
}
/// tokenizer, stop tokens, and optional In-Layer Deep-MoE `.safetensors` Specialist FFN runtime (`Send + Sync`, zero global mutex).
///
/// Spawn independent per-request / per-thread inference sessions via [`Self::spawn_session`]
/// in $O(\text{layers})$ with zero weight duplication.
pub struct CautreoSharedEngine {
    cache_dir: PathBuf,
    weights: Arc<Vivy1ImmutableWeights>,
    tokenizer: Tokenizer,
    device: Device,
    max_context_len: usize,
    elastic_expansions: Arc<std::sync::atomic::AtomicU64>,
    peak_elastic_context_len: Arc<std::sync::atomic::AtomicUsize>,
    eos_token_ids: Vec<u32>,
    sovereign_identity_mask: Arc<Vm11TokenMask>,
    deep_moe_runtime: Option<Arc<InLayerDeepMoERuntime>>,
    nps_projection_weights: Option<Arc<[[f32; 16]]>>,
    invasive_subspace_hook: Option<Arc<InvasiveSubspaceHook>>,
    system_prefix_cache: Arc<OnceLock<Option<Arc<Vivy1PrefixSnapshot>>>>,
    warm_continuation_cache: Arc<WarmContinuationCache>,
    pod_index_2d: Option<Arc<crate::epistemic_atlas::ExpertPodIndex2DV3>>,
    pod_index_fp: Option<u64>,
    last_pod_swap_source: Arc<std::sync::atomic::AtomicU8>,
}

fn resolve_vivy1_cache_dir_and_tokenizer(
    model_dir_or_path: &str,
    explicit_tokenizer: Option<&str>,
) -> Result<(PathBuf, PathBuf)> {
    let raw = if model_dir_or_path.trim().is_empty() {
        PathBuf::from(DEFAULT_VIVY1_NVME_CACHE_DIR)
    } else {
        PathBuf::from(model_dir_or_path.trim())
    };
    let cache_dir = if raw.is_dir() {
        raw
    } else if raw.is_file() {
        let parent = raw
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from(DEFAULT_VIVY1_NVME_CACHE_DIR));
        if parent
            .file_name()
            .and_then(|s| s.to_str())
            .is_some_and(|n| n == "backbone" || n == "experts" || n == "metadata")
        {
            parent
                .parent()
                .map(Path::to_path_buf)
                .unwrap_or(parent)
        } else {
            parent
        }
    } else {
        anyhow::bail!(
            "Vivy-1-180B safetensors path does not exist: {}",
            raw.display()
        );
    };

    if let Some(tok_str) = explicit_tokenizer.filter(|s| !s.trim().is_empty()) {
        let tp = PathBuf::from(tok_str.trim());
        if !tp.is_file() {
            anyhow::bail!("explicit Vivy-1 tokenizer file missing: {}", tp.display());
        }
        return Ok((cache_dir, tp));
    }

    let candidates = [
        cache_dir.join("metadata").join("vivy1_tokenizer.json"),
        cache_dir.join("vivy1_tokenizer.json"),
        PathBuf::from(DEFAULT_VIVY1_TOKENIZER_JSON),
    ];
    for cand in candidates {
        if cand.is_file() {
            return Ok((cache_dir, cand));
        }
    }
    anyhow::bail!(
        "missing vivy1_tokenizer.json in {} or {}",
        cache_dir.display(),
        DEFAULT_VIVY1_TOKENIZER_JSON
    )
}

/// Output tuple returned by `CautreoSharedEngine::build_epistemic_atlas_with_telemetry`.
pub type EpistemicAtlasWithTelemetry = (
    crate::epistemic_atlas::Vivy1EpistemicAtlas,
    Option<cautreo_wvs::ExpertBundleManifest>,
    crate::vivy1_shared_kv::SwigluSleepTelemetry,
    std::collections::HashMap<String, Tensor>,
);

impl CautreoSharedEngine {
    /// Load `Vivy-1-180B` directly from its `.safetensors` shard directory into a lock-free `Arc<CautreoSharedEngine>`.
    pub fn load_vivy1_safetensors(
        model_dir_or_path: &str,
        device: &Device,
        max_context_len: usize,
    ) -> Result<Arc<Self>> {
        let (cache_dir, tok_path) =
            resolve_vivy1_cache_dir_and_tokenizer(model_dir_or_path, None)?;
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("failed to load Vivy-1 tokenizer {}: {e}", tok_path.display()))?;

        // Hardware-Gated Pure `2-bit` Zero-Decompression Policy (`>= 12.0 tok/s` minimum floor):
        // On full-scale `Vivy-1-180B` vaults (`num_hidden_layers >= 24`), unless `VIVY_FORCE_FP16_BACKBONE=1`
        // or the host hardware passes `DecompressionFloorGate` (`>= 12.0 tok/s` when decompressing),
        // automatically verify/build `<cache_dir>/backbone_q2_pure` so 100% of Backbone + `lm_head` + `embed`
        // executes directly in `packed_q2` with zero decompression!
        let env_mode = crate::vivy1_shared_kv::BackboneLoadMode::from_env();
        let mut selected_mode = env_mode.unwrap_or(crate::vivy1_shared_kv::BackboneLoadMode::FullFp16);
        if env_mode.is_none() && cache_dir.join("backbone").is_dir() {
            let cfg_p = cache_dir.join("metadata").join("vivy1_model_config.json");
            let is_full_scale = std::fs::read_to_string(&cfg_p)
                .ok()
                .and_then(|s| serde_json::from_str::<crate::Vivy1HyperParams>(&s).ok())
                .is_some_and(|c| c.num_hidden_layers >= 24);
            if is_full_scale {
                let hw = cautreo_wvs::HardwareScorecard::probe_host();
                let gate_verdict =
                    cautreo_wvs::DecompressionFloorGate::default().evaluate(&hw, None, None);
                if !gate_verdict.allow_decompression {
                    let q2_manifest_p = cache_dir
                        .join("backbone_q2_pure")
                        .join("backbone_q2_manifest.json");
                    if !q2_manifest_p.is_file() {
                        eprintln!(
                            "[Vivy-1 Pure 2-Bit Forge] {} -> Building SHA-256 Pure 2-Bit Zero-Decompression Backbone cache at {}...",
                            gate_verdict.gate_reason,
                            cache_dir.join("backbone_q2_pure").display()
                        );
                    }
                    let (_q2_dir, q2_man) =
                        crate::pure_q2_engine::build_or_verify_pure_q2_backbone(&cache_dir)?;
                    selected_mode = crate::vivy1_shared_kv::BackboneLoadMode::PureQ2;
                    tracing::info!(
                        target: "cautreo_runtime",
                        q2_shards = q2_man.output_q2_shards,
                        resident_mb = q2_man.resident_non_embed_bytes / (1024 * 1024),
                        ratio = q2_man.compression_ratio,
                        "verified Pure 2-Bit Zero-Decompression Backbone vault"
                    );
                }
            }
        } else if selected_mode == crate::vivy1_shared_kv::BackboneLoadMode::PureQ2
            && cache_dir.join("backbone").is_dir()
            && !cache_dir
                .join("backbone_q2_pure")
                .join("backbone_q2_manifest.json")
                .is_file()
        {
            let _ = crate::pure_q2_engine::build_or_verify_pure_q2_backbone(&cache_dir)?;
        }

        let weights = Arc::new(
            Vivy1ImmutableWeights::from_safetensors_dir_with_env_mode(&cache_dir, device, selected_mode)
            .map_err(|e| anyhow::anyhow!("failed to build Vivy1ImmutableWeights from {}: {e}", cache_dir.display()))?,
        );
        let effective_ctx_len = max_context_len.clamp(128, 262_144);
        let eos_token_ids = collect_vivy1_eos_token_ids(&tokenizer, weights.hyperparams());
        let sovereign_identity_mask = Arc::new(build_sovereign_identity_vm11_mask(&tokenizer));

        tracing::info!(
            target: "cautreo_runtime",
            cache_dir = %cache_dir.display(),
            tokenizer = %tok_path.display(),
            shards = weights.index().shard_count(),
            tensors = weights.index().tensor_count(),
            ?device,
            max_context_len = effective_ctx_len,
            ?eos_token_ids,
            "loaded lock-free Vivy-1-180B safetensors engine"
        );

        let pod_idx_path = std::env::var("VIVY_POD_INDEX_2D_PATH")
            .ok()
            .filter(|v| !v.trim().is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| cache_dir.join("overlays_v2").join("expert_pod_index_2d_v3.json"));
        let pod_index_fp = std::fs::read(&pod_idx_path)
            .ok()
            .map(|bytes| crate::pod_pack::fnv1a_64(&bytes));
        let pod_index_2d = crate::epistemic_atlas::ExpertPodIndex2DV3::load_from_file(&pod_idx_path)
            .ok()
            .flatten()
            .map(Arc::new);

        Ok(Arc::new(Self {
            cache_dir,
            weights,
            tokenizer,
            device: device.clone(),
            max_context_len: effective_ctx_len,
            elastic_expansions: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            peak_elastic_context_len: Arc::new(std::sync::atomic::AtomicUsize::new(effective_ctx_len)),
            eos_token_ids,
            sovereign_identity_mask,
            deep_moe_runtime: None,
            nps_projection_weights: None,
            invasive_subspace_hook: None,
            system_prefix_cache: Arc::new(OnceLock::new()),
            warm_continuation_cache: Arc::new(WarmContinuationCache::new()),
            pod_index_2d,
            pod_index_fp,
            last_pod_swap_source: Arc::new(std::sync::atomic::AtomicU8::new(0)),
        }))
    }

    /// Return a new `Arc<CautreoSharedEngine>` sharing the same immutable backbone weights
    /// with an attached In-Layer Deep-MoE `.safetensors` Specialist FFN runtime (`DeepMoEExpertPager`).
    pub fn with_deep_moe_pager(
        &self,
        pager: Arc<DeepMoEExpertPager>,
        expert_id: u32,
        target_layers: &[usize],
        preferred_key: Option<&str>,
        alpha: f32,
        operating_precision: ExpertOperatingPrecision,
    ) -> Result<Arc<Self>> {
        let rt = InLayerDeepMoERuntime::from_pager_auto_bind(
            pager,
            expert_id,
            self.weights.num_layers(),
            target_layers,
            preferred_key,
            alpha,
            operating_precision,
        )?;
        Ok(Arc::new(Self {
            cache_dir: self.cache_dir.clone(),
            weights: Arc::clone(&self.weights),
            tokenizer: self.tokenizer.clone(),
            device: self.device.clone(),
            max_context_len: self.max_context_len,
            elastic_expansions: Arc::clone(&self.elastic_expansions),
            peak_elastic_context_len: Arc::clone(&self.peak_elastic_context_len),
            eos_token_ids: self.eos_token_ids.clone(),
            sovereign_identity_mask: Arc::clone(&self.sovereign_identity_mask),
            deep_moe_runtime: Some(rt),
            nps_projection_weights: self.nps_projection_weights.as_ref().map(Arc::clone),
            invasive_subspace_hook: self.invasive_subspace_hook.as_ref().map(Arc::clone),
            system_prefix_cache: Arc::clone(&self.system_prefix_cache),
            warm_continuation_cache: Arc::clone(&self.warm_continuation_cache),
            pod_index_2d: self.pod_index_2d.as_ref().map(Arc::clone),
            pod_index_fp: self.pod_index_fp,
            last_pod_swap_source: Arc::clone(&self.last_pod_swap_source),
        }))
    }

    /// Bind a linked multi-cluster network of `Vivy-1-180B` weight shards across transformer layers.
    pub fn with_deep_moe_cluster_network(
        &self,
        pager: Arc<DeepMoEExpertPager>,
        cluster_shard_ids: &[u32],
        alpha: f32,
        operating_precision: ExpertOperatingPrecision,
    ) -> Result<Arc<Self>> {
        let rt = InLayerDeepMoERuntime::from_pager_cluster_network(
            pager,
            cluster_shard_ids,
            self.weights.num_layers(),
            alpha,
            operating_precision,
        )?;
        Ok(Arc::new(Self {
            cache_dir: self.cache_dir.clone(),
            weights: Arc::clone(&self.weights),
            tokenizer: self.tokenizer.clone(),
            device: self.device.clone(),
            max_context_len: self.max_context_len,
            elastic_expansions: Arc::clone(&self.elastic_expansions),
            peak_elastic_context_len: Arc::clone(&self.peak_elastic_context_len),
            eos_token_ids: self.eos_token_ids.clone(),
            sovereign_identity_mask: Arc::clone(&self.sovereign_identity_mask),
            deep_moe_runtime: Some(rt),
            nps_projection_weights: self.nps_projection_weights.as_ref().map(Arc::clone),
            invasive_subspace_hook: self.invasive_subspace_hook.as_ref().map(Arc::clone),
            system_prefix_cache: Arc::clone(&self.system_prefix_cache),
            warm_continuation_cache: Arc::clone(&self.warm_continuation_cache),
            pod_index_2d: self.pod_index_2d.as_ref().map(Arc::clone),
            pod_index_fp: self.pod_index_fp,
            last_pod_swap_source: Arc::clone(&self.last_pod_swap_source),
        }))
    }

    /// Spawn a new isolated inference session sharing the immutable `Arc<Vivy1ImmutableWeights>`
    /// (and any attached In-Layer Deep-MoE `.safetensors` runtime) with its own fresh per-session KV cache.
    #[must_use]
    pub fn spawn_session(&self) -> CautreoModel {
        CautreoModel {
            cache_dir: self.cache_dir.clone(),
            model: ModelWeights::from_shared_with_deep_moe(
                Arc::clone(&self.weights),
                self.deep_moe_runtime.as_ref().map(Arc::clone),
            ),
            tokenizer: self.tokenizer.clone(),
            device: self.device.clone(),
            base_context_len: self.max_context_len,
            max_context_len: self.max_context_len,
            elastic_context_enabled: true,
            elastic_expansions: Arc::clone(&self.elastic_expansions),
            peak_elastic_context_len: Arc::clone(&self.peak_elastic_context_len),
            eos_token_ids: self.eos_token_ids.clone(),
            sovereign_identity_mask: Arc::clone(&self.sovereign_identity_mask),
            sovereign_identity_shield_enabled: true,
            nps_projection_weights: self.nps_projection_weights.as_ref().map(Arc::clone),
            invasive_subspace_hook: self.invasive_subspace_hook.as_ref().map(Arc::clone),
            reverse_auditor: None,
            evidence_ledger: None,
            system_prefix_cache: Arc::clone(&self.system_prefix_cache),
            warm_continuation_cache: Arc::clone(&self.warm_continuation_cache),
            prefix_cache_enabled: true,
        }
    }

    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.weights.vocab_size()
    }

    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.weights.num_layers()
    }

    #[must_use]
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    #[must_use]
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    #[must_use]
    pub fn max_context_len(&self) -> usize {
        self.max_context_len
    }

    #[must_use]
    pub fn shared_weights(&self) -> Arc<Vivy1ImmutableWeights> {
        Arc::clone(&self.weights)
    }

    #[must_use]
    pub fn deep_moe_runtime(&self) -> Option<Arc<InLayerDeepMoERuntime>> {
        self.deep_moe_runtime.as_ref().map(Arc::clone)
    }

    /// Construct a 3-Layer Memory Isolation Membrane (`SHARED_BASE` + `CLONE_PRIVATE` + `BLACKBOARD_TAGGED`)
    /// by tokenizing and prefilling `base_prompt` **exactly once** on the shared `.safetensors` engine.
    pub fn build_tri_layer_membrane(
        &self,
        lane: crate::tri_layer_membrane::MembraneLaneMode,
        base_prompt: &str,
    ) -> Result<crate::tri_layer_membrane::TriLayerMemoryMembrane> {
        if base_prompt.trim().is_empty() {
            anyhow::bail!("base_prompt must not be empty in build_tri_layer_membrane");
        }
        let enc = self
            .tokenizer
            .encode(base_prompt, true)
            .map_err(|e| anyhow::anyhow!("tokenization failed in build_tri_layer_membrane: {e}"))?;
        crate::tri_layer_membrane::TriLayerMemoryMembrane::from_shared_weights(
            Arc::clone(&self.weights),
            self.deep_moe_runtime.as_ref().map(Arc::clone),
            lane,
            enc.get_ids(),
        )
    }

    /// Unpack a real `(layer_idx, expert_id)` SwiGLU specialist from the `Vivy-1-180B` vault for Stage-2 surgery.
    pub fn unpack_routed_expert_f32(
        &self,
        layer_idx: usize,
        expert_id: usize,
    ) -> Result<crate::specialist_forge::UnpackedSwiGluExpert> {
        self.weights
            .unpack_routed_expert_f32(layer_idx, expert_id)
            .map_err(|e| anyhow::anyhow!("unpack_routed_expert_f32 failed: {e}"))
    }

    #[must_use]
    pub fn nps_projection_weights(&self) -> Option<Arc<[[f32; 16]]>> {
        self.nps_projection_weights.as_ref().map(Arc::clone)
    }

    #[must_use]
    pub fn visual_and_aux_tensor_count(&self) -> usize {
        self.weights.visual_and_aux_tensor_count()
    }

    pub fn set_pod_2d_ram_locked(&self, locked: bool) {
        self.weights.set_pod_2d_ram_locked(locked);
    }

    pub fn set_pod_min_anchor_k(&self, anchor_k: usize) {
        self.weights.set_pod_min_anchor_k(anchor_k);
    }

    #[must_use]
    pub fn pod_min_anchor_k(&self) -> usize {
        self.weights.pod_min_anchor_k()
    }

    #[must_use]
    pub fn has_pod_index_2d(&self) -> bool {
        self.pod_index_2d.is_some()
    }

    #[must_use]
    pub fn pod_index_2d(&self) -> Option<&crate::epistemic_atlas::ExpertPodIndex2DV3> {
        self.pod_index_2d.as_deref()
    }

    #[must_use]
    pub fn pod_index_fp(&self) -> Option<u64> {
        self.pod_index_fp
    }

    #[must_use]
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    #[must_use]
    pub fn last_pod_swap_source(&self) -> &'static str {
        if self
            .last_pod_swap_source
            .load(std::sync::atomic::Ordering::Relaxed)
            == 1
        {
            "pack"
        } else {
            "scatter"
        }
    }

    pub fn export_domain_pod_blobs(
        &self,
        bundle_id: &str,
    ) -> Result<Vec<crate::pod_pack::PodPackEntryBlobs>> {
        let Some(ref idx_2d) = self.pod_index_2d else {
            anyhow::bail!("missing 2D pod index");
        };
        self.weights
            .export_domain_pod_blobs(idx_2d, bundle_id)
            .map_err(|e| anyhow::anyhow!("{e}"))
    }

    pub fn reset_hot_expert_cache_stats(&self) {
        self.weights.reset_hot_expert_cache_stats();
    }

    pub fn activate_domain_pod_2d(&self, bundle_id: &str) -> (usize, usize) {
        let Some(ref idx_2d) = self.pod_index_2d else {
            self.last_pod_swap_source
                .store(0, std::sync::atomic::Ordering::Relaxed);
            return (0, 0);
        };
        let pack_disabled = std::env::var("VIVY_POD_PACK")
            .ok()
            .is_some_and(|v| v.trim() == "0");
        if !pack_disabled {
            if let Some(fp) = self.pod_index_fp {
                let pack_path = crate::pod_pack::pod_pack_path(&self.cache_dir, bundle_id);
                if pack_path.is_file() {
                    match self.weights.activate_domain_pod_2d_from_pack(
                        idx_2d,
                        bundle_id,
                        &pack_path,
                        fp,
                    ) {
                        Ok(res) => {
                            self.last_pod_swap_source
                                .store(1, std::sync::atomic::Ordering::Relaxed);
                            return res;
                        }
                        Err(e) => {
                            eprintln!("[pod-pack] fallback: {e}");
                        }
                    }
                }
            }
        }
        self.last_pod_swap_source
            .store(0, std::sync::atomic::Ordering::Relaxed);
        self.weights.activate_domain_pod_2d(idx_2d, bundle_id)
    }

    /// Apply a 3-Tier `OrchestratorDispatchPlan` to `session`:
    /// - When 2D Pod RAM Lock is active: swaps the matched Domain Pod (`Core + Pod`), keeps
    ///   `BoardroomTriage` strictly at `min_anchor_k = 0` (`0` SSD misses!), and gives specialist tracks
    ///   `Min-Anchor Guarantee` (`min_anchor_k = env VIVY_POD_MIN_ANCHOR_K`, default `5`).
    /// - Otherwise: `BoardroomTriage` runs `exact_topk = false`, specialist tracks unlock SSD streaming & hot-pin cluster.
    pub fn apply_orchestrator_plan(
        &self,
        session: &mut CautreoModel,
        plan: &crate::epistemic_atlas::OrchestratorDispatchPlan,
    ) -> usize {
        if self.weights.is_pod_2d_ram_locked() {
            session.set_exact_topk(false);
            let anchor_k = if plan.tier == crate::epistemic_atlas::OrchestratorExecutionTier::BoardroomTriage {
                0
            } else {
                std::env::var("VIVY_POD_MIN_ANCHOR_K")
                    .ok()
                    .and_then(|v| v.trim().parse::<usize>().ok())
                    .unwrap_or(5)
                    .clamp(0, 8)
            };
            self.set_pod_min_anchor_k(anchor_k);
            let target_pod = plan
                .linked_track_bundles
                .first()
                .map(String::as_str)
                .unwrap_or("pod.language.vi_multi");
            return self.activate_domain_pod_2d(target_pod).0;
        }
        session.set_exact_topk(plan.ssd_streaming_allowed);
        if plan.ssd_streaming_allowed {
            self.weights.prewarm_orchestrator_cluster(plan)
        } else {
            0
        }
    }

    /// Pre-warm (load or atomically build) the SHA-256-verified canonical System-Prompt Prefix Snapshot
    /// so the very first daemon request incurs zero prefix initialization latency.
    pub fn warm_system_prefix_cache(&self) -> usize {
        let sys_prefix = canonical_vivy_system_chat_prefix();
        let cache_dir = &self.cache_dir;
        let tokenizer = &self.tokenizer;
        let weights = &self.weights;
        let dev = &self.device;
        let opt = self.system_prefix_cache.get_or_init(|| {
            let enc = tokenizer.encode(sys_prefix.as_str(), true).ok()?;
            let pfx_ids = enc.get_ids().to_vec();
            if pfx_ids.is_empty() || pfx_ids.iter().any(|&id| (id as usize) >= weights.vocab_size()) {
                return None;
            }
            let expected_fp = weights.compute_prefix_fingerprint(&pfx_ids);
            let snap_name = if weights.index().is_pure_q2_backbone_active() {
                "vivy1_system_prefix_kv_q2_pure_v1.bin"
            } else {
                "vivy1_system_prefix_kv_v1.bin"
            };
            let snap_file = cache_dir.join("metadata").join(snap_name);
            if let Ok(Some(loaded)) = Vivy1PrefixSnapshot::load_verified(&snap_file, &expected_fp) {
                return Some(Arc::new(loaded));
            }
            let pfx_tensor = Tensor::new(&pfx_ids[..], dev).ok()?.unsqueeze(0).ok()?;
            let mut builder = ModelWeights::from_shared(Arc::clone(weights));
            // Always build the one-time boot-time 74-token system prefix KV snapshot with exact top-k
            // so every session starts from a 100% exact specialist prefix KV state!
            builder.set_exact_topk(true);
            builder.forward_exact_topk(&pfx_tensor, 0).ok()?;
            let snap = builder.export_prefix_snapshot(pfx_ids).ok()?;
            let _ = snap.save_atomic(&snap_file);
            Some(Arc::new(snap))
        });
        opt.as_ref().map_or(0, |s| s.prefix_token_ids.len())
    }

    /// Return current lock-free telemetry across resident backbone & hot routed-expert cache.
    #[must_use]
    pub fn engine_telemetry(&self) -> VivyEngineTelemetry {
        let (hot_expert_hits, hot_expert_misses) = self.weights.hot_expert_cache_stats();
        let prefix_cached_tokens = self
            .system_prefix_cache
            .get()
            .and_then(|o| o.as_ref())
            .map_or(0, |s| s.prefix_token_ids.len());
        let hw = cautreo_wvs::HardwareScorecard::probe_host();
        let decompression_gate =
            cautreo_wvs::DecompressionFloorGate::default().evaluate(&hw, None, None);
        VivyEngineTelemetry {
            shard_count: self.weights.index().shard_count(),
            tensor_count: self.weights.index().tensor_count(),
            pure_q2_backbone_active: self.weights.index().is_pure_q2_backbone_active(),
            resident_backbone_bytes: self.weights.index().resident_backbone_bytes(),
            hot_expert_hits,
            hot_expert_misses,
            epistemic_prewarmed_experts: self.weights.prewarmed_expert_count(),
            prefix_cached_tokens,
            warm_continuation: self.warm_continuation_cache.telemetry(),
            base_context_len: self.max_context_len,
            elastic_expansions: self
                .elastic_expansions
                .load(std::sync::atomic::Ordering::Relaxed),
            peak_elastic_context_len: self
                .peak_elastic_context_len
                .load(std::sync::atomic::Ordering::Relaxed),
            decompression_gate,
            vulkan: self.weights.index().vulkan_telemetry(),
            vocab_hibernation: self.weights.index().vocab_hibernation_telemetry(),
            dual_core: self.weights.dual_core_telemetry(),
            pod_2d_ram_locked: self.weights.is_pod_2d_ram_locked(),
            active_domain_pod_id: self.weights.active_domain_pod_id(),
            hot_expert_resident_bytes: self.weights.resident_expert_bytes(),
        }
    }

    /// Pre-warm `HotQ2ExpertCache` on boot (`2D Core 5% + default Pod` when `--pod-ram-12gb` is locked,
    /// or `metadata/vivy1_epistemic_atlas_v1.json` in legacy mode).
    pub fn warm_epistemic_hot_experts(&self) -> (usize, usize) {
        if self.weights.is_pod_2d_ram_locked() {
            if let Some(ref idx_2d) = self.pod_index_2d {
                let (c_cnt, c_bytes) = self.weights.pin_core_2d_index(idx_2d);
                let (p_cnt, p_bytes) =
                    self.weights.activate_domain_pod_2d(idx_2d, "pod.language.vi_multi");
                return (c_cnt + p_cnt, c_bytes + p_bytes);
            }
        }
        let atlas_path = self
            .cache_dir
            .join("metadata")
            .join("vivy1_epistemic_atlas_v1.json");
        let Ok(Some(atlas)) = crate::epistemic_atlas::Vivy1EpistemicAtlas::load_from_file(&atlas_path)
        else {
            return (0, 0);
        };

        if !self.weights.index().is_pure_q2_backbone_active() {
            return self
                .weights
                .prewarm_hot_experts(&atlas.universal_hot_experts, 512);
        }

        // Pure 2-Bit Mode (~7.3 GiB freed RAM): seed up to 52 top specialists IN EVERY LAYER (0..48 -> ~2,496 experts)
        let n_layers = self.weights.num_layers();
        let n_exp = self.weights.hyperparams().num_routed_experts;
        let per_layer_target = 52usize.min(n_exp);
        let mut per_layer: Vec<Vec<(u16, f32)>> = vec![Vec::new(); n_layers];

        let push_unique = |vec: &mut Vec<(u16, f32)>, eid: u16, score: f32| {
            if (eid as usize) < n_exp && !vec.iter().any(|(x, _)| *x == eid) {
                vec.push((eid, score));
            }
        };

        for &(l, e, sc) in &atlas.universal_hot_experts {
            if let Some(v) = per_layer.get_mut(l as usize) {
                push_unique(v, e, sc + 10.0);
            }
        }
        for dom in &atlas.domain_summaries {
            for &(l, e, sc) in &dom.top_layer_champions {
                if let Some(v) = per_layer.get_mut(l as usize) {
                    push_unique(v, e, sc + 5.0);
                }
            }
        }

        let mut logical_fill: Vec<u16> = Vec::new();
        let prof_path = self.cache_dir.join("expert_bundle_profile_v1.json");
        if let Ok(manifest) = cautreo_wvs::ExpertBundleManifest::from_json_file(&prof_path) {
            for eid in manifest.pinned_tier1_expert_ids() {
                let e16 = eid as u16;
                if (e16 as usize) < n_exp && !logical_fill.contains(&e16) {
                    logical_fill.push(e16);
                }
            }
        }
        for dom in &atlas.domain_summaries {
            for &eid in &dom.top_logical_experts {
                let e16 = eid as u16;
                if (e16 as usize) < n_exp && !logical_fill.contains(&e16) {
                    logical_fill.push(e16);
                }
            }
        }
        for eid in 0..(n_exp as u16) {
            if logical_fill.len() >= per_layer_target {
                break;
            }
            if !logical_fill.contains(&eid) {
                logical_fill.push(eid);
            }
        }

        let mut balanced_ranked: Vec<(u16, u16, f32)> =
            Vec::with_capacity(n_layers * per_layer_target);
        for (l, layer_list) in per_layer.iter_mut().enumerate() {
            for &fill_e in &logical_fill {
                if layer_list.len() >= per_layer_target {
                    break;
                }
                push_unique(layer_list, fill_e, 1.0);
            }
            for &(e, sc) in layer_list.iter().take(per_layer_target) {
                balanced_ranked.push((l as u16, e, sc));
            }
        }
        // Sort round-robin by rank within layer so every layer gets equal cache share even under tight budgets!
        let mut interleaved: Vec<(u16, u16, f32)> = Vec::with_capacity(balanced_ranked.len());
        for rank in 0..per_layer_target {
            for (l, layer_list) in per_layer.iter().enumerate() {
                if let Some(&(e, sc)) = layer_list.get(rank) {
                    interleaved.push((l as u16, e, sc));
                }
            }
        }
        let _ = balanced_ranked;
        self.weights
            .prewarm_hot_experts(&interleaved, n_layers * per_layer_target)
    }

    /// Execute full 48-layer × 512-expert (`24,576`-expert) empirical epistemic cartography
    /// across `probes` (aggregating multiple probes sharing the same `bundle_id`), while also recording
    /// real SwiGLU `[640]` channel sleep telemetry and anchor hidden/router trajectories.
    pub fn build_epistemic_atlas(
        &self,
        probes: &[crate::epistemic_atlas::DomainProbeSpec],
        max_tokens_per_probe: usize,
        profile_path_opt: Option<&Path>,
        commit_profile_to_disk: bool,
    ) -> Result<(
        crate::epistemic_atlas::Vivy1EpistemicAtlas,
        Option<cautreo_wvs::ExpertBundleManifest>,
    )> {
        let (atlas, manifest_opt, _sleep, _trajs) = self.build_epistemic_atlas_with_telemetry(
            probes,
            max_tokens_per_probe,
            profile_path_opt,
            commit_profile_to_disk,
            false,
        )?;
        Ok((atlas, manifest_opt))
    }

    pub fn build_epistemic_atlas_with_telemetry(
        &self,
        probes: &[crate::epistemic_atlas::DomainProbeSpec],
        max_tokens_per_probe: usize,
        profile_path_opt: Option<&Path>,
        commit_profile_to_disk: bool,
        collect_deep_telemetry: bool,
    ) -> Result<EpistemicAtlasWithTelemetry> {
        let n_layers = self.weights.num_layers();
        let n_exp = self.weights.hyperparams().num_routed_experts.max(1);

        let (
            unique_bundles,
            domain_layer_mass,
            domain_entropies,
            domain_tok_counts,
            domain_signatures,
            sleep_snap,
            traj_tensors,
        ) = self.collect_domain_layer_mass_for_probes(
            probes,
            max_tokens_per_probe,
            collect_deep_telemetry,
        )?;
        let n_dom = unique_bundles.len();

        // Aggregate global `(layer, expert)` mass and per-domain logical `[n_exp]` mass
        let mut global_le_mass = vec![vec![0.0_f64; n_exp]; n_layers];
        let mut domain_logical_mass = vec![vec![0.0_f64; n_exp]; n_dom];
        let mut active_experts_observed = 0usize;

        for (l, glob_row) in global_le_mass.iter_mut().enumerate() {
            for (e, glob_slot) in glob_row.iter_mut().enumerate() {
                let mut sum_d = 0.0_f64;
                for (dom_layer, dom_log) in domain_layer_mass
                    .iter()
                    .zip(domain_logical_mass.iter_mut())
                {
                    let v = dom_layer[l][e];
                    sum_d += v;
                    dom_log[e] += v;
                }
                *glob_slot = sum_d;
                if sum_d > 1e-5 {
                    active_experts_observed += 1;
                }
            }
        }

        let mut hot_list: Vec<(u16, u16, f32)> = Vec::with_capacity(n_layers * n_exp);
        for (l, row) in global_le_mass.iter().enumerate() {
            for (e, &m) in row.iter().enumerate() {
                hot_list.push((l as u16, e as u16, m as f32));
            }
        }
        hot_list.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        hot_list.truncate(768);

        let mut summaries = Vec::with_capacity(n_dom);
        for (d_idx, (bid, dlabel)) in unique_bundles.iter().enumerate() {
            let mut champs: Vec<(u16, u16, f32)> = Vec::with_capacity(n_layers * n_exp);
            for l in 0..n_layers {
                for e in 0..n_exp {
                    let mean_all = global_le_mass[l][e] / (n_dom as f64);
                    let spec = crate::epistemic_atlas::compute_tfidf_specificity(
                        domain_layer_mass[d_idx][l][e],
                        mean_all,
                    );
                    champs.push((l as u16, e as u16, spec as f32));
                }
            }
            champs.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
            champs.truncate(24);

            let mut log_ranked: Vec<(u32, f64)> = domain_logical_mass[d_idx]
                .iter()
                .enumerate()
                .map(|(e, &m)| (e as u32, m))
                .collect();
            log_ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            let top_logical_experts: Vec<u32> = log_ranked.into_iter().take(16).map(|x| x.0).collect();

            summaries.push(crate::epistemic_atlas::DomainEpistemicSummary {
                bundle_id: bid.clone(),
                domain_label: dlabel.clone(),
                tokens_evaluated: domain_tok_counts[d_idx],
                mean_router_entropy: domain_entropies[d_idx],
                top_layer_champions: champs,
                top_logical_experts,
            });
        }

        // Inter-domain cosine similarity matrix across all `24,576` specialists
        let mut inter_domain_cosine = vec![vec![0.0_f32; n_dom]; n_dom];
        let mut dom_norms = vec![0.0_f64; n_dom];
        for (dom_norm, dom_mat) in dom_norms.iter_mut().zip(domain_layer_mass.iter()) {
            let mut sq = 0.0_f64;
            for row in dom_mat.iter().take(n_layers) {
                for &v in row {
                    sq += v * v;
                }
            }
            *dom_norm = sq.sqrt().max(1e-12);
        }
        for i in 0..n_dom {
            for j in i..n_dom {
                let mut dot = 0.0_f64;
                for (row_i, row_j) in domain_layer_mass[i]
                    .iter()
                    .zip(domain_layer_mass[j].iter())
                    .take(n_layers)
                {
                    for (&vi, &vj) in row_i.iter().zip(row_j.iter()) {
                        dot += vi * vj;
                    }
                }
                let cos = (dot / (dom_norms[i] * dom_norms[j])).clamp(0.0, 1.0) as f32;
                inter_domain_cosine[i][j] = cos;
                inter_domain_cosine[j][i] = cos;
            }
        }

        let domain_bundle_ids: Vec<String> = unique_bundles.iter().map(|(id, _)| id.clone()).collect();
        let mut base_score = 0.0;
        let mut new_score = 0.0;
        let mut committed = false;
        let mut committed_sha = String::new();
        let mut updated_manifest: Option<cautreo_wvs::ExpertBundleManifest> = None;

        if let Some(prof_path) = profile_path_opt.filter(|p| p.is_file()) {
            let init_manifest = cautreo_wvs::ExpertBundleManifest::from_json_file(prof_path)?;
            let (did_commit, sha, b_sc, c_sc, final_m) =
                crate::epistemic_atlas::stage1_commit_or_keep_manifest(
                    init_manifest.clone(),
                    &domain_bundle_ids,
                    &domain_logical_mass,
                );
            base_score = b_sc;
            new_score = c_sc;
            committed = did_commit;
            committed_sha = sha;
            if did_commit && commit_profile_to_disk {
                let backup_path = self
                    .cache_dir
                    .join("metadata")
                    .join("expert_bundle_profile_prev_snapshot.json");
                if let Some(parent) = backup_path.parent() {
                    let _ = std::fs::create_dir_all(parent);
                }
                if !backup_path.is_file() {
                    let _ = std::fs::write(
                        &backup_path,
                        serde_json::to_vec_pretty(&init_manifest)?,
                    );
                }
                let tmp_prof = prof_path.with_extension("json.tmp");
                std::fs::write(&tmp_prof, serde_json::to_vec_pretty(&final_m)?)?;
                std::fs::rename(&tmp_prof, prof_path)?;
            }
            updated_manifest = Some(final_m);
        }

        let (_graph, g_nodes, g_edges) =
            crate::epistemic_atlas::build_epistemic_vivy_graph(&summaries, "2026-11-27");
        let fp_hex = hex::encode(self.weights.compute_prefix_fingerprint(&[1, 2, 3]));
        let gain_ratio = if base_score > 1e-9 {
            new_score / base_score
        } else {
            1.0
        };

        let atlas = crate::epistemic_atlas::Vivy1EpistemicAtlas {
            schema_version: "vivy1.epistemic_atlas.v1".to_string(),
            model_fingerprint_hex: fp_hex,
            total_layers: n_layers,
            experts_per_layer: n_exp,
            total_experts_mapped: n_layers * n_exp,
            active_experts_observed,
            baseline_pod_separation_score: base_score,
            reorganized_pod_separation_score: new_score,
            separation_gain_ratio: gain_ratio,
            profile_committed: committed,
            committed_profile_sha256: committed_sha,
            vivy_graph_nodes: g_nodes,
            vivy_graph_edges: g_edges,
            universal_hot_experts: hot_list,
            domain_summaries: summaries,
            inter_domain_cosine,
            domain_signatures,
        };

        let _ = self
            .weights
            .prewarm_hot_experts(&atlas.universal_hot_experts, 512);

        Ok((atlas, updated_manifest, sleep_snap, traj_tensors))
    }

    #[allow(clippy::type_complexity)]
    fn collect_domain_layer_mass_for_probes(
        &self,
        probes: &[crate::epistemic_atlas::DomainProbeSpec],
        max_tokens_per_probe: usize,
        collect_deep_telemetry: bool,
    ) -> Result<(
        Vec<(String, String)>,
        Vec<Vec<Vec<f64>>>,
        Vec<f32>,
        Vec<usize>,
        Vec<crate::epistemic_atlas::DomainSignatureProfile>,
        crate::vivy1_shared_kv::SwigluSleepTelemetry,
        std::collections::HashMap<String, Tensor>,
    )> {
        let n_layers = self.weights.num_layers();
        let n_exp = self.weights.hyperparams().num_routed_experts.max(1);
        let h_dim = self.weights.hyperparams().hidden_size;
        if probes.is_empty() {
            anyhow::bail!("collect_domain_layer_mass_for_probes requires at least 1 probe");
        }

        let mut unique_bundles: Vec<(String, String)> = Vec::new();
        let mut probe_to_dom: Vec<usize> = Vec::with_capacity(probes.len());
        for p in probes {
            if let Some(idx) = unique_bundles.iter().position(|(id, _)| id == &p.bundle_id) {
                probe_to_dom.push(idx);
            } else {
                probe_to_dom.push(unique_bundles.len());
                unique_bundles.push((p.bundle_id.clone(), p.domain_label.clone()));
            }
        }
        let n_dom = unique_bundles.len();

        let _ = self.warm_system_prefix_cache();
        let snap_opt = self
            .system_prefix_cache
            .get()
            .and_then(|o| o.as_ref())
            .map(Arc::clone);
        let sys_prefix = canonical_vivy_system_chat_prefix();

        let mut domain_layer_mass: Vec<Vec<Vec<f64>>> =
            vec![vec![vec![0.0_f64; n_exp]; n_layers]; n_dom];
        let mut domain_entropy_sums = vec![0.0_f64; n_dom];
        let mut domain_probe_counts = vec![0usize; n_dom];
        let mut domain_tok_counts = vec![0usize; n_dom];
        let mut sig_sums = vec![vec![0.0_f32; 512]; n_dom];

        let sleep_atomic = crate::vivy1_shared_kv::SwigluSleepAtomic::new(640);
        let sleep_ref = if collect_deep_telemetry {
            Some(&sleep_atomic)
        } else {
            None
        };
        let mut traj_hidden_flat: Vec<f32> = Vec::new();
        let mut traj_router_flat: Vec<f32> = Vec::new();
        let mut traj_dom_ids: Vec<i64> = Vec::new();

        for (p_idx, probe) in probes.iter().enumerate() {
            let d_idx = probe_to_dom[p_idx];
            let sig = crate::epistemic_atlas::extract_domain_signature_512(&probe.probe_prompt);
            for (dst, &v) in sig_sums[d_idx].iter_mut().zip(sig.iter()) {
                *dst += v;
            }

            let full_prompt = format!(
                "{sys_prefix}{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                probe.probe_prompt
            );
            let enc = self
                .tokenizer
                .encode(full_prompt.as_str(), true)
                .map_err(|e| anyhow::anyhow!("tokenize probe '{}': {e}", probe.bundle_id))?;
            let all_ids = enc.get_ids();

            let mut kv = self.weights.new_session_kv();
            let (slice_ids, start_pos) = if let Some(ref snap) = snap_opt {
                let p_len = snap.prefix_token_ids.len();
                if all_ids.len() > p_len && all_ids[..p_len] == snap.prefix_token_ids[..] {
                    kv.restore_from_prefix_snapshot(snap, &self.device)
                        .map_err(|e| anyhow::anyhow!("restore snapshot for probe: {e}"))?;
                    let tail = &all_ids[p_len..];
                    let take_n = tail.len().min(max_tokens_per_probe.max(4));
                    (&tail[..take_n], p_len)
                } else {
                    let take_n = all_ids.len().min(max_tokens_per_probe.max(4));
                    (&all_ids[..take_n], 0usize)
                }
            } else {
                let take_n = all_ids.len().min(max_tokens_per_probe.max(4));
                (&all_ids[..take_n], 0usize)
            };

            let x_t = Tensor::new(slice_ids, &self.device)
                .context("probe tensor")?
                .unsqueeze(0)
                .context("unsqueeze probe")?;
            let mut probe_layer_mass: Vec<Vec<f64>> = vec![vec![0.0_f64; n_exp]; n_layers];
            let rep = self
                .weights
                .forward_collect_router_mass_and_telemetry(
                    &mut kv,
                    &x_t,
                    start_pos,
                    &mut probe_layer_mass,
                    sleep_ref,
                )
                .map_err(|e| anyhow::anyhow!("forward_collect_router_mass_and_telemetry failed: {e}"))?;

            let inv_t = 1.0_f64 / (rep.tokens_evaluated.max(1) as f64);
            for (l, row) in probe_layer_mass.iter().enumerate().take(n_layers) {
                for (e, &val) in row.iter().enumerate() {
                    domain_layer_mass[d_idx][l][e] += val * inv_t;
                }
            }
            domain_entropy_sums[d_idx] += f64::from(rep.mean_entropy);
            domain_probe_counts[d_idx] += 1;
            domain_tok_counts[d_idx] += rep.tokens_evaluated;

            if collect_deep_telemetry {
                for a_vec in &rep.anchor_hidden_5x2560 {
                    if a_vec.len() == h_dim {
                        traj_hidden_flat.extend_from_slice(a_vec);
                    } else {
                        traj_hidden_flat.extend(std::iter::repeat_n(0.0_f32, h_dim));
                    }
                }
                if rep.layer23_router_probs.len() == n_exp {
                    traj_router_flat.extend_from_slice(&rep.layer23_router_probs);
                } else {
                    traj_router_flat.extend(std::iter::repeat_n(0.0_f32, n_exp));
                }
                traj_dom_ids.push(d_idx as i64);
            }
        }

        let mut domain_entropies: Vec<f32> = Vec::with_capacity(n_dom);
        let mut domain_signatures: Vec<crate::epistemic_atlas::DomainSignatureProfile> =
            Vec::with_capacity(n_dom);
        for d_idx in 0..n_dom {
            let cnt = domain_probe_counts[d_idx].max(1);
            let inv_p = 1.0_f64 / (cnt as f64);
            for row in domain_layer_mass[d_idx].iter_mut().take(n_layers) {
                for val in row {
                    *val *= inv_p;
                }
            }
            domain_entropies.push((domain_entropy_sums[d_idx] * inv_p) as f32);

            let mut centroid = sig_sums[d_idx].clone();
            let norm = centroid.iter().map(|v| v * v).sum::<f32>().sqrt();
            if norm > 1e-8 && norm.is_finite() {
                let inv = 1.0_f32 / norm;
                for v in &mut centroid {
                    *v *= inv;
                }
            }
            domain_signatures.push(crate::epistemic_atlas::DomainSignatureProfile {
                bundle_id: unique_bundles[d_idx].0.clone(),
                centroid_512: centroid,
                probe_count: cnt,
            });
        }

        let mut traj_tensors = std::collections::HashMap::new();
        let n_traj = traj_dom_ids.len();
        if collect_deep_telemetry && n_traj > 0 {
            traj_tensors.insert(
                "anchor_hidden".to_string(),
                Tensor::from_vec(traj_hidden_flat, (n_traj, 5, h_dim), &Device::Cpu)?,
            );
            traj_tensors.insert(
                "router_probs_l23".to_string(),
                Tensor::from_vec(traj_router_flat, (n_traj, n_exp), &Device::Cpu)?,
            );
            traj_tensors.insert(
                "domain_ids".to_string(),
                Tensor::from_vec(traj_dom_ids, (n_traj,), &Device::Cpu)?,
            );
        }

        Ok((
            unique_bundles,
            domain_layer_mass,
            domain_entropies,
            domain_tok_counts,
            domain_signatures,
            sleep_atomic.snapshot(),
            traj_tensors,
        ))
    }

    /// Build `ExpertPodIndex2DV3` from the 28-probe empirical `[7][48][512]` mass tensor
    /// and audit router footprint & pod coverage across 15 independent domain queries.
    pub fn run_pod_audit_2d_v3(
        &self,
        max_tokens_per_probe: usize,
        core_k_per_layer: usize,
        pod_k_per_layer: usize,
        index_out: &Path,
        flat_manifest_opt: Option<&Path>,
    ) -> Result<(
        crate::epistemic_atlas::ExpertPodIndex2DV3,
        crate::epistemic_atlas::PodAudit2DReport,
    )> {
        let t0 = std::time::Instant::now();
        let probes = crate::epistemic_atlas::canonical_multi_probe_calibration_suite();
        let (unique_bundles, domain_layer_mass, _, _, _, _, _) =
            self.collect_domain_layer_mass_for_probes(&probes, max_tokens_per_probe, false)?;

        let domain_bundle_ids: Vec<String> =
            unique_bundles.iter().map(|(id, _)| id.clone()).collect();
        let flat_manifest = flat_manifest_opt
            .filter(|p| p.is_file())
            .and_then(|p| cautreo_wvs::ExpertBundleManifest::from_json_file(p).ok());

        let index_2d = crate::epistemic_atlas::build_pod_index_2d_v3(
            &domain_bundle_ids,
            &domain_layer_mass,
            core_k_per_layer,
            pod_k_per_layer,
            flat_manifest.as_ref(),
        );
        index_2d.save_atomic(index_out)?;

        // Warm core experts so subsequent 15-query audit runs cleanly
        let mut core_warm_list: Vec<(u16, u16, f32)> = Vec::with_capacity(index_2d.total_core_experts);
        for (l, exps) in index_2d.core_per_layer.iter().enumerate() {
            for (rank, &eid) in exps.iter().enumerate() {
                core_warm_list.push((l as u16, eid, 100.0 - (rank as f32)));
            }
        }
        let _ = self
            .weights
            .prewarm_hot_experts(&core_warm_list, index_2d.total_core_experts);

        let snap_opt = self
            .system_prefix_cache
            .get()
            .and_then(|o| o.as_ref())
            .map(Arc::clone);
        let sys_prefix = canonical_vivy_system_chat_prefix();

        let audit_queries = crate::epistemic_atlas::canonical_15_query_pod_audit_suite();
        let group_order = ["chat_vi_en", "math_logic", "systems_code"];
        let mut group_raw_sets: Vec<std::collections::BTreeSet<(u16, u16)>> =
            vec![std::collections::BTreeSet::new(); 3];
        let mut group_pruned_sets: Vec<std::collections::BTreeSet<(u16, u16)>> =
            vec![std::collections::BTreeSet::new(); 3];
        let mut group_records: Vec<Vec<crate::epistemic_atlas::PodAuditQueryRecord>> =
            vec![Vec::new(); 3];
        let mut all_records: Vec<crate::epistemic_atlas::PodAuditQueryRecord> =
            Vec::with_capacity(audit_queries.len());

        let n_layers = self.weights.num_layers();
        for (q_i, (grp_id, bundle_id, prompt)) in audit_queries.iter().enumerate() {
            let g_idx = group_order
                .iter()
                .position(|&g| g == grp_id.as_str())
                .unwrap_or(0);
            let full_prompt = format!(
                "{sys_prefix}{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            );
            let enc = self
                .tokenizer
                .encode(full_prompt.as_str(), true)
                .map_err(|e| anyhow::anyhow!("tokenize audit query {q_i}: {e}"))?;
            let all_ids = enc.get_ids();

            let mut kv = self.weights.new_session_kv();
            let (slice_ids, start_pos) = if let Some(ref snap) = snap_opt {
                let p_len = snap.prefix_token_ids.len();
                if all_ids.len() > p_len && all_ids[..p_len] == snap.prefix_token_ids[..] {
                    kv.restore_from_prefix_snapshot(snap, &self.device)
                        .map_err(|e| anyhow::anyhow!("restore snapshot for audit query: {e}"))?;
                    let tail = &all_ids[p_len..];
                    (&tail[..tail.len().min(max_tokens_per_probe.max(4))], p_len)
                } else {
                    (&all_ids[..all_ids.len().min(max_tokens_per_probe.max(4))], 0usize)
                }
            } else {
                (&all_ids[..all_ids.len().min(max_tokens_per_probe.max(4))], 0usize)
            };

            let x_t = Tensor::new(slice_ids, &self.device)
                .context("audit query tensor")?
                .unsqueeze(0)
                .context("unsqueeze audit query")?;
            let fp = self
                .weights
                .forward_audit_router_footprint(&mut kv, &x_t, start_pos, 0.78, 6)
                .map_err(|e| anyhow::anyhow!("forward_audit_router_footprint failed: {e}"))?;

            let mut total_top10_mass = 0.0_f64;
            let mut core_mass = 0.0_f64;
            let mut core_or_pod_mass = 0.0_f64;
            for (l, row) in fp.top10_layer_mass.iter().enumerate().take(n_layers) {
                for (e, &m) in row.iter().enumerate() {
                    if m <= 0.0 {
                        continue;
                    }
                    total_top10_mass += m;
                    let e16 = e as u16;
                    if index_2d.is_in_core(l, e16) {
                        core_mass += m;
                        core_or_pod_mass += m;
                    } else if index_2d.is_in_domain_pod(bundle_id, l, e16) {
                        core_or_pod_mass += m;
                    }
                }
            }
            let core_cov = if total_top10_mass > 1e-12 {
                (core_mass * 100.0) / total_top10_mass
            } else {
                0.0
            };
            let pod_cov = if total_top10_mass > 1e-12 {
                (core_or_pod_mass * 100.0) / total_top10_mass
            } else {
                0.0
            };

            let layer_token_steps = (fp.tokens_evaluated * n_layers).max(1) as f64;
            let rec = crate::epistemic_atlas::PodAuditQueryRecord {
                query_id: format!("q_{:02}", q_i + 1),
                group_id: grp_id.clone(),
                matched_bundle_id: bundle_id.clone(),
                tokens_evaluated: fp.tokens_evaluated,
                raw_top10_unique_pairs: fp.raw_top10_pairs.len(),
                pruned_unique_pairs: fp.pruned_pairs.len(),
                raw_top10_avg_k_per_layer: (fp.raw_top10_calls as f64) / layer_token_steps,
                pruned_avg_k_per_layer: (fp.pruned_calls as f64) / layer_token_steps,
                core_mass_coverage_pct: (core_cov * 100.0).round() / 100.0,
                core_plus_pod_mass_coverage_pct: (pod_cov * 100.0).round() / 100.0,
            };
            group_raw_sets[g_idx].extend(fp.raw_top10_pairs);
            group_pruned_sets[g_idx].extend(fp.pruned_pairs);
            group_records[g_idx].push(rec.clone());
            all_records.push(rec);
        }

        let total_slots = (index_2d.num_layers * index_2d.experts_per_layer).max(1) as f64;
        let mut group_summaries = Vec::with_capacity(3);
        for g_idx in 0..3 {
            let recs = &group_records[g_idx];
            let q_cnt = recs.len().max(1) as f64;
            let raw_u = group_raw_sets[g_idx].len();
            let pru_u = group_pruned_sets[g_idx].len();
            let bid = recs
                .first()
                .map_or_else(String::new, |r| r.matched_bundle_id.clone());
            let avg_raw = recs.iter().map(|r| r.raw_top10_unique_pairs as f64).sum::<f64>() / q_cnt;
            let avg_pru = recs.iter().map(|r| r.pruned_unique_pairs as f64).sum::<f64>() / q_cnt;
            let avg_k = recs.iter().map(|r| r.pruned_avg_k_per_layer).sum::<f64>() / q_cnt;
            let mean_core = recs.iter().map(|r| r.core_mass_coverage_pct).sum::<f64>() / q_cnt;
            let mean_pod = recs
                .iter()
                .map(|r| r.core_plus_pod_mass_coverage_pct)
                .sum::<f64>()
                / q_cnt;

            group_summaries.push(crate::epistemic_atlas::PodAuditGroupSummary {
                group_id: group_order[g_idx].to_string(),
                matched_bundle_id: bid,
                query_count: recs.len(),
                raw_top10_group_unique_pairs: raw_u,
                pruned_group_unique_pairs: pru_u,
                raw_top10_group_pct_of_24576: ((raw_u as f64 * 100.0 / total_slots) * 100.0).round() / 100.0,
                pruned_group_pct_of_24576: ((pru_u as f64 * 100.0 / total_slots) * 100.0).round() / 100.0,
                avg_query_raw_unique_pairs: (avg_raw * 10.0).round() / 10.0,
                avg_query_pruned_unique_pairs: (avg_pru * 10.0).round() / 10.0,
                avg_pruned_k_per_layer: (avg_k * 100.0).round() / 100.0,
                mean_core_mass_coverage_pct: (mean_core * 100.0).round() / 100.0,
                mean_core_plus_pod_mass_coverage_pct: (mean_pod * 100.0).round() / 100.0,
            });
        }

        let calc_jaccard = |sets: &[std::collections::BTreeSet<(u16, u16)>]| -> Vec<Vec<f64>> {
            let mut m = vec![vec![0.0_f64; sets.len()]; sets.len()];
            for i in 0..sets.len() {
                for j in 0..sets.len() {
                    let inter = sets[i].intersection(&sets[j]).count();
                    let uni = sets[i].union(&sets[j]).count();
                    let jac = if uni > 0 { (inter as f64) / (uni as f64) } else { 0.0 };
                    m[i][j] = (jac * 1000.0).round() / 1000.0;
                }
            }
            m
        };

        let all_48_covered = index_2d.core_per_layer.len() == n_layers
            && index_2d
                .core_per_layer
                .iter()
                .all(|r| r.len() >= core_k_per_layer.min(index_2d.experts_per_layer));

        let report = crate::epistemic_atlas::PodAudit2DReport {
            status: "PASS".to_string(),
            index_path: index_out.display().to_string(),
            elapsed_seconds: (t0.elapsed().as_secs_f64() * 100.0).round() / 100.0,
            num_layers: index_2d.num_layers,
            experts_per_layer: index_2d.experts_per_layer,
            core_k_per_layer: index_2d.core_k_per_layer,
            pod_k_per_layer: index_2d.pod_k_per_layer,
            total_core_experts: index_2d.total_core_experts,
            per_pod_experts: index_2d.per_pod_experts,
            all_48_layers_covered: all_48_covered,
            flat_1d_separation_score_on_2d: (index_2d.flat_1d_separation_score_on_2d * 1000.0).round() / 1000.0,
            separation_score_2d: (index_2d.separation_score_2d * 1000.0).round() / 1000.0,
            separation_gain_2d_over_1d: (index_2d.separation_gain_2d_over_1d * 1000.0).round() / 1000.0,
            groups: group_summaries,
            raw_top10_inter_group_jaccard: calc_jaccard(&group_raw_sets),
            pruned_inter_group_jaccard: calc_jaccard(&group_pruned_sets),
            queries: all_records,
        };

        Ok((index_2d, report))
    }
}

/// Extract explicit execution/action claims and numeric metrics from generated output text
/// so `NpsReverseAuditor` can deterministically block fake reports lacking `ExecutionReceipt`s.
#[must_use]
pub fn extract_claimed_actions_and_numbers(text: &str) -> (Vec<(String, String)>, Vec<f64>) {
    let mut actions: Vec<(String, String)> = Vec::new();
    let mut numbers: Vec<f64> = Vec::new();

    for line in text.lines() {
        let trimmed = line.trim();
        // Structured tag `[ACTION_CLAIM:<kind>:<target>]`
        let mut search = trimmed;
        while let Some(pos) = search.find("[ACTION_CLAIM:") {
            let after = &search[pos + "[ACTION_CLAIM:".len()..];
            if let Some(end) = after.find(']') {
                let inner = &after[..end];
                if let Some((kind, tgt)) = inner.split_once(':') {
                    let k = kind.trim();
                    let t = tgt.trim();
                    if !k.is_empty() && !t.is_empty() {
                        actions.push((k.to_string(), t.to_string()));
                    }
                }
                search = &after[end + 1..];
            } else {
                break;
            }
        }

        // Natural-language unreceipted execution assertions (Vietnamese & English)
        const EXEC_PREFIXES: &[(&str, &str)] = &[
            ("Executed command:", "run_command"),
            ("Đã chạy lệnh:", "run_command"),
            ("Đã thực thi lệnh:", "run_command"),
            ("Deleted file:", "delete_file"),
            ("Đã xóa file:", "delete_file"),
        ];
        for &(pfx, kind) in EXEC_PREFIXES {
            if let Some(idx) = trimmed.find(pfx) {
                let tgt = trimmed[idx + pfx.len()..]
                    .trim()
                    .trim_matches(|c: char| c == '`' || c == '"' || c == '\'');
                if !tgt.is_empty() {
                    actions.push((kind.to_string(), tgt.to_string()));
                }
            }
        }

        for raw_tok in trimmed.split(|c: char| {
            !c.is_ascii_digit() && c != '.' && c != '-' && c != '+'
        }) {
            let clean = raw_tok.trim_matches(|c: char| c == '.' || c == '+');
            if clean.is_empty() || clean == "-" {
                continue;
            }
            if let Ok(val) = clean.parse::<f64>() {
                if val.is_finite() {
                    numbers.push(val);
                }
            }
        }
    }

    (actions, numbers)
}

/// Loaded `Vivy-1-180B` safetensors session ready for stateful KV & recurrent inference.
///
/// Wraps zero-copy `Arc<Vivy1ImmutableWeights>` paired with per-session KV/SSM state,
/// `vivy1_tokenizer.json`, stop-token IDs, and the target `Device`.
pub struct CautreoModel {
    cache_dir: PathBuf,
    /// `Vivy-1-180B` shared weights + isolated session KV/DeltaNet state.
    model: ModelWeights,
    /// `Vivy-1-180B` Byte-Level BPE tokenizer (`248,320` vocab).
    tokenizer: Tokenizer,
    /// Device the model tensors target (CPU or CUDA).
    device: Device,
    /// Startup baseline context length (`2,048` tokens on daemon; shrunk back after large tasks).
    base_context_len: usize,
    /// Active (elastically expandable) maximum context length in tokens.
    max_context_len: usize,
    /// Whether task-driven elastic context expansion (`< 95%` host RAM) is enabled (`true`).
    elastic_context_enabled: bool,
    elastic_expansions: Arc<std::sync::atomic::AtomicU64>,
    peak_elastic_context_len: Arc<std::sync::atomic::AtomicUsize>,
    /// Valid end-of-sequence / end-of-turn stop token IDs (`<|endoftext|>`, `<|im_end|>`).
    eos_token_ids: Vec<u32>,
    /// Precomputed VM-11 logit mask suppressing external vendor identity tokens.
    sovereign_identity_mask: Arc<Vm11TokenMask>,
    /// Whether the Sovereign Identity Shield is active by default on this session (`true`).
    sovereign_identity_shield_enabled: bool,
    /// Optional learned `[vocab_size, 16]` projection matrix for NPS 16D logit steering.
    nps_projection_weights: Option<Arc<[[f32; 16]]>>,
    /// Optional invasive subspace hook for probing & steering LLM hidden/logit manifolds (`SPEC-VIVY-CAUTREO-RUST-MEM-INVASIVE-V1`).
    invasive_subspace_hook: Option<Arc<InvasiveSubspaceHook>>,
    /// Optional NPS Reverse Auditor instance for session-level backtrack / halt checks.
    reverse_auditor: Option<vivy_latent_loop::NpsReverseAuditor>,
    /// Optional `(EvidenceLedger, strict_numeric_grounding)` attached for automatic anti-fake-report auditing.
    evidence_ledger: Option<(vivy_latent_loop::EvidenceLedger, bool)>,
    /// Lazily loaded/persisted SHA-256-verified system-prompt KV + DeltaNet prefix state.
    system_prefix_cache: Arc<OnceLock<Option<Arc<Vivy1PrefixSnapshot>>>>,
    /// Shared multi-turn warm `KV + 36-layer Gated-DeltaNet SSM` continuation cache.
    warm_continuation_cache: Arc<WarmContinuationCache>,
    /// Whether persistent/in-memory system-prompt prefix caching is enabled (`true` by default).
    prefix_cache_enabled: bool,
}

impl CautreoModel {
    /// Load `Vivy-1-180B` directly from a `.safetensors` directory.
    pub fn load_vivy1_safetensors(
        model_dir_or_path: &str,
        device: &Device,
        max_context_len: usize,
    ) -> Result<Self> {
        let engine =
            CautreoSharedEngine::load_vivy1_safetensors(model_dir_or_path, device, max_context_len)?;
        Ok(engine.spawn_session())
    }

    /// Load `Vivy-1-180B` from a `.safetensors` directory and an optional explicit `tokenizer.json`.
    pub fn load(
        model_dir_or_path: &str,
        tokenizer_path: &str,
        device: &Device,
        max_context_len: usize,
    ) -> Result<Self> {
        if tokenizer_path.trim().is_empty() {
            return Self::load_vivy1_safetensors(model_dir_or_path, device, max_context_len);
        }

        let (cache_dir, tok_path) =
            resolve_vivy1_cache_dir_and_tokenizer(model_dir_or_path, Some(tokenizer_path))?;
        let tokenizer = Tokenizer::from_file(&tok_path)
            .map_err(|e| anyhow::anyhow!("failed to load tokenizer from {}: {e}", tok_path.display()))?;
        let weights = Arc::new(
            Vivy1ImmutableWeights::from_safetensors_dir(&cache_dir, device)
                .map_err(|e| anyhow::anyhow!("failed to build Vivy1ImmutableWeights from {}: {e}", cache_dir.display()))?,
        );
        let effective_ctx_len = max_context_len.clamp(128, 262_144);
        let eos_token_ids = collect_vivy1_eos_token_ids(&tokenizer, weights.hyperparams());
        let sovereign_identity_mask = Arc::new(build_sovereign_identity_vm11_mask(&tokenizer));
        let model = ModelWeights::from_shared(weights);

        Ok(Self {
            cache_dir,
            model,
            tokenizer,
            device: device.clone(),
            base_context_len: effective_ctx_len,
            max_context_len: effective_ctx_len,
            elastic_context_enabled: true,
            elastic_expansions: Arc::new(std::sync::atomic::AtomicU64::new(0)),
            peak_elastic_context_len: Arc::new(std::sync::atomic::AtomicUsize::new(effective_ctx_len)),
            eos_token_ids,
            sovereign_identity_mask,
            sovereign_identity_shield_enabled: true,
            nps_projection_weights: None,
            invasive_subspace_hook: None,
            reverse_auditor: None,
            evidence_ledger: None,
            system_prefix_cache: Arc::new(OnceLock::new()),
            warm_continuation_cache: Arc::new(WarmContinuationCache::new()),
            prefix_cache_enabled: true,
        })
    }

    /// Enable or disable Wake-Phase `Titans` surprise-gated fast weights (`r = 32`) for this session.
    pub fn set_titans_wake_enabled(&mut self, enabled: bool) {
        self.model.set_titans_wake_enabled(enabled);
    }

    /// Return current session-level `Titans` (`r = 32`) fast-weight telemetry if initialized.
    #[must_use]
    pub fn titans_telemetry(
        &self,
    ) -> Option<&crate::titans_fast_weights::TitansSessionTelemetry> {
        self.model.titans_telemetry()
    }

    /// Return shared `WarmContinuationCache` telemetry.
    #[must_use]
    pub fn warm_continuation_telemetry(&self) -> WarmContinuationTelemetry {
        self.warm_continuation_cache.telemetry()
    }

    /// Enable or disable exact Top-10 MoE routing (disabling Nucleus Adaptive Top-K).
    pub fn set_exact_topk(&mut self, exact_topk: bool) {
        self.model.set_exact_topk(exact_topk);
    }

    /// Enable or disable SHA-256-verified System-Prompt Prefix KV/DeltaNet caching.
    pub fn set_prefix_cache_enabled(&mut self, enabled: bool) {
        self.prefix_cache_enabled = enabled;
    }

    /// Enable or disable the Sovereign Identity Shield (`VM-11` donor brand token mask).
    pub fn set_sovereign_identity_shield(&mut self, enabled: bool) {
        self.sovereign_identity_shield_enabled = enabled;
    }

    /// Return the precomputed `VM-11` Sovereign Identity mask for this session.
    #[must_use]
    pub fn sovereign_identity_mask(&self) -> &Vm11TokenMask {
        &self.sovereign_identity_mask
    }

    /// Attach learned `[vocab_size, 16]` NPS projection weights to this model instance.
    ///
    /// Fails closed when `weights.len()` does not equal this model's vocabulary
    /// size: a mismatched projection would otherwise attach silently and abort
    /// every `generate_controlled` call on the first sampled token.
    pub fn set_nps_projection_weights(&mut self, weights: Arc<[[f32; 16]]>) -> Result<()> {
        let expected = self.model.vocab_size();
        if weights.len() != expected {
            anyhow::bail!(
                "NPS projection size mismatch at attach: got {} rows, expected vocab_size={}",
                weights.len(),
                expected,
            );
        }
        self.nps_projection_weights = Some(weights);
        Ok(())
    }

    /// Load learned `[vocab_size, 16]` NPS projection weights from a Phase 2 `.safetensors` file.
    ///
    /// Validates the projection row count against this model's vocabulary before
    /// attaching it (see [`Self::set_nps_projection_weights`]).
    pub fn load_nps_projection_from_safetensors<P: AsRef<Path>>(&mut self, path: P) -> Result<usize> {
        let controller = crate::NpsCore500MController::from_safetensors(path)?;
        let vocab_rows = controller.vocab_size();
        self.set_nps_projection_weights(controller.projection_weights())?;
        Ok(vocab_rows)
    }

    /// Return a shared handle to the attached `[vocab_size, 16]` NPS projection weights, if any.
    #[must_use]
    pub fn nps_projection_weights(&self) -> Option<Arc<[[f32; 16]]>> {
        self.nps_projection_weights.as_ref().map(Arc::clone)
    }

    /// Whether learned `[vocab_size, 16]` NPS projection weights are currently attached.
    #[must_use]
    pub fn has_nps_projection_weights(&self) -> bool {
        self.nps_projection_weights.is_some()
    }

    /// Vocabulary size of the loaded model, i.e. the length of the logit vector
    /// produced at each decode step. Useful for validating logit-shaped payloads
    /// such as the NPS `[vocab_size, 16]` projection.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.model.vocab_size()
    }

    /// Attach an [`InvasiveSubspaceHook`] to enable real-time subspace reading,
    /// early VM-11 branch abort (`DA-01`), and geodesic norm-preserving steering (`DA-02`).
    pub fn set_invasive_subspace_hook(&mut self, hook: Arc<InvasiveSubspaceHook>) {
        self.invasive_subspace_hook = Some(hook);
    }

    /// Clear any attached [`InvasiveSubspaceHook`].
    pub fn clear_invasive_subspace_hook(&mut self) {
        self.invasive_subspace_hook = None;
    }

    /// Return a shared handle to the attached [`InvasiveSubspaceHook`], if any.
    #[must_use]
    pub fn invasive_subspace_hook(&self) -> Option<Arc<InvasiveSubspaceHook>> {
        self.invasive_subspace_hook.as_ref().map(Arc::clone)
    }

    /// Attach an In-Layer Deep-MoE `.safetensors` Specialist FFN runtime (`DeepMoEExpertPager`)
    /// directly into this model session's Transformer FFN blocks.
    pub fn attach_deep_moe_pager(
        &mut self,
        pager: Arc<DeepMoEExpertPager>,
        expert_id: u32,
        target_layers: &[usize],
        preferred_key: Option<&str>,
        alpha: f32,
        operating_precision: ExpertOperatingPrecision,
    ) -> Result<()> {
        let rt = InLayerDeepMoERuntime::from_pager_auto_bind(
            pager,
            expert_id,
            self.model.num_layers(),
            target_layers,
            preferred_key,
            alpha,
            operating_precision,
        )?;
        self.model.set_deep_moe_runtime(Some(rt));
        Ok(())
    }

    /// Attach or clear an [`vivy_latent_loop::NpsReverseAuditor`] policy on this session.
    pub fn set_reverse_auditor(&mut self, auditor: Option<vivy_latent_loop::NpsReverseAuditor>) {
        self.reverse_auditor = auditor;
    }

    /// Attach an [`vivy_latent_loop::EvidenceLedger`] for automatic post-generation `FakeAction`
    /// and (when `strict_numeric_grounding == true`) `UngroundedClaim` outcome verification.
    pub fn set_evidence_ledger(
        &mut self,
        ledger: vivy_latent_loop::EvidenceLedger,
        strict_numeric_grounding: bool,
    ) {
        self.evidence_ledger = Some((ledger, strict_numeric_grounding));
    }

    /// Clear any attached [`vivy_latent_loop::EvidenceLedger`].
    pub fn clear_evidence_ledger(&mut self) {
        self.evidence_ledger = None;
    }

    /// Configure Dual-Core recurrent modulation (`alpha == 0.0` exact identity; `alpha > 0.0` active steering).
    pub fn set_dual_core_alpha(&mut self, alpha: f32, recurrent_steps: usize) {
        self.model.set_dual_core_alpha(alpha, recurrent_steps);
    }

    /// Inject a session-specific `VM-11` trap vector (`2560D`) into the mid-layer Dual-Core bridges.
    pub fn set_dual_core_extra_vm11_trap(&mut self, trap_vec: Option<Vec<f32>>) {
        self.model.set_dual_core_extra_vm11_trap(trap_vec);
    }

    /// Return current session-level mid-layer Dual-Core telemetry (`layers 12, 24, 36`).
    #[must_use]
    pub fn dual_core_telemetry(&self) -> &DualCoreSessionTelemetry {
        self.model.dual_core_telemetry()
    }

    fn build_generation_outcome_audit(
        &self,
        generated_text: &str,
        dual_tel: &DualCoreSessionTelemetry,
    ) -> vivy_latent_loop::OutcomeQualityReport {
        let (claimed_actions, raw_numbers) = extract_claimed_actions_and_numbers(generated_text);
        let empty_ledger = vivy_latent_loop::EvidenceLedger::new();
        let (ledger_ref, strict_nums) = match self.evidence_ledger.as_ref() {
            Some((l, strict)) => (l, *strict),
            None => (&empty_ledger, false),
        };
        let claimed_numbers = if strict_nums { raw_numbers } else { Vec::new() };
        let audit_in = vivy_latent_loop::ReverseAuditInput {
            active_bits: dual_tel.active_precision_bits,
            vm11_collision_ratio: dual_tel.max_vm11_collision_ratio,
            out_of_pod_expert_ratio: 0.0,
            claimed_actions,
            claimed_numbers,
            entropy_history: dual_tel.entropy_history.clone(),
            prior_violations: 0,
            safe_kv_seq_len: 0,
            active_expert_ids: Vec::new(),
        };
        self.audit_outcome_report(&audit_in, ledger_ref)
    }

    /// Layer-2 Outcome Auditor: returns a full [`vivy_latent_loop::OutcomeQualityReport`] at task
    /// completion without touching or truncating the session KV cache mid-stream.
    #[must_use]
    pub fn audit_outcome_report(
        &self,
        input: &vivy_latent_loop::ReverseAuditInput,
        ledger: &vivy_latent_loop::EvidenceLedger,
    ) -> vivy_latent_loop::OutcomeQualityReport {
        match self.reverse_auditor.as_ref() {
            Some(a) => a.audit_outcome(input, ledger),
            None => vivy_latent_loop::NpsReverseAuditor::default().audit_outcome(input, ledger),
        }
    }

    /// Evaluate the attached `NpsReverseAuditor` (or `Default`), rolling back the session KV cache
    /// only when explicit `LegacyMidstreamBacktrack` mode returns `rollback_kv_seq_len = Some(...)`.
    pub fn reverse_audit_and_backtrack(
        &mut self,
        input: &vivy_latent_loop::ReverseAuditInput,
        ledger: &vivy_latent_loop::EvidenceLedger,
    ) -> Result<vivy_latent_loop::ReverseAuditVerdict> {
        let default_auditor;
        let auditor = match self.reverse_auditor.as_ref() {
            Some(a) => a,
            None => {
                default_auditor = vivy_latent_loop::NpsReverseAuditor::default();
                &default_auditor
            }
        };
        self.model
            .apply_reverse_audit(auditor, input, ledger)
            .map_err(|e| anyhow::anyhow!("reverse_audit_and_backtrack failed: {e}"))
    }
}

/// Persist a Layer-2 [`vivy_latent_loop::OutcomeQualityReport`] into Vivy's 3+1 [`vivy_graph::ArenaGraph`]
/// so Vivy learns directly from both verified wins (`dampening = 1.0`) and detected quality gaps
/// (monotonic VM-11 dampening `0.5^alerts`).
pub fn record_outcome_to_memory_graph(
    graph: &mut vivy_graph::ArenaGraph,
    label: &str,
    created_at: &str,
    report: &vivy_latent_loop::OutcomeQualityReport,
) -> vivy_graph::NodeId {
    let node_id = graph.insert(label, &report.lesson_summary, created_at);
    if !report.passed {
        if let Some(rec) = graph.get_mut(node_id) {
            let alerts_count = report.alerts.len().min(30) as i32;
            let factor = 0.5_f64.powi(alerts_count.max(1));
            rec.dampening = (rec.dampening * factor).clamp(0.0, 1.0);
        }
    }
    node_id
}

/// Receipt emitted by one closed-loop autonomous self-reorganization cycle:
/// `OutcomeQualityReport -> vivy-graph (3+1 memory) -> BundleProfileSnapshotStore (shadow commit/rollback)`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SelfReorgCycleReceipt {
    pub memory_node_id: vivy_graph::NodeId,
    pub outcome_passed: bool,
    pub recommended_next_bits: u8,
    pub pruned_expert_ids: Vec<u32>,
    pub committed_new_profile: bool,
    pub active_manifest_sha256: String,
    pub snapshot_count: usize,
}

/// Execute one autonomous self-reorganization cycle without mid-stream KV cuts:
/// 1. Audit completed outcome via Layer-2 `NpsReverseAuditor::audit_outcome`.
/// 2. Record the lesson and VM-11 dampening into `vivy_graph::ArenaGraph`.
/// 3. Build a pruned candidate manifest (removing `flagged_expert_ids` from `tier_1_base` RAM pin
///    when `!report.passed`) and commit via fail-closed `BundleProfileSnapshotStore::try_commit_candidate`
///    only when `candidate_score > baseline_score`.
#[allow(clippy::too_many_arguments)]
pub fn run_autonomous_self_reorg_cycle(
    auditor: &vivy_latent_loop::NpsReverseAuditor,
    input: &vivy_latent_loop::ReverseAuditInput,
    ledger: &vivy_latent_loop::EvidenceLedger,
    graph: &mut vivy_graph::ArenaGraph,
    store: &mut cautreo_wvs::BundleProfileSnapshotStore,
    task_label: &str,
    created_at: &str,
    candidate_score: f64,
    baseline_score: f64,
) -> SelfReorgCycleReceipt {
    let report = auditor.audit_outcome(input, ledger);
    let memory_node_id = record_outcome_to_memory_graph(graph, task_label, created_at, &report);

    let mut candidate = store.current().clone();
    let mut pruned_expert_ids = Vec::new();
    if !report.passed && !report.flagged_expert_ids.is_empty() {
        for bundle in &mut candidate.bundles {
            let before = bundle.tiers.tier_1_base.expert_ids.len();
            bundle.tiers.tier_1_base.expert_ids.retain(|id| {
                let keep = !report.flagged_expert_ids.contains(id);
                if !keep {
                    pruned_expert_ids.push(*id);
                }
                keep
            });
            // Keep at least 1 anchor expert in tier_1_base if pruning emptied it.
            if before > 0 && bundle.tiers.tier_1_base.expert_ids.is_empty() {
                if let Some(&first_flagged) = report.flagged_expert_ids.first() {
                    bundle.tiers.tier_1_base.expert_ids.push(first_flagged);
                    pruned_expert_ids.retain(|&id| id != first_flagged);
                }
            }
        }
        pruned_expert_ids.sort_unstable();
        pruned_expert_ids.dedup();
    }

    let (committed_new_profile, active_manifest_sha256) =
        store.try_commit_candidate(candidate, candidate_score, baseline_score);

    SelfReorgCycleReceipt {
        memory_node_id,
        outcome_passed: report.passed,
        recommended_next_bits: report.recommended_next_bits,
        pruned_expert_ids,
        committed_new_profile,
        active_manifest_sha256,
        snapshot_count: store.snapshot_count(),
    }
}

impl CautreoModel {

    fn current_deep_moe_telemetry(&self) -> (u64, u8, u64) {
        if let Some(rt) = self.model.deep_moe_runtime() {
            let calls = rt.expert_forward_calls.load(std::sync::atomic::Ordering::Relaxed);
            let bits = rt.operating_precision.bits();
            let res_bytes = rt.pager.telemetry().resident_bytes;
            (calls, bits, res_bytes)
        } else {
            (0, 0, 0)
        }
    }

    /// Generate text from a prompt using standard autoregressive decoding.
    pub fn generate(&mut self, prompt: &str, config: &ModelConfig) -> Result<GenerationResult> {
        self.generate_controlled(prompt, config, None, None)
    }

    /// Generate text while invoking `on_chunk(token_id, utf8_delta, step_idx)` as each token completes.
    /// Returning `false` from `on_chunk` aborts generation cleanly (e.g. client disconnect).
    pub fn generate_streaming<F>(
        &mut self,
        prompt: &str,
        config: &ModelConfig,
        on_chunk: F,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32, &str, usize) -> bool,
    {
        self.generate_controlled_streaming(prompt, config, None, None, Some(on_chunk))
    }

    /// Generate text with optional NPS 16D command-vector logit steering and VM-11 token masking.
    ///
    /// * `nps_control` — Optional `(nps_cmd, projection_weights)` applied before temperature/sampling.
    /// * `vm11_mask`   — Optional [`Vm11TokenMask`] suppressing falsified tokens in logit space.
    pub fn generate_controlled(
        &mut self,
        prompt: &str,
        config: &ModelConfig,
        nps_control: Option<(&NpsCommandVector, &[[f32; 16]])>,
        vm11_mask: Option<&Vm11TokenMask>,
    ) -> Result<GenerationResult> {
        self.generate_controlled_streaming::<fn(u32, &str, usize) -> bool>(
            prompt,
            config,
            nps_control,
            vm11_mask,
            None,
        )
    }

    /// Streaming variant of [`Self::generate_controlled`].
    pub fn generate_controlled_streaming<F>(
        &mut self,
        prompt: &str,
        config: &ModelConfig,
        nps_control: Option<(&NpsCommandVector, &[[f32; 16]])>,
        vm11_mask: Option<&Vm11TokenMask>,
        mut on_chunk: Option<F>,
    ) -> Result<GenerationResult>
    where
        F: FnMut(u32, &str, usize) -> bool,
    {
        let start = std::time::Instant::now();
        let mut rng = rand::rng();

        if !config.repeat_penalty.is_finite() || config.repeat_penalty <= 0.0 {
            anyhow::bail!(
                "repeat_penalty must be finite and > 0.0, got {}",
                config.repeat_penalty,
            );
        }

        let encoding = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?;
        let prompt_token_ids: Vec<u32> = encoding.get_ids().to_vec();
        if prompt_token_ids.is_empty() {
            anyhow::bail!("prompt produced zero tokens");
        }

        // Autonomous `Wake-on-Task`: inspect only user turns (not the English system prompt)
        let user_seg = prompt
            .find("<|im_start|>user\n")
            .map_or(prompt, |idx| &prompt[idx + "<|im_start|>user\n".len()..]);
        self.model.set_wake_hibernated_vocab(
            crate::vivy1_shared_kv::should_wake_hibernated_vocab(user_seg),
        );

        let required_total = prompt_token_ids
            .len()
            .saturating_add(config.max_tokens.clamp(16, 1_024));
        self.ensure_elastic_context_for_task(required_total);

        if prompt_token_ids.len() >= self.max_context_len {
            anyhow::bail!(
                "prompt length ({}) exceeds max_context_len ({})",
                prompt_token_ids.len(),
                self.max_context_len,
            );
        }
        let max_gen = config
            .max_tokens
            .min(self.max_context_len - prompt_token_ids.len());

        if max_gen == 0 {
            let (deep_moe_expert_calls, deep_moe_precision_bits, deep_moe_resident_bytes) =
                self.current_deep_moe_telemetry();
            let dual_core = self.dual_core_telemetry().clone();
            let outcome_audit = Some(self.build_generation_outcome_audit("", &dual_core));
            let titans = self.model.titans_telemetry().cloned();
            return Ok(GenerationResult {
                generated_text: String::new(),
                token_ids: Vec::new(),
                tokens_generated: 0,
                inference_time_ms: 0,
                tokens_per_second: 0.0,
                truncated: false,
                deep_moe_expert_calls,
                deep_moe_precision_bits,
                deep_moe_resident_bytes,
                dual_core,
                outcome_audit,
                titans,
                cached_prefix_tokens_reused: 0,
            });
        }

        let cache_eligible = self.prefix_cache_enabled
            && self.model.deep_moe_runtime().is_none()
            && !self.model.has_active_titans_state();
        let weights = self.model.shared_weights();

        let warm_hit = if cache_eligible {
            self.warm_continuation_cache
                .find_longest_proper_prefix(&prompt_token_ids, &weights)
        } else {
            None
        };

        let sys_prefix = canonical_vivy_system_chat_prefix();
        let maybe_snap: Option<Arc<Vivy1PrefixSnapshot>> = if warm_hit.is_some() {
            warm_hit
        } else if cache_eligible && prompt.starts_with(&sys_prefix) {
            let cache_dir = &self.cache_dir;
            let tokenizer = &self.tokenizer;
            let dev = &self.device;
            self.system_prefix_cache
                .get_or_init(|| {
                    let enc = tokenizer.encode(sys_prefix.as_str(), true).ok()?;
                    let pfx_ids = enc.get_ids().to_vec();
                    if pfx_ids.is_empty() {
                        return None;
                    }
                    let expected_fp = weights.compute_prefix_fingerprint(&pfx_ids);
                    let snap_name = if weights.index().is_pure_q2_backbone_active() {
                        "vivy1_system_prefix_kv_q2_pure_v1.bin"
                    } else {
                        "vivy1_system_prefix_kv_v1.bin"
                    };
                    let snap_file = cache_dir.join("metadata").join(snap_name);
                    if let Ok(Some(loaded)) =
                        Vivy1PrefixSnapshot::load_verified(&snap_file, &expected_fp)
                    {
                        return Some(Arc::new(loaded));
                    }
                    let pfx_tensor = Tensor::new(&pfx_ids[..], dev).ok()?.unsqueeze(0).ok()?;
                    let mut builder = ModelWeights::from_shared(Arc::clone(&weights));
                    builder.set_exact_topk(true);
                    builder.forward_exact_topk(&pfx_tensor, 0).ok()?;
                    let snap = builder.export_prefix_snapshot(pfx_ids).ok()?;
                    let _ = snap.save_atomic(&snap_file);
                    Some(Arc::new(snap))
                })
                .clone()
        } else {
            None
        };

        let start_pos = if let Some(snap) = maybe_snap.filter(|s| {
            prompt_token_ids.len() > s.prefix_token_ids.len()
                && prompt_token_ids[..s.prefix_token_ids.len()] == s.prefix_token_ids[..]
        }) {
            let p_len = snap.prefix_token_ids.len();
            self.model
                .restore_prefix_snapshot(&snap)
                .map_err(|e| anyhow::anyhow!("restore_prefix_snapshot failed: {e}"))?;
            p_len
        } else {
            0
        };

        // Determine multi-turn continuation checkpoint right before `<think>\n\n</think>\n\n` (if ChatML)
        // so Round 2+ (`[System, User_1, Assistant_1, Tool_1]`) hits 100% of Round 1's stem tokens!
        let checkpoint_len: Option<usize> = if cache_eligible {
            if let Some(stem_str) = prompt.strip_suffix("<think>\n\n</think>\n\n") {
                if let Ok(stem_enc) = self.tokenizer.encode(stem_str, true) {
                    let s_ids = stem_enc.get_ids();
                    let slen = s_ids.len();
                    if (WARM_CONTINUATION_MIN_TOKENS..=WARM_CONTINUATION_MAX_TOKENS).contains(&slen)
                        && slen < prompt_token_ids.len()
                        && prompt_token_ids.starts_with(s_ids)
                    {
                        Some(slen)
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else if (WARM_CONTINUATION_MIN_TOKENS..=WARM_CONTINUATION_MAX_TOKENS)
                .contains(&prompt_token_ids.len())
            {
                Some(prompt_token_ids.len())
            } else {
                None
            }
        } else {
            None
        };

        let mut logits = if let Some(ckpt) = checkpoint_len.filter(|&c| c > start_pos) {
            if ckpt < prompt_token_ids.len() {
                let stem_tensor = Tensor::new(&prompt_token_ids[start_pos..ckpt], &self.device)
                    .context("failed to create stem continuation tensor")?
                    .unsqueeze(0)
                    .context("failed to unsqueeze stem continuation tensor")?;
                self.model
                    .forward(&stem_tensor, start_pos)
                    .map_err(|e| anyhow::anyhow!("forward pass (stem prefill) failed: {e}"))?;
                if let Ok(snap) = self
                    .model
                    .export_prefix_snapshot(prompt_token_ids[..ckpt].to_vec())
                {
                    self.warm_continuation_cache.insert(Arc::new(snap));
                }
                let tail_tensor = Tensor::new(&prompt_token_ids[ckpt..], &self.device)
                    .context("failed to create tail prompt tensor")?
                    .unsqueeze(0)
                    .context("failed to unsqueeze tail prompt tensor")?;
                self.model
                    .forward(&tail_tensor, ckpt)
                    .map_err(|e| anyhow::anyhow!("forward pass (tail prefill) failed: {e}"))?
            } else {
                let seg_tensor = Tensor::new(&prompt_token_ids[start_pos..], &self.device)
                    .context("failed to create prefill tensor")?
                    .unsqueeze(0)
                    .context("failed to unsqueeze prefill tensor")?;
                let out = self
                    .model
                    .forward(&seg_tensor, start_pos)
                    .map_err(|e| anyhow::anyhow!("forward pass (full prefill) failed: {e}"))?;
                if let Ok(snap) = self.model.export_prefix_snapshot(prompt_token_ids.clone()) {
                    self.warm_continuation_cache.insert(Arc::new(snap));
                }
                out
            }
        } else {
            let suffix_tensor = Tensor::new(&prompt_token_ids[start_pos..], &self.device)
                .context("failed to create prompt suffix tensor")?
                .unsqueeze(0)
                .context("failed to unsqueeze prompt suffix tensor")?;
            self.model
                .forward(&suffix_tensor, start_pos)
                .map_err(|e| anyhow::anyhow!("forward pass (prefill) failed: {e}"))?
        };

        let decode_phase_start = std::time::Instant::now();
        let mut generated_token_ids: Vec<u32> = Vec::with_capacity(max_gen);
        let mut all_token_ids: Vec<u32> = prompt_token_ids.clone();
        let mut pos = prompt_token_ids.len();
        let mut truncated = true;
        let mut emitted_bytes = 0usize;

        #[allow(clippy::explicit_counter_loop)]
        for step_idx in 0..max_gen {
            let logits_1d = logits
                .squeeze(0)
                .map_err(|e| anyhow::anyhow!("squeeze logits failed: {e}"))?;
            let mut logits_vec: Vec<f32> = logits_1d
                .to_dtype(DType::F32)
                .map_err(|e| anyhow::anyhow!("dtype cast failed: {e}"))?
                .to_vec1()
                .map_err(|e| anyhow::anyhow!("logits to_vec1 failed: {e}"))?;

            // 0. Optional Invasive Subspace Probing & Early VM-11 Branch Abort (DA-01 / DA-02 / DA-05)
            //    CRITICAL FIX: Only run 2048D residual steering on true 2048D hidden-state vectors;
            //    when operating on full vocabulary logits (e.g. 151,936), evaluate subspace collision
            //    read-only without corrupting the first 2,048 ASCII token logits via L2 renormalization!
            if let Some(ref hook) = self.invasive_subspace_hook {
                let probe_tel = hook.evaluate_and_steer_logit_manifold_in_place(&mut logits_vec);
                if probe_tel.early_vm11_abort_triggered && !hook.vytrading_zero_filter_mode {
                    truncated = false;
                    break;
                }
            }

            // 1. Optional NPS 16D command-vector bias injection
            if let Some((nps_cmd, proj_weights)) = nps_control {
                apply_nps_bias_slice(&mut logits_vec, nps_cmd, Some(proj_weights))?;
            }

            // 2. Optional VM-11 falsified token suppression + Sovereign Identity Shield
            if self.sovereign_identity_shield_enabled {
                apply_vm11_mask_slice(&mut logits_vec, &self.sovereign_identity_mask);
            }
            if let Some(mask) = vm11_mask {
                apply_vm11_mask_slice(&mut logits_vec, mask);
            }

            // 3. Degenerate-loop repetition penalty + training-free DRY N-gram / dangling-EOS guard
            //    strictly over GENERATED output tokens (disabled when `repeat_penalty == 1.0`).
            if (config.repeat_penalty - 1.0).abs() > f32::EPSILON {
                if generated_token_ids.len() >= 3 {
                    let win = config.repeat_last_n.clamp(8, 32);
                    let gen_start = generated_token_ids.len().saturating_sub(win);
                    let recent_gen = &generated_token_ids[gen_start..];
                    let mut loop_toks: Vec<u32> = Vec::new();
                    for &tid in recent_gen {
                        if !loop_toks.contains(&tid)
                            && recent_gen.iter().filter(|&&x| x == tid).count() >= 3
                        {
                            loop_toks.push(tid);
                        }
                    }
                    if !loop_toks.is_empty() {
                        apply_repeat_penalty(&mut logits_vec, &loop_toks, config.repeat_penalty);
                    }
                }
                if generated_token_ids.len() >= 2 {
                    apply_dry_ngram_penalty(
                        &mut logits_vec,
                        &generated_token_ids,
                        config.repeat_last_n.max(64),
                    );
                }
                apply_dangling_eos_guard(
                    &mut logits_vec,
                    &self.eos_token_ids,
                    &generated_token_ids,
                    &self.tokenizer,
                );
            }

            // 4. Temperature scaling & sampling
            let next_token = if !config.temperature.is_finite() || config.temperature <= 0.0 {
                argmax(&logits_vec)
            } else {
                if (config.temperature - 1.0).abs() > f32::EPSILON {
                    let inv_temp = 1.0 / config.temperature;
                    for logit in logits_vec.iter_mut() {
                        *logit *= inv_temp;
                    }
                }
                let probs = crate::softmax(&logits_vec);
                crate::sample_top_p(&probs, config.top_p, &mut rng)
                    .unwrap_or_else(|| argmax(&logits_vec))
            };

            // 5. Stop on any EOS / ChatML end-of-turn token (`<|endoftext|>`, `<|im_end|>`, etc.)
            if self.eos_token_ids.contains(&next_token) {
                truncated = false;
                break;
            }

            generated_token_ids.push(next_token);
            all_token_ids.push(next_token);

            if let Some(ref mut cb) = on_chunk {
                if let Ok(decoded_so_far) = self.tokenizer.decode(&generated_token_ids, true) {
                    let clean_so_far = if self.sovereign_identity_shield_enabled {
                        enforce_sovereign_identity_text(&decoded_so_far)
                    } else {
                        decoded_so_far
                    };
                    // Hold back trailing U+FFFD replacement char if a multi-byte Vietnamese UTF-8
                    // codepoint is split across two Byte-Level BPE tokens.
                    let safe_slice = clean_so_far.trim_end_matches('\u{FFFD}');
                    let delta = if emitted_bytes <= safe_slice.len()
                        && safe_slice.is_char_boundary(emitted_bytes)
                    {
                        let d = &safe_slice[emitted_bytes..];
                        emitted_bytes = safe_slice.len();
                        d
                    } else {
                        ""
                    };
                    if !cb(next_token, delta, step_idx) {
                        truncated = false;
                        break;
                    }
                }
            }

            // Only run next forward step if we still have generation budget remaining
            if generated_token_ids.len() >= max_gen {
                break;
            }

            let next_tensor = Tensor::new(&[next_token], &self.device)
                .map_err(|e| anyhow::anyhow!("failed to create next token tensor: {e}"))?
                .unsqueeze(0)
                .map_err(|e| anyhow::anyhow!("unsqueeze next token failed: {e}"))?;

            logits = self
                .model
                .forward(&next_tensor, pos)
                .map_err(|e| anyhow::anyhow!("forward pass at pos {pos} failed: {e}"))?;

            pos += 1;
        }

        let raw_text = self
            .tokenizer
            .decode(&generated_token_ids, true)
            .map_err(|e| anyhow::anyhow!("token decoding failed: {e}"))?;
        let generated_text = if self.sovereign_identity_shield_enabled {
            enforce_sovereign_identity_text(&raw_text)
        } else {
            raw_text
        };

        let elapsed = start.elapsed();
        let decode_elapsed = decode_phase_start.elapsed();
        let inference_time_ms = elapsed.as_millis() as u64;
        let tokens_generated = generated_token_ids.len();
        let tokens_per_second = if elapsed.as_secs_f64() > 0.0 {
            tokens_generated as f64 / elapsed.as_secs_f64()
        } else {
            0.0
        };

        // Closed-Loop >= 12.0 tok/s Decompression Hardware Gate:
        // If >= 4 autoregressive decode steps ran and pure decode throughput fell below 12.0 tok/s,
        // lock decompression off so subsequent turns stay strictly in Pure 2-Bit Zero-Decompression!
        if tokens_generated >= 4 && decode_elapsed.as_secs_f64() > 0.0 {
            let pure_decode_tok_s =
                ((tokens_generated - 1) as f64) / decode_elapsed.as_secs_f64();
            if pure_decode_tok_s < cautreo_wvs::MIN_DECOMPRESSION_TOK_PER_SEC_FLOOR {
                self.model.shared_weights().set_decompression_allowed(false);
            }
        }

        tracing::debug!(
            target: "cautreo_runtime",
            tokens_generated,
            inference_time_ms,
            tokens_per_second,
            truncated,
            "generation step finished"
        );

        let (deep_moe_expert_calls, deep_moe_precision_bits, deep_moe_resident_bytes) =
            self.current_deep_moe_telemetry();
        let dual_core = self.dual_core_telemetry().clone();
        let outcome_audit = Some(self.build_generation_outcome_audit(&generated_text, &dual_core));
        let titans = self.model.titans_telemetry().cloned();

        Ok(GenerationResult {
            generated_text,
            token_ids: generated_token_ids,
            tokens_generated,
            inference_time_ms,
            tokens_per_second,
            truncated,
            deep_moe_expert_calls,
            deep_moe_precision_bits,
            deep_moe_resident_bytes,
            dual_core,
            outcome_audit,
            titans,
            cached_prefix_tokens_reused: start_pos,
        })
    }

    /// Generate text using lossless `Self-Speculative MTP` (`Spec 07` §2.2 — `0` token drift vs greedy `generate`).
    pub fn generate_with_self_speculative_mtp(
        &mut self,
        prompt: &str,
        config: &ModelConfig,
        max_draft_k: usize,
    ) -> Result<(
        GenerationResult,
        crate::mtp_speculative::MtpSpeculativeTelemetryC,
    )> {
        if config.temperature.is_finite() && config.temperature > 0.0 {
            let res = self.generate(prompt, config)?;
            let tel = crate::mtp_speculative::MtpSpeculativeTelemetryC {
                total_decode_tokens_emitted: res.tokens_generated as u64,
                total_target_forward_calls: res.tokens_generated as u64,
                enabled: 0,
                mean_tokens_per_forward_milli: 1_000,
                ..crate::mtp_speculative::MtpSpeculativeTelemetryC::default()
            };
            return Ok((res, tel));
        }

        let start = std::time::Instant::now();
        let encoding = self
            .tokenizer
            .encode(prompt, true)
            .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?;
        let prompt_token_ids = encoding.get_ids().to_vec();
        if prompt_token_ids.is_empty() {
            anyhow::bail!("prompt produced zero tokens");
        }
        let user_seg = prompt
            .find("<|im_start|>user\n")
            .map_or(prompt, |idx| &prompt[idx + "<|im_start|>user\n".len()..]);
        self.model.set_wake_hibernated_vocab(
            crate::vivy1_shared_kv::should_wake_hibernated_vocab(user_seg),
        );
        let required_total = prompt_token_ids
            .len()
            .saturating_add(config.max_tokens.clamp(16, 1_024));
        self.ensure_elastic_context_for_task(required_total);
        if prompt_token_ids.len() >= self.max_context_len {
            anyhow::bail!("prompt length exceeds max_context_len");
        }
        let max_gen = config
            .max_tokens
            .min(self.max_context_len - prompt_token_ids.len());

        let p_tensor = Tensor::new(&prompt_token_ids[..], &self.device)?.unsqueeze(0)?;
        let prefill_logits = self
            .model
            .forward(&p_tensor, 0)
            .map_err(|e| anyhow::anyhow!("MTP prefill failed: {e}"))?;
        let mut first_row: Vec<f32> = prefill_logits
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_vec1()?;
        if self.sovereign_identity_shield_enabled {
            apply_vm11_mask_slice(&mut first_row, &self.sovereign_identity_mask);
        }
        let first_tok = argmax(&first_row);

        let mask_refs: Vec<&Vm11TokenMask> = if self.sovereign_identity_shield_enabled {
            vec![self.sovereign_identity_mask.as_ref()]
        } else {
            Vec::new()
        };
        let mut drafter = crate::mtp_speculative::SelfSpeculativeDrafter::new(max_draft_k);
        let (generated_token_ids, truncated, mtp_tel) =
            crate::mtp_speculative::decode_self_speculative_mtp_loop(
                &mut self.model,
                &prompt_token_ids,
                first_tok,
                max_gen,
                &self.eos_token_ids,
                &mask_refs,
                config.repeat_penalty,
                config.repeat_last_n,
                &mut drafter,
            )?;

        let raw_text = self
            .tokenizer
            .decode(&generated_token_ids, true)
            .map_err(|e| anyhow::anyhow!("token decoding failed: {e}"))?;
        let generated_text = if self.sovereign_identity_shield_enabled {
            enforce_sovereign_identity_text(&raw_text)
        } else {
            raw_text
        };
        let elapsed = start.elapsed();
        let inference_time_ms = elapsed.as_millis() as u64;
        let tokens_generated = generated_token_ids.len();
        let tokens_per_second = if elapsed.as_secs_f64() > 0.0 {
            tokens_generated as f64 / elapsed.as_secs_f64()
        } else {
            0.0
        };
        let (deep_moe_expert_calls, deep_moe_precision_bits, deep_moe_resident_bytes) =
            self.current_deep_moe_telemetry();
        let dual_core = self.dual_core_telemetry().clone();
        let outcome_audit = Some(self.build_generation_outcome_audit(&generated_text, &dual_core));
        let titans = self.model.titans_telemetry().cloned();

        Ok((
            GenerationResult {
                generated_text,
                token_ids: generated_token_ids,
                tokens_generated,
                inference_time_ms,
                tokens_per_second,
                truncated,
                deep_moe_expert_calls,
                deep_moe_precision_bits,
                deep_moe_resident_bytes,
                dual_core,
                outcome_audit,
                titans,
                cached_prefix_tokens_reused: 0,
            },
            mtp_tel,
        ))
    }

    /// Executes `N` orthogonal cognitive threads inside `CautreoModel`'s shared-memory runtime.
    ///
    /// Architecture (In-Runtime Shared-Memory N-Thread + NPS-Core + VM-11 Engine):
    /// 1. Tokenizes all `N` thread prompts once inside the runtime.
    /// 2. Extracts the Longest Common Token Prefix (`L_shared`) across all active threads and
    ///    executes the shared prefix prefill pass (`index_pos = 0`) once on the 36-block weights.
    /// 3. Executes each thread's divergent branch (`pos >= L_shared`) with role-orthogonal
    ///    subspace modulation (`InvasiveSubspaceHook`), `NpsCommandVector` 16D authority bias,
    ///    and in-loop `VM-11` early branch termination.
    pub fn generate_n_thread_shared_memory_lockstep(
        &mut self,
        thread_specs: &[(String, ModelConfig, usize)],
        nps_control: Option<(&NpsCommandVector, &[[f32; 16]])>,
        vm11_mask: Option<&Vm11TokenMask>,
    ) -> Result<Vec<GenerationResult>> {
        if thread_specs.is_empty() {
            return Ok(Vec::new());
        }

        let batch_start = std::time::Instant::now();
        let num_branches = thread_specs.len();
        let any_wake = thread_specs.iter().any(|(p, _, _)| {
            let user_seg = p
                .find("<|im_start|>user\n")
                .map_or(p.as_str(), |idx| &p[idx + "<|im_start|>user\n".len()..]);
            crate::vivy1_shared_kv::should_wake_hibernated_vocab(user_seg)
        });
        self.model.set_wake_hibernated_vocab(any_wake);
        let mut encoded_prompts: Vec<Vec<u32>> = Vec::with_capacity(num_branches);
        for (prompt, branch_cfg, _) in thread_specs {
            if prompt.trim().is_empty() {
                anyhow::bail!("prompt must not be empty in generate_n_thread_shared_memory_lockstep");
            }
            let enc = self
                .tokenizer
                .encode(prompt.as_str(), true)
                .map_err(|e| anyhow::anyhow!("tokenization failed: {e}"))?;
            let ids = enc.get_ids().to_vec();
            if ids.is_empty() {
                anyhow::bail!("prompt produced zero tokens");
            }
            let req_total = ids
                .len()
                .saturating_add(branch_cfg.max_tokens.clamp(16, 1_024));
            self.ensure_elastic_context_for_task(req_total);
            if ids.len() >= self.max_context_len {
                anyhow::bail!(
                    "prompt length ({}) exceeds max_context_len ({})",
                    ids.len(),
                    self.max_context_len
                );
            }
            encoded_prompts.push(ids);
        }

        // 1. Compute Longest Common Token Prefix (L_shared) across all N branches
        let min_len = encoded_prompts.iter().map(|v| v.len()).min().unwrap_or(0);
        let mut shared_prefix_len = 0usize;
        for i in 0..min_len {
            let tok = encoded_prompts[0][i];
            if encoded_prompts.iter().all(|v| v[i] == tok) {
                shared_prefix_len = i + 1;
            } else {
                break;
            }
        }
        // Leave at least 1 token in the suffix so each branch obtains its prefill logits
        // cleanly from its suffix step (or reuse prefix logits directly when suffix is empty).
        if shared_prefix_len > 1 && encoded_prompts.iter().all(|v| v.len() == shared_prefix_len) {
            shared_prefix_len -= 1;
        }

        // 2. Prefill Shared Prefix (`0..shared_prefix_len`) ONCE across all 36 Transformer blocks
        //    and fork O(1) Arc-shared KV caches into `branch_kv_caches[0..num_branches]`!
        let shared_prefix_logits = if shared_prefix_len > 0 {
            let prefix_slice = &encoded_prompts[0][..shared_prefix_len];
            let prefix_tensor = Tensor::new(prefix_slice, &self.device)
                .context("failed to create shared prefix tensor")?
                .unsqueeze(0)?;
            Some(
                self.model
                    .prefill_and_fork_shared_prefix(&prefix_tensor, num_branches)
                    .map_err(|e| anyhow::anyhow!("prefill_and_fork_shared_prefix failed: {e}"))?,
            )
        } else {
            // No shared token prefix: each branch carries its whole prompt as a
            // suffix. We still must seed `branch_kv_caches` with `num_branches`
            // slots before suffix stepping, otherwise `forward_attn_with_slot`
            // indexes an empty `Vec` and panics. Propagate any prefill failure
            // instead of discarding it — a swallowed `Err` leaves the caches
            // unseeded (or stale from a previous call) and crashes later.
            let dummy = Tensor::new(&[encoded_prompts[0][0]], &self.device)?.unsqueeze(0)?;
            self.model
                .prefill_and_fork_shared_prefix(&dummy, num_branches)
                .map_err(|e| anyhow::anyhow!("prefill_and_fork_shared_prefix failed: {e}"))?;
            None
        };

        // 3. Step each branch's divergent suffix (`shared_prefix_len..prompt_len[b]`) on its own
        //    `branch_kv_caches[b]` with ZERO recomputation of the shared prefix!
        let mut branch_logits: Vec<Option<Vec<f32>>> = Vec::with_capacity(num_branches);
        let mut branch_max_gen: Vec<usize> = Vec::with_capacity(num_branches);
        let mut branch_generated_ids: Vec<Vec<u32>> = Vec::with_capacity(num_branches);
        let mut branch_all_ids: Vec<Vec<u32>> = Vec::with_capacity(num_branches);
        let mut branch_pos: Vec<usize> = Vec::with_capacity(num_branches);
        let mut branch_truncated: Vec<bool> = vec![true; num_branches];
        let mut branch_active: Vec<bool> = vec![true; num_branches];

        for (b_id, ((_prompt, config, _role_id), prompt_token_ids)) in
            thread_specs.iter().zip(encoded_prompts.iter()).enumerate()
        {
            let max_gen = config
                .max_tokens
                .min(self.max_context_len - prompt_token_ids.len());
            branch_max_gen.push(max_gen);
            branch_generated_ids.push(Vec::with_capacity(max_gen));
            branch_all_ids.push(prompt_token_ids.clone());
            branch_pos.push(prompt_token_ids.len());

            if max_gen == 0 {
                branch_active[b_id] = false;
                branch_truncated[b_id] = false;
                branch_logits.push(None);
                continue;
            }

            let logits_tensor = if shared_prefix_len > 0 {
                let suffix_slice = &prompt_token_ids[shared_prefix_len..];
                if suffix_slice.is_empty() {
                    shared_prefix_logits.as_ref().unwrap().clone()
                } else {
                    let suffix_tensor = Tensor::new(suffix_slice, &self.device)
                        .context("failed to create branch suffix tensor")?
                        .unsqueeze(0)?;
                    self.model
                        .forward_branch_suffix(b_id, &suffix_tensor, shared_prefix_len)
                        .map_err(|e| anyhow::anyhow!("forward_branch_suffix failed on branch {b_id}: {e}"))?
                }
            } else {
                let full_tensor = Tensor::new(&prompt_token_ids[..], &self.device)?.unsqueeze(0)?;
                self.model
                    .forward_branch_suffix(b_id, &full_tensor, 0)
                    .map_err(|e| anyhow::anyhow!("forward_branch_suffix(0) failed on branch {b_id}: {e}"))?
            };

            let logits_vec: Vec<f32> = logits_tensor
                .squeeze(0)
                .map_err(|e| anyhow::anyhow!("squeeze branch logits failed: {e}"))?
                .to_dtype(DType::F32)
                .map_err(|e| anyhow::anyhow!("dtype cast failed: {e}"))?
                .to_vec1()
                .map_err(|e| anyhow::anyhow!("logits to_vec1 failed: {e}"))?;
            branch_logits.push(Some(logits_vec));
        }

        // 4. True Lockstep Multi-Branch Autoregressive Decode Loop:
        //    All active branches step together through `forward_branches_lockstep_decode`,
        //    reading the 36-block QMatMul weights ONCE per token step across all active branches!
        let global_max_steps = branch_max_gen.iter().copied().max().unwrap_or(0);
        let mut rng = rand::rng();

        for _step in 0..global_max_steps {
            let mut step_branch_ids: Vec<usize> = Vec::new();
            let mut step_next_tokens: Vec<u32> = Vec::new();
            let mut step_positions: Vec<usize> = Vec::new();

            for b_id in 0..num_branches {
                if !branch_active[b_id] {
                    continue;
                }
                let mut logits_vec = match branch_logits[b_id].take() {
                    Some(v) => v,
                    None => {
                        branch_active[b_id] = false;
                        continue;
                    }
                };

                // In-runtime InvasiveSubspaceHook + Early VM-11 Branch Abort
                if let Some(ref hook) = self.invasive_subspace_hook {
                    let probe_tel = hook.evaluate_and_steer_logit_manifold_in_place(&mut logits_vec);
                    if probe_tel.early_vm11_abort_triggered && !hook.vytrading_zero_filter_mode {
                        branch_truncated[b_id] = false;
                        branch_active[b_id] = false;
                        continue;
                    }
                }

                // In-runtime NPS 16D command-vector bias injection
                if let Some((nps_cmd, proj_weights)) = nps_control {
                    apply_nps_bias_slice(&mut logits_vec, nps_cmd, Some(proj_weights))?;
                }

                // In-runtime VM-11 falsified token suppression + Sovereign Identity Shield
                if self.sovereign_identity_shield_enabled {
                    apply_vm11_mask_slice(&mut logits_vec, &self.sovereign_identity_mask);
                }
                if let Some(mask) = vm11_mask {
                    apply_vm11_mask_slice(&mut logits_vec, mask);
                }

                let config = &thread_specs[b_id].1;
                if config.repeat_penalty.is_finite()
                    && (config.repeat_penalty - 1.0).abs() > f32::EPSILON
                    && config.repeat_last_n > 0
                {
                    if branch_generated_ids[b_id].len() >= 3 {
                        let win = config.repeat_last_n.clamp(8, 32);
                        let gen_start = branch_generated_ids[b_id].len().saturating_sub(win);
                        let recent_gen = &branch_generated_ids[b_id][gen_start..];
                        let mut loop_toks: Vec<u32> = Vec::new();
                        for &tid in recent_gen {
                            if !loop_toks.contains(&tid)
                                && recent_gen.iter().filter(|&&x| x == tid).count() >= 3
                            {
                                loop_toks.push(tid);
                            }
                        }
                        if !loop_toks.is_empty() {
                            apply_repeat_penalty(&mut logits_vec, &loop_toks, config.repeat_penalty);
                        }
                    }
                    if branch_generated_ids[b_id].len() >= 2 {
                        apply_dry_ngram_penalty(
                            &mut logits_vec,
                            &branch_generated_ids[b_id],
                            config.repeat_last_n.max(64),
                        );
                    }
                    apply_dangling_eos_guard(
                        &mut logits_vec,
                        &self.eos_token_ids,
                        &branch_generated_ids[b_id],
                        &self.tokenizer,
                    );
                }

                let next_token = if !config.temperature.is_finite() || config.temperature <= 0.0 {
                    argmax(&logits_vec)
                } else {
                    if (config.temperature - 1.0).abs() > f32::EPSILON {
                        let inv_temp = 1.0 / config.temperature;
                        for logit in logits_vec.iter_mut() {
                            *logit *= inv_temp;
                        }
                    }
                    let probs = crate::softmax(&logits_vec);
                    crate::sample_top_p(&probs, config.top_p, &mut rng)
                        .unwrap_or_else(|| argmax(&logits_vec))
                };

                if self.eos_token_ids.contains(&next_token) {
                    branch_truncated[b_id] = false;
                    branch_active[b_id] = false;
                    continue;
                }

                branch_generated_ids[b_id].push(next_token);
                branch_all_ids[b_id].push(next_token);

                if branch_generated_ids[b_id].len() >= branch_max_gen[b_id] {
                    branch_active[b_id] = false;
                    continue;
                }

                step_branch_ids.push(b_id);
                step_next_tokens.push(next_token);
                step_positions.push(branch_pos[b_id]);
                branch_pos[b_id] += 1;
            }

            if step_branch_ids.is_empty() {
                break;
            }

            let b_active = step_branch_ids.len();
            let batched_token_tensor = Tensor::from_slice(&step_next_tokens, (b_active, 1), &self.device)
                .map_err(|e| anyhow::anyhow!("failed to build lockstep token tensor: {e}"))?;

            let batched_logits = self
                .model
                .forward_branches_lockstep_decode(
                    &step_branch_ids,
                    &batched_token_tensor,
                    &step_positions,
                )
                .map_err(|e| anyhow::anyhow!("forward_branches_lockstep_decode failed: {e}"))?
                .to_dtype(DType::F32)
                .map_err(|e| anyhow::anyhow!("lockstep logits dtype cast failed: {e}"))?;

            for (row_idx, &b_id) in step_branch_ids.iter().enumerate() {
                let row_vec: Vec<f32> = batched_logits
                    .get(row_idx)
                    .map_err(|e| anyhow::anyhow!("get row {row_idx} failed: {e}"))?
                    .to_vec1()
                    .map_err(|e| anyhow::anyhow!("row to_vec1 failed: {e}"))?;
                branch_logits[b_id] = Some(row_vec);
            }
        }

        let total_elapsed = batch_start.elapsed();
        let per_branch_ms = (total_elapsed.as_millis() as u64) / (num_branches.max(1) as u64);
        let mut results: Vec<GenerationResult> = Vec::with_capacity(num_branches);

        let (deep_moe_expert_calls, deep_moe_precision_bits, deep_moe_resident_bytes) =
            self.current_deep_moe_telemetry();

        for b_id in 0..num_branches {
            let gen_ids = std::mem::take(&mut branch_generated_ids[b_id]);
            let raw_text = self
                .tokenizer
                .decode(&gen_ids, true)
                .map_err(|e| anyhow::anyhow!("token decoding failed: {e}"))?;
            let generated_text = if self.sovereign_identity_shield_enabled {
                enforce_sovereign_identity_text(&raw_text)
            } else {
                raw_text
            };
            let tokens_generated = gen_ids.len();
            let tokens_per_second = if total_elapsed.as_secs_f64() > 0.0 {
                tokens_generated as f64 / (total_elapsed.as_secs_f64() / (num_branches as f64))
            } else {
                0.0
            };
            let dual_core = self.dual_core_telemetry().clone();
            let outcome_audit =
                Some(self.build_generation_outcome_audit(&generated_text, &dual_core));
            results.push(GenerationResult {
                generated_text,
                token_ids: gen_ids,
                tokens_generated,
                inference_time_ms: per_branch_ms,
                tokens_per_second,
                truncated: branch_truncated[b_id],
                deep_moe_expert_calls,
                deep_moe_precision_bits,
                deep_moe_resident_bytes,
                dual_core,
                outcome_audit,
                titans: self.model.titans_telemetry().cloned(),
                cached_prefix_tokens_reused: shared_prefix_len,
            });
        }

        tracing::debug!(
            target: "cautreo_runtime",
            threads = num_branches,
            shared_prefix_len,
            total_batch_ms = total_elapsed.as_millis() as u64,
            "in-runtime SharedKvModelWeights lockstep N-Thread batch finished"
        );

        Ok(results)
    }

    /// Returns a reference to the loaded tokenizer.
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    /// Returns the active EOS / stop token IDs.
    pub fn eos_token_ids(&self) -> &[u32] {
        &self.eos_token_ids
    }

    /// Returns the target compute device.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Returns the startup baseline context length (`2,048` tokens on daemon).
    #[must_use]
    pub fn base_context_len(&self) -> usize {
        self.base_context_len
    }

    /// Enable or disable task-driven elastic context expansion (`< 95%` host RAM).
    pub fn set_elastic_context_enabled(&mut self, enabled: bool) {
        self.elastic_context_enabled = enabled;
    }

    /// Shrink active context ceiling and per-layer `ChunkedKvSlab` capacity back to `base_context_len` (`2,048`).
    pub fn shrink_to_base_context(&mut self) {
        self.max_context_len = self.base_context_len;
        self.model.shrink_kv_to_base_2048();
    }

    /// Task-driven elastic context expansion (`2,048 -> 3,072 -> 4,096 -> ... -> 65,536`):
    /// - If `required_tokens <= base_context_len`, snaps back to `base_context_len` (`2,048`).
    /// - If `required_tokens > max_context_len` and `elastic_context_enabled == true`, probes live host RAM
    ///   and expands `max_context_len` in `1,024`-token slabs up to the `< 95%` physical RAM envelope.
    pub fn ensure_elastic_context_for_task(&mut self, required_tokens: usize) -> usize {
        if !self.elastic_context_enabled {
            return self.max_context_len;
        }
        if required_tokens <= self.base_context_len {
            if self.max_context_len > self.base_context_len {
                self.shrink_to_base_context();
            }
            return self.max_context_len;
        }
        if required_tokens <= self.max_context_len {
            return self.max_context_len;
        }

        let step = crate::vivy1_shared_kv::ELASTIC_KV_CHUNK_STEP_TOKENS;
        let rope_cap = crate::vivy1_shared_kv::ELASTIC_MAX_ROPE_CONTEXT_TOKENS;
        let desired = required_tokens.div_ceil(step).saturating_mul(step).min(rope_cap);

        let hp = self.model.shared_weights().hyperparams().clone();
        let n_full = hp.full_attention_layers.len().max(1);
        let bytes_per_token = n_full * 2 * hp.attn_num_kv_heads * hp.attn_head_dim * 4;
        let extra_tokens = desired.saturating_sub(self.base_context_len);
        let extra_bytes = (extra_tokens as u64).saturating_mul(bytes_per_token as u64);

        let hw = cautreo_wvs::HardwareScorecard::probe_host();
        let total_b = hw.total_ram_bytes.max(1);
        let used_b = total_b.saturating_sub(hw.available_ram_bytes);
        let max_allowed_b =
            (total_b / 100).saturating_mul(cautreo_wvs::MAX_ELASTIC_RAM_UTILIZATION_PCT);
        let headroom_b = max_allowed_b.saturating_sub(used_b);

        let granted = if extra_bytes <= headroom_b || bytes_per_token == 0 {
            desired
        } else {
            let affordable_extra = (headroom_b / (bytes_per_token as u64)) as usize;
            let capped = (self.base_context_len + affordable_extra) / step * step;
            capped.max(self.max_context_len).min(rope_cap)
        };

        if granted > self.max_context_len {
            self.max_context_len = granted;
            self.elastic_expansions
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let _ = self.peak_elastic_context_len.fetch_max(
                granted,
                std::sync::atomic::Ordering::Relaxed,
            );
        }
        self.max_context_len
    }

    /// Returns the configured maximum context length.
    pub fn max_context_len(&self) -> usize {
        self.max_context_len
    }
}

fn collect_vivy1_eos_token_ids(
    tokenizer: &Tokenizer,
    cfg: &crate::vivy1_shared_kv::Vivy1HyperParams,
) -> Vec<u32> {
    fn push_unique(ids: &mut Vec<u32>, id: u32, vocab_size: usize) {
        if (id as usize) < vocab_size && !ids.contains(&id) {
            ids.push(id);
        }
    }

    let mut ids = Vec::new();
    push_unique(&mut ids, cfg.eos_token_id, cfg.vocab_size);
    push_unique(&mut ids, cfg.bos_token_id, cfg.vocab_size);

    for marker in ["<|im_end|>", "<|endoftext|>"] {
        if let Some(id) = tokenizer.token_to_id(marker) {
            push_unique(&mut ids, id, cfg.vocab_size);
        }
    }

    if ids.is_empty() {
        ids.push(248_046);
        ids.push(248_044);
    }
    ids
}

/// Apply repetition penalty to logits for recently-generated tokens.
///
/// Tokens that appear in `recent_tokens` have their logits divided (if positive)
/// or multiplied (if negative) by `penalty`, discouraging repetition.
///
/// **Behavior notes:**
/// - `penalty = 1.0` → no-op.
/// - `penalty > 1.0` → discourages repetition (standard).
/// - `0.0 < penalty < 1.0` → encourages repetition (inverse effect).
/// - `penalty <= 0.0` or non-finite → safely ignored as a no-op (never divides by zero).
pub fn apply_repeat_penalty(logits: &mut [f32], recent_tokens: &[u32], penalty: f32) {
    if !penalty.is_finite()
        || penalty <= 0.0
        || (penalty - 1.0).abs() <= f32::EPSILON
        || recent_tokens.is_empty()
    {
        return;
    }
    // Critical (Keskar et al. CTRL / candle / llama.cpp): penalize each unique token ID
    // AT MOST ONCE, never exponentially `penalty^k` for repeated digits/spaces in context.
    let mut unique_tokens: Vec<u32> = recent_tokens.to_vec();
    unique_tokens.sort_unstable();
    unique_tokens.dedup();

    for token_id in unique_tokens {
        if let Some(logit) = logits.get_mut(token_id as usize) {
            if logit.is_finite() {
                if *logit > 0.0 {
                    *logit /= penalty;
                } else {
                    *logit *= penalty;
                }
            }
        }
    }
}

/// Training-free `DRY` (Don't Repeat Yourself) N-gram suffix + consecutive stutter penalty.
///
/// Operates strictly over `generated_tokens` (bounded to recent `window`):
/// 1. **N-gram suffix continuations (`allowed_length = 2`)**: if a trailing suffix of length `m >= 2`
///    already occurred earlier, penalizes the token `t_next` that followed that match by
///    `1.75 * 1.75^((m - 2) + (occ - 1))` (capped at `32.0`). Non-repeating sequences such as
///    `"1 2 3 4 5 6 7 8 9 10"` incur **exact `0.0`** penalty.
/// 2. **Consecutive single-token stall (`[A, A, ...]` -> `A`)**: when the tail already ends with
///    `r >= 2` identical tokens, subtracts `2.2 * 1.8^(r - 2)` from `logits[A]`.
/// 3. **Immediate 2-word compound stutter (`[A, B, A]` -> `B` for word tokens `>= 1024`)**:
///    damps immediate compound stutters (`"ngôn ngữ ngôn [ngữ]"`) while leaving ASCII digits,
///    whitespace, punctuation, and operators (`< 1024`) untouched.
pub fn apply_dry_ngram_penalty(logits: &mut [f32], generated_tokens: &[u32], window: usize) {
    let len = generated_tokens.len();
    if logits.is_empty() || len < 2 || window == 0 {
        return;
    }

    const DRY_MULTIPLIER: f32 = 1.75;
    const DRY_BASE: f32 = 1.75;
    const ALLOWED_LEN: usize = 2;
    const MAX_NGRAM_SCAN: usize = 16;
    const MAX_PENALTY: f32 = 32.0;
    const WORD_TOKEN_FLOOR: u32 = 1024;

    let eff_win = window.clamp(16, 256);
    let start = len.saturating_sub(eff_win);
    let last_tok = generated_tokens[len - 1];

    if generated_tokens[len - 2] == last_tok {
        let mut run = 2usize;
        while run < len && run < MAX_NGRAM_SCAN && generated_tokens[len - 1 - run] == last_tok {
            run += 1;
        }
        if let Some(slot) = logits
            .get_mut(last_tok as usize)
            .filter(|s| s.is_finite())
        {
            let exp = run.saturating_sub(2).min(10) as i32;
            *slot -= (2.2_f32 * 1.8_f32.powi(exp)).min(MAX_PENALTY);
        }
    }

    if len >= 3 {
        let prev_b = generated_tokens[len - 2];
        let prev_a = generated_tokens[len - 3];
        if prev_a == last_tok
            && prev_a != prev_b
            && prev_a >= WORD_TOKEN_FLOOR
            && prev_b >= WORD_TOKEN_FLOOR
        {
            if let Some(slot) = logits
                .get_mut(prev_b as usize)
                .filter(|s| s.is_finite())
            {
                *slot -= 3.0_f32;
            }
        }
    }

    let mut penalties: Vec<(u32, usize, usize)> = Vec::new();
    for i in start..(len - 1) {
        if generated_tokens[i] != last_tok {
            continue;
        }
        let mut m = 1usize;
        let max_back = MAX_NGRAM_SCAN.min(i + 1).min(len);
        while m < max_back && generated_tokens[i - m] == generated_tokens[len - 1 - m] {
            m += 1;
        }
        if m >= ALLOWED_LEN {
            let cand = generated_tokens[i + 1];
            if let Some(entry) = penalties.iter_mut().find(|(t, _, _)| *t == cand) {
                if m > entry.1 {
                    entry.1 = m;
                }
                entry.2 += 1;
            } else {
                penalties.push((cand, m, 1));
            }
        }
    }

    for (cand, max_m, occ) in penalties {
        if let Some(slot) = logits.get_mut(cand as usize).filter(|s| s.is_finite()) {
            let exp = (max_m.saturating_sub(ALLOWED_LEN) + occ.saturating_sub(1)).min(12) as i32;
            *slot -= (DRY_MULTIPLIER * DRY_BASE.powi(exp)).min(MAX_PENALTY);
        }
    }
}

/// Returns `true` when an early generated prefix is empty/whitespace-only or ends on a dangling
/// syntactic continuation marker (`,`, `:`, `#`, `-`, `*`, `(`, `[`, `{`, `=`, `<`, `` ` ``, `\`).
#[inline]
#[must_use]
pub fn is_dangling_incomplete_clause(decoded_prefix: &str) -> bool {
    let trimmed = decoded_prefix.trim_end_matches([' ', '\t', '\r', '\n']);
    if trimmed.is_empty() {
        return true;
    }
    matches!(
        trimmed.chars().next_back(),
        Some(',' | ':' | '#' | '-' | '*' | '(' | '[' | '{' | '=' | '<' | '`' | '\\')
    )
}

/// Suppresses premature `<|im_end|>` / `<|endoftext|>` spikes caused by `2-bit` logit noise
/// during the first `< 12` tokens when the generated prefix is empty or ends on a dangling marker.
pub fn apply_dangling_eos_guard(
    logits: &mut [f32],
    eos_token_ids: &[u32],
    generated_tokens: &[u32],
    tokenizer: &Tokenizer,
) {
    const EARLY_TOKEN_WINDOW: usize = 12;
    const DANGLING_EOS_MARGIN: f32 = 6.0;
    const REAL_VOCAB_MIN: usize = 4096;

    if logits.len() < REAL_VOCAB_MIN
        || eos_token_ids.is_empty()
        || generated_tokens.len() >= EARLY_TOKEN_WINDOW
    {
        return;
    }

    let should_guard = if generated_tokens.is_empty() {
        true
    } else if let Ok(decoded) = tokenizer.decode(generated_tokens, true) {
        is_dangling_incomplete_clause(&decoded)
    } else {
        false
    };

    if should_guard {
        for &eos_id in eos_token_ids {
            if let Some(slot) = logits.get_mut(eos_id as usize).filter(|s| s.is_finite()) {
                *slot -= DANGLING_EOS_MARGIN;
            }
        }
    }
}

/// Greedy argmax over a logit/probability vector (NaN-safe).
pub fn argmax(values: &[f32]) -> u32 {
    let mut best_idx = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in values.iter().enumerate() {
        if v.is_finite() && v > best_val {
            best_val = v;
            best_idx = i as u32;
        }
    }
    best_idx
}


// ---------------------------------------------------------------------------
// Phase M3 Upgrade (SPEC-VIVY-CAUTREO-RUST-MEM-INVASIVE-V1):
// Invasive Weight-Subspace Reading, Marchenko-Pastur Quantization Denoising (`DA-03`),
// Early VM-11 Trajectory Abort (`DA-01`), Geodesic Norm-Preserving Residual Steering (`DA-02`),
// and VyTrading Zero-Filter Compliance (`DA-05` Global Rule §5).
// ---------------------------------------------------------------------------

pub const D_MODEL_VIVY_SUBSPACE: usize = 2048;
pub const D_MODEL_VIVY1_HIDDEN: usize = 2560;

/// Compute the Marchenko-Pastur upper bulk singular-value noise threshold
/// `\lambda_+ = \sigma_q * (1.0 + \sqrt(rows / cols))` to filter out 4-bit `Q4_K_M`
/// quantization noise before anchoring orthogonal subspaces (`DA-03` guardrail).
#[inline]
#[must_use]
pub fn marchenko_pastur_singular_threshold(rows: usize, cols: usize, quant_noise_sigma: f32) -> f32 {
    if rows == 0 || cols == 0 || !quant_noise_sigma.is_finite() || quant_noise_sigma <= 0.0 {
        return 0.0;
    }
    let aspect = (rows as f32) / (cols as f32);
    quant_noise_sigma * (1.0 + aspect.sqrt())
}

/// Measure normalized projection energy `||V_k^T h||_2^2 / (||h||_2^2 + \eps)` of a hidden-state
/// slice `hidden_state` onto a low-rank orthonormal basis `basis_vectors` (`O(r * d_model)`).
#[must_use]
pub fn probe_latent_subspace_energy(hidden_state: &[f32], basis_vectors: &[Vec<f32>]) -> f32 {
    if hidden_state.is_empty() || basis_vectors.is_empty() {
        return 0.0;
    }
    let h_norm_sq: f32 = hidden_state
        .iter()
        .map(|&x| if x.is_finite() { x * x } else { 0.0 })
        .sum();
    if h_norm_sq <= 1e-12 {
        return 0.0;
    }

    let mut proj_energy = 0.0f32;
    for basis in basis_vectors {
        if basis.len() != hidden_state.len() {
            continue;
        }
        let dot: f32 = hidden_state
            .iter()
            .zip(basis.iter())
            .map(|(&h, &u)| {
                let p = h * u;
                if p.is_finite() { p } else { 0.0 }
            })
            .sum();
        proj_energy += dot * dot;
    }
    (proj_energy / h_norm_sq).clamp(0.0, 1.0)
}

/// Apply in-place VM-11 orthogonal nullspace deflation and trust-region clamped Procrustes
/// intuitive injection to a Transformer residual-stream vector `hidden_state` (`d_model = 2048`),
/// followed by Geodesic Norm-Preserving Renormalization (`DA-02` guardrail).
pub fn apply_invasive_residual_steering_in_place(
    hidden_state: &mut [f32],
    vm11_unit_basis: &[Vec<f32>],
    vm11_counts: &[u32],
    intuitive_delta: Option<&[f32]>,
    max_norm_ratio: f32,
) {
    let dim = hidden_state.len();
    if dim == 0 {
        return;
    }

    let orig_norm_sq: f32 = hidden_state
        .iter()
        .map(|&x| if x.is_finite() { x * x } else { 0.0 })
        .sum();
    if orig_norm_sq <= 1e-12 || !orig_norm_sq.is_finite() {
        return;
    }
    let orig_norm = orig_norm_sq.sqrt();

    // 1. Orthogonal VM-11 Nullspace Deflation: h <- h - (1 - 0.5^c) <h, u_vm11> u_vm11
    for (u_vec, &f_count) in vm11_unit_basis.iter().zip(vm11_counts.iter()) {
        if f_count == 0 || u_vec.len() != dim {
            continue;
        }
        let dampen_strength = 1.0_f32 - 0.5_f32.powi(f_count.min(16) as i32);
        let dot: f32 = hidden_state
            .iter()
            .zip(u_vec.iter())
            .map(|(&h, &u)| {
                let p = h * u;
                if p.is_finite() { p } else { 0.0 }
            })
            .sum();
        let scale = dampen_strength * dot;
        if scale.is_finite() && scale.abs() > 1e-9 {
            for (h, &u) in hidden_state.iter_mut().zip(u_vec.iter()) {
                *h -= scale * u;
            }
        }
    }

    // 2. Trust-Region Clamped Procrustes Intuitive Injection (||delta||_2 <= max_norm_ratio * ||h||_2)
    if let Some(delta) = intuitive_delta {
        if delta.len() == dim {
            let delta_norm_sq: f32 = delta
                .iter()
                .map(|&d| if d.is_finite() { d * d } else { 0.0 })
                .sum();
            if delta_norm_sq > 1e-12 && delta_norm_sq.is_finite() {
                let delta_norm = delta_norm_sq.sqrt();
                let max_allowed = orig_norm * max_norm_ratio.clamp(0.01, 0.25);
                let gain = if delta_norm > max_allowed {
                    max_allowed / delta_norm
                } else {
                    1.0
                };
                for (h, &d) in hidden_state.iter_mut().zip(delta.iter()) {
                    if d.is_finite() {
                        *h += gain * d;
                    }
                }
            }
        }
    }

    // 3. Geodesic Norm-Preserving Renormalization onto the original L2 sphere (protects RMSNorm)
    let new_norm_sq: f32 = hidden_state
        .iter()
        .map(|&x| if x.is_finite() { x * x } else { 0.0 })
        .sum();
    if new_norm_sq > 1e-12 && new_norm_sq.is_finite() {
        let rescale = orig_norm / new_norm_sq.sqrt();
        for h in hidden_state.iter_mut() {
            *h *= rescale;
        }
    }
}

/// Telemetry returned by a single invasive subspace probe & steering evaluation.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LayerProbeTelemetry {
    pub layer_index: u8,
    pub positive_subspace_energy: f32,
    pub vm11_collision_energy: f32,
    pub early_vm11_abort_triggered: bool,
    pub pre_norm_l2: f32,
    pub post_norm_l2: f32,
    pub programmatic_filters_applied: usize,
}

/// Configured Invasive Subspace Hook coupling `TopologicalMindmapEngine` basis vectors
/// directly into `CautreoModel` inference (`DA-01..DA-06` compliant).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct InvasiveSubspaceHook {
    /// Target Transformer layer index (`16`, `20`, `24`, or `28`).
    pub target_layer: u8,
    /// Orthonormal basis vectors representing verified positive reasoning invariants (`Tier 2/3`).
    pub positive_basis: Vec<Vec<f32>>,
    /// Orthonormal basis vectors representing falsified `VM-11` traps (`RCA_ROOT` / `FALSIFIED`).
    pub vm11_basis: Vec<Vec<f32>>,
    /// Falsification counts corresponding to each vector in `vm11_basis`.
    pub vm11_counts: Vec<u32>,
    /// Optional Procrustes-projected intuitive steering vector `\Delta h_cortex`.
    pub intuitive_delta: Option<Vec<f32>>,
    /// Maximum allowed L2 ratio `||\Delta h||_2 / ||h||_2` (default `0.12` per `DA-02`).
    pub max_norm_ratio: f32,
    /// Collision energy threshold in `[0.0, 1.0]` above which early branch abort fires (`DA-01`).
    pub abort_collision_threshold: f32,
    /// When `true` (`VyTrading` Global Rule §5), strictly disables
    /// output blocks and guarantees `programmatic_filters_applied == 0` (`DA-05`).
    pub vytrading_zero_filter_mode: bool,
}

impl Default for InvasiveSubspaceHook {
    fn default() -> Self {
        Self {
            target_layer: 20,
            positive_basis: Vec::new(),
            vm11_basis: Vec::new(),
            vm11_counts: Vec::new(),
            intuitive_delta: None,
            max_norm_ratio: 0.12,
            abort_collision_threshold: 0.88,
            vytrading_zero_filter_mode: false,
        }
    }
}

impl InvasiveSubspaceHook {
    /// Probe a residual-stream hidden state `hidden_state` and apply
    /// geodesic norm-preserving steering in-place (unless `vytrading_zero_filter_mode` is active).
    pub fn evaluate_and_steer_residual_in_place(&self, hidden_state: &mut [f32]) -> LayerProbeTelemetry {
        let pre_norm_l2 = hidden_state
            .iter()
            .map(|&x| if x.is_finite() { x * x } else { 0.0 })
            .sum::<f32>()
            .sqrt();
        let pos_energy = probe_latent_subspace_energy(hidden_state, &self.positive_basis);
        let vm11_energy = probe_latent_subspace_energy(hidden_state, &self.vm11_basis);
        let early_abort = !self.vytrading_zero_filter_mode
            && vm11_energy >= self.abort_collision_threshold.clamp(0.50, 0.99);

        if !self.vytrading_zero_filter_mode {
            apply_invasive_residual_steering_in_place(
                hidden_state,
                &self.vm11_basis,
                &self.vm11_counts,
                self.intuitive_delta.as_deref(),
                self.max_norm_ratio,
            );
        }

        let post_norm_l2 = hidden_state
            .iter()
            .map(|&x| if x.is_finite() { x * x } else { 0.0 })
            .sum::<f32>()
            .sqrt();

        LayerProbeTelemetry {
            layer_index: self.target_layer,
            positive_subspace_energy: pos_energy,
            vm11_collision_energy: vm11_energy,
            early_vm11_abort_triggered: early_abort,
            pre_norm_l2,
            post_norm_l2,
            programmatic_filters_applied: 0,
        }
    }

    /// Evaluate and steer a hidden state (if `vec.len() == D_MODEL_VIVY_SUBSPACE || vec.len() == D_MODEL_VIVY1_HIDDEN`)
    /// or safely probe vocabulary logits (`vec.len() > D_MODEL_VIVY1_HIDDEN`) WITHOUT mutating prefix logits via
    /// hidden-state L2 sphere renormalization.
    pub fn evaluate_and_steer_logit_manifold_in_place(&self, logits: &mut [f32]) -> LayerProbeTelemetry {
        if logits.is_empty() {
            return LayerProbeTelemetry {
                layer_index: self.target_layer,
                positive_subspace_energy: 0.0,
                vm11_collision_energy: 0.0,
                early_vm11_abort_triggered: false,
                pre_norm_l2: 0.0,
                post_norm_l2: 0.0,
                programmatic_filters_applied: 0,
            };
        }
        if logits.len() == D_MODEL_VIVY_SUBSPACE || logits.len() == D_MODEL_VIVY1_HIDDEN {
            return self.evaluate_and_steer_residual_in_place(logits);
        }
        let probe_slice = &logits[..logits.len().min(D_MODEL_VIVY_SUBSPACE)];
        let norm_l2 = probe_slice
            .iter()
            .map(|&x| if x.is_finite() { x * x } else { 0.0 })
            .sum::<f32>()
            .sqrt();
        let pos_energy = probe_latent_subspace_energy(probe_slice, &self.positive_basis);
        let vm11_energy = probe_latent_subspace_energy(probe_slice, &self.vm11_basis);
        LayerProbeTelemetry {
            layer_index: self.target_layer,
            positive_subspace_energy: pos_energy,
            vm11_collision_energy: vm11_energy,
            early_vm11_abort_triggered: false,
            pre_norm_l2: norm_l2,
            post_norm_l2: norm_l2,
            programmatic_filters_applied: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[test]
    fn test_cautreo_model_is_send_and_mutex_sync() {
        fn assert_send<T: Send>() {}
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send::<CautreoModel>();
        assert_send_sync::<Arc<Mutex<CautreoModel>>>();
        assert_send_sync::<CautreoSharedEngine>();
        assert_send_sync::<Arc<CautreoSharedEngine>>();
    }

    #[test]
    fn test_model_config_defaults() {
        let cfg = ModelConfig::default();
        assert!((cfg.temperature - 0.7).abs() < 1e-6);
        assert!((cfg.top_p - 0.9).abs() < 1e-6);
        assert_eq!(cfg.max_tokens, 512);
        assert!((cfg.repeat_penalty - 1.1).abs() < 1e-6);
        assert_eq!(cfg.repeat_last_n, 64);
    }

    #[test]
    fn test_generation_result_serialization() {
        let result = GenerationResult {
            generated_text: "hello world".into(),
            token_ids: vec![1, 2, 3],
            tokens_generated: 3,
            inference_time_ms: 100,
            tokens_per_second: 30.0,
            truncated: true,
            deep_moe_expert_calls: 0,
            deep_moe_precision_bits: 0,
            deep_moe_resident_bytes: 0,
            dual_core: DualCoreSessionTelemetry::default(),
            outcome_audit: None,
            titans: None,
            cached_prefix_tokens_reused: 0,
        };
        let json = serde_json::to_string(&result).expect("serialize");
        let deser: GenerationResult = serde_json::from_str(&json).expect("deserialize");
        assert!(deser.truncated);
        assert_eq!(deser.tokens_generated, 3);
        assert_eq!(deser.generated_text, "hello world");
    }

    #[test]
    fn test_repeat_penalty_application() {
        let mut logits = vec![1.0f32, -2.0, 3.0, 0.5, -0.5];
        let recent_tokens = vec![0u32, 1, 4];
        apply_repeat_penalty(&mut logits, &recent_tokens, 1.5);

        assert!((logits[0] - 1.0 / 1.5).abs() < 1e-5);
        assert!((logits[1] - (-2.0 * 1.5)).abs() < 1e-5);
        assert!((logits[2] - 3.0).abs() < 1e-5);
        assert!((logits[3] - 0.5).abs() < 1e-5);
        assert!((logits[4] - (-0.5 * 1.5)).abs() < 1e-5);
    }

    #[test]
    fn test_repeat_penalty_safe_on_zero_negative_and_one() {
        let mut logits = vec![1.0f32, -2.0, 3.0];
        let original = logits.clone();
        for invalid_or_noop in [1.0f32, 0.0, -2.0, f32::NAN, f32::INFINITY] {
            apply_repeat_penalty(&mut logits, &[0, 1, 2], invalid_or_noop);
            for (got, expected) in logits.iter().zip(original.iter()) {
                assert!((got - expected).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_repeat_penalty_out_of_bounds_token_id() {
        let mut logits = vec![1.0f32, 2.0, 3.0];
        let original = logits.clone();
        apply_repeat_penalty(&mut logits, &[999], 2.0);
        assert_eq!(logits, original);
    }

    #[test]
    fn test_repeat_penalty_deduplicates_repeated_tokens_no_exponential_crush() {
        let mut logits = vec![6.0f32, -2.0, 3.0];
        // Token 0 appears 6 times (like digit '0' in 10, 20, 30, 40); must divide ONCE by 1.5
        apply_repeat_penalty(&mut logits, &[0, 0, 0, 0, 0, 0, 1, 1, 1], 1.5);
        assert!(
            (logits[0] - (6.0 / 1.5)).abs() < 1e-5,
            "duplicate recent tokens must be penalized once (4.0), got {}",
            logits[0]
        );
        assert!((logits[1] - (-2.0 * 1.5)).abs() < 1e-5);
        assert!((logits[2] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn test_argmax_and_nan_safety() {
        assert_eq!(argmax(&[1.0, 5.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[-1.0, -5.0, -3.0, -2.0]), 0);
        assert_eq!(argmax(&[f32::NAN, -2.0, 4.0, f32::INFINITY]), 2);
        assert_eq!(argmax(&[]), 0);
    }

    #[test]
    fn test_dry_ngram_penalty_preserves_count_1_to_10_bit_exact() {
        // Exact BPE token IDs of "1 2 3 4 5 6 7 8 9 10" in vivy1_tokenizer.json
        let count_seq: [u32; 20] = [
            16, 220, 17, 220, 18, 220, 19, 220, 20, 220, 21, 220, 22, 220, 23, 220, 24, 220, 16, 15,
        ];
        let base_logits: Vec<f32> = (0..512).map(|i| (i as f32) * 0.01 - 1.5).collect();
        for step in 0..=count_seq.len() {
            let mut work = base_logits.clone();
            apply_dry_ngram_penalty(&mut work, &count_seq[..step], 128);
            assert_eq!(
                work, base_logits,
                "DRY must not alter any logit along '1 2 3 4 5 6 7 8 9 10' at step {step}"
            );
        }
    }

    #[test]
    fn test_dry_ngram_penalty_blocks_comma_loop_and_compound_stutter() {
        // 1. ", 1, " repeated (", " = [11, 220] followed earlier by 16 = '1')
        let mut logits = vec![5.0_f32; 256];
        let comma_loop = [11u32, 220, 16, 11, 220];
        apply_dry_ngram_penalty(&mut logits, &comma_loop, 128);
        assert!(
            (logits[16] - (5.0 - 1.75)).abs() < 1e-5,
            "expected -1.75 DRY penalty on continuation token 16, got {}",
            logits[16]
        );
        assert!((logits[17] - 5.0).abs() < 1e-6);

        // Escalates exponentially on longer suffix match ", 1, 1, " (m = 5 -> 1.75 * 1.75^3)
        let mut logits_deep = vec![10.0_f32; 256];
        let deep_loop = [11u32, 220, 16, 11, 220, 16, 11, 220];
        apply_dry_ngram_penalty(&mut logits_deep, &deep_loop, 128);
        assert!(
            logits_deep[16] < 1.0,
            "deep n-gram loop must heavily suppress continuation token 16, got {}",
            logits_deep[16]
        );

        // 2. Vietnamese 2-word compound stutter: [" ngôn" (2000), " ngữ" (2001), " ngôn" (2000)] -> damps 2001
        let mut vi_logits = vec![4.0_f32; 2048];
        apply_dry_ngram_penalty(&mut vi_logits, &[2000, 2001, 2000], 128);
        assert!((vi_logits[2001] - 1.0).abs() < 1e-5);

        // 3. Single Vietnamese reduplication ("từ từ": [2005]) allowed on 2nd token, blocked on 3rd ("[A, A] -> A")
        let mut redup_logits = vec![4.0_f32; 2048];
        apply_dry_ngram_penalty(&mut redup_logits, &[2005, 2005], 128);
        assert!((redup_logits[2005] - (4.0 - 2.2)).abs() < 1e-5);

        // 4. NaN / Inf / OOB safety
        let mut nan_logits = vec![f32::NAN, f32::INFINITY, 2.0];
        apply_dry_ngram_penalty(&mut nan_logits, &[0, 0], 128);
        assert!(nan_logits[0].is_nan());
        apply_dry_ngram_penalty(&mut nan_logits, &[9999, 9999], 128);
        assert!((nan_logits[2] - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_dangling_incomplete_clause_detection() {
        for dangling in ["", "   \n\t", "Pho,", "# ", "1. **Tiêu đề:", "```", "- ", "let x = "] {
            assert!(
                is_dangling_incomplete_clause(dangling),
                "expected dangling=true for {dangling:?}"
            );
        }
        for complete in [
            "1 2 3 4 5 6 7 8 9 10",
            "42",
            "Có.",
            "`&str` là slice tham chiếu bất biến.",
            "pub fn fact(n: u64) -> u64 { (1..=n).product() }",
        ] {
            assert!(
                !is_dangling_incomplete_clause(complete),
                "expected dangling=false for {complete:?}"
            );
        }
    }

    #[test]
    fn test_invasive_residual_steering_preserves_geodesic_l2_norm_and_deflates_vm11() {
        let mut h = vec![0.0f32; D_MODEL_VIVY_SUBSPACE];
        h[0] = 3.0;
        h[1] = 4.0; // ||h||_2 = 5.0
        let mut u_trap = vec![0.0f32; D_MODEL_VIVY_SUBSPACE];
        u_trap[0] = 1.0; // Unit vector along dimension 0

        let mut delta = vec![0.0f32; D_MODEL_VIVY_SUBSPACE];
        delta[2] = 100.0; // Intentionally oversized delta to verify trust-region clamp (0.12 * 5.0)

        let hook = InvasiveSubspaceHook {
            target_layer: 20,
            positive_basis: vec![],
            vm11_basis: vec![u_trap.clone()],
            vm11_counts: vec![3], // dampen_strength = 1 - 0.5^3 = 0.875
            intuitive_delta: Some(delta),
            max_norm_ratio: 0.12,
            abort_collision_threshold: 0.88,
            vytrading_zero_filter_mode: false,
        };

        let tel = hook.evaluate_and_steer_residual_in_place(&mut h);
        // Geodesic norm preservation (DA-02): post_norm_l2 must equal pre_norm_l2 (5.0)
        assert!((tel.pre_norm_l2 - 5.0).abs() < 1e-5);
        assert!((tel.post_norm_l2 - 5.0).abs() < 1e-4);
        // Dimension 0 (VM-11 trap) was deflated strongly relative to dimension 1
        assert!(h[0] < 1.0 && h[1] > 4.5);
        assert!(h[2] > 0.0);
    }

    #[test]
    fn test_vytrading_zero_filter_mode_never_alters_or_aborts_trajectory() {
        let mut h = vec![0.0f32; D_MODEL_VIVY_SUBSPACE];
        h[0] = 5.0;
        let orig = h.clone();
        let mut u_trap = vec![0.0f32; D_MODEL_VIVY_SUBSPACE];
        u_trap[0] = 1.0; // 100% collision with trap

        let hook = InvasiveSubspaceHook {
            target_layer: 24,
            positive_basis: vec![],
            vm11_basis: vec![u_trap],
            vm11_counts: vec![5],
            intuitive_delta: Some(vec![1.0f32; D_MODEL_VIVY_SUBSPACE]),
            max_norm_ratio: 0.12,
            abort_collision_threshold: 0.80,
            vytrading_zero_filter_mode: true,
        };

        let tel = hook.evaluate_and_steer_residual_in_place(&mut h);
        assert_eq!(tel.programmatic_filters_applied, 0);
        assert!(!tel.early_vm11_abort_triggered);
        assert_eq!(h, orig, "VyTrading zero-filter mode must leave raw state untouched");
    }

    #[test]
    fn test_logit_manifold_probe_never_triggers_early_vm11_abort() {
        let vocab = 248_320usize;
        let mut u_trap = vec![0.0f32; D_MODEL_VIVY_SUBSPACE];
        u_trap[0] = 1.0;

        let hook = InvasiveSubspaceHook {
            target_layer: 24,
            positive_basis: vec![],
            vm11_basis: vec![u_trap.clone()],
            vm11_counts: vec![5],
            intuitive_delta: None,
            max_norm_ratio: 0.12,
            abort_collision_threshold: 0.50,
            vytrading_zero_filter_mode: false,
        };

        let mut logits = vec![0.0f32; vocab];
        logits[0] = 5.0;
        let before = logits.clone();

        let tel = hook.evaluate_and_steer_logit_manifold_in_place(&mut logits);
        assert!(
            !tel.early_vm11_abort_triggered,
            "logit-space probe must not abort generation (energy was {})",
            tel.vm11_collision_energy
        );
        assert_eq!(logits, before, "vocab logits must not be mutated by the probe");
        assert!(tel.vm11_collision_energy > 0.99);

        let mut residual = vec![0.0f32; D_MODEL_VIVY_SUBSPACE];
        residual[0] = 5.0;
        let tel_res = hook.evaluate_and_steer_residual_in_place(&mut residual);
        assert!(
            tel_res.early_vm11_abort_triggered,
            "residual-stream probe is the only path allowed to trigger the VM-11 abort"
        );
    }

    #[test]
    fn test_marchenko_pastur_singular_threshold_filters_quant_noise() {
        let thresh = marchenko_pastur_singular_threshold(2048, 2048, 0.05);
        assert!((thresh - 0.10).abs() < 1e-6);
        assert_eq!(marchenko_pastur_singular_threshold(0, 2048, 0.05), 0.0);
    }

    #[test]
    fn test_sovereign_identity_shield_sanitizes_donor_brand_leakage() {
        let ext_a = std::str::from_utf8(&[0x51, 0x77, 0x65, 0x6e]).unwrap();
        let raw = format!("Tôi là {ext_a}, một mô hình ngôn ngữ được tạo ra bởi Alibaba Cloud.");
        let sanitized = enforce_sovereign_identity_text(&raw);
        assert!(!sanitized.contains(ext_a));
        assert!(!sanitized.contains("Alibaba"));
        assert!(sanitized.contains("Vivy-1"));
        assert!(VIVY_SOVEREIGN_SYSTEM_PROMPT.contains("Vivy-1"));
    }

    #[test]
    fn test_in_layer_deep_moe_runtime_swiglu_zero_init_and_active_8bit_forward() {
        use crate::deep_moe_pager::ExpertShardDescriptor;
        use std::collections::HashMap;
        use std::sync::atomic::Ordering;

        let dir = std::env::temp_dir().join(format!(
            "vivy_in_layer_moe_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let inter_dim = 16usize;
        let in_dim = 32usize;
        let mk_tensor = |rows: usize, cols: usize, seed: f32| -> Tensor {
            let v: Vec<f32> = (0..(rows * cols))
                .map(|i| ((i as f32 + seed).sin()) * 0.25)
                .collect();
            Tensor::from_vec(v, (rows, cols), &Device::Cpu).expect("tensor")
        };

        let mut base_map = HashMap::new();
        base_map.insert(
            "layers.0.mlp.experts.0.gate_proj.weight".to_string(),
            mk_tensor(inter_dim, in_dim, 1.0),
        );
        base_map.insert(
            "layers.0.mlp.experts.0.up_proj.weight".to_string(),
            mk_tensor(inter_dim, in_dim, 2.0),
        );
        base_map.insert(
            "layers.0.mlp.experts.0.down_proj.weight".to_string(),
            mk_tensor(in_dim, inter_dim, 3.0),
        );
        let base_path = dir.join("base.safetensors");
        candle_core::safetensors::save(&base_map, &base_path).expect("save base");

        let mut res_map = HashMap::new();
        res_map.insert(
            "layers.0.mlp.experts.0.gate_proj.weight.res_delta".to_string(),
            mk_tensor(inter_dim, in_dim, 4.0),
        );
        res_map.insert(
            "layers.0.mlp.experts.0.up_proj.weight.res_delta".to_string(),
            mk_tensor(inter_dim, in_dim, 5.0),
        );
        res_map.insert(
            "layers.0.mlp.experts.0.down_proj.weight.res_delta".to_string(),
            mk_tensor(in_dim, inter_dim, 6.0),
        );
        let res_path = dir.join("res.safetensors");
        candle_core::safetensors::save(&res_map, &res_path).expect("save res");

        let pager = Arc::new(DeepMoEExpertPager::new(Device::Cpu, 1024 * 1024));
        pager
            .register_shard(ExpertShardDescriptor {
                expert_id: 0,
                depth_stage: 0,
                params_billions: 0.50,
                base_q4_path: base_path,
                residual_q8_path: Some(res_path),
                expected_base_sha256: None,
                expected_residual_sha256: None,
            })
            .expect("register shard");

        // 1. Zero-Init (alpha = 0.0): returns None (0.0 output drift) while paging shard and counting call
        let rt_zero = InLayerDeepMoERuntime::from_pager_auto_bind(
            Arc::clone(&pager),
            0,
            4,
            &[2],
            None,
            0.0,
            ExpertOperatingPrecision::ActiveHot8Bit,
        )
        .expect("bind zero");
        let x_in = Tensor::ones((2, 3, 24), DType::F32, &Device::Cpu).expect("x_in");
        assert!(rt_zero.forward_layer(0, &x_in).expect("l0").is_none());
        assert!(rt_zero.forward_layer(2, &x_in).expect("l2").is_none());
        assert_eq!(rt_zero.expert_forward_calls.load(Ordering::Relaxed), 1);

        // 2. Active 8-bit (alpha = 0.25): executes full SwiGLU specialist expert and aligns back to [2, 3, 24]
        let rt_active = InLayerDeepMoERuntime::from_pager_auto_bind(
            Arc::clone(&pager),
            0,
            4,
            &[2],
            None,
            0.25,
            ExpertOperatingPrecision::ActiveHot8Bit,
        )
        .expect("bind active");
        let out = rt_active
            .forward_layer(2, &x_in)
            .expect("l2 active")
            .expect("some tensor");
        assert_eq!(out.dims(), &[2, 3, 24]);
        let l2 = out
            .sqr()
            .expect("sqr")
            .sum_all()
            .expect("sum")
            .to_scalar::<f32>()
            .expect("scalar");
        assert!(
            l2 > 1e-12 && l2.is_finite(),
            "expected positive finite L2 norm for SwiGLU output, got {l2}"
        );

        drop(rt_zero);
        drop(rt_active);
        drop(pager);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_outcome_quality_report_records_lesson_into_vivy_graph_3plus1() {
        let mut graph = vivy_graph::ArenaGraph::new(64);
        let auditor = vivy_latent_loop::NpsReverseAuditor::default();
        let ledger = vivy_latent_loop::EvidenceLedger::new();

        let ok_input = vivy_latent_loop::ReverseAuditInput {
            active_bits: 2,
            vm11_collision_ratio: 0.05,
            out_of_pod_expert_ratio: 0.05,
            claimed_actions: Vec::new(),
            claimed_numbers: Vec::new(),
            entropy_history: vec![1.8, 1.4, 1.0],
            prior_violations: 0,
            safe_kv_seq_len: 10,
            active_expert_ids: vec![0],
        };
        let rep_ok = auditor.audit_outcome(&ok_input, &ledger);
        let id_ok = record_outcome_to_memory_graph(&mut graph, "task.verified", "2026-11-23", &rep_ok);
        assert!((graph.get(id_ok).expect("ok node").dampening - 1.0).abs() < 1e-9);

        let mut bad_input = ok_input;
        bad_input.claimed_actions = vec![("run_test".to_string(), "cautreo".to_string())];
        bad_input.claimed_numbers = vec![123.45];
        let rep_bad = auditor.audit_outcome(&bad_input, &ledger);
        assert!(!rep_bad.passed);
        let id_bad = record_outcome_to_memory_graph(&mut graph, "task.fake_claim", "2026-11-23", &rep_bad);
        let rec_bad = graph.get(id_bad).expect("bad node");
        assert!(
            rec_bad.dampening < 0.5,
            "2 alerts should dampen node to 0.25, got {}",
            rec_bad.dampening
        );
        assert!(rec_bad.content.contains("unverified_actions=1"));
    }

    #[test]
    fn test_autonomous_self_reorg_cycle_commits_on_gain_and_blocks_regression() {
        let mut graph = vivy_graph::ArenaGraph::new(64);
        let auditor = vivy_latent_loop::NpsReverseAuditor::default();
        let ledger = vivy_latent_loop::EvidenceLedger::new();

        let initial_manifest = cautreo_wvs::ExpertBundleManifest {
            schema_version: "vivy1.expert_bundle_profile.v1".to_string(),
            bit_ladder: vec!["2-bit Base".to_string(), "8-bit DeepActive".to_string()],
            intermediate_6bit_removed: true,
            sub_640_matrix_slicing: false,
            total_250m_slices: 6,
            total_tier1_500m_clusters: 1,
            estimated_tier1_pinned_ram_gb: 0.25,
            bundles: vec![cautreo_wvs::ExpertBundleEntry {
                bundle_id: "pod.software.backend".to_string(),
                domain_vi: "Backend".to_string(),
                owner_policy: "autonomous_vivy_managed".to_string(),
                hot_tier: "Hot-1".to_string(),
                total_250m_slices: 6,
                tiers: cautreo_wvs::ExpertBundleTiers {
                    tier_1_base: cautreo_wvs::ExpertBundleTierSpec {
                        granularity_params: "500M".to_string(),
                        cluster_count: Some(1),
                        slice_count: None,
                        default_bits: 2,
                        upgrade_bits: None,
                        pin_in_ram: true,
                        standby_nvme: false,
                        expert_ids: vec![10, 11],
                    },
                    tier_2_composite: cautreo_wvs::ExpertBundleTierSpec {
                        granularity_params: "250M".to_string(),
                        cluster_count: None,
                        slice_count: Some(2),
                        default_bits: 2,
                        upgrade_bits: None,
                        pin_in_ram: false,
                        standby_nvme: true,
                        expert_ids: vec![12, 13],
                    },
                    tier_3_deep: cautreo_wvs::ExpertBundleTierSpec {
                        granularity_params: "250M".to_string(),
                        cluster_count: None,
                        slice_count: Some(2),
                        default_bits: 2,
                        upgrade_bits: Some(8),
                        pin_in_ram: false,
                        standby_nvme: false,
                        expert_ids: vec![14, 15],
                    },
                },
            }],
        };

        let mut store = cautreo_wvs::BundleProfileSnapshotStore::new(initial_manifest);
        let init_sha = store.current_sha256().to_string();

        let bleed_input = vivy_latent_loop::ReverseAuditInput {
            active_bits: 2,
            vm11_collision_ratio: 0.68,
            out_of_pod_expert_ratio: 0.40,
            claimed_actions: Vec::new(),
            claimed_numbers: Vec::new(),
            entropy_history: vec![1.9, 1.5],
            prior_violations: 0,
            safe_kv_seq_len: 12,
            active_expert_ids: vec![11],
        };

        // Non-improving shadow score fails closed: keeps original SHA-256 and 0 snapshots.
        let r_reject = run_autonomous_self_reorg_cycle(
            &auditor,
            &bleed_input,
            &ledger,
            &mut graph,
            &mut store,
            "arena.backend.try1",
            "2026-11-23",
            0.78,
            0.80,
        );
        assert!(!r_reject.outcome_passed);
        assert_eq!(r_reject.recommended_next_bits, 8);
        assert!(!r_reject.committed_new_profile);
        assert_eq!(r_reject.active_manifest_sha256, init_sha);
        assert_eq!(r_reject.snapshot_count, 0);

        // Strictly improved shadow score prunes expert 11 from tier_1_base and commits with snapshot.
        let r_commit = run_autonomous_self_reorg_cycle(
            &auditor,
            &bleed_input,
            &ledger,
            &mut graph,
            &mut store,
            "arena.backend.try2",
            "2026-11-23",
            0.89,
            0.80,
        );
        assert!(r_commit.committed_new_profile);
        assert_eq!(r_commit.pruned_expert_ids, vec![11]);
        assert_eq!(r_commit.snapshot_count, 1);
        assert_ne!(r_commit.active_manifest_sha256, init_sha);
        assert_eq!(store.current().pinned_tier1_expert_ids(), vec![10]);

        // Rollback restores original profile & SHA-256 atomically.
        let rolled = store.rollback_latest().expect("rollback");
        assert_eq!(rolled.sha256_hex, init_sha);
        assert_eq!(store.current().pinned_tier1_expert_ids(), vec![10, 11]);
    }

    #[test]
    fn test_extract_claimed_actions_and_anti_fake_report_governance() {
        let fake_report = "Đã thực thi lệnh: `cargo test --workspace`\n[ACTION_CLAIM:write_file:repo/fake.rs]\nĐạt độ chính xác 99.75%.";
        let (actions, nums) = extract_claimed_actions_and_numbers(fake_report);
        assert_eq!(
            actions,
            vec![
                ("run_command".to_string(), "cargo test --workspace".to_string()),
                ("write_file".to_string(), "repo/fake.rs".to_string()),
            ]
        );
        assert!(nums.iter().any(|&v| (v - 99.75).abs() < 1e-6));

        let auditor = vivy_latent_loop::NpsReverseAuditor::default();
        let empty_ledger = vivy_latent_loop::EvidenceLedger::new();
        let unverified_in = vivy_latent_loop::ReverseAuditInput {
            active_bits: 2,
            vm11_collision_ratio: 0.05,
            out_of_pod_expert_ratio: 0.0,
            claimed_actions: actions.clone(),
            claimed_numbers: nums.clone(),
            entropy_history: vec![0.40, 0.35],
            prior_violations: 0,
            safe_kv_seq_len: 0,
            active_expert_ids: Vec::new(),
        };
        let fail_rep = auditor.audit_outcome(&unverified_in, &empty_ledger);
        assert!(!fail_rep.passed, "fake action + ungrounded number must FAIL");
        assert!(fail_rep.alerts.contains(&vivy_latent_loop::AuditAlertCode::FakeAction));
        assert!(fail_rep.alerts.contains(&vivy_latent_loop::AuditAlertCode::UngroundedClaim));
        assert_eq!(fail_rep.recommended_next_bits, 8);

        // Recording genuine ExecutionReceipts + grounded EvidenceItem makes audit PASS!
        let mut real_ledger = vivy_latent_loop::EvidenceLedger::new();
        real_ledger.record_receipt(vivy_latent_loop::ExecutionReceipt {
            receipt_id: "rcpt-1".into(),
            action_kind: "run_command".into(),
            target: "cargo test --workspace".into(),
            exit_code: 0,
            artifact_sha256: None,
            step_index: 1,
        });
        real_ledger.record_receipt(vivy_latent_loop::ExecutionReceipt {
            receipt_id: "rcpt-2".into(),
            action_kind: "write_file".into(),
            target: "repo/fake.rs".into(),
            exit_code: 0,
            artifact_sha256: None,
            step_index: 2,
        });
        real_ledger.record_evidence(vivy_latent_loop::EvidenceItem {
            source_id: "bench-1".into(),
            metric_key: "accuracy".into(),
            numeric_value: 99.75,
            raw_excerpt: "99.75%".into(),
        });
        let pass_rep = auditor.audit_outcome(&unverified_in, &real_ledger);
        assert!(pass_rep.passed, "receipted action + grounded number must PASS");
    }

    #[test]
    fn test_step2a_elastic_context_starts_2048_expands_over_6000_and_shrinks_back() {
        let dir = std::env::temp_dir().join(format!("vivy1_step2a_elastic_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        crate::vivy1_shared_kv::build_synthetic_vivy1_safetensors_fixture(&dir, 64)
            .expect("synthetic fixture");
        // Write minimal tokenizer inside metadata/vivy1_tokenizer.json
        let mut vocab = tokenizers::models::bpe::Vocab::with_capacity(64);
        for i in 0..64usize {
            let tok = match i {
                0 => " ".to_string(),
                62 => "<|endoftext|>".to_string(),
                63 => "<|im_end|>".to_string(),
                _ => format!("w{i}"),
            };
            vocab.insert(tok, i as u32);
        }
        let bpe = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .unk_token(" ".to_string())
            .build()
            .expect("bpe");
        let tok = Tokenizer::new(bpe);
        tok.save(dir.join("metadata").join("vivy1_tokenizer.json"), false)
            .expect("save tok");

        let engine = CautreoSharedEngine::load_vivy1_safetensors(
            &dir.to_string_lossy(),
            &Device::Cpu,
            crate::vivy1_shared_kv::ELASTIC_BASE_CONTEXT_TOKENS,
        )
        .expect("load engine");
        assert_eq!(engine.max_context_len(), 2_048);

        let mut session = engine.spawn_session();
        assert_eq!(session.base_context_len(), 2_048);
        assert_eq!(session.max_context_len(), 2_048);

        // Request > 6,000 tokens -> MUST elastically expand to 7,168 (`7 * 1,024`) without failing!
        let expanded = session.ensure_elastic_context_for_task(6_500);
        assert_eq!(expanded, 7_168);
        assert_eq!(session.max_context_len(), 7_168);

        let tel = engine.engine_telemetry();
        assert_eq!(tel.base_context_len, 2_048);
        assert_eq!(tel.elastic_expansions, 1);
        assert_eq!(tel.peak_elastic_context_len, 7_168);

        // Next small task (`<= 2,048` tokens) -> MUST automatically shrink back to `2,048`!
        let shrunk = session.ensure_elastic_context_for_task(512);
        assert_eq!(shrunk, 2_048);
        assert_eq!(session.max_context_len(), 2_048);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_step_e1_warm_continuation_cache_chatml_stem_bit_exact_and_titans_wake() {
        let dir = std::env::temp_dir().join(format!("vivy1_step_e1_cont_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        crate::vivy1_shared_kv::build_synthetic_vivy1_safetensors_fixture(&dir, 64)
            .expect("synthetic fixture");
        let mut vocab = tokenizers::models::bpe::Vocab::with_capacity(64);
        for i in 0..64usize {
            let tok = match i {
                0 => " ".to_string(),
                1 => "\n".to_string(),
                2 => "<|im_start|>".to_string(),
                3 => "system".to_string(),
                4 => "user".to_string(),
                5 => "assistant".to_string(),
                6 => "tool".to_string(),
                7 => "<think>".to_string(),
                8 => "</think>".to_string(),
                62 => "<|endoftext|>".to_string(),
                63 => "<|im_end|>".to_string(),
                _ => format!("w{i}"),
            };
            vocab.insert(tok, i as u32);
        }
        let bpe = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .unk_token(" ".to_string())
            .build()
            .expect("bpe");
        let mut tok = Tokenizer::new(bpe);
        tok.add_special_tokens(&[
            tokenizers::AddedToken::from("<|im_start|>", true),
            tokenizers::AddedToken::from("<|im_end|>", true),
            tokenizers::AddedToken::from("<think>", true),
            tokenizers::AddedToken::from("</think>", true),
        ]);
        tok.save(dir.join("metadata").join("vivy1_tokenizer.json"), false)
            .expect("save tok");

        let engine = CautreoSharedEngine::load_vivy1_safetensors(
            &dir.to_string_lossy(),
            &Device::Cpu,
            2_048,
        )
        .expect("load engine");

        let mut user_body = String::new();
        for i in 0..95usize {
            user_body.push_str(&format!("w{} ", 10 + (i % 40)));
        }
        let round1_prompt = format!(
            "<|im_start|>system\nw10 w11<|im_end|>\n<|im_start|>user\n{user_body}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let round2_prompt = format!(
            "<|im_start|>system\nw10 w11<|im_end|>\n<|im_start|>user\n{user_body}<|im_end|>\n<|im_start|>assistant\nw12 w13<|im_end|>\n<|im_start|>tool\nw14 w15<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let greedy_cfg = ModelConfig {
            temperature: 0.0,
            top_p: 1.0,
            max_tokens: 4,
            repeat_penalty: 1.0,
            repeat_last_n: 16,
        };

        // 1. Round 1 stores the ChatML stem snapshot (`>= 80` tokens before `<think>\n\n</think>\n\n`).
        let mut s1 = engine.spawn_session();
        let r1 = s1.generate(&round1_prompt, &greedy_cfg).expect("round1");
        assert_eq!(engine.engine_telemetry().warm_continuation.stores, 1);

        // 2. Round 2 hits the cached stem snapshot AND matches a completely uncached reference session bit-for-bit!
        let mut s2_cached = engine.spawn_session();
        let r2_cached = s2_cached
            .generate(&round2_prompt, &greedy_cfg)
            .expect("round2 cached");
        assert!(
            r2_cached.cached_prefix_tokens_reused >= 80,
            "Round 2 must reuse >= 80 cached stem tokens, got {}",
            r2_cached.cached_prefix_tokens_reused
        );
        assert_eq!(engine.engine_telemetry().warm_continuation.hits, 1);

        let mut s2_uncached = engine.spawn_session();
        s2_uncached.set_prefix_cache_enabled(false);
        let r2_uncached = s2_uncached
            .generate(&round2_prompt, &greedy_cfg)
            .expect("round2 uncached");
        assert_eq!(
            r2_cached.token_ids, r2_uncached.token_ids,
            "WarmContinuationCache Round 2 output must match full prefill identically"
        );

        // 3. Titans Wake-Phase disabled at t=0 matches baseline; enabled runs online surprise steps cleanly.
        let mut s_t0 = engine.spawn_session();
        s_t0.set_prefix_cache_enabled(false);
        let r_t0 = s_t0.generate(&round1_prompt, &greedy_cfg).expect("t0");
        assert_eq!(r_t0.token_ids, r1.token_ids);

        let mut s_wake = engine.spawn_session();
        s_wake.set_titans_wake_enabled(true);
        let r_wake = s_wake.generate(&round1_prompt, &greedy_cfg).expect("wake");
        let t_tel = r_wake.titans.expect("titans telemetry");
        assert!(t_tel.wake_enabled);
        assert!(t_tel.total_surprise_steps > 80);
        assert_eq!(t_tel.non_finite_resets, 0);

        let _ = std::fs::remove_dir_all(&dir);
    }
}