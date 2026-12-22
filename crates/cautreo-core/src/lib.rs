//! `cautreo-core` — Sovereign `Vivy-1-180B` Safetensors Inference Engine (`Cautreo v3`).
//!
//! This crate provides:
//! 1. **Zero-Mmap Safetensors Shards Loading**: Load `Vivy-1-180B` (`52` backbone + `96` `packed_q2` expert shards)
//! 2. **Forward Pass**: 4-Stream `mHC` + `Gated-DeltaNet` + Gated `Full-Attention` + `packed_q2` Sparse MoE
//! 3. **NPS Injection**: Inject NPS Command Vector into inference logits
//! 4. **VM-11 Masking**: Suppress falsified tokens (penalty = -10000)
//! 5. **N-Thread Scheduling**: Run N concurrent reasoning threads across multiple rounds
//!
//! # Architecture
//!
//! ```text
//! ┌────────────────────────────────────────────────────────┐
//! │ cautreo-core (Cautreo v3)                              │
//! │                                                        │
//! │  ┌──────────────────┐   ┌────────────────────────────┐ │
//! │  │ ModelLoader      │──▶│ Vivy1ImmutableWeights      │ │
//! │  │ (.safetensors)   │   │ (mHC + DeltaNet + Q2 MoE)  │ │
//! │  └──────────────────┘   └────────────────────────────┘ │
//! │                                                        │
//! │  ┌──────────────────┐   ┌────────────────────────────┐ │
//! │  │ NPS Injector     │──▶│ 16D Logit Steering         │ │
//! │  └──────────────────┘   └────────────────────────────┘ │
//! │                                                        │
//! │  ┌──────────────────┐   ┌────────────────────────────┐ │
//! │  │ VM-11 Mask       │──▶│ Falsified Token Suppress   │ │
//! │  └──────────────────┘   └────────────────────────────┘ │
//! └────────────────────────────────────────────────────────┘
//! ```

pub mod deep_moe_pager;
pub mod dense_int8;
pub mod qwen38;
pub mod qwen38_mtp;
pub mod qwen38_spec;
pub mod qwen38_streams;
pub mod epistemic_atlas;
pub mod freeze_lease;
pub mod model_loader;
pub mod mtp_speculative;
pub mod multi_agent_speculative_exec;
pub mod n_thread_solver;
pub mod pod_pack;
pub mod pure_q2_engine;

pub use multi_agent_speculative_exec::{
    map_faction_to_audit_role, AgentSpeculativeStepInput, BatchedAgentDecodeRef,
    BatchedAgentLayerResult, MultiAgentSpeculativeCoordinator, MultiAgentSpeculativeTelemetryC,
    MultiAgentStepReceipt, MultiAgentStepResolution,
};

pub use mtp_speculative::{
    decode_self_speculative_mtp_loop, verify_mtp_batch_greedy_lossless, MtpSpeculativeTelemetryC,
    SelfSpeculativeDrafter, DEFAULT_MTP_MAX_DRAFT_K, MTP_JOURNAL_HARD_CAP_BYTES,
};
pub mod specialist_forge;
pub mod titans_fast_weights;
pub mod tri_layer_membrane;
pub mod vivy1_shared_kv;
pub mod vulkan_uma;

pub use tri_layer_membrane::{
    BlackboardPacket, BlackboardRejectReason, BlackboardTag, CloneFactionRole,
    IsolatedCloneWorkspace, MembraneLaneMode, MembraneTelemetryC, TaggedBlackboard,
    TriLayerMemoryMembrane, DEFAULT_MAX_BLACKBOARD_PACKET_BYTES,
};

pub use titans_fast_weights::{
    TitansFastWeightAdapter, TitansSessionBank, TitansSessionTelemetry, TitansStepReceiptC,
    TitansWakeConfigC, DEFAULT_TITANS_ANCHOR_LAYERS, DEFAULT_TITANS_D_MODEL, DEFAULT_TITANS_RANK,
};

pub use pure_q2_engine::{
    build_or_verify_pure_q2_backbone, decode_single_q2_g32_f16_row,
    eval_q2_g32_f16_zero_decompress, eval_swiglu_q2_block32_spiking, f16_bits_to_f32_scalar,
    f32_to_f16_bits_rne, quantize_group32_ls_q2_f16, Block32ColumnTiledQ2, Block32SpikingStats,
    PureQ2BackboneManifest, PureQ2ShardEntry,
};
pub use freeze_lease::{
    ExecutionReceipt as FreezeLeaseReceipt, FreezeLease, HardwareEnvelope, ProtectedZoneKind,
};

pub use deep_moe_pager::{
    packed_q2_linear_f32, unpack_q2_packed_tensor, unpack_q2_slice_f32, unpack_q4_nibble_tensor,
    ActiveExpertHandle, DeepMoEExpertPager, ExpertOperatingPrecision, ExpertShardDescriptor,
    PagingTelemetry, TaskPodRouteDecision, TaskPodRouter,
};
pub use epistemic_atlas::{
    build_epistemic_vivy_graph, build_pod_index_2d_v3, canonical_15_query_pod_audit_suite,
    canonical_7_pod_calibration_suite, canonical_multi_probe_calibration_suite,
    compute_flat_manifest_separation_on_2d, compute_pod_separation_score,
    compute_pod_separation_score_2d, extract_domain_signature_512,
    reorganize_bundle_manifest_from_mass, stage1_commit_or_keep_manifest, DomainEpistemicSummary,
    DomainProbeSpec, DomainSignatureProfile, ExpertPodIndex2DV3, OrchestratorDispatchPlan,
    OrchestratorExecutionTier, PodAudit2DReport, PodAuditGroupSummary, PodAuditQueryRecord,
    TrackEngineerClusterSpec, TriCoreDispatchDecision, TriCoreRoleInversionOrchestrator,
    Vivy1EpistemicAtlas, VivyEndogenousOrchestrator, POD_INDEX_2D_V3_SCHEMA,
};
pub use specialist_forge::{
    export_forged_q2_and_svd_safetensors, quantize_matrix_to_packed_q2, reconstruct_uv_product,
    svd_subspace_split_expert, ties_svd_merge_experts, truncated_subspace_svd_f32,
    ForgedSpecialistReceipt, UnpackedSwiGluExpert,
};
pub use model_loader::{
    build_sovereign_identity_vm11_mask, canonical_vivy_system_chat_prefix,
    enforce_sovereign_identity_text, extract_claimed_actions_and_numbers,
    record_outcome_to_memory_graph, run_autonomous_self_reorg_cycle, CautreoModel,
    CautreoSharedEngine, GenerationResult, ModelConfig, SelfReorgCycleReceipt,
    VivyEngineTelemetry, WarmContinuationCache, WarmContinuationTelemetry,
    DEFAULT_VIVY1_NVME_CACHE_DIR, DEFAULT_VIVY1_TOKENIZER_JSON, VIVY_SOVEREIGN_SYSTEM_PROMPT,
};
pub use vivy1_shared_kv::{
    apply_reverse_audit_to_kv, build_synthetic_vivy1_safetensors_fixture, BackboneLoadMode,
    BranchDeltaSsmState, DualCoreEngineTelemetry, DualCoreSessionTelemetry, EpistemicProbeTelemetry,
    InLayerDeepMoERuntime, LayerMoEBinding, LoReftAnchorBridge, SharedInferenceSlabArena,
    SingleOutputTokenCompiler, SwigluSleepAtomic, SwigluSleepTelemetry, Vivy1HyperParams,
    Vivy1ImmutableWeights, Vivy1SessionKv, DUAL_CORE_ANCHOR_LAYERS, REAL_VIVY_500M_V2_SAFETENSORS,
    TRICORE_ANCHOR_LAYERS_5,
};
pub use vulkan_uma::{VulkanEngineTelemetry, VulkanPinnedF16Matrix, VulkanUmaEngine};
pub use vivy_firewall::{
    apply_nps_bias_slice, dot_f32_unrolled8, AsyncNpuScorerWorker, NpsAuthorityLabel,
    NpsCommandVector, NpsCore500MController, NpsCoreDecision, NpsExecutiveDirectiveC,
    NpsExecutiveGovernor, NpuBridgeTelemetry, ThreadRole,
};
pub use vivy_latent_loop::{
    AuditAlertCode, EvidenceItem, EvidenceLedger, ExecutionReceipt, NpsReverseAuditor,
    NpsSupervisionMode, OutcomeQualityReport, ReverseAuditInput, ReverseAuditVerdict,
    ReverseIntervention,
};

use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use rand::Rng;
use rand::RngExt;

// NOTE: Model configuration is defined in `model_loader::ModelConfig` and generation
// telemetry is defined in `model_loader::GenerationResult`.

/// VM-11 token mask — which tokens are falsified and should be suppressed.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Vm11TokenMask {
    /// Penalty applied to falsified tokens in logit space.
    pub penalty: f32,
    /// Indices of falsified tokens.
    pub falsified_token_ids: Vec<u32>,
}

impl Default for Vm11TokenMask {
    fn default() -> Self {
        Self {
            penalty: -10000.0,
            falsified_token_ids: Vec::new(),
        }
    }
}

/// Diagnostic receipt reporting compile-time `--features cuda` status and runtime GPU availability.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct CudaRuntimeDiagnostic {
    /// Whether `cautreo-runtime` was compiled with `--features cuda`.
    pub compiled_with_cuda_feature: bool,
    /// Whether a CUDA GPU device (`Device::new_cuda(0)`) is available at runtime.
    pub runtime_cuda_available: bool,
    /// Active selected device description (`"Cuda(0)"` or `"Cpu"`).
    pub selected_device: String,
    /// Human-readable status or fallback reason.
    pub status_detail: String,
}

/// Probe compile-time `--features cuda` and runtime GPU device availability.
#[must_use]
pub fn probe_cuda_feature_and_device() -> CudaRuntimeDiagnostic {
    #[cfg(feature = "cuda")]
    {
        match Device::new_cuda(0) {
            Ok(dev) => CudaRuntimeDiagnostic {
                compiled_with_cuda_feature: true,
                runtime_cuda_available: true,
                selected_device: format!("{dev:?}"),
                status_detail: "CUDA feature enabled and GPU 0 initialized".to_string(),
            },
            Err(e) => CudaRuntimeDiagnostic {
                compiled_with_cuda_feature: true,
                runtime_cuda_available: false,
                selected_device: "Cpu".to_string(),
                status_detail: format!("CUDA feature enabled but runtime GPU 0 unavailable: {e}"),
            },
        }
    }
    #[cfg(not(feature = "cuda"))]
    {
        CudaRuntimeDiagnostic {
            compiled_with_cuda_feature: false,
            runtime_cuda_available: false,
            selected_device: "Cpu".to_string(),
            status_detail: "Compiled without --features cuda (CPU fallback active)".to_string(),
        }
    }
}

/// Select the best available device.
///
/// Tries CUDA GPU 0 first, falls back to CPU.
pub fn select_device() -> Result<Device> {
    #[cfg(feature = "cuda")]
    {
        match Device::new_cuda(0) {
            Ok(dev) => {
                tracing::info!(target: "cautreo_runtime", "selected CUDA GPU 0");
                return Ok(dev);
            }
            Err(e) => {
                tracing::warn!(
                    target: "cautreo_runtime",
                    error = %e,
                    "CUDA unavailable, falling back to CPU"
                );
            }
        }
    }
    tracing::info!(target: "cautreo_runtime", "selected CPU device");
    Ok(Device::Cpu)
}

/// Apply NPS command vector as a bias to 2D `[batch, vocab]` tensor logits.
///
/// `projection_weights` is an optional learned projection matrix of shape
/// `[vocab_size][16]` loaded from the fine-tuned 500M NPS model. If `None`,
/// NPS bias is skipped (no effect on logits).
pub fn apply_nps_bias(
    logits: &Tensor,
    nps_cmd: &NpsCommandVector,
    projection_weights: Option<&[[f32; 16]]>,
) -> Result<Tensor> {
    let (_batch, vocab_size) = logits.dims2().context("logits must be 2D [batch, vocab]")?;

    if projection_weights.is_none() {
        return Ok(logits.clone());
    }

    let mut bias_data = vec![0.0f32; vocab_size];
    apply_nps_bias_slice(&mut bias_data, nps_cmd, projection_weights)?;

    let bias_tensor = Tensor::from_vec(bias_data, (1, vocab_size), logits.device())?;
    let biased = logits.broadcast_add(&bias_tensor)?;
    Ok(biased)
}

/// Apply VM-11 falsification mask in-place to a 1D CPU logit slice (zero heap allocation).
pub fn apply_vm11_mask_slice(logits: &mut [f32], mask: &Vm11TokenMask) {
    if mask.falsified_token_ids.is_empty() || logits.is_empty() {
        return;
    }
    let vocab_size = logits.len();
    let penalty = if mask.penalty.is_finite() {
        mask.penalty
    } else {
        -10000.0
    };
    for &token_id in &mask.falsified_token_ids {
        let idx = token_id as usize;
        if idx < vocab_size {
            logits[idx] += penalty;
        } else {
            tracing::warn!(
                target: "cautreo_runtime",
                token_id,
                vocab_size,
                "VM-11 falsified token_id out of range, ignored"
            );
        }
    }
}

/// Apply VM-11 falsification mask to 2D `[batch, vocab]` tensor logits.
///
/// Falsified tokens receive a massive negative penalty, effectively
/// removing them from the sampling distribution.
pub fn apply_vm11_mask(logits: &Tensor, mask: &Vm11TokenMask) -> Result<Tensor> {
    if mask.falsified_token_ids.is_empty() {
        return Ok(logits.clone());
    }

    let (_batch, vocab_size) = logits.dims2().context("logits must be 2D [batch, vocab]")?;
    let mut mask_data = vec![0.0f32; vocab_size];
    apply_vm11_mask_slice(&mut mask_data, mask);

    let mask_tensor = Tensor::from_vec(mask_data, (1, vocab_size), logits.device())?;
    let masked = logits.broadcast_add(&mask_tensor)?;
    Ok(masked)
}

/// Top-p (nucleus) sampling from a probability distribution.
///
/// Sanitizes negative/non-finite probabilities, sorts tokens descending via total order,
/// accumulates until cumulative probability reaches `top_p`, then samples stochastically
/// from that nucleus.
///
/// Returns `None` if `probs` is empty.
pub fn sample_top_p(probs: &[f32], top_p: f32, rng: &mut impl Rng) -> Option<u32> {
    if probs.is_empty() {
        return None;
    }

    let clean_top_p = if top_p.is_finite() {
        top_p.clamp(0.0, 1.0)
    } else {
        1.0
    };

    let mut indexed: Vec<(usize, f32)> = probs
        .iter()
        .enumerate()
        .map(|(idx, &p)| {
            let safe_p = if p.is_finite() && p > 0.0 { p } else { 0.0 };
            (idx, safe_p)
        })
        .collect();
    indexed.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Find the nucleus: smallest prefix whose cumulative probability >= clean_top_p
    let mut cumulative = 0.0f32;
    let mut nucleus_end = 0;
    for (i, &(_, p)) in indexed.iter().enumerate() {
        cumulative += p;
        nucleus_end = i + 1;
        if cumulative >= clean_top_p {
            break;
        }
    }

    let nucleus = &indexed[..nucleus_end.max(1)];
    let nucleus_sum: f32 = nucleus.iter().map(|(_, p)| p).sum();
    if nucleus_sum <= 0.0 || !nucleus_sum.is_finite() {
        return Some(indexed[0].0 as u32);
    }

    let threshold = rng.random::<f32>() * nucleus_sum;
    let mut running = 0.0f32;
    for &(idx, p) in nucleus {
        running += p;
        if running >= threshold {
            return Some(idx as u32);
        }
    }

    // Float rounding fallback — zero `.unwrap()` in production path
    Some(nucleus.last().map_or(indexed[0].0, |&(idx, _)| idx) as u32)
}

/// Numerically stable softmax over a 1D f32 slice.
///
/// Non-finite (`NaN`) logits are treated as `-Infinity`; `+Infinity` / extreme logits
/// are clamped to finite bounds so `(x - max_val)` never produces `NaN`.
/// If all entries are `NaN` / `-Infinity`, returns a uniform distribution.
/// Returns an empty vec if `logits` is empty.
pub fn softmax(logits: &[f32]) -> Vec<f32> {
    if logits.is_empty() {
        return Vec::new();
    }

    let sanitized: Vec<f32> = logits
        .iter()
        .map(|&x| {
            if x.is_nan() || x == f32::NEG_INFINITY {
                f32::NEG_INFINITY
            } else {
                x.clamp(-1.0e30, 1.0e30)
            }
        })
        .collect();

    let max_val = sanitized.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max_val == f32::NEG_INFINITY {
        let uniform = 1.0 / (sanitized.len() as f32);
        return vec![uniform; sanitized.len()];
    }

    let exps: Vec<f32> = sanitized
        .iter()
        .map(|&x| {
            if x == f32::NEG_INFINITY {
                0.0
            } else {
                (x - max_val).exp()
            }
        })
        .collect();
    let sum: f32 = exps.iter().sum();
    let inv = 1.0 / sum.max(1e-12);
    exps.iter().map(|&e| e * inv).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_select_device_succeeds_and_matches_feature_mode() {
        let dev = select_device().unwrap();
        let diag = probe_cuda_feature_and_device();
        assert_eq!(diag.compiled_with_cuda_feature, cfg!(feature = "cuda"));
        if diag.runtime_cuda_available {
            assert!(matches!(dev, Device::Cuda(_)));
        } else {
            assert!(matches!(dev, Device::Cpu));
        }
    }

    #[test]
    fn test_softmax_basic() {
        let logits = [1.0f32, 2.0, 3.0];
        let probs = softmax(&logits);
        assert_eq!(probs.len(), 3);
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "probabilities must sum to 1.0, got {sum}");
        assert!(probs[2] > probs[1]);
        assert!(probs[1] > probs[0]);
    }

    #[test]
    fn test_softmax_with_extreme_values() {
        let logits = [1000.0f32, -1000.0, 0.0];
        let probs = softmax(&logits);
        assert!((probs[0] - 1.0).abs() < 1e-5, "extreme positive should dominate");
        assert!(probs[1] < 1e-10, "extreme negative should be near zero");
    }

    #[test]
    fn test_softmax_empty() {
        let probs = softmax(&[]);
        assert!(probs.is_empty(), "softmax of empty input must return empty vec");
    }

    #[test]
    fn test_softmax_uniform() {
        let logits = [2.0f32, 2.0, 2.0, 2.0];
        let probs = softmax(&logits);
        for &p in &probs {
            assert!((p - 0.25).abs() < 1e-5, "identical logits → uniform, got {p}");
        }
    }

    #[test]
    fn test_softmax_nan_and_infinity_resilience() {
        let logits = [f32::NAN, 2.0, f32::NEG_INFINITY, 2.0];
        let probs = softmax(&logits);
        assert_eq!(probs.len(), 4);
        assert!(probs[0].abs() < 1e-10, "NaN logit must get 0 prob");
        assert!(probs[2].abs() < 1e-10, "-Inf logit must get 0 prob");
        assert!((probs[1] - 0.5).abs() < 1e-5);
        assert!((probs[3] - 0.5).abs() < 1e-5);

        let all_nan = [f32::NAN, f32::NAN];
        let fallback_probs = softmax(&all_nan);
        assert!((fallback_probs[0] - 0.5).abs() < 1e-5);
        assert!((fallback_probs[1] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn test_sample_top_p_deterministic_nucleus() {
        let probs = [0.1f32, 0.7, 0.15, 0.05];
        let mut rng = rand::rng();
        for _ in 0..20 {
            let sampled = sample_top_p(&probs, 0.5, &mut rng);
            assert_eq!(sampled, Some(1), "top-p=0.5 nucleus is just token 1 (p=0.7)");
        }
    }

    #[test]
    fn test_sample_top_p_produces_diversity() {
        let probs = [0.3f32, 0.3, 0.2, 0.2];
        let mut rng = rand::rng();
        let mut seen = std::collections::HashSet::new();
        for _ in 0..100 {
            if let Some(token) = sample_top_p(&probs, 0.95, &mut rng) {
                seen.insert(token);
            }
        }
        assert!(
            seen.len() >= 2,
            "top-p=0.95 with spread probs should produce at least 2 distinct tokens, got {:?}",
            seen,
        );
    }

    #[test]
    fn test_sample_top_p_empty_and_degenerate_inputs() {
        let mut rng = rand::rng();
        assert_eq!(sample_top_p(&[], 0.9, &mut rng), None, "empty probs → None");
        // All-zero probabilities must not panic and must return a valid index
        let zero_sampled = sample_top_p(&[0.0, 0.0, 0.0], 0.9, &mut rng);
        assert!(zero_sampled.is_some_and(|idx| idx < 3));
        // NaN mixed with valid probability must pick the valid token when top_p=0.5
        let nan_probs = [f32::NAN, -1.0, 0.9, f32::INFINITY];
        let nan_sampled = sample_top_p(&nan_probs, 0.5, &mut rng);
        assert_eq!(nan_sampled, Some(2));
    }

    #[test]
    fn test_vm11_mask_application_and_oob() {
        let device = Device::Cpu;
        let logits = Tensor::from_vec(
            vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            (2, 4),
            &device,
        )
        .unwrap();
        let mask = Vm11TokenMask {
            penalty: -10000.0,
            falsified_token_ids: vec![3, 999], // 999 is OOB — must warn and ignore safely
        };
        let masked = apply_vm11_mask(&logits, &mask).unwrap();
        let masked_vec: Vec<f32> = masked.flatten_all().unwrap().to_vec1().unwrap();
        assert!(masked_vec[3] < -9990.0, "batch 0 falsified token suppressed");
        assert!(masked_vec[7] < -9990.0, "batch 1 falsified token suppressed");
        assert!((masked_vec[0] - 1.0).abs() < 1e-5);
        assert!((masked_vec[4] - 5.0).abs() < 1e-5);
    }

    #[test]
    fn test_nps_bias_no_projection() {
        let device = Device::Cpu;
        let logits = Tensor::zeros((1, 4), candle_core::DType::F32, &device).unwrap();
        let nps_cmd = NpsCommandVector {
            values: [0.5; 16],
            winning_thread: 1,
            spectral_orthogonality: 0.85,
        };
        let result = apply_nps_bias(&logits, &nps_cmd, None).unwrap();
        let result_vec: Vec<f32> = result.flatten_all().unwrap().to_vec1().unwrap();
        for &v in &result_vec {
            assert!(v.abs() < 1e-10, "no projection → no bias, got {v}");
        }
    }

    #[test]
    fn test_nps_bias_with_projection_multi_batch() {
        let device = Device::Cpu;
        let logits = Tensor::zeros((2, 3), candle_core::DType::F32, &device).unwrap();
        let nps_cmd = NpsCommandVector {
            values: [1.0; 16],
            winning_thread: 0,
            spectral_orthogonality: 1.0,
        };
        let projection = vec![[1.0f32; 16]; 3];
        let biased = apply_nps_bias(&logits, &nps_cmd, Some(&projection)).unwrap();
        let biased_vec: Vec<f32> = biased.flatten_all().unwrap().to_vec1().unwrap();
        assert_eq!(biased_vec.len(), 6);
        for &v in &biased_vec {
            assert!(
                (v - 16.0).abs() < 1e-5,
                "dot([1;16],[1;16])=16.0 across batches, got {v}",
            );
        }
    }

    #[test]
    fn test_nps_bias_projection_size_mismatch() {
        let device = Device::Cpu;
        let logits = Tensor::zeros((1, 4), candle_core::DType::F32, &device).unwrap();
        let nps_cmd = NpsCommandVector {
            values: [0.5; 16],
            winning_thread: 0,
            spectral_orthogonality: 0.0,
        };
        let projection = vec![[0.0f32; 16]; 3];
        let result = apply_nps_bias(&logits, &nps_cmd, Some(&projection));
        assert!(result.is_err(), "projection size mismatch must return Err");
    }
}
