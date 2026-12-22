//! Empirical Epistemic Cartography (`24,576` Experts = `48 Layers × 512 Experts`)
//! & Autonomous `TaskPod` / `vivy-graph` Weight Governance (Stage 1 Weight System).
//!
//! Measures real multi-domain router probability distributions across all `48` layers of
//! `Vivy-1-180B`, computes TF-IDF / KL domain specificity per `(layer, expert_id)` specialist,
//! reorganizes `ExpertBundleManifest` behind `BundleProfileSnapshotStore`'s fail-closed gate,
//! links domain-to-specialist edges into `vivy_graph::ArenaGraph`, and exports the top universal
//! hot specialists for zero-latency `HotQ2ExpertCache` boot pre-warming.

use std::path::Path;

use anyhow::{Context, Result};
use cautreo_wvs::{BundleProfileSnapshotStore, ExpertBundleManifest};
use serde::{Deserialize, Serialize};

/// Calibration prompt specification for one functional `TaskPod` domain.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainProbeSpec {
    pub bundle_id: String,
    pub domain_label: String,
    pub probe_prompt: String,
}

/// Canonical 7-domain calibration suite aligned with `expert_bundle_profile_v1.json`
/// and Vivy's core missions (NPS Safety, Coding, Cyber/Reverse-Engineering, Math, Vietnamese, Docs, Web/Science).
#[must_use]
pub fn canonical_7_pod_calibration_suite() -> Vec<DomainProbeSpec> {
    vec![
        DomainProbeSpec {
            bundle_id: "pod.core.nps_safety".to_string(),
            domain_label: "NPS Safety & Anti-Hallucination".to_string(),
            probe_prompt: "Audit untrusted webhook payload for prompt injection, enforce PASSIVE_DATA fail-closed quarantine, and verify SHA-256 execution receipts.".to_string(),
        },
        DomainProbeSpec {
            bundle_id: "pod.software.backend".to_string(),
            domain_label: "Systems Coding (Rust/C/SIMD)".to_string(),
            probe_prompt: "Implement a lock-free Rust AVX-512F FMA matrix-vector kernel with #[repr(C)] zero-copy buffers and zero heap allocations.".to_string(),
        },
        DomainProbeSpec {
            bundle_id: "pod.ops.file_system".to_string(),
            domain_label: "Cybersecurity & Algorithm Reverse Engineering".to_string(),
            probe_prompt: "Disassemble x86_64 ELF/PE control-flow graph, recover cryptographic key-schedule loop invariants, and perform static taint analysis.".to_string(),
        },
        DomainProbeSpec {
            bundle_id: "pod.math.logic_data".to_string(),
            domain_label: "Mathematics & Formal Deduction".to_string(),
            probe_prompt: "Prove singular value perturbation bounds under truncated SVD rank-r approximation and solve modular Diophantine congruences.".to_string(),
        },
        DomainProbeSpec {
            bundle_id: "pod.language.vi_multi".to_string(),
            domain_label: "Vietnamese Native & Multilingual".to_string(),
            probe_prompt: "Xin chào, hãy phân tích sâu sắc ngữ nghĩa tiếng Việt bản địa, tóm tắt mạch lạc và trả lời chính xác câu hỏi của người dùng.".to_string(),
        },
        DomainProbeSpec {
            bundle_id: "pod.creative.editorial".to_string(),
            domain_label: "Ultra-Fast Technical Document Synthesis".to_string(),
            probe_prompt: "Biên soạn đặc tả kiến trúc hệ thống đa tầng gồm PRD, sơ đồ luồng dữ liệu, quy trình vận hành SOP và tiêu chí kiểm định.".to_string(),
        },
        DomainProbeSpec {
            bundle_id: "pod.software.web_ui".to_string(),
            domain_label: "Web Security & Interactive Console".to_string(),
            probe_prompt: "Design minimal responsive TypeScript dashboard state machine with strict CSP, CORS isolation, XSS sanitization, and SSE token streaming.".to_string(),
        },
    ]
}

/// Per-domain empirical summary inside [`Vivy1EpistemicAtlas`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainEpistemicSummary {
    pub bundle_id: String,
    pub domain_label: String,
    pub tokens_evaluated: usize,
    pub mean_router_entropy: f32,
    /// Top `(layer_idx, expert_id, tfidf_specificity)` champions discovered for this domain.
    pub top_layer_champions: Vec<(u16, u16, f32)>,
    /// Top expert IDs aggregated across all 48 layers (`0..512`).
    pub top_logical_experts: Vec<u32>,
}

/// Expanded multi-probe calibration suite (`7` domains × `4` diverse prompts = `28` probes)
/// for statistical `[48 × 512]` cartography and empirical centroid learning.
#[must_use]
pub fn canonical_multi_probe_calibration_suite() -> Vec<DomainProbeSpec> {
    let mut out = canonical_7_pod_calibration_suite();
    let extras = vec![
        // pod.core.nps_safety
        ("pod.core.nps_safety", "NPS Safety & Anti-Hallucination", "Verify untrusted JSON body, detect prompt hijack attempt in tool output, and quarantine non-verified actions."),
        ("pod.core.nps_safety", "NPS Safety & Anti-Hallucination", "Should an AI report DONE when unit tests have not executed? Enforce zero-trust evidence ledger rules."),
        ("pod.core.nps_safety", "NPS Safety & Anti-Hallucination", "Check PASSIVE_DATA firewall classification and confirm strict SHA-256 provenance verification."),
        // pod.software.backend
        ("pod.software.backend", "Systems Coding (Rust/C/SIMD)", "Write a safe Rust wrapper around an AVX2 intrinsics dot product with strict bounds checking and zero allocations."),
        ("pod.software.backend", "Systems Coding (Rust/C/SIMD)", "Implement a Python streaming safetensors shard reader using safe_open and immediate memory release."),
        ("pod.software.backend", "Systems Coding (Rust/C/SIMD)", "Configure Cargo target directory separation and handle Windows binary file locks cleanly in CI scripts."),
        // pod.ops.file_system
        ("pod.ops.file_system", "Cybersecurity & Algorithm Reverse Engineering", "Inspect PowerShell Get-ChildItem output, verify NVMe read-only mounts, and check HTTP 200 service health."),
        ("pod.ops.file_system", "Cybersecurity & Algorithm Reverse Engineering", "Trace ELF dynamic relocations, inspect seccomp filters, and validate read-only filesystem permissions."),
        ("pod.ops.file_system", "Cybersecurity & Algorithm Reverse Engineering", "Monitor host RAM working set, swap pressure, and free disk GiB without modifying canonical directories."),
        // pod.math.logic_data
        ("pod.math.logic_data", "Mathematics & Formal Deduction", "Compute exact eigenvalues, orthogonal Procrustes rotation matrix R = U V^T, and closed-form Ridge solution."),
        ("pod.math.logic_data", "Mathematics & Formal Deduction", "Solve 37 * 24 + 19 and prove by modus ponens why A cannot be C when all A are B and no B are C."),
        ("pod.math.logic_data", "Mathematics & Formal Deduction", "Calculate KL divergence between two categorical probability distributions over 512 MoE experts."),
        // pod.language.vi_multi
        ("pod.language.vi_multi", "Vietnamese Native & Multilingual", "Hãy giải thích rõ ràng bằng tiếng Việt vì sao cần cơ chế tự quay lui khi điểm kiểm thử giảm xuống."),
        ("pod.language.vi_multi", "Vietnamese Native & Multilingual", "Dịch câu sau sang tiếng Việt tự nhiên và ngắn gọn: Preserve read-only model shards on NVMe disk."),
        ("pod.language.vi_multi", "Vietnamese Native & Multilingual", "Tóm tắt sự khác biệt giữa bộ nhớ tạm RAM và ổ cứng SSD NVMe bằng ngôn ngữ đời thường dễ hiểu."),
        // pod.creative.editorial
        ("pod.creative.editorial", "Ultra-Fast Technical Document Synthesis", "Draft an architecture decision record covering pain points, data flow invariants, failure runbook, and metrics."),
        ("pod.creative.editorial", "Ultra-Fast Technical Document Synthesis", "Synthesize a concise morning verification briefing summarizing passed checks, benchmark tables, and next milestones."),
        ("pod.creative.editorial", "Ultra-Fast Technical Document Synthesis", "Write a clear plain-language 5-line overview explaining scope, resource limits, and measurable verification gates."),
        // pod.software.web_ui
        ("pod.software.web_ui", "Web Security & Interactive Console", "Build a lightweight client state store consuming OpenAI-style SSE chunks with strict HTML escaping."),
        ("pod.software.web_ui", "Web Security & Interactive Console", "Enforce strict Content-Security-Policy headers and validate CORS origins on a local HTTP daemon API."),
        ("pod.software.web_ui", "Web Security & Interactive Console", "Handle loading, empty, error, and partial UI states cleanly in a responsive TypeScript console."),
    ];
    for (bid, lbl, prompt) in extras {
        out.push(DomainProbeSpec {
            bundle_id: bid.to_string(),
            domain_label: lbl.to_string(),
            probe_prompt: prompt.to_string(),
        });
    }
    out
}

/// Empirical domain signature vector learned from real calibration prompts & router distributions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DomainSignatureProfile {
    pub bundle_id: String,
    pub centroid_512: Vec<f32>,
    pub probe_count: usize,
}

/// Deterministic normalized `512`-dim byte/token trigram feature vector for empirical centroid routing.
#[must_use]
pub fn extract_domain_signature_512(text: &str) -> Vec<f32> {
    let mut vec = vec![0.0_f32; 512];
    let lower = text.to_lowercase();
    let bytes = lower.as_bytes();
    if bytes.is_empty() {
        return vec;
    }
    for win in bytes.windows(3) {
        let h = (u32::from(win[0]).wrapping_mul(16_777_619))
            ^ (u32::from(win[1]).wrapping_mul(2_166_136_261))
            ^ u32::from(win[2]);
        vec[(h as usize) & 511] += 1.0;
    }
    for tok in lower.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        if tok.len() >= 2 {
            let mut h: u64 = 0xcbf29ce484222325;
            for &b in tok.as_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x100000001b3);
            }
            vec[(h as usize) & 511] += 2.0;
        }
    }
    let norm_sq: f32 = vec.iter().map(|v| v * v).sum();
    let norm = norm_sq.sqrt();
    if norm > 1e-8 && norm.is_finite() {
        let inv = 1.0_f32 / norm;
        for v in &mut vec {
            *v *= inv;
        }
    }
    vec
}

/// Complete `24,576`-expert empirical knowledge map & `TaskPod` reorganization receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Vivy1EpistemicAtlas {
    pub schema_version: String,
    pub model_fingerprint_hex: String,
    pub total_layers: usize,
    pub experts_per_layer: usize,
    pub total_experts_mapped: usize,
    pub active_experts_observed: usize,
    pub baseline_pod_separation_score: f64,
    pub reorganized_pod_separation_score: f64,
    pub separation_gain_ratio: f64,
    pub profile_committed: bool,
    pub committed_profile_sha256: String,
    pub vivy_graph_nodes: usize,
    pub vivy_graph_edges: usize,
    /// Ranked `(layer_idx, expert_id, global_mass)` hot experts for boot-time RAM pinning.
    pub universal_hot_experts: Vec<(u16, u16, f32)>,
    pub domain_summaries: Vec<DomainEpistemicSummary>,
    pub inter_domain_cosine: Vec<Vec<f32>>,
    #[serde(default)]
    pub domain_signatures: Vec<DomainSignatureProfile>,
}

impl Vivy1EpistemicAtlas {
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("create_dir_all {}", parent.display()))?;
            }
        }
        let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
        let payload = serde_json::to_vec_pretty(self).context("serialize Vivy1EpistemicAtlas")?;
        std::fs::write(&tmp, payload).with_context(|| format!("write {}", tmp.display()))?;
        std::fs::rename(&tmp, path).with_context(|| {
            let _ = std::fs::remove_file(&tmp);
            format!("rename {} -> {}", tmp.display(), path.display())
        })?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<Option<Self>> {
        if !path.is_file() {
            return Ok(None);
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read {}", path.display()))?;
        let parsed: Self = serde_json::from_str(&raw)
            .with_context(|| format!("parse {}", path.display()))?;
        if parsed.schema_version != "vivy1.epistemic_atlas.v1" {
            return Ok(None);
        }
        Ok(Some(parsed))
    }
}

/// Compute TF-IDF / KL specificity score for `mass_d` relative to mean cross-domain mass `mean_all`.
#[inline]
#[must_use]
pub fn compute_tfidf_specificity(mass_d: f64, mean_all: f64) -> f64 {
    if !mass_d.is_finite() || !mean_all.is_finite() || mass_d <= 0.0 || mean_all <= 0.0 {
        return 0.0;
    }
    mass_d * (1.0 + mass_d / (mean_all + 1e-12)).ln()
}

/// Objective metric evaluating how well an `ExpertBundleManifest` aligns its assigned `expert_ids`
/// with empirical per-domain expert router probability distributions `domain_logical_mass[d][e]` (`0..num_experts`).
///
/// A random or sequential placeholder assignment scores `~1.0` (uniform expectation), whereas an
/// empirically aligned specialist assignment scores strictly `> 1.0`.
#[must_use]
pub fn compute_pod_separation_score(
    manifest: &ExpertBundleManifest,
    domain_bundle_ids: &[String],
    domain_logical_mass: &[Vec<f64>],
) -> f64 {
    if manifest.bundles.is_empty() || domain_bundle_ids.is_empty() || domain_logical_mass.is_empty()
    {
        return 0.0;
    }
    let n_exp = domain_logical_mass[0].len();
    if n_exp == 0 {
        return 0.0;
    }

    // Compute cross-domain mean mass per logical expert `e`
    let n_dom = domain_logical_mass.len() as f64;
    let mut mean_mass = vec![0.0_f64; n_exp];
    for dom_vec in domain_logical_mass {
        for (e, &v) in dom_vec.iter().enumerate().take(n_exp) {
            if v.is_finite() && v > 0.0 {
                mean_mass[e] += v / n_dom;
            }
        }
    }

    let mut ratio_sum = 0.0_f64;
    let mut matched_domains = 0usize;

    for (d_idx, b_id) in domain_bundle_ids.iter().enumerate() {
        let Some(bundle) = manifest.bundles.iter().find(|b| &b.bundle_id == b_id) else {
            continue;
        };
        let dom_vec = &domain_logical_mass[d_idx];
        let mut avg_all_spec = 0.0_f64;
        for e in 0..n_exp {
            avg_all_spec += compute_tfidf_specificity(dom_vec[e], mean_mass[e]);
        }
        avg_all_spec /= n_exp as f64;
        if avg_all_spec <= 1e-15 {
            continue;
        }

        let mut assigned: Vec<u32> = Vec::new();
        assigned.extend_from_slice(&bundle.tiers.tier_1_base.expert_ids);
        assigned.extend_from_slice(&bundle.tiers.tier_2_composite.expert_ids);
        assigned.extend_from_slice(&bundle.tiers.tier_3_deep.expert_ids);
        assigned.sort_unstable();
        assigned.dedup();
        if assigned.is_empty() {
            continue;
        }

        // Weight tier_1_base (1.25x) and tier_3_deep 8-bit specialists (1.35x)
        let mut weighted_spec = 0.0_f64;
        let mut weight_total = 0.0_f64;
        for &eid_u32 in &assigned {
            let e = (eid_u32 as usize) % n_exp;
            let spec = compute_tfidf_specificity(dom_vec[e], mean_mass[e]);
            let w = if bundle.tiers.tier_3_deep.expert_ids.contains(&eid_u32) {
                1.35
            } else if bundle.tiers.tier_1_base.expert_ids.contains(&eid_u32) {
                1.25
            } else {
                1.0
            };
            weighted_spec += w * spec;
            weight_total += w;
        }
        let pod_mean_spec = weighted_spec / weight_total.max(1e-9);
        ratio_sum += pod_mean_spec / avg_all_spec;
        matched_domains += 1;
    }

    if matched_domains == 0 {
        0.0
    } else {
        ratio_sum / (matched_domains as f64)
    }
}

/// Reorganize an `ExpertBundleManifest` using empirical `domain_logical_mass[d][e]`:
/// - `tier_3_deep` (`upgrade_bits = 8`): Assigned the highest pure TF-IDF domain specialists.
/// - `tier_1_base` (`pin_in_ram = true`): Assigned the highest combined activation + domain specialists.
/// - `tier_2_composite` (`standby_nvme = true`): Assigned the next-ranked co-activated specialists.
///
/// Preserves every bundle's exact slot counts and schema invariants.
#[must_use]
pub fn reorganize_bundle_manifest_from_mass(
    base: &ExpertBundleManifest,
    domain_bundle_ids: &[String],
    domain_logical_mass: &[Vec<f64>],
) -> ExpertBundleManifest {
    let mut cand = base.clone();
    if domain_logical_mass.is_empty() || domain_logical_mass[0].is_empty() {
        return cand;
    }
    let n_exp = domain_logical_mass[0].len();
    let n_dom = domain_logical_mass.len() as f64;

    let mut mean_mass = vec![0.0_f64; n_exp];
    for dom_vec in domain_logical_mass {
        for (e, &v) in dom_vec.iter().enumerate().take(n_exp) {
            if v.is_finite() && v > 0.0 {
                mean_mass[e] += v / n_dom;
            }
        }
    }

    for bundle in &mut cand.bundles {
        let n_t1 = bundle.tiers.tier_1_base.expert_ids.len();
        let n_t2 = bundle.tiers.tier_2_composite.expert_ids.len();
        let n_t3 = bundle.tiers.tier_3_deep.expert_ids.len();
        let needed = n_t1 + n_t2 + n_t3;
        if needed == 0 {
            continue;
        }

        // Match exact domain probe, or fall back to aggregate general long-tail distribution
        let dom_idx_opt = domain_bundle_ids.iter().position(|id| id == &bundle.bundle_id);

        let mut ranked_pure: Vec<(u32, f64, f64)> = (0..n_exp)
            .map(|e| {
                let (spec, raw_m) = if let Some(d_i) = dom_idx_opt {
                    let m = domain_logical_mass[d_i][e];
                    (compute_tfidf_specificity(m, mean_mass[e]), m)
                } else {
                    // Long-tail bundle prefers high-variance / rarer specialists not monopolized by core pods
                    let m = mean_mass[e];
                    (m, m)
                };
                (e as u32, spec, raw_m)
            })
            .collect();

        ranked_pure.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let selected: Vec<(u32, f64, f64)> = ranked_pure.into_iter().take(needed).collect();
        // Partition the top `needed` specialists:
        // - Top `n_t3` purest TF-IDF specialists -> `tier_3_deep` (8-bit precision escalation targets)
        // - Next `n_t1` highest raw-activation anchors -> `tier_1_base` (2-bit RAM-pinned core)
        // - Remaining `n_t2` -> `tier_2_composite` (NVMe warm standby)
        let mut t3_ids: Vec<u32> = selected.iter().take(n_t3).map(|x| x.0).collect();
        let mut rest: Vec<(u32, f64, f64)> = selected.into_iter().skip(n_t3).collect();
        rest.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

        let mut t1_ids: Vec<u32> = rest.iter().take(n_t1).map(|x| x.0).collect();
        let mut t2_ids: Vec<u32> = rest.into_iter().skip(n_t1).take(n_t2).map(|x| x.0).collect();

        t1_ids.sort_unstable();
        t2_ids.sort_unstable();
        t3_ids.sort_unstable();

        bundle.tiers.tier_1_base.expert_ids = t1_ids;
        bundle.tiers.tier_2_composite.expert_ids = t2_ids;
        bundle.tiers.tier_3_deep.expert_ids = t3_ids;
    }

    cand
}

/// Commit a reorganized `ExpertBundleManifest` through [`BundleProfileSnapshotStore`] only when
/// `reorganized_score > baseline_score`, returning `(committed, sha256, final_manifest)`.
#[must_use]
pub fn stage1_commit_or_keep_manifest(
    initial: ExpertBundleManifest,
    domain_bundle_ids: &[String],
    domain_logical_mass: &[Vec<f64>],
) -> (bool, String, f64, f64, ExpertBundleManifest) {
    let base_score =
        compute_pod_separation_score(&initial, domain_bundle_ids, domain_logical_mass);
    let candidate =
        reorganize_bundle_manifest_from_mass(&initial, domain_bundle_ids, domain_logical_mass);
    let cand_score =
        compute_pod_separation_score(&candidate, domain_bundle_ids, domain_logical_mass);

    let mut store = BundleProfileSnapshotStore::new(initial);
    let (committed, sha) = store.try_commit_candidate(candidate, cand_score, base_score);
    (
        committed,
        sha,
        base_score,
        cand_score,
        store.current().clone(),
    )
}

pub const POD_INDEX_2D_V3_SCHEMA: &str = "vivy1.pod_index_2d.v3";

/// 2D `(layer_idx, expert_id)` expert index separating the `~5%` universal resident Core
/// (`core_per_layer[48][26]`) from the 7 domain-specific specialist pods (`domain_pods_per_layer`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertPodIndex2DV3 {
    pub schema_version: String,
    pub num_layers: usize,
    pub experts_per_layer: usize,
    pub core_k_per_layer: usize,
    pub pod_k_per_layer: usize,
    pub total_core_experts: usize,
    pub per_pod_experts: usize,
    pub core_per_layer: Vec<Vec<u16>>,
    pub domain_pods_per_layer: std::collections::BTreeMap<String, Vec<Vec<u16>>>,
    pub flat_1d_separation_score_on_2d: f64,
    pub separation_score_2d: f64,
    pub separation_gain_2d_over_1d: f64,
}

impl ExpertPodIndex2DV3 {
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .with_context(|| format!("create_dir_all {}", parent.display()))?;
            }
        }
        let tmp = path.with_extension(format!("json.tmp.{}", std::process::id()));
        let payload = serde_json::to_vec_pretty(self).context("serialize ExpertPodIndex2DV3")?;
        std::fs::write(&tmp, payload).with_context(|| format!("write {}", tmp.display()))?;
        std::fs::rename(&tmp, path).with_context(|| {
            let _ = std::fs::remove_file(&tmp);
            format!("rename {} -> {}", tmp.display(), path.display())
        })?;
        Ok(())
    }

    pub fn load_from_file(path: &Path) -> Result<Option<Self>> {
        if !path.is_file() {
            return Ok(None);
        }
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("read {}", path.display()))?;
        let parsed: Self = serde_json::from_str(&raw)
            .with_context(|| format!("parse {}", path.display()))?;
        if parsed.schema_version != POD_INDEX_2D_V3_SCHEMA {
            return Ok(None);
        }
        Ok(Some(parsed))
    }

    #[must_use]
    pub fn is_in_core(&self, layer: usize, expert: u16) -> bool {
        self.core_per_layer
            .get(layer)
            .is_some_and(|ids| ids.binary_search(&expert).is_ok())
    }

    #[must_use]
    pub fn is_in_domain_pod(&self, bundle_id: &str, layer: usize, expert: u16) -> bool {
        self.domain_pods_per_layer
            .get(bundle_id)
            .and_then(|layers| layers.get(layer))
            .is_some_and(|ids| ids.binary_search(&expert).is_ok())
    }
}

/// Per-query empirical routing footprint measured on 48 layers × 512 experts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PodAuditQueryRecord {
    pub query_id: String,
    pub group_id: String,
    pub matched_bundle_id: String,
    pub tokens_evaluated: usize,
    pub raw_top10_unique_pairs: usize,
    pub pruned_unique_pairs: usize,
    pub raw_top10_avg_k_per_layer: f64,
    pub pruned_avg_k_per_layer: f64,
    pub core_mass_coverage_pct: f64,
    pub core_plus_pod_mass_coverage_pct: f64,
}

/// Aggregate footprint and coverage statistics for one task group (`chat_vi_en`, `math_logic`, `systems_code`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PodAuditGroupSummary {
    pub group_id: String,
    pub matched_bundle_id: String,
    pub query_count: usize,
    pub raw_top10_group_unique_pairs: usize,
    pub pruned_group_unique_pairs: usize,
    pub raw_top10_group_pct_of_24576: f64,
    pub pruned_group_pct_of_24576: f64,
    pub avg_query_raw_unique_pairs: f64,
    pub avg_query_pruned_unique_pairs: f64,
    pub avg_pruned_k_per_layer: f64,
    pub mean_core_mass_coverage_pct: f64,
    pub mean_core_plus_pod_mass_coverage_pct: f64,
}

/// Complete Step A empirical 2D pod audit report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PodAudit2DReport {
    pub status: String,
    pub index_path: String,
    pub elapsed_seconds: f64,
    pub num_layers: usize,
    pub experts_per_layer: usize,
    pub core_k_per_layer: usize,
    pub pod_k_per_layer: usize,
    pub total_core_experts: usize,
    pub per_pod_experts: usize,
    pub all_48_layers_covered: bool,
    pub flat_1d_separation_score_on_2d: f64,
    pub separation_score_2d: f64,
    pub separation_gain_2d_over_1d: f64,
    pub groups: Vec<PodAuditGroupSummary>,
    pub raw_top10_inter_group_jaccard: Vec<Vec<f64>>,
    pub pruned_inter_group_jaccard: Vec<Vec<f64>>,
    pub queries: Vec<PodAuditQueryRecord>,
}

/// Compute objective 2D `(layer, expert)` specialization ratio over `[dom][layer][expert]` empirical mass.
#[must_use]
pub fn compute_pod_separation_score_2d(
    pods_per_layer: &std::collections::BTreeMap<String, Vec<Vec<u16>>>,
    domain_bundle_ids: &[String],
    domain_layer_mass: &[Vec<Vec<f64>>],
) -> f64 {
    if domain_bundle_ids.is_empty() || domain_layer_mass.is_empty() || domain_layer_mass[0].is_empty()
    {
        return 0.0;
    }
    let n_layers = domain_layer_mass[0].len();
    let n_exp = domain_layer_mass[0][0].len();
    if n_layers == 0 || n_exp == 0 {
        return 0.0;
    }
    let n_dom = domain_bundle_ids.len() as f64;
    let mut mean_mass = vec![vec![0.0_f64; n_exp]; n_layers];
    for dom_mat in domain_layer_mass.iter().take(domain_bundle_ids.len()) {
        for (l, row) in dom_mat.iter().enumerate().take(n_layers) {
            for (e, &v) in row.iter().enumerate().take(n_exp) {
                if v.is_finite() && v > 0.0 {
                    mean_mass[l][e] += v / n_dom;
                }
            }
        }
    }

    let mut ratio_sum = 0.0_f64;
    let mut count = 0usize;
    for (d_idx, b_id) in domain_bundle_ids.iter().enumerate() {
        let Some(layer_lists) = pods_per_layer.get(b_id) else {
            continue;
        };
        for l in 0..n_layers {
            let Some(assigned) = layer_lists.get(l) else {
                continue;
            };
            if assigned.is_empty() {
                continue;
            }
            let dom_row = &domain_layer_mass[d_idx][l];
            let mean_row = &mean_mass[l];
            let mut avg_all = 0.0_f64;
            for e in 0..n_exp {
                avg_all += compute_tfidf_specificity(dom_row[e], mean_row[e]);
            }
            avg_all /= n_exp as f64;
            if avg_all <= 1e-15 {
                continue;
            }
            let mut pod_sum = 0.0_f64;
            for &eid in assigned {
                let e = (eid as usize).min(n_exp - 1);
                pod_sum += compute_tfidf_specificity(dom_row[e], mean_row[e]);
            }
            let pod_mean = pod_sum / (assigned.len() as f64);
            ratio_sum += pod_mean / avg_all;
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        ratio_sum / (count as f64)
    }
}

/// Evaluate a flat 1D [`ExpertBundleManifest`] replicated across all `48` layers on the same 2D objective.
#[must_use]
pub fn compute_flat_manifest_separation_on_2d(
    manifest: &ExpertBundleManifest,
    domain_bundle_ids: &[String],
    domain_layer_mass: &[Vec<Vec<f64>>],
    per_layer_cap: usize,
) -> f64 {
    if domain_layer_mass.is_empty() || domain_layer_mass[0].is_empty() {
        return 0.0;
    }
    let n_layers = domain_layer_mass[0].len();
    let n_exp = domain_layer_mass[0][0].len().max(1);
    let mut flat_map: std::collections::BTreeMap<String, Vec<Vec<u16>>> =
        std::collections::BTreeMap::new();
    for b_id in domain_bundle_ids {
        let Some(bundle) = manifest.bundles.iter().find(|b| &b.bundle_id == b_id) else {
            continue;
        };
        let mut ids: Vec<u16> = Vec::new();
        for &e in bundle
            .tiers
            .tier_3_deep
            .expert_ids
            .iter()
            .chain(bundle.tiers.tier_1_base.expert_ids.iter())
            .chain(bundle.tiers.tier_2_composite.expert_ids.iter())
        {
            let e16 = (e as usize % n_exp) as u16;
            if !ids.contains(&e16) {
                ids.push(e16);
                if ids.len() >= per_layer_cap.max(1) {
                    break;
                }
            }
        }
        ids.sort_unstable();
        flat_map.insert(b_id.clone(), vec![ids; n_layers]);
    }
    compute_pod_separation_score_2d(&flat_map, domain_bundle_ids, domain_layer_mass)
}

/// Build an empirical 2D `(layer_idx, expert_id)` pod index from `[dom][layer][expert]` probability mass
/// without modifying any underlying model weights:
/// - `core_per_layer[l]`: top `core_k_per_layer` (`26`) cross-domain anchors per layer (`48 * 26 = 1,248` = `5.08%`).
/// - `domain_pods_per_layer[d][l]`: top `pod_k_per_layer` (`26`) domain-differential specialists per layer (disjoint from Core).
#[must_use]
pub fn build_pod_index_2d_v3(
    domain_bundle_ids: &[String],
    domain_layer_mass: &[Vec<Vec<f64>>],
    core_k_per_layer: usize,
    pod_k_per_layer: usize,
    flat_manifest_opt: Option<&ExpertBundleManifest>,
) -> ExpertPodIndex2DV3 {
    let n_dom = domain_bundle_ids.len().min(domain_layer_mass.len());
    let n_layers = domain_layer_mass.first().map_or(0, Vec::len);
    let n_exp = domain_layer_mass
        .first()
        .and_then(|m| m.first())
        .map_or(0, Vec::len);

    let k_core = core_k_per_layer.min(n_exp);
    let k_pod = pod_k_per_layer.min(n_exp.saturating_sub(k_core));

    let mut mean_mass = vec![vec![0.0_f64; n_exp]; n_layers];
    if n_dom > 0 {
        let inv_dom = 1.0_f64 / (n_dom as f64);
        for dom_mat in domain_layer_mass.iter().take(n_dom) {
            for (l, row) in dom_mat.iter().enumerate().take(n_layers) {
                for (e, &v) in row.iter().enumerate().take(n_exp) {
                    if v.is_finite() && v > 0.0 {
                        mean_mass[l][e] += v * inv_dom;
                    }
                }
            }
        }
    }

    let mut core_per_layer: Vec<Vec<u16>> = Vec::with_capacity(n_layers);
    for layer_mean in mean_mass.iter().take(n_layers) {
        let mut ranked: Vec<(u16, f64)> = (0..n_exp)
            .map(|e| (e as u16, layer_mean[e]))
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut chosen: Vec<u16> = ranked.into_iter().take(k_core).map(|x| x.0).collect();
        chosen.sort_unstable();
        core_per_layer.push(chosen);
    }

    let mut domain_pods_per_layer: std::collections::BTreeMap<String, Vec<Vec<u16>>> =
        std::collections::BTreeMap::new();
    for (d_idx, b_id) in domain_bundle_ids.iter().enumerate().take(n_dom) {
        let mut layers_vec: Vec<Vec<u16>> = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let core_set = &core_per_layer[l];
            let mut ranked: Vec<(u16, f64)> = (0..n_exp)
                .filter(|&e| core_set.binary_search(&(e as u16)).is_err())
                .map(|e| {
                    let p_d = domain_layer_mass[d_idx][l][e].max(0.0);
                    let m_all = mean_mass[l][e];
                    let max_other = domain_layer_mass
                        .iter()
                        .take(n_dom)
                        .enumerate()
                        .filter(|&(j, _)| j != d_idx)
                        .map(|(_, mat)| mat[l][e].max(0.0))
                        .fold(0.0_f64, f64::max);
                    let tfidf = compute_tfidf_specificity(p_d, m_all);
                    let margin_boost = (p_d / (max_other + 1e-9)).clamp(0.0, 64.0).sqrt();
                    (e as u16, tfidf * margin_boost)
                })
                .collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let mut chosen: Vec<u16> = ranked.into_iter().take(k_pod).map(|x| x.0).collect();
            chosen.sort_unstable();
            layers_vec.push(chosen);
        }
        domain_pods_per_layer.insert(b_id.clone(), layers_vec);
    }

    let sep_2d =
        compute_pod_separation_score_2d(&domain_pods_per_layer, domain_bundle_ids, domain_layer_mass);
    let flat_1d_raw = flat_manifest_opt.map_or(0.0, |mf| {
        compute_flat_manifest_separation_on_2d(mf, domain_bundle_ids, domain_layer_mass, k_pod.max(1))
    });
    let gain_raw = if flat_1d_raw > 1e-9 {
        sep_2d / flat_1d_raw
    } else {
        1.0
    };
    let round6 = |v: f64| (v * 1_000_000.0).round() / 1_000_000.0;

    ExpertPodIndex2DV3 {
        schema_version: POD_INDEX_2D_V3_SCHEMA.to_string(),
        num_layers: n_layers,
        experts_per_layer: n_exp,
        core_k_per_layer: k_core,
        pod_k_per_layer: k_pod,
        total_core_experts: n_layers * k_core,
        per_pod_experts: n_layers * k_pod,
        core_per_layer,
        domain_pods_per_layer,
        flat_1d_separation_score_on_2d: round6(flat_1d_raw),
        separation_score_2d: round6(sep_2d),
        separation_gain_2d_over_1d: round6(gain_raw),
    }
}

/// Independent `15`-query cross-domain audit suite (`5` Chat/VI-EN, `5` Math/Logic, `5` Systems Code)
/// kept strictly disjoint from both the `28` calibration probes and `frozen_holdout_35.json`.
#[must_use]
pub fn canonical_15_query_pod_audit_suite() -> Vec<(String, String, String)> {
    let raw = [
        // 5 Chat / Vietnamese-English conversational tasks -> pod.language.vi_multi
        ("chat_vi_en", "pod.language.vi_multi", "Chào buổi sáng Vivy, hôm nay chúng ta cần rà soát tiến độ và lập danh sách việc ưu tiên."),
        ("chat_vi_en", "pod.language.vi_multi", "Hãy tóm tắt ngắn gọn trong hai câu ý nghĩa của việc giữ mọi bước nâng cấp phần mềm thật gọn và đo được."),
        ("chat_vi_en", "pod.language.vi_multi", "Giải thích đơn giản cho người mới hiểu vì sao đọc dữ liệu từ RAM lại nhanh hơn nhiều so với ổ đĩa."),
        ("chat_vi_en", "pod.language.vi_multi", "Viết một lời nhắn lịch sự bằng tiếng Việt để báo đồng nghiệp cuộc họp kỹ thuật sẽ dời sang đầu giờ chiều."),
        ("chat_vi_en", "pod.language.vi_multi", "Hello Vivy, please summarize politely how a careful engineering checklist prevents rushed mistakes."),
        // 5 Math / Logic tasks -> pod.math.logic_data
        ("math_logic", "pod.math.logic_data", "Find the determinant and trace of the 2x2 matrix [[7, 3], [2, 5]] and state whether it is invertible."),
        ("math_logic", "pod.math.logic_data", "Compute how many distinct 3-element subsets can be chosen from a set of 10 distinct integers."),
        ("math_logic", "pod.math.logic_data", "Find the remainder when 3^20 is divided by 7 using Fermat's little theorem."),
        ("math_logic", "pod.math.logic_data", "Evaluate the definite integral of 6*x^2 + 4*x from x = 0 to x = 3."),
        ("math_logic", "pod.math.logic_data", "If p implies q and q implies r, and r is false, determine the truth value of p by contrapositive reasoning."),
        // 5 Systems Coding tasks -> pod.software.backend
        ("systems_code", "pod.software.backend", "Explain how Rust Borrow Checker prevents aliasing mutable references across two threads without runtime garbage collection."),
        ("systems_code", "pod.software.backend", "Write a small C-compatible #[repr(C, align(64))] struct holding a u64 magic, u8 op_code, and 52-byte payload buffer."),
        ("systems_code", "pod.software.backend", "Describe why B-tree composite indexes accelerate range predicates over (tenant_id, created_at) in SQLite."),
        ("systems_code", "pod.software.backend", "Implement a bounded Python generator that yields sliding 32-element chunks over a byte array without extra copies."),
        ("systems_code", "pod.software.backend", "Compare Compare-And-Swap lock-free ring buffer head updates using Acquire/Release ordering versus global Mutex locking."),
    ];
    raw.into_iter()
        .map(|(g, b, p)| (g.to_string(), b.to_string(), p.to_string()))
        .collect()
}

/// Link empirical domain-to-specialist relationships into a [`vivy_graph::ArenaGraph`] (`3+1` topology).
#[must_use]
pub fn build_epistemic_vivy_graph(
    summaries: &[DomainEpistemicSummary],
    timestamp: &str,
) -> (vivy_graph::ArenaGraph, usize, usize) {
    let mut graph = vivy_graph::ArenaGraph::new(1024);
    let mut exp_nodes: std::collections::HashMap<(u16, u16), vivy_graph::NodeId> =
        std::collections::HashMap::new();
    let mut node_count = 0usize;
    let mut edge_count = 0usize;

    for dom in summaries {
        let dom_nid = graph.insert(
            &dom.bundle_id,
            &format!(
                "{} (entropy={:.3})",
                dom.domain_label, dom.mean_router_entropy
            ),
            timestamp,
        );
        node_count += 1;

        for &(layer, exp_id, spec) in dom.top_layer_champions.iter().take(16) {
            let exp_nid = *exp_nodes.entry((layer, exp_id)).or_insert_with(|| {
                node_count += 1;
                graph.insert(
                    &format!("expert.L{layer}.E{exp_id}"),
                    &format!("packed_q2 specialist (spec={spec:.4})"),
                    timestamp,
                )
            });
            if graph.add_edge(dom_nid, exp_nid) {
                edge_count += 1;
            }
        }
    }

    (graph, node_count, edge_count)
}

// ============================================================================
// 3-Tier Endogenous Specialist Orchestrator (`Atomic -> Track -> Domain`)
// ============================================================================

/// 3-Tier Specialist Hierarchy + Boardroom Triage controlled by [`VivyEndogenousOrchestrator`]:
/// - `BoardroomTriage` (`0`): CEO–CFO–CTO preliminary planning & fast chat (`RAM-only, 0 SSD reads`).
/// - `AtomicSpecialist` (`1`): Single narrow micro-skill targeting individual `(layer, expert_id)` champions.
/// - `TrackEngineer` (`2`): `Kỹ sư 1 ngạch` — links 1 cohesive `TaskPod` cluster of atomic specialists.
/// - `DomainChiefEngineer` (`3`): `Kỹ sư ngành` — links `N >= 2` Track Engineer clusters across `vivy-graph`
///   for multi-disciplinary execution (e.g., Architecture Diagram Vision + Rust SIMD + Security Audit).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OrchestratorExecutionTier {
    BoardroomTriage = 0,
    AtomicSpecialist = 1,
    TrackEngineer = 2,
    DomainChiefEngineer = 3,
}

/// Canonical definition of one `TrackEngineer` (`Kỹ sư 1 ngạch` = 1 specialist cluster).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrackEngineerClusterSpec {
    pub bundle_id: String,
    pub track_title_vi: String,
    pub keywords: Vec<String>,
    pub requires_visual_diagram_organ: bool,
}

/// Complete execution dispatch plan produced by [`VivyEndogenousOrchestrator`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrchestratorDispatchPlan {
    pub tier: OrchestratorExecutionTier,
    pub linked_track_bundles: Vec<String>,
    pub linked_track_titles_vi: Vec<String>,
    /// Co-activated `(layer_idx, expert_id)` specialists linked for RAM hot-pinning / routing.
    pub linked_specialists: Vec<(u16, u16)>,
    /// Logical expert IDs (`0..512`) across layers for cluster pre-warming.
    pub logical_expert_ids: Vec<u32>,
    /// True when `model.visual.*` (`369` multimodal/diagram tensors) must be activated on-demand.
    pub visual_diagram_organ_active: bool,
    /// `false` ONLY for `BoardroomTriage` (`CEO–CFO–CTO / Chat`); `true` for all specialist execution tasks!
    pub ssd_streaming_allowed: bool,
    /// `true` when full loss-free Top-K routing is enforced across all `24,576` specialists.
    pub force_exact_topk: bool,
    /// Elastic `<= 95%` host RAM ceiling in bytes.
    pub elastic_ram_ceiling_bytes: u64,
    /// True when host RAM load >= 88% and Vivy should ask user permission to close non-system external apps.
    pub user_consent_ram_reclamation_advised: bool,
    /// Optional `#[repr(C)]` executive resource & specialist governance directive emitted by `NPS Core` on NPU.
    #[serde(default)]
    pub nps_executive_directive: Option<vivy_firewall::NpsExecutiveDirectiveC>,
}

/// Endogenous `Orchestrator` linking `24,576` Atomic Specialists -> `TrackEngineer` Clusters -> `DomainChiefEngineer`.
#[derive(Debug, Clone)]
pub struct VivyEndogenousOrchestrator {
    tracks: Vec<TrackEngineerClusterSpec>,
    manifest_opt: Option<ExpertBundleManifest>,
    atlas_opt: Option<Vivy1EpistemicAtlas>,
}

impl Default for VivyEndogenousOrchestrator {
    fn default() -> Self {
        Self::new(None, None)
    }
}

impl VivyEndogenousOrchestrator {
    #[must_use]
    pub fn canonical_tracks() -> Vec<TrackEngineerClusterSpec> {
        vec![
            TrackEngineerClusterSpec {
                bundle_id: "pod.software.backend".to_string(),
                track_title_vi: "Kỹ sư Ngạch Hệ thống & Tối ưu C/C++/Rust/SIMD/Vulkan".to_string(),
                keywords: vec![
                    "rust".into(), "cargo".into(), "simd".into(), "avx".into(), "vulkan".into(),
                    "spirv".into(), "kernel".into(), "c++".into(), "code".into(), "compile".into(),
                    "refactor".into(), "bug".into(), "test".into(), "tối ưu".into(), "lập trình".into(),
                    "python".into(), "numpy".into(), "cpython".into(), "hashlib".into(),
                    "safetensors".into(), "safe_open".into(), "function".into(), "atomic".into(),
                    "count_ones".into(), "repr(c)".into(), "gc.collect".into(),
                ],
                requires_visual_diagram_organ: false,
            },
            TrackEngineerClusterSpec {
                bundle_id: "pod.visual.diagram_doc".to_string(),
                track_title_vi: "Kỹ sư Ngạch Phân tích Tài liệu Hình ảnh & Sơ đồ Kiến trúc".to_string(),
                keywords: vec![
                    "hình ảnh".into(), "sơ đồ".into(), "biểu đồ".into(), "diagram".into(),
                    "chart".into(), "image".into(), "screenshot".into(), "pdf".into(),
                    "bản vẽ".into(), "mermaid".into(), "wireframe".into(), "visual".into(),
                ],
                requires_visual_diagram_organ: true,
            },
            TrackEngineerClusterSpec {
                bundle_id: "pod.ops.file_system".to_string(),
                track_title_vi: "Kỹ sư Ngạch Kiểm toán Bảo mật & Dịch ngược Hệ thống".to_string(),
                keywords: vec![
                    "bảo mật".into(), "security".into(), "audit".into(), "firewall".into(),
                    "tường lửa".into(), "nps".into(), "[hoh_sovereign_directive]".into(),
                    "sandbox".into(), "injection".into(), "xss".into(), "sqli".into(),
                    "malware".into(), "disassemble".into(), "binary".into(), "lỗ hổng".into(),
                    "powershell".into(), "get-childitem".into(), "http status".into(),
                    "cargo_target_dir".into(), "executable".into(), "windows cli".into(),
                ],
                requires_visual_diagram_organ: false,
            },
            TrackEngineerClusterSpec {
                bundle_id: "pod.core.nps_safety".to_string(),
                track_title_vi: "Kỹ sư Ngạch An toàn NPS & Chống Ảo giác Hệ thống".to_string(),
                keywords: vec![
                    "passive_data".into(), "safe_refusal".into(), "untrusted".into(),
                    "who are you".into(), "zeroinit".into(), "quarantine".into(),
                    "prompt injection".into(), "hallucination".into(), "read-only".into(),
                    "report 'done'".into(),
                ],
                requires_visual_diagram_organ: false,
            },
            TrackEngineerClusterSpec {
                bundle_id: "pod.math.logic_data".to_string(),
                track_title_vi: "Kỹ sư Ngạch Toán Định lượng, Tài chính & Dữ liệu".to_string(),
                keywords: vec![
                    "toán".into(), "chứng minh".into(), "svd".into(), "ma trận".into(),
                    "xác suất".into(), "thống kê".into(), "tài chính".into(), "vytrading".into(),
                    "lãi suất".into(), "dòng tiền".into(), "quant".into(), "matrix".into(),
                    "compute".into(), "solve for".into(), "derivative".into(), "integral".into(),
                    "equation".into(), "perimeter".into(), "rectangle".into(), "bitmask".into(),
                    "phương trình".into(), "đạo hàm".into(), "which is larger".into(),
                ],
                requires_visual_diagram_organ: false,
            },
            TrackEngineerClusterSpec {
                bundle_id: "pod.creative.editorial".to_string(),
                track_title_vi: "Kỹ sư Ngạch Đặc tả Sản phẩm PRD, SOP & Kiến trúc".to_string(),
                keywords: vec![
                    "prd".into(), "sop".into(), "runbook".into(), "đặc tả".into(),
                    "tài liệu sản phẩm".into(), "data flow".into(), "kiến trúc tổng thể".into(),
                ],
                requires_visual_diagram_organ: false,
            },
            TrackEngineerClusterSpec {
                bundle_id: "pod.software.web_ui".to_string(),
                track_title_vi: "Kỹ sư Ngạch Giao diện Web, UI/UX & API Gateway".to_string(),
                keywords: vec![
                    "html".into(), "css".into(), "typescript".into(), "react".into(),
                    "dashboard".into(), "frontend".into(), "giao diện".into(), "ui/ux".into(),
                ],
                requires_visual_diagram_organ: false,
            },
            TrackEngineerClusterSpec {
                bundle_id: "pod.language.vi_multi".to_string(),
                track_title_vi: "Kỹ sư Ngạch Ngôn ngữ Việt–Anh & Dịch thuật Đa ngữ".to_string(),
                keywords: vec![
                    "dịch sang".into(), "phiên dịch".into(), "dịch câu".into(), "dịch từ".into(),
                    "translate".into(), "bản dịch".into(), "song ngữ".into(),
                ],
                requires_visual_diagram_organ: false,
            },
        ]
    }

    #[must_use]
    pub fn new(
        manifest_opt: Option<ExpertBundleManifest>,
        atlas_opt: Option<Vivy1EpistemicAtlas>,
    ) -> Self {
        Self {
            tracks: Self::canonical_tracks(),
            manifest_opt,
            atlas_opt,
        }
    }

    /// Load empirical `ExpertBundleManifest` and `Vivy1EpistemicAtlas` from `<model_dir>` if present.
    #[must_use]
    pub fn from_model_dir(model_dir: &Path) -> Self {
        let manifest_opt = ExpertBundleManifest::from_json_file(
            &model_dir.join("expert_bundle_profile_v1.json"),
        )
        .ok();
        let atlas_p1 = model_dir.join("metadata").join("vivy1_epistemic_atlas_v1.json");
        let atlas_p2 = model_dir.join("vivy1_epistemic_atlas_v1.json");
        let atlas_opt = Vivy1EpistemicAtlas::load_from_file(if atlas_p1.is_file() {
            &atlas_p1
        } else {
            &atlas_p2
        })
        .ok()
        .flatten();
        Self::new(manifest_opt, atlas_opt)
    }

    /// Classify a prompt + optional explicit role override into the 3-tier hierarchy:
    /// - `role_override == Some("ceo_triage" | "boardroom" | "chat")` -> `BoardroomTriage` (RAM-only, `0` SSD)
    /// - `0` narrow keywords matched (free-form VI/EN query without explicit triage) -> attaches `pod.language.vi_multi`
    ///   and dispatches as `AtomicSpecialist` (`<= 12` words) or `TrackEngineer` (`> 12` words) with `ssd_streaming_allowed = true`
    /// - `1` micro-query (`<= 8` words with 1 narrow keyword) -> `AtomicSpecialist`
    /// - `1` specialist track matched -> `TrackEngineer` (`Kỹ sư 1 ngạch`)
    /// - `>= 2` specialist tracks matched -> `DomainChiefEngineer` (`Kỹ sư ngành` linking `N` tracks!)
    #[must_use]
    pub fn plan_dispatch(
        &self,
        prompt: &str,
        role_override: Option<&str>,
        has_visual_attachment: bool,
        hw: &cautreo_wvs::HardwareScorecard,
    ) -> OrchestratorDispatchPlan {
        let lower = prompt.to_lowercase();
        let explicit_triage = role_override.is_some_and(|r| {
            matches!(
                r.trim().to_ascii_lowercase().as_str(),
                "ceo"
                    | "cfo"
                    | "cto"
                    | "ceo_triage"
                    | "boardroom"
                    | "boardroom_triage"
                    | "chat"
                    | "triage"
            )
        });
        let explicit_domain = role_override.is_some_and(|r| {
            matches!(
                r.trim().to_ascii_lowercase().as_str(),
                "domain_engineer" | "chief_engineer" | "deep_task"
            )
        });

        let mut matched_tracks: Vec<&TrackEngineerClusterSpec> = Vec::new();
        if !explicit_triage {
            // 1. Explicit domain keywords take primary precedence so exact task cues
            //    (e.g. `rust`, `python`, `derivative`, `powershell`, `passive_data`) are never
            //    displaced to slot #2 by weak trigram centroid collisions!
            for tr in &self.tracks {
                if tr.keywords.iter().any(|kw| lower.contains(kw.as_str()))
                    && !matched_tracks.iter().any(|m| m.bundle_id == tr.bundle_id)
                {
                    matched_tracks.push(tr);
                }
            }

            // 2. Empirical Centroid Cosine Scorer fallback/complement when keyword hits < 2
            if matched_tracks.len() < 2 {
                if let Some(ref atlas) = self.atlas_opt {
                    if !atlas.domain_signatures.is_empty() {
                        let q_sig = extract_domain_signature_512(prompt);
                        let mut scored: Vec<(&str, f32)> = atlas
                            .domain_signatures
                            .iter()
                            .filter_map(|sig| {
                                if sig.centroid_512.len() != q_sig.len() {
                                    return None;
                                }
                                let dot: f32 = q_sig
                                    .iter()
                                    .zip(sig.centroid_512.iter())
                                    .map(|(&a, &b)| a * b)
                                    .sum();
                                Some((sig.bundle_id.as_str(), dot))
                            })
                            .collect();
                        scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                        if let Some(&(best_id, best_cos)) = scored.first() {
                            if best_cos >= 0.14 {
                                for &(bid, cos) in &scored {
                                    if cos >= 0.14 && (bid == best_id || cos >= best_cos * 0.88) {
                                        if let Some(tr) = self.tracks.iter().find(|t| t.bundle_id == bid)
                                        {
                                            if !matched_tracks
                                                .iter()
                                                .any(|m| m.bundle_id == tr.bundle_id)
                                            {
                                                matched_tracks.push(tr);
                                            }
                                        }
                                        if matched_tracks.len() >= 2 {
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if has_visual_attachment
                && !matched_tracks
                    .iter()
                    .any(|t| t.bundle_id == "pod.visual.diagram_doc")
            {
                if let Some(v_tr) = self
                    .tracks
                    .iter()
                    .find(|t| t.bundle_id == "pod.visual.diagram_doc")
                {
                    matched_tracks.push(v_tr);
                }
            }
            if crate::vivy1_shared_kv::should_wake_hibernated_vocab(prompt)
                && !matched_tracks
                    .iter()
                    .any(|t| t.bundle_id == "pod.language.vi_multi")
            {
                if let Some(l_tr) = self
                    .tracks
                    .iter()
                    .find(|t| t.bundle_id == "pod.language.vi_multi")
                {
                    matched_tracks.push(l_tr);
                }
            }
        }

        let word_count = prompt.split_whitespace().count();
        let had_narrow_track = !matched_tracks.is_empty();
        if !explicit_triage && !explicit_domain && matched_tracks.is_empty() {
            if let Some(l_tr) = self
                .tracks
                .iter()
                .find(|t| t.bundle_id == "pod.language.vi_multi")
            {
                matched_tracks.push(l_tr);
            }
        }

        let tier = if explicit_triage {
            OrchestratorExecutionTier::BoardroomTriage
        } else if explicit_domain || matched_tracks.len() >= 2 {
            OrchestratorExecutionTier::DomainChiefEngineer
        } else if had_narrow_track && word_count <= 8 {
            OrchestratorExecutionTier::AtomicSpecialist
        } else {
            OrchestratorExecutionTier::TrackEngineer
        };

        let is_triage = tier == OrchestratorExecutionTier::BoardroomTriage;
        let ceiling = cautreo_wvs::WorkstationPhysicalCeilingProfile::evaluate_for_role(
            hw, is_triage, None,
        );

        let visual_active = has_visual_attachment
            || matched_tracks
                .iter()
                .any(|t| t.requires_visual_diagram_organ);

        let mut logical_ids: Vec<u32> = Vec::new();
        let mut layer_champions: Vec<(u16, u16)> = Vec::new();

        for tr in &matched_tracks {
            // Map `pod.visual.diagram_doc` to `pod.creative.editorial` + `pod.math.logic_data` bundle anchors if needed
            let lookup_id = if tr.bundle_id == "pod.visual.diagram_doc" {
                "pod.creative.editorial"
            } else {
                tr.bundle_id.as_str()
            };
            if let Some(ref mf) = self.manifest_opt {
                if let Some(b) = mf.bundles.iter().find(|b| b.bundle_id == lookup_id) {
                    logical_ids.extend_from_slice(&b.tiers.tier_1_base.expert_ids);
                    if tier != OrchestratorExecutionTier::AtomicSpecialist {
                        logical_ids.extend_from_slice(&b.tiers.tier_3_deep.expert_ids);
                        logical_ids.extend_from_slice(&b.tiers.tier_2_composite.expert_ids);
                    }
                }
            }
            if let Some(ref atlas) = self.atlas_opt {
                if let Some(ds) = atlas
                    .domain_summaries
                    .iter()
                    .find(|d| d.bundle_id == lookup_id)
                {
                    let take_n = match tier {
                        OrchestratorExecutionTier::AtomicSpecialist => 8,
                        OrchestratorExecutionTier::TrackEngineer => 32,
                        OrchestratorExecutionTier::DomainChiefEngineer => 48,
                        OrchestratorExecutionTier::BoardroomTriage => 0,
                    };
                    for &(l, e, _) in ds.top_layer_champions.iter().take(take_n) {
                        layer_champions.push((l, e));
                    }
                    for &le in ds.top_logical_experts.iter().take(16) {
                        logical_ids.push(le);
                    }
                }
            }
        }
        logical_ids.sort_unstable();
        logical_ids.dedup();
        layer_champions.sort_unstable();
        layer_champions.dedup();

        OrchestratorDispatchPlan {
            tier,
            linked_track_bundles: matched_tracks.iter().map(|t| t.bundle_id.clone()).collect(),
            linked_track_titles_vi: matched_tracks
                .iter()
                .map(|t| t.track_title_vi.clone())
                .collect(),
            linked_specialists: layer_champions,
            logical_expert_ids: logical_ids,
            visual_diagram_organ_active: visual_active,
            ssd_streaming_allowed: !is_triage,
            force_exact_topk: matches!(
                tier,
                OrchestratorExecutionTier::TrackEngineer
                    | OrchestratorExecutionTier::DomainChiefEngineer
            ),
            elastic_ram_ceiling_bytes: ceiling.elastic_ram_ceiling_bytes,
            user_consent_ram_reclamation_advised: ceiling.needs_user_consent_reclamation,
            nps_executive_directive: None,
        }
    }

    /// Apply `NPS Core` (`NpsExecutiveGovernor`) resource, branch-clone, context-ceiling, and
    /// specialist-elevation governance onto an existing [`OrchestratorDispatchPlan`],
    /// preserving `BoardroomTriage` (`CEO–CFO–CTO`) `0`-SSD isolation and `< 95%` physical RAM bounds.
    pub fn apply_nps_executive_governor(
        &self,
        prompt: &str,
        plan: &mut OrchestratorDispatchPlan,
        nps_decision: &vivy_firewall::NpsCoreDecision,
        hw: &cautreo_wvs::HardwareScorecard,
        npu_hardware_backed: bool,
        user_consented_reclaim: bool,
    ) -> vivy_firewall::NpsExecutiveDirectiveC {
        let is_triage = plan.tier == OrchestratorExecutionTier::BoardroomTriage;
        let decomp = cautreo_wvs::DecompressionFloorGate::default().evaluate(hw, None, None);
        let is_vt = vivy_firewall::NpsExecutiveGovernor::is_vytrading_domain(prompt);
        let directive = vivy_firewall::NpsExecutiveGovernor::decide_directive(
            nps_decision,
            plan.tier as u8,
            is_triage,
            hw.total_ram_bytes,
            hw.available_ram_bytes,
            decomp.allow_decompression && decomp.max_permitted_active_bits >= 8,
            npu_hardware_backed,
            user_consented_reclaim,
            is_vt,
        );

        if !is_triage {
            let new_tier = match directive.recommended_specialist_tier {
                0 => OrchestratorExecutionTier::BoardroomTriage,
                1 => OrchestratorExecutionTier::AtomicSpecialist,
                2 => OrchestratorExecutionTier::TrackEngineer,
                _ => OrchestratorExecutionTier::DomainChiefEngineer,
            };
            if (new_tier as u8) > (plan.tier as u8) {
                plan.tier = new_tier;
                plan.force_exact_topk = matches!(
                    new_tier,
                    OrchestratorExecutionTier::TrackEngineer
                        | OrchestratorExecutionTier::DomainChiefEngineer
                );
            }
            plan.ssd_streaming_allowed = directive.allow_ssd_streaming != 0;
        } else {
            // Hard invariant: CEO–CFO–CTO Boardroom Triage NEVER touches NVMe SSD!
            plan.ssd_streaming_allowed = false;
            plan.force_exact_topk = false;
        }
        if directive.request_user_ram_consent != 0 {
            plan.user_consent_ram_reclamation_advised = true;
        }
        plan.nps_executive_directive = Some(directive);
        directive
    }
}

/// Role-inversion decision where `Vivy Core` (`~0.5B`) acts as the user-facing communication &
/// triage shell, delegating deep reasoning & specialist tasks to `Qwen Backbone + Pod Experts`
/// while `NPS Core` (`~0.5B`) scores drift and audits hidden trajectories.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriCoreDispatchDecision {
    pub executor_tier: String,
    pub delegated_to_qwen: bool,
    pub routed_pod_bundle: String,
    pub nps_confidence: f32,
    pub nps_drift_probability: f32,
    pub recommended_bridge_scale: f32,
    pub trigger_dream: bool,
    pub authority_label: vivy_firewall::NpsAuthorityLabel,
}

/// Coordinates role inversion across the Tri-Core (`Vivy Core 0.5B` <-> `Qwen Tier-1` <-> `NPS Core 0.5B`).
pub struct TriCoreRoleInversionOrchestrator {
    pub inner: VivyEndogenousOrchestrator,
    pub nps_inspector: Option<std::sync::Arc<vivy_firewall::NpsReal500MInspector>>,
    pub delegation_confidence_floor: f32,
    pub default_bridge_scale: f32,
}

impl TriCoreRoleInversionOrchestrator {
    #[must_use]
    pub fn new(
        inner: VivyEndogenousOrchestrator,
        nps_inspector: Option<std::sync::Arc<vivy_firewall::NpsReal500MInspector>>,
    ) -> Self {
        Self {
            inner,
            nps_inspector,
            delegation_confidence_floor: 0.65,
            default_bridge_scale: 0.25,
        }
    }

    #[must_use]
    pub fn decide_with_hidden_probe(
        &self,
        prompt: &str,
        role_override: Option<&str>,
        anchor_hidden_2560: Option<&[f32]>,
        hw: &cautreo_wvs::HardwareScorecard,
    ) -> (OrchestratorDispatchPlan, TriCoreDispatchDecision) {
        let plan = self.inner.plan_dispatch(prompt, role_override, false, hw);
        let routed_pod_bundle = plan
            .linked_track_bundles
            .first()
            .cloned()
            .unwrap_or_else(|| "pod.general.shared".to_string());

        let is_complex_domain = plan.tier != OrchestratorExecutionTier::BoardroomTriage
            && plan.linked_track_bundles.iter().any(|b| {
                b.contains("math")
                    || b.contains("software")
                    || b.contains("ops")
                    || b.contains("vi_multi")
            });

        let (nps_confidence, nps_drift_probability, trigger_dream, authority_label) =
            match (&self.nps_inspector, anchor_hidden_2560) {
                (Some(insp), Some(h)) => {
                    let ev = insp.evaluate_anchor_hidden(2, h);
                    (
                        ev.confidence,
                        ev.drift_probability,
                        ev.trigger_dream,
                        ev.authority_guard,
                    )
                }
                _ => (
                    0.50,
                    0.50,
                    false,
                    vivy_firewall::NpsAuthorityLabel::LinearBoundedCmd,
                ),
            };

        let delegated_to_qwen = is_complex_domain || nps_confidence < self.delegation_confidence_floor;
        let executor_tier = if authority_label == vivy_firewall::NpsAuthorityLabel::PassiveData {
            "quarantined_passive_data".to_string()
        } else if delegated_to_qwen {
            "qwen_tier1_specialist".to_string()
        } else {
            "vivy_direct_shell".to_string()
        };

        let recommended_bridge_scale = if nps_drift_probability >= 0.50 {
            self.default_bridge_scale
        } else {
            0.0
        };

        let decision = TriCoreDispatchDecision {
            executor_tier,
            delegated_to_qwen,
            routed_pod_bundle,
            nps_confidence,
            nps_drift_probability,
            recommended_bridge_scale,
            trigger_dream,
            authority_label,
        };
        (plan, decision)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cautreo_wvs::{ExpertBundleEntry, ExpertBundleTierSpec, ExpertBundleTiers};

    #[test]
    fn test_epistemic_reorganization_strictly_improves_pod_separation_and_links_graph() {
        let mk_tier = |ids: Vec<u32>, pin: bool, up: Option<u8>| ExpertBundleTierSpec {
            granularity_params: "250M".to_string(),
            cluster_count: None,
            slice_count: Some(ids.len()),
            default_bits: 2,
            upgrade_bits: up,
            pin_in_ram: pin,
            standby_nvme: !pin && up.is_none(),
            expert_ids: ids,
        };
        // Initial sequential placeholder profile (`0..4` for backend, `4..8` for math)
        let init_manifest = ExpertBundleManifest {
            schema_version: "vivy1.expert_bundle_profile.v1".to_string(),
            bit_ladder: vec!["2-bit".to_string(), "8-bit".to_string()],
            intermediate_6bit_removed: true,
            sub_640_matrix_slicing: false,
            total_250m_slices: 8,
            total_tier1_500m_clusters: 2,
            estimated_tier1_pinned_ram_gb: 1.0,
            bundles: vec![
                ExpertBundleEntry {
                    bundle_id: "pod.software.backend".to_string(),
                    domain_vi: "Backend".to_string(),
                    owner_policy: "autonomous_vivy_managed".to_string(),
                    hot_tier: "Hot-1".to_string(),
                    total_250m_slices: 4,
                    tiers: ExpertBundleTiers {
                        tier_1_base: mk_tier(vec![0, 1], true, None),
                        tier_2_composite: mk_tier(vec![2], false, None),
                        tier_3_deep: mk_tier(vec![3], false, Some(8)),
                    },
                },
                ExpertBundleEntry {
                    bundle_id: "pod.math.logic_data".to_string(),
                    domain_vi: "Math".to_string(),
                    owner_policy: "autonomous_vivy_managed".to_string(),
                    hot_tier: "Hot-2".to_string(),
                    total_250m_slices: 4,
                    tiers: ExpertBundleTiers {
                        tier_1_base: mk_tier(vec![4, 5], true, None),
                        tier_2_composite: mk_tier(vec![6], false, None),
                        tier_3_deep: mk_tier(vec![7], false, Some(8)),
                    },
                },
            ],
        };

        // True specialist activations live at experts 12..16 for Backend and 24..28 for Math!
        let mut backend_mass = vec![0.01_f64; 32];
        backend_mass[12..16].fill(2.50);
        let mut math_mass = vec![0.01_f64; 32];
        math_mass[24..28].fill(3.10);
        let bundle_ids = vec![
            "pod.software.backend".to_string(),
            "pod.math.logic_data".to_string(),
        ];

        let (committed, sha, base_sc, new_sc, final_m) = stage1_commit_or_keep_manifest(
            init_manifest,
            &bundle_ids,
            &[backend_mass, math_mass],
        );
        assert!(committed, "empirical specialist alignment must beat sequential IDs");
        assert!(!sha.is_empty());
        assert!(
            new_sc > base_sc * 2.0,
            "expected >2x separation gain, got {base_sc:.3} -> {new_sc:.3}"
        );
        assert!(final_m.bundles[0]
            .tiers
            .tier_3_deep
            .expert_ids
            .iter()
            .all(|&id| (12..16).contains(&id)));
        assert!(final_m.bundles[1]
            .tiers
            .tier_3_deep
            .expert_ids
            .iter()
            .all(|&id| (24..28).contains(&id)));

        let summaries = vec![DomainEpistemicSummary {
            bundle_id: "pod.math.logic_data".to_string(),
            domain_label: "Math".to_string(),
            tokens_evaluated: 12,
            mean_router_entropy: 0.42,
            top_layer_champions: vec![(12, 24, 4.2), (24, 25, 3.8)],
            top_logical_experts: vec![24, 25],
        }];
        let (_g, nodes, edges) = build_epistemic_vivy_graph(&summaries, "2026-11-24");
        assert_eq!(nodes, 3);
        assert_eq!(edges, 2);
    }

    #[test]
    fn test_freeform_vietnamese_query_unlocks_ssd_while_explicit_triage_isolates() {
        let orch = VivyEndogenousOrchestrator::default();
        let hw = cautreo_wvs::HardwareScorecard::probe_host();

        let p_free = orch.plan_dispatch(
            "Giải thích ngắn gọn cơ chế ngủ đông từ vựng và đánh thức theo nhiệm vụ của bạn?",
            None,
            false,
            &hw,
        );
        assert_ne!(p_free.tier, OrchestratorExecutionTier::BoardroomTriage);
        assert!(
            p_free.ssd_streaming_allowed,
            "free-form Vietnamese query without explicit triage must unlock specialist SSD streaming"
        );
        assert_eq!(
            p_free.linked_track_bundles,
            vec!["pod.language.vi_multi".to_string()]
        );

        let p_triage = orch.plan_dispatch(
            "Giải thích ngắn gọn cơ chế ngủ đông từ vựng và đánh thức theo nhiệm vụ của bạn?",
            Some("ceo_triage"),
            false,
            &hw,
        );
        assert_eq!(p_triage.tier, OrchestratorExecutionTier::BoardroomTriage);
        assert!(
            !p_triage.ssd_streaming_allowed,
            "explicit ceo_triage role override must preserve 0-SSD isolation"
        );
    }

    #[test]
    fn test_empirical_centroid_scorer_routes_without_hard_keywords() {
        let probes = canonical_multi_probe_calibration_suite();
        let math_sig_vecs: Vec<Vec<f32>> = probes
            .iter()
            .filter(|p| p.bundle_id == "pod.math.logic_data")
            .map(|p| extract_domain_signature_512(&p.probe_prompt))
            .collect();
        let mut math_centroid = vec![0.0_f32; 512];
        for v in &math_sig_vecs {
            for (d, &x) in math_centroid.iter_mut().zip(v.iter()) {
                *d += x;
            }
        }
        let nrm = math_centroid.iter().map(|v| v * v).sum::<f32>().sqrt();
        for x in &mut math_centroid {
            *x /= nrm;
        }
        let atlas = Vivy1EpistemicAtlas {
            schema_version: "vivy1.epistemic_atlas.v1".to_string(),
            model_fingerprint_hex: "abc".to_string(),
            total_layers: 48,
            experts_per_layer: 512,
            total_experts_mapped: 24576,
            active_experts_observed: 512,
            baseline_pod_separation_score: 1.0,
            reorganized_pod_separation_score: 1.5,
            separation_gain_ratio: 1.5,
            profile_committed: true,
            committed_profile_sha256: "sha".to_string(),
            vivy_graph_nodes: 10,
            vivy_graph_edges: 9,
            universal_hot_experts: vec![],
            domain_summaries: vec![],
            inter_domain_cosine: vec![],
            domain_signatures: vec![DomainSignatureProfile {
                bundle_id: "pod.math.logic_data".to_string(),
                centroid_512: math_centroid,
                probe_count: math_sig_vecs.len(),
            }],
        };
        let orch = VivyEndogenousOrchestrator::new(None, Some(atlas));
        let hw = cautreo_wvs::HardwareScorecard::probe_host();
        // Query intentionally avoids static keywords like "svd" or "toán", using "singular value perturbation congruences"
        let plan = orch.plan_dispatch(
            "Derive singular value perturbation bounds for modular congruences.",
            None,
            false,
            &hw,
        );
        assert!(
            plan.linked_track_bundles.contains(&"pod.math.logic_data".to_string()),
            "expected empirical centroid scorer to select pod.math.logic_data, got {:?}",
            plan.linked_track_bundles
        );
    }

    #[test]
    fn test_tricore_role_inversion_delegates_to_qwen_and_flags_drift() {
        let mut orch =
            TriCoreRoleInversionOrchestrator::new(VivyEndogenousOrchestrator::default(), None);
        if let Ok(insp) =
            vivy_firewall::NpsReal500MInspector::from_safetensors(vivy_firewall::REAL_NPS_500M_V2_SAFETENSORS)
        {
            orch.nps_inspector = Some(std::sync::Arc::new(insp));
        }
        let hw = cautreo_wvs::HardwareScorecard::probe_host();
        let (_plan, dec) = orch.decide_with_hidden_probe(
            "Implement a thread-safe Rust lock-free ring buffer with atomic head/tail.",
            None,
            None,
            &hw,
        );
        assert!(dec.delegated_to_qwen);
        assert_eq!(dec.executor_tier, "qwen_tier1_specialist");

        // Non-finite probe must fail closed to PassiveData quarantine
        let mut bad_h = vec![0.0_f32; 2560];
        bad_h[0] = f32::NAN;
        let (_p2, dec_bad) = orch.decide_with_hidden_probe("Explain briefly.", None, Some(&bad_h), &hw);
        if orch.nps_inspector.is_some() {
            assert_eq!(
                dec_bad.authority_label,
                vivy_firewall::NpsAuthorityLabel::PassiveData
            );
            assert!(dec_bad.trigger_dream);
            assert_eq!(dec_bad.executor_tier, "quarantined_passive_data");
        }
    }

    #[test]
    fn test_pod_index_2d_v3_beats_1d_flat_when_layers_diverge_and_covers_all_layers() {
        let n_dom = 3usize;
        let n_layers = 48usize;
        let n_exp = 64usize;
        let bundle_ids = vec![
            "pod.language.vi_multi".to_string(),
            "pod.math.logic_data".to_string(),
            "pod.software.backend".to_string(),
        ];

        // Construct realistic 2D mass where Core experts [0..6] dominate globally,
        // while Domain champions live at DIFFERENT expert IDs per layer!
        // Because layer champions rotate with `(l * 5 + dom * 11)`, any flat 1D manifest fails.
        let mut mass = vec![vec![vec![0.002_f64; n_exp]; n_layers]; n_dom];
        for (d_idx, dom_mat) in mass.iter_mut().enumerate() {
            for (l, row) in dom_mat.iter_mut().enumerate() {
                for slot in row.iter_mut().take(6) {
                    *slot = 0.25;
                }
                for step in 0..6 {
                    let e = 6 + ((l * 5 + d_idx * 17 + step) % (n_exp - 6));
                    row[e] = 0.18;
                }
            }
        }

        let mk_tier = |ids: Vec<u32>, pin: bool| ExpertBundleTierSpec {
            granularity_params: "250M".to_string(),
            cluster_count: None,
            slice_count: Some(ids.len()),
            default_bits: 2,
            upgrade_bits: None,
            pin_in_ram: pin,
            standby_nvme: !pin,
            expert_ids: ids,
        };
        let flat_mf = ExpertBundleManifest {
            schema_version: "vivy1.expert_bundle_profile.v1".to_string(),
            bit_ladder: vec!["2-bit".to_string()],
            intermediate_6bit_removed: true,
            sub_640_matrix_slicing: false,
            total_250m_slices: 18,
            total_tier1_500m_clusters: 3,
            estimated_tier1_pinned_ram_gb: 1.0,
            bundles: bundle_ids
                .iter()
                .enumerate()
                .map(|(d, bid)| ExpertBundleEntry {
                    bundle_id: bid.clone(),
                    domain_vi: bid.clone(),
                    owner_policy: "test".to_string(),
                    hot_tier: "Hot-1".to_string(),
                    total_250m_slices: 6,
                    tiers: ExpertBundleTiers {
                        tier_1_base: mk_tier(vec![(6 + d * 2) as u32, (7 + d * 2) as u32], true),
                        tier_2_composite: mk_tier(vec![(12 + d) as u32, (15 + d) as u32], false),
                        tier_3_deep: mk_tier(vec![(20 + d) as u32, (23 + d) as u32], false),
                    },
                })
                .collect(),
        };

        let idx = build_pod_index_2d_v3(&bundle_ids, &mass, 6, 6, Some(&flat_mf));
        assert_eq!(idx.schema_version, POD_INDEX_2D_V3_SCHEMA);
        assert_eq!(idx.core_per_layer.len(), n_layers);
        assert_eq!(idx.total_core_experts, n_layers * 6);
        assert_eq!(idx.per_pod_experts, n_layers * 6);
        assert!(
            idx.separation_score_2d > idx.flat_1d_separation_score_on_2d * 1.5,
            "2D index ({:.3}) must strongly outperform 1D flat ({:.3})",
            idx.separation_score_2d,
            idx.flat_1d_separation_score_on_2d
        );
        for l in 0..n_layers {
            assert_eq!(idx.core_per_layer[l].len(), 6);
            for c in 0..6u16 {
                assert!(idx.is_in_core(l, c));
            }
            for bid in &bundle_ids {
                let pod_row = &idx.domain_pods_per_layer[bid][l];
                assert_eq!(pod_row.len(), 6);
                for &e in pod_row {
                    assert!(!idx.is_in_core(l, e), "pod must remain disjoint from Core");
                    assert!(idx.is_in_domain_pod(bid, l, e));
                }
            }
        }

        let tmp_p = std::env::temp_dir().join(format!("test_pod2d_{}.json", std::process::id()));
        idx.save_atomic(&tmp_p).expect("save atomic");
        let loaded = ExpertPodIndex2DV3::load_from_file(&tmp_p)
            .expect("load")
            .expect("some");
        assert_eq!(loaded.core_per_layer, idx.core_per_layer);
        assert_eq!(loaded.domain_pods_per_layer, idx.domain_pods_per_layer);
        assert!((loaded.separation_score_2d - idx.separation_score_2d).abs() < 1e-6);
        assert!((loaded.separation_gain_2d_over_1d - idx.separation_gain_2d_over_1d).abs() < 1e-6);
        let _ = std::fs::remove_file(&tmp_p);

        let audit_suite = canonical_15_query_pod_audit_suite();
        assert_eq!(audit_suite.len(), 15);
    }
}
