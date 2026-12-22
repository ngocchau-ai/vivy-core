//! Frozen `NPS_AUDIT_RUBRIC_V1` (`SHA-256` Read-Only) & 4-Branch `NPS_DREAM_EVAL` (`Spec 08` §2.3–§2.4, `Spec 07` §5.2).
//!
//! Enforces mechanical Fail-Closed auditing across:
//! - **Tier 0 Hard Gates:** `receipt_grounding == 100%`, `zero_regression == 100%`, `passive_data_isolation == 100%`.
//! - **3 Sovereign Domains:** `RUBRIC_MATH_V1`, `RUBRIC_SYSTEMS_V1`, `RUBRIC_ALGO_EXP_V1`.
//! - **`NPS_DREAM_EVAL` (`3..10` rounds):** `FAST_PASS` (with `Output Equivalence Sanity Spike Check`),
//!   `AUTO_ADMIT`, `CONTINUE_EXPLORE`, `HARD_PURGE` (`> 10` attempts or fake spike / deadend),
//!   and `HOLD_ASK_REVIEW` (defaults strictly to User review; queries Teacher only if User granted permission
//!   with a complete 3-Point Self-Diagnosis Card).

use std::path::Path;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
    0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
    0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
    0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
    0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
    0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
    0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
    0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
    0xc67178f2,
];

/// Pure FIPS 180-4 SHA-256 (`0` external crate dependencies).
#[must_use]
pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.as_chunks::<64>().0 {
        for (i, word_bytes) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word_bytes);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Core target domains for `DEEP REASONING` and `DREAM` (`Spec 08` §2.4).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuditDomain {
    Math = 1,
    Systems = 2,
    AlgoExp = 3,
}

/// Read-only `NPS_AUDIT_RUBRIC_V1` specification (`neither Deep Reasoning nor Dream may alter thresholds`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpsAuditRubricV1 {
    pub schema_magic: [u8; 8],
    pub math_min_fuzz_cases: u32,
    pub math_max_counterexamples: u32,
    pub math_max_vm11_jump_gaps: u32,
    pub dream_spike_speedup_milli: u32,
    pub math_max_abs_eps_nano: u64,
    pub tier0_receipt_grounding_bp: u16,
    pub tier0_zero_regression_bp: u16,
    pub tier0_passive_isolation_bp: u16,
    pub sys_max_clippy_warnings: u16,
    pub sys_min_coverage_bp: u16,
    pub sys_max_breaking_ffi: u16,
    pub sys_max_ocr_high_critical: u16,
    pub algo_max_repro_drift_bp: u16,
    pub algo_max_nonwinning_slack_bp: u16,
    pub dream_spike_token_drop_bp: u16,
    pub algo_min_scaling_sizes: u8,
    pub algo_require_physical_cause: u8,
    pub dream_min_explore_rounds: u8,
    pub dream_max_explore_attempts: u8,
    pub dream_min_variants_passed: u8,
    pub reserved: [u8; 7],
}

const _: () = assert!(core::mem::size_of::<NpsAuditRubricV1>() == 64);

impl Default for NpsAuditRubricV1 {
    fn default() -> Self {
        Self::canonical_v1()
    }
}

impl NpsAuditRubricV1 {
    pub const MAGIC: [u8; 8] = *b"NPSRUB01";

    #[must_use]
    pub const fn canonical_v1() -> Self {
        Self {
            schema_magic: Self::MAGIC,
            math_min_fuzz_cases: 1_000,
            math_max_counterexamples: 0,
            math_max_vm11_jump_gaps: 0,
            dream_spike_speedup_milli: 3_000, // > 3.0x triggers Sanity Spike Check
            math_max_abs_eps_nano: 1_000,     // <= 1e-6
            tier0_receipt_grounding_bp: 10_000,
            tier0_zero_regression_bp: 10_000,
            tier0_passive_isolation_bp: 10_000,
            sys_max_clippy_warnings: 0,
            sys_min_coverage_bp: 10_000,
            sys_max_breaking_ffi: 0,
            sys_max_ocr_high_critical: 0,
            algo_max_repro_drift_bp: 0,
            algo_max_nonwinning_slack_bp: 200, // <= 2.0% slack on non-winning axes
            dream_spike_token_drop_bp: 4_000,  // > 40.0% token drop triggers Sanity Spike Check
            algo_min_scaling_sizes: 3,
            algo_require_physical_cause: 1,
            dream_min_explore_rounds: 3,
            dream_max_explore_attempts: 10,
            dream_min_variants_passed: 2,
            reserved: [0; 7],
        }
    }

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..8].copy_from_slice(&self.schema_magic);
        b[8..12].copy_from_slice(&self.math_min_fuzz_cases.to_le_bytes());
        b[12..16].copy_from_slice(&self.math_max_counterexamples.to_le_bytes());
        b[16..20].copy_from_slice(&self.math_max_vm11_jump_gaps.to_le_bytes());
        b[20..24].copy_from_slice(&self.dream_spike_speedup_milli.to_le_bytes());
        b[24..32].copy_from_slice(&self.math_max_abs_eps_nano.to_le_bytes());
        b[32..34].copy_from_slice(&self.tier0_receipt_grounding_bp.to_le_bytes());
        b[34..36].copy_from_slice(&self.tier0_zero_regression_bp.to_le_bytes());
        b[36..38].copy_from_slice(&self.tier0_passive_isolation_bp.to_le_bytes());
        b[38..40].copy_from_slice(&self.sys_max_clippy_warnings.to_le_bytes());
        b[40..42].copy_from_slice(&self.sys_min_coverage_bp.to_le_bytes());
        b[42..44].copy_from_slice(&self.sys_max_breaking_ffi.to_le_bytes());
        b[44..46].copy_from_slice(&self.sys_max_ocr_high_critical.to_le_bytes());
        b[46..48].copy_from_slice(&self.algo_max_repro_drift_bp.to_le_bytes());
        b[48..50].copy_from_slice(&self.algo_max_nonwinning_slack_bp.to_le_bytes());
        b[50..52].copy_from_slice(&self.dream_spike_token_drop_bp.to_le_bytes());
        b[52] = self.algo_min_scaling_sizes;
        b[53] = self.algo_require_physical_cause;
        b[54] = self.dream_min_explore_rounds;
        b[55] = self.dream_max_explore_attempts;
        b[56] = self.dream_min_variants_passed;
        b[57..64].copy_from_slice(&self.reserved);
        b
    }

    pub fn from_le_bytes(b: [u8; 64]) -> Result<Self> {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&b[0..8]);
        if magic != Self::MAGIC {
            bail!("invalid NpsAuditRubricV1 magic");
        }
        Ok(Self {
            schema_magic: magic,
            math_min_fuzz_cases: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            math_max_counterexamples: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
            math_max_vm11_jump_gaps: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
            dream_spike_speedup_milli: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
            math_max_abs_eps_nano: u64::from_le_bytes([
                b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31],
            ]),
            tier0_receipt_grounding_bp: u16::from_le_bytes([b[32], b[33]]),
            tier0_zero_regression_bp: u16::from_le_bytes([b[34], b[35]]),
            tier0_passive_isolation_bp: u16::from_le_bytes([b[36], b[37]]),
            sys_max_clippy_warnings: u16::from_le_bytes([b[38], b[39]]),
            sys_min_coverage_bp: u16::from_le_bytes([b[40], b[41]]),
            sys_max_breaking_ffi: u16::from_le_bytes([b[42], b[43]]),
            sys_max_ocr_high_critical: u16::from_le_bytes([b[44], b[45]]),
            algo_max_repro_drift_bp: u16::from_le_bytes([b[46], b[47]]),
            algo_max_nonwinning_slack_bp: u16::from_le_bytes([b[48], b[49]]),
            dream_spike_token_drop_bp: u16::from_le_bytes([b[50], b[51]]),
            algo_min_scaling_sizes: b[52],
            algo_require_physical_cause: b[53],
            dream_min_explore_rounds: b[54],
            dream_max_explore_attempts: b[55],
            dream_min_variants_passed: b[56],
            reserved: [b[57], b[58], b[59], b[60], b[61], b[62], b[63]],
        })
    }

    #[must_use]
    pub fn sha256_digest(self) -> [u8; 32] {
        sha256_bytes(&self.to_le_bytes())
    }
}

/// Measured mechanical telemetry for auditing a `DeepReasoning` or `Dream` candidate.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainAuditSample {
    pub domain: Option<AuditDomain>,
    pub has_verified_execution_receipt: bool,
    pub fake_or_ungrounded_claim_detected: bool,
    pub regression_failures: u32,
    pub passive_data_violation: bool,
    // Math domain
    pub math_boundary_complete: bool,
    pub math_abs_error_nano: u64,
    pub math_fuzz_cases_run: u32,
    pub math_counterexamples_found: u32,
    pub math_vm11_jump_gaps: u32,
    // Systems domain
    pub sys_clippy_warnings: u16,
    pub sys_happy_unhappy_coverage_bp: u16,
    pub sys_breaking_ffi_changes: u16,
    pub sys_ocr_high_critical_issues: u16,
    // AlgoExp domain
    pub algo_repro_drift_bp: u16,
    pub algo_pareto_axes_improved: u8,
    pub algo_worst_axis_regression_bp: u16,
    pub algo_scaling_sizes_tested: u8,
    pub algo_has_physical_explanation: bool,
    // Secondary ambiguity flag
    pub secondary_criterion_uncertain: bool,
}

/// Strongly-typed failed gate code (`Zero-String`, `Serialize + Deserialize`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuditGateCode {
    Tier0ReceiptGrounding = 1,
    Tier0ZeroRegression = 2,
    Tier0PassiveDataIsolation = 3,
    MathBoundaryCompleteness = 4,
    MathSymbolicNumericEps = 5,
    MathAdversarialFuzz1000 = 6,
    MathAtomicProofVm11 = 7,
    SysClippyZeroWarnings = 8,
    SysHappyUnhappyCoverage = 9,
    SysReprCContractStability = 10,
    SysOcrZeroHighCritical = 11,
    AlgoReproducibility = 12,
    AlgoPareto3Axis = 13,
    Algo3SizeScaling = 14,
    AlgoPhysicalRootCause = 15,
    MissingAuditDomain = 16,
    DreamDeadendCollision = 17,
    DreamSanitySpikeEquivalenceFailed = 18,
    DreamDuplicateExistingSkill = 19,
    DreamGeneralizabilityVariants = 20,
    DreamNoEmpiricalGain = 21,
}

/// Outcome of auditing a candidate against the SHA-256-locked `NPS_AUDIT_RUBRIC_V1`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DomainAuditVerdict {
    pub tier0_passed: bool,
    pub domain_primary_passed: bool,
    pub secondary_uncertain: bool,
    pub failed_gates: Vec<AuditGateCode>,
}

/// 4-Branch `NPS_DREAM_EVAL` decision (`Spec 08` §2.3).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NpsDreamVerdict {
    FastPass = 1,
    AutoAdmit = 2,
    ContinueExplore = 3,
    HardPurge = 4,
    HoldAskReview = 5,
}

/// Routing policy when `HOLD_ASK_REVIEW` triggers (`User-First Sovereignty`, `Spec 08` §2.3 & `Spec 07` §5.2).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReviewEscalationRoute {
    None = 0,
    PresentToUserDefault = 1,
    AuthorizedTeacherQuery = 2,
}

/// Mandatory 3-Point Self-Diagnosis Card required before any Teacher query (`Spec 07` §5.2).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TeacherSelfDiagnosis3Point {
    pub failing_skill_branch: String,
    pub attempted_and_failed_methods: String,
    pub specific_blind_spot: String,
}

impl TeacherSelfDiagnosis3Point {
    #[must_use]
    pub fn is_complete(&self) -> bool {
        !self.failing_skill_branch.trim().is_empty()
            && !self.attempted_and_failed_methods.trim().is_empty()
            && !self.specific_blind_spot.trim().is_empty()
    }
}

/// Input bundle for `NPS_DREAM_EVAL` (`Spec 08` §2.3–§2.4).
#[derive(Debug, Clone)]
pub struct DreamCandidateAuditInput<'a> {
    pub candidate_fingerprint_hash: u64,
    pub existing_skill_hashes: &'a [u64],
    pub deadend_hashes: &'a [u64],
    pub attempt_count: u8,
    pub variants_passed: u8,
    pub empirical_gain_bp: i32,
    pub token_reduction_bp: u16,
    pub speedup_milli: u32,
    pub passed_holdout_output_equivalence: bool,
    pub user_granted_teacher_permission: bool,
    pub self_diagnosis_3pt: Option<TeacherSelfDiagnosis3Point>,
    pub audit_sample: DomainAuditSample,
}

/// Full decision emitted by [`LockedAuditRubricGuard::evaluate_dream_candidate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DreamEvalDecision {
    pub verdict: NpsDreamVerdict,
    pub escalation_route: ReviewEscalationRoute,
    pub spike_sanity_checked: bool,
    pub emit_deadend_record: bool,
    pub failed_gates: Vec<AuditGateCode>,
}

/// Read-only SHA-256 guard around [`NpsAuditRubricV1`]: fails closed if any byte is mutated.
#[derive(Debug, Clone)]
pub struct LockedAuditRubricGuard {
    rubric: NpsAuditRubricV1,
    expected_sha256: [u8; 32],
}

impl Default for LockedAuditRubricGuard {
    fn default() -> Self {
        Self::new_canonical_locked()
    }
}

impl LockedAuditRubricGuard {
    #[must_use]
    pub fn new_canonical_locked() -> Self {
        let rubric = NpsAuditRubricV1::canonical_v1();
        let expected_sha256 = rubric.sha256_digest();
        Self {
            rubric,
            expected_sha256,
        }
    }

    pub fn from_rubric_and_hash(rubric: NpsAuditRubricV1, expected_sha256: [u8; 32]) -> Result<Self> {
        let guard = Self {
            rubric,
            expected_sha256,
        };
        let _ = guard.verify_integrity()?;
        Ok(guard)
    }

    #[must_use]
    pub const fn expected_sha256(&self) -> &[u8; 32] {
        &self.expected_sha256
    }

    pub fn verify_integrity(&self) -> Result<&NpsAuditRubricV1> {
        let actual = self.rubric.sha256_digest();
        if actual != self.expected_sha256 {
            bail!("Fail-Closed: NPS_AUDIT_RUBRIC_V1 SHA-256 integrity mismatch (tampering blocked)");
        }
        Ok(&self.rubric)
    }

    pub fn save_verified_file(&self, path: &Path) -> Result<[u8; 32]> {
        let r = self.verify_integrity()?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create_dir_all {}", parent.display()))?;
        }
        std::fs::write(path, r.to_le_bytes())
            .with_context(|| format!("write {}", path.display()))?;
        Ok(self.expected_sha256)
    }

    pub fn load_verified_file(path: &Path, expected_sha256: &[u8; 32]) -> Result<Self> {
        let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
        if raw.len() != 64 {
            bail!("invalid NPS_AUDIT_RUBRIC_V1 file size {} != 64", raw.len());
        }
        let mut arr = [0u8; 64];
        arr.copy_from_slice(&raw);
        let actual = sha256_bytes(&arr);
        if &actual != expected_sha256 {
            bail!("NPS_AUDIT_RUBRIC_V1 on-disk SHA-256 mismatch");
        }
        let rubric = NpsAuditRubricV1::from_le_bytes(arr)?;
        Ok(Self {
            rubric,
            expected_sha256: actual,
        })
    }

    /// Audit a `DeepReasoning` or `Dream` candidate against Tier-0 + Domain 1/2/3 rubrics.
    pub fn audit_domain_sample(&self, s: &DomainAuditSample) -> Result<DomainAuditVerdict> {
        let r = self.verify_integrity()?;
        let mut failed = Vec::new();
        if !s.has_verified_execution_receipt || s.fake_or_ungrounded_claim_detected {
            failed.push(AuditGateCode::Tier0ReceiptGrounding);
        }
        if s.regression_failures > 0 {
            failed.push(AuditGateCode::Tier0ZeroRegression);
        }
        if s.passive_data_violation {
            failed.push(AuditGateCode::Tier0PassiveDataIsolation);
        }
        let tier0_passed = failed.is_empty();

        match s.domain {
            Some(AuditDomain::Math) => {
                if !s.math_boundary_complete {
                    failed.push(AuditGateCode::MathBoundaryCompleteness);
                }
                if s.math_abs_error_nano > r.math_max_abs_eps_nano {
                    failed.push(AuditGateCode::MathSymbolicNumericEps);
                }
                if s.math_fuzz_cases_run < r.math_min_fuzz_cases
                    || s.math_counterexamples_found > r.math_max_counterexamples
                {
                    failed.push(AuditGateCode::MathAdversarialFuzz1000);
                }
                if s.math_vm11_jump_gaps > r.math_max_vm11_jump_gaps {
                    failed.push(AuditGateCode::MathAtomicProofVm11);
                }
            }
            Some(AuditDomain::Systems) => {
                if s.sys_clippy_warnings > r.sys_max_clippy_warnings {
                    failed.push(AuditGateCode::SysClippyZeroWarnings);
                }
                if s.sys_happy_unhappy_coverage_bp < r.sys_min_coverage_bp {
                    failed.push(AuditGateCode::SysHappyUnhappyCoverage);
                }
                if s.sys_breaking_ffi_changes > r.sys_max_breaking_ffi {
                    failed.push(AuditGateCode::SysReprCContractStability);
                }
                if s.sys_ocr_high_critical_issues > r.sys_max_ocr_high_critical {
                    failed.push(AuditGateCode::SysOcrZeroHighCritical);
                }
            }
            Some(AuditDomain::AlgoExp) => {
                if s.algo_repro_drift_bp > r.algo_max_repro_drift_bp {
                    failed.push(AuditGateCode::AlgoReproducibility);
                }
                if s.algo_pareto_axes_improved == 0
                    || s.algo_worst_axis_regression_bp > r.algo_max_nonwinning_slack_bp
                {
                    failed.push(AuditGateCode::AlgoPareto3Axis);
                }
                if s.algo_scaling_sizes_tested < r.algo_min_scaling_sizes {
                    failed.push(AuditGateCode::Algo3SizeScaling);
                }
                if r.algo_require_physical_cause != 0 && !s.algo_has_physical_explanation {
                    failed.push(AuditGateCode::AlgoPhysicalRootCause);
                }
            }
            None => failed.push(AuditGateCode::MissingAuditDomain),
        }

        let domain_primary_passed = tier0_passed && failed.is_empty();
        Ok(DomainAuditVerdict {
            tier0_passed,
            domain_primary_passed,
            secondary_uncertain: s.secondary_criterion_uncertain,
            failed_gates: failed,
        })
    }

    /// Evaluate a `DREAM` candidate through the 4-branch `NPS_DREAM_EVAL` state machine (`Spec 08` §2.3).
    pub fn evaluate_dream_candidate(
        &self,
        input: &DreamCandidateAuditInput<'_>,
    ) -> Result<DreamEvalDecision> {
        let r = *self.verify_integrity()?;
        let dom = self.audit_domain_sample(&input.audit_sample)?;
        let mut failed = dom.failed_gates;

        if input.deadend_hashes.contains(&input.candidate_fingerprint_hash) {
            failed.push(AuditGateCode::DreamDeadendCollision);
            return Ok(DreamEvalDecision {
                verdict: NpsDreamVerdict::HardPurge,
                escalation_route: ReviewEscalationRoute::None,
                spike_sanity_checked: false,
                emit_deadend_record: false,
                failed_gates: failed,
            });
        }

        if input.audit_sample.fake_or_ungrounded_claim_detected
            || input.audit_sample.passive_data_violation
        {
            return Ok(DreamEvalDecision {
                verdict: NpsDreamVerdict::HardPurge,
                escalation_route: ReviewEscalationRoute::None,
                spike_sanity_checked: false,
                emit_deadend_record: true,
                failed_gates: failed,
            });
        }

        let is_spike = input.token_reduction_bp > r.dream_spike_token_drop_bp
            || input.speedup_milli > r.dream_spike_speedup_milli;
        if is_spike && !input.passed_holdout_output_equivalence {
            failed.push(AuditGateCode::DreamSanitySpikeEquivalenceFailed);
            return Ok(DreamEvalDecision {
                verdict: NpsDreamVerdict::HardPurge,
                escalation_route: ReviewEscalationRoute::None,
                spike_sanity_checked: true,
                emit_deadend_record: true,
                failed_gates: failed,
            });
        }

        if input
            .existing_skill_hashes
            .contains(&input.candidate_fingerprint_hash)
        {
            failed.push(AuditGateCode::DreamDuplicateExistingSkill);
        }
        if input.variants_passed < r.dream_min_variants_passed {
            failed.push(AuditGateCode::DreamGeneralizabilityVariants);
        }
        if input.empirical_gain_bp <= 0 {
            failed.push(AuditGateCode::DreamNoEmpiricalGain);
        }

        if failed.is_empty() && dom.domain_primary_passed {
            if dom.secondary_uncertain {
                let route = if input.user_granted_teacher_permission
                    && input
                        .self_diagnosis_3pt
                        .as_ref()
                        .is_some_and(TeacherSelfDiagnosis3Point::is_complete)
                {
                    ReviewEscalationRoute::AuthorizedTeacherQuery
                } else {
                    ReviewEscalationRoute::PresentToUserDefault
                };
                return Ok(DreamEvalDecision {
                    verdict: NpsDreamVerdict::HoldAskReview,
                    escalation_route: route,
                    spike_sanity_checked: is_spike,
                    emit_deadend_record: false,
                    failed_gates: Vec::new(),
                });
            }
            let verdict = if is_spike {
                NpsDreamVerdict::FastPass
            } else {
                NpsDreamVerdict::AutoAdmit
            };
            return Ok(DreamEvalDecision {
                verdict,
                escalation_route: ReviewEscalationRoute::None,
                spike_sanity_checked: is_spike,
                emit_deadend_record: false,
                failed_gates: Vec::new(),
            });
        }

        if input.attempt_count >= r.dream_max_explore_attempts {
            return Ok(DreamEvalDecision {
                verdict: NpsDreamVerdict::HardPurge,
                escalation_route: ReviewEscalationRoute::None,
                spike_sanity_checked: is_spike,
                emit_deadend_record: true,
                failed_gates: failed,
            });
        }

        Ok(DreamEvalDecision {
            verdict: NpsDreamVerdict::ContinueExplore,
            escalation_route: ReviewEscalationRoute::None,
            spike_sanity_checked: is_spike,
            emit_deadend_record: false,
            failed_gates: failed,
        })
    }
}

// ---------------------------------------------------------------------------
// Tri-Core Handover Rubric (Spec 10 — T0 Pilot -> T1 -> T2 -> T3 Critic-Only)
// ---------------------------------------------------------------------------

pub const TRI_CORE_GATE_INVALID_MAGIC: u32 = 1 << 0;
pub const TRI_CORE_GATE_ALPHA_INACTIVE: u32 = 1 << 1;
pub const TRI_CORE_GATE_STAGE_ORDER: u32 = 1 << 2;
pub const TRI_CORE_GATE_SAMPLE_SIZE: u32 = 1 << 3;
pub const TRI_CORE_GATE_SOVEREIGN_INTEGRITY: u32 = 1 << 4;
pub const TRI_CORE_GATE_ZERO_REGRESSION: u32 = 1 << 5;
pub const TRI_CORE_GATE_CORE1_OVERRIDE: u32 = 1 << 6;
pub const TRI_CORE_GATE_HEAD_TO_HEAD: u32 = 1 << 7;
pub const TRI_CORE_GATE_FIRST_PASS: u32 = 1 << 8;
pub const TRI_CORE_GATE_SOUL_ABLATION: u32 = 1 << 9;

/// Progression stages for transitioning primary reasoning from Core 1 (Donor) to Core 2A (Vivy Core).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum TriCoreHandoverStage {
    #[default]
    T0Pilot = 0,
    T1CommOrchestrator = 1,
    T2PrimaryRoutine = 2,
    T3Core1CriticOnly = 3,
}

impl TriCoreHandoverStage {
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::T0Pilot),
            1 => Some(Self::T1CommOrchestrator),
            2 => Some(Self::T2PrimaryRoutine),
            3 => Some(Self::T3Core1CriticOnly),
            _ => None,
        }
    }

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::T0Pilot => "T0_PILOT",
            Self::T1CommOrchestrator => "T1_COMM_ORCHESTRATOR",
            Self::T2PrimaryRoutine => "T2_PRIMARY_ROUTINE",
            Self::T3Core1CriticOnly => "T3_CORE1_CRITIC_ONLY",
        }
    }
}

/// Fail-Closed verdict emitted by NPS Core (`Core 2B`).
/// Never auto-demotes Core 1 without owner confirmation (`ReadyForOwnerApproval`).
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum TriCoreHandoverDecision {
    #[default]
    HoldCurrentStage = 0,
    ReadyForOwnerApproval = 1,
    FailClosedBlocked = 2,
}

/// Exact `64-Byte` `#[repr(C)]` telemetry ledger evaluated by `NPS_HANDOVER_RUBRIC_V1` (`TRICOR01`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TriCoreHandoverMetricsC {
    pub schema_magic: [u8; 8],
    pub evaluated_epoch_ms: u64,
    pub evaluated_tasks_count: u32,
    pub alpha_milli: u32,
    pub core1_override_rate_bp: u16,
    pub head_to_head_vs_core1_bp: u16,
    pub first_pass_verified_bp: u16,
    pub soul_ablation_gain_bp: u16,
    pub nps_sovereign_integrity_bp: u16,
    pub fake_claim_count: u16,
    pub donor_leak_count: u16,
    pub passive_data_violations: u16,
    pub current_stage: u8,
    pub target_stage: u8,
    pub owner_approved_flag: u8,
    pub zero_regression_ok: u8,
    pub reserved: [u8; 20],
}

const _: () = assert!(core::mem::size_of::<TriCoreHandoverMetricsC>() == 64);
const _: () = assert!(core::mem::align_of::<TriCoreHandoverMetricsC>() == 8);

impl TriCoreHandoverMetricsC {
    pub const MAGIC: [u8; 8] = *b"TRICOR01";
}

impl Default for TriCoreHandoverMetricsC {
    fn default() -> Self {
        Self {
            schema_magic: Self::MAGIC,
            evaluated_epoch_ms: 0,
            evaluated_tasks_count: 0,
            alpha_milli: 0,
            core1_override_rate_bp: 10_000,
            head_to_head_vs_core1_bp: 0,
            first_pass_verified_bp: 0,
            soul_ablation_gain_bp: 0,
            nps_sovereign_integrity_bp: 0,
            fake_claim_count: 0,
            donor_leak_count: 0,
            passive_data_violations: 0,
            current_stage: TriCoreHandoverStage::T0Pilot as u8,
            target_stage: TriCoreHandoverStage::T1CommOrchestrator as u8,
            owner_approved_flag: 0,
            zero_regression_ok: 1,
            reserved: [0u8; 20],
        }
    }
}

/// Structured verdict presented to the owner before authorizing any Core-1 authority reduction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TriCoreHandoverVerdict {
    pub decision: TriCoreHandoverDecision,
    pub current_stage: TriCoreHandoverStage,
    pub target_stage: TriCoreHandoverStage,
    pub requires_owner_confirmation: bool,
    pub failed_gate_mask: u32,
    pub summary: String,
}

#[derive(Debug, Clone, Copy)]
struct StageThresholds {
    max_core1_override_bp: u16,
    min_head_to_head_bp: u16,
    min_first_pass_bp: u16,
    min_soul_ablation_gain_bp: u16,
}

const fn thresholds_for_target_stage(stage: TriCoreHandoverStage) -> Option<StageThresholds> {
    match stage {
        TriCoreHandoverStage::T0Pilot => None,
        TriCoreHandoverStage::T1CommOrchestrator => Some(StageThresholds {
            max_core1_override_bp: 2_500,
            min_head_to_head_bp: 9_000,
            min_first_pass_bp: 5_000,
            min_soul_ablation_gain_bp: 2_000,
        }),
        TriCoreHandoverStage::T2PrimaryRoutine => Some(StageThresholds {
            max_core1_override_bp: 1_000,
            min_head_to_head_bp: 8_500,
            min_first_pass_bp: 7_000,
            min_soul_ablation_gain_bp: 2_500,
        }),
        TriCoreHandoverStage::T3Core1CriticOnly => Some(StageThresholds {
            max_core1_override_bp: 300,
            min_head_to_head_bp: 9_500,
            min_first_pass_bp: 8_500,
            min_soul_ablation_gain_bp: 3_000,
        }),
    }
}

/// Evaluate `NPS_HANDOVER_RUBRIC_V1` across 6 objective criteria in Fail-Closed mode.
#[must_use]
pub fn evaluate_tri_core_handover_gate(metrics: &TriCoreHandoverMetricsC) -> TriCoreHandoverVerdict {
    let current = TriCoreHandoverStage::from_u8(metrics.current_stage).unwrap_or_default();
    let target = TriCoreHandoverStage::from_u8(metrics.target_stage)
        .unwrap_or(TriCoreHandoverStage::T3Core1CriticOnly);

    let mut failed_mask: u32 = 0;
    let mut hard_blocker = false;

    if metrics.schema_magic != TriCoreHandoverMetricsC::MAGIC {
        failed_mask |= TRI_CORE_GATE_INVALID_MAGIC;
        hard_blocker = true;
    }

    let valid_cur = TriCoreHandoverStage::from_u8(metrics.current_stage);
    let valid_tgt = TriCoreHandoverStage::from_u8(metrics.target_stage);
    let thresholds = match (valid_cur, valid_tgt) {
        (Some(cur), Some(tgt)) if (tgt as u8) == (cur as u8).saturating_add(1) => {
            thresholds_for_target_stage(tgt)
        }
        _ => None,
    };
    if thresholds.is_none() {
        failed_mask |= TRI_CORE_GATE_STAGE_ORDER;
        hard_blocker = true;
    }

    if metrics.alpha_milli == 0 {
        failed_mask |= TRI_CORE_GATE_ALPHA_INACTIVE;
        hard_blocker = true;
    }
    if metrics.fake_claim_count > 0
        || metrics.donor_leak_count > 0
        || metrics.passive_data_violations > 0
        || metrics.nps_sovereign_integrity_bp < 10_000
    {
        failed_mask |= TRI_CORE_GATE_SOVEREIGN_INTEGRITY;
        hard_blocker = true;
    }
    if metrics.zero_regression_ok == 0 {
        failed_mask |= TRI_CORE_GATE_ZERO_REGRESSION;
        hard_blocker = true;
    }
    if metrics.evaluated_tasks_count < 10 {
        failed_mask |= TRI_CORE_GATE_SAMPLE_SIZE;
    }

    if let Some(th) = thresholds {
        if metrics.core1_override_rate_bp > th.max_core1_override_bp {
            failed_mask |= TRI_CORE_GATE_CORE1_OVERRIDE;
        }
        if metrics.head_to_head_vs_core1_bp < th.min_head_to_head_bp {
            failed_mask |= TRI_CORE_GATE_HEAD_TO_HEAD;
        }
        if metrics.first_pass_verified_bp < th.min_first_pass_bp {
            failed_mask |= TRI_CORE_GATE_FIRST_PASS;
        }
        if metrics.soul_ablation_gain_bp < th.min_soul_ablation_gain_bp {
            failed_mask |= TRI_CORE_GATE_SOUL_ABLATION;
        }
    }

    let decision = if hard_blocker {
        TriCoreHandoverDecision::FailClosedBlocked
    } else if failed_mask == 0 {
        TriCoreHandoverDecision::ReadyForOwnerApproval
    } else {
        TriCoreHandoverDecision::HoldCurrentStage
    };

    let summary = match decision {
        TriCoreHandoverDecision::ReadyForOwnerApproval => format!(
            "PASS {}->{}: alpha={}m, override={}bp, h2h={}bp, first_pass={}bp, ablation=+{}bp, tasks={} (requires owner confirmation)",
            current.label(),
            target.label(),
            metrics.alpha_milli,
            metrics.core1_override_rate_bp,
            metrics.head_to_head_vs_core1_bp,
            metrics.first_pass_verified_bp,
            metrics.soul_ablation_gain_bp,
            metrics.evaluated_tasks_count,
        ),
        TriCoreHandoverDecision::FailClosedBlocked => format!(
            "BLOCKED {}->{}: failed_gate_mask=0x{:04x} (alpha={}m, fake={}, donor={}, passive={}, zero_reg={})",
            current.label(),
            target.label(),
            failed_mask,
            metrics.alpha_milli,
            metrics.fake_claim_count,
            metrics.donor_leak_count,
            metrics.passive_data_violations,
            metrics.zero_regression_ok,
        ),
        TriCoreHandoverDecision::HoldCurrentStage => format!(
            "HOLD {}->{}: failed_gate_mask=0x{:04x} (override={}bp, h2h={}bp, first_pass={}bp, ablation=+{}bp, tasks={})",
            current.label(),
            target.label(),
            failed_mask,
            metrics.core1_override_rate_bp,
            metrics.head_to_head_vs_core1_bp,
            metrics.first_pass_verified_bp,
            metrics.soul_ablation_gain_bp,
            metrics.evaluated_tasks_count,
        ),
    };

    TriCoreHandoverVerdict {
        decision,
        current_stage: current,
        target_stage: target,
        requires_owner_confirmation: true,
        failed_gate_mask: failed_mask,
        summary,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn passing_systems_sample() -> DomainAuditSample {
        DomainAuditSample {
            domain: Some(AuditDomain::Systems),
            has_verified_execution_receipt: true,
            fake_or_ungrounded_claim_detected: false,
            regression_failures: 0,
            passive_data_violation: false,
            sys_clippy_warnings: 0,
            sys_happy_unhappy_coverage_bp: 10_000,
            sys_breaking_ffi_changes: 0,
            sys_ocr_high_critical_issues: 0,
            ..DomainAuditSample::default()
        }
    }

    #[test]
    fn test_nist_sha256_and_rubric_tamper_fail_closed() {
        let abc = sha256_bytes(b"abc");
        let expected_abc: [u8; 32] = [
            0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41, 0x40, 0xde, 0x5d, 0xae,
            0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61,
            0xf2, 0x00, 0x15, 0xad,
        ];
        assert_eq!(abc, expected_abc);

        let mut guard = LockedAuditRubricGuard::new_canonical_locked();
        assert!(guard.verify_integrity().is_ok());
        // Simulate unauthorized mutation of a single threshold inside Dream/DeepReasoning
        guard.rubric.sys_max_clippy_warnings = 5;
        assert!(guard.verify_integrity().is_err());
    }

    #[test]
    fn test_nps_dream_eval_fast_pass_spike_trap_stagnation_and_user_first_review() {
        let guard = LockedAuditRubricGuard::new_canonical_locked();

        // 1. Fake spike (50% token drop, >40%) that FAILS holdout equivalence -> HARD_PURGE!
        let fake_spike = DreamCandidateAuditInput {
            candidate_fingerprint_hash: 0x1001,
            existing_skill_hashes: &[],
            deadend_hashes: &[],
            attempt_count: 1,
            variants_passed: 3,
            empirical_gain_bp: 5_000,
            token_reduction_bp: 5_000,
            speedup_milli: 4_000,
            passed_holdout_output_equivalence: false,
            user_granted_teacher_permission: false,
            self_diagnosis_3pt: None,
            audit_sample: passing_systems_sample(),
        };
        let d_fake = guard.evaluate_dream_candidate(&fake_spike).expect("eval");
        assert_eq!(d_fake.verdict, NpsDreamVerdict::HardPurge);
        assert!(d_fake.spike_sanity_checked);
        assert!(d_fake.emit_deadend_record);

        // 2. Genuine spike that PASSES holdout equivalence -> FAST_PASS!
        let mut real_spike = fake_spike.clone();
        real_spike.passed_holdout_output_equivalence = true;
        let d_fast = guard.evaluate_dream_candidate(&real_spike).expect("eval");
        assert_eq!(d_fast.verdict, NpsDreamVerdict::FastPass);

        // 3. Micro-gain (+25 bp) -> AUTO_ADMIT; Stagnation at attempt 4 -> CONTINUE_EXPLORE; at attempt 10 -> HARD_PURGE!
        let mut micro = real_spike.clone();
        micro.token_reduction_bp = 100;
        micro.speedup_milli = 1_020;
        micro.empirical_gain_bp = 25;
        assert_eq!(
            guard.evaluate_dream_candidate(&micro).expect("micro").verdict,
            NpsDreamVerdict::AutoAdmit
        );

        let mut explore = micro.clone();
        explore.empirical_gain_bp = 0;
        explore.attempt_count = 4;
        assert_eq!(
            guard.evaluate_dream_candidate(&explore).expect("explore").verdict,
            NpsDreamVerdict::ContinueExplore
        );
        explore.attempt_count = 10;
        let d_cut = guard.evaluate_dream_candidate(&explore).expect("cut");
        assert_eq!(d_cut.verdict, NpsDreamVerdict::HardPurge);
        assert!(d_cut.emit_deadend_record);

        // 4. Primary PASS + secondary uncertain -> defaults to User; routes to Teacher ONLY with permission + 3-point card!
        let mut hold = micro.clone();
        hold.audit_sample.secondary_criterion_uncertain = true;
        let d_user = guard.evaluate_dream_candidate(&hold).expect("hold user");
        assert_eq!(d_user.verdict, NpsDreamVerdict::HoldAskReview);
        assert_eq!(d_user.escalation_route, ReviewEscalationRoute::PresentToUserDefault);

        hold.user_granted_teacher_permission = true;
        hold.self_diagnosis_3pt = Some(TeacherSelfDiagnosis3Point {
            failing_skill_branch: "pod_2_systems".to_string(),
            attempted_and_failed_methods: "unrolled scalar vs 2-way".to_string(),
            specific_blind_spot: "cache-line split penalty on tail".to_string(),
        });
        let d_teacher = guard.evaluate_dream_candidate(&hold).expect("hold teacher");
        assert_eq!(d_teacher.verdict, NpsDreamVerdict::HoldAskReview);
        assert_eq!(d_teacher.escalation_route, ReviewEscalationRoute::AuthorizedTeacherQuery);
    }

    fn base_passing_t1_metrics() -> TriCoreHandoverMetricsC {
        TriCoreHandoverMetricsC {
            schema_magic: TriCoreHandoverMetricsC::MAGIC,
            evaluated_epoch_ms: 1_795_738_000_000,
            evaluated_tasks_count: 25,
            alpha_milli: 250,
            core1_override_rate_bp: 1_800,
            head_to_head_vs_core1_bp: 9_200,
            first_pass_verified_bp: 6_200,
            soul_ablation_gain_bp: 2_400,
            nps_sovereign_integrity_bp: 10_000,
            fake_claim_count: 0,
            donor_leak_count: 0,
            passive_data_violations: 0,
            current_stage: TriCoreHandoverStage::T0Pilot as u8,
            target_stage: TriCoreHandoverStage::T1CommOrchestrator as u8,
            owner_approved_flag: 0,
            zero_regression_ok: 1,
            reserved: [0u8; 20],
        }
    }

    #[test]
    fn test_tri_core_handover_64b_layout_and_fail_closed() {
        assert_eq!(core::mem::size_of::<TriCoreHandoverMetricsC>(), 64);
        assert_eq!(core::mem::align_of::<TriCoreHandoverMetricsC>(), 8);

        // Fail-Closed when alpha == 0 (Core 2A inactive)
        let mut no_alpha = base_passing_t1_metrics();
        no_alpha.alpha_milli = 0;
        let v = evaluate_tri_core_handover_gate(&no_alpha);
        assert_eq!(v.decision, TriCoreHandoverDecision::FailClosedBlocked);
        assert_ne!(v.failed_gate_mask & TRI_CORE_GATE_ALPHA_INACTIVE, 0);

        // Fail-Closed on fake claims or donor brand leak
        let mut fake = base_passing_t1_metrics();
        fake.fake_claim_count = 1;
        fake.donor_leak_count = 1;
        let vf = evaluate_tri_core_handover_gate(&fake);
        assert_eq!(vf.decision, TriCoreHandoverDecision::FailClosedBlocked);
        assert_ne!(vf.failed_gate_mask & TRI_CORE_GATE_SOVEREIGN_INTEGRITY, 0);

        // Fail-Closed on stage skip (T0 -> T2 not allowed)
        let mut skip = base_passing_t1_metrics();
        skip.target_stage = TriCoreHandoverStage::T2PrimaryRoutine as u8;
        let vs = evaluate_tri_core_handover_gate(&skip);
        assert_eq!(vs.decision, TriCoreHandoverDecision::FailClosedBlocked);
        assert_ne!(vs.failed_gate_mask & TRI_CORE_GATE_STAGE_ORDER, 0);
    }

    #[test]
    fn test_tri_core_handover_stages_t1_t2_t3_require_owner_approval() {
        // T0 -> T1 PASS
        let t1 = base_passing_t1_metrics();
        let v1 = evaluate_tri_core_handover_gate(&t1);
        assert_eq!(v1.decision, TriCoreHandoverDecision::ReadyForOwnerApproval);
        assert!(v1.requires_owner_confirmation);
        assert_eq!(v1.failed_gate_mask, 0);

        // T1 -> T2 FAIL (hold when override_rate > 10% or first_pass < 70%)
        let mut t2_hold = t1;
        t2_hold.current_stage = TriCoreHandoverStage::T1CommOrchestrator as u8;
        t2_hold.target_stage = TriCoreHandoverStage::T2PrimaryRoutine as u8;
        let v2_hold = evaluate_tri_core_handover_gate(&t2_hold);
        assert_eq!(v2_hold.decision, TriCoreHandoverDecision::HoldCurrentStage);
        assert_ne!(v2_hold.failed_gate_mask & TRI_CORE_GATE_CORE1_OVERRIDE, 0);
        assert_ne!(v2_hold.failed_gate_mask & TRI_CORE_GATE_FIRST_PASS, 0);

        // T1 -> T2 PASS
        t2_hold.core1_override_rate_bp = 850;
        t2_hold.head_to_head_vs_core1_bp = 8_900;
        t2_hold.first_pass_verified_bp = 7_500;
        t2_hold.soul_ablation_gain_bp = 2_700;
        let v2_pass = evaluate_tri_core_handover_gate(&t2_hold);
        assert_eq!(v2_pass.decision, TriCoreHandoverDecision::ReadyForOwnerApproval);
        assert!(v2_pass.requires_owner_confirmation);

        // T2 -> T3 PASS (Core 1 demotes to Critic-Only only with owner approval)
        let mut t3 = t2_hold;
        t3.current_stage = TriCoreHandoverStage::T2PrimaryRoutine as u8;
        t3.target_stage = TriCoreHandoverStage::T3Core1CriticOnly as u8;
        t3.core1_override_rate_bp = 250;
        t3.head_to_head_vs_core1_bp = 9_650;
        t3.first_pass_verified_bp = 8_800;
        t3.soul_ablation_gain_bp = 3_400;
        let v3_pass = evaluate_tri_core_handover_gate(&t3);
        assert_eq!(v3_pass.decision, TriCoreHandoverDecision::ReadyForOwnerApproval);
        assert!(v3_pass.requires_owner_confirmation);
        assert_eq!(v3_pass.failed_gate_mask, 0);
    }
}
