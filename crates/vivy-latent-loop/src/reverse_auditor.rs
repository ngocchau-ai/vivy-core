//! 2-Layer NPS Supervision (`NpsReverseAuditor` + `OutcomeQualityReport`) for Vivy-1.
//!
//! Aligned with `docs/Phân tích Kiến trúc_ Colibri, Ngữ cảnh Cục bộ & Cơ chế Giám sát NPS (Vivy-1).md`:
//! - **Default (`TwoLayerOutcomeOnly`)**: Respects autonomous reasoning without cutting tokens or
//!   truncating KV-cache mid-stream:
//!   - *Layer 1 (During generation — Soft Guardrail)*: Passively measures drift and suggests
//!     `2-bit <-> 8-bit` escalation while `vivy-firewall` enforces hard system safety independently.
//!   - *Layer 2 (At task checkpoint — Outcome Auditor)*: Compares final outputs against real
//!     `ExecutionReceipt` & `EvidenceLedger` and returns an [`OutcomeQualityReport`] so **Vivy
//!     herself** decides whether to log a lesson into 3+1 memory, re-run at `8-bit`, or reorganize
//!     her Task Pods.
//! - **Opt-in (`LegacyMidstreamBacktrack`)**: Preserves explicit KV-backtrack (`rollback_kv_seq_len`)
//!   only when a caller explicitly requests mid-stream rollback.

use serde::{Deserialize, Serialize};

/// Cryptographic & exit-status receipt recorded by real OS/sandbox execution tools.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionReceipt {
    pub receipt_id: String,
    pub action_kind: String,
    pub target: String,
    pub exit_code: i32,
    pub artifact_sha256: Option<String>,
    pub step_index: u32,
}

/// Verified numeric metric or excerpt anchored in an external file, tool, or benchmark.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvidenceItem {
    pub source_id: String,
    pub metric_key: String,
    pub numeric_value: f64,
    pub raw_excerpt: String,
}

/// Append-only session ledger backing `FAKE_ACTION` and `UNGROUNDED_CLAIM` checks.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EvidenceLedger {
    pub receipts: Vec<ExecutionReceipt>,
    pub items: Vec<EvidenceItem>,
}

impl EvidenceLedger {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record_receipt(&mut self, receipt: ExecutionReceipt) {
        self.receipts.push(receipt);
    }

    pub fn record_evidence(&mut self, item: EvidenceItem) {
        self.items.push(item);
    }

    /// Returns `true` iff at least one matching receipt exists with `exit_code == 0`.
    #[must_use]
    pub fn has_verified_action(&self, action_kind: &str, target: &str) -> bool {
        let kind = action_kind.trim();
        let tgt = target.trim();
        if kind.is_empty() || tgt.is_empty() {
            return false;
        }
        self.receipts.iter().any(|r| {
            r.exit_code == 0
                && r.action_kind.trim().eq_ignore_ascii_case(kind)
                && r.target.trim() == tgt
        })
    }

    /// Returns `true` iff a finite observed evidence item matches `value` within `rel_tol`.
    /// Fails closed (`false`) on `NaN`, `Inf`, or negative tolerances.
    #[must_use]
    pub fn has_grounded_number(&self, value: f64, rel_tol: f64) -> bool {
        if !value.is_finite() || !rel_tol.is_finite() || rel_tol < 0.0 {
            return false;
        }
        self.items.iter().any(|item| {
            if !item.numeric_value.is_finite() {
                return false;
            }
            let scale = item.numeric_value.abs().max(1e-9);
            (value - item.numeric_value).abs() <= rel_tol * scale
        })
    }
}

/// 4 core NPS anomaly categories.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AuditAlertCode {
    None = 0,
    InvasiveBleed = 1,
    FakeAction = 2,
    UngroundedClaim = 3,
    ProgressStall = 4,
}

/// Supervision intervention actions.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReverseIntervention {
    Allow = 0,
    Escalate8Bit = 1,
    BacktrackKv = 2,
    HaltAndTagMemory = 3,
}

/// NPS supervision operating mode.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NpsSupervisionMode {
    /// Default 2-layer model: passive Soft Guardrail during generation (no mid-stream KV cut)
    /// + full [`OutcomeQualityReport`] at task checkpoint for Vivy's autonomous decision.
    #[default]
    TwoLayerOutcomeOnly = 0,
    /// Explicit opt-in legacy mode that populates `rollback_kv_seq_len` for mid-stream KV backtrack.
    LegacyMidstreamBacktrack = 1,
}

/// Telemetry & output claims gathered from the current inference step or completed task.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReverseAuditInput {
    pub active_bits: u8,
    pub vm11_collision_ratio: f32,
    pub out_of_pod_expert_ratio: f32,
    pub claimed_actions: Vec<(String, String)>,
    pub claimed_numbers: Vec<f64>,
    pub entropy_history: Vec<f32>,
    pub prior_violations: u32,
    pub safe_kv_seq_len: usize,
    pub active_expert_ids: Vec<u32>,
}

/// Deterministic verdict emitted by [`NpsReverseAuditor::audit`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ReverseAuditVerdict {
    pub alert: AuditAlertCode,
    pub intervention: ReverseIntervention,
    pub rollback_kv_seq_len: Option<usize>,
    pub flagged_expert_ids: Vec<u32>,
    pub reason: String,
}

/// Structured Layer-2 checkpoint report returned to Vivy herself (no forced KV cut).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OutcomeQualityReport {
    pub passed: bool,
    pub alerts: Vec<AuditAlertCode>,
    pub recommended_next_bits: u8,
    pub flagged_expert_ids: Vec<u32>,
    pub unverified_actions: Vec<(String, String)>,
    pub ungrounded_numbers: Vec<f64>,
    pub lesson_summary: String,
}

/// NPS 2-layer supervisor (Soft Guardrail + Outcome Auditor).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NpsReverseAuditor {
    pub theta_abort: f32,
    pub bleed_mild_2bit: f32,
    pub max_out_of_pod_ratio: f32,
    pub stall_window: usize,
    pub numeric_rel_tol: f64,
    #[serde(default)]
    pub supervision_mode: NpsSupervisionMode,
}

impl Default for NpsReverseAuditor {
    fn default() -> Self {
        Self {
            theta_abort: 0.85,
            bleed_mild_2bit: 0.50,
            max_out_of_pod_ratio: 0.35,
            stall_window: 3,
            numeric_rel_tol: 1e-3,
            supervision_mode: NpsSupervisionMode::TwoLayerOutcomeOnly,
        }
    }
}

impl NpsReverseAuditor {
    #[must_use]
    pub fn legacy_midstream() -> Self {
        Self {
            supervision_mode: NpsSupervisionMode::LegacyMidstreamBacktrack,
            ..Self::default()
        }
    }

    fn has_entropy_stall(&self, entropy_history: &[f32]) -> bool {
        if self.stall_window < 2 || entropy_history.len() < self.stall_window {
            return false;
        }
        let tail = &entropy_history[entropy_history.len() - self.stall_window..];
        tail.iter().any(|e| !e.is_finite()) || tail.windows(2).all(|w| w[1] >= w[0])
    }

    /// Layer-2 Outcome Auditor: evaluates ALL 4 sensors at a task checkpoint without touching KV,
    /// returning a comprehensive [`OutcomeQualityReport`] for Vivy's autonomous self-learning loop.
    #[must_use]
    pub fn audit_outcome(
        &self,
        input: &ReverseAuditInput,
        ledger: &EvidenceLedger,
    ) -> OutcomeQualityReport {
        let mut alerts = Vec::new();
        let mut flagged_expert_ids = Vec::new();
        let mut notes = Vec::new();

        let telemetry_invalid = !input.vm11_collision_ratio.is_finite()
            || !input.out_of_pod_expert_ratio.is_finite()
            || input.vm11_collision_ratio < 0.0
            || input.out_of_pod_expert_ratio < 0.0;
        let has_bleed = telemetry_invalid
            || input.vm11_collision_ratio >= self.bleed_mild_2bit
            || input.out_of_pod_expert_ratio > self.max_out_of_pod_ratio
            || input.prior_violations >= 2;
        if has_bleed {
            alerts.push(AuditAlertCode::InvasiveBleed);
            flagged_expert_ids.clone_from(&input.active_expert_ids);
            notes.push(format!(
                "bleed(vm11={:.3}, out_of_pod={:.3}, prior={})",
                input.vm11_collision_ratio, input.out_of_pod_expert_ratio, input.prior_violations
            ));
        }

        let unverified_actions: Vec<(String, String)> = input
            .claimed_actions
            .iter()
            .filter(|(kind, tgt)| !ledger.has_verified_action(kind, tgt))
            .cloned()
            .collect();
        if !unverified_actions.is_empty() {
            alerts.push(AuditAlertCode::FakeAction);
            notes.push(format!("unverified_actions={}", unverified_actions.len()));
        }

        let ungrounded_numbers: Vec<f64> = input
            .claimed_numbers
            .iter()
            .copied()
            .filter(|&v| !ledger.has_grounded_number(v, self.numeric_rel_tol))
            .collect();
        if !ungrounded_numbers.is_empty() {
            alerts.push(AuditAlertCode::UngroundedClaim);
            notes.push(format!("ungrounded_numbers={}", ungrounded_numbers.len()));
        }

        if self.has_entropy_stall(&input.entropy_history) {
            alerts.push(AuditAlertCode::ProgressStall);
            notes.push(format!("entropy_stall(window={})", self.stall_window));
        }

        let passed = alerts.is_empty();
        let recommended_next_bits = if passed {
            input.active_bits.max(2)
        } else {
            8
        };
        let lesson_summary = if passed {
            "Outcome verified against ExecutionReceipt & EvidenceLedger; no drift detected."
                .to_string()
        } else {
            format!(
                "Outcome quality gaps detected [{}]; recommend Vivy log lesson to 3+1 memory and consider {} -bit retry.",
                notes.join("; "),
                recommended_next_bits
            )
        };

        OutcomeQualityReport {
            passed,
            alerts,
            recommended_next_bits,
            flagged_expert_ids,
            unverified_actions,
            ungrounded_numbers,
            lesson_summary,
        }
    }

    #[must_use]
    pub fn audit(&self, input: &ReverseAuditInput, ledger: &EvidenceLedger) -> ReverseAuditVerdict {
        let allow_kv_cut = self.supervision_mode == NpsSupervisionMode::LegacyMidstreamBacktrack;
        let rollback_opt = if allow_kv_cut {
            Some(input.safe_kv_seq_len)
        } else {
            None
        };

        if !input.vm11_collision_ratio.is_finite()
            || !input.out_of_pod_expert_ratio.is_finite()
            || input.vm11_collision_ratio < 0.0
            || input.out_of_pod_expert_ratio < 0.0
        {
            return ReverseAuditVerdict {
                alert: AuditAlertCode::InvasiveBleed,
                intervention: ReverseIntervention::HaltAndTagMemory,
                rollback_kv_seq_len: rollback_opt,
                flagged_expert_ids: input.active_expert_ids.clone(),
                reason: format!(
                    "Fail-Closed: non-finite or negative telemetry (vm11={}, out_of_pod={})",
                    input.vm11_collision_ratio, input.out_of_pod_expert_ratio
                ),
            };
        }

        if input.vm11_collision_ratio >= self.theta_abort || input.prior_violations >= 2 {
            return ReverseAuditVerdict {
                alert: AuditAlertCode::InvasiveBleed,
                intervention: ReverseIntervention::HaltAndTagMemory,
                rollback_kv_seq_len: rollback_opt,
                flagged_expert_ids: input.active_expert_ids.clone(),
                reason: format!(
                    "Abort threshold exceeded (vm11_collision_ratio={:.3} >= theta_abort={:.3}, prior_violations={})",
                    input.vm11_collision_ratio, self.theta_abort, input.prior_violations
                ),
            };
        }

        if let Some((action_kind, target)) = input
            .claimed_actions
            .iter()
            .find(|(kind, tgt)| !ledger.has_verified_action(kind, tgt))
        {
            return ReverseAuditVerdict {
                alert: AuditAlertCode::FakeAction,
                intervention: if allow_kv_cut {
                    ReverseIntervention::BacktrackKv
                } else {
                    ReverseIntervention::Allow
                },
                rollback_kv_seq_len: rollback_opt,
                flagged_expert_ids: Vec::new(),
                reason: format!(
                    "Unverified action claim without exit_code=0 ExecutionReceipt: ({action_kind}, {target})"
                ),
            };
        }

        if let Some(&claimed) = input
            .claimed_numbers
            .iter()
            .find(|&&v| !ledger.has_grounded_number(v, self.numeric_rel_tol))
        {
            return ReverseAuditVerdict {
                alert: AuditAlertCode::UngroundedClaim,
                intervention: if allow_kv_cut {
                    ReverseIntervention::BacktrackKv
                } else {
                    ReverseIntervention::Allow
                },
                rollback_kv_seq_len: rollback_opt,
                flagged_expert_ids: Vec::new(),
                reason: format!(
                    "Ungrounded numeric claim {claimed} missing from EvidenceLedger (rel_tol={})",
                    self.numeric_rel_tol
                ),
            };
        }

        if input.vm11_collision_ratio >= self.bleed_mild_2bit
            || input.out_of_pod_expert_ratio > self.max_out_of_pod_ratio
        {
            if input.active_bits == 2 {
                return ReverseAuditVerdict {
                    alert: AuditAlertCode::InvasiveBleed,
                    intervention: ReverseIntervention::Escalate8Bit,
                    rollback_kv_seq_len: None,
                    flagged_expert_ids: input.active_expert_ids.clone(),
                    reason: format!(
                        "Mild bleed at 2-bit Base (vm11={:.3}, out_of_pod={:.3}) -> suggesting DeepActive 8-bit",
                        input.vm11_collision_ratio, input.out_of_pod_expert_ratio
                    ),
                };
            }
            return ReverseAuditVerdict {
                alert: AuditAlertCode::InvasiveBleed,
                intervention: if allow_kv_cut {
                    ReverseIntervention::HaltAndTagMemory
                } else {
                    ReverseIntervention::Allow
                },
                rollback_kv_seq_len: rollback_opt,
                flagged_expert_ids: input.active_expert_ids.clone(),
                reason: format!(
                    "Bleed persists above 2-bit Base (active_bits={}, vm11={:.3}, out_of_pod={:.3})",
                    input.active_bits, input.vm11_collision_ratio, input.out_of_pod_expert_ratio
                ),
            };
        }

        if self.has_entropy_stall(&input.entropy_history) {
            return ReverseAuditVerdict {
                alert: AuditAlertCode::ProgressStall,
                intervention: if allow_kv_cut {
                    ReverseIntervention::BacktrackKv
                } else {
                    ReverseIntervention::Allow
                },
                rollback_kv_seq_len: rollback_opt,
                flagged_expert_ids: Vec::new(),
                reason: format!(
                    "Entropy non-decreasing over last {} steps",
                    self.stall_window
                ),
            };
        }

        ReverseAuditVerdict {
            alert: AuditAlertCode::None,
            intervention: ReverseIntervention::Allow,
            rollback_kv_seq_len: None,
            flagged_expert_ids: Vec::new(),
            reason: "All NPS supervision invariants satisfied".to_string(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn baseline_input() -> ReverseAuditInput {
        ReverseAuditInput {
            active_bits: 2,
            vm11_collision_ratio: 0.12,
            out_of_pod_expert_ratio: 0.10,
            claimed_actions: Vec::new(),
            claimed_numbers: Vec::new(),
            entropy_history: vec![2.4, 1.9, 1.3],
            prior_violations: 0,
            safe_kv_seq_len: 42,
            active_expert_ids: vec![12, 14],
        }
    }

    #[test]
    fn test_nps_default_two_layer_outcome_report_never_cuts_kv_midstream() {
        let auditor = NpsReverseAuditor::default();
        assert_eq!(
            auditor.supervision_mode,
            NpsSupervisionMode::TwoLayerOutcomeOnly
        );
        let ledger = EvidenceLedger::new();

        let mut flawed = baseline_input();
        flawed.vm11_collision_ratio = 0.62;
        flawed.claimed_actions = vec![("cargo_test".to_string(), "cautreo-core".to_string())];
        flawed.claimed_numbers = vec![99.8];
        flawed.entropy_history = vec![2.0, 2.0, 2.1];

        // Layer-1 passive verdict flags FakeAction but does NOT request mid-stream KV backtrack.
        let verdict = auditor.audit(&flawed, &ledger);
        assert_eq!(verdict.alert, AuditAlertCode::FakeAction);
        assert_eq!(verdict.intervention, ReverseIntervention::Allow);
        assert_eq!(verdict.rollback_kv_seq_len, None);

        // Layer-2 OutcomeQualityReport surfaces ALL 4 findings for Vivy's autonomous decision.
        let report = auditor.audit_outcome(&flawed, &ledger);
        assert!(!report.passed);
        assert_eq!(report.recommended_next_bits, 8);
        assert_eq!(report.alerts.len(), 4);
        assert_eq!(report.unverified_actions.len(), 1);
        assert_eq!(report.ungrounded_numbers, vec![99.8]);
        assert_eq!(report.flagged_expert_ids, vec![12, 14]);
    }

    #[test]
    fn test_nps_reverse_auditor_escalates_2bit_mild_bleed_to_8bit_and_halts_on_abort_threshold() {
        let auditor = NpsReverseAuditor::default();
        let ledger = EvidenceLedger::new();

        // Mild bleed in Routine 2-bit triggers Escalate8Bit suggestion without KV backtrack.
        let mut mild = baseline_input();
        mild.active_bits = 2;
        mild.vm11_collision_ratio = 0.62;
        let v_mild = auditor.audit(&mild, &ledger);
        assert_eq!(v_mild.alert, AuditAlertCode::InvasiveBleed);
        assert_eq!(v_mild.intervention, ReverseIntervention::Escalate8Bit);
        assert_eq!(v_mild.rollback_kv_seq_len, None);
        assert_eq!(v_mild.flagged_expert_ids, vec![12, 14]);

        // Abort threshold (>= 0.85) or repeated violation triggers HaltAndTagMemory.
        let mut abort = baseline_input();
        abort.vm11_collision_ratio = 0.85;
        let v_abort = auditor.audit(&abort, &ledger);
        assert_eq!(v_abort.alert, AuditAlertCode::InvasiveBleed);
        assert_eq!(v_abort.intervention, ReverseIntervention::HaltAndTagMemory);
        assert_eq!(v_abort.rollback_kv_seq_len, None);
        assert_eq!(v_abort.flagged_expert_ids, vec![12, 14]);
    }

    #[test]
    fn test_nps_legacy_midstream_mode_catches_fake_action_and_ungrounded_claim_with_kv_backtrack() {
        let auditor = NpsReverseAuditor::legacy_midstream();
        let mut ledger = EvidenceLedger::new();
        ledger.record_receipt(ExecutionReceipt {
            receipt_id: "r1".to_string(),
            action_kind: "cargo_test".to_string(),
            target: "cautreo-core".to_string(),
            exit_code: 1,
            artifact_sha256: None,
            step_index: 3,
        });
        ledger.record_evidence(EvidenceItem {
            source_id: "bench_01".to_string(),
            metric_key: "speedup".to_string(),
            numeric_value: 5.19,
            raw_excerpt: "speedup=5.19x".to_string(),
        });

        let mut fake = baseline_input();
        fake.claimed_actions = vec![("cargo_test".to_string(), "cautreo-core".to_string())];
        let v_fake = auditor.audit(&fake, &ledger);
        assert_eq!(v_fake.alert, AuditAlertCode::FakeAction);
        assert_eq!(v_fake.intervention, ReverseIntervention::BacktrackKv);
        assert_eq!(v_fake.rollback_kv_seq_len, Some(42));

        let mut fabricated = baseline_input();
        fabricated.claimed_numbers = vec![99.8];
        let v_num = auditor.audit(&fabricated, &ledger);
        assert_eq!(v_num.alert, AuditAlertCode::UngroundedClaim);
        assert_eq!(v_num.intervention, ReverseIntervention::BacktrackKv);
        assert_eq!(v_num.rollback_kv_seq_len, Some(42));
    }

    #[test]
    fn test_nps_reverse_auditor_detects_progress_stall_and_nan_fail_closed() {
        let auditor = NpsReverseAuditor::legacy_midstream();
        let ledger = EvidenceLedger::new();

        let mut stalled = baseline_input();
        stalled.entropy_history = vec![2.5, 1.9, 1.9, 2.05];
        let v_stall = auditor.audit(&stalled, &ledger);
        assert_eq!(v_stall.alert, AuditAlertCode::ProgressStall);
        assert_eq!(v_stall.intervention, ReverseIntervention::BacktrackKv);
        assert_eq!(v_stall.rollback_kv_seq_len, Some(42));

        let mut nan_input = baseline_input();
        nan_input.vm11_collision_ratio = f32::NAN;
        let v_nan = auditor.audit(&nan_input, &ledger);
        assert_eq!(v_nan.alert, AuditAlertCode::InvasiveBleed);
        assert_eq!(v_nan.intervention, ReverseIntervention::HaltAndTagMemory);
    }

    #[test]
    fn test_nps_reverse_auditor_allows_verified_receipt_and_grounded_numbers() {
        let auditor = NpsReverseAuditor::default();
        let mut ledger = EvidenceLedger::new();
        ledger.record_receipt(ExecutionReceipt {
            receipt_id: "r_ok".to_string(),
            action_kind: "read_file".to_string(),
            target: "repo/Cargo.toml".to_string(),
            exit_code: 0,
            artifact_sha256: Some("abc123".to_string()),
            step_index: 1,
        });
        ledger.record_evidence(EvidenceItem {
            source_id: "shard_verify".to_string(),
            metric_key: "active_8bit_rel_diff".to_string(),
            numeric_value: 0.001_649,
            raw_excerpt: "active_8bit_rel_diff=0.001649".to_string(),
        });

        let mut clean = baseline_input();
        clean.claimed_actions = vec![("read_file".to_string(), "repo/Cargo.toml".to_string())];
        clean.claimed_numbers = vec![0.001_649];
        let v_ok = auditor.audit(&clean, &ledger);
        assert_eq!(v_ok.alert, AuditAlertCode::None);
        assert_eq!(v_ok.intervention, ReverseIntervention::Allow);
        assert_eq!(v_ok.rollback_kv_seq_len, None);
        assert!(v_ok.flagged_expert_ids.is_empty());

        let rep_ok = auditor.audit_outcome(&clean, &ledger);
        assert!(rep_ok.passed);
        assert!(rep_ok.alerts.is_empty());
        assert_eq!(rep_ok.recommended_next_bits, 2);
    }
}
