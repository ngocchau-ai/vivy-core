//! `AssimilationPlan` + `EvidenceImpact` — frozen contract from Vivy.v5
//! `src/vivy/nps_core/evidence_assimilator/impact.py:154` and `:92`.

use serde::{Deserialize, Serialize};

use crate::evidence_packet::EvidencePacket;
use crate::population_snapshot::PopulationSnapshot;
use crate::thought_state::{ThoughtState, TERMINAL_STATES};
use crate::ValidationError;

/// Valid `EvidenceImpact.classification` values.
pub const IMPACT_CLASSIFICATIONS: [&str; 3] = ["opposing", "supporting", "unresolved"];

fn is_valid_thought_id(s: &str) -> bool {
    let rest = s.strip_prefix("THOUGHT-").unwrap_or("");
    !rest.is_empty()
        && rest
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-')
}

/// One target of evidence impact.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceImpact {
    pub target_thought_id: String,
    pub classification: String,
}

/// The plan for assimilating an `EvidencePacket` into the population.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssimilationPlan {
    pub packet: EvidencePacket,
    pub impacts: Vec<EvidenceImpact>,
}

impl EvidenceImpact {
    pub fn validate(&self) -> Result<(), ValidationError> {
        if !is_valid_thought_id(&self.target_thought_id) {
            return Err(ValidationError::new(
                "target_thought_id",
                "pattern",
                "must match ^THOUGHT-[A-Za-z0-9._-]+$",
            ));
        }
        if !IMPACT_CLASSIFICATIONS.contains(&self.classification.as_str()) {
            return Err(ValidationError::new(
                "classification",
                "enum",
                "must be opposing|supporting|unresolved",
            ));
        }
        Ok(())
    }
}

impl AssimilationPlan {
    /// Sort `impacts` in-place by `target_thought_id`, matching Python's
    /// `__post_init__` canonical normalisation.
    pub fn normalize(&mut self) {
        self.impacts
            .sort_by(|a, b| a.target_thought_id.cmp(&b.target_thought_id));
    }

    /// Structural validation (Python's `__post_init__`).
    /// Snapshot-dependent rules live in `validate_for_snapshot`.
    pub fn validate(&self) -> Result<(), ValidationError> {
        self.packet.validate()?;
        if self.impacts.is_empty() {
            return Err(ValidationError::new(
                "impacts",
                "empty",
                "must be non-empty",
            ));
        }
        let mut seen = std::collections::HashSet::new();
        for (i, impact) in self.impacts.iter().enumerate() {
            impact.validate()?;
            if !seen.insert(impact.target_thought_id.as_str()) {
                return Err(ValidationError::new(
                    format!("impacts[{i}].target_thought_id"),
                    "duplicate",
                    "target_thought_ids must be unique",
                ));
            }
        }
        // Set of impact targets must exactly equal set(packet.affected_hypotheses)
        let impact_set: std::collections::HashSet<&str> = self
            .impacts
            .iter()
            .map(|x| x.target_thought_id.as_str())
            .collect();
        let affected_set: std::collections::HashSet<&str> = self
            .packet
            .affected_hypotheses
            .iter()
            .map(|s| s.as_str())
            .collect();
        if impact_set != affected_set {
            return Err(ValidationError::new(
                "impacts",
                "mismatch",
                "impact targets must exactly equal packet.affected_hypotheses",
            ));
        }
        Ok(())
    }

    /// Validate this plan against a specific `PopulationSnapshot`
    /// (from Vivy.v5 `impact.py:181-214`):
    /// 1. Structural validation of `self` and `snapshot`.
    /// 2. Every target thought must exist in `snapshot`.
    /// 3. No target thought may be in `TERMINAL_STATES` (`rejected`, `merged`, `dormant`).
    /// 4. `packet.evidence_id` must not already be present in any evidence bucket
    ///    of any target thought.
    pub fn validate_for_snapshot(
        &self,
        snapshot: &PopulationSnapshot,
    ) -> Result<(), ValidationError> {
        self.validate()?;
        snapshot.validate()?;

        let thought_by_id: std::collections::HashMap<&str, &ThoughtState> = snapshot
            .thoughts
            .iter()
            .map(|t| (t.thought_id.as_str(), t))
            .collect();

        let ev_id = &self.packet.evidence_id;
        for (idx, impact) in self.impacts.iter().enumerate() {
            let target_id = impact.target_thought_id.as_str();
            let Some(thought) = thought_by_id.get(target_id) else {
                return Err(ValidationError::new(
                    format!("impacts[{idx}].target_thought_id"),
                    "unknown_target",
                    "target thought does not exist in snapshot",
                ));
            };
            if TERMINAL_STATES.contains(&thought.status.state.as_str()) {
                return Err(ValidationError::new(
                    format!("impacts[{idx}].target_thought_id"),
                    "terminal_state",
                    "cannot assimilate evidence into terminal thought state",
                ));
            }
            if thought.evidence.supporting.contains(ev_id)
                || thought.evidence.opposing.contains(ev_id)
                || thought.evidence.unresolved.contains(ev_id)
            {
                return Err(ValidationError::new(
                    "packet.evidence_id",
                    "duplicate_evidence",
                    "evidence_id is already present in target thought evidence buckets",
                ));
            }
        }
        Ok(())
    }

    /// Canonical JSON byte-form. Impacts are sorted by `target_thought_id`
    /// first, matching Python's `__post_init__` normalisation.
    pub fn to_canonical_json(&self) -> Result<String, serde_json::Error> {
        let mut sorted = self.clone();
        sorted.normalize();
        let value = serde_json::to_value(&sorted)?;
        Ok(crate::to_canonical_json(&value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evidence_packet::Reproducibility;

    fn sample_packet() -> EvidencePacket {
        EvidencePacket {
            evidence_id: "EV-001".into(),
            task_id: "TASK-001".into(),
            executor_id: "ex".into(),
            claim: "c".into(),
            result: "r".into(),
            method: "m".into(),
            artifacts: vec![],
            confidence: 0.9,
            limitations: vec![],
            failure_modes: vec![],
            reproducibility: Reproducibility {
                command: "cmd".into(),
                environment: "env".into(),
                seed: None,
            },
            affected_hypotheses: vec!["THOUGHT-001".into(), "THOUGHT-002".into()],
            provenance: vec!["prov".into()],
            content_hash: "hash".into(),
        }
    }

    fn sample_impact(id: &str) -> EvidenceImpact {
        EvidenceImpact {
            target_thought_id: id.into(),
            classification: "supporting".into(),
        }
    }

    #[test]
    fn valid_plan_passes() {
        let plan = AssimilationPlan {
            packet: sample_packet(),
            impacts: vec![sample_impact("THOUGHT-001"), sample_impact("THOUGHT-002")],
        };
        assert!(plan.validate().is_ok());
    }

    #[test]
    fn empty_impacts_rejected() {
        let plan = AssimilationPlan {
            packet: sample_packet(),
            impacts: vec![],
        };
        assert!(plan.validate().is_err());
    }

    #[test]
    fn targets_must_match_affected_hypotheses() {
        let plan = AssimilationPlan {
            packet: sample_packet(),
            impacts: vec![sample_impact("THOUGHT-001")], // missing THOUGHT-002
        };
        assert!(plan.validate().is_err());
    }

    #[test]
    fn duplicate_targets_rejected() {
        let plan = AssimilationPlan {
            packet: sample_packet(),
            impacts: vec![sample_impact("THOUGHT-001"), sample_impact("THOUGHT-001")],
        };
        assert!(plan.validate().is_err());
    }

    #[test]
    fn bad_classification_rejected() {
        let mut impact = sample_impact("THOUGHT-001");
        impact.classification = "bogus".into();
        assert!(impact.validate().is_err());
    }
}
