//! `EvidencePacket` — frozen contract from Vivy.v5
//! `src/vivy/nps_core/evidence_assimilator/packet.py:199`.

use serde::{Deserialize, Serialize};

use crate::ValidationError;

fn deserialize_required_seed<'de, D>(deserializer: D) -> Result<Option<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Option::<i64>::deserialize(deserializer)
}

/// Nested value object: how to reproduce the evidence.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Reproducibility {
    pub command: String,
    pub environment: String,
    #[serde(deserialize_with = "deserialize_required_seed")]
    pub seed: Option<i64>,
}

/// The canonical evidence packet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidencePacket {
    pub evidence_id: String,
    pub task_id: String,
    pub executor_id: String,
    pub claim: String,
    pub result: String,
    pub method: String,
    pub artifacts: Vec<String>,
    pub confidence: f64,
    pub limitations: Vec<String>,
    pub failure_modes: Vec<String>,
    pub reproducibility: Reproducibility,
    pub affected_hypotheses: Vec<String>,
    pub provenance: Vec<String>,
    pub content_hash: String,
}

/// `^EV-[A-Za-z0-9._-]+$`
fn is_valid_evidence_id(s: &str) -> bool {
    let rest = s.strip_prefix("EV-").unwrap_or("");
    !rest.is_empty()
        && rest
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-')
}

/// `^TASK-[A-Za-z0-9._-]+$`
fn is_valid_task_id(s: &str) -> bool {
    let rest = s.strip_prefix("TASK-").unwrap_or("");
    !rest.is_empty()
        && rest
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '.' || c == '_' || c == '-')
}

fn check_non_empty(s: &str, field: &str) -> Result<(), ValidationError> {
    if s.trim().is_empty() {
        return Err(ValidationError::new(field, "empty", "must be non-empty"));
    }
    Ok(())
}

fn check_str_array(v: &[String], field: &str, unique: bool) -> Result<(), ValidationError> {
    let mut seen = std::collections::HashSet::new();
    for (i, item) in v.iter().enumerate() {
        if item.trim().is_empty() {
            return Err(ValidationError::new(
                format!("{field}[{i}]"),
                "empty",
                "array entry must be non-empty",
            ));
        }
        if unique && !seen.insert(item.as_str()) {
            return Err(ValidationError::new(
                field,
                "duplicate",
                "array must not contain duplicates",
            ));
        }
    }
    Ok(())
}

fn check_confidence(x: f64, field: &str) -> Result<(), ValidationError> {
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(ValidationError::new(
            field,
            "range",
            "must be finite in [0, 1]",
        ));
    }
    Ok(())
}

impl Reproducibility {
    pub fn validate(&self) -> Result<(), ValidationError> {
        check_non_empty(&self.command, "reproducibility.command")?;
        check_non_empty(&self.environment, "reproducibility.environment")?;
        Ok(())
    }
}

impl EvidencePacket {
    /// Validate all rules that live in Python's `__post_init__`.
    pub fn validate(&self) -> Result<(), ValidationError> {
        if !is_valid_evidence_id(&self.evidence_id) {
            return Err(ValidationError::new(
                "evidence_id",
                "pattern",
                "must match ^EV-[A-Za-z0-9._-]+$",
            ));
        }
        if !is_valid_task_id(&self.task_id) {
            return Err(ValidationError::new(
                "task_id",
                "pattern",
                "must match ^TASK-[A-Za-z0-9._-]+$",
            ));
        }
        for (name, val) in [
            ("executor_id", &self.executor_id),
            ("claim", &self.claim),
            ("result", &self.result),
            ("method", &self.method),
            ("content_hash", &self.content_hash),
        ] {
            check_non_empty(val, name)?;
        }
        check_confidence(self.confidence, "confidence")?;
        self.reproducibility.validate()?;
        if self.affected_hypotheses.is_empty() {
            return Err(ValidationError::new(
                "affected_hypotheses",
                "empty",
                "must be non-empty",
            ));
        }
        if self.provenance.is_empty() {
            return Err(ValidationError::new(
                "provenance",
                "empty",
                "must be non-empty",
            ));
        }
        check_str_array(&self.artifacts, "artifacts", true)?;
        check_str_array(&self.limitations, "limitations", false)?;
        check_str_array(&self.failure_modes, "failure_modes", false)?;
        check_str_array(&self.affected_hypotheses, "affected_hypotheses", true)?;
        check_str_array(&self.provenance, "provenance", true)?;
        Ok(())
    }

    /// Canonical JSON byte-form, matching Python's `to_canonical_json()`.
    pub fn to_canonical_json(&self) -> Result<String, serde_json::Error> {
        let value = serde_json::to_value(self)?;
        Ok(crate::to_canonical_json(&value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> EvidencePacket {
        EvidencePacket {
            evidence_id: "EV-001".into(),
            task_id: "TASK-001".into(),
            executor_id: "executor-a".into(),
            claim: "the sky is blue".into(),
            result: "confirmed".into(),
            method: "observation".into(),
            artifacts: vec!["art-1".into()],
            confidence: 0.95,
            limitations: vec![],
            failure_modes: vec![],
            reproducibility: Reproducibility {
                command: "run.sh".into(),
                environment: "linux".into(),
                seed: Some(42),
            },
            affected_hypotheses: vec!["THOUGHT-001".into()],
            provenance: vec!["prov-1".into()],
            content_hash: "abc123".into(),
        }
    }

    #[test]
    fn valid_packet_passes() {
        assert!(sample().validate().is_ok());
    }

    #[test]
    fn bad_evidence_id_rejected() {
        let mut p = sample();
        p.evidence_id = "XX-001".into();
        assert!(p.validate().is_err());
    }

    #[test]
    fn bad_task_id_rejected() {
        let mut p = sample();
        p.task_id = "T-001".into();
        assert!(p.validate().is_err());
    }

    #[test]
    fn confidence_out_of_range_rejected() {
        let mut p = sample();
        p.confidence = 1.5;
        assert!(p.validate().is_err());
    }

    #[test]
    fn empty_claim_rejected() {
        let mut p = sample();
        p.claim = "   ".into();
        assert!(p.validate().is_err());
    }

    #[test]
    fn duplicate_artifacts_rejected() {
        let mut p = sample();
        p.artifacts = vec!["a".into(), "a".into()];
        assert!(p.validate().is_err());
    }

    #[test]
    fn empty_affected_hypotheses_rejected() {
        let mut p = sample();
        p.affected_hypotheses = vec![];
        assert!(p.validate().is_err());
    }

    #[test]
    fn canonical_json_roundtrips_keys() {
        let json = sample().to_canonical_json().unwrap();
        // Keys must be sorted
        assert!(json.starts_with(r#"{"affected_hypotheses":"#));
        let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert!(parsed.is_object());
    }
}
