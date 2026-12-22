//! `ThoughtState` — frozen contract from Vivy.v5
//! `src/vivy/nps_core/hypothesis_population/thought_state.py:352`.

use serde::{Deserialize, Serialize};

use crate::ValidationError;

/// The 8 valid states, in canonical order.
pub const VALID_STATES: [&str; 8] = [
    "active",
    "queued",
    "testing",
    "partially_verified",
    "verified",
    "rejected",
    "merged",
    "dormant",
];

/// Terminal states into which new evidence cannot be assimilated.
pub const TERMINAL_STATES: [&str; 3] = ["rejected", "merged", "dormant"];

fn is_valid_thought_id(s: &str) -> bool {
    let rest = s.strip_prefix("THOUGHT-").unwrap_or("");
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

fn check_unique_strings(v: &[String], field: &str) -> Result<(), ValidationError> {
    let mut seen = std::collections::HashSet::new();
    for (i, item) in v.iter().enumerate() {
        if item.trim().is_empty() {
            return Err(ValidationError::new(
                format!("{field}[{i}]"),
                "empty",
                "array entry must be non-empty",
            ));
        }
        if !seen.insert(item.as_str()) {
            return Err(ValidationError::new(
                field,
                "duplicate",
                "array must not contain duplicates",
            ));
        }
    }
    Ok(())
}

fn check_unit_interval(x: f64, field: &str) -> Result<(), ValidationError> {
    if !x.is_finite() || !(0.0..=1.0).contains(&x) {
        return Err(ValidationError::new(field, "range", "must be finite in [0, 1]"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Nested value objects
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Interpretation {
    pub summary: String,
    pub scope: String,
    pub excluded_scope: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hypothesis {
    pub claim: String,
    pub predicted_observations: Vec<String>,
    pub falsification_conditions: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Assumption {
    pub assumption_id: String,
    pub statement: String,
    pub confidence: f64,
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EvidenceBuckets {
    pub supporting: Vec<String>,
    pub opposing: Vec<String>,
    pub unresolved: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metrics {
    pub confidence: f64,
    pub novelty: f64,
    pub diversity: f64,
    pub expected_value: f64,
    pub information_need: f64,
    pub risk_if_wrong: f64,
    pub execution_cost: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VerificationPlan {
    pub questions: Vec<String>,
    pub required_experiments: Vec<String>,
    pub acceptable_evidence: Vec<String>,
    pub rejection_threshold: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutorProfile {
    pub skills: Vec<String>,
    pub tool_requirements: Vec<String>,
    pub preferred_model_class: String,
    pub independence_requirements: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Graph {
    pub dependencies: Vec<String>,
    pub contradictions: Vec<String>,
    pub overlaps: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Status {
    pub state: String,
    pub allowed_values: Vec<String>,
}

// ---------------------------------------------------------------------------
// Top-level ThoughtState
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ThoughtState {
    pub thought_id: String,
    pub parent_ids: Vec<String>,
    pub created_at: String,
    pub interpretation: Interpretation,
    pub hypothesis: Hypothesis,
    pub assumptions: Vec<Assumption>,
    pub evidence: EvidenceBuckets,
    pub metrics: Metrics,
    pub verification_plan: VerificationPlan,
    pub executor_profile: ExecutorProfile,
    pub graph: Graph,
    pub status: Status,
}

impl ThoughtState {
    pub fn validate(&self) -> Result<(), ValidationError> {
        if !is_valid_thought_id(&self.thought_id) {
            return Err(ValidationError::new(
                "thought_id",
                "pattern",
                "must match ^THOUGHT-[A-Za-z0-9._-]+$",
            ));
        }
        check_unique_strings(&self.parent_ids, "parent_ids")?;
        if self.parent_ids.contains(&self.thought_id) {
            return Err(ValidationError::new(
                "parent_ids",
                "self_reference",
                "must not contain own thought_id",
            ));
        }
        check_non_empty(&self.created_at, "created_at")?;
        crate::check_iso8601_tz(&self.created_at, "created_at")?;

        check_non_empty(&self.interpretation.summary, "interpretation.summary")?;
        check_non_empty(&self.interpretation.scope, "interpretation.scope")?;
        check_unique_strings(
            &self.interpretation.excluded_scope,
            "interpretation.excluded_scope",
        )?;

        check_non_empty(&self.hypothesis.claim, "hypothesis.claim")?;
        check_unique_strings(
            &self.hypothesis.predicted_observations,
            "hypothesis.predicted_observations",
        )?;
        check_unique_strings(
            &self.hypothesis.falsification_conditions,
            "hypothesis.falsification_conditions",
        )?;

        let mut seen_ids = std::collections::HashSet::new();
        for (i, a) in self.assumptions.iter().enumerate() {
            check_non_empty(&a.assumption_id, &format!("assumptions[{i}].assumption_id"))?;
            check_non_empty(&a.statement, &format!("assumptions[{i}].statement"))?;
            check_non_empty(&a.source, &format!("assumptions[{i}].source"))?;
            check_unit_interval(a.confidence, &format!("assumptions[{i}].confidence"))?;
            if !seen_ids.insert(a.assumption_id.as_str()) {
                return Err(ValidationError::new(
                    "assumptions",
                    "duplicate",
                    "assumption_id must be unique",
                ));
            }
        }

        check_unique_strings(&self.evidence.supporting, "evidence.supporting")?;
        check_unique_strings(&self.evidence.opposing, "evidence.opposing")?;
        check_unique_strings(&self.evidence.unresolved, "evidence.unresolved")?;

        for (name, val) in [
            ("metrics.confidence", self.metrics.confidence),
            ("metrics.novelty", self.metrics.novelty),
            ("metrics.diversity", self.metrics.diversity),
            ("metrics.expected_value", self.metrics.expected_value),
            ("metrics.information_need", self.metrics.information_need),
            ("metrics.risk_if_wrong", self.metrics.risk_if_wrong),
            ("metrics.execution_cost", self.metrics.execution_cost),
        ] {
            check_unit_interval(val, name)?;
        }

        check_unique_strings(&self.verification_plan.questions, "verification_plan.questions")?;
        check_unique_strings(
            &self.verification_plan.required_experiments,
            "verification_plan.required_experiments",
        )?;
        check_unique_strings(
            &self.verification_plan.acceptable_evidence,
            "verification_plan.acceptable_evidence",
        )?;
        check_unit_interval(
            self.verification_plan.rejection_threshold,
            "verification_plan.rejection_threshold",
        )?;

        check_unique_strings(&self.executor_profile.skills, "executor_profile.skills")?;
        check_unique_strings(
            &self.executor_profile.tool_requirements,
            "executor_profile.tool_requirements",
        )?;
        check_non_empty(
            &self.executor_profile.preferred_model_class,
            "executor_profile.preferred_model_class",
        )?;
        check_unique_strings(
            &self.executor_profile.independence_requirements,
            "executor_profile.independence_requirements",
        )?;

        check_unique_strings(&self.graph.dependencies, "graph.dependencies")?;
        check_unique_strings(&self.graph.contradictions, "graph.contradictions")?;
        check_unique_strings(&self.graph.overlaps, "graph.overlaps")?;

        if !VALID_STATES.contains(&self.status.state.as_str()) {
            return Err(ValidationError::new(
                "status.state",
                "enum",
                "must be one of VALID_STATES",
            ));
        }
        // allowed_values must exactly equal VALID_STATES in order.
        if self.status.allowed_values != VALID_STATES {
            return Err(ValidationError::new(
                "status.allowed_values",
                "exact_match",
                "must exactly equal VALID_STATES in canonical order",
            ));
        }
        Ok(())
    }

    pub fn to_canonical_json(&self) -> Result<String, serde_json::Error> {
        let value = serde_json::to_value(self)?;
        Ok(crate::to_canonical_json(&value))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> ThoughtState {
        ThoughtState {
            thought_id: "THOUGHT-001".into(),
            parent_ids: vec![],
            created_at: "2026-01-01T00:00:00Z".into(),
            interpretation: Interpretation {
                summary: "test".into(),
                scope: "unit".into(),
                excluded_scope: vec![],
            },
            hypothesis: Hypothesis {
                claim: "x > 0".into(),
                predicted_observations: vec!["obs".into()],
                falsification_conditions: vec!["cond".into()],
            },
            assumptions: vec![Assumption {
                assumption_id: "A1".into(),
                statement: "gravity exists".into(),
                confidence: 0.9,
                source: "physics".into(),
            }],
            evidence: EvidenceBuckets {
                supporting: vec!["EV-1".into()],
                opposing: vec![],
                unresolved: vec![],
            },
            metrics: Metrics {
                confidence: 0.8,
                novelty: 0.5,
                diversity: 0.5,
                expected_value: 0.5,
                information_need: 0.5,
                risk_if_wrong: 0.5,
                execution_cost: 0.5,
            },
            verification_plan: VerificationPlan {
                questions: vec!["q?".into()],
                required_experiments: vec![],
                acceptable_evidence: vec![],
                rejection_threshold: 0.1,
            },
            executor_profile: ExecutorProfile {
                skills: vec![],
                tool_requirements: vec![],
                preferred_model_class: "general".into(),
                independence_requirements: vec![],
            },
            graph: Graph {
                dependencies: vec![],
                contradictions: vec![],
                overlaps: vec![],
            },
            status: Status {
                state: "active".into(),
                allowed_values: VALID_STATES.iter().map(|s| s.to_string()).collect(),
            },
        }
    }

    #[test]
    fn valid_thought_passes() {
        assert!(sample().validate().is_ok());
    }

    #[test]
    fn bad_thought_id_rejected() {
        let mut t = sample();
        t.thought_id = "XX-1".into();
        assert!(t.validate().is_err());
    }

    #[test]
    fn self_parent_rejected() {
        let mut t = sample();
        t.parent_ids = vec!["THOUGHT-001".into()];
        assert!(t.validate().is_err());
    }

    #[test]
    fn bad_state_rejected() {
        let mut t = sample();
        t.status.state = "bogus".into();
        assert!(t.validate().is_err());
    }

    #[test]
    fn allowed_values_must_match_exactly() {
        let mut t = sample();
        t.status.allowed_values = vec!["active".into()];
        assert!(t.validate().is_err());
    }

    #[test]
    fn metric_out_of_range_rejected() {
        let mut t = sample();
        t.metrics.confidence = 2.0;
        assert!(t.validate().is_err());
    }
}
