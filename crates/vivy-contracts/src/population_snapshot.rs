//! `PopulationSnapshot` + `TransitionEvent` — frozen contract from Vivy.v5
//! `src/vivy/nps_core/hypothesis_population/lifecycle.py:274` and `:194`.

use serde::{Deserialize, Serialize};

use crate::thought_state::ThoughtState;
use crate::ValidationError;

/// Valid `TransitionEvent.operation` values.
pub const OPERATIONS: [&str; 4] = ["create", "branch", "merge", "prune"];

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

fn check_unique_thought_ids(v: &[String], field: &str) -> Result<(), ValidationError> {
    let mut seen = std::collections::HashSet::new();
    for (i, item) in v.iter().enumerate() {
        if !is_valid_thought_id(item) {
            return Err(ValidationError::new(
                format!("{field}[{i}]"),
                "pattern",
                "must match ^THOUGHT-[A-Za-z0-9._-]+$",
            ));
        }
        if !seen.insert(item.as_str()) {
            return Err(ValidationError::new(
                format!("{field}[{i}]"),
                "duplicate",
                "must not contain duplicates",
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// TransitionEvent
// ---------------------------------------------------------------------------

/// A single transition in the population history.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransitionEvent {
    pub event_id: String,
    pub timestamp: String,
    pub operation: String,
    pub actor: String,
    pub input_ids: Vec<String>,
    pub output_ids: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub disposition: Option<String>,
}

impl TransitionEvent {
    pub fn validate(&self) -> Result<(), ValidationError> {
        check_non_empty(&self.event_id, "event_id")?;
        check_non_empty(&self.actor, "actor")?;
        check_non_empty(&self.timestamp, "timestamp")?;
        crate::check_iso8601_tz(&self.timestamp, "timestamp")?;
        if !OPERATIONS.contains(&self.operation.as_str()) {
            return Err(ValidationError::new(
                "operation",
                "enum",
                "must be one of create|branch|merge|prune",
            ));
        }
        check_unique_thought_ids(&self.input_ids, "input_ids")?;
        check_unique_thought_ids(&self.output_ids, "output_ids")?;

        // Operation shape rules
        match self.operation.as_str() {
            "create" => {
                if !self.input_ids.is_empty() || self.output_ids.len() != 1 {
                    return Err(ValidationError::new(
                        "operation",
                        "shape",
                        "create requires 0 inputs and 1 output",
                    ));
                }
            }
            "branch" => {
                if self.input_ids.len() != 1 || self.output_ids.len() != 1 {
                    return Err(ValidationError::new(
                        "operation",
                        "shape",
                        "branch requires 1 input and 1 output",
                    ));
                }
                if self.input_ids[0] == self.output_ids[0] {
                    return Err(ValidationError::new(
                        "operation",
                        "shape",
                        "branch input and output must differ",
                    ));
                }
            }
            "merge" => {
                if self.input_ids.len() < 2 || self.output_ids.len() != 1 {
                    return Err(ValidationError::new(
                        "operation",
                        "shape",
                        "merge requires >=2 inputs and 1 output",
                    ));
                }
                if self.input_ids.contains(&self.output_ids[0]) {
                    return Err(ValidationError::new(
                        "operation",
                        "shape",
                        "merge output must not be among inputs",
                    ));
                }
                if !self.input_ids.windows(2).all(|w| w[0] <= w[1]) {
                    return Err(ValidationError::new(
                        "input_ids",
                        "order",
                        "merge input_ids must be in canonical sorted order",
                    ));
                }
            }
            "prune" => {
                if self.input_ids.len() != 1 || self.output_ids.len() != 1 {
                    return Err(ValidationError::new(
                        "operation",
                        "shape",
                        "prune requires 1 input and 1 output",
                    ));
                }
                if self.input_ids[0] != self.output_ids[0] {
                    return Err(ValidationError::new(
                        "operation",
                        "shape",
                        "prune input and output must be the same id",
                    ));
                }
                // reason and disposition are required for prune
                match &self.reason {
                    Some(r) if !r.trim().is_empty() => {}
                    _ => {
                        return Err(ValidationError::new(
                            "reason",
                            "required",
                            "prune requires a non-empty reason",
                        ));
                    }
                }
                match &self.disposition {
                    Some(d) if d == "rejected" || d == "dormant" => {}
                    _ => {
                        return Err(ValidationError::new(
                            "disposition",
                            "enum",
                            "prune disposition must be rejected|dormant",
                        ));
                    }
                }
            }
            _ => unreachable!(),
        }

        // For non-prune operations, reason/disposition must be None
        if self.operation != "prune" {
            if self.reason.is_some() {
                return Err(ValidationError::new(
                    "reason",
                    "forbidden",
                    "reason must be None for non-prune operations",
                ));
            }
            if self.disposition.is_some() {
                return Err(ValidationError::new(
                    "disposition",
                    "forbidden",
                    "disposition must be None for non-prune operations",
                ));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// PopulationSnapshot
// ---------------------------------------------------------------------------

/// A snapshot of the hypothesis population and its history.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PopulationSnapshot {
    pub thoughts: Vec<ThoughtState>,
    pub history: Vec<TransitionEvent>,
}

impl PopulationSnapshot {
    /// Sort `thoughts` in-place by `thought_id`, matching Python's
    /// `__post_init__` canonical normalisation.
    pub fn normalize(&mut self) {
        self.thoughts.sort_by(|a, b| a.thought_id.cmp(&b.thought_id));
    }

    pub fn validate(&self) -> Result<(), ValidationError> {
        // Unique thought_ids
        let mut seen_thoughts = std::collections::HashSet::new();
        for t in &self.thoughts {
            if !seen_thoughts.insert(t.thought_id.as_str()) {
                return Err(ValidationError::new(
                    "thoughts",
                    "duplicate",
                    "thought_ids must be unique",
                ));
            }
            t.validate()?;
        }

        // LineageIndex validation (from Vivy.v5 lineage.py:88-127):
        // 1. Every parent_id must reference an existing thought in the snapshot.
        for t in &self.thoughts {
            for parent_id in &t.parent_ids {
                if !seen_thoughts.contains(parent_id.as_str()) {
                    return Err(ValidationError::new(
                        "thoughts",
                        "unknown_parent",
                        "thought parent_id does not exist in snapshot",
                    ));
                }
            }
        }

        // 2. Lineage graph must be acyclic (3-color DFS).
        let mut children_by_id: std::collections::BTreeMap<&str, Vec<&str>> =
            std::collections::BTreeMap::new();
        for t in &self.thoughts {
            children_by_id.entry(t.thought_id.as_str()).or_default();
        }
        for t in &self.thoughts {
            for parent_id in &t.parent_ids {
                if let Some(children) = children_by_id.get_mut(parent_id.as_str()) {
                    children.push(t.thought_id.as_str());
                }
            }
        }
        for children in children_by_id.values_mut() {
            children.sort_unstable();
        }

        let mut visit_state: std::collections::HashMap<&str, u8> = std::collections::HashMap::new();
        fn dfs<'a>(
            node: &'a str,
            children_by_id: &std::collections::BTreeMap<&'a str, Vec<&'a str>>,
            visit_state: &mut std::collections::HashMap<&'a str, u8>,
        ) -> Result<(), ValidationError> {
            visit_state.insert(node, 1);
            if let Some(children) = children_by_id.get(node) {
                for &child in children {
                    match visit_state.get(child).copied().unwrap_or(0) {
                        1 => {
                            return Err(ValidationError::new(
                                "thoughts",
                                "cycle",
                                "cycle detected in thought lineage",
                            ));
                        }
                        0 => dfs(child, children_by_id, visit_state)?,
                        _ => {}
                    }
                }
            }
            visit_state.insert(node, 2);
            Ok(())
        }

        for &tid in children_by_id.keys() {
            if visit_state.get(tid).copied().unwrap_or(0) == 0 {
                dfs(tid, &children_by_id, &mut visit_state)?;
            }
        }

        // Unique event_ids
        let mut seen_events = std::collections::HashSet::new();
        for e in &self.history {
            if !seen_events.insert(e.event_id.as_str()) {
                return Err(ValidationError::new(
                    "history",
                    "duplicate",
                    "event_ids must be unique",
                ));
            }
            e.validate()?;
        }

        // Every event input/output must reference an existing thought_id
        for (i, e) in self.history.iter().enumerate() {
            for ref_id in e.input_ids.iter().chain(e.output_ids.iter()) {
                if !seen_thoughts.contains(ref_id.as_str()) {
                    return Err(ValidationError::new(
                        format!("history[{i}]"),
                        "unknown_reference",
                        "event references a thought_id not in the snapshot",
                    ));
                }
            }
        }
        Ok(())
    }

    /// Canonical JSON byte-form. Thoughts are sorted by `thought_id` first,
    /// matching Python's `__post_init__` normalisation.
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
    use crate::thought_state::{
        Assumption, EvidenceBuckets, ExecutorProfile, Graph, Hypothesis, Interpretation, Metrics,
        Status, VerificationPlan, VALID_STATES,
    };

    fn sample_thought(id: &str) -> ThoughtState {
        ThoughtState {
            thought_id: id.into(),
            parent_ids: vec![],
            created_at: "2026-01-01T00:00:00Z".into(),
            interpretation: Interpretation {
                summary: "s".into(),
                scope: "u".into(),
                excluded_scope: vec![],
            },
            hypothesis: Hypothesis {
                claim: "c".into(),
                predicted_observations: vec![],
                falsification_conditions: vec![],
            },
            assumptions: vec![Assumption {
                assumption_id: "A1".into(),
                statement: "s".into(),
                confidence: 0.5,
                source: "src".into(),
            }],
            evidence: EvidenceBuckets {
                supporting: vec![],
                opposing: vec![],
                unresolved: vec![],
            },
            metrics: Metrics {
                confidence: 0.5,
                novelty: 0.5,
                diversity: 0.5,
                expected_value: 0.5,
                information_need: 0.5,
                risk_if_wrong: 0.5,
                execution_cost: 0.5,
            },
            verification_plan: VerificationPlan {
                questions: vec![],
                required_experiments: vec![],
                acceptable_evidence: vec![],
                rejection_threshold: 0.5,
            },
            executor_profile: ExecutorProfile {
                skills: vec![],
                tool_requirements: vec![],
                preferred_model_class: "m".into(),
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

    fn create_event(id: &str, output: &str) -> TransitionEvent {
        TransitionEvent {
            event_id: id.into(),
            timestamp: "2026-01-01T00:00:00Z".into(),
            operation: "create".into(),
            actor: "tester".into(),
            input_ids: vec![],
            output_ids: vec![output.into()],
            reason: None,
            disposition: None,
        }
    }

    #[test]
    fn empty_snapshot_valid() {
        assert!(PopulationSnapshot::default().validate().is_ok());
    }

    #[test]
    fn snapshot_with_create_event_valid() {
        let snap = PopulationSnapshot {
            thoughts: vec![sample_thought("THOUGHT-001")],
            history: vec![create_event("EVT-1", "THOUGHT-001")],
        };
        assert!(snap.validate().is_ok());
    }

    #[test]
    fn unknown_reference_rejected() {
        let snap = PopulationSnapshot {
            thoughts: vec![],
            history: vec![create_event("EVT-1", "THOUGHT-999")],
        };
        assert!(snap.validate().is_err());
    }

    #[test]
    fn duplicate_thought_id_rejected() {
        let snap = PopulationSnapshot {
            thoughts: vec![sample_thought("THOUGHT-001"), sample_thought("THOUGHT-001")],
            history: vec![],
        };
        assert!(snap.validate().is_err());
    }

    #[test]
    fn prune_requires_reason_and_disposition() {
        let mut e = create_event("EVT-1", "THOUGHT-001");
        e.operation = "prune".into();
        e.input_ids = vec!["THOUGHT-001".into()];
        // missing reason/disposition
        assert!(e.validate().is_err());

        e.reason = Some("stale".into());
        assert!(e.validate().is_err()); // still missing disposition

        e.disposition = Some("dormant".into());
        assert!(e.validate().is_ok());
    }

    #[test]
    fn non_prune_rejects_reason() {
        let mut e = create_event("EVT-1", "THOUGHT-001");
        e.reason = Some("nope".into());
        assert!(e.validate().is_err());
    }
}
