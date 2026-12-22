//! `CompiledCouplingTensor` and its JSON-boundary types — from Vivy.v5
//! `src/vivy/engine/parallel_coupled_decision.py:103` and
//! `src/vivy/engine/n_stream_dialectical_core.py`.
//!
//! **Note:** `CompiledCouplingTensor` itself is mutable and has no
//! serialization in Vivy.v5. What crosses the JSON boundary is:
//! * `ActionExperienceRecord.to_dict()` — via `export_experience_state()`
//! * `CoupledDecisionResult.to_dict()`
//!
//! `base_unary_vectors` (f64 arrays) never appear in JSON.

use serde::{Deserialize, Serialize};

use crate::ValidationError;

/// Serde adapter that serializes `Vec<(String, String)>` as a JSON object `{k: v}`
/// (matching `Vivy.v5` `to_dict()` and `schemas/coupling_boundary.schema.json`),
/// and deserializes from either a JSON object `{k: v}` or a list of 2-tuples `[[k, v]]`.
mod vec_pair_map {
    use serde::de::{MapAccess, SeqAccess, Visitor};
    use serde::ser::SerializeMap;
    use serde::{Deserializer, Serializer};
    use std::fmt;

    pub fn serialize<S>(pairs: &[(String, String)], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = serializer.serialize_map(Some(pairs.len()))?;
        for (k, v) in pairs {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Vec<(String, String)>, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct PairMapVisitor;

        impl<'de> Visitor<'de> for PairMapVisitor {
            type Value = Vec<(String, String)>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a string-to-string map or array of [key, value] pairs")
            }

            fn visit_map<M>(self, mut access: M) -> Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut out = Vec::with_capacity(access.size_hint().unwrap_or(0));
                while let Some((k, v)) = access.next_entry::<String, String>()? {
                    out.push((k, v));
                }
                Ok(out)
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: SeqAccess<'de>,
            {
                let mut out = Vec::with_capacity(seq.size_hint().unwrap_or(0));
                while let Some(pair) = seq.next_element::<(String, String)>()? {
                    out.push(pair);
                }
                Ok(out)
            }
        }

        deserializer.deserialize_any(PairMapVisitor)
    }
}

// ---------------------------------------------------------------------------
// ActionExperienceRecord — serializable
// ---------------------------------------------------------------------------

/// Per-variable/state experience counter. Key at persistence boundary is
/// `"{var_name}::{state_name}"` (double colon).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ActionExperienceRecord {
    pub variable_name: String,
    pub state_name: String,
    pub selected_count: u64,
    pub unselected_count: u64,
    pub verified_pass_count: u64,
    pub context_fail_count: u64,
    /// Rounded to 6 decimals on serialization (Python's `round(x, 6)`).
    pub cumulative_score: f64,
}

impl ActionExperienceRecord {
    pub fn validate(&self) -> Result<(), ValidationError> {
        if self.variable_name.trim().is_empty() {
            return Err(ValidationError::new(
                "variable_name",
                "empty",
                "must be non-empty",
            ));
        }
        if self.state_name.trim().is_empty() {
            return Err(ValidationError::new(
                "state_name",
                "empty",
                "must be non-empty",
            ));
        }
        if !self.cumulative_score.is_finite() {
            return Err(ValidationError::new(
                "cumulative_score",
                "range",
                "must be finite",
            ));
        }
        Ok(())
    }

    pub fn to_dict(&self) -> serde_json::Value {
        serde_json::json!({
            "variable_name": self.variable_name,
            "state_name": self.state_name,
            "selected_count": self.selected_count,
            "unselected_count": self.unselected_count,
            "verified_pass_count": self.verified_pass_count,
            "context_fail_count": self.context_fail_count,
            "cumulative_score": crate::round_half_even_6dp(self.cumulative_score),
        })
    }

    pub fn to_canonical_json(&self) -> Result<String, serde_json::Error> {
        Ok(crate::to_canonical_json(&self.to_dict()))
    }
}

// ---------------------------------------------------------------------------
// CoupledDecisionResult — serializable
// ---------------------------------------------------------------------------

/// Valid `CoupledDecisionResult.status` values (StrEnum in Python).
pub const RESULT_STATUSES: [&str; 4] = [
    "SOLVED_PARALLEL",
    "ABSTAIN_NO_COMPILED_TENSOR",
    "UNSATISFIABLE_FALSIFIED_CONSTRAINTS",
    "SEARCH_EXHAUSTED_UNRESOLVED",
];

/// Result of the parallel coupled decision solver.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CoupledDecisionResult {
    pub status: String,
    pub domain: String,
    pub blueprint_id: String,
    pub blueprint_origin: String,
    #[serde(with = "vec_pair_map")]
    pub active_drivers: Vec<(String, String)>,
    #[serde(with = "vec_pair_map")]
    pub joint_assignment: Vec<(String, String)>,
    pub rendered_scene_summary: String,
    /// Rounded to 6 decimals.
    pub total_coupled_score: f64,
    /// Rounded to 6 decimals.
    pub raw_energy_score: f64,
    pub falsification_violations: u64,
    pub variables_resolved_simultaneously: u64,
    /// Rounded to 4 decimals.
    pub elapsed_ms: f64,
    pub llm_calls: u64,
    pub generated_tokens: u64,
}

impl CoupledDecisionResult {
    pub fn to_dict(&self) -> serde_json::Value {
        let mut drivers = serde_json::Map::new();
        for (k, v) in &self.active_drivers {
            drivers.insert(k.clone(), serde_json::Value::String(v.clone()));
        }
        let mut assignment = serde_json::Map::new();
        for (k, v) in &self.joint_assignment {
            assignment.insert(k.clone(), serde_json::Value::String(v.clone()));
        }
        serde_json::json!({
            "status": self.status,
            "domain": self.domain,
            "blueprint_id": self.blueprint_id,
            "blueprint_origin": self.blueprint_origin,
            "active_drivers": drivers,
            "joint_assignment": assignment,
            "rendered_scene_summary": self.rendered_scene_summary,
            "total_coupled_score": crate::round_half_even_6dp(self.total_coupled_score),
            "raw_energy_score": crate::round_half_even_6dp(self.raw_energy_score),
            "falsification_violations": self.falsification_violations,
            "variables_resolved_simultaneously": self.variables_resolved_simultaneously,
            "elapsed_ms": crate::round_half_even_4dp(self.elapsed_ms),
            "llm_calls": self.llm_calls,
            "generated_tokens": self.generated_tokens,
        })
    }

    pub fn to_canonical_json(&self) -> Result<String, serde_json::Error> {
        Ok(crate::to_canonical_json(&self.to_dict()))
    }

    pub fn validate(&self) -> Result<(), ValidationError> {
        if !RESULT_STATUSES.contains(&self.status.as_str()) {
            return Err(ValidationError::new(
                "status",
                "enum",
                "must be one of RESULT_STATUSES",
            ));
        }
        for (name, val) in [
            ("domain", &self.domain),
            ("blueprint_id", &self.blueprint_id),
            ("blueprint_origin", &self.blueprint_origin),
        ] {
            if val.trim().is_empty() {
                return Err(ValidationError::new(name, "empty", "must be non-empty"));
            }
        }
        for (name, val) in [
            ("total_coupled_score", self.total_coupled_score),
            ("raw_energy_score", self.raw_energy_score),
            ("elapsed_ms", self.elapsed_ms),
        ] {
            if !val.is_finite() {
                return Err(ValidationError::new(name, "range", "must be finite"));
            }
        }
        if self.elapsed_ms < 0.0 {
            return Err(ValidationError::new(
                "elapsed_ms",
                "range",
                "must be non-negative",
            ));
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// In-memory tensor (never serialized as-is)
// ---------------------------------------------------------------------------

/// One coupling law: the interaction between two variable-state pairs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CouplingLawSpec {
    pub law_id: String,
    pub var_u: String,
    pub state_u: String,
    pub var_v: String,
    pub state_v: String,
    pub coupling_delta: f64,
    #[serde(with = "vec_pair_map")]
    pub driver_condition: Vec<(String, String)>,
    pub is_falsification: bool,
    pub rationale: String,
    pub source_stream: String,
}

/// A driver shift rule: when a driver key/value is active, shift a variable's
/// unary potential toward a target state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DriverShiftRule {
    pub rule_id: String,
    pub driver_key: String,
    pub driver_value: String,
    pub variable_name: String,
    pub target_state: String,
    pub unary_delta: f64,
    pub is_falsification: bool,
    pub rationale: String,
}

/// In-memory compiled coupling tensor. Rust-friendly: int-indexed where
/// Python uses tuple-keyed dicts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompiledCouplingTensor {
    pub tensor_id: String,
    pub domain: String,
    pub blueprint_id: String,
    pub origin: String,
    pub variable_names: Vec<String>,
    /// Parallel to `variable_names`: `states_by_var[i]` lists states of variable `i`.
    pub states_by_var: Vec<Vec<String>>,
    /// Base unary potential vectors: `base_unary_vectors[i][s]` for variable `i`, state `s`.
    pub base_unary_vectors: Vec<Vec<f64>>,
    pub driver_shift_rules: Vec<DriverShiftRule>,
    pub coupling_laws: Vec<CouplingLawSpec>,
    pub created_at: f64,
}

impl CompiledCouplingTensor {
    pub fn num_variables(&self) -> usize {
        self.variable_names.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn action_record_rounds_score() {
        let rec = ActionExperienceRecord {
            variable_name: "v".into(),
            state_name: "s".into(),
            selected_count: 1,
            unselected_count: 2,
            verified_pass_count: 3,
            context_fail_count: 4,
            cumulative_score: 1.0000015, // rounds to 1.000001
        };
        let d = rec.to_dict();
        assert_eq!(d["cumulative_score"], serde_json::json!(1.000001));
    }

    #[test]
    fn result_status_validated() {
        let mut r = CoupledDecisionResult {
            status: "BOGUS".into(),
            domain: "d".into(),
            blueprint_id: "b".into(),
            blueprint_origin: "o".into(),
            active_drivers: vec![],
            joint_assignment: vec![],
            rendered_scene_summary: "s".into(),
            total_coupled_score: 1.0,
            raw_energy_score: 2.0,
            falsification_violations: 0,
            variables_resolved_simultaneously: 1,
            elapsed_ms: 1.23456,
            llm_calls: 0,
            generated_tokens: 0,
        };
        assert!(r.validate().is_err());
        r.status = "SOLVED_PARALLEL".into();
        assert!(r.validate().is_ok());
    }

    #[test]
    fn result_serializes_with_sorted_keys() {
        let r = CoupledDecisionResult {
            status: "SOLVED_PARALLEL".into(),
            domain: "d".into(),
            blueprint_id: "b".into(),
            blueprint_origin: "o".into(),
            active_drivers: vec![("k".into(), "v".into())],
            joint_assignment: vec![("x".into(), "y".into())],
            rendered_scene_summary: "s".into(),
            total_coupled_score: 0.5,
            raw_energy_score: 0.25,
            falsification_violations: 0,
            variables_resolved_simultaneously: 1,
            elapsed_ms: 10.0,
            llm_calls: 1,
            generated_tokens: 42,
        };
        let d = r.to_dict();
        assert_eq!(d["status"], "SOLVED_PARALLEL");
        assert_eq!(d["joint_assignment"]["x"], "y");
        assert_eq!(d["total_coupled_score"], 0.5);
    }

    #[test]
    fn tensor_num_variables() {
        let t = CompiledCouplingTensor {
            tensor_id: "t1".into(),
            domain: "d".into(),
            blueprint_id: "b".into(),
            origin: "COMPILED_DOMAIN_BOOTSTRAP".into(),
            variable_names: vec!["a".into(), "b".into()],
            states_by_var: vec![vec!["s1".into()], vec!["s2".into()]],
            base_unary_vectors: vec![vec![0.0], vec![0.0]],
            driver_shift_rules: vec![],
            coupling_laws: vec![],
            created_at: 0.0,
        };
        assert_eq!(t.num_variables(), 2);
    }
}
