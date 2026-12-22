//! Golden corpus replay — byte-parity against Vivy.v5.
//!
//! Reads `tools/golden/*.jsonl` and asserts that Rust's `validate()` +
//! `to_canonical_json` produce the same bytes as Vivy.v5's serialisation.

use std::path::PathBuf;

use vivy_contracts::assimilation_plan::AssimilationPlan;
use vivy_contracts::evidence_packet::EvidencePacket;
use vivy_contracts::population_snapshot::PopulationSnapshot;
use vivy_contracts::thought_state::ThoughtState;
use vivy_contracts::to_canonical_json;

fn golden_dir() -> PathBuf {
    // tests/ runs from crates/vivy-contracts/, so go up to workspace root.
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join("eval")
        .join("golden")
}

fn read_records(contract: &str) -> Vec<serde_json::Value> {
    let path = golden_dir().join(format!("{contract}.jsonl"));
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
    text.lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).expect("invalid JSONL line"))
        .collect()
}

fn replay_contract<T>(
    contract: &str,
    parse: impl Fn(&serde_json::Value) -> Option<T>,
    to_canonical: impl Fn(&T) -> String,
) {
    let records = read_records(contract);
    let mut valid = 0u32;
    let mut invalid = 0u32;
    let mut skipped = 0u32;
    let mut false_rejects = 0u32;
    let mut mismatches = 0u32;
    let mut false_accepts = 0u32;

    for rec in &records {
        let kind = rec["kind"].as_str().unwrap_or("");
        let input = &rec["input"];

        match kind {
            "valid" => {
                let obj = match parse(input) {
                    Some(o) => o,
                    None => {
                        false_rejects += 1;
                        if false_rejects <= 5 {
                            eprintln!("[{contract}] FALSE REJECT\n  input={input}");
                        }
                        continue;
                    }
                };
                let got = to_canonical(&obj);
                let expected = rec["expected_json"].as_str().unwrap_or("");
                valid += 1;
                if got != expected {
                    mismatches += 1;
                    if mismatches <= 5 {
                        eprintln!("[{contract}] MISMATCH\n  expected={expected}\n  got     ={got}");
                    }
                }
            }
            "invalid" => {
                invalid += 1;
                if parse(input).is_some() {
                    false_accepts += 1;
                    if false_accepts <= 5 {
                        eprintln!("[{contract}] FALSE ACCEPT\n  input={input}");
                    }
                }
            }
            _ => skipped += 1,
        }
    }

    println!(
        "{contract}: {valid} valid, {false_rejects} false rejects, {mismatches} mismatches; \
         {invalid} invalid, {false_accepts} false accepts; {skipped} skipped"
    );
    assert!(valid >= 200, "{contract}: only {valid} valid records replayed");
    assert!(invalid >= 50, "{contract}: only {invalid} invalid records replayed");
    assert_eq!(false_rejects, 0, "{contract}: {false_rejects} valid cases rejected");
    assert_eq!(mismatches, 0, "{contract}: {mismatches} byte mismatches");
    assert_eq!(false_accepts, 0, "{contract}: {false_accepts} invalid cases accepted");
}

/// Parse + validate an EvidencePacket. Returns None on any rejection.
fn parse_evidence_packet(v: &serde_json::Value) -> Option<EvidencePacket> {
    let obj: EvidencePacket = serde_json::from_value(v.clone()).ok()?;
    obj.validate().ok()?;
    Some(obj)
}

fn parse_thought_state(v: &serde_json::Value) -> Option<ThoughtState> {
    let obj: ThoughtState = serde_json::from_value(v.clone()).ok()?;
    obj.validate().ok()?;
    Some(obj)
}

fn parse_population_snapshot(v: &serde_json::Value) -> Option<PopulationSnapshot> {
    let obj: PopulationSnapshot = serde_json::from_value(v.clone()).ok()?;
    obj.validate().ok()?;
    Some(obj)
}

fn parse_assimilation_plan(v: &serde_json::Value) -> Option<AssimilationPlan> {
    let obj: AssimilationPlan = serde_json::from_value(v.clone()).ok()?;
    obj.validate().ok()?;
    Some(obj)
}

#[test]
fn golden_evidence_packet() {
    replay_contract(
        "evidence_packet",
        parse_evidence_packet,
        |o| o.to_canonical_json().unwrap(),
    );
}

#[test]
fn golden_thought_state() {
    replay_contract(
        "thought_state",
        parse_thought_state,
        |o| o.to_canonical_json().unwrap(),
    );
}

#[test]
fn golden_population_snapshot() {
    replay_contract(
        "population_snapshot",
        parse_population_snapshot,
        |o| o.to_canonical_json().unwrap(),
    );
}

#[test]
fn golden_assimilation_plan() {
    replay_contract(
        "assimilation_plan",
        parse_assimilation_plan,
        |o| o.to_canonical_json().unwrap(),
    );
}

/// Byte-form smoke: `to_canonical_json` must sort keys and use compact separators.
#[test]
fn canonical_json_matches_python_style() {
    let v: serde_json::Value = serde_json::from_str(
        r#"{"b": 1, "a": {"z": true, "y": [3, 2, 1]}, "c": "hello"}"#,
    )
    .unwrap();
    assert_eq!(
        to_canonical_json(&v),
        r#"{"a":{"y":[3,2,1],"z":true},"b":1,"c":"hello"}"#
    );
}

/// EvidencePacket round-trip through serde preserves field order independence.
#[test]
fn evidence_packet_field_order_independent() {
    let json_a = r#"{"evidence_id":"EV-1","task_id":"TASK-1","executor_id":"e","claim":"c","result":"r","method":"m","artifacts":[],"confidence":0.5,"limitations":[],"failure_modes":[],"reproducibility":{"command":"c","environment":"e","seed":null},"affected_hypotheses":["THOUGHT-1"],"provenance":["p"],"content_hash":"h"}"#;
    let json_b = r#"{"content_hash":"h","provenance":["p"],"affected_hypotheses":["THOUGHT-1"],"reproducibility":{"seed":null,"environment":"e","command":"c"},"failure_modes":[],"limitations":[],"confidence":0.5,"artifacts":[],"method":"m","result":"r","claim":"c","executor_id":"e","task_id":"TASK-1","evidence_id":"EV-1"}"#;

    let a: EvidencePacket = serde_json::from_str(json_a).unwrap();
    let b: EvidencePacket = serde_json::from_str(json_b).unwrap();
    assert_eq!(a, b);
    assert_eq!(
        a.to_canonical_json().unwrap(),
        b.to_canonical_json().unwrap()
    );
}

#[test]
fn coupling_to_dict_roundtrips_via_serde() {
    use vivy_contracts::coupling::CoupledDecisionResult;
    let r = CoupledDecisionResult {
        status: "SOLVED_PARALLEL".into(),
        domain: "dom".into(),
        blueprint_id: "bp-1".into(),
        blueprint_origin: "COMPILED_DOMAIN_BOOTSTRAP".into(),
        active_drivers: vec![("drv".into(), "on".into())],
        joint_assignment: vec![("v1".into(), "s1".into())],
        rendered_scene_summary: "v1=s1".into(),
        total_coupled_score: 1.0000015,
        raw_energy_score: 0.5,
        falsification_violations: 0,
        variables_resolved_simultaneously: 1,
        elapsed_ms: 0.00015,
        llm_calls: 0,
        generated_tokens: 0,
    };
    let dict = r.to_dict();
    let decoded: CoupledDecisionResult = serde_json::from_value(dict).unwrap();
    assert_eq!(decoded.active_drivers, vec![("drv".into(), "on".into())]);
    assert_eq!(decoded.joint_assignment, vec![("v1".into(), "s1".into())]);
    assert_eq!(decoded.elapsed_ms, 0.0001);
    assert!(decoded.validate().is_ok());
}
