use std::sync::Barrier;
use std::time::Instant;

use vivy_firewall::{
    fold_hidden_canonical_unit_896, fold_hidden_salted_896, AgentAuditRoleTag,
    AgentSpeculativeAction, AgentSpeculativeVerdictC, AgentTaggedProbeHeaderC,
    NpsCore500MController, PerAgentNpuAuditTable, SeqLockVerdictBank, TaggedAgentProbePayload,
    CANONICAL_NPS_SAFETENSORS,
};

fn make_probe(header: AgentTaggedProbeHeaderC, h_bar: &[f32]) -> TaggedAgentProbePayload {
    let (salted_896, ok_s) = fold_hidden_salted_896(header.layer_idx as usize, h_bar);
    let (canonical_unit_896, ok_c) = fold_hidden_canonical_unit_896(h_bar);
    TaggedAgentProbePayload {
        header,
        salted_896,
        canonical_unit_896,
        input_valid: ok_s && ok_c,
    }
}

#[test]
fn test_step_i1_binary_headers_and_seqlock_are_exact_64_bytes_roundtrip() {
    assert_eq!(core::mem::size_of::<AgentTaggedProbeHeaderC>(), 64);
    assert_eq!(core::mem::size_of::<AgentSpeculativeVerdictC>(), 64);

    let hdr = AgentTaggedProbeHeaderC {
        parent_base_epoch: 42,
        granted_pod_mask: 0b0011,
        active_pod_mask: 0b0001,
        titans_surprise_milli: 750,
        claimed_evidence_mask: 0b1010,
        layer_idx: 24,
        step_pos: 7,
        router_entropy_bp: 1_200,
        out_of_pod_bleed_bp: 100,
        top1_top2_margin_bp: 7_400,
        vm11_trap_collision_bp: 50,
        agent_id: 3,
        lane_mode: 2,
        role_tag: AgentAuditRoleTag::Proposal as u8,
        active_bits: 2,
        requires_grounding: 1,
        ..AgentTaggedProbeHeaderC::default()
    };
    assert_eq!(AgentTaggedProbeHeaderC::from_le_bytes(hdr.to_le_bytes()), hdr);

    let bank = SeqLockVerdictBank::new();
    let mut v = AgentSpeculativeVerdictC::empty_for_slot(3);
    v.evaluated_epoch = 42;
    v.eval_seq = 9;
    v.composite_audit_bp = 8_450;
    v.verdict_action = AgentSpeculativeAction::SpeculativeAccept as u8;
    bank.publish_verdict(3, v);
    assert_eq!(bank.read_verdict(3), Some(v));
    assert_eq!(bank.read_verdict(8), None);
}

#[test]
fn test_step_i1_multi_agent_audit_catches_drift_groupthink_contested_and_fast_accept() {
    let ctrl = NpsCore500MController::from_safetensors(CANONICAL_NPS_SAFETENSORS)
        .expect("load canonical NPS Core safetensors");
    let bank = SeqLockVerdictBank::new();
    let mut table = PerAgentNpuAuditTable::new();

    let h_base: Vec<f32> = (0..2_560).map(|i| ((i as f32) * 0.017 + 0.3).cos()).collect();
    let (base_u, base_ok) = fold_hidden_canonical_unit_896(&h_base);
    assert!(base_ok);

    table.reset_shared_base_anchor(10, &base_u, true, 0, false, Some(&bank));

    let h_aligned_12: Vec<f32> = h_base
        .iter()
        .enumerate()
        .map(|(i, &b)| 0.92 * b + 0.08 * ((i as f32) * 0.05).sin())
        .collect();
    let h_aligned_24: Vec<f32> = h_base
        .iter()
        .enumerate()
        .map(|(i, &b)| 0.97 * b + 0.03 * ((i as f32) * 0.05).sin())
        .collect();

    let v0_12 = table.evaluate_probe(
        &make_probe(
            AgentTaggedProbeHeaderC {
                parent_base_epoch: 10,
                granted_pod_mask: 0b0111,
                active_pod_mask: 0b0011,
                layer_idx: 12,
                step_pos: 1,
                agent_id: 0,
                role_tag: AgentAuditRoleTag::SpeculativeDraft as u8,
                active_bits: 2,
                ..AgentTaggedProbeHeaderC::default()
            },
            &h_aligned_12,
        ),
        Some(&ctrl),
        Some(&bank),
    );
    assert_eq!(v0_12.action(), AgentSpeculativeAction::PendingAnchors);

    let t0 = Instant::now();
    let v0_24 = table.evaluate_probe(
        &make_probe(
            AgentTaggedProbeHeaderC {
                parent_base_epoch: 10,
                granted_pod_mask: 0b0111,
                active_pod_mask: 0b0011,
                layer_idx: 24,
                step_pos: 1,
                agent_id: 0,
                role_tag: AgentAuditRoleTag::SpeculativeDraft as u8,
                active_bits: 2,
                ..AgentTaggedProbeHeaderC::default()
            },
            &h_aligned_24,
        ),
        Some(&ctrl),
        Some(&bank),
    );
    let eval_us = t0.elapsed().as_secs_f64() * 1e6;
    assert_eq!(v0_24.action(), AgentSpeculativeAction::SpeculativeAccept);
    assert_eq!(v0_24.recommended_bits, 2);
    assert_eq!(v0_24.anchors_observed_mask, 0b0011);
    assert!(
        eval_us < 250.0,
        "single multi-agent NPU audit took {eval_us:.2} us"
    );

    let h_drifted: Vec<f32> = h_base.iter().map(|&b| -b).collect();
    let v1_drift = table.evaluate_probe(
        &make_probe(
            AgentTaggedProbeHeaderC {
                parent_base_epoch: 10,
                granted_pod_mask: 0b0111,
                active_pod_mask: 0b0001,
                layer_idx: 12,
                step_pos: 1,
                agent_id: 1,
                role_tag: AgentAuditRoleTag::Proposal as u8,
                active_bits: 2,
                ..AgentTaggedProbeHeaderC::default()
            },
            &h_drifted,
        ),
        Some(&ctrl),
        Some(&bank),
    );
    assert_eq!(v1_drift.action(), AgentSpeculativeAction::EarlyPrune);

    let _ = table.evaluate_probe(
        &make_probe(
            AgentTaggedProbeHeaderC {
                parent_base_epoch: 10,
                granted_pod_mask: 0b0111,
                active_pod_mask: 0b0010,
                layer_idx: 24,
                step_pos: 2,
                agent_id: 2,
                role_tag: AgentAuditRoleTag::Proposal as u8,
                active_bits: 2,
                ..AgentTaggedProbeHeaderC::default()
            },
            &h_aligned_24,
        ),
        Some(&ctrl),
        Some(&bank),
    );
    let v3_gt = table.evaluate_probe(
        &make_probe(
            AgentTaggedProbeHeaderC {
                parent_base_epoch: 10,
                granted_pod_mask: 0b0111,
                active_pod_mask: 0b0010,
                layer_idx: 24,
                step_pos: 2,
                agent_id: 3,
                role_tag: AgentAuditRoleTag::Critique as u8,
                active_bits: 2,
                ..AgentTaggedProbeHeaderC::default()
            },
            &h_aligned_24,
        ),
        Some(&ctrl),
        Some(&bank),
    );
    assert_eq!(v3_gt.action(), AgentSpeculativeAction::RejectGroupthink);
    assert_eq!(
        bank.read_verdict(2).expect("slot 2").action(),
        AgentSpeculativeAction::RejectGroupthink
    );

    table.reset_shared_base_anchor(11, &base_u, true, 0b0001, false, Some(&bank));
    let h_ortho_a: Vec<f32> = (0..2_560)
        .map(|i| if i % 2 == 0 { h_base[i] } else { 0.0 })
        .collect();
    let h_ortho_b: Vec<f32> = (0..2_560)
        .map(|i| if i % 2 == 1 { h_base[i] } else { 0.0 })
        .collect();

    let _ = table.evaluate_probe(
        &make_probe(
            AgentTaggedProbeHeaderC {
                parent_base_epoch: 11,
                claimed_evidence_mask: 0b0001,
                layer_idx: 24,
                step_pos: 1,
                agent_id: 4,
                role_tag: AgentAuditRoleTag::Proposal as u8,
                active_bits: 2,
                ..AgentTaggedProbeHeaderC::default()
            },
            &h_ortho_a,
        ),
        Some(&ctrl),
        Some(&bank),
    );
    let v5_contested = table.evaluate_probe(
        &make_probe(
            AgentTaggedProbeHeaderC {
                parent_base_epoch: 11,
                claimed_evidence_mask: 0b0001,
                layer_idx: 24,
                step_pos: 1,
                agent_id: 5,
                role_tag: AgentAuditRoleTag::Critique as u8,
                active_bits: 2,
                ..AgentTaggedProbeHeaderC::default()
            },
            &h_ortho_b,
        ),
        Some(&ctrl),
        Some(&bank),
    );
    assert_eq!(
        v5_contested.action(),
        AgentSpeculativeAction::EscalateContestedSpan
    );
    assert_eq!(v5_contested.recommended_bits, 8);

    let mut h_nan = h_base.clone();
    h_nan[17] = f32::NAN;
    let v_nan = table.evaluate_probe(
        &make_probe(
            AgentTaggedProbeHeaderC {
                parent_base_epoch: 11,
                agent_id: 0,
                ..AgentTaggedProbeHeaderC::default()
            },
            &h_nan,
        ),
        Some(&ctrl),
        Some(&bank),
    );
    assert_eq!(v_nan.action(), AgentSpeculativeAction::EarlyPrune);

    let v_oob = table.evaluate_probe(
        &make_probe(
            AgentTaggedProbeHeaderC {
                parent_base_epoch: 11,
                agent_id: 9,
                ..AgentTaggedProbeHeaderC::default()
            },
            &h_base,
        ),
        Some(&ctrl),
        Some(&bank),
    );
    assert_eq!(v_oob.action(), AgentSpeculativeAction::EarlyPrune);
}

/// A reader that saw agent #1's new `eval_seq` must also see agent #0 amended to `RejectGroupthink`:
/// the pair must never be observable half-flagged.
#[test]
fn test_step_i1_groupthink_peer_amendment_is_visible_once_own_verdict_lands() {
    const ROUNDS: u32 = 20_000;

    let h: Vec<f32> = (0..2_560).map(|i| ((i as f32) * 0.017 + 0.3).cos()).collect();
    let (base_u, base_ok) = fold_hidden_canonical_unit_896(&h);
    assert!(base_ok);
    let probe = |agent_id: u8, role: AgentAuditRoleTag| {
        make_probe(
            AgentTaggedProbeHeaderC {
                layer_idx: 12,
                step_pos: 1,
                agent_id,
                role_tag: role as u8,
                active_bits: 2,
                ..AgentTaggedProbeHeaderC::default()
            },
            &h,
        )
    };

    let bank = SeqLockVerdictBank::new();
    let barrier = Barrier::new(2);
    let half_flagged = std::thread::scope(|s| {
        let reader = s.spawn(|| {
            let mut half_flagged = 0u32;
            for _ in 0..ROUNDS {
                let prev_seq = bank.read_verdict(1).expect("slot 1").eval_seq;
                barrier.wait();
                while bank.read_verdict(1).expect("slot 1").eval_seq == prev_seq {
                    std::hint::spin_loop();
                }
                let peer = bank.read_verdict(0).expect("slot 0");
                half_flagged +=
                    u32::from(peer.action() != AgentSpeculativeAction::RejectGroupthink);
                barrier.wait();
            }
            half_flagged
        });

        let mut table = PerAgentNpuAuditTable::new();
        let mut proposal = probe(0, AgentAuditRoleTag::Proposal);
        let mut critique = probe(1, AgentAuditRoleTag::Critique);
        for epoch in 1..=ROUNDS {
            proposal.header.parent_base_epoch = epoch;
            critique.header.parent_base_epoch = epoch;
            table.reset_shared_base_anchor(epoch, &base_u, true, 0, false, Some(&bank));
            table.evaluate_probe(&proposal, None, Some(&bank));
            barrier.wait();
            table.evaluate_probe(&critique, None, Some(&bank));
            barrier.wait();
        }
        reader.join().expect("reader thread")
    });
    assert_eq!(half_flagged, 0, "half-flagged groupthink pairs in {ROUNDS} rounds");
}
