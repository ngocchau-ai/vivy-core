//! Multi-Agent Speculative Audit Table & 5-Axis Epistemic Scoring Engine (`Spec 09` — Step `I1`).
//!
//! Owned exclusively by the `"vivy-npu-governor"` NPU coprocessor thread (`~88 KiB` SRAM/L1 footprint,
//! `0` weight duplication on UMA), fusing:
//! 1. `NPS Core` 5-criteria neural score (`vivy_nps_core_500m_phase2.safetensors`),
//! 2. `SHARED_BASE` anchor goal fidelity,
//! 3. Intra-agent `[12 -> 24 -> 36]` depth trajectory convergence & `VM-11` trap avoidance,
//! 4. Specialist Pod permission purity & router entropy/margin telemetry,
//! 5. Cross-agent independence (`Anti-Groupthink`) & mechanical `ExecutionReceipt` bitmask grounding.

pub use crate::npu_audit_wire::{
    fold_hidden_canonical_unit_896, fold_hidden_salted_896, AgentAuditRoleTag,
    AgentSpeculativeAction, AgentSpeculativeVerdictC, AgentTaggedProbeHeaderC, SeqLockSlot64,
    SeqLockVerdictBank, MAX_AUDITED_AGENTS,
};
use crate::{dot_f32_unrolled8, NpsCore500MController, D_MODEL_NPS_896};

/// Complete tagged probe message routed over the bounded NPU channel.
pub struct TaggedAgentProbePayload {
    pub header: AgentTaggedProbeHeaderC,
    pub salted_896: Box<[f32; D_MODEL_NPS_896]>,
    pub canonical_unit_896: Box<[f32; D_MODEL_NPS_896]>,
    pub input_valid: bool,
}

/// Commands processed asynchronously by the `"vivy-npu-governor"` NPU audit thread.
pub enum NpuAuditCommand {
    ResetSharedBaseAnchor {
        base_epoch: u32,
        base_unit_896: Box<[f32; D_MODEL_NPS_896]>,
        base_valid: bool,
        verified_receipt_mask: u64,
        vytrading_passthrough: bool,
    },
    UpdateVerifiedReceipts {
        base_epoch: u32,
        verified_receipt_mask: u64,
    },
    EvaluateTaggedProbe(TaggedAgentProbePayload),
}

struct AgentTrajectorySlot {
    active: bool,
    evaluated_epoch: u32,
    eval_seq: u32,
    role_tag: AgentAuditRoleTag,
    last_layer_idx: u16,
    last_step_pos: u16,
    anchors_mask: u8,
    has_prev_anchor_in_step: bool,
    prev_goal_bp: u16,
    prev_unit_896: [f32; D_MODEL_NPS_896],
    latest_unit_896: [f32; D_MODEL_NPS_896],
    latest_verdict: AgentSpeculativeVerdictC,
}

impl AgentTrajectorySlot {
    fn new(agent_id: u8) -> Self {
        Self {
            active: false,
            evaluated_epoch: 0,
            eval_seq: 0,
            role_tag: AgentAuditRoleTag::SinglePrimary,
            last_layer_idx: 0,
            last_step_pos: 0,
            anchors_mask: 0,
            has_prev_anchor_in_step: false,
            prev_goal_bp: 5_000,
            prev_unit_896: [0.0_f32; D_MODEL_NPS_896],
            latest_unit_896: [0.0_f32; D_MODEL_NPS_896],
            latest_verdict: AgentSpeculativeVerdictC::empty_for_slot(agent_id),
        }
    }

    fn reset_for_epoch(&mut self, agent_id: u8, epoch: u32, vytrading: bool) {
        self.active = false;
        self.evaluated_epoch = epoch;
        self.role_tag = AgentAuditRoleTag::SinglePrimary;
        self.last_layer_idx = 0;
        self.last_step_pos = 0;
        self.anchors_mask = 0;
        self.has_prev_anchor_in_step = false;
        self.prev_goal_bp = 5_000;
        self.prev_unit_896.fill(0.0);
        self.latest_unit_896.fill(0.0);
        let mut v = AgentSpeculativeVerdictC::empty_for_slot(agent_id);
        v.evaluated_epoch = epoch;
        v.eval_seq = self.eval_seq;
        v.vytrading_passthrough = u8::from(vytrading);
        self.latest_verdict = v;
    }
}

/// Stateful `8`-agent epistemic audit table owned by the NPU coprocessor worker (`~88 KiB`).
pub struct PerAgentNpuAuditTable {
    base_active: bool,
    base_epoch: u32,
    base_unit_896: [f32; D_MODEL_NPS_896],
    verified_receipt_mask: u64,
    vytrading_passthrough: bool,
    slots: [AgentTrajectorySlot; MAX_AUDITED_AGENTS],
}

impl Default for PerAgentNpuAuditTable {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
fn anchor_layer_bit(layer_idx: u16) -> u8 {
    if layer_idx <= 12 {
        0b0001
    } else if layer_idx <= 24 {
        0b0010
    } else if layer_idx <= 36 {
        0b0100
    } else {
        0b1000
    }
}

impl PerAgentNpuAuditTable {
    #[must_use]
    pub fn new() -> Self {
        Self {
            base_active: false,
            base_epoch: 0,
            base_unit_896: [0.0_f32; D_MODEL_NPS_896],
            verified_receipt_mask: 0,
            vytrading_passthrough: false,
            slots: core::array::from_fn(|idx| AgentTrajectorySlot::new(idx as u8)),
        }
    }

    /// Pin a new read-only `SHARED_BASE` anchor (`1` prefill snapshot) and clear prior epoch agent states.
    pub fn reset_shared_base_anchor(
        &mut self,
        base_epoch: u32,
        base_unit_896: &[f32; D_MODEL_NPS_896],
        base_valid: bool,
        verified_receipt_mask: u64,
        vytrading_passthrough: bool,
        verdict_bank: Option<&SeqLockVerdictBank>,
    ) {
        self.base_epoch = base_epoch;
        self.verified_receipt_mask = verified_receipt_mask;
        self.vytrading_passthrough = vytrading_passthrough;
        if base_valid {
            self.base_unit_896.copy_from_slice(base_unit_896);
            self.base_active = true;
        } else {
            self.base_unit_896.fill(0.0);
            self.base_active = false;
        }

        for (idx, slot) in self.slots.iter_mut().enumerate() {
            slot.reset_for_epoch(idx as u8, base_epoch, vytrading_passthrough);
            if let Some(bank) = verdict_bank {
                bank.publish_verdict(idx as u8, slot.latest_verdict);
            }
        }
    }

    /// Append or update verified mechanical sandbox receipts (`ExecutionReceipt` bitmask) for `base_epoch`.
    pub fn update_verified_receipts(&mut self, base_epoch: u32, verified_receipt_mask: u64) {
        if !self.base_active || self.base_epoch == base_epoch {
            self.verified_receipt_mask |= verified_receipt_mask;
        }
    }

    /// Score a single tagged `Agent` probe across all 5 epistemic & physical axes, updating the
    /// lock-free [`SeqLockVerdictBank`] if provided, and returning the resulting `64-Byte` verdict.
    pub fn evaluate_probe(
        &mut self,
        probe: &TaggedAgentProbePayload,
        nps_ctrl: Option<&NpsCore500MController>,
        verdict_bank: Option<&SeqLockVerdictBank>,
    ) -> AgentSpeculativeVerdictC {
        let hdr = probe.header;
        let slot_idx = hdr.agent_id as usize;

        if slot_idx >= MAX_AUDITED_AGENTS || hdr.schema_magic != AgentTaggedProbeHeaderC::MAGIC {
            return AgentSpeculativeVerdictC {
                schema_magic: AgentSpeculativeVerdictC::MAGIC,
                ungrounded_claim_mask: hdr.claimed_evidence_mask,
                evaluated_epoch: self.base_epoch,
                eval_seq: 0,
                composite_audit_bp: 0,
                nps_neural_bp: 0,
                goal_fidelity_bp: 0,
                trajectory_convergence_bp: 0,
                pod_purity_bp: 0,
                cross_agent_independence_bp: 0,
                max_peer_cosine_bp: 0,
                contested_gap_bp: 0,
                last_layer_idx: hdr.layer_idx,
                last_step_pos: hdr.step_pos,
                agent_id: hdr.agent_id,
                role_tag: hdr.role_tag,
                verdict_action: AgentSpeculativeAction::EarlyPrune as u8,
                recommended_bits: 8,
                peer_agent_id: AgentSpeculativeVerdictC::NO_PEER,
                anchors_observed_mask: 0,
                vytrading_passthrough: u8::from(self.vytrading_passthrough),
                reserved: [0u8; 13],
            };
        }

        let role = AgentAuditRoleTag::from_u8(hdr.role_tag);
        let next_seq = self.slots[slot_idx].eval_seq.wrapping_add(1);

        let epoch_mismatch = self.base_active && hdr.parent_base_epoch != self.base_epoch;
        if !probe.input_valid || epoch_mismatch {
            let fail_verdict = AgentSpeculativeVerdictC {
                schema_magic: AgentSpeculativeVerdictC::MAGIC,
                ungrounded_claim_mask: hdr.claimed_evidence_mask & !self.verified_receipt_mask,
                evaluated_epoch: self.base_epoch,
                eval_seq: next_seq,
                composite_audit_bp: 0,
                nps_neural_bp: 0,
                goal_fidelity_bp: 0,
                trajectory_convergence_bp: 0,
                pod_purity_bp: 0,
                cross_agent_independence_bp: 0,
                max_peer_cosine_bp: 0,
                contested_gap_bp: 0,
                last_layer_idx: hdr.layer_idx,
                last_step_pos: hdr.step_pos,
                agent_id: hdr.agent_id,
                role_tag: hdr.role_tag,
                verdict_action: if self.vytrading_passthrough {
                    AgentSpeculativeAction::PendingAnchors as u8
                } else {
                    AgentSpeculativeAction::EarlyPrune as u8
                },
                recommended_bits: 8,
                peer_agent_id: AgentSpeculativeVerdictC::NO_PEER,
                anchors_observed_mask: self.slots[slot_idx].anchors_mask,
                vytrading_passthrough: u8::from(self.vytrading_passthrough),
                reserved: [0u8; 13],
            };
            self.slots[slot_idx].eval_seq = next_seq;
            self.slots[slot_idx].latest_verdict = fail_verdict;
            if let Some(bank) = verdict_bank {
                bank.publish_verdict(hdr.agent_id, fail_verdict);
            }
            return fail_verdict;
        }

        let nps_neural_bp: u16 = if let Some(ctrl) = nps_ctrl {
            ctrl.evaluate_folded_hidden_896(&probe.salted_896)
        } else {
            8_200
        };

        let goal_fidelity_bp: u16 = if self.base_active {
            let cos_goal = dot_f32_unrolled8(&probe.canonical_unit_896[..], &self.base_unit_896)
                .clamp(-1.0_f32, 1.0_f32);
            (((cos_goal + 1.0_f32) * 5_000.0_f32).round() as i32).clamp(0, 10_000) as u16
        } else {
            8_000
        };

        let is_new_step = !self.slots[slot_idx].active
            || hdr.step_pos != self.slots[slot_idx].last_step_pos
            || hdr.layer_idx <= self.slots[slot_idx].last_layer_idx;
        let trap_pen = hdr.vm11_trap_collision_bp.min(10_000) as i32;

        let trajectory_convergence_bp: u16 =
            if is_new_step || !self.slots[slot_idx].has_prev_anchor_in_step {
                (8_200_i32 - trap_pen).clamp(0, 10_000) as u16
            } else {
                let cos_step = dot_f32_unrolled8(
                    &probe.canonical_unit_896[..],
                    &self.slots[slot_idx].prev_unit_896,
                )
                .clamp(-1.0_f32, 1.0_f32);
                let step_align_bp = ((cos_step + 1.0_f32) * 5_000.0_f32).round() as i32;
                let delta_goal = (goal_fidelity_bp as i32) - (self.slots[slot_idx].prev_goal_bp as i32);
                (step_align_bp + (delta_goal / 2) - trap_pen).clamp(0, 10_000) as u16
            };

        let illegal_pod =
            hdr.granted_pod_mask != 0 && (hdr.active_pod_mask & !hdr.granted_pod_mask) != 0;
        let illegal_pen: i32 = if illegal_pod { 4_000 } else { 0 };
        let bleed_pen = hdr.out_of_pod_bleed_bp.min(10_000) as i32;
        let router_noise_pen =
            ((hdr.router_entropy_bp as i32) - (hdr.top1_top2_margin_bp as i32)).max(0) / 3;
        let surprise_pen =
            ((hdr.titans_surprise_milli.saturating_sub(2_500)) / 5).min(1_500) as i32;
        let pod_purity_bp: u16 =
            (10_000_i32 - bleed_pen - illegal_pen - router_noise_pen - surprise_pen)
                .clamp(0, 10_000) as u16;

        let ungrounded_claim_mask = hdr.claimed_evidence_mask & !self.verified_receipt_mask;
        let missing_required_grounding = ungrounded_claim_mask != 0
            || (hdr.requires_grounding != 0 && self.verified_receipt_mask == 0);

        let mut max_peer_cosine_bp: u16 = 0;
        let mut peer_agent_id: u8 = AgentSpeculativeVerdictC::NO_PEER;
        let mut best_peer_comp_bp: u16 = 0;
        let mut groupthink_peer_slot: Option<usize> = None;

        for (j, peer) in self.slots.iter().enumerate() {
            if j == slot_idx || !peer.active || peer.evaluated_epoch != hdr.parent_base_epoch {
                continue;
            }
            if peer.latest_verdict.action() == AgentSpeculativeAction::EarlyPrune {
                continue;
            }
            let cos_kj = dot_f32_unrolled8(&probe.canonical_unit_896[..], &peer.latest_unit_896)
                .clamp(-1.0_f32, 1.0_f32);
            let cos_pos_bp =
                ((cos_kj.max(0.0_f32) * 10_000.0_f32).round() as i32).clamp(0, 10_000) as u16;

            if cos_pos_bp >= max_peer_cosine_bp {
                max_peer_cosine_bp = cos_pos_bp;
                peer_agent_id = j as u8;
            }
            if peer.latest_verdict.composite_audit_bp > best_peer_comp_bp {
                best_peer_comp_bp = peer.latest_verdict.composite_audit_bp;
                if peer_agent_id == AgentSpeculativeVerdictC::NO_PEER {
                    peer_agent_id = j as u8;
                }
            }

            if role.requires_independent_perspective_from(peer.role_tag)
                && cos_pos_bp >= 9_500
                && (self.verified_receipt_mask == 0 || missing_required_grounding)
            {
                groupthink_peer_slot = Some(j);
            }
        }

        let cross_agent_independence_bp: u16 = if groupthink_peer_slot.is_some() {
            1_000
        } else if missing_required_grounding {
            1_500
        } else if peer_agent_id != AgentSpeculativeVerdictC::NO_PEER && max_peer_cosine_bp > 8_800 {
            10_000_u16.saturating_sub((max_peer_cosine_bp - 8_800) * 3)
        } else {
            9_200
        };

        let weighted_sum: u64 = 30 * u64::from(nps_neural_bp)
            + 22 * u64::from(goal_fidelity_bp)
            + 20 * u64::from(trajectory_convergence_bp)
            + 18 * u64::from(pod_purity_bp)
            + 10 * u64::from(cross_agent_independence_bp);
        let composite_audit_bp = ((weighted_sum + 50) / 100).min(10_000) as u16;

        let contested_gap_bp: u16 = if best_peer_comp_bp > 0 {
            composite_audit_bp.abs_diff(best_peer_comp_bp)
        } else {
            10_000
        };

        let new_anchors_mask = if is_new_step {
            anchor_layer_bit(hdr.layer_idx)
        } else {
            self.slots[slot_idx].anchors_mask | anchor_layer_bit(hdr.layer_idx)
        };

        let (action, recommended_bits) = if self.vytrading_passthrough {
            let act = if hdr.layer_idx >= 24 {
                AgentSpeculativeAction::SpeculativeAccept
            } else {
                AgentSpeculativeAction::PendingAnchors
            };
            (act, hdr.active_bits.max(2))
        } else if groupthink_peer_slot.is_some() {
            (AgentSpeculativeAction::RejectGroupthink, 8u8)
        } else if missing_required_grounding
            || hdr.vm11_trap_collision_bp >= 8_500
            || hdr.out_of_pod_bleed_bp >= 6_500
            || illegal_pod
            || (self.base_active && goal_fidelity_bp < 3_200)
            || (hdr.layer_idx >= 24
                && (composite_audit_bp < 4_200 || trajectory_convergence_bp < 2_800))
        {
            (AgentSpeculativeAction::EarlyPrune, 8u8)
        } else if hdr.layer_idx >= 24 {
            let legitimate_peer_disagreement = best_peer_comp_bp >= 6_500
                && max_peer_cosine_bp <= 6_200
                && contested_gap_bp <= 1_500;
            if legitimate_peer_disagreement || composite_audit_bp < 6_800 {
                (AgentSpeculativeAction::EscalateContestedSpan, 8u8)
            } else {
                (AgentSpeculativeAction::SpeculativeAccept, hdr.active_bits.max(2))
            }
        } else {
            (AgentSpeculativeAction::PendingAnchors, hdr.active_bits.max(2))
        };

        let verdict = AgentSpeculativeVerdictC {
            schema_magic: AgentSpeculativeVerdictC::MAGIC,
            ungrounded_claim_mask,
            evaluated_epoch: hdr.parent_base_epoch,
            eval_seq: next_seq,
            composite_audit_bp,
            nps_neural_bp,
            goal_fidelity_bp,
            trajectory_convergence_bp,
            pod_purity_bp,
            cross_agent_independence_bp,
            max_peer_cosine_bp,
            contested_gap_bp,
            last_layer_idx: hdr.layer_idx,
            last_step_pos: hdr.step_pos,
            agent_id: hdr.agent_id,
            role_tag: hdr.role_tag,
            verdict_action: action as u8,
            recommended_bits,
            peer_agent_id,
            anchors_observed_mask: new_anchors_mask,
            vytrading_passthrough: u8::from(self.vytrading_passthrough),
            reserved: [0u8; 13],
        };

        {
            let slot = &mut self.slots[slot_idx];
            slot.active = true;
            slot.evaluated_epoch = hdr.parent_base_epoch;
            slot.eval_seq = next_seq;
            slot.role_tag = role;
            slot.last_layer_idx = hdr.layer_idx;
            slot.last_step_pos = hdr.step_pos;
            slot.anchors_mask = new_anchors_mask;
            slot.has_prev_anchor_in_step = true;
            slot.prev_goal_bp = goal_fidelity_bp;
            slot.prev_unit_896.copy_from_slice(&probe.canonical_unit_896[..]);
            slot.latest_unit_896.copy_from_slice(&probe.canonical_unit_896[..]);
            slot.latest_verdict = verdict;
        }

        // Amend the echoed peer BEFORE publishing this agent's own verdict: readers wait for this
        // agent's `eval_seq` to advance and then read every slot, so its publish is the commit point.
        if let Some(peer_idx) = groupthink_peer_slot {
            let mut pv = self.slots[peer_idx].latest_verdict;
            pv.verdict_action = AgentSpeculativeAction::RejectGroupthink as u8;
            pv.recommended_bits = 8;
            pv.peer_agent_id = hdr.agent_id;
            pv.max_peer_cosine_bp = max_peer_cosine_bp;
            pv.cross_agent_independence_bp = 1_000;
            self.slots[peer_idx].latest_verdict = pv;
            if let Some(bank) = verdict_bank {
                bank.publish_verdict(peer_idx as u8, pv);
            }
        }

        if let Some(bank) = verdict_bank {
            bank.publish_verdict(hdr.agent_id, verdict);
        }

        verdict
    }
}
