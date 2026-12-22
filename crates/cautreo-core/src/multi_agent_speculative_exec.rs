//! Batched Multi-Agent Speculative Execution & Real-Time NPU `SeqLock` Arbiter (`Spec 09` — Step `I2`).
//!
//! Connects cloned reasoning `Agents` ([`IsolatedCloneWorkspace`] sharing read-only `SHARED_BASE` on UMA
//! with `0` weight duplication) directly to the physical/async NPU [`PerAgentNpuAuditTable`] (`Step I1`):
//! - Executes surviving agents together in **one batched forward sweep per layer** (`iGPU Vulkan Shared Q2`
//!   `||` `CPU AVX-512 Specialist` + single surviving `lm_head` dispatch).
//! - Reads lock-free `64-Byte` [`AgentSpeculativeVerdictC`] via `SeqLock` at every anchor layer (`[12, 24, 36]`):
//!   1. **`EarlyPrune`:** Immediately terminates failing agents mid-network (`saving 50%–75%` remaining layer
//!      and `lm_head` executions).
//!   2. **`SpeculativeAccept`:** Commits the highest-scoring `2-bit` agent prediction with zero recomputation.
//!   3. **`EscalateContestedSpan`:** Runs targeted multi-step latent/precision refinement **only** on the
//!      contested span for the leading agent.
//!   4. **`RejectGroupthink`:** Flags hollow cross-role echo (`cosine >= 0.95` without `ExecutionReceipt`s).

use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use vivy_firewall::{AgentAuditRoleTag, AgentSpeculativeAction, AgentSpeculativeVerdictC, MAX_AUDITED_AGENTS};

use crate::tri_layer_membrane::{CloneFactionRole, TriLayerMemoryMembrane};
use crate::vivy1_shared_kv::Vivy1SessionKv;

/// Exact `64-Byte` `#[repr(C)]` telemetry slot for Multi-Agent Speculative Execution (`MASPEC01`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultiAgentSpeculativeTelemetryC {
    pub schema_magic: [u8; 8],
    pub total_batched_steps: u64,
    pub total_agent_layer_execs: u64,
    pub saved_layer_executions: u64,
    pub early_pruned_agents: u32,
    pub speculative_fast_accepts: u32,
    pub contested_span_escalations: u32,
    pub groupthink_rejections: u32,
    pub lm_head_rows_saved: u32,
    pub winning_composite_bp: u16,
    pub active_agents_last_step: u8,
    pub surviving_agents_last_step: u8,
    pub winning_agent_id: u8,
    pub last_resolution_code: u8,
    pub reserved: [u8; 6],
}

const _: () = assert!(core::mem::size_of::<MultiAgentSpeculativeTelemetryC>() == 64);
const _: () = assert!(core::mem::align_of::<MultiAgentSpeculativeTelemetryC>() == 8);

impl Default for MultiAgentSpeculativeTelemetryC {
    fn default() -> Self {
        Self {
            schema_magic: Self::MAGIC,
            total_batched_steps: 0,
            total_agent_layer_execs: 0,
            saved_layer_executions: 0,
            early_pruned_agents: 0,
            speculative_fast_accepts: 0,
            contested_span_escalations: 0,
            groupthink_rejections: 0,
            lm_head_rows_saved: 0,
            winning_composite_bp: 0,
            active_agents_last_step: 0,
            surviving_agents_last_step: 0,
            winning_agent_id: 0xFF,
            last_resolution_code: 0,
            reserved: [0u8; 6],
        }
    }
}

impl MultiAgentSpeculativeTelemetryC {
    pub const MAGIC: [u8; 8] = *b"MASPEC01";
}

/// Map membrane [`CloneFactionRole`] onto NPU audit [`AgentAuditRoleTag`].
#[must_use]
pub const fn map_faction_to_audit_role(role: CloneFactionRole) -> AgentAuditRoleTag {
    match role {
        CloneFactionRole::CtoArchitect | CloneFactionRole::DreamRebuilder => {
            AgentAuditRoleTag::Proposal
        }
        CloneFactionRole::CfoResourceRisk => AgentAuditRoleTag::CostRisk,
        CloneFactionRole::MandatoryAdversarialCritic => AgentAuditRoleTag::Critique,
        CloneFactionRole::SpecialistCouncilMember => AgentAuditRoleTag::SpeculativeDraft,
        CloneFactionRole::DreamArcheologist => AgentAuditRoleTag::DreamArcheology,
        CloneFactionRole::DreamProsecutor => AgentAuditRoleTag::DreamAdversary,
        CloneFactionRole::DreamExperimenter => AgentAuditRoleTag::Evidence,
    }
}

/// Per-agent input & permission descriptor for one batched speculative step.
#[derive(Debug, Clone)]
pub struct AgentSpeculativeStepInput {
    pub clone_idx: usize,
    pub agent_id: u8,
    pub input_token: u32,
    pub role_override: Option<AgentAuditRoleTag>,
    pub granted_pod_mask: u32,
    pub active_pod_mask: u32,
    pub out_of_pod_bleed_bp: u16,
    pub claimed_evidence_mask: u64,
    pub requires_grounding: bool,
    pub extra_vm11_trap: Option<Vec<f32>>,
}

impl AgentSpeculativeStepInput {
    #[must_use]
    pub fn new(clone_idx: usize, agent_id: u8, input_token: u32) -> Self {
        Self {
            clone_idx,
            agent_id,
            input_token,
            role_override: None,
            granted_pod_mask: u32::MAX,
            active_pod_mask: 0,
            out_of_pod_bleed_bp: 0,
            claimed_evidence_mask: 0,
            requires_grounding: false,
            extra_vm11_trap: None,
        }
    }
}

/// Borrowed execution reference passed into `Vivy1ImmutableWeights::forward_multi_agent_speculative_step`.
pub struct BatchedAgentDecodeRef<'a> {
    pub agent_id: u8,
    pub role_tag: AgentAuditRoleTag,
    pub kv: &'a mut Vivy1SessionKv,
    pub input_token: u32,
    pub seq_pos: usize,
    pub granted_pod_mask: u32,
    pub active_pod_mask: u32,
    pub out_of_pod_bleed_bp: u16,
    pub claimed_evidence_mask: u64,
    pub requires_grounding: bool,
    pub force_8bit: bool,
    pub recurrent_refine: Option<(f32, usize)>,
    pub extra_vm11_trap: Option<&'a [f32]>,
}

/// Per-agent layer execution and NPU verdict receipt returned from a batched forward pass.
#[derive(Debug, Clone)]
pub struct BatchedAgentLayerResult {
    pub agent_id: u8,
    pub layers_executed: usize,
    pub pruned_at_layer: Option<u16>,
    pub final_verdict: Option<AgentSpeculativeVerdictC>,
    pub logits: Option<Vec<f32>>,
}

/// Final resolution emitted by [`MultiAgentSpeculativeCoordinator::step_batched_agents`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum MultiAgentStepResolution {
    /// Winning `2-bit` agent prediction accepted directly (`0` recomputation).
    SpeculativeAccepted {
        winner_clone_idx: usize,
        winner_agent_id: u8,
        emitted_token: u32,
        composite_audit_bp: u16,
    },
    /// Contested span escalated on the leading agent with multi-step latent/precision refinement.
    ContestedSpanEscalated {
        leader_clone_idx: usize,
        leader_agent_id: u8,
        peer_agent_id: u8,
        escalated_token: u32,
        composite_audit_bp: u16,
    },
    /// Distinct roles echoed near-identical ungrounded predictions (`cosine >= 0.95`).
    GroupthinkRejected {
        flagged_agent_ids: Vec<u8>,
    },
    /// Every candidate agent violated hard safety/grounding/drift bounds (`Fail-Closed`).
    AllAgentsPrunedFailClosed,
}

impl MultiAgentStepResolution {
    #[must_use]
    pub const fn code(&self) -> u8 {
        match self {
            Self::SpeculativeAccepted { .. } => 1,
            Self::ContestedSpanEscalated { .. } => 2,
            Self::GroupthinkRejected { .. } => 3,
            Self::AllAgentsPrunedFailClosed => 4,
        }
    }
}

/// Complete receipt for one batched multi-agent speculative step.
#[derive(Debug, Clone)]
pub struct MultiAgentStepReceipt {
    pub resolution: MultiAgentStepResolution,
    pub per_agent: Vec<BatchedAgentLayerResult>,
    pub telemetry: MultiAgentSpeculativeTelemetryC,
}

#[inline]
fn argmax_f32(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx as u32)
}

/// Orchestrates batched `IsolatedCloneWorkspace` execution under real-time NPU `SeqLock` auditing.
pub struct MultiAgentSpeculativeCoordinator {
    base_epoch: u32,
    step_counter: u16,
    telemetry: MultiAgentSpeculativeTelemetryC,
}

impl Default for MultiAgentSpeculativeCoordinator {
    fn default() -> Self {
        Self::new(1)
    }
}

impl MultiAgentSpeculativeCoordinator {
    #[must_use]
    pub fn new(initial_epoch: u32) -> Self {
        Self {
            base_epoch: initial_epoch.max(1),
            step_counter: 0,
            telemetry: MultiAgentSpeculativeTelemetryC::default(),
        }
    }

    #[inline]
    #[must_use]
    pub const fn base_epoch(&self) -> u32 {
        self.base_epoch
    }

    #[inline]
    #[must_use]
    pub const fn telemetry(&self) -> MultiAgentSpeculativeTelemetryC {
        self.telemetry
    }

    /// Pin the membrane's read-only `SHARED_BASE` problem anchor onto the NPU [`PerAgentNpuAuditTable`]
    /// and wait boundedly (`<= 25 ms`) until `SeqLock` slot `0` confirms `evaluated_epoch == base_epoch`.
    pub fn bind_membrane_epoch(
        &mut self,
        membrane: &TriLayerMemoryMembrane,
        base_epoch: u32,
        verified_receipt_mask: u64,
        vytrading_passthrough: bool,
    ) {
        self.base_epoch = base_epoch;
        self.step_counter = 0;
        let npu = membrane.shared_weights().npu_worker();
        let anchor_h = &membrane.shared_base().base_anchor_hidden;
        if npu.reset_shared_base_anchor_nonblocking(
            base_epoch,
            anchor_h,
            verified_receipt_mask,
            vytrading_passthrough,
        ) {
            let deadline = Instant::now() + Duration::from_millis(25);
            while Instant::now() < deadline {
                if npu
                    .read_agent_verdict_lockfree(0)
                    .is_some_and(|v| v.evaluated_epoch == base_epoch)
                {
                    break;
                }
                std::hint::spin_loop();
            }
        }
    }

    /// Update verified mechanical `ExecutionReceipt` bitmask on the NPU for the active `base_epoch`.
    pub fn update_verified_receipts(
        &self,
        membrane: &TriLayerMemoryMembrane,
        verified_receipt_mask: u64,
    ) {
        let npu = membrane.shared_weights().npu_worker();
        let _ = npu.update_verified_receipts_nonblocking(self.base_epoch, verified_receipt_mask);
    }

    /// Run one batched speculative decode step across multiple cloned `Agents` on `membrane`,
    /// enforcing mid-layer `EarlyPrune`, `RejectGroupthink`, `SpeculativeAccept`, and targeted
    /// `EscalateContestedSpan` refinement.
    pub fn step_batched_agents(
        &mut self,
        membrane: &mut TriLayerMemoryMembrane,
        inputs: &[AgentSpeculativeStepInput],
    ) -> Result<MultiAgentStepReceipt> {
        if inputs.is_empty() || inputs.len() > MAX_AUDITED_AGENTS {
            bail!(
                "inputs len {} must be in 1..={MAX_AUDITED_AGENTS}",
                inputs.len()
            );
        }
        let weights = membrane.shared_weights().clone();
        let base_prefix_len = membrane.shared_base().prefix_len();
        let lane_mode = membrane.lane_mode_u8();
        let num_layers = weights.num_hidden_layers();
        self.step_counter = self.step_counter.wrapping_add(1);
        let step_pos = self.step_counter;

        // Validate distinct `clone_idx` & `agent_id`
        let total_clones = membrane.clones().len();
        for (i, a) in inputs.iter().enumerate() {
            if a.clone_idx >= total_clones {
                bail!("clone_idx {} >= total_clones {total_clones}", a.clone_idx);
            }
            if (a.agent_id as usize) >= MAX_AUDITED_AGENTS {
                bail!("agent_id {} >= {MAX_AUDITED_AGENTS}", a.agent_id);
            }
            for b in &inputs[i + 1..] {
                if a.clone_idx == b.clone_idx || a.agent_id == b.agent_id {
                    bail!("duplicate clone_idx or agent_id in batched speculative step");
                }
            }
        }

        // Gather disjoint mutable borrows across `membrane.clones_mut()` safely via index order
        let mut order: Vec<usize> = (0..inputs.len()).collect();
        order.sort_by_key(|&i| inputs[i].clone_idx);

        let per_agent_ordered = {
            let clones_slice = membrane.clones_mut();
            let mut refs: Vec<BatchedAgentDecodeRef<'_>> = Vec::with_capacity(inputs.len());
            let mut rest_base = 0usize;
            let mut tail = clones_slice;

            for &in_i in &order {
                let spec = &inputs[in_i];
                let rel = spec.clone_idx - rest_base;
                let (_, from_here) = tail.split_at_mut(rel);
                let (ws_head, next_tail) = from_here
                    .split_first_mut()
                    .ok_or_else(|| anyhow::anyhow!("missing clone workspace"))?;
                tail = next_tail;
                rest_base = spec.clone_idx + 1;

                let role_tag = spec
                    .role_override
                    .unwrap_or_else(|| map_faction_to_audit_role(ws_head.role()));
                let pos = ws_head.cur_seq_pos();
                refs.push(BatchedAgentDecodeRef {
                    agent_id: spec.agent_id,
                    role_tag,
                    kv: ws_head.session_kv_mut(),
                    input_token: spec.input_token,
                    seq_pos: pos,
                    granted_pod_mask: spec.granted_pod_mask,
                    active_pod_mask: spec.active_pod_mask,
                    out_of_pod_bleed_bp: spec.out_of_pod_bleed_bp,
                    claimed_evidence_mask: spec.claimed_evidence_mask,
                    requires_grounding: spec.requires_grounding,
                    force_8bit: false,
                    recurrent_refine: None,
                    extra_vm11_trap: spec.extra_vm11_trap.as_deref(),
                });
            }
            weights.forward_multi_agent_speculative_step(&mut refs, self.base_epoch, step_pos, lane_mode, None)?
        };

        // Map results back to `inputs` order and rewind pruned clones cleanly (`O(1)` zero-copy)
        let mut per_agent: Vec<Option<BatchedAgentLayerResult>> = vec![None; inputs.len()];
        for (ord_pos, res) in per_agent_ordered.into_iter().enumerate() {
            let in_i = order[ord_pos];
            per_agent[in_i] = Some(res);
        }
        let per_agent: Vec<BatchedAgentLayerResult> =
            per_agent.into_iter().map(|o| o.expect("mapped result")).collect();

        let mut surviving_count = 0u8;
        for (spec, res) in inputs.iter().zip(per_agent.iter()) {
            self.telemetry.total_agent_layer_execs = self
                .telemetry
                .total_agent_layer_execs
                .saturating_add(res.layers_executed as u64);
            if res.pruned_at_layer.is_some() {
                let saved = num_layers.saturating_sub(res.layers_executed);
                self.telemetry.saved_layer_executions = self
                    .telemetry
                    .saved_layer_executions
                    .saturating_add(saved as u64);
                self.telemetry.early_pruned_agents =
                    self.telemetry.early_pruned_agents.saturating_add(1);
                self.telemetry.lm_head_rows_saved =
                    self.telemetry.lm_head_rows_saved.saturating_add(1);
            } else {
                surviving_count = surviving_count.saturating_add(1);
                if let Some(ws) = membrane.clone_workspace_mut(spec.clone_idx) {
                    ws.advance_seq_pos(1);
                }
            }
        }

        self.telemetry.total_batched_steps = self.telemetry.total_batched_steps.saturating_add(1);
        self.telemetry.active_agents_last_step = inputs.len() as u8;
        self.telemetry.surviving_agents_last_step = surviving_count;

        // Inspect NPU verdicts across surviving agents to resolve the round
        let mut groupthink_ids: Vec<u8> = Vec::new();
        let mut best_accept: Option<(usize, u8, u16, u32)> = None;
        let mut best_contested: Option<(usize, u8, u8, u16, u32)> = None;

        for (in_i, res) in per_agent.iter().enumerate() {
            if res.pruned_at_layer.is_some() {
                continue;
            }
            let Some(ref logits) = res.logits else {
                continue;
            };
            let tok = argmax_f32(logits);
            let spec = &inputs[in_i];
            if let Some(v) = res.final_verdict {
                match v.action() {
                    AgentSpeculativeAction::RejectGroupthink => {
                        groupthink_ids.push(spec.agent_id);
                    }
                    AgentSpeculativeAction::SpeculativeAccept
                    | AgentSpeculativeAction::PendingAnchors => {
                        if best_accept.is_none_or(|(_, _, bp, _)| v.composite_audit_bp > bp) {
                            best_accept = Some((spec.clone_idx, spec.agent_id, v.composite_audit_bp, tok));
                        }
                    }
                    AgentSpeculativeAction::EscalateContestedSpan => {
                        if best_contested.is_none_or(|(_, _, _, bp, _)| v.composite_audit_bp > bp) {
                            best_contested = Some((
                                spec.clone_idx,
                                spec.agent_id,
                                v.peer_agent_id,
                                v.composite_audit_bp,
                                tok,
                            ));
                        }
                    }
                    AgentSpeculativeAction::EarlyPrune => {}
                }
            } else if best_accept.is_none() {
                best_accept = Some((spec.clone_idx, spec.agent_id, 8_000, tok));
            }
        }

        let resolution = if !groupthink_ids.is_empty() {
            self.telemetry.groupthink_rejections =
                self.telemetry.groupthink_rejections.saturating_add(1);
            self.telemetry.winning_agent_id = 0xFF;
            self.telemetry.winning_composite_bp = 1_000;
            MultiAgentStepResolution::GroupthinkRejected {
                flagged_agent_ids: groupthink_ids,
            }
        } else if let Some((leader_clone_idx, leader_aid, peer_aid, comp_bp, fallback_tok)) =
            best_contested
        {
            // Targeted Escalation: rewind the 1-token speculative step on `leader_clone_idx` (if still at base+1)
            // or run a dedicated 4-step recurrent `ViVyCore` + `8-bit` refinement pass on that contested span!
            self.telemetry.contested_span_escalations =
                self.telemetry.contested_span_escalations.saturating_add(1);
            let mut escalated_tok = fallback_tok;
            if let Some(in_pos) = inputs.iter().position(|x| x.clone_idx == leader_clone_idx) {
                let spec = &inputs[in_pos];
                if let Some(ws) = membrane.clone_workspace_mut(leader_clone_idx) {
                    if ws.cur_seq_pos() == base_prefix_len + 1 {
                        ws.rewind_kv_to_shared_base(true)?;
                        let pos = ws.cur_seq_pos();
                        let role_tag = spec
                            .role_override
                            .unwrap_or_else(|| map_faction_to_audit_role(ws.role()));
                        let mut single_ref = [BatchedAgentDecodeRef {
                            agent_id: leader_aid,
                            role_tag,
                            kv: ws.session_kv_mut(),
                            input_token: spec.input_token,
                            seq_pos: pos,
                            granted_pod_mask: spec.granted_pod_mask,
                            active_pod_mask: spec.active_pod_mask,
                            out_of_pod_bleed_bp: spec.out_of_pod_bleed_bp,
                            claimed_evidence_mask: spec.claimed_evidence_mask,
                            requires_grounding: spec.requires_grounding,
                            force_8bit: true,
                            recurrent_refine: Some((0.125_f32, 4)),
                            extra_vm11_trap: spec.extra_vm11_trap.as_deref(),
                        }];
                        let esc_res = weights.forward_multi_agent_speculative_step(
                            &mut single_ref,
                            self.base_epoch,
                            step_pos.wrapping_add(1_000),
                            lane_mode,
                            None,
                        )?;
                        if let Some(ref l_vec) = esc_res[0].logits {
                            escalated_tok = argmax_f32(l_vec);
                            ws.advance_seq_pos(1);
                        }
                    }
                }
            }
            self.telemetry.winning_agent_id = leader_aid;
            self.telemetry.winning_composite_bp = comp_bp;
            MultiAgentStepResolution::ContestedSpanEscalated {
                leader_clone_idx,
                leader_agent_id: leader_aid,
                peer_agent_id: peer_aid,
                escalated_token: escalated_tok,
                composite_audit_bp: comp_bp,
            }
        } else if let Some((win_clone_idx, win_aid, comp_bp, tok)) = best_accept {
            self.telemetry.speculative_fast_accepts =
                self.telemetry.speculative_fast_accepts.saturating_add(1);
            self.telemetry.winning_agent_id = win_aid;
            self.telemetry.winning_composite_bp = comp_bp;
            MultiAgentStepResolution::SpeculativeAccepted {
                winner_clone_idx: win_clone_idx,
                winner_agent_id: win_aid,
                emitted_token: tok,
                composite_audit_bp: comp_bp,
            }
        } else {
            self.telemetry.winning_agent_id = 0xFF;
            self.telemetry.winning_composite_bp = 0;
            MultiAgentStepResolution::AllAgentsPrunedFailClosed
        };

        self.telemetry.last_resolution_code = resolution.code();
        Ok(MultiAgentStepReceipt {
            resolution,
            per_agent,
            telemetry: self.telemetry,
        })
    }
}
