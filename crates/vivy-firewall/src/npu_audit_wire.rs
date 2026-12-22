//! Binary `#[repr(C)]` Wire Contracts, Lock-Free `64-Byte` `SeqLock` Verdict Bank & Dual `896-D`
//! Projections for Multi-Agent Speculative NPU Auditing (`Spec 09` — Step `I1`).

use std::sync::atomic::{fence, AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

use crate::{dot_f32_unrolled8, D_MODEL_NPS_896};

/// Maximum concurrent cloned reasoning agents tracked in the NPU SRAM/L1 audit table.
pub const MAX_AUDITED_AGENTS: usize = 8;

/// Role tag assigned to each cloned reasoning core (`Agent`) sharing `Vivy-1` unified memory.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AgentAuditRoleTag {
    #[default]
    SinglePrimary = 0,
    Proposal = 1,
    Critique = 2,
    CostRisk = 3,
    Evidence = 4,
    SpeculativeDraft = 5,
    DreamArcheology = 6,
    DreamAdversary = 7,
}

impl AgentAuditRoleTag {
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::Proposal,
            2 => Self::Critique,
            3 => Self::CostRisk,
            4 => Self::Evidence,
            5 => Self::SpeculativeDraft,
            6 => Self::DreamArcheology,
            7 => Self::DreamAdversary,
            _ => Self::SinglePrimary,
        }
    }

    /// True when two distinct roles must maintain independent epistemic perspectives
    /// (so near-identical ungrounded vectors `>= 0.95` indicate hollow *Groupthink*).
    #[must_use]
    pub const fn requires_independent_perspective_from(self, other: Self) -> bool {
        !matches!((self, other), (Self::SinglePrimary, Self::SinglePrimary))
            && (self as u8) != (other as u8)
    }
}

/// Real-time execution directive emitted by `NPS Core` on the NPU for a specific cloned `Agent`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AgentSpeculativeAction {
    #[default]
    PendingAnchors = 0,
    EarlyPrune = 1,
    SpeculativeAccept = 2,
    EscalateContestedSpan = 3,
    RejectGroupthink = 4,
}

impl AgentSpeculativeAction {
    #[must_use]
    pub const fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::EarlyPrune,
            2 => Self::SpeculativeAccept,
            3 => Self::EscalateContestedSpan,
            4 => Self::RejectGroupthink,
            _ => Self::PendingAnchors,
        }
    }
}

/// Exact `64-Byte` `#[repr(C)]` header attached to every mid-layer / checkpoint probe sent to NPU (`NPUPRB01`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentTaggedProbeHeaderC {
    pub schema_magic: [u8; 8],
    pub parent_base_epoch: u32,
    pub granted_pod_mask: u32,
    pub active_pod_mask: u32,
    pub titans_surprise_milli: u32,
    pub claimed_evidence_mask: u64,
    pub layer_idx: u16,
    pub step_pos: u16,
    pub router_entropy_bp: u16,
    pub out_of_pod_bleed_bp: u16,
    pub top1_top2_margin_bp: u16,
    pub vm11_trap_collision_bp: u16,
    pub agent_id: u8,
    pub lane_mode: u8,
    pub role_tag: u8,
    pub active_bits: u8,
    pub requires_grounding: u8,
    pub reserved: [u8; 15],
}

const _: () = assert!(core::mem::size_of::<AgentTaggedProbeHeaderC>() == 64);
const _: () = assert!(core::mem::align_of::<AgentTaggedProbeHeaderC>() == 8);

impl Default for AgentTaggedProbeHeaderC {
    fn default() -> Self {
        Self {
            schema_magic: Self::MAGIC,
            parent_base_epoch: 0,
            granted_pod_mask: u32::MAX,
            active_pod_mask: 0,
            titans_surprise_milli: 0,
            claimed_evidence_mask: 0,
            layer_idx: 12,
            step_pos: 0,
            router_entropy_bp: 1_500,
            out_of_pod_bleed_bp: 0,
            top1_top2_margin_bp: 6_000,
            vm11_trap_collision_bp: 0,
            agent_id: 0,
            lane_mode: 1,
            role_tag: AgentAuditRoleTag::SinglePrimary as u8,
            active_bits: 2,
            requires_grounding: 0,
            reserved: [0u8; 15],
        }
    }
}

impl AgentTaggedProbeHeaderC {
    pub const MAGIC: [u8; 8] = *b"NPUPRB01";

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..8].copy_from_slice(&self.schema_magic);
        b[8..12].copy_from_slice(&self.parent_base_epoch.to_le_bytes());
        b[12..16].copy_from_slice(&self.granted_pod_mask.to_le_bytes());
        b[16..20].copy_from_slice(&self.active_pod_mask.to_le_bytes());
        b[20..24].copy_from_slice(&self.titans_surprise_milli.to_le_bytes());
        b[24..32].copy_from_slice(&self.claimed_evidence_mask.to_le_bytes());
        b[32..34].copy_from_slice(&self.layer_idx.to_le_bytes());
        b[34..36].copy_from_slice(&self.step_pos.to_le_bytes());
        b[36..38].copy_from_slice(&self.router_entropy_bp.to_le_bytes());
        b[38..40].copy_from_slice(&self.out_of_pod_bleed_bp.to_le_bytes());
        b[40..42].copy_from_slice(&self.top1_top2_margin_bp.to_le_bytes());
        b[42..44].copy_from_slice(&self.vm11_trap_collision_bp.to_le_bytes());
        b[44] = self.agent_id;
        b[45] = self.lane_mode;
        b[46] = self.role_tag;
        b[47] = self.active_bits;
        b[48] = self.requires_grounding;
        b[49..64].copy_from_slice(&self.reserved);
        b
    }

    #[must_use]
    pub fn from_le_bytes(b: [u8; 64]) -> Self {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&b[0..8]);
        let mut reserved = [0u8; 15];
        reserved.copy_from_slice(&b[49..64]);
        Self {
            schema_magic: magic,
            parent_base_epoch: u32::from_le_bytes([b[8], b[9], b[10], b[11]]),
            granted_pod_mask: u32::from_le_bytes([b[12], b[13], b[14], b[15]]),
            active_pod_mask: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
            titans_surprise_milli: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
            claimed_evidence_mask: u64::from_le_bytes([
                b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31],
            ]),
            layer_idx: u16::from_le_bytes([b[32], b[33]]),
            step_pos: u16::from_le_bytes([b[34], b[35]]),
            router_entropy_bp: u16::from_le_bytes([b[36], b[37]]),
            out_of_pod_bleed_bp: u16::from_le_bytes([b[38], b[39]]),
            top1_top2_margin_bp: u16::from_le_bytes([b[40], b[41]]),
            vm11_trap_collision_bp: u16::from_le_bytes([b[42], b[43]]),
            agent_id: b[44],
            lane_mode: b[45],
            role_tag: b[46],
            active_bits: b[47],
            requires_grounding: b[48],
            reserved,
        }
    }
}

/// Exact `64-Byte` `#[repr(C)]` verdict published lock-free from the NPU worker (`NPUVRD01`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentSpeculativeVerdictC {
    pub schema_magic: [u8; 8],
    pub ungrounded_claim_mask: u64,
    pub evaluated_epoch: u32,
    pub eval_seq: u32,
    pub composite_audit_bp: u16,
    pub nps_neural_bp: u16,
    pub goal_fidelity_bp: u16,
    pub trajectory_convergence_bp: u16,
    pub pod_purity_bp: u16,
    pub cross_agent_independence_bp: u16,
    pub max_peer_cosine_bp: u16,
    pub contested_gap_bp: u16,
    pub last_layer_idx: u16,
    pub last_step_pos: u16,
    pub agent_id: u8,
    pub role_tag: u8,
    pub verdict_action: u8,
    pub recommended_bits: u8,
    pub peer_agent_id: u8,
    pub anchors_observed_mask: u8,
    pub vytrading_passthrough: u8,
    pub reserved: [u8; 13],
}

const _: () = assert!(core::mem::size_of::<AgentSpeculativeVerdictC>() == 64);
const _: () = assert!(core::mem::align_of::<AgentSpeculativeVerdictC>() == 8);

impl Default for AgentSpeculativeVerdictC {
    fn default() -> Self {
        Self::empty_for_slot(0)
    }
}

impl AgentSpeculativeVerdictC {
    pub const MAGIC: [u8; 8] = *b"NPUVRD01";
    pub const NO_PEER: u8 = 0xFF;

    #[must_use]
    pub const fn empty_for_slot(agent_id: u8) -> Self {
        Self {
            schema_magic: Self::MAGIC,
            ungrounded_claim_mask: 0,
            evaluated_epoch: 0,
            eval_seq: 0,
            composite_audit_bp: 10_000,
            nps_neural_bp: 10_000,
            goal_fidelity_bp: 10_000,
            trajectory_convergence_bp: 10_000,
            pod_purity_bp: 10_000,
            cross_agent_independence_bp: 10_000,
            max_peer_cosine_bp: 0,
            contested_gap_bp: 10_000,
            last_layer_idx: 0,
            last_step_pos: 0,
            agent_id,
            role_tag: AgentAuditRoleTag::SinglePrimary as u8,
            verdict_action: AgentSpeculativeAction::PendingAnchors as u8,
            recommended_bits: 2,
            peer_agent_id: Self::NO_PEER,
            anchors_observed_mask: 0,
            vytrading_passthrough: 0,
            reserved: [0u8; 13],
        }
    }

    #[must_use]
    pub const fn action(&self) -> AgentSpeculativeAction {
        AgentSpeculativeAction::from_u8(self.verdict_action)
    }

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..8].copy_from_slice(&self.schema_magic);
        b[8..16].copy_from_slice(&self.ungrounded_claim_mask.to_le_bytes());
        b[16..20].copy_from_slice(&self.evaluated_epoch.to_le_bytes());
        b[20..24].copy_from_slice(&self.eval_seq.to_le_bytes());
        b[24..26].copy_from_slice(&self.composite_audit_bp.to_le_bytes());
        b[26..28].copy_from_slice(&self.nps_neural_bp.to_le_bytes());
        b[28..30].copy_from_slice(&self.goal_fidelity_bp.to_le_bytes());
        b[30..32].copy_from_slice(&self.trajectory_convergence_bp.to_le_bytes());
        b[32..34].copy_from_slice(&self.pod_purity_bp.to_le_bytes());
        b[34..36].copy_from_slice(&self.cross_agent_independence_bp.to_le_bytes());
        b[36..38].copy_from_slice(&self.max_peer_cosine_bp.to_le_bytes());
        b[38..40].copy_from_slice(&self.contested_gap_bp.to_le_bytes());
        b[40..42].copy_from_slice(&self.last_layer_idx.to_le_bytes());
        b[42..44].copy_from_slice(&self.last_step_pos.to_le_bytes());
        b[44] = self.agent_id;
        b[45] = self.role_tag;
        b[46] = self.verdict_action;
        b[47] = self.recommended_bits;
        b[48] = self.peer_agent_id;
        b[49] = self.anchors_observed_mask;
        b[50] = self.vytrading_passthrough;
        b[51..64].copy_from_slice(&self.reserved);
        b
    }

    #[must_use]
    pub fn from_le_bytes(b: [u8; 64]) -> Self {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&b[0..8]);
        let mut reserved = [0u8; 13];
        reserved.copy_from_slice(&b[51..64]);
        Self {
            schema_magic: magic,
            ungrounded_claim_mask: u64::from_le_bytes([
                b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15],
            ]),
            evaluated_epoch: u32::from_le_bytes([b[16], b[17], b[18], b[19]]),
            eval_seq: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
            composite_audit_bp: u16::from_le_bytes([b[24], b[25]]),
            nps_neural_bp: u16::from_le_bytes([b[26], b[27]]),
            goal_fidelity_bp: u16::from_le_bytes([b[28], b[29]]),
            trajectory_convergence_bp: u16::from_le_bytes([b[30], b[31]]),
            pod_purity_bp: u16::from_le_bytes([b[32], b[33]]),
            cross_agent_independence_bp: u16::from_le_bytes([b[34], b[35]]),
            max_peer_cosine_bp: u16::from_le_bytes([b[36], b[37]]),
            contested_gap_bp: u16::from_le_bytes([b[38], b[39]]),
            last_layer_idx: u16::from_le_bytes([b[40], b[41]]),
            last_step_pos: u16::from_le_bytes([b[42], b[43]]),
            agent_id: b[44],
            role_tag: b[45],
            verdict_action: b[46],
            recommended_bits: b[47],
            peer_agent_id: b[48],
            anchors_observed_mask: b[49],
            vytrading_passthrough: b[50],
            reserved,
        }
    }
}

/// Pure Safe-Rust `64-Byte` `SeqLock` slot (`0` `Mutex`, `0` `RwLock`, `0` `unsafe`).
pub struct SeqLockSlot64 {
    seq: AtomicU64,
    words: [AtomicU64; 8],
}

impl SeqLockSlot64 {
    #[must_use]
    pub fn new(initial: AgentSpeculativeVerdictC) -> Self {
        let raw = initial.to_le_bytes();
        let words = core::array::from_fn(|w| {
            let mut chunk = [0u8; 8];
            chunk.copy_from_slice(&raw[w * 8..(w + 1) * 8]);
            AtomicU64::new(u64::from_le_bytes(chunk))
        });
        Self {
            seq: AtomicU64::new(0),
            words,
        }
    }

    pub fn write_single_producer(&self, verdict: AgentSpeculativeVerdictC) {
        let s0 = self.seq.load(Ordering::Relaxed);
        self.seq.store(s0.wrapping_add(1), Ordering::Release);
        let raw = verdict.to_le_bytes();
        for (w, slot) in self.words.iter().enumerate() {
            let mut chunk = [0u8; 8];
            chunk.copy_from_slice(&raw[w * 8..(w + 1) * 8]);
            slot.store(u64::from_le_bytes(chunk), Ordering::Relaxed);
        }
        fence(Ordering::Release);
        self.seq.store(s0.wrapping_add(2), Ordering::Release);
    }

    #[must_use]
    pub fn read_lockfree(&self) -> AgentSpeculativeVerdictC {
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                std::hint::spin_loop();
                continue;
            }
            let mut raw = [0u8; 64];
            for (w, slot) in self.words.iter().enumerate() {
                let word = slot.load(Ordering::Relaxed);
                raw[w * 8..(w + 1) * 8].copy_from_slice(&word.to_le_bytes());
            }
            fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return AgentSpeculativeVerdictC::from_le_bytes(raw);
            }
            std::hint::spin_loop();
        }
    }
}

/// Lock-free `8`-slot verdict bank shared between `"vivy-npu-governor"` and CPU/iGPU schedulers.
pub struct SeqLockVerdictBank {
    slots: [SeqLockSlot64; MAX_AUDITED_AGENTS],
}

impl Default for SeqLockVerdictBank {
    fn default() -> Self {
        Self::new()
    }
}

impl SeqLockVerdictBank {
    #[must_use]
    pub fn new() -> Self {
        Self {
            slots: core::array::from_fn(|idx| {
                SeqLockSlot64::new(AgentSpeculativeVerdictC::empty_for_slot(idx as u8))
            }),
        }
    }

    pub fn publish_verdict(&self, agent_id: u8, verdict: AgentSpeculativeVerdictC) {
        if let Some(slot) = self.slots.get(agent_id as usize) {
            slot.write_single_producer(verdict);
        }
    }

    #[must_use]
    pub fn read_verdict(&self, agent_id: u8) -> Option<AgentSpeculativeVerdictC> {
        self.slots.get(agent_id as usize).map(SeqLockSlot64::read_lockfree)
    }

    #[must_use]
    pub fn read_all_verdicts(&self) -> [AgentSpeculativeVerdictC; MAX_AUDITED_AGENTS] {
        core::array::from_fn(|idx| self.slots[idx].read_lockfree())
    }
}

/// Fold `h_bar` (`[2560]`) using the layer-salted CountSketch expected by `NpsCore500MController`.
#[must_use]
pub fn fold_hidden_salted_896(layer_idx: usize, h_bar: &[f32]) -> (Box<[f32; D_MODEL_NPS_896]>, bool) {
    let mut folded = Box::new([0.0_f32; D_MODEL_NPS_896]);
    if h_bar.is_empty() {
        return (folded, false);
    }
    let rot = (layer_idx.wrapping_mul(131)) % D_MODEL_NPS_896;
    for (idx, &v) in h_bar.iter().enumerate() {
        if !v.is_finite() {
            folded.fill(0.0);
            return (folded, false);
        }
        let dst_i = (idx + rot) % D_MODEL_NPS_896;
        let sign = if ((idx / D_MODEL_NPS_896 + layer_idx) & 1) == 0 {
            1.0_f32
        } else {
            -1.0_f32
        };
        folded[dst_i] += sign * v;
    }
    (folded, true)
}

/// Fold `h_bar` into a layer-invariant L2-normalized canonical unit vector on $S^{895}$.
#[must_use]
pub fn fold_hidden_canonical_unit_896(h_bar: &[f32]) -> (Box<[f32; D_MODEL_NPS_896]>, bool) {
    let mut unit = Box::new([0.0_f32; D_MODEL_NPS_896]);
    if h_bar.is_empty() {
        return (unit, false);
    }
    for (idx, &v) in h_bar.iter().enumerate() {
        if !v.is_finite() {
            unit.fill(0.0);
            return (unit, false);
        }
        let dst_i = idx % D_MODEL_NPS_896;
        let sign = if (((idx / D_MODEL_NPS_896) + (idx & 1)) & 1) == 0 {
            1.0_f32
        } else {
            -1.0_f32
        };
        unit[dst_i] += sign * v;
    }
    let norm_sq = dot_f32_unrolled8(&unit[..], &unit[..]);
    if !norm_sq.is_finite() || norm_sq <= 1e-14 {
        unit.fill(0.0);
        return (unit, false);
    }
    let inv = 1.0_f32 / norm_sq.sqrt();
    for x in unit.iter_mut() {
        *x *= inv;
    }
    (unit, true)
}
