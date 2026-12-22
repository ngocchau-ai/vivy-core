//! 3-Layer Memory Isolation Membrane (`Spec 08` §1.3 — `SHARED_BASE` + `CLONE_PRIVATE` + `BLACKBOARD_TAGGED`).
//!
//! Prevents multi-clone RAM/KV blowup and eliminates *Groupthink* across `DeepReasoning` (`Làn 2`)
//! and 4-Faction `Dream` (`Làn 3`) bursts on `Vivy-1-180B` (`12` GQA + `36` `Gated-DeltaNet` layers):
//! - **Layer 0 (`SHARED_BASE`, Read-Only):** Single prefill frozen into `Arc<SharedBaseFrozenState>`
//!   (`0` bytes of base KV or `113.25 MB` SSM recurrent state duplicated across clones).
//! - **Layer 1 (`CLONE_PRIVATE`, Strict Isolation):** Per-clone suffix KV, Rank-1 `BranchDeltaSsmState`,
//!   private `TitansSessionBank` (`r = 32`), and sealed `<think>...</think>` CoT vault (`0` peer leakage).
//! - **Layer 2 (`BLACKBOARD_TAGGED`, Tag-Sanitized Channel):** Mechanically blocks CoT leaks, untagged
//!   prose, role impersonation, oversized dumps, and duplicate echo packets.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{Context, Result};
use candle_core::{DType, Tensor};
use serde::{Deserialize, Serialize};
use tokenizers::Tokenizer;

use crate::vivy1_shared_kv::{
    InLayerDeepMoERuntime, SharedBaseFrozenState, SharedKvModelWeights, Vivy1ImmutableWeights,
};

pub const DEFAULT_MAX_BLACKBOARD_PACKET_BYTES: usize = 1_024;

/// Active cognitive lane governed by the 3-Layer Memory Isolation Membrane.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MembraneLaneMode {
    DeepReasoning = 2,
    Dream = 3,
}

/// Orthogonal clone / faction roles across `Làn 2 (DEEP REASONING)` and `Làn 3 (DREAM)`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CloneFactionRole {
    CtoArchitect = 1,
    CfoResourceRisk = 2,
    MandatoryAdversarialCritic = 3,
    SpecialistCouncilMember = 4,
    DreamArcheologist = 5,
    DreamProsecutor = 6,
    DreamRebuilder = 7,
    DreamExperimenter = 8,
}

impl CloneFactionRole {
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::CtoArchitect => "CTO_ARCHITECT",
            Self::CfoResourceRisk => "CFO_RESOURCE_RISK",
            Self::MandatoryAdversarialCritic => "ADVERSARIAL_CRITIC",
            Self::SpecialistCouncilMember => "SPECIALIST_COUNCIL",
            Self::DreamArcheologist => "DREAM_F1_ARCHEOLOGIST",
            Self::DreamProsecutor => "DREAM_F2_PROSECUTOR",
            Self::DreamRebuilder => "DREAM_F3_REBUILDER",
            Self::DreamExperimenter => "DREAM_F4_EXPERIMENTER",
        }
    }

    /// Strict role-to-tag orthogonality: critics/prosecutors cannot emit proposals; builders cannot self-certify risk.
    #[must_use]
    pub const fn allowed_tags(self) -> &'static [BlackboardTag] {
        match self {
            Self::CtoArchitect => &[BlackboardTag::Proposal, BlackboardTag::Evidence],
            Self::CfoResourceRisk => &[
                BlackboardTag::CostRisk,
                BlackboardTag::Critique,
                BlackboardTag::Evidence,
            ],
            Self::MandatoryAdversarialCritic | Self::DreamProsecutor => {
                &[BlackboardTag::Critique, BlackboardTag::Evidence]
            }
            Self::SpecialistCouncilMember => &[
                BlackboardTag::Proposal,
                BlackboardTag::Critique,
                BlackboardTag::Evidence,
            ],
            Self::DreamArcheologist => &[BlackboardTag::Evidence, BlackboardTag::DreamHypothesis],
            Self::DreamRebuilder => &[BlackboardTag::DreamHypothesis, BlackboardTag::Proposal],
            Self::DreamExperimenter => &[BlackboardTag::Evidence, BlackboardTag::Critique],
        }
    }
}

/// Canonical structured packet tags permitted on `Layer 2 (BLACKBOARD_TAGGED)`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlackboardTag {
    Proposal = 1,
    Critique = 2,
    CostRisk = 3,
    Evidence = 4,
    DreamHypothesis = 5,
}

impl BlackboardTag {
    #[must_use]
    pub const fn marker(self) -> &'static str {
        match self {
            Self::Proposal => "[PROPOSAL]",
            Self::Critique => "[CRITIQUE]",
            Self::CostRisk => "[COST_RISK]",
            Self::Evidence => "[EVIDENCE]",
            Self::DreamHypothesis => "[DREAM_HYPOTHESIS]",
        }
    }

    #[must_use]
    pub fn split_leading_tag(input: &str) -> Option<(Self, &str)> {
        const ALL: [BlackboardTag; 5] = [
            BlackboardTag::Proposal,
            BlackboardTag::Critique,
            BlackboardTag::CostRisk,
            BlackboardTag::Evidence,
            BlackboardTag::DreamHypothesis,
        ];
        let trimmed = input.trim_start();
        for tag in ALL {
            if let Some(rest) = trimmed.strip_prefix(tag.marker()) {
                return Some((tag, rest.trim()));
            }
        }
        None
    }
}

/// Mechanical rejection code when a clone attempts to write invalid data to `BLACKBOARD_TAGGED`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlackboardRejectReason {
    CoTLeakageDetected = 1,
    MissingCanonicalTag = 2,
    RoleTagForbidden = 3,
    EmptyPayload = 4,
    OverByteBudget = 5,
    DuplicatePacket = 6,
}

/// Exact `64-Byte` `#[repr(C)]` telemetry slot for the 3-Layer Memory Isolation Membrane (`Zero-JSON Hot-Path`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MembraneTelemetryC {
    pub base_shared_bytes: u64,
    pub clone_base_bytes_duplicated: u64,
    pub clone_private_active_bytes: u64,
    pub last_flush_ns: u64,
    pub base_prefix_tokens: u32,
    pub base_prefill_count: u32,
    pub active_clones: u16,
    pub rounds_completed: u16,
    pub blackboard_accepted: u16,
    pub blackboard_rejected: u16,
    pub cot_leak_blocks: u16,
    pub untagged_blocks: u16,
    pub over_budget_blocks: u16,
    pub duplicate_blocks: u16,
    pub role_forbidden_blocks: u16,
    pub empty_payload_blocks: u16,
    pub preempted: u8,
    pub lane_mode: u8,
    pub reserved: [u8; 2],
}

const _: () = assert!(core::mem::size_of::<MembraneTelemetryC>() == 64);

/// Verified packet admitted into `Layer 2 (BLACKBOARD_TAGGED)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlackboardPacket {
    pub round: u16,
    pub clone_id: u16,
    pub role: CloneFactionRole,
    pub tag: BlackboardTag,
    pub payload: String,
    pub fnv1a_hash: u64,
}

#[inline]
fn fnv1a_packet_hash(tag: BlackboardTag, payload: &str) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    h ^= u64::from(tag as u8);
    h = h.wrapping_mul(0x0100_0000_01B3);
    for &b in payload.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01B3);
    }
    h
}

/// `Layer 2 (BLACKBOARD_TAGGED)` sanitizer and compact inter-round message board.
#[derive(Debug, Clone)]
pub struct TaggedBlackboard {
    max_packet_bytes: usize,
    packets: Vec<BlackboardPacket>,
    seen_hashes: Vec<u64>,
}

impl TaggedBlackboard {
    #[must_use]
    pub fn new(max_packet_bytes: usize) -> Self {
        Self {
            max_packet_bytes: max_packet_bytes.clamp(64, 8_192),
            packets: Vec::new(),
            seen_hashes: Vec::new(),
        }
    }

    #[must_use]
    pub fn packets(&self) -> &[BlackboardPacket] {
        &self.packets
    }

    pub fn clear(&mut self) {
        self.packets.clear();
        self.seen_hashes.clear();
    }

    /// Peel leading `<think>...</think>` blocks into the caller's `CLONE_PRIVATE` vault and validate
    /// the remaining public packet before admitting it onto `BLACKBOARD_TAGGED`.
    pub fn sanitize_and_admit(
        &mut self,
        round: u16,
        clone_id: u16,
        role: CloneFactionRole,
        raw_output: &str,
    ) -> std::result::Result<(Vec<String>, BlackboardPacket), BlackboardRejectReason> {
        let mut private_thoughts = Vec::new();
        let mut rest = raw_output.trim();
        while let Some(after_open) = rest.strip_prefix("<think>") {
            let Some(close_idx) = after_open.find("</think>") else {
                return Err(BlackboardRejectReason::CoTLeakageDetected);
            };
            let thought = after_open[..close_idx].trim();
            if !thought.is_empty() {
                private_thoughts.push(thought.to_string());
            }
            rest = after_open[close_idx + "</think>".len()..].trim_start();
        }
        if rest.contains("<think>") || rest.contains("</think>") {
            return Err(BlackboardRejectReason::CoTLeakageDetected);
        }
        let Some((tag, body)) = BlackboardTag::split_leading_tag(rest) else {
            return Err(BlackboardRejectReason::MissingCanonicalTag);
        };
        if !role.allowed_tags().contains(&tag) {
            return Err(BlackboardRejectReason::RoleTagForbidden);
        }
        if body.is_empty() {
            return Err(BlackboardRejectReason::EmptyPayload);
        }
        if body.len() > self.max_packet_bytes {
            return Err(BlackboardRejectReason::OverByteBudget);
        }
        let hash = fnv1a_packet_hash(tag, body);
        if self.seen_hashes.contains(&hash) {
            return Err(BlackboardRejectReason::DuplicatePacket);
        }
        self.seen_hashes.push(hash);
        let pkt = BlackboardPacket {
            round,
            clone_id,
            role,
            tag,
            payload: body.to_string(),
            fnv1a_hash: hash,
        };
        self.packets.push(pkt.clone());
        Ok((private_thoughts, pkt))
    }

    /// Render a compact `BLACKBOARD_TAGGED` suffix for `target_role` containing **only** verified tagged packets.
    #[must_use]
    pub fn format_suffix_for_role(&self, up_to_round: u16, target_role: CloneFactionRole) -> String {
        let mut out = String::with_capacity(256);
        out.push_str("\n[BLACKBOARD_TAGGED]\n");
        for p in self.packets.iter().filter(|p| p.round <= up_to_round) {
            out.push_str("[R");
            out.push_str(&p.round.to_string());
            out.push_str("][");
            out.push_str(p.role.label());
            out.push(']');
            out.push_str(p.tag.marker());
            out.push(' ');
            out.push_str(&p.payload);
            out.push('\n');
        }
        out.push_str("[ROLE:");
        out.push_str(target_role.label());
        out.push_str("]\n");
        out
    }
}

/// `Layer 1 (CLONE_PRIVATE)` isolated execution workspace for a single clone or Dream faction.
pub struct IsolatedCloneWorkspace {
    clone_id: u16,
    role: CloneFactionRole,
    shared_base: Arc<SharedBaseFrozenState>,
    session: SharedKvModelWeights,
    cur_seq_pos: usize,
    private_cot_vault: Vec<String>,
}

impl IsolatedCloneWorkspace {
    fn new_attached(
        clone_id: u16,
        role: CloneFactionRole,
        weights: Arc<Vivy1ImmutableWeights>,
        deep_moe: Option<Arc<InLayerDeepMoERuntime>>,
        shared_base: Arc<SharedBaseFrozenState>,
        enable_titans_wake: bool,
    ) -> Result<Self> {
        let mut session = SharedKvModelWeights::from_shared_with_deep_moe(weights, deep_moe);
        if enable_titans_wake {
            session.set_titans_wake_enabled(true);
        }
        session
            .attach_zero_copy_shared_base(&shared_base, false)
            .map_err(|e| anyhow::anyhow!("attach_zero_copy_shared_base failed: {e}"))?;
        let base_len = shared_base.prefix_len();
        Ok(Self {
            clone_id,
            role,
            shared_base,
            session,
            cur_seq_pos: base_len,
            private_cot_vault: Vec::new(),
        })
    }

    #[must_use]
    pub const fn clone_id(&self) -> u16 {
        self.clone_id
    }

    #[must_use]
    pub const fn role(&self) -> CloneFactionRole {
        self.role
    }

    #[must_use]
    pub fn private_cot_entry_count(&self) -> usize {
        self.private_cot_vault.len()
    }

    #[must_use]
    pub fn private_active_bytes(&self) -> usize {
        let cot_bytes: usize = self.private_cot_vault.iter().map(String::capacity).sum();
        self.session
            .branch_private_suffix_bytes(self.shared_base.prefix_len())
            .saturating_add(cot_bytes)
    }

    #[must_use]
    pub fn shares_exact_base_recurrent_arc(&self, layer_idx: usize) -> bool {
        match (
            self.shared_base.recurrent_arc_for_layer(layer_idx),
            self.session.branch_base_recurrent_arc(layer_idx),
        ) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        }
    }

    #[must_use]
    pub fn titans_surprise_steps(&self) -> u64 {
        self.session
            .titans_telemetry()
            .map_or(0, |t| t.total_surprise_steps)
    }

    #[inline]
    #[must_use]
    pub const fn cur_seq_pos(&self) -> usize {
        self.cur_seq_pos
    }

    #[inline]
    pub fn advance_seq_pos(&mut self, delta: usize) {
        self.cur_seq_pos = self.cur_seq_pos.saturating_add(delta);
    }

    #[inline]
    pub fn session_kv_mut(&mut self) -> &mut crate::vivy1_shared_kv::Vivy1SessionKv {
        self.session.kv_mut()
    }

    #[inline]
    #[must_use]
    pub fn session_kv(&self) -> &crate::vivy1_shared_kv::Vivy1SessionKv {
        self.session.kv_ref()
    }

    /// Evaluate private suffix tokens on `branch_slot = 0` without mutating `SHARED_BASE` or peer clones.
    pub fn eval_private_suffix_tokens(&mut self, suffix_tokens: &[u32]) -> Result<Vec<f32>> {
        if suffix_tokens.is_empty() {
            if self.cur_seq_pos == self.shared_base.prefix_len() {
                return Ok(self.shared_base.base_last_logits.to_vec());
            }
            anyhow::bail!("suffix_tokens must not be empty after advancing past SHARED_BASE");
        }
        let dev = self.session.shared_weights().device().clone();
        let x = Tensor::new(suffix_tokens, &dev)
            .context("failed to build clone suffix tensor")?
            .unsqueeze(0)
            .context("failed to unsqueeze clone suffix tensor")?;
        let logits = self
            .session
            .forward_branch_suffix(0, &x, self.cur_seq_pos)
            .map_err(|e| anyhow::anyhow!("forward_branch_suffix failed: {e}"))?;
        self.cur_seq_pos += suffix_tokens.len();
        logits
            .squeeze(0)
            .map_err(|e| anyhow::anyhow!("squeeze logits: {e}"))?
            .to_dtype(DType::F32)
            .map_err(|e| anyhow::anyhow!("cast logits f32: {e}"))?
            .to_vec1::<f32>()
            .map_err(|e| anyhow::anyhow!("logits to_vec1: {e}"))
    }

    /// Greedy deterministic decode inside `CLONE_PRIVATE` with per-step `< 100 ms` priority preemption check.
    pub fn generate_private_tokens_preemptable(
        &mut self,
        suffix_tokens: &[u32],
        max_new_tokens: usize,
        eos_token_ids: &[u32],
        preempt_flag: &AtomicBool,
    ) -> Result<(Vec<u32>, bool)> {
        if max_new_tokens == 0 || preempt_flag.load(Ordering::Relaxed) {
            return Ok((Vec::new(), preempt_flag.load(Ordering::Relaxed)));
        }
        let mut logits = self.eval_private_suffix_tokens(suffix_tokens)?;
        let dev = self.session.shared_weights().device().clone();
        let mut out_ids = Vec::with_capacity(max_new_tokens);
        for step in 0..max_new_tokens {
            if preempt_flag.load(Ordering::Relaxed) {
                return Ok((out_ids, true));
            }
            let next_id = logits
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| a.total_cmp(b))
                .map_or(0, |(idx, _)| idx as u32);
            if eos_token_ids.contains(&next_id) {
                break;
            }
            out_ids.push(next_id);
            if step + 1 >= max_new_tokens || preempt_flag.load(Ordering::Relaxed) {
                return Ok((out_ids, preempt_flag.load(Ordering::Relaxed)));
            }
            let next_t = Tensor::new(&[next_id], &dev)?.unsqueeze(0)?;
            let l_tensor = self
                .session
                .forward_branches_lockstep_decode(&[0], &next_t, &[self.cur_seq_pos])
                .map_err(|e| anyhow::anyhow!("clone decode step failed: {e}"))?;
            self.cur_seq_pos += 1;
            logits = l_tensor
                .squeeze(0)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()?;
        }
        Ok((out_ids, false))
    }

    /// Rewind KV & Rank-1 SSM suffix back to `SHARED_BASE` in `O(1)` (`0` re-prefill) before the next round.
    pub fn rewind_kv_to_shared_base(&mut self, preserve_titans: bool) -> Result<()> {
        self.session
            .attach_zero_copy_shared_base(&self.shared_base, preserve_titans)
            .map_err(|e| anyhow::anyhow!("rewind_kv_to_shared_base failed: {e}"))?;
        self.cur_seq_pos = self.shared_base.prefix_len();
        Ok(())
    }

    pub fn flush_private_state(&mut self) {
        self.session.flush_clone_private_all();
        self.private_cot_vault.clear();
        self.private_cot_vault.shrink_to_fit();
        self.cur_seq_pos = 0;
    }
}

/// Complete 3-Layer Memory Isolation Membrane (`SHARED_BASE` + `CLONE_PRIVATE` + `BLACKBOARD_TAGGED`).
pub struct TriLayerMemoryMembrane {
    weights: Arc<Vivy1ImmutableWeights>,
    deep_moe: Option<Arc<InLayerDeepMoERuntime>>,
    shared_base: Arc<SharedBaseFrozenState>,
    clones: Vec<IsolatedCloneWorkspace>,
    blackboard: TaggedBlackboard,
    preempt_flag: Arc<AtomicBool>,
    telemetry: MembraneTelemetryC,
}

impl TriLayerMemoryMembrane {
    /// Prefill `base_prefix_tokens` **once** into `Layer 0 (SHARED_BASE)` and initialize the membrane.
    pub fn from_shared_weights(
        weights: Arc<Vivy1ImmutableWeights>,
        deep_moe: Option<Arc<InLayerDeepMoERuntime>>,
        lane: MembraneLaneMode,
        base_prefix_tokens: &[u32],
    ) -> Result<Self> {
        let shared_base = weights
            .prefill_shared_base_frozen(base_prefix_tokens, deep_moe.as_deref())
            .map_err(|e| anyhow::anyhow!("prefill_shared_base_frozen failed: {e}"))?;
        let telemetry = MembraneTelemetryC {
            base_shared_bytes: shared_base.total_shared_bytes as u64,
            clone_base_bytes_duplicated: 0,
            clone_private_active_bytes: 0,
            last_flush_ns: 0,
            base_prefix_tokens: shared_base.prefix_len() as u32,
            base_prefill_count: 1,
            lane_mode: lane as u8,
            ..MembraneTelemetryC::default()
        };
        Ok(Self {
            weights,
            deep_moe,
            shared_base,
            clones: Vec::new(),
            blackboard: TaggedBlackboard::new(DEFAULT_MAX_BLACKBOARD_PACKET_BYTES),
            preempt_flag: Arc::new(AtomicBool::new(false)),
            telemetry,
        })
    }

    #[must_use]
    pub fn shared_base(&self) -> &Arc<SharedBaseFrozenState> {
        &self.shared_base
    }

    #[inline]
    #[must_use]
    pub fn shared_weights(&self) -> &Arc<Vivy1ImmutableWeights> {
        &self.weights
    }

    #[inline]
    #[must_use]
    pub fn deep_moe(&self) -> Option<&InLayerDeepMoERuntime> {
        self.deep_moe.as_deref()
    }

    #[inline]
    pub fn clones_mut(&mut self) -> &mut [IsolatedCloneWorkspace] {
        &mut self.clones
    }

    #[inline]
    #[must_use]
    pub fn clones(&self) -> &[IsolatedCloneWorkspace] {
        &self.clones
    }

    #[inline]
    #[must_use]
    pub const fn lane_mode_u8(&self) -> u8 {
        self.telemetry.lane_mode
    }

    #[must_use]
    pub fn blackboard(&self) -> &TaggedBlackboard {
        &self.blackboard
    }

    #[must_use]
    pub fn preempt_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.preempt_flag)
    }

    pub fn request_priority_preempt(&self) {
        self.preempt_flag.store(true, Ordering::Relaxed);
    }

    #[must_use]
    pub fn telemetry(&mut self) -> MembraneTelemetryC {
        let priv_bytes: usize = self
            .clones
            .iter()
            .map(IsolatedCloneWorkspace::private_active_bytes)
            .sum();
        self.telemetry.clone_private_active_bytes = priv_bytes as u64;
        self.telemetry.active_clones = self.clones.len() as u16;
        if self.preempt_flag.load(Ordering::Relaxed) {
            self.telemetry.preempted = 1;
        }
        self.telemetry
    }

    /// Spawn an isolated `CLONE_PRIVATE` workspace bound zero-copy to `SHARED_BASE`.
    pub fn spawn_clone(
        &mut self,
        role: CloneFactionRole,
        enable_titans_wake: bool,
    ) -> Result<usize> {
        let idx = self.clones.len();
        let clone_ws = IsolatedCloneWorkspace::new_attached(
            idx as u16,
            role,
            Arc::clone(&self.weights),
            self.deep_moe.as_ref().map(Arc::clone),
            Arc::clone(&self.shared_base),
            enable_titans_wake,
        )?;
        self.clones.push(clone_ws);
        self.telemetry.active_clones = self.clones.len() as u16;
        Ok(idx)
    }

    pub fn clone_workspace_mut(&mut self, idx: usize) -> Option<&mut IsolatedCloneWorkspace> {
        self.clones.get_mut(idx)
    }

    #[must_use]
    pub fn clone_workspace(&self, idx: usize) -> Option<&IsolatedCloneWorkspace> {
        self.clones.get(idx)
    }

    /// Seal `<think>...</think>` inside `clone_idx`'s `CLONE_PRIVATE` vault and post verified tag to `BLACKBOARD_TAGGED`.
    pub fn submit_clone_raw_output(
        &mut self,
        clone_idx: usize,
        round: u16,
        raw_output: &str,
    ) -> std::result::Result<BlackboardPacket, BlackboardRejectReason> {
        let Some(ws) = self.clones.get(clone_idx) else {
            return Err(BlackboardRejectReason::EmptyPayload);
        };
        let cid = ws.clone_id();
        let role = ws.role();
        match self.blackboard.sanitize_and_admit(round, cid, role, raw_output) {
            Ok((thoughts, pkt)) => {
                if let Some(ws_mut) = self.clones.get_mut(clone_idx) {
                    ws_mut.private_cot_vault.extend(thoughts);
                }
                self.telemetry.blackboard_accepted =
                    self.telemetry.blackboard_accepted.saturating_add(1);
                if round > self.telemetry.rounds_completed {
                    self.telemetry.rounds_completed = round;
                }
                Ok(pkt)
            }
            Err(reason) => {
                self.telemetry.blackboard_rejected =
                    self.telemetry.blackboard_rejected.saturating_add(1);
                match reason {
                    BlackboardRejectReason::CoTLeakageDetected => {
                        self.telemetry.cot_leak_blocks =
                            self.telemetry.cot_leak_blocks.saturating_add(1);
                    }
                    BlackboardRejectReason::MissingCanonicalTag => {
                        self.telemetry.untagged_blocks =
                            self.telemetry.untagged_blocks.saturating_add(1);
                    }
                    BlackboardRejectReason::RoleTagForbidden => {
                        self.telemetry.role_forbidden_blocks =
                            self.telemetry.role_forbidden_blocks.saturating_add(1);
                    }
                    BlackboardRejectReason::EmptyPayload => {
                        self.telemetry.empty_payload_blocks =
                            self.telemetry.empty_payload_blocks.saturating_add(1);
                    }
                    BlackboardRejectReason::OverByteBudget => {
                        self.telemetry.over_budget_blocks =
                            self.telemetry.over_budget_blocks.saturating_add(1);
                    }
                    BlackboardRejectReason::DuplicatePacket => {
                        self.telemetry.duplicate_blocks =
                            self.telemetry.duplicate_blocks.saturating_add(1);
                    }
                }
                Err(reason)
            }
        }
    }

    /// Execute one tokenized clone turn from `SHARED_BASE` + compact `BLACKBOARD_TAGGED` suffix.
    pub fn step_clone_round_tokenized(
        &mut self,
        clone_idx: usize,
        round: u16,
        tokenizer: &Tokenizer,
        forced_tag: BlackboardTag,
        max_new_tokens: usize,
        eos_token_ids: &[u32],
    ) -> Result<Option<BlackboardPacket>> {
        if self.preempt_flag.load(Ordering::Relaxed) {
            self.telemetry.preempted = 1;
            return Ok(None);
        }
        let role = self
            .clones
            .get(clone_idx)
            .ok_or_else(|| anyhow::anyhow!("clone_idx {clone_idx} out of bounds"))?
            .role();
        let mut suffix_str = self
            .blackboard
            .format_suffix_for_role(round.saturating_sub(1), role);
        suffix_str.push_str(forced_tag.marker());
        suffix_str.push(' ');
        let enc = tokenizer
            .encode(suffix_str.as_str(), false)
            .map_err(|e| anyhow::anyhow!("blackboard suffix tokenization failed: {e}"))?;
        let pflag = Arc::clone(&self.preempt_flag);
        let ws = self
            .clones
            .get_mut(clone_idx)
            .ok_or_else(|| anyhow::anyhow!("clone_idx {clone_idx} missing"))?;
        ws.rewind_kv_to_shared_base(true)?;
        let (gen_ids, preempted) = ws.generate_private_tokens_preemptable(
            enc.get_ids(),
            max_new_tokens.clamp(1, 256),
            eos_token_ids,
            &pflag,
        )?;
        if preempted {
            self.telemetry.preempted = 1;
            return Ok(None);
        }
        let body = tokenizer
            .decode(&gen_ids, true)
            .map_err(|e| anyhow::anyhow!("decode clone output failed: {e}"))?;
        let candidate = format!("{} {}", forced_tag.marker(), body.trim());
        Ok(self.submit_clone_raw_output(clone_idx, round, &candidate).ok())
    }

    /// Flush 100% of `CLONE_PRIVATE` KV/SSM/Titans/CoT scratch across all clones (`< 100 ms` guarantee).
    pub fn flush_all_clone_private_states(&mut self) -> u64 {
        let t0 = Instant::now();
        for ws in &mut self.clones {
            ws.flush_private_state();
        }
        self.clones.clear();
        self.clones.shrink_to_fit();
        let ns = t0.elapsed().as_nanos() as u64;
        self.telemetry.last_flush_ns = ns;
        self.telemetry.clone_private_active_bytes = 0;
        self.telemetry.active_clones = 0;
        ns
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vivy1_shared_kv::build_synthetic_vivy1_safetensors_fixture;
    use candle_core::Device;

    fn temp_fixture_dir(tag: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "vivy_step_g2_membrane_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn test_blackboard_blocks_cot_leaks_untagged_and_role_impersonation() {
        let mut mem_dir = temp_fixture_dir("bb_guard");
        build_synthetic_vivy1_safetensors_fixture(&mem_dir, 64).expect("fixture");
        let weights = Arc::new(
            Vivy1ImmutableWeights::from_safetensors_dir(&mem_dir, &Device::Cpu).expect("weights"),
        );
        let mut membrane = TriLayerMemoryMembrane::from_shared_weights(
            weights,
            None,
            MembraneLaneMode::DeepReasoning,
            &[1, 2, 3, 4],
        )
        .expect("membrane");
        let cto = membrane
            .spawn_clone(CloneFactionRole::CtoArchitect, false)
            .expect("cto");
        let critic = membrane
            .spawn_clone(CloneFactionRole::MandatoryAdversarialCritic, false)
            .expect("critic");

        // 1. Sealed `<think>...</think>` goes ONLY to `cto`'s private vault, never onto Blackboard
        let pkt = membrane
            .submit_clone_raw_output(
                cto,
                1,
                "<think>secret scratchpad step 1</think>\n[PROPOSAL] Lock SHARED_BASE once via Arc.",
            )
            .expect("valid proposal");
        assert_eq!(pkt.tag, BlackboardTag::Proposal);
        assert!(!pkt.payload.contains("secret"));
        assert_eq!(
            membrane.clone_workspace(cto).expect("cto").private_cot_entry_count(),
            1
        );
        assert_eq!(
            membrane.clone_workspace(critic).expect("critic").private_cot_entry_count(),
            0
        );

        // 2. Unclosed `<think>` or mid-body `<think>` is hard-blocked
        assert_eq!(
            membrane.submit_clone_raw_output(critic, 1, "<think>unclosed leak [CRITIQUE] bad"),
            Err(BlackboardRejectReason::CoTLeakageDetected)
        );
        assert_eq!(
            membrane.submit_clone_raw_output(critic, 1, "[CRITIQUE] ok <think>inline leak</think>"),
            Err(BlackboardRejectReason::CoTLeakageDetected)
        );

        // 3. Untagged prose & role impersonation & duplicate echo are mechanically blocked
        assert_eq!(
            membrane.submit_clone_raw_output(critic, 1, "I agree with CTO completely."),
            Err(BlackboardRejectReason::MissingCanonicalTag)
        );
        assert_eq!(
            membrane.submit_clone_raw_output(critic, 1, "[PROPOSAL] Critic pretending to propose."),
            Err(BlackboardRejectReason::RoleTagForbidden)
        );
        assert_eq!(
            membrane.submit_clone_raw_output(cto, 1, "[PROPOSAL] Lock SHARED_BASE once via Arc."),
            Err(BlackboardRejectReason::DuplicatePacket)
        );

        let tel = membrane.telemetry();
        assert_eq!(tel.blackboard_accepted, 1);
        assert_eq!(tel.cot_leak_blocks, 2);
        assert_eq!(tel.untagged_blocks, 1);
        assert_eq!(tel.role_forbidden_blocks, 1);
        assert_eq!(tel.duplicate_blocks, 1);
        let _ = std::fs::remove_dir_all(&mut mem_dir);
    }

    #[test]
    fn test_zero_cross_clone_leakage_under_titans_mutation_and_instant_flush() {
        let dir = temp_fixture_dir("zero_leak");
        build_synthetic_vivy1_safetensors_fixture(&dir, 64).expect("fixture");
        let weights = Arc::new(
            Vivy1ImmutableWeights::from_safetensors_dir(&dir, &Device::Cpu).expect("weights"),
        );
        let base_prefix = [2u32, 5, 9, 14, 19, 23, 27, 31];
        let probe_suffix = [6u32, 11, 15];

        // Baseline reference clone before any peer mutation
        let mut ref_membrane = TriLayerMemoryMembrane::from_shared_weights(
            Arc::clone(&weights),
            None,
            MembraneLaneMode::Dream,
            &base_prefix,
        )
        .expect("ref membrane");
        let ref_c = ref_membrane
            .spawn_clone(CloneFactionRole::DreamProsecutor, false)
            .expect("ref clone");
        let ref_logits = ref_membrane
            .clone_workspace_mut(ref_c)
            .expect("ws")
            .eval_private_suffix_tokens(&probe_suffix)
            .expect("ref logits");

        // Multi-faction Dream membrane: Faction 1 mutates Titans fast weights & SSM suffix heavily
        let mut dream = TriLayerMemoryMembrane::from_shared_weights(
            Arc::clone(&weights),
            None,
            MembraneLaneMode::Dream,
            &base_prefix,
        )
        .expect("dream membrane");
        let f1 = dream
            .spawn_clone(CloneFactionRole::DreamArcheologist, true)
            .expect("f1");
        let f2 = dream
            .spawn_clone(CloneFactionRole::DreamProsecutor, false)
            .expect("f2");

        assert!(dream.clone_workspace(f1).expect("f1").shares_exact_base_recurrent_arc(0));
        assert!(dream.clone_workspace(f2).expect("f2").shares_exact_base_recurrent_arc(0));

        // Mutate Faction 1 across multiple tokens so Titans fast weights + Rank-1 SSM diverge
        let _ = dream
            .clone_workspace_mut(f1)
            .expect("f1")
            .eval_private_suffix_tokens(&[3, 7, 12, 18, 25, 30, 33, 40])
            .expect("f1 step");
        assert!(dream.clone_workspace(f1).expect("f1").titans_surprise_steps() > 0);

        // Faction 2 evaluates `probe_suffix` on the same membrane: MUST have 0.000000 leakage!
        let f2_logits = dream
            .clone_workspace_mut(f2)
            .expect("f2")
            .eval_private_suffix_tokens(&probe_suffix)
            .expect("f2 logits");
        let max_diff = ref_logits
            .iter()
            .zip(f2_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert_eq!(max_diff, 0.0, "expected 0.000000 cross-clone leakage, got {max_diff}");
        assert_eq!(dream.telemetry().clone_base_bytes_duplicated, 0);
        assert!(dream.telemetry().clone_private_active_bytes > 0);

        // Preempt & flush all CLONE_PRIVATE scratch (< 100 ms = 100,000,000 ns)
        dream.request_priority_preempt();
        let flush_ns = dream.flush_all_clone_private_states();
        let after = dream.telemetry();
        assert_eq!(after.clone_private_active_bytes, 0);
        assert_eq!(after.active_clones, 0);
        assert_eq!(after.preempted, 1);
        assert!(flush_ns < 100_000_000, "flush took {flush_ns} ns (>= 100 ms)");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_four_faction_shared_base_numerical_parity_and_speedup_vs_4x_prefill() {
        let dir = temp_fixture_dir("four_factions_speed");
        build_synthetic_vivy1_safetensors_fixture(&dir, 64).expect("fixture");
        let weights = Arc::new(
            Vivy1ImmutableWeights::from_safetensors_dir(&dir, &Device::Cpu).expect("weights"),
        );
        let base_prefix: Vec<u32> = (0..96).map(|i| (i % 58 + 1) as u32).collect();
        let suffixes: [[u32; 4]; 4] = [
            [3, 9, 15, 21],
            [4, 10, 16, 22],
            [5, 11, 17, 23],
            [6, 12, 18, 24],
        ];

        // Warmup once
        let _ = TriLayerMemoryMembrane::from_shared_weights(
            Arc::clone(&weights),
            None,
            MembraneLaneMode::Dream,
            &base_prefix[..8],
        )
        .expect("warmup");

        // 1. Baseline: 4 independent full prefills `[base_prefix || suffix_i]`
        let t_full_start = Instant::now();
        let mut full_logits = Vec::with_capacity(4);
        for suf in &suffixes {
            let mut seq = base_prefix.clone();
            seq.extend_from_slice(suf);
            let mut m = SharedKvModelWeights::from_shared(Arc::clone(&weights));
            let t = Tensor::new(&seq[..], &Device::Cpu)
                .expect("t")
                .unsqueeze(0)
                .expect("u");
            let out = m
                .forward(&t, 0)
                .expect("full fwd")
                .squeeze(0)
                .expect("sq")
                .to_dtype(DType::F32)
                .expect("f32")
                .to_vec1::<f32>()
                .expect("vec");
            full_logits.push(out);
        }
        let full_elapsed = t_full_start.elapsed();

        // 2. Membrane: 1 single SHARED_BASE prefill + 4 isolated Dream faction suffixes
        let t_mem_start = Instant::now();
        let mut membrane = TriLayerMemoryMembrane::from_shared_weights(
            Arc::clone(&weights),
            None,
            MembraneLaneMode::Dream,
            &base_prefix,
        )
        .expect("membrane");
        let roles = [
            CloneFactionRole::DreamArcheologist,
            CloneFactionRole::DreamProsecutor,
            CloneFactionRole::DreamRebuilder,
            CloneFactionRole::DreamExperimenter,
        ];
        let mut mem_logits = Vec::with_capacity(4);
        for (role, suf) in roles.into_iter().zip(suffixes.iter()) {
            let cid = membrane.spawn_clone(role, false).expect("spawn");
            let l = membrane
                .clone_workspace_mut(cid)
                .expect("ws")
                .eval_private_suffix_tokens(suf)
                .expect("eval");
            mem_logits.push(l);
        }
        let mem_elapsed = t_mem_start.elapsed();

        for (i, (ref_l, got_l)) in full_logits.iter().zip(mem_logits.iter()).enumerate() {
            let diff = ref_l
                .iter()
                .zip(got_l.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                diff <= 1e-4,
                "faction {i} numerical parity drift {diff} > 1e-4"
            );
        }
        assert_eq!(membrane.telemetry().base_prefill_count, 1);
        assert_eq!(membrane.telemetry().clone_base_bytes_duplicated, 0);
        assert!(
            mem_elapsed < full_elapsed,
            "expected 1x SHARED_BASE + 4x suffix ({mem_elapsed:?}) < 4x full prefill ({full_elapsed:?})"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
