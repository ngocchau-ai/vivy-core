//! 3-Pace Environmental Governor & 4-Loop Mechanical Watchdog (`Spec 07` §2.3.1 & §4.1).
//!
//! Pure deterministic `< 1 ms` numerical control with `0` LLM calls:
//! - **3 Pace Layers:**
//!   1. `Layer 1 (InvariantLaw)`: Immutable base weights compiled once.
//!   2. `Layer 2 (EpochOverlay)`: Parameterized weights with `TTL` + `DirtyFlag` auto-revert to Layer 1.
//!   3. `Layer 3 (ChaoticShockReflex)`: Classifies `Delta = Now - Last_Seen` into `ExpectedDrift` (`0` LLM call),
//!      `ThresholdCrossed` (wake strategic brain on dirty slice), or `ChaoticShock` (immediate safe reflex).
//! - **4-Loop Mechanical Watchdog:**
//!   1. `Timeout / Token Cap` -> `PreemptToLastKnownGood`
//!   2. `Thrashing (A <-> B)` -> `HysteresisCooldownLock`
//!   3. `Duplicate Rejected Proposal` -> `SafeBanditPerturbationReject`
//!   4. `Negative Drift` -> `CleanSlateContextReset`

use serde::{Deserialize, Serialize};

pub const PACE_VECTOR_DIM: usize = 8;

/// Classification of `Delta = Now - Last_Seen` across the 3 Pace Layers (`Spec 07` §1.2 & §2.3.1).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PaceDeltaClass {
    /// Silent numeric update (`0` LLM calls).
    ExpectedDrift = 0,
    /// Assumption dirty or bounded threshold crossed -> wake strategic brain with delta slice.
    ThresholdCrossed = 1,
    /// Sudden anomaly -> execute `< 1 ms` safe reflex clamp + escalate emergency slice.
    ChaoticShock = 2,
}

/// 3-Pace Environmental Governor (`Invariant Law + TTL Epoch Overlay + Chaotic Shock Reflex`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ThreePaceGovernor {
    invariant_base_weights: [f32; PACE_VECTOR_DIM],
    epoch_overlay_weights: Option<[f32; PACE_VECTOR_DIM]>,
    epoch_ttl_ticks: u32,
    assumption_dirty: bool,
    last_seen_state: [f32; PACE_VECTOR_DIM],
    has_last_seen: bool,
    drift_threshold: f32,
    shock_threshold: f32,
}

impl ThreePaceGovernor {
    #[must_use]
    pub fn new(
        invariant_base_weights: [f32; PACE_VECTOR_DIM],
        drift_threshold: f32,
        shock_threshold: f32,
    ) -> Self {
        let dt = if drift_threshold.is_finite() && drift_threshold > 0.0 {
            drift_threshold
        } else {
            0.15
        };
        let st = if shock_threshold.is_finite() && shock_threshold > dt {
            shock_threshold
        } else {
            dt * 4.0
        };
        Self {
            invariant_base_weights,
            epoch_overlay_weights: None,
            epoch_ttl_ticks: 0,
            assumption_dirty: false,
            last_seen_state: [0.0; PACE_VECTOR_DIM],
            has_last_seen: false,
            drift_threshold: dt,
            shock_threshold: st,
        }
    }

    /// Install a temporary Layer-2 parameterized objective overlay bounded by `ttl_ticks`.
    pub fn install_epoch_overlay(&mut self, weights: [f32; PACE_VECTOR_DIM], ttl_ticks: u32) {
        if ttl_ticks == 0 || weights.iter().any(|v| !v.is_finite()) {
            self.epoch_overlay_weights = None;
            self.epoch_ttl_ticks = 0;
            return;
        }
        self.epoch_overlay_weights = Some(weights);
        self.epoch_ttl_ticks = ttl_ticks;
        self.assumption_dirty = false;
    }

    pub fn mark_assumption_dirty(&mut self) {
        self.assumption_dirty = true;
        self.epoch_overlay_weights = None;
        self.epoch_ttl_ticks = 0;
    }

    #[must_use]
    pub fn active_weights(&self) -> [f32; PACE_VECTOR_DIM] {
        if self.assumption_dirty || self.epoch_ttl_ticks == 0 {
            self.invariant_base_weights
        } else {
            self.epoch_overlay_weights
                .unwrap_or(self.invariant_base_weights)
        }
    }

    /// Step one tick: decrements Layer-2 `TTL` (auto-reverting on expiry) and classifies `Now - Last_Seen`.
    pub fn observe_tick(&mut self, now_state: &[f32; PACE_VECTOR_DIM]) -> (PaceDeltaClass, f32) {
        if self.epoch_ttl_ticks > 0 {
            self.epoch_ttl_ticks -= 1;
            if self.epoch_ttl_ticks == 0 {
                self.epoch_overlay_weights = None;
            }
        }
        if now_state.iter().any(|v| !v.is_finite()) {
            self.mark_assumption_dirty();
            return (PaceDeltaClass::ChaoticShock, f32::INFINITY);
        }
        if !self.has_last_seen {
            self.last_seen_state = *now_state;
            self.has_last_seen = true;
            return (PaceDeltaClass::ExpectedDrift, 0.0);
        }

        let mut max_abs_delta = 0.0_f32;
        for (&cur, &prev) in now_state.iter().zip(self.last_seen_state.iter()) {
            let d = (cur - prev).abs();
            if d > max_abs_delta {
                max_abs_delta = d;
            }
        }
        self.last_seen_state = *now_state;

        if max_abs_delta >= self.shock_threshold {
            self.mark_assumption_dirty();
            (PaceDeltaClass::ChaoticShock, max_abs_delta)
        } else if self.assumption_dirty || max_abs_delta >= self.drift_threshold {
            self.assumption_dirty = false;
            (PaceDeltaClass::ThresholdCrossed, max_abs_delta)
        } else {
            (PaceDeltaClass::ExpectedDrift, max_abs_delta)
        }
    }
}

/// Immediate `< 1 ms` mechanical action returned by [`FourLoopWatchdog`] (`Spec 07` §4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WatchdogLoopAction {
    HealthyContinue,
    /// 1. `Timeout / Token Cap` -> halt hung loop & fall back to Last-Known-Good policy.
    PreemptToLastKnownGood,
    /// 2. `Thrashing (A <-> B)` -> freeze policy edits for `cooldown_cycles` ticks.
    HysteresisCooldownLock { cooldown_cycles: u16 },
    /// 3. `Duplicate Rejected Proposal` -> reject at gate & emit deterministic perturbation seed.
    SafeBanditPerturbationReject { perturb_seed: u64 },
    /// 4. `Negative Drift` -> flush contaminated draft context & reload clean state + deadend list.
    CleanSlateContextReset,
}

#[derive(Debug, Clone, Copy)]
pub struct WatchdogStepObservation<'a> {
    pub elapsed_ms: u64,
    pub tokens_used: u32,
    pub proposal_hash: u64,
    pub env_state_hash: u64,
    pub latest_score_milli: i64,
    pub deadend_hashes: &'a [u64],
}

/// Deterministic 4-Loop Mechanical Watchdog (`Spec 07` §4.1).
#[derive(Debug, Clone)]
pub struct FourLoopWatchdog {
    step_timeout_ms: u64,
    step_token_cap: u32,
    cooldown_lock_cycles: u16,
    active_cooldown_remaining: u16,
    max_consecutive_score_drops: u8,
    consecutive_score_drops: u8,
    last_score_milli: Option<i64>,
    recent_proposals: [(u64, u64); 2], // [(proposal_hash, env_state_hash); 2]
    recent_len: u8,
}

impl FourLoopWatchdog {
    #[must_use]
    pub fn new(
        step_timeout_ms: u64,
        step_token_cap: u32,
        cooldown_lock_cycles: u16,
        max_consecutive_score_drops: u8,
    ) -> Self {
        Self {
            step_timeout_ms: step_timeout_ms.max(10),
            step_token_cap: step_token_cap.max(16),
            cooldown_lock_cycles: cooldown_lock_cycles.max(1),
            active_cooldown_remaining: 0,
            max_consecutive_score_drops: max_consecutive_score_drops.clamp(2, 16),
            consecutive_score_drops: 0,
            last_score_milli: None,
            recent_proposals: [(0, 0); 2],
            recent_len: 0,
        }
    }

    #[must_use]
    pub const fn cooldown_remaining(&self) -> u16 {
        self.active_cooldown_remaining
    }

    pub fn inspect_step(&mut self, obs: WatchdogStepObservation<'_>) -> WatchdogLoopAction {
        if self.active_cooldown_remaining > 0 {
            self.active_cooldown_remaining -= 1;
        }

        // Sign 1: Timeout or Token Cap exceeded -> Preempt + Last-Known-Good
        if obs.elapsed_ms > self.step_timeout_ms || obs.tokens_used > self.step_token_cap {
            return WatchdogLoopAction::PreemptToLastKnownGood;
        }

        // Sign 3: Proposal matches a known DeadendRecord -> Safe Bandit Perturbation
        if obs.deadend_hashes.contains(&obs.proposal_hash) {
            let seed = obs.proposal_hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ obs.env_state_hash;
            return WatchdogLoopAction::SafeBanditPerturbationReject { perturb_seed: seed };
        }

        // Sign 2: Thrashing `A -> B -> A` while `env_state_hash` is unchanged -> Hysteresis Cooldown Lock
        if self.recent_len == 2 {
            let (p_prev2, env_prev2) = self.recent_proposals[0];
            let (p_prev1, env_prev1) = self.recent_proposals[1];
            if p_prev2 == obs.proposal_hash
                && p_prev1 != obs.proposal_hash
                && env_prev2 == obs.env_state_hash
                && env_prev1 == obs.env_state_hash
            {
                self.active_cooldown_remaining = self.cooldown_lock_cycles;
                return WatchdogLoopAction::HysteresisCooldownLock {
                    cooldown_cycles: self.cooldown_lock_cycles,
                };
            }
            self.recent_proposals[0] = self.recent_proposals[1];
            self.recent_proposals[1] = (obs.proposal_hash, obs.env_state_hash);
        } else {
            self.recent_proposals[self.recent_len as usize] =
                (obs.proposal_hash, obs.env_state_hash);
            self.recent_len += 1;
        }

        // Sign 4: Consecutive Negative Drift across `k` self-edits -> Clean-Slate Reset
        if let Some(prev_sc) = self.last_score_milli {
            if obs.latest_score_milli < prev_sc {
                self.consecutive_score_drops = self.consecutive_score_drops.saturating_add(1);
                if self.consecutive_score_drops >= self.max_consecutive_score_drops {
                    self.consecutive_score_drops = 0;
                    self.last_score_milli = Some(obs.latest_score_milli);
                    return WatchdogLoopAction::CleanSlateContextReset;
                }
            } else {
                self.consecutive_score_drops = 0;
            }
        }
        self.last_score_milli = Some(obs.latest_score_milli);

        WatchdogLoopAction::HealthyContinue
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_three_pace_governor_ttl_expiry_expected_drift_and_shock_reflex() {
        let base = [1.0_f32; PACE_VECTOR_DIM];
        let mut gov = ThreePaceGovernor::new(base, 0.20, 1.00);
        gov.install_epoch_overlay([2.0_f32; PACE_VECTOR_DIM], 2);
        assert_eq!(gov.active_weights(), [2.0_f32; PACE_VECTOR_DIM]);

        let (c0, _) = gov.observe_tick(&[0.5; PACE_VECTOR_DIM]);
        assert_eq!(c0, PaceDeltaClass::ExpectedDrift);
        // Second tick expires TTL -> auto-reverts to Layer 1 invariant base weights!
        let (c1, _) = gov.observe_tick(&[0.55; PACE_VECTOR_DIM]);
        assert_eq!(c1, PaceDeltaClass::ExpectedDrift);
        assert_eq!(gov.active_weights(), base);

        let (c2, _) = gov.observe_tick(&[0.85; PACE_VECTOR_DIM]);
        assert_eq!(c2, PaceDeltaClass::ThresholdCrossed);

        gov.install_epoch_overlay([3.0_f32; PACE_VECTOR_DIM], 10);
        let (c3, _) = gov.observe_tick(&[5.0; PACE_VECTOR_DIM]);
        assert_eq!(c3, PaceDeltaClass::ChaoticShock);
        assert_eq!(gov.active_weights(), base);
    }

    #[test]
    fn test_four_loop_watchdog_catches_all_four_mechanical_pathologies() {
        let mut wd = FourLoopWatchdog::new(1_000, 512, 4, 3);
        let deadends = [0xDEAD_BEEF_u64];

        // 1. Timeout / Token Cap
        assert_eq!(
            wd.inspect_step(WatchdogStepObservation {
                elapsed_ms: 1_500,
                tokens_used: 100,
                proposal_hash: 1,
                env_state_hash: 10,
                latest_score_milli: 100,
                deadend_hashes: &deadends,
            }),
            WatchdogLoopAction::PreemptToLastKnownGood
        );

        // 3. Deadend collision
        assert!(matches!(
            wd.inspect_step(WatchdogStepObservation {
                elapsed_ms: 50,
                tokens_used: 64,
                proposal_hash: 0xDEAD_BEEF,
                env_state_hash: 10,
                latest_score_milli: 100,
                deadend_hashes: &deadends,
            }),
            WatchdogLoopAction::SafeBanditPerturbationReject { .. }
        ));

        // 2. Thrashing A -> B -> A under identical env_state_hash
        assert_eq!(
            wd.inspect_step(WatchdogStepObservation {
                elapsed_ms: 50,
                tokens_used: 64,
                proposal_hash: 0xAA,
                env_state_hash: 77,
                latest_score_milli: 1_000,
                deadend_hashes: &deadends,
            }),
            WatchdogLoopAction::HealthyContinue
        );
        assert_eq!(
            wd.inspect_step(WatchdogStepObservation {
                elapsed_ms: 50,
                tokens_used: 64,
                proposal_hash: 0xBB,
                env_state_hash: 77,
                latest_score_milli: 990,
                deadend_hashes: &deadends,
            }),
            WatchdogLoopAction::HealthyContinue
        );
        assert_eq!(
            wd.inspect_step(WatchdogStepObservation {
                elapsed_ms: 50,
                tokens_used: 64,
                proposal_hash: 0xAA,
                env_state_hash: 77,
                latest_score_milli: 980,
                deadend_hashes: &deadends,
            }),
            WatchdogLoopAction::HysteresisCooldownLock { cooldown_cycles: 4 }
        );

        // 4. Negative Drift (3 consecutive drops on distinct proposals)
        let _ = wd.inspect_step(WatchdogStepObservation {
            elapsed_ms: 50,
            tokens_used: 64,
            proposal_hash: 0xCC,
            env_state_hash: 88,
            latest_score_milli: 900,
            deadend_hashes: &deadends,
        });
        assert_eq!(
            wd.inspect_step(WatchdogStepObservation {
                elapsed_ms: 50,
                tokens_used: 64,
                proposal_hash: 0xDD,
                env_state_hash: 89,
                latest_score_milli: 850,
                deadend_hashes: &deadends,
            }),
            WatchdogLoopAction::CleanSlateContextReset
        );
    }
}
