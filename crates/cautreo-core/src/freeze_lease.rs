//! RAII `FreezeLease`, `HardwareEnvelope`, `ProtectedZoneKind`, and `ExecutionReceipt`
//! governing hardware-safe `32-bit Block Zero-Skipping` inside `cautreo-core`.

use serde::{Deserialize, Serialize};

/// Hardware-enforced spiking thresholds and memory envelope for a single execution lease.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HardwareEnvelope {
    pub ram_cap_bytes: usize,
    pub v_th_spiking: f32,
    pub sparse_cutoff: u32,
    pub allow_block32_skipping: bool,
    pub auto_thaw_on_non_finite: bool,
}

impl Default for HardwareEnvelope {
    fn default() -> Self {
        Self {
            ram_cap_bytes: 2 * 1024 * 1024 * 1024,
            v_th_spiking: 0.0,
            sparse_cutoff: 8,
            allow_block32_skipping: false,
            auto_thaw_on_non_finite: true,
        }
    }
}

impl HardwareEnvelope {
    #[must_use]
    pub fn from_env() -> Self {
        let v_th = std::env::var("VIVY_SPIKING_V_TH")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(0.0);
        let cutoff = std::env::var("VIVY_SPIKING_SPARSE_CUTOFF")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .map_or(8, |v| v.clamp(1, 31));
        Self {
            ram_cap_bytes: 2 * 1024 * 1024 * 1024,
            v_th_spiking: v_th,
            sparse_cutoff: cutoff,
            allow_block32_skipping: v_th > 0.0,
            auto_thaw_on_non_finite: true,
        }
    }
}

/// Protected architectural zones where skipping/pruning/freezing is strictly forbidden (`0%` collapse invariant).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ProtectedZoneKind {
    Norms,
    MoeRouterGates,
    EmbedTokens,
    LmHead,
}

impl ProtectedZoneKind {
    #[must_use]
    pub fn detect(tensor_name: &str) -> Option<Self> {
        let lower = tensor_name.to_ascii_lowercase();
        if lower.contains("embed_tokens") {
            return Some(Self::EmbedTokens);
        }
        if lower.contains("lm_head") {
            return Some(Self::LmHead);
        }
        if lower.contains(".mlp.gate.")
            || lower.ends_with(".mlp.gate")
            || lower.contains("shared_expert_gate")
        {
            return Some(Self::MoeRouterGates);
        }
        if lower.contains("norm") || lower.contains("layernorm") || lower.contains("hc_norm") {
            return Some(Self::Norms);
        }
        None
    }

    /// Returns `true` ONLY when skipping/freezing is permissible (`false` for all Protected Zones).
    #[must_use]
    pub fn can_skip_or_freeze_key(tensor_name: &str) -> bool {
        Self::detect(tensor_name).is_none()
    }
}

/// Execution accounting emitted when a [`FreezeLease`] commits or auto-thaws.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExecutionReceipt {
    pub layer_idx: usize,
    pub blocks_total: u64,
    pub blocks_skipped_zero: u64,
    pub blocks_sparse_tzcnt: u64,
    pub blocks_dense_avx512: u64,
    pub up_rows_skipped: u64,
    pub auto_thaw_triggered: bool,
    pub committed: bool,
}

/// Three-hook RAII guard (`Hook A`: pre-layer envelope check, `Hook B`: mid-layer block stats,
/// `Hook C`: post-layer commit or fail-closed `Auto-Thaw` on `Drop`/anomaly).
#[derive(Debug)]
pub struct FreezeLease {
    envelope: HardwareEnvelope,
    receipt: ExecutionReceipt,
}

impl FreezeLease {
    /// Hook A: acquire a lease for `layer_idx` after validating target zone & finite threshold.
    pub fn try_acquire(layer_idx: usize, target_tensor_key: &str, envelope: HardwareEnvelope) -> Option<Self> {
        if !ProtectedZoneKind::can_skip_or_freeze_key(target_tensor_key) {
            return None;
        }
        if !envelope.v_th_spiking.is_finite() || envelope.v_th_spiking < 0.0 {
            return None;
        }
        Some(Self {
            envelope,
            receipt: ExecutionReceipt {
                layer_idx,
                ..ExecutionReceipt::default()
            },
        })
    }

    #[inline]
    #[must_use]
    pub fn envelope(&self) -> HardwareEnvelope {
        self.envelope
    }

    /// Hook B: accumulate per-block spiking telemetry (`0`-skip, sparse `tzcnt`, dense `AVX-512`).
    #[inline]
    pub fn record_block_stats(
        &mut self,
        total_blocks: u64,
        skipped_zero: u64,
        sparse_tzcnt: u64,
        dense_avx512: u64,
        up_rows_skipped: u64,
    ) {
        self.receipt.blocks_total += total_blocks;
        self.receipt.blocks_skipped_zero += skipped_zero;
        self.receipt.blocks_sparse_tzcnt += sparse_tzcnt;
        self.receipt.blocks_dense_avx512 += dense_avx512;
        self.receipt.up_rows_skipped += up_rows_skipped;
    }

    /// Force an immediate Auto-Thaw on NaN/Inf or excessive drift (fail-closed fallback to dense).
    #[inline]
    pub fn trigger_auto_thaw(&mut self) -> ExecutionReceipt {
        self.receipt.auto_thaw_triggered = true;
        self.receipt.committed = false;
        self.receipt
    }

    /// Hook C: verify finite output slice and commit final receipt.
    pub fn commit_if_finite(mut self, output_slice: &[f32]) -> ExecutionReceipt {
        if self.envelope.auto_thaw_on_non_finite && !output_slice.iter().all(|v| v.is_finite()) {
            return self.trigger_auto_thaw();
        }
        self.receipt.committed = true;
        self.receipt
    }
}

impl Drop for FreezeLease {
    fn drop(&mut self) {
        if !self.receipt.committed {
            // Uncommitted drop auto-thaws defensively so no skipped state ever persists on unwind.
            self.receipt.auto_thaw_triggered = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_freeze_lease_protected_zones_and_raii_auto_thaw() {
        assert!(!ProtectedZoneKind::can_skip_or_freeze_key(
            "model.language_model.layers.3.mlp.gate.weight"
        ));
        assert!(!ProtectedZoneKind::can_skip_or_freeze_key(
            "model.language_model.layers.3.linear_attn.norm.weight"
        ));
        assert!(!ProtectedZoneKind::can_skip_or_freeze_key(
            "model.language_model.embed_tokens.weight"
        ));
        assert!(!ProtectedZoneKind::can_skip_or_freeze_key("lm_head.weight"));
        assert!(ProtectedZoneKind::can_skip_or_freeze_key(
            "model.language_model.layers.3.mlp.experts.42.up_proj.weight"
        ));

        let env = HardwareEnvelope {
            v_th_spiking: 1e-3,
            allow_block32_skipping: true,
            ..HardwareEnvelope::default()
        };
        assert!(
            FreezeLease::try_acquire(3, "model.language_model.layers.3.mlp.gate.weight", env)
                .is_none()
        );

        let mut lease = FreezeLease::try_acquire(
            3,
            "model.language_model.layers.3.mlp.experts.42.down_proj.weight",
            env,
        )
        .expect("expert matrix must acquire FreezeLease");
        lease.record_block_stats(20, 7, 5, 8, 224);
        let rc = lease.commit_if_finite(&[0.5, -1.2, 0.0]);
        assert!(rc.committed);
        assert!(!rc.auto_thaw_triggered);
        assert_eq!(rc.blocks_skipped_zero, 7);

        let lease_bad = FreezeLease::try_acquire(
            3,
            "model.language_model.layers.3.mlp.experts.42.down_proj.weight",
            env,
        )
        .unwrap();
        let rc_bad = lease_bad.commit_if_finite(&[0.5, f32::NAN]);
        assert!(!rc_bad.committed);
        assert!(rc_bad.auto_thaw_triggered);
    }
}
