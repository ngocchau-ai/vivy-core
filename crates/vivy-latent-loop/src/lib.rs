//! `vivy-latent-loop` — In-Layer ViVyCore Recurrent Depth Kernel & VM-11 Latent Critic.
//!
//! Implements the $t=0$ function-preserving `ZeroInitRecurrentBridge` ($\alpha = 0 \implies$
//! exact identity `h_out == h_l`), Modified Gram-Schmidt 4-stream orthogonalization, pairwise
//! phase interference $I_{ij}$, and recurrent `Vm11LatentCritic` early dampening/halt.

pub mod pace_and_watchdog;
pub mod reverse_auditor;
pub use pace_and_watchdog::{
    FourLoopWatchdog, PaceDeltaClass, ThreePaceGovernor, WatchdogLoopAction,
    WatchdogStepObservation, PACE_VECTOR_DIM,
};
pub use reverse_auditor::{
    AuditAlertCode, EvidenceItem, EvidenceLedger, ExecutionReceipt, NpsReverseAuditor,
    NpsSupervisionMode, OutcomeQualityReport, ReverseAuditInput, ReverseAuditVerdict,
    ReverseIntervention,
};

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use vivy_firewall::dot_f32_unrolled8;

pub const NUM_ORTHOGONAL_STREAMS: usize = 4;

/// Orthogonalize 4 modulation vectors via Modified Gram-Schmidt into unit basis vectors.
pub fn gram_schmidt_4_streams(raw: &[Vec<f32>; NUM_ORTHOGONAL_STREAMS]) -> Result<[Vec<f32>; NUM_ORTHOGONAL_STREAMS]> {
    let dim = raw[0].len();
    if dim == 0 {
        bail!("stream dimension must be > 0");
    }
    for (idx, s) in raw.iter().enumerate() {
        if s.len() != dim {
            bail!("stream {idx} length {} != {dim}", s.len());
        }
        if s.iter().any(|v| !v.is_finite()) {
            bail!("stream {idx} contains non-finite values");
        }
    }

    let mut basis: [Vec<f32>; NUM_ORTHOGONAL_STREAMS] = [
        raw[0].clone(),
        raw[1].clone(),
        raw[2].clone(),
        raw[3].clone(),
    ];

    for i in 0..NUM_ORTHOGONAL_STREAMS {
        for j in 0..i {
            let dot = dot_f32_unrolled8(&basis[i], &basis[j]);
            let mut left = std::mem::take(&mut basis[i]);
            for (v, &b) in left.iter_mut().zip(basis[j].iter()) {
                *v -= dot * b;
            }
            basis[i] = left;
        }
        let norm = dot_f32_unrolled8(&basis[i], &basis[i]).sqrt();
        if !norm.is_finite() || norm <= 1e-7 {
            bail!("stream {i} is linearly dependent (norm={norm})");
        }
        let inv = 1.0_f32 / norm;
        for v in &mut basis[i] {
            *v *= inv;
        }
    }

    Ok(basis)
}

/// Pairwise interference matrix $I_{ij} = \langle s_i, s_j \rangle = \cos\theta_{ij} \|s_i\|\|s_j\|$.
#[must_use]
pub fn phase_interference_matrix(streams: &[Vec<f32>; NUM_ORTHOGONAL_STREAMS]) -> [[f32; NUM_ORTHOGONAL_STREAMS]; NUM_ORTHOGONAL_STREAMS] {
    let mut mat = [[0.0_f32; NUM_ORTHOGONAL_STREAMS]; NUM_ORTHOGONAL_STREAMS];
    for i in 0..NUM_ORTHOGONAL_STREAMS {
        for j in i..NUM_ORTHOGONAL_STREAMS {
            let dot = dot_f32_unrolled8(&streams[i], &streams[j]);
            mat[i][j] = dot;
            mat[j][i] = dot;
        }
    }
    mat
}

/// Latent critic inspecting each recurrent thought state against falsified VM-11 directions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Vm11LatentCritic {
    pub trap_basis: Vec<Vec<f32>>,
    pub abort_collision_ratio: f32,
}

impl Vm11LatentCritic {
    #[must_use]
    pub fn evaluate_and_dampen(&self, state: &mut [f32]) -> (f32, bool) {
        if state.is_empty() || self.trap_basis.is_empty() {
            return (0.0, false);
        }
        let norm_sq = dot_f32_unrolled8(state, state);
        if !norm_sq.is_finite() || norm_sq <= 1e-12 {
            return (0.0, false);
        }
        let mut trap_energy = 0.0_f32;
        for trap in &self.trap_basis {
            if trap.len() != state.len() {
                continue;
            }
            let dot = dot_f32_unrolled8(state, trap);
            if dot.is_finite() {
                trap_energy += dot * dot;
                for (s, &u) in state.iter_mut().zip(trap.iter()) {
                    *s -= 0.875 * dot * u;
                }
            }
        }
        let ratio = (trap_energy / norm_sq).clamp(0.0, 1.0);
        let halted = ratio >= self.abort_collision_ratio.clamp(0.25, 0.99);
        (ratio, halted)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatentLoopReceipt {
    pub steps_executed: usize,
    pub halted_early: bool,
    pub max_vm11_collision_ratio: f32,
    pub interference_matrix: [[f32; NUM_ORTHOGONAL_STREAMS]; NUM_ORTHOGONAL_STREAMS],
}

/// Function-preserving recurrent latent bridge injected between frozen backbone layers.
///
/// At initialization (`alpha = 0.0`), `forward()` guarantees bit-for-bit identity (`output == h_l`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ZeroInitRecurrentBridge {
    pub dim: usize,
    pub alpha: f32,
    pub stream_basis: [Vec<f32>; NUM_ORTHOGONAL_STREAMS],
    pub critic: Vm11LatentCritic,
}

impl ZeroInitRecurrentBridge {
    /// Construct a `ZeroInitRecurrentBridge` initialized at exact $t=0$ identity (`alpha = 0.0`).
    pub fn new_zero_init(dim: usize) -> Result<Self> {
        if dim < NUM_ORTHOGONAL_STREAMS {
            bail!("dim must be >= {NUM_ORTHOGONAL_STREAMS}, got {dim}");
        }
        let mut raw: [Vec<f32>; NUM_ORTHOGONAL_STREAMS] = [
            vec![0.0; dim],
            vec![0.0; dim],
            vec![0.0; dim],
            vec![0.0; dim],
        ];
        for (k, row) in raw.iter_mut().enumerate() {
            row[k] = 1.0;
        }
        let stream_basis = gram_schmidt_4_streams(&raw)?;
        Ok(Self {
            dim,
            alpha: 0.0,
            stream_basis,
            critic: Vm11LatentCritic {
                trap_basis: Vec::new(),
                abort_collision_ratio: 0.85,
            },
        })
    }

    #[must_use]
    pub fn from_basis(
        stream_basis: [Vec<f32>; NUM_ORTHOGONAL_STREAMS],
        alpha: f32,
        critic: Vm11LatentCritic,
    ) -> Self {
        let dim = stream_basis[0].len();
        Self {
            dim,
            alpha,
            stream_basis,
            critic,
        }
    }

    /// Execute `recurrent_steps` (`R`) latent refinement iterations and blend via `h + self.alpha * delta`.
    pub fn forward(&self, h_l: &[f32], recurrent_steps: usize) -> Result<(Vec<f32>, LatentLoopReceipt)> {
        self.forward_with_alpha(h_l, self.alpha, recurrent_steps)
    }

    /// Execute `recurrent_steps` (`R`) latent refinement iterations using an explicit session `alpha`
    /// without cloning the shared orthonormal basis vectors (`alpha == 0.0` guarantees bit-for-bit identity).
    pub fn forward_with_alpha(
        &self,
        h_l: &[f32],
        alpha: f32,
        recurrent_steps: usize,
    ) -> Result<(Vec<f32>, LatentLoopReceipt)> {
        if h_l.len() != self.dim {
            bail!("hidden_state dim {} != bridge dim {}", h_l.len(), self.dim);
        }
        if !alpha.is_finite() {
            bail!("non-finite alpha={alpha}");
        }

        let r_steps = recurrent_steps.max(1);
        let mut state = h_l.to_vec();
        let mut max_vm11_collision_ratio = 0.0_f32;
        let mut halted_early = false;
        let mut steps_executed = 0usize;

        let mut last_streams: [Vec<f32>; NUM_ORTHOGONAL_STREAMS] = [
            vec![0.0; self.dim],
            vec![0.0; self.dim],
            vec![0.0; self.dim],
            vec![0.0; self.dim],
        ];

        for _step in 0..r_steps {
            steps_executed += 1;
            let mut h_parallel = vec![0.0_f32; self.dim];
            let mut mixed = vec![0.0_f32; self.dim];
            for (basis_row, last_stream) in self.stream_basis.iter().zip(last_streams.iter_mut()) {
                let coeff = dot_f32_unrolled8(&state, basis_row);
                let act = coeff / (1.0 + (-coeff).exp()); // SiLU gate on orthogonal component
                for (((&b_val, par_slot), out_slot), last_slot) in basis_row
                    .iter()
                    .zip(h_parallel.iter_mut())
                    .zip(mixed.iter_mut())
                    .zip(last_stream.iter_mut())
                {
                    *par_slot += coeff * b_val;
                    let contrib = act * b_val;
                    *last_slot = contrib;
                    *out_slot += contrib;
                }
            }
            // Update ONLY the 4-stream subspace (`h_parallel -> 0.75 * h_parallel + 0.25 * mixed`)
            // so orthogonal dimensions `h_perp = s - h_parallel` keep 100% amplitude across R steps.
            for ((s, &hp), &m) in state.iter_mut().zip(h_parallel.iter()).zip(mixed.iter()) {
                *s = (*s - hp) + (0.75 * hp + 0.25 * m);
            }
            let (collision, halt) = self.critic.evaluate_and_dampen(&mut state);
            if collision > max_vm11_collision_ratio {
                max_vm11_collision_ratio = collision;
            }
            if halt {
                halted_early = true;
                break;
            }
        }

        let interference_matrix = phase_interference_matrix(&last_streams);

        // Preserve bit-for-bit identity at alpha == 0.0 (t=0 surgical anchor guarantee)
        if alpha == 0.0 {
            return Ok((
                h_l.to_vec(),
                LatentLoopReceipt {
                    steps_executed,
                    halted_early,
                    max_vm11_collision_ratio,
                    interference_matrix,
                },
            ));
        }

        let mut h_out = Vec::with_capacity(self.dim);
        for (&orig, &lat) in h_l.iter().zip(state.iter()) {
            h_out.push(orig + alpha * (lat - orig));
        }
        Ok((
            h_out,
            LatentLoopReceipt {
                steps_executed,
                halted_early,
                max_vm11_collision_ratio,
                interference_matrix,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zero_init_alpha_zero_is_exact_identity() {
        let bridge = ZeroInitRecurrentBridge::new_zero_init(64).expect("bridge");
        let h_in: Vec<f32> = (0..64).map(|i| (i as f32) * 0.125 - 2.0).collect();
        let (h_out, receipt) = bridge.forward(&h_in, 4).expect("forward");
        assert_eq!(receipt.steps_executed, 4);
        assert_eq!(h_out, h_in, "alpha=0 must guarantee bit-for-bit identity");
    }

    #[test]
    fn test_gram_schmidt_4_streams_orthonormality() {
        let raw = [
            vec![1.0, 1.0, 0.0, 0.0, 0.2, 0.1, 0.0, 0.0],
            vec![1.0, 2.0, 1.0, 0.0, 0.0, 0.3, 0.2, 0.0],
            vec![0.0, 1.0, 2.0, 1.0, 0.1, 0.0, 0.4, 0.1],
            vec![0.0, 0.0, 1.0, 3.0, 0.2, 0.1, 0.0, 0.5],
        ];
        let ortho = gram_schmidt_4_streams(&raw).expect("gram_schmidt");
        for i in 0..4 {
            for j in 0..4 {
                let dot = dot_f32_unrolled8(&ortho[i], &ortho[j]);
                if i == j {
                    assert!((dot - 1.0).abs() < 1e-5, "norm[{i}]={dot}");
                } else {
                    assert!(dot.abs() < 1e-5, "ortho[{i},{j}]={dot}");
                }
            }
        }
    }

    #[test]
    fn test_recurrent_depth_r4_nonzero_alpha_and_interference() {
        let mut bridge = ZeroInitRecurrentBridge::new_zero_init(16).expect("bridge");
        bridge.alpha = 0.25;
        let mut h_in = vec![0.5_f32; 16];
        h_in[0] = 2.0;
        let (h_r1, rec_1) = bridge.forward(&h_in, 1).expect("r1");
        let (h_r4, rec_4) = bridge.forward(&h_in, 4).expect("r4");
        assert_eq!(rec_1.steps_executed, 1);
        assert_eq!(rec_4.steps_executed, 4);
        assert_ne!(h_r4, h_in);
        assert_ne!(h_r4, h_r1);
        for row in rec_4.interference_matrix {
            for val in row {
                assert!(val.is_finite());
            }
        }
    }

    #[test]
    fn test_vm11_latent_critic_halts_and_dampens_trap_direction() {
        let mut bridge = ZeroInitRecurrentBridge::new_zero_init(16).expect("bridge");
        let mut trap = vec![0.0_f32; 16];
        trap[0] = 1.0;
        bridge.critic = Vm11LatentCritic {
            trap_basis: vec![trap],
            abort_collision_ratio: 0.70,
        };
        bridge.alpha = 0.5;
        let mut h_trap = vec![0.0_f32; 16];
        h_trap[0] = 10.0;
        let (_, receipt) = bridge.forward(&h_trap, 4).expect("forward");
        assert!(receipt.halted_early);
        assert!(receipt.max_vm11_collision_ratio >= 0.70);
    }

    #[test]
    fn test_orthogonal_subspace_preserved_without_decay_across_r4() {
        let mut bridge = ZeroInitRecurrentBridge::new_zero_init(64).expect("bridge");
        bridge.alpha = 1.0;
        let mut h_in = vec![0.0_f32; 64];
        // Active stream dims [0..4] + orthogonal dims [4..64]
        for (i, slot) in h_in.iter_mut().enumerate() {
            *slot = if i < 4 { 1.5 } else { ((i as f32) * 0.27).sin() * 2.0 };
        }
        let (h_out, receipt) = bridge.forward(&h_in, 4).expect("forward");
        assert_eq!(receipt.steps_executed, 4);
        let max_orth_diff = h_in[4..]
            .iter()
            .zip(h_out[4..].iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_orth_diff < 1e-5,
            "Orthogonal dimensions must not decay over R=4 steps, got max_diff={max_orth_diff}"
        );
    }
}
