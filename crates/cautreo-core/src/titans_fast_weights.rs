//! Wake-Phase `Titans` Surprise-Gated Fast-Weight Adapter (`r = 32`, `UMAC-07`).
//!
//! Pure Rust + `AVX-512F/FMA` online low-rank memory adapter (`y = x + scale * B (A x)`)
//! with `$t = 0$` bit-exact identity (`B = 0`), analytical rank-1 Frobenius gradient clipping,
//! momentum + forget-decay updates, and fail-closed `NaN / Inf` state reset.

use std::sync::{Arc, OnceLock};

use serde::{Deserialize, Serialize};

pub const DEFAULT_TITANS_D_MODEL: u32 = 2_560;
pub const DEFAULT_TITANS_RANK: u32 = 32;
pub const DEFAULT_TITANS_SEED: u64 = 0x5649_5659_5449_5431;
pub const DEFAULT_TITANS_ANCHOR_LAYERS: [usize; 3] = [12, 24, 36];

/// Fixed `#[repr(C)]` configuration for Wake-Phase `Titans` fast weights (`Zero-JSON Hot-Path`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TitansWakeConfigC {
    pub d_model: u32,
    pub rank: u32,
    pub lr: f32,
    pub momentum: f32,
    pub forget_decay: f32,
    pub grad_clip_norm: f32,
    pub min_surprise_gate: f32,
    pub residual_scale: f32,
}

impl Default for TitansWakeConfigC {
    fn default() -> Self {
        Self {
            d_model: DEFAULT_TITANS_D_MODEL,
            rank: DEFAULT_TITANS_RANK,
            lr: 0.08,
            momentum: 0.90,
            forget_decay: 0.005,
            grad_clip_norm: 1.0,
            min_surprise_gate: 0.05,
            residual_scale: 0.25,
        }
    }
}

/// Fixed `#[repr(C)]` step receipt returned by [`TitansFastWeightAdapter::wake_surprise_step`].
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct TitansStepReceiptC {
    pub surprise_loss: f32,
    pub grad_frobenius_norm: f32,
    pub effective_step_scale: f32,
    pub fast_b_frobenius_norm: f32,
    pub updated: u8,
    pub reset_on_non_finite: u8,
    pub avx512_used: u8,
    pub reserved: u8,
}

/// Per-session telemetry aggregated across anchor layers `[12, 24, 36]`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TitansSessionTelemetry {
    pub wake_enabled: bool,
    pub total_surprise_steps: u64,
    pub non_finite_resets: u64,
    pub first_surprise_loss: Option<f32>,
    pub last_surprise_loss: Option<f32>,
    pub max_fast_b_norm: f32,
}

#[inline]
fn splitmix64_next(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let unit = (z >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
    unit * 2.0 - 1.0
}

/// Build a deterministic row-orthonormal projection matrix `A` (`[rank, d_model]`, `A A^T = I_r`).
#[must_use]
pub fn build_orthonormal_proj_a(d_model: usize, rank: usize, seed: u64) -> Arc<[f32]> {
    let eff_d = d_model.max(1);
    let eff_r = rank.clamp(1, eff_d);
    let mut rng = seed;
    let mut rows_f64 = vec![0.0_f64; eff_r * eff_d];
    for r in 0..eff_r {
        let row_offset = r * eff_d;
        for c in 0..eff_d {
            rows_f64[row_offset + c] = splitmix64_next(&mut rng);
        }
        for prev in 0..r {
            let prev_off = prev * eff_d;
            let mut dot = 0.0_f64;
            for c in 0..eff_d {
                dot += rows_f64[prev_off + c] * rows_f64[row_offset + c];
            }
            for c in 0..eff_d {
                rows_f64[row_offset + c] -= dot * rows_f64[prev_off + c];
            }
        }
        let mut norm_sq = 0.0_f64;
        for c in 0..eff_d {
            let v = rows_f64[row_offset + c];
            norm_sq += v * v;
        }
        let inv_norm = if norm_sq > 1e-24 {
            1.0 / norm_sq.sqrt()
        } else {
            0.0
        };
        for c in 0..eff_d {
            rows_f64[row_offset + c] *= inv_norm;
        }
    }
    let out: Vec<f32> = rows_f64.into_iter().map(|v| v as f32).collect();
    Arc::from(out.into_boxed_slice())
}

fn canonical_proj_a_2560_r32() -> Arc<[f32]> {
    static CANONICAL_A: OnceLock<Arc<[f32]>> = OnceLock::new();
    Arc::clone(CANONICAL_A.get_or_init(|| {
        build_orthonormal_proj_a(
            DEFAULT_TITANS_D_MODEL as usize,
            DEFAULT_TITANS_RANK as usize,
            DEFAULT_TITANS_SEED,
        )
    }))
}

#[inline]
fn all_finite(slice: &[f32]) -> bool {
    slice.iter().all(|v| v.is_finite())
}

pub fn project_z_scalar(proj_a: &[f32], x: &[f32], d_model: usize, rank: usize, z_out: &mut [f32]) {
    for (r, z_slot) in z_out.iter_mut().enumerate().take(rank) {
        let row = &proj_a[r * d_model..(r + 1) * d_model];
        let mut acc = 0.0_f32;
        for (&a, &xv) in row.iter().zip(x.iter()) {
            acc += a * xv;
        }
        *z_slot = acc;
    }
}

pub fn apply_fast_b_colmajor_scalar(
    fast_b: &[f32],
    z: &[f32],
    d_model: usize,
    rank: usize,
    out_delta: &mut [f32],
) {
    out_delta[..d_model].fill(0.0);
    for (r, &zv) in z.iter().enumerate().take(rank) {
        if zv == 0.0 {
            continue;
        }
        let col = &fast_b[r * d_model..(r + 1) * d_model];
        for (dst, &bv) in out_delta[..d_model].iter_mut().zip(col.iter()) {
            *dst = bv.mul_add(zv, *dst);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn fused_update_b_colmajor_scalar(
    fast_b: &mut [f32],
    momentum_b: &mut [f32],
    err: &[f32],
    z: &[f32],
    d_model: usize,
    rank: usize,
    momentum: f32,
    retain: f32,
    eff_scale: f32,
) -> f32 {
    let mut norm_sq = 0.0_f32;
    for (r, &zv) in z.iter().enumerate().take(rank) {
        let neg_step_z = -eff_scale * zv;
        let b_col = &mut fast_b[r * d_model..(r + 1) * d_model];
        let m_col = &mut momentum_b[r * d_model..(r + 1) * d_model];
        for i in 0..d_model {
            let m_new = err[i].mul_add(neg_step_z, momentum * m_col[i]);
            let b_new = b_col[i].mul_add(retain, m_new);
            m_col[i] = m_new;
            b_col[i] = b_new;
            norm_sq = b_new.mul_add(b_new, norm_sq);
        }
    }
    norm_sq
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn project_z_avx512(
    proj_a: &[f32],
    x: &[f32],
    d_model: usize,
    rank: usize,
    z_out: &mut [f32],
) {
    use std::arch::x86_64::*;
    let chunks16 = d_model / 16;
    let rem_start = chunks16 * 16;
    let x_ptr = x.as_ptr();
    for (r, z_slot) in z_out.iter_mut().enumerate().take(rank) {
        let row_ptr = proj_a.as_ptr().add(r * d_model);
        let mut acc_v = _mm512_setzero_ps();
        for c in 0..chunks16 {
            let off = c * 16;
            let av = _mm512_loadu_ps(row_ptr.add(off));
            let xv = _mm512_loadu_ps(x_ptr.add(off));
            acc_v = _mm512_fmadd_ps(av, xv, acc_v);
        }
        let mut acc = _mm512_reduce_add_ps(acc_v);
        for i in rem_start..d_model {
            acc += *row_ptr.add(i) * *x_ptr.add(i);
        }
        *z_slot = acc;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn apply_fast_b_colmajor_avx512(
    fast_b: &[f32],
    z: &[f32],
    d_model: usize,
    rank: usize,
    out_delta: &mut [f32],
) {
    use std::arch::x86_64::*;
    out_delta[..d_model].fill(0.0);
    let chunks16 = d_model / 16;
    let rem_start = chunks16 * 16;
    let dst_ptr = out_delta.as_mut_ptr();
    for (r, &zv) in z.iter().enumerate().take(rank) {
        if zv == 0.0 {
            continue;
        }
        let zv_vec = _mm512_set1_ps(zv);
        let col_ptr = fast_b.as_ptr().add(r * d_model);
        for c in 0..chunks16 {
            let off = c * 16;
            let cur = _mm512_loadu_ps(dst_ptr.add(off));
            let bv = _mm512_loadu_ps(col_ptr.add(off));
            _mm512_storeu_ps(dst_ptr.add(off), _mm512_fmadd_ps(bv, zv_vec, cur));
        }
        for i in rem_start..d_model {
            let slot = dst_ptr.add(i);
            *slot = (*col_ptr.add(i)).mul_add(zv, *slot);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn fused_update_b_colmajor_avx512(
    fast_b: &mut [f32],
    momentum_b: &mut [f32],
    err: &[f32],
    z: &[f32],
    d_model: usize,
    rank: usize,
    momentum: f32,
    retain: f32,
    eff_scale: f32,
) -> f32 {
    use std::arch::x86_64::*;
    let chunks16 = d_model / 16;
    let rem_start = chunks16 * 16;
    let mu_vec = _mm512_set1_ps(momentum);
    let ret_vec = _mm512_set1_ps(retain);
    let err_ptr = err.as_ptr();
    let mut norm_acc = _mm512_setzero_ps();
    let mut norm_tail = 0.0_f32;

    for (r, &zv) in z.iter().enumerate().take(rank) {
        let neg_step_z = -eff_scale * zv;
        let step_vec = _mm512_set1_ps(neg_step_z);
        let b_ptr = fast_b.as_mut_ptr().add(r * d_model);
        let m_ptr = momentum_b.as_mut_ptr().add(r * d_model);
        for c in 0..chunks16 {
            let off = c * 16;
            let ev = _mm512_loadu_ps(err_ptr.add(off));
            let mv = _mm512_loadu_ps(m_ptr.add(off));
            let bv = _mm512_loadu_ps(b_ptr.add(off));
            let m_new = _mm512_fmadd_ps(ev, step_vec, _mm512_mul_ps(mu_vec, mv));
            let b_new = _mm512_fmadd_ps(bv, ret_vec, m_new);
            _mm512_storeu_ps(m_ptr.add(off), m_new);
            _mm512_storeu_ps(b_ptr.add(off), b_new);
            norm_acc = _mm512_fmadd_ps(b_new, b_new, norm_acc);
        }
        for i in rem_start..d_model {
            let m_slot = m_ptr.add(i);
            let b_slot = b_ptr.add(i);
            let m_new = (*err_ptr.add(i)).mul_add(neg_step_z, momentum * (*m_slot));
            let b_new = (*b_slot).mul_add(retain, m_new);
            *m_slot = m_new;
            *b_slot = b_new;
            norm_tail = b_new.mul_add(b_new, norm_tail);
        }
    }
    _mm512_reduce_add_ps(norm_acc) + norm_tail
}

/// Low-rank `r = 32` Wake-Phase Fast-Weight Adapter (`fast_b` stored column-major `[rank, d_model]`).
#[derive(Debug, Clone)]
pub struct TitansFastWeightAdapter {
    cfg: TitansWakeConfigC,
    proj_a: Arc<[f32]>,
    fast_b: Vec<f32>,
    momentum_b: Vec<f32>,
    scratch_z: Vec<f32>,
    scratch_delta: Vec<f32>,
    scratch_err: Vec<f32>,
    has_nonzero_fast_b: bool,
    force_scalar_only: bool,
    pub steps_applied: u64,
    pub non_finite_resets: u64,
}

impl TitansFastWeightAdapter {
    #[must_use]
    pub fn new(mut cfg: TitansWakeConfigC) -> Self {
        let d = (cfg.d_model as usize).max(4);
        let r = (cfg.rank as usize).clamp(1, d);
        cfg.d_model = d as u32;
        cfg.rank = r as u32;
        let proj_a = if d == DEFAULT_TITANS_D_MODEL as usize && r == DEFAULT_TITANS_RANK as usize {
            canonical_proj_a_2560_r32()
        } else {
            build_orthonormal_proj_a(d, r, DEFAULT_TITANS_SEED)
        };
        Self {
            cfg,
            proj_a,
            fast_b: vec![0.0_f32; r * d],
            momentum_b: vec![0.0_f32; r * d],
            scratch_z: vec![0.0_f32; r],
            scratch_delta: vec![0.0_f32; d],
            scratch_err: vec![0.0_f32; d],
            has_nonzero_fast_b: false,
            force_scalar_only: false,
            steps_applied: 0,
            non_finite_resets: 0,
        }
    }

    pub fn set_force_scalar_only(&mut self, force_scalar: bool) {
        self.force_scalar_only = force_scalar;
    }

    #[must_use]
    pub fn has_nonzero_weights(&self) -> bool {
        self.has_nonzero_fast_b
    }

    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        (self.fast_b.capacity()
            + self.momentum_b.capacity()
            + self.scratch_z.capacity()
            + self.scratch_delta.capacity()
            + self.scratch_err.capacity())
            * std::mem::size_of::<f32>()
    }

    pub fn reset_fast_state(&mut self) {
        self.fast_b.fill(0.0);
        self.momentum_b.fill(0.0);
        self.has_nonzero_fast_b = false;
    }

    #[inline]
    fn use_avx512(&self) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            !self.force_scalar_only
                && is_x86_feature_detected!("avx512f")
                && is_x86_feature_detected!("fma")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Compute `out_delta = B (A x)`. At `$t = 0$` (`B == 0`), returns `false` in `O(1)` without touching `out_delta`.
    pub fn compute_delta(&self, x: &[f32], out_delta: &mut [f32]) -> bool {
        let d = self.cfg.d_model as usize;
        let r = self.cfg.rank as usize;
        if !self.has_nonzero_fast_b || x.len() != d || out_delta.len() != d || !all_finite(x) {
            return false;
        }
        let mut z_stack = [0.0_f32; 64];
        let mut z_heap: Vec<f32>;
        let z_buf: &mut [f32] = if r <= 64 {
            &mut z_stack[..r]
        } else {
            z_heap = vec![0.0_f32; r];
            &mut z_heap
        };

        if self.use_avx512() {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `use_avx512()` verified runtime `avx512f + fma`, and slices have exact `(r, d)` bounds.
            unsafe {
                project_z_avx512(&self.proj_a, x, d, r, z_buf);
                apply_fast_b_colmajor_avx512(&self.fast_b, z_buf, d, r, out_delta);
            }
        } else {
            project_z_scalar(&self.proj_a, x, d, r, z_buf);
            apply_fast_b_colmajor_scalar(&self.fast_b, z_buf, d, r, out_delta);
        }
        all_finite(&out_delta[..d])
    }

    /// Forward `y = x + B (A x)`. Bit-for-bit identity at `$t = 0$` (`B == 0`).
    #[must_use]
    pub fn forward_vec(&self, x: &[f32]) -> Vec<f32> {
        let mut out = x.to_vec();
        let d = self.cfg.d_model as usize;
        if !self.has_nonzero_fast_b || x.len() != d {
            return out;
        }
        let mut delta = vec![0.0_f32; d];
        if self.compute_delta(x, &mut delta) {
            for (dst, &dv) in out.iter_mut().zip(delta.iter()) {
                *dst += dv;
            }
        }
        out
    }

    /// Execute one analytical Wake-Phase surprise step predicting `target` from `x`.
    /// Fails closed by resetting `fast_b` & `momentum_b` to `0.0` on any `NaN / Inf`.
    pub fn wake_surprise_step(
        &mut self,
        x: &[f32],
        target: &[f32],
        surprise_gate: f32,
    ) -> TitansStepReceiptC {
        let d = self.cfg.d_model as usize;
        let r = self.cfg.rank as usize;
        if x.len() != d || target.len() != d {
            return TitansStepReceiptC::default();
        }
        if !surprise_gate.is_finite() || !all_finite(x) || !all_finite(target) {
            self.reset_fast_state();
            self.non_finite_resets += 1;
            return TitansStepReceiptC {
                reset_on_non_finite: 1,
                ..TitansStepReceiptC::default()
            };
        }

        let avx = self.use_avx512();
        self.scratch_delta.fill(0.0);
        if avx {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `avx` checked `avx512f + fma`; `proj_a` has `r * d` elements and `x` has `d`.
            unsafe {
                project_z_avx512(&self.proj_a, x, d, r, &mut self.scratch_z);
                if self.has_nonzero_fast_b {
                    apply_fast_b_colmajor_avx512(
                        &self.fast_b,
                        &self.scratch_z,
                        d,
                        r,
                        &mut self.scratch_delta,
                    );
                }
            }
        } else {
            project_z_scalar(&self.proj_a, x, d, r, &mut self.scratch_z);
            if self.has_nonzero_fast_b {
                apply_fast_b_colmajor_scalar(
                    &self.fast_b,
                    &self.scratch_z,
                    d,
                    r,
                    &mut self.scratch_delta,
                );
            }
        }

        let mut err_norm_sq = 0.0_f32;
        for i in 0..d {
            let e = (x[i] + self.scratch_delta[i]) - target[i];
            self.scratch_err[i] = e;
            err_norm_sq = e.mul_add(e, err_norm_sq);
        }
        let z_norm_sq: f32 = self.scratch_z.iter().map(|&v| v * v).sum();
        let inv_d = 1.0_f32 / (d as f32);
        let surprise_loss = err_norm_sq * inv_d;
        let grad_norm = 2.0_f32 * inv_d * err_norm_sq.sqrt() * z_norm_sq.sqrt();

        if !surprise_loss.is_finite() || !grad_norm.is_finite() || !z_norm_sq.is_finite() {
            self.reset_fast_state();
            self.non_finite_resets += 1;
            return TitansStepReceiptC {
                reset_on_non_finite: 1,
                avx512_used: u8::from(avx),
                ..TitansStepReceiptC::default()
            };
        }

        let gate_clamped = surprise_gate.clamp(0.0, 4.0);
        if gate_clamped < self.cfg.min_surprise_gate || grad_norm <= 1e-18 || z_norm_sq <= 1e-18 {
            return TitansStepReceiptC {
                surprise_loss,
                grad_frobenius_norm: grad_norm,
                avx512_used: u8::from(avx),
                ..TitansStepReceiptC::default()
            };
        }

        // Normalized Delta-Rule (`NLMS`) scaling: divides by `||z||_2^2 + 1e-6` so online associative
        // convergence is dimension-invariant across `d_model` while respecting `grad_clip_norm`.
        let clip_coef = (self.cfg.grad_clip_norm.max(1e-6) / (grad_norm + 1e-12)).min(1.0);
        let nlms_inv_z = 1.0_f32 / (z_norm_sq + 1e-6);
        let eff_scale = (self.cfg.lr.clamp(0.0, 1.0) * gate_clamped * clip_coef) * nlms_inv_z;
        let retain = (1.0_f32 - self.cfg.forget_decay.clamp(0.0, 1.0)).clamp(0.0, 1.0);
        let mom = self.cfg.momentum.clamp(0.0, 0.999);

        let b_norm_sq = if avx {
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `avx` checked `avx512f + fma`; buffers have length `r * d` and `d`.
            unsafe {
                fused_update_b_colmajor_avx512(
                    &mut self.fast_b,
                    &mut self.momentum_b,
                    &self.scratch_err,
                    &self.scratch_z,
                    d,
                    r,
                    mom,
                    retain,
                    eff_scale,
                )
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                0.0
            }
        } else {
            fused_update_b_colmajor_scalar(
                &mut self.fast_b,
                &mut self.momentum_b,
                &self.scratch_err,
                &self.scratch_z,
                d,
                r,
                mom,
                retain,
                eff_scale,
            )
        };

        if !b_norm_sq.is_finite() {
            self.reset_fast_state();
            self.non_finite_resets += 1;
            return TitansStepReceiptC {
                reset_on_non_finite: 1,
                avx512_used: u8::from(avx),
                ..TitansStepReceiptC::default()
            };
        }

        self.has_nonzero_fast_b = b_norm_sq > 0.0;
        self.steps_applied += 1;
        TitansStepReceiptC {
            surprise_loss,
            grad_frobenius_norm: grad_norm,
            effective_step_scale: eff_scale,
            fast_b_frobenius_norm: b_norm_sq.sqrt(),
            updated: 1,
            reset_on_non_finite: 0,
            avx512_used: u8::from(avx),
            reserved: 0,
        }
    }
}

/// Session-scoped bank of `TitansFastWeightAdapter`s bound to Dual-Core anchor layers.
#[derive(Debug, Clone)]
pub struct TitansSessionBank {
    anchors: Vec<(usize, TitansFastWeightAdapter, Option<Vec<f32>>)>,
    pub telemetry: TitansSessionTelemetry,
}

impl TitansSessionBank {
    #[must_use]
    pub fn new_for_anchors(anchor_layers: &[usize], cfg: TitansWakeConfigC) -> Self {
        let anchors = anchor_layers
            .iter()
            .map(|&l| (l, TitansFastWeightAdapter::new(cfg), None))
            .collect();
        Self {
            anchors,
            telemetry: TitansSessionTelemetry::default(),
        }
    }

    pub fn set_wake_enabled(&mut self, enabled: bool) {
        self.telemetry.wake_enabled = enabled;
    }

    #[must_use]
    pub fn is_active(&self) -> bool {
        self.telemetry.wake_enabled || self.anchors.iter().any(|(_, a, _)| a.has_nonzero_weights())
    }

    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        self.anchors.iter().map(|(_, a, _)| a.heap_bytes()).sum()
    }

    pub fn reset(&mut self) {
        for (_, adapter, prev) in &mut self.anchors {
            adapter.reset_fast_state();
            *prev = None;
        }
        let wake = self.telemetry.wake_enabled;
        self.telemetry = TitansSessionTelemetry {
            wake_enabled: wake,
            ..TitansSessionTelemetry::default()
        };
    }

    /// Apply `Titans` fast-weight delta and optional online surprise update on anchor `streams`.
    /// At `$t = 0$` (`!wake_enabled && B == 0`), exits in `O(1)` leaving `streams` bit-for-bit untouched.
    pub fn step_anchor_streams(
        &mut self,
        layer_idx: usize,
        streams: &mut [f32],
        tokens: usize,
        hc_streams: usize,
        hidden_size: usize,
        router_entropy_opt: Option<f32>,
    ) {
        let wake = self.telemetry.wake_enabled;
        let Some((_, adapter, prev_h)) = self.anchors.iter_mut().find(|(l, _, _)| *l == layer_idx)
        else {
            return;
        };
        if !wake && !adapter.has_nonzero_weights() {
            return;
        }
        if tokens == 0 || hc_streams == 0 || hidden_size != adapter.cfg.d_model as usize {
            return;
        }

        let flat_dim = hc_streams * hidden_size;
        let inv_s = 1.0_f32 / (hc_streams as f32);
        let scale = adapter.cfg.residual_scale;
        let surprise_gate = router_entropy_opt
            .filter(|v| v.is_finite())
            .unwrap_or(0.50)
            .max(adapter.cfg.min_surprise_gate);

        let mut h_cur = vec![0.0_f32; hidden_size];
        let mut delta = vec![0.0_f32; hidden_size];

        for t in 0..tokens {
            let base = t * flat_dim;
            h_cur.fill(0.0);
            for s in 0..hc_streams {
                let s_slice = &streams[base + s * hidden_size..base + (s + 1) * hidden_size];
                for (dst, &v) in h_cur.iter_mut().zip(s_slice.iter()) {
                    *dst += v * inv_s;
                }
            }

            if adapter.has_nonzero_weights() && scale != 0.0 && adapter.compute_delta(&h_cur, &mut delta) {
                for s in 0..hc_streams {
                    let dst = &mut streams[base + s * hidden_size..base + (s + 1) * hidden_size];
                    for (slot, &dv) in dst.iter_mut().zip(delta.iter()) {
                        *slot = dv.mul_add(scale, *slot);
                    }
                }
            }

            if wake {
                if let Some(ref h_prev) = prev_h {
                    let rec = adapter.wake_surprise_step(h_prev, &h_cur, surprise_gate);
                    if rec.reset_on_non_finite != 0 {
                        self.telemetry.non_finite_resets += 1;
                    }
                    if rec.updated != 0 {
                        self.telemetry.total_surprise_steps += 1;
                        if self.telemetry.first_surprise_loss.is_none() {
                            self.telemetry.first_surprise_loss = Some(rec.surprise_loss);
                        }
                        self.telemetry.last_surprise_loss = Some(rec.surprise_loss);
                        if rec.fast_b_frobenius_norm > self.telemetry.max_fast_b_norm {
                            self.telemetry.max_fast_b_norm = rec.fast_b_frobenius_norm;
                        }
                    }
                }
                *prev_h = Some(h_cur.clone());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_t0_zero_init_bit_exact_identity_and_ram_budget() {
        let bank = TitansSessionBank::new_for_anchors(
            &DEFAULT_TITANS_ANCHOR_LAYERS,
            TitansWakeConfigC::default(),
        );
        assert!(!bank.is_active());
        assert!(
            bank.heap_bytes() <= 2 * 1024 * 1024,
            "3-anchor r=32 bank must stay <= 2 MiB, got {} bytes",
            bank.heap_bytes()
        );

        let adapter = TitansFastWeightAdapter::new(TitansWakeConfigC::default());
        let x: Vec<f32> = (0..2560).map(|i| ((i as f32) * 0.013).sin()).collect();
        let y = adapter.forward_vec(&x);
        assert_eq!(x, y, "t=0 output must be bit-for-bit identical to input");
    }

    #[test]
    fn test_wake_surprise_online_learning_reduces_mse_loss() {
        let cfg = TitansWakeConfigC {
            d_model: 2560,
            rank: 32,
            lr: 0.35,
            momentum: 0.85,
            forget_decay: 0.001,
            grad_clip_norm: 2.0,
            min_surprise_gate: 0.05,
            residual_scale: 0.25,
        };
        let mut adapter = TitansFastWeightAdapter::new(cfg);
        let x: Vec<f32> = (0..2560).map(|i| ((i as f32) * 0.017).cos()).collect();
        let target: Vec<f32> = (0..2560)
            .map(|i| x[i] + 0.45 * ((i as f32) * 0.031).sin())
            .collect();

        let r1 = adapter.wake_surprise_step(&x, &target, 1.0);
        let mut r_last = r1;
        for _ in 0..7 {
            r_last = adapter.wake_surprise_step(&x, &target, 1.0);
        }
        assert_eq!(r1.updated, 1);
        assert!(
            r_last.surprise_loss < r1.surprise_loss * 0.80,
            "online Titans update must strictly reduce MSE loss: before={} after={}",
            r1.surprise_loss,
            r_last.surprise_loss
        );
    }

    #[test]
    fn test_nan_inf_fail_closed_resets_fast_weights_to_zero() {
        let mut adapter = TitansFastWeightAdapter::new(TitansWakeConfigC::default());
        let x: Vec<f32> = (0..2560).map(|i| (i as f32) * 0.001).collect();
        let target: Vec<f32> = (0..2560).map(|i| (i as f32) * 0.002 + 0.1).collect();
        let r_ok = adapter.wake_surprise_step(&x, &target, 1.0);
        assert_eq!(r_ok.updated, 1);
        assert!(adapter.has_nonzero_weights());

        let mut bad_target = target.clone();
        bad_target[17] = f32::NAN;
        let r_nan = adapter.wake_surprise_step(&x, &bad_target, 1.0);
        assert_eq!(r_nan.reset_on_non_finite, 1);
        assert!(!adapter.has_nonzero_weights());
        assert_eq!(adapter.forward_vec(&x), x, "post-NaN reset must restore exact identity");
    }

    #[test]
    fn test_avx512_vs_scalar_numerical_parity_and_latency() {
        let cfg = TitansWakeConfigC::default();
        let mut a_simd = TitansFastWeightAdapter::new(cfg);
        let mut a_scalar = TitansFastWeightAdapter::new(cfg);
        a_scalar.set_force_scalar_only(true);

        let x: Vec<f32> = (0..2560).map(|i| ((i as f32) * 0.011).sin()).collect();
        let target: Vec<f32> = (0..2560)
            .map(|i| x[i] + 0.3 * ((i as f32) * 0.023).cos())
            .collect();

        for step in 0..4 {
            let gate = 0.6 + 0.1 * (step as f32);
            let rs = a_simd.wake_surprise_step(&x, &target, gate);
            let rc = a_scalar.wake_surprise_step(&x, &target, gate);
            assert!((rs.surprise_loss - rc.surprise_loss).abs() < 1e-5);
        }

        let y_simd = a_simd.forward_vec(&x);
        let y_scalar = a_scalar.forward_vec(&x);
        let max_diff = y_simd
            .iter()
            .zip(y_scalar.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_diff < 1e-5, "AVX-512 vs scalar parity exceeded 1e-5: {max_diff}");

        let t0 = std::time::Instant::now();
        let iters = 200u32;
        for _ in 0..iters {
            let _ = a_simd.wake_surprise_step(&x, &target, 0.8);
        }
        let us_per_step = t0.elapsed().as_secs_f64() * 1e6 / f64::from(iters);
        println!("[Titans r=32 AVX-512 microbench] us_per_step = {us_per_step:.2} us");
        let ceiling_us = if cfg!(debug_assertions) { 2_500.0 } else { 150.0 };
        assert!(
            us_per_step < ceiling_us,
            "Titans r=32 step too slow: {us_per_step:.2} us (ceiling {ceiling_us} us)"
        );
    }
}
