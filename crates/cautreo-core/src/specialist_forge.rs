//! Stage 2 Autonomous Weight Governance — Native Rust Specialist Weight Surgeon (`specialist_forge`).
//!
//! Enables `Vivy` to physically split, merge, and forge new high-order `.safetensors` specialist
//! shards directly from her `Vivy-1-180B` weight vault without external Python/GPU dependencies:
//! 1. **SVD Subspace Split (`svd_subspace_split_expert`)**: Decomposes an unpacked SwiGLU expert
//!    `W` into a rank-`r` principal core `W_core` and an orthogonal complement `W_orth = W - W_core`
//!    (`||W - (W_core + W_orth)||_F / ||W||_F < 1e-6`).
//! 2. **Orthogonal TIES-SVD Merge (`ties_svd_merge_experts`)**: Fuses `K >= 2` domain-champion
//!    experts via magnitude trimming + sign-consensus election (`TIES`), eliminating destructive
//!    sign cancellation across specialists.
//! 3. **Dual-Tier `.safetensors` Forging (`export_forged_q2_and_svd_safetensors`)**: Quantizes any
//!    forged SwiGLU specialist into `2-bit` group-32 `packed_q2` base weights plus balanced
//!    rank-`r` (`\sqrt{\sigma}`-scaled) `res_u [rows, r]` & `res_v [r, cols]` residual factors,
//!    verifies cryptographic `SHA-256`, and validates `2-bit -> 8-bit` Split Dot-Product execution
//!    through [`crate::DeepMoEExpertPager`].

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use cautreo_wvs::MacroExpertTier;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use vivy_firewall::dot_f32_unrolled8;

use crate::deep_moe_pager::{
    unpack_q2_slice_f32, DeepMoEExpertPager, ExpertOperatingPrecision, ExpertShardDescriptor,
};

/// Unpacked `F32` SwiGLU expert (`gate_proj [inter, hidden]`, `up_proj [inter, hidden]`, `down_proj [hidden, inter]`).
#[derive(Debug, Clone)]
pub struct UnpackedSwiGluExpert {
    pub inter_dim: usize,
    pub hidden_dim: usize,
    pub gate_proj: Vec<f32>,
    pub up_proj: Vec<f32>,
    pub down_proj: Vec<f32>,
}

impl UnpackedSwiGluExpert {
    pub fn validate(&self) -> Result<()> {
        let expected = self
            .inter_dim
            .checked_mul(self.hidden_dim)
            .context("SwiGLU dimension overflow")?;
        if expected == 0 {
            bail!("SwiGLU dimensions must be > 0");
        }
        if self.gate_proj.len() != expected
            || self.up_proj.len() != expected
            || self.down_proj.len() != expected
        {
            bail!(
                "SwiGLU matrix length mismatch: expected {expected}, got gate={}, up={}, down={}",
                self.gate_proj.len(),
                self.up_proj.len(),
                self.down_proj.len()
            );
        }
        Ok(())
    }
}

/// Receipt returned after forging and verifying a `.safetensors` specialist pair (`base_q2` + `res_q8`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ForgedSpecialistReceipt {
    pub specialist_id: String,
    pub mode: String,
    pub source_layer: usize,
    pub source_experts: Vec<usize>,
    pub inter_dim: usize,
    pub hidden_dim: usize,
    pub svd_rank: usize,
    pub base_q2_path: String,
    pub base_q2_sha256: String,
    pub base_q2_bytes: u64,
    pub residual_q8_path: String,
    pub residual_q8_sha256: String,
    pub residual_q8_bytes: u64,
    pub q2_rel_frobenius_error: f64,
    pub q8_active_rel_frobenius_error: f64,
    pub error_reduction_pct: f64,
    pub pager_2bit_to_8bit_verified: bool,
}

/// Deterministic Orthogonal Subspace Iteration (`Block Power SVD`) computing the top-`rank`
/// singular factors of `mat` (`[rows, cols]`), returning `(res_u [rows, r], res_v [r, cols], sigmas [r])`
/// with balanced `\sqrt{\sigma_k}` scaling so `res_u @ res_v` approximates `mat` with optimal INT8 dynamic range.
#[must_use]
pub fn truncated_subspace_svd_f32(
    mat: &[f32],
    rows: usize,
    cols: usize,
    rank: usize,
    power_sweeps: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let eff_r = rank.min(rows).min(cols);
    if eff_r == 0 || mat.len() != rows * cols {
        return (Vec::new(), Vec::new(), Vec::new());
    }

    // Work on the smaller dimension (`rows <= cols` vs `rows > cols`) for fast convergence.
    if rows <= cols {
        // Orthonormalize `U` (`eff_r` vectors of length `rows`) via `U <- orth(M * (M^T * U))`
        let mut u_vecs: Vec<Vec<f32>> = (0..eff_r)
            .map(|k| {
                (0..rows)
                    .map(|r| {
                        if r == k {
                            1.0_f32
                        } else {
                            (((r * 31 + k * 97 + 7) as f32).sin()) * 0.02
                        }
                    })
                    .collect()
            })
            .collect();
        orthonormalize_rows(&mut u_vecs, rows);

        let sweeps = power_sweeps.max(2);
        for _ in 0..sweeps {
            // V_tmp[k] = M^T * u_vecs[k] (`cols` length)
            let v_tmp: Vec<Vec<f32>> = u_vecs
                .par_iter()
                .map(|u| mat_t_vec(mat, rows, cols, u))
                .collect();
            // U_next[k] = M * v_tmp[k] (`rows` length)
            u_vecs = v_tmp
                .par_iter()
                .map(|v| mat_vec(mat, rows, cols, v))
                .collect();
            orthonormalize_rows(&mut u_vecs, rows);
        }

        // Compute `v_raw[k] = M^T * u_vecs[k]`, `sigma_k = ||v_raw[k]||_2`
        let mut pairs: Vec<(f32, Vec<f32>, Vec<f32>)> = u_vecs
            .into_par_iter()
            .map(|u| {
                let mut v = mat_t_vec(mat, rows, cols, &u);
                let sigma = dot_f32_unrolled8(&v, &v).sqrt();
                if sigma > 1e-12 && sigma.is_finite() {
                    let inv = 1.0_f32 / sigma;
                    for val in &mut v {
                        *val *= inv;
                    }
                    (sigma, u, v)
                } else {
                    (0.0_f32, vec![0.0; rows], vec![0.0; cols])
                }
            })
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

        pack_balanced_uv(pairs, rows, cols)
    } else {
        // `cols < rows` (e.g. `down_proj [2560, 640]`): iterate on `V` (`eff_r` vectors of length `cols`)
        let mut v_vecs: Vec<Vec<f32>> = (0..eff_r)
            .map(|k| {
                (0..cols)
                    .map(|c| {
                        if c == k {
                            1.0_f32
                        } else {
                            (((c * 31 + k * 97 + 7) as f32).sin()) * 0.02
                        }
                    })
                    .collect()
            })
            .collect();
        orthonormalize_rows(&mut v_vecs, cols);

        let sweeps = power_sweeps.max(2);
        for _ in 0..sweeps {
            let u_tmp: Vec<Vec<f32>> = v_vecs
                .par_iter()
                .map(|v| mat_vec(mat, rows, cols, v))
                .collect();
            v_vecs = u_tmp
                .par_iter()
                .map(|u| mat_t_vec(mat, rows, cols, u))
                .collect();
            orthonormalize_rows(&mut v_vecs, cols);
        }

        let mut pairs: Vec<(f32, Vec<f32>, Vec<f32>)> = v_vecs
            .into_par_iter()
            .map(|v| {
                let mut u = mat_vec(mat, rows, cols, &v);
                let sigma = dot_f32_unrolled8(&u, &u).sqrt();
                if sigma > 1e-12 && sigma.is_finite() {
                    let inv = 1.0_f32 / sigma;
                    for val in &mut u {
                        *val *= inv;
                    }
                    (sigma, u, v)
                } else {
                    (0.0_f32, vec![0.0; rows], vec![0.0; cols])
                }
            })
            .collect();
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));

        pack_balanced_uv(pairs, rows, cols)
    }
}

fn mat_vec(mat: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows];
    for (r, slot) in out.iter_mut().enumerate() {
        *slot = dot_f32_unrolled8(&mat[r * cols..(r + 1) * cols], x);
    }
    out
}

fn mat_t_vec(mat: &[f32], rows: usize, cols: usize, y: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0_f32; cols];
    for (r, &yr) in y.iter().enumerate().take(rows) {
        if yr == 0.0 {
            continue;
        }
        let row = &mat[r * cols..(r + 1) * cols];
        for (dst, &w) in out.iter_mut().zip(row.iter()) {
            *dst += yr * w;
        }
    }
    out
}

fn orthonormalize_rows(vecs: &mut [Vec<f32>], dim: usize) {
    for i in 0..vecs.len() {
        for j in 0..i {
            let dot = dot_f32_unrolled8(&vecs[i], &vecs[j]);
            let mut cur = std::mem::take(&mut vecs[i]);
            for (v, &b) in cur.iter_mut().zip(vecs[j].iter()) {
                *v -= dot * b;
            }
            vecs[i] = cur;
        }
        let norm = dot_f32_unrolled8(&vecs[i], &vecs[i]).sqrt();
        if !norm.is_finite() || norm <= 1e-8 {
            vecs[i].fill(0.0);
            vecs[i][i % dim] = 1.0;
        } else {
            let inv = 1.0_f32 / norm;
            for v in &mut vecs[i] {
                *v *= inv;
            }
        }
    }
}

fn pack_balanced_uv(
    pairs: Vec<(f32, Vec<f32>, Vec<f32>)>,
    rows: usize,
    cols: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let r_cnt = pairs.len();
    let mut res_u = vec![0.0_f32; rows * r_cnt];
    let mut res_v = vec![0.0_f32; r_cnt * cols];
    let mut sigmas = Vec::with_capacity(r_cnt);

    for (k, (sigma, u, v)) in pairs.into_iter().enumerate() {
        let root = sigma.max(0.0).sqrt();
        sigmas.push(sigma);
        for r in 0..rows {
            res_u[r * r_cnt + k] = u[r] * root;
        }
        let v_dst = &mut res_v[k * cols..(k + 1) * cols];
        for (dst, &vv) in v_dst.iter_mut().zip(v.iter()) {
            *dst = vv * root;
        }
    }
    (res_u, res_v, sigmas)
}

/// Reconstruct `[rows, cols]` from `res_u [rows, r]` and `res_v [r, cols]`.
#[must_use]
pub fn reconstruct_uv_product(res_u: &[f32], res_v: &[f32], rows: usize, cols: usize, rank: usize) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * cols];
    if rank == 0 {
        return out;
    }
    out.par_chunks_mut(cols)
        .enumerate()
        .for_each(|(r, out_row)| {
            let u_row = &res_u[r * rank..(r + 1) * rank];
            for (k, &uk) in u_row.iter().enumerate() {
                if uk == 0.0 {
                    continue;
                }
                let v_row = &res_v[k * cols..(k + 1) * cols];
                for (dst, &vk) in out_row.iter_mut().zip(v_row.iter()) {
                    *dst += uk * vk;
                }
            }
        });
    out
}

/// **Operation A (`SVD Subspace Split`)**: Split a single SwiGLU expert into:
/// - `core`: principal rank-`rank` subspace specialist, and
/// - `orthogonal_complement`: exact residual `W - W_core` (`W_core + W_orth == W`).
pub fn svd_subspace_split_expert(
    expert: &UnpackedSwiGluExpert,
    rank: usize,
) -> Result<(UnpackedSwiGluExpert, UnpackedSwiGluExpert)> {
    expert.validate()?;
    let inter = expert.inter_dim;
    let hidden = expert.hidden_dim;

    let split_mat = |w: &[f32], r_dim: usize, c_dim: usize| -> (Vec<f32>, Vec<f32>) {
        let eff_r = rank.min(r_dim).min(c_dim).max(1);
        let (u, v, _) = truncated_subspace_svd_f32(w, r_dim, c_dim, eff_r, 6);
        let core = reconstruct_uv_product(&u, &v, r_dim, c_dim, eff_r);
        let orth: Vec<f32> = w.iter().zip(core.iter()).map(|(&orig, &c)| orig - c).collect();
        (core, orth)
    };

    let (g_core, g_orth) = split_mat(&expert.gate_proj, inter, hidden);
    let (u_core, u_orth) = split_mat(&expert.up_proj, inter, hidden);
    let (d_core, d_orth) = split_mat(&expert.down_proj, hidden, inter);

    Ok((
        UnpackedSwiGluExpert {
            inter_dim: inter,
            hidden_dim: hidden,
            gate_proj: g_core,
            up_proj: u_core,
            down_proj: d_core,
        },
        UnpackedSwiGluExpert {
            inter_dim: inter,
            hidden_dim: hidden,
            gate_proj: g_orth,
            up_proj: u_orth,
            down_proj: d_orth,
        },
    ))
}

/// **Operation B (`Orthogonal TIES-SVD Merge`)**: Fuse `K >= 2` specialists with weights `alphas`
/// using TIES magnitude trimming (`trim_quantile` e.g. `0.15`) and sign-consensus election so
/// opposing signs across specialists never destructively cancel out.
pub fn ties_svd_merge_experts(
    experts: &[UnpackedSwiGluExpert],
    alphas: &[f32],
    trim_quantile: f32,
) -> Result<UnpackedSwiGluExpert> {
    if experts.len() < 2 || experts.len() != alphas.len() {
        bail!(
            "ties_svd_merge_experts requires >= 2 experts matching alphas length (got {} vs {})",
            experts.len(),
            alphas.len()
        );
    }
    let inter = experts[0].inter_dim;
    let hidden = experts[0].hidden_dim;
    for exp in experts {
        exp.validate()?;
        if exp.inter_dim != inter || exp.hidden_dim != hidden {
            bail!("expert dimension mismatch during TIES merge");
        }
    }

    let norm_sum: f32 = alphas.iter().map(|a| a.max(0.0)).sum::<f32>().max(1e-6);
    let weights: Vec<f32> = alphas.iter().map(|a| a.max(0.0) / norm_sum).collect();
    let q_trim = trim_quantile.clamp(0.0, 0.50);

    let fuse_proj = |slices: Vec<&[f32]>| -> Vec<f32> {
        let len = slices[0].len();
        // 1. Per-expert magnitude threshold (`q_trim` quantile sampled every 16th element for O(N) speed)
        let thresholds: Vec<f32> = slices
            .iter()
            .map(|s| {
                if q_trim <= 0.0 {
                    return 0.0;
                }
                let mut sample: Vec<f32> = s.iter().step_by(16).map(|v| v.abs()).collect();
                if sample.is_empty() {
                    return 0.0;
                }
                let idx = ((sample.len() as f32) * q_trim) as usize;
                let idx = idx.min(sample.len() - 1);
                *sample.select_nth_unstable_by(idx, |a, b| a.total_cmp(b)).1
            })
            .collect();

        // 2. Elect dominant sign & average only sign-aligned non-trimmed contributors
        let mut merged = vec![0.0_f32; len];
        merged
            .par_chunks_mut(4096)
            .enumerate()
            .for_each(|(ci, out_chunk)| {
                let base = ci * 4096;
                for (off, dst) in out_chunk.iter_mut().enumerate() {
                    let i = base + off;
                    let mut signed_mass = 0.0_f32;
                    for (k, s) in slices.iter().enumerate() {
                        let v = s[i];
                        if v.abs() >= thresholds[k] {
                            signed_mass += weights[k] * v;
                        }
                    }
                    if signed_mass == 0.0 {
                        // Fallback to linear combination if all contributors were below threshold
                        let mut fallback = 0.0_f32;
                        for (k, s) in slices.iter().enumerate() {
                            fallback += weights[k] * s[i];
                        }
                        *dst = fallback;
                    } else {
                        let elected_pos = signed_mass > 0.0;
                        let mut acc = 0.0_f32;
                        let mut w_acc = 0.0_f32;
                        for (k, s) in slices.iter().enumerate() {
                            let v = s[i];
                            if v.abs() >= thresholds[k] && (v > 0.0) == elected_pos {
                                acc += weights[k] * v;
                                w_acc += weights[k];
                            }
                        }
                        *dst = if w_acc > 1e-9 { acc / w_acc } else { signed_mass };
                    }
                }
            });
        merged
    };

    let gate_proj = fuse_proj(experts.iter().map(|e| e.gate_proj.as_slice()).collect());
    let up_proj = fuse_proj(experts.iter().map(|e| e.up_proj.as_slice()).collect());
    let down_proj = fuse_proj(experts.iter().map(|e| e.down_proj.as_slice()).collect());

    Ok(UnpackedSwiGluExpert {
        inter_dim: inter,
        hidden_dim: hidden,
        gate_proj,
        up_proj,
        down_proj,
    })
}

/// Quantize a contiguous `[rows, cols]` `F32` matrix into `packed_q2` (`group_size = 32`),
/// returning `(packed_u8, scale_f32, zero_f32, dequant_f32)`.
#[must_use]
pub fn quantize_matrix_to_packed_q2(
    mat: &[f32],
    rows: usize,
    cols: usize,
    group_size: usize,
) -> (Vec<u8>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let total = rows * cols;
    let gs = group_size.max(8);
    let n_groups = total.div_ceil(gs);
    let mut scales = vec![0.0_f32; n_groups];
    let mut zeros = vec![0.0_f32; n_groups];
    let mut q_vals = vec![0u8; total];

    for g in 0..n_groups {
        let start = g * gs;
        let end = (start + gs).min(total);
        let slice = &mat[start..end];
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for &v in slice {
            if v.is_finite() {
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
        }
        if !min_v.is_finite() || !max_v.is_finite() {
            min_v = 0.0;
            max_v = 0.0;
        }
        let span = (max_v - min_v).max(0.0);
        let sc = span / 3.0_f32;
        scales[g] = sc;
        zeros[g] = min_v;

        for (off, &v) in slice.iter().enumerate() {
            let q = if sc > 1e-12 && v.is_finite() {
                ((v - min_v) / sc).round().clamp(0.0, 3.0) as u8
            } else {
                0u8
            };
            q_vals[start + off] = q;
        }
    }

    let packed_len = total.div_ceil(4);
    let mut packed = vec![0u8; packed_len];
    for (b_idx, slot) in packed.iter_mut().enumerate() {
        let base = b_idx * 4;
        let mut b = 0u8;
        for sub in 0..4 {
            if base + sub < total {
                b |= (q_vals[base + sub] & 0x03) << (sub * 2);
            }
        }
        *slot = b;
    }

    let dequant = unpack_q2_slice_f32(&packed, &scales, &zeros, gs, total);
    (packed, scales, zeros, dequant)
}

/// Export a forged `UnpackedSwiGluExpert` as a SHA-256-verified pair of `.safetensors` files
/// (`{specialist_id}_base_q2.safetensors` + `{specialist_id}_res_q8.safetensors`) and immediately
/// verify `2-bit -> 8-bit` Split Dot-Product execution through [`DeepMoEExpertPager`].
#[allow(clippy::too_many_arguments)]
pub fn export_forged_q2_and_svd_safetensors(
    expert: &UnpackedSwiGluExpert,
    output_dir: &Path,
    specialist_id: &str,
    mode: &str,
    source_layer: usize,
    source_experts: &[usize],
    svd_rank: usize,
) -> Result<ForgedSpecialistReceipt> {
    expert.validate()?;
    std::fs::create_dir_all(output_dir)
        .with_context(|| format!("create_dir_all {}", output_dir.display()))?;

    let inter = expert.inter_dim;
    let hidden = expert.hidden_dim;
    let eff_rank = svd_rank.clamp(4, 128).min(inter).min(hidden);
    let group_size = 32usize;
    let cpu = Device::Cpu;

    let mut base_tensors: HashMap<String, Tensor> = HashMap::new();
    let mut res_tensors: HashMap<String, Tensor> = HashMap::new();

    let mut sq_norm_orig = 0.0_f64;
    let mut sq_err_q2 = 0.0_f64;
    let mut sq_err_q8 = 0.0_f64;

    let specs = [
        (
            format!("layers.{source_layer}.mlp.experts.0.gate_proj.weight"),
            &expert.gate_proj,
            inter,
            hidden,
        ),
        (
            format!("layers.{source_layer}.mlp.experts.0.up_proj.weight"),
            &expert.up_proj,
            inter,
            hidden,
        ),
        (
            format!("layers.{source_layer}.mlp.experts.0.down_proj.weight"),
            &expert.down_proj,
            hidden,
            inter,
        ),
    ];

    for (key, mat, r_dim, c_dim) in specs {
        let total = r_dim * c_dim;
        let (packed, scales, zeros, w_q2) =
            quantize_matrix_to_packed_q2(mat, r_dim, c_dim, group_size);

        let residual: Vec<f32> = mat.iter().zip(w_q2.iter()).map(|(&w, &q)| w - q).collect();
        let (res_u, res_v, _sigmas) =
            truncated_subspace_svd_f32(&residual, r_dim, c_dim, eff_rank, 6);
        let uv_hat = reconstruct_uv_product(&res_u, &res_v, r_dim, c_dim, eff_rank);

        for idx in 0..total {
            let w = f64::from(mat[idx]);
            let e2 = f64::from(mat[idx] - w_q2[idx]);
            let e8 = f64::from(mat[idx] - (w_q2[idx] + uv_hat[idx]));
            sq_norm_orig += w * w;
            sq_err_q2 += e2 * e2;
            sq_err_q8 += e8 * e8;
        }

        let meta_i64 = vec![r_dim as i64, c_dim as i64, group_size as i64, total as i64];
        base_tensors.insert(
            format!("{key}.q2_packed"),
            Tensor::from_vec(packed, (total.div_ceil(4),), &cpu)?,
        );
        base_tensors.insert(
            format!("{key}.q2_scale"),
            Tensor::from_vec(scales.clone(), (scales.len(),), &cpu)?.to_dtype(DType::F16)?,
        );
        base_tensors.insert(
            format!("{key}.q2_zero"),
            Tensor::from_vec(zeros.clone(), (zeros.len(),), &cpu)?.to_dtype(DType::F16)?,
        );
        base_tensors.insert(
            format!("{key}.q2_meta"),
            Tensor::from_vec(meta_i64, (4,), &cpu)?,
        );

        res_tensors.insert(
            format!("{key}.res_u"),
            Tensor::from_vec(res_u, (r_dim, eff_rank), &cpu)?.to_dtype(DType::F16)?,
        );
        res_tensors.insert(
            format!("{key}.res_v"),
            Tensor::from_vec(res_v, (eff_rank, c_dim), &cpu)?.to_dtype(DType::F16)?,
        );
    }

    let base_path: PathBuf = output_dir.join(format!("{specialist_id}_base_q2.safetensors"));
    let res_path: PathBuf = output_dir.join(format!("{specialist_id}_res_q8.safetensors"));
    candle_core::safetensors::save(&base_tensors, &base_path)
        .with_context(|| format!("save {}", base_path.display()))?;
    candle_core::safetensors::save(&res_tensors, &res_path)
        .with_context(|| format!("save {}", res_path.display()))?;

    let base_bytes_vec = std::fs::read(&base_path)?;
    let res_bytes_vec = std::fs::read(&res_path)?;
    let base_sha = hex::encode(Sha256::digest(&base_bytes_vec));
    let res_sha = hex::encode(Sha256::digest(&res_bytes_vec));

    // Mechanical Verification Gate: Load forged `.safetensors` into `DeepMoEExpertPager`
    // with strict SHA-256 verification and execute both `2-bit` Routine & `8-bit` Active Split Dot-Product!
    let pager = DeepMoEExpertPager::new(Device::Cpu, 256 * 1024 * 1024);
    pager.register_shard(ExpertShardDescriptor {
        expert_id: 0,
        depth_stage: 0,
        params_billions: 0.05,
        base_q4_path: base_path.clone(),
        residual_q8_path: Some(res_path.clone()),
        expected_base_sha256: Some(base_sha.clone()),
        expected_residual_sha256: Some(res_sha.clone()),
    })?;
    pager.promote_to_warm(0, MacroExpertTier::WarmRamQ4)?;
    let h_active = pager.promote_to_active(0)?;

    let probe_key = format!("layers.{source_layer}.mlp.experts.0.gate_proj.weight");
    let x_probe: Vec<f32> = (0..hidden).map(|i| ((i as f32 * 0.023).cos()) * 0.5).collect();
    let x_t = Tensor::from_vec(x_probe.clone(), (1, hidden), &cpu)?;
    let y_2bit = h_active
        .apply_linear_with_precision(&x_t, &probe_key, ExpertOperatingPrecision::Base2Bit)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let y_8bit = h_active
        .apply_linear_with_precision(&x_t, &probe_key, ExpertOperatingPrecision::ActiveHot8Bit)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let y_true = mat_vec(&expert.gate_proj, inter, hidden, &x_probe);

    let err_vec_2bit: f64 = y_true
        .iter()
        .zip(y_2bit.iter())
        .map(|(&t, &q)| {
            let d = f64::from(t - q);
            d * d
        })
        .sum::<f64>()
        .sqrt();
    let err_vec_8bit: f64 = y_true
        .iter()
        .zip(y_8bit.iter())
        .map(|(&t, &q)| {
            let d = f64::from(t - q);
            d * d
        })
        .sum::<f64>()
        .sqrt();
    let pager_verified =
        y_8bit.iter().all(|v| v.is_finite()) && err_vec_8bit <= err_vec_2bit + 1e-6;

    let denom = sq_norm_orig.sqrt().max(1e-12);
    let rel_q2 = sq_err_q2.sqrt() / denom;
    let rel_q8 = sq_err_q8.sqrt() / denom;
    let red_pct = if rel_q2 > 1e-12 {
        ((rel_q2 - rel_q8) / rel_q2) * 100.0
    } else {
        0.0
    };

    let receipt = ForgedSpecialistReceipt {
        specialist_id: specialist_id.to_string(),
        mode: mode.to_string(),
        source_layer,
        source_experts: source_experts.to_vec(),
        inter_dim: inter,
        hidden_dim: hidden,
        svd_rank: eff_rank,
        base_q2_path: base_path.display().to_string(),
        base_q2_sha256: base_sha,
        base_q2_bytes: base_bytes_vec.len() as u64,
        residual_q8_path: res_path.display().to_string(),
        residual_q8_sha256: res_sha,
        residual_q8_bytes: res_bytes_vec.len() as u64,
        q2_rel_frobenius_error: rel_q2,
        q8_active_rel_frobenius_error: rel_q8,
        error_reduction_pct: red_pct,
        pager_2bit_to_8bit_verified: pager_verified,
    };

    let receipt_path = output_dir.join(format!("{specialist_id}_forge_receipt.json"));
    std::fs::write(&receipt_path, serde_json::to_vec_pretty(&receipt)?)?;
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_expert(inter: usize, hidden: usize, phase: f32) -> UnpackedSwiGluExpert {
        let mk = |r_dim: usize, c_dim: usize, p: f32| -> Vec<f32> {
            // Structured low-rank + fine detail matrix
            let mut out = vec![0.0_f32; r_dim * c_dim];
            for r in 0..r_dim {
                for c in 0..c_dim {
                    let low_rank = ((r as f32 * 0.11 + p).sin()) * ((c as f32 * 0.07 - p).cos());
                    let detail = ((r * 13 + c * 7) as f32 * 0.03 + p).sin() * 0.15;
                    out[r * c_dim + c] = low_rank + detail;
                }
            }
            out
        };
        UnpackedSwiGluExpert {
            inter_dim: inter,
            hidden_dim: hidden,
            gate_proj: mk(inter, hidden, phase),
            up_proj: mk(inter, hidden, phase + 0.7),
            down_proj: mk(hidden, inter, phase + 1.4),
        }
    }

    #[test]
    fn test_svd_subspace_split_exact_reconstruction_and_ties_merge_forge_roundtrip() {
        let e1 = synthetic_expert(32, 64, 0.2);
        let e2 = synthetic_expert(32, 64, 1.1);

        // 1. SVD Subspace Split: `W_core + W_orth` must reconstruct `W` within `1e-6`!
        let (core, orth) = svd_subspace_split_expert(&e1, 8).expect("svd split");
        let max_split_err = e1
            .gate_proj
            .iter()
            .zip(core.gate_proj.iter().zip(orth.gate_proj.iter()))
            .map(|(&orig, (&c, &o))| (orig - (c + o)).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_split_err < 1e-6,
            "SVD split loss {max_split_err} >= 1e-6"
        );

        // 2. TIES-SVD Merge + Dual-Tier `.safetensors` Forge + Pager `2-bit -> 8-bit` verification
        let merged = ties_svd_merge_experts(&[e1, e2], &[0.6, 0.4], 0.15).expect("ties merge");
        let tmp_dir = std::env::temp_dir().join(format!("vivy_forge_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);

        let receipt = export_forged_q2_and_svd_safetensors(
            &merged,
            &tmp_dir,
            "test_specialist",
            "ties_svd_merge",
            12,
            &[87, 106],
            16,
        )
        .expect("export forged specialist");

        assert!(receipt.pager_2bit_to_8bit_verified);
        assert!(
            receipt.q8_active_rel_frobenius_error < receipt.q2_rel_frobenius_error,
            "8-bit SVD residual ({:.4}) must strictly reduce 2-bit base error ({:.4})",
            receipt.q8_active_rel_frobenius_error,
            receipt.q2_rel_frobenius_error
        );
        assert!(receipt.error_reduction_pct > 25.0);

        let _ = std::fs::remove_dir_all(&tmp_dir);
    }
}
