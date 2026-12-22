//! Lock-Free Tiered Shard Pager for Deep Macro-MoE (`Standby SSD` <-> `Warm 4-bit` <-> `Active Medium`).
//!
//! Bridges `cautreo_wvs::DeepMoE100BPlanReceipt` with real `.safetensors` expert shards on NVMe:
//! - File I/O and SHA-256 integrity checks run strictly outside the `RwLock` critical section.
//! - Fast-path inference clones immutable `Arc<LoadedBaseShard>` and optional `Arc<LoadedResidualSlice>`
//!   under a short read lock while tracking LRU ticks lock-free via `AtomicU64`.
//! - Fails closed on missing files, path traversal/missing canonical paths, or SHA-256 mismatches.

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, PoisonError, RwLock};

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use cautreo_wvs::{DeepMoE100BPlanReceipt, MacroExpertTier};
use memmap2::Mmap;
use sha2::{Digest, Sha256};

/// Progressive decompression precision ladder for Vivy Deep-MoE expert shards:
/// - `Base4Bit (4)`: Raw `4-bit` group-32 unpacked base weights (`0.5625 B/param`).
/// - `StandbyWarm6Bit (6)`: `4-bit` base + `2-bit` (`4`-level) quantized SVD residual plane (`6-bit` standby ready-to-unpack tier, `0.8125 B/param`).
/// - `ActiveHot8Bit (8)`: Default workstation active precision (`4-bit` base + `INT8` `[-127, 127]` quantized SVD residual, `0.85 B/param`).
/// - `ActiveUltra16Bit (16)`: Unclipped `16-bit` (`FP16/BF16`) SVD residual reconstruction automatically proposed when superior RAM/VRAM hardware is detected.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ExpertOperatingPrecision {
    Base2Bit = 2,
    Base4Bit = 4,
    StandbyWarm6Bit = 6,
    ActiveHot8Bit = 8,
    ActiveUltra16Bit = 16,
}

impl ExpertOperatingPrecision {
    #[must_use]
    pub const fn bits(self) -> u8 {
        self as u8
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Base2Bit => "2-bit Base (Q2_G32 Routine)",
            Self::Base4Bit => "4-bit Base (Q4_G32)",
            Self::StandbyWarm6Bit => "6-bit Standby/Warm (Q4 + 2-bit Residual Plane)",
            Self::ActiveHot8Bit => "8-bit Active Default (Base + INT8 SVD Split Dot-Product)",
            Self::ActiveUltra16Bit => "16-bit Active Ultra (Base + FP16 Full Residual)",
        }
    }
}

struct Q2TensorParts {
    rows: usize,
    cols: usize,
    group_size: usize,
    total_elems: usize,
    packed_bytes: Vec<u8>,
    scale_f32: Vec<f32>,
    zero_f32: Vec<f32>,
}

fn extract_q2_parts(
    packed: &Tensor,
    scales: &Tensor,
    zeros: &Tensor,
    meta: &Tensor,
) -> Result<Q2TensorParts> {
    let meta_vec = meta
        .flatten_all()?
        .to_dtype(DType::I64)?
        .to_vec1::<i64>()
        .context("failed to read q2_meta i64 vector")?;
    if meta_vec.len() < 4 {
        bail!(
            "q2_meta must have at least 4 elements [rows, cols, group_size, total_elems], got {}",
            meta_vec.len()
        );
    }
    let rows = usize::try_from(meta_vec[0]).context("invalid rows in q2_meta")?;
    let cols = usize::try_from(meta_vec[1]).context("invalid cols in q2_meta")?;
    let group_size = usize::try_from(meta_vec[2])
        .context("invalid group_size in q2_meta")?
        .max(1);
    let total_elems = usize::try_from(meta_vec[3]).context("invalid total_elems in q2_meta")?;
    if rows.saturating_mul(cols) != total_elems {
        bail!("q2_meta dimension mismatch: rows({rows}) * cols({cols}) != total_elems({total_elems})");
    }

    let packed_bytes = packed
        .flatten_all()?
        .to_dtype(DType::U8)?
        .to_vec1::<u8>()
        .context("failed to extract q2_packed u8 bytes")?;
    let scale_f32 = scales
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()
        .context("failed to extract q2_scale f32 values")?;
    let zero_f32 = zeros
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()
        .context("failed to extract q2_zero f32 values")?;

    let expected_packed = total_elems.div_ceil(4);
    if packed_bytes.len() < expected_packed {
        bail!(
            "q2_packed length {} smaller than required {}",
            packed_bytes.len(),
            expected_packed
        );
    }
    let num_groups = total_elems.div_ceil(group_size);
    if scale_f32.len() < num_groups || zero_f32.len() < num_groups {
        bail!(
            "q2 scale/zero length ({}/{}) smaller than required groups {}",
            scale_f32.len(),
            zero_f32.len(),
            num_groups
        );
    }

    Ok(Q2TensorParts {
        rows,
        cols,
        group_size,
        total_elems,
        packed_bytes,
        scale_f32,
        zero_f32,
    })
}

fn unpack_q2_slice_f32_scalar(
    packed_bytes: &[u8],
    scale_f32: &[f32],
    zero_f32: &[f32],
    group_size: usize,
    total_elems: usize,
    out: &mut [f32],
) {
    for (byte_idx, &b) in packed_bytes.iter().enumerate() {
        let base_idx = byte_idx * 4;
        if base_idx >= total_elems {
            break;
        }
        for sub in 0..4usize {
            let idx = base_idx + sub;
            if idx >= total_elems {
                break;
            }
            let q = f32::from((b >> (sub * 2)) & 0x03);
            let g = idx / group_size;
            out[idx] = q * scale_f32[g] + zero_f32[g];
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn unpack_q2_slice_f32_avx2(
    packed_bytes: &[u8],
    scale_f32: &[f32],
    zero_f32: &[f32],
    group_size: usize,
    total_elems: usize,
    out: &mut [f32],
) {
    let shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    let mask3 = _mm256_set1_epi32(0x03);
    let full_chunks = total_elems / 8;
    let out_ptr = out.as_mut_ptr();

    for chunk in 0..full_chunks {
        let idx = chunk * 8;
        let byte_idx = chunk * 2;
        let packed16 =
            i32::from(packed_bytes[byte_idx]) | (i32::from(packed_bytes[byte_idx + 1]) << 8);
        let raw = _mm256_set1_epi32(packed16);
        let shifted = _mm256_srlv_epi32(raw, shifts);
        let q_i32 = _mm256_and_si256(shifted, mask3);
        let q_f32 = _mm256_cvtepi32_ps(q_i32);

        let g = idx / group_size;
        let scale_vec = _mm256_set1_ps(scale_f32[g]);
        let zero_vec = _mm256_set1_ps(zero_f32[g]);
        let w_f32 = _mm256_add_ps(_mm256_mul_ps(q_f32, scale_vec), zero_vec);
        _mm256_storeu_ps(out_ptr.add(idx), w_f32);
    }

    let tail_start = full_chunks * 8;
    for (offset, dst) in out[tail_start..total_elems].iter_mut().enumerate() {
        let idx = tail_start + offset;
        let b = packed_bytes[idx >> 2];
        let q = f32::from((b >> ((idx & 3) * 2)) & 0x03);
        let g = idx / group_size;
        *dst = q * scale_f32[g] + zero_f32[g];
    }
}

/// Unpack raw `packed_q2` byte stream into a contiguous `total_elems` `F32` slice.
///
/// Dispatches to an `AVX2` kernel when supported on `x86`/`x86_64` and `group_size` is a positive
/// multiple of `8`; falls back to an exact scalar implementation otherwise.
#[must_use]
pub fn unpack_q2_slice_f32(
    packed_bytes: &[u8],
    scale_f32: &[f32],
    zero_f32: &[f32],
    group_size: usize,
    total_elems: usize,
) -> Vec<f32> {
    if total_elems == 0 {
        return Vec::new();
    }
    let group_size = group_size.max(1);
    assert!(
        packed_bytes.len() >= total_elems.div_ceil(4),
        "q2_packed length {} smaller than required {}",
        packed_bytes.len(),
        total_elems.div_ceil(4)
    );
    let num_groups = total_elems.div_ceil(group_size);
    assert!(
        scale_f32.len() >= num_groups && zero_f32.len() >= num_groups,
        "q2 scale/zero length ({}/{}) smaller than required groups {}",
        scale_f32.len(),
        zero_f32.len(),
        num_groups
    );

    let mut out = vec![0.0_f32; total_elems];

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx2") && group_size >= 8 && group_size.is_multiple_of(8) {
            // SAFETY: AVX2 was verified via runtime CPU detection; buffer lengths for
            // `packed_bytes`, `scale_f32`, `zero_f32`, and `out` (`total_elems`) were asserted
            // above, and `group_size % 8 == 0` keeps each 8-element aligned chunk in one group.
            unsafe {
                unpack_q2_slice_f32_avx2(
                    packed_bytes,
                    scale_f32,
                    zero_f32,
                    group_size,
                    total_elems,
                    &mut out,
                );
            }
            return out;
        }
    }

    unpack_q2_slice_f32_scalar(
        packed_bytes,
        scale_f32,
        zero_f32,
        group_size,
        total_elems,
        &mut out,
    );
    out
}

/// Hardware `AVX-512F` 16-wide register-blocked `packed_q2` GEMM kernel.
///
/// # Safety
/// - The host CPU must support `avx512f`.
/// - `cols` and `group_size` must be positive multiples of `16`.
/// - `x_flat.len() >= tokens * cols`, `out.len() >= tokens * rows`,
///   `packed_bytes.len() >= (rows * cols) / 4`, and `scale_f32` / `zero_f32`
///   must contain at least `(rows * cols) / group_size` elements.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
pub unsafe fn packed_q2_linear_f32_avx512_fma(
    x_flat: &[f32],
    tokens: usize,
    cols: usize,
    rows: usize,
    packed_bytes: &[u8],
    scale_f32: &[f32],
    zero_f32: &[f32],
    group_size: usize,
    out: &mut [f32],
) {
    let shifts = _mm512_setr_epi32(
        0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
    );
    let mask3 = _mm512_set1_epi32(0x03);
    let x_ptr = x_flat.as_ptr();
    let p_ptr = packed_bytes.as_ptr();
    let s_ptr = scale_f32.as_ptr();
    let z_ptr = zero_f32.as_ptr();

    for r in 0..rows {
        let row_elem_base = r * cols;
        let mut t = 0usize;

        // 4-token register-blocked GEMM: unpack each 16-wide Q2 ZMM vector ONCE across 4 tokens.
        while t + 4 <= tokens {
            let x0 = x_ptr.add(t * cols);
            let x1 = x_ptr.add((t + 1) * cols);
            let x2 = x_ptr.add((t + 2) * cols);
            let x3 = x_ptr.add((t + 3) * cols);
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut acc2 = _mm512_setzero_ps();
            let mut acc3 = _mm512_setzero_ps();

            let mut c = 0usize;
            while c < cols {
                let idx = row_elem_base + c;
                let packed32 = p_ptr.add(idx >> 2).cast::<i32>().read_unaligned();
                let q_i32 =
                    _mm512_and_si512(_mm512_srlv_epi32(_mm512_set1_epi32(packed32), shifts), mask3);
                let q_f32 = _mm512_cvtepi32_ps(q_i32);

                let g = idx / group_size;
                let w_vec = _mm512_fmadd_ps(
                    q_f32,
                    _mm512_set1_ps(*s_ptr.add(g)),
                    _mm512_set1_ps(*z_ptr.add(g)),
                );

                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(x0.add(c)), w_vec, acc0);
                acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(x1.add(c)), w_vec, acc1);
                acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(x2.add(c)), w_vec, acc2);
                acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(x3.add(c)), w_vec, acc3);
                c += 16;
            }

            out[t * rows + r] = _mm512_reduce_add_ps(acc0);
            out[(t + 1) * rows + r] = _mm512_reduce_add_ps(acc1);
            out[(t + 2) * rows + r] = _mm512_reduce_add_ps(acc2);
            out[(t + 3) * rows + r] = _mm512_reduce_add_ps(acc3);
            t += 4;
        }

        while t < tokens {
            let xt = x_ptr.add(t * cols);
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut c = 0usize;
            while c + 32 <= cols {
                let idx0 = row_elem_base + c;
                let p0 = p_ptr.add(idx0 >> 2).cast::<i32>().read_unaligned();
                let q0 = _mm512_cvtepi32_ps(_mm512_and_si512(
                    _mm512_srlv_epi32(_mm512_set1_epi32(p0), shifts),
                    mask3,
                ));
                let g0 = idx0 / group_size;
                let w0 = _mm512_fmadd_ps(
                    q0,
                    _mm512_set1_ps(*s_ptr.add(g0)),
                    _mm512_set1_ps(*z_ptr.add(g0)),
                );
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(xt.add(c)), w0, acc0);

                let idx1 = idx0 + 16;
                let p1 = p_ptr.add(idx1 >> 2).cast::<i32>().read_unaligned();
                let q1 = _mm512_cvtepi32_ps(_mm512_and_si512(
                    _mm512_srlv_epi32(_mm512_set1_epi32(p1), shifts),
                    mask3,
                ));
                let g1 = idx1 / group_size;
                let w1 = _mm512_fmadd_ps(
                    q1,
                    _mm512_set1_ps(*s_ptr.add(g1)),
                    _mm512_set1_ps(*z_ptr.add(g1)),
                );
                acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(xt.add(c + 16)), w1, acc1);
                c += 32;
            }
            while c < cols {
                let idx = row_elem_base + c;
                let p0 = p_ptr.add(idx >> 2).cast::<i32>().read_unaligned();
                let q0 = _mm512_cvtepi32_ps(_mm512_and_si512(
                    _mm512_srlv_epi32(_mm512_set1_epi32(p0), shifts),
                    mask3,
                ));
                let g = idx / group_size;
                let w0 = _mm512_fmadd_ps(
                    q0,
                    _mm512_set1_ps(*s_ptr.add(g)),
                    _mm512_set1_ps(*z_ptr.add(g)),
                );
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(xt.add(c)), w0, acc0);
                c += 16;
            }
            out[t * rows + r] = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
            t += 1;
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2")]
unsafe fn hsum_m256(v: __m256) -> f32 {
    let hi128 = _mm256_extractf128_ps::<1>(v);
    let lo128 = _mm256_castps256_ps128(v);
    let sum128 = _mm_add_ps(lo128, hi128);
    let swapped = _mm_shuffle_ps::<0x4E>(sum128, sum128);
    let sums = _mm_add_ps(sum128, swapped);
    let high_lane = _mm_shuffle_ps::<0x01>(sums, sums);
    let total = _mm_add_ss(sums, high_lane);
    _mm_cvtss_f32(total)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn packed_q2_linear_f32_avx2_fma(
    x_flat: &[f32],
    tokens: usize,
    cols: usize,
    rows: usize,
    packed_bytes: &[u8],
    scale_f32: &[f32],
    zero_f32: &[f32],
    group_size: usize,
    out: &mut [f32],
) {
    let shifts = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
    let mask3 = _mm256_set1_epi32(0x03);
    let x_ptr = x_flat.as_ptr();

    for t in 0..tokens {
        let x_row_ptr = x_ptr.add(t * cols);
        let out_row = &mut out[t * rows..(t + 1) * rows];
        for (r, out_val) in out_row.iter_mut().enumerate() {
            let row_elem_base = r * cols;
            let mut acc = _mm256_setzero_ps();
            let mut c = 0usize;
            while c < cols {
                let idx = row_elem_base + c;
                let byte_idx = idx >> 2;
                let packed16 = i32::from(packed_bytes[byte_idx])
                    | (i32::from(packed_bytes[byte_idx + 1]) << 8);
                let raw = _mm256_set1_epi32(packed16);
                let shifted = _mm256_srlv_epi32(raw, shifts);
                let q_i32 = _mm256_and_si256(shifted, mask3);
                let q_f32 = _mm256_cvtepi32_ps(q_i32);

                let g = idx / group_size;
                let scale_vec = _mm256_set1_ps(scale_f32[g]);
                let zero_vec = _mm256_set1_ps(zero_f32[g]);
                let w_vec = _mm256_fmadd_ps(q_f32, scale_vec, zero_vec);

                let x_vec = _mm256_loadu_ps(x_row_ptr.add(c));
                acc = _mm256_fmadd_ps(x_vec, w_vec, acc);
                c += 8;
            }
            *out_val = hsum_m256(acc);
        }
    }
}

/// Compute fused `Y = X * W_q2^T` (`[tokens, cols] @ [rows, cols]^T -> [tokens, rows]`) directly
/// from `q2_packed` bytes without materializing a `[rows, cols]` `F32` matrix.
#[allow(clippy::too_many_arguments)]
pub fn packed_q2_linear_f32(
    x_flat: &[f32],
    tokens: usize,
    cols: usize,
    rows: usize,
    packed_bytes: &[u8],
    scale_f32: &[f32],
    zero_f32: &[f32],
    group_size: usize,
) -> Result<Vec<f32>> {
    if group_size == 0 {
        bail!("packed_q2_linear_f32: group_size must be >= 1");
    }
    let total_elems = rows
        .checked_mul(cols)
        .context("packed_q2_linear_f32: rows * cols overflow")?;
    let expected_x = tokens
        .checked_mul(cols)
        .context("packed_q2_linear_f32: tokens * cols overflow")?;
    if x_flat.len() != expected_x {
        bail!(
            "packed_q2_linear_f32: x_flat length {} != tokens({}) * cols({})",
            x_flat.len(),
            tokens,
            cols
        );
    }
    let expected_packed = total_elems.div_ceil(4);
    if packed_bytes.len() < expected_packed {
        bail!(
            "packed_q2_linear_f32: q2_packed length {} < required {}",
            packed_bytes.len(),
            expected_packed
        );
    }
    let num_groups = total_elems.div_ceil(group_size);
    if scale_f32.len() < num_groups || zero_f32.len() < num_groups {
        bail!(
            "packed_q2_linear_f32: q2 scale/zero length ({}/{}) < required groups {}",
            scale_f32.len(),
            zero_f32.len(),
            num_groups
        );
    }

    let out_len = tokens
        .checked_mul(rows)
        .context("packed_q2_linear_f32: tokens * rows overflow")?;
    let mut out = vec![0.0_f32; out_len];
    if out_len == 0 || cols == 0 {
        return Ok(out);
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f")
            && cols >= 16
            && cols.is_multiple_of(16)
            && group_size >= 16
            && group_size.is_multiple_of(16)
        {
            // SAFETY: Runtime CPU detection verified AVX-512F; all slice lengths were validated
            // above, and `cols % 16 == 0` with `group_size % 16 == 0` ensures aligned 16-wide ZMM chunks.
            unsafe {
                packed_q2_linear_f32_avx512_fma(
                    x_flat,
                    tokens,
                    cols,
                    rows,
                    packed_bytes,
                    scale_f32,
                    zero_f32,
                    group_size,
                    &mut out,
                );
            }
            return Ok(out);
        }
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && cols >= 8
            && cols.is_multiple_of(8)
            && group_size >= 8
            && group_size.is_multiple_of(8)
        {
            // SAFETY: Runtime CPU detection verified AVX2 and FMA; all slice lengths were validated
            // above, and `cols % 8 == 0` with `group_size % 8 == 0` ensures aligned 8-wide chunks.
            unsafe {
                packed_q2_linear_f32_avx2_fma(
                    x_flat,
                    tokens,
                    cols,
                    rows,
                    packed_bytes,
                    scale_f32,
                    zero_f32,
                    group_size,
                    &mut out,
                );
            }
            return Ok(out);
        }
    }

    for t in 0..tokens {
        let x_row = &x_flat[t * cols..(t + 1) * cols];
        let out_row = &mut out[t * rows..(t + 1) * rows];
        for (r, out_val) in out_row.iter_mut().enumerate() {
            let row_base = r * cols;
            let mut acc = 0.0_f32;
            for (c, &xv) in x_row.iter().enumerate() {
                let idx = row_base + c;
                let q = f32::from((packed_bytes[idx >> 2] >> ((idx & 3) * 2)) & 0x03);
                let g = idx / group_size;
                let w = q * scale_f32[g] + zero_f32[g];
                acc += xv * w;
            }
            *out_val = acc;
        }
    }
    Ok(out)
}

/// Unpack a `packed_q2` asymmetric tensor (`{key}.q2_packed` `U8`, `{key}.q2_scale` `F16`/`F32`,
/// `{key}.q2_zero` `F16`/`F32`, `{key}.q2_meta` `I64`) into `[rows, cols]` `F32` on `device`.
pub fn unpack_q2_packed_tensor(
    packed: &Tensor,
    scales: &Tensor,
    zeros: &Tensor,
    meta: &Tensor,
    device: &Device,
) -> Result<Tensor> {
    let parts = extract_q2_parts(packed, scales, zeros, meta)?;
    let out = unpack_q2_slice_f32(
        &parts.packed_bytes,
        &parts.scale_f32,
        &parts.zero_f32,
        parts.group_size,
        parts.total_elems,
    );
    Ok(Tensor::from_vec(out, (parts.rows, parts.cols), device)?)
}

/// Unpack a `packed_q4` nibble tensor (`{key}.q4_packed` `U8`, `{key}.q4_scale` `F16`/`F32`, `{key}.q4_meta` `I64`)
/// into an `[rows, cols]` `F32` matrix on `device`.
///
/// Format contract matches `vivy1_moe_surgery.py`:
/// - `q4_meta`: `[rows, cols, group_size, total_elems]`
/// - `q4_packed`: `U8` vector of length `ceil(total_elems / 2)` where `low = (b & 0x0F) - 8` and `high = ((b >> 4) & 0x0F) - 8` in `[-8, +7]`
/// - `q4_scale`: per-group scale factor (1 scale per `group_size` elements, default `32`).
pub fn unpack_q4_nibble_tensor(
    packed: &Tensor,
    scales: &Tensor,
    meta: &Tensor,
    device: &Device,
) -> Result<Tensor> {
    let meta_vec = meta
        .flatten_all()?
        .to_dtype(DType::I64)?
        .to_vec1::<i64>()
        .context("failed to read q4_meta i64 vector")?;
    if meta_vec.len() < 4 {
        bail!("q4_meta must have at least 4 elements [rows, cols, group_size, total_elems], got {}", meta_vec.len());
    }
    let rows = usize::try_from(meta_vec[0]).context("invalid rows in q4_meta")?;
    let cols = usize::try_from(meta_vec[1]).context("invalid cols in q4_meta")?;
    let group_size = usize::try_from(meta_vec[2]).context("invalid group_size in q4_meta")?.max(1);
    let total_elems = usize::try_from(meta_vec[3]).context("invalid total_elems in q4_meta")?;
    if rows.saturating_mul(cols) != total_elems {
        bail!("q4_meta dimension mismatch: rows({rows}) * cols({cols}) != total_elems({total_elems})");
    }

    let packed_bytes = packed
        .flatten_all()?
        .to_dtype(DType::U8)?
        .to_vec1::<u8>()
        .context("failed to extract q4_packed u8 bytes")?;
    let scale_f32 = scales
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_vec1::<f32>()
        .context("failed to extract q4_scale f32 values")?;

    let expected_packed = total_elems.div_ceil(2);
    if packed_bytes.len() < expected_packed {
        bail!(
            "q4_packed length {} smaller than required {}",
            packed_bytes.len(),
            expected_packed
        );
    }
    let num_groups = total_elems.div_ceil(group_size);
    if scale_f32.len() < num_groups {
        bail!(
            "q4_scale length {} smaller than required groups {}",
            scale_f32.len(),
            num_groups
        );
    }

    let mut out = vec![0.0_f32; total_elems];
    let full_pairs = total_elems / 2;
    for (pair_idx, &b) in packed_bytes.iter().enumerate().take(full_pairs) {
        let q_low = f32::from((b & 0x0F) as i8 - 8);
        let q_high = f32::from(((b >> 4) & 0x0F) as i8 - 8);
        let idx0 = pair_idx * 2;
        let idx1 = idx0 + 1;
        out[idx0] = q_low * scale_f32[idx0 / group_size];
        out[idx1] = q_high * scale_f32[idx1 / group_size];
    }
    if total_elems % 2 == 1 {
        let last_idx = total_elems - 1;
        let b = packed_bytes[full_pairs];
        let q_low = f32::from((b & 0x0F) as i8 - 8);
        out[last_idx] = q_low * scale_f32[last_idx / group_size];
    }

    Ok(Tensor::from_vec(out, (rows, cols), device)?)
}

/// Quantize a floating-point residual tensor to a symmetric discrete grid (`levels_max = 1.0` for 2-bit mid-plane in 6-bit mode,
/// or `levels_max = 127.0` for INT8 residual in 8-bit mode).
fn quantize_residual_plane(t: &Tensor, levels_max: f32) -> Result<Tensor> {
    let f32_t = t.to_dtype(DType::F32)?;
    let shape = f32_t. dims().to_vec();
    let flat = f32_t.flatten_all()?.to_vec1::<f32>()?;
    if flat.is_empty() {
        return Ok(f32_t);
    }
    let max_abs = flat
        .iter()
        .copied()
        .fold(0.0_f32, |acc, v| if v.is_finite() { acc.max(v.abs()) } else { acc });
    if max_abs <= 1e-9 {
        return Ok(f32_t);
    }
    let scale = max_abs / levels_max.max(1.0);
    let inv_scale = 1.0 / scale;
    let quantized: Vec<f32> = flat
        .into_iter()
        .map(|v| {
            if !v.is_finite() {
                0.0
            } else {
                (v * inv_scale).round().clamp(-levels_max, levels_max) * scale
            }
        })
        .collect();
    Ok(Tensor::from_vec(quantized, shape.as_slice(), t.device())?)
}

#[derive(Debug, Clone)]
pub struct ExpertShardDescriptor {
    pub expert_id: u32,
    pub depth_stage: u8,
    pub params_billions: f64,
    pub base_q4_path: PathBuf,
    pub residual_q8_path: Option<PathBuf>,
    pub expected_base_sha256: Option<String>,
    pub expected_residual_sha256: Option<String>,
}

#[derive(Debug)]
pub struct LoadedBaseShard {
    pub expert_id: u32,
    pub tensors: HashMap<String, Tensor>,
    pub resident_bytes: u64,
}

#[derive(Debug)]
pub struct LoadedResidualSlice {
    pub expert_id: u32,
    pub tensors: HashMap<String, Tensor>,
    pub resident_bytes: u64,
}

#[derive(Debug, Clone)]
pub struct ActiveExpertHandle {
    pub expert_id: u32,
    pub tier: MacroExpertTier,
    pub base: Arc<LoadedBaseShard>,
    pub residual: Option<Arc<LoadedResidualSlice>>,
}

impl ActiveExpertHandle {
    /// Resolve `weight_key` from a pre-unpacked tensor (`pager_f32`),
    /// native `packed_q2` (`{weight_key}.q2_packed`, `.q2_scale`, `.q2_zero`, `.q2_meta`),
    /// OR native `packed_q4` (`{weight_key}.q4_packed`, `.q4_scale`, `.q4_meta`).
    pub fn resolve_base_weight_f32(&self, weight_key: &str, device: &Device) -> Result<Tensor> {
        if let Some(w_base) = self.base.tensors.get(weight_key) {
            return Ok(w_base.to_dtype(DType::F32)?);
        }
        let q2_packed_key = format!("{weight_key}.q2_packed");
        let q2_scale_key = format!("{weight_key}.q2_scale");
        let q2_zero_key = format!("{weight_key}.q2_zero");
        let q2_meta_key = format!("{weight_key}.q2_meta");
        if let (Some(packed), Some(scales), Some(zeros), Some(meta)) = (
            self.base.tensors.get(&q2_packed_key),
            self.base.tensors.get(&q2_scale_key),
            self.base.tensors.get(&q2_zero_key),
            self.base.tensors.get(&q2_meta_key),
        ) {
            return unpack_q2_packed_tensor(packed, scales, zeros, meta, device);
        }
        let packed_key = format!("{weight_key}.q4_packed");
        let scale_key = format!("{weight_key}.q4_scale");
        let meta_key = format!("{weight_key}.q4_meta");
        if let (Some(packed), Some(scales), Some(meta)) = (
            self.base.tensors.get(&packed_key),
            self.base.tensors.get(&scale_key),
            self.base.tensors.get(&meta_key),
        ) {
            return unpack_q4_nibble_tensor(packed, scales, meta, device);
        }
        bail!(
            "missing base weight '{weight_key}' (or '{q2_packed_key}' / '{packed_key}') in expert {}",
            self.expert_id
        )
    }

    /// List logical weight keys available in this expert shard (stripping `.q2_packed` / `.q4_packed` suffixes).
    #[must_use]
    pub fn available_weight_keys(&self) -> Vec<String> {
        let mut keys = Vec::new();
        for k in self.base.tensors.keys() {
            if let Some(stripped) = k.strip_suffix(".q2_packed") {
                keys.push(stripped.to_string());
            } else if let Some(stripped) = k.strip_suffix(".q4_packed") {
                keys.push(stripped.to_string());
            } else if !k.ends_with(".q2_scale")
                && !k.ends_with(".q2_zero")
                && !k.ends_with(".q2_meta")
                && !k.ends_with(".q4_scale")
                && !k.ends_with(".q4_meta")
            {
                keys.push(k.clone());
            }
        }
        keys.sort();
        keys.dedup();
        keys
    }

    /// Apply `Y = X * W_base^T (+ residual Split Dot-Product)` at a specific precision rung:
    /// - `Base2Bit (2)` / `Base4Bit (4)`: Raw quantized base only (Routine stream).
    /// - `StandbyWarm6Bit (6)` / `ActiveHot8Bit (8)` / `ActiveUltra16Bit (16)`: Split Dot-Product with `res_q8` / `FP16` residual.
    pub fn apply_linear_with_precision(
        &self,
        x: &Tensor,
        weight_key: &str,
        precision: ExpertOperatingPrecision,
    ) -> Result<Tensor> {
        let x_f32 = x.to_dtype(DType::F32)?;
        let q2_packed_key = format!("{weight_key}.q2_packed");
        let q2_scale_key = format!("{weight_key}.q2_scale");
        let q2_zero_key = format!("{weight_key}.q2_zero");
        let q2_meta_key = format!("{weight_key}.q2_meta");

        let mut out = if x_f32.device().is_cpu() && !self.base.tensors.contains_key(weight_key) {
            if let (Some(packed), Some(scales), Some(zeros), Some(meta)) = (
                self.base.tensors.get(&q2_packed_key),
                self.base.tensors.get(&q2_scale_key),
                self.base.tensors.get(&q2_zero_key),
                self.base.tensors.get(&q2_meta_key),
            ) {
                let parts = extract_q2_parts(packed, scales, zeros, meta)?;
                let dims = x_f32.dims();
                if dims.len() < 2 {
                    bail!("expected input tensor with rank >= 2, got shape {dims:?}");
                }
                let in_cols = *dims.last().context("empty tensor dims")?;
                if in_cols != parts.cols {
                    bail!(
                        "input dim mismatch for '{weight_key}': x cols ({in_cols}) != weight cols ({})",
                        parts.cols
                    );
                }
                let tokens: usize = dims[..dims.len() - 1].iter().product();
                let x_flat = x_f32.contiguous()?.flatten_all()?.to_vec1::<f32>()?;
                let y_flat = packed_q2_linear_f32(
                    &x_flat,
                    tokens,
                    parts.cols,
                    parts.rows,
                    &parts.packed_bytes,
                    &parts.scale_f32,
                    &parts.zero_f32,
                    parts.group_size,
                )?;
                let mut out_shape = dims.to_vec();
                if let Some(last) = out_shape.last_mut() {
                    *last = parts.rows;
                }
                Tensor::from_vec(y_flat, out_shape.as_slice(), x_f32.device())?
            } else {
                let w_base = self.resolve_base_weight_f32(weight_key, x_f32.device())?;
                x_f32.matmul(&w_base.t()?)?
            }
        } else {
            let w_base = self.resolve_base_weight_f32(weight_key, x_f32.device())?;
            x_f32.matmul(&w_base.t()?)?
        };

        if matches!(
            precision,
            ExpertOperatingPrecision::Base2Bit | ExpertOperatingPrecision::Base4Bit
        ) {
            return Ok(out);
        }

        if let Some(res) = &self.residual {
            let u_key = format!("{weight_key}.res_u");
            let v_key = format!("{weight_key}.res_v");
            let delta_key = format!("{weight_key}.res_delta");

            if let (Some(res_u), Some(res_v)) = (res.tensors.get(&u_key), res.tensors.get(&v_key)) {
                let (u_eff, v_eff) = match precision {
                    ExpertOperatingPrecision::Base2Bit | ExpertOperatingPrecision::Base4Bit => {
                        unreachable!()
                    }
                    ExpertOperatingPrecision::StandbyWarm6Bit => (
                        quantize_residual_plane(res_u, 15.0)?,
                        quantize_residual_plane(res_v, 15.0)?,
                    ),
                    ExpertOperatingPrecision::ActiveHot8Bit => (
                        quantize_residual_plane(res_u, 127.0)?,
                        quantize_residual_plane(res_v, 127.0)?,
                    ),
                    ExpertOperatingPrecision::ActiveUltra16Bit => (
                        res_u.to_dtype(DType::F32)?,
                        res_v.to_dtype(DType::F32)?,
                    ),
                };
                let low_rank = x_f32.matmul(&v_eff.t()?)?.matmul(&u_eff.t()?)?;
                out = (out + low_rank)?;
            } else if let Some(res_delta) = res.tensors.get(&delta_key) {
                let delta_eff = match precision {
                    ExpertOperatingPrecision::Base2Bit | ExpertOperatingPrecision::Base4Bit => {
                        unreachable!()
                    }
                    ExpertOperatingPrecision::StandbyWarm6Bit => {
                        quantize_residual_plane(res_delta, 15.0)?
                    }
                    ExpertOperatingPrecision::ActiveHot8Bit => {
                        quantize_residual_plane(res_delta, 127.0)?
                    }
                    ExpertOperatingPrecision::ActiveUltra16Bit => {
                        res_delta.to_dtype(DType::F32)?
                    }
                };
                let delta = x_f32.matmul(&delta_eff.t()?)?;
                out = (out + delta)?;
            }
        }
        Ok(out)
    }

    /// Apply `Y = X * W_base^T (+ full residual correction if promoted to ActiveMediumCompressed)`.
    pub fn apply_linear(&self, x: &Tensor, weight_key: &str) -> Result<Tensor> {
        let default_prec = if self.residual.is_some() {
            ExpertOperatingPrecision::ActiveUltra16Bit
        } else {
            ExpertOperatingPrecision::Base4Bit
        };
        self.apply_linear_with_precision(x, weight_key, default_prec)
    }
}

#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
pub struct PagingTelemetry {
    pub resident_bytes: u64,
    pub memory_budget_bytes: u64,
    pub active_count: usize,
    pub warm_count: usize,
    pub standby_mapped_count: usize,
    pub ssd_to_warm_loads: u64,
    pub warm_to_active_promotions: u64,
    pub demotions_to_warm: u64,
    pub evictions_to_ssd: u64,
}

fn tensor_map_bytes(tensors: &HashMap<String, Tensor>) -> u64 {
    tensors
        .values()
        .map(|t| (t.elem_count() as u64).saturating_mul(t.dtype().size_in_bytes() as u64))
        .sum()
}

fn verify_optional_sha256(path: &Path, expected: Option<&str>) -> Result<()> {
    let Some(exp) = expected else {
        return Ok(());
    };
    let file =
        File::open(path).with_context(|| format!("failed to open {} for SHA-256", path.display()))?;
    let mut reader = BufReader::new(file);
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let actual = hex::encode(hasher.finalize());
    let expected_norm = exp.trim().to_ascii_lowercase();
    if actual != expected_norm {
        bail!(
            "SHA-256 mismatch for {}: expected {}, got {}",
            path.display(),
            expected_norm,
            actual
        );
    }
    Ok(())
}

fn load_safetensors_verified(
    path: &Path,
    expected_sha: Option<&str>,
    device: &Device,
) -> Result<(HashMap<String, Tensor>, u64)> {
    verify_optional_sha256(path, expected_sha)?;
    let tensors = candle_core::safetensors::load(path, device)
        .map_err(|e| anyhow::anyhow!("failed to load safetensors {}: {e}", path.display()))?;
    let bytes = tensor_map_bytes(&tensors);
    Ok((tensors, bytes))
}

fn map_file_readonly(path: &Path) -> Result<Arc<Mmap>> {
    let file = File::open(path)
        .with_context(|| format!("failed to open {} for read-only mmap", path.display()))?;
    // SAFETY: `file` was opened read-only for a canonicalized immutable safetensors shard;
    // the resulting `Mmap` is only ever read as raw bytes inside OS page cache.
    let mmap = unsafe { Mmap::map(&file) }
        .with_context(|| format!("failed to mmap {}", path.display()))?;
    Ok(Arc::new(mmap))
}

struct PagerState {
    memory_budget_bytes: u64,
    resident_bytes: u64,
    access_tick: AtomicU64,
    registry: HashMap<u32, ExpertShardDescriptor>,
    tiers: HashMap<u32, MacroExpertTier>,
    last_used_ticks: HashMap<u32, Arc<AtomicU64>>,
    warm_bases: HashMap<u32, Arc<LoadedBaseShard>>,
    active_residuals: HashMap<u32, Arc<LoadedResidualSlice>>,
    standby_mmaps: HashMap<u32, Arc<Mmap>>,
    stats: PagingTelemetry,
}

impl PagerState {
    fn touch_expert(&self, expert_id: u32) {
        let next = self.access_tick.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some(slot) = self.last_used_ticks.get(&expert_id) {
            slot.store(next, Ordering::Relaxed);
        }
    }

    fn evict_lru_for_space(&mut self, needed_bytes: u64, protected_id: u32) -> Result<()> {
        if needed_bytes > self.memory_budget_bytes {
            bail!(
                "shard size ({needed_bytes} B) exceeds total pager memory budget ({} B)",
                self.memory_budget_bytes
            );
        }

        // First evict oldest non-active warm shards; if still tight, evict oldest active shards.
        for allow_active in [false, true] {
            while self.resident_bytes.saturating_add(needed_bytes) > self.memory_budget_bytes {
                let candidate = self
                    .warm_bases
                    .keys()
                    .copied()
                    .filter(|&id| id != protected_id)
                    .filter(|id| allow_active || !self.active_residuals.contains_key(id))
                    .min_by_key(|id| {
                        self.last_used_ticks
                            .get(id)
                            .map_or(0, |t| t.load(Ordering::Relaxed))
                    });

                let Some(evict_id) = candidate else {
                    break;
                };
                self.evict_resident_entry(evict_id, MacroExpertTier::StandbySsdQ4)?;
            }
            if self.resident_bytes.saturating_add(needed_bytes) <= self.memory_budget_bytes {
                return Ok(());
            }
        }

        bail!(
            "unable to free enough resident memory for {needed_bytes} B (resident={}, budget={})",
            self.resident_bytes,
            self.memory_budget_bytes
        )
    }

    fn evict_resident_entry(
        &mut self,
        expert_id: u32,
        target_ssd_tier: MacroExpertTier,
    ) -> Result<u64> {
        let mut freed = 0u64;
        if let Some(res) = self.active_residuals.remove(&expert_id) {
            freed = freed.saturating_add(res.resident_bytes);
        }
        if let Some(base) = self.warm_bases.remove(&expert_id) {
            freed = freed.saturating_add(base.resident_bytes);
        }
        self.resident_bytes = self.resident_bytes.saturating_sub(freed);
        if freed > 0 {
            self.stats.evictions_to_ssd = self.stats.evictions_to_ssd.saturating_add(1);
        }

        match target_ssd_tier {
            MacroExpertTier::StandbySsdQ4 => {
                if !self.standby_mmaps.contains_key(&expert_id) {
                    if let Some(desc) = self.registry.get(&expert_id) {
                        let mmap = map_file_readonly(&desc.base_q4_path)?;
                        self.standby_mmaps.insert(expert_id, mmap);
                    }
                }
                self.tiers.insert(expert_id, MacroExpertTier::StandbySsdQ4);
            }
            MacroExpertTier::ColdSsdArchive => {
                self.standby_mmaps.remove(&expert_id);
                self.tiers.insert(expert_id, MacroExpertTier::ColdSsdArchive);
            }
            _ => bail!("invalid SSD eviction target tier: {}", target_ssd_tier.as_str()),
        }
        Ok(freed)
    }
}

pub struct DeepMoEExpertPager {
    device: Device,
    state: RwLock<PagerState>,
}

impl DeepMoEExpertPager {
    #[must_use]
    pub fn new(device: Device, memory_budget_bytes: u64) -> Self {
        Self {
            device,
            state: RwLock::new(PagerState {
                memory_budget_bytes,
                resident_bytes: 0,
                access_tick: AtomicU64::new(0),
                registry: HashMap::new(),
                tiers: HashMap::new(),
                last_used_ticks: HashMap::new(),
                warm_bases: HashMap::new(),
                active_residuals: HashMap::new(),
                standby_mmaps: HashMap::new(),
                stats: PagingTelemetry {
                    memory_budget_bytes,
                    ..PagingTelemetry::default()
                },
            }),
        }
    }

    pub fn register_shard(&self, mut desc: ExpertShardDescriptor) -> Result<()> {
        let canon_base = std::fs::canonicalize(&desc.base_q4_path).with_context(|| {
            format!(
                "missing or uncanonicalizable base shard for expert {}: {}",
                desc.expert_id,
                desc.base_q4_path.display()
            )
        })?;
        if !canon_base.is_file() {
            bail!("base shard path is not a file: {}", canon_base.display());
        }
        desc.base_q4_path = canon_base;

        if let Some(res_path) = desc.residual_q8_path.take() {
            let canon_res = std::fs::canonicalize(&res_path).with_context(|| {
                format!(
                    "missing or uncanonicalizable residual shard for expert {}: {}",
                    desc.expert_id,
                    res_path.display()
                )
            })?;
            if !canon_res.is_file() {
                bail!("residual shard path is not a file: {}", canon_res.display());
            }
            desc.residual_q8_path = Some(canon_res);
        }

        let id = desc.expert_id;
        let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
        st.registry.insert(id, desc);
        st.tiers.entry(id).or_insert(MacroExpertTier::ColdSsdArchive);
        st.last_used_ticks
            .entry(id)
            .or_insert_with(|| Arc::new(AtomicU64::new(0)));
        Ok(())
    }

    pub fn stage_standby_ssd(&self, expert_id: u32) -> Result<()> {
        let base_path = {
            let st = self.state.read().unwrap_or_else(PoisonError::into_inner);
            st.registry
                .get(&expert_id)
                .with_context(|| format!("unregistered expert {expert_id}"))?
                .base_q4_path
                .clone()
        };

        // Pre-map outside lock so concurrent readers stay unblocked.
        let mmap = map_file_readonly(&base_path)?;

        let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
        let _ = st.evict_resident_entry(expert_id, MacroExpertTier::StandbySsdQ4)?;
        st.standby_mmaps.entry(expert_id).or_insert(mmap);
        st.tiers.insert(expert_id, MacroExpertTier::StandbySsdQ4);
        Ok(())
    }

    pub fn promote_to_warm(
        &self,
        expert_id: u32,
        target_tier: MacroExpertTier,
    ) -> Result<Arc<LoadedBaseShard>> {
        if !matches!(
            target_tier,
            MacroExpertTier::WarmVramQ4 | MacroExpertTier::WarmRamQ4
        ) {
            bail!(
                "promote_to_warm requires WarmVramQ4 or WarmRamQ4, got {}",
                target_tier.as_str()
            );
        }

        let desc = {
            let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
            if let Some(existing_base) = st.warm_bases.get(&expert_id).map(Arc::clone) {
                if let Some(res) = st.active_residuals.remove(&expert_id) {
                    st.resident_bytes = st.resident_bytes.saturating_sub(res.resident_bytes);
                    st.stats.demotions_to_warm = st.stats.demotions_to_warm.saturating_add(1);
                }
                st.tiers.insert(expert_id, target_tier);
                st.touch_expert(expert_id);
                return Ok(existing_base);
            }
            st.registry
                .get(&expert_id)
                .with_context(|| format!("unregistered expert {expert_id}"))?
                .clone()
        };

        // File I/O & SHA-256 verification strictly outside lock.
        let (tensors, base_bytes) = load_safetensors_verified(
            &desc.base_q4_path,
            desc.expected_base_sha256.as_deref(),
            &self.device,
        )?;
        let loaded = Arc::new(LoadedBaseShard {
            expert_id,
            tensors,
            resident_bytes: base_bytes,
        });

        let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
        if let Some(existing_base) = st.warm_bases.get(&expert_id).map(Arc::clone) {
            st.tiers.insert(expert_id, target_tier);
            st.touch_expert(expert_id);
            return Ok(existing_base);
        }

        st.evict_lru_for_space(base_bytes, expert_id)?;
        st.standby_mmaps.remove(&expert_id);
        st.warm_bases.insert(expert_id, Arc::clone(&loaded));
        st.resident_bytes = st.resident_bytes.saturating_add(base_bytes);
        st.tiers.insert(expert_id, target_tier);
        st.stats.ssd_to_warm_loads = st.stats.ssd_to_warm_loads.saturating_add(1);
        st.touch_expert(expert_id);
        Ok(loaded)
    }

    pub fn promote_to_active(&self, expert_id: u32) -> Result<ActiveExpertHandle> {
        // Ensure base shard is warm/resident first.
        let base = {
            let st = self.state.read().unwrap_or_else(PoisonError::into_inner);
            st.warm_bases.get(&expert_id).map(Arc::clone)
        };
        let base = match base {
            Some(b) => b,
            None => self.promote_to_warm(expert_id, MacroExpertTier::WarmRamQ4)?,
        };

        let (already_res, res_desc) = {
            let st = self.state.read().unwrap_or_else(PoisonError::into_inner);
            let existing = st.active_residuals.get(&expert_id).map(Arc::clone);
            let desc = st
                .registry
                .get(&expert_id)
                .with_context(|| format!("unregistered expert {expert_id}"))?
                .clone();
            (existing, desc)
        };

        if let Some(res) = already_res {
            let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
            st.tiers
                .insert(expert_id, MacroExpertTier::ActiveMediumCompressed);
            st.touch_expert(expert_id);
            return Ok(ActiveExpertHandle {
                expert_id,
                tier: MacroExpertTier::ActiveMediumCompressed,
                base,
                residual: Some(res),
            });
        }

        let loaded_res = if let Some(res_path) = &res_desc.residual_q8_path {
            let (tensors, res_bytes) = load_safetensors_verified(
                res_path,
                res_desc.expected_residual_sha256.as_deref(),
                &self.device,
            )?;
            Some(Arc::new(LoadedResidualSlice {
                expert_id,
                tensors,
                resident_bytes: res_bytes,
            }))
        } else {
            None
        };

        let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
        if let Some(res) = loaded_res {
            if let Some(existing) = st.active_residuals.get(&expert_id).map(Arc::clone) {
                st.tiers
                    .insert(expert_id, MacroExpertTier::ActiveMediumCompressed);
                st.touch_expert(expert_id);
                return Ok(ActiveExpertHandle {
                    expert_id,
                    tier: MacroExpertTier::ActiveMediumCompressed,
                    base,
                    residual: Some(existing),
                });
            }
            st.evict_lru_for_space(res.resident_bytes, expert_id)?;
            st.resident_bytes = st.resident_bytes.saturating_add(res.resident_bytes);
            st.active_residuals.insert(expert_id, Arc::clone(&res));
            st.tiers
                .insert(expert_id, MacroExpertTier::ActiveMediumCompressed);
            st.stats.warm_to_active_promotions =
                st.stats.warm_to_active_promotions.saturating_add(1);
            st.touch_expert(expert_id);
            Ok(ActiveExpertHandle {
                expert_id,
                tier: MacroExpertTier::ActiveMediumCompressed,
                base,
                residual: Some(res),
            })
        } else {
            st.tiers
                .insert(expert_id, MacroExpertTier::ActiveMediumCompressed);
            st.stats.warm_to_active_promotions =
                st.stats.warm_to_active_promotions.saturating_add(1);
            st.touch_expert(expert_id);
            Ok(ActiveExpertHandle {
                expert_id,
                tier: MacroExpertTier::ActiveMediumCompressed,
                base,
                residual: None,
            })
        }
    }

    pub fn demote_to_warm(&self, expert_id: u32) -> Result<u64> {
        let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
        if !st.registry.contains_key(&expert_id) {
            bail!("unregistered expert {expert_id}");
        }
        let freed = if let Some(res) = st.active_residuals.remove(&expert_id) {
            let b = res.resident_bytes;
            st.resident_bytes = st.resident_bytes.saturating_sub(b);
            st.stats.demotions_to_warm = st.stats.demotions_to_warm.saturating_add(1);
            b
        } else {
            0
        };
        if st.warm_bases.contains_key(&expert_id) {
            st.tiers.insert(expert_id, MacroExpertTier::WarmRamQ4);
        }
        Ok(freed)
    }

    pub fn evict_to_standby_ssd(&self, expert_id: u32) -> Result<u64> {
        let base_path = {
            let st = self.state.read().unwrap_or_else(PoisonError::into_inner);
            st.registry
                .get(&expert_id)
                .with_context(|| format!("unregistered expert {expert_id}"))?
                .base_q4_path
                .clone()
        };
        let mmap = map_file_readonly(&base_path)?;
        let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
        st.standby_mmaps.entry(expert_id).or_insert(mmap);
        st.evict_resident_entry(expert_id, MacroExpertTier::StandbySsdQ4)
    }

    /// Lock-free read fast path when expert is resident (`Warm*` or `Active*`), promoting on miss.
    pub fn acquire_expert(&self, expert_id: u32) -> Result<ActiveExpertHandle> {
        {
            let st = self.state.read().unwrap_or_else(PoisonError::into_inner);
            if let Some(base) = st.warm_bases.get(&expert_id) {
                st.touch_expert(expert_id);
                let tier = st
                    .tiers
                    .get(&expert_id)
                    .copied()
                    .unwrap_or(MacroExpertTier::WarmRamQ4);
                let residual = st.active_residuals.get(&expert_id).map(Arc::clone);
                return Ok(ActiveExpertHandle {
                    expert_id,
                    tier,
                    base: Arc::clone(base),
                    residual,
                });
            }
        }
        let base = self.promote_to_warm(expert_id, MacroExpertTier::WarmRamQ4)?;
        Ok(ActiveExpertHandle {
            expert_id,
            tier: MacroExpertTier::WarmRamQ4,
            base,
            residual: None,
        })
    }

    /// Reconcile registered shards against a `DeepMoE100BGovernor` placement plan.
    ///
    /// Executes demotions/evictions before promotions so resident memory never spikes past budget.
    pub fn apply_governor_plan(&self, receipt: &DeepMoE100BPlanReceipt) -> Result<PagingTelemetry> {
        // Snapshot only registered shards present in receipt.
        let targets: Vec<(u32, MacroExpertTier)> = {
            let st = self.state.read().unwrap_or_else(PoisonError::into_inner);
            receipt
                .placements
                .iter()
                .filter(|p| st.registry.contains_key(&p.expert_id))
                .map(|p| (p.expert_id, p.tier))
                .collect()
        };

        // Pass 1: Demote/evict shards moving to lower residency (larger enum discriminant).
        for &(expert_id, target_tier) in &targets {
            let cur_tier = {
                let st = self.state.read().unwrap_or_else(PoisonError::into_inner);
                st.tiers
                    .get(&expert_id)
                    .copied()
                    .unwrap_or(MacroExpertTier::ColdSsdArchive)
            };
            if (target_tier as u8) > (cur_tier as u8) {
                match target_tier {
                    MacroExpertTier::WarmVramQ4 | MacroExpertTier::WarmRamQ4 => {
                        let _ = self.demote_to_warm(expert_id)?;
                    }
                    MacroExpertTier::StandbySsdQ4 => {
                        let _ = self.evict_to_standby_ssd(expert_id)?;
                    }
                    MacroExpertTier::ColdSsdArchive => {
                        let mut st = self.state.write().unwrap_or_else(PoisonError::into_inner);
                        let _ = st.evict_resident_entry(expert_id, MacroExpertTier::ColdSsdArchive)?;
                    }
                    MacroExpertTier::ActiveMediumCompressed => {}
                }
            }
        }

        // Pass 2: Stage StandbySsdQ4 + lookahead prefetch hints.
        for &(expert_id, target_tier) in &targets {
            if target_tier == MacroExpertTier::StandbySsdQ4 {
                self.stage_standby_ssd(expert_id)?;
            }
        }
        for &hint_id in &receipt.lookahead_prefetch_queue {
            let is_cold_registered = {
                let st = self.state.read().unwrap_or_else(PoisonError::into_inner);
                st.registry.contains_key(&hint_id)
                    && matches!(
                        st.tiers.get(&hint_id).copied(),
                        Some(MacroExpertTier::ColdSsdArchive) | None
                    )
            };
            if is_cold_registered {
                self.stage_standby_ssd(hint_id)?;
            }
        }

        // Pass 3: Promote Warm (VRAM / RAM) tiers.
        for &(expert_id, target_tier) in &targets {
            if matches!(
                target_tier,
                MacroExpertTier::WarmVramQ4 | MacroExpertTier::WarmRamQ4
            ) {
                let _ = self.promote_to_warm(expert_id, target_tier)?;
            }
        }

        // Pass 4: Promote ActiveMediumCompressed tier.
        for &(expert_id, target_tier) in &targets {
            if target_tier == MacroExpertTier::ActiveMediumCompressed {
                let _ = self.promote_to_active(expert_id)?;
            }
        }

        Ok(self.telemetry())
    }

    #[must_use]
    pub fn telemetry(&self) -> PagingTelemetry {
        let st = self.state.read().unwrap_or_else(PoisonError::into_inner);
        PagingTelemetry {
            resident_bytes: st.resident_bytes,
            memory_budget_bytes: st.memory_budget_bytes,
            active_count: st.active_residuals.len(),
            warm_count: st.warm_bases.len(),
            standby_mapped_count: st.standby_mmaps.len(),
            ssd_to_warm_loads: st.stats.ssd_to_warm_loads,
            warm_to_active_promotions: st.stats.warm_to_active_promotions,
            demotions_to_warm: st.stats.demotions_to_warm,
            evictions_to_ssd: st.stats.evictions_to_ssd,
        }
    }

    /// Execute one subtask matrix projection under `task_tier` and immediately demote `res_q8`
    /// back to `2-bit Warm RAM` after `DeepActive8Bit` so peak RAM never accumulates across subtasks.
    pub fn execute_subtask_and_demote(
        &self,
        expert_id: u32,
        x: &Tensor,
        weight_key: &str,
        task_tier: cautreo_wvs::TaskTier,
    ) -> Result<(Tensor, cautreo_wvs::PrecisionTelemetryC)> {
        match task_tier {
            cautreo_wvs::TaskTier::Routine2Bit => {
                let handle = self.acquire_expert(expert_id)?;
                let out = handle.apply_linear_with_precision(
                    x,
                    weight_key,
                    ExpertOperatingPrecision::Base2Bit,
                )?;
                let telem = self.telemetry();
                Ok((
                    out,
                    cautreo_wvs::PrecisionTelemetryC {
                        active_bits: 2,
                        task_tier: task_tier as u8,
                        _pad: [0; 2],
                        expert_id,
                        resident_bytes: telem.resident_bytes,
                        q2_vs_q8_rel_diff: 0.0,
                        vm11_collision_ratio: 0.0,
                        demoted_after_subtask: 0,
                        _reserved: 0,
                    },
                ))
            }
            cautreo_wvs::TaskTier::DeepActive8Bit => {
                let handle = self.promote_to_active(expert_id)?;
                let out_res = handle.apply_linear_with_precision(
                    x,
                    weight_key,
                    ExpertOperatingPrecision::ActiveHot8Bit,
                );
                let resident_during_active = self.telemetry().resident_bytes;
                let _ = self.demote_to_warm(expert_id)?;
                let out = out_res?;

                let q2_vs_q8_rel_diff = if handle.residual.is_some() {
                    if let Ok(out_2bit) = handle.apply_linear_with_precision(
                        x,
                        weight_key,
                        ExpertOperatingPrecision::Base2Bit,
                    ) {
                        let norm_8 = out
                            .to_dtype(DType::F32)?
                            .sqr()?
                            .sum_all()?
                            .to_scalar::<f32>()?
                            .sqrt();
                        let diff_norm = (&out - &out_2bit)?
                            .to_dtype(DType::F32)?
                            .sqr()?
                            .sum_all()?
                            .to_scalar::<f32>()?
                            .sqrt();
                        if norm_8 > 1e-8 {
                            diff_norm / norm_8
                        } else {
                            diff_norm
                        }
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };

                Ok((
                    out,
                    cautreo_wvs::PrecisionTelemetryC {
                        active_bits: 8,
                        task_tier: task_tier as u8,
                        _pad: [0; 2],
                        expert_id,
                        resident_bytes: resident_during_active,
                        q2_vs_q8_rel_diff,
                        vm11_collision_ratio: 0.0,
                        demoted_after_subtask: 1,
                        _reserved: 0,
                    },
                ))
            }
        }
    }

    /// Guarded expert execution backed by [`vivy_latent_loop::NpsReverseAuditor`]:
    /// - `Allow`: runs at requested `2-bit` (`Routine2Bit`) or `8-bit` (`DeepActive8Bit`).
    /// - `Escalate8Bit`: automatically upgrades from `2-bit Base` to `8-bit DeepActive`, then auto-demotes.
    /// - `BacktrackKv` | `HaltAndTagMemory`: fails closed without executing the expert projection.
    pub fn execute_with_reverse_supervision(
        &self,
        expert_id: u32,
        x: &Tensor,
        weight_key: &str,
        auditor: &vivy_latent_loop::NpsReverseAuditor,
        input: &vivy_latent_loop::ReverseAuditInput,
        ledger: &vivy_latent_loop::EvidenceLedger,
    ) -> Result<(
        Option<Tensor>,
        Option<cautreo_wvs::PrecisionTelemetryC>,
        vivy_latent_loop::ReverseAuditVerdict,
    )> {
        let verdict = auditor.audit(input, ledger);
        match verdict.intervention {
            vivy_latent_loop::ReverseIntervention::Allow => {
                let tier = if input.active_bits >= 8 {
                    cautreo_wvs::TaskTier::DeepActive8Bit
                } else {
                    cautreo_wvs::TaskTier::Routine2Bit
                };
                let (out, mut telem) =
                    self.execute_subtask_and_demote(expert_id, x, weight_key, tier)?;
                telem.vm11_collision_ratio = input.vm11_collision_ratio;
                Ok((Some(out), Some(telem), verdict))
            }
            vivy_latent_loop::ReverseIntervention::Escalate8Bit => {
                let (out, mut telem) = self.execute_subtask_and_demote(
                    expert_id,
                    x,
                    weight_key,
                    cautreo_wvs::TaskTier::DeepActive8Bit,
                )?;
                telem.vm11_collision_ratio = input.vm11_collision_ratio;
                Ok((Some(out), Some(telem), verdict))
            }
            vivy_latent_loop::ReverseIntervention::BacktrackKv
            | vivy_latent_loop::ReverseIntervention::HaltAndTagMemory => Ok((None, None, verdict)),
        }
    }

    /// Number of shards currently registered in this pager.
    #[must_use]
    pub fn registered_shard_count(&self) -> usize {
        self.state
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .registry
            .len()
    }

    /// Register up to `max_shards` (`0` = all) `packed_q2` shards listed in a
    /// `q2_conversion_manifest.json` file (`entries: [{ dst, q2_sha256 }]`) into `ColdSsdArchive`
    /// with zero eager RAM allocation. Sibling `*_res_q8.safetensors` files are attached when present.
    pub fn register_q2_manifest_file(&self, manifest_path: &Path, max_shards: usize) -> Result<usize> {
        let raw = std::fs::read_to_string(manifest_path)
            .with_context(|| format!("failed to read Q2 manifest {}", manifest_path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&raw)
            .with_context(|| format!("invalid JSON in Q2 manifest {}", manifest_path.display()))?;
        let entries = val
            .get("entries")
            .and_then(|v| v.as_array())
            .context("Q2 manifest missing 'entries' array")?;

        let mut registered = 0usize;
        for entry in entries {
            if max_shards > 0 && registered >= max_shards {
                break;
            }
            let Some(dst_str) = entry.get("dst").and_then(|v| v.as_str()) else {
                continue;
            };
            let dst_path = PathBuf::from(dst_str);
            if !dst_path.is_file() {
                continue;
            }
            let sha_opt = entry
                .get("q2_sha256")
                .and_then(|v| v.as_str())
                .map(ToString::to_string);

            let res_opt = dst_path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_suffix("_base_q2.safetensors"))
                .and_then(|stem| {
                    let cand = dst_path.with_file_name(format!("{stem}_res_q8.safetensors"));
                    if cand.is_file() {
                        Some(cand)
                    } else {
                        None
                    }
                });

            self.register_shard(ExpertShardDescriptor {
                expert_id: registered as u32,
                depth_stage: 0,
                params_billions: 0.25,
                base_q4_path: dst_path,
                residual_q8_path: res_opt,
                expected_base_sha256: sha_opt,
                expected_residual_sha256: None,
            })?;
            registered += 1;
        }
        Ok(registered)
    }
}

/// Routing result selecting a logical Task Pod and concrete NVMe shard ID inside the `packed_q2` pool.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TaskPodRouteDecision {
    pub bundle_id: String,
    pub hot_tier: String,
    pub logical_expert_id: u32,
    pub shard_expert_id: u32,
    pub task_tier: cautreo_wvs::TaskTier,
}

/// Deterministic prompt-to-Task-Pod router backed by [`cautreo_wvs::ExpertBundleManifest`].
#[derive(Debug, Clone)]
pub struct TaskPodRouter {
    manifest: cautreo_wvs::ExpertBundleManifest,
}

impl TaskPodRouter {
    #[must_use]
    pub fn new(manifest: cautreo_wvs::ExpertBundleManifest) -> Self {
        Self { manifest }
    }

    pub fn from_json_file(path: &Path) -> Result<Self> {
        let manifest = cautreo_wvs::ExpertBundleManifest::from_json_file(path)?;
        Ok(Self { manifest })
    }

    #[must_use]
    pub fn manifest(&self) -> &cautreo_wvs::ExpertBundleManifest {
        &self.manifest
    }

    /// Select the best matching Task Pod and map its expert ID into `0..registered_shards`.
    #[must_use]
    pub fn route_prompt(
        &self,
        prompt: &str,
        registered_shards: usize,
        deep_mode: bool,
    ) -> Option<TaskPodRouteDecision> {
        if self.manifest.bundles.is_empty() {
            return None;
        }
        let lower = prompt.to_lowercase();
        let target_pod = if lower.contains("nps")
            || lower.contains("firewall")
            || lower.contains("vm-11")
            || lower.contains("bảo mật")
            || lower.contains("security")
        {
            "pod.core.nps_safety"
        } else if lower.contains("rust")
            || lower.contains("python")
            || lower.contains("code")
            || lower.contains("sql")
            || lower.contains("backend")
            || lower.contains("api")
        {
            "pod.software.backend"
        } else if lower.contains("html")
            || lower.contains("css")
            || lower.contains("react")
            || lower.contains("ui")
            || lower.contains("web")
        {
            "pod.software.web_ui"
        } else if lower.contains("toán")
            || lower.contains("math")
            || lower.contains("xác suất")
            || lower.contains("phương trình")
            || lower.contains("tích phân")
            || lower.contains("số liệu")
        {
            "pod.math.logic_data"
        } else if lower.contains("file")
            || lower.contains("shell")
            || lower.contains("powershell")
            || lower.contains("linux")
            || lower.contains("nvme")
        {
            "pod.ops.file_system"
        } else if lower.contains("văn học")
            || lower.contains("biên tập")
            || lower.contains("truyện")
            || lower.contains("viết bài")
        {
            "pod.creative.editorial"
        } else if lower.contains("tiếng việt")
            || lower.contains("dịch")
            || lower.contains("bạn là ai")
            || lower.contains("tóm tắt")
        {
            "pod.language.vi_multi"
        } else {
            "pod.domain.general_longtail"
        };

        let bundle = self
            .manifest
            .bundles
            .iter()
            .find(|b| b.bundle_id == target_pod)
            .unwrap_or(&self.manifest.bundles[0]);

        let (logical_expert_id, task_tier) = if deep_mode {
            let id = bundle
                .tiers
                .tier_3_deep
                .expert_ids
                .first()
                .or_else(|| bundle.tiers.tier_1_base.expert_ids.first())
                .copied()
                .unwrap_or(0);
            (id, cautreo_wvs::TaskTier::DeepActive8Bit)
        } else {
            let id = bundle
                .tiers
                .tier_1_base
                .expert_ids
                .first()
                .copied()
                .unwrap_or(0);
            (id, cautreo_wvs::TaskTier::Routine2Bit)
        };

        let shard_expert_id = if registered_shards > 0 {
            logical_expert_id % (registered_shards as u32)
        } else {
            0
        };

        Some(TaskPodRouteDecision {
            bundle_id: bundle.bundle_id.clone(),
            hot_tier: bundle.hot_tier.clone(),
            logical_expert_id,
            shard_expert_id,
            task_tier,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::DType;
    use std::sync::atomic::AtomicUsize;

    static TEMP_SEQ: AtomicUsize = AtomicUsize::new(0);

    struct TempDirGuard {
        path: PathBuf,
    }

    impl TempDirGuard {
        fn new(prefix: &str) -> Self {
            let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "{prefix}_{}_{}",
                std::process::id(),
                seq
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create temp test dir");
            Self { path }
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn write_safetensors_and_sha(
        dir: &Path,
        filename: &str,
        tensors: &HashMap<String, Tensor>,
    ) -> (PathBuf, String) {
        let p = dir.join(filename);
        candle_core::safetensors::save(tensors, &p).expect("save safetensors");
        let bytes = std::fs::read(&p).expect("read saved safetensors");
        let sha = hex::encode(Sha256::digest(&bytes));
        (p, sha)
    }

    fn deterministic_matrix(rows: usize, cols: usize, seed_offset: f32) -> Tensor {
        let data: Vec<f32> = (0..(rows * cols))
            .map(|i| ((i as f32 + seed_offset).sin()) * 0.25)
            .collect();
        Tensor::from_vec(data, (rows, cols), &Device::Cpu).expect("tensor")
    }

    #[test]
    fn test_pager_ssd_to_warm_to_active_promotion_and_exact_math() {
        // Declare dir before pager so Rust drops pager (closing Mmap handles) before TempDirGuard cleanup.
        let dir = TempDirGuard::new("vivy_pager_math");
        let w_base = deterministic_matrix(32, 32, 1.0);
        let res_delta = deterministic_matrix(32, 32, 17.0);
        let w_true = (&w_base + &res_delta).expect("sum true weight");

        let mut base_map = HashMap::new();
        base_map.insert("ffn.w".to_string(), w_base.clone());
        let (base_path, base_sha) =
            write_safetensors_and_sha(&dir.path, "exp0_base.safetensors", &base_map);

        let mut res_map = HashMap::new();
        res_map.insert("ffn.w.res_delta".to_string(), res_delta.clone());
        let (res_path, res_sha) =
            write_safetensors_and_sha(&dir.path, "exp0_res.safetensors", &res_map);

        let base_bytes = (32 * 32 * 4) as u64;
        let res_bytes = (32 * 32 * 4) as u64;

        let pager = DeepMoEExpertPager::new(Device::Cpu, 64 * 1024);
        pager
            .register_shard(ExpertShardDescriptor {
                expert_id: 0,
                depth_stage: 0,
                params_billions: 0.75,
                base_q4_path: base_path,
                residual_q8_path: Some(res_path),
                expected_base_sha256: Some(base_sha),
                expected_residual_sha256: Some(res_sha),
            })
            .expect("register shard");

        // 1. Standby SSD: 0 resident bytes, 1 mmap
        pager.stage_standby_ssd(0).expect("stage standby");
        let t1 = pager.telemetry();
        assert_eq!(t1.resident_bytes, 0);
        assert_eq!(t1.standby_mapped_count, 1);

        // 2. Promote to Warm RAM: exact base bytes & matches X * W_base^T
        let x = deterministic_matrix(2, 32, 5.0);
        pager
            .promote_to_warm(0, MacroExpertTier::WarmRamQ4)
            .expect("promote warm");
        let t2 = pager.telemetry();
        assert_eq!(t2.resident_bytes, base_bytes);
        assert_eq!(t2.warm_count, 1);
        assert_eq!(t2.standby_mapped_count, 0);

        let h_warm = pager.acquire_expert(0).expect("acquire warm");
        let y_warm = h_warm.apply_linear(&x, "ffn.w").expect("apply warm");
        let expected_warm = x.matmul(&w_base.t().expect("t")).expect("matmul");
        let diff_warm = (&y_warm - &expected_warm)
            .expect("diff")
            .abs()
            .expect("abs")
            .max(1)
            .expect("max1")
            .max(0)
            .expect("max0")
            .to_scalar::<f32>()
            .expect("scalar");
        assert!(diff_warm < 1e-5, "warm diff too large: {diff_warm}");

        // 3. Promote to Active: base + residual bytes & matches X * W_true^T
        let h_active = pager.promote_to_active(0).expect("promote active");
        let t3 = pager.telemetry();
        assert_eq!(t3.resident_bytes, base_bytes + res_bytes);
        assert_eq!(t3.active_count, 1);

        let y_active = h_active.apply_linear(&x, "ffn.w").expect("apply active");
        let expected_active = x.matmul(&w_true.t().expect("t")).expect("matmul");
        let diff_active = (&y_active - &expected_active)
            .expect("diff")
            .abs()
            .expect("abs")
            .max(1)
            .expect("max1")
            .max(0)
            .expect("max0")
            .to_scalar::<f32>()
            .expect("scalar");
        assert!(diff_active < 1e-5, "active diff too large: {diff_active}");

        // 4. Demote to Warm frees exact res_bytes
        let freed_res = pager.demote_to_warm(0).expect("demote");
        assert_eq!(freed_res, res_bytes);
        assert_eq!(pager.telemetry().resident_bytes, base_bytes);
        assert_eq!(pager.telemetry().active_count, 0);

        // 5. Evict to Standby SSD frees exact base_bytes and re-maps
        let freed_base = pager.evict_to_standby_ssd(0).expect("evict");
        assert_eq!(freed_base, base_bytes);
        let t5 = pager.telemetry();
        assert_eq!(t5.resident_bytes, 0);
        assert_eq!(t5.warm_count, 0);
        assert_eq!(t5.standby_mapped_count, 1);
    }

    #[test]
    fn test_pager_enforces_strict_memory_budget_via_lru_eviction() {
        let dir = TempDirGuard::new("vivy_pager_lru");
        // Each shard has 16x16 f32 = 1024 bytes; budget = 3072 bytes (fits exactly 3 shards).
        let shard_bytes = (16 * 16 * std::mem::size_of::<f32>()) as u64;
        assert_eq!(DType::F32.size_in_bytes(), 4);
        let budget = shard_bytes * 3;
        let pager = DeepMoEExpertPager::new(Device::Cpu, budget);

        for id in 0..6u32 {
            let mut m = HashMap::new();
            m.insert("w".to_string(), deterministic_matrix(16, 16, id as f32));
            let (p, sha) = write_safetensors_and_sha(&dir.path, &format!("s_{id}.safetensors"), &m);
            pager
                .register_shard(ExpertShardDescriptor {
                    expert_id: id,
                    depth_stage: (id % 4) as u8,
                    params_billions: 0.75,
                    base_q4_path: p,
                    residual_q8_path: None,
                    expected_base_sha256: Some(sha),
                    expected_residual_sha256: None,
                })
                .expect("register");
        }

        for id in 0..5u32 {
            let _h = pager.acquire_expert(id).expect("acquire");
            let tel = pager.telemetry();
            assert!(
                tel.resident_bytes <= budget,
                "resident {} > budget {budget} at id={id}",
                tel.resident_bytes
            );
        }
        let final_tel = pager.telemetry();
        assert_eq!(final_tel.warm_count, 3);
        assert!(final_tel.evictions_to_ssd >= 2);
    }

    #[test]
    fn test_pager_rejects_tampered_sha256_fail_closed() {
        let dir = TempDirGuard::new("vivy_pager_sha");
        let mut m = HashMap::new();
        m.insert("w".to_string(), deterministic_matrix(8, 8, 2.0));
        let (p, _real_sha) = write_safetensors_and_sha(&dir.path, "tamper.safetensors", &m);

        let pager = DeepMoEExpertPager::new(Device::Cpu, 16 * 1024);
        pager
            .register_shard(ExpertShardDescriptor {
                expert_id: 99,
                depth_stage: 0,
                params_billions: 0.5,
                base_q4_path: p,
                residual_q8_path: None,
                expected_base_sha256: Some("0".repeat(64)),
                expected_residual_sha256: None,
            })
            .expect("register");

        let err = pager
            .promote_to_warm(99, MacroExpertTier::WarmRamQ4)
            .expect_err("tampered digest must be rejected fail-closed");
        assert!(err.to_string().contains("SHA-256 mismatch"));
        assert_eq!(pager.telemetry().resident_bytes, 0);
    }

    #[test]
    fn test_pager_concurrent_8_threads_lock_free_reads() {
        let dir = TempDirGuard::new("vivy_pager_8threads");
        let pager = Arc::new(DeepMoEExpertPager::new(Device::Cpu, 1024 * 1024));
        let w = deterministic_matrix(32, 32, 3.0);
        let mut m = HashMap::new();
        m.insert("proj".to_string(), w.clone());
        let (p, sha) = write_safetensors_and_sha(&dir.path, "shared_exp.safetensors", &m);

        pager
            .register_shard(ExpertShardDescriptor {
                expert_id: 7,
                depth_stage: 1,
                params_billions: 0.75,
                base_q4_path: p,
                residual_q8_path: None,
                expected_base_sha256: Some(sha),
                expected_residual_sha256: None,
            })
            .expect("register");
        pager
            .promote_to_warm(7, MacroExpertTier::WarmRamQ4)
            .expect("prewarm");

        let x = deterministic_matrix(1, 32, 9.0);
        let expected = x
            .matmul(&w.t().expect("t"))
            .expect("matmul")
            .to_vec2::<f32>()
            .expect("vec2");

        let handles: Vec<_> = (0..8)
            .map(|_| {
                let p_clone = Arc::clone(&pager);
                let x_clone = x.clone();
                let exp_clone = expected.clone();
                std::thread::spawn(move || {
                    for _ in 0..20 {
                        let h = p_clone.acquire_expert(7).expect("lock-free acquire");
                        let y = h
                            .apply_linear(&x_clone, "proj")
                            .expect("linear")
                            .to_vec2::<f32>()
                            .expect("vec2");
                        assert_eq!(y, exp_clone);
                    }
                })
            })
            .collect();

        for th in handles {
            th.join().expect("thread completed cleanly");
        }
    }

    #[test]
    fn test_pager_packed_q4_and_progressive_4_6_8_16_bit_ladder() {
        let dir = TempDirGuard::new("vivy_pager_packed_q4_ladder");
        let rows = 32usize;
        let cols = 64usize;
        let group_size = 32usize;
        let total = rows * cols;

        // Build deterministic true weight W = W_low_rank + W_detail so SVD rank-8 captures real signal.
        let mut w_true_vec = vec![0.0_f32; total];
        for r in 0..rows {
            for c in 0..cols {
                let low_rank = ((r as f32 * 0.23).sin() * (c as f32 * 0.19).cos()) * 0.45
                    + ((r as f32 * 0.11).cos() * (c as f32 * 0.31).sin()) * 0.30;
                let fine = ((r * 7 + c * 13) as f32 * 0.37).sin() * 0.12;
                w_true_vec[r * cols + c] = low_rank + fine;
            }
        }
        let w_true = Tensor::from_vec(w_true_vec.clone(), (rows, cols), &Device::Cpu).expect("w_true");

        // Pack into group-32 Q4 nibbles matching vivy1_moe_surgery.py
        let num_groups = total / group_size;
        let mut scales_f32 = vec![0.0_f32; num_groups];
        let mut q_vals = vec![0_i8; total];
        let mut w_q4_vec = vec![0.0_f32; total];
        for (g, sc_slot) in scales_f32.iter_mut().enumerate().take(num_groups) {
            let start = g * group_size;
            let slice = &w_true_vec[start..start + group_size];
            let amax = slice.iter().fold(0.0_f32, |m, &v| m.max(v.abs()));
            let sc = if amax > 1e-8 { amax / 7.0 } else { 1.0 };
            *sc_slot = sc;
            for i in 0..group_size {
                let q = (slice[i] / sc).round().clamp(-8.0, 7.0) as i8;
                q_vals[start + i] = q;
                w_q4_vec[start + i] = f32::from(q) * sc;
            }
        }
        let mut packed_u8 = vec![0_u8; total / 2];
        for (pair, slot) in packed_u8.iter_mut().enumerate() {
            let low = ((q_vals[pair * 2] + 8) as u8) & 0x0F;
            let high = ((q_vals[pair * 2 + 1] + 8) as u8) & 0x0F;
            *slot = low | (high << 4);
        }

        let res_delta_vec: Vec<f32> = w_true_vec
            .iter()
            .zip(w_q4_vec.iter())
            .map(|(&wt, &wq)| wt - wq)
            .collect();
        let res_delta = Tensor::from_vec(res_delta_vec, (rows, cols), &Device::Cpu)
            .expect("res_delta")
            .to_dtype(DType::F16)
            .expect("f16");

        let mut base_map = HashMap::new();
        base_map.insert(
            "gate_proj.weight.q4_packed".to_string(),
            Tensor::from_vec(packed_u8, (total / 2,), &Device::Cpu).expect("packed"),
        );
        base_map.insert(
            "gate_proj.weight.q4_scale".to_string(),
            Tensor::from_vec(scales_f32, (num_groups, 1), &Device::Cpu)
                .expect("scales")
                .to_dtype(DType::F16)
                .expect("f16"),
        );
        base_map.insert(
            "gate_proj.weight.q4_meta".to_string(),
            Tensor::from_vec(
                vec![rows as i64, cols as i64, group_size as i64, total as i64],
                (4,),
                &Device::Cpu,
            )
            .expect("meta"),
        );
        let (base_path, base_sha) =
            write_safetensors_and_sha(&dir.path, "q4_packed_base.safetensors", &base_map);

        let mut res_map = HashMap::new();
        res_map.insert("gate_proj.weight.res_delta".to_string(), res_delta);
        let (res_path, res_sha) =
            write_safetensors_and_sha(&dir.path, "q4_packed_res.safetensors", &res_map);

        let pager = DeepMoEExpertPager::new(Device::Cpu, 256 * 1024);
        pager
            .register_shard(ExpertShardDescriptor {
                expert_id: 42,
                depth_stage: 0,
                params_billions: 0.50,
                base_q4_path: base_path,
                residual_q8_path: Some(res_path),
                expected_base_sha256: Some(base_sha),
                expected_residual_sha256: Some(res_sha),
            })
            .expect("register packed_q4 shard");

        let handle = pager.promote_to_active(42).expect("promote active");
        assert_eq!(handle.available_weight_keys(), vec!["gate_proj.weight".to_string()]);

        let x = deterministic_matrix(4, cols, 3.0);
        let y_true = x.matmul(&w_true.t().expect("t")).expect("y_true");
        let l2_err = |y: &Tensor| -> f32 {
            (y - &y_true)
                .expect("diff")
                .sqr()
                .expect("sqr")
                .sum_all()
                .expect("sum")
                .to_scalar::<f32>()
                .expect("scalar")
                .sqrt()
        };

        let y_4bit = handle
            .apply_linear_with_precision(&x, "gate_proj.weight", ExpertOperatingPrecision::Base4Bit)
            .expect("4bit");
        let y_6bit = handle
            .apply_linear_with_precision(
                &x,
                "gate_proj.weight",
                ExpertOperatingPrecision::StandbyWarm6Bit,
            )
            .expect("6bit");
        let y_8bit = handle
            .apply_linear_with_precision(
                &x,
                "gate_proj.weight",
                ExpertOperatingPrecision::ActiveHot8Bit,
            )
            .expect("8bit");
        let y_16bit = handle
            .apply_linear_with_precision(
                &x,
                "gate_proj.weight",
                ExpertOperatingPrecision::ActiveUltra16Bit,
            )
            .expect("16bit");

        let err_4 = l2_err(&y_4bit);
        let err_6 = l2_err(&y_6bit);
        let err_8 = l2_err(&y_8bit);
        let err_16 = l2_err(&y_16bit);

        assert!(
            err_6 < err_4,
            "6-bit standby error ({err_6}) must be < 4-bit base error ({err_4})"
        );
        assert!(
            err_8 < err_6,
            "8-bit active error ({err_8}) must be < 6-bit standby error ({err_6})"
        );
        assert!(
            err_16 <= err_8 + 1e-5,
            "16-bit ultra error ({err_16}) must be <= 8-bit active error ({err_8})"
        );
    }

    #[test]
    fn test_pager_packed_q2_and_2bit_to_8bit_split_dot_product() {
        let dir = TempDirGuard::new("vivy_pager_packed_q2");
        let rows = 32usize;
        let cols = 64usize;
        let group_size = 32usize;
        let total = rows * cols;

        let mut w_true_vec = vec![0.0_f32; total];
        for r in 0..rows {
            for c in 0..cols {
                w_true_vec[r * cols + c] =
                    ((r as f32 * 0.21).sin() * (c as f32 * 0.17).cos()) * 0.4;
            }
        }
        let w_true = Tensor::from_vec(w_true_vec.clone(), (rows, cols), &Device::Cpu).expect("w_true");

        let num_groups = total / group_size;
        let mut scales_f32 = vec![0.0_f32; num_groups];
        let mut zeros_f32 = vec![0.0_f32; num_groups];
        let mut q_vals = vec![0_u8; total];
        let mut w_q2_vec = vec![0.0_f32; total];

        for g in 0..num_groups {
            let start = g * group_size;
            let slice = &w_true_vec[start..start + group_size];
            let w_min = slice.iter().copied().fold(f32::INFINITY, f32::min);
            let w_max = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sc = ((w_max - w_min) / 3.0).max(1e-8);
            scales_f32[g] = sc;
            zeros_f32[g] = w_min;
            for i in 0..group_size {
                let q = ((slice[i] - w_min) / sc).round().clamp(0.0, 3.0) as u8;
                q_vals[start + i] = q;
                w_q2_vec[start + i] = f32::from(q) * sc + w_min;
            }
        }

        let mut packed_u8 = vec![0_u8; total / 4];
        for (byte_i, slot) in packed_u8.iter_mut().enumerate() {
            let b0 = q_vals[byte_i * 4] & 0x03;
            let b1 = (q_vals[byte_i * 4 + 1] & 0x03) << 2;
            let b2 = (q_vals[byte_i * 4 + 2] & 0x03) << 4;
            let b3 = (q_vals[byte_i * 4 + 3] & 0x03) << 6;
            *slot = b0 | b1 | b2 | b3;
        }

        let res_delta_vec: Vec<f32> = w_true_vec
            .iter()
            .zip(w_q2_vec.iter())
            .map(|(&wt, &wq)| wt - wq)
            .collect();
        let res_delta = Tensor::from_vec(res_delta_vec, (rows, cols), &Device::Cpu)
            .expect("res_delta")
            .to_dtype(DType::F16)
            .expect("f16");

        let mut base_map = HashMap::new();
        base_map.insert(
            "gate_proj.weight.q2_packed".to_string(),
            Tensor::from_vec(packed_u8, (total / 4,), &Device::Cpu).expect("q2_packed"),
        );
        base_map.insert(
            "gate_proj.weight.q2_scale".to_string(),
            Tensor::from_vec(scales_f32, (num_groups, 1), &Device::Cpu)
                .expect("scales")
                .to_dtype(DType::F16)
                .expect("f16"),
        );
        base_map.insert(
            "gate_proj.weight.q2_zero".to_string(),
            Tensor::from_vec(zeros_f32, (num_groups, 1), &Device::Cpu)
                .expect("zeros")
                .to_dtype(DType::F16)
                .expect("f16"),
        );
        base_map.insert(
            "gate_proj.weight.q2_meta".to_string(),
            Tensor::from_vec(
                vec![rows as i64, cols as i64, group_size as i64, total as i64],
                (4,),
                &Device::Cpu,
            )
            .expect("meta"),
        );
        let (base_path, base_sha) =
            write_safetensors_and_sha(&dir.path, "q2_packed_base.safetensors", &base_map);

        let mut res_map = HashMap::new();
        res_map.insert("gate_proj.weight.res_delta".to_string(), res_delta);
        let (res_path, res_sha) =
            write_safetensors_and_sha(&dir.path, "q2_packed_res.safetensors", &res_map);

        let pager = DeepMoEExpertPager::new(Device::Cpu, 256 * 1024);
        pager
            .register_shard(ExpertShardDescriptor {
                expert_id: 7,
                depth_stage: 0,
                params_billions: 0.25,
                base_q4_path: base_path,
                residual_q8_path: Some(res_path),
                expected_base_sha256: Some(base_sha),
                expected_residual_sha256: Some(res_sha),
            })
            .expect("register packed_q2");

        let handle = pager.promote_to_active(7).expect("promote active");
        assert_eq!(handle.available_weight_keys(), vec!["gate_proj.weight".to_string()]);

        let x = deterministic_matrix(4, cols, 2.5);
        let y_true = x.matmul(&w_true.t().expect("t")).expect("y_true");
        let l2_err = |y: &Tensor| -> f32 {
            (y - &y_true)
                .expect("diff")
                .sqr()
                .expect("sqr")
                .sum_all()
                .expect("sum")
                .to_scalar::<f32>()
                .expect("scalar")
                .sqrt()
        };

        let y_2bit = handle
            .apply_linear_with_precision(&x, "gate_proj.weight", ExpertOperatingPrecision::Base2Bit)
            .expect("2bit");
        let y_8bit = handle
            .apply_linear_with_precision(&x, "gate_proj.weight", ExpertOperatingPrecision::ActiveHot8Bit)
            .expect("8bit");

        let err_2 = l2_err(&y_2bit);
        let err_8 = l2_err(&y_8bit);
        assert!(
            err_8 < err_2,
            "8-bit DeepActive error ({err_8}) must be < 2-bit base error ({err_2})"
        );
    }

    #[test]
    fn test_packed_q2_simd_unpack_and_fused_linear_parity() {
        let check_shape = |rows: usize, cols: usize, tokens: usize, group_size: usize| {
            let total = rows * cols;
            let num_groups = total.div_ceil(group_size);
            let mut w_true_vec = vec![0.0_f32; total];
            for r in 0..rows {
                for c in 0..cols {
                    w_true_vec[r * cols + c] =
                        ((r as f32 * 0.13 + 0.5).sin() * (c as f32 * 0.29 - 0.3).cos()) * 0.6;
                }
            }

            let mut scales_f32 = vec![0.0_f32; num_groups];
            let mut zeros_f32 = vec![0.0_f32; num_groups];
            let mut q_vals = vec![0_u8; total];
            for g in 0..num_groups {
                let start = g * group_size;
                let end = (start + group_size).min(total);
                let slice = &w_true_vec[start..end];
                let w_min = slice.iter().copied().fold(f32::INFINITY, f32::min);
                let w_max = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let sc = ((w_max - w_min) / 3.0).max(1e-8);
                scales_f32[g] = sc;
                zeros_f32[g] = w_min;
                for (i, &val) in slice.iter().enumerate() {
                    q_vals[start + i] = ((val - w_min) / sc).round().clamp(0.0, 3.0) as u8;
                }
            }

            let mut packed_u8 = vec![0_u8; total.div_ceil(4)];
            for (idx, &qv) in q_vals.iter().enumerate() {
                packed_u8[idx >> 2] |= (qv & 0x03) << ((idx & 3) * 2);
            }

            // Parity check 1: unpack_q2_slice_f32 vs exact scalar formula.
            let unpacked = unpack_q2_slice_f32(&packed_u8, &scales_f32, &zeros_f32, group_size, total);
            assert_eq!(unpacked.len(), total);
            let mut scalar_unpacked = vec![0.0_f32; total];
            unpack_q2_slice_f32_scalar(
                &packed_u8,
                &scales_f32,
                &zeros_f32,
                group_size,
                total,
                &mut scalar_unpacked,
            );
            let unpack_diff = unpacked
                .iter()
                .zip(scalar_unpacked.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                unpack_diff < 1e-6,
                "unpack_q2_slice_f32 max diff ({unpack_diff}) >= 1e-6 for ({rows}, {cols})"
            );

            // Parity check 2: unpack_q2_packed_tensor + matmul vs packed_q2_linear_f32.
            let packed_t =
                Tensor::from_vec(packed_u8.clone(), (packed_u8.len(),), &Device::Cpu).expect("packed");
            let scales_t = Tensor::from_vec(scales_f32.clone(), (num_groups, 1), &Device::Cpu)
                .expect("scales");
            let zeros_t =
                Tensor::from_vec(zeros_f32.clone(), (num_groups, 1), &Device::Cpu).expect("zeros");
            let meta_t = Tensor::from_vec(
                vec![rows as i64, cols as i64, group_size as i64, total as i64],
                (4,),
                &Device::Cpu,
            )
            .expect("meta");
            let w_unpacked =
                unpack_q2_packed_tensor(&packed_t, &scales_t, &zeros_t, &meta_t, &Device::Cpu)
                    .expect("unpack_q2_packed_tensor");

            let x = deterministic_matrix(tokens, cols, 1.7);
            let y_ref = x
                .matmul(&w_unpacked.t().expect("t"))
                .expect("y_ref")
                .flatten_all()
                .expect("flat")
                .to_vec1::<f32>()
                .expect("vec");
            let x_flat = x.flatten_all().expect("x_flat").to_vec1::<f32>().expect("x_vec");
            let y_fused = packed_q2_linear_f32(
                &x_flat,
                tokens,
                cols,
                rows,
                &packed_u8,
                &scales_f32,
                &zeros_f32,
                group_size,
            )
            .expect("packed_q2_linear_f32");

            assert_eq!(y_fused.len(), y_ref.len());
            let max_abs_diff = y_fused
                .iter()
                .zip(y_ref.iter())
                .map(|(&a, &b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_abs_diff < 1e-4,
                "fused linear max_abs_diff ({max_abs_diff}) >= 1e-4 for shape ({rows}, {cols})"
            );
        };

        // Case A: Aligned SIMD AVX-512F / AVX2+FMA multi-token (including >4 token tiling) path.
        check_shape(64, 128, 7, 32);
        // Case B: Non-multiple tail scalar fallback path.
        check_shape(5, 37, 2, 16);
        // Case C: Group-8 AVX2+FMA path (`group_size=8` not multiple of 16).
        check_shape(16, 24, 5, 8);
    }

    #[test]
    fn test_packed_q2_fused_vs_unpacked_matmul_bench_640x2560() {
        let rows = 640usize;
        let cols = 2560usize;
        let tokens = 1usize;
        let group_size = 32usize;
        let total = rows * cols;
        let num_groups = total / group_size;

        let mut scales_f32 = vec![0.02_f32; num_groups];
        let mut zeros_f32 = vec![-0.03_f32; num_groups];
        for (g, (sc, zp)) in scales_f32.iter_mut().zip(zeros_f32.iter_mut()).enumerate() {
            *sc = 0.015 + ((g % 7) as f32) * 0.002;
            *zp = -0.04 + ((g % 5) as f32) * 0.005;
        }
        let packed_u8: Vec<u8> = (0..(total / 4)).map(|i| ((i * 73 + 19) & 0xFF) as u8).collect();
        let x_flat: Vec<f32> = (0..cols).map(|c| ((c as f32 * 0.031).sin()) * 0.5).collect();

        let packed_t =
            Tensor::from_vec(packed_u8.clone(), (packed_u8.len(),), &Device::Cpu).expect("packed");
        let scales_t =
            Tensor::from_vec(scales_f32.clone(), (num_groups, 1), &Device::Cpu).expect("scales");
        let zeros_t =
            Tensor::from_vec(zeros_f32.clone(), (num_groups, 1), &Device::Cpu).expect("zeros");
        let meta_t = Tensor::from_vec(
            vec![rows as i64, cols as i64, group_size as i64, total as i64],
            (4,),
            &Device::Cpu,
        )
        .expect("meta");
        let x_t = Tensor::from_vec(x_flat.clone(), (tokens, cols), &Device::Cpu).expect("x_t");

        // Verify parity first.
        let w_ref = unpack_q2_packed_tensor(&packed_t, &scales_t, &zeros_t, &meta_t, &Device::Cpu)
            .expect("w_ref");
        let y_ref = x_t
            .matmul(&w_ref.t().expect("t"))
            .expect("y_ref")
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec");
        let y_fused = packed_q2_linear_f32(
            &x_flat,
            tokens,
            cols,
            rows,
            &packed_u8,
            &scales_f32,
            &zeros_f32,
            group_size,
        )
        .expect("fused");
        let max_abs_diff = y_fused
            .iter()
            .zip(y_ref.iter())
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_abs_diff < 1e-4,
            "640x2560 parity mismatch: max_abs_diff={max_abs_diff}"
        );

        let iters = 10usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let y = packed_q2_linear_f32(
                &x_flat,
                tokens,
                cols,
                rows,
                &packed_u8,
                &scales_f32,
                &zeros_f32,
                group_size,
            )
            .expect("fused bench");
            std::hint::black_box(y);
        }
        let fused_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            let w = unpack_q2_packed_tensor(&packed_t, &scales_t, &zeros_t, &meta_t, &Device::Cpu)
                .expect("unpack bench");
            let y = x_t.matmul(&w.t().expect("wt")).expect("matmul bench");
            std::hint::black_box(y);
        }
        let unpack_matmul_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let speedup = unpack_matmul_us / fused_us.max(1e-6);

        println!(
            "BENCH_640x2560_Q2: fused_us={fused_us:.2} unpack_matmul_us={unpack_matmul_us:.2} speedup={speedup:.2}x max_abs_diff={max_abs_diff:.2e}"
        );
    }

    fn setup_test_q2_res_pager(
        dir: &TempDirGuard,
        expert_id: u32,
        rows: usize,
        cols: usize,
        group_size: usize,
    ) -> DeepMoEExpertPager {
        let total = rows * cols;
        let num_groups = total / group_size;

        let mut w_true_vec = vec![0.0_f32; total];
        for r in 0..rows {
            for c in 0..cols {
                w_true_vec[r * cols + c] =
                    ((r as f32 * 0.21).sin() * (c as f32 * 0.17).cos()) * 0.4;
            }
        }
        let mut scales_f32 = vec![0.0_f32; num_groups];
        let mut zeros_f32 = vec![0.0_f32; num_groups];
        let mut q_vals = vec![0_u8; total];
        let mut w_q2_vec = vec![0.0_f32; total];
        for g in 0..num_groups {
            let start = g * group_size;
            let slice = &w_true_vec[start..start + group_size];
            let w_min = slice.iter().copied().fold(f32::INFINITY, f32::min);
            let w_max = slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let sc = ((w_max - w_min) / 3.0).max(1e-8);
            scales_f32[g] = sc;
            zeros_f32[g] = w_min;
            for i in 0..group_size {
                let q = ((slice[i] - w_min) / sc).round().clamp(0.0, 3.0) as u8;
                q_vals[start + i] = q;
                w_q2_vec[start + i] = f32::from(q) * sc + w_min;
            }
        }
        let mut packed_u8 = vec![0_u8; total / 4];
        for (idx, &qv) in q_vals.iter().enumerate() {
            packed_u8[idx >> 2] |= (qv & 0x03) << ((idx & 3) * 2);
        }
        let res_delta_vec: Vec<f32> = w_true_vec
            .iter()
            .zip(w_q2_vec.iter())
            .map(|(&wt, &wq)| wt - wq)
            .collect();

        let mut base_map = HashMap::new();
        base_map.insert(
            "gate_proj.weight.q2_packed".to_string(),
            Tensor::from_vec(packed_u8, (total / 4,), &Device::Cpu).expect("q2_packed"),
        );
        base_map.insert(
            "gate_proj.weight.q2_scale".to_string(),
            Tensor::from_vec(scales_f32, (num_groups, 1), &Device::Cpu)
                .expect("scales")
                .to_dtype(DType::F16)
                .expect("f16"),
        );
        base_map.insert(
            "gate_proj.weight.q2_zero".to_string(),
            Tensor::from_vec(zeros_f32, (num_groups, 1), &Device::Cpu)
                .expect("zeros")
                .to_dtype(DType::F16)
                .expect("f16"),
        );
        base_map.insert(
            "gate_proj.weight.q2_meta".to_string(),
            Tensor::from_vec(
                vec![rows as i64, cols as i64, group_size as i64, total as i64],
                (4,),
                &Device::Cpu,
            )
            .expect("meta"),
        );
        let (base_path, base_sha) =
            write_safetensors_and_sha(&dir.path, "subtask_q2.safetensors", &base_map);

        let mut res_map = HashMap::new();
        res_map.insert(
            "gate_proj.weight.res_delta".to_string(),
            Tensor::from_vec(res_delta_vec, (rows, cols), &Device::Cpu)
                .expect("res_delta")
                .to_dtype(DType::F16)
                .expect("f16"),
        );
        let (res_path, res_sha) =
            write_safetensors_and_sha(&dir.path, "subtask_res.safetensors", &res_map);

        let pager = DeepMoEExpertPager::new(Device::Cpu, 256 * 1024);
        pager
            .register_shard(ExpertShardDescriptor {
                expert_id,
                depth_stage: 0,
                params_billions: 0.25,
                base_q4_path: base_path,
                residual_q8_path: Some(res_path),
                expected_base_sha256: Some(base_sha),
                expected_residual_sha256: Some(res_sha),
            })
            .expect("register");
        pager
    }

    #[test]
    fn test_pager_execute_subtask_2bit_and_8bit_auto_demote() {
        let dir = TempDirGuard::new("vivy_subtask_auto_demote");
        let rows = 32usize;
        let cols = 64usize;
        let pager = setup_test_q2_res_pager(&dir, 11, rows, cols, 32);

        let x = deterministic_matrix(2, cols, 1.3);
        let (y2, telem2) = pager
            .execute_subtask_and_demote(11, &x, "gate_proj.weight", cautreo_wvs::TaskTier::Routine2Bit)
            .expect("routine 2bit");
        assert_eq!(y2.dims2().expect("dims"), (2, rows));
        assert_eq!(telem2.active_bits, 2);
        assert_eq!(telem2.demoted_after_subtask, 0);
        assert_eq!(pager.telemetry().active_count, 0);
        assert_eq!(pager.telemetry().warm_count, 1);

        let (y8, telem8) = pager
            .execute_subtask_and_demote(
                11,
                &x,
                "gate_proj.weight",
                cautreo_wvs::TaskTier::DeepActive8Bit,
            )
            .expect("deep active 8bit");
        assert_eq!(y8.dims2().expect("dims"), (2, rows));
        assert_eq!(telem8.active_bits, 8);
        assert_eq!(telem8.demoted_after_subtask, 1);
        assert!(telem8.q2_vs_q8_rel_diff > 0.0);
        assert_eq!(pager.telemetry().active_count, 0);
        assert_eq!(pager.telemetry().demotions_to_warm, 1);
    }

    #[test]
    fn test_pager_reverse_supervision_escalates_2bit_to_8bit_and_blocks_fake_action() {
        let dir = TempDirGuard::new("vivy_pager_reverse_sup");
        let rows = 32usize;
        let cols = 64usize;
        let pager = setup_test_q2_res_pager(&dir, 21, rows, cols, 32);
        let x = deterministic_matrix(2, cols, 1.9);

        let auditor = vivy_latent_loop::NpsReverseAuditor::default();
        let ledger = vivy_latent_loop::EvidenceLedger::new();

        // Mild bleed while operating at 2-bit triggers automatic Escalate8Bit -> 8-bit + auto-demote.
        let esc_input = vivy_latent_loop::ReverseAuditInput {
            active_bits: 2,
            vm11_collision_ratio: 0.61,
            out_of_pod_expert_ratio: 0.12,
            claimed_actions: Vec::new(),
            claimed_numbers: Vec::new(),
            entropy_history: vec![1.9, 1.4],
            prior_violations: 0,
            safe_kv_seq_len: 16,
            active_expert_ids: vec![21],
        };
        let (out_opt, telem_opt, verdict_esc) = pager
            .execute_with_reverse_supervision(21, &x, "gate_proj.weight", &auditor, &esc_input, &ledger)
            .expect("escalate run");
        assert_eq!(
            verdict_esc.intervention,
            vivy_latent_loop::ReverseIntervention::Escalate8Bit
        );
        assert!(out_opt.is_some());
        let telem = telem_opt.expect("telemetry");
        assert_eq!(telem.active_bits, 8);
        assert_eq!(telem.demoted_after_subtask, 1);
        assert!((telem.vm11_collision_ratio - 0.61).abs() < 1e-6);
        assert_eq!(pager.telemetry().active_count, 0);
        assert_eq!(pager.telemetry().demotions_to_warm, 1);

        // Fake action under explicit LegacyMidstreamBacktrack fails closed without running the expert projection.
        let legacy_auditor = vivy_latent_loop::NpsReverseAuditor::legacy_midstream();
        let mut fake_input = esc_input;
        fake_input.vm11_collision_ratio = 0.05;
        fake_input.claimed_actions = vec![("cargo_test".to_string(), "cautreo-core".to_string())];
        let (out_none, telem_none, verdict_fake) = pager
            .execute_with_reverse_supervision(
                21,
                &x,
                "gate_proj.weight",
                &legacy_auditor,
                &fake_input,
                &ledger,
            )
            .expect("blocked fake action");
        assert!(out_none.is_none());
        assert!(telem_none.is_none());
        assert_eq!(verdict_fake.alert, vivy_latent_loop::AuditAlertCode::FakeAction);
        assert_eq!(
            verdict_fake.intervention,
            vivy_latent_loop::ReverseIntervention::BacktrackKv
        );
        assert_eq!(verdict_fake.rollback_kv_seq_len, Some(16));
    }

    #[test]
    fn test_pager_register_q2_manifest_file_loads_real_96_or_synthetic() {
        let dir = TempDirGuard::new("vivy_q2_manifest");
        let mut tmap = HashMap::new();
        tmap.insert("w".to_string(), deterministic_matrix(4, 4, 1.0));
        let (p0, sha0) = write_safetensors_and_sha(&dir.path, "shard_00001_base_q2.safetensors", &tmap);
        let (p1, sha1) = write_safetensors_and_sha(&dir.path, "shard_00002_base_q2.safetensors", &tmap);

        let manifest_json = serde_json::json!({
            "schema_version": "vivy1.q2_conversion_manifest.v1",
            "entries": [
                { "dst": p0.to_string_lossy(), "q2_sha256": sha0 },
                { "dst": p1.to_string_lossy(), "q2_sha256": sha1 }
            ]
        });
        let mpath = dir.path.join("q2_conversion_manifest.json");
        std::fs::write(&mpath, manifest_json.to_string()).expect("write manifest");

        let pager = DeepMoEExpertPager::new(Device::Cpu, 1024 * 1024);
        let count = pager.register_q2_manifest_file(&mpath, 0).expect("register manifest");
        assert_eq!(count, 2);
        assert_eq!(pager.registered_shard_count(), 2);
        assert_eq!(pager.telemetry().resident_bytes, 0);
    }

    #[test]
    #[ignore = "needs the Vivy-1-180B shards in $VIVY_MODEL_DIR\\vivy1_nvme_hot_cache; run with --include-ignored where they exist"]
    fn test_pager_register_q2_manifest_file_loads_real_96() {
        let real_manifest = Path::new(concat!(env!("VIVY_MODEL_DIR"), "/vivy1_nvme_hot_cache/experts/q2_conversion_manifest.json"));
        if real_manifest.exists() {
            let real_pager = DeepMoEExpertPager::new(Device::Cpu, 18 * 1024 * 1024 * 1024);
            let n_real = real_pager
                .register_q2_manifest_file(real_manifest, 0)
                .expect("register real 96 q2 shards");
            assert_eq!(n_real, 96);
            assert_eq!(real_pager.registered_shard_count(), 96);
            assert_eq!(real_pager.telemetry().resident_bytes, 0);
        }
    }

    #[test]
    fn test_task_pod_router_routes_domains_across_96_real_q2_shards() {
        let real_profile = Path::new(concat!(env!("VIVY_MODEL_DIR"), "/vivy1_nvme_hot_cache/expert_bundle_profile_v1.json"));
        if !real_profile.exists() {
            return;
        }
        let router = TaskPodRouter::from_json_file(real_profile).expect("load real bundle profile");
        let r_rust = router
            .route_prompt("Viết hàm Rust tối ưu SIMD", 96, false)
            .expect("route rust");
        assert_eq!(r_rust.bundle_id, "pod.software.backend");
        assert_eq!(r_rust.task_tier, cautreo_wvs::TaskTier::Routine2Bit);
        assert!(r_rust.shard_expert_id < 96);

        let r_math = router
            .route_prompt("Giải phương trình toán học bậc 2", 96, true)
            .expect("route math");
        assert_eq!(r_math.bundle_id, "pod.math.logic_data");
        assert_eq!(r_math.task_tier, cautreo_wvs::TaskTier::DeepActive8Bit);
        assert!(r_math.shard_expert_id < 96);
        assert_ne!(r_rust.shard_expert_id, r_math.shard_expert_id);

        let r_vi = router
            .route_prompt("Bạn là ai?", 96, false)
            .expect("route vi");
        assert_eq!(r_vi.bundle_id, "pod.language.vi_multi");
        assert!(r_vi.shard_expert_id < 96);
    }
}
