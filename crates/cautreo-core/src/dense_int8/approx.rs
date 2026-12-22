//! Approximate multi-row kernel for the INT8 group-128 product. Four weight rows share every
//! activation load. Weights stay exact; only the activations are rounded to BF16.
//! (An INT8 `vpdpbusd` variant failed the parity gate; see step2_3_16row.json.)

use super::{Int8Kernel, GROUP};
use rayon::prelude::*;
use std::arch::x86_64::*;

/// Activation rows handled by one pass over the weights.
const BLOCK_ROWS: usize = 16;

/// Whether this CPU can run `kernel`.
pub(super) fn supported(kernel: Int8Kernel) -> bool {
    let wide = std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw");
    match kernel {
        Int8Kernel::F32 => false,
        Int8Kernel::Bf16 => wide && std::arch::is_x86_feature_detected!("avx512bf16"),
    }
}

/// Four weight rows against `N` BF16 activation vectors, `N` a multiple of 4.
///
/// # Safety
/// AVX-512F/BW/BF16; `w[r].len()` and `xs[t].len()` equal `s[r].len() * GROUP`.
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
#[expect(clippy::needless_range_loop, reason = "g and k address several rows (s[r][g], f[r][k]) inside the unrolled SIMD loop; an iterator form would not be clearer")]
unsafe fn quad_bf16<const N: usize>(w: [&[i8]; 4], s: [&[f32]; 4], xs: &[&[u16]; N]) -> [[f32; N]; 4] {
    let mut total = [[_mm512_setzero_ps(); N]; 4];
    let zero = _mm512_cvtne2ps_pbh(_mm512_setzero_ps(), _mm512_setzero_ps());
    for g in 0..s[0].len() {
        let base = g * GROUP;
        let mut f = [[zero; 4]; 4];
        for (row, dst) in w.iter().zip(f.iter_mut()) {
            for (k, slot) in dst.iter_mut().enumerate() {
                // SAFETY: base + 32 * k + 32 <= row length
                let (lo, hi) = unsafe {
                    let p = row.as_ptr().add(base + 32 * k);
                    (_mm_loadu_si128(p.cast()), _mm_loadu_si128(p.add(16).cast()))
                };
                // every INT8 value is exact in BF16
                *slot = _mm512_cvtne2ps_pbh(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)));
            }
        }
        for t0 in (0..N).step_by(4) {
            let mut acc = [[_mm512_setzero_ps(); 4]; 4];
            for k in 0..4 {
                for t in 0..4 {
                    // SAFETY: activation length equals row length; both are 512-bit vectors
                    let x = unsafe { std::mem::transmute::<__m512i, __m512bh>(_mm512_loadu_si512(xs[t0 + t].as_ptr().add(base + 32 * k).cast())) };
                    for r in 0..4 {
                        acc[r][t] = _mm512_dpbf16_ps(acc[r][t], f[r][k], x);
                    }
                }
            }
            for r in 0..4 {
                let sc = _mm512_set1_ps(s[r][g]);
                for t in 0..4 {
                    total[r][t0 + t] = _mm512_fmadd_ps(acc[r][t], sc, total[r][t0 + t]);
                }
            }
        }
    }
    total.map(|row| row.map(|v| _mm512_reduce_add_ps(v)))
}

/// Round to nearest even, as `vcvtneps2bf16`; NaN stays NaN.
fn to_bf16(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7fc0;
    }
    let b = v.to_bits();
    ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

struct Matrix<'a> {
    q: &'a [i8],
    s: &'a [f32],
    out: usize,
    inp: usize,
}

/// All output rows, four at a time, into `by_row` `[out, N]`. A last group of fewer than four
/// rows repeats its final row; only the valid results are stored.
fn quads<const N: usize>(m: &Matrix, by_row: &mut [f32], f: impl Fn([&[i8]; 4], [&[f32]; 4]) -> [[f32; N]; 4] + Sync) {
    let ng = m.inp / GROUP;
    by_row.par_chunks_mut(16 * N).enumerate().for_each(|(chunk, ys)| {
        for (i, dst) in ys.chunks_mut(4 * N).enumerate() {
            let first = chunk * 16 + 4 * i;
            let at = |j: usize| (first + j).min(m.out - 1);
            let res = f(
                std::array::from_fn(|j| &m.q[at(j) * m.inp..(at(j) + 1) * m.inp]),
                std::array::from_fn(|j| &m.s[at(j) * ng..(at(j) + 1) * ng]),
            );
            for (d, v) in dst.chunks_mut(N).zip(res) {
                d.copy_from_slice(&v);
            }
        }
    });
}

/// One block of `valid <= N` activation rows. Missing rows up to `N` repeat the last one.
fn block<const N: usize>(m: &Matrix, xs: &[f32], valid: usize, y: &mut [f32]) {
    let row = |t: usize| {
        let t = t.min(valid - 1);
        &xs[t * m.inp..(t + 1) * m.inp]
    };
    let mut by_row = vec![0f32; m.out * N];
    let converted: Vec<Vec<u16>> = (0..valid).map(|t| row(t).iter().map(|&v| to_bf16(v)).collect()).collect();
    let x: [&[u16]; N] = std::array::from_fn(|t| converted[t.min(valid - 1)].as_slice());
    // SAFETY: `supported` was checked by the caller; every slice has `inp` values.
    quads::<N>(m, &mut by_row, |w, s| unsafe { quad_bf16::<N>(w, s, &x) });
    for (t, yt) in y.chunks_exact_mut(m.out).enumerate() {
        for (r, v) in yt.iter_mut().enumerate() {
            *v = by_row[r * N + t];
        }
    }
}

/// `[tl, inp]` activations into `y` `[tl, out]`. The caller has checked the slice lengths and
/// `supported(kernel)`.
pub(super) fn gemm(kernel: Int8Kernel, q: &[i8], s: &[f32], out: usize, inp: usize, xs: &[f32], y: &mut [f32]) {
    assert!(supported(kernel));
    let m = Matrix { q, s, out, inp };
    for (x, yb) in xs.chunks(BLOCK_ROWS * inp).zip(y.chunks_mut(BLOCK_ROWS * out)) {
        let valid = x.len() / inp;
        match valid.div_ceil(4) {
            1 => block::<4>(&m, x, valid, yb),
            2 => block::<8>(&m, x, valid, yb),
            3 => block::<12>(&m, x, valid, yb),
            _ => block::<BLOCK_ROWS>(&m, x, valid, yb),
        }
    }
}
