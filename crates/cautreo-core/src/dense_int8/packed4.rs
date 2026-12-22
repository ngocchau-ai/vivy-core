//! Packed 4-bit group-128 weights: the values of `simulate_packed_format(.., 4)` stored as one
//! 4-bit code per weight. Off unless a `WeightStore` is asked to pack.

use super::{gemm_i8_group128_with, transpose_into, Int8Kernel, GROUP, MULTI_ROWS};
use crate::qwen38::simulate_packed_format;
use rayon::prelude::*;

/// INT8 value of one level; the levels are `-7 * UNIT ..= 7 * UNIT`.
const UNIT: i8 = 127 / 7;
/// Code bytes per group.
const GROUP_BYTES: usize = GROUP / 2;

/// A `[out, inp]` matrix. Per group of 128 weights: 64 bytes of codes and one f32 scale. A code is
/// `n + 8` for the level `n` in `-7..=7`; byte `i` of the `b`-th 16 holds weight `32 b + i` in its low
/// half and weight `32 b + 16 + i` in its high half.
pub struct Packed4 {
    data: Vec<u8>,
    s: Vec<f32>,
    out: usize,
    inp: usize,
}

impl Packed4 {
    /// Pack an INT8 group-128 matrix (`q` is `[out, inp]`, `s` is `[out, inp / GROUP]`).
    pub fn pack(q: &[i8], s: &[f32], out: usize, inp: usize) -> Self {
        assert!(inp.is_multiple_of(GROUP) && q.len() == out * inp && s.len() == out * (inp / GROUP));
        let (mut q, mut s) = (q.to_vec(), s.to_vec());
        simulate_packed_format(&mut q, &mut s, 4);
        let mut data = vec![0u8; q.len() / 2];
        data.par_chunks_mut(GROUP_BYTES).zip(q.par_chunks(GROUP)).for_each(|(bytes, group)| {
            let code = |i: usize| (group[i] / UNIT + 8) as u8;
            for (b, chunk) in bytes.chunks_mut(16).enumerate() {
                for (i, byte) in chunk.iter_mut().enumerate() {
                    *byte = code(32 * b + i) | (code(32 * b + 16 + i) << 4);
                }
            }
        });
        Self { data, s, out, inp }
    }

    pub fn out_dim(&self) -> usize {
        self.out
    }

    pub fn in_dim(&self) -> usize {
        self.inp
    }

    /// Heap bytes of codes and scales.
    pub fn bytes(&self) -> usize {
        self.data.len() + 4 * self.s.len()
    }

    /// The INT8 values and scales this matrix stands for.
    pub fn unpack(&self) -> (Vec<i8>, Vec<f32>) {
        let value = |code: u8| (code as i8 - 8) * UNIT;
        let mut q = vec![0i8; self.out * self.inp];
        for (group, bytes) in q.chunks_mut(GROUP).zip(self.data.chunks(GROUP_BYTES)) {
            for (b, chunk) in bytes.chunks(16).enumerate() {
                for (i, byte) in chunk.iter().enumerate() {
                    group[32 * b + i] = value(byte & 0x0F);
                    group[32 * b + 16 + i] = value(byte >> 4);
                }
            }
        }
        (q, self.s.clone())
    }
}

/// `rows_dot_multi_avx512` of the parent module, with each 32 weights looked up from 16 code bytes:
/// the operations and their order per (row, vector) are the same, so the results are the same bits.
///
/// # Safety
/// The CPU must support AVX-512F; `rows[r].len() == scales[r].len() * GROUP_BYTES` and every
/// `xs[t]` has `scales[r].len() * GROUP` values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[expect(clippy::needless_range_loop, reason = "the group index g addresses several rows (scales[r][g]) inside the unrolled SIMD loop; an iterator form would not be clearer")]
unsafe fn rows_dot4_avx512<const R: usize, const N: usize>(rows: [&[u8]; R], scales: [&[f32]; R], xs: &[&[f32]; N]) -> [[f32; N]; R] {
    use std::arch::x86_64::*;
    // code -> INT8 value (code - 8) * UNIT; code 0 is never written
    let table: [i8; 16] = std::array::from_fn(|c| if c == 0 { 0 } else { (c as i8 - 8) * UNIT });
    // SAFETY: `table` holds 16 bytes
    let lut = unsafe { _mm_loadu_si128(table.as_ptr().cast()) };
    let mask = _mm_set1_epi8(0x0F);
    let mut total = [[_mm512_setzero_ps(); N]; R];
    for g in 0..scales[0].len() {
        let mut part = [[_mm512_setzero_ps(); N]; R];
        let mut other = [[_mm512_setzero_ps(); N]; R];
        for b in 0..4 {
            let (at, k) = (g * GROUP_BYTES + 16 * b, g * GROUP + 32 * b);
            // SAFETY: at + 16 <= rows[r].len() and k + 32 <= xs[t].len()
            unsafe {
                let f: [[__m512; 2]; R] = std::array::from_fn(|r| {
                    let c = _mm_loadu_si128(rows[r].as_ptr().add(at).cast());
                    let w0 = _mm_shuffle_epi8(lut, _mm_and_si128(c, mask));
                    let w1 = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(c, 4), mask));
                    [_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w0)), _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w1))]
                });
                for (t, x) in xs.iter().enumerate() {
                    let x0 = _mm512_loadu_ps(x.as_ptr().add(k));
                    let x1 = _mm512_loadu_ps(x.as_ptr().add(k + 16));
                    for r in 0..R {
                        part[r][t] = _mm512_fmadd_ps(f[r][0], x0, part[r][t]);
                        other[r][t] = _mm512_fmadd_ps(f[r][1], x1, other[r][t]);
                    }
                }
            }
        }
        for r in 0..R {
            let scale = _mm512_set1_ps(scales[r][g]);
            for t in 0..N {
                total[r][t] = _mm512_fmadd_ps(_mm512_add_ps(part[r][t], other[r][t]), scale, total[r][t]);
            }
        }
    }
    total.map(|row| row.map(|t| _mm512_reduce_add_ps(t)))
}

/// Rows `first..first + ys.len() / N` of `m` against `N` activation vectors, into `ys` `[rows, N]`.
///
/// # Safety
/// The CPU must support AVX-512F; every `x[t]` has `m.inp` values and the rows exist.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn row_chunk4_avx512<const N: usize>(m: &Packed4, x: &[&[f32]; N], first: usize, ys: &mut [f32]) {
    let (width, ng) = (m.inp / 2, m.inp / GROUP);
    let row = |r: usize| &m.data[r * width..(r + 1) * width];
    let scale = |r: usize| &m.s[r * ng..(r + 1) * ng];
    let (pairs, last) = ys.as_chunks_mut::<N>().0.as_chunks_mut::<2>();
    let done = pairs.len() * 2;
    for (i, dst) in pairs.iter_mut().enumerate() {
        let r = first + 2 * i;
        // SAFETY: forwarded from the caller
        *dst = unsafe { rows_dot4_avx512::<2, N>([row(r), row(r + 1)], [scale(r), scale(r + 1)], x) };
    }
    if let [dst] = last {
        let r = first + done;
        // SAFETY: forwarded from the caller
        *dst = unsafe { rows_dot4_avx512::<1, N>([row(r)], [scale(r)], x) }[0];
    }
}

/// Up to `MULTI_ROWS` activation vectors through several matrices as one parallel loop;
/// `by_row[m]` is `[out_m, n]`.
///
/// # Safety
/// The CPU must support AVX-512F; `xs` holds whole vectors of the width of every matrix.
#[cfg(target_arch = "x86_64")]
unsafe fn block4_avx512(mats: &[&Packed4], inp: usize, xs: &[f32], by_row: &mut [Vec<f32>]) {
    let n = xs.len() / inp;
    let mut tasks: Vec<(usize, usize, &mut [f32])> = Vec::new();
    for (m, buf) in by_row.iter_mut().enumerate() {
        tasks.extend(buf.chunks_mut(16 * n).enumerate().map(|(c, ys)| (m, c * 16, ys)));
    }
    tasks.into_par_iter().for_each(|(m, first, ys)| {
        macro_rules! chunk {
            ($n:literal) => {{
                let x: [&[f32]; $n] = std::array::from_fn(|t| &xs[t * inp..(t + 1) * inp]);
                // SAFETY: the caller detected AVX-512F; widths are asserted by the public entry.
                unsafe { row_chunk4_avx512::<$n>(mats[m], &x, first, ys) }
            }};
        }
        match n {
            1 => chunk!(1),
            2 => chunk!(2),
            3 => chunk!(3),
            4 => chunk!(4),
            5 => chunk!(5),
            6 => chunk!(6),
            7 => chunk!(7),
            _ => chunk!(8),
        }
    });
}

/// The same activations `[tl, inp]` through several packed matrices; each result is `[tl, out]`
/// with the bits of the INT8 `f32` kernel on [`Packed4::unpack`]. `VIVY_INT8_KERNEL` does not apply.
pub fn gemm_packed4_many(mats: &[&Packed4], xs: &[f32]) -> Vec<Vec<f32>> {
    let Some(inp) = mats.first().map(|m| m.inp) else { return Vec::new() };
    assert!(mats.iter().all(|m| m.inp == inp) && !xs.is_empty() && xs.len().is_multiple_of(inp));
    let tl = xs.len() / inp;
    let mut ys: Vec<Vec<f32>> = mats.iter().map(|m| vec![0f32; tl * m.out]).collect();
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        for (block, x) in xs.chunks(MULTI_ROWS * inp).enumerate() {
            let (at, n) = (block * MULTI_ROWS, x.len() / inp);
            let mut by_row: Vec<Vec<f32>> = mats.iter().map(|m| vec![0f32; m.out * n]).collect();
            // SAFETY: AVX-512F detected; widths were asserted above.
            unsafe { block4_avx512(mats, inp, x, &mut by_row) };
            for ((y, buf), m) in ys.iter_mut().zip(&by_row).zip(mats) {
                transpose_into(buf, m.out, n, &mut y[at * m.out..(at + n) * m.out]);
            }
        }
        return ys;
    }
    for (y, m) in ys.iter_mut().zip(mats) {
        let (q, s) = m.unpack();
        gemm_i8_group128_with(Int8Kernel::F32, &q, &s, m.out, inp, xs, y);
    }
    ys
}

#[cfg(test)]
mod tests {
    use super::*;

    /// All INT8 values including -128, one all-zero group, uneven group maxima.
    fn matrix(out: usize, inp: usize, seed: u32) -> (Vec<i8>, Vec<f32>) {
        let mut state = seed;
        let mut next = move || {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            state >> 8
        };
        let mut q: Vec<i8> = (0..out * inp).map(|_| next() as u8 as i8).collect();
        q[..GROUP].fill(0);
        for (g, group) in q.chunks_mut(GROUP).enumerate() {
            let cap = (g % 13 + 1) as i16 * 10;
            group.iter_mut().for_each(|v| *v = (i16::from(*v) % cap.min(129)) as i8);
        }
        q[GROUP] = -128;
        let s = (0..out * inp / GROUP).map(|i| 0.0003 * (i % 11 + 1) as f32).collect();
        (q, s)
    }

    fn activations(tl: usize, inp: usize) -> Vec<f32> {
        (0..tl * inp).map(|i| ((i * 7919 % 1009) as f32 - 504.0) / 257.0).collect()
    }

    fn simulated(q: &[i8], s: &[f32]) -> (Vec<i8>, Vec<f32>) {
        let (mut q, mut s) = (q.to_vec(), s.to_vec());
        simulate_packed_format(&mut q, &mut s, 4);
        (q, s)
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn packing_keeps_exactly_the_simulated_values_in_half_the_bytes() {
        let (out, inp) = (19usize, 3 * GROUP);
        let (q, s) = matrix(out, inp, 7);
        let packed = Packed4::pack(&q, &s, out, inp);
        let (want_q, want_s) = simulated(&q, &s);
        let (got_q, got_s) = packed.unpack();
        assert_eq!(got_q, want_q);
        assert_eq!(bits(&got_s), bits(&want_s));
        assert_eq!(packed.bytes(), out * inp / 2 + 4 * out * 3);
    }

    #[test]
    fn packed_gemm_has_the_bits_of_the_int8_f32_kernel_on_the_simulated_matrix() {
        let inp = 3 * GROUP;
        let raw: Vec<(usize, Vec<i8>, Vec<f32>)> = [(37usize, 1u32), (16, 2), (5, 3)]
            .iter()
            .map(|&(out, seed)| {
                let (q, s) = matrix(out, inp, seed);
                (out, q, s)
            })
            .collect();
        let packed: Vec<Packed4> = raw.iter().map(|(out, q, s)| Packed4::pack(q, s, *out, inp)).collect();
        let refs: Vec<&Packed4> = packed.iter().collect();
        for tl in [1usize, 2, 3, 8, 9, 19] {
            let xs = activations(tl, inp);
            let got = gemm_packed4_many(&refs, &xs);
            assert_eq!(got.len(), raw.len());
            for ((out, q, s), y) in raw.iter().zip(&got) {
                let (sq, ss) = simulated(q, s);
                let mut want = vec![0f32; tl * out];
                gemm_i8_group128_with(Int8Kernel::F32, &sq, &ss, *out, inp, &xs, &mut want);
                assert_eq!(bits(y), bits(&want), "tl {tl}, out {out}");
            }
        }
    }
}
