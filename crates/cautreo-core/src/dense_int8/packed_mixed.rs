//! Mixed-width packed group-128 weights for NPS channel tiers: every group of 128 weights is kept
//! in the narrowest of three exact formats, chosen from its INT8 values (no requantization):
//!   2 bits: values in {-126, -42, 42, 126} (four levels, unit 42), 32 bytes per group
//!   4 bits: values `n * 18`, `n` in -7..=7 (unit 18), 64 bytes per group
//!   8 bits: anything else, the INT8 values, 128 bytes per group
//! The scales stay the INT8 ones. The kernel decodes each group back to its INT8 values and then does
//! the operations of the INT8 `f32` kernel in the same order, so the results are the same bits.
//! Off unless a `WeightStore` is asked to pack mixed (`VIVY_PACKED_MIXED=1`).

use super::{gemm_i8_group128_with, transpose_into, Int8Kernel, GROUP, MULTI_ROWS};
use rayon::prelude::*;

const UNIT4: i8 = 18;
const LEVELS2: [i8; 4] = [-126, -42, 42, 126];

/// Bytes of one group of the given width.
const fn group_bytes(width: u8) -> usize {
    GROUP * width as usize / 8
}

/// A `[out, inp]` matrix; row `r` is `data[row_off[r]..row_off[r + 1]]`, its groups in order, each in
/// the width `widths[r * ng + g]`.
pub struct PackedMixed {
    data: Vec<u8>,
    s: Vec<f32>,
    widths: Vec<u8>,
    row_off: Vec<usize>,
    out: usize,
    inp: usize,
}

fn width_of(group: &[i8]) -> u8 {
    if group.iter().all(|v| LEVELS2.contains(v)) {
        2
    } else if group.iter().all(|&v| v % UNIT4 == 0 && (-7 * UNIT4..=7 * UNIT4).contains(&v)) {
        4
    } else {
        8
    }
}

fn encode(group: &[i8], width: u8, dst: &mut [u8]) {
    match width {
        8 => dst.iter_mut().zip(group).for_each(|(d, &v)| *d = v as u8),
        4 => {
            // as Packed4: byte i of the b-th 16 holds weight 32b+i (low) and 32b+16+i (high)
            let code = |i: usize| (group[i] / UNIT4 + 8) as u8;
            for (b, chunk) in dst.chunks_mut(16).enumerate() {
                for (i, byte) in chunk.iter_mut().enumerate() {
                    *byte = code(32 * b + i) | (code(32 * b + 16 + i) << 4);
                }
            }
        }
        _ => {
            // byte j of the b-th 8 holds weights 32b+j, 32b+8+j, 32b+16+j, 32b+24+j (2 bits each)
            let code = |i: usize| LEVELS2.iter().position(|&l| l == group[i]).expect("2-bit level") as u8;
            for (b, chunk) in dst.chunks_mut(8).enumerate() {
                for (j, byte) in chunk.iter_mut().enumerate() {
                    let k = 32 * b + j;
                    *byte = code(k) | (code(k + 8) << 2) | (code(k + 16) << 4) | (code(k + 24) << 6);
                }
            }
        }
    }
}

impl PackedMixed {
    /// Pack an INT8 group-128 matrix (`q` is `[out, inp]`, `s` is `[out, inp / GROUP]`), exactly.
    pub fn pack(q: &[i8], s: &[f32], out: usize, inp: usize) -> Self {
        assert!(inp.is_multiple_of(GROUP) && q.len() == out * inp && s.len() == out * (inp / GROUP));
        let widths: Vec<u8> = q.par_chunks(GROUP).map(width_of).collect();
        let ng = inp / GROUP;
        let mut row_off = Vec::with_capacity(out + 1);
        row_off.push(0);
        for r in 0..out {
            let len: usize = widths[r * ng..(r + 1) * ng].iter().map(|&w| group_bytes(w)).sum();
            row_off.push(row_off[r] + len);
        }
        let mut data = vec![0u8; row_off[out]];
        let mut rows: Vec<&mut [u8]> = Vec::with_capacity(out);
        let mut rest = data.as_mut_slice();
        for r in 0..out {
            let (head, tail) = rest.split_at_mut(row_off[r + 1] - row_off[r]);
            rows.push(head);
            rest = tail;
        }
        rows.into_par_iter().enumerate().for_each(|(r, row)| {
            let mut at = 0;
            for g in 0..ng {
                let w = widths[r * ng + g];
                let n = group_bytes(w);
                encode(&q[r * inp + g * GROUP..r * inp + (g + 1) * GROUP], w, &mut row[at..at + n]);
                at += n;
            }
        });
        Self { data, s: s.to_vec(), widths, row_off, out, inp }
    }

    pub fn out_dim(&self) -> usize {
        self.out
    }

    pub fn in_dim(&self) -> usize {
        self.inp
    }

    /// Heap bytes of codes, scales and the width table.
    pub fn bytes(&self) -> usize {
        self.data.len() + 4 * self.s.len() + self.widths.len()
    }

    /// Groups stored at 2, 4 and 8 bits.
    pub fn width_counts(&self) -> [usize; 3] {
        [2u8, 4, 8].map(|w| self.widths.iter().filter(|&&x| x == w).count())
    }

    /// The INT8 values and scales this matrix stands for.
    pub fn unpack(&self) -> (Vec<i8>, Vec<f32>) {
        let ng = self.inp / GROUP;
        let mut q = vec![0i8; self.out * self.inp];
        for r in 0..self.out {
            let mut at = self.row_off[r];
            for g in 0..ng {
                let w = self.widths[r * ng + g];
                let dst = &mut q[r * self.inp + g * GROUP..r * self.inp + (g + 1) * GROUP];
                decode_group(&self.data[at..at + group_bytes(w)], w, dst);
                at += group_bytes(w);
            }
        }
        (q, self.s.clone())
    }
}

/// One group back to its 128 INT8 values.
fn decode_group(src: &[u8], width: u8, dst: &mut [i8]) {
    match width {
        8 => dst.iter_mut().zip(src).for_each(|(d, &b)| *d = b as i8),
        4 => {
            for (b, chunk) in src.chunks(16).enumerate() {
                for (i, &byte) in chunk.iter().enumerate() {
                    dst[32 * b + i] = ((byte & 0x0F) as i8 - 8) * UNIT4;
                    dst[32 * b + 16 + i] = ((byte >> 4) as i8 - 8) * UNIT4;
                }
            }
        }
        _ => {
            for (b, chunk) in src.chunks(8).enumerate() {
                for (j, &byte) in chunk.iter().enumerate() {
                    let k = 32 * b + j;
                    for (s, off) in [0usize, 8, 16, 24].iter().enumerate() {
                        dst[k + off] = LEVELS2[((byte >> (2 * s)) & 3) as usize];
                    }
                }
            }
        }
    }
}

/// `rows_dot_multi_avx512` of the parent module with each block of 32 weights decoded from its
/// group's width: the operations and their order per (row, vector) are the same, so the results are
/// the same bits.
///
/// # Safety
/// The CPU must support AVX-512F; `rows[r]` holds the packed groups of a row whose widths are
/// `widths[r]`, `scales[r]` has one value per group and every `xs[t]` has `scales[r].len() * GROUP`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn rows_dot_mixed_avx512<const R: usize, const N: usize>(rows: [&[u8]; R], widths: [&[u8]; R], scales: [&[f32]; R], xs: &[&[f32]; N]) -> [[f32; N]; R] {
    use std::arch::x86_64::*;
    let t4: [i8; 16] = std::array::from_fn(|c| if c == 0 { 0 } else { (c as i8 - 8) * UNIT4 });
    let t2: [i8; 16] = std::array::from_fn(|c| if c < 4 { LEVELS2[c] } else { 0 });
    // SAFETY: both tables hold 16 bytes
    let (lut4, lut2) = unsafe { (_mm_loadu_si128(t4.as_ptr().cast()), _mm_loadu_si128(t2.as_ptr().cast())) };
    let (m4, m2) = (_mm_set1_epi8(0x0F), _mm_set1_epi8(0x03));
    let mut total = [[_mm512_setzero_ps(); N]; R];
    let mut at = [0usize; R];
    for g in 0..scales[0].len() {
        let mut part = [[_mm512_setzero_ps(); N]; R];
        let mut other = [[_mm512_setzero_ps(); N]; R];
        for b in 0..4 {
            let k = g * GROUP + 32 * b;
            // SAFETY: the group's bytes lie inside rows[r]; k + 32 <= xs[t].len()
            unsafe {
                let f: [[__m512; 2]; R] = std::array::from_fn(|r| {
                    let p = rows[r].as_ptr().add(at[r]);
                    let (w0, w1) = match widths[r][g] {
                        8 => (_mm_loadu_si128(p.add(32 * b).cast()), _mm_loadu_si128(p.add(32 * b + 16).cast())),
                        4 => {
                            let c = _mm_loadu_si128(p.add(16 * b).cast());
                            (_mm_shuffle_epi8(lut4, _mm_and_si128(c, m4)), _mm_shuffle_epi8(lut4, _mm_and_si128(_mm_srli_epi16(c, 4), m4)))
                        }
                        _ => {
                            let c = _mm_loadl_epi64(p.add(8 * b).cast());
                            let s0 = _mm_and_si128(c, m2);
                            let s1 = _mm_and_si128(_mm_srli_epi16(c, 2), m2);
                            let s2 = _mm_and_si128(_mm_srli_epi16(c, 4), m2);
                            let s3 = _mm_and_si128(_mm_srli_epi16(c, 6), m2);
                            (_mm_shuffle_epi8(lut2, _mm_unpacklo_epi64(s0, s1)), _mm_shuffle_epi8(lut2, _mm_unpacklo_epi64(s2, s3)))
                        }
                    };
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
            at[r] += group_bytes(widths[r][g]);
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
unsafe fn row_chunk_mixed_avx512<const N: usize>(m: &PackedMixed, x: &[&[f32]; N], first: usize, ys: &mut [f32]) {
    let ng = m.inp / GROUP;
    let row = |r: usize| &m.data[m.row_off[r]..m.row_off[r + 1]];
    let width = |r: usize| &m.widths[r * ng..(r + 1) * ng];
    let scale = |r: usize| &m.s[r * ng..(r + 1) * ng];
    let (pairs, last) = ys.as_chunks_mut::<N>().0.as_chunks_mut::<2>();
    let done = pairs.len() * 2;
    for (i, dst) in pairs.iter_mut().enumerate() {
        let r = first + 2 * i;
        // SAFETY: forwarded from the caller
        *dst = unsafe { rows_dot_mixed_avx512::<2, N>([row(r), row(r + 1)], [width(r), width(r + 1)], [scale(r), scale(r + 1)], x) };
    }
    if let [dst] = last {
        let r = first + done;
        // SAFETY: forwarded from the caller
        *dst = unsafe { rows_dot_mixed_avx512::<1, N>([row(r)], [width(r)], [scale(r)], x) }[0];
    }
}

/// Up to `MULTI_ROWS` activation vectors through several matrices as one parallel loop;
/// `by_row[m]` is `[out_m, n]`.
///
/// # Safety
/// The CPU must support AVX-512F; `xs` holds whole vectors of the width of every matrix.
#[cfg(target_arch = "x86_64")]
unsafe fn block_mixed_avx512(mats: &[&PackedMixed], inp: usize, xs: &[f32], by_row: &mut [Vec<f32>]) {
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
                unsafe { row_chunk_mixed_avx512::<$n>(mats[m], &x, first, ys) }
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

/// The same activations `[tl, inp]` through several mixed-width matrices; each result is
/// `[tl, out]` with the bits of the INT8 `f32` kernel on [`PackedMixed::unpack`].
pub fn gemm_mixed_many(mats: &[&PackedMixed], xs: &[f32]) -> Vec<Vec<f32>> {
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
            unsafe { block_mixed_avx512(mats, inp, x, &mut by_row) };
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

    /// Rows mixing the three formats (tier layout: some rows 2-bit, some 4-bit, some 8-bit, and
    /// column groups of different widths inside one row), plus an all-zero group.
    fn tiered(out: usize, inp: usize, seed: u32) -> (Vec<i8>, Vec<f32>) {
        let mut state = seed;
        let mut next = move || {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (state >> 8) as usize
        };
        let ng = inp / GROUP;
        let mut q = vec![0i8; out * inp];
        for r in 0..out {
            for g in 0..ng {
                let kind = (r + 2 * g + seed as usize) % 3;
                for k in 0..GROUP {
                    q[r * inp + g * GROUP + k] = match kind {
                        0 => LEVELS2[next() % 4],
                        1 => ((next() % 15) as i8 - 7) * UNIT4,
                        _ => (next() % 255) as i32 as i8,
                    };
                }
            }
        }
        q[GROUP..2 * GROUP].fill(0);
        let s = (0..out * ng).map(|i| 0.0003 * (i % 11 + 1) as f32).collect();
        (q, s)
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|x| x.to_bits()).collect()
    }

    #[test]
    fn packing_is_exact_and_picks_the_narrowest_width() {
        let (out, inp) = (23usize, 5 * GROUP);
        let (q, s) = tiered(out, inp, 3);
        let m = PackedMixed::pack(&q, &s, out, inp);
        let (got_q, got_s) = m.unpack();
        assert_eq!(got_q, q);
        assert_eq!(bits(&got_s), bits(&s));
        let [two, four, eight] = m.width_counts();
        assert!(two > 0 && four > 0 && eight > 0);
        assert_eq!(m.data.len(), two * 32 + four * 64 + eight * 128);
        assert!(m.bytes() < q.len() + 4 * s.len() + m.widths.len());
    }

    #[test]
    fn mixed_gemm_has_the_bits_of_the_int8_f32_kernel() {
        let inp = 4 * GROUP;
        let raw: Vec<(usize, Vec<i8>, Vec<f32>)> = [(37usize, 1u32), (16, 2), (5, 3)]
            .iter()
            .map(|&(out, seed)| {
                let (q, s) = tiered(out, inp, seed);
                (out, q, s)
            })
            .collect();
        let packed: Vec<PackedMixed> = raw.iter().map(|(out, q, s)| PackedMixed::pack(q, s, *out, inp)).collect();
        let refs: Vec<&PackedMixed> = packed.iter().collect();
        for tl in [1usize, 2, 3, 8, 9, 19] {
            let xs: Vec<f32> = (0..tl * inp).map(|i| ((i * 7919 % 1009) as f32 - 504.0) / 257.0).collect();
            let got = gemm_mixed_many(&refs, &xs);
            for ((out, q, s), y) in raw.iter().zip(&got) {
                let mut want = vec![0f32; tl * out];
                gemm_i8_group128_with(Int8Kernel::F32, q, s, *out, inp, &xs, &mut want);
                assert_eq!(bits(y), bits(&want), "tl {tl}, out {out}");
            }
        }
    }
}
