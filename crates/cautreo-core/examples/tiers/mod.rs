//! Fake-quantized three-tier compression of one SwiGLU FFN, channel by channel (measurement only).
//!
//! A channel (gate row, up row, down column) is held at 8, 4 or 2 bits. Channels of a tier are
//! made contiguous (a permutation, which does not change what the FFN computes) so that the
//! group-128 scales of `down_proj` never mix tiers. Every result is an exact INT8 matrix with one
//! scale per group, so the production kernels run it unchanged.

use anyhow::{bail, Context, Result};
use cautreo_core::dense_int8::{Dtype, Int8Index};
use rayon::prelude::*;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

pub const GROUP: usize = 128;

#[derive(Clone, Debug)]
pub struct ChannelPlan {
    pub avg_bits: f64,
    pub random: bool,
    pub refit: bool,
    pub compensate: bool,
    /// Code the 2-bit tier with a vector codebook of this dimension (one codebook per matrix).
    pub codebook_dim: Option<usize>,
}

/// INT8 values per level of each tier, so that every tier is an exact INT8 matrix.
const UNIT_2: f32 = 42.0; // levels -3, -1, 1, 3
const UNIT_4: f32 = 18.0; // levels -7..=7

/// Step of a group: 2 bits use `{±1, ±3} x step` with the step that minimises squared error,
/// 4 bits `n x max / 7`, 8 bits `n x max / 127`.
fn step_of(w: &[f32], bits: u8) -> f32 {
    let max = w.iter().fold(0f32, |m, v| m.max(v.abs()));
    match bits {
        2 => {
            let mut best = (f32::INFINITY, 0f32);
            for k in 1..=48 {
                let step = max * k as f32 / 96.0;
                let error: f32 = w.iter().map(|&v| (v.abs() - nearest(v.abs(), step, 2) * step).powi(2)).sum();
                if error < best.0 {
                    best = (error, step);
                }
            }
            best.1
        }
        4 => max / 7.0,
        _ => max / 127.0,
    }
}

/// The level (in steps) a value is rounded to.
fn nearest(v: f32, step: f32, bits: u8) -> f32 {
    match bits {
        2 => {
            let magnitude = if v.abs() < 2.0 * step { 1.0 } else { 3.0 };
            magnitude * if v < 0.0 { -1.0 } else { 1.0 }
        }
        4 => (v / step).round().clamp(-7.0, 7.0),
        _ => (v / step).round().clamp(-127.0, 127.0),
    }
}

/// INT8 value and scale factor of a level.
fn stored(level: f32, bits: u8) -> i8 {
    let unit = match bits {
        2 => UNIT_2,
        4 => UNIT_4,
        _ => 1.0,
    };
    (level * unit) as i8
}

fn scale_of(step: f32, bits: u8) -> f32 {
    match bits {
        2 => step / UNIT_2,
        4 => step / UNIT_4,
        _ => step,
    }
}

/// One group of 128 values rounded to a tier.
pub fn quantize_group(w: &[f32], bits: u8) -> ([i8; GROUP], f32) {
    assert_eq!(w.len(), GROUP);
    let step = step_of(w, bits);
    if step == 0.0 {
        return ([0; GROUP], 0.0);
    }
    (std::array::from_fn(|i| stored(nearest(w[i], step, bits), bits)), scale_of(step, bits))
}

/// Scale that minimises `sum_c (scale * q_c - w_c)^2 * E[x_c^2]` for the chosen levels (closed
/// form least squares); `scale` is kept when the levels carry no energy.
pub fn refit_scale(w: &[f32], q: &[i8], scale: f32, ex2: &[f32]) -> f32 {
    let (mut num, mut den) = (0f64, 0f64);
    for ((&w, &q), &e) in w.iter().zip(q).zip(ex2) {
        num += f64::from(w) * f64::from(q) * f64::from(e);
        den += f64::from(q) * f64::from(q) * f64::from(e);
    }
    if den > 0.0 && num > 0.0 {
        (num / den) as f32
    } else {
        scale
    }
}

/// Lower Cholesky factor of a symmetric positive definite `n x n` matrix.
fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let sum: f64 = (0..j).map(|k| l[i * n + k] * l[j * n + k]).sum();
            if i == j {
                let d = a[i * n + i] - sum;
                if d <= 0.0 || d.is_nan() {
                    return None;
                }
                l[i * n + i] = d.sqrt();
            } else {
                l[i * n + j] = (a[i * n + j] - sum) / l[j * n + j];
            }
        }
    }
    Some(l)
}

/// The upper factor `U` of the damped inverse second moment (`H^-1 = U^T U`), as GPTQ uses it.
pub fn inverse_factor(h: &[f64]) -> Option<Vec<f32>> {
    let n = GROUP;
    let damp = 0.01 * (0..n).map(|i| h[i * n + i]).sum::<f64>() / n as f64 + 1e-12;
    let mut a = h.to_vec();
    for i in 0..n {
        a[i * n + i] += damp;
    }
    let l = cholesky(&a, n)?;
    // inverse of L by forward substitution, then H^-1 = L^-T L^-1
    let mut li = vec![0f64; n * n];
    for c in 0..n {
        for i in c..n {
            let rhs = if i == c { 1.0 } else { 0.0 };
            let sum: f64 = (c..i).map(|k| l[i * n + k] * li[k * n + c]).sum();
            li[i * n + c] = (rhs - sum) / l[i * n + i];
        }
    }
    let mut inv = vec![0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            inv[i * n + j] = (i.max(j)..n).map(|k| li[k * n + i] * li[k * n + j]).sum();
        }
    }
    let l2 = cholesky(&inv, n)?;
    // l2 l2^T = H^-1; GPTQ wants the factor eliminating inputs first to last
    let mut u = vec![0f32; n * n];
    for i in 0..n {
        for j in i..n {
            u[i * n + j] = l2[j * n + i] as f32;
        }
    }
    Some(u)
}

/// Sequential rounding that moves each value's rounding error onto the values still to be rounded,
/// weighted by how their inputs correlate (GPTQ within one group, no training).
pub fn compensated_group(w: &[f32], bits: u8, factor: &[f32]) -> ([i8; GROUP], f32) {
    assert!(w.len() == GROUP && factor.len() == GROUP * GROUP);
    let step = step_of(w, bits);
    if step == 0.0 {
        return ([0; GROUP], 0.0);
    }
    let mut work: [f32; GROUP] = std::array::from_fn(|i| w[i]);
    let mut q = [0i8; GROUP];
    for i in 0..GROUP {
        let level = nearest(work[i], step, bits);
        q[i] = stored(level, bits);
        let error = work[i] - level * step;
        let diagonal = factor[i * GROUP + i];
        if diagonal != 0.0 {
            for j in i + 1..GROUP {
                work[j] -= error * factor[i * GROUP + j] / diagonal;
            }
        }
    }
    (q, scale_of(step, bits))
}

/// Vector quantization of normalised weights: every `dim` consecutive values of a group share one
/// of `2^(2 * dim)` code words (2 bits per weight), learned by k-means without gradients.
pub struct Codebook {
    pub dim: usize,
    words: Vec<f32>,
}

/// A group divided by its root mean square (the scale stays per group).
fn unit(w: &[f32; GROUP]) -> (f32, [f32; GROUP]) {
    let rms = (w.iter().map(|v| v * v).sum::<f32>() / GROUP as f32).sqrt();
    if rms == 0.0 {
        (0.0, [0.0; GROUP])
    } else {
        (rms, std::array::from_fn(|i| w[i] / rms))
    }
}

impl Codebook {
    #[cfg(test)]
    pub fn codes(&self) -> usize {
        self.words.len() / self.dim
    }

    fn nearest(&self, v: &[f32]) -> usize {
        let mut best = (f32::INFINITY, 0);
        for (i, word) in self.words.chunks_exact(self.dim).enumerate() {
            let d: f32 = word.iter().zip(v).map(|(a, b)| (a - b) * (a - b)).sum();
            if d < best.0 {
                best = (d, i);
            }
        }
        best.1
    }

    /// Lloyd iterations from evenly spaced samples of the data (deterministic).
    pub fn train(groups: &[[f32; GROUP]], dim: usize, iterations: usize) -> Self {
        assert!(GROUP.is_multiple_of(dim) && !groups.is_empty());
        let data: Vec<f32> = groups.iter().flat_map(|g| unit(g).1).collect();
        let n = data.len() / dim;
        let codes = 1usize << (2 * dim);
        // seeds: samples ordered by their sum, evenly spaced, so the code words start spread out
        let mut order: Vec<usize> = (0..n).collect();
        let sum = |i: usize| data[i * dim..(i + 1) * dim].iter().enumerate().map(|(k, v)| v * (1.0 + 0.37 * k as f32)).sum::<f32>();
        order.sort_by(|&a, &b| sum(a).total_cmp(&sum(b)).then(a.cmp(&b)));
        let words = (0..codes).flat_map(|c| { let i = order[(2 * c + 1) * n / (2 * codes)]; data[i * dim..(i + 1) * dim].to_vec() }).collect();
        let mut book = Self { dim, words };
        for _ in 0..iterations {
            let assigned: Vec<usize> = data.par_chunks(dim).map(|v| book.nearest(v)).collect();
            let mut total = vec![0f64; codes * dim];
            let mut count = vec![0usize; codes];
            for (v, &c) in data.chunks_exact(dim).zip(&assigned) {
                count[c] += 1;
                total[c * dim..(c + 1) * dim].iter_mut().zip(v).for_each(|(t, &x)| *t += f64::from(x));
            }
            for c in 0..codes {
                if count[c] > 0 {
                    for k in 0..dim {
                        book.words[c * dim + k] = (total[c * dim + k] / count[c] as f64) as f32;
                    }
                }
            }
        }
        book
    }

    /// One group as INT8 values (the code words rounded to 1/127) and its scale.
    pub fn quantize(&self, w: &[f32; GROUP]) -> ([i8; GROUP], f32) {
        let (rms, v) = unit(w);
        if rms == 0.0 {
            return ([0; GROUP], 0.0);
        }
        // the largest code word of the book maps to 127
        let top = self.words.iter().fold(1e-6f32, |m, x| m.max(x.abs()));
        let mut q = [0i8; GROUP];
        for (out, part) in q.chunks_exact_mut(self.dim).zip(v.chunks_exact(self.dim)) {
            let c = self.nearest(part);
            for (o, &x) in out.iter_mut().zip(&self.words[c * self.dim..(c + 1) * self.dim]) {
                *o = (x / top * 127.0).round().clamp(-127.0, 127.0) as i8;
            }
        }
        (q, rms * top / 127.0)
    }
}

/// Channels at (8, 4, 2) bits, in whole groups of 128: one group of 8-bit anchors (about 1 %),
/// then as many 4-bit groups as make the average `avg_bits`. Above 4 bits there is no 2-bit tier:
/// as many 8-bit groups as the budget allows, the rest at 4 bits.
pub fn tier_counts(avg_bits: f64, channels: usize) -> (usize, usize, usize) {
    let groups = channels / GROUP;
    if avg_bits > 4.0 {
        let eight = (((avg_bits - 4.0) / 4.0 * groups as f64).floor() as usize).clamp(1, groups);
        return (eight * GROUP, (groups - eight) * GROUP, 0);
    }
    let eight = 1;
    let four = ((avg_bits * groups as f64 - 8.0 * eight as f64 - 2.0 * (groups - eight) as f64) / 2.0).round().clamp(0.0, (groups - eight) as f64) as usize;
    (eight * GROUP, four * GROUP, (groups - eight - four) * GROUP)
}

/// Calibration inputs of one layer's FFN: `x` `[tokens, hidden]` and the channel outputs
/// `silu(gate x) * up x` `[tokens, channels]`.
pub struct LayerStats {
    x: Vec<f32>,
    p: Vec<f32>,
    hidden: usize,
    channels: usize,
    x2: Vec<f32>,
    p2: Vec<f32>,
    x_factors: OnceLock<Vec<Vec<f32>>>,
}

fn mean_square(rows: &[f32], width: usize) -> Vec<f32> {
    let n = (rows.len() / width).max(1);
    let mut sum = vec![0f64; width];
    for row in rows.chunks_exact(width) {
        sum.iter_mut().zip(row).for_each(|(s, &v)| *s += f64::from(v) * f64::from(v));
    }
    sum.iter().map(|&v| (v / n as f64) as f32).collect()
}

/// GPTQ factor of every group of 128 columns of `rows`, columns taken in `order`.
fn factors(rows: &[f32], width: usize, order: &[usize]) -> Vec<Vec<f32>> {
    let n = (rows.len() / width).max(1);
    order
        .par_chunks(GROUP)
        .map(|cols| {
            let data: Vec<f64> = rows.chunks_exact(width).flat_map(|row| cols.iter().map(move |&c| f64::from(row[c]))).collect();
            let mut h = vec![0f64; GROUP * GROUP];
            for sample in data.as_chunks::<GROUP>().0.iter() {
                for i in 0..GROUP {
                    let v = sample[i];
                    for j in i..GROUP {
                        h[i * GROUP + j] += v * sample[j];
                    }
                }
            }
            for i in 0..GROUP {
                for j in i..GROUP {
                    h[i * GROUP + j] /= n as f64;
                    h[j * GROUP + i] = h[i * GROUP + j];
                }
            }
            // a group with no signal gets the identity (plain rounding)
            inverse_factor(&h).unwrap_or_else(|| (0..GROUP * GROUP).map(|k| f32::from(u8::from(k / GROUP == k % GROUP))).collect())
        })
        .collect()
}

impl LayerStats {
    pub fn new(x: Vec<f32>, p: Vec<f32>, hidden: usize) -> Self {
        let channels = p.len() / (x.len() / hidden);
        let (x2, p2) = (mean_square(&x, hidden), mean_square(&p, channels));
        Self { x, p, hidden, channels, x2, p2, x_factors: OnceLock::new() }
    }

    fn x_factors(&self) -> &[Vec<f32>] {
        self.x_factors.get_or_init(|| factors(&self.x, self.hidden, &(0..self.hidden).collect::<Vec<_>>()))
    }
}

pub struct Tiered {
    pub gate: (Vec<i8>, Vec<f32>),
    pub up: (Vec<i8>, Vec<f32>),
    pub down: (Vec<i8>, Vec<f32>),
    /// Bits of every channel, in the original channel order (the offline table).
    pub channel_bits: Vec<u8>,
}

fn dequant(q: &[i8], scale: f32) -> [f32; GROUP] {
    std::array::from_fn(|i| f32::from(q[i]) * scale)
}

/// Sensitivity of every channel to 2-bit rounding on the calibration traffic: activation energy
/// times the output error (its `down` column) plus the error of the activation itself (its `gate`
/// and `up` rows, relative), scaled by the column's size.
fn sensitivity(hidden: usize, gate: &(Vec<i8>, Vec<f32>), up: &(Vec<i8>, Vec<f32>), down: &(Vec<i8>, Vec<f32>), stats: &LayerStats) -> Vec<f64> {
    let channels = stats.channels;
    let (ng, nd) = (hidden / GROUP, channels / GROUP);
    let relative_row_error = |m: &(Vec<i8>, Vec<f32>), c: usize| -> f64 {
        let (mut err, mut size) = (0f64, 0f64);
        for g in 0..ng {
            let w = dequant(&m.0[c * hidden + g * GROUP..], m.1[c * ng + g]);
            let (q, s) = quantize_group(&w, 2);
            for k in 0..GROUP {
                let e = f64::from(stats.x2[g * GROUP + k]);
                err += f64::from(f32::from(q[k]) * s - w[k]).powi(2) * e;
                size += f64::from(w[k]).powi(2) * e;
            }
        }
        if size > 0.0 {
            err / size
        } else {
            0.0
        }
    };
    (0..channels)
        .into_par_iter()
        .map(|c| {
            let column: Vec<f32> = (0..hidden).map(|r| f32::from(down.0[r * channels + c]) * down.1[r * nd + c / GROUP]).collect();
            let (mut error, mut size) = (0f64, 0f64);
            for chunk in column.as_chunks::<GROUP>().0.iter() {
                let (q, s) = quantize_group(chunk, 2);
                for k in 0..GROUP {
                    error += f64::from(f32::from(q[k]) * s - chunk[k]).powi(2);
                    size += f64::from(chunk[k]).powi(2);
                }
            }
            f64::from(stats.p2[c]) * (error + size * (relative_row_error(gate, c) + relative_row_error(up, c)))
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn round_group(w: &[f32; GROUP], bits: u8, plan: &ChannelPlan, factor: Option<&[f32]>, book: Option<&Codebook>, ex2: &[f32], q: &mut [i8], scale: &mut f32) {
    let (values, mut s) = match (factor, book) {
        (_, Some(b)) if bits == 2 => b.quantize(w),
        (Some(f), _) if plan.compensate && bits == 2 => compensated_group(w, bits, f),
        _ => quantize_group(w, bits),
    };
    if plan.refit {
        s = refit_scale(w, &values, s, ex2);
    }
    q.copy_from_slice(&values);
    *scale = s;
}

/// Compress one FFN. The channels are reordered by tier in all three matrices.
pub fn apply(plan: &ChannelPlan, layer: usize, hidden: usize, gate: (Vec<i8>, Vec<f32>), up: (Vec<i8>, Vec<f32>), down: (Vec<i8>, Vec<f32>), stats: &LayerStats) -> Result<Tiered> {
    let channels = stats.channels;
    if hidden != stats.hidden || gate.0.len() != channels * hidden || up.0.len() != gate.0.len() || down.0.len() != hidden * channels {
        bail!("layer {layer}: FFN shapes do not match the calibration");
    }
    let (ng, nd) = (hidden / GROUP, channels / GROUP);
    let (eight, four, two) = tier_counts(plan.avg_bits, channels);
    let score: Vec<f64> = if plan.random {
        (0..channels).map(|c| ((((c + 1) as u64 + 1_000_003 * layer as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> 11) as f64).collect()
    } else {
        sensitivity(hidden, &gate, &up, &down, stats)
    };
    let mut ranked: Vec<usize> = (0..channels).collect();
    ranked.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(a.cmp(&b)));
    let mut channel_bits = vec![2u8; channels];
    for (rank, &c) in ranked.iter().enumerate() {
        channel_bits[c] = if rank < eight { 8 } else if rank < eight + four { 4 } else { 2 };
    }
    // new order: the 2-bit channels, then 4, then 8; original order inside a tier
    let mut order: Vec<usize> = (0..channels).collect();
    order.sort_by_key(|&c| (channel_bits[c], c));
    debug_assert_eq!(two % GROUP, 0);

    // one codebook per matrix, from every 8th group of its 2-bit channels
    let two_bit: Vec<usize> = order.iter().copied().filter(|&c| channel_bits[c] == 2).collect();
    let book_of = |sample: Vec<[f32; GROUP]>| plan.codebook_dim.filter(|_| !sample.is_empty()).map(|dim| Codebook::train(&sample, dim, 10));
    let row_sample = |m: &(Vec<i8>, Vec<f32>)| -> Vec<[f32; GROUP]> {
        two_bit.iter().flat_map(|&c| (0..ng).map(move |g| (c, g))).step_by(8).map(|(c, g)| dequant(&m.0[c * hidden + g * GROUP..], m.1[c * ng + g])).collect()
    };
    let rows = |m: &(Vec<i8>, Vec<f32>)| -> (Vec<i8>, Vec<f32>) {
        let book = if plan.codebook_dim.is_some() { book_of(row_sample(m)) } else { None };
        let mut q = vec![0i8; channels * hidden];
        let mut s = vec![0f32; channels * ng];
        let x_factors = plan.compensate.then(|| stats.x_factors());
        q.par_chunks_mut(hidden).zip(s.par_chunks_mut(ng)).enumerate().for_each(|(new, (q, s))| {
            let c = order[new];
            for g in 0..ng {
                let w = dequant(&m.0[c * hidden + g * GROUP..], m.1[c * ng + g]);
                let factor = x_factors.map(|f| f[g].as_slice());
                round_group(&w, channel_bits[c], plan, factor, book.as_ref(), &stats.x2[g * GROUP..(g + 1) * GROUP], &mut q[g * GROUP..(g + 1) * GROUP], &mut s[g]);
            }
        });
        (q, s)
    };
    let new_gate = rows(&gate);
    let new_up = rows(&up);

    let p_factors = plan.compensate.then(|| factors(&stats.p, channels, &order));
    let p2_new: Vec<f32> = order.iter().map(|&c| stats.p2[c]).collect();
    let mut q = vec![0i8; hidden * channels];
    let mut s = vec![0f32; hidden * nd];
    let down_group = |r: usize, g: usize| -> [f32; GROUP] {
        std::array::from_fn(|k| {
            let c = order[g * GROUP + k];
            f32::from(down.0[r * channels + c]) * down.1[r * nd + c / GROUP]
        })
    };
    let down_book = if plan.codebook_dim.is_some() {
        let two_groups: Vec<usize> = (0..nd).filter(|&g| channel_bits[order[g * GROUP]] == 2).collect();
        book_of((0..hidden).flat_map(|r| two_groups.iter().map(move |&g| (r, g))).step_by(8).map(|(r, g)| down_group(r, g)).collect())
    } else {
        None
    };
    q.par_chunks_mut(channels).zip(s.par_chunks_mut(nd)).enumerate().for_each(|(r, (q, s))| {
        for g in 0..nd {
            let w = down_group(r, g);
            let factor = p_factors.as_ref().map(|f| f[g].as_slice());
            round_group(&w, channel_bits[order[g * GROUP]], plan, factor, down_book.as_ref(), &p2_new[g * GROUP..(g + 1) * GROUP], &mut q[g * GROUP..(g + 1) * GROUP], &mut s[g]);
        }
    });
    Ok(Tiered { gate: new_gate, up: new_up, down: (q, s), channel_bits })
}

/// IEEE 754 single to half, round to nearest even.
pub fn f32_to_f16(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | u16::from(mant != 0) << 9;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rounded = (m + half - 1 + ((m >> shift) & 1)) >> shift;
        return sign | rounded as u16;
    }
    let rounded = (mant + 0x0fff + ((mant >> 13) & 1)) >> 13;
    sign | ((((e as u32) << 10) + rounded) as u16)
}

/// A copy of the INT8 model directory whose matrices can be replaced in place. Files start as hard
/// links to the source (no disk space) and become real copies on their first changed write, so
/// only the files a config actually changes take space; a patch equal to the source is skipped.
pub struct Export {
    from: PathBuf,
    to: PathBuf,
    copied: std::sync::Mutex<std::collections::HashSet<PathBuf>>,
}

impl Export {
    /// Links `backbone/`, `ffn/` and `metadata/` of `from` into the new directory `to`.
    pub fn create(from: &Path, to: &Path) -> Result<Self> {
        if to.exists() {
            bail!("{} already exists", to.display());
        }
        for sub in ["backbone", "ffn", "metadata"] {
            std::fs::create_dir_all(to.join(sub))?;
            for entry in std::fs::read_dir(from.join(sub))? {
                let path = entry?.path();
                if path.is_file() {
                    let target = to.join(sub).join(path.file_name().context("file name")?);
                    if std::fs::hard_link(&path, &target).is_err() {
                        std::fs::copy(&path, &target)?;
                    }
                }
            }
        }
        Ok(Self { from: from.to_path_buf(), to: to.to_path_buf(), copied: Default::default() })
    }

    fn write(&self, source: &Path, at: u64, bytes: &[u8]) -> Result<()> {
        let target = self.to.join(source.strip_prefix(&self.from)?);
        let mut copied = self.copied.lock().map_err(|_| anyhow::anyhow!("export lock"))?;
        if !copied.contains(&target) {
            // break the hard link before the first write so the source stays untouched
            let tmp = target.with_extension("cow");
            std::fs::copy(source, &tmp)?;
            std::fs::rename(&tmp, &target)?;
            copied.insert(target.clone());
        }
        let mut f = std::fs::OpenOptions::new().write(true).open(&target)?;
        f.seek(SeekFrom::Start(at))?;
        f.write_all(bytes)?;
        Ok(())
    }

    fn unchanged(source: &Path, at: u64, bytes: &[u8]) -> Result<bool> {
        let mut f = std::fs::File::open(source)?;
        f.seek(SeekFrom::Start(at))?;
        let mut old = vec![0u8; bytes.len()];
        std::io::Read::read_exact(&mut f, &mut old)?;
        Ok(old == bytes)
    }

    /// Replace the INT8 weights and F16 scales of `base` with `q` and `s`.
    pub fn patch(&self, index: &Int8Index, base: &str, q: &[i8], s: &[f32]) -> Result<()> {
        let weights = index.get(&format!("{base}.qweight"))?;
        let scales = index.get(&format!("{base}.scale"))?;
        if weights.dtype != Dtype::I8 || scales.dtype != Dtype::F16 || weights.len as usize != q.len() || scales.len as usize != 2 * s.len() {
            bail!("{base}: export shapes differ from the source");
        }
        let q: Vec<u8> = q.iter().map(|&v| v as u8).collect();
        let s: Vec<u8> = s.iter().flat_map(|&v| f32_to_f16(v).to_le_bytes()).collect();
        if Self::unchanged(&weights.file, weights.start, &q)? && Self::unchanged(&scales.file, scales.start, &s)? {
            return Ok(());
        }
        self.write(&weights.file, weights.start, &q)?;
        self.write(&scales.file, scales.start, &s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn group(seed: u32) -> Vec<f32> {
        let mut s = seed;
        (0..GROUP)
            .map(|_| {
                s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                (((s >> 8) % 2001) as f32 - 1000.0) / 1000.0
            })
            .collect()
    }

    fn error(w: &[f32], q: &[i8], s: f32, ex2: &[f32]) -> f32 {
        w.iter().zip(q).zip(ex2).map(|((&w, &q), &e)| (f32::from(q) * s - w).powi(2) * e).sum()
    }

    #[test]
    fn each_tier_has_at_most_its_levels_and_more_bits_mean_less_error() {
        let w = group(3);
        let ex2 = vec![1.0f32; GROUP];
        let mut errors = Vec::new();
        for (bits, levels) in [(2u8, 4usize), (4, 15), (8, 255)] {
            let (q, s) = quantize_group(&w, bits);
            let mut distinct = q.to_vec();
            distinct.sort_unstable();
            distinct.dedup();
            assert!(distinct.len() <= levels, "{bits} bits: {} levels", distinct.len());
            errors.push(error(&w, &q, s, &ex2));
        }
        assert!(errors[0] > 4.0 * errors[1] && errors[1] > 4.0 * errors[2], "{errors:?}");
        assert_eq!(quantize_group(&[0.0; GROUP], 2), ([0; GROUP], 0.0));
    }

    #[test]
    fn refitted_scale_is_the_least_squares_one() {
        let w = group(11);
        let ex2: Vec<f32> = (0..GROUP).map(|i| if i % 5 == 0 { 20.0 } else { 0.5 }).collect();
        let (q, s) = quantize_group(&w, 2);
        let best = refit_scale(&w, &q, s, &ex2);
        let at = error(&w, &q, best, &ex2);
        assert!(at <= error(&w, &q, s, &ex2));
        for other in [best * 0.98, best * 1.02] {
            assert!(at <= error(&w, &q, other, &ex2));
        }
    }

    #[test]
    fn compensated_rounding_lowers_the_error_of_correlated_inputs() {
        // neighbouring inputs strongly correlated: H_ij = 0.9^|i-j|
        let h: Vec<f64> = (0..GROUP * GROUP).map(|k| 0.9f64.powi((k / GROUP).abs_diff(k % GROUP) as i32)).collect();
        let factor = inverse_factor(&h).unwrap();
        let output_error = |w: &[f32], q: &[i8], s: f32| -> f64 {
            let d: Vec<f64> = w.iter().zip(q).map(|(&w, &q)| f64::from(f32::from(q) * s - w)).collect();
            (0..GROUP).map(|i| (0..GROUP).map(|j| d[i] * h[i * GROUP + j] * d[j]).sum::<f64>()).sum()
        };
        let (mut plain, mut better) = (0.0, 0.0);
        for seed in 0..8 {
            let w = group(100 + seed);
            let (q, s) = quantize_group(&w, 2);
            let (qc, sc) = compensated_group(&w, 2, &factor);
            plain += output_error(&w, &q, s);
            better += output_error(&w, &qc, sc);
        }
        assert!(better < 0.7 * plain, "{better} vs {plain}");
    }

    #[test]
    fn codebook_of_vectors_beats_scalar_two_bit_at_the_same_rate() {
        // bell-shaped weights, as trained matrices have
        let mut seed = 5u32;
        let mut uniform = move || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            ((seed >> 8) % 10_000) as f32 / 10_000.0
        };
        let groups: Vec<[f32; GROUP]> = (0..600).map(|_| std::array::from_fn(|_| (uniform() + uniform() + uniform() + uniform() - 2.0) * 0.4)).collect();
        let error = |w: &[f32; GROUP], q: &[i8; GROUP], s: f32| -> f64 { (0..GROUP).map(|i| f64::from(f32::from(q[i]) * s - w[i]).powi(2)).sum() };
        let scalar: f64 = groups.iter().map(|w| { let (q, s) = quantize_group(w, 2); error(w, &q, s) }).sum();
        let mut last = scalar;
        for dim in [2usize, 4] {
            let book = Codebook::train(&groups, dim, 12);
            assert_eq!((book.dim, book.codes()), (dim, 1 << (2 * dim)));
            let vq: f64 = groups.iter().map(|w| { let (q, s) = book.quantize(w); error(w, &q, s) }).sum();
            println!("dim {dim}: error {vq:.1} vs scalar {scalar:.1}");
            // theory for bell-shaped data at 2 bits: a small gain at 2 dimensions, more at 4
            let need = if dim == 2 { 0.99 } else { 0.92 };
            assert!(vq < need * scalar && vq < last, "dim {dim}: {vq} vs {last}");
            last = vq;
        }
        let book = Codebook::train(&groups, 2, 3);
        assert_eq!(book.quantize(&[0.0; GROUP]), ([0; GROUP], 0.0));
    }

    #[test]
    fn half_precision_conversion_round_trips() {
        for v in [0.0f32, 1.0, -2.5, 6.1e-5, 3.0e-7, 0.000123, 65504.0] {
            let back = cautreo_core::dense_int8::f16_to_f32(f32_to_f16(v));
            assert!((back - v).abs() <= v.abs() * 0.001 + 6e-8, "{v} -> {back}");
        }
    }

    #[test]
    fn eight_bit_tiers_keep_the_ffn_function_despite_the_channel_permutation() {
        let (hidden, channels, tokens) = (2 * GROUP, 4 * GROUP, 40usize);
        let int8 = |rows: usize, cols: usize, seed: usize| -> (Vec<i8>, Vec<f32>) {
            ((0..rows * cols).map(|i| (((i * 37 + seed) % 255) as i32 - 127) as i8).collect(), (0..rows * cols / GROUP).map(|i| 0.0004 * (1 + i % 7) as f32).collect())
        };
        let (gate, up, down) = (int8(channels, hidden, 1), int8(channels, hidden, 91), int8(hidden, channels, 17));
        let x: Vec<f32> = (0..tokens * hidden).map(|i| ((i * 31 % 101) as f32 - 50.0) / 40.0).collect();
        let ffn = |gate: &(Vec<i8>, Vec<f32>), up: &(Vec<i8>, Vec<f32>), down: &(Vec<i8>, Vec<f32>)| -> (Vec<f32>, Vec<f32>) {
            let mul = |m: &(Vec<i8>, Vec<f32>), out: usize, inp: usize, x: &[f32]| {
                let mut y = vec![0f32; x.len() / inp * out];
                cautreo_core::dense_int8::gemm_i8_group128(&m.0, &m.1, out, inp, x, &mut y);
                y
            };
            let mut g = mul(gate, channels, hidden, &x);
            let u = mul(up, channels, hidden, &x);
            g.iter_mut().zip(&u).for_each(|(a, &b)| *a = *a / (1.0 + (-*a).exp()) * b);
            let y = mul(down, hidden, channels, &g);
            (g, y)
        };
        let (p, want) = ffn(&gate, &up, &down);
        let stats = LayerStats::new(x.clone(), p, hidden);
        // the highest average: the anchor group at 8 bits and every other channel at 4
        let plan = ChannelPlan { avg_bits: 8.0, random: false, refit: false, compensate: false, codebook_dim: None };
        let out = apply(&plan, 0, hidden, gate.clone(), up.clone(), down.clone(), &stats).unwrap();
        assert_eq!(out.channel_bits.len(), channels);
        let (_, got) = ffn(&out.gate, &out.up, &out.down);
        let norm: f32 = want.iter().map(|v| v * v).sum();
        let diff: f32 = want.iter().zip(&got).map(|(a, b)| (a - b) * (a - b)).sum();
        assert!(diff < 0.002 * norm, "relative error {}", (diff / norm).sqrt());
    }

    #[test]
    fn budgets_above_four_bits_trade_four_bit_groups_for_eight_bit_ones() {
        for avg in [4.15, 4.3] {
            let (eight, four, two) = tier_counts(avg, 17408);
            assert_eq!((eight + four, two), (17408, 0), "{avg}");
            assert_eq!(eight % 128, 0);
            let got = (8 * eight + 4 * four) as f64 / 17408.0;
            assert!(got <= avg && got > avg - 4.0 / 136.0, "{got} for {avg}");
        }
    }

    #[test]
    fn tier_counts_are_whole_groups_and_meet_the_average() {
        for avg in [3.0, 2.5] {
            let (eight, four, two) = tier_counts(avg, 17408);
            assert_eq!(eight + four + two, 17408);
            assert!(eight == 128 && four % 128 == 0 && two % 128 == 0, "{eight} {four} {two}");
            let bits = (8 * eight + 4 * four + 2 * two) as f64 / 17408.0;
            assert!((bits - avg).abs() < 0.02, "{bits} vs {avg}");
        }
    }
}
