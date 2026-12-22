//! Measurement tool: a packed 4-bit GEMV (group-128 scales) against the INT8 GEMV on a real
//! matrix. Values are those of `simulate_group_bits(q, 4)`, stored as 4 bits each.
//!
//!   nibble_probe <out.json>

use anyhow::{bail, Context, Result};
use cautreo_core::dense_int8::{gemv_i8_group128, load_linear_i8, Int8Index, GROUP};
use cautreo_core::qwen38::simulate_group_bits;
use rayon::prelude::*;
use std::hint::black_box;
use std::time::Instant;

/// Weights as `value + 8` in 4 bits (two per byte, even index in the low half) and one scale per
/// group of 128 that already includes the group's integer step.
struct Nibbles {
    data: Vec<u8>,
    scales: Vec<f32>,
    out: usize,
    inp: usize,
}

/// Integer step of a group, as `simulate_group_bits` chooses it from the unquantized values.
fn group_step(original: &[i8]) -> i32 {
    let max = original.iter().map(|&v| i32::from(v).abs()).max().unwrap_or(0);
    ((max + 6) / 7).max(1)
}

/// The 4-bit values of `q` (the output of `simulate_group_bits(.., 4)` on `original`). The top
/// level can stand for slightly more than the INT8 clamp of the simulation.
fn pack(q: &[i8], s: &[f32], out: usize, inp: usize, original: &[i8]) -> Result<Nibbles> {
    let ng = inp / GROUP;
    if q.len() != out * inp || s.len() != out * ng || original.len() != q.len() || !inp.is_multiple_of(GROUP) {
        bail!("unexpected sizes");
    }
    let mut data = vec![0u8; out * inp / 2];
    let mut scales = vec![0f32; out * ng];
    for (g, ((group, source), bytes)) in q.chunks(GROUP).zip(original.chunks(GROUP)).zip(data.chunks_mut(GROUP / 2)).enumerate() {
        let step = group_step(source);
        scales[g] = s[g] * step as f32;
        let value = |i: usize| ((f64::from(group[i]) / f64::from(step)).round() as i32).clamp(-7, 7);
        // 32 weights in 16 bytes: the first 16 in the low halves, the next 16 in the high halves
        for (block, chunk) in bytes.chunks_mut(16).enumerate() {
            for (i, byte) in chunk.iter_mut().enumerate() {
                let low = (value(32 * block + i) + 8) as u8;
                let high = (value(32 * block + 16 + i) + 8) as u8;
                *byte = low | (high << 4);
            }
        }
    }
    Ok(Nibbles { data, scales, out, inp })
}

/// # Safety
/// AVX-512F; `row.len() * 2 == x.len() == scales.len() * GROUP`.
#[target_feature(enable = "avx512f")]
unsafe fn row_dot4(row: &[u8], scales: &[f32], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mask = _mm_set1_epi8(0x0F);
    let eight = _mm512_set1_epi32(8);
    let mut total = _mm512_setzero_ps();
    for (g, &sc) in scales.iter().enumerate() {
        let mut part = _mm512_setzero_ps();
        let mut other = _mm512_setzero_ps();
        for block in 0..4 {
            // SAFETY: g * 64 + block * 16 + 16 <= row.len(); the activations cover twice that
            unsafe {
                let b = _mm_loadu_si128(row.as_ptr().add(g * 64 + block * 16).cast());
                let low = _mm_and_si128(b, mask);
                let high = _mm_and_si128(_mm_srli_epi16(b, 4), mask);
                let w0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(low), eight));
                let w1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(high), eight));
                let at = g * GROUP + block * 32;
                part = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x.as_ptr().add(at)), part);
                other = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x.as_ptr().add(at + 16)), other);
            }
        }
        total = _mm512_fmadd_ps(_mm512_add_ps(part, other), _mm512_set1_ps(sc), total);
    }
    _mm512_reduce_add_ps(total)
}

fn gemv4(m: &Nibbles, x: &[f32], y: &mut [f32]) {
    assert!(x.len() == m.inp && y.len() == m.out && std::arch::is_x86_feature_detected!("avx512f"));
    let (bytes, ng) = (m.inp / 2, m.inp / GROUP);
    y.par_chunks_mut(16).enumerate().for_each(|(chunk, ys)| {
        for (i, v) in ys.iter_mut().enumerate() {
            let r = chunk * 16 + i;
            // SAFETY: AVX-512F asserted; slice lengths follow from the packed layout.
            *v = unsafe { row_dot4(&m.data[r * bytes..(r + 1) * bytes], &m.scales[r * ng..(r + 1) * ng], x) };
        }
    });
}

fn main() -> Result<()> {
    let out_path = std::env::args().nth(1).context("usage: nibble_probe <out.json>")?;
    if !std::arch::is_x86_feature_detected!("avx512f") {
        bail!("AVX-512F required");
    }
    let idx = Int8Index::open(std::path::Path::new(concat!(env!("VIVY_MODEL_DIR"), "/vivy_30b/qwen3_8_27b/int8")))?;
    let (original, s, out, inp) = load_linear_i8(&idx, "model.language_model.layers.0.mlp.gate_proj")?;
    let mut q = original.clone();
    simulate_group_bits(&mut q, 4);
    let m = pack(&q, &s, out, inp, &original)?;
    let x: Vec<f32> = (0..inp).map(|i| ((i * 7919 % 1009) as f32 - 504.0) / 256.0).collect();
    let (mut want, mut got) = (vec![0f32; out], vec![0f32; out]);
    gemv_i8_group128(&q, &s, out, inp, &x, &mut want);
    gemv4(&m, &x, &mut got);
    let diff: f64 = want.iter().zip(&got).map(|(a, b)| f64::from(a - b).powi(2)).sum();
    let norm: f64 = want.iter().map(|a| f64::from(*a).powi(2)).sum();
    let rel = (diff / norm).sqrt();
    let median = |f: &mut dyn FnMut()| {
        f();
        let mut t: Vec<f64> = (0..45)
            .map(|_| {
                let start = Instant::now();
                for _ in 0..4 {
                    f();
                }
                start.elapsed().as_secs_f64() * 250.0
            })
            .collect();
        t.sort_by(f64::total_cmp);
        t[t.len() / 2]
    };
    let int8_ms = median(&mut || gemv_i8_group128(&q, &s, out, inp, black_box(&x), &mut want));
    let int4_ms = median(&mut || gemv4(&m, black_box(&x), &mut got));
    let report = serde_json::json!({
        "matrix": "layers.0.mlp.gate_proj", "rel_err_vs_int8_of_same_values": rel,
        "int8_ms": int8_ms, "int4_ms": int4_ms, "speedup": int8_ms / int4_ms,
        "int4_bytes_read": m.data.len() + 4 * m.scales.len(), "int8_bytes_read": q.len() + 4 * s.len(),
        "int4_gbs": (m.data.len() + 4 * m.scales.len()) as f64 / int4_ms / 1e6,
    });
    println!("{report}");
    std::fs::write(out_path, serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_4bit_gemv_equals_the_int8_gemv_of_the_same_values() {
        let (out, inp) = (37usize, 3 * GROUP);
        let original: Vec<i8> = (0..out * inp).map(|i| ((i * 31 % 255) as i32 - 127) as i8).collect();
        let mut q = original.clone();
        simulate_group_bits(&mut q, 4);
        let s: Vec<f32> = (0..out * 3).map(|i| 0.0003 * (i % 11 + 1) as f32).collect();
        let x: Vec<f32> = (0..inp).map(|i| ((i * 17 % 129) as f32 - 64.0) / 32.0).collect();
        let m = pack(&q, &s, out, inp, &original).unwrap();
        assert_eq!(m.data.len(), out * inp / 2);
        let mut got = vec![0f32; out];
        gemv4(&m, &x, &mut got);
        let mut want = vec![0f32; out];
        for r in 0..out {
            for c in 0..inp {
                let at = r * inp + c;
                let group = &original[r * inp + c / GROUP * GROUP..r * inp + (c / GROUP + 1) * GROUP];
                let step = group_step(group);
                let n = ((f64::from(q[at]) / f64::from(step)).round() as i32).clamp(-7, 7);
                want[r] += (n * step) as f32 * s[r * 3 + c / GROUP] * x[c];
            }
        }
        for r in 0..out {
            assert!((want[r] - got[r]).abs() < 1e-4 * want[r].abs().max(1.0), "row {r}: {} vs {}", want[r], got[r]);
        }
    }
}
