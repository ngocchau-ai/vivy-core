//! Step 2.3 probe: multi-row variants at 4..32 activation rows on a real matrix, before the
//! production kernel changes. Every f32 variant is checked bit-for-bit against single-row GEMV.
//!
//! `cargo run --release --example kernel16_probe -- [--out r.json]`

use anyhow::{bail, Context, Result};
use cautreo_core::dense_int8::{gemm_i8_group128, gemv_i8_group128, load_linear_i8, Int8Index, GROUP};
use rayon::prelude::*;
use std::arch::x86_64::*;
use std::hint::black_box;
use std::time::Instant;

/// f32: `R` weight rows widened once per group, activations taken `T` at a time.
#[target_feature(enable = "avx512f")]
#[expect(clippy::needless_range_loop, reason = "the group index g and the slot index address several rows (s[r][g], f[r][..]) inside the unrolled SIMD loop; an iterator form would not be clearer")]
unsafe fn f32_tile<const R: usize, const T: usize, const N: usize>(w: [&[i8]; R], s: [&[f32]; R], xs: &[&[f32]; N]) -> [[f32; N]; R] {
    let mut total = [[_mm512_setzero_ps(); N]; R];
    for g in 0..s[0].len() {
        let base = g * GROUP;
        let mut f = [[_mm512_setzero_ps(); 8]; R];
        for r in 0..R {
            for h in 0..8 {
                // SAFETY: base + 16 * h + 16 <= row length
                let b = unsafe { _mm_loadu_si128(w[r].as_ptr().add(base + 16 * h).cast()) };
                f[r][h] = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(b));
            }
        }
        for t0 in (0..N).step_by(T) {
            let mut part = [[_mm512_setzero_ps(); T]; R];
            let mut other = [[_mm512_setzero_ps(); T]; R];
            for k in 0..4 {
                for t in 0..T {
                    // SAFETY: activation length equals row length
                    let (a, b) = unsafe {
                        let p = xs[t0 + t].as_ptr().add(base + 32 * k);
                        (_mm512_loadu_ps(p), _mm512_loadu_ps(p.add(16)))
                    };
                    for r in 0..R {
                        part[r][t] = _mm512_fmadd_ps(f[r][2 * k], a, part[r][t]);
                        other[r][t] = _mm512_fmadd_ps(f[r][2 * k + 1], b, other[r][t]);
                    }
                }
            }
            for r in 0..R {
                let sc = _mm512_set1_ps(s[r][g]);
                for t in 0..T {
                    total[r][t0 + t] = _mm512_fmadd_ps(_mm512_add_ps(part[r][t], other[r][t]), sc, total[r][t0 + t]);
                }
            }
        }
    }
    total.map(|row| row.map(|v| _mm512_reduce_add_ps(v)))
}

/// (b): BF16 activations, weights widened to BF16, four activations at a time.
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn bf16_tile<const N: usize>(w: &[i8], s: &[f32], xs: &[&[u16]; N]) -> [f32; N] {
    let mut total = [_mm512_setzero_ps(); N];
    for (g, &sc) in s.iter().enumerate() {
        let base = g * GROUP;
        let mut f = [None; 4];
        for (k, slot) in f.iter_mut().enumerate() {
            // SAFETY: base + 32 * k + 32 <= row length
            let (lo, hi) = unsafe {
                let p = w.as_ptr().add(base + 32 * k);
                (_mm_loadu_si128(p.cast()), _mm_loadu_si128(p.add(16).cast()))
            };
            *slot = Some(_mm512_cvtne2ps_pbh(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo))));
        }
        let sc = _mm512_set1_ps(sc);
        for t0 in (0..N).step_by(4) {
            let mut acc = [[_mm512_setzero_ps(); 4]; 4];
            for (k, wk) in f.iter().enumerate() {
                let Some(wk) = *wk else { unreachable!() };
                for t in 0..4 {
                    // SAFETY: activation length equals row length
                    let x = unsafe { _mm512_loadu_si512(xs[t0 + t].as_ptr().add(base + 32 * k).cast()) };
                    // SAFETY: both are 512-bit vectors of u16 lanes
                    acc[t][k] = _mm512_dpbf16_ps(acc[t][k], wk, unsafe { std::mem::transmute::<__m512i, __m512bh>(x) });
                }
            }
            for t in 0..4 {
                let part = _mm512_add_ps(_mm512_add_ps(acc[t][0], acc[t][1]), _mm512_add_ps(acc[t][2], acc[t][3]));
                total[t0 + t] = _mm512_fmadd_ps(part, sc, total[t0 + t]);
            }
        }
    }
    total.map(|v| _mm512_reduce_add_ps(v))
}

/// (a): activations in INT8 per group; `start` holds `-128 * sum` of the four inputs of a lane,
/// both halves of the group already added.
struct QuantX {
    q: Vec<i8>,
    scale: Vec<f32>,
    start: Vec<i32>,
}

impl QuantX {
    fn new(x: &[f32]) -> Self {
        let mut q = vec![0i8; x.len()];
        let mut scale = Vec::with_capacity(x.len() / GROUP);
        let mut start = Vec::with_capacity(x.len() / 8);
        for (dst, src) in q.chunks_mut(GROUP).zip(x.chunks(GROUP)) {
            let sc = src.iter().fold(0f32, |m, v| m.max(v.abs())) / 127.0;
            if sc > 0.0 {
                for (d, v) in dst.iter_mut().zip(src) {
                    *d = (v / sc).round_ties_even().clamp(-127.0, 127.0) as i8;
                }
            }
            scale.push(sc);
            let four = |at: usize| dst[at..at + 4].iter().map(|&v| i32::from(v)).sum::<i32>();
            start.extend((0..16).map(|lane| -128 * (four(4 * lane) + four(64 + 4 * lane))));
        }
        Self { q, scale, start }
    }
}

#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn vnni_tile<const N: usize>(w: &[i8], s: &[f32], xs: &[&QuantX; N]) -> [f32; N] {
    let flip = _mm512_set1_epi8(i8::MIN);
    let mut total = [_mm512_setzero_ps(); N];
    for (g, &sc) in s.iter().enumerate() {
        let base = g * GROUP;
        // SAFETY: base + 128 <= row length == activation length; `start` has 16 values per group
        unsafe {
            let w0 = _mm512_xor_si512(_mm512_loadu_si512(w.as_ptr().add(base).cast()), flip);
            let w1 = _mm512_xor_si512(_mm512_loadu_si512(w.as_ptr().add(base + 64).cast()), flip);
            for (t, x) in total.iter_mut().zip(xs) {
                let mut a = _mm512_loadu_si512(x.start.as_ptr().add(g * 16).cast());
                a = _mm512_dpbusd_epi32(a, w0, _mm512_loadu_si512(x.q.as_ptr().add(base).cast()));
                a = _mm512_dpbusd_epi32(a, w1, _mm512_loadu_si512(x.q.as_ptr().add(base + 64).cast()));
                *t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a), _mm512_set1_ps(sc * x.scale[g]), *t);
            }
        }
    }
    total.map(|v| _mm512_reduce_add_ps(v))
}

/// (b) with four weight rows sharing every activation load.
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
#[expect(clippy::needless_range_loop, reason = "the group index g and the slot index address several rows (s[r][g], f[r][..]) inside the unrolled SIMD loop; an iterator form would not be clearer")]
unsafe fn bf16_quad<const N: usize>(w: [&[i8]; 4], s: [&[f32]; 4], xs: &[&[u16]; N]) -> [[f32; N]; 4] {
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
                *slot = _mm512_cvtne2ps_pbh(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)));
            }
        }
        for t0 in (0..N).step_by(4) {
            let mut acc = [[_mm512_setzero_ps(); 4]; 4];
            for k in 0..4 {
                for t in 0..4 {
                    // SAFETY: activation length equals row length; same-size vector types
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

/// (a) with four weight rows sharing every activation load.
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn vnni_quad<const N: usize>(w: [&[i8]; 4], s: [&[f32]; 4], xs: &[&QuantX; N]) -> [[f32; N]; 4] {
    let flip = _mm512_set1_epi8(i8::MIN);
    let mut total = [[_mm512_setzero_ps(); N]; 4];
    for g in 0..s[0].len() {
        let base = g * GROUP;
        // SAFETY: base + 128 <= row length == activation length; `start` has 16 values per group
        unsafe {
            let mut f = [[_mm512_setzero_si512(); 2]; 4];
            for (row, dst) in w.iter().zip(f.iter_mut()) {
                dst[0] = _mm512_xor_si512(_mm512_loadu_si512(row.as_ptr().add(base).cast()), flip);
                dst[1] = _mm512_xor_si512(_mm512_loadu_si512(row.as_ptr().add(base + 64).cast()), flip);
            }
            for t0 in (0..N).step_by(4) {
                for t in t0..t0 + 4 {
                    let x = xs[t];
                    let start = _mm512_loadu_si512(x.start.as_ptr().add(g * 16).cast());
                    let x0 = _mm512_loadu_si512(x.q.as_ptr().add(base).cast());
                    let x1 = _mm512_loadu_si512(x.q.as_ptr().add(base + 64).cast());
                    for r in 0..4 {
                        let a = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(start, f[r][0], x0), f[r][1], x1);
                        total[r][t] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(a), _mm512_set1_ps(s[r][g] * x.scale[g]), total[r][t]);
                    }
                }
            }
        }
    }
    total.map(|row| row.map(|v| _mm512_reduce_add_ps(v)))
}

/// Four rows per call; `out` is a multiple of 4.
fn quads<const N: usize>(m: &Matrix, by_row: &mut [f32], f: impl Fn([&[i8]; 4], [&[f32]; 4]) -> [[f32; N]; 4] + Sync) {
    by_row.par_chunks_mut(16 * N).enumerate().for_each(|(c, ys)| {
        for (i, dst) in ys.chunks_mut(4 * N).enumerate() {
            let r = c * 16 + 4 * i;
            let res = f(std::array::from_fn(|j| m.row(r + j)), std::array::from_fn(|j| m.scale(r + j)));
            for (d, v) in dst.chunks_mut(N).zip(res) {
                d.copy_from_slice(&v);
            }
        }
    });
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum V {
    Production,
    Blocks8,
    Tile4,
    PairTile2,
    Bf16,
    Vnni,
    Bf16Quad,
    VnniQuad,
}

fn to_bf16(xs: &[f32]) -> Vec<u16> {
    xs.iter()
        .map(|v| {
            let b = v.to_bits();
            ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
        })
        .collect()
}

struct Matrix {
    q: Vec<i8>,
    s: Vec<f32>,
    out: usize,
    inp: usize,
}

impl Matrix {
    fn row(&self, r: usize) -> &[i8] {
        &self.q[r * self.inp..(r + 1) * self.inp]
    }
    fn scale(&self, r: usize) -> &[f32] {
        let ng = self.inp / GROUP;
        &self.s[r * ng..(r + 1) * ng]
    }
}

/// `[N, inp]` activations to `[N, out]`; `N` is a multiple of 4.
fn block<const N: usize>(v: V, m: &Matrix, xs: &[f32], y: &mut [f32]) {
    let x: [&[f32]; N] = std::array::from_fn(|t| &xs[t * m.inp..(t + 1) * m.inp]);
    let mut by_row = vec![0f32; m.out * N];
    match v {
        V::Tile4 => by_row.par_chunks_mut(16 * N).enumerate().for_each(|(c, ys)| {
            for (i, dst) in ys.chunks_mut(N).enumerate() {
                let r = c * 16 + i;
                // SAFETY: AVX-512 checked in main; lengths are `inp`.
                dst.copy_from_slice(&unsafe { f32_tile::<1, 4, N>([m.row(r)], [m.scale(r)], &x) }[0]);
            }
        }),
        V::PairTile2 => by_row.par_chunks_mut(16 * N).enumerate().for_each(|(c, ys)| {
            for (i, dst) in ys.chunks_mut(2 * N).enumerate() {
                let r = c * 16 + 2 * i;
                // SAFETY: as above; `out` is even.
                let res = unsafe { f32_tile::<2, 2, N>([m.row(r), m.row(r + 1)], [m.scale(r), m.scale(r + 1)], &x) };
                dst[..N].copy_from_slice(&res[0]);
                dst[N..].copy_from_slice(&res[1]);
            }
        }),
        V::Bf16 => {
            let b = to_bf16(xs);
            let x: [&[u16]; N] = std::array::from_fn(|t| &b[t * m.inp..(t + 1) * m.inp]);
            by_row.par_chunks_mut(16 * N).enumerate().for_each(|(c, ys)| {
                for (i, dst) in ys.chunks_mut(N).enumerate() {
                    let r = c * 16 + i;
                    // SAFETY: features checked in main; lengths are `inp`.
                    dst.copy_from_slice(&unsafe { bf16_tile::<N>(m.row(r), m.scale(r), &x) });
                }
            });
        }
        V::Vnni => {
            let quant: Vec<QuantX> = xs.chunks_exact(m.inp).map(QuantX::new).collect();
            let x: [&QuantX; N] = std::array::from_fn(|t| &quant[t]);
            by_row.par_chunks_mut(16 * N).enumerate().for_each(|(c, ys)| {
                for (i, dst) in ys.chunks_mut(N).enumerate() {
                    let r = c * 16 + i;
                    // SAFETY: features checked in main; lengths are `inp`.
                    dst.copy_from_slice(&unsafe { vnni_tile::<N>(m.row(r), m.scale(r), &x) });
                }
            });
        }
        V::Bf16Quad => {
            let b = to_bf16(xs);
            let x: [&[u16]; N] = std::array::from_fn(|t| &b[t * m.inp..(t + 1) * m.inp]);
            // SAFETY: features checked in main; lengths are `inp`.
            quads::<N>(m, &mut by_row, |w, s| unsafe { bf16_quad::<N>(w, s, &x) });
        }
        V::VnniQuad => {
            let quant: Vec<QuantX> = xs.chunks_exact(m.inp).map(QuantX::new).collect();
            let x: [&QuantX; N] = std::array::from_fn(|t| &quant[t]);
            // SAFETY: features checked in main; lengths are `inp`.
            quads::<N>(m, &mut by_row, |w, s| unsafe { vnni_quad::<N>(w, s, &x) });
        }
        V::Production | V::Blocks8 => unreachable!(),
    }
    for (t, yt) in y.chunks_mut(m.out).enumerate() {
        for (r, v) in yt.iter_mut().enumerate() {
            *v = by_row[r * N + t];
        }
    }
}

fn run(v: V, m: &Matrix, xs: &[f32], y: &mut [f32]) {
    let tl = xs.len() / m.inp;
    match v {
        V::Production => gemm_i8_group128(&m.q, &m.s, m.out, m.inp, xs, y),
        V::Blocks8 => {
            for (x, yb) in xs.chunks(8 * m.inp).zip(y.chunks_mut(8 * m.out)) {
                gemm_i8_group128(&m.q, &m.s, m.out, m.inp, x, yb);
            }
        }
        _ => match tl {
            4 => block::<4>(v, m, xs, y),
            8 => block::<8>(v, m, xs, y),
            12 => block::<12>(v, m, xs, y),
            16 => block::<16>(v, m, xs, y),
            _ => {
                for (x, yb) in xs.chunks(16 * m.inp).zip(y.chunks_mut(16 * m.out)) {
                    block::<16>(v, m, x, yb);
                }
            }
        },
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out_path = match args.as_slice() {
        [] => None,
        [flag, path] if flag == "--out" => Some(path.clone()),
        _ => bail!("usage: kernel16_probe [--out r.json]"),
    };
    assert!(std::arch::is_x86_feature_detected!("avx512bf16") && std::arch::is_x86_feature_detected!("avx512vnni"));
    let root = std::path::Path::new(concat!(env!("VIVY_MODEL_DIR"), "/vivy_30b/qwen3_8_27b/int8"));
    let base = "model.language_model.layers.0.mlp.gate_proj";
    let (q, s, out, inp) = load_linear_i8(&Int8Index::open(root)?, base)?;
    let m = Matrix { q, s, out, inp };
    let raw = std::fs::read(concat!(env!("VIVY_MODEL_DIR"), "/vivy_30b/qwen3_8_27b/meta/ffn_ref_layer00_x.f32")).context("reference activations")?;
    let real: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    let acts = |tl: usize| -> Vec<f32> {
        // distinct rows: the real activations, shifted per row
        (0..tl * inp).map(|i| real[(i + 131 * (i / inp)) % real.len()]).collect()
    };
    let bytes = (m.q.len() + m.s.len() * 4) as f64;
    let variants = [V::Production, V::Blocks8, V::Tile4, V::PairTile2, V::Bf16, V::Vnni, V::Bf16Quad, V::VnniQuad];

    // correctness of every variant at 16 rows
    let xs = acts(16);
    let mut reference = vec![0f32; 16 * out];
    for (x, y) in xs.chunks_exact(inp).zip(reference.chunks_exact_mut(out)) {
        gemv_i8_group128(&m.q, &m.s, out, inp, x, y);
    }
    let mut checks = Vec::new();
    for v in &variants[1..] {
        let mut y = vec![0f32; 16 * out];
        run(*v, &m, &xs, &mut y);
        let exact = y.iter().zip(&reference).all(|(a, b)| a.to_bits() == b.to_bits());
        let diff: f64 = y.iter().zip(&reference).map(|(a, b)| f64::from(a - b).powi(2)).sum();
        let norm: f64 = reference.iter().map(|b| f64::from(*b).powi(2)).sum();
        eprintln!("{v:?}: bit_exact {exact}, rel_err {:.6}", (diff / norm).sqrt());
        checks.push(serde_json::json!({"variant": format!("{v:?}"), "bit_exact": exact, "rel_err": (diff / norm).sqrt()}));
    }

    let mut speed = Vec::new();
    for tl in [1usize, 2, 4, 8, 12, 16, 32] {
        let xs = acts(tl);
        let mut y = vec![0f32; tl * out];
        let set: Vec<V> = if tl < 4 { vec![V::Production] } else { variants.to_vec() };
        let mut ms = vec![Vec::new(); set.len()];
        for _ in 0..5 {
            for (slot, v) in ms.iter_mut().zip(&set) {
                run(*v, &m, &xs, &mut y);
                for _ in 0..5 {
                    let start = Instant::now();
                    for _ in 0..6 {
                        run(*v, &m, black_box(&xs), &mut y);
                        black_box(&y);
                    }
                    slot.push(start.elapsed().as_secs_f64() * 1e3 / 6.0);
                }
            }
        }
        for (t, v) in ms.iter_mut().zip(&set) {
            t.sort_by(f64::total_cmp);
            eprintln!("{tl:2} rows {v:10?}: best {:7.3} median {:7.3} ms ({:6.3} ms/row)", t[0], t[t.len() / 2], t[t.len() / 2] / tl as f64);
            speed.push(serde_json::json!({"rows": tl, "variant": format!("{v:?}"), "best_ms": t[0], "median_ms": t[t.len() / 2]}));
        }
    }
    let report = serde_json::json!({"matrix": base, "weight_bytes": bytes, "checks": checks, "speed": speed});
    match out_path {
        Some(p) => std::fs::write(p, serde_json::to_string_pretty(&report)?)?,
        None => println!("{}", serde_json::to_string_pretty(&report)?),
    }
    Ok(())
}
