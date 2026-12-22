//! Step 2.2 probe: two candidate INT8 group-128 kernels against the production one, on a real
//! matrix, before any production code changes.
//!
//! (b) weights widened to BF16 + `vdpbf16ps`; activations rounded to BF16.
//! (a) activations quantized to INT8 per group of 128 + `vpdpbusd`.
//!
//! `cargo run --release --example kernel_probe -- [--out r.json]`

use anyhow::{bail, Context, Result};
use cautreo_core::dense_int8::{gemm_i8_group128, load_linear_i8, Int8Index, GROUP};
use rayon::prelude::*;
use std::hint::black_box;
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kernel {
    Bf16,
    Vnni,
}

/// Rows of activations served by one pass over the weights.
const BLOCK: usize = 4;

/// (b): `N` BF16 activation vectors against one INT8 row.
///
/// # Safety
/// AVX-512F/BW and AVX-512 BF16; `row.len()` and `xs[t].len()` equal `scales.len() * GROUP`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512bf16")]
unsafe fn row_bf16<const N: usize>(row: &[i8], scales: &[f32], xs: &[&[u16]; N]) -> [f32; N] {
    use std::arch::x86_64::*;
    let mut total = [_mm512_setzero_ps(); N];
    for (g, &sc) in scales.iter().enumerate() {
        let mut acc = [[_mm512_setzero_ps(); 4]; N];
        let base = g * GROUP;
        for k in 0..4 {
            let at = base + 32 * k;
            // SAFETY: at + 32 <= scales.len() * GROUP == row.len() == xs[t].len()
            unsafe {
                let lo = _mm_loadu_si128(row.as_ptr().add(at).cast());
                let hi = _mm_loadu_si128(row.as_ptr().add(at + 16).cast());
                // every INT8 value is exact in BF16
                let w = _mm512_cvtne2ps_pbh(
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)),
                    _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)),
                );
                for (a, x) in acc.iter_mut().zip(xs) {
                    let xv = _mm512_loadu_si512(x.as_ptr().add(at).cast());
                    a[k] = _mm512_dpbf16_ps(a[k], w, std::mem::transmute::<__m512i, __m512bh>(xv));
                }
            }
        }
        let scale = _mm512_set1_ps(sc);
        for (t, a) in total.iter_mut().zip(acc) {
            let part = _mm512_add_ps(_mm512_add_ps(a[0], a[1]), _mm512_add_ps(a[2], a[3]));
            *t = _mm512_fmadd_ps(part, scale, *t);
        }
    }
    total.map(|t| _mm512_reduce_add_ps(t))
}

/// Activations quantized for (a): INT8 values, per-group scale, and `128 * sum` of every four
/// values, which undoes the unsigned offset of the weights.
struct QuantX {
    q: Vec<i8>,
    scale: Vec<f32>,
    offset: Vec<i32>,
}

impl QuantX {
    fn new(x: &[f32]) -> Self {
        let mut q = vec![0i8; x.len()];
        let mut scale = Vec::with_capacity(x.len() / GROUP);
        for (dst, src) in q.chunks_mut(GROUP).zip(x.chunks(GROUP)) {
            let max = src.iter().fold(0f32, |m, v| m.max(v.abs()));
            let sc = max / 127.0;
            if sc > 0.0 {
                for (d, v) in dst.iter_mut().zip(src) {
                    *d = (v / sc).round_ties_even().clamp(-127.0, 127.0) as i8;
                }
            }
            scale.push(sc);
        }
        let offset = q.as_chunks::<4>().0.iter().map(|c| 128 * c.iter().map(|&v| i32::from(v)).sum::<i32>()).collect();
        Self { q, scale, offset }
    }
}

/// (a): `N` quantized activation vectors against one INT8 row.
///
/// # Safety
/// AVX-512F/BW and AVX-512 VNNI; `row.len()` and `xs[t].q.len()` equal `scales.len() * GROUP`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn row_vnni<const N: usize>(row: &[i8], scales: &[f32], xs: &[&QuantX; N]) -> [f32; N] {
    use std::arch::x86_64::*;
    let flip = _mm512_set1_epi8(i8::MIN);
    let mut total = [_mm512_setzero_ps(); N];
    for (g, &sc) in scales.iter().enumerate() {
        let base = g * GROUP;
        // SAFETY: base + 128 <= row.len() == q.len(), and `offset` holds one value per 4 inputs.
        unsafe {
            // weights + 128, the unsigned operand of vpdpbusd
            let w0 = _mm512_xor_si512(_mm512_loadu_si512(row.as_ptr().add(base).cast()), flip);
            let w1 = _mm512_xor_si512(_mm512_loadu_si512(row.as_ptr().add(base + 64).cast()), flip);
            for (t, x) in total.iter_mut().zip(xs) {
                let x0 = _mm512_loadu_si512(x.q.as_ptr().add(base).cast());
                let x1 = _mm512_loadu_si512(x.q.as_ptr().add(base + 64).cast());
                let d0 = _mm512_sub_epi32(
                    _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0, x0),
                    _mm512_loadu_si512(x.offset.as_ptr().add(base / 4).cast()),
                );
                let d1 = _mm512_sub_epi32(
                    _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1, x1),
                    _mm512_loadu_si512(x.offset.as_ptr().add(base / 4 + 16).cast()),
                );
                let part = _mm512_cvtepi32_ps(_mm512_add_epi32(d0, d1));
                *t = _mm512_fmadd_ps(part, _mm512_set1_ps(sc * x.scale[g]), *t);
            }
        }
    }
    total.map(|t| _mm512_reduce_add_ps(t))
}

/// Rows in parallel, `N` activations per pass; writes `[out, N]` into `by_row`.
fn pass<const N: usize>(by_row: &mut [f32], row: impl Fn(usize) -> [f32; N] + Sync) {
    by_row.par_chunks_mut(16 * N).enumerate().for_each(|(chunk, ys)| {
        for (i, dst) in ys.as_chunks_mut::<N>().0.iter_mut().enumerate() {
            *dst = row(chunk * 16 + i);
        }
    });
}

/// One pass of exactly `N` activation rows starting at `first`.
fn block<const N: usize>(q: &[i8], s: &[f32], inp: usize, first: usize, bf16: &[u16], quant: &[QuantX], by_row: &mut [f32]) {
    let ng = inp / GROUP;
    let row = |r: usize| &q[r * inp..(r + 1) * inp];
    let scale = |r: usize| &s[r * ng..(r + 1) * ng];
    if quant.is_empty() {
        let x: [&[u16]; N] = std::array::from_fn(|t| &bf16[(first + t) * inp..(first + t + 1) * inp]);
        // SAFETY: `candidate` asserted the features; every slice has `inp` values.
        pass::<N>(by_row, |r| unsafe { row_bf16(row(r), scale(r), &x) });
    } else {
        let x: [&QuantX; N] = std::array::from_fn(|t| &quant[first + t]);
        // SAFETY: `candidate` asserted the features; every slice has `inp` values.
        pass::<N>(by_row, |r| unsafe { row_vnni(row(r), scale(r), &x) });
    }
}

/// `[tl, inp]` activations through the candidate kernel into `y` `[tl, out]`, in passes of up to
/// `BLOCK` rows. Activation conversion is part of the call.
fn candidate(kernel: Kernel, q: &[i8], s: &[f32], out: usize, inp: usize, xs: &[f32], y: &mut [f32]) {
    assert!(std::arch::is_x86_feature_detected!("avx512bf16"));
    assert!(std::arch::is_x86_feature_detected!("avx512vnni"));
    assert!(std::arch::is_x86_feature_detected!("avx512bw"));
    let tl = xs.len() / inp;
    assert!(inp.is_multiple_of(GROUP) && q.len() == out * inp && s.len() == out * (inp / GROUP));
    assert!(xs.len() == tl * inp && y.len() == tl * out);
    // round-to-nearest-even BF16, as vcvtneps2bf16
    let bf16: Vec<u16> = match kernel {
        Kernel::Bf16 => xs
            .iter()
            .map(|v| {
                let b = v.to_bits();
                ((b + 0x7fff + ((b >> 16) & 1)) >> 16) as u16
            })
            .collect(),
        Kernel::Vnni => Vec::new(),
    };
    let quant: Vec<QuantX> = match kernel {
        Kernel::Vnni => xs.chunks_exact(inp).map(QuantX::new).collect(),
        Kernel::Bf16 => Vec::new(),
    };
    let mut done = 0;
    while done < tl {
        let n = (tl - done).min(BLOCK);
        let mut by_row = vec![0f32; out * n];
        match n {
            1 => block::<1>(q, s, inp, done, &bf16, &quant, &mut by_row),
            2 => block::<2>(q, s, inp, done, &bf16, &quant, &mut by_row),
            3 => block::<3>(q, s, inp, done, &bf16, &quant, &mut by_row),
            _ => block::<BLOCK>(q, s, inp, done, &bf16, &quant, &mut by_row),
        }
        for t in 0..n {
            for r in 0..out {
                y[(done + t) * out + r] = by_row[r * n + t];
            }
        }
        done += n;
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let out_path = match args.as_slice() {
        [] => None,
        [flag, path] if flag == "--out" => Some(path.clone()),
        _ => bail!("usage: kernel_probe [--out r.json]"),
    };
    let root = std::path::Path::new(concat!(env!("VIVY_MODEL_DIR"), "/vivy_30b/qwen3_8_27b/int8"));
    let base = "model.language_model.layers.0.mlp.gate_proj";
    let (q, s, out, inp) = load_linear_i8(&Int8Index::open(root)?, base)?;
    let bytes = (q.len() + s.len() * 4) as f64;
    // real layer-0 FFN inputs dumped for the B2-3 reference check
    let raw = std::fs::read(concat!(env!("VIVY_MODEL_DIR"), "/vivy_30b/qwen3_8_27b/meta/ffn_ref_layer00_x.f32")).context("reference activations")?;
    let real: Vec<f32> = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
    let real_rows = real.len() / inp;

    let run = |kernel: Option<Kernel>, xs: &[f32], y: &mut [f32]| match kernel {
        None => gemm_i8_group128(&q, &s, out, inp, xs, y),
        Some(k) => candidate(k, &q, &s, out, inp, xs, y),
    };
    let kernels = [(None, "production_f32_fma"), (Some(Kernel::Bf16), "bf16_vdpbf16ps"), (Some(Kernel::Vnni), "int8_vpdpbusd")];

    let mut reference = vec![0f32; real_rows * out];
    run(None, &real[..real_rows * inp], &mut reference);
    let mut accuracy = Vec::new();
    for (kernel, name) in &kernels[1..] {
        let mut got = vec![0f32; real_rows * out];
        run(*kernel, &real[..real_rows * inp], &mut got);
        let (mut dot, mut na, mut nb, mut diff) = (0f64, 0f64, 0f64, 0f64);
        for (a, b) in got.iter().zip(&reference) {
            let (a, b) = (f64::from(*a), f64::from(*b));
            dot += a * b;
            na += a * a;
            nb += b * b;
            diff += (a - b) * (a - b);
        }
        let (cos, rel) = (dot / (na.sqrt() * nb.sqrt()), (diff / nb).sqrt());
        eprintln!("{name}: vs production on {real_rows} real rows: cos {cos:.7} rel_err {rel:.6}");
        accuracy.push(serde_json::json!({"kernel": name, "rows": real_rows, "cos": cos, "rel_err": rel}));
    }

    let mut speed = Vec::new();
    for tl in [1usize, 2, 4, 8, 16] {
        let xs: Vec<f32> = (0..tl * inp).map(|i| real[i % real.len()]).collect();
        let mut y = vec![0f32; tl * out];
        let mut ms = vec![Vec::new(); kernels.len()];
        // kernels alternate within each round, so drift hits all of them alike
        for _ in 0..5 {
            for (slot, (kernel, _)) in ms.iter_mut().zip(&kernels) {
                run(*kernel, &xs, &mut y);
                for _ in 0..5 {
                    let start = Instant::now();
                    for _ in 0..10 {
                        run(*kernel, black_box(&xs), &mut y);
                        black_box(&y);
                    }
                    slot.push(start.elapsed().as_secs_f64() * 100.0);
                }
            }
        }
        for (v, (_, name)) in ms.iter_mut().zip(&kernels) {
            v.sort_by(f64::total_cmp);
            let (best, median) = (v[0], v[v.len() / 2]);
            eprintln!("{tl:2} rows {name:20}: best {best:7.3} median {median:7.3} ms, weights {:5.1} GB/s", bytes / median / 1e6);
            speed.push(serde_json::json!({"rows": tl, "kernel": name, "best_ms": best, "median_ms": median, "weight_gbs_median": bytes / median / 1e6}));
        }
    }
    let report = serde_json::json!({"matrix": base, "weight_bytes": bytes, "threads": rayon::current_num_threads(), "accuracy": accuracy, "speed": speed});
    match out_path {
        Some(p) => std::fs::write(&p, serde_json::to_string_pretty(&report)?)?,
        None => println!("{}", serde_json::to_string_pretty(&report)?),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use cautreo_core::dense_int8::gemv_i8_group128_scalar;

    fn case(out: usize, inp: usize, tl: usize) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
        let mut seed: u32 = 7;
        let mut next = move || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 8) & 0x00ff_ffff
        };
        let q = (0..out * inp).map(|_| (next() % 255) as i32 - 127).map(|v| v as i8).collect();
        let s = (0..out * (inp / GROUP)).map(|_| (next() % 1000 + 1) as f32 / 1.0e5).collect();
        let xs = (0..tl * inp).map(|_| (next() % 2_000_003) as f32 / 333_333.0 - 3.0).collect();
        (q, s, xs)
    }

    /// Largest error of any output, relative to the RMS of the reference output vector.
    fn worst_error(kernel: Kernel, q: &[i8], s: &[f32], out: usize, inp: usize, xs: &[f32]) -> f64 {
        let tl = xs.len() / inp;
        let mut got = vec![0f32; tl * out];
        candidate(kernel, q, s, out, inp, xs, &mut got);
        let mut worst = 0f64;
        for (x, row) in xs.chunks_exact(inp).zip(got.chunks_exact(out)) {
            let mut want = vec![0f32; out];
            gemv_i8_group128_scalar(q, s, out, inp, x, &mut want);
            let rms = (want.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / out as f64).sqrt();
            for (a, b) in row.iter().zip(&want) {
                worst = worst.max(f64::from(a - b).abs() / rms);
            }
        }
        worst
    }

    #[test]
    fn candidates_stay_close_to_the_scalar_reference_for_one_to_five_rows() {
        for tl in 1..=5 {
            let (q, s, xs) = case(37, 3 * GROUP, tl);
            for kernel in [Kernel::Bf16, Kernel::Vnni] {
                let e = worst_error(kernel, &q, &s, 37, 3 * GROUP, &xs);
                assert!(e < 0.05, "{kernel:?} tl {tl}: error {e}");
            }
        }
    }

    #[test]
    fn candidates_are_exact_when_activations_need_no_rounding() {
        // every weight value, activations that are small integers in each group with maximum 127:
        // exact in BF16 and exact under the per-group INT8 quantization
        let (out, inp) = (2usize, 2 * GROUP);
        let q: Vec<i8> = (0..out * inp).map(|i| ((i % 255) as i32 - 127) as i8).collect();
        let s = vec![1.0f32; out * 2];
        let xs: Vec<f32> = (0..inp).map(|i| if i % GROUP == 0 { 127.0 } else { (i % 255) as f32 - 127.0 }).collect();
        let mut want = vec![0f32; out];
        gemv_i8_group128_scalar(&q, &s, out, inp, &xs, &mut want);
        for kernel in [Kernel::Bf16, Kernel::Vnni] {
            let mut got = vec![0f32; out];
            candidate(kernel, &q, &s, out, inp, &xs, &mut got);
            assert_eq!(got, want, "{kernel:?}");
        }
    }
}
