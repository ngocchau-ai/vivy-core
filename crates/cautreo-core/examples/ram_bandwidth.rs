//! STREAM-style sequential read bandwidth, and the effective GB/s of the INT8 group-128 kernels
//! on a real matrix (step 2.0 of docs/12).
//!
//! `cargo run --release --example ram_bandwidth -- [--gib 4] [--runs 3] [--model <int8 dir>] [--out r.json]`

use anyhow::{bail, Context, Result};
use cautreo_core::dense_int8::{gemm_i8_group128, load_linear_i8, Int8Index, GROUP};
use rayon::prelude::*;
use std::hint::black_box;
use std::path::PathBuf;
use std::time::Instant;

/// Work unit of the parallel read; small enough that faster cores take more of them.
const CHUNK_WORDS: usize = (4 << 20) / 8;

/// Wrapping sum of `data`, eight independent AVX-512 load streams.
///
/// # Safety
/// The CPU must support AVX-512F.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn sum_avx512(data: &[u64]) -> u64 {
    use std::arch::x86_64::*;
    let mut acc = [_mm512_setzero_si512(); 8];
    let (blocks, rest) = data.as_chunks::<64>();
    let tail = rest.iter().fold(0u64, |a, &b| a.wrapping_add(b));
    for block in blocks {
        for (i, a) in acc.iter_mut().enumerate() {
            // SAFETY: `block` holds 64 words and i * 8 + 8 <= 64.
            *a = _mm512_add_epi64(*a, unsafe { _mm512_loadu_si512(block.as_ptr().add(i * 8).cast()) });
        }
    }
    let total = acc.into_iter().fold(_mm512_setzero_si512(), |a, b| _mm512_add_epi64(a, b));
    let mut lanes = [0u64; 8];
    // SAFETY: `lanes` is 64 bytes.
    unsafe { _mm512_storeu_si512(lanes.as_mut_ptr().cast(), total) };
    lanes.into_iter().fold(tail, u64::wrapping_add)
}

fn sum(data: &[u64]) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: feature detected above.
        return unsafe { sum_avx512(data) };
    }
    data.iter().fold(0, |a, &b| a.wrapping_add(b))
}

struct Args {
    gib: usize,
    runs: usize,
    model: PathBuf,
    out: Option<PathBuf>,
}

fn parse_args() -> Result<Args> {
    let mut a = Args { gib: 4, runs: 3, model: PathBuf::from(concat!(env!("VIVY_MODEL_DIR"), "/vivy_30b/qwen3_8_27b/int8")), out: None };
    let mut it = std::env::args().skip(1);
    while let Some(flag) = it.next() {
        let v = it.next().with_context(|| format!("{flag} needs a value"))?;
        match flag.as_str() {
            "--gib" => a.gib = v.parse()?,
            "--runs" => a.runs = v.parse()?,
            "--model" => a.model = PathBuf::from(v),
            "--out" => a.out = Some(PathBuf::from(v)),
            other => bail!("unknown option {other}"),
        }
    }
    if a.gib == 0 || a.runs == 0 {
        bail!("--gib and --runs must be positive");
    }
    Ok(a)
}

#[cfg(target_arch = "x86_64")]
fn cpu_brand() -> String {
    let mut bytes = Vec::new();
    for leaf in 0x8000_0002u32..=0x8000_0004 {
        let r = std::arch::x86_64::__cpuid(leaf);
        for reg in [r.eax, r.ebx, r.ecx, r.edx] {
            bytes.extend_from_slice(&reg.to_le_bytes());
        }
    }
    String::from_utf8_lossy(&bytes).trim_matches(char::from(0)).trim().to_string()
}

#[cfg(target_arch = "x86_64")]
fn features() -> serde_json::Value {
    serde_json::json!({
        "avx512f": std::arch::is_x86_feature_detected!("avx512f"),
        "avx512bw": std::arch::is_x86_feature_detected!("avx512bw"),
        "avx512_vnni": std::arch::is_x86_feature_detected!("avx512vnni"),
        "avx512_bf16": std::arch::is_x86_feature_detected!("avx512bf16"),
        "avx_vnni": std::arch::is_x86_feature_detected!("avxvnni"),
    })
}

#[cfg(not(target_arch = "x86_64"))]
fn cpu_brand() -> String {
    String::new()
}

#[cfg(not(target_arch = "x86_64"))]
fn features() -> serde_json::Value {
    serde_json::Value::Null
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn pool(threads: usize) -> Result<rayon::ThreadPool> {
    Ok(rayon::ThreadPoolBuilder::new().num_threads(threads).build()?)
}

fn read_bandwidth(a: &Args, logical: usize) -> Result<Vec<serde_json::Value>> {
    let words = a.gib * (1usize << 30) / 8;
    let mut data = vec![0u64; words];
    // every page is written, so no read hits a shared zero page
    data.par_chunks_mut(CHUNK_WORDS).enumerate().for_each(|(i, c)| c.fill(i as u64 + 1));
    let want = data.par_chunks(CHUNK_WORDS).map(|c| c.iter().fold(0u64, |a, &b| a.wrapping_add(b))).reduce(|| 0, u64::wrapping_add);
    let mut rows = Vec::new();
    for threads in 1..=logical {
        let pool = pool(threads)?;
        let mut gbs = Vec::new();
        for _ in 0..a.runs {
            let start = Instant::now();
            let got = pool.install(|| data.par_chunks(CHUNK_WORDS).map(|c| sum(black_box(c))).reduce(|| 0, u64::wrapping_add));
            let secs = start.elapsed().as_secs_f64();
            if got != want {
                bail!("checksum mismatch");
            }
            gbs.push((words * 8) as f64 / secs / 1e9);
        }
        let best = gbs.iter().copied().fold(f64::MIN, f64::max);
        eprintln!("read {threads:2} threads: best {best:6.1} mean {:6.1} GB/s", mean(&gbs));
        rows.push(serde_json::json!({"threads": threads, "best_gbs": best, "mean_gbs": mean(&gbs), "runs_gbs": gbs}));
    }
    Ok(rows)
}

/// Milliseconds of one `gemm_i8_group128` call with `tl` activation rows: `runs` timings of
/// `reps` calls each.
fn time_gemm(q: &[i8], s: &[f32], out: usize, inp: usize, tl: usize, runs: usize, reps: usize) -> Vec<f64> {
    let xs: Vec<f32> = (0..tl * inp).map(|i| ((i * 7919 % 1009) as f32 - 504.0) / 256.0).collect();
    let mut y = vec![0f32; tl * out];
    gemm_i8_group128(q, s, out, inp, &xs, &mut y);
    (0..runs)
        .map(|_| {
            let start = Instant::now();
            for _ in 0..reps {
                gemm_i8_group128(q, s, out, inp, black_box(&xs), &mut y);
                black_box(&y);
            }
            start.elapsed().as_secs_f64() * 1e3 / reps as f64
        })
        .collect()
}

fn kernel_rates(a: &Args, logical: usize) -> Result<serde_json::Value> {
    let base = "model.language_model.layers.0.mlp.gate_proj";
    let (q, s, out, inp) = load_linear_i8(&Int8Index::open(&a.model)?, base)?;
    let bytes = (q.len() + s.len() * 4) as f64;
    let min = |v: &[f64]| v.iter().copied().fold(f64::MAX, f64::min);
    let mut dram = Vec::new();
    for threads in [1usize, 3, 6, logical] {
        for tl in [1usize, 2, 4, 8, 12, 16, 32] {
            if threads != logical && tl != 1 {
                continue;
            }
            let ms = pool(threads)?.install(|| time_gemm(&q, &s, out, inp, tl, a.runs, 20));
            let best = min(&ms);
            eprintln!("{threads:2} threads {tl:2} rows: best {best:7.3} mean {:7.3} ms, weights {:5.1} GB/s", mean(&ms), bytes / best / 1e6);
            dram.push(serde_json::json!({"threads": threads, "rows": tl, "best_ms": best, "mean_ms": mean(&ms), "runs_ms": ms, "weight_gbs_best": bytes / best / 1e6}));
        }
    }
    // the same kernel on 64 rows that stay in one core's cache: its compute ceiling
    let (small, ng) = (64usize, inp / GROUP);
    let ms = pool(1)?.install(|| time_gemm(&q[..small * inp], &s[..small * ng], small, inp, 1, a.runs, 2000));
    let small_bytes = (small * inp + small * ng * 4) as f64;
    let rate = small_bytes / min(&ms) / 1e6;
    eprintln!("in-cache {small} rows, 1 thread: weights {rate:5.1} GB/s");
    Ok(serde_json::json!({
        "matrix": base, "out": out, "inp": inp, "weight_bytes": bytes,
        "dram": dram,
        "in_cache_1_thread": {"rows_of_matrix": small, "bytes": small_bytes, "best_ms": min(&ms), "mean_ms": mean(&ms), "weight_gbs_best": rate},
    }))
}

fn main() -> Result<()> {
    let a = parse_args()?;
    let logical = std::thread::available_parallelism()?.get();
    let kernel = kernel_rates(&a, logical)?;
    let read = read_bandwidth(&a, logical)?;
    let report = serde_json::json!({"cpu": cpu_brand(), "logical_cpus": logical, "features": features(), "array_gib": a.gib, "read": read, "gemv_i8_group128": kernel});
    let text = serde_json::to_string_pretty(&report)?;
    match &a.out {
        Some(p) => std::fs::write(p, text).with_context(|| format!("write {}", p.display()))?,
        None => println!("{text}"),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wide_sum_covers_every_word_including_the_tail() {
        // 3 full 64-word blocks and a 13-word tail
        let data: Vec<u64> = (0..205u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect();
        let want = data.iter().fold(0u64, |a, &b| a.wrapping_add(b));
        assert_eq!(sum(&data), want);
        assert_eq!(sum(&data[..5]), data[..5].iter().fold(0u64, |a, &b| a.wrapping_add(b)));
    }
}
