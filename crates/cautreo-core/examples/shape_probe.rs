//! Step 2.5 probe: single-row GEMV rate per matrix shape outside the model, and the cost of
//! waking the rayon pool. Synthetic weights; only the sizes match the decode path.
//!
//! `cargo run --release --example shape_probe -- <out.json>`

use anyhow::{Context, Result};
use cautreo_core::dense_int8::{gemv_i8_group128, GROUP};
use rayon::prelude::*;
use std::hint::black_box;
use std::time::{Duration, Instant};

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Busy wait, as a serial section between two products would.
fn spin(d: Duration) {
    let start = Instant::now();
    while start.elapsed() < d {
        std::hint::spin_loop();
    }
}

fn main() -> Result<()> {
    let out_path = std::env::args().nth(1).context("usage: shape_probe <out.json>")?;
    let mut shapes = Vec::new();
    for (name, rows, inp) in [
        ("gdn.in_proj_qkv", 10240usize, 5120usize),
        ("gdn.in_proj_z", 6144, 5120),
        ("gdn.out_proj", 5120, 6144),
        ("attn.q_proj", 12288, 5120),
        ("mlp.gate resident", 2560, 5120),
        ("attn.k_proj", 1024, 5120),
        ("gdn.in_proj_a", 48, 5120),
    ] {
        // enough distinct copies that no call finds its weights in cache
        let copies = (600 << 20) / (rows * inp) + 1;
        let copies = copies.min(64);
        let mats: Vec<(Vec<i8>, Vec<f32>)> = (0..copies)
            .map(|c| {
                let q = (0..rows * inp).map(|i| ((i * 31 + c) % 255) as i32 as u8 as i8).collect();
                (q, vec![0.001f32; rows * (inp / GROUP)])
            })
            .collect();
        let x: Vec<f32> = (0..inp).map(|i| (i % 97) as f32 / 97.0 - 0.5).collect();
        let mut y = vec![0f32; rows];
        let mut at = 0usize;
        let mut run = |gap_us: u64| {
            median(
                (0..200)
                    .map(|_| {
                        let (q, s) = &mats[at % mats.len()];
                        at += 1;
                        spin(Duration::from_micros(gap_us));
                        let start = Instant::now();
                        gemv_i8_group128(q, s, rows, inp, &x, &mut y);
                        black_box(&y);
                        start.elapsed().as_secs_f64() * 1e6
                    })
                    .collect(),
            )
        };
        let bytes = (rows * inp) as f64;
        let (back, gap) = (run(0), run(2000));
        eprintln!("{name:20} {rows:6}x{inp}: back-to-back {back:8.1} us {:5.1} GB/s, after 2 ms serial work {gap:8.1} us {:5.1} GB/s ({copies} copies)", bytes / back / 1e3, bytes / gap / 1e3);
        shapes.push(serde_json::json!({"name": name, "rows": rows, "inp": inp, "copies": copies, "back_to_back_us": back, "back_to_back_gbs": bytes / back / 1e3, "after_2ms_gap_us": gap, "after_2ms_gap_gbs": bytes / gap / 1e3}));
    }
    let mut sync = Vec::new();
    for (chunks, gap_us) in [(3usize, 0u64), (160, 0), (640, 0), (3, 2000), (160, 2000), (640, 2000)] {
        let mut v = vec![0f32; chunks * 16];
        let us = median(
            (0..400)
                .map(|_| {
                    spin(Duration::from_micros(gap_us));
                    let start = Instant::now();
                    v.par_chunks_mut(16).for_each(|c| c[0] += 1.0);
                    black_box(&v);
                    start.elapsed().as_secs_f64() * 1e6
                })
                .collect(),
        );
        eprintln!("empty parallel loop, {chunks:4} chunks, gap {gap_us:5} us: {us:6.1} us");
        sync.push(serde_json::json!({"chunks": chunks, "gap_us": gap_us, "median_us": us}));
    }
    std::fs::write(out_path, serde_json::to_string_pretty(&serde_json::json!({"shapes": shapes, "rayon_sync": sync}))?)?;
    Ok(())
}
