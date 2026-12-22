//! Measurement tool (P5/P6): FFN activity of many sequences, layer by layer.
//!
//!   profile_probe <spec.json> <out_dir>
//!
//! spec: {"seqs":[{"domain":"..","ids":[..]}], "sample_every": 4}
//! Writes `block_sums.f32` [seq, layer, block] = sum over tokens of |silu(gate x)·(up x)| per block
//! of 128 channels, and for every `sample_every`-th token `sample_x_LL.f32` [token, hidden] (the
//! FFN input of layer LL) and `sample_y_LL.f32` [token, block] (the token's block sums).

use anyhow::{bail, Context, Result};
use cautreo_core::dense_int8::Int8Index;
use cautreo_core::qwen38::{attn_forward, gdn_forward, AttnState, GdnState, Qwen38Config, WeightStore};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

const MODEL: &str = concat!(env!("VIVY_MODEL_DIR"), "/vivy_30b/qwen3_8_27b/int8");
const BLOCK: usize = 128;

/// Same summation order as the production `rms_norm` (16 lanes), so results are the same bits.
fn rms_norm(v: &mut [f32], w: &[f32], eps: f32) {
    let mut lanes = [0f32; 16];
    let (chunks, rest) = v.as_chunks::<16>();
    for c in chunks {
        for i in 0..16 {
            lanes[i] += c[i] * c[i];
        }
    }
    let tail: f32 = rest.iter().map(|x| x * x).sum();
    let r = 1.0 / ((lanes.iter().sum::<f32>() + tail) / v.len() as f32 + eps).sqrt();
    for (x, &wi) in v.iter_mut().zip(w) {
        *x *= r * (1.0 + wi);
    }
}

fn append(path: &Path, v: &[f32]) -> Result<()> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::OpenOptions::new().create(true).append(true).open(path)?.write_all(&bytes)?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [spec_path, out_dir] = args.as_slice() else { bail!("usage: profile_probe <spec.json> <out_dir>") };
    let spec: Value = serde_json::from_slice(&std::fs::read(spec_path)?)?;
    let out = PathBuf::from(out_dir);
    if out.exists() && std::fs::read_dir(&out)?.next().is_some() {
        bail!("{} is not empty", out.display());
    }
    std::fs::create_dir_all(&out)?;
    let cfg = Qwen38Config::from_json_file(&Path::new(MODEL).join("metadata").join("config.json"))?;
    let (hid, eps) = (cfg.hidden, cfg.eps);
    let every = spec["sample_every"].as_u64().unwrap_or(4) as usize;
    let mut seqs: Vec<Vec<u32>> = Vec::new();
    for s in spec["seqs"].as_array().context("seqs")? {
        seqs.push(serde_json::from_value(s["ids"].clone())?);
    }
    let mut store = WeightStore::new(Int8Index::open(Path::new(MODEL))?, 0);
    let mut hidden = Vec::new();
    for ids in &seqs {
        let mut h = Vec::with_capacity(ids.len() * hid);
        for &id in ids {
            h.extend(store.embedding_row(id, &cfg)?);
        }
        hidden.push(h);
    }
    let blocks = 17408 / BLOCK;
    let mut sums = vec![0f32; seqs.len() * cfg.layers * blocks];
    let start = Instant::now();
    for layer in 0..cfg.layers {
        let p = format!("model.language_model.layers.{layer}");
        let w_in = store.vector(&format!("{p}.input_layernorm.weight"), hid)?;
        let w_post = store.vector(&format!("{p}.post_attention_layernorm.weight"), hid)?;
        for (s, h) in hidden.iter_mut().enumerate() {
            let mut x = h.clone();
            x.par_chunks_mut(hid).for_each(|r| rms_norm(r, &w_in, eps));
            let y = if cfg.full_attention[layer] {
                attn_forward(&mut store, &cfg, layer, &x, 0, &mut AttnState::default())?
            } else {
                gdn_forward(&mut store, &cfg, layer, &x, &mut GdnState::default())?
            };
            h.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
            let mut x = h.clone();
            x.par_chunks_mut(hid).for_each(|r| rms_norm(r, &w_post, eps));
            let mut g = store.linear(&format!("{p}.mlp.gate_proj"), hid)?.apply(&x)?;
            let u = store.linear(&format!("{p}.mlp.up_proj"), hid)?.apply(&x)?;
            let inter = g.len() / (x.len() / hid);
            g.iter_mut().zip(&u).for_each(|(a, &b)| *a = *a / (1.0 + (-*a).exp()) * b);
            let per_token: Vec<f32> = g.par_chunks(BLOCK).map(|c| c.iter().map(|v| v.abs()).sum()).collect();
            for t in per_token.chunks(blocks) {
                let row = &mut sums[(s * cfg.layers + layer) * blocks..][..blocks];
                row.iter_mut().zip(t).for_each(|(a, &b)| *a += b);
            }
            for t in (0..x.len() / hid).step_by(every) {
                append(&out.join(format!("sample_x_{layer:02}.f32")), &x[t * hid..(t + 1) * hid])?;
                append(&out.join(format!("sample_y_{layer:02}.f32")), &per_token[t * blocks..(t + 1) * blocks])?;
            }
            let d = store.linear(&format!("{p}.mlp.down_proj"), inter)?.apply(&g)?;
            h.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
        }
        store.release_unpinned();
        eprintln!("layer {}/{} ({:.0} s)", layer + 1, cfg.layers, start.elapsed().as_secs_f64());
    }
    append(&out.join("block_sums.f32"), &sums)?;
    let meta = json!({"seqs": seqs.len(), "layers": cfg.layers, "blocks": blocks, "sample_every": every,
        "tokens": seqs.iter().map(Vec::len).sum::<usize>(), "sampled": seqs.iter().map(|s| s.len().div_ceil(every)).sum::<usize>(),
        "sample_seq": seqs.iter().enumerate().flat_map(|(i, s)| vec![i; s.len().div_ceil(every)]).collect::<Vec<_>>()});
    std::fs::write(out.join("meta.json"), serde_json::to_vec(&meta)?)?;
    Ok(())
}
