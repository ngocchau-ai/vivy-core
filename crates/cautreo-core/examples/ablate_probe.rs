//! Measurement tool: teacher-forced forward of fixed sequences under several interventions at
//! once, layer by layer, so every weight is read from disk once for all configurations.
//!
//!   ablate_probe <spec.json> <out.json>
//!
//! spec: {"seqs":[{"domain":"..","ids":[..]}], "configs":[{"name":"..","ops":[..]}]}
//! ops: skip_mixer{layers}, skip_ffn{layers}, ffn_oracle{keep,block}, ffn_static{file},
//!      prune_blocks{part:"ffn"|"mixer",bytes,frac}, requant{part,bits},
//!      drop_heads{frac,order:"weight"|"random"}, lm_vocab{file}
//! Output per config and domain: perplexity, change against the first config (the baseline, which
//! must have no ops), top-1 agreement with it. Also the mean relative size of each layer's mixer
//! and FFN contribution in the baseline.

use anyhow::{bail, Context, Result};
use cautreo_core::dense_int8::{Int8Index, GROUP};
use cautreo_core::qwen38::{attn_forward, gdn_forward, mlp_forward, simulate_group_bits, simulate_packed_format, AttnState, GdnState, Linear, Qwen38Config, Qwen38Model, WeightStore};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::time::Instant;

mod tiers;
use tiers::{ChannelPlan, LayerStats};

/// The 27B model; `VIVY_MODEL_DIR` selects another INT8 model directory (e.g. Qwen3.5-4B).
const DEFAULT_MODEL: &str = concat!(env!("VIVY_MODEL_DIR"), "/vivy_30b/qwen3_8_27b/int8");
const PREFIX: &str = "model.language_model.layers";

/// FFN width from the model's `config.json` (`intermediate_size`, 17408 for the 27B).
static INTER: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

fn intermediate_size(config: &Path) -> Result<usize> {
    let v: Value = serde_json::from_slice(&std::fs::read(config)?)?;
    let t = if v["text_config"].is_object() { &v["text_config"] } else { &v };
    t["intermediate_size"].as_u64().map(|x| x as usize).context("config: intermediate_size")
}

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

fn normed(h: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut x = h.to_vec();
    x.par_chunks_mut(w.len()).for_each(|r| rms_norm(r, w, eps));
    x
}

#[derive(Clone, Default)]
struct Plan {
    name: String,
    skip_mixer: HashSet<usize>,
    skip_ffn: HashSet<usize>,
    /// (fraction of channels kept per token, channels ranked together)
    oracle: Option<(f64, usize)>,
    selection: Option<Vec<Vec<u32>>>,
    prune: Vec<(String, usize, f64)>,
    requant: Vec<(String, u32)>,
    drop_heads: Option<(f64, bool)>,
    vocab: Option<Vec<bool>>,
    /// Per-channel three-tier compression of the FFN.
    tiers: Option<ChannelPlan>,
}

fn set(v: &Value) -> Result<HashSet<usize>> {
    v.as_array().context("layers")?.iter().map(|x| x.as_u64().map(|x| x as usize).context("layer")).collect()
}

impl Plan {
    fn parse(v: &Value, cfg: &Qwen38Config) -> Result<Self> {
        let mut p = Plan { name: v["name"].as_str().context("name")?.into(), ..Plan::default() };
        for op in v["ops"].as_array().context("ops")? {
            let text = |k: &str| op[k].as_str().map(str::to_string).context("text argument");
            let num = |k: &str| op[k].as_f64().context("numeric argument");
            match op["op"].as_str().context("op")? {
                "skip_mixer" => p.skip_mixer = set(&op["layers"])?,
                "skip_ffn" => p.skip_ffn = set(&op["layers"])?,
                "ffn_oracle" => p.oracle = Some((num("keep")?, num("block")? as usize)),
                "ffn_static" => {
                    let f: Value = serde_json::from_slice(&std::fs::read(text("file")?)?)?;
                    p.selection = Some(serde_json::from_value(f["layers"].clone())?);
                }
                "prune_blocks" => p.prune.push((text("part")?, num("bytes")? as usize, num("frac")?)),
                "requant" => p.requant.push((text("part")?, num("bits")? as u32)),
                "drop_heads" => p.drop_heads = Some((num("frac")?, text("order")? == "random")),
                "lm_vocab" => {
                    let keep: Vec<usize> = serde_json::from_slice(&std::fs::read(text("file")?)?)?;
                    let mut mask = vec![false; cfg.vocab];
                    for i in keep {
                        *mask.get_mut(i).context("vocab id")? = true;
                    }
                    p.vocab = Some(mask);
                }
                "channel_tiers" => {
                    p.tiers = Some(ChannelPlan {
                        avg_bits: num("avg_ffn_bits")?,
                        random: text("select")? == "random",
                        refit: op["refit"].as_bool().unwrap_or(false),
                        compensate: op["compensate"].as_bool().unwrap_or(false),
                        codebook_dim: op["codebook_dim"].as_u64().map(|v| v as usize),
                    });
                }
                other => bail!("unknown op {other}"),
            }
        }
        Ok(p)
    }

    fn touches_weights(&self) -> bool {
        !self.prune.is_empty() || !self.requant.is_empty() || self.drop_heads.is_some() || self.tiers.is_some()
    }
}

/// Linears of one layer as (name, input width, part, heads whose columns form the input).
fn layer_linears(cfg: &Qwen38Config, layer: usize) -> Vec<(String, usize, &'static str, usize)> {
    let p = format!("{PREFIX}.{layer}");
    let hid = cfg.hidden;
    let inter = *INTER.get().expect("intermediate size is set in main");
    let mut v = if cfg.full_attention[layer] {
        let a = format!("{p}.self_attn");
        vec![
            (format!("{a}.q_proj"), hid, "mixer", 0),
            (format!("{a}.k_proj"), hid, "mixer", 0),
            (format!("{a}.v_proj"), hid, "mixer", 0),
            (format!("{a}.o_proj"), cfg.heads * cfg.head_dim, "mixer", cfg.heads),
        ]
    } else {
        let a = format!("{p}.linear_attn");
        vec![
            (format!("{a}.in_proj_qkv"), hid, "mixer", 0),
            (format!("{a}.in_proj_z"), hid, "mixer", 0),
            (format!("{a}.in_proj_b"), hid, "mixer", 0),
            (format!("{a}.in_proj_a"), hid, "mixer", 0),
            (format!("{a}.out_proj"), cfg.v_heads * cfg.v_dim, "mixer", cfg.v_heads),
        ]
    };
    for (name, inp) in [("gate_proj", hid), ("up_proj", hid), ("down_proj", inter)] {
        v.push((format!("{p}.mlp.{name}"), inp, "ffn", 0));
    }
    v
}

/// Zero the `frac` of `rows x width-byte` blocks with the smallest norm.
fn prune(q: &mut [i8], s: &[f32], inp: usize, width: usize, frac: f64) {
    let ng = inp / GROUP;
    let per_row = inp / width;
    let mut norms: Vec<(f32, usize)> = q
        .par_chunks(width)
        .enumerate()
        .map(|(i, block)| {
            let (row, col) = (i / per_row, (i % per_row) * width);
            // scale of each byte's group
            let n = block.iter().enumerate().map(|(k, &w)| (f32::from(w) * s[row * ng + (col + k) / GROUP]).powi(2)).sum::<f32>();
            (n, i)
        })
        .collect();
    let cut = (norms.len() as f64 * frac) as usize;
    if cut == 0 {
        return;
    }
    norms.select_nth_unstable_by(cut - 1, |a, b| a.0.total_cmp(&b.0));
    for &(_, i) in &norms[..cut] {
        q[i * width..(i + 1) * width].fill(0);
    }
}

/// Two bits per weight used well: levels {-3,-1,+1,+3} x step, the step of each group of 128 chosen
/// to minimise the squared error, expressed exactly as INT8 values and an adjusted group scale.
fn four_levels(q: &mut [i8], s: &mut [f32]) {
    four_levels_steps(q, s, 1..=48);
}

/// Four levels with the absmax step (`max / 3`, so the largest weight is exactly `3 * step`).
fn four_levels_absmax(q: &mut [i8], s: &mut [f32]) {
    four_levels_steps(q, s, 32..=32);
}

/// Four levels, the step of each group the best of `max * k / 96` for `k` in `ks`.
fn four_levels_steps(q: &mut [i8], s: &mut [f32], ks: std::ops::RangeInclusive<i32>) {
    q.par_chunks_mut(GROUP).zip(s.par_iter_mut()).for_each(|(g, scale)| {
        let max = g.iter().map(|&v| i32::from(v).abs()).max().unwrap_or(0);
        if max == 0 {
            return;
        }
        let level = |v: i8, step: f32| if f32::from(v).abs() < 2.0 * step { 1.0 } else { 3.0 };
        let mut best = (f32::INFINITY, 1.0f32);
        for k in ks.clone() {
            let step = max as f32 * k as f32 / 96.0;
            let error: f32 = g.iter().map(|&v| (f32::from(v).abs() - level(v, step) * step).powi(2)).sum();
            if error < best.0 {
                best = (error, step);
            }
        }
        let step = best.1;
        const UNIT: i8 = 42;
        for v in g.iter_mut() {
            let n = level(*v, step) as i8 * UNIT;
            *v = if *v < 0 { -n } else { n };
        }
        *scale *= step / f32::from(UNIT);
    });
}

/// Packed `bits`-bit format (levels `n * step`, `n` in `-L..=L`) with the step of each group of 128
/// chosen to minimise the squared error (`step = a * max / L`, `a` in 0.400..=1.000 by 0.025, the
/// grid of `pcsr_20261130/scale_search_probe.py`), expressed exactly as INT8 values and a scale.
/// `a = 1` is `simulate_packed_format` (absmax).
fn mse_packed(q: &mut [i8], s: &mut [f32], bits: u32) {
    let levels = (1i32 << (bits - 1)) - 1;
    let unit = 127 / levels;
    q.par_chunks_mut(GROUP).zip(s.par_iter_mut()).for_each(|(g, scale)| {
        let max = g.iter().map(|&v| i32::from(v).abs()).max().unwrap_or(0);
        if max == 0 {
            return;
        }
        let round = |v: i8, step: f32| ((f32::from(v) / step).round() as i32).clamp(-levels, levels);
        let mut best = (f32::INFINITY, max as f32 / levels as f32);
        for k in 0..=24 {
            let step = (0.4 + 0.025 * k as f32) * max as f32 / levels as f32;
            let error: f32 = g.iter().map(|&v| (f32::from(v) - round(v, step) as f32 * step).powi(2)).sum();
            if error < best.0 {
                best = (error, step);
            }
        }
        let step = best.1;
        for v in g.iter_mut() {
            *v = (round(*v, step) * unit) as i8;
        }
        *scale *= step / unit as f32;
    });
}

/// `requant` codes: 202 four levels (MSE step), 302 four levels (absmax step), 2xx packed xx-bit
/// with MSE-optimal step, 1xx packed xx-bit absmax, otherwise integer-step INT8 simulation.
fn requant_matrix(q: &mut [i8], s: &mut [f32], bits: u32) {
    if bits == 302 {
        four_levels_absmax(q, s);
    } else if bits == 202 {
        four_levels(q, s);
    } else if bits > 200 {
        mse_packed(q, s, bits - 200);
    } else if bits >= 100 {
        simulate_packed_format(q, s, bits - 100);
    } else {
        simulate_group_bits(q, bits);
    }
}

/// Zero the input columns of the dropped heads: their output never reaches the residual.
#[allow(clippy::too_many_arguments)]
fn drop_heads(q: &mut [i8], s: &[f32], out: usize, inp: usize, heads: usize, frac: f64, random: bool, seed: usize) {
    let width = inp / heads;
    let ng = inp / GROUP;
    let mut score: Vec<(f64, usize)> = (0..heads)
        .map(|h| {
            if random {
                ((((h * 2654435761 + seed * 40503) % 1000003) as f64), h)
            } else {
                let n: f64 = (0..out)
                    .map(|r| (h * width..(h + 1) * width).map(|c| f64::from(f32::from(q[r * inp + c]) * s[r * ng + c / GROUP]).powi(2)).sum::<f64>())
                    .sum();
                (n, h)
            }
        })
        .collect();
    score.sort_by(|a, b| a.0.total_cmp(&b.0));
    let drop = (heads as f64 * frac).round() as usize;
    for &(_, h) in &score[..drop] {
        for r in 0..out {
            q[r * inp + h * width..r * inp + (h + 1) * width].fill(0);
        }
    }
}

/// Install the weight changes of `plan` for `layer`; returns whether anything was overridden.
fn apply_weight_ops(store: &mut WeightStore, cfg: &Qwen38Config, layer: usize, plan: &Plan) -> Result<()> {
    if !plan.touches_weights() {
        return Ok(());
    }
    for (name, inp, part, heads) in layer_linears(cfg, layer) {
        let relevant = plan.prune.iter().any(|p| p.0 == part) || plan.requant.iter().any(|r| r.0 == part) || (heads > 0 && plan.drop_heads.is_some());
        if !relevant {
            continue;
        }
        let lin = store.linear(&name, inp)?;
        let Linear::Int8 { q, s, out, inp } = &*lin else { continue };
        let (mut q, mut s, out, inp) = (q.clone(), s.clone(), *out, *inp);
        if let (Some((frac, random)), true) = (plan.drop_heads, heads > 0) {
            drop_heads(&mut q, &s, out, inp, heads, frac, random, layer);
        }
        for (p, width, frac) in &plan.prune {
            if p == part {
                prune(&mut q, &s, inp, *width, *frac);
            }
        }
        for (p, bits) in &plan.requant {
            if p == part {
                requant_matrix(&mut q, &mut s, *bits);
            }
        }
        store.override_linear(&name, Linear::Int8 { q, s, out, inp });
    }
    Ok(())
}

/// FFN of one layer with only some channels active (the others are zero before `down_proj`).
fn ffn_masked(store: &mut WeightStore, cfg: &Qwen38Config, layer: usize, x: &[f32], plan: &Plan) -> Result<Vec<f32>> {
    let p = format!("{PREFIX}.{layer}.mlp");
    let mut g = store.linear(&format!("{p}.gate_proj"), cfg.hidden)?.apply(x)?;
    let u = store.linear(&format!("{p}.up_proj"), cfg.hidden)?.apply(x)?;
    let inter = g.len() / (x.len() / cfg.hidden);
    g.iter_mut().zip(&u).for_each(|(a, &b)| *a = *a / (1.0 + (-*a).exp()) * b);
    if let Some(sel) = &plan.selection {
        let mut mask = vec![false; inter];
        for &c in &sel[layer] {
            mask[c as usize] = true;
        }
        g.par_chunks_mut(inter).for_each(|row| row.iter_mut().zip(&mask).for_each(|(v, &m)| if !m { *v = 0.0 }));
    }
    if let Some((keep, block)) = plan.oracle {
        let n = inter.div_ceil(block);
        let kept = ((n as f64 * keep).round() as usize).clamp(1, n);
        g.par_chunks_mut(inter).for_each(|row| {
            let mut score: Vec<f32> = row.chunks(block).map(|c| c.iter().map(|v| v.abs()).sum()).collect();
            let mut sorted = score.clone();
            sorted.select_nth_unstable_by(kept - 1, |a, b| b.total_cmp(a));
            let threshold = sorted[kept - 1];
            for (i, c) in row.chunks_mut(block).enumerate() {
                if score[i] < threshold {
                    c.fill(0.0);
                }
                score[i] = 0.0;
            }
        });
    }
    store.linear(&format!("{p}.down_proj"), inter)?.apply(&g)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [spec_path, out_path] = args.as_slice() else { bail!("usage: ablate_probe <spec.json> <out.json>") };
    let spec: Value = serde_json::from_slice(&std::fs::read(spec_path)?)?;
    let model_dir = std::env::var("VIVY_MODEL_DIR").unwrap_or_else(|_| DEFAULT_MODEL.to_string());
    let model = model_dir.as_str();
    eprintln!("model {model}");
    let config_path = Path::new(model).join("metadata").join("config.json");
    let cfg = Qwen38Config::from_json_file(&config_path)?;
    INTER.set(intermediate_size(&config_path)?).ok();
    let (hid, eps) = (cfg.hidden, cfg.eps);
    let mut domains = Vec::new();
    let mut seqs: Vec<Vec<u32>> = Vec::new();
    for s in spec["seqs"].as_array().context("seqs")? {
        domains.push(s["domain"].as_str().context("domain")?.to_string());
        seqs.push(serde_json::from_value(s["ids"].clone())?);
    }
    let plans = spec["configs"].as_array().context("configs")?.iter().map(|c| Plan::parse(c, &cfg)).collect::<Result<Vec<_>>>()?;
    if plans.is_empty() || plans[0].touches_weights() || plans[0].oracle.is_some() || plans[0].selection.is_some() || !plans[0].skip_mixer.is_empty() || !plans[0].skip_ffn.is_empty() || plans[0].vocab.is_some() {
        bail!("the first config is the baseline and must have no ops");
    }
    let store_index = Int8Index::open(Path::new(model))?;
    let mut store = WeightStore::new(store_index.clone(), 0);
    let mut embedded = Vec::new();
    for ids in &seqs {
        let mut h = Vec::with_capacity(ids.len() * hid);
        for &id in ids {
            h.extend(store.embedding_row(id, &cfg)?);
        }
        embedded.push(h);
    }
    // hidden[config][sequence]
    let mut hidden: Vec<Vec<Vec<f32>>> = plans.iter().map(|_| embedded.clone()).collect();
    let mut calib: Vec<Vec<f32>> = Vec::new();
    for ids in spec["calib"].as_array().into_iter().flatten() {
        let ids: Vec<u32> = serde_json::from_value(ids.clone())?;
        let mut h = Vec::with_capacity(ids.len() * hid);
        for &id in &ids {
            h.extend(store.embedding_row(id, &cfg)?);
        }
        calib.push(h);
    }
    if calib.is_empty() && plans.iter().any(|p| p.tiers.is_some()) {
        bail!("channel tiers need calibration sequences");
    }
    // export: a copy of the model directory in which the named config's matrices are patched in
    let export = match spec["export"].as_object() {
        Some(e) => {
            let name = e["config"].as_str().context("export.config")?;
            let at = plans.iter().position(|p| p.name == name).context("export config not found")?;
            Some((at, tiers::Export::create(Path::new(model), Path::new(e["dir"].as_str().context("export.dir")?))?))
        }
        None => None,
    };
    let mut tier_table: Vec<Vec<Vec<u8>>> = plans.iter().map(|_| Vec::new()).collect();
    let mut mixer_size = vec![0f64; cfg.layers];
    let mut ffn_size = vec![0f64; cfg.layers];
    let start = Instant::now();
    let norm2 = |v: &[f32]| v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt();
    for layer in 0..cfg.layers {
        let name = format!("{PREFIX}.{layer}");
        let w_in = store.vector(&format!("{name}.input_layernorm.weight"), hid)?;
        let w_post = store.vector(&format!("{name}.post_attention_layernorm.weight"), hid)?;
        // read the original matrices once; they stay held while every config uses them
        for (n, inp, _, _) in layer_linears(&cfg, layer) {
            store.linear(&n, inp)?;
        }
        let mut stats: Option<LayerStats> = None;
        if !calib.is_empty() {
            let (mut ffn_in, mut channel_out) = (Vec::new(), Vec::new());
            for h in &mut calib {
                let x = normed(h, &w_in, eps);
                let y = if cfg.full_attention[layer] {
                    attn_forward(&mut store, &cfg, layer, &x, 0, &mut AttnState::default())?
                } else {
                    gdn_forward(&mut store, &cfg, layer, &x, &mut GdnState::default())?
                };
                h.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
                let x = normed(h, &w_post, eps);
                let p = format!("{PREFIX}.{layer}.mlp");
                let mut g = store.linear(&format!("{p}.gate_proj"), hid)?.apply(&x)?;
                let u = store.linear(&format!("{p}.up_proj"), hid)?.apply(&x)?;
                g.iter_mut().zip(&u).for_each(|(a, &b)| *a = *a / (1.0 + (-*a).exp()) * b);
                let inter = g.len() / (x.len() / hid);
                let d = store.linear(&format!("{p}.down_proj"), inter)?.apply(&g)?;
                h.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
                ffn_in.extend_from_slice(&x);
                channel_out.extend_from_slice(&g);
            }
            stats = Some(LayerStats::new(ffn_in, channel_out, hid));
        }
        for (c, plan) in plans.iter().enumerate() {
            apply_weight_ops(&mut store, &cfg, layer, plan)?;
            if let (Some(t), Some(stats)) = (&plan.tiers, stats.as_ref()) {
                let p = format!("{PREFIX}.{layer}.mlp");
                let get = |store: &mut WeightStore, name: &str, inp: usize| -> Result<(Vec<i8>, Vec<f32>)> {
                    match &*store.linear(&format!("{p}.{name}"), inp)? {
                        Linear::Int8 { q, s, .. } => Ok((q.clone(), s.clone())),
                        _ => bail!("{p}.{name} is not INT8"),
                    }
                };
                let gate = get(&mut store, "gate_proj", hid)?;
                let up = get(&mut store, "up_proj", hid)?;
                let inter = gate.0.len() / hid;
                let down = get(&mut store, "down_proj", inter)?;
                let out = tiers::apply(t, layer, hid, gate, up, down, stats)?;
                tier_table[c].push(out.channel_bits.clone());
                for (name, (q, s), rows, width) in [("gate_proj", out.gate, inter, hid), ("up_proj", out.up, inter, hid), ("down_proj", out.down, hid, inter)] {
                    store.override_linear(&format!("{p}.{name}"), Linear::Int8 { q, s, out: rows, inp: width });
                }
            }
            if let Some((at, export)) = &export {
                if *at == c {
                    for (name, inp, _, _) in layer_linears(&cfg, layer) {
                        if let Linear::Int8 { q, s, .. } = &*store.linear(&name, inp)? {
                            export.patch(&store_index, &name, q, s)?;
                        }
                    }
                }
            }
            for h in hidden[c].iter_mut() {
                if !plan.skip_mixer.contains(&layer) {
                    let x = normed(h, &w_in, eps);
                    let y = if cfg.full_attention[layer] {
                        attn_forward(&mut store, &cfg, layer, &x, 0, &mut AttnState::default())?
                    } else {
                        gdn_forward(&mut store, &cfg, layer, &x, &mut GdnState::default())?
                    };
                    if c == 0 {
                        mixer_size[layer] += norm2(&y) / norm2(h) / seqs.len() as f64;
                    }
                    h.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
                }
                if !plan.skip_ffn.contains(&layer) {
                    let x = normed(h, &w_post, eps);
                    let y = if plan.oracle.is_some() || plan.selection.is_some() {
                        ffn_masked(&mut store, &cfg, layer, &x, plan)?
                    } else {
                        mlp_forward(&mut store, &cfg, layer, &x)?
                    };
                    if c == 0 {
                        ffn_size[layer] += norm2(&y) / norm2(h) / seqs.len() as f64;
                    }
                    h.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
                }
            }
            store.clear_overrides();
        }
        store.release_unpinned();
        eprintln!("layer {}/{} ({:.0} s)", layer + 1, cfg.layers, start.elapsed().as_secs_f64());
    }
    // logits and metrics
    let w = store.vector("model.language_model.norm.weight", hid)?;
    if spec["selfcheck"].as_bool() == Some(true) {
        // the baseline must give the production path's final hidden states bit for bit
        let mut model = Qwen38Model::open(Path::new(model), cfg.clone(), 0)?;
        let refs: Vec<&[u32]> = seqs.iter().map(Vec::as_slice).collect();
        let want = model.hidden_batch(&refs, None)?;
        for (s, (h, w_ref)) in hidden[0].iter().zip(&want).enumerate() {
            let got = normed(h, &w, eps);
            let differing = got.iter().zip(w_ref).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            if got.len() != w_ref.len() || differing != 0 {
                bail!("self-check failed: sequence {s}, {differing} values differ from the production path");
            }
        }
        eprintln!("self-check passed: baseline equals the production path bit for bit");
    }
    let mut head_store = WeightStore::new(Int8Index::open(Path::new(model))?, 2 << 30);
    let head = head_store.linear("lm_head", hid)?;
    let vocab = cfg.vocab;
    // per config: domain -> (nll, positions, agreements)
    let mut totals: Vec<BTreeMap<String, (f64, usize, usize)>> = plans.iter().map(|_| BTreeMap::new()).collect();
    let mut base_top: Vec<Vec<u32>> = vec![Vec::new(); seqs.len()];
    // greedy choice of every config at every position, for replaying drafts
    let mut all_tops: Vec<Vec<Vec<u32>>> = vec![Vec::new(); plans.len()];
    // per-token log loss of every config: the receipt NPS recomputes its verdicts from
    let mut all_nll: Vec<Vec<Vec<f64>>> = vec![Vec::new(); plans.len()];
    for (c, plan) in plans.iter().enumerate() {
        let low_head = match (plan.requant.iter().find(|r| r.0 == "head"), &*head) {
            (Some((_, bits)), Linear::Int8 { q, s, out, inp }) => {
                let (mut q, mut s) = (q.clone(), s.clone());
                requant_matrix(&mut q, &mut s, *bits);
                Some(Linear::Int8 { q, s, out: *out, inp: *inp })
            }
            _ => None,
        };
        if let (Some((at, export)), Some(Linear::Int8 { q, s, .. })) = (&export, low_head.as_ref()) {
            if *at == c {
                export.patch(&store_index, "lm_head", q, s)?;
            }
        }
        for (s, h) in hidden[c].iter().enumerate() {
            let rows = normed(&h[..(seqs[s].len() - 1) * hid], &w, eps);
            let mut tops = Vec::new();
            let mut nll = 0f64;
            let mut token_nll = Vec::new();
            for (chunk_at, chunk) in rows.chunks(16 * hid).enumerate() {
                let logits = low_head.as_ref().unwrap_or(&head).apply(chunk)?;
                for (i, row) in logits.chunks_exact(vocab).enumerate() {
                    let target = seqs[s][chunk_at * 16 + i + 1] as usize;
                    let allowed = |t: usize| plan.vocab.as_ref().is_none_or(|m| m[t]);
                    let (mut best, mut at) = (f32::NEG_INFINITY, 0usize);
                    for (t, &v) in row.iter().enumerate() {
                        if !v.is_finite() {
                            bail!("{}: non-finite logit", plan.name);
                        }
                        if v > best && allowed(t) {
                            (best, at) = (v, t);
                        }
                    }
                    // log-sum-exp over the allowed vocabulary; a target outside it counts as a miss
                    let sum: f64 = row.iter().enumerate().filter(|(t, _)| allowed(*t)).map(|(_, &v)| f64::from(v - best).exp()).sum();
                    let loss = if allowed(target) { sum.ln() - f64::from(row[target] - best) } else { 30.0 };
                    nll += loss;
                    token_nll.push(loss);
                    tops.push(at as u32);
                }
            }
            if c == 0 {
                base_top[s] = tops.clone();
            }
            all_tops[c].push(tops.clone());
            all_nll[c].push(token_nll);
            let agree = tops.iter().zip(&base_top[s]).filter(|(a, b)| a == b).count();
            for key in [domains[s].clone(), "all".into()] {
                let e = totals[c].entry(key).or_default();
                e.0 += nll;
                e.1 += tops.len();
                e.2 += agree;
            }
        }
        eprintln!("scored {} ({:.0} s)", plan.name, start.elapsed().as_secs_f64());
    }
    let ppl = |t: &(f64, usize, usize)| (t.0 / t.1 as f64).exp();
    let results: Vec<Value> = plans
        .iter()
        .enumerate()
        .map(|(c, p)| {
            let d: BTreeMap<&String, Value> = totals[c]
                .iter()
                .map(|(k, t)| (k, json!({"ppl": ppl(t), "delta_ppl_pct": 100.0 * (ppl(t) / ppl(&totals[0][k]) - 1.0), "top1_vs_base": t.2 as f64 / t.1 as f64, "positions": t.1})))
                .collect();
            let table = &tier_table[c];
            let count = |bits: u8| table.iter().flatten().filter(|&&b| b == bits).count();
            let total = table.iter().map(Vec::len).sum::<usize>().max(1);
            json!({"name": p.name, "domains": d, "ffn_channels_8_4_2": [count(8), count(4), count(2)], "ffn_avg_bits": (8 * count(8) + 4 * count(4) + 2 * count(2)) as f64 / total as f64})
        })
        .collect();
    for r in &results {
        let a = &r["domains"]["all"];
        eprintln!("{:32} ppl {:9.3} dPPL {:9.2}% top1 {:.3}", r["name"].as_str().unwrap_or(""), a["ppl"].as_f64().unwrap_or(0.0), a["delta_ppl_pct"].as_f64().unwrap_or(0.0), a["top1_vs_base"].as_f64().unwrap_or(0.0));
    }
    let out = json!({"kernel": std::env::var("VIVY_INT8_KERNEL").unwrap_or_else(|_| "f32".into()), "results": results, "baseline_mixer_relative_size": mixer_size, "baseline_ffn_relative_size": ffn_size, "seconds": start.elapsed().as_secs_f64()});
    std::fs::write(out_path, serde_json::to_vec_pretty(&out)?)?;
    if let Some(path) = spec["tier_table_out"].as_str() {
        // the offline table: bits of every FFN channel (original channel order) per config and layer
        let map: BTreeMap<&str, &Vec<Vec<u8>>> = plans.iter().zip(&tier_table).filter(|(p, _)| p.tiers.is_some()).map(|(p, t)| (p.name.as_str(), t)).collect();
        std::fs::write(path, serde_json::to_vec(&map)?)?;
    }
    if let Some(path) = spec["nll_out"].as_str() {
        // foundry/nps_audit.py::receipts_from_ablate reads this
        let configs: BTreeMap<&str, Value> = plans.iter().enumerate().map(|(c, p)| (p.name.as_str(), json!({"nll": all_nll[c], "top1": all_tops[c]}))).collect();
        let targets: Vec<&[u32]> = seqs.iter().map(|s| &s[1..]).collect();
        std::fs::write(path, serde_json::to_vec(&json!({"domains": domains, "targets": targets, "configs": configs}))?)?;
    }
    if let Some(path) = spec["tops_out"].as_str() {
        let map: BTreeMap<&str, &Vec<Vec<u32>>> = plans.iter().zip(&all_tops).map(|(p, t)| (p.name.as_str(), t)).collect();
        std::fs::write(path, serde_json::to_vec(&map)?)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_level_format_picks_the_best_scale_and_is_exact_in_int8() {
        // a group that already is four-level {-3, -1, 1, 3} x 17 must come out unchanged
        let mut q: Vec<i8> = (0..GROUP).map(|i| [-51i8, -17, 17, 51][i % 4]).collect();
        let mut s = vec![0.5f32];
        four_levels(&mut q, &mut s);
        for (i, &v) in q.iter().enumerate() {
            let got = f32::from(v) * s[0];
            let want = f32::from([-51i8, -17, 17, 51][i % 4]) * 0.5;
            assert!((got - want).abs() < 0.2, "{got} vs {want}");
        }
        // any group ends up with at most four distinct values, and a zero group stays zero
        let mut q: Vec<i8> = (0..GROUP).map(|i| ((i * 37 % 255) as i32 - 127) as i8).collect();
        let before = q.clone();
        let mut s = vec![1.0f32];
        four_levels(&mut q, &mut s);
        let mut levels = q.clone();
        levels.sort_unstable();
        levels.dedup();
        assert!(levels.len() <= 4, "{levels:?}");
        let err = |a: &[i8], sa: f32| a.iter().zip(&before).map(|(&x, &o)| (f32::from(x) * sa - f32::from(o)).powi(2)).sum::<f32>();
        // better than the plain three-level rounding to {-max, 0, max}
        let (mut t, mut ts) = (before.clone(), vec![1.0f32]);
        simulate_packed_format(&mut t, &mut ts, 2);
        assert!(err(&q, s[0]) < err(&t, ts[0]));
        let (mut q, mut s) = (vec![0i8; GROUP], vec![0.5f32]);
        four_levels(&mut q, &mut s);
        assert_eq!((q, s), (vec![0i8; GROUP], vec![0.5f32]));
    }

    #[test]
    fn mse_scale_is_never_worse_than_absmax_and_stays_4_bit() {
        // bell-shaped group with one outlier: the case where a smaller step helps
        let before: Vec<i8> = (0..GROUP).map(|i| if i == 5 { 127 } else { (((i * 29) % 41) as i32 - 20) as i8 }).collect();
        let err = |q: &[i8], s: f32| q.iter().zip(&before).map(|(&x, &o)| (f32::from(x) * s - f32::from(o)).powi(2)).sum::<f32>();
        let (mut a, mut sa) = (before.clone(), vec![1.0f32]);
        simulate_packed_format(&mut a, &mut sa, 4);
        let (mut m, mut sm) = (before.clone(), vec![1.0f32]);
        mse_packed(&mut m, &mut sm, 4);
        assert!(err(&m, sm[0]) < err(&a, sa[0]));
        let mut levels = m.clone();
        levels.sort_unstable();
        levels.dedup();
        assert!(levels.len() <= 15, "{levels:?}");
        let (mut z, mut sz) = (vec![0i8; GROUP], vec![0.5f32]);
        mse_packed(&mut z, &mut sz, 4);
        assert_eq!((z, sz), (vec![0i8; GROUP], vec![0.5f32]));
    }
}
