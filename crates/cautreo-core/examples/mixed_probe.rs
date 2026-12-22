//! Measurement tool for the mixed 2/4/8-bit packed format (`WeightStore::pack_mixed`) on a real
//! model, through the production forward path.
//!
//!   mixed_probe parity <model_dir> <ids.json> <out.json>
//!       logits bits of prefill + 4 single steps: mixed-packed against the INT8 path
//!   mixed_probe speed <model_dir> <ids.json> <new_tokens> <cache_gb> <int8|mixed|packed4> <out.json>
//!       prefill the ids, greedy-decode `new_tokens`, decode tok/s
//!
//! ids.json: a JSON list of token ids.

use anyhow::{bail, Context, Result};
use cautreo_core::qwen38::{Qwen38Config, Qwen38Model, Qwen38State};
use serde_json::json;
use std::path::Path;
use std::time::Instant;

fn open(dir: &str, cache_gb: f64, mode: &str) -> Result<(Qwen38Model, Qwen38Config)> {
    let cfg = Qwen38Config::from_json_file(&Path::new(dir).join("metadata").join("config.json"))?;
    let mut model = Qwen38Model::open(Path::new(dir), cfg.clone(), (cache_gb * (1u64 << 30) as f64) as usize)?;
    match mode {
        "int8" => {}
        "mixed" => model.store.pack_mixed(true),
        "packed4" => model.store.pack4(true),
        other => bail!("unknown mode {other}"),
    }
    Ok((model, cfg))
}

fn argmax(row: &[f32]) -> Result<u32> {
    let mut best = (f32::NEG_INFINITY, 0u32);
    for (i, &v) in row.iter().enumerate() {
        if !v.is_finite() {
            bail!("non-finite logit");
        }
        if v > best.0 {
            best = (v, i as u32);
        }
    }
    Ok(best.1)
}

/// Prefill of all but the last four tokens, then four single-token steps: every logit row.
fn decode_logits(model: &mut Qwen38Model, cfg: &Qwen38Config, ids: &[u32]) -> Result<Vec<f32>> {
    let mut state = Qwen38State::new(cfg);
    let split = ids.len() - 4;
    let mut all = model.forward(&ids[..split], &mut state, split)?;
    for &id in &ids[split..] {
        all.extend(model.forward(&[id], &mut state, 1)?);
    }
    Ok(all)
}

/// Batched greedy generation (all prompts advance together, so the weights are read once per step);
/// writes `<dir>/seqs.json` in the `mtp_probe generate` format every 8 steps and at the end.
fn generate(model: &mut Qwen38Model, cfg: &Qwen38Config, prompts: &str, dir: &str, max_new: usize) -> Result<serde_json::Value> {
    const STOP: [u32; 2] = [248_046, 248_044];
    let rows: Vec<serde_json::Value> = serde_json::from_slice(&std::fs::read(prompts)?)?;
    let mut tokens: Vec<Vec<u32>> = rows.iter().map(|r| serde_json::from_value(r["ids"].clone())).collect::<Result<_, _>>()?;
    let prompt_len: Vec<usize> = tokens.iter().map(Vec::len).collect();
    let mut done = vec![false; rows.len()];
    let mut states: Vec<Qwen38State> = rows.iter().map(|_| Qwen38State::new(cfg)).collect();
    std::fs::create_dir_all(dir)?;
    let save = |tokens: &[Vec<u32>], done: &[bool], steps: usize| -> Result<()> {
        let seqs: Vec<serde_json::Value> = rows
            .iter()
            .enumerate()
            .map(|(i, r)| json!({"id": r["id"], "category": r["category"], "prompt_len": prompt_len[i], "tokens": tokens[i], "done": done[i]}))
            .collect();
        std::fs::write(Path::new(dir).join("seqs.json"), serde_json::to_vec(&json!({"steps": steps, "seqs": seqs}))?)?;
        Ok(())
    };
    let start = Instant::now();
    for step in 0..max_new {
        let live: Vec<usize> = (0..rows.len()).filter(|&i| !done[i]).collect();
        if live.is_empty() {
            break;
        }
        let inputs: Vec<Vec<u32>> = live.iter().map(|&i| if step == 0 { tokens[i].clone() } else { vec![*tokens[i].last().expect("token")] }).collect();
        let refs: Vec<&[u32]> = inputs.iter().map(Vec::as_slice).collect();
        let mut batch: Vec<Qwen38State> = live.iter().map(|&i| std::mem::take(&mut states[i])).collect();
        let hidden = model.hidden_batch(&refs, Some(&mut batch))?;
        for (&i, st) in live.iter().zip(batch) {
            states[i] = st;
        }
        let last: Vec<f32> = hidden.iter().flat_map(|h| h[h.len() - cfg.hidden..].to_vec()).collect();
        let logits = model.logits(&last)?;
        for (&i, row) in live.iter().zip(logits.chunks_exact(cfg.vocab)) {
            let next = argmax(row)?;
            if STOP.contains(&next) {
                done[i] = true;
                states[i] = Qwen38State::default();
            } else {
                tokens[i].push(next);
            }
        }
        if step % 8 == 7 {
            save(&tokens, &done, step + 1)?;
        }
        eprintln!("step {}/{max_new}: {} live, {:.0} s", step + 1, live.len(), start.elapsed().as_secs_f64());
    }
    save(&tokens, &done, max_new)?;
    Ok(json!({"sequences": rows.len(), "finished": done.iter().filter(|&&d| d).count(), "seconds": start.elapsed().as_secs_f64()}))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let start = Instant::now();
    let report = match args.as_slice() {
        [mode, dir, kind, cache, prompts, out_dir, n] if mode == "generate" => {
            let (mut model, cfg) = open(dir, cache.parse().context("cache_gb")?, kind)?;
            generate(&mut model, &cfg, prompts, out_dir, n.parse().context("max_new")?)?
        }
        [mode, dir, ids, out] if mode == "parity" => {
            let ids: Vec<u32> = serde_json::from_slice(&std::fs::read(ids)?)?;
            let (mut base, cfg) = open(dir, 0.0, "int8")?;
            let want = decode_logits(&mut base, &cfg, &ids)?;
            drop(base);
            let (mut mixed, cfg) = open(dir, 0.0, "mixed")?;
            let got = decode_logits(&mut mixed, &cfg, &ids)?;
            let differing = want.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let r = json!({"tokens": ids.len(), "logit_values": want.len(), "differing_bits": differing,
                           "pass": want.len() == got.len() && differing == 0, "seconds": start.elapsed().as_secs_f64()});
            std::fs::write(out, serde_json::to_vec_pretty(&r)?)?;
            r
        }
        [mode, dir, ids, n, cache, kind, out] if mode == "speed" => {
            let ids: Vec<u32> = serde_json::from_slice(&std::fs::read(ids)?)?;
            let n: usize = n.parse().context("new_tokens")?;
            let (mut model, cfg) = open(dir, cache.parse().context("cache_gb")?, kind)?;
            let mut state = Qwen38State::new(&cfg);
            let t0 = Instant::now();
            let logits = model.forward(&ids, &mut state, 1)?;
            let prefill = t0.elapsed().as_secs_f64();
            let mut next = argmax(&logits)?;
            let t1 = Instant::now();
            let mut generated = vec![next];
            for _ in 1..n {
                let logits = model.forward(&[next], &mut state, 1)?;
                next = argmax(&logits)?;
                generated.push(next);
            }
            let decode = t1.elapsed().as_secs_f64();
            let r = json!({"mode": kind, "prompt_tokens": ids.len(), "generated": generated.len(), "prefill_s": prefill,
                           "decode_tok_s": (generated.len() - 1) as f64 / decode,
                           "cached_gb": model.store.cached_bytes() as f64 / (1u64 << 30) as f64, "ids": generated});
            std::fs::write(out, serde_json::to_vec_pretty(&r)?)?;
            r
        }
        _ => bail!("usage: mixed_probe parity <dir> <ids.json> <out.json> | speed <dir> <ids.json> <n> <cache_gb> <int8|mixed|packed4> <out.json>"),
    };
    println!("{report}");
    Ok(())
}
