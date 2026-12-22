//! Multiple-choice scoring by option log-likelihood: one forward pass per question, the answer is
//! the option letter token with the highest log-probability at the last prompt position.
//!
//!   mc_probe <model_dir> <int8|mixed> <cache_gb> <items.json> <out.json>
//!
//! items.json: [{"id": .., "ids": [prompt token ids], "options": [token id of each option letter],
//!               "answer": index of the correct option}]

use anyhow::{bail, Context, Result};
use cautreo_core::qwen38::{Qwen38Config, Qwen38Model};
use serde_json::{json, Value};
use std::path::Path;
use std::time::Instant;

/// Questions per batch (the weights are read once per batch).
const BATCH: usize = 10;

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [dir, mode, cache, items, out] = args.as_slice() else { bail!("usage: mc_probe <dir> <int8|mixed> <cache_gb> <items.json> <out.json>") };
    let cfg = Qwen38Config::from_json_file(&Path::new(dir).join("metadata").join("config.json"))?;
    let cache: f64 = cache.parse().context("cache_gb")?;
    let mut model = Qwen38Model::open(Path::new(dir), cfg.clone(), (cache * (1u64 << 30) as f64) as usize)?;
    match mode.as_str() {
        "int8" => {}
        "mixed" => model.store.pack_mixed(true),
        other => bail!("unknown mode {other}"),
    }
    let items: Vec<Value> = serde_json::from_slice(&std::fs::read(items)?)?;
    let start = Instant::now();
    let mut results = Vec::new();
    let mut correct = 0usize;
    for (b, batch) in items.chunks(BATCH).enumerate() {
        let seqs: Vec<Vec<u32>> = batch.iter().map(|it| serde_json::from_value(it["ids"].clone())).collect::<Result<_, _>>()?;
        let refs: Vec<&[u32]> = seqs.iter().map(Vec::as_slice).collect();
        let hidden = model.hidden_batch(&refs, None)?;
        for (it, h) in batch.iter().zip(&hidden) {
            let last = &h[h.len() - cfg.hidden..];
            let logits = model.logits(last)?;
            let best = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let lse = f64::from(best) + logits.iter().map(|&v| f64::from(v - best).exp()).sum::<f64>().ln();
            let options: Vec<usize> = serde_json::from_value(it["options"].clone())?;
            let logp: Vec<f64> = options.iter().map(|&o| f64::from(logits[o]) - lse).collect();
            let pred = logp.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i).context("no options")?;
            let answer = it["answer"].as_u64().context("answer")? as usize;
            correct += usize::from(pred == answer);
            results.push(json!({"id": it["id"], "pred": pred, "answer": answer, "logp": logp}));
        }
        eprintln!("batch {}/{} ({:.0} s) correct {correct}/{}", b + 1, items.len().div_ceil(BATCH), start.elapsed().as_secs_f64(), results.len());
        let r = json!({"mode": mode, "n": results.len(), "correct": correct, "accuracy": correct as f64 / results.len() as f64,
                       "items": results, "seconds": start.elapsed().as_secs_f64(), "complete": results.len() == items.len()});
        std::fs::write(out, serde_json::to_vec_pretty(&r)?)?;
    }
    println!("{correct}/{}", items.len());
    Ok(())
}
