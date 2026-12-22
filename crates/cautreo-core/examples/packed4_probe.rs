//! Measurement tool for the packed 4-bit flag on the real model, through the production forward path.
//!
//!   packed4_probe parity <spec.json> <out.json>   logits bits: pack4 against the simulated format
//!   packed4_probe ppl <spec.json> <out.json>      PPL per domain: pack4 against INT8
//!
//! spec: {"seqs": [{"domain": d, "ids": [..]}, ..], "keep": "<json token ids for lm_head>"}

use anyhow::{bail, Context, Result};
use cautreo_core::qwen38::{Qwen38Config, Qwen38Model, Qwen38State};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

const MODEL: &str = concat!(env!("VIVY_MODEL_DIR"), "/vivy_30b/qwen3_8_27b/int8");

fn open(cfg: &Qwen38Config, budget: usize) -> Result<Qwen38Model> {
    Qwen38Model::open(Path::new(MODEL), cfg.clone(), budget)
}

/// Prefill of all but the last four tokens, then four single-token steps: every logit row.
fn decode_logits(model: &mut Qwen38Model, ids: &[u32]) -> Result<Vec<f32>> {
    let mut state = Qwen38State::new(&model_cfg()?);
    let split = ids.len() - 4;
    let mut all = model.forward(&ids[..split], &mut state, split)?;
    for &id in &ids[split..] {
        all.extend(model.forward(&[id], &mut state, 1)?);
        eprintln!("single step done");
    }
    Ok(all)
}

fn model_cfg() -> Result<Qwen38Config> {
    Qwen38Config::from_json_file(&Path::new(MODEL).join("metadata/config.json"))
}

struct Score {
    nll: f64,
    top: Vec<u32>,
}

/// Next-token NLL and greedy choice at every position of every sequence.
fn score(model: &mut Qwen38Model, seqs: &[Vec<u32>], start: Instant) -> Result<Vec<Score>> {
    let refs: Vec<&[u32]> = seqs.iter().map(Vec::as_slice).collect();
    let hidden = model.hidden_batch(&refs, None)?;
    eprintln!("layers done ({:.0} s)", start.elapsed().as_secs_f64());
    let (hid, vocab) = (model_cfg()?.hidden, model_cfg()?.vocab);
    let mut out = Vec::new();
    for (ids, h) in seqs.iter().zip(&hidden) {
        let rows = &h[..(ids.len() - 1) * hid];
        let mut s = Score { nll: 0.0, top: Vec::new() };
        for chunk in rows.chunks(16 * hid) {
            let logits = model.logits(chunk)?;
            for row in logits.chunks_exact(vocab) {
                let target = ids[s.top.len() + 1] as usize;
                let (mut best, mut at) = (f32::NEG_INFINITY, 0usize);
                for (t, &v) in row.iter().enumerate() {
                    if !v.is_finite() {
                        bail!("non-finite logit");
                    }
                    if v > best {
                        (best, at) = (v, t);
                    }
                }
                let sum: f64 = row.iter().map(|&v| f64::from(v - best).exp()).sum();
                // a target outside a restricted vocabulary counts as a miss (as in ablate_probe)
                s.nll += if row[target] == f32::MIN { 30.0 } else { sum.ln() - f64::from(row[target] - best) };
                s.top.push(at as u32);
            }
        }
        out.push(s);
    }
    Ok(out)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [mode, spec_path, out_path] = args.as_slice() else { bail!("usage: packed4_probe parity|ppl <spec.json> <out.json>") };
    let spec: Value = serde_json::from_slice(&std::fs::read(spec_path)?)?;
    let keep: Vec<u32> = serde_json::from_slice(&std::fs::read(spec["keep"].as_str().context("keep")?)?)?;
    let mut domains = Vec::new();
    let mut seqs: Vec<Vec<u32>> = Vec::new();
    for s in spec["seqs"].as_array().context("seqs")? {
        domains.push(s["domain"].as_str().context("domain")?.to_string());
        seqs.push(serde_json::from_value(s["ids"].clone())?);
    }
    let cfg = model_cfg()?;
    let start = Instant::now();
    let report = match mode.as_str() {
        "parity" => {
            let mut simulated = open(&cfg, 0)?;
            simulated.store.simulate_packed(Some(4));
            let want = decode_logits(&mut simulated, &seqs[0])?;
            drop(simulated);
            eprintln!("simulated done ({:.0} s)", start.elapsed().as_secs_f64());
            let mut packed = open(&cfg, 0)?;
            packed.store.pack4(true);
            let got = decode_logits(&mut packed, &seqs[0])?;
            let differing = want.iter().zip(&got).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            json!({"tokens": seqs[0].len(), "logit_values": want.len(), "differing_bits": differing,
                   "pass": want.len() == got.len() && differing == 0, "seconds": start.elapsed().as_secs_f64()})
        }
        "ppl" => {
            let mut base_model = open(&cfg, 0)?;
            let base = score(&mut base_model, &seqs, start)?;
            drop(base_model);
            let mut packed = open(&cfg, 0)?;
            packed.store.pack4(true);
            packed.restrict_vocab(&keep)?;
            let low = score(&mut packed, &seqs, start)?;
            // domain -> (base nll, packed nll, positions, agreements)
            let mut total: BTreeMap<String, (f64, f64, usize, usize)> = BTreeMap::new();
            for ((domain, b), l) in domains.iter().zip(&base).zip(&low) {
                let agree = b.top.iter().zip(&l.top).filter(|(x, y)| x == y).count();
                for key in [domain.clone(), "all".into()] {
                    let e = total.entry(key).or_default();
                    *e = (e.0 + b.nll, e.1 + l.nll, e.2 + b.top.len(), e.3 + agree);
                }
            }
            let table: BTreeMap<String, Value> = total
                .into_iter()
                .map(|(k, (b, l, n, a))| {
                    let (pb, pl) = ((b / n as f64).exp(), (l / n as f64).exp());
                    (k, json!({"ppl_int8": pb, "ppl_packed4": pl, "delta_ppl_pct": 100.0 * (pl / pb - 1.0), "top1_vs_int8": a as f64 / n as f64, "positions": n}))
                })
                .collect();
            for (k, v) in &table {
                eprintln!("{k:6} dPPL {:6.2}% top1 {:.3}", v["delta_ppl_pct"].as_f64().unwrap_or(0.0), v["top1_vs_int8"].as_f64().unwrap_or(0.0));
            }
            json!({"domains": table, "seconds": start.elapsed().as_secs_f64()})
        }
        other => bail!("unknown mode {other}"),
    };
    println!("{report}");
    std::fs::write(out_path, serde_json::to_vec_pretty(&report)?)?;
    Ok(())
}
