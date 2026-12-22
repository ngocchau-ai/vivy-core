//! Step 3.0: measurement tool for speculative decoding. Nothing here is on the production path.
//!
//!   mtp_probe generate <prompts.json> <dir> [max_new]  greedy targets of all prompts in lockstep
//!                                                      (full FFN), tokens + final hidden states
//!   mtp_probe draft <dir>                              MTP drafts (chain depth 1..3) offline, for
//!                                                      every position of every target sequence
//!   mtp_probe cost <dir>                               time of a k-row verify step (resident FFN),
//!                                                      of one MTP draft and of a state snapshot

use anyhow::{bail, Context, Result};
use cautreo_core::dense_int8::Int8Index;
use cautreo_core::qwen38::{Qwen38Config, Qwen38Model, Qwen38State, WeightStore};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::Instant;

const MODEL: &str = concat!(env!("VIVY_MODEL_DIR"), "/vivy_30b/qwen3_8_27b/int8");
const SELECTION: &str = concat!(env!("VIVY_MODEL_DIR"), "/vivy_30b/qwen3_8_27b/meta/ffn_select_code15.json");
const STOP_IDS: [u32; 2] = [248_046, 248_044];
const DEPTH: usize = 3;

fn config() -> Result<Qwen38Config> {
    Qwen38Config::from_json_file(&Path::new(MODEL).join("metadata").join("config.json"))
}

fn argmax(v: &[f32]) -> Result<u32> {
    let mut best = (f32::NEG_INFINITY, 0u32);
    for (i, &x) in v.iter().enumerate() {
        if !x.is_finite() {
            bail!("non-finite logit");
        }
        if x > best.0 {
            best = (x, i as u32);
        }
    }
    Ok(best.1)
}

fn write_f32(path: &Path, v: &[f32]) -> Result<()> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    std::fs::write(path, bytes).with_context(|| format!("write {}", path.display()))
}

fn read_f32(path: &Path) -> Result<Vec<f32>> {
    let raw = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    Ok(raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
}

fn ids_of(v: &Value) -> Result<Vec<u32>> {
    v.as_array().context("token list")?.iter().map(|x| x.as_u64().map(|x| x as u32).context("token id")).collect()
}

// ------------------------------------------------------------------------------------ generate

struct Seq {
    id: String,
    category: String,
    tokens: Vec<u32>,
    prompt_len: usize,
    hidden: Vec<f32>,
    done: bool,
}

fn save(dir: &Path, seqs: &[Seq], steps: usize) -> Result<()> {
    let list: Vec<Value> = seqs
        .iter()
        .map(|s| json!({"id": s.id, "category": s.category, "prompt_len": s.prompt_len, "tokens": s.tokens, "done": s.done}))
        .collect();
    for (i, s) in seqs.iter().enumerate() {
        write_f32(&dir.join(format!("hidden_{i:02}.f32")), &s.hidden)?;
    }
    std::fs::write(dir.join("seqs.json"), serde_json::to_vec(&json!({"steps": steps, "seqs": list}))?)?;
    Ok(())
}

fn generate(prompts: &Path, dir: &Path, max_new: usize) -> Result<()> {
    std::fs::create_dir_all(dir)?;
    let cfg = config()?;
    let rows: Vec<Value> = serde_json::from_slice(&std::fs::read(prompts)?)?;
    let mut seqs = rows
        .iter()
        .map(|r| {
            let tokens = ids_of(&r["ids"])?;
            Ok(Seq { id: r["id"].as_str().context("id")?.into(), category: r["category"].as_str().context("category")?.into(), prompt_len: tokens.len(), tokens, hidden: Vec::new(), done: false })
        })
        .collect::<Result<Vec<_>>>()?;
    // VIVY_MODEL_DIR: another INT8 model directory (e.g. a compressed copy) for this generation
    let model_dir = std::env::var("VIVY_MODEL_DIR").unwrap_or_else(|_| MODEL.to_string());
    eprintln!("model {model_dir}");
    // VIVY_PACKED4=1: the engine's packed 4-bit weights, all of them pinned
    let packed = std::env::var_os("VIVY_PACKED4").is_some_and(|v| v == "1");
    let budget = if packed { 27usize << 29 } else { 8 << 30 };
    let mut model = Qwen38Model::open(Path::new(&model_dir), cfg.clone(), budget)?;
    if packed {
        model.store.pack4(true);
        eprintln!("weights packed to 4 bits");
    }
    // VIVY_LM_VOCAB=<json token ids>: score only those tokens
    if let Ok(path) = std::env::var("VIVY_LM_VOCAB") {
        let keep: Vec<u32> = serde_json::from_slice(&std::fs::read(path)?)?;
        model.restrict_vocab(&keep)?;
        eprintln!("lm_head restricted to {} tokens", keep.len());
    }
    // VIVY_SIM_BITS=4: generate with weights simulated at that width (quality measurement)
    if let Ok(bits) = std::env::var("VIVY_SIM_BITS") {
        if std::env::var_os("VIVY_SIM_PACKED").is_some() {
            model.store.simulate_packed(Some(bits.parse()?));
        } else {
            model.store.simulate_bits(Some(bits.parse()?));
        }
        eprintln!("simulating {bits}-bit weights (embedding stays INT8)");
    }
    let mut states: Vec<Qwen38State> = seqs.iter().map(|_| Qwen38State::new(&cfg)).collect();
    let start = Instant::now();
    for step in 0..max_new {
        let live: Vec<usize> = (0..seqs.len()).filter(|&i| !seqs[i].done).collect();
        if live.is_empty() {
            break;
        }
        // the whole prompt on the first step, then the last token of every live sequence
        let inputs: Vec<Vec<u32>> = live
            .iter()
            .map(|&i| if step == 0 { seqs[i].tokens.clone() } else { vec![seqs[i].tokens[seqs[i].tokens.len() - 1]] })
            .collect();
        let refs: Vec<&[u32]> = inputs.iter().map(Vec::as_slice).collect();
        let mut batch: Vec<Qwen38State> = live.iter().map(|&i| std::mem::take(&mut states[i])).collect();
        let hidden = model.hidden_batch(&refs, Some(&mut batch))?;
        for (&i, st) in live.iter().zip(batch) {
            states[i] = st;
        }
        let last: Vec<f32> = hidden.iter().flat_map(|h| h[h.len() - cfg.hidden..].to_vec()).collect();
        let logits = model.logits(&last)?;
        for ((&i, h), row) in live.iter().zip(&hidden).zip(logits.chunks_exact(cfg.vocab)) {
            seqs[i].hidden.extend_from_slice(h);
            let next = argmax(row)?;
            if STOP_IDS.contains(&next) {
                seqs[i].done = true;
                states[i] = Qwen38State::default();
            } else {
                seqs[i].tokens.push(next);
            }
        }
        if step % 8 == 7 || step + 1 == max_new {
            save(dir, &seqs, step + 1)?;
        }
        eprintln!("step {}/{max_new}: {} live, {:.0} s elapsed", step + 1, live.len(), start.elapsed().as_secs_f64());
    }
    save(dir, &seqs, max_new)
}

// ------------------------------------------------------------------------------------ MTP head

fn rms_norm(v: &mut [f32], w: &[f32], eps: f32) {
    let r = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32 + eps).sqrt();
    for (x, &wi) in v.iter_mut().zip(w) {
        *x *= r * (1.0 + wi);
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 16];
    let ((ac, ar), (bc, br)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..16 {
            lanes[i] += x[i] * y[i];
        }
    }
    lanes.iter().sum::<f32>() + ar.iter().zip(br).map(|(x, y)| x * y).sum::<f32>()
}

/// Keys (normalised, rotated) and values of consecutive positions.
#[derive(Default, Clone)]
struct Kv {
    k: Vec<f32>,
    v: Vec<f32>,
}

/// The one-layer MTP head: `fc(norm(embed), norm(hidden))`, one gated full-attention decoder layer,
/// final norm. Mirrors `transformers.modeling_layers.MtpLayer` with a `qwen3_5` decoder layer.
struct Mtp {
    store: WeightStore,
    cfg: Qwen38Config,
    hidden_first: bool,
}

const P: &str = "mtp.layers.0";

impl Mtp {
    fn open(hidden_first: bool) -> Result<Self> {
        Ok(Self { store: WeightStore::new(Int8Index::open(Path::new(MODEL))?, 4 << 30), cfg: config()?, hidden_first })
    }

    fn norm(&mut self, name: &str, rows: &mut [f32], len: usize) -> Result<()> {
        let w = self.store.vector(name, len)?;
        let eps = self.cfg.eps;
        rows.par_chunks_mut(len).for_each(|r| rms_norm(r, &w, eps));
        Ok(())
    }

    fn linear(&mut self, name: &str, inp: usize, xs: &[f32]) -> Result<Vec<f32>> {
        self.store.linear(name, inp)?.apply(xs)
    }

    /// Input of the decoder layer for `[n]` (embedding, previous hidden) pairs.
    fn project(&mut self, embeds: &[f32], hidden: &[f32]) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        let mut e = embeds.to_vec();
        let mut p = hidden.to_vec();
        self.norm("mtp.pre_fc_norm_embedding.weight", &mut e, h)?;
        self.norm("mtp.pre_fc_norm_hidden.weight", &mut p, h)?;
        let (first, second) = if self.hidden_first { (&p, &e) } else { (&e, &p) };
        let cat: Vec<f32> = first.chunks_exact(h).zip(second.chunks_exact(h)).flat_map(|(a, b)| a.iter().chain(b).copied()).collect();
        self.linear("mtp.fc", 2 * h, &cat)
    }

    fn rope(&self, v: &mut [f32], pos: usize) {
        let half = self.cfg.rot_dim / 2;
        for i in 0..half {
            let f = 1.0 / self.cfg.rope_theta.powf((2 * i) as f64 / self.cfg.rot_dim as f64);
            let (s, c) = (pos as f64 * f).sin_cos();
            let (s, c) = (s as f32, c as f32);
            let (x1, x2) = (v[i], v[i + half]);
            v[i] = x1 * c - x2 * s;
            v[i + half] = x2 * c + x1 * s;
        }
    }

    /// Decoder layer + final norm over `[n, hidden]` inputs. `positions[i]` is the position of row
    /// `i`; `history[i]` gives its attention context: how many rows of `base` it sees and its own
    /// extra entries (which already include itself). Returns outputs and each row's own K/V.
    fn layer(&mut self, x: &[f32], positions: &[usize], base: &Kv, visible: &[usize], extra: &[Kv]) -> Result<(Vec<f32>, Vec<Kv>)> {
        let (h, nh, nkv, hd, eps) = (self.cfg.hidden, self.cfg.heads, self.cfg.kv_heads, self.cfg.head_dim, self.cfg.eps);
        let n = positions.len();
        let mut res = x.to_vec();
        let mut a = x.to_vec();
        self.norm(&format!("{P}.input_layernorm.weight"), &mut a, h)?;
        let qfull = self.linear(&format!("{P}.self_attn.q_proj"), h, &a)?;
        let mut k = self.linear(&format!("{P}.self_attn.k_proj"), h, &a)?;
        let v = self.linear(&format!("{P}.self_attn.v_proj"), h, &a)?;
        let qnw = self.store.vector(&format!("{P}.self_attn.q_norm.weight"), hd)?;
        let knw = self.store.vector(&format!("{P}.self_attn.k_norm.weight"), hd)?;
        for (i, kh) in k.chunks_exact_mut(hd).enumerate() {
            rms_norm(kh, &knw, eps);
            self.rope(kh, positions[i / nkv]);
        }
        let row = nkv * hd;
        let own: Vec<Kv> = (0..n).map(|i| Kv { k: k[i * row..(i + 1) * row].to_vec(), v: v[i * row..(i + 1) * row].to_vec() }).collect();
        let rep = nh / nkv;
        let scale = 1.0 / (hd as f32).sqrt();
        let mut attn = vec![0f32; n * nh * hd];
        let this = &*self;
        attn.par_chunks_mut(hd).enumerate().for_each(|(idx, out)| {
            let (i, head) = (idx / nh, idx % nh);
            let at = idx * 2 * hd;
            let mut q = qfull[at..at + hd].to_vec();
            let gate = &qfull[at + hd..at + 2 * hd];
            rms_norm(&mut q, &qnw, eps);
            this.rope(&mut q, positions[i]);
            let kvh = head / rep;
            // context: `visible[i]` positions of `base`, then the row's own entries
            let seen = visible[i];
            let own_len = extra[i].k.len() / row;
            let slot = |s: usize| if s < seen { (&base.k, &base.v, s) } else { (&extra[i].k, &extra[i].v, s - seen) };
            let mut scores: Vec<f32> = (0..seen + own_len)
                .map(|s| {
                    let (keys, _, j) = slot(s);
                    let o = (j * nkv + kvh) * hd;
                    dot(&q, &keys[o..o + hd]) * scale
                })
                .collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            scores.iter_mut().for_each(|s| *s = (*s - max).exp());
            let denom: f32 = scores.iter().sum();
            for (s, &sc) in scores.iter().enumerate() {
                let (_, values, j) = slot(s);
                let o = (j * nkv + kvh) * hd;
                let w = sc / denom;
                for (out, &val) in out.iter_mut().zip(&values[o..o + hd]) {
                    *out += w * val;
                }
            }
            for (o, &g) in out.iter_mut().zip(gate) {
                *o *= 1.0 / (1.0 + (-g).exp());
            }
        });
        let o = self.linear(&format!("{P}.self_attn.o_proj"), nh * hd, &attn)?;
        res.iter_mut().zip(&o).for_each(|(r, &d)| *r += d);
        let mut m = res.clone();
        self.norm(&format!("{P}.post_attention_layernorm.weight"), &mut m, h)?;
        let mut g = self.linear(&format!("{P}.mlp.gate_proj"), h, &m)?;
        let u = self.linear(&format!("{P}.mlp.up_proj"), h, &m)?;
        g.iter_mut().zip(&u).for_each(|(a, &b)| *a = *a / (1.0 + (-*a).exp()) * b);
        let inter = g.len() / n;
        let d = self.linear(&format!("{P}.mlp.down_proj"), inter, &g)?;
        res.iter_mut().zip(&d).for_each(|(r, &v)| *r += v);
        self.norm("mtp.norm.weight", &mut res, h)?;
        Ok((res, own))
    }
}

/// Greedy token of each row of `[n, hidden]` through the shared head.
fn head_tokens(model: &mut Qwen38Model, rows: &[f32]) -> Result<Vec<u32>> {
    let (h, vocab) = (model.cfg.hidden, model.cfg.vocab);
    let mut out = Vec::with_capacity(rows.len() / h);
    for chunk in rows.chunks(32 * h) {
        for logits in model.logits(chunk)?.chunks_exact(vocab) {
            out.push(argmax(logits)?);
        }
    }
    Ok(out)
}

fn embeddings(model: &Qwen38Model, ids: &[u32]) -> Result<Vec<f32>> {
    let mut e = Vec::with_capacity(ids.len() * model.cfg.hidden);
    for &id in ids {
        e.extend(model.store.embedding_row(id, &model.cfg)?);
    }
    Ok(e)
}

/// Drafts for every start position q in `1..len-1`: input `(t_q, h_{q-1})` predicts `t_{q+1}`; the
/// chain feeds the drafted token and the head's own output back in. `result[d][q-1]`.
fn drafts(mtp: &mut Mtp, model: &mut Qwen38Model, tokens: &[u32], hidden: &[f32]) -> Result<(Vec<Vec<u32>>, Vec<f32>)> {
    let h = mtp.cfg.hidden;
    let n = (tokens.len() - 1).min(hidden.len() / h);
    // positions q = 1..=n use hidden[q - 1]
    let n = n.min(tokens.len() - 1);
    let embeds = embeddings(model, &tokens[1..=n])?;
    let x = mtp.project(&embeds, &hidden[..n * h])?;
    // the true history: row i is position i + 1 and sees rows 0..i plus itself
    let positions: Vec<usize> = (1..=n).collect();
    let own = {
        let mut a = x.clone();
        mtp.norm(&format!("{P}.input_layernorm.weight"), &mut a, h)?;
        let nkv = mtp.cfg.kv_heads;
        let hd = mtp.cfg.head_dim;
        let mut k = mtp.linear(&format!("{P}.self_attn.k_proj"), h, &a)?;
        let v = mtp.linear(&format!("{P}.self_attn.v_proj"), h, &a)?;
        let knw = mtp.store.vector(&format!("{P}.self_attn.k_norm.weight"), hd)?;
        for (i, kh) in k.chunks_exact_mut(hd).enumerate() {
            rms_norm(kh, &knw, mtp.cfg.eps);
            mtp.rope(kh, positions[i / nkv]);
        }
        Kv { k, v }
    };
    let row = mtp.cfg.kv_heads * mtp.cfg.head_dim;
    let visible: Vec<usize> = (0..n).collect();
    let selves: Vec<Kv> = (0..n).map(|i| Kv { k: own.k[i * row..(i + 1) * row].to_vec(), v: own.v[i * row..(i + 1) * row].to_vec() }).collect();
    let (mut out, _) = mtp.layer(&x, &positions, &own, &visible, &selves)?;
    let first_out = out.clone();
    let mut result = vec![head_tokens(model, &out)?];
    // chain: row q keeps the true history through q and appends its drafted entries
    let seen: Vec<usize> = (1..=n).collect();
    let mut extra: Vec<Kv> = vec![Kv::default(); n];
    for depth in 1..DEPTH {
        let embeds = embeddings(model, &result[depth - 1])?;
        let x = mtp.project(&embeds, &out)?;
        let positions: Vec<usize> = (1..=n).map(|q| q + depth).collect();
        // the row's own K/V must be in its context: compute it first, then attend
        let mut a = x.clone();
        mtp.norm(&format!("{P}.input_layernorm.weight"), &mut a, h)?;
        let mut k = mtp.linear(&format!("{P}.self_attn.k_proj"), h, &a)?;
        let v = mtp.linear(&format!("{P}.self_attn.v_proj"), h, &a)?;
        let hd = mtp.cfg.head_dim;
        let knw = mtp.store.vector(&format!("{P}.self_attn.k_norm.weight"), hd)?;
        for (i, kh) in k.chunks_exact_mut(hd).enumerate() {
            rms_norm(kh, &knw, mtp.cfg.eps);
            mtp.rope(kh, positions[i / mtp.cfg.kv_heads]);
        }
        for (i, e) in extra.iter_mut().enumerate() {
            e.k.extend_from_slice(&k[i * row..(i + 1) * row]);
            e.v.extend_from_slice(&v[i * row..(i + 1) * row]);
        }
        out = mtp.layer(&x, &positions, &own, &seen, &extra)?.0;
        result.push(head_tokens(model, &out)?);
    }
    Ok((result, first_out))
}

fn load_seqs(dir: &Path) -> Result<Vec<Value>> {
    let v: Value = serde_json::from_slice(&std::fs::read(dir.join("seqs.json"))?)?;
    Ok(v["seqs"].as_array().context("seqs")?.clone())
}

fn draft(dir: &Path) -> Result<()> {
    let cfg = config()?;
    let seqs = load_seqs(dir)?;
    let mut model = Qwen38Model::open(Path::new(MODEL), cfg.clone(), 3 << 30)?;
    // which half of the projection input comes first is not written in the config: measure both on
    // the first sequences and keep the one that predicts
    let mut score = [0usize; 2];
    for (order, hidden_first) in [false, true].into_iter().enumerate() {
        let mut mtp = Mtp::open(hidden_first)?;
        for (i, s) in seqs.iter().enumerate().take(2) {
            let tokens = ids_of(&s["tokens"])?;
            let hidden = read_f32(&dir.join(format!("hidden_{i:02}.f32")))?;
            let (d, _) = drafts(&mut mtp, &mut model, &tokens, &hidden)?;
            score[order] += d[0].iter().enumerate().filter(|(q, &t)| tokens.get(q + 2) == Some(&t)).count();
        }
    }
    eprintln!("depth-1 hits on two sequences: embed first {}, hidden first {}", score[0], score[1]);
    let hidden_first = score[1] > score[0];
    let mut mtp = Mtp::open(hidden_first)?;
    let mut all = Vec::new();
    let start = Instant::now();
    for (i, s) in seqs.iter().enumerate() {
        let tokens = ids_of(&s["tokens"])?;
        let hidden = read_f32(&dir.join(format!("hidden_{i:02}.f32")))?;
        let (d, first_out) = drafts(&mut mtp, &mut model, &tokens, &hidden)?;
        if i == 0 {
            // for the check against the BF16 reference
            write_f32(&dir.join("mtp_out_00.f32"), &first_out)?;
            write_f32(&dir.join("mtp_embeds_00.f32"), &embeddings(&model, &tokens[1..=first_out.len() / cfg.hidden])?)?;
        }
        all.push(json!({"id": s["id"], "drafts": d}));
        eprintln!("drafts {}/{} ({:.0} s)", i + 1, seqs.len(), start.elapsed().as_secs_f64());
    }
    std::fs::write(dir.join("drafts.json"), serde_json::to_vec(&json!({"hidden_first": hidden_first, "order_hits": score, "seqs": all}))?)?;
    Ok(())
}

// ------------------------------------------------------------------------------------ cost

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn cost(dir: &Path) -> Result<()> {
    let cfg = config()?;
    let seqs = load_seqs(dir)?;
    let tokens = ids_of(&seqs[0]["tokens"])?;
    // VIVY_PACKED4=1: cost on the full packed 4-bit model instead of the resident FFN slice
    let packed = std::env::var_os("VIVY_PACKED4").is_some_and(|v| v == "1");
    let mut model = Qwen38Model::open(Path::new(MODEL), cfg.clone(), if packed { 27 << 29 } else { 12 << 30 })?;
    if packed {
        model.store.pack4(true);
        if let Ok(path) = std::env::var("VIVY_LM_VOCAB") {
            let keep: Vec<u32> = serde_json::from_slice(&std::fs::read(path)?)?;
            model.restrict_vocab(&keep)?;
        }
    } else {
        let sel: Value = serde_json::from_slice(&std::fs::read(SELECTION)?)?;
        let layers: Vec<Vec<u32>> = serde_json::from_value(sel["layers"].clone())?;
        model.store.load_resident_ffn(&cfg, &layers)?;
    }
    let mut st = Qwen38State::new(&cfg);
    model.forward(&tokens[..64.min(tokens.len())], &mut st, 1)?;
    model.forward(&tokens[..1], &mut st, 1)?;
    let mut verify = Vec::new();
    let snapshot_ms = median((0..9).map(|_| {
        let t = Instant::now();
        std::hint::black_box(st.clone());
        t.elapsed().as_secs_f64() * 1e3
    }).collect());
    for rows in [1usize, 2, 3, 4, 6, 1] {
        let ids: Vec<u32> = (0..rows).map(|i| tokens[(i + 3) % tokens.len()]).collect();
        let mut times = Vec::new();
        for _ in 0..12 {
            let mut s = st.clone();
            let t = Instant::now();
            std::hint::black_box(model.forward(&ids, &mut s, rows)?);
            times.push(t.elapsed().as_secs_f64() * 1e3);
        }
        let ms = median(times);
        eprintln!("verify {rows} rows: {ms:.1} ms");
        verify.push(json!({"rows": rows, "median_ms": ms}));
    }
    // one MTP draft step with 64 positions of history, layer and shared head separately
    let mut mtp = Mtp::open(false)?;
    let h = cfg.hidden;
    let embeds = embeddings(&model, &tokens[..1])?;
    let hidden = read_f32(&dir.join("hidden_00.f32"))?;
    let kv_row = cfg.kv_heads * cfg.head_dim;
    let base = Kv { k: vec![0.01; 64 * kv_row], v: vec![0.01; 64 * kv_row] };
    let me = Kv { k: vec![0.01; kv_row], v: vec![0.01; kv_row] };
    let (mut layer_ms, mut head_ms) = (Vec::new(), Vec::new());
    for _ in 0..12 {
        let t = Instant::now();
        let x = mtp.project(&embeds, &hidden[..h])?;
        let (out, _) = mtp.layer(&x, &[65], &base, &[64], std::slice::from_ref(&me))?;
        layer_ms.push(t.elapsed().as_secs_f64() * 1e3);
        let t = Instant::now();
        head_tokens(&mut model, &out)?;
        head_ms.push(t.elapsed().as_secs_f64() * 1e3);
    }
    let report = json!({"verify": verify, "state_snapshot_ms": snapshot_ms, "mtp_layer_ms": median(layer_ms), "mtp_head_ms": median(head_ms), "config": if packed { "packed 4-bit, all weights in RAM" } else { "resident-ffn code15, 12 GB cache" }});
    println!("{report}");
    std::fs::write(dir.join("cost.json"), serde_json::to_vec(&report)?)?;
    Ok(())
}

// ------------------------------------------------------------------------------------ replay

/// The engine drafter, fed token by token with the recorded history, against the drafts computed in
/// one batch by `draft`.
fn replay(dir: &Path) -> Result<()> {
    use cautreo_core::qwen38_mtp::MtpDrafter;
    use cautreo_core::qwen38_spec::Drafter;
    let cfg = config()?;
    let seqs = load_seqs(dir)?;
    let all: Value = serde_json::from_slice(&std::fs::read(dir.join("drafts.json"))?)?;
    let mut model = Qwen38Model::open(Path::new(MODEL), cfg.clone(), 3 << 30)?;
    let (mut checked, mut differing) = (0usize, 0usize);
    for i in [0usize, 10] {
        let tokens = ids_of(&seqs[i]["tokens"])?;
        let hidden = read_f32(&dir.join(format!("hidden_{i:02}.f32")))?;
        let want: Vec<Vec<u32>> = serde_json::from_value(all["seqs"][i]["drafts"].clone())?;
        let mut drafter = MtpDrafter::open(Path::new(MODEL), cfg.clone(), 4 << 30)?;
        for q in 1..=want[0].len().min(40) {
            let prev = &hidden[(q - 1) * cfg.hidden..q * cfg.hidden];
            let got = drafter.draft(&mut model, &tokens[..=q], prev, DEPTH)?;
            for (d, &g) in got.iter().enumerate() {
                checked += 1;
                differing += usize::from(g != want[d][q - 1]);
            }
        }
        eprintln!("sequence {i}: {checked} drafts checked, {differing} differ");
    }
    println!("{}", json!({"checked": checked, "differing": differing}));
    if differing != 0 {
        bail!("the incremental drafter disagrees with the batch drafts");
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.iter().map(String::as_str).collect::<Vec<_>>().as_slice() {
        ["generate", prompts, dir] => generate(&PathBuf::from(prompts), &PathBuf::from(dir), 128),
        ["generate", prompts, dir, n] => generate(&PathBuf::from(prompts), &PathBuf::from(dir), n.parse()?),
        ["draft", dir] => draft(&PathBuf::from(dir)),
        ["cost", dir] => cost(&PathBuf::from(dir)),
        ["replay", dir] => replay(&PathBuf::from(dir)),
        _ => bail!("usage: mtp_probe generate <prompts.json> <dir> [max_new] | draft <dir> | cost <dir>"),
    }
}
