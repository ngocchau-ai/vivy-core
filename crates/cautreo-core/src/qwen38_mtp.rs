//! The one-layer MTP head of Qwen3.8-27B as a [`Drafter`], run token by token:
//! `fc(norm(embed), norm(previous hidden))`, one gated full-attention layer, final norm, shared
//! `lm_head`. Mirrors `transformers.modeling_layers.MtpLayer`; the chain feeds its own output back.

use crate::dense_int8::Int8Index;
use crate::qwen38::{dot, rms_norm, Qwen38Config, Qwen38Model, WeightStore};
use crate::qwen38_spec::{argmax, Drafter};
use anyhow::{bail, Result};
use rayon::prelude::*;
use std::path::Path;

const P: &str = "mtp.layers.0";

/// Normalised and rotated keys, and values, of consecutive positions.
#[derive(Default)]
struct Kv {
    k: Vec<f32>,
    v: Vec<f32>,
}

/// What the drafter has recorded about one sequence.
#[derive(Default)]
pub struct MtpState {
    kv: Kv,
    recorded: usize,
}

pub struct MtpDrafter {
    store: WeightStore,
    cfg: Qwen38Config,
    /// Positions `1..=recorded` (position 0 has no previous hidden row).
    kv: Kv,
    recorded: usize,
}

impl MtpDrafter {
    /// `root` holds the INT8 model with its `mtp.*` weights; up to `cache_bytes` of them stay in RAM.
    pub fn open(root: &Path, cfg: Qwen38Config, cache_bytes: usize) -> Result<Self> {
        Ok(Self { store: WeightStore::new(Int8Index::open(root)?, cache_bytes), cfg, kv: Kv::default(), recorded: 0 })
    }

    /// Exchange the recorded sequence with `st`, so that one set of weights serves several streams.
    pub fn swap_state(&mut self, st: &mut MtpState) {
        std::mem::swap(&mut self.kv, &mut st.kv);
        std::mem::swap(&mut self.recorded, &mut st.recorded);
    }

    fn norm(&mut self, name: &str, rows: &mut [f32], len: usize) -> Result<()> {
        let w = self.store.vector(name, len)?;
        let eps = self.cfg.eps;
        rows.chunks_mut(len).for_each(|r| rms_norm(r, &w, eps));
        Ok(())
    }

    fn linear(&mut self, name: &str, inp: usize, xs: &[f32]) -> Result<Vec<f32>> {
        self.store.linear(name, inp)?.apply(xs)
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

    /// Decoder inputs `[n, hidden]` for `n` (token, previous hidden) pairs.
    fn project(&mut self, model: &Qwen38Model, tokens: &[u32], prev_hidden: &[f32]) -> Result<Vec<f32>> {
        let h = self.cfg.hidden;
        if prev_hidden.len() != tokens.len() * h {
            bail!("mtp: one previous hidden row per token");
        }
        let mut e = Vec::with_capacity(tokens.len() * h);
        for &id in tokens {
            e.extend(model.store.embedding_row(id, &self.cfg)?);
        }
        let mut p = prev_hidden.to_vec();
        self.norm("mtp.pre_fc_norm_embedding.weight", &mut e, h)?;
        self.norm("mtp.pre_fc_norm_hidden.weight", &mut p, h)?;
        let cat: Vec<f32> = e.chunks_exact(h).zip(p.chunks_exact(h)).flat_map(|(a, b)| a.iter().chain(b).copied()).collect();
        self.linear("mtp.fc", 2 * h, &cat)
    }

    /// Append the keys and values of the inputs `x`, at positions `first..`.
    fn append(&mut self, x: &[f32], first: usize) -> Result<()> {
        let (h, nkv, hd, eps) = (self.cfg.hidden, self.cfg.kv_heads, self.cfg.head_dim, self.cfg.eps);
        let mut a = x.to_vec();
        self.norm(&format!("{P}.input_layernorm.weight"), &mut a, h)?;
        let mut k = self.linear(&format!("{P}.self_attn.k_proj"), h, &a)?;
        let v = self.linear(&format!("{P}.self_attn.v_proj"), h, &a)?;
        let knw = self.store.vector(&format!("{P}.self_attn.k_norm.weight"), hd)?;
        for (i, kh) in k.chunks_exact_mut(hd).enumerate() {
            rms_norm(kh, &knw, eps);
            self.rope(kh, first + i / nkv);
        }
        self.kv.k.extend(k);
        self.kv.v.extend(v);
        Ok(())
    }

    /// Rest of the layer for the single input `x` at position `pos`, whose own keys and values are
    /// the last ones appended.
    fn attend(&mut self, x: &[f32], pos: usize) -> Result<Vec<f32>> {
        let (h, nh, nkv, hd, eps) = (self.cfg.hidden, self.cfg.heads, self.cfg.kv_heads, self.cfg.head_dim, self.cfg.eps);
        let mut a = x.to_vec();
        self.norm(&format!("{P}.input_layernorm.weight"), &mut a, h)?;
        let qfull = self.linear(&format!("{P}.self_attn.q_proj"), h, &a)?;
        let qnw = self.store.vector(&format!("{P}.self_attn.q_norm.weight"), hd)?;
        let (rep, scale, row) = (nh / nkv, 1.0 / (hd as f32).sqrt(), nkv * hd);
        let seen = self.kv.k.len() / row;
        let mut attn = vec![0f32; nh * hd];
        let this = &*self;
        attn.par_chunks_mut(hd).enumerate().for_each(|(head, out)| {
            let at = head * 2 * hd;
            let mut q = qfull[at..at + hd].to_vec();
            let gate = &qfull[at + hd..at + 2 * hd];
            rms_norm(&mut q, &qnw, eps);
            this.rope(&mut q, pos);
            let kvh = head / rep;
            let slot = |s: usize| (s * nkv + kvh) * hd;
            let mut scores: Vec<f32> = (0..seen).map(|s| dot(&q, &this.kv.k[slot(s)..slot(s) + hd]) * scale).collect();
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            scores.iter_mut().for_each(|s| *s = (*s - max).exp());
            let denom: f32 = scores.iter().sum();
            for (s, &sc) in scores.iter().enumerate() {
                let w = sc / denom;
                for (o, &v) in out.iter_mut().zip(&this.kv.v[slot(s)..slot(s) + hd]) {
                    *o += w * v;
                }
            }
            for (o, &g) in out.iter_mut().zip(gate) {
                *o *= 1.0 / (1.0 + (-g).exp());
            }
        });
        let o = self.linear(&format!("{P}.self_attn.o_proj"), nh * hd, &attn)?;
        let mut res: Vec<f32> = x.iter().zip(&o).map(|(&r, &d)| r + d).collect();
        let mut m = res.clone();
        self.norm(&format!("{P}.post_attention_layernorm.weight"), &mut m, h)?;
        let mut g = self.linear(&format!("{P}.mlp.gate_proj"), h, &m)?;
        let u = self.linear(&format!("{P}.mlp.up_proj"), h, &m)?;
        g.iter_mut().zip(&u).for_each(|(a, &b)| *a = *a / (1.0 + (-*a).exp()) * b);
        let inter = g.len();
        let d = self.linear(&format!("{P}.mlp.down_proj"), inter, &g)?;
        res.iter_mut().zip(&d).for_each(|(r, &v)| *r += v);
        self.norm("mtp.norm.weight", &mut res, h)?;
        Ok(res)
    }
}

impl Drafter for MtpDrafter {
    fn observe(&mut self, model: &mut Qwen38Model, first: usize, tokens: &[u32], prev_hidden: &[f32]) -> Result<()> {
        if first != self.recorded + 1 {
            bail!("mtp: position {first} after {}", self.recorded);
        }
        let x = self.project(model, tokens, prev_hidden)?;
        self.append(&x, first)?;
        self.recorded += tokens.len();
        Ok(())
    }

    fn draft(&mut self, model: &mut Qwen38Model, history: &[u32], prev_hidden: &[f32], want: usize) -> Result<Vec<u32>> {
        let Some((&last, before)) = history.split_last() else { bail!("mtp: empty history") };
        let at = before.len();
        if at != self.recorded + 1 {
            bail!("mtp: drafting at {at} after {}", self.recorded);
        }
        let mut x = self.project(model, &[last], prev_hidden)?;
        self.append(&x, at)?;
        self.recorded = at;
        let row = self.cfg.kv_heads * self.cfg.head_dim;
        let committed = self.kv.k.len();
        let mut guesses = Vec::with_capacity(want);
        for depth in 0..want {
            if depth > 0 {
                self.append(&x, at + depth)?;
            }
            let out = self.attend(&x, at + depth)?;
            let guess = argmax(&model.logits(&out)?)?;
            guesses.push(guess);
            if depth + 1 < want {
                x = self.project(model, &[guess], &out)?;
            }
        }
        // keys and values of guessed positions are temporary
        debug_assert_eq!(committed, at * row);
        self.kv.k.truncate(committed);
        self.kv.v.truncate(committed);
        Ok(guesses)
    }
}
