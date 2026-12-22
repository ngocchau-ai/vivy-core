//! Native Cautreo forward path for Qwen3.8-27B (`qwen3_5` text model): Gated DeltaNet and gated
//! full-attention layers, SwiGLU MLP, INT8 group-128 weights read on demand with a pinned RAM cache,
//! KV / recurrent state for incremental decoding. Mirrors `transformers` `Qwen3_5ForCausalLM`.

use crate::dense_int8::packed4::{gemm_packed4_many, Packed4};
use crate::dense_int8::packed_mixed::{gemm_mixed_many, PackedMixed};
use crate::dense_int8::{f16_to_f32, gemm_i8_group128, gemm_i8_group128_many, gemm_segmented_i8, Int8Index, GROUP};
use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

/// Text-model dimensions, read from `config.json` (`text_config`).
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen38Config {
    pub vocab: usize,
    pub hidden: usize,
    pub layers: usize,
    /// `true` for a gated full-attention layer, `false` for Gated DeltaNet.
    pub full_attention: Vec<bool>,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rot_dim: usize,
    pub rope_theta: f64,
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub conv_kernel: usize,
    pub eps: f32,
}

impl Qwen38Config {
    /// Values of the released Qwen3.8-27B `config.json`.
    pub fn qwen38_27b() -> Self {
        Self {
            vocab: 248_320,
            hidden: 5120,
            layers: 64,
            full_attention: (0..64).map(|i| i % 4 == 3).collect(),
            heads: 24,
            kv_heads: 4,
            head_dim: 256,
            rot_dim: 64,
            rope_theta: 10_000_000.0,
            k_heads: 16,
            v_heads: 48,
            k_dim: 128,
            v_dim: 128,
            conv_kernel: 4,
            eps: 1e-6,
        }
    }

    pub fn from_json_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
        let root: Value = serde_json::from_str(&text).context("parse config.json")?;
        let t = if root["text_config"].is_object() { &root["text_config"] } else { &root };
        let int = |k: &str| -> Result<usize> {
            t[k].as_u64().map(|v| v as usize).ok_or_else(|| anyhow!("config: missing integer {k}"))
        };
        let rope = if t["rope_parameters"].is_object() { &t["rope_parameters"] } else { &t["rope_scaling"] };
        let float = |k: &str| -> Result<f64> {
            rope[k].as_f64().or_else(|| t[k].as_f64()).ok_or_else(|| anyhow!("config: missing {k}"))
        };
        let layers = int("num_hidden_layers")?;
        let full_attention = t["layer_types"]
            .as_array()
            .ok_or_else(|| anyhow!("config: missing layer_types"))?
            .iter()
            .map(|v| match v.as_str() {
                Some("full_attention") => Ok(true),
                Some("linear_attention") => Ok(false),
                other => Err(anyhow!("config: unsupported layer type {other:?}")),
            })
            .collect::<Result<Vec<_>>>()?;
        if full_attention.len() != layers {
            bail!("config: layer_types length != num_hidden_layers");
        }
        let head_dim = int("head_dim")?;
        Ok(Self {
            vocab: int("vocab_size")?,
            hidden: int("hidden_size")?,
            layers,
            full_attention,
            heads: int("num_attention_heads")?,
            kv_heads: int("num_key_value_heads")?,
            head_dim,
            rot_dim: (head_dim as f64 * float("partial_rotary_factor")?) as usize,
            rope_theta: float("rope_theta")?,
            k_heads: int("linear_num_key_heads")?,
            v_heads: int("linear_num_value_heads")?,
            k_dim: int("linear_key_head_dim")?,
            v_dim: int("linear_value_head_dim")?,
            conv_kernel: int("linear_conv_kernel_dim")?,
            eps: t["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32,
        })
    }
}

/// One linear layer, either INT8 group-128 or dense (BF16 on disk, f32 in memory).
pub enum Linear {
    Int8 { q: Vec<i8>, s: Vec<f32>, out: usize, inp: usize },
    Dense { w: Vec<f32>, out: usize, inp: usize },
    /// Selected input columns of an INT8 group-128 matrix: runs of `len` columns that share the
    /// original scale `s[row * runs.len() + run]`. Exact, no requantization.
    Segmented { q: Vec<i8>, s: Vec<f32>, runs: Vec<usize>, out: usize, inp: usize },
    /// Packed 4-bit group-128 weights (`WeightStore::pack4`).
    Packed4(Packed4),
    /// Mixed 2/4/8-bit packed group-128 weights, exact for NPS tier layouts (`WeightStore::pack_mixed`).
    Mixed(PackedMixed),
}

impl Linear {
    fn dims(&self) -> (usize, usize) {
        match self {
            Linear::Int8 { out, inp, .. } | Linear::Dense { out, inp, .. } | Linear::Segmented { out, inp, .. } => {
                (*out, *inp)
            }
            Linear::Packed4(m) => (m.out_dim(), m.in_dim()),
            Linear::Mixed(m) => (m.out_dim(), m.in_dim()),
        }
    }

    pub fn out_dim(&self) -> usize {
        self.dims().0
    }

    fn bytes(&self) -> usize {
        match self {
            Linear::Int8 { q, s, .. } => q.len() + 4 * s.len(),
            Linear::Dense { w, .. } => 4 * w.len(),
            Linear::Segmented { q, s, .. } => q.len() + 4 * s.len(),
            Linear::Packed4(m) => m.bytes(),
            Linear::Mixed(m) => m.bytes(),
        }
    }

    /// `xs` is `[tl, inp]`; returns `[tl, out]`.
    pub fn apply(&self, xs: &[f32]) -> Result<Vec<f32>> {
        let (out, inp) = self.dims();
        if xs.is_empty() || !xs.len().is_multiple_of(inp) {
            bail!("linear input len {} is not a multiple of {inp}", xs.len());
        }
        if let Linear::Packed4(m) = self {
            return gemm_packed4_many(&[m], xs).pop().context("packed result");
        }
        if let Linear::Mixed(m) = self {
            return gemm_mixed_many(&[m], xs).pop().context("mixed result");
        }
        let mut y = vec![0f32; xs.len() / inp * out];
        match self {
            Linear::Packed4(_) | Linear::Mixed(_) => unreachable!("returned above"),
            Linear::Int8 { q, s, .. } => gemm_i8_group128(q, s, out, inp, xs, &mut y),
            Linear::Segmented { q, s, runs, .. } => gemm_segmented_i8(q, s, runs, out, inp, xs, &mut y),
            Linear::Dense { w, .. } => {
                for (x, yt) in xs.chunks_exact(inp).zip(y.chunks_exact_mut(out)) {
                    yt.par_iter_mut().with_min_len(16).enumerate().for_each(|(r, v)| {
                        *v = dot(&w[r * inp..(r + 1) * inp], x);
                    });
                }
            }
        }
        Ok(y)
    }
}

/// Several linears over the same activations. INT8 ones share one parallel loop.
fn apply_many<const N: usize>(linears: [&Linear; N], xs: &[f32]) -> Result<[Vec<f32>; N]> {
    let inp = linears[0].dims().1;
    let int8: Vec<(&[i8], &[f32], usize)> = linears
        .iter()
        .filter_map(|l| match l {
            Linear::Int8 { q, s, out, inp: width } if *width == inp => Some((q.as_slice(), s.as_slice(), *out)),
            _ => None,
        })
        .collect();
    let packed: Vec<&Packed4> = linears
        .iter()
        .filter_map(|l| match l {
            Linear::Packed4(m) if m.in_dim() == inp => Some(m),
            _ => None,
        })
        .collect();
    let mixed: Vec<&PackedMixed> = linears
        .iter()
        .filter_map(|l| match l {
            Linear::Mixed(m) if m.in_dim() == inp => Some(m),
            _ => None,
        })
        .collect();
    let whole = !xs.is_empty() && xs.len().is_multiple_of(inp);
    let results = if int8.len() == N && whole {
        gemm_i8_group128_many(&int8, inp, xs)
    } else if packed.len() == N && whole {
        gemm_packed4_many(&packed, xs)
    } else if mixed.len() == N && whole {
        gemm_mixed_many(&mixed, xs)
    } else {
        linears.iter().map(|l| l.apply(xs)).collect::<Result<Vec<_>>>()?
    };
    results.try_into().map_err(|_| anyhow!("apply_many: result count"))
}

/// Re-quantize every group of 128 to `bits` bits with an integer step, so the result is still an
/// exact INT8 matrix: a simulation of a `bits`-bit format for quality measurements.
pub fn simulate_group_bits(q: &mut [i8], bits: u32) {
    let levels = (1i32 << (bits - 1)) - 1;
    q.par_chunks_mut(GROUP).for_each(|g| {
        let max = g.iter().map(|&v| i32::from(v).abs()).max().unwrap_or(0);
        let step = (max + levels - 1) / levels;
        if step <= 1 {
            return;
        }
        for v in g.iter_mut() {
            let n = (f64::from(*v) / f64::from(step)).round() as i32;
            *v = (n.clamp(-levels, levels) * step).clamp(-127, 127) as i8;
        }
    });
}

/// Round every group of 128 to the levels a packed `bits`-bit format would store (`n * max / L`,
/// `n` in `-L..=L`) and express them exactly as INT8 values with an adjusted group scale.
pub fn simulate_packed_format(q: &mut [i8], s: &mut [f32], bits: u32) {
    let levels = (1i32 << (bits - 1)) - 1;
    let unit = 127 / levels;
    q.par_chunks_mut(GROUP).zip(s.par_iter_mut()).for_each(|(g, scale)| {
        let max = g.iter().map(|&v| i32::from(v).abs()).max().unwrap_or(0);
        if max == 0 {
            return;
        }
        let step = max as f32 / levels as f32;
        for v in g.iter_mut() {
            let n = ((f32::from(*v) / step).round() as i32).clamp(-levels, levels);
            *v = (n * unit) as i8;
        }
        *scale *= step / unit as f32;
    });
}

/// On-demand weight reader. Tensors stay pinned in RAM until `budget` bytes are used; the rest are
/// re-read from disk on every use. Pin-first rather than LRU: decoding walks the layers cyclically.
pub struct WeightStore {
    idx: Int8Index,
    budget: usize,
    used: usize,
    linears: HashMap<String, Arc<Linear>>,
    vectors: HashMap<String, Arc<Vec<f32>>>,
    /// Weights over budget, kept until `release_unpinned`.
    held: HashMap<String, Arc<Linear>>,
    /// Per-layer FFN slice kept in RAM; empty when the full FFN is in use.
    resident: Vec<Arc<ResidentMlp>>,
    /// Summed `|silu(gate x) * up x|` per layer and channel while profiling.
    profile: Option<Vec<Vec<f64>>>,
    /// Matrices replacing the stored ones (ablation measurements); empty in normal use.
    overrides: HashMap<String, Arc<Linear>>,
    /// Weight bytes handed out per tensor kind while counting; `None` in normal use.
    byte_log: Option<std::collections::BTreeMap<String, u64>>,
    /// Bits to simulate on every INT8 matrix as it is loaded; `None` in normal use.
    sim_bits: Option<u32>,
    /// With `sim_bits`: simulate the packed format (adjusting scales) instead of integer steps.
    sim_packed: bool,
    /// Hold group-128 INT8 matrices as packed 4-bit; off in normal use.
    pack4: bool,
    pack_mixed: bool,
    load_secs: f64,
    loaded: u64,
}

impl WeightStore {
    pub fn new(idx: Int8Index, budget: usize) -> Self {
        Self { idx, budget, used: 0, linears: HashMap::new(), vectors: HashMap::new(), held: HashMap::new(), resident: Vec::new(), profile: None, overrides: HashMap::new(), byte_log: None, sim_bits: None, sim_packed: false, pack4: false, pack_mixed: false, load_secs: 0.0, loaded: 0 }
    }

    pub fn cached_bytes(&self) -> usize {
        self.used
    }

    /// Load, per layer, only the listed FFN channels (rows of gate/up, columns of down). The MLP then
    /// treats every other channel as frozen (zero) until [`WeightStore::thaw`].
    pub fn load_resident_ffn(&mut self, cfg: &Qwen38Config, channels: &[Vec<u32>]) -> Result<()> {
        if channels.len() != cfg.layers {
            bail!("selection has {} layers, model has {}", channels.len(), cfg.layers);
        }
        let mut resident = Vec::with_capacity(cfg.layers);
        for (layer, chosen) in channels.iter().enumerate() {
            let mut chosen: Vec<usize> = chosen.iter().map(|&c| c as usize).collect();
            chosen.sort_unstable();
            if chosen.is_empty() || chosen.windows(2).any(|w| w[0] == w[1]) {
                bail!("layer {layer}: empty or duplicated channel selection");
            }
            let mlp = ResidentMlp::load(&self.idx, cfg, layer, &chosen)?;
            self.used += mlp.gate.bytes() + mlp.up.bytes() + mlp.down.bytes();
            resident.push(Arc::new(mlp));
        }
        self.resident = resident;
        Ok(())
    }

    /// Drop the resident slices: the MLP reads the full weights again.
    pub fn thaw(&mut self) {
        for mlp in self.resident.drain(..) {
            self.used -= mlp.gate.bytes() + mlp.up.bytes() + mlp.down.bytes();
        }
    }

    pub fn start_profile(&mut self, cfg: &Qwen38Config) {
        self.profile = Some(vec![Vec::new(); cfg.layers]);
    }

    pub fn take_profile(&mut self) -> Option<Vec<Vec<f64>>> {
        self.profile.take()
    }

    /// Use `linear` instead of the stored matrix `base` until [`WeightStore::clear_overrides`].
    pub fn override_linear(&mut self, base: &str, linear: Linear) {
        self.overrides.insert(base.to_string(), Arc::new(linear));
    }

    pub fn clear_overrides(&mut self) {
        self.overrides.clear();
    }

    /// Simulate a lower-bit weight format on matrices loaded from now on (measurements only).
    pub fn simulate_bits(&mut self, bits: Option<u32>) {
        self.sim_bits = bits;
    }

    /// Like [`WeightStore::simulate_bits`], with the values a packed format would hold.
    pub fn simulate_packed(&mut self, bits: Option<u32>) {
        self.sim_bits = bits;
        self.sim_packed = bits.is_some();
    }

    /// Hold group-128 INT8 matrices loaded from now on as packed 4-bit; off by default.
    pub fn pack4(&mut self, on: bool) {
        self.pack4 = on;
    }

    /// Hold group-128 INT8 matrices loaded from now on in the exact mixed 2/4/8-bit format (each
    /// group in the narrowest width that represents its INT8 values); off by default.
    pub fn pack_mixed(&mut self, on: bool) {
        self.pack_mixed = on;
    }

    /// Start (or stop) counting the weight bytes of every matrix use.
    pub fn count_bytes(&mut self, on: bool) {
        self.byte_log = on.then(Default::default);
    }

    /// `(tensor kind, bytes)` counted since the last call.
    pub fn take_byte_log(&mut self) -> Vec<(String, u64)> {
        self.byte_log.as_mut().map(|log| std::mem::take(log).into_iter().collect()).unwrap_or_default()
    }

    fn count(&mut self, base: &str, bytes: usize) {
        if let Some(log) = self.byte_log.as_mut() {
            // "…layers.7.mlp.gate_proj" and "lm_head" -> "mlp.gate_proj", "lm_head"
            let mut parts: Vec<&str> = base.rsplit('.').take(2).collect();
            parts.reverse();
            *log.entry(parts.join(".")).or_default() += bytes as u64;
        }
    }

    /// Drop the weights that did not fit the pinned budget.
    pub fn release_unpinned(&mut self) {
        self.held.clear();
    }

    /// Seconds spent reading linear weights from disk, and bytes read, since the store was created.
    pub fn load_stats(&self) -> (f64, u64) {
        (self.load_secs, self.loaded)
    }

    /// Linear `base` (name without `.weight`) with input width `inp`.
    pub fn linear(&mut self, base: &str, inp: usize) -> Result<Arc<Linear>> {
        if let Some(l) = self.overrides.get(base).or_else(|| self.linears.get(base)).or_else(|| self.held.get(base)) {
            let l = l.clone();
            self.count(base, l.bytes());
            return Ok(l);
        }
        let start = Instant::now();
        let qname = format!("{base}.qweight");
        let lin = if self.idx.contains(&qname) {
            let shape = self.idx.get(&qname)?.shape.clone();
            if shape.len() != 2 || shape[1] != inp || !inp.is_multiple_of(GROUP) {
                bail!("{base}: unexpected INT8 shape {shape:?}, input {inp}");
            }
            let mut q = self.idx.read_i8(&qname)?;
            let mut s = self.idx.read_f16_f32(&format!("{base}.scale"))?;
            match self.sim_bits {
                Some(bits) if self.sim_packed && s.len() * GROUP == q.len() => simulate_packed_format(&mut q, &mut s, bits),
                Some(bits) => simulate_group_bits(&mut q, bits),
                None => {}
            }
            if q.len() != shape[0] * inp || s.len() != shape[0] * (inp / GROUP) {
                bail!("{base}: inconsistent INT8 sizes");
            }
            if self.pack4 && s.len() * GROUP == q.len() {
                Linear::Packed4(Packed4::pack(&q, &s, shape[0], inp))
            } else if self.pack_mixed && s.len() * GROUP == q.len() {
                Linear::Mixed(PackedMixed::pack(&q, &s, shape[0], inp))
            } else {
                Linear::Int8 { q, s, out: shape[0], inp }
            }
        } else {
            let w = self.idx.read_bf16_f32(&format!("{base}.weight"))?;
            if !w.len().is_multiple_of(inp) {
                bail!("{base}: weight size not divisible by {inp}");
            }
            let out = w.len() / inp;
            Linear::Dense { w, out, inp }
        };
        self.load_secs += start.elapsed().as_secs_f64();
        self.loaded += lin.bytes() as u64;
        self.count(base, lin.bytes());
        let lin = Arc::new(lin);
        if self.used + lin.bytes() <= self.budget {
            self.used += lin.bytes();
            self.linears.insert(base.to_string(), lin.clone());
        } else {
            self.held.insert(base.to_string(), lin.clone());
        }
        Ok(lin)
    }

    /// Small BF16 parameter (norm weights, conv kernel, decay terms); always cached.
    pub fn vector(&mut self, name: &str, len: usize) -> Result<Arc<Vec<f32>>> {
        let v = match self.vectors.get(name) {
            Some(v) => v.clone(),
            None => {
                let v = Arc::new(self.idx.read_bf16_f32(name)?);
                self.used += 4 * v.len();
                self.vectors.insert(name.to_string(), v.clone());
                v
            }
        };
        if v.len() != len {
            bail!("{name}: expected {len} values, found {}", v.len());
        }
        Ok(v)
    }

    /// One embedding row, read from disk without loading the whole table.
    pub fn embedding_row(&self, id: u32, cfg: &Qwen38Config) -> Result<Vec<f32>> {
        let base = "model.language_model.embed_tokens";
        let (id, hidden) = (id as usize, cfg.hidden);
        if id >= cfg.vocab {
            bail!("token id {id} outside vocabulary {}", cfg.vocab);
        }
        let qname = format!("{base}.qweight");
        if self.idx.contains(&qname) {
            let q = self.idx.read_rows(&qname, id, 1)?;
            let s: Vec<f32> = self
                .idx
                .read_rows(&format!("{base}.scale"), id, 1)?
                .as_chunks::<2>().0.iter()
                .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect();
            if q.len() != hidden || s.len() * GROUP != hidden {
                bail!("embedding row has unexpected size");
            }
            Ok(q.iter().enumerate().map(|(c, &b)| b as i8 as f32 * s[c / GROUP]).collect())
        } else {
            let w = self.idx.read_rows(&format!("{base}.weight"), id, 1)?;
            if w.len() != 2 * hidden {
                bail!("embedding row has unexpected size");
            }
            Ok(w.as_chunks::<2>().0.iter()
                .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                .collect())
        }
    }
}

/// Conv history and recurrent matrix of one Gated DeltaNet layer.
#[derive(Debug, Default, Clone)]
pub struct GdnState {
    /// Last `conv_kernel - 1` rows of the pre-convolution projection.
    conv: Vec<f32>,
    /// `[v_heads, k_dim, v_dim]`.
    recurrent: Vec<f32>,
    /// Present while speculating: the state before, and what every appended token did to it.
    journal: Option<Box<GdnJournal>>,
}

/// What the appended tokens did to one value head: a decay per token and `[n, v_dim]` deltas.
type HeadUpdates = (Vec<f32>, Vec<f32>);

/// Undo record of one Gated DeltaNet layer. Each token changes the recurrent matrix by a decay and
/// a rank-1 term `k delta^T`, so replaying the kept tokens on the saved matrix performs the same
/// floating-point operations as the first time (dividing the decay back out would not).
#[derive(Debug, Default, Clone)]
struct GdnJournal {
    conv: Vec<f32>,
    recurrent: Vec<f32>,
    /// Pre-convolution rows of the appended tokens, `[n, conv_dim]`.
    mixed: Vec<f32>,
    /// Normalised keys, `[n, k_heads * k_dim]`.
    keys: Vec<f32>,
    heads: Vec<HeadUpdates>,
    k_dim: usize,
}

impl GdnState {
    /// Restore the state saved in the journal, then re-apply the first `keep` tokens.
    fn rewind(&mut self, keep: usize) {
        let Some(journal) = self.journal.take() else { return };
        if journal.heads.is_empty() {
            return; // no token reached this layer
        }
        let GdnJournal { conv, recurrent, mixed, keys, heads, k_dim } = *journal;
        let nv = heads.len();
        let block = recurrent.len() / nv; // k_dim * v_dim
        let v_dim = block / k_dim;
        let tokens = heads[0].0.len();
        let key_dim = keys.len() / tokens;
        let rep = nv / (key_dim / k_dim);
        self.recurrent = recurrent;
        self.recurrent.par_chunks_mut(block).zip(heads.par_iter()).enumerate().for_each(|(h, (s, (decay, delta)))| {
            for t in 0..keep {
                let at = t * key_dim + h / rep * k_dim;
                let d = &delta[t * v_dim..(t + 1) * v_dim];
                s.iter_mut().for_each(|x| *x *= decay[t]);
                for (row, &kv) in s.chunks_exact_mut(v_dim).zip(&keys[at..at + k_dim]) {
                    for (sv, &d) in row.iter_mut().zip(d) {
                        *sv += kv * d;
                    }
                }
            }
        });
        // the history is the last rows of (rows before, rows kept)
        let conv_dim = mixed.len() / tokens;
        let history = conv.len();
        let mut rows = conv;
        rows.extend_from_slice(&mixed[..keep * conv_dim]);
        self.conv = rows.split_off(rows.len() - history);
    }
}

/// Normalised and rotated keys, and values, of one attention layer.
#[derive(Debug, Default, Clone)]
pub struct AttnState {
    k: Vec<f32>,
    v: Vec<f32>,
}

/// Decoding state for one sequence.
#[derive(Debug, Default, Clone)]
pub struct Qwen38State {
    pub pos: usize,
    gdn: Vec<GdnState>,
    attn: Vec<AttnState>,
    /// Position at which speculation began.
    mark: Option<usize>,
}

impl Qwen38State {
    pub fn new(cfg: &Qwen38Config) -> Self {
        Self { pos: 0, gdn: vec![GdnState::default(); cfg.layers], attn: vec![AttnState::default(); cfg.layers], mark: None }
    }

    /// Start recording, so that the tokens appended from now on can be taken back.
    pub fn speculate(&mut self) {
        self.mark = Some(self.pos);
        self.gdn.iter_mut().for_each(|g| g.journal = Some(Box::default()));
    }

    /// Keep the first `keep` tokens appended since [`Qwen38State::speculate`] and drop the rest.
    pub fn commit(&mut self, keep: usize) -> Result<()> {
        let mark = self.mark.context("commit without speculate")?;
        let appended = self.pos - mark;
        if keep > appended {
            bail!("commit: {keep} of {appended} tokens");
        }
        if keep == appended {
            self.gdn.iter_mut().for_each(|g| g.journal = None);
        } else {
            self.gdn.iter_mut().for_each(|g| g.rewind(keep));
            for a in &mut self.attn {
                // every attention layer holds `pos` rows of keys and values
                let (k, v) = (a.k.len() / self.pos, a.v.len() / self.pos);
                a.k.truncate((mark + keep) * k);
                a.v.truncate((mark + keep) * v);
            }
            self.pos = mark + keep;
        }
        self.mark = None;
        Ok(())
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f32) -> f32 {
    // torch.nn.functional.softplus, threshold 20
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0f32; 16];
    let ((ac, ar), (bc, br)) = (a.as_chunks::<16>(), b.as_chunks::<16>());
    let tail: f32 = ar.iter().zip(br).map(|(x, y)| x * y).sum();
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..16 {
            lanes[i] += x[i] * y[i];
        }
    }
    lanes.iter().sum::<f32>() + tail
}

/// Qwen3.5 RMSNorm: `x / rms(x) * (1 + w)`.
pub(crate) fn rms_norm(v: &mut [f32], w: &[f32], eps: f32) {
    let r = 1.0 / (dot(v, v) / v.len() as f32 + eps).sqrt();
    for (x, &wi) in v.iter_mut().zip(w) {
        *x *= r * (1.0 + wi);
    }
}

fn layer_name(layer: usize) -> String {
    format!("model.language_model.layers.{layer}")
}

/// Gated DeltaNet block over `xs` `[tl, hidden]`, continuing from `st`.
pub fn gdn_forward(
    store: &mut WeightStore,
    cfg: &Qwen38Config,
    layer: usize,
    xs: &[f32],
    st: &mut GdnState,
) -> Result<Vec<f32>> {
    let (hid, nk, nv, dk, dv, ker) = (cfg.hidden, cfg.k_heads, cfg.v_heads, cfg.k_dim, cfg.v_dim, cfg.conv_kernel);
    let (key_dim, value_dim) = (nk * dk, nv * dv);
    let conv_dim = 2 * key_dim + value_dim;
    let eps = cfg.eps;
    let tl = xs.len() / hid;
    let p = format!("{}.linear_attn", layer_name(layer));

    let proj_qkv = store.linear(&format!("{p}.in_proj_qkv"), hid)?;
    let proj_z = store.linear(&format!("{p}.in_proj_z"), hid)?;
    let proj_b = store.linear(&format!("{p}.in_proj_b"), hid)?;
    let proj_a = store.linear(&format!("{p}.in_proj_a"), hid)?;
    let [mixed, zall, ball, aall] = apply_many([&proj_qkv, &proj_z, &proj_b, &proj_a], xs)?;
    if mixed.len() != tl * conv_dim || zall.len() != tl * value_dim || ball.len() != tl * nv || aall.len() != tl * nv {
        bail!("gdn layer {layer}: unexpected projection sizes");
    }
    let convw = store.vector(&format!("{p}.conv1d.weight"), conv_dim * ker)?;
    let a_log = store.vector(&format!("{p}.A_log"), nv)?;
    let dt_bias = store.vector(&format!("{p}.dt_bias"), nv)?;
    let norm_w = store.vector(&format!("{p}.norm.weight"), dv)?;

    if st.conv.is_empty() {
        st.conv = vec![0f32; (ker - 1) * conv_dim];
        st.recurrent = vec![0f32; nv * dk * dv];
    }

    if let Some(journal) = st.journal.as_mut() {
        if journal.heads.is_empty() {
            journal.conv = st.conv.clone();
            journal.recurrent = st.recurrent.clone();
            journal.heads = vec![Default::default(); nv];
            journal.k_dim = dk;
        }
        journal.mixed.extend_from_slice(&mixed);
    }

    // 1) causal depthwise convolution over time (history from state), then SiLU
    let mut hist = std::mem::take(&mut st.conv);
    hist.extend_from_slice(&mixed); // [(ker - 1) + tl, conv_dim]
    let mut conv = vec![0f32; tl * conv_dim];
    conv.par_chunks_mut(conv_dim).enumerate().for_each(|(t, row)| {
        for (c, out) in row.iter_mut().enumerate() {
            let mut acc = 0f32;
            for j in 0..ker {
                acc += convw[c * ker + j] * hist[(t + j) * conv_dim + c];
            }
            *out = silu(acc);
        }
    });
    st.conv = hist[tl * conv_dim..].to_vec();

    // 2) l2-normalise q and k per key head (q also scaled by 1/sqrt(k_dim))
    let scale = 1.0 / (dk as f32).sqrt();
    let mut qn = vec![0f32; tl * key_dim];
    let mut kn = vec![0f32; tl * key_dim];
    for t in 0..tl {
        let row = &conv[t * conv_dim..(t + 1) * conv_dim];
        for h in 0..nk {
            let qs = &row[h * dk..(h + 1) * dk];
            let ks = &row[key_dim + h * dk..key_dim + (h + 1) * dk];
            let qi = scale / (dot(qs, qs) + eps).sqrt();
            let ki = 1.0 / (dot(ks, ks) + eps).sqrt();
            for d in 0..dk {
                qn[t * key_dim + h * dk + d] = qs[d] * qi;
                kn[t * key_dim + h * dk + d] = ks[d] * ki;
            }
        }
    }

    // 3) gated delta rule, value heads in parallel; key head h / rep feeds value head h
    let rep = nv / nk;
    let record = st.journal.is_some();
    let (per_head, records): (Vec<Vec<f32>>, Vec<HeadUpdates>) = st
        .recurrent
        .par_chunks_mut(dk * dv)
        .enumerate()
        .map(|(h, s)| {
            let kh = h / rep;
            let mut core = vec![0f32; tl * dv];
            let mut delta = vec![0f32; dv];
            let (mut decays, mut deltas) = (Vec::new(), Vec::new());
            for t in 0..tl {
                let beta = sigmoid(ball[t * nv + h]);
                let decay = (-a_log[h].exp() * softplus(aall[t * nv + h] + dt_bias[h])).exp();
                let at = t * key_dim + kh * dk;
                let (k, q) = (&kn[at..at + dk], &qn[at..at + dk]);
                let vat = t * conv_dim + 2 * key_dim + h * dv;
                s.iter_mut().for_each(|x| *x *= decay);
                // delta = (v - k^T S) * beta
                delta.copy_from_slice(&conv[vat..vat + dv]);
                for (srow, &kv) in s.chunks_exact(dv).zip(k) {
                    for (d, &sv) in delta.iter_mut().zip(srow) {
                        *d -= kv * sv;
                    }
                }
                delta.iter_mut().for_each(|d| *d *= beta);
                if record {
                    decays.push(decay);
                    deltas.extend_from_slice(&delta);
                }
                // S += k delta^T, then o = q^T S
                let o = &mut core[t * dv..(t + 1) * dv];
                for ((srow, &kv), &qv) in s.chunks_exact_mut(dv).zip(k).zip(q) {
                    for ((sv, &d), ov) in srow.iter_mut().zip(&delta).zip(o.iter_mut()) {
                        *sv += kv * d;
                        *ov += qv * *sv;
                    }
                }
            }
            (core, (decays, deltas))
        })
        .unzip();
    if let Some(journal) = st.journal.as_mut() {
        journal.keys.extend_from_slice(&kn);
        for (kept, (decays, deltas)) in journal.heads.iter_mut().zip(records) {
            kept.0.extend(decays);
            kept.1.extend(deltas);
        }
    }

    // 4) gated RMSNorm per value head: w * (o / rms) * silu(z)
    let mut flat = vec![0f32; tl * value_dim];
    for t in 0..tl {
        for (h, core) in per_head.iter().enumerate() {
            let o = &core[t * dv..(t + 1) * dv];
            let r = 1.0 / (dot(o, o) / dv as f32 + eps).sqrt();
            for d in 0..dv {
                let i = t * value_dim + h * dv + d;
                flat[i] = norm_w[d] * (o[d] * r) * silu(zall[i]);
            }
        }
    }

    store.linear(&format!("{p}.out_proj"), value_dim)?.apply(&flat)
}

/// Gated full-attention block (GQA, partial RoPE) over `xs`; `pos0` is the position of the first row.
pub fn attn_forward(
    store: &mut WeightStore,
    cfg: &Qwen38Config,
    layer: usize,
    xs: &[f32],
    pos0: usize,
    st: &mut AttnState,
) -> Result<Vec<f32>> {
    let (hid, nh, nkv, hd, rot, eps) = (cfg.hidden, cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.rot_dim, cfg.eps);
    let tl = xs.len() / hid;
    let p = format!("{}.self_attn", layer_name(layer));
    if st.k.len() != pos0 * nkv * hd {
        bail!("attn layer {layer}: cache holds {} values, position is {pos0}", st.k.len());
    }

    let proj_q = store.linear(&format!("{p}.q_proj"), hid)?;
    let proj_k = store.linear(&format!("{p}.k_proj"), hid)?;
    let proj_v = store.linear(&format!("{p}.v_proj"), hid)?;
    let [qfull, mut kall, vall] = apply_many([&proj_q, &proj_k, &proj_v], xs)?; // q: [tl, nh, query|gate]
    if qfull.len() != tl * nh * 2 * hd || kall.len() != tl * nkv * hd || vall.len() != tl * nkv * hd {
        bail!("attn layer {layer}: unexpected projection sizes");
    }
    let qnw = store.vector(&format!("{p}.q_norm.weight"), hd)?;
    let knw = store.vector(&format!("{p}.k_norm.weight"), hd)?;

    // partial rotate-half RoPE on the first `rot` dims
    let half = rot / 2;
    let inv_freq: Vec<f64> = (0..half).map(|i| 1.0 / cfg.rope_theta.powf((2 * i) as f64 / rot as f64)).collect();
    let rope = |v: &mut [f32], pos: usize| {
        for (i, &f) in inv_freq.iter().enumerate() {
            let (s, c) = (pos as f64 * f).sin_cos();
            let (s, c) = (s as f32, c as f32);
            let (x1, x2) = (v[i], v[i + half]);
            v[i] = x1 * c - x2 * s;
            v[i + half] = x2 * c + x1 * s;
        }
    };

    for (i, kh) in kall.chunks_exact_mut(hd).enumerate() {
        rms_norm(kh, &knw, eps);
        rope(kh, pos0 + i / nkv);
    }
    st.k.extend_from_slice(&kall);
    st.v.extend_from_slice(&vall);

    let rep = nh / nkv;
    let scale = 1.0 / (hd as f32).sqrt();
    let (keys, values) = (&st.k, &st.v);
    let mut attn = vec![0f32; tl * nh * hd];
    attn.par_chunks_mut(hd).enumerate().for_each(|(i, out)| {
        let (t, h) = (i / nh, i % nh);
        let base = i * 2 * hd;
        let mut q = qfull[base..base + hd].to_vec();
        let gate = &qfull[base + hd..base + 2 * hd];
        rms_norm(&mut q, &qnw, eps);
        rope(&mut q, pos0 + t);
        let kvh = h / rep;
        let at = |s: usize| (s * nkv + kvh) * hd;
        let mut scores: Vec<f32> = (0..pos0 + t + 1).map(|s| dot(&q, &keys[at(s)..at(s) + hd]) * scale).collect();
        let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        scores.iter_mut().for_each(|x| *x = (*x - m).exp());
        let denom: f32 = scores.iter().sum();
        for (s, &sc) in scores.iter().enumerate() {
            let w = sc / denom;
            for (o, &v) in out.iter_mut().zip(&values[at(s)..at(s) + hd]) {
                *o += w * v;
            }
        }
        for (o, &g) in out.iter_mut().zip(gate) {
            *o *= sigmoid(g);
        }
    });

    store.linear(&format!("{p}.o_proj"), nh * hd)?.apply(&attn)
}

/// The resident part of one layer's FFN.
struct ResidentMlp {
    gate: Linear,
    up: Linear,
    down: Linear,
}

impl ResidentMlp {
    /// `chosen` is sorted and free of duplicates.
    fn load(idx: &Int8Index, cfg: &Qwen38Config, layer: usize, chosen: &[usize]) -> Result<Self> {
        let p = format!("{}.mlp", layer_name(layer));
        let (hid, k) = (cfg.hidden, chosen.len());
        let rows = |proj: &str| -> Result<(Linear, usize)> {
            let name = format!("{p}.{proj}.qweight");
            let shape = idx.get(&name)?.shape.clone();
            if shape.len() != 2 || shape[1] != hid || chosen[k - 1] >= shape[0] {
                bail!("{name}: shape {shape:?} does not fit the selection");
            }
            let q = idx.read_i8(&name)?;
            let s = idx.read_f16_f32(&format!("{p}.{proj}.scale"))?;
            let ng = hid / GROUP;
            if q.len() != shape[0] * hid || s.len() != shape[0] * ng {
                bail!("{name}: inconsistent sizes");
            }
            let q: Vec<i8> = chosen.iter().flat_map(|&c| q[c * hid..(c + 1) * hid].iter().copied()).collect();
            let s: Vec<f32> = chosen.iter().flat_map(|&c| s[c * ng..(c + 1) * ng].iter().copied()).collect();
            Ok((Linear::Int8 { q, s, out: k, inp: hid }, shape[0]))
        };
        let (gate, inter) = rows("gate_proj")?;
        let (up, inter_up) = rows("up_proj")?;
        let name = format!("{p}.down_proj.qweight");
        let q = idx.read_i8(&name)?;
        let s = idx.read_f16_f32(&format!("{p}.down_proj.scale"))?;
        let ng = inter / GROUP;
        if inter != inter_up || q.len() != hid * inter || s.len() != hid * ng {
            bail!("{name}: inconsistent sizes");
        }
        // columns grouped by the original group they take their scale from
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for &c in chosen {
            match runs.last_mut() {
                Some((g, len)) if *g == c / GROUP => *len += 1,
                _ => runs.push((c / GROUP, 1)),
            }
        }
        let mut qd = Vec::with_capacity(hid * k);
        let mut sd = Vec::with_capacity(hid * runs.len());
        for r in 0..hid {
            qd.extend(chosen.iter().map(|&c| q[r * inter + c]));
            sd.extend(runs.iter().map(|&(g, _)| s[r * ng + g]));
        }
        let runs = runs.into_iter().map(|(_, len)| len).collect();
        Ok(Self { gate, up, down: Linear::Segmented { q: qd, s: sd, runs, out: hid, inp: k } })
    }
}

/// SwiGLU MLP: `down(silu(gate x) * up x)`.
pub fn mlp_forward(store: &mut WeightStore, cfg: &Qwen38Config, layer: usize, xs: &[f32]) -> Result<Vec<f32>> {
    let p = format!("{}.mlp", layer_name(layer));
    if let Some(m) = store.resident.get(layer).cloned() {
        for (name, part) in [("mlp.gate_proj(resident)", &m.gate), ("mlp.up_proj(resident)", &m.up), ("mlp.down_proj(resident)", &m.down)] {
            store.count(name, part.bytes());
        }
        let [mut g, u] = apply_many([&m.gate, &m.up], xs)?;
        g.iter_mut().zip(&u).for_each(|(a, &b)| *a = silu(*a) * b);
        return m.down.apply(&g);
    }
    let gate = store.linear(&format!("{p}.gate_proj"), cfg.hidden)?;
    let up = store.linear(&format!("{p}.up_proj"), cfg.hidden)?;
    let [mut g, u] = apply_many([&gate, &up], xs)?;
    if g.len() != u.len() {
        bail!("mlp layer {layer}: gate/up size mismatch");
    }
    let inter = g.len() / (xs.len() / cfg.hidden);
    for (a, &b) in g.iter_mut().zip(&u) {
        *a = silu(*a) * b;
    }
    if let Some(profile) = store.profile.as_mut() {
        let sums = &mut profile[layer];
        sums.resize(inter, 0.0);
        for row in g.chunks_exact(inter) {
            sums.iter_mut().zip(row).for_each(|(s, v)| *s += f64::from(v.abs()));
        }
    }
    store.linear(&format!("{p}.down_proj"), inter)?.apply(&g)
}

/// The text model: weights plus configuration. Decoding state lives in [`Qwen38State`].
pub struct Qwen38Model {
    pub cfg: Qwen38Config,
    pub store: WeightStore,
    /// Token ids scored by a restricted `lm_head`, and that matrix; `None` scores every token.
    vocab: Option<(Vec<u32>, Linear)>,
}

impl Qwen38Model {
    /// `root` holds `backbone/` and `ffn/`; `cache_bytes` bounds the pinned weight cache.
    pub fn open(root: &Path, cfg: Qwen38Config, cache_bytes: usize) -> Result<Self> {
        Ok(Self { cfg, store: WeightStore::new(Int8Index::open(root)?, cache_bytes), vocab: None })
    }

    pub fn hidden_size(&self) -> usize {
        self.cfg.hidden
    }

    /// Empty decoding state for one sequence of this model.
    pub fn new_state(&self) -> Qwen38State {
        Qwen38State::new(&self.cfg)
    }

    /// Append `ids` to the sequence; returns logits `[logits_for, vocab]` for its last rows.
    pub fn forward(&mut self, ids: &[u32], st: &mut Qwen38State, logits_for: usize) -> Result<Vec<f32>> {
        let tl = ids.len();
        if tl == 0 || logits_for == 0 || logits_for > tl {
            bail!("forward: need 1..={tl} logit rows, got {logits_for}");
        }
        let mut hidden = self.hidden_batch(&[ids], Some(std::slice::from_mut(st)))?;
        let h = hidden.pop().ok_or_else(|| anyhow!("forward produced no output"))?;
        self.logits(&h[(tl - logits_for) * self.cfg.hidden..])
    }

    /// Final normed hidden states `[len, hidden]` of several sequences, processed layer by layer so
    /// that every weight is read once for the whole batch. With `states`, each sequence continues
    /// from (and updates) its state; without, states are created per layer and dropped at once.
    pub fn hidden_batch(&mut self, seqs: &[&[u32]], mut states: Option<&mut [Qwen38State]>) -> Result<Vec<Vec<f32>>> {
        let (hid, eps) = (self.cfg.hidden, self.cfg.eps);
        if seqs.iter().any(|s| s.is_empty()) || states.as_ref().is_some_and(|s| s.len() != seqs.len()) {
            bail!("hidden_batch: empty sequence or state count mismatch");
        }
        let mut all = Vec::with_capacity(seqs.len());
        for ids in seqs {
            let mut h = Vec::with_capacity(ids.len() * hid);
            for &id in *ids {
                h.extend(self.store.embedding_row(id, &self.cfg)?);
            }
            all.push(h);
        }
        for layer in 0..self.cfg.layers {
            let name = layer_name(layer);
            let w_in = self.store.vector(&format!("{name}.input_layernorm.weight"), hid)?;
            let w_post = self.store.vector(&format!("{name}.post_attention_layernorm.weight"), hid)?;
            for (n, h) in all.iter_mut().enumerate() {
                let mut scratch_attn = AttnState::default();
                let mut scratch_gdn = GdnState::default();
                let (pos, attn_st, gdn_st) = match states.as_deref_mut() {
                    Some(s) => {
                        let st = &mut s[n];
                        (st.pos, &mut st.attn[layer], &mut st.gdn[layer])
                    }
                    None => (0, &mut scratch_attn, &mut scratch_gdn),
                };
                let mut x = h.clone();
                x.chunks_exact_mut(hid).for_each(|row| rms_norm(row, &w_in, eps));
                let y = if self.cfg.full_attention[layer] {
                    attn_forward(&mut self.store, &self.cfg, layer, &x, pos, attn_st)?
                } else {
                    gdn_forward(&mut self.store, &self.cfg, layer, &x, gdn_st)?
                };
                h.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
            }
            // The MLP keeps no state, so the rows of all sequences go through it as one matrix:
            // its weights are then traversed once per layer, not once per sequence.
            let mut x: Vec<f32> = all.concat();
            x.chunks_exact_mut(hid).for_each(|row| rms_norm(row, &w_post, eps));
            let y = mlp_forward(&mut self.store, &self.cfg, layer, &x)?;
            let mut done = 0;
            for h in &mut all {
                let n = h.len();
                h.iter_mut().zip(&y[done..done + n]).for_each(|(a, b)| *a += b);
                done += n;
            }
            self.store.release_unpinned();
        }
        if let Some(s) = states {
            for (st, ids) in s.iter_mut().zip(seqs) {
                st.pos += ids.len();
            }
        }
        let w = self.store.vector("model.language_model.norm.weight", hid)?;
        for h in &mut all {
            h.chunks_exact_mut(hid).for_each(|row| rms_norm(row, &w, eps));
        }
        Ok(all)
    }

    /// Score only the tokens in `keep` from now on (their `lm_head` rows are the only ones read).
    /// Their logits are the same bits as with the full matrix; every other token gets `f32::MIN`.
    /// The greedy choice is unchanged whenever the full model's choice is in `keep`.
    pub fn restrict_vocab(&mut self, keep: &[u32]) -> Result<()> {
        let (vocab, hidden, ng) = (self.cfg.vocab, self.cfg.hidden, self.cfg.hidden / GROUP);
        if keep.is_empty() || keep.iter().any(|&id| id as usize >= vocab) {
            bail!("restricted vocabulary must name tokens below {vocab}");
        }
        let idx = &self.store.idx;
        let q = idx.read_i8("lm_head.qweight")?;
        let s = idx.read_f16_f32("lm_head.scale")?;
        if q.len() != vocab * hidden || s.len() != vocab * ng {
            bail!("lm_head has unexpected size");
        }
        let rows: Vec<usize> = keep.iter().map(|&id| id as usize).collect();
        let sub_q: Vec<i8> = rows.iter().flat_map(|&r| q[r * hidden..(r + 1) * hidden].iter().copied()).collect();
        let sub_s: Vec<f32> = rows.iter().flat_map(|&r| s[r * ng..(r + 1) * ng].iter().copied()).collect();
        let head = if self.store.pack4 {
            Linear::Packed4(Packed4::pack(&sub_q, &sub_s, rows.len(), hidden))
        } else if self.store.pack_mixed {
            Linear::Mixed(PackedMixed::pack(&sub_q, &sub_s, rows.len(), hidden))
        } else {
            Linear::Int8 { q: sub_q, s: sub_s, out: rows.len(), inp: hidden }
        };
        self.vocab = Some((keep.to_vec(), head));
        Ok(())
    }

    /// `lm_head` over normed hidden rows `[n, hidden]` -> `[n, vocab]`.
    pub fn logits(&mut self, hidden: &[f32]) -> Result<Vec<f32>> {
        if let Some((keep, head)) = &self.vocab {
            let sub = head.apply(hidden)?;
            let vocab = self.cfg.vocab;
            let mut out = vec![f32::MIN; sub.len() / keep.len() * vocab];
            for (row, values) in out.chunks_exact_mut(vocab).zip(sub.chunks_exact(keep.len())) {
                for (&id, &v) in keep.iter().zip(values) {
                    row[id as usize] = v;
                }
            }
            let (name, bytes) = ("lm_head(restricted)", head.bytes());
            self.store.count(name, bytes);
            return Ok(out);
        }
        let head = self.store.linear("lm_head", self.cfg.hidden)?;
        if head.out_dim() != self.cfg.vocab {
            bail!("lm_head rows {} != vocab {}", head.out_dim(), self.cfg.vocab);
        }
        head.apply(hidden)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::path::PathBuf;

    /// Reference arithmetic of the resident down projection: each row dequantized to f32, then
    /// `dot` (16 separate lanes, multiply then add).
    fn segmented_reference(q: &[i8], s: &[f32], runs: &[usize], out: usize, inp: usize, xs: &[f32]) -> Vec<f32> {
        let tl = xs.len() / inp;
        let mut y = vec![0f32; tl * out];
        let mut w = vec![0f32; inp];
        for r in 0..out {
            let mut at = 0;
            for (&len, &sc) in runs.iter().zip(&s[r * runs.len()..(r + 1) * runs.len()]) {
                for (d, &v) in w[at..at + len].iter_mut().zip(&q[r * inp + at..r * inp + at + len]) {
                    *d = v as f32 * sc;
                }
                at += len;
            }
            for t in 0..tl {
                y[t * out + r] = dot(&w, &xs[t * inp..(t + 1) * inp]);
            }
        }
        y
    }

    #[test]
    fn segmented_down_projection_keeps_the_reference_bits() {
        // runs of irregular length (shorter, equal and longer than a 16-lane vector), with and
        // without a tail shorter than 16, for several row counts
        for runs in [vec![1usize, 15, 16, 17, 3, 40, 36], vec![5, 2, 31, 64, 1, 28]] {
            let inp: usize = runs.iter().sum();
            let out = 37usize;
            for tl in [1usize, 2, 7, 8, 9, 19] {
                let mut seed: u32 = 77 + tl as u32;
                let mut next = move || {
                    seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                    (seed >> 8) & 0x00ff_ffff
                };
                let q: Vec<i8> = (0..out * inp).map(|_| ((next() % 255) as i32 - 127) as i8).collect();
                let s: Vec<f32> = (0..out * runs.len()).map(|_| (next() % 100_003 + 1) as f32 / 7.0e7).collect();
                let xs: Vec<f32> = (0..tl * inp).map(|_| (next() % 2_000_003) as f32 / 333_333.0 - 3.0).collect();
                let want = segmented_reference(&q, &s, &runs, out, inp, &xs);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                let lin = Linear::Segmented { q: q.clone(), s: s.clone(), runs: runs.clone(), out, inp };
                assert_eq!(bits(&lin.apply(&xs).unwrap()), bits(&want), "apply, inp {inp} tl {tl}");
                let mut y = vec![0f32; tl * out];
                crate::dense_int8::gemm_segmented_i8(&q, &s, &runs, out, inp, &xs, &mut y);
                assert_eq!(bits(&y), bits(&want), "kernel, inp {inp} tl {tl}");
            }
        }
    }

    #[test]
    fn override_replaces_a_matrix_until_cleared_and_bytes_are_counted() {
        let dir = int8_mlp_dir("hooks");
        let mut store = WeightStore::new(Int8Index::open(&dir).unwrap(), 0);
        let name = "model.language_model.layers.0.mlp.gate_proj";
        let xs: Vec<f32> = (0..128).map(|i| (i % 5) as f32 - 2.0).collect();
        let original = store.linear(name, 128).unwrap().apply(&xs).unwrap();
        assert!(store.take_byte_log().is_empty(), "counting is off by default");

        store.override_linear(name, Linear::Int8 { q: vec![0; 256 * 128], s: vec![1.0; 256], out: 256, inp: 128 });
        store.release_unpinned();
        store.count_bytes(true);
        let zeroed = store.linear(name, 128).unwrap().apply(&xs).unwrap();
        assert!(zeroed.iter().all(|&v| v == 0.0), "the override survives release_unpinned");
        let _ = store.linear(name, 128).unwrap();
        assert_eq!(store.take_byte_log(), vec![("mlp.gate_proj".to_string(), 2 * (256 * 128 + 4 * 256) as u64)]);

        store.clear_overrides();
        assert_eq!(store.linear(name, 128).unwrap().apply(&xs).unwrap(), original);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn restricted_vocabulary_keeps_the_bits_of_the_kept_rows() {
        let dir = std::env::temp_dir().join(format!("qwen38_vocab_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("backbone")).unwrap();
        std::fs::create_dir_all(dir.join("ffn")).unwrap();
        let (vocab, hidden) = (40usize, GROUP);
        let q: Vec<u8> = (0..vocab * hidden).map(|i| (i * 53 % 251) as u8).collect();
        let sc: Vec<u8> = (0..vocab).flat_map(|i| (0x3000u16 + 71 * i as u16).to_le_bytes()).collect();
        let header = serde_json::to_vec(&serde_json::json!({
            "lm_head.qweight": {"dtype": "I8", "shape": [vocab, hidden], "data_offsets": [0, q.len()]},
            "lm_head.scale": {"dtype": "F16", "shape": [vocab, 1], "data_offsets": [q.len(), q.len() + sc.len()]},
        }))
        .unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(&q);
        bytes.extend(&sc);
        std::fs::write(dir.join("backbone/lm_head.safetensors"), bytes).unwrap();
        let mut cfg = Qwen38Config::qwen38_27b();
        (cfg.vocab, cfg.hidden) = (vocab, hidden);
        let x: Vec<f32> = (0..3 * hidden).map(|i| ((i % 13) as f32 - 6.0) / 7.0).collect();

        let mut model = Qwen38Model::open(&dir, cfg.clone(), 1 << 20).unwrap();
        let full = model.logits(&x).unwrap();
        let keep: Vec<u32> = vec![1, 2, 5, 17, 18, 39];
        model.restrict_vocab(&keep).unwrap();
        let got = model.logits(&x).unwrap();
        assert_eq!(got.len(), full.len(), "callers still index the full vocabulary");
        for (t, (g, f)) in got.chunks(vocab).zip(full.chunks(vocab)).enumerate() {
            for id in 0..vocab {
                if keep.contains(&(id as u32)) {
                    assert_eq!(g[id].to_bits(), f[id].to_bits(), "row {t} id {id}");
                } else {
                    assert_eq!(g[id], f32::MIN, "row {t} id {id} must never win");
                }
            }
        }
        assert!(model.restrict_vocab(&[40]).is_err());
        assert!(model.restrict_vocab(&[]).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn restricted_vocabulary_packs_its_rows_too() {
        let dir = std::env::temp_dir().join(format!("qwen38_vocab4_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("backbone")).unwrap();
        std::fs::create_dir_all(dir.join("ffn")).unwrap();
        let (vocab, hidden) = (40usize, GROUP);
        let q: Vec<u8> = (0..vocab * hidden).map(|i| (i * 53 % 251) as u8).collect();
        let sc: Vec<u8> = (0..vocab).flat_map(|i| (0x3000u16 + 71 * i as u16).to_le_bytes()).collect();
        let header = serde_json::to_vec(&serde_json::json!({
            "lm_head.qweight": {"dtype": "I8", "shape": [vocab, hidden], "data_offsets": [0, q.len()]},
            "lm_head.scale": {"dtype": "F16", "shape": [vocab, 1], "data_offsets": [q.len(), q.len() + sc.len()]},
        }))
        .unwrap();
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(&q);
        bytes.extend(&sc);
        std::fs::write(dir.join("backbone/lm_head.safetensors"), bytes).unwrap();
        let mut cfg = Qwen38Config::qwen38_27b();
        (cfg.vocab, cfg.hidden) = (vocab, hidden);
        let x: Vec<f32> = (0..3 * hidden).map(|i| ((i % 13) as f32 - 6.0) / 7.0).collect();
        let mut simulated = Qwen38Model::open(&dir, cfg.clone(), 1 << 20).unwrap();
        simulated.store.simulate_packed(Some(4));
        let want = simulated.logits(&x).unwrap();
        let mut model = Qwen38Model::open(&dir, cfg.clone(), 1 << 20).unwrap();
        model.store.pack4(true);
        let keep: Vec<u32> = vec![1, 2, 5, 17, 18, 39];
        model.restrict_vocab(&keep).unwrap();
        model.store.count_bytes(true);
        let got = model.logits(&x).unwrap();
        for (t, (g, w)) in got.chunks(vocab).zip(want.chunks(vocab)).enumerate() {
            for &id in &keep {
                assert_eq!(g[id as usize].to_bits(), w[id as usize].to_bits(), "row {t} id {id}");
            }
        }
        assert_eq!(model.store.take_byte_log(), vec![("lm_head(restricted)".to_string(), (keep.len() * (64 + 4)) as u64)]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn simulated_low_bit_weights_use_only_that_many_levels() {
        let dir = int8_mlp_dir("simbits");
        let name = "model.language_model.layers.0.mlp.gate_proj";
        let original = match &*WeightStore::new(Int8Index::open(&dir).unwrap(), 0).linear(name, 128).unwrap() {
            Linear::Int8 { q, .. } => q.clone(),
            _ => panic!("int8 fixture"),
        };
        let mut store = WeightStore::new(Int8Index::open(&dir).unwrap(), 0);
        store.simulate_bits(Some(4));
        let Linear::Int8 { q, .. } = &*store.linear(name, 128).unwrap() else { panic!("int8") };
        for (group, before) in q.chunks(GROUP).zip(original.chunks(GROUP)) {
            let max = before.iter().map(|&v| i32::from(v).abs()).max().unwrap();
            let step = ((max + 6) / 7).max(1);
            for (&v, &b) in group.iter().zip(before) {
                assert!(step == 1 || i32::from(v) % step == 0 || i32::from(v).abs() == 127, "{v} is not a multiple of {step}");
                assert!((i32::from(v) - i32::from(b)).abs() <= step, "{b} became {v}");
            }
            let mut levels: Vec<i8> = group.to_vec();
            levels.sort_unstable();
            levels.dedup();
            assert!(max < 7 || levels.len() <= 15, "{} levels", levels.len());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn packed_low_bit_format_is_represented_exactly_in_int8_and_scales() {
        let inp = 2 * GROUP;
        let original: Vec<i8> = (0..3 * inp).map(|i| ((i * 29 % 255) as i32 - 127) as i8).collect();
        let scales: Vec<f32> = (0..3 * 2).map(|i| 0.001 * (i + 1) as f32).collect();
        let (mut q, mut s) = (original.clone(), scales.clone());
        simulate_packed_format(&mut q, &mut s, 4);
        for (g, (group, source)) in q.chunks(GROUP).zip(original.chunks(GROUP)).enumerate() {
            let max = source.iter().map(|&v| i32::from(v).abs()).max().unwrap();
            let step = max as f32 / 7.0;
            for (&v, &o) in group.iter().zip(source) {
                // the stored value is one of the 15 levels n * max / 7, nearest to the original
                let n = (f32::from(o) / step).round().clamp(-7.0, 7.0);
                let got = f32::from(v) * s[g];
                let want = n * step * scales[g];
                assert!((got - want).abs() <= 1e-6 * want.abs().max(1e-3), "{got} vs {want}");
            }
        }
        let (mut q, mut s) = (vec![0i8; GROUP], vec![0.5f32]);
        simulate_packed_format(&mut q, &mut s, 4);
        assert_eq!((q, s), (vec![0i8; GROUP], vec![0.5f32]));
    }

    #[test]
    fn packed4_store_gives_the_bits_of_the_simulated_format_in_half_the_bytes() {
        let dir = int8_mlp_dir("pack4");
        let cfg = mlp_cfg();
        let xs: Vec<f32> = (0..3 * 128).map(|i| ((i * 13 % 41) as f32 - 20.0) / 40.0).collect();
        let open = || WeightStore::new(Int8Index::open(&dir).unwrap(), 1 << 20);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let (mut plain, mut simulated, mut packed) = (open(), open(), open());
        simulated.simulate_packed(Some(4));
        packed.pack4(true);
        for tl in [1usize, 3] {
            let x = &xs[..tl * 128];
            let want = mlp_forward(&mut simulated, &cfg, 0, x).unwrap();
            packed.count_bytes(true);
            assert_eq!(bits(&mlp_forward(&mut packed, &cfg, 0, x).unwrap()), bits(&want), "tl {tl}");
            assert_ne!(bits(&mlp_forward(&mut plain, &cfg, 0, x).unwrap()), bits(&want), "the fixture must feel 4 bits");
            let log = packed.take_byte_log();
            // gate: 256 rows of 128 weights, 64 code bytes and one f32 scale per group
            assert_eq!(log.iter().find(|(k, _)| k == "mlp.gate_proj").unwrap().1, (256 * (64 + 4)) as u64);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A whole tiny model in BF16: one Gated DeltaNet layer and one full-attention layer.
    pub(crate) fn tiny_model_dir(tag: &str) -> (PathBuf, Qwen38Config) {
        let mut cfg = Qwen38Config::qwen38_27b();
        (cfg.vocab, cfg.hidden, cfg.layers, cfg.full_attention) = (12, 16, 2, vec![false, true]);
        (cfg.heads, cfg.kv_heads, cfg.head_dim, cfg.rot_dim) = (2, 1, 8, 4);
        (cfg.k_heads, cfg.v_heads, cfg.k_dim, cfg.v_dim, cfg.conv_kernel) = (2, 4, 4, 4, 3);
        let (hid, inter, conv_dim) = (cfg.hidden, 24usize, 32usize);
        let mut shapes: Vec<(String, Vec<usize>)> = vec![
            ("model.language_model.embed_tokens.weight".into(), vec![cfg.vocab, hid]),
            ("model.language_model.norm.weight".into(), vec![hid]),
            ("lm_head.weight".into(), vec![cfg.vocab, hid]),
        ];
        for layer in 0..2 {
            let p = layer_name(layer);
            for (name, shape) in [
                ("input_layernorm.weight", vec![hid]),
                ("post_attention_layernorm.weight", vec![hid]),
                ("mlp.gate_proj.weight", vec![inter, hid]),
                ("mlp.up_proj.weight", vec![inter, hid]),
                ("mlp.down_proj.weight", vec![hid, inter]),
            ] {
                shapes.push((format!("{p}.{name}"), shape));
            }
        }
        for (name, shape) in [
            ("linear_attn.in_proj_qkv.weight", vec![conv_dim, hid]),
            ("linear_attn.in_proj_z.weight", vec![16, hid]),
            ("linear_attn.in_proj_b.weight", vec![4, hid]),
            ("linear_attn.in_proj_a.weight", vec![4, hid]),
            ("linear_attn.conv1d.weight", vec![conv_dim * 3]),
            ("linear_attn.A_log", vec![4]),
            ("linear_attn.dt_bias", vec![4]),
            ("linear_attn.norm.weight", vec![4]),
            ("linear_attn.out_proj.weight", vec![hid, 16]),
        ] {
            shapes.push((format!("{}.{name}", layer_name(0)), shape));
        }
        for (name, shape) in [
            ("self_attn.q_proj.weight", vec![32, hid]),
            ("self_attn.k_proj.weight", vec![8, hid]),
            ("self_attn.v_proj.weight", vec![8, hid]),
            ("self_attn.q_norm.weight", vec![8]),
            ("self_attn.k_norm.weight", vec![8]),
            ("self_attn.o_proj.weight", vec![hid, 16]),
        ] {
            shapes.push((format!("{}.{name}", layer_name(1)), shape));
        }
        let dir = std::env::temp_dir().join(format!("qwen38_tiny_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("backbone")).unwrap();
        std::fs::create_dir_all(dir.join("ffn")).unwrap();
        let (mut header, mut data, mut seed) = (serde_json::Map::new(), Vec::new(), 11u32);
        for (name, shape) in shapes {
            let start = data.len();
            for _ in 0..shape.iter().product::<usize>() {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                let v = ((seed >> 8) % 2001) as f32 / 1000.0 - 1.0;
                data.extend(((v.to_bits() >> 16) as u16).to_le_bytes());
            }
            header.insert(name, serde_json::json!({"dtype": "BF16", "shape": shape, "data_offsets": [start, data.len()]}));
        }
        let hdr = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut file = (hdr.len() as u64).to_le_bytes().to_vec();
        file.extend(hdr);
        file.extend(data);
        std::fs::write(dir.join("backbone/tiny.safetensors"), file).unwrap();
        (dir, cfg)
    }

    #[test]
    fn rejected_tokens_are_taken_back_bit_for_bit() {
        let (dir, cfg) = tiny_model_dir("rollback");
        let mut model = Qwen38Model::open(&dir, cfg.clone(), 1 << 20).unwrap();
        let prompt: Vec<u32> = vec![1, 4, 2, 7, 3];
        let tail: Vec<u32> = vec![5, 9, 0, 6, 8];
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        // reference: one token at a time
        let mut st = Qwen38State::new(&cfg);
        model.forward(&prompt, &mut st, 1).unwrap();
        let want: Vec<Vec<f32>> = tail.iter().map(|&t| model.forward(&[t], &mut st, 1).unwrap()).collect();
        // accept `keep` of three verified tokens, the others being wrong guesses
        for keep in [0usize, 1, 2, 3] {
            let mut st = Qwen38State::new(&cfg);
            model.forward(&prompt, &mut st, 1).unwrap();
            let mut guess: Vec<u32> = tail[..keep].to_vec();
            guess.extend([11u32, 10, 11].iter().take(3 - keep));
            st.speculate();
            let rows = model.forward(&guess, &mut st, 3).unwrap();
            for (i, row) in rows.chunks(cfg.vocab).take(keep).enumerate() {
                assert_eq!(bits(row), bits(&want[i]), "keep {keep}: verified row {i}");
            }
            st.commit(keep).unwrap();
            assert_eq!(st.pos, prompt.len() + keep);
            for (i, &t) in tail.iter().enumerate().skip(keep) {
                assert_eq!(bits(&model.forward(&[t], &mut st, 1).unwrap()), bits(&want[i]), "keep {keep}: token {i} after commit");
            }
        }
        let mut st = Qwen38State::new(&cfg);
        assert!(st.commit(0).is_err(), "nothing to commit without speculate");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn config_for_27b_matches_release_layout() {
        let c = Qwen38Config::qwen38_27b();
        assert_eq!(c.full_attention.iter().filter(|&&f| f).count(), 16);
        assert!(c.full_attention[3] && c.full_attention[63] && !c.full_attention[0]);
        assert_eq!((c.rot_dim, c.heads / c.kv_heads, c.v_heads / c.k_heads), (64, 6, 3));
    }

    /// Synthetic INT8 MLP (hidden 128, intermediate 256) with a different scale per row and group.
    fn int8_mlp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("qwen38_mlp_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("backbone")).unwrap();
        std::fs::create_dir_all(dir.join("ffn")).unwrap();
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        let mut push = |name: String, dtype: &str, shape: [usize; 2], bytes: Vec<u8>| {
            let start = data.len();
            data.extend(bytes);
            header.insert(name, serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [start, data.len()]}));
        };
        for (proj, out, inp) in [("gate_proj", 256usize, 128usize), ("up_proj", 256, 128), ("down_proj", 128, 256)] {
            let base = format!("model.language_model.layers.0.mlp.{proj}");
            let q: Vec<u8> = (0..out * inp).map(|i| ((i * 37 + proj.len() * 11) % 255) as u8).collect();
            // f16 values 0x1400.. are small positive numbers, distinct per (row, group)
            let sc: Vec<u8> = (0..out * (inp / 128)).flat_map(|i| (0x1400u16 + (i % 97) as u16 * 8).to_le_bytes()).collect();
            push(format!("{base}.qweight"), "I8", [out, inp], q);
            push(format!("{base}.scale"), "F16", [out, inp / 128], sc);
        }
        let hdr = serde_json::to_vec(&Value::Object(header)).unwrap();
        let mut file = (hdr.len() as u64).to_le_bytes().to_vec();
        file.extend(hdr);
        file.extend(data);
        std::fs::write(dir.join("ffn/layer_00.safetensors"), file).unwrap();
        dir
    }

    fn mlp_cfg() -> Qwen38Config {
        let mut c = Qwen38Config::qwen38_27b();
        (c.hidden, c.layers, c.full_attention) = (128, 1, vec![false]);
        c
    }

    #[test]
    fn resident_ffn_slice_equals_full_mlp_with_other_channels_zeroed() {
        let dir = int8_mlp_dir("slice");
        let cfg = mlp_cfg();
        let xs: Vec<f32> = (0..3 * 128).map(|i| ((i * 13 % 41) as f32 - 20.0) / 40.0).collect();
        let mut store = WeightStore::new(Int8Index::open(&dir).unwrap(), 1 << 20);
        // channels from both input groups of down_proj, uneven counts, unsorted on purpose
        let chosen: Vec<u32> = vec![200, 3, 4, 5, 127, 128, 255, 64];
        // reference: full computation, h forced to zero outside the chosen channels
        let g = store.linear("model.language_model.layers.0.mlp.gate_proj", 128).unwrap().apply(&xs).unwrap();
        let u = store.linear("model.language_model.layers.0.mlp.up_proj", 128).unwrap().apply(&xs).unwrap();
        let h: Vec<f32> = g
            .iter()
            .zip(&u)
            .enumerate()
            .map(|(i, (a, b))| if chosen.contains(&((i % 256) as u32)) { silu(*a) * b } else { 0.0 })
            .collect();
        let want = store.linear("model.language_model.layers.0.mlp.down_proj", 256).unwrap().apply(&h).unwrap();

        store.load_resident_ffn(&cfg, std::slice::from_ref(&chosen)).unwrap();
        let got = mlp_forward(&mut store, &cfg, 0, &xs).unwrap();
        assert_eq!(got.len(), want.len());
        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(scale > 0.0);
        for (a, b) in got.iter().zip(&want) {
            assert!((a - b).abs() <= 1e-5 * scale, "{a} vs {b} (scale {scale})");
        }
        // thawing goes back to the full MLP
        store.thaw();
        let full = mlp_forward(&mut store, &cfg, 0, &xs).unwrap();
        assert!(full.iter().zip(&got).any(|(a, b)| (a - b).abs() > 1e-3 * scale));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn resident_ffn_rejects_bad_selection_and_profile_accumulates() {
        let dir = int8_mlp_dir("profile");
        let cfg = mlp_cfg();
        let mut store = WeightStore::new(Int8Index::open(&dir).unwrap(), 1 << 20);
        assert!(store.load_resident_ffn(&cfg, &[vec![256]]).is_err(), "channel out of range");
        assert!(store.load_resident_ffn(&cfg, &[vec![1, 1]]).is_err(), "duplicate channel");
        assert!(store.load_resident_ffn(&cfg, &[]).is_err(), "layer count mismatch");

        let xs: Vec<f32> = (0..2 * 128).map(|i| (i % 5) as f32 * 0.1 - 0.2).collect();
        store.start_profile(&cfg);
        mlp_forward(&mut store, &cfg, 0, &xs).unwrap();
        let profile = store.take_profile().unwrap();
        assert_eq!((profile.len(), profile[0].len()), (1, 256));
        assert_eq!(profile[0].iter().filter(|v| v.is_finite() && **v >= 0.0).count(), 256);
        assert!(profile[0].iter().any(|v| *v > 0.0));
        assert!(store.take_profile().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Whole-model parity against `transformers` on a tiny random model, including cached decoding.
    /// Build the fixture with `python foundry/make_qwen38_tiny_fixture.py <dir>`.
    #[test]
    #[ignore]
    fn tiny_model_matches_transformers_with_and_without_cache() {
        let dir = PathBuf::from(
            std::env::var("QWEN38_TINY_DIR").unwrap_or_else(|_| "target/qwen38_tiny".into()),
        );
        let cfg = Qwen38Config::from_json_file(&dir.join("config.json")).unwrap();
        let ids: Vec<u32> = std::fs::read_to_string(dir.join("ref_ids.txt"))
            .unwrap()
            .split_whitespace()
            .map(|s| s.parse().unwrap())
            .collect();
        let want: Vec<f32> = std::fs::read(dir.join("ref_logits.f32"))
            .unwrap()
            .as_chunks::<4>().0.iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let max_diff = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);

        // budget 4 KiB: most weights are re-read from disk, a few stay pinned
        let mut model = Qwen38Model::open(&dir, cfg.clone(), 4096).unwrap();
        let mut st = Qwen38State::new(&cfg);
        let full = model.forward(&ids, &mut st, ids.len()).unwrap();
        assert_eq!(full.len(), want.len());
        let d_full = max_diff(&full, &want);

        // prefill 5, then a chunk of 2, then one token at a time
        let mut model = Qwen38Model::open(&dir, cfg.clone(), 1 << 30).unwrap();
        let mut st = Qwen38State::new(&cfg);
        let mut inc = model.forward(&ids[..5], &mut st, 5).unwrap();
        inc.extend(model.forward(&ids[5..7], &mut st, 2).unwrap());
        for &id in &ids[7..] {
            inc.extend(model.forward(&[id], &mut st, 1).unwrap());
        }
        assert_eq!(inc.len(), want.len());
        let d_inc = max_diff(&inc, &want);
        println!("tiny parity: full max|diff|={d_full:.6} incremental max|diff|={d_inc:.6}");
        assert!(d_full < 2e-3, "full forward differs by {d_full}");
        assert!(d_inc < 2e-3, "cached decoding differs by {d_inc}");
        assert_eq!(st.pos, ids.len());

        // stateless batch (layer-major, one weight read per layer for all sequences)
        let mut model = Qwen38Model::open(&dir, cfg.clone(), 0).unwrap();
        let hidden = model.hidden_batch(&[&ids, &ids[..5]], None).unwrap();
        let a = model.logits(&hidden[0]).unwrap();
        let b = model.logits(&hidden[1]).unwrap();
        assert!(max_diff(&a, &want) < 2e-3, "batch sequence 0 differs");
        assert_eq!(b.len(), 5 * cfg.vocab);
        assert!(max_diff(&b, &want[..5 * cfg.vocab]) < 2e-3, "batch sequence 1 differs");
    }
}
