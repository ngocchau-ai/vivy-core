//! Several greedy streams over one set of weights (continuous batching). A round runs one
//! main-model pass for every live stream: a stream that has just joined feeds its whole prompt,
//! the others feed their last token plus the guesses of prompt lookup / the MTP head. Each stream
//! yields the token sequence of plain greedy decoding. States are separate; weights are shared.

use crate::qwen38::{Qwen38Model, Qwen38State};
use crate::qwen38_mtp::{MtpDrafter, MtpState};
use crate::qwen38_spec::{argmax, ngram_guess, Drafter};
use anyhow::{bail, Result};

/// How guesses are produced; all zero means plain greedy decoding.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpecOptions {
    /// Guesses per pass from the MTP head.
    pub depth: usize,
    /// Prompt lookup n-gram length (0: off) and the longest run it may copy.
    pub lookup_n: usize,
    pub lookup_max: usize,
}

/// One produced token with the evidence that chose it (a teacher signal for later distillation).
#[derive(Debug, Clone)]
pub struct Emitted {
    pub id: u32,
    /// `(token, log-probability)`, best first.
    pub top: Vec<(u32, f32)>,
    /// Final normed hidden row that predicted this token (empty unless asked for).
    pub hidden: Vec<f32>,
}

/// What one round produced for one stream.
#[derive(Debug, Default)]
pub struct StreamOutput {
    pub key: u64,
    pub tokens: Vec<Emitted>,
    pub finished: bool,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct StreamStats {
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
}

struct Stream {
    key: u64,
    /// Prompt plus everything produced; the last token is not yet in the main model.
    history: Vec<u32>,
    prompt_len: usize,
    max_new: usize,
    produced: usize,
    /// Row that predicted the last token of `history`.
    prev: Vec<f32>,
    started: bool,
    mtp: MtpState,
    stats: StreamStats,
}

pub struct StreamPool {
    pub model: Qwen38Model,
    drafter: Option<MtpDrafter>,
    spec: SpecOptions,
    stop: Vec<u32>,
    /// Number of `top` entries per emitted token (0: none).
    pub top_k: usize,
    pub keep_hidden: bool,
    streams: Vec<Stream>,
    states: Vec<Qwen38State>,
}

/// The `k` best tokens of one logit row, with log-probabilities over the whole row.
pub fn top_logprobs(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    if k == 0 || row.is_empty() {
        return Vec::new();
    }
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = row.iter().map(|&v| f64::from(v - max).exp()).sum();
    let log_z = f64::from(max) + sum.ln();
    let mut order: Vec<u32> = (0..row.len() as u32).collect();
    let by_logit = |a: &u32, b: &u32| row[*b as usize].total_cmp(&row[*a as usize]).then(a.cmp(b));
    let k = k.min(order.len());
    if k < order.len() {
        order.select_nth_unstable_by(k - 1, by_logit);
    }
    order.truncate(k);
    order.sort_unstable_by(by_logit);
    order.into_iter().map(|t| (t, (f64::from(row[t as usize]) - log_z) as f32)).collect()
}

impl StreamPool {
    pub fn new(model: Qwen38Model, drafter: Option<MtpDrafter>, spec: SpecOptions, stop: &[u32]) -> Self {
        Self { model, drafter, spec, stop: stop.to_vec(), top_k: 0, keep_hidden: false, streams: Vec::new(), states: Vec::new() }
    }

    pub fn len(&self) -> usize {
        self.streams.len()
    }

    pub fn is_empty(&self) -> bool {
        self.streams.is_empty()
    }

    /// Admit a stream; it starts in the next round.
    pub fn add(&mut self, key: u64, prompt: &[u32], max_new: usize) -> Result<()> {
        if prompt.is_empty() || max_new == 0 || self.streams.iter().any(|s| s.key == key) {
            bail!("stream {key}: need a prompt, max_new > 0 and an unused key");
        }
        self.streams.push(Stream {
            key,
            history: prompt.to_vec(),
            prompt_len: prompt.len(),
            max_new,
            produced: 0,
            prev: Vec::new(),
            started: false,
            mtp: MtpState::default(),
            stats: StreamStats::default(),
        });
        self.states.push(self.model.new_state());
        Ok(())
    }

    pub fn stats(&self, key: u64) -> Option<StreamStats> {
        self.streams.iter().find(|s| s.key == key).map(|s| s.stats)
    }

    /// Drop a stream (finished, or its client went away).
    pub fn remove(&mut self, key: u64) {
        if let Some(i) = self.streams.iter().position(|s| s.key == key) {
            self.streams.remove(i);
            self.states.remove(i);
        }
    }

    /// One pass over the model for every live stream. Finished streams stay (for [`StreamPool::stats`])
    /// until the caller removes them, which it must do before the next round.
    pub fn round(&mut self) -> Result<Vec<StreamOutput>> {
        if self.streams.is_empty() {
            return Ok(Vec::new());
        }
        let width = self.model.hidden_size();
        let spec = self.spec;
        let mut feeds: Vec<Vec<u32>> = Vec::with_capacity(self.streams.len());
        for (s, state) in self.streams.iter_mut().zip(&mut self.states) {
            if !s.started {
                feeds.push(s.history.clone());
                continue;
            }
            // an accepted guess adds one token each, and the pass itself one more
            let room = s.max_new - s.produced;
            let longest = if spec.lookup_n > 0 { spec.depth.max(spec.lookup_max) } else { spec.depth };
            let want = longest.min(room.saturating_sub(1));
            let mut guesses = ngram_guess(&s.history, spec.lookup_n, want);
            if let Some(d) = self.drafter.as_mut() {
                let inner_want = if guesses.is_empty() { want.min(spec.depth) } else { 0 };
                d.swap_state(&mut s.mtp);
                let drafted = d.draft(&mut self.model, &s.history, &s.prev, inner_want);
                d.swap_state(&mut s.mtp);
                let drafted = drafted?;
                if guesses.is_empty() {
                    guesses = drafted;
                }
            }
            guesses.truncate(want);
            let mut feed = vec![*s.history.last().expect("non-empty history")];
            feed.extend(&guesses);
            if !guesses.is_empty() {
                state.speculate();
            }
            feeds.push(feed);
        }
        let refs: Vec<&[u32]> = feeds.iter().map(Vec::as_slice).collect();
        let hidden = self.model.hidden_batch(&refs, Some(&mut self.states))?;

        // lm_head once for all streams: every row of a decoding stream, the last row of a prompt
        let mut rows: Vec<f32> = Vec::new();
        for (s, h) in self.streams.iter().zip(&hidden) {
            rows.extend_from_slice(if s.started { h } else { &h[h.len() - width..] });
        }
        let logits = self.model.logits(&rows)?;
        let vocab = logits.len() / (rows.len() / width);

        let (top_k, keep_hidden) = (self.top_k, self.keep_hidden);
        let mut outputs = Vec::with_capacity(self.streams.len());
        let mut at = 0usize;
        for ((s, state), (feed, h)) in self.streams.iter_mut().zip(&mut self.states).zip(feeds.iter().zip(&hidden)) {
            let mut out = StreamOutput { key: s.key, ..StreamOutput::default() };
            let n_rows = if s.started { feed.len() } else { 1 };
            let mine = &logits[at * vocab..(at + n_rows) * vocab];
            at += n_rows;
            let emit = |id: u32, row: usize, hrow: &[f32]| Emitted {
                id,
                top: top_logprobs(&mine[row * vocab..(row + 1) * vocab], top_k),
                hidden: if keep_hidden { hrow.to_vec() } else { Vec::new() },
            };
            let (next, next_row, h_at);
            if s.started {
                let guesses = &feed[1..];
                let predicted: Vec<u32> = mine.chunks_exact(vocab).map(argmax).collect::<Result<_>>()?;
                let taken = guesses.iter().zip(&predicted).take_while(|(g, p)| g == p).count();
                if !guesses.is_empty() {
                    state.commit(1 + taken)?;
                }
                s.stats.rounds += 1;
                s.stats.drafted += guesses.len();
                s.stats.accepted += taken;
                let first = s.history.len();
                for (i, &g) in guesses[..taken].iter().enumerate() {
                    if self.stop.contains(&g) {
                        out.finished = true;
                        break;
                    }
                    s.history.push(g);
                    s.produced += 1;
                    out.tokens.push(emit(g, i, &h[i * width..(i + 1) * width]));
                }
                if !out.finished && taken > 0 {
                    if let Some(d) = self.drafter.as_mut() {
                        d.swap_state(&mut s.mtp);
                        let seen = d.observe(&mut self.model, first, &guesses[..taken], &h[..taken * width]);
                        d.swap_state(&mut s.mtp);
                        seen?;
                    }
                }
                next = predicted[taken];
                next_row = taken;
                h_at = taken * width;
            } else {
                s.started = true;
                if s.prompt_len > 1 {
                    if let Some(d) = self.drafter.as_mut() {
                        d.swap_state(&mut s.mtp);
                        let seen = d.observe(&mut self.model, 1, &s.history[1..], &h[..(s.prompt_len - 1) * width]);
                        d.swap_state(&mut s.mtp);
                        seen?;
                    }
                }
                next = argmax(mine)?;
                next_row = 0;
                h_at = h.len() - width;
            }
            if !out.finished {
                s.prev = h[h_at..h_at + width].to_vec();
                if self.stop.contains(&next) {
                    out.finished = true;
                } else {
                    s.history.push(next);
                    s.produced += 1;
                    out.tokens.push(emit(next, next_row, &s.prev));
                    out.finished = s.produced >= s.max_new;
                }
            }
            outputs.push(out);
        }
        Ok(outputs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen38::tests::tiny_model_dir;
    use crate::qwen38::Qwen38Config;

    fn open(root: &std::path::Path, cfg: &Qwen38Config) -> Qwen38Model {
        Qwen38Model::open(root, cfg.clone(), 1 << 20).unwrap()
    }

    fn greedy(model: &mut Qwen38Model, prompt: &[u32], max_new: usize) -> Vec<u32> {
        let mut st = model.new_state();
        let mut out = vec![argmax(&model.forward(prompt, &mut st, 1).unwrap()).unwrap()];
        while out.len() < max_new {
            out.push(argmax(&model.forward(&out[out.len() - 1..], &mut st, 1).unwrap()).unwrap());
        }
        out
    }

    /// Streams that join at different rounds produce what each produces alone, with and without
    /// prompt-lookup speculation.
    #[test]
    fn parallel_streams_match_single_stream_greedy() {
        let (root, cfg) = tiny_model_dir("streams");
        let prompts: [&[u32]; 3] = [&[1, 2, 3, 1, 2], &[4], &[5, 5, 6, 7]];
        let mut single = open(&root, &cfg);
        let want: Vec<Vec<u32>> = prompts.iter().map(|p| greedy(&mut single, p, 12)).collect();
        for spec in [SpecOptions::default(), SpecOptions { depth: 0, lookup_n: 1, lookup_max: 3 }] {
            let mut pool = StreamPool::new(open(&root, &cfg), None, spec, &[]);
            pool.top_k = 3;
            pool.add(0, prompts[0], 12).unwrap();
            let mut got = vec![Vec::new(); 3];
            let mut round = 0;
            while !pool.is_empty() {
                if round == 1 {
                    pool.add(1, prompts[1], 12).unwrap();
                }
                if round == 2 {
                    pool.add(2, prompts[2], 12).unwrap();
                }
                for out in pool.round().unwrap() {
                    for t in &out.tokens {
                        assert_eq!(t.top.len(), 3);
                        assert_eq!(t.top[0].0, t.id, "the emitted token is the best of its row");
                        got[out.key as usize].push(t.id);
                    }
                    if out.finished {
                        pool.remove(out.key);
                    }
                }
                round += 1;
                assert!(round < 100);
            }
            assert_eq!(got, want, "{spec:?}");
        }
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn stop_token_ends_a_stream_without_being_emitted() {
        let (root, cfg) = tiny_model_dir("streams_stop");
        let mut single = open(&root, &cfg);
        let first = greedy(&mut single, &[1, 2], 1)[0];
        let mut pool = StreamPool::new(open(&root, &cfg), None, SpecOptions::default(), &[first]);
        pool.add(7, &[1, 2], 5).unwrap();
        assert!(pool.add(7, &[1], 1).is_err());
        let out = pool.round().unwrap();
        assert!(out[0].finished && out[0].tokens.is_empty());
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn top_logprobs_are_sorted_and_normalised() {
        let top = top_logprobs(&[1.0, 3.0, 2.0], 5);
        assert_eq!(top.iter().map(|t| t.0).collect::<Vec<_>>(), vec![1, 2, 0]);
        let total: f32 = top.iter().map(|t| t.1.exp()).sum();
        assert!((total - 1.0).abs() < 1e-5, "{total}");
    }
}
