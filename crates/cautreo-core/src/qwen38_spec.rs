//! Speculative greedy decoding for the native Qwen3.8 path: a drafter guesses tokens, the main
//! model verifies them in one multi-row pass, wrong guesses are taken back. The output is the token
//! sequence of plain greedy decoding (the multi-row kernels give the bits of single rows).
//! Off unless a caller asks for it.

use crate::qwen38::{Qwen38Model, Qwen38State};
use anyhow::{bail, Result};

/// Proposes continuations. Positions count tokens of the whole sequence from 0.
pub trait Drafter {
    /// The tokens at `first..first + tokens.len()` are now part of the sequence; `prev_hidden` holds,
    /// for each, the final hidden row of the position before it (the row that predicted it).
    fn observe(&mut self, model: &mut Qwen38Model, first: usize, tokens: &[u32], prev_hidden: &[f32]) -> Result<()>;

    /// Guess up to `want` tokens following `history`, whose last token is not yet processed by the
    /// main model; `prev_hidden` is the row that predicted that last token. Called every round
    /// (also with `want == 0`) exactly once per last token, so the drafter can record it.
    fn draft(&mut self, model: &mut Qwen38Model, history: &[u32], prev_hidden: &[f32], want: usize) -> Result<Vec<u32>>;
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct SpecStats {
    /// Main-model passes after the prompt.
    pub rounds: usize,
    pub drafted: usize,
    pub accepted: usize,
    /// Time of the prompt pass, and of everything after it.
    pub prompt_seconds: f64,
    pub decode_seconds: f64,
}

pub fn argmax(v: &[f32]) -> Result<u32> {
    let mut best = (f32::NEG_INFINITY, None);
    for (i, &x) in v.iter().enumerate() {
        if !x.is_finite() {
            bail!("non-finite logit at {i}");
        }
        if x > best.0 {
            best = (x, Some(i as u32));
        }
    }
    best.1.ok_or_else(|| anyhow::anyhow!("no finite logit above -inf"))
}

/// Prompt lookup: what followed the latest earlier occurrence of the last `n` tokens, at most
/// `want` of them; empty when they have not occurred.
pub fn ngram_guess(history: &[u32], n: usize, want: usize) -> Vec<u32> {
    if n == 0 || want == 0 || history.len() <= n {
        return Vec::new();
    }
    let tail = &history[history.len() - n..];
    (0..history.len() - n)
        .rev()
        .find(|&at| history[at..at + n] == *tail)
        .map(|at| history[at + n..].iter().take(want).copied().collect())
        .unwrap_or_default()
}

/// Prompt lookup first, `inner` (at most `depth` guesses) when the last `n` tokens are new. `inner`
/// hears about every position either way.
pub struct WithLookup<D> {
    pub inner: D,
    pub n: usize,
    pub depth: usize,
}

impl<D: Drafter> Drafter for WithLookup<D> {
    fn observe(&mut self, model: &mut Qwen38Model, first: usize, tokens: &[u32], prev_hidden: &[f32]) -> Result<()> {
        self.inner.observe(model, first, tokens, prev_hidden)
    }

    fn draft(&mut self, model: &mut Qwen38Model, history: &[u32], prev_hidden: &[f32], want: usize) -> Result<Vec<u32>> {
        let found = ngram_guess(history, self.n, want);
        let inner_want = if found.is_empty() { want.min(self.depth) } else { 0 };
        let guesses = self.inner.draft(model, history, prev_hidden, inner_want)?;
        Ok(if found.is_empty() { guesses } else { found })
    }
}

/// Greedy continuation of `prompt` from an empty `state`: at most `max_new` tokens, ending before
/// the first of `stop`. `depth` bounds the tokens guessed per pass.
#[allow(clippy::too_many_arguments)]
pub fn generate_speculative(
    model: &mut Qwen38Model,
    state: &mut Qwen38State,
    drafter: &mut dyn Drafter,
    prompt: &[u32],
    max_new: usize,
    depth: usize,
    stop: &[u32],
) -> Result<(Vec<u32>, SpecStats)> {
    if prompt.is_empty() || max_new == 0 || state.pos != 0 {
        bail!("generate_speculative: need a prompt, max_new > 0 and an empty state");
    }
    let width = model.hidden_size();
    let start = std::time::Instant::now();
    let mut hidden = model.hidden_batch(&[prompt], Some(std::slice::from_mut(state)))?.remove(0);
    if prompt.len() > 1 {
        drafter.observe(model, 1, &prompt[1..], &hidden[..(prompt.len() - 1) * width])?;
    }
    let mut prev = hidden.split_off((prompt.len() - 1) * width);
    let mut next = argmax(&model.logits(&prev)?)?;
    let (mut history, mut out, mut stats) = (prompt.to_vec(), Vec::new(), SpecStats::default());
    stats.prompt_seconds = start.elapsed().as_secs_f64();
    let decode = std::time::Instant::now();
    'decode: while !stop.contains(&next) {
        history.push(next);
        out.push(next);
        if out.len() >= max_new {
            break;
        }
        // an accepted guess adds one token each, and the pass itself one more
        let want = depth.min(max_new - out.len() - 1);
        let mut guesses = drafter.draft(model, &history, &prev, want)?;
        guesses.truncate(want);
        let mut feed = vec![next];
        feed.extend(&guesses);
        if !guesses.is_empty() {
            state.speculate();
        }
        let rows = model.hidden_batch(&[&feed], Some(std::slice::from_mut(state)))?.remove(0);
        let logits = model.logits(&rows)?;
        let predicted: Vec<u32> = logits.chunks_exact(logits.len() / feed.len()).map(argmax).collect::<Result<_>>()?;
        let taken = guesses.iter().zip(&predicted).take_while(|(g, p)| g == p).count();
        if !guesses.is_empty() {
            state.commit(1 + taken)?;
        }
        stats.rounds += 1;
        stats.drafted += guesses.len();
        stats.accepted += taken;
        let first = history.len();
        for &g in &guesses[..taken] {
            if stop.contains(&g) {
                break 'decode;
            }
            history.push(g);
            out.push(g);
        }
        if taken > 0 {
            drafter.observe(model, first, &guesses[..taken], &rows[..taken * width])?;
        }
        prev = rows[taken * width..(taken + 1) * width].to_vec();
        next = predicted[taken];
    }
    stats.decode_seconds = decode.elapsed().as_secs_f64();
    Ok((out, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qwen38::tests::tiny_model_dir;

    /// Greedy tokens one at a time, with the hidden row that predicted every position.
    fn greedy(model: &mut Qwen38Model, prompt: &[u32], max_new: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
        let cfg_hidden = model.hidden_size();
        let mut st = model.new_state();
        let hidden = model.hidden_batch(&[prompt], Some(std::slice::from_mut(&mut st))).unwrap().remove(0);
        let mut rows: Vec<Vec<f32>> = hidden.chunks(cfg_hidden).map(<[f32]>::to_vec).collect();
        let mut out = vec![argmax(&model.logits(rows.last().unwrap()).unwrap()).unwrap()];
        while out.len() < max_new {
            let h = model.hidden_batch(&[&out[out.len() - 1..]], Some(std::slice::from_mut(&mut st))).unwrap().remove(0);
            out.push(argmax(&model.logits(&h).unwrap()).unwrap());
            rows.push(h);
        }
        (out, rows)
    }

    type Wrong = fn(usize, usize) -> bool;

    /// Guesses the true continuation, with a wrong token where `wrong` says so; checks what it is told.
    struct Scripted {
        all: Vec<u32>,
        rows: Vec<Vec<f32>>,
        wrong: Wrong,
        seen: usize,
    }

    impl Scripted {
        fn check(&mut self, first: usize, tokens: &[u32], prev: &[f32]) {
            let width = self.rows[0].len();
            assert_eq!(first, self.seen, "positions arrive in order without gaps");
            assert_eq!(prev.len(), tokens.len() * width);
            for (i, (&t, h)) in tokens.iter().zip(prev.chunks(width)).enumerate() {
                assert_eq!(t, self.all[first + i], "token at {}", first + i);
                let want = &self.rows[first + i - 1];
                assert!(h.iter().zip(want).all(|(a, b)| a.to_bits() == b.to_bits()), "hidden before {}", first + i);
            }
            self.seen = first + tokens.len();
        }
    }

    impl Drafter for Scripted {
        fn observe(&mut self, _: &mut Qwen38Model, first: usize, tokens: &[u32], prev: &[f32]) -> Result<()> {
            self.check(first, tokens, prev);
            Ok(())
        }

        fn draft(&mut self, _: &mut Qwen38Model, history: &[u32], prev: &[f32], want: usize) -> Result<Vec<u32>> {
            let at = history.len() - 1;
            assert_eq!(history, &self.all[..history.len()]);
            self.check(at, &history[at..], prev);
            Ok((1..=want)
                .filter_map(|d| self.all.get(at + d).map(|&t| if (self.wrong)(at, d) { (t + 1) % 12 } else { t }))
                .collect())
        }
    }

    #[test]
    fn prompt_lookup_copies_what_followed_the_latest_match() {
        let h = [1, 2, 3, 9, 8, 7, 1, 2, 3, 6, 5, 1, 2, 3];
        assert_eq!(ngram_guess(&h, 3, 2), vec![6, 5], "the latest earlier match, not the first");
        assert_eq!(ngram_guess(&h, 3, 9), vec![6, 5, 1, 2, 3], "never past the end of the history");
        assert_eq!(ngram_guess(&[4, 4, 4], 2, 5), vec![4], "overlapping matches count");
        assert!(ngram_guess(&[1, 2, 3, 4], 3, 4).is_empty());
        assert!(ngram_guess(&[7, 7], 3, 4).is_empty(), "history shorter than n");
        assert!(ngram_guess(&h, 3, 0).is_empty());
    }

    /// Guesses 7s and remembers how many it was asked for.
    #[derive(Default)]
    struct Sevens(Vec<usize>);

    impl Drafter for Sevens {
        fn observe(&mut self, _: &mut Qwen38Model, _: usize, _: &[u32], _: &[f32]) -> Result<()> {
            Ok(())
        }

        fn draft(&mut self, _: &mut Qwen38Model, _: &[u32], _: &[f32], want: usize) -> Result<Vec<u32>> {
            self.0.push(want);
            Ok(vec![7; want])
        }
    }

    #[test]
    fn lookup_wins_and_the_inner_drafter_still_hears_every_round() {
        let (dir, cfg) = tiny_model_dir("lookup");
        let mut model = Qwen38Model::open(&dir, cfg, 1 << 20).unwrap();
        let mut drafter = WithLookup { inner: Sevens::default(), n: 2, depth: 3 };
        assert_eq!(drafter.draft(&mut model, &[1, 2, 3, 4, 1, 2], &[], 5).unwrap(), vec![3, 4, 1, 2]);
        assert_eq!(drafter.draft(&mut model, &[1, 2, 3], &[], 5).unwrap(), vec![7, 7, 7]);
        assert_eq!(drafter.draft(&mut model, &[1, 2, 3], &[], 1).unwrap(), vec![7]);
        assert_eq!(drafter.inner.0, vec![0, 3, 1]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn speculative_output_is_the_greedy_output() {
        let (dir, cfg) = tiny_model_dir("spec");
        let mut model = Qwen38Model::open(&dir, cfg.clone(), 1 << 20).unwrap();
        let prompt: Vec<u32> = vec![1, 4, 2, 7, 3];
        let (want, rows) = greedy(&mut model, &prompt, 24);
        let mut all = prompt.clone();
        all.extend(&want);
        let policies: [(Wrong, usize); 4] =
            [(|_, _| false, 3), (|_, _| true, 3), (|at, d| (at + d) % 3 == 0, 3), (|_, _| false, 0)];
        for (case, (wrong, depth)) in policies.into_iter().enumerate() {
            // position 0 has no predecessor: the drafter hears about position 1 onwards
            let mut drafter = Scripted { all: all.clone(), rows: rows.clone(), wrong, seen: 1 };
            let mut st = model.new_state();
            let (got, stats) = generate_speculative(&mut model, &mut st, &mut drafter, &prompt, 24, depth, &[]).unwrap();
            assert_eq!(got, want, "case {case}");
            match case {
                0 => assert!(stats.rounds <= 7 && stats.accepted == stats.drafted, "{stats:?}"),
                1 => assert!(stats.accepted == 0 && stats.rounds == 23, "{stats:?}"),
                2 => assert!(stats.accepted > 0 && stats.accepted < stats.drafted, "{stats:?}"),
                _ => assert_eq!((stats.drafted, stats.rounds), (0, 23)),
            }
        }
        // a stop token ends the output before it
        let stop = want[9];
        let cut = want.iter().position(|&t| t == stop).unwrap();
        let mut drafter = Scripted { all: all.clone(), rows: rows.clone(), wrong: |_, _| false, seen: 1 };
        let mut st = model.new_state();
        let (got, _) = generate_speculative(&mut model, &mut st, &mut drafter, &prompt, 24, 3, &[stop]).unwrap();
        assert_eq!(got, want[..cut]);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
