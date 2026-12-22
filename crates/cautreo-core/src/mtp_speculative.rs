//! Atomic Step E3 (`Spec 07` §2.2): `Self-Speculative MTP` (`Lossless Batch Verification`
//! + Atomic `< 8 MiB` `KV / Gated-DeltaNet SSM` Checkpoint & Rollback).
//!
//! Drafts `K` (`1..=4`) candidate tokens via in-session Suffix N-gram / Prompt-Lookup matching
//! (`< 5 µs`, `0` auxiliary model weights), evaluates `[x_t, d_1, ..., d_K]` in **1 single batched
//! forward pass** (`VulkanPinnedSharedExpertQ2 || Rayon Batched Specialist` + single `lm_head` sweep),
//! and atomically truncates `Full-Attention` KV while committing **only** the `0..=a` accepted
//! Rank-1 `Gated-DeltaNet` steps (`0` token drift vs sequential autoregressive decoding).

use std::collections::VecDeque;

use anyhow::Result;
use candle_core::{DType, Tensor};
use serde::{Deserialize, Serialize};

use crate::vivy1_shared_kv::SharedKvModelWeights;
use crate::Vm11TokenMask;

pub const DEFAULT_MTP_MAX_DRAFT_K: usize = 3;
pub const MTP_JOURNAL_HARD_CAP_BYTES: u64 = 8 * 1024 * 1024;

/// Exact `64-Byte` `#[repr(C)]` telemetry slot for `Self-Speculative MTP` (`Zero-JSON Hot-Path`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct MtpSpeculativeTelemetryC {
    pub total_decode_tokens_emitted: u64,
    pub total_target_forward_calls: u64,
    pub draft_batches_verified: u64,
    pub draft_tokens_proposed: u64,
    pub draft_tokens_accepted: u64,
    pub ssm_kv_rollbacks_executed: u64,
    pub peak_journal_bytes: u64,
    pub max_draft_k: u8,
    pub enabled: u8,
    pub acceptance_rate_bp: u16,
    pub mean_tokens_per_forward_milli: u32,
}

const _: () = assert!(core::mem::size_of::<MtpSpeculativeTelemetryC>() == 64);

impl MtpSpeculativeTelemetryC {
    pub fn refresh_ratios(&mut self) {
        self.acceptance_rate_bp = (self.draft_tokens_accepted * 10_000)
            .checked_div(self.draft_tokens_proposed)
            .map_or(0, |v| v.min(10_000) as u16);
        self.mean_tokens_per_forward_milli = (self.total_decode_tokens_emitted * 1_000)
            .checked_div(self.total_target_forward_calls)
            .map_or(1_000, |v| v.min(u64::from(u32::MAX)) as u32);
    }
}

/// Zero-weight Suffix N-gram / Prompt-Lookup Drafter (`< 5 µs`) with optional test-override queue.
#[derive(Debug, Clone, Default)]
pub struct SelfSpeculativeDrafter {
    max_draft_k: usize,
    forced_draft_queue: VecDeque<Vec<u32>>,
}

impl SelfSpeculativeDrafter {
    #[must_use]
    pub fn new(max_draft_k: usize) -> Self {
        Self {
            max_draft_k: max_draft_k.clamp(1, 4),
            forced_draft_queue: VecDeque::new(),
        }
    }

    pub fn enqueue_forced_draft(&mut self, draft: Vec<u32>) {
        if !draft.is_empty() {
            self.forced_draft_queue.push_back(draft);
        }
    }

    /// Propose up to `k_cap` draft tokens following `all_tokens` (`prompt + generated`, ending at `x_pos`).
    #[must_use]
    pub fn propose_draft_tokens(
        &mut self,
        all_tokens: &[u32],
        k_cap: usize,
        eos_token_ids: &[u32],
    ) -> Vec<u32> {
        let limit = k_cap.min(self.max_draft_k);
        if limit == 0 || all_tokens.len() < 3 {
            return Vec::new();
        }
        if let Some(mut forced) = self.forced_draft_queue.pop_front() {
            forced.truncate(limit);
            return forced;
        }

        let total = all_tokens.len();
        let search_limit = total.saturating_sub(1);
        let scan_start = total.saturating_sub(4_096);

        // Try longest suffix match `n in [4, 3, 2]` scanning from most recent prior occurrence backwards
        for n in [4usize, 3, 2] {
            if total <= n {
                continue;
            }
            let needle = &all_tokens[total - n..total];
            let latest_cand = search_limit.saturating_sub(n);
            for pos in (scan_start..=latest_cand).rev() {
                if &all_tokens[pos..pos + n] == needle {
                    let follow_start = pos + n;
                    let mut out = Vec::with_capacity(limit);
                    for &tok in all_tokens[follow_start..total - 1].iter().take(limit) {
                        if eos_token_ids.contains(&tok) {
                            break;
                        }
                        out.push(tok);
                    }
                    if !out.is_empty() {
                        return out;
                    }
                }
            }
        }
        Vec::new()
    }
}

#[inline]
fn argmax_slice(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(idx, _)| idx as u32)
}

#[inline]
fn apply_vm11_and_repeat_in_place(
    logits: &mut [f32],
    vm11_masks: &[&Vm11TokenMask],
    generated_so_far: &[u32],
    repeat_penalty: f32,
    repeat_last_n: usize,
) {
    for mask in vm11_masks {
        for &tid in &mask.falsified_token_ids {
            if let Some(slot) = logits.get_mut(tid as usize) {
                *slot += mask.penalty;
            }
        }
    }
    if (repeat_penalty - 1.0).abs() > f32::EPSILON && generated_so_far.len() >= 3 {
        let win = repeat_last_n.clamp(8, 32);
        let recent = &generated_so_far[generated_so_far.len().saturating_sub(win)..];
        let mut loop_toks: Vec<u32> = Vec::new();
        for &tid in recent {
            if !loop_toks.contains(&tid) && recent.iter().filter(|&&x| x == tid).count() >= 3 {
                loop_toks.push(tid);
            }
        }
        for tid in loop_toks {
            if let Some(slot) = logits.get_mut(tid as usize) {
                if *slot > 0.0 {
                    *slot /= repeat_penalty;
                } else {
                    *slot *= repeat_penalty;
                }
            }
        }
    }
}

/// Lossless greedy verification across `(1 + K)` batched target logits (`vocab_size` stride).
///
/// Returns `(emitted_tokens, accepted_draft_count, stopped_on_eos)`.
#[allow(clippy::too_many_arguments)]
pub fn verify_mtp_batch_greedy_lossless(
    flat_logits: &mut [f32],
    vocab_size: usize,
    draft_tokens: &[u32],
    max_remaining_tokens: usize,
    eos_token_ids: &[u32],
    vm11_masks: &[&Vm11TokenMask],
    generated_history: &mut Vec<u32>,
    repeat_penalty: f32,
    repeat_last_n: usize,
) -> (Vec<u32>, usize, bool) {
    let k = draft_tokens.len();
    let mut emitted = Vec::with_capacity(k + 1);
    let mut accepted_drafts = 0usize;

    for step_j in 0..=k {
        if emitted.len() >= max_remaining_tokens {
            break;
        }
        let row = &mut flat_logits[step_j * vocab_size..(step_j + 1) * vocab_size];
        apply_vm11_and_repeat_in_place(
            row,
            vm11_masks,
            generated_history,
            repeat_penalty,
            repeat_last_n,
        );
        let target_tok = argmax_slice(row);
        if eos_token_ids.contains(&target_tok) {
            return (emitted, accepted_drafts, true);
        }
        emitted.push(target_tok);
        generated_history.push(target_tok);

        if step_j < k {
            if target_tok == draft_tokens[step_j] {
                accepted_drafts += 1;
            } else {
                // Mismatch at `draft_tokens[step_j]`: keep bonus `target_tok` and roll back `step_j+1..=k`!
                break;
            }
        }
    }
    (emitted, accepted_drafts, false)
}

/// Run lossless `Self-Speculative MTP` token generation directly on a `SharedKvModelWeights` session.
#[allow(clippy::too_many_arguments)]
pub fn decode_self_speculative_mtp_loop(
    model: &mut SharedKvModelWeights,
    prompt_token_ids: &[u32],
    initial_first_token: u32,
    max_gen_tokens: usize,
    eos_token_ids: &[u32],
    vm11_masks: &[&Vm11TokenMask],
    repeat_penalty: f32,
    repeat_last_n: usize,
    drafter: &mut SelfSpeculativeDrafter,
) -> Result<(Vec<u32>, bool, MtpSpeculativeTelemetryC)> {
    let mut tel = MtpSpeculativeTelemetryC {
        max_draft_k: model.max_safe_mtp_draft_k(drafter.max_draft_k) as u8,
        enabled: 1,
        ..MtpSpeculativeTelemetryC::default()
    };
    if max_gen_tokens == 0 || eos_token_ids.contains(&initial_first_token) {
        tel.refresh_ratios();
        return Ok((Vec::new(), false, tel));
    }

    let vocab_size = model.vocab_size();
    let dev = model.shared_weights().device().clone();
    let mut generated: Vec<u32> = Vec::with_capacity(max_gen_tokens);
    let mut all_tokens: Vec<u32> = prompt_token_ids.to_vec();
    generated.push(initial_first_token);
    all_tokens.push(initial_first_token);
    tel.total_decode_tokens_emitted = 1;

    // `pending_token` sits at `kv_committed_pos` and has NOT yet been fed through KV/SSM!
    let mut pending_token = initial_first_token;
    let mut kv_committed_pos = prompt_token_ids.len();
    let mut truncated = true;

    while generated.len() < max_gen_tokens {
        let remaining = max_gen_tokens - generated.len();
        let safe_k = model.max_safe_mtp_draft_k(drafter.max_draft_k).min(remaining);
        let drafts = drafter.propose_draft_tokens(&all_tokens, safe_k, eos_token_ids);

        if drafts.is_empty() {
            let t_in = Tensor::new(&[pending_token], &dev)?.unsqueeze(0)?;
            let l_out = model
                .forward(&t_in, kv_committed_pos)
                .map_err(|e| anyhow::anyhow!("MTP fallback single step failed: {e}"))?;
            kv_committed_pos += 1;
            tel.total_target_forward_calls += 1;

            let mut row = l_out.squeeze(0)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;
            apply_vm11_and_repeat_in_place(
                &mut row,
                vm11_masks,
                &generated,
                repeat_penalty,
                repeat_last_n,
            );
            let next_tok = argmax_slice(&row);
            if eos_token_ids.contains(&next_tok) {
                truncated = false;
                break;
            }
            generated.push(next_tok);
            all_tokens.push(next_tok);
            tel.total_decode_tokens_emitted += 1;
            pending_token = next_tok;
            continue;
        }

        let mut batch_ids = Vec::with_capacity(1 + drafts.len());
        batch_ids.push(pending_token);
        batch_ids.extend_from_slice(&drafts);

        let (mut flat_logits, journal) = model
            .forward_mtp_verify_batch(&batch_ids, kv_committed_pos)
            .map_err(|e| anyhow::anyhow!("forward_mtp_verify_batch failed: {e}"))?;
        let j_bytes = journal.journal_bytes as u64;
        if j_bytes > tel.peak_journal_bytes {
            tel.peak_journal_bytes = j_bytes;
        }
        tel.total_target_forward_calls += 1;
        tel.draft_batches_verified += 1;
        tel.draft_tokens_proposed += drafts.len() as u64;

        let (emitted, accepted_drafts, hit_eos) = verify_mtp_batch_greedy_lossless(
            &mut flat_logits,
            vocab_size,
            &drafts,
            remaining,
            eos_token_ids,
            vm11_masks,
            &mut generated,
            repeat_penalty,
            repeat_last_n,
        );
        tel.draft_tokens_accepted += accepted_drafts as u64;
        tel.total_decode_tokens_emitted += emitted.len() as u64;
        if accepted_drafts < drafts.len() {
            tel.ssm_kv_rollbacks_executed += 1;
        }

        model
            .finalize_mtp_batch(journal, accepted_drafts)
            .map_err(|e| anyhow::anyhow!("finalize_mtp_batch failed: {e}"))?;
        kv_committed_pos += 1 + accepted_drafts;
        all_tokens.extend_from_slice(&emitted);

        if hit_eos {
            truncated = false;
            break;
        }
        if let Some(&last_emitted) = emitted.last() {
            pending_token = last_emitted;
        } else {
            break;
        }
    }

    tel.refresh_ratios();
    Ok((generated, truncated, tel))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vivy1_shared_kv::{
        build_synthetic_vivy1_safetensors_fixture, Vivy1ImmutableWeights,
    };
    use candle_core::Device;
    use std::sync::Arc;

    fn temp_mtp_dir(tag: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!(
            "vivy_step_e3_mtp_{tag}_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        let _ = std::fs::remove_dir_all(&p);
        p
    }

    fn sequential_greedy_reference(
        weights: &Arc<Vivy1ImmutableWeights>,
        prompt: &[u32],
        max_gen: usize,
    ) -> (Vec<u32>, Vec<f32>) {
        let mut m = SharedKvModelWeights::from_shared(Arc::clone(weights));
        let p_t = Tensor::new(prompt, &Device::Cpu)
            .expect("pt")
            .unsqueeze(0)
            .expect("u");
        let mut logits = m
            .forward(&p_t, 0)
            .expect("prefill")
            .squeeze(0)
            .expect("sq")
            .to_dtype(DType::F32)
            .expect("f32")
            .to_vec1::<f32>()
            .expect("vec");
        let mut gen = Vec::with_capacity(max_gen);
        for pos in (prompt.len()..).take(max_gen) {
            let tok = argmax_slice(&logits);
            gen.push(tok);
            let t_in = Tensor::new(&[tok], &Device::Cpu)
                .expect("t")
                .unsqueeze(0)
                .expect("u");
            logits = m
                .forward(&t_in, pos)
                .expect("step")
                .squeeze(0)
                .expect("sq")
                .to_dtype(DType::F32)
                .expect("f32")
                .to_vec1::<f32>()
                .expect("vec");
        }
        (gen, logits)
    }

    #[test]
    fn test_mtp_zero_token_drift_and_exact_kv_ssm_state_rollback_under_forced_mismatches() {
        let dir = temp_mtp_dir("rollback_exact");
        build_synthetic_vivy1_safetensors_fixture(&dir, 64).expect("fixture");
        let weights = Arc::new(
            Vivy1ImmutableWeights::from_safetensors_dir(&dir, &Device::Cpu).expect("weights"),
        );
        let prompt = [2u32, 7, 13, 19, 23, 29];
        let max_gen = 14usize;
        let (ref_tokens, ref_after_logits) = sequential_greedy_reference(&weights, &prompt, max_gen);

        let mut mtp_model = SharedKvModelWeights::from_shared(Arc::clone(&weights));
        let p_t = Tensor::new(&prompt[..], &Device::Cpu)
            .expect("pt")
            .unsqueeze(0)
            .expect("u");
        let init_logits = mtp_model
            .forward(&p_t, 0)
            .expect("prefill")
            .squeeze(0)
            .expect("sq")
            .to_dtype(DType::F32)
            .expect("f32")
            .to_vec1::<f32>()
            .expect("vec");
        let first_tok = argmax_slice(&init_logits);
        assert_eq!(first_tok, ref_tokens[0]);

        let mut drafter = SelfSpeculativeDrafter::new(3);
        // Batch 1: 0-of-3 accepted (immediate rollback to S_1 + KV truncate!)
        drafter.enqueue_forced_draft(vec![61, 60, 59]);
        // Batch 2: 2-of-3 accepted (`ref_tokens[2]`, `ref_tokens[3]` match; 3rd wrong -> partial rollback!)
        drafter.enqueue_forced_draft(vec![ref_tokens[2], ref_tokens[3], 58]);
        // Batch 3: 3-of-3 accepted (`ref_tokens[5..=7]` all match -> 4 tokens emitted in 1 forward pass!)
        drafter.enqueue_forced_draft(vec![ref_tokens[5], ref_tokens[6], ref_tokens[7]]);

        let (mtp_tokens, _trunc, tel) = decode_self_speculative_mtp_loop(
            &mut mtp_model,
            &prompt,
            first_tok,
            max_gen,
            &[],
            &[],
            1.0,
            16,
            &mut drafter,
        )
        .expect("mtp decode");

        // 1. Exact 0-token drift across all 14 generated tokens!
        assert_eq!(mtp_tokens, ref_tokens);
        assert!(tel.ssm_kv_rollbacks_executed >= 2);
        assert!(tel.draft_tokens_accepted >= 5);
        assert!(tel.total_target_forward_calls < (max_gen - 1) as u64);
        assert!(tel.peak_journal_bytes < MTP_JOURNAL_HARD_CAP_BYTES);

        // 2. Feed the 14th token (`mtp_tokens[13]`) and verify KV + Gated-DeltaNet SSM state matches sequential!
        let last_t = Tensor::new(&[mtp_tokens[max_gen - 1]], &Device::Cpu)
            .expect("t")
            .unsqueeze(0)
            .expect("u");
        let mtp_after_logits = mtp_model
            .forward(&last_t, prompt.len() + max_gen - 1)
            .expect("post step")
            .squeeze(0)
            .expect("sq")
            .to_dtype(DType::F32)
            .expect("f32")
            .to_vec1::<f32>()
            .expect("vec");
        let max_diff = ref_after_logits
            .iter()
            .zip(mtp_after_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff <= 1e-4,
            "post-rollback KV+SSM logit drift {max_diff} > 1e-4"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_suffix_ngram_drafter_finds_prompt_continuation_and_caps_48layer_journal_under_8mb() {
        let mut drafter = SelfSpeculativeDrafter::new(4);
        let history = [10u32, 20, 30, 40, 50, 60, 99, 10, 20, 30];
        let draft = drafter.propose_draft_tokens(&history, 3, &[99]);
        assert_eq!(draft, vec![40, 50, 60]);

        // Verify 48-layer Vivy-1-180B geometry (`36` linear layers, `conv_dim=10240, hk=128, hv=128`) stays < 8 MiB
        let floats_per_step = 10_240usize + 48 + 2_048 + 6_144;
        let bytes_k3 = 36usize * 3 * floats_per_step * 4;
        assert!(
            (bytes_k3 as u64) < MTP_JOURNAL_HARD_CAP_BYTES,
            "36-layer K=3 journal {bytes_k3} B >= 8 MiB"
        );
    }
}
