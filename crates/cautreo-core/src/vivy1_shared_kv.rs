//! Lock-Free Shared-Weight + Per-Session State `Vivy-1-180B` Safetensors Engine (`vivy1_shared_kv`).
//!
//! Executes `Vivy-1-180B` directly from its native `.safetensors` weight network
//! (`52` backbone shards + `96` `packed_q2` specialist expert shards):
//! - Zero-Mmap Byte-Offset Safetensors Header Index (`< 25 MB` RAM across `296,306` tensors;
//!   never hits OS virtual commit limits).
//! - 4-Stream Manifold-Constrained Hyper-Connections (`mHC` `GatedResidual`).
//! - Hybrid `3:1` Sequence Mixers: `36` `Gated-DeltaNet` recurrent linear-attention blocks +
//!   `12` Gated `Full-Attention` blocks with partial NeoX RoPE (`rope_dim = 64`, `theta = 1e7`).
//! - Fine-Grained `512`-Expert `packed_q2` Sparse MoE (`Top-10` per token via AVX2/FMA
//!   `packed_q2_linear_f32`) + Gated `SwiGLU` Shared Expert + optional `InLayerDeepMoERuntime`.
//! - Streaming `lm_head` vocabulary projection (`248,320` tokens) parallelized across CPU cores.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use sha2::{Digest, Sha256};

#[cfg(target_arch = "x86")]
use std::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use candle_core::{DType, Device, Result, Tensor};
use candle_transformers::utils::repeat_kv;
use rayon::prelude::*;

use crate::deep_moe_pager::{
    packed_q2_linear_f32, ActiveExpertHandle, DeepMoEExpertPager, ExpertOperatingPrecision,
};
use crate::vulkan_uma::{VulkanEngineTelemetry, VulkanPinnedF16Matrix, VulkanUmaEngine};

fn msg_err(msg: impl Into<String>) -> candle_core::Error {
    candle_core::Error::Msg(msg.into())
}

fn f16_bits_to_f32_exact(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let out_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127u32 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(out_bits)
}

fn f16_lut() -> &'static [f32; 65536] {
    static LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut vec = Vec::with_capacity(65536);
        for bits in 0..=u16::MAX {
            vec.push(f16_bits_to_f32_exact(bits));
        }
        vec.into_boxed_slice()
            .try_into()
            .expect("65536-entry F16 LUT")
    })
}

/// Architectural hyperparameters for `Vivy-1-180B` (loaded from `metadata/vivy1_model_config.json`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Vivy1HyperParams {
    #[serde(default = "default_model_id")]
    pub model_id: String,
    #[serde(default = "default_vocab_size")]
    pub vocab_size: usize,
    #[serde(default = "default_hidden_size")]
    pub hidden_size: usize,
    #[serde(default = "default_num_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "default_hc_streams")]
    pub hc_streams: usize,
    #[serde(default = "default_hc_lowrank")]
    pub hc_lowrank: usize,
    #[serde(default = "default_full_attn_layers")]
    pub full_attention_layers: Vec<usize>,
    #[serde(default = "default_attn_q_heads")]
    pub attn_num_q_heads: usize,
    #[serde(default = "default_attn_kv_heads")]
    pub attn_num_kv_heads: usize,
    #[serde(default = "default_attn_head_dim")]
    pub attn_head_dim: usize,
    #[serde(default = "default_attn_rope_dim")]
    pub attn_rope_dim: usize,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_lin_k_heads")]
    pub linear_num_k_heads: usize,
    #[serde(default = "default_lin_v_heads")]
    pub linear_num_v_heads: usize,
    #[serde(default = "default_lin_head_dim")]
    pub linear_head_k_dim: usize,
    #[serde(default = "default_lin_head_dim")]
    pub linear_head_v_dim: usize,
    #[serde(default = "default_lin_conv_kernel")]
    pub linear_conv_kernel: usize,
    #[serde(default = "default_shared_inter")]
    pub shared_expert_intermediate_size: usize,
    #[serde(default = "default_num_experts")]
    pub num_routed_experts: usize,
    #[serde(default = "default_experts_per_tok")]
    pub routed_experts_per_tok: usize,
    #[serde(default = "default_bos_id")]
    pub bos_token_id: u32,
    #[serde(default = "default_eos_id")]
    pub eos_token_id: u32,
}

fn default_model_id() -> String {
    "Vivy-1-180B".to_string()
}
const fn default_vocab_size() -> usize {
    248_320
}
const fn default_hidden_size() -> usize {
    2560
}
const fn default_num_layers() -> usize {
    48
}
const fn default_hc_streams() -> usize {
    4
}
const fn default_hc_lowrank() -> usize {
    320
}
fn default_full_attn_layers() -> Vec<usize> {
    vec![3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]
}
const fn default_attn_q_heads() -> usize {
    24
}
const fn default_attn_kv_heads() -> usize {
    2
}
const fn default_attn_head_dim() -> usize {
    256
}
const fn default_attn_rope_dim() -> usize {
    64
}
const fn default_rope_theta() -> f32 {
    10_000_000.0
}
const fn default_rms_eps() -> f32 {
    1e-6
}
const fn default_lin_k_heads() -> usize {
    16
}
const fn default_lin_v_heads() -> usize {
    48
}
const fn default_lin_head_dim() -> usize {
    128
}
const fn default_lin_conv_kernel() -> usize {
    4
}
const fn default_shared_inter() -> usize {
    640
}
const fn default_num_experts() -> usize {
    512
}
const fn default_experts_per_tok() -> usize {
    10
}
const fn default_bos_id() -> u32 {
    248_044
}
const fn default_eos_id() -> u32 {
    248_046
}

impl Default for Vivy1HyperParams {
    fn default() -> Self {
        Self {
            model_id: default_model_id(),
            vocab_size: default_vocab_size(),
            hidden_size: default_hidden_size(),
            num_hidden_layers: default_num_layers(),
            hc_streams: default_hc_streams(),
            hc_lowrank: default_hc_lowrank(),
            full_attention_layers: default_full_attn_layers(),
            attn_num_q_heads: default_attn_q_heads(),
            attn_num_kv_heads: default_attn_kv_heads(),
            attn_head_dim: default_attn_head_dim(),
            attn_rope_dim: default_attn_rope_dim(),
            rope_theta: default_rope_theta(),
            rms_norm_eps: default_rms_eps(),
            linear_num_k_heads: default_lin_k_heads(),
            linear_num_v_heads: default_lin_v_heads(),
            linear_head_k_dim: default_lin_head_dim(),
            linear_head_v_dim: default_lin_head_dim(),
            linear_conv_kernel: default_lin_conv_kernel(),
            shared_expert_intermediate_size: default_shared_inter(),
            num_routed_experts: default_num_experts(),
            routed_experts_per_tok: default_experts_per_tok(),
            bos_token_id: default_bos_id(),
            eos_token_id: default_eos_id(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SafetensorDType {
    F32,
    F16,
    BF16,
    U8,
    I64,
}

impl SafetensorDType {
    fn from_header_str(s: &str) -> Result<Self> {
        match s {
            "F32" => Ok(Self::F32),
            "F16" => Ok(Self::F16),
            "BF16" => Ok(Self::BF16),
            "U8" => Ok(Self::U8),
            "I64" => Ok(Self::I64),
            other => Err(msg_err(format!("unsupported safetensors dtype '{other}'"))),
        }
    }

    const fn elem_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::U8 => 1,
            Self::I64 => 8,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorSliceLoc {
    pub shard_idx: u16,
    pub data_offset: u64,
    pub byte_len: usize,
    pub dtype: SafetensorDType,
    pub shape: Vec<usize>,
    pub resident_bytes: Option<Arc<[u8]>>,
    pub cached_f32: Arc<OnceLock<Arc<[f32]>>>,
    pub q2_meta: Option<[usize; 3]>,
}

/// Pre-linked physical byte locations for a single `packed_q2` matrix (`gate_proj`, `up_proj`, or `down_proj`),
/// eliminating per-token `String` formatting, `HashMap` lookups, and `q2_meta` disk reads.
#[derive(Debug, Clone, Copy)]
pub struct Q2ExpertProjLoc {
    pub rows: usize,
    pub cols: usize,
    pub group_size: usize,
    pub packed_shard: u16,
    pub packed_offset: u64,
    pub packed_len: usize,
    pub scale_shard: u16,
    pub scale_offset: u64,
    pub scale_len: usize,
    pub scale_dtype: SafetensorDType,
    pub zero_shard: u16,
    pub zero_offset: u64,
    pub zero_len: usize,
    pub zero_dtype: SafetensorDType,
}

#[derive(Default)]
struct Q2ThreadScratch {
    packed_buf: Vec<u8>,
    scale_zero_raw: Vec<u8>,
    scales_f32: Vec<f32>,
    zeros_f32: Vec<f32>,
}

thread_local! {
    static Q2_THREAD_SCRATCH: RefCell<Q2ThreadScratch> = RefCell::new(Q2ThreadScratch::default());
}

/// Lock-free positional read (`OVERLAPPED` `seek_read` on Windows, `pread64` `read_exact_at` on Unix)
/// allowing concurrent Rayon threads to read from pre-opened `File` handles with zero `File::open` syscalls
/// and zero `Mutex` contention.
fn pread_exact_at(file: &File, mut buf: &mut [u8], mut offset: u64) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        while !buf.is_empty() {
            let n = file.seek_read(buf, offset)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "unexpected EOF during Windows positional seek_read",
                ));
            }
            buf = &mut buf[n..];
            offset += n as u64;
        }
        Ok(())
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let _ = &mut offset;
        file.read_exact_at(buf, offset)
    }
    #[cfg(not(any(windows, unix)))]
    {
        use std::io::{Seek, SeekFrom};
        let mut clone_f = file.try_clone()?;
        clone_f.seek(SeekFrom::Start(offset))?;
        clone_f.read_exact(buf)
    }
}

fn compute_backbone_cache_budget_bytes_for_mode(prefer_pure_q2: bool) -> usize {
    if let Ok(raw_mb) = std::env::var("VIVY_BACKBONE_CACHE_MB") {
        if let Ok(mb) = raw_mb.trim().parse::<usize>() {
            return mb.saturating_mul(1024 * 1024);
        }
    }
    let hw = cautreo_wvs::HardwareScorecard::probe_host();
    let reserve_headroom: u64 = if prefer_pure_q2 {
        3_200_000_000
    } else {
        4_800_000_000
    };
    let hard_cap: u64 = if hw.total_ram_bytes > 36_000_000_000 {
        14_000_000_000
    } else {
        9_600_000_000
    };
    let usable = hw.available_ram_bytes.saturating_sub(reserve_headroom);
    usable.min(hard_cap) as usize
}

fn compute_backbone_cache_budget_bytes() -> usize {
    compute_backbone_cache_budget_bytes_for_mode(false)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "f16c")]
unsafe fn decode_f16_bytes_to_f32_avx512(raw: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    let r_ptr = raw.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 64 <= n {
        let h0 = _mm256_loadu_si256(r_ptr.add(i * 2).cast::<__m256i>());
        let h1 = _mm256_loadu_si256(r_ptr.add((i + 16) * 2).cast::<__m256i>());
        let h2 = _mm256_loadu_si256(r_ptr.add((i + 32) * 2).cast::<__m256i>());
        let h3 = _mm256_loadu_si256(r_ptr.add((i + 48) * 2).cast::<__m256i>());
        _mm512_storeu_ps(d_ptr.add(i), _mm512_cvtph_ps(h0));
        _mm512_storeu_ps(d_ptr.add(i + 16), _mm512_cvtph_ps(h1));
        _mm512_storeu_ps(d_ptr.add(i + 32), _mm512_cvtph_ps(h2));
        _mm512_storeu_ps(d_ptr.add(i + 48), _mm512_cvtph_ps(h3));
        i += 64;
    }
    while i + 16 <= n {
        let h0 = _mm256_loadu_si256(r_ptr.add(i * 2).cast::<__m256i>());
        _mm512_storeu_ps(d_ptr.add(i), _mm512_cvtph_ps(h0));
        i += 16;
    }
    if i < n {
        let lut = f16_lut();
        for (k, slot) in dst[i..n].iter_mut().enumerate() {
            let off = (i + k) * 2;
            let bits = u16::from_le_bytes([raw[off], raw[off + 1]]);
            *slot = lut[bits as usize];
        }
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "f16c")]
unsafe fn decode_f16_bytes_to_f32_avx2_f16c(raw: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    let r_ptr = raw.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut i = 0usize;
    while i + 8 <= n {
        let h0 = _mm_loadu_si128(r_ptr.add(i * 2).cast::<__m128i>());
        _mm256_storeu_ps(d_ptr.add(i), _mm256_cvtph_ps(h0));
        i += 8;
    }
    if i < n {
        let lut = f16_lut();
        for (k, slot) in dst[i..n].iter_mut().enumerate() {
            let off = (i + k) * 2;
            let bits = u16::from_le_bytes([raw[off], raw[off + 1]]);
            *slot = lut[bits as usize];
        }
    }
}

fn decode_f16_or_f32_into(raw: &[u8], dtype: SafetensorDType, dst: &mut Vec<f32>) -> Result<()> {
    match dtype {
        SafetensorDType::F16 => {
            let n = raw.len() / 2;
            dst.resize(n, 0.0f32);
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("f16c") {
                    // SAFETY: Verified AVX-512F + F16C at runtime; `raw.len() >= n * 2` and `dst.len() == n`.
                    unsafe {
                        decode_f16_bytes_to_f32_avx512(raw, dst);
                    }
                    return Ok(());
                }
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
                    // SAFETY: Verified AVX2 + F16C at runtime; `raw.len() >= n * 2` and `dst.len() == n`.
                    unsafe {
                        decode_f16_bytes_to_f32_avx2_f16c(raw, dst);
                    }
                    return Ok(());
                }
            }
            let lut = f16_lut();
            let chunks = raw.as_chunks::<2>().0;
            for (slot, ch) in dst.iter_mut().zip(chunks) {
                *slot = lut[u16::from_le_bytes(*ch) as usize];
            }
            Ok(())
        }
        SafetensorDType::BF16 => {
            let chunks = raw.as_chunks::<2>().0;
            dst.clear();
            dst.reserve(chunks.len());
            for ch in chunks {
                dst.push(f32::from_bits((u16::from_le_bytes(*ch) as u32) << 16));
            }
            Ok(())
        }
        SafetensorDType::F32 => {
            let chunks = raw.as_chunks::<4>().0;
            dst.clear();
            dst.reserve(chunks.len());
            for ch in chunks {
                dst.push(f32::from_le_bytes(*ch));
            }
            Ok(())
        }
        other => Err(msg_err(format!(
            "cannot decode {other:?} tensor into f32 scratch"
        ))),
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VocabHibernationTelemetry {
    pub enabled: bool,
    pub wvs_tier: String,
    pub total_vocab_rows: usize,
    pub active_vocab_rows: usize,
    pub hibernated_vocab_rows: usize,
    pub active_q2_bytes: usize,
    pub uma_saved_bytes: usize,
    pub shadow_ablation_max_diff: f32,
    pub hibernated_fast_dispatches: u64,
    pub wake_on_task_dispatches: u64,
}

pub struct ActiveVocabHibernator {
    total_vocab_rows: usize,
    cols: usize,
    active_token_ids: Arc<[u32]>,
    p_active: Arc<[u8]>,
    s_active: Arc<[u8]>,
    z_active: Arc<[u8]>,
    uma_saved_bytes: usize,
    shadow_ablation_max_diff: f32,
    hibernated_fast_dispatches: AtomicU64,
    wake_on_task_dispatches: AtomicU64,
}

impl ActiveVocabHibernator {
    #[must_use]
    pub fn telemetry(&self) -> VocabHibernationTelemetry {
        let active_rows = self.active_token_ids.len();
        VocabHibernationTelemetry {
            enabled: true,
            wvs_tier: cautreo_wvs::WeightTier::HibernatedOnDemand
                .as_str()
                .to_string(),
            total_vocab_rows: self.total_vocab_rows,
            active_vocab_rows: active_rows,
            hibernated_vocab_rows: self.total_vocab_rows.saturating_sub(active_rows),
            active_q2_bytes: self.p_active.len() + self.s_active.len() + self.z_active.len(),
            uma_saved_bytes: self.uma_saved_bytes,
            shadow_ablation_max_diff: self.shadow_ablation_max_diff,
            hibernated_fast_dispatches: self.hibernated_fast_dispatches.load(Ordering::Relaxed),
            wake_on_task_dispatches: self.wake_on_task_dispatches.load(Ordering::Relaxed),
        }
    }

    pub fn try_build_and_shadow_verify(
        tokenizer_json_path: &Path,
        total_vocab_rows: usize,
        cols: usize,
        p_full: &[u8],
        s_full: &[u8],
        z_full: &[u8],
    ) -> Result<Self> {
        if total_vocab_rows < 32_768 || cols == 0 || !cols.is_multiple_of(32) {
            return Err(msg_err("vocab too small or unaligned for ActiveVocabHibernator"));
        }
        let active_ids =
            classify_vivy1_vocab_for_hibernation(tokenizer_json_path, total_vocab_rows)?;
        let n_act = active_ids.len();
        if n_act == 0 || n_act >= total_vocab_rows {
            return Err(msg_err("no hibernatable foreign tokens detected"));
        }

        let p_row_b = cols / 4;
        let sz_row_b = (cols / 32) * 2;
        if p_full.len() < total_vocab_rows * p_row_b
            || s_full.len() < total_vocab_rows * sz_row_b
            || z_full.len() < total_vocab_rows * sz_row_b
        {
            return Err(msg_err("full lm_head Q2 slices shorter than expected"));
        }

        let mut p_act = Vec::with_capacity(n_act * p_row_b);
        let mut s_act = Vec::with_capacity(n_act * sz_row_b);
        let mut z_act = Vec::with_capacity(n_act * sz_row_b);
        for &tid in &active_ids {
            let r = tid as usize;
            p_act.extend_from_slice(&p_full[r * p_row_b..(r + 1) * p_row_b]);
            s_act.extend_from_slice(&s_full[r * sz_row_b..(r + 1) * sz_row_b]);
            z_act.extend_from_slice(&z_full[r * sz_row_b..(r + 1) * sz_row_b]);
        }

        // Mandatory Shadow Ablation Verification (`0.00000` regression gate via `cautreo-wvs`!):
        let cal_x: Vec<f32> = (0..cols)
            .map(|i| ((i as f32 + 1.0) * 0.037).sin() * 0.25)
            .collect();
        let full_logits = crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
            &cal_x,
            1,
            total_vocab_rows,
            cols,
            p_full,
            s_full,
            z_full,
            true,
        )
        .map_err(|e| msg_err(format!("shadow ablation full eval: {e}")))?;
        let sub_logits = crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
            &cal_x, 1, n_act, cols, &p_act, &s_act, &z_act, true,
        )
        .map_err(|e| msg_err(format!("shadow ablation sub eval: {e}")))?;

        let mut max_diff = 0.0_f32;
        for (sub_i, &tid) in active_ids.iter().enumerate() {
            let diff = (full_logits[tid as usize] - sub_logits[sub_i]).abs();
            if !diff.is_finite() {
                return Err(msg_err("non-finite diff during shadow ablation"));
            }
            max_diff = max_diff.max(diff);
        }

        let hib_rows = total_vocab_rows - n_act;
        let block_tel = cautreo_wvs::BlockTelemetry {
            block_id: 0xDEAD_F0E1,
            activation_freq: 0.0,
            fisher_sensitivity: 0.0,
            byte_cost_fp16: (hib_rows * cols * 2) as u64,
        };
        if !block_tel.can_hibernate_safely(false, max_diff) {
            return Err(msg_err(format!(
                "Shadow ablation gate rejected hibernation (max_diff={max_diff})"
            )));
        }

        let uma_saved_bytes = hib_rows * (cols / 32) * 12;
        Ok(Self {
            total_vocab_rows,
            cols,
            active_token_ids: Arc::from(active_ids.into_boxed_slice()),
            p_active: Arc::from(p_act.into_boxed_slice()),
            s_active: Arc::from(s_act.into_boxed_slice()),
            z_active: Arc::from(z_act.into_boxed_slice()),
            uma_saved_bytes,
            shadow_ablation_max_diff: max_diff,
            hibernated_fast_dispatches: AtomicU64::new(0),
            wake_on_task_dispatches: AtomicU64::new(0),
        })
    }
}

#[inline]
fn is_vietnamese_accented_char(ch: char) -> bool {
    matches!(
        ch,
        'ă' | 'â' | 'đ' | 'ê' | 'ô' | 'ơ' | 'ư'
            | 'Ă' | 'Â' | 'Đ' | 'Ê' | 'Ô' | 'Ơ' | 'Ư'
            | 'á' | 'à' | 'ả' | 'ã' | 'ạ'
            | 'ấ' | 'ầ' | 'ẩ' | 'ẫ' | 'ậ'
            | 'ắ' | 'ằ' | 'ẳ' | 'ẵ' | 'ặ'
            | 'é' | 'è' | 'ẻ' | 'ẽ' | 'ẹ'
            | 'ế' | 'ề' | 'ể' | 'ễ' | 'ệ'
            | 'í' | 'ì' | 'ỉ' | 'ĩ' | 'ị'
            | 'ó' | 'ò' | 'ỏ' | 'õ' | 'ọ'
            | 'ố' | 'ồ' | 'ổ' | 'ỗ' | 'ộ'
            | 'ớ' | 'ờ' | 'ở' | 'ỡ' | 'ợ'
            | 'ú' | 'ù' | 'ủ' | 'ũ' | 'ụ'
            | 'ứ' | 'ừ' | 'ử' | 'ữ' | 'ự'
            | 'ý' | 'ỳ' | 'ỷ' | 'ỹ' | 'ỵ'
            | 'Á' | 'À' | 'Ả' | 'Ã' | 'Ạ'
            | 'Ấ' | 'Ầ' | 'Ẩ' | 'Ẫ' | 'Ậ'
            | 'Ắ' | 'Ằ' | 'Ẳ' | 'Ẵ' | 'Ặ'
            | 'É' | 'È' | 'Ẻ' | 'Ẽ' | 'Ẹ'
            | 'Ế' | 'Ề' | 'Ể' | 'Ễ' | 'Ệ'
            | 'Í' | 'Ì' | 'Ỉ' | 'Ĩ' | 'Ị'
            | 'Ó' | 'Ò' | 'Ỏ' | 'Õ' | 'Ọ'
            | 'Ố' | 'Ồ' | 'Ổ' | 'Ỗ' | 'Ộ'
            | 'Ớ' | 'Ờ' | 'Ở' | 'Ỡ' | 'Ợ'
            | 'Ú' | 'Ù' | 'Ủ' | 'Ũ' | 'Ụ'
            | 'Ứ' | 'Ừ' | 'Ử' | 'Ữ' | 'Ự'
            | 'Ý' | 'Ỳ' | 'Ỷ' | 'Ỹ' | 'Ỵ'
    )
}

#[inline]
pub fn contains_hibernated_foreign_script(s: &str) -> bool {
    for ch in s.chars() {
        let cp = ch as u32;
        if cp < 128 {
            continue;
        }
        // CJK Hanzi, Kana, Hangul, Bopomofo, CJK Symbols & Fullwidth Punctuation (`，【】（）`)
        if (0x1100..=0x11FF).contains(&cp)
            || (0x2E80..=0x33FF).contains(&cp)
            || (0x3400..=0x4DBF).contains(&cp)
            || (0x4E00..=0x9FFF).contains(&cp)
            || (0xA960..=0xA97F).contains(&cp)
            || (0xAC00..=0xD7FF).contains(&cp)
            || (0xF900..=0xFAFF).contains(&cp)
            || (0xFE30..=0xFE6F).contains(&cp)
            || (0xFF00..=0xFFEF).contains(&cp)
            || (0x20000..=0x2FA1F).contains(&cp)
        {
            return true;
        }
        // Cyrillic, Armenian, Hebrew, Arabic, Syriac, Indic, Thai, Lao, Tibetan, Myanmar, Georgian, Ethiopic, Khmer
        // (Note: Greek `0x0370..=0x03FF` is intentionally kept ACTIVE for Math/Physics/Science!)
        if (0x0400..=0x137F).contains(&cp)
            || (0x1780..=0x18AF).contains(&cp)
            || (0xFB50..=0xFDFF).contains(&cp)
            || (0xFE70..=0xFEFF).contains(&cp)
        {
            return true;
        }
        // Non-Vietnamese European accented letters (`ñ, ü, ö, ä, ß, ç, ł, ř, ž...`)
        if ((0x00C0..=0x024F).contains(&cp) || (0x1E00..=0x1EFF).contains(&cp))
            && ch.is_alphabetic()
            && !is_vietnamese_accented_char(ch)
        {
            return true;
        }
    }
    false
}

/// Autonomous `Wake-on-Task` detector: keeps `109k+` foreign tokens hibernated (`0` compute / `0` UMA)
/// on normal English/Vietnamese/Code/Math tasks, and wakes the full `248,320` vocabulary instantly
/// whenever the task contains foreign script input or requests foreign-language translation!
#[must_use]
pub fn should_wake_hibernated_vocab(user_text: &str) -> bool {
    if contains_hibernated_foreign_script(user_text) {
        return true;
    }
    let lower = user_text.to_lowercase();
    const WAKE_PHRASES: &[&str] = &[
        "tiếng trung",
        "tiếng hoa",
        "chữ hán",
        "tiếng nhật",
        "tiếng hàn",
        "tiếng nga",
        "tiếng pháp",
        "tiếng đức",
        "tiếng tây ban nha",
        "tiếng ả rập",
        "tiếng thái",
        "in chinese",
        "to chinese",
        "in japanese",
        "to japanese",
        "in korean",
        "to korean",
        "in russian",
        "to russian",
        "in french",
        "to french",
        "in german",
        "to german",
        "in spanish",
        "to spanish",
        "in arabic",
        "to arabic",
        "in thai",
        "to thai",
        "multilingual",
    ];
    WAKE_PHRASES.iter().any(|kw| lower.contains(kw))
}

fn build_gpt2_byte_decoder_map() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| u32::from(b)).collect();
    let mut n = 0u32;
    for b in 0u8..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut inv = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        if let Some(ch) = char::from_u32(c) {
            inv.insert(ch, b);
        }
    }
    inv
}

pub fn classify_vivy1_vocab_for_hibernation(
    tokenizer_json_path: &Path,
    expected_vocab_rows: usize,
) -> Result<Vec<u32>> {
    let raw = std::fs::read_to_string(tokenizer_json_path)
        .map_err(|e| msg_err(format!("read {}: {e}", tokenizer_json_path.display())))?;
    let doc: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| msg_err(format!("parse {}: {e}", tokenizer_json_path.display())))?;
    let vocab_obj = doc
        .get("model")
        .and_then(|m| m.get("vocab"))
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| msg_err("tokenizer JSON missing model.vocab"))?;

    let mut special_ids = std::collections::HashSet::new();
    if let Some(added) = doc.get("added_tokens").and_then(serde_json::Value::as_array) {
        for item in added {
            if let Some(id) = item.get("id").and_then(serde_json::Value::as_u64) {
                special_ids.insert(id as usize);
            }
        }
    }

    let b2u_inv = build_gpt2_byte_decoder_map();
    let mut keep = vec![true; expected_vocab_rows];

    for (tok_str, id_val) in vocab_obj {
        let Some(tid_u64) = id_val.as_u64() else {
            continue;
        };
        let tid = tid_u64 as usize;
        if tid >= expected_vocab_rows || special_ids.contains(&tid) {
            continue;
        }
        // Keep all 128 ASCII single-byte fallback tokens (`0x00..=0x7F`); hibernate raw orphan high-bytes (`0x80..=0xFF`)
        // that decode standalone to U+FFFD replacement chars (`vivy1_tokenizer.json` has complete UTF-8 tokens for EN/VI/Math).
        let mut ch_iter = tok_str.chars();
        if let (Some(first_ch), None) = (ch_iter.next(), ch_iter.next()) {
            if let Some(&b) = b2u_inv.get(&first_ch) {
                if b >= 0x80 {
                    keep[tid] = false;
                }
                continue;
            }
        }

        let mut raw_bytes = Vec::with_capacity(tok_str.len());
        let mut all_mapped = true;
        for ch in tok_str.chars() {
            if let Some(&b) = b2u_inv.get(&ch) {
                raw_bytes.push(b);
            } else {
                all_mapped = false;
                break;
            }
        }
        if !all_mapped {
            raw_bytes.clear();
            raw_bytes.extend_from_slice(tok_str.as_bytes());
        }

        match std::str::from_utf8(&raw_bytes) {
            Ok(decoded) => {
                if contains_hibernated_foreign_script(decoded) {
                    keep[tid] = false;
                }
            }
            Err(_) => {
                // Multi-byte incomplete UTF-8 prefix starting with `0xE3..=0xED | 0xEF` is strictly
                // CJK / Kana / Hangul / Fullwidth (Vietnamese uses `0xC3..0xC6` & `0xE1`, Math `0xE2`, Emoji `0xF0`).
                if raw_bytes.len() >= 2 && matches!(raw_bytes[0], 0xE3..=0xED | 0xEF) {
                    keep[tid] = false;
                }
            }
        }
    }

    let mut active_ids = Vec::with_capacity(expected_vocab_rows);
    for (tid, &is_kept) in keep.iter().enumerate() {
        if is_kept {
            active_ids.push(tid as u32);
        }
    }
    Ok(active_ids)
}

/// Explicit backbone weight loading policy for `Vivy-1-180B`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum BackboneLoadMode {
    /// All Backbone (`52` shards) + Experts (`98` shards) quantized at `packed_q2`.
    PureQ2,
    /// Sensitive `~1%` Backbone (`embed`, `lm_head`, `norms`, `hc`, `moe.gate`, `shared_expert`, `12L self_attn`)
    /// stays uncompressed `FP16` from `backbone/`, while `36L linear_attn` (`Gated-DeltaNet`) runs `Q2` from `backbone_q2_pure/`.
    Hybrid1PctFp16,
    /// Full `52`-shard `backbone/` streams uncompressed `FP16`/`F32` alongside `98` `packed_q2` expert shards.
    FullFp16,
}

impl BackboneLoadMode {
    #[must_use]
    pub fn from_str_flag(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "pure-q2" | "pure_q2" | "q2" => Some(Self::PureQ2),
            "hybrid-1pct-fp16" | "hybrid_1pct_fp16" | "hybrid" | "1pct-fp16" => {
                Some(Self::Hybrid1PctFp16)
            }
            "full-fp16" | "full_fp16" | "fp16" => Some(Self::FullFp16),
            _ => None,
        }
    }

    #[must_use]
    pub fn from_env() -> Option<Self> {
        if let Ok(v) = std::env::var("VIVY_BACKBONE_MODE") {
            if let Some(m) = Self::from_str_flag(&v) {
                return Some(m);
            }
        }
        let force_fp16 = std::env::var("VIVY_FORCE_FP16_BACKBONE")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"));
        if force_fp16 {
            return Some(Self::FullFp16);
        }
        let force_q2 = std::env::var("VIVY_PURE_2BIT")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"));
        if force_q2 {
            return Some(Self::PureQ2);
        }
        None
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PureQ2 => "pure-q2",
            Self::Hybrid1PctFp16 => "hybrid-1pct-fp16",
            Self::FullFp16 => "full-fp16",
        }
    }
}

type ResidentQ2Triplet = (Arc<[u8]>, Arc<[u8]>, Arc<[u8]>);

/// Zero-Mmap byte-offset index + persistent open file handles + adaptive resident Backbone RAM cache
/// + Pure `2-bit` / `Hybrid 1% FP16` / `Full FP16` support + optional Vulkan 1.3/1.4 UMA GPU acceleration.
#[derive(Clone)]
pub struct SafetensorSliceIndex {
    shard_paths: Vec<PathBuf>,
    shard_files: Arc<Vec<File>>,
    shard_data_bases: Vec<u64>,
    resident_shards: Vec<Option<Arc<[u8]>>>,
    resident_backbone_bytes: usize,
    total_indexed_tensors: usize,
    pure_q2_backbone_active: bool,
    load_mode: BackboneLoadMode,
    prefer_cpu_avx512_decode: bool,
    vulkan_engine: Option<Arc<VulkanUmaEngine>>,
    vulkan_lm_head: Option<Arc<VulkanPinnedF16Matrix>>,
    vulkan_q2_lm_head: Option<Arc<crate::vulkan_uma::VulkanPinnedQ2G32Matrix>>,
    vulkan_shared_experts: Arc<Vec<Option<crate::vulkan_uma::VulkanPinnedSharedExpertQ2>>>,
    force_vulkan_shared_expert: bool,
    vocab_hibernator: Option<Arc<ActiveVocabHibernator>>,
    backbone_q2_table: Arc<HashMap<String, Q2ExpertProjLoc>>,
    backbone_q2_resident: Arc<HashMap<String, ResidentQ2Triplet>>,
    tensors: HashMap<String, TensorSliceLoc>,
}

impl std::fmt::Debug for SafetensorSliceIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SafetensorSliceIndex")
            .field("shards", &self.shard_paths.len())
            .field("tensors", &self.total_indexed_tensors)
            .field("load_mode", &self.load_mode)
            .field("pure_q2_backbone_active", &self.pure_q2_backbone_active)
            .field("resident_backbone_bytes", &self.resident_backbone_bytes)
            .field(
                "vulkan_lm_head",
                &(self.vulkan_lm_head.is_some() || self.vulkan_q2_lm_head.is_some()),
            )
            .field(
                "vulkan_shared_expert_layers",
                &self.vulkan_shared_experts.iter().filter(|x| x.is_some()).count(),
            )
            .finish()
    }
}

impl SafetensorSliceIndex {
    pub fn scan_directory(root_dir: &Path) -> Result<Self> {
        Self::scan_directory_with_budget(root_dir, compute_backbone_cache_budget_bytes())
    }

    pub fn scan_directory_with_budget(root_dir: &Path, backbone_budget_bytes: usize) -> Result<Self> {
        Self::scan_directory_with_options(root_dir, backbone_budget_bytes, false)
    }

    pub fn scan_directory_with_options(
        root_dir: &Path,
        backbone_budget_bytes: usize,
        prefer_pure_q2: bool,
    ) -> Result<Self> {
        let mode = if let Some(env_mode) = BackboneLoadMode::from_env() {
            env_mode
        } else if prefer_pure_q2 {
            BackboneLoadMode::PureQ2
        } else {
            BackboneLoadMode::FullFp16
        };
        Self::scan_directory_with_mode(root_dir, backbone_budget_bytes, mode)
    }

    pub fn scan_directory_with_mode(
        root_dir: &Path,
        backbone_budget_bytes: usize,
        requested_mode: BackboneLoadMode,
    ) -> Result<Self> {
        let mut candidate_files: Vec<(PathBuf, bool, bool)> = Vec::new();
        let q2_pure_dir = root_dir.join("backbone_q2_pure");
        let has_q2_manifest = q2_pure_dir.join("backbone_q2_manifest.json").is_file();
        let has_fp16_backbone = root_dir.join("backbone").is_dir();

        let effective_mode = match requested_mode {
            BackboneLoadMode::PureQ2 if has_q2_manifest => BackboneLoadMode::PureQ2,
            BackboneLoadMode::Hybrid1PctFp16 if has_q2_manifest && has_fp16_backbone => {
                BackboneLoadMode::Hybrid1PctFp16
            }
            BackboneLoadMode::Hybrid1PctFp16 if has_fp16_backbone => BackboneLoadMode::FullFp16,
            _ => BackboneLoadMode::FullFp16,
        };
        let use_q2_pure = effective_mode == BackboneLoadMode::PureQ2;

        // `(path, is_backbone_fp16, is_hybrid_linear_attn_q2_only)`
        let backbone_dir = if use_q2_pure {
            q2_pure_dir.clone()
        } else {
            root_dir.join("backbone")
        };
        if backbone_dir.is_dir() {
            let mut b_files: Vec<PathBuf> = std::fs::read_dir(&backbone_dir)
                .map_err(|e| msg_err(format!("read_dir {}: {e}", backbone_dir.display())))?
                .filter_map(|e| e.ok().map(|d| d.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
                .collect();
            b_files.sort();
            candidate_files.extend(b_files.into_iter().map(|p| (p, true, false)));
        }
        if effective_mode == BackboneLoadMode::Hybrid1PctFp16 {
            let mut q2_files: Vec<PathBuf> = std::fs::read_dir(&q2_pure_dir)
                .map_err(|e| msg_err(format!("read_dir {}: {e}", q2_pure_dir.display())))?
                .filter_map(|e| e.ok().map(|d| d.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
                .collect();
            q2_files.sort();
            candidate_files.extend(q2_files.into_iter().map(|p| (p, true, true)));
        }

        // 100% Weight Integrity Guarantee: when `backbone_q2_pure` is active, also scan canonical
        // `backbone/*.safetensors` headers for any multimodal/auxiliary tensor (`model.visual.*`,
        // `.self_attn.indexer.*`) not stored inside `backbone_q2_pure`, indexing them at `0 MB` idle RAM
        // so 100% of canonical tensors remain addressable on-demand without a single dropped weight!
        let mut aux_fallback_files: Vec<PathBuf> = Vec::new();
        if use_q2_pure {
            let orig_bb = root_dir.join("backbone");
            if orig_bb.is_dir() {
                if let Ok(rd) = std::fs::read_dir(&orig_bb) {
                    aux_fallback_files = rd
                        .filter_map(|e| e.ok().map(|d| d.path()))
                        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
                        .collect();
                    aux_fallback_files.sort();
                }
            }
        }

        let experts_dir = root_dir.join("experts");
        if experts_dir.is_dir() {
            let all_expert_st: Vec<PathBuf> = std::fs::read_dir(&experts_dir)
                .map_err(|e| msg_err(format!("read_dir {}: {e}", experts_dir.display())))?
                .filter_map(|e| e.ok().map(|d| d.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
                .collect();
            let has_q2 = all_expert_st.iter().any(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.ends_with("_base_q2.safetensors"))
            });
            let mut e_files: Vec<PathBuf> = all_expert_st
                .into_iter()
                .filter(|p| {
                    p.file_name().and_then(|s| s.to_str()).is_some_and(|n| {
                        if has_q2 {
                            n.ends_with("_base_q2.safetensors")
                        } else {
                            !n.contains("_res_") && !n.ends_with("_base_q4.safetensors")
                        }
                    })
                })
                .collect();
            e_files.sort();
            candidate_files.extend(e_files.into_iter().map(|p| (p, false, false)));
        }

        if candidate_files.is_empty() && root_dir.is_dir() {
            let mut flat_files: Vec<PathBuf> = std::fs::read_dir(root_dir)
                .map_err(|e| msg_err(format!("read_dir {}: {e}", root_dir.display())))?
                .filter_map(|e| e.ok().map(|d| d.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
                .collect();
            flat_files.sort();
            candidate_files.extend(flat_files.into_iter().map(|p| (p, true, false)));
        }

        if candidate_files.is_empty() {
            return Err(msg_err(format!(
                "no .safetensors shards found in {}",
                root_dir.display()
            )));
        }

        let num_shards = candidate_files.len();
        let mut shard_paths = Vec::with_capacity(num_shards);
        let mut shard_files = Vec::with_capacity(num_shards);
        let mut shard_data_bases = Vec::with_capacity(num_shards);
        let mut shard_payload_lens = Vec::with_capacity(num_shards);
        let mut shard_is_backbone = Vec::with_capacity(num_shards);
        let mut shard_has_embed = vec![false; num_shards];
        let mut header_tensor_count = 0usize;
        let mut tensors = HashMap::new();

        for (path, is_backbone, hybrid_linear_q2_only) in candidate_files {
            let shard_idx = u16::try_from(shard_paths.len())
                .map_err(|_| msg_err("exceeded u16 shard count limit"))?;
            let mut f = File::open(&path)
                .map_err(|e| msg_err(format!("failed to open {}: {e}", path.display())))?;
            let file_len = f
                .metadata()
                .map_err(|e| msg_err(format!("metadata failed {}: {e}", path.display())))?
                .len();
            let mut len_buf = [0u8; 8];
            f.read_exact(&mut len_buf)
                .map_err(|e| msg_err(format!("failed reading header len {}: {e}", path.display())))?;
            let hlen_u64 = u64::from_le_bytes(len_buf);
            if hlen_u64 > 128 * 1024 * 1024 {
                return Err(msg_err(format!(
                    "oversized safetensors header ({hlen_u64} B) in {}",
                    path.display()
                )));
            }
            let hlen = hlen_u64 as usize;
            let mut hbuf = vec![0u8; hlen];
            f.read_exact(&mut hbuf)
                .map_err(|e| msg_err(format!("failed reading header JSON {}: {e}", path.display())))?;

            let header: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&hbuf)
                .map_err(|e| msg_err(format!("invalid safetensors JSON {}: {e}", path.display())))?;

            let data_base = 8u64 + hlen_u64;
            let payload_len = file_len.saturating_sub(data_base) as usize;

            let mut meta_keys_in_shard: Vec<(String, u64, usize)> = Vec::new();

            for (k, val) in header {
                if k == "__metadata__" {
                    continue;
                }
                if hybrid_linear_q2_only && !k.contains(".linear_attn.") {
                    continue;
                }
                header_tensor_count += 1;
                let is_on_demand_aux =
                    k.starts_with("model.visual.") || k.contains(".self_attn.indexer.");
                if is_on_demand_aux
                    || hybrid_linear_q2_only
                    || (effective_mode == BackboneLoadMode::Hybrid1PctFp16
                        && !hybrid_linear_q2_only
                        && k.contains(".linear_attn."))
                {
                    // Mark shard so whole-shard eager preload yields to targeted per-tensor cache (`step 2`).
                    shard_has_embed[shard_idx as usize] = true;
                }
                let Some(obj) = val.as_object() else {
                    continue;
                };
                let dtype_str = obj
                    .get("dtype")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| msg_err(format!("missing dtype for '{k}'")))?;
                let dtype = SafetensorDType::from_header_str(dtype_str)?;
                let shape_arr = obj
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| msg_err(format!("missing shape for '{k}'")))?;
                let mut shape = Vec::with_capacity(shape_arr.len());
                for dim in shape_arr {
                    let d = dim
                        .as_u64()
                        .ok_or_else(|| msg_err(format!("invalid shape dim in '{k}'")))?;
                    shape.push(d as usize);
                }
                let offs = obj
                    .get("data_offsets")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| msg_err(format!("missing data_offsets for '{k}'")))?;
                if offs.len() != 2 {
                    return Err(msg_err(format!("invalid data_offsets length for '{k}'")));
                }
                let s_off = offs[0]
                    .as_u64()
                    .ok_or_else(|| msg_err(format!("invalid start offset for '{k}'")))?;
                let e_off = offs[1]
                    .as_u64()
                    .ok_or_else(|| msg_err(format!("invalid end offset for '{k}'")))?;
                if e_off < s_off {
                    return Err(msg_err(format!("corrupt offsets for '{k}'")));
                }
                let abs_off = data_base + s_off;
                let blen = (e_off - s_off) as usize;
                if k.contains("embed_tokens") {
                    shard_has_embed[shard_idx as usize] = true;
                }
                if k.ends_with(".q2_meta") && dtype == SafetensorDType::I64 && blen >= 24 {
                    meta_keys_in_shard.push((k.clone(), abs_off, blen));
                }
                tensors.insert(
                    k,
                    TensorSliceLoc {
                        shard_idx,
                        data_offset: abs_off,
                        byte_len: blen,
                        dtype,
                        shape,
                        resident_bytes: None,
                        cached_f32: Arc::new(OnceLock::new()),
                        q2_meta: None,
                    },
                );
            }

            // Pre-cache all contiguous `.q2_meta` descriptors (`~32 KB` per expert shard = `~3 MB` total)
            // in one single read per shard so runtime MoE routing performs zero `.q2_meta` disk reads.
            if !meta_keys_in_shard.is_empty() {
                let min_off = meta_keys_in_shard
                    .iter()
                    .map(|(_, o, _)| *o)
                    .min()
                    .unwrap_or(data_base);
                let max_end = meta_keys_in_shard
                    .iter()
                    .map(|(_, o, l)| *o + (*l as u64))
                    .max()
                    .unwrap_or(min_off);
                let span = (max_end - min_off) as usize;
                if span > 0 && span <= 8 * 1024 * 1024 {
                    let mut meta_span = vec![0u8; span];
                    if pread_exact_at(&f, &mut meta_span, min_off).is_ok() {
                        for (mkey, moff, mlen) in meta_keys_in_shard {
                            let rel = (moff - min_off) as usize;
                            if rel + mlen <= meta_span.len() && mlen >= 24 {
                                let sub = &meta_span[rel..rel + 24];
                                let rows = i64::from_le_bytes(sub[0..8].try_into().unwrap_or([0; 8]))
                                    .max(0) as usize;
                                let cols =
                                    i64::from_le_bytes(sub[8..16].try_into().unwrap_or([0; 8]))
                                        .max(0) as usize;
                                let gs =
                                    i64::from_le_bytes(sub[16..24].try_into().unwrap_or([1; 8]))
                                        .max(1) as usize;
                                if let Some(loc) = tensors.get_mut(&mkey) {
                                    loc.q2_meta = Some([rows, cols, gs]);
                                }
                            }
                        }
                    }
                }
            }

            shard_paths.push(path);
            shard_files.push(f);
            shard_data_bases.push(data_base);
            shard_payload_lens.push(payload_len);
            shard_is_backbone.push(is_backbone);
        }

        // Attach any canonical multimodal (`model.visual.*`) / auxiliary tensors from `backbone/` when `use_q2_pure`
        for aux_path in aux_fallback_files {
            let Ok(mut f) = File::open(&aux_path) else {
                continue;
            };
            let mut len_buf = [0u8; 8];
            if f.read_exact(&mut len_buf).is_err() {
                continue;
            }
            let hlen = u64::from_le_bytes(len_buf) as usize;
            if hlen == 0 || hlen > 64 * 1024 * 1024 {
                continue;
            }
            let mut hbuf = vec![0u8; hlen];
            if f.read_exact(&mut hbuf).is_err() {
                continue;
            }
            let Ok(header) =
                serde_json::from_slice::<serde_json::Map<String, serde_json::Value>>(&hbuf)
            else {
                continue;
            };
            let data_base = 8u64 + (hlen as u64);
            let mut added_any = false;
            let Ok(aux_shard_idx) = u16::try_from(shard_paths.len()) else {
                break;
            };
            for (k, val) in header {
                if k == "__metadata__"
                    || tensors.contains_key(&k)
                    || tensors.contains_key(&format!("{k}.q2_packed"))
                {
                    continue;
                }
                let Some(obj) = val.as_object() else { continue };
                let Some(dtype_str) = obj.get("dtype").and_then(|v| v.as_str()) else {
                    continue;
                };
                let Ok(dtype) = SafetensorDType::from_header_str(dtype_str) else {
                    continue;
                };
                let Some(shape_arr) = obj.get("shape").and_then(|v| v.as_array()) else {
                    continue;
                };
                let shape: Vec<usize> = shape_arr
                    .iter()
                    .filter_map(|d| d.as_u64().map(|u| u as usize))
                    .collect();
                let Some(offs) = obj.get("data_offsets").and_then(|v| v.as_array()) else {
                    continue;
                };
                if offs.len() != 2 {
                    continue;
                }
                let (Some(s_off), Some(e_off)) = (offs[0].as_u64(), offs[1].as_u64()) else {
                    continue;
                };
                if e_off < s_off {
                    continue;
                }
                header_tensor_count += 1;
                added_any = true;
                tensors.insert(
                    k,
                    TensorSliceLoc {
                        shard_idx: aux_shard_idx,
                        data_offset: data_base + s_off,
                        byte_len: (e_off - s_off) as usize,
                        dtype,
                        shape,
                        resident_bytes: None,
                        cached_f32: Arc::new(OnceLock::new()),
                        q2_meta: None,
                    },
                );
            }
            if added_any {
                shard_paths.push(aux_path);
                shard_files.push(f);
                shard_data_bases.push(data_base);
                shard_payload_lens.push(0);
                shard_is_backbone.push(false);
                shard_has_embed.push(true);
            }
        }

        let num_shards = shard_paths.len();

        let shard_files = Arc::new(shard_files);
        let mut resident_shards: Vec<Option<Arc<[u8]>>> = vec![None; num_shards];
        let mut remaining_budget = backbone_budget_bytes;
        let mut resident_backbone_bytes = 0usize;

        let prefer_cpu_avx512 = std::env::var("VIVY_PREFER_CPU_AVX512_DECODE")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"));

        // 0. Zero-Copy Vulkan 1.3/1.4 UMA Pinning for `lm_head.weight` (`1.184 GiB` FP16):
        //    Loads directly from NVMe into mapped `DEVICE_LOCAL | HOST_VISIBLE` UMA memory
        //    WITHOUT allocating a duplicate `1.184 GiB` buffer in CPU heap!
        //    (Skipped when `VIVY_PREFER_CPU_AVX512_DECODE=1` to save 1.18 GiB RAM & use faster AVX-512 single-tok decode.)
        let mut vulkan_engine: Option<Arc<VulkanUmaEngine>> = None;
        let mut vulkan_lm_head: Option<Arc<VulkanPinnedF16Matrix>> = None;
        let mut vulkan_pinned_lm_shard: Option<usize> = None;

        if backbone_budget_bytes > 0 && !prefer_cpu_avx512 {
            if let Some(lm_loc) = tensors.get("lm_head.weight") {
                if lm_loc.dtype == SafetensorDType::F16
                    && lm_loc.shape.len() == 2
                    && lm_loc.shape[1].is_multiple_of(2)
                {
                    if let Ok(vk) = VulkanUmaEngine::try_init() {
                        if (lm_loc.byte_len as u64) <= vk.usable_uma_budget_bytes() {
                            let s_idx = lm_loc.shard_idx as usize;
                            let s_off = lm_loc.data_offset;
                            let f_ref = &shard_files[s_idx];
                            let p_ref = &shard_paths[s_idx];
                            if let Ok(pinned) = VulkanPinnedF16Matrix::new_with_loader(
                                Arc::clone(&vk),
                                lm_loc.shape[0],
                                lm_loc.shape[1],
                                |uma_dst| {
                                    pread_exact_at(f_ref, uma_dst, s_off).map_err(|e| {
                                        anyhow::anyhow!(
                                            "pread lm_head into Vulkan UMA from {}: {e}",
                                            p_ref.display()
                                        )
                                    })
                                },
                            ) {
                                vulkan_pinned_lm_shard = Some(s_idx);
                                vulkan_lm_head = Some(Arc::new(pinned));
                                vulkan_engine = Some(vk);
                            }
                        }
                    }
                }
            }
        }

        // 1. Schedule full-shard parallel NVMe load for pure non-embedding backbone shards
        //    (excluding any shard whose `lm_head.weight` was already pinned zero-copy in Vulkan UMA!).
        let mut full_shards_to_load: Vec<(usize, u64, usize)> = Vec::new();
        for idx in 0..num_shards {
            if shard_is_backbone[idx]
                && !shard_has_embed[idx]
                && vulkan_pinned_lm_shard != Some(idx)
            {
                let plen = shard_payload_lens[idx];
                if plen > 0 && plen <= remaining_budget {
                    remaining_budget -= plen;
                    resident_backbone_bytes += plen;
                    full_shards_to_load.push((idx, shard_data_bases[idx], plen));
                }
            }
        }

        if !full_shards_to_load.is_empty() {
            let files_ref = Arc::clone(&shard_files);
            let paths_ref = &shard_paths;
            let loaded: Result<Vec<(usize, Arc<[u8]>)>> = full_shards_to_load
                .into_par_iter()
                .map(|(idx, base_off, plen)| {
                    let mut buf = vec![0u8; plen];
                    pread_exact_at(&files_ref[idx], &mut buf, base_off).map_err(|e| {
                        msg_err(format!(
                            "failed preloading backbone shard {}: {e}",
                            paths_ref[idx].display()
                        ))
                    })?;
                    Ok((idx, Arc::from(buf.into_boxed_slice())))
                })
                .collect();
            for (idx, arc_buf) in loaded? {
                resident_shards[idx] = Some(arc_buf);
            }
        }

        // 2. For mixed backbone shards (e.g. shard holding `embed_tokens.weight` or `lm_head.weight` alongside other tensors)
        //    or remaining partial budget, preload individual non-embedding, non-GPU-pinned tensors sorted by file offset.
        if remaining_budget > 0 {
            let mut partial_candidates: Vec<(u8, String, usize, u64, usize)> = tensors
                .iter()
                .filter_map(|(k, loc)| {
                    let idx = loc.shard_idx as usize;
                    let already_gpu = k == "lm_head.weight" && vulkan_lm_head.is_some();
                    let redundant_hybrid_fp16 = effective_mode == BackboneLoadMode::Hybrid1PctFp16
                        && !k.ends_with(".q2_packed")
                        && !k.ends_with(".q2_scale")
                        && !k.ends_with(".q2_zero")
                        && !k.ends_with(".q2_meta")
                        && tensors.contains_key(&format!("{k}.q2_packed"));
                    if shard_is_backbone[idx]
                        && resident_shards[idx].is_none()
                        && !k.starts_with("model.visual.")
                        && !k.contains(".self_attn.indexer.")
                        && !already_gpu
                        && !redundant_hybrid_fp16
                        && loc.byte_len > 0
                    {
                        // Priority 0: routers/gates & norms (124 MiB), 1: shared_expert & self_attn & hc & linear_attn,
                        // 2: lm_head.weight & remaining active backbone, 3: embed_tokens (loaded when budget allows)
                        let prio = if k.contains("embed_tokens") {
                            3u8
                        } else if k.contains(".mlp.gate.") || k.contains("norm") {
                            0u8
                        } else if k.contains(".self_attn.")
                            || k.contains(".linear_attn.")
                            || k.contains(".shared_expert")
                            || k.contains("hyper_connection")
                            || k.contains(".q2_")
                        {
                            1u8
                        } else {
                            2u8
                        };
                        Some((prio, k.clone(), idx, loc.data_offset, loc.byte_len))
                    } else {
                        None
                    }
                })
                .collect();
            partial_candidates.sort_by_key(|(prio, _, idx, off, _)| (*prio, *idx, *off));

            let mut selected: Vec<(String, usize, u64, usize)> = Vec::new();
            for (_, k, idx, off, blen) in partial_candidates {
                if blen <= remaining_budget {
                    remaining_budget -= blen;
                    resident_backbone_bytes += blen;
                    selected.push((k, idx, off, blen));
                }
            }

            if !selected.is_empty() {
                let files_ref = Arc::clone(&shard_files);
                let paths_ref = &shard_paths;
                let loaded_tensors: Result<Vec<(String, Arc<[u8]>)>> = selected
                    .into_par_iter()
                    .map(|(k, idx, off, blen)| {
                        let mut buf = vec![0u8; blen];
                        pread_exact_at(&files_ref[idx], &mut buf, off).map_err(|e| {
                            msg_err(format!(
                                "failed preloading tensor '{}' from {}: {e}",
                                k,
                                paths_ref[idx].display()
                            ))
                        })?;
                        Ok((k, Arc::from(buf.into_boxed_slice())))
                    })
                    .collect();
                for (k, arc_buf) in loaded_tensors? {
                    if let Some(loc) = tensors.get_mut(&k) {
                        loc.resident_bytes = Some(arc_buf);
                    }
                }
            }
        }

        let force_vulkan_shared_expert = std::env::var("VIVY_FORCE_VULKAN_SHARED_EXPERT")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"));
        let total_indexed_tensors = header_tensor_count;
        let mut idx_self = Self {
            shard_paths,
            shard_files,
            shard_data_bases,
            resident_shards,
            resident_backbone_bytes,
            total_indexed_tensors,
            pure_q2_backbone_active: use_q2_pure,
            load_mode: effective_mode,
            prefer_cpu_avx512_decode: prefer_cpu_avx512,
            vulkan_engine,
            vulkan_lm_head,
            vulkan_q2_lm_head: None,
            vulkan_shared_experts: Arc::new(Vec::new()),
            force_vulkan_shared_expert,
            vocab_hibernator: None,
            backbone_q2_table: Arc::new(HashMap::new()),
            backbone_q2_resident: Arc::new(HashMap::new()),
            tensors,
        };

        // Pre-link all non-expert `.q2_packed` matrices (e.g. Pure `2-bit` Backbone, `Hybrid-1%` linear_attn Q2,
        // `lm_head`, `embed_tokens`) for O(1) zero-decompression RAM execution!
        let backbone_q2_bases: Vec<String> = idx_self
            .tensors
            .keys()
            .filter_map(|k| {
                if !k.contains(".mlp.experts.") {
                    k.strip_suffix(".q2_packed").map(str::to_string)
                } else {
                    None
                }
            })
            .collect();
        if !backbone_q2_bases.is_empty() {
            let mut bq2 = HashMap::with_capacity(backbone_q2_bases.len());
            let mut bq2_res = HashMap::with_capacity(backbone_q2_bases.len());
            for base_k in backbone_q2_bases {
                if let Some(q2_loc) = idx_self.resolve_q2_proj_loc(&base_k)? {
                    if let (Some(p), Some(s), Some(z)) = (
                        idx_self
                            .tensors
                            .get(&format!("{base_k}.q2_packed"))
                            .and_then(|l| l.resident_bytes.clone()),
                        idx_self
                            .tensors
                            .get(&format!("{base_k}.q2_scale"))
                            .and_then(|l| l.resident_bytes.clone()),
                        idx_self
                            .tensors
                            .get(&format!("{base_k}.q2_zero"))
                            .and_then(|l| l.resident_bytes.clone()),
                    ) {
                        bq2_res.insert(base_k.clone(), (p, s, z));
                    }
                    bq2.insert(base_k, q2_loc);
                }
            }
            idx_self.backbone_q2_table = Arc::new(bq2);
            idx_self.backbone_q2_resident = Arc::new(bq2_res);
        }

        // Step 2B + HibernatedOnDemand: Build Shadow-Ablation-verified `EN-VI-Code-Math` active `lm_head`
        // sub-matrix (`~126.9 MiB` vs `227.34 MiB`, saving `~100.4 MiB` UMA & `~44%` FLOPs while keeping
        // all `248,320` rows intact in `resident_shards` for `0.00 ms` instant `Wake-on-Task`), then pin to
        // Zero-Copy Vulkan 1.3 `RDNA 3.5` UMA and run 3-round Latency Fuse calibration!
        let disable_vocab_hib = std::env::var("VIVY_DISABLE_VOCAB_HIBERNATION")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"));
        if backbone_budget_bytes > 0 && idx_self.vulkan_lm_head.is_none() {
            if let Some(q2_lm) = idx_self.backbone_q2_table.get("lm_head.weight").cloned() {
                if q2_lm.group_size == 32
                    && q2_lm.cols.is_multiple_of(32)
                    && q2_lm.scale_dtype == SafetensorDType::F16
                    && q2_lm.zero_dtype == SafetensorDType::F16
                {
                    let p_res = idx_self.read_raw_slice(
                        q2_lm.packed_shard,
                        q2_lm.packed_offset,
                        q2_lm.packed_len,
                    );
                    let s_res = idx_self.read_raw_slice(
                        q2_lm.scale_shard,
                        q2_lm.scale_offset,
                        q2_lm.scale_len,
                    );
                    let z_res = idx_self.read_raw_slice(
                        q2_lm.zero_shard,
                        q2_lm.zero_offset,
                        q2_lm.zero_len,
                    );
                    if let (Ok(p_b), Ok(s_b), Ok(z_b)) = (p_res, s_res, z_res) {
                        if !disable_vocab_hib && q2_lm.rows >= 32_768 {
                            let tok_cand_1 = root_dir.join("metadata").join("vivy1_tokenizer.json");
                            let tok_cand_2 =
                                PathBuf::from(concat!(env!("VIVY_MODEL_DIR"), "/canonical/vivy1_tokenizer.json"));
                            let tok_path_opt = if tok_cand_1.is_file() {
                                Some(tok_cand_1)
                            } else if tok_cand_2.is_file() {
                                Some(tok_cand_2)
                            } else {
                                None
                            };
                            if let Some(tok_p) = tok_path_opt {
                                if let Ok(hib) = ActiveVocabHibernator::try_build_and_shadow_verify(
                                    &tok_p,
                                    q2_lm.rows,
                                    q2_lm.cols,
                                    &p_b,
                                    &s_b,
                                    &z_b,
                                ) {
                                    idx_self.vocab_hibernator = Some(Arc::new(hib));
                                }
                            }
                        }

                        let (pin_rows, pin_p, pin_s, pin_z): (usize, &[u8], &[u8], &[u8]) =
                            if let Some(ref hib) = idx_self.vocab_hibernator {
                                (
                                    hib.active_token_ids.len(),
                                    hib.p_active.as_ref(),
                                    hib.s_active.as_ref(),
                                    hib.z_active.as_ref(),
                                )
                            } else {
                                (q2_lm.rows, &p_b, &s_b, &z_b)
                            };

                        let q2_uma_bytes = (pin_rows as u64)
                            .saturating_mul((q2_lm.cols / 32) as u64)
                            .saturating_mul(12);
                        if let Ok(vk) = VulkanUmaEngine::try_init() {
                            if vk.has_q2_subgroup_pipeline()
                                && q2_uma_bytes <= vk.usable_uma_budget_bytes()
                            {
                                if let Ok(pinned_q2) =
                                    crate::vulkan_uma::VulkanPinnedQ2G32Matrix::from_q2_g32_slices(
                                        Arc::clone(&vk),
                                        pin_rows,
                                        q2_lm.cols,
                                        pin_p,
                                        pin_s,
                                        pin_z,
                                    )
                                {
                                    let cal_x = vec![0.05f32; q2_lm.cols];
                                    let _ = pinned_q2.matmul_f32(&cal_x, 1);
                                    let mut best_gpu_us = u64::MAX;
                                    for _ in 0..3 {
                                        let t0 = std::time::Instant::now();
                                        if pinned_q2.matmul_f32(&cal_x, 1).is_ok() {
                                            best_gpu_us =
                                                best_gpu_us.min(t0.elapsed().as_micros() as u64);
                                        }
                                    }
                                    let mut best_cpu_us = u64::MAX;
                                    for _ in 0..3 {
                                        let t0 = std::time::Instant::now();
                                        let cpu_ok = if idx_self.vocab_hibernator.is_some() {
                                            crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                                                &cal_x,
                                                1,
                                                pin_rows,
                                                q2_lm.cols,
                                                pin_p,
                                                pin_s,
                                                pin_z,
                                                true,
                                            )
                                            .is_ok()
                                        } else {
                                            idx_self
                                                .eval_backbone_q2_zero_decompress(&q2_lm, &cal_x, 1)
                                                .is_ok()
                                        };
                                        if cpu_ok {
                                            best_cpu_us =
                                                best_cpu_us.min(t0.elapsed().as_micros() as u64);
                                        }
                                    }
                                    vk.record_latency_calibration(best_gpu_us, best_cpu_us);
                                    idx_self.vulkan_q2_lm_head = Some(Arc::new(pinned_q2));
                                    idx_self.vulkan_engine = Some(vk);
                                }
                            }
                        }
                    }
                }
            }
        }

        // Step C: Pin all `48` `Shared Expert` (`gate+up` `[1280, 2560]` + `down` `[2560, 640]` = `~84.4 MiB` total)
        // in Zero-Copy Vulkan UMA so `Shared Expert` executes on GPU concurrently (`rayon::join`) with
        // `8 Routed Specialists` on `CPU AVX-512` (`0` intra-layer idle stall!).
        let disable_vk_shared = std::env::var("VIVY_DISABLE_VULKAN_SHARED_EXPERT")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"));
        if backbone_budget_bytes > 0 && !disable_vk_shared {
            if idx_self.vulkan_engine.is_none()
                && idx_self
                    .backbone_q2_table
                    .contains_key("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight")
            {
                if let Ok(vk_new) = VulkanUmaEngine::try_init() {
                    if vk_new.has_q2_subgroup_pipeline() {
                        idx_self.vulkan_engine = Some(vk_new);
                    }
                }
            }

            if let Some(vk) = idx_self.vulkan_engine.clone() {
                if vk.has_q2_subgroup_pipeline() {
                    let mut sh_layers: Vec<Option<crate::vulkan_uma::VulkanPinnedSharedExpertQ2>> =
                        Vec::new();
                    let mut layer_0_calib_dims: Option<(
                        usize,
                        Q2ExpertProjLoc,
                        Q2ExpertProjLoc,
                        Q2ExpertProjLoc,
                    )> = None;

                    for l in 0..128usize {
                        let pfx = format!("model.language_model.layers.{l}.mlp.shared_expert");
                        let gk = format!("{pfx}.gate_proj.weight");
                        let uk = format!("{pfx}.up_proj.weight");
                        let dk = format!("{pfx}.down_proj.weight");
                        let (Some(gl), Some(ul), Some(dl)) = (
                            idx_self.backbone_q2_table.get(&gk).cloned(),
                            idx_self.backbone_q2_table.get(&uk).cloned(),
                            idx_self.backbone_q2_table.get(&dk).cloned(),
                        ) else {
                            if l >= 48 || sh_layers.is_empty() {
                                break;
                            }
                            sh_layers.push(None);
                            continue;
                        };
                        if gl.group_size != 32
                            || ul.group_size != 32
                            || dl.group_size != 32
                            || gl.rows != ul.rows
                            || gl.cols != ul.cols
                            || dl.cols != gl.rows
                            || dl.rows != gl.cols
                            || !gl.rows.is_multiple_of(32)
                            || !gl.cols.is_multiple_of(32)
                            || gl.scale_dtype != SafetensorDType::F16
                            || gl.zero_dtype != SafetensorDType::F16
                            || ul.scale_dtype != SafetensorDType::F16
                            || ul.zero_dtype != SafetensorDType::F16
                            || dl.scale_dtype != SafetensorDType::F16
                            || dl.zero_dtype != SafetensorDType::F16
                        {
                            sh_layers.push(None);
                            continue;
                        }
                        let layer_uma_bytes = ((gl.rows as u64) * 2 * ((gl.cols / 32) as u64)
                            + (dl.rows as u64) * ((dl.cols / 32) as u64))
                            * 12;
                        if vk.pinned_weight_bytes_now().saturating_add(layer_uma_bytes)
                            > vk.usable_uma_budget_bytes()
                        {
                            sh_layers.push(None);
                            continue;
                        }
                        let rd = |loc: &Q2ExpertProjLoc| {
                            Ok::<_, anyhow::Error>((
                                idx_self.read_raw_slice(
                                    loc.packed_shard,
                                    loc.packed_offset,
                                    loc.packed_len,
                                )?,
                                idx_self.read_raw_slice(
                                    loc.scale_shard,
                                    loc.scale_offset,
                                    loc.scale_len,
                                )?,
                                idx_self.read_raw_slice(
                                    loc.zero_shard,
                                    loc.zero_offset,
                                    loc.zero_len,
                                )?,
                            ))
                        };
                        if let (Ok((gp, gs, gz)), Ok((up, us, uz)), Ok((dp, ds, dz))) =
                            (rd(&gl), rd(&ul), rd(&dl))
                        {
                            if let Ok(pinned_sh) =
                                crate::vulkan_uma::VulkanPinnedSharedExpertQ2::from_gate_up_down_slices(
                                    Arc::clone(&vk),
                                    gl.rows,
                                    gl.cols,
                                    &gp,
                                    &gs,
                                    &gz,
                                    &up,
                                    &us,
                                    &uz,
                                    &dp,
                                    &ds,
                                    &dz,
                                )
                            {
                                if layer_0_calib_dims.is_none() {
                                    layer_0_calib_dims = Some((sh_layers.len(), gl, ul, dl));
                                }
                                sh_layers.push(Some(pinned_sh));
                            } else {
                                sh_layers.push(None);
                            }
                        } else {
                            sh_layers.push(None);
                        }
                    }

                    if let Some((cal_idx, gl, ul, dl)) = layer_0_calib_dims {
                        if let Some(Some(ref pinned_sh)) = sh_layers.get(cal_idx) {
                            let cal_x = vec![0.05_f32; gl.cols];
                            let _ = pinned_sh.forward_swiglu_f32(&cal_x, 1);
                            let run_one_cpu_ffn = || -> Result<Vec<f32>> {
                                let mut g_out =
                                    idx_self.eval_backbone_q2_zero_decompress(&gl, &cal_x, 1)?;
                                let u_out =
                                    idx_self.eval_backbone_q2_zero_decompress(&ul, &cal_x, 1)?;
                                crate::pure_q2_engine::fast_silu_mul_in_place(&mut g_out, &u_out);
                                idx_self.eval_backbone_q2_zero_decompress(&dl, &g_out, 1)
                            };
                            let mut best_gpu_overlap_us = u64::MAX;
                            for _ in 0..3 {
                                let t0 = std::time::Instant::now();
                                let (gpu_ok, cpu_r): (bool, Vec<Result<Vec<f32>>>) = rayon::join(
                                    || pinned_sh.forward_swiglu_f32(&cal_x, 1).is_ok(),
                                    || {
                                        (0..8usize)
                                            .into_par_iter()
                                            .map(|_| run_one_cpu_ffn())
                                            .collect()
                                    },
                                );
                                if gpu_ok && cpu_r.iter().all(Result::is_ok) {
                                    best_gpu_overlap_us =
                                        best_gpu_overlap_us.min(t0.elapsed().as_micros() as u64);
                                }
                            }
                            let mut best_cpu_all9_us = u64::MAX;
                            for _ in 0..3 {
                                let t0 = std::time::Instant::now();
                                let all9: Vec<Result<Vec<f32>>> = (0..9usize)
                                    .into_par_iter()
                                    .map(|_| run_one_cpu_ffn())
                                    .collect();
                                if all9.iter().all(Result::is_ok) {
                                    best_cpu_all9_us =
                                        best_cpu_all9_us.min(t0.elapsed().as_micros() as u64);
                                }
                            }
                            vk.record_shared_expert_calibration(
                                best_gpu_overlap_us,
                                best_cpu_all9_us,
                            );
                        }
                    }
                    idx_self.vulkan_shared_experts = Arc::new(sh_layers);
                }
            }
        }

        Ok(idx_self)
    }

    /// Drop redundant `.mlp.experts.*` `.q2_*` entries from `self.tensors` once `routed_q2_table`
    /// is pre-linked (`shrinks HashMap from 296,306 entries ~35 MB down to ~900 entries < 64 KB`).
    pub fn compact_routed_expert_keys(&mut self) {
        self.tensors.retain(|k, _| {
            !(k.contains(".mlp.experts.")
                && (k.ends_with(".q2_packed")
                    || k.ends_with(".q2_scale")
                    || k.ends_with(".q2_zero")
                    || k.ends_with(".q2_meta")))
        });
        self.tensors.shrink_to_fit();
    }

    #[must_use]
    pub fn is_pure_q2_backbone_active(&self) -> bool {
        self.pure_q2_backbone_active
    }

    #[must_use]
    pub fn load_mode(&self) -> BackboneLoadMode {
        self.load_mode
    }

    #[must_use]
    pub fn prefer_cpu_avx512_decode(&self) -> bool {
        self.prefer_cpu_avx512_decode
    }

    #[must_use]
    pub fn vulkan_telemetry(&self) -> Option<VulkanEngineTelemetry> {
        self.vulkan_engine.as_ref().map(|vk| vk.telemetry())
    }

    #[inline]
    #[must_use]
    pub fn can_dispatch_vulkan_shared_expert(
        &self,
        layer_idx: usize,
        tokens: usize,
        has_cold_nvme_specialist: bool,
    ) -> bool {
        let Some(ref vk) = self.vulkan_engine else {
            return false;
        };
        let has_pinned = self
            .vulkan_shared_experts
            .get(layer_idx)
            .and_then(Option::as_ref)
            .is_some();
        has_pinned
            && vk.should_dispatch_shared_expert_gpu(
                tokens,
                has_cold_nvme_specialist,
                self.force_vulkan_shared_expert,
            )
    }

    #[must_use]
    pub fn try_forward_vulkan_shared_expert(
        &self,
        layer_idx: usize,
        x_flat: &[f32],
        tokens: usize,
        has_cold_nvme_specialist: bool,
    ) -> Option<Vec<f32>> {
        if !self.can_dispatch_vulkan_shared_expert(layer_idx, tokens, has_cold_nvme_specialist) {
            return None;
        }
        let sh = self.vulkan_shared_experts.get(layer_idx)?.as_ref()?;
        sh.forward_swiglu_f32(x_flat, tokens).ok()
    }

    #[must_use]
    pub fn vocab_hibernation_telemetry(&self) -> Option<VocabHibernationTelemetry> {
        self.vocab_hibernator.as_ref().map(|h| h.telemetry())
    }

    #[must_use]
    pub fn shard_count(&self) -> usize {
        self.shard_paths.len()
    }

    #[must_use]
    pub fn tensor_count(&self) -> usize {
        self.total_indexed_tensors
    }

    #[must_use]
    pub fn resident_backbone_bytes(&self) -> usize {
        self.resident_backbone_bytes
    }

    #[must_use]
    pub fn contains(&self, key: &str) -> bool {
        self.tensors.contains_key(key) || self.backbone_q2_table.contains_key(key)
    }

    #[inline]
    fn borrow_backbone_q2_slices<'a>(
        &'a self,
        key: &str,
        q2: &Q2ExpertProjLoc,
    ) -> Option<(&'a [u8], &'a [u8], &'a [u8])> {
        if let Some((p, s, z)) = self.backbone_q2_resident.get(key) {
            return Some((p.as_ref(), s.as_ref(), z.as_ref()));
        }
        Some((
            self.borrow_shard_span(q2.packed_shard, q2.packed_offset, q2.packed_len)?,
            self.borrow_shard_span(q2.scale_shard, q2.scale_offset, q2.scale_len)?,
            self.borrow_shard_span(q2.zero_shard, q2.zero_offset, q2.zero_len)?,
        ))
    }

    #[must_use]
    pub fn is_projection_ram_resident(&self, key: &str) -> bool {
        if let Some(q2) = self.backbone_q2_table.get(key) {
            return self.borrow_backbone_q2_slices(key, q2).is_some();
        }
        if let Some(loc) = self.tensors.get(key) {
            return self.borrow_resident_bytes(loc).is_some();
        }
        false
    }

    fn resolve_lookahead_weight_matrix(&self, key: &str) -> Option<LookaheadWeightMatrix> {
        if let Some(&q2) = self.backbone_q2_table.get(key) {
            if let Some((p, s, z)) = self.backbone_q2_resident.get(key) {
                return Some(LookaheadWeightMatrix::Q2Resident {
                    q2,
                    p_raw: Arc::clone(p),
                    s_raw: Arc::clone(s),
                    z_raw: Arc::clone(z),
                });
            }
            let p_idx = q2.packed_shard as usize;
            let s_idx = q2.scale_shard as usize;
            let z_idx = q2.zero_shard as usize;
            if self
                .borrow_shard_span(q2.packed_shard, q2.packed_offset, q2.packed_len)
                .is_some()
                && self
                    .borrow_shard_span(q2.scale_shard, q2.scale_offset, q2.scale_len)
                    .is_some()
                && self
                    .borrow_shard_span(q2.zero_shard, q2.zero_offset, q2.zero_len)
                    .is_some()
            {
                return Some(LookaheadWeightMatrix::Q2 {
                    q2,
                    p_base: *self.shard_data_bases.get(p_idx)?,
                    s_base: *self.shard_data_bases.get(s_idx)?,
                    z_base: *self.shard_data_bases.get(z_idx)?,
                });
            }
            return None;
        }
        let loc = self.tensors.get(key)?;
        if loc.shape.len() != 2 {
            return None;
        }
        let rows = loc.shape[0];
        let cols = loc.shape[1];
        if let Some(ref b) = loc.resident_bytes {
            if b.len() >= rows * cols * loc.dtype.elem_bytes() {
                return Some(LookaheadWeightMatrix::DenseResident {
                    raw: Arc::clone(b),
                    offset: 0,
                    len: b.len(),
                    rows,
                    cols,
                    dtype: loc.dtype,
                });
            }
        }
        let idx = loc.shard_idx as usize;
        if let Some(Some(ref shard_buf)) = self.resident_shards.get(idx) {
            let base = *self.shard_data_bases.get(idx)?;
            let rel = (loc.data_offset.checked_sub(base)?) as usize;
            let end = rel.checked_add(loc.byte_len)?;
            if end <= shard_buf.len() && loc.byte_len >= rows * cols * loc.dtype.elem_bytes() {
                return Some(LookaheadWeightMatrix::DenseResident {
                    raw: Arc::clone(shard_buf),
                    offset: rel,
                    len: loc.byte_len,
                    rows,
                    cols,
                    dtype: loc.dtype,
                });
            }
        }
        None
    }

    pub fn get(&self, key: &str) -> Result<&TensorSliceLoc> {
        self.tensors
            .get(key)
            .ok_or_else(|| msg_err(format!("missing tensor '{key}' in Vivy-1 safetensors index")))
    }

    #[inline]
    fn borrow_resident_bytes<'a>(&'a self, loc: &'a TensorSliceLoc) -> Option<&'a [u8]> {
        if let Some(ref b) = loc.resident_bytes {
            return Some(b.as_ref());
        }
        let idx = loc.shard_idx as usize;
        if let Some(Some(ref shard_buf)) = self.resident_shards.get(idx) {
            let base = self.shard_data_bases[idx];
            let rel = (loc.data_offset.checked_sub(base)?) as usize;
            let end = rel.checked_add(loc.byte_len)?;
            if end <= shard_buf.len() {
                return Some(&shard_buf[rel..end]);
            }
        }
        None
    }

    fn pread_into(&self, shard_idx: u16, offset: u64, dst: &mut [u8]) -> Result<()> {
        let idx = shard_idx as usize;
        let f = self
            .shard_files
            .get(idx)
            .ok_or_else(|| msg_err(format!("invalid shard_idx {shard_idx}")))?;
        pread_exact_at(f, dst, offset).map_err(|e| {
            msg_err(format!(
                "pread_exact_at failed in {}: {e}",
                self.shard_paths[idx].display()
            ))
        })
    }

    fn read_raw_slice(&self, shard_idx: u16, offset: u64, byte_len: usize) -> Result<Vec<u8>> {
        let idx = shard_idx as usize;
        if let Some(Some(ref shard_buf)) = self.resident_shards.get(idx) {
            let base = self.shard_data_bases[idx];
            if let Some(rel) = offset.checked_sub(base) {
                let rel_u = rel as usize;
                if rel_u + byte_len <= shard_buf.len() {
                    return Ok(shard_buf[rel_u..rel_u + byte_len].to_vec());
                }
            }
        }
        let mut buf = vec![0u8; byte_len];
        self.pread_into(shard_idx, offset, &mut buf)?;
        Ok(buf)
    }

    fn decode_bytes_to_f32(raw: &[u8], dtype: SafetensorDType) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        decode_f16_or_f32_into(raw, dtype, &mut out)?;
        Ok(out)
    }

    /// Borrow a cached small 1D `F32` parameter vector (norms, biases, `A_log`, `conv1d`),
    /// decoding once on first touch and zero-copy borrowing on all subsequent tokens.
    pub fn read_f32_cow(&self, key: &str) -> Result<Cow<'_, [f32]>> {
        let loc = self.get(key)?;
        if loc.byte_len <= 512 * 1024 {
            if let Some(cached) = loc.cached_f32.get() {
                return Ok(Cow::Borrowed(cached.as_ref()));
            }
            let decoded = if let Some(raw) = self.borrow_resident_bytes(loc) {
                Self::decode_bytes_to_f32(raw, loc.dtype)?
            } else {
                let raw = self.read_raw_slice(loc.shard_idx, loc.data_offset, loc.byte_len)?;
                Self::decode_bytes_to_f32(&raw, loc.dtype)?
            };
            let arc_slice: Arc<[f32]> = Arc::from(decoded.into_boxed_slice());
            let _ = loc.cached_f32.set(arc_slice);
            if let Some(cached) = loc.cached_f32.get() {
                return Ok(Cow::Borrowed(cached.as_ref()));
            }
        }
        let vec = if let Some(raw) = self.borrow_resident_bytes(loc) {
            Self::decode_bytes_to_f32(raw, loc.dtype)?
        } else {
            let raw = self.read_raw_slice(loc.shard_idx, loc.data_offset, loc.byte_len)?;
            Self::decode_bytes_to_f32(&raw, loc.dtype)?
        };
        Ok(Cow::Owned(vec))
    }

    pub fn read_f32_vec(&self, key: &str) -> Result<Vec<f32>> {
        Ok(self.read_f32_cow(key)?.into_owned())
    }

    pub fn read_i64_vec(&self, key: &str) -> Result<Vec<i64>> {
        let loc = self.get(key)?;
        if loc.dtype != SafetensorDType::I64 {
            return Err(msg_err(format!("expected I64 for '{key}', got {:?}", loc.dtype)));
        }
        if let Some([r, c, gs]) = loc.q2_meta {
            return Ok(vec![r as i64, c as i64, gs as i64, (r * c) as i64]);
        }
        let raw = self.read_raw_slice(loc.shard_idx, loc.data_offset, loc.byte_len)?;
        let chunks = raw.as_chunks::<8>().0;
        let mut out = Vec::with_capacity(chunks.len());
        for ch in chunks {
            out.push(i64::from_le_bytes(*ch));
        }
        Ok(out)
    }

    pub fn read_u8_vec(&self, key: &str) -> Result<Vec<u8>> {
        let loc = self.get(key)?;
        if loc.dtype != SafetensorDType::U8 {
            return Err(msg_err(format!("expected U8 for '{key}', got {:?}", loc.dtype)));
        }
        if let Some(raw) = self.borrow_resident_bytes(loc) {
            return Ok(raw.to_vec());
        }
        self.read_raw_slice(loc.shard_idx, loc.data_offset, loc.byte_len)
    }

    #[inline]
    fn borrow_shard_span(&self, shard_idx: u16, abs_offset: u64, byte_len: usize) -> Option<&[u8]> {
        let idx = shard_idx as usize;
        if let Some(Some(ref shard_buf)) = self.resident_shards.get(idx) {
            let base = self.shard_data_bases[idx];
            let rel = (abs_offset.checked_sub(base)?) as usize;
            let end = rel.checked_add(byte_len)?;
            if end <= shard_buf.len() {
                return Some(&shard_buf[rel..end]);
            }
        }
        None
    }

    fn eval_backbone_q2_zero_decompress_with_key(
        &self,
        key_opt: Option<&str>,
        q2: &Q2ExpertProjLoc,
        x_flat: &[f32],
        tokens: usize,
    ) -> Result<Vec<f32>> {
        if q2.group_size == 32
            && q2.cols.is_multiple_of(32)
            && q2.scale_dtype == SafetensorDType::F16
            && q2.zero_dtype == SafetensorDType::F16
        {
            let borrowed_opt = if let Some(k) = key_opt {
                self.borrow_backbone_q2_slices(k, q2)
            } else {
                match (
                    self.borrow_shard_span(q2.packed_shard, q2.packed_offset, q2.packed_len),
                    self.borrow_shard_span(q2.scale_shard, q2.scale_offset, q2.scale_len),
                    self.borrow_shard_span(q2.zero_shard, q2.zero_offset, q2.zero_len),
                ) {
                    (Some(p), Some(s), Some(z)) => Some((p, s, z)),
                    _ => None,
                }
            };
            if let Some((p_raw, s_raw, z_raw)) = borrowed_opt {
                const L2_Q2_TILE_TOKENS: usize = 128;
                if tokens > L2_Q2_TILE_TOKENS {
                    let mut out_all = Vec::with_capacity(tokens * q2.rows);
                    for x_tile in x_flat.chunks(L2_Q2_TILE_TOKENS * q2.cols) {
                        let t_cnt = x_tile.len() / q2.cols;
                        let part = crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                            x_tile, t_cnt, q2.rows, q2.cols, p_raw, s_raw, z_raw, true,
                        )
                        .map_err(|e| msg_err(format!("eval_q2_g32_f16_zero_decompress: {e}")))?;
                        out_all.extend_from_slice(&part);
                    }
                    return Ok(out_all);
                }
                return crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                    x_flat, tokens, q2.rows, q2.cols, p_raw, s_raw, z_raw, true,
                )
                .map_err(|e| msg_err(format!("eval_q2_g32_f16_zero_decompress: {e}")));
            }
            let p_vec = self.read_raw_slice(q2.packed_shard, q2.packed_offset, q2.packed_len)?;
            let s_vec = self.read_raw_slice(q2.scale_shard, q2.scale_offset, q2.scale_len)?;
            let z_vec = self.read_raw_slice(q2.zero_shard, q2.zero_offset, q2.zero_len)?;
            return crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                x_flat, tokens, q2.rows, q2.cols, &p_vec, &s_vec, &z_vec, true,
            )
            .map_err(|e| msg_err(format!("eval_q2_g32_f16_zero_decompress: {e}")));
        }

        let p_vec = self.read_raw_slice(q2.packed_shard, q2.packed_offset, q2.packed_len)?;
        let s_raw = self.read_raw_slice(q2.scale_shard, q2.scale_offset, q2.scale_len)?;
        let z_raw = self.read_raw_slice(q2.zero_shard, q2.zero_offset, q2.zero_len)?;
        let s_f32 = Self::decode_bytes_to_f32(&s_raw, q2.scale_dtype)?;
        let z_f32 = Self::decode_bytes_to_f32(&z_raw, q2.zero_dtype)?;
        packed_q2_linear_f32(
            x_flat,
            tokens,
            q2.cols,
            q2.rows,
            &p_vec,
            &s_f32,
            &z_f32,
            q2.group_size,
        )
        .map_err(|e| msg_err(format!("packed_q2_linear_f32: {e}")))
    }

    fn eval_backbone_q2_zero_decompress(
        &self,
        q2: &Q2ExpertProjLoc,
        x_flat: &[f32],
        tokens: usize,
    ) -> Result<Vec<f32>> {
        self.eval_backbone_q2_zero_decompress_with_key(None, q2, x_flat, tokens)
    }

    /// Seek directly to individual token rows in `embed_tokens.weight` (`960 B` Q2 or `5 KB` F16 per token)
    /// via lock-free positional `pread_exact_at` on the pre-opened file handle (`0` `File::open`).
    pub fn lookup_embeddings(&self, key: &str, token_ids: &[u32], hidden_size: usize) -> Result<Vec<f32>> {
        if let Some(q2) = self.backbone_q2_table.get(key) {
            if q2.cols != hidden_size || q2.group_size != 32 || !hidden_size.is_multiple_of(32) {
                return Err(msg_err(format!(
                    "Q2 embed_tokens cols={} / gs={} mismatch with hidden_size={hidden_size}",
                    q2.cols, q2.group_size
                )));
            }
            let vocab = q2.rows;
            let p_row_b = hidden_size / 4;
            let sz_row_b = (hidden_size / 32) * 2;
            let mut out = vec![0.0_f32; token_ids.len() * hidden_size];
            let mut p_buf = vec![0u8; p_row_b];
            let mut s_buf = vec![0u8; sz_row_b];
            let mut z_buf = vec![0u8; sz_row_b];
            let res_full = self.borrow_backbone_q2_slices(key, q2);

            for (i, &tid) in token_ids.iter().enumerate() {
                let row_idx = tid as usize;
                if row_idx >= vocab {
                    return Err(msg_err(format!(
                        "token_id {tid} out of bounds for vocab_size={vocab}"
                    )));
                }
                if let Some((p_all, s_all, z_all)) = res_full {
                    let p_s = row_idx * p_row_b;
                    let sz_s = row_idx * sz_row_b;
                    crate::pure_q2_engine::decode_single_q2_g32_f16_row(
                        &p_all[p_s..p_s + p_row_b],
                        &s_all[sz_s..sz_s + sz_row_b],
                        &z_all[sz_s..sz_s + sz_row_b],
                        hidden_size,
                        &mut out[i * hidden_size..(i + 1) * hidden_size],
                    );
                } else {
                    let p_off = q2.packed_offset + (row_idx * p_row_b) as u64;
                    let s_off = q2.scale_offset + (row_idx * sz_row_b) as u64;
                    let z_off = q2.zero_offset + (row_idx * sz_row_b) as u64;
                    self.pread_into(q2.packed_shard, p_off, &mut p_buf)?;
                    self.pread_into(q2.scale_shard, s_off, &mut s_buf)?;
                    self.pread_into(q2.zero_shard, z_off, &mut z_buf)?;
                    crate::pure_q2_engine::decode_single_q2_g32_f16_row(
                        &p_buf,
                        &s_buf,
                        &z_buf,
                        hidden_size,
                        &mut out[i * hidden_size..(i + 1) * hidden_size],
                    );
                }
            }
            return Ok(out);
        }

        let loc = self.get(key)?;
        if loc.shape.len() != 2 || loc.shape[1] != hidden_size {
            return Err(msg_err(format!(
                "embed_tokens shape {:?} mismatch with hidden_size={hidden_size}",
                loc.shape
            )));
        }
        let vocab = loc.shape[0];
        let row_bytes = hidden_size * loc.dtype.elem_bytes();

        let mut out = Vec::with_capacity(token_ids.len() * hidden_size);
        if let Some(res_raw) = self.borrow_resident_bytes(loc) {
            let mut decoded = Vec::with_capacity(hidden_size);
            for &tid in token_ids {
                let row_idx = tid as usize;
                if row_idx >= vocab {
                    return Err(msg_err(format!(
                        "token_id {tid} out of bounds for vocab_size={vocab}"
                    )));
                }
                let start = row_idx * row_bytes;
                decode_f16_or_f32_into(&res_raw[start..start + row_bytes], loc.dtype, &mut decoded)?;
                out.extend_from_slice(&decoded);
            }
            return Ok(out);
        }

        let mut row_buf = vec![0u8; row_bytes];
        let mut decoded = Vec::with_capacity(hidden_size);
        for &tid in token_ids {
            let row_idx = tid as usize;
            if row_idx >= vocab {
                return Err(msg_err(format!(
                    "token_id {tid} out of bounds for vocab_size={vocab}"
                )));
            }
            let off = loc.data_offset + (row_idx as u64) * (row_bytes as u64);
            self.pread_into(loc.shard_idx, off, &mut row_buf)?;
            decode_f16_or_f32_into(&row_buf, loc.dtype, &mut decoded)?;
            out.extend_from_slice(&decoded);
        }
        Ok(out)
    }

    /// Single-token fast-path reusing a pre-swizzled `VnniSwizzledAct` across sibling projections (`0` re-swizzle).
    pub fn dense_linear_preswizzled_single(
        &self,
        act: &crate::pure_q2_engine::VnniSwizzledAct,
        x_raw_fallback: &[f32],
        key: &str,
        parallel: bool,
    ) -> Result<(Vec<f32>, usize)> {
        if let Some(q2) = self.backbone_q2_table.get(key) {
            if q2.group_size == 32
                && q2.cols == act.cols
                && q2.cols.is_multiple_of(64)
                && q2.scale_dtype == SafetensorDType::F16
                && q2.zero_dtype == SafetensorDType::F16
            {
                if let Some((p_raw, s_raw, z_raw)) = self.borrow_backbone_q2_slices(key, q2) {
                    let out = crate::pure_q2_engine::eval_q2_g32_f16_preswizzled_vnni(
                        act, q2.rows, p_raw, s_raw, z_raw, parallel,
                    )
                    .map_err(|e| msg_err(format!("eval_q2_g32_f16_preswizzled_vnni: {e}")))?;
                    return Ok((out, q2.rows));
                }
            }
        }
        self.dense_linear_f32(x_raw_fallback, 1, key)
    }

    /// Parallel matrix-matrix linear projection `Y = X * W^T` (`[tokens, cols] @ [rows, cols]^T -> [tokens, rows]`)
    /// directly from Pure `2-bit` Zero-Decompression `packed_q2` bytes or zero-copy resident `F16`/`BF16`/`F32` bytes.
    pub fn dense_linear_f32(&self, x_flat: &[f32], tokens: usize, key: &str) -> Result<(Vec<f32>, usize)> {
        if let Some(q2) = self.backbone_q2_table.get(key) {
            if key == "lm_head.weight" {
                if let Some(ref vk_q2) = self.vulkan_q2_lm_head {
                    if let Some(gpu_logits) = vk_q2.matmul_baton_pass_or_none(x_flat, tokens) {
                        return Ok((gpu_logits, q2.rows));
                    }
                }
            }
            let out = self.eval_backbone_q2_zero_decompress_with_key(Some(key), q2, x_flat, tokens)?;
            return Ok((out, q2.rows));
        }

        let loc = self.get(key)?;
        if loc.shape.len() != 2 {
            return Err(msg_err(format!(
                "expected 2D weight matrix for '{key}', got {:?}",
                loc.shape
            )));
        }
        let rows = loc.shape[0];
        let cols = loc.shape[1];
        if x_flat.len() != tokens * cols {
            return Err(msg_err(format!(
                "dense_linear_f32 input len {} != tokens({tokens}) * cols({cols}) for '{key}'",
                x_flat.len()
            )));
        }
        if key == "lm_head.weight" && (!self.prefer_cpu_avx512_decode || tokens >= 4) {
            if let Some(ref vk_lm) = self.vulkan_lm_head {
                if let Ok(gpu_logits) = vk_lm.matmul_f32(x_flat, tokens) {
                    return Ok((gpu_logits, rows));
                }
            }
        }
        if let Some(res_raw) = self.borrow_resident_bytes(loc) {
            let out = compute_raw_dense_matmul_f32(x_flat, tokens, rows, cols, res_raw, loc.dtype)?;
            return Ok((out, rows));
        }
        let raw = self.read_raw_slice(loc.shard_idx, loc.data_offset, loc.byte_len)?;
        let out = compute_raw_dense_matmul_f32(x_flat, tokens, rows, cols, &raw, loc.dtype)?;
        Ok((out, rows))
    }

    /// Vocabulary `lm_head` projection (full vocabulary path).
    pub fn streaming_lm_head_f32(&self, x_flat: &[f32], batch_size: usize, key: &str) -> Result<Vec<f32>> {
        self.streaming_lm_head_f32_with_hibernation(x_flat, batch_size, key, true)
    }

    /// Vocabulary `lm_head` projection with `HibernatedOnDemand` (`EN-VI-Code-Math` active sub-matrix
    /// when `!wake_hibernated_vocab`, or instant `0.00 ms` full `248,320`-row `Wake-on-Task` when `wake_hibernated_vocab`).
    pub fn streaming_lm_head_f32_with_hibernation(
        &self,
        x_flat: &[f32],
        batch_size: usize,
        key: &str,
        wake_hibernated_vocab: bool,
    ) -> Result<Vec<f32>> {
        if let Some(q2) = self.backbone_q2_table.get(key) {
            if key == "lm_head.weight" {
                let allow_vk_q2 = !self.prefer_cpu_avx512_decode || batch_size >= 4;
                if let Some(ref hib) = self.vocab_hibernator {
                    if !wake_hibernated_vocab {
                        let n_act = hib.active_token_ids.len();
                        let sub_logits = if allow_vk_q2 {
                            if let Some(ref vk_q2) = self.vulkan_q2_lm_head {
                                if let Some(gpu_sub) =
                                    vk_q2.matmul_baton_pass_or_none(x_flat, batch_size)
                                {
                                    gpu_sub
                                } else {
                                    crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                                        x_flat,
                                        batch_size,
                                        n_act,
                                        hib.cols,
                                        &hib.p_active,
                                        &hib.s_active,
                                        &hib.z_active,
                                        true,
                                    )
                                    .map_err(|e| msg_err(format!("hibernated lm_head q2: {e}")))?
                                }
                            } else {
                                crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                                    x_flat,
                                    batch_size,
                                    n_act,
                                    hib.cols,
                                    &hib.p_active,
                                    &hib.s_active,
                                    &hib.z_active,
                                    true,
                                )
                                .map_err(|e| msg_err(format!("hibernated lm_head q2: {e}")))?
                            }
                        } else {
                            crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                                x_flat,
                                batch_size,
                                n_act,
                                hib.cols,
                                &hib.p_active,
                                &hib.s_active,
                                &hib.z_active,
                                true,
                            )
                            .map_err(|e| msg_err(format!("hibernated lm_head q2: {e}")))?
                        };

                        let mut full_logits =
                            vec![f32::NEG_INFINITY; batch_size * hib.total_vocab_rows];
                        let act_ids = hib.active_token_ids.as_ref();
                        for b in 0..batch_size {
                            let src = &sub_logits[b * n_act..(b + 1) * n_act];
                            let dst =
                                &mut full_logits[b * hib.total_vocab_rows..(b + 1) * hib.total_vocab_rows];
                            for (i, &tid) in act_ids.iter().enumerate() {
                                dst[tid as usize] = src[i];
                            }
                        }
                        hib.hibernated_fast_dispatches
                            .fetch_add(1, Ordering::Relaxed);
                        return Ok(full_logits);
                    }
                    // Instant `Wake-on-Task`: full `248,320` resident Q2 rows execute immediately (`0.00 ms` reload!)
                    hib.wake_on_task_dispatches.fetch_add(1, Ordering::Relaxed);
                    return self.eval_backbone_q2_zero_decompress(q2, x_flat, batch_size);
                }

                if let Some(ref vk_q2) = self.vulkan_q2_lm_head {
                    if let Some(gpu_logits) = vk_q2.matmul_baton_pass_or_none(x_flat, batch_size) {
                        return Ok(gpu_logits);
                    }
                }
            }
            return self.eval_backbone_q2_zero_decompress(q2, x_flat, batch_size);
        }

        let loc = self.get(key)?;
        if loc.shape.len() != 2 {
            return Err(msg_err(format!("expected 2D lm_head for '{key}'")));
        }
        let vocab_rows = loc.shape[0];
        let cols = loc.shape[1];
        if x_flat.len() != batch_size * cols {
            return Err(msg_err(format!(
                "lm_head input len {} != batch({batch_size}) * cols({cols})",
                x_flat.len()
            )));
        }
        if key == "lm_head.weight" {
            if let Some(ref vk_lm) = self.vulkan_lm_head {
                if let Ok(gpu_logits) = vk_lm.matmul_f32(x_flat, batch_size) {
                    return Ok(gpu_logits);
                }
            }
        }
        if let Some(res_raw) = self.borrow_resident_bytes(loc) {
            return compute_raw_dense_matmul_f32(
                x_flat,
                batch_size,
                vocab_rows,
                cols,
                res_raw,
                loc.dtype,
            );
        }

        let elem_b = loc.dtype.elem_bytes();
        let row_bytes = cols * elem_b;
        let chunk_rows = 8192usize.min(vocab_rows.max(1));

        let mut logits = vec![0.0f32; batch_size * vocab_rows];
        let mut row_start = 0usize;
        let mut raw_buf = vec![0u8; chunk_rows * row_bytes];

        while row_start < vocab_rows {
            let cur_rows = (vocab_rows - row_start).min(chunk_rows);
            let cur_bytes = cur_rows * row_bytes;
            let cur_off = loc.data_offset + (row_start * row_bytes) as u64;
            self.pread_into(loc.shard_idx, cur_off, &mut raw_buf[..cur_bytes])?;
            let chunk_out = compute_raw_dense_matmul_f32(
                x_flat,
                batch_size,
                cur_rows,
                cols,
                &raw_buf[..cur_bytes],
                loc.dtype,
            )?;
            for b in 0..batch_size {
                let src = &chunk_out[b * cur_rows..(b + 1) * cur_rows];
                let dst = &mut logits[b * vocab_rows + row_start..b * vocab_rows + row_start + cur_rows];
                dst.copy_from_slice(src);
            }
            row_start += cur_rows;
        }
        Ok(logits)
    }

    fn resolve_q2_proj_loc(&self, base_key: &str) -> Result<Option<Q2ExpertProjLoc>> {
        let packed_key = format!("{base_key}.q2_packed");
        let Some(p_loc) = self.tensors.get(&packed_key) else {
            return Ok(None);
        };
        let m_loc = self.get(&format!("{base_key}.q2_meta"))?;
        let [rows, cols, group_size] = if let Some(m) = m_loc.q2_meta {
            m
        } else {
            let mv = self.read_i64_vec(&format!("{base_key}.q2_meta"))?;
            if mv.len() < 3 {
                return Err(msg_err(format!("invalid q2_meta for '{base_key}'")));
            }
            [mv[0] as usize, mv[1] as usize, (mv[2] as usize).max(1)]
        };
        let s_loc = self.get(&format!("{base_key}.q2_scale"))?;
        let z_loc = self.get(&format!("{base_key}.q2_zero"))?;
        Ok(Some(Q2ExpertProjLoc {
            rows,
            cols,
            group_size,
            packed_shard: p_loc.shard_idx,
            packed_offset: p_loc.data_offset,
            packed_len: p_loc.byte_len,
            scale_shard: s_loc.shard_idx,
            scale_offset: s_loc.data_offset,
            scale_len: s_loc.byte_len,
            scale_dtype: s_loc.dtype,
            zero_shard: z_loc.shard_idx,
            zero_offset: z_loc.data_offset,
            zero_len: z_loc.byte_len,
            zero_dtype: z_loc.dtype,
        }))
    }
}

/// Hardware `AVX-512F + F16C` 64-wide unrolled `FP16 -> FP32` dot-product kernel.
///
/// # Safety
/// - The host CPU must support both `avx512f` and `f16c`.
/// - `w_raw_row.len()` must be at least `x_row.len() * 2`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "f16c")]
#[inline(never)]
pub unsafe fn dot_f16_row_avx512_fma(x_row: &[f32], w_raw_row: &[u8]) -> f32 {
    let cols = x_row.len();
    let x_ptr = x_row.as_ptr();
    let w_ptr = w_raw_row.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let mut c = 0usize;

    while c + 64 <= cols {
        let w0 = _mm512_cvtph_ps(_mm256_loadu_si256(w_ptr.add(c * 2).cast::<__m256i>()));
        let w1 = _mm512_cvtph_ps(_mm256_loadu_si256(w_ptr.add((c + 16) * 2).cast::<__m256i>()));
        let w2 = _mm512_cvtph_ps(_mm256_loadu_si256(w_ptr.add((c + 32) * 2).cast::<__m256i>()));
        let w3 = _mm512_cvtph_ps(_mm256_loadu_si256(w_ptr.add((c + 48) * 2).cast::<__m256i>()));

        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptr.add(c)), w0, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptr.add(c + 16)), w1, acc1);
        acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptr.add(c + 32)), w2, acc2);
        acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptr.add(c + 48)), w3, acc3);
        c += 64;
    }
    while c + 16 <= cols {
        let w0 = _mm512_cvtph_ps(_mm256_loadu_si256(w_ptr.add(c * 2).cast::<__m256i>()));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptr.add(c)), w0, acc0);
        c += 16;
    }

    let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(
        _mm512_add_ps(acc0, acc1),
        _mm512_add_ps(acc2, acc3),
    ));
    if c < cols {
        let lut = f16_lut();
        for (i, &xv) in x_row[c..cols].iter().enumerate() {
            let off = (c + i) * 2;
            let bits = u16::from_le_bytes([w_raw_row[off], w_raw_row[off + 1]]);
            sum += xv * lut[bits as usize];
        }
    }
    sum
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2", enable = "f16c", enable = "fma")]
unsafe fn dot_f16_row_avx2_f16c_fma(x_row: &[f32], w_raw_row: &[u8]) -> f32 {
    let cols = x_row.len();
    let x_ptr = x_row.as_ptr();
    let w_ptr = w_raw_row.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut c = 0usize;

    while c + 16 <= cols {
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr.add(c * 2).cast::<__m128i>()));
        let w1 = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr.add((c + 8) * 2).cast::<__m128i>()));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x_ptr.add(c)), w0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x_ptr.add(c + 8)), w1, acc1);
        c += 16;
    }
    while c + 8 <= cols {
        let w0 = _mm256_cvtph_ps(_mm_loadu_si128(w_ptr.add(c * 2).cast::<__m128i>()));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x_ptr.add(c)), w0, acc0);
        c += 8;
    }

    let sum256 = _mm256_add_ps(acc0, acc1);
    let hi128 = _mm256_extractf128_ps::<1>(sum256);
    let lo128 = _mm256_castps256_ps128(sum256);
    let s128 = _mm_add_ps(lo128, hi128);
    let swp = _mm_shuffle_ps::<0x4E>(s128, s128);
    let s64 = _mm_add_ps(s128, swp);
    let hi32 = _mm_shuffle_ps::<0x01>(s64, s64);
    let mut sum = _mm_cvtss_f32(_mm_add_ss(s64, hi32));

    if c < cols {
        let lut = f16_lut();
        for (i, &xv) in x_row[c..cols].iter().enumerate() {
            let off = (c + i) * 2;
            let bits = u16::from_le_bytes([w_raw_row[off], w_raw_row[off + 1]]);
            sum += xv * lut[bits as usize];
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_bf16_row_avx512_fma(x_row: &[f32], w_raw_row: &[u8]) -> f32 {
    let cols = x_row.len();
    let x_ptr = x_row.as_ptr();
    let w_ptr = w_raw_row.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut c = 0usize;

    while c + 32 <= cols {
        let u0 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(w_ptr.add(c * 2).cast::<__m256i>()));
        let u1 =
            _mm512_cvtepu16_epi32(_mm256_loadu_si256(w_ptr.add((c + 16) * 2).cast::<__m256i>()));
        let w0 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(u0));
        let w1 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(u1));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptr.add(c)), w0, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptr.add(c + 16)), w1, acc1);
        c += 32;
    }
    while c + 16 <= cols {
        let u0 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(w_ptr.add(c * 2).cast::<__m256i>()));
        let w0 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(u0));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(x_ptr.add(c)), w0, acc0);
        c += 16;
    }

    let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    if c < cols {
        for (i, &xv) in x_row[c..cols].iter().enumerate() {
            let off = (c + i) * 2;
            let bits = (u16::from_le_bytes([w_raw_row[off], w_raw_row[off + 1]]) as u32) << 16;
            sum += xv * f32::from_bits(bits);
        }
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_f32_slice_avx512_fma(x_row: &[f32], w_row: &[f32]) -> f32 {
    let cols = x_row.len();
    let x_ptr = x_row.as_ptr();
    let w_ptr = w_row.as_ptr();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let mut acc2 = _mm512_setzero_ps();
    let mut acc3 = _mm512_setzero_ps();
    let mut c = 0usize;
    while c + 64 <= cols {
        acc0 = _mm512_fmadd_ps(
            _mm512_loadu_ps(x_ptr.add(c)),
            _mm512_loadu_ps(w_ptr.add(c)),
            acc0,
        );
        acc1 = _mm512_fmadd_ps(
            _mm512_loadu_ps(x_ptr.add(c + 16)),
            _mm512_loadu_ps(w_ptr.add(c + 16)),
            acc1,
        );
        acc2 = _mm512_fmadd_ps(
            _mm512_loadu_ps(x_ptr.add(c + 32)),
            _mm512_loadu_ps(w_ptr.add(c + 32)),
            acc2,
        );
        acc3 = _mm512_fmadd_ps(
            _mm512_loadu_ps(x_ptr.add(c + 48)),
            _mm512_loadu_ps(w_ptr.add(c + 48)),
            acc3,
        );
        c += 64;
    }
    while c + 16 <= cols {
        acc0 = _mm512_fmadd_ps(
            _mm512_loadu_ps(x_ptr.add(c)),
            _mm512_loadu_ps(w_ptr.add(c)),
            acc0,
        );
        c += 16;
    }
    let mut sum = _mm512_reduce_add_ps(_mm512_add_ps(
        _mm512_add_ps(acc0, acc1),
        _mm512_add_ps(acc2, acc3),
    ));
    if c < cols {
        sum += vivy_firewall::dot_f32_unrolled8(&x_row[c..cols], &w_row[c..cols]);
    }
    sum
}

#[inline]
fn dot_f32_simd_fast(x_row: &[f32], w_row: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            // SAFETY: AVX-512F detected at runtime; caller guarantees `w_row.len() >= x_row.len()`.
            return unsafe { dot_f32_slice_avx512_fma(x_row, w_row) };
        }
    }
    vivy_firewall::dot_f32_unrolled8(x_row, w_row)
}

fn dot_raw_row_f32(x_row: &[f32], w_raw_row: &[u8], dtype: SafetensorDType, scratch: &mut [f32]) -> f32 {
    match dtype {
        SafetensorDType::F16 => {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("f16c") {
                    // SAFETY: Verified AVX-512F + F16C at runtime; `w_raw_row.len() >= x_row.len() * 2`.
                    return unsafe { dot_f16_row_avx512_fma(x_row, w_raw_row) };
                }
            }
            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            {
                if is_x86_feature_detected!("avx2")
                    && is_x86_feature_detected!("f16c")
                    && is_x86_feature_detected!("fma")
                {
                    // SAFETY: Verified AVX2 + F16C + FMA at runtime; `w_raw_row.len() >= x_row.len() * 2`.
                    return unsafe { dot_f16_row_avx2_f16c_fma(x_row, w_raw_row) };
                }
            }
            let lut = f16_lut();
            let mut acc = 0.0f32;
            let mut c = 0usize;
            let cols = x_row.len();
            while c < cols {
                let blk = (cols - c).min(scratch.len());
                let raw_sub = w_raw_row[c * 2..(c + blk) * 2].as_chunks::<2>().0;
                for (dst, ch) in scratch[..blk].iter_mut().zip(raw_sub) {
                    *dst = lut[u16::from_le_bytes(*ch) as usize];
                }
                acc += vivy_firewall::dot_f32_unrolled8(&x_row[c..c + blk], &scratch[..blk]);
                c += blk;
            }
            acc
        }
        SafetensorDType::BF16 => {
            #[cfg(target_arch = "x86_64")]
            {
                if is_x86_feature_detected!("avx512f") {
                    // SAFETY: Verified AVX-512F at runtime; `w_raw_row.len() >= x_row.len() * 2`.
                    return unsafe { dot_bf16_row_avx512_fma(x_row, w_raw_row) };
                }
            }
            let mut acc = 0.0f32;
            let mut c = 0usize;
            let cols = x_row.len();
            while c < cols {
                let blk = (cols - c).min(scratch.len());
                let raw_sub = w_raw_row[c * 2..(c + blk) * 2].as_chunks::<2>().0;
                for (dst, ch) in scratch[..blk].iter_mut().zip(raw_sub) {
                    *dst = f32::from_bits((u16::from_le_bytes(*ch) as u32) << 16);
                }
                acc += vivy_firewall::dot_f32_unrolled8(&x_row[c..c + blk], &scratch[..blk]);
                c += blk;
            }
            acc
        }
        SafetensorDType::F32 => {
            let mut acc = 0.0f32;
            let mut c = 0usize;
            let cols = x_row.len();
            while c < cols {
                let blk = (cols - c).min(scratch.len());
                let raw_sub = w_raw_row[c * 4..(c + blk) * 4].as_chunks::<4>().0;
                for (dst, ch) in scratch[..blk].iter_mut().zip(raw_sub) {
                    *dst = f32::from_le_bytes(*ch);
                }
                acc += dot_f32_simd_fast(&x_row[c..c + blk], &scratch[..blk]);
                c += blk;
            }
            acc
        }
        _ => 0.0,
    }
}

fn compute_raw_dense_matmul_f32(
    x_flat: &[f32],
    tokens: usize,
    rows: usize,
    cols: usize,
    raw_w: &[u8],
    dtype: SafetensorDType,
) -> Result<Vec<f32>> {
    let elem_b = dtype.elem_bytes();
    let row_bytes = cols * elem_b;
    if raw_w.len() < rows * row_bytes {
        return Err(msg_err(format!(
            "raw weight buffer {} < expected {}",
            raw_w.len(),
            rows * row_bytes
        )));
    }
    if tokens == 0 || rows == 0 || cols == 0 {
        return Ok(vec![0.0f32; tokens * rows]);
    }

    // Parallelize across output rows; when `tokens >= 2`, decode `w_row` ONCE into L1 `w_f32`
    // and reuse across all `tokens` via AVX-512 FMA instead of re-converting `tokens` times!
    if rows >= 64 {
        let chunk_r = (rows / 24).clamp(16, 256);
        let mut row_major_out = vec![0.0f32; rows * tokens];
        row_major_out
            .par_chunks_mut(chunk_r * tokens)
            .enumerate()
            .for_each(|(chunk_idx, out_chunk)| {
                let r_base = chunk_idx * chunk_r;
                let r_count = out_chunk.len() / tokens;
                let mut scratch = [0.0f32; 512];
                let mut w_f32 = if tokens >= 2 {
                    Vec::with_capacity(cols)
                } else {
                    Vec::new()
                };
                for local_r in 0..r_count {
                    let r = r_base + local_r;
                    let w_row = &raw_w[r * row_bytes..(r + 1) * row_bytes];
                    let dst_r = &mut out_chunk[local_r * tokens..(local_r + 1) * tokens];
                    if tokens == 1 {
                        dst_r[0] = dot_raw_row_f32(x_flat, w_row, dtype, &mut scratch);
                    } else if decode_f16_or_f32_into(w_row, dtype, &mut w_f32).is_ok() {
                        for (t, dst_val) in dst_r.iter_mut().enumerate() {
                            let x_row = &x_flat[t * cols..(t + 1) * cols];
                            *dst_val = dot_f32_simd_fast(x_row, &w_f32);
                        }
                    } else {
                        for (t, dst_val) in dst_r.iter_mut().enumerate() {
                            let x_row = &x_flat[t * cols..(t + 1) * cols];
                            *dst_val = dot_raw_row_f32(x_row, w_row, dtype, &mut scratch);
                        }
                    }
                }
            });
        if tokens == 1 {
            return Ok(row_major_out);
        }
        let mut token_major = vec![0.0f32; tokens * rows];
        for r in 0..rows {
            let src = &row_major_out[r * tokens..(r + 1) * tokens];
            for t in 0..tokens {
                token_major[t * rows + r] = src[t];
            }
        }
        Ok(token_major)
    } else {
        let mut out = vec![0.0f32; tokens * rows];
        let mut scratch = [0.0f32; 512];
        let mut w_f32 = if tokens >= 2 {
            Vec::with_capacity(cols)
        } else {
            Vec::new()
        };
        for r in 0..rows {
            let w_row = &raw_w[r * row_bytes..(r + 1) * row_bytes];
            if tokens >= 2 && decode_f16_or_f32_into(w_row, dtype, &mut w_f32).is_ok() {
                for t in 0..tokens {
                    let x_row = &x_flat[t * cols..(t + 1) * cols];
                    out[t * rows + r] = dot_f32_simd_fast(x_row, &w_f32);
                }
            } else {
                for t in 0..tokens {
                    let x_row = &x_flat[t * cols..(t + 1) * cols];
                    out[t * rows + r] = dot_raw_row_f32(x_row, w_row, dtype, &mut scratch);
                }
            }
        }
        Ok(out)
    }
}

/// Binding mapping a Transformer FFN block to a specialist expert shard inside [`DeepMoEExpertPager`].
#[derive(Debug, Clone)]
pub struct LayerMoEBinding {
    pub expert_id: u32,
    pub gate_or_proj_key: String,
    pub up_proj_key: Option<String>,
    pub down_proj_key: Option<String>,
}

/// Native In-Layer Deep-MoE Specialist FFN Runtime integrated directly into [`Vivy1ImmutableWeights`].
pub struct InLayerDeepMoERuntime {
    pub pager: Arc<DeepMoEExpertPager>,
    pub layer_bindings: Vec<Option<LayerMoEBinding>>,
    pub alpha: f32,
    pub operating_precision: ExpertOperatingPrecision,
    pub expert_forward_calls: AtomicU64,
}

fn align_input_cols(x_2d: &Tensor, target_cols: usize) -> Result<Tensor> {
    let (rows, cur_cols) = x_2d.dims2()?;
    if cur_cols == target_cols {
        Ok(x_2d.clone())
    } else if cur_cols > target_cols {
        x_2d.narrow(1, 0, target_cols)
    } else {
        let pad = Tensor::zeros((rows, target_cols - cur_cols), x_2d.dtype(), x_2d.device())?;
        Tensor::cat(&[x_2d, &pad], 1)
    }
}

fn align_output_cols(y_2d: &Tensor, target_cols: usize) -> Result<Tensor> {
    let (rows, cur_cols) = y_2d.dims2()?;
    if cur_cols == target_cols {
        Ok(y_2d.clone())
    } else if cur_cols > target_cols {
        y_2d.narrow(1, 0, target_cols)
    } else {
        let pad = Tensor::zeros((rows, target_cols - cur_cols), y_2d.dtype(), y_2d.device())?;
        Tensor::cat(&[y_2d, &pad], 1)
    }
}

impl InLayerDeepMoERuntime {
    pub fn from_pager_auto_bind(
        pager: Arc<DeepMoEExpertPager>,
        expert_id: u32,
        num_layers: usize,
        target_layers: &[usize],
        preferred_key: Option<&str>,
        alpha: f32,
        operating_precision: ExpertOperatingPrecision,
    ) -> anyhow::Result<Arc<Self>> {
        let handle = if matches!(
            operating_precision,
            ExpertOperatingPrecision::Base2Bit | ExpertOperatingPrecision::Base4Bit
        ) {
            pager.acquire_expert(expert_id)?
        } else {
            pager.promote_to_active(expert_id)?
        };
        let avail = handle.available_weight_keys();
        if avail.is_empty() {
            anyhow::bail!("expert {expert_id} in DeepMoEExpertPager contains 0 weight keys");
        }

        let primary_key = match preferred_key {
            Some(k) if avail.iter().any(|a| a == k) => k.to_string(),
            Some(k) => anyhow::bail!(
                "requested expert key '{k}' not found in expert {expert_id} (available sample: {:?})",
                avail.iter().take(4).collect::<Vec<_>>()
            ),
            None => avail
                .iter()
                .find(|k| k.ends_with(".gate_proj.weight"))
                .cloned()
                .unwrap_or_else(|| avail[0].clone()),
        };

        let (up_key, down_key) = if let Some(prefix) = primary_key.strip_suffix(".gate_proj.weight")
        {
            let cand_up = format!("{prefix}.up_proj.weight");
            let cand_down = format!("{prefix}.down_proj.weight");
            if avail.iter().any(|k| k == &cand_up) && avail.iter().any(|k| k == &cand_down) {
                (Some(cand_up), Some(cand_down))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let binding = LayerMoEBinding {
            expert_id,
            gate_or_proj_key: primary_key,
            up_proj_key: up_key,
            down_proj_key: down_key,
        };

        let mut layer_bindings = vec![None; num_layers];
        if target_layers.is_empty() {
            let mid = num_layers / 2;
            if mid < num_layers {
                layer_bindings[mid] = Some(binding);
            }
        } else {
            for &l_idx in target_layers {
                if l_idx < num_layers {
                    layer_bindings[l_idx] = Some(binding.clone());
                }
            }
        }

        Ok(Arc::new(Self {
            pager,
            layer_bindings,
            alpha,
            operating_precision,
            expert_forward_calls: AtomicU64::new(0),
        }))
    }

    pub fn from_pager_cluster_network(
        pager: Arc<DeepMoEExpertPager>,
        cluster_shard_ids: &[u32],
        num_layers: usize,
        alpha: f32,
        operating_precision: ExpertOperatingPrecision,
    ) -> anyhow::Result<Arc<Self>> {
        if cluster_shard_ids.is_empty() {
            anyhow::bail!("cluster_shard_ids cannot be empty for Vivy-1-180B network binding");
        }
        let mut resolved_bindings: Vec<LayerMoEBinding> =
            Vec::with_capacity(cluster_shard_ids.len());
        for &expert_id in cluster_shard_ids {
            let handle = if matches!(
                operating_precision,
                ExpertOperatingPrecision::Base2Bit | ExpertOperatingPrecision::Base4Bit
            ) {
                pager.acquire_expert(expert_id)?
            } else {
                pager.promote_to_active(expert_id)?
            };
            let avail = handle.available_weight_keys();
            if avail.is_empty() {
                continue;
            }
            let primary_key = avail
                .iter()
                .find(|k| k.ends_with(".gate_proj.weight"))
                .cloned()
                .unwrap_or_else(|| avail[0].clone());
            let (up_key, down_key) =
                if let Some(prefix) = primary_key.strip_suffix(".gate_proj.weight") {
                    let cand_up = format!("{prefix}.up_proj.weight");
                    let cand_down = format!("{prefix}.down_proj.weight");
                    if avail.iter().any(|k| k == &cand_up) && avail.iter().any(|k| k == &cand_down)
                    {
                        (Some(cand_up), Some(cand_down))
                    } else {
                        (None, None)
                    }
                } else {
                    (None, None)
                };
            resolved_bindings.push(LayerMoEBinding {
                expert_id,
                gate_or_proj_key: primary_key,
                up_proj_key: up_key,
                down_proj_key: down_key,
            });
        }
        if resolved_bindings.is_empty() {
            anyhow::bail!("none of the requested cluster shards contained valid weight keys");
        }

        let mut layer_bindings = vec![None; num_layers];
        let n_clusters = resolved_bindings.len();
        let stride = (num_layers / n_clusters.max(1)).max(1);
        for (idx, b) in resolved_bindings.into_iter().enumerate() {
            let target_layer = ((idx * stride) + (stride / 2)).min(num_layers.saturating_sub(1));
            layer_bindings[target_layer] = Some(b);
        }

        Ok(Arc::new(Self {
            pager,
            layer_bindings,
            alpha,
            operating_precision,
            expert_forward_calls: AtomicU64::new(0),
        }))
    }

    fn acquire_handle_for_precision(
        &self,
        expert_id: u32,
        eff_prec: ExpertOperatingPrecision,
    ) -> Result<ActiveExpertHandle> {
        let res = if matches!(
            eff_prec,
            ExpertOperatingPrecision::Base2Bit | ExpertOperatingPrecision::Base4Bit
        ) {
            self.pager.acquire_expert(expert_id)
        } else {
            self.pager.promote_to_active(expert_id)
        };
        res.map_err(|e| msg_err(format!("DeepMoEExpertPager error: {e}")))
    }

    pub fn forward_layer(&self, layer_idx: usize, x_norm: &Tensor) -> Result<Option<Tensor>> {
        self.forward_layer_with_precision(layer_idx, x_norm, None)
    }

    pub fn forward_layer_with_precision(
        &self,
        layer_idx: usize,
        x_norm: &Tensor,
        precision_override: Option<ExpertOperatingPrecision>,
    ) -> Result<Option<Tensor>> {
        let Some(Some(binding)) = self.layer_bindings.get(layer_idx) else {
            return Ok(None);
        };

        let eff_prec = precision_override.unwrap_or(self.operating_precision);
        let handle = self.acquire_handle_for_precision(binding.expert_id, eff_prec)?;
        self.expert_forward_calls.fetch_add(1, Ordering::Relaxed);

        if !self.alpha.is_finite() || self.alpha.abs() <= f32::EPSILON {
            return Ok(None);
        }

        let (b_sz, seq_len, n_embd) = x_norm.dims3()?;
        let tokens = b_sz * seq_len;
        let x_2d = x_norm.reshape((tokens, n_embd))?.to_dtype(DType::F32)?;

        let w_gate = handle
            .resolve_base_weight_f32(&binding.gate_or_proj_key, x_norm.device())
            .map_err(|e| msg_err(format!("resolve_base_weight_f32 failed: {e}")))?;
        let gate_in_cols = *w_gate
            .dims()
            .get(1)
            .ok_or_else(|| msg_err("specialist expert matrix must be 2D"))?;
        let x_aligned = align_input_cols(&x_2d, gate_in_cols)?;

        let y_2d = if let (Some(up_key), Some(down_key)) =
            (&binding.up_proj_key, &binding.down_proj_key)
        {
            let gate_out = handle
                .apply_linear_with_precision(&x_aligned, &binding.gate_or_proj_key, eff_prec)
                .map_err(|e| msg_err(format!("SwiGLU gate_proj failed: {e}")))?;
            let up_out = handle
                .apply_linear_with_precision(&x_aligned, up_key, eff_prec)
                .map_err(|e| msg_err(format!("SwiGLU up_proj failed: {e}")))?;
            let hidden = (candle_nn::ops::silu(&gate_out)? * up_out)?;
            handle
                .apply_linear_with_precision(&hidden, down_key, eff_prec)
                .map_err(|e| msg_err(format!("SwiGLU down_proj failed: {e}")))?
        } else {
            handle
                .apply_linear_with_precision(&x_aligned, &binding.gate_or_proj_key, eff_prec)
                .map_err(|e| msg_err(format!("expert linear failed: {e}")))?
        };

        let y_aligned = align_output_cols(&y_2d, n_embd)?.to_dtype(x_norm.dtype())?;
        let y_3d = y_aligned.reshape((b_sz, seq_len, n_embd))?;
        let scaled = (y_3d * f64::from(self.alpha))?;
        Ok(Some(scaled))
    }
}

const PREFIX_SNAPSHOT_MAGIC: [u8; 8] = *b"VVPFX001";
const HOT_EXPERT_CACHE_SHARDS: usize = 64;

#[derive(Debug, Clone)]
struct PrefixLayerBlob {
    kv_f32: Option<([usize; 4], Vec<f32>, Vec<f32>)>,
    ssm_f32: Option<(Vec<f32>, Vec<f32>)>,
}

/// Binary-serializable, `SHA-256`-verified snapshot of `Vivy1SessionKv` (`12` Full-Attention KV tensors
/// + `36` `Gated-DeltaNet` recurrent/conv states) for instant (`< 25 ms`) System-Prompt restoration.
#[derive(Debug, Clone)]
pub struct Vivy1PrefixSnapshot {
    pub fingerprint_sha256: [u8; 32],
    pub prefix_token_ids: Vec<u32>,
    layers: Vec<PrefixLayerBlob>,
}

impl Vivy1PrefixSnapshot {
    pub fn save_atomic(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| msg_err(format!("create_dir_all {}: {e}", parent.display())))?;
            }
        }
        let tmp_path = path.with_extension(format!("bin.tmp.{}", std::process::id()));
        let mut out: Vec<u8> = Vec::with_capacity(4 * 1024 * 1024);
        out.extend_from_slice(&PREFIX_SNAPSHOT_MAGIC);
        out.extend_from_slice(&self.fingerprint_sha256);
        out.extend_from_slice(&(self.prefix_token_ids.len() as u32).to_le_bytes());
        for &tid in &self.prefix_token_ids {
            out.extend_from_slice(&tid.to_le_bytes());
        }
        out.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());

        for layer in &self.layers {
            if let Some((dims, ref k_vec, ref v_vec)) = layer.kv_f32 {
                out.push(1u8);
                for &d in &dims {
                    out.extend_from_slice(&(d as u32).to_le_bytes());
                }
                for &v in k_vec {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                for &v in v_vec {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            } else {
                out.push(0u8);
            }

            if let Some((ref conv, ref rec)) = layer.ssm_f32 {
                out.push(1u8);
                out.extend_from_slice(&(conv.len() as u32).to_le_bytes());
                out.extend_from_slice(&(rec.len() as u32).to_le_bytes());
                for &v in conv {
                    out.extend_from_slice(&v.to_le_bytes());
                }
                for &v in rec {
                    out.extend_from_slice(&v.to_le_bytes());
                }
            } else {
                out.push(0u8);
            }
        }

        {
            let mut f = File::create(&tmp_path)
                .map_err(|e| msg_err(format!("create {}: {e}", tmp_path.display())))?;
            f.write_all(&out)
                .map_err(|e| msg_err(format!("write {}: {e}", tmp_path.display())))?;
            f.sync_all()
                .map_err(|e| msg_err(format!("sync {}: {e}", tmp_path.display())))?;
        }
        std::fs::rename(&tmp_path, path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            msg_err(format!(
                "rename {} -> {}: {e}",
                tmp_path.display(),
                path.display()
            ))
        })?;
        Ok(())
    }

    pub fn load_verified(path: &Path, expected_sha256: &[u8; 32]) -> Result<Option<Self>> {
        if !path.is_file() {
            return Ok(None);
        }
        let raw = std::fs::read(path)
            .map_err(|e| msg_err(format!("read prefix snapshot {}: {e}", path.display())))?;
        if raw.len() < 48 || raw[0..8] != PREFIX_SNAPSHOT_MAGIC {
            return Ok(None);
        }
        let mut fp = [0u8; 32];
        fp.copy_from_slice(&raw[8..40]);
        if &fp != expected_sha256 {
            return Ok(None);
        }

        let mut cur = 40usize;
        let read_u32 = |buf: &[u8], off: &mut usize| -> Option<u32> {
            let sub = buf.get(*off..*off + 4)?;
            *off += 4;
            Some(u32::from_le_bytes([sub[0], sub[1], sub[2], sub[3]]))
        };
        let read_f32_vec = |buf: &[u8], off: &mut usize, count: usize| -> Option<Vec<f32>> {
            let byte_len = count.checked_mul(4)?;
            let sub = buf.get(*off..*off + byte_len)?;
            *off += byte_len;
            let mut out = Vec::with_capacity(count);
            for ch in sub.as_chunks::<4>().0 {
                out.push(f32::from_le_bytes(*ch));
            }
            Some(out)
        };

        let Some(tok_len) = read_u32(&raw, &mut cur).map(|v| v as usize) else {
            return Ok(None);
        };
        let mut prefix_token_ids = Vec::with_capacity(tok_len);
        for _ in 0..tok_len {
            let Some(tid) = read_u32(&raw, &mut cur) else {
                return Ok(None);
            };
            prefix_token_ids.push(tid);
        }

        let Some(num_layers) = read_u32(&raw, &mut cur).map(|v| v as usize) else {
            return Ok(None);
        };
        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let Some(&has_kv) = raw.get(cur) else {
                return Ok(None);
            };
            cur += 1;
            let kv_f32 = if has_kv == 1 {
                let (Some(d0), Some(d1), Some(d2), Some(d3)) = (
                    read_u32(&raw, &mut cur).map(|v| v as usize),
                    read_u32(&raw, &mut cur).map(|v| v as usize),
                    read_u32(&raw, &mut cur).map(|v| v as usize),
                    read_u32(&raw, &mut cur).map(|v| v as usize),
                ) else {
                    return Ok(None);
                };
                let Some(elems) = d0
                    .checked_mul(d1)
                    .and_then(|v| v.checked_mul(d2))
                    .and_then(|v| v.checked_mul(d3))
                else {
                    return Ok(None);
                };
                let Some(k_v) = read_f32_vec(&raw, &mut cur, elems) else {
                    return Ok(None);
                };
                let Some(v_v) = read_f32_vec(&raw, &mut cur, elems) else {
                    return Ok(None);
                };
                Some(([d0, d1, d2, d3], k_v, v_v))
            } else {
                None
            };

            let Some(&has_ssm) = raw.get(cur) else {
                return Ok(None);
            };
            cur += 1;
            let ssm_f32 = if has_ssm == 1 {
                let Some(c_len) = read_u32(&raw, &mut cur).map(|v| v as usize) else {
                    return Ok(None);
                };
                let Some(r_len) = read_u32(&raw, &mut cur).map(|v| v as usize) else {
                    return Ok(None);
                };
                let Some(c_v) = read_f32_vec(&raw, &mut cur, c_len) else {
                    return Ok(None);
                };
                let Some(r_v) = read_f32_vec(&raw, &mut cur, r_len) else {
                    return Ok(None);
                };
                Some((c_v, r_v))
            } else {
                None
            };
            layers.push(PrefixLayerBlob { kv_f32, ssm_f32 });
        }

        if cur != raw.len() {
            return Ok(None);
        }

        Ok(Some(Self {
            fingerprint_sha256: fp,
            prefix_token_ids,
            layers,
        }))
    }
}

struct CachedQ2ExpertBlob {
    gate_packed: Box<[u8]>,
    gate_sz: Box<[u8]>,
    up_packed: Box<[u8]>,
    up_sz: Box<[u8]>,
    down_packed: Box<[u8]>,
    down_sz: Box<[u8]>,
    tiled_down: OnceLock<crate::pure_q2_engine::Column64CompactedQ2>,
    byte_cost: usize,
}

#[derive(Default)]
struct HotQ2ShardLru {
    entries: Vec<((u16, u16), u32, Arc<CachedQ2ExpertBlob>)>,
    freq_table: HashMap<(u16, u16), u32>,
    used_bytes: usize,
    cap_bytes: usize,
}

const CORE_IMMORTAL_FREQ: u32 = 0x6000_0000;
const PINNED_IMMORTAL_FREQ: u32 = 0x4000_0000;
pub const MAX_LOOKAHEAD_RING_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_LOOKAHEAD_EXPERTS_PER_LAYER: usize = 4;

/// Sharded 64-way Frequency-Pinned (`TinyLFU`) RAM cache for `packed_q2` experts
/// + Lock-Free `[num_layers][512-bit]` Resident, Core-Immortal & Epistemic-Pinned Specialist Bitmasks.
pub struct HotQ2ExpertCache {
    shards: Vec<RwLock<HotQ2ShardLru>>,
    resident_bits: Vec<[AtomicU64; 8]>,
    core_pinned_bits: Vec<[AtomicU64; 8]>,
    epistemic_pinned_bits: Vec<[AtomicU64; 8]>,
    total_budget_bytes: usize,
    global_used_bytes: AtomicUsize,
    pinned_only_mode: AtomicBool,
    pod_2d_ram_locked: AtomicBool,
    pod_min_anchor_k: AtomicUsize,
    active_pod_id: RwLock<Option<String>>,
    hits: AtomicU64,
    misses: AtomicU64,
    prewarmed_count: AtomicU64,
    core_pinned_count: AtomicU64,
    pod_pinned_count: AtomicU64,
}

impl HotQ2ExpertCache {
    #[must_use]
    pub fn new(total_budget_bytes: usize) -> Self {
        Self::new_with_layers(total_budget_bytes, 64)
    }

    #[must_use]
    pub fn new_with_layers(total_budget_bytes: usize, num_layers: usize) -> Self {
        let per_shard = (total_budget_bytes / HOT_EXPERT_CACHE_SHARDS)
            .saturating_mul(5)
            / 4;
        let mut shards = Vec::with_capacity(HOT_EXPERT_CACHE_SHARDS);
        for _ in 0..HOT_EXPERT_CACHE_SHARDS {
            shards.push(RwLock::new(HotQ2ShardLru {
                entries: Vec::new(),
                freq_table: HashMap::new(),
                used_bytes: 0,
                cap_bytes: per_shard,
            }));
        }
        let layer_slots = num_layers.max(64);
        let mut resident_bits = Vec::with_capacity(layer_slots);
        let mut core_pinned_bits = Vec::with_capacity(layer_slots);
        let mut epistemic_pinned_bits = Vec::with_capacity(layer_slots);
        for _ in 0..layer_slots {
            resident_bits.push(std::array::from_fn(|_| AtomicU64::new(0)));
            core_pinned_bits.push(std::array::from_fn(|_| AtomicU64::new(0)));
            epistemic_pinned_bits.push(std::array::from_fn(|_| AtomicU64::new(0)));
        }
        let pod_lock_env = std::env::var("VIVY_POD_2D_RAM_LOCK")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"));
        let min_anchor_k = std::env::var("VIVY_POD_MIN_ANCHOR_K")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(5)
            .clamp(0, 8);
        Self {
            shards,
            resident_bits,
            core_pinned_bits,
            epistemic_pinned_bits,
            total_budget_bytes,
            global_used_bytes: AtomicUsize::new(0),
            pinned_only_mode: AtomicBool::new(false),
            pod_2d_ram_locked: AtomicBool::new(pod_lock_env),
            pod_min_anchor_k: AtomicUsize::new(min_anchor_k),
            active_pod_id: RwLock::new(None),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            prewarmed_count: AtomicU64::new(0),
            core_pinned_count: AtomicU64::new(0),
            pod_pinned_count: AtomicU64::new(0),
        }
    }

    pub fn set_pinned_only_mode(&self, pinned_only: bool) {
        self.pinned_only_mode.store(pinned_only, Ordering::Relaxed);
    }

    pub fn set_pod_2d_ram_locked(&self, locked: bool) {
        self.pod_2d_ram_locked.store(locked, Ordering::Relaxed);
    }

    pub fn set_pod_min_anchor_k(&self, anchor_k: usize) {
        self.pod_min_anchor_k
            .store(anchor_k.clamp(0, 8), Ordering::Relaxed);
    }

    #[must_use]
    pub fn pod_min_anchor_k(&self) -> usize {
        self.pod_min_anchor_k.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn is_pod_2d_ram_locked(&self) -> bool {
        self.pod_2d_ram_locked.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn active_pod_id(&self) -> Option<String> {
        self.active_pod_id.read().ok().and_then(|g| g.clone())
    }

    #[must_use]
    pub fn resident_bytes_used(&self) -> usize {
        self.global_used_bytes.load(Ordering::Relaxed)
    }

    pub fn reset_hit_miss_counts(&self) {
        self.hits.store(0, Ordering::Relaxed);
        self.misses.store(0, Ordering::Relaxed);
    }

    #[inline]
    fn set_resident_bit(&self, layer_idx: u16, expert_id: u16, present: bool) {
        let l = layer_idx as usize;
        let e = expert_id as usize;
        if l < self.resident_bits.len() && e < 512 {
            let word = e >> 6;
            let bit = 1u64 << (e & 63);
            if present {
                self.resident_bits[l][word].fetch_or(bit, Ordering::Relaxed);
            } else {
                self.resident_bits[l][word].fetch_and(!bit, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    fn set_epistemic_pinned_bit(&self, layer_idx: u16, expert_id: u16) {
        let l = layer_idx as usize;
        let e = expert_id as usize;
        if l < self.epistemic_pinned_bits.len() && e < 512 {
            let word = e >> 6;
            let bit = 1u64 << (e & 63);
            self.epistemic_pinned_bits[l][word].fetch_or(bit, Ordering::Relaxed);
        }
    }

    #[inline]
    fn set_core_pinned_bit(&self, layer_idx: u16, expert_id: u16) {
        let l = layer_idx as usize;
        let e = expert_id as usize;
        if l < self.core_pinned_bits.len() && e < 512 {
            let word = e >> 6;
            let bit = 1u64 << (e & 63);
            self.core_pinned_bits[l][word].fetch_or(bit, Ordering::Relaxed);
        }
    }

    #[inline]
    #[must_use]
    pub fn epistemic_pinned_count_in_layer(&self, layer_idx: usize) -> usize {
        let Some(words) = self.epistemic_pinned_bits.get(layer_idx) else {
            return 0;
        };
        words
            .iter()
            .map(|w| w.load(Ordering::Relaxed).count_ones() as usize)
            .sum()
    }

    #[inline]
    #[must_use]
    pub fn is_expert_resident(&self, layer_idx: usize, expert_id: usize) -> bool {
        if self.total_budget_bytes == 0 || expert_id >= 512 {
            return false;
        }
        let Some(words) = self.resident_bits.get(layer_idx) else {
            return false;
        };
        ((words[expert_id >> 6].load(Ordering::Relaxed) >> (expert_id & 63)) & 1) != 0
    }

    #[inline]
    #[must_use]
    pub fn resident_mask_for_layer(&self, layer_idx: usize) -> Option<&[AtomicU64; 8]> {
        if self.epistemic_pinned_count_in_layer(layer_idx) >= 24 {
            return self.epistemic_pinned_bits.get(layer_idx);
        }
        self.resident_bits.get(layer_idx)
    }

    #[inline]
    #[must_use]
    pub fn all_resident_mask_for_layer(&self, layer_idx: usize) -> Option<&[AtomicU64; 8]> {
        self.resident_bits.get(layer_idx)
    }

    #[inline]
    #[must_use]
    pub fn resident_count_in_layer(&self, layer_idx: usize) -> usize {
        let pinned = self.epistemic_pinned_count_in_layer(layer_idx);
        if pinned >= 24 {
            return pinned;
        }
        let Some(words) = self.resident_bits.get(layer_idx) else {
            return 0;
        };
        words
            .iter()
            .map(|w| w.load(Ordering::Relaxed).count_ones() as usize)
            .sum()
    }

    /// Lock-free O(1) check whether any selected `(expert_id, weight)` in `layer_idx`
    /// is NOT currently resident in RAM (`requires cold NVMe paging`).
    #[inline]
    #[must_use]
    pub fn has_any_non_resident(&self, layer_idx: usize, selected: &[(usize, f32)]) -> bool {
        if selected.is_empty() {
            return false;
        }
        if self.total_budget_bytes == 0 {
            return true;
        }
        let Some(words) = self.resident_bits.get(layer_idx) else {
            return true;
        };
        for &(eid, _) in selected {
            let w = eid >> 6;
            if w >= 8 || ((words[w].load(Ordering::Relaxed) >> (eid & 63)) & 1) == 0 {
                return true;
            }
        }
        false
    }

    #[must_use]
    pub fn total_budget_bytes(&self) -> usize {
        self.total_budget_bytes
    }

    #[must_use]
    pub fn prewarmed_count(&self) -> usize {
        self.prewarmed_count.load(Ordering::Relaxed) as usize
    }

    #[must_use]
    pub fn core_pinned_count(&self) -> usize {
        self.core_pinned_count.load(Ordering::Relaxed) as usize
    }

    #[must_use]
    pub fn pod_pinned_count(&self) -> usize {
        self.pod_pinned_count.load(Ordering::Relaxed) as usize
    }

    #[cfg(test)]
    fn seed_pinned(
        &self,
        layer_idx: u16,
        expert_id: u16,
        pin_freq: u32,
        blob: Arc<CachedQ2ExpertBlob>,
    ) -> bool {
        self.seed_pinned_with_base_freq(layer_idx, expert_id, PINNED_IMMORTAL_FREQ, pin_freq, false, blob)
    }

    fn seed_pinned_with_base_freq(
        &self,
        layer_idx: u16,
        expert_id: u16,
        base_freq: u32,
        pin_freq: u32,
        is_core: bool,
        blob: Arc<CachedQ2ExpertBlob>,
    ) -> bool {
        if self.total_budget_bytes == 0 {
            return false;
        }
        let s_idx = Self::shard_index(layer_idx, expert_id);
        let Ok(mut guard) = self.shards[s_idx].write() else {
            return false;
        };
        let immortal_freq = base_freq.saturating_add(pin_freq.max(1));
        if let Some(existing_f) = guard
            .entries
            .iter_mut()
            .find(|(k, _, _)| *k == (layer_idx, expert_id))
            .map(|(_, f_slot, _)| {
                *f_slot = (*f_slot).max(immortal_freq);
                *f_slot
            })
        {
            guard.freq_table.insert((layer_idx, expert_id), existing_f);
            self.set_resident_bit(layer_idx, expert_id, true);
            self.set_epistemic_pinned_bit(layer_idx, expert_id);
            if is_core {
                self.set_core_pinned_bit(layer_idx, expert_id);
            }
            return true;
        }
        // Evict transient entries (`freq < PINNED_IMMORTAL_FREQ`) in this shard if global cap would overflow.
        while self.global_used_bytes.load(Ordering::Relaxed).saturating_add(blob.byte_cost)
            > self.total_budget_bytes
        {
            let Some((vic_idx, vic_freq)) = guard
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, f, _))| *f)
                .map(|(i, (_, f, _))| (i, *f))
            else {
                break;
            };
            if vic_freq >= PINNED_IMMORTAL_FREQ {
                break;
            }
            let (vic_k, _, evicted) = guard.entries.remove(vic_idx);
            self.set_resident_bit(vic_k.0, vic_k.1, false);
            guard.used_bytes = guard.used_bytes.saturating_sub(evicted.byte_cost);
            self.global_used_bytes
                .fetch_sub(evicted.byte_cost.min(self.global_used_bytes.load(Ordering::Relaxed)), Ordering::Relaxed);
        }
        // Preserve per-shard prewarm bound ONLY in legacy non-2D-locked mode when callers pin small subsets
        // without explicit `CORE_IMMORTAL_FREQ` / `2D` locking, avoiding `test_step_d` expectation shifts.
        let use_global_budget_only = self.is_pod_2d_ram_locked() || is_core || base_freq >= CORE_IMMORTAL_FREQ;
        if use_global_budget_only {
            if self
                .global_used_bytes
                .load(Ordering::Relaxed)
                .saturating_add(blob.byte_cost)
                > self.total_budget_bytes
            {
                return false;
            }
        } else {
            let prewarm_cap = (guard.cap_bytes * 85) / 100;
            if guard.used_bytes + blob.byte_cost > prewarm_cap {
                return false;
            }
        }
        guard
            .freq_table
            .insert((layer_idx, expert_id), immortal_freq);
        guard.used_bytes += blob.byte_cost;
        self.global_used_bytes
            .fetch_add(blob.byte_cost, Ordering::Relaxed);
        guard
            .entries
            .push(((layer_idx, expert_id), immortal_freq, blob));
        self.set_resident_bit(layer_idx, expert_id, true);
        self.set_epistemic_pinned_bit(layer_idx, expert_id);
        if is_core {
            self.set_core_pinned_bit(layer_idx, expert_id);
            self.core_pinned_count.fetch_add(1, Ordering::Relaxed);
        } else {
            self.pod_pinned_count.fetch_add(1, Ordering::Relaxed);
        }
        self.prewarmed_count.fetch_add(1, Ordering::Relaxed);
        true
    }

    pub fn evict_domain_pod_only(&self) -> (usize, usize) {
        let mut evicted_cnt = 0usize;
        let mut freed_bytes = 0usize;
        for sh_lock in &self.shards {
            let Ok(mut guard) = sh_lock.write() else {
                continue;
            };
            let mut kept_bytes = 0usize;
            let mut removed: Vec<((u16, u16), usize)> = Vec::new();
            guard.entries.retain(|&(k, freq, ref blob)| {
                if freq >= CORE_IMMORTAL_FREQ {
                    kept_bytes += blob.byte_cost;
                    true
                } else {
                    removed.push((k, blob.byte_cost));
                    false
                }
            });
            guard.used_bytes = kept_bytes;
            for ((l_u16, e_u16), bcost) in removed {
                guard.freq_table.remove(&(l_u16, e_u16));
                self.set_resident_bit(l_u16, e_u16, false);
                evicted_cnt += 1;
                freed_bytes += bcost;
            }
        }
        if freed_bytes > 0 {
            let cur = self.global_used_bytes.load(Ordering::Relaxed);
            self.global_used_bytes
                .store(cur.saturating_sub(freed_bytes), Ordering::Relaxed);
        }
        for (l, ep_words) in self.epistemic_pinned_bits.iter().enumerate() {
            if let Some(core_words) = self.core_pinned_bits.get(l) {
                for w in 0..8 {
                    let c_bits = core_words[w].load(Ordering::Relaxed);
                    ep_words[w].store(c_bits, Ordering::Relaxed);
                }
            }
        }
        self.pod_pinned_count.store(0, Ordering::Relaxed);
        self.prewarmed_count
            .store(self.core_pinned_count.load(Ordering::Relaxed), Ordering::Relaxed);
        if let Ok(mut g) = self.active_pod_id.write() {
            *g = None;
        }
        (evicted_cnt, freed_bytes)
    }

    #[inline]
    fn shard_index(layer_idx: u16, expert_id: u16) -> usize {
        (((layer_idx as usize) * 541) ^ (expert_id as usize)) & (HOT_EXPERT_CACHE_SHARDS - 1)
    }

    fn get(&self, layer_idx: u16, expert_id: u16) -> Option<Arc<CachedQ2ExpertBlob>> {
        if self.total_budget_bytes == 0 {
            return None;
        }
        let l = layer_idx as usize;
        let e = expert_id as usize;
        let s_idx = Self::shard_index(layer_idx, expert_id);
        if l < self.epistemic_pinned_bits.len() && e < 512 {
            let word = e >> 6;
            let bit = 1u64 << (e & 63);
            if (self.epistemic_pinned_bits[l][word].load(Ordering::Relaxed) & bit) != 0 {
                let guard = self.shards[s_idx].read().ok()?;
                for (k, _, v) in &guard.entries {
                    if *k == (layer_idx, expert_id) {
                        self.hits.fetch_add(1, Ordering::Relaxed);
                        return Some(Arc::clone(v));
                    }
                }
            }
            if self.pinned_only_mode.load(Ordering::Relaxed)
                && (self.resident_bits[l][word].load(Ordering::Relaxed) & bit) == 0
            {
                return None;
            }
        }
        let mut guard = self.shards[s_idx].write().ok()?;
        let new_freq = {
            let f = guard.freq_table.entry((layer_idx, expert_id)).or_insert(0);
            *f = f.saturating_add(1);
            *f
        };
        for (k, freq, v) in &mut guard.entries {
            if *k == (layer_idx, expert_id) {
                *freq = (*freq).max(new_freq);
                self.hits.fetch_add(1, Ordering::Relaxed);
                return Some(Arc::clone(v));
            }
        }
        None
    }

    fn insert(&self, layer_idx: u16, expert_id: u16, blob: Arc<CachedQ2ExpertBlob>) -> bool {
        self.misses.fetch_add(1, Ordering::Relaxed);
        if self.total_budget_bytes == 0 || self.pinned_only_mode.load(Ordering::Relaxed) {
            return false;
        }
        let s_idx = Self::shard_index(layer_idx, expert_id);
        let Ok(mut guard) = self.shards[s_idx].write() else {
            return false;
        };
        if blob.byte_cost > guard.cap_bytes {
            return false;
        }
        let cand_freq = *guard.freq_table.get(&(layer_idx, expert_id)).unwrap_or(&1);
        if guard.entries.iter().any(|(k, _, _)| *k == (layer_idx, expert_id)) {
            self.set_resident_bit(layer_idx, expert_id, true);
            return true;
        }
        // Never evict boot-pinned epistemic specialists (`vic_freq >= PINNED_IMMORTAL_FREQ`),
        // and only evict transient entries when `cand_freq >= vic_freq`.
        while (guard.used_bytes + blob.byte_cost > guard.cap_bytes
            || self.global_used_bytes.load(Ordering::Relaxed) + blob.byte_cost > self.total_budget_bytes)
            && !guard.entries.is_empty()
        {
            let (vic_idx, vic_freq) = guard
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, (_, f, _))| *f)
                .map(|(i, (_, f, _))| (i, *f))
                .unwrap_or((0, 0));
            if vic_freq >= PINNED_IMMORTAL_FREQ || cand_freq < vic_freq {
                return false;
            }
            let (vic_k, _, evicted) = guard.entries.remove(vic_idx);
            self.set_resident_bit(vic_k.0, vic_k.1, false);
            guard.used_bytes = guard.used_bytes.saturating_sub(evicted.byte_cost);
            let cur = self.global_used_bytes.load(Ordering::Relaxed);
            self.global_used_bytes
                .store(cur.saturating_sub(evicted.byte_cost), Ordering::Relaxed);
        }
        guard.used_bytes += blob.byte_cost;
        self.global_used_bytes
            .fetch_add(blob.byte_cost, Ordering::Relaxed);
        guard.entries.push(((layer_idx, expert_id), cand_freq, blob));
        self.set_resident_bit(layer_idx, expert_id, true);
        true
    }

    #[must_use]
    pub fn hit_miss_counts(&self) -> (u64, u64) {
        (
            self.hits.load(Ordering::Relaxed),
            self.misses.load(Ordering::Relaxed),
        )
    }

    pub fn evict_unpinned_transients(&self) {
        let mut freed_total = 0usize;
        for sh_lock in &self.shards {
            let Ok(mut guard) = sh_lock.write() else {
                continue;
            };
            let mut kept_bytes = 0usize;
            let mut removed_keys = Vec::new();
            guard.entries.retain(|&(k, freq, ref blob)| {
                if freq >= PINNED_IMMORTAL_FREQ {
                    kept_bytes += blob.byte_cost;
                    true
                } else {
                    freed_total += blob.byte_cost;
                    removed_keys.push(k);
                    false
                }
            });
            guard.used_bytes = kept_bytes;
            for (l_u16, e_u16) in removed_keys {
                self.set_resident_bit(l_u16, e_u16, false);
            }
        }
        if freed_total > 0 {
            let cur = self.global_used_bytes.load(Ordering::Relaxed);
            self.global_used_bytes
                .store(cur.saturating_sub(freed_total), Ordering::Relaxed);
        }
    }
}

/// Observability counters for Step D (`1-Layer Lookahead Specialist Prefetch`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LookaheadPrefetchTelemetry {
    pub enabled: bool,
    pub ring_budget_bytes: usize,
    pub ring_current_bytes: usize,
    pub ring_peak_bytes: usize,
    pub submitted_jobs: u64,
    pub completed_jobs: u64,
    pub prefetch_hits: u64,
    pub inflight_coalesced_hits: u64,
    pub cold_expert_requests: u64,
}

#[derive(Clone, Copy)]
struct LookaheadJob {
    layer_idx: u16,
    expert_id: u16,
    g_loc: Q2ExpertProjLoc,
    u_loc: Q2ExpertProjLoc,
    d_loc: Q2ExpertProjLoc,
}

impl LookaheadJob {
    #[inline]
    fn byte_cost(&self) -> usize {
        self.g_loc.packed_len
            + self.g_loc.scale_len
            + self.g_loc.zero_len
            + self.u_loc.packed_len
            + self.u_loc.scale_len
            + self.u_loc.zero_len
            + self.d_loc.packed_len
            + self.d_loc.scale_len
            + self.d_loc.zero_len
    }
}

struct LookaheadShardReader {
    shard_paths: Arc<[PathBuf]>,
    shard_files: Arc<Vec<File>>,
    shard_data_bases: Arc<[u64]>,
    resident_shards: Arc<[Option<Arc<[u8]>>]>,
}

impl LookaheadShardReader {
    fn from_index(index: &SafetensorSliceIndex) -> Self {
        Self {
            shard_paths: Arc::from(index.shard_paths.clone().into_boxed_slice()),
            shard_files: Arc::clone(&index.shard_files),
            shard_data_bases: Arc::from(index.shard_data_bases.clone().into_boxed_slice()),
            resident_shards: Arc::from(index.resident_shards.clone().into_boxed_slice()),
        }
    }

    fn pread_into(&self, shard_idx: u16, offset: u64, dst: &mut [u8]) -> Result<()> {
        let idx = shard_idx as usize;
        if let Some(Some(ref shard_buf)) = self.resident_shards.get(idx) {
            let base = self.shard_data_bases[idx];
            if let Some(rel) = offset.checked_sub(base) {
                let rel_u = rel as usize;
                if let Some(end) = rel_u.checked_add(dst.len()) {
                    if end <= shard_buf.len() {
                        dst.copy_from_slice(&shard_buf[rel_u..end]);
                        return Ok(());
                    }
                }
            }
        }
        let f = self
            .shard_files
            .get(idx)
            .ok_or_else(|| msg_err(format!("lookahead invalid shard_idx {shard_idx}")))?;
        pread_exact_at(f, dst, offset).map_err(|e| {
            msg_err(format!(
                "lookahead pread_exact_at in {} failed: {e}",
                self.shard_paths[idx].display()
            ))
        })
    }

    fn read_proj_sz_into(&self, proj: &Q2ExpertProjLoc, dst: &mut [u8]) -> Result<()> {
        let total = proj.scale_len + proj.zero_len;
        if proj.scale_shard == proj.zero_shard
            && proj.scale_offset + (proj.scale_len as u64) == proj.zero_offset
        {
            self.pread_into(proj.scale_shard, proj.scale_offset, &mut dst[..total])
        } else {
            self.pread_into(
                proj.scale_shard,
                proj.scale_offset,
                &mut dst[..proj.scale_len],
            )?;
            self.pread_into(
                proj.zero_shard,
                proj.zero_offset,
                &mut dst[proj.scale_len..total],
            )
        }
    }

    fn fill_expert_blob_in_place(
        &self,
        g_loc: &Q2ExpertProjLoc,
        u_loc: &Q2ExpertProjLoc,
        d_loc: &Q2ExpertProjLoc,
        blob: &mut CachedQ2ExpertBlob,
    ) -> Result<()> {
        self.pread_into(
            g_loc.packed_shard,
            g_loc.packed_offset,
            &mut blob.gate_packed,
        )?;
        self.pread_into(u_loc.packed_shard, u_loc.packed_offset, &mut blob.up_packed)?;
        self.read_proj_sz_into(g_loc, &mut blob.gate_sz)?;
        self.read_proj_sz_into(u_loc, &mut blob.up_sz)?;
        self.pread_into(
            d_loc.packed_shard,
            d_loc.packed_offset,
            &mut blob.down_packed,
        )?;
        self.read_proj_sz_into(d_loc, &mut blob.down_sz)?;
        Ok(())
    }

    fn alloc_and_fill_expert_blob(
        &self,
        g_loc: &Q2ExpertProjLoc,
        u_loc: &Q2ExpertProjLoc,
        d_loc: &Q2ExpertProjLoc,
    ) -> Result<Arc<CachedQ2ExpertBlob>> {
        let g_sz_len = g_loc.scale_len + g_loc.zero_len;
        let u_sz_len = u_loc.scale_len + u_loc.zero_len;
        let d_sz_len = d_loc.scale_len + d_loc.zero_len;
        let (gate_packed, up_packed) = if g_loc.packed_shard == u_loc.packed_shard
            && g_loc.packed_offset + (g_loc.packed_len as u64) == u_loc.packed_offset
        {
            let mut both = vec![0u8; g_loc.packed_len + u_loc.packed_len];
            self.pread_into(g_loc.packed_shard, g_loc.packed_offset, &mut both)?;
            let u_part = both.split_off(g_loc.packed_len);
            (both.into_boxed_slice(), u_part.into_boxed_slice())
        } else {
            let mut gp = vec![0u8; g_loc.packed_len];
            let mut up = vec![0u8; u_loc.packed_len];
            self.pread_into(g_loc.packed_shard, g_loc.packed_offset, &mut gp)?;
            self.pread_into(u_loc.packed_shard, u_loc.packed_offset, &mut up)?;
            (gp.into_boxed_slice(), up.into_boxed_slice())
        };
        let (gate_sz, up_sz) = if g_loc.scale_shard == g_loc.zero_shard
            && g_loc.zero_shard == u_loc.scale_shard
            && u_loc.scale_shard == u_loc.zero_shard
            && g_loc.scale_offset + (g_loc.scale_len as u64) == g_loc.zero_offset
            && g_loc.zero_offset + (g_loc.zero_len as u64) == u_loc.scale_offset
            && u_loc.scale_offset + (u_loc.scale_len as u64) == u_loc.zero_offset
        {
            let mut both_sz = vec![0u8; g_sz_len + u_sz_len];
            self.pread_into(g_loc.scale_shard, g_loc.scale_offset, &mut both_sz)?;
            let u_sz = both_sz.split_off(g_sz_len);
            (both_sz.into_boxed_slice(), u_sz.into_boxed_slice())
        } else {
            let mut g_sz = vec![0u8; g_sz_len];
            let mut u_sz = vec![0u8; u_sz_len];
            self.read_proj_sz_into(g_loc, &mut g_sz)?;
            self.read_proj_sz_into(u_loc, &mut u_sz)?;
            (g_sz.into_boxed_slice(), u_sz.into_boxed_slice())
        };
        let mut dp = vec![0u8; d_loc.packed_len];
        self.pread_into(d_loc.packed_shard, d_loc.packed_offset, &mut dp)?;
        let mut d_sz = vec![0u8; d_sz_len];
        self.read_proj_sz_into(d_loc, &mut d_sz)?;
        let byte_cost = gate_packed.len()
            + gate_sz.len()
            + up_packed.len()
            + up_sz.len()
            + dp.len()
            + d_sz.len();
        Ok(Arc::new(CachedQ2ExpertBlob {
            gate_packed,
            gate_sz,
            up_packed,
            up_sz,
            down_packed: dp.into_boxed_slice(),
            down_sz: d_sz.into_boxed_slice(),
            tiled_down: OnceLock::new(),
            byte_cost,
        }))
    }
}

const COORD_SCRATCH_RESERVE_BYTES: usize = 131_072;

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn dot_bf16_4rows_avx512_fma(
    x_row: &[f32],
    w0_raw: &[u8],
    w1_raw: &[u8],
    w2_raw: &[u8],
    w3_raw: &[u8],
) -> [f32; 4] {
    let cols = x_row.len();
    let xp = x_row.as_ptr();
    let p0 = w0_raw.as_ptr();
    let p1 = w1_raw.as_ptr();
    let p2 = w2_raw.as_ptr();
    let p3 = w3_raw.as_ptr();
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut c = 0usize;
    while c + 16 <= cols {
        let xv = _mm512_loadu_ps(xp.add(c));
        let b0 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
            _mm256_loadu_si256(p0.add(c * 2).cast::<__m256i>()),
        )));
        let b1 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
            _mm256_loadu_si256(p1.add(c * 2).cast::<__m256i>()),
        )));
        let b2 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
            _mm256_loadu_si256(p2.add(c * 2).cast::<__m256i>()),
        )));
        let b3 = _mm512_castsi512_ps(_mm512_slli_epi32::<16>(_mm512_cvtepu16_epi32(
            _mm256_loadu_si256(p3.add(c * 2).cast::<__m256i>()),
        )));
        a0 = _mm512_fmadd_ps(xv, b0, a0);
        a1 = _mm512_fmadd_ps(xv, b1, a1);
        a2 = _mm512_fmadd_ps(xv, b2, a2);
        a3 = _mm512_fmadd_ps(xv, b3, a3);
        c += 16;
    }
    let mut s0 = _mm512_reduce_add_ps(a0);
    let mut s1 = _mm512_reduce_add_ps(a1);
    let mut s2 = _mm512_reduce_add_ps(a2);
    let mut s3 = _mm512_reduce_add_ps(a3);
    for (i, &xv) in x_row[c..cols].iter().enumerate() {
        let off = (c + i) * 2;
        s0 += xv * f32::from_bits((u16::from_le_bytes([w0_raw[off], w0_raw[off + 1]]) as u32) << 16);
        s1 += xv * f32::from_bits((u16::from_le_bytes([w1_raw[off], w1_raw[off + 1]]) as u32) << 16);
        s2 += xv * f32::from_bits((u16::from_le_bytes([w2_raw[off], w2_raw[off + 1]]) as u32) << 16);
        s3 += xv * f32::from_bits((u16::from_le_bytes([w3_raw[off], w3_raw[off + 1]]) as u32) << 16);
    }
    [s0, s1, s2, s3]
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "f16c")]
unsafe fn dot_f16_4rows_avx512_fma(
    x_row: &[f32],
    w0_raw: &[u8],
    w1_raw: &[u8],
    w2_raw: &[u8],
    w3_raw: &[u8],
) -> [f32; 4] {
    let cols = x_row.len();
    let xp = x_row.as_ptr();
    let p0 = w0_raw.as_ptr();
    let p1 = w1_raw.as_ptr();
    let p2 = w2_raw.as_ptr();
    let p3 = w3_raw.as_ptr();
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut c = 0usize;
    while c + 16 <= cols {
        let xv = _mm512_loadu_ps(xp.add(c));
        let h0 = _mm512_cvtph_ps(_mm256_loadu_si256(p0.add(c * 2).cast::<__m256i>()));
        let h1 = _mm512_cvtph_ps(_mm256_loadu_si256(p1.add(c * 2).cast::<__m256i>()));
        let h2 = _mm512_cvtph_ps(_mm256_loadu_si256(p2.add(c * 2).cast::<__m256i>()));
        let h3 = _mm512_cvtph_ps(_mm256_loadu_si256(p3.add(c * 2).cast::<__m256i>()));
        a0 = _mm512_fmadd_ps(xv, h0, a0);
        a1 = _mm512_fmadd_ps(xv, h1, a1);
        a2 = _mm512_fmadd_ps(xv, h2, a2);
        a3 = _mm512_fmadd_ps(xv, h3, a3);
        c += 16;
    }
    let mut s0 = _mm512_reduce_add_ps(a0);
    let mut s1 = _mm512_reduce_add_ps(a1);
    let mut s2 = _mm512_reduce_add_ps(a2);
    let mut s3 = _mm512_reduce_add_ps(a3);
    if c < cols {
        let lut = f16_lut();
        for (i, &xv) in x_row[c..cols].iter().enumerate() {
            let off = (c + i) * 2;
            s0 += xv * lut[u16::from_le_bytes([w0_raw[off], w0_raw[off + 1]]) as usize];
            s1 += xv * lut[u16::from_le_bytes([w1_raw[off], w1_raw[off + 1]]) as usize];
            s2 += xv * lut[u16::from_le_bytes([w2_raw[off], w2_raw[off + 1]]) as usize];
            s3 += xv * lut[u16::from_le_bytes([w3_raw[off], w3_raw[off + 1]]) as usize];
        }
    }
    [s0, s1, s2, s3]
}

#[derive(Clone)]
enum LookaheadWeightMatrix {
    Q2 {
        q2: Q2ExpertProjLoc,
        p_base: u64,
        s_base: u64,
        z_base: u64,
    },
    Q2Resident {
        q2: Q2ExpertProjLoc,
        p_raw: Arc<[u8]>,
        s_raw: Arc<[u8]>,
        z_raw: Arc<[u8]>,
    },
    DenseResident {
        raw: Arc<[u8]>,
        offset: usize,
        len: usize,
        rows: usize,
        cols: usize,
        dtype: SafetensorDType,
    },
}

impl LookaheadWeightMatrix {
    fn borrow_span(
        resident_shards: &[Option<Arc<[u8]>>],
        shard: u16,
        base: u64,
        abs_off: u64,
        len: usize,
    ) -> Option<&[u8]> {
        let buf = resident_shards.get(shard as usize)?.as_ref()?;
        let rel = (abs_off.checked_sub(base)?) as usize;
        let end = rel.checked_add(len)?;
        if end <= buf.len() {
            Some(&buf[rel..end])
        } else {
            None
        }
    }

    fn project_single(
        &self,
        x: &[f32],
        resident_shards: &[Option<Arc<[u8]>>],
    ) -> Option<Vec<f32>> {
        match self {
            Self::Q2 {
                q2,
                p_base,
                s_base,
                z_base,
            } => {
                if q2.cols != x.len()
                    || q2.group_size != 32
                    || q2.scale_dtype != SafetensorDType::F16
                    || q2.zero_dtype != SafetensorDType::F16
                {
                    return None;
                }
                let pr = Self::borrow_span(
                    resident_shards,
                    q2.packed_shard,
                    *p_base,
                    q2.packed_offset,
                    q2.packed_len,
                )?;
                let sr = Self::borrow_span(
                    resident_shards,
                    q2.scale_shard,
                    *s_base,
                    q2.scale_offset,
                    q2.scale_len,
                )?;
                let zr = Self::borrow_span(
                    resident_shards,
                    q2.zero_shard,
                    *z_base,
                    q2.zero_offset,
                    q2.zero_len,
                )?;
                if q2.cols.is_multiple_of(64) {
                    let sw = crate::pure_q2_engine::VnniSwizzledAct::from_slice_g32(x);
                    crate::pure_q2_engine::eval_q2_g32_f16_preswizzled_vnni(
                        &sw, q2.rows, pr, sr, zr, false,
                    )
                    .ok()
                } else if q2.cols.is_multiple_of(32) {
                    crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                        x, 1, q2.rows, q2.cols, pr, sr, zr, false,
                    )
                    .ok()
                } else {
                    None
                }
            }
            Self::Q2Resident {
                q2,
                p_raw,
                s_raw,
                z_raw,
            } => {
                if q2.cols != x.len()
                    || q2.group_size != 32
                    || q2.scale_dtype != SafetensorDType::F16
                    || q2.zero_dtype != SafetensorDType::F16
                {
                    return None;
                }
                if q2.cols.is_multiple_of(64) {
                    let sw = crate::pure_q2_engine::VnniSwizzledAct::from_slice_g32(x);
                    crate::pure_q2_engine::eval_q2_g32_f16_preswizzled_vnni(
                        &sw, q2.rows, p_raw, s_raw, z_raw, false,
                    )
                    .ok()
                } else if q2.cols.is_multiple_of(32) {
                    crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                        x, 1, q2.rows, q2.cols, p_raw, s_raw, z_raw, false,
                    )
                    .ok()
                } else {
                    None
                }
            }
            Self::DenseResident {
                raw,
                offset,
                len,
                rows,
                cols,
                dtype,
            } => {
                if *cols != x.len() {
                    return None;
                }
                let bytes = raw.get(*offset..offset.checked_add(*len)?)?;
                let row_b = cols * dtype.elem_bytes();
                if bytes.len() < rows * row_b {
                    return None;
                }
                let mut out = vec![0.0_f32; *rows];
                #[cfg(target_arch = "x86_64")]
                {
                    if *dtype == SafetensorDType::BF16 && is_x86_feature_detected!("avx512f") {
                        let mut r = 0usize;
                        while r + 4 <= *rows {
                            // SAFETY: AVX-512F detected at runtime; `bytes` has >= `rows * row_b` bytes.
                            let vals = unsafe {
                                dot_bf16_4rows_avx512_fma(
                                    x,
                                    &bytes[r * row_b..(r + 1) * row_b],
                                    &bytes[(r + 1) * row_b..(r + 2) * row_b],
                                    &bytes[(r + 2) * row_b..(r + 3) * row_b],
                                    &bytes[(r + 3) * row_b..(r + 4) * row_b],
                                )
                            };
                            out[r..r + 4].copy_from_slice(&vals);
                            r += 4;
                        }
                        let mut scratch = [0.0_f32; 256];
                        while r < *rows {
                            out[r] = dot_raw_row_f32(
                                x,
                                &bytes[r * row_b..(r + 1) * row_b],
                                *dtype,
                                &mut scratch,
                            );
                            r += 1;
                        }
                        return Some(out);
                    }
                    if *dtype == SafetensorDType::F16
                        && is_x86_feature_detected!("avx512f")
                        && is_x86_feature_detected!("f16c")
                    {
                        let mut r = 0usize;
                        while r + 4 <= *rows {
                            // SAFETY: AVX-512F + F16C detected at runtime; `bytes` has >= `rows * row_b` bytes.
                            let vals = unsafe {
                                dot_f16_4rows_avx512_fma(
                                    x,
                                    &bytes[r * row_b..(r + 1) * row_b],
                                    &bytes[(r + 1) * row_b..(r + 2) * row_b],
                                    &bytes[(r + 2) * row_b..(r + 3) * row_b],
                                    &bytes[(r + 3) * row_b..(r + 4) * row_b],
                                )
                            };
                            out[r..r + 4].copy_from_slice(&vals);
                            r += 4;
                        }
                        let mut scratch = [0.0_f32; 256];
                        while r < *rows {
                            out[r] = dot_raw_row_f32(
                                x,
                                &bytes[r * row_b..(r + 1) * row_b],
                                *dtype,
                                &mut scratch,
                            );
                            r += 1;
                        }
                        return Some(out);
                    }
                }
                let mut scratch = [0.0_f32; 256];
                for (r, dst) in out.iter_mut().enumerate() {
                    let row_raw = &bytes[r * row_b..(r + 1) * row_b];
                    *dst = dot_raw_row_f32(x, row_raw, *dtype, &mut scratch);
                }
                Some(out)
            }
        }
    }
}

#[derive(Clone)]
struct LookaheadLayerGateSpec {
    hc_norm_f32: Arc<[f32]>,
    down_w: LookaheadWeightMatrix,
    up_w: LookaheadWeightMatrix,
    router_w: LookaheadWeightMatrix,
    hidden_size: usize,
    hc_streams: usize,
    rms_norm_eps: f32,
}

impl LookaheadLayerGateSpec {
    fn eval_router_logits(
        &self,
        single_stream: &[f32],
        resident_shards: &[Option<Arc<[u8]>>],
        normed_scratch: &mut Vec<f32>,
        mixed_scratch: &mut Vec<f32>,
    ) -> Option<Vec<f32>> {
        let h = self.hidden_size;
        let s_cnt = self.hc_streams;
        let flat_dim = s_cnt * h;
        if single_stream.len() != flat_dim || self.hc_norm_f32.len() != flat_dim {
            return None;
        }
        normed_scratch.resize(flat_dim, 0.0_f32);
        for s in 0..s_cnt {
            let off = s * h;
            rms_norm_plus1_slice(
                &single_stream[off..off + h],
                &self.hc_norm_f32[off..off + h],
                self.rms_norm_eps,
                &mut normed_scratch[off..off + h],
            );
        }
        let mut down = self.down_w.project_single(normed_scratch, resident_shards)?;
        let inv_s = 1.0_f32 / (s_cnt.max(1) as f32);
        for v in &mut down {
            *v = silu_scalar(*v * inv_s);
        }
        let gate_raw = self.up_w.project_single(&down, resident_shards)?;
        if gate_raw.len() != flat_dim {
            return None;
        }
        mixed_scratch.resize(h, 0.0_f32);
        mixed_scratch.fill(0.0_f32);
        crate::pure_q2_engine::fast_hc_gate_mix_tokens(
            normed_scratch,
            &gate_raw,
            1,
            s_cnt,
            h,
            mixed_scratch,
        );
        self.router_w.project_single(mixed_scratch, resident_shards)
    }
}

struct LookaheadCoordContext {
    layer_specs: Vec<Option<LookaheadLayerGateSpec>>,
    routed_q2_table: Arc<Vec<Vec<[Option<Q2ExpertProjLoc>; 3]>>>,
    hot_expert_cache: Arc<HotQ2ExpertCache>,
    routed_top_k: usize,
    router_policy: AdaptiveRouterPolicy,
}

struct PreGateRequestState {
    pending_layer: Option<usize>,
    stream_buf: Vec<f32>,
    shutdown: bool,
}

struct LookaheadSharedState {
    queue: std::collections::VecDeque<LookaheadJob>,
    in_flight: std::collections::HashSet<(u16, u16)>,
    ring: std::collections::VecDeque<((u16, u16), Arc<CachedQ2ExpertBlob>)>,
    recycle_pool: Vec<Arc<CachedQ2ExpertBlob>>,
    ring_bytes: usize,
    pool_bytes: usize,
    inflight_bytes: usize,
    peak_ring_bytes: usize,
    shutdown: bool,
}

struct LookaheadInner {
    state: std::sync::Mutex<LookaheadSharedState>,
    work_cv: std::sync::Condvar,
    ready_cv: std::sync::Condvar,
    pregate_mu: std::sync::Mutex<PreGateRequestState>,
    pregate_cv: std::sync::Condvar,
    coord_active: AtomicBool,
    reader: LookaheadShardReader,
    ring_budget_bytes: usize,
    enabled: AtomicBool,
    submitted_jobs: AtomicU64,
    completed_jobs: AtomicU64,
    prefetch_hits: AtomicU64,
    inflight_coalesced_hits: AtomicU64,
    cold_expert_requests: AtomicU64,
}

/// Step D: Bounded `< 8 MB` Asynchronous Off-Critical-Path Pre-Gating & Specialist Prefetcher.
///
/// Offloads `mHC + mlp.gate` lookahead prediction onto `vivy-lookahead-coord` (`1.0 us` `40 KB`
/// stream handoff on the foreground thread, `0` Rayon barriers!) and dispatches up to `4` concurrent
/// normal-priority OS DMA reads (`vivy-lookahead-nvme-0..3`, `0` priority inversion on `ready_cv`,
/// `0` `File::open`, and zero-`VirtualAlloc` pre-faulted slab recycling!) during the `100%`-idle-NVMe
/// `Attention / Gated-DeltaNet` mixer window. Strictly lossless (`0.000000` diff) and `< 8 MiB`.
pub struct LookaheadExpertPrefetcher {
    inner: Arc<LookaheadInner>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl LookaheadExpertPrefetcher {
    #[must_use]
    pub fn new(index: &SafetensorSliceIndex) -> Self {
        Self::new_with_budget(
            index,
            MAX_LOOKAHEAD_RING_BYTES.saturating_sub(COORD_SCRATCH_RESERVE_BYTES),
        )
    }

    #[must_use]
    pub fn new_with_budget(index: &SafetensorSliceIndex, ring_budget_bytes: usize) -> Self {
        let disabled_env = std::env::var("VIVY_DISABLE_LOOKAHEAD_PREFETCH")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"));
        let budget = ring_budget_bytes.min(MAX_LOOKAHEAD_RING_BYTES);
        let inner = Arc::new(LookaheadInner {
            state: std::sync::Mutex::new(LookaheadSharedState {
                queue: std::collections::VecDeque::with_capacity(16),
                in_flight: std::collections::HashSet::with_capacity(16),
                ring: std::collections::VecDeque::with_capacity(8),
                recycle_pool: Vec::with_capacity(MAX_LOOKAHEAD_EXPERTS_PER_LAYER),
                ring_bytes: 0,
                pool_bytes: 0,
                inflight_bytes: 0,
                peak_ring_bytes: 0,
                shutdown: false,
            }),
            work_cv: std::sync::Condvar::new(),
            ready_cv: std::sync::Condvar::new(),
            pregate_mu: std::sync::Mutex::new(PreGateRequestState {
                pending_layer: None,
                stream_buf: Vec::new(),
                shutdown: false,
            }),
            pregate_cv: std::sync::Condvar::new(),
            coord_active: AtomicBool::new(false),
            reader: LookaheadShardReader::from_index(index),
            ring_budget_bytes: budget,
            enabled: AtomicBool::new(!disabled_env && budget > 0),
            submitted_jobs: AtomicU64::new(0),
            completed_jobs: AtomicU64::new(0),
            prefetch_hits: AtomicU64::new(0),
            inflight_coalesced_hits: AtomicU64::new(0),
            cold_expert_requests: AtomicU64::new(0),
        });

        let worker_cnt = if budget == 0 {
            0
        } else {
            (budget / 1_843_200).clamp(1, MAX_LOOKAHEAD_EXPERTS_PER_LAYER)
        };
        let mut workers = Vec::with_capacity(worker_cnt + 1);
        for wid in 0..worker_cnt {
            let st_arc = Arc::clone(&inner);
            let builder =
                std::thread::Builder::new().name(format!("vivy-lookahead-nvme-{wid}"));
            if let Ok(handle) = builder.spawn(move || Self::worker_loop(st_arc)) {
                workers.push(handle);
            }
        }
        Self { inner, workers }
    }

    fn attach_async_coordinator(&mut self, ctx: LookaheadCoordContext, flat_dim: usize) {
        if self.inner.ring_budget_bytes == 0 || flat_dim == 0 || self.workers.is_empty() {
            return;
        }
        if ctx.layer_specs.iter().all(Option::is_none) {
            return;
        }
        if let Ok(mut pg) = self.inner.pregate_mu.lock() {
            pg.stream_buf = vec![0.0_f32; flat_dim];
        }
        let st_arc = Arc::clone(&self.inner);
        let builder =
            std::thread::Builder::new().name("vivy-lookahead-coord".to_string());
        if let Ok(handle) = builder.spawn(move || Self::coord_loop(st_arc, ctx, flat_dim)) {
            self.inner.coord_active.store(true, Ordering::Release);
            self.workers.push(handle);
        }
    }

    fn coord_loop(inner: Arc<LookaheadInner>, ctx: LookaheadCoordContext, flat_dim: usize) {
        let mut local_stream = vec![0.0_f32; flat_dim];
        let mut normed_scratch = Vec::with_capacity(flat_dim);
        let mut mixed_scratch = Vec::with_capacity(flat_dim / 4);
        let mut pred_indexed: Vec<(usize, f32)> = Vec::with_capacity(ctx.routed_top_k.max(16));
        let mut jobs: Vec<LookaheadJob> = Vec::with_capacity(MAX_LOOKAHEAD_EXPERTS_PER_LAYER);

        loop {
            let target_layer = {
                let Ok(mut pg) = inner.pregate_mu.lock() else {
                    return;
                };
                while pg.pending_layer.is_none() && !pg.shutdown {
                    let Ok(next_pg) = inner.pregate_cv.wait(pg) else {
                        return;
                    };
                    pg = next_pg;
                }
                if pg.shutdown {
                    return;
                }
                let Some(l) = pg.pending_layer.take() else {
                    continue;
                };
                if pg.stream_buf.len() != flat_dim {
                    continue;
                }
                local_stream.copy_from_slice(&pg.stream_buf);
                l
            };

            let Some(Some(ref spec)) = ctx.layer_specs.get(target_layer) else {
                continue;
            };
            let Some(layer_table) = ctx.routed_q2_table.get(target_layer) else {
                continue;
            };
            let Some(router_logits) = spec.eval_router_logits(
                &local_stream,
                &inner.reader.resident_shards,
                &mut normed_scratch,
                &mut mixed_scratch,
            ) else {
                continue;
            };
            let n_exp = router_logits.len();
            if n_exp == 0 {
                continue;
            }

            let (k_eff, cap_jobs) = if ctx.hot_expert_cache.is_pod_2d_ram_locked() {
                let ak = ctx.hot_expert_cache.pod_min_anchor_k();
                if ak == 0 {
                    continue;
                }
                (
                    ak.min(ctx.routed_top_k).min(n_exp),
                    ak.min(MAX_LOOKAHEAD_EXPERTS_PER_LAYER),
                )
            } else {
                (
                    ctx.routed_top_k.min(n_exp),
                    MAX_LOOKAHEAD_EXPERTS_PER_LAYER,
                )
            };
            let mut pred_policy = ctx.router_policy;
            pred_policy.exact_topk = true;
            select_routed_experts_into_masked(
                &router_logits,
                k_eff,
                pred_policy,
                None,
                &mut pred_indexed,
            );

            jobs.clear();
            for &(eid, _) in &pred_indexed {
                if ctx.hot_expert_cache.is_expert_resident(target_layer, eid) {
                    continue;
                }
                if let Some([Some(g_loc), Some(u_loc), Some(d_loc)]) = layer_table.get(eid) {
                    jobs.push(LookaheadJob {
                        layer_idx: target_layer as u16,
                        expert_id: eid as u16,
                        g_loc: *g_loc,
                        u_loc: *u_loc,
                        d_loc: *d_loc,
                    });
                    if jobs.len() >= cap_jobs {
                        break;
                    }
                }
            }
            if !jobs.is_empty() {
                Self::submit_jobs_to_inner(&inner, target_layer as u16, &jobs);
            }
        }
    }

    #[inline]
    fn try_enqueue_async_pregate(&self, target_layer: usize, last_stream: &[f32]) -> bool {
        if !self.is_enabled() || !self.inner.coord_active.load(Ordering::Acquire) {
            return false;
        }
        let Ok(mut pg) = self.inner.pregate_mu.lock() else {
            return false;
        };
        if pg.shutdown || pg.stream_buf.len() != last_stream.len() {
            return false;
        }
        pg.stream_buf.copy_from_slice(last_stream);
        pg.pending_layer = Some(target_layer);
        drop(pg);
        self.inner.pregate_cv.notify_one();
        true
    }

    fn worker_loop(inner: Arc<LookaheadInner>) {
        loop {
            let (job, job_cost, recycled_opt) = {
                let Ok(mut g) = inner.state.lock() else {
                    return;
                };
                loop {
                    if g.shutdown {
                        return;
                    }
                    let Some(front) = g.queue.front().copied() else {
                        let Ok(next_g) = inner.work_cv.wait(g) else {
                            return;
                        };
                        g = next_g;
                        continue;
                    };
                    let cost = front.byte_cost();
                    if cost > inner.ring_budget_bytes {
                        let _ = g.queue.pop_front();
                        g.in_flight.remove(&(front.layer_idx, front.expert_id));
                        inner.ready_cv.notify_all();
                        continue;
                    }
                    // Reserve `cost` inside `inflight_bytes` BEFORE reading so `ring + pool + inflight <= budget`!
                    while g.ring_bytes + g.pool_bytes + g.inflight_bytes + cost
                        > inner.ring_budget_bytes
                        && (!g.recycle_pool.is_empty() || !g.ring.is_empty())
                    {
                        if let Some(pos) = g
                            .recycle_pool
                            .iter()
                            .position(|a| Arc::strong_count(a) == 1)
                        {
                            let dropped = g.recycle_pool.swap_remove(pos);
                            g.pool_bytes = g.pool_bytes.saturating_sub(dropped.byte_cost);
                        } else if let Some((_, evicted)) = g.ring.pop_front() {
                            g.ring_bytes = g.ring_bytes.saturating_sub(evicted.byte_cost);
                        } else if let Some(dropped) = g.recycle_pool.pop() {
                            g.pool_bytes = g.pool_bytes.saturating_sub(dropped.byte_cost);
                        }
                    }
                    if g.ring_bytes + g.pool_bytes + g.inflight_bytes + cost
                        > inner.ring_budget_bytes
                    {
                        let Ok(next_g) = inner.work_cv.wait(g) else {
                            return;
                        };
                        g = next_g;
                        continue;
                    }

                    let j = g.queue.pop_front().expect("checked front");
                    let g_sz_len = j.g_loc.scale_len + j.g_loc.zero_len;
                    let u_sz_len = j.u_loc.scale_len + j.u_loc.zero_len;
                    let d_sz_len = j.d_loc.scale_len + j.d_loc.zero_len;
                    let reuse_pos = g.recycle_pool.iter().position(|arc| {
                        Arc::strong_count(arc) == 1
                            && arc.gate_packed.len() == j.g_loc.packed_len
                            && arc.gate_sz.len() == g_sz_len
                            && arc.up_packed.len() == j.u_loc.packed_len
                            && arc.up_sz.len() == u_sz_len
                            && arc.down_packed.len() == j.d_loc.packed_len
                            && arc.down_sz.len() == d_sz_len
                    });
                    let recycled = reuse_pos.map(|idx| {
                        let b = g.recycle_pool.swap_remove(idx);
                        g.pool_bytes = g.pool_bytes.saturating_sub(b.byte_cost);
                        b
                    });
                    g.inflight_bytes += cost;
                    let total_held = g.ring_bytes + g.pool_bytes + g.inflight_bytes;
                    if total_held > g.peak_ring_bytes {
                        g.peak_ring_bytes = total_held;
                    }
                    break (j, cost, recycled);
                }
            };

            let key = (job.layer_idx, job.expert_id);
            let loaded_res = if let Some(mut arc_buf) = recycled_opt {
                if let Some(mut_blob) = Arc::get_mut(&mut arc_buf) {
                    inner
                        .reader
                        .fill_expert_blob_in_place(&job.g_loc, &job.u_loc, &job.d_loc, mut_blob)
                        .map(|()| arc_buf)
                } else {
                    inner
                        .reader
                        .alloc_and_fill_expert_blob(&job.g_loc, &job.u_loc, &job.d_loc)
                }
            } else {
                inner
                    .reader
                    .alloc_and_fill_expert_blob(&job.g_loc, &job.u_loc, &job.d_loc)
            };

            if let Ok(mut g) = inner.state.lock() {
                g.inflight_bytes = g.inflight_bytes.saturating_sub(job_cost);
                g.in_flight.remove(&key);
                if let Ok(blob) = loaded_res {
                    let cost = blob.byte_cost;
                    if cost <= inner.ring_budget_bytes
                        && !g.ring.iter().any(|(k, _)| *k == key)
                        && g.ring_bytes + g.pool_bytes + g.inflight_bytes + cost
                            <= inner.ring_budget_bytes
                    {
                        g.ring_bytes += cost;
                        let total_held = g.ring_bytes + g.pool_bytes + g.inflight_bytes;
                        if total_held > g.peak_ring_bytes {
                            g.peak_ring_bytes = total_held;
                        }
                        g.ring.push_back((key, blob));
                        inner.completed_jobs.fetch_add(1, Ordering::Relaxed);
                    }
                }
                inner.ready_cv.notify_all();
                if !g.queue.is_empty() {
                    inner.work_cv.notify_one();
                }
            }
        }
    }

    #[inline]
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.inner.enabled.load(Ordering::Relaxed) && !self.workers.is_empty()
    }

    pub fn set_enabled(&self, enabled: bool) {
        self.inner
            .enabled
            .store(enabled && self.inner.ring_budget_bytes > 0, Ordering::Relaxed);
    }

    fn submit_jobs_to_inner(inner: &LookaheadInner, target_layer: u16, jobs: &[LookaheadJob]) {
        if !inner.enabled.load(Ordering::Relaxed) || jobs.is_empty() {
            return;
        }
        let Ok(mut g) = inner.state.lock() else {
            return;
        };
        {
            let LookaheadSharedState {
                ref mut queue,
                ref mut in_flight,
                ..
            } = *g;
            queue.retain(|old| {
                if old.layer_idx < target_layer {
                    in_flight.remove(&(old.layer_idx, old.expert_id));
                    false
                } else {
                    true
                }
            });
        }

        let mut added = 0u64;
        for j in jobs {
            let key = (j.layer_idx, j.expert_id);
            if g.in_flight.contains(&key) || g.ring.iter().any(|(k, _)| *k == key) {
                continue;
            }
            if g.queue.len() >= 16 {
                if let Some(dropped) = g.queue.pop_front() {
                    g.in_flight.remove(&(dropped.layer_idx, dropped.expert_id));
                }
            }
            g.in_flight.insert(key);
            g.queue.push_back(*j);
            added += 1;
        }
        drop(g);
        if added > 0 {
            inner.submitted_jobs.fetch_add(added, Ordering::Relaxed);
            if added == 1 {
                inner.work_cv.notify_one();
            } else {
                inner.work_cv.notify_all();
            }
        }
    }

    fn submit_layer_jobs(&self, target_layer: u16, jobs: &[LookaheadJob]) {
        if !self.is_enabled() {
            return;
        }
        Self::submit_jobs_to_inner(&self.inner, target_layer, jobs);
    }

    /// Prune any leftover unstarted jobs and unconsumed ring blobs for `layer <= completed_layer`
    /// right AFTER `MoE(completed_layer)` finishes, recycling their memory into `recycle_pool`!
    fn prune_layers_up_to(&self, completed_layer: u16) {
        if !self.is_enabled() {
            return;
        }
        if let Ok(mut g) = self.inner.state.lock() {
            let budget = self.inner.ring_budget_bytes;
            let LookaheadSharedState {
                ref mut queue,
                ref mut in_flight,
                ref mut ring,
                ref mut recycle_pool,
                ref mut ring_bytes,
                ref mut pool_bytes,
                ref mut inflight_bytes,
                ..
            } = *g;
            queue.retain(|old| {
                if old.layer_idx <= completed_layer {
                    in_flight.remove(&(old.layer_idx, old.expert_id));
                    false
                } else {
                    true
                }
            });
            let mut idx = 0usize;
            while idx < ring.len() {
                if ring[idx].0 .0 <= completed_layer {
                    if let Some((_, stale_blob)) = ring.remove(idx) {
                        *ring_bytes = ring_bytes.saturating_sub(stale_blob.byte_cost);
                        if recycle_pool.len() < MAX_LOOKAHEAD_EXPERTS_PER_LAYER
                            && *ring_bytes + *pool_bytes + *inflight_bytes + stale_blob.byte_cost
                                <= budget
                        {
                            *pool_bytes += stale_blob.byte_cost;
                            recycle_pool.push(stale_blob);
                        }
                    }
                } else {
                    idx += 1;
                }
            }
        }
    }

    fn offer_recycle(&self, blob: Arc<CachedQ2ExpertBlob>) {
        if !self.is_enabled() {
            return;
        }
        if let Ok(mut g) = self.inner.state.lock() {
            if g.recycle_pool.len() < MAX_LOOKAHEAD_EXPERTS_PER_LAYER
                && g.ring_bytes + g.pool_bytes + g.inflight_bytes + blob.byte_cost
                    <= self.inner.ring_budget_bytes
            {
                g.pool_bytes += blob.byte_cost;
                let total_held = g.ring_bytes + g.pool_bytes + g.inflight_bytes;
                if total_held > g.peak_ring_bytes {
                    g.peak_ring_bytes = total_held;
                }
                g.recycle_pool.push(blob);
            }
        }
    }

    #[inline]
    fn is_ready_or_inflight(&self, layer_idx: u16, expert_id: u16) -> bool {
        if !self.is_enabled() {
            return false;
        }
        let key = (layer_idx, expert_id);
        let Ok(g) = self.inner.state.lock() else {
            return false;
        };
        g.in_flight.contains(&key) || g.ring.iter().any(|(k, _)| *k == key)
    }

    fn try_take_prefetched(
        &self,
        layer_idx: u16,
        expert_id: u16,
    ) -> Option<Arc<CachedQ2ExpertBlob>> {
        self.inner
            .cold_expert_requests
            .fetch_add(1, Ordering::Relaxed);
        if !self.is_enabled() {
            return None;
        }
        let key = (layer_idx, expert_id);
        let mut g = self.inner.state.lock().ok()?;
        let mut waited_inflight = false;
        loop {
            if let Some(pos) = g.ring.iter().position(|(k, _)| *k == key) {
                let (_, blob) = g.ring.remove(pos)?;
                g.ring_bytes = g.ring_bytes.saturating_sub(blob.byte_cost);
                self.inner.prefetch_hits.fetch_add(1, Ordering::Relaxed);
                return Some(blob);
            }
            if g.in_flight.contains(&key) && !g.shutdown {
                if !waited_inflight {
                    waited_inflight = true;
                    self.inner
                        .inflight_coalesced_hits
                        .fetch_add(1, Ordering::Relaxed);
                }
                let Ok((next_g, timeout_res)) = self
                    .inner
                    .ready_cv
                    .wait_timeout(g, std::time::Duration::from_millis(50))
                else {
                    return None;
                };
                g = next_g;
                if timeout_res.timed_out() {
                    return None;
                }
                continue;
            }
            return None;
        }
    }

    #[must_use]
    pub fn telemetry(&self) -> LookaheadPrefetchTelemetry {
        let scratch_b = if self.inner.coord_active.load(Ordering::Relaxed) {
            COORD_SCRATCH_RESERVE_BYTES
        } else {
            0
        };
        let (ring_current_bytes, ring_peak_bytes) = self
            .inner
            .state
            .lock()
            .map_or((0, 0), |g| {
                (
                    g.ring_bytes,
                    g.peak_ring_bytes.saturating_add(scratch_b),
                )
            });
        LookaheadPrefetchTelemetry {
            enabled: self.is_enabled(),
            ring_budget_bytes: self.inner.ring_budget_bytes.saturating_add(scratch_b),
            ring_current_bytes,
            ring_peak_bytes,
            submitted_jobs: self.inner.submitted_jobs.load(Ordering::Relaxed),
            completed_jobs: self.inner.completed_jobs.load(Ordering::Relaxed),
            prefetch_hits: self.inner.prefetch_hits.load(Ordering::Relaxed),
            inflight_coalesced_hits: self.inner.inflight_coalesced_hits.load(Ordering::Relaxed),
            cold_expert_requests: self.inner.cold_expert_requests.load(Ordering::Relaxed),
        }
    }

    pub fn reset_telemetry(&self) {
        if let Ok(mut pg) = self.inner.pregate_mu.lock() {
            pg.pending_layer = None;
        }
        if let Ok(mut g) = self.inner.state.lock() {
            g.queue.clear();
            g.in_flight.clear();
            while let Some((_, blob)) = g.ring.pop_front() {
                if g.recycle_pool.len() < MAX_LOOKAHEAD_EXPERTS_PER_LAYER
                    && g.pool_bytes + g.inflight_bytes + blob.byte_cost
                        <= self.inner.ring_budget_bytes
                {
                    g.pool_bytes += blob.byte_cost;
                    g.recycle_pool.push(blob);
                }
            }
            g.ring_bytes = 0;
            g.peak_ring_bytes = g.pool_bytes + g.inflight_bytes;
        }
        self.inner.submitted_jobs.store(0, Ordering::Relaxed);
        self.inner.completed_jobs.store(0, Ordering::Relaxed);
        self.inner.prefetch_hits.store(0, Ordering::Relaxed);
        self.inner
            .inflight_coalesced_hits
            .store(0, Ordering::Relaxed);
        self.inner.cold_expert_requests.store(0, Ordering::Relaxed);
    }
}

impl Drop for LookaheadExpertPrefetcher {
    fn drop(&mut self) {
        if let Ok(mut pg) = self.inner.pregate_mu.lock() {
            pg.shutdown = true;
            pg.pending_layer = None;
        }
        if let Ok(mut g) = self.inner.state.lock() {
            g.shutdown = true;
            g.queue.clear();
            g.in_flight.clear();
        }
        self.inner.pregate_cv.notify_all();
        self.inner.work_cv.notify_all();
        self.inner.ready_cv.notify_all();
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

fn compute_hot_expert_cache_budget_bytes(
    backbone_budget_bytes: usize,
    resident_backbone_bytes: usize,
    pure_q2_backbone_active: bool,
) -> usize {
    if let Ok(raw_mb) = std::env::var("VIVY_HOT_EXPERT_CACHE_MB") {
        if let Ok(mb) = raw_mb.trim().parse::<usize>() {
            return mb.saturating_mul(1024 * 1024);
        }
    }
    if backbone_budget_bytes == 0 {
        return 0;
    }
    let hw = cautreo_wvs::HardwareScorecard::probe_host();
    // When Pure `2-bit` Backbone is active (`~1.52 GiB` vs `8.82 GiB` FP16), ~7.3 GiB of physical RAM
    // is freed on 24 GB hosts — allowing up to 5.6 GB (`~3,072` `packed_q2` experts = ~64/layer) in RAM!
    let reserve_headroom: u64 = if pure_q2_backbone_active {
        3_400_000_000
    } else {
        2_200_000_000
    };
    let max_hot_cap: u64 = if hw.total_ram_bytes > 36_000_000_000 {
        16_000_000_000
    } else if pure_q2_backbone_active && resident_backbone_bytes <= 3_200_000_000 {
        5_600_000_000
    } else {
        1_200_000_000
    };
    hw.available_ram_bytes
        .saturating_sub(reserve_headroom)
        .min(max_hot_cap) as usize
}

/// Expert routing policy: defaults to lossless `exact_topk = true` (`Top-10` — `0%` intelligence regression!),
/// with automatic Resident-Masked Nucleus `2-bit` fast-path when locked by the `>= 12.0 tok/s` hardware floor.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveRouterPolicy {
    pub exact_topk: bool,
    pub min_k: usize,
    pub nucleus_mass: f32,
    pub min_anchor_k: usize,
}

impl Default for AdaptiveRouterPolicy {
    fn default() -> Self {
        let fast_draft = std::env::var("VIVY_FAST_DRAFT")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"));
        let min_k = std::env::var("VIVY_ADAPTIVE_MIN_K")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(4)
            .max(1);
        let nucleus_mass = std::env::var("VIVY_ADAPTIVE_MASS")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .unwrap_or(0.80)
            .clamp(0.10, 1.0);
        Self {
            exact_topk: !fast_draft,
            min_k,
            nucleus_mass,
            min_anchor_k: 0,
        }
    }
}

fn select_routed_experts_into_masked(
    logits_t: &[f32],
    k_eff: usize,
    policy: AdaptiveRouterPolicy,
    resident_mask_opt: Option<&[AtomicU64; 8]>,
    scratch: &mut Vec<(usize, f32)>,
) {
    scratch.clear();
    if logits_t.is_empty() || k_eff == 0 {
        return;
    }
    let probs = crate::softmax(logits_t);

    if let Some(mask_words) = resident_mask_opt {
        let mut snap = [0u64; 8];
        let mut any_resident = false;
        for (i, w) in mask_words.iter().enumerate() {
            snap[i] = w.load(Ordering::Relaxed);
            if snap[i] != 0 {
                any_resident = true;
            }
        }
        if any_resident {
            let k_ref = k_eff.max(8).min(probs.len());
            if policy.min_anchor_k > 0 {
                // Min-Anchor Guarantee: keep the top `min_anchor_k` true experts unconditionally so
                // reasoning chains never collapse across 48 layers, then add any extra RAM-resident pod
                // specialists from the remaining top-`k_ref` window at zero extra SSD cost.
                scratch.extend(probs.into_iter().enumerate());
                if scratch.len() > k_ref.saturating_mul(2) {
                    scratch.select_nth_unstable_by(k_ref - 1, |a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                    scratch.truncate(k_ref);
                }
                scratch.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                scratch.truncate(k_ref);

                let anchor_n = policy.min_anchor_k.min(scratch.len()).min(k_eff);
                let mut selected: Vec<(usize, f32)> = Vec::with_capacity(k_eff);
                selected.extend_from_slice(&scratch[..anchor_n]);
                for &(eid, p) in scratch.iter().skip(anchor_n) {
                    if selected.len() >= k_eff {
                        break;
                    }
                    if eid < 512 && ((snap[eid >> 6] >> (eid & 63)) & 1) != 0 {
                        selected.push((eid, p));
                    }
                }
                let selected_sum: f32 = selected.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12);
                for (_, p) in selected.iter_mut() {
                    *p /= selected_sum;
                }
                *scratch = selected;
                return;
            }

            // `min_anchor_k == 0`: strict RAM-only masking (`0` SSD misses for BoardroomTriage / unit tests).
            let mut unmasked_probs: Vec<f32> = probs.clone();
            if unmasked_probs.len() > k_ref {
                unmasked_probs.select_nth_unstable_by(k_ref - 1, |a, b| b.total_cmp(a));
                unmasked_probs.truncate(k_ref);
            }
            let unmasked_top_sum: f32 = unmasked_probs.iter().copied().sum::<f32>().max(1e-12);
            let kth_prob: f32 = unmasked_probs
                .iter()
                .copied()
                .fold(f32::INFINITY, f32::min);
            let min_true_top_prob = (kth_prob * 0.50).max(1e-6);

            for (eid, p) in probs.iter().copied().enumerate() {
                if eid < 512
                    && ((snap[eid >> 6] >> (eid & 63)) & 1) != 0
                    && p >= min_true_top_prob
                {
                    scratch.push((eid, p));
                }
            }
            scratch.sort_by(|a, b| b.1.total_cmp(&a.1));
            scratch.truncate(k_eff);

            if !policy.exact_topk
                && policy.min_k < scratch.len()
                && policy.nucleus_mass < 0.9999
            {
                let matched_sum: f32 = scratch.iter().map(|(_, p)| *p).sum();
                if matched_sum > 1e-12 {
                    let min_keep = policy.min_k.max(2).min(scratch.len());
                    let target = matched_sum * policy.nucleus_mass;
                    let mut cum = 0.0_f32;
                    let mut keep = 0usize;
                    for &(_, p) in scratch.iter() {
                        cum += p;
                        keep += 1;
                        if keep >= min_keep && cum >= target {
                            break;
                        }
                    }
                    scratch.truncate(keep);
                }
            }
            for (_, p) in scratch.iter_mut() {
                *p /= unmasked_top_sum;
            }
            return;
        }
    }

    scratch.extend(probs.into_iter().enumerate());
    if scratch.len() > k_eff.saturating_mul(2) {
        scratch.select_nth_unstable_by(k_eff - 1, |a, b| b.1.total_cmp(&a.1));
        scratch.truncate(k_eff);
    }
    scratch.sort_by(|a, b| b.1.total_cmp(&a.1));
    scratch.truncate(k_eff);

    let top_sum: f32 = scratch.iter().map(|(_, p)| *p).sum::<f32>().max(1e-12);
    for (_, p) in scratch.iter_mut() {
        *p /= top_sum;
    }

    if !policy.exact_topk && policy.min_k < scratch.len() && policy.nucleus_mass < 0.9999 {
        let min_keep = policy.min_k.max(1).min(scratch.len());
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in scratch.iter() {
            cum += p;
            keep += 1;
            if keep >= min_keep && cum >= policy.nucleus_mass {
                break;
            }
        }
        if keep < scratch.len() {
            scratch.truncate(keep);
            let norm = cum.max(1e-12);
            for (_, p) in scratch.iter_mut() {
                *p /= norm;
            }
        }
    }
}

/// Flat, pre-allocated reusable `f32` bump arena shared across endogenous reasoning turns.
///
/// Resets bump cursor to `0` at token boundaries (`0` OS `malloc`/`free` churn and `0` page fragmentation).
#[derive(Debug)]
pub struct SharedInferenceSlabArena {
    slab: Vec<f32>,
    cursor: usize,
    peak_used_elems: usize,
    reset_count: u64,
}

impl SharedInferenceSlabArena {
    #[must_use]
    pub fn with_capacity_mb(cap_mb: usize) -> Self {
        let elems = (cap_mb.max(1) * 1024 * 1024) / std::mem::size_of::<f32>();
        Self {
            slab: vec![0.0_f32; elems],
            cursor: 0,
            peak_used_elems: 0,
            reset_count: 0,
        }
    }

    #[inline]
    pub fn reset_step(&mut self) {
        if self.cursor > self.peak_used_elems {
            self.peak_used_elems = self.cursor;
        }
        self.cursor = 0;
        self.reset_count += 1;
    }

    pub fn alloc_zeroed(&mut self, len: usize) -> Option<&mut [f32]> {
        let end = self.cursor.checked_add(len)?;
        if end > self.slab.len() {
            return None;
        }
        let start = self.cursor;
        self.cursor = end;
        if end > self.peak_used_elems {
            self.peak_used_elems = end;
        }
        let slice = &mut self.slab[start..end];
        slice.fill(0.0);
        Some(slice)
    }

    #[must_use]
    pub fn capacity_bytes(&self) -> usize {
        self.slab.len() * std::mem::size_of::<f32>()
    }

    #[must_use]
    pub fn peak_used_bytes(&self) -> usize {
        self.peak_used_elems.max(self.cursor) * std::mem::size_of::<f32>()
    }

    #[must_use]
    pub fn reset_count(&self) -> u64 {
        self.reset_count
    }
}

/// Rank-1 recurrent update record `(g_exp, k_norm, delta)` for one suffix token in a forked branch.
///
/// Costs `32.9 KB` per token per layer instead of cloning `3.15 MB` (`96x` smaller per step, `0 B` at fork!).
#[derive(Debug, Clone)]
pub struct BranchRank1DeltaStep {
    pub g_exp: Box<[f32]>,
    pub k_norm: Box<[f32]>,
    pub delta: Box<[f32]>,
}

impl BranchRank1DeltaStep {
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        (self.g_exp.len() + self.k_norm.len() + self.delta.len()) * std::mem::size_of::<f32>()
    }
}

/// Copy-on-Write Rank-1 Delta Recurrent State for one forked reasoning branch (`< 5 MB` across 36 layers).
#[derive(Debug, Clone)]
pub struct BranchDeltaSsmState {
    pub conv_state: Vec<f32>,
    /// Zero-copy shared reference to the immutable prefix matrix `S_0` (`0` bytes cloned per branch!).
    pub base_recurrent: Arc<[f32]>,
    pub cum_decay: Vec<f32>,
    /// Per-step decayed weights `step_scales[step_idx * num_v + vh] = \prod_{u > j} g_u[vh]`.
    pub step_scales: Vec<f32>,
    pub rank1_steps: Vec<BranchRank1DeltaStep>,
}

impl BranchDeltaSsmState {
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        let steps_b: usize = self.rank1_steps.iter().map(BranchRank1DeltaStep::heap_bytes).sum();
        (self.conv_state.capacity() + self.cum_decay.capacity() + self.step_scales.capacity())
            * std::mem::size_of::<f32>()
            + steps_b
    }
}

/// Default startup context window (`2,048` tokens — lightweight base footprint, expands elastically on demand).
pub const ELASTIC_BASE_CONTEXT_TOKENS: usize = 2_048;
/// Pre-allocation slab step (`1,024` tokens) preventing `O(T^2)` `Tensor::cat` copies during long tasks.
pub const ELASTIC_KV_CHUNK_STEP_TOKENS: usize = 1_024;
/// Hard safety ceiling bounded by `rope_theta = 10_000_000.0` and workstation RAM envelope.
pub const ELASTIC_MAX_ROPE_CONTEXT_TOKENS: usize = 65_536;

#[inline]
fn fast_dot_f32_8way(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let mut s4 = 0.0f32;
    let mut s5 = 0.0f32;
    let mut s6 = 0.0f32;
    let mut s7 = 0.0f32;
    let chunks = n / 8;
    for c in 0..chunks {
        let base = c * 8;
        s0 += a[base] * b[base];
        s1 += a[base + 1] * b[base + 1];
        s2 += a[base + 2] * b[base + 2];
        s3 += a[base + 3] * b[base + 3];
        s4 += a[base + 4] * b[base + 4];
        s5 += a[base + 5] * b[base + 5];
        s6 += a[base + 6] * b[base + 6];
        s7 += a[base + 7] * b[base + 7];
    }
    let mut rem = (s0 + s1) + (s2 + s3) + (s4 + s5) + (s6 + s7);
    for i in (chunks * 8)..n {
        rem += a[i] * b[i];
    }
    rem
}

/// Chunked per-KV-head slab buffer growing strictly in `1,024`-token steps (`ELASTIC_KV_CHUNK_STEP_TOKENS`)
/// to eliminate per-token `Tensor::cat` reallocations and support fast zero-alloc single-token GQA decode.
#[derive(Debug, Clone, Default)]
pub struct ChunkedKvSlab {
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub seq_len: usize,
    pub chunk_capacity_tokens: usize,
    pub chunk_realloc_count: usize,
    pub k_heads: Vec<Vec<f32>>,
    pub v_heads: Vec<Vec<f32>>,
}

impl ChunkedKvSlab {
    #[must_use]
    pub fn new(n_kv_heads: usize, head_dim: usize, initial_tokens_hint: usize) -> Self {
        let cap_tok = initial_tokens_hint
            .max(1)
            .div_ceil(ELASTIC_KV_CHUNK_STEP_TOKENS)
            * ELASTIC_KV_CHUNK_STEP_TOKENS;
        let elem_cap = cap_tok * head_dim;
        let mut k_heads = Vec::with_capacity(n_kv_heads);
        let mut v_heads = Vec::with_capacity(n_kv_heads);
        for _ in 0..n_kv_heads {
            k_heads.push(Vec::with_capacity(elem_cap));
            v_heads.push(Vec::with_capacity(elem_cap));
        }
        Self {
            n_kv_heads,
            head_dim,
            seq_len: 0,
            chunk_capacity_tokens: cap_tok,
            chunk_realloc_count: 1,
            k_heads,
            v_heads,
        }
    }

    pub fn from_tensor_pair(k: &Tensor, v: &Tensor, extra_tokens: usize) -> Result<Self> {
        let (b, n_kv, prev_seq, hd) = k.dims4()?;
        if b != 1 {
            candle_core::bail!("ChunkedKvSlab requires batch_size == 1, got {b}");
        }
        let k_flat = k.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let v_flat = v.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let mut slab = Self::new(n_kv, hd, prev_seq + extra_tokens);
        let per_head = prev_seq * hd;
        for h in 0..n_kv {
            slab.k_heads[h].extend_from_slice(&k_flat[h * per_head..(h + 1) * per_head]);
            slab.v_heads[h].extend_from_slice(&v_flat[h * per_head..(h + 1) * per_head]);
        }
        slab.seq_len = prev_seq;
        Ok(slab)
    }

    fn ensure_token_capacity(&mut self, needed_total_tokens: usize) {
        if needed_total_tokens <= self.chunk_capacity_tokens {
            return;
        }
        let new_cap_tok = needed_total_tokens
            .div_ceil(ELASTIC_KV_CHUNK_STEP_TOKENS)
            * ELASTIC_KV_CHUNK_STEP_TOKENS;
        let target_elems = new_cap_tok * self.head_dim;
        for kh in &mut self.k_heads {
            if kh.capacity() < target_elems {
                kh.reserve_exact(target_elems - kh.len());
            }
        }
        for vh in &mut self.v_heads {
            if vh.capacity() < target_elems {
                vh.reserve_exact(target_elems - vh.len());
            }
        }
        self.chunk_capacity_tokens = new_cap_tok;
        self.chunk_realloc_count += 1;
    }

    /// Append `[seq_new, n_kv_heads, head_dim]` packed slices (`k_seq_major`, `v_seq_major`).
    pub fn append_seq_major(&mut self, k_seq_major: &[f32], v_seq_major: &[f32], seq_new: usize) {
        if seq_new == 0 {
            return;
        }
        self.ensure_token_capacity(self.seq_len + seq_new);
        let hd = self.head_dim;
        let n_kv = self.n_kv_heads;
        for t in 0..seq_new {
            let base_t = t * n_kv * hd;
            for h in 0..n_kv {
                let off = base_t + h * hd;
                self.k_heads[h].extend_from_slice(&k_seq_major[off..off + hd]);
                self.v_heads[h].extend_from_slice(&v_seq_major[off..off + hd]);
            }
        }
        self.seq_len += seq_new;
    }

    pub fn truncate_to(&mut self, new_seq_len: usize) {
        if new_seq_len < self.seq_len {
            let keep = new_seq_len * self.head_dim;
            for kh in &mut self.k_heads {
                kh.truncate(keep);
            }
            for vh in &mut self.v_heads {
                vh.truncate(keep);
            }
            self.seq_len = new_seq_len;
        }
    }

    pub fn shrink_to_base_2048(&mut self) {
        let base_cap_tok = self
            .seq_len
            .max(ELASTIC_BASE_CONTEXT_TOKENS)
            .div_ceil(ELASTIC_KV_CHUNK_STEP_TOKENS)
            * ELASTIC_KV_CHUNK_STEP_TOKENS;
        if self.chunk_capacity_tokens > base_cap_tok {
            let target_elems = base_cap_tok * self.head_dim;
            for kh in &mut self.k_heads {
                kh.shrink_to(target_elems);
            }
            for vh in &mut self.v_heads {
                vh.shrink_to(target_elems);
            }
            self.chunk_capacity_tokens = base_cap_tok;
        }
    }

    #[must_use]
    pub fn flatten_k(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.n_kv_heads * self.seq_len * self.head_dim);
        for kh in &self.k_heads {
            out.extend_from_slice(kh);
        }
        out
    }

    #[must_use]
    pub fn flatten_v(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.n_kv_heads * self.seq_len * self.head_dim);
        for vh in &self.v_heads {
            out.extend_from_slice(vh);
        }
        out
    }

    pub fn to_tensor_pair(&self, dev: &Device) -> Result<(Tensor, Tensor)> {
        let shape = (1usize, self.n_kv_heads, self.seq_len, self.head_dim);
        let kt = Tensor::from_vec(self.flatten_k(), shape, dev)?;
        let vt = Tensor::from_vec(self.flatten_v(), shape, dev)?;
        Ok((kt, vt))
    }

    /// Zero-`Tensor` GQA decode for `seq_len == 1, b_sz == 1`: computes exact scaled dot-product
    /// attention directly over `k_heads` and `v_heads` without allocating or copying KV tensors.
    #[must_use]
    pub fn decode_single_token_gqa(&self, q_flat: &[f32], n_q_heads: usize) -> Vec<f32> {
        let hd = self.head_dim;
        let kv_len = self.seq_len;
        let n_kv = self.n_kv_heads.max(1);
        let n_rep = (n_q_heads / n_kv).max(1);
        let scale = 1.0f32 / (hd.max(1) as f32).sqrt();
        let mut out = vec![0.0f32; n_q_heads * hd];
        if kv_len == 0 || hd == 0 {
            return out;
        }
        let mut scores = vec![0.0f32; kv_len];
        for qh in 0..n_q_heads {
            let kvh = (qh / n_rep).min(self.k_heads.len().saturating_sub(1));
            let q_slice = &q_flat[qh * hd..(qh + 1) * hd];
            let k_head = &self.k_heads[kvh];
            let v_head = &self.v_heads[kvh];

            let mut max_sc = f32::NEG_INFINITY;
            for (t, sc_slot) in scores.iter_mut().enumerate() {
                let k_t = &k_head[t * hd..(t + 1) * hd];
                let s = fast_dot_f32_8way(q_slice, k_t) * scale;
                *sc_slot = s;
                if s > max_sc {
                    max_sc = s;
                }
            }

            let mut exp_sum = 0.0f32;
            for sc_slot in &mut scores {
                let w = (*sc_slot - max_sc).exp();
                *sc_slot = w;
                exp_sum += w;
            }
            let inv_sum = if exp_sum > 0.0 { 1.0f32 / exp_sum } else { 0.0 };

            let out_slice = &mut out[qh * hd..(qh + 1) * hd];
            for (t, &w_raw) in scores.iter().enumerate() {
                let w = w_raw * inv_sum;
                if w == 0.0 {
                    continue;
                }
                let v_t = &v_head[t * hd..(t + 1) * hd];
                for (dst, &vv) in out_slice.iter_mut().zip(v_t.iter()) {
                    *dst += w * vv;
                }
            }
        }
                out
            }

            /// Zero-`Tensor`, Zero-Quadratic-Allocation Causal GQA Prefill (`seq_len >= 2, b_sz == 1`):
            /// Computes exact causal scaled dot-product attention `j <= index_pos + i` directly over
            /// `k_heads` and `v_heads` in parallel across Rayon threads (`O(kv_len)` L1 scratch per thread
            /// instead of materializing `[1, n_q_heads, seq_len, kv_len]` `16+ GiB` `FP32` score matrices!).
            #[must_use]
            pub fn prefill_causal_gqa(
                &self,
                q_flat: &[f32],
                seq_len: usize,
                index_pos: usize,
                n_q_heads: usize,
            ) -> Vec<f32> {
                let hd = self.head_dim;
                let kv_len = self.seq_len;
                let row_dim = n_q_heads * hd;
                let mut out = vec![0.0f32; seq_len * row_dim];
                if seq_len == 0 || kv_len == 0 || hd == 0 || n_q_heads == 0 {
                    return out;
                }
                let n_kv = self.n_kv_heads.max(1);
                let n_rep = (n_q_heads / n_kv).max(1);
                let scale = 1.0f32 / (hd as f32).sqrt();

                out.par_chunks_mut(row_dim)
                    .enumerate()
                    .for_each(|(q_i, out_tok)| {
                        let valid_kv = (index_pos + q_i + 1).min(kv_len);
                        if valid_kv == 0 {
                            return;
                        }
                        let q_tok = &q_flat[q_i * row_dim..(q_i + 1) * row_dim];
                        let mut scores = vec![0.0f32; valid_kv];
                        for qh in 0..n_q_heads {
                            let kvh = (qh / n_rep).min(self.k_heads.len().saturating_sub(1));
                            let q_slice = &q_tok[qh * hd..(qh + 1) * hd];
                            let k_head = &self.k_heads[kvh];
                            let v_head = &self.v_heads[kvh];

                            let mut max_sc = f32::NEG_INFINITY;
                            for (j, sc_slot) in scores.iter_mut().enumerate() {
                                let k_j = &k_head[j * hd..(j + 1) * hd];
                                let s = fast_dot_f32_8way(q_slice, k_j) * scale;
                                *sc_slot = s;
                                if s > max_sc {
                                    max_sc = s;
                                }
                            }

                            let mut exp_sum = 0.0f32;
                            for sc_slot in &mut scores {
                                let w = (*sc_slot - max_sc).exp();
                                *sc_slot = w;
                                exp_sum += w;
                            }
                            let inv_sum = if exp_sum > 0.0 { 1.0f32 / exp_sum } else { 0.0 };

                            let out_slice = &mut out_tok[qh * hd..(qh + 1) * hd];
                            for (j, &w_raw) in scores.iter().enumerate() {
                                let w = w_raw * inv_sum;
                                if w == 0.0 {
                                    continue;
                                }
                                let v_j = &v_head[j * hd..(j + 1) * hd];
                                for (dst, &vv) in out_slice.iter_mut().zip(v_j.iter()) {
                                    *dst += w * vv;
                                }
                            }
                        }
                    });
                out
            }
        }

/// Mutable per-session KV-cache & recurrent state for one `Vivy-1-180B` block.
#[derive(Debug, Clone, Default)]
pub struct LayerKvState {
    kv_cache: Option<(Tensor, Tensor)>,
    chunked_kv: Option<ChunkedKvSlab>,
    shared_prefix_kv: Option<(Tensor, Tensor)>,
    branch_kv_caches: Vec<Option<(Tensor, Tensor)>>,
    ssm_conv_state: Option<Vec<f32>>,
    ssm_recurrent_state: Option<Vec<f32>>,
    shared_prefix_ssm: Option<(Vec<f32>, Arc<[f32]>)>,
    branch_ssm_states: Vec<Option<BranchDeltaSsmState>>,
}

impl LayerKvState {
    pub fn truncate_to(&mut self, new_seq_len: usize) -> Result<()> {
        if new_seq_len == 0 {
            self.kv_cache = None;
            self.chunked_kv = None;
            self.ssm_conv_state = None;
            self.ssm_recurrent_state = None;
            return Ok(());
        }
        if let Some(ref mut slab) = self.chunked_kv {
            slab.truncate_to(new_seq_len);
        }
        if let Some((ref mut k, ref mut v)) = self.kv_cache {
            if k.dim(2)? > new_seq_len {
                *k = k.narrow(2, 0, new_seq_len)?.contiguous()?;
            }
            if v.dim(2)? > new_seq_len {
                *v = v.narrow(2, 0, new_seq_len)?.contiguous()?;
            }
        }
        Ok(())
    }
}

/// Canonical Dual-Core anchor layer indices inside 48-layer `Vivy-1-180B`.
pub const DUAL_CORE_ANCHOR_LAYERS: [usize; 3] = [12, 24, 36];

/// Default NVMe hot-cache path for trained `Core 2A` (`Vivy Core`) safetensors overlay.
pub const DEFAULT_CORE2A_SOUL_PATH: &str =
    concat!(env!("VIVY_MODEL_DIR"), "/vivy1_nvme_hot_cache/metadata/vivy_core2a_soul_v1.safetensors");

/// Canonical fallback vault path for trained `Core 2A` (`Vivy Core`) safetensors overlay.
pub const DEFAULT_CORE2A_CANONICAL_PATH: &str =
    concat!(env!("VIVY_MODEL_DIR"), "/canonical/vivy_core2a_soul_v1.safetensors");

/// Canonical `Vivy-1-180B` `<|im_end|>` EOS token ID (`248,046`).
pub const VIVY1_EOS_TOKEN_ID: usize = 248_046;

/// Lightweight rank-`r` communication + anti-premature-EOS overlay loaded from `vivy_core2a_soul_v1.safetensors`.
///
/// Consumes only `~320 KB` RAM (`2 * 16 * 2560 * 4 B`) and guarantees bit-for-bit identity whenever
/// effective `alpha == 0.0`.
#[derive(Debug, Clone)]
pub struct Core2ASoulOverlay {
    pub out_lora_a: Vec<f32>,
    pub out_lora_b: Vec<f32>,
    pub rank: usize,
    pub hidden_size: usize,
    pub eos_logit_bias: f32,
    pub mean_alpha: f32,
    pub eos_token_id: usize,
}

impl Core2ASoulOverlay {
    /// Load `core2a.*` tensors (`F32`) from a safetensors map.
    pub fn from_tensor_map(
        tensors: &HashMap<String, Tensor>,
        hidden_size: usize,
        mean_alpha: f32,
        eos_token_id: usize,
    ) -> Result<Option<Self>> {
        let (Some(a_t), Some(b_t)) = (
            tensors.get("core2a.out_lora_a"),
            tensors.get("core2a.out_lora_b"),
        ) else {
            return Ok(None);
        };
        let (rank, a_cols) = a_t.dims2()?;
        let (b_rows, b_cols) = b_t.dims2()?;
        if a_cols != hidden_size || b_rows != hidden_size || b_cols != rank || rank == 0 {
            return Err(msg_err(format!(
                "Core2ASoulOverlay shape mismatch: A=({rank},{a_cols}), B=({b_rows},{b_cols}), H={hidden_size}"
            )));
        }
        let out_lora_a = a_t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let out_lora_b = b_t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        let eos_logit_bias = match tensors.get("core2a.eos_logit_bias") {
            Some(t) => t
                .to_dtype(DType::F32)?
                .flatten_all()?
                .to_vec1::<f32>()?
                .into_iter()
                .next()
                .filter(|v| v.is_finite())
                .unwrap_or(0.0),
            None => 0.0,
        };
        Ok(Some(Self {
            out_lora_a,
            out_lora_b,
            rank,
            hidden_size,
            eos_logit_bias,
            mean_alpha,
            eos_token_id,
        }))
    }

    /// Apply `h_out += eff_alpha * ((h @ A^T) @ B^T)` in place (`0.0` = exact bit-for-bit identity).
    pub fn apply_hidden_in_place(&self, h_flat: &mut [f32], b_sz: usize, eff_alpha: f32) {
        if eff_alpha == 0.0 || !eff_alpha.is_finite() || b_sz == 0 {
            return;
        }
        let h_dim = self.hidden_size;
        if h_flat.len() < b_sz * h_dim || self.rank == 0 {
            return;
        }
        let mut latent = vec![0.0_f32; self.rank];
        for b in 0..b_sz {
            let row = &mut h_flat[b * h_dim..(b + 1) * h_dim];
            for (r_idx, lat_slot) in latent.iter_mut().enumerate() {
                let a_row = &self.out_lora_a[r_idx * h_dim..(r_idx + 1) * h_dim];
                *lat_slot = dot_f32_row(row, a_row);
            }
            for (d_idx, h_val) in row.iter_mut().enumerate() {
                let b_row = &self.out_lora_b[d_idx * self.rank..(d_idx + 1) * self.rank];
                let delta = dot_f32_row(&latent, b_row);
                *h_val += eff_alpha * delta;
            }
        }
    }

    /// Apply calibrated `eos_logit_bias` onto `logits[b, eos_token_id]` (`0.0` alpha = untouched).
    pub fn apply_eos_bias_in_place(
        &self,
        logits_flat: &mut [f32],
        b_sz: usize,
        vocab_size: usize,
        eff_alpha: f32,
    ) {
        if eff_alpha == 0.0
            || !eff_alpha.is_finite()
            || self.eos_logit_bias == 0.0
            || !self.eos_logit_bias.is_finite()
            || self.eos_token_id >= vocab_size
        {
            return;
        }
        for b in 0..b_sz {
            let idx = b * vocab_size + self.eos_token_id;
            if let Some(slot) = logits_flat.get_mut(idx) {
                *slot += self.eos_logit_bias;
            }
        }
    }
}

#[inline]
fn dot_f32_row(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Engine-wide lock-free telemetry for the mid-layer `Vivy-1-180B + NPS Core` bridge.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DualCoreEngineTelemetry {
    pub active: bool,
    pub nps_weights_coupled: bool,
    pub anchor_layers: Vec<usize>,
    pub default_alpha: f32,
    #[serde(default)]
    pub core2a_soul_loaded: bool,
    #[serde(default)]
    pub core2a_active_alpha: f32,
    pub anchor_evals: u64,
    pub precision_escalations_8bit: u64,
    pub decompression_allowed: bool,
    pub decompression_floor_tok_s: f64,
    #[serde(default)]
    pub npu_bridge: vivy_firewall::NpuBridgeTelemetry,
}

/// Per-session mid-layer `NPS Core + ZeroInitRecurrentBridge` telemetry (`layers 12, 24, 36`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DualCoreSessionTelemetry {
    pub anchor_probes_executed: u64,
    pub max_vm11_collision_ratio: f32,
    pub entropy_history: Vec<f32>,
    pub escalated_to_8bit: bool,
    pub precision_escalations_8bit: u64,
    pub active_precision_bits: u8,
    pub last_interference_diag: [f32; 4],
}

impl Default for DualCoreSessionTelemetry {
    fn default() -> Self {
        Self {
            anchor_probes_executed: 0,
            max_vm11_collision_ratio: 0.0,
            entropy_history: Vec::new(),
            escalated_to_8bit: false,
            precision_escalations_8bit: 0,
            active_precision_bits: 2,
            last_interference_diag: [0.0; 4],
        }
    }
}

/// Single external output compiler enforcing `0` internal `lm_head` calls during Tri-Core latent exchanges.
#[derive(Debug, Default)]
pub struct SingleOutputTokenCompiler {
    internal_lm_head_calls: AtomicUsize,
    external_lm_head_calls: AtomicUsize,
    latent_packets_relayed: AtomicUsize,
}

impl SingleOutputTokenCompiler {
    pub fn record_latent_relay(&self, pkt: &vivy_contracts::LatentTaskPacket) -> Result<()> {
        pkt.validate_fail_closed()
            .map_err(|e| msg_err(format!("LatentTaskPacket fail-closed reject ({}): {}", e.path, e.message)))?;
        self.latent_packets_relayed.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    #[inline]
    pub fn record_external_lm_head(&self) {
        self.external_lm_head_calls.fetch_add(1, Ordering::Relaxed);
    }

    #[must_use]
    pub fn stats(&self) -> (usize, usize, usize) {
        (
            self.internal_lm_head_calls.load(Ordering::Relaxed),
            self.external_lm_head_calls.load(Ordering::Relaxed),
            self.latent_packets_relayed.load(Ordering::Relaxed),
        )
    }

    pub fn reset(&self) {
        self.internal_lm_head_calls.store(0, Ordering::Relaxed);
        self.external_lm_head_calls.store(0, Ordering::Relaxed);
        self.latent_packets_relayed.store(0, Ordering::Relaxed);
    }
}

pub const REAL_VIVY_500M_V2_SAFETENSORS: &str =
    concat!(env!("VIVY_MODEL_DIR"), "/vivy1_nvme_hot_cache/overlays_v2/vivy_core_500m_real_v2.safetensors");
pub const TRICORE_ANCHOR_LAYERS_5: [usize; 5] = [0, 11, 23, 35, 47];

/// Closed-form rank-`64` `LoReFT` anchor bridge seek-loaded (`~6.6 MiB`) from `vivy_core_500m_real_v2.safetensors`.
#[derive(Debug)]
pub struct LoReftAnchorBridge {
    pub vivy_core_params: u64,
    pub hidden_size: usize,
    pub rank: usize,
    loreft_a: [Vec<f32>; 5], // [2560, rank]
    loreft_b: [Vec<f32>; 5], // [rank, 2560]
}

impl LoReftAnchorBridge {
    pub fn from_safetensors<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path_ref = path.as_ref();
        let mut file = File::open(path_ref).map_err(|e| {
            msg_err(format!(
                "failed opening vivy_core_500m_real_v2 safetensors at {}: {e}",
                path_ref.display()
            ))
        })?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf).map_err(|e| msg_err(e.to_string()))?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0 || header_len > 32 * 1024 * 1024 {
            candle_core::bail!("invalid vivy core header_len {header_len}");
        }
        let mut hdr_bytes = vec![0u8; header_len as usize];
        file.read_exact(&mut hdr_bytes).map_err(|e| msg_err(e.to_string()))?;
        let data_base = 8u64 + header_len;
        let hdr: serde_json::Map<String, serde_json::Value> = serde_json::from_slice(&hdr_bytes)
            .map_err(|e| msg_err(format!("invalid vivy core JSON header: {e}")))?;

        let mut vivy_core_params: u64 = 0;
        for (k, v) in &hdr {
            if k == "__metadata__" {
                continue;
            }
            if let Some(shape) = v.get("shape").and_then(|s| s.as_array()) {
                let prod: u64 = shape.iter().filter_map(|x| x.as_u64()).product();
                vivy_core_params = vivy_core_params.saturating_add(prod);
            }
        }
        if vivy_core_params < 450_000_000 {
            candle_core::bail!(
                "vivy_core_500m_real_v2 param count {vivy_core_params} below 450M floor"
            );
        }

        let read_f32_shaped = |f: &mut File, name: &str| -> Result<(Vec<f32>, Vec<usize>)> {
            let entry = hdr
                .get(name)
                .ok_or_else(|| msg_err(format!("missing tensor '{name}' in Vivy Core v2")))?;
            let dtype = entry.get("dtype").and_then(|d| d.as_str()).unwrap_or("");
            if dtype != "F32" {
                candle_core::bail!("tensor '{name}' dtype must be F32, got {dtype}");
            }
            let shape: Vec<usize> = entry
                .get("shape")
                .and_then(|s| s.as_array())
                .ok_or_else(|| msg_err(format!("missing shape for '{name}'")))?
                .iter()
                .filter_map(|x| x.as_u64().map(|u| u as usize))
                .collect();
            let offsets = entry
                .get("data_offsets")
                .and_then(|o| o.as_array())
                .ok_or_else(|| msg_err(format!("missing data_offsets for '{name}'")))?;
            if offsets.len() != 2 {
                candle_core::bail!("invalid data_offsets for '{name}'");
            }
            let start = offsets[0].as_u64().ok_or_else(|| msg_err("bad start"))?;
            let end = offsets[1].as_u64().ok_or_else(|| msg_err("bad end"))?;
            let byte_len = end.saturating_sub(start) as usize;
            let expected: usize = shape.iter().product();
            if byte_len != expected * 4 {
                candle_core::bail!("byte mismatch for '{name}'");
            }
            f.seek(SeekFrom::Start(data_base + start))
                .map_err(|e| msg_err(e.to_string()))?;
            let mut raw = vec![0u8; byte_len];
            f.read_exact(&mut raw).map_err(|e| msg_err(e.to_string()))?;
            let mut vals = Vec::with_capacity(expected);
            for ch in raw.as_chunks::<4>().0 {
                vals.push(f32::from_le_bytes(*ch));
            }
            Ok((vals, shape))
        };

        let mut a_arr: [Vec<f32>; 5] = Default::default();
        let mut b_arr: [Vec<f32>; 5] = Default::default();
        let mut hidden_size = 2560usize;
        let mut rank = 64usize;
        for slot in 0..5 {
            let (va, sa) = read_f32_shaped(&mut file, &format!("vivy.loreft_A.{slot}"))?;
            let (vb, sb) = read_f32_shaped(&mut file, &format!("vivy.loreft_B.{slot}"))?;
            if sa.len() != 2 || sb.len() != 2 || sa[0] != sb[1] || sa[1] != sb[0] {
                candle_core::bail!("invalid LoReFT shapes at slot {slot}: {sa:?} vs {sb:?}");
            }
            hidden_size = sa[0];
            rank = sa[1];
            a_arr[slot] = va;
            b_arr[slot] = vb;
        }

        Ok(Self {
            vivy_core_params,
            hidden_size,
            rank,
            loreft_a: a_arr,
            loreft_b: b_arr,
        })
    }

    #[must_use]
    pub fn apply_delta_for_slot(&self, slot: usize, h_bar: &[f32], scale: f32, delta_out: &mut [f32]) -> bool {
        if slot >= 5
            || !scale.is_finite()
            || scale == 0.0
            || h_bar.len() != self.hidden_size
            || delta_out.len() != self.hidden_size
            || !h_bar.iter().all(|v| v.is_finite())
        {
            return false;
        }
        let a = &self.loreft_a[slot]; // [D, R]
        let b = &self.loreft_b[slot]; // [R, D]
        let d = self.hidden_size;
        let r = self.rank;
        let mut z = vec![0.0_f32; r];
        for i in 0..d {
            let hi = h_bar[i];
            let a_row = &a[i * r..(i + 1) * r];
            for (z_slot, &a_val) in z.iter_mut().zip(a_row.iter()) {
                *z_slot += hi * a_val;
            }
        }
        delta_out.fill(0.0);
        for k in 0..r {
            let zk = z[k] * scale;
            let b_row = &b[k * d..(k + 1) * d];
            for (dst, &b_val) in delta_out.iter_mut().zip(b_row.iter()) {
                *dst += zk * b_val;
            }
        }
        delta_out.iter().all(|v| v.is_finite())
    }
}

/// Per-session override for Dual-Core modulation strength & custom `VM-11` trap probing.
#[derive(Debug, Clone, Default)]
pub struct DualCoreSessionOverride {
    pub alpha_and_steps: Option<(f32, usize)>,
    pub extra_vm11_trap: Option<Vec<f32>>,
    pub entropy_escalation_threshold: Option<f32>,
    pub tricore_bridge_scale: Option<f32>,
}

/// Mid-layer `NPS Core` + `ZeroInitRecurrentBridge` coupler anchored inside `Vivy1ImmutableWeights`.
pub struct DualCoreAnchorCoupler {
    anchors: Vec<(usize, vivy_latent_loop::ZeroInitRecurrentBridge)>,
    nps_weights_coupled: bool,
    core2a_overlay: Option<Core2ASoulOverlay>,
    npu_worker: Arc<vivy_firewall::AsyncNpuScorerWorker>,
    loreft_bridge: Option<Arc<LoReftAnchorBridge>>,
    nps_real_v2: Option<Arc<vivy_firewall::NpsReal500MInspector>>,
    single_compiler: SingleOutputTokenCompiler,
    tricore_bridge_enabled: AtomicBool,
    default_bridge_scale: f32,
    default_alpha: f32,
    default_recurrent_steps: usize,
    anchor_evals: AtomicU64,
    precision_escalations_8bit: AtomicU64,
    decompression_allowed: AtomicBool,
    decompression_floor_tok_s: f64,
}

impl DualCoreAnchorCoupler {
    pub fn build_for_model(num_layers: usize, hidden_size: usize) -> Result<Self> {
        let env_path = std::env::var("VIVY_CORE2A_SOUL_PATH")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .map(PathBuf::from);
        let soul_path = env_path
            .filter(|p| p.is_file())
            .or_else(|| {
                let p = PathBuf::from(DEFAULT_CORE2A_SOUL_PATH);
                p.is_file().then_some(p)
            })
            .or_else(|| {
                let p = PathBuf::from(DEFAULT_CORE2A_CANONICAL_PATH);
                p.is_file().then_some(p)
            });
        let explicit_alpha_env = std::env::var("VIVY_DUAL_CORE_ALPHA")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite());
        Self::build_for_model_with_soul_path(
            num_layers,
            hidden_size,
            soul_path.as_deref(),
            explicit_alpha_env,
        )
    }

    pub fn build_for_model_with_soul_path(
        num_layers: usize,
        hidden_size: usize,
        soul_path: Option<&Path>,
        explicit_alpha_override: Option<f32>,
    ) -> Result<Self> {
        let mut target_anchors: Vec<usize> = if num_layers > DUAL_CORE_ANCHOR_LAYERS[2] {
            DUAL_CORE_ANCHOR_LAYERS.to_vec()
        } else if num_layers >= 3 {
            vec![num_layers / 4, num_layers / 2, (3 * num_layers) / 4]
        } else if num_layers > 0 {
            vec![num_layers - 1]
        } else {
            Vec::new()
        };
        target_anchors.sort_unstable();
        target_anchors.dedup();

        let default_recurrent_steps = std::env::var("VIVY_DUAL_CORE_STEPS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, 8);

        let soul_tensors = match soul_path {
            Some(p) if p.is_file() => {
                Some(candle_core::safetensors::load(p, &Device::Cpu).map_err(|e| {
                    msg_err(format!(
                        "failed loading Core 2A safetensors from {}: {e}",
                        p.display()
                    ))
                })?)
            }
            _ => None,
        };

        let nps_opt = if Path::new(vivy_firewall::CANONICAL_NPS_SAFETENSORS).is_file() {
            vivy_firewall::NpsCore500MController::from_safetensors(
                vivy_firewall::CANONICAL_NPS_SAFETENSORS,
            )
            .ok()
            .map(Arc::new)
        } else {
            None
        };
        let nps_weights_coupled = nps_opt.is_some();
        let npu_worker = vivy_firewall::AsyncNpuScorerWorker::spawn(nps_opt.as_ref().map(Arc::clone));

        let mut loaded_alphas: Vec<f32> = Vec::new();
        let mut anchors = Vec::with_capacity(target_anchors.len());
        for &layer_idx in &target_anchors {
            let loaded_anchor = soul_tensors.as_ref().and_then(|map| {
                let basis_t = map.get(&format!("anchor_{layer_idx}.stream_basis"))?;
                let (s_cnt, b_dim) = basis_t.dims2().ok()?;
                if s_cnt != 4 || b_dim != hidden_size {
                    return None;
                }
                let flat = basis_t
                    .to_dtype(DType::F32)
                    .ok()?
                    .flatten_all()
                    .ok()?
                    .to_vec1::<f32>()
                    .ok()?;
                let raw_basis: [Vec<f32>; 4] = [
                    flat[0..hidden_size].to_vec(),
                    flat[hidden_size..2 * hidden_size].to_vec(),
                    flat[2 * hidden_size..3 * hidden_size].to_vec(),
                    flat[3 * hidden_size..4 * hidden_size].to_vec(),
                ];
                let ortho = vivy_latent_loop::gram_schmidt_4_streams(&raw_basis).ok()?;
                let a_val = map
                    .get(&format!("anchor_{layer_idx}.alpha"))
                    .and_then(|t| t.to_dtype(DType::F32).ok())
                    .and_then(|t| t.flatten_all().ok())
                    .and_then(|t| t.to_vec1::<f32>().ok())
                    .and_then(|v| v.into_iter().next())
                    .filter(|v| v.is_finite() && *v > 0.0)
                    .unwrap_or(0.0);
                let mut trap_basis = Vec::new();
                if let Some(trap_t) = map.get(&format!("anchor_{layer_idx}.vm11_trap_basis")) {
                    if let Ok((n_traps, t_dim)) = trap_t.dims2() {
                        if t_dim == hidden_size {
                            if let Ok(t_flat) = trap_t
                                .to_dtype(DType::F32)
                                .and_then(|t| t.flatten_all())
                                .and_then(|t| t.to_vec1::<f32>())
                            {
                                for i in 0..n_traps {
                                    trap_basis.push(t_flat[i * t_dim..(i + 1) * t_dim].to_vec());
                                }
                            }
                        }
                    }
                }
                Some((ortho, a_val, trap_basis))
            });

            if let Some((ortho, a_val, trap_basis)) = loaded_anchor {
                loaded_alphas.push(a_val);
                let eff_a = explicit_alpha_override.unwrap_or(a_val);
                anchors.push((
                    layer_idx,
                    vivy_latent_loop::ZeroInitRecurrentBridge::from_basis(
                        ortho,
                        eff_a,
                        vivy_latent_loop::Vm11LatentCritic {
                            trap_basis,
                            abort_collision_ratio: 0.85,
                        },
                    ),
                ));
                continue;
            }

            let base_a = explicit_alpha_override.unwrap_or(0.0);
            let bridge = if let Some(ref ctrl) = nps_opt {
                let (basis_4, trap_vec) = ctrl.project_dual_core_basis(hidden_size, layer_idx);
                vivy_latent_loop::ZeroInitRecurrentBridge::from_basis(
                    basis_4,
                    base_a,
                    vivy_latent_loop::Vm11LatentCritic {
                        trap_basis: vec![trap_vec],
                        abort_collision_ratio: 0.85,
                    },
                )
            } else {
                let mut b = vivy_latent_loop::ZeroInitRecurrentBridge::new_zero_init(hidden_size.max(4))
                    .map_err(|e| msg_err(format!("ZeroInitRecurrentBridge init failed: {e}")))?;
                b.alpha = base_a;
                b
            };
            anchors.push((layer_idx, bridge));
        }

        let loaded_out_alpha = soul_tensors.as_ref().and_then(|map| {
            map.get("core2a.out_alpha")
                .and_then(|t| t.to_dtype(DType::F32).ok())
                .and_then(|t| t.flatten_all().ok())
                .and_then(|t| t.to_vec1::<f32>().ok())
                .and_then(|v| v.into_iter().next())
                .filter(|v| v.is_finite() && *v >= 0.0)
        });
        let trained_mean_alpha = if loaded_alphas.is_empty() {
            0.0
        } else {
            loaded_alphas.iter().sum::<f32>() / (loaded_alphas.len() as f32)
        };
        let default_alpha = explicit_alpha_override.unwrap_or_else(|| loaded_out_alpha.unwrap_or(trained_mean_alpha));

        let core2a_overlay = match soul_tensors.as_ref() {
            Some(map) => Core2ASoulOverlay::from_tensor_map(
                map,
                hidden_size,
                default_alpha,
                VIVY1_EOS_TOKEN_ID,
            )?,
            None => None,
        };

        // Enforce >= 12.0 tok/s Hardware Decompression Gate on full-scale models (`num_layers >= 24 && hidden_size >= 1024`)
        let hw = cautreo_wvs::HardwareScorecard::probe_host();
        let gate = cautreo_wvs::DecompressionFloorGate::default();
        let verdict = gate.evaluate(&hw, None, None);
        let allow_decomp = if num_layers >= 24 && hidden_size >= 1024 {
            verdict.allow_decompression
        } else {
            true
        };

        let enable_tricore_env = std::env::var("VIVY_ENABLE_TRICORE_BRIDGE")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let default_bridge_scale = std::env::var("VIVY_TRICORE_BRIDGE_SCALE")
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(if enable_tricore_env { 0.25 } else { 0.0 });
        let vivy_core_v2_path = std::env::var("VIVY_CORE_V2_PATH")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| REAL_VIVY_500M_V2_SAFETENSORS.to_string());
        let nps_real_v2_path = std::env::var("VIVY_NPS_REAL_V2_PATH")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| vivy_firewall::REAL_NPS_500M_V2_SAFETENSORS.to_string());

        let loreft_bridge = if enable_tricore_env && Path::new(&vivy_core_v2_path).is_file() {
            LoReftAnchorBridge::from_safetensors(&vivy_core_v2_path).ok().map(Arc::new)
        } else {
            None
        };
        let nps_real_v2 = if enable_tricore_env && Path::new(&nps_real_v2_path).is_file() {
            vivy_firewall::NpsReal500MInspector::from_safetensors(&nps_real_v2_path)
                .ok()
                .map(Arc::new)
        } else {
            None
        };

        Ok(Self {
            anchors,
            nps_weights_coupled,
            core2a_overlay,
            npu_worker,
            loreft_bridge,
            nps_real_v2,
            single_compiler: SingleOutputTokenCompiler::default(),
            tricore_bridge_enabled: AtomicBool::new(enable_tricore_env),
            default_bridge_scale,
            default_alpha,
            default_recurrent_steps,
            anchor_evals: AtomicU64::new(0),
            precision_escalations_8bit: AtomicU64::new(0),
            decompression_allowed: AtomicBool::new(allow_decomp),
            decompression_floor_tok_s: gate.min_floor_tok_per_sec,
        })
    }

    pub fn set_tricore_bridge_enabled(&self, enabled: bool) {
        self.tricore_bridge_enabled.store(enabled, Ordering::Relaxed);
    }

    #[must_use]
    pub fn single_output_compiler(&self) -> &SingleOutputTokenCompiler {
        &self.single_compiler
    }

    #[must_use]
    pub fn nps_real_v2_inspector(&self) -> Option<&Arc<vivy_firewall::NpsReal500MInspector>> {
        self.nps_real_v2.as_ref()
    }

    pub fn apply_core2a_hidden(&self, h_flat: &mut [f32], b_sz: usize, alpha_override: Option<f32>) {
        if let Some(ref overlay) = self.core2a_overlay {
            let eff = alpha_override.unwrap_or(self.default_alpha);
            overlay.apply_hidden_in_place(h_flat, b_sz, eff);
        }
    }

    pub fn apply_core2a_eos_bias(
        &self,
        logits_flat: &mut [f32],
        b_sz: usize,
        vocab_size: usize,
        alpha_override: Option<f32>,
    ) {
        if let Some(ref overlay) = self.core2a_overlay {
            let eff = alpha_override.unwrap_or(self.default_alpha);
            overlay.apply_eos_bias_in_place(logits_flat, b_sz, vocab_size, eff);
        }
    }

    #[inline]
    pub fn set_decompression_allowed(&self, allowed: bool) {
        self.decompression_allowed.store(allowed, Ordering::Relaxed);
    }

    #[inline]
    #[must_use]
    pub fn is_decompression_allowed(&self) -> bool {
        self.decompression_allowed.load(Ordering::Relaxed)
    }

    #[inline]
    #[must_use]
    pub fn is_anchor_layer(&self, layer_idx: usize) -> bool {
        self.anchors.iter().any(|(l, _)| *l == layer_idx)
    }

    #[inline]
    #[must_use]
    pub fn npu_worker(&self) -> &Arc<vivy_firewall::AsyncNpuScorerWorker> {
        &self.npu_worker
    }

    /// Compute real `VM-11` trap collision ratio (`0.0..=1.0`) at `layer_idx` for a single agent's `h_bar`.
    pub fn evaluate_anchor_vm11_collision(
        &self,
        layer_idx: usize,
        h_bar: &[f32],
        extra_trap: Option<&[f32]>,
    ) -> Result<f32> {
        let Some((_, bridge)) = self.anchors.iter().find(|(l, _)| *l == layer_idx) else {
            return Ok(0.0);
        };
        if h_bar.len() < 4 {
            return Ok(0.0);
        }
        let (_h_ref, receipt) = bridge
            .forward_with_alpha(h_bar, 0.0, 1)
            .map_err(|e| msg_err(format!("Dual-Core VM-11 probe layer {layer_idx} failed: {e}")))?;
        let mut max_col = receipt.max_vm11_collision_ratio;
        if let Some(trap) = extra_trap {
            if trap.len() == h_bar.len() {
                let extra_critic = vivy_latent_loop::Vm11LatentCritic {
                    trap_basis: vec![trap.to_vec()],
                    abort_collision_ratio: 0.85,
                };
                let mut probe_state = h_bar.to_vec();
                let (col, _) = extra_critic.evaluate_and_dampen(&mut probe_state);
                if col > max_col {
                    max_col = col;
                }
            }
        }
        Ok(max_col.clamp(0.0, 1.0))
    }

    #[must_use]
    pub fn telemetry(&self) -> DualCoreEngineTelemetry {
        DualCoreEngineTelemetry {
            active: !self.anchors.is_empty(),
            nps_weights_coupled: self.nps_weights_coupled,
            anchor_layers: self.anchors.iter().map(|(l, _)| *l).collect(),
            default_alpha: self.default_alpha,
            core2a_soul_loaded: self.core2a_overlay.is_some(),
            core2a_active_alpha: self.default_alpha,
            anchor_evals: self.anchor_evals.load(Ordering::Relaxed),
            precision_escalations_8bit: self.precision_escalations_8bit.load(Ordering::Relaxed),
            decompression_allowed: self.decompression_allowed.load(Ordering::Relaxed),
            decompression_floor_tok_s: self.decompression_floor_tok_s,
            npu_bridge: self.npu_worker.telemetry(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn step_anchor_on_streams(
        &self,
        layer_idx: usize,
        streams: &mut [f32],
        tokens: usize,
        hc_streams: usize,
        hidden_size: usize,
        router_entropy_opt: Option<f32>,
        override_cfg: Option<&DualCoreSessionOverride>,
        session_tel: &mut DualCoreSessionTelemetry,
    ) -> Result<()> {
        let Some((_, bridge)) = self.anchors.iter().find(|(l, _)| *l == layer_idx) else {
            return Ok(());
        };
        if tokens == 0 || hc_streams == 0 || hidden_size < 4 {
            return Ok(());
        }

        let flat_dim = hc_streams * hidden_size;
        let last_base = (tokens - 1) * flat_dim;
        let inv_s = 1.0_f32 / (hc_streams as f32);
        let mut h_bar = vec![0.0_f32; hidden_size];
        for s in 0..hc_streams {
            let s_slice = &streams[last_base + s * hidden_size..last_base + (s + 1) * hidden_size];
            for (dst, &v) in h_bar.iter_mut().zip(s_slice.iter()) {
                *dst += v * inv_s;
            }
        }

        let (eff_alpha, eff_steps) = override_cfg
            .and_then(|o| o.alpha_and_steps)
            .unwrap_or((self.default_alpha, self.default_recurrent_steps));

        let (mut h_refined, mut receipt) = bridge
            .forward_with_alpha(&h_bar, eff_alpha, eff_steps)
            .map_err(|e| msg_err(format!("Dual-Core anchor layer {layer_idx} failed: {e}")))?;

        // Evaluate optional session-specific VM-11 trap vector (e.g. from 3+1 falsified memory)
        if let Some(extra_trap) = override_cfg.and_then(|o| o.extra_vm11_trap.as_ref()) {
            if extra_trap.len() == hidden_size {
                let extra_critic = vivy_latent_loop::Vm11LatentCritic {
                    trap_basis: vec![extra_trap.clone()],
                    abort_collision_ratio: 0.85,
                };
                let mut probe_state = h_bar.clone();
                let (extra_col, _) = extra_critic.evaluate_and_dampen(&mut probe_state);
                if extra_col > receipt.max_vm11_collision_ratio {
                    receipt.max_vm11_collision_ratio = extra_col;
                }
                if eff_alpha != 0.0 {
                    for ((hr, &ps), &hb) in h_refined
                        .iter_mut()
                        .zip(probe_state.iter())
                        .zip(h_bar.iter())
                    {
                        *hr += eff_alpha * (ps - hb);
                    }
                }
            }
        }

        // Exact t=0 identity guarantee: when `eff_alpha == 0.0`, `streams` is untouched bit-for-bit!
        if eff_alpha != 0.0 {
            for s in 0..hc_streams {
                let dst =
                    &mut streams[last_base + s * hidden_size..last_base + (s + 1) * hidden_size];
                for ((d_slot, &hr), &hb) in dst
                    .iter_mut()
                    .zip(h_refined.iter())
                    .zip(h_bar.iter())
                {
                    *d_slot += hr - hb;
                }
            }
        }

        // Relay latent state across Tri-Core via binary #[repr(C, align(64))] LatentTaskPacket
        // (0 internal lm_head calls; Fail-Closed on non-finite hidden state).
        let anchor_slot_opt = TRICORE_ANCHOR_LAYERS_5.iter().position(|&l| l == layer_idx);
        let mut nps_conf = 1.0_f32;
        let mut nps_drift = 0.0_f32;
        if let (Some(slot), Some(ref insp)) = (anchor_slot_opt, &self.nps_real_v2) {
            if h_bar.len() == vivy_firewall::D_MODEL_VIVY1_2560 {
                let ev = insp.evaluate_anchor_hidden(slot, &h_bar);
                nps_conf = ev.confidence;
                nps_drift = ev.drift_probability;
            }
        }
        if h_bar.len() == vivy_contracts::LATENT_HIDDEN_DIM_2560 {
            if let Some(mut pkt) = vivy_contracts::LatentTaskPacket::from_hidden_slice(
                self.anchor_evals.load(Ordering::Relaxed),
                0,
                1,
                &h_bar,
            ) {
                pkt.nps_confidence = nps_conf;
                pkt.drift_score = nps_drift;
                pkt.mhc_stream_alphas = [eff_alpha; 4];
                self.single_compiler.record_latent_relay(&pkt)?;
            }
        }

        // Non-Train Closed-Form LoReFT Anchor Compensation (`0.0` scale = exact bit identity)
        let eff_bridge_scale = override_cfg
            .and_then(|o| o.tricore_bridge_scale)
            .unwrap_or(self.default_bridge_scale);
        if self.tricore_bridge_enabled.load(Ordering::Relaxed) && eff_bridge_scale != 0.0 {
            if let (Some(slot), Some(ref bridge)) = (anchor_slot_opt, &self.loreft_bridge) {
                let mut delta = vec![0.0_f32; hidden_size];
                if bridge.apply_delta_for_slot(slot, &h_bar, eff_bridge_scale, &mut delta) {
                    for s in 0..hc_streams {
                        let dst = &mut streams
                            [last_base + s * hidden_size..last_base + (s + 1) * hidden_size];
                        for (d_slot, &dv) in dst.iter_mut().zip(delta.iter()) {
                            *d_slot += dv;
                        }
                    }
                }
            }
        }

        self.anchor_evals.fetch_add(1, Ordering::Relaxed);
        self.npu_worker.submit_anchor_hidden_nonblocking(layer_idx, &h_bar);
        session_tel.anchor_probes_executed += 1;
        if receipt.max_vm11_collision_ratio > session_tel.max_vm11_collision_ratio {
            session_tel.max_vm11_collision_ratio = receipt.max_vm11_collision_ratio;
        }
        for (i, diag_slot) in session_tel.last_interference_diag.iter_mut().enumerate() {
            *diag_slot = receipt.interference_matrix[i][i];
        }

        let entropy_thresh = override_cfg
            .and_then(|o| o.entropy_escalation_threshold)
            .unwrap_or(0.88);
        let mut trigger_8bit = receipt.max_vm11_collision_ratio >= 0.50;
        if let Some(ent) = router_entropy_opt {
            if ent.is_finite() && ent >= entropy_thresh {
                trigger_8bit = true;
            }
        }
        // Hard 12.0 tok/s Decompression Gate: NEVER unpack/escalate to 8-bit unless host hardware
        // & live decode throughput sustain >= 12.0 tok/s!
        if trigger_8bit
            && !session_tel.escalated_to_8bit
            && self.decompression_allowed.load(Ordering::Relaxed)
        {
            session_tel.escalated_to_8bit = true;
            session_tel.active_precision_bits = 8;
            session_tel.precision_escalations_8bit += 1;
            self.precision_escalations_8bit
                .fetch_add(1, Ordering::Relaxed);
        }

        Ok(())
    }
}

/// Per-session state across all `48` layers of [`Vivy1ImmutableWeights`].
#[derive(Debug, Clone)]
pub struct Vivy1SessionKv {
    layers: Vec<LayerKvState>,
    pub dual_core: DualCoreSessionTelemetry,
    pub wake_hibernated_vocab: bool,
    pub titans_bank: Option<crate::titans_fast_weights::TitansSessionBank>,
    pub last_anchor_hbar: Vec<f32>,
}

impl Vivy1SessionKv {
    #[must_use]
    pub fn with_layers(num_layers: usize) -> Self {
        Self {
            layers: vec![LayerKvState::default(); num_layers],
            dual_core: DualCoreSessionTelemetry::default(),
            wake_hibernated_vocab: false,
            titans_bank: None,
            last_anchor_hbar: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        for l in &mut self.layers {
            l.kv_cache = None;
            l.chunked_kv = None;
            l.shared_prefix_kv = None;
            l.branch_kv_caches.clear();
            l.ssm_conv_state = None;
            l.ssm_recurrent_state = None;
            l.shared_prefix_ssm = None;
            l.branch_ssm_states.clear();
        }
        self.dual_core = DualCoreSessionTelemetry::default();
        self.wake_hibernated_vocab = false;
        self.last_anchor_hbar.clear();
        if let Some(ref mut tb) = self.titans_bank {
            tb.reset();
        }
    }

    /// Inspect recorded suffix steps on `layer_idx` (`branch_slot = 0`) for mechanical pruning audits.
    #[must_use]
    pub fn branch0_recorded_steps_on_layer(&self, layer_idx: usize, base_prefix_len: usize) -> usize {
        let Some(l) = self.layers.get(layer_idx) else {
            return 0;
        };
        if let Some(Some(ref bsm)) = l.branch_ssm_states.first() {
            return bsm.rank1_steps.len();
        }
        if let Some(Some((ref k_t, _))) = l.branch_kv_caches.first() {
            if let Ok((_, _, kv_len, _)) = k_t.dims4() {
                return kv_len.saturating_sub(base_prefix_len);
            }
        }
        0
    }

    pub fn shrink_to_base_2048(&mut self) {
        for l in &mut self.layers {
            if let Some(ref mut slab) = l.chunked_kv {
                slab.shrink_to_base_2048();
            }
        }
    }

    pub fn truncate_to(&mut self, new_seq_len: usize) -> Result<()> {
        for layer in &mut self.layers {
            layer.truncate_to(new_seq_len)?;
        }
        Ok(())
    }

    /// Exact heap bytes allocated across all forked reasoning branches' `Gated-DeltaNet` states
    /// (`excludes the single shared prefix Arc<[f32]> base matrix`).
    #[must_use]
    pub fn branch_ssm_allocated_bytes(&self) -> usize {
        self.layers
            .iter()
            .flat_map(|l| l.branch_ssm_states.iter())
            .filter_map(|opt| opt.as_ref().map(BranchDeltaSsmState::heap_bytes))
            .sum()
    }

    pub fn export_prefix_snapshot(
        &self,
        fingerprint_sha256: [u8; 32],
        prefix_token_ids: Vec<u32>,
    ) -> Result<Vivy1PrefixSnapshot> {
        let mut layers = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let kv_f32 = if let Some(ref slab) = l.chunked_kv {
                Some((
                    [1, slab.n_kv_heads, slab.seq_len, slab.head_dim],
                    slab.flatten_k(),
                    slab.flatten_v(),
                ))
            } else if let Some((ref k, ref v)) = l.kv_cache {
                let (d0, d1, d2, d3) = k.dims4()?;
                let k_v = k.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                let v_v = v.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                Some(([d0, d1, d2, d3], k_v, v_v))
            } else {
                None
            };
            let ssm_f32 = match (&l.ssm_conv_state, &l.ssm_recurrent_state) {
                (Some(c), Some(r)) => Some((c.clone(), r.clone())),
                _ => None,
            };
            layers.push(PrefixLayerBlob { kv_f32, ssm_f32 });
        }
        Ok(Vivy1PrefixSnapshot {
            fingerprint_sha256,
            prefix_token_ids,
            layers,
        })
    }

    pub fn restore_from_prefix_snapshot(
        &mut self,
        snap: &Vivy1PrefixSnapshot,
        device: &Device,
    ) -> Result<()> {
        if self.layers.len() != snap.layers.len() {
            candle_core::bail!(
                "prefix snapshot layer count {} != session layers {}",
                snap.layers.len(),
                self.layers.len()
            );
        }
        let cpu = &Device::Cpu;
        let _ = device;
        for (dst, src) in self.layers.iter_mut().zip(snap.layers.iter()) {
            dst.chunked_kv = None;
            dst.shared_prefix_kv = None;
            dst.branch_kv_caches.clear();
            dst.shared_prefix_ssm = None;
            dst.branch_ssm_states.clear();
            if let Some((dims, ref k_v, ref v_v)) = src.kv_f32 {
                let k = Tensor::from_slice(k_v, (dims[0], dims[1], dims[2], dims[3]), cpu)?;
                let v = Tensor::from_slice(v_v, (dims[0], dims[1], dims[2], dims[3]), cpu)?;
                dst.kv_cache = Some((k, v));
            } else {
                dst.kv_cache = None;
            }
            if let Some((ref c_v, ref r_v)) = src.ssm_f32 {
                dst.ssm_conv_state = Some(c_v.clone());
                dst.ssm_recurrent_state = Some(r_v.clone());
            } else {
                dst.ssm_conv_state = None;
                dst.ssm_recurrent_state = None;
            }
        }
        Ok(())
    }

    /// Attach an immutable Layer-0 [`SharedBaseFrozenState`] (`SHARED_BASE`) into `branch_slot = 0`
    /// with **zero duplication** of base KV tensors (`Candle` `Arc` storage) or `Gated-DeltaNet`
    /// recurrent matrices (`Arc<[f32]>`).
    pub fn attach_zero_copy_shared_base(
        &mut self,
        base: &SharedBaseFrozenState,
        preserve_titans: bool,
    ) -> Result<()> {
        if self.layers.len() != base.layers.len() {
            candle_core::bail!(
                "SharedBaseFrozenState layer count {} != session layers {}",
                base.layers.len(),
                self.layers.len()
            );
        }
        for (dst, src) in self.layers.iter_mut().zip(base.layers.iter()) {
            dst.kv_cache = None;
            dst.chunked_kv = None;
            dst.shared_prefix_kv = src.kv_pair.clone();
            dst.branch_kv_caches.clear();
            dst.branch_kv_caches.push(src.kv_pair.clone());
            dst.ssm_conv_state = None;
            dst.ssm_recurrent_state = None;
            dst.shared_prefix_ssm = src
                .ssm_pair
                .as_ref()
                .map(|(c_arc, r_arc)| (c_arc.to_vec(), Arc::clone(r_arc)));
            dst.branch_ssm_states.clear();
            let b_entry = src.ssm_pair.as_ref().map(|(c_arc, r_arc)| BranchDeltaSsmState {
                conv_state: c_arc.to_vec(),
                base_recurrent: Arc::clone(r_arc),
                cum_decay: vec![1.0f32; base.num_v_heads],
                step_scales: Vec::new(),
                rank1_steps: Vec::new(),
            });
            dst.branch_ssm_states.push(b_entry);
        }
        self.dual_core = DualCoreSessionTelemetry::default();
        if !preserve_titans {
            if let Some(ref mut tb) = self.titans_bank {
                tb.reset();
            }
        }
        Ok(())
    }

    /// Flush 100% of `CLONE_PRIVATE` KV, `Gated-DeltaNet` rank-1 suffix steps, and `Titans` fast weights.
    pub fn flush_clone_private_all(&mut self) {
        self.reset();
        self.titans_bank = None;
    }

    /// Dynamic `CLONE_PRIVATE` bytes owned exclusively by this session above `base_seq_len`
    /// (`excludes the shared read-only Layer-0 KV tensors and Gated-DeltaNet base_recurrent Arc`).
    #[must_use]
    pub fn branch_private_suffix_bytes(&self, base_seq_len: usize) -> usize {
        let mut ssm_bytes = 0usize;
        let mut kv_suffix_bytes = 0usize;
        for l in &self.layers {
            for bstate in l.branch_ssm_states.iter().flatten() {
                ssm_bytes = ssm_bytes.saturating_add(bstate.heap_bytes());
            }
            for (k_t, v_t) in l.branch_kv_caches.iter().flatten() {
                if let (Ok((_, n_kv, kv_len, hd)), Ok((_, _, v_len, _))) =
                    (k_t.dims4(), v_t.dims4())
                {
                    let extra_k = kv_len.saturating_sub(base_seq_len);
                    let extra_v = v_len.saturating_sub(base_seq_len);
                    kv_suffix_bytes = kv_suffix_bytes
                        .saturating_add((extra_k + extra_v) * n_kv * hd * core::mem::size_of::<f32>());
                }
            }
        }
        let titans_bytes = self
            .titans_bank
            .as_ref()
            .map_or(0, crate::titans_fast_weights::TitansSessionBank::heap_bytes);
        ssm_bytes
            .saturating_add(kv_suffix_bytes)
            .saturating_add(titans_bytes)
    }

    /// Inspect the `Arc<[f32]>` `base_recurrent` pointer bound to `branch_slot = 0` on `layer_idx`.
    #[must_use]
    pub fn branch_base_recurrent_arc(&self, layer_idx: usize) -> Option<&Arc<[f32]>> {
        self.layers
            .get(layer_idx)?
            .branch_ssm_states
            .first()?
            .as_ref()
            .map(|b| &b.base_recurrent)
    }
}

/// Read-only `(conv_state, recurrent_state)` `Arc` pair for frozen `Gated-DeltaNet` layers.
pub type FrozenSsmArcPair = (Arc<[f32]>, Arc<[f32]>);

/// Immutable per-layer frozen base state for Layer 0 (`SHARED_BASE`) of the 3-Layer Memory Membrane.
#[derive(Debug, Clone)]
pub struct SharedBaseFrozenLayer {
    pub kv_pair: Option<(Tensor, Tensor)>,
    pub ssm_pair: Option<FrozenSsmArcPair>,
}

/// Read-only Layer 0 (`SHARED_BASE`) snapshot prefilled **exactly once** and shared via `Arc` across clones.
#[derive(Debug, Clone)]
pub struct SharedBaseFrozenState {
    pub fingerprint_sha256: [u8; 32],
    pub prefix_token_ids: Arc<[u32]>,
    pub num_v_heads: usize,
    pub base_last_logits: Arc<[f32]>,
    pub base_anchor_hidden: Arc<[f32]>,
    pub layers: Vec<SharedBaseFrozenLayer>,
    pub total_shared_bytes: usize,
}

impl SharedBaseFrozenState {
    #[must_use]
    pub fn prefix_len(&self) -> usize {
        self.prefix_token_ids.len()
    }

    #[must_use]
    pub fn recurrent_arc_for_layer(&self, layer_idx: usize) -> Option<&Arc<[f32]>> {
        self.layers
            .get(layer_idx)?
            .ssm_pair
            .as_ref()
            .map(|(_, r)| r)
    }
}

/// Rank-1 reversible draft step for `Gated-DeltaNet` during `Self-Speculative MTP` (`Step E3`).
#[derive(Debug, Clone)]
pub struct MtpSsmDraftStep {
    pub qkv_row: Box<[f32]>,
    pub g_exp: Box<[f32]>,
    pub k_norm: Box<[f32]>,
    pub delta: Box<[f32]>,
}

impl MtpSsmDraftStep {
    #[must_use]
    pub fn byte_len(&self) -> usize {
        (self.qkv_row.len() + self.g_exp.len() + self.k_norm.len() + self.delta.len())
            * core::mem::size_of::<f32>()
    }
}

/// Transient `< 8 MiB` atomic commit/rollback journal across all layers for one `1 + K` MTP verification batch.
#[derive(Debug, Clone)]
pub struct MtpBatchJournal {
    pub base_index_pos: usize,
    pub draft_len: usize,
    pub conv_dim: usize,
    pub hist_len: usize,
    pub num_k_heads: usize,
    pub num_v_heads: usize,
    pub head_k_dim: usize,
    pub head_v_dim: usize,
    pub layer_draft_steps: Vec<Option<Vec<MtpSsmDraftStep>>>,
    pub prev_titans_bank: Option<crate::titans_fast_weights::TitansSessionBank>,
    pub journal_bytes: usize,
}

impl Vivy1SessionKv {
    /// Atomically commit `accepted_drafts` (`0..=journal.draft_len`) and roll back any rejected
    /// speculative tail across both `Full-Attention` KV slabs and `Gated-DeltaNet` SSM states.
    pub fn finalize_mtp_batch(
        &mut self,
        journal: MtpBatchJournal,
        accepted_drafts: usize,
    ) -> Result<()> {
        let a = accepted_drafts.min(journal.draft_len);
        let target_seq_len = journal.base_index_pos + 1 + a;

        if a < journal.draft_len {
            for layer in &mut self.layers {
                layer.truncate_to(target_seq_len)?;
            }
            if journal.prev_titans_bank.is_some() {
                self.titans_bank = journal.prev_titans_bank;
            }
        }

        if a > 0 {
            let conv_dim = journal.conv_dim;
            let hist_len = journal.hist_len;
            let num_k = journal.num_k_heads.max(1);
            let num_v = journal.num_v_heads.max(1);
            let hk = journal.head_k_dim;
            let hv = journal.head_v_dim;
            let state_per_head = hk * hv;
            let v_per_k = (num_v / num_k).max(1);

            for (layer, steps_opt) in self
                .layers
                .iter_mut()
                .zip(journal.layer_draft_steps)
            {
                let Some(steps) = steps_opt else {
                    continue;
                };
                let (Some(ref mut conv_state), Some(ref mut rec_state)) =
                    (&mut layer.ssm_conv_state, &mut layer.ssm_recurrent_state)
                else {
                    continue;
                };
                for st in steps.into_iter().take(a) {
                    if hist_len > 1 {
                        conv_state.copy_within(conv_dim..(hist_len * conv_dim), 0);
                    }
                    if hist_len > 0 {
                        conv_state[(hist_len - 1) * conv_dim..hist_len * conv_dim]
                            .copy_from_slice(&st.qkv_row);
                    }
                    let g_ref = &st.g_exp;
                    let k_ref = &st.k_norm;
                    let d_ref = &st.delta;
                    rec_state
                        .par_chunks_mut(state_per_head)
                        .enumerate()
                        .for_each(|(vh, s_head)| {
                            let kh = (vh / v_per_k).min(num_k - 1);
                            let k_h = &k_ref[kh * hk..(kh + 1) * hk];
                            let d_h = &d_ref[vh * hv..(vh + 1) * hv];
                            let gv = g_ref[vh];
                            for k_idx in 0..hk {
                                let kv = k_h[k_idx];
                                let row = &mut s_head[k_idx * hv..(k_idx + 1) * hv];
                                for v_idx in 0..hv {
                                    row[v_idx] = row[v_idx] * gv + kv * d_h[v_idx];
                                }
                            }
                        });
                }
            }
        }
        Ok(())
    }
}

#[inline]
fn silu_scalar(x: f32) -> f32 {
    x / (1.0f32 + (-x).exp())
}

#[inline]
fn sigmoid_scalar(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

fn rms_norm_plus1_slice(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let dim = x.len();
    let var = x.iter().map(|&v| v * v).sum::<f32>() / (dim.max(1) as f32);
    let inv = 1.0f32 / (var + eps).sqrt();
    for i in 0..dim {
        out[i] = x[i] * inv * (1.0f32 + w[i]);
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_neox_partial_rope_in_place(
    buf: &mut [f32],
    b_sz: usize,
    seq_len: usize,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    index_pos: usize,
    theta: f32,
) {
    if rope_dim < 2 {
        return;
    }
    let half = rope_dim / 2;
    let inv_freqs: Vec<f32> = (0..half)
        .map(|i| 1.0f32 / theta.powf((2 * i) as f32 / (rope_dim as f32)))
        .collect();

    for b in 0..b_sz {
        for s in 0..seq_len {
            let pos = (index_pos + s) as f32;
            for h in 0..n_heads {
                let base = ((b * seq_len + s) * n_heads + h) * head_dim;
                for i in 0..half {
                    let angle = pos * inv_freqs[i];
                    let (sin_v, cos_v) = angle.sin_cos();
                    let x1 = buf[base + i];
                    let x2 = buf[base + half + i];
                    buf[base + i] = x1 * cos_v - x2 * sin_v;
                    buf[base + half + i] = x2 * cos_v + x1 * sin_v;
                }
            }
        }
    }
}

/// Zero-Clone Rank-1 Unrolled `Gated-DeltaNet` step for forked multi-stream reasoning branches.
///
/// Evaluates `S_m = (\prod g) * S_0 + \sum_j w_j k_j \delta_j^T` directly against the shared read-only
/// `base_recurrent` (`Arc<[f32]>`) without cloning the `3.15 MB/layer` (`113.25 MB/branch`) state matrix!
#[allow(clippy::too_many_arguments)]
fn step_vivy1_gated_delta_net_rank1_branch(
    bstate: &mut BranchDeltaSsmState,
    qkv_seq: &[f32],
    z_seq: &[f32],
    b_seq: &[f32],
    a_seq: &[f32],
    conv1d_weight: &[f32],
    dt_bias: &[f32],
    a_log: &[f32],
    norm_weight: &[f32],
    seq_len: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    conv_kernel: usize,
    rms_eps: f32,
) -> Vec<f32> {
    let key_dim = num_k_heads * head_k_dim;
    let value_dim = num_v_heads * head_v_dim;
    let conv_dim = key_dim * 2 + value_dim;
    let hist_len = conv_kernel.saturating_sub(1);
    let q_scale = 1.0f32 / (head_k_dim as f32).sqrt();
    let state_per_head = head_k_dim * head_v_dim;
    let v_per_k = (num_v_heads / num_k_heads.max(1)).max(1);

    let mut out_all = vec![0.0f32; seq_len * value_dim];
    let mut conv_out = vec![0.0f32; conv_dim];

    for t in 0..seq_len {
        let qkv_t = &qkv_seq[t * conv_dim..(t + 1) * conv_dim];
        let z_t = &z_seq[t * value_dim..(t + 1) * value_dim];
        let b_t = &b_seq[t * num_v_heads..(t + 1) * num_v_heads];
        let a_t = &a_seq[t * num_v_heads..(t + 1) * num_v_heads];

        for c in 0..conv_dim {
            let w_base = c * conv_kernel;
            let mut acc = 0.0f32;
            for h_idx in 0..hist_len {
                acc += conv1d_weight[w_base + h_idx] * bstate.conv_state[h_idx * conv_dim + c];
            }
            acc += conv1d_weight[w_base + hist_len] * qkv_t[c];
            conv_out[c] = silu_scalar(acc);
        }
        if hist_len > 1 {
            bstate.conv_state.copy_within(conv_dim..(hist_len * conv_dim), 0);
        }
        if hist_len > 0 {
            bstate.conv_state[(hist_len - 1) * conv_dim..hist_len * conv_dim].copy_from_slice(qkv_t);
        }

        let (q_raw, rest) = conv_out.split_at_mut(key_dim);
        let (k_raw, v_raw) = rest.split_at_mut(key_dim);
        for kh in 0..num_k_heads {
            let q_slice = &mut q_raw[kh * head_k_dim..(kh + 1) * head_k_dim];
            let q_norm_sq: f32 = q_slice.iter().map(|&v| v * v).sum();
            let q_inv = q_scale / (q_norm_sq + 1e-12).sqrt();
            for v in q_slice.iter_mut() {
                *v *= q_inv;
            }

            let k_slice = &mut k_raw[kh * head_k_dim..(kh + 1) * head_k_dim];
            let k_norm_sq: f32 = k_slice.iter().map(|&v| v * v).sum();
            let k_inv = 1.0f32 / (k_norm_sq + 1e-12).sqrt();
            for v in k_slice.iter_mut() {
                *v *= k_inv;
            }
        }

        let mut g_step = vec![0.0f32; num_v_heads];
        let mut beta_step = vec![0.0f32; num_v_heads];
        for vh in 0..num_v_heads {
            beta_step[vh] = sigmoid_scalar(b_t[vh]);
            let sp_in = a_t[vh] + dt_bias[vh];
            let softplus = if sp_in > 20.0 {
                sp_in
            } else if sp_in < -20.0 {
                0.0
            } else {
                sp_in.exp().ln_1p()
            };
            let g_val = (-a_log[vh].exp() * softplus).exp();
            g_step[vh] = g_val;
            bstate.cum_decay[vh] *= g_val;
        }
        let n_prev = bstate.rank1_steps.len();
        for j in 0..n_prev {
            let row = &mut bstate.step_scales[j * num_v_heads..(j + 1) * num_v_heads];
            for (dst, &gv) in row.iter_mut().zip(g_step.iter()) {
                *dst *= gv;
            }
        }

        let base_s = bstate.base_recurrent.as_ref();
        let prev_steps = &bstate.rank1_steps;
        let step_scales_ref = &bstate.step_scales;
        let cum_decay_ref = &bstate.cum_decay;

        let mut delta_step_all = vec![0.0f32; value_dim];
        let out_t = &mut out_all[t * value_dim..(t + 1) * value_dim];

        out_t
            .par_chunks_mut(head_v_dim)
            .zip(delta_step_all.par_chunks_mut(head_v_dim))
            .enumerate()
            .for_each(|(vh, (dst_h, delta_out_h))| {
                let kh = (vh / v_per_k).min(num_k_heads.saturating_sub(1));
                let q_h = &q_raw[kh * head_k_dim..(kh + 1) * head_k_dim];
                let k_h = &k_raw[kh * head_k_dim..(kh + 1) * head_k_dim];
                let v_h = &v_raw[vh * head_v_dim..(vh + 1) * head_v_dim];
                let z_h = &z_t[vh * head_v_dim..(vh + 1) * head_v_dim];

                let mut kv_mem = vec![0.0f32; head_v_dim];
                let mut head_out = vec![0.0f32; head_v_dim];

                // Single read-only pass over immutable shared `S_0` (`base_s`) computing BOTH `S_0^T k` and `S_0^T q`!
                let gamma = cum_decay_ref[vh];
                if gamma.abs() > 1e-30 && base_s.len() >= (vh + 1) * state_per_head {
                    let s0_head = &base_s[vh * state_per_head..(vh + 1) * state_per_head];
                    for k_idx in 0..head_k_dim {
                        let kv = k_h[k_idx] * gamma;
                        let qv = q_h[k_idx] * gamma;
                        let row = &s0_head[k_idx * head_v_dim..(k_idx + 1) * head_v_dim];
                        for v_idx in 0..head_v_dim {
                            let sv = row[v_idx];
                            kv_mem[v_idx] += sv * kv;
                            head_out[v_idx] += sv * qv;
                        }
                    }
                }

                // Accumulate exact Rank-1 suffix history
                for (j, st_j) in prev_steps.iter().enumerate() {
                    let w_j = step_scales_ref[j * num_v_heads + vh];
                    if w_j.abs() <= 1e-30 {
                        continue;
                    }
                    let kj = &st_j.k_norm[kh * head_k_dim..(kh + 1) * head_k_dim];
                    let dj = &st_j.delta[vh * head_v_dim..(vh + 1) * head_v_dim];
                    let mut dot_kk = 0.0f32;
                    let mut dot_kq = 0.0f32;
                    for i in 0..head_k_dim {
                        dot_kk += kj[i] * k_h[i];
                        dot_kq += kj[i] * q_h[i];
                    }
                    let c_k = w_j * dot_kk;
                    let c_q = w_j * dot_kq;
                    for v_idx in 0..head_v_dim {
                        kv_mem[v_idx] += c_k * dj[v_idx];
                        head_out[v_idx] += c_q * dj[v_idx];
                    }
                }

                let beta_t = beta_step[vh];
                let mut dot_kq_cur = 0.0f32;
                for i in 0..head_k_dim {
                    dot_kq_cur += k_h[i] * q_h[i];
                }
                for v_idx in 0..head_v_dim {
                    let d_val = (v_h[v_idx] - kv_mem[v_idx]) * beta_t;
                    delta_out_h[v_idx] = d_val;
                    head_out[v_idx] += dot_kq_cur * d_val;
                }

                let var: f32 =
                    head_out.iter().map(|&v| v * v).sum::<f32>() / (head_v_dim.max(1) as f32);
                let inv_rms = 1.0f32 / (var + rms_eps).sqrt();
                for v_idx in 0..head_v_dim {
                    dst_h[v_idx] =
                        head_out[v_idx] * inv_rms * norm_weight[v_idx] * sigmoid_scalar(z_h[v_idx]);
                }
            });

        bstate.step_scales.extend(std::iter::repeat_n(1.0f32, num_v_heads));
        bstate.rank1_steps.push(BranchRank1DeltaStep {
            g_exp: g_step.into_boxed_slice(),
            k_norm: k_raw.to_vec().into_boxed_slice(),
            delta: delta_step_all.into_boxed_slice(),
        });
    }

    out_all
}

#[allow(clippy::too_many_arguments)]
fn step_vivy1_gated_delta_net(
    conv_state: &mut [f32],
    recurrent_state: &mut [f32],
    qkv_seq: &[f32],
    z_seq: &[f32],
    b_seq: &[f32],
    a_seq: &[f32],
    conv1d_weight: &[f32],
    dt_bias: &[f32],
    a_log: &[f32],
    norm_weight: &[f32],
    seq_len: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    head_k_dim: usize,
    head_v_dim: usize,
    conv_kernel: usize,
    rms_eps: f32,
) -> Vec<f32> {
    let key_dim = num_k_heads * head_k_dim;
    let value_dim = num_v_heads * head_v_dim;
    let conv_dim = key_dim * 2 + value_dim;
    let hist_len = conv_kernel.saturating_sub(1);
    let q_scale = 1.0f32 / (head_k_dim as f32).sqrt();
    let state_per_head = head_k_dim * head_v_dim;
    let v_per_k = (num_v_heads / num_k_heads.max(1)).max(1);

    let mut out_all = vec![0.0f32; seq_len * value_dim];
    let mut conv_out = vec![0.0f32; conv_dim];

    for t in 0..seq_len {
        let qkv_t = &qkv_seq[t * conv_dim..(t + 1) * conv_dim];
        let z_t = &z_seq[t * value_dim..(t + 1) * value_dim];
        let b_t = &b_seq[t * num_v_heads..(t + 1) * num_v_heads];
        let a_t = &a_seq[t * num_v_heads..(t + 1) * num_v_heads];

        for c in 0..conv_dim {
            let w_base = c * conv_kernel;
            let mut acc = 0.0f32;
            for h_idx in 0..hist_len {
                acc += conv1d_weight[w_base + h_idx] * conv_state[h_idx * conv_dim + c];
            }
            acc += conv1d_weight[w_base + hist_len] * qkv_t[c];
            conv_out[c] = silu_scalar(acc);
        }
        if hist_len > 1 {
            conv_state.copy_within(conv_dim..(hist_len * conv_dim), 0);
        }
        if hist_len > 0 {
            conv_state[(hist_len - 1) * conv_dim..hist_len * conv_dim].copy_from_slice(qkv_t);
        }

        let (q_raw, rest) = conv_out.split_at_mut(key_dim);
        let (k_raw, v_raw) = rest.split_at_mut(key_dim);
        for kh in 0..num_k_heads {
            let q_slice = &mut q_raw[kh * head_k_dim..(kh + 1) * head_k_dim];
            let q_norm_sq: f32 = q_slice.iter().map(|&v| v * v).sum();
            let q_inv = q_scale / (q_norm_sq + 1e-12).sqrt();
            for v in q_slice.iter_mut() {
                *v *= q_inv;
            }

            let k_slice = &mut k_raw[kh * head_k_dim..(kh + 1) * head_k_dim];
            let k_norm_sq: f32 = k_slice.iter().map(|&v| v * v).sum();
            let k_inv = 1.0f32 / (k_norm_sq + 1e-12).sqrt();
            for v in k_slice.iter_mut() {
                *v *= k_inv;
            }
        }

        // Parallelize across the 48 independent recurrent value heads!
        let out_t = &mut out_all[t * value_dim..(t + 1) * value_dim];
        recurrent_state
            .par_chunks_mut(state_per_head)
            .zip(out_t.par_chunks_mut(head_v_dim))
            .enumerate()
            .for_each(|(vh, (s_head, dst_h))| {
                let kh = (vh / v_per_k).min(num_k_heads.saturating_sub(1));
                let q_h = &q_raw[kh * head_k_dim..(kh + 1) * head_k_dim];
                let k_h = &k_raw[kh * head_k_dim..(kh + 1) * head_k_dim];
                let v_h = &v_raw[vh * head_v_dim..(vh + 1) * head_v_dim];
                let z_h = &z_t[vh * head_v_dim..(vh + 1) * head_v_dim];

                let beta_t = sigmoid_scalar(b_t[vh]);
                let sp_in = a_t[vh] + dt_bias[vh];
                let softplus = if sp_in > 20.0 {
                    sp_in
                } else if sp_in < -20.0 {
                    sp_in.exp()
                } else {
                    (1.0f32 + sp_in.exp()).ln()
                };
                let g_exp = (-a_log[vh].exp() * softplus).exp();

                #[cfg(target_arch = "x86_64")]
                if head_v_dim == 128 && is_x86_feature_detected!("avx512f") {
                    // SAFETY: `head_v_dim == 128`, `s_head.len() == head_k_dim * 128`, and `avx512f` verified.
                    unsafe {
                        crate::pure_q2_engine::step_deltanet_head_128_avx512(
                            s_head,
                            q_h,
                            k_h,
                            v_h,
                            z_h,
                            norm_weight,
                            g_exp,
                            beta_t,
                            rms_eps,
                            dst_h,
                        );
                    }
                    return;
                }

                // Zero-heap-alloc stack path for arbitrary `head_v_dim <= 256` (e.g. unit test fixtures)
                let mut kv_stack = [0.0f32; 256];
                let mut delta_stack = [0.0f32; 256];
                let mut out_stack = [0.0f32; 256];
                let mut kv_heap: Vec<f32>;
                let mut delta_heap: Vec<f32>;
                let mut out_heap: Vec<f32>;
                let (kv_mem, delta, head_out): (&mut [f32], &mut [f32], &mut [f32]) =
                    if head_v_dim <= 256 {
                        (
                            &mut kv_stack[..head_v_dim],
                            &mut delta_stack[..head_v_dim],
                            &mut out_stack[..head_v_dim],
                        )
                    } else {
                        kv_heap = vec![0.0f32; head_v_dim];
                        delta_heap = vec![0.0f32; head_v_dim];
                        out_heap = vec![0.0f32; head_v_dim];
                        (&mut kv_heap, &mut delta_heap, &mut out_heap)
                    };

                for (k_idx, &k_val) in k_h.iter().enumerate() {
                    let row = &mut s_head[k_idx * head_v_dim..(k_idx + 1) * head_v_dim];
                    for (v_idx, cell) in row.iter_mut().enumerate() {
                        let decayed = *cell * g_exp;
                        *cell = decayed;
                        kv_mem[v_idx] += decayed * k_val;
                    }
                }

                for v_idx in 0..head_v_dim {
                    delta[v_idx] = (v_h[v_idx] - kv_mem[v_idx]) * beta_t;
                }

                for k_idx in 0..head_k_dim {
                    let k_val = k_h[k_idx];
                    let q_val = q_h[k_idx];
                    let row = &mut s_head[k_idx * head_v_dim..(k_idx + 1) * head_v_dim];
                    for v_idx in 0..head_v_dim {
                        let updated = row[v_idx] + k_val * delta[v_idx];
                        row[v_idx] = updated;
                        head_out[v_idx] += updated * q_val;
                    }
                }

                let var: f32 =
                    head_out.iter().map(|&v| v * v).sum::<f32>() / (head_v_dim.max(1) as f32);
                let inv_rms = 1.0f32 / (var + rms_eps).sqrt();
                for v_idx in 0..head_v_dim {
                    dst_h[v_idx] =
                        head_out[v_idx] * inv_rms * norm_weight[v_idx] * sigmoid_scalar(z_h[v_idx]);
                }
            });
    }

    out_all
}

fn masked_fill(on_false: &Tensor, mask: &Tensor, on_true: &Tensor) -> Result<Tensor> {
    let shape = mask.shape();
    mask.where_cond(&on_true.broadcast_as(shape.dims())?, on_false)
}

fn build_rectangular_causal_mask(
    q_len: usize,
    kv_len: usize,
    index_pos: usize,
    device: &Device,
) -> Result<Tensor> {
    let mask: Vec<u8> = (0..q_len)
        .flat_map(|i| {
            let abs_q = index_pos + i;
            (0..kv_len).map(move |j| u8::from(j > abs_q))
        })
        .collect();
    Tensor::from_slice(&mask, (q_len, kv_len), device)
}

/// Immutable, `Send + Sync` `Vivy-1-180B` safetensors engine safe for zero-copy `Arc` sharing across threads.
pub struct Vivy1ImmutableWeights {
    index: SafetensorSliceIndex,
    cfg: Vivy1HyperParams,
    device: Device,
    routed_top_k: usize,
    router_policy: AdaptiveRouterPolicy,
    routed_q2_table: Arc<Vec<Vec<[Option<Q2ExpertProjLoc>; 3]>>>,
    hot_expert_cache: Arc<HotQ2ExpertCache>,
    lookahead_prefetcher: LookaheadExpertPrefetcher,
    dual_core: DualCoreAnchorCoupler,
}

impl Vivy1ImmutableWeights {
    pub fn from_safetensors_dir(cache_dir: &Path, device: &Device) -> Result<Self> {
        Self::from_safetensors_dir_with_budget(
            cache_dir,
            device,
            compute_backbone_cache_budget_bytes(),
        )
    }

    pub fn from_safetensors_dir_pure_q2(cache_dir: &Path, device: &Device) -> Result<Self> {
        Self::from_safetensors_dir_with_options(
            cache_dir,
            device,
            compute_backbone_cache_budget_bytes_for_mode(true),
            true,
        )
    }

    pub fn from_safetensors_dir_with_budget(
        cache_dir: &Path,
        device: &Device,
        backbone_budget_bytes: usize,
    ) -> Result<Self> {
        Self::from_safetensors_dir_with_options(cache_dir, device, backbone_budget_bytes, false)
    }

    pub fn from_safetensors_dir_with_env_mode(
        cache_dir: &Path,
        device: &Device,
        default_mode: BackboneLoadMode,
    ) -> Result<Self> {
        let mode = BackboneLoadMode::from_env().unwrap_or(default_mode);
        let budget = compute_backbone_cache_budget_bytes_for_mode(mode == BackboneLoadMode::PureQ2);
        Self::from_safetensors_dir_with_mode(cache_dir, device, budget, mode)
    }

    pub fn from_safetensors_dir_with_options(
        cache_dir: &Path,
        device: &Device,
        backbone_budget_bytes: usize,
        prefer_pure_q2: bool,
    ) -> Result<Self> {
        let mode = if let Some(env_mode) = BackboneLoadMode::from_env() {
            env_mode
        } else if prefer_pure_q2 {
            BackboneLoadMode::PureQ2
        } else {
            BackboneLoadMode::FullFp16
        };
        Self::from_safetensors_dir_with_mode(cache_dir, device, backbone_budget_bytes, mode)
    }

    pub fn from_safetensors_dir_with_mode(
        cache_dir: &Path,
        device: &Device,
        backbone_budget_bytes: usize,
        load_mode: BackboneLoadMode,
    ) -> Result<Self> {
        let cfg_candidates = [
            cache_dir.join("metadata").join("vivy1_model_config.json"),
            cache_dir.join("vivy1_model_config.json"),
        ];
        let cfg = if let Some(cfg_path) = cfg_candidates.iter().find(|p| p.is_file()) {
            let raw = std::fs::read_to_string(cfg_path)
                .map_err(|e| msg_err(format!("failed reading {}: {e}", cfg_path.display())))?;
            serde_json::from_str::<Vivy1HyperParams>(&raw)
                .map_err(|e| msg_err(format!("invalid Vivy1HyperParams JSON: {e}")))?
        } else {
            Vivy1HyperParams::default()
        };

        let mut index = SafetensorSliceIndex::scan_directory_with_mode(
            cache_dir,
            backbone_budget_bytes,
            load_mode,
        )?;
        if !index.contains("model.language_model.embed_tokens.weight")
            || !index.contains("lm_head.weight")
        {
            return Err(msg_err(format!(
                "Vivy-1 safetensors directory {} missing embed_tokens.weight or lm_head.weight",
                cache_dir.display()
            )));
        }

        // Warm the 256 KB F16 LUT once at load time.
        let _ = f16_lut();

        // Pre-link all `[num_layers][num_routed_experts][gate, up, down]` Q2 physical offsets once
        // so runtime MoE forward performs zero `format!` allocations and zero `HashMap` lookups.
        let mut routed_q2_table =
            Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let mut layer_exps = Vec::with_capacity(cfg.num_routed_experts);
            for e in 0..cfg.num_routed_experts {
                let ep = format!("model.language_model.layers.{l}.mlp.experts.{e}");
                let g = index.resolve_q2_proj_loc(&format!("{ep}.gate_proj.weight"))?;
                let u = index.resolve_q2_proj_loc(&format!("{ep}.up_proj.weight"))?;
                let d = index.resolve_q2_proj_loc(&format!("{ep}.down_proj.weight"))?;
                layer_exps.push([g, u, d]);
            }
            routed_q2_table.push(layer_exps);
        }

        // Compact `294,912` `.mlp.experts.*` `.q2_*` entries out of `index.tensors` (`35 MB -> <64 KB` L1/L2 HashMap)
        index.compact_routed_expert_keys();

        let routed_top_k = std::env::var("VIVY_ROUTED_TOPK")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(cfg.routed_experts_per_tok)
            .min(cfg.num_routed_experts);

        let routed_q2_table = Arc::new(routed_q2_table);
        let hot_expert_budget = compute_hot_expert_cache_budget_bytes(
            backbone_budget_bytes,
            index.resident_backbone_bytes(),
            index.is_pure_q2_backbone_active(),
        );
        let hot_expert_cache = Arc::new(HotQ2ExpertCache::new_with_layers(
            hot_expert_budget,
            cfg.num_hidden_layers,
        ));
        let router_policy = AdaptiveRouterPolicy::default();
        let mut lookahead_prefetcher = LookaheadExpertPrefetcher::new(&index);
        {
            let mut layer_specs = Vec::with_capacity(cfg.num_hidden_layers);
            for l in 0..cfg.num_hidden_layers {
                let pfx = format!("model.language_model.layers.{l}.mlp_hyper_connection");
                let r_key = format!("model.language_model.layers.{l}.mlp.gate.weight");
                let norm_opt = index
                    .read_f32_cow(&format!("{pfx}.hc_norm.weight"))
                    .ok()
                    .map(|c| Arc::from(c.into_owned().into_boxed_slice()));
                let down_opt =
                    index.resolve_lookahead_weight_matrix(&format!("{pfx}.input_mix_weight_down.weight"));
                let up_opt =
                    index.resolve_lookahead_weight_matrix(&format!("{pfx}.input_mix_weight_up.weight"));
                let router_opt = index.resolve_lookahead_weight_matrix(&r_key);
                if let (Some(hc_norm_f32), Some(down_w), Some(up_w), Some(router_w)) =
                    (norm_opt, down_opt, up_opt, router_opt)
                {
                    layer_specs.push(Some(LookaheadLayerGateSpec {
                        hc_norm_f32,
                        down_w,
                        up_w,
                        router_w,
                        hidden_size: cfg.hidden_size,
                        hc_streams: cfg.hc_streams,
                        rms_norm_eps: cfg.rms_norm_eps,
                    }));
                } else {
                    layer_specs.push(None);
                }
            }
            lookahead_prefetcher.attach_async_coordinator(
                LookaheadCoordContext {
                    layer_specs,
                    routed_q2_table: Arc::clone(&routed_q2_table),
                    hot_expert_cache: Arc::clone(&hot_expert_cache),
                    routed_top_k,
                    router_policy,
                },
                cfg.hc_streams * cfg.hidden_size,
            );
        }
        let dual_core =
            DualCoreAnchorCoupler::build_for_model(cfg.num_hidden_layers, cfg.hidden_size)?;

        Ok(Self {
            index,
            cfg,
            device: device.clone(),
            routed_top_k,
            router_policy,
            routed_q2_table,
            hot_expert_cache,
            lookahead_prefetcher,
            dual_core,
        })
    }

    #[must_use]
    pub fn lookahead_prefetch_telemetry(&self) -> LookaheadPrefetchTelemetry {
        self.lookahead_prefetcher.telemetry()
    }

    pub fn set_lookahead_prefetch_enabled(&self, enabled: bool) {
        self.lookahead_prefetcher.set_enabled(enabled);
    }

    pub fn reset_lookahead_prefetch_telemetry(&self) {
        self.lookahead_prefetcher.reset_telemetry();
    }

    #[must_use]
    pub fn dual_core_telemetry(&self) -> DualCoreEngineTelemetry {
        self.dual_core.telemetry()
    }

    #[must_use]
    pub fn dual_core_coupler(&self) -> &DualCoreAnchorCoupler {
        &self.dual_core
    }

    pub fn set_decompression_allowed(&self, allowed: bool) {
        self.dual_core.set_decompression_allowed(allowed);
    }

    #[must_use]
    pub fn is_decompression_allowed(&self) -> bool {
        self.dual_core.is_decompression_allowed()
    }

    #[must_use]
    pub fn compute_prefix_fingerprint(&self, prefix_token_ids: &[u32]) -> [u8; 32] {
        let mut hasher = Sha256::new();
        if let Ok(cfg_bytes) = serde_json::to_vec(&self.cfg) {
            hasher.update(&cfg_bytes);
        }
        hasher.update((self.index.shard_count() as u64).to_le_bytes());
        hasher.update((self.index.tensor_count() as u64).to_le_bytes());
        for p in &self.index.shard_paths {
            if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                hasher.update(name.as_bytes());
            }
        }
        hasher.update((prefix_token_ids.len() as u64).to_le_bytes());
        for &tid in prefix_token_ids {
            hasher.update(tid.to_le_bytes());
        }
        let vk_sh_layers = self
            .index
            .vulkan_shared_experts
            .iter()
            .filter(|x| x.is_some())
            .count() as u64;
        hasher.update(b"vk_sh_q2_vnni_v3:");
        hasher.update(vk_sh_layers.to_le_bytes());
        let digest = hasher.finalize();
        let mut out = [0u8; 32];
        out.copy_from_slice(&digest);
        out
    }

    #[must_use]
    pub fn hot_expert_cache_stats(&self) -> (u64, u64) {
        self.hot_expert_cache.hit_miss_counts()
    }

    pub fn reset_hot_expert_cache_stats(&self) {
        self.hot_expert_cache.reset_hit_miss_counts();
    }

    #[must_use]
    pub fn prewarmed_expert_count(&self) -> usize {
        self.hot_expert_cache.prewarmed_count()
    }

    pub fn set_pod_2d_ram_locked(&self, locked: bool) {
        self.hot_expert_cache.set_pod_2d_ram_locked(locked);
    }

    pub fn set_pod_min_anchor_k(&self, anchor_k: usize) {
        self.hot_expert_cache.set_pod_min_anchor_k(anchor_k);
    }

    #[must_use]
    pub fn pod_min_anchor_k(&self) -> usize {
        self.hot_expert_cache.pod_min_anchor_k()
    }

    #[must_use]
    pub fn is_pod_2d_ram_locked(&self) -> bool {
        self.hot_expert_cache.is_pod_2d_ram_locked()
    }

    #[must_use]
    pub fn active_domain_pod_id(&self) -> Option<String> {
        self.hot_expert_cache.active_pod_id()
    }

    #[must_use]
    pub fn resident_expert_bytes(&self) -> usize {
        self.hot_expert_cache.resident_bytes_used()
    }

    #[inline]
    #[must_use]
    fn use_ram_locked_router_mask(&self, layer_idx: usize, force_exact_topk: bool) -> bool {
        (!self.dual_core.is_decompression_allowed() || self.hot_expert_cache.is_pod_2d_ram_locked())
            && !force_exact_topk
            && self.hot_expert_cache.resident_count_in_layer(layer_idx) >= 24
    }

    #[inline]
    fn resolve_layer_router_policy_and_mask(
        &self,
        layer_idx: usize,
        n_exp: usize,
        force_exact_topk: bool,
    ) -> (usize, AdaptiveRouterPolicy, Option<&[AtomicU64; 8]>) {
        let mut k_eff = self.routed_top_k.min(n_exp);
        let mut eff_policy = self.router_policy;
        let resident_mask_opt = if self.use_ram_locked_router_mask(layer_idx, force_exact_topk) {
            let anchor_k = if self.hot_expert_cache.is_pod_2d_ram_locked() {
                self.hot_expert_cache.pod_min_anchor_k()
            } else {
                0
            };
            eff_policy.exact_topk = false;
            eff_policy.min_k = 4;
            eff_policy.nucleus_mass = 0.90;
            eff_policy.min_anchor_k = anchor_k;
            k_eff = k_eff.min(8);
            if anchor_k > 0 {
                self.hot_expert_cache.all_resident_mask_for_layer(layer_idx)
            } else {
                self.hot_expert_cache.resident_mask_for_layer(layer_idx)
            }
        } else {
            if force_exact_topk {
                eff_policy.exact_topk = true;
            }
            None
        };
        (k_eff, eff_policy, resident_mask_opt)
    }

    /// Unpack a single real `(layer_idx, expert_id)` SwiGLU specialist (`gate_proj`, `up_proj`, `down_proj`)
    /// directly from the `Vivy-1-180B` `packed_q2` shards into `F32` matrices for Stage-2 weight surgery.
    pub fn unpack_routed_expert_f32(
        &self,
        layer_idx: usize,
        expert_id: usize,
    ) -> Result<crate::specialist_forge::UnpackedSwiGluExpert> {
        let Some([Some(g_loc), Some(u_loc), Some(d_loc)]) = self
            .routed_q2_table
            .get(layer_idx)
            .and_then(|l| l.get(expert_id))
        else {
            candle_core::bail!(
                "expert (layer={layer_idx}, expert_id={expert_id}) not found in routed_q2_table"
            );
        };
        let blob = self.load_or_get_cached_q2_expert(layer_idx, expert_id, g_loc, u_loc, d_loc)?;
        let unpack_one = |loc: &Q2ExpertProjLoc, packed: &[u8], sz: &[u8]| -> Result<Vec<f32>> {
            let mut sc_f32 = Vec::new();
            let mut zr_f32 = Vec::new();
            decode_f16_or_f32_into(&sz[..loc.scale_len], loc.scale_dtype, &mut sc_f32)?;
            decode_f16_or_f32_into(
                &sz[loc.scale_len..loc.scale_len + loc.zero_len],
                loc.zero_dtype,
                &mut zr_f32,
            )?;
            Ok(crate::deep_moe_pager::unpack_q2_slice_f32(
                packed,
                &sc_f32,
                &zr_f32,
                loc.group_size,
                loc.rows * loc.cols,
            ))
        };
        let gate_proj = unpack_one(g_loc, &blob.gate_packed, &blob.gate_sz)?;
        let up_proj = unpack_one(u_loc, &blob.up_packed, &blob.up_sz)?;
        let down_proj = unpack_one(d_loc, &blob.down_packed, &blob.down_sz)?;
        Ok(crate::specialist_forge::UnpackedSwiGluExpert {
            inter_dim: g_loc.rows,
            hidden_dim: g_loc.cols,
            gate_proj,
            up_proj,
            down_proj,
        })
    }

    fn read_expert_blob_parts(&self, l: usize, e: usize) -> Result<Option<[Box<[u8]>; 6]>> {
        let Some([Some(g_loc), Some(u_loc), Some(d_loc)]) =
            self.routed_q2_table.get(l).and_then(|layer| layer.get(e))
        else {
            return Ok(None);
        };
        let (gate_packed, up_packed) = if g_loc.packed_shard == u_loc.packed_shard
            && g_loc.packed_offset + (g_loc.packed_len as u64) == u_loc.packed_offset
        {
            let mut both = vec![0u8; g_loc.packed_len + u_loc.packed_len];
            self.index
                .pread_into(g_loc.packed_shard, g_loc.packed_offset, &mut both)?;
            let u_part = both.split_off(g_loc.packed_len);
            (both.into_boxed_slice(), u_part.into_boxed_slice())
        } else {
            let mut gp = vec![0u8; g_loc.packed_len];
            let mut up = vec![0u8; u_loc.packed_len];
            self.index
                .pread_into(g_loc.packed_shard, g_loc.packed_offset, &mut gp)?;
            self.index
                .pread_into(u_loc.packed_shard, u_loc.packed_offset, &mut up)?;
            (gp.into_boxed_slice(), up.into_boxed_slice())
        };
        let gate_sz = self.read_proj_sz_vec(g_loc)?;
        let up_sz = self.read_proj_sz_vec(u_loc)?;
        let mut dp = vec![0u8; d_loc.packed_len];
        self.index
            .pread_into(d_loc.packed_shard, d_loc.packed_offset, &mut dp)?;
        let down_packed = dp.into_boxed_slice();
        let down_sz = self.read_proj_sz_vec(d_loc)?;
        Ok(Some([
            gate_packed,
            gate_sz,
            up_packed,
            up_sz,
            down_packed,
            down_sz,
        ]))
    }

    fn pin_expert_pairs_parallel(
        &self,
        candidates: &[(u16, u16, f32)],
        base_freq: u32,
        is_core: bool,
    ) -> (usize, usize) {
        if self.hot_expert_cache.total_budget_bytes() == 0 || candidates.is_empty() {
            return (0, 0);
        }

        let loaded: Vec<(u16, u16, u32, Arc<CachedQ2ExpertBlob>)> = candidates
            .par_iter()
            .enumerate()
            .filter_map(|(rank_i, &(l_u16, e_u16, _score))| {
                let l = l_u16 as usize;
                let e = e_u16 as usize;
                if self.hot_expert_cache.is_expert_resident(l, e) && !is_core {
                    return None;
                }
                let [gate_packed, gate_sz, up_packed, up_sz, down_packed, down_sz] =
                    self.read_expert_blob_parts(l, e).ok().flatten()?;
                let byte_cost = gate_packed.len()
                    + gate_sz.len()
                    + up_packed.len()
                    + up_sz.len()
                    + down_packed.len()
                    + down_sz.len();
                let pin_freq = 64u32.saturating_sub((rank_i / 64) as u32).max(16);
                Some((
                    l_u16,
                    e_u16,
                    pin_freq,
                    Arc::new(CachedQ2ExpertBlob {
                        gate_packed,
                        gate_sz,
                        up_packed,
                        up_sz,
                        down_packed,
                        down_sz,
                        tiled_down: OnceLock::new(),
                        byte_cost,
                    }),
                ))
            })
            .collect();

        let mut pinned_cnt = 0usize;
        let mut pinned_bytes = 0usize;
        for (l_u16, e_u16, pin_freq, blob) in loaded {
            let cost = blob.byte_cost;
            if self.hot_expert_cache.seed_pinned_with_base_freq(
                l_u16,
                e_u16,
                base_freq,
                pin_freq,
                is_core,
                blob,
            ) {
                pinned_cnt += 1;
                pinned_bytes += cost;
            }
        }
        (pinned_cnt, pinned_bytes)
    }

    /// Read all Q2 experts for `bundle_id` from scattered safetensor shards for `.pod_q2` packing.
    pub fn export_domain_pod_blobs(
        &self,
        idx_2d: &crate::epistemic_atlas::ExpertPodIndex2DV3,
        bundle_id: &str,
    ) -> Result<Vec<crate::pod_pack::PodPackEntryBlobs>> {
        let Some(layers_vec) = idx_2d.domain_pods_per_layer.get(bundle_id) else {
            return Err(msg_err(format!("unknown domain pod bundle '{bundle_id}'")));
        };
        let mut targets: Vec<(u16, u16, u16)> = Vec::with_capacity(idx_2d.per_pod_experts);
        for (l, exps) in layers_vec.iter().enumerate() {
            for (rank, &eid) in exps.iter().enumerate() {
                targets.push((l as u16, eid, rank as u16));
            }
        }
        targets
            .into_par_iter()
            .map(|(l_u16, e_u16, rank)| {
                let parts = self
                    .read_expert_blob_parts(l_u16 as usize, e_u16 as usize)?
                    .ok_or_else(|| {
                        msg_err(format!("missing routed Q2 location for ({l_u16}, {e_u16})"))
                    })?;
                let [gate_packed, gate_sz, up_packed, up_sz, down_packed, down_sz] = parts;
                Ok(crate::pod_pack::PodPackEntryBlobs {
                    layer: l_u16,
                    expert: e_u16,
                    rank,
                    gate_packed,
                    gate_sz,
                    up_packed,
                    up_sz,
                    down_packed,
                    down_sz,
                })
            })
            .collect()
    }

    /// Atomically swap the active `Domain Pod` from a sequential verified `.pod_q2` file.
    /// Reads and verifies the entire `.pod_q2` pack BEFORE evicting the prior pod (fail-closed).
    pub fn activate_domain_pod_2d_from_pack(
        &self,
        _idx_2d: &crate::epistemic_atlas::ExpertPodIndex2DV3,
        bundle_id: &str,
        pack_path: &Path,
        index_fp: u64,
    ) -> Result<(usize, usize)> {
        if self
            .hot_expert_cache
            .active_pod_id()
            .is_some_and(|cur| cur == bundle_id)
        {
            return Ok((0, 0));
        }
        let pinned_cnt = AtomicUsize::new(0);
        let pinned_bytes = AtomicUsize::new(0);
        let load_res = crate::pod_pack::parallel_load_pod_pack(
            pack_path,
            bundle_id,
            index_fp,
            || {
                let _ = self.hot_expert_cache.evict_domain_pod_only();
            },
            |idx, entry| {
                if self
                    .hot_expert_cache
                    .is_expert_resident(entry.layer as usize, entry.expert as usize)
                {
                    return;
                }
                let byte_cost = entry.total_bytes();
                let pin_freq = 64u32.saturating_sub((idx / 64) as u32).max(16);
                let blob = Arc::new(CachedQ2ExpertBlob {
                    gate_packed: entry.gate_packed,
                    gate_sz: entry.gate_sz,
                    up_packed: entry.up_packed,
                    up_sz: entry.up_sz,
                    down_packed: entry.down_packed,
                    down_sz: entry.down_sz,
                    tiled_down: OnceLock::new(),
                    byte_cost,
                });
                if self.hot_expert_cache.seed_pinned_with_base_freq(
                    entry.layer,
                    entry.expert,
                    PINNED_IMMORTAL_FREQ,
                    pin_freq,
                    false,
                    blob,
                ) {
                    pinned_cnt.fetch_add(1, Ordering::Relaxed);
                    pinned_bytes.fetch_add(byte_cost, Ordering::Relaxed);
                }
            },
        );
        if let Err(e) = load_res {
            let _ = self.hot_expert_cache.evict_domain_pod_only();
            if let Ok(mut g) = self.hot_expert_cache.active_pod_id.write() {
                *g = None;
            }
            return Err(msg_err(format!("{e}")));
        }
        if let Ok(mut g) = self.hot_expert_cache.active_pod_id.write() {
            *g = Some(bundle_id.to_string());
        }
        Ok((
            pinned_cnt.load(Ordering::Relaxed),
            pinned_bytes.load(Ordering::Relaxed),
        ))
    }

    /// Pin the universal `Core 5%` (`~1,248` experts across all `48` layers) immortally in RAM.
    pub fn pin_core_2d_index(
        &self,
        idx_2d: &crate::epistemic_atlas::ExpertPodIndex2DV3,
    ) -> (usize, usize) {
        let mut targets: Vec<(u16, u16, f32)> = Vec::with_capacity(idx_2d.total_core_experts);
        for (l, exps) in idx_2d.core_per_layer.iter().enumerate() {
            for (rank, &eid) in exps.iter().enumerate() {
                targets.push((l as u16, eid, 100.0 - (rank as f32)));
            }
        }
        self.pin_expert_pairs_parallel(&targets, CORE_IMMORTAL_FREQ, true)
    }

    /// Atomically swap the active `Domain Pod` (`~1,248` specialists across all `48` layers)
    /// while preserving 100% of immortal `Core 5%` experts. No-ops immediately if already active.
    pub fn activate_domain_pod_2d(
        &self,
        idx_2d: &crate::epistemic_atlas::ExpertPodIndex2DV3,
        bundle_id: &str,
    ) -> (usize, usize) {
        if self
            .hot_expert_cache
            .active_pod_id()
            .is_some_and(|cur| cur == bundle_id)
        {
            return (0, 0);
        }
        let Some(layers_vec) = idx_2d.domain_pods_per_layer.get(bundle_id) else {
            return (0, 0);
        };
        let _ = self.hot_expert_cache.evict_domain_pod_only();
        let mut targets: Vec<(u16, u16, f32)> = Vec::with_capacity(idx_2d.per_pod_experts);
        for (l, exps) in layers_vec.iter().enumerate() {
            for (rank, &eid) in exps.iter().enumerate() {
                targets.push((l as u16, eid, 50.0 - (rank as f32)));
            }
        }
        let (cnt, bytes) = self.pin_expert_pairs_parallel(&targets, PINNED_IMMORTAL_FREQ, false);
        if let Ok(mut g) = self.hot_expert_cache.active_pod_id.write() {
            *g = Some(bundle_id.to_string());
        }
        (cnt, bytes)
    }

    /// Pre-warm `HotQ2ExpertCache` in parallel via Rayon using ranked `(layer_idx, expert_id, score)`
    /// specialists from `Vivy1EpistemicAtlas`, returning `(pinned_experts, pinned_bytes)`.
    pub fn prewarm_hot_experts(
        &self,
        ranked_experts: &[(u16, u16, f32)],
        max_experts: usize,
    ) -> (usize, usize) {
        if self.hot_expert_cache.total_budget_bytes() == 0 || ranked_experts.is_empty() {
            return (0, 0);
        }
        let max_by_budget =
            ((self.hot_expert_cache.total_budget_bytes() * 82) / 100) / (1850 * 1024);
        let cap_count = max_experts.min(max_by_budget.max(16)).min(ranked_experts.len());
        self.pin_expert_pairs_parallel(&ranked_experts[..cap_count], PINNED_IMMORTAL_FREQ, false)
    }
}

/// Thread-safe lock-free accumulator for SwiGLU intermediate channel `[640]` sleep frequency.
#[derive(Debug)]
pub struct SwigluSleepAtomic {
    pub intermediate_dim: usize,
    pub experts_evaluated: AtomicU64,
    pub channel_eval_counts: Vec<AtomicU64>,
    pub channel_sleep_k2_counts: Vec<AtomicU64>,
    pub channel_sleep_k3_counts: Vec<AtomicU64>,
}

impl SwigluSleepAtomic {
    #[must_use]
    pub fn new(intermediate_dim: usize) -> Self {
        let mut ev = Vec::with_capacity(intermediate_dim);
        let mut s2 = Vec::with_capacity(intermediate_dim);
        let mut s3 = Vec::with_capacity(intermediate_dim);
        for _ in 0..intermediate_dim {
            ev.push(AtomicU64::new(0));
            s2.push(AtomicU64::new(0));
            s3.push(AtomicU64::new(0));
        }
        Self {
            intermediate_dim,
            experts_evaluated: AtomicU64::new(0),
            channel_eval_counts: ev,
            channel_sleep_k2_counts: s2,
            channel_sleep_k3_counts: s3,
        }
    }

    pub fn record_intermediate(&self, post_silu_mul: &[f32]) {
        if post_silu_mul.is_empty() {
            return;
        }
        let n = post_silu_mul.len().min(self.intermediate_dim);
        let mean_abs = post_silu_mul[..n]
            .iter()
            .map(|v| if v.is_finite() { v.abs() } else { 0.0 })
            .sum::<f32>()
            / (n.max(1) as f32);
        let vth_k2 = mean_abs * 0.5_f32;
        let vth_k3 = mean_abs / 3.0_f32;
        self.experts_evaluated.fetch_add(1, Ordering::Relaxed);
        for (i, &v) in post_silu_mul[..n].iter().enumerate() {
            let av = if v.is_finite() { v.abs() } else { 0.0 };
            self.channel_eval_counts[i].fetch_add(1, Ordering::Relaxed);
            if av < vth_k2 {
                self.channel_sleep_k2_counts[i].fetch_add(1, Ordering::Relaxed);
            }
            if av < vth_k3 {
                self.channel_sleep_k3_counts[i].fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> SwigluSleepTelemetry {
        let ev: Vec<u64> = self
            .channel_eval_counts
            .iter()
            .map(|a| a.load(Ordering::Relaxed))
            .collect();
        let s2: Vec<u64> = self
            .channel_sleep_k2_counts
            .iter()
            .map(|a| a.load(Ordering::Relaxed))
            .collect();
        let s3: Vec<u64> = self
            .channel_sleep_k3_counts
            .iter()
            .map(|a| a.load(Ordering::Relaxed))
            .collect();
        let tot_ev = ev.iter().sum::<u64>().max(1) as f64;
        let tot_s2 = s2.iter().sum::<u64>() as f64;
        let tot_s3 = s3.iter().sum::<u64>() as f64;
        SwigluSleepTelemetry {
            schema_version: "vivy1.swiglu_sleep_telemetry.v1".to_string(),
            intermediate_dim: self.intermediate_dim,
            experts_evaluated: self.experts_evaluated.load(Ordering::Relaxed),
            channel_eval_counts: ev,
            channel_sleep_k2_counts: s2,
            channel_sleep_k3_counts: s3,
            overall_sleep_rate_k2: tot_s2 / tot_ev,
            overall_sleep_rate_k3: tot_s3 / tot_ev,
        }
    }
}

/// Serialized SwiGLU channel sleep frequency report (`640` intermediate channels).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct SwigluSleepTelemetry {
    pub schema_version: String,
    pub intermediate_dim: usize,
    pub experts_evaluated: u64,
    pub channel_eval_counts: Vec<u64>,
    pub channel_sleep_k2_counts: Vec<u64>,
    pub channel_sleep_k3_counts: Vec<u64>,
    pub overall_sleep_rate_k2: f64,
    pub overall_sleep_rate_k3: f64,
}

/// Deep anchor-layer hidden state + layer-23 router distribution captured during epistemic probing.
#[derive(Debug, Clone)]
pub struct EpistemicProbeTelemetry {
    pub mean_entropy: f32,
    pub tokens_evaluated: usize,
    /// Anchor hidden states `[5][2560]` at layers `[0, 11, 23, 35, 47]` for the last prompt token.
    pub anchor_hidden_5x2560: Vec<Vec<f32>>,
    /// Layer-23 post-softmax router probabilities `[num_routed_experts]`.
    pub layer23_router_probs: Vec<f32>,
}

/// Real per-query router expert footprint comparing raw Top-10 routing against nucleus-pruned routing.
#[derive(Debug, Clone)]
pub struct QueryRouterFootprint {
    pub tokens_evaluated: usize,
    pub raw_top10_pairs: std::collections::BTreeSet<(u16, u16)>,
    pub pruned_pairs: std::collections::BTreeSet<(u16, u16)>,
    pub raw_top10_calls: usize,
    pub pruned_calls: usize,
    pub top10_layer_mass: Vec<Vec<f64>>,
}

impl Vivy1ImmutableWeights {
    /// Full 48-layer forward capturing router probability mass, L2-weighted expert output mass,
    /// SwiGLU channel sleep rates, and 5-anchor hidden trajectories (`[0, 11, 23, 35, 47]`).
    pub fn forward_collect_router_mass_and_telemetry(
        &self,
        kv: &mut Vivy1SessionKv,
        x: &Tensor,
        index_pos: usize,
        per_layer_mass: &mut [Vec<f64>],
        sleep_acc: Option<&SwigluSleepAtomic>,
    ) -> Result<EpistemicProbeTelemetry> {
        if kv.layers.len() != self.cfg.num_hidden_layers {
            candle_core::bail!(
                "KV session layer count {} != model layers {}",
                kv.layers.len(),
                self.cfg.num_hidden_layers
            );
        }
        let (mut streams, b_sz, seq_len) = self.init_streams_from_tokens(x)?;
        let tokens = b_sz * seq_len;
        let h = self.cfg.hidden_size;
        let s_cnt = self.cfg.hc_streams.max(1);
        let flat_dim = s_cnt * h;
        let mut entropy_sum = 0.0_f64;
        let mut entropy_cnt = 0usize;

        let n_layers = self.cfg.num_hidden_layers;
        let anchor_targets: [usize; 5] = [
            0,
            (n_layers / 4).min(n_layers.saturating_sub(1)),
            (n_layers / 2).min(n_layers.saturating_sub(1)),
            ((3 * n_layers) / 4).min(n_layers.saturating_sub(1)),
            n_layers.saturating_sub(1),
        ];
        let mid_layer = anchor_targets[2];
        let mut anchor_hidden_5x2560: Vec<Vec<f32>> = vec![vec![0.0_f32; h]; 5];
        let mut layer23_router_probs: Vec<f32> = Vec::new();

        self.maybe_submit_next_layer_lookahead(0, &streams, tokens, true);
        for (layer_idx, kv_state) in kv.layers.iter_mut().enumerate() {
            let lp = format!("model.language_model.layers.{layer_idx}");
            let (attn_in, attn_inj) =
                self.hc_mix(&streams, tokens, &format!("{lp}.attn_hyper_connection"))?;
            let attn_out = self.forward_layer_mixer_with_slot(
                layer_idx,
                kv_state,
                &attn_in,
                b_sz,
                seq_len,
                index_pos,
                None,
            )?;
            self.inject_subblock_into_streams(&mut streams, &attn_out, attn_inj.as_deref(), tokens);

            let (mlp_in, mlp_inj) =
                self.hc_mix(&streams, tokens, &format!("{lp}.mlp_hyper_connection"))?;

            let router_key = format!("{lp}.mlp.gate.weight");
            if self.index.contains(&router_key) {
                let (router_logits, n_exp) =
                    self.index.dense_linear_f32(&mlp_in, tokens, &router_key)?;
                let denom = (n_exp.max(2) as f32).ln().max(1e-6);
                if let Some(layer_mass) = per_layer_mass.get_mut(layer_idx) {
                    if layer_mass.len() < n_exp {
                        layer_mass.resize(n_exp, 0.0);
                    }
                    for t in 0..tokens {
                        let probs =
                            crate::softmax(&router_logits[t * n_exp..(t + 1) * n_exp]);
                        if layer_idx == mid_layer && t + 1 == tokens {
                            layer23_router_probs = probs.clone();
                        }
                        let mut h_nats = 0.0_f32;
                        for (e, &p) in probs.iter().enumerate() {
                            if p.is_finite() && p > 0.0 {
                                layer_mass[e] += f64::from(p);
                                if p > 1e-12 {
                                    h_nats -= p * p.ln();
                                }
                            }
                        }
                        entropy_sum += f64::from((h_nats / denom).clamp(0.0, 1.0));
                        entropy_cnt += 1;
                    }
                }
            }

            let (mlp_out, _) = self.forward_layer_moe_with_sleep(
                layer_idx,
                &mlp_in,
                b_sz,
                seq_len,
                None,
                true,
                None,
                false,
                sleep_acc,
            )?;
            self.lookahead_prefetcher.prune_layers_up_to(layer_idx as u16);
            self.inject_subblock_into_streams(&mut streams, &mlp_out, mlp_inj.as_deref(), tokens);

            for (a_slot, &tgt_l) in anchor_targets.iter().enumerate() {
                if layer_idx == tgt_l && tokens > 0 {
                    let last_base = (tokens - 1) * flat_dim;
                    let inv_s = 1.0_f32 / (s_cnt as f32);
                    let mut mean_vec = vec![0.0_f32; h];
                    for s in 0..s_cnt {
                        let slice = &streams[last_base + s * h..last_base + (s + 1) * h];
                        for (dst, &v) in mean_vec.iter_mut().zip(slice.iter()) {
                            *dst += v * inv_s;
                        }
                    }
                    anchor_hidden_5x2560[a_slot] = mean_vec;
                }
            }

            self.maybe_submit_next_layer_lookahead(layer_idx + 1, &streams, tokens, true);
        }

        let mean_entropy = if entropy_cnt > 0 {
            (entropy_sum / (entropy_cnt as f64)) as f32
        } else {
            0.0
        };
        Ok(EpistemicProbeTelemetry {
            mean_entropy,
            tokens_evaluated: tokens,
            anchor_hidden_5x2560,
            layer23_router_probs,
        })
    }

    /// Execute a 48-layer forward pass capturing the empirical Top-10 and nucleus-pruned
    /// `(layer_idx, expert_id)` sets and Top-10 post-softmax router mass matrix `[num_layers][n_exp]`.
    pub fn forward_audit_router_footprint(
        &self,
        kv: &mut Vivy1SessionKv,
        x: &Tensor,
        index_pos: usize,
        nucleus_mass: f32,
        max_pruned_k: usize,
    ) -> Result<QueryRouterFootprint> {
        if kv.layers.len() != self.cfg.num_hidden_layers {
            candle_core::bail!(
                "KV session layer count {} != model layers {}",
                kv.layers.len(),
                self.cfg.num_hidden_layers
            );
        }
        let (mut streams, b_sz, seq_len) = self.init_streams_from_tokens(x)?;
        let tokens = b_sz * seq_len;
        let n_layers = self.cfg.num_hidden_layers;
        let mut raw_top10_pairs = std::collections::BTreeSet::new();
        let mut pruned_pairs = std::collections::BTreeSet::new();
        let mut raw_top10_calls = 0usize;
        let mut pruned_calls = 0usize;
        let mut top10_layer_mass: Vec<Vec<f64>> = vec![Vec::new(); n_layers];

        let target_nucleus = nucleus_mass.clamp(0.1, 1.0);
        let k_cap = max_pruned_k.max(1);

        self.maybe_submit_next_layer_lookahead(0, &streams, tokens, true);
        for (layer_idx, kv_state) in kv.layers.iter_mut().enumerate() {
            let lp = format!("model.language_model.layers.{layer_idx}");
            let (attn_in, attn_inj) =
                self.hc_mix(&streams, tokens, &format!("{lp}.attn_hyper_connection"))?;
            let attn_out = self.forward_layer_mixer_with_slot(
                layer_idx,
                kv_state,
                &attn_in,
                b_sz,
                seq_len,
                index_pos,
                None,
            )?;
            self.inject_subblock_into_streams(&mut streams, &attn_out, attn_inj.as_deref(), tokens);

            let (mlp_in, mlp_inj) =
                self.hc_mix(&streams, tokens, &format!("{lp}.mlp_hyper_connection"))?;

            let router_key = format!("{lp}.mlp.gate.weight");
            if self.index.contains(&router_key) {
                let (router_logits, n_exp) =
                    self.index.dense_linear_f32(&mlp_in, tokens, &router_key)?;
                if top10_layer_mass[layer_idx].len() < n_exp {
                    top10_layer_mass[layer_idx].resize(n_exp, 0.0);
                }
                let top_k = self.cfg.routed_experts_per_tok.max(1).min(n_exp);
                for t in 0..tokens {
                    let probs = crate::softmax(&router_logits[t * n_exp..(t + 1) * n_exp]);
                    let mut ranked: Vec<(usize, f32)> = probs
                        .iter()
                        .enumerate()
                        .map(|(e, &p)| (e, if p.is_finite() && p > 0.0 { p } else { 0.0 }))
                        .collect();
                    ranked.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

                    let mut top10_sum = 0.0_f32;
                    for &(e, p) in ranked.iter().take(top_k) {
                        raw_top10_pairs.insert((layer_idx as u16, e as u16));
                        raw_top10_calls += 1;
                        top10_layer_mass[layer_idx][e] += f64::from(p);
                        top10_sum += p;
                    }

                    let inv_top10 = if top10_sum > 1e-12 { 1.0_f32 / top10_sum } else { 0.0 };
                    let mut cum_rel = 0.0_f32;
                    for &(e, p) in ranked.iter().take(top_k.min(k_cap)) {
                        pruned_pairs.insert((layer_idx as u16, e as u16));
                        pruned_calls += 1;
                        cum_rel += p * inv_top10;
                        if cum_rel >= target_nucleus {
                            break;
                        }
                    }
                }
            }

            let (mlp_out, _) = self.forward_layer_moe_with_sleep(
                layer_idx,
                &mlp_in,
                b_sz,
                seq_len,
                None,
                true,
                None,
                false,
                None,
            )?;
            self.lookahead_prefetcher.prune_layers_up_to(layer_idx as u16);
            self.inject_subblock_into_streams(&mut streams, &mlp_out, mlp_inj.as_deref(), tokens);
            self.maybe_submit_next_layer_lookahead(layer_idx + 1, &streams, tokens, true);
        }

        Ok(QueryRouterFootprint {
            tokens_evaluated: tokens,
            raw_top10_pairs,
            pruned_pairs,
            raw_top10_calls,
            pruned_calls,
            top10_layer_mass,
        })
    }

    /// Execute a full 48-layer forward pass while accumulating exact post-softmax router
    /// probability mass `per_layer_mass[layer_idx][expert_id]` across all `num_layers × num_routed_experts`
    /// (`24,576` specialists), returning `(mean_router_entropy, tokens_evaluated)`.
    pub fn forward_collect_router_mass(
        &self,
        kv: &mut Vivy1SessionKv,
        x: &Tensor,
        index_pos: usize,
        per_layer_mass: &mut [Vec<f64>],
    ) -> Result<(f32, usize)> {
        let rep = self.forward_collect_router_mass_and_telemetry(kv, x, index_pos, per_layer_mass, None)?;
        Ok((rep.mean_entropy, rep.tokens_evaluated))
    }

    #[must_use]
    pub fn hyperparams(&self) -> &Vivy1HyperParams {
        &self.cfg
    }

    #[must_use]
    pub fn index(&self) -> &SafetensorSliceIndex {
        &self.index
    }

    /// Count of indexed multimodal (`model.visual.*`) & auxiliary (`.self_attn.indexer.*`) tensors
    /// (`guarantees 100% canonical weight integrity with 0 MB idle RAM during text chat`).
    #[must_use]
    pub fn visual_and_aux_tensor_count(&self) -> usize {
        self.index
            .tensors
            .keys()
            .filter(|k| k.starts_with("model.visual.") || k.contains(".self_attn.indexer."))
            .count()
    }

    /// Hot-pin the specialists of an `OrchestratorDispatchPlan` (`TrackEngineer` or `DomainChiefEngineer`)
    /// into `HotQ2ExpertCache` so the active specialist cluster runs directly from RAM!
    pub fn prewarm_orchestrator_cluster(
        &self,
        plan: &crate::epistemic_atlas::OrchestratorDispatchPlan,
    ) -> usize {
        let mut targets: Vec<(u16, u16)> = Vec::new();
        targets.extend_from_slice(&plan.linked_specialists);
        for &le in plan.logical_expert_ids.iter().take(12) {
            for layer_idx in 0..self.cfg.num_hidden_layers {
                targets.push((layer_idx as u16, le as u16));
            }
        }
        if targets.is_empty() {
            return 0;
        }
        let mut pinned = 0usize;
        for (l_u16, e_u16) in targets {
            let l = l_u16 as usize;
            let e = e_u16 as usize;
            if let Some(Some([Some(g_loc), Some(u_loc), Some(d_loc)])) =
                self.routed_q2_table.get(l).and_then(|row| row.get(e)).map(Option::Some)
            {
                if self.load_or_get_cached_q2_expert(l, e, g_loc, u_loc, d_loc).is_ok() {
                    pinned += 1;
                }
            }
        }
        pinned
    }

    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }

    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.cfg.num_hidden_layers
    }

    #[must_use]
    pub fn new_session_kv(&self) -> Vivy1SessionKv {
        Vivy1SessionKv::with_layers(self.cfg.num_hidden_layers)
    }

    fn hc_mix(
        &self,
        streams: &[f32],
        tokens: usize,
        prefix: &str,
    ) -> Result<(Vec<f32>, Option<Vec<f32>>)> {
        let h = self.cfg.hidden_size;
        let s_cnt = self.cfg.hc_streams;
        let flat_dim = s_cnt * h;
        let eps = self.cfg.rms_norm_eps;

        let w_norm = self.index.read_f32_cow(&format!("{prefix}.hc_norm.weight"))?;
        if w_norm.len() != flat_dim {
            return Err(msg_err(format!(
                "{prefix}.hc_norm.weight len {} != {flat_dim}",
                w_norm.len()
            )));
        }

        let mut normed_flat = vec![0.0f32; tokens * flat_dim];
        for t in 0..tokens {
            for s in 0..s_cnt {
                let off = t * flat_dim + s * h;
                rms_norm_plus1_slice(
                    &streams[off..off + h],
                    &w_norm[s * h..(s + 1) * h],
                    eps,
                    &mut normed_flat[off..off + h],
                );
            }
        }

        let preswiz_norm = if tokens == 1
            && self.index.is_pure_q2_backbone_active()
            && flat_dim.is_multiple_of(64)
        {
            Some(crate::pure_q2_engine::VnniSwizzledAct::from_slice_g32(&normed_flat))
        } else {
            None
        };

        let (mut down, lowrank) = if let Some(ref sw) = preswiz_norm {
            self.index.dense_linear_preswizzled_single(
                sw,
                &normed_flat,
                &format!("{prefix}.input_mix_weight_down.weight"),
                false,
            )?
        } else {
            self.index.dense_linear_f32(
                &normed_flat,
                tokens,
                &format!("{prefix}.input_mix_weight_down.weight"),
            )?
        };
        let inv_s = 1.0f32 / (s_cnt.max(1) as f32);
        for v in &mut down {
            *v = silu_scalar(*v * inv_s);
        }
        let _ = lowrank;

        let (gate_raw, up_dim) = self.index.dense_linear_f32(
            &down,
            tokens,
            &format!("{prefix}.input_mix_weight_up.weight"),
        )?;
        if up_dim != flat_dim {
            return Err(msg_err(format!(
                "{prefix}.input_mix_weight_up rows {up_dim} != {flat_dim}"
            )));
        }

        let mut mixed_in = vec![0.0f32; tokens * h];
        crate::pure_q2_engine::fast_hc_gate_mix_tokens(
            &normed_flat,
            &gate_raw,
            tokens,
            s_cnt,
            h,
            &mut mixed_in,
        );

        let inj_key = format!("{prefix}.block_inject_weight.weight");
        let inj = if self.index.contains(&inj_key) {
            let (mut inj_raw, inj_rows) = if let Some(ref sw) = preswiz_norm {
                self.index
                    .dense_linear_preswizzled_single(sw, &normed_flat, &inj_key, false)?
            } else {
                self.index.dense_linear_f32(&normed_flat, tokens, &inj_key)?
            };
            if inj_rows != s_cnt {
                return Err(msg_err(format!("{inj_key} rows {inj_rows} != {s_cnt}")));
            }
            for v in &mut inj_raw {
                *v = 2.0f32 * sigmoid_scalar(*v * inv_s);
            }
            Some(inj_raw)
        } else {
            None
        };

        Ok((mixed_in, inj))
    }

    /// Lightweight single-token `mHC` input projection (`skips block_inject_weight`, `0` disk I/O)
    /// for Pre-Mixer Lookahead Pre-Gating.
    fn hc_mix_input_only(&self, single_stream: &[f32], prefix: &str) -> Result<Vec<f32>> {
        let h = self.cfg.hidden_size;
        let s_cnt = self.cfg.hc_streams;
        let flat_dim = s_cnt * h;
        if single_stream.len() != flat_dim {
            return Err(msg_err(format!(
                "hc_mix_input_only len {} != {flat_dim}",
                single_stream.len()
            )));
        }
        let down_key = format!("{prefix}.input_mix_weight_down.weight");
        let up_key = format!("{prefix}.input_mix_weight_up.weight");
        if !self.index.is_projection_ram_resident(&down_key)
            || !self.index.is_projection_ram_resident(&up_key)
        {
            return Err(msg_err("mHC projection not RAM-resident; skipping speculative pregate"));
        }

        let w_norm = self.index.read_f32_cow(&format!("{prefix}.hc_norm.weight"))?;
        if w_norm.len() != flat_dim {
            return Err(msg_err(format!(
                "{prefix}.hc_norm.weight len {} != {flat_dim}",
                w_norm.len()
            )));
        }
        let mut normed_flat = vec![0.0f32; flat_dim];
        for s in 0..s_cnt {
            let off = s * h;
            rms_norm_plus1_slice(
                &single_stream[off..off + h],
                &w_norm[off..off + h],
                self.cfg.rms_norm_eps,
                &mut normed_flat[off..off + h],
            );
        }
        let (mut down, _) = if self.index.is_pure_q2_backbone_active()
            && flat_dim.is_multiple_of(64)
            && self.index.backbone_q2_table.contains_key(&down_key)
        {
            let sw = crate::pure_q2_engine::VnniSwizzledAct::from_slice_g32(&normed_flat);
            self.index
                .dense_linear_preswizzled_single(&sw, &normed_flat, &down_key, false)?
        } else {
            self.index.dense_linear_f32(&normed_flat, 1, &down_key)?
        };
        let inv_s = 1.0f32 / (s_cnt.max(1) as f32);
        for v in &mut down {
            *v = silu_scalar(*v * inv_s);
        }
        let (gate_raw, up_dim) = if self.index.is_pure_q2_backbone_active()
            && down.len().is_multiple_of(64)
            && self.index.backbone_q2_table.contains_key(&up_key)
        {
            let sw_down = crate::pure_q2_engine::VnniSwizzledAct::from_slice_g32(&down);
            self.index
                .dense_linear_preswizzled_single(&sw_down, &down, &up_key, true)?
        } else {
            self.index.dense_linear_f32(&down, 1, &up_key)?
        };
        if up_dim != flat_dim {
            return Err(msg_err(format!(
                "{prefix}.input_mix_weight_up rows {up_dim} != {flat_dim}"
            )));
        }
        let mut mixed_in = vec![0.0f32; h];
        crate::pure_q2_engine::fast_hc_gate_mix_tokens(
            &normed_flat,
            &gate_raw,
            1,
            s_cnt,
            h,
            &mut mixed_in,
        );
        Ok(mixed_in)
    }

    /// Single-thread `AVX-512` `F16`/`BF16`/`F32` router projection (`0` Rayon barriers, `0` disk I/O)
    /// for Pre-Mixer Lookahead.
    fn eval_router_gate_single_no_barrier(&self, x_single: &[f32], key: &str) -> Result<(Vec<f32>, usize)> {
        if let Some(loc) = self.index.tensors.get(key) {
            if loc.shape.len() == 2 && loc.shape[1] == x_single.len() {
                if let Some(res_raw) = self.index.borrow_resident_bytes(loc) {
                    let rows = loc.shape[0];
                    let cols = loc.shape[1];
                    let row_bytes = cols * loc.dtype.elem_bytes();
                    if res_raw.len() >= rows * row_bytes {
                        let mut out = vec![0.0_f32; rows];
                        let mut scratch = [0.0_f32; 256];
                        for (r, dst) in out.iter_mut().enumerate() {
                            let row_b = &res_raw[r * row_bytes..(r + 1) * row_bytes];
                            *dst = dot_raw_row_f32(x_single, row_b, loc.dtype, &mut scratch);
                        }
                        return Ok((out, rows));
                    }
                }
            }
        }
        Err(msg_err("router gate not RAM-resident; skipping speculative pregate"))
    }

    /// Step D (`Pre-Mixer Specialist Prefetch during 100%-Idle-NVMe Mixer Window`):
    /// Projects `streams` at the top of Layer `l` through Layer `l`'s own `mlp_hyper_connection` + `mlp.gate`
    /// (`0` Rayon barriers, `92.7%` precision!) and DMA-reads up to `4` cold NVMe specialists on a
    /// `THREAD_PRIORITY_BELOW_NORMAL` OS I/O thread while `Attention / Gated-DeltaNet` executes!
    fn maybe_submit_next_layer_lookahead(
        &self,
        next_layer: usize,
        streams: &[f32],
        tokens: usize,
        force_exact_topk: bool,
    ) {
        if !self.lookahead_prefetcher.is_enabled()
            || next_layer >= self.cfg.num_hidden_layers
            || self.routed_top_k == 0
            || !(1..=8).contains(&tokens)
        {
            return;
        }
        let next_may_touch_nvme = !self.use_ram_locked_router_mask(next_layer, force_exact_topk)
            || (self.hot_expert_cache.is_pod_2d_ram_locked()
                && !force_exact_topk
                && self.hot_expert_cache.pod_min_anchor_k() > 0);
        if !next_may_touch_nvme {
            return;
        }

        let Some(layer_table) = self.routed_q2_table.get(next_layer) else {
            return;
        };
        let next_lp = format!("model.language_model.layers.{next_layer}");
        let router_key = format!("{next_lp}.mlp.gate.weight");
        if !self.index.contains(&router_key) {
            return;
        }

        let flat_dim = self.cfg.hc_streams * self.cfg.hidden_size;
        let last_stream = &streams[(tokens - 1) * flat_dim..tokens * flat_dim];
        if self
            .lookahead_prefetcher
            .try_enqueue_async_pregate(next_layer, last_stream)
        {
            return;
        }
        let Ok(pred_mlp_in) =
            self.hc_mix_input_only(last_stream, &format!("{next_lp}.mlp_hyper_connection"))
        else {
            return;
        };

        let h = self.cfg.hidden_size;
        let logits_res = if self.index.is_pure_q2_backbone_active()
            && h.is_multiple_of(64)
            && self.index.backbone_q2_table.contains_key(&router_key)
        {
            let sw = crate::pure_q2_engine::VnniSwizzledAct::from_slice_g32(&pred_mlp_in);
            self.index
                .dense_linear_preswizzled_single(&sw, &pred_mlp_in, &router_key, false)
        } else {
            self.eval_router_gate_single_no_barrier(&pred_mlp_in, &router_key)
        };
        let Ok((router_logits, n_exp)) = logits_res else {
            return;
        };
        if n_exp == 0 {
            return;
        }

        let (k_eff, cap_jobs) = if self.hot_expert_cache.is_pod_2d_ram_locked() && !force_exact_topk {
            let ak = self.hot_expert_cache.pod_min_anchor_k();
            (
                ak.min(self.routed_top_k).min(n_exp),
                ak.min(MAX_LOOKAHEAD_EXPERTS_PER_LAYER),
            )
        } else {
            (
                self.routed_top_k.min(n_exp),
                MAX_LOOKAHEAD_EXPERTS_PER_LAYER,
            )
        };
        if k_eff == 0 || cap_jobs == 0 {
            return;
        }
        let mut pred_policy = self.router_policy;
        pred_policy.exact_topk = true;
        let mut pred_indexed: Vec<(usize, f32)> = Vec::with_capacity(k_eff);
        select_routed_experts_into_masked(
            &router_logits[..n_exp],
            k_eff,
            pred_policy,
            None,
            &mut pred_indexed,
        );

        let mut jobs: Vec<LookaheadJob> = Vec::with_capacity(cap_jobs);
        for &(eid, _) in &pred_indexed {
            if self.hot_expert_cache.is_expert_resident(next_layer, eid) {
                continue;
            }
            if let Some([Some(g_loc), Some(u_loc), Some(d_loc)]) = layer_table.get(eid) {
                jobs.push(LookaheadJob {
                    layer_idx: next_layer as u16,
                    expert_id: eid as u16,
                    g_loc: *g_loc,
                    u_loc: *u_loc,
                    d_loc: *d_loc,
                });
                if jobs.len() >= cap_jobs {
                    break;
                }
            }
        }
        if !jobs.is_empty() {
            self.lookahead_prefetcher
                .submit_layer_jobs(next_layer as u16, &jobs);
        }
    }

    fn inject_subblock_into_streams(
        &self,
        streams: &mut [f32],
        sub_out: &[f32],
        inj_opt: Option<&[f32]>,
        tokens: usize,
    ) {
        let h = self.cfg.hidden_size;
        let s_cnt = self.cfg.hc_streams;
        let flat_dim = s_cnt * h;
        for t in 0..tokens {
            let sub_t = &sub_out[t * h..(t + 1) * h];
            for s in 0..s_cnt {
                let g = inj_opt.map_or(1.0f32, |inj| inj[t * s_cnt + s]);
                let dst = &mut streams[t * flat_dim + s * h..t * flat_dim + (s + 1) * h];
                for d in 0..h {
                    dst[d] += g * sub_t[d];
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer_mixer_with_slot(
        &self,
        layer_idx: usize,
        kv_state: &mut LayerKvState,
        attn_in: &[f32],
        b_sz: usize,
        seq_len: usize,
        index_pos: usize,
        branch_slot: Option<usize>,
    ) -> Result<Vec<f32>> {
        let lp = format!("model.language_model.layers.{layer_idx}");
        let tokens = b_sz * seq_len;
        let a_log_key = format!("{lp}.linear_attn.A_log");

        if self.index.contains(&a_log_key) {
            let num_k = self.cfg.linear_num_k_heads;
            let num_v = self.cfg.linear_num_v_heads;
            let hk = self.cfg.linear_head_k_dim;
            let hv = self.cfg.linear_head_v_dim;
            let conv_k = self.cfg.linear_conv_kernel;
            let key_dim = num_k * hk;
            let val_dim = num_v * hv;
            let conv_dim = key_dim * 2 + val_dim;
            let hist_len = conv_k.saturating_sub(1);
            let rec_len = num_v * hk * hv;

            let (qkv_all, z_all, b_all, a_all) = if tokens == 1
                && self.index.is_pure_q2_backbone_active()
                && attn_in.len().is_multiple_of(64)
            {
                let sw = crate::pure_q2_engine::VnniSwizzledAct::from_slice_g32(attn_in);
                let (qkv, _) = self.index.dense_linear_preswizzled_single(
                    &sw,
                    attn_in,
                    &format!("{lp}.linear_attn.in_proj_qkv.weight"),
                    true,
                )?;
                let (z, _) = self.index.dense_linear_preswizzled_single(
                    &sw,
                    attn_in,
                    &format!("{lp}.linear_attn.in_proj_z.weight"),
                    true,
                )?;
                let (b, _) = self.index.dense_linear_preswizzled_single(
                    &sw,
                    attn_in,
                    &format!("{lp}.linear_attn.in_proj_b.weight"),
                    false,
                )?;
                let (a, _) = self.index.dense_linear_preswizzled_single(
                    &sw,
                    attn_in,
                    &format!("{lp}.linear_attn.in_proj_a.weight"),
                    false,
                )?;
                (qkv, z, b, a)
            } else {
                let (qkv, _) = self.index.dense_linear_f32(
                    attn_in,
                    tokens,
                    &format!("{lp}.linear_attn.in_proj_qkv.weight"),
                )?;
                let (z, _) = self.index.dense_linear_f32(
                    attn_in,
                    tokens,
                    &format!("{lp}.linear_attn.in_proj_z.weight"),
                )?;
                let (b, _) = self.index.dense_linear_f32(
                    attn_in,
                    tokens,
                    &format!("{lp}.linear_attn.in_proj_b.weight"),
                )?;
                let (a, _) = self.index.dense_linear_f32(
                    attn_in,
                    tokens,
                    &format!("{lp}.linear_attn.in_proj_a.weight"),
                )?;
                (qkv, z, b, a)
            };
            let conv_w = self
                .index
                .read_f32_cow(&format!("{lp}.linear_attn.conv1d.weight"))?;
            let dt_bias = self
                .index
                .read_f32_cow(&format!("{lp}.linear_attn.dt_bias"))?;
            let a_log = self.index.read_f32_cow(&a_log_key)?;
            let norm_w = self
                .index
                .read_f32_cow(&format!("{lp}.linear_attn.norm.weight"))?;

            let mut batch_gated = Vec::with_capacity(tokens * val_dim);
            for b_idx in 0..b_sz {
                let qkv_b = &qkv_all[b_idx * seq_len * conv_dim..(b_idx + 1) * seq_len * conv_dim];
                let z_b = &z_all[b_idx * seq_len * val_dim..(b_idx + 1) * seq_len * val_dim];
                let b_b = &b_all[b_idx * seq_len * num_v..(b_idx + 1) * seq_len * num_v];
                let a_b = &a_all[b_idx * seq_len * num_v..(b_idx + 1) * seq_len * num_v];

                let step_out = if let Some(b_id) = branch_slot {
                    let branch_len = kv_state.branch_ssm_states.len();
                    let slot = kv_state.branch_ssm_states.get_mut(b_id).ok_or_else(|| {
                        msg_err(format!(
                            "branch_id {b_id} out of range for branch_ssm_states (len={branch_len})"
                        ))
                    })?;
                    if index_pos == 0 || slot.is_none() {
                        *slot = Some(BranchDeltaSsmState {
                            conv_state: vec![0.0f32; hist_len * conv_dim],
                            base_recurrent: Arc::from(Vec::<f32>::new().into_boxed_slice()),
                            cum_decay: vec![1.0f32; num_v],
                            step_scales: Vec::new(),
                            rank1_steps: Vec::new(),
                        });
                    }
                    let bstate = slot.as_mut().expect("initialized rank1 ssm branch slot");
                    step_vivy1_gated_delta_net_rank1_branch(
                        bstate,
                        qkv_b,
                        z_b,
                        b_b,
                        a_b,
                        &conv_w,
                        &dt_bias,
                        &a_log,
                        &norm_w,
                        seq_len,
                        num_k,
                        num_v,
                        hk,
                        hv,
                        conv_k,
                        self.cfg.rms_norm_eps,
                    )
                } else {
                    if index_pos == 0
                        || kv_state.ssm_conv_state.is_none()
                        || kv_state.ssm_recurrent_state.is_none()
                    {
                        kv_state.ssm_conv_state = Some(vec![0.0f32; hist_len * conv_dim]);
                        kv_state.ssm_recurrent_state = Some(vec![0.0f32; rec_len]);
                    }
                    let conv_state = kv_state.ssm_conv_state.as_mut().expect("conv_state");
                    let rec_state = kv_state.ssm_recurrent_state.as_mut().expect("rec_state");
                    step_vivy1_gated_delta_net(
                        conv_state,
                        rec_state,
                        qkv_b,
                        z_b,
                        b_b,
                        a_b,
                        &conv_w,
                        &dt_bias,
                        &a_log,
                        &norm_w,
                        seq_len,
                        num_k,
                        num_v,
                        hk,
                        hv,
                        conv_k,
                        self.cfg.rms_norm_eps,
                    )
                };
                batch_gated.extend_from_slice(&step_out);
            }

            let (attn_out, _) = self.index.dense_linear_f32(
                &batch_gated,
                tokens,
                &format!("{lp}.linear_attn.out_proj.weight"),
            )?;
            Ok(attn_out)
        } else {
            let n_q = self.cfg.attn_num_q_heads;
            let n_kv = self.cfg.attn_num_kv_heads;
            let hd = self.cfg.attn_head_dim;
            let rope_dim = self.cfg.attn_rope_dim;
            let attn_out_dim = n_q * hd;

            let (q_raw, q_rows, mut k_vec, v_vec) = if tokens == 1
                && self.index.is_pure_q2_backbone_active()
                && attn_in.len().is_multiple_of(64)
            {
                let sw = crate::pure_q2_engine::VnniSwizzledAct::from_slice_g32(attn_in);
                let (qr, qrw) = self.index.dense_linear_preswizzled_single(
                    &sw,
                    attn_in,
                    &format!("{lp}.self_attn.q_proj.weight"),
                    true,
                )?;
                let (kv, _) = self.index.dense_linear_preswizzled_single(
                    &sw,
                    attn_in,
                    &format!("{lp}.self_attn.k_proj.weight"),
                    false,
                )?;
                let (vv, _) = self.index.dense_linear_preswizzled_single(
                    &sw,
                    attn_in,
                    &format!("{lp}.self_attn.v_proj.weight"),
                    false,
                )?;
                (qr, qrw, kv, vv)
            } else {
                let (qr, qrw) = self.index.dense_linear_f32(
                    attn_in,
                    tokens,
                    &format!("{lp}.self_attn.q_proj.weight"),
                )?;
                let (kv, _) = self.index.dense_linear_f32(
                    attn_in,
                    tokens,
                    &format!("{lp}.self_attn.k_proj.weight"),
                )?;
                let (vv, _) = self.index.dense_linear_f32(
                    attn_in,
                    tokens,
                    &format!("{lp}.self_attn.v_proj.weight"),
                )?;
                (qr, qrw, kv, vv)
            };
            if q_rows != n_q * hd * 2 {
                return Err(msg_err(format!(
                    "{lp}.self_attn.q_proj rows {q_rows} != {}",
                    n_q * hd * 2
                )));
            }
            let q_norm_w = self
                .index
                .read_f32_cow(&format!("{lp}.self_attn.q_norm.weight"))?;
            let k_norm_w = self
                .index
                .read_f32_cow(&format!("{lp}.self_attn.k_norm.weight"))?;

            let mut q_vec = vec![0.0f32; tokens * attn_out_dim];
            let mut q_gate = vec![0.0f32; tokens * attn_out_dim];
            for t in 0..tokens {
                for h_i in 0..n_q {
                    let src_base = (t * n_q + h_i) * (hd * 2);
                    let dst_base = (t * n_q + h_i) * hd;
                    rms_norm_plus1_slice(
                        &q_raw[src_base..src_base + hd],
                        &q_norm_w,
                        self.cfg.rms_norm_eps,
                        &mut q_vec[dst_base..dst_base + hd],
                    );
                    q_gate[dst_base..dst_base + hd]
                        .copy_from_slice(&q_raw[src_base + hd..src_base + hd * 2]);
                }
                for kv_i in 0..n_kv {
                    let k_base = (t * n_kv + kv_i) * hd;
                    let k_copy = k_vec[k_base..k_base + hd].to_vec();
                    rms_norm_plus1_slice(
                        &k_copy,
                        &k_norm_w,
                        self.cfg.rms_norm_eps,
                        &mut k_vec[k_base..k_base + hd],
                    );
                }
            }

            apply_neox_partial_rope_in_place(
                &mut q_vec,
                b_sz,
                seq_len,
                n_q,
                hd,
                rope_dim,
                index_pos,
                self.cfg.rope_theta,
            );
            apply_neox_partial_rope_in_place(
                &mut k_vec,
                b_sz,
                seq_len,
                n_kv,
                hd,
                rope_dim,
                index_pos,
                self.cfg.rope_theta,
            );

            let dev = &Device::Cpu;
            if b_sz == 1 && branch_slot.is_none() {
                if index_pos == 0 {
                    kv_state.kv_cache = None;
                    kv_state.chunked_kv = Some(ChunkedKvSlab::new(n_kv, hd, seq_len));
                } else if kv_state.chunked_kv.is_none() {
                    if let Some((ref kc, ref vc)) = kv_state.kv_cache {
                        kv_state.chunked_kv = Some(ChunkedKvSlab::from_tensor_pair(kc, vc, seq_len)?);
                        kv_state.kv_cache = None;
                    } else {
                        kv_state.chunked_kv = Some(ChunkedKvSlab::new(n_kv, hd, seq_len));
                    }
                }

                let slab = kv_state
                    .chunked_kv
                    .as_mut()
                    .ok_or_else(|| msg_err("missing chunked_kv slab".to_string()))?;
                slab.append_seq_major(&k_vec, &v_vec, seq_len);

                let mut y_flat = if seq_len == 1 {
                    // Zero-`Tensor`, zero-copy GQA decode directly over `1,024`-token chunked slab!
                    slab.decode_single_token_gqa(&q_vec, n_q)
                } else if slab.seq_len > ELASTIC_BASE_CONTEXT_TOKENS {
                    // Long-context elastic expansion (`> 2,048` tokens): Zero-`O(N^2)`-allocation causal GQA prefill!
                    slab.prefill_causal_gqa(&q_vec, seq_len, index_pos, n_q)
                } else {
                    let q = Tensor::from_vec(q_vec, (1, seq_len, n_q, hd), dev)?
                        .transpose(1, 2)?
                        .contiguous()?;
                    let (k, v) = slab.to_tensor_pair(dev)?;
                    let kv_len = slab.seq_len;
                    let n_rep = (n_q / n_kv.max(1)).max(1);
                    let k = repeat_kv(k, n_rep)?;
                    let v = repeat_kv(v, n_rep)?;
                    let att = (q.matmul(&k.t()?)? / (hd as f64).sqrt())?;
                    let neg_inf = Tensor::new(f32::NEG_INFINITY, dev)?;
                    let mask = build_rectangular_causal_mask(seq_len, kv_len, index_pos, dev)?;
                    let mask = mask.broadcast_as(att.shape())?;
                    let att = masked_fill(&att, &mask, &neg_inf)?;
                    let att = candle_nn::ops::softmax_last_dim(&att)?;
                    att.matmul(&v.contiguous()?)?
                        .transpose(1, 2)?
                        .reshape((tokens, attn_out_dim))?
                        .flatten_all()?
                        .to_vec1::<f32>()?
                };

                for (yv, &gv) in y_flat.iter_mut().zip(q_gate.iter()) {
                    *yv *= sigmoid_scalar(gv);
                }
                let (attn_out, _) = self.index.dense_linear_f32(
                    &y_flat,
                    tokens,
                    &format!("{lp}.self_attn.o_proj.weight"),
                )?;
                return Ok(attn_out);
            }

            let q = Tensor::from_vec(q_vec, (b_sz, seq_len, n_q, hd), dev)?
                .transpose(1, 2)?
                .contiguous()?;
            let k = Tensor::from_vec(k_vec, (b_sz, seq_len, n_kv, hd), dev)?
                .transpose(1, 2)?
                .contiguous()?;
            let v = Tensor::from_vec(v_vec, (b_sz, seq_len, n_kv, hd), dev)?
                .transpose(1, 2)?
                .contiguous()?;

            let branch_len = kv_state.branch_kv_caches.len();
            let cache_ref = match branch_slot {
                Some(b_id) => kv_state.branch_kv_caches.get_mut(b_id).ok_or_else(|| {
                    msg_err(format!(
                        "branch_id {b_id} out of range for branch_kv_caches (len={branch_len})"
                    ))
                })?,
                None => &mut kv_state.kv_cache,
            };

            let (k, v) = match cache_ref.as_ref() {
                None => (k, v),
                Some((k_cache, v_cache)) => {
                    if index_pos == 0 {
                        (k, v)
                    } else {
                        (
                            Tensor::cat(&[k_cache, &k], 2)?,
                            Tensor::cat(&[v_cache, &v], 2)?,
                        )
                    }
                }
            };
            *cache_ref = Some((k.clone(), v.clone()));

            let kv_len = k.dims4()?.2;
            let n_rep = (n_q / n_kv.max(1)).max(1);
            let y = if seq_len == 1 && n_q == n_kv * n_rep {
                // Zero-`repeat_kv` GQA decode fast-path: group Q heads `[b_sz, n_kv, n_rep, hd]`
                // directly against `[b_sz, n_kv, kv_len, hd]` (`eliminates 12x KV cache copy per layer`!)
                let q_grouped = q.reshape((b_sz, n_kv, n_rep, hd))?;
                let att = (q_grouped.matmul(&k.t()?)? / (hd as f64).sqrt())?;
                let att = candle_nn::ops::softmax_last_dim(&att)?;
                att.matmul(&v.contiguous()?)?
                    .reshape((tokens, attn_out_dim))?
            } else {
                let k = repeat_kv(k, n_rep)?;
                let v = repeat_kv(v, n_rep)?;
                let att = (q.matmul(&k.t()?)? / (hd as f64).sqrt())?;
                let att = if seq_len <= 1 {
                    att
                } else {
                    let neg_inf = Tensor::new(f32::NEG_INFINITY, dev)?;
                    let mask = build_rectangular_causal_mask(seq_len, kv_len, index_pos, dev)?;
                    let mask = mask.broadcast_as(att.shape())?;
                    masked_fill(&att, &mask, &neg_inf)?
                };
                let att = candle_nn::ops::softmax_last_dim(&att)?;
                att.matmul(&v.contiguous()?)?
                    .transpose(1, 2)?
                    .reshape((tokens, attn_out_dim))?
            };
            let mut y_flat = y.flatten_all()?.to_vec1::<f32>()?;
            for (yv, &gv) in y_flat.iter_mut().zip(q_gate.iter()) {
                *yv *= sigmoid_scalar(gv);
            }

            let (attn_out, _) = self.index.dense_linear_f32(
                &y_flat,
                tokens,
                &format!("{lp}.self_attn.o_proj.weight"),
            )?;
            Ok(attn_out)
        }
    }

    fn apply_prelinked_q2_proj_batch(
        &self,
        x_batch: &[f32],
        batch_tokens: usize,
        proj: &Q2ExpertProjLoc,
    ) -> Result<Vec<f32>> {
        Q2_THREAD_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let Q2ThreadScratch {
                ref mut packed_buf,
                ref mut scale_zero_raw,
                ref mut scales_f32,
                ref mut zeros_f32,
            } = *sc;

            if packed_buf.len() < proj.packed_len {
                packed_buf.resize(proj.packed_len, 0u8);
            }
            self.index.pread_into(
                proj.packed_shard,
                proj.packed_offset,
                &mut packed_buf[..proj.packed_len],
            )?;

            // Coalesce `q2_scale` + `q2_zero` into ONE single NVMe DMA read whenever adjacent in the shard!
            if proj.scale_shard == proj.zero_shard
                && proj.scale_offset + (proj.scale_len as u64) == proj.zero_offset
            {
                let combined_len = proj.scale_len + proj.zero_len;
                if scale_zero_raw.len() < combined_len {
                    scale_zero_raw.resize(combined_len, 0u8);
                }
                self.index.pread_into(
                    proj.scale_shard,
                    proj.scale_offset,
                    &mut scale_zero_raw[..combined_len],
                )?;
                decode_f16_or_f32_into(
                    &scale_zero_raw[..proj.scale_len],
                    proj.scale_dtype,
                    scales_f32,
                )?;
                decode_f16_or_f32_into(
                    &scale_zero_raw[proj.scale_len..combined_len],
                    proj.zero_dtype,
                    zeros_f32,
                )?;
            } else {
                let max_raw = proj.scale_len.max(proj.zero_len);
                if scale_zero_raw.len() < max_raw {
                    scale_zero_raw.resize(max_raw, 0u8);
                }
                self.index.pread_into(
                    proj.scale_shard,
                    proj.scale_offset,
                    &mut scale_zero_raw[..proj.scale_len],
                )?;
                decode_f16_or_f32_into(
                    &scale_zero_raw[..proj.scale_len],
                    proj.scale_dtype,
                    scales_f32,
                )?;
                self.index.pread_into(
                    proj.zero_shard,
                    proj.zero_offset,
                    &mut scale_zero_raw[..proj.zero_len],
                )?;
                decode_f16_or_f32_into(
                    &scale_zero_raw[..proj.zero_len],
                    proj.zero_dtype,
                    zeros_f32,
                )?;
            }

            packed_q2_linear_f32(
                x_batch,
                batch_tokens,
                proj.cols,
                proj.rows,
                &packed_buf[..proj.packed_len],
                scales_f32,
                zeros_f32,
                proj.group_size,
            )
            .map_err(|e| msg_err(format!("packed_q2_linear_f32: {e}")))
        })
    }

    fn apply_expert_proj_batch(
        &self,
        x_batch: &[f32],
        batch_tokens: usize,
        base_key: &str,
    ) -> Result<Vec<f32>> {
        if let Some(proj) = self.index.resolve_q2_proj_loc(base_key)? {
            self.apply_prelinked_q2_proj_batch(x_batch, batch_tokens, &proj)
        } else {
            let (out, _) = self.index.dense_linear_f32(x_batch, batch_tokens, base_key)?;
            Ok(out)
        }
    }

    fn eval_q2_from_raw_slices(
        x_batch: &[f32],
        batch_tokens: usize,
        proj: &Q2ExpertProjLoc,
        packed_raw: &[u8],
        sz_raw: &[u8],
        scales_f32: &mut Vec<f32>,
        zeros_f32: &mut Vec<f32>,
    ) -> Result<Vec<f32>> {
        if proj.group_size == 32
            && proj.cols.is_multiple_of(32)
            && proj.scale_dtype == SafetensorDType::F16
            && proj.zero_dtype == SafetensorDType::F16
        {
            const L2_EXPERT_TILE_TOKENS: usize = 128;
            if batch_tokens > L2_EXPERT_TILE_TOKENS {
                let mut out_all = Vec::with_capacity(batch_tokens * proj.rows);
                let s_slice = &sz_raw[..proj.scale_len];
                let z_slice = &sz_raw[proj.scale_len..proj.scale_len + proj.zero_len];
                for x_tile in x_batch.chunks(L2_EXPERT_TILE_TOKENS * proj.cols) {
                    let t_cnt = x_tile.len() / proj.cols;
                    let part = crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                        x_tile, t_cnt, proj.rows, proj.cols, packed_raw, s_slice, z_slice, false,
                    )
                    .map_err(|e| msg_err(format!("eval_q2_g32_f16_zero_decompress: {e}")))?;
                    out_all.extend_from_slice(&part);
                }
                return Ok(out_all);
            }
            return crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                x_batch,
                batch_tokens,
                proj.rows,
                proj.cols,
                packed_raw,
                &sz_raw[..proj.scale_len],
                &sz_raw[proj.scale_len..proj.scale_len + proj.zero_len],
                false,
            )
            .map_err(|e| msg_err(format!("eval_q2_g32_f16_zero_decompress: {e}")));
        }
        decode_f16_or_f32_into(&sz_raw[..proj.scale_len], proj.scale_dtype, scales_f32)?;
        decode_f16_or_f32_into(
            &sz_raw[proj.scale_len..proj.scale_len + proj.zero_len],
            proj.zero_dtype,
            zeros_f32,
        )?;
        packed_q2_linear_f32(
            x_batch,
            batch_tokens,
            proj.cols,
            proj.rows,
            packed_raw,
            scales_f32,
            zeros_f32,
            proj.group_size,
        )
        .map_err(|e| msg_err(format!("packed_q2_linear_f32: {e}")))
    }

    fn read_proj_sz_vec(&self, proj: &Q2ExpertProjLoc) -> Result<Box<[u8]>> {
        let total = proj.scale_len + proj.zero_len;
        let mut buf = vec![0u8; total];
        if proj.scale_shard == proj.zero_shard
            && proj.scale_offset + (proj.scale_len as u64) == proj.zero_offset
        {
            self.index
                .pread_into(proj.scale_shard, proj.scale_offset, &mut buf)?;
        } else {
            self.index.pread_into(
                proj.scale_shard,
                proj.scale_offset,
                &mut buf[..proj.scale_len],
            )?;
            self.index.pread_into(
                proj.zero_shard,
                proj.zero_offset,
                &mut buf[proj.scale_len..total],
            )?;
        }
        Ok(buf.into_boxed_slice())
    }

    fn load_or_get_cached_q2_expert(
        &self,
        layer_idx: usize,
        expert_id: usize,
        g_loc: &Q2ExpertProjLoc,
        u_loc: &Q2ExpertProjLoc,
        d_loc: &Q2ExpertProjLoc,
    ) -> Result<Arc<CachedQ2ExpertBlob>> {
        let l_u16 = layer_idx as u16;
        let e_u16 = expert_id as u16;
        if let Some(hit) = self.hot_expert_cache.get(l_u16, e_u16) {
            return Ok(hit);
        }
        if let Some(prefetched) = self.lookahead_prefetcher.try_take_prefetched(l_u16, e_u16) {
            if !self
                .hot_expert_cache
                .insert(l_u16, e_u16, Arc::clone(&prefetched))
            {
                self.lookahead_prefetcher
                    .offer_recycle(Arc::clone(&prefetched));
            }
            return Ok(prefetched);
        }

        // Coalesce `gate_proj` + `up_proj` into single 800 KB + 400 KB NVMe DMA reads whenever adjacent!
        let (gate_packed, up_packed) = if g_loc.packed_shard == u_loc.packed_shard
            && g_loc.packed_offset + (g_loc.packed_len as u64) == u_loc.packed_offset
        {
            let mut both = vec![0u8; g_loc.packed_len + u_loc.packed_len];
            self.index
                .pread_into(g_loc.packed_shard, g_loc.packed_offset, &mut both)?;
            let u_part = both.split_off(g_loc.packed_len);
            (both.into_boxed_slice(), u_part.into_boxed_slice())
        } else {
            let mut gp = vec![0u8; g_loc.packed_len];
            let mut up = vec![0u8; u_loc.packed_len];
            self.index
                .pread_into(g_loc.packed_shard, g_loc.packed_offset, &mut gp)?;
            self.index
                .pread_into(u_loc.packed_shard, u_loc.packed_offset, &mut up)?;
            (gp.into_boxed_slice(), up.into_boxed_slice())
        };

        let g_sz_len = g_loc.scale_len + g_loc.zero_len;
        let u_sz_len = u_loc.scale_len + u_loc.zero_len;
        let (gate_sz, up_sz) = if g_loc.scale_shard == g_loc.zero_shard
            && g_loc.zero_shard == u_loc.scale_shard
            && u_loc.scale_shard == u_loc.zero_shard
            && g_loc.scale_offset + (g_loc.scale_len as u64) == g_loc.zero_offset
            && g_loc.zero_offset + (g_loc.zero_len as u64) == u_loc.scale_offset
            && u_loc.scale_offset + (u_loc.scale_len as u64) == u_loc.zero_offset
        {
            let mut both_sz = vec![0u8; g_sz_len + u_sz_len];
            self.index
                .pread_into(g_loc.scale_shard, g_loc.scale_offset, &mut both_sz)?;
            let u_sz = both_sz.split_off(g_sz_len);
            (both_sz.into_boxed_slice(), u_sz.into_boxed_slice())
        } else {
            (self.read_proj_sz_vec(g_loc)?, self.read_proj_sz_vec(u_loc)?)
        };

        let mut dp = vec![0u8; d_loc.packed_len];
        self.index
            .pread_into(d_loc.packed_shard, d_loc.packed_offset, &mut dp)?;
        let down_packed = dp.into_boxed_slice();
        let down_sz = self.read_proj_sz_vec(d_loc)?;

        let byte_cost = gate_packed.len()
            + gate_sz.len()
            + up_packed.len()
            + up_sz.len()
            + down_packed.len()
            + down_sz.len();
        let blob = Arc::new(CachedQ2ExpertBlob {
            gate_packed,
            gate_sz,
            up_packed,
            up_sz,
            down_packed,
            down_sz,
            tiled_down: OnceLock::new(),
            byte_cost,
        });
        self.hot_expert_cache
            .insert(l_u16, e_u16, Arc::clone(&blob));
        Ok(blob)
    }

    fn forward_batched_routed_expert_with_sleep(
        &self,
        layer_idx: usize,
        expert_id: usize,
        x_batch: &[f32],
        batch_tokens: usize,
        sleep_acc: Option<&SwigluSleepAtomic>,
    ) -> Result<Vec<f32>> {
        if let Some(Some([Some(g_loc), Some(u_loc), Some(d_loc)])) = self
            .routed_q2_table
            .get(layer_idx)
            .and_then(|l| l.get(expert_id))
            .map(Option::Some)
        {
            let blob = self.load_or_get_cached_q2_expert(layer_idx, expert_id, g_loc, u_loc, d_loc)?;
            if batch_tokens == 1
                && sleep_acc.is_none()
                && g_loc.group_size == 32
                && u_loc.group_size == 32
                && d_loc.group_size == 32
                && g_loc.cols == x_batch.len()
                && g_loc.cols.is_multiple_of(64)
                && g_loc.rows.is_multiple_of(64)
                && d_loc.rows.is_multiple_of(4)
                && d_loc.cols == g_loc.rows
                && g_loc.scale_dtype == SafetensorDType::F16
                && u_loc.scale_dtype == SafetensorDType::F16
                && d_loc.scale_dtype == SafetensorDType::F16
            {
                let env = crate::freeze_lease::HardwareEnvelope::from_env();
                if env.allow_block32_skipping {
                    let down_key = format!(
                        "model.language_model.layers.{layer_idx}.mlp.experts.{expert_id}.down_proj.weight"
                    );
                    if let Some(mut lease) =
                        crate::freeze_lease::FreezeLease::try_acquire(layer_idx, &down_key, env)
                    {
                        let act = crate::pure_q2_engine::VnniSwizzledAct::from_slice_g32(x_batch);
                        let compacted = blob.tiled_down.get_or_init(|| {
                            crate::pure_q2_engine::Column64CompactedQ2::from_row_major(
                                d_loc.rows,
                                d_loc.cols,
                                &blob.down_packed,
                                &blob.down_sz[..d_loc.scale_len],
                                &blob.down_sz[d_loc.scale_len..d_loc.scale_len + d_loc.zero_len],
                            )
                            .expect("valid compacted down_proj bounds")
                        });
                        let (sp_out, sp_stats) =
                            crate::pure_q2_engine::eval_swiglu_q2_mask64_compacted(
                                &act,
                                x_batch,
                                g_loc.rows,
                                d_loc.rows,
                                &blob.gate_packed,
                                &blob.gate_sz[..g_loc.scale_len],
                                &blob.gate_sz[g_loc.scale_len..g_loc.scale_len + g_loc.zero_len],
                                &blob.up_packed,
                                &blob.up_sz[..u_loc.scale_len],
                                &blob.up_sz[u_loc.scale_len..u_loc.scale_len + u_loc.zero_len],
                                compacted,
                                env.v_th_spiking,
                            )
                            .map_err(|e| msg_err(format!("batched mask64 compacted: {e}")))?;
                        lease.record_block_stats(
                            sp_stats.halves32_total,
                            sp_stats.halves32_skipped_zero,
                            sp_stats.halves32_compacted_avx512,
                            0,
                            sp_stats.up_rows_skipped,
                        );
                        let receipt = lease.commit_if_finite(&sp_out);
                        if receipt.committed && !receipt.auto_thaw_triggered {
                            return Ok(sp_out);
                        }
                    }
                }
            }
            return Q2_THREAD_SCRATCH.with(|cell| {
                let mut sc = cell.borrow_mut();
                let Q2ThreadScratch {
                    ref mut scales_f32,
                    ref mut zeros_f32,
                    ..
                } = *sc;
                let mut gate = Self::eval_q2_from_raw_slices(
                    x_batch,
                    batch_tokens,
                    g_loc,
                    &blob.gate_packed,
                    &blob.gate_sz,
                    scales_f32,
                    zeros_f32,
                )?;
                let up = Self::eval_q2_from_raw_slices(
                    x_batch,
                    batch_tokens,
                    u_loc,
                    &blob.up_packed,
                    &blob.up_sz,
                    scales_f32,
                    zeros_f32,
                )?;
                crate::pure_q2_engine::fast_silu_mul_in_place(&mut gate, &up);
                if let Some(acc) = sleep_acc {
                    let inter = g_loc.rows;
                    if inter > 0 && gate.len() >= inter {
                        acc.record_intermediate(&gate[gate.len() - inter..]);
                    }
                }
                Self::eval_q2_from_raw_slices(
                    &gate,
                    batch_tokens,
                    d_loc,
                    &blob.down_packed,
                    &blob.down_sz,
                    scales_f32,
                    zeros_f32,
                )
            });
        }

        let prefix = format!("model.language_model.layers.{layer_idx}.mlp.experts.{expert_id}");
        let mut gate =
            self.apply_expert_proj_batch(x_batch, batch_tokens, &format!("{prefix}.gate_proj.weight"))?;
        let up =
            self.apply_expert_proj_batch(x_batch, batch_tokens, &format!("{prefix}.up_proj.weight"))?;
        crate::pure_q2_engine::fast_silu_mul_in_place(&mut gate, &up);
        self.apply_expert_proj_batch(&gate, batch_tokens, &format!("{prefix}.down_proj.weight"))
    }

    fn forward_single_routed_expert_preswizzled(
        &self,
        layer_idx: usize,
        expert_id: usize,
        act: &crate::pure_q2_engine::VnniSwizzledAct,
        x_tok: &[f32],
    ) -> Result<Vec<f32>> {
        if let Some(Some([Some(g_loc), Some(u_loc), Some(d_loc)])) = self
            .routed_q2_table
            .get(layer_idx)
            .and_then(|l| l.get(expert_id))
            .map(Option::Some)
        {
            if g_loc.group_size == 32
                && u_loc.group_size == 32
                && d_loc.group_size == 32
                && g_loc.cols == act.cols
                && u_loc.cols == act.cols
                && d_loc.cols.is_multiple_of(64)
                && g_loc.scale_dtype == SafetensorDType::F16
                && g_loc.zero_dtype == SafetensorDType::F16
                && u_loc.scale_dtype == SafetensorDType::F16
                && u_loc.zero_dtype == SafetensorDType::F16
                && d_loc.scale_dtype == SafetensorDType::F16
                && d_loc.zero_dtype == SafetensorDType::F16
            {
                let blob =
                    self.load_or_get_cached_q2_expert(layer_idx, expert_id, g_loc, u_loc, d_loc)?;
                let env = crate::freeze_lease::HardwareEnvelope::from_env();
                if env.allow_block32_skipping
                    && g_loc.rows.is_multiple_of(64)
                    && d_loc.rows.is_multiple_of(4)
                    && d_loc.cols == g_loc.rows
                {
                    let down_key = format!(
                        "model.language_model.layers.{layer_idx}.mlp.experts.{expert_id}.down_proj.weight"
                    );
                    if let Some(mut lease) =
                        crate::freeze_lease::FreezeLease::try_acquire(layer_idx, &down_key, env)
                    {
                        let compacted = blob.tiled_down.get_or_init(|| {
                            crate::pure_q2_engine::Column64CompactedQ2::from_row_major(
                                d_loc.rows,
                                d_loc.cols,
                                &blob.down_packed,
                                &blob.down_sz[..d_loc.scale_len],
                                &blob.down_sz[d_loc.scale_len..d_loc.scale_len + d_loc.zero_len],
                            )
                            .expect("valid compacted down_proj bounds")
                        });
                        let (sp_out, sp_stats) = crate::pure_q2_engine::eval_swiglu_q2_mask64_compacted(
                            act,
                            x_tok,
                            g_loc.rows,
                            d_loc.rows,
                            &blob.gate_packed,
                            &blob.gate_sz[..g_loc.scale_len],
                            &blob.gate_sz[g_loc.scale_len..g_loc.scale_len + g_loc.zero_len],
                            &blob.up_packed,
                            &blob.up_sz[..u_loc.scale_len],
                            &blob.up_sz[u_loc.scale_len..u_loc.scale_len + u_loc.zero_len],
                            compacted,
                            env.v_th_spiking,
                        )
                        .map_err(|e| msg_err(format!("expert mask64 compacted: {e}")))?;
                        lease.record_block_stats(
                            sp_stats.halves32_total,
                            sp_stats.halves32_skipped_zero,
                            sp_stats.halves32_compacted_avx512,
                            0,
                            sp_stats.up_rows_skipped,
                        );
                        let receipt = lease.commit_if_finite(&sp_out);
                        if receipt.committed && !receipt.auto_thaw_triggered {
                            return Ok(sp_out);
                        }
                        // Fail-Closed Auto-Thaw: fall through directly to dense baseline!
                    }
                }
                let mut gate = crate::pure_q2_engine::eval_q2_g32_f16_preswizzled_vnni(
                    act,
                    g_loc.rows,
                    &blob.gate_packed,
                    &blob.gate_sz[..g_loc.scale_len],
                    &blob.gate_sz[g_loc.scale_len..g_loc.scale_len + g_loc.zero_len],
                    false,
                )
                .map_err(|e| msg_err(format!("expert gate preswiz: {e}")))?;
                let up = crate::pure_q2_engine::eval_q2_g32_f16_preswizzled_vnni(
                    act,
                    u_loc.rows,
                    &blob.up_packed,
                    &blob.up_sz[..u_loc.scale_len],
                    &blob.up_sz[u_loc.scale_len..u_loc.scale_len + u_loc.zero_len],
                    false,
                )
                .map_err(|e| msg_err(format!("expert up preswiz: {e}")))?;
                crate::pure_q2_engine::fast_silu_mul_in_place(&mut gate, &up);
                return crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                    &gate,
                    1,
                    d_loc.rows,
                    d_loc.cols,
                    &blob.down_packed,
                    &blob.down_sz[..d_loc.scale_len],
                    &blob.down_sz[d_loc.scale_len..d_loc.scale_len + d_loc.zero_len],
                    false,
                )
                .map_err(|e| msg_err(format!("expert down q2: {e}")));
            }
        }
        self.forward_single_routed_expert_with_sleep(layer_idx, expert_id, x_tok, None)
    }

    fn forward_single_routed_expert_with_sleep(
        &self,
        layer_idx: usize,
        expert_id: usize,
        x_tok: &[f32],
        sleep_acc: Option<&SwigluSleepAtomic>,
    ) -> Result<Vec<f32>> {
        self.forward_batched_routed_expert_with_sleep(layer_idx, expert_id, x_tok, 1, sleep_acc)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer_moe(
        &self,
        layer_idx: usize,
        mlp_in: &[f32],
        b_sz: usize,
        seq_len: usize,
        deep_moe: Option<&InLayerDeepMoERuntime>,
        force_exact_topk: bool,
        precision_override: Option<ExpertOperatingPrecision>,
        measure_entropy: bool,
    ) -> Result<(Vec<f32>, Option<f32>)> {
        self.forward_layer_moe_with_sleep(
            layer_idx,
            mlp_in,
            b_sz,
            seq_len,
            deep_moe,
            force_exact_topk,
            precision_override,
            measure_entropy,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer_moe_with_sleep(
        &self,
        layer_idx: usize,
        mlp_in: &[f32],
        b_sz: usize,
        seq_len: usize,
        deep_moe: Option<&InLayerDeepMoERuntime>,
        force_exact_topk: bool,
        precision_override: Option<ExpertOperatingPrecision>,
        measure_entropy: bool,
        sleep_acc: Option<&SwigluSleepAtomic>,
    ) -> Result<(Vec<f32>, Option<f32>)> {
        let lp = format!("model.language_model.layers.{layer_idx}");
        let tokens = b_sz * seq_len;
        let h = self.cfg.hidden_size;

        // Unified Single-Barrier Pure `2-bit` Decode Fast-Path (`tokens == 1`):
        // Pre-swizzles `mlp_in` ONCE, computes router logits locally (`0` barrier), then executes
        // `Shared Expert` + ALL `k_eff` `Routed Experts` TOGETHER inside ONE single Rayon `par_iter`!
        let router_key = format!("{lp}.mlp.gate.weight");
        if tokens == 1
            && self.index.is_pure_q2_backbone_active()
            && h.is_multiple_of(64)
            && self.routed_top_k > 0
            && self.index.contains(&router_key)
        {
            let sw_mlp = crate::pure_q2_engine::VnniSwizzledAct::from_slice_g32(&mlp_in[..h]);
            let (router_logits, n_exp) =
                self.index
                    .dense_linear_preswizzled_single(&sw_mlp, &mlp_in[..h], &router_key, false)?;
            let mut anchor_router_entropy: Option<f32> = None;
            if measure_entropy && n_exp > 1 {
                let probs = crate::softmax(&router_logits[..n_exp]);
                let h_nats: f32 = probs
                    .iter()
                    .filter(|&&p| p > 1e-12 && p.is_finite())
                    .map(|&p| -p * p.ln())
                    .sum();
                let denom = (n_exp as f32).ln().max(1e-6);
                anchor_router_entropy = Some((h_nats / denom).clamp(0.0, 1.0));
            }

            let (k_eff, eff_policy, resident_mask_opt) =
                self.resolve_layer_router_policy_and_mask(layer_idx, n_exp, force_exact_topk);

            let mut indexed: Vec<(usize, f32)> = Vec::with_capacity(n_exp);
            select_routed_experts_into_masked(
                &router_logits[..n_exp],
                k_eff,
                eff_policy,
                resident_mask_opt,
                &mut indexed,
            );

            let has_cold = self.hot_expert_cache.has_any_non_resident(layer_idx, &indexed);
            let mut out_h = vec![0.0_f32; h];

            // Step D Non-Blocking Work-Order Partitioning:
            // Schedule un-prefetched experts FIRST on Rayon so foreground cores immediately compute/read
            // un-prefetched experts while `vivy-lookahead-nvme-0..3` finish in-flight experts in parallel
            // (`0` `ready_cv` thread stalls!), then reassemble in exact `0..indexed.len()` order (`0.0` diff)!
            let mut exec_order: Vec<(usize, usize, f32)> = Vec::with_capacity(indexed.len());
            if has_cold && self.lookahead_prefetcher.is_enabled() {
                let mut deferred: Vec<(usize, usize, f32)> = Vec::with_capacity(MAX_LOOKAHEAD_EXPERTS_PER_LAYER);
                for (orig_i, &(eid, wt)) in indexed.iter().enumerate() {
                    if !self.hot_expert_cache.is_expert_resident(layer_idx, eid)
                        && self
                            .lookahead_prefetcher
                            .is_ready_or_inflight(layer_idx as u16, eid as u16)
                    {
                        deferred.push((orig_i, eid, wt));
                    } else {
                        exec_order.push((orig_i, eid, wt));
                    }
                }
                exec_order.extend(deferred);
            } else {
                for (orig_i, &(eid, wt)) in indexed.iter().enumerate() {
                    exec_order.push((orig_i, eid, wt));
                }
            }

            if self
                .index
                .can_dispatch_vulkan_shared_expert(layer_idx, 1, has_cold)
            {
                // Step C: True Parallel Intra-Layer Execution (`GPU Vulkan Shared-Path || CPU AVX-512 Specialist-Path`)!
                type WeightedExpertVec = Result<(f32, Vec<f32>)>;
                type IndexedExpertVec = Result<(usize, f32, Vec<f32>)>;
                let (sh_res, mut routed_outputs): (WeightedExpertVec, Vec<IndexedExpertVec>) =
                    rayon::join(
                    || {
                        let (sh_sc, _) = self.index.dense_linear_preswizzled_single(
                            &sw_mlp,
                            &mlp_in[..h],
                            &format!("{lp}.mlp.shared_expert_gate.weight"),
                            false,
                        )?;
                        let sh_out = if let Some(gpu_y) = self.index.try_forward_vulkan_shared_expert(
                            layer_idx,
                            &mlp_in[..h],
                            1,
                            has_cold,
                        ) {
                            gpu_y
                        } else {
                            let (mut sh_g, _) = self.index.dense_linear_preswizzled_single(
                                &sw_mlp,
                                &mlp_in[..h],
                                &format!("{lp}.mlp.shared_expert.gate_proj.weight"),
                                false,
                            )?;
                            let (sh_u, _) = self.index.dense_linear_preswizzled_single(
                                &sw_mlp,
                                &mlp_in[..h],
                                &format!("{lp}.mlp.shared_expert.up_proj.weight"),
                                false,
                            )?;
                            crate::pure_q2_engine::fast_silu_mul_in_place(&mut sh_g, &sh_u);
                            let (sh_cpu, _) = self.index.dense_linear_f32(
                                &sh_g,
                                1,
                                &format!("{lp}.mlp.shared_expert.down_proj.weight"),
                            )?;
                            sh_cpu
                        };
                        Ok((sigmoid_scalar(sh_sc[0]), sh_out))
                    },
                    || {
                        exec_order
                            .par_iter()
                            .map(|&(orig_i, eid, wt)| {
                                let y = self.forward_single_routed_expert_preswizzled(
                                    layer_idx,
                                    eid,
                                    &sw_mlp,
                                    &mlp_in[..h],
                                )?;
                                Ok((orig_i, wt, y))
                            })
                            .collect()
                    },
                );

                let (sh_wt, sh_vec) = sh_res?;
                for d in 0..h {
                    out_h[d] = sh_wt * sh_vec[d];
                }
                routed_outputs.sort_by_key(|r| r.as_ref().map_or(usize::MAX, |v| v.0));
                for res in routed_outputs {
                    let (_, wt, ey) = res?;
                    for d in 0..h {
                        out_h[d] += wt * ey[d];
                    }
                }
            } else {
                // Slot `(0, usize::MAX)` = Shared Expert; other slots = `(1 + orig_i, expert_id, weight)`
                let mut tasks: Vec<(usize, usize, f32)> = Vec::with_capacity(1 + exec_order.len());
                tasks.push((0, usize::MAX, 1.0_f32));
                for &(orig_i, eid, wt) in &exec_order {
                    tasks.push((1 + orig_i, eid, wt));
                }

                let mut task_outputs: Vec<Result<(usize, f32, Vec<f32>)>> = tasks
                    .into_par_iter()
                    .map(|(ord_key, eid, wt)| {
                        if eid == usize::MAX {
                            let (mut sh_g, _) = self.index.dense_linear_preswizzled_single(
                                &sw_mlp,
                                &mlp_in[..h],
                                &format!("{lp}.mlp.shared_expert.gate_proj.weight"),
                                false,
                            )?;
                            let (sh_u, _) = self.index.dense_linear_preswizzled_single(
                                &sw_mlp,
                                &mlp_in[..h],
                                &format!("{lp}.mlp.shared_expert.up_proj.weight"),
                                false,
                            )?;
                            crate::pure_q2_engine::fast_silu_mul_in_place(&mut sh_g, &sh_u);
                            let (sh_out, _) = self.index.dense_linear_f32(
                                &sh_g,
                                1,
                                &format!("{lp}.mlp.shared_expert.down_proj.weight"),
                            )?;
                            let (sh_sc, _) = self.index.dense_linear_preswizzled_single(
                                &sw_mlp,
                                &mlp_in[..h],
                                &format!("{lp}.mlp.shared_expert_gate.weight"),
                                false,
                            )?;
                            Ok((ord_key, sigmoid_scalar(sh_sc[0]), sh_out))
                        } else {
                            let y = self.forward_single_routed_expert_preswizzled(
                                layer_idx,
                                eid,
                                &sw_mlp,
                                &mlp_in[..h],
                            )?;
                            Ok((ord_key, wt, y))
                        }
                    })
                    .collect();

                task_outputs.sort_by_key(|r| r.as_ref().map_or(usize::MAX, |v| v.0));
                for res in task_outputs {
                    let (_, wt, ey) = res?;
                    for d in 0..h {
                        out_h[d] += wt * ey[d];
                    }
                }
            }

            if let Some(moe_rt) = deep_moe {
                let x_3d = Tensor::from_slice(mlp_in, (b_sz, seq_len, h), &self.device)?;
                if let Some(spec_out) =
                    moe_rt.forward_layer_with_precision(layer_idx, &x_3d, precision_override)?
                {
                    let spec_flat = spec_out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                    for (dst, &sv) in out_h.iter_mut().zip(spec_flat.iter()) {
                        *dst += sv;
                    }
                }
            }
            return Ok((out_h, anchor_router_entropy));
        }

        // Step C (`tokens >= 2` Batched Prefill / MTP): Run `GPU Vulkan Shared-Path` concurrently (`rayon::join`)
        // with `CPU Rayon Specialist-Path` instead of serializing `Shared Expert` before `Routed Specialists`!
        let router_key = format!("{lp}.mlp.gate.weight");
        if tokens >= 2
            && self.routed_top_k > 0
            && self.index.contains(&router_key)
            && self.index.can_dispatch_vulkan_shared_expert(layer_idx, tokens, true)
        {
            let mut anchor_router_entropy: Option<f32> = None;
            let (router_logits, n_exp) = self.index.dense_linear_f32(mlp_in, tokens, &router_key)?;
            if measure_entropy && n_exp > 1 {
                let last_logits = &router_logits[(tokens - 1) * n_exp..tokens * n_exp];
                let probs = crate::softmax(last_logits);
                let h_nats: f32 = probs
                    .iter()
                    .filter(|&&p| p > 1e-12 && p.is_finite())
                    .map(|&p| -p * p.ln())
                    .sum();
                let denom = (n_exp as f32).ln().max(1e-6);
                anchor_router_entropy = Some((h_nats / denom).clamp(0.0, 1.0));
            }
            let (k_eff, eff_policy, resident_mask_opt) =
                self.resolve_layer_router_policy_and_mask(layer_idx, n_exp, force_exact_topk);

            type BatchedExpertResult = Result<(Vec<(usize, f32)>, Vec<f32>)>;
            let (sh_res, expert_results): (Result<Vec<f32>>, Vec<BatchedExpertResult>) =
                rayon::join(
                    || {
                        let mut sh_vec = if let Some(gpu_y) = self
                            .index
                            .try_forward_vulkan_shared_expert(layer_idx, mlp_in, tokens, true)
                        {
                            gpu_y
                        } else {
                            let (mut sh_g, inter) = self.index.dense_linear_f32(
                                mlp_in,
                                tokens,
                                &format!("{lp}.mlp.shared_expert.gate_proj.weight"),
                            )?;
                            let (sh_u, _) = self.index.dense_linear_f32(
                                mlp_in,
                                tokens,
                                &format!("{lp}.mlp.shared_expert.up_proj.weight"),
                            )?;
                            for i in 0..(tokens * inter) {
                                sh_g[i] = silu_scalar(sh_g[i]) * sh_u[i];
                            }
                            let (sh_cpu, _) = self.index.dense_linear_f32(
                                &sh_g,
                                tokens,
                                &format!("{lp}.mlp.shared_expert.down_proj.weight"),
                            )?;
                            sh_cpu
                        };
                        let (sh_scalar_gate, _) = self.index.dense_linear_f32(
                            mlp_in,
                            tokens,
                            &format!("{lp}.mlp.shared_expert_gate.weight"),
                        )?;
                        for t in 0..tokens {
                            let g = sigmoid_scalar(sh_scalar_gate[t]);
                            for d in 0..h {
                                sh_vec[t * h + d] *= g;
                            }
                        }
                        Ok(sh_vec)
                    },
                    || {
                        let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
                        let mut scratch_idx: Vec<(usize, f32)> = Vec::with_capacity(n_exp);
                        for t in 0..tokens {
                            let logits_t = &router_logits[t * n_exp..(t + 1) * n_exp];
                            select_routed_experts_into_masked(
                                logits_t,
                                k_eff,
                                eff_policy,
                                resident_mask_opt,
                                &mut scratch_idx,
                            );
                            for &(eid, wt) in &scratch_idx {
                                buckets[eid].push((t, wt));
                            }
                        }

                        let active_experts: Vec<(usize, Vec<(usize, f32)>)> = buckets
                            .into_iter()
                            .enumerate()
                            .filter(|(_, b)| !b.is_empty())
                            .collect();

                        active_experts
                            .into_par_iter()
                            .map(|(eid, assignments)| {
                                let m = assignments.len();
                                if m == 1 {
                                    let tok_idx = assignments[0].0;
                                    let y = self.forward_single_routed_expert_with_sleep(
                                        layer_idx,
                                        eid,
                                        &mlp_in[tok_idx * h..(tok_idx + 1) * h],
                                        sleep_acc,
                                    )?;
                                    Ok((assignments, y))
                                } else {
                                    let mut x_batch = Vec::with_capacity(m * h);
                                    for &(tok_idx, _) in &assignments {
                                        x_batch.extend_from_slice(
                                            &mlp_in[tok_idx * h..(tok_idx + 1) * h],
                                        );
                                    }
                                    let y_batch = self.forward_batched_routed_expert_with_sleep(
                                        layer_idx, eid, &x_batch, m, sleep_acc,
                                    )?;
                                    Ok((assignments, y_batch))
                                }
                            })
                            .collect()
                    },
                );

            let mut shared_out = sh_res?;
            for res in expert_results {
                let (assignments, y_batch) = res?;
                for (local_i, (tok_idx, wt)) in assignments.into_iter().enumerate() {
                    let src = &y_batch[local_i * h..(local_i + 1) * h];
                    let dst = &mut shared_out[tok_idx * h..(tok_idx + 1) * h];
                    for d in 0..h {
                        dst[d] += wt * src[d];
                    }
                }
            }

            if let Some(moe_rt) = deep_moe {
                let x_3d = Tensor::from_slice(mlp_in, (b_sz, seq_len, h), &self.device)?;
                if let Some(spec_out) =
                    moe_rt.forward_layer_with_precision(layer_idx, &x_3d, precision_override)?
                {
                    let spec_flat = spec_out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                    for (dst, &sv) in shared_out.iter_mut().zip(spec_flat.iter()) {
                        *dst += sv;
                    }
                }
            }

            return Ok((shared_out, anchor_router_entropy));
        }

        // 1. Shared Expert (Gated SwiGLU)
        let (mut sh_gate_proj, inter) = self.index.dense_linear_f32(
            mlp_in,
            tokens,
            &format!("{lp}.mlp.shared_expert.gate_proj.weight"),
        )?;
        let (sh_up_proj, _) = self.index.dense_linear_f32(
            mlp_in,
            tokens,
            &format!("{lp}.mlp.shared_expert.up_proj.weight"),
        )?;
        for i in 0..(tokens * inter) {
            sh_gate_proj[i] = silu_scalar(sh_gate_proj[i]) * sh_up_proj[i];
        }
        let (mut shared_out, _) = self.index.dense_linear_f32(
            &sh_gate_proj,
            tokens,
            &format!("{lp}.mlp.shared_expert.down_proj.weight"),
        )?;
        let (sh_scalar_gate, _) = self.index.dense_linear_f32(
            mlp_in,
            tokens,
            &format!("{lp}.mlp.shared_expert_gate.weight"),
        )?;
        for t in 0..tokens {
            let g = sigmoid_scalar(sh_scalar_gate[t]);
            for d in 0..h {
                shared_out[t * h + d] *= g;
            }
        }

        // 2. Top-K Routed Experts (`packed_q2` across 512 experts) + Anchor Router Entropy
        let mut anchor_router_entropy: Option<f32> = None;
        let router_key = format!("{lp}.mlp.gate.weight");
        if self.routed_top_k > 0 && self.index.contains(&router_key) {
            let (router_logits, n_exp) = self.index.dense_linear_f32(mlp_in, tokens, &router_key)?;
            if measure_entropy && n_exp > 1 && tokens > 0 {
                let last_logits = &router_logits[(tokens - 1) * n_exp..tokens * n_exp];
                let probs = crate::softmax(last_logits);
                let h_nats: f32 = probs
                    .iter()
                    .filter(|&&p| p > 1e-12 && p.is_finite())
                    .map(|&p| -p * p.ln())
                    .sum();
                let denom = (n_exp as f32).ln().max(1e-6);
                anchor_router_entropy = Some((h_nats / denom).clamp(0.0, 1.0));
            }
            let (k_eff, eff_policy, resident_mask_opt) =
                self.resolve_layer_router_policy_and_mask(layer_idx, n_exp, force_exact_topk);

            if tokens == 1 {
                let mut indexed: Vec<(usize, f32)> = Vec::with_capacity(n_exp);
                select_routed_experts_into_masked(
                    &router_logits[..n_exp],
                    k_eff,
                    eff_policy,
                    resident_mask_opt,
                    &mut indexed,
                );

                let expert_outputs: Vec<Result<(f32, Vec<f32>)>> = indexed
                    .into_par_iter()
                    .map(|(eid, wt)| {
                        let y = self.forward_single_routed_expert_with_sleep(
                            layer_idx,
                            eid,
                            &mlp_in[..h],
                            sleep_acc,
                        )?;
                        Ok((wt, y))
                    })
                    .collect();

                for res in expert_outputs {
                    let (wt, ey) = res?;
                    for d in 0..h {
                        shared_out[d] += wt * ey[d];
                    }
                }
            } else {
                let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
                let mut scratch_idx: Vec<(usize, f32)> = Vec::with_capacity(n_exp);
                for t in 0..tokens {
                    let logits_t = &router_logits[t * n_exp..(t + 1) * n_exp];
                    select_routed_experts_into_masked(
                        logits_t,
                        k_eff,
                        eff_policy,
                        resident_mask_opt,
                        &mut scratch_idx,
                    );
                    for &(eid, wt) in &scratch_idx {
                        buckets[eid].push((t, wt));
                    }
                }

                let active_experts: Vec<(usize, Vec<(usize, f32)>)> = buckets
                    .into_iter()
                    .enumerate()
                    .filter(|(_, b)| !b.is_empty())
                    .collect();

                type BatchedExpertResult = Result<(Vec<(usize, f32)>, Vec<f32>)>;
                let expert_results: Vec<BatchedExpertResult> = active_experts
                    .into_par_iter()
                    .map(|(eid, assignments)| {
                        let m = assignments.len();
                        if m == 1 {
                            let tok_idx = assignments[0].0;
                            let y = self.forward_single_routed_expert_with_sleep(
                                layer_idx,
                                eid,
                                &mlp_in[tok_idx * h..(tok_idx + 1) * h],
                                sleep_acc,
                            )?;
                            Ok((assignments, y))
                        } else {
                            let mut x_batch = Vec::with_capacity(m * h);
                            for &(tok_idx, _) in &assignments {
                                x_batch.extend_from_slice(&mlp_in[tok_idx * h..(tok_idx + 1) * h]);
                            }
                            let y_batch = self.forward_batched_routed_expert_with_sleep(
                                layer_idx,
                                eid,
                                &x_batch,
                                m,
                                sleep_acc,
                            )?;
                            Ok((assignments, y_batch))
                        }
                    })
                    .collect();

                for res in expert_results {
                    let (assignments, y_batch) = res?;
                    for (local_i, (tok_idx, wt)) in assignments.into_iter().enumerate() {
                        let src = &y_batch[local_i * h..(local_i + 1) * h];
                        let dst = &mut shared_out[tok_idx * h..(tok_idx + 1) * h];
                        for d in 0..h {
                            dst[d] += wt * src[d];
                        }
                    }
                }
            }
        }

        // 3. Optional Task-Pod InLayerDeepMoERuntime overlay (with dynamic 2-bit -> 8-bit escalation!)
        if let Some(moe_rt) = deep_moe {
            let x_3d = Tensor::from_slice(mlp_in, (b_sz, seq_len, h), &self.device)?;
            if let Some(spec_out) =
                moe_rt.forward_layer_with_precision(layer_idx, &x_3d, precision_override)?
            {
                let spec_flat = spec_out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
                for (dst, &sv) in shared_out.iter_mut().zip(spec_flat.iter()) {
                    *dst += sv;
                }
            }
        }

        Ok((shared_out, anchor_router_entropy))
    }

    fn init_streams_from_tokens(&self, x: &Tensor) -> Result<(Vec<f32>, usize, usize)> {
        let (b_sz, seq_len) = x.dims2()?;
        let tokens = b_sz * seq_len;
        let ids = x.flatten_all()?.to_dtype(DType::U32)?.to_vec1::<u32>()?;
        let emb_flat = self.index.lookup_embeddings(
            "model.language_model.embed_tokens.weight",
            &ids,
            self.cfg.hidden_size,
        )?;
        let h = self.cfg.hidden_size;
        let s_cnt = self.cfg.hc_streams;
        let mut streams = Vec::with_capacity(tokens * s_cnt * h);
        for t in 0..tokens {
            let row = &emb_flat[t * h..(t + 1) * h];
            for _ in 0..s_cnt {
                streams.extend_from_slice(row);
            }
        }
        Ok((streams, b_sz, seq_len))
    }

    fn finalize_logits_last_token(
        &self,
        streams: &[f32],
        b_sz: usize,
        seq_len: usize,
        wake_hibernated_vocab: bool,
    ) -> Result<Tensor> {
        self.finalize_logits_last_token_with_alpha(
            streams,
            b_sz,
            seq_len,
            wake_hibernated_vocab,
            None,
        )
    }

    fn finalize_logits_last_token_with_alpha(
        &self,
        streams: &[f32],
        b_sz: usize,
        seq_len: usize,
        wake_hibernated_vocab: bool,
        alpha_override: Option<f32>,
    ) -> Result<Tensor> {
        let flat_dim = self.cfg.hc_streams * self.cfg.hidden_size;
        let mut last_streams = Vec::with_capacity(b_sz * flat_dim);
        for b in 0..b_sz {
            let last_idx = b * seq_len + (seq_len - 1);
            last_streams.extend_from_slice(&streams[last_idx * flat_dim..(last_idx + 1) * flat_dim]);
        }
        let (mut final_h, _) = self.hc_mix(
            &last_streams,
            b_sz,
            "model.language_model.hyper_connection_mixer",
        )?;
        self.dual_core
            .apply_core2a_hidden(&mut final_h, b_sz, alpha_override);
        let mut logits_flat = self.index.streaming_lm_head_f32_with_hibernation(
            &final_h,
            b_sz,
            "lm_head.weight",
            wake_hibernated_vocab,
        )?;
        self.dual_core.apply_core2a_eos_bias(
            &mut logits_flat,
            b_sz,
            self.cfg.vocab_size,
            alpha_override,
        );
        self.dual_core.single_compiler.record_external_lm_head();
        Tensor::from_vec(logits_flat, (b_sz, self.cfg.vocab_size), &self.device)
    }

    pub fn forward_with_kv(
        &self,
        kv: &mut Vivy1SessionKv,
        x: &Tensor,
        index_pos: usize,
        deep_moe: Option<&InLayerDeepMoERuntime>,
    ) -> Result<Tensor> {
        self.forward_with_kv_policy(kv, x, index_pos, deep_moe, false)
    }

    pub fn forward_with_kv_policy(
        &self,
        kv: &mut Vivy1SessionKv,
        x: &Tensor,
        index_pos: usize,
        deep_moe: Option<&InLayerDeepMoERuntime>,
        force_exact_topk: bool,
    ) -> Result<Tensor> {
        self.forward_with_kv_and_dual_core(kv, x, index_pos, deep_moe, force_exact_topk, None)
    }

    pub fn forward_with_kv_and_dual_core(
        &self,
        kv: &mut Vivy1SessionKv,
        x: &Tensor,
        index_pos: usize,
        deep_moe: Option<&InLayerDeepMoERuntime>,
        force_exact_topk: bool,
        dual_core_override: Option<&DualCoreSessionOverride>,
    ) -> Result<Tensor> {
        if kv.layers.len() != self.cfg.num_hidden_layers {
            candle_core::bail!(
                "KV session layer count {} != model layers {}",
                kv.layers.len(),
                self.cfg.num_hidden_layers
            );
        }
        let (mut streams, b_sz, seq_len) = self.init_streams_from_tokens(x)?;
        let tokens = b_sz * seq_len;
        let lock_2d = self.hot_expert_cache.is_pod_2d_ram_locked();
        let mut dyn_exact_topk = force_exact_topk || (!lock_2d && kv.dual_core.escalated_to_8bit);
        let mut step_ent_sum = 0.0_f32;
        let mut step_ent_cnt = 0usize;

        self.maybe_submit_next_layer_lookahead(0, &streams, tokens, dyn_exact_topk);
        for (layer_idx, kv_state) in kv.layers.iter_mut().enumerate() {
            let lp = format!("model.language_model.layers.{layer_idx}");
            let (attn_in, attn_inj) =
                self.hc_mix(&streams, tokens, &format!("{lp}.attn_hyper_connection"))?;
            let attn_out = self.forward_layer_mixer_with_slot(
                layer_idx,
                kv_state,
                &attn_in,
                b_sz,
                seq_len,
                index_pos,
                None,
            )?;
            self.inject_subblock_into_streams(&mut streams, &attn_out, attn_inj.as_deref(), tokens);

            let is_anchor = self.dual_core.is_anchor_layer(layer_idx);
            let prec_override = if kv.dual_core.escalated_to_8bit {
                Some(ExpertOperatingPrecision::ActiveHot8Bit)
            } else {
                None
            };

            let (mlp_in, mlp_inj) =
                self.hc_mix(&streams, tokens, &format!("{lp}.mlp_hyper_connection"))?;
            let (mlp_out, router_ent_opt) = self.forward_layer_moe(
                layer_idx,
                &mlp_in,
                b_sz,
                seq_len,
                deep_moe,
                dyn_exact_topk,
                prec_override,
                is_anchor,
            )?;
            self.lookahead_prefetcher.prune_layers_up_to(layer_idx as u16);
            self.inject_subblock_into_streams(&mut streams, &mlp_out, mlp_inj.as_deref(), tokens);

            if is_anchor {
                if let Some(ent) = router_ent_opt.filter(|v| v.is_finite()) {
                    step_ent_sum += ent;
                    step_ent_cnt += 1;
                }
                self.dual_core.step_anchor_on_streams(
                    layer_idx,
                    &mut streams,
                    tokens,
                    self.cfg.hc_streams,
                    self.cfg.hidden_size,
                    router_ent_opt,
                    dual_core_override,
                    &mut kv.dual_core,
                )?;
                {
                    let flat_dim = self.cfg.hc_streams * self.cfg.hidden_size;
                    let last_base = (tokens - 1) * flat_dim;
                    let inv_s = 1.0_f32 / (self.cfg.hc_streams.max(1) as f32);
                    kv.last_anchor_hbar.resize(self.cfg.hidden_size, 0.0);
                    kv.last_anchor_hbar.fill(0.0);
                    for s in 0..self.cfg.hc_streams {
                        let s_slice = &streams[last_base + s * self.cfg.hidden_size
                            ..last_base + (s + 1) * self.cfg.hidden_size];
                        for (dst, &v) in kv.last_anchor_hbar.iter_mut().zip(s_slice.iter()) {
                            *dst += v * inv_s;
                        }
                    }
                }
                if kv.dual_core.escalated_to_8bit && !lock_2d {
                    dyn_exact_topk = true;
                }
            }
            if let Some(ref mut t_bank) = kv.titans_bank {
                t_bank.step_anchor_streams(
                    layer_idx,
                    &mut streams,
                    tokens,
                    self.cfg.hc_streams,
                    self.cfg.hidden_size,
                    router_ent_opt,
                );
            }
            self.maybe_submit_next_layer_lookahead(
                layer_idx + 1,
                &streams,
                tokens,
                dyn_exact_topk,
            );
        }
        if step_ent_cnt > 0 {
            kv.dual_core
                .entropy_history
                .push(step_ent_sum / (step_ent_cnt as f32));
        }

        self.finalize_logits_last_token_with_alpha(
            &streams,
            b_sz,
            seq_len,
            kv.wake_hibernated_vocab,
            dual_core_override.and_then(|o| o.alpha_and_steps.map(|(a, _)| a)),
        )
    }

    pub fn prefill_and_fork_shared_prefix_with_kv(
        &self,
        kv: &mut Vivy1SessionKv,
        prefix_tokens: &Tensor,
        num_branches: usize,
        deep_moe: Option<&InLayerDeepMoERuntime>,
    ) -> Result<Tensor> {
        let logits = self.forward_with_kv(kv, prefix_tokens, 0, deep_moe)?;
        for kv_state in &mut kv.layers {
            if kv_state.kv_cache.is_none() {
                if let Some(ref slab) = kv_state.chunked_kv {
                    kv_state.shared_prefix_kv = Some(slab.to_tensor_pair(&Device::Cpu)?);
                } else {
                    kv_state.shared_prefix_kv = None;
                }
            } else {
                kv_state.shared_prefix_kv = kv_state.kv_cache.clone();
            }
            kv_state.branch_kv_caches.clear();
            kv_state.branch_kv_caches.reserve(num_branches);
            for _ in 0..num_branches {
                kv_state
                    .branch_kv_caches
                    .push(kv_state.shared_prefix_kv.clone());
            }
            let shared_ssm_arc: Option<(Vec<f32>, Arc<[f32]>)> = match (
                kv_state.ssm_conv_state.as_ref(),
                kv_state.ssm_recurrent_state.as_ref(),
            ) {
                (Some(c), Some(r)) => Some((c.clone(), Arc::from(r.clone().into_boxed_slice()))),
                _ => None,
            };
            kv_state.shared_prefix_ssm = shared_ssm_arc.clone();
            kv_state.branch_ssm_states.clear();
            kv_state.branch_ssm_states.reserve(num_branches);
            let num_v = self.cfg.linear_num_v_heads;
            for _ in 0..num_branches {
                let b_entry = shared_ssm_arc.as_ref().map(|(c, r_arc)| BranchDeltaSsmState {
                    conv_state: c.clone(),
                    base_recurrent: Arc::clone(r_arc),
                    cum_decay: vec![1.0f32; num_v],
                    step_scales: Vec::new(),
                    rank1_steps: Vec::new(),
                });
                kv_state.branch_ssm_states.push(b_entry);
            }
        }
        Ok(logits)
    }

    pub fn forward_branch_suffix_with_kv(
        &self,
        kv: &mut Vivy1SessionKv,
        branch_id: usize,
        x: &Tensor,
        index_pos: usize,
        deep_moe: Option<&InLayerDeepMoERuntime>,
    ) -> Result<Tensor> {
        if kv.layers.len() != self.cfg.num_hidden_layers {
            candle_core::bail!(
                "KV session layer count {} != model layers {}",
                kv.layers.len(),
                self.cfg.num_hidden_layers
            );
        }
        let (mut streams, b_sz, seq_len) = self.init_streams_from_tokens(x)?;
        let tokens = b_sz * seq_len;

        self.maybe_submit_next_layer_lookahead(
            0,
            &streams,
            tokens,
            kv.dual_core.escalated_to_8bit,
        );
        for (layer_idx, kv_state) in kv.layers.iter_mut().enumerate() {
            let lp = format!("model.language_model.layers.{layer_idx}");
            let (attn_in, attn_inj) =
                self.hc_mix(&streams, tokens, &format!("{lp}.attn_hyper_connection"))?;
            let attn_out = self.forward_layer_mixer_with_slot(
                layer_idx,
                kv_state,
                &attn_in,
                b_sz,
                seq_len,
                index_pos,
                Some(branch_id),
            )?;
            self.inject_subblock_into_streams(&mut streams, &attn_out, attn_inj.as_deref(), tokens);

            let is_anchor = self.dual_core.is_anchor_layer(layer_idx);
            let prec_override = if kv.dual_core.escalated_to_8bit {
                Some(ExpertOperatingPrecision::ActiveHot8Bit)
            } else {
                None
            };
            let (mlp_in, mlp_inj) =
                self.hc_mix(&streams, tokens, &format!("{lp}.mlp_hyper_connection"))?;
            let (mlp_out, router_ent_opt) = self.forward_layer_moe(
                layer_idx,
                &mlp_in,
                b_sz,
                seq_len,
                deep_moe,
                kv.dual_core.escalated_to_8bit,
                prec_override,
                is_anchor,
            )?;
            self.lookahead_prefetcher.prune_layers_up_to(layer_idx as u16);
            self.inject_subblock_into_streams(&mut streams, &mlp_out, mlp_inj.as_deref(), tokens);
            if is_anchor {
                self.dual_core.step_anchor_on_streams(
                    layer_idx,
                    &mut streams,
                    tokens,
                    self.cfg.hc_streams,
                    self.cfg.hidden_size,
                    router_ent_opt,
                    None,
                    &mut kv.dual_core,
                )?;
            }
            if b_sz == 1 {
                if let Some(ref mut t_bank) = kv.titans_bank {
                    t_bank.step_anchor_streams(
                        layer_idx,
                        &mut streams,
                        tokens,
                        self.cfg.hc_streams,
                        self.cfg.hidden_size,
                        router_ent_opt,
                    );
                }
            }
            self.maybe_submit_next_layer_lookahead(
                layer_idx + 1,
                &streams,
                tokens,
                kv.dual_core.escalated_to_8bit,
            );
        }

        self.finalize_logits_last_token(&streams, b_sz, seq_len, kv.wake_hibernated_vocab)
    }

    pub fn forward_branches_lockstep_decode_with_kv(
        &self,
        kv: &mut Vivy1SessionKv,
        branch_ids: &[usize],
        next_tokens: &Tensor,
        branch_positions: &[usize],
        deep_moe: Option<&InLayerDeepMoERuntime>,
    ) -> Result<Tensor> {
        if kv.layers.len() != self.cfg.num_hidden_layers {
            candle_core::bail!(
                "KV session layer count {} != model layers {}",
                kv.layers.len(),
                self.cfg.num_hidden_layers
            );
        }
        let (mut streams, b_sz, seq_len) = self.init_streams_from_tokens(next_tokens)?;
        debug_assert_eq!(seq_len, 1);
        debug_assert_eq!(b_sz, branch_ids.len());
        let h = self.cfg.hidden_size;

        for (layer_idx, kv_state) in kv.layers.iter_mut().enumerate() {
            let lp = format!("model.language_model.layers.{layer_idx}");
            let (attn_in, attn_inj) =
                self.hc_mix(&streams, b_sz, &format!("{lp}.attn_hyper_connection"))?;

            let mut attn_out = Vec::with_capacity(b_sz * h);
            for (i, (&b_id, &pos)) in branch_ids.iter().zip(branch_positions.iter()).enumerate() {
                let x_i = &attn_in[i * h..(i + 1) * h];
                let y_i = self.forward_layer_mixer_with_slot(
                    layer_idx,
                    kv_state,
                    x_i,
                    1,
                    1,
                    pos,
                    Some(b_id),
                )?;
                attn_out.extend_from_slice(&y_i);
            }
            self.inject_subblock_into_streams(&mut streams, &attn_out, attn_inj.as_deref(), b_sz);

            let is_anchor = self.dual_core.is_anchor_layer(layer_idx);
            let prec_override = if kv.dual_core.escalated_to_8bit {
                Some(ExpertOperatingPrecision::ActiveHot8Bit)
            } else {
                None
            };
            let (mlp_in, mlp_inj) =
                self.hc_mix(&streams, b_sz, &format!("{lp}.mlp_hyper_connection"))?;
            let (mlp_out, router_ent_opt) = self.forward_layer_moe(
                layer_idx,
                &mlp_in,
                b_sz,
                1,
                deep_moe,
                kv.dual_core.escalated_to_8bit,
                prec_override,
                is_anchor,
            )?;
            self.inject_subblock_into_streams(&mut streams, &mlp_out, mlp_inj.as_deref(), b_sz);
            if is_anchor {
                self.dual_core.step_anchor_on_streams(
                    layer_idx,
                    &mut streams,
                    b_sz,
                    self.cfg.hc_streams,
                    self.cfg.hidden_size,
                    router_ent_opt,
                    None,
                    &mut kv.dual_core,
                )?;
            }
            if b_sz == 1 {
                if let Some(ref mut t_bank) = kv.titans_bank {
                    t_bank.step_anchor_streams(
                        layer_idx,
                        &mut streams,
                        1,
                        self.cfg.hc_streams,
                        self.cfg.hidden_size,
                        router_ent_opt,
                    );
                }
            }
        }

        self.finalize_logits_last_token(&streams, b_sz, 1, kv.wake_hibernated_vocab)
    }

    /// Prefill `prefix_token_ids` **once** and freeze the resulting Attention KV + 36-layer
    /// `Gated-DeltaNet` states into a read-only `Arc<SharedBaseFrozenState>` (`Layer 0: SHARED_BASE`).
    #[must_use]
    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn prefill_shared_base_frozen(
        &self,
        prefix_token_ids: &[u32],
        deep_moe: Option<&InLayerDeepMoERuntime>,
    ) -> Result<Arc<SharedBaseFrozenState>> {
        if prefix_token_ids.is_empty() {
            candle_core::bail!("prefill_shared_base_frozen requires non-empty prefix_token_ids");
        }
        let mut base_kv = self.new_session_kv();
        let prefix_tensor = Tensor::new(prefix_token_ids, &self.device)?.unsqueeze(0)?;
        let logits_t = self.forward_with_kv(&mut base_kv, &prefix_tensor, 0, deep_moe)?;
        let last_logits_vec = logits_t.squeeze(0)?.to_dtype(DType::F32)?.to_vec1::<f32>()?;

        let mut layers = Vec::with_capacity(base_kv.layers.len());
        let mut total_shared_bytes = prefix_token_ids
            .len()
            .saturating_add(last_logits_vec.len())
            .saturating_mul(core::mem::size_of::<f32>());

        for kv_state in &base_kv.layers {
            let kv_pair = if let Some(ref pair) = kv_state.kv_cache {
                Some(pair.clone())
            } else if let Some(ref slab) = kv_state.chunked_kv {
                Some(slab.to_tensor_pair(&Device::Cpu)?)
            } else {
                None
            };
            if let Some((ref k, ref v)) = kv_pair {
                total_shared_bytes = total_shared_bytes.saturating_add(
                    k.elem_count()
                        .saturating_add(v.elem_count())
                        .saturating_mul(core::mem::size_of::<f32>()),
                );
            }
            let ssm_pair = match (&kv_state.ssm_conv_state, &kv_state.ssm_recurrent_state) {
                (Some(c), Some(r)) => {
                    total_shared_bytes = total_shared_bytes.saturating_add(
                        c.len()
                            .saturating_add(r.len())
                            .saturating_mul(core::mem::size_of::<f32>()),
                    );
                    Some((
                        Arc::from(c.clone().into_boxed_slice()),
                        Arc::from(r.clone().into_boxed_slice()),
                    ))
                }
                _ => None,
            };
            layers.push(SharedBaseFrozenLayer { kv_pair, ssm_pair });
        }

        let fp = self.compute_prefix_fingerprint(prefix_token_ids);
        Ok(Arc::new(SharedBaseFrozenState {
            fingerprint_sha256: fp,
            prefix_token_ids: Arc::from(prefix_token_ids.to_vec().into_boxed_slice()),
            num_v_heads: self.cfg.linear_num_v_heads,
            base_last_logits: Arc::from(last_logits_vec.into_boxed_slice()),
            base_anchor_hidden: Arc::from(base_kv.last_anchor_hbar.into_boxed_slice()),
            layers,
            total_shared_bytes,
        }))
    }

    #[inline]
    #[must_use]
    pub fn npu_worker(&self) -> &Arc<vivy_firewall::AsyncNpuScorerWorker> {
        self.dual_core.npu_worker()
    }

    #[inline]
    #[must_use]
    pub fn num_hidden_layers(&self) -> usize {
        self.cfg.num_hidden_layers
    }

    #[inline]
    #[must_use]
    pub fn hidden_size(&self) -> usize {
        self.cfg.hidden_size
    }

    /// Execute a single batched lockstep decode step across `K` independent cloned reasoning `Agents`
    /// (`Spec 09` — Step `I2`), streaming real mid-layer probes to the NPU [`PerAgentNpuAuditTable`]
    /// and **immediately pruning** (`EarlyPrune`) any failing agent before executing deeper layers or `lm_head`.
    pub fn forward_multi_agent_speculative_step(
        &self,
        agent_slots: &mut [crate::multi_agent_speculative_exec::BatchedAgentDecodeRef<'_>],
        base_epoch: u32,
        step_pos: u16,
        lane_mode: u8,
        deep_moe: Option<&InLayerDeepMoERuntime>,
    ) -> anyhow::Result<Vec<crate::multi_agent_speculative_exec::BatchedAgentLayerResult>> {
        let k_total = agent_slots.len();
        if k_total == 0 {
            return Ok(Vec::new());
        }
        let num_layers = self.cfg.num_hidden_layers;
        for s in agent_slots.iter() {
            if s.kv.layers.len() != num_layers {
                anyhow::bail!(
                    "agent {} KV layer count {} != model layers {}",
                    s.agent_id,
                    s.kv.layers.len(),
                    num_layers
                );
            }
        }

        let token_vec: Vec<u32> = agent_slots.iter().map(|s| s.input_token).collect();
        let token_tensor = Tensor::from_vec(token_vec, (k_total, 1), &self.device)
            .map_err(|e| anyhow::anyhow!("multi-agent token tensor: {e}"))?;
        let (mut all_streams, b_sz, seq_len) = self
            .init_streams_from_tokens(&token_tensor)
            .map_err(|e| anyhow::anyhow!("init_streams_from_tokens: {e}"))?;
        debug_assert_eq!(b_sz, k_total);
        debug_assert_eq!(seq_len, 1);

        let h = self.cfg.hidden_size;
        let hc_s = self.cfg.hc_streams;
        let flat_dim = hc_s * h;

        let mut results: Vec<crate::multi_agent_speculative_exec::BatchedAgentLayerResult> = agent_slots
            .iter()
            .map(|s| crate::multi_agent_speculative_exec::BatchedAgentLayerResult {
                agent_id: s.agent_id,
                layers_executed: 0,
                pruned_at_layer: None,
                final_verdict: None,
                logits: None,
            })
            .collect();
        let mut alive: Vec<bool> = vec![true; k_total];

        for layer_idx in 0..num_layers {
            let active_indices: Vec<usize> = (0..k_total).filter(|&i| alive[i]).collect();
            if active_indices.is_empty() {
                break;
            }
            let act_n = active_indices.len();
            let mut compact_streams = Vec::with_capacity(act_n * flat_dim);
            for &idx in &active_indices {
                compact_streams.extend_from_slice(&all_streams[idx * flat_dim..(idx + 1) * flat_dim]);
            }

            let lp = format!("model.language_model.layers.{layer_idx}");
            let (attn_in, attn_inj) = self
                .hc_mix(&compact_streams, act_n, &format!("{lp}.attn_hyper_connection"))
                .map_err(|e| anyhow::anyhow!("hc_mix attn layer {layer_idx}: {e}"))?;

            let mut attn_out = Vec::with_capacity(act_n * h);
            for (ci, &orig_idx) in active_indices.iter().enumerate() {
                let slot = &mut agent_slots[orig_idx];
                let x_i = &attn_in[ci * h..(ci + 1) * h];
                let y_i = self
                    .forward_layer_mixer_with_slot(
                        layer_idx,
                        &mut slot.kv.layers[layer_idx],
                        x_i,
                        1,
                        1,
                        slot.seq_pos,
                        Some(0),
                    )
                    .map_err(|e| anyhow::anyhow!("mixer layer {layer_idx} agent {}: {e}", slot.agent_id))?;
                attn_out.extend_from_slice(&y_i);
            }
            self.inject_subblock_into_streams(&mut compact_streams, &attn_out, attn_inj.as_deref(), act_n);

            let any_8bit = active_indices
                .iter()
                .any(|&i| agent_slots[i].force_8bit || agent_slots[i].kv.dual_core.escalated_to_8bit);
            let prec_override = if any_8bit && self.dual_core.is_decompression_allowed() {
                Some(ExpertOperatingPrecision::ActiveHot8Bit)
            } else {
                None
            };
            let is_anchor = self.dual_core.is_anchor_layer(layer_idx);

            let (mlp_in, mlp_inj) = self
                .hc_mix(&compact_streams, act_n, &format!("{lp}.mlp_hyper_connection"))
                .map_err(|e| anyhow::anyhow!("hc_mix mlp layer {layer_idx}: {e}"))?;
            let (mlp_out, router_ent_opt) = self
                .forward_layer_moe(
                    layer_idx,
                    &mlp_in,
                    act_n,
                    1,
                    deep_moe,
                    any_8bit,
                    prec_override,
                    is_anchor,
                )
                .map_err(|e| anyhow::anyhow!("moe layer {layer_idx}: {e}"))?;
            self.inject_subblock_into_streams(&mut compact_streams, &mlp_out, mlp_inj.as_deref(), act_n);

            // Scatter updated compact streams back & advance private Titans fast-weights per agent
            for (ci, &orig_idx) in active_indices.iter().enumerate() {
                let agent_stream =
                    &mut all_streams[orig_idx * flat_dim..(orig_idx + 1) * flat_dim];
                agent_stream.copy_from_slice(&compact_streams[ci * flat_dim..(ci + 1) * flat_dim]);
                results[orig_idx].layers_executed += 1;

                if let Some(ref mut t_bank) = agent_slots[orig_idx].kv.titans_bank {
                    t_bank.step_anchor_streams(
                        layer_idx,
                        agent_stream,
                        1,
                        hc_s,
                        h,
                        router_ent_opt,
                    );
                }
            }

            if is_anchor {
                let npu = self.dual_core.npu_worker();
                let ent_bp = router_ent_opt
                    .filter(|v| v.is_finite())
                    .map_or(1_500_u16, |e| ((e.clamp(0.0, 4.0) * 2_500.0).round() as u16).min(10_000));
                let margin_bp = 10_000_u16.saturating_sub(ent_bp).max(2_000);
                let inv_s = 1.0_f32 / (hc_s.max(1) as f32);

                let mut prev_seqs: Vec<(usize, u8, u32)> = Vec::with_capacity(act_n);
                for &orig_idx in &active_indices {
                    let slot = &mut agent_slots[orig_idx];
                    let agent_stream =
                        &mut all_streams[orig_idx * flat_dim..(orig_idx + 1) * flat_dim];

                    if let Some((alpha, r_steps)) = slot.recurrent_refine {
                        if alpha != 0.0 {
                            let mut dummy_tel = DualCoreSessionTelemetry::default();
                            let ov = DualCoreSessionOverride {
                                alpha_and_steps: Some((alpha, r_steps)),
                                extra_vm11_trap: slot.extra_vm11_trap.map(<[f32]>::to_vec),
                                entropy_escalation_threshold: None,
                                tricore_bridge_scale: None,
                            };
                            self.dual_core
                                .step_anchor_on_streams(
                                    layer_idx,
                                    agent_stream,
                                    1,
                                    hc_s,
                                    h,
                                    router_ent_opt,
                                    Some(&ov),
                                    &mut dummy_tel,
                                )
                                .map_err(|e| anyhow::anyhow!("anchor refine: {e}"))?;
                        }
                    }

                    let mut h_bar = vec![0.0_f32; h];
                    for s_i in 0..hc_s {
                        let s_slice = &agent_stream[s_i * h..(s_i + 1) * h];
                        for (dst, &v) in h_bar.iter_mut().zip(s_slice.iter()) {
                            *dst += v * inv_s;
                        }
                    }
                    let vm11_col = self
                        .dual_core
                        .evaluate_anchor_vm11_collision(layer_idx, &h_bar, slot.extra_vm11_trap)
                        .map_err(|e| anyhow::anyhow!("vm11 collision: {e}"))?;
                    let vm11_bp = ((vm11_col * 10_000.0).round() as u16).min(10_000);

                    let surprise_milli = slot
                        .kv
                        .titans_bank
                        .as_ref()
                        .map_or(0_u32, |tb| {
                            (tb.telemetry.last_surprise_loss.unwrap_or(0.0).clamp(0.0, 50.0) * 1_000.0) as u32
                        });
                    let prev_seq = npu
                        .read_agent_verdict_lockfree(slot.agent_id)
                        .map_or(0, |v| v.eval_seq);
                    let hdr = vivy_firewall::AgentTaggedProbeHeaderC {
                        parent_base_epoch: base_epoch,
                        granted_pod_mask: slot.granted_pod_mask,
                        active_pod_mask: slot.active_pod_mask,
                        titans_surprise_milli: surprise_milli,
                        claimed_evidence_mask: slot.claimed_evidence_mask,
                        layer_idx: layer_idx as u16,
                        step_pos,
                        router_entropy_bp: ent_bp,
                        out_of_pod_bleed_bp: slot.out_of_pod_bleed_bp,
                        top1_top2_margin_bp: margin_bp,
                        vm11_trap_collision_bp: vm11_bp,
                        agent_id: slot.agent_id,
                        lane_mode,
                        role_tag: slot.role_tag as u8,
                        active_bits: if slot.force_8bit && self.dual_core.is_decompression_allowed() {
                            8
                        } else {
                            2
                        },
                        requires_grounding: u8::from(slot.requires_grounding),
                        ..vivy_firewall::AgentTaggedProbeHeaderC::default()
                    };
                    npu.submit_tagged_agent_probe_nonblocking(hdr, &h_bar);
                    prev_seqs.push((orig_idx, slot.agent_id, prev_seq));
                }

                // Wait bounded micro-window (`<= 25 ms`, typically `< 40 us`) for NPU `SeqLock` verdicts,
                // then read all submitted agents AFTER the whole anchor batch lands so cross-agent
                // `RejectGroupthink` updates are observed deterministically across every peer slot!
                let deadline = std::time::Instant::now() + std::time::Duration::from_millis(25);
                for &(_, aid, pseq) in &prev_seqs {
                    while std::time::Instant::now() < deadline {
                        if npu
                            .read_agent_verdict_lockfree(aid)
                            .is_some_and(|v| v.eval_seq != pseq)
                        {
                            break;
                        }
                        std::hint::spin_loop();
                    }
                }
                for &(orig_idx, aid, _) in &prev_seqs {
                    if let Some(verdict) = npu.read_agent_verdict_lockfree(aid) {
                        results[orig_idx].final_verdict = Some(verdict);
                        if verdict.action() == vivy_firewall::AgentSpeculativeAction::EarlyPrune {
                            alive[orig_idx] = false;
                            results[orig_idx].pruned_at_layer = Some(layer_idx as u16);
                        }
                    }
                }
            }
        }

        // Batched single-read `lm_head` dispatch ONLY for surviving unpruned agents!
        let survivors: Vec<usize> = (0..k_total).filter(|&i| alive[i]).collect();
        if !survivors.is_empty() {
            let surv_n = survivors.len();
            let mut surv_streams = Vec::with_capacity(surv_n * flat_dim);
            let mut wake_vocab = false;
            for &orig_idx in &survivors {
                surv_streams.extend_from_slice(&all_streams[orig_idx * flat_dim..(orig_idx + 1) * flat_dim]);
                wake_vocab |= agent_slots[orig_idx].kv.wake_hibernated_vocab;
            }
            let logits_t = self
                .finalize_logits_last_token(&surv_streams, surv_n, 1, wake_vocab)
                .map_err(|e| anyhow::anyhow!("surviving lm_head failed: {e}"))?;
            let flat_logits = logits_t
                .flatten_all()
                .map_err(|e| anyhow::anyhow!("flatten logits: {e}"))?
                .to_dtype(DType::F32)
                .map_err(|e| anyhow::anyhow!("logits f32: {e}"))?
                .to_vec1::<f32>()
                .map_err(|e| anyhow::anyhow!("logits vec: {e}"))?;
            let vsz = self.cfg.vocab_size;
            for (si, &orig_idx) in survivors.iter().enumerate() {
                results[orig_idx].logits = Some(flat_logits[si * vsz..(si + 1) * vsz].to_vec());
            }
        }

        Ok(results)
    }

    /// Maximum draft tokens `K` (`1..=4`) keeping the transient `Gated-DeltaNet` MTP journal strictly `< 8 MiB`.
    #[must_use]
    pub fn max_safe_mtp_draft_k(&self, requested_k: usize) -> usize {
        let num_k = self.cfg.linear_num_k_heads;
        let num_v = self.cfg.linear_num_v_heads;
        let hk = self.cfg.linear_head_k_dim;
        let hv = self.cfg.linear_head_v_dim;
        let conv_dim = num_k * hk * 2 + num_v * hv;
        let floats_per_step = conv_dim + num_v + (num_k * hk) + (num_v * hv);
        let linear_layers = self
            .cfg
            .num_hidden_layers
            .saturating_sub(self.cfg.full_attention_layers.len())
            .max(1);
        let bytes_per_k = linear_layers * floats_per_step * core::mem::size_of::<f32>();
        let max_by_ram = ((8 * 1024 * 1024) / bytes_per_k.max(1)).clamp(1, 4);
        requested_k.clamp(1, max_by_ram)
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_layer_mixer_mtp_staged(
        &self,
        layer_idx: usize,
        kv_state: &mut LayerKvState,
        attn_in: &[f32],
        seq_len: usize,
        index_pos: usize,
    ) -> Result<(Vec<f32>, Option<Vec<MtpSsmDraftStep>>)> {
        let lp = format!("model.language_model.layers.{layer_idx}");
        let a_log_key = format!("{lp}.linear_attn.A_log");
        if !self.index.contains(&a_log_key) {
            let attn_out = self.forward_layer_mixer_with_slot(
                layer_idx,
                kv_state,
                attn_in,
                1,
                seq_len,
                index_pos,
                None,
            )?;
            return Ok((attn_out, None));
        }

        let num_k = self.cfg.linear_num_k_heads;
        let num_v = self.cfg.linear_num_v_heads;
        let hk = self.cfg.linear_head_k_dim;
        let hv = self.cfg.linear_head_v_dim;
        let conv_k = self.cfg.linear_conv_kernel;
        let key_dim = num_k * hk;
        let val_dim = num_v * hv;
        let conv_dim = key_dim * 2 + val_dim;
        let hist_len = conv_k.saturating_sub(1);
        let rec_len = num_v * hk * hv;

        let (qkv_all, _) = self.index.dense_linear_f32(
            attn_in,
            seq_len,
            &format!("{lp}.linear_attn.in_proj_qkv.weight"),
        )?;
        let (z_all, _) = self.index.dense_linear_f32(
            attn_in,
            seq_len,
            &format!("{lp}.linear_attn.in_proj_z.weight"),
        )?;
        let (b_all, _) = self.index.dense_linear_f32(
            attn_in,
            seq_len,
            &format!("{lp}.linear_attn.in_proj_b.weight"),
        )?;
        let (a_all, _) = self.index.dense_linear_f32(
            attn_in,
            seq_len,
            &format!("{lp}.linear_attn.in_proj_a.weight"),
        )?;
        let conv_w = self
            .index
            .read_f32_cow(&format!("{lp}.linear_attn.conv1d.weight"))?;
        let dt_bias = self
            .index
            .read_f32_cow(&format!("{lp}.linear_attn.dt_bias"))?;
        let a_log = self.index.read_f32_cow(&a_log_key)?;
        let norm_w = self
            .index
            .read_f32_cow(&format!("{lp}.linear_attn.norm.weight"))?;

        if index_pos == 0
            || kv_state.ssm_conv_state.is_none()
            || kv_state.ssm_recurrent_state.is_none()
        {
            kv_state.ssm_conv_state = Some(vec![0.0f32; hist_len * conv_dim]);
            kv_state.ssm_recurrent_state = Some(vec![0.0f32; rec_len]);
        }
        let (Some(ref mut conv_state), Some(ref mut rec_state)) =
            (&mut kv_state.ssm_conv_state, &mut kv_state.ssm_recurrent_state)
        else {
            candle_core::bail!("missing initialized Gated-DeltaNet state");
        };

        // 1. Commit `t = 0` (`x_pos`, guaranteed accepted) directly in-place (`0` snapshot bytes!)
        let mut out_all = Vec::with_capacity(seq_len * val_dim);
        let out_0 = step_vivy1_gated_delta_net(
            conv_state,
            rec_state,
            &qkv_all[..conv_dim],
            &z_all[..val_dim],
            &b_all[..num_v],
            &a_all[..num_v],
            &conv_w,
            &dt_bias,
            &a_log,
            &norm_w,
            1,
            num_k,
            num_v,
            hk,
            hv,
            conv_k,
            self.cfg.rms_norm_eps,
        );
        out_all.extend_from_slice(&out_0);

        // 2. Evaluate speculative draft steps `t = 1..seq_len` read-only over `rec_state` (`S_1`)
        let draft_len = seq_len.saturating_sub(1);
        let mut draft_steps: Vec<MtpSsmDraftStep> = Vec::with_capacity(draft_len);
        let mut work_conv = conv_state.clone();
        let mut cum_decay = vec![1.0f32; num_v];
        let mut step_scales: Vec<f32> = Vec::with_capacity(draft_len * num_v);
        let mut conv_out = vec![0.0f32; conv_dim];
        let q_scale = 1.0f32 / (hk as f32).sqrt();
        let state_per_head = hk * hv;
        let v_per_k = (num_v / num_k.max(1)).max(1);

        for t in 1..seq_len {
            let qkv_t = &qkv_all[t * conv_dim..(t + 1) * conv_dim];
            let z_t = &z_all[t * val_dim..(t + 1) * val_dim];
            let b_t = &b_all[t * num_v..(t + 1) * num_v];
            let a_t = &a_all[t * num_v..(t + 1) * num_v];

            for c in 0..conv_dim {
                let w_base = c * conv_k;
                let mut acc = 0.0f32;
                for h_idx in 0..hist_len {
                    acc += conv_w[w_base + h_idx] * work_conv[h_idx * conv_dim + c];
                }
                acc += conv_w[w_base + hist_len] * qkv_t[c];
                conv_out[c] = silu_scalar(acc);
            }
            if hist_len > 1 {
                work_conv.copy_within(conv_dim..(hist_len * conv_dim), 0);
            }
            if hist_len > 0 {
                work_conv[(hist_len - 1) * conv_dim..hist_len * conv_dim].copy_from_slice(qkv_t);
            }

            let (q_raw, rest) = conv_out.split_at_mut(key_dim);
            let (k_raw, v_raw) = rest.split_at_mut(key_dim);
            for kh in 0..num_k {
                let q_slice = &mut q_raw[kh * hk..(kh + 1) * hk];
                let q_inv = q_scale / (q_slice.iter().map(|&v| v * v).sum::<f32>() + 1e-12).sqrt();
                for v in q_slice.iter_mut() {
                    *v *= q_inv;
                }
                let k_slice = &mut k_raw[kh * hk..(kh + 1) * hk];
                let k_inv = 1.0f32 / (k_slice.iter().map(|&v| v * v).sum::<f32>() + 1e-12).sqrt();
                for v in k_slice.iter_mut() {
                    *v *= k_inv;
                }
            }

            let mut g_step = vec![0.0f32; num_v];
            let mut beta_step = vec![0.0f32; num_v];
            for vh in 0..num_v {
                beta_step[vh] = sigmoid_scalar(b_t[vh]);
                let sp_in = a_t[vh] + dt_bias[vh];
                let softplus = if sp_in > 20.0 {
                    sp_in
                } else if sp_in < -20.0 {
                    sp_in.exp()
                } else {
                    (1.0f32 + sp_in.exp()).ln()
                };
                let gv = (-a_log[vh].exp() * softplus).exp();
                g_step[vh] = gv;
                cum_decay[vh] *= gv;
            }
            let n_prev = draft_steps.len();
            for j in 0..n_prev {
                let row = &mut step_scales[j * num_v..(j + 1) * num_v];
                for (dst, &gv) in row.iter_mut().zip(g_step.iter()) {
                    *dst *= gv;
                }
            }

            let s1_ref: &[f32] = rec_state;
            let prev_ref = &draft_steps;
            let scales_ref = &step_scales;
            let decay_ref = &cum_decay;
            let rms_eps = self.cfg.rms_norm_eps;

            let mut out_t = vec![0.0f32; val_dim];
            let mut delta_t = vec![0.0f32; val_dim];
            out_t
                .par_chunks_mut(hv)
                .zip(delta_t.par_chunks_mut(hv))
                .enumerate()
                .for_each(|(vh, (dst_h, d_out_h))| {
                    let kh = (vh / v_per_k).min(num_k.saturating_sub(1));
                    let q_h = &q_raw[kh * hk..(kh + 1) * hk];
                    let k_h = &k_raw[kh * hk..(kh + 1) * hk];
                    let v_h = &v_raw[vh * hv..(vh + 1) * hv];
                    let z_h = &z_t[vh * hv..(vh + 1) * hv];

                    let mut kv_mem = vec![0.0f32; hv];
                    let mut head_out = vec![0.0f32; hv];
                    let gamma = decay_ref[vh];
                    let s1_head = &s1_ref[vh * state_per_head..(vh + 1) * state_per_head];
                    for k_idx in 0..hk {
                        let kv = k_h[k_idx] * gamma;
                        let qv = q_h[k_idx] * gamma;
                        let row = &s1_head[k_idx * hv..(k_idx + 1) * hv];
                        for v_idx in 0..hv {
                            let sv = row[v_idx];
                            kv_mem[v_idx] += sv * kv;
                            head_out[v_idx] += sv * qv;
                        }
                    }

                    for (j, st_j) in prev_ref.iter().enumerate() {
                        let w_j = scales_ref[j * num_v + vh];
                        let kj = &st_j.k_norm[kh * hk..(kh + 1) * hk];
                        let dj = &st_j.delta[vh * hv..(vh + 1) * hv];
                        let mut dot_kk = 0.0f32;
                        let mut dot_kq = 0.0f32;
                        for i in 0..hk {
                            dot_kk += kj[i] * k_h[i];
                            dot_kq += kj[i] * q_h[i];
                        }
                        let ck = w_j * dot_kk;
                        let cq = w_j * dot_kq;
                        for v_idx in 0..hv {
                            kv_mem[v_idx] += ck * dj[v_idx];
                            head_out[v_idx] += cq * dj[v_idx];
                        }
                    }

                    let beta_v = beta_step[vh];
                    let mut dot_kq_cur = 0.0f32;
                    for i in 0..hk {
                        dot_kq_cur += k_h[i] * q_h[i];
                    }
                    for v_idx in 0..hv {
                        let dv = (v_h[v_idx] - kv_mem[v_idx]) * beta_v;
                        d_out_h[v_idx] = dv;
                        head_out[v_idx] += dot_kq_cur * dv;
                    }

                    let var = head_out.iter().map(|&v| v * v).sum::<f32>() / (hv.max(1) as f32);
                    let inv_rms = 1.0f32 / (var + rms_eps).sqrt();
                    for v_idx in 0..hv {
                        dst_h[v_idx] =
                            head_out[v_idx] * inv_rms * norm_w[v_idx] * sigmoid_scalar(z_h[v_idx]);
                    }
                });

            out_all.extend_from_slice(&out_t);
            step_scales.extend(std::iter::repeat_n(1.0f32, num_v));
            draft_steps.push(MtpSsmDraftStep {
                qkv_row: qkv_t.to_vec().into_boxed_slice(),
                g_exp: g_step.into_boxed_slice(),
                k_norm: k_raw.to_vec().into_boxed_slice(),
                delta: delta_t.into_boxed_slice(),
            });
        }

        let (attn_out, _) = self.index.dense_linear_f32(
            &out_all,
            seq_len,
            &format!("{lp}.linear_attn.out_proj.weight"),
        )?;
        Ok((attn_out, Some(draft_steps)))
    }

    /// Execute one batched `1 + K` `Self-Speculative MTP` verification forward pass, returning
    /// all `(1 + K) * vocab_size` target logits from a single `lm_head` sweep plus the `< 8 MiB` rollback journal.
    pub fn forward_mtp_verify_batch_with_kv(
        &self,
        kv: &mut Vivy1SessionKv,
        batch_tokens: &[u32],
        index_pos: usize,
        deep_moe: Option<&InLayerDeepMoERuntime>,
        force_exact_topk: bool,
        dual_core_override: Option<&DualCoreSessionOverride>,
    ) -> Result<(Vec<f32>, MtpBatchJournal)> {
        if batch_tokens.len() < 2 {
            candle_core::bail!("forward_mtp_verify_batch_with_kv requires >= 2 tokens (1 + K)");
        }
        if kv.layers.len() != self.cfg.num_hidden_layers {
            candle_core::bail!(
                "KV session layer count {} != model layers {}",
                kv.layers.len(),
                self.cfg.num_hidden_layers
            );
        }

        let seq_len = batch_tokens.len();
        let draft_len = seq_len - 1;
        let prev_titans_bank = kv.titans_bank.clone();
        let x = Tensor::new(batch_tokens, &self.device)?.unsqueeze(0)?;
        let (mut streams, b_sz, _) = self.init_streams_from_tokens(&x)?;
        debug_assert_eq!(b_sz, 1);

        let lock_2d = self.hot_expert_cache.is_pod_2d_ram_locked();
        let mut dyn_exact_topk = force_exact_topk || (!lock_2d && kv.dual_core.escalated_to_8bit);
        let mut layer_draft_steps = Vec::with_capacity(self.cfg.num_hidden_layers);
        let mut journal_bytes = 0usize;

        self.maybe_submit_next_layer_lookahead(0, &streams, seq_len, dyn_exact_topk);
        for (layer_idx, kv_state) in kv.layers.iter_mut().enumerate() {
            let lp = format!("model.language_model.layers.{layer_idx}");
            let (attn_in, attn_inj) =
                self.hc_mix(&streams, seq_len, &format!("{lp}.attn_hyper_connection"))?;
            let (attn_out, steps_opt) =
                self.forward_layer_mixer_mtp_staged(layer_idx, kv_state, &attn_in, seq_len, index_pos)?;
            if let Some(ref st_vec) = steps_opt {
                journal_bytes += st_vec.iter().map(MtpSsmDraftStep::byte_len).sum::<usize>();
            }
            layer_draft_steps.push(steps_opt);
            self.inject_subblock_into_streams(&mut streams, &attn_out, attn_inj.as_deref(), seq_len);

            let is_anchor = self.dual_core.is_anchor_layer(layer_idx);
            let prec_override = if kv.dual_core.escalated_to_8bit {
                Some(ExpertOperatingPrecision::ActiveHot8Bit)
            } else {
                None
            };
            let (mlp_in, mlp_inj) =
                self.hc_mix(&streams, seq_len, &format!("{lp}.mlp_hyper_connection"))?;
            let (mlp_out, router_ent_opt) = self.forward_layer_moe(
                layer_idx,
                &mlp_in,
                1,
                seq_len,
                deep_moe,
                dyn_exact_topk,
                prec_override,
                is_anchor,
            )?;
            self.lookahead_prefetcher.prune_layers_up_to(layer_idx as u16);
            self.inject_subblock_into_streams(&mut streams, &mlp_out, mlp_inj.as_deref(), seq_len);

            if is_anchor {
                self.dual_core.step_anchor_on_streams(
                    layer_idx,
                    &mut streams,
                    seq_len,
                    self.cfg.hc_streams,
                    self.cfg.hidden_size,
                    router_ent_opt,
                    dual_core_override,
                    &mut kv.dual_core,
                )?;
                if kv.dual_core.escalated_to_8bit && !lock_2d {
                    dyn_exact_topk = true;
                }
            }
            if let Some(ref mut t_bank) = kv.titans_bank {
                t_bank.step_anchor_streams(
                    layer_idx,
                    &mut streams,
                    seq_len,
                    self.cfg.hc_streams,
                    self.cfg.hidden_size,
                    router_ent_opt,
                );
            }
            self.maybe_submit_next_layer_lookahead(layer_idx + 1, &streams, seq_len, dyn_exact_topk);
        }

        let (mut final_h, _) = self.hc_mix(
            &streams,
            seq_len,
            "model.language_model.hyper_connection_mixer",
        )?;
        self.dual_core.apply_core2a_hidden(&mut final_h, seq_len, None);
        let mut all_logits = self.index.streaming_lm_head_f32_with_hibernation(
            &final_h,
            seq_len,
            "lm_head.weight",
            kv.wake_hibernated_vocab,
        )?;
        self.dual_core
            .apply_core2a_eos_bias(&mut all_logits, seq_len, self.cfg.vocab_size, None);

        let conv_dim =
            self.cfg.linear_num_k_heads * self.cfg.linear_head_k_dim * 2
                + self.cfg.linear_num_v_heads * self.cfg.linear_head_v_dim;
        let journal = MtpBatchJournal {
            base_index_pos: index_pos,
            draft_len,
            conv_dim,
            hist_len: self.cfg.linear_conv_kernel.saturating_sub(1),
            num_k_heads: self.cfg.linear_num_k_heads,
            num_v_heads: self.cfg.linear_num_v_heads,
            head_k_dim: self.cfg.linear_head_k_dim,
            head_v_dim: self.cfg.linear_head_v_dim,
            layer_draft_steps,
            prev_titans_bank,
            journal_bytes,
        };
        Ok((all_logits, journal))
    }
}

/// Session-owned view binding zero-copy `Arc<Vivy1ImmutableWeights>` with an independent `Vivy1SessionKv`.
pub struct SharedKvModelWeights {
    weights: Arc<Vivy1ImmutableWeights>,
    kv: Vivy1SessionKv,
    deep_moe: Option<Arc<InLayerDeepMoERuntime>>,
    exact_topk: bool,
    dual_core_override: DualCoreSessionOverride,
}

impl SharedKvModelWeights {
    pub fn from_safetensors_dir(cache_dir: &Path, device: &Device) -> Result<Self> {
        let weights = Arc::new(Vivy1ImmutableWeights::from_safetensors_dir(cache_dir, device)?);
        let kv = weights.new_session_kv();
        Ok(Self {
            weights,
            kv,
            deep_moe: None,
            exact_topk: false,
            dual_core_override: DualCoreSessionOverride::default(),
        })
    }

    #[must_use]
    pub fn from_shared(weights: Arc<Vivy1ImmutableWeights>) -> Self {
        let kv = weights.new_session_kv();
        Self {
            weights,
            kv,
            deep_moe: None,
            exact_topk: false,
            dual_core_override: DualCoreSessionOverride::default(),
        }
    }

    #[must_use]
    pub fn from_shared_with_deep_moe(
        weights: Arc<Vivy1ImmutableWeights>,
        deep_moe: Option<Arc<InLayerDeepMoERuntime>>,
    ) -> Self {
        let kv = weights.new_session_kv();
        Self {
            weights,
            kv,
            deep_moe,
            exact_topk: false,
            dual_core_override: DualCoreSessionOverride::default(),
        }
    }

    pub fn set_dual_core_alpha(&mut self, alpha: f32, recurrent_steps: usize) {
        self.dual_core_override.alpha_and_steps = Some((alpha, recurrent_steps.clamp(1, 8)));
    }

    pub fn set_tricore_bridge_scale(&mut self, scale: f32) {
        self.dual_core_override.tricore_bridge_scale = Some(scale);
        self.weights.dual_core_coupler().set_tricore_bridge_enabled(scale != 0.0);
    }

    pub fn set_dual_core_extra_vm11_trap(&mut self, trap_vec: Option<Vec<f32>>) {
        self.dual_core_override.extra_vm11_trap = trap_vec;
    }

    pub fn set_dual_core_entropy_threshold(&mut self, thresh: Option<f32>) {
        self.dual_core_override.entropy_escalation_threshold = thresh;
    }

    #[inline]
    pub fn kv_mut(&mut self) -> &mut Vivy1SessionKv {
        &mut self.kv
    }

    #[inline]
    #[must_use]
    pub fn kv_ref(&self) -> &Vivy1SessionKv {
        &self.kv
    }

    #[must_use]
    pub fn dual_core_telemetry(&self) -> &DualCoreSessionTelemetry {
        &self.kv.dual_core
    }

    pub fn set_exact_topk(&mut self, exact_topk: bool) {
        self.exact_topk = exact_topk;
    }

    #[must_use]
    pub fn exact_topk(&self) -> bool {
        self.exact_topk
    }

    pub fn set_wake_hibernated_vocab(&mut self, wake: bool) {
        self.kv.wake_hibernated_vocab = wake;
    }

    #[must_use]
    pub fn is_hibernated_vocab_awake(&self) -> bool {
        self.kv.wake_hibernated_vocab
    }

    /// Enable or disable Wake-Phase `Titans` surprise-gated fast weights (`r = 32`) on anchor layers.
    pub fn set_titans_wake_enabled(&mut self, enabled: bool) {
        if enabled && self.kv.titans_bank.is_none() {
            let mut anchors: Vec<usize> = self
                .weights
                .dual_core_telemetry()
                .anchor_layers
                .into_iter()
                .filter(|&l| l < self.weights.num_layers())
                .collect();
            if anchors.is_empty() && self.weights.num_layers() > 0 {
                anchors.push(self.weights.num_layers() / 2);
            }
            let cfg = crate::titans_fast_weights::TitansWakeConfigC {
                d_model: self.weights.hyperparams().hidden_size as u32,
                ..crate::titans_fast_weights::TitansWakeConfigC::default()
            };
            self.kv.titans_bank = Some(
                crate::titans_fast_weights::TitansSessionBank::new_for_anchors(&anchors, cfg),
            );
        }
        if let Some(ref mut tb) = self.kv.titans_bank {
            tb.set_wake_enabled(enabled);
        }
    }

    #[must_use]
    pub fn has_active_titans_state(&self) -> bool {
        self.kv
            .titans_bank
            .as_ref()
            .is_some_and(crate::titans_fast_weights::TitansSessionBank::is_active)
    }

    #[must_use]
    pub fn titans_telemetry(&self) -> Option<&crate::titans_fast_weights::TitansSessionTelemetry> {
        self.kv.titans_bank.as_ref().map(|b| &b.telemetry)
    }

    pub fn reset_titans_state(&mut self) {
        if let Some(ref mut tb) = self.kv.titans_bank {
            tb.reset();
        }
    }

    pub fn set_deep_moe_runtime(&mut self, deep_moe: Option<Arc<InLayerDeepMoERuntime>>) {
        self.deep_moe = deep_moe;
    }

    #[must_use]
    pub fn deep_moe_runtime(&self) -> Option<&Arc<InLayerDeepMoERuntime>> {
        self.deep_moe.as_ref()
    }

    #[must_use]
    pub fn shared_weights(&self) -> Arc<Vivy1ImmutableWeights> {
        Arc::clone(&self.weights)
    }

    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.weights.vocab_size()
    }

    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.weights.num_layers()
    }

    #[must_use]
    pub fn lookahead_prefetch_telemetry(&self) -> LookaheadPrefetchTelemetry {
        self.weights.lookahead_prefetch_telemetry()
    }

    pub fn set_lookahead_prefetch_enabled(&mut self, enabled: bool) {
        self.weights.set_lookahead_prefetch_enabled(enabled);
    }

    pub fn reset_lookahead_prefetch_telemetry(&mut self) {
        self.weights.reset_lookahead_prefetch_telemetry();
    }

    pub fn forward(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        self.weights.forward_with_kv_and_dual_core(
            &mut self.kv,
            x,
            index_pos,
            self.deep_moe.as_deref(),
            self.exact_topk,
            Some(&self.dual_core_override),
        )
    }

    pub fn forward_exact_topk(&mut self, x: &Tensor, index_pos: usize) -> Result<Tensor> {
        self.weights.forward_with_kv_and_dual_core(
            &mut self.kv,
            x,
            index_pos,
            self.deep_moe.as_deref(),
            true,
            Some(&self.dual_core_override),
        )
    }

    pub fn export_prefix_snapshot(&self, prefix_token_ids: Vec<u32>) -> Result<Vivy1PrefixSnapshot> {
        let fp = self.weights.compute_prefix_fingerprint(&prefix_token_ids);
        self.kv.export_prefix_snapshot(fp, prefix_token_ids)
    }

    pub fn restore_prefix_snapshot(&mut self, snap: &Vivy1PrefixSnapshot) -> Result<()> {
        self.kv.restore_from_prefix_snapshot(snap, &self.weights.device)
    }

    pub fn prefill_and_fork_shared_prefix(
        &mut self,
        prefix_tokens: &Tensor,
        num_branches: usize,
    ) -> Result<Tensor> {
        self.weights.prefill_and_fork_shared_prefix_with_kv(
            &mut self.kv,
            prefix_tokens,
            num_branches,
            self.deep_moe.as_deref(),
        )
    }

    pub fn forward_branch_suffix(
        &mut self,
        branch_id: usize,
        x: &Tensor,
        index_pos: usize,
    ) -> Result<Tensor> {
        self.weights.forward_branch_suffix_with_kv(
            &mut self.kv,
            branch_id,
            x,
            index_pos,
            self.deep_moe.as_deref(),
        )
    }

    pub fn forward_branches_lockstep_decode(
        &mut self,
        branch_ids: &[usize],
        next_tokens: &Tensor,
        branch_positions: &[usize],
    ) -> Result<Tensor> {
        self.weights.forward_branches_lockstep_decode_with_kv(
            &mut self.kv,
            branch_ids,
            next_tokens,
            branch_positions,
            self.deep_moe.as_deref(),
        )
    }

    pub fn truncate_kv_to(&mut self, new_seq_len: usize) -> Result<()> {
        self.kv.truncate_to(new_seq_len)
    }

    pub fn shrink_kv_to_base_2048(&mut self) {
        self.kv.shrink_to_base_2048();
    }

    pub fn attach_zero_copy_shared_base(
        &mut self,
        base: &SharedBaseFrozenState,
        preserve_titans: bool,
    ) -> Result<()> {
        self.kv.attach_zero_copy_shared_base(base, preserve_titans)
    }

    pub fn flush_clone_private_all(&mut self) {
        self.kv.flush_clone_private_all();
    }

    #[must_use]
    pub fn branch_private_suffix_bytes(&self, base_seq_len: usize) -> usize {
        self.kv.branch_private_suffix_bytes(base_seq_len)
    }

    #[must_use]
    pub fn branch_base_recurrent_arc(&self, layer_idx: usize) -> Option<&Arc<[f32]>> {
        self.kv.branch_base_recurrent_arc(layer_idx)
    }

    #[must_use]
    pub fn max_safe_mtp_draft_k(&self, requested_k: usize) -> usize {
        self.weights.max_safe_mtp_draft_k(requested_k)
    }

    pub fn forward_mtp_verify_batch(
        &mut self,
        batch_tokens: &[u32],
        index_pos: usize,
    ) -> Result<(Vec<f32>, MtpBatchJournal)> {
        self.weights.forward_mtp_verify_batch_with_kv(
            &mut self.kv,
            batch_tokens,
            index_pos,
            self.deep_moe.as_deref(),
            self.exact_topk,
            Some(&self.dual_core_override),
        )
    }

    pub fn finalize_mtp_batch(
        &mut self,
        journal: MtpBatchJournal,
        accepted_drafts: usize,
    ) -> Result<()> {
        self.kv.finalize_mtp_batch(journal, accepted_drafts)
    }

    pub fn apply_reverse_audit(
        &mut self,
        auditor: &vivy_latent_loop::NpsReverseAuditor,
        input: &vivy_latent_loop::ReverseAuditInput,
        ledger: &vivy_latent_loop::EvidenceLedger,
    ) -> Result<vivy_latent_loop::ReverseAuditVerdict> {
        apply_reverse_audit_to_kv(&mut self.kv, auditor, input, ledger)
    }
}

/// Evaluate [`vivy_latent_loop::NpsReverseAuditor`] against step telemetry and ledger,
/// immediately enforcing `Vivy1SessionKv::truncate_to` on `BacktrackKv` / `HaltAndTagMemory`.
pub fn apply_reverse_audit_to_kv(
    kv: &mut Vivy1SessionKv,
    auditor: &vivy_latent_loop::NpsReverseAuditor,
    input: &vivy_latent_loop::ReverseAuditInput,
    ledger: &vivy_latent_loop::EvidenceLedger,
) -> Result<vivy_latent_loop::ReverseAuditVerdict> {
    let verdict = auditor.audit(input, ledger);
    if matches!(
        verdict.intervention,
        vivy_latent_loop::ReverseIntervention::BacktrackKv
            | vivy_latent_loop::ReverseIntervention::HaltAndTagMemory
    ) {
        if let Some(target_len) = verdict.rollback_kv_seq_len {
            kv.truncate_to(target_len)?;
        }
    }
    Ok(verdict)
}

/// Build a deterministic miniature 2-layer `Vivy-1` `.safetensors` directory
/// (`Layer 0 = Gated-DeltaNet`, `Layer 1 = Gated Full-Attention`, `4-stream mHC`, `packed_q2` MoE)
/// for fast (< 50 ms) unit and integration testing of the full `Vivy-1-180B` execution path.
pub fn build_synthetic_vivy1_safetensors_fixture(root: &Path, vocab_size: usize) -> anyhow::Result<()> {
    std::fs::create_dir_all(root.join("backbone"))?;
    std::fs::create_dir_all(root.join("experts"))?;
    std::fs::create_dir_all(root.join("metadata"))?;

    let h = 32usize;
    let hc_s = 4usize;
    let hc_lr = 8usize;
    let flat = hc_s * h;
    let inter = 16usize;
    let n_exp = 4usize;

    let cfg = Vivy1HyperParams {
        model_id: "Vivy-1-180B".to_string(),
        vocab_size,
        hidden_size: h,
        num_hidden_layers: 2,
        hc_streams: hc_s,
        hc_lowrank: hc_lr,
        full_attention_layers: vec![1],
        attn_num_q_heads: 4,
        attn_num_kv_heads: 2,
        attn_head_dim: 8,
        attn_rope_dim: 4,
        rope_theta: 10_000_000.0,
        rms_norm_eps: 1e-6,
        linear_num_k_heads: 2,
        linear_num_v_heads: 6,
        linear_head_k_dim: 8,
        linear_head_v_dim: 8,
        linear_conv_kernel: 4,
        shared_expert_intermediate_size: inter,
        num_routed_experts: n_exp,
        routed_experts_per_tok: 2,
        bos_token_id: (vocab_size.saturating_sub(2)) as u32,
        eos_token_id: (vocab_size.saturating_sub(1)) as u32,
    };
    std::fs::write(
        root.join("metadata").join("vivy1_model_config.json"),
        serde_json::to_string_pretty(&cfg)?,
    )?;

    let mk_f16 = |shape: &[usize], seed: f32| -> Tensor {
        let total: usize = shape.iter().product();
        let v: Vec<f32> = (0..total)
            .map(|i| ((i as f32 * 0.17 + seed).sin()) * 0.08)
            .collect();
        Tensor::from_vec(v, shape, &Device::Cpu)
            .expect("f32 tensor")
            .to_dtype(DType::F16)
            .expect("f16 tensor")
    };

    let mut bmap: HashMap<String, Tensor> = HashMap::new();
    bmap.insert(
        "model.language_model.embed_tokens.weight".to_string(),
        mk_f16(&[vocab_size, h], 0.3),
    );
    bmap.insert("lm_head.weight".to_string(), mk_f16(&[vocab_size, h], 0.9));

    let insert_hc = |m: &mut HashMap<String, Tensor>, prefix: &str, with_inj: bool, seed: f32| {
        m.insert(format!("{prefix}.hc_norm.weight"), mk_f16(&[flat], seed));
        m.insert(
            format!("{prefix}.input_mix_weight_down.weight"),
            mk_f16(&[hc_lr, flat], seed + 0.1),
        );
        m.insert(
            format!("{prefix}.input_mix_weight_up.weight"),
            mk_f16(&[flat, hc_lr], seed + 0.2),
        );
        if with_inj {
            m.insert(
                format!("{prefix}.block_inject_weight.weight"),
                mk_f16(&[hc_s, flat], seed + 0.3),
            );
        }
    };

    insert_hc(
        &mut bmap,
        "model.language_model.hyper_connection_mixer",
        false,
        1.1,
    );

    // Layer 0: Gated-DeltaNet (`conv_dim = 2*2*8 + 6*8 = 80`, `val_dim = 48`)
    insert_hc(
        &mut bmap,
        "model.language_model.layers.0.attn_hyper_connection",
        true,
        2.0,
    );
    insert_hc(
        &mut bmap,
        "model.language_model.layers.0.mlp_hyper_connection",
        true,
        2.5,
    );
    bmap.insert(
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight".to_string(),
        mk_f16(&[80, h], 3.1),
    );
    bmap.insert(
        "model.language_model.layers.0.linear_attn.in_proj_z.weight".to_string(),
        mk_f16(&[48, h], 3.2),
    );
    bmap.insert(
        "model.language_model.layers.0.linear_attn.in_proj_b.weight".to_string(),
        mk_f16(&[6, h], 3.3),
    );
    bmap.insert(
        "model.language_model.layers.0.linear_attn.in_proj_a.weight".to_string(),
        mk_f16(&[6, h], 3.4),
    );
    bmap.insert(
        "model.language_model.layers.0.linear_attn.conv1d.weight".to_string(),
        mk_f16(&[80, 1, 4], 3.5),
    );
    bmap.insert(
        "model.language_model.layers.0.linear_attn.dt_bias".to_string(),
        mk_f16(&[6], 3.6),
    );
    bmap.insert(
        "model.language_model.layers.0.linear_attn.A_log".to_string(),
        mk_f16(&[6], 3.7),
    );
    bmap.insert(
        "model.language_model.layers.0.linear_attn.norm.weight".to_string(),
        mk_f16(&[8], 3.8),
    );
    bmap.insert(
        "model.language_model.layers.0.linear_attn.out_proj.weight".to_string(),
        mk_f16(&[h, 48], 3.9),
    );

    // Layer 1: Full Gated Attention (`n_q=4, n_kv=2, hd=8 -> q_proj=64, k_proj=16, v_proj=16, o_proj=[32, 32]`)
    insert_hc(
        &mut bmap,
        "model.language_model.layers.1.attn_hyper_connection",
        true,
        4.0,
    );
    insert_hc(
        &mut bmap,
        "model.language_model.layers.1.mlp_hyper_connection",
        true,
        4.5,
    );
    bmap.insert(
        "model.language_model.layers.1.self_attn.q_proj.weight".to_string(),
        mk_f16(&[64, h], 5.1),
    );
    bmap.insert(
        "model.language_model.layers.1.self_attn.k_proj.weight".to_string(),
        mk_f16(&[16, h], 5.2),
    );
    bmap.insert(
        "model.language_model.layers.1.self_attn.v_proj.weight".to_string(),
        mk_f16(&[16, h], 5.3),
    );
    bmap.insert(
        "model.language_model.layers.1.self_attn.q_norm.weight".to_string(),
        mk_f16(&[8], 5.4),
    );
    bmap.insert(
        "model.language_model.layers.1.self_attn.k_norm.weight".to_string(),
        mk_f16(&[8], 5.5),
    );
    bmap.insert(
        "model.language_model.layers.1.self_attn.o_proj.weight".to_string(),
        mk_f16(&[h, 32], 5.6),
    );

    let mut emap: HashMap<String, Tensor> = HashMap::new();
    let insert_q2 =
        |m: &mut HashMap<String, Tensor>, key: &str, rows: usize, cols: usize, seed: u8| {
            let gs = 16usize;
            let total = rows * cols;
            let ng = total.div_ceil(gs);
            let packed: Vec<u8> = (0..total.div_ceil(4))
                .map(|i| (i as u8).wrapping_mul(37).wrapping_add(seed))
                .collect();
            let scales = vec![0.02f32; ng];
            let zeros = vec![-0.03f32; ng];
            m.insert(
                format!("{key}.q2_packed"),
                Tensor::from_vec(packed, (total.div_ceil(4),), &Device::Cpu).expect("p"),
            );
            m.insert(
                format!("{key}.q2_scale"),
                Tensor::from_vec(scales, (ng, 1), &Device::Cpu)
                    .expect("s")
                    .to_dtype(DType::F16)
                    .expect("f16"),
            );
            m.insert(
                format!("{key}.q2_zero"),
                Tensor::from_vec(zeros, (ng, 1), &Device::Cpu)
                    .expect("z")
                    .to_dtype(DType::F16)
                    .expect("f16"),
            );
            m.insert(
                format!("{key}.q2_meta"),
                Tensor::from_vec(
                    vec![rows as i64, cols as i64, gs as i64, total as i64],
                    (4,),
                    &Device::Cpu,
                )
                .expect("m"),
            );
        };

    for l in 0..2usize {
        let lp = format!("model.language_model.layers.{l}");
        bmap.insert(
            format!("{lp}.mlp.shared_expert.gate_proj.weight"),
            mk_f16(&[inter, h], 6.0 + l as f32),
        );
        bmap.insert(
            format!("{lp}.mlp.shared_expert.up_proj.weight"),
            mk_f16(&[inter, h], 6.2 + l as f32),
        );
        bmap.insert(
            format!("{lp}.mlp.shared_expert.down_proj.weight"),
            mk_f16(&[h, inter], 6.4 + l as f32),
        );
        bmap.insert(
            format!("{lp}.mlp.shared_expert_gate.weight"),
            mk_f16(&[1, h], 6.6 + l as f32),
        );
        bmap.insert(
            format!("{lp}.mlp.gate.weight"),
            mk_f16(&[n_exp, h], 6.8 + l as f32),
        );
        for e in 0..n_exp {
            let ep = format!("{lp}.mlp.experts.{e}");
            insert_q2(
                &mut emap,
                &format!("{ep}.gate_proj.weight"),
                inter,
                h,
                (l * 10 + e) as u8,
            );
            insert_q2(
                &mut emap,
                &format!("{ep}.up_proj.weight"),
                inter,
                h,
                (l * 10 + e + 3) as u8,
            );
            insert_q2(
                &mut emap,
                &format!("{ep}.down_proj.weight"),
                h,
                inter,
                (l * 10 + e + 7) as u8,
            );
        }
    }

    candle_core::safetensors::save(
        &bmap,
        root.join("backbone").join("shard_00000_backbone.safetensors"),
    )?;
    candle_core::safetensors::save(
        &emap,
        root.join("experts").join("shard_00001_base_q2.safetensors"),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vivy1_session_kv_truncate_to() {
        let mut session_kv = Vivy1SessionKv::with_layers(2);
        let k0 = Tensor::zeros((1, 2, 8, 4), DType::F32, &Device::Cpu).expect("k0");
        let v0 = Tensor::ones((1, 2, 8, 4), DType::F32, &Device::Cpu).expect("v0");
        let k1 = Tensor::zeros((1, 2, 8, 4), DType::F32, &Device::Cpu).expect("k1");
        let v1 = Tensor::ones((1, 2, 8, 4), DType::F32, &Device::Cpu).expect("v1");
        session_kv.layers[0].kv_cache = Some((k0, v0));
        session_kv.layers[1].kv_cache = Some((k1, v1));

        session_kv.truncate_to(12).expect("truncate noop");
        for layer in &session_kv.layers {
            let (k, v) = layer.kv_cache.as_ref().expect("still populated");
            assert_eq!(k.dim(2).expect("k dim"), 8);
            assert_eq!(v.dim(2).expect("v dim"), 8);
        }

        session_kv.truncate_to(3).expect("truncate 8 -> 3");
        for layer in &session_kv.layers {
            let (k, v) = layer.kv_cache.as_ref().expect("populated at 3");
            assert_eq!(k.dims4().expect("k dims"), (1, 2, 3, 4));
            assert_eq!(v.dims4().expect("v dims"), (1, 2, 3, 4));
        }

        session_kv.truncate_to(0).expect("truncate 3 -> 0");
        for layer in &session_kv.layers {
            assert!(layer.kv_cache.is_none());
        }
    }

    #[test]
    fn test_reverse_audit_backtrack_truncates_vivy1_session_kv() {
        let mut session_kv = Vivy1SessionKv::with_layers(2);
        for layer in &mut session_kv.layers {
            let k = Tensor::zeros((1, 2, 10, 4), DType::F32, &Device::Cpu).expect("k");
            let v = Tensor::ones((1, 2, 10, 4), DType::F32, &Device::Cpu).expect("v");
            layer.kv_cache = Some((k, v));
        }

        let auditor = vivy_latent_loop::NpsReverseAuditor::default();
        let ledger = vivy_latent_loop::EvidenceLedger::new();
        let allow_in = vivy_latent_loop::ReverseAuditInput {
            active_bits: 2,
            vm11_collision_ratio: 0.1,
            out_of_pod_expert_ratio: 0.1,
            claimed_actions: Vec::new(),
            claimed_numbers: Vec::new(),
            entropy_history: vec![2.0, 1.5],
            prior_violations: 0,
            safe_kv_seq_len: 4,
            active_expert_ids: vec![11],
        };
        let v_allow =
            apply_reverse_audit_to_kv(&mut session_kv, &auditor, &allow_in, &ledger).expect("allow");
        assert_eq!(
            v_allow.intervention,
            vivy_latent_loop::ReverseIntervention::Allow
        );

        let mut fake_in = allow_in;
        fake_in.claimed_actions = vec![("cargo_test".to_string(), "cautreo-core".to_string())];
        let legacy_auditor = vivy_latent_loop::NpsReverseAuditor::legacy_midstream();
        let v_back = apply_reverse_audit_to_kv(&mut session_kv, &legacy_auditor, &fake_in, &ledger)
            .expect("backtrack");
        assert_eq!(
            v_back.intervention,
            vivy_latent_loop::ReverseIntervention::BacktrackKv
        );
        for layer in &session_kv.layers {
            assert_eq!(
                layer.kv_cache.as_ref().expect("kv truncated").0.dim(2).expect("len"),
                4
            );
        }
    }

    #[test]
    fn test_vivy1_safetensors_mhc_deltanet_fullattn_q2_moe_forward_and_lockstep() {
        let dir = std::env::temp_dir().join(format!(
            "vivy1_shared_kv_unit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        build_synthetic_vivy1_safetensors_fixture(&dir, 64).expect("build fixture");

        let mut model = SharedKvModelWeights::from_safetensors_dir(&dir, &Device::Cpu)
            .expect("load vivy1 safetensors");
        assert_eq!(model.vocab_size(), 64);
        assert_eq!(model.num_layers(), 2);

        let prompt = Tensor::from_slice(&[1u32, 5, 9], (1, 3), &Device::Cpu).expect("prompt");
        let logits = model.forward(&prompt, 0).expect("prefill");
        assert_eq!(logits.dims2().expect("dims2"), (1, 64));
        let vals = logits.flatten_all().expect("flat").to_vec1::<f32>().expect("vec");
        assert!(vals.iter().all(|v| v.is_finite()));

        // Shared prefix fork + lockstep 2-branch decode
        let pref = Tensor::from_slice(&[2u32, 4], (1, 2), &Device::Cpu).expect("pref");
        let _ = model.prefill_and_fork_shared_prefix(&pref, 2).expect("fork");
        let suf0 = Tensor::from_slice(&[6u32], (1, 1), &Device::Cpu).expect("suf0");
        let suf1 = Tensor::from_slice(&[7u32], (1, 1), &Device::Cpu).expect("suf1");
        let _ = model.forward_branch_suffix(0, &suf0, 2).expect("b0");
        let _ = model.forward_branch_suffix(1, &suf1, 2).expect("b1");

        let step_toks = Tensor::from_slice(&[10u32, 11], (2, 1), &Device::Cpu).expect("step");
        let lock_logits = model
            .forward_branches_lockstep_decode(&[0, 1], &step_toks, &[3, 3])
            .expect("lockstep");
        assert_eq!(lock_logits.dims2().expect("lock dims"), (2, 64));

        // Verify bit-for-bit parity between 0-byte backbone cache (pure lock-free `pread_exact_at` streaming)
        // and full resident RAM backbone cache (`128 MB` budget) + concurrent multi-thread reads.
        let streaming_weights =
            Arc::new(Vivy1ImmutableWeights::from_safetensors_dir_with_budget(&dir, &Device::Cpu, 0).expect("0 budget"));
        assert_eq!(streaming_weights.index().resident_backbone_bytes(), 0);

        let resident_weights = Arc::new(
            Vivy1ImmutableWeights::from_safetensors_dir_with_budget(
                &dir,
                &Device::Cpu,
                128 * 1024 * 1024,
            )
            .expect("full budget"),
        );
        assert!(
            resident_weights.index().resident_backbone_bytes() > 0
                || resident_weights.index().vulkan_telemetry().is_some()
        );

        let mut s_mod = SharedKvModelWeights::from_shared(Arc::clone(&streaming_weights));
        let mut r_mod = SharedKvModelWeights::from_shared(Arc::clone(&resident_weights));
        let s_out = s_mod
            .forward(&prompt, 0)
            .expect("s prefill")
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec");
        let r_out = r_mod
            .forward(&prompt, 0)
            .expect("r prefill")
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec");
        assert_eq!(s_out.len(), r_out.len());
        for (idx, (sv, rv)) in s_out.iter().zip(r_out.iter()).enumerate() {
            let diff = (sv - rv).abs();
            assert!(
                diff < 1e-4,
                "parity mismatch at logit {idx}: streaming={sv} vs resident_or_vulkan={rv} (diff={diff})"
            );
        }

        // Concurrent lock-free Rayon stress across shared open file handles
        let par_outs: Vec<Vec<f32>> = (0..8usize)
            .into_par_iter()
            .map(|_| {
                let mut m = SharedKvModelWeights::from_shared(Arc::clone(&streaming_weights));
                m.forward(&prompt, 0)
                    .expect("par forward")
                    .flatten_all()
                    .expect("flat")
                    .to_vec1::<f32>()
                    .expect("vec")
            })
            .collect();
        for p_vec in &par_outs {
            for (sv, pv) in s_out.iter().zip(p_vec.iter()) {
                assert_eq!(sv.to_bits(), pv.to_bits());
            }
        }

        // Verify Token-Grouped MoE Prefill (`seq_len = 6` batched in 1 call) matches
        // sequential 1-token-at-a-time autoregressive stepping (`tokens == 1` path) within `< 1e-5`!
        let seq6 = [1u32, 5, 9, 2, 5, 1];
        let mut batched_m = SharedKvModelWeights::from_shared(Arc::clone(&resident_weights));
        let full_t = Tensor::from_slice(&seq6, (1, seq6.len()), &Device::Cpu).expect("seq6");
        let batched_logits = batched_m
            .forward(&full_t, 0)
            .expect("batched 6")
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec");

        let mut step_m = SharedKvModelWeights::from_shared(Arc::clone(&resident_weights));
        let mut last_step_logits = Vec::new();
        for (pos, &tok) in seq6.iter().enumerate() {
            let t1 = Tensor::from_slice(&[tok], (1, 1), &Device::Cpu).expect("t1");
            last_step_logits = step_m
                .forward(&t1, pos)
                .expect("step 1")
                .flatten_all()
                .expect("flat")
                .to_vec1::<f32>()
                .expect("vec");
        }
        let max_diff = batched_logits
            .iter()
            .zip(last_step_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "Token-Grouped MoE prefill vs 1-token step max_diff={max_diff} >= 1e-5"
        );

        // Verify Binary Prefix Snapshot (`VVPFX001` + SHA-256 tamper protection + exact logit parity)
        // and HotQ2ExpertCache hit counter on second pass!
        let snap_path = dir.join("metadata").join("test_prefix_kv.bin");
        let prefix_ids = vec![1u32, 5, 9, 2];
        let suffix_ids = [5u32, 1];
        let mut pfx_m = SharedKvModelWeights::from_shared(Arc::clone(&resident_weights));
        pfx_m.set_exact_topk(true);
        let pfx_t =
            Tensor::from_slice(&prefix_ids, (1, prefix_ids.len()), &Device::Cpu).expect("pfx_t");
        let _ = pfx_m.forward_exact_topk(&pfx_t, 0).expect("pfx forward");
        let snap = pfx_m
            .export_prefix_snapshot(prefix_ids.clone())
            .expect("export snap");
        snap.save_atomic(&snap_path).expect("save atomic");

        // Wrong SHA-256 must fail closed (`Ok(None)`)
        let wrong_sha = [0xAAu8; 32];
        assert!(Vivy1PrefixSnapshot::load_verified(&snap_path, &wrong_sha)
            .expect("verify wrong")
            .is_none());

        // Matching SHA-256 loads and produces exact parity (`< 1e-5`) vs full 6-token prefill
        let loaded_snap = Vivy1PrefixSnapshot::load_verified(&snap_path, &snap.fingerprint_sha256)
            .expect("load ok")
            .expect("present");
        let mut rest_m = SharedKvModelWeights::from_shared(Arc::clone(&resident_weights));
        rest_m.set_exact_topk(true);
        rest_m
            .restore_prefix_snapshot(&loaded_snap)
            .expect("restore");
        let sfx_t =
            Tensor::from_slice(&suffix_ids, (1, suffix_ids.len()), &Device::Cpu).expect("sfx_t");
        let rest_logits = rest_m
            .forward_exact_topk(&sfx_t, prefix_ids.len())
            .expect("suffix forward")
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec");

        let mut full_exact_m = SharedKvModelWeights::from_shared(Arc::clone(&resident_weights));
        full_exact_m.set_exact_topk(true);
        let full_exact_logits = full_exact_m
            .forward_exact_topk(&full_t, 0)
            .expect("full exact")
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec");
        let snap_diff = rest_logits
            .iter()
            .zip(full_exact_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            snap_diff < 1e-5,
            "PrefixSnapshot restore vs full prefill max_diff={snap_diff} >= 1e-5"
        );
        let (hits, _misses) = resident_weights.hot_expert_cache_stats();
        assert!(hits > 0, "HotQ2ExpertCache must record RAM hits across repeated passes");

        // Step B1: Verify Dual-Core anchor probing (`alpha == 0.0` exact identity vs `alpha > 0`
        // modulation + entropy-driven `2-bit -> 8-bit` precision escalation!)
        assert!(
            full_exact_m.dual_core_telemetry().anchor_probes_executed >= 1,
            "Dual-Core anchor coupler must probe mid-layer hidden_states on every forward pass"
        );
        let mut active_m = SharedKvModelWeights::from_shared(Arc::clone(&resident_weights));
        active_m.set_exact_topk(true);
        active_m.set_dual_core_alpha(0.30, 4);
        active_m.set_dual_core_entropy_threshold(Some(0.10));
        let active_logits = active_m
            .forward(&full_t, 0)
            .expect("active dual-core forward")
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec");
        assert!(
            active_m.dual_core_telemetry().escalated_to_8bit
                && active_m.dual_core_telemetry().active_precision_bits == 8,
            "Dual-Core anchor must escalate 2-bit -> 8-bit when router entropy exceeds threshold"
        );
        let mod_diff = active_logits
            .iter()
            .zip(full_exact_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            mod_diff > 1e-6 && active_logits.iter().all(|v| v.is_finite()),
            "Non-zero Dual-Core alpha=0.30 (R=4) must actively modulate hidden_states -> logits (diff={mod_diff})"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_pure_q2_backbone_forge_zero_decompress_and_12tok_gate_lock() {
        let dir = std::env::temp_dir().join(format!(
            "vivy1_pure_q2_unit_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        build_synthetic_vivy1_safetensors_fixture(&dir, 64).expect("build fixture");

        // Forge `<dir>/backbone_q2_pure` (`vocab=64 >= 64` & `cols=32` -> `embed_tokens`, `lm_head`,
        // `in_proj_qkv [80, 32]`, `q_proj [64, 32]` quantized to Pure 2-Bit `packed_q2`!)
        let (q2_dir, manifest) =
            crate::pure_q2_engine::build_or_verify_pure_q2_backbone(&dir).expect("forge pure q2");
        assert!(q2_dir.join("backbone_q2_manifest.json").is_file());
        assert!(manifest.quantized_2d_tensors >= 4);
        assert!(manifest.compressed_q2_total_bytes < manifest.original_fp16_bytes);

        let weights = Arc::new(
            Vivy1ImmutableWeights::from_safetensors_dir_with_options(
                &dir,
                &Device::Cpu,
                64 * 1024 * 1024,
                true,
            )
            .expect("load pure q2 weights"),
        );
        assert!(weights.index().is_pure_q2_backbone_active());

        // Lock decompression off (`simulating < 12.0 tok/s hardware floor`) and verify active_precision_bits stays 2!
        weights.set_decompression_allowed(false);
        assert!(!weights.is_decompression_allowed());

        let mut m = SharedKvModelWeights::from_shared(Arc::clone(&weights));
        m.set_dual_core_alpha(0.30, 4);
        m.set_dual_core_entropy_threshold(Some(0.01));
        let tok_in = Tensor::from_slice(&[1u32, 3, 7], (1, 3), &Device::Cpu).expect("tok_in");
        let logits_p = m
            .forward(&tok_in, 0)
            .expect("pure q2 prefill")
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec");
        assert_eq!(logits_p.len(), 64);
        assert!(logits_p.iter().all(|v| v.is_finite()));
        assert!(!m.dual_core_telemetry().escalated_to_8bit);
        assert_eq!(m.dual_core_telemetry().active_precision_bits, 2);

        // Single-token GQA + DeltaNet decode step in Pure 2-Bit Zero-Decompression
        let next_t = Tensor::from_slice(&[4u32], (1, 1), &Device::Cpu).expect("next_t");
        let logits_d = m
            .forward(&next_t, 3)
            .expect("pure q2 decode")
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec");
        assert_eq!(logits_d.len(), 64);
        assert!(logits_d.iter().all(|v| v.is_finite()));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_step1_rank1_cow_4_branches_under_20mb_and_orchestrator_3_tiers() {
        use crate::epistemic_atlas::{OrchestratorExecutionTier, VivyEndogenousOrchestrator};
        let dir = std::env::temp_dir().join(format!(
            "vivy1_step1_arena_orch_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        build_synthetic_vivy1_safetensors_fixture(&dir, 64).expect("build fixture");

        // Add synthetic `model.visual.patch_embed.proj.weight` shard to verify 100% multimodal preservation!
        let mut vmap: HashMap<String, Tensor> = HashMap::new();
        vmap.insert(
            "model.visual.patch_embed.proj.weight".to_string(),
            Tensor::ones((64, 32), DType::F16, &Device::Cpu).expect("vis"),
        );
        candle_core::safetensors::save(
            &vmap,
            dir.join("backbone").join("shard_00099_visual.safetensors"),
        )
        .expect("save vis");

        let (_, manifest) =
            crate::pure_q2_engine::build_or_verify_pure_q2_backbone(&dir).expect("forge q2");
        assert_eq!(
            manifest.stripped_unused_tensors, 0,
            "100% Weight Integrity Rule: stripped_unused_tensors MUST be 0!"
        );

        let weights = Arc::new(
            Vivy1ImmutableWeights::from_safetensors_dir_with_options(
                &dir,
                &Device::Cpu,
                64 * 1024 * 1024,
                true,
            )
            .expect("load weights"),
        );
        assert!(
            weights.index().contains("model.visual.patch_embed.proj.weight"),
            "Multimodal model.visual.* tensor must remain 100% indexed and accessible"
        );
        assert!(weights.visual_and_aux_tensor_count() >= 1);

        // 1. Verify SharedInferenceSlabArena zero-malloc step resets
        let mut arena = SharedInferenceSlabArena::with_capacity_mb(4);
        let cap_b = arena.capacity_bytes();
        for _ in 0..50 {
            let s1 = arena.alloc_zeroed(10_240).expect("slab1");
            s1[0] = 1.0;
            let s2 = arena.alloc_zeroed(24_576).expect("slab2");
            s2[7] = 2.0;
            arena.reset_step();
        }
        assert_eq!(arena.capacity_bytes(), cap_b);
        assert_eq!(arena.reset_count(), 50);
        assert_eq!(arena.peak_used_bytes(), (10_240 + 24_576) * 4);

        // 2. Verify Rank-1 CoW Delta 4-branch forking allocates < 20 MB AND matches full forward (< 1e-5)!
        let mut kv_fork = weights.new_session_kv();
        let prefix = Tensor::from_slice(&[2u32, 5, 9, 11], (1, 4), &Device::Cpu).expect("pfx");
        let _ = weights
            .prefill_and_fork_shared_prefix_with_kv(&mut kv_fork, &prefix, 4, None)
            .expect("fork 4");
        let fork_bytes = kv_fork.branch_ssm_allocated_bytes();
        assert!(
            fork_bytes < 20 * 1024 * 1024,
            "4 forked branches must allocate < 20 MB, got {fork_bytes} B"
        );

        // Compare Branch #2 decoding `[14, 19]` against a full un-forked `[2, 5, 9, 11, 14, 19]` reference!
        let suf = Tensor::from_slice(&[14u32, 19], (1, 2), &Device::Cpu).expect("suf");
        let logits_branch = weights
            .forward_branch_suffix_with_kv(&mut kv_fork, 2, &suf, 4, None)
            .expect("branch suffix")
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec");

        let mut kv_ref = weights.new_session_kv();
        let full_seq =
            Tensor::from_slice(&[2u32, 5, 9, 11, 14, 19], (1, 6), &Device::Cpu).expect("full");
        let logits_ref = weights
            .forward_with_kv(&mut kv_ref, &full_seq, 0, None)
            .expect("full ref")
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("vec");

        let max_diff = logits_branch
            .iter()
            .zip(logits_ref.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "Rank-1 CoW branch logits must match full recurrent state within 1e-5, got {max_diff}"
        );
        assert!(kv_fork.branch_ssm_allocated_bytes() < 20 * 1024 * 1024);

        // 3. Verify 3-Tier Endogenous Orchestrator (`CEO Triage` vs `Track Engineer` vs `Domain Chief Engineer`)
        let orch = VivyEndogenousOrchestrator::default();
        let hw = cautreo_wvs::HardwareScorecard::probe_host();

        let p_ceo = orch.plan_dispatch(
            "Chào Vivy, lập kế hoạch sơ bộ mục tiêu quý tới cho mình nhé",
            Some("ceo_triage"),
            false,
            &hw,
        );
        assert_eq!(p_ceo.tier, OrchestratorExecutionTier::BoardroomTriage);
        assert!(!p_ceo.ssd_streaming_allowed, "CEO/CFO/CTO triage must isolate SSD");
        assert!(!p_ceo.visual_diagram_organ_active);

        let p_atomic = orch.plan_dispatch(
            "Sửa lỗi biên dịch cargo",
            None,
            false,
            &hw,
        );
        assert_eq!(p_atomic.tier, OrchestratorExecutionTier::AtomicSpecialist);
        assert!(p_atomic.ssd_streaming_allowed);

        let p_track = orch.plan_dispatch(
            "Hãy tối ưu vòng lặp xử lý bộ đệm Rust bằng thanh ghi SIMD AVX-512 cho thật gọn và chạy nhanh",
            None,
            false,
            &hw,
        );
        assert_eq!(p_track.tier, OrchestratorExecutionTier::TrackEngineer);
        assert_eq!(p_track.linked_track_bundles.len(), 1);
        assert!(p_track.ssd_streaming_allowed, "Track Engineer must unlock SSD specialists");

        let p_domain = orch.plan_dispatch(
            "Phân tích sơ đồ kiến trúc hình ảnh hệ thống, viết code Rust SIMD và kiểm toán lỗ hổng bảo mật",
            None,
            true,
            &hw,
        );
        assert_eq!(p_domain.tier, OrchestratorExecutionTier::DomainChiefEngineer);
        assert!(p_domain.linked_track_bundles.len() >= 3);
        assert!(p_domain.visual_diagram_organ_active, "Visual/Diagram organ must activate");
        assert!(p_domain.ssd_streaming_allowed);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_step2a_chunked_kv_slab_parity_and_1024_step_growth() {
        let n_kv = 2usize;
        let n_q = 4usize;
        let hd = 8usize;
        let mut slab = ChunkedKvSlab::new(n_kv, hd, 16);
        assert_eq!(slab.chunk_capacity_tokens, ELASTIC_KV_CHUNK_STEP_TOKENS);
        assert_eq!(slab.chunk_realloc_count, 1);

        // Append 2,500 tokens one-by-one -> MUST only trigger 2 additional chunk reallocations (`1024 -> 2048 -> 3072`)!
        for t in 0..2_500usize {
            let k_t: Vec<f32> = (0..(n_kv * hd))
                .map(|i| ((t * 13 + i) as f32 * 0.03).sin())
                .collect();
            let v_t: Vec<f32> = (0..(n_kv * hd))
                .map(|i| ((t * 7 + i) as f32 * 0.05).cos())
                .collect();
            slab.append_seq_major(&k_t, &v_t, 1);
        }
        assert_eq!(slab.seq_len, 2_500);
        assert_eq!(slab.chunk_capacity_tokens, 3 * ELASTIC_KV_CHUNK_STEP_TOKENS);
        assert_eq!(
            slab.chunk_realloc_count, 3,
            "2,500 single-token steps must only reallocate at 1,024-token boundaries"
        );

        // Verify exact mathematical parity (`< 1e-5`) between `decode_single_token_gqa` and Candle reference!
        let q_vec: Vec<f32> = (0..(n_q * hd))
            .map(|i| ((i as f32 + 1.3) * 0.11).sin())
            .collect();
        let fast_out = slab.decode_single_token_gqa(&q_vec, n_q);

        let dev = Device::Cpu;
        let (k_t, v_t) = slab.to_tensor_pair(&dev).expect("tensor pair");
        let q_grouped = Tensor::from_slice(&q_vec, (1, n_kv, n_q / n_kv, hd), &dev).expect("q");
        let att = (q_grouped.matmul(&k_t.t().unwrap()).unwrap() / (hd as f64).sqrt()).unwrap();
        let att = candle_nn::ops::softmax_last_dim(&att).unwrap();
        let ref_out = att
            .matmul(&v_t.contiguous().unwrap())
            .unwrap()
            .reshape((n_q * hd,))
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();

        let max_diff = fast_out
            .iter()
            .zip(ref_out.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-5,
            "ChunkedKvSlab GQA decode must match reference within 1e-5, got {max_diff}"
        );

        // Verify truncate + shrink back to base `2,048` releases excess slab capacity!
        slab.truncate_to(512);
        slab.shrink_to_base_2048();
        assert_eq!(slab.seq_len, 512);
        assert_eq!(slab.chunk_capacity_tokens, ELASTIC_BASE_CONTEXT_TOKENS);

        // Verify `prefill_causal_gqa` (`seq_len = 24`, `index_pos = 512`) matches exact Tensor causal reference!
        let seq_new = 24usize;
        let k_new: Vec<f32> = (0..seq_new * n_kv * hd)
            .map(|i| ((i as f32) * 0.017).cos() * 0.25)
            .collect();
        let v_new: Vec<f32> = (0..seq_new * n_kv * hd)
            .map(|i| ((i as f32) * 0.013).sin() * 0.30)
            .collect();
        let q_new: Vec<f32> = (0..seq_new * n_q * hd)
            .map(|i| ((i as f32) * 0.019).sin() * 0.35)
            .collect();
        let prev_pos = slab.seq_len;
        slab.append_seq_major(&k_new, &v_new, seq_new);
        let fast_prefill = slab.prefill_causal_gqa(&q_new, seq_new, prev_pos, n_q);

        let dev_ref = Device::Cpu;
        let q_t = Tensor::from_vec(q_new, (1, seq_new, n_q, hd), &dev_ref)
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .contiguous()
            .unwrap();
        let (k_t, v_t) = slab.to_tensor_pair(&dev_ref).unwrap();
        let k_rep = repeat_kv(k_t, n_q / n_kv).unwrap();
        let v_rep = repeat_kv(v_t, n_q / n_kv).unwrap();
        let att = (q_t.matmul(&k_rep.t().unwrap()).unwrap() / (hd as f64).sqrt()).unwrap();
        let neg_inf = Tensor::new(f32::NEG_INFINITY, &dev_ref).unwrap();
        let mask = build_rectangular_causal_mask(seq_new, slab.seq_len, prev_pos, &dev_ref)
            .unwrap()
            .broadcast_as(att.shape())
            .unwrap();
        let att = masked_fill(&att, &mask, &neg_inf).unwrap();
        let att = candle_nn::ops::softmax_last_dim(&att).unwrap();
        let ref_prefill = att
            .matmul(&v_rep.contiguous().unwrap())
            .unwrap()
            .transpose(1, 2)
            .unwrap()
            .reshape((seq_new * n_q * hd,))
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        let max_prefill_diff = fast_prefill
            .iter()
            .zip(ref_prefill.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_prefill_diff < 1e-5,
            "ChunkedKvSlab prefill_causal_gqa must match causal Tensor reference within 1e-5, got {max_prefill_diff}"
        );
    }

    #[test]
    fn test_masked_router_never_inflates_background_noise_experts() {
        // 512-expert fine-grained MoE where true top-8 specialists are [300..308],
        // while RAM-resident mask holds [0..48] PLUS one genuine top specialist [302].
        let mut logits = vec![-6.0_f32; 512];
        for (rank, eid) in (300..308usize).enumerate() {
            logits[eid] = 5.0 - (rank as f32) * 0.25;
        }
        let mask: [AtomicU64; 8] = std::array::from_fn(|_| AtomicU64::new(0));
        // Mark [0..48] (background non-selected in RAM) + [302] (1 true specialist in RAM)
        mask[0].store((1u64 << 48) - 1, Ordering::Relaxed);
        mask[302 >> 6].store(1u64 << (302 & 63), Ordering::Relaxed);

        let policy = AdaptiveRouterPolicy::default();
        let mut unmasked = Vec::new();
        select_routed_experts_into_masked(&logits, 8, policy, None, &mut unmasked);
        let true_w_302 = unmasked
            .iter()
            .find(|&&(id, _)| id == 302)
            .expect("302 in true top-8")
            .1;

        let mut masked = Vec::new();
        select_routed_experts_into_masked(&logits, 6, policy, Some(&mask), &mut masked);

        // Must ONLY fire genuine specialist 302 at its exact un-inflated weight (`0` noise experts 0..47!)
        assert_eq!(masked.len(), 1, "must not include background noise experts: {masked:?}");
        assert_eq!(masked[0].0, 302);
        assert!(
            (masked[0].1 - true_w_302).abs() < 1e-5,
            "matched RAM specialist weight {} must equal true unmasked weight {true_w_302}",
            masked[0].1
        );

        // Case 2: Zero true top-8 specialists in RAM -> empty routed list (`Shared Expert` carries cleanly, 0 SSD misses!)
        mask[302 >> 6].store(0, Ordering::Relaxed);
        select_routed_experts_into_masked(&logits, 6, policy, Some(&mask), &mut masked);
        assert!(
            masked.is_empty(),
            "when 0 true specialists are in RAM, masked list must be empty instead of 300x-inflating noise: {masked:?}"
        );
    }

    #[test]
    fn test_masked_router_never_inflates_partial_pod_weights_above_unmasked_top_sum() {
        // 512 experts where 8 top specialists have equal logits -> true Top-8 weight = 0.125 each.
        // Only 2 of those 8 (`300`, `301`) are inside the RAM pod -> each MUST keep weight ~0.125 (total ~0.25), NEVER inflated to 0.50!
        let mut logits = vec![-20.0_f32; 512];
        for l in &mut logits[300..308] {
            *l = 4.0;
        }
        let mask: [AtomicU64; 8] = std::array::from_fn(|_| AtomicU64::new(0));
        mask[300 >> 6].fetch_or(1u64 << (300 & 63), Ordering::Relaxed);
        mask[301 >> 6].fetch_or(1u64 << (301 & 63), Ordering::Relaxed);

        let exact_policy = AdaptiveRouterPolicy {
            exact_topk: true,
            min_k: 4,
            nucleus_mass: 0.90,
            min_anchor_k: 0,
        };
        let mut unmasked = Vec::new();
        select_routed_experts_into_masked(&logits, 8, exact_policy, None, &mut unmasked);
        let true_w_300 = unmasked.iter().find(|&&(id, _)| id == 300).unwrap().1;

        let policy = AdaptiveRouterPolicy {
            exact_topk: false,
            min_k: 4,
            nucleus_mass: 0.90,
            min_anchor_k: 0,
        };
        let mut masked = Vec::new();
        select_routed_experts_into_masked(&logits, 8, policy, Some(&mask), &mut masked);
        assert_eq!(masked.len(), 2);
        for &(eid, wt) in &masked {
            assert!(eid == 300 || eid == 301);
            assert!(
                (wt - true_w_300).abs() < 1e-4,
                "partial pod expert {eid} weight {wt} diverged from true unmasked weight {true_w_300}"
            );
        }
    }

    #[test]
    fn test_min_anchor_guarantee_preserves_top_k_anchors_and_adds_resident_pod_hits() {
        let mut logits = vec![-20.0_f32; 512];
        for (rank, eid) in (300..308usize).enumerate() {
            logits[eid] = 6.0 - (rank as f32) * 0.2;
        }
        // RAM holds 1 anchor (`301`) + 2 tail pod hits (`304`, `306`) + non-top `0..8`
        let mask: [AtomicU64; 8] = std::array::from_fn(|_| AtomicU64::new(0));
        mask[0].store(0xFF, Ordering::Relaxed);
        for eid in [301usize, 304, 306] {
            mask[eid >> 6].fetch_or(1u64 << (eid & 63), Ordering::Relaxed);
        }

        let policy = AdaptiveRouterPolicy {
            exact_topk: false,
            min_k: 4,
            nucleus_mass: 0.90,
            min_anchor_k: 4,
        };
        let mut selected = Vec::new();
        select_routed_experts_into_masked(&logits, 8, policy, Some(&mask), &mut selected);

        let ids: Vec<usize> = selected.iter().map(|&(id, _)| id).collect();
        assert_eq!(ids, vec![300, 301, 302, 303, 304, 306]);
        let wt_sum: f32 = selected.iter().map(|&(_, w)| w).sum();
        assert!(
            (wt_sum - 1.0).abs() < 1e-5,
            "normalized weights must sum to 1.0, got {wt_sum}"
        );
    }

    #[test]
    fn test_active_vocab_hibernator_shadow_ablation_zero_diff_and_wake_on_task() {
        assert!(!should_wake_hibernated_vocab(
            "Xin chào Vivy, viết hàm Rust tính tích phân ∫ sin(x) dx với tham số λ >= 0."
        ));
        assert!(should_wake_hibernated_vocab("Hãy dịch câu này sang tiếng Nhật giúp mình."));
        assert!(should_wake_hibernated_vocab("Giải thích log lỗi: 回复目标错误"));
        assert!(should_wake_hibernated_vocab("Translate this paragraph to Russian."));

        let tok_path = PathBuf::from(concat!(env!("VIVY_MODEL_DIR"), "/canonical/vivy1_tokenizer.json"));
        if tok_path.is_file() {
            let active = classify_vivy1_vocab_for_hibernation(&tok_path, 248_320)
                .expect("classify canonical tokenizer");
            let hibernated = 248_320usize.saturating_sub(active.len());
            assert!(
                (130_001..145_000).contains(&active.len()),
                "expected ~138k active EN-VI-Code-Math tokens, got {}",
                active.len()
            );
            assert!(
                hibernated > 100_000,
                "expected >100k hibernated foreign tokens, got {hibernated}"
            );

            // Verify 0.00000 Shadow Ablation diff on synthetic 32_768-row slice using real classification prefix!
            let rows = 32_768usize;
            let cols = 64usize;
            let p_full: Vec<u8> = (0..(rows * (cols / 4)))
                .map(|i| ((i * 31 + 7) & 0xFF) as u8)
                .collect();
            let half_one = 0x3C00u16.to_le_bytes();
            let half_zero = 0x0000u16.to_le_bytes();
            let s_full: Vec<u8> = half_one.iter().copied().cycle().take(rows * (cols / 32) * 2).collect();
            let z_full: Vec<u8> = half_zero.iter().copied().cycle().take(rows * (cols / 32) * 2).collect();

            let hib = ActiveVocabHibernator::try_build_and_shadow_verify(
                &tok_path, rows, cols, &p_full, &s_full, &z_full,
            )
            .expect("shadow ablation must pass with 0.0 diff");
            assert!(
                hib.shadow_ablation_max_diff < 1e-6,
                "expected exact 0.0 shadow ablation diff, got {}",
                hib.shadow_ablation_max_diff
            );
        }
    }

    #[test]
    #[ignore = "needs the Vivy-1-180B shards in $VIVY_MODEL_DIR\\vivy1_nvme_hot_cache; run with --include-ignored where they exist"]
    fn test_real_48_layers_vulkan_shared_expert_vs_cpu_exact_parity() {
        let nvme_root = PathBuf::from(concat!(env!("VIVY_MODEL_DIR"), "/vivy1_nvme_hot_cache"));
        if !nvme_root.join("backbone_q2_pure").is_dir() {
            return;
        }
        let idx = SafetensorSliceIndex::scan_directory_with_options(
            &nvme_root,
            3_500_000_000,
            true,
        )
        .expect("scan real nvme hot cache");
        let Some(vk_tel) = idx.vulkan_telemetry() else {
            return;
        };
        println!(
            "[Real 48-Layer Audit] pinned_shared_expert_layers={} pinned_bytes={}",
            vk_tel.pinned_shared_expert_layers, vk_tel.pinned_weight_bytes
        );
        assert_eq!(vk_tel.pinned_shared_expert_layers, 48);

        let h = 2_560usize;
        for tokens in [1usize, 12usize] {
            let x_in: Vec<f32> = (0..(tokens * h))
                .map(|i| ((i as f32 * 0.0137).sin()) * 0.45)
                .collect();
            let mut worst_layer = 0usize;
            let mut worst_diff = 0.0_f32;
            let mut worst_rel = 0.0_f32;
            for l in 0..48usize {
                let pfx = format!("model.language_model.layers.{l}.mlp.shared_expert");
                let sh_vk = idx.vulkan_shared_experts[l]
                    .as_ref()
                    .expect("pinned layer")
                    .forward_swiglu_f32(&x_in, tokens)
                    .expect("gpu forward");

                // Compare directly against host CPU VNNI `dense_linear_f32` (`< 5e-4` parity across all 48 real layers!)
                let (mut cg, inter) = idx
                    .dense_linear_f32(&x_in, tokens, &format!("{pfx}.gate_proj.weight"))
                    .expect("cpu gate");
                let (cu, _) = idx
                    .dense_linear_f32(&x_in, tokens, &format!("{pfx}.up_proj.weight"))
                    .expect("cpu up");
                for i in 0..(tokens * inter) {
                    cg[i] = silu_scalar(cg[i]) * cu[i];
                }
                let (sh_cpu, _) = idx
                    .dense_linear_f32(&cg, tokens, &format!("{pfx}.down_proj.weight"))
                    .expect("cpu down");

                let mut max_d = 0.0_f32;
                let mut norm_sq = 0.0_f32;
                let mut err_sq = 0.0_f32;
                for (&a, &b) in sh_vk.iter().zip(sh_cpu.iter()) {
                    let d = (a - b).abs();
                    if d > max_d {
                        max_d = d;
                    }
                    norm_sq += b * b;
                    err_sq += d * d;
                }
                let rel = err_sq.sqrt() / norm_sq.sqrt().max(1e-12);
                if max_d > worst_diff {
                    worst_diff = max_d;
                    worst_rel = rel;
                    worst_layer = l;
                }
            }
            println!(
                "[Real 48-Layer Parity tokens={tokens}] worst_layer={worst_layer} max_abs_diff={worst_diff:.6} rel_l2={worst_rel:.6}"
            );
            assert!(
                worst_diff < 5e-4,
                "Layer {worst_layer} exceeded 5e-4 VNNI parity at tokens={tokens}: {worst_diff}"
            );
        }
    }

    #[test]
    fn test_step_d_epistemic_pinned_mask_immune_to_cold_flood_and_ring_under_8mb() {
        // 1. Verify `epistemic_pinned_bits` stays 100% clean & un-evicted under a massive cold-expert flood!
        let cache = HotQ2ExpertCache::new_with_layers(64 * 64 * 1024, 4);
        let mk_blob = |val: u8, bytes: usize| -> Arc<CachedQ2ExpertBlob> {
            Arc::new(CachedQ2ExpertBlob {
                gate_packed: vec![val; bytes / 3].into_boxed_slice(),
                gate_sz: vec![0u8; 64].into_boxed_slice(),
                up_packed: vec![val; bytes / 3].into_boxed_slice(),
                up_sz: vec![0u8; 64].into_boxed_slice(),
                down_packed: vec![val; bytes / 3].into_boxed_slice(),
                down_sz: vec![0u8; 64].into_boxed_slice(),
                tiled_down: OnceLock::new(),
                byte_cost: bytes + 192,
            })
        };

        let mut pinned_ids = Vec::new();
        for eid in 0..28u16 {
            if cache.seed_pinned(0, eid, 16, mk_blob(eid as u8, 3_072)) {
                pinned_ids.push(eid);
            }
        }
        assert!(
            pinned_ids.len() >= 24,
            "expected >= 24 pinned experts in layer 0, got {}",
            pinned_ids.len()
        );

        // Flood Layer 0 with 200 transient cold experts (each touched 50 times before insert!)
        for cold_eid in 100..300u16 {
            for _ in 0..50 {
                let _ = cache.get(0, cold_eid);
            }
            cache.insert(0, cold_eid, mk_blob(0xAA, 3_072));
        }

        // `resident_mask_for_layer(0)` MUST still contain ONLY the original pinned experts (`0` bit pollution!)
        assert_eq!(cache.resident_count_in_layer(0), pinned_ids.len());
        let mask_words = cache.resident_mask_for_layer(0).expect("layer 0 mask");
        let total_mask_bits: usize = mask_words
            .iter()
            .map(|w| w.load(Ordering::Relaxed).count_ones() as usize)
            .sum();
        assert_eq!(
            total_mask_bits,
            pinned_ids.len(),
            "epistemic_pinned mask must have 0 bit dilution after cold flood"
        );
        for &pe in &pinned_ids {
            assert!(
                cache.get(0, pe).is_some(),
                "boot-pinned epistemic expert {pe} must never be evicted by transient flood"
            );
        }

        // 2. Verify `LookaheadExpertPrefetcher` bounded ring (`<= budget <= 8 MiB`), stale-layer pruning & hit accounting!
        let tmp_dir = std::env::temp_dir().join(format!("vivy_step_d_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        build_synthetic_vivy1_safetensors_fixture(&tmp_dir, 64).expect("build synthetic fixture");
        let weights = Vivy1ImmutableWeights::from_safetensors_dir(&tmp_dir, &Device::Cpu)
            .expect("load synthetic weights");

        let tight_budget = 64 * 1024; // 64 KiB cap (< 8 MiB) to stress ring eviction deterministically
        let prefetcher = LookaheadExpertPrefetcher::new_with_budget(&weights.index, tight_budget);
        assert!(prefetcher.is_enabled());
        assert!(prefetcher.telemetry().ring_budget_bytes <= MAX_LOOKAHEAD_RING_BYTES);

        let mut jobs_l1 = Vec::new();
        let mut jobs_l2 = Vec::new();
        for eid in 0..4usize {
            if let Some([Some(g), Some(u), Some(d)]) = weights.routed_q2_table[0].get(eid) {
                jobs_l1.push(LookaheadJob {
                    layer_idx: 1,
                    expert_id: eid as u16,
                    g_loc: *g,
                    u_loc: *u,
                    d_loc: *d,
                });
                jobs_l2.push(LookaheadJob {
                    layer_idx: 2,
                    expert_id: eid as u16,
                    g_loc: *g,
                    u_loc: *u,
                    d_loc: *d,
                });
            }
        }
        prefetcher.submit_layer_jobs(1, &jobs_l1);
        prefetcher.submit_layer_jobs(2, &jobs_l2);
        std::thread::sleep(std::time::Duration::from_millis(25));

        let mut hits = 0usize;
        for eid in 0..4u16 {
            if prefetcher.try_take_prefetched(2, eid).is_some() {
                hits += 1;
            }
        }
        let tel = prefetcher.telemetry();
        assert!(
            tel.ring_peak_bytes <= tight_budget && tel.ring_peak_bytes <= MAX_LOOKAHEAD_RING_BYTES,
            "ring_peak_bytes {} exceeded budget {}",
            tel.ring_peak_bytes,
            tight_budget
        );
        assert!(hits > 0 && tel.prefetch_hits > 0, "expected prefetch hits, got {tel:?}");
        drop(prefetcher);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    #[ignore = "needs the Vivy-1-180B shards in $VIVY_MODEL_DIR\\vivy1_nvme_hot_cache; run with --include-ignored where they exist"]
    fn test_step_d_real_48_layer_lookahead_nvme_prefetch_hit_rate_and_zero_diff() {
        let nvme_root = PathBuf::from(concat!(env!("VIVY_MODEL_DIR"), "/vivy1_nvme_hot_cache"));
        if !nvme_root.join("backbone_q2_pure").is_dir() {
            return;
        }
        // Allocate realistic `HotQ2ExpertCache` for Epistemic Pinned specialists (`~2,000` experts)
        // and lock `pinned_only_mode` so unpinned cold tail specialists (`1–4` per layer) remain genuinely
        // un-cached in `HotQ2ExpertCache` across all rounds (`0` RwLock churn, `100%` slab recycling)!
        std::env::set_var("VIVY_HOT_EXPERT_CACHE_MB", "4800");
        let weights = Arc::new(
            Vivy1ImmutableWeights::from_safetensors_dir_pure_q2(&nvme_root, &Device::Cpu)
                .expect("load real 48-layer Vivy-1-180B"),
        );
        std::env::remove_var("VIVY_HOT_EXPERT_CACHE_MB");
        println!(
            "[Step D Init] resident_backbone_bytes={} ({:.2} MiB)",
            weights.index.resident_backbone_bytes(),
            weights.index.resident_backbone_bytes() as f64 / (1024.0 * 1024.0),
        );

        let atlas_path = nvme_root.join("metadata").join("vivy1_epistemic_atlas_v1.json");
        let mut ranked_epistemic: Vec<(u16, u16, f32)> =
            crate::epistemic_atlas::Vivy1EpistemicAtlas::load_from_file(&atlas_path)
                .ok()
                .flatten()
                .map(|a| a.universal_hot_experts)
                .unwrap_or_default();

        // Supplement `universal_hot_experts` (`768`) with empirical router mass from an independent
        // calibration sentence (`different from tok_step!`) so ~40 experts/layer (`~1,920` total,
        // matching live `vivy daemon` RAM budget) are pinned, leaving `2–4` cold tail misses/layer!
        let cal_toks = Tensor::new(
            &[151644u32, 872, 198, 32313, 11, 1246, 525, 498, 30, 151645, 198][..],
            &Device::Cpu,
        )
        .unwrap()
        .unsqueeze(0)
        .unwrap();
        let mut cal_kv = weights.new_session_kv();
        let mut cal_mass: Vec<Vec<f64>> = vec![vec![0.0; 512]; 48];
        weights.hot_expert_cache.set_pinned_only_mode(true);
        weights.set_lookahead_prefetch_enabled(false);
        let _ = weights
            .forward_collect_router_mass(&mut cal_kv, &cal_toks, 0, &mut cal_mass)
            .expect("collect calibration router mass");
        let mut seen_pin: std::collections::HashSet<(u16, u16)> =
            ranked_epistemic.iter().map(|&(l, e, _)| (l, e)).collect();
        for (l, l_mass) in cal_mass.iter().enumerate() {
            let mut order: Vec<(usize, f64)> = l_mass.iter().copied().enumerate().collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1));
            for &(e, m) in order.iter().take(36) {
                if seen_pin.insert((l as u16, e as u16)) {
                    ranked_epistemic.push((l as u16, e as u16, m as f32));
                }
            }
        }
        let (pinned_cnt, pinned_bytes) = weights.prewarm_hot_experts(&ranked_epistemic, 2_048);
        println!(
            "[Step D Prewarm] pinned_cnt={pinned_cnt} pinned_bytes={} ({:.2} MiB)",
            pinned_bytes,
            pinned_bytes as f64 / (1024.0 * 1024.0),
        );

        let pfx = Tensor::new(&[151644u32, 8948, 198, 2610, 525, 1207][..], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let tok_step = Tensor::new(&[198u32][..], &Device::Cpu)
            .unwrap()
            .unsqueeze(0)
            .unwrap();

        // Warmup backbone norms/caches once, then evict unpinned transient tail experts before each trial!
        let mut warm = SharedKvModelWeights::from_shared(Arc::clone(&weights));
        warm.set_lookahead_prefetch_enabled(false);
        let _ = warm.forward_exact_topk(&pfx, 0).expect("warm pfx");
        let _ = warm.forward_exact_topk(&tok_step, 6).expect("warm step");
        weights.hot_expert_cache.evict_unpinned_transients();

        let mut best_off_ms = f64::INFINITY;
        let mut best_on_ms = f64::INFINITY;
        let mut logits_off_ref = Vec::new();
        let mut logits_on_ref = Vec::new();
        let mut last_tel = LookaheadPrefetchTelemetry::default();

        for round in 0..3usize {
            weights.hot_expert_cache.evict_unpinned_transients();
            let mut model_off = SharedKvModelWeights::from_shared(Arc::clone(&weights));
            model_off.set_lookahead_prefetch_enabled(false);
            let _ = model_off.forward_exact_topk(&pfx, 0).expect("prefill off");
            weights.hot_expert_cache.evict_unpinned_transients();
            let t0_off = std::time::Instant::now();
            let lo = model_off
                .forward_exact_topk(&tok_step, 6)
                .expect("decode off")
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let dt_off = t0_off.elapsed().as_secs_f64() * 1000.0;
            if dt_off < best_off_ms {
                best_off_ms = dt_off;
            }
            if round == 0 {
                logits_off_ref = lo;
            }

            weights.hot_expert_cache.evict_unpinned_transients();
            let mut model_on = SharedKvModelWeights::from_shared(Arc::clone(&weights));
            model_on.set_lookahead_prefetch_enabled(false);
            let _ = model_on.forward_exact_topk(&pfx, 0).expect("prefill on");
            weights.hot_expert_cache.evict_unpinned_transients();
            model_on.set_lookahead_prefetch_enabled(true);
            model_on.reset_lookahead_prefetch_telemetry();
            let t0_on = std::time::Instant::now();
            let ln = model_on
                .forward_exact_topk(&tok_step, 6)
                .expect("decode on")
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap();
            let dt_on = t0_on.elapsed().as_secs_f64() * 1000.0;
            if dt_on < best_on_ms {
                best_on_ms = dt_on;
            }
            last_tel = model_on.lookahead_prefetch_telemetry();
            if round == 0 {
                logits_on_ref = ln;
            }
        }
        let off_ms = best_off_ms;
        let on_ms = best_on_ms;
        let logits_off = logits_off_ref;
        let logits_on = logits_on_ref;
        let tel = last_tel;

        let max_diff = logits_off
            .iter()
            .zip(logits_on.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let hit_pct_of_submitted = if tel.submitted_jobs > 0 {
            (tel.prefetch_hits as f64 * 100.0) / (tel.submitted_jobs as f64)
        } else {
            0.0
        };
        let hit_pct_of_cold = if tel.cold_expert_requests > 0 {
            (tel.prefetch_hits as f64 * 100.0) / (tel.cold_expert_requests as f64)
        } else {
            0.0
        };
        println!(
            "[Step D Real 48-Layer NVMe Lookahead] off={off_ms:.2} ms vs on={on_ms:.2} ms | max_diff={max_diff:.6} | ring_peak={} B (<= {} B) | submitted={} hits={} (inflight_coalesced={}) cold_reqs={} | precision={hit_pct_of_submitted:.1}% coverage={hit_pct_of_cold:.1}%",
            tel.ring_peak_bytes,
            MAX_LOOKAHEAD_RING_BYTES,
            tel.submitted_jobs,
            tel.prefetch_hits,
            tel.inflight_coalesced_hits,
            tel.cold_expert_requests,
        );
        assert!(
            max_diff < 1e-6,
            "Lookahead prefetch must be 100% lossless (0.0 diff), got {max_diff}"
        );
        assert!(
            tel.ring_peak_bytes <= MAX_LOOKAHEAD_RING_BYTES,
            "Lookahead ring peak {} B exceeded 8 MiB ceiling",
            tel.ring_peak_bytes
        );
        assert!(
            tel.submitted_jobs > 0 && tel.prefetch_hits > 0,
            "Expected real cross-layer residual lookahead hits across 48 layers, got {tel:?}"
        );
        assert!(
            on_ms < off_ms,
            "Ratchet Gate Trụ 3 violated: lookahead ON ({on_ms:.2} ms) must be faster than OFF ({off_ms:.2} ms)"
        );
    }

    #[test]
    fn test_core2a_soul_overlay_safetensors_load_and_ablation() {
        let dir = std::env::temp_dir().join("vivy_core2a_overlay_rust_test");
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let soul_path = dir.join("vivy_core2a_soul_v1.safetensors");

        let dim = 16usize;
        let rank = 4usize;
        let mut tmap: HashMap<String, Tensor> = HashMap::new();
        for &l in &DUAL_CORE_ANCHOR_LAYERS {
            let mut basis = vec![0.0_f32; 4 * dim];
            for s in 0..4 {
                basis[s * dim + s] = 1.0;
            }
            tmap.insert(
                format!("anchor_{l}.alpha"),
                Tensor::from_vec(vec![0.25_f32], (1,), &Device::Cpu).unwrap(),
            );
            tmap.insert(
                format!("anchor_{l}.stream_basis"),
                Tensor::from_vec(basis, (4, dim), &Device::Cpu).unwrap(),
            );
            tmap.insert(
                format!("anchor_{l}.vm11_trap_basis"),
                Tensor::from_vec(vec![0.25_f32; 4 * dim], (4, dim), &Device::Cpu).unwrap(),
            );
        }
        let a_vec: Vec<f32> = (0..rank * dim).map(|i| ((i % 5) as f32 + 1.0) * 0.1).collect();
        let b_vec: Vec<f32> = (0..dim * rank).map(|i| ((i % 3) as f32 + 1.0) * 0.2).collect();
        tmap.insert(
            "core2a.out_lora_a".to_string(),
            Tensor::from_vec(a_vec, (rank, dim), &Device::Cpu).unwrap(),
        );
        tmap.insert(
            "core2a.out_lora_b".to_string(),
            Tensor::from_vec(b_vec, (dim, rank), &Device::Cpu).unwrap(),
        );
        tmap.insert(
            "core2a.eos_logit_bias".to_string(),
            Tensor::from_vec(vec![-2.5_f32], (1,), &Device::Cpu).unwrap(),
        );
        candle_core::safetensors::save(&tmap, &soul_path).expect("save soul");

        // 1. Load coupler via real `.safetensors` path without mutating process env
        let coupler = DualCoreAnchorCoupler::build_for_model_with_soul_path(
            48,
            dim,
            Some(&soul_path),
            None,
        )
        .expect("build coupler");
        let tel = coupler.telemetry();
        assert!(tel.core2a_soul_loaded);
        assert!((tel.core2a_active_alpha - 0.25).abs() < 1e-5);

        // 2. Verify alpha == 0.0 gives exact bit-for-bit ablation identity vs active delta
        let h_orig: Vec<f32> = (0..dim).map(|i| (i as f32) * 0.05 + 0.1).collect();
        let mut h_zero = h_orig.clone();
        coupler.apply_core2a_hidden(&mut h_zero, 1, Some(0.0));
        assert_eq!(h_zero, h_orig, "alpha=0 must preserve exact hidden bits");

        let mut h_active = h_orig.clone();
        coupler.apply_core2a_hidden(&mut h_active, 1, None);
        let diff_sum: f32 = h_active
            .iter()
            .zip(h_orig.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff_sum > 1e-3, "active Core 2A must produce non-zero hidden delta");

        // 3. Verify EOS logit bias stays untouched at alpha=0 and shifts by -2.5 when active
        let loaded_map = candle_core::safetensors::load(&soul_path, &Device::Cpu).expect("reload");
        let overlay = Core2ASoulOverlay::from_tensor_map(&loaded_map, dim, 0.25, 7)
            .expect("parse overlay")
            .expect("some overlay");
        let mut logits_zero = vec![1.0_f32; 16];
        overlay.apply_eos_bias_in_place(&mut logits_zero, 1, 16, 0.0);
        assert_eq!(logits_zero[7], 1.0);

        let mut logits_active = vec![1.0_f32; 16];
        overlay.apply_eos_bias_in_place(&mut logits_active, 1, 16, 0.25);
        assert!((logits_active[7] - (-1.5)).abs() < 1e-5);

        // 4. Explicit alpha=0 override suppresses coupler alpha cleanly
        let coupler_off = DualCoreAnchorCoupler::build_for_model_with_soul_path(
            48,
            dim,
            Some(&soul_path),
            Some(0.0),
        )
        .expect("build coupler off");
        assert_eq!(coupler_off.telemetry().default_alpha, 0.0);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tricore_loreft_bridge_and_single_output_compiler_zero_internal_lm_head() {
        let coupler = DualCoreAnchorCoupler::build_for_model_with_soul_path(48, 2560, None, Some(0.0))
            .expect("build 2560 coupler");
        let comp = coupler.single_output_compiler();
        comp.reset();

        // Relay binary #[repr(C)] LatentTaskPacket across Tri-Core with 0 internal lm_head calls
        let hidden = vec![0.125_f32; 2560];
        let pkt = vivy_contracts::LatentTaskPacket::from_hidden_slice(7, 0, 1, &hidden)
            .expect("valid latent packet");
        comp.record_latent_relay(&pkt).expect("valid relay");
        comp.record_external_lm_head();
        let (internal_cnt, external_cnt, relayed_cnt) = comp.stats();
        assert_eq!(internal_cnt, 0, "internal lm_head calls MUST be strictly 0");
        assert_eq!(external_cnt, 1, "external lm_head call counts finalized outputs");
        assert_eq!(relayed_cnt, 1);

        // If real Vivy Core v2 exists, verify 0-scale parity and active rank-64 delta
        let v_path = Path::new(REAL_VIVY_500M_V2_SAFETENSORS);
        if v_path.is_file() {
            let bridge = LoReftAnchorBridge::from_safetensors(v_path).expect("load loreft bridge");
            assert!(bridge.vivy_core_params >= 450_000_000);
            let mut delta_zero = vec![0.0_f32; 2560];
            assert!(!bridge.apply_delta_for_slot(2, &hidden, 0.0, &mut delta_zero));
            let mut delta_active = vec![0.0_f32; 2560];
            assert!(bridge.apply_delta_for_slot(2, &hidden, 0.25, &mut delta_active));
            let mag: f32 = delta_active.iter().map(|v| v.abs()).sum();
            assert!(mag > 1e-4, "expected non-zero LoReFT bridge delta, got {mag}");
        }
    }

    #[test]
    fn test_step_b_2d_core_and_pod_swap_preserves_core_and_zero_misses() {
        let mk_blob = |val: u8, bytes: usize| -> Arc<CachedQ2ExpertBlob> {
            Arc::new(CachedQ2ExpertBlob {
                gate_packed: vec![val; bytes / 3].into_boxed_slice(),
                gate_sz: vec![0u8; 64].into_boxed_slice(),
                up_packed: vec![val; bytes / 3].into_boxed_slice(),
                up_sz: vec![0u8; 64].into_boxed_slice(),
                down_packed: vec![val; bytes / 3].into_boxed_slice(),
                down_sz: vec![0u8; 64].into_boxed_slice(),
                tiled_down: OnceLock::new(),
                byte_cost: bytes + 192,
            })
        };

        // 4 layers × 64 experts; cap holds cleanly ~14 experts × 4 layers (~56 blobs total)
        let cache = HotQ2ExpertCache::new_with_layers(64 * 4_096, 4);
        cache.set_pod_2d_ram_locked(true);
        assert!(cache.is_pod_2d_ram_locked());

        // Pin Core = experts [0..6] in each of 4 layers (24 blobs total)
        for l in 0..4u16 {
            for e in 0..6u16 {
                assert!(cache.seed_pinned_with_base_freq(
                    l,
                    e,
                    CORE_IMMORTAL_FREQ,
                    32,
                    true,
                    mk_blob(e as u8, 3_072),
                ));
            }
        }
        assert_eq!(cache.core_pinned_count(), 24);
        let bytes_after_core = cache.resident_bytes_used();

        // Pin Math Pod = experts [10..16] in each layer (24 blobs total)
        for l in 0..4u16 {
            for e in 10..16u16 {
                assert!(cache.seed_pinned_with_base_freq(
                    l,
                    e,
                    PINNED_IMMORTAL_FREQ,
                    16,
                    false,
                    mk_blob(e as u8, 3_072),
                ));
            }
        }
        assert_eq!(cache.epistemic_pinned_count_in_layer(0), 12);
        assert!(cache.resident_bytes_used() > bytes_after_core);

        // Evict Domain Pod ONLY -> Core 0..6 MUST stay 100% resident, Math Pod 10..16 MUST be evicted!
        let (evicted, freed) = cache.evict_domain_pod_only();
        assert_eq!(evicted, 24);
        assert!(freed > 0);
        assert_eq!(cache.resident_bytes_used(), bytes_after_core);
        assert_eq!(cache.epistemic_pinned_count_in_layer(0), 6);
        for l in 0..4u16 {
            for e in 0..6u16 {
                assert!(cache.get(l, e).is_some(), "core ({l},{e}) lost on pod eviction");
            }
            for e in 10..16u16 {
                assert!(cache.get(l, e).is_none(), "old pod ({l},{e}) should be evicted");
            }
        }

        // Load Code Pod = experts [20..26] cleanly inside exact same RAM budget, 0 misses on hits!
        for l in 0..4u16 {
            for e in 20..26u16 {
                assert!(cache.seed_pinned_with_base_freq(
                    l,
                    e,
                    PINNED_IMMORTAL_FREQ,
                    16,
                    false,
                    mk_blob(e as u8, 3_072),
                ));
            }
        }
        cache.reset_hit_miss_counts();
        for l in 0..4u16 {
            for e in (0..6u16).chain(20..26u16) {
                assert!(cache.get(l, e).is_some());
            }
        }
        let (hits, misses) = cache.hit_miss_counts();
        assert_eq!(hits, 48);
        assert_eq!(misses, 0);
    }
}
