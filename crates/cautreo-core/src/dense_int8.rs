//! Byte-offset loader for the Qwen3.8-27B INT8 layout produced by
//! `foundry\convert_qwen38_27b_int8.py`:
//!   <root>/backbone/*.safetensors  (attention, GDN, norms, embed, lm_head, mtp)
//!   <root>/ffn/layer_XX.safetensors (mlp gate/up/down, INT8 group-128)
//!
//! Reads use plain file I/O at header offsets (no mmap), following the same
//! approach as the converter, which avoids a torch/mmap access violation seen on Windows.
//! Quantized weights are stored as `<name>.qweight` (I8, [out, in]) and
//! `<name>.scale` (F16, [out, in/128]).

use crate::qwen38::{attn_forward, gdn_forward, mlp_forward, AttnState, GdnState, Qwen38Config, WeightStore};
use anyhow::{anyhow, bail, Context, Result};
use rayon::prelude::*;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

#[cfg(target_arch = "x86_64")]
mod approx;
pub mod packed4;
pub mod packed_mixed;

/// Quantization group size along the input dimension.
pub const GROUP: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Bf16,
    I8,
    F16,
    /// Small float tensors some checkpoints keep in F32 (Qwen3.5-4B: `A_log`, GDN norm).
    F32,
}

#[derive(Debug, Clone)]
pub struct TensorLoc {
    pub file: PathBuf,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    /// Absolute byte offset of the tensor data in `file`.
    pub start: u64,
    /// Byte length of the tensor data.
    pub len: u64,
}

/// Index over every tensor in an INT8 model directory.
#[derive(Debug, Default, Clone)]
pub struct Int8Index {
    tensors: HashMap<String, TensorLoc>,
}

fn parse_dtype(s: &str) -> Result<Dtype> {
    match s {
        "BF16" => Ok(Dtype::Bf16),
        "I8" => Ok(Dtype::I8),
        "F16" => Ok(Dtype::F16),
        "F32" => Ok(Dtype::F32),
        other => bail!("unsupported safetensors dtype {other}"),
    }
}

/// Chunk size of the parallel tensor reader.
const READ_CHUNK: usize = 8 << 20;

#[cfg(windows)]
fn read_at(f: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    std::os::windows::fs::FileExt::seek_read(f, buf, offset)
}

#[cfg(unix)]
fn read_at(f: &File, buf: &mut [u8], offset: u64) -> std::io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(f, buf, offset)
}

/// `len` bytes of `path` from `start`, fetched as `chunk`-sized positional reads on the rayon pool
/// (an NVMe drive serves several outstanding requests much faster than one).
fn read_range(path: &Path, start: u64, len: usize, chunk: usize) -> Result<Vec<u8>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut buf = vec![0u8; len];
    buf.par_chunks_mut(chunk.max(1)).enumerate().try_for_each(|(i, part)| {
        let mut done = 0usize;
        while done < part.len() {
            let n = read_at(&f, &mut part[done..], start + (i * chunk + done) as u64)?;
            if n == 0 {
                return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof));
            }
            done += n;
        }
        Ok(())
    })
    .with_context(|| format!("read {len} bytes at {start} of {}", path.display()))?;
    Ok(buf)
}

fn read_header(path: &Path) -> Result<(Value, u64)> {
    let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let mut n_buf = [0u8; 8];
    f.read_exact(&mut n_buf)?;
    let n = u64::from_le_bytes(n_buf);
    if n > 256 * 1024 * 1024 {
        bail!("safetensors header too large in {}", path.display());
    }
    let mut hdr = vec![0u8; n as usize];
    f.read_exact(&mut hdr)?;
    let v: Value = serde_json::from_slice(&hdr).context("parse safetensors header")?;
    Ok((v, 8 + n))
}

impl Int8Index {
    /// Scan `backbone/` and `ffn/` under `root` and index every tensor.
    pub fn open(root: &Path) -> Result<Self> {
        let mut idx = Self::default();
        for sub in ["backbone", "ffn"] {
            let dir = root.join(sub);
            let mut files: Vec<PathBuf> = fs::read_dir(&dir)
                .with_context(|| format!("read dir {}", dir.display()))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false))
                .collect();
            files.sort();
            for file in files {
                idx.add_file(&file)?;
            }
        }
        if idx.tensors.is_empty() {
            bail!("no tensors found under {}", root.display());
        }
        Ok(idx)
    }

    fn add_file(&mut self, path: &Path) -> Result<()> {
        let (hdr, base) = read_header(path)?;
        let obj = hdr
            .as_object()
            .ok_or_else(|| anyhow!("header is not an object in {}", path.display()))?;
        for (name, meta) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = parse_dtype(meta["dtype"].as_str().unwrap_or(""))?;
            let shape: Vec<usize> = meta["shape"]
                .as_array()
                .ok_or_else(|| anyhow!("missing shape for {name}"))?
                .iter()
                .map(|x| x.as_u64().unwrap_or(0) as usize)
                .collect();
            let offs = meta["data_offsets"]
                .as_array()
                .ok_or_else(|| anyhow!("missing data_offsets for {name}"))?;
            let s = offs[0].as_u64().unwrap_or(0);
            let e = offs[1].as_u64().unwrap_or(0);
            if e < s {
                bail!("bad data_offsets for {name}");
            }
            let loc = TensorLoc {
                file: path.to_path_buf(),
                dtype,
                shape,
                start: base + s,
                len: e - s,
            };
            if self.tensors.insert(name.clone(), loc).is_some() {
                bail!("duplicate tensor {name} across shards");
            }
        }
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Result<&TensorLoc> {
        self.tensors
            .get(name)
            .ok_or_else(|| anyhow!("tensor not found: {name}"))
    }

    fn read_raw(&self, name: &str) -> Result<(TensorLoc, Vec<u8>)> {
        let loc = self.get(name)?.clone();
        let buf = read_range(&loc.file, loc.start, loc.len as usize, READ_CHUNK)?;
        Ok((loc, buf))
    }

    /// Bytes of `count` rows (first dimension) starting at `first`, without reading the whole tensor.
    pub fn read_rows(&self, name: &str, first: usize, count: usize) -> Result<Vec<u8>> {
        let loc = self.get(name)?;
        let rows = loc.shape.first().copied().unwrap_or(0);
        if first.checked_add(count).is_none_or(|end| rows == 0 || end > rows) {
            bail!("{name}: rows {first}+{count} outside {rows}");
        }
        let stride = loc.len / rows as u64;
        read_range(&loc.file, loc.start + first as u64 * stride, count * stride as usize, READ_CHUNK)
    }

    /// Raw INT8 weight values, row-major [out, in].
    pub fn read_i8(&self, name: &str) -> Result<Vec<i8>> {
        let (loc, buf) = self.read_raw(name)?;
        if loc.dtype != Dtype::I8 {
            bail!("{name} is not I8");
        }
        Ok(buf.into_iter().map(|b| b as i8).collect())
    }

    /// BF16 tensor converted to f32 (an F32 tensor is returned as stored).
    pub fn read_bf16_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (loc, buf) = self.read_raw(name)?;
        if loc.dtype == Dtype::F32 {
            return Ok(buf.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect());
        }
        if loc.dtype != Dtype::Bf16 {
            bail!("{name} is not BF16");
        }
        Ok(buf
            .as_chunks::<2>().0.iter()
            .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
            .collect())
    }

    /// F16 tensor converted to f32.
    pub fn read_f16_f32(&self, name: &str) -> Result<Vec<f32>> {
        let (loc, buf) = self.read_raw(name)?;
        if loc.dtype != Dtype::F16 {
            bail!("{name} is not F16");
        }
        Ok(buf
            .as_chunks::<2>().0.iter()
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect())
    }

    /// Dequantize one INT8 group-128 matrix named `base` (without `.weight`)
    /// into row-major f32 [out, in]. Used for parity tests and the scalar reference.
    pub fn dequant_group128(&self, base: &str) -> Result<(Vec<f32>, usize, usize)> {
        let qloc = self.get(&format!("{base}.qweight"))?.clone();
        if qloc.shape.len() != 2 {
            bail!("{base}.qweight is not 2D");
        }
        let (out, inp) = (qloc.shape[0], qloc.shape[1]);
        if inp % GROUP != 0 {
            bail!("{base}: input dim {inp} not divisible by {GROUP}");
        }
        let q = self.read_i8(&format!("{base}.qweight"))?;
        let s = self.read_f16_f32(&format!("{base}.scale"))?;
        let ng = inp / GROUP;
        if s.len() != out * ng {
            bail!("{base}: scale len {} != {}", s.len(), out * ng);
        }
        let mut w = vec![0f32; out * inp];
        for r in 0..out {
            for g in 0..ng {
                let sc = s[r * ng + g];
                for k in 0..GROUP {
                    let c = g * GROUP + k;
                    w[r * inp + c] = q[r * inp + c] as f32 * sc;
                }
            }
        }
        Ok((w, out, inp))
    }
}

/// IEEE 754 half to single conversion.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 {
            sign << 31
        } else {
            // subnormal: normalize
            let mut e: i32 = -1;
            let mut m = mant;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            // value = mant * 2^-24; after normalizing, unbiased exponent = e - 14 + 1
            let exp32 = (e + 127 - 13) as u32;
            (sign << 31) | (exp32 << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        (sign << 31) | (0xff << 23) | (mant << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13)
    };
    f32::from_bits(bits)
}

/// Load an INT8 group-128 linear `base` (without `.weight`) as (q, scales, out, inp).
pub fn load_linear_i8(idx: &Int8Index, base: &str) -> Result<(Vec<i8>, Vec<f32>, usize, usize)> {
    let loc = idx.get(&format!("{base}.qweight"))?.clone();
    if loc.shape.len() != 2 {
        bail!("{base}.qweight is not 2D");
    }
    let (out, inp) = (loc.shape[0], loc.shape[1]);
    let q = idx.read_i8(&format!("{base}.qweight"))?;
    let s = idx.read_f16_f32(&format!("{base}.scale"))?;
    Ok((q, s, out, inp))
}

fn single_layer_store(idx: &Int8Index) -> WeightStore {
    WeightStore::new(idx.clone(), 0)
}

fn check_seq(xs: &[f32], tl: usize, hidden: usize) -> Result<()> {
    if tl == 0 || xs.len() != tl * hidden {
        bail!("input len {} != {tl}*{hidden}", xs.len());
    }
    Ok(())
}

/// SwiGLU MLP of one Qwen3.8-27B layer.
pub fn ffn_swiglu_int8(idx: &Int8Index, layer: usize, x: &[f32]) -> Result<Vec<f32>> {
    let cfg = Qwen38Config::qwen38_27b();
    check_seq(x, x.len() / cfg.hidden, cfg.hidden)?;
    mlp_forward(&mut single_layer_store(idx), &cfg, layer, x)
}

/// Gated DeltaNet layer of Qwen3.8-27B from an empty state (prefill over `tl` tokens).
pub fn gdn_forward_int8(idx: &Int8Index, layer: usize, xs: &[f32], tl: usize) -> Result<Vec<f32>> {
    let cfg = Qwen38Config::qwen38_27b();
    check_seq(xs, tl, cfg.hidden)?;
    gdn_forward(&mut single_layer_store(idx), &cfg, layer, xs, &mut GdnState::default())
}

/// Gated full-attention layer of Qwen3.8-27B from an empty cache (positions `0..tl`).
pub fn attn_forward_int8(idx: &Int8Index, layer: usize, xs: &[f32], tl: usize) -> Result<Vec<f32>> {
    let cfg = Qwen38Config::qwen38_27b();
    check_seq(xs, tl, cfg.hidden)?;
    attn_forward(&mut single_layer_store(idx), &cfg, layer, xs, 0, &mut AttnState::default())
}

/// One row of the group-128 product on AVX-512F: i8 -> f32 widening, FMA, one scale per group.
///
/// # Safety
/// The CPU must support AVX-512F; `row.len() == x.len() == scales.len() * GROUP`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn row_dot_avx512(row: &[i8], scales: &[f32], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut total = _mm512_setzero_ps();
    for (g, &sc) in scales.iter().enumerate() {
        let mut part = _mm512_setzero_ps();
        let mut other = _mm512_setzero_ps();
        let base = g * GROUP;
        for k in (0..GROUP).step_by(32) {
            // SAFETY: base + k + 32 <= scales.len() * GROUP == row.len() == x.len()
            unsafe {
                let w0 = _mm_loadu_si128(row.as_ptr().add(base + k).cast());
                let w1 = _mm_loadu_si128(row.as_ptr().add(base + k + 16).cast());
                let f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w0));
                let f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w1));
                part = _mm512_fmadd_ps(f0, _mm512_loadu_ps(x.as_ptr().add(base + k)), part);
                other = _mm512_fmadd_ps(f1, _mm512_loadu_ps(x.as_ptr().add(base + k + 16)), other);
            }
        }
        total = _mm512_fmadd_ps(_mm512_add_ps(part, other), _mm512_set1_ps(sc), total);
    }
    _mm512_reduce_add_ps(total)
}

fn row_dot_portable(row: &[i8], scales: &[f32], x: &[f32]) -> f32 {
    let mut acc = 0f32;
    for (g, &sc) in scales.iter().enumerate() {
        let base = g * GROUP;
        let mut lanes = [0f32; 16];
        for (w, v) in row[base..base + GROUP].as_chunks::<16>().0.iter().zip(x[base..base + GROUP].as_chunks::<16>().0.iter()) {
            for i in 0..16 {
                lanes[i] += w[i] as f32 * v[i];
            }
        }
        acc += lanes.iter().sum::<f32>() * sc;
    }
    acc
}

fn row_dot(row: &[i8], scales: &[f32], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") {
        // SAFETY: feature detected above; callers pass equal-length slices (checked in gemv).
        return unsafe { row_dot_avx512(row, scales, x) };
    }
    row_dot_portable(row, scales, x)
}

/// Production GEMV for an INT8 group-128 matrix: rows in parallel, AVX-512F when available.
/// Activations stay in f32, so results match the scalar reference up to float summation order.
pub fn gemv_i8_group128(q: &[i8], s: &[f32], out: usize, inp: usize, x: &[f32], y: &mut [f32]) {
    assert_eq!(inp % GROUP, 0, "inp must be a multiple of GROUP");
    assert_eq!(q.len(), out * inp);
    assert_eq!(s.len(), out * (inp / GROUP));
    assert_eq!(x.len(), inp);
    assert_eq!(y.len(), out);
    let ng = inp / GROUP;
    y.par_chunks_mut(16).enumerate().for_each(|(chunk, ys)| {
        for (i, v) in ys.iter_mut().enumerate() {
            let r = chunk * 16 + i;
            *v = row_dot(&q[r * inp..(r + 1) * inp], &s[r * ng..(r + 1) * ng], x);
        }
    });
}

/// Largest activation count served by the multi-row kernel.
const MULTI_ROWS: usize = 8;

/// `R` weight rows against `N` activation vectors. Each group of 128 weights is widened once and
/// each activation load is shared by the `R` rows; per (row, vector) the operations and their
/// order are those of `row_dot_avx512`, so the results are the same bits.
///
/// # Safety
/// The CPU must support AVX-512F; `rows[r].len()` and every `xs[t].len()` equal
/// `scales[r].len() * GROUP`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[expect(clippy::needless_range_loop, reason = "the group index g addresses several rows (scales[r][g]) inside the unrolled SIMD loop; an iterator form would not be clearer")]
unsafe fn rows_dot_multi_avx512<const R: usize, const N: usize>(rows: [&[i8]; R], scales: [&[f32]; R], xs: &[&[f32]; N]) -> [[f32; N]; R] {
    use std::arch::x86_64::*;
    let mut total = [[_mm512_setzero_ps(); N]; R];
    for g in 0..scales[0].len() {
        let mut part = [[_mm512_setzero_ps(); N]; R];
        let mut other = [[_mm512_setzero_ps(); N]; R];
        let base = g * GROUP;
        for k in (0..GROUP).step_by(32) {
            // SAFETY: base + k + 32 <= scales[r].len() * GROUP == rows[r].len() == xs[t].len()
            unsafe {
                let f: [[__m512; 2]; R] = std::array::from_fn(|r| {
                    let w0 = _mm_loadu_si128(rows[r].as_ptr().add(base + k).cast());
                    let w1 = _mm_loadu_si128(rows[r].as_ptr().add(base + k + 16).cast());
                    [_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w0)), _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(w1))]
                });
                for (t, x) in xs.iter().enumerate() {
                    let x0 = _mm512_loadu_ps(x.as_ptr().add(base + k));
                    let x1 = _mm512_loadu_ps(x.as_ptr().add(base + k + 16));
                    for r in 0..R {
                        part[r][t] = _mm512_fmadd_ps(f[r][0], x0, part[r][t]);
                        other[r][t] = _mm512_fmadd_ps(f[r][1], x1, other[r][t]);
                    }
                }
            }
        }
        for r in 0..R {
            let scale = _mm512_set1_ps(scales[r][g]);
            for t in 0..N {
                total[r][t] = _mm512_fmadd_ps(_mm512_add_ps(part[r][t], other[r][t]), scale, total[r][t]);
            }
        }
    }
    total.map(|row| row.map(|t| _mm512_reduce_add_ps(t)))
}

/// Consecutive rows of one matrix starting at `first` against `N` activation vectors, into `ys`
/// `[rows, N]`.
///
/// # Safety
/// The CPU must support AVX-512F; `q` is `[out, inp]`, `s` is `[out, inp / GROUP]`, every `x[t]`
/// has `inp` values and the rows `first..first + ys.len() / N` exist.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn row_chunk_avx512<const N: usize>(q: &[i8], s: &[f32], inp: usize, x: &[&[f32]; N], first: usize, ys: &mut [f32]) {
    let ng = inp / GROUP;
    let row = |r: usize| &q[r * inp..(r + 1) * inp];
    let scale = |r: usize| &s[r * ng..(r + 1) * ng];
    let (pairs, last) = ys.as_chunks_mut::<N>().0.as_chunks_mut::<2>();
    let done = pairs.len() * 2;
    for (i, dst) in pairs.iter_mut().enumerate() {
        let r = first + 2 * i;
        // SAFETY: forwarded from the caller
        *dst = unsafe { rows_dot_multi_avx512::<2, N>([row(r), row(r + 1)], [scale(r), scale(r + 1)], x) };
    }
    if let [dst] = last {
        let r = first + done;
        // SAFETY: forwarded from the caller
        *dst = unsafe { rows_dot_multi_avx512::<1, N>([row(r)], [scale(r)], x) }[0];
    }
}

/// `gemm_i8_group128` for exactly `N` activation vectors: every weight row is read once.
///
/// # Safety
/// The CPU must support AVX-512F; the slice lengths are those checked by `gemm_i8_group128`.
#[cfg(target_arch = "x86_64")]
unsafe fn gemm_multirow_avx512<const N: usize>(q: &[i8], s: &[f32], out: usize, inp: usize, xs: &[f32], y: &mut [f32]) {
    let x: [&[f32]; N] = std::array::from_fn(|t| &xs[t * inp..(t + 1) * inp]);
    let mut by_row = vec![0f32; out * N]; // [out, N]
    by_row.par_chunks_mut(16 * N).enumerate().for_each(|(chunk, ys)| {
        // SAFETY: the caller detected AVX-512F; lengths are those of `gemm_i8_group128`.
        unsafe { row_chunk_avx512::<N>(q, s, inp, &x, chunk * 16, ys) };
    });
    transpose_into(&by_row, out, N, y);
}

/// One block of up to `MULTI_ROWS` activation vectors through several matrices, as one parallel
/// loop over the row chunks of all of them. `by_row[m]` is `[out_m, n]`.
///
/// # Safety
/// The CPU must support AVX-512F; every matrix is `(q, s, out)` with `inp` columns and `xs` holds
/// whole vectors of `inp` values.
#[cfg(target_arch = "x86_64")]
unsafe fn many_block_avx512(mats: &[(&[i8], &[f32], usize)], inp: usize, xs: &[f32], by_row: &mut [Vec<f32>]) {
    let n = xs.len() / inp;
    let ng = inp / GROUP;
    let mut tasks: Vec<(usize, usize, &mut [f32])> = Vec::new();
    for (m, buf) in by_row.iter_mut().enumerate() {
        tasks.extend(buf.chunks_mut(16 * n).enumerate().map(|(c, ys)| (m, c * 16, ys)));
    }
    tasks.into_par_iter().for_each(|(m, first, ys)| {
        let (q, s, _) = mats[m];
        if n == 1 {
            for (i, v) in ys.iter_mut().enumerate() {
                let r = first + i;
                *v = row_dot(&q[r * inp..(r + 1) * inp], &s[r * ng..(r + 1) * ng], xs);
            }
            return;
        }
        macro_rules! chunk {
            ($n:literal) => {{
                let x: [&[f32]; $n] = std::array::from_fn(|t| &xs[t * inp..(t + 1) * inp]);
                // SAFETY: the caller detected AVX-512F; lengths are checked by the public entry.
                unsafe { row_chunk_avx512::<$n>(q, s, inp, &x, first, ys) }
            }};
        }
        match n {
            2 => chunk!(2),
            3 => chunk!(3),
            4 => chunk!(4),
            5 => chunk!(5),
            6 => chunk!(6),
            7 => chunk!(7),
            _ => chunk!(8),
        }
    });
}

/// The same activations `[tl, inp]` through several INT8 group-128 matrices `(q, s, out)`; the
/// result for each is `[tl, out]` with the bits of `gemm_i8_group128`. The matrices share one
/// parallel loop, so the worker threads are woken once.
pub fn gemm_i8_group128_many(mats: &[(&[i8], &[f32], usize)], inp: usize, xs: &[f32]) -> Vec<Vec<f32>> {
    assert!(inp.is_multiple_of(GROUP) && !xs.is_empty() && xs.len().is_multiple_of(inp));
    let tl = xs.len() / inp;
    for &(q, s, out) in mats {
        assert_eq!(q.len(), out * inp);
        assert_eq!(s.len(), out * (inp / GROUP));
    }
    let mut ys: Vec<Vec<f32>> = mats.iter().map(|&(_, _, out)| vec![0f32; tl * out]).collect();
    let kernel = active_kernel();
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx512f") && (kernel == Int8Kernel::F32 || tl < FAST_ROWS) {
        for (block, x) in xs.chunks(MULTI_ROWS * inp).enumerate() {
            let (at, n) = (block * MULTI_ROWS, x.len() / inp);
            let mut by_row: Vec<Vec<f32>> = mats.iter().map(|&(_, _, out)| vec![0f32; out * n]).collect();
            // SAFETY: AVX-512F detected; the lengths were asserted above.
            unsafe { many_block_avx512(mats, inp, x, &mut by_row) };
            for ((y, buf), &(_, _, out)) in ys.iter_mut().zip(&by_row).zip(mats) {
                transpose_into(buf, out, n, &mut y[at * out..(at + n) * out]);
            }
        }
        return ys;
    }
    for (y, &(q, s, out)) in ys.iter_mut().zip(mats) {
        gemm_i8_group128_with(kernel, q, s, out, inp, xs, y);
    }
    ys
}

/// `by_row` `[out, tl]` into `y` `[tl, out]`.
fn transpose_into(by_row: &[f32], out: usize, tl: usize, y: &mut [f32]) {
    y.par_chunks_mut(out).enumerate().for_each(|(t, yt)| {
        for (r, v) in yt.iter_mut().enumerate() {
            *v = by_row[r * tl + t];
        }
    });
}

/// Arithmetic used by `gemm_i8_group128` for blocks of `FAST_ROWS` or more activation vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Int8Kernel {
    /// f32 FMA; same bits as `gemv_i8_group128`. The default and the reference.
    F32,
    /// Activations rounded to BF16, `vdpbf16ps`.
    Bf16,
}

impl Int8Kernel {
    /// Value of `VIVY_INT8_KERNEL`; unset means `F32`.
    pub fn parse(name: Option<&str>) -> Option<Self> {
        match name {
            None | Some("f32") => Some(Self::F32),
            Some("bf16") => Some(Self::Bf16),
            Some(_) => None,
        }
    }
}

/// Fewest activation vectors for which a non-`F32` kernel is used.
const FAST_ROWS: usize = 8;

/// Kernel selected by `VIVY_INT8_KERNEL`, read once.
fn active_kernel() -> Int8Kernel {
    static KERNEL: OnceLock<Int8Kernel> = OnceLock::new();
    *KERNEL.get_or_init(|| {
        let name = std::env::var_os("VIVY_INT8_KERNEL").map(|v| v.to_string_lossy().into_owned());
        let kernel = Int8Kernel::parse(name.as_deref());
        kernel.unwrap_or_else(|| panic!("VIVY_INT8_KERNEL must be f32 or bf16, not {name:?}"))
    })
}

/// `[tl, inp]` activations through an INT8 group-128 matrix into `y` `[tl, out]`. Each weight row is
/// shared by several tokens, so prefills are not memory-bound. With the default `F32` kernel every
/// token gets the same bits as `gemv_i8_group128`.
pub fn gemm_i8_group128(q: &[i8], s: &[f32], out: usize, inp: usize, xs: &[f32], y: &mut [f32]) {
    gemm_i8_group128_with(active_kernel(), q, s, out, inp, xs, y);
}

/// `gemm_i8_group128` with an explicit kernel. A kernel the CPU lacks runs as `F32`.
pub fn gemm_i8_group128_with(kernel: Int8Kernel, q: &[i8], s: &[f32], out: usize, inp: usize, xs: &[f32], y: &mut [f32]) {
    assert!(inp.is_multiple_of(GROUP) && !xs.is_empty() && xs.len().is_multiple_of(inp));
    let tl = xs.len() / inp;
    assert_eq!(y.len(), tl * out);
    assert_eq!(q.len(), out * inp);
    assert_eq!(s.len(), out * (inp / GROUP));
    #[cfg(target_arch = "x86_64")]
    if tl > 1 && std::arch::is_x86_feature_detected!("avx512f") {
        if tl >= FAST_ROWS && approx::supported(kernel) {
            approx::gemm(kernel, q, s, out, inp, xs, y);
            return;
        }
        for (x, yb) in xs.chunks(MULTI_ROWS * inp).zip(y.chunks_mut(MULTI_ROWS * out)) {
            // SAFETY: AVX-512F detected above; the lengths were asserted above.
            unsafe {
                match x.len() / inp {
                    1 => gemv_i8_group128(q, s, out, inp, x, yb),
                    2 => gemm_multirow_avx512::<2>(q, s, out, inp, x, yb),
                    3 => gemm_multirow_avx512::<3>(q, s, out, inp, x, yb),
                    4 => gemm_multirow_avx512::<4>(q, s, out, inp, x, yb),
                    5 => gemm_multirow_avx512::<5>(q, s, out, inp, x, yb),
                    6 => gemm_multirow_avx512::<6>(q, s, out, inp, x, yb),
                    7 => gemm_multirow_avx512::<7>(q, s, out, inp, x, yb),
                    _ => gemm_multirow_avx512::<MULTI_ROWS>(q, s, out, inp, x, yb),
                }
            }
        }
        return;
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kernel;
    for (x, yt) in xs.chunks_exact(inp).zip(y.chunks_exact_mut(out)) {
        gemv_i8_group128(q, s, out, inp, x, yt);
    }
}

/// Per-column scales of one row of a segmented matrix, written run by run in whole 16-lane
/// stores; the next run overwrites the excess. `buf` holds `inp + 16` values.
///
/// # Safety
/// The CPU must support AVX-512F; `runs` sum to at most `buf.len() - 16`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn spread_scales_avx512(buf: &mut [f32], scales: &[f32], runs: &[usize]) {
    use std::arch::x86_64::*;
    let mut at = 0;
    for (&len, &sc) in runs.iter().zip(scales) {
        let v = _mm512_set1_ps(sc);
        for k in (0..len).step_by(16) {
            // SAFETY: at + k < at + len <= inp, so at + k + 16 <= inp + 16
            unsafe { _mm512_storeu_ps(buf.as_mut_ptr().add(at + k), v) };
        }
        at += len;
    }
}

/// `R` segmented weight rows against `N` activation vectors, with the operations of the reference
/// (`dot` of the dequantized row): per (row, vector) 16 separate lanes, multiply then add, lanes
/// summed in order, then the tail. Rows are interleaved so that their addition chains overlap.
///
/// # Safety
/// The CPU must support AVX-512F; every `xs[t]` has the row length and every `scales[r]` at
/// least as many values.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn segmented_dot_avx512<const R: usize, const N: usize>(rows: [&[i8]; R], scales: [&[f32]; R], xs: &[&[f32]; N]) -> [[f32; N]; R] {
    use std::arch::x86_64::*;
    let len = rows[0].len();
    let mut acc = [[_mm512_setzero_ps(); N]; R];
    let wide = len / 16 * 16;
    for k in (0..wide).step_by(16) {
        // SAFETY: k + 16 <= len, which every slice covers
        unsafe {
            let x: [__m512; N] = std::array::from_fn(|t| _mm512_loadu_ps(xs[t].as_ptr().add(k)));
            for r in 0..R {
                let q = _mm_loadu_si128(rows[r].as_ptr().add(k).cast());
                let w = _mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(q)), _mm512_loadu_ps(scales[r].as_ptr().add(k)));
                for t in 0..N {
                    acc[r][t] = _mm512_add_ps(acc[r][t], _mm512_mul_ps(w, x[t]));
                }
            }
        }
    }
    std::array::from_fn(|r| {
        std::array::from_fn(|t| {
            let mut lanes = [0f32; 16];
            // SAFETY: `lanes` holds 16 values
            unsafe { _mm512_storeu_ps(lanes.as_mut_ptr(), acc[r][t]) };
            let tail: f32 = (wide..len).map(|k| (rows[r][k] as f32 * scales[r][k]) * xs[t][k]).sum();
            lanes.iter().sum::<f32>() + tail
        })
    })
}

/// Tokens `first..first + N` of `R` rows into `ys` `[R, tl]`.
///
/// # Safety
/// As `segmented_dot_avx512`; the slice lengths are those checked by `gemm_segmented_i8`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn segmented_block_avx512<const R: usize, const N: usize>(rows: [&[i8]; R], scales: [&[f32]; R], xs: &[f32], first: usize, ys: &mut [f32]) {
    let inp = rows[0].len();
    let tl = xs.len() / inp;
    let x: [&[f32]; N] = std::array::from_fn(|t| &xs[(first + t) * inp..(first + t + 1) * inp]);
    // SAFETY: forwarded from the caller
    let res = unsafe { segmented_dot_avx512::<R, N>(rows, scales, &x) };
    for (r, out) in res.iter().enumerate() {
        ys[r * tl + first..r * tl + first + N].copy_from_slice(out);
    }
}

/// Every token of `R` rows, in token blocks of 8, 4 and 1.
///
/// # Safety
/// As `segmented_block_avx512`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn segmented_tokens_avx512<const R: usize>(rows: [&[i8]; R], scales: [&[f32]; R], xs: &[f32], ys: &mut [f32]) {
    let tl = xs.len() / rows[0].len();
    let mut t = 0;
    // SAFETY: forwarded from the caller
    unsafe {
        while t + 8 <= tl {
            segmented_block_avx512::<R, 8>(rows, scales, xs, t, ys);
            t += 8;
        }
        while t + 4 <= tl {
            segmented_block_avx512::<R, 4>(rows, scales, xs, t, ys);
            t += 4;
        }
        while t < tl {
            segmented_block_avx512::<R, 1>(rows, scales, xs, t, ys);
            t += 1;
        }
    }
}

/// `[tl, inp]` activations through a matrix whose input columns are consecutive runs of `runs[i]`
/// columns sharing the scale `s[row * runs.len() + i]` (the resident FFN down projection).
pub fn gemm_segmented_i8(q: &[i8], s: &[f32], runs: &[usize], out: usize, inp: usize, xs: &[f32], y: &mut [f32]) {
    assert!(inp > 0 && !xs.is_empty() && xs.len().is_multiple_of(inp));
    let tl = xs.len() / inp;
    assert_eq!(y.len(), tl * out);
    assert_eq!(q.len(), out * inp);
    assert_eq!(runs.iter().sum::<usize>(), inp);
    assert_eq!(s.len(), out * runs.len());
    let nr = runs.len();
    #[cfg(target_arch = "x86_64")]
    let wide = std::arch::is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    let wide = false;
    let mut by_row = vec![0f32; out * tl]; // [out, tl]
    let row = |r: usize| &q[r * inp..(r + 1) * inp];
    let scales = |r: usize| &s[r * nr..(r + 1) * nr];
    let stride = inp + 16;
    by_row.par_chunks_mut(16 * tl).enumerate().for_each_init(
        || vec![0f32; 4 * stride],
        |buf, (chunk, ys)| {
            let first = chunk * 16;
            let count = ys.len() / tl;
            let mut i = 0;
            #[cfg(target_arch = "x86_64")]
            if wide {
                // SAFETY: AVX-512F detected; lengths asserted above, each buffer has inp + 16.
                unsafe {
                    while i + 4 <= count {
                        for (j, part) in buf.chunks_exact_mut(stride).enumerate() {
                            spread_scales_avx512(part, scales(first + i + j), runs);
                        }
                        let w: [&[f32]; 4] = std::array::from_fn(|j| &buf[j * stride..j * stride + inp]);
                        segmented_tokens_avx512::<4>(std::array::from_fn(|j| row(first + i + j)), w, xs, &mut ys[i * tl..(i + 4) * tl]);
                        i += 4;
                    }
                    while i < count {
                        spread_scales_avx512(&mut buf[..stride], scales(first + i), runs);
                        segmented_tokens_avx512::<1>([row(first + i)], [&buf[..inp]], xs, &mut ys[i * tl..(i + 1) * tl]);
                        i += 1;
                    }
                }
                return;
            }
            while i < count {
                let r = first + i;
                let mut at = 0;
                for (&len, &sc) in runs.iter().zip(scales(r)) {
                    for (d, &v) in buf[at..at + len].iter_mut().zip(&row(r)[at..at + len]) {
                        *d = v as f32 * sc;
                    }
                    at += len;
                }
                for (t, v) in ys[i * tl..(i + 1) * tl].iter_mut().enumerate() {
                    *v = crate::qwen38::dot(&buf[..inp], &xs[t * inp..(t + 1) * inp]);
                }
                i += 1;
            }
        },
    );
    transpose_into(&by_row, out, tl, y);
}

/// Scalar reference GEMV for an INT8 group-128 matrix.
/// `q`: [out, inp] row-major int8, `s`: [out, inp/GROUP] f32 scales, `x`: [inp].
/// Writes `y[out]` = W·x without materializing the dequantized matrix.
pub fn gemv_i8_group128_scalar(q: &[i8], s: &[f32], out: usize, inp: usize, x: &[f32], y: &mut [f32]) {
    assert_eq!(inp % GROUP, 0, "inp must be a multiple of GROUP");
    assert_eq!(q.len(), out * inp);
    assert_eq!(s.len(), out * (inp / GROUP));
    assert_eq!(x.len(), inp);
    assert_eq!(y.len(), out);
    let ng = inp / GROUP;
    for r in 0..out {
        let mut acc = 0f32;
        let row = &q[r * inp..(r + 1) * inp];
        for g in 0..ng {
            let mut part = 0f32;
            let base = g * GROUP;
            for k in 0..GROUP {
                part += row[base + k] as f32 * x[base + k];
            }
            acc += part * s[r * ng + g];
        }
        y[r] = acc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn read_f32_file(p: &std::path::Path) -> Vec<f32> {
        fs::read(p)
            .unwrap()
            .as_chunks::<4>().0.iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Real-data check against the BF16 reference (run with --ignored; needs the INT8 model on D:).
    #[test]
    #[ignore]
    fn ffn_layer0_matches_bf16_reference() {
        let root = PathBuf::from(concat!(env!("VIVY_MODEL_DIR"), "/vivy_30b/qwen3_8_27b/int8"));
        let meta = PathBuf::from(concat!(env!("VIVY_MODEL_DIR"), "/vivy_30b/qwen3_8_27b/meta"));
        let x = read_f32_file(&meta.join("ffn_ref_layer00_x.f32"));
        let y_ref = read_f32_file(&meta.join("ffn_ref_layer00_y.f32"));
        let idx = Int8Index::open(&root).unwrap();
        let y = ffn_swiglu_int8(&idx, 0, &x).unwrap();
        let (mut num, mut den, mut dot, mut na, mut nb) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for (a, b) in y.iter().zip(y_ref.iter()) {
            let (a, b) = (*a as f64, *b as f64);
            num += (a - b) * (a - b);
            den += b * b;
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let rel = (num / den).sqrt();
        let cos = dot / (na.sqrt() * nb.sqrt());
        println!("ffn layer0: rel_err={rel:.6} cosine={cos:.6}");
        assert!(cos > 0.999, "cosine {cos} below 0.999");
    }

    /// Real-data check of the Gated DeltaNet layer 0 against the transformers reference
    /// (run with --ignored; needs the INT8 model on D: and the dumped reference).
    #[test]
    #[ignore]
    fn gdn_layer0_matches_reference() {
        let root = PathBuf::from(concat!(env!("VIVY_MODEL_DIR"), "/vivy_30b/qwen3_8_27b/int8"));
        let meta = PathBuf::from(concat!(env!("VIVY_MODEL_DIR"), "/vivy_30b/qwen3_8_27b/meta"));
        let x = read_f32_file(&meta.join("gdn_ref_layer00_x.f32"));
        let y_ref = read_f32_file(&meta.join("gdn_ref_layer00_y.f32"));
        let tl = x.len() / 5120;
        let idx = Int8Index::open(&root).unwrap();
        let y = gdn_forward_int8(&idx, 0, &x, tl).unwrap();
        assert_eq!(y.len(), y_ref.len());
        let (mut num, mut den, mut dot, mut na, mut nb) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for (a, b) in y.iter().zip(y_ref.iter()) {
            let (a, b) = (*a as f64, *b as f64);
            num += (a - b) * (a - b);
            den += b * b;
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let rel = (num / den).sqrt();
        let cos = dot / (na.sqrt() * nb.sqrt());
        println!("gdn layer0: rel_err={rel:.6} cosine={cos:.6}");
        assert!(cos > 0.999, "cosine {cos} below 0.999");
    }

    /// Real-data check of the gated full-attention layer 3 against the transformers reference.
    #[test]
    #[ignore]
    fn attn_layer3_matches_reference() {
        let root = PathBuf::from(concat!(env!("VIVY_MODEL_DIR"), "/vivy_30b/qwen3_8_27b/int8"));
        let meta = PathBuf::from(concat!(env!("VIVY_MODEL_DIR"), "/vivy_30b/qwen3_8_27b/meta"));
        let x = read_f32_file(&meta.join("attn_ref_layer03_x.f32"));
        let y_ref = read_f32_file(&meta.join("attn_ref_layer03_y.f32"));
        let tl = x.len() / 5120;
        let idx = Int8Index::open(&root).unwrap();
        let y = attn_forward_int8(&idx, 3, &x, tl).unwrap();
        let (mut num, mut den, mut dot, mut na, mut nb) = (0f64, 0f64, 0f64, 0f64, 0f64);
        for (a, b) in y.iter().zip(y_ref.iter()) {
            let (a, b) = (*a as f64, *b as f64);
            num += (a - b) * (a - b);
            den += b * b;
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        let rel = (num / den).sqrt();
        let cos = dot / (na.sqrt() * nb.sqrt());
        println!("attn layer3: rel_err={rel:.6} cosine={cos:.6}");
        assert!(cos > 0.999, "cosine {cos} below 0.999");
    }

    #[test]
    fn gemv_group128_matches_dequant_matmul() {
        // deterministic pseudo-random data, out=5, inp=256 (two groups per row)
        let (out, inp) = (5usize, 2 * GROUP);
        let mut seed: u32 = 12345;
        let mut next = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            ((seed >> 16) & 0xff) as i32
        };
        let q: Vec<i8> = (0..out * inp).map(|_| (next() - 128).clamp(-127, 127) as i8).collect();
        let s: Vec<f32> = (0..out * (inp / GROUP)).map(|i| 0.001 * (i as f32 + 1.0)).collect();
        let x: Vec<f32> = (0..inp).map(|i| ((i % 7) as f32 - 3.0) * 0.25).collect();
        let mut y = vec![0f32; out];
        gemv_i8_group128_scalar(&q, &s, out, inp, &x, &mut y);
        // reference: dequantize then dense product
        for r in 0..out {
            let mut want = 0f32;
            for c in 0..inp {
                let sc = s[r * (inp / GROUP) + c / GROUP];
                want += q[r * inp + c] as f32 * sc * x[c];
            }
            assert!((y[r] - want).abs() < 1e-3, "row {r}: {} vs {}", y[r], want);
        }
    }

    fn write_st(path: &Path, tensors: &[(&str, &str, Vec<usize>, Vec<u8>)]) {
        let mut hdr = serde_json::Map::new();
        let mut data: Vec<u8> = Vec::new();
        for (name, dt, shape, bytes) in tensors {
            let s = data.len();
            data.extend_from_slice(bytes);
            let e = data.len();
            hdr.insert(
                name.to_string(),
                serde_json::json!({"dtype": dt, "shape": shape, "data_offsets": [s, e]}),
            );
        }
        let hdr_bytes = serde_json::to_vec(&Value::Object(hdr)).unwrap();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&hdr_bytes).unwrap();
        f.write_all(&data).unwrap();
    }

    fn tmp_root(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("dense_int8_test_{tag}_{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(d.join("backbone")).unwrap();
        fs::create_dir_all(d.join("ffn")).unwrap();
        d
    }

    #[test]
    fn fast_gemv_matches_scalar_reference() {
        // odd row count and several groups, so rayon chunking and SIMD lanes are both exercised
        let (out, inp) = (37usize, 3 * GROUP);
        let mut seed: u32 = 99;
        let mut next = || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            ((seed >> 16) & 0xff) as i32
        };
        let q: Vec<i8> = (0..out * inp).map(|_| (next() - 128).clamp(-127, 127) as i8).collect();
        let s: Vec<f32> = (0..out * (inp / GROUP)).map(|_| 0.0005 * (next() as f32 + 1.0)).collect();
        let x: Vec<f32> = (0..inp).map(|_| (next() - 128) as f32 / 64.0).collect();
        let (mut a, mut b) = (vec![0f32; out], vec![0f32; out]);
        gemv_i8_group128_scalar(&q, &s, out, inp, &x, &mut a);
        gemv_i8_group128(&q, &s, out, inp, &x, &mut b);
        for r in 0..out {
            let tol = 1e-3 * a[r].abs().max(1.0);
            assert!((a[r] - b[r]).abs() < tol, "row {r}: scalar {} fast {}", a[r], b[r]);
        }
    }

    #[test]
    fn batched_gemm_matches_scalar_per_token() {
        // 37 rows, 3 groups, 7 tokens: covers the 4-token block and its remainder
        let (out, inp, tl) = (37usize, 3 * GROUP, 7usize);
        let q: Vec<i8> = (0..out * inp).map(|i| ((i * 31 % 255) as i32 - 127) as i8).collect();
        let s: Vec<f32> = (0..out * (inp / GROUP)).map(|i| 0.0003 * (i % 11 + 1) as f32).collect();
        let xs: Vec<f32> = (0..tl * inp).map(|i| ((i * 17 % 129) as f32 - 64.0) / 32.0).collect();
        let mut got = vec![0f32; tl * out];
        gemm_i8_group128(&q, &s, out, inp, &xs, &mut got);
        for t in 0..tl {
            let mut want = vec![0f32; out];
            gemv_i8_group128_scalar(&q, &s, out, inp, &xs[t * inp..(t + 1) * inp], &mut want);
            for r in 0..out {
                let tol = 1e-3 * want[r].abs().max(1.0);
                assert!((got[t * out + r] - want[r]).abs() < tol, "t {t} row {r}: {} vs {}", got[t * out + r], want[r]);
            }
        }
    }

    /// (q, scales, activations) with values whose products round, so any change of summation
    /// order shows up in the low bits.
    fn rounding_case(out: usize, inp: usize, tl: usize) -> (Vec<i8>, Vec<f32>, Vec<f32>) {
        let mut seed: u32 = 2026;
        let mut next = move || {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            (seed >> 8) & 0x00ff_ffff
        };
        let q = (0..out * inp).map(|_| (next() % 255) as i32 - 127).map(|v| v as i8).collect();
        let s = (0..out * (inp / GROUP)).map(|_| (next() % 100_003 + 1) as f32 / 7.0e7).collect();
        let xs = (0..tl * inp).map(|_| (next() % 2_000_003) as f32 / 333_333.0 - 3.0).collect();
        (q, s, xs)
    }

    #[test]
    fn multirow_gemm_is_bit_identical_to_single_row_gemv() {
        let (out, inp) = (37usize, 5 * GROUP);
        for tl in 2..=8 {
            let (q, s, xs) = rounding_case(out, inp, tl);
            let mut got = vec![0f32; tl * out];
            gemm_i8_group128(&q, &s, out, inp, &xs, &mut got);
            for (t, (x, row)) in xs.chunks_exact(inp).zip(got.chunks_exact(out)).enumerate() {
                let mut want = vec![0f32; out];
                gemv_i8_group128(&q, &s, out, inp, x, &mut want);
                for r in 0..out {
                    assert_eq!(row[r].to_bits(), want[r].to_bits(), "tl {tl} token {t} row {r}: {} vs {}", row[r], want[r]);
                }
            }
        }
    }

    #[test]
    fn long_prefill_gemm_matches_scalar_per_token() {
        // 11 tokens: the dequantize-once path, including its 4-token remainder
        let (out, inp, tl) = (37usize, 3 * GROUP, 11usize);
        let (q, s, xs) = rounding_case(out, inp, tl);
        let mut got = vec![0f32; tl * out];
        gemm_i8_group128(&q, &s, out, inp, &xs, &mut got);
        for (t, (x, row)) in xs.chunks_exact(inp).zip(got.chunks_exact(out)).enumerate() {
            let mut want = vec![0f32; out];
            gemv_i8_group128_scalar(&q, &s, out, inp, x, &mut want);
            for r in 0..out {
                let tol = 1e-3 * want[r].abs().max(1.0);
                assert!((row[r] - want[r]).abs() < tol, "token {t} row {r}: {} vs {}", row[r], want[r]);
            }
        }
    }

    fn assert_gemm_equals_gemv_bits(out: usize, inp: usize, tl: usize) {
        let (q, s, xs) = rounding_case(out, inp, tl);
        let mut got = vec![0f32; tl * out];
        gemm_i8_group128_with(Int8Kernel::F32, &q, &s, out, inp, &xs, &mut got);
        for (t, (x, row)) in xs.chunks_exact(inp).zip(got.chunks_exact(out)).enumerate() {
            let mut want = vec![0f32; out];
            gemv_i8_group128(&q, &s, out, inp, x, &mut want);
            for r in 0..out {
                assert_eq!(row[r].to_bits(), want[r].to_bits(), "tl {tl} token {t} row {r}: {} vs {}", row[r], want[r]);
            }
        }
    }

    #[test]
    fn long_f32_gemm_is_bit_identical_to_single_row_gemv() {
        for tl in [9, 12, 16, 17, 24, 25, 33] {
            assert_gemm_equals_gemv_bits(37, 3 * GROUP, tl);
        }
    }

    #[test]
    fn approximate_kernels_stay_close_for_any_row_and_token_count() {
        // row counts and token counts that are not multiples of the 4x4 tile
        let inp = 3 * GROUP;
        for kernel in [Int8Kernel::Bf16] {
            for (out, tl) in [(37usize, 8usize), (38, 9), (39, 16), (5, 19), (64, 33), (3, 12)] {
                let (q, s, xs) = rounding_case(out, inp, tl);
                let mut got = vec![0f32; tl * out];
                gemm_i8_group128_with(kernel, &q, &s, out, inp, &xs, &mut got);
                for (t, (x, row)) in xs.chunks_exact(inp).zip(got.chunks_exact(out)).enumerate() {
                    let mut want = vec![0f32; out];
                    gemv_i8_group128_scalar(&q, &s, out, inp, x, &mut want);
                    let rms = (want.iter().map(|v| v * v).sum::<f32>() / out as f32).sqrt();
                    for r in 0..out {
                        assert!((row[r] - want[r]).abs() < 0.05 * rms, "{kernel:?} out {out} tl {tl} token {t} row {r}: {} vs {}", row[r], want[r]);
                    }
                }
            }
        }
    }

    #[test]
    fn selected_approximate_kernel_is_really_used_from_eight_rows_up() {
        if !std::arch::is_x86_feature_detected!("avx512bf16") {
            return;
        }
        let (out, inp) = (37usize, 3 * GROUP);
        for tl in [4usize, 8, 20] {
            let (q, s, xs) = rounding_case(out, inp, tl);
            let run = |kernel| {
                let mut y = vec![0f32; tl * out];
                gemm_i8_group128_with(kernel, &q, &s, out, inp, &xs, &mut y);
                y
            };
            let f32_out = run(Int8Kernel::F32);
            // below eight rows every kernel selection runs the exact f32 path
            assert_eq!(run(Int8Kernel::Bf16) != f32_out, tl >= 8, "tl {tl}");
        }
    }

    #[test]
    fn kernel_selection_defaults_to_f32_and_rejects_unknown_names() {
        assert_eq!(Int8Kernel::parse(None), Some(Int8Kernel::F32));
        assert_eq!(Int8Kernel::parse(Some("f32")), Some(Int8Kernel::F32));
        assert_eq!(Int8Kernel::parse(Some("bf16")), Some(Int8Kernel::Bf16));
        assert_eq!(Int8Kernel::parse(Some("vnni")), None);
        assert_eq!(Int8Kernel::parse(Some("fast")), None);
    }

    #[test]
    fn grouped_products_keep_the_bits_of_separate_products() {
        // matrices of very different heights sharing one input, as the projections of a layer do
        let inp = 3 * GROUP;
        let outs = [37usize, 3, 48, 130];
        for tl in [1usize, 2, 5, 8, 9, 19] {
            let (_, _, xs) = rounding_case(1, inp, tl);
            let mats: Vec<(Vec<i8>, Vec<f32>, usize)> = outs
                .iter()
                .enumerate()
                .map(|(i, &out)| {
                    let (mut q, s, _) = rounding_case(out, inp, 1);
                    q.rotate_left(31 * i);
                    (q, s, out)
                })
                .collect();
            let refs: Vec<(&[i8], &[f32], usize)> = mats.iter().map(|(q, s, out)| (q.as_slice(), s.as_slice(), *out)).collect();
            let got = gemm_i8_group128_many(&refs, inp, &xs);
            assert_eq!(got.len(), mats.len());
            for ((q, s, out), y) in mats.iter().zip(&got) {
                let mut want = vec![0f32; tl * out];
                gemm_i8_group128_with(Int8Kernel::F32, q, s, *out, inp, &xs, &mut want);
                assert_eq!(y.len(), want.len());
                assert!(y.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()), "tl {tl} out {out}");
            }
        }
    }

    #[test]
    fn chunked_parallel_read_returns_the_same_bytes() {
        let d = tmp_root("par");
        let path = d.join("blob.bin");
        let data: Vec<u8> = (0..10_007u32).map(|i| (i * 31 % 251) as u8).collect();
        fs::write(&path, &data).unwrap();
        // chunk smaller than the range, range not a multiple of the chunk, non-zero offset
        let got = read_range(&path, 13, 9_000, 1024).unwrap();
        assert_eq!(got, data[13..9_013]);
        assert_eq!(read_range(&path, 0, 5, 1024).unwrap(), data[..5]);
        assert!(read_range(&path, 10_000, 100, 1024).is_err(), "reading past the end must fail");
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn f16_conversion_matches_known_values() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert!((f16_to_f32(0x3555) - 0.333_251_95).abs() < 1e-6);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
    }

    #[test]
    fn loads_tensors_and_dequantizes_group128() {
        let root = tmp_root("load");
        // out=2, in=128 (one group): q = row index + 1 for every column, scale 0.5 / 0.25
        let mut q = Vec::new();
        for r in 0..2i8 {
            for _ in 0..GROUP {
                q.push((r + 1) as u8);
            }
        }
        let s_bytes: Vec<u8> = [0x3800u16, 0x3400u16] // 0.5, 0.25 as f16
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let norm: Vec<u8> = [0x3f80u16, 0x3f80u16]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(); // bf16 1.0 x2
        write_st(
            &root.join("ffn/layer_00.safetensors"),
            &[
                ("m.qweight", "I8", vec![2, GROUP], q),
                ("m.scale", "F16", vec![2, 1], s_bytes),
            ],
        );
        write_st(
            &root.join("backbone/global.safetensors"),
            &[("norm.weight", "BF16", vec![2], norm)],
        );

        let idx = Int8Index::open(&root).unwrap();
        assert_eq!(idx.len(), 3);
        assert_eq!(idx.read_bf16_f32("norm.weight").unwrap(), vec![1.0, 1.0]);
        let (w, out, inp) = idx.dequant_group128("m").unwrap();
        assert_eq!((out, inp), (2, GROUP));
        assert!(w[..GROUP].iter().all(|&x| (x - 0.5).abs() < 1e-6));
        assert!(w[GROUP..].iter().all(|&x| (x - 0.5).abs() < 1e-6));
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn rejects_wrong_dtype_reads() {
        let root = tmp_root("dtype");
        write_st(
            &root.join("backbone/global.safetensors"),
            &[("x", "I8", vec![4], vec![1, 2, 3, 4])],
        );
        let idx = Int8Index::open(&root).unwrap();
        assert!(idx.read_bf16_f32("x").is_err());
        assert_eq!(idx.read_i8("x").unwrap(), vec![1, 2, 3, 4]);
        let _ = fs::remove_dir_all(&root);
    }
}
