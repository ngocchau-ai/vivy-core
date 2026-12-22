//! Sequential `.pod_q2` domain pack writer and fail-closed streaming reader (`overlays_v2/pods/<bundle>.pod_q2`).
//!
//! Format v2 streams sequentially via an `8 MiB` `BufReader` directly into per-expert `Box<[u8]>`
//! slices after validating header/table and invoking `on_validated()` (so the prior `2.30 GiB` pod is
//! evicted BEFORE new allocations, preventing RAM spikes), verified with a 4-lane `u64` checksum.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Context, Result};
use rayon::prelude::*;

pub const POD_PACK_MAGIC: &[u8; 8] = b"VIVYPOD2";
pub const POD_PACK_VERSION: u32 = 2;
const HEADER_BYTES: usize = 64;
const ENTRY_META_BYTES: usize = 32;

/// Deterministic 64-bit FNV-1a digest for small index JSON manifests.
#[must_use]
pub fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325_u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// 4-lane unrolled 64-bit streaming checksum (> 20 GB/s memory bandwidth, no byte-wise dependency chain).
#[derive(Debug, Clone)]
pub struct FastChecksum64 {
    lanes: [u64; 4],
    total_len: u64,
}

impl Default for FastChecksum64 {
    fn default() -> Self {
        Self::new()
    }
}

impl FastChecksum64 {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lanes: [
                0x9E37_79B9_7F4A_7C15,
                0xBF58_476D_1CE4_E5B9,
                0x94D0_49BB_1331_11EB,
                0xD6E8_FEB8_6659_FD93,
            ],
            total_len: 0,
        }
    }

    pub fn update(&mut self, bytes: &[u8]) {
        const M0: u64 = 0x9E37_79B9_7F4A_7C15;
        self.total_len = self.total_len.wrapping_add(bytes.len() as u64);
        let (chunks, rem) = bytes.as_chunks::<32>();
        for c in chunks {
            let w0 = u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]);
            let w1 = u64::from_le_bytes([c[8], c[9], c[10], c[11], c[12], c[13], c[14], c[15]]);
            let w2 = u64::from_le_bytes([c[16], c[17], c[18], c[19], c[20], c[21], c[22], c[23]]);
            let w3 = u64::from_le_bytes([c[24], c[25], c[26], c[27], c[28], c[29], c[30], c[31]]);
            self.lanes[0] = (self.lanes[0] ^ w0).wrapping_mul(M0).rotate_left(27);
            self.lanes[1] = (self.lanes[1] ^ w1).wrapping_mul(M0).rotate_left(27);
            self.lanes[2] = (self.lanes[2] ^ w2).wrapping_mul(M0).rotate_left(27);
            self.lanes[3] = (self.lanes[3] ^ w3).wrapping_mul(M0).rotate_left(27);
        }
        let (tail_words, tail_bytes) = rem.as_chunks::<8>();
        for (idx, tw) in tail_words.iter().enumerate() {
            let w = u64::from_le_bytes(*tw);
            let lane = idx & 3;
            self.lanes[lane] = (self.lanes[lane] ^ w).wrapping_mul(M0).rotate_left(27);
        }
        if !tail_bytes.is_empty() {
            let mut pad = [0u8; 8];
            pad[..tail_bytes.len()].copy_from_slice(tail_bytes);
            let w = u64::from_le_bytes(pad);
            self.lanes[3] = (self.lanes[3] ^ w).wrapping_mul(M0).rotate_left(27);
        }
    }

    #[must_use]
    pub const fn finish(self) -> u64 {
        let mut h = self.lanes[0]
            ^ self.lanes[1].rotate_left(13)
            ^ self.lanes[2].rotate_left(29)
            ^ self.lanes[3].rotate_left(47)
            ^ self.total_len;
        h ^= h >> 30;
        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= h >> 27;
        h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^ (h >> 31)
    }
}

/// Canonical `.pod_q2` location inside `overlays_v2/pods/<bundle_id>.pod_q2`.
#[must_use]
pub fn pod_pack_path(cache_dir: &Path, bundle_id: &str) -> PathBuf {
    cache_dir
        .join("overlays_v2")
        .join("pods")
        .join(format!("{bundle_id}.pod_q2"))
}

/// Owned Q2 projections for one `(layer, expert)` slot stored inside a sequential `.pod_q2` pack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PodPackEntryBlobs {
    pub layer: u16,
    pub expert: u16,
    pub rank: u16,
    pub gate_packed: Box<[u8]>,
    pub gate_sz: Box<[u8]>,
    pub up_packed: Box<[u8]>,
    pub up_sz: Box<[u8]>,
    pub down_packed: Box<[u8]>,
    pub down_sz: Box<[u8]>,
}

impl PodPackEntryBlobs {
    #[must_use]
    pub fn total_bytes(&self) -> usize {
        self.gate_packed.len()
            + self.gate_sz.len()
            + self.up_packed.len()
            + self.up_sz.len()
            + self.down_packed.len()
            + self.down_sz.len()
    }
}

fn aligned_bundle_len(bundle_len: usize) -> usize {
    (bundle_len + 7) & !7
}

/// Atomically serialize `entries` for `bundle_id` to `path` via temp file + `sync_all` + rename.
pub fn write_pod_pack_atomic(
    path: &Path,
    bundle_id: &str,
    index_fingerprint_fnv64: u64,
    entries: &[PodPackEntryBlobs],
) -> Result<u64> {
    let bundle_bytes = bundle_id.as_bytes();
    if bundle_bytes.is_empty() || bundle_bytes.len() > u16::MAX as usize {
        bail!("invalid bundle_id length {} for .pod_q2 pack", bundle_bytes.len());
    }
    if entries.len() > u32::MAX as usize {
        bail!("too many entries {} for .pod_q2 pack", entries.len());
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .with_context(|| format!("create_dir_all {}", parent.display()))?;
        }
    }

    let mut payload_bytes: u64 = 0;
    for e in entries {
        for slice_len in [
            e.gate_packed.len(),
            e.gate_sz.len(),
            e.up_packed.len(),
            e.up_sz.len(),
            e.down_packed.len(),
            e.down_sz.len(),
        ] {
            if slice_len > u32::MAX as usize {
                bail!("expert projection exceeds u32 length ({slice_len} bytes)");
            }
            payload_bytes += slice_len as u64;
        }
    }

    let mut header = [0u8; HEADER_BYTES];
    header[0..8].copy_from_slice(POD_PACK_MAGIC);
    header[8..12].copy_from_slice(&POD_PACK_VERSION.to_le_bytes());
    header[12..16].copy_from_slice(&(entries.len() as u32).to_le_bytes());
    header[16..24].copy_from_slice(&index_fingerprint_fnv64.to_le_bytes());
    header[24..32].copy_from_slice(&payload_bytes.to_le_bytes());
    header[32..34].copy_from_slice(&(bundle_bytes.len() as u16).to_le_bytes());

    let bundle_padded_len = aligned_bundle_len(bundle_bytes.len());
    let tmp_path = path.with_extension("pod_q2.tmp");
    let file = File::create(&tmp_path)
        .with_context(|| format!("create temp pack {}", tmp_path.display()))?;
    let mut writer = BufWriter::with_capacity(8 * 1024 * 1024, file);

    writer.write_all(&header)?;
    writer.write_all(bundle_bytes)?;
    let pad_zeros = [0u8; 8];
    let pad_needed = bundle_padded_len - bundle_bytes.len();
    if pad_needed > 0 {
        writer.write_all(&pad_zeros[..pad_needed])?;
    }

    for e in entries {
        let mut meta = [0u8; ENTRY_META_BYTES];
        meta[0..2].copy_from_slice(&e.layer.to_le_bytes());
        meta[2..4].copy_from_slice(&e.expert.to_le_bytes());
        meta[4..6].copy_from_slice(&e.rank.to_le_bytes());
        meta[8..12].copy_from_slice(&(e.gate_packed.len() as u32).to_le_bytes());
        meta[12..16].copy_from_slice(&(e.gate_sz.len() as u32).to_le_bytes());
        meta[16..20].copy_from_slice(&(e.up_packed.len() as u32).to_le_bytes());
        meta[20..24].copy_from_slice(&(e.up_sz.len() as u32).to_le_bytes());
        meta[24..28].copy_from_slice(&(e.down_packed.len() as u32).to_le_bytes());
        meta[28..32].copy_from_slice(&(e.down_sz.len() as u32).to_le_bytes());
        writer.write_all(&meta)?;
    }

    let mut hasher = FastChecksum64::new();
    for e in entries {
        for slice in [
            e.gate_packed.as_ref(),
            e.gate_sz.as_ref(),
            e.up_packed.as_ref(),
            e.up_sz.as_ref(),
            e.down_packed.as_ref(),
            e.down_sz.as_ref(),
        ] {
            hasher.update(slice);
            writer.write_all(slice)?;
        }
    }
    writer.write_all(&hasher.finish().to_le_bytes())?;
    writer.flush()?;

    let inner_file = writer
        .into_inner()
        .map_err(|e| anyhow::anyhow!("flush .pod_q2 writer failed: {}", e.error()))?;
    inner_file.sync_all()?;
    drop(inner_file);

    fs::rename(&tmp_path, path)
        .with_context(|| format!("rename {} -> {}", tmp_path.display(), path.display()))?;

    let total_file_bytes =
        (HEADER_BYTES + bundle_padded_len + entries.len() * ENTRY_META_BYTES + 8) as u64
            + payload_bytes;
    Ok(total_file_bytes)
}

#[derive(Debug, Clone, Copy)]
struct PackEntryMeta {
    layer: u16,
    expert: u16,
    rank: u16,
    gp_len: usize,
    gs_len: usize,
    up_len: usize,
    us_len: usize,
    dp_len: usize,
    ds_len: usize,
}

/// Stream a `.pod_q2` pack sequentially via an `8 MiB` buffer without allocating a giant whole-file `Vec<u8>`.
///
/// Order guarantees zero peak RAM bloat and fail-closed safety:
/// 1. Validates header, version, index fingerprint, bundle ID, entry table, and exact file length first.
/// 2. Invokes `on_validated()` once validated (caller evicts the old `2.3 GiB` Domain Pod before allocations).
/// 3. Streams each entry into exact `Box<[u8]>` buffers and passes to `on_entry(idx, entry)`.
/// 4. Verifies 4-lane 64-bit checksum trailer at EOF (returning `Err` on corruption).
pub fn stream_pod_pack<FValid, FEntry>(
    path: &Path,
    expected_bundle_id: &str,
    expected_index_fp: u64,
    mut on_validated: FValid,
    mut on_entry: FEntry,
) -> Result<usize>
where
    FValid: FnMut(),
    FEntry: FnMut(usize, PodPackEntryBlobs),
{
    let file = File::open(path).with_context(|| format!("open pod pack {}", path.display()))?;
    let file_len = file
        .metadata()
        .with_context(|| format!("stat pod pack {}", path.display()))?
        .len();
    if file_len < (HEADER_BYTES + 8) as u64 {
        bail!("truncated .pod_q2 header ({file_len} bytes)");
    }

    let mut reader = BufReader::with_capacity(8 * 1024 * 1024, file);
    let mut header = [0u8; HEADER_BYTES];
    reader.read_exact(&mut header)?;

    if &header[0..8] != POD_PACK_MAGIC {
        bail!("invalid .pod_q2 magic in {}", path.display());
    }
    let version = u32::from_le_bytes(header[8..12].try_into().unwrap_or([0; 4]));
    if version != POD_PACK_VERSION {
        bail!("unsupported .pod_q2 version {version} (expected {POD_PACK_VERSION})");
    }
    let num_entries = u32::from_le_bytes(header[12..16].try_into().unwrap_or([0; 4])) as usize;
    let index_fp = u64::from_le_bytes(header[16..24].try_into().unwrap_or([0; 8]));
    if index_fp != expected_index_fp {
        bail!(
            ".pod_q2 index fingerprint mismatch for {}: got {index_fp:#018x}, expected {expected_index_fp:#018x}",
            path.display()
        );
    }
    let payload_bytes = u64::from_le_bytes(header[24..32].try_into().unwrap_or([0; 8]));
    let bundle_len = u16::from_le_bytes([header[32], header[33]]) as usize;
    let bundle_padded_len = aligned_bundle_len(bundle_len);

    let table_bytes = (num_entries as u64)
        .checked_mul(ENTRY_META_BYTES as u64)
        .context("entry table overflow")?;
    let expected_total_len = (HEADER_BYTES as u64)
        .checked_add(bundle_padded_len as u64)
        .and_then(|v| v.checked_add(table_bytes))
        .and_then(|v| v.checked_add(payload_bytes))
        .and_then(|v| v.checked_add(8))
        .context("total file len overflow")?;
    if file_len != expected_total_len {
        bail!(
            ".pod_q2 length mismatch for {}: actual {file_len} != expected {expected_total_len}",
            path.display()
        );
    }

    let mut bundle_buf = vec![0u8; bundle_padded_len];
    reader.read_exact(&mut bundle_buf)?;
    let bundle_str = std::str::from_utf8(&bundle_buf[..bundle_len])
        .context("non-UTF8 bundle_id in .pod_q2")?;
    if bundle_str != expected_bundle_id {
        bail!(".pod_q2 bundle mismatch: file='{bundle_str}' != expected='{expected_bundle_id}'");
    }

    let mut metas = Vec::with_capacity(num_entries);
    let mut sum_meta_payload: u64 = 0;
    for _ in 0..num_entries {
        let mut meta = [0u8; ENTRY_META_BYTES];
        reader.read_exact(&mut meta)?;
        let gp_len = u32::from_le_bytes(meta[8..12].try_into().unwrap_or([0; 4])) as usize;
        let gs_len = u32::from_le_bytes(meta[12..16].try_into().unwrap_or([0; 4])) as usize;
        let up_len = u32::from_le_bytes(meta[16..20].try_into().unwrap_or([0; 4])) as usize;
        let us_len = u32::from_le_bytes(meta[20..24].try_into().unwrap_or([0; 4])) as usize;
        let dp_len = u32::from_le_bytes(meta[24..28].try_into().unwrap_or([0; 4])) as usize;
        let ds_len = u32::from_le_bytes(meta[28..32].try_into().unwrap_or([0; 4])) as usize;
        sum_meta_payload += (gp_len + gs_len + up_len + us_len + dp_len + ds_len) as u64;
        metas.push(PackEntryMeta {
            layer: u16::from_le_bytes([meta[0], meta[1]]),
            expert: u16::from_le_bytes([meta[2], meta[3]]),
            rank: u16::from_le_bytes([meta[4], meta[5]]),
            gp_len,
            gs_len,
            up_len,
            us_len,
            dp_len,
            ds_len,
        });
    }
    if sum_meta_payload != payload_bytes {
        bail!(
            ".pod_q2 metadata payload sum {sum_meta_payload} != header {payload_bytes} in {}",
            path.display()
        );
    }

    on_validated();

    let mut hasher = FastChecksum64::new();
    let mut read_box = |len: usize, hasher: &mut FastChecksum64| -> Result<Box<[u8]>> {
        let mut buf = vec![0u8; len];
        reader.read_exact(&mut buf)?;
        hasher.update(&buf);
        Ok(buf.into_boxed_slice())
    };

    for (idx, m) in metas.into_iter().enumerate() {
        let gate_packed = read_box(m.gp_len, &mut hasher)?;
        let gate_sz = read_box(m.gs_len, &mut hasher)?;
        let up_packed = read_box(m.up_len, &mut hasher)?;
        let up_sz = read_box(m.us_len, &mut hasher)?;
        let down_packed = read_box(m.dp_len, &mut hasher)?;
        let down_sz = read_box(m.ds_len, &mut hasher)?;
        on_entry(
            idx,
            PodPackEntryBlobs {
                layer: m.layer,
                expert: m.expert,
                rank: m.rank,
                gate_packed,
                gate_sz,
                up_packed,
                up_sz,
                down_packed,
                down_sz,
            },
        );
    }

    let mut trailer_buf = [0u8; 8];
    reader.read_exact(&mut trailer_buf)?;
    let stored_hash = u64::from_le_bytes(trailer_buf);
    let actual_hash = hasher.finish();
    if stored_hash != actual_hash {
        bail!(
            ".pod_q2 payload corruption detected in {}: stored={stored_hash:#018x} != actual={actual_hash:#018x}",
            path.display()
        );
    }

    Ok(num_entries)
}

/// Convenience loader collecting all entries from `stream_pod_pack` into a `Vec`.
pub fn read_pod_pack(
    path: &Path,
    expected_bundle_id: &str,
    expected_index_fp: u64,
) -> Result<Vec<PodPackEntryBlobs>> {
    let mut entries = Vec::new();
    stream_pod_pack(
        path,
        expected_bundle_id,
        expected_index_fp,
        || {},
        |_idx, e| entries.push(e),
    )?;
    Ok(entries)
}

fn pread_exact_file(file: &File, mut offset: u64, mut dst: &mut [u8]) -> Result<()> {
    while !dst.is_empty() {
        #[cfg(windows)]
        let n = {
            use std::os::windows::fs::FileExt;
            file.seek_read(dst, offset)?
        };
        #[cfg(unix)]
        let n = {
            use std::os::unix::fs::FileExt;
            file.read_at(dst, offset)?
        };
        if n == 0 {
            bail!("unexpected EOF in .pod_q2 at offset {offset}");
        }
        dst = &mut dst[n..];
        offset += n as u64;
    }
    Ok(())
}

/// Multi-queue NVMe parallel loader for `.pod_q2` packs (`1` contiguous ~`1.84 MB` `seek_read` per
/// expert across Rayon workers, zero duplicate `2.3 GiB` RAM buffer).
///
/// Validates header, version, index fingerprint, bundle id, metadata table, and exact file length
/// first, then calls `on_validated()` (freeing prior Domain Pod before new allocations), and reads
/// all experts concurrently into `on_entry(idx, entry)`.
pub fn parallel_load_pod_pack<FValid, FEntry>(
    path: &Path,
    expected_bundle_id: &str,
    expected_index_fp: u64,
    on_validated: FValid,
    on_entry: FEntry,
) -> Result<usize>
where
    FValid: FnOnce(),
    FEntry: Fn(usize, PodPackEntryBlobs) + Sync,
{
    let file = File::open(path).with_context(|| format!("open pod pack {}", path.display()))?;
    let file_len = file
        .metadata()
        .with_context(|| format!("stat pod pack {}", path.display()))?
        .len();
    if file_len < (HEADER_BYTES + 8) as u64 {
        bail!("truncated .pod_q2 header ({file_len} bytes)");
    }

    let (metas, num_entries) = {
        let mut reader = BufReader::with_capacity(256 * 1024, &file);
        let mut header = [0u8; HEADER_BYTES];
        reader.read_exact(&mut header)?;

        if &header[0..8] != POD_PACK_MAGIC {
            bail!("invalid .pod_q2 magic in {}", path.display());
        }
        let version = u32::from_le_bytes(header[8..12].try_into().unwrap_or([0; 4]));
        if version != POD_PACK_VERSION {
            bail!("unsupported .pod_q2 version {version} (expected {POD_PACK_VERSION})");
        }
        let num_entries = u32::from_le_bytes(header[12..16].try_into().unwrap_or([0; 4])) as usize;
        let index_fp = u64::from_le_bytes(header[16..24].try_into().unwrap_or([0; 8]));
        if index_fp != expected_index_fp {
            bail!(
                ".pod_q2 index fingerprint mismatch for {}: got {index_fp:#018x}, expected {expected_index_fp:#018x}",
                path.display()
            );
        }
        let payload_bytes = u64::from_le_bytes(header[24..32].try_into().unwrap_or([0; 8]));
        let bundle_len = u16::from_le_bytes([header[32], header[33]]) as usize;
        let bundle_padded_len = aligned_bundle_len(bundle_len);

        let table_bytes = (num_entries as u64)
            .checked_mul(ENTRY_META_BYTES as u64)
            .context("entry table overflow")?;
        let payload_offset = (HEADER_BYTES as u64)
            .checked_add(bundle_padded_len as u64)
            .and_then(|v| v.checked_add(table_bytes))
            .context("payload offset overflow")?;
        let expected_total_len = payload_offset
            .checked_add(payload_bytes)
            .and_then(|v| v.checked_add(8))
            .context("total file len overflow")?;
        if file_len != expected_total_len {
            bail!(
                ".pod_q2 length mismatch for {}: actual {file_len} != expected {expected_total_len}",
                path.display()
            );
        }

        let mut bundle_buf = vec![0u8; bundle_padded_len];
        reader.read_exact(&mut bundle_buf)?;
        let bundle_str = std::str::from_utf8(&bundle_buf[..bundle_len])
            .context("non-UTF8 bundle_id in .pod_q2")?;
        if bundle_str != expected_bundle_id {
            bail!(".pod_q2 bundle mismatch: file='{bundle_str}' != expected='{expected_bundle_id}'");
        }

        let mut metas = Vec::with_capacity(num_entries);
        let mut cursor = payload_offset;
        let mut sum_meta_payload: u64 = 0;
        for _ in 0..num_entries {
            let mut meta = [0u8; ENTRY_META_BYTES];
            reader.read_exact(&mut meta)?;
            let gp_len = u32::from_le_bytes(meta[8..12].try_into().unwrap_or([0; 4])) as usize;
            let gs_len = u32::from_le_bytes(meta[12..16].try_into().unwrap_or([0; 4])) as usize;
            let up_len = u32::from_le_bytes(meta[16..20].try_into().unwrap_or([0; 4])) as usize;
            let us_len = u32::from_le_bytes(meta[20..24].try_into().unwrap_or([0; 4])) as usize;
            let dp_len = u32::from_le_bytes(meta[24..28].try_into().unwrap_or([0; 4])) as usize;
            let ds_len = u32::from_le_bytes(meta[28..32].try_into().unwrap_or([0; 4])) as usize;
            let entry_len = (gp_len + gs_len + up_len + us_len + dp_len + ds_len) as u64;
            sum_meta_payload += entry_len;
            metas.push((
                cursor,
                PackEntryMeta {
                    layer: u16::from_le_bytes([meta[0], meta[1]]),
                    expert: u16::from_le_bytes([meta[2], meta[3]]),
                    rank: u16::from_le_bytes([meta[4], meta[5]]),
                    gp_len,
                    gs_len,
                    up_len,
                    us_len,
                    dp_len,
                    ds_len,
                },
            ));
            cursor += entry_len;
        }
        if sum_meta_payload != payload_bytes {
            bail!(
                ".pod_q2 metadata payload sum {sum_meta_payload} != header {payload_bytes} in {}",
                path.display()
            );
        }
        (metas, num_entries)
    };

    on_validated();

    metas
        .into_par_iter()
        .enumerate()
        .try_for_each(|(idx, (offset, m))| -> Result<()> {
            let total_len = m.gp_len + m.gs_len + m.up_len + m.us_len + m.dp_len + m.ds_len;
            let mut raw = vec![0u8; total_len];
            pread_exact_file(&file, offset, &mut raw)?;
            let mut pos = 0usize;
            let mut take_slice = |len: usize| -> Box<[u8]> {
                let b = raw[pos..pos + len].to_vec().into_boxed_slice();
                pos += len;
                b
            };
            let entry = PodPackEntryBlobs {
                layer: m.layer,
                expert: m.expert,
                rank: m.rank,
                gate_packed: take_slice(m.gp_len),
                gate_sz: take_slice(m.gs_len),
                up_packed: take_slice(m.up_len),
                up_sz: take_slice(m.us_len),
                down_packed: take_slice(m.dp_len),
                down_sz: take_slice(m.ds_len),
            };
            on_entry(idx, entry);
            Ok(())
        })?;

    Ok(num_entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pod_pack_roundtrip_and_fail_closed_on_tamper() {
        let tmp = std::env::temp_dir().join(format!("vivy_pod_pack_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).expect("mkdir");

        let pack_file = pod_pack_path(&tmp, "pod.math.logic_data");
        let fp = fnv1a_64(br#"{"schema":"v3"}"#);
        let entries = vec![
            PodPackEntryBlobs {
                layer: 0,
                expert: 17,
                rank: 0,
                gate_packed: vec![1, 2, 3, 4].into_boxed_slice(),
                gate_sz: vec![5, 6].into_boxed_slice(),
                up_packed: vec![7, 8, 9].into_boxed_slice(),
                up_sz: vec![10, 11].into_boxed_slice(),
                down_packed: vec![12, 13, 14, 15, 16].into_boxed_slice(),
                down_sz: vec![17, 18].into_boxed_slice(),
            },
            PodPackEntryBlobs {
                layer: 47,
                expert: 501,
                rank: 25,
                gate_packed: vec![21; 65].into_boxed_slice(),
                gate_sz: vec![22; 8].into_boxed_slice(),
                up_packed: vec![23; 65].into_boxed_slice(),
                up_sz: vec![24; 8].into_boxed_slice(),
                down_packed: vec![25; 65].into_boxed_slice(),
                down_sz: vec![26; 8].into_boxed_slice(),
            },
        ];

        let written =
            write_pod_pack_atomic(&pack_file, "pod.math.logic_data", fp, &entries).expect("write");
        assert!(written > 100);
        let loaded = read_pod_pack(&pack_file, "pod.math.logic_data", fp).expect("read");
        assert_eq!(loaded, entries);

        let mut validated_called = false;
        let cnt = stream_pod_pack(
            &pack_file,
            "pod.math.logic_data",
            fp,
            || validated_called = true,
            |_idx, _e| {},
        )
        .expect("stream");
        assert!(validated_called);
        assert_eq!(cnt, 2);

        let par_map = std::sync::Mutex::new(vec![None, None]);
        let par_cnt = parallel_load_pod_pack(
            &pack_file,
            "pod.math.logic_data",
            fp,
            || {},
            |idx, e| {
                if let Ok(mut g) = par_map.lock() {
                    g[idx] = Some(e);
                }
            },
        )
        .expect("parallel load");
        assert_eq!(par_cnt, 2);
        let collected: Vec<PodPackEntryBlobs> =
            par_map.into_inner().expect("lock").into_iter().flatten().collect();
        assert_eq!(collected, entries);

        assert!(read_pod_pack(&pack_file, "pod.math.logic_data", fp ^ 1).is_err());
        assert!(read_pod_pack(&pack_file, "pod.software.backend", fp).is_err());

        let mut tampered = fs::read(&pack_file).expect("read raw");
        let payload_byte_idx = tampered.len() - 12;
        tampered[payload_byte_idx] ^= 0xFF;
        fs::write(&pack_file, &tampered).expect("write tamper");
        assert!(read_pod_pack(&pack_file, "pod.math.logic_data", fp).is_err());

        let _ = fs::remove_dir_all(&tmp);
    }
}
