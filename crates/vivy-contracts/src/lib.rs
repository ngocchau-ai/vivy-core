//! Canonical value models and JSON byte-form for Vivy.v6.
//!
//! This crate is **the parity seam**. Nothing else defines the five
//! canonical contracts (`EvidencePacket`, `ThoughtState`, `PopulationSnapshot`,
//! `AssimilationPlan`, `CompiledCouplingTensor`) or their byte form.
//!
//! Golden parity with Vivy.v5 is asserted on **bytes**, never on floats:
//! see [`canon_f64`] for the named rounding trap.

pub mod assimilation_plan;
pub mod coupling;
pub mod evidence_packet;
pub mod population_snapshot;
pub mod thought_state;

use std::fmt;

/// Magic header identifying a valid `#[repr(C, align(64))]` internal Tri-Core latent packet (`"VIVYLTP1"`).
pub const LATENT_TASK_PACKET_MAGIC: u64 = 0x5649_5659_4C54_5031;
pub const LATENT_HIDDEN_DIM_2560: usize = 2560;
/// Magic header identifying a valid `#[repr(C, align(64))]` 64-byte `ToolSignalPacket` (`"VIVYSIG1"`).
pub const TOOL_SIGNAL_PACKET_MAGIC: u64 = 0x5649_5659_5349_4731;

/// Action opcodes emitted by `@SIG` / `NPS Core` `Action-Pointer` routing.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToolOpCode {
    Noop = 0,
    Done = 1,
    OpenSlot = 2,
    FindKeyword = 3,
    FlagFinding = 4,
    ExecHostTool = 5,
    WriteFile = 6,
    ShellExec = 7,
}

impl ToolOpCode {
    #[must_use]
    pub const fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Noop),
            1 => Some(Self::Done),
            2 => Some(Self::OpenSlot),
            3 => Some(Self::FindKeyword),
            4 => Some(Self::FlagFinding),
            5 => Some(Self::ExecHostTool),
            6 => Some(Self::WriteFile),
            7 => Some(Self::ShellExec),
            _ => None,
        }
    }

    #[must_use]
    pub const fn is_privileged_op(self) -> bool {
        matches!(self, Self::ExecHostTool | Self::WriteFile | Self::ShellExec)
    }

    #[must_use]
    pub const fn is_read_only_audit_op(self) -> bool {
        matches!(
            self,
            Self::Done | Self::OpenSlot | Self::FindKeyword | Self::FlagFinding
        )
    }
}

/// Fixed 64-byte `#[repr(C, align(64))]` machine signal packet for Zero-JSON tool routing (`"VIVYSIG1"`).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ToolSignalPacket {
    pub magic: u64,
    pub seq_id: u64,
    pub op_code: u8,
    pub severity: u8,
    pub authority_class: u8,
    pub firewall_verdict: u8,
    pub slot_id: u16,
    pub tool_id: u16,
    pub line_start: u32,
    pub line_end: u32,
    pub arg_hash_fnv64: u64,
    pub arg_inline: [u8; 24],
}

const _: () = assert!(std::mem::align_of::<ToolSignalPacket>() == 64);
const _: () = assert!(std::mem::size_of::<ToolSignalPacket>() == 64);

impl Default for ToolSignalPacket {
    fn default() -> Self {
        Self {
            magic: TOOL_SIGNAL_PACKET_MAGIC,
            seq_id: 0,
            op_code: ToolOpCode::Noop as u8,
            severity: 0xFF,
            authority_class: 0,
            firewall_verdict: 0,
            slot_id: 0,
            tool_id: 0,
            line_start: 0,
            line_end: 0,
            arg_hash_fnv64: 0,
            arg_inline: [0; 24],
        }
    }
}

impl ToolSignalPacket {
    #[must_use]
    pub fn fnv1a_64(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325_u64;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
        h
    }

    pub fn set_arg_inline(&mut self, text: &str) {
        self.arg_hash_fnv64 = Self::fnv1a_64(text.as_bytes());
        self.arg_inline = [0; 24];
        let mut end = text.len().min(24);
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        self.arg_inline[..end].copy_from_slice(&text.as_bytes()[..end]);
    }

    #[must_use]
    pub fn arg_inline_str(&self) -> &str {
        let end = self.arg_inline.iter().position(|&b| b == 0).unwrap_or(24);
        std::str::from_utf8(&self.arg_inline[..end]).unwrap_or("")
    }

    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..8].copy_from_slice(&self.magic.to_le_bytes());
        b[8..16].copy_from_slice(&self.seq_id.to_le_bytes());
        b[16] = self.op_code;
        b[17] = self.severity;
        b[18] = self.authority_class;
        b[19] = self.firewall_verdict;
        b[20..22].copy_from_slice(&self.slot_id.to_le_bytes());
        b[22..24].copy_from_slice(&self.tool_id.to_le_bytes());
        b[24..28].copy_from_slice(&self.line_start.to_le_bytes());
        b[28..32].copy_from_slice(&self.line_end.to_le_bytes());
        b[32..40].copy_from_slice(&self.arg_hash_fnv64.to_le_bytes());
        b[40..64].copy_from_slice(&self.arg_inline);
        b
    }

    #[must_use]
    pub fn from_le_bytes(b: [u8; 64]) -> Self {
        let mut arg_inline = [0u8; 24];
        arg_inline.copy_from_slice(&b[40..64]);
        Self {
            magic: u64::from_le_bytes(b[0..8].try_into().unwrap_or([0; 8])),
            seq_id: u64::from_le_bytes(b[8..16].try_into().unwrap_or([0; 8])),
            op_code: b[16],
            severity: b[17],
            authority_class: b[18],
            firewall_verdict: b[19],
            slot_id: u16::from_le_bytes([b[20], b[21]]),
            tool_id: u16::from_le_bytes([b[22], b[23]]),
            line_start: u32::from_le_bytes([b[24], b[25], b[26], b[27]]),
            line_end: u32::from_le_bytes([b[28], b[29], b[30], b[31]]),
            arg_hash_fnv64: u64::from_le_bytes(b[32..40].try_into().unwrap_or([0; 8])),
            arg_inline,
        }
    }

    pub fn validate_fail_closed(&self) -> Result<(), ValidationError> {
        if self.magic != TOOL_SIGNAL_PACKET_MAGIC {
            return Err(ValidationError::new(
                "magic",
                "bad_magic",
                "invalid ToolSignalPacket magic header",
            ));
        }
        if ToolOpCode::from_u8(self.op_code).is_none() {
            return Err(ValidationError::new(
                "op_code",
                "invalid_opcode",
                "unknown ToolOpCode in ToolSignalPacket",
            ));
        }
        if self.authority_class > 2 {
            return Err(ValidationError::new(
                "authority_class",
                "out_of_range",
                "invalid authority_class in ToolSignalPacket",
            ));
        }
        if self.firewall_verdict > 1 {
            return Err(ValidationError::new(
                "firewall_verdict",
                "out_of_range",
                "invalid firewall_verdict in ToolSignalPacket",
            ));
        }
        Ok(())
    }
}

/// Zero-JSON binary machine bus packet passed between `Vivy Core`, `Qwen Core`, and `NPS Core`
/// in pure latent space (`0` internal `lm_head` text conversions).
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct LatentTaskPacket {
    pub magic: u64,
    pub seq_id: u64,
    pub source_core: u8,
    pub target_core: u8,
    pub authority_class: u8,
    pub flags: u8,
    pub active_pod_mask: u32,
    pub nps_confidence: f32,
    pub drift_score: f32,
    pub mhc_stream_alphas: [f32; 4],
    pub _reserved: [u8; 16],
    pub hidden_2560: [f32; LATENT_HIDDEN_DIM_2560],
}

const _: () = assert!(std::mem::align_of::<LatentTaskPacket>() == 64);
const _: () = assert!(std::mem::size_of::<LatentTaskPacket>() == 10304);

impl Default for LatentTaskPacket {
    fn default() -> Self {
        Self {
            magic: LATENT_TASK_PACKET_MAGIC,
            seq_id: 0,
            source_core: 0,
            target_core: 1,
            authority_class: 1,
            flags: 0,
            active_pod_mask: 0,
            nps_confidence: 1.0,
            drift_score: 0.0,
            mhc_stream_alphas: [0.0; 4],
            _reserved: [0; 16],
            hidden_2560: [0.0; LATENT_HIDDEN_DIM_2560],
        }
    }
}

impl LatentTaskPacket {
    #[must_use]
    pub fn from_hidden_slice(seq_id: u64, source_core: u8, target_core: u8, h: &[f32]) -> Option<Self> {
        if h.len() != LATENT_HIDDEN_DIM_2560 || !h.iter().all(|v| v.is_finite()) {
            return None;
        }
        let mut pkt = Self {
            seq_id,
            source_core,
            target_core,
            ..Self::default()
        };
        pkt.hidden_2560.copy_from_slice(h);
        Some(pkt)
    }

    /// Fail-closed validation of header magic and finiteness of all scalar/latent lanes.
    pub fn validate_fail_closed(&self) -> Result<(), ValidationError> {
        if self.magic != LATENT_TASK_PACKET_MAGIC {
            return Err(ValidationError::new(
                "magic",
                "bad_magic",
                "invalid LatentTaskPacket magic header",
            ));
        }
        if !self.nps_confidence.is_finite()
            || !self.drift_score.is_finite()
            || !self.mhc_stream_alphas.iter().all(|a| a.is_finite())
        {
            return Err(ValidationError::new(
                "scalars",
                "non_finite",
                "non-finite control scalar in LatentTaskPacket",
            ));
        }
        if !self.hidden_2560.iter().all(|v| v.is_finite()) {
            return Err(ValidationError::new(
                "hidden_2560",
                "non_finite",
                "non-finite hidden state in LatentTaskPacket",
            ));
        }
        Ok(())
    }
}

/// Structured validation error, mirroring Python's `ValidationError(path=...)`.
///
/// Parity requires the error carry a `path` string, not just a message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidationError {
    pub path: String,
    pub code: String,
    pub message: String,
}

impl ValidationError {
    pub fn new(path: impl Into<String>, code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            path: path.into(),
            code: code.into(),
            message: message.into(),
        }
    }
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} [{}] {}", self.path, self.code, self.message)
    }
}

impl std::error::Error for ValidationError {}

/// Result alias for contract validation.
pub type ContractResult<T> = Result<T, ValidationError>;

/// Correctly round an `f64` to 6 decimal places, ties to even.
///
/// **Named parity trap.** This must match Python's builtin `round(x, 6)`, which
/// rounds the *exact binary value* of `x` with ties-to-even. Two common wrong
/// implementations and why they fail:
///
/// 1. `format!("{:.6}", x)` in Rust is round-half-away-from-zero, and it
///    rounds the decimal *shortest repr*, not the exact binary value.
/// 2. `(x * 1e6).round() / 1e6` double-rounds through an inexact scaling, so it
///    disagrees at near-ties.
///
/// Ground truth from CPython 3.11 (this is the oracle; see the tests):
/// `round(1.0000005, 6) == 1.000001`, `round(1.0000015, 6) == 1.000001`,
/// `round(0.0078125, 6) == 0.007812` (exact tie, half-even keeps the even
/// neighbour).
///
/// The result is the `f64` nearest to the correctly-rounded decimal, which is
/// what Python returns. It is **not** a string: Python's `json.dumps` then
/// serialises that float with its shortest round-trip repr (`2.5`, not
/// `"2.500000"`). Matching that byte form is the job of [`to_canonical_json`]
/// plus a T2 parity check against golden bytes — not this function.
pub fn round_half_even_6dp(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let (negative, mant, exp) = decompose(x);
    // x = ± mant * 2^exp, with mant < 2^53 and exp in [-1074, 971].
    //
    // x * 10^6 = ± mant * 2^exp * 2^6 * 5^6 = ± (mant * 5^6) * 2^(exp + 6)
    //          = ± num * 2^(exp + 6)
    // with num = mant * 15625 < 2^67.
    //
    // Let shift = -(exp + 6). When shift > 0, x*10^6 = ± num / 2^shift and we
    // round that quotient to an integer, ties to even. When shift <= 0 the
    // product is already an exact integer.
    const FIVE_POW_6: u64 = 15_625;
    let num: u128 = (mant as u128) * (FIVE_POW_6 as u128);

    let scaled_int: u128 = if exp + 6 >= 0 {
        // When exp >= -6, x = ± mant * 2^exp is already an exact integer
        // multiple of 2^-6 = 0.015625 (at most 6 decimal places in base 10),
        // so round(x, 6) == x identically. Returning x directly avoids u128
        // left-shift truncation and f64 double-rounding on large magnitudes.
        return x;
    } else {
        let shift = (-(exp + 6)) as u32;
        if shift >= 128 {
            // |x| * 10^6 < 2^67 / 2^128 < 1, and the remainder is strictly
            // below half, so this rounds to zero.
            0
        } else {
            let q = num >> shift;
            let r = num & ((1u128 << shift) - 1);
            let half = 1u128 << (shift - 1);
            let mut rounded = q;
            if r > half || (r == half && (q % 2) == 1) {
                rounded += 1;
            }
            rounded
        }
    };

    let magnitude = if scaled_int < (1u128 << 53) {
        // Both scaled_int and 1_000_000.0 are exact f64 values; IEEE-754
        // division performs a single round-half-to-even.
        (scaled_int as f64) / 1_000_000.0
    } else {
        // Avoid double-rounding when scaled_int exceeds 53 bits of precision.
        format!("{scaled_int}e-6").parse::<f64>().unwrap_or(x.abs())
    };
    if negative {
        -magnitude
    } else {
        magnitude
    }
}

/// Correctly round an `f64` to 4 decimal places, ties to even (matching
/// Python's builtin `round(x, 4)`).
pub fn round_half_even_4dp(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let (negative, mant, exp) = decompose(x);
    const FIVE_POW_4: u64 = 625;
    let num: u128 = (mant as u128) * (FIVE_POW_4 as u128);

    let scaled_int: u128 = if exp + 4 >= 0 {
        return x;
    } else {
        let shift = (-(exp + 4)) as u32;
        if shift >= 128 {
            0
        } else {
            let q = num >> shift;
            let r = num & ((1u128 << shift) - 1);
            let half = 1u128 << (shift - 1);
            let mut rounded = q;
            if r > half || (r == half && (q % 2) == 1) {
                rounded += 1;
            }
            rounded
        }
    };

    let magnitude = if scaled_int < (1u128 << 53) {
        (scaled_int as f64) / 10_000.0
    } else {
        format!("{scaled_int}e-4").parse::<f64>().unwrap_or(x.abs())
    };
    if negative {
        -magnitude
    } else {
        magnitude
    }
}

/// Split an `f64` into sign, 53-bit significand and binary exponent such that
/// `x = ± mant * 2^exp`.
fn decompose(x: f64) -> (bool, u64, i32) {
    let bits = x.to_bits();
    let negative = (bits >> 63) != 0;
    let biased_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    if biased_exp == 0 {
        // Subnormal (or zero): value = frac * 2^-1074.
        (negative, frac, -1074)
    } else {
        // Normal: value = (2^52 + frac) * 2^(biased_exp - 1023 - 52)
        (negative, (1u64 << 52) | frac, biased_exp - 1023 - 52)
    }
}

/// Canonical JSON byte form of a float, matching Python's `json.dumps`.
///
/// Python encodes a float with its shortest round-trip repr (`repr(x)`).
/// `serde_json` (via `zmij`) also emits a shortest round-trip form, with two
/// formatting differences vs CPython:
/// 1. `zmij` uses fixed-point for decimal exponents `-5..=15` (`0.00001`),
///    whereas CPython switches to scientific notation below `1e-4` (`1e-05`).
/// 2. `zmij` writes `4e-6` / `1e20`, whereas CPython writes `4e-06` / `1e+20`.
pub fn canon_f64_json(x: f64) -> String {
    if !x.is_finite() {
        return "null".to_string();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.to_string();
    }
    let raw = serde_json::Value::from(x).to_string();
    normalise_exponent(&raw)
}

/// Normalise a serde_json float string to Python's `repr()` exponent style.
fn normalise_exponent(s: &str) -> String {
    // Handle decimal exponent -5 where zmij emits `(-)0.0000<d><rest>`
    // while Python emits `(-)<d>[.<rest>]e-05`.
    let (sign_prefix, unsigned) = if let Some(rest) = s.strip_prefix('-') {
        ("-", rest)
    } else {
        ("", s)
    };
    if let Some(after_zeros) = unsigned.strip_prefix("0.0000") {
        if let Some(first_ch) = after_zeros.chars().next() {
            if first_ch.is_ascii_digit() && first_ch != '0' {
                let tail = &after_zeros[first_ch.len_utf8()..];
                if tail.is_empty() {
                    return format!("{sign_prefix}{first_ch}e-05");
                } else {
                    return format!("{sign_prefix}{first_ch}.{tail}e-05");
                }
            }
        }
    }

    if let Some(pos) = s.find('e') {
        let (mantissa, exp_part) = s.split_at(pos);
        let exp_str = &exp_part[1..]; // skip 'e'
        let (sign, digits) = if let Some(stripped) = exp_str.strip_prefix('-') {
            ("-", stripped)
        } else if let Some(stripped) = exp_str.strip_prefix('+') {
            ("+", stripped)
        } else {
            ("+", exp_str)
        };
        let padded = if digits.len() < 2 {
            format!("0{digits}")
        } else {
            digits.to_string()
        };
        format!("{mantissa}e{sign}{padded}")
    } else {
        s.to_string()
    }
}

/// Serialise a `serde_json::Value` to Vivy's canonical byte form.
///
/// Matches Python: `json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))`.
/// Floats use Python's `repr()` style via [`canon_f64_json`].
pub fn to_canonical_json(value: &serde_json::Value) -> String {
    let mut out = String::new();
    write_canonical(value, &mut out);
    out
}

/// Recursive canonical JSON writer with Python-compatible float formatting.
fn write_canonical(value: &serde_json::Value, out: &mut String) {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => {
            if n.is_f64() {
                if let Some(f) = n.as_f64() {
                    out.push_str(&canon_f64_json(f));
                    return;
                }
            }
            out.push_str(&n.to_string());
        }
        serde_json::Value::String(s) => {
            if let Ok(escaped) = serde_json::to_string(s) {
                out.push_str(&escaped);
            }
        }
        serde_json::Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_canonical(item, out);
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            out.push('{');
            // serde_json::Map (without preserve_order) is a BTreeMap and already
            // iterates in sorted key order, but we sort references defensively
            // without cloning Values.
            let mut entries: Vec<(&String, &serde_json::Value)> = map.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            for (i, (k, v)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                if let Ok(escaped_k) = serde_json::to_string(k) {
                    out.push_str(&escaped_k);
                }
                out.push(':');
                write_canonical(v, out);
            }
            out.push('}');
        }
    }
}

/// Validate an ISO-8601 / RFC3339 timestamp with explicit timezone (`Z` or `±HH:MM`),
/// matching Vivy.v5 `_ISO_Z_RE` + `datetime.fromisoformat`.
pub fn check_iso8601_tz(s: &str, field: &str) -> Result<(), ValidationError> {
    if s.trim().is_empty() {
        return Err(ValidationError::new(field, "empty", "must be non-empty"));
    }
    let bytes = s.as_bytes();
    // Minimum length: "YYYY-MM-DDTHH:MM:SSZ" = 20 chars
    if bytes.len() < 20 {
        return Err(ValidationError::new(
            field,
            "format",
            "must be ISO-8601 timestamp with timezone",
        ));
    }
    if bytes[4] != b'-' || bytes[7] != b'-' || bytes[10] != b'T' || bytes[13] != b':' || bytes[16] != b':' {
        return Err(ValidationError::new(
            field,
            "format",
            "must be ISO-8601 timestamp with timezone",
        ));
    }
    let parse_u32 = |slice: &[u8]| -> Option<u32> {
        if slice.is_empty() || !slice.iter().all(|b| b.is_ascii_digit()) {
            return None;
        }
        std::str::from_utf8(slice).ok()?.parse::<u32>().ok()
    };
    let year = parse_u32(&bytes[0..4]).ok_or_else(|| {
        ValidationError::new(field, "format", "invalid year in timestamp")
    })?;
    let month = parse_u32(&bytes[5..7]).ok_or_else(|| {
        ValidationError::new(field, "format", "invalid month in timestamp")
    })?;
    let day = parse_u32(&bytes[8..10]).ok_or_else(|| {
        ValidationError::new(field, "format", "invalid day in timestamp")
    })?;
    let hour = parse_u32(&bytes[11..13]).ok_or_else(|| {
        ValidationError::new(field, "format", "invalid hour in timestamp")
    })?;
    let minute = parse_u32(&bytes[14..16]).ok_or_else(|| {
        ValidationError::new(field, "format", "invalid minute in timestamp")
    })?;
    let second = parse_u32(&bytes[17..19]).ok_or_else(|| {
        ValidationError::new(field, "format", "invalid second in timestamp")
    })?;

    if year == 0 || !(1..=12).contains(&month) {
        return Err(ValidationError::new(field, "format", "month out of range"));
    }
    let is_leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => if is_leap { 29 } else { 28 },
        _ => unreachable!(),
    };
    if day < 1 || day > max_day || hour > 23 || minute > 59 || second > 59 {
        return Err(ValidationError::new(
            field,
            "format",
            "calendar date or time out of range",
        ));
    }

    let mut idx = 19;
    if idx < bytes.len() && bytes[idx] == b'.' {
        idx += 1;
        let frac_start = idx;
        while idx < bytes.len() && bytes[idx].is_ascii_digit() {
            idx += 1;
        }
        if idx == frac_start {
            return Err(ValidationError::new(
                field,
                "format",
                "empty fractional seconds in timestamp",
            ));
        }
    }

    let tz = &bytes[idx..];
    if tz == b"Z" {
        return Ok(());
    }
    if tz.len() == 6 && (tz[0] == b'+' || tz[0] == b'-') && tz[3] == b':' {
        if let (Some(tz_h), Some(tz_m)) = (parse_u32(&tz[1..3]), parse_u32(&tz[4..6])) {
            if tz_h <= 23 && tz_m <= 59 {
                return Ok(());
            }
        }
    }
    Err(ValidationError::new(
        field,
        "format",
        "timestamp must end with Z or valid ±HH:MM offset",
    ))
}

/// Pure-Rust FIPS 180-4 SHA-256 hex digest (64 lowercase hex characters).
///
/// Matches Python's `hashlib.sha256(data).hexdigest()` with zero external
/// crate dependencies.
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9).div_ceil(64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in w.iter_mut().take(16).enumerate() {
            let offset = i * 4;
            *word = u32::from_be_bytes([
                chunk[offset],
                chunk[offset + 1],
                chunk[offset + 2],
                chunk[offset + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let mut a = h[0];
        let mut b = h[1];
        let mut c = h[2];
        let mut d = h[3];
        let mut e = h[4];
        let mut f = h[5];
        let mut g = h[6];
        let mut hh = h[7];

        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    format!(
        "{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}{:08x}",
        h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    // Every expected value below is CPython 3.11 output, obtained with:
    //   python -c "print(repr(round(x, 6)))"
    // The Python builtin is the oracle. Do not "fix" these numbers by hand.

    #[test]
    fn round_half_even_matches_python_near_ties() {
        // round(1.0000005, 6) == 1.000001
        assert_eq!(round_half_even_6dp(1.0000005), 1.000001);
        // round(1.0000015, 6) == 1.000001  (NOT 1.000002)
        assert_eq!(round_half_even_6dp(1.0000015), 1.000001);
        // round(1.0000004, 6) == 1.0
        assert_eq!(round_half_even_6dp(1.0000004), 1.0);
        // round(1.2345678, 6) == 1.234568
        assert_eq!(round_half_even_6dp(1.2345678), 1.234568);
        // round(123.456789, 6) == 123.456789
        assert_eq!(round_half_even_6dp(123.456789), 123.456789);
        // round(0.1 + 0.2, 6) == 0.3
        assert_eq!(round_half_even_6dp(0.1 + 0.2), 0.3);
    }

    /// Exact tie at 6 decimals in binary: 1/128 = 0.0078125.
    /// round(0.0078125, 6) == 0.007812 (ties to even keeps the even 2).
    #[test]
    fn exact_tie_goes_to_even() {
        assert_eq!(round_half_even_6dp(0.0078125), 0.007812);
        // 3/128 = 0.0234375 -> tie -> 0.023438 (8 is even)
        assert_eq!(round_half_even_6dp(0.0234375), 0.023438);
    }

    #[test]
    fn round_half_even_large_magnitudes_do_not_truncate_or_double_round() {
        // |x| >= 2^46: exact integer multiple of 2^-6
        assert_eq!(round_half_even_6dp(9_007_199_254_740_991.0), 9_007_199_254_740_991.0);
        assert_eq!(round_half_even_6dp(1e35), 1e35);
        assert_eq!(round_half_even_6dp(-1e40), -1e40);
    }

    #[test]
    fn round_half_even_4dp_matches_python_ties() {
        // 1/32 = 0.03125 -> round(0.03125, 4) == 0.0312 (even)
        assert_eq!(round_half_even_4dp(0.03125), 0.0312);
        // 3/32 = 0.09375 -> round(0.09375, 4) == 0.0938 (even)
        assert_eq!(round_half_even_4dp(0.09375), 0.0938);
        // 0.00015 in f64 is 0.00014999999999999999 -> Python round(0.00015, 4) == 0.0001
        // (whereas naive (0.00015 * 10000.0).round() / 10000.0 == 0.0002!)
        assert_eq!(round_half_even_4dp(0.00015), 0.0001);
        assert_eq!(round_half_even_4dp(0.00025), 0.0003);
    }

    #[test]
    fn negative_values_round_symmetrically() {
        // round(-0.0078125, 6) == -0.007812 (ties to even on the magnitude)
        assert_eq!(round_half_even_6dp(-0.0078125), -0.007812);
        // round(-1.2345678, 6) == -1.234568
        assert_eq!(round_half_even_6dp(-1.2345678), -1.234568);
    }

    #[test]
    fn non_finite_passes_through() {
        assert!(round_half_even_6dp(f64::NAN).is_nan());
        assert_eq!(round_half_even_6dp(f64::INFINITY), f64::INFINITY);
        assert_eq!(round_half_even_6dp(f64::NEG_INFINITY), f64::NEG_INFINITY);
    }

    #[test]
    fn canon_f64_json_matches_python_exponent_boundary() {
        assert_eq!(canon_f64_json(1e-4), "0.0001");
        assert_eq!(canon_f64_json(1e-5), "1e-05");
        assert_eq!(canon_f64_json(2.5e-5), "2.5e-05");
        assert_eq!(canon_f64_json(-9.9e-5), "-9.9e-05");
        assert_eq!(canon_f64_json(4e-6), "4e-06");
        assert_eq!(canon_f64_json(1e16), "1e+16");
    }

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn iso8601_tz_validation() {
        assert!(check_iso8601_tz("2026-01-01T00:00:00Z", "ts").is_ok());
        assert!(check_iso8601_tz("2026-10-17T19:05:00.123456+07:00", "ts").is_ok());
        assert!(check_iso8601_tz("2026-02-29T00:00:00Z", "ts").is_err()); // 2026 not leap
        assert!(check_iso8601_tz("not-a-timestamp", "ts").is_err());
    }

    #[test]
    fn canonical_json_sorts_keys_and_compacts() {
        let v = serde_json::json!({"b": 1, "a": {"z": 1, "y": 2}, "c": [3, 1]});
        assert_eq!(to_canonical_json(&v), r#"{"a":{"y":2,"z":1},"b":1,"c":[3,1]}"#);
    }

    #[test]
    fn latent_task_packet_repr_c_and_fail_closed() {
        let hidden = vec![0.25_f32; LATENT_HIDDEN_DIM_2560];
        let mut pkt = LatentTaskPacket::from_hidden_slice(42, 0, 1, &hidden)
            .expect("valid finite 2560D hidden slice");
        assert!(pkt.validate_fail_closed().is_ok());

        pkt.hidden_2560[123] = f32::NAN;
        assert!(pkt.validate_fail_closed().is_err());

        pkt.hidden_2560[123] = 0.0;
        pkt.magic = 0xDEAD_BEEF;
        assert!(pkt.validate_fail_closed().is_err());
    }

    #[test]
    fn tool_signal_packet_is_exact_64_bytes_roundtrip_and_fail_closed() {
        assert_eq!(std::mem::size_of::<ToolSignalPacket>(), 64);
        assert_eq!(std::mem::align_of::<ToolSignalPacket>(), 64);

        let mut pkt = ToolSignalPacket {
            seq_id: 99,
            op_code: ToolOpCode::FlagFinding as u8,
            severity: 1,
            authority_class: 1,
            firewall_verdict: 1,
            slot_id: 4,
            tool_id: 2,
            line_start: 112,
            line_end: 118,
            ..ToolSignalPacket::default()
        };
        pkt.set_arg_inline("Missing fail-closed check on NaN input");
        assert!(pkt.validate_fail_closed().is_ok());
        assert_eq!(pkt.arg_inline_str(), "Missing fail-closed chec");

        let bytes = pkt.to_le_bytes();
        assert_eq!(ToolSignalPacket::from_le_bytes(bytes), pkt);

        let mut bad_magic = pkt;
        bad_magic.magic = 0xBAD0;
        assert!(bad_magic.validate_fail_closed().is_err());

        let mut bad_op = pkt;
        bad_op.op_code = 99;
        assert!(bad_op.validate_fail_closed().is_err());
    }
}
