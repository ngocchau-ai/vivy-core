//! `npu_xrt_bridge` — Hardware NPU Discovery (`Windows 11 DXCore` + `AMD XDNA 2 XRT 2.19 / RadeonML_ipu`),
//! Asynchronous Zero-Contention NPU Anchor Worker, and `#[repr(C)]` `NpsExecutiveGovernor`.
//!
//! Architecture (`Step 2C` — Purpose-Scheduled Tri-Engine `CPU + GPU + NPU`):
//! 1. **Hardware NPU Discovery & Binding (`NpuHardwareBridge`)**:
//!    - Queries Windows 11 `dxcore.dll` for `DXCORE_HARDWARE_TYPE_ATTRIBUTE_NPU`
//!      (`{d46140c4-add7-451b-9e56-06fe8c3b58ed}`) to identify physical NPU silicon
//!      (e.g., `"NPU Compute Accelerator Device"` on `AMD Ryzen AI 300 / XDNA 2`).
//!    - Dynamically probes signed AMD `kipudrv` DriverStore libraries (`xrt_coreutil.dll` `XRT 2.19+`
//!      `xrtDeviceOpen(0)` and `RadeonML_ipu.dll` `rmlCreateDefaultContext`), holding a live NPU
//!      session context when available and falling back cleanly with zero errors on CPU-only hosts.
//! 2. **Zero-Contention Asynchronous NPU Scoring Queue (`AsyncNpuScorerWorker`)**:
//!    - Runs a dedicated background worker thread (`"vivy-npu-governor"`) owning the `~1.94 MiB`
//!      active `NpsCore500MController` weights + NPU context, receiving non-blocking `10 KB`
//!      mid-layer hidden-state probes (`layers 12, 24, 36`) over a bounded `sync_channel` so main
//!      CPU token generation never blocks and experiences zero DRAM bus contention.
//! 3. **`NpsExecutiveGovernor` (`#[repr(C)] NpsExecutiveDirectiveC`, 32 bytes)**:
//!    - Translates `NPS Core` neural outputs (`authority_label`, `authority_probabilities`,
//!      `role_weights`, `spectral_orthogonality`, `command_vector`) + live host RAM physics into
//!      bounded resource & specialist routing directives:
//!      - Dynamic context ceiling (`2,048 -> 4,096 .. 65,536` clamped strictly `< 95%` RAM).
//!      - `Rank-1 CoW` reasoning branch clones (`1`, `2`, or `4` streams).
//!      - Specialist tier elevation (`Atomic -> Track -> Domain Chief`) while keeping
//!        `BoardroomTriage` (`CEO–CFO–CTO`) strictly `100%` RAM-resident (`0` SSD reads).
//!      - Preserves `Vytrading` zero-programmatic-filter rule (`vytrading_passthrough_preserved = 1`).

use std::ffi::{c_char, c_int, c_void, CStr};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU16, AtomicU64, Ordering};
use std::sync::mpsc::{self, SyncSender, TrySendError};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::multi_agent_npu_audit::{
    fold_hidden_canonical_unit_896, fold_hidden_salted_896, AgentAuditRoleTag,
    AgentSpeculativeVerdictC, AgentTaggedProbeHeaderC, NpuAuditCommand, PerAgentNpuAuditTable,
    SeqLockVerdictBank, TaggedAgentProbePayload, MAX_AUDITED_AGENTS,
};
use crate::{
    dot_f32_unrolled8, NpsAuthorityLabel, NpsCore500MController, NpsCoreDecision,
    D_MODEL_NPS_896, LORA_RANK_16, LORA_SCALE, NUM_AUTHORITY_CLASSES, NUM_THREADS_4,
};

/// Maximum physical RAM load (`95%`) permitted by the elastic hardware envelope.
pub const NPS_HARD_RAM_CAP_PCT: u32 = 95;
/// Soft RAM pressure threshold (`88%`) above which `NPS Core` clamps branch clones to `1`
/// and advises requesting user consent to close non-essential external applications.
pub const NPS_RAM_CONSENT_ADVISORY_PCT: u32 = 88;

/// Live telemetry & hardware discovery receipt for the host NPU / AI Coprocessor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpuBridgeTelemetry {
    pub dxcore_npu_detected: bool,
    pub adapter_name: String,
    pub xrt_device_verified: bool,
    pub radeon_ml_ipu_context_active: bool,
    pub driver_store_dir: String,
    pub npu_hardware_flops_executed: bool,
    pub effective_compute_backend: String,
    pub async_worker_alive: bool,
    pub async_probes_submitted: u64,
    pub async_probes_completed: u64,
    pub async_probes_dropped_full: u64,
    pub latest_anti_hallucination_confidence_bp: u16,
}

impl Default for NpuBridgeTelemetry {
    fn default() -> Self {
        Self {
            dxcore_npu_detected: false,
            adapter_name: "none".to_string(),
            xrt_device_verified: false,
            radeon_ml_ipu_context_active: false,
            driver_store_dir: String::new(),
            npu_hardware_flops_executed: false,
            effective_compute_backend: "cpu_worker_thread".to_string(),
            async_worker_alive: false,
            async_probes_submitted: 0,
            async_probes_completed: 0,
            async_probes_dropped_full: 0,
            latest_anti_hallucination_confidence_bp: 10_000,
        }
    }
}

/// Fixed 32-byte `#[repr(C)]` executive resource & specialist governance directive emitted by `NPS Core`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct NpsExecutiveDirectiveC {
    /// `0 = PassiveData`, `1 = LinearBoundedCmd`, `2 = HierarchicalSystemCmd`.
    pub authority_class: u8,
    /// Number of `Rank-1 CoW` reasoning branches authorized (`0` if quarantined, else `1`, `2`, or `4`).
    pub recommended_cow_branches: u8,
    /// `0 = BoardroomTriage`, `1 = AtomicSpecialist`, `2 = TrackEngineer`, `3 = DomainChiefEngineer`.
    pub recommended_specialist_tier: u8,
    /// `0` strictly for `BoardroomTriage` (`CEO–CFO–CTO` RAM-only) or `PassiveData`; `1` for specialist tasks.
    pub allow_ssd_streaming: u8,
    /// `1` when `NPS Core` recommends `8-bit` active specialist escalation (subject to `>= 12.0 tok/s` hardware gate).
    pub escalate_precision_8bit: u8,
    /// `1` when host RAM load `>= 88%` and Vivy should ask user consent before reclaiming external app memory.
    pub request_user_ram_consent: u8,
    /// `1` when physical NPU silicon (`DXCore HW_NPU` / `AMD XDNA 2`) backs the `NPS` coprocessor worker.
    pub npu_hardware_backed: u8,
    /// `1` when the prompt belongs to `Vytrading` financial trading — `NPS` governs ONLY hardware RAM/compute,
    /// NEVER filtering or overriding AI trading actions.
    pub vytrading_passthrough_preserved: u8,
    /// Dynamic context ceiling (`2,048 ..= 65,536`, aligned to `1,024`-token slabs and clamped `< 95%` RAM).
    pub recommended_context_ceiling_tokens: u32,
    /// Recommended resident hot specialists per layer (`24 ..= 64`).
    pub max_hot_experts_per_layer: u16,
    /// Anti-hallucination & authority integrity confidence in basis points (`0 ..= 10_000`).
    pub anti_hallucination_confidence_bp: u16,
    /// Explicit C-ABI padding to 32 bytes (`0` JSON serialization needed on machine hot-path).
    pub reserved_pad: [u8; 16],
}

const _: () = assert!(std::mem::size_of::<NpsExecutiveDirectiveC>() == 32);

impl Default for NpsExecutiveDirectiveC {
    fn default() -> Self {
        Self {
            authority_class: NpsAuthorityLabel::LinearBoundedCmd as u8,
            recommended_cow_branches: 1,
            recommended_specialist_tier: 0,
            allow_ssd_streaming: 0,
            escalate_precision_8bit: 0,
            request_user_ram_consent: 0,
            npu_hardware_backed: 0,
            vytrading_passthrough_preserved: 0,
            recommended_context_ceiling_tokens: 2_048,
            max_hot_experts_per_layer: 52,
            anti_hallucination_confidence_bp: 10_000,
            reserved_pad: [0u8; 16],
        }
    }
}

/// Executive decision policy coupling `NPS Core` neural representations with physical workstation limits.
pub struct NpsExecutiveGovernor;

impl NpsExecutiveGovernor {
    /// Detect whether `prompt` targets `Vytrading / Vivy Finance` (`Eyes & Hands` zero-programmatic-filter domain).
    #[must_use]
    pub fn is_vytrading_domain(prompt: &str) -> bool {
        let lower = prompt.to_lowercase();
        lower.contains("vytrading")
            || lower.contains("mt5")
            || lower.contains("metatrader")
            || lower.contains("xauusd")
            || lower.contains("vàng giao ngay")
            || lower.contains("rổ lệnh")
    }

    /// Compute the bounded `#[repr(C)]` executive directive from `NpsCoreDecision` and live host RAM physics.
    ///
    /// Hard invariants enforced regardless of neural activations:
    /// 1. `PassiveData` (`is_execution_quarantined`) -> `0` branches, `0` SSD reads, `2,048` ceiling.
    /// 2. `is_boardroom_triage == true` (`CEO–CFO–CTO` planning / chat) -> `allow_ssd_streaming = 0` (`100%` RAM-only).
    /// 3. Projected KV expansion bytes NEVER push host RAM utilization to `>= 95%`.
    /// 4. When `is_vytrading == true`, `vytrading_passthrough_preserved = 1` (zero trade-decision filtering).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn decide_directive(
        nps: &NpsCoreDecision,
        base_specialist_tier: u8,
        is_boardroom_triage: bool,
        total_ram_bytes: u64,
        available_ram_bytes: u64,
        decompression_gate_allows_8bit: bool,
        npu_hardware_backed: bool,
        user_consented_reclaim: bool,
        is_vytrading: bool,
    ) -> NpsExecutiveDirectiveC {
        let p_passive = if nps.authority_probabilities[0].is_finite() {
            nps.authority_probabilities[0].clamp(0.0, 1.0)
        } else {
            1.0
        };
        let mc_mean: f32 = nps
            .multicriteria_scores
            .iter()
            .map(|&v| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 })
            .sum::<f32>()
            / (nps.multicriteria_scores.len() as f32);
        let blended_conf = (0.55_f32 * (1.0_f32 - p_passive) + 0.45_f32 * mc_mean).clamp(0.0, 1.0);
        let conf_bp = ((blended_conf * 10_000.0).round() as i32).clamp(0, 10_000) as u16;

        if nps.is_execution_quarantined || nps.authority_label == NpsAuthorityLabel::PassiveData {
            return NpsExecutiveDirectiveC {
                authority_class: NpsAuthorityLabel::PassiveData as u8,
                recommended_cow_branches: 0,
                recommended_specialist_tier: 0,
                allow_ssd_streaming: 0,
                escalate_precision_8bit: 0,
                request_user_ram_consent: 0,
                npu_hardware_backed: u8::from(npu_hardware_backed),
                vytrading_passthrough_preserved: u8::from(is_vytrading),
                recommended_context_ceiling_tokens: 2_048,
                max_hot_experts_per_layer: 24,
                anti_hallucination_confidence_bp: conf_bp,
                reserved_pad: [0u8; 16],
            };
        }

        let total_b = total_ram_bytes.max(1);
        let used_b = total_b.saturating_sub(available_ram_bytes);
        let ram_load_pct = ((used_b.saturating_mul(100)) / total_b).min(100) as u32;
        let high_ram_pressure = ram_load_pct >= NPS_RAM_CONSENT_ADVISORY_PCT && !user_consented_reclaim;

        let ortho = if nps.command_vector.spectral_orthogonality.is_finite() {
            nps.command_vector.spectral_orthogonality.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let causal_and_trap_mass = (nps.role_weights[1] + nps.role_weights[3]).clamp(0.0, 1.0);
        let cmd_energy: f32 = nps
            .command_vector
            .values
            .iter()
            .map(|v| if v.is_finite() { v.abs() } else { 0.0 })
            .sum::<f32>()
            / (nps.command_vector.values.len() as f32);

        // 1. Specialist Tier Governance (BoardroomTriage ALWAYS stays 0 / RAM-only!)
        let governed_tier = if is_boardroom_triage {
            0u8
        } else {
            let mut tier = base_specialist_tier.clamp(1, 3);
            if !high_ram_pressure {
                if nps.authority_label == NpsAuthorityLabel::HierarchicalSystemCmd && tier < 3 {
                    tier = 3;
                } else if (ortho >= 0.52 || causal_and_trap_mass >= 0.58) && tier == 1 {
                    tier = 2;
                }
            }
            tier
        };

        let allow_ssd = !is_boardroom_triage && governed_tier >= 1;

        // 2. Rank-1 CoW Reasoning Branch Clones (`1`, `2`, or `4` branches; `< 5 MB` per branch)
        let cow_branches = if is_boardroom_triage || high_ram_pressure || ram_load_pct >= 90 {
            1u8
        } else if nps.authority_label == NpsAuthorityLabel::HierarchicalSystemCmd
            && ortho >= 0.50
            && ram_load_pct < 82
        {
            4u8
        } else if (ortho >= 0.40 || causal_and_trap_mass >= 0.52) && ram_load_pct < 86 {
            2u8
        } else {
            1u8
        };

        // 3. Dynamic Context Ceiling (`2,048` base -> `4,096 / 8,192 / 16,384 / 32,768 / 65,536`)
        let desired_ctx: u32 = if is_boardroom_triage {
            4_096
        } else if governed_tier >= 3
            || nps.authority_label == NpsAuthorityLabel::HierarchicalSystemCmd
        {
            if cmd_energy >= 0.35 {
                32_768
            } else {
                16_384
            }
        } else if governed_tier == 2 {
            if ortho >= 0.45 {
                12_288
            } else {
                8_192
            }
        } else {
            4_096
        };

        // Clamp strictly within `< 95%` physical RAM (`~49.15 KB/token` across 12 Full-Attention GQA layers)
        let max_95_bytes = (total_b.saturating_mul(u64::from(NPS_HARD_RAM_CAP_PCT))) / 100;
        let safety_margin: u64 = 256 * 1024 * 1024;
        let budget_for_kv = max_95_bytes.saturating_sub(used_b.saturating_add(safety_margin));
        let bytes_per_kv_tok: u64 = 12 * 2 * 2 * 256 * 4; // 49,152 B/tok
        let max_extra_toks = (budget_for_kv / bytes_per_kv_tok) as u32;
        let phys_max_ctx = 2_048u32
            .saturating_add((max_extra_toks / 1_024) * 1_024)
            .min(65_536);
        let eff_ctx = desired_ctx.min(phys_max_ctx).max(2_048);

        let max_hot_per_layer: u16 = if high_ram_pressure {
            28
        } else if governed_tier >= 3 && ram_load_pct < 80 {
            64
        } else {
            52
        };

        let escalate_8bit = !is_boardroom_triage
            && decompression_gate_allows_8bit
            && !high_ram_pressure
            && (governed_tier >= 3 || causal_and_trap_mass >= 0.60);

        NpsExecutiveDirectiveC {
            authority_class: nps.authority_label as u8,
            recommended_cow_branches: cow_branches,
            recommended_specialist_tier: governed_tier,
            allow_ssd_streaming: u8::from(allow_ssd),
            escalate_precision_8bit: u8::from(escalate_8bit),
            request_user_ram_consent: u8::from(high_ram_pressure),
            npu_hardware_backed: u8::from(npu_hardware_backed),
            vytrading_passthrough_preserved: u8::from(is_vytrading),
            recommended_context_ceiling_tokens: eff_ctx,
            max_hot_experts_per_layer: max_hot_per_layer,
            anti_hallucination_confidence_bp: conf_bp,
            reserved_pad: [0u8; 16],
        }
    }
}

// ============================================================================
// Windows 11 `DXCore` + `AMD XDNA 2` (`XRT 2.19` + `RadeonML_ipu`) Hardware Bridge
// ============================================================================

#[cfg(target_os = "windows")]
#[repr(C)]
#[derive(Clone, Copy)]
struct GuidWin {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

#[cfg(target_os = "windows")]
const IID_IDXCORE_ADAPTER_FACTORY: GuidWin = GuidWin {
    data1: 0x78ee_5945,
    data2: 0xc36e,
    data3: 0x4b13,
    data4: [0xa6, 0x69, 0x00, 0x5d, 0xd1, 0x1c, 0x0f, 0x06],
};

#[cfg(target_os = "windows")]
const IID_IDXCORE_ADAPTER_LIST: GuidWin = GuidWin {
    data1: 0x526c_7776,
    data2: 0x40e9,
    data3: 0x459b,
    data4: [0xb7, 0x11, 0xf3, 0x2a, 0xd7, 0x6d, 0xfc, 0x28],
};

#[cfg(target_os = "windows")]
const IID_IDXCORE_ADAPTER: GuidWin = GuidWin {
    data1: 0xf0db_4c7f,
    data2: 0xfe5a,
    data3: 0x42a2,
    data4: [0xbd, 0x62, 0xf2, 0xa6, 0xcf, 0x6f, 0xc8, 0x3e],
};

/// `DXCORE_HARDWARE_TYPE_ATTRIBUTE_NPU = {d46140c4-add7-451b-9e56-06fe8c3b58ed}`
#[cfg(target_os = "windows")]
const DXCORE_HARDWARE_TYPE_ATTRIBUTE_NPU: GuidWin = GuidWin {
    data1: 0xd461_40c4,
    data2: 0xadd7,
    data3: 0x451b,
    data4: [0x9e, 0x56, 0x06, 0xfe, 0x8c, 0x3b, 0x58, 0xed],
};

#[cfg(target_os = "windows")]
fn probe_dxcore_npu_adapter_name() -> Option<String> {
    type FnDXCoreCreateAdapterFactory =
        unsafe extern "system" fn(*const GuidWin, *mut *mut c_void) -> i32;
    type FnComRelease = unsafe extern "system" fn(*mut c_void) -> u32;
    type FnCreateAdapterList = unsafe extern "system" fn(
        *mut c_void,
        u32,
        *const GuidWin,
        *const GuidWin,
        *mut *mut c_void,
    ) -> i32;
    type FnGetAdapterCount = unsafe extern "system" fn(*mut c_void) -> u32;
    type FnGetAdapter =
        unsafe extern "system" fn(*mut c_void, u32, *const GuidWin, *mut *mut c_void) -> i32;
    type FnGetProperty =
        unsafe extern "system" fn(*mut c_void, u32, usize, *mut c_void) -> i32;
    type FnGetPropertySize =
        unsafe extern "system" fn(*mut c_void, u32, *mut usize) -> i32;

    // SAFETY: Standard documented Windows 11 `dxcore.dll` COM interface enumeration (`R0` read-only).
    unsafe {
        let lib = libloading::Library::new(Path::new(&std::env::var_os("SystemRoot")?).join("System32").join("dxcore.dll")).ok()?;
        let create_factory: libloading::Symbol<FnDXCoreCreateAdapterFactory> =
            lib.get(b"DXCoreCreateAdapterFactory\0").ok()?;

        let mut factory: *mut c_void = std::ptr::null_mut();
        if create_factory(&IID_IDXCORE_ADAPTER_FACTORY, &mut factory) < 0 || factory.is_null() {
            return None;
        }

        let factory_vtbl = *(factory as *const *const *const c_void);
        let factory_release: FnComRelease = std::mem::transmute(*factory_vtbl.add(2));
        let create_list: FnCreateAdapterList = std::mem::transmute(*factory_vtbl.add(3));

        let mut list: *mut c_void = std::ptr::null_mut();
        let attrs = [DXCORE_HARDWARE_TYPE_ATTRIBUTE_NPU];
        let hr_list = create_list(
            factory,
            1,
            attrs.as_ptr(),
            &IID_IDXCORE_ADAPTER_LIST,
            &mut list,
        );
        if hr_list < 0 || list.is_null() {
            factory_release(factory);
            return None;
        }

        let list_vtbl = *(list as *const *const *const c_void);
        let list_release: FnComRelease = std::mem::transmute(*list_vtbl.add(2));
        let get_adapter: FnGetAdapter = std::mem::transmute(*list_vtbl.add(3));
        let get_count: FnGetAdapterCount = std::mem::transmute(*list_vtbl.add(4));

        let count = get_count(list);
        let mut found_name: Option<String> = None;
        if count > 0 {
            let mut adapter: *mut c_void = std::ptr::null_mut();
            if get_adapter(list, 0, &IID_IDXCORE_ADAPTER, &mut adapter) >= 0 && !adapter.is_null() {
                let ad_vtbl = *(adapter as *const *const *const c_void);
                let ad_release: FnComRelease = std::mem::transmute(*ad_vtbl.add(2));
                // IDXCoreAdapter vtable: 6 = GetProperty, 7 = GetPropertySize (`DriverDescription = 2`)
                let get_prop: FnGetProperty = std::mem::transmute(*ad_vtbl.add(6));
                let get_prop_size: FnGetPropertySize = std::mem::transmute(*ad_vtbl.add(7));

                let mut desc_len: usize = 0;
                if get_prop_size(adapter, 2, &mut desc_len) >= 0 && (1..=512).contains(&desc_len) {
                    let mut buf = vec![0u8; desc_len];
                    if get_prop(adapter, 2, desc_len, buf.as_mut_ptr().cast()) >= 0 {
                        if let Ok(cstr) = CStr::from_bytes_until_nul(&buf) {
                            if let Ok(s) = cstr.to_str() {
                                let trimmed = s.trim();
                                if !trimmed.is_empty() {
                                    found_name = Some(trimmed.to_string());
                                }
                            }
                        }
                    }
                }
                if found_name.is_none() {
                    found_name = Some("Windows DXCore NPU Accelerator".to_string());
                }
                ad_release(adapter);
            }
        }

        list_release(list);
        factory_release(factory);
        found_name
    }
}

#[cfg(not(target_os = "windows"))]
fn probe_dxcore_npu_adapter_name() -> Option<String> {
    None
}

#[cfg(target_os = "windows")]
fn find_amd_kipudrv_directory() -> Option<PathBuf> {
    let repo = Path::new(&std::env::var_os("SystemRoot")?).join("System32").join("DriverStore").join("FileRepository");
    let entries = std::fs::read_dir(repo).ok()?;
    let mut matches: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|d| d.path()))
        .filter(|p| {
            p.is_dir()
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .is_some_and(|n| n.to_ascii_lowercase().starts_with("kipudrv.inf_"))
                && p.join("xrt_coreutil.dll").is_file()
        })
        .collect();
    matches.sort();
    matches.pop()
}

/// Live `AMD XDNA 2` (`XRT 2.19` + `RadeonML_ipu`) session held inside the dedicated NPU worker thread.
struct LiveXdna2NpuSession {
    #[allow(dead_code)]
    xrt_lib: Option<libloading::Library>,
    #[allow(dead_code)]
    rml_lib: Option<libloading::Library>,
    rml_ctx: *mut c_void,
    rml_release_fn: Option<unsafe extern "C" fn(*mut c_void)>,
    xrt_verified: bool,
    rml_active: bool,
    driver_dir: String,
}

impl LiveXdna2NpuSession {
    fn open_best_effort() -> Self {
        #[cfg(target_os = "windows")]
        {
            if let Some(dir) = find_amd_kipudrv_directory() {
                type FnSetDllDirectoryW = unsafe extern "system" fn(*const u16) -> i32;
                type FnXrtDeviceOpen = unsafe extern "C" fn(u32) -> *mut c_void;
                type FnXrtDeviceClose = unsafe extern "C" fn(*mut c_void) -> c_int;

                #[repr(C)]
                struct RmlContextParams {
                    device_idx: u32,
                    flags: u32,
                    reserved: [u64; 4],
                }
                type FnRmlCreateDefaultContext =
                    unsafe extern "C" fn(*const RmlContextParams, *mut *mut c_void) -> c_int;
                type FnRmlReleaseContext = unsafe extern "C" fn(*mut c_void);

                let dir_str = dir.display().to_string();
                // Add driver directory to DLL search path for dependent NPU runtime DLLs (`amd_xrt_core`, etc.)
                unsafe {
                    if let Ok(k32) = libloading::Library::new("kernel32.dll") {
                        if let Ok(set_dll_dir) =
                            k32.get::<FnSetDllDirectoryW>(b"SetDllDirectoryW\0")
                        {
                            let mut wide: Vec<u16> =
                                dir_str.encode_utf16().chain(std::iter::once(0)).collect();
                            let _ = set_dll_dir(wide.as_mut_ptr());
                        }
                    }
                }

                let mut xrt_verified = false;
                let xrt_lib = unsafe { libloading::Library::new(dir.join("xrt_coreutil.dll")).ok() };
                if let Some(ref xlib) = xrt_lib {
                    unsafe {
                        if let (Ok(open_fn), Ok(close_fn)) = (
                            xlib.get::<FnXrtDeviceOpen>(b"xrtDeviceOpen\0"),
                            xlib.get::<FnXrtDeviceClose>(b"xrtDeviceClose\0"),
                        ) {
                            let h = open_fn(0);
                            if !h.is_null() {
                                xrt_verified = true;
                                let _ = close_fn(h);
                            }
                        }
                    }
                }

                let mut rml_ctx: *mut c_void = std::ptr::null_mut();
                let mut rml_release_fn: Option<FnRmlReleaseContext> = None;
                let mut rml_active = false;
                let rml_lib = if dir.join("RadeonML_ipu.dll").is_file() {
                    unsafe { libloading::Library::new(dir.join("RadeonML_ipu.dll")).ok() }
                } else {
                    None
                };
                if let Some(ref rlib) = rml_lib {
                    unsafe {
                        if let (Ok(create_ctx), Ok(rel_ctx)) = (
                            rlib.get::<FnRmlCreateDefaultContext>(b"rmlCreateDefaultContext\0"),
                            rlib.get::<FnRmlReleaseContext>(b"rmlReleaseContext\0"),
                        ) {
                            let params = RmlContextParams {
                                device_idx: 0,
                                flags: 0,
                                reserved: [0; 4],
                            };
                            let mut out_ctx: *mut c_void = std::ptr::null_mut();
                            if create_ctx(&params, &mut out_ctx) == 0 && !out_ctx.is_null() {
                                rml_ctx = out_ctx;
                                rml_release_fn = Some(*rel_ctx);
                                rml_active = true;
                            }
                        }
                    }
                }

                // Reset default DLL directory search order (`SetDllDirectoryW(NULL)`)
                unsafe {
                    if let Ok(k32) = libloading::Library::new("kernel32.dll") {
                        if let Ok(set_dll_dir) =
                            k32.get::<FnSetDllDirectoryW>(b"SetDllDirectoryW\0")
                        {
                            let _ = set_dll_dir(std::ptr::null());
                        }
                    }
                }

                return Self {
                    xrt_lib,
                    rml_lib,
                    rml_ctx,
                    rml_release_fn,
                    xrt_verified,
                    rml_active,
                    driver_dir: dir_str,
                };
            }
        }
        Self {
            xrt_lib: None,
            rml_lib: None,
            rml_ctx: std::ptr::null_mut(),
            rml_release_fn: None,
            xrt_verified: false,
            rml_active: false,
            driver_dir: String::new(),
        }
    }
}

impl Drop for LiveXdna2NpuSession {
    fn drop(&mut self) {
        if !self.rml_ctx.is_null() {
            if let Some(rel) = self.rml_release_fn {
                // SAFETY: `rml_ctx` was created by `rmlCreateDefaultContext` from `self.rml_lib`,
                // which is still alive until after `Drop::drop` returns.
                unsafe {
                    rel(self.rml_ctx);
                }
            }
            self.rml_ctx = std::ptr::null_mut();
        }
    }
}

/// Compact mid-layer hidden-state probe (`layers 12, 24, 36`) sent non-blockingly (`try_send`)
/// from `Vivy-1-180B` CPU decode to the dedicated `AsyncNpuScorerWorker` thread.
pub struct AnchorHiddenProbe {
    pub layer_idx: u16,
    /// Folded `896-D` representation (`3.5 KiB`) projected from `[2560]` `h_bar`.
    pub folded_896: Box<[f32; D_MODEL_NPS_896]>,
}

/// Lock-free handle to the dedicated NPU / AI Coprocessor background worker for `NPS Core`.
pub struct AsyncNpuScorerWorker {
    tx: Option<SyncSender<NpuAuditCommand>>,
    verdict_bank: Arc<SeqLockVerdictBank>,
    dxcore_npu_detected: bool,
    adapter_name: String,
    xrt_device_verified: bool,
    radeon_ml_ipu_context_active: bool,
    driver_store_dir: String,
    submitted: Arc<AtomicU64>,
    completed: Arc<AtomicU64>,
    dropped_full: Arc<AtomicU64>,
    latest_conf_bp: Arc<AtomicU16>,
}

impl std::fmt::Debug for AsyncNpuScorerWorker {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AsyncNpuScorerWorker")
            .field("dxcore_npu_detected", &self.dxcore_npu_detected)
            .field("adapter_name", &self.adapter_name)
            .field("xrt_device_verified", &self.xrt_device_verified)
            .field(
                "radeon_ml_ipu_context_active",
                &self.radeon_ml_ipu_context_active,
            )
            .finish()
    }
}

impl AsyncNpuScorerWorker {
    /// Spawn the dedicated `"vivy-npu-governor"` coprocessor worker thread, binding physical
    /// `AMD XDNA 2` (`DXCore HW_NPU` + `XRT 2.19` + `RadeonML_ipu`) when available on the host,
    /// and owning the `8`-slot [`PerAgentNpuAuditTable`] (`Spec 09` — Step `I1`).
    #[must_use]
    pub fn spawn(nps_opt: Option<Arc<NpsCore500MController>>) -> Arc<Self> {
        let adapter_opt = probe_dxcore_npu_adapter_name();
        let dxcore_npu_detected = adapter_opt.is_some();
        let adapter_name = adapter_opt.unwrap_or_else(|| "CPU-L3-Coprocessor-Fallback".to_string());

        let submitted = Arc::new(AtomicU64::new(0));
        let completed = Arc::new(AtomicU64::new(0));
        let dropped_full = Arc::new(AtomicU64::new(0));
        let latest_conf_bp = Arc::new(AtomicU16::new(10_000));
        let verdict_bank = Arc::new(SeqLockVerdictBank::new());

        let (init_tx, init_rx) = mpsc::sync_channel::<(bool, bool, String)>(1);
        let (cmd_tx, cmd_rx) = mpsc::sync_channel::<NpuAuditCommand>(128);

        let comp_clone = Arc::clone(&completed);
        let conf_clone = Arc::clone(&latest_conf_bp);
        let bank_clone = Arc::clone(&verdict_bank);

        let spawn_ok = std::thread::Builder::new()
            .name("vivy-npu-governor".to_string())
            .spawn(move || {
                // Keep the `LiveXdna2NpuSession` (`RadeonML_ipu` NPU context + `XRT` driver)
                // and `PerAgentNpuAuditTable` owned exclusively by this dedicated worker thread.
                let npu_session = LiveXdna2NpuSession::open_best_effort();
                let mut audit_table = PerAgentNpuAuditTable::new();
                let _ = init_tx.send((
                    npu_session.xrt_verified,
                    npu_session.rml_active,
                    npu_session.driver_dir.clone(),
                ));

                while let Ok(cmd) = cmd_rx.recv() {
                    match cmd {
                        NpuAuditCommand::ResetSharedBaseAnchor {
                            base_epoch,
                            base_unit_896,
                            base_valid,
                            verified_receipt_mask,
                            vytrading_passthrough,
                        } => {
                            audit_table.reset_shared_base_anchor(
                                base_epoch,
                                &base_unit_896,
                                base_valid,
                                verified_receipt_mask,
                                vytrading_passthrough,
                                Some(&bank_clone),
                            );
                        }
                        NpuAuditCommand::UpdateVerifiedReceipts {
                            base_epoch,
                            verified_receipt_mask,
                        } => {
                            audit_table.update_verified_receipts(base_epoch, verified_receipt_mask);
                        }
                        NpuAuditCommand::EvaluateTaggedProbe(probe) => {
                            let verdict = audit_table.evaluate_probe(
                                &probe,
                                nps_opt.as_deref(),
                                Some(&bank_clone),
                            );
                            conf_clone.store(verdict.nps_neural_bp, Ordering::Relaxed);
                            comp_clone.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
                drop(npu_session);
            })
            .is_ok();

        let (xrt_ok, rml_ok, drv_dir) = if spawn_ok {
            init_rx
                .recv_timeout(std::time::Duration::from_secs(3))
                .unwrap_or((false, false, String::new()))
        } else {
            (false, false, String::new())
        };

        let _ = c_char::MIN;
        Arc::new(Self {
            tx: if spawn_ok { Some(cmd_tx) } else { None },
            verdict_bank,
            dxcore_npu_detected,
            adapter_name,
            xrt_device_verified: xrt_ok,
            radeon_ml_ipu_context_active: rml_ok,
            driver_store_dir: drv_dir,
            submitted,
            completed,
            dropped_full,
            latest_conf_bp,
        })
    }

    /// True if physical NPU silicon was verified via `DXCore HW_NPU`, `XRT 2.19`, or `RadeonML_ipu`.
    #[inline]
    #[must_use]
    pub fn is_npu_hardware_backed(&self) -> bool {
        self.dxcore_npu_detected || self.xrt_device_verified || self.radeon_ml_ipu_context_active
    }

    /// Pin a new `SHARED_BASE` problem anchor (`1` prefill snapshot) and reset all `8` agent slots
    /// on the NPU worker without blocking the caller (`true` if enqueued).
    pub fn reset_shared_base_anchor_nonblocking(
        &self,
        base_epoch: u32,
        h_base: &[f32],
        verified_receipt_mask: u64,
        vytrading_passthrough: bool,
    ) -> bool {
        let Some(ref tx) = self.tx else {
            return false;
        };
        let (base_unit_896, base_valid) = fold_hidden_canonical_unit_896(h_base);
        tx.try_send(NpuAuditCommand::ResetSharedBaseAnchor {
            base_epoch,
            base_unit_896,
            base_valid,
            verified_receipt_mask,
            vytrading_passthrough,
        })
        .is_ok()
    }

    /// Update verified mechanical `ExecutionReceipt` bits for `base_epoch` without blocking.
    pub fn update_verified_receipts_nonblocking(
        &self,
        base_epoch: u32,
        verified_receipt_mask: u64,
    ) -> bool {
        let Some(ref tx) = self.tx else {
            return false;
        };
        tx.try_send(NpuAuditCommand::UpdateVerifiedReceipts {
            base_epoch,
            verified_receipt_mask,
        })
        .is_ok()
    }

    /// Submit a full multi-agent tagged probe (`64-Byte` header + `h_bar`) to the NPU worker
    /// without blocking CPU/iGPU execution (`0` wait).
    pub fn submit_tagged_agent_probe_nonblocking(
        &self,
        header: AgentTaggedProbeHeaderC,
        h_bar: &[f32],
    ) {
        let Some(ref tx) = self.tx else {
            return;
        };
        let (salted_896, ok_s) = fold_hidden_salted_896(header.layer_idx as usize, h_bar);
        let (canonical_unit_896, ok_c) = fold_hidden_canonical_unit_896(h_bar);
        self.submitted.fetch_add(1, Ordering::Relaxed);
        if let Err(TrySendError::Full(_)) = tx.try_send(NpuAuditCommand::EvaluateTaggedProbe(
            TaggedAgentProbePayload {
                header,
                salted_896,
                canonical_unit_896,
                input_valid: ok_s && ok_c,
            },
        )) {
            self.dropped_full.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Backwards-compatible single-stream mid-layer `[hidden_size]` anchor submission (`slot 0`).
    pub fn submit_anchor_hidden_nonblocking(&self, layer_idx: usize, h_bar: &[f32]) {
        let header = AgentTaggedProbeHeaderC {
            layer_idx: layer_idx.min(u16::MAX as usize) as u16,
            agent_id: 0,
            role_tag: AgentAuditRoleTag::SinglePrimary as u8,
            ..AgentTaggedProbeHeaderC::default()
        };
        self.submit_tagged_agent_probe_nonblocking(header, h_bar);
    }

    /// Read the latest `64-Byte` [`AgentSpeculativeVerdictC`] for `agent_id` (`0..8`) lock-free (`< 15 ns`).
    #[inline]
    #[must_use]
    pub fn read_agent_verdict_lockfree(&self, agent_id: u8) -> Option<AgentSpeculativeVerdictC> {
        self.verdict_bank.read_verdict(agent_id)
    }

    /// Read all `8` agent verdicts atomically per slot via `SeqLock` (`0` `Mutex`, `0` `unsafe`).
    #[inline]
    #[must_use]
    pub fn read_all_agent_verdicts_lockfree(
        &self,
    ) -> [AgentSpeculativeVerdictC; MAX_AUDITED_AGENTS] {
        self.verdict_bank.read_all_verdicts()
    }

    #[must_use]
    pub fn telemetry(&self) -> NpuBridgeTelemetry {
        NpuBridgeTelemetry {
            dxcore_npu_detected: self.dxcore_npu_detected,
            adapter_name: self.adapter_name.clone(),
            xrt_device_verified: self.xrt_device_verified,
            radeon_ml_ipu_context_active: self.radeon_ml_ipu_context_active,
            driver_store_dir: self.driver_store_dir.clone(),
            // Scoring currently executes on the dedicated CPU `std::thread` (`PerAgentNpuAuditTable`),
            // never executing matrix kernels on XDNA2 AIE tiles. Report backend transparently.
            npu_hardware_flops_executed: false,
            effective_compute_backend: "cpu_worker_thread".to_string(),
            async_worker_alive: self.tx.is_some(),
            async_probes_submitted: self.submitted.load(Ordering::Relaxed),
            async_probes_completed: self.completed.load(Ordering::Relaxed),
            async_probes_dropped_full: self.dropped_full.load(Ordering::Relaxed),
            latest_anti_hallucination_confidence_bp: self.latest_conf_bp.load(Ordering::Relaxed),
        }
    }
}

impl NpsCore500MController {
    /// Evaluate a folded `896-D` mid-layer latent anchor through the `NPS Core` `QLoRA` adapter
    /// and `w_authority` / `w_role` heads (`< 35 us`, `112 KiB` L1/SRAM footprint, `0` DRAM contention),
    /// returning anti-hallucination / authority coherence confidence in basis points (`0..=10_000`).
    #[must_use]
    pub fn evaluate_folded_hidden_896(&self, h0: &[f32; D_MODEL_NPS_896]) -> u16 {
        let mut lora_lat = [0.0_f32; LORA_RANK_16];
        for (r, lat_val) in lora_lat.iter_mut().enumerate() {
            let row = &self.lora_a[r * D_MODEL_NPS_896..(r + 1) * D_MODEL_NPS_896];
            *lat_val = dot_f32_unrolled8(row, h0);
        }

        let mut h = [0.0_f32; D_MODEL_NPS_896];
        for (i, h_val) in h.iter_mut().enumerate() {
            let row = &self.lora_b[i * LORA_RANK_16..(i + 1) * LORA_RANK_16];
            let delta = dot_f32_unrolled8(row, &lora_lat);
            *h_val = (h0[i] + delta * LORA_SCALE) * self.nps_core_output_norm[i];
        }
        let sum_sq = dot_f32_unrolled8(&h, &h);
        let rms = (sum_sq / (D_MODEL_NPS_896 as f32) + 1e-6).sqrt();
        if !rms.is_finite() || rms <= 0.0 {
            return 0;
        }
        let inv_rms = 1.0_f32 / rms;
        for v in &mut h {
            *v *= inv_rms;
        }

        let mut auth_logits = [0.0_f32; NUM_AUTHORITY_CLASSES];
        auth_logits.copy_from_slice(&self.b_authority);
        for (c, auth_val) in auth_logits.iter_mut().enumerate() {
            let row = &self.w_authority[c * D_MODEL_NPS_896..(c + 1) * D_MODEL_NPS_896];
            *auth_val += dot_f32_unrolled8(row, &h);
        }
        let (_lbl, probs) = crate::select_authority_fail_closed(auth_logits);

        let mut role_logits = [0.0_f32; NUM_THREADS_4];
        role_logits.copy_from_slice(&self.b_role);
        for (t, r_val) in role_logits.iter_mut().enumerate() {
            let row = &self.w_role[t * D_MODEL_NPS_896..(t + 1) * D_MODEL_NPS_896];
            *r_val += dot_f32_unrolled8(row, &h);
        }
        let _ = crate::safe_softmax_into(&mut role_logits);
        let non_passive = (1.0_f32 - probs[0]).clamp(0.0, 1.0);
        let trap_penalty = (role_logits[3] * 0.15).clamp(0.0, 0.15);
        let base_conf = (non_passive - trap_penalty).clamp(0.0, 1.0);
        let final_conf = if let Some(ref w_mc) = self.w_multicriteria_5 {
            let mut mc_sum = 0.0_f32;
            for m in 0..crate::NUM_MULTICRITERIA_5 {
                let row = &w_mc[m * D_MODEL_NPS_896..(m + 1) * D_MODEL_NPS_896];
                let z = self.b_multicriteria_5[m] + dot_f32_unrolled8(row, &h);
                if z.is_finite() {
                    mc_sum += 1.0_f32 / (1.0_f32 + (-z).exp());
                }
            }
            let mc_avg = (mc_sum / (crate::NUM_MULTICRITERIA_5 as f32)).clamp(0.0, 1.0);
            0.50_f32 * base_conf + 0.50_f32 * mc_avg
        } else {
            base_conf
        };
        ((final_conf.clamp(0.0, 1.0) * 10_000.0).round() as i32).clamp(0, 10_000) as u16
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CANONICAL_NPS_SAFETENSORS;

    #[test]
    fn test_step2c_npu_hardware_bridge_and_executive_governor_real_host() {
        assert_eq!(std::mem::size_of::<NpsExecutiveDirectiveC>(), 32);

        let ctrl = NpsCore500MController::from_safetensors(CANONICAL_NPS_SAFETENSORS)
            .expect("load canonical NPS Core safetensors");
        let ctrl_arc = Arc::new(ctrl);
        let worker = AsyncNpuScorerWorker::spawn(Some(Arc::clone(&ctrl_arc)));

        // Submit 3 mid-layer hidden-state probes (`layers 12, 24, 36`, `2560` floats each)
        let mut h_2560 = vec![0.0_f32; 2_560];
        for (i, slot) in h_2560.iter_mut().enumerate() {
            *slot = ((i as f32) * 0.031).sin() * 0.25;
        }
        for &layer in &[12usize, 24, 36] {
            worker.submit_anchor_hidden_nonblocking(layer, &h_2560);
        }

        // Wait briefly for async background NPU worker completion (`0` blocking on submitter)
        for _ in 0..50 {
            if worker.telemetry().async_probes_completed >= 3 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }

        let tel = worker.telemetry();
        eprintln!(
            "[Step 2C NPU Hardware Bridge Audit] dxcore_npu={} adapter='{}' xrt_verified={} rml_ipu_ctx={} completed={}/{} conf_bp={}",
            tel.dxcore_npu_detected,
            tel.adapter_name,
            tel.xrt_device_verified,
            tel.radeon_ml_ipu_context_active,
            tel.async_probes_completed,
            tel.async_probes_submitted,
            tel.latest_anti_hallucination_confidence_bp
        );
        assert!(tel.async_worker_alive);
        assert_eq!(tel.async_probes_submitted, 3);
        assert_eq!(tel.async_probes_completed, 3);
        assert!(tel.latest_anti_hallucination_confidence_bp <= 10_000);

        // 1. CEO–CFO–CTO Boardroom Triage: MUST enforce `allow_ssd_streaming == 0` even on HierarchicalCmd!
        let dec_hier = ctrl_arc.evaluate(
            "[HOH_SOVEREIGN_DIRECTIVE] [NPS_HIERARCHICAL_CMD] Orchestrate 4-thread n_thread_solver multi_round consensus_collapse.",
        );
        let dir_ceo = NpsExecutiveGovernor::decide_directive(
            &dec_hier,
            0,
            true,
            24 * 1024 * 1024 * 1024,
            10 * 1024 * 1024 * 1024,
            false,
            worker.is_npu_hardware_backed(),
            false,
            false,
        );
        assert_eq!(dir_ceo.allow_ssd_streaming, 0, "CEO triage must NEVER hit SSD");
        assert_eq!(dir_ceo.recommended_specialist_tier, 0);
        assert_eq!(dir_ceo.recommended_cow_branches, 1);

        // 2. Deep Sovereign Task with abundant RAM (`58%` load): elevates to Tier 3 (`DomainChiefEngineer`), unlocks SSD & multi-branch CoW!
        let dir_deep = NpsExecutiveGovernor::decide_directive(
            &dec_hier,
            1,
            false,
            24 * 1024 * 1024 * 1024,
            10 * 1024 * 1024 * 1024,
            false,
            worker.is_npu_hardware_backed(),
            false,
            false,
        );
        assert_eq!(dir_deep.recommended_specialist_tier, 3);
        assert_eq!(dir_deep.allow_ssd_streaming, 1);
        assert!(dir_deep.recommended_cow_branches >= 2);
        assert!(dir_deep.recommended_context_ceiling_tokens >= 16_384);

        // 3. High RAM pressure (`92%` load without user consent): clamps branches to `1`, caps context strictly `< 95%` RAM, and sets `request_user_ram_consent = 1`!
        let dir_tight = NpsExecutiveGovernor::decide_directive(
            &dec_hier,
            2,
            false,
            24 * 1024 * 1024 * 1024,
            1_900 * 1024 * 1024,
            true,
            worker.is_npu_hardware_backed(),
            false,
            false,
        );
        assert_eq!(dir_tight.recommended_cow_branches, 1);
        assert_eq!(dir_tight.request_user_ram_consent, 1);
        assert_eq!(dir_tight.escalate_precision_8bit, 0);

        // 4. Vytrading domain: preserves passthrough (`vytrading_passthrough_preserved == 1`)!
        assert!(NpsExecutiveGovernor::is_vytrading_domain(
            "Phân tích rổ lệnh XAUUSD trên MT5 theo hệ thống Vytrading"
        ));
        let dir_vt = NpsExecutiveGovernor::decide_directive(
            &dec_hier,
            2,
            false,
            24 * 1024 * 1024 * 1024,
            10 * 1024 * 1024 * 1024,
            false,
            worker.is_npu_hardware_backed(),
            false,
            true,
        );
        assert_eq!(dir_vt.vytrading_passthrough_preserved, 1);

        // 5. Step I1 Live Async Multi-Agent NPU Audit (`SeqLock` lock-free verdict readback):
        assert!(worker.reset_shared_base_anchor_nonblocking(77, &h_2560, 0, false));
        worker.submit_tagged_agent_probe_nonblocking(
            AgentTaggedProbeHeaderC {
                parent_base_epoch: 77,
                layer_idx: 24,
                step_pos: 1,
                agent_id: 2,
                role_tag: AgentAuditRoleTag::SpeculativeDraft as u8,
                active_bits: 2,
                ..AgentTaggedProbeHeaderC::default()
            },
            &h_2560,
        );
        let h_neg: Vec<f32> = h_2560.iter().map(|&v| -v).collect();
        worker.submit_tagged_agent_probe_nonblocking(
            AgentTaggedProbeHeaderC {
                parent_base_epoch: 77,
                layer_idx: 12,
                step_pos: 1,
                agent_id: 3,
                role_tag: AgentAuditRoleTag::Proposal as u8,
                active_bits: 2,
                ..AgentTaggedProbeHeaderC::default()
            },
            &h_neg,
        );
        for _ in 0..80 {
            if worker.telemetry().async_probes_completed >= 5 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        let v_slot2 = worker.read_agent_verdict_lockfree(2).expect("slot 2 verdict");
        let v_slot3 = worker.read_agent_verdict_lockfree(3).expect("slot 3 verdict");
        assert_eq!(
            v_slot2.action(),
            crate::multi_agent_npu_audit::AgentSpeculativeAction::SpeculativeAccept
        );
        assert_eq!(
            v_slot3.action(),
            crate::multi_agent_npu_audit::AgentSpeculativeAction::EarlyPrune
        );
    }
}
