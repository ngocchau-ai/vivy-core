//! `cautreo-wvs` — Cautreo v3 Weight-Value Scoreboard, Hardware Scorecard & Sticky Block Prefetcher.
//!
//! - Real host probing: x86 SIMD (`AVX2`, `AVX-512F`, `FMA`), system RAM (`GlobalMemoryStatusEx`),
//!   Vulkan 1.3 adapter & device-local/UMA heap telemetry via dynamic `vulkan-1.dll` FFI, and NVMe free space.
//! - 5-tier WVS cascade: `HotFp16`, `SemiHotQ8`, `WarmQ4`, `ColdQ2`, `RareNvmeStream`.
//! - Hysteresis-protected `StickyBlockPrefetcher` to prevent thrashing under shifting workloads.

use anyhow::Context as _;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr};
use std::path::Path;

/// Six-tier Weight-Value Scoreboard residency levels for quantized/FP16 model blocks
/// (`HotFp16` -> `RareNvmeStream` -> `HibernatedOnDemand` zero-compute dormant knowledge).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum WeightTier {
    HotFp16 = 0,
    SemiHotQ8 = 1,
    WarmQ4 = 2,
    ColdQ2 = 3,
    RareNvmeStream = 4,
    HibernatedOnDemand = 5,
}

impl WeightTier {
    /// Approximate byte multiplier relative to FP16 weight storage.
    #[must_use]
    pub fn byte_multiplier(self) -> f64 {
        match self {
            Self::HotFp16 => 1.00,
            Self::SemiHotQ8 => 0.55,
            Self::WarmQ4 => 0.28,
            Self::ColdQ2 => 0.16,
            Self::RareNvmeStream | Self::HibernatedOnDemand => 0.00,
        }
    }

    #[must_use]
    pub fn is_hibernated(self) -> bool {
        matches!(self, Self::HibernatedOnDemand)
    }

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::HotFp16 => "HOT_FP16",
            Self::SemiHotQ8 => "SEMI_HOT_Q8",
            Self::WarmQ4 => "WARM_Q4",
            Self::ColdQ2 => "COLD_Q2",
            Self::RareNvmeStream => "RARE_NVME_STREAM",
            Self::HibernatedOnDemand => "HIBERNATED_ON_DEMAND",
        }
    }
}

/// Per-block importance and cost telemetry fed into `WeightValueScoreboard`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct BlockTelemetry {
    pub block_id: u32,
    pub activation_freq: f32,
    pub fisher_sensitivity: f32,
    pub byte_cost_fp16: u64,
}

impl BlockTelemetry {
    /// Value density score: `(activation_freq * fisher_sensitivity) / MiB_cost`.
    #[must_use]
    pub fn value_density(&self) -> f64 {
        if !self.activation_freq.is_finite()
            || !self.fisher_sensitivity.is_finite()
            || self.activation_freq < 0.0
            || self.fisher_sensitivity < 0.0
        {
            return 0.0;
        }
        let mib = (self.byte_cost_fp16 as f64 / (1024.0 * 1024.0)).max(1e-3);
        (f64::from(self.activation_freq) * f64::from(self.fisher_sensitivity)) / mib
    }

    /// Fail-closed Shadow Ablation gate before transitioning any dormant block into `HibernatedOnDemand`:
    /// - Never hibernate STEM-linked blocks (`Math / Coding / Science / NPS Safety`).
    /// - Reject any `NaN` or non-zero regression (`shadow_ablation_max_diff > 1e-4`).
    #[must_use]
    pub fn can_hibernate_safely(&self, stem_linked: bool, shadow_ablation_max_diff: f32) -> bool {
        if stem_linked
            || !self.activation_freq.is_finite()
            || !self.fisher_sensitivity.is_finite()
            || !shadow_ablation_max_diff.is_finite()
        {
            return false;
        }
        self.activation_freq <= 1e-5
            && self.fisher_sensitivity <= 1e-6
            && (0.0..=1e-4).contains(&shadow_ablation_max_diff)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TierAssignment {
    pub block_id: u32,
    pub tier: WeightTier,
    pub value_density: f64,
    pub resident_bytes: u64,
}

/// Allocates weight blocks across the 5 WVS tiers within host RAM/UMA budgets.
#[derive(Debug, Clone)]
pub struct WeightValueScoreboard {
    pub hot_fp16_budget_bytes: u64,
    pub total_resident_budget_bytes: u64,
}

impl WeightValueScoreboard {
    #[must_use]
    pub fn from_scorecard(hw: &HardwareScorecard) -> Self {
        let usable_ram = hw.available_ram_bytes.saturating_mul(75) / 100;
        let device_uma = if hw.vulkan.available && hw.vulkan.device_local_bytes > 0 {
            hw.vulkan.device_local_bytes.saturating_mul(80) / 100
        } else {
            usable_ram
        };
        let total_resident_budget_bytes = usable_ram.max(device_uma).max(64 * 1024 * 1024);
        let hot_fp16_budget_bytes = total_resident_budget_bytes / 4;
        Self {
            hot_fp16_budget_bytes,
            total_resident_budget_bytes,
        }
    }

    #[must_use]
    pub fn assign(&self, blocks: &[BlockTelemetry]) -> Vec<TierAssignment> {
        let mut ranked: Vec<(usize, f64, BlockTelemetry)> = blocks
            .iter()
            .enumerate()
            .map(|(i, &b)| (i, b.value_density(), b))
            .collect();
        ranked.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.2.block_id.cmp(&b.2.block_id))
        });

        let mut remaining_total = self.total_resident_budget_bytes;
        let mut remaining_hot = self.hot_fp16_budget_bytes;
        let mut out = vec![
            TierAssignment {
                block_id: 0,
                tier: WeightTier::RareNvmeStream,
                value_density: 0.0,
                resident_bytes: 0,
            };
            blocks.len()
        ];

        for (orig_idx, density, b) in ranked {
            let cost_of = |tier: WeightTier| -> u64 {
                ((b.byte_cost_fp16 as f64) * tier.byte_multiplier()).ceil() as u64
            };
            let candidates = [
                WeightTier::HotFp16,
                WeightTier::SemiHotQ8,
                WeightTier::WarmQ4,
                WeightTier::ColdQ2,
                WeightTier::RareNvmeStream,
            ];
            let mut chosen = WeightTier::RareNvmeStream;
            let mut chosen_bytes = 0u64;
            for tier in candidates {
                let c = cost_of(tier);
                if tier == WeightTier::HotFp16 {
                    if c <= remaining_hot && c <= remaining_total {
                        chosen = tier;
                        chosen_bytes = c;
                        remaining_hot -= c;
                        remaining_total -= c;
                        break;
                    }
                } else if c <= remaining_total {
                    chosen = tier;
                    chosen_bytes = c;
                    remaining_total -= c;
                    break;
                }
            }
            out[orig_idx] = TierAssignment {
                block_id: b.block_id,
                tier: chosen,
                value_density: density,
                resident_bytes: chosen_bytes,
            };
        }
        out
    }
}

/// Hysteresis-guarded prefetcher to avoid tier flip-flopping on transient spikes.
#[derive(Debug, Clone)]
pub struct StickyBlockPrefetcher {
    promote_threshold: f64,
    demote_threshold: f64,
    min_dwell_steps: u32,
    state: HashMap<u32, (WeightTier, u32)>,
}

impl StickyBlockPrefetcher {
    #[must_use]
    pub fn new(promote_threshold: f64, demote_threshold: f64, min_dwell_steps: u32) -> Self {
        Self {
            promote_threshold,
            demote_threshold: demote_threshold.min(promote_threshold),
            min_dwell_steps: min_dwell_steps.max(1),
            state: HashMap::new(),
        }
    }

    /// Observe one block's smoothed value score and decide whether its sticky tier shifts.
    pub fn observe(&mut self, block_id: u32, smoothed_score: f64) -> WeightTier {
        let entry = self
            .state
            .entry(block_id)
            .or_insert((WeightTier::WarmQ4, 0));
        entry.1 = entry.1.saturating_add(1);
        if entry.1 < self.min_dwell_steps {
            return entry.0;
        }
        if smoothed_score >= self.promote_threshold && entry.0 != WeightTier::HotFp16 {
            entry.0 = WeightTier::HotFp16;
            entry.1 = 0;
        } else if smoothed_score <= self.demote_threshold && entry.0 != WeightTier::ColdQ2 {
            entry.0 = WeightTier::ColdQ2;
            entry.1 = 0;
        }
        entry.0
    }

    /// Put a verified dormant block into `HibernatedOnDemand` (`0` active compute/RAM) without deleting weights.
    pub fn hibernate_block(&mut self, block_id: u32) -> WeightTier {
        self.state.insert(block_id, (WeightTier::HibernatedOnDemand, 0));
        WeightTier::HibernatedOnDemand
    }

    /// Instant `Wake-on-Task` bypassing dwell hysteresis when an incoming task demands a hibernated block.
    pub fn wake_on_task(&mut self, block_id: u32) -> WeightTier {
        let entry = self
            .state
            .entry(block_id)
            .or_insert((WeightTier::ColdQ2, 0));
        if entry.0 == WeightTier::HibernatedOnDemand {
            entry.0 = WeightTier::ColdQ2;
            entry.1 = 0;
        }
        entry.0
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VulkanAdapterTelemetry {
    pub available: bool,
    pub adapter_name: String,
    pub api_version_major: u32,
    pub api_version_minor: u32,
    pub device_local_bytes: u64,
    pub host_visible_bytes: u64,
}

impl Default for VulkanAdapterTelemetry {
    fn default() -> Self {
        Self {
            available: false,
            adapter_name: "unavailable".to_string(),
            api_version_major: 0,
            api_version_minor: 0,
            device_local_bytes: 0,
            host_visible_bytes: 0,
        }
    }
}

/// Real host hardware profile used by WVS and CLI diagnostics.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareScorecard {
    pub logical_cores: usize,
    pub has_avx2: bool,
    pub has_avx512f: bool,
    pub has_fma: bool,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    pub d_drive_free_bytes: u64,
    pub vulkan: VulkanAdapterTelemetry,
}

impl HardwareScorecard {
    /// Probe real CPU SIMD flags, physical RAM, `D:\` free disk space, and Vulkan UMA heaps.
    #[must_use]
    pub fn probe_host() -> Self {
        let logical_cores = std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1);

        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let (has_avx2, has_avx512f, has_fma) = (
            std::is_x86_feature_detected!("avx2"),
            std::is_x86_feature_detected!("avx512f"),
            std::is_x86_feature_detected!("fma"),
        );
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let (has_avx2, has_avx512f, has_fma) = (false, false, false);

        let (total_ram_bytes, available_ram_bytes) = probe_system_memory();
        let d_drive_free_bytes = probe_disk_free_bytes();
        let vulkan = probe_vulkan_adapter();

        Self {
            logical_cores,
            has_avx2,
            has_avx512f,
            has_fma,
            total_ram_bytes,
            available_ram_bytes,
            d_drive_free_bytes,
            vulkan,
        }
    }
}

#[cfg(windows)]
fn probe_system_memory() -> (u64, u64) {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut status = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `status.dw_length` is initialized to exact struct size per Win32 API contract.
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok != 0 {
        (status.ull_total_phys, status.ull_avail_phys)
    } else {
        (0, 0)
    }
}

#[cfg(not(windows))]
fn probe_system_memory() -> (u64, u64) {
    let Ok(txt) = std::fs::read_to_string("/proc/meminfo") else {
        return (0, 0);
    };
    let mut total = 0u64;
    let mut avail = 0u64;
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                total = kb * 1024;
            }
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                avail = kb * 1024;
            }
        }
    }
    (total, avail)
}

#[cfg(windows)]
fn probe_disk_free_bytes() -> u64 {
    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(
            lp_directory_name: *const u16,
            lp_free_bytes_available_to_caller: *mut u64,
            lp_total_number_of_bytes: *mut u64,
            lp_total_number_of_free_bytes: *mut u64,
        ) -> i32;
    }
    let path_utf16: [u16; 4] = [b'D' as u16, b':' as u16, b'\\' as u16, 0];
    let mut avail_caller = 0u64;
    let mut total = 0u64;
    let mut free = 0u64;
    // SAFETY: Valid null-terminated UTF-16 drive path and valid out-pointers.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            path_utf16.as_ptr(),
            &mut avail_caller,
            &mut total,
            &mut free,
        )
    };
    if ok != 0 {
        avail_caller
    } else {
        0
    }
}

#[cfg(not(windows))]
fn probe_disk_free_bytes() -> u64 {
    0
}

#[repr(C)]
struct VkApplicationInfo {
    s_type: u32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryType {
    property_flags: u32,
    heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryHeap {
    size: u64,
    flags: u32,
}

#[repr(C)]
struct VkPhysicalDeviceMemoryProperties {
    memory_type_count: u32,
    memory_types: [VkMemoryType; 32],
    memory_heap_count: u32,
    memory_heaps: [VkMemoryHeap; 16],
}

fn probe_vulkan_adapter() -> VulkanAdapterTelemetry {
    #[cfg(windows)]
    let lib_name = "vulkan-1.dll";
    #[cfg(not(windows))]
    let lib_name = "libvulkan.so.1";

    // SAFETY: Opening standard OS Vulkan loader if present on host.
    let Ok(lib) = (unsafe { libloading::Library::new(lib_name) }) else {
        return VulkanAdapterTelemetry::default();
    };

    type PfnCreateInstance = unsafe extern "system" fn(
        *const VkInstanceCreateInfo,
        *const c_void,
        *mut *mut c_void,
    ) -> i32;
    type PfnDestroyInstance = unsafe extern "system" fn(*mut c_void, *const c_void);
    type PfnEnumeratePhysicalDevices =
        unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> i32;
    type PfnGetPhysicalDeviceProperties = unsafe extern "system" fn(*mut c_void, *mut u8);
    type PfnGetPhysicalDeviceMemoryProperties =
        unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceMemoryProperties);

    // SAFETY: Resolving standard Vulkan 1.0 core loader entrypoints by exact C symbol name.
    unsafe {
        let Ok(vk_create_instance) = lib.get::<PfnCreateInstance>(b"vkCreateInstance\0") else {
            return VulkanAdapterTelemetry::default();
        };
        let Ok(vk_destroy_instance) = lib.get::<PfnDestroyInstance>(b"vkDestroyInstance\0") else {
            return VulkanAdapterTelemetry::default();
        };
        let Ok(vk_enum_phys) =
            lib.get::<PfnEnumeratePhysicalDevices>(b"vkEnumeratePhysicalDevices\0")
        else {
            return VulkanAdapterTelemetry::default();
        };
        let Ok(vk_get_props) =
            lib.get::<PfnGetPhysicalDeviceProperties>(b"vkGetPhysicalDeviceProperties\0")
        else {
            return VulkanAdapterTelemetry::default();
        };
        let Ok(vk_get_mem_props) = lib.get::<PfnGetPhysicalDeviceMemoryProperties>(
            b"vkGetPhysicalDeviceMemoryProperties\0",
        ) else {
            return VulkanAdapterTelemetry::default();
        };

        let app_name = b"cautreo-wvs\0";
        let mut instance: *mut c_void = std::ptr::null_mut();
        for api_ver in [(1u32 << 22) | (3u32 << 12), (1u32 << 22)] {
            let app_info = VkApplicationInfo {
                s_type: 0,
                p_next: std::ptr::null(),
                p_application_name: app_name.as_ptr().cast(),
                application_version: 1,
                p_engine_name: app_name.as_ptr().cast(),
                engine_version: 1,
                api_version: api_ver,
            };
            let create_info = VkInstanceCreateInfo {
                s_type: 1,
                p_next: std::ptr::null(),
                flags: 0,
                p_application_info: &app_info,
                enabled_layer_count: 0,
                pp_enabled_layer_names: std::ptr::null(),
                enabled_extension_count: 0,
                pp_enabled_extension_names: std::ptr::null(),
            };
            let res = vk_create_instance(&create_info, std::ptr::null(), &mut instance);
            if res == 0 && !instance.is_null() {
                break;
            }
            instance = std::ptr::null_mut();
        }
        if instance.is_null() {
            return VulkanAdapterTelemetry::default();
        }

        let mut dev_count: u32 = 0;
        let count_res = vk_enum_phys(instance, &mut dev_count, std::ptr::null_mut());
        if count_res != 0 || dev_count == 0 {
            vk_destroy_instance(instance, std::ptr::null());
            return VulkanAdapterTelemetry::default();
        }

        let mut devices = vec![std::ptr::null_mut(); dev_count as usize];
        let enum_res = vk_enum_phys(instance, &mut dev_count, devices.as_mut_ptr());
        if enum_res != 0 && enum_res != 5 {
            vk_destroy_instance(instance, std::ptr::null());
            return VulkanAdapterTelemetry::default();
        }

        let mut best = VulkanAdapterTelemetry::default();
        for &dev in devices.iter().take(dev_count as usize) {
            if dev.is_null() {
                continue;
            }
            let mut props_buf = [0u8; 1024];
            vk_get_props(dev, props_buf.as_mut_ptr());
            let api_ver = u32::from_ne_bytes([props_buf[0], props_buf[1], props_buf[2], props_buf[3]]);
            let api_major = (api_ver >> 22) & 0x7F;
            let api_minor = (api_ver >> 12) & 0x3FF;
            let name_bytes = &props_buf[20..276];
            let name = CStr::from_bytes_until_nul(name_bytes)
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_else(|_| "Vulkan Device".to_string());

            let mut mem_props = std::mem::zeroed::<VkPhysicalDeviceMemoryProperties>();
            vk_get_mem_props(dev, &mut mem_props);

            let heap_count = (mem_props.memory_heap_count as usize).min(16);
            let mut dev_local = 0u64;
            let mut host_vis = 0u64;
            for h in mem_props.memory_heaps.iter().take(heap_count) {
                if (h.flags & 0x1) != 0 {
                    dev_local = dev_local.saturating_add(h.size);
                } else {
                    host_vis = host_vis.saturating_add(h.size);
                }
            }

            if !best.available || dev_local > best.device_local_bytes {
                best = VulkanAdapterTelemetry {
                    available: true,
                    adapter_name: name,
                    api_version_major: api_major,
                    api_version_minor: api_minor,
                    device_local_bytes: dev_local,
                    host_visible_bytes: host_vis,
                };
            }
        }

        vk_destroy_instance(instance, std::ptr::null());
        best
    }
}

/// Residency tier for a 250M–1000M Deep Macro-MoE expert shard in `Vivy-1-180B`.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MacroExpertTier {
    ActiveMediumCompressed = 0,
    WarmVramQ4 = 1,
    WarmRamQ4 = 2,
    StandbySsdQ4 = 3,
    ColdSsdArchive = 4,
}

impl MacroExpertTier {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ActiveMediumCompressed => "ACTIVE_MEDIUM_COMPRESSED",
            Self::WarmVramQ4 => "WARM_VRAM_Q4",
            Self::WarmRamQ4 => "WARM_RAM_Q4",
            Self::StandbySsdQ4 => "STANDBY_SSD_Q4",
            Self::ColdSsdArchive => "COLD_SSD_ARCHIVE",
        }
    }

    #[must_use]
    pub fn is_resident(self) -> bool {
        matches!(
            self,
            Self::ActiveMediumCompressed | Self::WarmVramQ4 | Self::WarmRamQ4
        )
    }
}

/// Configuration for partitioning `Vivy-1-180B` into 250M–1000M macro-experts.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepMoE100BConfig {
    pub total_params_billions: f64,
    pub shared_backbone_billions: f64,
    pub expert_params_billions: f64,
    pub active_min_ratio: f64,
    pub active_max_ratio: f64,
    pub warm_q4_min_ratio: f64,
    pub warm_q4_max_ratio: f64,
    pub standby_ssd_ratio: f64,
    pub depth_stages: u8,
    pub medium_bytes_per_param: f64,
    pub q4_bytes_per_param: f64,
    pub cold_bytes_per_param: f64,
    #[serde(default)]
    pub offloaded_ngram_billions: f64,
    #[serde(default)]
    pub mtp_head_billions: f64,
    #[serde(default = "default_base_bits")]
    pub base_storage_bits: u8,
    #[serde(default = "default_standby_warm_bits")]
    pub standby_warm_bits: u8,
    #[serde(default = "default_active_hot_bits")]
    pub active_hot_bits: u8,
    #[serde(default = "default_warm_6bit_bytes")]
    pub warm_6bit_bytes_per_param: f64,
    #[serde(default = "default_true_flag")]
    pub nps_history_scoring_enabled: bool,
    #[serde(default = "default_true_flag")]
    pub cross_layer_lookahead_enabled: bool,
    #[serde(default)]
    pub hard_resident_cap_bytes: Option<u64>,
}

const fn default_base_bits() -> u8 {
    4
}
const fn default_standby_warm_bits() -> u8 {
    6
}
const fn default_active_hot_bits() -> u8 {
    8
}
const fn default_warm_6bit_bytes() -> f64 {
    0.8125
}
const fn default_true_flag() -> bool {
    true
}

#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TaskTier {
    /// Routine / low-entropy generation executed directly on `2-bit` base weights (`W_q2 * x`) + MTP.
    Routine2Bit = 2,
    /// Deep reasoning / math / code / VM-11 escalation executed via Split Dot-Product `(W_q2 * x) + U * (V^T * x)`.
    DeepActive8Bit = 8,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrecisionTelemetryC {
    pub active_bits: u8,
    pub task_tier: u8,
    pub _pad: [u8; 2],
    pub expert_id: u32,
    pub resident_bytes: u64,
    pub q2_vs_q8_rel_diff: f32,
    pub vm11_collision_ratio: f32,
    pub demoted_after_subtask: u32,
    pub _reserved: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertBundleTierSpec {
    pub granularity_params: String,
    #[serde(default)]
    pub cluster_count: Option<usize>,
    #[serde(default)]
    pub slice_count: Option<usize>,
    pub default_bits: u8,
    #[serde(default)]
    pub upgrade_bits: Option<u8>,
    #[serde(default)]
    pub pin_in_ram: bool,
    #[serde(default)]
    pub standby_nvme: bool,
    pub expert_ids: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertBundleProfile {
    pub bundle_id: String,
    pub owner_policy: String,
    pub hot_tier: String,
    pub tier_1_base: ExpertBundleTierSpec,
    pub tier_2_composite: ExpertBundleTierSpec,
    pub tier_3_deep: ExpertBundleTierSpec,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertBundleTiers {
    pub tier_1_base: ExpertBundleTierSpec,
    pub tier_2_composite: ExpertBundleTierSpec,
    pub tier_3_deep: ExpertBundleTierSpec,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExpertBundleEntry {
    pub bundle_id: String,
    #[serde(default)]
    pub domain_vi: String,
    pub owner_policy: String,
    pub hot_tier: String,
    #[serde(default)]
    pub total_250m_slices: usize,
    pub tiers: ExpertBundleTiers,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExpertBundleManifest {
    pub schema_version: String,
    pub bit_ladder: Vec<String>,
    pub intermediate_6bit_removed: bool,
    pub sub_640_matrix_slicing: bool,
    pub total_250m_slices: usize,
    pub total_tier1_500m_clusters: usize,
    pub estimated_tier1_pinned_ram_gb: f64,
    pub bundles: Vec<ExpertBundleEntry>,
}

impl ExpertBundleManifest {
    pub fn from_json_file(path: &Path) -> anyhow::Result<Self> {
        let raw = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read bundle profile JSON {}", path.display()))?;
        serde_json::from_str::<Self>(&raw)
            .with_context(|| format!("failed to parse ExpertBundleManifest JSON {}", path.display()))
    }

    #[must_use]
    pub fn pinned_tier1_expert_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self
            .bundles
            .iter()
            .filter(|b| b.tiers.tier_1_base.pin_in_ram)
            .flat_map(|b| b.tiers.tier_1_base.expert_ids.iter().copied())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    #[must_use]
    pub fn tier3_deep_expert_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self
            .bundles
            .iter()
            .filter(|b| b.tiers.tier_3_deep.upgrade_bits.unwrap_or(0) >= 8)
            .flat_map(|b| b.tiers.tier_3_deep.expert_ids.iter().copied())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileSnapshot {
    pub snapshot_id: u64,
    pub sha256_hex: String,
    pub manifest: ExpertBundleManifest,
}

#[derive(Debug, Clone)]
pub struct BundleProfileSnapshotStore {
    next_snapshot_id: u64,
    current: ExpertBundleManifest,
    current_sha256: String,
    history: Vec<ProfileSnapshot>,
}

impl BundleProfileSnapshotStore {
    fn compute_manifest_sha256(manifest: &ExpertBundleManifest) -> anyhow::Result<String> {
        let bytes = serde_json::to_vec(manifest).context("serialize ExpertBundleManifest")?;
        Ok(hex::encode(Sha256::digest(&bytes)))
    }

    #[must_use]
    pub fn new(initial: ExpertBundleManifest) -> Self {
        let sha = Self::compute_manifest_sha256(&initial).unwrap_or_default();
        Self {
            next_snapshot_id: 1,
            current: initial,
            current_sha256: sha,
            history: Vec::new(),
        }
    }

    #[must_use]
    pub fn current(&self) -> &ExpertBundleManifest {
        &self.current
    }

    #[must_use]
    pub fn current_sha256(&self) -> &str {
        &self.current_sha256
    }

    #[must_use]
    pub fn snapshot_count(&self) -> usize {
        self.history.len()
    }

    pub fn snapshot(&mut self) -> ProfileSnapshot {
        let snap = ProfileSnapshot {
            snapshot_id: self.next_snapshot_id,
            sha256_hex: self.current_sha256.clone(),
            manifest: self.current.clone(),
        };
        self.next_snapshot_id = self.next_snapshot_id.saturating_add(1);
        self.history.push(snap.clone());
        snap
    }

    /// Commit a reorganized candidate manifest ONLY when fail-closed safety invariants hold
    /// and `candidate_score > baseline_score` (strictly improving). Snapshots prior state first.
    pub fn try_commit_candidate(
        &mut self,
        candidate: ExpertBundleManifest,
        candidate_score: f64,
        baseline_score: f64,
    ) -> (bool, String) {
        if !candidate_score.is_finite()
            || !baseline_score.is_finite()
            || candidate_score <= baseline_score
            || candidate.bundles.is_empty()
            || !candidate.intermediate_6bit_removed
            || !candidate.estimated_tier1_pinned_ram_gb.is_finite()
        {
            return (false, self.current_sha256.clone());
        }

        let Ok(new_sha) = Self::compute_manifest_sha256(&candidate) else {
            return (false, self.current_sha256.clone());
        };

        let _ = self.snapshot();
        self.current = candidate;
        self.current_sha256 = new_sha.clone();
        (true, new_sha)
    }

    /// Atomically restore the most recent saved snapshot.
    pub fn rollback_latest(&mut self) -> Option<ProfileSnapshot> {
        let snap = self.history.pop()?;
        self.current = snap.manifest.clone();
        self.current_sha256 = snap.sha256_hex.clone();
        Some(snap)
    }
}

/// Hardware capability tier detected by Vivy's autonomous hardware advisor.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HardwareTierClass {
    /// `<= 12 GB` RAM: 4-bit Base, 4-bit Standby, 6-bit Active.
    EdgeCompact4To6Bit = 0,
    /// `16–24 GB` RAM (Default Workstation, `<= 18 GB` cap): 4-bit Base, 6-bit Standby, 8-bit Active, 500M experts.
    StandardWorkstation4To6To8Bit = 1,
    /// `32–48 GB` RAM or `>= 16 GB` discrete VRAM: 4-bit Base, 8-bit Standby, 16-bit Active unlocked.
    ProWorkstation4To8To16Bit = 2,
    /// `>= 64 GB` RAM or `>= 48 GB` VRAM: 4-bit Base, 8/12-bit Standby, 16-bit FP16 Active + expanded pool.
    UltraStudio4To12To16Bit = 3,
}

impl HardwareTierClass {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::EdgeCompact4To6Bit => "EDGE_COMPACT_4BIT_6BIT",
            Self::StandardWorkstation4To6To8Bit => "STANDARD_WORKSTATION_4BIT_6BIT_8BIT_18GB_CAP",
            Self::ProWorkstation4To8To16Bit => "PRO_WORKSTATION_4BIT_8BIT_16BIT_FP16",
            Self::UltraStudio4To12To16Bit => "ULTRA_STUDIO_4BIT_12BIT_16BIT_FP16",
        }
    }
}

/// Autonomous hardware assessment & user-facing precision proposal generated from `HardwareScorecard`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardwareAdaptiveProposal {
    pub detected_tier: HardwareTierClass,
    pub total_ram_gb: f64,
    pub available_ram_gb: f64,
    pub usable_vram_gb: f64,
    pub recommended_resident_cap_bytes: u64,
    pub recommended_resident_cap_gb: f64,
    pub expert_granularity_millions: u32,
    pub base_storage_bits: u8,
    pub standby_warm_bits: u8,
    pub active_hot_bits: u8,
    pub can_unlock_16bit_active: bool,
    pub nps_history_scorer_default: bool,
    pub cross_layer_lookahead_default: bool,
    pub simd_unpack_backend: String,
    pub decompression_gate: DecompressionGateVerdict,
    pub user_proposal_vi: String,
    pub upgrade_options_vi: Vec<String>,
    pub tuned_config: DeepMoE100BConfig,
}

/// Canonical minimum throughput floor (`12.0 tok/s`) required before `Vivy-1-180B`
/// unlocks any `2-bit -> 8-bit / 16-bit` weight decompression.
pub const MIN_DECOMPRESSION_TOK_PER_SEC_FLOOR: f64 = 12.0;

/// Verdict emitted by [`DecompressionFloorGate`] governing whether `Vivy-1-180B`
/// stays locked in **Pure `2-bit` Zero-Decompression** or unlocks `8-bit / 16-bit` residuals.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecompressionGateVerdict {
    /// Minimum required decode speed (`tok/s`) to permit decompression (`default = 12.0`).
    pub min_floor_tok_per_sec: f64,
    /// Estimated effective memory/VRAM bandwidth (`GB/s`) of the host.
    pub estimated_bandwidth_gbps: f64,
    /// Estimated sustained `tok/s` in Pure `2-bit` Zero-Decompression mode (`~2.02 GB/tok`).
    pub estimated_pure_2bit_tok_per_sec: f64,
    /// Estimated sustained `tok/s` if decompressing active weights to `8-bit` (`~6.65 GB/tok`).
    pub estimated_8bit_decompressed_tok_per_sec: f64,
    /// Estimated sustained `tok/s` if decompressing active weights to `16-bit` (`~13.98 GB/tok`).
    pub estimated_16bit_decompressed_tok_per_sec: f64,
    /// Whether ANY `2-bit -> 8-bit/16-bit` decompression is permitted on this hardware.
    pub allow_decompression: bool,
    /// Maximum active precision bits permitted while maintaining `>= min_floor_tok_per_sec` (`2`, `8`, or `16`).
    pub max_permitted_active_bits: u8,
    /// Human-readable gate status code.
    pub gate_reason: String,
}

/// Hardware-gated decompression governor enforcing the `>= 12.0 tok/s` hard floor.
///
/// Unless the host hardware (and live runtime telemetry, if observed) can sustain at least
/// `min_floor_tok_per_sec` (`12.0 tok/s`) AFTER factoring in decompressed memory traffic,
/// `Vivy-1-180B` executes strictly in **Pure `2-bit` Zero-Decompression Mode** (`max_permitted_active_bits = 2`).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct DecompressionFloorGate {
    pub min_floor_tok_per_sec: f64,
}

impl Default for DecompressionFloorGate {
    fn default() -> Self {
        Self {
            min_floor_tok_per_sec: MIN_DECOMPRESSION_TOK_PER_SEC_FLOOR,
        }
    }
}

impl DecompressionFloorGate {
    #[must_use]
    pub const fn new(min_floor_tok_per_sec: f64) -> Self {
        let floor = if min_floor_tok_per_sec.is_finite() && min_floor_tok_per_sec > 0.0 {
            min_floor_tok_per_sec
        } else {
            MIN_DECOMPRESSION_TOK_PER_SEC_FLOOR
        };
        Self {
            min_floor_tok_per_sec: floor,
        }
    }

    /// Estimate sustained memory/VRAM streaming bandwidth (`GB/s`) from [`HardwareScorecard`].
    #[must_use]
    pub fn estimate_effective_bandwidth_gbps(hw: &HardwareScorecard) -> f64 {
        if let Ok(raw) = std::env::var("VIVY_EST_BW_GBPS") {
            if let Ok(bw) = raw.trim().parse::<f64>() {
                if bw.is_finite() && bw > 1.0 {
                    return bw;
                }
            }
        }
        let name_lc = hw.vulkan.adapter_name.to_ascii_lowercase();
        let is_integrated_apu = name_lc.contains("840m")
            || name_lc.contains("780m")
            || name_lc.contains("880m")
            || name_lc.contains("890m")
            || name_lc.contains("radeon(tm) graphics")
            || name_lc.contains("intel")
            || name_lc.contains("uhd")
            || name_lc.contains("iris");

        // Discrete GPU with dedicated non-UMA GDDR6/HBM VRAM (`>= 16 GB` device-local, distinct from host RAM)
        let has_discrete_hbw_vram = hw.vulkan.available
            && !is_integrated_apu
            && hw.vulkan.device_local_bytes >= 16_000_000_000
            && (hw.vulkan.host_visible_bytes < hw.vulkan.device_local_bytes / 2
                || hw.vulkan.device_local_bytes >= 24_000_000_000 && hw.total_ram_bytes >= 48_000_000_000);

        if has_discrete_hbw_vram {
            if hw.vulkan.device_local_bytes >= 40_000_000_000 {
                520.0
            } else {
                320.0
            }
        } else if hw.total_ram_bytes >= 96_000_000_000 && hw.logical_cores >= 24 {
            // High-channel workstation / server DDR5 or Halo-class unified memory
            160.0
        } else if hw.has_avx512f {
            // Dual-channel LPDDR5x / DDR5 laptop/desktop (`~48 GB/s` sustained, matching 44.87 GB/s measured on 840M)
            48.0
        } else if hw.has_avx2 {
            34.0
        } else {
            18.0
        }
    }

    /// Evaluate static hardware capability + optional measured bandwidth & live decode `tok/s`
    /// against the `>= 12.0 tok/s` hard floor (Fail-Closed on `NaN`/sub-floor throughput).
    #[must_use]
    pub fn evaluate(
        &self,
        hw: &HardwareScorecard,
        measured_bandwidth_gbps: Option<f64>,
        measured_decode_tok_per_sec: Option<f64>,
    ) -> DecompressionGateVerdict {
        let floor = if self.min_floor_tok_per_sec.is_finite() && self.min_floor_tok_per_sec > 0.0 {
            self.min_floor_tok_per_sec
        } else {
            MIN_DECOMPRESSION_TOK_PER_SEC_FLOOR
        };

        let bw_gbps = measured_bandwidth_gbps
            .filter(|v| v.is_finite() && *v > 1.0)
            .unwrap_or_else(|| Self::estimate_effective_bandwidth_gbps(hw));

        // Active traffic per token for 6.99B active Vivy-1-180B parameters:
        // - Pure 2-bit Zero-Decompression (Q2_G32 + F16 scale/zero, resident working set): ~2.02 GB/tok
        // - 8-bit Active Decompressed: ~6.65 GB/tok
        // - 16-bit Active Decompressed: ~13.98 GB/tok
        const EFFICIENCY: f64 = 0.78;
        let est_2bit = (bw_gbps * EFFICIENCY) / 2.02;
        let est_8bit = (bw_gbps * EFFICIENCY) / 6.65;
        let est_16bit = (bw_gbps * EFFICIENCY) / 13.98;

        let total_ram_gb = hw.total_ram_bytes as f64 / 1_000_000_000.0;
        let vram_gb = if hw.vulkan.available {
            hw.vulkan.device_local_bytes as f64 / 1_000_000_000.0
        } else {
            0.0
        };
        let pool_gb = total_ram_gb.max(vram_gb);

        // Runtime closed-loop override: if live decode speed was measured and is NaN or < floor, lock immediately!
        if let Some(live_tok_s) = measured_decode_tok_per_sec {
            if !live_tok_s.is_finite() || live_tok_s < floor {
                return DecompressionGateVerdict {
                    min_floor_tok_per_sec: floor,
                    estimated_bandwidth_gbps: bw_gbps,
                    estimated_pure_2bit_tok_per_sec: est_2bit,
                    estimated_8bit_decompressed_tok_per_sec: est_8bit,
                    estimated_16bit_decompressed_tok_per_sec: est_16bit,
                    allow_decompression: false,
                    max_permitted_active_bits: 2,
                    gate_reason: format!(
                        "LOCKED_PURE_2BIT_RUNTIME_BELOW_FLOOR (live={live_tok_s:.2} tok/s < {floor:.1} tok/s)"
                    ),
                };
            }
        }

        if est_16bit >= floor && pool_gb >= 48.0 {
            DecompressionGateVerdict {
                min_floor_tok_per_sec: floor,
                estimated_bandwidth_gbps: bw_gbps,
                estimated_pure_2bit_tok_per_sec: est_2bit,
                estimated_8bit_decompressed_tok_per_sec: est_8bit,
                estimated_16bit_decompressed_tok_per_sec: est_16bit,
                allow_decompression: true,
                max_permitted_active_bits: 16,
                gate_reason: format!(
                    "UNLOCKED_16BIT_ABOVE_FLOOR (est_16bit={est_16bit:.1} tok/s >= {floor:.1} tok/s)"
                ),
            }
        } else if est_8bit >= floor && pool_gb >= 28.0 {
            DecompressionGateVerdict {
                min_floor_tok_per_sec: floor,
                estimated_bandwidth_gbps: bw_gbps,
                estimated_pure_2bit_tok_per_sec: est_2bit,
                estimated_8bit_decompressed_tok_per_sec: est_8bit,
                estimated_16bit_decompressed_tok_per_sec: est_16bit,
                allow_decompression: true,
                max_permitted_active_bits: 8,
                gate_reason: format!(
                    "UNLOCKED_8BIT_ABOVE_FLOOR (est_8bit={est_8bit:.1} tok/s >= {floor:.1} tok/s)"
                ),
            }
        } else {
            DecompressionGateVerdict {
                min_floor_tok_per_sec: floor,
                estimated_bandwidth_gbps: bw_gbps,
                estimated_pure_2bit_tok_per_sec: est_2bit,
                estimated_8bit_decompressed_tok_per_sec: est_8bit,
                estimated_16bit_decompressed_tok_per_sec: est_16bit,
                allow_decompression: false,
                max_permitted_active_bits: 2,
                gate_reason: format!(
                    "LOCKED_PURE_2BIT_NO_DECOMPRESS (est_8bit={est_8bit:.1} tok/s < {floor:.1} tok/s floor; est_pure_2bit={est_2bit:.1} tok/s)"
                ),
            }
        }
    }
}

/// Maximum elastic host RAM utilization ceiling (`95%`) before requiring load shedding or user-approved reclamation.
pub const MAX_ELASTIC_RAM_UTILIZATION_PCT: u64 = 95;

/// Role-differentiated NVMe SSD streaming policy:
/// - `BoardroomTriageRamOnly`: CEO–CFO–CTO preliminary planning & fast interactive dialogue (`0` SSD reads, `100%` RAM).
/// - `SpecialistExecutionSsdUnlocked`: Track Engineer (`1` cluster) & Domain Chief Engineer (`N` clusters) unlock full
///   `24,576`-expert SSD streaming and precision escalation to maximize quality within hardware physics.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RoleSsdStreamingPolicy {
    BoardroomTriageRamOnly = 0,
    SpecialistExecutionSsdUnlocked = 1,
}

/// Physical-ceiling speed & elastic `<= 95%` RAM profile derived directly from live workstation hardware.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkstationPhysicalCeilingProfile {
    pub elastic_ram_ceiling_bytes: u64,
    pub current_ram_load_pct: u32,
    pub needs_user_consent_reclamation: bool,
    pub physical_peak_pure_2bit_tok_per_sec: f64,
    pub physical_peak_4bit_backbone_tok_per_sec: f64,
    pub physical_peak_8bit_tok_per_sec: f64,
    pub ssd_policy_for_role: RoleSsdStreamingPolicy,
}

impl WorkstationPhysicalCeilingProfile {
    #[must_use]
    pub fn evaluate_for_role(
        hw: &HardwareScorecard,
        is_boardroom_triage: bool,
        measured_bw_gbps: Option<f64>,
    ) -> Self {
        let total = hw.total_ram_bytes.max(1);
        let used = total.saturating_sub(hw.available_ram_bytes);
        let load_pct = ((used.saturating_mul(100)) / total).min(100) as u32;
        let elastic_cap = (hw.total_ram_bytes.saturating_mul(MAX_ELASTIC_RAM_UTILIZATION_PCT)) / 100;
        let bw = measured_bw_gbps
            .filter(|v| v.is_finite() && *v > 1.0)
            .unwrap_or_else(|| DecompressionFloorGate::estimate_effective_bandwidth_gbps(hw));
        const EFF: f64 = 0.82;
        let peak_2bit = (bw * EFF) / 1.77;
        let peak_4bit_bb = (bw * EFF) / 2.67;
        let peak_8bit = (bw * EFF) / 6.65;
        let policy = if is_boardroom_triage {
            RoleSsdStreamingPolicy::BoardroomTriageRamOnly
        } else {
            RoleSsdStreamingPolicy::SpecialistExecutionSsdUnlocked
        };
        Self {
            elastic_ram_ceiling_bytes: elastic_cap,
            current_ram_load_pct: load_pct,
            needs_user_consent_reclamation: load_pct >= 88
                || (!is_boardroom_triage && hw.available_ram_bytes < 2_500_000_000),
            physical_peak_pure_2bit_tok_per_sec: peak_2bit,
            physical_peak_4bit_backbone_tok_per_sec: peak_4bit_bb,
            physical_peak_8bit_tok_per_sec: peak_8bit,
            ssd_policy_for_role: policy,
        }
    }
}

/// 16-feature LLM usage-history record for one `500M` macro-expert, scored by the NPS neural core.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ExpertUsageHistoryRecord {
    pub expert_id: u32,
    pub depth_stage: u8,
    pub params_billions: f64,
    pub short_window_hits_8: u32,
    pub mid_window_hits_64: u32,
    pub long_window_hits_512: u32,
    pub total_tokens_observed: u32,
    pub router_affinity_ema: f32,
    pub output_l2_contribution_ema: f32,
    pub q6_to_q8_residual_gain: f32,
    pub fisher_importance: f32,
    pub cross_layer_transition_prob: f32,
    pub recency_decay: f32,
}

impl ExpertUsageHistoryRecord {
    /// Extract deterministic L2-normalized 16-D feature vector for NPS neural scoring.
    #[must_use]
    pub fn extract_nps_16d_features(&self) -> [f32; 16] {
        let clean = |v: f32| if v.is_finite() && v >= 0.0 { v } else { 0.0 };
        let tot = (self.total_tokens_observed.max(1)) as f32;
        let f_short = (self.short_window_hits_8 as f32 / 8.0).clamp(0.0, 1.0);
        let f_mid = (self.mid_window_hits_64 as f32 / 64.0).clamp(0.0, 1.0);
        let f_long = (self.long_window_hits_512 as f32 / 512.0).clamp(0.0, 1.0);
        let f_lifetime = (self.long_window_hits_512 as f32 / tot).clamp(0.0, 1.0);
        let aff = clean(self.router_affinity_ema).clamp(0.0, 1.0);
        let l2 = clean(self.output_l2_contribution_ema).clamp(0.0, 1.0);
        let res_gain = clean(self.q6_to_q8_residual_gain).clamp(0.0, 1.0);
        let fisher = clean(self.fisher_importance).clamp(0.0, 1.0);
        let markov = clean(self.cross_layer_transition_prob).clamp(0.0, 1.0);
        let recency = clean(self.recency_decay).clamp(0.0, 1.0);
        let burst_ratio = (f_short / (f_long + 0.05)).clamp(0.0, 1.0);
        let momentum = (f_short - f_mid).max(0.0);
        let stage_norm = (f32::from(self.depth_stage) / 4.0).clamp(0.0, 1.0);

        [
            f_short,
            f_mid,
            f_long,
            f_lifetime,
            aff,
            l2,
            res_gain,
            fisher,
            markov,
            recency,
            burst_ratio,
            momentum,
            aff * fisher,
            markov * f_short,
            res_gain * l2,
            1.0 - 0.15 * stage_norm,
        ]
    }

    /// Neural NPS 2-layer scoring (`16 -> 8 -> 3` authority/tier logits: `[Cold4Bit, Standby6Bit, ActiveHot8Or16Bit]`).
    #[must_use]
    pub fn nps_neural_score(&self) -> (f64, [f32; 3]) {
        let feat = self.extract_nps_16d_features();
        // Deterministic NPS-calibrated scoring weights favoring recent burst, Markov lookahead, affinity & Fisher sensitivity.
        const W_HOT: [f32; 16] = [
            0.92, 0.65, 0.40, 0.35, 0.88, 0.72, 0.68, 0.80, 0.85, 0.78, 0.74, 0.62, 0.84, 0.89,
            0.70, 0.20,
        ];
        const W_STANDBY6: [f32; 16] = [
            0.40, 0.72, 0.68, 0.60, 0.50, 0.45, 0.62, 0.58, 0.75, 0.52, 0.38, 0.30, 0.50, 0.55,
            0.50, 0.35,
        ];
        const W_COLD4: [f32; 16] = [
            -0.65, -0.55, -0.40, -0.35, -0.70, -0.60, -0.55, -0.65, -0.72, -0.68, -0.50, -0.45,
            -0.60, -0.70, -0.55, 1.25,
        ];

        let mut l_hot = -1.65_f32;
        let mut l_warm6 = -0.85_f32;
        let mut l_cold4 = 1.45_f32;
        for i in 0..16 {
            let h = (feat[i] * 1.35).tanh();
            l_hot += h * W_HOT[i];
            l_warm6 += h * W_STANDBY6[i];
            l_cold4 += h * W_COLD4[i];
        }
        let max_l = l_hot.max(l_warm6).max(l_cold4);
        let e_cold = (l_cold4 - max_l).exp();
        let e_warm = (l_warm6 - max_l).exp();
        let e_hot = (l_hot - max_l).exp();
        let sum = (e_cold + e_warm + e_hot).max(1e-9);
        let probs = [e_cold / sum, e_warm / sum, e_hot / sum];
        let priority = f64::from(probs[2]) * 0.80 + f64::from(probs[1]) * 0.20;
        (priority.clamp(0.0, 1.0), probs)
    }

    #[must_use]
    pub fn to_telemetry(&self) -> MacroExpertTelemetry {
        let (nps_score, _) = self.nps_neural_score();
        MacroExpertTelemetry {
            expert_id: self.expert_id,
            depth_stage: self.depth_stage,
            params_billions: self.params_billions,
            router_affinity: (nps_score as f32).clamp(0.0, 1.0),
            fisher_importance: self.fisher_importance.clamp(0.0, 1.0),
            recency_score: self.recency_decay.clamp(0.0, 1.0),
        }
    }
}

/// Generalized alias for Deep MoE models at >=100B scale (no 100B hardcoding).
pub type DeepMoEConfig = DeepMoE100BConfig;

impl DeepMoE100BConfig {
    #[must_use]
    pub fn default_100b() -> Self {
        Self {
            total_params_billions: 100.0,
            shared_backbone_billions: 1.0,
            expert_params_billions: 0.75,
            active_min_ratio: 0.03,
            active_max_ratio: 0.05,
            warm_q4_min_ratio: 0.08,
            warm_q4_max_ratio: 0.15,
            standby_ssd_ratio: 0.15,
            depth_stages: 4,
            medium_bytes_per_param: 0.85,
            q4_bytes_per_param: 0.5625,
            cold_bytes_per_param: 0.32,
            offloaded_ngram_billions: 0.0,
            mtp_head_billions: 0.0,
            base_storage_bits: 4,
            standby_warm_bits: 6,
            active_hot_bits: 8,
            warm_6bit_bytes_per_param: 0.8125,
            nps_history_scoring_enabled: true,
            cross_layer_lookahead_enabled: true,
            hard_resident_cap_bytes: None,
        }
    }

    /// Sovereign `Vivy-1-180B` 4-bit progressive preset (180B total = 125B core MoE + 51B PLE N-gram + 4B MTP).
    ///
    /// Defaults to workstation-optimized `500M` per-expert granularity,
    /// `4-bit` base -> `6-bit` standby/warm -> `8-bit` active hot weights, NPS usage-history scoring,
    /// and a `<= 18.00 GB` default resident memory cap for 24 GB RAM systems.
    #[must_use]
    pub fn default_vivy1_180b_4bit() -> Self {
        Self {
            total_params_billions: 125.0,
            shared_backbone_billions: 2.50,
            expert_params_billions: 0.50,
            active_min_ratio: 0.03,
            active_max_ratio: 0.05,
            warm_q4_min_ratio: 0.08,
            warm_q4_max_ratio: 0.15,
            standby_ssd_ratio: 0.15,
            depth_stages: 4,
            medium_bytes_per_param: 0.85,
            q4_bytes_per_param: 0.5625,
            cold_bytes_per_param: 0.32,
            offloaded_ngram_billions: 51.0,
            mtp_head_billions: 4.0,
            base_storage_bits: 4,
            standby_warm_bits: 6,
            active_hot_bits: 8,
            warm_6bit_bytes_per_param: 0.8125,
            nps_history_scoring_enabled: true,
            cross_layer_lookahead_enabled: true,
            hard_resident_cap_bytes: Some(18_000_000_000),
        }
    }

    /// Core-only `Vivy-1-180B` compact MoE placement preset (without offloaded PLE/MTP tables).
    #[must_use]
    pub fn default_vivy1_180b_compact() -> Self {
        Self {
            total_params_billions: 122.0,
            shared_backbone_billions: 2.0,
            expert_params_billions: 0.50,
            active_min_ratio: 0.03,
            active_max_ratio: 0.05,
            warm_q4_min_ratio: 0.08,
            warm_q4_max_ratio: 0.15,
            standby_ssd_ratio: 0.15,
            depth_stages: 4,
            medium_bytes_per_param: 0.85,
            q4_bytes_per_param: 0.5625,
            cold_bytes_per_param: 0.32,
            offloaded_ngram_billions: 0.0,
            mtp_head_billions: 0.0,
            base_storage_bits: 4,
            standby_warm_bits: 6,
            active_hot_bits: 8,
            warm_6bit_bytes_per_param: 0.8125,
            nps_history_scoring_enabled: true,
            cross_layer_lookahead_enabled: true,
            hard_resident_cap_bytes: Some(18_000_000_000),
        }
    }

    /// Canonical `Vivy-1-180B` 2-bit Adaptive Workstation preset:
    /// `2-bit Base (packed_q2)` on SSD + `8-bit DeepActive` via Split Dot-Product (`res_q8`) with `250M`
    /// unit slices (`490` total slices grouped into `500M` RAM-pinned / `250M` NVMe standby Task Pods).
    #[must_use]
    pub fn default_vivy1_180b_2bit_workstation() -> Self {
        Self {
            total_params_billions: 125.0,
            shared_backbone_billions: 2.50,
            expert_params_billions: 0.25,
            active_min_ratio: 0.03,
            active_max_ratio: 0.05,
            warm_q4_min_ratio: 0.08,
            warm_q4_max_ratio: 0.15,
            standby_ssd_ratio: 0.15,
            depth_stages: 4,
            medium_bytes_per_param: 0.85,
            q4_bytes_per_param: 0.375,
            cold_bytes_per_param: 0.32,
            offloaded_ngram_billions: 51.0,
            mtp_head_billions: 4.0,
            base_storage_bits: 2,
            standby_warm_bits: 2,
            active_hot_bits: 8,
            warm_6bit_bytes_per_param: 0.375,
            nps_history_scoring_enabled: true,
            cross_layer_lookahead_enabled: true,
            hard_resident_cap_bytes: Some(18_000_000_000),
        }
    }

    /// General constructor for arbitrary >=100B model scales without hardcoding 100B.
    #[must_use]
    pub fn from_total_billions(total_params_billions: f64, expert_params_billions: f64) -> Self {
        let shared = (total_params_billions * 0.01).clamp(1.0, 4.0);
        Self {
            total_params_billions,
            shared_backbone_billions: shared,
            expert_params_billions,
            active_min_ratio: 0.03,
            active_max_ratio: 0.05,
            warm_q4_min_ratio: 0.08,
            warm_q4_max_ratio: 0.15,
            standby_ssd_ratio: 0.15,
            depth_stages: 4,
            medium_bytes_per_param: 0.85,
            q4_bytes_per_param: 0.5625,
            cold_bytes_per_param: 0.32,
            offloaded_ngram_billions: 0.0,
            mtp_head_billions: 0.0,
            base_storage_bits: 4,
            standby_warm_bits: 6,
            active_hot_bits: 8,
            warm_6bit_bytes_per_param: 0.8125,
            nps_history_scoring_enabled: true,
            cross_layer_lookahead_enabled: true,
            hard_resident_cap_bytes: None,
        }
    }

    #[must_use]
    pub fn total_with_offload_billions(&self) -> f64 {
        self.total_params_billions + self.offloaded_ngram_billions + self.mtp_head_billions
    }

    pub fn validate(&self) -> Result<(), String> {
        let numeric = [
            self.total_params_billions,
            self.shared_backbone_billions,
            self.expert_params_billions,
            self.active_min_ratio,
            self.active_max_ratio,
            self.warm_q4_min_ratio,
            self.warm_q4_max_ratio,
            self.standby_ssd_ratio,
            self.medium_bytes_per_param,
            self.q4_bytes_per_param,
            self.warm_6bit_bytes_per_param,
            self.cold_bytes_per_param,
            self.offloaded_ngram_billions,
            self.mtp_head_billions,
        ];
        if numeric.iter().any(|v| !v.is_finite()) {
            return Err("DeepMoEConfig contains non-finite numeric parameters".to_string());
        }
        if !matches!(self.base_storage_bits, 2 | 4) {
            return Err(format!(
                "base_storage_bits must be 2 or 4, got {}",
                self.base_storage_bits
            ));
        }
        if !matches!(self.standby_warm_bits, 2 | 4 | 6 | 8 | 12) {
            return Err(format!(
                "standby_warm_bits must be one of {{2, 4, 6, 8, 12}}, got {}",
                self.standby_warm_bits
            ));
        }
        if !matches!(self.active_hot_bits, 2 | 6 | 8 | 16) {
            return Err(format!(
                "active_hot_bits must be one of {{2, 6, 8, 16}}, got {}",
                self.active_hot_bits
            ));
        }
        if self.warm_6bit_bytes_per_param <= 0.0 {
            return Err("warm_6bit_bytes_per_param must be > 0.0".to_string());
        }
        if self.offloaded_ngram_billions < 0.0 || self.mtp_head_billions < 0.0 {
            return Err("offloaded_ngram_billions and mtp_head_billions must be >= 0.0".to_string());
        }
        if self.total_params_billions < 10.0 {
            return Err(format!(
                "total_params_billions must be >= 10.0, got {}",
                self.total_params_billions
            ));
        }
        if !(0.25..=1.0).contains(&self.expert_params_billions) {
            return Err(format!(
                "expert_params_billions must be within [0.25, 1.0], got {}",
                self.expert_params_billions
            ));
        }
        if self.shared_backbone_billions <= 0.0
            || self.shared_backbone_billions >= self.total_params_billions
        {
            return Err(format!(
                "shared_backbone_billions ({}) must be in (0, total_params_billions)",
                self.shared_backbone_billions
            ));
        }
        if self.active_min_ratio < 0.03
            || self.active_max_ratio > 0.05
            || self.active_min_ratio > self.active_max_ratio
        {
            return Err("active ratios must stay within [0.03, 0.05]".to_string());
        }
        if self.warm_q4_min_ratio < 0.08
            || self.warm_q4_max_ratio > 0.15
            || self.warm_q4_min_ratio > self.warm_q4_max_ratio
        {
            return Err("warm Q4 ratios must stay within [0.08, 0.15]".to_string());
        }
        if self.standby_ssd_ratio <= 0.0 || self.standby_ssd_ratio > 0.25 {
            return Err(format!(
                "standby_ssd_ratio must be in (0.0, 0.25], got {}",
                self.standby_ssd_ratio
            ));
        }
        if self.depth_stages == 0 {
            return Err("depth_stages must be >= 1".to_string());
        }
        Ok(())
    }

    #[must_use]
    pub fn num_experts(&self) -> usize {
        if self.expert_params_billions <= 0.0 {
            return 0;
        }
        (((self.total_params_billions - self.shared_backbone_billions).max(0.0))
            / self.expert_params_billions)
            .round() as usize
    }
}

/// Telemetry for one 250M–1000M Deep Macro-MoE expert shard.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MacroExpertTelemetry {
    pub expert_id: u32,
    pub depth_stage: u8,
    pub params_billions: f64,
    pub router_affinity: f32,
    pub fisher_importance: f32,
    pub recency_score: f32,
}

impl MacroExpertTelemetry {
    #[must_use]
    pub fn priority_score(&self) -> f64 {
        let sanitize = |v: f32| -> f64 {
            if !v.is_finite() || v < 0.0 {
                0.0
            } else {
                f64::from(v)
            }
        };
        0.55 * sanitize(self.router_affinity)
            + 0.30 * sanitize(self.fisher_importance)
            + 0.15 * sanitize(self.recency_score)
    }
}

/// Placement result for a single macro-expert shard across VRAM, RAM, and NVMe SSD.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MacroExpertPlacement {
    pub expert_id: u32,
    pub depth_stage: u8,
    pub tier: MacroExpertTier,
    pub params_billions: f64,
    pub resident_vram_bytes: u64,
    pub resident_ram_bytes: u64,
    pub disk_footprint_bytes: u64,
    pub priority_score: f64,
}

/// Full placement plan & hardware fit verification for a >=100B Deep Macro-MoE graph.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeepMoE100BPlanReceipt {
    pub config: DeepMoE100BConfig,
    pub total_with_offload_billions: f64,
    pub total_experts: usize,
    pub active_experts_count: usize,
    pub warm_vram_experts_count: usize,
    pub warm_ram_experts_count: usize,
    pub standby_ssd_experts_count: usize,
    pub cold_ssd_experts_count: usize,
    pub active_total_param_ratio: f64,
    pub active_ratio_of_full_model: f64,
    pub active_expert_ratio: f64,
    pub warm_q4_param_ratio: f64,
    pub standby_ssd_param_ratio: f64,
    pub shared_backbone_bytes: u64,
    pub active_resident_bytes: u64,
    pub warm_vram_bytes: u64,
    pub warm_ram_bytes: u64,
    pub total_resident_vram_ram_bytes: u64,
    pub standby_ssd_bytes: u64,
    pub cold_ssd_bytes: u64,
    pub offloaded_ngram_ssd_bytes: u64,
    pub total_disk_bytes: u64,
    pub combined_memory_budget_bytes: u64,
    pub disk_budget_bytes: u64,
    pub fits_host_memory: bool,
    pub fits_host_disk: bool,
    pub meets_target_ratios: bool,
    pub memory_shortfall_bytes: u64,
    pub lookahead_prefetch_queue: Vec<u32>,
    pub placements: Vec<MacroExpertPlacement>,
}

fn billions_to_bytes(billions: f64, bytes_per_param: f64) -> u64 {
    if !billions.is_finite() || !bytes_per_param.is_finite() || billions <= 0.0 || bytes_per_param <= 0.0 {
        return 0;
    }
    (billions * 1_000_000_000.0 * bytes_per_param).ceil() as u64
}

/// Coordinates 3–5% active medium-compressed, 8–15% warm 4-bit VRAM/RAM, and 15% SSD standby tiers.
#[derive(Debug, Clone)]
pub struct DeepMoE100BGovernor {
    pub config: DeepMoE100BConfig,
    pub vram_budget_bytes: u64,
    pub ram_budget_bytes: u64,
    pub combined_memory_budget_bytes: u64,
    pub disk_budget_bytes: u64,
}

/// Generalized alias for Deep MoE placement governor (>=100B scales).
pub type DeepMoEGovernor = DeepMoE100BGovernor;

impl DeepMoE100BGovernor {
    pub fn from_scorecard(config: DeepMoE100BConfig, hw: &HardwareScorecard) -> Result<Self, String> {
        config.validate()?;
        let usable_ram = hw.available_ram_bytes.saturating_mul(80) / 100;
        let usable_vram = if hw.vulkan.available && hw.vulkan.device_local_bytes > 0 {
            hw.vulkan.device_local_bytes.saturating_mul(80) / 100
        } else {
            0
        };
        // On UMA/APU devices, VRAM and System RAM share physical DRAM; never double-count.
        let raw_combined = usable_ram.max(usable_vram);
        let combined_memory_budget_bytes = match config.hard_resident_cap_bytes {
            Some(cap) if cap > 0 => raw_combined.min(cap),
            _ => raw_combined,
        };
        let disk_budget_bytes = hw.d_drive_free_bytes.saturating_mul(85) / 100;

        Ok(Self {
            config,
            vram_budget_bytes: usable_vram.min(combined_memory_budget_bytes),
            ram_budget_bytes: usable_ram.min(combined_memory_budget_bytes),
            combined_memory_budget_bytes,
            disk_budget_bytes,
        })
    }

    /// Autonomous hardware probe & tier advisor: detects device capability from `HardwareScorecard`
    /// and recommends the optimal bit-ladder (`4->6->8 bit` on 24GB RAM, or `4->8->16 bit FP16` on superior machines).
    #[must_use]
    pub fn recommend_for_hardware(
        base_config: &DeepMoE100BConfig,
        hw: &HardwareScorecard,
    ) -> HardwareAdaptiveProposal {
        let total_ram_gb = hw.total_ram_bytes as f64 / 1_000_000_000.0;
        let avail_ram_gb = hw.available_ram_bytes as f64 / 1_000_000_000.0;
        let vram_gb = if hw.vulkan.available {
            hw.vulkan.device_local_bytes as f64 / 1_000_000_000.0
        } else {
            0.0
        };
        let effective_pool_gb = avail_ram_gb.max(total_ram_gb * 0.78).max(vram_gb);

        let simd_unpack_backend = if hw.has_avx512f && hw.vulkan.available {
            format!("AVX-512F + Vulkan {}.{} ({})", hw.vulkan.api_version_major, hw.vulkan.api_version_minor, hw.vulkan.adapter_name)
        } else if hw.has_avx2 && hw.vulkan.available {
            format!("AVX2 + FMA + Vulkan {}.{} ({})", hw.vulkan.api_version_major, hw.vulkan.api_version_minor, hw.vulkan.adapter_name)
        } else if hw.has_avx2 {
            "AVX2 + FMA Register-Fused Unpack".to_string()
        } else {
            "Scalar / Portable SIMD Unpack".to_string()
        };

        let mut tuned = base_config.clone();
        tuned.expert_params_billions = 0.50;
        tuned.base_storage_bits = 4;
        tuned.nps_history_scoring_enabled = true;
        tuned.cross_layer_lookahead_enabled = true;

        let (detected_tier, cap_bytes, can_unlock_16bit, proposal_vi, upgrades_vi) =
            if effective_pool_gb >= 52.0 || vram_gb >= 40.0 {
                tuned.standby_warm_bits = 8;
                tuned.active_hot_bits = 16;
                tuned.medium_bytes_per_param = 2.00; // Full 16-bit (FP16/BF16) active hot reconstruction
                tuned.warm_6bit_bytes_per_param = 1.00; // 8-bit standby/warm
                let cap = ((effective_pool_gb * 0.80) * 1_000_000_000.0) as u64;
                tuned.hard_resident_cap_bytes = Some(cap);
                (
                    HardwareTierClass::UltraStudio4To12To16Bit,
                    cap,
                    true,
                    format!(
                        "Phát hiện cấu hình vượt trội ({total_ram_gb:.1} GB RAM / {vram_gb:.1} GB VRAM, {simd_unpack_backend}): \
                         Vivy đề xuất mở khóa trọng số kích hoạt (Active 3-5%) lên 16-bit (FP16/BF16) và nâng tầng chờ (Warm/Standby 8-15%) lên 8-bit từ bộ gốc 4-bit để đạt độ chính xác tối đa."
                    ),
                    vec![
                        "Chế độ Đề xuất (Ultra 16-bit Active / 8-bit Standby): Mở nén Active lên 16-bit FP16, giữ tốc độ phản hồi tức thì.".to_string(),
                        "Chế độ Tiết kiệm RAM (8-bit Active / 6-bit Standby, khóa trần 18 GB): Dùng khi muốn chạy song song nhiều tác vụ nặng khác.".to_string(),
                    ],
                )
            } else if effective_pool_gb >= 28.0 || vram_gb >= 22.0 {
                tuned.standby_warm_bits = 8;
                tuned.active_hot_bits = 16;
                tuned.medium_bytes_per_param = 1.65; // Hybrid 16-bit FP16 active experts + 8-bit backbone
                tuned.warm_6bit_bytes_per_param = 0.85;
                let cap = ((effective_pool_gb * 0.78) * 1_000_000_000.0) as u64;
                tuned.hard_resident_cap_bytes = Some(cap);
                (
                    HardwareTierClass::ProWorkstation4To8To16Bit,
                    cap,
                    true,
                    format!(
                        "Phát hiện máy trạm cao cấp ({total_ram_gb:.1} GB RAM / {vram_gb:.1} GB VRAM, {simd_unpack_backend}): \
                         Từ bản Vivy gốc 4-bit, hệ thống đề xuất nâng trọng số kích hoạt (Active) lên 16-bit (FP16) và tầng chờ giải nén lên 8-bit."
                    ),
                    vec![
                        "Chế độ Đề xuất (Pro 16-bit Active / 8-bit Standby): Tận dụng RAM/VRAM dư để giải nén chuyên gia đang chạy lên 16-bit.".to_string(),
                        "Chế độ Chuẩn Máy Trạm (8-bit Active / 6-bit Standby, trần 18 GB): Giữ mức tiêu thụ RAM dưới 18 GB.".to_string(),
                    ],
                )
            } else if effective_pool_gb >= 14.0 {
                tuned.standby_warm_bits = 6;
                tuned.active_hot_bits = 8;
                tuned.medium_bytes_per_param = 0.85;
                tuned.warm_6bit_bytes_per_param = 0.8125;
                let cap = 18_000_000_000u64;
                tuned.hard_resident_cap_bytes = Some(cap);
                (
                    HardwareTierClass::StandardWorkstation4To6To8Bit,
                    cap,
                    false,
                    format!(
                        "Phát hiện máy trạm tiêu chuẩn ({total_ram_gb:.1} GB RAM / {avail_ram_gb:.1} GB khả dụng, {simd_unpack_backend}): \
                         Vivy tự động thiết lập mặc định toàn bộ nền 4-bit, chuyên gia chờ giải nén 6-bit, chuyên gia kích hoạt chạy ở 8-bit, chia mịn 500M/chuyên gia + lõi NPS chấm điểm lịch sử dưới trần cứng 18.0 GB RAM."
                    ),
                    vec![
                        "Chế độ Mặc định Chuẩn (4-bit Base -> 6-bit Standby -> 8-bit Active, 500M/expert, <= 18 GB RAM): Cân bằng tối ưu tốc độ và độ mượt.".to_string(),
                        "Chế độ Mở khóa 16-bit Active Chọn lọc (Selective 16-bit Top-2 Active): Nâng 2 chuyên gia nóng nhất lên 16-bit và giảm bộ đệm Warm xuống 10% để vẫn nằm trong 18 GB RAM.".to_string(),
                    ],
                )
            } else {
                tuned.standby_warm_bits = 4;
                tuned.active_hot_bits = 6;
                tuned.medium_bytes_per_param = 0.72;
                tuned.warm_6bit_bytes_per_param = 0.5625;
                let cap = 8_500_000_000u64;
                tuned.hard_resident_cap_bytes = Some(cap);
                (
                    HardwareTierClass::EdgeCompact4To6Bit,
                    cap,
                    false,
                    format!(
                        "Phát hiện thiết bị RAM giới hạn ({total_ram_gb:.1} GB RAM): \
                         Vivy đề xuất giữ nền và tầng chờ ở 4-bit, chỉ nâng chuyên gia kích hoạt lên 6-bit để chạy mượt không tràn bộ nhớ."
                    ),
                    vec![
                        "Chế độ Đề xuất (4-bit Base/Standby -> 6-bit Active): An toàn tuyệt đối cho thiết bị <= 12 GB RAM.".to_string(),
                    ],
                )
            };

        let decompression_gate = DecompressionFloorGate::default().evaluate(hw, None, None);

        HardwareAdaptiveProposal {
            detected_tier,
            total_ram_gb,
            available_ram_gb: avail_ram_gb,
            usable_vram_gb: vram_gb,
            recommended_resident_cap_bytes: cap_bytes,
            recommended_resident_cap_gb: cap_bytes as f64 / 1_000_000_000.0,
            expert_granularity_millions: (tuned.expert_params_billions * 1000.0).round() as u32,
            base_storage_bits: tuned.base_storage_bits,
            standby_warm_bits: tuned.standby_warm_bits,
            active_hot_bits: tuned.active_hot_bits,
            can_unlock_16bit_active: can_unlock_16bit,
            nps_history_scorer_default: tuned.nps_history_scoring_enabled,
            cross_layer_lookahead_default: tuned.cross_layer_lookahead_enabled,
            simd_unpack_backend,
            decompression_gate,
            user_proposal_vi: proposal_vi,
            upgrade_options_vi: upgrades_vi,
            tuned_config: tuned,
        }
    }

    /// Synthesize default `500M` expert telemetry scored by the NPS usage-history neural scorer.
    #[must_use]
    pub fn synthesize_nps_history_records(config: &DeepMoE100BConfig) -> Vec<ExpertUsageHistoryRecord> {
        let count = config.num_experts();
        let stages = config.depth_stages.max(1);
        (0..count)
            .map(|idx| {
                let rank = idx as f32 / (count.max(1) as f32);
                let stage = (idx % stages as usize) as u8;
                let short_hits = ((1.0 - rank) * 7.0).round() as u32;
                let mid_hits = ((1.0 - 0.85 * rank) * 48.0).round() as u32;
                let long_hits = ((1.0 - 0.75 * rank) * 360.0).round() as u32;
                ExpertUsageHistoryRecord {
                    expert_id: idx as u32,
                    depth_stage: stage,
                    params_billions: config.expert_params_billions,
                    short_window_hits_8: short_hits,
                    mid_window_hits_64: mid_hits,
                    long_window_hits_512: long_hits,
                    total_tokens_observed: 512,
                    router_affinity_ema: (1.0 - 0.85 * rank).max(0.05),
                    output_l2_contribution_ema: (0.92 - 0.75 * rank).max(0.05),
                    q6_to_q8_residual_gain: (0.88 - 0.65 * rank).max(0.05),
                    fisher_importance: (0.95 - 0.70 * rank).max(0.05),
                    cross_layer_transition_prob: (0.90 - 0.78 * rank).max(0.04),
                    recency_decay: (0.94 - 0.82 * rank).max(0.02),
                }
            })
            .collect()
    }

    #[must_use]
    pub fn synthesize_default_telemetry(config: &DeepMoE100BConfig) -> Vec<MacroExpertTelemetry> {
        if config.nps_history_scoring_enabled {
            return Self::synthesize_nps_history_records(config)
                .into_iter()
                .map(|r| r.to_telemetry())
                .collect();
        }
        let count = config.num_experts();
        let stages = config.depth_stages.max(1);
        (0..count)
            .map(|idx| {
                let rank = idx as f32 / (count.max(1) as f32);
                let stage = (idx % stages as usize) as u8;
                MacroExpertTelemetry {
                    expert_id: idx as u32,
                    depth_stage: stage,
                    params_billions: config.expert_params_billions,
                    router_affinity: (1.0 - 0.85 * rank).max(0.05),
                    fisher_importance: (0.95 - 0.70 * rank).max(0.05),
                    recency_score: (0.90 - 0.80 * rank).max(0.02),
                }
            })
            .collect()
    }

    pub fn plan_placement(&self, experts: &[MacroExpertTelemetry]) -> Result<DeepMoE100BPlanReceipt, String> {
        self.config.validate()?;
        if experts.is_empty() {
            return Err("experts slice cannot be empty".to_string());
        }
        for e in experts {
            if !e.params_billions.is_finite() || !(0.25..=1.0).contains(&e.params_billions) {
                return Err(format!(
                    "expert {} params_billions={} outside [0.25, 1.0]",
                    e.expert_id, e.params_billions
                ));
            }
        }

        let shared_backbone_bytes = billions_to_bytes(
            self.config.shared_backbone_billions,
            self.config.medium_bytes_per_param,
        );
        let total_model_params = self.config.shared_backbone_billions
            + experts.iter().map(|e| e.params_billions).sum::<f64>();

        let mut ranked: Vec<(usize, f64, MacroExpertTelemetry)> = experts
            .iter()
            .enumerate()
            .map(|(idx, &e)| (idx, e.priority_score(), e))
            .collect();
        ranked.sort_by(|a, b| {
            b.1.total_cmp(&a.1)
                .then_with(|| a.2.expert_id.cmp(&b.2.expert_id))
        });

        let mut assigned_tiers: Vec<Option<MacroExpertPlacement>> = vec![None; experts.len()];
        let mut remaining_mem = self
            .combined_memory_budget_bytes
            .saturating_sub(shared_backbone_bytes);
        let mut remaining_vram = self.vram_budget_bytes.saturating_sub(shared_backbone_bytes);

        let max_active_params = self.config.total_params_billions * self.config.active_max_ratio;
        let full_model_params = self.config.total_with_offload_billions().max(self.config.total_params_billions);
        let min_active_params = (self.config.total_params_billions * self.config.active_min_ratio)
            .max(full_model_params * self.config.active_min_ratio)
            .min(max_active_params);
        let max_warm_params = self.config.total_params_billions * self.config.warm_q4_max_ratio;
        let warm_bytes_per_param = if self.config.standby_warm_bits >= 6 {
            self.config.warm_6bit_bytes_per_param
        } else {
            self.config.q4_bytes_per_param
        };
        let min_warm_bytes = billions_to_bytes(
            self.config.total_params_billions * self.config.warm_q4_min_ratio,
            warm_bytes_per_param,
        );
        let full_warm_bytes = billions_to_bytes(max_warm_params, warm_bytes_per_param);

        let mut active_params = self.config.shared_backbone_billions;
        let mut active_expert_params = 0.0_f64;
        let mut active_experts_count = 0usize;
        let mut active_resident_bytes = shared_backbone_bytes;

        let try_assign_active = |orig_idx: usize,
                                 score: f64,
                                 e: &MacroExpertTelemetry,
                                 assigned: &mut [Option<MacroExpertPlacement>],
                                 rem_mem: &mut u64,
                                 rem_vram: &mut u64,
                                 act_params: &mut f64,
                                 act_exp_params: &mut f64,
                                 act_count: &mut usize,
                                 act_bytes: &mut u64|
         -> bool {
            if assigned[orig_idx].is_some() {
                return false;
            }
            let cost_med = billions_to_bytes(e.params_billions, self.config.medium_bytes_per_param);
            if *act_params + e.params_billions > max_active_params + 1e-6 || cost_med > *rem_mem {
                return false;
            }
            let vram_part = (*rem_vram).min(cost_med);
            let ram_part = cost_med - vram_part;
            *rem_vram = rem_vram.saturating_sub(vram_part);
            *rem_mem = rem_mem.saturating_sub(cost_med);
            *act_params += e.params_billions;
            *act_exp_params += e.params_billions;
            *act_count += 1;
            *act_bytes += cost_med;
            assigned[orig_idx] = Some(MacroExpertPlacement {
                expert_id: e.expert_id,
                depth_stage: e.depth_stage,
                tier: MacroExpertTier::ActiveMediumCompressed,
                params_billions: e.params_billions,
                resident_vram_bytes: vram_part,
                resident_ram_bytes: ram_part,
                disk_footprint_bytes: 0,
                priority_score: score,
            });
            true
        };

        // Pass 1a: Guarantee top-priority coverage across each depth stage.
        for stage in 0..self.config.depth_stages {
            if let Some(&(orig_idx, score, ref e)) =
                ranked.iter().find(|&&(i, _, ref ex)| assigned_tiers[i].is_none() && ex.depth_stage == stage)
            {
                let _ = try_assign_active(
                    orig_idx,
                    score,
                    e,
                    &mut assigned_tiers,
                    &mut remaining_mem,
                    &mut remaining_vram,
                    &mut active_params,
                    &mut active_expert_params,
                    &mut active_experts_count,
                    &mut active_resident_bytes,
                );
            }
        }

        // Pass 1b: Reach active_min_ratio while preserving warm_q4_min_ratio, then scale up toward
        // active_max_ratio only when full 15% Warm Q4 headroom remains available.
        for &(orig_idx, score, ref e) in &ranked {
            if assigned_tiers[orig_idx].is_some() {
                continue;
            }
            let cost_med = billions_to_bytes(e.params_billions, self.config.medium_bytes_per_param);
            if active_params < min_active_params - 1e-6 {
                if remaining_mem.saturating_sub(cost_med) >= min_warm_bytes {
                    let _ = try_assign_active(
                        orig_idx,
                        score,
                        e,
                        &mut assigned_tiers,
                        &mut remaining_mem,
                        &mut remaining_vram,
                        &mut active_params,
                        &mut active_expert_params,
                        &mut active_experts_count,
                        &mut active_resident_bytes,
                    );
                }
            } else if active_params + e.params_billions <= max_active_params + 1e-6
                && remaining_mem.saturating_sub(cost_med) >= full_warm_bytes
            {
                let _ = try_assign_active(
                    orig_idx,
                    score,
                    e,
                    &mut assigned_tiers,
                    &mut remaining_mem,
                    &mut remaining_vram,
                    &mut active_params,
                    &mut active_expert_params,
                    &mut active_experts_count,
                    &mut active_resident_bytes,
                );
            }
        }

        // Pass 2: Warm Q4 tier (8–15% on VRAM + RAM)
        let mut warm_params = 0.0_f64;
        let mut warm_vram_experts_count = 0usize;
        let mut warm_ram_experts_count = 0usize;
        let mut warm_vram_bytes = 0u64;
        let mut warm_ram_bytes = 0u64;

        for &(orig_idx, score, ref e) in &ranked {
            if assigned_tiers[orig_idx].is_some() {
                continue;
            }
            let cost_q4 = billions_to_bytes(e.params_billions, warm_bytes_per_param);
            if warm_params + e.params_billions <= max_warm_params + 1e-6 && cost_q4 <= remaining_mem {
                warm_params += e.params_billions;
                remaining_mem = remaining_mem.saturating_sub(cost_q4);
                let (tier, vram_b, ram_b) = if cost_q4 <= remaining_vram {
                    remaining_vram = remaining_vram.saturating_sub(cost_q4);
                    warm_vram_experts_count += 1;
                    warm_vram_bytes += cost_q4;
                    (MacroExpertTier::WarmVramQ4, cost_q4, 0)
                } else {
                    warm_ram_experts_count += 1;
                    warm_ram_bytes += cost_q4;
                    (MacroExpertTier::WarmRamQ4, 0, cost_q4)
                };
                assigned_tiers[orig_idx] = Some(MacroExpertPlacement {
                    expert_id: e.expert_id,
                    depth_stage: e.depth_stage,
                    tier,
                    params_billions: e.params_billions,
                    resident_vram_bytes: vram_b,
                    resident_ram_bytes: ram_b,
                    disk_footprint_bytes: 0,
                    priority_score: score,
                });
            }
        }

        // Pass 3: Standby SSD tier (15% page-aligned Q4 on NVMe + lookahead prefetch queue)
        let max_standby_params = self.config.total_params_billions * self.config.standby_ssd_ratio;
        let mut standby_params = 0.0_f64;
        let mut standby_ssd_experts_count = 0usize;
        let mut standby_ssd_bytes = 0u64;
        let mut lookahead_prefetch_queue = Vec::with_capacity(4);

        for &(orig_idx, score, ref e) in &ranked {
            if assigned_tiers[orig_idx].is_some() {
                continue;
            }
            if standby_params + e.params_billions <= max_standby_params + 1e-6 {
                let cost_q4 = billions_to_bytes(e.params_billions, self.config.q4_bytes_per_param);
                standby_params += e.params_billions;
                standby_ssd_experts_count += 1;
                standby_ssd_bytes += cost_q4;
                if lookahead_prefetch_queue.len() < 4 {
                    lookahead_prefetch_queue.push(e.expert_id);
                }
                assigned_tiers[orig_idx] = Some(MacroExpertPlacement {
                    expert_id: e.expert_id,
                    depth_stage: e.depth_stage,
                    tier: MacroExpertTier::StandbySsdQ4,
                    params_billions: e.params_billions,
                    resident_vram_bytes: 0,
                    resident_ram_bytes: 0,
                    disk_footprint_bytes: cost_q4,
                    priority_score: score,
                });
            }
        }

        // Pass 4: Cold SSD Archive (remaining experts compressed to Q2/Q3)
        let mut cold_ssd_experts_count = 0usize;
        let mut cold_ssd_bytes = 0u64;
        for &(orig_idx, score, ref e) in &ranked {
            if assigned_tiers[orig_idx].is_some() {
                continue;
            }
            let cost_cold = billions_to_bytes(e.params_billions, self.config.cold_bytes_per_param);
            cold_ssd_experts_count += 1;
            cold_ssd_bytes += cost_cold;
            assigned_tiers[orig_idx] = Some(MacroExpertPlacement {
                expert_id: e.expert_id,
                depth_stage: e.depth_stage,
                tier: MacroExpertTier::ColdSsdArchive,
                params_billions: e.params_billions,
                resident_vram_bytes: 0,
                resident_ram_bytes: 0,
                disk_footprint_bytes: cost_cold,
                priority_score: score,
            });
        }

        let placements: Vec<MacroExpertPlacement> = assigned_tiers
            .into_iter()
            .enumerate()
            .map(|(i, opt)| {
                opt.ok_or_else(|| format!("internal governor error: expert index {i} unassigned"))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let total_resident_vram_ram_bytes = active_resident_bytes + warm_vram_bytes + warm_ram_bytes;
        let offloaded_ngram_ssd_bytes = billions_to_bytes(self.config.offloaded_ngram_billions, 0.50);
        let total_disk_bytes = standby_ssd_bytes + cold_ssd_bytes + offloaded_ngram_ssd_bytes;
        let total_with_offload_billions = (total_model_params
            + self.config.offloaded_ngram_billions
            + self.config.mtp_head_billions)
            .max(self.config.total_with_offload_billions());
        let active_total_param_ratio = active_params / total_model_params;
        let active_ratio_of_full_model = active_params / total_with_offload_billions.max(total_model_params);
        let active_expert_ratio = active_expert_params / total_model_params;
        let warm_q4_param_ratio = warm_params / total_model_params;
        let standby_ssd_param_ratio = standby_params / total_model_params;
        let fits_host_memory = total_resident_vram_ram_bytes <= self.combined_memory_budget_bytes;
        let fits_host_disk = total_disk_bytes <= self.disk_budget_bytes;

        let active_ok = active_total_param_ratio >= self.config.active_min_ratio - 1e-6
            && active_total_param_ratio <= self.config.active_max_ratio + 1e-6;
        let warm_ok = warm_q4_param_ratio >= self.config.warm_q4_min_ratio - 1e-6
            && warm_q4_param_ratio <= self.config.warm_q4_max_ratio + 1e-6;
        let standby_ok = standby_ssd_param_ratio >= self.config.standby_ssd_ratio - 0.015;
        let meets_target_ratios = fits_host_memory && fits_host_disk && active_ok && warm_ok && standby_ok;
        let min_required_mem = active_resident_bytes
            .max(billions_to_bytes(min_active_params, self.config.medium_bytes_per_param))
            + min_warm_bytes;
        let memory_shortfall_bytes = if meets_target_ratios {
            0
        } else {
            min_required_mem.saturating_sub(self.combined_memory_budget_bytes)
        };

        Ok(DeepMoE100BPlanReceipt {
            config: self.config.clone(),
            total_with_offload_billions,
            total_experts: experts.len(),
            active_experts_count,
            warm_vram_experts_count,
            warm_ram_experts_count,
            standby_ssd_experts_count,
            cold_ssd_experts_count,
            active_total_param_ratio,
            active_ratio_of_full_model,
            active_expert_ratio,
            warm_q4_param_ratio,
            standby_ssd_param_ratio,
            shared_backbone_bytes,
            active_resident_bytes,
            warm_vram_bytes,
            warm_ram_bytes,
            total_resident_vram_ram_bytes,
            standby_ssd_bytes,
            cold_ssd_bytes,
            offloaded_ngram_ssd_bytes,
            total_disk_bytes,
            combined_memory_budget_bytes: self.combined_memory_budget_bytes,
            disk_budget_bytes: self.disk_budget_bytes,
            fits_host_memory,
            fits_host_disk,
            meets_target_ratios,
            memory_shortfall_bytes,
            lookahead_prefetch_queue,
            placements,
        })
    }
}

pub const EVOLUTION_SCOREBOARD_MAGIC: [u8; 8] = *b"VVEVO001";
pub const DEFAULT_EVOLUTION_LEDGER_PATH: &str =
    concat!(env!("VIVY_MODEL_DIR"), "/vivy1_nvme_hot_cache/metadata/vivy_evolution_scoreboard.vvevo");

/// Exact 64-byte `#[repr(C)]` Sovereign 5-Axis Evolution Scoreboard shared zero-JSON across
/// `Cautreo v3 (:8080)` and `Vivy_OPC (:3000)`.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SovereignEvolutionScoreboardC {
    pub magic: [u8; 8],
    /// Axis 1 (`0..=10_000` bp): First-pass mechanical verification truth rate.
    pub truth_verified_rate_bp: u16,
    /// Axis 2 (`0..=10_000` bp): Workflow streamlining velocity (fewer steps, faster time, lower RAM).
    pub workflow_velocity_bp: u16,
    /// Axis 3 (`0..=10_000` bp): Active + HibernatedOnDemand domain mastery span (`0` knowledge loss).
    pub knowledge_span_bp: u16,
    /// Axis 4 (`0..=10_000` bp): Metacognitive calibration `1 - |nps_conf - actual_truth|`.
    pub metacognitive_calibration_bp: u16,
    /// Axis 5 (`0..=10_000` bp): Tri-Engine (`CPU+GPU+NPU`) & WVS `HibernatedOnDemand` efficiency.
    pub tri_engine_wvs_efficiency_bp: u16,
    /// Self-adjusting step budget target learned as Vivy streamlines repeated task classes.
    pub streamlined_step_target: u16,
    pub total_evaluated_tasks: u32,
    pub verified_pass_tasks: u32,
    pub hallucination_penalties: u32,
    pub cumulative_net_reward_milli: i64,
    pub last_task_reward_milli: i64,
    pub knowledge_expansions_verified: u64,
    pub updated_epoch_ms: u64,
}

impl Default for SovereignEvolutionScoreboardC {
    fn default() -> Self {
        Self {
            magic: EVOLUTION_SCOREBOARD_MAGIC,
            truth_verified_rate_bp: 10_000,
            workflow_velocity_bp: 7_500,
            knowledge_span_bp: 8_500,
            metacognitive_calibration_bp: 9_500,
            tri_engine_wvs_efficiency_bp: 9_200,
            streamlined_step_target: 6,
            total_evaluated_tasks: 0,
            verified_pass_tasks: 0,
            hallucination_penalties: 0,
            cumulative_net_reward_milli: 0,
            last_task_reward_milli: 0,
            knowledge_expansions_verified: 0,
            updated_epoch_ms: 0,
        }
    }
}

impl SovereignEvolutionScoreboardC {
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..8].copy_from_slice(&self.magic);
        b[8..10].copy_from_slice(&self.truth_verified_rate_bp.to_le_bytes());
        b[10..12].copy_from_slice(&self.workflow_velocity_bp.to_le_bytes());
        b[12..14].copy_from_slice(&self.knowledge_span_bp.to_le_bytes());
        b[14..16].copy_from_slice(&self.metacognitive_calibration_bp.to_le_bytes());
        b[16..18].copy_from_slice(&self.tri_engine_wvs_efficiency_bp.to_le_bytes());
        b[18..20].copy_from_slice(&self.streamlined_step_target.to_le_bytes());
        b[20..24].copy_from_slice(&self.total_evaluated_tasks.to_le_bytes());
        b[24..28].copy_from_slice(&self.verified_pass_tasks.to_le_bytes());
        b[28..32].copy_from_slice(&self.hallucination_penalties.to_le_bytes());
        b[32..40].copy_from_slice(&self.cumulative_net_reward_milli.to_le_bytes());
        b[40..48].copy_from_slice(&self.last_task_reward_milli.to_le_bytes());
        b[48..56].copy_from_slice(&self.knowledge_expansions_verified.to_le_bytes());
        b[56..64].copy_from_slice(&self.updated_epoch_ms.to_le_bytes());
        b
    }

    pub fn from_le_bytes(b: [u8; 64]) -> anyhow::Result<Self> {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&b[0..8]);
        if magic != EVOLUTION_SCOREBOARD_MAGIC {
            anyhow::bail!("invalid SovereignEvolutionScoreboardC magic");
        }
        Ok(Self {
            magic,
            truth_verified_rate_bp: u16::from_le_bytes([b[8], b[9]]),
            workflow_velocity_bp: u16::from_le_bytes([b[10], b[11]]),
            knowledge_span_bp: u16::from_le_bytes([b[12], b[13]]),
            metacognitive_calibration_bp: u16::from_le_bytes([b[14], b[15]]),
            tri_engine_wvs_efficiency_bp: u16::from_le_bytes([b[16], b[17]]),
            streamlined_step_target: u16::from_le_bytes([b[18], b[19]]),
            total_evaluated_tasks: u32::from_le_bytes([b[20], b[21], b[22], b[23]]),
            verified_pass_tasks: u32::from_le_bytes([b[24], b[25], b[26], b[27]]),
            hallucination_penalties: u32::from_le_bytes([b[28], b[29], b[30], b[31]]),
            cumulative_net_reward_milli: i64::from_le_bytes(b[32..40].try_into().unwrap()),
            last_task_reward_milli: i64::from_le_bytes(b[40..48].try_into().unwrap()),
            knowledge_expansions_verified: u64::from_le_bytes(b[48..56].try_into().unwrap()),
            updated_epoch_ms: u64::from_le_bytes(b[56..64].try_into().unwrap()),
        })
    }

    #[must_use]
    pub fn load_or_default(path: &Path) -> Self {
        if let Ok(raw) = std::fs::read(path) {
            if raw.len() >= 64 {
                let mut arr = [0u8; 64];
                arr.copy_from_slice(&raw[raw.len() - 64..]);
                if let Ok(parsed) = Self::from_le_bytes(arr) {
                    return parsed;
                }
            }
        }
        Self::default()
    }

    pub fn save_atomic(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create_dir_all {}", parent.display()))?;
        }
        let tmp = path.with_extension("vvevo.tmp");
        std::fs::write(&tmp, self.to_le_bytes())
            .with_context(|| format!("write {}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))?;
        Ok(())
    }
}

pub const DUAL_AXIS_LEDGER_MAGIC: [u8; 8] = *b"VVEVO002";

/// Exact `64-Byte` `#[repr(C)]` Dual-Axis Elastic Scoreboard (`VVEVO002`, `Spec 07` §2.3.2 & §5.2).
///
/// Separates foundational stability (`static_score_milli`) from first-time self-reliant breakthroughs
/// (`achievement_score_milli`), auto-expands/contracts autonomy aperture, and enforces `+0` achievement
/// on Teacher-assisted recoveries.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SovereignDualAxisLedgerC {
    pub magic: [u8; 8],
    pub static_score_milli: i64,
    pub achievement_score_milli: i64,
    pub ceiling_milli: i64,
    pub updated_epoch_ms: u64,
    pub novel_breakthroughs: u32,
    pub repeated_mistake_penalties: u32,
    pub safe_explorations_count: u32,
    pub teacher_assisted_recoveries: u32,
    pub autonomy_override_budget_bp: u16,
    pub risk_aperture_bp: u16,
    pub ceiling_expansions: u16,
    pub user_alert_negative_floor: u8,
    pub reserved: u8,
}

const _: () = assert!(core::mem::size_of::<SovereignDualAxisLedgerC>() == 64);

impl Default for SovereignDualAxisLedgerC {
    fn default() -> Self {
        Self {
            magic: DUAL_AXIS_LEDGER_MAGIC,
            static_score_milli: 1_000_000,
            achievement_score_milli: 0,
            ceiling_milli: 1_500_000,
            updated_epoch_ms: 0,
            novel_breakthroughs: 0,
            repeated_mistake_penalties: 0,
            safe_explorations_count: 0,
            teacher_assisted_recoveries: 0,
            autonomy_override_budget_bp: 500,
            risk_aperture_bp: 5_000,
            ceiling_expansions: 0,
            user_alert_negative_floor: 0,
            reserved: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DualAxisEventSample {
    pub verified_truth: bool,
    pub is_first_time_novel_breakthrough: bool,
    pub is_safe_sandbox_exploration: bool,
    pub is_repeated_deadend: bool,
    pub caused_baseline_regression: bool,
    pub teacher_assisted: bool,
    pub magnitude_milli: u32,
}

impl SovereignDualAxisLedgerC {
    #[must_use]
    pub fn to_le_bytes(self) -> [u8; 64] {
        let mut b = [0u8; 64];
        b[0..8].copy_from_slice(&self.magic);
        b[8..16].copy_from_slice(&self.static_score_milli.to_le_bytes());
        b[16..24].copy_from_slice(&self.achievement_score_milli.to_le_bytes());
        b[24..32].copy_from_slice(&self.ceiling_milli.to_le_bytes());
        b[32..40].copy_from_slice(&self.updated_epoch_ms.to_le_bytes());
        b[40..44].copy_from_slice(&self.novel_breakthroughs.to_le_bytes());
        b[44..48].copy_from_slice(&self.repeated_mistake_penalties.to_le_bytes());
        b[48..52].copy_from_slice(&self.safe_explorations_count.to_le_bytes());
        b[52..56].copy_from_slice(&self.teacher_assisted_recoveries.to_le_bytes());
        b[56..58].copy_from_slice(&self.autonomy_override_budget_bp.to_le_bytes());
        b[58..60].copy_from_slice(&self.risk_aperture_bp.to_le_bytes());
        b[60..62].copy_from_slice(&self.ceiling_expansions.to_le_bytes());
        b[62] = self.user_alert_negative_floor;
        b[63] = self.reserved;
        b
    }

    pub fn from_le_bytes(b: [u8; 64]) -> anyhow::Result<Self> {
        let mut magic = [0u8; 8];
        magic.copy_from_slice(&b[0..8]);
        if magic != DUAL_AXIS_LEDGER_MAGIC {
            anyhow::bail!("invalid SovereignDualAxisLedgerC magic (expected VVEVO002)");
        }
        Ok(Self {
            magic,
            static_score_milli: i64::from_le_bytes([
                b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15],
            ]),
            achievement_score_milli: i64::from_le_bytes([
                b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23],
            ]),
            ceiling_milli: i64::from_le_bytes([
                b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31],
            ]),
            updated_epoch_ms: u64::from_le_bytes([
                b[32], b[33], b[34], b[35], b[36], b[37], b[38], b[39],
            ]),
            novel_breakthroughs: u32::from_le_bytes([b[40], b[41], b[42], b[43]]),
            repeated_mistake_penalties: u32::from_le_bytes([b[44], b[45], b[46], b[47]]),
            safe_explorations_count: u32::from_le_bytes([b[48], b[49], b[50], b[51]]),
            teacher_assisted_recoveries: u32::from_le_bytes([b[52], b[53], b[54], b[55]]),
            autonomy_override_budget_bp: u16::from_le_bytes([b[56], b[57]]),
            risk_aperture_bp: u16::from_le_bytes([b[58], b[59]]),
            ceiling_expansions: u16::from_le_bytes([b[60], b[61]]),
            user_alert_negative_floor: b[62],
            reserved: b[63],
        })
    }

    pub fn record_event(&mut self, ev: DualAxisEventSample) -> (i64, i64) {
        let base_mag = i64::from(ev.magnitude_milli.clamp(10_000, 500_000));
        let (d_static, d_ach) = if ev.verified_truth {
            if ev.teacher_assisted {
                self.teacher_assisted_recoveries =
                    self.teacher_assisted_recoveries.saturating_add(1);
                (base_mag, 0)
            } else if ev.is_first_time_novel_breakthrough {
                self.novel_breakthroughs = self.novel_breakthroughs.saturating_add(1);
                (base_mag / 2, base_mag)
            } else {
                (base_mag / 2, 0)
            }
        } else if ev.is_repeated_deadend || ev.caused_baseline_regression {
            self.repeated_mistake_penalties = self.repeated_mistake_penalties.saturating_add(1);
            (-150_000, -100_000)
        } else if ev.is_safe_sandbox_exploration {
            self.safe_explorations_count = self.safe_explorations_count.saturating_add(1);
            (0, -5_000)
        } else {
            (-50_000, -25_000)
        };

        self.static_score_milli = self.static_score_milli.saturating_add(d_static);
        self.achievement_score_milli = self.achievement_score_milli.saturating_add(d_ach);

        if self.static_score_milli < 0 {
            self.user_alert_negative_floor = 1;
            self.autonomy_override_budget_bp = 0;
            self.risk_aperture_bp = 1_000;
        } else if d_static < 0 {
            self.autonomy_override_budget_bp =
                self.autonomy_override_budget_bp.saturating_sub(150);
            self.risk_aperture_bp = self.risk_aperture_bp.saturating_sub(800).max(1_000);
        } else {
            self.user_alert_negative_floor = 0;
            let combined = self
                .static_score_milli
                .saturating_add(self.achievement_score_milli);
            if combined >= self.ceiling_milli {
                self.ceiling_milli = combined.saturating_add(250_000);
                self.ceiling_expansions = self.ceiling_expansions.saturating_add(1);
                self.autonomy_override_budget_bp =
                    (self.autonomy_override_budget_bp + 250).min(2_500);
                self.risk_aperture_bp = (self.risk_aperture_bp + 500).min(8_500);
            }
        }

        self.updated_epoch_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);
        (d_static, d_ach)
    }

    pub fn save_atomic(&self, path: &Path) -> anyhow::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create_dir_all {}", parent.display()))?;
        }
        let tmp = path.with_extension("vvevo2.tmp");
        std::fs::write(&tmp, self.to_le_bytes())
            .with_context(|| format!("write {}", tmp.display()))?;
        std::fs::rename(&tmp, path)
            .with_context(|| format!("rename {} -> {}", tmp.display(), path.display()))?;
        Ok(())
    }
}

/// Anti-Goodhart Evolutionary Reward function (in milli-points, `1_000 = 1.0` point):
/// - If `!verified_truth`: `0` positive points (`V_truth = 0` zeros all auxiliary bonuses!),
///   and `-200_000` (`-200.0`) penalty if `claimed_done_by_agent == true`.
/// - If `verified_truth`: `+100_000` base + streamlining bonus inversely proportional to
///   `steps * sqrt(elapsed_sec) * sqrt(ram_gib)` + `+50_000` knowledge expansion bonus.
#[must_use]
pub fn compute_anti_goodhart_reward_milli(
    verified_truth: bool,
    claimed_done_by_agent: bool,
    difficulty_tier: u8,
    steps_taken: u32,
    elapsed_ms: u64,
    ram_used_mb: u32,
    new_knowledge_verified: bool,
) -> i64 {
    if !verified_truth {
        return if claimed_done_by_agent { -200_000 } else { 0 };
    }
    let diff = f64::from(difficulty_tier.clamp(1, 4));
    let steps = f64::from(steps_taken.max(1));
    let sec_sqrt = ((elapsed_ms.max(50) as f64) / 1_000.0).sqrt();
    let ram_sqrt = (f64::from(ram_used_mb.max(64)) / 1_024.0).sqrt();
    let effort = (steps * sec_sqrt * ram_sqrt).max(0.15);

    let base_truth = 100_000_i64;
    let streamline_bonus = ((diff * 120_000.0) / effort).round().clamp(1_000.0, 1_500_000.0) as i64;
    let knowledge_bonus = if new_knowledge_verified { 50_000_i64 } else { 0 };
    base_truth + streamline_bonus + knowledge_bonus
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MechanicalVerificationSpec {
    pub program: String,
    pub args: Vec<String>,
    pub working_dir: Option<std::path::PathBuf>,
    pub expected_stdout_substrings: Vec<String>,
    pub required_artifact_paths: Vec<std::path::PathBuf>,
    pub timeout_ms: u64,
    pub claimed_done_by_agent: bool,
    pub difficulty_tier: u8,
    pub steps_taken: u32,
    pub ram_used_mb: u32,
    pub nps_confidence_bp: u16,
    pub new_knowledge_verified: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerificationAndRewardReceipt {
    pub verified_truth: bool,
    pub exit_code: Option<i32>,
    pub timed_out: bool,
    pub elapsed_ms: u64,
    pub reward_milli: i64,
    pub stdout_preview: String,
    pub failure_reason: Option<String>,
    pub scoreboard: SovereignEvolutionScoreboardC,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct TaskOutcomeSample {
    pub verified_truth: bool,
    pub claimed_done_by_agent: bool,
    pub difficulty_tier: u8,
    pub steps_taken: u32,
    pub elapsed_ms: u64,
    pub ram_used_mb: u32,
    pub nps_confidence_bp: u16,
    pub new_knowledge_verified: bool,
    pub tri_engine_eff_bp: Option<u16>,
}

impl SovereignEvolutionScoreboardC {
    pub fn record_outcome(&mut self, s: TaskOutcomeSample) -> i64 {
        let reward = compute_anti_goodhart_reward_milli(
            s.verified_truth,
            s.claimed_done_by_agent,
            s.difficulty_tier,
            s.steps_taken,
            s.elapsed_ms,
            s.ram_used_mb,
            s.new_knowledge_verified,
        );
        self.total_evaluated_tasks = self.total_evaluated_tasks.saturating_add(1);
        if s.verified_truth {
            self.verified_pass_tasks = self.verified_pass_tasks.saturating_add(1);
            if s.new_knowledge_verified {
                self.knowledge_expansions_verified =
                    self.knowledge_expansions_verified.saturating_add(1);
                self.knowledge_span_bp = self.knowledge_span_bp.saturating_add(50).min(10_000);
            }
            let st_u16 = (s.steps_taken.clamp(1, 64)) as u16;
            if st_u16 < self.streamlined_step_target {
                self.streamlined_step_target =
                    ((u32::from(self.streamlined_step_target) + u32::from(st_u16)) / 2).max(1)
                        as u16;
            }
            let raw_vel = ((reward.saturating_sub(100_000).max(0) as f64) / 25.0)
                .round()
                .clamp(2_000.0, 10_000.0) as u16;
            self.workflow_velocity_bp =
                ((u32::from(self.workflow_velocity_bp) * 3 + u32::from(raw_vel)) / 4) as u16;
        } else if s.claimed_done_by_agent {
            self.hallucination_penalties = self.hallucination_penalties.saturating_add(1);
        }

        self.truth_verified_rate_bp = ((u64::from(self.verified_pass_tasks) * 10_000)
            / u64::from(self.total_evaluated_tasks.max(1)))
        .min(10_000) as u16;

        let actual_bp: i32 = if s.verified_truth { 10_000 } else { 0 };
        let pred_bp: i32 = i32::from(s.nps_confidence_bp.min(10_000));
        let cal_sample = (10_000 - (actual_bp - pred_bp).abs()).clamp(0, 10_000) as u16;
        self.metacognitive_calibration_bp =
            ((u32::from(self.metacognitive_calibration_bp) * 3 + u32::from(cal_sample)) / 4) as u16;

        if let Some(te) = s.tri_engine_eff_bp {
            self.tri_engine_wvs_efficiency_bp = te.min(10_000);
        }

        self.last_task_reward_milli = reward;
        self.cumulative_net_reward_milli = self.cumulative_net_reward_milli.saturating_add(reward);
        self.updated_epoch_ms = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);
        reward
    }
}

/// Independent Process Verifier: executes verification in an isolated child OS process with a
/// hard watchdog timeout so Vivy can NEVER self-grade or hang!
pub struct IndependentProcessRewardVerifier;

impl IndependentProcessRewardVerifier {
    #[must_use]
    pub fn is_allowed_verifier_program(prog: &str) -> bool {
        let base = Path::new(prog)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(prog)
            .to_ascii_lowercase();
        matches!(
            base.as_str(),
            "cmd" | "powershell" | "pwsh" | "python" | "pytest" | "cargo" | "rustc" | "git" | "vivy"
        )
    }

    pub fn verify_in_isolated_process_and_score(
        spec: &MechanicalVerificationSpec,
        scoreboard: &mut SovereignEvolutionScoreboardC,
        tri_engine_eff_bp: Option<u16>,
    ) -> VerificationAndRewardReceipt {
        use std::process::{Command, Stdio};
        use std::time::Instant;

        let record_fail = |board: &mut SovereignEvolutionScoreboardC, elapsed: u64| -> i64 {
            board.record_outcome(TaskOutcomeSample {
                verified_truth: false,
                claimed_done_by_agent: spec.claimed_done_by_agent,
                difficulty_tier: spec.difficulty_tier,
                steps_taken: spec.steps_taken,
                elapsed_ms: elapsed,
                ram_used_mb: spec.ram_used_mb,
                nps_confidence_bp: spec.nps_confidence_bp,
                new_knowledge_verified: false,
                tri_engine_eff_bp,
            })
        };

        let t0 = Instant::now();
        if !Self::is_allowed_verifier_program(&spec.program) {
            let reward = record_fail(scoreboard, 0);
            return VerificationAndRewardReceipt {
                verified_truth: false,
                exit_code: None,
                timed_out: false,
                elapsed_ms: 0,
                reward_milli: reward,
                stdout_preview: String::new(),
                failure_reason: Some(format!(
                    "disallowed verifier binary '{}'",
                    spec.program
                )),
                scoreboard: *scoreboard,
            };
        }

        let timeout = std::time::Duration::from_millis(spec.timeout_ms.clamp(100, 60_000));
        let mut cmd = Command::new(&spec.program);
        cmd.args(&spec.args)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(ref wd) = spec.working_dir {
            cmd.current_dir(wd);
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let elapsed = t0.elapsed().as_millis() as u64;
                let reward = record_fail(scoreboard, elapsed);
                return VerificationAndRewardReceipt {
                    verified_truth: false,
                    exit_code: None,
                    timed_out: false,
                    elapsed_ms: elapsed,
                    reward_milli: reward,
                    stdout_preview: String::new(),
                    failure_reason: Some(format!("spawn failed: {e}")),
                    scoreboard: *scoreboard,
                };
            }
        };

        let mut timed_out = false;
        loop {
            match child.try_wait() {
                Ok(Some(_)) => break,
                Ok(None) => {
                    if t0.elapsed() >= timeout {
                        let _ = child.kill();
                        let _ = child.wait();
                        timed_out = true;
                        break;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Err(_) => break,
            }
        }

        let elapsed = t0.elapsed().as_millis() as u64;
        if timed_out {
            let reward = record_fail(scoreboard, elapsed);
            return VerificationAndRewardReceipt {
                verified_truth: false,
                exit_code: None,
                timed_out: true,
                elapsed_ms: elapsed,
                reward_milli: reward,
                stdout_preview: String::new(),
                failure_reason: Some(format!("verifier watchdog timeout after {elapsed}ms")),
                scoreboard: *scoreboard,
            };
        }

        let out = match child.wait_with_output() {
            Ok(o) => o,
            Err(e) => {
                let reward = record_fail(scoreboard, elapsed);
                return VerificationAndRewardReceipt {
                    verified_truth: false,
                    exit_code: None,
                    timed_out: false,
                    elapsed_ms: elapsed,
                    reward_milli: reward,
                    stdout_preview: String::new(),
                    failure_reason: Some(format!("wait_with_output failed: {e}")),
                    scoreboard: *scoreboard,
                };
            }
        };

        let exit_code = out.status.code();
        let stdout_str = String::from_utf8_lossy(&out.stdout).into_owned();
        let stderr_str = String::from_utf8_lossy(&out.stderr).into_owned();
        let mut fail_reason: Option<String> = None;

        if exit_code != Some(0) {
            fail_reason = Some(format!(
                "non-zero exit_code={:?}: {}",
                exit_code,
                stderr_str.chars().take(160).collect::<String>()
            ));
        } else {
            for sub in &spec.expected_stdout_substrings {
                if !stdout_str.contains(sub.as_str()) {
                    fail_reason = Some(format!("missing expected stdout substring '{sub}'"));
                    break;
                }
            }
            if fail_reason.is_none() {
                for art in &spec.required_artifact_paths {
                    let ok_file = std::fs::metadata(art).is_ok_and(|m| m.is_file() && m.len() > 0);
                    if !ok_file {
                        fail_reason = Some(format!(
                            "missing or empty required artifact '{}'",
                            art.display()
                        ));
                        break;
                    }
                }
            }
        }

        let verified_truth = fail_reason.is_none();
        let reward = scoreboard.record_outcome(TaskOutcomeSample {
            verified_truth,
            claimed_done_by_agent: spec.claimed_done_by_agent,
            difficulty_tier: spec.difficulty_tier,
            steps_taken: spec.steps_taken,
            elapsed_ms: elapsed,
            ram_used_mb: spec.ram_used_mb,
            nps_confidence_bp: spec.nps_confidence_bp,
            new_knowledge_verified: verified_truth && spec.new_knowledge_verified,
            tri_engine_eff_bp,
        });
        let preview: String = stdout_str.chars().take(240).collect();

        VerificationAndRewardReceipt {
            verified_truth,
            exit_code,
            timed_out: false,
            elapsed_ms: elapsed,
            reward_milli: reward,
            stdout_preview: preview,
            failure_reason: fail_reason,
            scoreboard: *scoreboard,
        }
    }
}

/// Default `12.0 GiB` WorkingSet ceiling for Vivy 2D Pod execution (`Backbone + UMA + Core 5% + Active Pod + KV`).
pub const DEFAULT_VIVY_POD_RAM_CEILING_BYTES: u64 = 12 * 1024 * 1024 * 1024;

/// Structured receipt emitted by [`HostRamReclaimer`] after reclaiming host RAM.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HostRamReclaimReceipt {
    pub available_before_bytes: u64,
    pub available_after_tier1_bytes: u64,
    pub available_after_bytes: u64,
    pub reclaimed_bytes: i64,
    pub target_free_bytes: u64,
    pub target_satisfied: bool,
    pub tier1_trimmed_processes: usize,
    pub tier2_closed_processes: Vec<String>,
    pub protected_skipped_processes: usize,
    pub elapsed_ms: u64,
}

fn normalize_exe_stem(exe_name: &str) -> String {
    let base = exe_name
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or(exe_name)
        .trim()
        .to_ascii_lowercase();
    base.strip_suffix(".exe").unwrap_or(&base).to_string()
}

/// Strict denylist protecting Windows OS core, security tools, IDEs, active developer toolchains,
/// terminals, Vivy components, and trading terminals from memory trimming or termination.
#[must_use]
pub fn is_hard_protected_process_name(exe_name: &str) -> bool {
    let stem = normalize_exe_stem(exe_name);
    if stem.is_empty() {
        return true;
    }
    const EXACT: &[&str] = &[
        "system",
        "secure system",
        "registry",
        "smss",
        "csrss",
        "wininit",
        "services",
        "lsass",
        "svchost",
        "fontdrvhost",
        "dwm",
        "sihost",
        "taskhostw",
        "explorer",
        "ctfmon",
        "conhost",
        "dllhost",
        "winlogon",
        "spoolsv",
        "audiodg",
        "wudfhost",
        "msmpeng",
        "mpdefendercoreservice",
        "securityhealthservice",
        "securityhealthsystray",
        "memory compression",
        "searchindexer",
        "wlanext",
        "dashost",
        "runtimebroker",
        "lsaiso",
        "aggregatorhost",
        "antigravity ide",
        "antigravity",
        "agy",
        "code",
        "cursor",
        "rust-analyzer",
        "cargo",
        "rustc",
        "rustdoc",
        "git",
        "python",
        "python3",
        "pythonw",
        "node",
        "bun",
        "powershell",
        "pwsh",
        "cmd",
        "windowsterminal",
        "openconsole",
        "vivy",
        "vivy-opc-foundry",
        "terminal64",
        "metaeditor64",
        "ocr",
    ];
    EXACT.contains(&stem.as_str())
        || stem.starts_with("language_server")
        || stem.starts_with("antigravity")
        || stem.starts_with("metatrader")
        || stem.starts_with("vivy")
}

/// Tier-2 safe background shell bloatware eligible for termination only if Tier-1 trimming did not satisfy RAM target.
#[must_use]
pub fn is_tier2_safe_bloatware_name(exe_name: &str) -> bool {
    let stem = normalize_exe_stem(exe_name);
    matches!(
        stem.as_str(),
        "widgets"
            | "widgetservice"
            | "phoneexperiencehost"
            | "yourphone"
            | "gamebar"
            | "gamebarftserver"
            | "xboxpcappft"
            | "xboxappservices"
    )
}

/// Heavy optional entertainment launchers eligible ONLY when the user passes explicit consent (`allow_close_user_apps = true`).
#[must_use]
pub fn is_optional_user_reclaim_app_name(exe_name: &str) -> bool {
    let stem = normalize_exe_stem(exe_name);
    matches!(
        stem.as_str(),
        "spotify" | "discord" | "steamwebhelper" | "epicgameslauncher"
    )
}

/// Two-tier host RAM reclaimer preparing physical headroom for Vivy's `12.0 GiB` Pod ceiling.
pub struct HostRamReclaimer;

impl HostRamReclaimer {
    #[cfg(windows)]
    #[must_use]
    pub fn reclaim_for_budget(
        target_free_bytes: u64,
        allow_close_user_apps: bool,
    ) -> HostRamReclaimReceipt {
        #[repr(C)]
        struct ProcessEntry32W {
            dw_size: u32,
            cnt_usage: u32,
            th32_process_id: u32,
            th32_default_heap_id: usize,
            th32_module_id: u32,
            cnt_threads: u32,
            th32_parent_process_id: u32,
            pc_pri_class_base: i32,
            dw_flags: u32,
            sz_exe_file: [u16; 260],
        }

        #[link(name = "kernel32")]
        extern "system" {
            fn CreateToolhelp32Snapshot(dw_flags: u32, th32_process_id: u32) -> *mut c_void;
            fn Process32FirstW(h_snapshot: *mut c_void, lppe: *mut ProcessEntry32W) -> i32;
            fn Process32NextW(h_snapshot: *mut c_void, lppe: *mut ProcessEntry32W) -> i32;
            fn GetCurrentProcessId() -> u32;
            fn OpenProcess(dw_desired_access: u32, b_inherit_handle: i32, dw_process_id: u32) -> *mut c_void;
            fn CloseHandle(h_object: *mut c_void) -> i32;
            fn K32EmptyWorkingSet(h_process: *mut c_void) -> i32;
            fn TerminateProcess(h_process: *mut c_void, u_exit_code: u32) -> i32;
        }

        const TH32CS_SNAPPROCESS: u32 = 0x0000_0002;
        const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
        const PROCESS_SET_QUOTA: u32 = 0x0100;
        const PROCESS_TERMINATE: u32 = 0x0001;
        let invalid_handle = (-1isize) as *mut c_void;

        let t0 = std::time::Instant::now();
        let (_, avail_before) = probe_system_memory();

        let mut procs: Vec<(u32, u32, String)> = Vec::new();
        let mut parent_map: HashMap<u32, u32> = HashMap::new();
        // SAFETY: Valid Toolhelp snapshot flags; handle validated before use and closed unconditionally.
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if !snap.is_null() && snap != invalid_handle {
                let mut pe: ProcessEntry32W = std::mem::zeroed();
                pe.dw_size = std::mem::size_of::<ProcessEntry32W>() as u32;
                if Process32FirstW(snap, &mut pe) != 0 {
                    loop {
                        let end = pe
                            .sz_exe_file
                            .iter()
                            .position(|&c| c == 0)
                            .unwrap_or(pe.sz_exe_file.len());
                        let name = String::from_utf16_lossy(&pe.sz_exe_file[..end]);
                        procs.push((pe.th32_process_id, pe.th32_parent_process_id, name));
                        parent_map.insert(pe.th32_process_id, pe.th32_parent_process_id);
                        pe.sz_exe_file = [0; 260];
                        if Process32NextW(snap, &mut pe) == 0 {
                            break;
                        }
                    }
                }
                CloseHandle(snap);
            }
        }

        let mut ancestors: std::collections::HashSet<u32> = std::collections::HashSet::new();
        // SAFETY: Thread-safe syscall returning current process ID.
        let mut cur_pid = unsafe { GetCurrentProcessId() };
        for _ in 0..32 {
            if cur_pid == 0 || !ancestors.insert(cur_pid) {
                break;
            }
            match parent_map.get(&cur_pid) {
                Some(&ppid) if ppid != 0 && ppid != cur_pid => cur_pid = ppid,
                _ => break,
            }
        }

        let mut protected_skipped_processes = 0usize;
        let mut tier1_trimmed_processes = 0usize;
        for &(pid, _, ref name) in &procs {
            if pid <= 4 || ancestors.contains(&pid) || is_hard_protected_process_name(name) {
                protected_skipped_processes += 1;
                continue;
            }
            // SAFETY: Valid process handle checked for null before K32EmptyWorkingSet and closed immediately.
            unsafe {
                let h = OpenProcess(
                    PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SET_QUOTA,
                    0,
                    pid,
                );
                if !h.is_null() {
                    if K32EmptyWorkingSet(h) != 0 {
                        tier1_trimmed_processes += 1;
                    }
                    CloseHandle(h);
                }
            }
        }

        let (_, avail_after_tier1) = probe_system_memory();
        let mut tier2_closed_processes: Vec<String> = Vec::new();
        let mut avail_after = avail_after_tier1;

        if avail_after_tier1 < target_free_bytes {
            for &(pid, _, ref name) in &procs {
                if pid <= 4 || ancestors.contains(&pid) || is_hard_protected_process_name(name) {
                    continue;
                }
                let eligible = is_tier2_safe_bloatware_name(name)
                    || (allow_close_user_apps && is_optional_user_reclaim_app_name(name));
                if !eligible {
                    continue;
                }
                // SAFETY: Valid non-protected PID checked against denylist and ancestor tree.
                unsafe {
                    let h = OpenProcess(PROCESS_TERMINATE, 0, pid);
                    if !h.is_null() {
                        if TerminateProcess(h, 0) != 0 {
                            tier2_closed_processes.push(format!("{name} (pid={pid})"));
                        }
                        CloseHandle(h);
                    }
                }
            }
            if !tier2_closed_processes.is_empty() {
                std::thread::sleep(std::time::Duration::from_millis(50));
                let (_, fresh_avail) = probe_system_memory();
                avail_after = fresh_avail;
            }
        }

        let reclaimed_bytes = (avail_after as i128 - avail_before as i128)
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        HostRamReclaimReceipt {
            available_before_bytes: avail_before,
            available_after_tier1_bytes: avail_after_tier1,
            available_after_bytes: avail_after,
            reclaimed_bytes,
            target_free_bytes,
            target_satisfied: avail_after >= target_free_bytes,
            tier1_trimmed_processes,
            tier2_closed_processes,
            protected_skipped_processes,
            elapsed_ms: t0.elapsed().as_millis() as u64,
        }
    }

    #[cfg(not(windows))]
    #[must_use]
    pub fn reclaim_for_budget(
        target_free_bytes: u64,
        _allow_close_user_apps: bool,
    ) -> HostRamReclaimReceipt {
        let t0 = std::time::Instant::now();
        let (_, avail) = probe_system_memory();
        HostRamReclaimReceipt {
            available_before_bytes: avail,
            available_after_tier1_bytes: avail,
            available_after_bytes: avail,
            reclaimed_bytes: 0,
            target_free_bytes,
            target_satisfied: avail >= target_free_bytes,
            tier1_trimmed_processes: 0,
            tier2_closed_processes: Vec::new(),
            protected_skipped_processes: 0,
            elapsed_ms: t0.elapsed().as_millis() as u64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hardware_scorecard_probes_host() {
        let hw = HardwareScorecard::probe_host();
        assert!(hw.logical_cores >= 1);
        assert!(hw.total_ram_bytes > 0);
        assert!(hw.available_ram_bytes > 0);
        assert!(hw.d_drive_free_bytes > 0);
    }

    #[test]
    fn test_wvs_5_tier_assignment_respects_budget_and_ranking() {
        let blocks = vec![
            BlockTelemetry {
                block_id: 0,
                activation_freq: 100.0,
                fisher_sensitivity: 10.0,
                byte_cost_fp16: 10 * 1024 * 1024,
            },
            BlockTelemetry {
                block_id: 1,
                activation_freq: 20.0,
                fisher_sensitivity: 2.0,
                byte_cost_fp16: 20 * 1024 * 1024,
            },
            BlockTelemetry {
                block_id: 2,
                activation_freq: 1.0,
                fisher_sensitivity: 0.1,
                byte_cost_fp16: 100 * 1024 * 1024,
            },
        ];
        let wvs = WeightValueScoreboard {
            hot_fp16_budget_bytes: 12 * 1024 * 1024,
            total_resident_budget_bytes: 22 * 1024 * 1024,
        };
        let assigned = wvs.assign(&blocks);
        assert_eq!(assigned[0].tier, WeightTier::HotFp16);
        assert_eq!(assigned[1].tier, WeightTier::SemiHotQ8);
        assert_eq!(assigned[2].tier, WeightTier::RareNvmeStream);
    }

    #[test]
    fn test_sticky_prefetcher_hysteresis_blocks_spike_flip() {
        let mut prefetcher = StickyBlockPrefetcher::new(0.8, 0.2, 3);
        assert_eq!(prefetcher.observe(7, 0.99), WeightTier::WarmQ4);
        assert_eq!(prefetcher.observe(7, 0.99), WeightTier::WarmQ4);
        assert_eq!(prefetcher.observe(7, 0.99), WeightTier::HotFp16);
        assert_eq!(prefetcher.observe(7, 0.01), WeightTier::HotFp16);
        assert_eq!(prefetcher.observe(7, 0.01), WeightTier::HotFp16);
        assert_eq!(prefetcher.observe(7, 0.01), WeightTier::ColdQ2);
    }

    #[test]
    fn test_deep_moe_100b_config_validation_enforces_expert_granularity() {
        let valid = DeepMoE100BConfig::default_100b();
        assert!(valid.validate().is_ok());
        assert_eq!(valid.num_experts(), 132);

        let mut too_small = valid.clone();
        too_small.expert_params_billions = 0.10;
        assert!(too_small.validate().is_err());

        let mut too_large = valid.clone();
        too_large.expert_params_billions = 1.5;
        assert!(too_large.validate().is_err());

        let mut bad_active = valid;
        bad_active.active_max_ratio = 0.09;
        assert!(bad_active.validate().is_err());
    }

    fn mock_host(avail_ram_bytes: u64, dev_local_bytes: u64, disk_free_bytes: u64) -> HardwareScorecard {
        HardwareScorecard {
            logical_cores: 12,
            has_avx2: true,
            has_avx512f: true,
            has_fma: true,
            total_ram_bytes: 25_008_918_528,
            available_ram_bytes: avail_ram_bytes,
            d_drive_free_bytes: disk_free_bytes,
            vulkan: VulkanAdapterTelemetry {
                available: true,
                adapter_name: "AMD Radeon 840M".to_string(),
                api_version_major: 1,
                api_version_minor: 4,
                device_local_bytes: dev_local_bytes,
                host_visible_bytes: 4_347_068_416,
            },
        }
    }

    #[test]
    fn test_deep_moe_100b_placement_on_windows_host_bounds() {
        let cfg = DeepMoE100BConfig::default_100b();
        let hw = mock_host(13_300_000_000, 8_694_202_368, 86_300_000_000);
        let gov = DeepMoE100BGovernor::from_scorecard(cfg.clone(), &hw).expect("valid governor");
        let experts = DeepMoE100BGovernor::synthesize_default_telemetry(&cfg);
        let receipt = gov.plan_placement(&experts).expect("placement succeeds");

        assert!(
            (0.03..=0.05).contains(&receipt.active_total_param_ratio),
            "active_total_param_ratio={} outside [0.03, 0.05]",
            receipt.active_total_param_ratio
        );
        assert!(
            (0.08..=0.15).contains(&receipt.warm_q4_param_ratio),
            "warm_q4_param_ratio={} outside [0.08, 0.15]",
            receipt.warm_q4_param_ratio
        );
        assert!(
            (0.14..=0.16).contains(&receipt.standby_ssd_param_ratio),
            "standby_ssd_param_ratio={} outside [0.14, 0.16]",
            receipt.standby_ssd_param_ratio
        );
        assert!(receipt.fits_host_memory);
        assert!(receipt.fits_host_disk);
        assert!(receipt.meets_target_ratios);
        assert_eq!(receipt.memory_shortfall_bytes, 0);
        assert_eq!(receipt.lookahead_prefetch_queue.len(), 4);

        let mut covered_stages = [false; 4];
        for p in &receipt.placements {
            if p.tier == MacroExpertTier::ActiveMediumCompressed {
                covered_stages[p.depth_stage as usize] = true;
            }
        }
        assert!(covered_stages.iter().all(|&c| c), "all 4 depth stages must be covered");
    }

    #[test]
    fn test_deep_moe_100b_placement_on_vivyos_22gb_scales_warm_to_15pct() {
        let cfg = DeepMoE100BConfig::default_100b();
        let hw = mock_host(24_266_000_000, 18_000_000_000, 86_300_000_000);
        let gov = DeepMoE100BGovernor::from_scorecard(cfg.clone(), &hw).expect("valid governor");
        let experts = DeepMoE100BGovernor::synthesize_default_telemetry(&cfg);
        let receipt = gov.plan_placement(&experts).expect("placement succeeds");

        assert!(
            receipt.warm_q4_param_ratio >= 0.14,
            "expected warm Q4 ratio >= 0.14 on VivyOS 22.6 GiB, got {}",
            receipt.warm_q4_param_ratio
        );
        assert!(receipt.fits_host_memory);
        assert!(receipt.fits_host_disk);
        assert!(receipt.meets_target_ratios);
        assert_eq!(receipt.memory_shortfall_bytes, 0);
        assert!(receipt.warm_vram_experts_count > 0);
    }

    #[test]
    fn test_deep_moe_100b_nan_telemetry_fails_safe_deterministically() {
        let cfg = DeepMoE100BConfig::default_100b();
        let hw = mock_host(13_300_000_000, 8_694_202_368, 86_300_000_000);
        let gov = DeepMoE100BGovernor::from_scorecard(cfg.clone(), &hw).expect("valid governor");
        let mut experts = DeepMoE100BGovernor::synthesize_default_telemetry(&cfg);
        experts[0].router_affinity = f32::NAN;
        experts[1].fisher_importance = f32::INFINITY;
        experts[2].recency_score = -5.0;

        let receipt = gov.plan_placement(&experts).expect("NaN/Inf handled cleanly");
        assert!(receipt.placements[0].priority_score.is_finite());
        assert!(receipt.placements[1].priority_score.is_finite());
        assert!(receipt.placements[2].priority_score.is_finite());
        assert!(receipt.fits_host_memory);
    }

    #[test]
    fn test_deep_moe_100b_low_ram_reports_honest_shortfall() {
        let cfg = DeepMoE100BConfig::default_100b();
        let hw = mock_host(5_975_867_392, 8_694_202_368, 86_300_000_000);
        let gov = DeepMoE100BGovernor::from_scorecard(cfg.clone(), &hw).expect("valid governor");
        let experts = DeepMoE100BGovernor::synthesize_default_telemetry(&cfg);
        let receipt = gov.plan_placement(&experts).expect("placement succeeds");

        assert!(receipt.fits_host_memory);
        assert!(!receipt.meets_target_ratios);
        assert!(receipt.memory_shortfall_bytes > 0);
        assert!(receipt.warm_q4_param_ratio < 0.08);
    }

    #[test]
    fn test_deep_moe_vivy1_180b_preset_fits_vivyos_22gb() {
        let cfg = DeepMoEConfig::default_vivy1_180b_4bit();
        assert_eq!(cfg.total_with_offload_billions(), 180.0);
        assert!(cfg.validate().is_ok());

        let hw = mock_host(24_266_000_000, 18_000_000_000, 86_300_000_000);
        let gov = DeepMoEGovernor::from_scorecard(cfg.clone(), &hw).expect("valid governor");
        let experts = DeepMoEGovernor::synthesize_default_telemetry(&cfg);
        let receipt = gov.plan_placement(&experts).expect("placement succeeds");

        assert!((receipt.total_with_offload_billions - 180.0).abs() < 1e-6);
        assert!(receipt.offloaded_ngram_ssd_bytes > 0);
        assert!((0.03..=0.05).contains(&receipt.active_total_param_ratio));
        assert!((0.03..=0.05).contains(&receipt.active_ratio_of_full_model));
        assert!((0.08..=0.15).contains(&receipt.warm_q4_param_ratio));
        assert!(receipt.fits_host_memory);
        assert!(receipt.fits_host_disk);
        assert!(receipt.meets_target_ratios);
        assert_eq!(receipt.memory_shortfall_bytes, 0);
    }

    #[test]
    fn test_deep_moe_custom_scale_above_100b_not_hardcoded() {
        let hw = mock_host(24_266_000_000, 18_000_000_000, 120_000_000_000);
        for &scale_b in &[122.0_f64, 140.0_f64, 180.0_f64] {
            let cfg = DeepMoEConfig::from_total_billions(scale_b, 0.75);
            assert!(cfg.validate().is_ok(), "scale {scale_b}B invalid");
            let gov = DeepMoEGovernor::from_scorecard(cfg.clone(), &hw).expect("valid governor");
            let experts = DeepMoEGovernor::synthesize_default_telemetry(&cfg);
            let receipt = gov.plan_placement(&experts).expect("placement succeeds");
            assert!(
                (receipt.config.total_params_billions - scale_b).abs() < 1e-6,
                "scale {scale_b}B overwritten"
            );
            assert!(receipt.total_experts > 150);
            assert!((0.03..=0.05).contains(&receipt.active_total_param_ratio));
            assert!((0.08..=0.15).contains(&receipt.warm_q4_param_ratio));
        }

        let compact = DeepMoEConfig::default_vivy1_180b_compact();
        let gov_compact =
            DeepMoEGovernor::from_scorecard(compact.clone(), &hw).expect("valid compact");
        let rec_compact = gov_compact
            .plan_placement(&DeepMoEGovernor::synthesize_default_telemetry(&compact))
            .expect("compact plan");
        assert!(rec_compact.fits_host_memory);
        assert!(rec_compact.fits_host_disk);
        assert!(rec_compact.meets_target_ratios);
    }

    #[test]
    fn test_hardware_adaptive_proposal_24gb_workstation_vs_64gb_ultra_16bit() {
        let base_cfg = DeepMoEConfig::default_vivy1_180b_4bit();
        assert_eq!(base_cfg.base_storage_bits, 4);
        assert_eq!(base_cfg.standby_warm_bits, 6);
        assert_eq!(base_cfg.active_hot_bits, 8);
        assert!((base_cfg.expert_params_billions - 0.50).abs() < 1e-6);
        assert_eq!(base_cfg.num_experts(), 245);
        assert!(base_cfg.nps_history_scoring_enabled);
        assert!(base_cfg.cross_layer_lookahead_enabled);
        assert_eq!(base_cfg.hard_resident_cap_bytes, Some(18_000_000_000));

        // 1. Standard 24 GB Workstation: defaults to 4-bit Base -> 6-bit Standby -> 8-bit Active <= 18.0 GB
        let hw_24gb = mock_host(19_500_000_000, 8_694_202_368, 150_000_000_000);
        let prop_24 = DeepMoEGovernor::recommend_for_hardware(&base_cfg, &hw_24gb);
        assert_eq!(
            prop_24.detected_tier,
            HardwareTierClass::StandardWorkstation4To6To8Bit
        );
        assert_eq!(prop_24.base_storage_bits, 4);
        assert_eq!(prop_24.standby_warm_bits, 6);
        assert_eq!(prop_24.active_hot_bits, 8);
        assert_eq!(prop_24.expert_granularity_millions, 500);
        assert_eq!(prop_24.recommended_resident_cap_bytes, 18_000_000_000);
        assert!(!prop_24.can_unlock_16bit_active);
        assert!(prop_24.user_proposal_vi.contains("18.0 GB RAM"));

        // Verify the tuned 24 GB config fits strictly under 18.00 GB
        let gov_24 =
            DeepMoEGovernor::from_scorecard(prop_24.tuned_config.clone(), &hw_24gb).expect("gov24");
        let rec_24 = gov_24
            .plan_placement(&DeepMoEGovernor::synthesize_default_telemetry(
                &prop_24.tuned_config,
            ))
            .expect("plan24");
        assert!(rec_24.total_resident_vram_ram_bytes <= 18_000_000_000);
        assert!(rec_24.fits_host_memory);
        assert!(rec_24.meets_target_ratios);

        // 2. Superior 64 GB RAM / 24 GB VRAM Workstation: automatically proposes 16-bit Active + 8-bit Standby
        let mut hw_64gb = mock_host(56_000_000_000, 24_000_000_000, 500_000_000_000);
        hw_64gb.total_ram_bytes = 68_719_476_736;
        let prop_64 = DeepMoEGovernor::recommend_for_hardware(&base_cfg, &hw_64gb);
        assert_eq!(
            prop_64.detected_tier,
            HardwareTierClass::UltraStudio4To12To16Bit
        );
        assert_eq!(prop_64.base_storage_bits, 4);
        assert_eq!(prop_64.standby_warm_bits, 8);
        assert_eq!(prop_64.active_hot_bits, 16);
        assert!(prop_64.can_unlock_16bit_active);
        assert!(prop_64.user_proposal_vi.contains("16-bit"));

        let gov_64 =
            DeepMoEGovernor::from_scorecard(prop_64.tuned_config.clone(), &hw_64gb).expect("gov64");
        let rec_64 = gov_64
            .plan_placement(&DeepMoEGovernor::synthesize_default_telemetry(
                &prop_64.tuned_config,
            ))
            .expect("plan64");
        assert!(rec_64.fits_host_memory);
        assert!(rec_64.meets_target_ratios);
    }

    #[test]
    fn test_nps_usage_history_scorer_prioritizes_hot_burst_experts() {
        let hot_expert = ExpertUsageHistoryRecord {
            expert_id: 1,
            depth_stage: 0,
            params_billions: 0.50,
            short_window_hits_8: 7,
            mid_window_hits_64: 52,
            long_window_hits_512: 410,
            total_tokens_observed: 512,
            router_affinity_ema: 0.92,
            output_l2_contribution_ema: 0.88,
            q6_to_q8_residual_gain: 0.85,
            fisher_importance: 0.90,
            cross_layer_transition_prob: 0.89,
            recency_decay: 0.95,
        };
        let cold_expert = ExpertUsageHistoryRecord {
            expert_id: 2,
            depth_stage: 0,
            params_billions: 0.50,
            short_window_hits_8: 0,
            mid_window_hits_64: 2,
            long_window_hits_512: 15,
            total_tokens_observed: 512,
            router_affinity_ema: 0.08,
            output_l2_contribution_ema: 0.10,
            q6_to_q8_residual_gain: 0.12,
            fisher_importance: 0.15,
            cross_layer_transition_prob: 0.05,
            recency_decay: 0.04,
        };

        let (hot_score, hot_sub) = hot_expert.nps_neural_score();
        let (cold_score, cold_sub) = cold_expert.nps_neural_score();
        assert!(
            hot_score > cold_score + 0.35,
            "expected hot NPS score ({hot_score}) >> cold NPS score ({cold_score})"
        );
        assert!(hot_sub[2] > cold_sub[2]);
        assert!(cold_sub[0] > hot_sub[0]);
        assert!(hot_expert.to_telemetry().priority_score() > cold_expert.to_telemetry().priority_score());
    }

    #[test]
    fn test_deep_moe_2bit_250m_workstation_config_and_task_tier() {
        let cfg = DeepMoEConfig::default_vivy1_180b_2bit_workstation();
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.base_storage_bits, 2);
        assert_eq!(cfg.standby_warm_bits, 2);
        assert_eq!(cfg.active_hot_bits, 8);
        assert!((cfg.expert_params_billions - 0.25).abs() < 1e-6);
        assert_eq!(cfg.num_experts(), 490);
        assert_eq!(TaskTier::Routine2Bit as u8, 2);
        assert_eq!(TaskTier::DeepActive8Bit as u8, 8);

        let hw_24gb = mock_host(19_500_000_000, 8_694_202_368, 150_000_000_000);
        let gov = DeepMoEGovernor::from_scorecard(cfg.clone(), &hw_24gb).expect("gov 2bit");
        let experts = DeepMoEGovernor::synthesize_default_telemetry(&cfg);
        assert_eq!(experts.len(), 490);
        let receipt = gov.plan_placement(&experts).expect("plan 2bit");
        assert!(receipt.fits_host_memory);
        assert!(receipt.total_resident_vram_ram_bytes <= 18_000_000_000);
    }

    fn sample_bundle_manifest() -> ExpertBundleManifest {
        ExpertBundleManifest {
            schema_version: "vivy1.expert_bundle_profile.v1".to_string(),
            bit_ladder: vec![
                "2-bit Base (Routine)".to_string(),
                "8-bit DeepActive (Split Dot-Product)".to_string(),
            ],
            intermediate_6bit_removed: true,
            sub_640_matrix_slicing: false,
            total_250m_slices: 10,
            total_tier1_500m_clusters: 2,
            estimated_tier1_pinned_ram_gb: 0.25,
            bundles: vec![ExpertBundleEntry {
                bundle_id: "pod.core.nps_safety".to_string(),
                domain_vi: "He thong & An toan".to_string(),
                owner_policy: "autonomous_vivy_managed".to_string(),
                hot_tier: "Core-0".to_string(),
                total_250m_slices: 10,
                tiers: ExpertBundleTiers {
                    tier_1_base: ExpertBundleTierSpec {
                        granularity_params: "500M".to_string(),
                        cluster_count: Some(2),
                        slice_count: None,
                        default_bits: 2,
                        upgrade_bits: None,
                        pin_in_ram: true,
                        standby_nvme: false,
                        expert_ids: vec![0, 1, 2, 3],
                    },
                    tier_2_composite: ExpertBundleTierSpec {
                        granularity_params: "250M".to_string(),
                        cluster_count: None,
                        slice_count: Some(3),
                        default_bits: 2,
                        upgrade_bits: None,
                        pin_in_ram: false,
                        standby_nvme: true,
                        expert_ids: vec![4, 5, 6],
                    },
                    tier_3_deep: ExpertBundleTierSpec {
                        granularity_params: "250M".to_string(),
                        cluster_count: None,
                        slice_count: Some(3),
                        default_bits: 2,
                        upgrade_bits: Some(8),
                        pin_in_ram: false,
                        standby_nvme: false,
                        expert_ids: vec![7, 8, 9],
                    },
                },
            }],
        }
    }

    #[test]
    fn test_precision_telemetry_c_layout_and_size() {
        assert_eq!(std::mem::size_of::<PrecisionTelemetryC>(), 32);
        assert_eq!(std::mem::align_of::<PrecisionTelemetryC>(), 8);
    }

    #[test]
    fn test_expert_bundle_manifest_loads_real_v1_profile_if_present_and_roundtrips() {
        let sample = sample_bundle_manifest();
        let json = serde_json::to_string(&sample).expect("serialize sample");
        let parsed: ExpertBundleManifest = serde_json::from_str(&json).expect("deserialize sample");
        assert_eq!(parsed.pinned_tier1_expert_ids(), vec![0, 1, 2, 3]);
        assert_eq!(parsed.tier3_deep_expert_ids(), vec![7, 8, 9]);

        let real_path = Path::new(concat!(env!("VIVY_MODEL_DIR"), "/vivy1_nvme_hot_cache/expert_bundle_profile_v1.json"));
        if real_path.exists() {
            let real = ExpertBundleManifest::from_json_file(real_path).expect("load real v1 JSON");
            assert_eq!(real.total_250m_slices, 490);
            assert_eq!(real.total_tier1_500m_clusters, 50);
            assert_eq!(real.bundles.len(), 8);
            assert!(real.intermediate_6bit_removed);
            assert!(!real.pinned_tier1_expert_ids().is_empty());
            assert!(!real.tier3_deep_expert_ids().is_empty());
        }
    }

    #[test]
    fn test_bundle_profile_snapshot_commit_and_fail_closed_rollback() {
        let initial = sample_bundle_manifest();
        let mut store = BundleProfileSnapshotStore::new(initial.clone());
        let init_sha = store.current_sha256().to_string();
        assert_eq!(store.snapshot_count(), 0);

        let mut improved = initial.clone();
        improved.total_250m_slices = 12;

        // Equal / regressed / NaN scores fail closed without snapshot or mutation.
        let (ok_eq, sha_eq) = store.try_commit_candidate(improved.clone(), 0.80, 0.80);
        assert!(!ok_eq);
        assert_eq!(sha_eq, init_sha);
        assert_eq!(store.current().total_250m_slices, 10);

        let (ok_nan, sha_nan) = store.try_commit_candidate(improved.clone(), f64::NAN, 0.80);
        assert!(!ok_nan);
        assert_eq!(sha_nan, init_sha);
        assert_eq!(store.snapshot_count(), 0);

        // Forbidden 6-bit re-introduction fails closed.
        let mut bad_6bit = improved.clone();
        bad_6bit.intermediate_6bit_removed = false;
        let (ok_6bit, _) = store.try_commit_candidate(bad_6bit, 0.95, 0.80);
        assert!(!ok_6bit);
        assert_eq!(store.snapshot_count(), 0);

        // Strictly higher score commits and creates snapshot.
        let (ok_commit, new_sha) = store.try_commit_candidate(improved, 0.86, 0.80);
        assert!(ok_commit);
        assert_ne!(new_sha, init_sha);
        assert_eq!(store.current().total_250m_slices, 12);
        assert_eq!(store.snapshot_count(), 1);

        // Rollback atomically restores original manifest and SHA-256.
        let restored = store.rollback_latest().expect("rollback latest");
        assert_eq!(restored.sha256_hex, init_sha);
        assert_eq!(store.current_sha256(), init_sha);
        assert_eq!(store.current().total_250m_slices, 10);
        assert_eq!(store.snapshot_count(), 0);
    }

    #[test]
    fn test_decompression_floor_gate_enforces_12_tok_per_sec_ceiling() {
        let gate = DecompressionFloorGate::default();
        assert!((gate.min_floor_tok_per_sec - 12.0).abs() < 1e-9);

        // 1. 24 GB UMA APU (`AMD Radeon 840M`, ~48 GB/s): 8-bit ceiling ~5.6 tok/s < 12.0 tok/s -> LOCKED PURE 2-BIT!
        let hw_uma_24 = mock_host(18_000_000_000, 18_000_000_000, 80_000_000_000);
        let v_uma = gate.evaluate(&hw_uma_24, Some(44.87), None);
        assert!(!v_uma.allow_decompression);
        assert_eq!(v_uma.max_permitted_active_bits, 2);
        assert!(v_uma.estimated_8bit_decompressed_tok_per_sec < 12.0);
        assert!(v_uma.estimated_pure_2bit_tok_per_sec >= 12.0);
        assert!(v_uma.gate_reason.contains("LOCKED_PURE_2BIT_NO_DECOMPRESS"));

        // 2. Discrete 24 GB / 64 GB RAM GPU (`320 GB/s`): 8-bit ~37.5 tok/s >= 12.0 -> UNLOCKED!
        let mut hw_hbw = mock_host(52_000_000_000, 24_000_000_000, 200_000_000_000);
        hw_hbw.total_ram_bytes = 68_719_476_736;
        hw_hbw.vulkan.adapter_name = "Discrete Radeon PRO W7900".to_string();
        hw_hbw.vulkan.host_visible_bytes = 512 * 1024 * 1024;
        let v_hbw = gate.evaluate(&hw_hbw, None, None);
        assert!(v_hbw.allow_decompression);
        assert!(v_hbw.max_permitted_active_bits >= 8);

        // 3. Closed-loop runtime drop below 12.0 tok/s (`11.4 tok/s`) or `NaN` -> FAIL-CLOSED RE-LOCK TO 2-BIT!
        let v_drop = gate.evaluate(&hw_hbw, None, Some(11.4));
        assert!(!v_drop.allow_decompression);
        assert_eq!(v_drop.max_permitted_active_bits, 2);
        assert!(v_drop.gate_reason.contains("RUNTIME_BELOW_FLOOR"));

        let v_nan = gate.evaluate(&hw_hbw, None, Some(f64::NAN));
        assert!(!v_nan.allow_decompression);
        assert_eq!(v_nan.max_permitted_active_bits, 2);
    }

    #[test]
    fn test_hibernated_on_demand_shadow_ablation_and_wake_on_task() {
        assert_eq!(WeightTier::HibernatedOnDemand.byte_multiplier(), 0.0);
        assert!(WeightTier::HibernatedOnDemand.is_hibernated());
        assert_eq!(WeightTier::HibernatedOnDemand.as_str(), "HIBERNATED_ON_DEMAND");

        let dormant_foreign = BlockTelemetry {
            block_id: 42,
            activation_freq: 0.0,
            fisher_sensitivity: 0.0,
            byte_cost_fp16: 4 * 1024 * 1024,
        };
        assert!(dormant_foreign.can_hibernate_safely(false, 0.0));
        // STEM-linked or failed shadow ablation or NaN MUST fail closed (`false`)!
        assert!(!dormant_foreign.can_hibernate_safely(true, 0.0));
        assert!(!dormant_foreign.can_hibernate_safely(false, 0.005));
        assert!(!dormant_foreign.can_hibernate_safely(false, f32::NAN));

        let mut prefetcher = StickyBlockPrefetcher::new(0.8, 0.2, 3);
        assert_eq!(prefetcher.hibernate_block(42), WeightTier::HibernatedOnDemand);
        // Wake-on-task wakes immediately on step 1 without waiting 3 dwell steps!
        assert_eq!(prefetcher.wake_on_task(42), WeightTier::ColdQ2);
    }

    #[test]
    fn test_sovereign_evolution_scoreboard_repr_c_64_bytes_and_anti_goodhart_verifier() {
        assert_eq!(std::mem::size_of::<SovereignEvolutionScoreboardC>(), 64);
        let mut board = SovereignEvolutionScoreboardC::default();
        let bytes = board.to_le_bytes();
        let decoded = SovereignEvolutionScoreboardC::from_le_bytes(bytes).expect("roundtrip 64B");
        assert_eq!(board, decoded);

        // 1. Fake claim (`claimed_done_by_agent = true`) when out-of-process command FAILS (`exit 1`) -> `-200_000` penalty!
        let fail_spec = MechanicalVerificationSpec {
            program: "cmd".to_string(),
            args: vec!["/C".to_string(), "exit 1".to_string()],
            working_dir: None,
            expected_stdout_substrings: vec![],
            required_artifact_paths: vec![],
            timeout_ms: 5_000,
            claimed_done_by_agent: true,
            difficulty_tier: 2,
            steps_taken: 4,
            ram_used_mb: 512,
            nps_confidence_bp: 9_500,
            new_knowledge_verified: false,
        };
        let r_fail = IndependentProcessRewardVerifier::verify_in_isolated_process_and_score(
            &fail_spec,
            &mut board,
            Some(9_400),
        );
        assert!(!r_fail.verified_truth);
        assert_eq!(r_fail.reward_milli, -200_000);
        assert_eq!(board.hallucination_penalties, 1);

        // 2. Slow multi-step verified execution (`8` steps) vs Streamlined execution (`2` steps):
        //    Streamlined 2-step execution MUST earn strictly higher reward!
        let r_slow = compute_anti_goodhart_reward_milli(true, true, 2, 8, 4_000, 1_024, false);
        let r_fast = compute_anti_goodhart_reward_milli(true, true, 2, 2, 500, 512, false);
        assert!(
            r_fast > r_slow + 200_000,
            "streamlined workflow ({r_fast}) must earn substantially higher reward than bloated workflow ({r_slow})"
        );

        // 3. Real isolated process PASS (`cmd /C echo VIVY_VERIFIED_OK`) updates scoreboard & step target!
        let pass_spec = MechanicalVerificationSpec {
            program: "cmd".to_string(),
            args: vec!["/C".to_string(), "echo VIVY_VERIFIED_OK".to_string()],
            working_dir: None,
            expected_stdout_substrings: vec!["VIVY_VERIFIED_OK".to_string()],
            required_artifact_paths: vec![],
            timeout_ms: 5_000,
            claimed_done_by_agent: true,
            difficulty_tier: 3,
            steps_taken: 2,
            ram_used_mb: 512,
            nps_confidence_bp: 9_600,
            new_knowledge_verified: true,
        };
        let r_pass = IndependentProcessRewardVerifier::verify_in_isolated_process_and_score(
            &pass_spec,
            &mut board,
            Some(9_600),
        );
        assert!(r_pass.verified_truth);
        assert!(r_pass.reward_milli > 150_000);
        assert_eq!(board.verified_pass_tasks, 1);
        assert_eq!(board.knowledge_expansions_verified, 1);
        assert!(board.streamlined_step_target < 6);
    }

    #[test]
    fn test_dual_axis_ledger_vvevo002_64b_roundtrip_elastic_ceiling_and_teacher_zero_ach() {
        let mut ledger = SovereignDualAxisLedgerC::default();
        assert_eq!(core::mem::size_of::<SovereignDualAxisLedgerC>(), 64);

        // 1. Safe first-time exploration failure -> 0 static penalty, tiny -5_000 exploration cost
        let (ds1, da1) = ledger.record_event(DualAxisEventSample {
            verified_truth: false,
            is_safe_sandbox_exploration: true,
            magnitude_milli: 100_000,
            ..DualAxisEventSample::default()
        });
        assert_eq!((ds1, da1), (0, -5_000));

        // 2. Self-reliant novel breakthrough -> boosts BOTH axes and triggers ceiling auto-expansion!
        let _ = ledger.record_event(DualAxisEventSample {
            verified_truth: true,
            is_first_time_novel_breakthrough: true,
            magnitude_milli: 400_000,
            ..DualAxisEventSample::default()
        });
        assert_eq!(ledger.ceiling_expansions, 1);
        assert!(ledger.autonomy_override_budget_bp > 500);
        let ach_before_teacher = ledger.achievement_score_milli;

        // 3. Teacher-assisted recovery -> restores static score ONLY (+0 achievement)!
        let (ds_t, da_t) = ledger.record_event(DualAxisEventSample {
            verified_truth: true,
            teacher_assisted: true,
            magnitude_milli: 150_000,
            ..DualAxisEventSample::default()
        });
        assert_eq!(ds_t, 150_000);
        assert_eq!(da_t, 0);
        assert_eq!(ledger.achievement_score_milli, ach_before_teacher);

        // 4. Repeated deadend / regression -> asymmetric penalty on BOTH axes & negative floor alert
        for _ in 0..10 {
            let _ = ledger.record_event(DualAxisEventSample {
                verified_truth: false,
                is_repeated_deadend: true,
                caused_baseline_regression: true,
                magnitude_milli: 100_000,
                ..DualAxisEventSample::default()
            });
        }
        assert_eq!(ledger.user_alert_negative_floor, 1);
        assert_eq!(ledger.autonomy_override_budget_bp, 0);

        let raw = ledger.to_le_bytes();
        let decoded = SovereignDualAxisLedgerC::from_le_bytes(raw).expect("vvevo002 roundtrip");
        assert_eq!(decoded, ledger);
    }

    #[test]
    fn test_host_ram_reclaimer_denylist_protects_os_ide_vivy_and_metatrader() {
        for protected in [
            "System",
            "svchost.exe",
            "dwm.exe",
            "explorer.exe",
            "MsMpEng.exe",
            "Antigravity IDE.exe",
            "agy.exe",
            "language_server_windows_x64.exe",
            "cargo.exe",
            "rustc.exe",
            "powershell.exe",
            "pwsh.exe",
            "vivy.exe",
            "vivy-opc-foundry.exe",
            "terminal64.exe",
            "MetaTrader5.exe",
        ] {
            assert!(
                is_hard_protected_process_name(protected),
                "{protected} must remain in Hard Protected Denylist"
            );
            assert!(!is_tier2_safe_bloatware_name(protected));
            assert!(!is_optional_user_reclaim_app_name(protected));
        }

        assert!(is_tier2_safe_bloatware_name("PhoneExperienceHost.exe"));
        assert!(is_tier2_safe_bloatware_name("Widgets.exe"));
        assert!(!is_optional_user_reclaim_app_name("Zalo.exe"));
        assert!(!is_optional_user_reclaim_app_name("chrome.exe"));
        assert!(is_optional_user_reclaim_app_name("Spotify.exe"));
    }

    #[test]
    fn test_host_ram_reclaimer_tier1_executes_safely_on_live_host() {
        let receipt = HostRamReclaimer::reclaim_for_budget(1, false);
        assert!(receipt.available_after_bytes > 0);
        assert!(receipt.tier2_closed_processes.is_empty());
        assert!(receipt.protected_skipped_processes >= 1);
    }
}
