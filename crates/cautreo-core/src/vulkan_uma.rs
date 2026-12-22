//! Zero-Dependency Dynamic `Vulkan 1.3 / 1.4 UMA` Compute Engine (`vulkan_uma`).
//!
//! Executes coalesced `Wave64` (`local_size_x = 64`) `FP16 -> FP32` Matrix-Vector & Matrix-Matrix
//! (`Y = X * W_f16^T`) dispatches directly on `AMD Radeon 840M` (RDNA 3.5) / discrete Vulkan GPUs:
//! - Dynamic `vulkan-1.dll` / `libvulkan.so.1` FFI via `libloading` (`0` external SDK build dependencies).
//! - Programmatic Khronos SPIR-V 1.0 compute shader builder (`GLSL.std.450::UnpackHalf2x16` + `OpDot`
//!   + 64-thread workgroup LDS reduction).
//! - Zero-Copy Unified Memory (`DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT` for `1.184 GiB` `lm_head`
//!   weights and input activations; `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` for `40 µs` CPU output readback).

use std::ffi::{c_char, c_void, CStr};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{bail, Result};

const VK_SUCCESS: i32 = 0;
const VK_INCOMPLETE: i32 = 5;

const VK_STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
const VK_STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
const VK_STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;

const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;
const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x0000_0020;
const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;

const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x0000_0001;
const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x0000_0002;
const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x0000_0004;
const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: u32 = 0x0000_0008;

const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
const VK_SHADER_STAGE_COMPUTE_BIT: u32 = 0x0000_0020;
const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x0000_0002;
const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x0000_0001;

const VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT: u32 = 0x0000_0800;
const VK_PIPELINE_STAGE_HOST_BIT: u32 = 0x0000_4000;
const VK_ACCESS_SHADER_WRITE_BIT: u32 = 0x0000_0040;
const VK_ACCESS_HOST_READ_BIT: u32 = 0x0000_2000;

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
struct VkQueueFamilyProperties {
    queue_flags: u32,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_transfer_granularity: [u32; 3],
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

#[repr(C)]
struct VkDeviceQueueCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
    queue_count: u32,
    p_queue_priorities: *const f32,
}

#[repr(C)]
struct VkDeviceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_create_info_count: u32,
    p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
    p_enabled_features: *const c_void,
}

#[repr(C)]
struct VkBufferCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    size: u64,
    usage: u32,
    sharing_mode: u32,
    queue_family_index_count: u32,
    p_queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkMemoryRequirements {
    size: u64,
    alignment: u64,
    memory_type_bits: u32,
}

#[repr(C)]
struct VkMemoryAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    allocation_size: u64,
    memory_type_index: u32,
}

#[repr(C)]
struct VkShaderModuleCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    code_size: usize,
    p_code: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorSetLayoutBinding {
    binding: u32,
    descriptor_type: u32,
    descriptor_count: u32,
    stage_flags: u32,
    p_immutable_samplers: *const c_void,
}

#[repr(C)]
struct VkDescriptorSetLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    binding_count: u32,
    p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
struct VkPushConstantRange {
    stage_flags: u32,
    offset: u32,
    size: u32,
}

#[repr(C)]
struct VkPipelineLayoutCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    set_layout_count: u32,
    p_set_layouts: *const u64,
    push_constant_range_count: u32,
    p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
struct VkPipelineShaderStageCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: u32,
    module: u64,
    p_name: *const c_char,
    p_specialization_info: *const c_void,
}

#[repr(C)]
struct VkComputePipelineCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    stage: VkPipelineShaderStageCreateInfo,
    layout: u64,
    base_pipeline_handle: u64,
    base_pipeline_index: i32,
}

#[repr(C)]
struct VkDescriptorPoolSize {
    ty: u32,
    descriptor_count: u32,
}

#[repr(C)]
struct VkDescriptorPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    max_sets: u32,
    pool_size_count: u32,
    p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
struct VkDescriptorSetAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    descriptor_pool: u64,
    descriptor_set_count: u32,
    p_set_layouts: *const u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct VkDescriptorBufferInfo {
    buffer: u64,
    offset: u64,
    range: u64,
}

#[repr(C)]
struct VkWriteDescriptorSet {
    s_type: u32,
    p_next: *const c_void,
    dst_set: u64,
    dst_binding: u32,
    dst_array_element: u32,
    descriptor_count: u32,
    descriptor_type: u32,
    p_image_info: *const c_void,
    p_buffer_info: *const VkDescriptorBufferInfo,
    p_texel_buffer_view: *const c_void,
}

#[repr(C)]
struct VkCommandPoolCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    queue_family_index: u32,
}

#[repr(C)]
struct VkCommandBufferAllocateInfo {
    s_type: u32,
    p_next: *const c_void,
    command_pool: u64,
    level: u32,
    command_buffer_count: u32,
}

#[repr(C)]
struct VkCommandBufferBeginInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
    p_inheritance_info: *const c_void,
}

#[repr(C)]
struct VkMemoryBarrier {
    s_type: u32,
    p_next: *const c_void,
    src_access_mask: u32,
    dst_access_mask: u32,
}

#[repr(C)]
struct VkSubmitInfo {
    s_type: u32,
    p_next: *const c_void,
    wait_semaphore_count: u32,
    p_wait_semaphores: *const u64,
    p_wait_dst_stage_mask: *const u32,
    command_buffer_count: u32,
    p_command_buffers: *const *mut c_void,
    signal_semaphore_count: u32,
    p_signal_semaphores: *const u64,
}

#[repr(C)]
struct VkFenceCreateInfo {
    s_type: u32,
    p_next: *const c_void,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemmPushConstantsC {
    rows: u32,
    half_pairs: u32,
    tokens: u32,
    vnni_align: u32,
}

type PfnCreateInstance =
    unsafe extern "system" fn(*const VkInstanceCreateInfo, *const c_void, *mut *mut c_void) -> i32;
type PfnDestroyInstance = unsafe extern "system" fn(*mut c_void, *const c_void);
type PfnEnumeratePhysicalDevices =
    unsafe extern "system" fn(*mut c_void, *mut u32, *mut *mut c_void) -> i32;
type PfnGetPhysicalDeviceProperties = unsafe extern "system" fn(*mut c_void, *mut u8);
type PfnGetPhysicalDeviceMemoryProperties =
    unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceMemoryProperties);
type PfnGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "system" fn(*mut c_void, *mut u32, *mut VkQueueFamilyProperties);
type PfnCreateDevice = unsafe extern "system" fn(
    *mut c_void,
    *const VkDeviceCreateInfo,
    *const c_void,
    *mut *mut c_void,
) -> i32;
type PfnDestroyDevice = unsafe extern "system" fn(*mut c_void, *const c_void);
type PfnGetDeviceQueue = unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void);
type PfnCreateBuffer =
    unsafe extern "system" fn(*mut c_void, *const VkBufferCreateInfo, *const c_void, *mut u64) -> i32;
type PfnDestroyBuffer = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
type PfnGetBufferMemoryRequirements =
    unsafe extern "system" fn(*mut c_void, u64, *mut VkMemoryRequirements);
type PfnAllocateMemory = unsafe extern "system" fn(
    *mut c_void,
    *const VkMemoryAllocateInfo,
    *const c_void,
    *mut u64,
) -> i32;
type PfnFreeMemory = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
type PfnBindBufferMemory = unsafe extern "system" fn(*mut c_void, u64, u64, u64) -> i32;
type PfnMapMemory =
    unsafe extern "system" fn(*mut c_void, u64, u64, u64, u32, *mut *mut c_void) -> i32;
type PfnUnmapMemory = unsafe extern "system" fn(*mut c_void, u64);
type PfnCreateShaderModule = unsafe extern "system" fn(
    *mut c_void,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut u64,
) -> i32;
type PfnDestroyShaderModule = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
type PfnCreateDescriptorSetLayout = unsafe extern "system" fn(
    *mut c_void,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut u64,
) -> i32;
type PfnDestroyDescriptorSetLayout = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
type PfnCreatePipelineLayout = unsafe extern "system" fn(
    *mut c_void,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut u64,
) -> i32;
type PfnDestroyPipelineLayout = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
type PfnCreateComputePipelines = unsafe extern "system" fn(
    *mut c_void,
    u64,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut u64,
) -> i32;
type PfnDestroyPipeline = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
type PfnCreateDescriptorPool = unsafe extern "system" fn(
    *mut c_void,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut u64,
) -> i32;
type PfnDestroyDescriptorPool = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
type PfnAllocateDescriptorSets =
    unsafe extern "system" fn(*mut c_void, *const VkDescriptorSetAllocateInfo, *mut u64) -> i32;
type PfnUpdateDescriptorSets =
    unsafe extern "system" fn(*mut c_void, u32, *const VkWriteDescriptorSet, u32, *const c_void);
type PfnCreateCommandPool = unsafe extern "system" fn(
    *mut c_void,
    *const VkCommandPoolCreateInfo,
    *const c_void,
    *mut u64,
) -> i32;
type PfnDestroyCommandPool = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
type PfnAllocateCommandBuffers = unsafe extern "system" fn(
    *mut c_void,
    *const VkCommandBufferAllocateInfo,
    *mut *mut c_void,
) -> i32;
type PfnResetCommandBuffer = unsafe extern "system" fn(*mut c_void, u32) -> i32;
type PfnBeginCommandBuffer =
    unsafe extern "system" fn(*mut c_void, *const VkCommandBufferBeginInfo) -> i32;
type PfnEndCommandBuffer = unsafe extern "system" fn(*mut c_void) -> i32;
type PfnCmdBindPipeline = unsafe extern "system" fn(*mut c_void, u32, u64);
type PfnCmdBindDescriptorSets =
    unsafe extern "system" fn(*mut c_void, u32, u64, u32, u32, *const u64, u32, *const u32);
type PfnCmdPushConstants = unsafe extern "system" fn(*mut c_void, u64, u32, u32, u32, *const c_void);
type PfnCmdDispatch = unsafe extern "system" fn(*mut c_void, u32, u32, u32);
type PfnCmdPipelineBarrier = unsafe extern "system" fn(
    *mut c_void,
    u32,
    u32,
    u32,
    u32,
    *const VkMemoryBarrier,
    u32,
    *const c_void,
    u32,
    *const c_void,
);
type PfnCreateFence =
    unsafe extern "system" fn(*mut c_void, *const VkFenceCreateInfo, *const c_void, *mut u64) -> i32;
type PfnDestroyFence = unsafe extern "system" fn(*mut c_void, u64, *const c_void);
type PfnResetFences = unsafe extern "system" fn(*mut c_void, u32, *const u64) -> i32;
type PfnWaitForFences = unsafe extern "system" fn(*mut c_void, u32, *const u64, u32, u64) -> i32;
type PfnQueueSubmit =
    unsafe extern "system" fn(*mut c_void, u32, *const VkSubmitInfo, u64) -> i32;

struct VkFnTable {
    _lib: libloading::Library,
    destroy_instance: PfnDestroyInstance,
    destroy_device: PfnDestroyDevice,
    create_buffer: PfnCreateBuffer,
    destroy_buffer: PfnDestroyBuffer,
    get_buf_mem_reqs: PfnGetBufferMemoryRequirements,
    alloc_mem: PfnAllocateMemory,
    free_mem: PfnFreeMemory,
    bind_buf_mem: PfnBindBufferMemory,
    map_mem: PfnMapMemory,
    unmap_mem: PfnUnmapMemory,
    destroy_shader: PfnDestroyShaderModule,
    destroy_desc_layout: PfnDestroyDescriptorSetLayout,
    destroy_pipe_layout: PfnDestroyPipelineLayout,
    destroy_pipe: PfnDestroyPipeline,
    destroy_desc_pool: PfnDestroyDescriptorPool,
    update_desc_sets: PfnUpdateDescriptorSets,
    destroy_cmd_pool: PfnDestroyCommandPool,
    reset_cmd_buf: PfnResetCommandBuffer,
    begin_cmd_buf: PfnBeginCommandBuffer,
    end_cmd_buf: PfnEndCommandBuffer,
    cmd_bind_pipe: PfnCmdBindPipeline,
    cmd_bind_desc: PfnCmdBindDescriptorSets,
    cmd_push_const: PfnCmdPushConstants,
    cmd_dispatch: PfnCmdDispatch,
    cmd_barrier: PfnCmdPipelineBarrier,
    destroy_fence: PfnDestroyFence,
    reset_fences: PfnResetFences,
    wait_fences: PfnWaitForFences,
    queue_submit: PfnQueueSubmit,
}

fn spv_push(code: &mut Vec<u32>, opcode: u16, args: &[u32]) {
    let wc = (1 + args.len()) as u32;
    code.push((wc << 16) | u32::from(opcode));
    code.extend_from_slice(args);
}

fn spv_str(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    while !bytes.len().is_multiple_of(4) {
        bytes.push(0);
    }
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

/// Assemble a self-contained Khronos SPIR-V 1.0 Compute Shader (`LocalSize 64 1 1`)
/// computing `Out[t * rows + r] = dot(X[t], unpackHalf2x16(W[r]))` with coalesced Wave64 reads
/// and shared-memory (`Workgroup` LDS) parallel tree reduction.
#[must_use]
pub fn build_f16_gemm_spirv() -> Vec<u32> {
    // Fixed deterministic SPIR-V ID assignments:
    let id_glsl = 1u32;
    let id_main = 2u32;
    let id_wg_id = 3u32;
    let id_loc_id = 4u32;
    let id_var_w = 5u32;
    let id_var_x = 6u32;
    let id_var_out = 7u32;
    let id_var_pc = 8u32;
    let id_sdata = 9u32;

    let id_void = 10u32;
    let id_fn_void = 11u32;
    let id_bool = 12u32;
    let id_u32 = 13u32;
    let id_f32 = 14u32;
    let id_v2f32 = 15u32;
    let id_v3u32 = 16u32;

    let id_u0 = 17u32;
    let id_u1 = 18u32;
    let id_u2 = 19u32;
    let id_u4 = 20u32;
    let id_u8 = 21u32;
    let id_u16 = 22u32;
    let id_u32_c = 23u32;
    let id_u64_c = 24u32;
    let id_f0 = 25u32;
    let id_scope_wg = 26u32;
    let id_sem_wg = 27u32;

    let id_rt_u32 = 28u32;
    let id_st_w = 29u32;
    let id_ptr_uni_st_w = 30u32;
    let id_ptr_uni_u32 = 31u32;

    let id_rt_v2f32 = 32u32;
    let id_st_x = 33u32;
    let id_ptr_uni_st_x = 34u32;
    let id_ptr_uni_v2f32 = 35u32;

    let id_rt_f32 = 36u32;
    let id_st_out = 37u32;
    let id_ptr_uni_st_out = 38u32;
    let id_ptr_uni_f32 = 39u32;

    let id_st_pc = 40u32;
    let id_ptr_pc_st = 41u32;
    let id_ptr_pc_u32 = 42u32;

    let id_arr64_f32 = 43u32;
    let id_ptr_wg_arr64 = 44u32;
    let id_ptr_wg_f32 = 45u32;

    let id_ptr_in_v3u32 = 46u32;
    let id_ptr_in_u32 = 47u32;
    let id_ptr_fn_u32 = 48u32;
    let id_ptr_fn_f32 = 49u32;

    let mut next_id = 50u32;
    let mut alloc = || {
        let v = next_id;
        next_id += 1;
        v
    };
    let id_u32768 = alloc();

    let mut body: Vec<u32> = Vec::with_capacity(512);

    // 1. Capabilities, ExtInstImport, MemoryModel, EntryPoint, ExecutionMode
    spv_push(&mut body, 17, &[1]); // OpCapability Shader
    let mut ext_args = vec![id_glsl];
    ext_args.extend(spv_str("GLSL.std.450"));
    spv_push(&mut body, 11, &ext_args); // OpExtInstImport
    spv_push(&mut body, 14, &[0, 1]); // OpMemoryModel Logical GLSL450

    let mut ep_args = vec![5, id_main]; // GLCompute
    ep_args.extend(spv_str("main"));
    ep_args.push(id_wg_id);
    ep_args.push(id_loc_id);
    spv_push(&mut body, 15, &ep_args); // OpEntryPoint
    spv_push(&mut body, 16, &[id_main, 17, 64, 1, 1]); // OpExecutionMode LocalSize 64 1 1

    // 2. Decorations
    spv_push(&mut body, 71, &[id_wg_id, 11, 26]); // BuiltIn WorkgroupId
    spv_push(&mut body, 71, &[id_loc_id, 11, 27]); // BuiltIn LocalInvocationId

    spv_push(&mut body, 71, &[id_rt_u32, 6, 4]); // ArrayStride 4
    spv_push(&mut body, 71, &[id_st_w, 3]); // BufferBlock
    spv_push(&mut body, 72, &[id_st_w, 0, 35, 0]); // Offset 0
    spv_push(&mut body, 72, &[id_st_w, 0, 24]); // NonWritable
    spv_push(&mut body, 71, &[id_var_w, 34, 0]); // DescriptorSet 0
    spv_push(&mut body, 71, &[id_var_w, 33, 0]); // Binding 0

    spv_push(&mut body, 71, &[id_rt_v2f32, 6, 8]); // ArrayStride 8
    spv_push(&mut body, 71, &[id_st_x, 3]); // BufferBlock
    spv_push(&mut body, 72, &[id_st_x, 0, 35, 0]);
    spv_push(&mut body, 72, &[id_st_x, 0, 24]); // NonWritable
    spv_push(&mut body, 71, &[id_var_x, 34, 0]);
    spv_push(&mut body, 71, &[id_var_x, 33, 1]); // Binding 1

    spv_push(&mut body, 71, &[id_rt_f32, 6, 4]); // ArrayStride 4
    spv_push(&mut body, 71, &[id_st_out, 3]); // BufferBlock
    spv_push(&mut body, 72, &[id_st_out, 0, 35, 0]);
    spv_push(&mut body, 71, &[id_var_out, 34, 0]);
    spv_push(&mut body, 71, &[id_var_out, 33, 2]); // Binding 2

    spv_push(&mut body, 71, &[id_st_pc, 2]); // Block
    spv_push(&mut body, 72, &[id_st_pc, 0, 35, 0]); // rows @ 0
    spv_push(&mut body, 72, &[id_st_pc, 1, 35, 4]); // half_pairs @ 4
    spv_push(&mut body, 72, &[id_st_pc, 2, 35, 8]); // tokens @ 8
    spv_push(&mut body, 72, &[id_st_pc, 3, 35, 12]); // vnni_align @ 12

    // 3. Types, Constants, Global Variables
    spv_push(&mut body, 19, &[id_void]);
    spv_push(&mut body, 33, &[id_fn_void, id_void]);
    spv_push(&mut body, 20, &[id_bool]);
    spv_push(&mut body, 21, &[id_u32, 32, 0]);
    spv_push(&mut body, 22, &[id_f32, 32]);
    spv_push(&mut body, 23, &[id_v2f32, id_f32, 2]);
    spv_push(&mut body, 23, &[id_v3u32, id_u32, 3]);

    spv_push(&mut body, 43, &[id_u32, id_u0, 0]);
    spv_push(&mut body, 43, &[id_u32, id_u1, 1]);
    spv_push(&mut body, 43, &[id_u32, id_u2, 2]);
    spv_push(&mut body, 43, &[id_u32, id_u4, 4]);
    spv_push(&mut body, 43, &[id_u32, id_u8, 8]);
    spv_push(&mut body, 43, &[id_u32, id_u16, 16]);
    spv_push(&mut body, 43, &[id_u32, id_u32_c, 32]);
    spv_push(&mut body, 43, &[id_u32, id_u64_c, 64]);
    spv_push(&mut body, 43, &[id_u32, id_u32768, 32_768]);
    spv_push(&mut body, 43, &[id_f32, id_f0, 0.0f32.to_bits()]);
    spv_push(&mut body, 43, &[id_u32, id_scope_wg, 2]); // Workgroup scope
    spv_push(&mut body, 43, &[id_u32, id_sem_wg, 0x108]); // AcquireRelease | WorkgroupMemory

    spv_push(&mut body, 29, &[id_rt_u32, id_u32]);
    spv_push(&mut body, 30, &[id_st_w, id_rt_u32]);
    spv_push(&mut body, 32, &[id_ptr_uni_st_w, 2, id_st_w]);
    spv_push(&mut body, 32, &[id_ptr_uni_u32, 2, id_u32]);

    spv_push(&mut body, 29, &[id_rt_v2f32, id_v2f32]);
    spv_push(&mut body, 30, &[id_st_x, id_rt_v2f32]);
    spv_push(&mut body, 32, &[id_ptr_uni_st_x, 2, id_st_x]);
    spv_push(&mut body, 32, &[id_ptr_uni_v2f32, 2, id_v2f32]);

    spv_push(&mut body, 29, &[id_rt_f32, id_f32]);
    spv_push(&mut body, 30, &[id_st_out, id_rt_f32]);
    spv_push(&mut body, 32, &[id_ptr_uni_st_out, 2, id_st_out]);
    spv_push(&mut body, 32, &[id_ptr_uni_f32, 2, id_f32]);

    spv_push(&mut body, 30, &[id_st_pc, id_u32, id_u32, id_u32, id_u32]);
    spv_push(&mut body, 32, &[id_ptr_pc_st, 9, id_st_pc]);
    spv_push(&mut body, 32, &[id_ptr_pc_u32, 9, id_u32]);

    spv_push(&mut body, 28, &[id_arr64_f32, id_f32, id_u64_c]);
    spv_push(&mut body, 32, &[id_ptr_wg_arr64, 4, id_arr64_f32]);
    spv_push(&mut body, 32, &[id_ptr_wg_f32, 4, id_f32]);

    spv_push(&mut body, 32, &[id_ptr_in_v3u32, 1, id_v3u32]);
    spv_push(&mut body, 32, &[id_ptr_in_u32, 1, id_u32]);
    spv_push(&mut body, 32, &[id_ptr_fn_u32, 7, id_u32]);
    spv_push(&mut body, 32, &[id_ptr_fn_f32, 7, id_f32]);

    // Module-scope variables
    spv_push(&mut body, 59, &[id_ptr_in_v3u32, id_wg_id, 1]);
    spv_push(&mut body, 59, &[id_ptr_in_v3u32, id_loc_id, 1]);
    spv_push(&mut body, 59, &[id_ptr_uni_st_w, id_var_w, 2]);
    spv_push(&mut body, 59, &[id_ptr_uni_st_x, id_var_x, 2]);
    spv_push(&mut body, 59, &[id_ptr_uni_st_out, id_var_out, 2]);
    spv_push(&mut body, 59, &[id_ptr_pc_st, id_var_pc, 9]);
    spv_push(&mut body, 59, &[id_ptr_wg_arr64, id_sdata, 4]);

    // 4. Function %main
    spv_push(&mut body, 54, &[id_void, id_main, 0, id_fn_void]);
    let lbl_entry = alloc();
    let lbl_loop_hdr = alloc();
    let lbl_loop_body = alloc();
    let lbl_loop_cont = alloc();
    let lbl_loop_exit = alloc();

    spv_push(&mut body, 248, &[lbl_entry]);
    let var_p = alloc();
    let var_acc = alloc();
    spv_push(&mut body, 59, &[id_ptr_fn_u32, var_p, 7]);
    spv_push(&mut body, 59, &[id_ptr_fn_f32, var_acc, 7]);

    // Load r = gl_WorkGroupID.z * 32768 + gl_WorkGroupID.x, t = gl_WorkGroupID.y, tid = gl_LocalInvocationID.x
    let ptr_gx = alloc();
    spv_push(&mut body, 65, &[id_ptr_in_u32, ptr_gx, id_wg_id, id_u0]);
    let val_gx = alloc();
    spv_push(&mut body, 61, &[id_u32, val_gx, ptr_gx]);

    let ptr_gz = alloc();
    spv_push(&mut body, 65, &[id_ptr_in_u32, ptr_gz, id_wg_id, id_u2]);
    let val_gz = alloc();
    spv_push(&mut body, 61, &[id_u32, val_gz, ptr_gz]);

    let gz_off = alloc();
    spv_push(&mut body, 132, &[id_u32, gz_off, val_gz, id_u32768]);
    let val_r = alloc();
    spv_push(&mut body, 128, &[id_u32, val_r, gz_off, val_gx]);

    let ptr_t = alloc();
    spv_push(&mut body, 65, &[id_ptr_in_u32, ptr_t, id_wg_id, id_u1]);
    let val_t = alloc();
    spv_push(&mut body, 61, &[id_u32, val_t, ptr_t]);

    let ptr_tid = alloc();
    spv_push(&mut body, 65, &[id_ptr_in_u32, ptr_tid, id_loc_id, id_u0]);
    let val_tid = alloc();
    spv_push(&mut body, 61, &[id_u32, val_tid, ptr_tid]);

    // Load PushConstants: rows (0), half_pairs (1)
    let ptr_rows = alloc();
    spv_push(&mut body, 65, &[id_ptr_pc_u32, ptr_rows, id_var_pc, id_u0]);
    let val_rows = alloc();
    spv_push(&mut body, 61, &[id_u32, val_rows, ptr_rows]);

    let ptr_hp = alloc();
    spv_push(&mut body, 65, &[id_ptr_pc_u32, ptr_hp, id_var_pc, id_u1]);
    let val_hp = alloc();
    spv_push(&mut body, 61, &[id_u32, val_hp, ptr_hp]);

    let w_base = alloc();
    spv_push(&mut body, 132, &[id_u32, w_base, val_r, val_hp]); // r * half_pairs
    let x_base = alloc();
    spv_push(&mut body, 132, &[id_u32, x_base, val_t, val_hp]); // t * half_pairs

    // Guard out-of-range tail workgroups in 2D row tiling (`r >= rows` skips W reads while preserving uniform barriers)
    spv_push(&mut body, 62, &[var_p, val_hp]); // default p = half_pairs (0 iterations if r >= rows)
    spv_push(&mut body, 62, &[var_acc, id_f0]); // acc = 0.0
    let r_valid = alloc();
    spv_push(&mut body, 176, &[id_bool, r_valid, val_r, val_rows]);
    let lbl_init_valid = alloc();
    let lbl_init_done = alloc();
    spv_push(&mut body, 247, &[lbl_init_done, 0]);
    spv_push(&mut body, 250, &[r_valid, lbl_init_valid, lbl_init_done]);

    spv_push(&mut body, 248, &[lbl_init_valid]);
    spv_push(&mut body, 62, &[var_p, val_tid]); // p = tid
    spv_push(&mut body, 249, &[lbl_init_done]);

    spv_push(&mut body, 248, &[lbl_init_done]);
    spv_push(&mut body, 249, &[lbl_loop_hdr]);

    // Loop Header
    spv_push(&mut body, 248, &[lbl_loop_hdr]);
    let cur_p = alloc();
    spv_push(&mut body, 61, &[id_u32, cur_p, var_p]);
    let cmp_p = alloc();
    spv_push(&mut body, 176, &[id_bool, cmp_p, cur_p, val_hp]); // cur_p < half_pairs
    spv_push(&mut body, 246, &[lbl_loop_exit, lbl_loop_cont, 0]); // OpLoopMerge
    spv_push(&mut body, 250, &[cmp_p, lbl_loop_body, lbl_loop_exit]);

    // Loop Body: coalesced Wave64 load + UnpackHalf2x16 + OpDot
    spv_push(&mut body, 248, &[lbl_loop_body]);
    let w_idx = alloc();
    spv_push(&mut body, 128, &[id_u32, w_idx, w_base, cur_p]);
    let ptr_w_elem = alloc();
    spv_push(&mut body, 65, &[id_ptr_uni_u32, ptr_w_elem, id_var_w, id_u0, w_idx]);
    let w_packed = alloc();
    spv_push(&mut body, 61, &[id_u32, w_packed, ptr_w_elem]);
    let w_pair = alloc();
    spv_push(&mut body, 12, &[id_v2f32, w_pair, id_glsl, 62, w_packed]); // UnpackHalf2x16

    let x_idx = alloc();
    spv_push(&mut body, 128, &[id_u32, x_idx, x_base, cur_p]);
    let ptr_x_elem = alloc();
    spv_push(&mut body, 65, &[id_ptr_uni_v2f32, ptr_x_elem, id_var_x, id_u0, x_idx]);
    let x_pair = alloc();
    spv_push(&mut body, 61, &[id_v2f32, x_pair, ptr_x_elem]);

    let prod = alloc();
    spv_push(&mut body, 148, &[id_f32, prod, x_pair, w_pair]); // OpDot
    let cur_acc = alloc();
    spv_push(&mut body, 61, &[id_f32, cur_acc, var_acc]);
    let next_acc = alloc();
    spv_push(&mut body, 129, &[id_f32, next_acc, cur_acc, prod]); // OpFAdd
    spv_push(&mut body, 62, &[var_acc, next_acc]);
    spv_push(&mut body, 249, &[lbl_loop_cont]);

    // Loop Continue: p += 64
    spv_push(&mut body, 248, &[lbl_loop_cont]);
    let p_next = alloc();
    spv_push(&mut body, 128, &[id_u32, p_next, cur_p, id_u64_c]);
    spv_push(&mut body, 62, &[var_p, p_next]);
    spv_push(&mut body, 249, &[lbl_loop_hdr]);

    // Loop Exit: sdata[tid] = acc + Workgroup tree reduction (32, 16, 8, 4, 2, 1)
    spv_push(&mut body, 248, &[lbl_loop_exit]);
    let final_part = alloc();
    spv_push(&mut body, 61, &[id_f32, final_part, var_acc]);
    let ptr_s_tid = alloc();
    spv_push(&mut body, 65, &[id_ptr_wg_f32, ptr_s_tid, id_sdata, val_tid]);
    spv_push(&mut body, 62, &[ptr_s_tid, final_part]);

    for &stride_const in &[id_u32_c, id_u16, id_u8, id_u4, id_u2, id_u1] {
        spv_push(&mut body, 224, &[id_scope_wg, id_scope_wg, id_sem_wg]); // OpControlBarrier
        let cond_s = alloc();
        spv_push(&mut body, 176, &[id_bool, cond_s, val_tid, stride_const]);
        let lbl_do = alloc();
        let lbl_merge = alloc();
        spv_push(&mut body, 247, &[lbl_merge, 0]); // OpSelectionMerge
        spv_push(&mut body, 250, &[cond_s, lbl_do, lbl_merge]);

        spv_push(&mut body, 248, &[lbl_do]);
        let mate_idx = alloc();
        spv_push(&mut body, 128, &[id_u32, mate_idx, val_tid, stride_const]);
        let ptr_s_mate = alloc();
        spv_push(&mut body, 65, &[id_ptr_wg_f32, ptr_s_mate, id_sdata, mate_idx]);
        let v_self = alloc();
        spv_push(&mut body, 61, &[id_f32, v_self, ptr_s_tid]);
        let v_mate = alloc();
        spv_push(&mut body, 61, &[id_f32, v_mate, ptr_s_mate]);
        let v_sum = alloc();
        spv_push(&mut body, 129, &[id_f32, v_sum, v_self, v_mate]);
        spv_push(&mut body, 62, &[ptr_s_tid, v_sum]);
        spv_push(&mut body, 249, &[lbl_merge]);

        spv_push(&mut body, 248, &[lbl_merge]);
    }

    // Thread 0 writes Out[t * rows + r] = sdata[0] when r < rows
    let is_t0 = alloc();
    spv_push(&mut body, 170, &[id_bool, is_t0, val_tid, id_u0]); // OpIEqual
    let lbl_check_r = alloc();
    let lbl_store = alloc();
    let lbl_end = alloc();
    spv_push(&mut body, 247, &[lbl_end, 0]);
    spv_push(&mut body, 250, &[is_t0, lbl_check_r, lbl_end]);

    spv_push(&mut body, 248, &[lbl_check_r]);
    let lbl_check_r_merge = alloc();
    spv_push(&mut body, 247, &[lbl_check_r_merge, 0]);
    spv_push(&mut body, 250, &[r_valid, lbl_store, lbl_check_r_merge]);

    spv_push(&mut body, 248, &[lbl_store]);
    let t_mul_rows = alloc();
    spv_push(&mut body, 132, &[id_u32, t_mul_rows, val_t, val_rows]);
    let out_idx = alloc();
    spv_push(&mut body, 128, &[id_u32, out_idx, t_mul_rows, val_r]);
    let ptr_s0 = alloc();
    spv_push(&mut body, 65, &[id_ptr_wg_f32, ptr_s0, id_sdata, id_u0]);
    let total_sum = alloc();
    spv_push(&mut body, 61, &[id_f32, total_sum, ptr_s0]);
    let ptr_out_elem = alloc();
    spv_push(&mut body, 65, &[id_ptr_uni_f32, ptr_out_elem, id_var_out, id_u0, out_idx]);
    spv_push(&mut body, 62, &[ptr_out_elem, total_sum]);
    spv_push(&mut body, 249, &[lbl_check_r_merge]);

    spv_push(&mut body, 248, &[lbl_check_r_merge]);
    spv_push(&mut body, 249, &[lbl_end]);

    spv_push(&mut body, 248, &[lbl_end]);
    spv_push(&mut body, 253, &[]); // OpReturn
    spv_push(&mut body, 56, &[]); // OpFunctionEnd

    let mut module = Vec::with_capacity(5 + body.len());
    module.push(0x0723_0203);
    module.push(0x0001_0000);
    module.push(0);
    module.push(next_id);
    module.push(0);
    module.extend_from_slice(&body);
    module
}

/// Assemble a Zero-Barrier Khronos SPIR-V 1.3 Compute Shader (`LocalSize 32 1 1`)
/// tailored for `AMD Radeon 840M` (`RDNA 3.5` UMA) executing Group-32 `packed_q2` (`Q2_G32`)
/// matrix-vector / matrix-matrix projections without decompression:
/// - `Binding 0` (`W_q2`): `u32[]` storing `[w0_q2_lo, w1_q2_hi, w2_scale_zero_f16x2]` (`12` bytes / 32 weights).
/// - `Binding 1` (`X_v4`): `vec4[]` input activations (`8` `vec4`s per 32-element group).
/// - `Binding 2` (`Out`): `f32[]` output logits `[tokens * rows]`.
/// - Uses hardware `OpGroupNonUniformFAdd` (`SubgroupAdd`, opcode `350`) with **zero `OpControlBarrier`**
///   whenever `NumSubgroups == 1` (`SubgroupSize >= 32`, native on all AMD RDNA / NVIDIA GPUs),
///   plus an automatic 1-barrier fallback if `NumSubgroups > 1` (`SubgroupSize < 32`).
#[must_use]
pub fn build_q2_g32_subgroup_gemm_spirv() -> Vec<u32> {
    let id_glsl = 1u32;
    let id_main = 2u32;
    let id_wg_id = 3u32;
    let id_loc_id = 4u32;
    let id_num_sg = 5u32;
    let id_sg_id = 6u32;
    let id_sg_loc_id = 7u32;
    let id_var_w = 8u32;
    let id_var_x = 9u32;
    let id_var_out = 10u32;
    let id_var_pc = 11u32;
    let id_sdata = 12u32;

    let id_void = 13u32;
    let id_fn_void = 14u32;
    let id_bool = 15u32;
    let id_u32 = 16u32;
    let id_f32 = 17u32;
    let id_v2f32 = 18u32;
    let id_v4f32 = 19u32;
    let id_v3u32 = 20u32;

    let mut next_id = 21u32;
    let mut alloc = || {
        let v = next_id;
        next_id += 1;
        v
    };

    // Integer constants `0..=32` + `32768` + scopes
    let mut u_consts = [0u32; 33];
    for slot in &mut u_consts {
        *slot = alloc();
    }
    let id_u0 = u_consts[0];
    let id_u1 = u_consts[1];
    let id_u2 = u_consts[2];
    let id_u3 = u_consts[3];
    let id_u8 = u_consts[8];
    let id_u64_c = alloc();
    let id_u32768 = alloc();
    let id_scope_wg = alloc();
    let id_scope_sg = alloc();
    let id_sem_wg = alloc();

    let id_f0 = alloc();
    let id_f1 = alloc();
    let id_f_eps = alloc();
    let id_f_inv127 = alloc();
    let id_f_127 = alloc();
    let id_f_neg127 = alloc();
    let id_v4_zeros = alloc();
    let id_v4_ones = alloc();
    let id_v4_127 = alloc();
    let id_v4_neg127 = alloc();

    let id_rt_u32 = alloc();
    let id_st_w = alloc();
    let id_ptr_uni_st_w = alloc();
    let id_ptr_uni_u32 = alloc();

    let id_rt_v4f32 = alloc();
    let id_st_x = alloc();
    let id_ptr_uni_st_x = alloc();
    let id_ptr_uni_v4f32 = alloc();

    let id_rt_f32 = alloc();
    let id_st_out = alloc();
    let id_ptr_uni_st_out = alloc();
    let id_ptr_uni_f32 = alloc();

    let id_st_pc = alloc();
    let id_ptr_pc_st = alloc();
    let id_ptr_pc_u32 = alloc();

    let id_arr32_f32 = alloc();
    let id_ptr_wg_arr32 = alloc();
    let id_ptr_wg_f32 = alloc();

    let id_ptr_in_v3u32 = alloc();
    let id_ptr_in_u32 = alloc();
    let id_ptr_fn_u32 = alloc();
    let id_ptr_fn_f32 = alloc();

    let mut body: Vec<u32> = Vec::with_capacity(1024);

    // 1. Capabilities (Shader=1, GroupNonUniform=61, GroupNonUniformArithmetic=63)
    spv_push(&mut body, 17, &[1]);
    spv_push(&mut body, 17, &[61]);
    spv_push(&mut body, 17, &[63]);

    let mut ext_args = vec![id_glsl];
    ext_args.extend(spv_str("GLSL.std.450"));
    spv_push(&mut body, 11, &ext_args);
    spv_push(&mut body, 14, &[0, 1]); // OpMemoryModel Logical GLSL450

    let mut ep_args = vec![5, id_main];
    ep_args.extend(spv_str("main"));
    ep_args.extend_from_slice(&[id_wg_id, id_loc_id, id_num_sg, id_sg_id, id_sg_loc_id]);
    spv_push(&mut body, 15, &ep_args);
    spv_push(&mut body, 16, &[id_main, 17, 64, 1, 1]); // LocalSize 64 1 1 (100% Wave64 occupancy on RDNA 3.5)

    // 2. Decorations
    spv_push(&mut body, 71, &[id_wg_id, 11, 26]); // WorkgroupId
    spv_push(&mut body, 71, &[id_loc_id, 11, 27]); // LocalInvocationId
    spv_push(&mut body, 71, &[id_num_sg, 11, 38]); // NumSubgroups
    spv_push(&mut body, 71, &[id_sg_id, 11, 40]); // SubgroupId
    spv_push(&mut body, 71, &[id_sg_loc_id, 11, 41]); // SubgroupLocalInvocationId

    spv_push(&mut body, 71, &[id_rt_u32, 6, 4]); // ArrayStride 4
    spv_push(&mut body, 71, &[id_st_w, 3]); // BufferBlock
    spv_push(&mut body, 72, &[id_st_w, 0, 35, 0]);
    spv_push(&mut body, 72, &[id_st_w, 0, 24]); // NonWritable
    spv_push(&mut body, 71, &[id_var_w, 34, 0]);
    spv_push(&mut body, 71, &[id_var_w, 33, 0]);

    spv_push(&mut body, 71, &[id_rt_v4f32, 6, 16]); // ArrayStride 16 (`vec4`)
    spv_push(&mut body, 71, &[id_st_x, 3]); // BufferBlock
    spv_push(&mut body, 72, &[id_st_x, 0, 35, 0]);
    spv_push(&mut body, 72, &[id_st_x, 0, 24]); // NonWritable
    spv_push(&mut body, 71, &[id_var_x, 34, 0]);
    spv_push(&mut body, 71, &[id_var_x, 33, 1]);

    spv_push(&mut body, 71, &[id_rt_f32, 6, 4]); // ArrayStride 4
    spv_push(&mut body, 71, &[id_st_out, 3]); // BufferBlock
    spv_push(&mut body, 72, &[id_st_out, 0, 35, 0]);
    spv_push(&mut body, 71, &[id_var_out, 34, 0]);
    spv_push(&mut body, 71, &[id_var_out, 33, 2]);

    spv_push(&mut body, 71, &[id_st_pc, 2]); // Block
    spv_push(&mut body, 72, &[id_st_pc, 0, 35, 0]); // rows @ 0
    spv_push(&mut body, 72, &[id_st_pc, 1, 35, 4]); // num_groups @ 4
    spv_push(&mut body, 72, &[id_st_pc, 2, 35, 8]); // tokens @ 8
    spv_push(&mut body, 72, &[id_st_pc, 3, 35, 12]); // vnni_align @ 12

    // 3. Types & Constants
    spv_push(&mut body, 19, &[id_void]);
    spv_push(&mut body, 33, &[id_fn_void, id_void]);
    spv_push(&mut body, 20, &[id_bool]);
    spv_push(&mut body, 21, &[id_u32, 32, 0]);
    spv_push(&mut body, 22, &[id_f32, 32]);
    spv_push(&mut body, 23, &[id_v2f32, id_f32, 2]);
    spv_push(&mut body, 23, &[id_v4f32, id_f32, 4]);
    spv_push(&mut body, 23, &[id_v3u32, id_u32, 3]);

    for (val, &cid) in u_consts.iter().enumerate() {
        spv_push(&mut body, 43, &[id_u32, cid, val as u32]);
    }
    spv_push(&mut body, 43, &[id_u32, id_u64_c, 64]);
    spv_push(&mut body, 43, &[id_u32, id_u32768, 32_768]);
    spv_push(&mut body, 43, &[id_u32, id_scope_wg, 2]); // Workgroup
    spv_push(&mut body, 43, &[id_u32, id_scope_sg, 3]); // Subgroup
    spv_push(&mut body, 43, &[id_u32, id_sem_wg, 0x108]); // AcquireRelease | WorkgroupMemory

    spv_push(&mut body, 43, &[id_f32, id_f0, 0.0f32.to_bits()]);
    spv_push(&mut body, 43, &[id_f32, id_f1, 1.0f32.to_bits()]);
    spv_push(&mut body, 43, &[id_f32, id_f_eps, 1e-12f32.to_bits()]);
    spv_push(&mut body, 43, &[id_f32, id_f_inv127, (1.0f32 / 127.0f32).to_bits()]);
    spv_push(&mut body, 43, &[id_f32, id_f_127, 127.0f32.to_bits()]);
    spv_push(&mut body, 43, &[id_f32, id_f_neg127, (-127.0f32).to_bits()]);
    spv_push(&mut body, 44, &[id_v4f32, id_v4_zeros, id_f0, id_f0, id_f0, id_f0]);
    spv_push(&mut body, 44, &[id_v4f32, id_v4_ones, id_f1, id_f1, id_f1, id_f1]);
    spv_push(&mut body, 44, &[id_v4f32, id_v4_127, id_f_127, id_f_127, id_f_127, id_f_127]);
    spv_push(&mut body, 44, &[id_v4f32, id_v4_neg127, id_f_neg127, id_f_neg127, id_f_neg127, id_f_neg127]);

    spv_push(&mut body, 29, &[id_rt_u32, id_u32]);
    spv_push(&mut body, 30, &[id_st_w, id_rt_u32]);
    spv_push(&mut body, 32, &[id_ptr_uni_st_w, 2, id_st_w]);
    spv_push(&mut body, 32, &[id_ptr_uni_u32, 2, id_u32]);

    spv_push(&mut body, 29, &[id_rt_v4f32, id_v4f32]);
    spv_push(&mut body, 30, &[id_st_x, id_rt_v4f32]);
    spv_push(&mut body, 32, &[id_ptr_uni_st_x, 2, id_st_x]);
    spv_push(&mut body, 32, &[id_ptr_uni_v4f32, 2, id_v4f32]);

    spv_push(&mut body, 29, &[id_rt_f32, id_f32]);
    spv_push(&mut body, 30, &[id_st_out, id_rt_f32]);
    spv_push(&mut body, 32, &[id_ptr_uni_st_out, 2, id_st_out]);
    spv_push(&mut body, 32, &[id_ptr_uni_f32, 2, id_f32]);

    spv_push(&mut body, 30, &[id_st_pc, id_u32, id_u32, id_u32, id_u32]);
    spv_push(&mut body, 32, &[id_ptr_pc_st, 9, id_st_pc]);
    spv_push(&mut body, 32, &[id_ptr_pc_u32, 9, id_u32]);

    spv_push(&mut body, 28, &[id_arr32_f32, id_f32, id_u64_c]);
    spv_push(&mut body, 32, &[id_ptr_wg_arr32, 4, id_arr32_f32]);
    spv_push(&mut body, 32, &[id_ptr_wg_f32, 4, id_f32]);

    spv_push(&mut body, 32, &[id_ptr_in_v3u32, 1, id_v3u32]);
    spv_push(&mut body, 32, &[id_ptr_in_u32, 1, id_u32]);
    spv_push(&mut body, 32, &[id_ptr_fn_u32, 7, id_u32]);
    spv_push(&mut body, 32, &[id_ptr_fn_f32, 7, id_f32]);

    // Module-scope variables
    spv_push(&mut body, 59, &[id_ptr_in_v3u32, id_wg_id, 1]);
    spv_push(&mut body, 59, &[id_ptr_in_v3u32, id_loc_id, 1]);
    spv_push(&mut body, 59, &[id_ptr_in_u32, id_num_sg, 1]);
    spv_push(&mut body, 59, &[id_ptr_in_u32, id_sg_id, 1]);
    spv_push(&mut body, 59, &[id_ptr_in_u32, id_sg_loc_id, 1]);
    spv_push(&mut body, 59, &[id_ptr_uni_st_w, id_var_w, 2]);
    spv_push(&mut body, 59, &[id_ptr_uni_st_x, id_var_x, 2]);
    spv_push(&mut body, 59, &[id_ptr_uni_st_out, id_var_out, 2]);
    spv_push(&mut body, 59, &[id_ptr_pc_st, id_var_pc, 9]);
    spv_push(&mut body, 59, &[id_ptr_wg_arr32, id_sdata, 4]);

    // 4. Function %main
    spv_push(&mut body, 54, &[id_void, id_main, 0, id_fn_void]);
    let lbl_entry = alloc();
    let lbl_loop_hdr = alloc();
    let lbl_loop_body = alloc();
    let lbl_loop_cont = alloc();
    let lbl_loop_exit = alloc();

    spv_push(&mut body, 248, &[lbl_entry]);
    let var_g = alloc();
    let var_acc = alloc();
    let var_si = alloc();
    let var_ssum = alloc();
    spv_push(&mut body, 59, &[id_ptr_fn_u32, var_g, 7]);
    spv_push(&mut body, 59, &[id_ptr_fn_f32, var_acc, 7]);
    spv_push(&mut body, 59, &[id_ptr_fn_u32, var_si, 7]);
    spv_push(&mut body, 59, &[id_ptr_fn_f32, var_ssum, 7]);

    let ptr_gx = alloc();
    spv_push(&mut body, 65, &[id_ptr_in_u32, ptr_gx, id_wg_id, id_u0]);
    let val_gx = alloc();
    spv_push(&mut body, 61, &[id_u32, val_gx, ptr_gx]);

    let ptr_gz = alloc();
    spv_push(&mut body, 65, &[id_ptr_in_u32, ptr_gz, id_wg_id, id_u2]);
    let val_gz = alloc();
    spv_push(&mut body, 61, &[id_u32, val_gz, ptr_gz]);

    let gz_off = alloc();
    spv_push(&mut body, 132, &[id_u32, gz_off, val_gz, id_u32768]);
    let val_r = alloc();
    spv_push(&mut body, 128, &[id_u32, val_r, gz_off, val_gx]);

    let ptr_t = alloc();
    spv_push(&mut body, 65, &[id_ptr_in_u32, ptr_t, id_wg_id, id_u1]);
    let val_t = alloc();
    spv_push(&mut body, 61, &[id_u32, val_t, ptr_t]);

    let ptr_tid = alloc();
    spv_push(&mut body, 65, &[id_ptr_in_u32, ptr_tid, id_loc_id, id_u0]);
    let val_tid = alloc();
    spv_push(&mut body, 61, &[id_u32, val_tid, ptr_tid]);

    let ptr_rows = alloc();
    spv_push(&mut body, 65, &[id_ptr_pc_u32, ptr_rows, id_var_pc, id_u0]);
    let val_rows = alloc();
    spv_push(&mut body, 61, &[id_u32, val_rows, ptr_rows]);

    let ptr_ng = alloc();
    spv_push(&mut body, 65, &[id_ptr_pc_u32, ptr_ng, id_var_pc, id_u1]);
    let val_ng = alloc();
    spv_push(&mut body, 61, &[id_u32, val_ng, ptr_ng]);

    let ptr_va = alloc();
    spv_push(&mut body, 65, &[id_ptr_pc_u32, ptr_va, id_var_pc, id_u3]);
    let val_va = alloc();
    spv_push(&mut body, 61, &[id_u32, val_va, ptr_va]);
    let is_vnni = alloc();
    spv_push(&mut body, 170, &[id_bool, is_vnni, val_va, id_u1]); // OpIEqual (val_va == 1)

    let r_mul_ng = alloc();
    spv_push(&mut body, 132, &[id_u32, r_mul_ng, val_r, val_ng]);
    let t_mul_ng = alloc();
    spv_push(&mut body, 132, &[id_u32, t_mul_ng, val_t, val_ng]);

    spv_push(&mut body, 62, &[var_g, val_ng]);
    spv_push(&mut body, 62, &[var_acc, id_f0]);
    let r_valid = alloc();
    spv_push(&mut body, 176, &[id_bool, r_valid, val_r, val_rows]);
    let lbl_init_valid = alloc();
    let lbl_init_done = alloc();
    spv_push(&mut body, 247, &[lbl_init_done, 0]);
    spv_push(&mut body, 250, &[r_valid, lbl_init_valid, lbl_init_done]);

    spv_push(&mut body, 248, &[lbl_init_valid]);
    spv_push(&mut body, 62, &[var_g, val_tid]);
    spv_push(&mut body, 249, &[lbl_init_done]);

    spv_push(&mut body, 248, &[lbl_init_done]);
    spv_push(&mut body, 249, &[lbl_loop_hdr]);

    // Loop over `g = tid, tid + 32, ... < num_groups`
    spv_push(&mut body, 248, &[lbl_loop_hdr]);
    let cur_g = alloc();
    spv_push(&mut body, 61, &[id_u32, cur_g, var_g]);
    let cmp_g = alloc();
    spv_push(&mut body, 176, &[id_bool, cmp_g, cur_g, val_ng]);
    spv_push(&mut body, 246, &[lbl_loop_exit, lbl_loop_cont, 0]);
    spv_push(&mut body, 250, &[cmp_g, lbl_loop_body, lbl_loop_exit]);

    // Loop Body: 1 thread decodes 1 complete 32-weight Q2_G32 group via 8 hardware `OpDot(vec4, vec4)`s
    spv_push(&mut body, 248, &[lbl_loop_body]);
    let rg_idx = alloc();
    spv_push(&mut body, 128, &[id_u32, rg_idx, r_mul_ng, cur_g]);
    let w_base3 = alloc();
    spv_push(&mut body, 132, &[id_u32, w_base3, rg_idx, id_u3]);
    let w_idx1 = alloc();
    spv_push(&mut body, 128, &[id_u32, w_idx1, w_base3, id_u1]);
    let w_idx2 = alloc();
    spv_push(&mut body, 128, &[id_u32, w_idx2, w_base3, id_u2]);

    let ptr_w0 = alloc();
    spv_push(&mut body, 65, &[id_ptr_uni_u32, ptr_w0, id_var_w, id_u0, w_base3]);
    let w0 = alloc();
    spv_push(&mut body, 61, &[id_u32, w0, ptr_w0]);

    let ptr_w1 = alloc();
    spv_push(&mut body, 65, &[id_ptr_uni_u32, ptr_w1, id_var_w, id_u0, w_idx1]);
    let w1 = alloc();
    spv_push(&mut body, 61, &[id_u32, w1, ptr_w1]);

    let ptr_w2 = alloc();
    spv_push(&mut body, 65, &[id_ptr_uni_u32, ptr_w2, id_var_w, id_u0, w_idx2]);
    let w2 = alloc();
    spv_push(&mut body, 61, &[id_u32, w2, ptr_w2]);

    let sz_pair = alloc();
    spv_push(&mut body, 12, &[id_v2f32, sz_pair, id_glsl, 62, w2]); // UnpackHalf2x16
    let scale_f = alloc();
    spv_push(&mut body, 81, &[id_f32, scale_f, sz_pair, 0]);
    let zero_f = alloc();
    spv_push(&mut body, 81, &[id_f32, zero_f, sz_pair, 1]);

    let tg_idx = alloc();
    spv_push(&mut body, 128, &[id_u32, tg_idx, t_mul_ng, cur_g]);
    let x_base8 = alloc();
    spv_push(&mut body, 132, &[id_u32, x_base8, tg_idx, id_u8]);

    // 1. Load all 8 `vec4` slices (`32` X elements) into VGPRs, computing exact raw `x_sum`
    //    AND exact Group-32 `max_abs` (`x_sc = max_abs / 127.0`) for VNNI-aligned mode in 1 pass!
    let mut x_vecs = [0u32; 8];
    let mut x_v4_acc = id_v4_zeros;
    let mut max_abs_v4 = id_v4_zeros;
    for (chunk, slot_xv) in x_vecs.iter_mut().enumerate() {
        let x_idx_c = if chunk == 0 {
            x_base8
        } else {
            let id_xi = alloc();
            spv_push(&mut body, 128, &[id_u32, id_xi, x_base8, u_consts[chunk]]);
            id_xi
        };
        let ptr_xv = alloc();
        spv_push(&mut body, 65, &[id_ptr_uni_v4f32, ptr_xv, id_var_x, id_u0, x_idx_c]);
        let x_v4 = alloc();
        spv_push(&mut body, 61, &[id_v4f32, x_v4, ptr_xv]);
        *slot_xv = x_v4;

        let next_xacc = alloc();
        spv_push(&mut body, 129, &[id_v4f32, next_xacc, x_v4_acc, x_v4]);
        x_v4_acc = next_xacc;

        let abs_xv = alloc();
        spv_push(&mut body, 12, &[id_v4f32, abs_xv, id_glsl, 4, x_v4]); // FAbs
        let next_max = alloc();
        spv_push(&mut body, 12, &[id_v4f32, next_max, id_glsl, 40, max_abs_v4, abs_xv]); // FMax
        max_abs_v4 = next_max;
    }

    let ma0 = alloc();
    spv_push(&mut body, 81, &[id_f32, ma0, max_abs_v4, 0]);
    let ma1 = alloc();
    spv_push(&mut body, 81, &[id_f32, ma1, max_abs_v4, 1]);
    let ma2 = alloc();
    spv_push(&mut body, 81, &[id_f32, ma2, max_abs_v4, 2]);
    let ma3 = alloc();
    spv_push(&mut body, 81, &[id_f32, ma3, max_abs_v4, 3]);
    let ma01 = alloc();
    spv_push(&mut body, 12, &[id_f32, ma01, id_glsl, 40, ma0, ma1]);
    let ma23 = alloc();
    spv_push(&mut body, 12, &[id_f32, ma23, id_glsl, 40, ma2, ma3]);
    let max_abs = alloc();
    spv_push(&mut body, 12, &[id_f32, max_abs, id_glsl, 40, ma01, ma23]);

    let gt_eps = alloc();
    spv_push(&mut body, 186, &[id_bool, gt_eps, max_abs, id_f_eps]); // OpFOrdGreaterThan (max_abs > 1e-12)
    let x_sc_raw = alloc();
    spv_push(&mut body, 133, &[id_f32, x_sc_raw, max_abs, id_f_inv127]);
    let x_sc = alloc();
    spv_push(&mut body, 169, &[id_f32, x_sc, gt_eps, x_sc_raw, id_f0]); // OpSelect
    let safe_sc = alloc();
    spv_push(&mut body, 12, &[id_f32, safe_sc, id_glsl, 40, x_sc, id_f_eps]);
    let inv_raw = alloc();
    spv_push(&mut body, 136, &[id_f32, inv_raw, id_f1, safe_sc]); // OpFDiv (1.0 / x_sc)
    let inv_sc = alloc();
    spv_push(&mut body, 169, &[id_f32, inv_sc, gt_eps, inv_raw, id_f0]);
    let vinv = alloc();
    spv_push(&mut body, 80, &[id_v4f32, vinv, inv_sc, inv_sc, inv_sc, inv_sc]);

    let mut qx_sum = id_f0;
    for (chunk, &x_v4) in x_vecs.iter().enumerate() {
        let word_src = if chunk < 4 { w0 } else { w1 };
        let byte_in_word = chunk % 4;
        let s0 = u_consts[byte_in_word * 8];
        let s1 = u_consts[byte_in_word * 8 + 2];
        let s2 = u_consts[byte_in_word * 8 + 4];
        let s3 = u_consts[byte_in_word * 8 + 6];

        let mut q_floats = [0u32; 4];
        for (lane, &sh_id) in [s0, s1, s2, s3].iter().enumerate() {
            let shifted = if lane == 0 && byte_in_word == 0 {
                word_src
            } else {
                let id_sh = alloc();
                spv_push(&mut body, 194, &[id_u32, id_sh, word_src, sh_id]); // OpShiftRightLogical
                id_sh
            };
            let masked = alloc();
            spv_push(&mut body, 199, &[id_u32, masked, shifted, id_u3]); // OpBitwiseAnd 3u
            let qf = alloc();
            spv_push(&mut body, 112, &[id_f32, qf, masked]); // OpConvertUToF
            q_floats[lane] = qf;
        }
        let q_v4 = alloc();
        spv_push(
            &mut body,
            80,
            &[id_v4f32, q_v4, q_floats[0], q_floats[1], q_floats[2], q_floats[3]],
        );

        let x_scaled = alloc();
        spv_push(&mut body, 133, &[id_v4f32, x_scaled, x_v4, vinv]);
        let x_rne = alloc();
        spv_push(&mut body, 12, &[id_v4f32, x_rne, id_glsl, 2, x_scaled]); // RoundEven
        let qi_v4 = alloc();
        spv_push(&mut body, 12, &[id_v4f32, qi_v4, id_glsl, 43, x_rne, id_v4_neg127, id_v4_127]); // FClamp

        let dot_raw = alloc();
        spv_push(&mut body, 148, &[id_f32, dot_raw, q_v4, x_v4]);
        let dot_vnni = alloc();
        spv_push(&mut body, 148, &[id_f32, dot_vnni, q_v4, qi_v4]);
        let dot_part = alloc();
        spv_push(&mut body, 169, &[id_f32, dot_part, is_vnni, dot_vnni, dot_raw]);

        let next_qx = alloc();
        spv_push(&mut body, 129, &[id_f32, next_qx, qx_sum, dot_part]);
        qx_sum = next_qx;
    }

    let x_sum = alloc();
    spv_push(&mut body, 148, &[id_f32, x_sum, x_v4_acc, id_v4_ones]); // sum of all 32 raw X elements
    let seff_vnni = alloc();
    spv_push(&mut body, 133, &[id_f32, seff_vnni, scale_f, x_sc]);
    let seff = alloc();
    spv_push(&mut body, 169, &[id_f32, seff, is_vnni, seff_vnni, scale_f]);
    let term_s = alloc();
    spv_push(&mut body, 133, &[id_f32, term_s, seff, qx_sum]);
    let term_z = alloc();
    spv_push(&mut body, 133, &[id_f32, term_z, zero_f, x_sum]);
    let grp_val = alloc();
    spv_push(&mut body, 129, &[id_f32, grp_val, term_s, term_z]);

    let cur_acc = alloc();
    spv_push(&mut body, 61, &[id_f32, cur_acc, var_acc]);
    let next_acc = alloc();
    spv_push(&mut body, 129, &[id_f32, next_acc, cur_acc, grp_val]);
    spv_push(&mut body, 62, &[var_acc, next_acc]);
    spv_push(&mut body, 249, &[lbl_loop_cont]);

    // Loop Continue: g += 64
    spv_push(&mut body, 248, &[lbl_loop_cont]);
    let g_next = alloc();
    spv_push(&mut body, 128, &[id_u32, g_next, cur_g, id_u64_c]);
    spv_push(&mut body, 62, &[var_g, g_next]);
    spv_push(&mut body, 249, &[lbl_loop_hdr]);

    // Loop Exit: Hardware Subgroup Reduction (`OpGroupNonUniformFAdd` = 350, ZERO barriers on RDNA 3.5!)
    spv_push(&mut body, 248, &[lbl_loop_exit]);
    let final_part = alloc();
    spv_push(&mut body, 61, &[id_f32, final_part, var_acc]);
    let sg_sum = alloc();
    spv_push(&mut body, 350, &[id_f32, sg_sum, id_scope_sg, 0, final_part]);

    let val_num_sg = alloc();
    spv_push(&mut body, 61, &[id_u32, val_num_sg, id_num_sg]);
    let is_single_sg = alloc();
    spv_push(&mut body, 170, &[id_bool, is_single_sg, val_num_sg, id_u1]);

    let lbl_fast_sg = alloc();
    let lbl_multi_sg = alloc();
    let lbl_end = alloc();
    spv_push(&mut body, 247, &[lbl_end, 0]);
    spv_push(&mut body, 250, &[is_single_sg, lbl_fast_sg, lbl_multi_sg]);

    // Fast Zero-Barrier Path (`NumSubgroups == 1` on AMD RDNA 3.5 / Wave32 & Wave64)
    spv_push(&mut body, 248, &[lbl_fast_sg]);
    let is_t0_fast = alloc();
    spv_push(&mut body, 170, &[id_bool, is_t0_fast, val_tid, id_u0]);
    let lbl_fast_chk_r = alloc();
    let lbl_fast_store = alloc();
    let lbl_fast_done = alloc();
    spv_push(&mut body, 247, &[lbl_fast_done, 0]);
    spv_push(&mut body, 250, &[is_t0_fast, lbl_fast_chk_r, lbl_fast_done]);

    spv_push(&mut body, 248, &[lbl_fast_chk_r]);
    let lbl_fast_r_done = alloc();
    spv_push(&mut body, 247, &[lbl_fast_r_done, 0]);
    spv_push(&mut body, 250, &[r_valid, lbl_fast_store, lbl_fast_r_done]);

    spv_push(&mut body, 248, &[lbl_fast_store]);
    let t_mul_r_f = alloc();
    spv_push(&mut body, 132, &[id_u32, t_mul_r_f, val_t, val_rows]);
    let out_idx_f = alloc();
    spv_push(&mut body, 128, &[id_u32, out_idx_f, t_mul_r_f, val_r]);
    let ptr_out_f = alloc();
    spv_push(&mut body, 65, &[id_ptr_uni_f32, ptr_out_f, id_var_out, id_u0, out_idx_f]);
    spv_push(&mut body, 62, &[ptr_out_f, sg_sum]);
    spv_push(&mut body, 249, &[lbl_fast_r_done]);

    spv_push(&mut body, 248, &[lbl_fast_r_done]);
    spv_push(&mut body, 249, &[lbl_fast_done]);

    spv_push(&mut body, 248, &[lbl_fast_done]);
    spv_push(&mut body, 249, &[lbl_end]);

    // Portable Fallback (`NumSubgroups > 1` on GPUs with `SubgroupSize < 32`)
    spv_push(&mut body, 248, &[lbl_multi_sg]);
    let val_sg_loc = alloc();
    spv_push(&mut body, 61, &[id_u32, val_sg_loc, id_sg_loc_id]);
    let val_sg_id = alloc();
    spv_push(&mut body, 61, &[id_u32, val_sg_id, id_sg_id]);
    let is_sg_leader = alloc();
    spv_push(&mut body, 170, &[id_bool, is_sg_leader, val_sg_loc, id_u0]);
    let lbl_wr_lds = alloc();
    let lbl_after_lds = alloc();
    spv_push(&mut body, 247, &[lbl_after_lds, 0]);
    spv_push(&mut body, 250, &[is_sg_leader, lbl_wr_lds, lbl_after_lds]);

    spv_push(&mut body, 248, &[lbl_wr_lds]);
    let ptr_lds_sg = alloc();
    spv_push(&mut body, 65, &[id_ptr_wg_f32, ptr_lds_sg, id_sdata, val_sg_id]);
    spv_push(&mut body, 62, &[ptr_lds_sg, sg_sum]);
    spv_push(&mut body, 249, &[lbl_after_lds]);

    spv_push(&mut body, 248, &[lbl_after_lds]);
    spv_push(&mut body, 224, &[id_scope_wg, id_scope_wg, id_sem_wg]); // Single barrier fallback

    let is_t0_m = alloc();
    spv_push(&mut body, 170, &[id_bool, is_t0_m, val_tid, id_u0]);
    let lbl_m_chk_r = alloc();
    let lbl_m_sum_init = alloc();
    let lbl_m_done = alloc();
    spv_push(&mut body, 247, &[lbl_m_done, 0]);
    spv_push(&mut body, 250, &[is_t0_m, lbl_m_chk_r, lbl_m_done]);

    spv_push(&mut body, 248, &[lbl_m_chk_r]);
    let lbl_m_r_done = alloc();
    spv_push(&mut body, 247, &[lbl_m_r_done, 0]);
    spv_push(&mut body, 250, &[r_valid, lbl_m_sum_init, lbl_m_r_done]);

    spv_push(&mut body, 248, &[lbl_m_sum_init]);
    spv_push(&mut body, 62, &[var_si, id_u0]);
    spv_push(&mut body, 62, &[var_ssum, id_f0]);
    let lbl_ms_hdr = alloc();
    let lbl_ms_body = alloc();
    let lbl_ms_cont = alloc();
    let lbl_ms_exit = alloc();
    spv_push(&mut body, 249, &[lbl_ms_hdr]);

    spv_push(&mut body, 248, &[lbl_ms_hdr]);
    let cur_si = alloc();
    spv_push(&mut body, 61, &[id_u32, cur_si, var_si]);
    let cmp_si = alloc();
    spv_push(&mut body, 176, &[id_bool, cmp_si, cur_si, val_num_sg]);
    spv_push(&mut body, 246, &[lbl_ms_exit, lbl_ms_cont, 0]);
    spv_push(&mut body, 250, &[cmp_si, lbl_ms_body, lbl_ms_exit]);

    spv_push(&mut body, 248, &[lbl_ms_body]);
    let ptr_si_elem = alloc();
    spv_push(&mut body, 65, &[id_ptr_wg_f32, ptr_si_elem, id_sdata, cur_si]);
    let val_si_elem = alloc();
    spv_push(&mut body, 61, &[id_f32, val_si_elem, ptr_si_elem]);
    let cur_ss = alloc();
    spv_push(&mut body, 61, &[id_f32, cur_ss, var_ssum]);
    let next_ss = alloc();
    spv_push(&mut body, 129, &[id_f32, next_ss, cur_ss, val_si_elem]);
    spv_push(&mut body, 62, &[var_ssum, next_ss]);
    spv_push(&mut body, 249, &[lbl_ms_cont]);

    spv_push(&mut body, 248, &[lbl_ms_cont]);
    let next_si = alloc();
    spv_push(&mut body, 128, &[id_u32, next_si, cur_si, id_u1]);
    spv_push(&mut body, 62, &[var_si, next_si]);
    spv_push(&mut body, 249, &[lbl_ms_hdr]);

    spv_push(&mut body, 248, &[lbl_ms_exit]);
    let tot_m = alloc();
    spv_push(&mut body, 61, &[id_f32, tot_m, var_ssum]);
    let t_mul_r_m = alloc();
    spv_push(&mut body, 132, &[id_u32, t_mul_r_m, val_t, val_rows]);
    let out_idx_m = alloc();
    spv_push(&mut body, 128, &[id_u32, out_idx_m, t_mul_r_m, val_r]);
    let ptr_out_m = alloc();
    spv_push(&mut body, 65, &[id_ptr_uni_f32, ptr_out_m, id_var_out, id_u0, out_idx_m]);
    spv_push(&mut body, 62, &[ptr_out_m, tot_m]);
    spv_push(&mut body, 249, &[lbl_m_r_done]);

    spv_push(&mut body, 248, &[lbl_m_r_done]);
    spv_push(&mut body, 249, &[lbl_m_done]);

    spv_push(&mut body, 248, &[lbl_m_done]);
    spv_push(&mut body, 249, &[lbl_end]);

    spv_push(&mut body, 248, &[lbl_end]);
    spv_push(&mut body, 253, &[]); // OpReturn
    spv_push(&mut body, 56, &[]); // OpFunctionEnd

    let mut module = Vec::with_capacity(5 + body.len());
    module.push(0x0723_0203);
    module.push(0x0001_0300); // SPIR-V 1.3
    module.push(0);
    module.push(next_id);
    module.push(0);
    module.extend_from_slice(&body);
    module
}

struct MappedVkBuffer {
    buffer: u64,
    memory: u64,
    mapped_ptr: *mut u8,
    size_bytes: usize,
}

// SAFETY: `mapped_ptr` is backed by a `HOST_VISIBLE | HOST_COHERENT` Vulkan allocation owned
// exclusively by its parent struct and synchronized via `Mutex<VulkanExecSlot>` + `VkFence`.
unsafe impl Send for MappedVkBuffer {}
unsafe impl Sync for MappedVkBuffer {}

struct VulkanExecSlot {
    x_buf: MappedVkBuffer,
    out_buf: MappedVkBuffer,
    desc_pool: u64,
    desc_set: u64,
    cmd_pool: u64,
    cmd_buf: *mut c_void,
    fence: u64,
    bound_w_buffer: u64,
}

// SAFETY: Synchronized behind `Mutex<VulkanExecSlot>`.
unsafe impl Send for VulkanExecSlot {}

/// Live hardware & execution telemetry for [`VulkanUmaEngine`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct VulkanEngineTelemetry {
    pub active: bool,
    pub adapter_name: String,
    pub uma_zero_copy: bool,
    pub subgroup_size: u32,
    pub q2_subgroup_pipeline_ready: bool,
    pub calibrated_gpu_lm_head_us: u64,
    pub calibrated_cpu_lm_head_us: u64,
    #[serde(default)]
    pub calibrated_gpu_shared_us: u64,
    #[serde(default)]
    pub calibrated_cpu_shared_us: u64,
    #[serde(default)]
    pub pinned_shared_expert_layers: u32,
    #[serde(default)]
    pub shared_expert_gpu_dispatches: u64,
    pub latency_fuse_gpu_single_tok_active: bool,
    pub latency_fuse_trips: u64,
    pub pinned_weight_bytes: u64,
    pub dispatch_count: u64,
    pub total_gpu_compute_us: u64,
}

#[repr(C)]
struct VkPhysicalDeviceSubgroupProperties {
    s_type: u32,
    p_next: *mut c_void,
    subgroup_size: u32,
    supported_stages: u32,
    supported_operations: u32,
    quad_operations_in_all_stages: u32,
}

#[repr(C)]
struct VkPhysicalDeviceProperties2 {
    s_type: u32,
    p_next: *mut c_void,
    properties: [u8; 824],
}

type PfnGetPhysicalDeviceProperties2 =
    unsafe extern "system" fn(*mut c_void, *mut VkPhysicalDeviceProperties2);

/// Persistent Zero-Copy Vulkan 1.3/1.4 Compute Engine (`FP16` + Zero-Barrier `RDNA 3.5` `Q2_G32` Subgroup).
pub struct VulkanUmaEngine {
    fns: VkFnTable,
    instance: *mut c_void,
    device: *mut c_void,
    queue: *mut c_void,
    adapter_name: String,
    uma_mem_type: u32,
    host_cached_mem_type: u32,
    uma_zero_copy: bool,
    subgroup_size: u32,
    usable_uma_bytes: u64,
    shader_module: u64,
    q2_shader_module: u64,
    desc_layout: u64,
    pipe_layout: u64,
    pipeline: u64,
    q2_pipeline: u64,
    exec: Mutex<VulkanExecSlot>,
    pinned_weight_bytes: AtomicU64,
    dispatch_count: AtomicU64,
    total_gpu_compute_us: AtomicU64,
    calibrated_gpu_lm_head_us: AtomicU64,
    calibrated_cpu_lm_head_us: AtomicU64,
    calibrated_gpu_shared_us: AtomicU64,
    calibrated_cpu_shared_us: AtomicU64,
    pinned_shared_expert_layers: AtomicU32,
    shared_expert_gpu_dispatches: AtomicU64,
    latency_fuse_gpu_single_tok: AtomicBool,
    latency_fuse_trips: AtomicU64,
    consecutive_slow_dispatches: AtomicU32,
}

// SAFETY: Vulkan handles are immutable after initialization, and queue/command-buffer submission
// is serialized through `exec: Mutex<VulkanExecSlot>`.
unsafe impl Send for VulkanUmaEngine {}
unsafe impl Sync for VulkanUmaEngine {}

fn find_memory_type(
    mem_props: &VkPhysicalDeviceMemoryProperties,
    type_bits: u32,
    required_flags: u32,
    preferred_flags: u32,
) -> Option<u32> {
    let count = (mem_props.memory_type_count as usize).min(32);
    let mut fallback: Option<u32> = None;
    for (i, mem_type) in mem_props.memory_types.iter().enumerate().take(count) {
        if (type_bits & (1u32 << i)) == 0 {
            continue;
        }
        let flags = mem_type.property_flags;
        if (flags & required_flags) == required_flags {
            if (flags & preferred_flags) == preferred_flags {
                return Some(i as u32);
            }
            if fallback.is_none() {
                fallback = Some(i as u32);
            }
        }
    }
    fallback
}

impl VulkanUmaEngine {
    /// Initialize the Vulkan Compute Engine on the host GPU (`AMD Radeon 840M` / discrete GPU).
    pub fn try_init() -> Result<Arc<Self>> {
        if std::env::var("VIVY_DISABLE_VULKAN")
            .ok()
            .is_some_and(|v| matches!(v.trim(), "1" | "true" | "TRUE"))
        {
            bail!("Vulkan disabled via VIVY_DISABLE_VULKAN=1");
        }

        #[cfg(windows)]
        let lib_name = "vulkan-1.dll";
        #[cfg(not(windows))]
        let lib_name = "libvulkan.so.1";

        // SAFETY: Loading standard OS Vulkan ICD loader.
        unsafe {
            let lib = libloading::Library::new(lib_name)
                .map_err(|e| anyhow::anyhow!("failed loading {lib_name}: {e}"))?;

            let create_instance = *lib.get::<PfnCreateInstance>(b"vkCreateInstance\0")?;
            let destroy_instance = *lib.get::<PfnDestroyInstance>(b"vkDestroyInstance\0")?;
            let enum_phys =
                *lib.get::<PfnEnumeratePhysicalDevices>(b"vkEnumeratePhysicalDevices\0")?;
            let get_props =
                *lib.get::<PfnGetPhysicalDeviceProperties>(b"vkGetPhysicalDeviceProperties\0")?;
            let get_mem_props = *lib.get::<PfnGetPhysicalDeviceMemoryProperties>(
                b"vkGetPhysicalDeviceMemoryProperties\0",
            )?;
            let get_q_props = *lib.get::<PfnGetPhysicalDeviceQueueFamilyProperties>(
                b"vkGetPhysicalDeviceQueueFamilyProperties\0",
            )?;
            let create_device = *lib.get::<PfnCreateDevice>(b"vkCreateDevice\0")?;
            let destroy_device = *lib.get::<PfnDestroyDevice>(b"vkDestroyDevice\0")?;
            let get_device_queue = *lib.get::<PfnGetDeviceQueue>(b"vkGetDeviceQueue\0")?;
            let create_buffer = *lib.get::<PfnCreateBuffer>(b"vkCreateBuffer\0")?;
            let destroy_buffer = *lib.get::<PfnDestroyBuffer>(b"vkDestroyBuffer\0")?;
            let get_buf_mem_reqs =
                *lib.get::<PfnGetBufferMemoryRequirements>(b"vkGetBufferMemoryRequirements\0")?;
            let alloc_mem = *lib.get::<PfnAllocateMemory>(b"vkAllocateMemory\0")?;
            let free_mem = *lib.get::<PfnFreeMemory>(b"vkFreeMemory\0")?;
            let bind_buf_mem = *lib.get::<PfnBindBufferMemory>(b"vkBindBufferMemory\0")?;
            let map_mem = *lib.get::<PfnMapMemory>(b"vkMapMemory\0")?;
            let unmap_mem = *lib.get::<PfnUnmapMemory>(b"vkUnmapMemory\0")?;
            let create_shader = *lib.get::<PfnCreateShaderModule>(b"vkCreateShaderModule\0")?;
            let destroy_shader = *lib.get::<PfnDestroyShaderModule>(b"vkDestroyShaderModule\0")?;
            let create_desc_layout =
                *lib.get::<PfnCreateDescriptorSetLayout>(b"vkCreateDescriptorSetLayout\0")?;
            let destroy_desc_layout =
                *lib.get::<PfnDestroyDescriptorSetLayout>(b"vkDestroyDescriptorSetLayout\0")?;
            let create_pipe_layout =
                *lib.get::<PfnCreatePipelineLayout>(b"vkCreatePipelineLayout\0")?;
            let destroy_pipe_layout =
                *lib.get::<PfnDestroyPipelineLayout>(b"vkDestroyPipelineLayout\0")?;
            let create_comp_pipes =
                *lib.get::<PfnCreateComputePipelines>(b"vkCreateComputePipelines\0")?;
            let destroy_pipe = *lib.get::<PfnDestroyPipeline>(b"vkDestroyPipeline\0")?;
            let create_desc_pool =
                *lib.get::<PfnCreateDescriptorPool>(b"vkCreateDescriptorPool\0")?;
            let destroy_desc_pool =
                *lib.get::<PfnDestroyDescriptorPool>(b"vkDestroyDescriptorPool\0")?;
            let alloc_desc_sets =
                *lib.get::<PfnAllocateDescriptorSets>(b"vkAllocateDescriptorSets\0")?;
            let update_desc_sets =
                *lib.get::<PfnUpdateDescriptorSets>(b"vkUpdateDescriptorSets\0")?;
            let create_cmd_pool = *lib.get::<PfnCreateCommandPool>(b"vkCreateCommandPool\0")?;
            let destroy_cmd_pool = *lib.get::<PfnDestroyCommandPool>(b"vkDestroyCommandPool\0")?;
            let alloc_cmd_bufs =
                *lib.get::<PfnAllocateCommandBuffers>(b"vkAllocateCommandBuffers\0")?;
            let reset_cmd_buf = *lib.get::<PfnResetCommandBuffer>(b"vkResetCommandBuffer\0")?;
            let begin_cmd_buf = *lib.get::<PfnBeginCommandBuffer>(b"vkBeginCommandBuffer\0")?;
            let end_cmd_buf = *lib.get::<PfnEndCommandBuffer>(b"vkEndCommandBuffer\0")?;
            let cmd_bind_pipe = *lib.get::<PfnCmdBindPipeline>(b"vkCmdBindPipeline\0")?;
            let cmd_bind_desc =
                *lib.get::<PfnCmdBindDescriptorSets>(b"vkCmdBindDescriptorSets\0")?;
            let cmd_push_const = *lib.get::<PfnCmdPushConstants>(b"vkCmdPushConstants\0")?;
            let cmd_dispatch = *lib.get::<PfnCmdDispatch>(b"vkCmdDispatch\0")?;
            let cmd_barrier = *lib.get::<PfnCmdPipelineBarrier>(b"vkCmdPipelineBarrier\0")?;
            let create_fence = *lib.get::<PfnCreateFence>(b"vkCreateFence\0")?;
            let destroy_fence = *lib.get::<PfnDestroyFence>(b"vkDestroyFence\0")?;
            let reset_fences = *lib.get::<PfnResetFences>(b"vkResetFences\0")?;
            let wait_fences = *lib.get::<PfnWaitForFences>(b"vkWaitForFences\0")?;
            let queue_submit = *lib.get::<PfnQueueSubmit>(b"vkQueueSubmit\0")?;

            let app_name = b"cautreo-v3-vulkan-uma\0";
            let mut instance: *mut c_void = ptr::null_mut();
            for api_ver in [(1u32 << 22) | (3u32 << 12), (1u32 << 22)] {
                let app_info = VkApplicationInfo {
                    s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
                    p_next: ptr::null(),
                    p_application_name: app_name.as_ptr().cast(),
                    application_version: 1,
                    p_engine_name: app_name.as_ptr().cast(),
                    engine_version: 1,
                    api_version: api_ver,
                };
                let ic = VkInstanceCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    p_application_info: &app_info,
                    enabled_layer_count: 0,
                    pp_enabled_layer_names: ptr::null(),
                    enabled_extension_count: 0,
                    pp_enabled_extension_names: ptr::null(),
                };
                if create_instance(&ic, ptr::null(), &mut instance) == VK_SUCCESS
                    && !instance.is_null()
                {
                    break;
                }
                instance = ptr::null_mut();
            }
            if instance.is_null() {
                bail!("vkCreateInstance failed");
            }

            let mut dev_count = 0u32;
            if enum_phys(instance, &mut dev_count, ptr::null_mut()) != VK_SUCCESS || dev_count == 0
            {
                destroy_instance(instance, ptr::null());
                bail!("no Vulkan physical devices found");
            }
            let mut phys_devs = vec![ptr::null_mut(); dev_count as usize];
            let eres = enum_phys(instance, &mut dev_count, phys_devs.as_mut_ptr());
            if eres != VK_SUCCESS && eres != VK_INCOMPLETE {
                destroy_instance(instance, ptr::null());
                bail!("vkEnumeratePhysicalDevices failed: {eres}");
            }

            let phys = phys_devs[0];
            let mut props_buf = [0u8; 1024];
            get_props(phys, props_buf.as_mut_ptr());
            let adapter_name = CStr::from_bytes_until_nul(&props_buf[20..276])
                .map(|c| c.to_string_lossy().into_owned())
                .unwrap_or_else(|_| "Vulkan GPU".to_string());

            let mut subgroup_size = 64u32;
            if let Ok(get_props2) =
                lib.get::<PfnGetPhysicalDeviceProperties2>(b"vkGetPhysicalDeviceProperties2\0")
            {
                let mut sg_props = VkPhysicalDeviceSubgroupProperties {
                    s_type: 1_000_094_000, // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES
                    p_next: ptr::null_mut(),
                    subgroup_size: 0,
                    supported_stages: 0,
                    supported_operations: 0,
                    quad_operations_in_all_stages: 0,
                };
                let mut p2 = VkPhysicalDeviceProperties2 {
                    s_type: 1_000_059_001, // VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2
                    p_next: (&mut sg_props as *mut VkPhysicalDeviceSubgroupProperties).cast(),
                    properties: [0u8; 824],
                };
                get_props2(phys, &mut p2);
                if sg_props.subgroup_size > 0 {
                    subgroup_size = sg_props.subgroup_size;
                }
            }

            let mut mem_props = std::mem::zeroed::<VkPhysicalDeviceMemoryProperties>();
            get_mem_props(phys, &mut mem_props);

            let heap_cnt = (mem_props.memory_heap_count as usize).min(16);
            let mut dev_local_bytes = 0u64;
            for h in mem_props.memory_heaps.iter().take(heap_cnt) {
                if (h.flags & 0x1) != 0 {
                    dev_local_bytes = dev_local_bytes.saturating_add(h.size);
                }
            }

            let mut qf_count = 0u32;
            get_q_props(phys, &mut qf_count, ptr::null_mut());
            if qf_count == 0 {
                destroy_instance(instance, ptr::null());
                bail!("physical device reported 0 queue families");
            }
            let mut qfs = vec![VkQueueFamilyProperties::default(); qf_count as usize];
            get_q_props(phys, &mut qf_count, qfs.as_mut_ptr());

            // Prefer dedicated async compute queue family if present, else any compute-capable family.
            let compute_qf = qfs
                .iter()
                .enumerate()
                .find(|(_, q)| {
                    (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0
                        && (q.queue_flags & 0x1) == 0
                        && q.queue_count > 0
                })
                .or_else(|| {
                    qfs.iter().enumerate().find(|(_, q)| {
                        (q.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0 && q.queue_count > 0
                    })
                })
                .map(|(idx, _)| idx as u32);
            let Some(queue_family_idx) = compute_qf else {
                destroy_instance(instance, ptr::null());
                bail!("no Vulkan compute queue family available");
            };

            let prio = 1.0f32;
            let qci = VkDeviceQueueCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                queue_family_index: queue_family_idx,
                queue_count: 1,
                p_queue_priorities: &prio,
            };
            let dci = VkDeviceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                queue_create_info_count: 1,
                p_queue_create_infos: &qci,
                enabled_layer_count: 0,
                pp_enabled_layer_names: ptr::null(),
                enabled_extension_count: 0,
                pp_enabled_extension_names: ptr::null(),
                p_enabled_features: ptr::null(),
            };
            let mut device: *mut c_void = ptr::null_mut();
            let dres = create_device(phys, &dci, ptr::null(), &mut device);
            if dres != VK_SUCCESS || device.is_null() {
                destroy_instance(instance, ptr::null());
                bail!("vkCreateDevice failed: {dres}");
            }

            let mut queue: *mut c_void = ptr::null_mut();
            get_device_queue(device, queue_family_idx, 0, &mut queue);

            // Probe buffer memory type mask
            let probe_bci = VkBufferCreateInfo {
                s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                size: 4096,
                usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
                queue_family_index_count: 0,
                p_queue_family_indices: ptr::null(),
            };
            let mut probe_buf = 0u64;
            if create_buffer(device, &probe_bci, ptr::null(), &mut probe_buf) != VK_SUCCESS {
                destroy_device(device, ptr::null());
                destroy_instance(instance, ptr::null());
                bail!("vkCreateBuffer probe failed");
            }
            let mut probe_reqs = VkMemoryRequirements::default();
            get_buf_mem_reqs(device, probe_buf, &mut probe_reqs);
            destroy_buffer(device, probe_buf, ptr::null());

            let req_vis_coh = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            let Some(uma_mem_type) = find_memory_type(
                &mem_props,
                probe_reqs.memory_type_bits,
                req_vis_coh,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            ) else {
                destroy_device(device, ptr::null());
                destroy_instance(instance, ptr::null());
                bail!("no HOST_VISIBLE | HOST_COHERENT Vulkan memory type");
            };
            let uma_zero_copy = (mem_props.memory_types[uma_mem_type as usize].property_flags
                & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                != 0;
            let host_cached_mem_type = find_memory_type(
                &mem_props,
                probe_reqs.memory_type_bits,
                req_vis_coh,
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            )
            .unwrap_or(uma_mem_type);

            let alloc_mapped = |size_bytes: usize, mem_type: u32| -> Result<MappedVkBuffer> {
                let bci = VkBufferCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    size: size_bytes as u64,
                    usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                    sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
                    queue_family_index_count: 0,
                    p_queue_family_indices: ptr::null(),
                };
                let mut buf = 0u64;
                let r1 = create_buffer(device, &bci, ptr::null(), &mut buf);
                if r1 != VK_SUCCESS {
                    bail!("vkCreateBuffer({size_bytes} B) failed: {r1}");
                }
                let mut mreqs = VkMemoryRequirements::default();
                get_buf_mem_reqs(device, buf, &mut mreqs);
                let mai = VkMemoryAllocateInfo {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                    p_next: ptr::null(),
                    allocation_size: mreqs.size,
                    memory_type_index: mem_type,
                };
                let mut mem = 0u64;
                let r2 = alloc_mem(device, &mai, ptr::null(), &mut mem);
                if r2 != VK_SUCCESS {
                    destroy_buffer(device, buf, ptr::null());
                    bail!("vkAllocateMemory({} B) failed: {r2}", mreqs.size);
                }
                let r3 = bind_buf_mem(device, buf, mem, 0);
                if r3 != VK_SUCCESS {
                    free_mem(device, mem, ptr::null());
                    destroy_buffer(device, buf, ptr::null());
                    bail!("vkBindBufferMemory failed: {r3}");
                }
                let mut ptr_out: *mut c_void = ptr::null_mut();
                let r4 = map_mem(device, mem, 0, size_bytes as u64, 0, &mut ptr_out);
                if r4 != VK_SUCCESS || ptr_out.is_null() {
                    free_mem(device, mem, ptr::null());
                    destroy_buffer(device, buf, ptr::null());
                    bail!("vkMapMemory failed: {r4}");
                }
                Ok(MappedVkBuffer {
                    buffer: buf,
                    memory: mem,
                    mapped_ptr: ptr_out.cast::<u8>(),
                    size_bytes,
                })
            };

            // Pre-allocate 16 MiB X input buffer and 16 MiB HOST_CACHED output logits buffer
            let x_buf = alloc_mapped(16 * 1024 * 1024, uma_mem_type)?;
            let out_buf = alloc_mapped(16 * 1024 * 1024, host_cached_mem_type)?;

            // Compile SPIR-V compute shader module
            let spirv = build_f16_gemm_spirv();
            let smci = VkShaderModuleCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                code_size: spirv.len() * 4,
                p_code: spirv.as_ptr(),
            };
            let mut shader_module = 0u64;
            let sres = create_shader(device, &smci, ptr::null(), &mut shader_module);
            if sres != VK_SUCCESS {
                bail!("vkCreateShaderModule failed: {sres}");
            }

            let bindings = [
                VkDescriptorSetLayoutBinding {
                    binding: 0,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                    p_immutable_samplers: ptr::null(),
                },
                VkDescriptorSetLayoutBinding {
                    binding: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                    p_immutable_samplers: ptr::null(),
                },
                VkDescriptorSetLayoutBinding {
                    binding: 2,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                    p_immutable_samplers: ptr::null(),
                },
            ];
            let dslci = VkDescriptorSetLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                binding_count: 3,
                p_bindings: bindings.as_ptr(),
            };
            let mut desc_layout = 0u64;
            if create_desc_layout(device, &dslci, ptr::null(), &mut desc_layout) != VK_SUCCESS {
                bail!("vkCreateDescriptorSetLayout failed");
            }

            let pc_range = VkPushConstantRange {
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                offset: 0,
                size: std::mem::size_of::<GemmPushConstantsC>() as u32,
            };
            let plci = VkPipelineLayoutCreateInfo {
                s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                set_layout_count: 1,
                p_set_layouts: &desc_layout,
                push_constant_range_count: 1,
                p_push_constant_ranges: &pc_range,
            };
            let mut pipe_layout = 0u64;
            if create_pipe_layout(device, &plci, ptr::null(), &mut pipe_layout) != VK_SUCCESS {
                bail!("vkCreatePipelineLayout failed");
            }

            let entry_cstr = b"main\0";
            let cpci = VkComputePipelineCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                stage: VkPipelineShaderStageCreateInfo {
                    s_type: 18, // VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VK_SHADER_STAGE_COMPUTE_BIT,
                    module: shader_module,
                    p_name: entry_cstr.as_ptr().cast(),
                    p_specialization_info: ptr::null(),
                },
                layout: pipe_layout,
                base_pipeline_handle: 0,
                base_pipeline_index: -1,
            };
            let mut pipeline = 0u64;
            let pres = create_comp_pipes(device, 0, 1, &cpci, ptr::null(), &mut pipeline);
            if pres != VK_SUCCESS {
                bail!("vkCreateComputePipelines failed: {pres}");
            }

            // Compile Zero-Barrier SPIR-V 1.3 `Q2_G32` Subgroup compute pipeline (`RDNA 3.5` fast-path)
            let q2_spirv = build_q2_g32_subgroup_gemm_spirv();
            let q2_smci = VkShaderModuleCreateInfo {
                s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                code_size: q2_spirv.len() * 4,
                p_code: q2_spirv.as_ptr(),
            };
            let mut q2_shader_module = 0u64;
            let mut q2_pipeline = 0u64;
            if create_shader(device, &q2_smci, ptr::null(), &mut q2_shader_module) == VK_SUCCESS
                && q2_shader_module != 0
            {
                let q2_cpci = VkComputePipelineCreateInfo {
                    s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    p_next: ptr::null(),
                    flags: 0,
                    stage: VkPipelineShaderStageCreateInfo {
                        s_type: 18,
                        p_next: ptr::null(),
                        flags: 0,
                        stage: VK_SHADER_STAGE_COMPUTE_BIT,
                        module: q2_shader_module,
                        p_name: entry_cstr.as_ptr().cast(),
                        p_specialization_info: ptr::null(),
                    },
                    layout: pipe_layout,
                    base_pipeline_handle: 0,
                    base_pipeline_index: -1,
                };
                if create_comp_pipes(device, 0, 1, &q2_cpci, ptr::null(), &mut q2_pipeline)
                    != VK_SUCCESS
                {
                    destroy_shader(device, q2_shader_module, ptr::null());
                    q2_shader_module = 0;
                    q2_pipeline = 0;
                }
            }

            let pool_size = VkDescriptorPoolSize {
                ty: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 3,
            };
            let dpci = VkDescriptorPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                max_sets: 1,
                pool_size_count: 1,
                p_pool_sizes: &pool_size,
            };
            let mut desc_pool = 0u64;
            if create_desc_pool(device, &dpci, ptr::null(), &mut desc_pool) != VK_SUCCESS {
                bail!("vkCreateDescriptorPool failed");
            }
            let dsai = VkDescriptorSetAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: ptr::null(),
                descriptor_pool: desc_pool,
                descriptor_set_count: 1,
                p_set_layouts: &desc_layout,
            };
            let mut desc_set = 0u64;
            if alloc_desc_sets(device, &dsai, &mut desc_set) != VK_SUCCESS {
                bail!("vkAllocateDescriptorSets failed");
            }

            let cp_info = VkCommandPoolCreateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                p_next: ptr::null(),
                flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queue_family_index: queue_family_idx,
            };
            let mut cmd_pool = 0u64;
            if create_cmd_pool(device, &cp_info, ptr::null(), &mut cmd_pool) != VK_SUCCESS {
                bail!("vkCreateCommandPool failed");
            }
            let cb_info = VkCommandBufferAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                p_next: ptr::null(),
                command_pool: cmd_pool,
                level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                command_buffer_count: 1,
            };
            let mut cmd_buf: *mut c_void = ptr::null_mut();
            if alloc_cmd_bufs(device, &cb_info, &mut cmd_buf) != VK_SUCCESS || cmd_buf.is_null() {
                bail!("vkAllocateCommandBuffers failed");
            }

            let fci = VkFenceCreateInfo {
                s_type: VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
            };
            let mut fence = 0u64;
            if create_fence(device, &fci, ptr::null(), &mut fence) != VK_SUCCESS {
                bail!("vkCreateFence failed");
            }

            let usable_uma_bytes = (dev_local_bytes * 65) / 100;
            let fns = VkFnTable {
                _lib: lib,
                destroy_instance,
                destroy_device,
                create_buffer,
                destroy_buffer,
                get_buf_mem_reqs,
                alloc_mem,
                free_mem,
                bind_buf_mem,
                map_mem,
                unmap_mem,
                destroy_shader,
                destroy_desc_layout,
                destroy_pipe_layout,
                destroy_pipe,
                destroy_desc_pool,
                update_desc_sets,
                destroy_cmd_pool,
                reset_cmd_buf,
                begin_cmd_buf,
                end_cmd_buf,
                cmd_bind_pipe,
                cmd_bind_desc,
                cmd_push_const,
                cmd_dispatch,
                cmd_barrier,
                destroy_fence,
                reset_fences,
                wait_fences,
                queue_submit,
            };

            Ok(Arc::new(Self {
                fns,
                instance,
                device,
                queue,
                adapter_name,
                uma_mem_type,
                host_cached_mem_type,
                uma_zero_copy,
                subgroup_size,
                usable_uma_bytes,
                shader_module,
                q2_shader_module,
                desc_layout,
                pipe_layout,
                pipeline,
                q2_pipeline,
                exec: Mutex::new(VulkanExecSlot {
                    x_buf,
                    out_buf,
                    desc_pool,
                    desc_set,
                    cmd_pool,
                    cmd_buf,
                    fence,
                    bound_w_buffer: 0,
                }),
                pinned_weight_bytes: AtomicU64::new(0),
                dispatch_count: AtomicU64::new(0),
                total_gpu_compute_us: AtomicU64::new(0),
                calibrated_gpu_lm_head_us: AtomicU64::new(0),
                calibrated_cpu_lm_head_us: AtomicU64::new(0),
                calibrated_gpu_shared_us: AtomicU64::new(0),
                calibrated_cpu_shared_us: AtomicU64::new(0),
                pinned_shared_expert_layers: AtomicU32::new(0),
                shared_expert_gpu_dispatches: AtomicU64::new(0),
                latency_fuse_gpu_single_tok: AtomicBool::new(q2_pipeline != 0),
                latency_fuse_trips: AtomicU64::new(0),
                consecutive_slow_dispatches: AtomicU32::new(0),
            }))
        }
    }

    #[must_use]
    pub fn usable_uma_budget_bytes(&self) -> u64 {
        self.usable_uma_bytes
    }

    #[must_use]
    pub fn pinned_weight_bytes_now(&self) -> u64 {
        self.pinned_weight_bytes.load(Ordering::Relaxed)
    }

    #[must_use]
    pub fn has_q2_subgroup_pipeline(&self) -> bool {
        self.q2_pipeline != 0
    }

    pub fn record_shared_expert_calibration(&self, gpu_us: u64, cpu_us: u64) {
        self.calibrated_gpu_shared_us
            .store(gpu_us, Ordering::Relaxed);
        self.calibrated_cpu_shared_us
            .store(cpu_us, Ordering::Relaxed);
    }

    /// Overlap Latency Fuse for intra-layer `GPU Shared-Path || CPU Specialist-Path`:
    /// - Multi-token prefill / MTP (`tokens >= 2`): always dispatches `Shared Expert` on GPU in parallel with CPU specialists.
    /// - Single-token decode (`tokens == 1`): dispatches `Shared Expert` on GPU whenever `force_gpu` is set,
    ///   whenever at least one routed specialist requires cold NVMe paging (`has_cold_nvme_specialist`, hiding 100%
    ///   of GPU dispatch latency underneath NVMe + CPU specialist work), or when calibrated 1-token GPU latency <= CPU.
    #[must_use]
    pub fn should_dispatch_shared_expert_gpu(
        &self,
        tokens: usize,
        has_cold_nvme_specialist: bool,
        force_gpu: bool,
    ) -> bool {
        if self.q2_pipeline == 0 || tokens == 0 {
            return false;
        }
        if force_gpu || tokens >= 2 || has_cold_nvme_specialist {
            return true;
        }
        let g = self.calibrated_gpu_shared_us.load(Ordering::Relaxed);
        let c = self.calibrated_cpu_shared_us.load(Ordering::Relaxed);
        // Keep FP32 GPU Shared-Expert uniform across all 48 layers unless GPU overlap is >1.5x slower (e.g., software driver)
        g > 0 && (g * 2) <= (c * 3)
    }

    pub fn record_latency_calibration(&self, gpu_us: u64, cpu_us: u64) {
        self.calibrated_gpu_lm_head_us
            .store(gpu_us, Ordering::Relaxed);
        self.calibrated_cpu_lm_head_us
            .store(cpu_us, Ordering::Relaxed);
        let prefer_gpu = self.q2_pipeline != 0 && gpu_us <= cpu_us;
        self.latency_fuse_gpu_single_tok
            .store(prefer_gpu, Ordering::Relaxed);
        if !prefer_gpu {
            self.latency_fuse_trips.fetch_add(1, Ordering::Relaxed);
        }
        self.consecutive_slow_dispatches.store(0, Ordering::Relaxed);
    }

    #[must_use]
    pub fn should_dispatch_q2_gpu(&self, tokens: usize) -> bool {
        if self.q2_pipeline == 0 {
            return false;
        }
        if tokens >= 4 {
            // Multi-token prefill / batch projections benefit strongly from GPU throughput
            return true;
        }
        self.latency_fuse_gpu_single_tok.load(Ordering::Relaxed)
    }

    pub fn observe_single_tok_gpu_latency(&self, elapsed_us: u64) {
        let cpu_ref = self.calibrated_cpu_lm_head_us.load(Ordering::Relaxed);
        if cpu_ref > 0 && elapsed_us > (cpu_ref * 3) / 2 {
            let prev = self
                .consecutive_slow_dispatches
                .fetch_add(1, Ordering::Relaxed);
            if prev + 1 >= 3
                && self
                    .latency_fuse_gpu_single_tok
                    .swap(false, Ordering::Relaxed)
            {
                self.latency_fuse_trips.fetch_add(1, Ordering::Relaxed);
            }
        } else {
            self.consecutive_slow_dispatches.store(0, Ordering::Relaxed);
        }
    }

    #[must_use]
    pub fn telemetry(&self) -> VulkanEngineTelemetry {
        VulkanEngineTelemetry {
            active: true,
            adapter_name: self.adapter_name.clone(),
            uma_zero_copy: self.uma_zero_copy,
            subgroup_size: self.subgroup_size,
            q2_subgroup_pipeline_ready: self.q2_pipeline != 0,
            calibrated_gpu_lm_head_us: self.calibrated_gpu_lm_head_us.load(Ordering::Relaxed),
            calibrated_cpu_lm_head_us: self.calibrated_cpu_lm_head_us.load(Ordering::Relaxed),
            calibrated_gpu_shared_us: self.calibrated_gpu_shared_us.load(Ordering::Relaxed),
            calibrated_cpu_shared_us: self.calibrated_cpu_shared_us.load(Ordering::Relaxed),
            pinned_shared_expert_layers: self.pinned_shared_expert_layers.load(Ordering::Relaxed),
            shared_expert_gpu_dispatches: self
                .shared_expert_gpu_dispatches
                .load(Ordering::Relaxed),
            latency_fuse_gpu_single_tok_active: self
                .latency_fuse_gpu_single_tok
                .load(Ordering::Relaxed),
            latency_fuse_trips: self.latency_fuse_trips.load(Ordering::Relaxed),
            pinned_weight_bytes: self.pinned_weight_bytes.load(Ordering::Relaxed),
            dispatch_count: self.dispatch_count.load(Ordering::Relaxed),
            total_gpu_compute_us: self.total_gpu_compute_us.load(Ordering::Relaxed),
        }
    }

    fn alloc_uma_weight_buffer(&self, byte_len: usize) -> Result<MappedVkBuffer> {
        // SAFETY: Valid `self.device` and checked return codes.
        unsafe {
            let bci = VkBufferCreateInfo {
                s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                p_next: ptr::null(),
                flags: 0,
                size: byte_len as u64,
                usage: VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
                queue_family_index_count: 0,
                p_queue_family_indices: ptr::null(),
            };
            let mut buf = 0u64;
            let r1 = (self.fns.create_buffer)(self.device, &bci, ptr::null(), &mut buf);
            if r1 != VK_SUCCESS {
                bail!("vkCreateBuffer weight({byte_len} B) failed: {r1}");
            }
            let mut mreqs = VkMemoryRequirements::default();
            (self.fns.get_buf_mem_reqs)(self.device, buf, &mut mreqs);
            let mai = VkMemoryAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                p_next: ptr::null(),
                allocation_size: mreqs.size,
                memory_type_index: self.uma_mem_type,
            };
            let mut mem = 0u64;
            let r2 = (self.fns.alloc_mem)(self.device, &mai, ptr::null(), &mut mem);
            if r2 != VK_SUCCESS {
                (self.fns.destroy_buffer)(self.device, buf, ptr::null());
                bail!("vkAllocateMemory weight({} B) failed: {r2}", mreqs.size);
            }
            let r3 = (self.fns.bind_buf_mem)(self.device, buf, mem, 0);
            if r3 != VK_SUCCESS {
                (self.fns.free_mem)(self.device, mem, ptr::null());
                (self.fns.destroy_buffer)(self.device, buf, ptr::null());
                bail!("vkBindBufferMemory weight failed: {r3}");
            }
            let mut mapped: *mut c_void = ptr::null_mut();
            let r4 = (self.fns.map_mem)(self.device, mem, 0, byte_len as u64, 0, &mut mapped);
            if r4 != VK_SUCCESS || mapped.is_null() {
                (self.fns.free_mem)(self.device, mem, ptr::null());
                (self.fns.destroy_buffer)(self.device, buf, ptr::null());
                bail!("vkMapMemory weight failed: {r4}");
            }
            Ok(MappedVkBuffer {
                buffer: buf,
                memory: mem,
                mapped_ptr: mapped.cast::<u8>(),
                size_bytes: byte_len,
            })
        }
    }

    fn free_mapped_buffer(&self, b: &MappedVkBuffer) {
        // SAFETY: Valid handles created on `self.device`.
        unsafe {
            (self.fns.unmap_mem)(self.device, b.memory);
            (self.fns.destroy_buffer)(self.device, b.buffer, ptr::null());
            (self.fns.free_mem)(self.device, b.memory, ptr::null());
        }
    }
}

impl Drop for VulkanUmaEngine {
    fn drop(&mut self) {
        let _ = self.host_cached_mem_type;
        // SAFETY: Destroying all Vulkan objects in reverse creation order before device/instance.
        unsafe {
            if let Ok(slot) = self.exec.get_mut() {
                (self.fns.destroy_fence)(self.device, slot.fence, ptr::null());
                (self.fns.destroy_cmd_pool)(self.device, slot.cmd_pool, ptr::null());
                (self.fns.destroy_desc_pool)(self.device, slot.desc_pool, ptr::null());
                (self.fns.unmap_mem)(self.device, slot.x_buf.memory);
                (self.fns.destroy_buffer)(self.device, slot.x_buf.buffer, ptr::null());
                (self.fns.free_mem)(self.device, slot.x_buf.memory, ptr::null());
                (self.fns.unmap_mem)(self.device, slot.out_buf.memory);
                (self.fns.destroy_buffer)(self.device, slot.out_buf.buffer, ptr::null());
                (self.fns.free_mem)(self.device, slot.out_buf.memory, ptr::null());
            }
            if self.q2_pipeline != 0 {
                (self.fns.destroy_pipe)(self.device, self.q2_pipeline, ptr::null());
            }
            if self.q2_shader_module != 0 {
                (self.fns.destroy_shader)(self.device, self.q2_shader_module, ptr::null());
            }
            (self.fns.destroy_pipe)(self.device, self.pipeline, ptr::null());
            (self.fns.destroy_pipe_layout)(self.device, self.pipe_layout, ptr::null());
            (self.fns.destroy_desc_layout)(self.device, self.desc_layout, ptr::null());
            (self.fns.destroy_shader)(self.device, self.shader_module, ptr::null());
            (self.fns.destroy_device)(self.device, ptr::null());
            (self.fns.destroy_instance)(self.instance, ptr::null());
        }
    }
}

/// Zero-copy UMA-pinned `[rows, cols]` `FP16` matrix executing directly on the Vulkan GPU.
pub struct VulkanPinnedF16Matrix {
    engine: Arc<VulkanUmaEngine>,
    w_buf: MappedVkBuffer,
    rows: usize,
    cols: usize,
}

impl VulkanPinnedF16Matrix {
    /// Allocate a zero-copy UMA buffer of `rows * cols * 2` bytes and populate it via `loader_fn`
    /// directly into mapped GPU memory (`0` intermediate CPU heap buffer!).
    pub fn new_with_loader(
        engine: Arc<VulkanUmaEngine>,
        rows: usize,
        cols: usize,
        loader_fn: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<Self> {
        if cols == 0 || !cols.is_multiple_of(2) {
            bail!("VulkanPinnedF16Matrix requires positive even cols, got {cols}");
        }
        let byte_len = rows
            .checked_mul(cols)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| anyhow::anyhow!("FP16 matrix byte size overflow"))?;
        if byte_len > 0xFFFF_FFF0usize {
            bail!("FP16 matrix exceeds 4 GiB single storage buffer range");
        }
        let w_buf = engine.alloc_uma_weight_buffer(byte_len)?;
        // SAFETY: `w_buf.mapped_ptr` points to `byte_len` valid coherent mapped bytes.
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(w_buf.mapped_ptr, byte_len) };
        if let Err(e) = loader_fn(dst_slice) {
            engine.free_mapped_buffer(&w_buf);
            return Err(e);
        }
        engine
            .pinned_weight_bytes
            .fetch_add(byte_len as u64, Ordering::Relaxed);
        Ok(Self {
            engine,
            w_buf,
            rows,
            cols,
        })
    }

    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[must_use]
    pub fn engine(&self) -> &Arc<VulkanUmaEngine> {
        &self.engine
    }

    /// Execute `Y = X * W_f16^T` (`[tokens, cols] @ [rows, cols]^T -> [tokens, rows]`) on the Vulkan Compute Queue.
    pub fn matmul_f32(&self, x_flat: &[f32], tokens: usize) -> Result<Vec<f32>> {
        if x_flat.len() != tokens * self.cols {
            bail!(
                "VulkanPinnedF16Matrix::matmul_f32 x_flat len {} != tokens({}) * cols({})",
                x_flat.len(),
                tokens,
                self.cols
            );
        }
        if tokens == 0 || self.rows == 0 {
            return Ok(Vec::new());
        }

        let mut slot = self
            .engine
            .exec
            .lock()
            .map_err(|_| anyhow::anyhow!("VulkanExecSlot mutex poisoned"))?;
        let max_tok_x = slot.x_buf.size_bytes / (self.cols * 4);
        let max_tok_out = slot.out_buf.size_bytes / (self.rows * 4);
        let chunk_tokens = max_tok_x.min(max_tok_out);
        if chunk_tokens == 0 {
            bail!(
                "single-token matrix dimensions (rows={}, cols={}) exceed 16 MiB Vulkan I/O buffers",
                self.rows,
                self.cols
            );
        }

        let mut out = vec![0.0f32; tokens * self.rows];
        let grid_x = self.rows.min(32_768) as u32;
        let grid_z = self.rows.div_ceil(32_768) as u32;

        // SAFETY: Valid mapped coherent buffers, descriptor sets, command buffer, and fence.
        unsafe {
            if slot.bound_w_buffer != self.w_buf.buffer {
                let d_w = VkDescriptorBufferInfo {
                    buffer: self.w_buf.buffer,
                    offset: 0,
                    range: self.w_buf.size_bytes as u64,
                };
                let d_x = VkDescriptorBufferInfo {
                    buffer: slot.x_buf.buffer,
                    offset: 0,
                    range: slot.x_buf.size_bytes as u64,
                };
                let d_o = VkDescriptorBufferInfo {
                    buffer: slot.out_buf.buffer,
                    offset: 0,
                    range: slot.out_buf.size_bytes as u64,
                };
                let writes = [
                    VkWriteDescriptorSet {
                        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        p_next: ptr::null(),
                        dst_set: slot.desc_set,
                        dst_binding: 0,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        p_image_info: ptr::null(),
                        p_buffer_info: &d_w,
                        p_texel_buffer_view: ptr::null(),
                    },
                    VkWriteDescriptorSet {
                        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        p_next: ptr::null(),
                        dst_set: slot.desc_set,
                        dst_binding: 1,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        p_image_info: ptr::null(),
                        p_buffer_info: &d_x,
                        p_texel_buffer_view: ptr::null(),
                    },
                    VkWriteDescriptorSet {
                        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        p_next: ptr::null(),
                        dst_set: slot.desc_set,
                        dst_binding: 2,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        p_image_info: ptr::null(),
                        p_buffer_info: &d_o,
                        p_texel_buffer_view: ptr::null(),
                    },
                ];
                (self.engine.fns.update_desc_sets)(
                    self.engine.device,
                    3,
                    writes.as_ptr(),
                    0,
                    ptr::null(),
                );
                slot.bound_w_buffer = self.w_buf.buffer;
            }

            let fns = &self.engine.fns;
            let mut tok_start = 0usize;
            while tok_start < tokens {
                let cur_toks = (tokens - tok_start).min(chunk_tokens);
                let cur_x_bytes = cur_toks * self.cols * 4;
                let cur_out_elems = cur_toks * self.rows;
                let cur_out_bytes = cur_out_elems * 4;

                let t0 = Instant::now();
                ptr::copy_nonoverlapping(
                    x_flat[tok_start * self.cols..].as_ptr().cast::<u8>(),
                    slot.x_buf.mapped_ptr,
                    cur_x_bytes,
                );

                let _ = (fns.reset_cmd_buf)(slot.cmd_buf, 0);
                let begin_info = VkCommandBufferBeginInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: ptr::null(),
                };
                if (fns.begin_cmd_buf)(slot.cmd_buf, &begin_info) != VK_SUCCESS {
                    bail!("vkBeginCommandBuffer failed");
                }

                (fns.cmd_bind_pipe)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.engine.pipeline,
                );
                (fns.cmd_bind_desc)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.engine.pipe_layout,
                    0,
                    1,
                    &slot.desc_set,
                    0,
                    ptr::null(),
                );
                let pc = GemmPushConstantsC {
                    rows: self.rows as u32,
                    half_pairs: (self.cols / 2) as u32,
                    tokens: cur_toks as u32,
                    vnni_align: 0,
                };
                (fns.cmd_push_const)(
                    slot.cmd_buf,
                    self.engine.pipe_layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<GemmPushConstantsC>() as u32,
                    (&pc as *const GemmPushConstantsC).cast(),
                );
                (fns.cmd_dispatch)(slot.cmd_buf, grid_x, cur_toks as u32, grid_z);

                let mem_barrier = VkMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_HOST_READ_BIT,
                };
                (fns.cmd_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    0,
                    1,
                    &mem_barrier,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                );

                if (fns.end_cmd_buf)(slot.cmd_buf) != VK_SUCCESS {
                    bail!("vkEndCommandBuffer failed");
                }

                let _ = (fns.reset_fences)(self.engine.device, 1, &slot.fence);
                let submit = VkSubmitInfo {
                    s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    p_next: ptr::null(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: ptr::null(),
                    p_wait_dst_stage_mask: ptr::null(),
                    command_buffer_count: 1,
                    p_command_buffers: &slot.cmd_buf,
                    signal_semaphore_count: 0,
                    p_signal_semaphores: ptr::null(),
                };
                let sres = (fns.queue_submit)(self.engine.queue, 1, &submit, slot.fence);
                if sres != VK_SUCCESS {
                    bail!("vkQueueSubmit failed: {sres}");
                }
                let wres =
                    (fns.wait_fences)(self.engine.device, 1, &slot.fence, 1, 10_000_000_000);
                if wres != VK_SUCCESS {
                    bail!("vkWaitForFences timed out or failed: {wres}");
                }

                ptr::copy_nonoverlapping(
                    slot.out_buf.mapped_ptr,
                    out[tok_start * self.rows..].as_mut_ptr().cast::<u8>(),
                    cur_out_bytes,
                );
                let elapsed_us = t0.elapsed().as_micros() as u64;
                self.engine.dispatch_count.fetch_add(1, Ordering::Relaxed);
                self.engine
                    .total_gpu_compute_us
                    .fetch_add(elapsed_us, Ordering::Relaxed);
                tok_start += cur_toks;
            }
            Ok(out)
        }
    }
}

impl Drop for VulkanPinnedF16Matrix {
    fn drop(&mut self) {
        self.engine
            .pinned_weight_bytes
            .fetch_sub(self.w_buf.size_bytes as u64, Ordering::Relaxed);
        self.engine.free_mapped_buffer(&self.w_buf);
    }
}

/// Zero-copy UMA-pinned `[rows, cols]` Group-32 `packed_q2` (`Q2_G32`) matrix (`12` bytes / 32 weights)
/// executing directly on the Zero-Barrier SPIR-V 1.3 `SubgroupAdd` compute pipeline (`AMD Radeon 840M` RDNA 3.5).
pub struct VulkanPinnedQ2G32Matrix {
    engine: Arc<VulkanUmaEngine>,
    w_buf: MappedVkBuffer,
    rows: usize,
    cols: usize,
    num_groups: usize,
}

impl VulkanPinnedQ2G32Matrix {
    /// Pack `(packed_q2_bytes, scale_f16_bytes, zero_f16_bytes)` directly into mapped Zero-Copy UMA
    /// (`[w0_q2_lo, w1_q2_hi, w2_scale_zero_f16x2]` = `12` bytes per 32-weight group, `0` intermediate heap copy).
    pub fn from_q2_g32_slices(
        engine: Arc<VulkanUmaEngine>,
        rows: usize,
        cols: usize,
        packed_q2: &[u8],
        scale_f16: &[u8],
        zero_f16: &[u8],
    ) -> Result<Self> {
        use rayon::prelude::*;

        if !engine.has_q2_subgroup_pipeline() {
            bail!("Vulkan engine does not have an active SPIR-V 1.3 Q2_G32 subgroup pipeline");
        }
        if rows == 0 || cols == 0 || !cols.is_multiple_of(32) {
            bail!("VulkanPinnedQ2G32Matrix requires positive rows & cols % 32 == 0, got ({rows}, {cols})");
        }
        let num_groups = cols / 32;
        let total_groups = rows
            .checked_mul(num_groups)
            .ok_or_else(|| anyhow::anyhow!("Q2_G32 group count overflow"))?;
        if packed_q2.len() < total_groups * 8
            || scale_f16.len() < total_groups * 2
            || zero_f16.len() < total_groups * 2
        {
            bail!(
                "Q2_G32 buffer slice too short: packed={}, scale={}, zero={} for total_groups={total_groups}",
                packed_q2.len(),
                scale_f16.len(),
                zero_f16.len()
            );
        }
        let byte_len = total_groups
            .checked_mul(12)
            .ok_or_else(|| anyhow::anyhow!("Q2_G32 UMA byte size overflow"))?;
        if byte_len > 0xFFFF_FFF0usize {
            bail!("Q2_G32 matrix exceeds 4 GiB storage buffer ceiling");
        }

        let w_buf = engine.alloc_uma_weight_buffer(byte_len)?;
        // SAFETY: `w_buf.mapped_ptr` points to `byte_len` valid coherent mapped UMA bytes.
        let dst_slice = unsafe { std::slice::from_raw_parts_mut(w_buf.mapped_ptr, byte_len) };
        dst_slice
            .par_chunks_mut(12 * 1024)
            .enumerate()
            .for_each(|(blk_idx, dst_blk)| {
                let g_start = blk_idx * 1024;
                let g_cnt = dst_blk.len() / 12;
                for i in 0..g_cnt {
                    let g = g_start + i;
                    let p_off = g * 8;
                    let sz_off = g * 2;
                    let d_off = i * 12;
                    dst_blk[d_off..d_off + 8].copy_from_slice(&packed_q2[p_off..p_off + 8]);
                    dst_blk[d_off + 8..d_off + 10].copy_from_slice(&scale_f16[sz_off..sz_off + 2]);
                    dst_blk[d_off + 10..d_off + 12].copy_from_slice(&zero_f16[sz_off..sz_off + 2]);
                }
            });

        engine
            .pinned_weight_bytes
            .fetch_add(byte_len as u64, Ordering::Relaxed);
        Ok(Self {
            engine,
            w_buf,
            rows,
            cols,
            num_groups,
        })
    }

    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub fn cols(&self) -> usize {
        self.cols
    }

    #[must_use]
    pub fn engine(&self) -> &Arc<VulkanUmaEngine> {
        &self.engine
    }

    /// Baton-Pass dispatch gated by [`VulkanUmaEngine::should_dispatch_q2_gpu`] (`Hardware Latency Fuse`).
    /// Returns `Some(logits)` when GPU executes, or `None` if the Latency Fuse prefers CPU.
    #[must_use]
    pub fn matmul_baton_pass_or_none(&self, x_flat: &[f32], tokens: usize) -> Option<Vec<f32>> {
        if !self.engine.should_dispatch_q2_gpu(tokens) {
            return None;
        }
        let t0 = Instant::now();
        let out = self.matmul_f32(x_flat, tokens).ok()?;
        if tokens == 1 {
            self.engine
                .observe_single_tok_gpu_latency(t0.elapsed().as_micros() as u64);
        }
        Some(out)
    }

    /// Execute `Y = X * W_q2^T` (`[tokens, cols] @ [rows, cols]^T -> [tokens, rows]`) directly in `2-bit`
    /// on the Zero-Barrier SPIR-V 1.3 `SubgroupAdd` Vulkan compute pipeline.
    pub fn matmul_f32(&self, x_flat: &[f32], tokens: usize) -> Result<Vec<f32>> {
        self.matmul_f32_with_vnni_mode(x_flat, tokens, false)
    }

    /// Execute `Y = X * W_q2^T` with optional hardware VNNI (`INT8` `qx` + exact `FP32` `x_gsum`) alignment.
    pub fn matmul_f32_with_vnni_mode(
        &self,
        x_flat: &[f32],
        tokens: usize,
        vnni_align: bool,
    ) -> Result<Vec<f32>> {
        if x_flat.len() != tokens * self.cols {
            bail!(
                "VulkanPinnedQ2G32Matrix::matmul_f32 x_flat len {} != tokens({}) * cols({})",
                x_flat.len(),
                tokens,
                self.cols
            );
        }
        if tokens == 0 || self.rows == 0 {
            return Ok(Vec::new());
        }
        if !self.engine.has_q2_subgroup_pipeline() {
            bail!("Q2_G32 subgroup pipeline unavailable");
        }

        let mut slot = self
            .engine
            .exec
            .lock()
            .map_err(|_| anyhow::anyhow!("VulkanExecSlot mutex poisoned"))?;
        let max_tok_x = slot.x_buf.size_bytes / (self.cols * 4);
        let max_tok_out = slot.out_buf.size_bytes / (self.rows * 4);
        let chunk_tokens = max_tok_x.min(max_tok_out);
        if chunk_tokens == 0 {
            bail!(
                "Q2_G32 single-token dimensions (rows={}, cols={}) exceed 16 MiB I/O buffers",
                self.rows,
                self.cols
            );
        }

        let mut out = vec![0.0f32; tokens * self.rows];
        let grid_x = self.rows.min(32_768) as u32;
        let grid_z = self.rows.div_ceil(32_768) as u32;

        // SAFETY: Valid coherent mapped buffers, descriptor sets, command buffer, and fence.
        unsafe {
            if slot.bound_w_buffer != self.w_buf.buffer {
                let d_w = VkDescriptorBufferInfo {
                    buffer: self.w_buf.buffer,
                    offset: 0,
                    range: self.w_buf.size_bytes as u64,
                };
                let d_x = VkDescriptorBufferInfo {
                    buffer: slot.x_buf.buffer,
                    offset: 0,
                    range: slot.x_buf.size_bytes as u64,
                };
                let d_o = VkDescriptorBufferInfo {
                    buffer: slot.out_buf.buffer,
                    offset: 0,
                    range: slot.out_buf.size_bytes as u64,
                };
                let writes = [
                    VkWriteDescriptorSet {
                        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        p_next: ptr::null(),
                        dst_set: slot.desc_set,
                        dst_binding: 0,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        p_image_info: ptr::null(),
                        p_buffer_info: &d_w,
                        p_texel_buffer_view: ptr::null(),
                    },
                    VkWriteDescriptorSet {
                        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        p_next: ptr::null(),
                        dst_set: slot.desc_set,
                        dst_binding: 1,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        p_image_info: ptr::null(),
                        p_buffer_info: &d_x,
                        p_texel_buffer_view: ptr::null(),
                    },
                    VkWriteDescriptorSet {
                        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        p_next: ptr::null(),
                        dst_set: slot.desc_set,
                        dst_binding: 2,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        p_image_info: ptr::null(),
                        p_buffer_info: &d_o,
                        p_texel_buffer_view: ptr::null(),
                    },
                ];
                (self.engine.fns.update_desc_sets)(
                    self.engine.device,
                    3,
                    writes.as_ptr(),
                    0,
                    ptr::null(),
                );
                slot.bound_w_buffer = self.w_buf.buffer;
            }

            let fns = &self.engine.fns;
            let mut tok_start = 0usize;
            while tok_start < tokens {
                let cur_toks = (tokens - tok_start).min(chunk_tokens);
                let cur_x_bytes = cur_toks * self.cols * 4;
                let cur_out_elems = cur_toks * self.rows;
                let cur_out_bytes = cur_out_elems * 4;

                let t0 = Instant::now();
                ptr::copy_nonoverlapping(
                    x_flat[tok_start * self.cols..].as_ptr().cast::<u8>(),
                    slot.x_buf.mapped_ptr,
                    cur_x_bytes,
                );

                let _ = (fns.reset_cmd_buf)(slot.cmd_buf, 0);
                let begin_info = VkCommandBufferBeginInfo {
                    s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                    p_next: ptr::null(),
                    flags: VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
                    p_inheritance_info: ptr::null(),
                };
                if (fns.begin_cmd_buf)(slot.cmd_buf, &begin_info) != VK_SUCCESS {
                    bail!("vkBeginCommandBuffer (Q2_G32) failed");
                }

                (fns.cmd_bind_pipe)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.engine.q2_pipeline,
                );
                (fns.cmd_bind_desc)(
                    slot.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    self.engine.pipe_layout,
                    0,
                    1,
                    &slot.desc_set,
                    0,
                    ptr::null(),
                );
                let pc = GemmPushConstantsC {
                    rows: self.rows as u32,
                    half_pairs: self.num_groups as u32,
                    tokens: cur_toks as u32,
                    vnni_align: u32::from(vnni_align),
                };
                (fns.cmd_push_const)(
                    slot.cmd_buf,
                    self.engine.pipe_layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    std::mem::size_of::<GemmPushConstantsC>() as u32,
                    (&pc as *const GemmPushConstantsC).cast(),
                );
                (fns.cmd_dispatch)(slot.cmd_buf, grid_x, cur_toks as u32, grid_z);

                let mem_barrier = VkMemoryBarrier {
                    s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                    p_next: ptr::null(),
                    src_access_mask: VK_ACCESS_SHADER_WRITE_BIT,
                    dst_access_mask: VK_ACCESS_HOST_READ_BIT,
                };
                (fns.cmd_barrier)(
                    slot.cmd_buf,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT,
                    0,
                    1,
                    &mem_barrier,
                    0,
                    ptr::null(),
                    0,
                    ptr::null(),
                );

                if (fns.end_cmd_buf)(slot.cmd_buf) != VK_SUCCESS {
                    bail!("vkEndCommandBuffer (Q2_G32) failed");
                }

                let _ = (fns.reset_fences)(self.engine.device, 1, &slot.fence);
                let submit = VkSubmitInfo {
                    s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    p_next: ptr::null(),
                    wait_semaphore_count: 0,
                    p_wait_semaphores: ptr::null(),
                    p_wait_dst_stage_mask: ptr::null(),
                    command_buffer_count: 1,
                    p_command_buffers: &slot.cmd_buf,
                    signal_semaphore_count: 0,
                    p_signal_semaphores: ptr::null(),
                };
                let sres = (fns.queue_submit)(self.engine.queue, 1, &submit, slot.fence);
                if sres != VK_SUCCESS {
                    bail!("vkQueueSubmit (Q2_G32) failed: {sres}");
                }
                let wres =
                    (fns.wait_fences)(self.engine.device, 1, &slot.fence, 1, 10_000_000_000);
                if wres != VK_SUCCESS {
                    bail!("vkWaitForFences (Q2_G32) timed out or failed: {wres}");
                }

                ptr::copy_nonoverlapping(
                    slot.out_buf.mapped_ptr,
                    out[tok_start * self.rows..].as_mut_ptr().cast::<u8>(),
                    cur_out_bytes,
                );
                let elapsed_us = t0.elapsed().as_micros() as u64;
                self.engine.dispatch_count.fetch_add(1, Ordering::Relaxed);
                self.engine
                    .total_gpu_compute_us
                    .fetch_add(elapsed_us, Ordering::Relaxed);
                tok_start += cur_toks;
            }
            Ok(out)
        }
    }
}

impl Drop for VulkanPinnedQ2G32Matrix {
    fn drop(&mut self) {
        self.engine
            .pinned_weight_bytes
            .fetch_sub(self.w_buf.size_bytes as u64, Ordering::Relaxed);
        self.engine.free_mapped_buffer(&self.w_buf);
    }
}

/// Fused Zero-Copy UMA-pinned `Q2_G32` `Shared Expert` (`[2 * inter, hidden]` `gate+up` + `[hidden, inter]` `down`)
/// executing `SwiGLU` on the Vulkan GPU simultaneously (`rayon::join`) with `CPU AVX-512` `Routed Specialists`.
pub struct VulkanPinnedSharedExpertQ2 {
    gate_up: VulkanPinnedQ2G32Matrix,
    down: VulkanPinnedQ2G32Matrix,
    inter: usize,
    hidden: usize,
}

impl VulkanPinnedSharedExpertQ2 {
    #[allow(clippy::too_many_arguments)]
    pub fn from_gate_up_down_slices(
        engine: Arc<VulkanUmaEngine>,
        inter: usize,
        hidden: usize,
        gate_packed: &[u8],
        gate_scale_f16: &[u8],
        gate_zero_f16: &[u8],
        up_packed: &[u8],
        up_scale_f16: &[u8],
        up_zero_f16: &[u8],
        down_packed: &[u8],
        down_scale_f16: &[u8],
        down_zero_f16: &[u8],
    ) -> Result<Self> {
        if inter == 0 || hidden == 0 || !inter.is_multiple_of(32) || !hidden.is_multiple_of(32) {
            bail!(
                "VulkanPinnedSharedExpertQ2 requires non-zero 32-aligned (inter={inter}, hidden={hidden})"
            );
        }
        let gu_groups_single = inter * (hidden / 32);
        if gate_packed.len() < gu_groups_single * 8
            || up_packed.len() < gu_groups_single * 8
            || gate_scale_f16.len() < gu_groups_single * 2
            || up_scale_f16.len() < gu_groups_single * 2
            || gate_zero_f16.len() < gu_groups_single * 2
            || up_zero_f16.len() < gu_groups_single * 2
        {
            bail!("SharedExpert gate/up Q2_G32 slice length mismatch");
        }

        let mut gu_packed = Vec::with_capacity(gu_groups_single * 16);
        gu_packed.extend_from_slice(&gate_packed[..gu_groups_single * 8]);
        gu_packed.extend_from_slice(&up_packed[..gu_groups_single * 8]);

        let mut gu_scale = Vec::with_capacity(gu_groups_single * 4);
        gu_scale.extend_from_slice(&gate_scale_f16[..gu_groups_single * 2]);
        gu_scale.extend_from_slice(&up_scale_f16[..gu_groups_single * 2]);

        let mut gu_zero = Vec::with_capacity(gu_groups_single * 4);
        gu_zero.extend_from_slice(&gate_zero_f16[..gu_groups_single * 2]);
        gu_zero.extend_from_slice(&up_zero_f16[..gu_groups_single * 2]);

        let gate_up = VulkanPinnedQ2G32Matrix::from_q2_g32_slices(
            Arc::clone(&engine),
            inter * 2,
            hidden,
            &gu_packed,
            &gu_scale,
            &gu_zero,
        )?;
        let down = VulkanPinnedQ2G32Matrix::from_q2_g32_slices(
            Arc::clone(&engine),
            hidden,
            inter,
            down_packed,
            down_scale_f16,
            down_zero_f16,
        )?;
        engine
            .pinned_shared_expert_layers
            .fetch_add(1, Ordering::Relaxed);
        Ok(Self {
            gate_up,
            down,
            inter,
            hidden,
        })
    }

    #[must_use]
    pub fn inter(&self) -> usize {
        self.inter
    }

    #[must_use]
    pub fn hidden(&self) -> usize {
        self.hidden
    }

    #[inline]
    fn host_uses_vnni_for_cols(cols: usize) -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            cols.is_multiple_of(64)
                && std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx512vnni")
                && std::arch::is_x86_feature_detected!("f16c")
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = cols;
            false
        }
    }

    /// Execute fused `SwiGLU` `down(silu(gate(X)) * up(X))` (`[tokens, hidden] -> [tokens, hidden]`)
    /// on the Zero-Barrier SPIR-V 1.3 `Q2_G32` Vulkan compute queue (`2` GPU dispatches vs `3`),
    /// matching host `AVX-512 VNNI` (`s*x_sc*sum(q*qi) + z*x_gsum`) directly inside GPU registers (`0` CPU copies!).
    pub fn forward_swiglu_f32(&self, x_flat: &[f32], tokens: usize) -> Result<Vec<f32>> {
        if tokens == 0 {
            return Ok(Vec::new());
        }
        let gu_vnni = Self::host_uses_vnni_for_cols(self.hidden);
        let gu = self
            .gate_up
            .matmul_f32_with_vnni_mode(x_flat, tokens, gu_vnni)?;
        let stride = self.inter * 2;
        let mut act = vec![0.0_f32; tokens * self.inter];
        for t in 0..tokens {
            let row = &gu[t * stride..(t + 1) * stride];
            let dst = &mut act[t * self.inter..(t + 1) * self.inter];
            dst.copy_from_slice(&row[..self.inter]);
            crate::pure_q2_engine::fast_silu_mul_in_place(dst, &row[self.inter..]);
        }
        let down_vnni = Self::host_uses_vnni_for_cols(self.inter);
        let out = self
            .down
            .matmul_f32_with_vnni_mode(&act, tokens, down_vnni)?;
        self.gate_up
            .engine()
            .shared_expert_gpu_dispatches
            .fetch_add(1, Ordering::Relaxed);
        Ok(out)
    }
}

impl Drop for VulkanPinnedSharedExpertQ2 {
    fn drop(&mut self) {
        self.gate_up
            .engine()
            .pinned_shared_expert_layers
            .fetch_sub(1, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32_to_f16_rne(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = bits & 0x007F_FFFF;
        if exp <= 0 {
            return sign;
        }
        if exp >= 31 {
            return sign | 0x7C00;
        }
        let round = (mant >> 13) + u32::from((mant & 0x1FFF) > 0x1000);
        sign | ((exp as u16) << 10) | (round as u16)
    }

    fn f16_to_f32_exact(h: u16) -> f32 {
        let sign = u32::from(h & 0x8000) << 16;
        let exp = u32::from((h >> 10) & 0x1F);
        let mant = u32::from(h & 0x03FF);
        if exp == 0 {
            if mant == 0 {
                return f32::from_bits(sign);
            }
            return (if sign != 0 { -1.0 } else { 1.0 }) * (mant as f32) * 2.0f32.powi(-24);
        }
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }

    #[test]
    fn test_vulkan_uma_f16_gemm_real_gpu_parity() {
        let Ok(vk) = VulkanUmaEngine::try_init() else {
            return;
        };
        let rows = 512usize;
        let cols = 256usize;
        let tokens = 3usize;

        let mut raw_w_bytes = Vec::with_capacity(rows * cols * 2);
        let mut w_f32_quant = Vec::with_capacity(rows * cols);
        for i in 0..(rows * cols) {
            let v = ((i as f32 * 0.017).sin()) * 0.25;
            let h = f32_to_f16_rne(v);
            raw_w_bytes.extend_from_slice(&h.to_le_bytes());
            w_f32_quant.push(f16_to_f32_exact(h));
        }

        let mat = VulkanPinnedF16Matrix::new_with_loader(Arc::clone(&vk), rows, cols, |dst| {
            dst.copy_from_slice(&raw_w_bytes);
            Ok(())
        })
        .expect("pin matrix");

        let x_flat: Vec<f32> = (0..(tokens * cols))
            .map(|i| ((i as f32 * 0.031).cos()) * 0.4)
            .collect();

        let gpu_out = mat.matmul_f32(&x_flat, tokens).expect("gpu matmul");
        assert_eq!(gpu_out.len(), tokens * rows);
        assert!(vk.telemetry().dispatch_count >= 1);

        let mut max_diff = 0.0f32;
        for t in 0..tokens {
            for r in 0..rows {
                let mut ref_sum = 0.0f32;
                for c in 0..cols {
                    ref_sum += x_flat[t * cols + c] * w_f32_quant[r * cols + c];
                }
                let diff = (gpu_out[t * rows + r] - ref_sum).abs();
                if diff > max_diff {
                    max_diff = diff;
                }
            }
        }
        assert!(
            max_diff < 1e-3,
            "Vulkan GPU vs CPU reference max_diff={max_diff} >= 1e-3"
        );
    }

    #[test]
    fn test_vulkan_uma_large_row_tiling_over_65k() {
        let Ok(vk) = VulkanUmaEngine::try_init() else {
            return;
        };
        let rows = 70_000usize; // Exceeds 65,535 X-workgroup limit -> verifies 2D (grid_x=32768, grid_z=3) tiling + tail guard
        let cols = 64usize;
        let tokens = 2usize;

        let mat = VulkanPinnedF16Matrix::new_with_loader(Arc::clone(&vk), rows, cols, |dst| {
            for r in 0..rows {
                let h_bits: u16 = if r == 0 || r + 1 == rows { 0x3C00 } else { 0x3800 };
                let b = h_bits.to_le_bytes();
                let row_slice = &mut dst[r * cols * 2..(r + 1) * cols * 2];
                for pair in row_slice.as_chunks_mut::<2>().0 {
                    pair[0] = b[0];
                    pair[1] = b[1];
                }
            }
            Ok(())
        })
        .expect("pin 70k matrix");

        let mut x_flat = vec![1.0f32; cols];
        x_flat.extend(std::iter::repeat_n(2.0f32, cols));

        let out = mat.matmul_f32(&x_flat, tokens).expect("70k matmul");
        assert_eq!(out.len(), tokens * rows);
        assert!((out[0] - 64.0).abs() < 1e-3, "row 0 tok 0 = {}", out[0]);
        assert!((out[35_000] - 32.0).abs() < 1e-3, "row 35000 tok 0 = {}", out[35_000]);
        assert!((out[69_999] - 64.0).abs() < 1e-3, "row 69999 tok 0 = {}", out[69_999]);
        assert!((out[rows] - 128.0).abs() < 1e-3, "row 0 tok 1 = {}", out[rows]);
        assert!((out[rows + 69_999] - 128.0).abs() < 1e-3, "row 69999 tok 1 = {}", out[rows + 69_999]);
    }

    #[test]
    fn test_step2b_vulkan_q2_g32_subgroup_248k_lm_head_parity_and_latency_fuse() {
        let Ok(vk) = VulkanUmaEngine::try_init() else {
            return;
        };
        assert!(
            vk.has_q2_subgroup_pipeline(),
            "SPIR-V 1.3 Q2_G32 SubgroupAdd pipeline must compile cleanly on host Vulkan GPU"
        );

        // 1. Full `Vivy-1-180B` `lm_head` dimension (`248,320 × 2,560`, `227.34 MiB` Q2_G32) parity & speed!
        let rows = 248_320usize;
        let cols = 2_560usize;
        let num_groups = cols / 32;
        let total_groups = rows * num_groups;

        let packed_q2: Vec<u8> = (0..(total_groups * 8))
            .map(|i| ((i.wrapping_mul(131).wrapping_add(17)) & 0xFF) as u8)
            .collect();
        let sc_bits = crate::pure_q2_engine::f32_to_f16_bits_rne(0.0125f32).to_le_bytes();
        let zr_bits = crate::pure_q2_engine::f32_to_f16_bits_rne(-0.0180f32).to_le_bytes();
        let mut scale_f16 = vec![0u8; total_groups * 2];
        let mut zero_f16 = vec![0u8; total_groups * 2];
        for g in 0..total_groups {
            scale_f16[g * 2] = sc_bits[0];
            scale_f16[g * 2 + 1] = sc_bits[1];
            zero_f16[g * 2] = zr_bits[0];
            zero_f16[g * 2 + 1] = zr_bits[1];
        }

        let q2_mat = VulkanPinnedQ2G32Matrix::from_q2_g32_slices(
            Arc::clone(&vk),
            rows,
            cols,
            &packed_q2,
            &scale_f16,
            &zero_f16,
        )
        .expect("pin 248,320 x 2,560 Q2_G32 matrix in Zero-Copy UMA");

        let x_vec: Vec<f32> = (0..cols)
            .map(|i| ((i as f32 * 0.023).sin()) * 0.35)
            .collect();

        // Warmup 1 pass
        let _ = q2_mat.matmul_f32(&x_vec, 1).expect("warmup gpu q2");

        // Measure 3-pass GPU `Radeon 840M` vs 3-pass CPU `AVX-512 VNNI`
        let mut best_gpu_us = u64::MAX;
        let mut gpu_logits = Vec::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            gpu_logits = q2_mat.matmul_f32(&x_vec, 1).expect("gpu q2 248k");
            best_gpu_us = best_gpu_us.min(t0.elapsed().as_micros() as u64);
        }

        let mut best_cpu_us = u64::MAX;
        let mut cpu_logits = Vec::new();
        for _ in 0..3 {
            let t0 = Instant::now();
            cpu_logits = crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                &x_vec,
                1,
                rows,
                cols,
                &packed_q2,
                &scale_f16,
                &zero_f16,
                true,
            )
            .expect("cpu q2 248k");
            best_cpu_us = best_cpu_us.min(t0.elapsed().as_micros() as u64);
        }

        assert_eq!(gpu_logits.len(), rows);
        let max_diff = gpu_logits
            .iter()
            .zip(cpu_logits.iter())
            .map(|(g, c)| (g - c).abs())
            .fold(0.0f32, f32::max);
        println!(
            "[Step 2B Vulkan Q2_G32 248k Audit] adapter='{}' subgroup_size={} | T_gpu={} us ({:.2} ms) vs T_cpu={} us ({:.2} ms) | max_diff={:.6}",
            vk.telemetry().adapter_name,
            vk.telemetry().subgroup_size,
            best_gpu_us,
            best_gpu_us as f64 / 1000.0,
            best_cpu_us,
            best_cpu_us as f64 / 1000.0,
            max_diff
        );
        assert!(
            max_diff < 1e-3,
            "Vulkan Q2_G32 Subgroup vs CPU AVX-512 max_diff={max_diff} >= 1e-3 across 248,320 logits"
        );

        // Verify Hardware Latency Fuse behavior (trips cleanly if simulated 3 slow dispatches occur)
        vk.record_latency_calibration(1_000, 5_000);
        assert!(vk.should_dispatch_q2_gpu(1));
        vk.observe_single_tok_gpu_latency(9_000);
        vk.observe_single_tok_gpu_latency(9_000);
        assert!(vk.should_dispatch_q2_gpu(1));
        vk.observe_single_tok_gpu_latency(9_000);
        assert!(
            !vk.should_dispatch_q2_gpu(1),
            "Latency fuse must auto-trip to CPU after 3 consecutive overloaded dispatches"
        );
        assert!(
            vk.should_dispatch_q2_gpu(8),
            "Batched prefill (>=4 tokens) remains eligible on GPU"
        );
    }

    #[test]
    fn test_step_c_vulkan_pinned_shared_expert_q2_parity_and_parallel_overlap() {
        let Ok(vk) = VulkanUmaEngine::try_init() else {
            return;
        };
        assert!(vk.has_q2_subgroup_pipeline());

        let hidden = 2_560usize;
        let inter = 640usize;
        let gu_groups = inter * (hidden / 32);
        let d_groups = hidden * (inter / 32);

        let mk_q2 = |groups: usize, seed: usize, sc_f: f32, zr_f: f32| {
            let p: Vec<u8> = (0..(groups * 8))
                .map(|i| (((i.wrapping_mul(73)).wrapping_add(seed)) & 0xFF) as u8)
                .collect();
            let sb = crate::pure_q2_engine::f32_to_f16_bits_rne(sc_f).to_le_bytes();
            let zb = crate::pure_q2_engine::f32_to_f16_bits_rne(zr_f).to_le_bytes();
            let mut s = vec![0u8; groups * 2];
            let mut z = vec![0u8; groups * 2];
            for g in 0..groups {
                s[g * 2] = sb[0];
                s[g * 2 + 1] = sb[1];
                z[g * 2] = zb[0];
                z[g * 2 + 1] = zb[1];
            }
            (p, s, z)
        };

        let (gp, gs, gz) = mk_q2(gu_groups, 11, 0.011, -0.016);
        let (up, us, uz) = mk_q2(gu_groups, 29, 0.009, -0.013);
        let (dp, ds, dz) = mk_q2(d_groups, 47, 0.012, -0.018);

        let sh_vk = VulkanPinnedSharedExpertQ2::from_gate_up_down_slices(
            Arc::clone(&vk),
            inter,
            hidden,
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
        .expect("pin shared expert Q2_G32");
        assert_eq!(vk.telemetry().pinned_shared_expert_layers, 1);

        for tokens in [1usize, 16usize] {
            let x_flat: Vec<f32> = (0..(tokens * hidden))
                .map(|i| ((i as f32 * 0.019).sin()) * 0.30)
                .collect();

            let run_8_cpu_specialists = || {
                use rayon::prelude::*;
                (0..8usize)
                    .into_par_iter()
                    .map(|_| {
                        let mut g = crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                            &x_flat, tokens, inter, hidden, &gp, &gs, &gz, false,
                        )
                        .expect("cpu spec gate");
                        let u = crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                            &x_flat, tokens, inter, hidden, &up, &us, &uz, false,
                        )
                        .expect("cpu spec up");
                        crate::pure_q2_engine::fast_silu_mul_in_place(&mut g, &u);
                        crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                            &g, tokens, hidden, inter, &dp, &ds, &dz, false,
                        )
                        .expect("cpu spec down")
                    })
                    .collect::<Vec<Vec<f32>>>()
            };

            let run_cpu_shared = || {
                let mut g = crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                    &x_flat, tokens, inter, hidden, &gp, &gs, &gz, true,
                )
                .expect("cpu gate");
                let u = crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                    &x_flat, tokens, inter, hidden, &up, &us, &uz, true,
                )
                .expect("cpu up");
                crate::pure_q2_engine::fast_silu_mul_in_place(&mut g, &u);
                crate::pure_q2_engine::eval_q2_g32_f16_zero_decompress(
                    &g, tokens, hidden, inter, &dp, &ds, &dz, true,
                )
                .expect("cpu down")
            };

            // Warmup once
            let _ = sh_vk.forward_swiglu_f32(&x_flat, tokens).expect("warmup gpu");

            let mut best_serial_cpu_us = u64::MAX;
            let mut cpu_out = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                cpu_out = run_cpu_shared();
                let sp = run_8_cpu_specialists();
                std::hint::black_box(sp);
                best_serial_cpu_us = best_serial_cpu_us.min(t0.elapsed().as_micros() as u64);
            }

            let mut best_parallel_gpu_cpu_us = u64::MAX;
            let mut gpu_out = Vec::new();
            for _ in 0..5 {
                let t0 = Instant::now();
                let (gpu_res, cpu_routed) =
                    rayon::join(|| sh_vk.forward_swiglu_f32(&x_flat, tokens), run_8_cpu_specialists);
                gpu_out = gpu_res.expect("gpu shared expert");
                assert_eq!(cpu_routed.len(), 8);
                best_parallel_gpu_cpu_us =
                    best_parallel_gpu_cpu_us.min(t0.elapsed().as_micros() as u64);
            }

            assert_eq!(gpu_out.len(), tokens * hidden);
            let max_diff = gpu_out
                .iter()
                .zip(cpu_out.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            println!(
                "[Step C Microbench tokens={tokens}] serial_cpu_us={best_serial_cpu_us} us vs parallel_gpu_shared_cpu_spec_us={best_parallel_gpu_cpu_us} us | max_diff={max_diff:.6} | gpu_dispatches={}",
                vk.telemetry().shared_expert_gpu_dispatches
            );
            assert!(
                max_diff < 1e-3,
                "Vulkan SharedExpert SwiGLU vs CPU max_diff={max_diff} >= 1e-3 at tokens={tokens}"
            );
        }
        assert!(vk.telemetry().shared_expert_gpu_dispatches >= 2);
        assert!(vk.should_dispatch_shared_expert_gpu(1, true, false));
        assert!(vk.should_dispatch_shared_expert_gpu(4, false, false));
    }
}
