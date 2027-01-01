package BF_GPU

import vma "../../dependencies/odin-vma"
import "core:fmt"
import "core:log"
import "core:mem"
import "core:os"
import "core:strconv"
import "core:strings"
import sdl "vendor:sdl3"
import vk "vendor:vulkan"

BF_GPU_VULKAN_API_VERSION :: vk.API_VERSION_1_3

// KHR_swapchain is fatal; surface extensions are instance-level from window_vulkan_instance_extensions().
BF_GPU_REQUIRED_DEVICE_EXTENSIONS := []cstring {
	"VK_KHR_swapchain",
}

// Requested when available; missing entries only warn. VK_EXT_mesh_shader drives
// the optional meshlet pipeline (BF_GPU_Mesh no-ops without it).
@(private)
BF_GPU_OPTIONAL_DEVICE_EXTENSIONS := []cstring {
	"VK_EXT_memory_budget",
	"VK_EXT_memory_priority",
	"VK_EXT_pageable_device_local_memory",
	"VK_KHR_fragment_shading_rate",
	"VK_EXT_descriptor_buffer",
	"VK_EXT_graphics_pipeline_library",
	"VK_EXT_mesh_shader",
}

Vulkan_Queue_Family :: struct {
	graphics:     u32,
	compute:      u32,
	transfer:     u32,
	present:     u32,
	has_graphics: bool,
	has_compute:  bool,
	has_transfer: bool,
	has_present:  bool,
	// Graphics family supports sparse binding for VT tile pool.
	has_sparse_binding: bool,
}

Vulkan_Swapchain :: struct {
	handle:        vk.SwapchainKHR,
	format:        vk.Format,
	extent:        vk.Extent2D,
	images:        []vk.Image,
	image_views:   []vk.ImageView,
	image_layouts: []vk.ImageLayout,
	// One render-finished semaphore per image: a shared per-frame one may still
	// be consumed by presentation for an older image (VUID-vkQueueSubmit-pSignalSemaphores-00067).
	render_finished: []vk.Semaphore,
	image_count:   u32,
}

Vulkan_Context :: struct {
	instance:                vk.Instance,
	physical_device:         vk.PhysicalDevice,
	device:                  vk.Device,
	integrated_gpu:          bool,
	// VK_EXT_memory_budget present; allocator uses it for budget-aware placement.
	memory_budget_available: bool,
	// VK_EXT_memory_priority present with feature; VMA sets VkMemoryPriorityAllocateInfoEXT.
	memory_priority_available: bool,
	// VK_EXT_pageable_device_local_memory present (depends on memory priority).
	pageable_device_local_memory_available: bool,
	// Resolved once at device creation; zero means not resolved (baseline).
	profile:                 Gpu_Profile,
	queues:                  Vulkan_Queue_Family,
	graphics_queue:          vk.Queue,
	compute_queue:           vk.Queue,
	transfer_queue:          vk.Queue,
	present_queue:           vk.Queue,
	surface:                 vk.SurfaceKHR,
	// VK_KHR_get_surface_capabilities2 instance extension enabled.
	surface_capabilities2_available: bool,
	swapchain:               Vulkan_Swapchain,
	allocator:               vma.Allocator,
	graphics_timeline:       vk.Semaphore,
	compute_timeline:        vk.Semaphore,
	transfer_timeline:       vk.Semaphore,
	graphics_timeline_value: u64,
	compute_timeline_value:  u64,
	transfer_timeline_value: u64,
	frames:                  [MAX_FRAMES_IN_FLIGHT]Vulkan_Frame,
	frame_index:             u32,
	// True when device exposes VK_EXT_mesh_shader task + mesh features.
	mesh_shader_supported:   bool,
	// Mirrors reported timelineSemaphore; only requested when true because an
	// unsupported feature request is a hard vkCreateDevice error.
	timeline_semaphore_available: bool,
	// Sparse residency features; VT falls back to software if absent.
	sparse_binding_available:            bool,
	sparse_residency_image_2d_available: bool,
	sparse_residency_aliased_available:  bool,
	sparse_residency_available:          bool,
	// Without sparse binding on the graphics family, vkQueueBindSparse is invalid.
	sparse_binding_queue_available:      bool,
	// Mirrors hostQueryReset; false uses vkCmdResetQueryPool fallback.
	host_query_reset_available:   bool,
	// Required by bindless sampler UPDATE_AFTER_BIND; otherwise PARTIALLY_BOUND only.
	descriptor_binding_sampled_image_update_after_bind_available: bool,
	// Optional features detected in vulkan_check_required_features; device creation
	// requests only what the physical device reports.
	descriptor_buffer_available:                bool, // VK_EXT_descriptor_buffer
	mesh_shader_extension_available:            bool, // VK_EXT_mesh_shader extension presence
	// VK_KHR_acceleration_structure + VK_KHR_ray_query features enabled; drives RTAO.
	ray_tracing_available:                      bool,
	// VK_EXT/KHR_opacity_micromap feature reported (checked only; no consumer yet).
	opacity_micromap_available:                 bool,
	scalar_block_layout_available:              bool,
	storage_buffer_8bit_access_available:       bool,
	uniform_and_storage_buffer_8bit_access_available: bool,
	vulkan_memory_model_available:              bool,
	vulkan_memory_model_device_scope_available: bool,
	separate_depth_stencil_layouts_available:   bool,
	subgroup_size_control_available:            bool,
	compute_full_subgroups_available:           bool,
	// Morton warp sort needs SHUFFLE support.
	subgroup_supported_operations:              vk.SubgroupFeatureFlags,
	shader_float16_available:                   bool,
	shader_int8_available:                      bool,
	descriptor_binding_uniform_buffer_update_after_bind_available: bool,
	descriptor_binding_storage_buffer_update_after_bind_available: bool,
	descriptor_binding_storage_image_update_after_bind_available: bool,
	descriptor_binding_update_unused_while_pending_available: bool,
	shader_storage_buffer_array_non_uniform_indexing_available: bool,
	shader_sampled_image_array_non_uniform_indexing_available: bool,
	shader_uniform_buffer_array_non_uniform_indexing_available: bool,
	storage_push_constant_8_available:          bool,
	inline_uniform_block_available:             bool,
	private_data_available:                     bool,
	pipeline_creation_cache_control_available: bool,
	shader_demote_to_helper_invocation_available: bool,
	shader_terminate_invocation_available:      bool,
	maintenance_4_available:                    bool,
	multi_draw_indirect_available:              bool,
	draw_indirect_first_instance_available:     bool,
	depth_clamp_available:                      bool,
	depth_bias_clamp_available:                 bool,
	sampler_anisotropy_available:               bool,
	fragment_stores_and_atomics_available:      bool,
	vertex_pipeline_stores_and_atomics_available: bool,
	shader_int16_available:                     bool,
	shader_int64_available:                     bool,
	shader_draw_parameters_available:           bool,
	storage_buffer_16bit_access_available:      bool,
	shader_storage_image_read_without_format_available: bool,
	fill_mode_non_solid_available:              bool, // wireframe debug
	wide_lines_available:                       bool,
	large_points_available:                     bool,
	image_cube_array_available:                 bool,
	independent_blend_available:                bool,
	logic_op_available:                         bool,
	dual_src_blend_available:                   bool,
	multi_viewport_available:                   bool,
	alpha_to_one_available:                     bool,
	sample_rate_shading_available:              bool,
	occlusion_query_precise_available:          bool,
	pipeline_statistics_query_available:        bool,
	texture_compression_bc_available:           bool,
	texture_compression_etc2_available:         bool,
	texture_compression_astc_ldr_available:     bool,
	variable_multisample_rate_available:        bool,
	inherited_queries_available:                bool,
	shader_image_gather_extended_available:     bool,
	shader_storage_image_extended_formats_available: bool,
	shader_storage_image_multisample_available: bool,
	robust_buffer_access_available:             bool,
	// A shared graphics family sets the matching has_* flag on the graphics family.
	dedicated_transfer_queue_available:         bool,
	dedicated_compute_queue_available:          bool,
	// Startup-only (set before vulkan_init): decides per-slot compute pools and
	// buffer sharing families, so it cannot change after resources exist.
	async_compute_requested:                    bool,
	// Profile may auto-enable async compute on a suitable discrete device.
	async_compute_auto_enable:                  bool,
	// Set by vulkan_frame when record_frame aborts off-thread without a logger.
	last_record_fail:                           cstring,
	last_record_fail_code:                      i32,
	// Sticky after VK_ERROR_DEVICE_LOST: the device cannot make progress, so
	// later frames short-circuit instead of waiting on a dead timeline forever.
	device_lost:                                bool,
	// Skipped acquires and swapchain recreations.
	acquire_skip_count:                         u64,
	swapchain_recreate_count:                   u64,
	post_chain:                                  Post_Chain_State,
	upload_cursors:                              [Gpu_Buffer_Kind.COUNT]Vulkan_Upload_Cursor,
	upload_cursors_other:                        [Gpu_Buffer_Kind.COUNT]Vulkan_Upload_Cursor,
	diagnostics_gpu:                             Vulkan_Diagnostics_State,
	initialized:             bool,
}

// Must be called before vulkan_init: flag decides buffer sharing families and
// compute pools. Effective gate is vulkan_async_compute_active().
vulkan_configure_async_compute :: proc(enabled: bool, auto_enable: bool = false) {
	BF_GPU_STATE.vulkan.async_compute_requested = enabled
	BF_GPU_STATE.vulkan.async_compute_auto_enable = auto_enable
}

// Hardware side of the gate: a compute family distinct from graphics.
vulkan_async_compute_supported :: proc() -> bool {
	if BF_GPU_STATE.vulkan.device == nil do return false
	if !BF_GPU_STATE.vulkan.dedicated_compute_queue_available do return false
	return BF_GPU_STATE.vulkan.queues.compute != BF_GPU_STATE.vulkan.queues.graphics
}

MAX_FRAMES_IN_FLIGHT :: 2

vulkan_init :: proc(frame: ^Frame_Context_State) -> bool {
	if BF_GPU_STATE.vulkan.initialized {
		log.warn("[BF_GPU/Vulkan] vulkan_init called twice; ignoring")
		return true
	}
	if frame == nil {
		log.error("[BF_GPU/Vulkan] vulkan_init requires Frame_Context_State")
		return false
	}

	// Lay out buffer descriptions early so gpu_buffer_descriptions works anywhere.
	vulkan_buffer_layout_init()
	// Aftermath crash-dump callbacks must be registered before device creation.
	vulkan_aftermath_init()

	if !vulkan_create_instance() {
		log.error("[BF_GPU/Vulkan] instance creation failed")
		vulkan_shutdown(frame)
		return false
	}
	if !vulkan_create_surface() {
		log.error("[BF_GPU/Vulkan] surface creation failed")
		vulkan_shutdown(frame)
		return false
	}
	if !vulkan_pick_physical_device() {
		log.error("[BF_GPU/Vulkan] physical device selection failed")
		vulkan_shutdown(frame)
		return false
	}
	// Resolve the automatic integrated/low-tier preset before device-owned
	// pipelines, post targets and environment cubes are created.
	apply_auto_quality_preset()
	if !vulkan_create_device() {
		log.error("[BF_GPU/Vulkan] logical device creation failed")
		vulkan_shutdown(frame)
		return false
	}
	// Debug-only probe for the virtual-texture sparse path; inert unless the
	// environment names a cooked .btex.
	if probe_path := os.get_env_alloc("BF_GPU_VT_PROBE", context.temp_allocator); len(probe_path) > 0 {
		_ = vulkan_sparse_probe(probe_path)
	}
	if !vulkan_create_allocator() {
		log.error("[BF_GPU/Vulkan] VMA allocator creation failed")
		vulkan_shutdown(frame)
		return false
	}
	if !vulkan_create_command_resources() {
		log.error("[BF_GPU/Vulkan] command pool/buffer creation failed")
		vulkan_shutdown(frame)
		return false
	}
	if !vulkan_create_sync_objects() {
		log.error("[BF_GPU/Vulkan] sync object creation failed")
		vulkan_shutdown(frame)
		return false
	}
	if !vulkan_fill_init() {
		log.error("[BF_GPU/Vulkan] fill source buffer creation failed")
		vulkan_shutdown(frame)
		return false
	}
	if !vulkan_create_swapchain() {
		log.error("[BF_GPU/Vulkan] swapchain creation failed")
		vulkan_shutdown(frame)
		return false
	}
	if !vulkan_create_swapchain_image_views() {
		log.error("[BF_GPU/Vulkan] swapchain image view creation failed")
		vulkan_shutdown(frame)
		return false
	}

	// GPU timestamp query pool + debug-utils probe.
	vulkan_diag_init_logger()
	vulkan_diag_probe_debug_utils()
	vulkan_diag_init()

	// Per-slot persistent buffers are single-buffered: the double-buffered swap
	// path corrupts streamed per-slot data and device-loses async compute.
	// Async compute serialises behind the previous graphics submission instead;
	// re-enable the swap only after root-causing that bug.
	PERSISTENT_BUFFERS_DOUBLE_BUFFERED = false

	// Created before bindless descriptor init so the pool can be sized against
	// the real buffer count.
	if !vulkan_init_renderer_buffers(frame) {
		log.error("[BF_GPU/Vulkan] persistent renderer buffer creation failed")
		vulkan_shutdown(frame)
		return false
	}

	// Persistent GPU arenas. Non-fatal: asset uploads fall back to per-asset VMA.
	if !gpu_arena_init_all() {
		log.warn("[BF_GPU/Vulkan] arena registry init failed; asset uploads will use per-allocation VMA buffers")
	}

	if !vulkan_descriptor_init() {
		log.error("[BF_GPU/Vulkan] bindless descriptor model init failed")
		vulkan_shutdown(frame)
		return false
	}

	if !vulkan_shader_cache_init() {
		log.error("[BF_GPU/Vulkan] shader cache init failed")
		vulkan_shutdown(frame)
		return false
	}

	if !vulkan_pipeline_cache_init() {
		log.warn("[BF_GPU/Vulkan] pipeline cache init failed; pipelines will recompile every session")
	}

	if !vulkan_culling_init() {
		log.error("[BF_GPU/Vulkan] culling pipeline init failed")
		vulkan_shutdown(frame)
		return false
	}

	// Optional from here on: each failure degrades one feature and keeps 3D path.
	if !vulkan_light_culling_init() {
		log.warn("[BF_GPU/Vulkan] Forward+ light culling unavailable; point/spot lights disabled")
	}

	if !vulkan_compaction_init() {
		log.warn("[BF_GPU/Vulkan] draw compaction unavailable; sparse indirect draws remain")
	}

	// Without it skinned models keep rest/undeformed vertices.
	if !vulkan_skin_init() {
		log.warn("[BF_GPU/Vulkan] skin palette pass unavailable; skinned meshes will not deform")
	}
	// Without it, blend nodes resolve on the host.
	if !vulkan_anim_init() {
		log.warn("[BF_GPU/Vulkan] animation blend pass unavailable; blend nodes resolve on the host")
	}
	// Without it, foliage wind evaluates inline per vertex.
	if !vulkan_foliage_wind_init() {
		log.warn("[BF_GPU/Vulkan] foliage wind precompute pass unavailable; using inline per-vertex wind")
	}
	// Without it, state machines keep the direct fallback.
	if !vulkan_anim_sm_init() {
		log.warn("[BF_GPU/Vulkan] animation state pass unavailable; state machines keep the direct fallback")
	}
	// Without it, rig graphs fall back to the animated clip pose.
	if !vulkan_rig_init() {
		log.warn("[BF_GPU/Vulkan] rig pose pass unavailable; rig graphs keep the animated pose")
	}

	if !vulkan_traditional_init() {
		log.error("[BF_GPU/Vulkan] traditional indirect renderer init failed")
		vulkan_shutdown(frame)
		return false
	}

	// Particle pipelines depend on post HDR + depth but are built lazily after
	// the first presented frame; scenes without emitters do not pay at startup.

	// Retained UI overlay (CalcUI draw lists via BF_GPU.UI).
	if !vulkan_ui_init() {
		log.warn("[BF_GPU/Vulkan] UI overlay unavailable; BF_UI frames will not be drawn")
	}

	// Built in release too: extensions publish previews outside debug builds.
	if !vulkan_debug_init() {
		log.warn("[BF_GPU/Vulkan] overlay visualization partially unavailable")
	}


	if !vulkan_hiz_init() {
		log.warn("[BF_GPU/Vulkan] Hi-Z pyramid init failed; GPU occlusion culling disabled")
	}


	if !vulkan_culling_stats_init() {
		log.warn("[BF_GPU/Vulkan] GPU culling counters unavailable; diagnostics keep the CPU mirror")
	}


	if !vulkan_vt_feedback_init() {
		log.warn("[BF_GPU/Vulkan] VT feedback buffers unavailable; streaming feedback disabled")
	}

	// On by default; BF_GPU_VT_STREAM=0 keeps loader bind-all.
	if vulkan_vt_stream_enabled() && !vulkan_vt_stream_init() {
		log.warn("[BF_GPU/Vulkan] VT streamer unavailable; streaming disabled")
	}

	// Morton pipelines are expensive and only useful once the clustered set is
	// large; built after the first presented frame.

	// Meshlet pipeline creation is deferred until extensions have been
	// notified (renderer_init), so BF_GPU_Mesh can register its descriptor
	// through the generic extension host.
	vulkan_defer_init()

	BF_GPU_STATE.vulkan.initialized = true
	vulkan_register_backend()
	log.info("[BF_GPU/Vulkan] Vulkan backend initialized")
	return true
}

vulkan_shutdown :: proc(frame: ^Frame_Context_State) {
	// Every branch guards on the actual handle, so partial init tears down cleanly.
	vulkan_unregister_backend()

	if BF_GPU_STATE.vulkan.device != nil {
		vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)
	}
	vulkan_aftermath_wait_for_pending_dump()

	// Drain pending BF_DAG completion notifications while the external node lives.
	flushed := vulkan_flush_pending_completion_signals()
	if flushed > 0 {
		log.infof("[BF_GPU/Vulkan] Drained %d pending GPU-completion signals at shutdown", flushed)
	}

	// Release the query pool + debug messenger before the device goes away.
	vulkan_diag_shutdown()

	// Device wait guarantees no in-flight work references these. Subsystems own
	// raw pipeline/shader pointers into the global maps below: tear them down
	// first so they never touch entries freed by map_clear/shader_cache_shutdown.
	vulkan_culling_shutdown()
	vulkan_light_culling_shutdown()
	vulkan_compaction_shutdown()
	vulkan_skin_shutdown()
	vulkan_foliage_wind_shutdown()
	vulkan_anim_shutdown()
	vulkan_anim_sm_shutdown()
	vulkan_rig_shutdown()
	vulkan_hiz_shutdown()
	// Local fog volume staging buffer (owned by Module_State, released after idle).
	if BF_GPU_STATE.module.fog_volume_handle != 0 {
		vulkan_backend_destroy_buffer(BF_GPU_STATE.module.fog_volume_handle)
		BF_GPU_STATE.module.fog_volume_handle = 0
	}
	if BF_GPU_STATE.module.weather_shelter_handle != 0 {
		vulkan_backend_destroy_buffer(BF_GPU_STATE.module.weather_shelter_handle)
		BF_GPU_STATE.module.weather_shelter_handle = 0
	}
	vulkan_culling_stats_shutdown()
	vulkan_vt_feedback_shutdown()
	vulkan_vt_stream_shutdown()
	vulkan_morton_shutdown()
	vulkan_debug_shutdown()
	vulkan_traditional_shutdown()
	vulkan_particles_shutdown()
	vulkan_imposter_shutdown()
	vulkan_meshlet_shutdown()
	preview_render_shutdown()
	vulkan_ui_shutdown()
	capture_shutdown()

	vulkan_pipeline_map_clear()
	vulkan_shader_cache_shutdown()
	// Persist after every pipeline has been destroyed so the cache bytes include
	// this run's pipeline state.
	vulkan_pipeline_cache_shutdown()
	// Descriptor model first so nulled descriptors still point at live data.
	vulkan_descriptor_shutdown()
	vulkan_defer_shutdown()
	vulkan_clear_resource_maps()
	vulkan_sampler_cache_clear()

	vulkan_destroy_swapchain()

	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		frame := &BF_GPU_STATE.vulkan.frames[i]
		if BF_GPU_STATE.vulkan.device != nil {
			if frame.image_available != cast(vk.Semaphore)0 {
				vk.DestroySemaphore(BF_GPU_STATE.vulkan.device, frame.image_available, nil)
			}
			if frame.command_pool != cast(vk.CommandPool)0 {
				vk.DestroyCommandPool(BF_GPU_STATE.vulkan.device, frame.command_pool, nil)
			}
			if frame.compute_command_pool != cast(vk.CommandPool)0 {
				vk.DestroyCommandPool(BF_GPU_STATE.vulkan.device, frame.compute_command_pool, nil)
			}
		}
	}
	if BF_GPU_STATE.vulkan.device != nil {
		if BF_GPU_STATE.vulkan.graphics_timeline != cast(vk.Semaphore)0 {
			vk.DestroySemaphore(BF_GPU_STATE.vulkan.device, BF_GPU_STATE.vulkan.graphics_timeline, nil)
		}
		if BF_GPU_STATE.vulkan.compute_timeline != cast(vk.Semaphore)0 {
			vk.DestroySemaphore(BF_GPU_STATE.vulkan.device, BF_GPU_STATE.vulkan.compute_timeline, nil)
		}
		if BF_GPU_STATE.vulkan.transfer_timeline != cast(vk.Semaphore)0 {
			vk.DestroySemaphore(BF_GPU_STATE.vulkan.device, BF_GPU_STATE.vulkan.transfer_timeline, nil)
		}
	}
	// Asset upload and transfer pools before device teardown.
	if BF_GPU_STATE.vulkan.device != nil && ASSET_UPLOAD_POOL != {} {
		vk.DestroyCommandPool(BF_GPU_STATE.vulkan.device, ASSET_UPLOAD_POOL, nil)
	}
	ASSET_UPLOAD_POOL = {}
	ASSET_UPLOAD_POOL_FAMILY = ~u32(0)
	if BF_GPU_STATE.vulkan.device != nil && ASSET_TRANSFER_POOL != {} {
		vk.DestroyCommandPool(BF_GPU_STATE.vulkan.device, ASSET_TRANSFER_POOL, nil)
	}
	ASSET_TRANSFER_POOL = {}
	ASSET_TRANSFER_READY = false
	// Graphics-queue upload ring (no-transfer-family fallback).
	if BF_GPU_STATE.vulkan.device != nil && GRAPHICS_UPLOAD_POOL != {} {
		vk.DestroyCommandPool(BF_GPU_STATE.vulkan.device, GRAPHICS_UPLOAD_POOL, nil)
	}
	GRAPHICS_UPLOAD_POOL = {}
	GRAPHICS_UPLOAD_READY = false
	GRAPHICS_UPLOAD_CURSOR = 0
	vulkan_asset_staging_shutdown()
	vulkan_staging_pool_shutdown()
	texture_atlas_registry_shutdown()

	// Nil frame (partial-init failure) still releases buffer objects and leaves
	// Frame_Context_State handles to renderer teardown.
	if frame != nil {
		vulkan_destroy_renderer_buffers(frame)
	}
	// Release any entries whose owners did not destroy them before teardown.
	// Arena suballocations share their backing buffer, which gpu_arena_shutdown_all
	// frees below, so only their map entries are released here.
	if BF_GPU_STATE.vulkan.allocator != nil {
		for _, entry in VULKAN_BUFFER_MAP {
			if entry == nil do continue
			if entry.arena == nil && entry.buffer != {} {
				vma.DestroyBuffer(BF_GPU_STATE.vulkan.allocator, entry.buffer, entry.allocation)
			}
			free(entry)
		}
	}
	clear(&VULKAN_BUFFER_MAP)
	VULKAN_BUFFER_NEXT_ID = 1

	// Arenas after the buffer map so arena-backed handles are released first.
	gpu_arena_shutdown_all()

	if BF_GPU_STATE.vulkan.allocator != nil {
		// Upload ring must die before VMA; image/buffer pools outlive their resources.
		vulkan_image_pools_shutdown()
		vulkan_buffer_pools_shutdown()
		vulkan_fill_shutdown()
		vulkan_param_scratch_shutdown()
		vulkan_upload_ring_shutdown()
		vma.DestroyAllocator(BF_GPU_STATE.vulkan.allocator)
		BF_GPU_STATE.vulkan.allocator = nil
	}

	if BF_GPU_STATE.vulkan.device != nil {
		vk.DestroyDevice(BF_GPU_STATE.vulkan.device, nil)
		BF_GPU_STATE.vulkan.device = nil
	}
	if BF_GPU_STATE.vulkan.surface != cast(vk.SurfaceKHR)0 {
		vk.DestroySurfaceKHR(BF_GPU_STATE.vulkan.instance, BF_GPU_STATE.vulkan.surface, nil)
		BF_GPU_STATE.vulkan.surface = {}
	}
	if BF_GPU_STATE.vulkan.instance != nil {
		vk.DestroyInstance(BF_GPU_STATE.vulkan.instance, nil)
		BF_GPU_STATE.vulkan.instance = nil
	}
	vulkan_aftermath_shutdown()

	// Zero state for a clean later init, preserving per-session diagnostics.
	integrated := BF_GPU_STATE.vulkan.integrated_gpu
	fail, fail_code := BF_GPU_STATE.vulkan.last_record_fail, BF_GPU_STATE.vulkan.last_record_fail_code
	skips, recreates := BF_GPU_STATE.vulkan.acquire_skip_count, BF_GPU_STATE.vulkan.swapchain_recreate_count
	BF_GPU_STATE.vulkan = {}
	BF_GPU_STATE.vulkan.integrated_gpu = integrated
	BF_GPU_STATE.vulkan.last_record_fail, BF_GPU_STATE.vulkan.last_record_fail_code = fail, fail_code
	BF_GPU_STATE.vulkan.acquire_skip_count, BF_GPU_STATE.vulkan.swapchain_recreate_count = skips, recreates
}

// One budgeted incremental defrag over the asset staging pool. Skipped on UMA
// and while an upload batch still references live staging buffers.
vulkan_run_vma_defragmentation :: proc() -> (pre_unused, post_unused: u64, stats_out: vma.DefragmentationStats, skipped: bool) {
	if BF_GPU_STATE.vulkan.allocator == nil do return
	if !BF_GPU_STATE.vulkan.initialized do return
	if !ASSET_STAGING_POOL_READY || ASSET_STAGING_POOL == nil {
		skipped = true
		return
	}
	// UMA: move only stalls GPU and copies in place.
	if BF_GPU_STATE.vulkan.integrated_gpu || !BF_GPU_STATE.vulkan.profile.discrete {
		skipped = true
		return
	}
	// Recorded batch names current staging handles; moving before submission
	// would point command buffers at freed buffers.
	if UPLOAD_BATCH_ACTIVE || UPLOAD_BATCH_REQUESTED {
		skipped = true
		return
	}

	// Trigger on the pool we defragment, not allocator total.
	pool_stats: vma.DetailedStatistics
	vma.CalculatePoolStatistics(BF_GPU_STATE.vulkan.allocator, ASSET_STAGING_POOL, &pool_stats)
	pre_block := u64(pool_stats.statistics.blockBytes)
	pre_unused = pre_block - u64(pool_stats.statistics.allocationBytes)
	if pre_block == 0 || pre_unused < (pre_block / 4) {
		post_unused = pre_unused
		skipped = true
		return
	}

	// Moving live allocations requires no submission referencing them.
	vk.DeviceWaitIdle(BF_GPU_STATE.vulkan.device)

	info := vma.DefragmentationInfo {
		flags                 = {.ALGORITHM_FAST},
		pool                  = ASSET_STAGING_POOL,
		maxBytesPerPass       = 8 * 1024 * 1024,
		maxAllocationsPerPass = 16,
	}
	ctx: vma.DefragmentationContext
	if vma.BeginDefragmentation(BF_GPU_STATE.vulkan.allocator, info, &ctx) != .SUCCESS {
		skipped = true
		return
	}

	pass := vma.DefragmentationPassMoveInfo{}
	for _ in 0 ..< 64 {
		pass = {}
		if vma.BeginDefragmentationPass(BF_GPU_STATE.vulkan.allocator, ctx, &pass) != .INCOMPLETE do break
		if pass.moveCount == 0 do break
		moves := cast([^]vma.DefragmentationMove)pass.pMoves
		for i in 0 ..< int(pass.moveCount) {
			vulkan_defrag_move_staging(&moves[i])
		}
		if vma.EndDefragmentationPass(BF_GPU_STATE.vulkan.allocator, ctx, &pass) != .INCOMPLETE do break
	}
	vma.EndDefragmentation(BF_GPU_STATE.vulkan.allocator, ctx, &stats_out)

	if stats_out.allocationsMoved > 0 || stats_out.bytesFreed > 0 {
		log.infof(
			"[BF_GPU/Vulkan] VMA asset-staging defrag: moved %d allocations (%d bytes), freed %d bytes",
			stats_out.allocationsMoved,
			stats_out.bytesMoved,
			stats_out.bytesFreed,
		)
	}
	// Post-state for diagnostics before/after counters.
	vma.CalculatePoolStatistics(BF_GPU_STATE.vulkan.allocator, ASSET_STAGING_POOL, &pool_stats)
	post_unused = u64(pool_stats.statistics.blockBytes - pool_stats.statistics.allocationBytes)
	return
}

// Recreates the buffer at the temporary allocation, copies host-visible
// contents, destroys old and repoints registry. Failures mark IGNORE.
@(private)
vulkan_defrag_move_staging :: proc(move: ^vma.DefragmentationMove) {
	old_buffer, ok := STAGING_REGISTRY[move.srcAllocation]
	if !ok {
		move.operation = .IGNORE
		return
	}

	ainfo: vma.AllocationInfo
	vma.GetAllocationInfo(BF_GPU_STATE.vulkan.allocator, move.srcAllocation, &ainfo)
	size := u64(ainfo.size)
	if size == 0 {
		move.operation = .IGNORE
		return
	}

	families: [3]u32
	create_info := vulkan_staging_buffer_create_info(size, &families)
	new_buffer: vk.Buffer = {}
	if vk.CreateBuffer(BF_GPU_STATE.vulkan.device, &create_info, nil, &new_buffer) != .SUCCESS {
		move.operation = .IGNORE
		return
	}
	vulkan_diag_set_object_name(u64(new_buffer), .BUFFER, "Staging.Defrag")
	if vma.BindBufferMemory(BF_GPU_STATE.vulkan.allocator, move.dstTmpAllocation, new_buffer) != .SUCCESS {
		vk.DestroyBuffer(BF_GPU_STATE.vulkan.device, new_buffer, nil)
		move.operation = .IGNORE
		return
	}

	// Host-visible coherent memory: mapped copy avoids a queue submission.
	src_ptr, dst_ptr: rawptr
	if vma.MapMemory(BF_GPU_STATE.vulkan.allocator, move.srcAllocation, &src_ptr) != .SUCCESS ||
	   vma.MapMemory(BF_GPU_STATE.vulkan.allocator, move.dstTmpAllocation, &dst_ptr) != .SUCCESS ||
	   src_ptr == nil || dst_ptr == nil {
		if dst_ptr != nil do vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, move.dstTmpAllocation)
		if src_ptr != nil do vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, move.srcAllocation)
		vk.DestroyBuffer(BF_GPU_STATE.vulkan.device, new_buffer, nil)
		move.operation = .IGNORE
		return
	}
	mem.copy(dst_ptr, src_ptr, int(size))
	vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, move.dstTmpAllocation)
	vma.UnmapMemory(BF_GPU_STATE.vulkan.allocator, move.srcAllocation)

	vk.DestroyBuffer(BF_GPU_STATE.vulkan.device, old_buffer, nil)
	STAGING_REGISTRY[move.srcAllocation] = new_buffer
}

// Shims exposing allocator + physical_device to Diagnostics.odin.
@(private)
allocator_accessor :: proc() -> vma.Allocator {
	return BF_GPU_STATE.vulkan.allocator
}
@(private)
physical_device_accessor :: proc() -> vk.PhysicalDevice {
	return BF_GPU_STATE.vulkan.physical_device
}

@(private)
vulkan_instance_extension_available :: proc(name: cstring, layer: cstring = nil) -> bool {
	count: u32
	if vk.EnumerateInstanceExtensionProperties(layer, &count, nil) != .SUCCESS || count == 0 {
		return false
	}
	props := make([]vk.ExtensionProperties, count)
	defer delete(props)
	if vk.EnumerateInstanceExtensionProperties(layer, &count, raw_data(props)) != .SUCCESS {
		return false
	}
	for &p in props {
		if cstring(&p.extensionName[0]) == name do return true
	}
	return false
}

vulkan_create_instance :: proc() -> bool {
	app_info := vk.ApplicationInfo {
		sType              = .APPLICATION_INFO,
		pApplicationName   = "Bifrost",
		applicationVersion = vk.MAKE_VERSION(0, 0, 1),
		pEngineName        = "Bifrost Engine",
		engineVersion      = vk.MAKE_VERSION(0, 0, 1),
		apiVersion         = vk.API_VERSION_1_3,
	}

	// Loader procs are nil until load_proc_addresses_global with a working
	// vkGetInstanceProcAddr (SDL); calling CreateInstance earlier aborts.
	vk_get_instance_proc_addr := sdl.Vulkan_GetVkGetInstanceProcAddr()
	if vk_get_instance_proc_addr == nil {
		log.error("[BF_GPU/Vulkan] SDL could not resolve vkGetInstanceProcAddr")
		return false
	}
	vk.load_proc_addresses_global(rawptr(vk_get_instance_proc_addr))

	// SDL-required surface extensions + debug-utils when validation reports it.
	sdl_extensions := window_vulkan_instance_extensions()
	debug_extensions := vulkan_debug_utils_extension_names()

	validation_layers := vulkan_validation_layer_names()

	// Optional instance extensions: modern surface queries.
	surface_caps2_ext := vulkan_instance_extension_available("VK_KHR_get_surface_capabilities2")
	surface_caps2_names := []cstring{"VK_KHR_get_surface_capabilities2"} if surface_caps2_ext else ([]cstring{})
	BF_GPU_STATE.vulkan.surface_capabilities2_available = surface_caps2_ext

	// Legacy detection flags classic descriptor sets/samplers even though the
	// replacement (VK_EXT_descriptor_heap) cannot be targeted by the current
	// shader toolchain. Limit those advisories to replacement extensions the app
	// actually enables, as the layer message recommends. Respect an explicit
	// environment override (env outranks the Vulkan Configurator settings file).
	if len(validation_layers) > 0 {
		if _, has := os.lookup_env_alloc("VK_KHRONOS_VALIDATION_LEGACY_DETECTION_MODE", context.temp_allocator); !has {
			_ = os.set_env("VK_KHRONOS_VALIDATION_LEGACY_DETECTION_MODE", "ONLY_ENABLED")
		}
	}

	total_extensions := len(sdl_extensions) + len(debug_extensions) +
		len(surface_caps2_names)
	extensions := make([]cstring, total_extensions)
	defer delete(extensions)
	offset := 0
	copy(extensions[offset:], sdl_extensions)
	offset += len(sdl_extensions)
	copy(extensions[offset:], debug_extensions)
	offset += len(debug_extensions)
	copy(extensions[offset:], surface_caps2_names)

	create_info := vk.InstanceCreateInfo {
		sType                      = .INSTANCE_CREATE_INFO,
		pApplicationInfo           = &app_info,
		enabledExtensionCount      = u32(len(extensions)),
		ppEnabledExtensionNames    = raw_data(extensions) if len(extensions) > 0 else nil,
		enabledLayerCount          = u32(len(validation_layers)),
		ppEnabledLayerNames        = raw_data(validation_layers) if len(validation_layers) > 0 else nil,
	}

	result := vk.CreateInstance(&create_info, nil, &BF_GPU_STATE.vulkan.instance)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vkCreateInstance failed: %v", result)
		return false
	}

	vk.load_proc_addresses_instance(BF_GPU_STATE.vulkan.instance)
	log.infof(
		"[BF_GPU/Vulkan] Instance created: extensions=%d layers=%d",
		len(extensions),
		len(validation_layers),
	)
	return true
}

// Candidate ordering for physical device selection. Discrete parts rank above
// integrated/virtual/software ones so a hybrid laptop does not silently run
// on the iGPU when the discrete device is also suitable.
@(private)
Physical_Device_Candidate :: struct {
	device:         vk.PhysicalDevice,
	index:          u32,
	score:          int,
	override_match: bool,
	used:           bool,
}

@(private)
physical_device_type_score :: proc(type: vk.PhysicalDeviceType) -> int {
	#partial switch type {
	case .DISCRETE_GPU:   return 4
	case .INTEGRATED_GPU: return 3
	case .VIRTUAL_GPU:    return 2
	case .OTHER:          return 1
	case .CPU:            return 0
	}
	return 0
}

@(private)
physical_device_is_non_discrete :: proc(type: vk.PhysicalDeviceType) -> bool {
	return type == .INTEGRATED_GPU || type == .VIRTUAL_GPU || type == .CPU
}

@(private)
physical_device_override_matches :: proc(override: string, index: int, device_name: string) -> bool {
	if len(override) == 0 do return false
	if wanted, ok := strconv.parse_int(override); ok do return wanted == index
	haystack := strings.to_lower(device_name, context.temp_allocator)
	needle := strings.to_lower(override, context.temp_allocator)
	return strings.index(haystack, needle) >= 0
}

@(private)
physical_device_candidate_precedes :: proc(a, b: Physical_Device_Candidate) -> bool {
	if a.override_match != b.override_match do return a.override_match
	if a.score != b.score do return a.score > b.score
	return a.index < b.index
}

// Query physical device properties through the Vulkan 1.1 command: the legacy
// vkGetPhysicalDeviceProperties is flagged by the legacy detection layer.
vulkan_get_physical_device_properties :: proc(device: vk.PhysicalDevice) -> vk.PhysicalDeviceProperties {
	props2 := vk.PhysicalDeviceProperties2 {
		sType = .PHYSICAL_DEVICE_PROPERTIES_2,
	}
	vk.GetPhysicalDeviceProperties2(device, &props2)
	return props2.properties
}

vulkan_pick_physical_device :: proc() -> bool {
	count: u32
	result := vk.EnumeratePhysicalDevices(BF_GPU_STATE.vulkan.instance, &count, nil)
	if result != .SUCCESS || count == 0 {
		log.errorf("[BF_GPU/Vulkan] no Vulkan physical devices found")
		return false
	}

	devices := make([]vk.PhysicalDevice, count)
	defer delete(devices)

	result = vk.EnumeratePhysicalDevices(BF_GPU_STATE.vulkan.instance, &count, raw_data(devices))
	if result != .SUCCESS do return false

	override := string(os.get_env_alloc("BF_GPU_DEVICE", context.temp_allocator))
	candidates := make([]Physical_Device_Candidate, len(devices))
	defer delete(candidates)
	any_override_match := false
	for device, i in devices {
		props := vulkan_get_physical_device_properties(device)
		name := string(cstring(&props.deviceName[0]))
		override_match := physical_device_override_matches(override, i, name)
		any_override_match = any_override_match || override_match
		candidates[i] = Physical_Device_Candidate {
			device         = device,
			index          = u32(i),
			score          = physical_device_type_score(props.deviceType),
			override_match = override_match,
		}
	}
	if len(override) > 0 && !any_override_match {
		log.warnf("[BF_GPU/Vulkan] BF_GPU_DEVICE=%s matched no physical device; using default preference", override)
	}

	chosen: ^Physical_Device_Candidate
	for _ in 0 ..< len(candidates) {
		best := -1
		for candidate, i in candidates {
			if candidate.used do continue
			if best < 0 || physical_device_candidate_precedes(candidate, candidates[best]) {
				best = i
			}
		}
		if best < 0 do break
		candidates[best].used = true
		if !vulkan_device_is_suitable(candidates[best].device) do continue
		chosen = &candidates[best]
		break
	}
	if chosen == nil {
		log.error("[BF_GPU/Vulkan] no suitable Vulkan device found")
		return false
	}

	device := chosen.device
	BF_GPU_STATE.vulkan.physical_device = device
	props := vulkan_get_physical_device_properties(device)
	BF_GPU_STATE.vulkan.integrated_gpu = physical_device_is_non_discrete(props.deviceType)

	subgroup_props := vk.PhysicalDeviceSubgroupProperties {
		sType = .PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
	}
	props2 := vk.PhysicalDeviceProperties2 {
		sType = .PHYSICAL_DEVICE_PROPERTIES_2,
		pNext = &subgroup_props,
	}
	vk.GetPhysicalDeviceProperties2(device, &props2)
	BF_GPU_STATE.vulkan.subgroup_supported_operations = subgroup_props.supportedOperations

	// Resolve the architecture profile now; the async-compute decision
	// below feeds queue creation in vulkan_create_device.
	BF_GPU_STATE.vulkan.profile = gpu_profile_resolve(
		u32(props.vendorID),
		u32(props.deviceID),
		BF_GPU_STATE.vulkan.integrated_gpu,
		BF_GPU_STATE.vulkan.descriptor_buffer_available,
		BF_GPU_STATE.vulkan.dedicated_compute_queue_available,
		props.limits.maxComputeSharedMemorySize,
		subgroup_props.subgroupSize,
		gpu_fastpath_enabled(),
	)
	vulkan_gpu_profile_log()

	// Auto-enable async compute when the project left the choice open
	// and the profile recommends it. renderer_init sets auto_enable=false
	// when BF_GPU_ASYNC_COMPUTE explicitly requests off.
	if BF_GPU_STATE.vulkan.async_compute_auto_enable && BF_GPU_STATE.vulkan.profile.prefer_async_compute {
		BF_GPU_STATE.vulkan.async_compute_requested = true
		log.info("[BF_GPU/Vulkan] async compute auto-enabled by GPU profile; BF_GPU_ASYNC_COMPUTE=0 disables")
	}
	return true
}
//* DEVICE QUERIES
vulkan_device_is_suitable :: proc(device: vk.PhysicalDevice) -> bool {
	queues := vulkan_find_queue_families(device)
	if !queues.has_graphics do return false
	if !queues.has_present do return false
	// A shared graphics family supporting compute + transfer is enough.
	if !queues.has_compute do return false
	if !queues.has_transfer do return false

	extensions := vulkan_device_extension_properties(device)
	defer delete(extensions)
	if !vulkan_check_required_extensions(extensions) do return false
	if !vulkan_check_required_features(device, extensions) do return false

	BF_GPU_STATE.vulkan.queues = queues
	BF_GPU_STATE.vulkan.sparse_binding_queue_available = queues.has_sparse_binding
	if BF_GPU_STATE.vulkan.sparse_residency_available {
		if BF_GPU_STATE.vulkan.sparse_binding_queue_available {
			log.info("[BF_GPU/Vulkan] virtual textures: hardware sparse path")
		} else {
			log.warn("[BF_GPU/Vulkan] virtual textures: graphics queue lacks sparse binding; falling back to full upload")
			BF_GPU_STATE.vulkan.sparse_residency_available = false
			BF_GPU_STATE.vulkan.sparse_binding_available = false
			BF_GPU_STATE.vulkan.sparse_residency_image_2d_available = false
			BF_GPU_STATE.vulkan.sparse_residency_aliased_available = false
		}
	}
	return true
}

// Enumerates device extensions once; test with device_extension_present.
@(private)
vulkan_device_extension_properties :: proc(device: vk.PhysicalDevice) -> []vk.ExtensionProperties {
	count: u32
	if vk.EnumerateDeviceExtensionProperties(device, nil, &count, nil) != .SUCCESS || count == 0 {
		return nil
	}
	properties := make([]vk.ExtensionProperties, count)
	if vk.EnumerateDeviceExtensionProperties(device, nil, &count, raw_data(properties)) != .SUCCESS {
		delete(properties)
		return nil
	}
	return properties
}

@(private)
device_extension_present :: proc(properties: []vk.ExtensionProperties, required: cstring) -> bool {
	for i in 0 ..< len(properties) {
		if extension_name_equal(properties[i].extensionName[:], required) do return true
	}
	return false
}

vulkan_has_device_extension :: proc(device: vk.PhysicalDevice, required: cstring) -> bool {
	properties := vulkan_device_extension_properties(device)
	defer delete(properties)
	return device_extension_present(properties, required)
}

extension_name_equal :: proc(name: []byte, other: cstring) -> bool {
	a := name
	b := string(other)
	if len(b) > len(a) do return false
	for i in 0 ..< len(b) {
		if a[i] != b[i] do return false
	}
	return a[len(b)] == 0
}

vulkan_check_required_extensions :: proc(properties: []vk.ExtensionProperties) -> bool {
	// Missing KHR_swapchain is fatal; optional extensions only warn.
	for extension in BF_GPU_REQUIRED_DEVICE_EXTENSIONS {
		if !device_extension_present(properties, extension) {
			log.errorf("[BF_GPU/Vulkan] Missing required device extension: %s", extension)
			return false
		}
	}
	for extension in BF_GPU_OPTIONAL_DEVICE_EXTENSIONS {
		if !device_extension_present(properties, extension) {
			log.warnf("[BF_GPU/Vulkan] Optional device extension unavailable: %s", extension)
		}
	}
	return true
}

vulkan_check_required_features :: proc(device: vk.PhysicalDevice, extensions: []vk.ExtensionProperties) -> bool {
	features13 := vk.PhysicalDeviceVulkan13Features {
		sType = .PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
	}
	features12 := vk.PhysicalDeviceVulkan12Features {
		sType = .PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		pNext = &features13,
	}
	features11 := vk.PhysicalDeviceVulkan11Features {
		sType = .PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
		pNext = &features12,
	}
	features2 := vk.PhysicalDeviceFeatures2 {
		sType = .PHYSICAL_DEVICE_FEATURES_2,
		pNext = &features11,
	}
	// Only chain extension feature structs when the extension is exposed; querying
	// an unsupported feature struct is a validation error on strict drivers.
	descriptor_buffer_features := vk.PhysicalDeviceDescriptorBufferFeaturesEXT {
		sType = .PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
	}
	descriptor_buffer_ext := device_extension_present(extensions, "VK_EXT_descriptor_buffer")
	memory_priority_ext := device_extension_present(extensions, "VK_EXT_memory_priority")
	pageable_ext := device_extension_present(extensions, "VK_EXT_pageable_device_local_memory") && memory_priority_ext
	accel_ext := device_extension_present(extensions, "VK_KHR_acceleration_structure")
	ray_query_ext := device_extension_present(extensions, "VK_KHR_ray_query")
	deferred_ext := device_extension_present(extensions, "VK_KHR_deferred_host_operations")
	opacity_ext := device_extension_present(extensions, "VK_EXT_opacity_micromap")
	opacity_khr := device_extension_present(extensions, "VK_KHR_opacity_micromap")
	memory_priority_features := vk.PhysicalDeviceMemoryPriorityFeaturesEXT {
		sType = .PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT,
	}
	pageable_features := vk.PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT {
		sType = .PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT,
	}
	accel_features := vk.PhysicalDeviceAccelerationStructureFeaturesKHR {
		sType = .PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
	}
	ray_query_features := vk.PhysicalDeviceRayQueryFeaturesKHR {
		sType = .PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
	}
	opacity_features_ext := vk.PhysicalDeviceOpacityMicromapFeaturesEXT {
		sType = .PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT,
	}
	opacity_features_khr := vk.PhysicalDeviceOpacityMicromapFeaturesKHR {
		sType = .PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_KHR,
	}
	feature_chain: rawptr = nil
	if memory_priority_ext {
		memory_priority_features.pNext = feature_chain
		feature_chain = &memory_priority_features
	}
	if pageable_ext {
		pageable_features.pNext = feature_chain
		feature_chain = &pageable_features
	}
	if descriptor_buffer_ext {
		descriptor_buffer_features.pNext = feature_chain
		feature_chain = &descriptor_buffer_features
	}
	if accel_ext {
		accel_features.pNext = feature_chain
		feature_chain = &accel_features
	}
	if ray_query_ext {
		ray_query_features.pNext = feature_chain
		feature_chain = &ray_query_features
	}
	if opacity_khr {
		opacity_features_khr.pNext = feature_chain
		feature_chain = &opacity_features_khr
	} else if opacity_ext {
		opacity_features_ext.pNext = feature_chain
		feature_chain = &opacity_features_ext
	}
	features13.pNext = feature_chain
	vk.GetPhysicalDeviceFeatures2(device, &features2)
	BF_GPU_STATE.vulkan.ray_tracing_available =
		accel_ext && ray_query_ext && deferred_ext &&
		accel_features.accelerationStructure == true && ray_query_features.rayQuery == true
	opacity_available := false
	if opacity_khr {
		opacity_available = opacity_features_khr.micromap == true
	} else if opacity_ext {
		opacity_available = opacity_features_ext.micromap == true
	}
	BF_GPU_STATE.vulkan.opacity_micromap_available = opacity_available
	if BF_GPU_STATE.vulkan.ray_tracing_available {
		log.info("[BF_GPU/Vulkan] hardware ray tracing available (VK_KHR_acceleration_structure + VK_KHR_ray_query)")
	} else if accel_ext || ray_query_ext {
		log.info("[BF_GPU/Vulkan] hardware ray tracing unavailable; RTAO falls back to GTAO")
	}
	if opacity_available {
		log.info("[BF_GPU/Vulkan] opacity micromap available (feature check only; no consumer yet)")
	} else if opacity_ext || opacity_khr {
		log.info("[BF_GPU/Vulkan] opacity micromap extension present but feature disabled")
	}
	if !features13.dynamicRendering {
		log.error("[BF_GPU/Vulkan] Dynamic rendering is required but not supported")
		return false
	}
	if !features13.synchronization2 {
		log.error("[BF_GPU/Vulkan] Synchronization2 is required but not supported")
		return false
	}
	if !features12.bufferDeviceAddress {
		log.error("[BF_GPU/Vulkan] Buffer device address is required but not supported")
		return false
	}
	if !features12.descriptorIndexing {
		log.error("[BF_GPU/Vulkan] Descriptor indexing is required but not supported")
		return false
	}
	if !features12.runtimeDescriptorArray {
		log.error("[BF_GPU/Vulkan] Runtime descriptor array is required but not supported")
		return false
	}
	if !features12.descriptorBindingVariableDescriptorCount {
		log.error(
			"[BF_GPU/Vulkan] Descriptor binding variable descriptor count is required but not supported",
		)
		return false
	}
	if !features12.drawIndirectCount {
		log.error("[BF_GPU/Vulkan] Draw indirect count is required but not supported")
		return false
	}
	// Record availability so creation requests only supported features.
	BF_GPU_STATE.vulkan.timeline_semaphore_available = features12.timelineSemaphore == true
	if !BF_GPU_STATE.vulkan.timeline_semaphore_available {
		log.warn("[BF_GPU/Vulkan] timelineSemaphore not supported; timeline-based completion tracking disabled")
	}
	BF_GPU_STATE.vulkan.host_query_reset_available = features12.hostQueryReset == true
	if !BF_GPU_STATE.vulkan.host_query_reset_available {
		log.warn("[BF_GPU/Vulkan] hostQueryReset not supported; falling back to vkCmdResetQueryPool")
	}
	BF_GPU_STATE.vulkan.descriptor_binding_sampled_image_update_after_bind_available = features12.descriptorBindingSampledImageUpdateAfterBind == true
	if !BF_GPU_STATE.vulkan.descriptor_binding_sampled_image_update_after_bind_available {
		log.warn("[BF_GPU/Vulkan] descriptorBindingSampledImageUpdateAfterBind not supported; bindless texture array may be partially-bound only")
	}

	// Sparse residency lets the streamer pick hardware over software fallback.
	BF_GPU_STATE.vulkan.sparse_binding_available = features2.features.sparseBinding == true
	BF_GPU_STATE.vulkan.sparse_residency_image_2d_available = features2.features.sparseResidencyImage2D == true
	BF_GPU_STATE.vulkan.sparse_residency_aliased_available = features2.features.sparseResidencyAliased == true
	BF_GPU_STATE.vulkan.sparse_residency_available =
		BF_GPU_STATE.vulkan.sparse_binding_available && BF_GPU_STATE.vulkan.sparse_residency_image_2d_available
	if BF_GPU_STATE.vulkan.sparse_residency_available {
		log.infof(
			"[BF_GPU/Vulkan] sparse residency features available (image2D, aliased=%v)",
			BF_GPU_STATE.vulkan.sparse_residency_aliased_available,
		)
	}


	BF_GPU_STATE.vulkan.scalar_block_layout_available = features12.scalarBlockLayout == true
	BF_GPU_STATE.vulkan.storage_buffer_8bit_access_available = features12.storageBuffer8BitAccess == true
	BF_GPU_STATE.vulkan.uniform_and_storage_buffer_8bit_access_available = features12.uniformAndStorageBuffer8BitAccess == true
	BF_GPU_STATE.vulkan.vulkan_memory_model_available = features12.vulkanMemoryModel == true
	BF_GPU_STATE.vulkan.vulkan_memory_model_device_scope_available = features12.vulkanMemoryModelDeviceScope == true
	BF_GPU_STATE.vulkan.separate_depth_stencil_layouts_available = features12.separateDepthStencilLayouts == true
	BF_GPU_STATE.vulkan.shader_float16_available = features12.shaderFloat16 == true
	BF_GPU_STATE.vulkan.shader_int8_available = features12.shaderInt8 == true
	BF_GPU_STATE.vulkan.descriptor_binding_uniform_buffer_update_after_bind_available = features12.descriptorBindingUniformBufferUpdateAfterBind == true
	BF_GPU_STATE.vulkan.descriptor_binding_storage_buffer_update_after_bind_available = features12.descriptorBindingStorageBufferUpdateAfterBind == true
	BF_GPU_STATE.vulkan.descriptor_binding_storage_image_update_after_bind_available = features12.descriptorBindingStorageImageUpdateAfterBind == true
	BF_GPU_STATE.vulkan.descriptor_binding_update_unused_while_pending_available = features12.descriptorBindingUpdateUnusedWhilePending == true
	BF_GPU_STATE.vulkan.shader_storage_buffer_array_non_uniform_indexing_available = features12.shaderStorageBufferArrayNonUniformIndexing == true
	BF_GPU_STATE.vulkan.shader_sampled_image_array_non_uniform_indexing_available = features12.shaderSampledImageArrayNonUniformIndexing == true
	BF_GPU_STATE.vulkan.shader_uniform_buffer_array_non_uniform_indexing_available = features12.shaderUniformBufferArrayNonUniformIndexing == true
	BF_GPU_STATE.vulkan.storage_push_constant_8_available = features12.storagePushConstant8 == true


	BF_GPU_STATE.vulkan.subgroup_size_control_available = features13.subgroupSizeControl == true
	BF_GPU_STATE.vulkan.compute_full_subgroups_available = features13.computeFullSubgroups == true
	BF_GPU_STATE.vulkan.inline_uniform_block_available = features13.inlineUniformBlock == true
	BF_GPU_STATE.vulkan.private_data_available = features13.privateData == true
	BF_GPU_STATE.vulkan.pipeline_creation_cache_control_available = features13.pipelineCreationCacheControl == true
	BF_GPU_STATE.vulkan.shader_demote_to_helper_invocation_available = features13.shaderDemoteToHelperInvocation == true
	BF_GPU_STATE.vulkan.shader_terminate_invocation_available = features13.shaderTerminateInvocation == true
	BF_GPU_STATE.vulkan.maintenance_4_available = features13.maintenance4 == true


	BF_GPU_STATE.vulkan.multi_draw_indirect_available = features2.features.multiDrawIndirect == true
	BF_GPU_STATE.vulkan.draw_indirect_first_instance_available = features2.features.drawIndirectFirstInstance == true
	BF_GPU_STATE.vulkan.depth_clamp_available = features2.features.depthClamp == true
	BF_GPU_STATE.vulkan.depth_bias_clamp_available = features2.features.depthBiasClamp == true
	BF_GPU_STATE.vulkan.sampler_anisotropy_available = features2.features.samplerAnisotropy == true
	BF_GPU_STATE.vulkan.fragment_stores_and_atomics_available = features2.features.fragmentStoresAndAtomics == true
	BF_GPU_STATE.vulkan.vertex_pipeline_stores_and_atomics_available = features2.features.vertexPipelineStoresAndAtomics == true
	BF_GPU_STATE.vulkan.shader_int16_available = features2.features.shaderInt16 == true
	// buffer_reference resolves 64-bit pointers even without shaderInt64 on some
	// drivers, so absence is informational; gl_DrawID needs shaderDrawParameters.
	BF_GPU_STATE.vulkan.shader_int64_available = features2.features.shaderInt64 == true
	BF_GPU_STATE.vulkan.shader_draw_parameters_available = features11.shaderDrawParameters == true
	BF_GPU_STATE.vulkan.storage_buffer_16bit_access_available = features11.storageBuffer16BitAccess == true
	if !BF_GPU_STATE.vulkan.shader_int64_available {
		log.info("[BF_GPU/Vulkan] shaderInt64 feature bit not reported; buffer_reference addresses still resolve as 64-bit pointers on this driver")
	}
	if !BF_GPU_STATE.vulkan.shader_draw_parameters_available {
		log.warn("[BF_GPU/Vulkan] shaderDrawParameters not reported; gl_DrawID/gl_InstanceIndex may be undefined")
	}
	BF_GPU_STATE.vulkan.shader_storage_image_read_without_format_available = features2.features.shaderStorageImageReadWithoutFormat == true
	BF_GPU_STATE.vulkan.fill_mode_non_solid_available = features2.features.fillModeNonSolid == true
	BF_GPU_STATE.vulkan.wide_lines_available = features2.features.wideLines == true
	BF_GPU_STATE.vulkan.large_points_available = features2.features.largePoints == true
	BF_GPU_STATE.vulkan.image_cube_array_available = features2.features.imageCubeArray == true
	BF_GPU_STATE.vulkan.independent_blend_available = features2.features.independentBlend == true
	BF_GPU_STATE.vulkan.logic_op_available = features2.features.logicOp == true
	BF_GPU_STATE.vulkan.dual_src_blend_available = features2.features.dualSrcBlend == true
	BF_GPU_STATE.vulkan.multi_viewport_available = features2.features.multiViewport == true
	BF_GPU_STATE.vulkan.alpha_to_one_available = features2.features.alphaToOne == true
	BF_GPU_STATE.vulkan.sample_rate_shading_available = features2.features.sampleRateShading == true
	BF_GPU_STATE.vulkan.occlusion_query_precise_available = features2.features.occlusionQueryPrecise == true
	BF_GPU_STATE.vulkan.pipeline_statistics_query_available = features2.features.pipelineStatisticsQuery == true
	BF_GPU_STATE.vulkan.texture_compression_bc_available = features2.features.textureCompressionBC == true
	BF_GPU_STATE.vulkan.texture_compression_etc2_available = features2.features.textureCompressionETC2 == true
	BF_GPU_STATE.vulkan.texture_compression_astc_ldr_available = features2.features.textureCompressionASTC_LDR == true
	BF_GPU_STATE.vulkan.variable_multisample_rate_available = features2.features.variableMultisampleRate == true
	BF_GPU_STATE.vulkan.inherited_queries_available = features2.features.inheritedQueries == true
	BF_GPU_STATE.vulkan.shader_image_gather_extended_available = features2.features.shaderImageGatherExtended == true
	BF_GPU_STATE.vulkan.shader_storage_image_extended_formats_available = features2.features.shaderStorageImageExtendedFormats == true
	BF_GPU_STATE.vulkan.shader_storage_image_multisample_available = features2.features.shaderStorageImageMultisample == true
	BF_GPU_STATE.vulkan.robust_buffer_access_available = features2.features.robustBufferAccess == true
	BF_GPU_STATE.vulkan.memory_priority_available = memory_priority_ext && memory_priority_features.memoryPriority == true
	BF_GPU_STATE.vulkan.pageable_device_local_memory_available = pageable_ext && BF_GPU_STATE.vulkan.memory_priority_available && pageable_features.pageableDeviceLocalMemory == true
	if BF_GPU_STATE.vulkan.memory_priority_available {
		log.info("[BF_GPU/Vulkan] VK_EXT_memory_priority available (pageableDeviceLocalMemory=%v)", BF_GPU_STATE.vulkan.pageable_device_local_memory_available)
	}

	// Descriptor-buffer is the optional bindless path; otherwise descriptor-indexing
	// + UPDATE_AFTER_BIND sets.
	BF_GPU_STATE.vulkan.descriptor_buffer_available = descriptor_buffer_ext && descriptor_buffer_features.descriptorBuffer == true
	if BF_GPU_STATE.vulkan.descriptor_buffer_available {
		log.info("[BF_GPU/Vulkan] VK_EXT_descriptor_buffer available (opt-in via BF_GPU_DESCRIPTOR_BUFFER=1; default is descriptor sets)")
	} else if descriptor_buffer_ext {
		log.warn("[BF_GPU/Vulkan] VK_EXT_descriptor_buffer present but descriptorBuffer feature unavailable; using descriptor sets")
	}
	BF_GPU_STATE.vulkan.mesh_shader_extension_available = device_extension_present(extensions, "VK_EXT_mesh_shader")

	// Non-graphics transfer family enables async asset streaming.
	queue_count: u32
	vk.GetPhysicalDeviceQueueFamilyProperties2(device, &queue_count, nil)
	if queue_count > 0 {
		qprops := make([]vk.QueueFamilyProperties2, queue_count)
		defer delete(qprops)
		for &qp in qprops do qp.sType = .QUEUE_FAMILY_PROPERTIES_2
		vk.GetPhysicalDeviceQueueFamilyProperties2(device, &queue_count, raw_data(qprops))
		BF_GPU_STATE.vulkan.dedicated_transfer_queue_available = false
		BF_GPU_STATE.vulkan.dedicated_compute_queue_available = false
		for qp2 in qprops {
			qp := qp2.queueFamilyProperties
			if .TRANSFER in qp.queueFlags && .GRAPHICS not_in qp.queueFlags && .COMPUTE not_in qp.queueFlags {
				BF_GPU_STATE.vulkan.dedicated_transfer_queue_available = true
			}
			if .COMPUTE in qp.queueFlags && .GRAPHICS not_in qp.queueFlags {
				BF_GPU_STATE.vulkan.dedicated_compute_queue_available = true
			}
		}
		if BF_GPU_STATE.vulkan.dedicated_transfer_queue_available {
			log.info("[BF_GPU/Vulkan] dedicated transfer queue family present; async asset streaming enabled")
		}
		if BF_GPU_STATE.vulkan.dedicated_compute_queue_available {
			log.info("[BF_GPU/Vulkan] dedicated compute queue family present; compute work can run off the graphics queue")
		}
	}
	return true
}

	vulkan_query_surface_capabilities :: proc(
	device: vk.PhysicalDevice,
	surface: vk.SurfaceKHR,
) -> (
	vk.SurfaceCapabilitiesKHR,
	bool,
) {
	capabilities := vk.SurfaceCapabilitiesKHR{}
	if BF_GPU_STATE.vulkan.surface_capabilities2_available {
		info := vk.PhysicalDeviceSurfaceInfo2KHR {
			sType   = .PHYSICAL_DEVICE_SURFACE_INFO_2_KHR,
			surface = surface,
		}
		caps2 := vk.SurfaceCapabilities2KHR {
			sType = .SURFACE_CAPABILITIES_2_KHR,
		}
		if vk.GetPhysicalDeviceSurfaceCapabilities2KHR(device, &info, &caps2) == .SUCCESS {
			return caps2.surfaceCapabilities, true
		}
	}
	result := vk.GetPhysicalDeviceSurfaceCapabilitiesKHR(
		device,
		surface,
		&capabilities,
	)
	if result != .SUCCESS {
		log.error("[BF_GPU/Vulkan] vkGetPhysicalDeviceSurfaceCapabilitiesKHR failed: %v", result)
		return capabilities, false
	}
	return capabilities, true
}
vulkan_query_surface_formats :: proc(
	device: vk.PhysicalDevice,
	surface: vk.SurfaceKHR,
) -> ([]vk.SurfaceFormatKHR, bool) {
	if BF_GPU_STATE.vulkan.surface_capabilities2_available {
		info := vk.PhysicalDeviceSurfaceInfo2KHR {
			sType   = .PHYSICAL_DEVICE_SURFACE_INFO_2_KHR,
			surface = surface,
		}
		count: u32
		if vk.GetPhysicalDeviceSurfaceFormats2KHR(device, &info, &count, nil) == .SUCCESS && count > 0 {
			formats2 := make([]vk.SurfaceFormat2KHR, count)
			defer delete(formats2)
			for &f in formats2 do f.sType = .SURFACE_FORMAT_2_KHR
			if vk.GetPhysicalDeviceSurfaceFormats2KHR(device, &info, &count, raw_data(formats2)) == .SUCCESS {
				formats := make([]vk.SurfaceFormatKHR, count)
				for f, i in formats2 do formats[i] = f.surfaceFormat
				return formats, true
			}
		}
	}
	count: u32
	result := vk.GetPhysicalDeviceSurfaceFormatsKHR(device, surface, &count, nil)
	if result != .SUCCESS || count == 0 {
		log.error("[BF_GPU/Vulkan] no surface formats available")
		return nil, false
	}

	formats := make([]vk.SurfaceFormatKHR, count)
	result = vk.GetPhysicalDeviceSurfaceFormatsKHR(
		device,
		surface,
		&count,
		raw_data(formats),
	)

	if result != .SUCCESS {
		delete(formats)
		log.errorf("[BF_GPU/Vulkan] failed querying surface formats: %v", result)
		return nil, false
	}

	return formats, true
}
vulkan_query_present_modes :: proc(
	device: vk.PhysicalDevice,
	surface: vk.SurfaceKHR,
) -> ([]vk.PresentModeKHR, bool) {
	count: u32
	result := vk.GetPhysicalDeviceSurfacePresentModesKHR(device, surface, &count, nil)
	if result != .SUCCESS || count == 0 {
		log.error("[BF_GPU/Vulkan] no present modes available")
		return nil, false
	}
	modes := make([]vk.PresentModeKHR, count)

	result = vk.GetPhysicalDeviceSurfacePresentModesKHR(
		device,
		surface,
		&count,
		raw_data(modes),
	)
	if result != .SUCCESS {
		delete(modes)
		log.errorf("[BF_GPU/Vulkan] failed querying present modes: %v", result)
		return nil, false
	}
	return modes, true
}
vulkan_choose_surface_format :: proc(
	formats: []vk.SurfaceFormatKHR,
) -> (
	vk.SurfaceFormatKHR,
	bool,
) {
	for format in formats {
		if format.format == .B8G8R8A8_SRGB &&
		   format.colorSpace == .SRGB_NONLINEAR {return format, true}
	}
	// TODO: make swapchain format configurable via renderer settings.
	if len(formats) > 0 {return formats[0], true}

	return {}, false
}
vulkan_choose_present_mode :: proc(modes: []vk.PresentModeKHR) -> vk.PresentModeKHR {
	// Temporary A/B frame-time override; env wins over settings.
	if env := os.get_env_alloc("BF_GPU_PRESENT_MODE", context.temp_allocator); len(env) > 0 {
		switch env {
		case "immediate": return .IMMEDIATE
		case "mailbox":   return .MAILBOX
		case "fifo":      return .FIFO
		}
	}
	// Settings preference, then mailbox -> immediate -> FIFO fallback.
	switch BF_GPU_STATE.module.settings.vsync {
	case .Off:
		for mode in modes {
			if mode == .IMMEDIATE {return .IMMEDIATE}
		}
	case .Mailbox:
		for mode in modes {
			if mode == .MAILBOX {return .MAILBOX}
		}
	case .Fifo:
		for mode in modes {
			if mode == .FIFO {return .FIFO}
		}
	}
	for mode in modes {
		if mode == .MAILBOX {return .MAILBOX}
	}
	for mode in modes {
		if mode == .IMMEDIATE {return .IMMEDIATE}
	}
	return .FIFO
}
vulkan_choose_swapchain_extent :: proc(
	capabilities: vk.SurfaceCapabilitiesKHR,
	width, height: u32,
) -> vk.Extent2D {
	min_w := max(capabilities.minImageExtent.width, 1)
	min_h := max(capabilities.minImageExtent.height, 1)
	max_w := max(capabilities.maxImageExtent.width, min_w)
	max_h := max(capabilities.maxImageExtent.height, min_h)

	// A caller-supplied size wins over capabilities.currentExtent: the surface
	// can already report a newer size than the frame's UI snapshot during a live
	// resize, and the swapchain must match the frame the UI laid out.
	extent: vk.Extent2D
	if width > 0 && height > 0 {
		extent = vk.Extent2D {
			width  = clamp(width, min_w, max_w),
			height = clamp(height, min_h, max_h),
		}
	} else if capabilities.currentExtent.width != 0xFFFFFFFF {
		extent = capabilities.currentExtent
	}
	// Minimised windows report a 0x0 current extent; vkCreateSwapchainKHR
	// rejects that (VUID 01689) and every subsequent frame fails to recreate.
	if extent.width == 0 || extent.height == 0 {
		extent = vk.Extent2D{width = min_w, height = min_h}
	}
	return extent
}
vulkan_create_swapchain :: proc() -> bool {
	device := BF_GPU_STATE.vulkan.physical_device
	capabilities, ok := vulkan_query_surface_capabilities(device, BF_GPU_STATE.vulkan.surface)
	if !ok do return false
	formats, ok2 := vulkan_query_surface_formats(device, BF_GPU_STATE.vulkan.surface)
	if !ok2 do return false
	defer delete(formats)
	present_modes, ok3 := vulkan_query_present_modes(device, BF_GPU_STATE.vulkan.surface)
	if !ok3 do return false
	defer delete(present_modes)
	surface_format, ok4 := vulkan_choose_surface_format(formats)
	if !ok4 {
		log.error("[BF_GPU/Vulkan] Failed to choose surface format")
		return false
	}
	present_mode := vulkan_choose_present_mode(present_modes)
	window := window_get_handle()
	extent := vulkan_choose_swapchain_extent(capabilities, window.width, window.height)
	image_count := capabilities.minImageCount + 1

	if capabilities.maxImageCount > 0 && image_count > capabilities.maxImageCount {
		image_count = capabilities.maxImageCount}

	if BF_GPU_STATE.vulkan.swapchain.image_layouts != nil {
		delete(BF_GPU_STATE.vulkan.swapchain.image_layouts)
	}
	BF_GPU_STATE.vulkan.swapchain.image_layouts = make([]vk.ImageLayout, image_count)

	for i in 0 ..< image_count {
		BF_GPU_STATE.vulkan.swapchain.image_layouts[i] = .UNDEFINED
	}

	queue_indices := [2]u32{BF_GPU_STATE.vulkan.queues.graphics, BF_GPU_STATE.vulkan.queues.present}

	create_info := vk.SwapchainCreateInfoKHR {
		sType            = .SWAPCHAIN_CREATE_INFO_KHR,
		surface          = BF_GPU_STATE.vulkan.surface,
		minImageCount    = image_count,
		imageFormat      = surface_format.format,
		imageColorSpace  = surface_format.colorSpace,
		imageExtent      = extent,
		imageArrayLayers = 1,
		// Capture harness needs TRANSFER_SRC for image -> buffer readback.
		imageUsage       = {.COLOR_ATTACHMENT, .TRANSFER_SRC, .TRANSFER_DST},
		preTransform     = capabilities.currentTransform,
		compositeAlpha   = {.OPAQUE},
		presentMode      = present_mode,
		clipped          = true,
		oldSwapchain     = {},
	}

	if BF_GPU_STATE.vulkan.queues.graphics != BF_GPU_STATE.vulkan.queues.present {
		create_info.imageSharingMode = .CONCURRENT
		create_info.queueFamilyIndexCount = 2
		create_info.pQueueFamilyIndices = &queue_indices[0]
	} else {
		create_info.imageSharingMode = .EXCLUSIVE
	}

	// Vendor loader can return NULL right after CreateInstance; reloading with
	// the stable instance is a safe idempotent var-set.
	if cast(rawptr)vk.CreateSwapchainKHR == nil {
		vk.load_proc_addresses_instance(BF_GPU_STATE.vulkan.instance)
	}

	result := vk.CreateSwapchainKHR(
		BF_GPU_STATE.vulkan.device,
		&create_info,
		nil,
		&BF_GPU_STATE.vulkan.swapchain.handle,
	)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vkCreateSwapchainKHR failed: %v", result)
		return false
	}

	BF_GPU_STATE.vulkan.swapchain.format = surface_format.format
	BF_GPU_STATE.vulkan.swapchain.extent = extent

	result = vk.GetSwapchainImagesKHR(
		BF_GPU_STATE.vulkan.device,
		BF_GPU_STATE.vulkan.swapchain.handle,
		&image_count,
		nil,
	)
	if result != .SUCCESS || image_count == 0 {
		log.errorf("[BF_GPU/Vulkan] vkGetSwapchainImagesKHR failed: %v", result)
		vulkan_destroy_swapchain()
		return false
	}
	BF_GPU_STATE.vulkan.swapchain.images = make([]vk.Image, image_count)
	result = vk.GetSwapchainImagesKHR(
		BF_GPU_STATE.vulkan.device,
		BF_GPU_STATE.vulkan.swapchain.handle,
		&image_count,
		raw_data(BF_GPU_STATE.vulkan.swapchain.images),
	)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vkGetSwapchainImagesKHR failed: %v", result)
		delete(BF_GPU_STATE.vulkan.swapchain.images)
		BF_GPU_STATE.vulkan.swapchain.images = nil
		vk.DestroySwapchainKHR(BF_GPU_STATE.vulkan.device, BF_GPU_STATE.vulkan.swapchain.handle, nil)
		BF_GPU_STATE.vulkan.swapchain.handle = {}
		return false
	}

	BF_GPU_STATE.vulkan.swapchain.image_count = image_count

	log.infof(
		"[BF_GPU/Vulkan] Swapchain created: %dx%d, images=%d, presentMode=%v, available=%v",
		extent.width,
		extent.height,
		image_count,
		present_mode,
		present_modes,
	)

	// Keep renderer viewport in lockstep with live swapchain extent.
	renderer_set_viewport(f32(extent.width), f32(extent.height))

	return true
}
vulkan_create_swapchain_image_views :: proc() -> bool {
	swapchain := &BF_GPU_STATE.vulkan.swapchain
	swapchain.image_views = make([]vk.ImageView, swapchain.image_count)

	for i in 0 ..< swapchain.image_count {
		create_info := vk.ImageViewCreateInfo {
			sType = .IMAGE_VIEW_CREATE_INFO,
			image = swapchain.images[i],
			viewType = .D2,
			format = swapchain.format,
			components = vk.ComponentMapping {
				r = .IDENTITY,
				g = .IDENTITY,
				b = .IDENTITY,
				a = .IDENTITY,
			},
			subresourceRange = vk.ImageSubresourceRange {
				aspectMask = {.COLOR},
				baseMipLevel = 0,
				levelCount = 1,
				baseArrayLayer = 0,
				layerCount = 1,
			},
		}
		result := vk.CreateImageView(
			BF_GPU_STATE.vulkan.device,
			&create_info,
			nil,
			&swapchain.image_views[i],
		)
		if result != .SUCCESS {
			log.errorf("[BF_GPU/Vulkan] vkCreateImageView for swapchain image %d: %v", i, result)
			for j in 0 ..< i {
				vk.DestroyImageView(BF_GPU_STATE.vulkan.device, swapchain.image_views[j], nil)
			}
			delete(swapchain.image_views)
			swapchain.image_views = nil

			for semaphore in swapchain.render_finished {
				if semaphore != {} {
					vk.DestroySemaphore(BF_GPU_STATE.vulkan.device, semaphore, nil)
				}
			}
			delete(swapchain.render_finished)
			swapchain.render_finished = nil
			return false
		}
	}

	// Render-finished semaphores live and die with the swapchain.
	swapchain.render_finished = make([]vk.Semaphore, swapchain.image_count)
	semaphore_info := vk.SemaphoreCreateInfo {
		sType = .SEMAPHORE_CREATE_INFO,
	}
	for i in 0 ..< swapchain.image_count {
		result := vk.CreateSemaphore(
			BF_GPU_STATE.vulkan.device,
			&semaphore_info,
			nil,
			&swapchain.render_finished[i],
		)
		if result != .SUCCESS {
			log.errorf("[BF_GPU/Vulkan] render_finished semaphore %d creation failed: %v", i, result)
			for j in 0 ..< i {
				vk.DestroySemaphore(BF_GPU_STATE.vulkan.device, swapchain.render_finished[j], nil)
			}
			delete(swapchain.render_finished)
			swapchain.render_finished = nil
			return false
		}
	}
	return true
}
vulkan_destroy_swapchain :: proc() {
	swapchain := &BF_GPU_STATE.vulkan.swapchain
	for view in swapchain.image_views {
		if view != {} {
			vk.DestroyImageView(BF_GPU_STATE.vulkan.device, view, nil)
		}
	}
	delete(swapchain.image_views)
	swapchain.image_views = nil

	if BF_GPU_STATE.vulkan.device != nil {
		for semaphore in swapchain.render_finished {
			if semaphore != {} {
				vk.DestroySemaphore(BF_GPU_STATE.vulkan.device, semaphore, nil)
			}
		}
	}
	delete(swapchain.render_finished)
	swapchain.render_finished = nil

	delete(swapchain.images)
	swapchain.images = nil

	delete(swapchain.image_layouts)
	swapchain.image_layouts = nil

	if swapchain.handle != {} {
		vk.DestroySwapchainKHR(BF_GPU_STATE.vulkan.device, swapchain.handle, nil)
		swapchain.handle = {}
	}

	swapchain^ = {}
}
vulkan_acquire_next_image :: proc(frame: ^Vulkan_Frame) -> (u32, vk.Result) {
	image_index: u32
	// Visible windows block briefly for an image so the loop paces with the
	// presentation engine instead of spinning on skipped frames. Occluded or
	// hidden windows stay non-blocking: Windows WSI (DXGI) can stall on an
	// acquire timeout there, starving the asset loader.
	ACQUIRE_TIMEOUT_VISIBLE_NS :: u64(50_000_000)
	timeout := window_is_occluded() ? u64(0) : ACQUIRE_TIMEOUT_VISIBLE_NS
	result := vk.AcquireNextImageKHR(
		BF_GPU_STATE.vulkan.device,
		BF_GPU_STATE.vulkan.swapchain.handle,
		timeout,
		frame.image_available,
		{},
		&image_index,
	)
	return image_index, result
}

vulkan_find_queue_families :: proc(device: vk.PhysicalDevice) -> Vulkan_Queue_Family {
	result := Vulkan_Queue_Family{}
	count: u32

	vk.GetPhysicalDeviceQueueFamilyProperties2(device, &count, nil)
	properties := make([]vk.QueueFamilyProperties2, count)
	defer delete(properties)
	for &qp in properties do qp.sType = .QUEUE_FAMILY_PROPERTIES_2

	vk.GetPhysicalDeviceQueueFamilyProperties2(device, &count, raw_data(properties))

	// First pass: dedicated non-graphics compute/transfer families.
	for props2, i in properties {
		props := props2.queueFamilyProperties
		family := u32(i)

		has_graphics := .GRAPHICS in props.queueFlags
		has_compute := .COMPUTE in props.queueFlags
		has_transfer := .TRANSFER in props.queueFlags

		if has_transfer && !has_graphics && !has_compute {
			result.transfer = family
			result.has_transfer = true
		}
		if has_compute && !has_graphics {
			result.compute = family
			result.has_compute = true
		}
	}

	// Second pass: graphics + present + missing compute/transfer, falling back
	// to graphics rather than rejecting the device.
	for props2, i in properties {
		props := props2.queueFamilyProperties
		family := u32(i)
		if .GRAPHICS in props.queueFlags {
			if !result.has_graphics {
				result.graphics = family
				result.has_graphics = true
				result.has_sparse_binding = .SPARSE_BINDING in props.queueFlags
			}
			if !result.has_compute {
				result.compute = family
				result.has_compute = true
			}
			if !result.has_transfer {
				result.transfer = family
				result.has_transfer = true
			}
		}
		if sdl.Vulkan_GetPresentationSupport(BF_GPU_STATE.vulkan.instance, device, family) {
			if !result.has_present {
				result.present = family
				result.has_present = true
			}
		}
	}

	// Third pass: prefer non-graphics compute/transfer so work lands on a less-loaded queue.
	for props2, i in properties {
		props := props2.queueFamilyProperties
		family := u32(i)
		if .COMPUTE in props.queueFlags && family != result.graphics {
			if result.compute == result.graphics {
				result.compute = family
				result.has_compute = true
			}
		}
		if .TRANSFER in props.queueFlags && family != result.graphics {
			if result.transfer == result.graphics {
				result.transfer = family
				result.has_transfer = true
			}
		}
	}
	return result
}

vulkan_create_device :: proc() -> bool {
	queues := BF_GPU_STATE.vulkan.queues
	priority: f32 = 1.0
	queue_infos: [dynamic]vk.DeviceQueueCreateInfo

	vulkan_append_unique_queue_family(&queue_infos, queues.graphics, &priority)
	vulkan_append_unique_queue_family(&queue_infos, queues.compute, &priority)
	vulkan_append_unique_queue_family(&queue_infos, queues.transfer, &priority)
	vulkan_append_unique_queue_family(&queue_infos, queues.present, &priority)

	// Required extensions enabled unconditionally; optional only when exposed.
	extensions := vulkan_device_extension_properties(BF_GPU_STATE.vulkan.physical_device)
	defer delete(extensions)
	// Descriptor-buffer is opt-in; only enable the extension when the backend is
	// actually selected so unused legacy extensions stay off the device.
	descriptor_buffer_opt_in := false
	if BF_GPU_STATE.vulkan.descriptor_buffer_available {
		env := os.get_env_alloc("BF_GPU_DESCRIPTOR_BUFFER", context.temp_allocator)
		descriptor_buffer_opt_in = descriptor_backend_select(
			true,
			BF_GPU_STATE.vulkan.profile.prefer_descriptor_buffer,
			string(env),
		) == .Buffer
	}
	enabled_extensions: [dynamic]cstring
	defer delete(enabled_extensions)
	for extension in BF_GPU_REQUIRED_DEVICE_EXTENSIONS {
		append(&enabled_extensions, extension)
	}
	for extension in BF_GPU_OPTIONAL_DEVICE_EXTENSIONS {
		if !device_extension_present(extensions, extension) do continue
		if string(extension) == "VK_EXT_descriptor_buffer" && !descriptor_buffer_opt_in {
			continue
		}
		if string(extension) == "VK_EXT_pageable_device_local_memory" && !device_extension_present(extensions, "VK_EXT_memory_priority") {
			// Pageable device-local memory depends on memory priority.
			continue
		}
		if string(extension) == "VK_EXT_graphics_pipeline_library" {
			// GPL requires its companion extension.
			if !device_extension_present(extensions, "VK_KHR_pipeline_library") {
				log.warn("[BF_GPU/Vulkan] VK_EXT_graphics_pipeline_library requires VK_KHR_pipeline_library; skipping")
				continue
			}
			append(&enabled_extensions, "VK_KHR_pipeline_library")
		}
		append(&enabled_extensions, extension)
	}

	if BF_GPU_STATE.vulkan.ray_tracing_available {
		append(&enabled_extensions, "VK_KHR_deferred_host_operations")
		append(&enabled_extensions, "VK_KHR_acceleration_structure")
		append(&enabled_extensions, "VK_KHR_ray_query")
	}

	// robustness2 bounds bad streamed accesses to zero instead of crashing the
	// device; only requested when the driver reports the feature. Prefer the
	// promoted KHR extension name when both are exposed.
	robustness2_khr := device_extension_present(extensions, "VK_KHR_robustness2")
	robustness2_ext := device_extension_present(extensions, "VK_EXT_robustness2")
	robustness2_support := vk.PhysicalDeviceRobustness2FeaturesKHR {
		sType = .PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_KHR,
	}
	robustness2_enabled := false
	if robustness2_khr || robustness2_ext {
		robustness2_query := vk.PhysicalDeviceFeatures2 {
			sType = .PHYSICAL_DEVICE_FEATURES_2,
			pNext = &robustness2_support,
		}
		vk.GetPhysicalDeviceFeatures2(BF_GPU_STATE.vulkan.physical_device, &robustness2_query)
		robustness2_enabled = robustness2_support.robustBufferAccess2 == true
		if robustness2_enabled {
			append(&enabled_extensions, "VK_KHR_robustness2" if robustness2_khr else "VK_EXT_robustness2")
		}
	}

	// Aftermath is opt-in and only configures devices that expose the NV
	// diagnostics extensions/feature; otherwise the engine runs unchanged.
	aftermath_diag_enabled := false
	aftermath_checkpoints_enabled := false
	if vulkan_aftermath_active() {
		if device_extension_present(extensions, "VK_NV_device_diagnostics_config") {
			diag_features := vk.PhysicalDeviceDiagnosticsConfigFeaturesNV {
				sType = .PHYSICAL_DEVICE_DIAGNOSTICS_CONFIG_FEATURES_NV,
			}
			diag_query := vk.PhysicalDeviceFeatures2 {
				sType = .PHYSICAL_DEVICE_FEATURES_2,
				pNext = &diag_features,
			}
			vk.GetPhysicalDeviceFeatures2(BF_GPU_STATE.vulkan.physical_device, &diag_query)
			if diag_features.diagnosticsConfig == true {
				aftermath_diag_enabled = true
				append(&enabled_extensions, "VK_NV_device_diagnostics_config")
				if device_extension_present(extensions, "VK_NV_device_diagnostic_checkpoints") {
					aftermath_checkpoints_enabled = true
					append(&enabled_extensions, "VK_NV_device_diagnostic_checkpoints")
				}
			} else {
				log.warn("[BF_GPU/Aftermath] VK_NV_device_diagnostics_config feature unavailable")
			}
		} else {
			log.warn("[BF_GPU/Aftermath] VK_NV_device_diagnostics_config extension unavailable")
		}
	}

	features13 := vk.PhysicalDeviceVulkan13Features {
		sType                        = .PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
		dynamicRendering             = true,
		synchronization2             = true,
		subgroupSizeControl           = b32(BF_GPU_STATE.vulkan.subgroup_size_control_available),
		computeFullSubgroups          = b32(BF_GPU_STATE.vulkan.compute_full_subgroups_available),
		inlineUniformBlock            = b32(BF_GPU_STATE.vulkan.inline_uniform_block_available),
		privateData                   = b32(BF_GPU_STATE.vulkan.private_data_available),
		pipelineCreationCacheControl  = b32(BF_GPU_STATE.vulkan.pipeline_creation_cache_control_available),
		shaderDemoteToHelperInvocation = b32(BF_GPU_STATE.vulkan.shader_demote_to_helper_invocation_available),
		shaderTerminateInvocation     = b32(BF_GPU_STATE.vulkan.shader_terminate_invocation_available),
		maintenance4                  = b32(BF_GPU_STATE.vulkan.maintenance_4_available),
	}

	features12 := vk.PhysicalDeviceVulkan12Features {
		sType                                    = .PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		bufferDeviceAddress                      = true,
		descriptorIndexing                       = true,
		runtimeDescriptorArray                   = true,
		descriptorBindingPartiallyBound          = true,
		descriptorBindingVariableDescriptorCount = true,
		descriptorBindingSampledImageUpdateAfterBind = b32(
			BF_GPU_STATE.vulkan.descriptor_binding_sampled_image_update_after_bind_available,
		),
		drawIndirectCount                        = true,
		timelineSemaphore                        = b32(BF_GPU_STATE.vulkan.timeline_semaphore_available),
		hostQueryReset                           = b32(BF_GPU_STATE.vulkan.host_query_reset_available),
		scalarBlockLayout                        = b32(BF_GPU_STATE.vulkan.scalar_block_layout_available),
		storageBuffer8BitAccess                  = b32(BF_GPU_STATE.vulkan.storage_buffer_8bit_access_available),
		uniformAndStorageBuffer8BitAccess        = b32(BF_GPU_STATE.vulkan.uniform_and_storage_buffer_8bit_access_available),
		vulkanMemoryModel                        = b32(BF_GPU_STATE.vulkan.vulkan_memory_model_available),
		vulkanMemoryModelDeviceScope             = b32(BF_GPU_STATE.vulkan.vulkan_memory_model_device_scope_available),
		separateDepthStencilLayouts              = b32(BF_GPU_STATE.vulkan.separate_depth_stencil_layouts_available),
		shaderFloat16                            = b32(BF_GPU_STATE.vulkan.shader_float16_available),
		shaderInt8                               = b32(BF_GPU_STATE.vulkan.shader_int8_available),
		descriptorBindingUniformBufferUpdateAfterBind = b32(
			BF_GPU_STATE.vulkan.descriptor_binding_uniform_buffer_update_after_bind_available,
		),
		descriptorBindingStorageBufferUpdateAfterBind = b32(
			BF_GPU_STATE.vulkan.descriptor_binding_storage_buffer_update_after_bind_available,
		),
		descriptorBindingStorageImageUpdateAfterBind = b32(
			BF_GPU_STATE.vulkan.descriptor_binding_storage_image_update_after_bind_available,
		),
		descriptorBindingUpdateUnusedWhilePending   = b32(
			BF_GPU_STATE.vulkan.descriptor_binding_update_unused_while_pending_available,
		),
		shaderStorageBufferArrayNonUniformIndexing = b32(
			BF_GPU_STATE.vulkan.shader_storage_buffer_array_non_uniform_indexing_available,
		),
		shaderSampledImageArrayNonUniformIndexing = b32(
			BF_GPU_STATE.vulkan.shader_sampled_image_array_non_uniform_indexing_available,
		),
		shaderUniformBufferArrayNonUniformIndexing = b32(
			BF_GPU_STATE.vulkan.shader_uniform_buffer_array_non_uniform_indexing_available,
		),
		storagePushConstant8                       = b32(BF_GPU_STATE.vulkan.storage_push_constant_8_available),
	}
	features12.pNext = &features13

	// shaderDrawParameters makes gl_DrawID/gl_InstanceIndex well-defined for
	// indirect draws; 16-bit storage access matches shader declarations.
	features11 := vk.PhysicalDeviceVulkan11Features {
		sType                    = .PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
		shaderDrawParameters     = b32(BF_GPU_STATE.vulkan.shader_draw_parameters_available),
		storageBuffer16BitAccess = b32(BF_GPU_STATE.vulkan.storage_buffer_16bit_access_available),
		pNext                    = &features12,
	}

	// Pre-1.1 features via pEnabledFeatures; 1.2/1.3 structs chain via pNext.
	// Robust buffer access is opt-in: it adds bounds-check overhead on every
	// buffer access, and shaders already bounds-check streamed data. Set
	// BF_GPU_ROBUST=1 to force it on when debugging out-of-range reads.
	robust_ba := false
	if env := os.get_env_alloc("BF_GPU_ROBUST", context.temp_allocator); len(env) > 0 && env[0] != '0' {
		if BF_GPU_STATE.vulkan.robust_buffer_access_available do robust_ba = true
	}
	features_v10 := vk.PhysicalDeviceFeatures {
		robustBufferAccess                   = b32(robust_ba),
		fullDrawIndexUint32                   = true, // uint32 indices used by the renderer
		imageCubeArray                       = b32(BF_GPU_STATE.vulkan.image_cube_array_available),
		sparseBinding                        = b32(BF_GPU_STATE.vulkan.sparse_binding_available),
		sparseResidencyImage2D               = b32(BF_GPU_STATE.vulkan.sparse_residency_image_2d_available),
		sparseResidencyAliased               = b32(BF_GPU_STATE.vulkan.sparse_residency_aliased_available),
		independentBlend                     = b32(BF_GPU_STATE.vulkan.independent_blend_available),
		multiDrawIndirect                    = b32(BF_GPU_STATE.vulkan.multi_draw_indirect_available),
		drawIndirectFirstInstance            = b32(BF_GPU_STATE.vulkan.draw_indirect_first_instance_available),
		depthClamp                           = b32(BF_GPU_STATE.vulkan.depth_clamp_available),
		depthBiasClamp                       = b32(BF_GPU_STATE.vulkan.depth_bias_clamp_available),
		fillModeNonSolid                     = b32(BF_GPU_STATE.vulkan.fill_mode_non_solid_available),
		wideLines                            = b32(BF_GPU_STATE.vulkan.wide_lines_available),
		largePoints                          = b32(BF_GPU_STATE.vulkan.large_points_available),
		alphaToOne                           = b32(BF_GPU_STATE.vulkan.alpha_to_one_available),
		multiViewport                        = b32(BF_GPU_STATE.vulkan.multi_viewport_available),
		samplerAnisotropy                    = b32(BF_GPU_STATE.vulkan.sampler_anisotropy_available),
		textureCompressionETC2               = b32(BF_GPU_STATE.vulkan.texture_compression_etc2_available),
		textureCompressionASTC_LDR           = b32(BF_GPU_STATE.vulkan.texture_compression_astc_ldr_available),
		textureCompressionBC                 = b32(BF_GPU_STATE.vulkan.texture_compression_bc_available),
		occlusionQueryPrecise                = b32(BF_GPU_STATE.vulkan.occlusion_query_precise_available),
		pipelineStatisticsQuery              = b32(BF_GPU_STATE.vulkan.pipeline_statistics_query_available),
		vertexPipelineStoresAndAtomics       = b32(BF_GPU_STATE.vulkan.vertex_pipeline_stores_and_atomics_available),
		fragmentStoresAndAtomics             = b32(BF_GPU_STATE.vulkan.fragment_stores_and_atomics_available),
		shaderImageGatherExtended            = b32(BF_GPU_STATE.vulkan.shader_image_gather_extended_available),
		shaderStorageImageExtendedFormats    = b32(BF_GPU_STATE.vulkan.shader_storage_image_extended_formats_available),
		shaderStorageImageMultisample        = b32(BF_GPU_STATE.vulkan.shader_storage_image_multisample_available),
		shaderStorageImageReadWithoutFormat  = b32(BF_GPU_STATE.vulkan.shader_storage_image_read_without_format_available),
		shaderStorageImageWriteWithoutFormat = true, // standard for compute writes
		shaderInt16                          = b32(BF_GPU_STATE.vulkan.shader_int16_available),
		shaderInt64                          = b32(BF_GPU_STATE.vulkan.shader_int64_available),
		sampleRateShading                    = b32(BF_GPU_STATE.vulkan.sample_rate_shading_available),
		dualSrcBlend                         = b32(BF_GPU_STATE.vulkan.dual_src_blend_available),
		logicOp                              = b32(BF_GPU_STATE.vulkan.logic_op_available),
		variableMultisampleRate              = b32(BF_GPU_STATE.vulkan.variable_multisample_rate_available),
		inheritedQueries                     = b32(BF_GPU_STATE.vulkan.inherited_queries_available),
	}

	// Mesh-shader chain; task/mesh bits read back after CreateDevice.
	mesh_shader_features: vk.PhysicalDeviceMeshShaderFeaturesEXT
	mesh_shader_enabled := device_extension_present(extensions, "VK_EXT_mesh_shader")
	var_chain: rawptr = nil
	if mesh_shader_enabled {
		mesh_shader_features = vk.PhysicalDeviceMeshShaderFeaturesEXT {
			sType      = .PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
			taskShader = true,
			meshShader = true,
		}
		var_chain = &mesh_shader_features
	}

	accel_features := vk.PhysicalDeviceAccelerationStructureFeaturesKHR{}
	ray_query_features := vk.PhysicalDeviceRayQueryFeaturesKHR{}
	if BF_GPU_STATE.vulkan.ray_tracing_available {
		accel_features = vk.PhysicalDeviceAccelerationStructureFeaturesKHR {
			sType                 = .PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
			accelerationStructure = true,
		}
		accel_features.pNext = var_chain
		var_chain = &accel_features
		ray_query_features = vk.PhysicalDeviceRayQueryFeaturesKHR {
			sType    = .PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
			rayQuery = true,
		}
		ray_query_features.pNext = var_chain
		var_chain = &ray_query_features
	}

	// Descriptor-buffer chain only when enabled, plain feature only.
	descriptor_buffer_features: vk.PhysicalDeviceDescriptorBufferFeaturesEXT
	descriptor_buffer_enabled := descriptor_buffer_opt_in
	if descriptor_buffer_enabled {
		descriptor_buffer_features = vk.PhysicalDeviceDescriptorBufferFeaturesEXT {
			sType            = .PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
			descriptorBuffer = b32(BF_GPU_STATE.vulkan.descriptor_buffer_available),
		}
		descriptor_buffer_features.pNext = var_chain
		var_chain = &descriptor_buffer_features
	}
	// Robustness2 feature chain, prepended when enabled. nullDescriptor does not
	// depend on core robustBufferAccess, so it stays available in the default path.
	robustness2_features: vk.PhysicalDeviceRobustness2FeaturesKHR
	if robustness2_enabled {
		robustness2_features = vk.PhysicalDeviceRobustness2FeaturesKHR {
			sType               = .PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_KHR,
			robustBufferAccess2 = b32(robust_ba),
			robustImageAccess2  = true,
			nullDescriptor      = true,
		}
		robustness2_features.pNext = var_chain
		var_chain = &robustness2_features
	}
	// Memory priority / pageable device-local memory chain when queried available.
	memory_priority_enabled := BF_GPU_STATE.vulkan.memory_priority_available &&
		device_extension_present(extensions, "VK_EXT_memory_priority")
	pageable_enabled := BF_GPU_STATE.vulkan.pageable_device_local_memory_available &&
		memory_priority_enabled &&
		device_extension_present(extensions, "VK_EXT_pageable_device_local_memory")
	memory_priority_features: vk.PhysicalDeviceMemoryPriorityFeaturesEXT
	if memory_priority_enabled {
		memory_priority_features = vk.PhysicalDeviceMemoryPriorityFeaturesEXT {
			sType          = .PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT,
			memoryPriority = true,
		}
		memory_priority_features.pNext = var_chain
		var_chain = &memory_priority_features
	}
	pageable_features: vk.PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT
	if pageable_enabled {
		pageable_features = vk.PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT {
			sType                   = .PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT,
			pageableDeviceLocalMemory = true,
		}
		pageable_features.pNext = var_chain
		var_chain = &pageable_features
	}
	aftermath_diag_config: vk.DeviceDiagnosticsConfigCreateInfoNV
	if aftermath_diag_enabled {
		aftermath_diag_config = vk.DeviceDiagnosticsConfigCreateInfoNV {
			sType = .DEVICE_DIAGNOSTICS_CONFIG_CREATE_INFO_NV,
			flags = {
				.ENABLE_SHADER_DEBUG_INFO,
				.ENABLE_RESOURCE_TRACKING,
				.ENABLE_AUTOMATIC_CHECKPOINTS,
				.ENABLE_SHADER_ERROR_REPORTING,
			},
		}
		aftermath_diag_config.pNext = var_chain
		var_chain = &aftermath_diag_config
	}
	features13.pNext = var_chain

	create_info := vk.DeviceCreateInfo {
		sType                   = .DEVICE_CREATE_INFO,
		queueCreateInfoCount    = u32(len(queue_infos)),
		pQueueCreateInfos       = raw_data(queue_infos),
		enabledExtensionCount   = u32(len(enabled_extensions)),
		ppEnabledExtensionNames = raw_data(enabled_extensions) if len(enabled_extensions) > 0 else nil,
		pEnabledFeatures        = &features_v10,
		pNext                   = &features11,
	}

	result := vk.CreateDevice(
		BF_GPU_STATE.vulkan.physical_device,
		&create_info,
		nil,
		&BF_GPU_STATE.vulkan.device,
	)
	if result != .SUCCESS {
		log.error("[BF_GPU/Vulkan] vkCreateDevice failed: %v", result)
		return false
	}
	if robustness2_enabled {
		log.infof(
			"[BF_GPU/Vulkan] VK_%s_robustness2 enabled (robustBufferAccess2=%v, robustImageAccess2, nullDescriptor)",
			"KHR" if robustness2_khr else "EXT",
			robust_ba,
		)
	}
	if BF_GPU_STATE.vulkan.ray_tracing_available {
		log.info("[BF_GPU/Vulkan] VK_KHR_acceleration_structure + VK_KHR_ray_query enabled")
	}
	if memory_priority_enabled {
		log.infof("[BF_GPU/Vulkan] VK_EXT_memory_priority enabled (pageable=%v)", pageable_enabled)
	}

	vk.load_proc_addresses_device(BF_GPU_STATE.vulkan.device)
	vulkan_aftermath_on_device_created(aftermath_diag_enabled, aftermath_checkpoints_enabled)
	BF_GPU_STATE.vulkan.memory_budget_available = device_extension_present(extensions, "VK_EXT_memory_budget")
	vk.GetDeviceQueue(BF_GPU_STATE.vulkan.device, queues.graphics, 0, &BF_GPU_STATE.vulkan.graphics_queue)
	vk.GetDeviceQueue(BF_GPU_STATE.vulkan.device, queues.compute, 0, &BF_GPU_STATE.vulkan.compute_queue)
	vk.GetDeviceQueue(BF_GPU_STATE.vulkan.device, queues.transfer, 0, &BF_GPU_STATE.vulkan.transfer_queue)
	vk.GetDeviceQueue(BF_GPU_STATE.vulkan.device, queues.present, 0, &BF_GPU_STATE.vulkan.present_queue)

	// Extension presence is not enough: driver must report taskShader/meshShader.
	BF_GPU_STATE.vulkan.mesh_shader_supported = mesh_shader_enabled && mesh_shader_features.taskShader == true && mesh_shader_features.meshShader == true

	log.infof(
		"[BF_GPU/Vulkan] Device queues: graphics=%d compute=%d transfer=%d present=%d meshShaders=%v",
		queues.graphics,
		queues.compute,
		queues.transfer,
		queues.present,
		BF_GPU_STATE.vulkan.mesh_shader_supported,
	)
	if BF_GPU_STATE.vulkan.physical_device != nil {
		props := vulkan_get_physical_device_properties(BF_GPU_STATE.vulkan.physical_device)
		log.infof("[BF_GPU/Vulkan] Device: %s (api %d.%d.%d)", cstring(&props.deviceName[0]),
			props.apiVersion >> 22, (props.apiVersion >> 12) & 0x3FF, props.apiVersion & 0xFFF)
		driver_props := vk.PhysicalDeviceDriverProperties {
			sType = .PHYSICAL_DEVICE_DRIVER_PROPERTIES,
		}
		props2 := vk.PhysicalDeviceProperties2 {
			sType = .PHYSICAL_DEVICE_PROPERTIES_2,
			pNext = &driver_props,
		}
		vk.GetPhysicalDeviceProperties2(BF_GPU_STATE.vulkan.physical_device, &props2)
		log.infof(
			"[BF_GPU/Vulkan] Device info: vendor=0x%04X device=0x%04X type=%v driverID=%v driver=%q version=%d timestampPeriod=%.3f maxSamplerAniso=%.1f perStageSampledImages=%d maxPushConstants=%d",
			props.vendorID, props.deviceID, props.deviceType, driver_props.driverID,
			cstring(&driver_props.driverName[0]), props.driverVersion,
			props.limits.timestampPeriod,
			props.limits.maxSamplerAnisotropy,
			props.limits.maxPerStageDescriptorSampledImages,
			props.limits.maxPushConstantsSize,
		)
	}

	// Core row is required; everything else is an optional accelerator.
	log.infof(
		"[BF_GPU/Vulkan] Tier: core=required perf[descriptorBuffer=%v multiDrawIndirect=%v subgroups=%v pipelineLibrary=%v memoryBudget=%v] geometry[meshShaders=%v fragmentShadingRate=%v] integrated=%v",
		BF_GPU_STATE.vulkan.descriptor_buffer_available,
		BF_GPU_STATE.vulkan.multi_draw_indirect_available,
		BF_GPU_STATE.vulkan.compute_full_subgroups_available || BF_GPU_STATE.vulkan.subgroup_size_control_available,
		device_extension_present(extensions, "VK_EXT_graphics_pipeline_library"),
		device_extension_present(extensions, "VK_EXT_memory_budget"),
		BF_GPU_STATE.vulkan.mesh_shader_supported,
		device_extension_present(extensions, "VK_KHR_fragment_shading_rate"),
		BF_GPU_STATE.vulkan.integrated_gpu,
	)
	return true
}

vulkan_append_unique_queue_family :: proc(
	infos: ^[dynamic]vk.DeviceQueueCreateInfo,
	family: u32,
	priority: ^f32,
) {
	for info in infos {if info.queueFamilyIndex == family do return}
	append(
		infos,
		vk.DeviceQueueCreateInfo {
			sType = .DEVICE_QUEUE_CREATE_INFO,
			queueFamilyIndex = family,
			queueCount = 1,
			pQueuePriorities = priority,
		},
	)
}

// Per-frame command pools + buffers; RESET_COMMAND_BUFFER allows in-place re-record.
vulkan_create_command_resources :: proc() -> bool {
	compute_family := BF_GPU_STATE.vulkan.queues.compute
	// Compute pools only when culling can run off the graphics queue.
	create_compute := BF_GPU_STATE.vulkan.async_compute_requested && vulkan_async_compute_supported()

	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		frame := &BF_GPU_STATE.vulkan.frames[i]
		pool_info := vk.CommandPoolCreateInfo {
			sType            = .COMMAND_POOL_CREATE_INFO,
			flags            = {.RESET_COMMAND_BUFFER},
			queueFamilyIndex = BF_GPU_STATE.vulkan.queues.graphics,
		}
		result := vk.CreateCommandPool(BF_GPU_STATE.vulkan.device, &pool_info, nil, &frame.command_pool)
		if result != .SUCCESS {
			log.errorf("[BF_GPU/Vulkan] vkCreateCommandPool failed for frame %d: %v", i, result)
			return false
		}
		allocate_info := vk.CommandBufferAllocateInfo {
			sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
			commandPool        = frame.command_pool,
			level              = .PRIMARY,
			commandBufferCount = 1,
		}
		result = vk.AllocateCommandBuffers(
			BF_GPU_STATE.vulkan.device,
			&allocate_info,
			&frame.command_buffer,
		)
		if result != .SUCCESS {
			log.errorf(
				"[BF_GPU/Vulkan] vkAllocateCommandBuffers failed for frame %d: %v",
				i,
				result,
			)
			return false
		}

		if create_compute {
			compute_pool_info := vk.CommandPoolCreateInfo {
				sType            = .COMMAND_POOL_CREATE_INFO,
				flags            = {.RESET_COMMAND_BUFFER},
				queueFamilyIndex = compute_family,
			}
			if vk.CreateCommandPool(
				BF_GPU_STATE.vulkan.device,
				&compute_pool_info,
				nil,
				&frame.compute_command_pool,
			) != .SUCCESS {
				log.warnf("[BF_GPU/Vulkan] compute command pool creation failed for frame %d; async compute culling disabled", i)
				vulkan_destroy_compute_command_resources()
				break
			}
			compute_alloc_info := vk.CommandBufferAllocateInfo {
				sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
				commandPool        = frame.compute_command_pool,
				level              = .PRIMARY,
				commandBufferCount = 1,
			}
			if vk.AllocateCommandBuffers(
				BF_GPU_STATE.vulkan.device,
				&compute_alloc_info,
				&frame.compute_command_buffer,
			) != .SUCCESS {
				log.warnf("[BF_GPU/Vulkan] compute command buffer allocation failed for frame %d; async compute culling disabled", i)
				vulkan_destroy_compute_command_resources()
				break
			}
		}
	}
	return true
}

// Releases every per-slot compute pool; zeroed handles are skipped.
@(private)
vulkan_destroy_compute_command_resources :: proc() {
	if BF_GPU_STATE.vulkan.device == nil do return
	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		frame := &BF_GPU_STATE.vulkan.frames[i]
		if frame.compute_command_pool != {} {
			vk.DestroyCommandPool(BF_GPU_STATE.vulkan.device, frame.compute_command_pool, nil)
		}
		frame.compute_command_pool = {}
		frame.compute_command_buffer = {}
	}
}

// Per-frame acquire semaphores (the only binary semaphores outside swapchain present).
vulkan_create_sync_objects :: proc() -> bool {
	semaphore_info := vk.SemaphoreCreateInfo {
		sType = .SEMAPHORE_CREATE_INFO,
	}

	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		frame := &BF_GPU_STATE.vulkan.frames[i]
		result := vk.CreateSemaphore(
			BF_GPU_STATE.vulkan.device,
			&semaphore_info,
			nil,
			&frame.image_available,
		)
		if result != .SUCCESS {
			log.errorf("[BF_GPU/Vulkan] image_available semaphore creation failed: %v", result)
			return false
		}
	}
	return vulkan_create_timeline_semaphores()
}

vulkan_create_allocator :: proc() -> bool {
	functions := vma.create_vulkan_functions()

	flags := vma.AllocatorCreateFlags{.BUFFER_DEVICE_ADDRESS}
	if BF_GPU_STATE.vulkan.memory_budget_available {
		flags |= {.EXT_MEMORY_BUDGET}
	}
	if BF_GPU_STATE.vulkan.memory_priority_available {
		flags |= {.EXT_MEMORY_PRIORITY}
	}
	create_info := vma.AllocatorCreateInfo {
		flags            = flags,
		instance         = BF_GPU_STATE.vulkan.instance,
		physicalDevice   = BF_GPU_STATE.vulkan.physical_device,
		device           = BF_GPU_STATE.vulkan.device,
		pVulkanFunctions = &functions,
		vulkanApiVersion = BF_GPU_VULKAN_API_VERSION,
	}
	result := vma.CreateAllocator(create_info, &BF_GPU_STATE.vulkan.allocator)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] VMA allocator creation failed: %v", result)
		return false
	}
	// Persistent upload ring; lives until allocator teardown.
	ring_slot_bytes := VULKAN_UPLOAD_RING_DEFAULT_SLOT_BYTES
	if v, ok := os.lookup_env_alloc("BF_GPU_UPLOAD_RING_MB", context.temp_allocator); ok {
		if mb, n := strconv.parse_int(v); n && mb > 0 {
			ring_slot_bytes = vk.DeviceSize(mb) * 1024 * 1024
		}
	}
	if !vulkan_upload_ring_init(ring_slot_bytes, MAX_FRAMES_IN_FLIGHT) {
		log.error("[BF_GPU/Vulkan] upload ring creation failed")
		return false
	}
	if !vulkan_param_scratch_init() {
		return false
	}
	// Dedicated staging pool for defrag; falls back to default pools.
	if !vulkan_staging_pool_init() {
		log.warn("[BF_GPU/Vulkan] staging VMA pools partial or unavailable; asset defragmentation disabled")
	}
	return true
}

vulkan_create_timeline_semaphore :: proc(initial_value: u64, out: ^vk.Semaphore) -> bool {
	type_info := vk.SemaphoreTypeCreateInfo {
		sType         = .SEMAPHORE_TYPE_CREATE_INFO,
		semaphoreType = .TIMELINE,
		initialValue  = initial_value,
	}
	create_info := vk.SemaphoreCreateInfo {
		sType = .SEMAPHORE_CREATE_INFO,
		pNext = &type_info,
	}
	result := vk.CreateSemaphore(BF_GPU_STATE.vulkan.device, &create_info, nil, out)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] Timeline semaphore creation failed: %v", result)
		return false
	}
	return true
}
vulkan_create_timeline_semaphores :: proc() -> bool {
	if !vulkan_create_timeline_semaphore(0, &BF_GPU_STATE.vulkan.graphics_timeline) do return false
	if !vulkan_create_timeline_semaphore(0, &BF_GPU_STATE.vulkan.compute_timeline) do return false
	if !vulkan_create_timeline_semaphore(0, &BF_GPU_STATE.vulkan.transfer_timeline) do return false
	return true
}

// GPU_Backend vtable declared in Renderer.odin; registered after vulkan_init.

@(private)
Vulkan_Buffer_Map :: map[Gpu_Buffer_Handle]^Vulkan_Buffer

@(private)
VULKAN_BUFFER_MAP: Vulkan_Buffer_Map

@(private)
VULKAN_BUFFER_NEXT_ID: u64 = 1 // 0 is reserved as the invalid handle

// Stores an already-allocated entry and returns its handle; map owns allocation.
@(private)
vulkan_register_buffer_entry :: proc(entry: ^Vulkan_Buffer) -> Gpu_Buffer_Handle {
	handle := Gpu_Buffer_Handle(VULKAN_BUFFER_NEXT_ID)
	VULKAN_BUFFER_NEXT_ID += 1
	VULKAN_BUFFER_MAP[handle] = entry
	return handle
}

@(private)
VULKAN_BACKEND: GPU_Backend = {
	name               = "Vulkan",
	compile_shader     = vulkan_backend_compile_shader,
	create_pipeline    = vulkan_backend_create_pipeline,
	create_buffer      = vulkan_backend_create_buffer,
	get_device_address = vulkan_backend_get_device_address,
	get_arena_offset   = vulkan_backend_get_arena_offset,
	upload_buffer      = vulkan_backend_upload_buffer,
	upload_buffer_immediate = vulkan_backend_upload_buffer_immediate,
	upload_image          = vulkan_backend_upload_image,
	begin_upload_batch    = vulkan_upload_batch_begin,
	flush_upload_batch    = vulkan_upload_batch_flush,
	record_frame       = vulkan_backend_record_frame,
	destroy_buffer     = vulkan_backend_destroy_buffer,
	destroy_pipeline   = vulkan_backend_destroy_pipeline,
	destroy_shader     = vulkan_backend_destroy_shader,
	create_image         = vulkan_backend_create_image,
	create_sparse_image  = vulkan_backend_create_sparse_image,
	create_image_view    = vulkan_backend_create_image_view,
	create_sampler       = vulkan_backend_create_sampler,
	destroy_image        = vulkan_backend_destroy_image,
	destroy_image_view   = vulkan_backend_destroy_image_view,
	destroy_sampler      = vulkan_backend_destroy_sampler,
	create_asset_buffer  = vulkan_backend_create_asset_buffer,
	flush_deferred_destructions = vulkan_backend_flush_deferred_destructions,
	completed_timeline         = vulkan_backend_completed_timeline,
	timeline_snapshot          = vulkan_backend_timeline_snapshot,
	last_error               = vulkan_backend_last_error,
}

// Renderer never imports Vulkan, so failures record in a fixed-size buffer
// (error path must not allocate) and read back through GPU_Backend.last_error.

@(private)
VULKAN_LAST_ERROR: [256]u8

@(private)
VULKAN_LAST_ERROR_LEN: int = 0


vulkan_set_last_error :: proc(message: string) {
	n := min(len(message), len(VULKAN_LAST_ERROR))
	for i in 0..<n do VULKAN_LAST_ERROR[i] = message[i]
	VULKAN_LAST_ERROR_LEN = n
}


vulkan_clear_last_error :: proc() {
	VULKAN_LAST_ERROR_LEN = 0
}


vulkan_backend_last_error :: proc() -> string {
	return string(VULKAN_LAST_ERROR[:VULKAN_LAST_ERROR_LEN])
}

vulkan_register_backend :: proc() {
	register_gpu_backend(&VULKAN_BACKEND)
}

vulkan_unregister_backend :: proc() {
	unregister_gpu_backend()
}


// Forwarders; implementations live in Vk_Shader.odin / Vk_Pipeline.odin.
vulkan_backend_compile_shader :: proc(path, stage: cstring) -> rawptr {
	return vulkan_backend_compile_shader_impl(path, stage)
}

vulkan_backend_create_pipeline :: proc(shader: rawptr, descriptor: rawptr) -> rawptr {
	return vulkan_backend_create_pipeline_impl(shader, descriptor)
}

vulkan_backend_destroy_shader :: proc(s: rawptr) {
	vulkan_backend_destroy_shader_impl(s)
}

vulkan_backend_destroy_pipeline :: proc(p: rawptr) {
	vulkan_backend_destroy_pipeline_impl(p)
}

vulkan_backend_create_buffer :: proc(kind: Gpu_Buffer_Kind, size: u64, stride: u32) -> Gpu_Buffer_Handle {
	if BF_GPU_STATE.vulkan.device == nil {
		log.error("[BF_GPU/Vulkan] create_buffer called before Vulkan device creation")
		return Gpu_Buffer_Handle(0)
	}
	if msg := vulkan_validate_buffer_size(kind, size, stride); msg != "" {
		log.errorf("[BF_GPU/Vulkan] create_buffer rejected: %s", msg)
		return Gpu_Buffer_Handle(0)
	}
	if msg := vulkan_validate_buffer_alignment(size, stride); msg != "" {
		log.errorf("[BF_GPU/Vulkan] create_buffer rejected: %s", msg)
		return Gpu_Buffer_Handle(0)
	}
	// Persistent buffers are GPU-only storage buffers reachable via device address.
	usage := vk.BufferUsageFlags{.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS}
	vbuf, ok := vulkan_create_buffer(vk.DeviceSize(size), usage, .GPU_ONLY)
	if !ok {
		return Gpu_Buffer_Handle(0)
	}

	entry := new(Vulkan_Buffer)
	entry^ = vbuf
	handle := vulkan_register_buffer_entry(entry)

	_ = kind
	_ = stride
	return handle
}

vulkan_backend_get_device_address :: proc(handle: Gpu_Buffer_Handle) -> u64 {
	entry, ok := VULKAN_BUFFER_MAP[handle]
	if !ok || entry == nil do return 0
	if entry.arena != nil {
		return u64(entry.arena.device_address) + u64(entry.arena_offset)
	}
	return u64(entry.device_address)
}

// vulkan_backend_get_arena_offset returns the byte offset of an arena-routed
// handle inside its backing buffer, or max(u64) when the handle is a per-asset
// allocation (no shared arena to bind as an index source).
vulkan_backend_get_arena_offset :: proc(handle: Gpu_Buffer_Handle) -> u64 {
	entry, ok := VULKAN_BUFFER_MAP[handle]
	if !ok || entry == nil do return ~u64(0)
	if entry.arena == nil do return ~u64(0)
	return u64(entry.arena_offset)
}

// Single place asset buffer usages meet vk.BufferUsageFlags.
@(private)
gpu_buffer_usage_to_vk :: proc(usage: Gpu_Buffer_Usage) -> vk.BufferUsageFlags {
	flags: vk.BufferUsageFlags
	if .Vertex_Buffer          in usage do flags += {.VERTEX_BUFFER}
	if .Index_Buffer           in usage do flags += {.INDEX_BUFFER}
	if .Storage_Buffer         in usage do flags += {.STORAGE_BUFFER}
	if .Uniform_Buffer         in usage do flags += {.UNIFORM_BUFFER}
	if .Shader_Device_Address  in usage do flags += {.SHADER_DEVICE_ADDRESS}
	if .Transfer_Src           in usage do flags += {.TRANSFER_SRC}
	if .Transfer_Dst           in usage do flags += {.TRANSFER_DST}
	return flags
}

// Arena-routed payloads suballocate from the matching GPU_Arena; other sets get
// a per-asset GPU_ONLY allocation.
vulkan_backend_create_asset_buffer :: proc(
	usage: Gpu_Buffer_Usage,
	size: u64,
	stride: u32,
) -> Gpu_Buffer_Handle {
	if BF_GPU_STATE.vulkan.device == nil {
		log.error("[BF_GPU/Vulkan] create_asset_buffer called before Vulkan device creation")
		return Gpu_Buffer_Handle(0)
	}
	if size == 0 {
		log.error("[BF_GPU/Vulkan] create_asset_buffer: zero size")
		return Gpu_Buffer_Handle(0)
	}

	// .Other means this usage set has no arena route.
	class := gpu_resource_class_from_usage(usage)
	arena: ^GPU_Arena
	if class != .Other {
		arena = gpu_arena_ensure(class)
	}
	if arena != nil {
		// std430 buffer_reference base alignment is 16; uniform pools need 256.
		align: u64 = 16
		if .Uniform_Buffer in usage do align = 256
		offset, alloc_size, ok := gpu_arena_allocate(arena, size, align)
		// All index payloads must live in one bindable arena buffer: the pass
		// binds once and draws with absolute firstIndex. Grow instead of per-asset.
		if !ok && class == .Index {
			for _ in 0 ..< 4 {
				new_cap := max(arena.capacity * 2, arena.used + size)
				if !gpu_arena_grow(arena, new_cap) do break
				offset, alloc_size, ok = gpu_arena_allocate(arena, size, align)
				if ok do break
			}
		}
		if !ok {
			log.warnf(
				"[BF_GPU/Vulkan] arena %v exhausted for %d bytes; falling back to per-asset allocation",
				class, size,
			)
		} else {
			entry := new(Vulkan_Buffer)
			entry.buffer         = arena.buffer
			entry.allocation     = arena.allocation
			entry.size           = vk.DeviceSize(alloc_size)
			entry.device_address = arena.device_address
			entry.usage_flags    = usage
			entry.arena          = arena
			entry.arena_offset   = vk.DeviceSize(offset)
			entry.arena_size     = vk.DeviceSize(alloc_size)
			handle := vulkan_register_buffer_entry(entry)
			diag_record_asset_buffer_created_with_kind(
				diag_kind_from_usage(usage),
				BF_GPU_STATE.module.frame_ctx.frame_idx,
			)
			_ = stride
			return handle
		}
	}

	vk_usage := gpu_buffer_usage_to_vk(usage)
	if vk_usage == {} {
		log.error("[BF_GPU/Vulkan] create_asset_buffer: empty usage set")
		return Gpu_Buffer_Handle(0)
	}
	// Asset uploads always need Transfer_Dst.
	if .TRANSFER_DST not_in vk_usage do vk_usage += {.TRANSFER_DST}
	vbuf, ok := vulkan_create_buffer(vk.DeviceSize(size), vk_usage, .GPU_ONLY, vulkan_uma_direct_uploads())
	if !ok {
		return Gpu_Buffer_Handle(0)
	}

	entry := new(Vulkan_Buffer)
	entry^ = vbuf
	entry.usage_flags = usage
	handle := vulkan_register_buffer_entry(entry)
	diag_record_asset_buffer_created_with_kind(
		diag_kind_from_usage(usage),
		BF_GPU_STATE.module.frame_ctx.frame_idx,
	)
	_ = stride
	return handle
}

vulkan_backend_upload_buffer :: proc(handle: Gpu_Buffer_Handle, data: rawptr, size: u64) -> bool {
	entry, ok := VULKAN_BUFFER_MAP[handle]
	if !ok || entry == nil || data == nil || size == 0 {
		return false
	}
	// Track against the pre-submit frame counter so the ring slot matches the frame.
	kind := entry.usage_flags != {} ? diag_kind_from_usage(entry.usage_flags) : .Unknown
	diag_record_upload_bandwidth_with_kind(kind, BF_GPU_STATE.module.frame_ctx.frame_idx, size)
	diag_record_upload_count_with_kind(kind, BF_GPU_STATE.module.frame_ctx.frame_idx)
	// UMA direct path: callers upload freshly created asset buffers, so no
	// in-flight submission references this range yet.
	if direct_ptr := vulkan_buffer_host_ptr(entry, 0, size); direct_ptr != nil {
		vulkan_uma_direct_write_note(size)
		mem.copy(direct_ptr, data, int(size))
		vulkan_buffer_host_flush(entry, 0, size)
		return true
	}
	// Fast path into the persistent upload ring; else transient staging.
	slot := u32(BF_GPU_STATE.vulkan.frame_index)
	src_buffer, src_offset, src_ptr, ring_ok := vulkan_upload_ring_alloc(slot, size, 4)
	if ring_ok {
		mem.copy(src_ptr, data, int(size))
	} else {
		trans_src: vk.Buffer
		trans_alloc: vma.Allocation
		trans_src, trans_alloc, ring_ok = vulkan_create_staging_buffer(data, size)
		if !ring_ok do return false
		defer vulkan_destroy_staging_buffer(trans_src, trans_alloc)
		src_buffer = trans_src
		src_offset = 0
	}

	frame := &BF_GPU_STATE.vulkan.frames[BF_GPU_STATE.vulkan.frame_index]
	if !vulkan_begin_command_buffer(frame.command_buffer) do return false
	defer {
		if !vulkan_end_command_buffer(frame.command_buffer) {
			log.error("[BF_GPU/Vulkan] upload_buffer: EndCommandBuffer failed")
		}
	}

	vulkan_record_buffer_upload(frame.command_buffer, src_buffer, entry, size, false, src_offset)
	return true
}

vulkan_backend_destroy_buffer :: proc(handle: Gpu_Buffer_Handle) {
	entry, ok := VULKAN_BUFFER_MAP[handle]
	if !ok || entry == nil do return
	if entry.arena != nil {
		// Suballocation: return (offset, size) to the arena; VkBuffer/VmaAllocation
		// live until gpu_arena_shutdown_all.
		gpu_arena_free(entry.arena, u64(entry.arena_offset), u64(entry.arena_size))
	} else if entry.buffer != {} && BF_GPU_STATE.vulkan.allocator != nil {
		vma.DestroyBuffer(BF_GPU_STATE.vulkan.allocator, entry.buffer, entry.allocation)
	}
	free(entry)
	delete_key(&VULKAN_BUFFER_MAP, handle)
}

// Dedicated one-shot command pool for asset payloads. Never share per-frame
// pools: loader uploads outside frame graph and must not reset in-flight pools.
ASSET_UPLOAD_POOL: vk.CommandPool
ASSET_UPLOAD_POOL_FAMILY: u32 = ~u32(0)

vulkan_asset_upload_pool :: proc() -> vk.CommandPool {
	if ASSET_UPLOAD_POOL != {} do return ASSET_UPLOAD_POOL
	family := BF_GPU_STATE.vulkan.queues.graphics
	info := vk.CommandPoolCreateInfo {
		sType            = .COMMAND_POOL_CREATE_INFO,
		flags            = {.TRANSIENT, .RESET_COMMAND_BUFFER},
		queueFamilyIndex = family,
	}
	if vk.CreateCommandPool(BF_GPU_STATE.vulkan.device, &info, nil, &ASSET_UPLOAD_POOL) != .SUCCESS {
		return {}
	}
	ASSET_UPLOAD_POOL_FAMILY = family
	return ASSET_UPLOAD_POOL
}

// Async uploads on the dedicated transfer queue. Resources are CONCURRENT over
// {graphics, transfer} so no ownership transfers and QUEUE_FAMILY_IGNORED
// barriers stay valid; transfer submit waits on last graphics value and
// graphics submit waits on transfer timeline, ordering next frame after uploads.

ASSET_TRANSFER_RING_COUNT :: 16

@(private)
ASSET_TRANSFER_READY: bool
@(private)
ASSET_TRANSFER_POOL: vk.CommandPool
@(private)
ASSET_TRANSFER_COMMANDS: [ASSET_TRANSFER_RING_COUNT]vk.CommandBuffer
@(private)
ASSET_TRANSFER_BUSY: [ASSET_TRANSFER_RING_COUNT]u64
@(private)
ASSET_TRANSFER_CURSOR: int

// Staging buffers of async uploads, fixed-size (no loader allocator) and freed
// once their timeline passes.
Pending_Staging :: struct {
	buffer:      vk.Buffer,
	allocation:  vma.Allocation,
	until:       u64,
	// on_graphics selects which timeline `until` refers to; counters differ.
	on_graphics: bool,
}

ASSET_STAGING_MAX :: 64

@(private)
PENDING_STAGING: [ASSET_STAGING_MAX]Pending_Staging
@(private)
PENDING_STAGING_COUNT: int

@(private)
vulkan_asset_transfer_counter :: proc() -> u64 {
	completed: u64
	if BF_GPU_STATE.vulkan.device == nil do return 0
	if BF_GPU_STATE.vulkan.transfer_timeline == cast(vk.Semaphore)0 do return 0
	if vk.GetSemaphoreCounterValue(
		BF_GPU_STATE.vulkan.device,
		BF_GPU_STATE.vulkan.transfer_timeline,
		&completed,
	) != .SUCCESS {
		return 0
	}
	return completed
}

@(private)
vulkan_collect_asset_staging :: proc() {
	if PENDING_STAGING_COUNT == 0 || BF_GPU_STATE.vulkan.device == nil do return
	transfer_completed := vulkan_asset_transfer_counter()
	graphics_completed := vulkan_graphics_timeline_counter()
	i := 0
	for i < PENDING_STAGING_COUNT {
		done: bool
		if PENDING_STAGING[i].on_graphics {
			done = PENDING_STAGING[i].until <= graphics_completed
		} else {
			done = PENDING_STAGING[i].until <= transfer_completed
		}
		if done {
			vulkan_destroy_staging_buffer(
				PENDING_STAGING[i].buffer,
				PENDING_STAGING[i].allocation,
			)
			PENDING_STAGING[i] = PENDING_STAGING[PENDING_STAGING_COUNT - 1]
			PENDING_STAGING_COUNT -= 1
		} else {
			i += 1
		}
	}
}

// Frees pending staging buffers; only valid after vkDeviceWaitIdle.
@(private)
vulkan_asset_staging_shutdown :: proc() {
	for i in 0 ..< PENDING_STAGING_COUNT {
		if BF_GPU_STATE.vulkan.allocator != nil {
			vulkan_destroy_staging_buffer(
				PENDING_STAGING[i].buffer,
				PENDING_STAGING[i].allocation,
			)
		}
		PENDING_STAGING[i] = {}
	}
	PENDING_STAGING_COUNT = 0
}

// Whether asset copies can run on the dedicated transfer queue.
@(private)
vulkan_asset_transfer_ready :: proc() -> bool {
	return BF_GPU_STATE.vulkan.dedicated_transfer_queue_available &&
	       BF_GPU_STATE.vulkan.transfer_queue != {} &&
	       BF_GPU_STATE.vulkan.transfer_timeline != cast(vk.Semaphore)0 &&
	       BF_GPU_STATE.vulkan.queues.transfer != BF_GPU_STATE.vulkan.queues.graphics
}

@(private)
vulkan_asset_transfer_ring_init :: proc() -> bool {
	if ASSET_TRANSFER_READY do return true
	if !vulkan_asset_transfer_ready() do return false

	pool_info := vk.CommandPoolCreateInfo {
		sType            = .COMMAND_POOL_CREATE_INFO,
		flags            = {.TRANSIENT, .RESET_COMMAND_BUFFER},
		queueFamilyIndex = BF_GPU_STATE.vulkan.queues.transfer,
	}
	if vk.CreateCommandPool(BF_GPU_STATE.vulkan.device, &pool_info, nil, &ASSET_TRANSFER_POOL) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] asset transfer command pool creation failed")
		return false
	}

	alloc_info := vk.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = ASSET_TRANSFER_POOL,
		level              = .PRIMARY,
		commandBufferCount = ASSET_TRANSFER_RING_COUNT,
	}
	if vk.AllocateCommandBuffers(
		BF_GPU_STATE.vulkan.device,
		&alloc_info,
		&ASSET_TRANSFER_COMMANDS[0],
	) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] asset transfer command buffers allocation failed")
		vk.DestroyCommandPool(BF_GPU_STATE.vulkan.device, ASSET_TRANSFER_POOL, nil)
		ASSET_TRANSFER_POOL = {}
		return false
	}

	for &busy in ASSET_TRANSFER_BUSY do busy = 0
	ASSET_TRANSFER_CURSOR = 0
	ASSET_TRANSFER_READY = true
	return true
}

// ok=false when no slot is free; use vulkan_asset_transfer_begin_wait to stay on transfer.
@(private)
vulkan_asset_transfer_begin :: proc() -> (cmd: vk.CommandBuffer, slot: int, ok: bool) {
	if !vulkan_asset_transfer_ring_init() do return {}, -1, false

	vulkan_collect_asset_staging()

	completed := vulkan_asset_transfer_counter()

	for i in 0 ..< ASSET_TRANSFER_RING_COUNT {
		idx := (ASSET_TRANSFER_CURSOR + i) % ASSET_TRANSFER_RING_COUNT
		if ASSET_TRANSFER_BUSY[idx] <= completed {
			if !vulkan_begin_command_buffer(ASSET_TRANSFER_COMMANDS[idx]) {
				return {}, -1, false
			}
			return ASSET_TRANSFER_COMMANDS[idx], idx, true
		}
	}
	return {}, -1, false
}

// Bounded wait for a transfer-ring slot before falling back to graphics.
// Reached only when the ring is saturated, so it should never block in practice.
TRANSFER_RING_WAIT_NS :: u64(10 * 1_000_000)

// Waits (bounded) for oldest in-flight transfer when ring is full, so a
// transfer-capable device never migrates to graphics on momentary saturation.
@(private)
vulkan_asset_transfer_begin_wait :: proc() -> (cmd: vk.CommandBuffer, slot: int, ok: bool) {
	if !vulkan_asset_transfer_ready() do return {}, -1, false

	cmd, slot, ok = vulkan_asset_transfer_begin()
	if ok do return

	oldest: u64
	for busy in ASSET_TRANSFER_BUSY {
		if busy == 0 do continue
		if oldest == 0 || busy < oldest do oldest = busy
	}
	if oldest == 0 do return {}, -1, false

	wait_values := [1]u64{oldest}
	wait_info := vk.SemaphoreWaitInfo {
		sType          = .SEMAPHORE_WAIT_INFO,
		semaphoreCount = 1,
		pSemaphores    = &BF_GPU_STATE.vulkan.transfer_timeline,
		pValues        = &wait_values[0],
	}
	_ = vk.WaitSemaphores(BF_GPU_STATE.vulkan.device, &wait_info, TRANSFER_RING_WAIT_NS)
	return vulkan_asset_transfer_begin()
}

@(private)
vulkan_asset_transfer_end :: proc(cmd: vk.CommandBuffer, slot: int) -> bool {
	if !vulkan_asset_transfer_ready() do return false
	if slot < 0 || slot >= ASSET_TRANSFER_RING_COUNT do return false
	if !vulkan_end_command_buffer(cmd) do return false
	if !vulkan_submit_transfer(cmd) do return false
	ASSET_TRANSFER_BUSY[slot] = BF_GPU_STATE.vulkan.transfer_timeline_value
	ASSET_TRANSFER_CURSOR = (slot + 1) % ASSET_TRANSFER_RING_COUNT
	return true
}

// Async uploads on the graphics queue (no transfer family): ordered after
// previous graphics + in-flight transfer/compute values, signal graphics
// timeline, release slots/staging once that timeline passes.

GRAPHICS_UPLOAD_RING_COUNT :: 16

@(private)
GRAPHICS_UPLOAD_READY: bool
@(private)
GRAPHICS_UPLOAD_POOL: vk.CommandPool
@(private)
GRAPHICS_UPLOAD_COMMANDS: [GRAPHICS_UPLOAD_RING_COUNT]vk.CommandBuffer
@(private)
GRAPHICS_UPLOAD_BUSY: [GRAPHICS_UPLOAD_RING_COUNT]u64
@(private)
GRAPHICS_UPLOAD_CURSOR: int

@(private)
vulkan_graphics_upload_ring_init :: proc() -> bool {
	if GRAPHICS_UPLOAD_READY do return true
	if BF_GPU_STATE.vulkan.device == nil do return false
	if BF_GPU_STATE.vulkan.graphics_queue == {} do return false
	if BF_GPU_STATE.vulkan.graphics_timeline == cast(vk.Semaphore)0 do return false

	pool_info := vk.CommandPoolCreateInfo {
		sType            = .COMMAND_POOL_CREATE_INFO,
		flags            = {.TRANSIENT, .RESET_COMMAND_BUFFER},
		queueFamilyIndex = BF_GPU_STATE.vulkan.queues.graphics,
	}
	if vk.CreateCommandPool(BF_GPU_STATE.vulkan.device, &pool_info, nil, &GRAPHICS_UPLOAD_POOL) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] graphics upload command pool creation failed")
		return false
	}
	alloc_info := vk.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = GRAPHICS_UPLOAD_POOL,
		level              = .PRIMARY,
		commandBufferCount = GRAPHICS_UPLOAD_RING_COUNT,
	}
	if vk.AllocateCommandBuffers(
		BF_GPU_STATE.vulkan.device,
		&alloc_info,
		&GRAPHICS_UPLOAD_COMMANDS[0],
	) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] graphics upload command buffers allocation failed")
		vk.DestroyCommandPool(BF_GPU_STATE.vulkan.device, GRAPHICS_UPLOAD_POOL, nil)
		GRAPHICS_UPLOAD_POOL = {}
		return false
	}
	for &busy in GRAPHICS_UPLOAD_BUSY do busy = 0
	GRAPHICS_UPLOAD_CURSOR = 0
	GRAPHICS_UPLOAD_READY = true
	return true
}

// Reserves a ring slot whose previous submission completed; else blocking fallback.
@(private)
vulkan_graphics_upload_begin :: proc() -> (cmd: vk.CommandBuffer, slot: int, ok: bool) {
	if !vulkan_graphics_upload_ring_init() do return {}, -1, false

	vulkan_collect_asset_staging()

	completed := vulkan_graphics_timeline_counter()
	for i in 0 ..< GRAPHICS_UPLOAD_RING_COUNT {
		idx := (GRAPHICS_UPLOAD_CURSOR + i) % GRAPHICS_UPLOAD_RING_COUNT
		if GRAPHICS_UPLOAD_BUSY[idx] <= completed {
			if !vulkan_begin_command_buffer(GRAPHICS_UPLOAD_COMMANDS[idx]) {
				return {}, -1, false
			}
			return GRAPHICS_UPLOAD_COMMANDS[idx], idx, true
		}
	}
	return {}, -1, false
}

@(private)
vulkan_graphics_upload_end :: proc(cmd: vk.CommandBuffer, slot: int) -> bool {
	if slot < 0 || slot >= GRAPHICS_UPLOAD_RING_COUNT do return false
	if !vulkan_end_command_buffer(cmd) do return false

	value := BF_GPU_STATE.vulkan.graphics_timeline_value + 1
	signal_semaphores := [1]vk.Semaphore{BF_GPU_STATE.vulkan.graphics_timeline}
	signal_values := [1]u64{value}

	// Waits are GPU-side only: order the copy without blocking the host.
	wait_semaphores: [3]vk.Semaphore
	wait_values: [3]u64
	wait_stages: [3]vk.PipelineStageFlags
	wait_count: u32
	if BF_GPU_STATE.vulkan.graphics_timeline_value > 0 {
		wait_semaphores[wait_count] = BF_GPU_STATE.vulkan.graphics_timeline
		wait_values[wait_count] = BF_GPU_STATE.vulkan.graphics_timeline_value
		wait_stages[wait_count] = {.ALL_COMMANDS}
		wait_count += 1
	}
	if BF_GPU_STATE.vulkan.transfer_timeline != cast(vk.Semaphore)0 &&
	   BF_GPU_STATE.vulkan.transfer_timeline_value > 0 &&
	   BF_GPU_STATE.vulkan.queues.transfer != BF_GPU_STATE.vulkan.queues.graphics {
		wait_semaphores[wait_count] = BF_GPU_STATE.vulkan.transfer_timeline
		wait_values[wait_count] = BF_GPU_STATE.vulkan.transfer_timeline_value
		wait_stages[wait_count] = {.ALL_COMMANDS}
		wait_count += 1
	}
	if BF_GPU_STATE.vulkan.compute_timeline != cast(vk.Semaphore)0 &&
	   BF_GPU_STATE.vulkan.compute_timeline_value > 0 &&
	   BF_GPU_STATE.vulkan.queues.compute != BF_GPU_STATE.vulkan.queues.graphics {
		wait_semaphores[wait_count] = BF_GPU_STATE.vulkan.compute_timeline
		wait_values[wait_count] = BF_GPU_STATE.vulkan.compute_timeline_value
		wait_stages[wait_count] = {.ALL_COMMANDS}
		wait_count += 1
	}

	timeline_info := vk.TimelineSemaphoreSubmitInfo {
		sType                     = .TIMELINE_SEMAPHORE_SUBMIT_INFO,
		waitSemaphoreValueCount   = wait_count,
		pWaitSemaphoreValues      = &wait_values[0] if wait_count > 0 else nil,
		signalSemaphoreValueCount = 1,
		pSignalSemaphoreValues    = &signal_values[0],
	}
	command_buffers := [1]vk.CommandBuffer{cmd}
	submit_info := vk.SubmitInfo {
		sType                = .SUBMIT_INFO,
		pNext                = &timeline_info,
		waitSemaphoreCount   = wait_count,
		pWaitSemaphores      = &wait_semaphores[0] if wait_count > 0 else nil,
		pWaitDstStageMask    = &wait_stages[0] if wait_count > 0 else nil,
		commandBufferCount   = 1,
		pCommandBuffers      = &command_buffers[0],
		signalSemaphoreCount = 1,
		pSignalSemaphores    = &signal_semaphores[0],
	}
	result := vk.QueueSubmit(BF_GPU_STATE.vulkan.graphics_queue, 1, &submit_info, {})
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] graphics upload QueueSubmit failed: %v", result)
		return false
	}
	BF_GPU_STATE.vulkan.graphics_timeline_value = value
	GRAPHICS_UPLOAD_BUSY[slot] = value
	GRAPHICS_UPLOAD_CURSOR = (slot + 1) % GRAPHICS_UPLOAD_RING_COUNT
	return true
}

// One asset-loader step records all staging copies into a single command buffer
// (opened lazily), preferring transfer queue over graphics ring.
@(private)
UPLOAD_BATCH_REQUESTED: bool

@(private)
UPLOAD_BATCH_ACTIVE: bool

@(private)
UPLOAD_BATCH_ON_TRANSFER: bool

@(private)
UPLOAD_BATCH_CMD: vk.CommandBuffer

@(private)
UPLOAD_BATCH_SLOT: int

@(private)
UPLOAD_BATCH_STAGING: [ASSET_STAGING_MAX]Pending_Staging

@(private)
UPLOAD_BATCH_STAGING_COUNT: int

// vulkan_upload_batch_begin starts a batch scope without touching the queue.
@(private)
vulkan_upload_batch_begin :: proc() -> bool {
	if BF_GPU_STATE.vulkan.device == nil do return false
	UPLOAD_BATCH_REQUESTED = true
	return true
}

// vulkan_upload_batch_ensure_open opens the shared recording buffer on demand.
@(private)
vulkan_upload_batch_ensure_open :: proc() -> bool {
	if UPLOAD_BATCH_ACTIVE do return true
	if !UPLOAD_BATCH_REQUESTED do return false

	if cmd, slot, ok := vulkan_asset_transfer_begin_wait(); ok {
		UPLOAD_BATCH_ON_TRANSFER = true
		UPLOAD_BATCH_CMD = cmd
		UPLOAD_BATCH_SLOT = slot
		UPLOAD_BATCH_STAGING_COUNT = 0
		UPLOAD_BATCH_ACTIVE = true
		return true
	}
	if cmd, slot, ok := vulkan_graphics_upload_begin(); ok {
		UPLOAD_BATCH_ON_TRANSFER = false
		UPLOAD_BATCH_CMD = cmd
		UPLOAD_BATCH_SLOT = slot
		UPLOAD_BATCH_STAGING_COUNT = 0
		UPLOAD_BATCH_ACTIVE = true
		return true
	}
	return false
}


@(private)
vulkan_upload_batch_add_staging :: proc(staging: vk.Buffer, allocation: vma.Allocation) -> bool {
	if !UPLOAD_BATCH_ACTIVE do return false
	if UPLOAD_BATCH_STAGING_COUNT >= ASSET_STAGING_MAX do return false
	UPLOAD_BATCH_STAGING[UPLOAD_BATCH_STAGING_COUNT] = Pending_Staging {
		buffer      = staging,
		allocation  = allocation,
		on_graphics = !UPLOAD_BATCH_ON_TRANSFER,
	}
	UPLOAD_BATCH_STAGING_COUNT += 1
	return true
}

// Submits shared buffer and retires staging against its timeline, or frees them
// if submit failed. Empty scope submits nothing.
@(private)
vulkan_upload_batch_flush :: proc() -> bool {
	UPLOAD_BATCH_REQUESTED = false
	if !UPLOAD_BATCH_ACTIVE do return true
	UPLOAD_BATCH_ACTIVE = false

	cmd := UPLOAD_BATCH_CMD
	slot := UPLOAD_BATCH_SLOT
	on_transfer := UPLOAD_BATCH_ON_TRANSFER
	UPLOAD_BATCH_CMD = {}
	UPLOAD_BATCH_SLOT = -1

	submitted: bool
	until: u64
	if on_transfer {
		submitted = vulkan_asset_transfer_end(cmd, slot)
		until = BF_GPU_STATE.vulkan.transfer_timeline_value
	} else {
		submitted = vulkan_graphics_upload_end(cmd, slot)
		until = BF_GPU_STATE.vulkan.graphics_timeline_value
	}

	for i in 0 ..< UPLOAD_BATCH_STAGING_COUNT {
		p := UPLOAD_BATCH_STAGING[i]
		if submitted {
			vulkan_asset_staging_defer(p.buffer, p.allocation, 0, until, !on_transfer)
		} else {
			vulkan_destroy_staging_buffer(p.buffer, p.allocation)
		}
	}
	UPLOAD_BATCH_STAGING_COUNT = 0
	return submitted
}

// Hands a staging buffer to the deferred-lifetime list; freed once the reading
// timeline passes `until` (defaults to transfer value; graphics passes explicit
// value and on_graphics).
@(private)
vulkan_asset_staging_defer :: proc(
	staging: vk.Buffer,
	allocation: vma.Allocation,
	size: u64,
	until: u64 = 0,
	on_graphics: bool = false,
) {
	_ = size
	vulkan_collect_asset_staging()
	if PENDING_STAGING_COUNT >= ASSET_STAGING_MAX {
		// Safety valve: block on oldest rather than leak while GPU may still read.
		oldest := PENDING_STAGING[0]
		wait_value := oldest.until
		sem: vk.Semaphore
		if oldest.on_graphics {
			sem = BF_GPU_STATE.vulkan.graphics_timeline
		} else {
			sem = BF_GPU_STATE.vulkan.transfer_timeline
		}
		wait_info := vk.SemaphoreWaitInfo {
			sType          = .SEMAPHORE_WAIT_INFO,
			semaphoreCount = 1,
			pSemaphores    = &sem,
			pValues        = &wait_value,
		}
		_ = vk.WaitSemaphores(BF_GPU_STATE.vulkan.device, &wait_info, ~u64(0))
		vulkan_collect_asset_staging()
	}
	if PENDING_STAGING_COUNT >= ASSET_STAGING_MAX {
		vulkan_destroy_staging_buffer(staging, allocation)
		return
	}
	value := until
	if value == 0 && !on_graphics {
		value = BF_GPU_STATE.vulkan.transfer_timeline_value
	}
	PENDING_STAGING[PENDING_STAGING_COUNT] = Pending_Staging {
		buffer      = staging,
		allocation  = allocation,
		until       = value,
		on_graphics = on_graphics,
	}
	PENDING_STAGING_COUNT += 1
}

// Staging -> destination copy plus availability barrier.
@(private)
vulkan_record_buffer_upload :: proc(
	cmd: vk.CommandBuffer,
	staging: vk.Buffer,
	entry: ^Vulkan_Buffer,
	size: u64,
	cross_queue: bool = false,
	src_offset: vk.DeviceSize = 0,
) {
	copy := vk.BufferCopy {
		srcOffset = src_offset,
		dstOffset = entry.arena != nil ? entry.arena_offset : vk.DeviceSize(0),
		size      = vk.DeviceSize(size),
	}
	vk.CmdCopyBuffer(cmd, staging, entry.buffer, 1, &copy)

	// Transfer-only family rejects compute/vertex/fragment stage masks in the
	// barrier; transfer timeline signal + graphics wait provide ordering. The
	// blocking path (same queue) still needs the explicit barrier.
	if cross_queue do return

	// Narrow barrier to the suballocation range so unrelated allocations are not
	// dragged into the dependency.
	barrier_offset := vk.DeviceSize(0)
	barrier_size := vk.DeviceSize(size)
	if entry.arena != nil {
		barrier_offset = entry.arena_offset
		barrier_size = entry.arena_size
	}
	barrier := vk.BufferMemoryBarrier2 {
		sType               = .BUFFER_MEMORY_BARRIER_2,
		srcStageMask        = {.COPY},
		srcAccessMask       = {.TRANSFER_WRITE},
		dstStageMask        = {.COMPUTE_SHADER, .VERTEX_SHADER, .FRAGMENT_SHADER},
		dstAccessMask       = {.SHADER_READ},
		srcQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		dstQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		buffer              = entry.buffer,
		offset              = barrier_offset,
		size                = barrier_size,
	}
	dep := vk.DependencyInfo {
		sType                    = .DEPENDENCY_INFO,
		bufferMemoryBarrierCount = 1,
		pBufferMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
}

// Packed mip chain copy and layout transitions. `first_level` skips resident
// levels (streaming sparse image uploads only mips above zero).
@(private)
vulkan_record_image_upload :: proc(
	cmd: vk.CommandBuffer,
	img: ^Vulkan_Image,
	staging: vk.Buffer,
	first_level: u32,
	levels: u32,
	layers: u32,
	cross_queue: bool = false,
) {
	if first_level >= levels do return
	barrier := vk.ImageMemoryBarrier2 {
		sType               = .IMAGE_MEMORY_BARRIER_2,
		srcStageMask        = {.TOP_OF_PIPE},
		srcAccessMask       = {},
		dstStageMask        = {.COPY},
		dstAccessMask       = {.TRANSFER_WRITE},
		oldLayout           = .UNDEFINED,
		newLayout           = .TRANSFER_DST_OPTIMAL,
		srcQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		dstQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		image               = img.image,
		subresourceRange    = {aspectMask = {.COLOR}, baseMipLevel = first_level, levelCount = levels - first_level, baseArrayLayer = 0, layerCount = layers},
	}
	dep := vk.DependencyInfo {
		sType                   = .DEPENDENCY_INFO,
		imageMemoryBarrierCount = 1,
		pImageMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)

	// Layer-major chain: each layer stores every level back to back; start at
	// `first_level` offset so skipped levels are not copied.
	per_layer: u64 = 0
	for level in 0 ..< levels {
		per_layer += u64(vulkan_image_mip_size(img.format, img.width, img.height, level))
	}
	for layer in 0 ..< layers {
		buffer_offset: u64 = u64(layer) * per_layer
		for level in 0 ..< first_level {
			buffer_offset += u64(vulkan_image_mip_size(img.format, img.width, img.height, level))
		}
		for level in first_level ..< levels {
			w := max(img.width >> level, 1)
			h := max(img.height >> level, 1)
			region := vk.BufferImageCopy {
				bufferOffset     = vk.DeviceSize(buffer_offset),
				imageSubresource = {aspectMask = {.COLOR}, mipLevel = level, baseArrayLayer = layer, layerCount = 1},
				imageExtent      = {w, h, 1},
			}
			vk.CmdCopyBufferToImage(cmd, staging, img.image, .TRANSFER_DST_OPTIMAL, 1, &region)
			buffer_offset += u64(vulkan_image_mip_size(img.format, img.width, img.height, level))
		}
	}

	barrier2 := vk.ImageMemoryBarrier2 {
		sType               = .IMAGE_MEMORY_BARRIER_2,
		srcStageMask        = {.COPY},
		srcAccessMask       = {.TRANSFER_WRITE},
		dstStageMask        = {.FRAGMENT_SHADER},
		dstAccessMask       = {.SHADER_READ},
		oldLayout           = .TRANSFER_DST_OPTIMAL,
		newLayout           = .SHADER_READ_ONLY_OPTIMAL,
		srcQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		dstQueueFamilyIndex = vk.QUEUE_FAMILY_IGNORED,
		image               = img.image,
		subresourceRange    = {aspectMask = {.COLOR}, baseMipLevel = first_level, levelCount = levels - first_level, baseArrayLayer = 0, layerCount = layers},
	}
	// Transfer-only queue cannot name FRAGMENT_SHADER; keep transition inside
	// TRANSFER, graphics wait on transfer timeline publishes for sampler reads.
	if cross_queue {
		barrier2.dstStageMask = {.TRANSFER}
		barrier2.dstAccessMask = {}
	}
	dep2 := vk.DependencyInfo {
		sType                   = .DEPENDENCY_INFO,
		imageMemoryBarrierCount = 1,
		pImageMemoryBarriers    = &barrier2,
	}
	vk.CmdPipelineBarrier2(cmd, &dep2)
}

// Transfer queue, else non-blocking graphics ring; blocking only if both full.
vulkan_backend_upload_buffer_immediate :: proc(
	handle: Gpu_Buffer_Handle,
	data: rawptr,
	size: u64,
) -> bool {
	entry, ok := VULKAN_BUFFER_MAP[handle]
	if !ok || entry == nil || data == nil || size == 0 do return false
	if BF_GPU_STATE.vulkan.device == nil do return false

	staging, staging_alloc, staging_ok := vulkan_create_asset_staging_buffer(data, size)
	if !staging_ok do return false

	// Batched: shared asset-loader submission.
	if UPLOAD_BATCH_REQUESTED && vulkan_upload_batch_ensure_open() {
		if vulkan_upload_batch_add_staging(staging, staging_alloc) {
			vulkan_record_buffer_upload(UPLOAD_BATCH_CMD, staging, entry, size, UPLOAD_BATCH_ON_TRANSFER)
			return true
		}
		_ = vulkan_upload_batch_flush()
	}

	// Async: transfer queue without a host wait; next graphics submit waits
	// on the transfer timeline, then frees staging.
	if transfer_cmd, slot, begin_ok := vulkan_asset_transfer_begin_wait(); begin_ok {
		vulkan_record_buffer_upload(transfer_cmd, staging, entry, size, true)
		if vulkan_asset_transfer_end(transfer_cmd, slot) {
			vulkan_asset_staging_defer(staging, staging_alloc, size)
			return true
		}
	}

	// Fallback: graphics ring, same ordering as the image path.
	if gcmd, gslot, gbegin_ok := vulkan_graphics_upload_begin(); gbegin_ok {
		vulkan_record_buffer_upload(gcmd, staging, entry, size)
		if vulkan_graphics_upload_end(gcmd, gslot) {
			vulkan_asset_staging_defer(
				staging,
				staging_alloc,
				size,
				BF_GPU_STATE.vulkan.graphics_timeline_value,
				true,
			)
			return true
		}
	}

	defer vulkan_destroy_staging_buffer(staging, staging_alloc)

	cmd: vk.CommandBuffer
	pool := vulkan_asset_upload_pool()
	if pool == {} do return false
	allocate_info := vk.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = pool,
		level              = .PRIMARY,
		commandBufferCount = 1,
	}
	if vk.AllocateCommandBuffers(BF_GPU_STATE.vulkan.device, &allocate_info, &cmd) != .SUCCESS {
		return false
	}
	defer vk.FreeCommandBuffers(BF_GPU_STATE.vulkan.device, pool, 1, &cmd)

	if !vulkan_begin_command_buffer(cmd) do return false
	vulkan_record_buffer_upload(cmd, staging, entry, size)
	if !vulkan_end_command_buffer(cmd) do return false

	return vulkan_submit_graphics_and_wait(cmd)
}

// Texel block extent/bytes for cooked texture formats; uncompressed is 1x1.
@(private)
vulkan_format_block_metrics :: proc(format: vk.Format) -> (block_w, block_h, block_bytes: u32) {
	#partial switch format {
	case .R8G8B8A8_UNORM, .R8G8B8A8_SRGB, .B8G8R8A8_UNORM, .B8G8R8A8_SRGB:
		return 1, 1, 4
	case .R8_UNORM:
		return 1, 1, 1
	case .R8G8_UNORM:
		return 1, 1, 2
	case .R16_UNORM, .R16_UINT:
		return 1, 1, 2
	case .R16G16B16A16_SFLOAT, .R32G32_SFLOAT:
		return 1, 1, 8
	case .R32G32B32A32_SFLOAT:
		return 1, 1, 16
	case .R32_SFLOAT, .D32_SFLOAT:
		return 1, 1, 4
	case .BC7_UNORM_BLOCK, .BC7_SRGB_BLOCK, .BC5_UNORM_BLOCK:
		return 4, 4, 16
	case .BC1_RGBA_UNORM_BLOCK, .BC1_RGBA_SRGB_BLOCK:
		return 4, 4, 8
	}
	return 1, 1, 4
}

@(private)
vulkan_image_mip_size :: proc(format: vk.Format, width, height, level: u32) -> u32 {
	bw, bh, block_bytes := vulkan_format_block_metrics(format)
	w := max(width >> level, 1)
	h := max(height >> level, 1)
	blocks_x := (w + bw - 1) / bw
	blocks_y := (h + bh - 1) / bh
	return blocks_x * blocks_y * block_bytes
}

// Uploads a tightly packed cooked mip chain, leaving every level
// SHADER_READ_ONLY_OPTIMAL.
vulkan_backend_upload_image :: proc(
	handle: Gpu_Image_Handle,
	data: rawptr,
	size: u64,
	mip_count: u32,
) -> bool {
	img, ok := VULKAN_IMAGE_MAP[handle]
	if !ok || img == nil {
		log.errorf("[BF_GPU/IMG] upload: handle %v not found", handle)
		vulkan_set_last_error(fmt.tprintf("image upload: handle %v not found", handle))
		return false
	}
	if data == nil || size == 0 {
		log.warnf("[BF_GPU/IMG] upload: empty payload handle=%v size=%d", handle, size)
		return true
	}
	if BF_GPU_STATE.vulkan.device == nil {
		vulkan_set_last_error("image upload: no Vulkan device")
		return false
	}

	levels := min(mip_count, img.mip_count)
	if levels == 0 do levels = 1
	layers := max(img.array_layers, 1)

	// A streaming sparse image was created with only the levels above zero bound;
	// mip 0 is populated page by page from the feedback loop.
	first_level: u32 = 0
	if img.sparse != nil && img.sparse.streaming do first_level = 1
	if first_level >= levels do return true

	// Validate the packed mip chain up front so a short payload fails loudly.
	// A cube / array payload is layer-major: all mip levels of layer 0, then
	// layer 1, and so on.
	per_layer: u64 = 0
	for level in 0 ..< levels {
		per_layer += u64(vulkan_image_mip_size(img.format, img.width, img.height, level))
	}
	required := per_layer * u64(layers)
	if size < required {
		log.errorf(
			"[BF_GPU/IMG] upload: payload %d bytes < required %d for %dx%d x%d layer(s) mip chain (%d levels)",
			size, required, img.width, img.height, layers, levels,
		)
		vulkan_set_last_error(fmt.tprintf(
			"image upload: payload %d bytes < required %d for %dx%d x%d (%d mip levels)",
			size, required, img.width, img.height, layers, levels,
		))
		return false
	}

	staging, staging_alloc, staging_ok := vulkan_create_asset_staging_buffer(data, size)
	if !staging_ok {
		vulkan_set_last_error("image upload: staging buffer allocation failed")
		return false
	}

	// Batched: shared asset-loader submission.
	if UPLOAD_BATCH_REQUESTED && vulkan_upload_batch_ensure_open() {
		if vulkan_upload_batch_add_staging(staging, staging_alloc) {
			vulkan_record_image_upload(UPLOAD_BATCH_CMD, img, staging, first_level, levels, layers, UPLOAD_BATCH_ON_TRANSFER)
			return true
		}
		_ = vulkan_upload_batch_flush()
	}

	// Async: transfer queue without a host wait; next graphics submit waits
	// on the transfer timeline, then frees staging.
	if transfer_cmd, slot, begin_ok := vulkan_asset_transfer_begin_wait(); begin_ok {
		vulkan_record_image_upload(transfer_cmd, img, staging, first_level, levels, layers, true)
		if vulkan_asset_transfer_end(transfer_cmd, slot) {
			vulkan_asset_staging_defer(staging, staging_alloc, size)
			return true
		}
	}

	// No transfer queue: submit on graphics without a host wait; next frame is
	// ordered after this submission.
	if gcmd, gslot, gbegin_ok := vulkan_graphics_upload_begin(); gbegin_ok {
		vulkan_record_image_upload(gcmd, img, staging, first_level, levels, layers)
		if vulkan_graphics_upload_end(gcmd, gslot) {
			vulkan_asset_staging_defer(
				staging,
				staging_alloc,
				size,
				BF_GPU_STATE.vulkan.graphics_timeline_value,
				true,
			)
			return true
		}
	}

	defer vulkan_destroy_staging_buffer(staging, staging_alloc)

	pool := vulkan_asset_upload_pool()
	if pool == {} {
		vulkan_set_last_error("image upload: no asset upload command pool")
		return false
	}
	cmd: vk.CommandBuffer
	alloc_info := vk.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = pool,
		level              = .PRIMARY,
		commandBufferCount = 1,
	}
	if vk.AllocateCommandBuffers(BF_GPU_STATE.vulkan.device, &alloc_info, &cmd) != .SUCCESS {
		vulkan_set_last_error("image upload: command buffer allocation failed")
		return false
	}
	defer vk.FreeCommandBuffers(BF_GPU_STATE.vulkan.device, pool, 1, &cmd)
	if !vulkan_begin_command_buffer(cmd) {
		vulkan_set_last_error("image upload: command buffer begin failed")
		return false
	}

	vulkan_record_image_upload(cmd, img, staging, first_level, levels, layers)

	if !vulkan_end_command_buffer(cmd) {
		vulkan_set_last_error("image upload: command buffer end failed")
		return false
	}
	if !vulkan_submit_graphics_and_wait(cmd) {
		vulkan_set_last_error("image upload: queue submit failed")
		return false
	}
	return true
}
vulkan_backend_record_frame :: proc(gpu: ^GPU_Scene, ctx: ^Frame_Context_State) -> bool {
	if !BF_GPU_STATE.vulkan.initialized {
		log.warn("[BF_GPU/Vulkan] record_frame before init")
		return false
	}
	return vulkan_frame(gpu, ctx)
}

vulkan_backend_create_image :: proc(desc: Image_Description) -> Gpu_Image_Handle {
	if BF_GPU_STATE.vulkan.device == nil {
		log.error("[BF_GPU/Vulkan] create_image called before Vulkan device creation")
		return GPU_IMAGE_INVALID
	}
	vimg, ok := vulkan_create_image(desc)
	if !ok do return GPU_IMAGE_INVALID

	handle := Gpu_Image_Handle(VULKAN_IMAGE_NEXT_ID)
	VULKAN_IMAGE_NEXT_ID += 1
	entry := new(Vulkan_Image)
	entry^ = vimg
	VULKAN_IMAGE_MAP[handle] = entry
	diag_record_image_created(BF_GPU_STATE.module.frame_ctx.frame_idx)
	return handle
}

vulkan_backend_create_image_view :: proc(desc: Image_View_Description) -> Gpu_Image_View_Handle {
	if BF_GPU_STATE.vulkan.device == nil {
		log.error("[BF_GPU/Vulkan] create_image_view called before Vulkan device creation")
		return GPU_IMAGE_VIEW_INVALID
	}
	view, ok := vulkan_create_image_view(desc.image, desc)
	if !ok do return GPU_IMAGE_VIEW_INVALID

	handle := Gpu_Image_View_Handle(VULKAN_IMAGE_VIEW_NEXT_ID)
	VULKAN_IMAGE_VIEW_NEXT_ID += 1
	VULKAN_IMAGE_VIEW_MAP[handle] = view
	return handle
}

// Sampler dedup cache: cooked textures repeat the same handful of sampler
// descriptions, and the bindless sampler array is only 32 slots wide. Sharing
// one VkSampler (and one descriptor slot) per description keeps both bounded.
// Refcounted because textures release their sampler on reload.
@(private)
SAMPLER_CACHE: map[Sampler_Description]Gpu_Sampler_Handle
@(private)
SAMPLER_CACHE_DESC: map[Gpu_Sampler_Handle]Sampler_Description
@(private)
SAMPLER_REFS: map[Gpu_Sampler_Handle]u32

@(private)
vulkan_sampler_cache_ensure :: proc() {
	if SAMPLER_CACHE.allocator.procedure != nil do return
	SAMPLER_CACHE = make(map[Sampler_Description]Gpu_Sampler_Handle, 16, context.allocator)
	SAMPLER_CACHE_DESC = make(map[Gpu_Sampler_Handle]Sampler_Description, 16, context.allocator)
	SAMPLER_REFS = make(map[Gpu_Sampler_Handle]u32, 16, context.allocator)
}

@(private)
vulkan_sampler_cache_clear :: proc() {
	delete(SAMPLER_CACHE)
	delete(SAMPLER_CACHE_DESC)
	delete(SAMPLER_REFS)
	SAMPLER_CACHE = {}
	SAMPLER_CACHE_DESC = {}
	SAMPLER_REFS = {}
}

vulkan_backend_create_sampler :: proc(desc: Sampler_Description) -> Gpu_Sampler_Handle {
	if BF_GPU_STATE.vulkan.device == nil {
		log.error("[BF_GPU/Vulkan] create_sampler called before Vulkan device creation")
		return GPU_SAMPLER_INVALID
	}
	vulkan_sampler_cache_ensure()
	if cached, found := SAMPLER_CACHE[desc]; found {
		SAMPLER_REFS[cached] += 1
		return cached
	}

	sampler, ok := vulkan_create_sampler(desc)
	if !ok do return GPU_SAMPLER_INVALID

	handle := Gpu_Sampler_Handle(VULKAN_SAMPLER_NEXT_ID)
	VULKAN_SAMPLER_NEXT_ID += 1
	VULKAN_SAMPLER_MAP[handle] = sampler
	SAMPLER_CACHE[desc] = handle
	SAMPLER_CACHE_DESC[handle] = desc
	SAMPLER_REFS[handle] = 1
	return handle
}

vulkan_backend_destroy_image :: proc(handle: Gpu_Image_Handle) {
	entry, ok := VULKAN_IMAGE_MAP[handle]
	if !ok || entry == nil do return
	// Deferred release so in-flight GPU work can finish first.
	delete_key(&VULKAN_IMAGE_MAP, handle)
	tag := BF_GPU_STATE.vulkan.graphics_timeline_value
	vulkan_defer_image_destruction(entry, tag)
	diag_record_image_destroyed(BF_GPU_STATE.module.frame_ctx.frame_idx)
}

vulkan_backend_destroy_image_view :: proc(handle: Gpu_Image_View_Handle) {
	view, ok := VULKAN_IMAGE_VIEW_MAP[handle]
	if !ok || view == {} do return
	delete_key(&VULKAN_IMAGE_VIEW_MAP, handle)
	tag := BF_GPU_STATE.vulkan.graphics_timeline_value
	vulkan_defer_image_view_destruction(view, tag)
}

vulkan_backend_destroy_sampler :: proc(handle: Gpu_Sampler_Handle) {
	// A shared sampler survives until its last user goes away.
	if refs, tracked := SAMPLER_REFS[handle]; tracked {
		if refs > 1 {
			SAMPLER_REFS[handle] = refs - 1
			return
		}
		delete_key(&SAMPLER_REFS, handle)
		if desc, has_desc := SAMPLER_CACHE_DESC[handle]; has_desc {
			delete_key(&SAMPLER_CACHE_DESC, handle)
			delete_key(&SAMPLER_CACHE, desc)
		}
	}
	sampler, ok := VULKAN_SAMPLER_MAP[handle]
	if !ok || sampler == {} do return
	// Only the last user frees the descriptor slot; a shared sampler keeps it.
	vulkan_descriptor_unbind_sampler(handle)
	delete_key(&VULKAN_SAMPLER_MAP, handle)
	tag := BF_GPU_STATE.vulkan.graphics_timeline_value
	vulkan_defer_sampler_destruction(sampler, tag)
}

vulkan_backend_flush_deferred_destructions :: proc(up_to: u64) {
	vulkan_collect_garbage(up_to)
}

vulkan_backend_completed_timeline :: proc() -> u64 {
	return vulkan_graphics_timeline_counter()
}

// Submissions that could still reference a resource (submitted) vs values
// neither queue can be using (completed); used to tag deferred frees.
vulkan_backend_timeline_snapshot :: proc() -> (
	submitted_graphics: u64,
	submitted_compute: u64,
	completed_graphics: u64,
	completed_compute: u64,
) {
	submitted_graphics = BF_GPU_STATE.vulkan.graphics_timeline_value
	submitted_compute  = BF_GPU_STATE.vulkan.compute_timeline_value
	completed_graphics = vulkan_graphics_timeline_counter()
	completed_compute  = vulkan_compute_timeline_counter()
	return
}