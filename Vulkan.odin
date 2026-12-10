package BF_GPU

import vma "../../dependencies/odin-vma"
import "core:fmt"
import "core:log"
import "core:mem"
import "core:os"
import "core:strconv"
import sdl "vendor:sdl3"
import vk "vendor:vulkan"

BF_GPU_VULKAN_API_VERSION :: vk.API_VERSION_1_3

// KHR_swapchain is fatal when missing; the surface extensions are
// instance-level and come from window_vulkan_instance_extensions().
BF_GPU_REQUIRED_DEVICE_EXTENSIONS := []cstring {
	"VK_KHR_swapchain",
}

// Requested by vulkan_create_device when available; a missing entry only
// logs a warning. VK_EXT_mesh_shader drives the optional meshlet pipeline
// (BF_GPU_Mesh no-ops without it).
@(private)
BF_GPU_OPTIONAL_DEVICE_EXTENSIONS := []cstring {
	"VK_EXT_memory_budget",
	"VK_KHR_fragment_shading_rate",
	"VK_EXT_descriptor_buffer",
	"VK_EXT_graphics_pipeline_library",
	"VK_EXT_mesh_shader",
}

Vulkan_Queue_Family :: struct {
	graphics:     u32,
	compute:      u32,
	transfer:     u32,
	present:      u32,
	//
	has_graphics: bool,
	has_compute:  bool,
	has_transfer: bool,
	has_present:  bool,
	// The graphics family supports VK_QUEUE_SPARSE_BINDING_BIT, so it can host
	// vkQueueBindSparse for the virtual-texture tile pool.
	has_sparse_binding: bool,
}

//* SWAPCHAIN
Vulkan_Swapchain :: struct {
	handle:        vk.SwapchainKHR,
	format:        vk.Format,
	extent:        vk.Extent2D,
	images:        []vk.Image,
	image_views:   []vk.ImageView,
	image_layouts: []vk.ImageLayout,
	// One render-finished semaphore PER IMAGE, indexed by image_index: a
	// shared per-frame semaphore may still be consumed by the presentation
	// engine for an older image (VUID-vkQueueSubmit-pSignalSemaphores-00067).
	render_finished: []vk.Semaphore,
	image_count:   u32,
}

Vulkan_Context :: struct {
	instance:                vk.Instance,
	physical_device:         vk.PhysicalDevice,
	device:                  vk.Device,
	integrated_gpu:          bool,
	// VK_EXT_memory_budget present; the allocator uses it for budget-aware
	// placement and diagnostics read the heap budgets through it.
	memory_budget_available: bool,
	// Architecture profile resolved once at device creation; zero means
	// "not resolved" and every toggle stays on the baseline.
	profile:                 Gpu_Profile,
	//
	queues:                  Vulkan_Queue_Family,
	//
	graphics_queue:          vk.Queue,
	compute_queue:           vk.Queue,
	transfer_queue:          vk.Queue,
	present_queue:           vk.Queue,
	//
	surface:                 vk.SurfaceKHR,
	//
	swapchain:               Vulkan_Swapchain,
	// Memory
	allocator:               vma.Allocator,
	// timeline
	graphics_timeline:       vk.Semaphore,
	compute_timeline:        vk.Semaphore,
	transfer_timeline:       vk.Semaphore,
	graphics_timeline_value: u64,
	compute_timeline_value:  u64,
	transfer_timeline_value: u64,
	//
	frames:                  [MAX_FRAMES_IN_FLIGHT]Vulkan_Frame,
	frame_index:             u32,
	//
	// True when the device exposes VK_EXT_mesh_shader task + mesh shader
	// features; vulkan_meshlet_init no-ops otherwise.
	mesh_shader_supported:   bool,
	// Mirrors the reported timelineSemaphore feature; only requested when
	// true, since requesting an unsupported feature is a hard vkCreateDevice
	// error.
	timeline_semaphore_available: bool,
	// Pre-1.1 sparse-binding features. Virtual textures bind tiles of a sparse
	// image to physical memory; `sparse_residency_available` is true only when
	// both binding and image2D residency are exposed. Otherwise VT must use the
	// software fallback.
	sparse_binding_available:            bool,
	sparse_residency_image_2d_available: bool,
	sparse_residency_aliased_available:  bool,
	sparse_residency_available:          bool,
	// The selected graphics queue family supports sparse binding; without it
	// vkQueueBindSparse is invalid, so the gate above is cleared at selection.
	sparse_binding_queue_available:      bool,
	// Mirrors hostQueryReset; when false diagnostics use vkCmdResetQueryPool.
	host_query_reset_available:   bool,
	// Mirrors descriptorBindingSampledImageUpdateAfterBind, required by the
	// bindless sampler array's UPDATE_AFTER_BIND binding. When unavailable the
	// array falls back to PARTIALLY_BOUND only (no runtime updates).
	descriptor_binding_sampled_image_update_after_bind_available: bool,
	// Optional 1.1/1.2/1.3 + pre-1.1 features, detected once in
	// vulkan_check_required_features. vulkan_create_device requests only the
	// ones the physical device reports.
	descriptor_buffer_available:                bool, // VK_EXT_descriptor_buffer
	mesh_shader_extension_available:            bool, // VK_EXT_mesh_shader extension presence
	scalar_block_layout_available:              bool,
	storage_buffer_8bit_access_available:       bool,
	uniform_and_storage_buffer_8bit_access_available: bool,
	vulkan_memory_model_available:              bool,
	vulkan_memory_model_device_scope_available: bool,
	separate_depth_stencil_layouts_available:   bool,
	subgroup_size_control_available:            bool,
	compute_full_subgroups_available:           bool,
	// VkPhysicalDeviceSubgroupProperties.supportedOperations; the Morton warp
	// sort needs SHUFFLE support (vulkan_morton_subgroup_sort_supported).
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
	// Drives the dedicated transfer / compute queue paths; a shared graphics
	// family sets the matching has_* flag on the graphics family instead.
	dedicated_transfer_queue_available:         bool,
	dedicated_compute_queue_available:          bool,
	// Async compute culling. Startup-only (set before vulkan_init): decides the
	// per-slot compute command pools and the buffers' sharing families, so it
	// cannot change after resources exist. See vulkan_configure_async_compute.
	async_compute_requested:                    bool,
	// True when the project expressed no preference and the GPU profile may
	// enable async compute on a suitable discrete device.
	async_compute_auto_enable:                  bool,
	// Stage label set by vulkan_frame when record_frame aborts (that path runs
	// off-thread without a logger); last_record_fail_code is the vk.Result.
	last_record_fail:                           cstring,
	last_record_fail_code:                      i32,
	// VK_NOT_READY/VK_TIMEOUT acquires skipped, and successful swapchain
	// recreations.
	acquire_skip_count:                         u64,
	swapchain_recreate_count:                   u64,
	//
	initialized:             bool,
}

// vulkan_configure_async_compute must be called before vulkan_init: the flag
// decides the buffer sharing families and the per-slot compute pools. The
// effective gate is vulkan_async_compute_active(). With auto_enable the GPU
// profile may turn the path on once a discrete device is picked.
vulkan_configure_async_compute :: proc(enabled: bool, auto_enable: bool = false) {
	VULKAN_STATE.async_compute_requested = enabled
	VULKAN_STATE.async_compute_auto_enable = auto_enable
}

// vulkan_async_compute_supported is the hardware side of the gate: a
// compute family distinct from graphics (sharing would serialise).
vulkan_async_compute_supported :: proc() -> bool {
	if VULKAN_STATE.device == nil do return false
	if !VULKAN_STATE.dedicated_compute_queue_available do return false
	return VULKAN_STATE.queues.compute != VULKAN_STATE.queues.graphics
}

MAX_FRAMES_IN_FLIGHT :: 2

@(private)
VULKAN_STATE: Vulkan_Context

//////////////////////////////////////////////////////////////////////////////////////
//* LIFECYCLE
vulkan_init :: proc(frame: ^Frame_Context_State) -> bool {
	if VULKAN_STATE.initialized {
		log.warn("[BF_GPU/Vulkan] vulkan_init called twice; ignoring")
		return true
	}
	if frame == nil {
		log.error("[BF_GPU/Vulkan] vulkan_init requires Frame_Context_State")
		return false
	}

	// Lay out the per-kind buffer descriptions early so
	// gpu_buffer_descriptions can be called from anywhere in the package.
	vulkan_buffer_layout_init()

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

	// GPU timestamp query pool + debug-utils probe; the probe decides whether
	// debug labels are wired at all.
	vulkan_diag_init_logger()
	vulkan_diag_init()
	vulkan_diag_probe_debug_utils()

	// Per-slot buffers only need the second copy when a compute submission can
	// overlap the next frame's uploads; otherwise the extra backing memory is
	// pure waste.
	// Per-slot persistent buffers are single-buffered. The double-buffered swap
	// path (buffers<->buffers_other, cursors) corrupts streamed per-slot data on
	// streaming maps and device-loses the async compute submission; async
	// compute instead serialises behind the previous graphics submission (see
	// vulkan_submit_compute) so single buffers are correct. Re-enable the swap
	// only after that latent bug is root-caused.
	PERSISTENT_BUFFERS_DOUBLE_BUFFERED = false

	// Persistent renderer buffers, created once per session. Their device
	// addresses feed the FrameGlobalContext mirror; creating them before the
	// bindless descriptor init lets the pool be sized against the real buffer
	// count.
	if !vulkan_init_renderer_buffers(frame) {
		log.error("[BF_GPU/Vulkan] persistent renderer buffer creation failed")
		vulkan_shutdown(frame)
		return false
	}

	// Persistent GPU arenas (prompt 04). Created after VMA + the per-kind
	// buffers so the asset pipeline can route vertex / index / meshlet
	// payloads through them. Failure is logged but not fatal: the asset
	// path falls back to per-asset VMA allocations when the registry
	// is not initialised.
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

	// Optional from here on: each failure degrades one feature and keeps the
	// 3D path intact.
	if !vulkan_light_culling_init() {
		log.warn("[BF_GPU/Vulkan] Forward+ light culling unavailable; point/spot lights disabled")
	}

	if !vulkan_compaction_init() {
		log.warn("[BF_GPU/Vulkan] draw compaction unavailable; sparse indirect draws remain")
	}

	// Batched skinning palette pass. Optional: without it, skinned models keep
	// their rest/undeformed vertices.
	if !vulkan_skin_init() {
		log.warn("[BF_GPU/Vulkan] skin palette pass unavailable; skinned meshes will not deform")
	}
	// GPU animation blend resolution. Optional: without it, slots fall back to
	// the direct clip slots the host packed.
	if !vulkan_anim_init() {
		log.warn("[BF_GPU/Vulkan] animation blend pass unavailable; blend nodes resolve on the host")
	}
	// GPU animation state machine. Optional: without it, state slots keep the
	// direct fallback the blend pass wrote.
	if !vulkan_anim_sm_init() {
		log.warn("[BF_GPU/Vulkan] animation state pass unavailable; state machines keep the direct fallback")
	}

	if !vulkan_traditional_init() {
		log.error("[BF_GPU/Vulkan] traditional indirect renderer init failed")
		vulkan_shutdown(frame)
		return false
	}

	// Particle pipelines depend on the post-chain HDR target and the
	// traditional depth format, but are only needed once an emitter exists.
	// They are built lazily after the first presented frame (see
	// renderer_deferred_pipelines_step) so a scene without particles does not
	// pay for them at startup.

	// Retained UI overlay (CalcUI draw lists submitted through BF_GPU.UI).
	if !vulkan_ui_init() {
		log.warn("[BF_GPU/Vulkan] UI overlay unavailable; BF_UI frames will not be drawn")
	}

	// Editor overlay pipelines (lines, terrain and preview meshes). Built in
	// release too: extension tools publish previews outside debug builds.
	if !vulkan_debug_init() {
		log.warn("[BF_GPU/Vulkan] overlay visualization partially unavailable")
	}

	// Hi-Z depth pyramid for GPU occlusion culling.
	if !vulkan_hiz_init() {
		log.warn("[BF_GPU/Vulkan] Hi-Z pyramid init failed; GPU occlusion culling disabled")
	}

	// Host-visible GPU culling counters.
	if !vulkan_culling_stats_init() {
		log.warn("[BF_GPU/Vulkan] GPU culling counters unavailable; diagnostics keep the CPU mirror")
	}

	// Host-visible virtual-texture feedback buffers (material shaders append).
	if !vulkan_vt_feedback_init() {
		log.warn("[BF_GPU/Vulkan] VT feedback buffers unavailable; streaming feedback disabled")
	}

	// Virtual-texture streaming loop (page tables + tile uploader). On by
	// default; BF_GPU_VT_STREAM=0 disables it and the loader keeps bind-all.
	if vulkan_vt_stream_enabled() && !vulkan_vt_stream_init() {
		log.warn("[BF_GPU/Vulkan] VT streamer unavailable; streaming disabled")
	}

	// GPU Morton clustering preprocessing (keygen, bitonic sort, chunk
	// builder). These pipelines are expensive to create and are only useful
	// once the clustered transform set is large enough for the auto-tuner to
	// consider the path, so they are built after the first presented frame
	// (see renderer_deferred_pipelines_step).

	// No-op when VK_EXT_mesh_shader is unavailable or BF_GPU_Mesh has not
	// registered a descriptor.
	vulkan_meshlet_init()

	vulkan_defer_init()

	VULKAN_STATE.initialized = true
	vulkan_register_backend()
	log.info("[BF_GPU/Vulkan] Vulkan backend initialized")
	return true
}

vulkan_shutdown :: proc(frame: ^Frame_Context_State) {
	// Every branch guards on the actual handle, so a partial-init context
	// (instance but no device, ...) tears down cleanly.
	vulkan_unregister_backend()

	if VULKAN_STATE.device != nil {
		vk.DeviceWaitIdle(VULKAN_STATE.device)
	}

	// Drain pending BF_DAG GPU-completion notifications while the external
	// node is still alive; after vkDeviceWaitIdle every submission is done.
	flushed := vulkan_flush_pending_completion_signals()
	if flushed > 0 {
		log.infof("[BF_GPU/Vulkan] Drained %d pending GPU-completion signals at shutdown", flushed)
	}

	// Release the query pool + debug messenger before the device goes away.
	vulkan_diag_shutdown()

	// Reap everything still queued; the device wait guarantees no in-flight
	// work references these resources.
	vulkan_pipeline_map_clear()
	vulkan_shader_cache_shutdown()
	vulkan_pipeline_cache_shutdown()
	vulkan_culling_shutdown()
	vulkan_light_culling_shutdown()
	vulkan_compaction_shutdown()
	vulkan_skin_shutdown()
	vulkan_anim_shutdown()
	vulkan_anim_sm_shutdown()
	vulkan_hiz_shutdown()
	vulkan_culling_stats_shutdown()
	vulkan_vt_feedback_shutdown()
	vulkan_vt_stream_shutdown()
	vulkan_morton_shutdown()
	vulkan_debug_shutdown()
	vulkan_traditional_shutdown()
	vulkan_particles_shutdown()
	vulkan_imposter_shutdown()
	vulkan_meshlet_shutdown()
	vulkan_ui_shutdown()
	// Descriptor model first, so the descriptors it nulls still point at
	// live images / samplers.
	vulkan_descriptor_shutdown()
	vulkan_defer_shutdown()
	vulkan_clear_resource_maps()
	vulkan_sampler_cache_clear()

	vulkan_destroy_swapchain()

	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		frame := &VULKAN_STATE.frames[i]
		if VULKAN_STATE.device != nil {
			if frame.image_available != cast(vk.Semaphore)0 {
				vk.DestroySemaphore(VULKAN_STATE.device, frame.image_available, nil)
			}
			if frame.command_pool != cast(vk.CommandPool)0 {
				vk.DestroyCommandPool(VULKAN_STATE.device, frame.command_pool, nil)
			}
			if frame.compute_command_pool != cast(vk.CommandPool)0 {
				vk.DestroyCommandPool(VULKAN_STATE.device, frame.compute_command_pool, nil)
			}
		}
	}
	if VULKAN_STATE.device != nil {
		if VULKAN_STATE.graphics_timeline != cast(vk.Semaphore)0 {
			vk.DestroySemaphore(VULKAN_STATE.device, VULKAN_STATE.graphics_timeline, nil)
		}
		if VULKAN_STATE.compute_timeline != cast(vk.Semaphore)0 {
			vk.DestroySemaphore(VULKAN_STATE.device, VULKAN_STATE.compute_timeline, nil)
		}
		if VULKAN_STATE.transfer_timeline != cast(vk.Semaphore)0 {
			vk.DestroySemaphore(VULKAN_STATE.device, VULKAN_STATE.transfer_timeline, nil)
		}
	}
	// Release the asset transfer ring before the device goes away.
	if VULKAN_STATE.device != nil && ASSET_TRANSFER_POOL != {} {
		vk.DestroyCommandPool(VULKAN_STATE.device, ASSET_TRANSFER_POOL, nil)
	}
	ASSET_TRANSFER_POOL = {}
	ASSET_TRANSFER_READY = false
	// Release the graphics-queue upload ring (no-transfer-family fallback).
	if VULKAN_STATE.device != nil && GRAPHICS_UPLOAD_POOL != {} {
		vk.DestroyCommandPool(VULKAN_STATE.device, GRAPHICS_UPLOAD_POOL, nil)
	}
	GRAPHICS_UPLOAD_POOL = {}
	GRAPHICS_UPLOAD_READY = false
	GRAPHICS_UPLOAD_CURSOR = 0
	vulkan_asset_staging_shutdown()
	vulkan_staging_pool_shutdown()
	texture_atlas_registry_shutdown()

	// Tear down any persistent GPU buffers the backend created. A nil frame
	// (partial-init failure) still releases the buffer objects and leaves the
	// Frame_Context_State handles to the renderer's own teardown.
	vulkan_destroy_renderer_buffers(frame)
	// Belt-and-braces: drain anything else that ended up in the map.
	clear(&VULKAN_BUFFER_MAP)
	VULKAN_BUFFER_NEXT_ID = 1

	// Arenas go after the buffer map so arena-backed handles were released.
	gpu_arena_shutdown_all()

	if VULKAN_STATE.allocator != nil {
		// The upload ring's VkBuffer + VmaAllocation must die before VMA; the
		// image pools must outlive every image allocated from them.
		vulkan_image_pools_shutdown()
		vulkan_upload_ring_shutdown()
		vma.DestroyAllocator(VULKAN_STATE.allocator)
		VULKAN_STATE.allocator = nil
	}

	if VULKAN_STATE.device != nil {
		vk.DestroyDevice(VULKAN_STATE.device, nil)
		VULKAN_STATE.device = nil
	}
	if VULKAN_STATE.surface != cast(vk.SurfaceKHR)0 {
		vk.DestroySurfaceKHR(VULKAN_STATE.instance, VULKAN_STATE.surface, nil)
		VULKAN_STATE.surface = {}
	}
	if VULKAN_STATE.instance != nil {
		vk.DestroyInstance(VULKAN_STATE.instance, nil)
		VULKAN_STATE.instance = nil
	}

	// Zero the shared state so a later vulkan_init starts clean. The fields
	// the shutdown path never reset (per-session descriptors and the acquire
	// counters) are preserved.
	integrated := VULKAN_STATE.integrated_gpu
	fail, fail_code := VULKAN_STATE.last_record_fail, VULKAN_STATE.last_record_fail_code
	skips, recreates := VULKAN_STATE.acquire_skip_count, VULKAN_STATE.swapchain_recreate_count
	VULKAN_STATE = {}
	VULKAN_STATE.integrated_gpu = integrated
	VULKAN_STATE.last_record_fail, VULKAN_STATE.last_record_fail_code = fail, fail_code
	VULKAN_STATE.acquire_skip_count, VULKAN_STATE.swapchain_recreate_count = skips, recreates
}

// vulkan_run_vma_defragmentation runs one budgeted, incremental defrag pass
// over the long-lived asset staging pool. Returns before/after unused bytes and
// what moved. Skipped on integrated GPUs (shared memory would only be shuffled)
// and whenever a recording upload batch still references live staging buffers.
vulkan_run_vma_defragmentation :: proc() -> (pre_unused, post_unused: u64, stats_out: vma.DefragmentationStats, skipped: bool) {
	if VULKAN_STATE.allocator == nil do return
	if !VULKAN_STATE.initialized do return
	if !ASSET_STAGING_POOL_READY || ASSET_STAGING_POOL == nil {
		skipped = true
		return
	}
	// UMA: everything already lives in one shared heap, so a move only stalls
	// the GPU and copies bytes in place.
	if VULKAN_STATE.integrated_gpu || !VULKAN_STATE.profile.discrete {
		skipped = true
		return
	}
	// A recorded batch still names the current staging handles; moving them
	// before submission would leave those command buffers pointing at freed
	// buffers. The next tick after the flush is safe.
	if UPLOAD_BATCH_ACTIVE || UPLOAD_BATCH_REQUESTED {
		skipped = true
		return
	}

	// Base the trigger on the pool we actually defragment, not on the allocator
	// total: the asset staging pool is where the long-lived churn is.
	pool_stats: vma.DetailedStatistics
	vma.CalculatePoolStatistics(VULKAN_STATE.allocator, ASSET_STAGING_POOL, &pool_stats)
	pre_block := u64(pool_stats.statistics.blockBytes)
	pre_unused = pre_block - u64(pool_stats.statistics.allocationBytes)
	if pre_block == 0 || pre_unused < (pre_block / 4) {
		post_unused = pre_unused
		skipped = true
		return
	}

	// Moving live allocations requires that no submission references them.
	vk.DeviceWaitIdle(VULKAN_STATE.device)

	info := vma.DefragmentationInfo {
		flags                 = {.ALGORITHM_FAST},
		pool                  = ASSET_STAGING_POOL,
		maxBytesPerPass       = 8 * 1024 * 1024,
		maxAllocationsPerPass = 16,
	}
	ctx: vma.DefragmentationContext
	if vma.BeginDefragmentation(VULKAN_STATE.allocator, info, &ctx) != .SUCCESS {
		skipped = true
		return
	}

	pass := vma.DefragmentationPassMoveInfo{}
	for _ in 0 ..< 64 {
		pass = {}
		if vma.BeginDefragmentationPass(VULKAN_STATE.allocator, ctx, &pass) != .INCOMPLETE do break
		if pass.moveCount == 0 do break
		moves := cast([^]vma.DefragmentationMove)pass.pMoves
		for i in 0 ..< int(pass.moveCount) {
			vulkan_defrag_move_staging(&moves[i])
		}
		if vma.EndDefragmentationPass(VULKAN_STATE.allocator, ctx, &pass) != .INCOMPLETE do break
	}
	vma.EndDefragmentation(VULKAN_STATE.allocator, ctx, &stats_out)

	if stats_out.allocationsMoved > 0 || stats_out.bytesFreed > 0 {
		log.infof(
			"[BF_GPU/Vulkan] VMA asset-staging defrag: moved %d allocations (%d bytes), freed %d bytes",
			stats_out.allocationsMoved,
			stats_out.bytesMoved,
			stats_out.bytesFreed,
		)
	}
	// Post-state for the diagnostics layer's before/after counters.
	vma.CalculatePoolStatistics(VULKAN_STATE.allocator, ASSET_STAGING_POOL, &pool_stats)
	post_unused = u64(pool_stats.statistics.blockBytes - pool_stats.statistics.allocationBytes)
	return
}

// vulkan_defrag_move_staging performs one VMA move: recreate the buffer at the
// temporary allocation, copy the host-visible contents, destroy the old buffer
// and repoint the registry. Any failure marks the move IGNORE so VMA keeps the
// allocation where it is.
@(private)
vulkan_defrag_move_staging :: proc(move: ^vma.DefragmentationMove) {
	old_buffer, ok := STAGING_REGISTRY[move.srcAllocation]
	if !ok {
		move.operation = .IGNORE
		return
	}

	ainfo: vma.AllocationInfo
	vma.GetAllocationInfo(VULKAN_STATE.allocator, move.srcAllocation, &ainfo)
	size := u64(ainfo.size)
	if size == 0 {
		move.operation = .IGNORE
		return
	}

	families: [3]u32
	create_info := vulkan_staging_buffer_create_info(size, &families)
	new_buffer: vk.Buffer = {}
	if vk.CreateBuffer(VULKAN_STATE.device, &create_info, nil, &new_buffer) != .SUCCESS {
		move.operation = .IGNORE
		return
	}
	if vma.BindBufferMemory(VULKAN_STATE.allocator, move.dstTmpAllocation, new_buffer) != .SUCCESS {
		vk.DestroyBuffer(VULKAN_STATE.device, new_buffer, nil)
		move.operation = .IGNORE
		return
	}

	// Staging memory is HOST_VISIBLE | HOST_COHERENT, so a mapped copy avoids
	// standing up a queue submission inside the defrag pass.
	src_ptr, dst_ptr: rawptr
	if vma.MapMemory(VULKAN_STATE.allocator, move.srcAllocation, &src_ptr) != .SUCCESS ||
	   vma.MapMemory(VULKAN_STATE.allocator, move.dstTmpAllocation, &dst_ptr) != .SUCCESS ||
	   src_ptr == nil || dst_ptr == nil {
		if dst_ptr != nil do vma.UnmapMemory(VULKAN_STATE.allocator, move.dstTmpAllocation)
		if src_ptr != nil do vma.UnmapMemory(VULKAN_STATE.allocator, move.srcAllocation)
		vk.DestroyBuffer(VULKAN_STATE.device, new_buffer, nil)
		move.operation = .IGNORE
		return
	}
	mem.copy(dst_ptr, src_ptr, int(size))
	vma.UnmapMemory(VULKAN_STATE.allocator, move.dstTmpAllocation)
	vma.UnmapMemory(VULKAN_STATE.allocator, move.srcAllocation)

	vk.DestroyBuffer(VULKAN_STATE.device, old_buffer, nil)
	STAGING_REGISTRY[move.srcAllocation] = new_buffer
}

// Shims exposing VULKAN_STATE.allocator + physical_device to Diagnostics.odin.
@(private)
allocator_accessor :: proc() -> vma.Allocator {
	return VULKAN_STATE.allocator
}
@(private)
physical_device_accessor :: proc() -> vk.PhysicalDevice {
	return VULKAN_STATE.physical_device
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

	// The vendor:vulkan loader procs are nil until load_proc_addresses_global
	// runs with a working vkGetInstanceProcAddr (from SDL here); calling into
	// vk.CreateInstance before that aborts with STATUS_ACCESS_VIOLATION.
	vk_get_instance_proc_addr := sdl.Vulkan_GetVkGetInstanceProcAddr()
	if vk_get_instance_proc_addr == nil {
		log.error("[BF_GPU/Vulkan] SDL could not resolve vkGetInstanceProcAddr")
		return false
	}
	vk.load_proc_addresses_global(rawptr(vk_get_instance_proc_addr))

	// SDL-required surface extensions + the debug-utils extension, which is
	// only added when validation is enabled and the loader reports it.
	sdl_extensions := window_vulkan_instance_extensions()
	debug_extensions := vulkan_debug_utils_extension_names()

	total_extensions := len(sdl_extensions) + len(debug_extensions)
	extensions := make([]cstring, total_extensions)
	defer delete(extensions)
	copy(extensions, sdl_extensions)
	for ext, i in debug_extensions {
		extensions[len(sdl_extensions) + i] = ext
	}

	validation_layers := vulkan_validation_layer_names()

	create_info := vk.InstanceCreateInfo {
		sType                      = .INSTANCE_CREATE_INFO,
		pApplicationInfo           = &app_info,
		enabledExtensionCount      = u32(len(extensions)),
		ppEnabledExtensionNames    = raw_data(extensions) if len(extensions) > 0 else nil,
		enabledLayerCount          = u32(len(validation_layers)),
		ppEnabledLayerNames        = raw_data(validation_layers) if len(validation_layers) > 0 else nil,
	}

	result := vk.CreateInstance(&create_info, nil, &VULKAN_STATE.instance)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vkCreateInstance failed: %v", result)
		return false
	}

	vk.load_proc_addresses_instance(VULKAN_STATE.instance)
	log.infof(
		"[BF_GPU/Vulkan] Instance created: extensions=%d layers=%d",
		len(extensions),
		len(validation_layers),
	)
	return true
}

//* PICK PHYSICAL DEVICE
vulkan_pick_physical_device :: proc() -> bool {
	count: u32
	result := vk.EnumeratePhysicalDevices(VULKAN_STATE.instance, &count, nil)
	if result != .SUCCESS || count == 0 {
		log.errorf("[BF_GPU/Vulkan] no Vulkan physical devices found")
		return false
	}

	devices := make([]vk.PhysicalDevice, count)
	defer delete(devices)

	result = vk.EnumeratePhysicalDevices(VULKAN_STATE.instance, &count, raw_data(devices))
	if result != .SUCCESS do return false

	for device in devices {
		if vulkan_device_is_suitable(device) {
			VULKAN_STATE.physical_device = device
			props: vk.PhysicalDeviceProperties
			vk.GetPhysicalDeviceProperties(device, &props)
			VULKAN_STATE.integrated_gpu = props.deviceType == .INTEGRATED_GPU

			subgroup_props := vk.PhysicalDeviceSubgroupProperties {
				sType = .PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
			}
			props2 := vk.PhysicalDeviceProperties2 {
				sType = .PHYSICAL_DEVICE_PROPERTIES_2,
				pNext = &subgroup_props,
			}
			vk.GetPhysicalDeviceProperties2(device, &props2)
			VULKAN_STATE.subgroup_supported_operations = subgroup_props.supportedOperations

			// Resolve the architecture profile now; the async-compute decision
			// below feeds queue creation in vulkan_create_device.
			VULKAN_STATE.profile = gpu_profile_resolve(
				u32(props.vendorID),
				u32(props.deviceID),
				VULKAN_STATE.integrated_gpu,
				VULKAN_STATE.descriptor_buffer_available,
				VULKAN_STATE.dedicated_compute_queue_available,
				props.limits.maxComputeSharedMemorySize,
				subgroup_props.subgroupSize,
				gpu_fastpath_enabled(),
			)
			vulkan_gpu_profile_log()

			// Auto-enable async compute when the project left the choice open
			// and the profile recommends it. renderer_init sets auto_enable=false
			// when BF_GPU_ASYNC_COMPUTE explicitly requests off.
			if VULKAN_STATE.async_compute_auto_enable && VULKAN_STATE.profile.prefer_async_compute {
				VULKAN_STATE.async_compute_requested = true
				log.info("[BF_GPU/Vulkan] async compute auto-enabled by GPU profile; BF_GPU_ASYNC_COMPUTE=0 disables")
			}
			return true
		}
	}
	log.error("[BF_GPU/Vulkan] no suitable Vulkan device found")
	return false
}
//* DEVICE QUERIES
vulkan_device_is_suitable :: proc(device: vk.PhysicalDevice) -> bool {
	queues := vulkan_find_queue_families(device)
	if !queues.has_graphics do return false
	if !queues.has_present do return false
	// A shared graphics family that supports compute + transfer is enough;
	// vulkan_find_queue_families falls back to it when no dedicated family
	// exists. Only a device with neither is rejected.
	if !queues.has_compute do return false
	if !queues.has_transfer do return false

	extensions := vulkan_device_extension_properties(device)
	defer delete(extensions)
	if !vulkan_check_required_extensions(extensions) do return false
	if !vulkan_check_required_features(device, extensions) do return false

	VULKAN_STATE.queues = queues
	VULKAN_STATE.sparse_binding_queue_available = queues.has_sparse_binding
	if VULKAN_STATE.sparse_residency_available {
		if VULKAN_STATE.sparse_binding_queue_available {
			log.info("[BF_GPU/Vulkan] virtual textures: hardware sparse path")
		} else {
			log.warn("[BF_GPU/Vulkan] virtual textures: graphics queue lacks sparse binding; falling back to full upload")
			VULKAN_STATE.sparse_residency_available = false
			VULKAN_STATE.sparse_binding_available = false
			VULKAN_STATE.sparse_residency_image_2d_available = false
			VULKAN_STATE.sparse_residency_aliased_available = false
		}
	}
	return true
}

// vulkan_device_extension_properties enumerates the device's extensions once;
// callers test membership with device_extension_present.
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
	// Missing KHR_swapchain is fatal; optional extensions only warn and the
	// consuming feature gates itself on the resulting device flag.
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
	// VK_EXT_descriptor_buffer's feature struct is only chained when the
	// extension is exposed; querying an unsupported feature struct is a
	// validation error on strict drivers.
	descriptor_buffer_features := vk.PhysicalDeviceDescriptorBufferFeaturesEXT {
		sType = .PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
	}
	descriptor_buffer_ext := device_extension_present(extensions, "VK_EXT_descriptor_buffer")
	if descriptor_buffer_ext {
		features13.pNext = &descriptor_buffer_features
	}
	vk.GetPhysicalDeviceFeatures2(device, &features2)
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
	// Optional features: record availability so device creation only requests
	// what the physical device exposes (requesting an unsupported feature is a
	// hard vkCreateDevice error on most drivers).
	VULKAN_STATE.timeline_semaphore_available = features12.timelineSemaphore == true
	if !VULKAN_STATE.timeline_semaphore_available {
		log.warn("[BF_GPU/Vulkan] timelineSemaphore not supported; timeline-based completion tracking disabled")
	}
	VULKAN_STATE.host_query_reset_available = features12.hostQueryReset == true
	if !VULKAN_STATE.host_query_reset_available {
		log.warn("[BF_GPU/Vulkan] hostQueryReset not supported; falling back to vkCmdResetQueryPool")
	}
	VULKAN_STATE.descriptor_binding_sampled_image_update_after_bind_available = features12.descriptorBindingSampledImageUpdateAfterBind == true
	if !VULKAN_STATE.descriptor_binding_sampled_image_update_after_bind_available {
		log.warn("[BF_GPU/Vulkan] descriptorBindingSampledImageUpdateAfterBind not supported; bindless texture array may be partially-bound only")
	}

	// Sparse residency (core since 1.1): the virtual-texture path binds tiles of a
	// sparse image to physical memory. Detect it so the streamer can pick the
	// hardware path and fall back to software otherwise.
	VULKAN_STATE.sparse_binding_available = features2.features.sparseBinding == true
	VULKAN_STATE.sparse_residency_image_2d_available = features2.features.sparseResidencyImage2D == true
	VULKAN_STATE.sparse_residency_aliased_available = features2.features.sparseResidencyAliased == true
	VULKAN_STATE.sparse_residency_available =
		VULKAN_STATE.sparse_binding_available && VULKAN_STATE.sparse_residency_image_2d_available
	if VULKAN_STATE.sparse_residency_available {
		log.infof(
			"[BF_GPU/Vulkan] sparse residency features available (image2D, aliased=%v)",
			VULKAN_STATE.sparse_residency_aliased_available,
		)
	}

	// 1.2 features the renderer wants when the driver offers them.
	VULKAN_STATE.scalar_block_layout_available = features12.scalarBlockLayout == true
	VULKAN_STATE.storage_buffer_8bit_access_available = features12.storageBuffer8BitAccess == true
	VULKAN_STATE.uniform_and_storage_buffer_8bit_access_available = features12.uniformAndStorageBuffer8BitAccess == true
	VULKAN_STATE.vulkan_memory_model_available = features12.vulkanMemoryModel == true
	VULKAN_STATE.vulkan_memory_model_device_scope_available = features12.vulkanMemoryModelDeviceScope == true
	VULKAN_STATE.separate_depth_stencil_layouts_available = features12.separateDepthStencilLayouts == true
	VULKAN_STATE.shader_float16_available = features12.shaderFloat16 == true
	VULKAN_STATE.shader_int8_available = features12.shaderInt8 == true
	VULKAN_STATE.descriptor_binding_uniform_buffer_update_after_bind_available = features12.descriptorBindingUniformBufferUpdateAfterBind == true
	VULKAN_STATE.descriptor_binding_storage_buffer_update_after_bind_available = features12.descriptorBindingStorageBufferUpdateAfterBind == true
	VULKAN_STATE.descriptor_binding_storage_image_update_after_bind_available = features12.descriptorBindingStorageImageUpdateAfterBind == true
	VULKAN_STATE.descriptor_binding_update_unused_while_pending_available = features12.descriptorBindingUpdateUnusedWhilePending == true
	VULKAN_STATE.shader_storage_buffer_array_non_uniform_indexing_available = features12.shaderStorageBufferArrayNonUniformIndexing == true
	VULKAN_STATE.shader_sampled_image_array_non_uniform_indexing_available = features12.shaderSampledImageArrayNonUniformIndexing == true
	VULKAN_STATE.shader_uniform_buffer_array_non_uniform_indexing_available = features12.shaderUniformBufferArrayNonUniformIndexing == true
	VULKAN_STATE.storage_push_constant_8_available = features12.storagePushConstant8 == true

	// 1.3 features the renderer wants when the driver offers them.
	VULKAN_STATE.subgroup_size_control_available = features13.subgroupSizeControl == true
	VULKAN_STATE.compute_full_subgroups_available = features13.computeFullSubgroups == true
	VULKAN_STATE.inline_uniform_block_available = features13.inlineUniformBlock == true
	VULKAN_STATE.private_data_available = features13.privateData == true
	VULKAN_STATE.pipeline_creation_cache_control_available = features13.pipelineCreationCacheControl == true
	VULKAN_STATE.shader_demote_to_helper_invocation_available = features13.shaderDemoteToHelperInvocation == true
	VULKAN_STATE.shader_terminate_invocation_available = features13.shaderTerminateInvocation == true
	VULKAN_STATE.maintenance_4_available = features13.maintenance4 == true

	// Pre-1.1 features, requested only when the device reports them.
	VULKAN_STATE.multi_draw_indirect_available = features2.features.multiDrawIndirect == true
	VULKAN_STATE.draw_indirect_first_instance_available = features2.features.drawIndirectFirstInstance == true
	VULKAN_STATE.depth_clamp_available = features2.features.depthClamp == true
	VULKAN_STATE.depth_bias_clamp_available = features2.features.depthBiasClamp == true
	VULKAN_STATE.sampler_anisotropy_available = features2.features.samplerAnisotropy == true
	VULKAN_STATE.fragment_stores_and_atomics_available = features2.features.fragmentStoresAndAtomics == true
	VULKAN_STATE.vertex_pipeline_stores_and_atomics_available = features2.features.vertexPipelineStoresAndAtomics == true
	VULKAN_STATE.shader_int16_available = features2.features.shaderInt16 == true
	// buffer_reference addresses buffers with 64-bit pointers, but some
	// drivers resolve those without advertising shaderInt64, so its absence
	// is informational. gl_DrawID/gl_InstanceIndex do need
	// shaderDrawParameters, hence the warning.
	VULKAN_STATE.shader_int64_available = features2.features.shaderInt64 == true
	VULKAN_STATE.shader_draw_parameters_available = features11.shaderDrawParameters == true
	VULKAN_STATE.storage_buffer_16bit_access_available = features11.storageBuffer16BitAccess == true
	if !VULKAN_STATE.shader_int64_available {
		log.info("[BF_GPU/Vulkan] shaderInt64 feature bit not reported; buffer_reference addresses still resolve as 64-bit pointers on this driver")
	}
	if !VULKAN_STATE.shader_draw_parameters_available {
		log.warn("[BF_GPU/Vulkan] shaderDrawParameters not reported; gl_DrawID/gl_InstanceIndex may be undefined")
	}
	VULKAN_STATE.shader_storage_image_read_without_format_available = features2.features.shaderStorageImageReadWithoutFormat == true
	VULKAN_STATE.fill_mode_non_solid_available = features2.features.fillModeNonSolid == true
	VULKAN_STATE.wide_lines_available = features2.features.wideLines == true
	VULKAN_STATE.large_points_available = features2.features.largePoints == true
	VULKAN_STATE.image_cube_array_available = features2.features.imageCubeArray == true
	VULKAN_STATE.independent_blend_available = features2.features.independentBlend == true
	VULKAN_STATE.logic_op_available = features2.features.logicOp == true
	VULKAN_STATE.dual_src_blend_available = features2.features.dualSrcBlend == true
	VULKAN_STATE.multi_viewport_available = features2.features.multiViewport == true
	VULKAN_STATE.alpha_to_one_available = features2.features.alphaToOne == true
	VULKAN_STATE.sample_rate_shading_available = features2.features.sampleRateShading == true
	VULKAN_STATE.occlusion_query_precise_available = features2.features.occlusionQueryPrecise == true
	VULKAN_STATE.pipeline_statistics_query_available = features2.features.pipelineStatisticsQuery == true
	VULKAN_STATE.texture_compression_bc_available = features2.features.textureCompressionBC == true
	VULKAN_STATE.texture_compression_etc2_available = features2.features.textureCompressionETC2 == true
	VULKAN_STATE.texture_compression_astc_ldr_available = features2.features.textureCompressionASTC_LDR == true
	VULKAN_STATE.variable_multisample_rate_available = features2.features.variableMultisampleRate == true
	VULKAN_STATE.inherited_queries_available = features2.features.inheritedQueries == true
	VULKAN_STATE.shader_image_gather_extended_available = features2.features.shaderImageGatherExtended == true
	VULKAN_STATE.shader_storage_image_extended_formats_available = features2.features.shaderStorageImageExtendedFormats == true
	VULKAN_STATE.shader_storage_image_multisample_available = features2.features.shaderStorageImageMultisample == true
	VULKAN_STATE.robust_buffer_access_available = features2.features.robustBufferAccess == true

	// VK_EXT_descriptor_buffer is the optional bindless path; the renderer
	// falls back to descriptor-indexing + UPDATE_AFTER_BIND sets when either
	// the extension or its descriptorBuffer feature is absent.
	VULKAN_STATE.descriptor_buffer_available = descriptor_buffer_ext && descriptor_buffer_features.descriptorBuffer == true
	if VULKAN_STATE.descriptor_buffer_available {
		log.info("[BF_GPU/Vulkan] VK_EXT_descriptor_buffer available; profile defaults the buffer backend when recommended (BF_GPU_DESCRIPTOR_BUFFER=0 forces sets)")
	} else if descriptor_buffer_ext {
		log.warn("[BF_GPU/Vulkan] VK_EXT_descriptor_buffer present but descriptorBuffer feature unavailable; using descriptor sets")
	}
	VULKAN_STATE.mesh_shader_extension_available = device_extension_present(extensions, "VK_EXT_mesh_shader")

	// A non-graphics transfer family enables the async asset-streaming path;
	// without one everything collapses onto the graphics queue.
	queue_count: u32
	vk.GetPhysicalDeviceQueueFamilyProperties(device, &queue_count, nil)
	if queue_count > 0 {
		qprops := make([]vk.QueueFamilyProperties, queue_count)
		defer delete(qprops)
		vk.GetPhysicalDeviceQueueFamilyProperties(device, &queue_count, raw_data(qprops))
		VULKAN_STATE.dedicated_transfer_queue_available = false
		VULKAN_STATE.dedicated_compute_queue_available = false
		for qp in qprops {
			if .TRANSFER in qp.queueFlags && .GRAPHICS not_in qp.queueFlags && .COMPUTE not_in qp.queueFlags {
				VULKAN_STATE.dedicated_transfer_queue_available = true
			}
			if .COMPUTE in qp.queueFlags && .GRAPHICS not_in qp.queueFlags {
				VULKAN_STATE.dedicated_compute_queue_available = true
			}
		}
		if VULKAN_STATE.dedicated_transfer_queue_available {
			log.info("[BF_GPU/Vulkan] dedicated transfer queue family present; async asset streaming enabled")
		}
		if VULKAN_STATE.dedicated_compute_queue_available {
			log.info("[BF_GPU/Vulkan] dedicated compute queue family present; compute work can run off the graphics queue")
		}
	}
	return true
}

//* SWAPCHAIN
	vulkan_query_surface_capabilities :: proc(
	device: vk.PhysicalDevice,
	surface: vk.SurfaceKHR,
) -> (
	vk.SurfaceCapabilitiesKHR,
	bool,
) {
	capabilities := vk.SurfaceCapabilitiesKHR{}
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
	// Temporary A/B override for frame-time diagnosis; env wins over settings.
	if env := os.get_env_alloc("BF_GPU_PRESENT_MODE", context.temp_allocator); len(env) > 0 {
		switch env {
		case "immediate": return .IMMEDIATE
		case "mailbox":   return .MAILBOX
		case "fifo":      return .FIFO
		}
	}
	// The settings preference, then the historical mailbox -> immediate ->
	// FIFO fallback when the surface does not offer it.
	switch MODULE_STATE_VALUE.settings.vsync {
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
	// currentExtent == 0xFFFFFFFF means "choose one", clamped to the range
	// the surface supports.
	if capabilities.currentExtent.width != 0xFFFFFFFF do return capabilities.currentExtent
	return vk.Extent2D {
		width  = clamp(width, capabilities.minImageExtent.width, capabilities.maxImageExtent.width),
		height = clamp(height, capabilities.minImageExtent.height, capabilities.maxImageExtent.height),
	}
}
vulkan_create_swapchain :: proc() -> bool {
	device := VULKAN_STATE.physical_device
	capabilities, ok := vulkan_query_surface_capabilities(device, VULKAN_STATE.surface)
	if !ok do return false
	formats, ok2 := vulkan_query_surface_formats(device, VULKAN_STATE.surface)
	if !ok2 do return false
	defer delete(formats)
	present_modes, ok3 := vulkan_query_present_modes(device, VULKAN_STATE.surface)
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

	if VULKAN_STATE.swapchain.image_layouts != nil {
		delete(VULKAN_STATE.swapchain.image_layouts)
	}
	VULKAN_STATE.swapchain.image_layouts = make([]vk.ImageLayout, image_count)

	for i in 0 ..< image_count {
		VULKAN_STATE.swapchain.image_layouts[i] = .UNDEFINED
	}

	queue_indices := [2]u32{VULKAN_STATE.queues.graphics, VULKAN_STATE.queues.present}

	create_info := vk.SwapchainCreateInfoKHR {
		sType            = .SWAPCHAIN_CREATE_INFO_KHR,
		surface          = VULKAN_STATE.surface,
		minImageCount    = image_count,
		imageFormat      = surface_format.format,
		imageColorSpace  = surface_format.colorSpace,
		imageExtent      = extent,
		imageArrayLayers = 1,
		// TRANSFER_SRC is required by the capture harness (image -> buffer
		// readback). Without it the copy is invalid and validation rejects
		// the capture's layout transition.
		imageUsage       = {.COLOR_ATTACHMENT, .TRANSFER_SRC, .TRANSFER_DST},
		preTransform     = capabilities.currentTransform,
		compositeAlpha   = {.OPAQUE},
		presentMode      = present_mode,
		clipped          = true,
		oldSwapchain     = {},
	}

	if VULKAN_STATE.queues.graphics != VULKAN_STATE.queues.present {
		create_info.imageSharingMode = .CONCURRENT
		create_info.queueFamilyIndexCount = 2
		create_info.pQueueFamilyIndices = &queue_indices[0]
	} else {
		create_info.imageSharingMode = .EXCLUSIVE
	}

	// vkCreateSwapchainKHR is resolved via the instance, but the vendor
	// loader can return NULL right after CreateInstance; re-running the load
	// with the now-stable instance is a safe idempotent var-set.
	if cast(rawptr)vk.CreateSwapchainKHR == nil {
		vk.load_proc_addresses_instance(VULKAN_STATE.instance)
	}

	result := vk.CreateSwapchainKHR(
		VULKAN_STATE.device,
		&create_info,
		nil,
		&VULKAN_STATE.swapchain.handle,
	)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vkCreateSwapchainKHR failed: %v", result)
		return false
	}

	VULKAN_STATE.swapchain.format = surface_format.format
	VULKAN_STATE.swapchain.extent = extent

	result = vk.GetSwapchainImagesKHR(
		VULKAN_STATE.device,
		VULKAN_STATE.swapchain.handle,
		&image_count,
		nil,
	)
	if result != .SUCCESS || image_count == 0 {
		log.errorf("[BF_GPU/Vulkan] vkGetSwapchainImagesKHR failed: %v", result)
		vulkan_destroy_swapchain()
		return false
	}
	VULKAN_STATE.swapchain.images = make([]vk.Image, image_count)
	result = vk.GetSwapchainImagesKHR(
		VULKAN_STATE.device,
		VULKAN_STATE.swapchain.handle,
		&image_count,
		raw_data(VULKAN_STATE.swapchain.images),
	)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] vkGetSwapchainImagesKHR failed: %v", result)
		delete(VULKAN_STATE.swapchain.images)
		VULKAN_STATE.swapchain.images = nil
		vk.DestroySwapchainKHR(VULKAN_STATE.device, VULKAN_STATE.swapchain.handle, nil)
		VULKAN_STATE.swapchain.handle = {}
		return false
	}

	VULKAN_STATE.swapchain.image_count = image_count

	log.infof(
		"[BF_GPU/Vulkan] Swapchain created: %dx%d, images=%d, presentMode=%v, available=%v",
		extent.width,
		extent.height,
		image_count,
		present_mode,
		present_modes,
	)

	// Keep the renderer's viewport in lockstep with the live swapchain extent.
	renderer_set_viewport(f32(extent.width), f32(extent.height))

	return true
}
vulkan_create_swapchain_image_views :: proc() -> bool {
	swapchain := &VULKAN_STATE.swapchain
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
			VULKAN_STATE.device,
			&create_info,
			nil,
			&swapchain.image_views[i],
		)
		if result != .SUCCESS {
			log.errorf("[BF_GPU/Vulkan] vkCreateImageView for swapchain image %d: %v", i, result)
			for j in 0 ..< i {
				vk.DestroyImageView(VULKAN_STATE.device, swapchain.image_views[j], nil)
			}
			delete(swapchain.image_views)
			swapchain.image_views = nil

			for semaphore in swapchain.render_finished {
				if semaphore != {} {
					vk.DestroySemaphore(VULKAN_STATE.device, semaphore, nil)
				}
			}
			delete(swapchain.render_finished)
			swapchain.render_finished = nil
			return false
		}
	}

	// One render-finished semaphore per swapchain image; they live and die
	// with the swapchain.
	swapchain.render_finished = make([]vk.Semaphore, swapchain.image_count)
	semaphore_info := vk.SemaphoreCreateInfo {
		sType = .SEMAPHORE_CREATE_INFO,
	}
	for i in 0 ..< swapchain.image_count {
		result := vk.CreateSemaphore(
			VULKAN_STATE.device,
			&semaphore_info,
			nil,
			&swapchain.render_finished[i],
		)
		if result != .SUCCESS {
			log.errorf("[BF_GPU/Vulkan] render_finished semaphore %d creation failed: %v", i, result)
			for j in 0 ..< i {
				vk.DestroySemaphore(VULKAN_STATE.device, swapchain.render_finished[j], nil)
			}
			delete(swapchain.render_finished)
			swapchain.render_finished = nil
			return false
		}
	}
	return true
}
vulkan_destroy_swapchain :: proc() {
	swapchain := &VULKAN_STATE.swapchain
	for view in swapchain.image_views {
		if view != {} {
			vk.DestroyImageView(VULKAN_STATE.device, view, nil)
		}
	}
	delete(swapchain.image_views)
	swapchain.image_views = nil

	if VULKAN_STATE.device != nil {
		for semaphore in swapchain.render_finished {
			if semaphore != {} {
				vk.DestroySemaphore(VULKAN_STATE.device, semaphore, nil)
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
		vk.DestroySwapchainKHR(VULKAN_STATE.device, swapchain.handle, nil)
		swapchain.handle = {}
	}

	swapchain^ = {}
}
//* SWAPCHAIN RUNTIME
vulkan_acquire_next_image :: proc(frame: ^Vulkan_Frame) -> (u32, vk.Result) {
	image_index: u32
	// Always non-blocking: Windows WSI (DXGI) does not reliably honour the
	// acquire timeout when the surface is occluded/minimised and can stall
	// for seconds, starving the asset loader. A skipped frame is retried next
	// tick instead.
	ACQUIRE_TIMEOUT_NS :: u64(0)
	result := vk.AcquireNextImageKHR(
		VULKAN_STATE.device,
		VULKAN_STATE.swapchain.handle,
		ACQUIRE_TIMEOUT_NS,
		frame.image_available,
		{},
		&image_index,
	)
	return image_index, result
}

vulkan_find_queue_families :: proc(device: vk.PhysicalDevice) -> Vulkan_Queue_Family {
	result := Vulkan_Queue_Family{}
	count: u32

	vk.GetPhysicalDeviceQueueFamilyProperties(device, &count, nil)
	properties := make([]vk.QueueFamilyProperties, count)
	defer delete(properties)

	vk.GetPhysicalDeviceQueueFamilyProperties(device, &count, raw_data(properties))

	// First pass: prefer dedicated compute/transfer families. The transfer /
	// compute bits are set on virtually every graphics family, so filter on
	// "no graphics" to find the dedicated families discrete GPUs expose.
	for props, i in properties {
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

	// Second pass: graphics + present + any missing compute/transfer. With no
	// dedicated family the graphics family supports both, so fall back to it
	// rather than rejecting the device.
	for props, i in properties {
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
		if sdl.Vulkan_GetPresentationSupport(VULKAN_STATE.instance, device, family) {
			if !result.has_present {
				result.present = family
				result.has_present = true
			}
		}
	}

	// Third pass: prefer a non-graphics family for compute/transfer even when
	// it is not dedicated, so work lands on a less-loaded queue.
	for props, i in properties {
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

//* Physical Device
vulkan_create_device :: proc() -> bool {
	queues := VULKAN_STATE.queues
	priority: f32 = 1.0
	queue_infos: [dynamic]vk.DeviceQueueCreateInfo

	vulkan_append_unique_queue_family(&queue_infos, queues.graphics, &priority)
	vulkan_append_unique_queue_family(&queue_infos, queues.compute, &priority)
	vulkan_append_unique_queue_family(&queue_infos, queues.transfer, &priority)
	vulkan_append_unique_queue_family(&queue_infos, queues.present, &priority)

	// Required extensions are enabled unconditionally; optional ones only
	// when the physical device exposes them (forcing an absent extension is
	// a hard VK_ERROR_EXTENSION_NOT_PRESENT).
	extensions := vulkan_device_extension_properties(VULKAN_STATE.physical_device)
	defer delete(extensions)
	enabled_extensions: [dynamic]cstring
	defer delete(enabled_extensions)
	for extension in BF_GPU_REQUIRED_DEVICE_EXTENSIONS {
		append(&enabled_extensions, extension)
	}
	for extension in BF_GPU_OPTIONAL_DEVICE_EXTENSIONS {
		if !device_extension_present(extensions, extension) do continue
		if string(extension) == "VK_EXT_graphics_pipeline_library" {
			// GPL is only enabled with its required companion extension.
			if !device_extension_present(extensions, "VK_KHR_pipeline_library") {
				log.warn("[BF_GPU/Vulkan] VK_EXT_graphics_pipeline_library requires VK_KHR_pipeline_library; skipping")
				continue
			}
			append(&enabled_extensions, "VK_KHR_pipeline_library")
		}
		append(&enabled_extensions, extension)
	}

	// VK_EXT_robustness2: bounds-check out-of-range descriptor/buffer reads so a
	// stray streamed-geometry access returns zero instead of taking down the
	// device. Enabled only when the driver reports the feature; requesting an
	// unsupported feature is a hard vkCreateDevice error.
	robustness2_support := vk.PhysicalDeviceRobustness2FeaturesEXT {
		sType = .PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT,
	}
	robustness2_query := vk.PhysicalDeviceFeatures2 {
		sType = .PHYSICAL_DEVICE_FEATURES_2,
		pNext = &robustness2_support,
	}
	vk.GetPhysicalDeviceFeatures2(VULKAN_STATE.physical_device, &robustness2_query)
	robustness2_enabled := device_extension_present(extensions, "VK_EXT_robustness2") && robustness2_support.robustBufferAccess2 == true
	if robustness2_enabled {
		append(&enabled_extensions, "VK_EXT_robustness2")
	}

	features13 := vk.PhysicalDeviceVulkan13Features {
		sType                        = .PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
		dynamicRendering             = true,
		synchronization2             = true,
		subgroupSizeControl           = b32(VULKAN_STATE.subgroup_size_control_available),
		computeFullSubgroups          = b32(VULKAN_STATE.compute_full_subgroups_available),
		inlineUniformBlock            = b32(VULKAN_STATE.inline_uniform_block_available),
		privateData                   = b32(VULKAN_STATE.private_data_available),
		pipelineCreationCacheControl  = b32(VULKAN_STATE.pipeline_creation_cache_control_available),
		shaderDemoteToHelperInvocation = b32(VULKAN_STATE.shader_demote_to_helper_invocation_available),
		shaderTerminateInvocation     = b32(VULKAN_STATE.shader_terminate_invocation_available),
		maintenance4                  = b32(VULKAN_STATE.maintenance_4_available),
	}

	features12 := vk.PhysicalDeviceVulkan12Features {
		sType                                    = .PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
		bufferDeviceAddress                      = true,
		descriptorIndexing                       = true,
		runtimeDescriptorArray                   = true,
		descriptorBindingPartiallyBound          = true,
		descriptorBindingVariableDescriptorCount = true,
		descriptorBindingSampledImageUpdateAfterBind = b32(
			VULKAN_STATE.descriptor_binding_sampled_image_update_after_bind_available,
		),
		drawIndirectCount                        = true,
		timelineSemaphore                        = b32(VULKAN_STATE.timeline_semaphore_available),
		hostQueryReset                           = b32(VULKAN_STATE.host_query_reset_available),
		scalarBlockLayout                        = b32(VULKAN_STATE.scalar_block_layout_available),
		storageBuffer8BitAccess                  = b32(VULKAN_STATE.storage_buffer_8bit_access_available),
		uniformAndStorageBuffer8BitAccess        = b32(VULKAN_STATE.uniform_and_storage_buffer_8bit_access_available),
		vulkanMemoryModel                        = b32(VULKAN_STATE.vulkan_memory_model_available),
		vulkanMemoryModelDeviceScope             = b32(VULKAN_STATE.vulkan_memory_model_device_scope_available),
		separateDepthStencilLayouts              = b32(VULKAN_STATE.separate_depth_stencil_layouts_available),
		shaderFloat16                            = b32(VULKAN_STATE.shader_float16_available),
		shaderInt8                               = b32(VULKAN_STATE.shader_int8_available),
		descriptorBindingUniformBufferUpdateAfterBind = b32(
			VULKAN_STATE.descriptor_binding_uniform_buffer_update_after_bind_available,
		),
		descriptorBindingStorageBufferUpdateAfterBind = b32(
			VULKAN_STATE.descriptor_binding_storage_buffer_update_after_bind_available,
		),
		descriptorBindingStorageImageUpdateAfterBind = b32(
			VULKAN_STATE.descriptor_binding_storage_image_update_after_bind_available,
		),
		descriptorBindingUpdateUnusedWhilePending   = b32(
			VULKAN_STATE.descriptor_binding_update_unused_while_pending_available,
		),
		shaderStorageBufferArrayNonUniformIndexing = b32(
			VULKAN_STATE.shader_storage_buffer_array_non_uniform_indexing_available,
		),
		shaderSampledImageArrayNonUniformIndexing = b32(
			VULKAN_STATE.shader_sampled_image_array_non_uniform_indexing_available,
		),
		shaderUniformBufferArrayNonUniformIndexing = b32(
			VULKAN_STATE.shader_uniform_buffer_array_non_uniform_indexing_available,
		),
		storagePushConstant8                       = b32(VULKAN_STATE.storage_push_constant_8_available),
	}
	features12.pNext = &features13

	// Vulkan 1.1 features the shaders need: shaderDrawParameters makes
	// gl_DrawID/gl_InstanceIndex well-defined for indirect draws, and
	// storageBuffer16BitAccess matches the 16-bit storage they declare.
	features11 := vk.PhysicalDeviceVulkan11Features {
		sType                    = .PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
		shaderDrawParameters     = b32(VULKAN_STATE.shader_draw_parameters_available),
		storageBuffer16BitAccess = b32(VULKAN_STATE.storage_buffer_16bit_access_available),
		pNext                    = &features12,
	}

	// Pre-1.1 features are passed through pEnabledFeatures (the struct has
	// no sType/pNext); the 1.2/1.3 structs above are chained via pNext.
	robust_ba := VULKAN_STATE.robust_buffer_access_available
	if env := os.get_env_alloc("BF_GPU_NO_ROBUST", context.temp_allocator); len(env) > 0 {
		robust_ba = false
	}
	features_v10 := vk.PhysicalDeviceFeatures {
		robustBufferAccess                   = b32(robust_ba),
		fullDrawIndexUint32                   = true, // uint32 indices used by the renderer
		imageCubeArray                       = b32(VULKAN_STATE.image_cube_array_available),
		sparseBinding                        = b32(VULKAN_STATE.sparse_binding_available),
		sparseResidencyImage2D               = b32(VULKAN_STATE.sparse_residency_image_2d_available),
		sparseResidencyAliased               = b32(VULKAN_STATE.sparse_residency_aliased_available),
		independentBlend                     = b32(VULKAN_STATE.independent_blend_available),
		multiDrawIndirect                    = b32(VULKAN_STATE.multi_draw_indirect_available),
		drawIndirectFirstInstance            = b32(VULKAN_STATE.draw_indirect_first_instance_available),
		depthClamp                           = b32(VULKAN_STATE.depth_clamp_available),
		depthBiasClamp                       = b32(VULKAN_STATE.depth_bias_clamp_available),
		fillModeNonSolid                     = b32(VULKAN_STATE.fill_mode_non_solid_available),
		wideLines                            = b32(VULKAN_STATE.wide_lines_available),
		largePoints                          = b32(VULKAN_STATE.large_points_available),
		alphaToOne                           = b32(VULKAN_STATE.alpha_to_one_available),
		multiViewport                        = b32(VULKAN_STATE.multi_viewport_available),
		samplerAnisotropy                    = b32(VULKAN_STATE.sampler_anisotropy_available),
		textureCompressionETC2               = b32(VULKAN_STATE.texture_compression_etc2_available),
		textureCompressionASTC_LDR           = b32(VULKAN_STATE.texture_compression_astc_ldr_available),
		textureCompressionBC                 = b32(VULKAN_STATE.texture_compression_bc_available),
		occlusionQueryPrecise                = b32(VULKAN_STATE.occlusion_query_precise_available),
		pipelineStatisticsQuery              = b32(VULKAN_STATE.pipeline_statistics_query_available),
		vertexPipelineStoresAndAtomics       = b32(VULKAN_STATE.vertex_pipeline_stores_and_atomics_available),
		fragmentStoresAndAtomics             = b32(VULKAN_STATE.fragment_stores_and_atomics_available),
		shaderImageGatherExtended            = b32(VULKAN_STATE.shader_image_gather_extended_available),
		shaderStorageImageExtendedFormats    = b32(VULKAN_STATE.shader_storage_image_extended_formats_available),
		shaderStorageImageMultisample        = b32(VULKAN_STATE.shader_storage_image_multisample_available),
		shaderStorageImageReadWithoutFormat  = b32(VULKAN_STATE.shader_storage_image_read_without_format_available),
		shaderStorageImageWriteWithoutFormat = true, // standard for compute writes
		shaderInt16                          = b32(VULKAN_STATE.shader_int16_available),
		shaderInt64                          = b32(VULKAN_STATE.shader_int64_available),
		sampleRateShading                    = b32(VULKAN_STATE.sample_rate_shading_available),
		dualSrcBlend                         = b32(VULKAN_STATE.dual_src_blend_available),
		logicOp                              = b32(VULKAN_STATE.logic_op_available),
		variableMultisampleRate              = b32(VULKAN_STATE.variable_multisample_rate_available),
		inheritedQueries                     = b32(VULKAN_STATE.inherited_queries_available),
	}

	// VK_EXT_mesh_shader feature chain; ignored by the driver unless the
	// extension was added to enabled_extensions above. The task/mesh bits are
	// read back after CreateDevice to set mesh_shader_supported.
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

	// VK_EXT_descriptor_buffer chain: only requested when enabled, and only
	// advertising the plain descriptor-buffer feature the renderer uses.
	descriptor_buffer_features: vk.PhysicalDeviceDescriptorBufferFeaturesEXT
	descriptor_buffer_enabled := device_extension_present(extensions, "VK_EXT_descriptor_buffer")
	if descriptor_buffer_enabled {
		descriptor_buffer_features = vk.PhysicalDeviceDescriptorBufferFeaturesEXT {
			sType            = .PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT,
			descriptorBuffer = b32(VULKAN_STATE.descriptor_buffer_available),
		}
		descriptor_buffer_features.pNext = var_chain
		var_chain = &descriptor_buffer_features
	}
	// VK_EXT_robustness2 feature chain, prepended when enabled.
	robustness2_features: vk.PhysicalDeviceRobustness2FeaturesEXT
	if robustness2_enabled {
		robustness2_features = vk.PhysicalDeviceRobustness2FeaturesEXT {
			sType               = .PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT,
			robustBufferAccess2 = true,
			robustImageAccess2  = true,
			nullDescriptor      = true,
		}
		robustness2_features.pNext = var_chain
		var_chain = &robustness2_features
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
		VULKAN_STATE.physical_device,
		&create_info,
		nil,
		&VULKAN_STATE.device,
	)
	if result != .SUCCESS {
		log.error("[BF_GPU/Vulkan] vkCreateDevice failed: %v", result)
		return false
	}
	if robustness2_enabled {
		log.info("[BF_GPU/Vulkan] VK_EXT_robustness2 enabled (robustBufferAccess2, robustImageAccess2, nullDescriptor)")
	}

	vk.load_proc_addresses_device(VULKAN_STATE.device)
	VULKAN_STATE.memory_budget_available = device_extension_present(extensions, "VK_EXT_memory_budget")
	vk.GetDeviceQueue(VULKAN_STATE.device, queues.graphics, 0, &VULKAN_STATE.graphics_queue)
	vk.GetDeviceQueue(VULKAN_STATE.device, queues.compute, 0, &VULKAN_STATE.compute_queue)
	vk.GetDeviceQueue(VULKAN_STATE.device, queues.transfer, 0, &VULKAN_STATE.transfer_queue)
	vk.GetDeviceQueue(VULKAN_STATE.device, queues.present, 0, &VULKAN_STATE.present_queue)

	// Extension presence is not enough: the driver must also report the
	// taskShader / meshShader features, which the pNext chain surfaced.
	VULKAN_STATE.mesh_shader_supported = mesh_shader_enabled && mesh_shader_features.taskShader == true && mesh_shader_features.meshShader == true

	log.infof(
		"[BF_GPU/Vulkan] Device queues: graphics=%d compute=%d transfer=%d present=%d meshShaders=%v",
		queues.graphics,
		queues.compute,
		queues.transfer,
		queues.present,
		VULKAN_STATE.mesh_shader_supported,
	)
	if VULKAN_STATE.physical_device != nil {
		props := vk.PhysicalDeviceProperties{}
		vk.GetPhysicalDeviceProperties(VULKAN_STATE.physical_device, &props)
		log.infof("[BF_GPU/Vulkan] Device: %s (api %d.%d.%d)", cstring(&props.deviceName[0]),
			props.apiVersion >> 22, (props.apiVersion >> 12) & 0x3FF, props.apiVersion & 0xFFF)
		driver_props := vk.PhysicalDeviceDriverProperties {
			sType = .PHYSICAL_DEVICE_DRIVER_PROPERTIES,
		}
		props2 := vk.PhysicalDeviceProperties2 {
			sType = .PHYSICAL_DEVICE_PROPERTIES_2,
			pNext = &driver_props,
		}
		vk.GetPhysicalDeviceProperties2(VULKAN_STATE.physical_device, &props2)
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

	// Capability tiers: the core row is required (the device was only accepted
	// with all of it); everything else is an optional accelerator.
	log.infof(
		"[BF_GPU/Vulkan] Tier: core=required perf[descriptorBuffer=%v multiDrawIndirect=%v subgroups=%v pipelineLibrary=%v memoryBudget=%v] geometry[meshShaders=%v fragmentShadingRate=%v] integrated=%v",
		VULKAN_STATE.descriptor_buffer_available,
		VULKAN_STATE.multi_draw_indirect_available,
		VULKAN_STATE.compute_full_subgroups_available || VULKAN_STATE.subgroup_size_control_available,
		device_extension_present(extensions, "VK_EXT_graphics_pipeline_library"),
		device_extension_present(extensions, "VK_EXT_memory_budget"),
		VULKAN_STATE.mesh_shader_supported,
		device_extension_present(extensions, "VK_KHR_fragment_shading_rate"),
		VULKAN_STATE.integrated_gpu,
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

// Per-frame command pools + buffers (MAX_FRAMES_IN_FLIGHT). RESET_COMMAND_BUFFER
// lets each frame re-record its buffer in place.
vulkan_create_command_resources :: proc() -> bool {
	compute_family := VULKAN_STATE.queues.compute
	// Compute pools exist only when the culling chain can run off the
	// graphics queue; a shared family would serialise and gain nothing.
	create_compute := VULKAN_STATE.async_compute_requested && vulkan_async_compute_supported()

	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		frame := &VULKAN_STATE.frames[i]
		pool_info := vk.CommandPoolCreateInfo {
			sType            = .COMMAND_POOL_CREATE_INFO,
			flags            = {.RESET_COMMAND_BUFFER},
			queueFamilyIndex = VULKAN_STATE.queues.graphics,
		}
		result := vk.CreateCommandPool(VULKAN_STATE.device, &pool_info, nil, &frame.command_pool)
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
			VULKAN_STATE.device,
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
				VULKAN_STATE.device,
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
				VULKAN_STATE.device,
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

// vulkan_destroy_compute_command_resources releases every per-slot compute
// pool. Safe to call at any point: zeroed handles are skipped.
@(private)
vulkan_destroy_compute_command_resources :: proc() {
	if VULKAN_STATE.device == nil do return
	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		frame := &VULKAN_STATE.frames[i]
		if frame.compute_command_pool != {} {
			vk.DestroyCommandPool(VULKAN_STATE.device, frame.compute_command_pool, nil)
		}
		frame.compute_command_pool = {}
		frame.compute_command_buffer = {}
	}
}

// The only binary semaphores outside the swapchain's per-image present
// semaphores are the per-frame acquire semaphores created here.
vulkan_create_sync_objects :: proc() -> bool {
	semaphore_info := vk.SemaphoreCreateInfo {
		sType = .SEMAPHORE_CREATE_INFO,
	}

	for i in 0 ..< MAX_FRAMES_IN_FLIGHT {
		frame := &VULKAN_STATE.frames[i]
		result := vk.CreateSemaphore(
			VULKAN_STATE.device,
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
	if VULKAN_STATE.memory_budget_available {
		flags |= {.EXT_MEMORY_BUDGET}
	}
	create_info := vma.AllocatorCreateInfo {
		flags            = flags,
		instance         = VULKAN_STATE.instance,
		physicalDevice   = VULKAN_STATE.physical_device,
		device           = VULKAN_STATE.device,
		pVulkanFunctions = &functions,
		vulkanApiVersion = BF_GPU_VULKAN_API_VERSION,
	}
	result := vma.CreateAllocator(create_info, &VULKAN_STATE.allocator)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] VMA allocator creation failed: %v", result)
		return false
	}
	// Persistent upload ring (fast path for scene + asset uploads); it lives
	// until vulkan_shutdown tears the allocator down.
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
	// Dedicated staging pool for defragmentation; fall back to the default
	// pools (and no defrag) if the pool cannot be created.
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
	result := vk.CreateSemaphore(VULKAN_STATE.device, &create_info, nil, out)
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] Timeline semaphore creation failed: %v", result)
		return false
	}
	return true
}
vulkan_create_timeline_semaphores :: proc() -> bool {
	if !vulkan_create_timeline_semaphore(0, &VULKAN_STATE.graphics_timeline) do return false
	if !vulkan_create_timeline_semaphore(0, &VULKAN_STATE.compute_timeline) do return false
	if !vulkan_create_timeline_semaphore(0, &VULKAN_STATE.transfer_timeline) do return false
	return true
}

//////////////////////////////////////////////////////////////////////////////////////
//* GPU_BACKEND REGISTRATION
//
// Implements the GPU_Backend vtable declared in Renderer.odin; the renderer
// calls into these through vulkan_register_backend() after vulkan_init
// succeeds.

@(private)
Vulkan_Buffer_Map :: map[Gpu_Buffer_Handle]^Vulkan_Buffer

@(private)
VULKAN_BUFFER_MAP: Vulkan_Buffer_Map

@(private)
VULKAN_BUFFER_NEXT_ID: u64 = 1 // 0 is reserved as the invalid handle

// vulkan_register_buffer_entry stores an already-allocated entry and returns
// its handle; the map owns the allocation.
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

// Last error reporting: the renderer never imports Vulkan, so failures are
// recorded in a fixed-size buffer (the error path must not allocate) and read
// back through GPU_Backend.last_error.

@(private)
VULKAN_LAST_ERROR: [256]u8

@(private)
VULKAN_LAST_ERROR_LEN: int = 0

// vulkan_set_last_error records a short description of the most recent
// backend failure.
vulkan_set_last_error :: proc(message: string) {
	n := min(len(message), len(VULKAN_LAST_ERROR))
	for i in 0..<n do VULKAN_LAST_ERROR[i] = message[i]
	VULKAN_LAST_ERROR_LEN = n
}

// vulkan_clear_last_error resets the recorded failure.
vulkan_clear_last_error :: proc() {
	VULKAN_LAST_ERROR_LEN = 0
}

// vulkan_backend_last_error is the GPU_Backend.last_error implementation.
vulkan_backend_last_error :: proc() -> string {
	return string(VULKAN_LAST_ERROR[:VULKAN_LAST_ERROR_LEN])
}

vulkan_register_backend :: proc() {
	register_gpu_backend(&VULKAN_BACKEND)
}

vulkan_unregister_backend :: proc() {
	unregister_gpu_backend()
	// Detach the buffer map so the next backend starts clean.
	clear(&VULKAN_BUFFER_MAP)
	VULKAN_BUFFER_NEXT_ID = 1
}

// Backend proc implementations.

// Forwarders for the GPU_Backend shader/pipeline slots; the real
// implementations live in Vk_Shader.odin / Vk_Pipeline.odin.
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
	if VULKAN_STATE.device == nil {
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
	// Renderer-managed persistent buffers are GPU-only storage buffers
	// reachable through buffer_device_address; other usages are added by the
	// frame layer when a pass binds them.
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

// gpu_buffer_usage_to_vk translates the host-side Gpu_Buffer_Usage bit-set;
// the single place the asset pipeline's usages meet vk.BufferUsageFlags.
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

// Arena-routed payloads are suballocated from the matching persistent
// GPU_Arena (handle backed by entry.arena); other usage sets get a
// one-VkBuffer-per-asset GPU_ONLY allocation.
vulkan_backend_create_asset_buffer :: proc(
	usage: Gpu_Buffer_Usage,
	size: u64,
	stride: u32,
) -> Gpu_Buffer_Handle {
	if VULKAN_STATE.device == nil {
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
		// Arena payloads are read through std430 buffer_reference, so the
		// offset respects the struct's 16-byte base alignment; uniform
		// pools need the descriptor's 256-byte alignment.
		align: u64 = 16
		if .Uniform_Buffer in usage do align = 256
		offset, alloc_size, ok := gpu_arena_allocate(arena, size, align)
		// Index payloads must all live in the one bindable arena buffer: the
		// traditional pass binds it once and draws with absolute firstIndex, so a
		// per-asset fallback would read the wrong buffer. Grow instead.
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
				MODULE_STATE_VALUE.frame_ctx.frame_idx,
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
	vbuf, ok := vulkan_create_buffer(vk.DeviceSize(size), vk_usage, .GPU_ONLY)
	if !ok {
		return Gpu_Buffer_Handle(0)
	}

	entry := new(Vulkan_Buffer)
	entry^ = vbuf
	entry.usage_flags = usage
	handle := vulkan_register_buffer_entry(entry)
	diag_record_asset_buffer_created_with_kind(
		diag_kind_from_usage(usage),
		MODULE_STATE_VALUE.frame_ctx.frame_idx,
	)
	_ = stride
	return handle
}

vulkan_backend_upload_buffer :: proc(handle: Gpu_Buffer_Handle, data: rawptr, size: u64) -> bool {
	entry, ok := VULKAN_BUFFER_MAP[handle]
	if !ok || entry == nil || data == nil || size == 0 {
		return false
	}
	// Diagnostics: track host->device bytes + upload count against the
	// pre-submit frame counter so the ring slot matches the renderer's frame.
	kind := entry.usage_flags != {} ? diag_kind_from_usage(entry.usage_flags) : .Unknown
	diag_record_upload_bandwidth_with_kind(kind, MODULE_STATE_VALUE.frame_ctx.frame_idx, size)
	diag_record_upload_count_with_kind(kind, MODULE_STATE_VALUE.frame_ctx.frame_idx)
	// Fast path: slice into the persistent upload ring; otherwise fall back to
	// a per-upload transient staging buffer.
	slot := u32(VULKAN_STATE.frame_index)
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

	frame := &VULKAN_STATE.frames[VULKAN_STATE.frame_index]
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
		// Suballocation: hand the (offset, size) back to the arena.
		// The underlying VkBuffer + VmaAllocation stay alive until
		// gpu_arena_shutdown_all runs at shutdown.
		gpu_arena_free(entry.arena, u64(entry.arena_offset), u64(entry.arena_size))
	} else if entry.buffer != {} && VULKAN_STATE.allocator != nil {
		vma.DestroyBuffer(VULKAN_STATE.allocator, entry.buffer, entry.allocation)
	}
	free(entry)
	delete_key(&VULKAN_BUFFER_MAP, handle)
}

// Dedicated one-shot command pool for asset payload uploads. Never share the
// per-frame pools: the loader uploads outside the frame graph and must not
// reset a pool whose command buffers may still be in flight.
ASSET_UPLOAD_POOL: vk.CommandPool
ASSET_UPLOAD_POOL_FAMILY: u32 = ~u32(0)

vulkan_asset_upload_pool :: proc() -> vk.CommandPool {
	if ASSET_UPLOAD_POOL != {} do return ASSET_UPLOAD_POOL
	family := VULKAN_STATE.queues.graphics
	info := vk.CommandPoolCreateInfo {
		sType            = .COMMAND_POOL_CREATE_INFO,
		flags            = {.TRANSIENT, .RESET_COMMAND_BUFFER},
		queueFamilyIndex = family,
	}
	if vk.CreateCommandPool(VULKAN_STATE.device, &info, nil, &ASSET_UPLOAD_POOL) != .SUCCESS {
		return {}
	}
	ASSET_UPLOAD_POOL_FAMILY = family
	return ASSET_UPLOAD_POOL
}

// Asynchronous asset uploads on the dedicated transfer queue. Resources are
// CONCURRENT over {graphics, transfer} so no ownership transfers are needed
// and the existing QUEUE_FAMILY_IGNORED barriers stay valid; the submission
// waits on the last graphics value, and vulkan_submit_graphics waits on the
// transfer timeline, which orders the next frame after the uploads.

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

// Staging buffers of async uploads, fixed-size (no allocator on the loader
// path) and freed only once the timeline that read them has passed.
Pending_Staging :: struct {
	buffer:      vk.Buffer,
	allocation:  vma.Allocation,
	until:       u64,
	// on_graphics selects which timeline `until` refers to; the two counters
	// are not comparable.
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
	if VULKAN_STATE.device == nil do return 0
	if VULKAN_STATE.transfer_timeline == cast(vk.Semaphore)0 do return 0
	if vk.GetSemaphoreCounterValue(
		VULKAN_STATE.device,
		VULKAN_STATE.transfer_timeline,
		&completed,
	) != .SUCCESS {
		return 0
	}
	return completed
}

@(private)
vulkan_collect_asset_staging :: proc() {
	if PENDING_STAGING_COUNT == 0 || VULKAN_STATE.device == nil do return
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

// vulkan_asset_staging_shutdown frees every staging buffer still pending. Only
// valid after vkDeviceWaitIdle.
@(private)
vulkan_asset_staging_shutdown :: proc() {
	for i in 0 ..< PENDING_STAGING_COUNT {
		if VULKAN_STATE.allocator != nil {
			vulkan_destroy_staging_buffer(
				PENDING_STAGING[i].buffer,
				PENDING_STAGING[i].allocation,
			)
		}
		PENDING_STAGING[i] = {}
	}
	PENDING_STAGING_COUNT = 0
}

// vulkan_asset_transfer_ready reports whether asset copies can run on the
// dedicated transfer queue. A shared family means the graphics queue already is
// the transfer queue, so the graphics upload ring is used instead.
@(private)
vulkan_asset_transfer_ready :: proc() -> bool {
	return VULKAN_STATE.dedicated_transfer_queue_available &&
	       VULKAN_STATE.transfer_queue != {} &&
	       VULKAN_STATE.transfer_timeline != cast(vk.Semaphore)0 &&
	       VULKAN_STATE.queues.transfer != VULKAN_STATE.queues.graphics
}

@(private)
vulkan_asset_transfer_ring_init :: proc() -> bool {
	if ASSET_TRANSFER_READY do return true
	if !vulkan_asset_transfer_ready() do return false

	pool_info := vk.CommandPoolCreateInfo {
		sType            = .COMMAND_POOL_CREATE_INFO,
		flags            = {.TRANSIENT, .RESET_COMMAND_BUFFER},
		queueFamilyIndex = VULKAN_STATE.queues.transfer,
	}
	if vk.CreateCommandPool(VULKAN_STATE.device, &pool_info, nil, &ASSET_TRANSFER_POOL) != .SUCCESS {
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
		VULKAN_STATE.device,
		&alloc_info,
		&ASSET_TRANSFER_COMMANDS[0],
	) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] asset transfer command buffers allocation failed")
		vk.DestroyCommandPool(VULKAN_STATE.device, ASSET_TRANSFER_POOL, nil)
		ASSET_TRANSFER_POOL = {}
		return false
	}

	for &busy in ASSET_TRANSFER_BUSY do busy = 0
	ASSET_TRANSFER_CURSOR = 0
	ASSET_TRANSFER_READY = true
	return true
}

// vulkan_asset_transfer_begin reserves a completed ring slot and begins
// recording. Returns ok=false when no slot is free; callers that must stay on
// the transfer queue use vulkan_asset_transfer_begin_wait instead.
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

// How long asset uploads will wait for a transfer-ring slot before giving up
// and letting the caller fall back to the graphics path. Reached only when the
// ring is saturated (ASSET_TRANSFER_RING_COUNT copies in flight), so it should
// essentially never block in practice.
TRANSFER_RING_WAIT_NS :: u64(10 * 1_000_000)

// vulkan_asset_transfer_begin_wait reserves a slot on the dedicated transfer
// queue, waiting (bounded) for the oldest in-flight transfer when the ring is
// full. Asset uploads use this so a transfer-capable device never migrates
// them onto the graphics queue just because the ring is momentarily saturated.
// Returns ok=false only when there is no transfer queue or the bounded wait
// expired; the caller then uses the graphics path.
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
		pSemaphores    = &VULKAN_STATE.transfer_timeline,
		pValues        = &wait_values[0],
	}
	_ = vk.WaitSemaphores(VULKAN_STATE.device, &wait_info, TRANSFER_RING_WAIT_NS)
	return vulkan_asset_transfer_begin()
}

@(private)
vulkan_asset_transfer_end :: proc(cmd: vk.CommandBuffer, slot: int) -> bool {
	if !vulkan_asset_transfer_ready() do return false
	if slot < 0 || slot >= ASSET_TRANSFER_RING_COUNT do return false
	if !vulkan_end_command_buffer(cmd) do return false
	if !vulkan_submit_transfer(cmd) do return false
	ASSET_TRANSFER_BUSY[slot] = VULKAN_STATE.transfer_timeline_value
	ASSET_TRANSFER_CURSOR = (slot + 1) % ASSET_TRANSFER_RING_COUNT
	return true
}

// Asynchronous asset uploads on the graphics queue (no dedicated transfer
// family). Submissions are ordered GPU-side after the previous graphics value
// plus any in-flight transfer/compute value, signal the graphics timeline so
// the next frame observes the copies, and release ring slots / staging
// buffers only once that timeline has passed their value.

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
	if VULKAN_STATE.device == nil do return false
	if VULKAN_STATE.graphics_queue == {} do return false
	if VULKAN_STATE.graphics_timeline == cast(vk.Semaphore)0 do return false

	pool_info := vk.CommandPoolCreateInfo {
		sType            = .COMMAND_POOL_CREATE_INFO,
		flags            = {.TRANSIENT, .RESET_COMMAND_BUFFER},
		queueFamilyIndex = VULKAN_STATE.queues.graphics,
	}
	if vk.CreateCommandPool(VULKAN_STATE.device, &pool_info, nil, &GRAPHICS_UPLOAD_POOL) != .SUCCESS {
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
		VULKAN_STATE.device,
		&alloc_info,
		&GRAPHICS_UPLOAD_COMMANDS[0],
	) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] graphics upload command buffers allocation failed")
		vk.DestroyCommandPool(VULKAN_STATE.device, GRAPHICS_UPLOAD_POOL, nil)
		GRAPHICS_UPLOAD_POOL = {}
		return false
	}
	for &busy in GRAPHICS_UPLOAD_BUSY do busy = 0
	GRAPHICS_UPLOAD_CURSOR = 0
	GRAPHICS_UPLOAD_READY = true
	return true
}

// vulkan_graphics_upload_begin reserves a ring slot whose previous submission
// completed; ok=false means the caller must fall back to a blocking submit.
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

	value := VULKAN_STATE.graphics_timeline_value + 1
	signal_semaphores := [1]vk.Semaphore{VULKAN_STATE.graphics_timeline}
	signal_values := [1]u64{value}

	// The waits are GPU-side only: they order the copy after work that may
	// still read the destination, without blocking the host.
	wait_semaphores: [3]vk.Semaphore
	wait_values: [3]u64
	wait_stages: [3]vk.PipelineStageFlags
	wait_count: u32
	if VULKAN_STATE.graphics_timeline_value > 0 {
		wait_semaphores[wait_count] = VULKAN_STATE.graphics_timeline
		wait_values[wait_count] = VULKAN_STATE.graphics_timeline_value
		wait_stages[wait_count] = {.ALL_COMMANDS}
		wait_count += 1
	}
	if VULKAN_STATE.transfer_timeline != cast(vk.Semaphore)0 &&
	   VULKAN_STATE.transfer_timeline_value > 0 &&
	   VULKAN_STATE.queues.transfer != VULKAN_STATE.queues.graphics {
		wait_semaphores[wait_count] = VULKAN_STATE.transfer_timeline
		wait_values[wait_count] = VULKAN_STATE.transfer_timeline_value
		wait_stages[wait_count] = {.ALL_COMMANDS}
		wait_count += 1
	}
	if VULKAN_STATE.compute_timeline != cast(vk.Semaphore)0 &&
	   VULKAN_STATE.compute_timeline_value > 0 &&
	   VULKAN_STATE.queues.compute != VULKAN_STATE.queues.graphics {
		wait_semaphores[wait_count] = VULKAN_STATE.compute_timeline
		wait_values[wait_count] = VULKAN_STATE.compute_timeline_value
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
	result := vk.QueueSubmit(VULKAN_STATE.graphics_queue, 1, &submit_info, {})
	if result != .SUCCESS {
		log.errorf("[BF_GPU/Vulkan] graphics upload QueueSubmit failed: %v", result)
		return false
	}
	VULKAN_STATE.graphics_timeline_value = value
	GRAPHICS_UPLOAD_BUSY[slot] = value
	GRAPHICS_UPLOAD_CURSOR = (slot + 1) % GRAPHICS_UPLOAD_RING_COUNT
	return true
}

// Asset upload batching: one asset-loader step records all its staging copies
// into a single command buffer (opened lazily, so an empty step never
// submits), preferring the dedicated transfer queue over the graphics ring.
// UPLOAD_BATCH_REQUESTED is set for the span of that step.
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
	if VULKAN_STATE.device == nil do return false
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

// vulkan_upload_batch_add_staging registers a staging buffer to retire at flush.
// false means the batch is full; the caller must flush and retry.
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

// vulkan_upload_batch_flush submits the shared buffer and retires every staging
// copy against its timeline, or frees them directly if the submit failed. A
// scope that recorded nothing submits nothing.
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
		until = VULKAN_STATE.transfer_timeline_value
	} else {
		submitted = vulkan_graphics_upload_end(cmd, slot)
		until = VULKAN_STATE.graphics_timeline_value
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

// vulkan_asset_staging_defer hands a staging buffer to the deferred-lifetime
// list; it is freed once the timeline that read it has passed `until` (which
// defaults to the current transfer value; the graphics fallback passes an
// explicit value and on_graphics).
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
		// Safety valve: block on the oldest staging buffer rather than leak it
		// (the GPU may still be reading it).
		oldest := PENDING_STAGING[0]
		wait_value := oldest.until
		sem: vk.Semaphore
		if oldest.on_graphics {
			sem = VULKAN_STATE.graphics_timeline
		} else {
			sem = VULKAN_STATE.transfer_timeline
		}
		wait_info := vk.SemaphoreWaitInfo {
			sType          = .SEMAPHORE_WAIT_INFO,
			semaphoreCount = 1,
			pSemaphores    = &sem,
			pValues        = &wait_value,
		}
		_ = vk.WaitSemaphores(VULKAN_STATE.device, &wait_info, ~u64(0))
		vulkan_collect_asset_staging()
	}
	if PENDING_STAGING_COUNT >= ASSET_STAGING_MAX {
		vulkan_destroy_staging_buffer(staging, allocation)
		return
	}
	value := until
	if value == 0 && !on_graphics {
		value = VULKAN_STATE.transfer_timeline_value
	}
	PENDING_STAGING[PENDING_STAGING_COUNT] = Pending_Staging {
		buffer      = staging,
		allocation  = allocation,
		until       = value,
		on_graphics = on_graphics,
	}
	PENDING_STAGING_COUNT += 1
}

// vulkan_record_buffer_upload records a staging -> destination buffer copy plus
// the availability barrier. Shared by every upload path.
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

	// On the transfer queue the availability barrier would have to name
	// compute/vertex/fragment stages, which a transfer-only family rejects.
	// The transfer timeline signal is the release and the graphics queue's
	// wait on it is the acquire. The blocking path still needs the explicit
	// barrier because it submits on the graphics queue itself.
	if cross_queue do return

	// Arena-backed handles narrow the barrier to the suballocation's range so
	// unrelated suballocations are not dragged into the dependency.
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

// vulkan_record_image_upload records the packed mip chain copy and the layout
// transitions around it. `first_level` skips the already-resident levels (a
// streaming sparse image uploads only mips above zero; mip 0 streams by tile).
// Shared by both upload paths.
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

	// The chain is layer-major: each layer stores every level back to back. Start
	// each layer at the offset of `first_level` so the skipped levels are not
	// copied.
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
	// A transfer-only queue cannot name FRAGMENT_SHADER, so the cross-queue
	// variant keeps the transition inside TRANSFER; the graphics queue's wait
	// on the transfer timeline provides the visibility for sampler reads.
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

// vulkan_backend_upload_buffer_immediate uploads a buffer payload. Uses the
// dedicated transfer queue when available, otherwise the non-blocking graphics
// upload ring; a blocking submit is only the last resort when both are full.
vulkan_backend_upload_buffer_immediate :: proc(
	handle: Gpu_Buffer_Handle,
	data: rawptr,
	size: u64,
) -> bool {
	entry, ok := VULKAN_BUFFER_MAP[handle]
	if !ok || entry == nil || data == nil || size == 0 do return false
	if VULKAN_STATE.device == nil do return false

	staging, staging_alloc, staging_ok := vulkan_create_asset_staging_buffer(data, size)
	if !staging_ok do return false

	// Batched path: append to the asset-loader step's shared submission.
	if UPLOAD_BATCH_REQUESTED && vulkan_upload_batch_ensure_open() {
		if vulkan_upload_batch_add_staging(staging, staging_alloc) {
			vulkan_record_buffer_upload(UPLOAD_BATCH_CMD, staging, entry, size, UPLOAD_BATCH_ON_TRANSFER)
			return true
		}
		_ = vulkan_upload_batch_flush()
	}

	// Async path: record on the dedicated transfer queue without a host wait;
	// the next graphics submission waits on the transfer timeline, then frees
	// the staging buffer. begin_wait blocks only when the ring is saturated.
	if transfer_cmd, slot, begin_ok := vulkan_asset_transfer_begin_wait(); begin_ok {
		vulkan_record_buffer_upload(transfer_cmd, staging, entry, size, true)
		if vulkan_asset_transfer_end(transfer_cmd, slot) {
			vulkan_asset_staging_defer(staging, staging_alloc, size)
			return true
		}
		// The copy never executed; fall through to the graphics path.
	}

	// Fallback: graphics-queue ring, same no-host-wait ordering as the image
	// path.
	if gcmd, gslot, gbegin_ok := vulkan_graphics_upload_begin(); gbegin_ok {
		vulkan_record_buffer_upload(gcmd, staging, entry, size)
		if vulkan_graphics_upload_end(gcmd, gslot) {
			vulkan_asset_staging_defer(
				staging,
				staging_alloc,
				size,
				VULKAN_STATE.graphics_timeline_value,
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
	if vk.AllocateCommandBuffers(VULKAN_STATE.device, &allocate_info, &cmd) != .SUCCESS {
		return false
	}
	defer vk.FreeCommandBuffers(VULKAN_STATE.device, pool, 1, &cmd)

	if !vulkan_begin_command_buffer(cmd) do return false
	vulkan_record_buffer_upload(cmd, staging, entry, size)
	if !vulkan_end_command_buffer(cmd) do return false

	return vulkan_submit_graphics_and_wait(cmd)
}

// vulkan_format_block_metrics returns the texel block extent and block size for
// the formats the cooked texture path emits; uncompressed formats are 1x1.
@(private)
vulkan_format_block_metrics :: proc(format: vk.Format) -> (block_w, block_h, block_bytes: u32) {
	#partial switch format {
	case .R8G8B8A8_UNORM, .R8G8B8A8_SRGB, .B8G8R8A8_UNORM, .B8G8R8A8_SRGB:
		return 1, 1, 4
	case .R8_UNORM:
		return 1, 1, 1
	case .R8G8_UNORM:
		return 1, 1, 2
	case .R16_UNORM:
		return 1, 1, 2
	case .R16G16B16A16_SFLOAT:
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

// vulkan_image_mip_size returns the tightly packed byte size of one mip
// level for a 2D image in `format`.
@(private)
vulkan_image_mip_size :: proc(format: vk.Format, width, height, level: u32) -> u32 {
	bw, bh, block_bytes := vulkan_format_block_metrics(format)
	w := max(width >> level, 1)
	h := max(height >> level, 1)
	blocks_x := (w + bw - 1) / bw
	blocks_y := (h + bh - 1) / bh
	return blocks_x * blocks_y * block_bytes
}

// vulkan_backend_upload_image uploads a cooked texture's whole tightly packed
// mip chain (level 0 first) and leaves it SHADER_READ_ONLY_OPTIMAL on every
// level.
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
	if VULKAN_STATE.device == nil {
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

	// Batched path: append to the asset-loader step's shared submission.
	if UPLOAD_BATCH_REQUESTED && vulkan_upload_batch_ensure_open() {
		if vulkan_upload_batch_add_staging(staging, staging_alloc) {
			vulkan_record_image_upload(UPLOAD_BATCH_CMD, img, staging, first_level, levels, layers, UPLOAD_BATCH_ON_TRANSFER)
			return true
		}
		_ = vulkan_upload_batch_flush()
	}

	// Async path: record on the dedicated transfer queue without a host wait;
	// the next graphics submission waits on the transfer timeline, then frees
	// the staging buffer. begin_wait blocks only when the ring is saturated.
	if transfer_cmd, slot, begin_ok := vulkan_asset_transfer_begin_wait(); begin_ok {
		vulkan_record_image_upload(transfer_cmd, img, staging, first_level, levels, layers, true)
		if vulkan_asset_transfer_end(transfer_cmd, slot) {
			vulkan_asset_staging_defer(staging, staging_alloc, size)
			return true
		}
		// The copy never executed; fall through to the graphics path.
	}

	// No dedicated transfer queue (or its ring stayed saturated past the wait):
	// submit on the graphics queue without a host wait; the next frame is
	// ordered after this submission.
	if gcmd, gslot, gbegin_ok := vulkan_graphics_upload_begin(); gbegin_ok {
		vulkan_record_image_upload(gcmd, img, staging, first_level, levels, layers)
		if vulkan_graphics_upload_end(gcmd, gslot) {
			vulkan_asset_staging_defer(
				staging,
				staging_alloc,
				size,
				VULKAN_STATE.graphics_timeline_value,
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
	if vk.AllocateCommandBuffers(VULKAN_STATE.device, &alloc_info, &cmd) != .SUCCESS {
		vulkan_set_last_error("image upload: command buffer allocation failed")
		return false
	}
	defer vk.FreeCommandBuffers(VULKAN_STATE.device, pool, 1, &cmd)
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
	if !VULKAN_STATE.initialized {
		log.warn("[BF_GPU/Vulkan] record_frame before init")
		return false
	}
	return vulkan_frame(gpu, ctx)
}

// GPU_Backend image / view / sampler creation + destruction: wrappers around
// the vulkan_create_* helpers that allocate handle ids and populate the handle
// maps. Destruction defers the actual release until the GPU work referencing
// the resource has completed.

vulkan_backend_create_image :: proc(desc: Image_Description) -> Gpu_Image_Handle {
	if VULKAN_STATE.device == nil {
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
	diag_record_image_created(MODULE_STATE_VALUE.frame_ctx.frame_idx)
	return handle
}

vulkan_backend_create_image_view :: proc(desc: Image_View_Description) -> Gpu_Image_View_Handle {
	if VULKAN_STATE.device == nil {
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
	if VULKAN_STATE.device == nil {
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
	// Drop the map entry immediately; the release is deferred so in-flight GPU
	// work that references the image can finish first.
	delete_key(&VULKAN_IMAGE_MAP, handle)
	tag := VULKAN_STATE.graphics_timeline_value
	vulkan_defer_image_destruction(entry, tag)
	diag_record_image_destroyed(MODULE_STATE_VALUE.frame_ctx.frame_idx)
}

vulkan_backend_destroy_image_view :: proc(handle: Gpu_Image_View_Handle) {
	view, ok := VULKAN_IMAGE_VIEW_MAP[handle]
	if !ok || view == {} do return
	delete_key(&VULKAN_IMAGE_VIEW_MAP, handle)
	tag := VULKAN_STATE.graphics_timeline_value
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
	tag := VULKAN_STATE.graphics_timeline_value
	vulkan_defer_sampler_destruction(sampler, tag)
}

// vulkan_backend_flush_deferred_destructions reaps every queued entry whose
// timeline tag has been signaled.
vulkan_backend_flush_deferred_destructions :: proc(up_to: u64) {
	vulkan_collect_garbage(up_to)
}

// vulkan_backend_completed_timeline exposes the last graphics timeline value
// the GPU has signalled.
vulkan_backend_completed_timeline :: proc() -> u64 {
	return vulkan_graphics_timeline_counter()
}

// vulkan_backend_timeline_snapshot exposes the submitted and completed values of
// both the graphics and compute timelines. Deferred frees use it to tag a
// resource with the submissions that could still reference it (submitted) and
// release it once neither queue can (completed).
vulkan_backend_timeline_snapshot :: proc() -> (
	submitted_graphics: u64,
	submitted_compute: u64,
	completed_graphics: u64,
	completed_compute: u64,
) {
	submitted_graphics = VULKAN_STATE.graphics_timeline_value
	submitted_compute  = VULKAN_STATE.compute_timeline_value
	completed_graphics = vulkan_graphics_timeline_counter()
	completed_compute  = vulkan_compute_timeline_counter()
	return
}