// BF_GPU/Renderer.odin
//
// Public renderer module surface. Owns host-side state (Frame_Context_State +
// Render_Scene_State) and exposes the per-frame DAG systems: extraction
// (Plan -> stripes -> Merge), upload, submit, present. GPU work goes through
// the GPU_Backend interface; this file never imports Vulkan directly.

package BF_GPU  

import "base:runtime"
import "core:fmt"
import "core:log"
import "core:os"
import "core:strconv"
import "core:time"
import "../../Core"
import mth "../../Core/BF_Math"
import ECS "../BF_ECS"
import formats "../../Shared/Asset_Formats"

Module_State :: struct {
	allocator:   runtime.Allocator,
	frame_ctx:   Frame_Context_State,
	// CPU-side extracted representation of the ECS (Extraction.odin).
	scene:       Render_Scene,
	// GPU-side derived representation of `scene` (Scene.odin).
	gpu:         GPU_Scene,
	// Asset_ID -> GPU resource identity (Resources.odin).
	store:       GPU_Resource_Store,
	// Per-frame extraction inputs; component bindings are resolved once.
	source:      Extraction_Source,
	// Explicit camera / light registries. The renderer owns which entities are
	// cameras / lights and which camera is active; extraction never guesses.
	cameras:     [dynamic]ECS.Entity,
	lights:      [dynamic]ECS.Entity,
	particles:   [dynamic]ECS.Entity,
	stats:       Extraction_Stats,
	// Extraction staging shared by the Plan / Stripe / Merge DAG systems. The
	// plan and staging arrays persist so a steady frame does not reallocate.
	extract_plan:      Extraction_Plan,
	extract_active:    bool,
	extract_begin_ns:  i64,
	extract_plan_ns:   u64,
	extract_stage_ns:  u64,
	settings:    GPU_Runtime_Settings,
	// BF_GPU_LIGHT_TILES A/B toggle; false skips tile culling and disables the
	// fragment tile lookups.
	light_tiles: bool,
	// BF_GPU_BINDLESS_AB=1 diagnostic A/B; never enabled in normal runs.
	bindless_ab_bypass: bool,
	// BF_GPU_STAGE_TRACE=1 logs each DAG frame stage; frame-stall debugging only.
	stage_trace: bool,
	debug:       Renderer_Debug_Settings,
	// Map-free preview: extraction draws no MapDB entities so an editor tool can
	// show its own preview through the overlay layers. Scene passes still run.
	preview_active: bool,
	initialized: bool,
	// aa_switch_pending is set when a live post-settings push changed the
	// geometry sample count; consumed at the top of the next upload step.
	aa_switch_pending: bool,
	world:       ^ECS.World,
	backend:     ^GPU_Backend,
	// Procedural environment cubemap used for image-based lighting.
	// bindless is INVALID_INDEX when creation failed.
	environment: Environment_GPU,
	viewport_w:  f32,
	viewport_h:  f32,
	// Cached BF_DAG scheduler service handle, resolved once at renderer_init.
	scheduler:   ^Core.Scheduler_Service,
	// External node representing GPU completion of the most recent submission.
	// Created in renderer_init, destroyed in renderer_shutdown.
	gpu_complete: Core.External_Node_Handle,
	// True after the first frame in which the GPU-completion gate was armed;
	// the first frame has no prior submission to wait on.
	gpu_completion_armed: bool,
	// Renderer-side pending destruction list (Asset_Sync.odin).
	pending_destroys: Asset_Sync_Pending,
	// Runtime asset loader (Asset_Loader.odin).
	asset_db:        ^Core.Asset_DB,
	asset_root:      string,
	asset_loader:    Asset_Loader,
	scene_bounds_min: mth.Vec3,
	scene_bounds_max: mth.Vec3,
	scene_bounds_valid: bool,
	// Consecutive submit frames skipped while the initial asset queue drains.
	bootstrap_skips: u32,
	// True when this frame's submit step did not record/present GPU work
	// (occluded, bootstrapping, or a failed record). The present step then
	// carries the last real frame into the fps ring instead of timing a
	// near-empty frame, which otherwise spikes fps into the thousands.
	frame_skipped: bool,
	// Set by the scene-mirror node; the frame-mirror node skips its work when
	// the GPU scene update failed this frame.
	upload_scene_ok: bool,
	// Wall time of the last asset-loader node, read by the submit probe.
	asset_step_ms: f64,
}

@(private)
MODULE_STATE_VALUE: Module_State

// ===========================================================================
// Backend abstraction. The Vulkan backend implements this interface and
// registers it via register_gpu_backend(). All GPU calls go through here.
// ===========================================================================

GPU_Backend :: struct {
	name:                string,
	compile_shader:      proc(path, stage: cstring) -> rawptr,
	create_pipeline:     proc(shader: rawptr, descriptor: rawptr) -> rawptr,
	create_buffer:       proc(kind: Gpu_Buffer_Kind, size: u64, stride: u32) -> Gpu_Buffer_Handle,
	get_device_address:  proc(handle: Gpu_Buffer_Handle) -> u64,
	// get_arena_offset returns the handle's byte offset inside its arena backing
	// buffer, so the renderer can turn a model-relative index offset into the
	// absolute firstIndex a bind of the arena needs. Returns max(u64) when the
	// handle is not arena-routed (a per-asset allocation), which the caller treats
	// as "not bindable as arena index data".
	get_arena_offset:    proc(handle: Gpu_Buffer_Handle) -> u64,
	upload_buffer:       proc(handle: Gpu_Buffer_Handle, data: rawptr, size: u64) -> bool,
	// upload_buffer_immediate performs a staging copy + one-shot submit (no host
	// wait unless both upload rings are saturated). Used before frame recording.
	upload_buffer_immediate: proc(handle: Gpu_Buffer_Handle, data: rawptr, size: u64) -> bool,
	upload_image:          proc(handle: Gpu_Image_Handle, data: rawptr, size: u64, mip_count: u32) -> bool,
	// begin/update_upload_batch bracket a run of asset uploads into one command
	// buffer + submit. Optional; nil means one submit per payload.
	begin_upload_batch:    proc() -> bool,
	flush_upload_batch:    proc() -> bool,
	record_frame:        proc(gpu: ^GPU_Scene, ctx: ^Frame_Context_State) -> bool,
	destroy_buffer:      proc(handle: Gpu_Buffer_Handle),
	destroy_pipeline:    proc(p: rawptr),
	destroy_shader:      proc(s: rawptr),
	// GPU image / view / sampler creation + destruction. Handles are
	// backend-defined; consumers never see VkImage.
	create_image:        proc(desc: Image_Description) -> Gpu_Image_Handle,
	// create_sparse_image is the virtual-texture path: same contract as
	// create_image, but the image is sparse-resident with all pages bound.
	// Optional; nil or an invalid handle falls back to create_image.
	create_sparse_image: proc(desc: Image_Description) -> Gpu_Image_Handle,
	create_image_view:   proc(desc: Image_View_Description) -> Gpu_Image_View_Handle,
	create_sampler:      proc(desc: Sampler_Description) -> Gpu_Sampler_Handle,
	destroy_image:       proc(handle: Gpu_Image_Handle),
	destroy_image_view:  proc(handle: Gpu_Image_View_Handle),
	destroy_sampler:     proc(handle: Gpu_Sampler_Handle),
	// Asset-owned GPU buffer creation. Asset buffers (mesh vertex / index,
	// optional bone / morph payloads) need different VkBufferUsageFlagBits than
	// the frame-level persistent pools.
	create_asset_buffer:  proc(usage: Gpu_Buffer_Usage, size: u64, stride: u32) -> Gpu_Buffer_Handle,
	// flush_deferred_destructions retires every backend-queued destruction whose
	// GPU work has completed (tag <= up_to). Safe when the queue is empty.
	flush_deferred_destructions: proc(up_to: u64),
	// completed_timeline returns the latest graphics timeline value the GPU has
	// signalled. Callers pass it as `up_to`; a frame index would free entries
	// that are still in flight.
	completed_timeline: proc() -> u64,
	// timeline_snapshot returns the last *submitted* graphics / compute timeline
	// values and the last *completed* ones. Deferred frees tag a resource with the
	// submitted values at eviction and release it once both completed values pass
	// those tags, so a free can never race the async compute (culling) queue.
	timeline_snapshot: proc() -> (submitted_graphics: u64, submitted_compute: u64, completed_graphics: u64, completed_compute: u64),
	// last_error describes the most recent backend failure, or "" on success.
	last_error: proc() -> string,
}

register_gpu_backend :: proc(backend: ^GPU_Backend) {
	if backend == nil do return
	MODULE_STATE_VALUE.backend = backend
	log.infof("[BF_GPU] GPU backend registered: %s", backend.name)
}

unregister_gpu_backend :: proc() {
	MODULE_STATE_VALUE.backend = nil
}

// renderer_a_b_overrides applies the BF_GPU_* raster overrides on top of the
// sanitized settings. Unset entries leave the project settings untouched.
//
//   BF_GPU_SHADOW_TAPS=<0|1|4|9>  shadow quality preset (cascades + PCSS taps)
//   BF_GPU_RENDER_SCALE=<0.25..1> internal render resolution
//   BF_GPU_BLOOM=0|1              bloom toggle
//   BF_GPU_AA=0|1                 FXAA toggle
@(private)
renderer_a_b_overrides :: proc(settings: GPU_Runtime_Settings) -> GPU_Runtime_Settings {
	out := settings
	if env := os.get_env_alloc("BF_GPU_SHADOW_TAPS", context.temp_allocator); len(env) > 0 {
		if n, ok := strconv.parse_int(string(env), 10, nil); ok {
			out.shadow_pcf_taps = shadow_pcf_taps_sanitize(u32(clamp(n, 0, 9)))
		}
	}
	if env := os.get_env_alloc("BF_GPU_RENDER_SCALE", context.temp_allocator); len(env) > 0 {
		if v, ok := strconv.parse_f32(string(env)); ok {
			out.render_scale = render_scale_sanitize(v)
		}
	}
	if env := os.get_env_alloc("BF_GPU_BLOOM", context.temp_allocator); len(env) > 0 {
		out.post.bloom = !(env == "0" || env == "off" || env == "false")
	}
	if env := os.get_env_alloc("BF_GPU_AA", context.temp_allocator); len(env) > 0 {
		off := env == "0" || env == "off" || env == "false"
		out.post.aa = off ? .Off : .Fxaa
	}
	return out
}

// Clamps the quality knobs to their supported domains so a hand-edited
// project.toml cannot push render targets to a degenerate size or a PCF kernel
// the shader does not implement.
@(private)
sanitize_gpu_settings :: proc(settings: GPU_Runtime_Settings) -> GPU_Runtime_Settings {
	out := settings
	out.render_scale    = render_scale_sanitize(settings.render_scale)
	out.shadow_pcf_taps = shadow_pcf_taps_sanitize(settings.shadow_pcf_taps)
	out.shadow_max_distance = shadow_max_distance_sanitize(settings.shadow_max_distance)
	out.shadow_light_angular_deg = shadow_light_angular_deg_sanitize(settings.shadow_light_angular_deg)
	out.shadow_softness = shadow_softness_sanitize(settings.shadow_softness)
	out.shadow_blend_band = shadow_blend_band_sanitize(settings.shadow_blend_band)
	out.post            = post_settings_sanitize(settings.post)
	out.particle_budget  = particle_budget_sanitize(settings.particle_budget)
	out.particle_quality = particle_quality_sanitize(settings.particle_quality)
	if out.terrain_view_distance < 0 do out.terrain_view_distance = 0
	if out.frame_rate_limit > 1000 do out.frame_rate_limit = 1000
	if out.lod_count == 0 do out.lod_count = DEFAULT_GPU_LOD_COUNT
	return out
}

////////////////////////////////////////////////////////////////////////////////////////////
//* Public lifecycle.

renderer_init :: proc(settings: GPU_Runtime_Settings, allocator := context.allocator) -> bool {
	s := &MODULE_STATE_VALUE

	if s.initialized {
		log.warn("[BF_GPU] renderer_init called twice; ignoring")
		return true
	}

	// Diagnostics: allocate the rolling per-frame rings before any subsystem
	// reads DIAGNOSTICS_STATE.
	renderer_diagnostics_init()

	s.allocator = allocator
	s.settings  = sanitize_gpu_settings(settings)
	s.settings = renderer_a_b_overrides(s.settings)
	if env := os.get_env_alloc("BF_GPU_AO", context.temp_allocator); len(env) > 0 {
		switch {
		case env == "0" || env == "off" || env == "false":
			s.settings.post.ao_mode = .Off
		case env == "ssao":
			s.settings.post.ao_mode = .SSAO
		case env == "gtao" || env == "1":
			s.settings.post.ao_mode = .GTAO
		}
	}
	if env := os.get_env_alloc("BF_GPU_FOG", context.temp_allocator); len(env) > 0 {
		switch {
		case env == "0" || env == "off" || env == "false":
			s.settings.post.fog_density = 0.0
		case:
			if value, ok := strconv.parse_f32(env); ok {
				s.settings.post.fog_density = value
			}
		}
	}
	if env := os.get_env_alloc("BF_GPU_SHADOW_CACHE", context.temp_allocator); len(env) > 0 {
		s.settings.static_shadow_cache = !(env == "0" || env == "off" || env == "false")
	}
	if env := os.get_env_alloc("BF_GPU_PARTICLES", context.temp_allocator); len(env) > 0 {
		s.settings.particles_enabled = !(env == "0" || env == "off" || env == "false")
	}
	if env := os.get_env_alloc("BF_GPU_PARTICLE_BUDGET", context.temp_allocator); len(env) > 0 {
		if value, ok := strconv.parse_uint(env); ok {
			s.settings.particle_budget = particle_budget_sanitize(u32(value))
		}
	}
	s.debug = renderer_debug_settings_from_env()
	s.viewport_w = 1920.0
	s.viewport_h = 1080.0

	frame_context_init(&s.frame_ctx, allocator)
	gpu_store_init(&s.store, allocator)
	render_scene_init(&s.scene, allocator)
	extraction_plan_init(&s.extract_plan, allocator)
	gpu_scene_init(&s.gpu, s.settings, allocator)
	asset_sync_pending_init(&s.pending_destroys, allocator)
	asset_loader_init(
		&s.asset_loader,
		s.asset_db,
		s.asset_root,
		s.settings.asset_upload_budget_bytes,
		s.settings.asset_upload_budget_ms,
		allocator,
	)
	s.cameras = make([dynamic]ECS.Entity, 0, 8, allocator)
	s.lights = make([dynamic]ECS.Entity, 0, 16, allocator)
	s.particles = make([dynamic]ECS.Entity, 0, 16, allocator)

	// Look up the BF_ECS world service so scene extraction has something
	// to walk. If BF_ECS is not loaded the renderer still initialises
	// but the extraction system becomes a no-op.
	if reg := core_service_registry(); reg != nil {
		handle, found := Core.service_find(reg, ECS.ECS_WORLD_SERVICE_NAME)
		if found {
			instance := Core.service_get(reg, handle)
			if instance != nil {
				s.world = cast(^ECS.World)instance
			}
		}
	}
	if s.world == nil {
		log.warn("[BF_GPU] BF_ECS world unavailable; scene extraction will be a no-op")
	} else if !extraction_bindings_resolve(&s.source.bindings, s.world) {
		log.warn(
			"[BF_GPU] Transform / Render_Model are not registered with BF_ECS; extraction will retry each frame",
		)
	}
	extraction_source_init(&s.source, s.world, &s.store)

	// Async compute culling must be decided before the device comes up: the
	// flag selects per-slot compute pools and buffer sharing families.
	//
	// Enabled by default. Per-slot data is single-buffered and the compute
	// submission is serialised behind the previous graphics submission, so the
	// streaming upload path is safe (the old double-buffered swap that
	// device-lost on large_scene_tex is gone). A project may opt out via
	// async_compute_cull = false, or BF_GPU_ASYNC_COMPUTE=0 at runtime.
	async_compute_requested := s.settings.async_compute_cull
	async_compute_auto := false
	if env := os.get_env_alloc("BF_GPU_ASYNC_COMPUTE", context.temp_allocator); len(env) > 0 {
		async_compute_requested = !(env == "0" || env == "off" || env == "false")
		async_compute_auto = false
	}
	s.settings.async_compute_cull = async_compute_requested
	vulkan_configure_async_compute(async_compute_requested, async_compute_auto)

	if !vulkan_init(&s.frame_ctx) {
		log.error("[BF_GPU] Failed to initialize Vulkan")
		return false
	}

	// The profile may have auto-enabled async compute during device creation;
	// reflect the effective decision in the runtime settings.
	s.settings.async_compute_cull = vulkan_async_compute_active()

	// GPU occlusion culling is only meaningful once the Hi-Z pyramid exists
	// (built by vulkan_init). BF_GPU_HIZ=0/off disables it.
	hiz_enabled := vulkan_hiz_initialized()
	if env := os.get_env_alloc("BF_GPU_HIZ", context.temp_allocator); len(env) > 0 {
		hiz_enabled = !(env == "0" || env == "off" || env == "false")
	}
	s.settings.hiz_occlusion = hiz_enabled

	// Forward+ tile lighting A/B. BF_GPU_LIGHT_TILES=0/off disables the light
	// culling dispatch and the fragment tile lookups while keeping the
	// directional / IBL path intact.
	s.light_tiles = true
	if env := os.get_env_alloc("BF_GPU_LIGHT_TILES", context.temp_allocator); len(env) > 0 {
		s.light_tiles = !(env == "0" || env == "off" || env == "false")
	}

	// Bindless material-texture A/B. Off by default; BF_GPU_BINDLESS_AB=1 makes
	// shading use neutral constants so a GPU-profile run can attribute the
	// bindless indirection cost.
	s.bindless_ab_bypass = false
	if env := os.get_env_alloc("BF_GPU_BINDLESS_AB", context.temp_allocator); len(env) > 0 {
		s.bindless_ab_bypass = !(env == "0" || env == "off" || env == "false")
	}

	// Per-stage trace for frame-stall debugging. Read once on the main thread;
	// the DAG step hooks only check the cached flag.
	s.stage_trace = os.get_env_alloc("BF_GPU_STAGE_TRACE", context.temp_allocator) != ""
	RENDERER_STAGE_TRACE = s.stage_trace

	// Async compute culling: report which path the session took, including the
	// disabled case. Requested without a dedicated compute queue family means
	// the recorder keeps the culling chain on the graphics submission (identical
	// frames, no overlap) - which is the only outcome a single-family device
	// like an integrated GPU can produce, so silence here reads as "on".
	if vulkan_async_compute_active() {
		log.info("[BF_GPU] async compute culling ON (upload + culling submit on the compute queue)")
	} else if s.settings.async_compute_cull {
		log.infof(
			"[BF_GPU] async compute culling REQUESTED but unavailable (dedicated compute family=%v); culling records on graphics",
			VULKAN_STATE.dedicated_compute_queue_available,
		)
	} else {
		log.infof(
			"[BF_GPU] async compute culling OFF (dedicated compute family=%v); culling records on graphics",
			VULKAN_STATE.dedicated_compute_queue_available,
		)
	}

	// Bake + upload the environment cubemap now that the device and the
	// bindless descriptor sets exist. Failure is non-fatal: the shading
	// path falls back to an analytic sky.
	s.environment = Environment_GPU{bindless = INVALID_INDEX}
	if s.backend == nil || !gpu_environment_create(s.backend, &s.environment) {
		log.warn("[BF_GPU] environment cubemap unavailable; using analytic sky")
		s.environment.bindless = INVALID_INDEX
	}
	s.frame_ctx.frame_ctx.active_environment_index = s.environment.bindless

	// GPU culling (frustum + Hi-Z occlusion + draw compaction + Morton) is the
	// default on every adapter because it is the only path that performs depth
	// (Hi-Z occlusion) culling. The CPU visibility bridge is frustum-only, so
	// silently choosing it on integrated GPUs disabled depth culling entirely.
	//
	// BF_GPU_GPU_CULLING=1 still forces the GPU path. BF_GPU_CPU_VISIBILITY=1
	// forces the bridge for parity / A-B testing. The bridge is chosen
	// automatically only when the GPU culling pipeline failed to initialise.
	gpu_culling_opt_in := os.get_env_alloc("BF_GPU_GPU_CULLING", context.temp_allocator) == "1"
	cpu_visibility_opt_in := os.get_env_alloc("BF_GPU_CPU_VISIBILITY", context.temp_allocator) == "1"
	s.gpu.cpu_visibility = cpu_visibility_opt_in ||
		(!gpu_culling_opt_in && !vulkan_culling_initialized())
	if s.gpu.cpu_visibility {
		log.info("[BF_GPU] using CPU visibility bridge (frustum-only, no Hi-Z depth culling); set BF_GPU_CPU_VISIBILITY=0 or BF_GPU_GPU_CULLING=1 to use the GPU path")
	} else {
		log.infof("[BF_GPU] GPU visibility active (Hi-Z depth culling=%v)", s.settings.hiz_occlusion)
	}

	// Persistent buffer creation is the backend's job. Once the backend
	// calls create_buffer() for every Gpu_Buffer_Kind, refresh_frame_addresses()
	// copies the resulting device addresses into the FrameGlobalContext
	// mirror so the culling shaders can read them.

	// Wire the GPU completion external node + pre-frame hook on the
	// BF_DAG scheduler service. Failure is non-fatal (the renderer
	// still works; only the GPU completion gate is a no-op).
	if reg := core_service_registry(); reg != nil {
		handle, found := Core.service_find(reg, Core.BF_DAG_SCHEDULER_SERVICE_NAME)
		if found {
			instance := Core.service_get(reg, handle)
			if instance != nil {
				s.scheduler = cast(^Core.Scheduler_Service)instance
			}
		}
	}
	if s.scheduler == nil {
		log.warn("[BF_GPU] BF_DAG scheduler service unavailable; GPU completion external node disabled")
	} else if !gpu_completion_setup() {
		log.warn("[BF_GPU] GPU completion external node setup failed; rendering will not gate on GPU completion")
	}

	s.initialized = true
	log.infof(
		"[BF_GPU] renderer initialized (meshShaders=%v hiz=%v frustum=%v cone=%v sort=%v)",
		s.settings.mesh_shaders,
		s.settings.hiz_occlusion,
		s.settings.frustum_culling,
		s.settings.cone_culling,
		s.settings.gpu_sort_extension,
	)
	return true
}

renderer_shutdown :: proc() {
	s := &MODULE_STATE_VALUE
	if !s.initialized do return

	// The clipmap builders run on their own threads and execute module code; join
	// them before the module (and its worker entry point) is unloaded.
	terrain_mesh_stop_background_builds()

	gpu_completion_teardown()
	readback_shutdown()
	s.scheduler = nil
	asset_loader_destroy(&s.asset_loader, s.backend)
	gpu_environment_destroy(s.backend, &s.environment)
	delete(s.cameras)
	delete(s.lights)
	delete(s.particles)
	gpu_scene_destroy(&s.gpu)
	render_scene_destroy(&s.scene)
	extraction_plan_destroy(&s.extract_plan)
	gpu_store_destroy(&s.store)
	asset_sync_pending_destroy(&s.pending_destroys)
	frame_context_destroy(&s.frame_ctx)
	// Diagnostics: tear down only after Vulkan has gone away (so the
	// Vulkan-side helpers had a chance to release the query pool +
	// debug messenger). Init was called early; shutdown happens at
	// the very end so any final-frame dump still sees live data.
	renderer_diagnostics_shutdown()
	s^ = {}
	log.info("[BF_GPU] renderer shutdown")
}

// ===========================================================================
//* GPU completion external node.
//
// The pre-frame hook re-attaches a wait on this node for FramePresent every
// frame. The signal is driven by the Vulkan backend's non-blocking poll of the
// graphics timeline semaphore (vulkan_poll_graphics_completion), so the node is
// only released once the GPU actually finished the submission.

// gpu_completion_pre_frame_hook re-attaches a wait on the GPU completion node
// to FramePresent at the top of every begin_frame. Package-visible so
// tests_gpu_completion.odin can simulate a frame's begin_frame.
gpu_completion_pre_frame_hook :: proc(runtime_raw: rawptr, user_data: rawptr) {
	_ = runtime_raw
	// begin_frame runs after every module is activated, so this is the first
	// point where the editor UI and renderer pipelines are both ready. Reveal
	// the window here; the frame about to be recorded is the one the user sees.
	window_show_once()
	state := cast(^Module_State)user_data
	if state == nil || state.scheduler == nil do return
	if state.gpu_complete == Core.EXTERNAL_NODE_HANDLE_INVALID do return

	// The gate is an optimisation, not a correctness requirement (the swapchain
	// acquire already throttles), so leave FramePresent ungated until completion
	// is signalled from a device-side callback instead of a poll.
	state.gpu_completion_armed = true
}

// gpu_completion_setup wires the GPU completion node + pre-frame hook on the
// BF_DAG scheduler. False means "BF_DAG unavailable; the renderer still works
// but the GPU gate is a no-op". Package-visible for tests.
gpu_completion_setup :: proc() -> bool {
	s := &MODULE_STATE_VALUE
	if s.scheduler == nil do return false
	if s.scheduler.external_create == nil do return false
	if s.scheduler.register_pre_frame_hook == nil do return false

	s.gpu_complete = s.scheduler.external_create(s.scheduler)
	if s.gpu_complete == Core.EXTERNAL_NODE_HANDLE_INVALID {
		log.warn("[BF_GPU] external_create returned invalid handle for GPU completion")
		return false
	}

	if !s.scheduler.register_pre_frame_hook(
		s.scheduler,
		gpu_completion_pre_frame_hook,
		rawptr(s),
	) {
		log.warn("[BF_GPU] failed to register GPU completion pre-frame hook")
		if s.scheduler.external_destroy != nil {
			s.scheduler.external_destroy(s.scheduler, s.gpu_complete)
		}
		s.gpu_complete = Core.EXTERNAL_NODE_HANDLE_INVALID
		return false
	}

	log.info("[BF_GPU] GPU completion external node wired into BF_DAG")
	return true
}

// gpu_completion_teardown removes the node + pre-frame hook. Package-visible
// for tests.
gpu_completion_teardown :: proc() {
	s := &MODULE_STATE_VALUE
	if s.scheduler == nil do return
	if s.gpu_complete != Core.EXTERNAL_NODE_HANDLE_INVALID &&
	   s.scheduler.external_destroy != nil {
		s.scheduler.external_destroy(s.scheduler, s.gpu_complete)
	}
	s.gpu_complete = Core.EXTERNAL_NODE_HANDLE_INVALID
}

// gpu_completion_signal signals then resets the node so the next pre-frame
// hook can re-arm. Reset clears the signaled flag and waiter list (a leftover
// waiter would block the new frame's DAG node). Package-visible for tests.
gpu_completion_signal :: proc() {
	s := &MODULE_STATE_VALUE
	if s.scheduler == nil do return
	if s.gpu_complete == Core.EXTERNAL_NODE_HANDLE_INVALID do return

	if s.scheduler.external_signal != nil {
		s.scheduler.external_signal(s.scheduler, s.gpu_complete)
	}
	if s.scheduler.external_reset != nil {
		s.scheduler.external_reset(s.scheduler, s.gpu_complete)
	}
}



// ===========================================================================
//* Camera registry.
//
// Explicit active-camera semantics: the renderer owns the camera set and the
// designation; extraction never picks "the first camera it found". A
// registered entity is a Render_Camera only while it carries a Camera
// component.

renderer_register_camera :: proc(entity: ECS.Entity) -> bool {
	s := &MODULE_STATE_VALUE
	if !s.initialized || entity == ECS.ENTITY_INVALID do return false
	for existing in s.cameras {
		if existing == entity do return true
	}
	append(&s.cameras, entity)
	return true
}

renderer_unregister_camera :: proc(entity: ECS.Entity) -> bool {
	s := &MODULE_STATE_VALUE
	if !s.initialized do return false
	for existing, index in s.cameras {
		if existing == entity {
			ordered_remove(&s.cameras, index)
			if s.source.active_camera == entity do s.source.active_camera = ECS.ENTITY_INVALID
			if s.source.main_camera == entity do s.source.main_camera = ECS.ENTITY_INVALID
			return true
		}
	}
	return false
}

// Lights are renderer-owned like cameras: extracted from this list rather than
// a chunk walk, so a fixture needs no Render_Model.
renderer_register_light :: proc(entity: ECS.Entity) -> bool {
	s := &MODULE_STATE_VALUE
	if !s.initialized || entity == ECS.ENTITY_INVALID do return false
	for existing in s.lights {
		if existing == entity do return true
	}
	append(&s.lights, entity)
	return true
}

renderer_unregister_light :: proc(entity: ECS.Entity) -> bool {
	s := &MODULE_STATE_VALUE
	if !s.initialized do return false
	for existing, index in s.lights {
		if existing == entity {
			ordered_remove(&s.lights, index)
			return true
		}
	}
	return false
}

renderer_register_particle_emitter :: proc(entity: ECS.Entity) -> bool {
	s := &MODULE_STATE_VALUE
	if !s.initialized || entity == ECS.ENTITY_INVALID do return false
	for existing in s.particles {
		if existing == entity do return true
	}
	append(&s.particles, entity)
	return true
}

renderer_unregister_particle_emitter :: proc(entity: ECS.Entity) -> bool {
	s := &MODULE_STATE_VALUE
	if !s.initialized do return false
	for existing, index in s.particles {
		if existing == entity {
			ordered_remove(&s.particles, index)
			return true
		}
	}
	return false
}

// The camera the frame is rendered from. Registers the entity if needed.
renderer_set_active_camera :: proc(entity: ECS.Entity) -> bool {
	s := &MODULE_STATE_VALUE
	if !s.initialized do return false
	if entity == ECS.ENTITY_INVALID {
		s.source.active_camera = ECS.ENTITY_INVALID
		return true
	}
	if !renderer_register_camera(entity) do return false
	s.source.active_camera = entity
	return true
}

// The camera culling and streaming are driven from. Defaults to the active
// camera when never set.
renderer_set_main_camera :: proc(entity: ECS.Entity) -> bool {
	s := &MODULE_STATE_VALUE
	if !s.initialized do return false
	if entity == ECS.ENTITY_INVALID {
		s.source.main_camera = ECS.ENTITY_INVALID
		return true
	}
	if !renderer_register_camera(entity) do return false
	s.source.main_camera = entity
	return true
}

renderer_active_camera :: proc() -> ECS.Entity {
	return MODULE_STATE_VALUE.scene.active_camera_entity
}

@(private)
BOUNDS_DEBUG_STATE: i8 = -1
@(private)
BOUNDS_DEBUG_EARLY_DONE: bool
@(private)
BOUNDS_DEBUG_SETTLED_DONE: bool

@(private)
bounds_debug_enabled :: proc() -> bool {
	if BOUNDS_DEBUG_STATE < 0 {
		value := os.get_env_alloc("BF_GPU_DEBUG_BOUNDS", context.temp_allocator)
		BOUNDS_DEBUG_STATE = (len(value) > 0 && value != "0") ? 1 : 0
	}
	return BOUNDS_DEBUG_STATE != 0
}

// bounds_debug_dump prints one early and one settled snapshot of what the scene
// bounds pass sees, so a camera that frames the wrong extent can be traced to
// an unresolved instance, a spatial box or a stale store without a debugger.
@(private)
bounds_debug_dump :: proc(s: ^Module_State, tag: string, lo, hi: mth.Vec3) {
	live, unresolved: u32
	for instance in s.scene.instances {
		if .Live not_in instance.flags do continue
		live += 1
		if instance.gpu_model == GPU_MODEL_INVALID do unresolved += 1
	}
	fmt.printfln(
		"[BF_GPU] bounds %s: live=%d unresolved=%d pending=%d store_rev=%d lo=%v hi=%v",
		tag, live, unresolved, s.stats.pending_assets, s.store.revision, lo, hi,
	)
	shown: u32
	for instance, i in s.scene.instances {
		if .Live not_in instance.flags do continue
		if shown >= 8 do break
		shown += 1
		asset := Asset_ID(0)
		if int(i) < len(s.scene.origins) do asset = s.scene.origins[i].model.id
		model_id := instance.gpu_model
		if model_id == GPU_MODEL_INVALID && int(i) < len(s.scene.origins) {
			model_id = gpu_model_find(&s.store, asset)
		}
		model := gpu_model_get(&s.store, model_id)
		spatial := mth.AABB{}
		if int(instance.spatial_index) < len(s.scene.spatial) {
			spatial = s.scene.spatial[instance.spatial_index].bounds
		}
		model_min, model_max := mth.Vec3{}, mth.Vec3{}
		model_flags: u32
		if model != nil {
			model_min = model.bounds.min
			model_max = model.bounds.max
			model_flags = model.flags
		}
		world_min, world_max := mth.Vec3{}, mth.Vec3{}
		world: mth.Mat4
		if int(instance.transform_index) < len(s.scene.transforms) {
			world = s.scene.transforms[instance.transform_index].world
		}
		if model != nil {
			box := aabb_transform(model.bounds, world)
			world_min = box.min
			world_max = box.max
		}
		sx := mth.vec3_len([3]f32{world[0], world[1], world[2]})
		sy := mth.vec3_len([3]f32{world[4], world[5], world[6]})
		sz := mth.vec3_len([3]f32{world[8], world[9], world[10]})
		fmt.printfln(
			"[BF_GPU]  i=%d asset=%v gpu_model=%v flags=%v model_flags=%v pos=%v scale=(%.4f,%.4f,%.4f) spatial=[%v..%v] model=[%v..%v] world_box=[%v..%v]",
			i, asset, model_id, instance.flags, model_flags,
			mth.Vec3{world[12], world[13], world[14]}, sx, sy, sz,
			spatial.min, spatial.max, model_min, model_max, world_min, world_max,
		)
	}
}

renderer_update_scene_bounds :: proc(s: ^Module_State) {
	if s == nil do return
	lo := mth.Vec3{1e30, 1e30, 1e30}
	hi := mth.Vec3{-1e30, -1e30, -1e30}
	found := false
	for instance, i in s.scene.instances {
		if .Live not_in instance.flags do continue
		idx := instance.transform_index
		if int(idx) >= len(s.scene.transforms) do continue
		world := s.scene.transforms[idx].world

		// Union the world-space spatial bounds the culling chain tests with the
		// model's own local bounds. A skinned map entity can carry a small or
		// point spatial box (the armature origin) while its mesh spans the full
		// character, so neither source alone frames the scene.
		included := false
		if int(instance.spatial_index) < len(s.scene.spatial) {
			box := s.scene.spatial[instance.spatial_index].bounds
			if box.min != box.max {
				for axis in 0 ..< 3 {
					lo[axis] = min(lo[axis], box.min[axis])
					hi[axis] = max(hi[axis], box.max[axis])
				}
				included = true
			}
		}

		// Extraction resolves `gpu_model` from the store, but the store can land a
		// frame after the CPU mirror. Fall back to the source asset id so framing
		// never depends on that race.
		model_id := instance.gpu_model
		if model_id == GPU_MODEL_INVALID && int(i) < len(s.scene.origins) {
			model_id = gpu_model_find(&s.store, s.scene.origins[i].model.id)
		}
		model := gpu_model_get(&s.store, model_id)
		has_bounds := model != nil &&
			(model.bounds.min != (mth.Vec3{}) || model.bounds.max != (mth.Vec3{}))
		if has_bounds {
			box := aabb_transform(model.bounds, world)
			for axis in 0 ..< 3 {
				lo[axis] = min(lo[axis], box.min[axis])
				hi[axis] = max(hi[axis], box.max[axis])
			}
			// Skinned payloads bake the node transform into the cooked mesh but keep
			// the skeleton in its source units, so the palette maps model space back
			// through the instance transform. The world-transformed AABB can then be
			// orders of magnitude smaller than the rendered character. Include the
			// model extent anchored at the instance origin so framing never locks
			// onto a sliver. Static models trust the world transform alone.
			if model.flags & formats.BMODEL_FLAG_SKINNED != 0 {
				origin := mth.Vec3{world[12], world[13], world[14]}
				for axis in 0 ..< 3 {
					lo[axis] = min(lo[axis], origin[axis] + model.bounds.min[axis])
					hi[axis] = max(hi[axis], origin[axis] + model.bounds.max[axis])
				}
			}
			included = true
		}

		if !included {
			p := mth.Vec3{world[12], world[13], world[14]}
			for axis in 0 ..< 3 {
				lo[axis] = min(lo[axis], p[axis])
				hi[axis] = max(hi[axis], p[axis])
			}
		}
		found = true
	}

	// A terrain has no render model of its own; include its world extent so the
	// editor camera (and demo framing) can see a generated or paged terrain.
	terrain_scene_bounds(&lo, &hi, &found)

	s.scene_bounds_valid = found
	if found {
		s.scene_bounds_min = lo
		s.scene_bounds_max = hi
		if bounds_debug_enabled() {
			if !BOUNDS_DEBUG_EARLY_DONE {
				BOUNDS_DEBUG_EARLY_DONE = true
				bounds_debug_dump(s, "early", lo, hi)
			} else if s.stats.pending_assets == 0 && !BOUNDS_DEBUG_SETTLED_DONE {
				BOUNDS_DEBUG_SETTLED_DONE = true
				bounds_debug_dump(s, "settled", lo, hi)
			}
		}
	}
}

// Which chunks extraction walks. Defaults to the visible set.
renderer_set_extraction_scope :: proc(scope: Extraction_Scope) {
	MODULE_STATE_VALUE.source.scope = scope
}

// renderer_set_preview_mode makes extraction skip every MapDB entity so an
// editor tool can publish a map-free preview. Cameras, lights and the post chain
// still run, so the overlays composite exactly as they do over a level.
renderer_set_preview_mode :: proc(active: bool) {
	MODULE_STATE_VALUE.preview_active = active
}

renderer_extraction_stats :: proc() -> Extraction_Stats {
	return MODULE_STATE_VALUE.stats
}

renderer_render_scene :: proc() -> ^Render_Scene {
	return &MODULE_STATE_VALUE.scene
}

renderer_gpu_scene :: proc() -> ^GPU_Scene {
	return &MODULE_STATE_VALUE.gpu
}

renderer_resource_store :: proc() -> ^GPU_Resource_Store {
	return &MODULE_STATE_VALUE.store
}

// ===========================================================================
//* Per-frame hooks (called by the BF_DAG systems below).

// Scene extraction is two DAG systems at .Render_Extract: Plan and Stage. The
// Stage node work-steals the per-chunk reads across the worker pool via
// Scheduler_Service.parallel_for; Merge applies the staged records in canonical
// chunk order, so slot assignment is deterministic regardless of how the workers
// were scheduled.
//* DAG STEPS
@(private)
RENDERER_STAGE_TRACE: bool

@(private)
renderer_trace :: proc(stage: string) {
	if !RENDERER_STAGE_TRACE do return
	fmt.printfln("[trace] f=%d %s", MODULE_STATE_VALUE.frame_ctx.frame_idx, stage)
}

scene_extract_plan_step :: proc(raw_ctx: rawptr) {
	_ = raw_ctx
	s := &MODULE_STATE_VALUE
	renderer_trace("extract_plan")
	s.extract_active = false
	if !s.initialized do return
	if s.world == nil do return

	// A project with no authored camera still needs a view to draw
	// anything; create the renderer-owned default once.
	renderer_ensure_fallback_camera(s)

	frame_begin_ns := diag_begin_frame()
	// Anchor for the full-frame CPU timer; frame_present_step reads and clears
	// this so the total-frame delta lands on the SAME frame's ring slot, even
	// though the frame_context counter has been advanced by then.
	DIAGNOSTICS_STATE.frames_completion_anchor_ns = frame_begin_ns
	DIAGNOSTICS_STATE.frames_completion_frame_id = s.frame_ctx.frame_idx

	s.source.world = s.world
	s.source.store = &s.store
	s.source.cameras = s.cameras[:]
	s.source.lights = s.lights[:]
	s.source.particles = s.particles[:]
	s.source.viewport_w = s.viewport_w
	s.source.viewport_h = s.viewport_h

	// Preview mode extracts an empty explicit set: no chunk walk, so no MapDB
	// entity reaches the scene. Leaving preview restores the visible-chunk walk.
	if s.preview_active {
		s.source.scope = .Explicit_Entities
		s.source.entities = nil
	} else if s.source.scope == .Explicit_Entities {
		s.source.scope = .Visible_Chunks
		s.source.entities = nil
	}

	if !extraction_begin(&s.scene, &s.source) {
		log.warn("[BF_GPU] scene extraction did not run (missing world or component bindings)")
		return
	}

	plan_begin := time.tick_now()
	_ = extraction_plan(&s.scene, &s.source, &s.extract_plan)
	s.extract_plan_ns = u64(time.duration_nanoseconds(time.tick_since(plan_begin)))
	s.extract_begin_ns = frame_begin_ns
	s.extract_active = true
}

scene_extract_stage_step :: proc(raw_ctx: rawptr) {
	s := &MODULE_STATE_VALUE
	if !s.initialized || !s.extract_active do return
	renderer_trace("extract_stage")
	begin := time.tick_now()

	worker_id := 0
	if ctx := cast(^Core.Scheduler_System_Context) raw_ctx; ctx != nil do worker_id = ctx.worker_id

	if s.scheduler != nil && s.scheduler.parallel_for != nil {
		ctx := Extraction_Parallel_Ctx {
			scene = &s.scene,
			src   = &s.source,
			plan  = &s.extract_plan,
			index = ECS.world_chunk_index(s.source.world),
		}
		s.scheduler.parallel_for(
			s.scheduler,
			0,
			len(s.extract_plan.chunks),
			EXTRACTION_PARALLEL_GRAIN,
			extraction_parallel_chunk,
			rawptr(&ctx),
			worker_id,
		)
	} else {
		extraction_stage(&s.scene, &s.source, &s.extract_plan)
	}
	s.extract_stage_ns = u64(time.duration_nanoseconds(time.tick_since(begin)))
}

scene_extract_merge_step :: proc(raw_ctx: rawptr) {
	_ = raw_ctx
	s := &MODULE_STATE_VALUE
	if !s.initialized || !s.extract_active do return

	renderer_trace("extract_merge")
	merged := extraction_merge(&s.scene, &s.source, &s.extract_plan)
	merged.chunk_walk_ns = s.extract_plan_ns
	merged.entity_extract_ns = s.extract_stage_ns
	s.stats = merged

	renderer_update_scene_bounds(s)

	diag_record_extraction(s.frame_ctx.frame_idx, &s.stats)
	diag_finish_stage(&DIAGNOSTICS_STATE.cpu.scene_extract, s.frame_ctx.frame_idx, s.extract_begin_ns)
	s.extract_active = false
}

// CULL_TRACE_FRAME is the first frame the one-shot culling summary prints on.
// Debug builds only; counters are one frame old (sampled from the reused slot).
@(private)
CULL_TRACE_FRAME :: u64(50)

@(private)
CULL_TRACE_PRINTED: bool

// render_cull_trace prints the per-level culling counters, mode and Morton gate
// state. Read it as visible/candidates per level: a level with candidates but
// no visible entries dropped the geometry.
@(private)
render_cull_trace :: proc(s: ^Module_State) {
	if CULL_TRACE_PRINTED do return
	if s.frame_ctx.frame_idx < CULL_TRACE_FRAME do return
	CULL_TRACE_PRINTED = true

	cs := s.gpu.frame_culling
	draws, draws_valid := vulkan_compact_count_latest()
	mode := "cpu-bridge"
	if !s.gpu.cpu_visibility do mode = "gpu"
	fmt.printfln(
		"[BF_GPU/CULL] frame=%d mode=%s morton=%v(auto=%v use=%v) warp=%v async=%v all_tf=%d static_tf=%d models=%d chunks=%d cand=%d/%v groups=%d draws=%d(%v) | chunk %d/%d model %d/%d mesh %d/%d terrain %d/%d hiz(c=%d m=%d s=%d t=%d) lod=[%d,%d,%d,%d]",
		s.frame_ctx.frame_idx,
		mode,
		vulkan_morton_active(),
		vulkan_morton_autotune_active(),
		vulkan_morton_autotune_use_morton(),
		vulkan_morton_warp_active(),
		vulkan_async_compute_active(),
		s.gpu.frame_all_transforms,
		s.gpu.frame_static_transforms,
		s.gpu.frame_model_count,
		s.gpu.frame_static_chunk_count,
		s.gpu.frame_chunk_candidates,
		s.gpu.frame_chunk_hierarchy,
		s.gpu.frame_draw_group_count,
		draws,
		draws_valid,
		cs.chunk_visible, cs.chunk_candidates,
		cs.model_visible, cs.model_candidates,
		cs.mesh_visible, cs.mesh_candidates,
		cs.terrain_visible, cs.terrain_candidates,
		cs.chunk_hiz_culled, cs.model_hiz_culled, cs.mesh_hiz_culled, cs.terrain_hiz_culled,
		cs.lod_selected[0], cs.lod_selected[1], cs.lod_selected[2], cs.lod_selected[3],
	)
}

// render_upload_scene_step runs at .Render_Upload and produces the GPU_Scene
// mirror from the extracted Render_Scene. The frame-context mirror is a
// separate node so the DAG can order it explicitly instead of serialising one
// large critical-path node.
render_upload_scene_step :: proc(raw_ctx: rawptr) {
	_ = raw_ctx
	s := &MODULE_STATE_VALUE
	if !s.initialized do return

	// A live AA change rebuilds the multisampled targets and the pipelines that
	// bake the sample count; do it before the upload stage captures any handle.
	if s.aa_switch_pending {
		s.aa_switch_pending = false
		vulkan_apply_pending_aa_mode()
	}

	// The scene clip can change the render extent when the viewport cell is
	// resized. Rebuild the extent-bound targets before the upload captures any
	// handle for this frame.
	if POST_CHAIN_STATE.initialized {
		target := vulkan_traditional_render_extent()
		current := POST_CHAIN_STATE.render_extent
		if target.width != current.width || target.height != current.height {
			vulkan_traditional_recreate_depth_attachment()
			vulkan_hiz_recreate()
		}
	}

	renderer_trace("upload")

	s.gpu.settings = s.settings

	update_begin_ns := diag_begin_frame()
	if !gpu_scene_update(&s.gpu, &s.scene, &s.store) {
		log.warn("[BF_GPU] GPU scene update failed")
		s.upload_scene_ok = false
		diag_finish_stage(&DIAGNOSTICS_STATE.cpu.gpu_scene_update, s.frame_ctx.frame_idx, update_begin_ns)
		return
	}
	s.upload_scene_ok = true
	diag_finish_stage(&DIAGNOSTICS_STATE.cpu.gpu_scene_update, s.frame_ctx.frame_idx, update_begin_ns)

	// Compact the chunk candidate list from the host octree before the upload
	// pass records it. The GPU chunk pass reads it this frame.
	gpu_scene_refresh_chunk_candidates(&s.gpu)

	// Fold any per-asset LOD/cull profiles the editor published into the model
	// allocations before this frame's buffers are uploaded.
	asset_lod_apply(&s.gpu, &s.store)

	// Refresh material texture slots from the store: materials may have been
	// packed before their textures uploaded, leaving stale bindless slots.
	_ = gpu_scene_refresh_material_textures(&s.gpu, &s.store)
}

// render_upload_frame_step mirrors GPU_Scene counters and addresses into the
// Frame_Context. It reads what render_upload_scene_step wrote; the private
// access bit encodes that dependency.
render_upload_frame_step :: proc(raw_ctx: rawptr) {
	_ = raw_ctx
	s := &MODULE_STATE_VALUE
	if !s.initialized do return
	if !s.upload_scene_ok do return

	// Consumed only by the depth-prepass culling pass; default off until the
	// Hi-Z state below proves a matched previous-frame pyramid is available.
	renderer_set_temporal_cull_valid(false)

	upload_begin_ns := diag_begin_frame()

	// Prefer GPU culling counters over the CPU frustum mirror when the GPU chain
	// owns culling. The sample is one slot old, which the rings absorb.
	if !s.gpu.cpu_visibility && vulkan_gpu_culling_stats_available() {
		culling_stats_from_gpu(&s.gpu.frame_culling, vulkan_gpu_culling_stats_latest())
	}

	// Explicit Hi-Z invalidation: a camera cut or projection change makes the
	// previous depth pyramid an unsound occluder, so occlusion is disabled for
	// this frame; the pyramid is rebuilt from the new viewpoint.
	hiz_camera_valid := true
	// Separate from hiz_camera_valid: on the depth-prepass path the shading cull
	// always reads a pyramid built this frame, but the *prepass* cull samples the
	// resident (previous-frame) pyramid and may only do so when the current camera
	// still matches the viewpoint that built it.
	temporal_cull_valid := false
	vulkan_hiz_clear_camera_cut_flag()
	if s.settings.hiz_occlusion && !s.gpu.cpu_visibility && vulkan_hiz_initialized() {
		camera: ^Gpu_Camera = nil
		cam_index := int(s.gpu.frame_active_camera)
		// While frozen, the Hi-Z pyramid is pinned to the culling camera, so the
		// camera snapshot must track that same frozen view; on unfreeze the live
		// camera then mismatches and triggers the normal camera-cut invalidation.
		if renderer_get_culling_debug_frozen() {
			if dense := sparse_map_dense(&s.gpu.sparse.cameras, s.gpu.frame_cull_camera_entity); dense != INVALID_INDEX {
				cam_index = int(dense)
			}
		}
		if cam_index >= 0 && cam_index < len(s.gpu.cameras.data) {
			camera = &s.gpu.cameras.data[cam_index]
		}
		if vulkan_traditional_hzb_prepass_available() {
			// The resident pyramid in this slot was built the last time the slot was
			// used; compare against that viewpoint (stored before this frame updates
			// it) so the prepass can temporal-cull against a matched, if old, view.
			// The shade pass rebuilds from this frame's depth, so shading occlusion
			// stays valid regardless of the match.
			temporal_cull_valid = camera != nil && vulkan_hiz_camera_matches_temporal(camera)
			if camera != nil do vulkan_hiz_snapshot_camera(camera)
		} else if camera != nil {
			// The pyramid is built from the active camera's render, so match it.
			hiz_camera_valid = vulkan_hiz_camera_matches(camera)
			vulkan_hiz_snapshot_camera(camera)
		}
	} else {
		vulkan_hiz_invalidate_camera()
	}
	renderer_set_temporal_cull_valid(
		temporal_cull_valid && temporal_cull_env_enabled() && !renderer_get_culling_debug_frozen(),
	)

	// Snapshot the sorted transparent draw list here, on the loader thread,
	// because the asset pools it reads are mutated by this stage.
	_ = vulkan_traditional_prepare_transparent()

	// Global indirect command counts are RESIDENT commands, not instance counts:
	// the culling reset pass iterates them and the mesh allocation table indexes
	// into them.
	traditional_count := u32(len(s.gpu.indirect_commands))
	meshlet_count     := u32(len(s.gpu.meshlet_indirect_commands))
	command_count     := traditional_count + meshlet_count
	// Forward+ tile grid and screen-space LOD follow the internal render
	// extent (swapchain x render_scale) because that is the resolution the
	// geometry pass rasterises at; the swapchain only matters to the composite.
	render_extent := vulkan_traditional_render_extent()
	render_w := f32(max(render_extent.width, 1))
	render_h := f32(max(render_extent.height, 1))
	if render_extent.width == 0 || render_extent.height == 0 {
		render_w = s.viewport_w
		render_h = s.viewport_h
	}
	cluster_near, cluster_far := forward_plus_cluster_range(&s.gpu)
	update_frame_scalar_state(
		&s.frame_ctx,
		&s.settings,
		s.gpu.frame_main_camera_entity,
	s.gpu.frame_active_camera_entity,
	s.gpu.frame_cull_camera_entity,
		command_count,
		traditional_count,
		meshlet_count,
		s.gpu.frame_static_chunk_count,
		s.gpu.frame_model_count,
		s.gpu.frame_all_transforms,
		s.gpu.frame_static_transforms,
		render_w,
		render_h,
		s.gpu.frame_direction_light_count,
		s.gpu.frame_point_light_count,
		s.gpu.frame_spot_light_count,
		cluster_near,
		cluster_far,
	)

	// The geometry culling authored the per-visible-instance meta table this
	// frame, so the traditional vertex shader can skip the sparse-map lookups.
	// The CPU visibility bridge writes the instance list on the host without it.
	if !s.gpu.cpu_visibility {
		s.frame_ctx.frame_ctx.instance_meta_valid = 1
	}

	// Particle simulation inputs. Time is frame-indexed at 60 Hz so a capture at
	// a fixed frame number is deterministic regardless of wall-clock timing.
	{
		fc := &s.frame_ctx.frame_ctx
		fc.particle_emitter_count = u32(len(s.gpu.particle_emitters))
		fc.particle_budget        = s.settings.particle_budget
		fc.particle_time          = f32(s.frame_ctx.frame_idx) / 60.0
		fc.particle_dt            = 1.0 / 60.0
	}

	if !hiz_camera_valid {
		fc := &s.frame_ctx.frame_ctx
		fc.enable_chunk_occlusion_culling      = 0
		fc.enable_model_occlusion_culling      = 0
		fc.enable_mesh_occlusion_culling       = 0
		fc.enable_meshlet_occlusion_culling    = 0
		vulkan_hiz_note_camera_cut()
	}

	// A terrain edit invalidates the *previous* pyramid's occluder depths. On the
	// prepass path the pyramid is rebuilt from this frame's depth before culling,
	// so the edit is already reflected and no whole-frame occlusion disable is
	// needed. Only the stale-pyramid fallback must drop it.
	if terrain_mesh_edited() && !vulkan_traditional_hzb_prepass_available() {
		hiz_camera_valid = false
		vulkan_hiz_note_camera_cut()
	}

	// Terrain-as-occludee culling uses the same camera-match validity as the
	// geometry cull (hiz_camera_valid is false on a camera cut), so the pyramid is
	// only sampled when the viewpoint still matches. It uses the fresh prepass
	// pyramid (tight test) when available and the end-of-frame pyramid otherwise
	// (conservative test, chosen in terrain_mesh_record_hzb_cull).
	TERRAIN_HZB_ALLOWED = terrain_hzb_gate(
		occlusion_enabled = s.settings.hiz_occlusion,
		camera_valid      = hiz_camera_valid,
		env_enabled       = terrain_hzb_env_enabled(),
		terrain_active    = terrain_mesh_active(),
		cpu_visibility    = s.gpu.cpu_visibility,
		hiz_initialized   = vulkan_hiz_initialized(),
		camera_present    = s.gpu.frame_active_camera != INVALID_INDEX,
	)
	terrain_mesh_prepare_frame()

	// Point / spot lighting needs the tile lists the Forward+ compute pass
	// publishes. Without them, directional lights still shade.
	if !s.light_tiles || !vulkan_light_culling_initialized() {
		s.frame_ctx.frame_ctx.enable_forward_plus_point_lights = 0
		s.frame_ctx.frame_ctx.enable_forward_plus_spot_lights  = 0
	}

	// Light culling counters come from the same host-visible array; one frame old.
	s.gpu.frame_light_culling = {}
	if vulkan_gpu_culling_stats_available() {
		s.gpu.frame_light_culling = light_culling_stats_from_gpu(
			vulkan_gpu_culling_stats_latest(),
			s.gpu.frame_point_light_count,
			s.gpu.frame_spot_light_count,
		)
	}

	refresh_frame_addresses(&s.frame_ctx)
	// Publish the environment cube handle the fragment shader samples.
	s.frame_ctx.frame_ctx.active_environment_index = s.environment.bindless
	s.frame_ctx.frame_ctx.sun_dir_x = s.environment.sun_direction[0]
	s.frame_ctx.frame_ctx.sun_dir_y = s.environment.sun_direction[1]
	s.frame_ctx.frame_ctx.sun_dir_z = s.environment.sun_direction[2]
	s.frame_ctx.frame_ctx.sun_radiance_x = s.environment.sun_radiance[0]
	s.frame_ctx.frame_ctx.sun_radiance_y = s.environment.sun_radiance[1]
	s.frame_ctx.frame_ctx.sun_radiance_z = s.environment.sun_radiance[2]

	fc := &s.frame_ctx.frame_ctx
	post := s.settings.post
	fc.fog_density      = post.fog_density
	fc.fog_falloff      = post.fog_falloff
	fc.fog_base_height  = post.fog_base_height
	fc.fog_start        = post.fog_start
	fc.fog_max_distance = post.fog_max_distance
	fc.fog_sun_scatter  = post.fog_sun_scatter
	fc.fog_anisotropy   = post.fog_anisotropy
	fc.fog_color_r      = post.fog_color[0]
	fc.fog_color_g      = post.fog_color[1]
	fc.fog_color_b      = post.fog_color[2]

	diag_record_gpu_scene(s.frame_ctx.frame_idx, &s.gpu)
	when ODIN_DEBUG {
		render_cull_trace(s)
	}
	diag_record_pipeline_audit(&s.scene, &s.gpu, &s.store)
	diag_record_scene_memory(s.frame_ctx.frame_idx, &s.scene, &s.gpu)
	diag_finish_stage(&DIAGNOSTICS_STATE.cpu.upload, s.frame_ctx.frame_idx, upload_begin_ns)
}

// Asset_Load runs in .Render_Upload, after the scene/frame mirror and before
// the .Render_Submit stage barrier. File I/O, decode and buffer creation no
// longer extend the submit critical path, and the copies it queues are consumed
// by this frame's record pass (upload latency improves by one frame).
asset_load_step :: proc(raw_ctx: rawptr) {
	_ = raw_ctx
	s := &MODULE_STATE_VALUE
	if !s.initialized do return
	if s.backend == nil do return

	asset_begin := time.tick_now()
	_ = asset_loader_step(&s.asset_loader, &s.store, s.backend, &s.gpu, &s.scene)
	s.asset_step_ms = time.duration_milliseconds(time.tick_since(asset_begin))
}

// MAX_BOOTSTRAP_SKIPS bounds how many consecutive submit frames may be skipped
// while the first asset batch drains.
MAX_BOOTSTRAP_SKIPS :: u32(64)

// render_skip_pause sleeps on a skipped frame instead of spinning. A configured
// frame cap is the target; an uncapped project pauses 1 ms so the loop stops
// burning a core without throttling asset streaming.
@(private)
render_skip_pause :: proc(s: ^Module_State) {
	pause_ns: i64 = 1_000_000
	if s != nil && s.settings.frame_rate_limit > 0 {
		pause_ns = i64(1_000_000_000) / i64(s.settings.frame_rate_limit)
	}
	if pause_ns > 0 do time.sleep(time.Duration(pause_ns))
}

// render_submit_step runs at .Render_Submit: hands the staged GPU_Scene to the
// backend, then advances the frame counter. The GPU-completion node is signalled
// by the backend's timeline poll, not here.
render_submit_step :: proc(raw_ctx: rawptr) {
	_ = raw_ctx
	s := &MODULE_STATE_VALUE
	if !s.initialized do return

	renderer_trace("submit")
	submit_begin_ns := diag_begin_frame()
	s.frame_skipped = false
	//* The editor hides the viewport whenever a graph or another tool covers
	//* its tab. The scene passes are skipped for the frame; the clear and the
	//* retained UI overlay still record.
	SCENE_HIDDEN = !scene_visible()

	if s.backend == nil {
		s.frame_skipped = true
		diag_finish_stage(&DIAGNOSTICS_STATE.cpu.submit, s.frame_ctx.frame_idx, submit_begin_ns)
		return
	}

	// The loader already ran as its own .Render_Upload node this frame.
	asset_ms := s.asset_step_ms

	// A user-triggered HDR swap rebakes here, before the frame graph records.
	// gpu_environment_reload_step makes the device idle first, so the cubemaps
	// it destroys are not still sampled by an in-flight frame slot.
	gpu_environment_reload_step(s.backend, &s.environment)

	// An occluded/throttled swapchain can block present for seconds, capping
	// streaming at one texture per stall. Skip GPU submission while the first
	// batch drains so the loop spins and the map reaches the GPU immediately.
	// Capture mode skips too (it never presents, but fullscreen post passes while
	// textures stream on the same queue wedge this GPU).
	if !capture_enabled() && !render_probe_force_render() && window_is_occluded() {
		if render_probe_enabled() {
			fmt.printfln("[PROBE] f=%d occluded asset=%.2fms pending=%v",
				s.frame_ctx.frame_idx, asset_ms, asset_loader_has_pending(&s.asset_loader))
		}
		s.frame_skipped = true
		render_skip_pause(s)
		frame_context_advance(&s.frame_ctx)
		diag_finish_stage(&DIAGNOSTICS_STATE.cpu.submit, s.frame_ctx.frame_idx, submit_begin_ns)
		return
	}
	if asset_loader_has_pending(&s.asset_loader) && s.bootstrap_skips < MAX_BOOTSTRAP_SKIPS {
		s.bootstrap_skips += 1
		s.frame_skipped = true
		render_skip_pause(s)
		frame_context_advance(&s.frame_ctx)
		diag_finish_stage(&DIAGNOSTICS_STATE.cpu.submit, s.frame_ctx.frame_idx, submit_begin_ns)
		return
	}
	s.bootstrap_skips = 0

	record_begin := time.tick_now()
	record_ok := s.backend.record_frame(&s.gpu, &s.frame_ctx)
	record_ms := time.duration_milliseconds(time.tick_since(record_begin))
	if render_probe_enabled() && (record_ms > 20.0 || s.frame_ctx.frame_idx % 20 == 0) {
		fmt.printfln("[PROBE] f=%d ok=%v asset=%.2fms record=%.2fms pending=%v",
			s.frame_ctx.frame_idx, record_ok, asset_ms, record_ms,
			asset_loader_has_pending(&s.asset_loader))
	}

	if !record_ok {
		// Drop the frame instead of retrying forever (a failing acquire would
		// otherwise spin without advancing and block the message pump).
		if RECORD_FAIL_LOG_COUNT < 8 {
			RECORD_FAIL_LOG_COUNT += 1
			reason := vulkan_last_record_fail()
			code := vulkan_last_record_fail_code()
			switch {
			case reason != nil && code != 0:
				fmt.printfln("[BF_GPU] record_frame failed at frame=%d (%s code=%d); dropping frame", s.frame_ctx.frame_idx, reason, code)
			case reason != nil:
				fmt.printfln("[BF_GPU] record_frame failed at frame=%d (%s); dropping frame", s.frame_ctx.frame_idx, reason)
			case:
				fmt.printfln("[BF_GPU] record_frame failed at frame=%d; dropping frame", s.frame_ctx.frame_idx)
			}
		}
		s.frame_skipped = true
		frame_context_advance(&s.frame_ctx)
		diag_finish_stage(&DIAGNOSTICS_STATE.cpu.submit, s.frame_ctx.frame_idx, submit_begin_ns)
		time.sleep(time.Millisecond)
		return
	}

	frame_context_advance(&s.frame_ctx)

	// Retire asset-side pending destructions. `up_to` must be the last
	// *completed* timeline value; a frame index would free entries still in use.
	up_to := s.frame_ctx.frame_idx
	if s.backend != nil && s.backend.completed_timeline != nil {
		up_to = s.backend.completed_timeline()
	}
	gpu_asset_sync_tick(&s.pending_destroys, s.backend, up_to)

	diag_finish_stage(&DIAGNOSTICS_STATE.cpu.submit, s.frame_ctx.frame_idx, submit_begin_ns)
}

//* PROBE (temporary): env-gated per-frame timing / pass-skip flags.
@(private)
RENDER_PROBE_ENABLED: bool
@(private)
RENDER_PROBE_INIT: bool
@(private)
RECORD_FAIL_LOG_COUNT: int
@(private)
FORCE_RENDER_ENABLED: bool
@(private)
FORCE_RENDER_INIT: bool
@(private)
NO_ACQ_WAIT: bool
@(private)
NO_ACQ_WAIT_INIT: bool
@(private)
NO_XFER_WAIT: bool
@(private)
NO_XFER_WAIT_INIT: bool
@(private)
NO_PRESENT: bool
@(private)
NO_PRESENT_INIT: bool
@(private)
SKIP_GEOMETRY: bool
@(private)
SKIP_GEOMETRY_INIT: bool
@(private)
SKIP_POST: bool
@(private)
SKIP_POST_INIT: bool
@(private)
SKIP_SHADOW: bool
@(private)
SKIP_SHADOW_INIT: bool
@(private)
SKIP_SKY: bool
@(private)
SKIP_SKY_INIT: bool

// SCENE_HIDDEN is sampled once per frame in render_submit_step. While the
// editor's viewport is covered, the viewport passes do no work.
@(private)
SCENE_HIDDEN: bool

// env_flag caches whether `name` is set (non-empty) on first use.
@(private)
env_flag :: #force_inline proc(cached: ^bool, initialized: ^bool, name: string) -> bool {
	if !initialized^ {
		initialized^ = true
		cached^ = len(os.get_env_alloc(name, context.temp_allocator)) > 0
	}
	return cached^
}

@(private)
render_probe_enabled :: #force_inline proc() -> bool { return env_flag(&RENDER_PROBE_ENABLED, &RENDER_PROBE_INIT, "BF_GPU_PROBE") }
@(private)
render_probe_force_render :: #force_inline proc() -> bool { return env_flag(&FORCE_RENDER_ENABLED, &FORCE_RENDER_INIT, "BF_GPU_FORCE_RENDER") }
@(private)
render_probe_no_acquire_wait :: #force_inline proc() -> bool { return env_flag(&NO_ACQ_WAIT, &NO_ACQ_WAIT_INIT, "BF_GPU_NO_ACQ_WAIT") }
@(private)
render_probe_no_transfer_wait :: #force_inline proc() -> bool { return env_flag(&NO_XFER_WAIT, &NO_XFER_WAIT_INIT, "BF_GPU_NO_XFER_WAIT") }
@(private)
render_probe_no_present :: #force_inline proc() -> bool { return env_flag(&NO_PRESENT, &NO_PRESENT_INIT, "BF_GPU_NO_PRESENT") }
@(private)
render_probe_skip_geometry :: #force_inline proc() -> bool { return SCENE_HIDDEN || env_flag(&SKIP_GEOMETRY, &SKIP_GEOMETRY_INIT, "BF_GPU_SKIP_GEOMETRY") }
@(private)
render_probe_skip_post :: #force_inline proc() -> bool { return SCENE_HIDDEN || env_flag(&SKIP_POST, &SKIP_POST_INIT, "BF_GPU_SKIP_POST") }
@(private)
render_probe_skip_shadow :: #force_inline proc() -> bool { return SCENE_HIDDEN || env_flag(&SKIP_SHADOW, &SKIP_SHADOW_INIT, "BF_GPU_SKIP_SHADOW") }
@(private)
render_probe_skip_sky :: #force_inline proc() -> bool { return SCENE_HIDDEN || env_flag(&SKIP_SKY, &SKIP_SKY_INIT, "BF_GPU_SKIP_SKY") }

// renderer_deferred_pipelines_step builds optional pipeline groups after the
// first frame has been presented. Morphological sort, particle and traditional
// debug/selection variants are expensive driver compiles and are unused in most
// editor scenes, so paying for them during module activation only delays the
// window. One group is built per call: a cold compile can take seconds and
// should not stall two unrelated subsystems in the same frame.
@(private)
renderer_deferred_pipelines_step :: proc() {
	s := &MODULE_STATE_VALUE
	if !s.initialized do return

	if !vulkan_particles_initialized() && s.settings.particles_enabled &&
	   len(s.gpu.particle_emitters) > 0 {
		if !vulkan_particles_init() {
			log.warn("[BF_GPU] deferred particle pipeline init failed")
		}
		return
	}

	if !vulkan_morton_initialized() && s.settings.morton_clustering && !s.gpu.cpu_visibility {
		count := vulkan_morton_cluster_count()
		// Forced mode must honour even a small cluster set; auto mode only
		// pays for the sort when there is enough work for it to be measured.
		needed := count > 0
		if s.settings.morton_auto {
			needed = count >= MORTON_AUTOTUNE_MIN_CLUSTERS
		}
		if needed {
			if !vulkan_morton_init() {
				log.warn("[BF_GPU] deferred Morton pipeline init failed")
			}
			return
		}
	}

	if VULKAN_TRADITIONAL_STATE.selection_outline_count > 0 &&
	   VULKAN_TRADITIONAL_STATE.pipeline_outline_mark == nil &&
	   !VULKAN_TRADITIONAL_STATE.outline_failed {
		if !vulkan_traditional_build_outline_pipelines() {
			log.warn("[BF_GPU] deferred selection outline pipeline init failed")
		}
		return
	}

	when ODIN_DEBUG {
		if MODULE_STATE_VALUE.debug.view == .Wireframe &&
		   !debug_wireframe_pipeline_available() &&
		   !VULKAN_TRADITIONAL_STATE.wireframe_failed {
			if !vulkan_traditional_build_wireframe_pipelines() {
				log.warn("[BF_GPU] deferred wireframe pipeline init failed")
			}
			return
		}
		if MODULE_STATE_VALUE.debug.view == .Overdraw &&
		   VULKAN_TRADITIONAL_STATE.pipeline_overdraw == nil &&
		   !VULKAN_TRADITIONAL_STATE.overdraw_failed {
			if !vulkan_traditional_build_overdraw_pipeline() {
				log.warn("[BF_GPU] deferred overdraw pipeline init failed")
			}
			return
		}
	}
}

// frame_present_step runs at .PostRender and closes the CPU-side frame timer.
// The actual GPU work was already submitted by .Render_Submit.
frame_present_step :: proc(raw_ctx: rawptr) {
	_ = raw_ctx
	s := &MODULE_STATE_VALUE
	if !s.initialized do return
	// The first presented frame is on screen: build any optional pipeline
	// groups the scene now needs without delaying startup.
	if !s.frame_skipped do renderer_deferred_pipelines_step()
	renderer_trace("present")
	if RENDERER_STAGE_TRACE {
		fmt.printfln(
			"[trace] f=%d extract=%.2f upload=%.2f submit=%.2f present=%.2f total=%.2f gpuwait=%.2f",
			DIAGNOSTICS_STATE.frames_completion_frame_id,
			ms_at(DIAGNOSTICS_STATE.cpu.scene_extract),
			ms_at(DIAGNOSTICS_STATE.cpu.upload),
			ms_at(DIAGNOSTICS_STATE.cpu.submit),
			ms_at(DIAGNOSTICS_STATE.cpu.frame_present),
			ms_at(DIAGNOSTICS_STATE.cpu.total_frame),
			ms_at(DIAGNOSTICS_STATE.cpu.gpu_wait),
		)
	}
	frame_begin := DIAGNOSTICS_STATE.frames_completion_anchor_ns
	frame_id    := DIAGNOSTICS_STATE.frames_completion_frame_id
	if frame_begin != 0 && frame_id != 0 {
		// A skipped frame did no GPU work; carry the last presented frame into
		// the ring so fps/p50 report real throughput instead of a near-empty
		// frame's thousands of fps. The skip path already paced itself.
		if s.frame_skipped {
			diag_record_frame_skipped(frame_id)
		} else {
			diag_record_frame_finish(frame_id, frame_begin)
		}
		DIAGNOSTICS_STATE.frames_completion_anchor_ns = 0

		// Optional frame-rate cap: sleep after present, before the next DAG frame,
		// so it paces the loop without touching measured CPU work. Capture mode
		// ignores it so frame numbering stays deterministic.
		limit := s.settings.frame_rate_limit
		if !s.frame_skipped && limit > 0 && !capture_enabled() {
			target_ns := i64(1_000_000_000) / i64(limit)
			end_ns := time.time_to_unix_nano(time.now())
			elapsed := end_ns - frame_begin
			if elapsed >= 0 && elapsed < target_ns {
				time.sleep(time.Duration(target_ns - elapsed))
			}
		}
	}
}

// ===========================================================================
// System registration. Called from module_register once the component
// registration interface is available.
// ===========================================================================

// Access-mask bit indices private to BF_GPU's extraction systems. They only
// need to be unique within the systems that share a stage.
@(private = "file")
EXTRACT_ACCESS_PLAN :: u32(40)
@(private = "file")
EXTRACT_ACCESS_SCENE :: u32(41)
@(private = "file")
EXTRACT_ACCESS_STAGE :: u32(42)

// Render_Upload is split into a scene-mirror node, a frame-mirror node and an
// asset-loader node. The scene node writes this bit; the frame and asset nodes
// read it. The frame node also writes FRAME, which the asset node reads, so the
// loader is ordered last and never races the frame mirror's GPU_Scene reads.
@(private = "file")
UPLOAD_ACCESS_SCENE :: u32(50)
@(private = "file")
UPLOAD_ACCESS_FRAME :: u32(51)

// Four gather partitions run in Render_Extract with disjoint write masks so the
// DAG schedules them concurrently. Each partition owns one prefetch buffer.
@(private = "file")
GATHER_ACCESS_BASE :: u32(60)

renderer_register_systems :: proc(ctx: ^Core.Lib_Context) -> bool {
	// Systems register through the component registration API so the engine's
	// scheduler merges them from module.registration.systems.
	api_raw := Core.lib_context_query(
		ctx,
		Core.CORE_LIB_INTERFACE_COMPONENT_REGISTRATION,
		Core.COMPONENT_REGISTRATION_API_VERSION,
	)
	if api_raw == nil {
		log.error("[BF_GPU] component_registration interface unavailable; systems not registered")
		return false
	}
	api := cast(^Core.Component_Registration_API)api_raw

	// Stage barriers order Render_Extract -> Render_Upload -> Render_Submit ->
	// FramePresent. Within Render_Extract the access masks add Plan -> Stage ->
	// Merge; the Stage node itself fans out across workers with parallel_for.
	//
	// Bit layout (private to BF_GPU):
	//   PLAN   Plan writes; Stage and Merge read.
	//   SCENE  Plan and Merge write; Stage reads (previous frame state).
	//   STAGE  Stage writes; Merge reads.
	plan_write := Core.access_mask_from_bit(EXTRACT_ACCESS_PLAN)
	Core.access_mask_or(&plan_write, Core.access_mask_from_bit(EXTRACT_ACCESS_SCENE))
	scene_bit := Core.access_mask_from_bit(EXTRACT_ACCESS_SCENE)

	// Asset_Load must run after both upload-mirror nodes (see the stage comment).
	upload_loader_read := Core.access_mask_from_bit(UPLOAD_ACCESS_SCENE)
	Core.access_mask_or(&upload_loader_read, Core.access_mask_from_bit(UPLOAD_ACCESS_FRAME))

	merge_read := plan_write
	Core.access_mask_or(&merge_read, Core.access_mask_from_bit(EXTRACT_ACCESS_STAGE))

	registrations := make(
		[dynamic]Core.System_Registration,
		0,
		2 + 4,
		context.temp_allocator,
	)
	append(&registrations, Core.System_Registration {
		name    = "BF_GPU.SceneExtract.Plan",
		execute = scene_extract_plan_step,
		info    = Core.System_Info{stage = .Render_Extract, write_mask = plan_write, flags = {.GPU}},
	})

	append(&registrations, Core.System_Registration {
		name    = "BF_GPU.SceneExtract.Stage",
		execute = scene_extract_stage_step,
		info    = Core.System_Info {
			stage      = .Render_Extract,
			read_mask  = plan_write,
			write_mask = Core.access_mask_from_bit(EXTRACT_ACCESS_STAGE),
			flags      = {.GPU},
		},
	})

	append(&registrations, Core.System_Registration {
		name    = "BF_GPU.SceneExtract.Merge",
		execute = scene_extract_merge_step,
		info    = Core.System_Info {
			stage      = .Render_Extract,
			read_mask  = merge_read,
			write_mask = scene_bit,
			flags      = {.GPU},
		},
	})
	gather_names := [GATHER_PARTITIONS]string {
		"BF_GPU.Asset_Gather.0",
		"BF_GPU.Asset_Gather.1",
		"BF_GPU.Asset_Gather.2",
		"BF_GPU.Asset_Gather.3",
	}
	gather_steps := [GATHER_PARTITIONS]proc(rawptr) {
		asset_gather_step_0,
		asset_gather_step_1,
		asset_gather_step_2,
		asset_gather_step_3,
	}
	// Earlier-stage file-read gather: one system per partition, disjoint by source
	// hash, fills the prefetch buffers the Asset_Load step drains. Distinct write
	// masks let the DAG schedule the copies concurrently; the stage barrier orders
	// them before Render_Upload.
	for i in 0 ..< GATHER_PARTITIONS {
		append(&registrations, Core.System_Registration {
			name    = gather_names[i],
			execute = gather_steps[i],
			info    = Core.System_Info {
				stage      = .Render_Extract,
				write_mask = Core.access_mask_from_bit(GATHER_ACCESS_BASE + u32(i)),
				flags      = {.GPU},
			},
		})
	}
	append(&registrations, Core.System_Registration {
		name    = "BF_GPU.Render_Upload.Scene",
		execute = render_upload_scene_step,
		info    = Core.System_Info{
			stage      = .Render_Upload,
			write_mask = Core.access_mask_from_bit(UPLOAD_ACCESS_SCENE),
			flags      = {.GPU},
		},
	})
	append(&registrations, Core.System_Registration {
		name    = "BF_GPU.Render_Upload.Frame",
		execute = render_upload_frame_step,
		info    = Core.System_Info{
			stage      = .Render_Upload,
			read_mask  = Core.access_mask_from_bit(UPLOAD_ACCESS_SCENE),
			write_mask = Core.access_mask_from_bit(UPLOAD_ACCESS_FRAME),
			flags      = {.GPU},
		},
	})
	append(&registrations, Core.System_Registration {
		name    = "BF_GPU.Asset_Load",
		execute = asset_load_step,
		info    = Core.System_Info{
			stage     = .Render_Upload,
			read_mask = upload_loader_read,
			flags     = {.GPU},
		},
	})
	append(&registrations, Core.System_Registration {
		name    = "BF_GPU.Render_Submit",
		execute = render_submit_step,
		info    = Core.System_Info{stage = .Render_Submit, flags = {.GPU}},
	})
	append(&registrations, Core.System_Registration {
		name    = "BF_GPU.FramePresent",
		execute = frame_present_step,
		info    = Core.System_Info{stage = .PostRender, flags = {.GPU}},
	})

	ok := true
	for registration in registrations {
		if !api.add_system(ctx, registration) {
			log.warnf("[BF_GPU] failed to register %s system", registration.name)
			ok = false
		}
	}
	return ok
}

//* Settings accessor for the editor / project-settings panel.

renderer_get_settings :: proc() -> ^GPU_Runtime_Settings {
	return &MODULE_STATE_VALUE.settings
}

renderer_apply_settings :: proc(settings: GPU_Runtime_Settings) {
	// MeshShaders cannot be flipped at runtime (meshlet pipeline objects either
	// exist or don't); the editor must trigger a renderer_recreate().
	was_mesh := MODULE_STATE_VALUE.settings.mesh_shaders
	// Async compute culling owns per-slot compute pools fixed at device creation.
	was_async := MODULE_STATE_VALUE.settings.async_compute_cull
	// The MSAA sample count is rebuilt live at the next upload stage.
	was_aa_samples := anti_aliasing_samples(MODULE_STATE_VALUE.settings.post.aa)

	sanitized := sanitize_gpu_settings(settings)
	if env := os.get_env_alloc("BF_GPU_DEPTH_PREPASS", context.temp_allocator); len(env) > 0 {
		sanitized.depth_prepass = !(env == "0" || env == "off" || env == "false")
	}
	if env := os.get_env_alloc("BF_GPU_SHADOW_CACHE", context.temp_allocator); len(env) > 0 {
		sanitized.static_shadow_cache = !(env == "0" || env == "off" || env == "false")
	}
	if env := os.get_env_alloc("BF_GPU_SPECULAR_AA", context.temp_allocator); len(env) > 0 {
		sanitized.specular_antialiasing = !(env == "0" || env == "off" || env == "false")
	}
	if env := os.get_env_alloc("BF_GPU_PARTICLES", context.temp_allocator); len(env) > 0 {
		sanitized.particles_enabled = !(env == "0" || env == "off" || env == "false")
	}
	if env := os.get_env_alloc("BF_GPU_PARTICLE_BUDGET", context.temp_allocator); len(env) > 0 {
		if value, ok := strconv.parse_uint(env); ok {
			sanitized.particle_budget = particle_budget_sanitize(u32(value))
		}
	}
	sanitized = renderer_a_b_overrides(sanitized)

	MODULE_STATE_VALUE.settings = sanitized
	// Activation feeds the project settings in before the renderer exists, so
	// skip the restart warnings on that first call: nothing has been built yet
	// for the change to invalidate.
	if !MODULE_STATE_VALUE.initialized do return
	if was_mesh != settings.mesh_shaders {
		log.warnf(
			"[BF_GPU] MeshShaders changed (%v -> %v); restart renderer to take effect",
			was_mesh,
			settings.mesh_shaders,
		)
	}
	if was_async != sanitized.async_compute_cull {
		log.warnf(
			"[BF_GPU] async_compute_cull changed (%v -> %v); restart renderer to take effect",
			was_async,
			sanitized.async_compute_cull,
		)
	}
	if anti_aliasing_samples(sanitized.post.aa) != was_aa_samples {
		// The sample count is rebuilt at the start of the next upload stage.
		MODULE_STATE_VALUE.aa_switch_pending = true
	}
}

renderer_set_viewport :: proc(w, h: f32) {
	s := &MODULE_STATE_VALUE
	s.viewport_w = max(w, 1.0)
	s.viewport_h = max(h, 1.0)
}

//* Internal helpers.

@(private = "file")
CORE_SERVICE_REGISTRY_PTR: ^Core.Service_Registry
CORE_LIB_CTX_PTR:          ^Core.Lib_Context

core_service_registry :: proc() -> ^Core.Service_Registry {
	return CORE_SERVICE_REGISTRY_PTR
}

renderer_set_lib_context :: proc(reg: ^Core.Service_Registry, ctx: ^Core.Lib_Context) {
	CORE_SERVICE_REGISTRY_PTR = reg
	CORE_LIB_CTX_PTR = ctx
}
