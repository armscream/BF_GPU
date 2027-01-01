// Public renderer module surface. GPU work goes through GPU_Backend; this file
// never imports Vulkan directly.

package BF_GPU  

import "base:runtime"
import "core:fmt"
import "core:log"
import "core:os"
import "core:strconv"
import "core:sync"
import "core:time"
import "../../Core"
import mth "../../Core/BF_Math"
import ECS "../BF_ECS"
import formats "../../Shared/Asset_Formats"

// Process-lifetime cache of the BF_GPU_* tuning environment variables. Reading
// them every frame performed dozens of OS environment lookups/allocations; smoke
// runs set them before launching the process, so one parse at init is enough.
Weather_Env_Cache :: struct {
	loaded: bool,
	// Atmosphere overrides.
	has_time_of_day:  bool,
	time_of_day:      f32,
	has_sky_mode:     bool,
	sky_mode:         u32,
	has_day_seed:     bool,
	day_seed:         u64,
	has_sun_azimuth:  bool,
	sun_azimuth:      f32,
	has_sun_intensity: bool,
	sun_intensity:    f32,
	has_mie:          bool,
	mie:              f32,
	has_haze:         bool,
	haze:             f32,
	has_ozone:        bool,
	ozone:            f32,
	has_rayleigh:     bool,
	rayleigh:         f32,
	// Climate overrides.
	has_biome:         bool,
	biome:             u32,
	has_season:        bool,
	season:            u32,
	has_temp_offset:   bool,
	temp_offset_c:     f32,
	has_precip_bias:   bool,
	precip_bias:       f32,
	has_humidity_bias: bool,
	humidity_bias:     f32,
	has_wind_bias:     bool,
	wind_bias:         f32,
	has_dust_bias:     bool,
	dust_bias:         f32,
	// Direct weather driver overrides.
	weather: Core.Weather_Overrides,
	// Lightning and surface cover overrides.
	has_lightning:      bool,
	lightning:          f32,
	has_lightning_seed: bool,
	lightning_seed:     u32,
	has_snow_cover:     bool,
	snow_cover:         f32,
	has_wetness:        bool,
	wetness:            f32,
	has_dust_cover:     bool,
	dust_cover:         f32,
	has_puddles:        bool,
	puddles:            f32,
}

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
	cameras: [dynamic]ECS.Entity,
	lights:      [dynamic]ECS.Entity,
	particles:   [dynamic]ECS.Entity,
	// Entity created by renderer_ensure_fallback_camera. While it is the only
	// camera, it is re-framed from scene bounds so a loaded map is visible from
	// above instead of the fixed origin-relative default.
	fallback_camera:     ECS.Entity,
	has_fallback_camera: bool,
	stats:       Extraction_Stats,
	// Extraction staging shared by the Plan / Stripe / Merge DAG systems. The
	// plan and staging arrays persist so a steady frame does not reallocate.
	extract_plan:      Extraction_Plan,
	extract_active:    bool,
	extract_begin_ns:  i64,
	extract_plan_ns:   u64,
	extract_stage_ns:  u64,
	settings:    GPU_Runtime_Settings,
	// Per-map art direction pushed by BF_MapDB (or engine defaults).
	atmosphere:      Core.Atmosphere_Settings,
	climate:         Core.Climate_Settings,
	volumetric_fog:  Core.Volumetric_Fog_Settings,
	// Transient editor/harness preview (clock scrub and forced day/cover).
	weather_preview: Core.Weather_Preview_Settings,
	weather_env:     Weather_Env_Cache,
	// Authoritative climate after env overrides for this frame's sun arc.
	weather_climate: Core.Climate_Settings,
	// Inputs of the last resolved day sample so steady frames skip re-rolling.
	weather_inputs_atmo:    Core.Atmosphere_Settings,
	weather_inputs_climate: Core.Climate_Settings,
	weather_inputs_preview_ov:  Core.Weather_Overrides,
	weather_inputs_preview_has: bool,
	weather_inputs_valid:   bool,
	weather_sync_frame:     u64,
	weather_sync_valid:     bool,
	// Per-frame day weather derived from atmosphere.day_seed inside the map
	// climate, plus the effective atmosphere the sky, terrain and rigs evaluate.
	weather:             Core.Day_Weather,
	// Accumulated surface wetness/snow cover driven by the current day weather.
	weather_surface:       Core.Weather_Surface_State,
	weather_surface_valid: bool,
	// Ground-hugging drift layer and squall front derived from the day weather
	// and the live snow cover.
	weather_drift:     Core.Weather_Drift,
	weather_lightning: Core.Weather_Lightning,
	effective_atmosphere: Core.Atmosphere_Settings,
	// Resolved per-frame key light (ambient-scaled, matching the frame context)
	// and procedural-sky ambient, shared by terrain/shadows/shading.
	resolved_sun_dir:   [3]f32,
	resolved_sun_color: [3]f32,
	sky_ambient_color:  [3]f32,
	procedural_sky:     bool,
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
	// preview_active is owned by the render thread's extract step; service
	// callers publish the request through preview_requested/preview_request_active
	// so the UI never mutates extraction state while it is being read.
	preview_active:           bool,
	preview_request_lock:     sync.Mutex,
	preview_requested:        bool,
	preview_request_active:   bool,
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
	pending_destroys: Asset_Sync_Pending,
	asset_db:        ^Core.Asset_DB,
	asset_root:      string,
	asset_loader:    Asset_Loader,
	scene_bounds_min: mth.Vec3,
	scene_bounds_max: mth.Vec3,
	scene_bounds_valid: bool,
	// Consecutive submit frames skipped while the initial asset queue drains.
	bootstrap_skips: u32,
	// True when this frame's submit step did not record/present GPU work
	// (occluded, bootstrapping, a busy swapchain, or a failed record). The
	// present step then carries the last real frame into the fps ring instead
	// of timing a near-empty frame, which otherwise spikes fps into the
	// thousands.
	frame_skipped: bool,
	// Count of frames that actually reached present. The window title samples
	// this instead of pump iterations so skipped/occluded frames cannot inflate
	// the displayed FPS.
	presented_frames: u64,
	// Local fog volumes extracted from ECS authored `fog_volume` components.
	fog_volume_buffer:   Vulkan_Buffer,
	fog_volume_handle:   Gpu_Buffer_Handle,
	fog_volume_addr:     u64,
	fog_volume_count:    u32,
	fog_volume_cache:         [FOG_VOLUME_MAX]Fog_Volume_GPU,
	fog_volume_last_uploaded: [FOG_VOLUME_MAX]Fog_Volume_GPU,
	fog_volume_cached_n:      u32,
	fog_volume_uploaded:      bool,
	// Weather shelter AABBs extracted from fog volumes flagged block_weather.
	weather_shelter_buffer:        Vulkan_Buffer,
	weather_shelter_handle:        Gpu_Buffer_Handle,
	weather_shelter_addr:          u64,
	weather_shelter_count:         u32,
	weather_shelter_cache:         [WEATHER_SHELTER_MAX + 1]Weather_Shelter_GPU,
	weather_shelter_last_uploaded: [WEATHER_SHELTER_MAX + 1]Weather_Shelter_GPU,
	weather_shelter_cached_n:      u32,
	weather_shelter_uploaded:      bool,
	// Set by the scene-mirror node; the frame-mirror node skips its work when
	// the GPU scene update failed this frame.
	upload_scene_ok: bool,
	// Asset-loader node wall time, read by the submit probe.
	asset_step_ms: f64,
	// Wall-clock frame timing for temporal post effects. Kept separate from the
	// fixed 60 Hz particle clock so captures stay deterministic.
	last_upload_tick:  time.Tick,
	have_upload_tick:  bool,
	frame_dt:          f32,
	frame_time:        f32,
}

Renderer_Runtime_State :: struct {
	module:            Module_State,
	vulkan:            Vulkan_Context,
	diagnostics:       Renderer_Diagnostics,
	diagnostics_mutex: sync.Recursive_Mutex,
}
@(private)
BF_GPU_STATE: Renderer_Runtime_State

// All GPU calls go through this interface; the Vulkan backend implements it.

GPU_Backend :: struct {
	name:                string,
	compile_shader:      proc(path, stage: cstring) -> rawptr,
	create_pipeline:     proc(shader: rawptr, descriptor: rawptr) -> rawptr,
	create_buffer:       proc(kind: Gpu_Buffer_Kind, size: u64, stride: u32) -> Gpu_Buffer_Handle,
	get_device_address:  proc(handle: Gpu_Buffer_Handle) -> u64,
	// Returns the handle's byte offset inside its arena backing buffer, or max(u64)
	// when the handle is not arena-routed (not bindable as arena index data).
	get_arena_offset:    proc(handle: Gpu_Buffer_Handle) -> u64,
	upload_buffer:       proc(handle: Gpu_Buffer_Handle, data: rawptr, size: u64) -> bool,
	// Staging copy + one-shot submit (no host wait unless both rings saturate).
	upload_buffer_immediate: proc(handle: Gpu_Buffer_Handle, data: rawptr, size: u64) -> bool,
	upload_image:          proc(handle: Gpu_Image_Handle, data: rawptr, size: u64, mip_count: u32) -> bool,
	// Bracket a run of uploads into one command buffer + submit; nil means one submit per payload.
	begin_upload_batch:    proc() -> bool,
	flush_upload_batch:    proc() -> bool,
	record_frame:        proc(gpu: ^GPU_Scene, ctx: ^Frame_Context_State) -> bool,
	destroy_buffer:      proc(handle: Gpu_Buffer_Handle),
	destroy_pipeline:    proc(p: rawptr),
	destroy_shader:      proc(s: rawptr),
	// Handles are backend-defined; consumers never see VkImage.
	create_image:        proc(desc: Image_Description) -> Gpu_Image_Handle,
	// Sparse-resident variant of create_image; nil/invalid falls back to create_image.
	create_sparse_image: proc(desc: Image_Description) -> Gpu_Image_Handle,
	create_image_view:   proc(desc: Image_View_Description) -> Gpu_Image_View_Handle,
	create_sampler:      proc(desc: Sampler_Description) -> Gpu_Sampler_Handle,
	destroy_image:       proc(handle: Gpu_Image_Handle),
	destroy_image_view:  proc(handle: Gpu_Image_View_Handle),
	destroy_sampler:     proc(handle: Gpu_Sampler_Handle),
	// Asset buffers need different usage bits than the frame-level persistent pools.
	create_asset_buffer:  proc(usage: Gpu_Buffer_Usage, size: u64, stride: u32) -> Gpu_Buffer_Handle,
	// Retires backend-queued destructions with tag <= up_to. Safe when the queue is empty.
	flush_deferred_destructions: proc(up_to: u64),
	// Latest graphics timeline value the GPU has signalled; a frame index would
	// free entries still in flight.
	completed_timeline: proc() -> u64,
	// Last submitted and last completed graphics / compute timeline values.
	// Deferred frees release once both completed values pass the submitted tags.
	timeline_snapshot: proc() -> (submitted_graphics: u64, submitted_compute: u64, completed_graphics: u64, completed_compute: u64),
	// Most recent backend failure, or "" on success.
	last_error: proc() -> string,
}

register_gpu_backend :: proc(backend: ^GPU_Backend) {
	if backend == nil do return
	BF_GPU_STATE.module.backend = backend
	log.infof("[BF_GPU] GPU backend registered: %s", backend.name)
}

unregister_gpu_backend :: proc() {
	BF_GPU_STATE.module.backend = nil
}

// post_settings_apply_a_b_overrides applies the explicit BF_GPU_BLOOM /
// BF_GPU_AO_MODE A/B hooks. Shared by the initial settings path and the map
// post overlay so a map document cannot mask a probe override.
post_settings_apply_a_b_overrides :: proc(post: Post_Settings) -> Post_Settings {
	out := post
	if env := os.get_env_alloc("BF_GPU_BLOOM", context.temp_allocator); len(env) > 0 {
		out.bloom = !(env == "0" || env == "off" || env == "false")
	}
	if env := os.get_env_alloc("BF_GPU_AO_MODE", context.temp_allocator); len(env) > 0 {
		switch {
		case env == "0" || env == "off" || env == "false": out.ao_mode = .Off
		case env == "ssao" || env == "SSAO":            out.ao_mode = .SSAO
		case env == "gtao" || env == "GTAO":            out.ao_mode = .GTAO
		case env == "cortao" || env == "CORTAO":        out.ao_mode = .Cortao
		case env == "rtao" || env == "RTAO":            out.ao_mode = .RTAO
		}
	}
	return out
}

// Applies BF_GPU_* raster env overrides on top of the sanitized settings.
@(private)
renderer_a_b_overrides :: proc(settings: GPU_Runtime_Settings) -> GPU_Runtime_Settings {
	out := settings
	if env := os.get_env_alloc("BF_GPU_DEPTH_PREPASS", context.temp_allocator); len(env) > 0 {
		out.depth_prepass = !(env == "0" || env == "off" || env == "false")
	}
	if env := os.get_env_alloc("BF_GPU_SUN_CONTACT_SHADOWS", context.temp_allocator); len(env) > 0 {
		out.sun_contact_shadows = !(env == "0" || env == "off" || env == "false")
	}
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
	if env := os.get_env_alloc("BF_GPU_AA", context.temp_allocator); len(env) > 0 {
		off := env == "0" || env == "off" || env == "false"
		out.post.aa = off ? .Off : .Fxaa
	}
	out.post = post_settings_apply_a_b_overrides(out.post)
	return out
}

// Recomputes the effective terrain view distance from the authored chunk count
// and the resolved preset fraction. `terrain_view_chunk_edge` is metres per
// world chunk; when a legacy project has no chunk edge the authored metre value
// is used unchanged.
@(private)
apply_terrain_view_fraction :: proc(
	s: ^GPU_Runtime_Settings,
	preset: Core.Quality_Preset,
	low_tier := false,
) {
	fraction := Core.terrain_view_distance_fraction(preset)
	if fraction <= 0 do fraction = 1.0
	if low_tier {
		low_fraction := Core.terrain_view_distance_fraction(.Low)
		if low_fraction > 0 do fraction = min(fraction, low_fraction)
	}
	if s.terrain_view_distance_chunks > 0 && s.terrain_view_chunk_edge > 0 {
		s.terrain_view_distance = s.terrain_view_distance_chunks * fraction * s.terrain_view_chunk_edge
	} else if s.terrain_view_distance > 0 {
		s.terrain_view_distance *= fraction
	}
}

// Caps the expensive knobs on a low-tier device even when an explicit preset
// was authored or selected. Preset labels stay as requested (diagnostics/UI).
@(private)
apply_low_tier_caps :: proc(s: ^GPU_Runtime_Settings) {
	if s == nil do return
	s.render_scale = min(render_scale_sanitize(s.render_scale), LOW_TIER_RENDER_SCALE_MAX)
	s.shadow_pcf_taps = min(s.shadow_pcf_taps, LOW_TIER_SHADOW_TAPS_MAX)
	s.depth_prepass = false
	s.sun_contact_shadows = false
	if s.terrain_quality != u8(Core.Terrain_Quality.Off) {
		s.terrain_quality = u8(Core.Terrain_Quality.Low)
	}
	s.terrain_lod_bias = min(s.terrain_lod_bias, LOW_TIER_TERRAIN_LOD_BIAS)
}

// Runtime-side companion to the preset caps: also clamps terrain distance from
// the authored chunk count without compounding a previous fraction.
@(private)
apply_low_tier_settings_budget :: proc(s: ^GPU_Runtime_Settings) {
	if s == nil || !gpu_low_tier() do return
	apply_low_tier_caps(s)
	if s.terrain_view_distance_chunks > 0 && s.terrain_view_chunk_edge > 0 {
		fraction := Core.terrain_view_distance_fraction(.Low)
		if fraction > 0 {
			budget := s.terrain_view_distance_chunks * fraction * s.terrain_view_chunk_edge
			if s.terrain_view_distance <= 0 || s.terrain_view_distance > budget {
				s.terrain_view_distance = budget
			}
		}
	}
	if s.terrain_view_distance > 0 &&
	   (s.shadow_max_distance <= 0 || s.shadow_max_distance > s.terrain_view_distance) {
		s.shadow_max_distance = s.terrain_view_distance
	}
}

// Applies the requested quality preset to runtime settings. Shared by the
// startup auto-resolution and the live Graphics_Settings setter.
apply_quality_preset_values :: proc(s: ^GPU_Runtime_Settings, preset: Core.Quality_Preset, low_tier: bool) {
	if s == nil do return
	resolved := preset
	if resolved == .Auto {
		resolved = low_tier ? .Low : .Custom
	}
	s.quality_preset = preset
	s.quality_preset_resolved = resolved

	// Recompute from the authored chunks every time so switching tiers never
	// compounds a previous fraction.
	if s.terrain_view_distance_chunks > 0 && s.terrain_view_chunk_edge > 0 {
		s.terrain_view_distance = s.terrain_view_distance_chunks * s.terrain_view_chunk_edge
	}
	apply_terrain_view_fraction(s, resolved, low_tier)

	switch resolved {
	case .Low:
		// 0.75 keeps the sky/terrain horizon readable after the upscale; 0.5 made
		// the half-res sky and terrain edges visibly blurred on the low-tier iGPU.
		s.render_scale = 0.75
		s.shadow_pcf_taps = 1
		s.depth_prepass = false
		s.terrain_quality = u8(Core.Terrain_Quality.Low)
		s.terrain_lod_bias = -2
		s.post.aa = .Fxaa
		// AO is the most expensive post pass on shared-memory iGPUs; keep it off
		// by default on the low tier. The Off option stays selectable in the UI.
		s.post.ao_mode = .Off
		s.post.gtao_slices = min(s.post.gtao_slices, GTAO_LOW_TIER_SLICES)
		s.post.gtao_steps = min(s.post.gtao_steps, GTAO_LOW_TIER_STEPS)
	case .Medium:
		// Medium keeps native resolution and ships with the FXAA sharpening pass
		// so it stays distinct from Low's 0.75 render scale.
		s.render_scale = 1.0
		s.shadow_pcf_taps = 4
		s.depth_prepass = false
		s.terrain_quality = u8(Core.Terrain_Quality.Medium)
		s.terrain_lod_bias = -1
		if s.post.aa == .SmaaDepth do s.post.aa = .Smaa
	case .High:
		s.render_scale = 1.0
		s.shadow_pcf_taps = 4
		s.terrain_quality = u8(Core.Terrain_Quality.High)
		s.terrain_lod_bias = 0
	case .Epic:
		s.render_scale = 1.0
		s.shadow_pcf_taps = 9
		s.terrain_quality = u8(Core.Terrain_Quality.Custom)
		s.terrain_lod_bias = 0
	case .Auto, .Custom:
	}
	if low_tier do apply_low_tier_caps(s)
	s.post = post_settings_for_profile(s.post)
	if s.terrain_view_distance > 0 &&
	   (s.shadow_max_distance <= 0 || s.shadow_max_distance > s.terrain_view_distance) {
		s.shadow_max_distance = s.terrain_view_distance
	}
}

// Applies the requested quality preset once the device profile is known.
// Called from vulkan_init before device resources/post targets are created, so
// every subsystem sees the resolved values.
apply_auto_quality_preset :: proc() {
	profile := BF_GPU_STATE.vulkan.profile
	low := gpu_low_tier()
	s := &BF_GPU_STATE.module.settings
	preset := s.quality_preset
	if env := os.get_env_alloc("BF_GPU_PRESET", context.temp_allocator); len(env) > 0 {
		preset = Core.quality_preset_from_string(string(env))
	}
	if preset == .Auto && !low {
		// Discrete GPUs preserve the authored project values; record the resolved
		// tier for diagnostics and the options UI.
		s.quality_preset = .Auto
		s.quality_preset_resolved = .Custom
		if s.terrain_view_distance_chunks > 0 && s.terrain_view_chunk_edge > 0 {
			s.terrain_view_distance = s.terrain_view_distance_chunks * s.terrain_view_chunk_edge
		}
	} else {
		apply_quality_preset_values(s, preset, low)
	}
	// Explicit per-knob BF_GPU_* overrides still win for A/B runs.
	s^ = renderer_a_b_overrides(s^)
	log.infof(
		"[BF_GPU] quality preset resolved: requested=%v resolved=%v lowTier=%v renderScale=%.2f aa=%v shadowTaps=%d terrainDist=%.0f (%.1f chunks) lodBias=%.0f",
		s.quality_preset, s.quality_preset_resolved, low, s.render_scale, s.post.aa,
		s.shadow_pcf_taps, s.terrain_view_distance,
		s.terrain_view_chunk_edge > 0 ? s.terrain_view_distance / s.terrain_view_chunk_edge : 0.0,
		s.terrain_lod_bias,
	)
}

// Clamps quality knobs to supported domains so hand-edited settings cannot
// push render targets to a degenerate size or a PCF kernel the shader lacks.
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
	if !(out.ambient_light >= 0.0 && out.ambient_light <= 8.0) do out.ambient_light = 1.0
	if out.frame_rate_limit > 1000 do out.frame_rate_limit = 1000
	if out.lod_count == 0 do out.lod_count = DEFAULT_GPU_LOD_COUNT
	return out
}


renderer_init :: proc(settings: GPU_Runtime_Settings, allocator := context.allocator) -> bool {
	s := &BF_GPU_STATE.module

	if s.initialized {
		log.warn("[BF_GPU] renderer_init called twice; ignoring")
		return true
	}

	// Diagnostics rings must exist before any subsystem reads BF_GPU_STATE.diagnostics.
	renderer_diagnostics_init()

	s.allocator = allocator
	s.atmosphere = Core.atmosphere_settings_default()
	s.climate = Core.climate_settings_default()
	s.volumetric_fog = Core.volumetric_fog_settings_default()
	s.weather_preview = Core.weather_preview_default()
	renderer_weather_env_load(&s.weather_env)
	s.weather_climate = s.climate
	s.weather = Core.weather_day_sample(s.atmosphere, s.climate)
	s.effective_atmosphere = Core.atmosphere_apply_weather(s.atmosphere, s.weather)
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
	if env := os.get_env_alloc("BF_GPU_SHADOW_CULL", context.temp_allocator); len(env) > 0 {
		shadow_cull_back_enabled = !(env == "0" || env == "off" || env == "false")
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

	// Extraction becomes a no-op when BF_ECS is unavailable.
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

	// Async compute culling must be decided before device creation: the flag
	// selects per-slot compute pools and buffer sharing families. Enabled by
	// default; opt out via async_compute_cull or BF_GPU_ASYNC_COMPUTE=0.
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

	// Reflect the profile's effective async-compute decision in runtime settings.
	s.settings.async_compute_cull = vulkan_async_compute_active()

	// Hi-Z pyramid is built by vulkan_init; BF_GPU_HIZ=0/off disables occlusion.
	hiz_enabled := vulkan_hiz_initialized()
	if env := os.get_env_alloc("BF_GPU_HIZ", context.temp_allocator); len(env) > 0 {
		hiz_enabled = !(env == "0" || env == "off" || env == "false")
	}
	s.settings.hiz_occlusion = hiz_enabled

	// BF_GPU_LIGHT_TILES=0 disables tile culling and fragment tile lookups.
	s.light_tiles = true
	if env := os.get_env_alloc("BF_GPU_LIGHT_TILES", context.temp_allocator); len(env) > 0 {
		s.light_tiles = !(env == "0" || env == "off" || env == "false")
	}

	// BF_GPU_BINDLESS_AB=1 uses neutral material constants to attribute bindless cost.
	s.bindless_ab_bypass = false
	if env := os.get_env_alloc("BF_GPU_BINDLESS_AB", context.temp_allocator); len(env) > 0 {
		s.bindless_ab_bypass = !(env == "0" || env == "off" || env == "false")
	}

	// Per-stage trace for frame-stall debugging; cached flag checked by DAG hooks.
	s.stage_trace = os.get_env_alloc("BF_GPU_STAGE_TRACE", context.temp_allocator) != ""
	RENDERER_STAGE_TRACE = s.stage_trace

	if vulkan_async_compute_active() {
		log.info("[BF_GPU] async compute culling ON (upload + culling submit on the compute queue)")
	} else if s.settings.async_compute_cull {
		log.infof(
			"[BF_GPU] async compute culling REQUESTED but unavailable (dedicated compute family=%v); culling records on graphics",
			BF_GPU_STATE.vulkan.dedicated_compute_queue_available,
		)
	} else {
		log.infof(
			"[BF_GPU] async compute culling OFF (dedicated compute family=%v); culling records on graphics",
			BF_GPU_STATE.vulkan.dedicated_compute_queue_available,
		)
	}

	// Failure is non-fatal: shading falls back to an analytic sky.
	s.environment = Environment_GPU{bindless = INVALID_INDEX}
	if s.backend == nil || !gpu_environment_create(s.backend, &s.environment) {
		log.warn("[BF_GPU] environment cubemap unavailable; using analytic sky")
		s.environment.bindless = INVALID_INDEX
	}
	s.frame_ctx.frame_ctx.active_environment_index = s.environment.bindless

	// GPU culling is default (the only path with Hi-Z depth culling).
	// BF_GPU_CPU_VISIBILITY=1 forces the frustum-only bridge; it is chosen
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

	// refresh_frame_addresses() copies buffer device addresses into the
	// FrameGlobalContext mirror for the culling shaders.

	// Wire the GPU completion node on BF_DAG; failure only disables the gate.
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

	// Extensions registered before renderer activation now receive their host
	// vtable and may create pipelines/targets. Meshlet pipeline creation is
	// deferred until after this so BF_GPU_Mesh can register its descriptor.
	_ = extension_host_notify_renderer_ready()
	if s.settings.mesh_shaders && !vulkan_meshlet_initialized() {
		_ = vulkan_meshlet_init()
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
	s := &BF_GPU_STATE.module
	if !s.initialized {
		// A failed renderer_init can leave a partially initialized Vulkan backend.
		if BF_GPU_STATE.vulkan.device != nil || BF_GPU_STATE.vulkan.instance != nil {
			vulkan_shutdown(&s.frame_ctx)
		}
		return
	}

	// The clipmap builders run on their own threads and execute module code; join
	// them before the module (and its worker entry point) is unloaded.
	terrain_mesh_stop_background_builds()

	gpu_completion_teardown()
	readback_shutdown()
	extension_host_shutdown()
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

	// Full backend teardown persists the pipeline cache before device destruction.
	// preview_render_shutdown runs inside vulkan_shutdown.
	vulkan_shutdown(&s.frame_ctx)
	frame_context_destroy(&s.frame_ctx)
	// Tear down last so final-frame dumps still see live data.
	renderer_diagnostics_shutdown()
	s^ = {}
	log.info("[BF_GPU] renderer shutdown")
}

// The GPU completion node is released by the backend's non-blocking timeline poll.

// Re-attaches the completion wait at frame begin; package-visible for tests.
gpu_completion_pre_frame_hook :: proc(runtime_raw: rawptr, user_data: rawptr) {
	_ = runtime_raw
	// First point where UI and renderer pipelines are both ready; reveal the window.
	window_show_once()
	state := cast(^Module_State)user_data
	if state == nil || state.scheduler == nil do return
	if state.gpu_complete == Core.EXTERNAL_NODE_HANDLE_INVALID do return

	// The gate is an optimisation; leave FramePresent ungated until completion is signalled.
	state.gpu_completion_armed = true
}

// False means BF_DAG is unavailable; the GPU gate becomes a no-op. Package-visible for tests.
gpu_completion_setup :: proc() -> bool {
	s := &BF_GPU_STATE.module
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

// Removes the node + pre-frame hook. Package-visible for tests.
gpu_completion_teardown :: proc() {
	s := &BF_GPU_STATE.module
	if s.scheduler == nil do return
	if s.gpu_complete != Core.EXTERNAL_NODE_HANDLE_INVALID &&
	   s.scheduler.external_destroy != nil {
		s.scheduler.external_destroy(s.scheduler, s.gpu_complete)
	}
	s.gpu_complete = Core.EXTERNAL_NODE_HANDLE_INVALID
}

// Signals then resets the node so the next pre-frame hook can re-arm; a leftover
// waiter would block the new frame's DAG node. Package-visible for tests.
gpu_completion_signal :: proc() {
	s := &BF_GPU_STATE.module
	if s.scheduler == nil do return
	if s.gpu_complete == Core.EXTERNAL_NODE_HANDLE_INVALID do return

	if s.scheduler.external_signal != nil {
		s.scheduler.external_signal(s.scheduler, s.gpu_complete)
	}
	if s.scheduler.external_reset != nil {
		s.scheduler.external_reset(s.scheduler, s.gpu_complete)
	}
}



// Renderer-owned camera registry; extraction never guesses the active camera.
// A registered entity renders only while it carries a Camera component.

renderer_register_camera :: proc(entity: ECS.Entity) -> bool {
	s := &BF_GPU_STATE.module
	if !s.initialized || entity == ECS.ENTITY_INVALID do return false
	for existing in s.cameras {
		if existing == entity do return true
	}
	append(&s.cameras, entity)
	return true
}

renderer_unregister_camera :: proc(entity: ECS.Entity) -> bool {
	s := &BF_GPU_STATE.module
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

// Renderer-owned like cameras: extracted from this list, so a fixture needs no Render_Model.
renderer_register_light :: proc(entity: ECS.Entity) -> bool {
	s := &BF_GPU_STATE.module
	if !s.initialized || entity == ECS.ENTITY_INVALID do return false
	for existing in s.lights {
		if existing == entity do return true
	}
	append(&s.lights, entity)
	return true
}

renderer_unregister_light :: proc(entity: ECS.Entity) -> bool {
	s := &BF_GPU_STATE.module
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
	s := &BF_GPU_STATE.module
	if !s.initialized || entity == ECS.ENTITY_INVALID do return false
	for existing in s.particles {
		if existing == entity do return true
	}
	append(&s.particles, entity)
	return true
}

renderer_unregister_particle_emitter :: proc(entity: ECS.Entity) -> bool {
	s := &BF_GPU_STATE.module
	if !s.initialized do return false
	for existing, index in s.particles {
		if existing == entity {
			ordered_remove(&s.particles, index)
			return true
		}
	}
	return false
}

// Registers the entity if needed.
renderer_set_active_camera :: proc(entity: ECS.Entity) -> bool {
	s := &BF_GPU_STATE.module
	if !s.initialized do return false
	if entity == ECS.ENTITY_INVALID {
		s.source.active_camera = ECS.ENTITY_INVALID
		return true
	}
	if !renderer_register_camera(entity) do return false
	s.source.active_camera = entity
	return true
}

// Defaults to the active camera when never set.
renderer_set_main_camera :: proc(entity: ECS.Entity) -> bool {
	s := &BF_GPU_STATE.module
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
	return BF_GPU_STATE.module.scene.active_camera_entity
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

// Prints early/settled scene-bounds snapshots for BF_GPU_DEBUG_BOUNDS.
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

		// Union world-space spatial bounds with model bounds: a skinned entity may
		// carry a point spatial box while its mesh spans the full character.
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

		// The store can land a frame after the CPU mirror; fall back to source asset id.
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
			// Skinned payloads keep the skeleton in source units, so the transformed
			// AABB can be far smaller than the rendered character. Include the model
			// extent at the instance origin; static models trust the world transform.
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
		renderer_frame_fallback_camera(s)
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
	BF_GPU_STATE.module.source.scope = scope
}

// renderer_set_preview_mode makes extraction skip every MapDB entity so an
// editor tool can publish a map-free preview. Cameras, lights and the post chain
// still run, so the overlays composite exactly as they do over a level.
// Toggling the mode drops the extraction chunk cache: preview frames emit no
// chunks, so the cached versions and previous chunk lists must not be replayed
// when the level view returns.
renderer_set_preview_mode :: proc(active: bool) {
	s := &BF_GPU_STATE.module
	if !s.initialized {
		s.preview_active = active
		return
	}
	sync.mutex_lock(&s.preview_request_lock)
	defer sync.mutex_unlock(&s.preview_request_lock)
	if s.preview_requested {
		if s.preview_request_active == active do return
	} else if s.preview_active == active {
		return
	}
	s.preview_request_active = active
	s.preview_requested = true
}

// renderer_apply_preview_request consumes a queued preview-mode toggle on the
// render thread before extraction reads the applied flag or its caches.
@(private)
renderer_apply_preview_request :: proc(s: ^Module_State) {
	sync.mutex_lock(&s.preview_request_lock)
	requested := s.preview_requested
	active := s.preview_request_active
	s.preview_requested = false
	sync.mutex_unlock(&s.preview_request_lock)
	if !requested || s.preview_active == active do return
	s.preview_active = active
	if s.initialized {
		extraction_plan_invalidate_cache(&s.extract_plan)
		clear(&s.scene.prev_chunks)
		clear(&s.scene.prev_chunk_instances)
	}
}

renderer_extraction_stats :: proc() -> Extraction_Stats {
	return BF_GPU_STATE.module.stats
}

renderer_render_scene :: proc() -> ^Render_Scene {
	return &BF_GPU_STATE.module.scene
}

renderer_gpu_scene :: proc() -> ^GPU_Scene {
	return &BF_GPU_STATE.module.gpu
}

renderer_resource_store :: proc() -> ^GPU_Resource_Store {
	return &BF_GPU_STATE.module.store
}

// Scene extraction runs as Plan -> Stage -> Merge at .Render_Extract. Stage
// work-steals via parallel_for; Merge applies records in canonical chunk order,
// so slot assignment is deterministic regardless of worker scheduling.
@(private)
RENDERER_STAGE_TRACE: bool

@(private)
renderer_trace :: proc(stage: string) {
	if !RENDERER_STAGE_TRACE do return
	fmt.printfln("[trace] f=%d %s", BF_GPU_STATE.module.frame_ctx.frame_idx, stage)
}

scene_extract_plan_step :: proc(raw_ctx: rawptr) {
	_ = raw_ctx
	s := &BF_GPU_STATE.module
	renderer_trace("extract_plan")
	s.extract_active = false
	if !s.initialized do return
	renderer_apply_preview_request(s)
	if s.world == nil do return

	// A project with no authored camera still needs a view; create the default once.
	renderer_ensure_fallback_camera(s)

	frame_begin_ns := diag_begin_frame()
	// Full-frame CPU timer anchor: frame_present_step reads and clears this so the
	// delta lands on the same ring slot even after frame_context advances.
	BF_GPU_STATE.diagnostics.frames_completion_anchor_ns = frame_begin_ns
	BF_GPU_STATE.diagnostics.frames_completion_frame_id = s.frame_ctx.frame_idx

	s.source.world = s.world
	s.source.store = &s.store
	s.source.cameras = s.cameras[:]
	s.source.lights = s.lights[:]
	s.source.particles = s.particles[:]
	s.source.viewport_w = s.viewport_w
	s.source.viewport_h = s.viewport_h

	// Preview extracts an empty explicit set (no chunk walk).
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
	s := &BF_GPU_STATE.module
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
	s := &BF_GPU_STATE.module
	if !s.initialized || !s.extract_active do return

	renderer_trace("extract_merge")
	merged := extraction_merge(&s.scene, &s.source, &s.extract_plan)
	merged.chunk_walk_ns = s.extract_plan_ns
	merged.entity_extract_ns = s.extract_stage_ns
	s.stats = merged

	renderer_update_scene_bounds(s)

	diag_record_extraction(s.frame_ctx.frame_idx, &s.stats)
	diag_finish_stage(&BF_GPU_STATE.diagnostics.cpu.scene_extract, s.frame_ctx.frame_idx, s.extract_begin_ns)
	s.extract_active = false
}

// Debug builds only; counters are one frame old (sampled from the reused slot).
@(private)
CULL_TRACE_FRAME :: u64(50)

@(private)
CULL_TRACE_PRINTED: bool

// Read as visible/candidates per level: candidates with no visible entries
// means the geometry was dropped.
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

// renderer_ground_height_under_active_camera samples the runtime terrain under
// the active camera. Used to anchor fog and weather drift near the ground.
@(private)
renderer_ground_height_under_active_camera :: proc(s: ^Module_State) -> (height: f32, ok: bool) {
	if s.gpu.frame_active_camera_entity != INVALID_INDEX {
		if dense := sparse_map_dense(&s.gpu.sparse.cameras, s.gpu.frame_active_camera_entity);
		   dense != INVALID_INDEX && int(dense) < len(s.gpu.cameras.data) {
			eye := s.gpu.cameras.data[dense].eye
			return Core.engine_runtime_terrain_height_at(eye.x, eye.z)
		}
	}
	return 0, false
}

@(private)
renderer_env_f32 :: proc(name: string) -> (value: f32, ok: bool) {
	if env := os.get_env_alloc(name, context.temp_allocator); len(env) > 0 {
		if parsed, parsed_ok := strconv.parse_f32(env); parsed_ok do return parsed, true
	}
	return 0, false
}

@(private)
renderer_env_u64 :: proc(name: string) -> (value: u64, ok: bool) {
	if env := os.get_env_alloc(name, context.temp_allocator); len(env) > 0 {
		if parsed, parsed_ok := strconv.parse_u64(env); parsed_ok do return parsed, true
	}
	return 0, false
}

@(private)
renderer_env_uint :: proc(name: string) -> (value: uint, ok: bool) {
	if env := os.get_env_alloc(name, context.temp_allocator); len(env) > 0 {
		if parsed, parsed_ok := strconv.parse_uint(env); parsed_ok do return parsed, true
	}
	return 0, false
}

@(private)
renderer_weather_env_load :: proc(cache: ^Weather_Env_Cache) {
	cache^ = {}
	cache.loaded = true
	if v, ok := renderer_env_f32("BF_GPU_TIME_OF_DAY"); ok {
		cache.has_time_of_day = true; cache.time_of_day = v
	}
	if v, ok := renderer_env_uint("BF_GPU_SKY_MODE"); ok {
		cache.has_sky_mode = true; cache.sky_mode = u32(min(v, uint(2)))
	}
	if v, ok := renderer_env_u64("BF_GPU_DAY_SEED"); ok {
		cache.has_day_seed = true; cache.day_seed = v
	}
	if v, ok := renderer_env_f32("BF_GPU_SUN_AZIMUTH"); ok {
		cache.has_sun_azimuth = true; cache.sun_azimuth = v
	}
	if v, ok := renderer_env_f32("BF_GPU_SUN_INTENSITY"); ok {
		cache.has_sun_intensity = true; cache.sun_intensity = v
	}
	if v, ok := renderer_env_f32("BF_GPU_MIE"); ok {
		cache.has_mie = true; cache.mie = v
	}
	if v, ok := renderer_env_f32("BF_GPU_HAZE"); ok {
		cache.has_haze = true; cache.haze = v
	}
	if v, ok := renderer_env_f32("BF_GPU_OZONE"); ok {
		cache.has_ozone = true; cache.ozone = v
	}
	if v, ok := renderer_env_f32("BF_GPU_RAYLEIGH"); ok {
		cache.has_rayleigh = true; cache.rayleigh = v
	}
	if v, ok := renderer_env_uint("BF_GPU_BIOME"); ok {
		cache.has_biome = true; cache.biome = u32(min(v, uint(Core.CLIMATE_BIOME_COUNT - 1)))
	}
	if v, ok := renderer_env_uint("BF_GPU_SEASON"); ok {
		cache.has_season = true; cache.season = u32(min(v, uint(Core.CLIMATE_SEASON_COUNT - 1)))
	}
	if v, ok := renderer_env_f32("BF_GPU_TEMP_OFFSET"); ok {
		cache.has_temp_offset = true; cache.temp_offset_c = v
	}
	if v, ok := renderer_env_f32("BF_GPU_PRECIP_BIAS"); ok {
		cache.has_precip_bias = true; cache.precip_bias = clamp(v, -1.0, 1.0)
	}
	if v, ok := renderer_env_f32("BF_GPU_HUMIDITY_BIAS"); ok {
		cache.has_humidity_bias = true; cache.humidity_bias = clamp(v, -1.0, 1.0)
	}
	if v, ok := renderer_env_f32("BF_GPU_WIND_BIAS"); ok {
		cache.has_wind_bias = true; cache.wind_bias = clamp(v, -1.0, 1.0)
	}
	if v, ok := renderer_env_f32("BF_GPU_DUST_BIAS"); ok {
		cache.has_dust_bias = true; cache.dust_bias = clamp(v, -1.0, 1.0)
	}
	if v, ok := renderer_env_f32("BF_GPU_WEATHER_OVERCAST"); ok {
		cache.weather.has_overcast = true; cache.weather.overcast = v
	}
	if v, ok := renderer_env_f32("BF_GPU_WEATHER_STORM"); ok {
		cache.weather.has_storm = true; cache.weather.storm = v
	}
	if v, ok := renderer_env_f32("BF_GPU_WEATHER_WIND"); ok {
		cache.weather.has_wind_speed = true; cache.weather.wind_speed = v
	}
	if v, ok := renderer_env_f32("BF_GPU_WEATHER_WIND_DIRECTION"); ok {
		cache.weather.has_wind_direction = true; cache.weather.wind_direction = v
	}
	if v, ok := renderer_env_f32("BF_GPU_WEATHER_DUST"); ok {
		cache.weather.has_dust = true; cache.weather.dust = v
	}
	if v, ok := renderer_env_f32("BF_GPU_WEATHER_HUMIDITY"); ok {
		cache.weather.has_humidity = true; cache.weather.humidity = v
	}
	if v, ok := renderer_env_f32("BF_GPU_WEATHER_PRECIP_INTENSITY"); ok {
		cache.weather.has_precip_intensity = true; cache.weather.precip_intensity = v
	}
	if v, ok := renderer_env_uint("BF_GPU_WEATHER_PRECIP_TYPE"); ok {
		cache.weather.has_precip_type = true
		cache.weather.precip_type = Core.Precip_Type(min(v, uint(Core.Precip_Type.Hail)))
	}
	if v, ok := renderer_env_f32("BF_GPU_WEATHER_LIGHTNING"); ok && v > 0 {
		cache.has_lightning = true; cache.lightning = v
	}
	if v, ok := renderer_env_uint("BF_GPU_WEATHER_LIGHTNING_SEED"); ok {
		cache.has_lightning_seed = true; cache.lightning_seed = u32(v)
	}
	if v, ok := renderer_env_f32("BF_GPU_WEATHER_SNOW_COVER"); ok {
		cache.has_snow_cover = true; cache.snow_cover = v
	}
	if v, ok := renderer_env_f32("BF_GPU_WEATHER_WETNESS"); ok {
		cache.has_wetness = true; cache.wetness = v
	}
	if v, ok := renderer_env_f32("BF_GPU_WEATHER_DUST_COVER"); ok {
		cache.has_dust_cover = true; cache.dust_cover = v
	}
	if v, ok := renderer_env_f32("BF_GPU_WEATHER_PUDDLES"); ok {
		cache.has_puddles = true; cache.puddles = v
	}
}

// renderer_weather_sync folds env overrides and the map's day seed into the
// per-frame effective atmosphere. Runs before GPU scene update so rig wind and
// terrain roots share the same day wind as the sky and fog.
@(private)
renderer_weather_sync :: proc(s: ^Module_State) {
	frame_idx := s.frame_ctx.frame_idx
	if s.weather_sync_valid && s.weather_sync_frame == frame_idx do return
	s.weather_sync_frame = frame_idx
	s.weather_sync_valid = true

	env := &s.weather_env
	atmo := s.atmosphere
	if env.has_time_of_day do atmo.time_of_day = env.time_of_day
	if env.has_sky_mode do atmo.mode = Core.Atmosphere_Mode(env.sky_mode)
	if env.has_day_seed do atmo.day_seed = env.day_seed
	if env.has_sun_azimuth do atmo.sun_azimuth = env.sun_azimuth
	if env.has_sun_intensity do atmo.sun_intensity = env.sun_intensity
	if env.has_mie do atmo.mie = env.mie
	if env.has_haze do atmo.haze = env.haze
	if env.has_ozone do atmo.ozone = env.ozone
	if env.has_rayleigh do atmo.rayleigh = env.rayleigh
	if !vulkan_atmosphere_available() && atmo.mode != .HDRI do atmo.mode = .HDRI
	climate := s.climate
	if env.has_biome do climate.biome = Core.Climate_Biome(env.biome)
	if env.has_season do climate.season = Core.Climate_Season(env.season)
	if env.has_temp_offset do climate.temp_offset_c = env.temp_offset_c
	if env.has_precip_bias do climate.precip_bias = env.precip_bias
	if env.has_humidity_bias do climate.humidity_bias = env.humidity_bias
	if env.has_wind_bias do climate.wind_bias = env.wind_bias
	if env.has_dust_bias do climate.dust_bias = env.dust_bias
	s.weather_climate = climate

	preview_ov, preview_has := Core.weather_preview_overrides(s.weather_preview)
	if s.weather_inputs_valid &&
	   s.weather_inputs_atmo == atmo &&
	   s.weather_inputs_climate == climate &&
	   s.weather_inputs_preview_has == preview_has &&
	   s.weather_inputs_preview_ov == preview_ov {
		return
	}
	s.weather_inputs_atmo = atmo
	s.weather_inputs_climate = climate
	s.weather_inputs_preview_ov = preview_ov
	s.weather_inputs_preview_has = preview_has
	s.weather_inputs_valid = true

	s.weather = Core.weather_day_sample(atmo, climate)
	// Editor/harness preview layer first, then env smoke knobs on top.
	if preview_has {
		Core.weather_apply_overrides(&s.weather, preview_ov)
	}
	Core.weather_apply_overrides(&s.weather, env.weather)
	// Refresh the aerosol tint, haze/mie scales and visibility from the current
	// drivers so forced dust/precipitation days render with consistent optics.
	Core.weather_derive_optics(climate, &s.weather)
	s.effective_atmosphere = Core.atmosphere_apply_weather(atmo, s.weather)
}

// Produces the GPU_Scene mirror from Render_Scene. The frame-context mirror is a
// separate node so the DAG can order it explicitly.
render_upload_scene_step :: proc(raw_ctx: rawptr) {
	_ = raw_ctx
	s := &BF_GPU_STATE.module
	if !s.initialized do return
	renderer_weather_sync(s)

	// Rebuild multisampled targets before the upload stage captures any handle.
	if s.aa_switch_pending {
		s.aa_switch_pending = false
		vulkan_apply_pending_aa_mode()
	}

	renderer_trace("upload")
	extension_host_sync_targets()
	dt := s.frame_dt
	if !(dt > 0.0) do dt = 1.0 / 60.0
	_ = extension_hooks_on_prepare(int(BF_GPU_STATE.vulkan.frame_index), dt, s.frame_time)

	s.gpu.settings = s.settings

	update_begin_ns := diag_begin_frame()
	if !gpu_scene_update(&s.gpu, &s.scene, &s.store) {
		log.warn("[BF_GPU] GPU scene update failed")
		s.upload_scene_ok = false
		diag_finish_stage(&BF_GPU_STATE.diagnostics.cpu.gpu_scene_update, s.frame_ctx.frame_idx, update_begin_ns)
		return
	}
	s.upload_scene_ok = true
	diag_finish_stage(&BF_GPU_STATE.diagnostics.cpu.gpu_scene_update, s.frame_ctx.frame_idx, update_begin_ns)

	// The GPU chunk pass reads the compacted candidate list this frame.
	gpu_scene_refresh_chunk_candidates(&s.gpu)

	// Fold editor-published LOD/cull profiles into model allocations before upload.
	asset_lod_apply(&s.gpu, &s.store)

	// Refresh stale bindless slots when textures uploaded after their materials.
	_ = gpu_scene_refresh_material_textures(&s.gpu, &s.store)
}

// Mirrors GPU_Scene counters/addresses into Frame_Context; reads what
// render_upload_scene_step wrote.
// Scripted A/B control: BF_GPU_TEST_FIXED_DT pins the renderer's weather/sky
// clock to a 60 Hz step so two runs at the same capture frame are comparable.
@(private)
TEST_FIXED_DT_READ: bool
@(private)
TEST_FIXED_DT: bool

@(private)
test_fixed_dt_enabled :: proc() -> bool {
	if !TEST_FIXED_DT_READ {
		TEST_FIXED_DT_READ = true
		TEST_FIXED_DT = len(os.get_env_alloc("BF_GPU_TEST_FIXED_DT", context.temp_allocator)) > 0
	}
	return TEST_FIXED_DT
}

render_upload_frame_step :: proc(raw_ctx: rawptr) {
	s := &BF_GPU_STATE.module
	if !s.initialized do return
	renderer_weather_sync(s)
	if !s.upload_scene_ok do return

	// Default off until the Hi-Z state below proves a matched previous-frame pyramid.
	renderer_set_temporal_cull_valid(false)

	upload_begin_ns := diag_begin_frame()

	// Prefer GPU counters over the CPU frustum mirror when the GPU chain owns culling.
	if !s.gpu.cpu_visibility && vulkan_gpu_culling_stats_available() {
		culling_stats_from_gpu(&s.gpu.frame_culling, vulkan_gpu_culling_stats_latest())
	}

	// A camera cut or projection change makes the previous pyramid an unsound
	// occluder, disabling occlusion for this frame. Split-view panes each render
	// a different camera after this check, so occlusion is disabled while their
	// synthetic cameras are published.
	multi_pane := view_panes_frame_count() > 0
	hiz_camera_valid := !multi_pane
	// On the depth-prepass path the shading cull reads a fresh pyramid, but the
	// *prepass* cull samples the resident previous-frame pyramid and may only do
	// so when the current camera matches the viewpoint that built it.
	temporal_cull_valid := false
	vulkan_hiz_clear_camera_cut_flag()
	if !multi_pane && s.settings.hiz_occlusion && !s.gpu.cpu_visibility && vulkan_hiz_initialized() {
		camera: ^Gpu_Camera = nil
		cam_index := int(s.gpu.frame_active_camera)
		// While frozen, the pyramid is pinned to the culling camera; on unfreeze the
		// live camera mismatches and triggers normal camera-cut invalidation.
		if renderer_get_culling_debug_frozen() {
			if dense := sparse_map_dense(&s.gpu.sparse.cameras, s.gpu.frame_cull_camera_entity); dense != INVALID_INDEX {
				cam_index = int(dense)
			}
		}
		if cam_index >= 0 && cam_index < len(s.gpu.cameras.data) {
			camera = &s.gpu.cameras.data[cam_index]
		}
		if vulkan_traditional_hzb_prepass_available() {
			// The fresh prepass is kept a frustum-only superset so the shade pass
			// can use the EQUAL no-depth early-Z pipeline; temporal prepass culling
			// would omit visible casters from prepass depth. Still snapshot the
			// camera so the non-prepass fallback can compare against it later.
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

	// Snapshot the sorted transparent draw list before asset pools are mutated.
	_ = vulkan_traditional_prepare_transparent()

	// Resident command counts, not instance counts: the culling reset iterates
	// them and the mesh allocation table indexes into them.
	traditional_count := u32(len(s.gpu.indirect_commands))
	meshlet_count     := u32(len(s.gpu.meshlet_indirect_commands))
	command_count     := traditional_count + meshlet_count
	// Forward+ tiles and screen-space LOD follow the internal render extent
	// (swapchain x render_scale), which is what geometry rasterises at.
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

	// Both culling paths author the per-visible-instance meta table: GPU
	// culling writes it in the visibility pass, the CPU bridge fills the host
	// mirror that uploads with the instance list.
	s.frame_ctx.frame_ctx.instance_meta_valid = 1

	// Resolve camera sparse-map indices once per frame so vertex, fragment,
	// culling and post shaders can read the dense index directly.
	{{
		fc := &s.frame_ctx.frame_ctx
		fc.active_camera_dense = sparse_map_dense(&s.gpu.sparse.cameras, s.gpu.frame_active_camera_entity)
		fc.cull_camera_dense = sparse_map_dense(&s.gpu.sparse.cameras, s.gpu.frame_cull_camera_entity)
	}}

	// Time is frame-indexed at 60 Hz so captures are deterministic.
	{
		fc := &s.frame_ctx.frame_ctx
		fc.particle_emitter_count = u32(len(s.gpu.particle_emitters))
		fc.particle_budget        = s.settings.particle_budget
		fc.particle_time          = f32(s.frame_ctx.frame_idx) / 60.0
		fc.particle_dt            = 1.0 / 60.0
	}

	// Wall-clock delta for temporal post effects that should not run in slow
	// motion on high-refresh displays or fast-forward on 30 Hz.
	{
		now := time.tick_now()
		dt := f32(1.0 / 60.0)
		if s.have_upload_tick && !test_fixed_dt_enabled() {
			dt = f32(time.duration_seconds(time.tick_since(s.last_upload_tick)))
			dt = clamp(dt, 1.0 / 1000.0, 0.25)
		}
		s.last_upload_tick = now
		s.have_upload_tick = true
		s.frame_dt = dt
		s.frame_time += dt
	}

	if !hiz_camera_valid {
		fc := &s.frame_ctx.frame_ctx
		fc.enable_chunk_occlusion_culling      = 0
		fc.enable_model_occlusion_culling      = 0
		fc.enable_mesh_occlusion_culling       = 0
		fc.enable_meshlet_occlusion_culling    = 0
		vulkan_hiz_note_camera_cut()
	}

	// On the prepass path the pyramid is rebuilt before culling, so only the
	// stale-pyramid fallback must drop occlusion after a terrain edit.
	if terrain_mesh_edited() && !vulkan_traditional_hzb_prepass_available() {
		hiz_camera_valid = false
		vulkan_hiz_note_camera_cut()
	}

	// Terrain-as-occludee shares the geometry cull's camera-match validity; it
	// picks the tight prepass pyramid when available, else the conservative one.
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

	// Without tile lists, point / spot lighting is disabled; directional still shades.
	// Below the tiny-light threshold the cluster pass is skipped instead and the
	// shaders scan the handful of lights directly (same lit result).
	light_fc := &s.frame_ctx.frame_ctx
	light_path := Light_Culling_Path.Clusters
	if !s.light_tiles || !vulkan_light_culling_initialized() {
		light_fc.enable_forward_plus_point_lights = 0
		light_fc.enable_forward_plus_spot_lights  = 0
		light_fc.forward_plus_full_pool = 0
		light_path = .Off
	} else if s.gpu.frame_point_light_count + s.gpu.frame_spot_light_count == 0 {
		light_fc.forward_plus_full_pool = 0
		light_path = .Off
	} else if vulkan_light_culling_full_pool(
		s.gpu.frame_point_light_count, s.gpu.frame_spot_light_count,
	) {
		light_fc.forward_plus_full_pool = 1
		light_path = .Full_Pool
	} else {
		light_fc.forward_plus_full_pool = 0
	}

	// Light culling counters come from the same array; one frame old.
	s.gpu.frame_light_culling = {}
	if vulkan_gpu_culling_stats_available() {
		s.gpu.frame_light_culling = light_culling_stats_from_gpu(
			vulkan_gpu_culling_stats_latest(),
			s.gpu.frame_point_light_count,
			s.gpu.frame_spot_light_count,
		)
	}
	s.gpu.frame_light_culling.path = light_path

	refresh_frame_addresses(&s.frame_ctx)
	ambient := s.settings.ambient_light
	if !(ambient >= 0.0 && ambient <= 8.0) do ambient = 1.0

	// Per-map Hillaire atmosphere + cloud deck with the day's seeded weather
	// already folded into the effective atmosphere.
	atmo := s.effective_atmosphere
	weather := s.weather
	weather_time := Core.weather_preview_time(s.weather_preview, s.frame_time)
	off_t := weather_time
	_ = off_t
	sky_mode_u := u32(atmo.mode)
	proc_mode := sky_mode_u == u32(Core.Atmosphere_Mode.Procedural)
	// Procedural skies carry their own sun/ambient brightness (time of day and
	// sun_intensity). The map's environment intensity scales an HDRI environment,
	// so using a night-HDRI intensity here would leave a daytime procedural sun
	// and terrain black. HDRI/Hybrid keep the environment multiplier.
	light_ambient := proc_mode ? 1.0 : ambient
	// Resolve the key light once: procedural skies derive the sun from the map's
	// time of day, HDRI/Hybrid keep the environment's baked sun.
	resolved_dir, resolved_color := Core.atmosphere_resolve_sun(
		atmo,
		s.weather_climate,
		proc_mode ? .Procedural : .HDRI,
		s.environment.sun_direction,
		s.environment.sun_radiance,
		light_ambient,
		weather.aerosol_tint,
	)
	s.resolved_sun_dir = resolved_dir
	s.resolved_sun_color = resolved_color
	// Accumulate continuously: the day clock changes the weather sample every
	// frame, so only reset once instead of wiping cover on each tick. Drying and
	// draining in weather_surface_step handle weather transitions.
	if !s.weather_surface_valid {
		s.weather_surface = {}
		s.weather_surface_valid = true
	}
	sun_factor := clamp(resolved_dir[1], 0.0, 1.0) * (1.0 - 0.75 * weather.overcast)
	s.weather_surface = Core.weather_surface_step(
		s.weather_surface, weather, s.frame_dt, sun_factor,
	)
	if s.weather_preview.cover_override {
		s.weather_surface.wetness = clamp(s.weather_preview.wetness, 0.0, 1.0)
		s.weather_surface.puddles = clamp(s.weather_preview.puddles, 0.0, 1.0)
		s.weather_surface.snow_cover = clamp(s.weather_preview.snow_cover, 0.0, 1.0)
		s.weather_surface.dust_cover = clamp(s.weather_preview.dust_cover, 0.0, 1.0)
	}
	// Live tuning knobs for surface cover captures (applied after the step so a
	// smoke run can inspect any cover level directly).
	if s.weather_env.has_snow_cover {
		s.weather_surface.snow_cover = clamp(s.weather_env.snow_cover, 0.0, 1.0)
	}
	if s.weather_env.has_wetness {
		s.weather_surface.wetness = clamp(s.weather_env.wetness, 0.0, 1.0)
	}
	if s.weather_env.has_dust_cover {
		s.weather_surface.dust_cover = clamp(s.weather_env.dust_cover, 0.0, 1.0)
	}
	if s.weather_env.has_puddles {
		s.weather_surface.puddles = clamp(s.weather_env.puddles, 0.0, 1.0)
	}
	s.weather_drift = Core.weather_drift_at(weather, s.weather_surface.snow_cover)
	sky_ambient := [3]f32{0, 0, 0}
	if proc_mode {
		a := Core.atmosphere_sky_ambient_with_overcast(
			resolved_dir, atmo, weather.aerosol_tint, weather.overcast)
		sky_ambient = {a[0] * light_ambient, a[1] * light_ambient, a[2] * light_ambient}
		night := Core.atmosphere_night_factor(resolved_dir)
		if night > 0.0 {
			overcast := Core.atmosphere_overcast(atmo, weather.overcast)
			moon_amb := Core.atmosphere_moon_ambient_with_overcast(weather, overcast)
			sky_ambient[0] += moon_amb[0] * night * light_ambient
			sky_ambient[1] += moon_amb[1] * night * light_ambient
			sky_ambient[2] += moon_amb[2] * night * light_ambient
		}
	}
	// Dense cloud cover cuts direct sun hard while the grey overcast dome lifts
	// diffuse sky ambient, so overcast maps stop reading as sunlit without going
	// dark. HDRI mode draws no procedural cloud deck, so it keeps both at 1.
	cloud_atten: f32 = 1.0
	cloud_diffuse: f32 = 1.0
	if sky_mode_u >= 1 {
		cloud_atten = Core.atmosphere_cloud_attenuation(atmo)
		cloud_diffuse = Core.atmosphere_cloud_diffuse_scale_for(atmo, weather.overcast)
	}
	resolved_color = {
		resolved_color[0] * cloud_atten,
		resolved_color[1] * cloud_atten,
		resolved_color[2] * cloud_atten,
	}
	sky_ambient = {
		sky_ambient[0] * cloud_diffuse,
		sky_ambient[1] * cloud_diffuse,
		sky_ambient[2] * cloud_diffuse,
	}
	s.sky_ambient_color = sky_ambient
	s.procedural_sky = proc_mode
	s.frame_ctx.frame_ctx.ambient_strength = light_ambient
	s.frame_ctx.frame_ctx.active_environment_index = s.environment.bindless
	s.frame_ctx.frame_ctx.sun_dir_x = resolved_dir[0]
	s.frame_ctx.frame_ctx.sun_dir_y = resolved_dir[1]
	s.frame_ctx.frame_ctx.sun_dir_z = resolved_dir[2]
	s.frame_ctx.frame_ctx.sun_radiance_x = resolved_color[0]
	s.frame_ctx.frame_ctx.sun_radiance_y = resolved_color[1]
	s.frame_ctx.frame_ctx.sun_radiance_z = resolved_color[2]

	fc := &s.frame_ctx.frame_ctx
	post := s.settings.post
	// Procedural skies own their key/sky units, so fog must not inherit the
	// map's HDRI environment exposure (a dark night HDRI would dim daylight fog).
	fog_scale := (proc_mode ? 1.0 : environment_light_scale(&s.environment)) * light_ambient
	fc.fog_density      = post.fog_density * weather.fog_density_scale + weather.fog_density_add
	fc.fog_falloff      = clamp(post.fog_falloff * weather.fog_falloff_scale, 0.0, 1.0)
	fc.fog_base_height  = post.fog_base_height + weather.fog_base_height_add
	ground_y, ground_ok := renderer_ground_height_under_active_camera(s)
	// Seeded ground/froxel fog hugs the map's terrain floor instead of sitting
	// underground when a map left its authored base at the world origin. Use
	// the terrain height under the active camera so foggy days layer mist onto
	// the ground the player actually sees (a global scene minimum can sit far
	// below elevated dunes/hills).
	if weather.fog_density_add > 0.0 {
		if ground_ok {
			fc.fog_base_height = max(fc.fog_base_height, ground_y)
		} else if s.scene_bounds_valid {
			fc.fog_base_height = max(fc.fog_base_height, s.scene_bounds_min.y)
		}
	}
	// Drift medium ground reference: runtime terrain under the camera, falling
	// back to the scene floor / authored fog base / climate elevation.
	drift_base := fc.fog_base_height
	if ground_ok {
		drift_base = ground_y
	} else if s.scene_bounds_valid {
		drift_base = s.scene_bounds_min.y
	} else if s.climate.elevation_m != 0 {
		drift_base = s.climate.elevation_m
	}
	fc.fog_start        = post.fog_start
	fc.fog_max_distance = post.fog_max_distance
	fc.fog_sun_scatter  = post.fog_sun_scatter * weather.fog_sun_scatter_scale
	// Overcast fog is more isotropic than sunlit fog.
	fc.fog_anisotropy   = clamp(
		(post.fog_anisotropy + weather.fog_anisotropy_add) * (1.0 - 0.35 * weather.overcast),
		-0.95, 0.95,
	)
	fc.fog_color_r      = post.fog_color[0] * fog_scale
	fc.fog_color_g      = post.fog_color[1] * fog_scale
	fc.fog_color_b      = post.fog_color[2] * fog_scale

	fc.sky_mode = sky_mode_u
	fc.sky_rayleigh = atmo.rayleigh
	fc.sky_mie = atmo.mie
	fc.sky_ozone = atmo.ozone
	fc.sky_haze = atmo.haze
	fc.sky_sun_intensity = atmo.sun_intensity
	fc.sky_cloud_coverage = atmo.cloud_layers[0].coverage
	fc.sky_cloud_density = atmo.cloud_layers[0].density
	fc.sky_cloud_altitude = atmo.cloud_layers[0].altitude
	fc.sky_ground_albedo = atmo.ground_albedo
	// Clouds, foliage, precipitation and drift share the same wall-clock weather
	// time so gusting and fronts stay aligned at non-60 Hz frame rates.
	fc.sky_time = weather_time + atmo.cloud_time_offset
	fc.sky_time_of_day = atmo.time_of_day
	fc.sky_moon_intensity = weather.moon_intensity
	fc.sky_moon_phase = weather.moon_phase
	moon_dir := Core.atmosphere_moon_direction(atmo, s.weather_climate, weather.moon_phase)
	fc.sky_moon_dir_x = moon_dir[0]
	fc.sky_moon_dir_y = moon_dir[1]
	fc.sky_moon_dir_z = moon_dir[2]
	fc.sky_visibility = Core.weather_effective_visibility(weather, s.weather_surface.snow_cover)
	wind := Core.atmosphere_wind_vector(atmo)
	fc.sky_wind_x = wind[0]
	fc.sky_wind_z = wind[2]
	fc.sky_wind_speed = atmo.wind_speed
	for i in 0 ..< 3 {
		layer := atmo.cloud_layers[i]
		fc.sky_cloud_layer_a[i] = {layer.coverage, layer.density, layer.altitude, layer.speed}
		fc.sky_cloud_layer_b[i] = {
			layer.scale,
			f32(layer.kind),
			f32(i) * 17.0 + atmo.cloud_time_offset + weather.cloud_layer_time[i],
			0.0,
		}
	}
	fc.sky_ambient = sky_ambient
	flags: u32 = 0
	if gpu_low_tier() do flags |= 1
	if proc_mode do flags |= 2
	// Bit 2: procedural cloud deck active (sky_mode >= 1). HDRI mode draws
	// none, so cloud shadows and cloud attenuation must stay off there.
	if sky_mode_u >= 1 do flags |= 4
	// Bit 3: procedural sky uses the weather sample moon phase so the lunar
	// cycle advances with the day clock even while the authored day seed is 0.
	if proc_mode do flags |= 8
	fc.sky_flags = flags
	frame_slot := int(BF_GPU_STATE.vulkan.frame_index)
	fc.sky_irradiance_buffer_addr = vulkan_atmosphere_sky_irradiance_addr(frame_slot)
	fc.terrain_time = f32(s.frame_ctx.frame_idx) / 60.0
	// Weather motion (rain fall, drift, fronts, gusts) follows accumulated wall
	// clock time so it is frame-rate independent instead of locked to 60 Hz
	// frame index.
	fc.weather_time = weather_time
	fc.weather_ambient_temp_c = weather.ambient_temp_c
	fc.weather_wind_temp_c = weather.wind_temp_c
	fc.weather_wind_chill_c = weather.wind_chill_c
	fc.weather_overcast = weather.overcast
	fc.weather_precip_intensity = weather.precip_intensity
	fc.weather_storm = weather.storm_intensity
	fc.weather_precip_type = u32(weather.precip_type)
	fc.weather_dust_intensity = weather.dust_intensity
	fc.weather_aerosol_r = weather.aerosol_tint[0]
	fc.weather_aerosol_g = weather.aerosol_tint[1]
	fc.weather_aerosol_b = weather.aerosol_tint[2]
	fc.weather_wetness = s.weather_surface.wetness
	fc.weather_puddles = s.weather_surface.puddles
	fc.weather_snow_cover = s.weather_surface.snow_cover
	fc.weather_dust_cover = s.weather_surface.dust_cover
	drift := s.weather_drift
	fc.weather_drift_intensity = drift.intensity
	fc.weather_drift_base = drift_base
	fc.weather_drift_height = drift.height
	fc.weather_drift_falloff = drift.falloff
	fc.weather_squall = drift.squall
	weather_flags: u32 = 0
	if weather.precip_type != .None || weather.precip_intensity > 0.0 {
		weather_flags |= Core.WEATHER_FLAG_PRECIP_ACTIVE
	}
	if weather.precip_type == .Dust || weather.dust_intensity > 0.0 {
		weather_flags |= Core.WEATHER_FLAG_DUST_ACTIVE
	}
	if weather.storm_intensity > 0.0 do weather_flags |= Core.WEATHER_FLAG_STORM
	if weather.overcast > 0.0 do weather_flags |= Core.WEATHER_FLAG_OVERCAST
	if drift.intensity > 0.0 {
		weather_flags |= Core.WEATHER_FLAG_DRIFT_ACTIVE
		switch drift.kind {
		case .Snow: weather_flags |= Core.WEATHER_FLAG_SNOW_DRIFT
		case .Dust: weather_flags |= Core.WEATHER_FLAG_SANDSTORM
		case .None:
		}
	}
	if drift.squall > 0.0 do weather_flags |= Core.WEATHER_FLAG_SQUALL
	fc.weather_flags = weather_flags
	{
		eye: [3]f32
		have_eye := false
		if dense := sparse_map_dense(&s.gpu.sparse.cameras, s.gpu.frame_active_camera_entity);
		   dense != INVALID_INDEX && int(dense) < len(s.gpu.cameras.data) {
			cam_eye := s.gpu.cameras.data[dense].eye
			eye = [3]f32{cam_eye.x, cam_eye.y, cam_eye.z}
			have_eye = true
		}
		wind_field_sync(fc, atmo, eye, have_eye)
		cloud_shadow_sync(fc, eye, have_eye, s.frame_ctx.frame_idx)
		terrain_height_field_sync(fc, eye, have_eye)
		weather_roof_field_sync(fc, s, eye, have_eye)
		s.weather_lightning = Core.weather_lightning_at(weather, eye, fc.weather_time)
		if s.weather_preview.day_override && s.weather_preview.lightning > 0.0 {
			s.weather_lightning = Core.Weather_Lightning{
				intensity = clamp(s.weather_preview.lightning, 0.0, 1.0),
				seed      = s.weather_preview.lightning_seed,
			}
		}
		if s.weather_env.has_lightning {
			seed := u32(0x9E3779B9)
			if s.weather_env.has_lightning_seed do seed = s.weather_env.lightning_seed
			s.weather_lightning = Core.Weather_Lightning{
				intensity = clamp(s.weather_env.lightning, 0.0, 1.0),
				seed      = seed,
			}
		}
		fc.weather_lightning = s.weather_lightning.intensity
		fc.weather_lightning_seed = s.weather_lightning.seed
		if s.weather_lightning.intensity > 0.0 {
			fc.weather_flags |= Core.WEATHER_FLAG_LIGHTNING
		}
	}

	// Per-map volumetric fog tuning folded with the day's fog sample.
	vfog := s.volumetric_fog
	fc.fog_density_scale = vfog.density_scale * weather.froxel_density_scale
	fc.fog_sun_scatter_scale = vfog.sun_scatter_scale
	fc.fog_height_fog_blend = clamp(vfog.height_fog_blend * weather.height_fog_blend_scale, 0.0, 1.0)
	fc.fog_filter_strength = vfog.filter_strength
	renderer_extract_fog_volumes(s)
	if s.fog_volume_count > 0 && s.fog_volume_addr != 0 {
		fc.fog_volume_buffer_addr = s.fog_volume_addr
		fc.fog_volume_count = s.fog_volume_count
	} else {
		fc.fog_volume_buffer_addr = 0
		fc.fog_volume_count = 0
	}
	if s.weather_shelter_count > 0 && s.weather_shelter_addr != 0 {
		fc.weather_shelter_buffer_addr = s.weather_shelter_addr
		fc.weather_shelter_count = s.weather_shelter_count
	} else {
		fc.weather_shelter_buffer_addr = 0
		fc.weather_shelter_count = 0
	}

	// Expose the GPU froxel grid only when the high-tier compute pass is active.
	// Shared predicate with Post_Chain so the renderer and the recorder never
	// disagree about whether the filtered grid was produced this frame.
	st := &BF_GPU_STATE.vulkan.post_chain
	froxel_on := post_chain_froxel_wanted(fc, vfog) &&
	             st.froxel_filtered_addr != 0 && st.pipeline_froxel != nil &&
	             st.pipeline_froxel_filter != nil && st.pipeline_froxel_integrate != nil
	if froxel_on {
		fc.froxel_grid_buffer_addr = post_chain_froxel_grid_addr(vfog)
		fc.froxel_width = FROXEL_GRID_WIDTH
		fc.froxel_height = FROXEL_GRID_HEIGHT
		fc.froxel_slices = FROXEL_GRID_SLICES
	} else {
		fc.froxel_grid_buffer_addr = 0
		fc.froxel_width = 0
		fc.froxel_height = 0
		fc.froxel_slices = 0
	}

	// Shadow cascade fitting and scene-change hashing run here as frame prep,
	// keeping the record pass to Vulkan calls. Split-view panes refit inline in
	// vulkan_shadow_record per pane camera.
	if scene_visible() && vulkan_traditional_geometry_ready() && !render_probe_skip_shadow() &&
	   view_panes_frame_count() == 0 {
		worker_id := -1
		if system_ctx := cast(^Core.Scheduler_System_Context) raw_ctx; system_ctx != nil {
			worker_id = system_ctx.worker_id
		}
		vulkan_shadow_prepare(worker_id)
	}

	diag_record_gpu_scene(s.frame_ctx.frame_idx, &s.gpu)
	when ODIN_DEBUG {
		render_cull_trace(s)
	}
	diag_record_pipeline_audit(&s.scene, &s.gpu, &s.store)
	diag_record_scene_memory(s.frame_ctx.frame_idx, &s.scene, &s.gpu)
	diag_finish_stage(&BF_GPU_STATE.diagnostics.cpu.upload, s.frame_ctx.frame_idx, upload_begin_ns)
}

// Runs after the upload mirrors and before the submit barrier; its queued
// copies are consumed by this frame's record pass.
asset_load_step :: proc(raw_ctx: rawptr) {
	_ = raw_ctx
	s := &BF_GPU_STATE.module
	if !s.initialized do return
	if s.backend == nil do return

	asset_begin := time.tick_now()
	_ = asset_loader_step(&s.asset_loader, &s.store, s.backend, &s.gpu, &s.scene)
	s.asset_step_ms = time.duration_milliseconds(time.tick_since(asset_begin))
}

// Bounds how many consecutive submit frames may be skipped while the first asset
// batch drains.
MAX_BOOTSTRAP_SKIPS :: u32(64)

// Sleeps on a skipped frame instead of spinning; uncapped projects pause 1 ms.
@(private)
render_skip_pause :: proc(s: ^Module_State) {
	pause_ns: i64 = 1_000_000
	if s != nil && s.settings.frame_rate_limit > 0 {
		pause_ns = i64(1_000_000_000) / i64(s.settings.frame_rate_limit)
	}
	if pause_ns > 0 do time.sleep(time.Duration(pause_ns))
}

// Hands the staged GPU_Scene to the backend, then advances the frame counter.
render_submit_step :: proc(raw_ctx: rawptr) {
	_ = raw_ctx
	s := &BF_GPU_STATE.module
	if !s.initialized do return

	renderer_trace("submit")
	submit_begin_ns := diag_begin_frame()
	s.frame_skipped = false
	// The clear and retained UI overlay still record while the viewport is hidden.
	SCENE_HIDDEN = !scene_visible()

	if s.backend == nil {
		s.frame_skipped = true
		diag_finish_stage(&BF_GPU_STATE.diagnostics.cpu.submit, s.frame_ctx.frame_idx, submit_begin_ns)
		return
	}

	asset_ms := s.asset_step_ms

	// Live source switches stage an asynchronous rebake; the current cubemaps
	// keep lighting the scene until the replacement is ready.
	gpu_environment_reload_step(s.backend, &s.environment)
	_ = gpu_environment_poll_bake(s.backend, &s.environment)

	// An occluded/throttled swapchain can block present for seconds. Skip GPU
	// submission while the first batch drains; capture also skips because
	// fullscreen post while textures stream on the same queue wedges this GPU.
	if !capture_enabled() && !render_probe_force_render() && window_is_occluded() {
		if render_probe_enabled() {
			fmt.printfln("[PROBE] f=%d occluded asset=%.2fms pending=%v",
				s.frame_ctx.frame_idx, asset_ms, asset_loader_has_pending(&s.asset_loader))
		}
		s.frame_skipped = true
		render_skip_pause(s)
		frame_context_advance(&s.frame_ctx)
		diag_finish_stage(&BF_GPU_STATE.diagnostics.cpu.submit, s.frame_ctx.frame_idx, submit_begin_ns)
		return
	}
	if asset_loader_has_pending(&s.asset_loader) && s.bootstrap_skips < MAX_BOOTSTRAP_SKIPS {
		s.bootstrap_skips += 1
		s.frame_skipped = true
		render_skip_pause(s)
		frame_context_advance(&s.frame_ctx)
		diag_finish_stage(&BF_GPU_STATE.diagnostics.cpu.submit, s.frame_ctx.frame_idx, submit_begin_ns)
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
		// Drop the frame instead of retrying forever (a failing acquire would block the message pump).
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
		// A lost device never recovers; dropping frames forever leaves the window
		// frozen, so ask the engine to shut down instead of spinning.
		if vulkan_device_lost() {
			if !DEVICE_LOST_SHUTDOWN_LOGGED {
				DEVICE_LOST_SHUTDOWN_LOGGED = true
				fmt.printfln("[BF_GPU] GPU device lost; requesting engine shutdown")
			}
			window_request_engine_quit()
		}
		s.frame_skipped = true
		frame_context_advance(&s.frame_ctx)
		diag_finish_stage(&BF_GPU_STATE.diagnostics.cpu.submit, s.frame_ctx.frame_idx, submit_begin_ns)
		time.sleep(time.Millisecond)
		return
	}
	if s.frame_skipped {
		// record_frame skipped presentation (busy swapchain / out-of-date).
		// Pace the retry instead of spinning the editor loop at hundreds of Hz.
		render_skip_pause(s)
		frame_context_advance(&s.frame_ctx)
		diag_finish_stage(&BF_GPU_STATE.diagnostics.cpu.submit, s.frame_ctx.frame_idx, submit_begin_ns)
		return
	}

	frame_context_advance(&s.frame_ctx)

	// `up_to` must be the last completed timeline value; a frame index would free
	// entries still in use.
	up_to := s.frame_ctx.frame_idx
	if s.backend != nil && s.backend.completed_timeline != nil {
		up_to = s.backend.completed_timeline()
	}
	gpu_asset_sync_tick(&s.pending_destroys, s.backend, up_to)

	diag_finish_stage(&BF_GPU_STATE.diagnostics.cpu.submit, s.frame_ctx.frame_idx, submit_begin_ns)
}

// Env-gated per-frame timing / pass-skip flags.
@(private)
RENDER_PROBE_ENABLED: bool
@(private)
RENDER_PROBE_INIT: bool
@(private)
RECORD_FAIL_LOG_COUNT: int
@(private)
DEVICE_LOST_SHUTDOWN_LOGGED: bool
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

// Sampled once per frame in render_submit_step; viewport passes no-op while hidden.
@(private)
SCENE_HIDDEN: bool

// Caches whether `name` is set (non-empty) on first use.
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

// Builds optional pipeline groups after the first presented frame. One group per
// call: a cold driver compile can take seconds and should not stall two
// unrelated subsystems in the same frame.
@(private)
renderer_deferred_pipelines_step :: proc() {
	s := &BF_GPU_STATE.module
	if !s.initialized do return

	if !vulkan_particles_initialized() && s.settings.particles_enabled &&
	   len(s.gpu.particle_emitters) > 0 {
		if !vulkan_particles_init() {
			log.warn("[BF_GPU] deferred particle pipeline init failed")
		}
		return
	}

	if !vulkan_morton_initialized() && vulkan_morton_wanted() && !s.gpu.cpu_visibility {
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
		if BF_GPU_STATE.module.debug.view == .Wireframe &&
		   !debug_wireframe_pipeline_available() &&
		   !VULKAN_TRADITIONAL_STATE.wireframe_failed {
			if !vulkan_traditional_build_wireframe_pipelines() {
				log.warn("[BF_GPU] deferred wireframe pipeline init failed")
			}
			return
		}
		if BF_GPU_STATE.module.debug.view == .Overdraw &&
		   VULKAN_TRADITIONAL_STATE.pipeline_overdraw == nil &&
		   !VULKAN_TRADITIONAL_STATE.overdraw_failed {
			if !vulkan_traditional_build_overdraw_pipeline() {
				log.warn("[BF_GPU] deferred overdraw pipeline init failed")
			}
			return
		}
	}
}

// Closes the CPU-side frame timer; GPU work was already submitted by .Render_Submit.
frame_present_step :: proc(raw_ctx: rawptr) {
	_ = raw_ctx
	s := &BF_GPU_STATE.module
	if !s.initialized do return
	// First presented frame is on screen: build optional pipeline groups now.
	if !s.frame_skipped do renderer_deferred_pipelines_step()
	renderer_trace("present")
	if RENDERER_STAGE_TRACE {
		fmt.printfln(
			"[trace] f=%d extract=%.2f upload=%.2f submit=%.2f present=%.2f total=%.2f gpuwait=%.2f",
			BF_GPU_STATE.diagnostics.frames_completion_frame_id,
			ms_at(BF_GPU_STATE.diagnostics.cpu.scene_extract),
			ms_at(BF_GPU_STATE.diagnostics.cpu.upload),
			ms_at(BF_GPU_STATE.diagnostics.cpu.submit),
			ms_at(BF_GPU_STATE.diagnostics.cpu.frame_present),
			ms_at(BF_GPU_STATE.diagnostics.cpu.total_frame),
			ms_at(BF_GPU_STATE.diagnostics.cpu.gpu_wait),
		)
	}
	frame_begin := BF_GPU_STATE.diagnostics.frames_completion_anchor_ns
	frame_id    := BF_GPU_STATE.diagnostics.frames_completion_frame_id
	if frame_begin != 0 && frame_id != 0 {
		// A skipped frame did no GPU work; carry the last presented frame into the
		// ring so fps/p50 report real throughput.
		if s.frame_skipped {
			diag_record_frame_skipped(frame_id)
		} else {
			diag_record_frame_finish(frame_id, frame_begin)
			s.presented_frames += 1
		}
		BF_GPU_STATE.diagnostics.frames_completion_anchor_ns = 0

		// Frame-rate cap: sleep after present without touching measured CPU work;
		// capture ignores it so frame numbering stays deterministic.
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


// Access-mask bit indices unique within the systems that share a stage.
@(private = "file")
EXTRACT_ACCESS_PLAN :: u32(40)
@(private = "file")
EXTRACT_ACCESS_SCENE :: u32(41)
@(private = "file")
EXTRACT_ACCESS_STAGE :: u32(42)

// Render_Upload: scene-mirror writes SCENE; frame-mirror writes FRAME and reads
// SCENE; asset-loader reads both and is ordered last.
@(private = "file")
UPLOAD_ACCESS_SCENE :: u32(50)
@(private = "file")
UPLOAD_ACCESS_FRAME :: u32(51)

// Gather partitions get disjoint write masks so the DAG schedules them concurrently.
@(private = "file")
GATHER_ACCESS_BASE :: u32(60)

renderer_register_systems :: proc(ctx: ^Core.Lib_Context) -> bool {
	// System registration goes through the component registration API.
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

	// Access masks add Plan -> Stage -> Merge within Render_Extract:
	//   PLAN   Plan writes; Stage and Merge read.
	//   SCENE  Plan and Merge write; Stage reads (previous frame state).
	//   STAGE  Stage writes; Merge reads.
	plan_write := Core.access_mask_from_bit(EXTRACT_ACCESS_PLAN)
	Core.access_mask_or(&plan_write, Core.access_mask_from_bit(EXTRACT_ACCESS_SCENE))
	scene_bit := Core.access_mask_from_bit(EXTRACT_ACCESS_SCENE)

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
	// File-read gather: one system per partition, disjoint by source hash, fills
	// the prefetch buffers Asset_Load drains before Render_Upload.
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


renderer_get_settings :: proc() -> ^GPU_Runtime_Settings {
	return &BF_GPU_STATE.module.settings
}

renderer_apply_settings :: proc(settings: GPU_Runtime_Settings) {
	// MeshShaders cannot be flipped at runtime; the editor must recreate the renderer.
	was_mesh := BF_GPU_STATE.module.settings.mesh_shaders
	// Async compute owns per-slot compute pools fixed at device creation.
	was_async := BF_GPU_STATE.module.settings.async_compute_cull
	// MSAA sample count is rebuilt live at the next upload stage.
	was_aa_samples := anti_aliasing_samples(BF_GPU_STATE.module.settings.post.aa)

	sanitized := sanitize_gpu_settings(settings)
	if env := os.get_env_alloc("BF_GPU_DEPTH_PREPASS", context.temp_allocator); len(env) > 0 {
		sanitized.depth_prepass = !(env == "0" || env == "off" || env == "false")
	}
	if env := os.get_env_alloc("BF_GPU_SUN_CONTACT_SHADOWS", context.temp_allocator); len(env) > 0 {
		sanitized.sun_contact_shadows = !(env == "0" || env == "off" || env == "false")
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
	sanitized.post = post_settings_for_profile(sanitized.post)
	apply_low_tier_settings_budget(&sanitized)

	BF_GPU_STATE.module.settings = sanitized
	// Activation feeds settings before the renderer exists; skip restart warnings then.
	if !BF_GPU_STATE.module.initialized do return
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
		BF_GPU_STATE.module.aa_switch_pending = true
	}
}

renderer_set_viewport :: proc(w, h: f32) {
	s := &BF_GPU_STATE.module
	s.viewport_w = max(w, 1.0)
	s.viewport_h = max(h, 1.0)
}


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
