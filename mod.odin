// Engine/src/Modules/BF_GPU/Mod.odin
//
// PBR forward+ renderer module. `bifrost_lib_get_api` is gated on
// BUILDING_BF_GPU_DLL so extension DLLs importing this package do not export a
// duplicate entry point (rbs passes the flag only when building this DLL).
package BF_GPU

import "core:log"
import "core:os"
import "../../Core"

import CoreEditor "../../Core/Editor"
import CoreUI "../../Core/UI"
// Window dimensions come from the engine-owned Project_Settings through
// lib_context_query; Core globals are per-DLL zero copies.

// Renderer_Extension_Point is the struct extensions receive from
// service_find("Renderer.ExtensionPoint"). Every method takes the extension
// point as its first argument so per-instance state can be added without
// breaking ABI. `tracker` is renderer-private bookkeeping.
Renderer_Extension_Point :: struct {
	attach:                proc(ep: ^Renderer_Extension_Point, extension_name: cstring),
	detach:                proc(ep: ^Renderer_Extension_Point, extension_name: cstring),
	register_compute_pass: proc(
		ep: ^Renderer_Extension_Point,
		pass_name: cstring,
		pass_descriptor: rawptr,
	) -> bool,
	register_graphics_pass: proc(
		ep: ^Renderer_Extension_Point,
		pass_name: cstring,
		pass_descriptor: rawptr,
	) -> bool,
	register_meshlet_pipeline: proc(
		ep: ^Renderer_Extension_Point,
		pipeline_name: cstring,
		pipeline_descriptor: rawptr,
	) -> bool,
	register_material: proc(
		ep: ^Renderer_Extension_Point,
		material_name: cstring,
		material_descriptor: rawptr,
	) -> bool,
	register_material_instance: proc(
		ep: ^Renderer_Extension_Point,
		instance_name: cstring,
		parent_material: cstring,
		overrides: rawptr,
	) -> bool,
	// Renderer-private bookkeeping. Extensions must not touch this.
	tracker:               ^Attached_Extension_Tracker,
}

// The engine-wide name of the service exposing Renderer_Extension_Point.
RENDERER_EXTENSION_POINT_SERVICE_NAME :: "Renderer.ExtensionPoint"

@(private)
renderer_ep_attach :: proc(ep: ^Renderer_Extension_Point, extension_name: cstring) {
	tracker := attached_extension_tracker(ep)
	attached_extension_add(tracker, extension_name)
	log.infof("[Renderer] Extension attached: %s", extension_name)
}

@(private)
renderer_ep_detach :: proc(ep: ^Renderer_Extension_Point, extension_name: cstring) {
	tracker := attached_extension_tracker(ep)
	attached_extension_remove(tracker, extension_name)
	log.infof("[Renderer] Extension detached: %s", extension_name)
}

@(private)
renderer_ep_register_compute_pass :: proc(
	ep: ^Renderer_Extension_Point,
	pass_name: cstring,
	pass_descriptor: rawptr,
) -> bool {
	_ = ep
	_ = pass_descriptor
	log.infof("[Renderer] Compute pass registered: %s", pass_name)
	return true
}

@(private)
renderer_ep_register_graphics_pass :: proc(
	ep: ^Renderer_Extension_Point,
	pass_name: cstring,
	pass_descriptor: rawptr,
) -> bool {
	_ = ep
	_ = pass_descriptor
	log.infof("[Renderer] Graphics pass registered: %s", pass_name)
	return true
}

@(private)
renderer_ep_register_meshlet_pipeline :: proc(
	ep: ^Renderer_Extension_Point,
	pipeline_name: cstring,
	pipeline_descriptor: rawptr,
) -> bool {
	_ = ep
	if pipeline_name == nil do return false
	// Keep the most recently registered descriptor so the BF_GPU_Mesh pipeline
	// lookup has something to resolve; a second register call overwrites it.
	MESHLET_PIPELINE_DESCRIPTOR_PTR = pipeline_descriptor
	log.infof("[Renderer] Meshlet pipeline registered: %s", pipeline_name)
	return true
}

@(private)
renderer_ep_register_material :: proc(
	ep: ^Renderer_Extension_Point,
	material_name: cstring,
	material_descriptor: rawptr,
) -> bool {
	_ = ep
	_ = material_descriptor
	log.infof("[Renderer] Material registered: %s", material_name)
	return true
}

@(private)
renderer_ep_register_material_instance :: proc(
	ep: ^Renderer_Extension_Point,
	instance_name: cstring,
	parent_material: cstring,
	overrides: rawptr,
) -> bool {
	_ = ep
	_ = overrides
	log.infof("[Renderer] Material instance '%s' of '%s' registered", instance_name, parent_material)
	return true
}

// Allocates a Renderer_Extension_Point with the static stub implementations.
// The caller registers it as a Core service in the renderer's register().
new_renderer_extension_point :: proc(allocator := context.allocator) -> ^Renderer_Extension_Point {
	ep := new(Renderer_Extension_Point, allocator)
	ep.attach                    = renderer_ep_attach
	ep.detach                    = renderer_ep_detach
	ep.register_compute_pass     = renderer_ep_register_compute_pass
	ep.register_graphics_pass    = renderer_ep_register_graphics_pass
	ep.register_meshlet_pipeline = renderer_ep_register_meshlet_pipeline
	ep.register_material         = renderer_ep_register_material
	ep.register_material_instance = renderer_ep_register_material_instance
	return ep
}

@(private)
destroy_renderer_extension_point :: proc(instance: rawptr) {
	if instance == nil do return
	destroy_attached_extension_tracker(cast(^Renderer_Extension_Point)instance)
	free(cast(^Renderer_Extension_Point)instance, context.allocator)
}


// Attached extension tracking. The tracker lives behind the extension point's
// `tracker` slot: attach adds a name (idempotently), detach removes it.

@(private)
Attached_Extension_Tracker :: struct {
	names: [dynamic]string,
}

// Most recently registered Meshlet_Pipeline_Descriptor. Cleared when the
// tracker is destroyed.
@(private)
MESHLET_PIPELINE_DESCRIPTOR_PTR: rawptr

@(private)
attached_extension_tracker :: proc(ep: ^Renderer_Extension_Point) -> ^Attached_Extension_Tracker {
	if ep == nil do return nil
	if ep.tracker == nil {
		ep.tracker = new(Attached_Extension_Tracker, context.allocator)
		ep.tracker.names = make([dynamic]string, 0, 4)
	}
	return ep.tracker
}

@(private)
attached_extension_has :: proc(tracker: ^Attached_Extension_Tracker, name: cstring) -> bool {
	if tracker == nil || name == nil do return false
	target := string(name)
	for existing in tracker.names {
		if existing == target do return true
	}
	return false
}

@(private)
attached_extension_add :: proc(tracker: ^Attached_Extension_Tracker, name: cstring) {
	if tracker == nil || name == nil do return
	target := string(name)
	for existing in tracker.names {
		if existing == target do return
	}
	append(&tracker.names, target)
}

@(private)
attached_extension_remove :: proc(tracker: ^Attached_Extension_Tracker, name: cstring) {
	if tracker == nil || name == nil do return
	target := string(name)
	for existing, i in tracker.names {
		if existing == target {
			ordered_remove(&tracker.names, i)
			return
		}
	}
}

// Frees the tracker allocated on first attach; called when the extension point
// service is torn down.
@(private)
destroy_attached_extension_tracker :: proc(ep: ^Renderer_Extension_Point) {
	if ep == nil || ep.tracker == nil do return
	delete(ep.tracker.names)
	free(ep.tracker, context.allocator)
	ep.tracker = nil
	MESHLET_PIPELINE_DESCRIPTOR_PTR = nil
}

// === MODULE_IDENTITY (parsed by rbs) ===
IDENTITY :: Core.Lib_Descriptor {
	api_version    = Core.LIB_API_VERSION,
	name           = "BF_GPU",
	version        = Core.Version{0, 0, 1},
	author         = "armscream",
	description    = "GPU-driven visibility-buffer renderer with Vulkan and MoltenVK backends.",
	component_kind = .Module,
	type           = .Renderer,
	flags          = {.Runtime},
	capabilities   = {.Renderer, .GPU, .Materials, .Textures},
	dependencies   = {
		{
			name            = "BF_DAG",
			min_version     = Core.Version{0, 0, 1},
			max_version     = Core.Version{9, 9, 9},
			has_max_version = true,
			has_min_version = true,
			optional        = false,
		},
		{
			name            = "BF_ECS",
			min_version     = Core.Version{0, 0, 1},
			max_version     = Core.Version{9, 9, 9},
			has_max_version = true,
			has_min_version = true,
			optional        = false,
		},
		{
			name            = "BF_Input",
			min_version     = Core.Version{0, 0, 1},
			max_version     = Core.Version{9, 9, 9},
			has_max_version = true,
			has_min_version = true,
			optional        = true,
		},
		{
			name            = "BF_Graph",
			min_version     = Core.Version{0, 0, 1},
			max_version     = Core.Version{9, 9, 9},
			has_max_version = true,
			has_min_version = true,
			optional        = false,
		},
	},
	dependency_count = 4,
}
// === END MODULE_IDENTITY ===

MODULE_API := Core.LIB_API {
	descriptor = IDENTITY,
	load       = module_load,
	register   = module_register,
	activate   = module_activate,
	deactivate = module_deactivate,
	unload     = module_unload,
}


// `#config(NAME, default)` is the canonical Odin way to query a build-time define.
when #config(BUILDING_BF_GPU_DLL, false) {
	@(export)
	bifrost_lib_get_api :: proc() -> ^Core.LIB_API {
		return &MODULE_API
	}
}

module_load :: proc(ctx: ^Core.Lib_Context) -> bool {
	_ = ctx
	// Odin duplicates package globals per DLL; create a logger so BF_GPU's log
	// calls reach the engine console.
	context.logger = log.create_console_logger()
	log.info("[Renderer] loaded")
	return true
}

module_register :: proc(ctx: ^Core.Lib_Context) -> bool {
	// Stash the service registry so renderer_init and the per-frame systems can
	// resolve it without depending on Core package globals.
	reg_query := Core.lib_context_query(
		ctx,
		Core.CORE_LIB_INTERFACE_SERVICE_REGISTRY,
		Core.SERVICE_REGISTRY_API_VERSION,
	)
	reg := cast(^Core.Service_Registry)reg_query
	renderer_set_lib_context(reg, ctx)
	window_set_lib_context(reg, ctx)
	if state_raw := Core.lib_context_query(
		ctx,
		Core.CORE_LIB_INTERFACE_ENGINE_STATE,
		Core.ENGINE_STATE_API_VERSION,
	); state_raw != nil {
		Core.engine_sdk_bind_engine_state(cast(^Core.Engine_State)state_raw)
	}

	// Cache the engine-owned asset database + resolved asset root (Core globals
	// are zero copies inside the DLL).
	if raw := Core.lib_context_query(
		ctx,
		Core.CORE_LIB_INTERFACE_ASSET_DB,
		Core.ASSET_DB_API_VERSION,
	); raw != nil {
		BF_GPU_STATE.module.asset_db = cast(^Core.Asset_DB)raw
	}
	if settings := Core.project_settings_from_lib(ctx); settings != nil {
		BF_GPU_STATE.module.asset_root = settings.asset_root_absolute
	}

	// Register the extension point service extensions attach to.
	ep := new_renderer_extension_point()
	if ep == nil {
		log.error("[Renderer] Failed to allocate extension point.")
		return false
	}

	api_raw := Core.lib_context_query(
		ctx,
		Core.CORE_LIB_INTERFACE_COMPONENT_REGISTRATION,
		Core.COMPONENT_REGISTRATION_API_VERSION,
	)
	if api_raw == nil {
		log.error("[Renderer] component_registration interface unavailable.")
		destroy_renderer_extension_point(cast(rawptr)ep)
		return false
	}
	api := cast(^Core.Component_Registration_API)api_raw

	sreg := Core.Service_Registration {
		name     = RENDERER_EXTENSION_POINT_SERVICE_NAME,
		instance = cast(rawptr)ep,
		destroy  = destroy_renderer_extension_point,
	}
	if !api.add_service(ctx, sreg) {
		log.error("[Renderer] Failed to register extension point service.")
		destroy_renderer_extension_point(cast(rawptr)ep)
		return false
	}

	rsvc := new_renderer_service()
	if rsvc == nil {
		log.error("[Renderer] Failed to allocate renderer service.")
		destroy_renderer_extension_point(cast(rawptr)ep)
		return false
	}
	if !api.add_service(ctx, Core.Service_Registration {
		name     = Core.RENDERER_SERVICE_NAME,
		instance = cast(rawptr)rsvc,
		destroy  = destroy_renderer_service,
	}) {
		log.error("[Renderer] Failed to register renderer service.")
		destroy_renderer_service(cast(rawptr)rsvc)
		destroy_renderer_extension_point(cast(rawptr)ep)
		return false
	}

	anim := new_animation_service()
	if anim == nil {
		log.warn("[Renderer] Failed to allocate animation service.")
	} else if !api.add_service(ctx, Core.Service_Registration {
		name     = Core.ANIMATION_SERVICE_NAME,
		instance = cast(rawptr)anim,
		destroy  = destroy_animation_service,
	}) {
		log.warn("[Renderer] Failed to register animation service.")
		destroy_animation_service(cast(rawptr)anim)
	} else {
		log.info("[Renderer] Animation service registered (BF_GPU.Anim)")
	}

	preview_state_ensure_init(context.allocator)
	preview_audit := new_preview_actor_service(context.allocator)
	if preview_audit == nil {
		log.warn("[Renderer] Failed to allocate preview actor service.")
	} else if !api.add_service(ctx, Core.Service_Registration {
		name     = CoreEditor.PREVIEW_ACTOR_SERVICE_NAME,
		instance = cast(rawptr)preview_audit,
		destroy  = preview_actor_service_destroy_abi,
	}) {
		log.warn("[Renderer] Failed to register preview actor service.")
		preview_actor_service_destroy_abi(cast(rawptr)preview_audit)
	} else {
		log.info("[Renderer] Preview actor service registered (BF_GPU.PreviewActors)")
	}

	preview_views := new_preview_viewport_service(context.allocator)
	if preview_views == nil {
		log.warn("[Renderer] Failed to allocate preview viewport service.")
	} else if !api.add_service(ctx, Core.Service_Registration {
		name     = CoreEditor.PREVIEW_VIEWPORT_SERVICE_NAME,
		instance = cast(rawptr)preview_views,
		destroy  = preview_viewport_service_destroy_abi,
	}) {
		log.warn("[Renderer] Failed to register preview viewport service.")
		preview_viewport_service_destroy_abi(cast(rawptr)preview_views)
	} else {
		log.info("[Renderer] Preview viewport service registered (BF_GPU.PreviewViewports)")
	}

	// UI overlay hand-off: BF_UI copies its CalcUI draw list into the Core/ui_draw
	// ABI structs and calls this service at the .PreRender DAG stage.
	ui := gpu_ui_service_new(context.allocator)
	if ui == nil {
		log.error("[Renderer] Failed to allocate UI draw service.")
	} else if !api.add_service(ctx, Core.Service_Registration {
		name     = CoreUI.UI_DRAW_SERVICE_NAME,
		instance = cast(rawptr)&ui.vtable,
		destroy  = gpu_ui_service_destroy,
	}) {
		log.error("[Renderer] Failed to register UI draw service.")
		gpu_ui_service_destroy(cast(rawptr)&ui.vtable)
	} else {
		GPU_UI_BLOCK = ui
		log.info("[Renderer] UI draw service registered (BF_GPU.UI)")
	}

	// Create the SDL3 window and register the Input_Backend service so BF_Input
	// can find it. Size comes from the engine-owned Project_Settings.
	window_w: u32 = 1280
	window_h: u32 = 720
	if settings := Core.project_settings_from_lib(ctx); settings != nil {
		if settings.renderer_settings.Window_Width > 0 {
			window_w = settings.renderer_settings.Window_Width
		}
		if settings.renderer_settings.Window_Height > 0 {
			window_h = settings.renderer_settings.Window_Height
		}
	}
	win_init := window_init(
		&WINDOW_STATE_VALUE,
		title = "Bifrost Engine",
		w     = window_w,
		h     = window_h,
	)
	if !win_init {
		log.warn("[Renderer] window_init failed; running headless")
	}

	// Register the DAG systems; the engine scheduler merges them from
	// registration.systems.
	if !renderer_register_systems(ctx) {
		log.warn("[Renderer] one or more DAG systems failed to register")
	}

	log.info("[Renderer] Extension point service + Input_Backend + extraction (Plan/Stripe/Merge) + render systems registered.")
	return true
}

module_activate :: proc(ctx: ^Core.Lib_Context) -> bool {
	// Must go through lib_context_query: Core globals are duplicated into every
	// DLL importing Core, so reading them directly would return the DLL's zero
	// copy. `renderer_settings_from_lib` walks the engine-owned user_data.
	settings := Core.renderer_settings_from_lib(ctx)
	if settings == nil {
		log.warn("[Renderer] project_settings interface unavailable; using safe defaults.")
		fallback := Core.Renderer_Settings{
			Window_Width  = 1280,
			Window_Height = 720,
			render_scale = 1.0,
			shadow_pcf_taps = 4,
			shadow_max_distance = 200.0,
			shadow_light_angular_deg = 0.53,
			shadow_softness = 4.0,
			shadow_blend_band = 0.10,
			asset_upload_budget_bytes = 33554432,
			asset_upload_budget_ms    = 4.0,
			async_compute_cull = true,
			static_shadow_cache = true,
			depth_prepass = false,
			specular_antialiasing = true,
			ambient_light  = Core.AMBIENT_LIGHT_DEFAULT,
			exposure_mode  = .Environment,
			exposure_ev    = DEFAULT_EXPOSURE_EV100,
			tonemap        = .Aces,
			bloom          = true,
			bloom_strength = BLOOM_STRENGTH_DEFAULT,
			aa             = .Off,
			cmaa2_extra_sharpness = false,
			cmaa2_geometry_edges = false,
			cmaa2_geometry_threshold = 0.02,
			cmaa2_edge_threshold = 0.05,
		}
		settings = &fallback
	}

	// The environment bake reads the project's HDR override at creation; it is
	// borrowed from the engine-owned settings.
	gpu_environment_set_source(settings.environment_hdr)

	// Translate Renderer_Settings into GPU_Runtime_Settings. Mesh-shader support
	// is auto-detected from the BF_GPU_Mesh extension, not a project setting.
	// Morton: BF_GPU_MORTON=0/off/false disables it, =1/on/true forces it, and
	// empty/auto measures both the Morton and direct culling paths and keeps
	// Morton only when it wins (the default).
	morton_mode := morton_mode_from_env(string(os.get_env_alloc("BF_GPU_MORTON", context.temp_allocator)))

	gpu_settings := GPU_Runtime_Settings {
		mesh_shaders       = detect_mesh_shaders_extension(ctx),
		hiz_occlusion      = false,
		frustum_culling    = true,
		cone_culling       = true,
		// Async compute culling comes from the project's renderer settings and is
		// on by default. It is safe on texture-streaming maps (single-buffered
		// per-slot data, compute serialised behind the previous graphics submit);
		// BF_GPU_ASYNC_COMPUTE overrides for A/B.
		async_compute_cull = settings.async_compute_cull,
		gpu_sort_extension = .None,
		morton_clustering  = morton_mode.enabled,
		morton_auto        = morton_mode.auto,
		lod_count          = DEFAULT_GPU_LOD_COUNT,
		lod_bias           = settings.lod_bias,
		render_scale       = settings.render_scale,
		shadow_pcf_taps    = settings.shadow_pcf_taps,
		static_shadow_cache = settings.static_shadow_cache,
		shadow_max_distance = settings.shadow_max_distance,
		shadow_light_angular_deg = settings.shadow_light_angular_deg,
		shadow_softness    = settings.shadow_softness,
		shadow_blend_band  = settings.shadow_blend_band,
		depth_prepass      = settings.depth_prepass,
		specular_antialiasing = settings.specular_antialiasing,
		vsync              = Vsync_Mode(settings.vsync),
		frame_rate_limit   = settings.frame_rate_limit,
		asset_upload_budget_bytes = u64(settings.asset_upload_budget_bytes),
		asset_upload_budget_ms    = f64(settings.asset_upload_budget_ms),
		post = post_settings_sanitize(Post_Settings {
			exposure_mode  = Exposure_Mode(settings.exposure_mode),
			exposure_ev    = settings.exposure_ev,
			tonemap        = Tonemap_Mode(settings.tonemap),
			bloom          = settings.bloom,
			bloom_strength = settings.bloom_strength,
			ao_mode        = Ambient_Occlusion_Mode(settings.ao_mode),
			ao_radius      = settings.ao_radius,
			ao_intensity   = settings.ao_intensity,
			ao_power       = settings.ao_power,
			gtao_slices    = settings.gtao_slices,
			gtao_steps     = settings.gtao_steps,
			aa             = Anti_Aliasing_Mode(settings.aa),
			cmaa2_extra_sharpness = settings.cmaa2_extra_sharpness,
			cmaa2_geometry_edges = settings.cmaa2_geometry_edges,
			cmaa2_geometry_threshold = settings.cmaa2_geometry_threshold,
			cmaa2_edge_threshold = settings.cmaa2_edge_threshold,
			fog_density      = settings.fog_density,
			fog_falloff      = settings.fog_falloff,
			fog_base_height  = settings.fog_base_height,
			fog_start        = settings.fog_start,
			fog_max_distance = settings.fog_max_distance,
			fog_color        = settings.fog_color,
			fog_sun_scatter  = settings.fog_sun_scatter,
			fog_anisotropy   = settings.fog_anisotropy,
			color_saturation = settings.color_saturation,
			color_contrast   = settings.color_contrast,
			color_brightness = settings.color_brightness,
			color_gamma      = settings.color_gamma,
			color_tint       = settings.color_tint,
			vignette_intensity = settings.vignette_intensity,
			vignette_radius    = settings.vignette_radius,
			anti_gamma_black_floor = ANTI_GAMMA_BLACK_FLOOR_DEFAULT,
			anti_gamma_noise_strength = ANTI_GAMMA_NOISE_STRENGTH_DEFAULT,
			anti_gamma_noise_knee = ANTI_GAMMA_NOISE_KNEE_DEFAULT,
			nvg_overlay = false,
			nvg_preset = NVG_PRESET_DEFAULT,
			nvg_phosphor = NVG_PHOSPHOR_DEFAULT,
			nvg_gain = NVG_GAIN_DEFAULT,
			nvg_gain_nominal = NVG_GAIN_NOMINAL_DEFAULT,
			nvg_snr = NVG_SNR_DEFAULT,
			nvg_ebi_lux = NVG_EBI_LUX_DEFAULT,
			nvg_black_floor = NVG_BLACK_FLOOR_DEFAULT,
			nvg_output_max = NVG_OUTPUT_MAX_DEFAULT,
			nvg_autogate_knee = NVG_AUTOGATE_KNEE_DEFAULT,
			nvg_input_scale = NVG_INPUT_SCALE_DEFAULT,
			nvg_dc_input_max = NVG_DC_INPUT_MAX_DEFAULT,
			nvg_d_min = NVG_D_MIN_DEFAULT,
			nvg_tau_attack = NVG_TAU_ATTACK_DEFAULT,
			nvg_tau_release = NVG_TAU_RELEASE_DEFAULT,
			nvg_gate_noise = NVG_GATE_NOISE_DEFAULT,
			nvg_resolution_lp = NVG_RESOLUTION_LP_DEFAULT,
			nvg_decay_ms = NVG_DECAY_MS_DEFAULT,
			nvg_decay_slow_ms = NVG_DECAY_SLOW_MS_DEFAULT,
			nvg_decay_slow_mix = NVG_DECAY_SLOW_MIX_DEFAULT,
			nvg_ion_strike_sensitivity = NVG_ION_STRIKE_SENSITIVITY_DEFAULT,
			nvg_autogate_enabled = NVG_AUTOGATE_ENABLED_DEFAULT,
			nvg_gate_flicker = NVG_GATE_FLICKER_DEFAULT,
			nvg_flicker_hz = NVG_FLICKER_HZ_DEFAULT,
			nvg_gate_hunting = NVG_GATE_HUNTING_DEFAULT,
			nvg_bright_threshold = NVG_BRIGHT_THRESHOLD_DEFAULT,
			nvg_blackout_strength = NVG_BLACKOUT_STRENGTH_DEFAULT,
			nvg_halo_strength = NVG_HALO_STRENGTH_DEFAULT,
			nvg_fixed_pattern = NVG_FIXED_PATTERN_DEFAULT,
			nvg_grain_size = NVG_GRAIN_SIZE_DEFAULT,
			nvg_blemish_strength = NVG_BLEMISH_STRENGTH_DEFAULT,
			nvg_tube_mask_radius = NVG_TUBE_MASK_RADIUS_DEFAULT,
			nvg_tube_mask_softness = NVG_TUBE_MASK_SOFTNESS_DEFAULT,
			nvg_eye_adapt_seconds = NVG_EYE_ADAPT_SECONDS_DEFAULT,
			nvg_outside_darken = NVG_OUTSIDE_DARKEN_DEFAULT,
			nvg_afterimage_strength = NVG_AFTERIMAGE_STRENGTH_DEFAULT,
			thermal_mode = THERMAL_MODE_DEFAULT,
			thermal_polarity = THERMAL_POLARITY_DEFAULT,
			thermal_rect_enabled = false,
			thermal_rect = THERMAL_RECT_DEFAULT,
			thermal_color = THERMAL_COLOR_DEFAULT,
			thermal_outline_threshold = THERMAL_OUTLINE_THRESHOLD_DEFAULT,
			thermal_outline_thickness = THERMAL_OUTLINE_THICKNESS_DEFAULT,
			thermal_patrol_threshold = THERMAL_PATROL_THRESHOLD_DEFAULT,
			thermal_patrol_band = THERMAL_PATROL_BAND_DEFAULT,
			thermal_fusion_blend = THERMAL_FUSION_BLEND_DEFAULT,
			thermal_gain = THERMAL_GAIN_DEFAULT,
			thermal_misalignment = THERMAL_MISALIGNMENT_DEFAULT,
			thermal_misalignment_dir = THERMAL_MISALIGNMENT_DIR_DEFAULT,
			thermal_sensor_noise = THERMAL_SENSOR_NOISE_DEFAULT,
			thermal_column_noise = THERMAL_COLUMN_NOISE_DEFAULT,
			thermal_dead_pixels = THERMAL_DEAD_PIXELS_DEFAULT,
			thermal_nuc_interval = THERMAL_NUC_INTERVAL_DEFAULT,
			thermal_nuc_flash = THERMAL_NUC_FLASH_DEFAULT,
		}),
		particles_enabled = settings.particles_enabled,
		particle_budget   = settings.particle_budget,
		particle_quality  = settings.particle_quality,
		terrain_view_distance = settings.terrain_view_distance,
		terrain_lod_subdivide = settings.terrain_lod_subdivide,
		terrain_lod_bias      = 0,
		terrain_chunk_cells   = u32(max(settings.terrain_chunk_cells, 0)),
		ambient_light         = settings.ambient_light,
	}
	// Single view-distance authority: when terrain is drawn to a view distance the
	// fog far plane must not stop short of it or the far terrain reads as a void.
	if gpu_settings.terrain_view_distance > 0 &&
	   gpu_settings.terrain_quality != u8(Core.Terrain_Quality.Off) &&
	   gpu_settings.post.fog_max_distance < gpu_settings.terrain_view_distance {
		gpu_settings.post.fog_max_distance = gpu_settings.terrain_view_distance
	}
	renderer_apply_settings(gpu_settings)

	if !renderer_init(gpu_settings) {
		log.error("[Renderer] renderer_init failed")
		return false
	}

	log.infof(
		"[Renderer] activating — lodBias=%.3f lodCount=%d renderScale=%.2f shadowPcfTaps=%d uploadBudget=%d bytes / %.2f ms meshShaders=%v asyncComputeCull=%v depthPrepass=%v shadowCache=%v",
		settings.lod_bias,
		gpu_settings.lod_count,
		renderer_get_settings().render_scale,
		renderer_get_settings().shadow_pcf_taps,
		settings.asset_upload_budget_bytes,
		settings.asset_upload_budget_ms,
		gpu_settings.mesh_shaders,
		renderer_get_settings().async_compute_cull,
		renderer_get_settings().depth_prepass,
		renderer_get_settings().static_shadow_cache,
	)
	// Normally window_show_once runs from the first frame's pre-frame hook. If
	// BF_DAG is unavailable that hook never fires, so reveal here instead.
	if BF_GPU_STATE.module.gpu_complete == Core.EXTERNAL_NODE_HANDLE_INVALID {
		window_show_once()
	}
	return true
}

module_deactivate :: proc(ctx: ^Core.Lib_Context) {
	_ = ctx
	renderer_shutdown()
}

module_unload :: proc(ctx: ^Core.Lib_Context) {
	_ = ctx
	GPU_UI_BLOCK = nil
	window_destroy(&WINDOW_STATE_VALUE)
	unregister_gpu_backend()
	log.info("[Renderer] unloaded")
}

// Returns true if the BF_GPU_Mesh extension attached to the extension point at
// startup. Queried from the renderer's own registry, not a project setting.
detect_mesh_shaders_extension :: proc(ctx: ^Core.Lib_Context) -> bool {
	if ctx == nil do return false
	raw := Core.lib_context_query(
		ctx,
		Core.CORE_LIB_INTERFACE_SERVICE_REGISTRY,
		Core.SERVICE_REGISTRY_API_VERSION,
	)
	if raw == nil do return false
	reg := cast(^Core.Service_Registry)raw

	handle, found := Core.service_find(reg, RENDERER_EXTENSION_POINT_SERVICE_NAME)
	if !found do return false
	ep_raw := Core.service_get(reg, handle)
	if ep_raw == nil do return false
	ep := cast(^Renderer_Extension_Point)ep_raw

	return meshlet_extension_attached(ep)
}

// Returns true if BF_GPU_Mesh is currently attached; the renderer uses this to
// decide whether to build the meshlet (task + mesh) graphics pipeline.
@(private)
meshlet_extension_attached :: proc(ep: ^Renderer_Extension_Point) -> bool {
	if ep == nil do return false
	tracker := attached_extension_tracker(ep)
	return attached_extension_has(tracker, "BF_GPU_Mesh")
}

// Returns the most recently registered Meshlet_Pipeline_Descriptor pointer, or
// nil. The extension owns the descriptor's lifetime.
meshlet_pipeline_descriptor_get :: proc() -> rawptr {
	return MESHLET_PIPELINE_DESCRIPTOR_PTR
}
