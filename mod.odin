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

// Renderer_Extension_Point is the service extensions resolve at register time.
// Extensions pass a Renderer_Extension_Desc (from Extension.odin) and receive
// the generic host vtable in on_renderer_init. The point itself only owns
// registration bookkeeping; every feature hooks through the host.
Renderer_Extension_Point :: struct {
	api_version:          u32,
	register_extension:   proc(ep: ^Renderer_Extension_Point, desc: ^Renderer_Extension_Desc) -> bool,
	unregister_extension: proc(ep: ^Renderer_Extension_Point, name: cstring) -> bool,
}

// The engine-wide name of the service exposing Renderer_Extension_Point.
RENDERER_EXTENSION_POINT_SERVICE_NAME :: "Renderer.ExtensionPoint"

@(private)
renderer_ep_register_extension :: proc(
	ep: ^Renderer_Extension_Point,
	desc: ^Renderer_Extension_Desc,
) -> bool {
	_ = ep
	return extension_register(desc)
}

@(private)
renderer_ep_unregister_extension :: proc(ep: ^Renderer_Extension_Point, name: cstring) -> bool {
	_ = ep
	return extension_unregister(name)
}

// Allocates a Renderer_Extension_Point with the generic registration methods.
new_renderer_extension_point :: proc(allocator := context.allocator) -> ^Renderer_Extension_Point {
	ep := new(Renderer_Extension_Point, allocator)
	ep.api_version          = EXTENSION_ABI_VERSION
	ep.register_extension   = renderer_ep_register_extension
	ep.unregister_extension = renderer_ep_unregister_extension
	return ep
}

@(private)
destroy_renderer_extension_point :: proc(instance: rawptr) {
	if instance == nil do return
	free(cast(^Renderer_Extension_Point)instance, context.allocator)
}

// Returns the owned meshlet pipeline descriptor registered by BF_GPU_Mesh, or
// nil. The host clones the extension strings so the descriptor outlives any
// stack temporary on the extension side.
meshlet_pipeline_descriptor_get :: proc() -> rawptr {
	if !EXTENSION_HOST_STATE.meshlet_desc_valid do return nil
	return rawptr(&EXTENSION_HOST_STATE.meshlet_desc)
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
	// A DLL links its own Core: point the SDK service helpers at the host registry.
	if reg != nil do Core.engine_sdk_bind_registry(reg)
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
			sun_contact_shadows = false,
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

	// View distance is authored in world chunks. Older projects only stored the
	// metre value, so derive the chunk count from the project's chunk edge.
	chunk_edge: f32 = 0
	if ps := Core.project_settings_from_lib(ctx); ps != nil {
		chunk_edge = Core.spatial_chunk_edge(ps.spatial_settings.chunk_size, ps.spatial_settings.cell_size)
	}
	base_chunks := settings.terrain_view_distance_chunks
	if base_chunks <= 0 && chunk_edge > 0 && settings.terrain_view_distance > 0 {
		base_chunks = settings.terrain_view_distance / chunk_edge
	}

	gpu_settings := GPU_Runtime_Settings {
		mesh_shaders       = detect_mesh_shaders_extension(ctx),
		quality_preset     = settings.quality_preset,
		terrain_view_distance_chunks = base_chunks,
		terrain_view_chunk_edge = chunk_edge,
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
		sun_contact_shadows = settings.sun_contact_shadows,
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

// Returns true if the BF_GPU_Mesh extension registered itself at startup.
detect_mesh_shaders_extension :: proc(ctx: ^Core.Lib_Context) -> bool {
	_ = ctx
	return extension_is_registered("BF_GPU_Mesh")
}
