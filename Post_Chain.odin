// Post-processing chain: owns HDR, bloom, AO (GTAO or SSAO), LDR and exposure
// targets plus all post-geometry fullscreen pipelines. Records as one
// Frame_Recorder pass after geometry; HDR/bloom keep bindless indices across
// target recreation.

package BF_GPU

import "core:log"
import "core:math"
import "core:os"
import "core:strings"
import "../../Core"
import vma "../../dependencies/odin-vma"
import vk "vendor:vulkan"

// Aliases of the public SDK types so Renderer_Service can exchange them.
Exposure_Mode :: Core.Exposure_Mode
Tonemap_Mode :: Core.Tonemap_Mode
Anti_Aliasing_Mode :: Core.Anti_Aliasing_Mode
Ambient_Occlusion_Mode :: Core.Ambient_Occlusion_Mode

anti_aliasing_samples :: proc(mode: Anti_Aliasing_Mode) -> u32 {
	switch mode {
	case .Off, .Fxaa, .Smaa, .SmaaDepth, .Cmaa2: return 1
	case .Msaa2x, .Msaa2xSmaa: return 2
	case .Msaa4x, .Msaa4xSmaa: return 4
	}
	return 1
}

// Output-resolution LDR extent. An upscaled render extent composites at render
// resolution and lets FXAA/blit scale up; a supersampled (render_scale > 1)
// extent resolves down to swapchain size with box filtering inside composite.
post_chain_ldr_extent :: proc() -> vk.Extent2D {
	extent := vulkan_traditional_render_extent()
	swap_extent := BF_GPU_STATE.vulkan.swapchain.extent
	if swap_extent.width > 0 && swap_extent.height > 0 {
		extent.width = min(extent.width, swap_extent.width)
		extent.height = min(extent.height, swap_extent.height)
	}
	return extent
}

// Follows the traditional pass; collapses to 1 when MSAA target creation failed.
post_chain_msaa_samples :: proc() -> u32 {
	if BF_GPU_STATE.vulkan.post_chain.hdr_msaa.image == {} do return 1
	return vulkan_traditional_msaa_samples()
}

// Scene-referred colour format shared by HDR target, its MSAA sibling and
// geometry pipelines; B10G11R11 is used when filterable on this device.
post_chain_hdr_format :: proc() -> Image_Format {
	if vulkan_format_supports_hdr_target(.B10G11R11_UFLOAT_PACK32) do return .B10G11R11_Ufloat
	return .R16G16B16A16_Sfloat
}

// Resolved post-chain config mirroring Core.Renderer_Post_Settings.
Post_Settings :: struct {
	exposure_mode:  Exposure_Mode,
	exposure_ev:    f32,
	tonemap:        Tonemap_Mode,
	bloom:          bool,
	bloom_strength: f32,
	ao_mode:        Ambient_Occlusion_Mode,
	ao_radius:      f32,
	ao_intensity:   f32,
	ao_power:       f32,
	gtao_slices:    u32,
	gtao_steps:     u32,
	aa:             Anti_Aliasing_Mode,
	cmaa2_extra_sharpness: bool,
	cmaa2_geometry_edges: bool,
	cmaa2_geometry_threshold: f32,
	// Colour-edge detection threshold; see CMAA2_EDGE_* below.
	cmaa2_edge_threshold: f32,

	fog_density:      f32,
	fog_falloff:      f32,
	fog_base_height:  f32,
	fog_start:        f32,
	fog_max_distance: f32,
	fog_color:        [3]f32,
	fog_sun_scatter:  f32,
	fog_anisotropy:   f32,

	color_saturation:  f32,
	color_contrast:    f32,
	color_brightness:  f32,
	color_gamma:       f32,
	color_tint:        [3]f32,
	vignette_intensity: f32,
	vignette_radius:    f32,


}

// EV100 reference for manual exposure default.
DEFAULT_EXPOSURE_EV100 :: f32(2.0)


BLOOM_STRENGTH_DEFAULT :: f32(0.30)

// One-metre horizon radius avoids bleeding across a room; 4x7 half-res budget.
AO_RADIUS_DEFAULT :: f32(1.0)
AO_INTENSITY_DEFAULT :: f32(1.25)
AO_POWER_DEFAULT :: f32(1.0)
GTAO_SLICES_DEFAULT :: u32(4)
GTAO_STEPS_DEFAULT :: u32(7)

// Integrated-GPU budget: default 4x7x2 horizons = 56 fetches per half-res pixel
// is too heavy for shared-memory iGPUs; clamp to 2x5 unless the project asks
// for less. Discrete GPUs keep configured values.
GTAO_LOW_TIER_SLICES :: u32(2)
GTAO_LOW_TIER_STEPS  :: u32(5)

// Density 0 keeps post output unchanged until a project enables fog.
FOG_FALLOFF_DEFAULT :: f32(0.02)
FOG_MAX_DISTANCE_DEFAULT :: f32(500.0)
FOG_COLOR_DEFAULT :: [3]f32{0.55, 0.65, 0.82}
FOG_SUN_SCATTER_DEFAULT :: f32(1.0)
FOG_ANISOTROPY_DEFAULT :: Core.FOG_ANISOTROPY_DEFAULT

// Neutral values leave the composite unchanged.
COLOR_SATURATION_DEFAULT :: f32(1.0)
COLOR_CONTRAST_DEFAULT :: f32(1.0)
COLOR_BRIGHTNESS_DEFAULT :: f32(0.0)
COLOR_GAMMA_DEFAULT :: f32(1.0)
COLOR_TINT_DEFAULT :: [3]f32{1.0, 1.0, 1.0}
VIGNETTE_INTENSITY_DEFAULT :: f32(0.0)
VIGNETTE_RADIUS_DEFAULT :: f32(0.75)

// Relative depth jump (fraction of nearer depth) above which neighbours count
// as a silhouette; lower detects more edges (more AA, more halo risk).
CMAA2_GEOMETRY_THRESHOLD_DEFAULT :: f32(0.02)
CMAA2_GEOMETRY_THRESHOLD_MIN     :: f32(0.002)
CMAA2_GEOMETRY_THRESHOLD_MAX     :: f32(0.2)

// Main quality lever; Intel presets differ only here (LOW 0.15, MEDIUM 0.10,
// HIGH 0.07, ULTRA 0.05). Default ULTRA for most coalescing.
CMAA2_EDGE_THRESHOLD_DEFAULT :: f32(0.05)
CMAA2_EDGE_THRESHOLD_MIN     :: f32(0.02)
CMAA2_EDGE_THRESHOLD_MAX     :: f32(0.15)

post_settings_default :: #force_inline proc() -> Post_Settings {
	return Post_Settings {
		exposure_mode  = .Environment,
		exposure_ev    = DEFAULT_EXPOSURE_EV100,
		tonemap        = .Aces,
		bloom          = true,
		bloom_strength = BLOOM_STRENGTH_DEFAULT,
		ao_mode        = .GTAO,
		ao_radius      = AO_RADIUS_DEFAULT,
		ao_intensity   = AO_INTENSITY_DEFAULT,
		ao_power       = AO_POWER_DEFAULT,
		gtao_slices    = GTAO_SLICES_DEFAULT,
		gtao_steps     = GTAO_STEPS_DEFAULT,
		aa             = .Off,
		cmaa2_extra_sharpness = false,
		cmaa2_geometry_edges = false,
		cmaa2_geometry_threshold = CMAA2_GEOMETRY_THRESHOLD_DEFAULT,
		cmaa2_edge_threshold = CMAA2_EDGE_THRESHOLD_DEFAULT,
		fog_density      = 0.0,
		fog_falloff      = FOG_FALLOFF_DEFAULT,
		fog_base_height  = 0.0,
		fog_start        = 0.0,
		fog_max_distance = FOG_MAX_DISTANCE_DEFAULT,
		fog_color        = FOG_COLOR_DEFAULT,
		fog_sun_scatter  = FOG_SUN_SCATTER_DEFAULT,
		fog_anisotropy   = FOG_ANISOTROPY_DEFAULT,
		color_saturation = COLOR_SATURATION_DEFAULT,
		color_contrast   = COLOR_CONTRAST_DEFAULT,
		color_brightness = COLOR_BRIGHTNESS_DEFAULT,
		color_gamma      = COLOR_GAMMA_DEFAULT,
		color_tint       = COLOR_TINT_DEFAULT,
		vignette_intensity = VIGNETTE_INTENSITY_DEFAULT,
		vignette_radius    = VIGNETTE_RADIUS_DEFAULT,
	}
}

// Clamps shader-bound values so a hand-edited project.toml cannot degenerate.
post_settings_sanitize :: proc(settings: Post_Settings) -> Post_Settings {
	out := settings
	switch out.exposure_mode {
	case .Environment, .Manual, .Auto:
	case:
		out.exposure_mode = .Environment
	}
	switch out.tonemap {
	case .Aces, .Reinhard, .Neutral:
	case:
		out.tonemap = .Aces
	}
	switch out.aa {
		case .Off, .Fxaa, .Msaa2x, .Msaa4x, .Smaa, .SmaaDepth, .Cmaa2,
		     .Msaa2xSmaa, .Msaa4xSmaa:
		case:
			out.aa = .Off
		}
	if !(out.cmaa2_geometry_threshold > 0.0) do out.cmaa2_geometry_threshold = CMAA2_GEOMETRY_THRESHOLD_DEFAULT
	out.cmaa2_geometry_threshold = clamp(
		out.cmaa2_geometry_threshold,
		CMAA2_GEOMETRY_THRESHOLD_MIN,
		CMAA2_GEOMETRY_THRESHOLD_MAX,
	)
	if !(out.cmaa2_edge_threshold > 0.0) do out.cmaa2_edge_threshold = CMAA2_EDGE_THRESHOLD_DEFAULT
	out.cmaa2_edge_threshold = clamp(
		out.cmaa2_edge_threshold,
		CMAA2_EDGE_THRESHOLD_MIN,
		CMAA2_EDGE_THRESHOLD_MAX,
	)
	switch out.ao_mode {
	case .Off, .SSAO, .GTAO, .Cortao, .RTAO:
	case:
		out.ao_mode = .Off
	}
	if !(out.exposure_ev > -20.0 && out.exposure_ev < 40.0) do out.exposure_ev = DEFAULT_EXPOSURE_EV100
	if !(out.bloom_strength > 0.0) do out.bloom_strength = BLOOM_STRENGTH_DEFAULT
	out.bloom_strength = clamp(out.bloom_strength, 0.0, 4.0)
	if !(out.ao_radius > 0.0) do out.ao_radius = AO_RADIUS_DEFAULT
	out.ao_radius = clamp(out.ao_radius, 0.01, 50.0)
	if !(out.ao_intensity >= 0.0) do out.ao_intensity = AO_INTENSITY_DEFAULT
	out.ao_intensity = clamp(out.ao_intensity, 0.0, 4.0)
	if !(out.ao_power > 0.0) do out.ao_power = AO_POWER_DEFAULT
	out.ao_power = clamp(out.ao_power, 0.25, 4.0)
	if out.gtao_slices == 0 do out.gtao_slices = GTAO_SLICES_DEFAULT
	out.gtao_slices = clamp(out.gtao_slices, 1, 8)
	if out.gtao_steps == 0 do out.gtao_steps = GTAO_STEPS_DEFAULT
	out.gtao_steps = clamp(out.gtao_steps, 1, 12)
	if !(out.fog_density >= 0.0) do out.fog_density = 0.0
	out.fog_density = clamp(out.fog_density, 0.0, 1.0)
	if !(out.fog_falloff >= 0.0) do out.fog_falloff = FOG_FALLOFF_DEFAULT
	out.fog_falloff = clamp(out.fog_falloff, 0.0, 1.0)
	if !(out.fog_base_height > -1.0e6 && out.fog_base_height < 1.0e6) do out.fog_base_height = 0.0
	out.fog_base_height = clamp(out.fog_base_height, -1.0e5, 1.0e5)
	if !(out.fog_start >= 0.0) do out.fog_start = 0.0
	out.fog_start = clamp(out.fog_start, 0.0, 1.0e6)
	if !(out.fog_max_distance > 0.0) do out.fog_max_distance = FOG_MAX_DISTANCE_DEFAULT
	out.fog_max_distance = clamp(out.fog_max_distance, 1.0, 1.0e6)
	if out.fog_max_distance <= out.fog_start do out.fog_max_distance = out.fog_start + 1.0
	default_color := FOG_COLOR_DEFAULT
	for i in 0 ..< len(out.fog_color) {
		c := out.fog_color[i]
		if !(c >= 0.0 && c <= 1.0e4) do c = default_color[i]
		out.fog_color[i] = clamp(c, 0.0, 1.0e4)
	}
	if !(out.fog_sun_scatter >= 0.0) do out.fog_sun_scatter = FOG_SUN_SCATTER_DEFAULT
	out.fog_sun_scatter = clamp(out.fog_sun_scatter, 0.0, 100.0)
	if !(out.fog_anisotropy >= -0.95 && out.fog_anisotropy <= 0.95) do out.fog_anisotropy = FOG_ANISOTROPY_DEFAULT
	out.fog_anisotropy = clamp(out.fog_anisotropy, -0.95, 0.95)
	if !(out.color_saturation >= 0.0) do out.color_saturation = COLOR_SATURATION_DEFAULT
	out.color_saturation = clamp(out.color_saturation, 0.0, 4.0)
	if !(out.color_contrast >= 0.0) do out.color_contrast = COLOR_CONTRAST_DEFAULT
	out.color_contrast = clamp(out.color_contrast, 0.0, 4.0)
	if !(out.color_brightness >= -1.0) do out.color_brightness = COLOR_BRIGHTNESS_DEFAULT
	out.color_brightness = clamp(out.color_brightness, -1.0, 1.0)
	if !(out.color_gamma > 0.0) do out.color_gamma = COLOR_GAMMA_DEFAULT
	out.color_gamma = clamp(out.color_gamma, 0.1, 4.0)
	for i in 0 ..< len(out.color_tint) {
		c := out.color_tint[i]
		if !(c >= 0.0) do c = 1.0
		out.color_tint[i] = clamp(c, 0.0, 4.0)
	}
	if !(out.vignette_intensity >= 0.0) do out.vignette_intensity = VIGNETTE_INTENSITY_DEFAULT
	out.vignette_intensity = clamp(out.vignette_intensity, 0.0, 1.0)
	if !(out.vignette_radius >= 0.0) do out.vignette_radius = VIGNETTE_RADIUS_DEFAULT
	out.vignette_radius = clamp(out.vignette_radius, 0.0, 0.99)
	return out
}

// post_settings_for_profile applies the hardware profile's post-feature guards.
// Low-tier devices skip the SMAA depth silhouette pass and the CORTAO/LUT AO
// path regardless of the requested preset.
post_settings_for_profile :: proc(settings: Post_Settings) -> Post_Settings {
	out := settings
	if gpu_low_tier() {
		if out.aa == .SmaaDepth do out.aa = .Smaa
		if out.ao_mode == .Cortao do out.ao_mode = .GTAO
		out.gtao_slices = min(out.gtao_slices, GTAO_LOW_TIER_SLICES)
		out.gtao_steps = min(out.gtao_steps, GTAO_LOW_TIER_STEPS)
	}
	if out.ao_mode == .RTAO && (gpu_low_tier() || !vulkan_rtao_supported()) {
		out.ao_mode = .GTAO
	}
	return out
}

// ISO-100 photographic mapping: exposure = 1 / (1.2 * 2^EV100).
post_exposure_from_ev100 :: proc(ev100: f32) -> f32 {
	ev := clamp(ev100, -20.0, 40.0)
	return 1.0 / max(1.2 * math.pow(f32(2.0), ev), 1.0e-6)
}


post_settings_from_core :: proc(settings: Core.Renderer_Post_Settings) -> Post_Settings {
	return post_settings_sanitize(Post_Settings {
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
	})
}

post_settings_to_core :: proc(settings: Post_Settings) -> Core.Renderer_Post_Settings {
	return Core.Renderer_Post_Settings {
		exposure_mode  = Core.Exposure_Mode(settings.exposure_mode),
		exposure_ev    = settings.exposure_ev,
		tonemap        = Core.Tonemap_Mode(settings.tonemap),
		bloom          = settings.bloom,
		bloom_strength = settings.bloom_strength,
		ao_mode        = Core.Ambient_Occlusion_Mode(settings.ao_mode),
		ao_radius      = settings.ao_radius,
		ao_intensity   = settings.ao_intensity,
		ao_power       = settings.ao_power,
		gtao_slices    = settings.gtao_slices,
		gtao_steps     = settings.gtao_steps,
		aa             = Core.Anti_Aliasing_Mode(settings.aa),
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
	}
}


// One colour image with its view, handle and last recorded layout.
Post_Target :: struct {
	image:  vk.Image,
	view:   vk.ImageView,
	handle: Gpu_Image_Handle,
	format: vk.Format,
	layout: vk.ImageLayout,
	extent: vk.Extent2D,
}

Post_Chain_State :: struct {
	pipeline_sky:        rawptr,
	pipeline_editor_grid:rawptr,
	pipeline_bloom:      rawptr,
	pipeline_composite:  rawptr,
	pipeline_ssao:       rawptr,
	pipeline_gtao:       rawptr,
	pipeline_gtao_denoise: rawptr,
	pipeline_fxaa:       rawptr,
	pipeline_exposure_histogram: rawptr,
	pipeline_exposure_adapt:     rawptr,
	pipeline_froxel:             rawptr,
	pipeline_froxel_filter:      rawptr,
	pipeline_froxel_integrate:   rawptr,
	pipeline_precip:             rawptr,
	pipeline_godrays:            rawptr,
	pipeline_analytic_fog:       rawptr,
	pipeline_sun_contact:        rawptr,
	pipeline_sun_contact_filter: rawptr,

	post_vertex_shader:    rawptr,
	post_sky_shader:       rawptr,
	post_editor_grid_shader:rawptr,
	post_bloom_shader:     rawptr,
	post_composite_shader: rawptr,
	post_ssao_shader:      rawptr,
	post_gtao_shader:      rawptr,
	post_gtao_denoise_shader: rawptr,
	post_fxaa_shader:      rawptr,
	post_exposure_histogram_shader: rawptr,
	post_exposure_adapt_shader:     rawptr,
	post_froxel_shader:             rawptr,
	post_froxel_filter_shader:      rawptr,
	post_froxel_integrate_shader:   rawptr,
	post_precip_vert_shader:        rawptr,
	post_precip_frag_shader:        rawptr,
	post_godrays_shader:            rawptr,
	post_analytic_fog_shader:       rawptr,
	post_sun_contact_shader:        rawptr,
	post_sun_contact_filter_shader: rawptr,

	// HDR and bloom are bindless; AO, AO raw, LDR, Hi-Z and shadow are sampled
	// through the chain's static descriptor set.
	hdr:      Post_Target,
	bloom:    Post_Target,
	// Precipitation is composited after AO so occlusion only darkens geometry.
	precip:   Post_Target,
	ao:       Post_Target,
	ao_raw:   Post_Target,
	ldr:      Post_Target,
	// Half-res screen-space god rays: mask target and radial-blurred result.
	godray_mask: Post_Target,
	godray:      Post_Target,
	// Full-res analytic height-fog target (rgb = in-scatter, a = transmittance).
	fog: Post_Target,
	// Sun screen-space contact-shadow march result and its filtered copy sampled
	// by the traditional shading pass. Only populated above the low tier.
	sun_contact_raw: Post_Target,
	sun_contact:     Post_Target,
	// Per-slot static-set variant with binding 19 redirected off the
	// precipitation overlay, used while that overlay is the render target.
	// Bindings 15/16 are redirected off the god-ray targets as well, so the
	// mask pass can use this set while it renders into godray_mask.
	post_aux_sets: [POST_STATIC_SET_COUNT]vk.DescriptorSet,
	// Per-slot static-set variant with binding 15 redirected off the god-ray
	// result, used by the blur pass while it renders into godray.
	post_godray_sets: [POST_STATIC_SET_COUNT]vk.DescriptorSet,
	// Empty when anti-aliasing is not an Msaa* mode or sample count is unsupported.
	// Traditional pass renders into it and resolves into `hdr`.
	hdr_msaa: Post_Target,
	// Debug overdraw target (R16_UNORM, additive); DEBUG only.
	overdraw: Post_Target,
	// Full-res R8 leaf-card mask written by the Hi-Z depth prepass (0/1) and
	// sampled by the composite to route screen-space AO off foliage leaves.
	foliage_mask: Post_Target,

	// Internal render extent (swapchain extent scaled by render_scale).
	render_extent: vk.Extent2D,

	post_sampler: Gpu_Sampler_Handle,
	// Nearest/clamp sampler: depth formats need not support linear filtering.
	post_depth_sampler: Gpu_Sampler_Handle,

	// One static combined-sampler set per frame in flight. Bindings:
	//   0 HDR, 1 bloom, 2 environment sky, 3 scene depth, 4 AO, 5 LDR, 6 raw AO,
	//   7 Hi-Z pyramid, 8 shadow map, 9 overdraw, 10 transmittance LUT,
	//   11 multiscatter LUT, 12 sky-view LUT, 13 aerial-perspective volume,
	//   14 dynamic shadow map, 15 god-ray colour, 16 god-ray mask,
	//   17 analytic height fog, 18 sun contact-shadow raw, 19 precipitation
	//   overlay, 20 foliage leaf mask.
	post_static_layout: vk.DescriptorSetLayout,
	post_static_pool:   vk.DescriptorPool,
	post_sets:          [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSet,
	post_env_valid:     bool,

	// One-time seed uploads for auto-exposure.
	exposure_seeded:    bool,

	// Volumetric fog grids: Froxel.comp writes the raw grid, FroxelFilter.comp
	// writes the spatially filtered grid sampled by Composite, and
	// FroxelIntegrate integrates the filtered grid in place.
	froxel_grid:          Vulkan_Buffer,
	froxel_grid_addr:     u64,
	froxel_filtered:      Vulkan_Buffer,
	froxel_filtered_addr: u64,

	// Hillaire atmosphere LUTs + compute bakes (Atmosphere.odin).
	atmosphere:         Atmosphere_State,
	// CORTAO occlusion targets, descriptors and pipelines (Cortao.odin).
	cortao:             Cortao_State,
	// Hardware ray-traced AO targets, TLAS/BLAS state and pipelines (Rtao.odin).
	rtao:               Rtao_State,

	// Cached descriptor bindings; sets are only rewritten when a target view,
	// sampler or layout actually changes.
	set_cache_valid: [POST_STATIC_SET_COUNT]bool,
	post_set_cache:  [POST_STATIC_SET_COUNT][POST_STATIC_BINDING_COUNT]vk.DescriptorImageInfo,

	initialized: bool,
}

POST_STATIC_SET_COUNT :: MAX_FRAMES_IN_FLIGHT
// Bindings 0..20: scene targets, environment, depth, AO, LDR, Hi-Z, static
// shadow, overdraw, the four atmosphere LUTs, the dynamic shadow map, the two
// half-res god-ray targets, the analytic height-fog target, the sun
// contact-shadow raw target, the precipitation overlay and the foliage leaf
// mask. Extension post effects sample their own targets through bindless.
POST_STATIC_BINDING_COUNT :: 21

// Froxel grid dimensions. The buffer is 128 * 72 * 64 * RGBA16F (~9 MiB).
FROXEL_GRID_WIDTH  :: u32(128)
FROXEL_GRID_HEIGHT :: u32(72)
FROXEL_GRID_SLICES :: u32(64)

// Mirrors Shaders/Includes/PushConstants/PostPassPC.glsl.
// Colour grading and the shadow cascade address live in FrameGlobalContext;
// the block stays 48 bytes so the single post set layout fits the small-layout
// budget.
PC_Post_Pass :: struct {
	frame_global_context_buffer_addr: u64,
	exposure_state_buffer_addr:       u64,
	src_texture:                      u32,
	aux_texture:                      u32,
	param:                            f32,
	param2:                           f32,
	exposure:                         f32,
	tonemap:                          u32,
	flags:                            u32,
	// Core.Debug_View ordinal composite branches on (0 = Off).
	debug_view:                       u32,
}

#assert(size_of(PC_Post_Pass) == 48)

// Push-constant block shared by the exposure histogram / adaptation compute pair.
PC_Exposure :: struct {
	frame_global_context_buffer_addr: u64,
	histogram_buffer_addr:            u64,
	exposure_state_buffer_addr:       u64,
	src_texture:                      u32,
	exposure_ev:                      f32,
	dt:                               f32,
	_pad:                             u32,
}

#assert(size_of(PC_Exposure) == 40)

// Push constants for the froxel fog compute pass.
PC_Froxel :: struct {
	frame_global_context_buffer_addr: u64,
	froxel_buffer_addr:               u64,
	width:                            u32,
	height:                           u32,
	slices:                           u32,
	near_z:                           f32,
	far_z:                            f32,
	_pad:                             u32,
}

#assert(size_of(PC_Froxel) == 40)

// Spatial froxel filter push constants; matches FroxelFilter.comp.
PC_FroxelFilter :: struct {
	src_addr: u64,
	dst_addr: u64,
	strength: f32,
	_pad:     u32,
}

#assert(size_of(PC_FroxelFilter) == 24)

// Precipitation billboard push constants: mode 0 draws the camera-wrapped
// rain/snow volume, mode 1 draws ground splash ripples. Matches Precip.vert/frag.
PC_Precip :: struct {
	frame_global_context_buffer_addr: u64,
	mode:                             u32,
	_pad:                             u32,
}

#assert(size_of(PC_Precip) == 16)

// Front-to-back froxel column integration push constants.
PC_FroxelIntegrate :: struct {
	grid_addr: u64,
	width:     u32,
	height:    u32,
	slices:    u32,
	_pad:      u32,
}

#assert(size_of(PC_FroxelIntegrate) == 24)

// Dedicated smaller block for the GTAO and GTAO-denoise fragment passes.
PC_GTAO :: struct {
	frame_global_context_buffer_addr: u64,
	radius:                           f32,
	intensity:                        f32,
	power:                            f32,
	slices:                           u32,
	steps:                            u32,
	_pad:                             u32,
}

#assert(size_of(PC_GTAO) == 32)

// Push constants for the sun screen-space contact-shadow march and filter.
PC_SunContact :: struct {
	frame_global_context_buffer_addr: u64,
	surface_thickness:                f32,
	bilinear_threshold:               f32,
	strength:                         f32,
	fade_samples:                     f32,
	steps:                            u32,
	_pad:                             u32,
}

#assert(size_of(PC_SunContact) == 32)

// Tunables for the contact-shadow march. Thickness is a fraction of the
// remaining non-linear depth (Bend Studio's SurfaceThickness); the sample
// budget is lower than the reference's 60 because this fragment pass has no
// wavefront-shared sample reuse. See SunContact.frag.
SUN_CONTACT_SURFACE_THICKNESS   :: f32(0.005)
SUN_CONTACT_BILINEAR_THRESHOLD  :: f32(0.02)
SUN_CONTACT_STRENGTH            :: f32(1.0)
SUN_CONTACT_FADE_SAMPLES        :: f32(8.0)
SUN_CONTACT_STEPS               :: u32(32)

// Flags carried in PC_Post_Pass.flags.
POST_FLAG_DEBUG_AO      :: u32(1 << 0)
POST_FLAG_DEBUG_BLOOM   :: u32(1 << 1)
POST_FLAG_AO_ACTIVE     :: u32(1 << 2)
POST_FLAG_BLOOM_ACTIVE  :: u32(1 << 3)
POST_FLAG_FXAA_LOW      :: u32(1 << 4)
POST_FLAG_FXAA_SHARPEN_ONLY :: u32(1 << 5)
POST_FLAG_GODRAYS_ACTIVE :: u32(1 << 6)
POST_FLAG_ANALYTIC_FOG_ACTIVE :: u32(1 << 7)
POST_FLAG_PRECIP_TARGET_ACTIVE :: u32(1 << 8)
// FXAA upscale sharpening pass (uses the fixed 0.35 RCAS-style strength).
POST_FLAG_FXAA_SHARPEN :: u32(1 << 9)
// Leaf mask holds this frame's foliage pixels; skip screen-space AO on leaves.
POST_FLAG_AO_FOLIAGE_ROUTE :: u32(1 << 10)

// BF_GPU_AO_FOLIAGE_ROUTE=0 keeps multiplying screen-space AO over leaf cards for
// same-build A/B runs.
@(private)
AO_FOLIAGE_ROUTE_READ: bool
@(private)
AO_FOLIAGE_ROUTE_ENABLED: bool

post_ao_foliage_route_enabled :: proc() -> bool {
	if !AO_FOLIAGE_ROUTE_READ {
		AO_FOLIAGE_ROUTE_READ = true
		AO_FOLIAGE_ROUTE_ENABLED = true
		if raw := os.get_env_alloc("BF_GPU_AO_FOLIAGE_ROUTE", context.temp_allocator); len(raw) > 0 {
			v := strings.to_lower(strings.trim_space(raw), context.temp_allocator)
			AO_FOLIAGE_ROUTE_ENABLED = !(v == "0" || v == "off" || v == "false")
		}
	}
	return AO_FOLIAGE_ROUTE_ENABLED
}

// Precip instanced billboard budgets (rain/sleet/snow share the budget; snow
// uses fewer, larger flakes). Storm headroom lets heavy storms thicken rain.
WEATHER_PRECIP_MAX_INSTANCES :: u32(16384)
WEATHER_PRECIP_LOW_TIER_INSTANCES :: u32(3072)
WEATHER_PRECIP_SPLASH_MAX_INSTANCES :: u32(1536)
WEATHER_PRECIP_PUDDLE_RIPPLE_MAX_INSTANCES :: u32(512)

// weather_precip_splash_count scales the upward impact splash billboards with
// the same intensity/storm density curve as the volume drops. Low tier skips
// them entirely.
weather_precip_splash_count :: proc(
	precip_type: u32,
	intensity: f32,
	low_tier: bool,
	storm: f32 = 1.0,
) -> u32 {
	if low_tier do return 0
	if precip_type != u32(Core.Precip_Type.Rain) &&
	   precip_type != u32(Core.Precip_Type.Sleet) &&
	   precip_type != u32(Core.Precip_Type.Hail) {
		return 0
	}
	if !(intensity > 0.15) do return 0
	scale := f32(math.pow(f64(clamp(intensity, 0.0, 1.0)), 0.75)) *
		(0.55 + 0.45 * clamp(storm, 0.0, 1.0))
	count := u32(math.ceil(f32(WEATHER_PRECIP_SPLASH_MAX_INSTANCES) * clamp(scale, 0.0, 1.0)))
	return max(count, u32(16))
}

// weather_precip_puddle_ripple_count budgets the flat standing-water ripple
// rings with the same intensity/storm curve; the vertex shader gates every
// ring on the puddle mask.
weather_precip_puddle_ripple_count :: proc(
	precip_type: u32,
	intensity: f32,
	low_tier: bool,
	storm: f32 = 1.0,
) -> u32 {
	if low_tier do return 0
	if precip_type != u32(Core.Precip_Type.Rain) &&
	   precip_type != u32(Core.Precip_Type.Sleet) &&
	   precip_type != u32(Core.Precip_Type.Hail) {
		return 0
	}
	if !(intensity > 0.15) do return 0
	scale := f32(math.pow(f64(clamp(intensity, 0.0, 1.0)), 0.75)) *
		(0.55 + 0.45 * clamp(storm, 0.0, 1.0))
	count := u32(math.ceil(f32(WEATHER_PRECIP_PUDDLE_RIPPLE_MAX_INSTANCES) * clamp(scale, 0.0, 1.0)))
	return max(count, u32(8))
}

// weather_precip_instance_count scales the procedural precip draw to the day's
// precipitation intensity, storm strength and the active quality tier. Storms
// claim extra headroom so heavy rain thickens instead of forming uniform
// sheets; the base draw stays moderate.
weather_precip_instance_count :: proc(
	precip_type: u32,
	intensity: f32,
	storm: f32,
	low_tier: bool,
) -> u32 {
	if precip_type == u32(Core.Precip_Type.None) || precip_type == u32(Core.Precip_Type.Dust) {
		return 0
	}
	if !(intensity > 0.0) do return 0
	cap := low_tier ? WEATHER_PRECIP_LOW_TIER_INSTANCES : WEATHER_PRECIP_MAX_INSTANCES
	if precip_type == u32(Core.Precip_Type.Snow) do cap = cap * 2 / 3
	if precip_type == u32(Core.Precip_Type.Hail) do cap = cap * 3 / 4
	// Sub-linear intensity keeps light rain visible while storm strength claims
	// the full budget, so worsening weather thickens the sheet noticeably.
	scale := f32(math.pow(f64(clamp(intensity, 0.0, 1.0)), 0.75)) *
		(0.55 + 0.45 * clamp(storm, 0.0, 1.0))
	count := u32(math.ceil(f32(cap) * clamp(scale, 0.0, 1.0)))
	return max(count, u32(32))
}


vulkan_post_chain_initialized :: proc() -> bool {
	return BF_GPU_STATE.vulkan.post_chain.initialized
}

// Called from vulkan_traditional_init after the depth attachment exists.
vulkan_post_chain_init :: proc() -> bool {
	st := &BF_GPU_STATE.vulkan.post_chain
	if st.initialized do return true
	if BF_GPU_STATE.vulkan.device == nil || BF_GPU_STATE.vulkan.swapchain.handle == {} {
		log.error("[BF_GPU/Vulkan] post chain init before device / swapchain creation")
		return false
	}
	if !vulkan_descriptor_initialized() {
		log.error("[BF_GPU/Vulkan] post chain init before descriptor model init")
		return false
	}

	if !post_chain_create_static() {
		log.error("[BF_GPU/Vulkan] post chain: static bindings creation failed")
		return false
	}
	if !post_chain_create_targets(true) {
		log.error("[BF_GPU/Vulkan] post chain: target creation failed")
		vulkan_post_chain_shutdown()
		return false
	}
	if !post_chain_build_pipelines() {
		log.error("[BF_GPU/Vulkan] post chain: pipeline build failed")
		vulkan_post_chain_shutdown()
		return false
	}
	// Froxel grid storage buffer: one allocation, written by Froxel.comp and read
	// by Composite through a buffer_reference.
	froxel_size := vk.DeviceSize(FROXEL_GRID_WIDTH) * vk.DeviceSize(FROXEL_GRID_HEIGHT) * vk.DeviceSize(FROXEL_GRID_SLICES) * vk.DeviceSize(size_of([4]f32))
	if grid, grid_ok := vulkan_create_buffer(froxel_size, {.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS}, .GPU_ONLY); grid_ok {
		st.froxel_grid = grid
		st.froxel_grid_addr = u64(grid.device_address)
		vulkan_diag_set_object_name(u64(grid.buffer), .BUFFER, "Post.Froxel.Grid")
	}
	if filtered, filtered_ok := vulkan_create_buffer(froxel_size, {.STORAGE_BUFFER, .SHADER_DEVICE_ADDRESS}, .GPU_ONLY); filtered_ok {
		st.froxel_filtered = filtered
		st.froxel_filtered_addr = u64(filtered.device_address)
		vulkan_diag_set_object_name(u64(filtered.buffer), .BUFFER, "Post.Froxel.Filtered")
	}
	if !vulkan_atmosphere_init() {
		log.warn("[BF_GPU/Vulkan] post chain: atmosphere LUTs unavailable; procedural sky disabled")
	}
	// CORTAO is optional; on low-tier devices or unsupported formats the AO
	// mode falls back to GTAO without touching geometry pipelines.
	_ = vulkan_cortao_init()
	// RTAO is optional; without hardware ray-query support it reports
	// unavailable and the AO mode falls back to GTAO.
	_ = vulkan_rtao_init()
	post_chain_seed_exposure()

	// Spatial pass over LDR, resident after init; switching AA modes needs no
	// rebuild. Failure disables SMAA.
	if !vulkan_smaa_init() {
		log.warn("[BF_GPU/Vulkan] post chain: SMAA unavailable")
	}
	// Likewise resident for Fxaa/Smaa/Cmaa2 switching.
	if !vulkan_cmaa2_init() {
		log.warn("[BF_GPU/Vulkan] post chain: CMAA2 unavailable")
	}

	st.initialized = true
	log.infof(
		"[BF_GPU/Vulkan] post chain ready: hdr=%dx%d bloom=%dx%d ao=%dx%d ldr=%dx%d",
		st.render_extent.width, st.render_extent.height,
		st.bloom.extent.width, st.bloom.extent.height,
		st.ao.extent.width, st.ao.extent.height,
		st.ldr.extent.width, st.ldr.extent.height,
	)
	return true
}

vulkan_post_chain_shutdown :: proc() {
	st := &BF_GPU_STATE.vulkan.post_chain
	vulkan_smaa_shutdown()
	vulkan_cmaa2_shutdown()
	vulkan_cortao_shutdown()
	vulkan_rtao_shutdown()
	// A partially initialized chain may still own targets / pipelines.
	post_chain_destroy_pipelines()
	post_chain_destroy_targets(false)
	post_chain_destroy_static()
	vulkan_atmosphere_shutdown()
	if st.froxel_grid.buffer != {} do vulkan_destroy_buffer_now(&st.froxel_grid)
	if st.froxel_filtered.buffer != {} do vulkan_destroy_buffer_now(&st.froxel_filtered)
	st^ = {}
}

// Reallocates every extent-bound target; bindless indices transfer to the new
// images, so shader-side indices stay stable across resize.
vulkan_post_chain_recreate :: proc() {
	st := &BF_GPU_STATE.vulkan.post_chain
	if !st.initialized do return

	old_hdr := st.hdr.handle
	old_bloom := st.bloom.handle
	old_ldr := st.ldr.handle
	vulkan_cortao_destroy_targets()
	vulkan_rtao_destroy_targets()
	post_chain_destroy_targets(true)
	if !post_chain_create_targets(false) {
		log.error("[BF_GPU/Vulkan] post chain: target recreation failed")
		// Drop stale bindless slots; the chain records without post effects until
		// the next successful recreation.
		if old_hdr != Gpu_Image_Handle(0) do vulkan_descriptor_unbind_texture(old_hdr)
		if old_bloom != Gpu_Image_Handle(0) do vulkan_descriptor_unbind_texture(old_bloom)
		if old_ldr != Gpu_Image_Handle(0) do vulkan_descriptor_unbind_texture(old_ldr)
		// SMAA/CMAA2 descriptors referenced the old LDR view.
		vulkan_smaa_shutdown()
		vulkan_cmaa2_shutdown()
		return
	}

	// Rebind SMAA intermediates + LDR view; give a failed/never-initialized
	// module a fresh start.
	if SMAA_STATE.initialized {
		vulkan_smaa_recreate()
	} else {
		_ = vulkan_smaa_init()
	}

	if CMAA2_STATE.initialized {
		vulkan_cmaa2_recreate()
	} else {
		_ = vulkan_cmaa2_init()
	}

	// Re-registering makes the new views visible to the bindless sets.
	post_chain_rebind_target(&st.hdr, old_hdr)
	post_chain_rebind_target(&st.bloom, old_bloom)
	post_chain_rebind_target(&st.ldr, old_ldr)

	// CORTAO rebuilds its extent-bound packed/raw targets and re-points its
	// descriptor set at the new AO view.
	vulkan_cortao_recreate_targets()
	// RTAO rebuilds its packed/raw/out targets and re-points its descriptors.
	vulkan_rtao_recreate_targets()
}

// Recreates only the multisampled colour target for the current geometry sample
// count, leaving other targets and handles untouched.
vulkan_post_chain_rebuild_msaa_target :: proc() {
	st := &BF_GPU_STATE.vulkan.post_chain
	if !st.initialized do return
	post_chain_destroy_target(&st.hdr_msaa)

	samples := vulkan_traditional_msaa_samples()
	if samples <= 1 do return
	extent := vulkan_traditional_render_extent()
	created, ok := post_chain_create_target(
		post_chain_hdr_format(),
		Image_Extent_2D{width = extent.width, height = extent.height},
		{.Color_Attachment, .Sampled},
		"Post.HDR_MSAA",
		samples,
	)
	if !ok {
		log.warn("[BF_GPU/Vulkan] post chain: MSAA colour target unavailable; single-sample fallback")
		return
	}
	st.hdr_msaa = created
}

// Rebuilds the sky pipeline after a live sample-count change; shaders, layout
// and sets survive.
vulkan_post_chain_rebuild_sky_pipeline :: proc() {
	st := &BF_GPU_STATE.vulkan.post_chain
	if !st.initialized do return
	if st.pipeline_sky != nil {
		vulkan_backend_destroy_pipeline_impl(st.pipeline_sky)
		st.pipeline_sky = nil
	}
	st.pipeline_sky = post_chain_build_sky_pipeline(st.post_vertex_shader, st.post_sky_shader)
	if st.pipeline_sky == nil {
		log.warn("[BF_GPU/Vulkan] post chain: sky pipeline rebuild failed")
	}
	if st.pipeline_editor_grid != nil {
		vulkan_backend_destroy_pipeline_impl(st.pipeline_editor_grid)
		st.pipeline_editor_grid = nil
	}
	st.pipeline_editor_grid = post_chain_build_editor_grid_pipeline(
		st.post_vertex_shader, st.post_editor_grid_shader,
	)
	if st.pipeline_editor_grid == nil {
		log.warn("[BF_GPU/Vulkan] post chain: editor grid pipeline rebuild failed")
	}
}


@(private)
post_chain_create_targets :: proc(register_bindless: bool) -> bool {
	st := &BF_GPU_STATE.vulkan.post_chain
	extent := vulkan_traditional_render_extent()
	if extent.width == 0 || extent.height == 0 do return false

	hdr_format := post_chain_hdr_format()
	hdr, hdr_ok := post_chain_create_target(
		hdr_format,
		Image_Extent_2D{width = extent.width, height = extent.height},
		{.Color_Attachment, .Sampled},
		"Post.HDR",
	)
	if !hdr_ok do return false

	bloom_divisor := u32(gpu_low_tier() ? 8 : 4)
	bloom_extent := Image_Extent_2D {
		width  = max(1, extent.width / bloom_divisor),
		height = max(1, extent.height / bloom_divisor),
	}
	bloom, bloom_ok := post_chain_create_target(hdr_format, bloom_extent, {.Color_Attachment, .Sampled}, "Post.Bloom")
	if !bloom_ok {
		post_chain_destroy_target(&hdr)
		return false
	}

	ao_extent := Image_Extent_2D {
		width  = max(1, extent.width / 2),
		height = max(1, extent.height / 2),
	}
	// AO stays a pure color/sampled target; CORTAO writes its own storage
	// target and the composite still samples the active result as AO.
	ao_usage := Image_Usage{.Color_Attachment, .Sampled}
	ao, ao_ok := post_chain_create_target(.R8_Unorm, ao_extent, ao_usage, "Post.AO")
	if !ao_ok {
		post_chain_destroy_target(&bloom)
		post_chain_destroy_target(&hdr)
		return false
	}

	// Raw GTAO feeds denoise; composite samples the denoised target. SSAO writes
	// ao directly. Raw target also carries view-space normal (gba).
	ao_raw, ao_raw_ok := post_chain_create_target(.R8G8B8A8_Unorm, ao_extent, {.Color_Attachment, .Sampled}, "Post.AO_Raw")
	if !ao_raw_ok {
		log.warn("[BF_GPU/Vulkan] post chain: GTAO raw target unavailable; GTAO disabled")
	}

	// Half-res screen-space god-ray mask and blurred result (optional). Low tier
	// never records the pass, so skip the targets and their memory.
	godray_mask, godray: Post_Target
	if !gpu_low_tier() {
		gm, gm_ok := post_chain_create_target(
			hdr_format, ao_extent, {.Color_Attachment, .Sampled}, "Post.Godray.Mask")
		g, g_ok := post_chain_create_target(
			hdr_format, ao_extent, {.Color_Attachment, .Sampled}, "Post.Godray")
		godray_mask, godray = gm, g
		if !gm_ok || !g_ok {
			log.warn("[BF_GPU/Vulkan] post chain: god-ray targets unavailable; god rays disabled")
			post_chain_destroy_target(&godray_mask)
			post_chain_destroy_target(&godray)
			godray_mask = {}
			godray = {}
		}
	}

	ldr_format := vk_to_image_format(BF_GPU_STATE.vulkan.swapchain.format)
	ldr_extent := post_chain_ldr_extent()
	ldr, ldr_ok := Post_Target{}, false
	if ldr_format != .Undefined {
		ldr, ldr_ok = post_chain_create_target(
			ldr_format,
			Image_Extent_2D{width = ldr_extent.width, height = ldr_extent.height},
			{.Color_Attachment, .Sampled, .Transfer_Src, .Transfer_Dst},
			"Post.LDR",
		)
	}
	if !ldr_ok {
		// Without it AA and scaled upscaling are disabled; composite writes
		// the swapchain directly.
		log.warn("[BF_GPU/Vulkan] post chain: LDR target unavailable; AA and scaled present disabled")
	}

	// Sample count is owned by the traditional pass (which creates the matching
	// depth attachment); this target mirrors it.
	hdr_msaa := Post_Target{}
	if VULKAN_TRADITIONAL_STATE.msaa_samples > 1 {
		created, ok := post_chain_create_target(
			hdr_format,
			Image_Extent_2D{width = extent.width, height = extent.height},
			{.Color_Attachment, .Sampled},
			"Post.HDR_MSAA",
			VULKAN_TRADITIONAL_STATE.msaa_samples,
		)
		if ok {
			hdr_msaa = created
		} else {
			log.warn("[BF_GPU/Vulkan] post chain: MSAA colour target unavailable; falling back to single-sample")
		}
	}

	// Leaf-card mask for AO routing; failure simply keeps screen-space AO on
	// foliage (the composite flag stays clear).
	foliage_mask := Post_Target{}
	if target, ok := post_chain_create_target(
		.R8_Unorm,
		Image_Extent_2D{width = extent.width, height = extent.height},
		{.Color_Attachment, .Sampled},
		"Post.FoliageMask",
	); ok {
		foliage_mask = target
	} else {
		log.warn("[BF_GPU/Vulkan] post chain: foliage leaf mask target unavailable; AO routing disabled")
	}

	// Optional and DEBUG-only; failure disables the Overdraw view.
	overdraw := Post_Target{}
	when ODIN_DEBUG {
		if target, ok := post_chain_create_target(
			.R16_Unorm,
			Image_Extent_2D{width = extent.width, height = extent.height},
			{.Color_Attachment, .Sampled},
			"Post.Overdraw",
		); ok {
			overdraw = target
		} else {
			log.warn("[BF_GPU/Vulkan] post chain: debug overdraw target unavailable")
		}
	}

	// Precipitation overlay composited after AO; low tier draws precipitation
	// directly into HDR (the fallback path) to save a full-res target. Alpha is
	// the overlay's coverage mask, so the overlay target needs an alpha-capable
	// format: the B10G11R11 HDR format has no alpha channel and samples as 1.0,
	// which would replace the whole scene with the overlay.
	precip: Post_Target
	if !gpu_low_tier() {
		created, ok := post_chain_create_target(
			.R16G16B16A16_Sfloat,
			Image_Extent_2D{width = extent.width, height = extent.height},
			{.Color_Attachment, .Sampled},
			"Post.Precip",
		)
		if ok {
			precip = created
		} else {
			log.warn("[BF_GPU/Vulkan] post chain: precipitation target unavailable; using HDR path")
		}
	}

	sampler_desc := sampler_description_default()
	sampler_desc.address_u = .Clamp_To_Edge
	sampler_desc.address_v = .Clamp_To_Edge
	sampler_desc.address_w = .Clamp_To_Edge
	sampler_desc.max_lod = 0.0
	sampler := st.post_sampler
	if sampler == GPU_SAMPLER_INVALID || sampler == Gpu_Sampler_Handle(0) {
		sampler = vulkan_backend_create_sampler(sampler_desc)
		if sampler == GPU_SAMPLER_INVALID {
			post_chain_destroy_target(&godray)
			post_chain_destroy_target(&godray_mask)
			post_chain_destroy_target(&precip)
			post_chain_destroy_target(&overdraw)
			post_chain_destroy_target(&ldr)
			post_chain_destroy_target(&ao_raw)
			post_chain_destroy_target(&ao)
			post_chain_destroy_target(&bloom)
			post_chain_destroy_target(&hdr)
			return false
		}
		if vk_sampler, ok := VULKAN_SAMPLER_MAP[sampler]; ok {
			_ = vulkan_descriptor_bind_sampler(sampler, vk_sampler)
		}
	}

	st.hdr = hdr
	st.bloom = bloom
	st.precip = precip
	st.ao = ao
	st.ao_raw = ao_raw
	st.ldr = ldr
	st.hdr_msaa = hdr_msaa
	st.overdraw = overdraw
	st.foliage_mask = foliage_mask
	st.godray_mask = godray_mask
	st.godray = godray
	st.render_extent = vk.Extent2D{width = extent.width, height = extent.height}
	st.post_sampler = sampler

	if st.post_depth_sampler == GPU_SAMPLER_INVALID || st.post_depth_sampler == Gpu_Sampler_Handle(0) {
		depth_sampler_desc := sampler_description_default()
		depth_sampler_desc.min_filter = .Nearest
		depth_sampler_desc.mag_filter = .Nearest
		depth_sampler_desc.mipmap_mode = .Nearest
		depth_sampler_desc.address_u = .Clamp_To_Edge
		depth_sampler_desc.address_v = .Clamp_To_Edge
		depth_sampler_desc.address_w = .Clamp_To_Edge
		depth_sampler_desc.max_lod = 0.0
		depth_sampler := vulkan_backend_create_sampler(depth_sampler_desc)
		if depth_sampler == GPU_SAMPLER_INVALID {
			post_chain_destroy_target(&godray)
			post_chain_destroy_target(&godray_mask)
			post_chain_destroy_target(&precip)
			post_chain_destroy_target(&overdraw)
			post_chain_destroy_target(&ldr)
			post_chain_destroy_target(&ao_raw)
			post_chain_destroy_target(&ao)
			post_chain_destroy_target(&bloom)
			post_chain_destroy_target(&hdr)
			return false
		}
		if vk_depth_sampler, ok := VULKAN_SAMPLER_MAP[depth_sampler]; ok {
			_ = vulkan_descriptor_bind_sampler(depth_sampler, vk_depth_sampler)
		}
		st.post_depth_sampler = depth_sampler
	}

	// Full-res analytic height-fog target. Low tier never runs froxel fog, so
	// Composite computes height fog inline instead of paying for a full-res
	// target and extra pass. On higher tiers keeping it at render resolution
	// avoids half-res depth/silhouette mismatches that bleed ground fog into sky
	// pixels at terrain edges; a failure also keeps the inline Composite path.
	fog_target: Post_Target
	if !gpu_low_tier() {
		fog_extent := Image_Extent_2D{width = extent.width, height = extent.height}
		if created, ok := post_chain_create_target(
			.R16G16B16A16_Sfloat,
			fog_extent,
			{.Color_Attachment, .Sampled},
			"Post.Fog",
		); ok {
			fog_target = created
		} else {
			log.warn("[BF_GPU/Vulkan] post chain: analytic fog target unavailable; inline fallback")
		}
	}
	st.fog = fog_target

	// Full-res screen-space sun contact-shadow targets: the march writes raw and
	// the spatial filter writes the copy sampled during shading. Low tier never
	// records the pass, so skip both targets; failure leaves the feature off.
	if !gpu_low_tier() {
		full_extent := Image_Extent_2D{width = extent.width, height = extent.height}
		raw_target, raw_ok := post_chain_create_target(
			.R8_Unorm, full_extent, {.Color_Attachment, .Sampled}, "Post.SunContact.Raw")
		final_target, final_ok := post_chain_create_target(
			.R8_Unorm, full_extent, {.Color_Attachment, .Sampled}, "Post.SunContact")
		if raw_ok && final_ok {
			st.sun_contact_raw = raw_target
			st.sun_contact = final_target
		} else {
			log.warn("[BF_GPU/Vulkan] post chain: sun contact-shadow targets unavailable")
			post_chain_destroy_target(&raw_target)
			post_chain_destroy_target(&final_target)
		}
	}

	post_chain_init_target_layouts()

	// First creation mints fresh slots; recreation transfers old ones.
	if register_bindless {
		if vulkan_descriptor_bind_texture(st.hdr.handle, st.hdr.view, .SHADER_READ_ONLY_OPTIMAL) == INVALID_DESCRIPTOR_INDEX {
			log.error("[BF_GPU/Vulkan] post chain: HDR bindless registration failed")
			return false
		}
		if vulkan_descriptor_bind_texture(st.bloom.handle, st.bloom.view, .SHADER_READ_ONLY_OPTIMAL) == INVALID_DESCRIPTOR_INDEX {
			log.error("[BF_GPU/Vulkan] post chain: bloom bindless registration failed")
			return false
		}
		if st.ldr.handle != Gpu_Image_Handle(0) {
			if vulkan_descriptor_bind_texture(st.ldr.handle, st.ldr.view, .SHADER_READ_ONLY_OPTIMAL) == INVALID_DESCRIPTOR_INDEX {
				log.error("[BF_GPU/Vulkan] post chain: LDR bindless registration failed")
				return false
			}
		}
	}
	return true
}

// post_chain_init_target_layouts moves freshly created targets to
// SHADER_READ_ONLY_OPTIMAL. Optional passes (god rays, analytic fog, overdraw)
// can be skipped in a frame, and the composite set samples their bindings
// anyway; an UNDEFINED layout descriptor is invalid if such a pass ever reads
// it before the target's first write.
@(private)
post_chain_init_target_layouts :: proc() {
	st := &BF_GPU_STATE.vulkan.post_chain
	targets := [?]^Post_Target{
		&st.hdr, &st.bloom, &st.ao, &st.ao_raw, &st.ldr, &st.hdr_msaa,
		&st.overdraw, &st.precip, &st.fog, &st.godray_mask, &st.godray,
		&st.sun_contact_raw, &st.sun_contact, &st.foliage_mask,
	}
	need := false
	for t in targets {
		if t.image != {} && t.layout == .UNDEFINED do need = true
	}
	if !need do return

	pool := vulkan_asset_upload_pool()
	if pool == {} do return
	cmd: vk.CommandBuffer
	alloc_info := vk.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = pool,
		level              = .PRIMARY,
		commandBufferCount = 1,
	}
	if vk.AllocateCommandBuffers(BF_GPU_STATE.vulkan.device, &alloc_info, &cmd) != .SUCCESS do return
	defer vk.FreeCommandBuffers(BF_GPU_STATE.vulkan.device, pool, 1, &cmd)

	if !vulkan_begin_command_buffer(cmd) do return
	for t in targets {
		if t.image == {} || t.layout != .UNDEFINED do continue
		// Initialise through the render-target layout first: UNDEFINED straight to
		// a sampled layout is flagged by best practices.
		post_chain_transition_color(cmd, t.image, .UNDEFINED, .COLOR_ATTACHMENT_OPTIMAL)
		post_chain_transition_color(cmd, t.image, .COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
	}
	if !vulkan_end_command_buffer(cmd) do return
	if !vulkan_submit_graphics_and_wait(cmd) {
		log.warn("[BF_GPU/Vulkan] post chain: target layout initialisation submit failed")
		return
	}
	for t in targets {
		if t.image != {} && t.layout == .UNDEFINED {
			t.layout = .SHADER_READ_ONLY_OPTIMAL
		}
	}
}

@(private)
post_chain_create_target :: proc(
	format: Image_Format,
	extent: Image_Extent_2D,
	usage: Image_Usage,
	name := "",
	samples: u32 = 1,
) -> (Post_Target, bool) {
	if extent.width == 0 || extent.height == 0 do return {}, false

	desc := image_description_default(format, extent, usage)
	desc.samples = samples
	desc.name = name
	handle := vulkan_backend_create_image(desc)
	if handle == GPU_IMAGE_INVALID do return {}, false
	entry, ok := VULKAN_IMAGE_MAP[handle]
	if !ok || entry == nil {
		vulkan_backend_destroy_image(handle)
		return {}, false
	}
	view_desc := image_view_description_default(handle, .View_2D, format)
	view_desc.samples = samples
	view, view_ok := vulkan_create_image_view_for_image(entry, view_desc)
	if !view_ok || view == {} {
		vulkan_backend_destroy_image(handle)
		return {}, false
	}
	return Post_Target {
		image  = entry.image,
		view   = view,
		handle = handle,
		format = entry.format,
		layout = .UNDEFINED,
		extent = vk.Extent2D{width = extent.width, height = extent.height},
	}, true
}

// Transfers the old image's bindless slot so the texture index stays stable
// across resize.
@(private)
post_chain_rebind_target :: proc(target: ^Post_Target, old_handle: Gpu_Image_Handle) {
	if target.handle == Gpu_Image_Handle(0) do return
	if old_handle != Gpu_Image_Handle(0) {
		if vulkan_descriptor_rebind_texture(old_handle, target.handle, target.view, .SHADER_READ_ONLY_OPTIMAL) != INVALID_DESCRIPTOR_INDEX {
			return
		}
	}
	// Old slot unregistered or transfer failed; mint one so auto-exposure can
	// still sample the target.
	_ = vulkan_descriptor_bind_texture(target.handle, target.view, .SHADER_READ_ONLY_OPTIMAL)
}

@(private)
post_chain_destroy_targets :: proc(keep_bindless: bool) {
	st := &BF_GPU_STATE.vulkan.post_chain
	if !keep_bindless {
		if st.hdr.handle != Gpu_Image_Handle(0) do vulkan_descriptor_unbind_texture(st.hdr.handle)
		if st.bloom.handle != Gpu_Image_Handle(0) do vulkan_descriptor_unbind_texture(st.bloom.handle)
	}
	post_chain_destroy_target(&st.foliage_mask)
	post_chain_destroy_target(&st.overdraw)
	post_chain_destroy_target(&st.hdr_msaa)
	post_chain_destroy_target(&st.ldr)
	post_chain_destroy_target(&st.godray)
	post_chain_destroy_target(&st.godray_mask)
	post_chain_destroy_target(&st.sun_contact)
	post_chain_destroy_target(&st.sun_contact_raw)
	post_chain_destroy_target(&st.fog)
	post_chain_destroy_target(&st.precip)
	post_chain_destroy_target(&st.ao_raw)
	post_chain_destroy_target(&st.ao)
	post_chain_destroy_target(&st.bloom)
	post_chain_destroy_target(&st.hdr)
	if !keep_bindless {
		if st.post_sampler != GPU_SAMPLER_INVALID && st.post_sampler != Gpu_Sampler_Handle(0) {
			vulkan_backend_destroy_sampler(st.post_sampler)
		}
		if st.post_depth_sampler != GPU_SAMPLER_INVALID && st.post_depth_sampler != Gpu_Sampler_Handle(0) {
			vulkan_backend_destroy_sampler(st.post_depth_sampler)
		}
		st.post_sampler = GPU_SAMPLER_INVALID
		st.post_depth_sampler = GPU_SAMPLER_INVALID
	}
	st.render_extent = {}
}

@(private)
post_chain_destroy_target :: proc(target: ^Post_Target) {
	if target == nil do return
	if target.view != {} && BF_GPU_STATE.vulkan.device != nil {
		vk.DestroyImageView(BF_GPU_STATE.vulkan.device, target.view, nil)
	}
	if target.handle != Gpu_Image_Handle(0) {
		vulkan_backend_destroy_image(target.handle)
	}
	target^ = {}
}


@(private)
post_chain_create_static :: proc() -> bool {
	st := &BF_GPU_STATE.vulkan.post_chain
	if st.post_static_layout != {} do return true

	bindings: [POST_STATIC_BINDING_COUNT]vk.DescriptorSetLayoutBinding
	for i in 0 ..< POST_STATIC_BINDING_COUNT {
		bindings[i] = vk.DescriptorSetLayoutBinding {
			binding         = u32(i),
			descriptorType  = .COMBINED_IMAGE_SAMPLER,
			descriptorCount = 1,
			stageFlags      = {.FRAGMENT},
		}
	}
	layout_info := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		bindingCount = u32(len(bindings)),
		pBindings    = &bindings[0],
	}
	if vk.CreateDescriptorSetLayout(BF_GPU_STATE.vulkan.device, &layout_info, nil, &st.post_static_layout) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] post static: set layout failed")
		return false
	}

	pool_size := [1]vk.DescriptorPoolSize {
		{type = .COMBINED_IMAGE_SAMPLER, descriptorCount = u32(POST_STATIC_SET_COUNT * POST_STATIC_BINDING_COUNT * 3)},
	}
	pool_info := vk.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		maxSets       = POST_STATIC_SET_COUNT * 3,
		poolSizeCount = 1,
		pPoolSizes    = &pool_size[0],
	}
	if vk.CreateDescriptorPool(BF_GPU_STATE.vulkan.device, &pool_info, nil, &st.post_static_pool) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] post static: pool failed")
		post_chain_destroy_static()
		return false
	}

	layouts: [POST_STATIC_SET_COUNT]vk.DescriptorSetLayout
	for i in 0 ..< POST_STATIC_SET_COUNT do layouts[i] = st.post_static_layout
	alloc_info := vk.DescriptorSetAllocateInfo {
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		descriptorPool     = st.post_static_pool,
		descriptorSetCount = POST_STATIC_SET_COUNT,
		pSetLayouts        = &layouts[0],
	}
	if vk.AllocateDescriptorSets(BF_GPU_STATE.vulkan.device, &alloc_info, &st.post_sets[0]) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] post static: set allocation failed")
		post_chain_destroy_static()
		return false
	}
	if vk.AllocateDescriptorSets(BF_GPU_STATE.vulkan.device, &alloc_info, &st.post_aux_sets[0]) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] post static: auxiliary set allocation failed")
		post_chain_destroy_static()
		return false
	}
	if vk.AllocateDescriptorSets(BF_GPU_STATE.vulkan.device, &alloc_info, &st.post_godray_sets[0]) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] post static: god-ray set allocation failed")
		post_chain_destroy_static()
		return false
	}
	return true
}

@(private)
post_chain_destroy_static :: proc() {
	st := &BF_GPU_STATE.vulkan.post_chain
	if st.post_static_pool != {} && BF_GPU_STATE.vulkan.device != nil {
		vk.DestroyDescriptorPool(BF_GPU_STATE.vulkan.device, st.post_static_pool, nil)
	}
	if st.post_static_layout != {} && BF_GPU_STATE.vulkan.device != nil {
		vk.DestroyDescriptorSetLayout(BF_GPU_STATE.vulkan.device, st.post_static_layout, nil)
	}
	st.post_static_pool = {}
	st.post_static_layout = {}
	st.post_sets = {}
	st.post_aux_sets = {}
	st.post_godray_sets = {}
	st.set_cache_valid = {}
}

// Refreshes this frame slot's static set before the slot's command buffer records.
@(private)
post_chain_write_sets :: proc(slot: int) {
	st := &BF_GPU_STATE.vulkan.post_chain
	if slot < 0 || slot >= POST_STATIC_SET_COUNT do return
	if st.post_sets[slot] == {} do return

	sampler: vk.Sampler
	if s, ok := VULKAN_SAMPLER_MAP[st.post_sampler]; ok do sampler = s
	depth_sampler: vk.Sampler
	if s, ok := VULKAN_SAMPLER_MAP[st.post_depth_sampler]; ok do depth_sampler = s

	env_view, env_sampler, env_ok := traditional_environment_sky()
	st.post_env_valid = env_ok
	if !st.post_env_valid {
		env_view = st.hdr.view
		env_sampler = sampler
	}

	depth_view := VULKAN_TRADITIONAL_STATE.depth_sample_view
	if depth_view == {} do depth_view = VULKAN_TRADITIONAL_STATE.depth_image_view
	if depth_view == {} do depth_view = st.hdr.view

	ao_view := st.ao.view
	effective_post := post_settings_for_profile(post_settings_sanitize(BF_GPU_STATE.module.settings.post))
	rtao_active := false
	if effective_post.ao_mode == .Cortao &&
	   !gpu_low_tier() && vulkan_cortao_available() && st.cortao.ao_out.view != {} {
		ao_view = st.cortao.ao_out.view
	} else if effective_post.ao_mode == .RTAO &&
	   vulkan_rtao_available() && st.rtao.ao_out.view != {} {
		ao_view = st.rtao.ao_out.view
		rtao_active = true
	}
	if ao_view == {} do ao_view = st.hdr.view
	effective_gtao := effective_post.ao_mode == .GTAO
	when ODIN_DEBUG {
		if BF_GPU_STATE.module.debug.view == .AmbientOcclusion &&
		   effective_post.ao_mode == .Off {
			effective_gtao = true
		}
	}
	ao_raw_view := st.ao_raw.view
	if rtao_active && st.rtao.raw_ao.view != {} {
		ao_raw_view = st.rtao.raw_ao.view
	} else if ao_raw_view == {} || !effective_gtao {
		ao_raw_view = ao_view
	}
	ldr_view := st.ldr.view
	if ldr_view == {} do ldr_view = st.hdr.view

	hiz_view := st.hdr.view
	hiz_sampler := sampler
	hiz_layout := vk.ImageLayout.SHADER_READ_ONLY_OPTIMAL
	if VULKAN_HIZ_STATE.initialized {
		if hiz_slot := vulkan_hiz_slot_at(slot); hiz_slot != nil && hiz_slot.sampled_view != {} {
			hiz_view = hiz_slot.sampled_view
			hiz_sampler = VULKAN_HIZ_STATE.sampler
			hiz_layout = .GENERAL
		}
	}
	shadow_view := st.hdr.view
	shadow_sampler := depth_sampler
	shadow_layout := vk.ImageLayout.SHADER_READ_ONLY_OPTIMAL
	if view, shadow_s, ok := vulkan_shadow_static(); ok {
		shadow_view = view
		shadow_sampler = shadow_s
	}
	shadow_dynamic_view := shadow_view
	shadow_dynamic_sampler := shadow_sampler
	if view, shadow_s, ok := vulkan_shadow_dynamic(); ok {
		shadow_dynamic_view = view
		shadow_dynamic_sampler = shadow_s
	}
	overdraw_view := st.overdraw.view
	if overdraw_view == {} do overdraw_view = st.hdr.view
	godray_view := st.godray.view
	if godray_view == {} do godray_view = st.hdr.view
	godray_mask_view := st.godray_mask.view
	if godray_mask_view == {} do godray_mask_view = st.hdr.view
	fog_view := st.fog.view
	if fog_view == {} do fog_view = st.hdr.view
	// Slot 18 is unused by the other post passes; the sun contact-shadow filter
	// reads its raw march output through it.
	sun_contact_raw_view := st.sun_contact_raw.view
	if sun_contact_raw_view == {} do sun_contact_raw_view = st.hdr.view
	precip_view := st.precip.view
	if precip_view == {} do precip_view = st.hdr.view
	foliage_mask_view := st.foliage_mask.view
	if foliage_mask_view == {} do foliage_mask_view = st.hdr.view

	infos := [POST_STATIC_BINDING_COUNT]vk.DescriptorImageInfo {
		{sampler = sampler, imageView = st.hdr.view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = st.bloom.view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = env_sampler, imageView = env_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = depth_sampler, imageView = depth_view, imageLayout = .DEPTH_STENCIL_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = ao_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = ldr_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = ao_raw_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = hiz_sampler, imageView = hiz_view, imageLayout = hiz_layout},
		{sampler = shadow_sampler, imageView = shadow_view, imageLayout = shadow_layout},
		{sampler = sampler, imageView = overdraw_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = vulkan_atmosphere_view_trans(), imageLayout = .GENERAL},
		{sampler = sampler, imageView = vulkan_atmosphere_view_multi(), imageLayout = .GENERAL},
		{sampler = sampler, imageView = vulkan_atmosphere_view_sky(), imageLayout = .GENERAL},
		{sampler = sampler, imageView = vulkan_atmosphere_view_aerial(), imageLayout = .GENERAL},
		{sampler = shadow_dynamic_sampler, imageView = shadow_dynamic_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = godray_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = godray_mask_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = fog_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = sun_contact_raw_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = precip_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = foliage_mask_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
	}
	writes: [POST_STATIC_BINDING_COUNT]vk.WriteDescriptorSet
	if !st.set_cache_valid[slot] {
		for i in 0 ..< POST_STATIC_BINDING_COUNT {
			writes[i] = vk.WriteDescriptorSet {
				sType           = .WRITE_DESCRIPTOR_SET,
				dstSet          = st.post_sets[slot],
				dstBinding      = u32(i),
				descriptorCount = 1,
				descriptorType  = .COMBINED_IMAGE_SAMPLER,
				pImageInfo      = &infos[i],
			}
		}
		vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, u32(POST_STATIC_BINDING_COUNT), &writes[0], 0, nil)
		st.post_set_cache[slot] = infos
		st.set_cache_valid[slot] = true
	} else {
		n := 0
		for i in 0 ..< POST_STATIC_BINDING_COUNT {
			if st.post_set_cache[slot][i] != infos[i] {
				writes[n] = vk.WriteDescriptorSet {
					sType           = .WRITE_DESCRIPTOR_SET,
					dstSet          = st.post_sets[slot],
					dstBinding      = u32(i),
					descriptorCount = 1,
					descriptorType  = .COMBINED_IMAGE_SAMPLER,
					pImageInfo      = &infos[i],
				}
				st.post_set_cache[slot][i] = infos[i]
				n += 1
			}
		}
		if n > 0 {
			vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, u32(n), &writes[0], 0, nil)
		}
	}
	// Auxiliary set: redirect binding 19 off the overlay target so the
	// precipitation pass never samples the image it renders into, and
	// bindings 15/16 off the god-ray targets for the god-ray mask pass.
	if st.post_aux_sets[slot] != {} {
		aux_infos := infos
		hdr_info := vk.DescriptorImageInfo {
			sampler = sampler, imageView = st.hdr.view, imageLayout = .SHADER_READ_ONLY_OPTIMAL,
		}
		aux_infos[15] = hdr_info
		aux_infos[16] = hdr_info
		aux_infos[19] = hdr_info
		for i in 0 ..< POST_STATIC_BINDING_COUNT {
			writes[i] = vk.WriteDescriptorSet {
				sType           = .WRITE_DESCRIPTOR_SET,
				dstSet          = st.post_aux_sets[slot],
				dstBinding      = u32(i),
				descriptorCount = 1,
				descriptorType  = .COMBINED_IMAGE_SAMPLER,
				pImageInfo      = &aux_infos[i],
			}
		}
		vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, POST_STATIC_BINDING_COUNT, &writes[0], 0, nil)
	}
	// God-ray set: redirect binding 15 off the blur result so the blur pass
	// never samples the image it renders into; binding 16 still samples the
	// mask.
	if st.post_godray_sets[slot] != {} {
		godray_infos := infos
		godray_infos[15] = vk.DescriptorImageInfo {
			sampler = sampler, imageView = st.hdr.view, imageLayout = .SHADER_READ_ONLY_OPTIMAL,
		}
		for i in 0 ..< POST_STATIC_BINDING_COUNT {
			writes[i] = vk.WriteDescriptorSet {
				sType           = .WRITE_DESCRIPTOR_SET,
				dstSet          = st.post_godray_sets[slot],
				dstBinding      = u32(i),
				descriptorCount = 1,
				descriptorType  = .COMBINED_IMAGE_SAMPLER,
				pImageInfo      = &godray_infos[i],
			}
		}
		vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, POST_STATIC_BINDING_COUNT, &writes[0], 0, nil)
	}
}

vulkan_post_chain_prepare_frame_sets :: proc(slot: int) {
	post_chain_write_sets(slot)
}


// Sky is drawn in the geometry scope, so it matches the multisampled attachments.
@(private)
post_chain_build_sky_pipeline :: proc(vertex_shader, sky_shader: rawptr) -> rawptr {
	st := &BF_GPU_STATE.vulkan.post_chain
	if vertex_shader == nil || sky_shader == nil do return nil

	formats := [1]vk.Format{st.hdr.format}
	layouts := []vk.DescriptorSetLayout{st.post_static_layout}
	desc := Graphics_Pipeline_Description {
		name                   = "BF_GPU.Post.Sky",
		vertex_shader          = vertex_shader,
		fragment_shader        = sky_shader,
		push_constant_size     = u32(size_of(PC_Post_Pass)),
		descriptor_set_layouts = layouts,
		color_formats          = formats[:],
		depth_format           = VULKAN_TRADITIONAL_STATE.depth_format,
		depth_test             = true,
		depth_write            = false,
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = post_chain_msaa_samples(),
		blend_enable           = false,
		uses_classic_sets      = true,
	}
	return vulkan_create_graphics_pipeline(&desc)
}

// Editor ground grid. Drawn inside the geometry scope after the sky so it
// shares the resolved HDR colour and scene depth: depth test hides the grid
// behind opaque geometry and the depth write keeps transparents behind the
// plane consistent. Straight alpha blending (ONE / ONE_MINUS_SRC_ALPHA).
@(private)
post_chain_build_editor_grid_pipeline :: proc(vertex_shader, grid_shader: rawptr) -> rawptr {
	st := &BF_GPU_STATE.vulkan.post_chain
	if vertex_shader == nil || grid_shader == nil do return nil

	formats := [1]vk.Format{st.hdr.format}
	layouts := []vk.DescriptorSetLayout{st.post_static_layout}
	desc := Graphics_Pipeline_Description {
		name                   = "BF_GPU.Post.EditorGrid",
		vertex_shader          = vertex_shader,
		fragment_shader        = grid_shader,
		push_constant_size     = u32(size_of(PC_Post_Pass)),
		descriptor_set_layouts = layouts,
		color_formats          = formats[:],
		depth_format           = VULKAN_TRADITIONAL_STATE.depth_format,
		depth_test             = true,
		depth_write            = true,
		depth_compare          = .LESS,
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = post_chain_msaa_samples(),
		blend_enable           = true,
		uses_classic_sets      = true,
	}
	return vulkan_create_graphics_pipeline(&desc)
}

@(private)
post_chain_build_pipelines :: proc() -> bool {
	st := &BF_GPU_STATE.vulkan.post_chain

	vertex_path := "Passes/Post/Fullscreen.vert"
	sources := []struct {
		path:  string,
		stage: string,
	}{
		{vertex_path, "vertex"},
		{"Passes/Post/Sky.frag", "fragment"},
		{"Passes/Post/EditorGrid.frag", "fragment"},
		{"Passes/Post/Bloom.frag", "fragment"},
		{"Passes/Post/Composite.frag", "fragment"},
		{"Passes/Post/SSAO.frag", "fragment"},
		{"Passes/Post/GTAO.frag", "fragment"},
		{"Passes/Post/GTAO_Denoise.frag", "fragment"},
		{"Passes/Post/Fxaa.frag", "fragment"},
		{"Passes/Particle/Precip.vert", "vertex"},
		{"Passes/Particle/Precip.frag", "fragment"},
	}

	shaders: [11]rawptr
	for source, i in sources {
		cpath := cstring_source(source.path)
		shaders[i] = vulkan_backend_compile_shader_impl(cpath, cstring_source(source.stage))
		if shaders[i] == nil {
			log.errorf("[BF_GPU/Vulkan] post chain: failed to compile %s", source.path)
			for s in shaders[:i] do vulkan_backend_destroy_shader_impl(s)
			return false
		}
	}

	st.post_vertex_shader         = shaders[0]
	st.post_sky_shader            = shaders[1]
	st.post_editor_grid_shader    = shaders[2]
	st.post_bloom_shader          = shaders[3]
	st.post_composite_shader      = shaders[4]
	st.post_ssao_shader           = shaders[5]
	st.post_gtao_shader           = shaders[6]
	st.post_gtao_denoise_shader   = shaders[7]
	st.post_fxaa_shader           = shaders[8]
	st.post_precip_vert_shader    = shaders[9]
	st.post_precip_frag_shader    = shaders[10]

	post_layouts := []vk.DescriptorSetLayout{st.post_static_layout}
	hdr_format := st.hdr.format
	swapchain_format := BF_GPU_STATE.vulkan.swapchain.format

	common := Graphics_Pipeline_Description {
		vertex_shader          = shaders[0],
		// Declaring the full geometry range would leave the tail unset
		// (BestPractices-PushConstants).
		push_constant_size     = u32(size_of(PC_Post_Pass)),
		descriptor_set_layouts = post_layouts,
		depth_test             = false,
		depth_write            = false,
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = 1,
		blend_enable           = false,
		// Post passes bind post_static_layout, not descriptor-buffer sets.
		uses_classic_sets      = true,
	}

	sky_pipeline := post_chain_build_sky_pipeline(shaders[0], shaders[1])

	// Editor-only ground grid. A failed build disables just the grid.
	grid_pipeline := post_chain_build_editor_grid_pipeline(shaders[0], shaders[2])
	if grid_pipeline == nil {
		log.warn("[BF_GPU/Vulkan] post chain: editor grid pipeline unavailable")
	}

	bloom_desc := common
	bloom_desc.name = "BF_GPU.Post.Bloom"
	bloom_desc.fragment_shader = shaders[3]
	bloom_formats := [1]vk.Format{hdr_format}
	bloom_desc.color_formats = bloom_formats[:]
	bloom_desc.depth_format = .UNDEFINED
	bloom_pipeline := vulkan_create_graphics_pipeline(&bloom_desc)

	composite_desc := common
	composite_desc.name = "BF_GPU.Post.Composite"
	composite_desc.fragment_shader = shaders[4]
	composite_formats := [1]vk.Format{swapchain_format}
	composite_desc.color_formats = composite_formats[:]
	composite_desc.depth_format = .UNDEFINED
	composite_pipeline := vulkan_create_graphics_pipeline(&composite_desc)

	ssao_desc := common
	ssao_desc.name = "BF_GPU.Post.SSAO"
	ssao_desc.fragment_shader = shaders[5]
	ssao_formats := [1]vk.Format{.R8_UNORM}
	ssao_desc.color_formats = ssao_formats[:]
	ssao_desc.depth_format = .UNDEFINED
	ssao_pipeline := vulkan_create_graphics_pipeline(&ssao_desc)

	// GTAO carries its own smaller push-constant block.
	gtao_common := common
	gtao_common.push_constant_size = u32(size_of(PC_GTAO))
	gtao_desc := gtao_common
	gtao_desc.name = "BF_GPU.Post.GTAO"
	gtao_desc.fragment_shader = shaders[6]
	// Horizon pass writes AO in .r and view normal in .gba (RGBA8); denoise
	// writes AO into the R8 composite target.
	gtao_formats := [1]vk.Format{.R8G8B8A8_UNORM}
	gtao_desc.color_formats = gtao_formats[:]
	gtao_desc.depth_format = .UNDEFINED
	gtao_pipeline := vulkan_create_graphics_pipeline(&gtao_desc)

	gtao_denoise_desc := gtao_common
	gtao_denoise_desc.name = "BF_GPU.Post.GTAODenoise"
	gtao_denoise_desc.fragment_shader = shaders[7]
	gtao_denoise_formats := [1]vk.Format{.R8_UNORM}
	gtao_denoise_desc.color_formats = gtao_denoise_formats[:]
	gtao_denoise_desc.depth_format = .UNDEFINED
	gtao_denoise_pipeline := vulkan_create_graphics_pipeline(&gtao_denoise_desc)

	fxaa_desc := common
	fxaa_desc.name = "BF_GPU.Post.FXAA"
	fxaa_desc.fragment_shader = shaders[8]
	fxaa_formats := [1]vk.Format{swapchain_format}
	fxaa_desc.color_formats = fxaa_formats[:]
	fxaa_desc.depth_format = .UNDEFINED
	fxaa_pipeline := vulkan_create_graphics_pipeline(&fxaa_desc)

	precip_desc := common
	precip_desc.name = "BF_GPU.Post.Precipitation"
	precip_desc.vertex_shader = shaders[9]
	precip_desc.fragment_shader = shaders[10]
	precip_desc.push_constant_size = u32(size_of(PC_Precip))
	precip_desc.blend_enable = true
	precip_desc.depth_test = false
	precip_desc.depth_write = false
	// When no overlay target exists the pass renders into HDR, so the pipeline
	// must match the HDR attachment format.
	precip_format := st.precip.format != .UNDEFINED ? st.precip.format : st.hdr.format
	precip_formats := [1]vk.Format{precip_format}
	precip_desc.color_formats = precip_formats[:]
	precip_desc.depth_format = .UNDEFINED
	precip_pipeline := vulkan_create_graphics_pipeline(&precip_desc)

	if sky_pipeline == nil || bloom_pipeline == nil || composite_pipeline == nil ||
	   ssao_pipeline == nil || gtao_pipeline == nil || gtao_denoise_pipeline == nil ||
	   fxaa_pipeline == nil || precip_pipeline == nil {
		log.error("[BF_GPU/Vulkan] post chain: graphics pipeline creation failed")
		if sky_pipeline != nil do vulkan_backend_destroy_pipeline_impl(sky_pipeline)
		if grid_pipeline != nil do vulkan_backend_destroy_pipeline_impl(grid_pipeline)
		if bloom_pipeline != nil do vulkan_backend_destroy_pipeline_impl(bloom_pipeline)
		if composite_pipeline != nil do vulkan_backend_destroy_pipeline_impl(composite_pipeline)
		if ssao_pipeline != nil do vulkan_backend_destroy_pipeline_impl(ssao_pipeline)
		if gtao_pipeline != nil do vulkan_backend_destroy_pipeline_impl(gtao_pipeline)
		if gtao_denoise_pipeline != nil do vulkan_backend_destroy_pipeline_impl(gtao_denoise_pipeline)
		if fxaa_pipeline != nil do vulkan_backend_destroy_pipeline_impl(fxaa_pipeline)
		if precip_pipeline != nil do vulkan_backend_destroy_pipeline_impl(precip_pipeline)
		for s in shaders do vulkan_backend_destroy_shader_impl(s)
		st.post_vertex_shader = nil
		st.post_sky_shader = nil
		st.post_editor_grid_shader = nil
		st.post_bloom_shader = nil
		st.post_composite_shader = nil
		st.post_ssao_shader = nil
		st.post_gtao_shader = nil
		st.post_gtao_denoise_shader = nil
		st.post_fxaa_shader = nil
		st.post_precip_vert_shader = nil
		st.post_precip_frag_shader = nil
		return false
	}
	st.pipeline_sky = sky_pipeline
	st.pipeline_editor_grid = grid_pipeline
	st.pipeline_bloom = bloom_pipeline
	st.pipeline_composite = composite_pipeline
	st.pipeline_ssao = ssao_pipeline
	st.pipeline_gtao = gtao_pipeline
	st.pipeline_gtao_denoise = gtao_denoise_pipeline
	st.pipeline_fxaa = fxaa_pipeline
	st.pipeline_precip = precip_pipeline

	// Optional half-res screen-space god-ray pass; a failure disables just the
	// god-ray overlay. Low tier uses Composite inline instead.
	if !gpu_low_tier() {
		if godray_shader := vulkan_backend_compile_shader_impl(
			cstring_source("Passes/Post/GodRays.frag"), cstring_source("fragment"),
		); godray_shader != nil {
			godray_desc := common
			godray_desc.name = "BF_GPU.Post.GodRays"
			godray_desc.fragment_shader = godray_shader
			godray_formats := [1]vk.Format{hdr_format}
			godray_desc.color_formats = godray_formats[:]
			godray_desc.depth_format = .UNDEFINED
			if godray_pipeline := vulkan_create_graphics_pipeline(&godray_desc); godray_pipeline != nil {
				st.post_godrays_shader = godray_shader
				st.pipeline_godrays = godray_pipeline
			} else {
				vulkan_backend_destroy_shader_impl(godray_shader)
				log.warn("[BF_GPU/Vulkan] post chain: god-ray pipeline unavailable")
			}
		}
	}

	// Optional spatial analytic height-fog pass; a failure keeps the inline
	// composite path. Low tier always uses the inline path.
	if !gpu_low_tier() {
		if fog_shader := vulkan_backend_compile_shader_impl(
			cstring_source("Passes/Post/AnalyticFog.frag"), cstring_source("fragment"),
		); fog_shader != nil {
			fog_desc := common
			fog_desc.name = "BF_GPU.Post.AnalyticFog"
			fog_desc.fragment_shader = fog_shader
			fog_formats := [1]vk.Format{.R16G16B16A16_SFLOAT}
			fog_desc.color_formats = fog_formats[:]
			fog_desc.depth_format = .UNDEFINED
			if fog_pipeline := vulkan_create_graphics_pipeline(&fog_desc); fog_pipeline != nil {
				st.post_analytic_fog_shader = fog_shader
				st.pipeline_analytic_fog = fog_pipeline
			} else {
				vulkan_backend_destroy_shader_impl(fog_shader)
				log.warn("[BF_GPU/Vulkan] post chain: analytic fog pipeline unavailable; inline fallback")
			}
		}
	}

	// Optional screen-space sun contact-shadow march + spatial filter. Recorded
	// from the geometry pass only when the runtime setting is on; failure, or the
	// low tier, simply leaves the feature unavailable.
	if !gpu_low_tier() {
		if sun_shader := vulkan_backend_compile_shader_impl(
			cstring_source("Passes/Post/SunContact.frag"), cstring_source("fragment"),
		); sun_shader != nil {
			filter_shader := vulkan_backend_compile_shader_impl(
				cstring_source("Passes/Post/SunContactFilter.frag"), cstring_source("fragment"))
			if filter_shader != nil {
				sun_desc := common
				sun_desc.name = "BF_GPU.Post.SunContact"
				sun_desc.fragment_shader = sun_shader
				sun_desc.push_constant_size = u32(size_of(PC_SunContact))
				sun_formats := [1]vk.Format{.R8_UNORM}
				sun_desc.color_formats = sun_formats[:]
				sun_desc.depth_format = .UNDEFINED
				sun_pipeline := vulkan_create_graphics_pipeline(&sun_desc)
				filter_desc := sun_desc
				filter_desc.name = "BF_GPU.Post.SunContactFilter"
				filter_desc.fragment_shader = filter_shader
				filter_pipeline := vulkan_create_graphics_pipeline(&filter_desc)
				if sun_pipeline != nil && filter_pipeline != nil {
					st.post_sun_contact_shader = sun_shader
					st.post_sun_contact_filter_shader = filter_shader
					st.pipeline_sun_contact = sun_pipeline
					st.pipeline_sun_contact_filter = filter_pipeline
				} else {
					if sun_pipeline != nil do vulkan_backend_destroy_pipeline_impl(sun_pipeline)
					if filter_pipeline != nil do vulkan_backend_destroy_pipeline_impl(filter_pipeline)
					vulkan_backend_destroy_shader_impl(filter_shader)
					vulkan_backend_destroy_shader_impl(sun_shader)
					log.warn("[BF_GPU/Vulkan] post chain: sun contact-shadow pipelines unavailable")
				}
			} else {
				vulkan_backend_destroy_shader_impl(sun_shader)
				log.warn("[BF_GPU/Vulkan] post chain: sun contact-shadow shaders unavailable")
			}
		}
	}

	// Sample HDR through the bindless set, so these compute passes need the
	// full frame/persistent/per-pass layout triple.
	compute_layouts := vulkan_descriptor_pipeline_layouts()
	histogram_shader := vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Post/ExposureHistogram.comp"),
		cstring_source("compute"),
	)
	if histogram_shader == nil {
		log.warn("[BF_GPU/Vulkan] post chain: exposure histogram shader unavailable; auto exposure disabled")
		return true
	}
	histogram_desc := Compute_Pipeline_Description {
		name                   = "BF_GPU.Post.ExposureHistogram",
		compute_shader         = histogram_shader,
		push_constant_size     = u32(size_of(PC_Exposure)),
		descriptor_set_layouts = compute_layouts,
	}
	histogram_pipeline := vulkan_create_compute_pipeline(&histogram_desc)
	if histogram_pipeline == nil {
		vulkan_backend_destroy_shader_impl(histogram_shader)
		log.warn("[BF_GPU/Vulkan] post chain: exposure histogram pipeline unavailable; auto exposure disabled")
		return true
	}

	adapt_shader := vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Post/ExposureAdapt.comp"),
		cstring_source("compute"),
	)
	if adapt_shader == nil {
		vulkan_backend_destroy_pipeline_impl(histogram_pipeline)
		vulkan_backend_destroy_shader_impl(histogram_shader)
		log.warn("[BF_GPU/Vulkan] post chain: exposure adaptation shader unavailable; auto exposure disabled")
		return true
	}
	adapt_desc := histogram_desc
	adapt_desc.name = "BF_GPU.Post.ExposureAdapt"
	adapt_desc.compute_shader = adapt_shader
	adapt_pipeline := vulkan_create_compute_pipeline(&adapt_desc)
	if adapt_pipeline == nil {
		vulkan_backend_destroy_shader_impl(adapt_shader)
		vulkan_backend_destroy_pipeline_impl(histogram_pipeline)
		vulkan_backend_destroy_shader_impl(histogram_shader)
		log.warn("[BF_GPU/Vulkan] post chain: exposure adaptation pipeline unavailable; auto exposure disabled")
		return true
	}

	st.post_exposure_histogram_shader = histogram_shader
	st.post_exposure_adapt_shader     = adapt_shader
	st.pipeline_exposure_histogram    = histogram_pipeline
	st.pipeline_exposure_adapt        = adapt_pipeline

	froxel_shader := vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Post/Froxel.comp"),
		cstring_source("compute"),
	)
	if froxel_shader == nil {
		log.warn("[BF_GPU/Vulkan] post chain: froxel fog shader unavailable; analytic fog only")
		return true
	}
	froxel_desc := Compute_Pipeline_Description {
		name                   = "BF_GPU.Post.Froxel",
		compute_shader         = froxel_shader,
		push_constant_size     = u32(size_of(PC_Froxel)),
		descriptor_set_layouts = compute_layouts,
	}
	froxel_pipeline := vulkan_create_compute_pipeline(&froxel_desc)
	if froxel_pipeline == nil {
		vulkan_backend_destroy_shader_impl(froxel_shader)
		log.warn("[BF_GPU/Vulkan] post chain: froxel fog pipeline unavailable; analytic fog only")
		return true
	}
	st.post_froxel_shader = froxel_shader
	st.pipeline_froxel    = froxel_pipeline

	filter_shader := vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Post/FroxelFilter.comp"),
		cstring_source("compute"),
	)
	if filter_shader == nil {
		log.warn("[BF_GPU/Vulkan] post chain: froxel filter shader unavailable; analytic fog only")
		return true
	}
	filter_desc := Compute_Pipeline_Description {
		name                   = "BF_GPU.Post.FroxelFilter",
		compute_shader         = filter_shader,
		push_constant_size     = u32(size_of(PC_FroxelFilter)),
		descriptor_set_layouts = nil,
	}
	filter_pipeline := vulkan_create_compute_pipeline(&filter_desc)
	if filter_pipeline == nil {
		vulkan_backend_destroy_shader_impl(filter_shader)
		log.warn("[BF_GPU/Vulkan] post chain: froxel filter pipeline unavailable; analytic fog only")
		return true
	}
	st.post_froxel_filter_shader = filter_shader
	st.pipeline_froxel_filter    = filter_pipeline

	integrate_shader := vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Post/FroxelIntegrate.comp"),
		cstring_source("compute"),
	)
	if integrate_shader == nil {
		log.warn("[BF_GPU/Vulkan] post chain: froxel integrate shader unavailable; analytic fog only")
		return true
	}
	integrate_desc := Compute_Pipeline_Description {
		name                   = "BF_GPU.Post.FroxelIntegrate",
		compute_shader         = integrate_shader,
		push_constant_size     = u32(size_of(PC_FroxelIntegrate)),
		descriptor_set_layouts = nil,
	}
	integrate_pipeline := vulkan_create_compute_pipeline(&integrate_desc)
	if integrate_pipeline == nil {
		vulkan_backend_destroy_shader_impl(integrate_shader)
		log.warn("[BF_GPU/Vulkan] post chain: froxel integrate pipeline unavailable; analytic fog only")
		return true
	}
	st.post_froxel_integrate_shader = integrate_shader
	st.pipeline_froxel_integrate    = integrate_pipeline
	return true
}

@(private)
post_chain_destroy_pipelines :: proc() {
	st := &BF_GPU_STATE.vulkan.post_chain
	for p in ([]rawptr{
		st.pipeline_sky, st.pipeline_editor_grid, st.pipeline_bloom, st.pipeline_composite,
		st.pipeline_ssao, st.pipeline_gtao, st.pipeline_gtao_denoise, st.pipeline_fxaa,
		st.pipeline_exposure_histogram, st.pipeline_exposure_adapt, st.pipeline_froxel,
		st.pipeline_froxel_filter, st.pipeline_froxel_integrate, st.pipeline_precip,
		st.pipeline_godrays, st.pipeline_analytic_fog,
		st.pipeline_sun_contact, st.pipeline_sun_contact_filter,
	}) {
		if p != nil do vulkan_backend_destroy_pipeline_impl(p)
	}
	for s in ([]rawptr{
		st.post_vertex_shader, st.post_sky_shader, st.post_editor_grid_shader, st.post_bloom_shader,
		st.post_composite_shader, st.post_ssao_shader,
		st.post_gtao_shader, st.post_gtao_denoise_shader, st.post_fxaa_shader,
		st.post_exposure_histogram_shader, st.post_exposure_adapt_shader, st.post_froxel_shader,
		st.post_froxel_filter_shader, st.post_froxel_integrate_shader,
		st.post_precip_vert_shader, st.post_precip_frag_shader, st.post_godrays_shader,
		st.post_analytic_fog_shader,
		st.post_sun_contact_shader, st.post_sun_contact_filter_shader,
	}) {
		if s != nil do vulkan_backend_destroy_shader_impl(s)
	}
}

// NUL-terminated path/stage for the compile hook; consumed synchronously.
@(private)
cstring_source :: proc(value: string) -> cstring {
	return strings.clone_to_cstring(value, context.temp_allocator)
}


// Called from the geometry pass while its rendering scope is open.
	post_chain_draw_sky :: proc(cmd: vk.CommandBuffer, frame_ctx: ^Frame_Context_State) {
	st := &BF_GPU_STATE.vulkan.post_chain
	if !st.initialized do return
	if st.pipeline_sky == nil || !st.post_env_valid || render_probe_skip_sky() do return

	pipeline, layout := vulkan_pipeline_vk(st.pipeline_sky)
	if pipeline == {} || layout == {} do return

	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= POST_STATIC_SET_COUNT do return

	vulkan_cmd_bind_graphics(cmd, pipeline)
	post_chain_draw_fullscreen(cmd, layout, st.post_sets[slot], PC_Post_Pass {
		frame_global_context_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
	})
}

// Editor ground grid: drawn after the sky in the geometry scope. Only the
// editor viewport shows it; game builds and tool previews (preview_active) skip
// it, as does a hidden viewport tab.
post_chain_draw_editor_grid :: proc(cmd: vk.CommandBuffer, frame_ctx: ^Frame_Context_State) {
	st := &BF_GPU_STATE.vulkan.post_chain
	if !st.initialized do return
	if st.pipeline_editor_grid == nil do return
	if !Core.engine_is_editor() || BF_GPU_STATE.module.preview_active || !scene_visible() do return
	if render_probe_skip_sky() do return

	pipeline, layout := vulkan_pipeline_vk(st.pipeline_editor_grid)
	if pipeline == {} || layout == {} do return

	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= POST_STATIC_SET_COUNT do return

	vulkan_cmd_bind_graphics(cmd, pipeline)
	post_chain_draw_fullscreen(cmd, layout, st.post_sets[slot], PC_Post_Pass {
		frame_global_context_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
	})
}

@(private)
post_chain_draw_fullscreen :: proc(
	cmd: vk.CommandBuffer,
	layout: vk.PipelineLayout,
	set: vk.DescriptorSet,
	pc: PC_Post_Pass,
) {
	if set != {} {
		sets := [1]vk.DescriptorSet{set}
		vulkan_descriptor_bind_classic_sets(cmd, .GRAPHICS, layout, 0, 1, &sets[0])
	}
	pc_copy := pc
	vk.CmdPushConstants(
		cmd, layout, {.VERTEX, .FRAGMENT}, 0,
		u32(size_of(PC_Post_Pass)), transmute([^]u8)&pc_copy,
	)
	vk.CmdDraw(cmd, 3, 1, 0, 0)
}

// Camera-wrapped precipitation billboards. When the overlay target exists it is
// drawn there with a transparent clear and composited after AO, so occlusion
// only darkens geometry; a missing target falls back to drawing into HDR. The
// scene depth image is read-only in the post chain, so the shader fades sprites
// into geometry instead of needing a second depth attachment.
// Returns true when the precipitation overlay target holds this frame's sprites.
@(private)
post_chain_record_precipitation :: proc(cmd: vk.CommandBuffer, frame_ctx: ^Frame_Context_State) -> bool {
	st := &BF_GPU_STATE.vulkan.post_chain
	if st.pipeline_precip == nil || st.hdr.image == {} do return false
	fc := &frame_ctx.frame_ctx
	precip_type := fc.weather_precip_type
	intensity := clamp(fc.weather_precip_intensity, 0.0, 1.0)
	count := weather_precip_instance_count(precip_type, intensity, fc.weather_storm, gpu_low_tier())
	if count == 0 do return false

	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= POST_STATIC_SET_COUNT do return false
	pipeline, layout := vulkan_pipeline_vk(st.pipeline_precip)
	if pipeline == {} || layout == {} do return false
	if st.post_sets[slot] == {} do return false

	use_overlay := st.precip.image != {}
	target: ^Post_Target = &st.hdr
	clear: [4]f32 = {0, 0, 0, 1}
	if use_overlay {
		target = &st.precip
		clear = {0, 0, 0, 0}
	}
	post_chain_transition_color(cmd, target.image, target.layout, .COLOR_ATTACHMENT_OPTIMAL)
	target.layout = .COLOR_ATTACHMENT_OPTIMAL

	post_chain_begin_rendering(cmd, target.view, .COLOR_ATTACHMENT_OPTIMAL, st.render_extent, clear, !use_overlay)
	vulkan_cmd_bind_graphics(cmd, pipeline)
	post_chain_set_viewport(cmd, st.render_extent)
	bind_set := st.post_sets[slot]
	if use_overlay && st.post_aux_sets[slot] != {} {
		// Auxiliary set binds no view of the overlay target; the shader only
		// samples depth (binding 3), so this avoids a render-target feedback hazard.
		bind_set = st.post_aux_sets[slot]
	}
	sets := [1]vk.DescriptorSet{bind_set}
	vulkan_descriptor_bind_classic_sets(cmd, .GRAPHICS, layout, 0, 1, &sets[0])
	pc := PC_Precip {
		frame_global_context_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		mode                             = 0,
	}
	vk.CmdPushConstants(cmd, layout, {.VERTEX, .FRAGMENT}, 0, u32(size_of(PC_Precip)), transmute([^]u8)&pc)
	vk.CmdDraw(cmd, 6, count, 0, 0)
	splash_count := weather_precip_splash_count(
		precip_type, intensity, gpu_low_tier(), fc.weather_storm)
	if splash_count > 0 {
		pc.mode = 1
		vk.CmdPushConstants(cmd, layout, {.VERTEX, .FRAGMENT}, 0, u32(size_of(PC_Precip)), transmute([^]u8)&pc)
		vk.CmdDraw(cmd, 6, splash_count, 0, 0)
		ripple_count := weather_precip_puddle_ripple_count(
			precip_type, intensity, gpu_low_tier(), fc.weather_storm)
		if ripple_count > 0 {
			pc.mode = 2
			vk.CmdPushConstants(cmd, layout, {.VERTEX, .FRAGMENT}, 0, u32(size_of(PC_Precip)), transmute([^]u8)&pc)
			vk.CmdDraw(cmd, 6, ripple_count, 0, 0)
		}
	}
	vk.CmdEndRendering(cmd)

	post_chain_transition_color(cmd, target.image, .COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
	target.layout = .SHADER_READ_ONLY_OPTIMAL
	return use_overlay
}

// Half-res screen-space god rays: build the sky sun-visibility mask from the
// baked cloud-shadow grids and blur it toward the sun. Runs only on the high
// tier with the procedural/hybrid cloud deck active and the sun up.
@(private)
post_chain_record_godrays :: proc(cmd: vk.CommandBuffer, frame_ctx: ^Frame_Context_State) -> bool {
	st := &BF_GPU_STATE.vulkan.post_chain
	if st.pipeline_godrays == nil || st.godray.image == {} || st.godray_mask.image == {} {
		return false
	}
	if gpu_low_tier() do return false
	fc := &frame_ctx.frame_ctx
	if (fc.sky_flags & 4) == 0 do return false
	if fc.sun_dir_y <= 0.005 do return false
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= POST_STATIC_SET_COUNT do return false
	if st.post_sets[slot] == {} do return false
	pipeline, layout := vulkan_pipeline_vk(st.pipeline_godrays)
	if pipeline == {} || layout == {} do return false
	frame_addr := frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr

	post_chain_transition_color(cmd, st.godray_mask.image, st.godray_mask.layout, .COLOR_ATTACHMENT_OPTIMAL)
	st.godray_mask.layout = .COLOR_ATTACHMENT_OPTIMAL
	post_chain_begin_rendering(cmd, st.godray_mask.view, .COLOR_ATTACHMENT_OPTIMAL, st.godray_mask.extent, {0, 0, 0, 0})
	vulkan_cmd_bind_graphics(cmd, pipeline)
	post_chain_set_viewport(cmd, st.godray_mask.extent)
	mask_set := st.post_aux_sets[slot]
	if mask_set == {} do mask_set = st.post_sets[slot]
	post_chain_draw_fullscreen(cmd, layout, mask_set, PC_Post_Pass {
		frame_global_context_buffer_addr = frame_addr,
		param                            = 0.0,
	})
	vk.CmdEndRendering(cmd)
	post_chain_transition_color(cmd, st.godray_mask.image, st.godray_mask.layout, .SHADER_READ_ONLY_OPTIMAL)
	st.godray_mask.layout = .SHADER_READ_ONLY_OPTIMAL

	post_chain_transition_color(cmd, st.godray.image, st.godray.layout, .COLOR_ATTACHMENT_OPTIMAL)
	st.godray.layout = .COLOR_ATTACHMENT_OPTIMAL
	post_chain_begin_rendering(cmd, st.godray.view, .COLOR_ATTACHMENT_OPTIMAL, st.godray.extent, {0, 0, 0, 0})
	vulkan_cmd_bind_graphics(cmd, pipeline)
	post_chain_set_viewport(cmd, st.godray.extent)
	blur_set := st.post_godray_sets[slot]
	if blur_set == {} do blur_set = st.post_sets[slot]
	post_chain_draw_fullscreen(cmd, layout, blur_set, PC_Post_Pass {
		frame_global_context_buffer_addr = frame_addr,
		param                            = 1.0,
	})
	vk.CmdEndRendering(cmd)
	post_chain_transition_color(cmd, st.godray.image, st.godray.layout, .SHADER_READ_ONLY_OPTIMAL)
	st.godray.layout = .SHADER_READ_ONLY_OPTIMAL
	return true
}

// Called once per frame after geometry; false only for a fatal recording error.
post_chain_record :: proc(
	cmd: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
	image_index: u32,
) -> bool {
	st := &BF_GPU_STATE.vulkan.post_chain
	if !st.initialized do return true
	if cmd == {} || frame_ctx == nil do return false
	if st.hdr.image == {} {
		vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
		vulkan_transition_swapchain_to_present(cmd, image_index)
		return true
	}

	settings := post_settings_for_profile(post_settings_sanitize(BF_GPU_STATE.module.settings.post))
	frame_addr := frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr
	dt := BF_GPU_STATE.module.frame_dt
	if !(dt > 0.0) do dt = 1.0 / 60.0

	if render_probe_skip_post() {
		vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
		vulkan_transition_swapchain_to_present(cmd, image_index)
		return true
	}

	exposure_state_addr: u64
	if settings.exposure_mode == .Auto {
		exposure_state_addr = post_chain_record_exposure(cmd, frame_ctx, settings)
		if exposure_state_addr != 0 {
			post_chain_compute_barrier(cmd)
		}
	}
	exposure := post_chain_resolved_exposure(settings, exposure_state_addr)
	if !debug_view_raw_geometry() {
		_ = post_chain_record_froxel(cmd, frame_ctx)
	}

	debug_flags := post_chain_debug_flags()
	debug_raw := debug_view_raw_geometry()
	analytic_fog_active := false
	if !debug_raw {
		analytic_fog_active = post_chain_record_analytic_fog(cmd, frame_ctx)
	}

	debug_ao := (debug_flags & POST_FLAG_DEBUG_AO) != 0
	ao_mode := settings.ao_mode
	if debug_ao && ao_mode == .Off do ao_mode = .GTAO
	ao_active := false
	st.rtao.last_frame_active = false
	if !debug_raw && ao_mode != .Off && st.ao.image != {} {
		switch ao_mode {
		case .SSAO:
			if st.pipeline_ssao != nil {
				post_chain_record_ssao(cmd, frame_addr)
				ao_active = true
			}
		case .GTAO:
			if st.pipeline_gtao != nil && st.pipeline_gtao_denoise != nil && st.ao_raw.image != {} {
				post_chain_record_gtao(cmd, frame_addr, settings)
				ao_active = true
			}
		case .Cortao:
			if !gpu_low_tier() && vulkan_cortao_record(cmd, frame_ctx, settings) {
				ao_active = true
			} else if st.pipeline_gtao != nil && st.pipeline_gtao_denoise != nil && st.ao_raw.image != {} {
				// Low-tier devices and devices without CORTAO storage support keep
				// the GTAO path.
				post_chain_record_gtao(cmd, frame_addr, settings)
				ao_active = true
			}
		case .RTAO:
			if !gpu_low_tier() && vulkan_rtao_record(cmd, frame_ctx, settings) {
				st.rtao.last_frame_active = true
				ao_active = true
			} else if st.pipeline_gtao != nil && st.pipeline_gtao_denoise != nil && st.ao_raw.image != {} {
				// Without hardware ray tracing or when RTAO failed to initialize
				// the device keeps the GTAO path.
				post_chain_record_gtao(cmd, frame_addr, settings)
				ao_active = true
			}
		case .Off:
		}
	}

	precip_target_active := false
	if !debug_raw {
		precip_target_active = post_chain_record_precipitation(cmd, frame_ctx)
	}
	godray_active := false
	if !debug_raw {
		godray_active = post_chain_record_godrays(cmd, frame_ctx)
	}

	bloom_available := !debug_raw && (settings.bloom || (debug_flags & POST_FLAG_DEBUG_BLOOM) != 0) &&
	                   st.bloom.image != {} && st.pipeline_bloom != nil
	if bloom_available {
		post_chain_transition_color(cmd, st.bloom.image, st.bloom.layout, .COLOR_ATTACHMENT_OPTIMAL)
		st.bloom.layout = .COLOR_ATTACHMENT_OPTIMAL

		bloom_pipeline, bloom_layout := vulkan_pipeline_vk(st.pipeline_bloom)
		slot := int(BF_GPU_STATE.vulkan.frame_index)
		post_chain_begin_rendering(cmd, st.bloom.view, .COLOR_ATTACHMENT_OPTIMAL, st.bloom.extent)
		vulkan_cmd_bind_graphics(cmd, bloom_pipeline)
		post_chain_set_viewport(cmd, st.bloom.extent)
		post_chain_draw_fullscreen(cmd, bloom_layout, st.post_sets[slot], PC_Post_Pass {
			frame_global_context_buffer_addr = frame_addr,
			exposure_state_buffer_addr       = exposure_state_addr,
			param  = 1.0 / f32(max(st.bloom.extent.width, 1)),
			param2 = 1.0 / f32(max(st.bloom.extent.height, 1)),
			exposure = exposure,
		})
		vk.CmdEndRendering(cmd)

		post_chain_transition_color(cmd, st.bloom.image, st.bloom.layout, .SHADER_READ_ONLY_OPTIMAL)
		st.bloom.layout = .SHADER_READ_ONLY_OPTIMAL
	}

	if st.ao.image != {} && st.ao.layout == .UNDEFINED {
		post_chain_transition_color(cmd, st.ao.image, .UNDEFINED, .COLOR_ATTACHMENT_OPTIMAL)
		post_chain_transition_color(cmd, st.ao.image, .COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
		st.ao.layout = .SHADER_READ_ONLY_OPTIMAL
	}
	if st.ao_raw.image != {} && st.ao_raw.layout == .UNDEFINED {
		post_chain_transition_color(cmd, st.ao_raw.image, .UNDEFINED, .COLOR_ATTACHMENT_OPTIMAL)
		post_chain_transition_color(cmd, st.ao_raw.image, .COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
		st.ao_raw.layout = .SHADER_READ_ONLY_OPTIMAL
	}
	if st.bloom.image != {} && st.bloom.layout == .UNDEFINED {
		post_chain_transition_color(cmd, st.bloom.image, .UNDEFINED, .COLOR_ATTACHMENT_OPTIMAL)
		post_chain_transition_color(cmd, st.bloom.image, .COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
		st.bloom.layout = .SHADER_READ_ONLY_OPTIMAL
	}
	if st.overdraw.image != {} && st.overdraw.layout == .UNDEFINED {
		post_chain_transition_color(cmd, st.overdraw.image, .UNDEFINED, .COLOR_ATTACHMENT_OPTIMAL)
		post_chain_transition_color(cmd, st.overdraw.image, .COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
		st.overdraw.layout = .SHADER_READ_ONLY_OPTIMAL
	}

	swap_extent := BF_GPU_STATE.vulkan.swapchain.extent
	smaa_mode := settings.aa == .Smaa || settings.aa == .SmaaDepth ||
		settings.aa == .Msaa2xSmaa || settings.aa == .Msaa4xSmaa
	smaa_depth := settings.aa == .SmaaDepth ||
		settings.aa == .Msaa2xSmaa || settings.aa == .Msaa4xSmaa
	fxaa_active := settings.aa == .Fxaa && st.ldr.image != {} && st.pipeline_fxaa != nil
	smaa_active := smaa_mode && st.ldr.image != {} && vulkan_smaa_ready()
	cmaa2_active := settings.aa == .Cmaa2 && st.ldr.image != {} && vulkan_cmaa2_ready()
	aa_active := fxaa_active || smaa_active || cmaa2_active
	upscaled := st.render_extent.width < swap_extent.width ||
		st.render_extent.height < swap_extent.height
	downscaled := st.render_extent.width > swap_extent.width ||
		st.render_extent.height > swap_extent.height
	ext_post := extension_has_post_hooks()
	// Supersampled with no AA/post work resolves straight into the swapchain
	// from composite; everything else needs the LDR target (output sized).
	use_ldr := (upscaled || aa_active || ext_post) && st.ldr.image != {}

	composite_view: vk.ImageView
	composite_extent: vk.Extent2D
	if use_ldr {
		composite_view = st.ldr.view
		composite_extent = st.ldr.extent
		post_chain_transition_ldr(cmd, st.ldr.layout, .COLOR_ATTACHMENT_OPTIMAL)
		st.ldr.layout = .COLOR_ATTACHMENT_OPTIMAL
	} else {
		vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
		composite_view = BF_GPU_STATE.vulkan.swapchain.image_views[image_index]
		composite_extent = swap_extent
	}

	flags := debug_flags
	if ao_active do flags |= POST_FLAG_AO_ACTIVE
	if bloom_available do flags |= POST_FLAG_BLOOM_ACTIVE
	if godray_active do flags |= POST_FLAG_GODRAYS_ACTIVE
	if analytic_fog_active do flags |= POST_FLAG_ANALYTIC_FOG_ACTIVE
	if precip_target_active do flags |= POST_FLAG_PRECIP_TARGET_ACTIVE
	if ao_active && post_ao_foliage_route_enabled() && st.foliage_mask.image != {} &&
	   traditional_leaf_mask_frame_valid(frame_ctx.frame_idx) {
		flags |= POST_FLAG_AO_FOLIAGE_ROUTE
	}
	diag_record_post_state(settings, settings.exposure_mode == .Auto ? 0.0 : exposure)

	info := extension_frame_info_fill(cmd, exposure, exposure_state_addr, debug_view_ordinal())
	info.image_index = image_index
	_ = extension_hooks_on_before_composite(&info)

	composite_pipeline, composite_layout := vulkan_pipeline_vk(st.pipeline_composite)
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	// param2 is the supersample ratio the composite box-filters scatter source
	// reads by; 1 disables the box path.
	downsample_ratio := f32(1.0)
	if downscaled && composite_extent.height > 0 {
		downsample_ratio = max(
			f32(max(st.render_extent.height, 1)) / f32(max(composite_extent.height, 1)),
			f32(1.0),
		)
	}
	post_chain_begin_rendering(cmd, composite_view, .COLOR_ATTACHMENT_OPTIMAL, composite_extent, {0, 0, 0, 0})
	vulkan_cmd_bind_graphics(cmd, composite_pipeline)
	post_chain_set_viewport(cmd, composite_extent)
	post_chain_draw_fullscreen(cmd, composite_layout, st.post_sets[slot], PC_Post_Pass {
		frame_global_context_buffer_addr = frame_addr,
		exposure_state_buffer_addr       = exposure_state_addr,
		param                            = bloom_available ? settings.bloom_strength : 0.0,
		param2                           = downsample_ratio,
		exposure                         = exposure,
		tonemap                          = u32(settings.tonemap),
		flags                            = flags,
		debug_view                       = debug_view_ordinal(),
	})
	vk.CmdEndRendering(cmd)

	if ext_post {
		info = extension_frame_info_fill(cmd, exposure, exposure_state_addr, debug_view_ordinal())
		info.image_index = image_index
		_ = extension_hooks_on_after_composite(&info)
	}
	_ = extension_hooks_on_frame_end(cmd)

	if !use_ldr && !vulkan_meshlet_initialized() && gpu_ui_frame_drawable() && vulkan_ui_draw(cmd, image_index) {
		UI_RENDER.ui_consumed = true
	}

	if aa_active {
		post_chain_transition_ldr(cmd, st.ldr.layout, .SHADER_READ_ONLY_OPTIMAL)
		st.ldr.layout = .SHADER_READ_ONLY_OPTIMAL
		if smaa_active {
			if vulkan_smaa_record(cmd, image_index, frame_addr, smaa_depth) do return true
			if BF_GPU_STATE.vulkan.swapchain.image_layouts[image_index] != .COLOR_ATTACHMENT_OPTIMAL {
				vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
			}
			vulkan_transition_swapchain_to_present(cmd, image_index)
			return true
		}
		if cmaa2_active {
			if vulkan_cmaa2_record(cmd, image_index, frame_addr) do return true
			if BF_GPU_STATE.vulkan.swapchain.image_layouts[image_index] != .COLOR_ATTACHMENT_OPTIMAL {
				vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
			}
			vulkan_transition_swapchain_to_present(cmd, image_index)
			return true
		}
		vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
		return post_chain_record_fxaa(cmd, image_index, frame_addr)
	}

	if use_ldr {
		// A scaled resolve with no AA pass still sharpens on upscale instead of
		// falling through to a blurry hardware blit.
		scaled := upscaled || downscaled
		if scaled && st.pipeline_fxaa != nil {
			post_chain_transition_ldr(cmd, st.ldr.layout, .SHADER_READ_ONLY_OPTIMAL)
			st.ldr.layout = .SHADER_READ_ONLY_OPTIMAL
			if BF_GPU_STATE.vulkan.swapchain.image_layouts[image_index] != .COLOR_ATTACHMENT_OPTIMAL {
				vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
			}
			return post_chain_record_fxaa(cmd, image_index, frame_addr, true)
		}
		post_chain_blit_to_swapchain(cmd, image_index)
		return true
	}

	vulkan_transition_swapchain_to_present(cmd, image_index)
	return true
}

@(private)
post_chain_resolved_exposure :: proc(settings: Post_Settings, exposure_state_addr: u64) -> f32 {
	#partial switch settings.exposure_mode {
	case .Manual:
		return post_exposure_from_ev100(settings.exposure_ev)
	case .Auto:
		if exposure_state_addr != 0 {
			// Composite reads adapted value from state buffer; push constant is fallback.
			return 1.0
		}
	}
	exposure := BF_GPU_STATE.module.environment.exposure
	if !(exposure > 0) do exposure = 1.0
	return exposure
}

@(private)
post_chain_debug_flags :: proc() -> u32 {
	when ODIN_DEBUG {
		#partial switch BF_GPU_STATE.module.debug.view {
		case .AmbientOcclusion: return POST_FLAG_DEBUG_AO
		case .Bloom:            return POST_FLAG_DEBUG_BLOOM
		case:                   return 0
		}
	}
	return 0
}

@(private)
post_chain_begin_rendering :: proc(
	cmd: vk.CommandBuffer,
	view: vk.ImageView,
	layout: vk.ImageLayout,
	extent: vk.Extent2D,
	// Swapchain targets are not custom-clear-compressible, so the GPU only
	// fast-clears all-0 or all-1. Composite/FXAA write fullscreen; colour never shows.
	clear: [4]f32 = {0, 0, 0, 1},
	// Preserve existing contents (e.g. precipitation drawn into HDR).
	load: bool = false,
) {
	attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = view,
		imageLayout = layout,
		loadOp      = .CLEAR,
		storeOp     = .STORE,
		clearValue  = vk.ClearValue{color = vk.ClearColorValue{float32 = clear}},
	}
	if load do attachment.loadOp = .LOAD
	info := vk.RenderingInfo {
		sType                = .RENDERING_INFO,
		renderArea           = vk.Rect2D{offset = {0, 0}, extent = extent},
		layerCount           = 1,
		colorAttachmentCount = 1,
		pColorAttachments    = &attachment,
	}
	vk.CmdBeginRendering(cmd, &info)
}

@(private)
post_chain_set_viewport :: proc(cmd: vk.CommandBuffer, extent: vk.Extent2D) {
	viewport := vk.Viewport {
		x = 0, y = 0,
		width    = f32(extent.width),
		height   = f32(extent.height),
		minDepth = 0, maxDepth = 1,
	}
	scissor := vk.Rect2D{offset = {0, 0}, extent = extent}
	vk.CmdSetViewport(cmd, 0, 1, &viewport)
	vk.CmdSetScissor(cmd, 0, 1, &scissor)
}

// Maps the fullscreen pass into the editor viewport cell; targets are already
// clip-sized, so UV 0..1 maps the cell exactly.
@(private)
post_chain_set_viewport_rect :: proc(cmd: vk.CommandBuffer, rect: vk.Rect2D) {
	viewport := vk.Viewport {
		x = f32(rect.offset.x), y = f32(rect.offset.y),
		width    = f32(rect.extent.width),
		height   = f32(rect.extent.height),
		minDepth = 0, maxDepth = 1,
	}
	scissor := rect
	vk.CmdSetViewport(cmd, 0, 1, &viewport)
	vk.CmdSetScissor(cmd, 0, 1, &scissor)
}

// Offset render area variant for the final present pass into the viewport cell.
@(private)
post_chain_begin_rendering_rect :: proc(
	cmd: vk.CommandBuffer,
	view: vk.ImageView,
	layout: vk.ImageLayout,
	rect: vk.Rect2D,
	clear: [4]f32 = {0, 0, 0, 1},
) {
	attachment := vk.RenderingAttachmentInfo {
		sType       = .RENDERING_ATTACHMENT_INFO,
		imageView   = view,
		imageLayout = layout,
		loadOp      = .CLEAR,
		storeOp     = .STORE,
		clearValue  = vk.ClearValue{color = vk.ClearColorValue{float32 = clear}},
	}
	info := vk.RenderingInfo {
		sType                = .RENDERING_INFO,
		renderArea           = rect,
		layerCount           = 1,
		colorAttachmentCount = 1,
		pColorAttachments    = &attachment,
	}
	vk.CmdBeginRendering(cmd, &info)
}

@(private)
post_chain_record_ssao :: proc(cmd: vk.CommandBuffer, frame_addr: u64) {
	st := &BF_GPU_STATE.vulkan.post_chain
	post_chain_transition_color(cmd, st.ao.image, st.ao.layout, .COLOR_ATTACHMENT_OPTIMAL)
	st.ao.layout = .COLOR_ATTACHMENT_OPTIMAL

	pipeline, layout := vulkan_pipeline_vk(st.pipeline_ssao)
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	post_chain_begin_rendering(cmd, st.ao.view, .COLOR_ATTACHMENT_OPTIMAL, st.ao.extent)
	vulkan_cmd_bind_graphics(cmd, pipeline)
	post_chain_set_viewport(cmd, st.ao.extent)
	post_chain_draw_fullscreen(cmd, layout, st.post_sets[slot], PC_Post_Pass {
		frame_global_context_buffer_addr = frame_addr,
	})
	vk.CmdEndRendering(cmd)

	post_chain_transition_color(cmd, st.ao.image, st.ao.layout, .SHADER_READ_ONLY_OPTIMAL)
	st.ao.layout = .SHADER_READ_ONLY_OPTIMAL
}

// Caps AO cost on integrated GPUs without mutating the user's configured values.
@(private)
gtao_effective_slices :: proc(slices: u32) -> u32 {
	if !gpu_low_tier() do return slices
	return min(slices, GTAO_LOW_TIER_SLICES)
}

@(private)
gtao_effective_steps :: proc(steps: u32) -> u32 {
	if !gpu_low_tier() do return steps
	return min(steps, GTAO_LOW_TIER_STEPS)
}

// Horizon pass into raw target, edge-aware denoise into composite-facing AO;
// both share PC_GTAO.
@(private)
post_chain_record_gtao :: proc(cmd: vk.CommandBuffer, frame_addr: u64, settings: Post_Settings) {
	st := &BF_GPU_STATE.vulkan.post_chain
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	pc := PC_GTAO {
		frame_global_context_buffer_addr = frame_addr,
		radius                           = settings.ao_radius,
		intensity                        = settings.ao_intensity,
		power                            = settings.ao_power,
		slices                           = gtao_effective_slices(settings.gtao_slices),
		steps                            = gtao_effective_steps(settings.gtao_steps),
	}

	post_chain_transition_color(cmd, st.ao_raw.image, st.ao_raw.layout, .COLOR_ATTACHMENT_OPTIMAL)
	st.ao_raw.layout = .COLOR_ATTACHMENT_OPTIMAL
	pipeline, layout := vulkan_pipeline_vk(st.pipeline_gtao)
	post_chain_begin_rendering(cmd, st.ao_raw.view, .COLOR_ATTACHMENT_OPTIMAL, st.ao_raw.extent)
	vulkan_cmd_bind_graphics(cmd, pipeline)
	post_chain_set_viewport(cmd, st.ao_raw.extent)
	post_chain_draw_fullscreen_gtao(cmd, layout, st.post_sets[slot], pc)
	vk.CmdEndRendering(cmd)
	post_chain_transition_color(cmd, st.ao_raw.image, st.ao_raw.layout, .SHADER_READ_ONLY_OPTIMAL)
	st.ao_raw.layout = .SHADER_READ_ONLY_OPTIMAL

	post_chain_transition_color(cmd, st.ao.image, st.ao.layout, .COLOR_ATTACHMENT_OPTIMAL)
	st.ao.layout = .COLOR_ATTACHMENT_OPTIMAL
	denoise_pipeline, denoise_layout := vulkan_pipeline_vk(st.pipeline_gtao_denoise)
	post_chain_begin_rendering(cmd, st.ao.view, .COLOR_ATTACHMENT_OPTIMAL, st.ao.extent)
	vulkan_cmd_bind_graphics(cmd, denoise_pipeline)
	post_chain_set_viewport(cmd, st.ao.extent)
	post_chain_draw_fullscreen_gtao(cmd, denoise_layout, st.post_sets[slot], pc)
	vk.CmdEndRendering(cmd)
	post_chain_transition_color(cmd, st.ao.image, st.ao.layout, .SHADER_READ_ONLY_OPTIMAL)
	st.ao.layout = .SHADER_READ_ONLY_OPTIMAL
}

@(private)
post_chain_draw_fullscreen_gtao :: proc(
	cmd: vk.CommandBuffer,
	layout: vk.PipelineLayout,
	set: vk.DescriptorSet,
	pc: PC_GTAO,
) {
	if set != {} {
		sets := [1]vk.DescriptorSet{set}
		vulkan_descriptor_bind_classic_sets(cmd, .GRAPHICS, layout, 0, 1, &sets[0])
	}
	pc_copy := pc
	// Layout declares push range for every bound stage; fullscreen vertex shader
	// ignores these bytes, but stageFlags must cover VERTEX|FRAGMENT.
	vk.CmdPushConstants(
		cmd, layout, {.VERTEX, .FRAGMENT}, 0,
		u32(size_of(PC_GTAO)), transmute([^]u8)&pc_copy,
	)
	vk.CmdDraw(cmd, 3, 1, 0, 0)
}

// Records the sun contact-shadow march (raw target) and its spatial filter
// (final target sampled during opaque shading). Called from the traditional
// geometry pass between the depth prepass and shading; the caller transitions
// the depth attachment to read-only around this call. Returns false when the
// feature is unavailable so the caller can leave the shading flag off.
post_chain_record_sun_contact :: proc(
	cmd: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
) -> bool {
	st := &BF_GPU_STATE.vulkan.post_chain
	if cmd == {} || frame_ctx == nil do return false
	if st.pipeline_sun_contact == nil || st.pipeline_sun_contact_filter == nil do return false
	if st.sun_contact.image == {} || st.sun_contact_raw.image == {} do return false
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= POST_STATIC_SET_COUNT do return false
	if st.post_sets[slot] == {} do return false
	frame_addr := frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr
	if frame_addr == 0 do return false

	pc := PC_SunContact {
		frame_global_context_buffer_addr = frame_addr,
		surface_thickness                = SUN_CONTACT_SURFACE_THICKNESS,
		bilinear_threshold               = SUN_CONTACT_BILINEAR_THRESHOLD,
		strength                         = SUN_CONTACT_STRENGTH,
		fade_samples                     = SUN_CONTACT_FADE_SAMPLES,
		steps                            = SUN_CONTACT_STEPS,
	}

	// March into the raw target.
	post_chain_transition_color(cmd, st.sun_contact_raw.image, st.sun_contact_raw.layout, .COLOR_ATTACHMENT_OPTIMAL)
	st.sun_contact_raw.layout = .COLOR_ATTACHMENT_OPTIMAL
	march_pipeline, march_layout := vulkan_pipeline_vk(st.pipeline_sun_contact)
	post_chain_begin_rendering(cmd, st.sun_contact_raw.view, .COLOR_ATTACHMENT_OPTIMAL, st.sun_contact_raw.extent)
	vulkan_cmd_bind_graphics(cmd, march_pipeline)
	post_chain_set_viewport(cmd, st.sun_contact_raw.extent)
	post_chain_draw_fullscreen_sun_contact(cmd, march_layout, st.post_sets[slot], pc)
	vk.CmdEndRendering(cmd)
	post_chain_transition_color(cmd, st.sun_contact_raw.image, st.sun_contact_raw.layout, .SHADER_READ_ONLY_OPTIMAL)
	st.sun_contact_raw.layout = .SHADER_READ_ONLY_OPTIMAL

	// Depth-aware 3x3 filter into the target the shading pass samples.
	post_chain_transition_color(cmd, st.sun_contact.image, st.sun_contact.layout, .COLOR_ATTACHMENT_OPTIMAL)
	st.sun_contact.layout = .COLOR_ATTACHMENT_OPTIMAL
	filter_pipeline, filter_layout := vulkan_pipeline_vk(st.pipeline_sun_contact_filter)
	post_chain_begin_rendering(cmd, st.sun_contact.view, .COLOR_ATTACHMENT_OPTIMAL, st.sun_contact.extent)
	vulkan_cmd_bind_graphics(cmd, filter_pipeline)
	post_chain_set_viewport(cmd, st.sun_contact.extent)
	post_chain_draw_fullscreen_sun_contact(cmd, filter_layout, st.post_sets[slot], pc)
	vk.CmdEndRendering(cmd)
	post_chain_transition_color(cmd, st.sun_contact.image, st.sun_contact.layout, .SHADER_READ_ONLY_OPTIMAL)
	st.sun_contact.layout = .SHADER_READ_ONLY_OPTIMAL
	return true
}

@(private)
post_chain_draw_fullscreen_sun_contact :: proc(
	cmd: vk.CommandBuffer,
	layout: vk.PipelineLayout,
	set: vk.DescriptorSet,
	pc: PC_SunContact,
) {
	if set != {} {
		sets := [1]vk.DescriptorSet{set}
		vulkan_descriptor_bind_classic_sets(cmd, .GRAPHICS, layout, 0, 1, &sets[0])
	}
	pc_copy := pc
	vk.CmdPushConstants(
		cmd, layout, {.VERTEX, .FRAGMENT}, 0,
		u32(size_of(PC_SunContact)), transmute([^]u8)&pc_copy,
	)
	vk.CmdDraw(cmd, 3, 1, 0, 0)
}

@(private)
post_chain_record_fxaa :: proc(
	cmd: vk.CommandBuffer, image_index: u32, frame_addr: u64, sharpen_only := false,
) -> bool {
	st := &BF_GPU_STATE.vulkan.post_chain
	pipeline, layout := vulkan_pipeline_vk(st.pipeline_fxaa)
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	swap_extent := BF_GPU_STATE.vulkan.swapchain.extent
	clip := scene_clip_rect(swap_extent)
	post_chain_begin_rendering_rect(cmd, BF_GPU_STATE.vulkan.swapchain.image_views[image_index], .COLOR_ATTACHMENT_OPTIMAL, clip, {0, 0, 0, 0})
	vulkan_cmd_bind_graphics(cmd, pipeline)
	post_chain_set_viewport_rect(cmd, clip)
	source_extent := st.ldr.extent
	if source_extent.width == 0 || source_extent.height == 0 do source_extent = st.render_extent
	scaled_fxaa := source_extent.width != swap_extent.width ||
		source_extent.height != swap_extent.height
	flags: u32 = BF_GPU_STATE.vulkan.profile.discrete ? 0 : POST_FLAG_FXAA_LOW
	if sharpen_only do flags |= POST_FLAG_FXAA_SHARPEN_ONLY
	if scaled_fxaa do flags |= POST_FLAG_FXAA_SHARPEN
	post_chain_draw_fullscreen(cmd, layout, st.post_sets[slot], PC_Post_Pass {
		frame_global_context_buffer_addr = frame_addr,
		param  = 1.0 / f32(max(source_extent.width, 1)),
		param2 = 1.0 / f32(max(source_extent.height, 1)),
		// Integrated GPUs use the shorter FXAA edge search.
		flags  = flags,
	})
	vk.CmdEndRendering(cmd)
	vulkan_transition_swapchain_to_present(cmd, image_index)
	return true
}


@(private)
post_chain_exposure_buffers :: proc() -> (histogram: Gpu_Buffer_Entry, state: Gpu_Buffer_Entry, ok: bool) {
	fc := &BF_GPU_STATE.module.frame_ctx
	histogram = fc.buffers[Gpu_Buffer_Kind.Exposure_Histogram]
	state = fc.buffers[Gpu_Buffer_Kind.Exposure_State]
	ok = histogram.handle != Gpu_Buffer_Handle(0) && state.handle != Gpu_Buffer_Handle(0) &&
	     histogram.device_addr != 0 && state.device_addr != 0
	return
}

@(private)
post_chain_seed_exposure :: proc() {
	st := &BF_GPU_STATE.vulkan.post_chain
	if st.exposure_seeded do return
	histogram, state, ok := post_chain_exposure_buffers()
	if !ok do return
	if BF_GPU_STATE.module.backend == nil || BF_GPU_STATE.module.backend.upload_buffer_immediate == nil do return

	bins: [257]u32
	initial := Gpu_Exposure_State {
		exposure          = 0.0, // adaptation adopts the first target immediately
		average_luminance = 0.0,
	}
	seed_ok := BF_GPU_STATE.module.backend.upload_buffer_immediate(histogram.handle, raw_data(bins[:]), u64(size_of(bins)))
	seed_ok &= BF_GPU_STATE.module.backend.upload_buffer_immediate(state.handle, &initial, u64(size_of(Gpu_Exposure_State)))
	st.exposure_seeded = seed_ok
	if !seed_ok {
		log.warn("[BF_GPU/Vulkan] post chain: exposure buffer seeding failed; auto exposure resets on first read")
	}
}

// Dispatches histogram and adaptation compute passes; returns state buffer
// address for the composite.
@(private)
post_chain_record_exposure :: proc(
	cmd: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
	settings: Post_Settings,
) -> u64 {
	st := &BF_GPU_STATE.vulkan.post_chain
	if st.pipeline_exposure_histogram == nil || st.pipeline_exposure_adapt == nil do return 0

	histogram, state, ok := post_chain_exposure_buffers()
	if !ok do return 0

	fid := int(BF_GPU_STATE.vulkan.frame_index)
	if fid < 0 || fid >= MAX_FRAMES_IN_FLIGHT do return 0
	if vulkan_descriptor_backend() == .Set {
		persistent := vulkan_descriptor_sets_get().persistent[fid]
		if persistent == {} do return 0
	}

	dt := BF_GPU_STATE.module.frame_dt
	if !(dt > 0.0) do dt = 1.0 / 60.0
	pc := PC_Exposure {
		frame_global_context_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		histogram_buffer_addr            = histogram.device_addr,
		exposure_state_buffer_addr       = state.device_addr,
		src_texture                      = vulkan_descriptor_bindless_index(st.hdr.handle),
		exposure_ev                      = settings.exposure_ev,
		dt                               = dt,
	}

	histogram_pipeline, histogram_layout := vulkan_pipeline_vk(st.pipeline_exposure_histogram)
	if histogram_pipeline == {} || histogram_layout == {} do return 0
	vk.CmdBindPipeline(cmd, .COMPUTE, histogram_pipeline)
	vulkan_descriptor_bind_sets(cmd, .COMPUTE, histogram_layout, 1, 1, fid)
	vk.CmdPushConstants(cmd, histogram_layout, {.COMPUTE}, 0, u32(size_of(PC_Exposure)), transmute([^]u8)&pc)
	vk.CmdDispatch(cmd, EXPOSURE_HISTOGRAM_GROUPS, EXPOSURE_HISTOGRAM_GROUPS, 1)

	post_chain_compute_barrier(cmd)

	adapt_pipeline, adapt_layout := vulkan_pipeline_vk(st.pipeline_exposure_adapt)
	if adapt_pipeline == {} || adapt_layout == {} do return 0
	vk.CmdBindPipeline(cmd, .COMPUTE, adapt_pipeline)
	vulkan_descriptor_bind_sets(cmd, .COMPUTE, adapt_layout, 1, 1, fid)
	vk.CmdPushConstants(cmd, adapt_layout, {.COMPUTE}, 0, u32(size_of(PC_Exposure)), transmute([^]u8)&pc)
	vk.CmdDispatch(cmd, 1, 1, 1)

	// Make adapted exposure visible to composite buffer_reference reads.
	frame_recorder_compute_to_graphics_barrier(cmd)
	return state.device_addr
}

// Grid of 8x8 16x16 workgroups covers a 128x128 sample grid.
EXPOSURE_HISTOGRAM_GROUPS :: u32(8)

// froxel_rain_spray_active mirrors the rain-spray term shared by Froxel.comp
// and HeightFog.glsl: rain or sleet with enough wind to lift a ground spray veil.
froxel_rain_spray_active :: proc(fc: ^Gpu_Frame_Global_Context) -> bool {
	if fc == nil do return false
	if fc.weather_precip_type != u32(Core.Precip_Type.Rain) &&
	   fc.weather_precip_type != u32(Core.Precip_Type.Sleet) {
		return false
	}
	if !(fc.weather_precip_intensity > 0.001) do return false
	speed := math.sqrt(fc.sky_wind_x * fc.sky_wind_x + fc.sky_wind_z * fc.sky_wind_z)
	return speed > 2.0
}

// froxel_medium_wanted reports whether this frame's fog has a term the froxel
// grid can resolve. Thresholds mirror Froxel.comp. Base height fog and aerosol
// shafts are scaled by (1 - height_fog_blend) inside the grid, so blend == 1
// leaves it empty and the three froxel passes are skipped.
froxel_medium_wanted :: proc(fc: ^Gpu_Frame_Global_Context) -> bool {
	if fc == nil do return false
	if fc.fog_volume_count > 0 do return true
	if fc.weather_drift_intensity > 0.001 || fc.weather_squall > 0.001 do return true
	if froxel_rain_spray_active(fc) do return true
	blend := clamp(fc.fog_height_fog_blend, 0.0, 1.0)
	if blend >= 1.0 do return false
	base_fog := fc.fog_density * max(fc.fog_density_scale, 0.0) > 0.0
	return base_fog || fc.sky_haze > 0.01
}

// post_chain_froxel_wanted is the single activation predicate shared by the
// renderer (when publishing the grid to the frame context) and the recorder, so
// Composite never samples a grid that was not produced this frame.
post_chain_froxel_wanted :: proc(
	fc: ^Gpu_Frame_Global_Context,
	vfog: Core.Volumetric_Fog_Settings,
) -> bool {
	if fc == nil || gpu_low_tier() || !vfog.enabled do return false
	return froxel_medium_wanted(fc)
}

// post_chain_froxel_filter_active reports whether the spatial filter pass runs
// this frame. Zero strength is a no-op per cell, so the dispatch is skipped and
// integration reads the injection grid directly.
post_chain_froxel_filter_active :: proc(vfog: Core.Volumetric_Fog_Settings) -> bool {
	if !(vfog.filter_strength > 0.0) do return false
	st := &BF_GPU_STATE.vulkan.post_chain
	if st.pipeline_froxel_filter == nil || st.froxel_filtered_addr == 0 do return false
	_, layout := vulkan_pipeline_vk(st.pipeline_froxel_filter)
	return layout != {}
}

// post_chain_froxel_grid_addr is the buffer holding this frame's integrated
// froxel result.
post_chain_froxel_grid_addr :: proc(vfog: Core.Volumetric_Fog_Settings) -> u64 {
	st := &BF_GPU_STATE.vulkan.post_chain
	if post_chain_froxel_filter_active(vfog) do return st.froxel_filtered_addr
	return st.froxel_grid_addr
}

// Dispatches the froxel fog injection pass. The grid is built every frame from
// the clustered forward+ light ranges and the directional shadow map, then
// spatially filtered and integrated with no temporal history so moving shadows
// and occluders do not smear between frames. Low-tier devices keep the analytic
// height-fog fallback.
@(private)
post_chain_record_froxel :: proc(
	cmd: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
) -> bool {
	st := &BF_GPU_STATE.vulkan.post_chain
	if st.pipeline_froxel == nil || st.pipeline_froxel_filter == nil ||
	   st.pipeline_froxel_integrate == nil ||
	   st.froxel_grid.buffer == {} || st.froxel_grid_addr == 0 ||
	   st.froxel_filtered.buffer == {} || st.froxel_filtered_addr == 0 {
		return false
	}
	vfog := BF_GPU_STATE.module.volumetric_fog
	fc := &frame_ctx.frame_ctx
	if !post_chain_froxel_wanted(fc, vfog) do return false

	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= MAX_FRAMES_IN_FLIGHT do return false
	pipeline, layout := vulkan_pipeline_vk(st.pipeline_froxel)
	if pipeline == {} || layout == {} do return false

	near_z := frame_ctx.frame_ctx.cluster_near
	far_z := frame_ctx.frame_ctx.cluster_far
	if !(near_z > 0.0) do near_z = 0.1
	if !(far_z > near_z) do far_z = max(near_z * 64.0, 512.0)

	pc := PC_Froxel {
		frame_global_context_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		froxel_buffer_addr               = st.froxel_grid_addr,
		width                            = FROXEL_GRID_WIDTH,
		height                           = FROXEL_GRID_HEIGHT,
		slices                           = FROXEL_GRID_SLICES,
		near_z                           = near_z,
		far_z                            = far_z,
	}

	vk.CmdBindPipeline(cmd, .COMPUTE, pipeline)
	vulkan_descriptor_bind_sets(cmd, .COMPUTE, layout, 0, 3, slot)
	vk.CmdPushConstants(cmd, layout, {.COMPUTE}, 0, u32(size_of(PC_Froxel)), transmute([^]u8)&pc)
	vk.CmdDispatch(
		cmd,
		(FROXEL_GRID_WIDTH + 7) / 8,
		(FROXEL_GRID_HEIGHT + 7) / 8,
		FROXEL_GRID_SLICES,
	)
	post_chain_compute_barrier(cmd)

	// A zero filter strength is a no-op per cell; skipping the dispatch avoids a
	// full-resolution shared-tile load and lets integration read the raw grid.
	filter_strength := clamp(vfog.filter_strength, 0.0, 1.0)
	use_filter := post_chain_froxel_filter_active(vfog)
	if use_filter {
		filter_pipeline, filter_layout := vulkan_pipeline_vk(st.pipeline_froxel_filter)
		fpc := PC_FroxelFilter {
			src_addr = st.froxel_grid_addr,
			dst_addr = st.froxel_filtered_addr,
			strength = filter_strength,
		}
		vk.CmdBindPipeline(cmd, .COMPUTE, filter_pipeline)
		vk.CmdPushConstants(cmd, filter_layout, {.COMPUTE}, 0, u32(size_of(PC_FroxelFilter)), transmute([^]u8)&fpc)
		vk.CmdDispatch(
			cmd,
			(FROXEL_GRID_WIDTH + 3) / 4,
			(FROXEL_GRID_HEIGHT + 3) / 4,
			(FROXEL_GRID_SLICES + 3) / 4,
		)
		post_chain_compute_barrier(cmd)
	}

	integrate_addr := use_filter ? st.froxel_filtered_addr : st.froxel_grid_addr
	if integrate_pipeline, integrate_layout := vulkan_pipeline_vk(st.pipeline_froxel_integrate);
	   integrate_pipeline != {} && integrate_layout != {} {
		ipc := PC_FroxelIntegrate {
			grid_addr = integrate_addr,
			width     = FROXEL_GRID_WIDTH,
			height    = FROXEL_GRID_HEIGHT,
			slices    = FROXEL_GRID_SLICES,
		}
		vk.CmdBindPipeline(cmd, .COMPUTE, integrate_pipeline)
		vk.CmdPushConstants(cmd, integrate_layout, {.COMPUTE}, 0, u32(size_of(PC_FroxelIntegrate)), transmute([^]u8)&ipc)
		vk.CmdDispatch(
			cmd,
			FROXEL_GRID_WIDTH,
			FROXEL_GRID_HEIGHT,
			1,
		)
	}
	frame_recorder_compute_to_graphics_barrier(cmd)
	return true
}

// Analytic height-fog term. Writes the full-res target (rgb = in-scatter,
// a = transmittance) for Composite; skipped when the froxel grid owns the
// whole height medium or no fog term is active. Purely spatial: no temporal
// history is reprojected, so moving hands and characters cannot smear fog.
@(private)
post_chain_record_analytic_fog :: proc(
	cmd: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
) -> bool {
	st := &BF_GPU_STATE.vulkan.post_chain
	if st.pipeline_analytic_fog == nil || st.fog.image == {} {
		return false
	}
	fc := &frame_ctx.frame_ctx
	froxel_active := fc.froxel_width > 0 && fc.froxel_height > 0 && fc.froxel_slices > 0 &&
		fc.froxel_grid_buffer_addr != 0
	blend := froxel_active ? clamp(fc.fog_height_fog_blend, 0.0, 1.0) : 1.0
	if !(blend > 0.0) do return false
	has_terms := fc.fog_density * max(fc.fog_density_scale, 0.0) > 0.0 || fc.sky_haze > 0.01
	if !froxel_active do has_terms = has_terms || froxel_medium_wanted(fc)
	if !has_terms do return false

	slot := int(BF_GPU_STATE.vulkan.frame_index)
	if slot < 0 || slot >= POST_STATIC_SET_COUNT do return false
	if st.post_sets[slot] == {} do return false
	pipeline, layout := vulkan_pipeline_vk(st.pipeline_analytic_fog)
	if pipeline == {} || layout == {} do return false

	post_chain_transition_color(cmd, st.fog.image, st.fog.layout, .COLOR_ATTACHMENT_OPTIMAL)
	st.fog.layout = .COLOR_ATTACHMENT_OPTIMAL
	post_chain_begin_rendering(
		cmd, st.fog.view, .COLOR_ATTACHMENT_OPTIMAL, st.fog.extent, {0.0, 0.0, 0.0, 1.0})
	vulkan_cmd_bind_graphics(cmd, pipeline)
	post_chain_set_viewport(cmd, st.fog.extent)
	post_chain_draw_fullscreen(cmd, layout, st.post_sets[slot], PC_Post_Pass {
		frame_global_context_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		param                            = blend,
	})
	vk.CmdEndRendering(cmd)
	post_chain_transition_color(
		cmd, st.fog.image, .COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
	st.fog.layout = .SHADER_READ_ONLY_OPTIMAL
	return true
}

@(private)
post_chain_compute_barrier :: proc(cmd: vk.CommandBuffer) {
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.COMPUTE_SHADER},
		srcAccessMask = {.SHADER_WRITE},
		dstStageMask  = {.VERTEX_SHADER, .FRAGMENT_SHADER, .COMPUTE_SHADER},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
}


// Upscales render-extent LDR to swapchain with one hardware blit (scaled
// render path when FXAA is off).
post_chain_blit_to_swapchain :: proc(cmd: vk.CommandBuffer, image_index: u32) {
	st := &BF_GPU_STATE.vulkan.post_chain
	if st.ldr.image == {} do return

	post_chain_transition_ldr(cmd, st.ldr.layout, .TRANSFER_SRC_OPTIMAL)
	st.ldr.layout = .TRANSFER_SRC_OPTIMAL

	swapchain := &BF_GPU_STATE.vulkan.swapchain
	clip := scene_clip_rect(swapchain.extent)
	vulkan_image_barrier(
		cmd,
		swapchain.images[image_index],
		{.COLOR_ATTACHMENT_OUTPUT},
		{},
		{.BLIT, .TRANSFER},
		{.TRANSFER_WRITE},
		swapchain.image_layouts[image_index],
		.TRANSFER_DST_OPTIMAL,
	)

	region := vk.ImageBlit {
		srcSubresource = vk.ImageSubresourceLayers {
			aspectMask     = {.COLOR},
			mipLevel       = 0,
			baseArrayLayer = 0,
			layerCount     = 1,
		},
		srcOffsets     = {
			vk.Offset3D{0, 0, 0},
			vk.Offset3D{i32(st.ldr.extent.width), i32(st.ldr.extent.height), 1},
		},
		dstSubresource = vk.ImageSubresourceLayers {
			aspectMask     = {.COLOR},
			mipLevel       = 0,
			baseArrayLayer = 0,
			layerCount     = 1,
		},
		dstOffsets     = {
			vk.Offset3D{clip.offset.x, clip.offset.y, 0},
			vk.Offset3D{clip.offset.x + i32(clip.extent.width), clip.offset.y + i32(clip.extent.height), 1},
		},
	}
	vk.CmdBlitImage(
		cmd,
		st.ldr.image,
		.TRANSFER_SRC_OPTIMAL,
		swapchain.images[image_index],
		.TRANSFER_DST_OPTIMAL,
		1,
		&region,
		.LINEAR,
	)

	vulkan_image_barrier(
		cmd,
		swapchain.images[image_index],
		{.BLIT, .TRANSFER},
		{.TRANSFER_WRITE},
		{.BOTTOM_OF_PIPE},
		{},
		.TRANSFER_DST_OPTIMAL,
		.PRESENT_SRC_KHR,
	)

	swapchain.image_layouts[image_index] = .PRESENT_SRC_KHR
}

// Moves an offscreen colour image between attachment and sampled layouts.
post_chain_transition_color :: proc(
	cmd: vk.CommandBuffer,
	image: vk.Image,
	old_layout, new_layout: vk.ImageLayout,
) {
	if image == {} do return

	src_stage: vk.PipelineStageFlags2 = {.COLOR_ATTACHMENT_OUTPUT}
	src_access: vk.AccessFlags2 = {.COLOR_ATTACHMENT_WRITE}
	dst_stage: vk.PipelineStageFlags2 = {.FRAGMENT_SHADER, .COMPUTE_SHADER}
	dst_access: vk.AccessFlags2 = {.SHADER_READ}
	if new_layout == .COLOR_ATTACHMENT_OPTIMAL {
		src_stage = {.FRAGMENT_SHADER, .COMPUTE_SHADER}
		src_access = {.SHADER_READ}
		dst_stage = {.COLOR_ATTACHMENT_OUTPUT}
		dst_access = {.COLOR_ATTACHMENT_WRITE}
	}
	if old_layout == .UNDEFINED {
		src_stage = {.TOP_OF_PIPE}
		src_access = {}
	}

	vulkan_image_barrier(
		cmd,
		image,
		src_stage,
		src_access,
		dst_stage,
		dst_access,
		old_layout,
		new_layout,
	)
}


@(private)
post_chain_record_pass :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.ctx == nil do return true
	return post_chain_record(rec.cmd, rec.ctx, rec.image_index)
}

// Declarations are intent only; the chain records its own internal barriers.
post_chain_pass_decl :: proc(ctx: ^Frame_Context_State, image_index: u32) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name   = "BF_GPU.Post",
		phase  = .Frame,
		record = post_chain_record_pass,
	}

	render_declare_image(
		&pass,
		BF_GPU_STATE.vulkan.post_chain.hdr.image,
		{.COLOR},
		.SHADER_READ_ONLY_OPTIMAL,
		{.FRAGMENT_SHADER, .COMPUTE_SHADER},
		{.SHADER_READ},
		false,
	)
	render_declare_image(
		&pass,
		VULKAN_TRADITIONAL_STATE.depth_image,
		{.DEPTH, .STENCIL},
		.DEPTH_STENCIL_READ_ONLY_OPTIMAL,
		{.FRAGMENT_SHADER},
		{.SHADER_READ},
		false,
	)
	for image in ([3]vk.Image {BF_GPU_STATE.vulkan.post_chain.ao.image, BF_GPU_STATE.vulkan.post_chain.ao_raw.image, BF_GPU_STATE.vulkan.post_chain.bloom.image}) {
		render_declare_image(
			&pass,
			image,
			{.COLOR},
			.SHADER_READ_ONLY_OPTIMAL,
			{.COLOR_ATTACHMENT_OUTPUT, .FRAGMENT_SHADER},
			{.COLOR_ATTACHMENT_WRITE, .SHADER_READ},
			true,
		)
	}
	if BF_GPU_STATE.vulkan.post_chain.ldr.image != {} {
		render_declare_image(
			&pass,
			BF_GPU_STATE.vulkan.post_chain.ldr.image,
			{.COLOR},
			.COLOR_ATTACHMENT_OPTIMAL,
			{.COLOR_ATTACHMENT_OUTPUT, .FRAGMENT_SHADER, .BLIT, .TRANSFER},
			{.COLOR_ATTACHMENT_WRITE, .SHADER_READ, .TRANSFER_READ, .TRANSFER_WRITE},
			true,
		)
	}
	if int(image_index) < len(BF_GPU_STATE.vulkan.swapchain.images) {
		render_declare_image(
			&pass,
			BF_GPU_STATE.vulkan.swapchain.images[image_index],
			{.COLOR},
			.COLOR_ATTACHMENT_OPTIMAL,
			{.COLOR_ATTACHMENT_OUTPUT, .BLIT},
			{.COLOR_ATTACHMENT_WRITE, .TRANSFER_WRITE},
			true,
		)
	}
	render_declare_buffer(&pass, ctx, .Exposure_Histogram, true, {.COMPUTE_SHADER}, {.SHADER_WRITE})
	render_declare_buffer(&pass, ctx, .Exposure_State, true, {.COMPUTE_SHADER}, {.SHADER_WRITE})
	return pass
}

// Moves the LDR target between attachment, sampled and transfer-source layouts.
post_chain_transition_ldr :: proc(
	cmd: vk.CommandBuffer,
	old_layout, new_layout: vk.ImageLayout,
) {
	st := &BF_GPU_STATE.vulkan.post_chain
	if st.ldr.image == {} do return

	src_stage: vk.PipelineStageFlags2 = {.COLOR_ATTACHMENT_OUTPUT}
	src_access: vk.AccessFlags2 = {.COLOR_ATTACHMENT_WRITE}
	#partial switch old_layout {
	case .UNDEFINED:
		src_stage = {.TOP_OF_PIPE}
		src_access = {}
	case .TRANSFER_SRC_OPTIMAL:
		src_stage = {.BLIT, .TRANSFER}
		src_access = {.TRANSFER_READ}
	case .SHADER_READ_ONLY_OPTIMAL:
		src_stage = {.FRAGMENT_SHADER, .COMPUTE_SHADER}
		src_access = {.SHADER_READ}
	}

	dst_stage: vk.PipelineStageFlags2 = {.BLIT, .TRANSFER}
	dst_access: vk.AccessFlags2 = {.TRANSFER_READ}
	#partial switch new_layout {
	case .COLOR_ATTACHMENT_OPTIMAL:
		dst_stage = {.COLOR_ATTACHMENT_OUTPUT}
		dst_access = {.COLOR_ATTACHMENT_WRITE}
	case .SHADER_READ_ONLY_OPTIMAL:
		dst_stage = {.FRAGMENT_SHADER, .COMPUTE_SHADER}
		dst_access = {.SHADER_READ}
	}

	vulkan_image_barrier(
		cmd,
		st.ldr.image,
		src_stage,
		src_access,
		dst_stage,
		dst_access,
		old_layout,
		new_layout,
	)
}
