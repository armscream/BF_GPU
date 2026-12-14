// BF_GPU/Post_Chain.odin
//
// Post-processing chain. Owns the scene-referred HDR target, the bloom, AO
// (half-res GTAO or legacy SSAO), LDR and exposure targets, and every
// fullscreen pipeline that runs after geometry: sky, bloom extract, AO,
// composite, FXAA and the histogram auto-exposure compute pair.
//
// Records as one Frame_Recorder pass after geometry: optional exposure compute
// -> optional AO -> optional bloom -> composite -> optional FXAA / scale blit
// -> present transition. The post targets are recreated on swapchain resize;
// HDR and bloom keep their bindless texture indices across recreation.

package BF_GPU

import "core:log"
import "core:math"
import "core:strings"
import "../../Core"
import vk "vendor:vulkan"

// Post-chain enums are aliases of the public SDK types so Renderer_Service can
// exchange them without a second definition.
Exposure_Mode :: Core.Exposure_Mode
Tonemap_Mode :: Core.Tonemap_Mode
Anti_Aliasing_Mode :: Core.Anti_Aliasing_Mode
Ambient_Occlusion_Mode :: Core.Ambient_Occlusion_Mode

// anti_aliasing_samples maps an AA mode to the geometry-pass sample count.
anti_aliasing_samples :: proc(mode: Anti_Aliasing_Mode) -> u32 {
	switch mode {
	case .Off, .Fxaa, .Smaa, .SmaaDepth, .Cmaa2: return 1
	case .Msaa2x:              return 2
	case .Msaa4x:              return 4
	}
	return 1
}

// post_chain_msaa_samples follows the traditional pass but collapses to 1 when
// the MSAA colour target could not be created.
post_chain_msaa_samples :: proc() -> u32 {
	if POST_CHAIN_STATE.hdr_msaa.image == {} do return 1
	return vulkan_traditional_msaa_samples()
}

// post_chain_hdr_format is the scene-referred colour format shared by the HDR
// target, its multisampled sibling and the geometry pipelines. R11G11B10F is
// chosen when the device supports it as a filterable colour attachment.
post_chain_hdr_format :: proc() -> Image_Format {
	if vulkan_format_supports_hdr_target(.B10G11R11_UFLOAT_PACK32) do return .B10G11R11_Ufloat
	return .R16G16B16A16_Sfloat
}

// Post_Settings is the resolved post-chain configuration. It mirrors
// Core.Renderer_Post_Settings and lives on GPU_Runtime_Settings.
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
	// Colour-edge detection threshold. Lower detects more edges and blends
	// more (stronger AA); higher leaves more aliasing. See CMAA2_EDGE_* below.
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

// EV100 reference used by manual exposure; it only sets the default.
DEFAULT_EXPOSURE_EV100 :: f32(2.0)

// BLOOM_STRENGTH_DEFAULT matches the pre-Stage-7 composite constant.
BLOOM_STRENGTH_DEFAULT :: f32(0.30)

// AO defaults: a one-metre horizon radius keeps contact shadows without
// bleeding across a room. Four slices x seven steps is the half-res budget.
AO_RADIUS_DEFAULT :: f32(1.0)
AO_INTENSITY_DEFAULT :: f32(1.25)
AO_POWER_DEFAULT :: f32(1.0)
GTAO_SLICES_DEFAULT :: u32(4)
GTAO_STEPS_DEFAULT :: u32(7)

// Integrated-GPU GTAO budget. The defaults march 4 slices x 7 steps x 2
// horizons = 56 depth fetches per half-res pixel, which is too heavy for a
// shared-memory iGPU. Clamp to 2 x 5 (20 fetches) unless the project asks for
// less. Discrete GPUs keep the configured values.
GTAO_LOW_TIER_SLICES :: u32(2)
GTAO_LOW_TIER_STEPS  :: u32(5)

// Fog defaults. Density 0 keeps the post chain byte-identical until a project
// turns the term on; the remaining values describe a calm outdoor haze.
FOG_FALLOFF_DEFAULT :: f32(0.02)
FOG_MAX_DISTANCE_DEFAULT :: f32(500.0)
FOG_COLOR_DEFAULT :: [3]f32{0.55, 0.65, 0.82}
FOG_SUN_SCATTER_DEFAULT :: f32(1.0)
FOG_ANISOTROPY_DEFAULT :: f32(0.6)

// Colour grading defaults. Every neutral value leaves the composite unchanged.
COLOR_SATURATION_DEFAULT :: f32(1.0)
COLOR_CONTRAST_DEFAULT :: f32(1.0)
COLOR_BRIGHTNESS_DEFAULT :: f32(0.0)
COLOR_GAMMA_DEFAULT :: f32(1.0)
COLOR_TINT_DEFAULT :: [3]f32{1.0, 1.0, 1.0}
VIGNETTE_INTENSITY_DEFAULT :: f32(0.0)
VIGNETTE_RADIUS_DEFAULT :: f32(0.75)

// CMAA2 depth-edge threshold: a relative depth jump (fraction of the nearer
// depth) above which neighbouring pixels count as a silhouette. Lower values
// detect more silhouettes (more AA, more halo risk); higher values are safer.
CMAA2_GEOMETRY_THRESHOLD_DEFAULT :: f32(0.02)
CMAA2_GEOMETRY_THRESHOLD_MIN     :: f32(0.002)
CMAA2_GEOMETRY_THRESHOLD_MAX     :: f32(0.2)

// CMAA2 colour-edge threshold. This is the algorithm's main quality lever: the
// Intel presets only differ here (LOW 0.15, MEDIUM 0.10, HIGH 0.07, ULTRA 0.05).
// Default to ULTRA so diagonals get the most coalescing CMAA2 can give; the
// panel slider lets the user trade a little edge softness for crispness.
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

// post_settings_sanitize clamps the values that reach shaders so a hand-edited
// project.toml cannot produce a degenerate image.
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
		case .Off, .Fxaa, .Msaa2x, .Msaa4x, .Smaa, .SmaaDepth, .Cmaa2:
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
	case .Off, .SSAO, .GTAO:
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

// post_exposure_from_ev100 is the standard ISO-100 photographic mapping:
// exposure = 1 / (1.2 * 2^EV100). A scene-normalised environment typically
// lands in the single-digit EV range.
post_exposure_from_ev100 :: proc(ev100: f32) -> f32 {
	ev := clamp(ev100, -20.0, 40.0)
	return 1.0 / max(1.2 * math.pow(f32(2.0), ev), 1.0e-6)
}

// post_settings_from_core converts the SDK mirror into the chain's settings.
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

// State.

// Post_Target groups one colour image with its view, bindless handle and the
// layout the last recorded barrier left it in.
Post_Target :: struct {
	image:  vk.Image,
	view:   vk.ImageView,
	handle: Gpu_Image_Handle,
	format: vk.Format,
	layout: vk.ImageLayout,
	extent: vk.Extent2D,
}

Post_Chain_State :: struct {
	// Fullscreen pipelines.
	pipeline_sky:        rawptr,
	pipeline_bloom:      rawptr,
	pipeline_composite:  rawptr,
	pipeline_ssao:       rawptr,
	pipeline_gtao:       rawptr,
	pipeline_gtao_denoise: rawptr,
	pipeline_fxaa:       rawptr,
	pipeline_exposure_histogram: rawptr,
	pipeline_exposure_adapt:     rawptr,

	post_vertex_shader:    rawptr,
	post_sky_shader:       rawptr,
	post_bloom_shader:     rawptr,
	post_composite_shader: rawptr,
	post_ssao_shader:      rawptr,
	post_gtao_shader:      rawptr,
	post_gtao_denoise_shader: rawptr,
	post_fxaa_shader:      rawptr,
	post_exposure_histogram_shader: rawptr,
	post_exposure_adapt_shader:     rawptr,

	// Render targets. The HDR and bloom targets are bindless; AO, AO raw and
	// LDR are sampled only through the chain's static descriptor set.
	hdr:      Post_Target,
	bloom:    Post_Target,
	ao:       Post_Target,
	ao_raw:   Post_Target,
	ldr:      Post_Target,
	// Multisampled geometry colour target. Empty when anti-aliasing is not an
	// Msaa* mode or the device could not back the sample count. The traditional
	// pass renders into it and resolves into `hdr`.
	hdr_msaa: Post_Target,
	// Debug overdraw accumulation target (R16_UNORM, additive). DEBUG only;
	// RELEASE leaves it empty and never records the pass.
	overdraw: Post_Target,

	// Internal render extent (swapchain extent scaled by render_scale).
	render_extent: vk.Extent2D,

	post_sampler: Gpu_Sampler_Handle,
	// Nearest/clamp sampler for the scene depth: depth formats are not
	// guaranteed to support linear filtering.
	post_depth_sampler: Gpu_Sampler_Handle,

	// One static combined-sampler set per frame in flight. Bindings:
	//   0 HDR, 1 bloom, 2 environment sky, 3 scene depth, 4 AO, 5 LDR, 6 raw AO,
	//   7 Hi-Z pyramid, 8 shadow map, 9 overdraw.
	post_static_layout: vk.DescriptorSetLayout,
	post_static_pool:   vk.DescriptorPool,
	post_sets:          [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSet,
	post_env_valid:     bool,

	// Seed uploads for the auto-exposure buffers; only done once.
	exposure_seeded: bool,

	initialized: bool,
}

POST_CHAIN_STATE: Post_Chain_State

POST_STATIC_SET_COUNT :: MAX_FRAMES_IN_FLIGHT
// Bindings 0..6 are the scene targets and 7..9 the debug views.
POST_STATIC_BINDING_COUNT :: 10

// PC_Post_Pass mirrors Shaders/Includes/PushConstants/PostPassPC.glsl.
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
	// Core.Debug_View ordinal the composite branches on (0 = Off).
	debug_view:                       u32,
	color_saturation:                 f32,
	color_contrast:                   f32,
	color_brightness:                 f32,
	color_gamma:                      f32,
	vignette_intensity:               f32,
	vignette_radius:                  f32,
	color_tint_r:                     f32,
	color_tint_g:                     f32,
	color_tint_b:                     f32,
}

#assert(size_of(PC_Post_Pass) == 88)

// PC_Exposure is the push-constant block for the histogram / adaptation
// compute shaders; both dispatches share it.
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

// PC_GTAO is the dedicated push-constant block for the GTAO and GTAO-denoise
// fragment passes; smaller than the shared post block.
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

// Post debug / stage flags carried in PC_Post_Pass.flags.
POST_FLAG_DEBUG_AO      :: u32(1 << 0)
POST_FLAG_DEBUG_BLOOM   :: u32(1 << 1)
POST_FLAG_AO_ACTIVE     :: u32(1 << 2)
POST_FLAG_BLOOM_ACTIVE  :: u32(1 << 3)
POST_FLAG_FXAA_LOW      :: u32(1 << 4)

// Lifecycle.

// vulkan_post_chain_initialized gates the post pass builder.
vulkan_post_chain_initialized :: proc() -> bool {
	return POST_CHAIN_STATE.initialized
}

// vulkan_post_chain_init builds the static bindings, targets and pipelines.
// Called from vulkan_traditional_init after the depth attachment exists.
vulkan_post_chain_init :: proc() -> bool {
	st := &POST_CHAIN_STATE
	if st.initialized do return true
	if VULKAN_STATE.device == nil || VULKAN_STATE.swapchain.handle == {} {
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
	post_chain_seed_exposure()

	// SMAA is a spatial pass over the LDR target, built once here and resident;
	// switching FXAA <-> SMAA needs no rebuild. Failure disables SMAA.
	if !vulkan_smaa_init() {
		log.warn("[BF_GPU/Vulkan] post chain: SMAA unavailable")
	}
	// CMAA2 is likewise a spatial pass over the LDR target, built here so
	// switching between Fxaa/Smaa/Cmaa2 needs no rebuild.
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
	st := &POST_CHAIN_STATE
	vulkan_smaa_shutdown()
	vulkan_cmaa2_shutdown()
	// A partially initialized chain may still own targets / pipelines.
	post_chain_destroy_pipelines()
	post_chain_destroy_targets(false)
	post_chain_destroy_static()
	st^ = {}
}

// vulkan_post_chain_recreate reallocates every extent-bound target. Bindless
// texture indices are transferred to the new images, so no shader-side index
// changes across a resize.
vulkan_post_chain_recreate :: proc() {
	st := &POST_CHAIN_STATE
	if !st.initialized do return

	old_hdr := st.hdr.handle
	old_bloom := st.bloom.handle
	post_chain_destroy_targets(true)
	if !post_chain_create_targets(false) {
		log.error("[BF_GPU/Vulkan] post chain: target recreation failed")
		// Drop the stale bindless slots; the chain records without post effects
		// until the next successful recreation.
		if old_hdr != Gpu_Image_Handle(0) do vulkan_descriptor_unbind_texture(old_hdr)
		if old_bloom != Gpu_Image_Handle(0) do vulkan_descriptor_unbind_texture(old_bloom)
		// The SMAA/CMAA2 descriptors referenced the old LDR view; tear them
		// down so no live set advertises a destroyed view.
		vulkan_smaa_shutdown()
		vulkan_cmaa2_shutdown()
		return
	}

	// Rebind the SMAA intermediates + LDR view to the new targets; give a
	// never-initialized (or previously failed) module a fresh start.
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

	// Seed the transfer on the first target creation after initialization;
	// re-registering also makes the new views visible to the bindless sets.
	post_chain_rebind_target(&st.hdr, old_hdr)
	post_chain_rebind_target(&st.bloom, old_bloom)
}

// vulkan_post_chain_rebuild_msaa_target recreates only the multisampled colour
// target for the current geometry sample count, leaving the other targets (and
// their bindless indices / frame-context handles) untouched.
vulkan_post_chain_rebuild_msaa_target :: proc() {
	st := &POST_CHAIN_STATE
	if !st.initialized do return
	post_chain_destroy_target(&st.hdr_msaa)

	samples := vulkan_traditional_msaa_samples()
	if samples <= 1 do return
	extent := vulkan_traditional_render_extent()
	created, ok := post_chain_create_target(
		post_chain_hdr_format(),
		Image_Extent_2D{width = extent.width, height = extent.height},
		{.Color_Attachment, .Sampled},
		samples,
	)
	if !ok {
		log.warn("[BF_GPU/Vulkan] post chain: MSAA colour target unavailable; single-sample fallback")
		return
	}
	st.hdr_msaa = created
}

// vulkan_post_chain_rebuild_sky_pipeline rebuilds the sky pipeline after a live
// sample-count change; shaders, layout and sets survive.
vulkan_post_chain_rebuild_sky_pipeline :: proc() {
	st := &POST_CHAIN_STATE
	if !st.initialized do return
	if st.pipeline_sky != nil {
		vulkan_backend_destroy_pipeline_impl(st.pipeline_sky)
		st.pipeline_sky = nil
	}
	st.pipeline_sky = post_chain_build_sky_pipeline(st.post_vertex_shader, st.post_sky_shader)
	if st.pipeline_sky == nil {
		log.warn("[BF_GPU/Vulkan] post chain: sky pipeline rebuild failed")
	}
}

// Targets.

@(private)
post_chain_create_targets :: proc(register_bindless: bool) -> bool {
	st := &POST_CHAIN_STATE
	extent := vulkan_traditional_render_extent()
	if extent.width == 0 || extent.height == 0 do return false

	hdr_format := post_chain_hdr_format()
	hdr, hdr_ok := post_chain_create_target(
		hdr_format,
		Image_Extent_2D{width = extent.width, height = extent.height},
		{.Color_Attachment, .Sampled},
	)
	if !hdr_ok do return false

	bloom_extent := Image_Extent_2D {
		width  = max(1, extent.width / 4),
		height = max(1, extent.height / 4),
	}
	bloom, bloom_ok := post_chain_create_target(hdr_format, bloom_extent, {.Color_Attachment, .Sampled})
	if !bloom_ok {
		post_chain_destroy_target(&hdr)
		return false
	}

	ao_extent := Image_Extent_2D {
		width  = max(1, extent.width / 2),
		height = max(1, extent.height / 2),
	}
	ao, ao_ok := post_chain_create_target(.R8_Unorm, ao_extent, {.Color_Attachment, .Sampled})
	if !ao_ok {
		post_chain_destroy_target(&bloom)
		post_chain_destroy_target(&hdr)
		return false
	}

	// Raw GTAO output feeds the edge-aware denoise; the composite samples the
	// denoised target. SSAO writes ao directly and guards the extra target. The
	// raw target also carries the view-space normal (gba) so the denoise does
	// not have to re-derive it from depth.
	ao_raw, ao_raw_ok := post_chain_create_target(.R8G8B8A8_Unorm, ao_extent, {.Color_Attachment, .Sampled})
	if !ao_raw_ok {
		log.warn("[BF_GPU/Vulkan] post chain: GTAO raw target unavailable; GTAO disabled")
	}

	ldr_format := vk_to_image_format(VULKAN_STATE.swapchain.format)
	ldr, ldr_ok := Post_Target{}, false
	if ldr_format != .Undefined {
		ldr, ldr_ok = post_chain_create_target(
			ldr_format,
			Image_Extent_2D{width = extent.width, height = extent.height},
			{.Color_Attachment, .Sampled, .Transfer_Src},
		)
	}
	if !ldr_ok {
		// AA and scaled-render upscaling are unavailable without it; the
		// composite then writes the swapchain directly.
		log.warn("[BF_GPU/Vulkan] post chain: LDR target unavailable; AA and scaled present disabled")
	}

	// Multisampled geometry colour target for Msaa2x/Msaa4x. The requested
	// sample count is owned by the traditional pass (which creates the matching
	// depth attachment first); this target mirrors it.
	hdr_msaa := Post_Target{}
	if VULKAN_TRADITIONAL_STATE.msaa_samples > 1 {
		created, ok := post_chain_create_target(
			hdr_format,
			Image_Extent_2D{width = extent.width, height = extent.height},
			{.Color_Attachment, .Sampled},
			VULKAN_TRADITIONAL_STATE.msaa_samples,
		)
		if ok {
			hdr_msaa = created
		} else {
			log.warn("[BF_GPU/Vulkan] post chain: MSAA colour target unavailable; falling back to single-sample")
		}
	}

	// Debug overdraw accumulation. Optional and DEBUG-only: a failure just
	// disables the Overdraw view.
	overdraw := Post_Target{}
	when ODIN_DEBUG {
		if target, ok := post_chain_create_target(
			.R16_Unorm,
			Image_Extent_2D{width = extent.width, height = extent.height},
			{.Color_Attachment, .Sampled},
		); ok {
			overdraw = target
		} else {
			log.warn("[BF_GPU/Vulkan] post chain: debug overdraw target unavailable")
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
	st.ao = ao
	st.ao_raw = ao_raw
	st.ldr = ldr
	st.hdr_msaa = hdr_msaa
	st.overdraw = overdraw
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

	// Register the two bindless targets. First creation mints fresh slots;
	// recreation transfers the old slots after the new images exist.
	if register_bindless {
		if vulkan_descriptor_bind_texture(st.hdr.handle, st.hdr.view, .SHADER_READ_ONLY_OPTIMAL) == INVALID_DESCRIPTOR_INDEX {
			log.error("[BF_GPU/Vulkan] post chain: HDR bindless registration failed")
			return false
		}
		if vulkan_descriptor_bind_texture(st.bloom.handle, st.bloom.view, .SHADER_READ_ONLY_OPTIMAL) == INVALID_DESCRIPTOR_INDEX {
			log.error("[BF_GPU/Vulkan] post chain: bloom bindless registration failed")
			return false
		}
	}
	return true
}

@(private)
post_chain_create_target :: proc(
	format: Image_Format,
	extent: Image_Extent_2D,
	usage: Image_Usage,
	samples: u32 = 1,
) -> (Post_Target, bool) {
	if extent.width == 0 || extent.height == 0 do return {}, false

	desc := image_description_default(format, extent, usage)
	desc.samples = samples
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

// post_chain_rebind_target transfers the bindless slot the old image owned to
// the new image, so the texture index stays stable across a resize.
@(private)
post_chain_rebind_target :: proc(target: ^Post_Target, old_handle: Gpu_Image_Handle) {
	if target.handle == Gpu_Image_Handle(0) do return
	if old_handle != Gpu_Image_Handle(0) {
		if vulkan_descriptor_rebind_texture(old_handle, target.handle, target.view, .SHADER_READ_ONLY_OPTIMAL) != INVALID_DESCRIPTOR_INDEX {
			return
		}
	}
	// The old slot was never registered or the transfer failed; mint one so the
	// auto-exposure compute can still sample the target.
	_ = vulkan_descriptor_bind_texture(target.handle, target.view, .SHADER_READ_ONLY_OPTIMAL)
}

@(private)
post_chain_destroy_targets :: proc(keep_bindless: bool) {
	st := &POST_CHAIN_STATE
	if !keep_bindless {
		if st.hdr.handle != Gpu_Image_Handle(0) do vulkan_descriptor_unbind_texture(st.hdr.handle)
		if st.bloom.handle != Gpu_Image_Handle(0) do vulkan_descriptor_unbind_texture(st.bloom.handle)
	}
	post_chain_destroy_target(&st.overdraw)
	post_chain_destroy_target(&st.hdr_msaa)
	post_chain_destroy_target(&st.ldr)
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
	if target.view != {} && VULKAN_STATE.device != nil {
		vk.DestroyImageView(VULKAN_STATE.device, target.view, nil)
	}
	if target.handle != Gpu_Image_Handle(0) {
		vulkan_backend_destroy_image(target.handle)
	}
	target^ = {}
}

// Static post descriptor set.

@(private)
post_chain_create_static :: proc() -> bool {
	st := &POST_CHAIN_STATE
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
	if vk.CreateDescriptorSetLayout(VULKAN_STATE.device, &layout_info, nil, &st.post_static_layout) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] post static: set layout failed")
		return false
	}

	pool_size := [1]vk.DescriptorPoolSize {
		{type = .COMBINED_IMAGE_SAMPLER, descriptorCount = u32(POST_STATIC_SET_COUNT * POST_STATIC_BINDING_COUNT)},
	}
	pool_info := vk.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		maxSets       = POST_STATIC_SET_COUNT,
		poolSizeCount = 1,
		pPoolSizes    = &pool_size[0],
	}
	if vk.CreateDescriptorPool(VULKAN_STATE.device, &pool_info, nil, &st.post_static_pool) != .SUCCESS {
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
	if vk.AllocateDescriptorSets(VULKAN_STATE.device, &alloc_info, &st.post_sets[0]) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] post static: set allocation failed")
		post_chain_destroy_static()
		return false
	}
	return true
}

@(private)
post_chain_destroy_static :: proc() {
	st := &POST_CHAIN_STATE
	if st.post_static_pool != {} && VULKAN_STATE.device != nil {
		vk.DestroyDescriptorPool(VULKAN_STATE.device, st.post_static_pool, nil)
	}
	if st.post_static_layout != {} && VULKAN_STATE.device != nil {
		vk.DestroyDescriptorSetLayout(VULKAN_STATE.device, st.post_static_layout, nil)
	}
	st.post_static_pool = {}
	st.post_static_layout = {}
	st.post_sets = {}
}

// post_chain_write_sets refreshes this frame slot's static set. Called before
// the slot's command buffer starts recording.
@(private)
post_chain_write_sets :: proc(slot: int) {
	st := &POST_CHAIN_STATE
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
	if ao_view == {} do ao_view = st.hdr.view
	// Binding 6 is the raw GTAO target only when GTAO is the effective mode
	// (the AO debug view promotes Off to GTAO). The SSAO fallback writes the
	// denoised target directly.
	effective_gtao := MODULE_STATE_VALUE.settings.post.ao_mode == .GTAO
	when ODIN_DEBUG {
		if MODULE_STATE_VALUE.debug.view == .AmbientOcclusion &&
		   MODULE_STATE_VALUE.settings.post.ao_mode == .Off {
			effective_gtao = true
		}
	}
	ao_raw_view := st.ao_raw.view
	if ao_raw_view == {} || !effective_gtao {
		ao_raw_view = ao_view
	}
	ldr_view := st.ldr.view
	if ldr_view == {} do ldr_view = st.hdr.view

	// Debug views. Bindings must stay valid even when a resource is absent;
	// every fallback points at the HDR target with the shared sampler.
	hiz_view := st.hdr.view
	hiz_sampler := sampler
	hiz_layout := vk.ImageLayout.SHADER_READ_ONLY_OPTIMAL
	// One pyramid per frame slot: bind this post set's own slot so the debug
	// composite shows the pyramid that slot's culling samples.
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
	// Bind the layered shadow view whenever it exists. The composite shader
	// declares sampler2DArray, so a 2D fallback would violate
	// VUID-vkCmdDraw-viewType-07752.
	if view, shadow_s, ok := vulkan_shadow_static(); ok {
		shadow_view = view
		shadow_sampler = shadow_s
	}
	overdraw_view := st.overdraw.view
	if overdraw_view == {} do overdraw_view = st.hdr.view

	infos := [POST_STATIC_BINDING_COUNT]vk.DescriptorImageInfo {
		{sampler = sampler, imageView = st.hdr.view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = st.bloom.view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = env_sampler, imageView = env_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		// The scene depth is sampled after the geometry pass leaves it in
		// DEPTH_STENCIL_READ_ONLY_OPTIMAL.
		{sampler = depth_sampler, imageView = depth_view, imageLayout = .DEPTH_STENCIL_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = ao_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = ldr_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		// Raw GTAO output for the AO debug split; SSAO frames bind the
		// denoised target here (the debug branch still reads a valid image).
		{sampler = sampler, imageView = ao_raw_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = hiz_sampler, imageView = hiz_view, imageLayout = hiz_layout},
		{sampler = shadow_sampler, imageView = shadow_view, imageLayout = shadow_layout},
		{sampler = sampler, imageView = overdraw_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
	}
	writes: [POST_STATIC_BINDING_COUNT]vk.WriteDescriptorSet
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
	vk.UpdateDescriptorSets(VULKAN_STATE.device, u32(len(writes)), &writes[0], 0, nil)
}

// vulkan_post_chain_prepare_frame_sets is the frame prologue hook.
vulkan_post_chain_prepare_frame_sets :: proc(slot: int) {
	post_chain_write_sets(slot)
}

// Pipelines.

// post_chain_build_sky_pipeline builds the sky pipeline for the current
// geometry sample count. The sky is drawn inside the geometry scope, so its
// pipeline matches the multisampled attachments.
@(private)
post_chain_build_sky_pipeline :: proc(vertex_shader, sky_shader: rawptr) -> rawptr {
	st := &POST_CHAIN_STATE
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

@(private)
post_chain_build_pipelines :: proc() -> bool {
	st := &POST_CHAIN_STATE

	vertex_path := "Passes/Post/Fullscreen.vert"
	sources := []struct {
		path:  string,
		stage: string,
	}{
		{vertex_path, "vertex"},
		{"Passes/Post/Sky.frag", "fragment"},
		{"Passes/Post/Bloom.frag", "fragment"},
		{"Passes/Post/Composite.frag", "fragment"},
		{"Passes/Post/SSAO.frag", "fragment"},
		{"Passes/Post/GTAO.frag", "fragment"},
		{"Passes/Post/GTAO_Denoise.frag", "fragment"},
		{"Passes/Post/Fxaa.frag", "fragment"},
	}

	shaders: [8]rawptr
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
	st.post_bloom_shader          = shaders[2]
	st.post_composite_shader      = shaders[3]
	st.post_ssao_shader           = shaders[4]
	st.post_gtao_shader           = shaders[5]
	st.post_gtao_denoise_shader   = shaders[6]
	st.post_fxaa_shader           = shaders[7]

	post_layouts := []vk.DescriptorSetLayout{st.post_static_layout}
	hdr_format := st.hdr.format
	swapchain_format := VULKAN_STATE.swapchain.format

	common := Graphics_Pipeline_Description {
		vertex_shader          = shaders[0],
		// Only PostPassPC (48 bytes) is written; declaring the full geometry
		// range would leave the tail unset (BestPractices-PushConstants).
		push_constant_size     = u32(size_of(PC_Post_Pass)),
		descriptor_set_layouts = post_layouts,
		depth_test             = false,
		depth_write            = false,
		cull_mode              = {},
		front_face             = .CLOCKWISE,
		samples                = 1,
		blend_enable           = false,
		// Post passes bind post_static_layout, not the renderer's
		// descriptor-buffer sets.
		uses_classic_sets      = true,
	}

	sky_pipeline := post_chain_build_sky_pipeline(shaders[0], shaders[1])

	bloom_desc := common
	bloom_desc.name = "BF_GPU.Post.Bloom"
	bloom_desc.fragment_shader = shaders[2]
	bloom_formats := [1]vk.Format{hdr_format}
	bloom_desc.color_formats = bloom_formats[:]
	bloom_desc.depth_format = .UNDEFINED
	bloom_pipeline := vulkan_create_graphics_pipeline(&bloom_desc)

	composite_desc := common
	composite_desc.name = "BF_GPU.Post.Composite"
	composite_desc.fragment_shader = shaders[3]
	composite_formats := [1]vk.Format{swapchain_format}
	composite_desc.color_formats = composite_formats[:]
	composite_desc.depth_format = .UNDEFINED
	composite_pipeline := vulkan_create_graphics_pipeline(&composite_desc)

	ssao_desc := common
	ssao_desc.name = "BF_GPU.Post.SSAO"
	ssao_desc.fragment_shader = shaders[4]
	ssao_formats := [1]vk.Format{.R8_UNORM}
	ssao_desc.color_formats = ssao_formats[:]
	ssao_desc.depth_format = .UNDEFINED
	ssao_pipeline := vulkan_create_graphics_pipeline(&ssao_desc)

	// GTAO carries its own, smaller push-constant block.
	gtao_common := common
	gtao_common.push_constant_size = u32(size_of(PC_GTAO))
	gtao_desc := gtao_common
	gtao_desc.name = "BF_GPU.Post.GTAO"
	gtao_desc.fragment_shader = shaders[5]
	// The horizon pass writes AO in .r and the view normal in .gba, so its target
	// is RGBA8. The denoise writes the denoised AO into the R8 composite target.
	gtao_formats := [1]vk.Format{.R8G8B8A8_UNORM}
	gtao_desc.color_formats = gtao_formats[:]
	gtao_desc.depth_format = .UNDEFINED
	gtao_pipeline := vulkan_create_graphics_pipeline(&gtao_desc)

	gtao_denoise_desc := gtao_common
	gtao_denoise_desc.name = "BF_GPU.Post.GTAODenoise"
	gtao_denoise_desc.fragment_shader = shaders[6]
	gtao_denoise_formats := [1]vk.Format{.R8_UNORM}
	gtao_denoise_desc.color_formats = gtao_denoise_formats[:]
	gtao_denoise_desc.depth_format = .UNDEFINED
	gtao_denoise_pipeline := vulkan_create_graphics_pipeline(&gtao_denoise_desc)

	fxaa_desc := common
	fxaa_desc.name = "BF_GPU.Post.FXAA"
	fxaa_desc.fragment_shader = shaders[7]
	fxaa_formats := [1]vk.Format{swapchain_format}
	fxaa_desc.color_formats = fxaa_formats[:]
	fxaa_desc.depth_format = .UNDEFINED
	fxaa_pipeline := vulkan_create_graphics_pipeline(&fxaa_desc)

	if sky_pipeline == nil || bloom_pipeline == nil || composite_pipeline == nil ||
	   ssao_pipeline == nil || gtao_pipeline == nil || gtao_denoise_pipeline == nil ||
	   fxaa_pipeline == nil {
		log.error("[BF_GPU/Vulkan] post chain: graphics pipeline creation failed")
		if sky_pipeline != nil do vulkan_backend_destroy_pipeline_impl(sky_pipeline)
		if bloom_pipeline != nil do vulkan_backend_destroy_pipeline_impl(bloom_pipeline)
		if composite_pipeline != nil do vulkan_backend_destroy_pipeline_impl(composite_pipeline)
		if ssao_pipeline != nil do vulkan_backend_destroy_pipeline_impl(ssao_pipeline)
		if gtao_pipeline != nil do vulkan_backend_destroy_pipeline_impl(gtao_pipeline)
		if gtao_denoise_pipeline != nil do vulkan_backend_destroy_pipeline_impl(gtao_denoise_pipeline)
		if fxaa_pipeline != nil do vulkan_backend_destroy_pipeline_impl(fxaa_pipeline)
		for s in shaders do vulkan_backend_destroy_shader_impl(s)
		st.post_vertex_shader = nil
		st.post_sky_shader = nil
		st.post_bloom_shader = nil
		st.post_composite_shader = nil
		st.post_ssao_shader = nil
		st.post_gtao_shader = nil
		st.post_gtao_denoise_shader = nil
		st.post_fxaa_shader = nil
		return false
	}
	st.pipeline_sky = sky_pipeline
	st.pipeline_bloom = bloom_pipeline
	st.pipeline_composite = composite_pipeline
	st.pipeline_ssao = ssao_pipeline
	st.pipeline_gtao = gtao_pipeline
	st.pipeline_gtao_denoise = gtao_denoise_pipeline
	st.pipeline_fxaa = fxaa_pipeline

	// Histogram auto-exposure compute pipelines. They sample the HDR target
	// through the bindless set, so they need the full descriptor layout triple.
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
	return true
}

@(private)
post_chain_destroy_pipelines :: proc() {
	st := &POST_CHAIN_STATE
	for p in ([]rawptr{
		st.pipeline_sky, st.pipeline_bloom, st.pipeline_composite, st.pipeline_ssao,
		st.pipeline_gtao, st.pipeline_gtao_denoise, st.pipeline_fxaa,
		st.pipeline_exposure_histogram, st.pipeline_exposure_adapt,
	}) {
		if p != nil do vulkan_backend_destroy_pipeline_impl(p)
	}
	for s in ([]rawptr{
		st.post_vertex_shader, st.post_sky_shader, st.post_bloom_shader,
		st.post_composite_shader, st.post_ssao_shader,
		st.post_gtao_shader, st.post_gtao_denoise_shader, st.post_fxaa_shader,
		st.post_exposure_histogram_shader, st.post_exposure_adapt_shader,
	}) {
		if s != nil do vulkan_backend_destroy_shader_impl(s)
	}
}

// cstring_source turns a shader path / stage into the NUL-terminated string
// the compile hook expects. The resolver consumes it synchronously.
@(private)
cstring_source :: proc(value: string) -> cstring {
	return strings.clone_to_cstring(value, context.temp_allocator)
}

// Recording.

// post_chain_draw_sky draws the environment background into the HDR target.
// Called from the geometry pass while its rendering scope is open.
post_chain_draw_sky :: proc(cmd: vk.CommandBuffer, frame_ctx: ^Frame_Context_State) {
	st := &POST_CHAIN_STATE
	if !st.initialized do return
	if st.pipeline_sky == nil || !st.post_env_valid || render_probe_skip_sky() do return

	pipeline, layout := vulkan_pipeline_vk(st.pipeline_sky)
	if pipeline == {} || layout == {} do return

	slot := int(VULKAN_STATE.frame_index)
	if slot < 0 || slot >= POST_STATIC_SET_COUNT do return

	vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)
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
		vk.CmdBindDescriptorSets(cmd, .GRAPHICS, layout, 0, 1, &sets[0], 0, nil)
	}
	pc_copy := pc
	vk.CmdPushConstants(
		cmd, layout, {.VERTEX, .FRAGMENT}, 0,
		u32(size_of(PC_Post_Pass)), transmute([^]u8)&pc_copy,
	)
	vk.CmdDraw(cmd, 3, 1, 0, 0)
}

// post_chain_record runs the whole post chain. Called once per frame after the
// geometry pass; returns false only for a fatal recording error.
post_chain_record :: proc(
	cmd: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
	image_index: u32,
) -> bool {
	st := &POST_CHAIN_STATE
	if !st.initialized do return true
	if cmd == {} || frame_ctx == nil do return false
	if st.hdr.image == {} {
		// Target recreation failed; keep the swapchain presentable.
		vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
		vulkan_transition_swapchain_to_present(cmd, image_index)
		return true
	}

	settings := post_settings_sanitize(MODULE_STATE_VALUE.settings.post)
	frame_addr := frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr

	if render_probe_skip_post() {
		// Keep the swapchain in a presentable state when the chain is skipped
		// for profiling.
		vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
		vulkan_transition_swapchain_to_present(cmd, image_index)
		return true
	}

	exposure_state_addr: u64
	if settings.exposure_mode == .Auto {
		exposure_state_addr = post_chain_record_exposure(cmd, frame_ctx, settings)
	}

	debug_flags := post_chain_debug_flags()
	// Geometry debug views replace the shaded image, so AO / bloom would only
	// waste bandwidth.
	debug_raw := debug_view_raw_geometry()

	// --- AO (half resolution) ---
	debug_ao := (debug_flags & POST_FLAG_DEBUG_AO) != 0
	ao_mode := settings.ao_mode
	if debug_ao && ao_mode == .Off do ao_mode = .GTAO
	ao_active := false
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
		case .Off:
		}
	}

	// --- Bloom extract at quarter resolution ---
	bloom_available := !debug_raw && (settings.bloom || (debug_flags & POST_FLAG_DEBUG_BLOOM) != 0) &&
	                   st.bloom.image != {} && st.pipeline_bloom != nil
	if bloom_available {
		post_chain_transition_color(cmd, st.bloom.image, st.bloom.layout, .COLOR_ATTACHMENT_OPTIMAL)
		st.bloom.layout = .COLOR_ATTACHMENT_OPTIMAL

		bloom_pipeline, bloom_layout := vulkan_pipeline_vk(st.pipeline_bloom)
		slot := int(VULKAN_STATE.frame_index)
		post_chain_begin_rendering(cmd, st.bloom.view, .COLOR_ATTACHMENT_OPTIMAL, st.bloom.extent)
		vk.CmdBindPipeline(cmd, .GRAPHICS, bloom_pipeline)
		post_chain_set_viewport(cmd, st.bloom.extent)
		post_chain_draw_fullscreen(cmd, bloom_layout, st.post_sets[slot], PC_Post_Pass {
			frame_global_context_buffer_addr = frame_addr,
			param  = 1.0 / f32(st.render_extent.width),
			param2 = 1.0 / f32(st.render_extent.height),
		})
		vk.CmdEndRendering(cmd)

		post_chain_transition_color(cmd, st.bloom.image, st.bloom.layout, .SHADER_READ_ONLY_OPTIMAL)
		st.bloom.layout = .SHADER_READ_ONLY_OPTIMAL
	}

	// The composite samples the AO and bloom bindings unconditionally (the
	// shader branches on flags), so bring both to a sampled layout on the first
	// frame / after a resize even when the stages are off.
	if st.ao.image != {} && st.ao.layout == .UNDEFINED {
		// UNDEFINED -> read-only is flagged as a discarding transition; route
		// through the attachment layout so the barrier is unambiguous.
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
	// The overdraw debug target is bound unconditionally at binding 9, so it
	// must reach the sampled layout even when the Overdraw view is not selected.
	if st.overdraw.image != {} && st.overdraw.layout == .UNDEFINED {
		post_chain_transition_color(cmd, st.overdraw.image, .UNDEFINED, .COLOR_ATTACHMENT_OPTIMAL)
		post_chain_transition_color(cmd, st.overdraw.image, .COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
		st.overdraw.layout = .SHADER_READ_ONLY_OPTIMAL
	}

	// --- Composite ---
	// Every spatial AA path (FXAA, SMAA, CMAA2) resolves from the LDR
	// intermediate; a scaled render without AA reuses LDR + a hardware blit.
	fxaa_active := settings.aa == .Fxaa && st.ldr.image != {} && st.pipeline_fxaa != nil
	smaa_active := (settings.aa == .Smaa || settings.aa == .SmaaDepth) && st.ldr.image != {} && vulkan_smaa_ready()
	cmaa2_active := settings.aa == .Cmaa2 && st.ldr.image != {} && vulkan_cmaa2_ready()
	aa_active := fxaa_active || smaa_active || cmaa2_active
	scaled := st.render_extent.width != VULKAN_STATE.swapchain.extent.width ||
	          st.render_extent.height != VULKAN_STATE.swapchain.extent.height
	use_ldr := (scaled || aa_active) && st.ldr.image != {}

	composite_view: vk.ImageView
	composite_extent: vk.Extent2D
	if use_ldr {
		composite_view = st.ldr.view
		composite_extent = st.render_extent
		post_chain_transition_ldr(cmd, st.ldr.layout, .COLOR_ATTACHMENT_OPTIMAL)
		st.ldr.layout = .COLOR_ATTACHMENT_OPTIMAL
	} else {
		vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
		composite_view = VULKAN_STATE.swapchain.image_views[image_index]
		composite_extent = VULKAN_STATE.swapchain.extent
	}

	exposure := post_chain_resolved_exposure(settings, exposure_state_addr)
	flags := debug_flags
	if ao_active do flags |= POST_FLAG_AO_ACTIVE
	if bloom_available do flags |= POST_FLAG_BLOOM_ACTIVE
	diag_record_post_state(settings, settings.exposure_mode == .Auto ? 0.0 : exposure)

	composite_pipeline, composite_layout := vulkan_pipeline_vk(st.pipeline_composite)
	slot := int(VULKAN_STATE.frame_index)
	post_chain_begin_rendering(cmd, composite_view, .COLOR_ATTACHMENT_OPTIMAL, composite_extent, {0, 0, 0, 0})
	vk.CmdBindPipeline(cmd, .GRAPHICS, composite_pipeline)
	post_chain_set_viewport(cmd, composite_extent)
	post_chain_draw_fullscreen(cmd, composite_layout, st.post_sets[slot], PC_Post_Pass {
		frame_global_context_buffer_addr = frame_addr,
		exposure_state_buffer_addr       = exposure_state_addr,
		param                            = bloom_available ? settings.bloom_strength : 0.0,
		exposure                         = exposure,
		tonemap                          = u32(settings.tonemap),
		flags                            = flags,
		debug_view                       = debug_view_ordinal(),
		color_saturation                 = settings.color_saturation,
		color_contrast                   = settings.color_contrast,
		color_brightness                 = settings.color_brightness,
		color_gamma                      = settings.color_gamma,
		vignette_intensity               = settings.vignette_intensity,
		vignette_radius                  = settings.vignette_radius,
		color_tint_r                     = settings.color_tint[0],
		color_tint_g                     = settings.color_tint[1],
		color_tint_b                     = settings.color_tint[2],
	})
	vk.CmdEndRendering(cmd)

	// Fold the retained UI overlay into this pass when the composite wrote the
	// swapchain directly (no LDR / FXAA round trip). The UI blends straight on
	// top and the single present transition covers both writes. Skipped when the
	// meshlet pass runs: it re-targets the swapchain after the post chain.
	if !use_ldr && !vulkan_meshlet_initialized() && gpu_ui_frame_drawable() && vulkan_ui_draw(cmd, image_index) {
		UI_RENDER.ui_consumed = true
	}

	if aa_active {
		post_chain_transition_ldr(cmd, st.ldr.layout, .SHADER_READ_ONLY_OPTIMAL)
		st.ldr.layout = .SHADER_READ_ONLY_OPTIMAL
		if smaa_active {
			if vulkan_smaa_record(cmd, image_index, frame_addr, settings.aa == .SmaaDepth) do return true
			// SMAA bailed before writing the swapchain; still present a valid
			// layout. `to_present` assumes COLOR_ATTACHMENT.
			if VULKAN_STATE.swapchain.image_layouts[image_index] != .COLOR_ATTACHMENT_OPTIMAL {
				vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
			}
			vulkan_transition_swapchain_to_present(cmd, image_index)
			return true
		}
		if cmaa2_active {
			if vulkan_cmaa2_record(cmd, image_index, frame_addr) do return true
			if VULKAN_STATE.swapchain.image_layouts[image_index] != .COLOR_ATTACHMENT_OPTIMAL {
				vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
			}
			vulkan_transition_swapchain_to_present(cmd, image_index)
			return true
		}
		vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
		return post_chain_record_fxaa(cmd, image_index, frame_addr)
	}

	if use_ldr {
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
			// The composite reads the adapted value from the state buffer; the
			// push constant is only the fallback path.
			return 1.0
		}
	}
	exposure := MODULE_STATE_VALUE.environment.exposure
	if !(exposure > 0) do exposure = 1.0
	return exposure
}

@(private)
post_chain_debug_flags :: proc() -> u32 {
	when ODIN_DEBUG {
		#partial switch MODULE_STATE_VALUE.debug.view {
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
	// Swapchain-format targets are not custom-clear-compressible, so the GPU
	// only fast-clears them for an all-0 or all-1 value. The composite and FXAA
	// write fullscreen, so the actual clear colour never shows.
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

// post_chain_set_viewport_rect maps the fullscreen pass into the editor's
// viewport cell. The source targets are already clip-sized, so UV 0..1 maps
// the cell exactly.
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

// post_chain_begin_rendering_rect is post_chain_begin_rendering with an offset
// render area, used when the final present pass targets the viewport cell.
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
	st := &POST_CHAIN_STATE
	post_chain_transition_color(cmd, st.ao.image, st.ao.layout, .COLOR_ATTACHMENT_OPTIMAL)
	st.ao.layout = .COLOR_ATTACHMENT_OPTIMAL

	pipeline, layout := vulkan_pipeline_vk(st.pipeline_ssao)
	slot := int(VULKAN_STATE.frame_index)
	post_chain_begin_rendering(cmd, st.ao.view, .COLOR_ATTACHMENT_OPTIMAL, st.ao.extent)
	vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)
	post_chain_set_viewport(cmd, st.ao.extent)
	post_chain_draw_fullscreen(cmd, layout, st.post_sets[slot], PC_Post_Pass {
		frame_global_context_buffer_addr = frame_addr,
	})
	vk.CmdEndRendering(cmd)

	post_chain_transition_color(cmd, st.ao.image, st.ao.layout, .SHADER_READ_ONLY_OPTIMAL)
	st.ao.layout = .SHADER_READ_ONLY_OPTIMAL
}

// gtao_effective_slices/steps cap the AO cost on integrated GPUs without
// mutating the user's configured values (the editor still shows what they set).
@(private)
gtao_effective_slices :: proc(slices: u32) -> u32 {
	if VULKAN_STATE.profile.discrete do return slices
	return min(slices, GTAO_LOW_TIER_SLICES)
}

@(private)
gtao_effective_steps :: proc(steps: u32) -> u32 {
	if VULKAN_STATE.profile.discrete do return steps
	return min(steps, GTAO_LOW_TIER_STEPS)
}

// post_chain_record_gtao runs the horizon pass into the raw target and the
// edge-aware denoise into the composite-facing AO target. Both share PC_GTAO.
@(private)
post_chain_record_gtao :: proc(cmd: vk.CommandBuffer, frame_addr: u64, settings: Post_Settings) {
	st := &POST_CHAIN_STATE
	slot := int(VULKAN_STATE.frame_index)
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
	vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)
	post_chain_set_viewport(cmd, st.ao_raw.extent)
	post_chain_draw_fullscreen_gtao(cmd, layout, st.post_sets[slot], pc)
	vk.CmdEndRendering(cmd)
	post_chain_transition_color(cmd, st.ao_raw.image, st.ao_raw.layout, .SHADER_READ_ONLY_OPTIMAL)
	st.ao_raw.layout = .SHADER_READ_ONLY_OPTIMAL

	post_chain_transition_color(cmd, st.ao.image, st.ao.layout, .COLOR_ATTACHMENT_OPTIMAL)
	st.ao.layout = .COLOR_ATTACHMENT_OPTIMAL
	denoise_pipeline, denoise_layout := vulkan_pipeline_vk(st.pipeline_gtao_denoise)
	post_chain_begin_rendering(cmd, st.ao.view, .COLOR_ATTACHMENT_OPTIMAL, st.ao.extent)
	vk.CmdBindPipeline(cmd, .GRAPHICS, denoise_pipeline)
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
		vk.CmdBindDescriptorSets(cmd, .GRAPHICS, layout, 0, 1, &sets[0], 0, nil)
	}
	pc_copy := pc
	// The pipeline layout declares its push range for every bound stage; the
	// fullscreen vertex shader ignores these bytes, but stageFlags must cover
	// the range's VERTEX|FRAGMENT.
	vk.CmdPushConstants(
		cmd, layout, {.VERTEX, .FRAGMENT}, 0,
		u32(size_of(PC_GTAO)), transmute([^]u8)&pc_copy,
	)
	vk.CmdDraw(cmd, 3, 1, 0, 0)
}

@(private)
post_chain_record_fxaa :: proc(cmd: vk.CommandBuffer, image_index: u32, frame_addr: u64) -> bool {
	st := &POST_CHAIN_STATE
	pipeline, layout := vulkan_pipeline_vk(st.pipeline_fxaa)
	slot := int(VULKAN_STATE.frame_index)
	swap_extent := VULKAN_STATE.swapchain.extent
	clip := scene_clip_rect(swap_extent)
	post_chain_begin_rendering_rect(cmd, VULKAN_STATE.swapchain.image_views[image_index], .COLOR_ATTACHMENT_OPTIMAL, clip, {0, 0, 0, 0})
	vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)
	post_chain_set_viewport_rect(cmd, clip)
	post_chain_draw_fullscreen(cmd, layout, st.post_sets[slot], PC_Post_Pass {
		frame_global_context_buffer_addr = frame_addr,
		param  = 1.0 / f32(max(st.render_extent.width, 1)),
		param2 = 1.0 / f32(max(st.render_extent.height, 1)),
		// Integrated GPUs use the shorter FXAA edge search; discrete keeps the
		// full-quality 12-step search.
		flags  = VULKAN_STATE.profile.discrete ? 0 : POST_FLAG_FXAA_LOW,
	})
	vk.CmdEndRendering(cmd)
	vulkan_transition_swapchain_to_present(cmd, image_index)
	return true
}

// Exposure (histogram + adaptation).

@(private)
post_chain_exposure_buffers :: proc() -> (histogram: Gpu_Buffer_Entry, state: Gpu_Buffer_Entry, ok: bool) {
	fc := &MODULE_STATE_VALUE.frame_ctx
	histogram = fc.buffers[Gpu_Buffer_Kind.Exposure_Histogram]
	state = fc.buffers[Gpu_Buffer_Kind.Exposure_State]
	ok = histogram.handle != Gpu_Buffer_Handle(0) && state.handle != Gpu_Buffer_Handle(0) &&
	     histogram.device_addr != 0 && state.device_addr != 0
	return
}

@(private)
post_chain_seed_exposure :: proc() {
	st := &POST_CHAIN_STATE
	if st.exposure_seeded do return
	histogram, state, ok := post_chain_exposure_buffers()
	if !ok do return
	if MODULE_STATE_VALUE.backend == nil || MODULE_STATE_VALUE.backend.upload_buffer_immediate == nil do return

	bins: [257]u32
	initial := Gpu_Exposure_State {
		exposure          = 0.0, // adaptation adopts the first target immediately
		average_luminance = 0.0,
	}
	seed_ok := MODULE_STATE_VALUE.backend.upload_buffer_immediate(histogram.handle, raw_data(bins[:]), u64(size_of(bins)))
	seed_ok &= MODULE_STATE_VALUE.backend.upload_buffer_immediate(state.handle, &initial, u64(size_of(Gpu_Exposure_State)))
	st.exposure_seeded = seed_ok
	if !seed_ok {
		log.warn("[BF_GPU/Vulkan] post chain: exposure buffer seeding failed; auto exposure resets on first read")
	}
}

// post_chain_record_exposure dispatches the histogram and adaptation compute
// passes and returns the exposure state buffer address for the composite.
@(private)
post_chain_record_exposure :: proc(
	cmd: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
	settings: Post_Settings,
) -> u64 {
	st := &POST_CHAIN_STATE
	if st.pipeline_exposure_histogram == nil || st.pipeline_exposure_adapt == nil do return 0

	histogram, state, ok := post_chain_exposure_buffers()
	if !ok do return 0

	fid := int(VULKAN_STATE.frame_index)
	if fid < 0 || fid >= MAX_FRAMES_IN_FLIGHT do return 0
	if vulkan_descriptor_backend() == .Set {
		persistent := vulkan_descriptor_sets_get().persistent[fid]
		if persistent == {} do return 0
	}

	pc := PC_Exposure {
		frame_global_context_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		histogram_buffer_addr            = histogram.device_addr,
		exposure_state_buffer_addr       = state.device_addr,
		src_texture                      = vulkan_descriptor_bindless_index(st.hdr.handle),
		exposure_ev                      = settings.exposure_ev,
		dt                               = 1.0 / 60.0,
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

	// Make the adapted exposure visible to the composite's buffer_reference
	// read.
	frame_recorder_compute_to_graphics_barrier(cmd)
	return state.device_addr
}

// EXPOSURE_HISTOGRAM_GROUPS is the grid of 16x16 workgroups the luminance
// histogram samples over; 8x8 groups cover a 128x128 grid of screen samples.
EXPOSURE_HISTOGRAM_GROUPS :: u32(8)

@(private)
post_chain_compute_barrier :: proc(cmd: vk.CommandBuffer) {
	barrier := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.COMPUTE_SHADER},
		srcAccessMask = {.SHADER_WRITE},
		dstStageMask  = {.COMPUTE_SHADER},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE},
	}
	dep := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &barrier,
	}
	vk.CmdPipelineBarrier2(cmd, &dep)
}

// Layout transitions.

// post_chain_blit_to_swapchain upscales the render-extent LDR target into the
// swapchain with one hardware blit. This is the scaled-render path when FXAA
// is off.
post_chain_blit_to_swapchain :: proc(cmd: vk.CommandBuffer, image_index: u32) {
	st := &POST_CHAIN_STATE
	if st.ldr.image == {} do return

	post_chain_transition_ldr(cmd, st.ldr.layout, .TRANSFER_SRC_OPTIMAL)
	st.ldr.layout = .TRANSFER_SRC_OPTIMAL

	swapchain := &VULKAN_STATE.swapchain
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
			vk.Offset3D{i32(st.render_extent.width), i32(st.render_extent.height), 1},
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

// post_chain_transition_color moves an offscreen colour image between
// attachment and sampled layouts.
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

// post_chain_record_pass is the Frame_Recorder adapter for the post chain.
@(private)
post_chain_record_pass :: proc(rec: ^Frame_Recorder) -> bool {
	if rec.ctx == nil do return true
	return post_chain_record(rec.cmd, rec.ctx, rec.image_index)
}

// post_chain_pass_decl declares the post chain pass: HDR/bloom reads, bloom/
// AO/LDR writes, the exposure compute buffers and the swapchain present target.
// Declarations are intent only; the chain records its own internal barriers.
post_chain_pass_decl :: proc(ctx: ^Frame_Context_State, image_index: u32) -> Frame_Pass_Desc {
	pass := Frame_Pass_Desc {
		name   = "BF_GPU.Post",
		phase  = .Frame,
		record = post_chain_record_pass,
	}

	render_declare_image(
		&pass,
		POST_CHAIN_STATE.hdr.image,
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
	for image in ([3]vk.Image {POST_CHAIN_STATE.ao.image, POST_CHAIN_STATE.ao_raw.image, POST_CHAIN_STATE.bloom.image}) {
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
	if POST_CHAIN_STATE.ldr.image != {} {
		render_declare_image(
			&pass,
			POST_CHAIN_STATE.ldr.image,
			{.COLOR},
			.COLOR_ATTACHMENT_OPTIMAL,
			{.COLOR_ATTACHMENT_OUTPUT, .FRAGMENT_SHADER, .BLIT},
			{.COLOR_ATTACHMENT_WRITE, .SHADER_READ, .TRANSFER_READ},
			true,
		)
	}
	if int(image_index) < len(VULKAN_STATE.swapchain.images) {
		render_declare_image(
			&pass,
			VULKAN_STATE.swapchain.images[image_index],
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

// post_chain_transition_ldr moves the LDR target between attachment, sampled
// and transfer-source layouts.
post_chain_transition_ldr :: proc(
	cmd: vk.CommandBuffer,
	old_layout, new_layout: vk.ImageLayout,
) {
	st := &POST_CHAIN_STATE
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
