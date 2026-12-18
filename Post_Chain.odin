// Post-processing chain: owns HDR, bloom, AO (GTAO or SSAO), LDR and exposure
// targets plus all post-geometry fullscreen pipelines. Records as one
// Frame_Recorder pass after geometry; HDR/bloom keep bindless indices across
// target recreation.

package BF_GPU

import "core:log"
import "core:math"
import "core:strings"
import "../../Core"
import vk "vendor:vulkan"

// Aliases of the public SDK types so Renderer_Service can exchange them.
Exposure_Mode :: Core.Exposure_Mode
Tonemap_Mode :: Core.Tonemap_Mode
Anti_Aliasing_Mode :: Core.Anti_Aliasing_Mode
Ambient_Occlusion_Mode :: Core.Ambient_Occlusion_Mode
NVG_Phosphor :: Core.NVG_Phosphor
NVG_Tube_Preset :: Core.NVG_Tube_Preset
Thermal_Overlay_Mode :: Core.Thermal_Overlay_Mode
Thermal_Polarity :: Core.Thermal_Polarity


anti_aliasing_samples :: proc(mode: Anti_Aliasing_Mode) -> u32 {
	switch mode {
	case .Off, .Fxaa, .Smaa, .SmaaDepth, .Cmaa2: return 1
	case .Msaa2x:              return 2
	case .Msaa4x:              return 4
	}
	return 1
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

	anti_gamma_black_floor:    f32,
	anti_gamma_noise_strength: f32,
	anti_gamma_noise_knee:     f32,
	nvg_overlay:               bool,
	nvg_preset:                NVG_Tube_Preset,
	nvg_phosphor:              NVG_Phosphor,
	nvg_gain:                  f32,
	nvg_gain_nominal:          f32,
	nvg_snr:                   f32,
	nvg_ebi_lux:               f32,
	nvg_black_floor:           f32,
	nvg_output_max:            f32,
	nvg_autogate_knee:         f32,
	nvg_input_scale:           f32,
	nvg_dc_input_max:          f32,
	nvg_d_min:                 f32,
	nvg_tau_attack:            f32,
	nvg_tau_release:           f32,
	nvg_gate_noise:            f32,
	nvg_resolution_lp:         f32,
	nvg_decay_ms:              f32,
	nvg_decay_slow_ms:         f32,
	nvg_decay_slow_mix:        f32,
	nvg_ion_strike_sensitivity: f32,
	nvg_autogate_enabled:      bool,
	nvg_gate_flicker:          f32,
	nvg_flicker_hz:            f32,
	nvg_gate_hunting:          f32,
	nvg_bright_threshold:      f32,
	nvg_blackout_strength:     f32,
	nvg_halo_strength:         f32,
	nvg_fixed_pattern:         f32,
	nvg_grain_size:            f32,
	nvg_blemish_strength:      f32,
	nvg_tube_mask_radius:      f32,
	nvg_tube_mask_softness:    f32,
	nvg_eye_adapt_seconds:     f32,
	nvg_outside_darken:        f32,
	nvg_afterimage_strength:   f32,

	thermal_mode:              Thermal_Overlay_Mode,
	thermal_polarity:          Thermal_Polarity,
	thermal_rect_enabled:      bool,
	thermal_rect:              [4]f32,
	thermal_color:             [3]f32,
	thermal_outline_threshold: f32,
	thermal_outline_thickness: f32,
	thermal_patrol_threshold:  f32,
	thermal_patrol_band:       f32,
	thermal_fusion_blend:      f32,
	thermal_gain:              f32,
	thermal_misalignment:      f32,
	thermal_misalignment_dir:  [2]f32,
	thermal_sensor_noise:      f32,
	thermal_column_noise:      f32,
	thermal_dead_pixels:       f32,
	thermal_nuc_interval:      f32,
	thermal_nuc_flash:         f32,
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
FOG_ANISOTROPY_DEFAULT :: f32(0.6)

// Neutral values leave the composite unchanged.
COLOR_SATURATION_DEFAULT :: f32(1.0)
COLOR_CONTRAST_DEFAULT :: f32(1.0)
COLOR_BRIGHTNESS_DEFAULT :: f32(0.0)
COLOR_GAMMA_DEFAULT :: f32(1.0)
COLOR_TINT_DEFAULT :: [3]f32{1.0, 1.0, 1.0}
VIGNETTE_INTENSITY_DEFAULT :: f32(0.0)
VIGNETTE_RADIUS_DEFAULT :: f32(0.75)
ANTI_GAMMA_BLACK_FLOOR_DEFAULT :: f32(0.0)
ANTI_GAMMA_NOISE_STRENGTH_DEFAULT :: f32(0.0)
ANTI_GAMMA_NOISE_KNEE_DEFAULT :: f32(0.08)

NVG_PHOSPHOR_DEFAULT :: NVG_Phosphor.P43_Green
NVG_PRESET_DEFAULT :: NVG_Tube_Preset.Gen3_Filmed
NVG_GAIN_DEFAULT :: f32(50000.0)
NVG_GAIN_NOMINAL_DEFAULT :: f32(50000.0)
NVG_SNR_DEFAULT :: f32(25.0)
NVG_EBI_LUX_DEFAULT :: f32(2.0e-11)
NVG_BLACK_FLOOR_DEFAULT :: f32(0.03)
NVG_OUTPUT_MAX_DEFAULT :: f32(2500.0)
NVG_AUTOGATE_KNEE_DEFAULT :: f32(0.8)
NVG_INPUT_SCALE_DEFAULT :: f32(0.1)
NVG_DC_INPUT_MAX_DEFAULT :: f32(5.0e-3)
NVG_D_MIN_DEFAULT :: f32(0.001)
NVG_TAU_ATTACK_DEFAULT :: f32(0.010)
NVG_TAU_RELEASE_DEFAULT :: f32(0.100)
NVG_GATE_NOISE_DEFAULT :: f32(0.5)
NVG_RESOLUTION_LP_DEFAULT :: f32(68.0)
NVG_DECAY_MS_DEFAULT :: f32(3.0)
NVG_DECAY_SLOW_MS_DEFAULT :: f32(0.0)
NVG_DECAY_SLOW_MIX_DEFAULT :: f32(0.0)
NVG_ION_STRIKE_SENSITIVITY_DEFAULT :: f32(0.35)
NVG_AUTOGATE_ENABLED_DEFAULT :: true
NVG_GATE_FLICKER_DEFAULT :: f32(0.05)
NVG_FLICKER_HZ_DEFAULT :: f32(18.0)
NVG_GATE_HUNTING_DEFAULT :: f32(0.12)
NVG_BRIGHT_THRESHOLD_DEFAULT :: f32(0.85)
NVG_BLACKOUT_STRENGTH_DEFAULT :: f32(0.75)
NVG_HALO_STRENGTH_DEFAULT :: f32(0.35)
NVG_FIXED_PATTERN_DEFAULT :: f32(0.35)
NVG_GRAIN_SIZE_DEFAULT :: f32(1.0)
NVG_BLEMISH_STRENGTH_DEFAULT :: f32(0.25)
NVG_TUBE_MASK_RADIUS_DEFAULT :: f32(0.46)
NVG_TUBE_MASK_SOFTNESS_DEFAULT :: f32(0.035)
NVG_EYE_ADAPT_SECONDS_DEFAULT :: f32(1.5)
	NVG_OUTSIDE_DARKEN_DEFAULT :: f32(0.90)
NVG_AFTERIMAGE_STRENGTH_DEFAULT :: f32(1.0)

THERMAL_MODE_DEFAULT :: Thermal_Overlay_Mode.Off
THERMAL_POLARITY_DEFAULT :: Thermal_Polarity.White_Hot
// Centered inset covering 40% of the screen area (0.75 * 0.5333 = 0.40).
THERMAL_RECT_DEFAULT :: [4]f32{0.125, 0.2333333, 0.75, 0.5333333}
THERMAL_COLOR_DEFAULT :: [3]f32{1.0, 0.6, 0.0}
THERMAL_OUTLINE_THRESHOLD_DEFAULT :: f32(0.08)
THERMAL_OUTLINE_THICKNESS_DEFAULT :: f32(1.0)
THERMAL_PATROL_THRESHOLD_DEFAULT :: f32(0.25)
THERMAL_PATROL_BAND_DEFAULT :: f32(0.15)
THERMAL_FUSION_BLEND_DEFAULT :: f32(0.65)
THERMAL_GAIN_DEFAULT :: f32(1.0)
THERMAL_MISALIGNMENT_DEFAULT :: f32(0.0)
THERMAL_MISALIGNMENT_DIR_DEFAULT :: [2]f32{0.8, -0.6}
THERMAL_SENSOR_NOISE_DEFAULT :: f32(0.03)
THERMAL_COLUMN_NOISE_DEFAULT :: f32(0.02)
THERMAL_DEAD_PIXELS_DEFAULT :: f32(0.0005)
THERMAL_NUC_INTERVAL_DEFAULT :: f32(8.0)
THERMAL_NUC_FLASH_DEFAULT :: f32(0.35)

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
	if !(out.anti_gamma_black_floor >= 0.0) do out.anti_gamma_black_floor = ANTI_GAMMA_BLACK_FLOOR_DEFAULT
	out.anti_gamma_black_floor = clamp(out.anti_gamma_black_floor, 0.0, 1.0)
	if !(out.anti_gamma_noise_strength >= 0.0) do out.anti_gamma_noise_strength = ANTI_GAMMA_NOISE_STRENGTH_DEFAULT
	out.anti_gamma_noise_strength = clamp(out.anti_gamma_noise_strength, 0.0, 1.0)
	if !(out.anti_gamma_noise_knee > 0.0) do out.anti_gamma_noise_knee = ANTI_GAMMA_NOISE_KNEE_DEFAULT
	out.anti_gamma_noise_knee = clamp(out.anti_gamma_noise_knee, 0.0, 1.0)
	if out.anti_gamma_noise_knee <= out.anti_gamma_black_floor {
		out.anti_gamma_noise_knee = min(out.anti_gamma_black_floor + 0.01, 1.0)
	}
	switch out.nvg_phosphor {
	case .P43_Green, .P45_White, .P20_Legacy, .P45_Blue:
	case:
		out.nvg_phosphor = NVG_PHOSPHOR_DEFAULT
	}
	switch out.nvg_preset {
	case .Gen2_Plus, .Gen3_Filmed, .Gen3_Filmless, .Gen3_White, .PVS_504_Gen2_P20, .Gen3_White_Blue, .PVS_504_Gen3_Upgrade, .Custom:
	case:
		out.nvg_preset = NVG_PRESET_DEFAULT
	}
	if !(out.nvg_gain > 0.0 && out.nvg_gain <= 200000.0) do out.nvg_gain = NVG_GAIN_DEFAULT
	if !(out.nvg_gain_nominal > 0.0 && out.nvg_gain_nominal <= 200000.0) do out.nvg_gain_nominal = NVG_GAIN_NOMINAL_DEFAULT
	if !(out.nvg_snr > 0.0 && out.nvg_snr <= 200.0) do out.nvg_snr = NVG_SNR_DEFAULT
	if !(out.nvg_ebi_lux >= 0.0 && out.nvg_ebi_lux <= 1.0e-6) do out.nvg_ebi_lux = NVG_EBI_LUX_DEFAULT
	if !(out.nvg_black_floor >= 0.0) do out.nvg_black_floor = NVG_BLACK_FLOOR_DEFAULT
	out.nvg_black_floor = clamp(out.nvg_black_floor, 0.0, 1.0)
	if !(out.nvg_output_max > 0.0 && out.nvg_output_max <= 100000.0) do out.nvg_output_max = NVG_OUTPUT_MAX_DEFAULT
	if !(out.nvg_autogate_knee > 0.0 && out.nvg_autogate_knee <= 1.0) do out.nvg_autogate_knee = NVG_AUTOGATE_KNEE_DEFAULT
	out.nvg_autogate_knee = clamp(out.nvg_autogate_knee, 0.05, 0.98)
	if !(out.nvg_input_scale > 0.0 && out.nvg_input_scale <= 1000.0) do out.nvg_input_scale = NVG_INPUT_SCALE_DEFAULT
	if !(out.nvg_dc_input_max > 0.0 && out.nvg_dc_input_max <= 100.0) do out.nvg_dc_input_max = NVG_DC_INPUT_MAX_DEFAULT
	if !(out.nvg_d_min > 0.0 && out.nvg_d_min <= 0.5) do out.nvg_d_min = NVG_D_MIN_DEFAULT
	if !(out.nvg_tau_attack > 0.0 && out.nvg_tau_attack <= 2.0) do out.nvg_tau_attack = NVG_TAU_ATTACK_DEFAULT
	if !(out.nvg_tau_release > 0.0 && out.nvg_tau_release <= 2.0) do out.nvg_tau_release = NVG_TAU_RELEASE_DEFAULT
	if !(out.nvg_gate_noise >= 0.0 && out.nvg_gate_noise <= 4.0) do out.nvg_gate_noise = NVG_GATE_NOISE_DEFAULT
	if !(out.nvg_resolution_lp > 0.0 && out.nvg_resolution_lp <= 200.0) do out.nvg_resolution_lp = NVG_RESOLUTION_LP_DEFAULT
	out.nvg_resolution_lp = clamp(out.nvg_resolution_lp, 1.0, 200.0)
	if !(out.nvg_decay_ms >= 0.0 && out.nvg_decay_ms <= 500.0) do out.nvg_decay_ms = NVG_DECAY_MS_DEFAULT
	if !(out.nvg_decay_slow_ms >= 0.0 && out.nvg_decay_slow_ms <= 500.0) do out.nvg_decay_slow_ms = NVG_DECAY_SLOW_MS_DEFAULT
	if !(out.nvg_decay_slow_mix >= 0.0 && out.nvg_decay_slow_mix <= 1.0) do out.nvg_decay_slow_mix = NVG_DECAY_SLOW_MIX_DEFAULT
	if !(out.nvg_ion_strike_sensitivity >= 0.0 && out.nvg_ion_strike_sensitivity <= 1.0) do out.nvg_ion_strike_sensitivity = NVG_ION_STRIKE_SENSITIVITY_DEFAULT
	if !(out.nvg_gate_flicker >= 0.0 && out.nvg_gate_flicker <= 1.0) do out.nvg_gate_flicker = NVG_GATE_FLICKER_DEFAULT
	if !(out.nvg_flicker_hz >= 0.0 && out.nvg_flicker_hz <= 200.0) do out.nvg_flicker_hz = NVG_FLICKER_HZ_DEFAULT
	if !(out.nvg_gate_hunting >= 0.0 && out.nvg_gate_hunting <= 1.0) do out.nvg_gate_hunting = NVG_GATE_HUNTING_DEFAULT
	if !(out.nvg_bright_threshold > 0.0 && out.nvg_bright_threshold <= 4.0) do out.nvg_bright_threshold = NVG_BRIGHT_THRESHOLD_DEFAULT
	if !(out.nvg_blackout_strength >= 0.0 && out.nvg_blackout_strength <= 1.0) do out.nvg_blackout_strength = NVG_BLACKOUT_STRENGTH_DEFAULT
	if !(out.nvg_halo_strength >= 0.0 && out.nvg_halo_strength <= 4.0) do out.nvg_halo_strength = NVG_HALO_STRENGTH_DEFAULT
	if !(out.nvg_fixed_pattern >= 0.0 && out.nvg_fixed_pattern <= 1.0) do out.nvg_fixed_pattern = NVG_FIXED_PATTERN_DEFAULT
	if !(out.nvg_grain_size > 0.0 && out.nvg_grain_size <= 8.0) do out.nvg_grain_size = NVG_GRAIN_SIZE_DEFAULT
	if !(out.nvg_blemish_strength >= 0.0 && out.nvg_blemish_strength <= 1.0) do out.nvg_blemish_strength = NVG_BLEMISH_STRENGTH_DEFAULT
	if !(out.nvg_tube_mask_radius > 0.0 && out.nvg_tube_mask_radius <= 1.5) do out.nvg_tube_mask_radius = NVG_TUBE_MASK_RADIUS_DEFAULT
	out.nvg_tube_mask_radius = clamp(out.nvg_tube_mask_radius, 0.05, 1.5)
	if !(out.nvg_tube_mask_softness >= 0.0 && out.nvg_tube_mask_softness <= 0.5) do out.nvg_tube_mask_softness = NVG_TUBE_MASK_SOFTNESS_DEFAULT
	if !(out.nvg_eye_adapt_seconds >= 0.0 && out.nvg_eye_adapt_seconds <= 10.0) do out.nvg_eye_adapt_seconds = NVG_EYE_ADAPT_SECONDS_DEFAULT
	if !(out.nvg_outside_darken >= 0.0 && out.nvg_outside_darken <= 1.0) do out.nvg_outside_darken = NVG_OUTSIDE_DARKEN_DEFAULT
	if !(out.nvg_afterimage_strength >= 0.0 && out.nvg_afterimage_strength <= 2.0) do out.nvg_afterimage_strength = NVG_AFTERIMAGE_STRENGTH_DEFAULT
	if !(out.thermal_sensor_noise >= 0.0 && out.thermal_sensor_noise <= 1.0) do out.thermal_sensor_noise = THERMAL_SENSOR_NOISE_DEFAULT
	if !(out.thermal_column_noise >= 0.0 && out.thermal_column_noise <= 1.0) do out.thermal_column_noise = THERMAL_COLUMN_NOISE_DEFAULT
	if !(out.thermal_dead_pixels >= 0.0 && out.thermal_dead_pixels <= 0.1) do out.thermal_dead_pixels = THERMAL_DEAD_PIXELS_DEFAULT
	if !(out.thermal_nuc_interval >= 0.0 && out.thermal_nuc_interval <= 120.0) do out.thermal_nuc_interval = THERMAL_NUC_INTERVAL_DEFAULT
	if !(out.thermal_nuc_flash >= 0.0 && out.thermal_nuc_flash <= 1.0) do out.thermal_nuc_flash = THERMAL_NUC_FLASH_DEFAULT
	switch out.thermal_mode {
	case .Off, .Full_Thermal, .Patrol, .Outline:
	case:
		out.thermal_mode = THERMAL_MODE_DEFAULT
	}
	switch out.thermal_polarity {
	case .White_Hot, .Black_Hot:
	case:
		out.thermal_polarity = THERMAL_POLARITY_DEFAULT
	}
	default_rect := THERMAL_RECT_DEFAULT
	for i in 0 ..< len(out.thermal_rect) {
		v := out.thermal_rect[i]
		if !(v >= 0.0 && v <= 1.0) do v = default_rect[i]
		out.thermal_rect[i] = clamp(v, 0.0, 1.0)
	}
	if out.thermal_rect_enabled && out.thermal_rect[2] <= 0.0 do out.thermal_rect[2] = default_rect[2]
	if out.thermal_rect_enabled && out.thermal_rect[3] <= 0.0 do out.thermal_rect[3] = default_rect[3]
	default_thermal_color := THERMAL_COLOR_DEFAULT
	for i in 0 ..< len(out.thermal_color) {
		c := out.thermal_color[i]
		if !(c >= 0.0 && c <= 4.0) do c = default_thermal_color[i]
		out.thermal_color[i] = clamp(c, 0.0, 4.0)
	}
	if !(out.thermal_outline_threshold > 0.0 && out.thermal_outline_threshold <= 1.0) do out.thermal_outline_threshold = THERMAL_OUTLINE_THRESHOLD_DEFAULT
	if !(out.thermal_outline_thickness >= 0.0 && out.thermal_outline_thickness <= 8.0) do out.thermal_outline_thickness = THERMAL_OUTLINE_THICKNESS_DEFAULT
	if !(out.thermal_patrol_threshold >= 0.0 && out.thermal_patrol_threshold <= 1.0) do out.thermal_patrol_threshold = THERMAL_PATROL_THRESHOLD_DEFAULT
	if !(out.thermal_patrol_band > 0.0 && out.thermal_patrol_band <= 1.0) do out.thermal_patrol_band = THERMAL_PATROL_BAND_DEFAULT
	if !(out.thermal_fusion_blend >= 0.0 && out.thermal_fusion_blend <= 1.0) do out.thermal_fusion_blend = THERMAL_FUSION_BLEND_DEFAULT
	if !(out.thermal_gain > 0.0 && out.thermal_gain <= 100.0) do out.thermal_gain = THERMAL_GAIN_DEFAULT
	if !(out.thermal_misalignment >= 0.0 && out.thermal_misalignment <= 1.0) do out.thermal_misalignment = THERMAL_MISALIGNMENT_DEFAULT
	if !(out.thermal_misalignment_dir[0] >= -1.0 && out.thermal_misalignment_dir[0] <= 1.0) do out.thermal_misalignment_dir[0] = 0.8
	if !(out.thermal_misalignment_dir[1] >= -1.0 && out.thermal_misalignment_dir[1] <= 1.0) do out.thermal_misalignment_dir[1] = -0.6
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
		anti_gamma_black_floor = settings.anti_gamma_black_floor,
		anti_gamma_noise_strength = settings.anti_gamma_noise_strength,
		anti_gamma_noise_knee = settings.anti_gamma_noise_knee,
		nvg_overlay = settings.nvg_overlay,
		nvg_preset = NVG_Tube_Preset(settings.nvg_preset),
		nvg_phosphor = NVG_Phosphor(settings.nvg_phosphor),
		nvg_gain = settings.nvg_gain,
		nvg_gain_nominal = settings.nvg_gain_nominal,
		nvg_snr = settings.nvg_snr,
		nvg_ebi_lux = settings.nvg_ebi_lux,
		nvg_black_floor = settings.nvg_black_floor,
		nvg_output_max = settings.nvg_output_max,
		nvg_autogate_knee = settings.nvg_autogate_knee,
		nvg_input_scale = settings.nvg_input_scale,
		nvg_dc_input_max = settings.nvg_dc_input_max,
		nvg_d_min = settings.nvg_d_min,
		nvg_tau_attack = settings.nvg_tau_attack,
		nvg_tau_release = settings.nvg_tau_release,
		nvg_gate_noise = settings.nvg_gate_noise,
		nvg_resolution_lp = settings.nvg_resolution_lp,
		nvg_decay_ms = settings.nvg_decay_ms,
		nvg_decay_slow_ms = settings.nvg_decay_slow_ms,
		nvg_decay_slow_mix = settings.nvg_decay_slow_mix,
		nvg_ion_strike_sensitivity = settings.nvg_ion_strike_sensitivity,
		nvg_autogate_enabled = settings.nvg_autogate_enabled,
		nvg_gate_flicker = settings.nvg_gate_flicker,
		nvg_flicker_hz = settings.nvg_flicker_hz,
		nvg_gate_hunting = settings.nvg_gate_hunting,
		nvg_bright_threshold = settings.nvg_bright_threshold,
		nvg_blackout_strength = settings.nvg_blackout_strength,
		nvg_halo_strength = settings.nvg_halo_strength,
		nvg_fixed_pattern = settings.nvg_fixed_pattern,
		nvg_grain_size = settings.nvg_grain_size,
		nvg_blemish_strength = settings.nvg_blemish_strength,
		nvg_tube_mask_radius = settings.nvg_tube_mask_radius,
		nvg_tube_mask_softness = settings.nvg_tube_mask_softness,
		nvg_eye_adapt_seconds = settings.nvg_eye_adapt_seconds,
		nvg_outside_darken = settings.nvg_outside_darken,
		nvg_afterimage_strength = settings.nvg_afterimage_strength,
		thermal_mode = Thermal_Overlay_Mode(settings.thermal_mode),
		thermal_polarity = Thermal_Polarity(settings.thermal_polarity),
		thermal_rect_enabled = settings.thermal_rect_enabled,
		thermal_rect = settings.thermal_rect,
		thermal_color = settings.thermal_color,
		thermal_outline_threshold = settings.thermal_outline_threshold,
		thermal_outline_thickness = settings.thermal_outline_thickness,
		thermal_patrol_threshold = settings.thermal_patrol_threshold,
		thermal_patrol_band = settings.thermal_patrol_band,
		thermal_fusion_blend = settings.thermal_fusion_blend,
		thermal_gain = settings.thermal_gain,
		thermal_misalignment = settings.thermal_misalignment,
		thermal_misalignment_dir = settings.thermal_misalignment_dir,
		thermal_sensor_noise = settings.thermal_sensor_noise,
		thermal_column_noise = settings.thermal_column_noise,
		thermal_dead_pixels = settings.thermal_dead_pixels,
		thermal_nuc_interval = settings.thermal_nuc_interval,
		thermal_nuc_flash = settings.thermal_nuc_flash,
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
		anti_gamma_black_floor = settings.anti_gamma_black_floor,
		anti_gamma_noise_strength = settings.anti_gamma_noise_strength,
		anti_gamma_noise_knee = settings.anti_gamma_noise_knee,
		nvg_overlay = settings.nvg_overlay,
		nvg_preset = Core.NVG_Tube_Preset(settings.nvg_preset),
		nvg_phosphor = Core.NVG_Phosphor(settings.nvg_phosphor),
		nvg_gain = settings.nvg_gain,
		nvg_gain_nominal = settings.nvg_gain_nominal,
		nvg_snr = settings.nvg_snr,
		nvg_ebi_lux = settings.nvg_ebi_lux,
		nvg_black_floor = settings.nvg_black_floor,
		nvg_output_max = settings.nvg_output_max,
		nvg_autogate_knee = settings.nvg_autogate_knee,
		nvg_input_scale = settings.nvg_input_scale,
		nvg_dc_input_max = settings.nvg_dc_input_max,
		nvg_d_min = settings.nvg_d_min,
		nvg_tau_attack = settings.nvg_tau_attack,
		nvg_tau_release = settings.nvg_tau_release,
		nvg_gate_noise = settings.nvg_gate_noise,
		nvg_resolution_lp = settings.nvg_resolution_lp,
		nvg_decay_ms = settings.nvg_decay_ms,
		nvg_decay_slow_ms = settings.nvg_decay_slow_ms,
		nvg_decay_slow_mix = settings.nvg_decay_slow_mix,
		nvg_ion_strike_sensitivity = settings.nvg_ion_strike_sensitivity,
		nvg_autogate_enabled = settings.nvg_autogate_enabled,
		nvg_gate_flicker = settings.nvg_gate_flicker,
		nvg_flicker_hz = settings.nvg_flicker_hz,
		nvg_gate_hunting = settings.nvg_gate_hunting,
		nvg_bright_threshold = settings.nvg_bright_threshold,
		nvg_blackout_strength = settings.nvg_blackout_strength,
		nvg_halo_strength = settings.nvg_halo_strength,
		nvg_fixed_pattern = settings.nvg_fixed_pattern,
		nvg_grain_size = settings.nvg_grain_size,
		nvg_blemish_strength = settings.nvg_blemish_strength,
		nvg_tube_mask_radius = settings.nvg_tube_mask_radius,
		nvg_tube_mask_softness = settings.nvg_tube_mask_softness,
		nvg_eye_adapt_seconds = settings.nvg_eye_adapt_seconds,
		nvg_outside_darken = settings.nvg_outside_darken,
		nvg_afterimage_strength = settings.nvg_afterimage_strength,
		thermal_mode = Core.Thermal_Overlay_Mode(settings.thermal_mode),
		thermal_polarity = Core.Thermal_Polarity(settings.thermal_polarity),
		thermal_rect_enabled = settings.thermal_rect_enabled,
		thermal_rect = settings.thermal_rect,
		thermal_color = settings.thermal_color,
		thermal_outline_threshold = settings.thermal_outline_threshold,
		thermal_outline_thickness = settings.thermal_outline_thickness,
		thermal_patrol_threshold = settings.thermal_patrol_threshold,
		thermal_patrol_band = settings.thermal_patrol_band,
		thermal_fusion_blend = settings.thermal_fusion_blend,
		thermal_gain = settings.thermal_gain,
		thermal_misalignment = settings.thermal_misalignment,
		thermal_misalignment_dir = settings.thermal_misalignment_dir,
		thermal_sensor_noise = settings.thermal_sensor_noise,
		thermal_column_noise = settings.thermal_column_noise,
		thermal_dead_pixels = settings.thermal_dead_pixels,
		thermal_nuc_interval = settings.thermal_nuc_interval,
		thermal_nuc_flash = settings.thermal_nuc_flash,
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
	pipeline_bloom:      rawptr,
	pipeline_composite:  rawptr,
	// Specialized composite for the scope resolve pass (compile-time
	// BF_COMPOSITE_SCOPE); falls back to pipeline_composite when unavailable.
	pipeline_composite_scope: rawptr,
	pipeline_ssao:       rawptr,
	pipeline_gtao:       rawptr,
	pipeline_gtao_denoise: rawptr,
	pipeline_fxaa:       rawptr,
	pipeline_exposure_histogram: rawptr,
	pipeline_exposure_adapt:     rawptr,
	pipeline_nvg_autogate:       rawptr,

	post_vertex_shader:    rawptr,
	post_sky_shader:       rawptr,
	post_bloom_shader:     rawptr,
	post_composite_shader: rawptr,
	post_composite_scope_shader: rawptr,
	post_ssao_shader:      rawptr,
	post_gtao_shader:      rawptr,
	post_gtao_denoise_shader: rawptr,
	post_fxaa_shader:      rawptr,
	post_exposure_histogram_shader: rawptr,
	post_exposure_adapt_shader:     rawptr,
	post_nvg_autogate_shader:       rawptr,

	// HDR and bloom are bindless; AO, AO raw and LDR are sampled through the
	// chain's static descriptor set.
	hdr:      Post_Target,
	bloom:    Post_Target,
	ao:       Post_Target,
	ao_raw:   Post_Target,
	ldr:      Post_Target,
	// Empty when anti-aliasing is not an Msaa* mode or sample count is unsupported.
	// Traditional pass renders into it and resolves into `hdr`.
	hdr_msaa: Post_Target,
	// Debug overdraw target (R16_UNORM, additive); DEBUG only.
	overdraw: Post_Target,
	// Normalised temperature field written by the dedicated thermal pass at
	// sensor resolution, plus the matching low-res depth prepass target.
	thermal:       Post_Target,
	thermal_depth: Post_Target,
	// Tileable Gaussian grain texture for NVG grain (RGBA8, four channels).
	nvg_noise: Post_Target,
	// Previous final frame for phosphor persistence: RGB plus the
	// sqrt-encoded tube signal in alpha; LDR format, blit-updated.
	nvg_history: Post_Target,
	nvg_history_ready: bool,

	// Internal render extent (swapchain extent scaled by render_scale).
	render_extent: vk.Extent2D,

	post_sampler: Gpu_Sampler_Handle,
	// Repeat/nearest sampler for the tileable NVG noise texture.
	noise_sampler: Gpu_Sampler_Handle,
	// Nearest/clamp sampler: depth formats need not support linear filtering.
	post_depth_sampler: Gpu_Sampler_Handle,

	// One static combined-sampler set per frame in flight. Bindings:
	//   0 HDR, 1 bloom, 2 environment sky, 3 scene depth, 4 AO, 5 LDR, 6 raw AO,
	//   7 Hi-Z pyramid, 8 shadow map, 9 overdraw, 10 thermal, 11 NVG history,
	//   12 scope display texture, 13 NVG noise.
	post_static_layout: vk.DescriptorSetLayout,
	post_static_pool:   vk.DescriptorPool,
	post_sets:          [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSet,
	// Scope resolve source set: HDR/depth point at the scope targets in
	// auxiliary mode and fall back to the main scene targets in screen-space mode.
	scope_sets:         [MAX_FRAMES_IN_FLIGHT]vk.DescriptorSet,
	post_env_valid:     bool,

	// One-time seed uploads for auto-exposure and NVG autogate buffers.
	exposure_seeded:      bool,
	nvg_autogate_seeded:  bool,
	// Host-side idle tracking so the autogate compute can stop once the eye
	// adaptation / afterimage state has fully decayed.
	nvg_gate_idle_time:   f32,
	nvg_gate_flushed:     bool,

	// Cached descriptor bindings; sets are only rewritten when a target view,
	// sampler or layout actually changes.
	set_cache_valid:       [POST_STATIC_SET_COUNT]bool,
	post_set_cache:        [POST_STATIC_SET_COUNT][POST_STATIC_BINDING_COUNT]vk.DescriptorImageInfo,
	scope_set_cache_valid: [POST_STATIC_SET_COUNT]bool,
	scope_set_cache:       [POST_STATIC_SET_COUNT][POST_STATIC_BINDING_COUNT]vk.DescriptorImageInfo,

	initialized: bool,
}

POST_STATIC_SET_COUNT :: MAX_FRAMES_IN_FLIGHT
// Bindings 0..6 are the scene targets, 7..9 debug views, 10 thermal, 11 NVG history,
// 12 scope display texture, 13 NVG noise.
POST_STATIC_BINDING_COUNT :: 14

// Thermal target resolution matches the simulated sensor lattice in Composite.frag.
THERMAL_TARGET_WIDTH  :: u32(320)
THERMAL_TARGET_HEIGHT :: u32(240)

NVG_NOISE_SIZE   :: 256
NVG_NOISE_PIXELS :: NVG_NOISE_SIZE * NVG_NOISE_SIZE

// Mirrors Shaders/Includes/PushConstants/PostPassPC.glsl.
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
	color_saturation:                 f32,
	color_contrast:                   f32,
	color_brightness:                 f32,
	color_gamma:                      f32,
	vignette_intensity:               f32,
	vignette_radius:                  f32,
	color_tint_r:                     f32,
	color_tint_g:                     f32,
	color_tint_b:                     f32,
	anti_gamma_black_floor:           f32,
	anti_gamma_noise_strength:        f32,
	anti_gamma_noise_knee:            f32,
	scope_center_x:                   f32,
	scope_center_y:                   f32,
	scope_radius:                     f32,
	scope_softness:                   f32,
	scope_magnification:              f32,
	scope_pad:                        f32,
}

#assert(size_of(PC_Post_Pass) == 120)

// Mirrors Shaders/Includes/PushConstants/PostNVGPC.glsl.
PC_NVG_Autogate :: struct {
	frame_global_context_buffer_addr: u64,
	exposure_state_buffer_addr:       u64,
	src_texture:                      u32,
	dt:                               f32,
	exposure:                         f32,
	_pad:                             u32,
}

#assert(size_of(PC_NVG_Autogate) == 32)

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

// Flags carried in PC_Post_Pass.flags.
POST_FLAG_DEBUG_AO      :: u32(1 << 0)
POST_FLAG_DEBUG_BLOOM   :: u32(1 << 1)
POST_FLAG_AO_ACTIVE     :: u32(1 << 2)
POST_FLAG_BLOOM_ACTIVE  :: u32(1 << 3)
POST_FLAG_FXAA_LOW      :: u32(1 << 4)
POST_FLAG_NVG           :: u32(1 << 5)
POST_FLAG_NVG_HISTORY   :: u32(1 << 6)
POST_FLAG_SCOPE         :: u32(1 << 7)
POST_FLAG_SCOPE_OVERLAY :: u32(1 << 8)
POST_FLAG_NOISE         :: u32(1 << 9)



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
	post_chain_seed_exposure()
	post_chain_build_nvg_autogate_pipeline()
	post_chain_seed_nvg_autogate()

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
	// A partially initialized chain may still own targets / pipelines.
	post_chain_destroy_pipelines()
	post_chain_destroy_targets(false)
	post_chain_destroy_static()
	st^ = {}
}

// Reallocates every extent-bound target; bindless indices transfer to the new
// images, so shader-side indices stay stable across resize.
vulkan_post_chain_recreate :: proc() {
	st := &BF_GPU_STATE.vulkan.post_chain
	if !st.initialized do return

	old_hdr := st.hdr.handle
	old_bloom := st.bloom.handle
	post_chain_destroy_targets(true)
	if !post_chain_create_targets(false) {
		log.error("[BF_GPU/Vulkan] post chain: target recreation failed")
		// Drop stale bindless slots; the chain records without post effects until
		// the next successful recreation.
		if old_hdr != Gpu_Image_Handle(0) do vulkan_descriptor_unbind_texture(old_hdr)
		if old_bloom != Gpu_Image_Handle(0) do vulkan_descriptor_unbind_texture(old_bloom)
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

	// Raw GTAO feeds denoise; composite samples the denoised target. SSAO writes
	// ao directly. Raw target also carries view-space normal (gba).
	ao_raw, ao_raw_ok := post_chain_create_target(.R8G8B8A8_Unorm, ao_extent, {.Color_Attachment, .Sampled})
	if !ao_raw_ok {
		log.warn("[BF_GPU/Vulkan] post chain: GTAO raw target unavailable; GTAO disabled")
	}

	ldr_format := vk_to_image_format(BF_GPU_STATE.vulkan.swapchain.format)
	ldr, ldr_ok := Post_Target{}, false
	if ldr_format != .Undefined {
		ldr, ldr_ok = post_chain_create_target(
			ldr_format,
			Image_Extent_2D{width = extent.width, height = extent.height},
			{.Color_Attachment, .Sampled, .Transfer_Src},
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
			VULKAN_TRADITIONAL_STATE.msaa_samples,
		)
		if ok {
			hdr_msaa = created
		} else {
			log.warn("[BF_GPU/Vulkan] post chain: MSAA colour target unavailable; falling back to single-sample")
		}
	}

	// Optional and DEBUG-only; failure disables the Overdraw view.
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

	thermal_extent := Image_Extent_2D{width = THERMAL_TARGET_WIDTH, height = THERMAL_TARGET_HEIGHT}
	thermal, thermal_ok := post_chain_create_target(
		.R16_Unorm,
		thermal_extent,
		{.Color_Attachment, .Sampled},
	)
	if !thermal_ok {
		log.warn("[BF_GPU/Vulkan] post chain: thermal target unavailable; thermal overlay disabled")
	}
	thermal_depth := Post_Target{}
	if thermal_ok {
		if td, td_ok := post_chain_create_target(
			.D32_Sfloat_S8_Uint,
			thermal_extent,
			{.Depth_Stencil_Attachment},
		); td_ok {
			thermal_depth = td
		} else {
			post_chain_destroy_target(&thermal)
			thermal_ok = false
			log.warn("[BF_GPU/Vulkan] post chain: thermal depth target unavailable; thermal overlay disabled")
		}
	}

	nvg_history := Post_Target{}
	if ldr_ok {
		history, history_ok := post_chain_create_target(
			ldr_format,
			Image_Extent_2D{width = extent.width, height = extent.height},
			{.Color_Attachment, .Sampled, .Transfer_Dst},
		)
		if history_ok {
			nvg_history = history
		} else {
			log.warn("[BF_GPU/Vulkan] post chain: NVG history target unavailable; phosphor decay disabled")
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
			post_chain_destroy_target(&nvg_history)
			post_chain_destroy_target(&thermal_depth)
			post_chain_destroy_target(&thermal)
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
	st.thermal = thermal
	st.thermal_depth = thermal_depth
	st.nvg_history = nvg_history
	st.nvg_history_ready = false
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
			post_chain_destroy_target(&nvg_history)
			post_chain_destroy_target(&thermal_depth)
			post_chain_destroy_target(&thermal)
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

	// NVG noise texture: static, created once and kept across resizes. Linear
	// filtering lets the shader sample warped/fractional cells as soft blobs;
	// integer cell samples still land on texel centres.
	if st.nvg_noise.image == {} {
		if noise, noise_ok := post_chain_create_nvg_noise_target(); noise_ok {
			if st.noise_sampler == GPU_SAMPLER_INVALID || st.noise_sampler == Gpu_Sampler_Handle(0) {
				noise_desc := sampler_description_default()
				noise_desc.min_filter = .Linear
				noise_desc.mag_filter = .Linear
				noise_desc.mipmap_mode = .Nearest
				noise_desc.address_u = .Repeat
				noise_desc.address_v = .Repeat
				noise_desc.address_w = .Repeat
				noise_desc.max_lod = 0.0
				noise_sampler := vulkan_backend_create_sampler(noise_desc)
				if noise_sampler != GPU_SAMPLER_INVALID {
					if vk_noise_sampler, ok := VULKAN_SAMPLER_MAP[noise_sampler]; ok {
						_ = vulkan_descriptor_bind_sampler(noise_sampler, vk_noise_sampler)
					}
					st.noise_sampler = noise_sampler
				} else {
					log.warn("[BF_GPU/Vulkan] post chain: NVG noise sampler unavailable; hash grain fallback")
				}
			}
			if st.noise_sampler == GPU_SAMPLER_INVALID || st.noise_sampler == Gpu_Sampler_Handle(0) {
				post_chain_destroy_target(&noise)
			} else {
				st.nvg_noise = noise
			}
		} else {
			log.warn("[BF_GPU/Vulkan] post chain: NVG noise texture unavailable; hash grain fallback")
		}
	}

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

// Tileable 256x256 white uniform noise, four independent channels. Large
// enough that tiling is invisible at grain scale, and white so it reads as
// random scintillation instead of a structured blue-noise pattern. The shader
// sums the four channels into a Gaussian grain value and reuses individual
// channels for photon-event selection and brightness.
@(private)
post_chain_build_nvg_noise_image :: proc(data: []u8) {
	TOTAL :: NVG_NOISE_PIXELS
	seeds := [4]u32{0x9E3779B9, 0x85EBCA6B, 0xC2B2AE35, 0x27D4EB2F}
	xorshift :: proc(s: ^u32) -> u32 {
		v := s^
		v ~= v << 13
		v ~= v >> 17
		v ~= v << 5
		s^ = v
		return v
	}
	for c in 0 ..< 4 {
		seed := seeds[c]
		for i in 0 ..< TOTAL {
			data[i * 4 + c] = u8(xorshift(&seed) >> 24)
		}
	}
}

@(private)
post_chain_create_nvg_noise_target :: proc() -> (Post_Target, bool) {
	data := make([]u8, NVG_NOISE_PIXELS * 4)
	defer delete(data)
	post_chain_build_nvg_noise_image(data)
	target, ok := post_chain_create_target(
		.R8G8B8A8_Unorm,
		Image_Extent_2D{width = NVG_NOISE_SIZE, height = NVG_NOISE_SIZE},
		{.Sampled, .Transfer_Dst},
	)
	if !ok do return {}, false
	if !vulkan_backend_upload_image(target.handle, raw_data(data), u64(len(data)), 1) {
		post_chain_destroy_target(&target)
		return {}, false
	}
	target.layout = .SHADER_READ_ONLY_OPTIMAL
	return target, true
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
	post_chain_destroy_target(&st.nvg_history)
	post_chain_destroy_target(&st.thermal_depth)
	post_chain_destroy_target(&st.thermal)
	// Fixed-size static texture: keep it across extent-driven recreations.
	if !keep_bindless do post_chain_destroy_target(&st.nvg_noise)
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
		if st.noise_sampler != GPU_SAMPLER_INVALID && st.noise_sampler != Gpu_Sampler_Handle(0) {
			vulkan_backend_destroy_sampler(st.noise_sampler)
		}
		st.post_sampler = GPU_SAMPLER_INVALID
		st.post_depth_sampler = GPU_SAMPLER_INVALID
		st.noise_sampler = GPU_SAMPLER_INVALID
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
		{type = .COMBINED_IMAGE_SAMPLER, descriptorCount = u32(POST_STATIC_SET_COUNT * POST_STATIC_BINDING_COUNT * 2)},
	}
	pool_info := vk.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		maxSets       = POST_STATIC_SET_COUNT * 2,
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
	if vk.AllocateDescriptorSets(BF_GPU_STATE.vulkan.device, &alloc_info, &st.scope_sets[0]) != .SUCCESS {
		log.error("[BF_GPU/Vulkan] post static: scope set allocation failed")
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
	st.scope_sets = {}
	st.set_cache_valid = {}
	st.scope_set_cache_valid = {}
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
	if ao_view == {} do ao_view = st.hdr.view
	// Binding 6 is raw GTAO only when GTAO is effective (AO debug view promotes
	// Off to GTAO); SSAO writes the denoised target directly.
	effective_gtao := BF_GPU_STATE.module.settings.post.ao_mode == .GTAO
	when ODIN_DEBUG {
		if BF_GPU_STATE.module.debug.view == .AmbientOcclusion &&
		   BF_GPU_STATE.module.settings.post.ao_mode == .Off {
			effective_gtao = true
		}
	}
	ao_raw_view := st.ao_raw.view
	if ao_raw_view == {} || !effective_gtao {
		ao_raw_view = ao_view
	}
	ldr_view := st.ldr.view
	if ldr_view == {} do ldr_view = st.hdr.view

	// Bindings stay valid when a resource is absent; fallbacks point at HDR.
	hiz_view := st.hdr.view
	hiz_sampler := sampler
	hiz_layout := vk.ImageLayout.SHADER_READ_ONLY_OPTIMAL
	// Bind this slot's pyramid so the debug view matches what culling samples.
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
	// Composite declares sampler2DArray, so a 2D fallback violates
	// VUID-vkCmdDraw-viewType-07752.
	if view, shadow_s, ok := vulkan_shadow_static(); ok {
		shadow_view = view
		shadow_sampler = shadow_s
	}
	overdraw_view := st.overdraw.view
	if overdraw_view == {} do overdraw_view = st.hdr.view
	thermal_view := st.thermal.view
	if thermal_view == {} do thermal_view = st.hdr.view
	noise_view := st.nvg_noise.view
	noise_sampler: vk.Sampler = sampler
	if noise_view == {} {
		noise_view = st.hdr.view
	} else if s, ok := VULKAN_SAMPLER_MAP[st.noise_sampler]; ok {
		noise_sampler = s
	}
	history_view := st.nvg_history.view
	if history_view == {} do history_view = st.hdr.view
	scope_view := scope_view_display_view()
	if scope_view == {} do scope_view = st.hdr.view

	infos := [POST_STATIC_BINDING_COUNT]vk.DescriptorImageInfo {
		{sampler = sampler, imageView = st.hdr.view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = st.bloom.view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = env_sampler, imageView = env_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		// Geometry pass leaves depth in DEPTH_STENCIL_READ_ONLY_OPTIMAL.
		{sampler = depth_sampler, imageView = depth_view, imageLayout = .DEPTH_STENCIL_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = ao_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = ldr_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		// Raw GTAO for AO debug split; SSAO binds the denoised target.
		{sampler = sampler, imageView = ao_raw_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = hiz_sampler, imageView = hiz_view, imageLayout = hiz_layout},
		{sampler = shadow_sampler, imageView = shadow_view, imageLayout = shadow_layout},
		{sampler = sampler, imageView = overdraw_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = thermal_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = history_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = sampler, imageView = scope_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
		{sampler = noise_sampler, imageView = noise_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL},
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

	if st.scope_sets[slot] != {} {
		scope_infos := infos
		if view, depth, _, ok := scope_view_source_views(); ok {
			scope_infos[0] = {sampler = sampler, imageView = view, imageLayout = .SHADER_READ_ONLY_OPTIMAL}
			scope_infos[3] = {sampler = depth_sampler, imageView = depth, imageLayout = .DEPTH_STENCIL_READ_ONLY_OPTIMAL}
		}
		if thermal_view := scope_view_thermal_view(); thermal_view != {} {
			scope_infos[10] = {sampler = sampler, imageView = thermal_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL}
		}
		if history_view := scope_view_history_view(); history_view != {} {
			scope_infos[11] = {sampler = sampler, imageView = history_view, imageLayout = .SHADER_READ_ONLY_OPTIMAL}
		}
		if !st.scope_set_cache_valid[slot] {
			for i in 0 ..< POST_STATIC_BINDING_COUNT {
				writes[i] = vk.WriteDescriptorSet {
					sType           = .WRITE_DESCRIPTOR_SET,
					dstSet          = st.scope_sets[slot],
					dstBinding      = u32(i),
					descriptorCount = 1,
					descriptorType  = .COMBINED_IMAGE_SAMPLER,
					pImageInfo      = &scope_infos[i],
				}
			}
			vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, u32(POST_STATIC_BINDING_COUNT), &writes[0], 0, nil)
			st.scope_set_cache[slot] = scope_infos
			st.scope_set_cache_valid[slot] = true
		} else {
			n := 0
			for i in 0 ..< POST_STATIC_BINDING_COUNT {
				if st.scope_set_cache[slot][i] != scope_infos[i] {
					writes[n] = vk.WriteDescriptorSet {
						sType           = .WRITE_DESCRIPTOR_SET,
						dstSet          = st.scope_sets[slot],
						dstBinding      = u32(i),
						descriptorCount = 1,
						descriptorType  = .COMBINED_IMAGE_SAMPLER,
						pImageInfo      = &scope_infos[i],
					}
					st.scope_set_cache[slot][i] = scope_infos[i]
					n += 1
				}
			}
			if n > 0 {
				vk.UpdateDescriptorSets(BF_GPU_STATE.vulkan.device, u32(n), &writes[0], 0, nil)
			}
		}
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

	// GTAO carries its own smaller push-constant block.
	gtao_common := common
	gtao_common.push_constant_size = u32(size_of(PC_GTAO))
	gtao_desc := gtao_common
	gtao_desc.name = "BF_GPU.Post.GTAO"
	gtao_desc.fragment_shader = shaders[5]
	// Horizon pass writes AO in .r and view normal in .gba (RGBA8); denoise
	// writes AO into the R8 composite target.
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

	// Scope-resolve composite specialization (optional; falls back to the main
	// composite pipeline on failure).
	scope_shader := vulkan_backend_compile_shader_impl_defines(
		cstring_source("Passes/Post/Composite.frag"),
		cstring_source("fragment"),
		cstring_source("BF_COMPOSITE_SCOPE"),
	)
	if scope_shader != nil {
		scope_desc := composite_desc
		scope_desc.name = "BF_GPU.Post.CompositeScope"
		scope_desc.fragment_shader = scope_shader
		scope_pipeline := vulkan_create_graphics_pipeline(&scope_desc)
		if scope_pipeline != nil {
			st.pipeline_composite_scope = scope_pipeline
			st.post_composite_scope_shader = scope_shader
		} else {
			vulkan_backend_destroy_shader_impl(scope_shader)
			log.warn("[BF_GPU/Vulkan] post chain: scope composite variant unavailable; using main composite")
		}
	}

	// Sample HDR through the bindless set, so they need the full layout triple.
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
	st := &BF_GPU_STATE.vulkan.post_chain
	for p in ([]rawptr{
		st.pipeline_sky, st.pipeline_bloom, st.pipeline_composite, st.pipeline_composite_scope,
		st.pipeline_ssao, st.pipeline_gtao, st.pipeline_gtao_denoise, st.pipeline_fxaa,
		st.pipeline_exposure_histogram, st.pipeline_exposure_adapt, st.pipeline_nvg_autogate,
	}) {
		if p != nil do vulkan_backend_destroy_pipeline_impl(p)
	}
	for s in ([]rawptr{
		st.post_vertex_shader, st.post_sky_shader, st.post_bloom_shader,
		st.post_composite_shader, st.post_composite_scope_shader, st.post_ssao_shader,
		st.post_gtao_shader, st.post_gtao_denoise_shader, st.post_fxaa_shader,
		st.post_exposure_histogram_shader, st.post_exposure_adapt_shader,
		st.post_nvg_autogate_shader,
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
		// Target recreation failed; keep the swapchain presentable.
		vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
		vulkan_transition_swapchain_to_present(cmd, image_index)
		return true
	}

	settings := post_settings_sanitize(BF_GPU_STATE.module.settings.post)
	frame_addr := frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr
	dt := frame_ctx.frame_ctx.effect_dt
	if !(dt > 0.0) do dt = 1.0 / 60.0

	if render_probe_skip_post() {
		// Keep the swapchain presentable when skipped for profiling.
		vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
		vulkan_transition_swapchain_to_present(cmd, image_index)
		return true
	}

	exposure_state_addr: u64
	if settings.exposure_mode == .Auto {
		exposure_state_addr = post_chain_record_exposure(cmd, frame_ctx, settings)
		if exposure_state_addr != 0 {
			// Make the freshly adapted exposure visible to the autogate compute.
			post_chain_compute_barrier(cmd)
		}
	}
	// The tube state machine runs while NVG is active and for a short window
	// after it turns off so eye adaptation / afterimage decay to zero. Once it
	// has fully decayed (and flushed), the dispatch is skipped.
	post_chain_seed_nvg_autogate()
	if st.pipeline_nvg_autogate != nil {
		nvg_active := settings.nvg_overlay || scope_view_nvg_active()
		run_gate := true
		gate_dt := dt
		if nvg_active {
			st.nvg_gate_idle_time = 0.0
			st.nvg_gate_flushed = false
		} else {
			st.nvg_gate_idle_time += dt
			// Keep running until the exponential eye/afterimage release has
			// essentially settled; a shorter cutoff would snap the surrounding
			// view back when the flush step runs.
			idle_limit := max(f32(5.0), max(settings.nvg_eye_adapt_seconds, 0.1) * 30.0)
			if st.nvg_gate_idle_time > idle_limit {
				if st.nvg_gate_flushed {
					run_gate = false
				} else {
					// One long step forces adaptation/afterimage to zero and reseats
					// the gate before going fully idle.
					gate_dt = 100.0
					st.nvg_gate_flushed = true
				}
			}
		}
		if run_gate {
			fallback_exposure := post_chain_resolved_exposure(settings, exposure_state_addr)
			_ = post_chain_record_nvg_autogate(cmd, frame_ctx, gate_dt, exposure_state_addr, fallback_exposure)
		}
	}

	debug_flags := post_chain_debug_flags()
	// Geometry debug views replace the shaded image; skip AO / bloom.
	debug_raw := debug_view_raw_geometry()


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


	bloom_available := !debug_raw && (settings.bloom || (debug_flags & POST_FLAG_DEBUG_BLOOM) != 0) &&
	                   st.bloom.image != {} && st.pipeline_bloom != nil
	if bloom_available {
		post_chain_transition_color(cmd, st.bloom.image, st.bloom.layout, .COLOR_ATTACHMENT_OPTIMAL)
		st.bloom.layout = .COLOR_ATTACHMENT_OPTIMAL

		bloom_pipeline, bloom_layout := vulkan_pipeline_vk(st.pipeline_bloom)
		slot := int(BF_GPU_STATE.vulkan.frame_index)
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

	// Composite samples AO and bloom bindings unconditionally (branches on
	// flags), so reach a sampled layout on first frame / after resize even if off.
	if st.ao.image != {} && st.ao.layout == .UNDEFINED {
		// UNDEFINED -> read-only is a discarding transition; route through the
		// attachment layout so the barrier is unambiguous.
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
	// Overdraw is bound unconditionally at binding 9, so it must reach the
	// sampled layout even when not selected.
	if st.overdraw.image != {} && st.overdraw.layout == .UNDEFINED {
		post_chain_transition_color(cmd, st.overdraw.image, .UNDEFINED, .COLOR_ATTACHMENT_OPTIMAL)
		post_chain_transition_color(cmd, st.overdraw.image, .COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
		st.overdraw.layout = .SHADER_READ_ONLY_OPTIMAL
	}
	if st.thermal.image != {} && st.thermal.layout == .UNDEFINED {
		post_chain_transition_color(cmd, st.thermal.image, .UNDEFINED, .COLOR_ATTACHMENT_OPTIMAL)
		post_chain_transition_color(cmd, st.thermal.image, .COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
		st.thermal.layout = .SHADER_READ_ONLY_OPTIMAL
	}
	if st.nvg_history.image != {} && st.nvg_history.layout == .UNDEFINED {
		post_chain_transition_color(cmd, st.nvg_history.image, .UNDEFINED, .COLOR_ATTACHMENT_OPTIMAL)
		post_chain_transition_color(cmd, st.nvg_history.image, .COLOR_ATTACHMENT_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
		st.nvg_history.layout = .SHADER_READ_ONLY_OPTIMAL
	}

	// Every spatial AA path resolves from LDR; scaled render without AA reuses
	// LDR + a hardware blit.
	fxaa_active := settings.aa == .Fxaa && st.ldr.image != {} && st.pipeline_fxaa != nil
	smaa_active := (settings.aa == .Smaa || settings.aa == .SmaaDepth) && st.ldr.image != {} && vulkan_smaa_ready()
	cmaa2_active := settings.aa == .Cmaa2 && st.ldr.image != {} && vulkan_cmaa2_ready()
	aa_active := fxaa_active || smaa_active || cmaa2_active
	scaled := st.render_extent.width != BF_GPU_STATE.vulkan.swapchain.extent.width ||
	          st.render_extent.height != BF_GPU_STATE.vulkan.swapchain.extent.height
	history_active := settings.nvg_overlay &&
	                  (settings.nvg_decay_ms > 0.0 || settings.nvg_decay_slow_ms > 0.0) &&
	                  st.nvg_history.image != {} && st.ldr.image != {}
	use_ldr := (scaled || aa_active || history_active) && st.ldr.image != {}

	composite_view: vk.ImageView
	composite_extent: vk.Extent2D
	if use_ldr {
		composite_view = st.ldr.view
		composite_extent = st.render_extent
		post_chain_transition_ldr(cmd, st.ldr.layout, .COLOR_ATTACHMENT_OPTIMAL)
		st.ldr.layout = .COLOR_ATTACHMENT_OPTIMAL
	} else {
		vulkan_transition_swapchain_to_color_attachment(cmd, image_index)
		composite_view = BF_GPU_STATE.vulkan.swapchain.image_views[image_index]
		composite_extent = BF_GPU_STATE.vulkan.swapchain.extent
	}

	exposure := post_chain_resolved_exposure(settings, exposure_state_addr)
	flags := debug_flags
	if ao_active do flags |= POST_FLAG_AO_ACTIVE
	if bloom_available do flags |= POST_FLAG_BLOOM_ACTIVE
	if settings.nvg_overlay do flags |= POST_FLAG_NVG
	if history_active && st.nvg_history_ready do flags |= POST_FLAG_NVG_HISTORY
	if st.nvg_noise.image != {} do flags |= POST_FLAG_NOISE
	if scope_view_overlay_active() do flags |= POST_FLAG_SCOPE_OVERLAY
	scope_cx, scope_cy, scope_radius, scope_softness := scope_view_overlay_lens()
	diag_record_post_state(settings, settings.exposure_mode == .Auto ? 0.0 : exposure)

	composite_pipeline, composite_layout := vulkan_pipeline_vk(st.pipeline_composite)
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	// Post effects that size themselves in physical display pixels (NVG grain/PSF)
	// convert through this target-to-display pixel ratio.
	display_px_per_target_px := f32(max(BF_GPU_STATE.vulkan.swapchain.extent.height, 1)) /
		f32(max(composite_extent.height, 1))
	post_chain_begin_rendering(cmd, composite_view, .COLOR_ATTACHMENT_OPTIMAL, composite_extent, {0, 0, 0, 0})
	vk.CmdBindPipeline(cmd, .GRAPHICS, composite_pipeline)
	post_chain_set_viewport(cmd, composite_extent)
	post_chain_draw_fullscreen(cmd, composite_layout, st.post_sets[slot], PC_Post_Pass {
		frame_global_context_buffer_addr = frame_addr,
		exposure_state_buffer_addr       = exposure_state_addr,
		param                            = bloom_available ? settings.bloom_strength : 0.0,
		param2                           = display_px_per_target_px,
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
		anti_gamma_black_floor           = settings.anti_gamma_black_floor,
		anti_gamma_noise_strength        = settings.anti_gamma_noise_strength,
		anti_gamma_noise_knee            = settings.anti_gamma_noise_knee,
		scope_center_x                   = scope_cx,
		scope_center_y                   = scope_cy,
		scope_radius                     = scope_radius,
		scope_softness                   = scope_softness,
		scope_magnification              = 1.0,
		// 1.0 means the target is sampled 1:1 with displayed screen pixels.
		scope_pad                        = 1.0,
	})
	vk.CmdEndRendering(cmd)

	if history_active {
		post_chain_capture_nvg_history(cmd)
		st.nvg_history_ready = true
	} else {
		st.nvg_history_ready = false
	}

	// Fold retained UI into this pass when composite wrote swapchain directly.
	// Skipped when the meshlet pass runs: it re-targets swapchain after post.
	if !use_ldr && !vulkan_meshlet_initialized() && gpu_ui_frame_drawable() && vulkan_ui_draw(cmd, image_index) {
		UI_RENDER.ui_consumed = true
	}

	if aa_active {
		post_chain_transition_ldr(cmd, st.ldr.layout, .SHADER_READ_ONLY_OPTIMAL)
		st.ldr.layout = .SHADER_READ_ONLY_OPTIMAL
		if smaa_active {
			if vulkan_smaa_record(cmd, image_index, frame_addr, settings.aa == .SmaaDepth) do return true
			// SMAA bailed before writing swapchain; still present a valid layout.
			// `to_present` assumes COLOR_ATTACHMENT.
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
	vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)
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
	if BF_GPU_STATE.vulkan.profile.discrete do return slices
	return min(slices, GTAO_LOW_TIER_SLICES)
}

@(private)
gtao_effective_steps :: proc(steps: u32) -> u32 {
	if BF_GPU_STATE.vulkan.profile.discrete do return steps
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
	// Layout declares push range for every bound stage; fullscreen vertex shader
	// ignores these bytes, but stageFlags must cover VERTEX|FRAGMENT.
	vk.CmdPushConstants(
		cmd, layout, {.VERTEX, .FRAGMENT}, 0,
		u32(size_of(PC_GTAO)), transmute([^]u8)&pc_copy,
	)
	vk.CmdDraw(cmd, 3, 1, 0, 0)
}

@(private)
post_chain_record_fxaa :: proc(cmd: vk.CommandBuffer, image_index: u32, frame_addr: u64) -> bool {
	st := &BF_GPU_STATE.vulkan.post_chain
	pipeline, layout := vulkan_pipeline_vk(st.pipeline_fxaa)
	slot := int(BF_GPU_STATE.vulkan.frame_index)
	swap_extent := BF_GPU_STATE.vulkan.swapchain.extent
	clip := scene_clip_rect(swap_extent)
	post_chain_begin_rendering_rect(cmd, BF_GPU_STATE.vulkan.swapchain.image_views[image_index], .COLOR_ATTACHMENT_OPTIMAL, clip, {0, 0, 0, 0})
	vk.CmdBindPipeline(cmd, .GRAPHICS, pipeline)
	post_chain_set_viewport_rect(cmd, clip)
	post_chain_draw_fullscreen(cmd, layout, st.post_sets[slot], PC_Post_Pass {
		frame_global_context_buffer_addr = frame_addr,
		param  = 1.0 / f32(max(st.render_extent.width, 1)),
		param2 = 1.0 / f32(max(st.render_extent.height, 1)),
		// Integrated GPUs use the shorter FXAA edge search.
		flags  = BF_GPU_STATE.vulkan.profile.discrete ? 0 : POST_FLAG_FXAA_LOW,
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

	dt := frame_ctx.frame_ctx.effect_dt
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

@(private)
post_chain_build_nvg_autogate_pipeline :: proc() {
	st := &BF_GPU_STATE.vulkan.post_chain
	if st.pipeline_nvg_autogate != nil do return
	shader := vulkan_backend_compile_shader_impl(
		cstring_source("Passes/Post/NVG_Autogate.comp"),
		cstring_source("compute"),
	)
	if shader == nil {
		log.warn("[BF_GPU/Vulkan] post chain: NVG autogate shader unavailable; duty cycle stays 1")
		return
	}
	desc := Compute_Pipeline_Description {
		name                   = "BF_GPU.Post.NVGAutogate",
		compute_shader         = shader,
		push_constant_size     = u32(size_of(PC_NVG_Autogate)),
		descriptor_set_layouts = vulkan_descriptor_pipeline_layouts(),
	}
	pipeline := vulkan_create_compute_pipeline(&desc)
	if pipeline == nil {
		vulkan_backend_destroy_shader_impl(shader)
		log.warn("[BF_GPU/Vulkan] post chain: NVG autogate pipeline unavailable; duty cycle stays 1")
		return
	}
	st.post_nvg_autogate_shader = shader
	st.pipeline_nvg_autogate = pipeline
}

@(private)
post_chain_nvg_state_buffer :: proc() -> (state: Gpu_Buffer_Entry, ok: bool) {
	fc := &BF_GPU_STATE.module.frame_ctx
	state = fc.buffers[Gpu_Buffer_Kind.NVG_Autogate_State]
	ok = state.handle != Gpu_Buffer_Handle(0) && state.device_addr != 0
	return
}

@(private)
post_chain_seed_nvg_autogate :: proc() {
	st := &BF_GPU_STATE.vulkan.post_chain
	if st.nvg_autogate_seeded do return
	state, ok := post_chain_nvg_state_buffer()
	if !ok do return
	if BF_GPU_STATE.module.backend == nil || BF_GPU_STATE.module.backend.upload_buffer_immediate == nil do return
	initial := Gpu_NVG_Autogate_State {
		duty_cycle        = 1.0,
		average_luminance = 0.0,
		target_duty_cycle = 1.0,
	}
	st.nvg_autogate_seeded = BF_GPU_STATE.module.backend.upload_buffer_immediate(
		state.handle, &initial, u64(size_of(Gpu_NVG_Autogate_State)))
}

// Updates the uniform tube duty cycle from the spatially averaged HDR luminance.
@(private)
post_chain_record_nvg_autogate :: proc(
	cmd: vk.CommandBuffer,
	frame_ctx: ^Frame_Context_State,
	dt: f32 = 1.0 / 60.0,
	exposure_state_addr: u64 = 0,
	exposure_fallback: f32 = 1.0,
) -> bool {
	st := &BF_GPU_STATE.vulkan.post_chain
	if st.pipeline_nvg_autogate == nil do return false
	pipeline, layout := vulkan_pipeline_vk(st.pipeline_nvg_autogate)
	if pipeline == {} || layout == {} do return false
	_, ok := post_chain_nvg_state_buffer()
	if !ok do return false
	fid := int(BF_GPU_STATE.vulkan.frame_index)
	if fid < 0 || fid >= MAX_FRAMES_IN_FLIGHT do return false
	if vulkan_descriptor_backend() == .Set {
		persistent := vulkan_descriptor_sets_get().persistent[fid]
		if persistent == {} do return false
	}
	src_texture := vulkan_descriptor_bindless_index(st.hdr.handle)
	if scope_view_nvg_active() {
		if idx, idx_ok := scope_view_hdr_bindless(); idx_ok {
			src_texture = idx
		}
	}
	pc := PC_NVG_Autogate {
		frame_global_context_buffer_addr = frame_ctx.buffers[Gpu_Buffer_Kind.Frame_Global_Context].device_addr,
		exposure_state_buffer_addr       = exposure_state_addr,
		src_texture                      = src_texture,
		dt                               = dt,
		exposure                         = exposure_fallback,
	}
	vk.CmdBindPipeline(cmd, .COMPUTE, pipeline)
	vulkan_descriptor_bind_sets(cmd, .COMPUTE, layout, 1, 1, fid)
	vk.CmdPushConstants(cmd, layout, {.COMPUTE}, 0, u32(size_of(PC_NVG_Autogate)), transmute([^]u8)&pc)
	vk.CmdDispatch(cmd, 1, 1, 1)
	frame_recorder_compute_to_graphics_barrier(cmd)
	return true
}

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


// Copies this frame's final LDR image (including the NVG persistence scalar
// in alpha) into the NVG history target before the next frame samples it.
@(private)
post_chain_capture_nvg_history :: proc(cmd: vk.CommandBuffer) {
	st := &BF_GPU_STATE.vulkan.post_chain
	if st.ldr.image == {} || st.nvg_history.image == {} do return

	post_chain_transition_ldr(cmd, st.ldr.layout, .TRANSFER_SRC_OPTIMAL)
	st.ldr.layout = .TRANSFER_SRC_OPTIMAL

	src_stage: vk.PipelineStageFlags2 = {.FRAGMENT_SHADER, .COMPUTE_SHADER}
	src_access: vk.AccessFlags2 = {.SHADER_READ}
	if st.nvg_history.layout == .UNDEFINED {
		src_stage = {.TOP_OF_PIPE}
		src_access = {}
	}
	vulkan_image_barrier(
		cmd,
		st.nvg_history.image,
		src_stage,
		src_access,
		{.BLIT, .TRANSFER},
		{.TRANSFER_WRITE},
		st.nvg_history.layout,
		.TRANSFER_DST_OPTIMAL,
	)
	st.nvg_history.layout = .TRANSFER_DST_OPTIMAL

	region := vk.ImageBlit {
		srcSubresource = vk.ImageSubresourceLayers {
			aspectMask     = {.COLOR},
			mipLevel       = 0,
			baseArrayLayer = 0,
			layerCount     = 1,
		},
		srcOffsets = {
			vk.Offset3D{0, 0, 0},
			vk.Offset3D{i32(st.render_extent.width), i32(st.render_extent.height), 1},
		},
		dstSubresource = vk.ImageSubresourceLayers {
			aspectMask     = {.COLOR},
			mipLevel       = 0,
			baseArrayLayer = 0,
			layerCount     = 1,
		},
		dstOffsets = {
			vk.Offset3D{0, 0, 0},
			vk.Offset3D{i32(st.render_extent.width), i32(st.render_extent.height), 1},
		},
	}
	vk.CmdBlitImage(
		cmd,
		st.ldr.image,
		.TRANSFER_SRC_OPTIMAL,
		st.nvg_history.image,
		.TRANSFER_DST_OPTIMAL,
		1,
		&region,
		.NEAREST,
	)

	vulkan_image_barrier(
		cmd,
		st.nvg_history.image,
		{.BLIT, .TRANSFER},
		{.TRANSFER_WRITE},
		{.FRAGMENT_SHADER, .COMPUTE_SHADER},
		{.SHADER_READ},
		.TRANSFER_DST_OPTIMAL,
		.SHADER_READ_ONLY_OPTIMAL,
	)
	st.nvg_history.layout = .SHADER_READ_ONLY_OPTIMAL

	post_chain_transition_ldr(cmd, .TRANSFER_SRC_OPTIMAL, .SHADER_READ_ONLY_OPTIMAL)
	st.ldr.layout = .SHADER_READ_ONLY_OPTIMAL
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
	if BF_GPU_STATE.vulkan.post_chain.thermal.image != {} {
		render_declare_image(
			&pass,
			BF_GPU_STATE.vulkan.post_chain.thermal.image,
			{.COLOR},
			.SHADER_READ_ONLY_OPTIMAL,
			{.FRAGMENT_SHADER},
			{.SHADER_READ},
			false,
		)
	}
	if BF_GPU_STATE.vulkan.post_chain.nvg_history.image != {} {
		render_declare_image(
			&pass,
			BF_GPU_STATE.vulkan.post_chain.nvg_history.image,
			{.COLOR},
			.SHADER_READ_ONLY_OPTIMAL,
			{.FRAGMENT_SHADER, .BLIT},
			{.SHADER_READ, .TRANSFER_WRITE},
			true,
		)
	}
	if BF_GPU_STATE.vulkan.post_chain.ldr.image != {} {
		render_declare_image(
			&pass,
			BF_GPU_STATE.vulkan.post_chain.ldr.image,
			{.COLOR},
			.COLOR_ATTACHMENT_OPTIMAL,
			{.COLOR_ATTACHMENT_OUTPUT, .FRAGMENT_SHADER, .BLIT},
			{.COLOR_ATTACHMENT_WRITE, .SHADER_READ, .TRANSFER_READ},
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
	render_declare_buffer(&pass, ctx, .NVG_Autogate_State, true, {.COMPUTE_SHADER}, {.SHADER_WRITE})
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
