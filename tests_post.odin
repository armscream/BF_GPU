// BF_GPU/tests_post.odin
//
// CPU-only post-chain tests: the exposure mapping and settings sanitisation
// are pure functions that the composite and the service mirror must agree on.

package BF_GPU

import "core:testing"
import "core:math"
import "../../Core"

@(test)
post_exposure_from_ev100_matches_iso_mapping :: proc(t: ^testing.T) {
	// exposure = 1 / (1.2 * 2^EV100); at EV100 2 this is ~0.2083.
	exposure := post_exposure_from_ev100(2.0)
	testing.expectf(t, math.abs(exposure - 0.208333) < 1e-4, "exposure = %v", exposure)

	// Each stop halves the exposure.
	darker := post_exposure_from_ev100(3.0)
	testing.expectf(t, math.abs(darker * 2.0 - exposure) < 1e-6, "one stop: %v vs %v", darker, exposure)
}

@(test)
post_settings_sanitize_clamps_and_defaults :: proc(t: ^testing.T) {
	settings := Post_Settings {
		exposure_mode  = Exposure_Mode(9),
		exposure_ev    = 1000.0,
		tonemap        = Tonemap_Mode(9),
		bloom          = true,
		bloom_strength = -3.0,
		ao_mode        = .GTAO,
		ao_radius      = -1.0,
		ao_intensity   = -1.0,
		ao_power       = -1.0,
		gtao_slices    = 0,
		gtao_steps     = 99,
		aa             = Anti_Aliasing_Mode(9),
	}
	out := post_settings_sanitize(settings)
	testing.expect_value(t, out.exposure_mode, .Environment)
	testing.expect_value(t, out.tonemap, .Aces)
	testing.expect_value(t, out.aa, .Off)
	testing.expect_value(t, out.exposure_ev, DEFAULT_EXPOSURE_EV100)
	testing.expect_value(t, out.bloom_strength, BLOOM_STRENGTH_DEFAULT)
	testing.expect_value(t, out.ao_mode, .GTAO)
	testing.expect_value(t, out.ao_radius, AO_RADIUS_DEFAULT)
	testing.expect_value(t, out.ao_intensity, AO_INTENSITY_DEFAULT)
	testing.expect_value(t, out.ao_power, AO_POWER_DEFAULT)
	testing.expect_value(t, out.gtao_slices, GTAO_SLICES_DEFAULT)
	testing.expect_value(t, out.gtao_steps, 12)
}

@(test)
post_settings_cmaa2_is_single_sample_and_survives_sanitize :: proc(t: ^testing.T) {
	testing.expect_value(t, anti_aliasing_samples(.Cmaa2), u32(1))
	out := post_settings_sanitize(Post_Settings{aa = .Cmaa2})
	testing.expect_value(t, out.aa, .Cmaa2)
}

@(test)
post_settings_smaa_depth_is_single_sample_and_survives_sanitize :: proc(t: ^testing.T) {
	// The silhouette preset is a spatial post pass, so it shares the
	// single-sample geometry pipeline with plain SMAA.
	testing.expect_value(t, anti_aliasing_samples(.SmaaDepth), u32(1))
	out := post_settings_sanitize(Post_Settings{aa = .SmaaDepth})
	testing.expect_value(t, out.aa, .SmaaDepth)
}

@(test)
cmaa2_candidate_capacity_covers_odd_extents :: proc(t: ^testing.T) {
	testing.expect_value(t, cmaa2_candidate_capacity(800, 600), u32(800 * 600))

	odd := cmaa2_candidate_capacity(801, 601)
	blocks := u32(((801 + 1) / 2) * ((601 + 1) / 2))
	testing.expect(t, odd >= blocks * 4)
	testing.expect(t, odd > u32(801 * 601))

	testing.expect_value(t, cmaa2_candidate_capacity(0, 10), u32(1))
}

@(test)
post_settings_ao_defaults_and_clamps :: proc(t: ^testing.T) {
	def := post_settings_default()
	testing.expect_value(t, def.ao_mode, .GTAO)
	testing.expect_value(t, def.ao_radius, AO_RADIUS_DEFAULT)
	testing.expect_value(t, def.ao_intensity, AO_INTENSITY_DEFAULT)
	testing.expect_value(t, def.ao_power, AO_POWER_DEFAULT)
	testing.expect_value(t, def.gtao_slices, GTAO_SLICES_DEFAULT)
	testing.expect_value(t, def.gtao_steps, GTAO_STEPS_DEFAULT)

	// Every AO knob has a hard range so a hand-edited project.toml cannot
	// overflow the shader's loop bounds or produce a non-finite image.
	out := post_settings_sanitize(Post_Settings {
		ao_radius    = 1000.0,
		ao_intensity = 100.0,
		ao_power     = 100.0,
		gtao_slices  = 100,
		gtao_steps   = 0,
	})
	testing.expect_value(t, out.ao_radius, f32(50.0))
	testing.expect_value(t, out.ao_intensity, f32(4.0))
	testing.expect_value(t, out.ao_power, f32(4.0))
	testing.expect_value(t, out.gtao_slices, u32(8))
	testing.expect_value(t, out.gtao_steps, GTAO_STEPS_DEFAULT)
}

@(test)
post_settings_round_trip_through_core_mirror :: proc(t: ^testing.T) {
	settings := post_settings_default()
	settings.exposure_mode = .Manual
	settings.exposure_ev = 7.5
	settings.tonemap = .Reinhard
	settings.bloom = false
	settings.bloom_strength = 1.25
	settings.ao_mode = .GTAO
	settings.ao_radius = 2.5
	settings.ao_intensity = 1.5
	settings.ao_power = 1.2
	settings.gtao_slices = 6
	settings.gtao_steps = 9
	settings.aa = .Fxaa
	settings.fog_density = 0.004
	settings.fog_falloff = 0.03
	settings.fog_base_height = -2.0
	settings.fog_start = 12.0
	settings.fog_max_distance = 800.0
	settings.fog_color = {0.5, 0.6, 0.9}
	settings.fog_sun_scatter = 2.0
	settings.fog_anisotropy = 0.4
	settings.color_saturation = 1.35
	settings.color_contrast = 1.2
	settings.color_brightness = 0.05
	settings.color_gamma = 1.1
	settings.color_tint = {1.1, 0.95, 0.85}
	settings.vignette_intensity = 0.4
	settings.vignette_radius = 0.6

	restored := post_settings_from_core(post_settings_to_core(settings))
	testing.expect_value(t, restored.exposure_mode, settings.exposure_mode)
	testing.expect_value(t, restored.exposure_ev, settings.exposure_ev)
	testing.expect_value(t, restored.tonemap, settings.tonemap)
	testing.expect_value(t, restored.bloom, settings.bloom)
	testing.expect_value(t, restored.bloom_strength, settings.bloom_strength)
	testing.expect_value(t, restored.ao_mode, settings.ao_mode)
	testing.expect_value(t, restored.ao_radius, settings.ao_radius)
	testing.expect_value(t, restored.ao_intensity, settings.ao_intensity)
	testing.expect_value(t, restored.ao_power, settings.ao_power)
	testing.expect_value(t, restored.gtao_slices, settings.gtao_slices)
	testing.expect_value(t, restored.gtao_steps, settings.gtao_steps)
	testing.expect_value(t, restored.aa, settings.aa)
	testing.expect_value(t, restored.fog_density, settings.fog_density)
	testing.expect_value(t, restored.fog_falloff, settings.fog_falloff)
	testing.expect_value(t, restored.fog_base_height, settings.fog_base_height)
	testing.expect_value(t, restored.fog_start, settings.fog_start)
	testing.expect_value(t, restored.fog_max_distance, settings.fog_max_distance)
	testing.expect_value(t, restored.fog_color, settings.fog_color)
	testing.expect_value(t, restored.fog_sun_scatter, settings.fog_sun_scatter)
	testing.expect_value(t, restored.fog_anisotropy, settings.fog_anisotropy)
	testing.expect_value(t, restored.color_saturation, settings.color_saturation)
	testing.expect_value(t, restored.color_contrast, settings.color_contrast)
	testing.expect_value(t, restored.color_brightness, settings.color_brightness)
	testing.expect_value(t, restored.color_gamma, settings.color_gamma)
	testing.expect_value(t, restored.color_tint, settings.color_tint)
	testing.expect_value(t, restored.vignette_intensity, settings.vignette_intensity)
	testing.expect_value(t, restored.vignette_radius, settings.vignette_radius)
}

@(test)
fog_optical_depth_matches_analytic_limits :: proc(t: ^testing.T) {
	// Flat ray: density * path length.
	od := fog_optical_depth(0.0, 0.0, 10.0, 0.1, 0.02, 0.0, 0.0, 0.0)
	testing.expectf(t, math.abs(od - 1.0) < 1e-4, "flat od = %v", od)

	// Fog starts at `start` and stops at `max_distance`.
	od_start := fog_optical_depth(0.0, 0.0, 10.0, 0.1, 0.02, 0.0, 4.0, 0.0)
	testing.expectf(t, math.abs(od_start - 0.6) < 1e-4, "start od = %v", od_start)
	od_max := fog_optical_depth(0.0, 0.0, 100.0, 0.1, 0.02, 0.0, 0.0, 10.0)
	testing.expectf(t, math.abs(od_max - 1.0) < 1e-4, "max od = %v", od_max)

	// Rising rays thin out; falling rays thicken.
	up := fog_optical_depth(0.0, 1.0, 10.0, 1.0, 1.0, 0.0, 0.0, 0.0)
	flat := fog_optical_depth(0.0, 0.0, 10.0, 1.0, 1.0, 0.0, 0.0, 0.0)
	down := fog_optical_depth(0.0, -1.0, 10.0, 1.0, 1.0, 0.0, 0.0, 0.0)
	testing.expect(t, up < flat)
	testing.expect(t, down > flat)
}

@(test)
fog_height_falloff_and_transmittance :: proc(t: ^testing.T) {
	d_at_base := fog_density_at_height(1.0, 0.5, 10.0, 10.0)
	testing.expectf(t, math.abs(d_at_base - 1.0) < 1e-6, "base density = %v", d_at_base)
	d_above := fog_density_at_height(1.0, 0.5, 10.0, 12.0)
	testing.expect(t, d_above < d_at_base)
	d_below := fog_density_at_height(1.0, 0.5, 10.0, 8.0)
	testing.expect(t, d_below > d_at_base)

	testing.expect_value(t, fog_transmittance(0.0), f32(1.0))
	testing.expect(t, fog_transmittance(2.0) < fog_transmittance(1.0))
}

@(test)
fog_phase_isotropic_and_forward_scattering :: proc(t: ^testing.T) {
	isotropic := fog_phase_henyey_greenstein(0.0, 0.0)
	expected := f32(0.25) / math.PI
	testing.expectf(t, math.abs(isotropic - expected) < 1e-5, "isotropic = %v", isotropic)

	forward := fog_phase_henyey_greenstein(1.0, 0.6)
	backward := fog_phase_henyey_greenstein(-1.0, 0.6)
	testing.expect(t, forward > backward)
}

@(test)
post_settings_fog_sanitize_and_defaults :: proc(t: ^testing.T) {
	def := post_settings_default()
	testing.expect_value(t, def.fog_density, f32(0.0))
	testing.expect_value(t, def.fog_falloff, FOG_FALLOFF_DEFAULT)
	testing.expect_value(t, def.fog_max_distance, FOG_MAX_DISTANCE_DEFAULT)
	testing.expect_value(t, def.fog_color, FOG_COLOR_DEFAULT)
	testing.expect_value(t, def.fog_anisotropy, FOG_ANISOTROPY_DEFAULT)

	out := post_settings_sanitize(Post_Settings {
		fog_density      = -1.0,
		fog_falloff      = -1.0,
		fog_start        = -5.0,
		fog_max_distance = 0.0,
		fog_color        = {-1.0, 1.0e9, 0.5},
		fog_sun_scatter  = -1.0,
		fog_anisotropy   = 2.0,
	})
	testing.expect_value(t, out.fog_density, f32(0.0))
	testing.expect_value(t, out.fog_falloff, FOG_FALLOFF_DEFAULT)
	testing.expect_value(t, out.fog_start, f32(0.0))
	testing.expect_value(t, out.fog_max_distance, FOG_MAX_DISTANCE_DEFAULT)
	testing.expect_value(t, out.fog_color[0], FOG_COLOR_DEFAULT[0])
	testing.expect_value(t, out.fog_color[1], FOG_COLOR_DEFAULT[1])
	testing.expect_value(t, out.fog_color[2], f32(0.5))
	testing.expect_value(t, out.fog_sun_scatter, FOG_SUN_SCATTER_DEFAULT)
	testing.expect_value(t, out.fog_anisotropy, FOG_ANISOTROPY_DEFAULT)
}

@(test)
post_settings_color_grade_sanitize_and_defaults :: proc(t: ^testing.T) {
	def := post_settings_default()
	testing.expect_value(t, def.color_saturation, COLOR_SATURATION_DEFAULT)
	testing.expect_value(t, def.color_contrast, COLOR_CONTRAST_DEFAULT)
	testing.expect_value(t, def.color_brightness, COLOR_BRIGHTNESS_DEFAULT)
	testing.expect_value(t, def.color_gamma, COLOR_GAMMA_DEFAULT)
	testing.expect_value(t, def.color_tint, COLOR_TINT_DEFAULT)
	testing.expect_value(t, def.vignette_intensity, VIGNETTE_INTENSITY_DEFAULT)
	testing.expect_value(t, def.vignette_radius, VIGNETTE_RADIUS_DEFAULT)

	out := post_settings_sanitize(Post_Settings {
		color_saturation   = -1.0,
		color_contrast     = 100.0,
		color_brightness   = 5.0,
		color_gamma        = 0.0,
		color_tint         = {-1.0, 1.0e9, 2.0},
		vignette_intensity = 2.0,
		vignette_radius    = 2.0,
	})
	testing.expect_value(t, out.color_saturation, COLOR_SATURATION_DEFAULT)
	testing.expect_value(t, out.color_contrast, f32(4.0))
	testing.expect_value(t, out.color_brightness, f32(1.0))
	testing.expect_value(t, out.color_gamma, COLOR_GAMMA_DEFAULT)
	testing.expect_value(t, out.color_tint[0], f32(1.0))
	testing.expect_value(t, out.color_tint[1], f32(4.0))
	testing.expect_value(t, out.color_tint[2], f32(2.0))
	testing.expect_value(t, out.vignette_intensity, f32(1.0))
	testing.expect_value(t, out.vignette_radius, f32(0.99))
}

@(test)
graphics_settings_preserves_unexposed_post_fields :: proc(t: ^testing.T) {
	base := GPU_Runtime_Settings{}
	base.post.color_saturation = 1.4
	base.post.color_contrast = 1.15
	base.post.color_tint = {1.05, 0.9, 0.8}
	base.post.vignette_intensity = 0.35
	base.post.vignette_radius = 0.55

	gs := graphics_settings_from_runtime(base, true)
	gs.lod_bias = 0.5
	restored := graphics_settings_to_runtime(gs, base)
	testing.expect_value(t, restored.post.color_saturation, base.post.color_saturation)
	testing.expect_value(t, restored.post.color_contrast, base.post.color_contrast)
	testing.expect_value(t, restored.post.color_tint, base.post.color_tint)
	testing.expect_value(t, restored.post.vignette_intensity, base.post.vignette_intensity)
	testing.expect_value(t, restored.post.vignette_radius, base.post.vignette_radius)
	testing.expect_value(t, restored.lod_bias, f32(0.5))
}

@(test)
graphics_settings_round_trip_preserves_runtime_fields :: proc(t: ^testing.T) {
	// Fields the user-facing surface does not expose must survive the trip.
	base := GPU_Runtime_Settings {
		mesh_shaders              = true,
		gpu_sort_extension        = .AMD_Shader_Subgroup_Sort,
		asset_upload_budget_bytes = 1234,
		asset_upload_budget_ms    = 2.5,
	}
	rt := base
	rt.render_scale         = 0.75
	rt.vsync                = .Fifo
	rt.frame_rate_limit     = 144
	rt.lod_bias             = 0.5
	rt.lod_count            = 3
	rt.depth_prepass        = false
	rt.specular_antialiasing = false
	rt.shadow_pcf_taps      = 4
	rt.static_shadow_cache  = false
	rt.shadow_max_distance  = 123.0
	rt.shadow_light_angular_deg = 0.7
	rt.shadow_softness      = 3.0
	rt.shadow_blend_band    = 0.2
	rt.hiz_occlusion        = true
	rt.frustum_culling      = false
	rt.cone_culling         = true
	rt.morton_clustering    = false
	rt.async_compute_cull   = true
	rt.post = Post_Settings {
		exposure_mode  = .Manual,
		exposure_ev    = 3.0,
		tonemap        = .Neutral,
		bloom          = false,
		bloom_strength = 0.7,
		ao_mode        = .GTAO,
		ao_radius      = 3.0,
		ao_intensity   = 1.4,
		ao_power       = 1.1,
		gtao_slices    = 6,
		gtao_steps     = 9,
		aa             = .Fxaa,
		cmaa2_extra_sharpness = true,
		cmaa2_geometry_edges = true,
		cmaa2_geometry_threshold = 0.05,
		cmaa2_edge_threshold = 0.07,
		fog_density      = 0.004,
		fog_falloff      = 0.03,
		fog_base_height  = -2.0,
		fog_start        = 12.0,
		fog_max_distance = 800.0,
		fog_color        = {0.5, 0.6, 0.9},
		fog_sun_scatter  = 2.0,
		fog_anisotropy   = 0.4,
	}

	gs := graphics_settings_from_runtime(rt, true)
	testing.expect_value(t, gs.light_tiles, true)

	restored := graphics_settings_to_runtime(gs, base)
	testing.expect_value(t, restored.render_scale, rt.render_scale)
	testing.expect_value(t, restored.vsync, rt.vsync)
	testing.expect_value(t, restored.frame_rate_limit, rt.frame_rate_limit)
	testing.expect_value(t, restored.lod_bias, rt.lod_bias)
	testing.expect_value(t, restored.lod_count, rt.lod_count)
	testing.expect_value(t, restored.depth_prepass, rt.depth_prepass)
	testing.expect_value(t, restored.specular_antialiasing, rt.specular_antialiasing)
	testing.expect_value(t, restored.shadow_pcf_taps, rt.shadow_pcf_taps)
	testing.expect_value(t, restored.static_shadow_cache, rt.static_shadow_cache)
	testing.expect_value(t, restored.shadow_max_distance, rt.shadow_max_distance)
	testing.expect_value(t, restored.shadow_light_angular_deg, rt.shadow_light_angular_deg)
	testing.expect_value(t, restored.shadow_softness, rt.shadow_softness)
	testing.expect_value(t, restored.shadow_blend_band, rt.shadow_blend_band)
	testing.expect_value(t, restored.hiz_occlusion, rt.hiz_occlusion)
	testing.expect_value(t, restored.frustum_culling, rt.frustum_culling)
	testing.expect_value(t, restored.cone_culling, rt.cone_culling)
	testing.expect_value(t, restored.morton_clustering, rt.morton_clustering)
	testing.expect_value(t, restored.async_compute_cull, rt.async_compute_cull)
	testing.expect_value(t, restored.post.exposure_mode, rt.post.exposure_mode)
	testing.expect_value(t, restored.post.exposure_ev, rt.post.exposure_ev)
	testing.expect_value(t, restored.post.tonemap, rt.post.tonemap)
	testing.expect_value(t, restored.post.bloom, rt.post.bloom)
	testing.expect_value(t, restored.post.bloom_strength, rt.post.bloom_strength)
	testing.expect_value(t, restored.post.ao_mode, rt.post.ao_mode)
	testing.expect_value(t, restored.post.ao_radius, rt.post.ao_radius)
	testing.expect_value(t, restored.post.ao_intensity, rt.post.ao_intensity)
	testing.expect_value(t, restored.post.ao_power, rt.post.ao_power)
	testing.expect_value(t, restored.post.gtao_slices, rt.post.gtao_slices)
	testing.expect_value(t, restored.post.gtao_steps, rt.post.gtao_steps)
	testing.expect_value(t, restored.post.aa, rt.post.aa)
	testing.expect_value(t, restored.post.cmaa2_extra_sharpness, rt.post.cmaa2_extra_sharpness)
	testing.expect_value(t, restored.post.cmaa2_geometry_edges, rt.post.cmaa2_geometry_edges)
	testing.expect_value(t, restored.post.cmaa2_geometry_threshold, rt.post.cmaa2_geometry_threshold)
	testing.expect_value(t, restored.post.cmaa2_edge_threshold, rt.post.cmaa2_edge_threshold)
	testing.expect_value(t, restored.post.fog_density, rt.post.fog_density)
	testing.expect_value(t, restored.post.fog_falloff, rt.post.fog_falloff)
	testing.expect_value(t, restored.post.fog_base_height, rt.post.fog_base_height)
	testing.expect_value(t, restored.post.fog_start, rt.post.fog_start)
	testing.expect_value(t, restored.post.fog_max_distance, rt.post.fog_max_distance)
	testing.expect_value(t, restored.post.fog_color, rt.post.fog_color)
	testing.expect_value(t, restored.post.fog_sun_scatter, rt.post.fog_sun_scatter)
	testing.expect_value(t, restored.post.fog_anisotropy, rt.post.fog_anisotropy)

	testing.expect_value(t, restored.mesh_shaders, base.mesh_shaders)
	testing.expect_value(t, restored.gpu_sort_extension, base.gpu_sort_extension)
	testing.expect_value(t, restored.asset_upload_budget_bytes, base.asset_upload_budget_bytes)
	testing.expect_value(t, restored.asset_upload_budget_ms, base.asset_upload_budget_ms)
}

@(test)
graphics_settings_vsync_toggle_maps_to_present_modes :: proc(t: ^testing.T) {
	settings: Core.Graphics_Settings

	Core.graphics_settings_set_vsync(&settings, true)
	testing.expect(t, settings.vsync_mode == .Mailbox)
	testing.expect(t, Core.graphics_settings_vsync_enabled(&settings))

	Core.graphics_settings_set_vsync(&settings, false)
	testing.expect(t, settings.vsync_mode == .Off)
	testing.expect(t, !Core.graphics_settings_vsync_enabled(&settings))

	// The frame cap is a value, not a bool: 0 means uncapped.
	settings.frame_limit = 144
	testing.expect_value(t, settings.frame_limit, u32(144))
}

@(test)
graphics_settings_shadow_quality_maps_to_pcf_taps :: proc(t: ^testing.T) {
	settings: Core.Graphics_Settings

	presets := []struct {
		quality: Core.Shadow_Quality,
		taps:    u32,
	}{
		{.Off, 0},
		{.Low, 1},
		{.Medium, 4},
		{.High, 9},
	}
	for p in presets {
		Core.graphics_settings_set_shadow_quality(&settings, p.quality)
		testing.expect_value(t, settings.shadow_pcf_taps, p.taps)
		testing.expect_value(t, Core.graphics_settings_shadow_quality(&settings), p.quality)
	}
}
