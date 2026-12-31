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
post_settings_msaa_smaa_hybrids_keep_sample_counts_and_survive_sanitize :: proc(t: ^testing.T) {
	testing.expect_value(t, anti_aliasing_samples(.Msaa2xSmaa), u32(2))
	testing.expect_value(t, anti_aliasing_samples(.Msaa4xSmaa), u32(4))
	for mode in ([2]Anti_Aliasing_Mode{.Msaa2xSmaa, .Msaa4xSmaa}) {
		out := post_settings_sanitize(Post_Settings{aa = mode})
		testing.expect_value(t, out.aa, mode)
	}
}

@(test)
render_scale_supports_two_x_supersampling :: proc(t: ^testing.T) {
	testing.expect_value(t, render_scale_sanitize(2.0), f32(2.0))
	testing.expect_value(t, render_scale_sanitize(3.0), RENDER_SCALE_MAX)
	// Low-tier devices still cap at native resolution.
	at_1080 := low_tier_effective_render_scale(2.0, 1920, 1080, true)
	testing.expect(t, at_1080 <= 1.0)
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

	// Two-lobe phase keeps a broad lobe plus a stronger forward halo.
	lobe_forward := fog_phase_two_lobe(1.0, 0.0)
	lobe_backward := fog_phase_two_lobe(-1.0, 0.0)
	lobe_side := fog_phase_two_lobe(0.0, 0.0)
	testing.expect(t, lobe_forward > lobe_side && lobe_side > lobe_backward)
	testing.expect(t, fog_phase_two_lobe(1.0, 0.5) > lobe_forward)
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
graphics_settings_preserves_level_post_fields :: proc(t: ^testing.T) {
	base := GPU_Runtime_Settings{}
	base.post = post_settings_default()
	base.post.color_saturation = 1.4
	base.post.color_contrast = 1.15
	base.post.color_tint = {1.05, 0.9, 0.8}
	base.post.fog_density = 0.02
	base.post.vignette_intensity = 0.35
	base.post.vignette_radius = 0.55
	base.post.aa = .Cmaa2
	base.post.gtao_slices = 6

	gs := graphics_settings_from_runtime(base, true)
	testing.expect_value(t, gs.aa, Core.Anti_Aliasing_Mode.Cmaa2)
	gs.aa = .Fxaa
	gs.gtao_slices = 3
	gs.lod_bias = 0.5
	restored := graphics_settings_to_runtime(gs, base)

	expected := base.post
	expected.aa = .Fxaa
	expected.gtao_slices = 3
	testing.expect_value(t, restored.post, expected)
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
	base.post.exposure_ev = 1.5
	base.post.color_saturation = 1.25
	base.post.fog_density = 0.01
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
	rt.sun_contact_shadows  = true
	rt.shadow_max_distance  = 123.0
	rt.shadow_light_angular_deg = 0.7
	rt.shadow_softness      = 3.0
	rt.shadow_blend_band    = 0.2
	rt.hiz_occlusion        = true
	rt.frustum_culling      = false
	rt.cone_culling         = true
	rt.morton_clustering    = false
	rt.async_compute_cull   = true
	rt.post.gtao_slices    = 6
	rt.post.gtao_steps     = 9
	rt.post.aa             = .Fxaa
	rt.post.cmaa2_extra_sharpness = true
	rt.post.cmaa2_geometry_edges = true
	rt.post.cmaa2_geometry_threshold = 0.05
	rt.post.cmaa2_edge_threshold = 0.07
	// Level-owned look values differ from base to prove the graphics path
	// preserves the runtime level post instead of overwriting it.
	rt.post.exposure_ev = 3.0
	rt.post.color_saturation = 2.0
	rt.post.fog_density = 0.5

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
	testing.expect_value(t, restored.sun_contact_shadows, rt.sun_contact_shadows)
	testing.expect_value(t, restored.shadow_max_distance, rt.shadow_max_distance)
	testing.expect_value(t, restored.shadow_light_angular_deg, rt.shadow_light_angular_deg)
	testing.expect_value(t, restored.shadow_softness, rt.shadow_softness)
	testing.expect_value(t, restored.shadow_blend_band, rt.shadow_blend_band)
	testing.expect_value(t, restored.hiz_occlusion, rt.hiz_occlusion)
	testing.expect_value(t, restored.frustum_culling, rt.frustum_culling)
	testing.expect_value(t, restored.cone_culling, rt.cone_culling)
	testing.expect_value(t, restored.morton_clustering, rt.morton_clustering)
	testing.expect_value(t, restored.async_compute_cull, rt.async_compute_cull)
	testing.expect_value(t, restored.post.gtao_slices, rt.post.gtao_slices)
	testing.expect_value(t, restored.post.gtao_steps, rt.post.gtao_steps)
	testing.expect_value(t, restored.post.aa, rt.post.aa)
	testing.expect_value(t, restored.post.cmaa2_extra_sharpness, rt.post.cmaa2_extra_sharpness)
	testing.expect_value(t, restored.post.cmaa2_geometry_edges, rt.post.cmaa2_geometry_edges)
	testing.expect_value(t, restored.post.cmaa2_geometry_threshold, rt.post.cmaa2_geometry_threshold)
	testing.expect_value(t, restored.post.cmaa2_edge_threshold, rt.post.cmaa2_edge_threshold)

	// Level post comes from base, not from the graphics-backed runtime copy.
	testing.expect_value(t, restored.post.exposure_ev, base.post.exposure_ev)
	testing.expect_value(t, restored.post.color_saturation, base.post.color_saturation)
	testing.expect_value(t, restored.post.fog_density, base.post.fog_density)

	testing.expect_value(t, restored.mesh_shaders, base.mesh_shaders)
	testing.expect_value(t, restored.gpu_sort_extension, base.gpu_sort_extension)
	testing.expect_value(t, restored.asset_upload_budget_bytes, base.asset_upload_budget_bytes)
	testing.expect_value(t, restored.asset_upload_budget_ms, base.asset_upload_budget_ms)
}

@(test)
level_post_settings_apply_preserves_graphics_fields :: proc(t: ^testing.T) {
	base := post_settings_default()
	base.aa = .Cmaa2
	base.cmaa2_extra_sharpness = true
	base.cmaa2_geometry_edges = true
	base.cmaa2_geometry_threshold = 0.08
	base.cmaa2_edge_threshold = 0.07
	base.gtao_slices = 7
	base.gtao_steps = 11

	level := Core.Level_Post_Settings {
		exposure_mode      = .Manual,
		exposure_ev        = 5.5,
		tonemap            = .Reinhard,
		bloom              = false,
		bloom_strength     = 1.1,
		ao_mode            = .SSAO,
		ao_radius          = 2.5,
		ao_intensity       = 1.3,
		ao_power           = 1.2,
		fog_density        = 0.04,
		fog_falloff        = 0.03,
		fog_base_height    = -4.0,
		fog_start          = 25.0,
		fog_max_distance   = 1200.0,
		fog_color          = {0.45, 0.55, 0.75},
		fog_sun_scatter    = 2.5,
		fog_anisotropy     = 0.5,
		color_saturation   = 1.4,
		color_contrast     = 1.2,
		color_brightness   = -0.1,
		color_gamma        = 0.9,
		color_tint         = {1.1, 0.9, 0.8},
		vignette_intensity = 0.5,
		vignette_radius    = 0.6,
	}

	merged := Core.renderer_post_settings_apply_level(post_settings_to_core(base), level)
	testing.expect_value(t, Core.level_post_settings_from_renderer(merged), level)
	testing.expect_value(t, merged.aa, Core.Anti_Aliasing_Mode.Cmaa2)
	testing.expect_value(t, merged.cmaa2_extra_sharpness, true)
	testing.expect_value(t, merged.cmaa2_geometry_edges, true)
	testing.expect_value(t, merged.cmaa2_geometry_threshold, f32(0.08))
	testing.expect_value(t, merged.cmaa2_edge_threshold, f32(0.07))
	testing.expect_value(t, merged.gtao_slices, u32(7))
	testing.expect_value(t, merged.gtao_steps, u32(11))
}

@(test)
level_post_settings_codec_round_trips_and_reads_legacy :: proc(t: ^testing.T) {
	level := Core.Level_Post_Settings {
		exposure_mode      = .Manual,
		exposure_ev        = 4.25,
		tonemap            = .Neutral,
		bloom              = false,
		bloom_strength     = 0.9,
		ao_mode            = .SSAO,
		ao_radius          = 2.0,
		ao_intensity       = 1.5,
		ao_power           = 1.25,
		fog_density        = 0.04,
		fog_falloff        = 0.03,
		fog_base_height    = -4.0,
		fog_start          = 25.0,
		fog_max_distance   = 1200.0,
		fog_color          = {0.45, 0.55, 0.75},
		fog_sun_scatter    = 2.5,
		fog_anisotropy     = 0.5,
		color_saturation   = 1.4,
		color_contrast     = 1.2,
		color_brightness   = -0.1,
		color_gamma        = 0.9,
		color_tint         = {1.1, 0.9, 0.8},
		vignette_intensity = 0.5,
		vignette_radius    = 0.6,
	}
	encoded := Core.level_post_settings_encode(level)
	decoded, ok := Core.level_post_settings_decode(encoded[:])
	testing.expect(t, ok)
	testing.expect_value(t, decoded, level)

	// Old records interleaved 19 bytes of graphics fields after ao_power.
	legacy: [Core.LEVEL_POST_SETTINGS_LEGACY_SIZE]u8
	copy(legacy[:24], encoded[:24])
	for i in 24 ..< 43 do legacy[i] = 0xAB
	copy(legacy[43:], encoded[24:])
	legacy_decoded, legacy_ok := Core.level_post_settings_decode(legacy[:])
	testing.expect(t, legacy_ok)
	testing.expect_value(t, legacy_decoded, level)
}

@(test)
atmosphere_and_fog_settings_codec_round_trip :: proc(t: ^testing.T) {
	atmosphere := Core.Atmosphere_Settings {
		mode              = .Procedural,
		rayleigh          = 1.25,
		mie               = 0.75,
		ozone             = 1.1,
		haze              = 0.2,
		sun_intensity     = 2.5,
		time_of_day       = 7.25,
		sun_azimuth       = 0.9,
		ground_albedo     = 0.18,
		cloud_time_offset = 125.0,
		wind_direction    = 1.3,
		wind_speed        = 22.0,
		day_seed          = 0x0123456789ABCDEF,
		cloud_layers      = {
			{coverage = 0.6, density = 0.8, altitude = 3200.0, speed = 0.4, scale = 1.2, kind = .Stratus},
			{coverage = 0.3, density = 0.4, altitude = 6000.0, speed = 1.1, scale = 0.9, kind = .Altocumulus},
			{coverage = 0.2, density = 0.2, altitude = 9000.0, speed = 1.7, scale = 0.7, kind = .Cirrus},
		},
	}
	encoded_atmo := Core.atmosphere_settings_encode(atmosphere)
	decoded_atmo, atmo_ok := Core.atmosphere_settings_decode(encoded_atmo[:])
	testing.expect(t, atmo_ok)
	testing.expect_value(t, decoded_atmo, atmosphere)

	// The pre-seed 112-byte record still decodes with a neutral day seed.
	legacy_v2: [Core.ATMOSPHERE_SETTINGS_V2_SIZE]u8
	copy(legacy_v2[:108], encoded_atmo[:108])
	decoded_v2, v2_ok := Core.atmosphere_settings_decode(legacy_v2[:])
	testing.expect(t, v2_ok)
	testing.expect_value(t, decoded_v2.day_seed, u64(0))
	expected_v2 := atmosphere
	expected_v2.day_seed = 0
	testing.expect_value(t, decoded_v2, expected_v2)

	// Time-of-day drives the solar arc for the map's latitude and season.
	climate := Core.climate_settings_default()
	noon := atmosphere
	noon.time_of_day = 12.0
	noon_dir := Core.atmosphere_sun_direction(noon, climate)
	testing.expect(t, noon_dir[1] > 0.7)
	midnight := atmosphere
	midnight.time_of_day = 0.0
	winter_north := climate
	winter_north.season = .Winter
	winter_north.latitude_deg = 60.0
	midnight_dir := Core.atmosphere_sun_direction(midnight, winter_north)
	testing.expect(t, midnight_dir[1] < -0.5)
	testing.expect(t, Core.atmosphere_sun_transmittance(midnight_dir, midnight, Core.AEROSOL_TINT_NEUTRAL)[0] == 0)
	noon_tr := Core.atmosphere_sun_transmittance(noon_dir, noon, Core.AEROSOL_TINT_NEUTRAL)
	testing.expect(t, noon_tr[1] > 0.4)
	// Macro wind is deterministic per cell but varies from the global vector.
	w0 := Core.atmosphere_wind_at(atmosphere, {10, 0, 10})
	w1 := Core.atmosphere_wind_at(atmosphere, {10, 0, 10})
	testing.expect_value(t, w0, w1)
	testing.expect(t, w0[0] != 0 || w0[2] != 0)
	// Does not run on two far-apart cells.
	far := Core.atmosphere_wind_at(atmosphere, {9000, 0, -7000})
	testing.expect(t, w0 != far)

	fog := Core.Volumetric_Fog_Settings {
		enabled           = true,
		density_scale     = 1.5,
		sun_scatter_scale = 2.0,
		filter_strength   = 0.75,
		height_fog_blend  = 0.25,
	}
	encoded_fog := Core.volumetric_fog_settings_encode(fog)
	decoded_fog, fog_ok := Core.volumetric_fog_settings_decode(encoded_fog[:])
	testing.expect(t, fog_ok)
	testing.expect_value(t, decoded_fog, fog)

	// Short payloads are rejected instead of decoding partial settings.
	_, short_atmo := Core.atmosphere_settings_decode(encoded_atmo[:len(encoded_atmo) - 1])
	testing.expect(t, !short_atmo)
	_, short_fog := Core.volumetric_fog_settings_decode(encoded_fog[:len(encoded_fog) - 1])
	testing.expect(t, !short_fog)
}

@(test)
atmosphere_day_seed_weather_is_deterministic_and_bounded :: proc(t: ^testing.T) {
	base := Core.atmosphere_settings_default()
	base.day_seed = 0xDEADBEEFCAFEBABE

	w1 := Core.atmosphere_day_weather(base)
	w2 := Core.atmosphere_day_weather(base)
	testing.expect(t, w1 == w2, "weather is deterministic for one seed")
	eff1 := Core.atmosphere_apply_weather(base, w1)
	eff2 := Core.atmosphere_apply_weather(base, w2)
	testing.expect(t, eff1 == eff2)
	testing.expect(t, eff1.wind_direction == w1.wind_direction)
	testing.expect(t, eff1.wind_speed == w1.wind_speed)

	testing.expect(t, w1.overcast >= 0.0 && w1.overcast <= 1.0)
	testing.expect(t, w1.visibility >= 0.10 && w1.visibility <= 1.0)
	testing.expect(t, w1.haze >= 0.0 && w1.haze <= 1.0)
	testing.expect(t, w1.ozone_scale >= 0.85 && w1.ozone_scale <= 1.15)
	testing.expect(t, eff1.ozone >= base.ozone * 0.85 && eff1.ozone <= base.ozone * 1.15)
	testing.expect(t, w1.ground_fog >= 0.0 && w1.ground_fog <= 1.0)
	testing.expect(t, w1.froxel_fog >= 0.0 && w1.froxel_fog <= 1.0)
	testing.expect(t, w1.froxel_density_scale > 0.0)
	testing.expect(t, w1.fog_sun_scatter_scale >= 0.60 && w1.fog_sun_scatter_scale <= 2.20)
	testing.expect(t, w1.fog_anisotropy_add >= 0.0 && w1.fog_anisotropy_add <= 0.30)
	testing.expect(t, w1.fog_density_add >= 0.0 && w1.fog_density_add <= 0.055)
	testing.expect(t, w1.fog_falloff_scale >= 1.0)
	// Damp days darken the ground albedo; the effective value stays in range.
	testing.expect(t, eff1.ground_albedo > 0.0 && eff1.ground_albedo <= 1.0)
	testing.expect(t, w1.moon_phase >= 0.0 && w1.moon_phase <= 1.0)
	testing.expect(t, w1.storm_intensity >= 0.0 && w1.storm_intensity <= 1.0)
	testing.expect(t, w1.dust_intensity >= 0.0 && w1.dust_intensity <= 1.0)
	for c in 0 ..< 3 {
		testing.expect(t, w1.aerosol_tint[c] > 0.2 && w1.aerosol_tint[c] < 2.0)
	}
	testing.expect(t, w1.wind_speed >= 0.0 && w1.wind_speed <= 120.0)
	for i in 0 ..< 3 {
		testing.expect(t, w1.cloud_coverage[i] >= 0.0 && w1.cloud_coverage[i] <= 1.0)
		testing.expect(t, w1.cloud_density[i] >= 0.0 && w1.cloud_density[i] <= 4.0)
		testing.expect(t, w1.cloud_altitude[i] >= 10.0 && w1.cloud_altitude[i] <= 60000.0)
		testing.expect(t, w1.cloud_scale[i] >= 0.05 && w1.cloud_scale[i] <= 8.0)
	}

	// Seed 0 is the authored look, not a generated day.
	neutral := base
	neutral.day_seed = 0
	w0 := Core.atmosphere_day_weather(neutral)
	testing.expect(t, w0.overcast == 0.0)
	testing.expect(t, w0.dust_intensity == 0.0)
	testing.expect(t, w0.aerosol_tint == Core.AEROSOL_TINT_NEUTRAL)
	testing.expect(t, w0.ground_fog == 0.0 && w0.froxel_fog == 0.0)
	testing.expect(t, w0.fog_density_add == 0.0)
	testing.expect(t, w0.fog_sun_scatter_scale == 1.0)
	testing.expect(t, w0.fog_anisotropy_add == 0.0)
	testing.expect(t, w0.wind_direction == neutral.wind_direction)
	testing.expect(t, w0.wind_speed == neutral.wind_speed)
	testing.expect(t, Core.atmosphere_apply_weather(neutral, w0) == neutral)

	other := base
	other.day_seed = 0x12345678
	wo := Core.atmosphere_day_weather(other)
	testing.expect(t, w1 != wo, "different seeds produce different days")
	testing.expect(t, Core.atmosphere_moon_ambient(w1)[0] != 0)
	// The moon follows its own arc: full moon is opposite the sun (so it rises
	// when the sun sets), new moon coincides with it.
	moon_settings := Core.atmosphere_settings_default()
	moon_climate := Core.climate_settings_default()
	full := Core.atmosphere_moon_direction(moon_settings, moon_climate, 0.5)
	new_moon := Core.atmosphere_moon_direction(moon_settings, moon_climate, 0.0)
	sun_dir := Core.atmosphere_sun_direction(moon_settings, moon_climate)
	testing.expect(t, full[1] < 0.0, "full moon is below the horizon at solar noon")
	testing.expect(t, new_moon[1] > 0.0, "new moon shares the sun's side of the sky")
	testing.expect(t, math.abs(full[0] + sun_dir[0]) < 1e-4 && math.abs(full[2] + sun_dir[2]) < 1e-4)
	moon_settings.time_of_day = 0.0
	midnight_moon := Core.atmosphere_moon_direction(moon_settings, moon_climate, 0.5)
	testing.expect(t, midnight_moon[1] > 0.0, "full moon is up at midnight")
}

@(test)
atmosphere_day_seed_weather_distribution_spans_clear_to_stormy :: proc(t: ^testing.T) {
	settings := Core.atmosphere_settings_default()
	min_overcast: f32 = 1.0
	max_overcast: f32 = 0.0
	max_ground_fog: f32 = 0.0
	max_froxel_fog: f32 = 0.0
	max_fog_density_add: f32 = 0.0
	max_fog_scatter: f32 = 0.0
	max_fog_aniso: f32 = 0.0
	min_visibility: f32 = 1.0
	min_wind: f32 = 1.0e9
	max_wind: f32 = 0.0
	low_seed: u64
	high_seed: u64
	low_overcast: f32 = 1.0
	high_overcast: f32 = -1.0

	for i in 1 ..= 512 {
		settings.day_seed = u64(i) * 0x9E3779B97F4A7C15
		w := Core.atmosphere_day_weather(settings)
		min_overcast = min(min_overcast, w.overcast)
		max_overcast = max(max_overcast, w.overcast)
		max_ground_fog = max(max_ground_fog, w.ground_fog)
		max_froxel_fog = max(max_froxel_fog, w.froxel_fog)
		max_fog_density_add = max(max_fog_density_add, w.fog_density_add)
		max_fog_scatter = max(max_fog_scatter, w.fog_sun_scatter_scale)
		max_fog_aniso = max(max_fog_aniso, w.fog_anisotropy_add)
		min_visibility = min(min_visibility, w.visibility)
		min_wind = min(min_wind, w.wind_speed)
		max_wind = max(max_wind, w.wind_speed)
		if w.overcast > high_overcast {
			high_overcast = w.overcast
			high_seed = settings.day_seed
		}
		if w.overcast < low_overcast {
			low_overcast = w.overcast
			low_seed = settings.day_seed
		}
	}
	testing.expect(t, min_overcast < 0.15, "some days stay nearly clear")
	testing.expect(t, max_overcast > 0.85, "some days turn fully overcast")
	testing.expect(t, max_ground_fog > 0.55, "some days bring heavy ground fog")
	testing.expect(t, max_froxel_fog > 0.65, "some days bring heavy froxel fog")
	testing.expect(t, max_fog_density_add > 0.007, "foggy days add fog density above authored maps")
	testing.expect(t, max_fog_scatter > 1.25, "damp days increase fog sun scatter")
	testing.expect(t, max_fog_aniso > 0.10, "damp days increase forward fog scattering")
	testing.expect(t, min_visibility < 0.70, "some days reduce visibility")
	testing.expect(t, min_wind < settings.wind_speed * 0.45)
	testing.expect(t, max_wind > settings.wind_speed * 1.25)

	// A stormy day raises effective cloud/fog over a clear day.
	low := settings
	low.day_seed = low_seed
	low_eff := Core.atmosphere_effective_settings(low)
	high := settings
	high.day_seed = high_seed
	high_eff := Core.atmosphere_effective_settings(high)
	testing.expect(t, high_eff.cloud_layers[0].coverage > low_eff.cloud_layers[0].coverage)
	low_weather := Core.atmosphere_day_weather(low)
	high_weather := Core.atmosphere_day_weather(high)
	testing.expect(t, high_weather.fog_density_scale > low_weather.fog_density_scale)
	testing.expect(t, high_eff.wind_speed != low_eff.wind_speed || high_eff.wind_direction != low_eff.wind_direction)
}

@(test)
quality_preset_applies_low_tier_budget :: proc(t: ^testing.T) {
	s: GPU_Runtime_Settings
	s.post = post_settings_default()
	s.post.aa = .SmaaDepth
	s.post.ao_mode = .Cortao
	s.post.gtao_slices = 8
	s.post.gtao_steps = 12
	s.terrain_view_distance_chunks = 80
	s.terrain_view_chunk_edge = 64
	s.render_scale = 1.0

	apply_quality_preset_values(&s, .Auto, true)
	testing.expect_value(t, s.quality_preset, Core.Quality_Preset.Auto)
	testing.expect_value(t, s.quality_preset_resolved, Core.Quality_Preset.Low)
	testing.expect_value(t, s.render_scale, f32(0.75))
	testing.expect_value(t, s.shadow_pcf_taps, u32(1))
	testing.expect_value(t, s.depth_prepass, false)
	testing.expect_value(t, s.terrain_quality, u8(Core.Terrain_Quality.Low))
	testing.expect_value(t, s.terrain_lod_bias, f32(-2))
	testing.expect_value(t, s.post.aa, Anti_Aliasing_Mode.Fxaa)
	// The low tier defaults AO off; the budget clamps still apply if enabled.
	testing.expect_value(t, s.post.ao_mode, Ambient_Occlusion_Mode.Off)
	testing.expect_value(t, s.post.gtao_slices, GTAO_LOW_TIER_SLICES)
	testing.expect_value(t, s.post.gtao_steps, GTAO_LOW_TIER_STEPS)
	// 80 chunks * 0.35 * 64 m.
	testing.expectf(
		t, math.abs(s.terrain_view_distance - 80.0 * 0.35 * 64.0) < 1e-3,
		"terrain view distance = %v", s.terrain_view_distance,
	)
	testing.expect_value(t, s.shadow_max_distance, s.terrain_view_distance)

	// Re-applying from the authored count never compounds the fraction.
	apply_quality_preset_values(&s, .Auto, true)
	testing.expectf(
		t, math.abs(s.terrain_view_distance - 80.0 * 0.35 * 64.0) < 1e-3,
		"terrain view distance after reapply = %v", s.terrain_view_distance,
	)

	// Auto on a discrete device preserves the authored values.
	discrete := GPU_Runtime_Settings{
		post = post_settings_default(),
		terrain_view_distance_chunks = 80,
		terrain_view_chunk_edge = 64,
		render_scale = 0.85,
		shadow_pcf_taps = 9,
	}
	apply_quality_preset_values(&discrete, .Auto, false)
	testing.expect_value(t, discrete.quality_preset_resolved, Core.Quality_Preset.Custom)
	testing.expect_value(t, discrete.render_scale, f32(0.85))
	testing.expect_value(t, discrete.shadow_pcf_taps, u32(9))
}

@(test)
low_tier_caps_explicit_quality_preset :: proc(t: ^testing.T) {
	s: GPU_Runtime_Settings
	s.post = post_settings_default()
	s.terrain_view_distance_chunks = 80
	s.terrain_view_chunk_edge = 64
	s.render_scale = 1.0
	s.shadow_pcf_taps = 9
	s.depth_prepass = true
	s.terrain_lod_bias = 0

	apply_quality_preset_values(&s, .High, true)
	// Requested tier label is preserved, but the low-tier budget caps the knobs.
	testing.expect_value(t, s.quality_preset, Core.Quality_Preset.High)
	testing.expect_value(t, s.quality_preset_resolved, Core.Quality_Preset.High)
	testing.expect_value(t, s.render_scale, LOW_TIER_RENDER_SCALE_MAX)
	testing.expect_value(t, s.shadow_pcf_taps, LOW_TIER_SHADOW_TAPS_MAX)
	testing.expect_value(t, s.depth_prepass, false)
	testing.expect_value(t, s.terrain_quality, u8(Core.Terrain_Quality.Low))
	testing.expect_value(t, s.terrain_lod_bias, LOW_TIER_TERRAIN_LOD_BIAS)
	testing.expectf(
		t, math.abs(s.terrain_view_distance - 80.0 * 0.35 * 64.0) < 1e-3,
		"terrain view distance = %v", s.terrain_view_distance,
	)

	// The same preset on a discrete device keeps the authored budget.
	discrete := GPU_Runtime_Settings{
		post = post_settings_default(),
		terrain_view_distance_chunks = 80,
		terrain_view_chunk_edge = 64,
		render_scale = 1.0,
		shadow_pcf_taps = 9,
		depth_prepass = true,
	}
	apply_quality_preset_values(&discrete, .High, false)
	testing.expect_value(t, discrete.render_scale, f32(1.0))
	testing.expect_value(t, discrete.shadow_pcf_taps, u32(4))
	testing.expect_value(t, discrete.depth_prepass, true)
	testing.expect_value(t, discrete.terrain_lod_bias, f32(0))
}

@(test)
low_tier_render_scale_respects_pixel_budget :: proc(t: ^testing.T) {
	// Below the budget the configured scale is untouched.
	testing.expect_value(t, low_tier_effective_render_scale(0.75, 1366, 768, true), f32(0.75))
	// 1080p is under budget at 0.75 but shrinks when a higher scale is requested.
	testing.expect_value(t, low_tier_effective_render_scale(0.75, 1920, 1080, true), f32(0.75))
	at_1080 := low_tier_effective_render_scale(1.0, 1920, 1080, true)
	testing.expect(t, at_1080 > 0.75 && at_1080 < 1.0)
	// 1440p/4K render fewer internal pixels than the configured fraction.
	at_1440 := low_tier_effective_render_scale(1.0, 2560, 1440, true)
	testing.expect(t, at_1440 < 0.7 && at_1440 > 0.55)
	at_4k := low_tier_effective_render_scale(1.0, 3840, 2160, true)
	testing.expect(t, at_4k < 0.5 && at_4k > 0.4)
	// A scale below the budget keeps its configured value, and high tier is unchanged.
	testing.expect_value(t, low_tier_effective_render_scale(0.4, 3840, 2160, true), f32(0.4))
	testing.expect_value(t, low_tier_effective_render_scale(1.0, 3840, 2160, false), f32(1.0))
}

@(test)
low_tier_post_profile_clamps_expensive_paths :: proc(t: ^testing.T) {
	old_read := GPU_LOW_TIER_OVERRIDE_READ
	old_set := GPU_LOW_TIER_OVERRIDE_SET
	old_value := GPU_LOW_TIER_OVERRIDE
	defer {
		GPU_LOW_TIER_OVERRIDE_READ = old_read
		GPU_LOW_TIER_OVERRIDE_SET = old_set
		GPU_LOW_TIER_OVERRIDE = old_value
	}
	GPU_LOW_TIER_OVERRIDE_READ = true
	GPU_LOW_TIER_OVERRIDE_SET = true
	GPU_LOW_TIER_OVERRIDE = true

	settings := post_settings_default()
	settings.aa = .SmaaDepth
	settings.ao_mode = .Cortao
	settings.gtao_slices = 8
	settings.gtao_steps = 12
	out := post_settings_for_profile(settings)
	testing.expect_value(t, out.aa, Anti_Aliasing_Mode.Smaa)
	testing.expect_value(t, out.ao_mode, Ambient_Occlusion_Mode.GTAO)
	testing.expect_value(t, out.gtao_slices, GTAO_LOW_TIER_SLICES)
	testing.expect_value(t, out.gtao_steps, GTAO_LOW_TIER_STEPS)

	// High tier keeps the authored SMAA-depth and CORTAO paths intact.
	GPU_LOW_TIER_OVERRIDE = false
	high := post_settings_for_profile(settings)
	testing.expect_value(t, high.aa, Anti_Aliasing_Mode.SmaaDepth)
	testing.expect_value(t, high.ao_mode, Ambient_Occlusion_Mode.Cortao)
	testing.expect_value(t, high.gtao_slices, u32(8))
	testing.expect_value(t, high.gtao_steps, u32(12))
}

@(test)
rtao_falls_back_on_low_tier :: proc(t: ^testing.T) {
	old_read := GPU_LOW_TIER_OVERRIDE_READ
	old_set := GPU_LOW_TIER_OVERRIDE_SET
	old_value := GPU_LOW_TIER_OVERRIDE
	defer {
		GPU_LOW_TIER_OVERRIDE_READ = old_read
		GPU_LOW_TIER_OVERRIDE_SET = old_set
		GPU_LOW_TIER_OVERRIDE = old_value
	}
	GPU_LOW_TIER_OVERRIDE_READ = true
	GPU_LOW_TIER_OVERRIDE_SET = true

	settings := post_settings_default()
	settings.ao_mode = .RTAO
	GPU_LOW_TIER_OVERRIDE = true
	testing.expect_value(t, post_settings_for_profile(settings).ao_mode, Ambient_Occlusion_Mode.GTAO)

	// Without a device the hardware capability is unresolved; high tier keeps it.
	GPU_LOW_TIER_OVERRIDE = false
	testing.expect_value(t, post_settings_for_profile(settings).ao_mode, Ambient_Occlusion_Mode.RTAO)
}

@(test)
cortao_configuration_is_spatial_and_matches_reference :: proc(t: ^testing.T) {
	testing.expect_value(t, CORTAO_PACKED_MIPS, u32(6))
	testing.expect_value(t, CORTAO_LUT_SIZE, u32(24))
	testing.expect_value(t, CORTAO_LUT_LAYERS, u32(16))
	testing.expect_value(t, CORTAO_MAX_SCREENSPACE_RADIUS_RATIO, f32(0.20))
	testing.expect_value(t, cortao_mip_count_for(1280, 720), u32(6))
	testing.expect_value(t, cortao_mip_count_for(256, 256), u32(6))
	// A 32 px side still fits the full 6-level chain (32 >> 5 == 1).
	testing.expect_value(t, cortao_mip_count_for(32, 32), u32(6))
	testing.expect_value(t, cortao_mip_count_for(4, 4), u32(3))
	testing.expect_value(t, cortao_mip_count_for(1, 1), u32(1))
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

@(test)
weather_precip_instance_count_scales_with_intensity_and_tier :: proc(t: ^testing.T) {
	rain := u32(Core.Precip_Type.Rain)
	testing.expect_value(t, weather_precip_instance_count(u32(Core.Precip_Type.None), 1.0, 0.0, false), u32(0))
	testing.expect_value(t, weather_precip_instance_count(u32(Core.Precip_Type.Dust), 1.0, 0.0, false), u32(0))
	testing.expect_value(t, weather_precip_instance_count(rain, 0.0, 0.0, false), u32(0))
	heavy := weather_precip_instance_count(rain, 1.0, 0.0, false)
	storm := weather_precip_instance_count(rain, 1.0, 1.0, false)
	light := weather_precip_instance_count(rain, 0.25, 0.0, false)
	low := weather_precip_instance_count(rain, 1.0, 0.0, true)
	low_storm := weather_precip_instance_count(rain, 1.0, 1.0, true)
	snow := weather_precip_instance_count(u32(Core.Precip_Type.Snow), 1.0, 0.0, false)
	storm_snow := weather_precip_instance_count(u32(Core.Precip_Type.Snow), 1.0, 1.0, false)
	testing.expect_value(t, storm, WEATHER_PRECIP_MAX_INSTANCES)
	testing.expect_value(t, storm_snow, WEATHER_PRECIP_MAX_INSTANCES * 2 / 3)
	testing.expect(t, heavy < storm, "storms raise the draw budget")
	testing.expect(t, low_storm > low, "low tier still thickens in storms")
	testing.expect(t, light > 0 && light < heavy)
	testing.expect(t, low > 0 && low < heavy)
	testing.expect(t, snow > 0 && snow < heavy)
	testing.expect(t, weather_precip_instance_count(u32(Core.Precip_Type.Sleet), 0.001, 0.0, false) >= 32)
	hail := weather_precip_instance_count(u32(Core.Precip_Type.Hail), 1.0, 0.0, false)
	testing.expect(t, hail > 0 && hail < heavy, "hail draws fewer, larger stones than rain")
}

@(test)
weather_precip_splash_count_gates_type_intensity_and_tier :: proc(t: ^testing.T) {
	rain := u32(Core.Precip_Type.Rain)
	sleet := u32(Core.Precip_Type.Sleet)
	testing.expect_value(t, weather_precip_splash_count(rain, 1.0, true), u32(0))
	testing.expect_value(t, weather_precip_splash_count(u32(Core.Precip_Type.None), 1.0, false), u32(0))
	testing.expect_value(t, weather_precip_splash_count(u32(Core.Precip_Type.Snow), 1.0, false), u32(0))
	testing.expect_value(t, weather_precip_splash_count(rain, 0.10, false), u32(0))
	heavy := weather_precip_splash_count(rain, 1.0, false)
	light := weather_precip_splash_count(rain, 0.40, false)
	testing.expect_value(t, heavy, WEATHER_PRECIP_SPLASH_MAX_INSTANCES)
	testing.expect(t, light > 0 && light < heavy)
	testing.expect(t, weather_precip_splash_count(sleet, 0.60, false) > 0)
	testing.expect(t, weather_precip_splash_count(u32(Core.Precip_Type.Hail), 0.60, false) > 0)
	testing.expect_value(t, weather_precip_puddle_ripple_count(rain, 1.0, true), u32(0))
	testing.expect_value(t, weather_precip_puddle_ripple_count(u32(Core.Precip_Type.Snow), 1.0, false), u32(0))
	testing.expect_value(t, weather_precip_puddle_ripple_count(rain, 1.0, false), WEATHER_PRECIP_PUDDLE_RIPPLE_MAX_INSTANCES)
	testing.expect(t, weather_precip_puddle_ripple_count(rain, 0.40, false) > 0)
	testing.expect(t, weather_precip_splash_count(rain, 0.16, false) >= 16)
}
