// BF_GPU/Fog.odin
//
// CPU mirror of the analytic height-fog integral the composite evaluates.
// Pure functions so tests can pin the optical-depth and phase math without a
// device; the shader keeps the same formulation.

package BF_GPU

import "core:math"

// Henyey-Greenstein phase normalisation. g = 0 reduces to the isotropic
// 1 / (4π) value.
FOG_PHASE_FOUR_PI :: f32(4.0 * math.PI)

fog_density_at_height :: proc(density, falloff, base_height, y: f32) -> f32 {
	return density * math.exp(-falloff * (y - base_height))
}

// Optical depth from the camera to `distance` along a ray with vertical
// direction `ray_dir_y`. Fog only accumulates beyond `fog_start`, and the
// integration stops at `max_distance` (0 means the full distance).
fog_optical_depth :: proc(
	camera_y, ray_dir_y, distance,
	density, falloff, base_height, fog_start, max_distance: f32,
) -> f32 {
	if !(density > 0.0) || !(distance > 0.0) do return 0.0
	t0 := max(fog_start, 0.0)
	t1 := distance
	if max_distance > 0.0 do t1 = min(t1, max_distance)
	if !(t1 > t0) do return 0.0

	span := t1 - t0
	density0 := fog_density_at_height(density, falloff, base_height, camera_y + ray_dir_y * t0)
	k := falloff * ray_dir_y
	if abs(k) < 1e-6 do return density0 * span
	return density0 * (1.0 - math.exp(-k * span)) / k
}

fog_transmittance :: proc(optical_depth: f32) -> f32 {
	return math.exp(-max(optical_depth, 0.0))
}

fog_phase_henyey_greenstein :: proc(cos_theta, anisotropy: f32) -> f32 {
	g := clamp(anisotropy, -0.95, 0.95)
	denom := max(1.0 + g * g - 2.0 * g * cos_theta, 1.0e-4)
	return (1.0 - g * g) / (FOG_PHASE_FOUR_PI * math.pow(denom, 1.5))
}
