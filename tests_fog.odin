// BF_GPU/tests_fog.odin
//
// CPU-only fog tests: the placed fog volume parameter packing must match the
// FogVolume.params layout the froxel and analytic fog shaders read.

package BF_GPU

import "core:testing"
import "../../Core"

@(test)
fog_volume_pack_params_clamps_anisotropy_and_sets_flags :: proc(t: ^testing.T) {
	packed := fog_volume_pack_params(0.6, false)
	testing.expect_value(t, packed, [4]f32{1.0, 0.6, 0.0, 0.0})
	packed = fog_volume_pack_params(2.0, true)
	testing.expect_value(t, packed, [4]f32{1.0, 0.95, 1.0, 0.0})
	packed = fog_volume_pack_params(-3.0, false)
	testing.expect_value(t, packed, [4]f32{1.0, -0.95, 0.0, 0.0})
	// The default anisotropy matches the global fog default so newly authored
	// volumes behave like the height fog until tuned.
	testing.expect_value(
		t, fog_volume_pack_params(Core.FOG_ANISOTROPY_DEFAULT, false)[1], f32(0.6))
}

@(test)
froxel_medium_gates_on_resolvable_terms :: proc(t: ^testing.T) {
	fc: Gpu_Frame_Global_Context
	testing.expect(t, !froxel_medium_wanted(&fc), "empty frame needs no froxel grid")

	// Base height fog and aerosol shafts are consumed while height_fog_blend < 1.
	fc.fog_density = 0.02
	fc.fog_density_scale = 1.0
	fc.fog_height_fog_blend = 0.0
	testing.expect(t, froxel_medium_wanted(&fc))
	fc.fog_height_fog_blend = 1.0
	testing.expect(t, !froxel_medium_wanted(&fc), "blend 1 leaves the grid empty")
	fc.fog_density = 0.0
	fc.fog_height_fog_blend = 0.0
	fc.sky_haze = 0.5
	testing.expect(t, froxel_medium_wanted(&fc))
	fc.fog_height_fog_blend = 1.0
	testing.expect(t, !froxel_medium_wanted(&fc), "aerosol is split by 1 - blend too")

	// Placed volumes are always spatial, even when height fog is analytic.
	fc.fog_volume_count = 1
	testing.expect(t, froxel_medium_wanted(&fc))
	fc.fog_volume_count = 0
	fc.sky_haze = 0.0

	// Weather media use the same 0.001 threshold as the shaders.
	fc.weather_drift_intensity = 0.0005
	testing.expect(t, !froxel_medium_wanted(&fc))
	fc.weather_drift_intensity = 0.002
	testing.expect(t, froxel_medium_wanted(&fc))
	fc.weather_drift_intensity = 0.0
	fc.weather_squall = 0.0005
	testing.expect(t, !froxel_medium_wanted(&fc))
	fc.weather_squall = 0.002
	testing.expect(t, froxel_medium_wanted(&fc))
	fc.weather_squall = 0.0
}

@(test)
froxel_rain_spray_requires_rain_and_wind :: proc(t: ^testing.T) {
	fc: Gpu_Frame_Global_Context
	fc.weather_precip_type = u32(Core.Precip_Type.Rain)
	fc.weather_precip_intensity = 0.5
	fc.sky_wind_x = 1.0
	fc.sky_wind_z = 0.0
	testing.expect(t, !froxel_rain_spray_active(&fc), "calm rain does not spray")
	testing.expect(t, !froxel_medium_wanted(&fc), "rain spray is the only medium here")

	fc.sky_wind_x = 3.0
	testing.expect(t, froxel_rain_spray_active(&fc))
	testing.expect(t, froxel_medium_wanted(&fc))

	fc.weather_precip_type = u32(Core.Precip_Type.Snow)
	testing.expect(t, !froxel_rain_spray_active(&fc), "snow is not rain spray")
	fc.weather_precip_type = u32(Core.Precip_Type.Sleet)
	testing.expect(t, froxel_rain_spray_active(&fc))
	fc.weather_precip_intensity = 0.0005
	testing.expect(t, !froxel_rain_spray_active(&fc))
}
