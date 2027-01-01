// CPU-only tests for the wind-field calm probe that gates the cached dynamic
// shadow layers and mirrors FoliageWind.glsl's early-out threshold.

package BF_GPU

import "core:testing"

@(test)
wind_field_active_tracks_grid_and_macro_fallback :: proc(t: ^testing.T) {
	fc := &BF_GPU_STATE.module.frame_ctx.frame_ctx
	saved_fc := fc^
	saved_state := WIND_FIELD_STATE
	defer {
		fc^ = saved_fc
		WIND_FIELD_STATE = saved_state
	}
	WIND_FIELD_STATE = {}
	fc^ = {}
	testing.expect(t, !wind_field_active(), "zero macro wind is calm")

	fc.sky_wind_x = 0.03
	testing.expect(t, wind_field_active(), "macro fallback at or above the threshold is active")

	WIND_FIELD_STATE.initialized = true
	WIND_FIELD_STATE.addr = 1
	WIND_FIELD_STATE.max_speed = 0.01
	fc.wind_field_valid = 1
	fc.wind_field_size = WIND_FIELD_SIZE
	testing.expect(t, !wind_field_active(), "baked grid below the threshold is calm")

	WIND_FIELD_STATE.max_speed = WIND_FIELD_ACTIVE_MIN_SPEED
	testing.expect(t, wind_field_active(), "baked grid at the threshold is active")
}
