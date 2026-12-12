// Pins the terrain view-distance policy and the CPU distance/LOD helpers the
// paged CDLOD renderer relies on: the preset view distance, the nearest-point
// AABB distance, the doubling LOD bands and the hysteresis dead band.

package BF_GPU

import "core:math"
import "core:testing"
import Core "../../Core"
import mth "../../Core/BF_Math"

@(test)
graphics_settings_terrain_quality_maps_presets :: proc(t: ^testing.T) {
	settings: Core.Graphics_Settings

	// chunk_edge = 1 makes metres == chunks, so the table is asserted exactly.
	Core.graphics_settings_set_terrain_quality(&settings, .Low, 1.0)
	testing.expect_value(t, settings.terrain_quality, Core.Terrain_Quality.Low)
	testing.expect_value(t, settings.terrain_view_distance, f32(4))
	testing.expect_value(t, settings.fog_max_distance, f32(4))

	Core.graphics_settings_set_terrain_quality(&settings, .Medium, 1.0)
	testing.expect_value(t, settings.terrain_view_distance, f32(6))

	Core.graphics_settings_set_terrain_quality(&settings, .High, 1.0)
	testing.expect_value(t, settings.terrain_view_distance, f32(16))

	Core.graphics_settings_set_terrain_quality(&settings, .Off, 1.0)
	testing.expect_value(t, settings.terrain_view_distance, f32(0))

	// .Custom leaves the manual field alone.
	Core.graphics_settings_set_terrain_quality(&settings, .High, 1.0)
	settings.terrain_view_distance = 123
	Core.graphics_settings_set_terrain_quality(&settings, .Custom, 1.0)
	testing.expect_value(t, settings.terrain_quality, Core.Terrain_Quality.Custom)
	testing.expect_value(t, settings.terrain_view_distance, f32(123))

	// A caller without a chunk edge gets the documented fallback.
	Core.graphics_settings_set_terrain_quality(&settings, .Low, 0)
	testing.expect_value(
		t, settings.terrain_view_distance,
		f32(4) * Core.TERRAIN_QUALITY_DEFAULT_CHUNK_EDGE,
	)
}

@(test)
graphics_settings_terrain_quality_round_trips :: proc(t: ^testing.T) {
	base := GPU_Runtime_Settings {
		mesh_shaders = true,
	}
	rt := base
	rt.terrain_quality       = u8(Core.Terrain_Quality.Medium)
	rt.terrain_view_distance = 1536

	gs := graphics_settings_from_runtime(rt, true)
	testing.expect_value(t, gs.terrain_quality, Core.Terrain_Quality.Medium)
	testing.expect_value(t, gs.terrain_view_distance, f32(1536))

	restored := graphics_settings_to_runtime(gs, base)
	testing.expect_value(t, restored.terrain_quality, rt.terrain_quality)
	testing.expect_value(t, restored.terrain_view_distance, rt.terrain_view_distance)
	testing.expect_value(t, restored.mesh_shaders, base.mesh_shaders)
}

@(test)
terrain_distance_to_aabb_is_nearest_point :: proc(t: ^testing.T) {
	eye := mth.Vec3{0, 0, 0}
	bmin := mth.Vec3{10, 0, 10}
	bmax := mth.Vec3{20, 4, 20}
	testing.expect(t, math.abs(terrain_distance_to_aabb(eye, bmin, bmax) - math.sqrt(f32(200))) < 1e-4)

	// Eye projected onto the box face is the distance to that plane.
	testing.expect_value(t, terrain_distance_to_aabb(mth.Vec3{5, 0, 15}, bmin, bmax), f32(5))

	// Eye inside the box is zero.
	testing.expect_value(t, terrain_distance_to_aabb(mth.Vec3{15, 2, 15}, bmin, bmax), f32(0))
}

@(test)
terrain_lod_from_distance_uses_doubling_bands :: proc(t: ^testing.T) {
	lod0 := f32(10)
	count := 4
	testing.expect_value(t, terrain_lod_from_distance(5, lod0, count), 0)
	testing.expect_value(t, terrain_lod_from_distance(10, lod0, count), 0)
	testing.expect_value(t, terrain_lod_from_distance(10.001, lod0, count), 1)
	testing.expect_value(t, terrain_lod_from_distance(20, lod0, count), 1)
	testing.expect_value(t, terrain_lod_from_distance(20.001, lod0, count), 2)
	testing.expect_value(t, terrain_lod_from_distance(40, lod0, count), 2)
	testing.expect_value(t, terrain_lod_from_distance(40.001, lod0, count), 3)
	testing.expect_value(t, terrain_lod_from_distance(10000, lod0, count), 3)
}

@(test)
terrain_lod_hysteresis_prevents_boundary_flicker :: proc(t: ^testing.T) {
	lod0 := f32(10)
	count := 4
	band := TERRAIN_LOD_HYSTERESIS

	// Coarsening from LOD0 needs to clear 10 * 1.1.
	testing.expect_value(t, terrain_lod_with_hysteresis(10.5, lod0, 0, count, band), 0)
	testing.expect_value(t, terrain_lod_with_hysteresis(11.5, lod0, 0, count, band), 1)

	// Refining from LOD1 needs to drop below 10 * 0.9.
	testing.expect_value(t, terrain_lod_with_hysteresis(9.5, lod0, 1, count, band), 1)
	testing.expect_value(t, terrain_lod_with_hysteresis(8.5, lod0, 1, count, band), 0)

	// A large jump still moves only one level per call.
	testing.expect_value(t, terrain_lod_with_hysteresis(1000, lod0, 0, count, band), 1)
	testing.expect_value(t, terrain_lod_with_hysteresis(0, lod0, 3, count, band), 2)

	// No band returns the raw level.
	testing.expect_value(t, terrain_lod_with_hysteresis(11.5, lod0, 0, count, 0), 1)
}

@(test)
terrain_runtime_config_maps_settings :: proc(t: ^testing.T) {
	settings := GPU_Runtime_Settings {
		terrain_quality       = u8(Core.Terrain_Quality.Low),
		terrain_view_distance = 1024,
	}
	cfg := terrain_runtime_config(&settings)
	testing.expect(t, !cfg.hidden)
	// The runtime settings carry only view distance now: LOD comes from the
	// authored lod_distance, so there is no runtime LOD override.
	testing.expect(t, !cfg.use_runtime)
	testing.expect_value(t, cfg.view_distance, f32(1024))
	testing.expect_value(t, cfg.lod0_chunks, f32(0))
	testing.expect_value(t, cfg.lod_count, u32(TERRAIN_MESH_LOD_COUNT))

	settings.terrain_quality = u8(Core.Terrain_Quality.Off)
	hidden := terrain_runtime_config(&settings)
	testing.expect(t, hidden.hidden)
	testing.expect(t, !hidden.use_runtime)

	empty := terrain_runtime_config(&GPU_Runtime_Settings{})
	testing.expect(t, !empty.use_runtime)
	testing.expect(t, !empty.hidden)
	testing.expect_value(t, empty.lod_count, u32(TERRAIN_MESH_LOD_COUNT))
}
