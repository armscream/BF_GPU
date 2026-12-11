// Pins the terrain view-distance policy shared by the editor presets and the
// clipmap: the preset table, the settings round-trip, and the per-frame runtime
// config the clipmap consumes (quality off-switch and view distance).

package BF_GPU

import "core:testing"
import Core "../../Core"

@(test)
graphics_settings_terrain_quality_maps_presets :: proc(t: ^testing.T) {
	settings: Core.Graphics_Settings

	// chunk_edge = 1 makes metres == chunks, so the table is asserted exactly.
	Core.graphics_settings_set_terrain_quality(&settings, .Low, 1.0)
	testing.expect_value(t, settings.terrain_quality, Core.Terrain_Quality.Low)
	testing.expect_value(t, settings.terrain_lod0_chunks, f32(0.25))
	testing.expect_value(t, settings.terrain_lod_count, u32(5))
	testing.expect_value(t, settings.terrain_view_distance, f32(4))
	testing.expect_value(t, settings.fog_max_distance, f32(4))

	Core.graphics_settings_set_terrain_quality(&settings, .Medium, 1.0)
	testing.expect_value(t, settings.terrain_lod0_chunks, f32(0.5))
	testing.expect_value(t, settings.terrain_view_distance, f32(6))
	testing.expect_value(t, settings.terrain_lod_count, u32(6))

	Core.graphics_settings_set_terrain_quality(&settings, .High, 1.0)
	testing.expect_value(t, settings.terrain_lod0_chunks, f32(0.5))
	testing.expect_value(t, settings.terrain_view_distance, f32(16))
	testing.expect_value(t, settings.terrain_lod_count, u32(7))

	Core.graphics_settings_set_terrain_quality(&settings, .Off, 1.0)
	testing.expect_value(t, settings.terrain_lod0_chunks, f32(0))
	testing.expect_value(t, settings.terrain_lod_count, u32(0))
	testing.expect_value(t, settings.terrain_view_distance, f32(0))

	// .Custom leaves the manual fields alone.
	Core.graphics_settings_set_terrain_quality(&settings, .High, 1.0)
	settings.terrain_lod0_chunks = 3
	Core.graphics_settings_set_terrain_quality(&settings, .Custom, 1.0)
	testing.expect_value(t, settings.terrain_quality, Core.Terrain_Quality.Custom)
	testing.expect_value(t, settings.terrain_lod0_chunks, f32(3))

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
	rt.terrain_lod0_chunks   = 2
	rt.terrain_lod_count     = 4

	gs := graphics_settings_from_runtime(rt, true)
	testing.expect_value(t, gs.terrain_quality, Core.Terrain_Quality.Medium)
	testing.expect_value(t, gs.terrain_view_distance, f32(1536))
	testing.expect_value(t, gs.terrain_lod0_chunks, f32(2))
	testing.expect_value(t, gs.terrain_lod_count, u32(4))

	restored := graphics_settings_to_runtime(gs, base)
	testing.expect_value(t, restored.terrain_quality, rt.terrain_quality)
	testing.expect_value(t, restored.terrain_view_distance, rt.terrain_view_distance)
	testing.expect_value(t, restored.terrain_lod0_chunks, rt.terrain_lod0_chunks)
	testing.expect_value(t, restored.terrain_lod_count, rt.terrain_lod_count)
	testing.expect_value(t, restored.mesh_shaders, base.mesh_shaders)
}

// The clipmap reads only the quality off-switch and view distance from runtime
// settings; the per-tile LOD fields stay in settings for the editor.
@(test)
terrain_runtime_config_maps_settings :: proc(t: ^testing.T) {
	settings := GPU_Runtime_Settings {
		terrain_quality       = u8(Core.Terrain_Quality.Low),
		terrain_view_distance = 1024,
		terrain_lod0_chunks   = 1,
		terrain_lod_count     = 4,
	}
	cfg := terrain_runtime_config(&settings)
	testing.expect(t, !cfg.hidden)
	testing.expect_value(t, cfg.view_distance, f32(1024))

	settings.terrain_quality = u8(Core.Terrain_Quality.Off)
	hidden := terrain_runtime_config(&settings)
	testing.expect(t, hidden.hidden)

	// An unconfigured runtime draws nothing hidden and disables the distance cull.
	empty := terrain_runtime_config(&GPU_Runtime_Settings{})
	testing.expect(t, !empty.hidden)
	testing.expect_value(t, empty.view_distance, f32(0))
}
