package BF_GPU

import "core:math"
import "core:testing"
import Core "../../Core"
import mth "../../Core/BF_Math"

@(private)
roof_test_map :: proc() -> []f32 {
	grid := make([]f32, int(WEATHER_ROOF_CELLS * WEATHER_ROOF_CELLS))
	for &value in grid do value = WEATHER_ROOF_EMPTY
	return grid
}

@(test)
weather_roof_slope_clamps_and_follows_wind_direction :: proc(t: ^testing.T) {
	snow := Core.Day_Weather{
		precip_type    = .Snow,
		wind_speed     = 20.0,
		wind_direction = 0.0,
	}
	along_x := weather_roof_slope_for(snow)
	testing.expect(t, math.abs(along_x[0] - WEATHER_ROOF_MAX_SLOPE) < 1e-5)
	testing.expect(t, math.abs(along_x[1]) < 1e-5)

	snow.wind_direction = math.PI * 0.5
	along_z := weather_roof_slope_for(snow)
	testing.expect(t, math.abs(along_z[0]) < 1e-5)
	testing.expect(t, math.abs(along_z[1] - WEATHER_ROOF_MAX_SLOPE) < 1e-5)

	rain := Core.Day_Weather{
		precip_type    = .Rain,
		wind_speed     = 3.0,
		wind_direction = 0.0,
	}
	light_rain := weather_roof_slope_for(rain)
	testing.expect(t, math.abs(light_rain[0] - 3.0 / WEATHER_ROOF_FALL_SPEED_RAIN) < 1e-5)
}

@(test)
weather_roof_shears_boxes_and_shelters_under_roofs :: proc(t: ^testing.T) {
	grid := roof_test_map()
	defer delete(grid)
	slope := [2]f32{0.5, 0.0}
	box := mth.AABB{min = {0, 0, 0}, max = {4, 3, 4}}
	weather_roof_raster_box(grid, 0, 0, 1.0, slope, 0.0, box)

	// Downwind roof shadow reaches past the footprint; upwind does not.
	testing.expect(t, weather_roof_sheltered_cpu(grid, 0, 0, 1.0, slope, 0.0, {5.0, 0.0, 2.0}))
	testing.expect(t, !weather_roof_sheltered_cpu(grid, 0, 0, 1.0, slope, 0.0, {-1.0, 0.0, 2.0}))
	// The upwind wall blocks slanting rain at the interior floor.
	testing.expect(t, weather_roof_sheltered_cpu(grid, 0, 0, 1.0, slope, 0.0, {0.5, 0.0, 2.0}))
	// Above and on the roof stay exposed so the roof itself accumulates.
	testing.expect(t, !weather_roof_sheltered_cpu(grid, 0, 0, 1.0, slope, 0.0, {2.0, 3.5, 2.0}))
	testing.expect(t, !weather_roof_sheltered_cpu(grid, 0, 0, 1.0, slope, 0.0, {2.0, 3.0, 2.0}))
	// Outside the map window is always exposed.
	testing.expect(t, !weather_roof_sheltered_cpu(
		grid, 0, 0, 1.0, slope, 0.0, {WEATHER_ROOF_EXTENT + 4.0, 0.0, 2.0}))

	grid_zero := roof_test_map()
	defer delete(grid_zero)
	weather_roof_raster_box(grid_zero, 0, 0, 1.0, {}, 0.0, box)
	testing.expect(t, weather_roof_sheltered_cpu(grid_zero, 0, 0, 1.0, {}, 0.0, {1.0, 0.0, 2.0}))
	testing.expect(t, !weather_roof_sheltered_cpu(grid_zero, 0, 0, 1.0, {}, 0.0, {5.0, 0.0, 2.0}))
}

@(test)
weather_roof_geometry_revision_tracks_only_geometry :: proc(t: ^testing.T) {
	store: GPU_Resource_Store
	if !gpu_store_init(&store) do testing.fail(t)
	defer gpu_store_destroy(&store)

	before := store.geometry_revision
	gpu_material_register(&store, Asset_ID(1), GPU_Material{})
	testing.expect(t, store.revision > before)
	testing.expect(t, store.geometry_revision == before)
	gpu_texture_register(&store, Asset_ID(2), GPU_Texture{})
	testing.expect(t, store.revision > before)
	testing.expect(t, store.geometry_revision == before)

	gpu_model_register(&store, Asset_ID(3), GPU_Model{})
	testing.expect(t, store.geometry_revision > before)
	geo := store.geometry_revision
	gpu_mesh_register(&store, Asset_ID(4), GPU_Mesh{})
	testing.expect(t, store.geometry_revision > geo)
}

@(test)
weather_roof_scene_changes_ignore_dynamic_updates :: proc(t: ^testing.T) {
	scene: Render_Scene
	render_scene_init(&scene)
	defer render_scene_destroy(&scene)
	testing.expect(t, !weather_roof_scene_changed(&scene))

	append(&scene.instances, Render_Instance{flags = {.Live, .Dynamic}})
	append(&scene.updated, render_instance_id(0))
	testing.expect(t, !weather_roof_scene_changed(&scene))

	clear(&scene.updated)
	append(&scene.added, render_instance_id(0))
	testing.expect(t, weather_roof_scene_changed(&scene))
	clear(&scene.added)
	append(&scene.removed, Render_Removal{})
	testing.expect(t, weather_roof_scene_changed(&scene))
}
