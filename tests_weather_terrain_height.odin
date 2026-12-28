package BF_GPU

import "core:math"
import "core:sync"
import "core:testing"
import Core "../../Core"

@(test)
weather_terrain_height_window_samples_tiled_source :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := 64
	width := cells + 1
	heights := make([]f32, width * width)
	defer delete(heights)
	for z in 0 ..< width {
		for x in 0 ..< width {
			heights[z * width + x] = f32(x) * 0.5 + f32(z) * 0.25 + 2.0
		}
	}
	src := Test_Tiled_Source{field = heights, cells = cells}
	src_desc := test_tiled_desc(&src, []u32{1, 2, 4}, 16)
	src_desc.origin = {100.0, 5.0, -200.0}
	mdesc := Core.Terrain_Mesh_Desc{cell_size = 1.0, source = &src_desc}
	testing.expect(t, terrain_mesh_set(&mdesc), "tiled source staged")

	_, _, _, _, _, flat_ok := terrain_mesh_height_source_info(0)
	testing.expect(t, !flat_ok, "flat height source ignores a tiled instance")
	tcells, tcell, torigin, trev, tiled_ok := terrain_mesh_height_source_tiled_info(0)
	testing.expect(t, tiled_ok, "tiled height source reported")
	testing.expect_value(t, tcells, u32(cells))
	testing.expect_value(t, tcell, f32(1.0))
	testing.expect_value(t, torigin, src_desc.origin)

	window_cells := u32(8)
	window := make([]f32, int(window_cells + 1) * int(window_cells + 1))
	defer delete(window)
	// Window origin maps to source local cell (4, 4).
	rev, ok := terrain_mesh_height_source_window_copy(0, 104.0, -196.0, 1.0, window_cells, window)
	testing.expect(t, ok, "tiled height window copied")
	testing.expect_value(t, rev, trev)
	side := int(window_cells + 1)
	testing.expect(t, math.abs(window[0] - 5.0) < 1e-4, "window corner samples local (4, 4)")
	testing.expect(t, math.abs(window[side - 1] - 9.0) < 1e-4, "window x edge samples local (12, 4)")
	testing.expect(t, math.abs(window[int(window_cells) * side + int(window_cells)] - 11.0) < 1e-4,
		"window far corner samples local (12, 12)")

	// Half-cell offsets bilinearly interpolate between source samples.
	_, ok = terrain_mesh_height_source_window_copy(0, 104.5, -196.5, 1.0, window_cells, window)
	testing.expect(t, ok, "offset tiled height window copied")
	testing.expect(t, math.abs(window[0] - 5.125) < 1e-4, "bilinear sample at half-cell offset")

	// Outside the world clamps to the edge sample.
	_, ok = terrain_mesh_height_source_window_copy(0, -500.0, -500.0, 1.0, window_cells, window)
	testing.expect(t, ok, "out-of-world tiled height window copied")
	testing.expect(t, math.abs(window[0] - 2.0) < 1e-4, "out-of-world clamps to edge height")

	_, short_ok := terrain_mesh_height_source_window_copy(0, 104.0, -196.0, 1.0, window_cells, window[:2])
	testing.expect(t, !short_ok, "short destination buffer rejected")
}
