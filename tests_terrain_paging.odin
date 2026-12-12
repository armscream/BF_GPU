// Pins the runtime-generated CDLOD tile grid: the shared per-LOD index template,
// the fixed tile partition with height bounds, and the public set/clear path.
// The editor now publishes only a height field; these are the descriptors the
// paged renderer streams and culls.

package BF_GPU

import "core:sync"
import "core:testing"
import Core "../../Core"

@(private)
TEST_TERRAIN_PAGING_MUTEX: sync.Mutex

@(private)
terrain_test_ramp :: proc(width, x, z: int) -> f32 {
	return f32(x) + f32(z) * 1000
}

@(private)
terrain_test_desc :: proc(cells: u32, cell: f32) -> (desc: Core.Terrain_Mesh_Desc, heights: []f32) {
	width := int(cells) + 1
	heights = make([]f32, width * width)
	for z in 0 ..< width {
		for x in 0 ..< width {
			heights[z * width + x] = terrain_test_ramp(width, x, z)
		}
	}
	desc = Core.Terrain_Mesh_Desc {
		heights      = raw_data(heights),
		height_width = u32(width),
		cell_size    = cell,
		lod_distance = 128,
		auto_lod     = true,
	}
	return
}

// Every LOD template is a regular grid of (64/step) quads per axis, laid out
// contiguously so a chunk can name its range with first_index/index_count.
@(test)
terrain_lod_template_counts :: proc(t: ^testing.T) {
	indices, tpl := terrain_grid_build_template(context.allocator)
	defer delete(indices, context.allocator)

	q := int(TERRAIN_TILE_CELLS)
	total := 0
	for l in 0 ..< TERRAIN_MESH_LOD_COUNT {
		seg := q >> uint(l)
		expect := u32(seg * seg * 6)
		testing.expect_value(t, tpl.index_count[l], expect)
		testing.expect_value(t, tpl.first_index[l], u32(total))
		total += int(expect)
	}
	testing.expect_value(t, len(indices), total)
	testing.expect(t, total <= int(TERRAIN_INDEX_CAP), "template fits the index cap")

	for l in 0 ..< TERRAIN_MESH_LOD_COUNT {
		cols := (q >> uint(l)) + 1
		maxv := u32(cols * cols)
		start := int(tpl.first_index[l])
		for i in start ..< start + int(tpl.index_count[l]) {
			testing.expectf(t, indices[i] < maxv, "lod %d index %d >= %d", l, indices[i], maxv)
		}
	}
}

// The tile partition covers the authored square exactly; each tile carries its
// height bounds (including the far edge row/col the step-1 grid renders) and the
// shared template ranges.
@(test)
terrain_grid_chunks_partition_and_bound :: proc(t: ^testing.T) {
	indices, tpl := terrain_grid_build_template(context.allocator)
	defer delete(indices, context.allocator)

	cells := 130
	width := cells + 1
	heights := make([]f32, width * width)
	defer delete(heights)
	for z in 0 ..< width {
		for x in 0 ..< width {
			heights[z * width + x] = terrain_test_ramp(width, x, z)
		}
	}

	tile_cells := int(TERRAIN_TILE_CELLS)
	tile_axis := (cells + tile_cells - 1) / tile_cells
	chunks := terrain_grid_build_chunks(heights, width, cells, tile_cells, tile_axis, tpl, context.allocator)
	defer delete(chunks)

	testing.expect_value(t, len(chunks), tile_axis * tile_axis)
	for tz in 0 ..< tile_axis {
		for tx in 0 ..< tile_axis {
			c := &chunks[tz * tile_axis + tx]
			testing.expect_value(t, c.coord, [2]i32{i32(tx), i32(tz)})
			ox := tx * tile_cells
			oz := tz * tile_cells
			ex := min(tile_cells, cells - ox)
			ez := min(tile_cells, cells - oz)
			testing.expect_value(t, c.size, [2]u32{u32(ex), u32(ez)})
			testing.expect_value(t, c.first_index, tpl.first_index)
			testing.expect_value(t, c.index_count, tpl.index_count)

			min_y := f32(1e30)
			max_y := f32(-1e30)
			for lz in 0 ..< ez + 1 {
				for lx in 0 ..< ex + 1 {
					h := heights[(oz + lz) * width + ox + lx]
					min_y = min(min_y, h)
					max_y = max(max_y, h)
				}
			}
			testing.expect_value(t, c.min_y, min_y)
			testing.expect_value(t, c.max_y, max_y)
		}
	}
}

// terrain_mesh_set derives the tile list and index template from the height
// field, makes the instance active, and clear resets it.
@(test)
terrain_mesh_set_builds_and_clears :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(130)
	desc, heights := terrain_test_desc(cells, 1)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")
	testing.expect(t, terrain_mesh_active(), "terrain active")

	tile_axis := (int(cells) + int(TERRAIN_TILE_CELLS) - 1) / int(TERRAIN_TILE_CELLS)
	sync.mutex_lock(&TERRAIN_MESH.lock)
	testing.expect_value(t, TERRAIN_MESH.chunk_count, tile_axis * tile_axis)
	testing.expect_value(t, TERRAIN_MESH.tile_axis, tile_axis)
	testing.expect_value(t, TERRAIN_MESH.cells, cells)
	testing.expect(t, TERRAIN_MESH.index_count > 0, "index template built")
	sync.mutex_unlock(&TERRAIN_MESH.lock)

	// The region-indexed ABI accepts only instance 0 in the single-instance mode.
	testing.expect(t, terrain_mesh_set_at(0, &desc))
	testing.expect(t, !terrain_mesh_set_at(1, &desc))

	terrain_mesh_clear()
	testing.expect(t, !terrain_mesh_active(), "cleared")
}
