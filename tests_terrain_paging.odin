// Pins the camera-centred geometry clipmap and the multi-instance terrain
// renderer: the shared tile index template, per-level height blocks sampled from
// the authored source (with edge clamping), the watertight nesting of each
// level's hole with the finer level's outer square, the per-tile chunks the cull
// consumes, the camera cell snap, the view-distance level drop, and independent
// per-instance state.

package BF_GPU

import "core:sync"
import "core:testing"
import Core "../../Core"

// The clipmap tests mutate package-global terrain state, so they must not run
// concurrently with each other (or the decal tests) under the parallel runner.
@(private)
TEST_TERRAIN_PAGING_MUTEX: sync.Mutex

// testclip_desc builds a desc over a square height grid filled by the callback.
// The renderer derives topology, so indices/chunks are left empty.
@(private)
testclip_desc :: proc(cells: u32, cell: f32, fill: proc(width, x, z: int) -> f32) -> (
	desc: Core.Terrain_Mesh_Desc,
	heights: []f32,
) {
	width := int(cells) + 1
	heights = make([]f32, width * width)
	for z in 0 ..< width {
		for x in 0 ..< width {
			heights[z * width + x] = fill(width, x, z)
		}
	}
	desc = Core.Terrain_Mesh_Desc {
		heights      = raw_data(heights),
		height_width = u32(width),
		cell_size    = cell,
		lod_distance = 64,
		auto_lod     = true,
	}
	return
}

@(private)
testclip_ramp :: proc(width, x, z: int) -> f32 {
	return f32(x) + f32(z) * 1000.0
}

@(private)
testclip_flat :: proc(width, x, z: int) -> f32 {
	return 0
}

// testclip_shared_vertex asserts that the fine level's grid vertex at local
// (lx,lz) and the coincident coarse level vertex read the same authored height.
@(private)
testclip_shared_vertex :: proc(
	t: ^testing.T,
	clip: ^Terrain_Clip_State,
	fine, coarse: ^Terrain_Cull_Chunk,
	width, lx, lz: int,
) {
	wx := int(fine.page[1]) + lx * int(fine.step)
	wz := int(fine.page[2]) + lz * int(fine.step)
	clx := (wx - int(coarse.page[1])) / int(coarse.step)
	clz := (wz - int(coarse.page[2])) / int(coarse.step)
	fine_base := int(fine.page[0])
	coarse_base := int(coarse.page[0])
	fh := clip.blocks[fine_base + lz * width + lx]
	ch := clip.blocks[coarse_base + clz * width + clx]
	testing.expectf(
		t, fh == ch,
		"shared vertex (%d,%d) world (%d,%d): fine %v != coarse %v",
		lx, lz, wx, wz, fh, ch,
	)
}

// testclip_level_chunk returns the first chunk of a level. The build emits the
// top-left tile first, so its coord is the level's grid origin and its page is
// the level's shared height block.
@(private)
testclip_level_chunk :: proc(clip: ^Terrain_Clip_State, level: int) -> ^Terrain_Cull_Chunk {
	want := u32(1 << uint(level))
	for i in 0 ..< int(clip.chunk_count) {
		if clip.chunks[i].step == want do return &clip.chunks[i]
	}
	return nil
}

// testclip_tiles_total is the number of chunks a clipmap with `levels` present
// levels emits: a full tile block for level 0 and an annulus (the central tile
// block removed) for every coarser level.
@(private)
testclip_tiles_total :: proc(levels: int) -> u32 {
	tiles := TERRAIN_CLIP_TILES * TERRAIN_CLIP_TILES
	ring := tiles - (TERRAIN_CLIP_TILES / 2) * (TERRAIN_CLIP_TILES / 2)
	return u32(tiles + max(levels - 1, 0) * ring)
}

// The shared tile index template: one TERRAIN_CLIP_TILE_QUADS x TERRAIN_CLIP_TILE_QUADS
// quad grid reused by every tile of every level.
@(test)
terrain_clip_index_templates :: proc(t: ^testing.T) {
	indices, count := terrain_clip_build_indices(context.allocator)
	defer delete(indices, context.allocator)

	tile_quads := int(TERRAIN_CLIP_TILE_QUADS)
	testing.expect_value(t, len(indices), int(TERRAIN_INDEX_CAP))
	testing.expect_value(t, count, u32(tile_quads * tile_quads * 6))
	testing.expect_value(t, int(count), len(indices))

	// Every index addresses the shared tile vertex grid.
	cols := int(TERRAIN_CLIP_TILE_COLS)
	max_vertex := u32(cols * cols)
	for idx, i in indices {
		testing.expectf(t, idx < max_vertex, "index %d -> %d >= %d", i, idx, max_vertex)
	}
}

// Each level's height block samples the authored source at its own step with
// edge clamping, and carries the right index template and grid size.
@(test)
terrain_clip_blocks_match_source :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(512)
	desc, heights := testclip_desc(cells, 2, testclip_ramp)
	defer delete(heights)

	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")
	// eye in cell (128,128): 256 m at 2 m cells.
	terrain_clip_update_at(0, 256, 256, 0)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	clip := &TERRAIN_MESHES[0].clip
	testing.expect(t, clip.valid, "clipmap valid")
	testing.expect_value(t, clip.chunk_count, testclip_tiles_total(TERRAIN_CLIP_LEVELS))
	testing.expect_value(t, clip.level_count, u32(TERRAIN_CLIP_LEVELS))
	testing.expect_value(t, clip.center_cell, [2]i32{128, 128})

	width := int(TERRAIN_CLIP_WIDTH)
	tile_quads := int(TERRAIN_CLIP_TILE_QUADS)
	for l in 0 ..< int(TERRAIN_CLIP_LEVELS) {
		chunk := testclip_level_chunk(clip, l)
		if chunk == nil {
			testing.fail_now(t, "missing level chunk")
		}
		base := int(chunk.page[0])
		step := int(chunk.step)
		testing.expect_value(t, chunk.step, u32(1 << uint(l)))
		testing.expect_value(t, chunk.segments, u32(tile_quads))
		testing.expect_value(t, chunk.first_index, u32(0))
		testing.expect_value(t, chunk.index_count, clip.index_count)

		for lz in 0 ..< width {
			for lx in 0 ..< width {
				wx := int(chunk.page[1]) + lx * step
				wz := int(chunk.page[2]) + lz * step
				ex := clamp(wx, 0, int(cells))
				ez := clamp(wz, 0, int(cells))
				expect := testclip_ramp(0, ex, ez)
				got := clip.blocks[base + lz * width + lx]
				testing.expectf(
					t, got == expect,
					"level %d sample (%d,%d) = %v, want %v", l, lx, lz, got, expect,
				)
			}
		}
	}
}

// Each coarser level's hole is exactly the finer level's full square, and the
// shared boundary samples the same authored heights through both blocks, so the
// nested levels stay watertight.
@(test)
terrain_clip_hole_matches_finer_square :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(512)
	desc, heights := testclip_desc(cells, 1, testclip_ramp)
	defer delete(heights)

	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")
	terrain_clip_update_at(0, 200, 200, 0)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	clip := &TERRAIN_MESHES[0].clip
	testing.expect_value(t, clip.chunk_count, testclip_tiles_total(TERRAIN_CLIP_LEVELS))

	g := int(TERRAIN_CLIP_GRID)
	apron := int(TERRAIN_CLIP_APRON)
	width := int(TERRAIN_CLIP_WIDTH)
	for l in 0 ..< int(TERRAIN_CLIP_LEVELS) - 1 {
		fine := testclip_level_chunk(clip, l)
		coarse := testclip_level_chunk(clip, l + 1)
		if fine == nil || coarse == nil {
			testing.fail_now(t, "missing level chunk")
		}

		// The fine square fills the coarse hole: same origin offset by a quarter
		// of the coarse level span, and half the step.
		offset := i32(g * int(fine.step) / 2)
		testing.expect_value(t, fine.coord, coarse.coord + [2]i32{offset, offset})
		testing.expect_value(t, fine.step, coarse.step / 2)

		// Every even fine-grid vertex on the outer ring coincides with a coarse
		// vertex; both blocks must read the same authored height there.
		for v in 0 ..= g {
			if v % 2 != 0 do continue
			testclip_shared_vertex(t, clip, fine, coarse, width, apron + v, apron)
			testclip_shared_vertex(t, clip, fine, coarse, width, apron + v, apron + g)
			testclip_shared_vertex(t, clip, fine, coarse, width, apron, apron + v)
			testclip_shared_vertex(t, clip, fine, coarse, width, apron + g, apron + v)
		}
	}
}

// The clipmap centre snaps to the coarse recentre quantum (TERRAIN_CLIP_SNAP),
// and only crossing a quantum boundary rebuilds it. That keeps the near level
// lattices invariant while the camera moves within a quantum.
@(test)
terrain_clip_center_snaps_to_quantum :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	desc, heights := testclip_desc(1024, 1, testclip_flat)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	terrain_clip_update_at(0, 99, 200, 0)
	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	testing.expect_value(t, TERRAIN_MESHES[0].clip.center_cell, [2]i32{96, 200})
	generation := TERRAIN_MESHES[0].clip.build_generation
	sync.mutex_unlock(&TERRAIN_MESHES[0].lock)

	// Still inside the same quantum: no rebuild.
	terrain_clip_update_at(0, 99.9, 200, 0)
	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	testing.expect_value(t, TERRAIN_MESHES[0].clip.center_cell, [2]i32{96, 200})
	testing.expect_value(t, TERRAIN_MESHES[0].clip.build_generation, generation)
	sync.mutex_unlock(&TERRAIN_MESHES[0].lock)

	// Cross the quantum midpoint: the centre advances one quantum and rebuilds.
	terrain_clip_update_at(0, 100.1, 200, 0)
	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	testing.expect_value(t, TERRAIN_MESHES[0].clip.center_cell, [2]i32{104, 200})
	testing.expect(t, TERRAIN_MESHES[0].clip.build_generation > generation, "rebuild on quantum cross")
	sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
}

// A view distance drops the coarser levels whose annulus begins beyond it, while
// level 0 is always kept so the near field is never empty.
@(test)
terrain_clip_view_distance_drops_levels :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(4096)
	desc, heights := testclip_desc(cells, 1, testclip_flat)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	// Level l >= 1 has annulus inner radius (GRID/4) * 2^l metres. At l=1 that is
	// 32 m, at l=2 64 m, at l=3 128 m.
	terrain_clip_update_at(0, 2048, 2048, 100)
	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	// Keep levels 0 (always), 1 (32 < 100), 2 (64 < 100); drop 3 (128 >= 100).
	testing.expect_value(t, TERRAIN_MESHES[0].clip.chunk_count, testclip_tiles_total(3))
	testing.expect_value(t, TERRAIN_MESHES[0].clip.level_count, u32(3))
	sync.mutex_unlock(&TERRAIN_MESHES[0].lock)

	// A view distance below level 1's inner radius leaves only level 0.
	terrain_clip_update_at(0, 2048, 2048, 10)
	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	testing.expect_value(t, TERRAIN_MESHES[0].clip.chunk_count, testclip_tiles_total(1))
	testing.expect_value(t, TERRAIN_MESHES[0].clip.level_count, u32(1))
	sync.mutex_unlock(&TERRAIN_MESHES[0].lock)

	// A disabled distance cull keeps every level.
	terrain_clip_update_at(0, 2048, 2048, 0)
	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	testing.expect_value(
		t, TERRAIN_MESHES[0].clip.chunk_count, testclip_tiles_total(TERRAIN_CLIP_LEVELS),
	)
	testing.expect_value(t, TERRAIN_MESHES[0].clip.level_count, u32(TERRAIN_CLIP_LEVELS))
	sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
}

// When the clipmap extends past the authored grid, the outer levels clamp to the
// edge heights instead of exposing a hole.
@(test)
terrain_clip_clamps_at_world_edge :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(256)
	desc, heights := testclip_desc(cells, 1, testclip_ramp)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	// Centre on the (0,0) corner so every outer block starts at a negative cell.
	terrain_clip_update_at(0, 0, 0, 0)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	clip := &TERRAIN_MESHES[0].clip
	testing.expect_value(t, clip.center_cell, [2]i32{0, 0})
	width := int(TERRAIN_CLIP_WIDTH)

	// Level 0 still samples the true corner at its first grid vertex.
	level0 := testclip_level_chunk(clip, 0)
	if level0 == nil {
		testing.fail_now(t, "missing level 0")
	}
	base0 := int(level0.page[0])
	apron := int(TERRAIN_CLIP_APRON)
	testing.expect_value(
		t, clip.blocks[base0 + apron * width + apron], testclip_ramp(0, 0, 0),
	)

	// The coarsest level's block origin is far outside the grid; every sample
	// clamps to a real edge height, and the far corner reads the world edge.
	last := testclip_level_chunk(clip, int(TERRAIN_CLIP_LEVELS) - 1)
	if last == nil {
		testing.fail_now(t, "missing last level")
	}
	base := int(last.page[0])
	testing.expect_value(t, clip.blocks[base], testclip_ramp(0, 0, 0))
	testing.expect_value(
		t, clip.blocks[base + (width - 1) * width + (width - 1)],
		testclip_ramp(0, int(cells), int(cells)),
	)
}

// The page-inspector snapshot aggregates every instance's present levels into the
// resident set.
@(test)
terrain_stats_reports_clipmap :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(512)
	desc, heights := testclip_desc(cells, 1, testclip_flat)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")
	terrain_clip_update_at(0, 256, 256, 0)

	stats: Core.Terrain_Stats
	terrain_mesh_stats(&stats)
	total := testclip_tiles_total(TERRAIN_CLIP_LEVELS)
	testing.expect_value(t, stats.resident_pages, u32(TERRAIN_CLIP_LEVELS))
	testing.expect_value(t, stats.page_cap, u32(TERRAIN_MAX_INSTANCES * TERRAIN_CLIP_LEVELS))
	testing.expect_value(t, stats.resident_chunks, total)
	testing.expect_value(t, stats.lod_count, u32(TERRAIN_CLIP_LEVELS))
	testing.expect_value(t, stats.page_bytes, u64(TERRAIN_CLIP_SAMPLES) * u64(size_of(f32)))
	testing.expect_value(
		t, stats.resident_bytes, stats.page_bytes * u64(TERRAIN_CLIP_LEVELS),
	)
}

// terrain_clip_height_cell clamps both axes at the world edge.
@(test)
terrain_clip_height_cell_clamps :: proc(t: ^testing.T) {
	width := 5
	cells := width - 1
	h := make([]f32, width * width)
	defer delete(h)
	for z in 0 ..< width {
		for x in 0 ..< width {
			h[z * width + x] = f32(z * width + x)
		}
	}
	testing.expect_value(t, terrain_clip_height_cell(h, cells, -3, -3), h[0])
	testing.expect_value(t, terrain_clip_height_cell(h, cells, 99, 99), h[len(h) - 1])
	testing.expect_value(t, terrain_clip_height_cell(h, cells, 2, 3), h[3 * width + 2])
}

// The clipmap never produces more levels than the cull cap and all levels carry
// non-degenerate bounds derived from the authored heights.
@(test)
terrain_clip_bounds_are_ordered :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(512)
	desc, heights := testclip_desc(cells, 1, testclip_ramp)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")
	terrain_clip_update_at(0, 256, 256, 0)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	clip := &TERRAIN_MESHES[0].clip
	testing.expect(t, int(clip.chunk_count) <= TERRAIN_CHUNK_CAP, "chunk cap respected")
	tile_quads := int(TERRAIN_CLIP_TILE_QUADS)
	width := int(TERRAIN_CLIP_WIDTH)
	for l in 0 ..< int(clip.chunk_count) {
		chunk := &clip.chunks[l]
		testing.expectf(t, chunk.min_y <= chunk.max_y, "chunk %d bounds %v..%v", l, chunk.min_y, chunk.max_y)
		testing.expectf(t, chunk.morph_high >= chunk.morph_low, "chunk %d morph band", l)
		// Height bounds enclose every vertex in the tile's drawn grid.
		base := int(chunk.page[0])
		blx := (int(chunk.coord[0]) - int(chunk.page[1])) / int(chunk.step)
		blz := (int(chunk.coord[1]) - int(chunk.page[2])) / int(chunk.step)
		for lz in blz ..< blz + tile_quads + 1 {
			for lx in blx ..< blx + tile_quads + 1 {
				h := clip.blocks[base + lz * width + lx]
				testing.expect(t, h >= chunk.min_y && h <= chunk.max_y, "height in bounds")
			}
		}
	}
}

// Two published instances keep independent height fields, clipmaps, origins and
// generations, and clearing one leaves the other live.
@(test)
terrain_instances_are_independent :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	desc0, heights0 := testclip_desc(512, 1, testclip_flat)
	defer delete(heights0)
	desc1, heights1 := testclip_desc(256, 2, testclip_ramp)
	defer delete(heights1)
	desc1.origin = {1000, 0, 1000}

	testing.expect(t, terrain_mesh_set_at(0, &desc0), "instance 0 staged")
	testing.expect(t, terrain_mesh_set_at(1, &desc1), "instance 1 staged")
	testing.expect(t, terrain_mesh_active_at(0), "instance 0 active")
	testing.expect(t, terrain_mesh_active_at(1), "instance 1 active")
	testing.expect(t, terrain_mesh_active(), "any instance active")

	// Centre each clipmap on its own world span (instance 1 span = 256*2 = 512).
	terrain_clip_update_at(0, 256, 256, 0)
	terrain_clip_update_at(1, 1256, 1256, 0)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	sync.mutex_lock(&TERRAIN_MESHES[1].lock)
	chunks0 := TERRAIN_MESHES[0].clip.chunk_count
	chunks1 := TERRAIN_MESHES[1].clip.chunk_count
	origin0 := TERRAIN_MESHES[0].origin
	origin1 := TERRAIN_MESHES[1].origin
	gen0 := TERRAIN_MESHES[0].clip.build_generation
	gen1 := TERRAIN_MESHES[1].clip.build_generation
	sync.mutex_unlock(&TERRAIN_MESHES[1].lock)
	sync.mutex_unlock(&TERRAIN_MESHES[0].lock)

	testing.expect_value(t, chunks0, testclip_tiles_total(TERRAIN_CLIP_LEVELS))
	testing.expect_value(t, chunks1, testclip_tiles_total(TERRAIN_CLIP_LEVELS))
	testing.expect(t, origin0 != origin1, "origins differ")
	testing.expect(t, gen0 > 0 && gen1 > 0, "each instance built")

	// Clearing one instance leaves the other live.
	terrain_mesh_clear_at(1)
	testing.expect(t, !terrain_mesh_active_at(1), "instance 1 cleared")
	testing.expect(t, terrain_mesh_active_at(0), "instance 0 survives")
	testing.expect(t, terrain_mesh_active(), "still active")

	// Stats now report only the surviving instance.
	stats: Core.Terrain_Stats
	terrain_mesh_stats(&stats)
	testing.expect_value(t, stats.resident_pages, u32(TERRAIN_CLIP_LEVELS))
}

// The legacy single-instance entry points target instance 0 and clear all.
@(test)
terrain_mesh_wrapper_targets_instance_zero :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	desc, heights := testclip_desc(128, 1, testclip_flat)
	defer delete(heights)

	testing.expect(t, terrain_mesh_set(&desc), "staged via wrapper")
	testing.expect(t, terrain_mesh_active_at(0), "instance 0 active")
	testing.expect(t, !terrain_mesh_active_at(1), "instance 1 untouched")

	terrain_mesh_clear()
	testing.expect(t, !terrain_mesh_active(), "clear drops every instance")
}
