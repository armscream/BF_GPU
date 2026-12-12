// Pins the terrain chunking: a static full-resolution blocked mesh for authored
// worlds that fit (no LOD, no rebuild on camera motion, so nothing can shift under
// WASD), and a camera-distance quadtree with per-edge CDLOD morph for larger
// worlds. Also covers the shared index template, height sampling, tight per-chunk
// AABBs, view-distance culling and independent per-instance state.

package BF_GPU

import "core:sync"
import "core:testing"
import Core "../../Core"

// The terrain tests mutate package-global terrain state, so they must not run
// concurrently with each other (or the decal tests) under the parallel runner.
@(private)
TEST_TERRAIN_PAGING_MUTEX: sync.Mutex

// testclip_desc builds a desc over a square height grid filled by the callback.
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

// testclip_chunk_at returns the first chunk whose world cell square contains
// (cx,cz), or nil.
@(private)
testclip_chunk_at :: proc(clip: ^Terrain_Clip_State, cx, cz: int) -> ^Terrain_Cull_Chunk {
	for i in 0 ..< int(clip.chunk_count) {
		c := &clip.chunks[i]
		if cx >= int(c.coord[0]) && cx < int(c.coord[0]) + int(c.size[0]) &&
		   cz >= int(c.coord[1]) && cz < int(c.coord[1]) + int(c.size[1]) {
			return c
		}
	}
	return nil
}

// testclip_chunk_index finds a chunk with the given origin and step, or -1.
@(private)
testclip_chunk_index :: proc(clip: ^Terrain_Clip_State, cx, cz, step: int) -> int {
	for i in 0 ..< int(clip.chunk_count) {
		c := &clip.chunks[i]
		if int(c.coord[0]) == cx && int(c.coord[1]) == cz && int(c.step) == step {
			return i
		}
	}
	return -1
}

// A field that fits the per-instance height budget (uniform mode) and one that
// does not (quadtree mode). 621 cells is the uniform ceiling; 1024 forces the
// quadtree.

// The shared chunk index template: one TERRAIN_CHUNK_QUADS x TERRAIN_CHUNK_QUADS
// quad grid reused by every chunk of every level.
@(test)
terrain_chunk_index_template :: proc(t: ^testing.T) {
	indices, count := terrain_clip_build_indices(context.allocator)
	defer delete(indices, context.allocator)

	q := int(TERRAIN_CHUNK_QUADS)
	testing.expect_value(t, len(indices), int(TERRAIN_INDEX_CAP))
	testing.expect_value(t, count, u32(q * q * 6))
	testing.expect_value(t, int(count), len(indices))

	cols := q + 1
	max_vertex := u32(cols * cols)
	for idx, i in indices {
		testing.expectf(t, idx < max_vertex, "index %d -> %d >= %d", i, idx, max_vertex)
	}
}

// The coarsest level must let one root chunk cover the authored square.
@(test)
terrain_max_level_covers_world :: proc(t: ^testing.T) {
	q := int(TERRAIN_CHUNK_QUADS)
	testing.expect_value(t, terrain_clip_max_level_for_cells(q), 0)
	testing.expect_value(t, terrain_clip_max_level_for_cells(q + 1), 1)
	testing.expect_value(t, terrain_clip_max_level_for_cells(q * 2), 1)
	testing.expect_value(t, terrain_clip_max_level_for_cells(q * 2 + 1), 2)
	for l in 0 ..< int(TERRAIN_CLIP_LEVELS) {
		cells := q << uint(l)
		testing.expect(t, (q << uint(terrain_clip_max_level_for_cells(cells))) >= cells)
	}
}

// A world that fits renders as a static step-1 grid of fixed world chunks that
// tile the authored square exactly.
@(test)
terrain_uniform_tiles_world :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(256)
	desc, heights := testclip_desc(cells, 1, testclip_flat)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")
	terrain_clip_update_at(0, 128, 128, 0)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	clip := &TERRAIN_MESHES[0].clip
	testing.expect(t, clip.valid, "terrain valid")
	testing.expect(t, clip.uniform, "small world must use the static uniform mode")

	q := int(TERRAIN_CHUNK_QUADS)
	axis := (int(cells) + q - 1) / q
	testing.expect_value(t, clip.chunk_count, u32(axis * axis))
	for i in 0 ..< int(clip.chunk_count) {
		c := &clip.chunks[i]
		testing.expect_value(t, c.step, u32(1))
		testing.expect_value(t, c.size, [2]u32{u32(q), u32(q)})
		testing.expect_value(t, c.segments, u32(q))
		testing.expect_value(t, c.hole, ([4]f32{0, 0, 0, 0}))
		// Whole field at stride 1, sampled by absolute world cell.
		testing.expect_value(t, c.page[0], i32(0))
		testing.expect_value(t, c.page[1], i32(0))
		testing.expect_value(t, c.page[2], i32(0))
		testing.expect_value(t, c.page[3], i32(cells) + 1)
	}
	// Every authored corner is covered by some chunk.
	corners := [4][2]int {
		{0, 0},
		{int(cells) - 1, int(cells) - 1},
		{0, int(cells) - 1},
		{int(cells) - 1, 0},
	}
	for p in corners {
		testing.expectf(t, testclip_chunk_at(clip, p[0], p[1]) != nil, "corner %v uncovered", p)
	}
}

// The static uniform mesh must not rebuild when the camera moves: no camera
// dependency at all, so the surface cannot shift under WASD.
@(test)
terrain_uniform_static_under_camera :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(256)
	desc, heights := testclip_desc(cells, 1, testclip_ramp)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")
	terrain_clip_update_at(0, 100, 100, 0)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	generation := TERRAIN_MESHES[0].clip.build_generation
	count := TERRAIN_MESHES[0].clip.chunk_count
	first := TERRAIN_MESHES[0].clip.chunks[0]
	sync.mutex_unlock(&TERRAIN_MESHES[0].lock)

	// Sweep the camera far across the world.
	terrain_clip_update_at(0, 101, 100, 0)
	terrain_clip_update_at(0, 180, 220, 0)
	terrain_clip_update_at(0, 250, 30, 0)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	clip := &TERRAIN_MESHES[0].clip
	testing.expect_value(t, clip.build_generation, generation)
	testing.expect_value(t, clip.chunk_count, count)
	testing.expect_value(t, clip.chunks[0].coord, first.coord)
	testing.expect_value(t, clip.chunks[0].page, first.page)
}

// Large worlds fall back to the camera-distance quadtree: an authored square that
// no longer fits the height budget produces LOD levels at decreasing step.
@(test)
terrain_blocks_match_source :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1024) // too big for a static field: quadtree mode
	desc, heights := testclip_desc(cells, 1, testclip_ramp)
	defer delete(heights)

	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")
	// Move the camera across several cells so each level's block rolls (the
	// incremental memmove path) rather than being fully resampled. A rolled block
	// must stay byte-identical to a fresh resample of the authored field.
	terrain_clip_update_at(0, 512, 512, 0)
	terrain_clip_update_at(0, 513, 512, 0)
	terrain_clip_update_at(0, 515, 514, 0)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	clip := &TERRAIN_MESHES[0].clip
	testing.expect(t, clip.valid, "quadtree valid")
	testing.expect(t, !clip.uniform, "1024-cell world must use the quadtree")

	width := int(TERRAIN_CLIP_WIDTH)
	apron := int(TERRAIN_CLIP_APRON)
	half_block := int(TERRAIN_CLIP_GRID) / 2
	for l in 0 ..< int(clip.level_count) {
		step := 1 << uint(l)
		bx := int(clip.level_center[l].x)
		bz := int(clip.level_center[l].y)
		block_x0 := bx - half_block*step - apron*step
		block_z0 := bz - half_block*step - apron*step
		base := l * int(TERRAIN_CLIP_SAMPLES)
		for lz in 0 ..< width {
			for lx in 0 ..< width {
				wx := clamp(block_x0 + lx*step, 0, int(cells))
				wz := clamp(block_z0 + lz*step, 0, int(cells))
				expect := testclip_ramp(0, wx, wz)
				got := clip.blocks[base + lz*width + lx]
				testing.expectf(
					t, got == expect,
					"level %d sample (%d,%d) = %v, want %v", l, lx, lz, got, expect,
				)
			}
		}
	}
}

// The nearest quadtree chunk is the finest and further chunks are coarser.
@(test)
terrain_lod_finer_near_camera :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1024)
	desc, heights := testclip_desc(cells, 1, testclip_flat)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")
	terrain_clip_update_at(0, 512, 512, 0)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	clip := &TERRAIN_MESHES[0].clip
	testing.expect(t, !clip.uniform, "quadtree mode")

	near := testclip_chunk_at(clip, 512, 512)
	if near == nil {
		testing.fail_now(t, "no chunk under the camera")
	}
	testing.expect_value(t, near.step, u32(1))

	max_step := u32(1)
	for i in 0 ..< int(clip.chunk_count) {
		if clip.chunks[i].step > max_step do max_step = clip.chunks[i].step
	}
	testing.expect(t, max_step > 1, "a 1024-cell world needs coarser levels")
}

// A fixed world point must only ever get *coarser* as the camera recedes from it:
// LOD selection must not oscillate with continuous camera motion.
@(test)
terrain_lod_monotonic_under_motion :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1024)
	desc, heights := testclip_desc(cells, 1, testclip_flat)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	px, pz := 32, 32
	prev_step := u32(0)
	changes := 0
	for move_i in 0 ..< 300 {
		ex := f32(80 + move_i) // recede from the fixed point in +x
		terrain_clip_update_at(0, ex, 200, 0)
		sync.mutex_lock(&TERRAIN_MESHES[0].lock)
		c := testclip_chunk_at(&TERRAIN_MESHES[0].clip, px, pz)
		s := c == nil ? u32(0) : c.step
		sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
		if s != prev_step {
			changes += 1
			testing.expectf(
				t, s >= prev_step,
				"move %d: step decreased %d -> %d (LOD oscillation)", move_i, prev_step, s,
			)
			prev_step = s
		}
	}
	max_level := terrain_clip_max_level_for_cells(int(cells))
	testing.expectf(
		t, changes <= max_level + 1,
		"too many LOD changes (%d over 300 cells; max expected %d)", changes, max_level + 1,
	)
}

// On a seam between chunks of different LOD the finer chunk morphs toward the
// coarser chunk's step and the coarser chunk does not morph.
@(test)
terrain_edge_morph_faces_coarser :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1024)
	desc, heights := testclip_desc(cells, 1, testclip_ramp)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")
	terrain_clip_update_at(0, 512, 512, 0)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	clip := &TERRAIN_MESHES[0].clip

	morph_edges := 0
	for i in 0 ..< int(clip.chunk_count) {
		c := &clip.chunks[i]
		x0 := f32(c.coord[0])
		z0 := f32(c.coord[1])
		x1 := f32(c.coord[0] + i32(c.size[0]))
		z1 := f32(c.coord[1] + i32(c.size[1]))
		cx := (x0 + x1) * 0.5
		cz := (z0 + z1) * 0.5
		probes := [4][2]f32 {
			{x0 - 0.5, cz},
			{cx, z0 - 0.5},
			{x1 + 0.5, cz},
			{cx, z1 + 0.5},
		}
		for e in 0 ..< 4 {
			neighbour := terrain_clip_find_step(clip.chunks, int(clip.chunk_count), probes[e][0], probes[e][1])
			if c.hole[e] > 0 {
				morph_edges += 1
				testing.expectf(
					t, neighbour > c.step,
					"chunk %d edge %d morphs but neighbour step %d <= own %d",
					i, e, neighbour, c.step,
				)
				testing.expectf(
					t, c.hole[e] == f32(min(neighbour, c.step * u32(TERRAIN_CHUNK_QUADS))),
					"chunk %d edge %d target %v != neighbour %d",
					i, e, c.hole[e], neighbour,
				)
			} else {
				testing.expectf(
					t, neighbour <= c.step,
					"chunk %d edge %d does not morph but neighbour step %d > own %d",
					i, e, neighbour, c.step,
				)
			}
		}
	}
	testing.expect(t, morph_edges > 0, "expected at least one coarse-neighbour seam")
}

// Chunk AABBs enclose every rendered vertex of the chunk (uniform mode).
@(test)
terrain_chunk_bounds_enclose_heights :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(256)
	desc, heights := testclip_desc(cells, 1, testclip_ramp)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")
	terrain_clip_update_at(0, 128, 128, 0)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	clip := &TERRAIN_MESHES[0].clip
	testing.expect(t, int(clip.chunk_count) <= TERRAIN_CHUNK_CAP, "chunk cap respected")
	q := int(TERRAIN_CHUNK_QUADS)
	width := int(clip.chunks[0].page[3])
	for i in 0 ..< int(clip.chunk_count) {
		chunk := &clip.chunks[i]
		testing.expectf(t, chunk.min_y <= chunk.max_y, "chunk %d bounds %v..%v", i, chunk.min_y, chunk.max_y)
		base := int(chunk.page[0])
		blx := (int(chunk.coord[0]) - int(chunk.page[1])) / int(chunk.step)
		blz := (int(chunk.coord[1]) - int(chunk.page[2])) / int(chunk.step)
		for lz in blz ..< blz + q + 1 {
			for lx in blx ..< blx + q + 1 {
				h := clip.blocks[base + lz * width + lx]
				testing.expect(t, h >= chunk.min_y && h <= chunk.max_y, "height in bounds")
			}
		}
	}
}

// A view distance culls quadtree leaves whose nearest point is beyond it.
@(test)
terrain_view_distance_drops_far_chunks :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1024)
	desc, heights := testclip_desc(cells, 1, testclip_flat)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	terrain_clip_update_at(0, 512, 512, 0)
	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	unbounded := TERRAIN_MESHES[0].clip.chunk_count
	sync.mutex_unlock(&TERRAIN_MESHES[0].lock)

	view := f32(96)
	terrain_clip_update_at(0, 512, 512, view)
	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	defer sync.mutex_unlock(&TERRAIN_MESHES[0].lock)
	clip := &TERRAIN_MESHES[0].clip
	testing.expect(t, !clip.uniform, "quadtree mode")
	testing.expect(t, clip.chunk_count < unbounded, "view distance must drop chunks")
	for i in 0 ..< int(clip.chunk_count) {
		c := &clip.chunks[i]
		dx := f32(0)
		if 512 < c.coord[0] {
			dx = f32(c.coord[0]) - 512
		} else if 512 > c.coord[0] + i32(c.size[0]) {
			dx = 512 - f32(c.coord[0] + i32(c.size[0]))
		}
		dz := f32(0)
		if 512 < c.coord[1] {
			dz = f32(c.coord[1]) - 512
		} else if 512 > c.coord[1] + i32(c.size[1]) {
			dz = 512 - f32(c.coord[1] + i32(c.size[1]))
		}
		testing.expectf(t, max(dx, dz) <= view, "chunk %d nearest %v > view %v", i, max(dx, dz), view)
	}
}

// The page-inspector snapshot aggregates every instance's levels/chunks.
@(test)
terrain_stats_reports_quadtree :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1024)
	desc, heights := testclip_desc(cells, 1, testclip_flat)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")
	terrain_clip_update_at(0, 512, 512, 0)

	stats: Core.Terrain_Stats
	terrain_mesh_stats(&stats)

	sync.mutex_lock(&TERRAIN_MESHES[0].lock)
	levels := TERRAIN_MESHES[0].clip.level_count
	chunks := TERRAIN_MESHES[0].clip.chunk_count
	sync.mutex_unlock(&TERRAIN_MESHES[0].lock)

	testing.expect_value(t, stats.resident_pages, levels)
	testing.expect_value(t, stats.page_cap, u32(TERRAIN_MAX_INSTANCES * TERRAIN_CLIP_LEVELS))
	testing.expect_value(t, stats.resident_chunks, chunks)
	testing.expect_value(t, stats.lod_count, u32(TERRAIN_CLIP_LEVELS))
	testing.expect_value(t, stats.page_bytes, u64(TERRAIN_CLIP_SAMPLES) * u64(size_of(f32)))
	testing.expect_value(t, stats.resident_bytes, stats.page_bytes * u64(levels))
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

// Two published instances keep independent height fields, builds, origins and
// generations, and clearing one leaves the other live.
@(test)
terrain_instances_are_independent :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	desc0, heights0 := testclip_desc(256, 1, testclip_flat)
	defer delete(heights0)
	desc1, heights1 := testclip_desc(128, 2, testclip_ramp)
	defer delete(heights1)
	desc1.origin = {1000, 0, 1000}

	testing.expect(t, terrain_mesh_set_at(0, &desc0), "instance 0 staged")
	testing.expect(t, terrain_mesh_set_at(1, &desc1), "instance 1 staged")
	testing.expect(t, terrain_mesh_active_at(0), "instance 0 active")
	testing.expect(t, terrain_mesh_active_at(1), "instance 1 active")

	terrain_clip_update_at(0, 128, 128, 0)
	terrain_clip_update_at(1, 1128, 1128, 0)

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

	testing.expect(t, chunks0 > 0 && chunks1 > 0, "both build chunks")
	testing.expect(t, origin0 != origin1, "origins differ")
	testing.expect(t, gen0 > 0 && gen1 > 0, "each instance built")

	terrain_mesh_clear_at(1)
	testing.expect(t, !terrain_mesh_active_at(1), "instance 1 cleared")
	testing.expect(t, terrain_mesh_active_at(0), "instance 0 survives")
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
