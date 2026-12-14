// GPU CDLOD build predicate regression.
//
// TerrainBuild.comp selects leaves with a stateless predicate: a node is a leaf iff it
// is not subdivided by its own planar distance and its parent is subdivided (a root
// counts as having a subdivided parent). That predicate must partition the authored
// square: every world cell is covered by exactly one emitted leaf. This ports the
// shader's predicate to the CPU and checks the partition property over several eyes,
// which the GLSL cannot be unit-tested for directly.

package BF_GPU

import "core:math"
import "core:sync"
import "core:testing"

@(private)
testbuild_square_dist :: proc(eye: [2]f32, ox, oz, side: f32) -> f32 {
	gx: f32
	if eye[0] < ox {
		gx = ox - eye[0]
	} else if eye[0] > ox + side {
		gx = eye[0] - (ox + side)
	}
	gz: f32
	if eye[1] < oz {
		gz = oz - eye[1]
	} else if eye[1] > oz + side {
		gz = eye[1] - (oz + side)
	}
	return math.sqrt(gx * gx + gz * gz)
}

@(private)
testbuild_subdivided :: proc(level, ix, iz: int, eye: [2]f32, subdivide: f32) -> bool {
	if level == 0 do return false
	side := f32(int(TERRAIN_CHUNK_QUADS) << uint(level))
	ox := f32(ix) * side
	oz := f32(iz) * side
	// Mirror TerrainBuild.comp's dithered split distance (terrain_lod_jitter_scale).
	return testbuild_square_dist(eye, ox, oz, side) < subdivide * side * terrain_lod_jitter_scale(level, ix, iz)
}

@(private)
testbuild_node_is_leaf :: proc(level, ix, iz: int, eye: [2]f32, subdivide: f32, max_level: int) -> bool {
	if testbuild_subdivided(level, ix, iz, eye, subdivide) do return false
	if level >= max_level do return true
	return testbuild_subdivided(level + 1, ix >> 1, iz >> 1, eye, subdivide)
}

@(test)
terrain_gpu_build_predicate_partitions_square :: proc(t: ^testing.T) {
	subdivide := f32(TERRAIN_LOD_SUBDIVIDE_MAX)
	for cells in ([]int{256, 800, 1000}) {
		max_level := terrain_clip_max_level_for_cells(cells)
		eyes := [][2]f32 {
			{0, 0},
			{f32(cells) * 0.5, f32(cells) * 0.5},
			{f32(cells) + 50, f32(cells) * 0.3},
			{-20, -30},
		}
		for eye in eyes {
			bad := 0
			first_bad := [2]int{-1, -1}
			for cz in 0 ..< cells {
				for cx in 0 ..< cells {
					count := 0
					for l in 0 ..= max_level {
						a := int(TERRAIN_CHUNK_QUADS) << uint(l)
						if testbuild_node_is_leaf(l, cx / a, cz / a, eye, subdivide, max_level) {
							count += 1
						}
					}
					if count != 1 {
						bad += 1
						if first_bad[0] < 0 do first_bad = {cx, cz}
					}
				}
			}
			testing.expectf(
				t, bad == 0,
				"cells %d eye %v: %d cell(s) not covered exactly once (first at %v)",
				cells, eye, bad, first_bad,
			)
		}
	}
}

// testbuild_near_leaf_level returns the level of the leaf covering the cell under
// the eye, mirroring the GPU build's leaf predicate.
@(private)
testbuild_near_leaf_level :: proc(sub: f32, max_level: int, eye: [2]f32, base: int) -> int {
	for l in base ..= max_level {
		axis := int(TERRAIN_CHUNK_QUADS) << uint(l)
		ix := int(eye[0]) / axis
		iz := int(eye[1]) / axis
		if terrain_gpu_node_is_leaf(l, ix, iz, eye[0], eye[1], sub, max_level, base) {
			return l
		}
	}
	return -1
}

// Regression: a positive base level must coarsen the near field. Lowering the old
// subdivide-only slider never changed the finest emitted level, so the cell under
// the eye stayed at LOD 0 regardless of mesh detail. Each base level doubles that
// near sample spacing and quarters the near triangle count uniformly.
@(test)
terrain_base_level_coarsens_near_leaves :: proc(t: ^testing.T) {
	sub := f32(TERRAIN_LOD_SUBDIVIDE)
	max_level := terrain_clip_max_level_for_cells(1024)
	eye := [2]f32{512, 512}

	testing.expect_value(t, testbuild_near_leaf_level(sub, max_level, eye, 0), 0)
	testing.expect_value(t, testbuild_near_leaf_level(sub, max_level, eye, 1), 1)
	testing.expect_value(t, testbuild_near_leaf_level(sub, max_level, eye, 2), 2)
}

// testbuild_gpu_window_aabb ports TerrainBuild.comp's per-leaf AABB over a
// windowed block: block-local first-vertex index (clamped like the CPU), plus the
// morph scan margin.
@(private)
testbuild_gpu_window_aabb :: proc(clip: ^Terrain_Clip_State, level, ix, iz: int) -> (min_y, max_y: f32) {
	step := 1 << uint(level)
	side := int(TERRAIN_CHUNK_QUADS) << uint(level)
	ox := ix * side
	oz := iz * side
	width := int(TERRAIN_CLIP_WIDTH)
	q := int(TERRAIN_CHUNK_QUADS)
	blx := (ox - int(clip.gpu_block_x0[level])) / step
	blz := (oz - int(clip.gpu_block_z0[level])) / step
	ring_x := int(clip.level_ring_x[level])
	ring_z := int(clip.level_ring_z[level])
	base := int(clip.gpu_offset[level])
	min_y = f32(1e30)
	max_y = f32(-1e30)
	for dz in -TERRAIN_MORPH_SCAN_MARGIN ..= q + TERRAIN_MORPH_SCAN_MARGIN {
		row := base + terrain_ring_index(blz + dz, ring_z, width) * width
		for dx in -TERRAIN_MORPH_SCAN_MARGIN ..= q + TERRAIN_MORPH_SCAN_MARGIN {
			h := clip.blocks[row + terrain_ring_index(blx + dx, ring_x, width)]
			min_y = min(min_y, h)
			max_y = max(max_y, h)
		}
	}
	return
}

// The GPU build computes each leaf's AABB from the windowed height block. It must
// equal the CPU terrain_clip_make_leaf AABB for the same leaf (same block-local
// index and scan clamp), or the GPU cull could be tighter than the CPU reference and
// drop a visible chunk. This pins the ported TerrainBuild.comp AABB over every node.
@(test)
terrain_gpu_window_aabb_matches_cpu_leaf :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1024)
	desc, heights := testclip_desc(cells, 1, testclip_ramp)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	state := &TERRAIN_MESHES[0]
	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)
	clip := &state.clip_build
	eye_x, eye_z := f32(512), f32(512)
	req := Terrain_Clip_Request {
		heights       = state.heights,
		cells         = int(state.cells),
		cell_size     = state.cell_size,
		origin        = state.origin,
		revision      = state.revision,
		eye_x         = eye_x,
		eye_z         = eye_z,
		view_distance = 0,
		generation    = state.clip_generation + 1,
		prev          = state.clip,
	}
	eye_cell_x := (eye_x - state.origin.x) / state.cell_size
	eye_cell_z := (eye_z - state.origin.z) / state.cell_size
	testing.expect(t, terrain_clip_build_windowed(clip, &req, int(state.cells), eye_cell_x, eye_cell_z), "windowed build")
	testing.expect(t, clip.gpu_windowed, "windowed flag set")

	ctx := Terrain_Clip_Build {
		clip  = clip,
		cells = int(state.cells),
		q     = int(TERRAIN_CHUNK_QUADS),
		width = int(TERRAIN_CLIP_WIDTH),
	}
	for l in 0 ..< int(clip.level_count) {
		ctx.block_base[l] = int(clip.gpu_offset[l])
		ctx.block_x0[l] = int(clip.gpu_block_x0[l])
		ctx.block_z0[l] = int(clip.gpu_block_z0[l])
		ctx.ring_x[l] = int(clip.level_ring_x[l])
		ctx.ring_z[l] = int(clip.level_ring_z[l])
	}

	checked := 0
	for l in 0 ..= int(clip.gpu_max_level) {
		axis := int(TERRAIN_CHUNK_QUADS) << uint(l)
		n := (int(state.cells) + axis - 1) / axis
		for iz in 0 ..< n {
			for ix in 0 ..< n {
				cpu := terrain_clip_make_leaf(&ctx, l, ix, iz)
				gmin, gmax := testbuild_gpu_window_aabb(clip, l, ix, iz)
				testing.expectf(
					t, cpu.min_y == gmin && cpu.max_y == gmax,
					"level %d node (%d,%d): cpu [%v,%v] gpu [%v,%v]",
					l, ix, iz, cpu.min_y, cpu.max_y, gmin, gmax,
				)
				checked += 1
			}
		}
	}
	testing.expectf(t, checked > 0, "expected nodes to check")
}

// The GPU build now reads the CPU-built AABB cache instead of scanning heights every
// frame. Pin every cached node AABB to the old per-leaf scan and check the wide
// per-level AABB encloses all of them.
@(test)
terrain_aabb_cache_matches_gpu_scan :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1024)
	desc, heights := testclip_desc(cells, 1, testclip_ramp)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	state := &TERRAIN_MESHES[0]
	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)
	clip := &state.clip_build
	eye_x, eye_z := f32(512), f32(512)
	req := Terrain_Clip_Request {
		heights       = state.heights,
		cells         = int(state.cells),
		cell_size     = state.cell_size,
		origin        = state.origin,
		revision      = state.revision,
		eye_x         = eye_x,
		eye_z         = eye_z,
		view_distance = 0,
		generation    = state.clip_generation + 1,
		prev          = state.clip,
	}
	eye_cell_x := (eye_x - state.origin.x) / state.cell_size
	eye_cell_z := (eye_z - state.origin.z) / state.cell_size
	testing.expect(t, terrain_clip_build_windowed(clip, &req, int(state.cells), eye_cell_x, eye_cell_z), "windowed build")
	testing.expect(t, len(clip.aabb) >= TERRAIN_AABB_TOTAL_FLOATS, "AABB cache allocated")

	q := int(TERRAIN_CHUNK_QUADS)
	checked := 0
	for l in 0 ..= int(clip.gpu_max_level) {
		step := 1 << uint(l)
		axis := q << uint(l)
		bx := int(math.floor(f64(eye_cell_x) / f64(step) + 0.5)) * step
		bz := int(math.floor(f64(eye_cell_z) / f64(step) + 0.5)) * step
		origin_x := terrain_floor_div(bx, axis) - TERRAIN_AABB_CACHE_RADIUS
		origin_z := terrain_floor_div(bz, axis) - TERRAIN_AABB_CACHE_RADIUS
		level_base := l * TERRAIN_AABB_LEVEL_FLOATS
		wide_min := clip.aabb[level_base + TERRAIN_AABB_CACHE_FLOATS]
		wide_max := clip.aabb[level_base + TERRAIN_AABB_CACHE_FLOATS + 1]
		testing.expectf(t, wide_min <= wide_max, "level %d wide AABB invalid [%v,%v]", l, wide_min, wide_max)
		for cz in 0 ..< TERRAIN_AABB_CACHE_WIDTH {
			for cx in 0 ..< TERRAIN_AABB_CACHE_WIDTH {
				ix := origin_x + cx
				iz := origin_z + cz
				gmin, gmax := testbuild_gpu_window_aabb(clip, l, ix, iz)
				idx := level_base + (cz * TERRAIN_AABB_CACHE_WIDTH + cx) * 2
				cmin, cmax := clip.aabb[idx], clip.aabb[idx + 1]
				testing.expectf(
					t, cmin == gmin && cmax == gmax,
					"level %d cache (%d,%d): cached [%v,%v] scan [%v,%v]",
					l, cx, cz, cmin, cmax, gmin, gmax,
				)
				testing.expectf(
					t, wide_min <= cmin && wide_max >= cmax,
					"level %d wide [%v,%v] misses cache (%d,%d) [%v,%v]",
					l, wide_min, wide_max, cx, cz, cmin, cmax,
				)
				checked += 1
			}
		}
	}
	testing.expectf(t, checked > 0, "expected cached nodes to check")
}

// The full-pyramid GPU path has no camera-windowed AABB cache to read (the pyramid is
// static), so it precomputes a dense AABB per node. Pin each dense entry to the
// per-leaf scan and check the whole-level wide AABB still encloses it. Without the
// dense store TerrainBuild.comp falls back to the wide AABB for every node, which
// makes terrain self-occlusion impossible (the range spans the whole world).
@(test)
terrain_aabb_dense_matches_scan :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1280)
	desc, heights := testclip_desc(cells, 1, testclip_ramp)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	state := &TERRAIN_MESHES[0]
	sync.mutex_lock(&state.lock)
	defer sync.mutex_unlock(&state.lock)
	clip := &state.clip_build
	req := Terrain_Clip_Request {
		heights       = state.heights,
		cells         = int(state.cells),
		cell_size     = state.cell_size,
		origin        = state.origin,
		revision      = state.revision,
		eye_x         = 512,
		eye_z         = 512,
		view_distance = 0,
		generation    = state.clip_generation + 1,
		prev          = state.clip,
	}
	testing.expect(t, terrain_clip_build_pyramid(clip, &req, int(state.cells)), "pyramid build")
	testing.expect(t, clip.gpu_build && !clip.gpu_windowed, "pyramid flags")
	testing.expect(
		t, len(clip.aabb) >= TERRAIN_AABB_TOTAL_FLOATS + TERRAIN_AABB_DENSE_TOTAL_FLOATS,
		"dense AABB store allocated",
	)

	q := int(TERRAIN_CHUNK_QUADS)
	checked := 0
	for l in 0 ..= int(clip.gpu_max_level) {
		step := 1 << uint(l)
		axis := q << uint(l)
		width := int(clip.gpu_width[l])
		base := int(clip.gpu_offset[l])
		if width <= 0 do continue
		node_axis := max((int(state.cells) + axis - 1) / axis, 1)
		dense_base := TERRAIN_AABB_TOTAL_FLOATS + l * TERRAIN_AABB_DENSE_LEVEL_STRIDE
		wide := l * TERRAIN_AABB_LEVEL_FLOATS + TERRAIN_AABB_CACHE_FLOATS
		for iz in 0 ..< node_axis {
			for ix in 0 ..< node_axis {
				want_min, want_max := terrain_aabb_scan_block(
					clip.blocks, width, step, base, 0, 0, 0, 0, ix * axis, iz * axis, q,
				)
				idx := dense_base + (iz * node_axis + ix) * 2
				got_min, got_max := clip.aabb[idx], clip.aabb[idx + 1]
				testing.expectf(
					t, got_min == want_min && got_max == want_max,
					"level %d node (%d,%d): dense [%v,%v] scan [%v,%v]",
					l, ix, iz, got_min, got_max, want_min, want_max,
				)
				testing.expectf(
					t, clip.aabb[wide] <= got_min && clip.aabb[wide + 1] >= got_max,
					"level %d wide [%v,%v] misses dense (%d,%d) [%v,%v]",
					l, clip.aabb[wide], clip.aabb[wide + 1], ix, iz, got_min, got_max,
				)
				checked += 1
			}
		}
	}
	testing.expectf(t, checked > 0, "expected dense nodes to check")
}

// The CullingBounds overlay joins GPU candidate records to CPU leaf boxes by
// chunk coord. Pin the coord key/hash map (including negative clipmap origins).
@(test)
cull_debug_vis_map_matches_coords :: proc(t: ^testing.T) {
	m: Cull_Debug_Vis_Map
	cull_debug_map_reset(&m)
	cull_debug_map_put(&m, cull_debug_key({32, 64}), 1)
	cull_debug_map_put(&m, cull_debug_key({-32, 128}), 0)

	v, ok := cull_debug_map_get(&m, cull_debug_key({32, 64}))
	testing.expect(t, ok)
	testing.expect_value(t, v, u8(1))
	v, ok = cull_debug_map_get(&m, cull_debug_key({-32, 128}))
	testing.expect(t, ok)
	testing.expect_value(t, v, u8(0))
	_, ok = cull_debug_map_get(&m, cull_debug_key({99, 99}))
	testing.expect(t, !ok)
}

// The readback buffer stores the live candidate count in the record at
// TERRAIN_CHUNK_CAP; records past it are stale and must be ignored.
@(test)
cull_debug_vis_map_reads_count_slot :: proc(t: ^testing.T) {
	recs: [TERRAIN_CULL_DEBUG_RECORDS]Terrain_Cull_Debug_Record
	recs[0] = {coord = {64, 96}, visible = 1}
	recs[1] = {coord = {-32, 128}, visible = 0}
	recs[2] = {coord = {9999, 9999}, visible = 1}
	recs[TERRAIN_CULL_DEBUG_COUNT_SLOT] = {coord = {2, 0}}

	n := culling_debug_vis_map_fill(raw_data(recs[:]))
	testing.expect_value(t, n, 2)
	v, ok := cull_debug_map_get(&CULLING_DEBUG_VIS_MAP, cull_debug_key({64, 96}))
	testing.expect(t, ok)
	testing.expect_value(t, v, u8(1))
	v, ok = cull_debug_map_get(&CULLING_DEBUG_VIS_MAP, cull_debug_key({-32, 128}))
	testing.expect(t, ok)
	testing.expect_value(t, v, u8(0))
	_, ok = cull_debug_map_get(&CULLING_DEBUG_VIS_MAP, cull_debug_key({9999, 9999}))
	testing.expect(t, !ok)
}

// The CullingBounds overlay used to read clip.chunk_count, which is zero on the
// GPU build (TerrainBuild.comp emits the leaf set on the GPU). terrain_debug_collect_chunks
// reconstructs the stateless leaf AABBs from the windowed height store so the
// debug view shows terrain boxes for the GPU path too.
@(test)
terrain_debug_collect_chunks_reconstructs_gpu_leaves :: proc(t: ^testing.T) {
	sync.mutex_lock(&TEST_TERRAIN_PAGING_MUTEX)
	defer sync.mutex_unlock(&TEST_TERRAIN_PAGING_MUTEX)
	defer terrain_mesh_clear()

	cells := u32(1024)
	desc, heights := testclip_desc(cells, 1, testclip_ramp)
	defer delete(heights)
	testing.expect(t, terrain_mesh_set(&desc), "terrain staged")

	state := &TERRAIN_MESHES[0]
	eye_x, eye_z := f32(512), f32(512)
	sync.mutex_lock(&state.lock)
	req := Terrain_Clip_Request {
		heights       = state.heights,
		cells         = int(state.cells),
		cell_size     = state.cell_size,
		origin        = state.origin,
		revision      = state.revision,
		eye_x         = eye_x,
		eye_z         = eye_z,
		view_distance = 0,
		generation    = state.clip_generation + 1,
		prev          = state.clip,
	}
	eye_cell_x := (eye_x - state.origin.x) / state.cell_size
	eye_cell_z := (eye_z - state.origin.z) / state.cell_size
	ok := terrain_clip_build_windowed(&state.clip, &req, int(state.cells), eye_cell_x, eye_cell_z)
	origin := state.origin
	cell := state.cell_size
	sync.mutex_unlock(&state.lock)
	testing.expect(t, ok, "windowed build")

	boxes: [512]Terrain_Debug_Box
	n := terrain_debug_collect_chunks(state, eye_x, eye_z, boxes[:])
	testing.expectf(t, n > 0, "no terrain debug boxes for a GPU build")
	for b in boxes[:n] {
		testing.expect(t, b.max.x > b.min.x && b.max.z > b.min.z, "degenerate terrain box")
		testing.expect(t, b.max.y >= b.min.y, "inverted terrain height bounds")
		testing.expect(t, b.min.x >= origin.x - cell && b.max.x <= origin.x + f32(cells) * cell + cell, "box outside world x")
		testing.expect(t, b.min.z >= origin.z - cell && b.max.z <= origin.z + f32(cells) * cell + cell, "box outside world z")
	}
}
@(private)
testbuild_dispatch :: proc(
	cells, level: int, subdivide, view_cells: f32, eye: [2]f32,
) -> (node_x0, node_z0, sub, full_axis: int) {
	axis := int(TERRAIN_CHUNK_QUADS) << uint(level)
	full_axis = max((cells + axis - 1) / axis, 1)
	reach := (2.0 * subdivide * (1.0 + TERRAIN_LOD_DITHER) + 2.5) * f32(axis)
	if view_cells > 0 {
		if lim := view_cells * 1.1 + f32(axis); lim < reach do reach = lim
	}
	nx0 := clamp(int(math.floor(f64((eye[0] - reach) / f32(axis)))) - 1, 0, full_axis - 1)
	nx1 := clamp(int(math.floor(f64((eye[0] + reach) / f32(axis)))) + 1, 0, full_axis - 1)
	nz0 := clamp(int(math.floor(f64((eye[1] - reach) / f32(axis)))) - 1, 0, full_axis - 1)
	nz1 := clamp(int(math.floor(f64((eye[1] + reach) / f32(axis)))) + 1, 0, full_axis - 1)
	return nx0, nz0, max(max(nx1 - nx0, nz1 - nz0) + 1, 1), full_axis
}

// The bounded dispatch (a small sub-grid per level instead of every world node)
// must still visit every emitted leaf; a missed leaf is a one-frame hole. This
// pins the range against the stateless leaf predicate for several eyes and views.
@(test)
terrain_gpu_build_dispatch_covers_leaves :: proc(t: ^testing.T) {
	subdivide := f32(TERRAIN_LOD_SUBDIVIDE_MAX)
	for cells in ([]int{1024, 4096}) {
		max_level := terrain_clip_max_level_for_cells(cells)
		views := ([]f32{0, 5120})
		eyes := [][2]f32 {
			{512, 512},
			{0, 0},
			{f32(cells) - 3, 17.3},
			{1234.5, 987.6},
		}
		for view_cells in views {
			for eye in eyes {
				for l in 0 ..= max_level {
					axis := int(TERRAIN_CHUNK_QUADS) << uint(l)
					n := max((cells + axis - 1) / axis, 1)
					node_x0, node_z0, sub, _ := testbuild_dispatch(cells, l, subdivide, view_cells, eye)
					missed := 0
					first := [2]int{-1, -1}
					for iz in 0 ..< n {
						for ix in 0 ..< n {
							if !testbuild_node_is_leaf(l, ix, iz, eye, subdivide, max_level) do continue
							if view_cells > 0 {
								side := f32(axis)
								d := testbuild_square_dist(eye, f32(ix) * side, f32(iz) * side, side)
								if d > view_cells * 1.1 do continue
							}
							inside := ix >= node_x0 && ix < node_x0 + sub && iz >= node_z0 && iz < node_z0 + sub
							if !inside {
								missed += 1
								if first[0] < 0 do first = {ix, iz}
							}
						}
					}
					testing.expectf(
						t, missed == 0,
						"cells %d view %v eye %v level %d: %d leaf(s) outside dispatch [%d..%d]x[%d..%d] (first %v)",
						cells, view_cells, eye, l, missed, node_x0, node_x0 + sub - 1, node_z0, node_z0 + sub - 1, first,
					)
				}
			}
		}
	}
}
